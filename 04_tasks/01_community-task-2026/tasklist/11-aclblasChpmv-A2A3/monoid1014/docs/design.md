# aclblasChpmv 算子（Atlas A2/A3）设计文档

| 项目 | 内容 |
| --- | --- |
| 任务名称 | 11月社区任务-aclblasChpmv算子开发（A2/A3） |
| 任务编号 | 2026 年 11 月 25 日社区任务 |
| 贡献者目录 | `monoid1014` |
| 目标仓库 | `cann/ops-blas` |
| 目标架构 | Atlas A2/A3，`arch22`（`DAV_2201`） |
| CANN 版本 | 9.1.0 |
| 文档状态 | 设计阶段；功能、精度与性能数据待编码及真机验证 |

## 一、需求背景（required）

### 1.1 需求来源

本任务来自 2026 年 11 月 25 日 CANN 社区算子开发活动，目标是在 `cann/ops-blas` 仓库中实现并优化 Atlas A2/A3（`arch22`）平台上的单精度复数 Hermitian 压缩存储矩阵-向量乘算子 `aclblasChpmv`，完整对齐 cuBLAS `cublasChpmv` 功能语义与性能标准。

- [任务详情页](https://www.hiascend.com/activities/task-center/details/c596a05d90b9471683e41fcf4d026ae5)
- [任务讨论帖](https://gitcode.com/cann/ops-blas/discussions/86)
- [设计文档提交参考 PR #1960](https://gitcode.com/cann/cann-ops-competitions/pull/1960)
- [ops-blas 仓库](https://gitcode.com/cann/ops-blas)
- [Netlib CHPMV 参考语义](https://www.netlib.org/blas/chpmv.f)

设计文档提交路径：

```text
04_tasks/01_community-task-2026/tasklist/11-aclblasChpmv-A2A3/monoid1014/docs/design.md
```

算子实现与测试计划目录：

```text
blas/spmv/arch22/
test/spmv/chpmv/arch22/
```

### 1.2 背景与价值

`CHPMV`（Complex Hermitian Packed Matrix-Vector Multiplication）是 BLAS Level 2 核心复数算子，用于计算：

$$
y \leftarrow \alpha A x + \beta y
$$

其中 $\alpha, \beta \in \mathbb{C}$ 为单精度复数标量，$x, y \in \mathbb{C}^{n}$ 为单精度复数向量，$A \in \mathbb{C}^{n \times n}$ 为 Hermitian 复数矩阵（$A = A^{H}$），以列主序压缩存储于一维数组 `AP` 中，仅占用 $\frac{n(n+1)}{2}$ 个复数元素。与稠密矩阵-向量乘相比，压缩格式减少近一半内存访问；但其单侧存储意味着每个输出分量 $y_i$ 既要累加已显式存储的半边列元素，又要累加隐含在另一侧的共轭对称元素，对访存连续性、核间归约和复数累加精度提出了较高挑战。该算子广泛应用于 Lanczos/Arnoldi 特征值迭代、量子系统态矢量演化与对称/厄米线性方程组 Krylov 迭代求解。

### 1.3 仓库现状

经核对上游 `cann/ops-blas` 仓库 `master` 分支：

- 公共头文件 `include/cann_ops_blas.h`（约 L161）已声明 `aclblasChpmv` 接口，本任务无需修改头文件，严禁定义私有平行 API。
- `blas/spmv/arch35/` 已有 `chpmv_host.cpp`、`chpmv_kernel.cpp`、`chpmv_kernel.h`、`chpmv_tiling_data.h` 等 Ascend 950PR 参考实现，`test/spmv/chpmv/` 已有公共测试框架。
- `blas/spmv/arch22/` 已有 `sspmv_*` 与 `chpmv_*` 基础文件；本任务需围绕 11 月 25 日任务书要求（精确校验顺序、`n = 0` 不豁免结构错误、`beta = (0,0)` 不读旧 `y`、对角虚部忽略、`n` 覆盖至 `8192` 的精度与 200 条 910B3 性能基线）完成 `arch22` 方案设计与性能优化闭环。

### 1.4 接口定义

```cpp
aclblasStatus_t aclblasChpmv(
    aclblasHandle_t handle,
    aclblasFillMode_t uplo,
    int n,
    const aclblasComplex* alpha,
    const aclblasComplex* AP,
    const aclblasComplex* x, int incx,
    const aclblasComplex* beta,
    aclblasComplex* y, int incy);
```

| 参数 | 输入/输出 | 类型 | 含义 |
| --- | --- | --- | --- |
| `handle` | 输入 | `aclblasHandle_t` | ops-blas 上下文句柄，携带执行 stream |
| `uplo` | 属性 | `aclblasFillMode_t` | `AP` 存储三角：`ACLBLAS_UPPER` 或 `ACLBLAS_LOWER` |
| `n` | 属性 | `int` | Hermitian 方阵阶数，要求 `n >= 0` |
| `alpha` | 输入 | `const aclblasComplex*` | 复数标量乘数，支持 Host/Device 指针位置 |
| `AP` | 输入 | `const aclblasComplex*` | 设备侧压缩 Hermitian 矩阵，共 `n*(n+1)/2` 个复数元素 |
| `x` | 输入 | `const aclblasComplex*` | 设备侧输入向量，逻辑长度 `n`，物理元素数至少 `1 + (n-1)*abs(incx)` |
| `incx` | 属性 | `int` | `x` 的元素步长，任意非零 `int` |
| `beta` | 输入 | `const aclblasComplex*` | 复数标量乘数，`beta == (0,0)` 时不读取 `y` 旧值 |
| `y` | 原地输入/输出 | `aclblasComplex*` | 设备侧输入/输出向量，逻辑长度 `n`，原地覆写 |
| `incy` | 属性 | `int` | `y` 的元素步长，任意非零 `int` |

## 二、需求分析（required）

### 2.1 功能需求

1. 支持 `COMPLEX64`（`aclblasComplex`）单精度复数运算。
2. 支持 `ACLBLAS_UPPER` 与 `ACLBLAS_LOWER` 两种压缩三角存储，严格按 Hermitian 共轭对称性 $A_{j,i} = \overline{A_{i,j}}$ 计算未存储的另一半。
3. 对角元素 $A_{j,j}$ 的虚部不被引用，实现与 golden 均按纯实数 $\operatorname{Re}(A_{j,j})$ 参与计算。
4. 支持任意非零正、负步长 `incx`、`incy`（负步长反向遍历），且对 `abs(incy) > 1` 的步长空洞严格只读不写。
5. 支持全部快速返回与退化分支：`n = 0`（合法 no-op）、`alpha = (0,0) && beta = (1,0)`（quick return）、`alpha = (0,0) && beta != (1,0)`（纯缩放 `y = beta * y`，不读取 `AP`/`x`）、`beta = (0,0)`（不读取旧 `y`，即使 `y` 含 `NaN` 也能得到正确结果）。
6. 异步执行于 `handle` 绑定 stream，不额外同步流。

### 2.2 参数校验与边界语义

严格遵循任务书 §2.5 的校验顺序（与 cuBLAS `cublasChpmv` 一致，枚举非法按 ops-blas 约定返回 `INVALID_ENUM`）：

| 校验序号 | 条件 | 返回状态码 / 处理方式 |
| --- | --- | --- |
| 1 | `handle == nullptr` | 返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| 2 | `n < 0` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 3 | `uplo != ACLBLAS_UPPER && uplo != ACLBLAS_LOWER` | 返回 `ACLBLAS_STATUS_INVALID_ENUM` |
| 4 | `incx == 0 \|\| incy == 0 \|\| incx == INT_MIN \|\| incy == INT_MIN` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 5 | `alpha == nullptr \|\| beta == nullptr` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 6 | `n == 0` | 结构校验全部通过后直接返回 `ACLBLAS_STATUS_SUCCESS`，不访问 `AP`/`x`/`y` |
| 7 | `AP == nullptr \|\| x == nullptr \|\| y == nullptr` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 8 | Host 标量 `alpha == (0,0) && beta == (1,0)` | 直接返回 `ACLBLAS_STATUS_SUCCESS`，不读取 `AP`/`x`/`y` |

- `alpha == (0,0) && beta != (1,0)` 时走纯缩放路径，不读取 `AP` 和 `x`（即使 `x` 含 `NaN` 也不污染结果）；若 `beta == (0,0)` 则直接对 `y` 的逻辑元素清零，不读旧 `y`。
- 调用方需保证 `y` 可写区与 `AP`、`x` 可读区不重叠。

### 2.3 任务拆解

| 模块 | 主要工作 |
| --- | --- |
| Host 接口层 | 参数与顺序校验、Host/Device 标量判定、quick return 与纯缩放分派、AIV 核数/UB 查询、双路径 tiling 规划与 kernel 发射 |
| Tiling 结构 | 定义 `ChpmvTilingData`（`n`、`uplo`、64 位步长起点、多核分块区间、是否走缩放/分块归约、workspace 与 tile 参数） |
| Kernel 计算层 | 压缩矩阵列连续双贡献（列点积 + 列 AXPY 累加）kernel、分块/二维行带归约、无冲突写回与纯缩放快速路径 |
| 测试与自验层 | `test/spmv/chpmv/arch22/` GTest 用例、1000 条精度用例（`n` 至 8192）与 200 条 910B3 `msprof op` 性能采集 |
| 文档与交付层 | 设计文档、`blas/spmv/README.md` 更新、`task_submission` 自测材料与 PR 合入 |

## 三、详细设计（required）

### 3.1 数学定义与单侧存储双贡献展开

0-based 索引下，向量逻辑地址采用 64 位整数计算：

$$
p_x(i) = x_{\text{start}} + i \cdot incx, \qquad p_y(i) = y_{\text{start}} + i \cdot incy
$$

对于第 $j$ 列存储的压缩段，记压缩起始位置 $base(j)$：

- **上三角（`ACLBLAS_UPPER`）**：存储 $A_{i,j}$ ($0 \le i \le j$)，$base(j) = \frac{j(j+1)}{2}$。对矩阵-向量乘 $z = A x$，列 $j$ 的单次连续读取同时产生两类贡献：
  1. **列内 AXPY 贡献（对 $0 \le i < j$）**：$z_i \mathrel{+}= A_{i,j} \cdot x_j$（写向行 $0 \dots j-1$）；
  2. **共轭点积贡献（对行 $j$）**：$z_j \mathrel{+}= \operatorname{Re}(A_{j,j}) \cdot x_j + \sum_{i=0}^{j-1} \overline{A_{i,j}} \cdot x_i$（汇总至单点 $z_j$）。
- **下三角（`ACLBLAS_LOWER`）**：存储 $A_{i,j}$ ($j \le i < n$)，$base(j) = jn - \frac{j(j-1)}{2}$。列 $j$ 的单次连续读取同样产生两类贡献：
  1. **共轭点积贡献（对行 $j$）**：$z_j \mathrel{+}= \operatorname{Re}(A_{j,j}) \cdot x_j + \sum_{i=j+1}^{n-1} \overline{A_{i,j}} \cdot x_i$；
  2. **列内 AXPY 贡献（对 $j < i < n$）**：$z_i \mathrel{+}= A_{i,j} \cdot x_j$。

最终统一执行复数缩放与原值叠加：

$$
y_k \leftarrow \begin{cases} \alpha \cdot z_k, & \beta = (0,0) \\ \alpha \cdot z_k + \beta \cdot y_k, & \beta \neq (0,0) \end{cases}
$$

**核心优势**：若按行并行去收集 $A_{i,j}$，另一半矩阵需要跨列跳跃寻址（步长随列号二次变化），在 NPU HBM 上会退化为极低效的离散标量读；而按**列块遍历 + 双贡献累加**，每一列 `AP` 仅需**顺序连续读取一次**，带宽利用率接近理论峰值！

### 3.2 多核并行与无冲突归约设计

单次顺序读 `AP` 会对局部 $z$ 产生两类写更新（点积归约至 $z_j$、AXPY 累加至 $z_i$），多核并行时必须避免写冲突与高昂的全局原子加：

1. **中小规模（$n \le 4096$，逻辑 `x`、`z_local` 均能常驻 UB）——分核局部累加 + 轻量归约（Split-Column + Reduce）**：
   - 将压缩数组 $M = \frac{n(n+1)}{2}$ 按等元素数切分给 $C$ 个活跃 AIV 核（每个核负责连续列区间 $[colStart_c, colEnd_c)$）。
   - 各核在 UB 中维护私有实/虚局部累加向量 `z_local_r[n]`、`z_local_i[n]`（如 `n = 2048` 仅占 16 KB，`n = 4096` 占 32 KB），并预载入逻辑向量 `x_r[n]`、`x_i[n]`（`n = 4096` 占 32 KB）。
   - 各核顺序连续搬运所属列的 `AP` 分片，一次访存同时完成该列的 `z_local[i] += A[i,j] * x[j]`（向量 `Axpy`）与 `z_local[j] += sum(conj(A[i,j]) * x[i])`（向量乘加 + 归约求和），核内零原子操作。
   - 第一阶段结束时，各核将私有 `z_local` 写至轻量内部 workspace（或按 `C` 核分片矩阵 `[C, n]`），随后执行极短的第二阶段多核向量归约（核间沿 $C$ 维归约求和并应用 $\alpha z + \beta y$ 写回 `y`，对于 `n <= 4096`、$C \le 40$，归约数据量不足 1.28 MB，耗时仅数微秒）。
2. **大规模（$n > 4096$，如 `n = 8192`，单核无法常驻整条 `z_local` 与 `x`）——二维块带划分（2D Panel Tiling）**：
   - 将三角矩阵划分为尺寸为 $B \times B$（如 $B = 256$ 或 $512$）的对角三角块与非对角矩形块。
   - **非对角块 $(I, J)$**：单个块同时读一次压缩列段，分别向输出行块 $I$ 和列块 $J$ 产生局部贡献，写入按块索引的局部缓冲或利用行分片归约。
   - **UB 严格受限**：每次只驻留 `B` 长度的 `x` 子段与 `z` 子段（仅 8～16 KB），保证任意大 `n`（8192 及以上）均可安全运行且保持 `AP` 连续读取。
3. **退化与小规模快路径**：
   - `alpha == (0,0)` 时直接下发轻量 1D 向量缩放 kernel（`y = beta * y` 或清零），完全不读 `AP` 与 `x`。
   - `n <= 128` 极小规模时直接单核在 UB 内一次性加载全部 `AP`、`x`、`y` 完成计算与写回，无 workspace 读写与二次归约开销，对齐 `gpu_ms` 最小 `4.7 us` 的低延迟档位。

### 3.3 总体实现架构

```mermaid
flowchart TD
    A["aclblasChpmv Host 入口"] --> B["按 §2.5 顺序校验参数"]
    B --> C{"n == 0 或 (alpha==0 && beta==1)?"}
    C -->|是| D["直接返回 SUCCESS"]
    C -->|否| E{"alpha == (0,0)?"}
    E -->|是| F["下发纯缩放/清零 Kernel"]
    E -->|否| G["根据 n、UB 容量与 AIV 核数选择路径"]
    G --> H{"n 规模分级"}
    H -->|极小 n| I["单核 UB 全驻留直算，无二次归约"]
    H -->|中小 n| J["等元素切列 + 核内双贡献累加 + 多核规约写回"]
    H -->|大 n| K["2D 列带分块流式计算 + 分块规约写回"]
```

计划新增/完善以下文件：

```text
blas/spmv/arch22/chpmv_tiling_data.h
blas/spmv/arch22/chpmv_kernel.h
blas/spmv/arch22/chpmv_kernel.cpp
blas/spmv/arch22/chpmv_host.cpp
test/spmv/chpmv/arch22/chpmv_npu_wrapper.h
test/spmv/chpmv/arch22/chpmv_test.cpp
test/spmv/chpmv/arch22/chpmv_test.csv
```

同时更新 `blas/spmv/README.md` 的 Atlas A2/A3 支持矩阵。

#### 3.3.1 Host 侧设计

1. 按 §2.2 校验顺序完成全部合法性检查，返回对应错误码。
2. 判定 `alpha`/`beta` 的 Host/Device 指针属性；对于 Host 指针快速识别 `alpha == (0,0)`、`beta == (0,0)`、`beta == (1,0)` 特殊组合。
3. 从 `handle` 获取 stream 及内部临时 workspace（若采用两阶段归约，优先复用 handle 托管的设备临时缓冲，不增加用户可见接口参数），确保异步生命周期与 stream 同步安全。
4. 透传 kernel 发射状态码，严禁静默忽略启动错误。

#### 3.3.2 Tiling 设计

| 字段 | 类型 | 用途 |
| --- | --- | --- |
| `apAddr` / `xAddr` / `yAddr` / `wsAddr` | `uint64_t` | GM 基地址与归约中间缓冲地址 |
| `alphaAddr` / `betaAddr` / `alphaVal` / `betaVal` | `uint64_t` / `float[2]` | 标量地址或 Host 标量值 |
| `n` / `uplo` / `mode` | `int32_t` | 阶数、上下三角、路径枚举（极小单核 / 中小分列 / 大规模分块 / 纯缩放） |
| `incx` / `incy` / `xStart` / `yStart` | `int64_t` | 64 位步长与负步长起点 |
| `usedCores` / `tileElems` / `panelSize` | `int32_t` | 活跃 AIV 核数、列分片长度、大 `n` 块带尺寸 |
| `scalarFlags` | `uint32_t` | 标记 `alphaIsZero`、`betaIsZero`、`betaIsOne`、`scalarOnDevice` |

#### 3.3.3 Kernel 侧分级策略

1. **列连续双贡献内核（核心热路径）**：
   - 将当前列的 `AP` 按 `tileElems`（32B 对齐）搬入 UB，解交织为 `a_r, a_i`。
   - 对非对角段：
     - AXPY 更新：`z_r[seg] += a_r * xj_r - a_i * xj_i`，`z_i[seg] += a_r * xj_i + a_i * xj_r`；
     - 共轭点积项：`dot_r += sum(a_r * x_r[seg] + a_i * x_i[seg])`，`dot_i += sum(a_r * x_i[seg] - a_i * x_r[seg])`（注意共轭 $\overline{A_{i,j}} = a_r - i a_i$ 的符号！）。
   - 对主对角元素：显式只取 `a_diag_r`，执行 `dot_r += a_diag_r * xj_r`，`dot_i += a_diag_r * xj_i`，完全屏蔽 `a_diag_i`。
2. **两阶段归约与单次启动融合**：在支持的条件下可使用多核 `CrossCore` 同步或最小化双 kernel 发射（Phase 1 计算局部 `z_local`，Phase 2 按行多核归约并写回 `y`）；注意实测对比单次启动同步开销与极短归约 kernel 开销，选取 910B3 `msprof op` 总 `Task Duration` 更优的方案。
3. **跨步保护**：写回 `y` 时严格按 `p_y(i) = yStart + i * incy` 写入逻辑元素，`abs(incy) > 1` 绝不修改步长空洞；`beta == (0,0)` 时绝不读取 `y` 原值。

### 3.4 数据搬运与内存安全

1. `AP` 与 `x` 全程只读；`AP` 按列连续突发搬运，显著减少随机访存与 L2 Cache 缺失。
2. 针对 `n = 8192`，全量压缩矩阵占用约 $8192 \times 8193 / 2 \times 8 \approx 268.5\text{ MB}$，单核 UB（192 KB）内控制工作集 $\le 160\text{ KB}$，通过分块流式访问稳定运行。
3. 当 `n <= 4096` 时，40 核中间归约缓冲 `[40, 4096]` 复数仅约 `1.28 MB`，显存开销极低。
4. 全部 GM 地址以 `int64_t` 计算，防止 `n = 8192` 与大步长（`127`）相乘溢出。

### 3.5 精度策略

- 全程使用原生 `float32` 计算与累加，不降级为 FP16/HF32。
- 复数共轭点积中采用分段树形向量归约（`ReduceSum`）并在列内维持高精度累加；当列段很短（如 `< 32`）时采用标量顺序累加减少归约引入的误差与开销。
- 主对角元素虚部严格按 `0.0f` 参与运算，避免输入对角含非零值或 `NaN` 时破坏 Hermitian 语义。
- `beta = (0,0)` 分支物理绕过 `y` 读取，`alpha = (0,0)` 分支物理绕过 `AP` 与 `x` 读取，彻底杜绝 `0 * NaN` 污染。

### 3.6 硬件资源使用

| 硬件资源 | 使用方式 | 瓶颈与优化重点 |
| --- | --- | --- |
| AIV（Vector 核） | 按等压缩元素数多核并行；列内同时做复数 AXPY 与共轭点积 | 一次读 `AP` 复用两次计算，将算术强度翻倍，贴近内存带宽极限 |
| UB（192 KB/核） | 存放 SoA `x`/`z_local`（中小规模）或块带缓冲（大规模）与双缓冲 `AP` | 避免重复搬运 `x` 与 `AP`，UB 占用控制在 160 KB 内 |
| MTE2 / MTE3 | `AP` 连续列流式搬入、局部 `z` 写回与最终 `y` 写回 | `chpmv` 为强访存受限算子，消除跨列离散读和原子写争用是性能达标关键 |
| GM | 保存输入 `AP`、`x`、原地 `y` 及少量归约缓冲 | 对大规模用例总数据量可达 268 MB，顺序读保证 HBM 带宽高利用 |

## 四、可维可测分析

### 4.1 测试环境与基准

| 项目 | 计划配置 |
| --- | --- |
| 目标硬件 | Atlas 800T A2（Ascend 910B3，正式性能测试设备）及 Atlas A3 |
| CANN 版本 | CANN 9.1.0 |
| 精度参考 | Netlib BLAS 3.10.0 `cblas_chpmv`（`CblasColMajor`），实部与虚部分别比对 |
| 性能采集（正式） | `msprof op` 采集 kernel `Task Duration(us)`，warmup 5 次 + 连续 10 次有效采样取平均 |
| 性能交叉验证 | GTest `TC_PF` 输出 `[PERF] case=<name> ... avg_us=<val>`，`verify_performance.py` 辅助回归 |

### 4.2 精度验收

| 指标 | 要求（`COMPLEX64` 实部/虚部均按 `FLOAT32` 分量独立判定） |
| --- | --- |
| `rtol` / `atol` | $2^{-13} \approx 1.2207 \times 10^{-4}$ |
| `required_matched_ratio` | $\ge 0.99$ |
| `max_abs_error_limit` | $\le 10^{-2}$ 或 $\le 32 \times \text{ULP}$ |
| 附加一致性 | `AP`/`x` 只读不变；`y` 步长空洞哨兵不被修改；`AP` 对角虚部非零或含 `NaN` 时结果不受影响 |

### 4.3 性能目标

以下为任务包 `test_cases/gpu_baseline.csv`（200 条用例，GPU kernel-only 耗时）的统计特征与正式验收门槛，**并非当前实测结果**：

| 指标 | 任务包基线统计（200 条 `gpu_ms`） | NPU 910B3 正式目标（`msprof op`） |
| --- | --- | --- |
| 最小 `gpu_ms` | `0.0047 ms`（`4.7 us`） | `<= 5.88 us` |
| 中位 `gpu_ms` | `0.6170 ms`（`617.0 us`） | `<= 771.25 us` |
| 最大 `gpu_ms` | `1.5271 ms`（`1527.1 us`） | `<= 1908.9 us` |
| 正式通过判据 | 逐条对比 `gpu_baseline.csv` | 全部 200 条用例满足 `NPU_kernel_ms <= 1.25 * gpu_ms`（即 `>= 0.8x` GPU kernel 性能） |

### 4.4 功能用例设计

以任务包 1000 条精度全量用例 + 200 条性能子集为主，覆盖以下关键测试维度：

| 测试类别 | 覆盖点 |
| --- | --- |
| 三角与规模 | `ACLBLAS_UPPER` / `ACLBLAS_LOWER`；`n ∈ {0,1,2,3,5,7,16,31,32,33,63,64,65,127,128,129,255,256,511,512,1023,1024,2047,2048,4095,4096,8191,8192}` |
| 标量覆盖 | `alpha ∈ {(0,0),(1,0),(0,1),±1e4}` 与随机复数；`beta ∈ {(0,0),(1,0)}` 与随机复数 |
| 步长覆盖 | `incx/incy ∈ {±1, ±2, ±3, 7, 8, 16, 31, 64, 127}`，校验负步长及 `y` 空洞哨兵保护 |
| 特殊语义 | `AP` 对角虚部非零/含 `NaN`（验证忽略）；`alpha=(0,0) && beta=(1,0)` 不读 `x`；`beta=(0,0)` 且 `y` 含 `NaN` 不读旧 `y` |
| 负向校验 | `handle=nullptr`、非法 `uplo`（`INVALID_ENUM`）、`n<0`、`incx/incy=0`、`alpha/beta=nullptr`、`n=0` 叠加非法结构参数（不豁免） |
| 数值分布 | `[-5,5]` 均匀（50%）与 `N(0,1)` 正态（50%），以及合法位置中的 `Inf`/`NaN` 传播用例 |

### 4.5 调试与定位能力

- Host 参数校验失败时输出具体非法参数名及取值，Debug 日志记录选定路径（极小单核 / 中小分列 / 大规模 2D 分块 / 纯缩放）及 `usedCores`。
- 针对共轭符号与上下三角映射问题，使用非对称纯虚矩阵小用例逐元素与 `cblas_chpmv` 对拍，快速隔离共轭符号错误。
- 使用 `msprof op` 分段统计两阶段耗时（若采用两阶段）及 MTE2/Vector 利用率，指导块尺寸与路径切换阈值调优。

### 4.6 兼容性与维护性

1. 复用 `include/cann_ops_blas.h`（L161）既有接口声明与状态码约定。
2. `arch22` 实现完全隔离在 `blas/spmv/arch22/`，不修改 `arch35` 实现。
3. 上/下三角共享核心复数双贡献计算与归约代码，仅通过索引生成器区分 `UPPER`/`LOWER`，降低维护成本。

## 五、交付件与计划

| 阶段 | 交付内容 | 完成标准 |
| --- | --- | --- |
| 设计阶段 | 本设计文档与设计文档 PR | 社区评审通过并合入 `cann-ops-competitions` |
| 基础实现 | `blas/spmv/arch22/chpmv_*` Host/Tiling/Kernel | 910B3 编译通过，全量边界与小规模精度对齐 `cblas_chpmv` |
| 精度自验 | `test/spmv/chpmv/arch22/` 与 1000 条精度用例（含 `n=8192`） | 实部/虚部 100% 满足 `rtol=atol=2^-13` 验收标准 |
| 性能优化 | 一次读双贡献、极小单核直算、大 `n` 2D 分块与双缓冲 | 200 条性能用例 `msprof op` 全部达标（`<= 1.25x gpu_ms`） |
| 验收交付 | `task_submission/` 完整报告日志与 `cann/ops-blas` PR | 通过社区验收并完成合入 |

## 六、风险与应对

| 风险 | 影响 | 应对措施 |
| --- | --- | --- |
| 按行直接收集对称另一半导致跨列离散读 | HBM 带宽利用率暴跌，大 `n` 性能远低于 0.8× GPU | 坚持按列连续单次读 `AP` + 双贡献累加，将访存全部转化为顺序突发读 |
| `n = 8192` 时 `x` 与 `z_local` 超出单核 UB | 强行全量驻留会导致 UB 溢出或编译/运行失败 | 为 `n > 4096` 提供 2D 列带分块流式路径，确保任意大 `n` 在 160 KB UB 内运行 |
| 归约阶段额外发射延迟拖慢中小用例 | `gpu_ms` 小用例耗时仅几微秒，双 kernel 发射开销显著 | 极小 `n` 走单核全驻留无归约路径；中等 `n` 实测单 kernel 核间同步 vs 轻量归约优劣 |
| 大 `n` 累加长度达 8192 产生浮点舍入累积 | 极端病态输入可能触发精度边界 | 保持全程 `float32` 向量树形归约，不降精；必要时评估对长列归约做分段累加降低误差 |
| `beta = (0,0)` 时误读含 `NaN` 的旧 `y` | 产生 `0 * NaN = NaN` 导致特殊用例失败 | 显式以 `betaIsZero` 分支物理跳过 `y` 加载 |

## 七、评审检查项

- [ ] 公共接口签名与 `include/cann_ops_blas.h`（L161）一致，无私有 API。
- [ ] 参数校验顺序严格对齐任务书 §2.5，`n = 0` 不豁免结构参数校验。
- [ ] 上/下三角共轭符号正确（存储项不共轭，镜像项取共轭），主对角元素虚部被完全忽略。
- [ ] `alpha = (0,0)`、`beta = (0,0)`、`beta = (1,0)` 特殊分支均不产生无效读取或 `NaN` 污染。
- [ ] 覆盖 `n = 8192` 大规模 UB 安全回退与极小 `n` 低延迟路径。
- [ ] `msprof op` 正式口径与 GTest `[PERF] avg_us` 辅助口径严格区分，文档未将目标值写为实测值。
