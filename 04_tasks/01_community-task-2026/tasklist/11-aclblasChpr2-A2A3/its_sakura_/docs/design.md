# 一、需求背景

## 1.1 需求来源

本项目对应昇腾社区 11 月任务“aclblasChpr2算子开发（A2/A3）”，目标是在 Atlas A2 / Atlas A3 系列 NPU 上基于 `ops-blas` 开源仓实现单精度复数（`COMPLEX64`）Hermitian 压缩存储矩阵的秩-2 更新算子 `aclblasChpr2`，并与 cuBLAS `cublasChpr2` 的功能、参数语义及错误处理保持对齐。

- 任务中心地址：`https://www.hiascend.com/activities/task-center/details/7a1275ee6b654459957fc27c8dde32b0`
- 正式任务书：`aclblasChpr2_AtlasA2_A3_task_doc.md`
- 任务书及测试附件：`https://www.hiascend.com/p/resource/202611/f53c06f0f5424111989b19e7f12fe444.zip`（SHA-256：`AA7244B8284CEF52A79AD050BA9044B12A61ADCF0F0B131989CC9EA82B95A194`）

## 1.2 背景介绍

Hermitian 秩-2 更新（HPR2）用于计算：

$$\text{AP} \leftarrow \alpha x y^H + \overline{\alpha} y x^H + \text{AP}$$

由于两项更新互为共轭转置，结果矩阵满足 Hermitian 共轭对称性（$A = A^H$），因此只需按列主序紧致存储上三角或下三角的 $P = \frac{n(n+1)}{2}$ 个复数元素，无需前导维度参数 `lda`。

### 1.2.1 aclblasChpr2 实现优化

`ops-blas` 仓采用句柄式（handle + stream）直调 Ascend C kernel 的工程模式，不涉及 TBE 算子、图算子信息库或 ACLNN executor：

- **arch35 参考实现**（`blas/spr2/arch35/chpr2_host.cpp`、`chpr2_kernel.cpp`）：采用 SIMT 核函数按 packed 区间分块，结合二分定位列号与列系数缓存完成更新。
- **arch22 现有实现**（`blas/spr2/arch22/chpr2_host.cpp`、`chpr2_kernel.cpp`）：已基于 SIMD AIV 向量流水线与 `TPipe` 缓冲区实现直调计算，但对照任务书仍需补齐以下关键点：
  1. **校验顺序与错误码对齐**：现有 `arch22/chpr2_host.cpp` 在 `n == 0` 时直接返回 `ACLBLAS_STATUS_SUCCESS` 而未先校验 `alpha`/`uplo`/`incx`/`incy`，且非法 `uplo` 返回 `ACLBLAS_STATUS_INVALID_VALUE`；需调整为任务书 §2.5 规定的顺序，并将非法 `uplo` 统一返回 `ACLBLAS_STATUS_INVALID_ENUM`。
  2. **Host/Device 标量支持**：现有实现直接解引用 `*alpha`（仅支持 Host 指针），需接入共享 helper `ReadScalarFromHostOrDevice` 以同时兼容 Host 与 Device 端 `alpha` 标量。
  3. **分核与核内切分优化**：评估按列蛇形分配（`numBlocks = min(n, aivCoreNum)`）与按 packed 元素区间均衡切分的差异，优化小规模与长短列不均场景下的访存与核间负载均衡。

### 1.2.2 标杆算子现状分析

功能与性能标杆为 NVIDIA cuBLAS `cublasChpr2`，CPU 侧数值精度 golden 由 Netlib BLAS 3.10.0 的 `cblas_chpr2`（参考 `chpr2.f`）生成。

#### 1.2.2.1 标杆支持的数据类型和数据格式

| 参数/对象 | 数据类型 | 存储位置与布局 | 逻辑规模与访问说明 |
| --- | --- | --- | --- |
| `alpha` | `COMPLEX64`（2×FP32） | Host 或 Device 标量指针 | 1 个复数元素，只读 |
| `x`、`y` | `COMPLEX64` | Device 一维连续/跨步缓冲区 | 逻辑长度 `n`，物理跨度 $1 + (n - 1)\cdot|\text{inc}|$ |
| `AP` | `COMPLEX64` | Device 一维列主序 packed 缓冲区 | $P = n(n+1)/2$ 个复数元素，原地读写 |

#### 1.2.2.2 标杆算子实现描述

Netlib `chpr2.f` 首先检查 `UPLO`、`N`、`INCX`、`INCY`，若合法性不通过则调用 `XERBLA` 报错；若 `N == 0` 或复数 `ALPHA == (0, 0)` 则直接返回。随后依据 `INCX`、`INCY` 正负确定向量起始下标，逐列遍历矩阵：

1. 若当前列标量 $x_j$ 与 $y_j$ 均为 $(0, 0)$，跳过非对角计算，仅将对角元素 $A_{jj}$ 的虚部清零；
2. 否则预计算列系数 $t_1 = \alpha \cdot \overline{y_j}$ 与 $t_2 = \overline{\alpha \cdot x_j}$，按 `uplo` 对该列非对角元素累加 $x_i t_1 + y_i t_2$；
3. 对角元素保留原实部并加上 $\operatorname{Re}(x_j t_1 + y_j t_2)$，虚部强制置为 `0.0f`。

#### 1.2.2.3 标杆算子实现流程图

```mermaid
flowchart TD
    A["入口：Netlib CHPR2"] --> B{"UPLO、N、INCX、INCY 是否合法？"}
    B -->|否| E["调用 XERBLA 并返回"]
    B -->|是| C{"N == 0 或 alpha == (0,0)？"}
    C -->|是| Z["直接返回（Quick Return）"]
    C -->|否| D["计算 x/y 起始偏移与列起始位置"]
    D --> F{"是否还有未处理列 j？"}
    F -->|否| Z
    F -->|是| G{"x[j] 与 y[j] 是否均为 (0,0)？"}
    G -->|是| H["保留对角实部，强制对角虚部置 0"]
    G -->|否| I["计算列系数 t1=alpha*conj(yj), t2=conj(alpha*xj)"]
    I --> J["按 uplo 更新当前列：非对角复数累加，对角仅累加实部且虚部置 0"]
    H --> K["推进到下一列"]
    J --> K
    K --> F
```

# 二、需求分析

## 2.1 外部组件依赖

- **基础软件栈**：CANN 9.1.0，依赖 AscendCL（流管理、指针属性查询、D2H 拷贝）及 Ascend C（AIV 矢量指令、`TPipe`、`LocalTensor`、`DataCopy` 等）。
- **验证与采集工具**：精度 golden 由 Netlib CBLAS 3.10.0 `cblas_chpr2`（`CblasColMajor`）提供，GTest 驱动加载 CSV 用例；正式性能验收通过 `msprof op` 采集 `Task Duration(us)`，并与 `gpu_baseline.csv` 中的 `gpu_ms` 对比。

## 2.2 内部适配模块

| 模块路径 | 现有能力 | 本次设计适配重点 |
| --- | --- | --- |
| `include/cann_ops_blas.h` / `include/cann_ops_blas_common.h` | 已声明 `aclblasChpr2` 及 `aclblasComplex`、`aclblasStatus_t` | 直接复用公开 ABI，不新增平行接口 |
| `blas/common/helper/host_utils.h` | 提供 `ReadScalarFromHostOrDevice` 与 `GetAivCoreCount` | 复用以支持 Host/Device `alpha` 标量读取与核数查询 |
| `blas/spr2/arch22/chpr2_host.cpp` / `chpr2_tiling_data.h` | 已有基础校验与按列分核下发 | 重排校验顺序、补齐 `INVALID_ENUM`、接入 `ReadScalarFromHostOrDevice`、优化 tiling |
| `blas/spr2/arch22/chpr2_kernel.h` / `chpr2_kernel.cpp` | 已有 SIMD AIV 核内交错复数乘加与对角清零 | 优化步长窗口搬运、UB 预算约束与负载均衡 |
| `test/spr2/chpr2/arch22/` | 已有基础测试框架 | 适配任务包 1000 精度 + 200 性能 CSV、`RANDOM_GAUSS_0_1` 与 `RANDOM_DIAG_IMAG`、Device 标量与逐例计时 |

## 2.3 需求模块设计

### 2.3.1 Ascend C 算子原型

接口签名保持与 `include/cann_ops_blas.h` 一致：

```cpp
aclblasStatus_t aclblasChpr2(
    aclblasHandle_t handle,
    aclblasFillMode_t uplo,
    int n,
    const aclblasComplex* alpha,
    const aclblasComplex* x, int incx,
    const aclblasComplex* y, int incy,
    aclblasComplex* AP);
```

其中 `aclblasComplex` 由两个连续 `float`（`real`、`imag`）组成，每元素 8 字节。

### 2.3.2 算子相关约束

Host 入口严格按以下优先级顺序校验（均在启动 kernel 或写入 `AP` 前完成）：

| 顺序 | 检查条件 | 返回状态码 / 行为 |
| --- | --- | --- |
| 1 | `handle == nullptr` | `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| 2 | `n < 0` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 3 | `alpha == nullptr` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 4 | `uplo != ACLBLAS_UPPER && uplo != ACLBLAS_LOWER` | `ACLBLAS_STATUS_INVALID_ENUM` |
| 5 | `incx == 0 \|\| incx == INT_MIN \|\| incy == 0 \|\| incy == INT_MIN` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 6 | `n == 0` | `ACLBLAS_STATUS_SUCCESS`（豁免 `x`/`y`/`AP` 判空，不启动 kernel） |
| 7 | `x == nullptr \|\| y == nullptr \|\| AP == nullptr` | `ACLBLAS_STATUS_INVALID_VALUE`（先于零 `alpha` 判断） |
| 8 | `alpha == (0.0f, 0.0f)` | `ACLBLAS_STATUS_SUCCESS`（不读 `x`/`y`/`AP`，不改对角虚部） |
| 9 | 物理跨度检查与核函数下发 | 跨度溢出 `size_t` 返回 `ACLBLAS_STATUS_INVALID_VALUE`；下发失败返回 `ACLBLAS_STATUS_EXECUTION_FAILED` |

# 三、需求详细设计

## 3.1 调用方式

调用方通过 `aclblasCreate` 创建句柄并经 `aclblasSetStream` 绑定执行流，准备 `x`、`y`、`AP`（Device 指针）及 `alpha`（Host 或 Device 指针）后调用 `aclblasChpr2`。

1. Host 侧在完成第 1～7 步校验后，调用 `ReadScalarFromHostOrDevice` 查询 `alpha` 指针属性（`aclrtPointerGetAttributes`）：
   - 若为 Host 指针，直接读取 8 字节复数；
   - 若为 Device 指针，在 `handle->stream` 上执行异步 D2H 拷贝至调用独占的 Host 缓冲并同步该流，再判断是否为零标量。
2. 若 `alpha` 非零，将 `alphaReal`、`alphaImag` 按值写入 `Chpr2TilingData`，在 `handle->stream` 上异步发射 `chpr2_kernel_do`。调用方在读取 `AP` 前需自行同步流。

## 3.2 需求总体设计

采用 0 基下标。对 $n \times n$ Hermitian 矩阵，总压缩元素数 $P = \frac{n(n+1)}{2}$，列 $j$（$0 \le j < n$）起始偏移 $s(j)$ 与元素映射如下：

| `uplo` 模式 | 行范围 | 列起始偏移 $s(j)$ | $A(i, j)$ 在 `AP` 中的下标 | 对角 $A(j, j)$ 下标 |
| --- | --- | --- | --- | --- |
| `ACLBLAS_UPPER` | $0 \le i \le j$ | $\frac{j(j+1)}{2}$ | $s(j) + i$ | $s(j) + j$ |
| `ACLBLAS_LOWER` | $j \le i < n$ | $\frac{j(2n - j + 1)}{2}$ | $s(j) + i - j$ | $s(j)$ |

### 3.2.1 Host 侧设计

对于 $n > 0$，向量跨度以 `uint64_t` 计算：$V(d) = 1 + (n - 1) \cdot |d|$，并在计算前校验 $P$、$V(\text{incx})$、$V(\text{incy})$ 均不超过 `SIZE_MAX / sizeof(aclblasComplex)`，防止 32 位整型或 `size_t` 溢出。

#### 3.2.1.1 分核策略

- 现有 `arch22/chpr2_host.cpp` 取 `numBlocks = min(n, aivCoreNum)`，核内按蛇形列号 `Chpr2ColOf(blockIdx, ordinal, numBlocks)` 分配整列。该策略逻辑简洁且无跨核写冲突，但在小 $n$ 或大 $n$ 尾轮时存在长短列负载不均。
- 优化方向：结合 `GetAivCoreCount()` 获取的核数 $C$，在满足 `AP` 写边界（32B 对齐/复数边界）前提下，比较按 packed 区间 `[begin, end)` 近似等元素数切分与蛇形列分配的性能表现；若切分后某核仅含单列内部片段，则通过二分定位起始列并依次递增列首，确保每个 `AP` 元素仅由唯一核写入，无需核间原子操作或归约。

#### 3.2.1.2 数据分块和内存优化策略

- **UB 预算与缓冲复用**：`arch22` 现有实现定义 `CHPR2_ARCH22_TILE_ROWS = 1024`、`CHPR2_BUF_FLOATS = 2112`、`CHPR2_ARCH22_WIN_MAX_CPLX = 4096`。单个行 tile 最多处理 `T <= 1024` 个复数元素（32 的倍数对齐），交错工作区与索引表复用同一 `TPipe` 生命周期内的局部缓冲，确保总 UB 占用严格低于当前芯片单核 UB 上限。
- **GM 空间**：原地更新 `AP`，额外 GM workspace 为 `0` 字节；Device 标量暂存仅在 Host 侧分配 8 字节临时空间。

#### 3.2.1.3 tilingKey 规划策略

`Chpr2TilingData` 由 Host 按值传给 Kernel，包含 `n`、`uplo`、`numBlocks`、`alphaReal`、`alphaImag`、`incx`、`incy` 等字段。Kernel 内部依据 `uplo`（上/下三角）与步长模式（单位步长 `+1`、反向单位步长 `-1`、小跨度窗口抽取、大跨度分段直取）走对应计算分支，无需图编译态 `tilingKey` 注册。

### 3.2.2 Kernel 侧设计

#### 3.2.2.1 Kernel 实现描述

1. **向量下标与列系数**：负步长时逻辑下标 $k$ 映射到物理下标 $(n - 1 - k)\cdot|\text{inc}|$。对列 $j$ 读取 $x_j, y_j$：若两者均为 $(0, 0)$，跳过非对角乘加，仅将对角虚部置 `0.0f`（避免 `0 * NaN` 污染非对角结果）；否则计算 $t_1 = \alpha \overline{y_j}$、$t_2 = \overline{\alpha x_j}$。
2. **行向量搬运**：
   - `inc == 1`：连续 `DataCopy` 整块搬入 UB；
   - `inc == -1`：正向搬入物理连续窗后在 UB 内逆序重排；
   - 其它非单位步长：当物理跨度不超过 `CHPR2_ARCH22_WIN_MAX_CPLX` 时连续读取窗口并在 UB 抽取，超大跨度则按有效元素逐段读取，严禁越界访问声明跨度之外的 GM 地址。
3. **复数乘加与对角修正**：采用 FP32 交错向量指令（先拆实虚部或使用工作步距重排索引表）计算 $(x_i \cdot t_1) + (y_i \cdot t_2) + \text{AP}_{\text{old}}$，全程保持 FP32 精度。对角位置仅累加实部，虚部强制写回 `0.0f`。
4. **流水线同步**：通过 `TPipe` 显式管理 `MTE2_V`、`V_MTE3`、`MTE3_MTE2` 等硬件事件同步，保证数据搬入、向量计算与写回顺序正确且无数据竞争。

#### 3.2.2.2 Ascend C 实现流程图

```mermaid
flowchart TD
    A["Host 入口：按顺序校验 handle/n/alpha/uplo/incx/incy"] --> B{"校验是否通过？"}
    B -->|否| E["返回对应错误码"]
    B -->|是| C{"n == 0？"}
    C -->|是| Z["直接返回 ACLBLAS_STATUS_SUCCESS"]
    C -->|否| D{"x、y、AP 是否均非空？"}
    D -->|否| E
    D -->|是| F["ReadScalarFromHostOrDevice 获取 alpha"]
    F -->|失败| E
    F -->|成功| G{"alpha == (0,0)？"}
    G -->|是| Z
    G -->|否| H["校验跨度并计算分核与 Tiling 参数"]
    H -->|溢出| E
    H -->|正常| I["在 handle->stream 发射 chpr2_kernel_do"]
    I --> J["AIV 核内构建索引表并按分核策略遍历列/行 Tile"]
    J --> K{"当前列 xj, yj 全零？"}
    K -->|是| L["仅将本列对角虚部清零"]
    K -->|否| M["按步长策略搬入 x/y 与 AP，FP32 向量复数乘加，对角虚部置 0"]
    L --> N["MTE3 写回 GM，同步事件并进入下一段"]
    M --> N
    N --> O["全部任务完成，流同步后结果可读"]
```

#### 3.2.2.3 与标杆流程的差异及原因

1. **多核并行与向量化**：Netlib `chpr2.f` 为单线程逐列标量循环；Ascend C 版本将列或 packed 区间并行映射到多个 AIV 核，并在 UB 内通过矢量指令批量处理行 tile，同时保持相同的分支与对角置零语义。
2. **错误码与异步语义**：非法 `uplo` 按 `ops-blas` 约定返回 `ACLBLAS_STATUS_INVALID_ENUM`（cuBLAS 为 `INVALID_VALUE`）；Kernel 采用异步流下发，且支持 `alpha` 的 Device 指针读取。

## 3.3 支持硬件

| 硬件系列 | 架构代号 | 说明 |
| --- | --- | --- |
| Atlas A2 系列（含 Atlas 800T A2 / 910B3） | `arch22` | 正式精度与性能验收主设备（`ascend910b3`） |
| Atlas A3 系列（含 Atlas 800T A3） | `arch22` | 同架构适配，运行时动态查询 AIV 核数 |

## 3.4 算子约束限制

- 仅支持 `COMPLEX64`（实部/虚部均为 `FLOAT32`），不支持广播与通用非连续视图（仅支持 `incx`/`incy` 步长语义，且禁止 `0` 与 `INT_MIN`）。
- 原地更新 `AP`，调用方需确保 `AP` 写区间与 `x`、`y` 读区间不重叠，且物理内存长度满足 $n(n+1)/2$ 与 $1 + (n-1)|\text{inc}|$。
- 输入允许包含 `Inf`/`NaN` 及非零对角虚部测试场景，算子按公式自然运算并在计算后强制对角虚部置零；`n == 0` 或 `alpha == (0, 0)` 时逐字节保留 `AP`。

# 四、特性交叉分析

| 交叉维度 | 重点验证场景与处理策略 |
| --- | --- |
| 空阶 × 多重非法参数 | `n=0, uplo=999, incx=0` 需优先返回 `ACLBLAS_STATUS_INVALID_ENUM`；`n=-1, uplo=999` 优先返回 `ACLBLAS_STATUS_INVALID_VALUE`；合法 `n=0` 允许 `x/y/AP` 为空指针 |
| 零 `alpha` × 指针校验 | `alpha=(0,0)` 且 `y=nullptr` 必须返回 `ACLBLAS_STATUS_INVALID_VALUE`；全指针合法且 `x/y` 含 `NaN` 或 `AP` 对角虚部非零时，须直接返回成功且 `AP` 逐字节不变 |
| 三角模式 × 负/大步长 | `UPPER`/`LOWER` 分别叠加正负混合步长（如 `incx=-2, incy=3`）与大步长（`7, 8, 16, 31, 64, 127`），确保物理孔洞与 `AP` 前后保护区不被踩踏 |
| 标量位置 × 异步流 | 同流写入 Device `alpha` 后紧接调用 `aclblasChpr2`，验证 D2H 同步正确性及流异步执行语义 |

# 五、可维可测分析

## 5.1 精度标准/性能标准

- **用例规模与分布**：任务书附件 `test_cases/chpr2_test.csv` 共包含 1200 条用例（1000 条精度与边界用例 + 200 条 `TC_PF` 性能用例），涵盖 `L0`（4）、`SQ`（68）、`AB`（16）、`INC`（72）、`ST`（8）、`FL`（18）、`CV`（16）、`ED`（29）与 `EX`（769）。输入包含 50% 均匀分布 `[-5, 5]`（`RANDOM_NORM_5_5`）、50% 正态分布 `N(0, 1)`（`RANDOM_GAUSS_0_1`）及对角非零虚部（`RANDOM_DIAG_IMAG`）、`Inf`/`NaN` 等特殊值。
- **精度标准**：以 CPU Netlib `cblas_chpr2`（`CblasColMajor`）为 golden，实部与虚部分别比对，满足 CANN `FLOAT32` 混合容差标准：
  - `rtol = 2^-13`（约 `1.2207e-4`），`atol = 2^-13`（约 `1.2207e-4`）；
  - `matched_ratio >= 0.99` 且有限点 `max_abs_error <= max(0.01, 32 * ULP)`；
  - 对角元素虚部严格为 `0.0f`。
- **性能标准**：在 Atlas 800T A2（910B3）上使用 `msprof op` 采集 `OpBasicInfo.csv` 中的 `Task Duration(us)`，warmup 5 次后连续采样 10 次取算术平均，要求单用例平均耗时 $\le 1.25 \times \text{gpu\_ms}$（即达到 `test_cases/gpu_baseline.csv` 中 GPU kernel-only 耗时的 0.8 倍以上）。`verify_performance.py` 的 `aclrtEvent` 计时仅作快速回归参考，正式验收以 `msprof op` 为准。

## 5.2 兼容性分析

- 本次设计完全沿用 `include/cann_ops_blas.h` 既有的 `aclblasChpr2` 公开签名与 `aclblasComplex` 结构定义，保持与 `ops-blas` 上下游调用完全兼容。
- 针对 `n == 0` 校验顺序及非法 `uplo` 返回 `ACLBLAS_STATUS_INVALID_ENUM` 的修正，是严格对齐任务书 §2.4–2.5 与 `ops-blas` 统一枚举错误约定，不影响所有合法参数路径的既有行为。
