# aclblasChpr2 算子（Atlas A2/A3）设计文档

| 项目 | 内容 |
| --- | --- |
| 任务名称 | 11月社区任务-aclblasChpr2算子开发（A2/A3） |
| 任务编号 | 2026 年 11 月 25 日社区任务 |
| 贡献者目录 | `monoid1014` |
| 目标仓库 | `cann/ops-blas` |
| 目标架构 | Atlas A2/A3，`arch22`（`DAV_2201`） |
| CANN 版本 | 9.1.0 |
| 文档状态 | 设计阶段；功能、精度与性能数据待编码及真机验证 |

## 一、需求背景（required）

### 1.1 需求来源

本任务来自 2026 年 11 月 25 日 CANN 社区算子开发活动，目标是在 `cann/ops-blas` 仓库中补齐并完善 Atlas A2/A3（`arch22`）平台上的单精度复数 Hermitian 压缩存储秩-2 更新算子 `aclblasChpr2` 实现与自验测试工程，对标 cuBLAS `cublasChpr2` 语义与性能标准。

- [任务详情页](https://www.hiascend.com/activities/task-center/details/7a1275ee6b654459957fc27c8dde32b0)
- [任务讨论帖](https://gitcode.com/cann/ops-blas/discussions/87)
- [设计文档提交参考 PR #1960](https://gitcode.com/cann/cann-ops-competitions/pull/1960)
- [ops-blas 仓库](https://gitcode.com/cann/ops-blas)
- [Netlib CHPR2 参考语义](https://www.netlib.org/blas/chpr2.f)

设计文档提交路径：

```text
04_tasks/01_community-task-2026/tasklist/11-aclblasChpr2-A2A3/monoid1014/docs/design.md
```

算子实现与测试计划目录：

```text
blas/spr2/arch22/
test/spr2/chpr2/arch22/
```

### 1.2 背景与价值

`CHPR2`（Complex Hermitian Packed Rank-2 Update）是 BLAS Level 2 中的单精度复数 Hermitian 压缩存储秩-2 更新算子，用于对 $n \times n$ 的 Hermitian 复数矩阵 $A$ 执行原地秩-2 更新：

$$
A \leftarrow \alpha x y^{H} + \bar{\alpha} y x^{H} + A
$$

其中 $\alpha \in \mathbb{C}$ 为单精度复数标量，$x, y \in \mathbb{C}^{n}$ 为单精度复数向量，$A$ 仅以压缩（packed）格式保存上三角或下三角共 $\frac{n(n+1)}{2}$ 个复数元素，另一半由共轭对称性 $A = A^{H}$ 隐含。相比稠密存储 $O(n^{2})$，压缩格式可减少近 50% 的显存占用与访存带宽，广泛应用于线性代数分解（如三对角化 `CHETRD` / `CHPTRD`）、量子化学哈密顿量更新、雷达信号处理与协方差矩阵迭代更新等场景。

### 1.3 仓库现状

经核对上游 `cann/ops-blas` 仓库 `master` 分支：

- 公共头文件 `include/cann_ops_blas.h`（约 L515）已存在 `aclblasChpr2` 公开接口声明，本任务无需修改头文件，严禁定义私有平行 API。
- `blas/spr2/arch35/` 已具备 `chpr2_host.cpp`、`chpr2_kernel.cpp`、`chpr2_kernel.h`、`chpr2_tiling_data.h` 等 Ascend 950PR 参考实现，可用于对齐公共语义、参数校验和工程组织，但不得照搬依赖 `arch35` 专属硬件特性的代码。
- `blas/spr2/arch22/` 已有同族 `sspr2_*` 与 `chpr2_*` 文件，本任务需严格对照 11 月 25 日任务书的校验顺序、`n = 0` 结构校验不豁免、负步长与 `INT_MIN` 防护、对角虚部强制清零、1000 条精度用例及 Atlas 800T A2（910B3）200 条性能基线（`<= 1.25x gpu_ms`）完成 `arch22` 实现优化与全量测试补齐。

### 1.4 接口定义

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

| 参数 | 输入/输出 | 类型 | 含义 |
| --- | --- | --- | --- |
| `handle` | 输入 | `aclblasHandle_t` | ops-blas 上下文句柄，携带执行 stream |
| `uplo` | 属性 | `aclblasFillMode_t` | 压缩存储三角模式：`ACLBLAS_UPPER` 或 `ACLBLAS_LOWER` |
| `n` | 属性 | `int` | Hermitian 方阵阶数，要求 `n >= 0` |
| `alpha` | 输入 | `const aclblasComplex*` | 单精度复数标量乘数，支持 Host/Device 指针位置 |
| `x` | 输入 | `const aclblasComplex*` | 设备侧复数向量，逻辑长度 `n`，物理元素数至少 `1 + (n-1)*abs(incx)` |
| `incx` | 属性 | `int` | 向量 `x` 的元素步长，允许任意非零 `int`（`INT_MIN` 除外） |
| `y` | 输入 | `const aclblasComplex*` | 设备侧复数向量，逻辑长度 `n`，物理元素数至少 `1 + (n-1)*abs(incy)` |
| `incy` | 属性 | `int` | 向量 `y` 的元素步长，允许任意非零 `int`（`INT_MIN` 除外） |
| `AP` | 原地输入/输出 | `aclblasComplex*` | 设备侧 Hermitian 压缩矩阵，按列主序存储 `n*(n+1)/2` 个 `aclblasComplex` |

## 二、需求分析（required）

### 2.1 功能需求

1. 完整支持单精度复数 `COMPLEX64`（`aclblasComplex`，实部与虚部各 1 个 `float32`）。
2. 支持 `ACLBLAS_UPPER` 与 `ACLBLAS_LOWER` 两种列主序无间隙压缩存储模式，仅读写指定三角的 `n(n+1)/2` 个元素。
3. 支持任意非零正、负步长 `incx`、`incy`，负步长严格遵循 BLAS 反向遍历语义，且只读取逻辑元素。
4. 保持 Hermitian 结构语义：两项贡献互为共轭转置，更新后所有主对角元素 $A_{j,j}$ 的虚部强制置为 `+0.0f`，即使输入 `AP` 对角虚部非零也不受其污染。
5. 正确处理 `n = 0` 与 `alpha = (0, 0)` 两类合法 quick return，保证不越界访问、不读取无效数据。
6. 通过 `handle` 绑定的 stream 异步下发 kernel，不额外插入阻塞式流同步，不向用户暴露外部 workspace。

### 2.2 参数校验与边界语义

Host 入口严格按照任务书 §2.5 规定的顺序校验，确保 `n = 0` 不豁免任何结构参数错误，且指针校验优先于 `alpha = (0, 0)` quick return：

| 校验序号 | 条件 | 返回状态码 / 处理方式 |
| --- | --- | --- |
| 1 | `handle == nullptr` | 返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| 2 | `n < 0` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 3 | `alpha == nullptr` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 4 | `uplo != ACLBLAS_UPPER && uplo != ACLBLAS_LOWER` | 返回 `ACLBLAS_STATUS_INVALID_ENUM`（ops-blas 约定，区别于 cuBLAS 的 `INVALID_VALUE`） |
| 5 | `incx == 0 \|\| incy == 0 \|\| incx == INT_MIN \|\| incy == INT_MIN` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 6 | `n == 0` | 结构校验全部通过后直接返回 `ACLBLAS_STATUS_SUCCESS`，不引用 `x`/`y`/`AP`、不启动 kernel |
| 7 | `x == nullptr \|\| y == nullptr \|\| AP == nullptr` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 8 | `alpha` 指向 Host 且 `alpha == (0, 0)` | 直接返回 `ACLBLAS_STATUS_SUCCESS`，不读取 `x`/`y`/`AP`（防 `x`/`y` 含 `NaN` 污染） |

补充边界约束：

- 若 `alpha` 位于 Device 内存，可通过指针属性判定后下发至设备侧（或在 kernel 入口完成 `alpha == (0, 0)` 早退），避免在 Host 侧非法解引用设备指针。
- `alpha = (0, 0)` 且 `x`/`y`/`AP` 为空指针时，由于步骤 7 先于步骤 8，必须返回 `ACLBLAS_STATUS_INVALID_VALUE`。
- 调用方需保证 `AP` 的可写区域与 `x`、`y` 的可读区域不重叠；`AP` 初始数据不要求提前满足对角虚部为 0，计算时忽略旧对角虚部并将输出对角虚部置 0。

### 2.3 任务拆解

| 模块 | 主要工作 |
| --- | --- |
| Host 接口层 | 参数与顺序校验、Host/Device 标量指针判别、quick return、AIV 核数与 UB 容量查询、tiling 参数计算与异步 kernel 下发 |
| Tiling 结构 | 定义 `Chpr2TilingData`（维度、三角模式、64 位逻辑起点与步长、压缩区间切分、向量缓存标志、tile 大小与核间任务分布） |
| Kernel 计算层 | 压缩三角元素一维/二维映射、UB 向量缓存与分块流式路径、实虚分离 SIMD 乘加、主对角虚部清零及尾块精确写回 |
| 测试与自验层 | `test/spr2/chpr2/arch22/` GTest 工程、1000 条精度用例（对标 Netlib `cblas_chpr2`）、200 条性能用例与 `msprof op` 采集脚本 |
| 文档与交付层 | 设计文档、`blas/spr2/README.md` 支持矩阵更新、`task_submission` 自测材料与代码合入 PR |

## 三、详细设计（required）

### 3.1 数学定义与压缩存储映射

以下索引均为 0-based。记单精度复数 $z = (z_r, z_i)$，逻辑向量元素 $x_i, y_i$ 的物理索引由 64 位有符号整数计算，防止大步长下 32 位 `int` 溢出：

$$
x_{\text{start}} = \begin{cases} 0, & incx > 0 \\ (n - 1)\cdot(-incx), & incx < 0 \end{cases}, \qquad p_x(i) = x_{\text{start}} + i \cdot incx
$$

$$
y_{\text{start}} = \begin{cases} 0, & incy > 0 \\ (n - 1)\cdot(-incy), & incy < 0 \end{cases}, \qquad p_y(i) = y_{\text{start}} + i \cdot incy
$$

对于每一列 $j \in [0, n-1]$，预计算两个复数标量系数：

$$
t_1(j) = \alpha \cdot \overline{y_j}, \qquad t_2(j) = \bar{\alpha} \cdot \overline{x_j}
$$

则该列中合法行 $i$ 的秩-2 更新项为：

$$
\Delta A_{i,j} = x_i \cdot t_1(j) + y_i \cdot t_2(j)
$$

展开实部与虚部：

$$
\operatorname{Re}(\Delta A_{i,j}) = (x_{i,r} t_{1,r} - x_{i,i} t_{1,i}) + (y_{i,r} t_{2,r} - y_{i,i} t_{2,i})
$$

$$
\operatorname{Im}(\Delta A_{i,j}) = (x_{i,r} t_{1,i} + x_{i,i} t_{1,r}) + (y_{i,r} t_{2,i} + y_{i,i} t_{2,r})
$$

对非对角元素（$i \neq j$）：$A_{i,j}^{\text{new}} = A_{i,j}^{\text{old}} + \Delta A_{i,j}$；
对主对角元素（$i = j$）：由于 $\alpha x_j \overline{y_j} + \overline{\alpha x_j \overline{y_j}} = 2 \operatorname{Re}(\alpha x_j \overline{y_j})$ 为纯实数，严格执行：

$$
\operatorname{Re}(A_{j,j}^{\text{new}}) = \operatorname{Re}(A_{j,j}^{\text{old}}) + \operatorname{Re}(x_j t_1(j) + y_j t_2(j)), \qquad \operatorname{Im}(A_{j,j}^{\text{new}}) = 0.0\text{f}
$$

压缩存储位置（总元素数 $M = \frac{n(n+1)}{2}$，以 64 位整数计算偏移）：

- **上三角（`ACLBLAS_UPPER`）**：列 $j$ 包含行 $i \in [0, j]$，共 $j+1$ 个元素，列起始偏移为 $base(j) = \frac{j(j+1)}{2}$，元素 $A_{i,j}$ 位于 `AP[base(j) + i]`，主对角位于该列末尾 `AP[base(j) + j]`。
- **下三角（`ACLBLAS_LOWER`）**：列 $j$ 包含行 $i \in [j, n-1]$，共 $n-j$ 个元素，列起始偏移为 $base(j) = \frac{j(2n - j - 1)}{2} + j = jn - \frac{j(j-1)}{2}$，元素 $A_{i,j}$ 位于 `AP[base(j) + (i - j)]`，主对角位于该列首元素 `AP[base(j)]`。

### 3.2 核心计算与负载均衡策略

`aclblasChpr2` 的核心特性是 **$\frac{n(n+1)}{2}$ 个输出元素彼此完全独立，无任何写后读依赖，且单列长度呈线性递增/递减的三角形分布**。因此设计重点在于：

1. **等元素数（面积均衡）多核切分**：若按列号均匀分配，首尾核心计算量差异极大；改为将压缩数组总长度 $M = \frac{n(n+1)}{2}$ 按核心数均分为连续区间 $[elemStart_c, elemEnd_c)$，每个 AIV 核通过闭合求根公式（带整型边界修正防浮点误差）定位起始列 $j_0$ 与行偏移，随后顺序遍历所属区间内的列段，彻底消除三角负载不均。
2. **列内零分支跳过与向量化更新**：若某列对应的 $t_1(j) = 0$ 且 $t_2(j) = 0$（且不涉及对角清零或仅需将对角虚部置 0），可跳过该列冗余计算；否则按列内连续元素段以 `float32` 实虚交错/分离（`Deinterleave`/`GatherMask` 或双向量化乘加）方式执行向量更新。
3. **跨规模分层路径**：
   - **小规模驻留路径**（如 `n <= 2048`，逻辑向量 `x` 与 `y` 总字节数 $\le 32\text{ KB}$，远小于 A2/A3 单核 192 KB UB）：每个活跃核在 `Init` 阶段一次性将连续或 gather 后的逻辑向量 `x_r, x_i, y_r, y_i`（SoA 分离布局）预载入 UB，并在 `Process` 阶段循环搬运 `AP` 连续片断进行纯向量 FMA 更新，将 `x/y` 的 GM 读带宽降至 $O(n)$。
   - **大规模分块流式路径**（`n > 2048` 或 UB 预算不足以常驻全量 `x/y`）：按行块长度 `tileElems` 同步流式加载 `AP`、`x[i : i+tile]`、`y[i : i+tile]`，开启双缓冲（Double Buffer）隐藏 MTE2/MTE3 搬运延迟。
   - **极小规模轻量路径**（如 $M \le 256$）：按有效元素数自动收缩 `blockDim` 至 1～数核，避免空核启动开销，压低 `gpu_ms` 下界（低至 `5.1 us`）对应的 kernel 耗时。

### 3.3 总体实现架构

```mermaid
flowchart TD
    A["aclblasChpr2 Host 入口"] --> B["按 §2.5 顺序校验结构参数"]
    B --> C{"n == 0?"}
    C -->|是| D["直接返回 SUCCESS"]
    C -->|否| E["校验 x/y/AP 非空与 alpha 指针位置"]
    E --> F{"Host alpha == (0,0)?"}
    F -->|是| D
    F -->|否| G["查询平台 AIV 核数与 UB 容量，计算 Tiling"]
    G --> H["异步下发 arch22 Kernel"]
    H --> I{"向量 x/y 可常驻 UB?"}
    I -->|是| J["SoA 预加载 x/y + 双缓冲流式更新 AP"]
    I -->|否| K["行分块流式加载 AP/x/y + 双缓冲更新"]
    J --> L["列末/列首主对角元素虚部强制置 0 并写回 GM"]
    K --> L
```

计划新增/完善以下文件：

```text
blas/spr2/arch22/chpr2_tiling_data.h
blas/spr2/arch22/chpr2_kernel.h
blas/spr2/arch22/chpr2_kernel.cpp
blas/spr2/arch22/chpr2_host.cpp
test/spr2/chpr2/arch22/chpr2_npu_wrapper.h
test/spr2/chpr2/arch22/chpr2_test.cpp
test/spr2/chpr2/arch22/chpr2_test.csv
```

同时更新 `blas/spr2/README.md` 的 Atlas A2/A3 支持说明。

#### 3.3.1 Host 侧设计

1. 严格按 §2.2 的 8 步顺序执行参数校验，避免在任何错误路径中解引用空指针或产生负步长取反溢出。
2. 使用 `aclrtPointerGetAttributes` 判定 `alpha` 指针属性：Host 指针直接读值并检查 `alpha == (0, 0)` 快速返回；Device 指针把 `alphaAddr` 与 `alphaIsDevice = 1` 传入 tiling，由 kernel 侧读取并执行设备侧早退。
3. 通过平台查询接口获取当前设备可用 AIV 核数（如 910B3 为 40/48 AIV，禁止硬编码）与单核 UB 容量（`DAV_2201` 典型 192 KB）。
4. 根据 $M = \frac{n(n+1)}{2}$、单核最小有效粒度与 UB 容量计算 `blockDim`、`pathMode`（常驻 vs 流式）及 `tileElems`。
5. 通过 `handle` 获取 `aclrtStream` 并检查 kernel 发射返回值，发射失败时透传错误状态码，杜绝“失败假成功”。

#### 3.3.2 Tiling 设计

| 字段 | 类型 | 用途 |
| --- | --- | --- |
| `apAddr` / `xAddr` / `yAddr` / `alphaAddr` | `uint64_t` | GM 基地址 |
| `alphaReal` / `alphaImag` | `float` | Host 标量值（`alphaIsDevice == 0` 时有效） |
| `n` / `uplo` / `alphaIsDevice` | `int32_t` | 矩阵阶数、三角模式、标量位置标志 |
| `incx` / `incy` / `xStart` / `yStart` | `int64_t` | 64 位步长与逻辑起点偏移 |
| `totalElems` | `int64_t` | 压缩元素总数 $M = n(n+1)/2$ |
| `usedCores` / `baseElemsPerCore` / `tailCores` | `int64_t` | 等元素数多核切分参数 |
| `tileElems` / `cacheXY` / `unitStrideFlag` | `int32_t` | 单次向量分块长度（32B 对齐）、向量驻留开关、单位步长快速标志 |

#### 3.3.3 Kernel 侧分级策略

1. **列连续搬运与实虚分离（SoA）**：`aclblasComplex` 为 8 字节 `(re, im)` 交错排布。每搬入一个 `tileElems`（如 1024 复数 = 8 KB）的 `AP` 分片，通过向量解交织拆分为 `ap_r`、`ap_i` 两个连续 `float32` 向量，执行 4 次 `Axpy`（`ap_r += t1_r * x_r - t1_i * x_i + t2_r * y_r - t2_i * y_i`，`ap_i` 同理），再交织写回 GM。
2. **对角虚部精准置零**：对每一列 `j`，其对角元素位于 `UPPER` 模式的列末或 `LOWER` 模式的列首。若当前 tile 覆盖对角索引，在向量写回前直接将对应 UB 位置的虚部分量写为 `0.0f`（不读旧对角虚部，避免输入对角含 `NaN` 经 `0 * NaN` 残留）。
3. **跨步与负步长处理**：当 `incx == 1`（或 `-1`）时对 `x` 做连续块 `DataCopy`（`-1` 在 UB 内反转）；非单位步长时按 64 位偏移 `p_x(i)` 分批加载并整理为紧凑 SoA 向量，绝不越界访问或写入输入向量。
4. **双缓冲流水**：`AP` 搬入（MTE2）→ 向量解交织与 FMA（Vector）→ 交织与写回（MTE3）通过双缓冲队列重叠，隐藏 HBM 访存延迟。

### 3.4 数据搬运与内存安全

1. `AP` 按压缩区间切分，单核只读写所属 `[elemStart, elemEnd)` 区间内的 `AP` 元素，核间无写地址重叠，无需原子操作或全局同步。
2. 尾块搬运使用 `DataCopyPad` 或精确字节长搬出，确保不覆写紧邻该区间或数组末尾之外的任何字节。
3. UB 内存预算（以 `DAV_2201` 192 KB 为上限预留安全裕量至 160 KB）：
   - 常驻模式（`n <= 2048`）：`x_r/x_i/y_r/y_i` 占 $4 \times 2048 \times 4 = 32\text{ KB}$；`AP` 搬入/搬出双缓冲（`tileElems = 1024` 复数 = 8 KB × 2 × 2 = 32 KB）+ 解交织/计算缓冲（32 KB），总占用约 96 KB，满足 192 KB 约束。
   - 流式模式（`n > 2048`）：`AP`/`x`/`y` 均按 `tileElems = 1024` 复数双缓冲流式搬运，总占用约 112 KB，支持任意合法 `n` 扩展。
4. 全部地址偏移采用 `int64_t` 计算，杜绝 `n = 4096` 叠加 `incx = 127` 或大 `n` 乘积溢出。

### 3.5 精度策略

- 全链路采用原生 `float32` 计算，不引入 FP16/HF32 等降精度中间格式。
- 严格采用单列两项乘加形式 `x_i * (alpha * conj(y_j)) + y_i * (conj(alpha) * conj(x_j))`，与 Netlib `chpr2.f` 逐元素数学定义一致，减小浮点抵消误差。
- 对角元素仅取 `Re(AP_old[diag])` 加上实部更新量，并将虚部显式赋 `0.0f`，避免原对角虚部存在非零值或 `NaN` 导致误差超标。
- `Inf` / `NaN` 按 IEEE-754 正常传播；`alpha = (0, 0)` 快速返回时不触碰 `x`/`y` 避免 `0 * NaN = NaN`。

### 3.6 硬件资源使用

| 硬件资源 | 使用方式 | 瓶颈与优化重点 |
| --- | --- | --- |
| AIV（Vector 核） | 多核按等压缩元素数并行，承担解交织、复数 FMA 与重交织 | 解决三角形列长不均；小 `n` 收缩核数降启动开销 |
| UB（192 KB/核） | 常驻逻辑向量 `x`/`y`（小中规模）与 `AP` 双缓冲分片 | SoA 连续化减少向量 mask 开销，控制总占用 ≤ 160 KB |
| MTE2 / MTE3 | `AP` 连续压缩流式读写与 `x`/`y` 向量加载 | `chpr2` 属于典型访存带宽受限（Memory-bound）算子，最大化 `AP` 连续突发读写长度并隐藏搬运延迟是达成 0.8× GPU 性能的核心 |
| GM | 保存只读 `x`/`y` 与原地覆写 `AP`，无需额外 workspace | 64 位偏移计算，无跨核原子冲突 |

## 四、可维可测分析

### 4.1 测试环境与基准

| 项目 | 计划配置 |
| --- | --- |
| 目标硬件 | Atlas 800T A2（Ascend 910B3，正式性能测试设备）及 Atlas A3 |
| CANN 版本 | CANN 9.1.0 |
| 精度参考 | Netlib BLAS 3.10.0 `cblas_chpr2`（`CblasColMajor`），实部与虚部分别比对 |
| 性能采集（正式） | `msprof op` 采集 kernel `Task Duration(us)`，warmup 5 次 + 连续 10 次有效采样取算术平均 |
| 性能交叉验证 | GTest `TC_PF` 输出 `[PERF] case=<name> ... avg_us=<val>`，`verify_performance.py` 辅助回归 |

### 4.2 精度验收

依据生态算子开源精度标准，本算子输出为 `COMPLEX64`，实部与虚部均按 `FLOAT32` 分量独立判定：

| 指标 | 要求 |
| --- | --- |
| `rtol` / `atol` | $2^{-13} \approx 1.2207 \times 10^{-4}$ |
| `required_matched_ratio` | $\ge 0.99$（满足 $\|actual - golden\| \le atol + rtol \cdot \|golden\|$ 的分量占比） |
| `max_abs_error_limit` | $\le 10^{-2}$ 或 $\le 32 \times \text{ULP}$ |
| 附加一致性 | 对角虚部必须精确为 `0.0f`；`x`、`y` 保持只读不变；`n = 0` / `alpha = 0` 不修改 `AP` |

### 4.3 性能目标

以下为任务包 `test_cases/gpu_baseline.csv`（200 条用例，GPU kernel-only 耗时）的统计特征与正式验收门槛，**并非当前实测结果**：

| 指标 | 任务包基线统计（200 条 `gpu_ms`） | NPU 910B3 正式目标（`msprof op`） |
| --- | --- | --- |
| 最小 `gpu_ms` | `0.0051 ms`（`5.1 us`） | `<= 6.38 us` |
| 中位 `gpu_ms` | `0.1641 ms`（`164.1 us`） | `<= 205.1 us` |
| 最大 `gpu_ms` | `0.9267 ms`（`926.7 us`） | `<= 1158.4 us` |
| 正式通过判据 | 逐条对比 `gpu_baseline.csv` | 全部 200 条用例满足 `NPU_kernel_ms <= 1.25 * gpu_ms`（即 `>= 0.8x` GPU kernel 性能） |

### 4.4 功能用例设计

以任务包 1000 条精度全量用例 + 200 条性能子集（small ≤ 64 KiB / medium ≤ 2 MiB / large > 2 MiB）为核心，并覆盖以下专项：

| 测试类别 | 覆盖点 |
| --- | --- |
| 三角与规模 | `ACLBLAS_UPPER` / `ACLBLAS_LOWER` 全覆盖；`n ∈ {0,1,2,3,5,7,16,31,32,33,63,64,65,127,128,129,255,256,511,512,1023,1024,2047,2048,4095,4096}` |
| 标量与分布 | `alpha ∈ {(0,0),(1,0),(0,1)}` 及随机复数；`x/y/AP` 覆盖 `[-5,5]` 均匀（50%）与 `N(0,1)` 正态（50%） |
| 步长覆盖 | `incx/incy ∈ {±1, ±2, ±3, 7, 8, 16, 31, 64, 127}`，校验负步长反向遍历与只读保护 |
| 特殊边界 | 输入 `AP` 对角虚部非零（验证忽略输入并清零输出）；`alpha=(0,0)` 且 `x/y` 含 `NaN`；`alpha=(0,0)` 且 `x/y/AP` 为 `nullptr` 返回 `INVALID_VALUE` |
| 负向校验 | `handle=nullptr`（`HANDLE_IS_NULLPTR`）、非法 `uplo`（`INVALID_ENUM`）、`n<0`、`incx/incy=0` 或 `INT_MIN`、`alpha=nullptr`、`n=0` 叠加非法结构参数（不豁免） |
| 内存安全 | `AP` 前后哨兵保护、`x/y` 不可修改验证、重复执行稳定性检查 |

### 4.5 调试与定位能力

- Host 参数异常路径打印参数名与非法取值摘要，不打印张量数据；Debug 模式可打印选定路径（`cacheXY`）、`usedCores` 与 `tileElems`。
- 利用 `msprof op` 与 `ascend-memcheck`（内存越界检查）分别定位性能瓶颈（MTE2/Vector 占比）与非对齐尾块越界风险。
- 对索引映射问题，提供小规模（`n = 1..8`）压缩下标与展开方阵双向核对脚本辅助排查。

### 4.6 兼容性与维护性

1. 严格复用 `include/cann_ops_blas.h` 既有声明与状态码定义，不改动公共头文件。
2. `arch22` 实现完全隔离在 `blas/spr2/arch22/`，不影响 `arch35` 及其他 BLAS 算子。
3. 校验顺序与 `sspr2`/`chpr2` 同族风格保持一致，tiling 阈值由平台 UB 容量与元素总量推导，不做用例编号硬编码。

## 五、交付件与计划

| 阶段 | 交付内容 | 完成标准 |
| --- | --- | --- |
| 设计阶段 | 本设计文档与设计文档 PR | 社区评审通过并合入 `cann-ops-competitions` |
| 功能实现 | `blas/spr2/arch22/chpr2_*` 完整 Host/Tiling/Kernel 实现 | 910B3 编译通过，小规模及边界负向用例全过 |
| 精度自验 | `test/spr2/chpr2/arch22/` 与 1000 条精度全量验证 | 实部/虚部 100% 满足 `rtol=atol=2^-13` 混合容差 |
| 性能优化 | 等元素切分、SoA 常驻缓存、双缓冲与小规模核数收缩 | 200 条性能用例 `msprof op` 全部达标（`<= 1.25x gpu_ms`） |
| 验收交付 | `task_submission/` 报告日志、私仓授权与主仓合入 PR | 通过社区验收并完成 `cann/ops-blas` 代码合入 |

## 六、风险与应对

| 风险 | 影响 | 应对措施 |
| --- | --- | --- |
| 三角列长分布不均导致尾部拖慢 | 简单按列均分造成多核负载失衡 | 采用按总元素数 $M=n(n+1)/2$ 均分并反解起始列，保障各核计算量一致 |
| 小 `n` 用例 `gpu_ms` 仅 `5~15 us` | 多核启动与大开销 tiling 导致小用例不达标 | 根据 $M$ 动态收缩 `blockDim` 并提供极小规模快速路径，同时将 Host 侧耗时压到最低 |
| `AP` 对角输入含 `NaN` 虚部 | 直接加减后 `0 * NaN` 残留在输出虚部 | 对角元素仅读实部参与更新，输出虚部无条件覆写为 `0.0f` |
| `n = 0` 提前返回跳过结构校验 | 违背 §2.5 校验顺序导致负向用例失败 | 严格在 `handle/n/alpha/uplo/incx/incy` 全部校验后再执行 `n == 0` 返回 |
| 负步长 `INT_MIN` 取反溢出或大步长偏移溢出 | 未定义行为或 GM 越界 | 入口显式拒绝 `INT_MIN`，所有偏移以 `int64_t` 计算 |

## 七、评审检查项

- [ ] 公共接口签名与 `include/cann_ops_blas.h`（L515）完全一致，未定义私有 API。
- [ ] 参数校验顺序与任务书 §2.5 一致，`n = 0` 不豁免结构参数校验，`alpha = 0` 不豁免空指针校验。
- [ ] 上/下三角列主序压缩索引公式均使用 64 位整数计算并通过小矩阵手工核验。
- [ ] 主对角元素忽略输入虚部且输出虚部强制清零。
- [ ] 支持正/负步长与大步长，不越界修改输入向量或数组边界外内存。
- [ ] 精度 1000 条、性能 200 条与 `msprof op` kernel-to-kernel 口径清晰，目标与实测明确区分。
