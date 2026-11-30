# gemvStridedBatched 类 5 个算子（Atlas A2/A3）设计文档

| 项目 | 内容 |
| --- | --- |
| 任务名称 | 11月社区任务-gemvStridedBatched类5个算子开发（A2/A3） |
| 任务编号 | 2026 年 11 月 25 日社区任务 |
| 贡献者目录 | `monoid1014` |
| 目标仓库 | `cann/ops-blas` |
| 目标架构 | Atlas A2/A3，`arch22`（`DAV_2201`） |
| CANN 版本 | 9.1.0 |
| 文档状态 | 设计阶段；功能、精度与性能数据待编码及真机验证 |

## 一、需求背景（required）

### 1.1 需求来源

本任务来自 2026 年 11 月 25 日 CANN 社区算子开发活动，目标是在 `cann/ops-blas` 仓库中实现并优化 Atlas A2/A3（`arch22`）平台上的跨步批量实数矩阵-向量乘（Strided Batched GEMV）5 个精度变体接口：`aclblasSgemvStridedBatched`、`aclblasHSHgemvStridedBatched`、`aclblasHSSgemvStridedBatched`、`aclblasTSTgemvStridedBatched` 与 `aclblasTSSgemvStridedBatched`，全面对标 cuBLAS 同名接口语义与性能标准。

- [任务详情页](https://www.hiascend.com/activities/task-center/details/404250b6e18c4c3b853c73526ed0570f)
- [任务讨论帖](https://gitcode.com/cann/ops-blas/discussions/91)
- [设计文档提交参考 PR #1960](https://gitcode.com/cann/cann-ops-competitions/pull/1960)
- [ops-blas 仓库](https://gitcode.com/cann/ops-blas)
- [Netlib SGEMV 参考语义](https://www.netlib.org/blas/sgemv.f)

设计文档提交路径：

```text
04_tasks/01_community-task-2026/tasklist/11-aclblasSgemvStridedBatched-A2A3/monoid1014/docs/design.md
```

算子实现与测试计划目录：

```text
blas/gemv_strided_batched/arch22/
test/gemv_strided_batched/arch22/
```

### 1.2 背景与价值

跨步批量矩阵-向量乘一次 kernel 下发即可并发执行 `batchCount` 组固定跨步间距的矩阵-向量乘加运算：

$$
y + i \cdot \text{stridey} \leftarrow \alpha \cdot \operatorname{op}(A + i \cdot \text{strideA}) \cdot (x + i \cdot \text{stridex}) + \beta \cdot (y + i \cdot \text{stridey}), \qquad i = 0, 1, \dots, \text{batchCount} - 1
$$

相比 `gemvBatched` 的设备指针数组间接取址，`gemvStridedBatched` 仅通过基地址与 64 位元素跨步 `strideA/stridex/stridey` 即可直接算出第 $i$ 个 batch 的首地址，零额外指针访存开销；同时覆盖 FP32、FP16（HSH/HSS）与 BF16（TST/TSS）混合精度输出组合，广泛服务于大模型自回归解码阶段的多头/多批线性投影、状态空间模型递推与科学计算多批线性算子应用。

### 1.3 仓库现状

经核对上游 `cann/ops-blas` 仓库 `master` 分支：

- 公共头文件 `include/cann_ops_blas.h`（L311–L331）已存在全部 5 个接口公开声明，本任务无需修改头文件，严禁定义私有平行 API。
- `blas/gemv_strided_batched/arch35/` 与 `test/gemv_strided_batched/arch35/` 已有 Ascend 950PR 的 5 变体实现与通用测试可作参考。
- `blas/gemv_strided_batched/arch22/` 已有基础实现文件；本任务需严格对齐 2026-11-24 任务书修订口径（**$A[i]$ 物理布局恒为 `lda × n`、`lda >= max(1, m)` 与 `trans` 无关**，`strideA >= lda * n`）、`stride > 0` 与相邻 batch 重叠校验、全部 5 个变体共计 5000 条精度用例及 1000 条 910B3 性能用例（中位 `gpu_ms` 仅 `~10.85 us`，`<= 1.25x gpu_ms`）完成 `arch22` 深度优化与验收闭环。

### 1.4 接口定义

```cpp
aclblasStatus_t aclblasSgemvStridedBatched(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n,
    const float* alpha, const float* A, int lda, int64_t strideA,
    const float* x, int incx, int64_t stridex,
    const float* beta, float* y, int incy, int64_t stridey, int batchCount);

aclblasStatus_t aclblasHSHgemvStridedBatched(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n,
    const float* alpha, const uint16_t* A, int lda, int64_t strideA,
    const uint16_t* x, int incx, int64_t stridex,
    const float* beta, uint16_t* y, int incy, int64_t stridey, int batchCount);

aclblasStatus_t aclblasHSSgemvStridedBatched(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n,
    const float* alpha, const uint16_t* A, int lda, int64_t strideA,
    const uint16_t* x, int incx, int64_t stridex,
    const float* beta, float* y, int incy, int64_t stridey, int batchCount);

aclblasStatus_t aclblasTSTgemvStridedBatched(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n,
    const float* alpha, const uint16_t* A, int lda, int64_t strideA,
    const uint16_t* x, int incx, int64_t stridex,
    const float* beta, uint16_t* y, int incy, int64_t stridey, int batchCount);

aclblasStatus_t aclblasTSSgemvStridedBatched(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n,
    const float* alpha, const uint16_t* A, int lda, int64_t strideA,
    const uint16_t* x, int incx, int64_t stridex,
    const float* beta, float* y, int incy, int64_t stridey, int batchCount);
```

| 变体 | `A` 类型 | `x` 类型 | `y`（原地输出）类型 | `alpha` / `beta` 类型 |
| --- | --- | --- | --- | --- |
| `S` | `FP32` | `FP32` | `FP32` | `FLOAT32`（Host） |
| `HSH` | `FP16` (`uint16_t`) | `FP16` (`uint16_t`) | `FP16` (`uint16_t`) | `FLOAT32`（Host） |
| `HSS` | `FP16` (`uint16_t`) | `FP16` (`uint16_t`) | `FP32` | `FLOAT32`（Host） |
| `TST` | `BF16` (`uint16_t`) | `BF16` (`uint16_t`) | `BF16` (`uint16_t`) | `FLOAT32`（Host） |
| `TSS` | `BF16` (`uint16_t`) | `BF16` (`uint16_t`) | `FP32` | `FLOAT32`（Host） |

## 二、需求分析（required）

### 2.1 功能需求

1. 完整支持 5 个精度变体（S / HSH / HSS / TST / TSS）；半精度与 BF16 均在 `FP32` 精度域内完成乘加与标量缩放，最终按输出 `y` 的 dtype 准确收窄（FP16/BF16 按 IEEE round-to-nearest-even）。
2. 支持 `trans ∈ {ACLBLAS_OP_N, ACLBLAS_OP_T, ACLBLAS_OP_C}`；实数算子中 `OP_C` 与 `OP_T` 完全等价。
3. **关键物理布局约束（对齐 2026-11-24 任务书修订）**：无论 `trans` 取何值，每个 batch 的矩阵 `A[i]` 物理存储恒为列主序 `lda × n`，且前导维下界恒为 `lda >= max(1, m)`；`trans` 仅改变逻辑运算符 `op(A[i])`（`N` 时 `op(A)` 为 `m×n`、`lenX=n`、`lenY=m`；`T/C` 时 `op(A)` 为 `n×m`、`lenX=m`、`lenY=n`）。
4. 支持任意非零正、负步长 `incx`、`incy`，负步长遵循 BLAS 反向遍历语义，且只修改 `y` 的逻辑元素、保护步长空洞与跨步间隙。
5. 严格校验 `strideA > 0`、`stridex > 0`、`stridey > 0` 且相邻 batch 区域不重叠。
6. 正确支持 `batchCount = 0` / `m = 0` / `n = 0` 的合法 quick return、`alpha = 0`（只执行 `y = beta * y`，不读 `A`/`x`）及 `beta = 0`（不读旧 `y`，容忍 `y` 含 `NaN`）。

### 2.2 参数校验与边界语义

严格按任务书 §2.5 规定的校验顺序执行，结构参数全部合法后方可触发 quick return：

| 校验序号 | 条件 | 返回状态码 / 处理方式 |
| --- | --- | --- |
| 1 | `handle == nullptr` | 返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| 2 | `trans` 不在 `{OP_N, OP_T, OP_C}` | 返回 `ACLBLAS_STATUS_INVALID_ENUM` |
| 3 | `m < 0 \|\| n < 0` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 4 | `lda < max(1, m)`（与 `trans` 无关） | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 5 | `incx == 0 \|\| incy == 0 \|\| incx == INT_MIN \|\| incy == INT_MIN` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 6 | `strideA <= 0 \|\| stridex <= 0 \|\| stridey <= 0` 或相邻 batch 区域重叠（见下方公式） | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 7 | `batchCount < 0` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 8 | `alpha == nullptr \|\| beta == nullptr` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 9 | `batchCount == 0 \|\| m == 0 \|\| n == 0` | 结构校验通过后直接返回 `ACLBLAS_STATUS_SUCCESS`，允许 `A/x/y` 为 `nullptr` |
| 10 | `y == nullptr` 或（`alpha != 0` 时 `A == nullptr \|\| x == nullptr`） | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |

相邻 batch 重叠判定公式（均使用 `int64_t` 防溢出，仅当 `m > 0 && n > 0` 且 `batchCount > 1` 时存在跨批区域重叠风险；单批或空维仅检 `stride > 0`）：

- 矩阵 `A` 单批物理跨度：$span_A = \text{int64}(lda) \cdot n$，要求 $\text{strideA} \ge span_A$；
- 向量 `x` 单批物理跨度：$span_x = 1 + (\text{lenX} - 1) \cdot |\text{incx}|$，要求 $\text{stridex} \ge span_x$；
- 向量 `y` 单批物理跨度：$span_y = 1 + (\text{lenY} - 1) \cdot |\text{incy}|$，要求 $\text{stridey} \ge span_y$。

### 2.3 任务拆解

| 模块 | 主要工作 |
| --- | --- |
| Host 接口层 | 5 变体共享参数/跨步重叠校验、quick return、统一路由与 tiling 计算、单次 kernel 异步发射及发射状态码透传 |
| 模板化 Kernel 层 | 编译期特化 `(InType, OutType, IsTrans)`，分别针对 `OP_N`（列主序 AXPY 叠加）与 `OP_T/C`（列主序连续点积归约）提供极致向量化路径 |
| 低延迟小用例快路径 | 针对中位 `gpu_ms ≈ 10.85 us` 的中小批量用例，压缩 Host 准备耗时与核内分派逻辑，单核/少核直算无二次归约 |
| 测试与自验层 | `test/gemv_strided_batched/arch22/` 复用通用 GTest 工程，覆盖 5 变体共计 5000 条精度与 1000 条 910B3 性能用例 |
| 文档与交付层 | 设计文档、`blas/gemv_strided_batched/README.md` 更新、`task_submission` 自测材料与主仓 PR |

## 三、详细设计（required）

### 3.1 数学定义与列主序访问模式

矩阵 $A[b]$ 物理上恒为列主序 $lda \times n$（每列连续存放 $m$ 个有效元素，列间步长 $lda$），因此 `OP_N` 与 `OP_T/C` 具备截然不同的天然访存局部性：

1. **不转置分支（`ACLBLAS_OP_N`）**：输出 $y[b]$ 长度 $m$，输入 $x[b]$ 长度 $n$：
   $$y_b[r] \leftarrow \alpha \sum_{c=0}^{n-1} A_b[c \cdot lda + r] \cdot x_b[p_x(c)] + \beta \cdot y_b[p_y(r)], \qquad r \in [0, m)$$
   按**输出行块** $[r_0, r_0 + R_{\text{tile}})$ 并行：每遍历一列 $c$，读取的 $A_b[c \cdot lda + r_0 : c \cdot lda + r_0 + R_{\text{tile}}]$ 在 GM 中**完全连续**！将 $A$ 连续块搬入 UB（若为 FP16/BF16 则即时 `Cast` 为 FP32），直接执行 `Axpy(acc_r, a_col_fp32, x_val_fp32)`，零跨行归约开销、零原子写冲突。
2. **转置分支（`ACLBLAS_OP_T` / `ACLBLAS_OP_C`）**：输出 $y[b]$ 长度 $n$，输入 $x[b]$ 长度 $m$：
   $$y_b[c] \leftarrow \alpha \sum_{r=0}^{m-1} A_b[c \cdot lda + r] \cdot x_b[p_x(r)] + \beta \cdot y_b[p_y(c)], \qquad c \in [0, n)$$
   按**输出列** $c$ 并行：每个输出元素 $y_b[c]$ 恰好是第 $c$ 列连续 $m$ 个元素与向量 $x_b$ 的内积！可在 UB 中复用同一段 $x_b$ 连续切片，一次性批量加载相邻 `C_blk` 列（如 4～8 列）的 $A$ 切片同时做乘加与归约，将 $x_b$ 的 GM 带宽摊薄 `C_blk` 倍。

### 3.2 二维联合切分与超低延迟设计

任务包 1000 条性能用例的 `gpu_ms` 分布在 `8.3 us ~ 324.5 us`，**中位数仅约 `10.85 us`**！这意味着 `gemvStridedBatched` 几乎全部处于低延迟、强访存受限（Memory-bound）区域，任何多 kernel 启动、过重 Host 计算或核间同步都会导致批量 FAIL。因此采用**全单次 kernel 发射 + 二维扁平并行调度**：

1. **二维任务扁平化**：
   - `OP_N`：将 `(batchCount, ceil(m / tileM))` 展开为一维任务列表 `totalTasks = batchCount * tilesM`，均匀分派给 `usedCores = min(maxAivCores, totalTasks)` 个 AIV 核。每个任务独自完成对应行块的整条 $n$ 维累加并直接写回 `y[b]`，**完全无跨核归约、无 workspace**！
   - `OP_T/C`：将 `(batchCount, ceil(n / tileN))` 展开为 `totalTasks = batchCount * tilesN`，当 `totalTasks` 足够填满 AIV 核（绝大多数批量用例满足 `batchCount * tilesN >= 40`）时，每个任务独自完成 `tileN` 列的整条 $m$ 维点积并直接写回 `y[b]`，**同样零跨核归约、零 workspace**！
   - 仅当 `batchCount == 1` 且输出维极小（如 `OP_T` 下 `n = 1..8` 且 `m = 4096`）导致核数闲置时，启用内维分段切分（如沿 $m$ 切分）以维持大矩阵带宽打满。
2. **输入数据类型融合转换（FP16 / BF16 → FP32）**：
   - 5 个变体共享同一套模板化 `GemvStridedKernel<TIn, TOut, IsTrans>`：
   - 对 `HSH/HSS`（`TIn = half`）与 `TST/TSS`（`TIn = bfloat16_t`），从 GM 以 2 字节紧凑宽度搬入 UB（带宽减半，性能收益显著！），在 UB 内利用 Ascend C 矢量 `Cast<float, TIn>` 转成 FP32 后执行 FP32 累加与 `alpha/beta` 缩放；写出前 `HSH/TST` 执行 `Cast<TOut, float>`（`RoundMode::CAST_RINT` / IEEE 舍入）再写回 GM，`HSS/TSS` 直接写回 FP32。
3. **Host 侧极简快路径**：
   - 将 tiling 结构体控制在 128 字节以内，Host 不做动态堆内存分配，直接栈上构造并异步发射，最大程度压缩 Host 下发与设备端参数读取开销。

### 3.3 总体实现架构

```mermaid
flowchart TD
    A["5 变体 Host 入口 (S/HSH/HSS/TST/TSS)"] --> B["统一参数与 stride 重叠校验 (lda >= max(1,m))"]
    B --> C{"batchCount==0 || m==0 || n==0?"}
    C -->|是| D["返回 SUCCESS"]
    C -->|否| E{"alpha == 0?"}
    E -->|是| F["beta==1 返回 / 否则下发轻量批缩放 Kernel"]
    E -->|否| G["计算 (batch, outTile) 扁平网格与 UB 双缓冲 tile"]
    G --> H{"trans == OP_N?"}
    H -->|是| I["OP_N 核：行块并行 + 连续列段 Axpy 累加"]
    H -->|否| J["OP_T/C 核：列块并行 + 复用 x 切片向量点积归约"]
    I --> K["UB 内 FP32 alpha/beta 缩放 → 按 TOut 精确收窄写回"]
    J --> K
```

计划新增/完善以下文件：

```text
blas/gemv_strided_batched/arch22/gemv_strided_batched_tiling_data.h
blas/gemv_strided_batched/arch22/gemv_strided_batched_kernel.h
blas/gemv_strided_batched/arch22/gemv_strided_batched_kernel.cpp
blas/gemv_strided_batched/arch22/gemv_strided_batched_host.cpp
test/gemv_strided_batched/arch22/gemv_strided_batched_npu_wrapper.h
test/gemv_strided_batched/arch22/gemv_strided_batched_test.cpp
test/gemv_strided_batched/arch22/gemv_strided_batched_test.csv
```

同时更新 `blas/gemv_strided_batched/README.md` 的 Atlas A2/A3 支持矩阵。

#### 3.3.1 Host 侧设计

1. 5 个公开 API 分别携带枚举 `VariantId ∈ {S, HSH, HSS, TST, TSS}` 委托至统一的内部 Host 调度函数，消除 5 倍重复校验代码。
2. 严格按 §2.2 顺序检查所有标量、枚举、`lda >= max(1, m)`、`stride > 0` 与 64 位非重叠约束。
3. 根据变体字节宽（2B / 4B）、UB 容量（`DAV_2201` 192 KB）及 `(m, n, batchCount)` 确定 `tileM`/`tileN`/`tileK`、`usedCores` 与 `unitStrideFlag`（`incx == 1 && incy == 1` 零 gather 快路径）。
4. 异步发射并透传 kernel 返回状态码。

#### 3.3.2 Tiling 设计

| 字段 | 类型 | 用途 |
| --- | --- | --- |
| `aAddr` / `xAddr` / `yAddr` | `uint64_t` | 第 0 个 batch 的设备基址 |
| `strideA` / `stridex` / `stridey` | `int64_t` | 64 位批间元素跨步 |
| `m` / `n` / `lda` / `batchCount` | `int32_t` | 物理矩阵尺寸与批次数 |
| `incx` / `incy` / `xStart` / `yStart` | `int64_t` | 64 位向量步长与负步长逻辑起点 |
| `alpha` / `beta` | `float` | 统一 FLOAT32 标量值 |
| `variantId` / `isTrans` / `betaIsZero` / `unitStride` | `int32_t` | 变体类型、转置标志、绕过读 y、单位步长快速标记 |
| `tileOut` / `tileInner` / `totalTasks` / `usedCores` | `int32_t` | 输出维/内维分块、任务总数与活跃 AIV 核数 |

#### 3.3.3 Kernel 侧分级策略

1. **`OP_N` 连续列段双缓冲**：输出行块 `tileM`（如 256 或 512 个 `float32`，仅占 1～2 KB 累加器），一次预取 `K_blk`（如 32 或 64）个连续的 `x[b]` 元素至 UB，内层循环连续搬入对应列的 `tileM` 切片，解包转 FP32 后做向量 `Axpy`；配合双缓冲隐藏 MTE2 延迟。
2. **`OP_T/C` 多列复用 `x` 切片**：在 UB 内驻留当前一段 `x[r : r + tileR]`（FP32，如 `tileR = 2048` 占 8 KB），批量搬入相邻 `colBlk`（如 4 或 8）列的对应切片并做向量乘加累加至 `colBlk` 条部分和向量，末段一次性 `ReduceSum` 得该 `colBlk` 个输出标量，将 `x` 读带宽降低 4～8 倍。
3. **非单位步长与负步长处理**：`unitStride == 1` 直接整段 `DataCopy`/`DataCopyPad`；非单位步长按 `int64_t` 偏移 `b * stridex + xStart + idx * incx` 加载，写回 `y` 时逐逻辑索引写出，绝不修改步长空洞及批间 stride 间隙。

### 3.4 数据搬运与内存安全

1. `A` 与 `x` 全程只读；单次调用无跨核写冲突，零原子操作。
2. 第 `b` 个 batch 的全部偏移严格使用 `int64_t`：`baseA = b * strideA`，`baseX = b * stridex + xStart`，`baseY = b * stridey + yStart`，彻底防止大 `batchCount` 与大 `stride` 乘积溢出。
3. UB 总工作集严格控制在 `<= 160 KB`（`DAV_2201` 单核 192 KB 留足裕量），含输入双缓冲、FP32 转换缓冲、输出累加器与 `x` 缓存。
4. `DataCopyPad` 精确处理非 32 字节对齐尾块（如 `m=1/3/31/4095`、`n=1/3/31/4095`），不踩踏 `lda` padding 或批间间隙。

### 3.5 精度策略

- 5 个变体全部采用 **FP32 内部累加与 FP32 标量运算**，仅在输入加载后立即升精度、最终写回前按 `TOut` 一次性收窄：
  - `S` / `HSS` / `TSS` 输出 FP32：满足 `rtol = atol = 2^-13`、`max_abs_error <= 1e-2` 或 `32 ULP`；
  - `HSH` 输出 FP16：满足 `rtol = atol = 2^-10`、`max_abs_error <= 1e-1` 或 `32 ULP`；
  - `TST` 输出 BF16：满足 `rtol = atol = 2^-7`、`max_abs_error <= 1e-1` 或 `32 ULP`。
- `beta == 0.0f` 时物理跳过读旧 `y`，`alpha == 0.0f` 时物理跳过读 `A` 与 `x`，确保 `y` 或 `x` 含 `NaN` 的特殊用例 100% 通过。

### 3.6 硬件资源使用

| 硬件资源 | 使用方式 | 瓶颈与优化重点 |
| --- | --- | --- |
| AIV（Vector 核） | `(batchCount, outTiles)` 二维扁平并行，承担加载、Cast、FMA/ReduceSum 与 Epilogue | 中位 `gpu_ms ≈ 10.85 us`，需极致压缩启动头、标量计算与指令发射气泡 |
| UB（192 KB/核） | 驻留输出累加器、`x` 缓存与 `A` 双缓冲切片 | FP16/BF16 按 2B 紧凑搬运后核内 Cast，带宽需求直接减半 |
| MTE2 / MTE3 | `A` 连续列突发读、`x/y` 向量读写 | 典型 Memory-bound 算子，`OP_T` 多列复用 `x` 与 `OP_N` 连续列读取是打满 HBM 带宽的关键 |
| GM | 仅访问输入 `A`/`x` 与原地 `y`，常规路径零 workspace | 64 位跨步偏移计算，无跨核原子冲突 |

## 四、可维可测分析

### 4.1 测试环境与基准

| 项目 | 计划配置 |
| --- | --- |
| 目标硬件 | Atlas 800T A2（Ascend 910B3，正式性能测试设备）及 Atlas A3 |
| CANN 版本 | CANN 9.1.0 |
| 精度参考 | Netlib `cblas_sgemv` 逐 batch 参考（及 FP64 累加→输出 dtype 收窄对照） |
| 性能采集（正式） | `msprof op` 采集 kernel `Task Duration(us)`（warmup 5 + 10 有效样本平均），5 变体逐条对比各自 `gpu_baseline.csv` |
| 性能交叉验证 | GTest `[PERF] case=<name> ... avg_us=<val>` + `verify_performance.py` 快速回归 |

### 4.2 精度验收

| 变体 | 输出 dtype | `rtol` / `atol` | `required_matched_ratio` | `max_abs_error_limit` |
| --- | --- | --- | --- | --- |
| `S` / `HSS` / `TSS` | `FLOAT32` | $2^{-13}$ (`1.22e-4`) | $\ge 0.99$ | `1e-2` 或 `32 * ULP` |
| `HSH` | `FLOAT16` | $2^{-10}$ (`9.77e-4`) | $\ge 0.99$ | `1e-1` 或 `32 * ULP` |
| `TST` | `BFLOAT16` | $2^{-7}$ (`7.81e-3`) | $\ge 0.99$ | `1e-1` 或 `32 * ULP` |

### 4.3 性能目标

以下为任务包 5 个 `gpu_baseline.csv`（每变体 200 条、合计 1000 条，GPU kernel-only 耗时）统计与正式验收门槛，**并非当前实测结果**：

| 变体 | 用例数 | 最小 `gpu_ms` | 中位 `gpu_ms` | 最大 `gpu_ms` | NPU 910B3 正式判据（`msprof op`） |
| --- | ---: | ---: | ---: | ---: | --- |
| `S` (`sgemv_strided_batched`) | 200 | `0.0083 ms` | `0.0110 ms` | `0.3245 ms` | 全部 `<= 1.25 * gpu_ms`（`>= 0.8x`） |
| `HSH` (`hsh_gemv_strided_batched`) | 200 | `0.0085 ms` | `0.0111 ms` | `0.2290 ms` | 全部 `<= 1.25 * gpu_ms`（`>= 0.8x`） |
| `HSS` (`hss_gemv_strided_batched`) | 200 | `0.0085 ms` | `0.0109 ms` | `0.2315 ms` | 全部 `<= 1.25 * gpu_ms`（`>= 0.8x`） |
| `TST` (`tst_gemv_strided_batched`) | 200 | `0.0084 ms` | `0.0104 ms` | `0.2292 ms` | 全部 `<= 1.25 * gpu_ms`（`>= 0.8x`） |
| `TSS` (`tss_gemv_strided_batched`) | 200 | `0.0083 ms` | `0.0108 ms` | `0.2307 ms` | 全部 `<= 1.25 * gpu_ms`（`>= 0.8x`） |

### 4.4 功能用例设计

任务包规定精度全量 5000 条（5 变体各 1000 条）+ 性能子集 1000 条（5 变体各 200 条，含约 12% 非默认 `alpha/beta`）：

| 测试类别 | 覆盖点 |
| --- | --- |
| 变体与转置 | S / HSH / HSS / TST / TSS 全覆盖；`OP_N / OP_T / OP_C` 全覆盖（验证 `OP_C == OP_T`） |
| 维度与批次 | `m,n ∈ {0..4096}`；`batchCount ∈ {0,1,2,3,8,16,64,256}`（性能子集含 1/8/64） |
| `lda` 与 `stride` 修订校验 | 重点验证 `trans != N` 且 `m != n` 时仍以 `lda >= max(1, m)` 与 `strideA >= lda * n` 判定合法性；覆盖紧凑与带间隙 stride |
| 步长与保护区 | `incx/incy ∈ {±1,±2,±3,7,8,16,31,64,127}`，校验空洞哨兵与批间间隙保护 |
| 标量与特殊值 | `alpha,beta ∈ {0,1,-1,±1e4}`；`beta=0` 且 `y` 含 `NaN`；`alpha=0` 且 `x` 含 `NaN`；FP16/BF16 `Inf`/`NaN` 传播 |
| 负向用例 | 空句柄、非法 `trans`（`INVALID_ENUM`）、负 `m/n/batchCount`、`lda < max(1,m)`、`incx/incy=0`、`stride <= 0` 与相邻 batch 重叠 |

### 4.5 调试与定位能力

- Host 参数检查清晰记录变体名与触发失败的跨步/重叠条件（打印 `strideA` vs `lda*n` 便于排查）。
- 利用 `msprof op` 监控极短耗时（`~10 us`）用例的核函数耗时与标量/搬运占比，定位 5 变体中的尾例短板。

### 4.6 兼容性与维护性

1. 复用 `include/cann_ops_blas.h`（L311–L331）既有 5 个公开声明，不修改接口签名。
2. 5 变体共用 Host 校验与模板化 Kernel 主干，避免 5 份代码拷贝导致语义漂移。

## 五、交付件与计划

| 阶段 | 交付内容 | 完成标准 |
| --- | --- | --- |
| 设计阶段 | 本设计文档与设计文档 PR | 社区评审通过并合入 `cann-ops-competitions` |
| 基础实现 | `blas/gemv_strided_batched/arch22/` 5 变体统一实现 | `build.sh --ops=sgemv_strided_batched --soc=ascend910b3` 编译通过 |
| 精度自验 | `test/gemv_strided_batched/arch22/` 5000 条全量测试 | 5 变体各 1000 条精度、修订 `lda/stride` 负向用例全部 PASS |
| 性能优化 | 单发射二维并行、FP16/BF16 紧凑搬运、`OP_T` 多列复用 | 5 变体合计 1000 条性能用例 `msprof op` 全部达标（`<= 1.25x gpu_ms`） |
| 验收交付 | `task_submission/` 完整报告日志与 `cann/ops-blas` PR | 通过社区验收并完成合入 |

## 六、风险与应对

| 风险 | 影响 | 应对措施 |
| --- | --- | --- |
| 5 变体中位 `gpu_ms` 仅 `10.4 ~ 11.1 us` | 任何额外核启动、冗余标量计算或重型 tiling 都会大面积超时 | 全程单 kernel 发射，静态化分支路由，精简核内标量初始化，小规模避免冗余循环 |
| `trans != N` 错按 `lda >= max(1, n)` 校验 | 违背 2026-11-24 任务书修订与 cuBLAS 语义，导致 T/C 精度/负向用例批量失败 | 严格统一为 `A` 恒 `lda × n`、`lda >= max(1, m)`、`strideA >= lda * n` |
| 相邻 batch 重叠检查漏判负步长或大跨步 | `incx/incy < 0` 或大 `batchCount` 下误判重叠或 32 位溢出 | 统一使用 `int64_t` 计算 `1 + (len - 1) * abs(inc)` 并仅在 `batchCount > 1 && m > 0 && n > 0` 时检重叠 |
| BF16/FP16 舍入或溢出误差超标 | `HSH`/`TST` 精度不达标 | 全程在 FP32 内做乘加、归约与 `alpha/beta` 缩放，仅最终写回做一次 IEEE 舍入 |

## 七、评审检查项

- [ ] 5 个接口签名全部复用 `include/cann_ops_blas.h`（L311–L331），无私有 API。
- [ ] 严格落实 2026-11-24 修订：`A` 恒为 `lda × n`、`lda >= max(1, m)`（与 `trans` 无关）、`strideA >= lda * n`。
- [ ] 校验顺序与任务书 §2.5 一致，`stride <= 0` 与相邻 batch 重叠均返回 `ACLBLAS_STATUS_INVALID_VALUE`。
- [ ] 5 变体均在 FP32 域完成累加与标量运算，正确区分 FP16/BF16/FP32 输出精度档位。
- [ ] 针对中位 `~10.85 us` 性能线提供单发射低延迟优化方案，避免多 kernel 启动开销。
- [ ] 5000 精度 + 1000 性能验收口径与 `msprof op` 正式判据准确清晰，无未测数据冒充实测。
