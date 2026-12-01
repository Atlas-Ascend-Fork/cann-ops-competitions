# 一、需求背景

## 1.1 需求来源

本项目对应昇腾社区 11 月任务“gemvBatched类5个算子开发（A2/A3）”，目标是在 Atlas A2 / Atlas A3 系列 NPU 上基于 `ops-blas` 开源仓实现单精度及半精度/BF16 批量矩阵-向量乘算子族，包括 `aclblasSgemvBatched`、`aclblasHSHgemvBatched`、`aclblasHSSgemvBatched`、`aclblasTSTgemvBatched` 与 `aclblasTSSgemvBatched` 共 5 个公开接口，全面对齐 cuBLAS 对应接口的功能、参数语义与错误处理。

- 任务中心地址：`https://www.hiascend.com/activities/task-center/details/d82eff6522c34a1a89710f93bb8926b7`
- 正式任务书：`aclblasSgemvBatched_AtlasA2_A3_task_doc.md`
- 任务书及测试附件：`https://www.hiascend.com/p/resource/202611/bb2f8dd22ceb4ff18fe7f38694cce557.zip`（SHA-256：`47A1C767246CA9095D3C42948846C6F297A2919319C455661F80DFEB5A845D40`）

## 1.2 背景介绍

批量矩阵-向量乘（GEMV Batched）对 $i = 0, 1, \dots, \text{batchCount}-1$ 独立执行：

$$y_i \leftarrow \alpha \cdot \operatorname{op}(A_i) x_i + \beta \cdot y_i$$

其中 $A_i$、$x_i$、$y_i$ 由设备侧指针数组 `Aarray`、`xarray`、`yarray` 分别索引，各 batch 之间相互独立且不要求内存连续。

### 1.2.1 aclblasSgemvBatched 类算子实现优化

`ops-blas` 仓采用句柄式（handle + stream）直调 Ascend C kernel 工程模式，不涉及 TBE、图信息库或 ACLNN executor：

- **arch35 参考实现**（`blas/gemv_batched/arch35/gemv_batched_host.cpp`）：已支持 `S`/`HSH`/`HSS`/`TST`/`TSS` 5 个变体，并采用 `ComputeBufferLayout` 在 `uint64_t` 域计算 UB 布局与分块，同时检查 `GemvBatchedSpanExceedsInt32`。
- **arch22 现有实现**（`blas/gemv_batched/arch22/gemv_batched_host.cpp`、`gemv_batched_kernel.cpp`）：已有 5 个实数变体基础框架，但对照任务书仍需完成以下关键对齐与优化：
  1. **支持 `ACLBLAS_OP_C`**：现有 `arch22` 校验 `trans != ACLBLAS_OP_N && trans != ACLBLAS_OP_T` 会拒绝 `ACLBLAS_OP_C`；需放行 `ACLBLAS_OP_C` 并按实数语义等价为 `ACLBLAS_OP_T`。
  2. **补齐合法 Quick Return 与校验顺序**：现有 `arch22` 将 `m <= 0 || n <= 0 || batchCount <= 0` 直接报错；需调整为任务书 §2.5 规定的顺序（`handle -> trans -> m/n -> lda -> incx/incy -> batchCount -> alpha/beta -> Aarray/xarray/yarray -> quick return`），并在结构合法后对 `batchCount == 0`、`m == 0` 或 `n == 0` 返回 `ACLBLAS_STATUS_SUCCESS`。
  3. **多变体精度域与 Kernel 性能**：确保 `HSH`/`HSS`/`TST`/`TSS` 在核内统一转换至 FP32 累加后再按目标 `y` 类型收窄，同时针对小矩阵与大跨度访问优化 UB 搬运与核间负载均衡。

### 1.2.2 标杆算子现状分析

功能与性能标杆为 NVIDIA cuBLAS `cublasSgemvBatched` / `cublasHSHgemvBatched` / `cublasHSSgemvBatched` / `cublasTSTgemvBatched` / `cublasTSSgemvBatched`，CPU 侧数学语义与 golden 基准由 Netlib BLAS 3.10.0 `cblas_sgemv`（逐 batch 调用）提供。

#### 1.2.2.1 标杆支持的数据类型和数据格式

| 变体 | `A` / `x` 类型 | `y` 输出类型 | `alpha` / `beta` | 存储格式与说明 |
| --- | --- | --- | --- | --- |
| `S` | `FP32` | `FP32` | `FLOAT32` Host 标量 | `A[i]` 为列主序 `lda × n`，`x[i]`/`y[i]` 支持非零步长 |
| `HSH` | `FP16`（`uint16_t`） | `FP16`（`uint16_t`） | `FLOAT32` Host 标量 | FP32 域计算后收窄至 FP16 |
| `HSS` | `FP16`（`uint16_t`） | `FP32` | `FLOAT32` Host 标量 | FP32 域计算并直接输出 FP32 |
| `TST` | `BF16`（`uint16_t`） | `BF16`（`uint16_t`） | `FLOAT32` Host 标量 | FP32 域计算后收窄至 BF16 |
| `TSS` | `BF16`（`uint16_t`） | `FP32` | `FLOAT32` Host 标量 | FP32 域计算并直接输出 FP32 |

#### 1.2.2.2 标杆算子实现描述

Netlib `sgemv.f` 首先检查 `TRANS`、`M`、`N`、`LDA`、`INCX`、`INCY`，非法参数由 `XERBLA` 处理。当 `M == 0` 或 `N == 0`（以及批处理下 `batchCount == 0`）时直接返回；当 `alpha == 0` 且 `beta == 1` 时同样无需计算。否则先按 `beta` 对 `y` 执行缩放（`beta == 0` 时直接清零且不读取 `y` 旧值以阻断 `NaN` 传播），再按 `trans == 'N'`（按列累加）或 `trans == 'T'/'C'`（按行内积）计算 $\alpha \cdot \operatorname{op}(A) x$ 并写回 `y`。

#### 1.2.2.3 标杆算子实现流程图

```mermaid
flowchart TD
    A["入口：逐 batch 调用 cblas_sgemv"] --> B{"结构参数是否合法？"}
    B -->|否| E["报错并返回对应错误码"]
    B -->|是| C{"batchCount==0 或 m==0 或 n==0？"}
    C -->|是| Z["Quick Return 成功返回"]
    C -->|否| D["按 beta 缩放或清零 y[i]（beta=0 不读 y 旧值）"]
    D --> F{"alpha == 0？"}
    F -->|是| Z
    F -->|否| G{"trans == ACLBLAS_OP_N？"}
    G -->|是| H["按列访问 A[i]，执行 y[i] += alpha * A_col * x[j]"]
    G -->|否| I["按转置访问 A[i]，执行内积 y[i] += alpha * dot(A_col, x)"]
    H --> J["FP32 累加并按变体收窄输出"]
    I --> J
    J --> Z
```

# 二、需求分析

## 2.1 外部组件依赖

- **基础软件栈**：CANN 9.1.0，依赖 AscendCL（流绑定、设备内存访问）与 Ascend C（AIV 矢量计算、`TPipe`、`LocalTensor`、`DataCopy`、FP16/BF16↔FP32 转换指令）。
- **验证与采集工具**：精度 golden 由 Netlib CBLAS `cblas_sgemv` 逐 batch 生成（FP64/FP32 累加后按变体收窄），通过 ATK/GTest 加载 CSV 驱动；正式性能使用 `msprof op` 采集 kernel `Task Duration(us)`，并与 `gpu_baseline.csv` 对比。

## 2.2 内部适配模块

| 模块路径 | 已有能力 | 本次设计适配重点 |
| --- | --- | --- |
| `include/cann_ops_blas.h` | 已声明 5 个接口（约 L287–308） | 直接复用公开签名，不新增平行 API |
| `blas/common/helper/` | 提供 `GetAivCoreCount` 与 `GemvBatchedSpanExceedsInt32` | 复用跨度检查与核数查询 |
| `blas/gemv_batched/arch22/gemv_batched_host.cpp` | 已有 5 变体 Host 入口与 tiling 骨架 | 对齐 §2.5 校验顺序、放行 `OP_C`、补齐 `m/n/batchCount=0` quick return |
| `blas/gemv_batched/arch22/gemv_batched_kernel.cpp` | 已有变体核内计算框架 | 优化 `alpha=0`/`beta=0` 分支、负/大步长访问与 FP32 累加收窄 |
| `test/gemv_batched/arch22/` | 需补齐 arch22 通用测试目标 | 对接 5000 精度 + 1000 性能用例、`RANDOM_GAUSS_0_1` 与 `aclrtEvent`/`msprof` |

## 2.3 需求模块设计

### 2.3.1 Ascend C 算子原型

5 个公开接口均沿用 `include/cann_ops_blas.h` 定义：

```cpp
aclblasStatus_t aclblasSgemvBatched(aclblasHandle_t handle, aclblasOperation_t trans, int m, int n,
    const float* alpha, const float *const Aarray[], int lda, const float *const xarray[], int incx,
    const float* beta, float *const yarray[], int incy, int batchCount);
// HSH / HSS / TST / TSS 同签名结构，其中 FP16/BF16 矩阵与向量指针以 uint16_t 承载
```

### 2.3.2 算子相关约束

Host 侧严格按任务书 §2.5 顺序校验，结构非法优先于 quick return：

| 顺序 | 检查条件 | 返回状态码 / 行为 |
| --- | --- | --- |
| 1 | `handle == nullptr` | `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| 2 | `trans` 不在 `{OP_N, OP_T, OP_C}` | `ACLBLAS_STATUS_INVALID_ENUM` |
| 3 | `m < 0 \|\| n < 0` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 4 | `lda < max(1, m)`（与 `trans` 无关） | `ACLBLAS_STATUS_INVALID_VALUE` |
| 5 | `incx == 0 \|\| incy == 0 \|\| incx == INT_MIN \|\| incy == INT_MIN` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 6 | `batchCount < 0` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 7 | `alpha == nullptr \|\| beta == nullptr` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 8 | `batchCount == 0 \|\| m == 0 \|\| n == 0` | `ACLBLAS_STATUS_SUCCESS`（quick return，允许指针数组为空） |
| 9 | `Aarray == nullptr \|\| xarray == nullptr \|\| yarray == nullptr` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 10 | `GemvBatchedSpanExceedsInt32(...)` 为真 | `ACLBLAS_STATUS_INVALID_VALUE` |

# 三、需求详细设计

## 3.1 调用方式

调用方通过 `aclblasCreate` 创建句柄并绑定流（`aclblasSetStream`），准备设备侧指针数组 `Aarray`、`xarray`、`yarray`（各含 `batchCount` 个设备地址）以及 Host 侧 `FLOAT32` 标量 `alpha`、`beta`。Host 校验通过后按值封装 `GemvBatchedTilingData`，通过 `gemv_batched_kernel_do` 在 `handle->stream` 上异步发射 kernel。调用方在读取 `y[i]` 前须同步流。

## 3.2 需求总体设计

各 batch $i \in [0, \text{batchCount})$ 相互独立。矩阵 $A_i$ 按列主序存储，物理尺寸恒为 $\text{lda} \times n$；当 `trans == ACLBLAS_OP_N` 时 $x_i$ 逻辑长度为 $n$、$y_i$ 长度为 $m$；当 `trans` 为 `ACLBLAS_OP_T` 或 `ACLBLAS_OP_C` 时 $x_i$ 逻辑长度为 $m$、$y_i$ 长度为 $n$。负步长按 $(L - 1 - k)\cdot|\text{inc}|$ 反向寻址。

### 3.2.1 Host 侧设计

#### 3.2.1.1 分核策略

Host 调用 `GetAivCoreCount()` 获取可用 AIV 核数 `coreNum`：
- 当 `batchCount >= coreNum` 时，按 batch 维度均分：`maxPerCore = (batchCount + coreNum - 1) / coreNum`，`usedCoreNum = (batchCount + maxPerCore - 1) / maxPerCore`，每核处理连续的一段 batch 区间，核间完全无写冲突。
- 当 `batchCount < coreNum`（如 `batchCount = 1` 或 `8`）且矩阵规模较大时，可结合矩阵行/列切分将单 batch 展开到多核以提升 AIV 利用率；若保持按 batch 分核则单核内通过行/列分块流水线充分掩盖搬运开销。

#### 3.2.1.2 数据分块和内存优化策略

- 核内依据变体类型（`S` 4B、`HSH`/`TST` 2B、`HSS`/`TSS` 混合 2B/4B）与当前芯片单核 UB 容量规划行/列 tile 大小（`mRow`、`nCol`），确保输入缓冲、FP32 中间累加矩阵/向量缓冲与双缓冲（若开启）之和不超过 UB 上限。
- 全程原地更新 `y[i]`，不分配额外 GM workspace（`0` 字节）。

#### 3.2.1.3 tilingKey 规划策略

`GemvBatchedTilingData` 携带 `dtype`（区分 `S`/`HSH`/`HSS`/`TST`/`TSS`）、`trans`（`0` 表示 `N`，`1` 表示 `T`/`C`）、`alpha`、`beta`、`m`、`n`、`lda`、`incx`、`incy`、`batchCount` 等字段，由 Host 按值传给 Kernel，核内按 `dtype` 与 `trans` 分派计算模板。

### 3.2.2 Kernel 侧设计

#### 3.2.2.1 Kernel 实现描述

1. **缩放与特殊标量分支**：若 `beta == 0.0f`，直接将 `y[i]` 目标输出置零而不读取 `y[i]` 旧值，防止 `NaN` 污染；若 `alpha == 0.0f`，跳过 `A[i]` 与 `x[i]` 读取，仅执行 `y[i] = beta * y[i]`。
2. **高精度域转换与累加**：对 `HSH`/`HSS`/`TST`/`TSS` 变体，在 UB 中通过 `Cast` 将 FP16/BF16 的 `A[i]` 与 `x[i]` 转为 `FP32` 后再做乘加，累加器全程保持 `FP32`。
3. **写回与同步**：`S`/`HSS`/`TSS` 直接按 `FP32` 写回 `y[i]`，`HSH`/`TST` 经 `Cast` 收窄为 `FP16`/`BF16` 后写回。跨步 `incx`/`incy` 在 UB 抽取或分段搬运，并通过 `TPipe` 事件同步确保访存与计算顺序正确。

#### 3.2.2.2 Ascend C 实现流程图

```mermaid
flowchart TD
    A["Host 入口：按 §2.5 顺序校验参数"] --> B{"结构校验是否通过？"}
    B -->|否| E["返回对应错误码"]
    B -->|是| C{"batchCount==0 或 m==0 或 n==0？"}
    C -->|是| Z["Quick Return 返回 SUCCESS"]
    C -->|否| D{"Aarray/xarray/yarray 非空且跨度合法？"}
    D -->|否| E
    D -->|是| F["计算分核与 Tiling，在 stream 下发 kernel"]
    F --> G["AIV 核遍历分配的 batch"]
    G --> H{"alpha == 0？"}
    H -->|是| I["跳过 A/x 读取，仅执行 y = beta * y"]
    H -->|否| J["按 tile 搬入 A/x，FP16/BF16 转 FP32 累加"]
    I --> K["按变体收窄/直写 y[i] 并同步流水线"]
    J --> K
    K --> L["全部 batch 完成，流同步后可读"]
```

#### 3.2.2.3 与标杆流程的差异及原因

1. **批量并行与枚举错误码**：Netlib 为单矩阵标量循环，本设计在 NPU 多核间并行调度 `batchCount` 个矩阵-向量乘并在核内向量化；非法 `trans` 按 `ops-blas` 约定返回 `ACLBLAS_STATUS_INVALID_ENUM`。
2. **混合精度计算域**：`HSH`/`HSS`/`TST`/`TSS` 在核内统一提升至 FP32 累加后按输出类型收窄，与任务书 §2.1 第 6 条及 `cblas_sgemv` golden 契约一致。

## 3.3 支持硬件

| 硬件系列 | 架构代号 | 说明 |
| --- | --- | --- |
| Atlas A2 系列（含 Atlas 800T A2 / 910B3） | `arch22` | 正式精度与 `msprof op` 性能验收主设备 |
| Atlas A3 系列（含 Atlas 800T A3） | `arch22` | 同架构适配，运行时动态查询 AIV 核数 |

## 3.4 算子约束限制

- 仅支持 `S`/`HSH`/`HSS`/`TST`/`TSS` 5 种实数/半精度/BF16 变体；`alpha`、`beta` 为 Host `FLOAT32` 标量。
- 要求各 batch 的 `y[i]` 之间互不重叠，且 `y[i]` 可写区间不与 `A[i]`、`x[i]` 重叠。
- 禁止 `incx == 0`、`incy == 0` 及 `INT_MIN` 步长；大跨度不得超出 32 位索引上限检查。

# 四、特性交叉分析

| 交叉维度 | 重点验证场景与处理策略 |
| --- | --- |
| Quick Return × 非法结构参数 | `batchCount=0` 且 `trans=999` 必须返回 `ACLBLAS_STATUS_INVALID_ENUM`；`m=0` 且 `lda=0` 必须先返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| `alpha=0` / `beta=0` × `NaN` | `beta=0` 且 `y` 含 `NaN` 不得传染输出；`alpha=0` 且 `x` 含 `NaN` 不得影响 `y = beta * y` |
| 变体 × 转置与步长 | 5 个变体全覆盖 `OP_N`/`OP_T`/`OP_C`、`±1/±2/±3` 及大步长 `{7,8,16,31,64,127}` 与 `lda` padding |
| 指针数组 × 多 batch 重叠校验 | 正常多 batch 并行写互不干扰；负向重叠用例验证调用契约边界 |

# 五、可维可测分析

## 5.1 精度标准/性能标准

- **用例规模**：精度全量 5000 条（5 个变体各 1000 条），性能子集 1000 条（5 个变体各 200 条，含约 12% 非默认 `alpha`/`beta` 组合），输入按 50% 均匀 `[-5, 5]` + 50% 正态 `N(0, 1)` 及 `Inf`/`NaN` 生成。
- **精度标准**：以 Netlib `cblas_sgemv` 逐 batch 结果为 golden，满足 CANN 混合容差标准：
  - `S`/`HSS`/`TSS`（`FLOAT32`）：`atol = rtol = 2^-13`，`max_abs_error <= max(1e-2, 32*ULP)`，`matched_ratio >= 0.99`；
  - `HSH`（`FLOAT16`）：`atol = rtol = 2^-10`，`max_abs_error <= max(1e-1, 32*ULP)`，`matched_ratio >= 0.99`；
  - `TST`（`BFLOAT16`）：`atol = rtol = 2^-7`，`max_abs_error <= max(1e-1, 32*ULP)`，`matched_ratio >= 0.99`。
- **性能标准**：在 Atlas 800T A2（910B3）上通过 `msprof op` 采集 `Task Duration(us)`（warmup 5 次 + 有效采样 10 次取平均），要求单用例耗时 $\le 1.25 \times \text{gpu\_ms}$（达到 `gpu_baseline.csv` 标杆 0.8 倍以上）。`verify_performance.py` 的 `aclrtEvent` 计时仅作辅助交叉验证。

## 5.2 兼容性分析

- 完全沿用 `include/cann_ops_blas.h` 既有的 5 个公开接口声明与参数顺序，兼容 `ops-blas` 既有调用方。
- 在 `arch22` 补齐 `ACLBLAS_OP_C` 支持与 `m=0`/`n=0`/`batchCount=0` quick return 后，行为与 cuBLAS 及 `arch35` 规格保持一致。
