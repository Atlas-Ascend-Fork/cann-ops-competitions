# gemvBatched 类 5 个算子（Atlas A2/A3）设计文档

| 项目 | 内容 |
| --- | --- |
| 任务名称 | 11月社区任务-gemvBatched类5个算子开发（A2/A3） |
| 任务编号 | 2026 年 11 月 25 日社区任务 |
| 贡献者目录 | `monoid1014` |
| 目标仓库 | `cann/ops-blas` |
| 目标架构 | Atlas A2/A3，`arch22`（`DAV_2201`） |
| CANN 版本 | 9.1.0 |
| 文档状态 | 设计阶段；功能、精度与性能数据待编码及真机验证 |

## 一、需求背景（required）

### 1.1 需求来源

本任务来自 2026 年 11 月 25 日 CANN 社区算子开发活动，目标是在 `cann/ops-blas` 仓库中实现并优化 Atlas A2/A3（`arch22`）平台上的指针数组批量实数矩阵-向量乘（Batched GEMV）5 个精度变体接口：`aclblasSgemvBatched`、`aclblasHSHgemvBatched`、`aclblasHSSgemvBatched`、`aclblasTSTgemvBatched` 与 `aclblasTSSgemvBatched`，全面对标 cuBLAS 同名接口语义与性能标准。

- [任务详情页](https://www.hiascend.com/activities/task-center/details/d82eff6522c34a1a89710f93bb8926b7)
- [任务讨论帖](https://gitcode.com/cann/ops-blas/discussions/90)
- [设计文档提交参考 PR #1960](https://gitcode.com/cann/cann-ops-competitions/pull/1960)
- [ops-blas 仓库](https://gitcode.com/cann/ops-blas)
- [Netlib SGEMV 参考语义](https://www.netlib.org/blas/sgemv.f)

设计文档提交路径：

```text
04_tasks/01_community-task-2026/tasklist/11-aclblasSgemvBatched-A2A3/monoid1014/docs/design.md
```

算子实现与测试计划目录：

```text
blas/gemv_batched/arch22/
test/gemv_batched/arch22/
```

### 1.2 背景与价值

指针数组型批量矩阵-向量乘一次下发并发计算 `batchCount` 组独立地址的矩阵-向量乘加：

$$
y_i \leftarrow \alpha \cdot \operatorname{op}(A_i) \cdot x_i + \beta \cdot y_i, \qquad i = 0, 1, \dots, \text{batchCount} - 1
$$

其中每个 batch 的基址由设备侧指针数组 `Aarray[i]`、`xarray[i]`、`yarray[i]` 独立给出，不要求批间地址连续或等距分布。该接口特别适合非连续 KV Cache / 分页内存下的动态批矩阵向量乘、独立小线性系统批处理以及图/科学计算中按对象分块存储的混合精度（FP32/FP16/BF16）运算。

### 1.3 仓库现状

经核对上游 `cann/ops-blas` 仓库 `master` 分支：

- 公共头文件 `include/cann_ops_blas.h`（L287–L306）已存在全部 5 个接口声明，本任务无需修改头文件，严禁定义私有平行 API。
- `blas/gemv_batched/arch35/` 与 `test/gemv_batched/arch35/` 已有 Ascend 950PR 的 5 变体参考实现与通用测试。
- `blas/gemv_batched/arch22/` 已有复数 `cgemv_batched_*` 与基础 `gemv_batched_*` 文件；本任务需严格对齐 2026-11-24 任务书修订（**$A[i]$ 物理布局恒为 `lda × n`、`lda >= max(1, m)` 与 `trans` 无关**）、完整校验顺序、设备指针数组高效取址、全部 5 个变体 5000 条精度用例及 1000 条 910B3 性能用例（中位 `gpu_ms ≈ 12.39 us`，`<= 1.25x gpu_ms`）完成 `arch22` 实现优化与自验交付。

### 1.4 接口定义

```cpp
aclblasStatus_t aclblasSgemvBatched(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n,
    const float* alpha, const float *const Aarray[], int lda,
    const float *const xarray[], int incx,
    const float* beta, float *const yarray[], int incy, int batchCount);

aclblasStatus_t aclblasHSHgemvBatched(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n,
    const float* alpha, const uint16_t *const Aarray[], int lda,
    const uint16_t *const xarray[], int incx,
    const float* beta, uint16_t *const yarray[], int incy, int batchCount);

aclblasStatus_t aclblasHSSgemvBatched(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n,
    const float* alpha, const uint16_t *const Aarray[], int lda,
    const uint16_t *const xarray[], int incx,
    const float* beta, float *const yarray[], int incy, int batchCount);

aclblasStatus_t aclblasTSTgemvBatched(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n,
    const float* alpha, const uint16_t *const Aarray[], int lda,
    const uint16_t *const xarray[], int incx,
    const float* beta, uint16_t *const yarray[], int incy, int batchCount);

aclblasStatus_t aclblasTSSgemvBatched(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n,
    const float* alpha, const uint16_t *const Aarray[], int lda,
    const uint16_t *const xarray[], int incx,
    const float* beta, float *const yarray[], int incy, int batchCount);
```

| 变体 | `Aarray[i]` 类型 | `xarray[i]` 类型 | `yarray[i]`（原地输出）类型 | `alpha` / `beta` 类型 |
| --- | --- | --- | --- | --- |
| `S` | `FP32` | `FP32` | `FP32` | `FLOAT32`（Host） |
| `HSH` | `FP16` (`uint16_t`) | `FP16` (`uint16_t`) | `FP16` (`uint16_t`) | `FLOAT32`（Host） |
| `HSS` | `FP16` (`uint16_t`) | `FP16` (`uint16_t`) | `FP32` | `FLOAT32`（Host） |
| `TST` | `BF16` (`uint16_t`) | `BF16` (`uint16_t`) | `BF16` (`uint16_t`) | `FLOAT32`（Host） |
| `TSS` | `BF16` (`uint16_t`) | `BF16` (`uint16_t`) | `FP32` | `FLOAT32`（Host） |

## 二、需求分析（required）

### 2.1 功能需求

1. 完整支持 S / HSH / HSS / TST / TSS 5 个精度变体，`alpha`/`beta` 均为 Host 侧 `FLOAT32` 标量，内部累加与标量运算均在 `FP32` 完成，最终按 `y` 的 dtype 收窄。
2. 支持 `trans ∈ {ACLBLAS_OP_N, ACLBLAS_OP_T, ACLBLAS_OP_C}`；实数算子中 `OP_C` 等价于 `OP_T`。
3. **关键物理布局约束（2026-11-24 任务书修订）**：无论 `trans` 取何值，每个 `Aarray[i]` 指向的矩阵物理上恒为列主序 `lda × n`，前导维约束恒为 `lda >= max(1, m)`；`trans` 仅作用于逻辑运算 `op(A_i)`。
4. 支持三组 Device 侧指针数组 `Aarray[]`、`xarray[]`、`yarray[]` 指向任意独立非连续内存区域。
5. 支持任意非零正、负步长 `incx`、`incy`（负步长按反向遍历语义），仅读写逻辑元素，严禁修改步长空洞。
6. 严格支持 `batchCount = 0` / `m = 0` / `n = 0` 合法 quick return、`alpha = 0`（仅执行 `y_i = beta * y_i`，不读 `A_i`/`x_i`）与 `beta = 0`（不读旧 `y_i`，容忍旧 `y_i` 含 `NaN`）。

### 2.2 参数校验与边界语义

按任务书 §2.5 校验顺序执行：

| 校验序号 | 条件 | 返回状态码 / 处理方式 |
| --- | --- | --- |
| 1 | `handle == nullptr` | 返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| 2 | `trans` 不在 `{OP_N, OP_T, OP_C}` | 返回 `ACLBLAS_STATUS_INVALID_ENUM` |
| 3 | `m < 0 \|\| n < 0` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 4 | `lda < max(1, m)`（与 `trans` 无关） | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 5 | `incx == 0 \|\| incy == 0 \|\| incx == INT_MIN \|\| incy == INT_MIN` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 6 | `batchCount < 0` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 7 | `alpha == nullptr \|\| beta == nullptr` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 8 | `batchCount == 0 \|\| m == 0 \|\| n == 0` | 结构校验全部通过后直接返回 `ACLBLAS_STATUS_SUCCESS`，允许指针数组本体为 `nullptr`，不启动 kernel |
| 9 | `yarray == nullptr` 或（`alpha != 0` 时 `Aarray == nullptr \|\| xarray == nullptr`） | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |

- Host 侧校验指针数组本体非空，不对 Device 侧指针数组元素逐项回拷扫描；各 `y[i]` 之间不重叠及 `y[i]` 与 `A[i]/x[i]` 不重叠由调用方保证（注：测试集中若含负向重叠检测需求，按仓内 `gemv_batched` 既定口径与测试夹具对齐）。

### 2.3 任务拆解

| 模块 | 主要工作 |
| --- | --- |
| Host 接口层 | 5 变体公共参数校验、quick return、平台 AIV 核数与 UB 容量查询、单次发射 tiling 生成与发射状态码透传 |
| 指针预取与模板化 Kernel | 设备侧指针表 UB 块预取 + 模板化 `GemvBatchedKernel<TIn, TOut, IsTrans>`（与 `gemv_strided_batched` 共享核心计算内核理念） |
| 极低延迟小矩阵优化 | 针对中位 `gpu_ms ≈ 12.39 us` 场景，消除重复指针加载和核间同步，按 batch 聚簇分派 |
| 测试与自验层 | `test/gemv_batched/arch22/` 通用 GTest 工程，覆盖 5 变体 5000 条精度与 1000 条 910B3 性能用例 |
| 文档与交付层 | 设计文档、`blas/gemv_batched/README.md` 更新、`task_submission` 自测材料与主仓 PR |

## 三、详细设计（required）

### 3.1 数学定义与指针数组寻址

对第 $b \in [0, \text{batchCount})$ 个 batch，先从设备侧指针表获取该批次的 64 位设备基址：

$$
\text{ptrA}_b = \text{Aarray}[b], \qquad \text{ptrX}_b = \text{xarray}[b], \qquad \text{ptrY}_b = \text{yarray}[b]
$$

向量逻辑偏移采用 64 位整数计算：

$$
p_x(k) = x_{\text{start}} + k \cdot incx, \qquad p_y(k) = y_{\text{start}} + k \cdot incy
$$

其中 `OP_N` 时 $\text{lenX} = n, \text{lenY} = m$；`OP_T/C` 时 $\text{lenX} = m, \text{lenY} = n$。矩阵 $A_b$ 物理形状恒为列主序 $lda \times n$：

- **`ACLBLAS_OP_N`**：$y_b[p_y(r)] \leftarrow \alpha \sum_{c=0}^{n-1} A_b[c \cdot lda + r] \cdot x_b[p_x(c)] + \beta \cdot y_b[p_y(r)]$；
- **`ACLBLAS_OP_T` / `ACLBLAS_OP_C`**：$y_b[p_y(c)] \leftarrow \alpha \sum_{r=0}^{m-1} A_b[c \cdot lda + r] \cdot x_b[p_x(r)] + \beta \cdot y_b[p_y(c)]$。

### 3.2 指针表批量预取与二维调度策略

与固定步长的 `gemvStridedBatched` 相比，`gemvBatched` 的额外挑战在于每个 batch 都需通过三级指针表（`Aarray[b]`、`xarray[b]`、`yarray[b]`）间接寻址；同时 1000 条性能用例的 `gpu_ms` 中位数仅 **`12.1 ~ 12.7 us`**（最小 `8.0 us`），极易被指针表延迟与调度开销拖慢。核心优化设计如下：

1. **UB 指针表整块预取（Pointer Table Batch Prefetch）**：
   - 在核内 `Init` 或批循环入口，每个 AIV 核将所负责批次区间 `[bStart, bEnd)` 对应的连续 `uint64_t` 指针数组（`batchCount <= 256` 时全部三组指针总计仅 `3 × 256 × 8 B = 6 KB`！）一次性通过 `DataCopy` 预取到 UB 中，后续处理每个 batch 或每个输出 tile 时直接从 UB 读取基址，彻底消除重复的指针数组 GM 随机访存延迟！
2. **两级并行调度（批优先聚簇 + 输出分块）**：
   - 令输出维切块数为 $T_{\text{out}} = \lceil \text{lenY} / \text{tileOut} \rceil$，全局任务数为 $G = \text{batchCount} \times T_{\text{out}}$。
   - 当 `batchCount` 较大而单个矩阵较小（如 `batchCount = 64/256`、`m, n <= 128`）时，**按连续 batch 区间切分给各 AIV 核**：每个核连续消费自己的批次子集，指针预取一次命中，单 batch 内无需切分 `outTile`，一次加载完成该 batch 全部计算并写回，零冗余调度；
   - 当 `batchCount` 较小而矩阵较大（如 `batchCount = 1/8`、`m, n = 1024..4096`）时，沿 `(batchIdx, outTile)` 联合切分至全部活跃 AIV 核，每核先读取对应 `batchIdx` 的三组指针（同核跨相邻 `outTile` 时复用已缓存指针），确保 40+ AIV 核满载打满 HBM 带宽。
3. **纯缩放退化快路径（`alpha == 0`）**：
   - `beta == 1` 直接 Host 返回；否则下发轻量纯缩放 kernel，只预取 `yarray[]` 指针表并对每个 `y[b]` 执行缩放或清零（`beta == 0` 不读旧 `y[b]`），完全不访问 `Aarray`/`xarray`。

### 3.3 总体实现架构

```mermaid
flowchart TD
    A["5 变体 Host 入口 (S/HSH/HSS/TST/TSS)"] --> B["统一参数校验 (lda >= max(1,m))"]
    B --> C{"batchCount==0 || m==0 || n==0?"}
    C -->|是| D["返回 SUCCESS"]
    C -->|否| E{"alpha == 0?"}
    E -->|是| F["beta==1 返回 / 否则仅预取 yarray 执行批缩放"]
    E -->|否| G["计算 (batch, outTile) 调度网格并单次下发 Kernel"]
    G --> H["AIV 核一次性预取所属区间的 Aarray/xarray/yarray 至 UB"]
    H --> I{"trans == OP_N?"}
    I -->|是| J["行块并行 + 连续列段 FP32 Axpy 累加"]
    I -->|否| K["列块并行 + 复用 x 切片向量点积归约"]
    J --> L["UB 内 FP32 alpha/beta 缩放 → 按 TOut 精确写回 yarray[b]"]
    K --> L
```

计划新增/完善以下文件：

```text
blas/gemv_batched/arch22/gemv_batched_tiling_data.h
blas/gemv_batched/arch22/gemv_batched_kernel.h
blas/gemv_batched/arch22/gemv_batched_kernel.cpp
blas/gemv_batched/arch22/gemv_batched_host.cpp
test/gemv_batched/arch22/gemv_batched_npu_wrapper.h
test/gemv_batched/arch22/gemv_batched_test.cpp
test/gemv_batched/arch22/gemv_batched_test.csv
```

同时保留既有 `cgemv_batched_*` 不受影响，在 `test/gemv_batched/CMakeLists.txt` 中注册 `arch22` 目标，并更新 `blas/gemv_batched/README.md`。

#### 3.3.1 Host 侧设计

1. 5 个公开接口统一委托至公共 Host 调度函数，严格遵循 §2.2 参数校验顺序。
2. 动态获取平台 AIV 核数与 UB 容量（`DAV_2201` 192 KB），结合 `(m, n, batchCount, dtype)` 选择“批聚簇模式”或“批×输出联合切分模式”。
3. 零动态堆分配构造轻量 `GemvBatchedTilingData` 并异步发射，严格检查并透传发射状态码。

#### 3.3.2 Tiling 设计

| 字段 | 类型 | 用途 |
| --- | --- | --- |
| `aArrayAddr` / `xArrayAddr` / `yArrayAddr` | `uint64_t` | 三组 Device 侧指针数组首地址 |
| `m` / `n` / `lda` / `batchCount` | `int32_t` | 矩阵物理维度（`A` 恒 `lda×n`）与批次数 |
| `incx` / `incy` / `xStart` / `yStart` | `int64_t` | 64 位步长与负步长起点 |
| `alpha` / `beta` | `float` | FLOAT32 标量值 |
| `variantId` / `isTrans` / `betaIsZero` / `unitStride` | `int32_t` | 变体编号、转置、绕过读 y 与单位步长标志 |
| `schedMode` / `tileOut` / `tileInner` / `usedCores` | `int32_t` | 批聚簇/联合切分模式、输出/内维分块与活跃 AIV 核数 |

#### 3.3.3 Kernel 侧分级策略

1. **`OP_N` 连续列段向量化**：每输出行块保持 FP32 累加器常驻 UB；以双缓冲搬入 `A_b` 连续列切片（FP16/BF16 按 2B 读入再 Cast 为 FP32），直接乘对应标量 `x_b[c]` 累加，单次写回 `y_b`。
2. **`OP_T/C` 多列并行复用 `x`**：在 UB 缓存 `x_b` 的连续切片（`tileR` 个 FP32），同时搬入 `colBlk`（4～8）列 `A_b` 对应切片做向量乘加后 `ReduceSum`，显著降低 `x_b` 重复读取。
3. **小批次极速路径**：当单 batch 的 `A_b`、`x_b`、`y_b` 全部可放入单核 UB 时（如 `m, n <= 64`），单次连续搬入整个小矩阵并在 UB 寄存器内完成全量计算，最大化小矩阵吞吐。

### 3.4 数据搬运与内存安全

1. `Aarray/xarray/yarray` 指针预取严格限定在 `[0, batchCount)` 范围内，不越界读取指针表。
2. 每个 batch 内部对 `A_b`、`x_b`、`y_b` 的访问均使用 `int64_t` 偏移，精确使用 `DataCopyPad` 处理非 32 字节对齐尾块，不踩踏 `lda` padding 或 `y_b` 步长空洞。
3. UB 预算控制在 `<= 160 KB`（其中三组指针表预取最多占 6 KB，对超大批次可按每窗 128 个 batch 滑动预取），确保任意合法 `batchCount` 与 `(m, n)` 均无 UB 溢出风险。

### 3.5 精度策略

- 5 变体统一在 `FP32` 域内完成乘加、归约与 `alpha/beta` 缩放，按各自输出 dtype 执行单次收窄：
  - `S` / `HSS` / `TSS` → `FLOAT32`（`rtol = atol = 2^-13`、`max_abs_error <= 1e-2` 或 `32 ULP`）；
  - `HSH` → `FLOAT16`（`rtol = atol = 2^-10`、`max_abs_error <= 1e-1` 或 `32 ULP`）；
  - `TST` → `BFLOAT16`（`rtol = atol = 2^-7`、`max_abs_error <= 1e-1` 或 `32 ULP`）。
- 严格遵守 `beta = 0` 不读旧 `y`、`alpha = 0` 不读 `A/x`、`Inf/NaN` 按 IEEE-754 正常传播。

### 3.6 硬件资源使用

| 硬件资源 | 使用方式 | 瓶颈与优化重点 |
| --- | --- | --- |
| AIV（Vector 核） | 按 batch 聚簇或 `(batch, outTile)` 联合并行，承担预取、Cast、FMA/ReduceSum 与 Epilogue | 中位 `gpu_ms ≈ 12.39 us`，靠单核批聚簇和单次发射压缩调度与启动开销 |
| UB（192 KB/核） | 缓存指针表窗口（≤ 6 KB）、`x` 切片、双缓冲 `A` 与 FP32 累加器 | 一次批量预取指针表，彻底避免每 batch 标量读指针延迟 |
| MTE2 / MTE3 | `A_b` 连续列突发读与紧凑 2B FP16/BF16 加载 | `OP_T` 多列复用 `x_b` + `OP_N` 连续列读打满 HBM 有效带宽 |
| GM | 访问三组指针数组及独立 `A_b/x_b/y_b`，零常规 workspace | 64 位寻址，无跨核原子冲突 |

## 四、可维可测分析

### 4.1 测试环境与基准

| 项目 | 计划配置 |
| --- | --- |
| 目标硬件 | Atlas 800T A2（Ascend 910B3，正式性能测试设备）及 Atlas A3 |
| CANN 版本 | CANN 9.1.0 |
| 精度参考 | Netlib `cblas_sgemv` 逐 batch 参考（及 FP64 累加→输出 dtype 收窄对照） |
| 性能采集（正式） | `msprof op` 采集 kernel `Task Duration(us)`（warmup 5 + 10 有效样本平均），5 变体逐条对比 `gpu_baseline.csv` |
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
| `S` (`sgemv_batched`) | 200 | `0.0081 ms` | `0.0127 ms` | `0.2687 ms` | 全部 `<= 1.25 * gpu_ms`（`>= 0.8x`） |
| `HSH` (`hsh_gemv_batched`) | 200 | `0.0080 ms` | `0.0121 ms` | `0.4063 ms` | 全部 `<= 1.25 * gpu_ms`（`>= 0.8x`） |
| `HSS` (`hss_gemv_batched`) | 200 | `0.0081 ms` | `0.0123 ms` | `0.4072 ms` | 全部 `<= 1.25 * gpu_ms`（`>= 0.8x`） |
| `TST` (`tst_gemv_batched`) | 200 | `0.0080 ms` | `0.0121 ms` | `0.4066 ms` | 全部 `<= 1.25 * gpu_ms`（`>= 0.8x`） |
| `TSS` (`tss_gemv_batched`) | 200 | `0.0084 ms` | `0.0124 ms` | `0.4071 ms` | 全部 `<= 1.25 * gpu_ms`（`>= 0.8x`） |

### 4.4 功能用例设计

任务包规定精度全量 5000 条（5 变体各 1000 条）+ 性能子集 1000 条（5 变体各 200 条，含约 12% 非默认 `alpha/beta`）：

| 测试类别 | 覆盖点 |
| --- | --- |
| 变体与转置 | S / HSH / HSS / TST / TSS 全覆盖；`OP_N / OP_T / OP_C` 全覆盖（实数 `OP_C == OP_T`） |
| 维度与批次 | `m,n ∈ {0..4096}`；`batchCount ∈ {0,1,2,3,8,16,64,256}`（性能子集含 1/8/64） |
| `lda` 修订语义 | 重点验证 `trans != N` 且 `m != n` 时按 `lda >= max(1, m)`、物理 `lda × n` 正确计算与校验；含 `+1/+8/+64` padding |
| 非连续指针与步长 | 各 batch 分配离散独立设备地址；`incx/incy ∈ {±1,±2,±3,7,8,16,31,64,127}` 及空洞哨兵保护 |
| 标量与特殊值 | `alpha,beta ∈ {0,1,-1,±1e4}`；`beta=0` 且 `y` 含 `NaN`；`alpha=0` 且 `x` 含 `NaN`；FP16/BF16 `Inf`/`NaN` 传播 |
| 负向校验 | 空句柄、非法 `trans`（`INVALID_ENUM`）、负 `m/n/batchCount`、`lda < max(1,m)`、`incx/incy=0`、空指针数组 |

### 4.5 调试与定位能力

- Host 参数异常路径明确打印变体名与非法参数值；Debug 开关输出调度模式（批聚簇 vs 联合切分）、`tileOut` 与活跃核数。
- 针对离散指针数组性能瓶颈，通过 `msprof op` 对比指针批预取开启前后的 MTE2/Scalar 占比，量化优化收益。

### 4.6 兼容性与维护性

1. 复用 `include/cann_ops_blas.h`（L287–L306）既有 5 个声明，与同目录既有 `cgemv_batched_*` 完全解耦。
2. 与 `gemv_strided_batched` 共享一致的算法范式与精度口径，代码结构简洁易于维护。

## 五、交付件与计划

| 阶段 | 交付内容 | 完成标准 |
| --- | --- | --- |
| 设计阶段 | 本设计文档与设计文档 PR | 社区评审通过并合入 `cann-ops-competitions` |
| 基础实现 | `blas/gemv_batched/arch22/` 5 变体实现 | `build.sh --ops=sgemv_batched --soc=ascend910b3` 编译通过 |
| 精度自验 | `test/gemv_batched/arch22/` 5000 条全量测试 | 5 变体各 1000 条精度、修订 `lda` 与负向用例全部 PASS |
| 性能优化 | UB 指针表预取、批聚簇调度与多列复用 `x` | 5 变体合计 1000 条性能用例 `msprof op` 全部达标（`<= 1.25x gpu_ms`） |
| 验收交付 | `task_submission/` 完整报告日志与 `cann/ops-blas` PR | 通过社区验收并完成合入 |

## 六、风险与应对

| 风险 | 影响 | 应对措施 |
| --- | --- | --- |
| 三组设备指针数组逐批解引用带来严重延迟 | 5 变体中位 `gpu_ms ≈ 12.39 us`，标量读指针会拖垮小批性能 | 在核内入口按连续窗口批量 `DataCopy` 预取 `Aarray/xarray/yarray` 至 UB，零重复 GM 取址 |
| `trans != N` 误用 `lda >= max(1, n)` | 违背 2026-11-24 任务书修订导致转置用例全错 | 严格统一为物理 `lda × n`、`lda >= max(1, m)` |
| 小矩阵批量（`batchCount=64/256`）切分过细导致尾核负载不均 | 部分 AIV 核空转或启动开销放大 | 启用批优先聚簇模式，使每核顺序消化连续子批次，提升 L2 局部性并压低循环开销 |
| `cgemv_batched_*` 与新实数 5 变体符号或构建冲突 | 破坏已有复数批 GEMV 目标 | 文件命名与符号空间完全隔离，在 `CMakeLists.txt` 清晰划分构建目标 |

## 七、评审检查项

- [ ] 5 个接口签名全部复用 `include/cann_ops_blas.h`（L287–L306），无私有 API。
- [ ] 严格落实 2026-11-24 修订：`A[i]` 恒为 `lda × n`、`lda >= max(1, m)`（与 `trans` 无关）。
- [ ] 设备侧指针数组采用 UB 批量预取，不假设批间地址连续，也不在 Host 侧非法解引用设备指针数组元素。
- [ ] 5 变体全部在 FP32 域内累加与缩放，按 S/HSS/TSS（FP32）、HSH（FP16）、TST（BF16）分别验收。
- [ ] 保护既有 `cgemv_batched_*` 不受改动影响，正确处理 `beta=0`、`alpha=0`、`m/n/batchCount=0`。
- [ ] 5000 精度 + 1000 性能口径与 `msprof op` 正式判据表述准确，未将目标基线混作实测数据。
