# aclblasSgemvBatched 类5算子（Atlas A2/A3）算子设计文档

# 一、需求背景（required）

## 1.1 需求来源

- **任务名称**：11月社区任务-gemvBatched类5算子开发（A2/A3）
- **任务详情页**：`https://www.hiascend.com/activities/task-center/details/d82eff6522c34a1a89710f93bb8926b7`
- **适配硬件**：Atlas A2/A3 系列产品（性能测试设备：Atlas 800T A2 (910B3)，架构标识 `arch22`）
- **CANN 版本**：CANN 9.1.0
- **目标代码仓**：`https://gitcode.com/cann/ops-blas`
  - 算子实现目录：`blas/gemv_batched/arch22/`
  - 测试工程目录：`test/gemv_batched/arch22/`
- **任务书依据**：`aclblasSgemvBatched_AtlasA2_A3_task_doc.md`（随任务包提供，涵盖 `aclblasSgemvBatched`/`aclblasHSHgemvBatched`/`aclblasHSSgemvBatched`/`aclblasTSTgemvBatched`/`aclblasTSSgemvBatched` 共 5 个 API）
- **随包测试脚本**：`test_cases/{sgemv_batched,hsh_gemv_batched,hss_gemv_batched,tst_gemv_batched,tss_gemv_batched}/` 下各自的 `gen_csv.py`、`gpu_baseline.csv`、`README.md`、`verify_accuracy.py`、`verify_performance.py`

## 1.2 背景介绍

### 1.2.1 `aclblasSgemvBatched` 类算子实现优化背景

本任务面向昇腾 NPU（Atlas A2/A3 系列），使用 Ascend C 编程语言，基于 `ops-blas` 开源仓工程，批量开发单精度/半精度实数**批量矩阵-向量乘（Batched GEMV）**算子族：`aclblasSgemvBatched`（S，FP32 全程）、`aclblasHSHgemvBatched`（HSH，FP16 输入输出）、`aclblasHSSgemvBatched`（HSS，FP16 输入/FP32 输出）、`aclblasTSTgemvBatched`（TST，BF16 输入输出）、`aclblasTSSgemvBatched`（TSS，BF16 输入/FP32 输出），共 5 个 API，对标 NVIDIA cuBLAS 对应接口，数学语义参考 Netlib BLAS `sgemv`。

在 `ops-blas` 开源工程中：

1. 工程采用**句柄式 BLAS 接口 + Ascend C Kernel 直调**模式，由接口内部通过 `handle` 关联的 `aclrtStream` 异步下发 NPU Kernel，无需额外的中间调度框架。
2. 仓库公共头文件 `include/cann_ops_blas.h`（约 L287-308）已声明 5 个接口原型，且 `blas/gemv_batched/arch35/gemv_batched_host.cpp` 与 `test/gemv_batched/arch35/` 已包含面向更高代架构（Ascend 950PR）的参考实现与测试框架；`blas/gemv_batched/arch22/` 当前仅有 `cgemv_batched_*`（复数实现），本任务补齐 5 个实数变体。
3. 本次设计针对 **Atlas A2/A3（`arch22`）** 补齐 5 个变体的 Host 参数校验、AIV 多核负载均衡 Tiling、UB 向量化计算 Kernel，以及基于 CSV/ATK 的全量精度与性能测试工程，并对齐任务书 §2.5 的 9 类异常校验顺序、Host/Device 双指针模式与批量 quick return 语义。

### 1.2.2 标杆算子现状分析

#### 1.2.2.1 标杆支持的数据类型、格式与参数语义

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | dtype | 排布格式 | 维度（shape） | 值域范围 | 异常行为 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `handle` | 输入 | `ops-blas` 上下文句柄，携带 stream | scalar | - | - | - | 有效已创建句柄 | 为 `nullptr` 时返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| `trans` | 属性 | `op(A_i)` 的运算类型：N/T/C；实数算子 `C≡T`（不做共轭） | attr | int（枚举） | - | - | `{ACLBLAS_OP_N, ACLBLAS_OP_T, ACLBLAS_OP_C}` | 非法枚举返回 `ACLBLAS_STATUS_INVALID_ENUM` |
| `m` | 属性 | `A_i` 的行数 | attr | int | - | - | $m \ge 0$ | $m<0$ 返回 `INVALID_VALUE`；$m=0$ 为合法 quick return |
| `n` | 属性 | `A_i` 的列数 | attr | int | - | - | $n \ge 0$ | $n<0$ 返回 `INVALID_VALUE`；$n=0$ 为合法 quick return |
| `alpha` | 输入 | FLOAT32 标量乘数（Host 标量，与 dtype 无关） | scalar | FLOAT32 | - | - | 任意有限 float | 为 `nullptr` 时返回 `INVALID_VALUE` |
| `Aarray` | 输入 | `A_i` 指针数组（元素个数 = `batchCount`），各 batch 的 `A_i` 为 Device 侧矩阵首地址 | tensor（指针数组） | 按变体（FP32/FP16/BF16，均以 `uint16_t` 承载半精度位模式） | ND | 每个 `A_i` 恒为 `lda×n`（与 trans 无关） | 全值域 | `batchCount>0` 且 `m,n>0` 时为空返回 `INVALID_VALUE` |
| `lda` | 属性 | `A_i` 的前导维度（与 trans 无关） | attr | int | - | - | `lda ≥ max(1, m)` | 低于下界返回 `INVALID_VALUE` |
| `xarray` | 输入 | `x_i` 指针数组（元素个数 = `batchCount`） | tensor（指针数组） | 按变体 | ND | `x_i` 长度：N 时为 `n`，否则为 `m` | 全值域 | `batchCount>0` 且逻辑长度 >0 时为空返回 `INVALID_VALUE` |
| `incx` | 属性 | `x_i` 的元素步长（支持负步长反向遍历） | attr | int | - | - | 非零 int | `incx==0` 返回 `INVALID_VALUE` |
| `beta` | 输入 | FLOAT32 标量乘数；`beta=0` 时不读取 `y` 旧值 | scalar | FLOAT32 | - | - | 任意有限 float | 为 `nullptr` 时返回 `INVALID_VALUE` |
| `yarray` | 原地输出 | `y_i` 指针数组（元素个数 = `batchCount`） | tensor（指针数组） | 按变体 | ND | `y_i` 长度：N 时为 `m`，否则为 `n` | 全值域 | `batchCount>0` 且逻辑长度 >0 时为空返回 `INVALID_VALUE` |
| `incy` | 属性 | `y_i` 的元素步长（支持负步长反向遍历） | attr | int | - | - | 非零 int | `incy==0` 返回 `INVALID_VALUE` |
| `batchCount` | 属性 | batch 数 | attr | int | - | - | `batchCount ≥ 0` | `<0` 返回 `INVALID_VALUE`；`=0` 为合法 no-op |

**5 个变体 dtype 约定**：

| 变体 | A | x | y（输出 dtype） | alpha / beta |
| --- | --- | --- | --- | --- |
| S（`aclblasSgemvBatched`） | FP32 | FP32 | FP32 | FLOAT32 |
| HSH（`aclblasHSHgemvBatched`） | FP16 | FP16 | FP16 | FLOAT32 |
| HSS（`aclblasHSSgemvBatched`） | FP16 | FP16 | FP32 | FLOAT32 |
| TST（`aclblasTSTgemvBatched`） | BF16 | BF16 | BF16 | FLOAT32 |
| TSS（`aclblasTSSgemvBatched`） | BF16 | BF16 | FP32 | FLOAT32 |

`uint16_t` 仅承载 FP16/BF16 的位模式，接口签名与 cuBLAS 参数序列逐参数一致；alpha/beta 始终为 FLOAT32 Host 标量，半精度/bf16 变体在 FP32 下完成乘加后按输出 `y` 的 dtype 收窄。

#### 1.2.2.2 标杆算子实现描述

对标 cuBLAS `cublasSgemvBatched` / `cublasHSHgemvBatched` / `cublasHSSgemvBatched` / `cublasTSTgemvBatched` / `cublasTSSgemvBatched`，核心数学公式为：

$$y_i = \alpha \cdot \mathrm{op}(A_i) \cdot x_i + \beta \cdot y_i,\quad i = 0, 1, \ldots, \text{batchCount}-1$$

1. **每个 batch 独立计算**：`Aarray`/`xarray`/`yarray` 为 Device 侧指针数组，元素个数为 `batchCount`；各 batch 的 `y_i` 之间不得重叠，由调用方保证，batch 间互不依赖、无需跨 batch 同步。
2. **物理布局与转置语义**：`A_i` 按列主序存储，**恒为 `lda×n`**（与 trans 无关），`lda ≥ max(1, m)`；`trans=ACLBLAS_OP_N` 时 `op(A_i)` 为 `m×n`（`x_i` 长度 `n`，`y_i` 长度 `m`）；`trans≠N` 时 `op(A_i)=A_i^T` 为 `n×m`（`x_i` 长度 `m`，`y_i` 长度 `n`）。转置只作用于 `op(A_i)`，不改变 `A_i` 的物理存储形状，与 cuBLAS 13.5 `cublas<t>gemvBatched`（PDF p97：`lda x n`、`lda >= max(1, m)`）一致。
3. **实数退化语义**：`OP_C` 在实数算子中等价于 `OP_T`（不做共轭）。
4. **退化与 quick return 语义**：`alpha=0` 时只执行 `y=beta*y`，不读取 `A`/`x`；`beta=0` 时不读取 `y` 旧值；`batchCount=0`、`m=0` 或 `n=0` 均为合法 quick return，直接返回 `ACLBLAS_STATUS_SUCCESS`，不引用 `A`/`x`/`y`、不启动 Kernel，此时三个指针数组允许为空。
5. **非连续访存语义**：支持 `incx`/`incy` 非零跨步访问（含负步长反向遍历语义）；`A_i` 按 `lda` 列主序带填充访问；不支持广播，各 batch 的操作数之间互不广播。

#### 1.2.2.3 标杆算子实现流程图

```mermaid
flowchart TD
    A["入口: 接收 handle, trans, m, n, alpha, Aarray, lda, xarray, incx, beta, yarray, incy, batchCount"] --> B["结构参数校验: handle -> trans -> m/n -> lda -> incx/incy -> batchCount"]
    B -->|"校验失败"| E["返回对应错误码"]
    B -->|"通过且 batchCount==0 或 m==0 或 n==0"| OK1["直接返回 SUCCESS (不访问 Aarray/xarray/yarray)"]
    B -->|"通过且 batchCount>0 且 m,n>0"| C["指针数组校验: alpha/beta 非空, Aarray/xarray/yarray 非空"]
    C -->|"存在 nullptr"| E2["返回 INVALID_VALUE"]
    C -->|"均非空"| D["按 batchCount 并行展开, 逐 batch 异步下发 Kernel"]
    D --> F{"alpha == 0?"}
    F -->|"是"| OK2["本 batch: y_i = beta * y_i (不读取 A_i/x_i)"]
    F -->|"否"| G["本 batch: y_i = alpha * op(A_i) * x_i + beta * y_i"]
    OK2 -->|"全部 batch 处理完"| OK3["返回 ACLBLAS_STATUS_SUCCESS"]
    G -->|"全部 batch 处理完"| OK3
```

---

# 二、需求分析（required）

## 2.1 需求描述与拆解

### 2.1.1 需求描述

基于 `ops-blas` 开源工程与 Ascend C 编程模型，在 Atlas A2/A3（`arch22`）硬件平台上设计并实现 `aclblasSgemvBatched` 及 HSH/HSS/TST/TSS 共 5 个批量实数 GEMV 变体，以及其完备的自验测试工程，确保接口行为、边界错误码、计算精度全面对齐 cuBLAS 对应接口，并在 Atlas 800T A2 (910B3) 上达到标杆性能要求。

### 2.1.2 需求拆解

1. **接口与工程规范对齐**：复用 `include/cann_ops_blas.h` 现有声明，禁止新增私有平行 API；5 个变体源码落盘至 `blas/gemv_batched/arch22/`，测试工程落盘至 `test/gemv_batched/arch22/`，复用/扩展 `test/gemv_batched/arch35/` 的通用 `gemv_batched_test` 工程并在 `test/gemv_batched/CMakeLists.txt` 注册 `arch22` 目标。
2. **输入与布局支持**：完整支持 `ACLBLAS_OP_N`/`ACLBLAS_OP_T`/`ACLBLAS_OP_C` 三种转置模式（`OP_C≡OP_T`）；支持 5 种 dtype 组合（S/HSH/HSS/TST/TSS）；支持任意合法非零步长（含负步长与大步长如 `127`）；支持 `batchCount` 从 0 到数千的范围。
3. **严格的结构参数校验顺序**：对齐任务书 §2.5 的校验层级（`handle → trans → m/n → lda → incx/incy → batchCount → alpha/beta → Aarray/xarray/yarray → quick return`），确保 `batchCount=0`/`m=0`/`n=0` 不豁免结构参数校验，`alpha=0` 在指针校验之后触发且不访问 `A`/`x` 数据内容（避免 `0 * NaN = NaN` 污染 `y`）。
4. **精度与特殊语义达标**：满足生态算子开源精度标准（S/HSS/TSS 按 FLOAT32 判定 `rtol=atol=2^-13`；HSH 按 FLOAT16 判定 `2^-10`；TST 按 BFLOAT16 判定 `2^-7`），`matched_ratio ≥ 0.99` 且满足 `max_abs_error_limit`。
5. **性能达标**：在 Atlas 800T A2 (910B3) 上基于 `msprof op` 采集 Kernel `Task Duration(us)`，全性能子集单用例达到 `gpu_baseline.csv` 中 GPU kernel-only 耗时 `gpu_ms` 的 `0.8x` 以上性能（即 `NPU_kernel_ms ≤ gpu_ms / 0.8`）。

## 2.2 外部组件与内部适配模块

### 2.2.1 外部组件依赖

| 组件/工具 | 版本/来源 | 作用说明 |
| --- | --- | --- |
| CANN 软件栈 | CANN 9.1.0 | 提供 AscendCL 运行时、Ascend C 编译工具链与基础向量指令库 |
| `ops-blas` 基础公共头 | `include/cann_ops_blas_common.h` 等 | 提供 `aclblasHandle_t`、`aclblasOperation_t`、`aclblasStatus_t` 及指针模式判断接口 |
| Netlib CBLAS | 3.10.0（`cblas_sgemv`） | CPU 侧 Golden 真值生成器，逐 batch 调用一次，用于精度比对 |
| ATK / GoogleTest | `ops-blas` 测试框架 | CSV 驱动执行精度、负向与性能交叉验证用例 |
| `msprof op` | CANN Profiling 工具 | 采集正式验收用 NPU kernel `Task Duration(us)` |

### 2.2.2 内部适配模块规划

| 模块分类 | 仓内路径 | 拟适配与实现内容 |
| --- | --- | --- |
| 公共接口声明 | `include/cann_ops_blas.h` | 复用已有 5 个声明（约 L287-308），不做修改 |
| Host 侧接口与 Tiling | `blas/gemv_batched/arch22/` | 实现 5 个变体参数校验、Host/Device 指针模式识别、AIV 核数选择、batch×行维度负载均衡 Tiling 与 TilingKey 生成、Kernel Launch |
| Kernel 侧计算实现 | `blas/gemv_batched/arch22/` | 实现 `arch22` 专用 Ascend C Kernel：小规模 UB 向量驻留优化、大规模分块流式计算、半精度/bf16 向量化累加与收窄 |
| 构建与算子注册 | `blas/gemv_batched/CMakeLists.txt` 等 | 在 `arch22` 编译目标中接入 5 个变体源文件 |
| 自验测试工程 | `test/gemv_batched/arch22/` | 新建 CSV 解析（统一支持 `aarray_fill`/`xarray_fill`/`yarray_fill`、`RANDOM_NORM_5_5`、`GAUSS_NORM_0_1` 等 Token）、`cblas_sgemv` 逐 batch Golden 对接、`[PERF] case=... avg_us=...` 计时打印 |

## 2.3 需求模块设计

### 2.3.1 Ascend C 算子原型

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

- `Aarray`/`xarray`/`yarray` 均为**指针数组**，元素个数等于 `batchCount`，每个元素是对应 batch 的 Device 侧数据首地址。
- `handle` 内部携带 `aclblasPointerMode_t`，决定 `alpha`/`beta` 是 Host 标量还是 Device 标量；Device 模式下由 Kernel 入口读取后判零。

### 2.3.2 参数合法性校验顺序（9 步契约）

严格遵循任务书 §2.5 规定的校验顺序，确保多异常叠加场景返回值确定：

| 校验序号 | 校验条件 | 返回状态码 | 设计说明 |
| --- | --- | --- | --- |
| 1 | `handle == nullptr` | `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` | 优先检查上下文句柄有效性 |
| 2 | `trans` 不在 `{N, T, C}` 枚举内 | `ACLBLAS_STATUS_INVALID_ENUM` | `ops-blas` 统一枚举错误码（与 cuBLAS 返回 `INVALID_VALUE` 属有意差异） |
| 3 | `m < 0` 或 `n < 0` | `ACLBLAS_STATUS_INVALID_VALUE` | 负阶数即刻拦截，不因 `m=0`/`n=0` 而豁免 |
| 4 | `lda < max(1, m)` | `ACLBLAS_STATUS_INVALID_VALUE` | 前导维度下界与 `trans` 无关 |
| 5 | `incx == 0 \|\| incy == 0` | `ACLBLAS_STATUS_INVALID_VALUE` | 排除零步长，非零负步长合法 |
| 6 | `batchCount < 0` | `ACLBLAS_STATUS_INVALID_VALUE` | 负 batch 数非法 |
| 7 | `alpha == nullptr \|\| beta == nullptr` | `ACLBLAS_STATUS_INVALID_VALUE` | 标量指针不可为空（即使 `batchCount=0` 时仍需校验，保证确定性） |
| 8 | `batchCount == 0 \|\| m == 0 \|\| n == 0` | `ACLBLAS_STATUS_SUCCESS` | 结构参数全部合法后触发的合法 quick return；不引用 `Aarray`/`xarray`/`yarray`，此时三者允许为空 |
| 9 | `batchCount>0 且 m,n>0` 时 `Aarray/xarray/yarray` 含 `nullptr` | `ACLBLAS_STATUS_INVALID_VALUE` | 工作指针数组本身或其内部元素不可为空；校验通过后异步下发 Kernel，`alpha==0` 时 Kernel 内部只做 `y=beta*y`，不读取 `A`/`x` |

> 说明：`batchCount=0`、`m=0` 或 `n=0` 为**合法 no-op**，不是 INVALID（与部分旧批次 `CgemvBatched` 的口径不同，以本任务书 §2.4/§2.5 为准）；非法 `trans` 返回 `INVALID_ENUM`，其余非法入参返回 `INVALID_VALUE`。

---

# 三、详细设计（required）

## 3.1 算子分析

### 3.1.1 数学语义与向量化拆解

设第 $i$ 个 batch 的计算为 $y_i \leftarrow \alpha \cdot \mathrm{op}(A_i) \cdot x_i + \beta \cdot y_i$。当 `trans=N` 时，对 `op(A_i)` 的第 $r$ 行（$0 \le r < m$）：

$$y_i[r] \leftarrow \alpha \sum_{c=0}^{n-1} A_i[r, c] \cdot x_i[c] + \beta \cdot y_i[r]$$

当 `trans≠N` 时，`op(A_i) = A_i^T`，对输出第 $r$ 行（$0 \le r < n$，对应 $A_i$ 的第 $r$ 列）：

$$y_i[r] \leftarrow \alpha \sum_{c=0}^{m-1} A_i[c, r] \cdot x_i[c] + \beta \cdot y_i[r]$$

两种转置模式本质都是"矩阵某一维度的内积累加"，区别仅在于沿矩阵的行方向还是列方向遍历累加轴，这决定了 Kernel 内访存的连续性（`trans=N` 时按列主序矩阵做行内积，天然不连续；`trans≠N` 时做列内积，天然连续）。

### 3.1.2 支持数据类型与形状

- **支持数据类型**：S（FP32/FP32/FP32）、HSH（FP16/FP16/FP16）、HSS（FP16/FP16/FP32）、TST（BF16/BF16/BF16）、TSS（BF16/BF16/FP32）；`uint16_t` 承载 FP16/BF16 位模式，alpha/beta 恒为 FLOAT32 Host 标量。
- **支持形状**：`m, n ∈ [0, 4096]`（含 2 的幂次 ±1、奇数、非对齐值如 `33/65/127/1025`、及边界 `4095/4096`）；`batchCount ∈ {0,1,2,3,8,16,64,256}`；`lda` 支持紧凑布局与 padding（`+1/+8/+64`）；`incx`/`incy` 支持 `±1/±2/±3` 及大步长 `{7,8,16,31,64,127}`（含负值）。
- **批量规模上限估算**：性能子集最大用例约为 `m=n=4096, batchCount=1`（单 batch 大矩阵）与 `m=2049,n=1,batchCount=16`（多 batch 小矩阵）两类极端形态并存，Host 侧内存预算按单用例 ≤ 512MB（设计选择）校验。

### 3.1.3 性能瓶颈与设计导向

- **访存特征（Memory-Bound 为主）**：GEMV 的算术强度低（每次乘加约 2 FLOP，对应 1 次矩阵元素读取），性能上限几乎完全取决于 **HBM 读取带宽利用率**与**向量化连续访存效率**；当 `trans=N` 时矩阵按列主序存储但需要按行内积，天然导致跨列跳跃读取，是本算子设计的核心挑战。
- **批量维度的并行机会**：`batchCount` 个独立子问题天然无依赖，可作为比单矩阵内部切分更粗粒度、更均衡的并行轴，尤其适合 `batchCount` 较大、单 batch 矩阵较小的场景（如任务书基线中 `batchCount=16, m=2049, n=1` 这类瘦高矩阵）。
- **工程优化核心点**：
  1. **二维负载均衡切分（batch × 输出行）**：将 `batchCount` 个子问题的总输出行数 $\sum_i m_i^{out}$（`trans=N` 时为 $m$，否则为 $n$；本任务所有 batch 共享同一个 `m`、`n`，故总输出元素数为 `batchCount × m_out`）均摊到各 AIV 核，避免"按 batch 整体分核"在 `batchCount` 小于核数时产生的核心闲置。
  2. **`trans` 分支的访存适配**：`trans≠N` 路径对 `A_i` 做列内积，可直接使用 `DataCopy` 连续搬运；`trans=N` 路径对 `A_i` 做行内积，采用"多行同时累加 + 向量化部分和"策略规避逐元素跨列访存。
  3. **64 位寻址**：批量场景下 `batchCount × m × n` 累计地址偏移量远超 32 位整型范围（如 `batchCount=256, m=n=4096` 对应单变体数据量可达数 GB），所有偏移计算采用 `int64_t`。

## 3.2 算子实现方案

### 3.2.1 Host 侧设计

#### 1. 分核策略（batch × 输出行二维负载均衡）

记单 batch 输出向量长度为 $M_{out}$（`trans=N` 时 $M_{out}=m$，否则 $M_{out}=n$），总工作量为 $T = \text{batchCount} \times M_{out}$（即需要产出的 `y` 标量元素总数）。

1. **动态缩核**：获取当前平台 AIV 核心数 $C_{\max}$（如 Atlas 800T A2 为 40/48 核，实际由 `GetCoreNumAiv()` 决定）。设置单核最小有效任务粒度阈值 `MIN_ROWS_PER_CORE = 256`（对应至少 256 个输出元素，约 1KB FP32 数据），实际使用核数：
   $$C = \min\left(C_{\max}, \max\left(1, \left\lceil \frac{T}{\text{MIN\_ROWS\_PER\_CORE}} \right\rceil\right)\right)$$
   当 `batchCount × M_out` 较小（如单用例 `batchCount=1, m=64`）时仅启用少量核心，减少多核同步与调度开销；当总工作量较大时打满全部 AIV 核心。
2. **一维任务空间展开与大小核分块**：将 `batchCount` 个 batch 的输出行在逻辑上拼接为一条长度为 $T$ 的一维任务序列（第 $i$ 个 batch 占据 $[i \cdot M_{out}, (i+1) \cdot M_{out})$ 区间），按 `baseRows = T / C`、`remRows = T % C` 做大小核分块：前 `remRows` 个核各负责 `baseRows + 1` 行，其余核各负责 `baseRows` 行，每核拥有严格互斥的连续目标区间 $[s_c, e_c) \subset [0, T)$，各核对 `yarray` 的写操作完全无交集，无需锁或原子累加。
3. **核内批次定位**：核内根据分得的全局起始下标 $s_c$，以 $O(1)$ 整除运算 `batchIdx = s_c / M_out`、`rowOffset = s_c % M_out` 定位起始所属的 batch 编号与该 batch 内的行号；当某一核的区间跨越多个 batch 边界时，核内按 batch 顺序分段处理，每段仅访问该段所属 batch 的 `Aarray[batchIdx]`/`xarray[batchIdx]`/`yarray[batchIdx]` 地址。

该策略把"批量个数少但矩阵巨大"（如 `batchCount=1, m=n=4096`）与"批量个数多但矩阵瘦小"（如 `batchCount=256, m=4096,n=64`）两类极端场景统一到同一套按输出元素总数均衡的分核逻辑下，避免了"按 batch 简单均分核心"在 `batchCount < C` 时无法利用全部核心的问题。

#### 2. 数据分块与 UB 内存优化策略

Atlas A2/A3 单 AIV 核 Unified Buffer（UB）容量为 **192 KiB**，`BLOCK_SIZE = 32 Bytes`。采用 `BUFFER_NUM = 2`（Double Buffer）流水线掩盖 GM 访存延迟，并针对 `trans` 分支与矩阵规模分别设计分块策略：

1. **`trans≠N`（列内积，连续访存路径）**：对输出的每一行 $r$，$A_i$ 的第 $r$ 列在存储上连续，可整列搬入 UB 后与 `x_i` 做向量化点积。设列分块长度 `tileLen = 2048` 个 `float32`（8 KiB/缓冲区，Double Buffer 共 16 KiB/队列），`inQueueA`、`inQueueX` 各占 `2 × 8KiB = 16KiB`，累加临时 `TBuf` 占约 16KiB，总 UB 占用约 64KiB（< 192KiB，安全冗余充足）。多行可在同一 Tile 内并行累加不同的部分和寄存器，减少 `x_i` 的重复读取。
2. **`trans=N`（行内积，跨列访存路径）**：矩阵按列主序存储，单行元素物理上跨步为 `lda`。采用"多行同时成组、按列分块扫描"策略：将本核负责的若干连续输出行打包为一组（行组大小 `rowGroup = 8`，与 UB 行缓冲对齐），沿 `n` 维按列分块（`colTile = 512`）扫描，每次从 GM 搬入 `rowGroup × colTile` 的矩阵子块（仍需跨步 `DataCopyPad` 搬运，但批内相邻行共享同一列分块的 `x_i` 片段，将 `x_i` 的 GM 读取次数从"每行一次"降至"每列分块一次"），利用 Vector 单元的 `Mla`（乘累加）在寄存器/UB 中累积各行的部分和，列分块扫描完成后统一写回该行组对应的 `y_i` 元素。
3. **半精度/bf16 变体的收窄策略**：HSH/HSS/TST/TSS 变体在 UB 内以 FP32 累加（输入先从 FP16/BF16 位模式还原为 FP32 参与乘加），完成全部累加后按输出 `y` 的 dtype（HSH 收窄为 FP16，HSS 保持 FP32，TST 收窄为 BF16，TSS 保持 FP32）做一次性收窄写回，避免中间结果因低精度累加产生误差放大。
4. **尾部与非对齐保护**：矩阵维度非 32B 对齐、batch 边界切分等场景统一使用 `DataCopyPad` 按实际字节数精确读写，避免越界覆盖相邻内存。

#### 3. TilingData 结构体与 TilingKey 规划策略

```cpp
struct GemvBatchedTilingData {
    int64_t m;                  // 矩阵行数
    int64_t n;                  // 矩阵列数
    int64_t lda;                // A 的前导维度
    int64_t incx;                // x 步长
    int64_t incy;                // y 步长
    int64_t startX;              // x 逻辑首元素偏移: incx<0 ? (1-len)*incx : 0
    int64_t startY;              // y 逻辑首元素偏移: incy<0 ? (1-len)*incy : 0
    float   alphaVal;            // Host 模式下预解包 alpha（FLOAT32）
    float   betaVal;             // Host 模式下预解包 beta（FLOAT32）
    int64_t batchCount;          // batch 数
    int64_t outLenPerBatch;      // 单 batch 输出长度 M_out（N 时为 m，否则为 n）
    int64_t totalRows;           // 总任务行数 T = batchCount * outLenPerBatch
    uint32_t usedCoreNum;        // 实际启用 AIV 核数
    uint32_t bigCoreNum;         // 大核数量 (remRows)
    int64_t rowsPerBigCore;      // 大核处理行数
    int64_t rowsPerSmallCore;    // 小核处理行数
    uint32_t tileLen;            // 单 Tile 处理列数上限（默认 2048 / 512）
};
```

**TilingKey 编码规划表（位图组合，精准裁剪 Kernel 分支开销）**：

| Bit 位 | 维度名称 | 取值 0 | 取值 1 | 规划意图 |
| --- | --- | --- | --- | --- |
| Bit 0-1 | `transMode` | `ACLBLAS_OP_N` | `ACLBLAS_OP_T`/`ACLBLAS_OP_C`（二者合并，因实数 `C≡T`） | 静态区分行内积/列内积两种访存路径，编译期展开分支 |
| Bit 2 | `strideMode` | `incx==1 && incy==1`（纯连续） | 否则（通用跨步/负步长） | 高频连续路径直接走满带宽 `DataCopy`，零步长判断开销前移至 Host |
| Bit 3 | `ptrMode` | `ACLBLAS_POINTER_MODE_HOST` | `ACLBLAS_POINTER_MODE_DEVICE` | Device 模式由 Kernel 入口读取设备侧 `alpha`/`beta` 并支持设备端 `alpha==0` quick return |
| Bit 4 | `dtypeMode` | FP32（S） | FP16/BF16（HSH/HSS/TST/TSS，细分 dtype 由模板参数区分） | 区分是否需要半精度解包/收窄分支 |
| Bit 5 | `scaleMode` | 小规模路径（$T \le C \times \text{MIN\_ROWS\_PER\_CORE}$） | 大规模分块流式路径 | 小规模路径减少多核调度与同步开销，大规模路径稳守 UB 上限 |

### 3.2.2 Kernel 侧设计

#### 1. Kernel 实现描述（Init 与 Process 两级流水）

1. **Init 阶段**：
   - 根据 `GetBlockIdx()` 与 `bigCoreNum`/`rowsPerBigCore`/`rowsPerSmallCore` 计算本核负责的全局任务行区间 $[s_c, e_c)$；若区间为空直接返回。
   - 若为 Device 指针模式（`ptrMode==1`），Kernel 入口先从 `alpha`/`beta` 对应 GM 地址读取标量值；若 `alphaVal==0.0f`，**立即 return**（不读取 `A`/`x`/`y`，满足 `alpha=0` quick return 的设备侧语义，避免等待 Host 同步）。
   - 初始化 `TPipe`、各 `TQue`（`BUFFER_NUM=2`）及 `TBuf` 工作空间；根据 $s_c$ 用整除/取余计算起始 `batchIdx` 与批内行偏移 `rowOffset`。
2. **Process 阶段（按批次段遍历 $[s_c, e_c)$）**：
   - **批次段切分**：若本核区间跨越 batch 边界，按 batch 顺序切分为多个连续子段，每段仅属于一个 `batchIdx`。
   - **单批次段内按 `trans` 分支计算**：
     - `trans≠N` 分支：对子段内每一行（即 $A_{batchIdx}$ 的一列），以 `tileLen` 为粒度沿 `n`（此时等价于 `m`，由于 `trans≠N` 时输出长度为 n 但遍历累加轴为 m，这里统一称为"累加轴"）分块执行 CopyIn（整列连续搬运）→ Compute（`Mul`+`ReduceSum` 或向量化 `Dot` 完成行内积部分和累加）→ 累加跨 Tile 的部分和，列遍历完成后得到该行的内积结果。
     - `trans=N` 分支：按 `rowGroup` 打包子段内的连续若干行，沿 `n` 维按 `colTile` 分块，CopyIn 搬运该行组对应的矩阵子块（跨步 `DataCopyPad`）与对应列分块的 `x` 片段（行组内共享，只读一次）→ Compute 用向量化 `Muls`/`Mla` 对行组内各行同步累加部分和 → 列分块遍历完成后得到行组内各行的内积结果。
   - **输出写回**：对内积结果 `dot` 统一执行 `y_i[r] = alpha * dot + beta * y_old[r]`（`beta==0` 时跳过 `y_old` 读取），使用 `DataCopyPad` 按精确字节数写回 GM，避免跨 batch/跨行越界覆盖。

#### 2. Ascend C 实现流程图

```mermaid
flowchart TD
    K0["Kernel Init: 计算 BlockIdx 对应全局任务行区间 [s_c, e_c)"] --> K1{"Device模式且 alphaVal==0?"}
    K1 -->|"是"| KEnd["直接退出 Kernel (不读取 A/x/y)"]
    K1 -->|"否"| K2["初始化 TPipe, TQue(DoubleBuffer), TBuf; 定位起始 batchIdx 与 rowOffset"]
    K2 --> K3{"区间内还有未处理批次段?"}
    K3 -->|"否"| KEnd
    K3 -->|"是"| K4{"trans == N ?"}
    K4 -->|"否 (列内积)"| K5["按 tileLen 沿累加轴分块: CopyIn 整列 -> Compute 向量点积部分和"]
    K4 -->|"是 (行内积)"| K6["按 rowGroup 打包行, 按 colTile 分块: CopyIn 行组子块与共享x -> Compute 向量化Mla累加"]
    K5 --> K7["得到该行内积结果 dot"]
    K6 --> K7
    K7 --> K8["计算 y_i[r] = alpha*dot + beta*y_old[r] (beta=0时跳过读取y_old)"]
    K8 --> K9["DataCopyPad 精确字节写回 GM"]
    K9 --> K3
```

#### 3. 与标杆流程的差异及原因

| 维度 | 标杆实现（Netlib `sgemv`/单线程参考） | 本 Ascend C 实现（`arch22`） | 差异原因 |
| --- | --- | --- | --- |
| 并行粒度 | 外层单线程逐 batch 串行，batch 内逐行累加 | 将 `batchCount × M_out` 展开为一维任务空间，均分至多 AIV 核，核内再按 batch 段细分 | 消除"按 batch 整体分核"在 `batchCount` 小于核数时的核心闲置，充分利用多核与 HBM 带宽 |
| 行内积访存方式 | 标量逐元素读取矩阵列主序数据 | `trans=N` 时按行组+列分块、行组内共享 `x` 片段的向量化部分和累加；`trans≠N` 时整列连续搬运后向量化点积 | 发挥 Atlas A2/A3 Vector 单元宽指令吞吐，同时降低跨步访存带来的带宽浪费 |
| `alpha=0` Device 模式处理 | CUDA/Host 常见由库侧判断或全核空跑 | TilingKey 区分 PointerMode，Device 模式在 Kernel 入口直接读取标量判零退出 | 无需 Host 同步拷贝 Device `alpha`，保持异步流下发无停顿 |
| 半精度收窄时机 | 通常由测试/参考实现在 CPU 侧统一转换 | Kernel 内 UB 全程以 FP32 累加，仅在最终写回前按输出 dtype 一次性收窄 | 避免半精度中间累加造成的误差放大，同时与任务书 §3.2 的 golden 计算精度域保持一致 |

## 3.3 支持硬件

| 支持的芯片版本 | 涉及勾选 | 说明 |
| --- | --- | --- |
| Atlas 800I/T A2 | √ | 对应 `arch22`，正式性能验收设备为 Atlas 800T A2 (910B3) |
| Atlas 800T A3 | √ | 对应 `arch22` |

## 3.4 算子约束限制

1. **不支持广播**：`Aarray`/`xarray`/`yarray` 均为独立 batch 操作数，不支持任何维度的广播语义。
2. **内存重叠约束**：`yarray` 为原地覆写更新，调用方须保证各 batch 的 `y_i` 之间互不重叠，且 `y_i` 的可写区域与 `A_i`/`x_i` 的可读区域不重叠。
3. **非连续内存限制**：仅通过 `incx`/`incy` 描述的一维步长访问 `x_i`/`y_i`，`A_i` 仅通过 `lda` 描述列主序带填充访问，不支持超出步长语义的任意 Strided View，也不触发 `AutoContiguous`/`ViewCopy`。
4. **确定性约束**：浮点乘加按向量化分块与归约顺序执行，不保证跨规模或跨并行分块的逐位一致性，结果以 §5.1 混合容差为准。
5. **异步执行语义**：Kernel 异步提交至 `handle` 绑定的 `aclrtStream`，调用方读取 Device 侧 `yarray` 结果前须同步对应 `stream`。

---

# 四、特性交叉分析

| 交叉特性组合 | 潜在风险点 | 设计应对措施 |
| --- | --- | --- |
| 多 batch 并发 × 原地输出 `yarray` | 若调用方传入的多个 `y_i` 存在重叠区域，在无依赖的多核并行写入下会导致数据竞争 | 严格依赖接口契约"各 batch `y_i` 互不重叠"由调用方保证；本核内对分配到的任务区间严格互斥，不做跨核加锁或原子操作 |
| Host/Device 指针模式 × `alpha=0` × `x`/`y` 含 `NaN` | 若先读入 `x`/`y` 乘 `0` 再累加，IEEE 754 下 `0 * NaN = NaN` 会污染 `y` | 严格在第 7/8 步（Host）或 Kernel 入口（Device）判定 `alpha==0` 后立即 quick return，完全不访问 `A`/`x`/`y` 元素内容 |
| 大 batchCount（如 256）× 大矩阵（`m=n=4096`）| 总任务行数 $T=\text{batchCount}\times M_{out}$ 与地址偏移量极易超出 32 位 `int` 范围 | `GemvBatchedTilingData` 与 Kernel 侧偏移计算全面采用 `int64_t`；测试工程配合单用例 ≤512MB Host 内存预算约束校验 |
| `trans=N`（行内积）× 大步长 `lda` padding | 行内积路径本身访存已不连续，叠加较大的 `lda` padding 会进一步放大跨步访存的带宽浪费 | 行组+列分块策略将 `x` 的重复读取降至最低，并对 `colTile` 做 32B 对齐裁剪，减少 padding 区域的无效搬运 |
| 半精度变体（HSH/TST）× 批量累加 | FP16/BF16 直接累加存在较大舍入误差累积风险，尤其在 `n` 较大时 | 累加全程提升至 FP32 精度域，仅在最终写回前按输出 dtype 做一次性收窄，避免误差逐步放大 |

---

# 五、可维可测分析

## 5.1 精度标准/性能标准

### 5.1.1 精度标准与测试用例分布

依据生态算子开源精度标准及任务书 §3.2，5 个变体按各自输出 dtype 独立判定：

| 输出 dtype | rtol | atol | matched_ratio | max_abs_error_limit |
| --- | --- | --- | --- | --- |
| FLOAT32（S / HSS / TSS） | `2^-13`（约 `1.2e-4`） | `2^-13`（约 `1.2e-4`） | `≥ 0.99` | `≤ 1e-2` 或 `32*ULP` |
| FLOAT16（HSH） | `2^-10`（约 `1e-3`） | `2^-10`（约 `1e-3`） | `≥ 0.99` | `≤ 1e-1` 或 `32*ULP` |
| BFLOAT16（TST） | `2^-7`（约 `7.8e-3`） | `2^-7`（约 `7.8e-3`） | `≥ 0.99` | `≤ 1e-1` 或 `32*ULP` |

Golden 由 CPU 侧 Netlib `cblas_sgemv` 逐 batch 生成（`CblasColMajor`），对每个 batch 独立调用一次，FP32 计算后按输出 `y` 的 dtype 收窄。

每个变体的随包 `gen_csv.py` 均生成 **1,200 条**测试用例（精度 1,000 条 + 性能 200 条），5 个变体合计 **6,000 条**：

| 用例类别 | 前缀 | 单变体条数 | 说明 |
| --- | --- | --- | --- |
| L0 基础 | `TC_L0` | 6 | trans 3 种 × 小尺寸 `(1,1)/(8,4)` × `batchCount=2` |
| L1 尺寸 | `TC_L1` | 39 | 33 种尺寸方形扫描（含 0）+ 6 条 `4095/4096` 矩形/方形，trans 轮转 |
| L2 标量 | `TC_L2` | 10 | `alpha/beta` 特殊值与大值组合，trans 轮转 |
| L3 batch | `TC_L3` | 8 | `batchCount = 0/1/2/3/8/16/64/256`（0 为合法 no-op） |
| L4 步长 | `TC_L4` | 14 | `incx/incy = ±1/±2/±3` + 大步长 `7/8/16/31/64/127`，含负步长 |
| L5 lda+填充 | `TC_L5` | 28 | `lda` padding `+1/+8/+64` + `Inf/NaN/零/交替/极值`填充 |
| L6 边界 | `TC_L6` | 28 | quick return、`batchCount=0` 空数组、`alpha=0/beta=0` 退化、负维度/负 batch/非法 `lda`/零步长/空指针/非法枚举 |
| EX 扩展 | `TC_EX` | 867 | 尺寸池 × trans × batch × 步长 × 标量的确定性采样，补齐至 1000 条精度用例 |
| PF 性能 | `TC_PF` | 200 | 大尺寸 + 尺寸扫描 + batch 维度扫描 + 大步长/负步长组合 |

### 5.1.2 性能标准与采集方法

- **正式判据（Kernel-to-Kernel）**：在 Atlas 800T A2 (910B3) 上使用 `msprof op` 采集单算子 Kernel `Task Duration(us)`；warmup 5 次不计入样本，之后连续执行 10 次有效样本取算术平均。判据：
  $$\text{NPU\_kernel\_ms} \le \frac{\text{gpu\_ms}}{0.8} \quad(\text{即达到 GPU kernel 标杆性能的 } 0.8\times \text{以上})$$
- **端到端辅助判据（不作为正式判据）**：GTest 在预置 Device 缓冲上用 `aclrtEvent` 夹住连续 10 次下发取平均 `avg_us`，按 `[PERF] case=<case_name> ... avg_us=<数值>` 打印，`verify_performance.py` 解析并与 `gpu_baseline.csv` 做交叉验证，不得替代正式判据。

**跨变体性能基线参考（取自随包 `gpu_baseline.csv`，同一组 `trans/m/n/batchCount/alpha/beta/incx/incy` 参数下 5 个变体的真实标杆值）**：

| 用例编号 | `trans` | `m` | `n` | `batchCount` | 变体 | GPU kernel-only `gpu_ms` | NPU 验收上限 `gpu_ms/0.8` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base-001 | `ACLBLAS_OP_N` | 4096 | 64 | 1 | S | 0.0155648 | ≤ 0.0194560 |
| base-001 | `ACLBLAS_OP_N` | 4096 | 64 | 1 | HSH | 0.0095232 | ≤ 0.0119040 |
| base-001 | `ACLBLAS_OP_N` | 4096 | 64 | 1 | HSS | 0.0093184 | ≤ 0.0116480 |
| base-001 | `ACLBLAS_OP_N` | 4096 | 64 | 1 | TST | 0.0111616 | ≤ 0.0139520 |
| base-001 | `ACLBLAS_OP_N` | 4096 | 64 | 1 | TSS | 0.0098304 | ≤ 0.0122880 |
| base-003 | `ACLBLAS_OP_N` | 4096 | 4096 | 1 | S | 0.0549888 | ≤ 0.0687360 |
| base-003 | `ACLBLAS_OP_N` | 4096 | 4096 | 1 | HSH | 0.0329728 | ≤ 0.0412160 |
| base-003 | `ACLBLAS_OP_N` | 4096 | 4096 | 1 | HSS | 0.0333824 | ≤ 0.0417280 |
| base-003 | `ACLBLAS_OP_N` | 4096 | 4096 | 1 | TST | 0.0328704 | ≤ 0.0410880 |
| base-003 | `ACLBLAS_OP_N` | 4096 | 4096 | 1 | TSS | 0.0330752 | ≤ 0.0413440 |
| base-017 | `ACLBLAS_OP_N` | 1000 | 1023 | 2 | S | 0.0166912 | ≤ 0.0208640 |
| base-017 | `ACLBLAS_OP_N` | 1000 | 1023 | 2 | HSH | 0.0164864 | ≤ 0.0206080 |
| base-017 | `ACLBLAS_OP_N` | 1000 | 1023 | 2 | HSS | 0.0164864 | ≤ 0.0206080 |
| base-017 | `ACLBLAS_OP_N` | 1000 | 1023 | 2 | TST | 0.0194560 | ≤ 0.0243200 |
| base-017 | `ACLBLAS_OP_N` | 1000 | 1023 | 2 | TSS | 0.0197632 | ≤ 0.0247040 |
| base-020 | `ACLBLAS_OP_T` | 2049 | 1 | 16 | S | 0.0108544 | ≤ 0.0135680 |
| base-020 | `ACLBLAS_OP_T` | 2049 | 1 | 16 | HSH | 0.0108544 | ≤ 0.0135680 |
| base-020 | `ACLBLAS_OP_T` | 2049 | 1 | 16 | HSS | 0.0108544 | ≤ 0.0135680 |
| base-020 | `ACLBLAS_OP_T` | 2049 | 1 | 16 | TST | 0.0108544 | ≤ 0.0135680 |
| base-020 | `ACLBLAS_OP_T` | 2049 | 1 | 16 | TSS | 0.0106496 | ≤ 0.0133120 |

可以观察到：base-020（`trans=T`，瘦高矩阵 `m=2049,n=1`，`batchCount=16`）场景下 5 个变体的 GPU 基线耗时几乎相同（数据量受 `batchCount` 放大后主要受限于固定的 Launch/调度开销而非计算量），这与 base-003（大方阵单 batch，算术量主导）形成鲜明对比，印证了 §3.1.3 中"`batchCount` 大、单 batch 矩阵小"与"`batchCount` 小、单 batch 矩阵大"是两类性能特征迥异的场景，也是本设计采用"按输出元素总数统一均衡分核"而非"按 batch 简单分核"的直接动机。

### 5.1.3 任务书与随包测试脚本口径差异对照表

| 差异项 | 任务书口径 | 随包测试脚本口径 | 工程处理方案 |
| --- | --- | --- | --- |
| `batchCount=0`/`m=0`/`n=0` 的语义 | §2.4/§2.5 明确三者均为合法 quick return，返回 `SUCCESS` | `test_cases/sgemv_batched/README.md` 特别注明"与 950 CgemvBatched 的 INVALID 口径不同，按 A2A3 任务书" | 严格以本任务书 §2.4/§2.5 为准，`batchCount=0` 等视为合法 no-op，不按旧批次 950 CgemvBatched 的 INVALID 口径处理 |
| `lda` 下界与 `trans` 的关系 | §2.4 "lda ≥ max(1, m)（与 trans 无关）" | `README.md` 第 6 章同样强调"所有 trans 均要求 `lda >= max(1, m)`"，并引用 cuBLAS 13.5 PDF p97 与仓内 `gemv_batched_golden.h` 的判定逻辑 | 口径一致，设计中统一按"`A` 恒为 `lda×n`，转置只作用于 `op(A)`"实现，不随 `trans` 切换 `lda` 下界公式 |
| 精度判定字段命名 | §3.2 使用 `rtol`/`atol`/`matched_ratio`/`max_abs_error_limit` | CSV 列使用 `mere_threshold`/`mare_multiplier`（测试工程 MERE/MARE 配置列） | 测试工程内建立映射：`mere_threshold` 对应 `atol`（如 FP32 档 `0.00012207031 = 2^-13`），`mare_multiplier` 用于放大 `matched_ratio` 容差带宽，二者配合实现任务书规定的双指标判定 |
| 性能标杆来源标注 | §3.3 要求"GPU 基线须使用 cuBLAS 对应接口……采集" | `README.md` 注明 `gpu_baseline.csv` 的 `gpu_ms` 已按 NVIDIA A100 实测回填默认标量用例，**非默认标量用例待复测** | 设计文档中性能基线表仅引用默认标量（`alpha=1, beta=0`）且已回填的用例，非默认标量场景的性能基线以随包测试包后续复测结果为准，本设计不臆造未回填数据 |
| 变体精度阈值的档位划分 | §3.2 按输出 dtype（S/HSS/TSS 为 FLOAT32 档，HSH 为 FLOAT16 档，TST 为 BFLOAT16 档）统一标准 | 各变体 `README.md` 精度阈值表逐一列出且与任务书完全一致 | 无实质差异，设计中直接复用任务书表述，不再重复定义 |

## 5.2 兼容性分析与阶段状态声明

- **接口兼容性**：5 个变体直接沿用 `include/cann_ops_blas.h` 中已有的公共 API 原型与 `aclblasStatus_t` 状态码体系，对其他架构（如 `arch35`）及其他算子无破坏性影响；仅新增 `arch22` 实现与对应测试工程。
- **阶段状态声明**：**本文档为算子设计阶段产物，目前尚未在 Atlas A2/A3 硬件环境上开展代码实现、上板编译以及精度/性能实测，文中不包含任何 NPU 上板实测结果数据。** 文中引用的 GPU 侧 `gpu_ms` 基线数值均直接取自随任务包提供的 `gpu_baseline.csv`（NVIDIA A100 实测值），仅作为 NPU 性能验收目标的参照基准，不代表本算子在昇腾硬件上的实测表现。
