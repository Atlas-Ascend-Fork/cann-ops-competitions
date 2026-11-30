# 需求背景

## 需求来源

本设计文档对应 CANN 社区任务 2026 **《11月社区任务-gemvBatched类5算子开发（A2A3）》**，目标是在昇腾 Atlas A2 / Atlas A3 系列产品（`arch22` / DaVinci V220 架构）上，基于 `cann/ops-blas` 开源仓工程，使用 Ascend C 编程语言开发并深度优化实数批量矩阵-向量乘（Batched GEMV）算子族全部 5 个公开接口：

- `aclblasSgemvBatched`（S：FP32 输入 → FP32 输出）
- `aclblasHSHgemvBatched`（HSH：FP16 输入 → FP16 输出）
- `aclblasHSSgemvBatched`（HSS：FP16 输入 → FP32 输出）
- `aclblasTSTgemvBatched`（TST：BF16 输入 → BF16 输出）
- `aclblasTSSgemvBatched`（TSS：BF16 输入 → FP32 输出）

## 背景介绍

### 算子现状与对标基线

- **工程位置**：开源仓 `https://gitcode.com/cann/ops-blas`
  - 公开接口声明：`include/cann_ops_blas.h`（5 个接口声明已存在，无需新增私有平行接口）
  - 算子实现目录：`blas/gemv_batched/arch22/`（`gemv_batched_tiling_data.h`、`gemv_batched_host.cpp`、`gemv_batched_kernel.cpp`）
  - 测试工程目录：`test/gemv_batched/arch22/`
- **对标基线**：NVIDIA cuBLAS `cublasSgemvBatched` / `cublasHSHgemvBatched` / `cublasHSSgemvBatched` / `cublasTSTgemvBatched` / `cublasTSSgemvBatched` 及 Netlib BLAS `sgemv`。

### 算子功能分析

| 参数名 | 输入/输出 | 数据类型 | 支持 dtype | 约束 | 形状说明 |
| --- | --- | --- | --- | --- | --- |
| `handle` | 输入 | `aclblasHandle_t` | - | 非 `nullptr` | ops-blas 上下文句柄，绑定执行 stream |
| `trans` | 属性 | `aclblasOperation_t` | `int` 枚举 | `{ACLBLAS_OP_N, ACLBLAS_OP_T, ACLBLAS_OP_C}` | `OP_C ≡ OP_T`（实数不做共轭） |
| `m` | 属性 | `int` | - | `m >= 0` | 每个矩阵 $A_i$ 的物理行数；`m=0` 为合法 quick return |
| `n` | 属性 | `int` | - | `n >= 0` | 每个矩阵 $A_i$ 的物理列数；`n=0` 为合法 quick return |
| `alpha` | 输入 | `const float*` | FLOAT32 | 非 `nullptr` | Host 侧 FP32 标量；`alpha=0` 不读 $A/x$ |
| `Aarray` | 输入 | Device 指针数组 | FP32 / FP16 / BF16 | 非 quick return 时非空 | `batchCount` 个指针，每个 $A_i$ 列主序存储，恒为 `lda × n` |
| `lda` | 属性 | `int` | - | `lda >= max(1, m)` | 与 `trans` 无关 |
| `xarray` | 输入 | Device 指针数组 | FP32 / FP16 / BF16 | 非 quick return 时非空 | 每个 $x_i$ 逻辑长 `n`（N）或 `m`（T/C） |
| `incx` | 属性 | `int` | - | 非 `0` 且非 `INT_MIN` | 支持正负步长与任意大跨步 |
| `beta` | 输入 | `const float*` | FLOAT32 | 非 `nullptr` | Host 侧 FP32 标量；`beta=0` 不读 $y$ 旧值 |
| `yarray` | 原地输出 | Device 指针数组 | FP32 / FP16 / BF16 | 非 quick return 时非空 | 每个 $y_i$ 逻辑长 `m`（N）或 `n`（T/C），各 $y_i$ 互不重叠 |
| `incy` | 属性 | `int` | - | 非 `0` 且非 `INT_MIN` | 支持正负步长与任意大跨步 |
| `batchCount` | 属性 | `int` | - | `batchCount >= 0` | `batchCount=0` 为合法 no-op |

---

# 需求分析

## 需求描述

在 Atlas A2/A3（`arch22`）硬件及 CANN 9.1.0 环境下，使用 Ascend C 完成上述 5 个实数 `gemvBatched` 接口的句柄式直调算子实现与单元测试，确保功能语义与 cuBLAS/Netlib 完全对齐、全量 5000+ 精度用例达到开源混合精度标准，并在 1000 条多维度/多步长/多 batch 性能用例上全面对标 NVIDIA A100 cuBLAS。

## 需求拆解

1. **功能与边界语义完备**：严格按契约校验参数顺序，完整覆盖 S/HSH/HSS/TST/TSS、OP_N/OP_T/OP_C、任意非零正负 `incx`/`incy`、`lda` padding、`alpha=0`/`beta=0` 退化分支、`m=0`/`n=0`/`batchCount=0` quick return 及 `Inf`/`NaN` 传播。
2. **高精度数值稳定**：全部 5 变体内部统一采用 FP32 累加，写回时按目标 dtype 舍入收窄；同时处理 FP32 极值累加 `Inf - Inf = NaN` 恢复与大 `|alpha|` 高精度累加场景。
3. **A2/A3 硬件极致性能**：突破非对齐奇数维度（如 `127/255/511/1023/2047/4095`）、低 batch 大矩阵（`batch=1/2/3/8`）、非单位跨步写回（`2 <= |incy| <= 8` 及 `|incy| > 8`）与 32KB AI Core I-Cache 瓶颈，使 `msprof` kernel-only 性能达到并超过 NVIDIA A100 cuBLAS 的 0.8× 基线。

---

# 详细设计

## 算子分析

### 数学公式

对 $i = 0, 1, \dots, \text{batchCount} - 1$ 独立计算：

$$
y_i \leftarrow \alpha \cdot \operatorname{op}(A_i) \cdot x_i + \beta \cdot y_i
$$

- `trans == ACLBLAS_OP_N`：$\operatorname{op}(A_i) = A_i \in \mathbb{R}^{m \times n}$，点积维 `dotDim = n`，输出维 `outDim = m`。
- `trans == ACLBLAS_OP_T` 或 `ACLBLAS_OP_C`：$\operatorname{op}(A_i) = A_i^T \in \mathbb{R}^{n \times m}$，点积维 `dotDim = m`，输出维 `outDim = n`。
- 负步长反向索引：当 `inc < 0` 且逻辑长度为 $L$ 时，逻辑下标 $k \in [0, L)$ 映射至物理偏移 $(L - 1 - k) \cdot |\text{inc}|$。

### 支持数据类型

| 变体 | 接口名 | A / x dtype | y dtype | 累加域 | 写回舍入模式 |
| --- | --- | --- | --- | --- | --- |
| `S` | `aclblasSgemvBatched` | FP32 (`float`) | FP32 (`float`) | FP32（大 `alpha` Dekker/TwoSum） | 直写 |
| `HSH` | `aclblasHSHgemvBatched` | FP16 (`uint16_t`) | FP16 (`uint16_t`) | FP32 | `RoundMode::CAST_NONE` |
| `HSS` | `aclblasHSSgemvBatched` | FP16 (`uint16_t`) | FP32 (`float`) | FP32（大 `alpha` TwoSum） | 直写 |
| `TST` | `aclblasTSTgemvBatched` | BF16 (`uint16_t`) | BF16 (`uint16_t`) | FP32 | `RoundMode::CAST_RINT` |
| `TSS` | `aclblasTSSgemvBatched` | BF16 (`uint16_t`) | FP32 (`float`) | FP32（大 `alpha` TwoSum） | 直写 |

### 支持形状

支持任意运行时非负维度 `(m, n, lda, batchCount)`（验证覆盖 `0` 至 `4096` 含素数/非对齐维）、任意非零 `incx`/`incy`（含负步长与大步长 `±1/±2/±3/7/8/16/31/64/127/-127`）及不连续的 batch 指针数组。

## 算子实现

### 实现方案

#### 1. Host 侧设计（`gemv_batched_host.cpp` / `gemv_batched_tiling_data.h`）

##### （1）严格参数校验顺序
`ValidateParams()` 严格按照以下顺序逐项检查，确保非法结构参数优先于 quick return 被拦截：
`handle` → `trans`（返回 `ACLBLAS_STATUS_INVALID_ENUM`）→ `m/n` → `lda < max(1, m)` → `incx/incy`（拒绝 `0` 与 `INT_MIN`）→ `batchCount < 0` → `alpha/beta == nullptr` → quick return（`batchCount == 0 || m == 0 || n == 0` 返回 `SUCCESS`）→ `Aarray/xarray/yarray == nullptr`。

##### （2）分核策略与 32B 无写竞争输出分块（`BuildTiling`）
- 通过 `GetAivCoreCount()` 动态获取 AIV 核数 `coreNum`（严禁硬编码；Atlas A3 `Ascend910_9382` 为 48 核）。
- **32B 无写竞争分块对齐**：设定 `alignOut = outIs16Bit ? 16U : 8U`（恒等于 32 字节对应元素数），所有输出分块大小 `outBlockSize` 均向上对齐至 `alignOut` 整数倍。因此对任意非零正负 `incy`，不同分块在 $y_i$ 中的起始字节偏移差恒为 32B 整数倍，不同 AIV 核写入互不相交的 32B Cacheline，**天然杜绝跨核写竞争**。
- **均衡切分与 1D 连续性保护**：
  - `batchCount < coreNum` 时，按 `CeilDiv(coreNum, batchCount)` 沿 `outDim` 切分以打满多核；
  - `batchCount >= coreNum` 且不能整除、矩阵规模 `m * n >= 16384` 时，适当拆分缓解尾波不均；但对高 batch 稠密非对齐 OP_N 矩阵（`lda == m && m <= 4096 && m % alignIn != 0 && batchCount >= 4 * coreNum`）启用 `keepDense1D` 保护，保持 `tilesPerBatch == 1` 以维持 1D 突发读取。

##### （3）Split-K OP_N Workspace 调度策略
对低 batch 中大列数 OP_N 场景（`!isTrans && alpha != 0 && !useHighPrec && batchCount < coreNum && n >= 64`），计算 `splitK = min(coreNum / batchCount, 48, n / minColsPerSlice)`；复用 `handle->workspace`（受 `ACLBLAS_DEFAULT_WORKSPACE_SIZE` 约束，优先使用用户 workspace 或 `EnsureDefaultWorkspace`，不额外 `aclrtMalloc`），每个 `(batch, kSlice)` 部分和步长 `wsStride = AlignUp(m, 8)` 个 `float`，分配 `usedCores = batchCount * splitK` 个核并行执行双阶段 Split-K。

##### （4）TilingData 与 Kernel 分派规划
`GemvBatchedArch22TilingData` 为 76 字节纯标量 POD 结构体（无数组），按值直传 Device。Host 侧依据 `(isTrans, dtype, alpha, lda==m, m, unitStride, splitK)` 静态分派至 36 个轻量 `__global__` AIV kernel 入口之一：

| Kernel 入口组 | 数量 | 入口命名 | 触发条件 |
| --- | :---: | --- | --- |
| 常规 OP_N | 5 | `gemv_batched_normal_{s,hsh,hss,tst,tss}_kernel` | OP_N 通用 / `lda > m` / 小 `m` / 对齐 `m` |
| 稠密非对齐 OP_N | 5 | `gemv_batched_ndense_{s,hsh,hss,tst,tss}_kernel` | OP_N、`lda == m`、`32 < m <= 4096`、`m % alignIn != 0`、`tilesPerBatch == 1` |
| 常规 OP_T/C | 5 | `gemv_batched_trans_{s,hsh,hss,tst,tss}_kernel` | OP_T/C 通用 / `lda > m` / `m <= 8` / `m > 4096` |
| 稠密小 `m` OP_T/C | 5 | `gemv_batched_tdense_sm_{s,hsh,hss,tst,tss}_kernel` | OP_T/C、`lda == m`、`8 < m <= 255` |
| 稠密大 `m` OP_T/C | 5 | `gemv_batched_tdense_lg_{s,hsh,hss,tst,tss}_kernel` | OP_T/C、`lda == m`、`256 <= m <= 2049`（或对齐至 `4096`） |
| 单位步长 Split-K OP_N | 5 | `gemv_batched_splitk_u_{s,hsh,hss,tst,tss}_kernel` | Split-K OP_N 且 `|incx| == 1 && |incy| == 1` |
| 跨步 Split-K OP_N | 5 | `gemv_batched_splitk_{s,hsh,hss,tst,tss}_kernel` | Split-K OP_N 且存在非单位步长 |
| 高精度冷路径 | 1 | `gemv_batched_highprec_kernel` | FP32 输出（S/HSS/TSS）且 `|alpha| >= 64`、`dotDim >= 2` |

#### 2. Kernel 侧设计（`gemv_batched_kernel.cpp`）

每个 Kernel 类均按 `Init()`（分配 `TBuf`、绑定 GM 指针数组）与 `Process()`（双缓冲 MTE2 搬入 → VPU 计算 → 归约/缩放/写回）组织，核心优化如下：

1. **32KB I-Cache 驻留设计**：避免使用 `__attribute__((noinline))`（实测会在 `bisheng` V220 上引入 GM 栈帧与寄存器溢出）及过量 `always_inline`，通过 36 个职责单一的轻量入口 + 单尾声写回路径保证全部热路径代码驻留 32 KiB AI Core I-Cache。
2. **任意地址 32B 对齐 1D 突发搬运（`LoadMatrix1DFast`）**：将 `aBaseAddr + elemOff * sizeof(T_IN)` 向下对齐到 32B 边界，严格校验 `alignedAddr >= aBaseAddr && alignedAddr + copyBytes <= aEndAddr` 后发射 1D `DataCopy`，把 HBM 持续有效读带宽提升至 **~1.73 TB/s**，并杜绝跨 batch 越界读。
3. **双缓冲 MTE2/Vector 硬件流水线**：矩阵缓冲采用 `aBuf0_` / `aBuf1_` 双槽（各 `8256` 元素）与 4 个独立 V220 硬件事件（`EVENT_ID0..EVENT_ID3`）完全重叠搬运与计算；OP_N 2D 内循环采用 8 路 / 4 路独立 `Axpy` 累加器隐藏 VPU 延迟。
4. **ZERO-Gather 非对齐稠密矩阵引擎**：
   - **OP_N（`m <= 2049`）**：按列起始偏移模 8 相位分入 8 个相位桶 `accShift[0..7]` 直接执行对齐 `Axpy`，全部列累加完毕后仅做一次 8 桶移位合并，将 $O(n)$ 次 `Gather` 降为 $O(1)$ 次。
   - **OP_T（`m <= 2049`）**：每 batch 预构建 7 份右移副本 `xShift[1..7]`，对 `m <= 255` 直接以 `Mul`/`MulAddDst` + `BinaryRepeatParams` 批量计算；对 `m = 448..520` 采用 `accMatBuf_`（8 行 × `FOLD8_STRIDE = 528`）8 列折叠后再 `WholeReduceSum`（`repStride = 66`），将 `m = 511/513` 类矩阵提速 **1.35× ~ 1.50×**。
5. **Split-K 双阶段核内规约**：Phase 1 各核读满连续列写入 `workspace[b][kSlice]` → `SyncAll()` 全局同步 → Phase 2 按 32B 对齐 `redBlockSize` 分块读取累加、融合 `alpha`/`beta*y` 写回（如 `sgemv_batched TC_PF_014` `2047×2049` 由 `79.4 us` 降至 `18.382 us`，加速 **4.32×**）。
6. **全向量化跨步写回与 $O(\log N)$ 索引表初始化**：
   - `2 <= |incy| <= 8`：基于 `RMW_VEC_SPAN = 1024` 使用 `Duplicate` + `Gather` + `uint16_t` 位运算 `Not`/`And`/`Or` 实现 100% 向量化 1D Read-Modify-Write（与 GM 预取异步重叠）；
   - `|incy| > 8`：使用硬件 `Brcb` 广播配合 2D 跨步 `DataCopyPad` 批量散写，负步长结合 `Gather` 反转表一次反转；
   - 长索引表采用 `InitArithSeqI32`（8 元素种子 + `Adds` 逐轮翻倍）将初始化耗时压缩至 `~0.15 us`。
7. **数值稳定性保护**：FP32 输出使用尾位掩码检测 `RecoverFp32OverflowNaN`（无异常时零标量开销）处理 `Inf - Inf = NaN` 抵消；大标量 `|alpha| >= 64` 走独立冷路径 `VectorTwoProductScalar`（Dekker）+ `VectorTwoSumAdd` 保障高精度。

#### 3. 片上 UB 内存预算（上限 192 KiB = 196,608 B）

| Kernel 类 | 最坏路径静态 UB（FP32） | 占用比例（/ 192 KiB） |
| --- | ---: | ---: |
| `GemvBatchedNormalKernel` | 121,344 B（118.50 KiB） | 61.7% |
| `GemvBatchedNormalDense1DKernel` | **189,184 B（184.75 KiB）** | **96.2%** |
| `GemvBatchedSplitKNormalKernel` | 176,896 B（172.75 KiB） | 90.0% |
| `GemvBatchedTransKernel`（常规 / 高精度） | 150,336 B（146.81 KiB） / 179,520 B（175.31 KiB） | 76.5% / 91.3% |
| `GemvBatchedTransDense1DKernel` | 185,888 B（181.53 KiB） | 94.5% |

## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | :---: |
| Atlas A2 系列产品（Atlas 800T/I A2 等，`arch22`） | √ |
| Atlas A3 系列产品（`Ascend910_9382` 等，`arch22`） | √ |

## 算子约束限制

1. 不支持广播，各 batch 独立计算；调用方须保证各 batch 输出向量 $y_i$ 之间以及 $y_i$ 与 $A_i/x_i$ 之间无内存重叠。
2. 矩阵 $A_i$ 恒按列主序存储为 `lda × n`，且要求 `lda >= max(1, m)`（与 `trans` 无关）。
3. `incx`、`incy` 须为非零 `int` 且不为 `INT_MIN`；`m >= 0`、`n >= 0`、`batchCount >= 0`。
4. 算子在 `handle` 绑定的 `aclrtStream` 上异步执行，Host 侧读取结果前须调用 `aclrtSynchronizeStream`。

---

# 可维可测分析

## 精度标准 / 性能标准与实测结果

所有自验证在 `Ascend910_9382`（Atlas A3，`arch22`，48 AIV cores）/ `CANN 9.1.0` / Device 1 独占环境下完成（追溯 Job ID：`20261125_183819_4c3a173f36`）：

| 验收标准 | 要求与实测结论 | 标准来源 |
| --- | --- | --- |
| **精度标准** | 按输出 dtype 联合判定（FP32：`2^-13` / `1e-2`；FP16：`2^-10` / `1e-1`；BF16：`2^-7` / `1e-1`，`matched_ratio >= 0.99`），FP64 累加 golden。**实测 `5014/5014` 全部 PASS（100%，0 失败）**：`gemv_batched_test` 9/9 PASS，5 变体各 1001/1001 PASS。 | 生态算子开源精度标准 & 任务书 §3.2 |
| **性能标准** | 正式判据：`msprof` kernel-only `Task Duration(us)`（warmup 5 + 有效采样 10 次均值），对比 NVIDIA A100 cuBLAS `gpu_ms` 目标 `>= 0.8x`。**实测 1000 用例汇总：`816/1000 >= 0.8x`（81.6%），`691/1000 >= 1.0x`（69.1%），5 变体平均倍率 `1.333x ~ 1.423x`（总平均 `1.359x`，中位 `1.291x`）**；辅助 GTest `aclrtEvent` 总平均倍率 `1.109x`。 | 任务书 §3.3 & `gpu_baseline.csv` |
| **内存标准** | 任务书 §3.4 标明“不涉及”；补充静态 UB 审计（峰值 `184.75 KiB < 192 KiB`）与 Split-K workspace 复用审计，全量 0 运行期内存错误。 | 任务书 §3.4 |

### 性能优化演进明细（1000 条 `TC_PF_*` 用例，`msprof` kernel-only 对比 A100）

| 版本 | 核心优化项 | `>= 0.8x` 达标数 | `>= 1.0x` 超 A100 数 | 平均倍率 |
| --- | --- | ---: | ---: | ---: |
| V1 基线 | 初始功能版（2D DataCopy + 标量跨步写） | 507/1000 (50.7%) | 437/1000 (43.7%) | — |
| V4 | ZERO-Gather 8 桶 OP_N + 7 移位 OP_T + Split-K | 647/1000 (64.7%) | — | — |
| V7 | 消除 `noinline` 栈帧 + 单尾声 + 拆分 `tdense` 入口 | 780/1000 (78.0%) | — | — |
| V8 | 任意地址 32B `LoadMatrix1DFast` + `m=448..520` 8 列折叠 + `Brcb` 散写 | 802/1000 (80.2%) | — | — |
| **V10（最终版）** | 移除过量 `always_inline` 保 I-Cache + 长表 `InitArithSeqI32` + Split-K `ALIGN_SEG_LEN=512` | **816/1000 (81.6%)** | **691/1000 (69.1%)** | **1.359x** |

各变体 V10 最终性能分布：

| 算子变体 | `>= 0.8x` | `>= 1.0x` | `msprof` 平均倍率 | 中位倍率 | 最大倍率 | 最小倍率 | GTest Event 平均倍率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sgemv_batched` | 172/200 (86.0%) | 147/200 (73.5%) | **1.423x** | 1.350x | 3.479x | 0.420x | 1.161x |
| `hsh_gemv_batched` | 159/200 (79.5%) | 137/200 (68.5%) | **1.359x** | 1.283x | 3.232x | 0.299x | 1.108x |
| `hss_gemv_batched` | 164/200 (82.0%) | 136/200 (68.0%) | **1.336x** | 1.267x | 3.321x | 0.313x | 1.134x |
| `tst_gemv_batched` | 158/200 (79.0%) | 132/200 (66.0%) | **1.333x** | 1.238x | 3.193x | 0.303x | 1.050x |
| `tss_gemv_batched` | 163/200 (81.5%) | 139/200 (69.5%) | **1.342x** | 1.270x | 3.267x | 0.311x | 1.093x |
| **总计** | **816/1000 (81.6%)** | **691/1000 (69.1%)** | **1.359x** | **1.291x** | **3.479x** | **0.299x** | **1.109x** |

## 兼容性分析

- **接口兼容性**：完全复用 `include/cann_ops_blas.h` 既有 5 个 C 接口签名，与 `arch35`（Ascend 950）及 cuBLAS 参数顺序、状态码完全一致，无破坏性变更。
- **架构与构建兼容性**：源码隔离在 `blas/gemv_batched/arch22/`，测试隔离在 `test/gemv_batched/arch22/`，不影响 `arch35` 及复数 `cgemv_batched` 实现。
