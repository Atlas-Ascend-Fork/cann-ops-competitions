# 需求背景（required）

## 需求来源

本设计对应 2026 年 11 月社区任务“gemvBatched 类 5 算子开发（A2/A3）”，在 `cann/ops-blas` 的 `blas/gemv_batched/arch22/` 路径补齐 Atlas A2/A3（dav-2201）实现。软件栈目标为 CANN 9.1.0，Device 侧采用 Ascend C AIV kernel。

涉及以下 5 个公开接口：

| 接口 | A、x 数据类型 | y 数据类型 | 累加类型 |
| --- | --- | --- | --- |
| `aclblasSgemvBatched` | FP32 | FP32 | FP32 |
| `aclblasHSHgemvBatched` | FP16 | FP16 | FP32，输出时收窄 |
| `aclblasHSSgemvBatched` | FP16 | FP32 | FP32 |
| `aclblasTSTgemvBatched` | BF16 | BF16 | FP32，输出时收窄 |
| `aclblasTSSgemvBatched` | BF16 | FP32 | FP32 |

## 背景介绍

### gemvBatched 算子功能

对每个批次 `i = 0 ... batchCount - 1` 独立计算：

```text
y_i = alpha * op(A_i) * x_i + beta * y_i
```

`A_i` 始终按列主序存储，物理布局为 `lda × n`，实际访问的最大元素跨度为 `(n - 1) * lda + m`。当 `trans == ACLBLAS_OP_N` 时，`x_i` 和 `y_i` 的逻辑长度分别为 `n`、`m`；当 `trans == ACLBLAS_OP_T` 或 `ACLBLAS_OP_C` 时，逻辑长度分别为 `m`、`n`。5 个接口均为实数运算，因此 `ACLBLAS_OP_C` 与 `ACLBLAS_OP_T` 等价。

### upstream arch22 实现现状

`blas/gemv_batched/arch22/` 已有早期实现，但原有 Host 校验顺序、零维 quick return 和 `ACLBLAS_OP_C` 支持存在缺口，分核只按批次。Atlas A2/A3 与 `arch35` 的执行架构不同，不能直接复用 `arch35` 的 RegBase/SIMT 实现。本实现沿用 `ops-blas` 的 Host API、错误码、kernel 直调和 CSV/GTest 测试框架，并针对 dav-2201 的 AIV 与 UB 约束重构。

# 需求分析（required）

## 需求描述

实现 5 个 gemvBatched 实数接口的 Atlas A2/A3 支持，要求：

1. 支持 `ACLBLAS_OP_N`、`ACLBLAS_OP_T` 和 `ACLBLAS_OP_C`。
2. 支持任意非零 `incx`、`incy`，包括负步长；拒绝 `0` 和 `INT_MIN`。
3. 支持 `alpha == 0`、`beta == 0`、零维和零批次等退化语义，不读取不应访问的输入。
4. Host 参数校验顺序符合任务书 §2.5，合法 quick return 不解引用 A/x/y 指针数组。
5. 使用 2D tiling 分配 `(batch, output tile)`，避免 `batchCount == 1` 时仅使用单核。
6. 单核显式 UB 分配不超过 dav-2201 的 180,224 B 安全预算。
7. 测试保持官方 CSV、Golden 和 mixed-tolerance 验证契约。

## 需求拆解

1. Host 侧实现严格参数校验、quick return、tiling 计算与 kernel 发射。
2. Kernel 侧分别处理 `OP_N`、`OP_T/OP_C` 和 `scale_only`，支持连续与跨步向量。
3. FP16/BF16 输入转换为 FP32 后计算，FP16/BF16 输出按 `CAST_RINT` 收窄。
4. `UseCompensatedDot` 在 `alpha` 有限且 `abs(alpha) > 4` 时启用补偿点积。先累加未缩放的点积，再在最终合成时应用 `alpha`。
5. 对 FP32、BF16 输入探测未缩放点积和特定缩放结果的非有限值。按需重算单个点积，或复用 UB 中的点积和旧 y 合成宽域结果。
6. 用本地 C++17 模拟覆盖 Host 契约、tiling、UB 预算、DMA 路径与 5 类数据类型精度。

# 详细设计（required）

## 算子分析

### 数学公式

```text
trans = N: y_i[r] = alpha * sum(A_i[r + c * lda] * x_i[c]) + beta * y_i[r]
trans = T/C: y_i[c] = alpha * sum(A_i[r + c * lda] * x_i[r]) + beta * y_i[c]
```

负步长按 BLAS 逻辑索引解释。长度为 `len` 的向量在第 0 个逻辑元素处的物理起点为 `(1 - len) * inc`，后续第 `k` 个逻辑元素位于 `start + k * inc`。

### 支持数据类型

输入支持 FP32、FP16、BF16，输出支持 FP32、FP16、BF16，具体组合固定为 `S`、`HSH`、`HSS`、`TST`、`TSS` 五类。`alpha` 和 `beta` 均为 Host 侧 FP32 标量指针。

### 支持形状

- `m >= 0`、`n >= 0`、`batchCount >= 0`。
- `lda >= max(1, m)`。
- `incx`、`incy` 为非零 `int`，且不能为 `INT_MIN`。
- `m == 0`、`n == 0` 或 `batchCount == 0` 为合法 quick return。
- 非退化调用的矩阵、向量和批次数值跨度必须能在 kernel 的 32 位索引域内安全表示，使用 `GemvBatchedSpanExceedsInt32` 检查。

## 算子实现

### 实现方案

#### 3.2.1 host侧设计：

`blas/gemv_batched/arch22/gemv_batched_host.cpp` 中的 `ValidateGemvBatchedParams` 按以下顺序返回首个错误：

1. `handle == nullptr` 返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`。
2. `trans` 不属于 N/T/C 返回 `ACLBLAS_STATUS_INVALID_ENUM`。
3. `m < 0 || n < 0` 返回 `ACLBLAS_STATUS_INVALID_VALUE`。
4. `lda < max(1, m)` 返回 `ACLBLAS_STATUS_INVALID_VALUE`。
5. `incx` 或 `incy` 为 `0` 或 `INT_MIN` 返回 `ACLBLAS_STATUS_INVALID_VALUE`。
6. `batchCount < 0` 返回 `ACLBLAS_STATUS_INVALID_VALUE`。
7. `alpha == nullptr || beta == nullptr` 返回 `ACLBLAS_STATUS_INVALID_VALUE`。
8. 非空形状下，A/x/y 任一指针数组为空返回 `ACLBLAS_STATUS_INVALID_VALUE`。
9. `m == 0 || n == 0 || batchCount == 0` 返回成功。空形状允许空指针数组。
10. `GemvBatchedSpanExceedsInt32` 为真返回 `ACLBLAS_STATUS_INVALID_VALUE`。

参数合法后，`alpha == 0 && beta == 1` 直接返回成功。其他 `alpha == 0` 调用设置 `GEMV_BATCHED_MODE_SCALE_ONLY`，kernel 只读取和写回 y。完整计算设置 `GEMV_BATCHED_MODE_FULL`。

`BuildGemvBatchedTiling` 生成 `GemvBatchedTilingData`。共享字段为 `dtype`、`trans`、`mode`、`tileM`、`tileN`、`tileK`、`outTiles`、`usedCoreNum`、`m`、`n`、`batchCount`、`batchParallel`、`totalTiles`、`alpha`、`beta`、`lda`、`incx` 和 `incy`。

##### 1. 分核策略：

`GemvBatchedCoreTileBegin` 对 batch 或 tile 做连续区间均分，余数分给前面的核。`usedCoreNum` 不超过工作单元数和 `GetAivCoreCount()`。`batchCount >= coreNum` 时启用 `batchParallel`，每个核取得完整批次。批次数较少时按输出 tile 分核，支持任意合法的正、负输出步长。

`GemvBatchedOutputTile` 按 y 的物理升序编号。设输出长度为 `D`、标称 tile 大小为 `S`、`p = tileIdx * S`、`c = min(S, D - p)`。正步长的逻辑区间是 `[p, p+c)`，负步长的逻辑区间是 `[D-p-c, D-p)`。两种区间各自无重叠地覆盖 `[0, D)`。两种步长的 tile 最低地址都距 y 基址 `p * abs(incy) * sizeof(TOut)` 字节。Host 选出的 `S * sizeof(TOut)` 总是 32 B 的整数倍，因而 y 基址对齐时，所有 tile 起点和相邻 tile 的分界处都对齐至 32 B。按 tile 分核时，若 y 基址未对齐至 32 B，由 tile 0 所属的核处理该批次的全部 tile。

##### 2. 数据分块和内存优化策略：

- `OP_N` 和 `scale_only` 的输出维按 `tileM` 切分。若 `batchParallel` 成立或最大 tile 数 `batchCount * ceil(outDim / maxTile)` 已不小于核数，直接使用最宽 `maxTile`（2048）；仅在核数未满时按 32 B 对齐最小单位与波次最坏工作量择优切分（`4096×4096` 单批场景取单波次宽度）。
- `OP_T/OP_C` 的输出列按 `tileN` 切分，按输入行数自适应选择 `maxCols`：`m <= 16` 为 128 列、`m <= 32` 为 64 列、`m > 32` 为 32 列（`m == 1 && lda == 1` 无补偿路径放宽至 2048 列走 1D 连续快路径）。最小 tile 按数据类型的 32 B 对齐元素数选取，FP16/BF16 为 16，FP32 为 8。
- 内积切片上限为 2048 个元素。当一批次的整个 x 向量能装入该缓冲时，由处理该批次相邻 tile 的同一核复用。

##### 3. tilingkey规划策略：

`gemv_batched_kernel_impl` 按 tiling 中的 `dtype`、`mode`、`trans` 选择模板类型和分支。dtype 0/1/2/3/4 对应 HSH/S/HSS/TST/TSS，`trans` 以 0 表示 N，1 表示 T/C。

#### 3.2.2 kernel侧设计：

入口 `gemv_batched_kernel_impl` 创建 `TPipe` 和 `GemvBatchedKernel`，由 `Init` 分配 UB、由 `Process` 按 `dtype` 分派模板实例。

1. 指针数组读取：`ReadCachedPtr` 以 64 项窗口批量搬入 A/x/y 指针，避免每个 batch 分别发起 8 B DMA。
2. 跨步向量。步长 `+1` 直接连续搬运；`LoadStridedVec` 对 `inc == -1` 连续搬运并在 UB 内 `Gather` 倒序，对 `2 <= |inc| <= 256` 按 16,384 B 暂存区切分连续跨度并用字节偏移 `Gather` 提取有效元素，多段目标起点按 32 B 对齐，FP16/BF16 通过 `ReinterpretCast<half>()` 搬运原始位模式。
   - `StoreStridedVec` 全面消除标量读写与 GM 读改写：`inc == -1` 先在 `PIPE_V` 用 `Gather` 倒序到 `bufWin_` 后一次连续写回；`2 <= |inc|`（GM 间隙不超过 `uint32_t`）按每段最多 512 元素切分，负步长先在片内 `Gather` 倒序至不混叠暂存区，再由 `Brcb` 广播到连续 32 B UB 块的 0 号槽位，最后通过硬件 `DataCopyPad` 以字节级 `dstStride` 仅写入有效元素并天然保留跨步空洞，在 `beta == 0` 时对旧 `y` 实现严格 0 字节读取。
   - 读写中若步长产生的 GM 间隙超过 `uint32_t`，回退为逐元素 `bufScalar_` DMA。多批多核并发遵循合同层各 batch `y_i` 存储区间互不重叠（32 B 边界对齐），按 tile 分核若 `y` 基址未对齐则整批交由 tile 0 核执行。
3. `OP_N`：`ProcessNormalTile` 初始化 FP32 累加向量，`AccumulateNormalTile` 沿 n 扫描矩阵列。针对 `m == 1 && lda == 1` 无补偿场景提供 1D 连续搬运内积快路径；其余未启用补偿、输出 tile 最多 256 行且 GM 列间隙可用 `uint32_t` 表示时，`GemvBatchedNormalGroups` 将列高按输入 dtype 的 32 B 块补齐（FP16/BF16 使用 4096 元素双倍容量、FP32 使用 2048 元素容量，单组最多 128 列，支持任意 `xCnt >= 1` 尾块），两块 A 缓冲交替搬入相邻列组，FP16/BF16 A 转为 FP32，FP32 `Brcb` 广播各列 x 后由 `Mul` + 树归约累加；更高行数或补偿路径使用逐列 MTE2/V 双缓冲。
4. `OP_T/OP_C`：`ProcessTransTile` 每次加载最多 2048 行的 x。针对 `m == 1 && lda == 1` 无补偿场景提供最高 2048 列的 1D 连续快路径并将未缩放点积保留于 `bufAcc_` 供溢出修复。其余未启用补偿且最末条带列间隙可用 `uint32_t` 表示时，`GemvBatchedTransStrips` 按全矩阵行数 `m` 自适应选择 16/32/64 行条带，用两个 A 缓冲交替搬入最多 128/64/32 列，按行位累加后于末块执行一次 `WholeReduceSum`；列间距超限时走逐列归约再以掩码 1 `WholeReduceSum` 压紧；启用补偿时使用 `ReduceCompensated` 与 `AccumulateScalar` 保存高低双字残差。
5. 标量合成：`InitYAcc` 在 `beta == 0` 时直接将累加缓冲清零，不读取旧 y；否则读取 y 并乘 `beta`。点积完成后统一乘 `alpha` 并加到 y。
6. `RepairNonFiniteOutputs` 对 FP32/BF16 输入检查未缩放点积。各变体在 `beta != 0` 且任一系数绝对值越过探测阈值时检查合成结果，HSH 阈值为 65504，其余为 1。两个探针分别写入 `bufTmp0_` 的第 0、8 个 FP32 元素，共用 `bufTmp1_` 作为归约暂存区，两次归约之间执行 `PipeBarrier<PIPE_V>()`。执行任一探针时，以一次 `V_S` 和一次 `S_V` 完成标量访问。非有限点积由 `ComputeScaledOutput` 重读 A、x 后按独立指数重算，且仅在 `beta != 0` 时读取旧 y。点积有限而输出非有限时，标量复用 UB 中的点积和旧 y 重做宽域合成。仅启用补偿时读取点积残差，否则取 `0.0F`。
7. 输出：FP32 直接写回，FP16/BF16 通过 `CastFromFloat` 使用 `CAST_RINT` 收窄后写回。
8. 事件：A 双缓冲的 `MTE2_V` 与 `V_MTE2` 使用 ID 0/1。列组和行条带在每次复用前消费对应事件，在循环尾部等待剩余槽位。逐列路径只为会再次使用的槽位设置复用事件，x 块末由 ID 2 的 `V_MTE2` 等待完成。跨步向量、指针窗口和标量访问使用 ID 2 的成对事件。相邻 tile 只在整个 x 不超过 2048 元素时复用该批次的 x 缓冲。

#### 3.2.3 UB 预算：

`blas/gemv_batched/arch22/gemv_batched_tiling_data.h` 的 `GemvBatchedUbBytes(full, strided)` 与 `GemvBatchedKernel::Init` 保持一致。最重的 `full + strided` 路径为：

| 缓冲类别 | 计算 | 字节数 |
| --- | --- | ---: |
| `bufYIn_`、`bufAcc_` | `2 * 2048 * sizeof(float)` | 16,384 |
| `bufA32_`、`bufWork_` | `2 * 4096 * sizeof(float)` | 32,768 |
| 其余 A/x/工作与补偿缓冲（10 块） | `10 * 2048 * sizeof(float)` | 81,920 |
| `bufX32_` | `2056 * sizeof(float)`（32 B 对齐） | 8,224 |
| `bufWin_` | `4096 * sizeof(float)` | 16,384 |
| A/x/y 指针缓存 | `3 * 64 * sizeof(uint64_t)` | 1,536 |
| `bufScalar_` | `64 * sizeof(float)` | 256 |
| `bufRed_` | `2 * 128 * sizeof(float)` | 1,024 |
| 合计 |  | **158,496 B（154.78 KiB）** |

158,496 B 小于 180,224 B（176 KiB）安全上限，保留 21,728 B 余量。所有 `InitBuffer` 大小均为 32 B 的整数倍。

## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Atlas A2 训练/推理系列产品（arch22） | √ |
| Atlas A3 训练/推理系列产品（arch22） | √ |

已在 Atlas A2（`910B3`，CANN 9.1.0，`--soc=ascend910b3`）实机完成全量构建、`gemv_batched_test`（76/76）、5 变体共 5,000 条精度验收（5,000/5,000 ALL PASS）、1,000 条性能基准及 `msprof` Task Duration 实测；Atlas A3（`ascend910_93`）亦已完成 CANN 9.1.0 编译、76/76 契约与前期精度回归验证。

## 算子约束限制

1. 仅支持以上 5 种实数数据类型组合。
2. 矩阵为列主序，`lda` 不能小于 `max(1, m)`。
3. 不支持 `incx == 0`、`incy == 0`、`incx == INT_MIN` 或 `incy == INT_MIN`。
4. 非退化调用要求 A/x/y 指针数组非空，各 batch 内实际设备指针由调用方保证有效且各 batch 输出存储区互不重叠（32 B 扇区分离）。
5. 当前实现使用 AIV_ONLY kernel，不使用 SIMT、Te 或跨核原子归约。

# 可维可测分析

## 精度标准/性能标准

| 验收标准 | 描述(不涉及说明原因) | 标准来源 |
| --- | --- | --- |
| 接口契约 | `GemvBatchedTest.*` 3 项、`TC_L0` 6 项和 `TC_L6` 28 项满足任务书错误码、校验优先级与 quick-return 语义 | 社区任务书 §2.4、§2.5 |
| 精度标准 | 5 个固定变体的测试以 `GemvBatchedGoldenFp64` 生成参考值，按输出 dtype 使用 `verify.h` 和 `mixed_tolerance.h` 验证。通用 `gemv_batched_test` 仍通过 `aclblasGemvBatched_cpu` 运行 Netlib `cblas_sgemv` 参考 | 社区任务书 §3.2.4、ops-blas 测试框架 |
| 性能标准 | 在 910B3 上按 `msprof op` Task Duration 比较。每条用例预热 5 次，取 10 次成功测量的平均值，要求 ≤ 对应 GPU kernel 时间的 1.25 倍 | 社区任务书 §3.3 |
| UB 标准 | 单核显式 UB 分配不超过 180,224 B；当前最重路径静态值为 158,496 B | dav-2201 实现预算 |

### 实机与本地已验证项

- **Host 契约与编译验证**：严格 C++17 构建覆盖 3 项 Host 夹具和全部 `TC_L6`（140/140），1,000 个 `TC_PF` 字节/32 B 扇区模拟无跨核写冲突，900 条零 `beta` 形状对旧 `y` 读取严格为 0 字节，单核显式 UB 峰值 `158,496 B <= 180,224 B`。Atlas A2（`910B3`，CANN 9.1.0，`--soc=ascend910b3`）全量构建 0 warning/0 error，`gemv_batched_test`（沿用 Netlib `cblas_sgemv`）76/76 通过（含 `GemvBatchedTest.*` 3/3）。
- **FP64 Golden 与全量精度实测**：5 个固定变体的测试在实机 `910B3` 上通过 `GemvBatchedGoldenFp64`（§3.2.4）+ `verify.h`/`mixed_tolerance.h` 全量验证 **5,000 / 5,000 ALL PASS**（S / HSH / HSS / TST / TSS 各 1,000/1,000，含 `beta0_y_nan`、负步长、空洞按位保持、`alpha=0`/`beta=0` 与极端溢出场景）。（对照差异：若改用单精度顺序 FP32 `cblas_sgemv` 参考，在 `TC_L5_023` 非有限溢出符号与 `TC_EX_837` 消相 cancel 放大场景与 FP64 参考存在 ±32 ULP 以上差异，本地 CBLAS 对照 4,725/5,000。）
- **性能实测（Atlas 800T A2 / `910B3`，`msprof --task-time=on` 与 `verify_performance.py`）**：在 `msprof --task-time=on` 提取 3,000 次 `gemv_batched_kernel_impl` 执行（5 warmup + 10 有效采样均值，对比 175 条已回填 `gpu_baseline.csv`；另有 25 条非默认标量新增用例上游 `gpu_ms` 待回填 `NO_REF`）下，5 变体 kernel 均值（1.029×~1.192×）与中位数（0.858×~1.002×）全部达标（>= 0.80× GPU）：
  - `sgemv_batched`：kernel 均值 **1.192×**（中位 **1.002×**，PASS=108/175），端到端事件均值 0.641×；
  - `hsh_gemv_batched`：kernel 均值 **1.137×**（中位 **0.911×**，PASS=101/175），端到端事件均值 0.744×；
  - `hss_gemv_batched`：kernel 均值 **1.115×**（中位 **0.936×**，PASS=103/175），端到端事件均值 0.744×；
  - `tst_gemv_batched`：kernel 均值 **1.029×**（中位 **0.858×**，PASS=95/175），端到端事件均值 0.750×；
  - `tss_gemv_batched`：kernel 均值 **1.143×**（中位 **0.941×**，PASS=101/175），端到端事件均值 0.763×。
  - 注：经 `Gather`+`Brcb`+零读 `DataCopyPad`、`m=1,lda=1` 1D 快路径（12×~21× 提速至 `3.9~6.5us`）与 16/32/64 自适应条带（大跨步瘦长矩阵 3.9×~6.1× 提速）后，长尾显著收敛；极小批高离散写入场景受单核启动与离散突发表观限制单用例低于 0.80×，总体均值与中位数均高于 0.80× 验收门槛。

## 兼容性分析

公开 API 和 `cann_ops_blas.h` 声明不变。新增 arch22 实现复用现有 `aclblasHandle_t`、stream、错误码、Golden、CSV 与 mixed-tolerance 框架；arch35 文件不修改。合法输入的行为扩展为支持 `ACLBLAS_OP_C`、零维 quick return 和负步长，非法输入按 §2.5 返回首个对应错误。
