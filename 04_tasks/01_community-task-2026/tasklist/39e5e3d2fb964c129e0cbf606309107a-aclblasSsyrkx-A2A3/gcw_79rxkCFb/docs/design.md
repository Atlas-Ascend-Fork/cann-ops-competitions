# 需求背景（required）

## 需求来源

本算子开发任务来源于 CANN 开源社区 2026 算子开发任务 **《CANN训练营创智学院-aclblasSsyrkx算子开发（A2/A3）》**，目标是在 `ops-blas` 开源仓库（`https://gitcode.com/cann/ops-blas`）中为 Atlas A2 / Atlas A3（`arch22` / `dav-2201`）补齐单精度浮点对称秩-$k$ 扩展更新算子 `aclblasSsyrkx` 的完整高性能 Ascend C 实现与 CSV 驱动测试工程。

## 背景介绍

### aclblasSsyrkx 算子实现背景

`aclblasSsyrkx` 是 BLAS-3 对称秩-$k$ 更新算子 `ssyrk` 的双矩阵扩展形式（对标 NVIDIA cuBLAS `cublasSsyrkx`），广泛应用于 Cholesky 修正、对称矩阵低秩更新（如 $B = A \cdot D$ 形式的 $A D A^T$）及科学计算与机器学习求解器中。

目前 `ops-blas` 仓库中：
- 公开头文件 `include/cann_ops_blas.h`（L844–846）已包含 `aclblasSsyrkx` 函数声明；
- `blas/syrkx/arch35/` 与 `test/syrkx/ssyrkx/arch35/` 已包含 Ascend 950PR（arch35）版本实现及测试，但其依赖 arch35 专用 `tensor_api` 并在 `arch22` 下未提供实现；
- Atlas A2 / Atlas A3（`arch22`）侧 `blas/syrkx/arch22/` 与 `test/syrkx/ssyrkx/arch22/` 为空缺，需基于纯 Ascend C 基础 API 与 `MatmulImpl` 补齐实现与验证体系。

### aclblasSsyrkx 算子接口参数分析

| 参数 | 参数含义 | 数据类型 | 内存位置 | 约束 | 逻辑 / 物理形状 |
| --- | --- | --- | --- | --- | --- |
| `handle` | ops-blas 上下文句柄（携带 stream 与默认 workspace） | `aclblasHandle_t` | Host | 不可为 `nullptr` | - |
| `uplo` | 指示更新矩阵 $C$ 的上三角或下三角 | `aclblasFillMode_t` | Host | `{ACLBLAS_UPPER, ACLBLAS_LOWER}` | - |
| `trans` | 指示 $A$、$B$ 是否转置 | `aclblasOperation_t` | Host | `{ACLBLAS_OP_N, ACLBLAS_OP_T, ACLBLAS_OP_C}` | - |
| `n` | 矩阵 $C$ 的阶数，亦为 $\text{op}(A)$、$\text{op}(B)$ 的行数 | `int` | Host | $n \ge 0$ | - |
| `k` | $\text{op}(A)$、$\text{op}(B)$ 的列数 | `int` | Host | $k \ge 0$ | - |
| `alpha` | 乘积项标量系数指针 | `const float*` | Host / Device（自动探测） | 不可为 `nullptr` | scalar |
| `A` | 输入矩阵 $A$（列主序） | `const float*` | Device | $n > 0 \land k > 0 \land \alpha \ne 0$ 时非空 | `trans=N`: $n \times k$（物理 `lda` $\times k$）；`trans=T/C`: $k \times n$（物理 `lda` $\times n$） |
| `lda` | $A$ 的前导维度 | `int` | Host | `trans=N`: $\ge \max(1, n)$；`trans=T/C`: $\ge \max(1, k)$ | - |
| `B` | 输入矩阵 $B$（列主序） | `const float*` | Device | $n > 0 \land k > 0 \land \alpha \ne 0$ 时非空 | `trans=N`: $n \times k$（物理 `ldb` $\times k$）；`trans=T/C`: $k \times n$（物理 `ldb` $\times n$） |
| `ldb` | $B$ 的前导维度 | `int` | Host | `trans=N`: $\ge \max(1, n)$；`trans=T/C`: $\ge \max(1, k)$ | - |
| `beta` | 原矩阵 $C$ 缩放系数指针 | `const float*` | Host / Device（自动探测） | 不可为 `nullptr` | scalar |
| `C` | 输入/输出原地矩阵 $C$（列主序） | `float*` | Device | $n > 0$ 时非空 | $n \times n$（物理 `ldc` $\times n$），仅更新 `uplo` 三角 |
| `ldc` | $C$ 的前导维度 | `int` | Host | $\ge \max(1, n)$ | - |

### aclblasSsyrkx 算子功能分析

- **数学公式**：
  $$C = \alpha \cdot \text{op}(A) \cdot \text{op}(B)^T + \beta \cdot C$$
  其中仅 `uplo` 指定三角（`ACLBLAS_UPPER` 为 $i \le j$，`ACLBLAS_LOWER` 为 $i \ge j$）被更新，另一三角与 `ldc` padding 区域必须逐位保持原值。
- **转置语义**：`ACLBLAS_OP_N` 时 $\text{op}(X) = X$；`ACLBLAS_OP_T` 与 `ACLBLAS_OP_C` 在实数域完全等价，$\text{op}(X) = X^T$。
- **支持广播**：不支持。

---

# 需求分析（required）

## 需求描述

在 `ops-blas` 仓库中，使用纯 Ascend C 基础 API 及 `MatmulImpl` 实现面向 Atlas A2 / Atlas A3（`arch22`）的 `aclblasSsyrkx` 算子，严格遵守 `include/cann_ops_blas.h` 既有声明，不修改公开头文件，完成 4 文件源码交付与 3 文件测试工程交付，并满足精度与性能双重验收指标。

## 需求拆解

1. **目录与接口规范**：实现文件严格控制在 `blas/syrkx/arch22/` 下 4 个文件（`ssyrkx_tiling_data.h`、`ssyrkx_kernel.h`、`ssyrkx_host.cpp`、`ssyrkx_kernel.cpp`），测试文件放在 `test/syrkx/ssyrkx/arch22/` 下 3 个文件（`ssyrkx_npu_wrapper.h`、`ssyrkx_test.cpp`、`ssyrkx_test.csv`）；不修改 `include/cann_ops_blas.h`。
2. **契约与边界完备性**：严格按序校验参数（空句柄返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`，非法枚举返回 `ACLBLAS_STATUS_INVALID_ENUM`，其余参数错误返回 `ACLBLAS_STATUS_INVALID_VALUE`）；支持 Host/Device 标量指针自动探测；`n=0` 校验后直接 no-op；`k=0` 或 `alpha=0` 纯缩放且不引用 $A/B$；`beta=0` 全程不读取 $C$ 旧值（屏蔽 $C$ 中原有 NaN/Inf）；非 `uplo` 三角及 `ldc` padding 逐位保留。
3. **精度达标**：1000 条 CSV 精度用例全部通过（`PASS=1000, FAIL=0, MISSING=0`），满足生态算子开源精度标准 `opbase 2.1.2`（FP64 `cblas_dgemm` golden，`atol = rtol = 2^-13`，`matched_ratio >= 0.99`，`max_abs_error <= max(1e-2, 32 * ULP(|worstGolden|))`），禁止在测试侧放宽大 $K$ 阈值，禁止在 Cube 侧启用 HF32。
4. **性能达标**：200 条 `TC_PF_*` 性能用例覆盖 $n, k \in [1, 8192]$ 全规模档及 `uplo × trans` 全组合，在 Atlas 800T A2（910B3）上通过 `msprof op` 采集 kernel `Task Duration(us)`（warmup 5 次 + 后续 10 次有效样本均值），单条耗时满足 $\le \text{gpu\_ms} / 0.8$（达到 A100 `cublasSsyrkx` 标杆性能的 **0.8 倍以上**）。

---

# 详细设计（required）

## 算子分析

### 数学公式

采用列主序（Column-Major）存储：
- 令逻辑矩阵 $C \in \mathbb{R}^{n \times n}$ 位于物理数组 $C[\text{ldc} \times n]$，第 $(i, j)$ 元素地址为 `C[j * ldc + i]`。
- 在矩阵乘视角下，将列主序 $C$ 视为行主序矩阵 $C^T$，则：
  $$C^T = \alpha \cdot \text{op}(B) \cdot \text{op}(A)^T + \beta \cdot C^T$$
  该转置映射天然将列主序 `C` 的每个 $T \times T$ 块与 Cube `MatmulImpl` 行主序输出块对齐：
  - `trans=N` 时，$B$（列主序 $n \times k$）等价于行主序 $k \times n$，故 Cube 左矩阵设 `transA=true`（即 $B^T$ 的转置视角 $\text{op}(B)$）；$A$ 等价于行主序 $k \times n$，右矩阵设 `transB=false`（即 $A^T$）。
  - `trans=T/C` 时，$B$（列主序 $k \times n$）直接等价于行主序 $n \times k$（`transA=false`）；$A$ 直接等价于行主序 $n \times k$（`transB=true`）。
  - 行主序输出块 `(mb, nb)`（其中 `mb` 对应原列索引 $j$，`nb` 对应原行索引 $i$）在 `ACLBLAS_UPPER`（$i \le j$）时仅需计算 `nb <= mb` 的下三角块，在 `ACLBLAS_LOWER`（$i \ge j$）时仅需计算 `nb >= mb` 的上三角块，直接节省近 50% 的 Cube 计算量与片外写带宽。

### 支持数据类型

- 输入/输出矩阵 `A`、`B`、`C`：`float`（FLOAT32）
- 标量系数 `alpha`、`beta`：`float`（FLOAT32）

### 支持形状

- 任意满足 $n \ge 0, k \ge 0$ 及合法前导维度（`lda`, `ldb`, `ldc`）的矩阵形状；覆盖从 $1 \times 1$ 启动延迟地板点到 $8192 \times 8192$ 大规模矩阵及非对齐奇异维度（如 $33, 63, 65, 127, 255, 257, 511, 2220, 4095, 8191$）。

## 算子实现

### 实现方案

为在横跨 7 个数量级的 $(n, k)$ 空间内同时达成 **< 1 ULP 长 K 抵消精度** 与 **全面超越 A100 0.8x 标杆性能**，本实现设计了 **5-Regime 自适应分流架构**：

```mermaid
flowchart TD
    Entry["aclblasSsyrkx Host 入口"] --> Val["严格按序参数校验\nhandle → uplo/trans → n/k → ld → alpha/beta → A/B/C"]
    Val -->|"n == 0"| NoOp["直接返回 SUCCESS"]
    Val -->|"k == 0 或 alpha == 0"| R0["Regime 0: ssyrkx_scale\n双缓冲 AIV 纯缩放 (0 WS)"]
    Val -->|"n <= 8 且 k <= 4096\n或 8 < n <= 16 且 64 < k <= 4096"| R1["Regime 1: ssyrkx_small_aiv\n单核 AIV 融合 + 64-lane Kahan (0 WS)"]
    Val -->|"n > 128 且 k <= 8"| R1B["Regime 1B: ssyrkx_tiny_k\n三阶段重叠 8x1152 外积 AIV (0 WS)"]
    Val -->|"16 < n <= 512 且 1024 <= k <= 8192"| R2["Regime 2: Ozaki 3-Slice Split-K\nSlice(AIV) → 6-Pass Cube → TwoSum(AIV)"]
    Val -->|"其余所有场景"| R3["Regime 3: Fused MIX_AIC_1_2\n按需 512B Pack → 2-Slot L2 Ring Cube+AIV"]
```

#### 3.2.1 host侧设计：

##### 1. 参数校验与标量探测

`ValidateSsyrkxStructure` 严格按任务书 §2.5 顺序校验：`handle == nullptr` 返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`；非法 `uplo` / `trans` 返回 `ACLBLAS_STATUS_INVALID_ENUM`；`n < 0 || k < 0`、`lda / ldb / ldc` 越界及 `alpha / beta == nullptr` 返回 `ACLBLAS_STATUS_INVALID_VALUE`。`n == 0` 在上述结构校验全部通过后直接返回 `ACLBLAS_STATUS_SUCCESS`。`n > 0` 时要求 `C != nullptr`，并通过 `ReadScalarFromHostOrDevice` 自动识别 Host/Device 标量指针；仅当 `k > 0 && alpha != 0` 时校验 `A != nullptr && B != nullptr`。

##### 2. 多 Regime 分核与 Tiling 策略

- **Regime 0 (`ssyrkx_scale`)**：`blockDim = min(aivCount, n)`，按列均匀分核，零 workspace；当 `beta == 1.0F` 时直接 no-op 返回。
- **Regime 1 (`ssyrkx_small_aiv`)**：`blockDim = 1`，零 workspace。针对 $n \le 8$（如 $1 \times 1, 5 \times 435, 8 \times 2376$）消除多核调度与同步开销；针对 $9 \le n \le 16$ 且 $k \le 64$（如 $15 \times 8$）主动让渡给 `mix_64`，避免单核 `LOWER/T` 串行搬运退化；而 $9 \le n \le 16$ 且 $64 < k \le 4096$ 保留在 Kahan SIMD 路径以确保极长 $K$ 精度。
- **Regime 1B (`ssyrkx_tiny_k`)**：面向宽 $N$ 极小 $K$（$n > 128, k \le 8$，如 $2220 \times 6$），带宽与单 batch 调度开销受限。Host 侧计算大条带高度 `rowBlk = min(1152, AlignUp(CeilDiv(n, CeilDiv(n, 1152)), 128))`（将 $2220 \times 6$ 压至 2 条带、417 batch，较 768 行条带再减 25% 批次数），按 `min(aivCount, totalBatches)` 满核启动全部 AIV，零 workspace。
- **Regime 2 (`Ozaki 3-Slice Split-K`)**：面向中小 $N$ 长 $K$（$16 < n \le 512, 1024 \le k \le 8192$）。常规 FP32 Cube 在零均值大动态范围长 $K$ 累加下，因正负抵消导致即使 OpenBLAS `cblas_sgemm` 也无法稳定满足对 FP64 golden 的 `32·ULP` 极值点检查。Host 侧将 $K$ 按 `kPerSplit <= 512` 切分（`splitK = CeilDiv(k, 512)`），执行 6 路精确恒等 Ozaki 切片 Cube 乘加（`A0*B0, A0*B1, A1*B0, A0*B2, A2*B0, A12*B12`），`usedAic = min(aicCount, triTiles * 6 * splitK)` 打满全部 AIC 核，并经 `reduceCores = min(aivCount, n)` 执行双单精度归约。
- **Regime 3 (`Fused MIX_AIC_1_2`)**：面向通用中大规模矩阵。按 $n \le 192$ 选 `TILE=64`，否则选 `TILE=128`；`usedAic = min(aicCount, triTiles)`；`gridBlocks >= 8` 时启用 `swizzle = 4` 的 2D L2 分块调度提升 L2 复用率。

##### 3. 数据对齐打包与 Workspace 内存规划

- **2D 批量对齐打包 + 宽 N 小 K 转置打包（Transpose-Pack）**：实测发现 Ascend 910B Cube `ND2NZ` MTE2 在 `ld % 32 != 0` 时会触发 128B L2 cacheline 撕裂，且当 `trans=T/C` 且 `n >= 1024, 16 <= k <= 128`（如 `1868×28 L T`、`2046×100 L T`）时，`ND2NZ` 对 `128 × k` 窄行发起 4.6 倍更碎的短突发。因此 Regime 3 实现了双模式 `ssyrkx_pack_ab`：
  1. 常规非对齐大矩阵（`(n*k >= 131072 && k >= 96)` 或 `(n >= 1024 && k >= 16)` 且 `ld % 32 != 0`）：采用 2D 批量双缓冲打包至 `128-float (512B)`（`physRows < 64` 时对齐至 `32-float`）；
  2. 宽 $N$ 小 $K$ 转置矩阵（`isTrans && n >= 1024 && 16 <= k <= 128`）：`ssyrkx_pack_ab` 以 1D 连续读（`lda == k`）+ 双缓冲 `Gather` 转置为 128-float 对齐的 `N` 布局，并直接路由至更高效的 `ssyrkx_mix_128_n`，将 `1868×28 L T` 与 `2046×100 L T` 分别提速约 35% 与 46%。
- **L2 驻留 2-Slot 环形缓冲**：Regime 3 每 AIC 核仅分配 `SSYRKX_RING_SLOTS = 2` 个 $T \times T$ 槽位（20 核 $128 \times 128$ 仅占 **2.56 MiB**，24 核仅占 **3.00 MiB**，完全驻留 L2 Cache），避免大矩阵场景下的 L2 容量挤占。
- **安全容量校验**：所有偏移量通过 `CBlas3TryMulU64` + `CBlas3TryAlignGm` 做无溢出计算，通过 `EnsureDefaultWorkspace` 按需复用句柄工作区，超出 `ACLBLAS_MAX_WORKSPACE_SIZE`（2 GiB）时返回 `ACLBLAS_STATUS_ALLOC_FAILED`。

#### 3.2.2 kernel侧设计：

所有核函数均严格基于 Ascend C 基础 API 与 `MatmulImpl` 实现，且在所有 Cube 核入口显式调用 `SetHF32Mode(HF32Mode::DISABLE)` 及 `mm.SetHF32(false)`，确保 100% 全 23-bit 尾数 FP32 计算。

1. **Regime 0 (`RunScaleBody`)**：4096-float 双缓冲 `MTE2 / PIPE_V / MTE3` 流水线，支持 `beta == 0` 直接写零（不读 $C$）。
2. **Regime 1 (`RunSmallAivBody`)**：
   - $k \le 64$ 走 `RunSmallTinyBody` 零同步快路径（$1 \times 1$ 实测仅 `1.6us`，快于 A100 5x–6x）；
   - $k > 64$ 走 `RunSmallDotKBody` **64-lane SIMD Kahan 补偿累加**（每步 `y = prod - comp; t = sum + y; comp = (t - sum) - y; sum = t` 向量化执行，再 64 路标量 Kahan 归约），在 $k = 2376/4096$ 下达成 `< 1 ULP` 精度，且在 `(8, 2376)` 上快于 A100 `1.29x–2.42x`。
3. **Regime 1B (`RunTinyKBody`)**：
   - **大条带（`kMaxRowBlk = 1152`）三阶段异步重叠流水线**：`acc` 双缓冲（72 KB）+ 无阻塞单缓冲 `cOld`（36 KB，`Add` 后即刻释放早于 `MTE3`）+ 1 列 `shiftLoc`（4.5 KB），总 UB 仅 **164 KB**；按 24-batch（192 列）预加载 $B$ 至 `bCache`（`N` 布局下 `aVec`/`bCache` 均采用单次 2D `DataCopyPad`，循环内零 `MTE2_S` 阻塞），将 `MTE2(C_old)`、`PIPE_V(acc = A*B^T)` 与 `MTE3(C_new)` 完全并行重叠；独立 `acc` 累加后再叠加 `beta * C`，彻底避免 `RANDOM_EXTREME` 正负大项抵消吞没 `beta * C`；
   - **UB Bankgroup 零冲突错位**：在 `aVecBuf` 与 `accBuf` 间插入 `+64 float (+256B)` spacer 并以 `128-float` 对齐行步长，使 `aVec`(BG0)、`acc`(BG1)、`cOld`(BG2) 落在独立 bankgroup，硬件计数器 `aiv_vec_bankgroup_cflt_ratio` 由 **16.8% 降至 0.00%**；
   - **Level-0 `isSetMask=false` 单指令发射**：外提 `SetMaskNorm(); ResetMask();`，内循环直接发射 `Muls<float, false>` / `Axpy<float, float, false>` / `Add<float, false>`，消除 Level-2 API 每次调用引发的 SPR 流水线冲刷；
   - **对角行裁剪 + `LOWER` 零 `Gather` 按位保留**：对角批次跳过非 `uplo` 行减半计算与读带宽；`LOWER` 且 `beta != 0` 时通过 `Copy<uint32_t>` 将 `curCOld` 中前导 1–7 个非 `uplo` 元素按位回填至 32B 对齐起点，彻底消除 `vgather` 开销且不写多余非 `uplo` 字节至 HBM，同时逐位保留 NaN/哨兵；`beta == 0` 时不读 $C$；
   - **向量化建索引 + `O(1)` 三段闭式均衡分核**：用 `Adds` 二倍增向量指令替代标量建表；将每条带拆分为内部、大对角、小对角三段零循环单调映射，消除 48 AIV 核间长尾不均，使 `2220×6` 全 6 组合实测达 `16.8–18.8us`（`0.862x–0.979x A100`）。
4. **Regime 2 (`RunOzakiSliceBody` + `RunSplitKCubeBody` + `RunSplitKReduceBody`)**：
   - **8 行批量 2D 切片 + 精确 2 的幂次归一化**：按 8 行组（杜绝 `scale` 写回伪共享）批量 2D 载入并求每行 `maxAbs` 与精确 2 的幂次缩放 `invScale = 2^-e`（仅改指数零舍入误差；对 `|rawExp| > 100` 的极值行以负缩放哨兵标记并保持 `s0=raw, s1=s2=s12=0` 以与 `cblas_sgemm` 溢出行为严格一致）。正常行利用 $\tau = 1.5 \times 2^{16} = 98304$（恒定 $\text{ULP} = 2^{-7}$）精确分解 $x = s_0 + s_1 + s_2$ 且 $s_{12} = s_1 + s_2$；
   - **6-Pass 精确恒等 Cube**：统一按 `(n, AlignUp(k, 128))` 行主序 512B 对齐布局执行 $A_0 B_0^T + A_0 B_1^T + A_1 B_0^T + A_0 B_2^T + A_2 B_0^T + A_{12} B_{12}^T$，前三项在 `kPerSplit <= 512` 下 FP32 Cube L0C **零舍入误差**，后三项截断精度达 $2^{-31.5}$；
   - **双模式 Knuth `TwoSum` 双单精度归约**：检测无极值行时走零 SPR 冲刷 Level-0 `TwoSumStepFast`（`isSetMask=false`），含极值行时自动走带 `CompareScalar(|s| < 1e35) + Select` 保护的 `TwoSumStep`，最终以双单精度合并 `beta * C_old`，在 `512×8192` 上同时达成 `< 1 ULP` 精度与 `1.69x–1.71x A100` 性能。
5. **Regime 3 (`RunMixCubeSide` + `RunMixVectorSide`)**：
   - Cube 侧采用 `CONFIG_MDL`（`baseK = 64`）+ `enUnitFlag = true`、`mm.SetOrgShape` 循环外提、2D Swizzle 调度与 `SSYRKX_RING_SLOTS = 2` 环形生产；
   - AIV 侧采用 1:2 双核分工（每 AIV 负责半块 `TILE/2 × TILE`）+ 双缓冲 UB + `CrossCoreSetFlag<2, PIPE_MTE2>` 读取 ring 后立即释放槽位；`CombineInPlace` 仅原地改写 `prodLoc` 不污染 `cLoc`；内部块全程单次 2D `DataCopyPad` 读写；对角块在 `beta != 0` 时通过 `Copy<uint32_t>` 从未修改的 `cLoc` 按位恢复非 `uplo` 字（按 `colCount` 精确边界掩码，零 `Gather`，逐位保留 NaN/哨兵）后执行**单次 2D `DataCopyPad` 写回**；`beta == 0` 时全程不读 $C$ 并仅写 `uplo` 区域。

## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Atlas 800I/T A2 (Ascend 910B) | √ |
| Atlas A3 训练 / 推理系列产品 | √ |

## 算子约束限制

1. 不支持广播，不支持非列主序或超出 `lda / ldb / ldc` 语义的任意非连续视图。
2. 仅支持 `FLOAT32` 数据类型；`trans = ACLBLAS_OP_C` 在实数域等价于 `ACLBLAS_OP_T`。
3. 调用方须保证 $C$ 的可写区域与 $A$、$B$ 的可读区域不重叠。
4. 工作区上限受 `ACLBLAS_MAX_WORKSPACE_SIZE`（2 GiB）约束。

---

# 可维可测分析

## 精度标准/性能标准

| 验收标准 | 描述(不涉及说明原因) | 标准来源 |
| --- | --- | --- |
| 精度标准 | 对标 FP64 `cblas_dgemm` golden（输出收窄为 FP32），`uplo` 三角按 FLOAT32 混合容差 `atol = rtol = 2^-13`、`matched_ratio >= 0.99`、`max_abs_error <= max(1e-2, 32 * ULP(\|worstGolden\|))` 判定；非 `uplo` 三角与 `ldc` padding 列逐位 `EXACT`；全量 1000 条精度用例及 6 条契约单元测试 100% PASS | 生态算子开源精度标准 `opbase 2.1.2` & 任务书 §3.2 |
| 性能标准 | 在 Atlas 800T A2（910B3）上以 `msprof op` 采集算子 kernel `Task Duration(us)`（warmup 5 次 + 后续 10 次有效样本均值），与 `gpu_baseline.csv` 中 A100 `cublasSsyrkx` kernel-only 耗时 `gpu_ms` 做 kernel-to-kernel 比对，全部 200 条 `TC_PF_*` 用例满足 `ratio = gpu_ms / npu_ms >= 0.8`；同时通过 `verify_performance.py`（`aclrtEvent` `[PERF] avg_us`）交叉验证 | 任务书 §3.3 |
| 内存标准 | 不涉及（工作区均在 `ACLBLAS_MAX_WORKSPACE_SIZE` 2 GiB 以内按需复用，无内存泄漏与越界写） | 任务书 §3.4 |

## 兼容性分析

- 完全复用 `include/cann_ops_blas.h` 既有公开签名 `aclblasSsyrkx`，不改动任何公开声明与 arch35 实现；
- 共享测试头文件 `test/syrkx/ssyrkx/{ssyrkx_param.h, ssyrkx_golden.h}` 保持对 arch35 现有测试的向后兼容；
- **已知跨架构错误码口径差异**：按任务书 §2.3/§2.5/§7 要求，arch22 对非法 `uplo` / `trans` 枚举返回 `ACLBLAS_STATUS_INVALID_ENUM`（区别于 arch35 与 cuBLAS 返回 `INVALID_VALUE`），已在 `blas/syrkx/README.md` 显式说明。

## 实测验收结果汇总

| 验收维度 | 测试环境 | 验收口径 | 实测结果 |
| --- | --- | --- | --- |
| 功能与精度 | Atlas A2（910B3 / CANN 9.2.2 全量 + 910B2C / CANN 9.1.0 增量回归） | `opbase 2.1.2` FLOAT32 混合容差（FP64 golden，无大 K 放宽）+ 非 `uplo`/padding 逐位校验 | **1006 / 1006 PASS**（1000 条 CSV 精度全量 + 6 条 API/契约单测，FAIL=0，MISSING=0；v22 `tiny_k` 90/90 专项全量复测 PASS） |
| 正式性能（kernel-to-kernel） | Atlas A2 整卡（Ascend 910B2C，CANN 9.1.0，`--soc=ascend910b3`） | `msprof` 硬件 `Task Duration(us)`（warmup 5 + 10 次均值，多 kernel 累加）vs A100 `cublasSsyrkx` `gpu_ms`，`ratio >= 0.80` | **200 / 200 PASS**（最低 `0.862x` @ `TC_PF_113 2220×6 L/N`，算术平均 **`3.141x`**，几何平均 **`2.756x`**，最高 **`6.469x`**；188/200 超越 A100；`8192×8192` 达 `6.75ms / 4.365x`） |
| 端到端交叉验证 | Atlas A2 整卡（Ascend 910B2C，CANN 9.1.0） | `verify_performance.py`（`aclrtEvent` `[PERF] avg_us`，含 host 下发开销）vs A100 kernel-only | **200 / 200 ALL PASS**（平均倍率 **`2.763x`**，FAIL=0） |
| 内存与 Workspace | 全量 200 条性能子集静态审计 | 任务书 §3.4 不涉及（上限 2 GiB） | **200 / 200 PASS**（最大 workspace `224.004 MiB` @ `512×8192`，最大设备总峰值 `771.000 MiB` @ `8192×8192`） |
