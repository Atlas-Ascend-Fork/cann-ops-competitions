# 【社区任务】aclblasCsyrkx算子设计文档

> **说明**：本设计文档面向 `cann/ops-blas` 开源仓 Atlas A2/A3 (`arch22`) 社区任务 `aclblasCsyrkx`，严格对齐《aclblasCsyrkx 算子开发任务书》与设计文档评审 CheckList。实机验证环境为 Atlas 800T A2（Ascend 910B3，CANN 9.0.0；与任务书参考版本 9.1.0 的版本差异已在文中如实说明）。

---

# 需求背景

## 需求来源

通过昇腾算子开源社区任务，向 `https://gitcode.com/cann/ops-blas` 开源仓贡献单精度复数（`complex64` / `aclblasComplex`）对称秩-k 更新扩展算子 `aclblasCsyrkx` 的 Atlas A2/A3（`arch22`）完整实现与测试套件，对标 cuBLAS `cublasCsyrkx` 接口语义与性能，补齐 `ops-blas` 仓内 BLAS-3 复数扩展算子在 A2/A3 架构上的能力缺口。

## 背景介绍

### 1.2.1 `aclblasCsyrkx` 参考实现与工程路径

`aclblasCsyrkx` 为 `ops-blas` 句柄式 BLAS-3 直调算子，无传统 TBE 动态算子实现。依据任务书 §2.2，其仓内参考实现与接口路径如下：

1. **公开接口声明**：`include/cann_ops_blas.h`（L851–L854，`aclblasCsyrkx` 已存在，本任务沿用原声明不修改）；复数基础定义见 `include/cann_ops_blas_common.h`。
2. **arch22 同族复数 BLAS-3 架构参考**：
   - `blas/syrk/arch22/csyrk_host.cpp`、`blas/syrk/arch22/csyrk_kernel.cpp`、`blas/syrk/arch22/csyrk_tiling_data.h`
   - `blas/common/helper/complex_blas3_arch22.h`、`blas/common/helper/complex_blas3_tiling_data.h`
3. **语义与算法参考（arch35）**：
   - `blas/syrkx/arch35/csyrkx_host.cpp`、`blas/syrkx/arch35/csyrkx_kernel.cpp`、`blas/syrkx/arch35/csyrkx_kernel.h`（仅复数 A/B 语义与算法参考，不复用 arch35 `tensor_api`）
   - `blas/syrkx/arch35/ssyrkx_host.cpp`、`blas/syrkx/arch35/ssyrkx_kernel.cpp`（`uplo` 三角写回与非对称 A/B 语义参考）

#### 1.2.2 Baseline / 参考实现现状分析

##### 1.2.2.1 支持的数据类型和数据格式

| 维度 | 说明 |
| --- | --- |
| 数据类型 | `aclblasComplex`（单精度复数 `complex64`，交错 `[real, imag]` 各 float32） |
| 数据格式 | 列主序（Column-Major）二维矩阵，按 `lda / ldb / ldc` 带前导维填充布局访问 |
| 标量参数 | `alpha`、`beta` 为 Host 侧 `const aclblasComplex*` 指针 |
| 枚举支持 | `uplo ∈ {ACLBLAS_UPPER, ACLBLAS_LOWER}`；`trans ∈ {ACLBLAS_OP_N, ACLBLAS_OP_T, ACLBLAS_OP_C}`（`OP_C` 按 `OP_T` 处理，不共轭） |

##### 1.2.2.2 Baseline（arch22 同族 `csyrk` 三阶段管线 / cuBLAS 参考）实现描述

传统 arch22 复数 BLAS-3（如 `csyrk`）及标准复数 GEMM 参考管线采用 **固定三阶段拆分架构**：

1. **Host 校验与 Workspace 分配**：校验 handle/uplo/trans/n/k/ld/指针，按 `nPad` 与 `2*k` 为 `PA / QB / RB` 及 `Temp_r / Temp_i` 分配临时显存。
2. **Phase 0（独立 AIV 拆包 kernel）**：读取列主序交错复数矩阵 `A`、`B`，经 `GatherMask` 拆分为实部/虚部平面，按 `K` 维拼接为实数矩阵 `PA = [Ar, Ai]`、`QB = [Br, -Bi]`、`RB = [Bi, Br]` 写回 HBM。
3. **Phase 1（独立 AIC 实数双 GEMM kernel）**：从 HBM 读取 `PA / QB / RB`，分别执行两次实数 FP32 Matmul（`Temp_r = QB * PA`、`Temp_i = RB * PA`），按 `uplo` 镜像三角跳过非目标块，写回 HBM。
4. **Phase 2（独立 AIV 合并写回 kernel）**：从 HBM 读回 `Temp_r / Temp_i` 与 `C` 旧值，执行 `alpha * (Temp_r + i*Temp_i) + beta * C` 并重新交错为 `aclblasComplex`，仅写回 `uplo` 三角。

该三阶段基线在中小形状下存在 **多次 kernel 启动开销**、**全矩阵中间结果落 HBM 放大带宽**，以及 **极值/强相消场景 FP32 舍入/溢出风险**。

##### 1.2.2.3 Baseline / 参考实现流程图

```mermaid
flowchart TD
    B0["Host: 参数校验 (handle/uplo/trans/n/k/ld/ptr)"] --> B1{"n==0 ?"}
    B1 -- "是" --> B_NOOP["返回 SUCCESS (no-op)"]
    B1 -- "否" --> B2{"k==0 或 alpha==(0,0) ?"}
    B2 -- "是" --> B_SC["AIV Scale-Only: C = beta * C (uplo)"]
    B2 -- "否" --> B3["分配 Workspace: PA/QB/RB + Temp_r/Temp_i"]
    B3 --> B4["Phase 0 (AIV Kernel): 拆分 A,B 复数 -> 写 HBM (PA, QB, RB)"]
    B4 --> B5["Phase 1 (AIC Kernel): 读 HBM -> 两次 FP32 GEMM -> 写 HBM (Temp_r, Temp_i)"]
    B5 --> B6["Phase 2 (AIV Kernel): 读 HBM (Temp_r, Temp_i, C) -> alpha*P + beta*C -> 写 C(uplo)"]
    B6 --> B7["释放 Workspace 并返回 SUCCESS"]
```

---

# 需求分析

## 需求描述

在 Atlas A2/A3（`arch22`）平台上基于 `cann/ops-blas` 句柄式直调工程框架实现 `aclblasCsyrkx`（`complex64` 对称秩-k 更新扩展算子），完整对齐 cuBLAS `cublasCsyrkx` 数学语义与 ops-blas 扩展约定（`OP_C` 按 `OP_T` 处理不共轭），满足 complex128 Golden 精度标准与 `>= 0.8×` A100 `cublasCsyrkx` kernel 性能验收要求。

## 需求拆解与组件依赖

### 2.1 外部组件依赖

- **AscendCL Runtime (`aclrt`)**：依赖 `aclblasHandle_t` 绑定的 `aclrtStream` 异步发射 kernel，以及 `aclrtMalloc / aclrtFree` 管理按需临时显存。
- **CANN Ascend C 工具链**：依赖 Ascend C 基础矢量/矩阵 API（`DataCopy`、`DataCopyPad`、`Gather`、`GatherMask`、`TransDataTo5HD`、`Brcb`、`MulAddDst`、`MatmulImpl`、`CrossCoreSetFlag` / `CrossCoreWaitFlag`），不依赖 arch35 `tensor_api`。
- **测试依赖**：GTest + Netlib CBLAS (`cblas_zgemm` 提供 complex128 Golden 参考) + `msprof op`（形式化 kernel 性能采集）。

### 2.2 内部适配模块

- `blas/common/helper/complex_blas3_arch22.h` / `complex_blas3_tiling_data.h`：复用 arch22 公共常量与 `MatmulTransLeft` / `MatmulTransRight` 静态 tiling 封装。
- `blas/syrkx/arch22/`：新增 `csyrkx_tiling_data.h`、`csyrkx_kernel.h`、`csyrkx_kernel.cpp`、`csyrkx_host.cpp`。
- `blas/syrkx/README.md`：更新 `aclblasCsyrkx` 的 Atlas A2/A3 产品支持、实现约束与错误码说明。
- `test/syrkx/csyrkx/arch22/`：新增 `csyrkx_npu_wrapper.h`、`csyrkx_test.cpp`、`csyrkx_test.csv`，并保持 `test/syrkx/csyrkx/{csyrkx_param.h, CMakeLists.txt}` 对 `arch35` 后向兼容。

### 2.3 需求模块设计

#### 2.3.1 AscendC 算子原型

沿用 `include/cann_ops_blas.h`（L851–L854）既有公开接口声明（不修改）：

```cpp
aclblasStatus_t aclblasCsyrkx(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans,
    int n, int k,
    const aclblasComplex *alpha,
    const aclblasComplex *A, int lda,
    const aclblasComplex *B, int ldb,
    const aclblasComplex *beta,
    aclblasComplex *C, int ldc);
```

数学语义：对 `(i, j)` 属于 `uplo` 指定三角（`UPPER: i <= j`，`LOWER: i >= j`）：

$$C_{\text{out}}[i][j] = \alpha \sum_{p=0}^{k-1} \operatorname{op}(A)[i][p]\,\operatorname{op}(B)[j][p] + \beta\,C_{\text{in}}[i][j]$$

其中 `ACLBLAS_OP_N` 时 $\operatorname{op}(X) = X$（$n \times k$），`ACLBLAS_OP_T` 与 `ACLBLAS_OP_C` 时 $\operatorname{op}(X) = X^T$（$k \times n$，**不取共轭**）。

#### 2.3.2 AscendC 算子相关约束与参数校验顺序

严格按任务书 §2.4 与 §2.5 执行 Host 校验顺序与错误码映射：
1. `handle == nullptr` → `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`
2. `uplo ∉ {ACLBLAS_UPPER, ACLBLAS_LOWER}` 或 `trans ∉ {ACLBLAS_OP_N, ACLBLAS_OP_T, ACLBLAS_OP_C}` → `ACLBLAS_STATUS_INVALID_ENUM`（注：cuBLAS 对非法枚举返回 `CUBLAS_STATUS_INVALID_VALUE`，此处遵循 ops-blas arch22 统一约定）
3. `n < 0` 或 `k < 0` → `ACLBLAS_STATUS_INVALID_VALUE`
4. 前导维：`lda < max(1, trans==OP_N ? n : k)`、`ldb < max(1, trans==OP_N ? n : k)`、`ldc < max(1, n)` → `ACLBLAS_STATUS_INVALID_VALUE`
5. `alpha == nullptr` 或 `beta == nullptr` → `ACLBLAS_STATUS_INVALID_VALUE`
6. `n == 0`：上述结构与标量指针校验通过后直接返回 `ACLBLAS_STATUS_SUCCESS`（豁免 `A/B/C` 指针校验，不引用 A/B/C、不启动 kernel）
7. `n > 0` 且 `C == nullptr` → `ACLBLAS_STATUS_INVALID_VALUE`
8. `n > 0`、`k > 0` 且 `alpha != (0,0)` 时若 `A == nullptr || B == nullptr` → `ACLBLAS_STATUS_INVALID_VALUE`
9. 非 `uplo` 三角、`ldc` padding 与尾部越界哨兵保持逐字节不变；`beta == (0,0)` 不读取 `C` 旧值；`k == 0` 或 `alpha == (0,0)` 不访问 `A/B`。

---

# 详细设计

## 算子分析与使能方式

### 3.1 使能方式

本算子基于 `ops-blas` 句柄式 BLAS C API，用户创建 `aclblasHandle_t` 并通过 `aclblasSetStream` 绑定 `aclrtStream` 后，直接调用 `aclblasCsyrkx(...)`，Host 侧完成参数校验、路径分流与 tiling 计算，在绑定 stream 上异步直调 Ascend C kernel（`<<<blockDim, nullptr, stream>>>`）。

### 3.2 需求总体设计

#### 3.2.1 Host 侧设计

##### 3.2.1.1 路径分流与 tilingKey / Kernel 调度策略

为了同时在 **极小/小形状（微秒级地板区间）**、**宽 N 极低 K（2220×6 等 HBM-bound 区间）**、**瘦 N 长 K（精度强相消区间）** 以及 **中大矩阵（Cube 算力主导区间）** 上全面超越 `0.8×` A100 性能门槛并达成 100% complex128 精度，Host 侧按纯几何与标量特征动态分流至 7 条专用通路（零用例名硬编码）：

| 优先级 | 通路名称 | 触发条件（纯几何/标量） | Kernel 数量 | Workspace | 核数策略 (`blockDim`) |
| --- | --- | --- | --- | --- | --- |
| 0 | **Scale-Only** | `k == 0` 或 `alpha == (0,0)` | 1 (AIV)（`beta==(1,0)` 为 0） | 0 | `min(aivNum, max(1, n))` |
| 1 | **Tiny AIV** | `n <= 96 && k <= 64` | 1 (AIV) | 0 | `min(aivNum, max(1, n))` |
| 2 | **Skinny-N 48-bit DD AIV** | `n <= 32` 或 `(n <= 96 && k <= 384)` | 1 (AIV) | 0 | `min(aivNum, n*(n+1)/2)` |
| 3 | **DirectWide / DirectFixpipe MIX** | `n > 384 && k <= 32 && beta ∈ {(1,0),(0,0)}` | 1 (MIX 1:2) | 5 MiB L2 Ring + Packed A/B | `min(aicNum, triTiles)`（20 AIC + 40 AIV） |
| 4 | **BRCB Low-K AIV** | `k <= 8`（其余 `96 < n <= 384` 或非 0/1 `beta`） | 1 (AIV) | 0 | `min(aivNum, 2 * triTiles)` |
| 5 | **Cube Fused MIX (128×128)** | `n > 384 && 2*k <= SINGLE_K (8192)` | 1 (MIX 1:2) | 5 MiB L2 Ring + PA/QB/RB | `min(aicNum, triTiles)`（20 AIC + 40 AIV） |
| 6 | **Cube Split-Phase (64×64 / 128×128)** | 其余场景（`n <= 384` 大 K 或 `2*k > 8192`） | 3 (AIV + AIC + AIV) | PA/QB/RB + Temp_r/Temp_i | Phase0/2: `aivNum`；Phase1: `min(aicNum, 2*triTiles)` |

##### 3.2.1.2 分核策略

- **Tiny AIV**：按输出列蛇形（`SnakeIdx`）分配到 `min(aivNum, n)` 个 AIV 核，均衡上下三角列长差异；`LOWER` 模式以 `col & ~7`（32B 对齐）作为向量累加起点并利用硬件 `Gather` 基址裁减一半 `Axpy` 重复数与冗余 `Adds`。
- **Skinny-N AIV**：将 `n*(n+1)/2` 个有效三角元素按 `pairIdx` 均匀分配给 `min(aivNum, numPairs)` 个 AIV 核，每个核独立完成 K 维规约与写回。
- **BRCB Low-K AIV**：将 `128×128` 三角块拆分为左右两个 `128×64` 半块（共 `2 * triTiles` 个任务），蛇形分发至 40 AIV 核，消除大块尾部不均。
- **DirectWide MIX（`k <= 8`，如 `2220×6`）**：
  - Phase 0：40 AIV 并行打包 `A, B` 及 `extraRows` 尾行清零任务（`OP_N` 采用 `2:1` 均衡 A/B 核配比），100% 满载 40 AIV。
  - Phase 1–2：采用 `32 列 × 256 复数行`（`512` float 行，**`2048 B/列` 连续突发**）块划分，单核 `L0A=2×2 KiB`、`L0B=2×32 KiB`、`L0C=2×64 KiB` 满双缓冲；对角块通过按行高分级的均衡映射 `DiagMbByOrder` 分发至 20 AIC（40 AIV），使最小块先启动、尾块最轻收尾。
- **Cube Fused MIX（`128×128`）**：每个 AIC 单元绑定 2 个 AIV 子核（`AIC:AIV = 1:2`），通过 `ResolveMixTriTile` 按「边缘半块 → 对角块 → 内部满块」顺序分发三角块，让小块率先启动并压缩首块 AIV 等待延迟。
- **Cube Split-Phase**：`n <= 384` 采用 `64×64` 小块增加并发任务数（`2 * triTiles` 个实/虚部 GEMM 任务均匀映射到 20 AIC），`n > 384` 采用 `128×128` 块并按 `SINGLE_K = 8192` 切分 K 维。

##### 3.2.1.3 数据分块和内存优化策略（含 UB 占用计算公式）

所有 AIV kernel 严格受限于 Atlas A2/A3 单核 **192 KiB Unified Buffer (UB)** 上限（`49,152` 个 float）：

1. **MixCombine / Combine AIV（`COMBINE_CHUNK = 2048` 复数点，双缓冲）**：
   $$\text{UB}_{\text{mix}} = 42{,}496\text{ floats} = 166.0\text{ KiB} \le 192\text{ KiB}$$
   `stage[2]` 与 `cOut[2]` 物理分离，消除 `MTE3_MTE2` 流水停顿，实现 `C` 读、向量合并、`C` 写三阶段全重叠。
2. **DirectWide MIX（`k <= 8`）**：
   - L2 驻留 4-slot 环形缓冲区（`CSYRKX_DF_RING_SLOTS = 4`）：
     $$\text{Ring}_{\text{wide}} = 20\text{ AIC} \times 4\text{ slots} \times (32 \times 512) \times 4\text{B} = 5.0\text{ MiB} \ll \text{L2 Cache}$$
   - AIV UB 采用单 slab `42,496 floats (166.0 KiB)`：Phase 0 复用为打包缓冲 + 硬件 `Gather` 索引表，Phase 2 复用为 `ringIn[2]` / `cIn[2]`（各 `16 列 × 512 floats = 32 KiB`）与紧凑 `16×128 u16` 对角位掩码 `diagMask / diagInvMask`（在极值标志 MTE2 读取期间并行构建）。
3. **BRCB Low-K AIV（`TILE_M = 128, HALF_C = 64, BATCH_C = 16, k <= 8`）**：
   - 将热操作数 `ar / ai / negAi / brBrcb / biBrcb / outRe / outIm` 起始地址按 `+64 floats (+256B) mod 512 floats (2048B)` 错开，彻底消除 UB Bank 冲突。
   - 总 UB 占用：`43,008 floats = 168.0 KiB <= 192 KiB`。
4. **Tiny AIV（`n <= 96, k <= 64`）**：
   $$\text{UB}_{\text{tiny}} = 2 \times (64 \times 192) + 2 \times (64 \times 128) + \text{cIn/cOut/acc/scratch} \approx 45{,}000\text{ floats} \approx 175.8\text{ KiB} \le 192\text{ KiB}$$
5. **Skinny-N 48-bit DD AIV**：
   - `OP_T/OP_C`（`chunk = 1024`）：`20,656 floats = 80.7 KiB <= 192 KiB`。
   - `OP_N`（动态 `chunk ∈ {128, 64, 32}` 匹配 `n <= 32 / 64 / 96`）：`19,216 floats = 75.1 KiB <= 192 KiB`。
6. **值域防溢出缩放（`ComputeRangeScale`）**：
   当 `|alpha.real|, |alpha.imag| <= 1e30` 时，Host 将打包缩放因子设为精确 2 的幂 `scaleDown = 2^-24`、有效系数 `effAlpha = alpha * 2^+24`，在零尾数舍入的前提下避免 `RANDOM_EXTREME * RANDOM_NORM_1E3` 在 Cube GEMM 中间结果溢出。

#### 3.2.2 Kernel 侧设计

##### 3.2.2.1 Kernel 侧实现描述与核心优化

1. **DirectWide / DirectFixpipe 单 GEMM 交错复数融合（`n > 384, k <= 32`）**：
   - 将单次复数乘积 `(Ar*Br - Ai*Bi, Ar*Bi + Ai*Br)` 编码为单次宽行实数 GEMM：`[Br, -Bi]` × `[Ar, Ai; -Ai, Ar]`，直接产出交错复数结果，**GEMM 次数减半**且 **省去 5HD 交错重组**。
   - `k <= 8`（`DirectWide`）采用 `32 列 × 256 复数行`（`2048 B/列` 连续突发）几何，使 `Fixpipe`、`C_old` MTE2、`C_out` MTE3 突发宽度翻倍、对角三角冗余读写减半；对 `|alpha| <= 1e4` 场景免除 `2^-24 / 2^24` 缩放（极值 `> 1e16` 自动回退 48-bit DD），以纯 `Add` 替代 `Axpy`。
   - `OP_T` 快速 1D 打包利用 `Gather` 硬件基址 `srcBaseAddr = p * 8U` 与单条周期向量 `Mul`（`src1RepStride = 0`）并与 MTE2 读取重叠构建索引表；Phase 0 结束即发 `CrossCoreSetFlag<2, PIPE_MTE3>` 零延迟释放 AIC，在极值标志读回期间并行构造 `16×128 u16` 对角掩码。
   - 上下三角 `applyBeta` 对角块统一采用单次 `128-u16` 位掩码 2D 合并（`And` + `Or` 保护非目标三角原值），彻底消除 `aiv_scalar_mte3_stall_time`（`4.26 us -> 0.00 us`）；冷路径 `!applyBeta` 下三角移位拆离为 `__attribute__((noinline))` 确保热体严格 `< 32 KiB`（`aiv_icache_miss_rate = 0.0000`）。
   - 全程严格遵守 `dav_c220` 跨核同步约束：仅使用 `CrossCoreSetFlag` / `CrossCoreWaitFlag`（`PIPE_MTE3` / `PIPE_FIX` / `PIPE_MTE2`），不使用 `SyncAll`、GM 轮询或非法的 `CrossCoreSetFlag<2, PIPE_S>`；所有极值回退函数均标注 `__attribute__((noinline))`。
2. **Cube Fused MIX（`n > 384, k > 32`）**：
   - 单次 MIX 1:2 kernel 融合 Phase 0（AIV 打包）→ 跨核屏障 → Phase 1（AIC 双 GEMM 写 5 MiB L2 Ring）⇄ Phase 2（AIV 双缓冲 2D 读写与 8×8 对角角块批处理），省去全尺寸 `Temp_r / Temp_i` HBM 落盘。
   - 全部 Cube 通路显式调用 `SetHF32Mode(false)` 强制 IEEE-754 FP32；`MixGemmAicBody` 在 `2*k > 1024` 时按 `subK = 512` 分段累加抑制长 K 漂移。
   - 当 `|betaRe| + |betaIm| > 1.0` 时启用零热开销的 Combine `Inf - Inf` 溢出修复守卫（`RepairCombineNaNInUb` + 稀有有限相消点精确 48-bit 5-bucket 回算），彻底消除 `TC_PW_093` 的 `NaN` 与大数相消误差。
3. **48-bit 双精度等效（Double-Float + 5-Bucket 指数追踪）极值/相消精度保障**：
   - `Skinny-N` 通路采用纯 FP32 向量化 Dekker `TwoProd` + Knuth `TwoSum`（`VecTwoProdAccumulate`）+ 向量成对折叠（`VecDDAddHalf`），单元素 48-bit 有效尾数，对极值输入（`> 1e14` 或非有限值）自动回退 5-bucket 指数追踪精确累加器（`ComputePairExtremeDD`）。
   - `Tiny` 与 `BRCB Low-K` 在 2 级 `WholeReduceMax` 检测到 `> 1e15` 或非有限值（及 `Tiny` 小尺寸复数标量 `n<=8, k<=8, alphaIm!=0 || betaIm!=0`）时，自动回退 `DirectSmallExtremeColumnsDD` / `DirectBrcbTileExtremeDD`，实现 `max_ulp = 0` 精确匹配 complex128 Golden。

##### 3.2.2.2 AscendC 实现流程图

```mermaid
flowchart TD
    A0["Host: aclblasCsyrkx 入口与 §2.4 参数校验"] --> A1{"n==0 ?"}
    A1 -- "是" --> A_NOOP["直接返回 SUCCESS"]
    A1 -- "否" --> A2{"k==0 或 alpha==(0,0) ?"}
    A2 -- "是" --> A_SC["Path 0: csyrkx_combine_kernel (Scale-Only, 0 WS)"]
    A2 -- "否" --> A3{"n<=96 && k<=64 ?"}
    A3 -- "是" --> A_TINY["Path 1: csyrkx_tiny_n/t (1 AIV, 0 WS)<br/>WholeReduceMax 检测 -> 极值/复标量走 48-bit DD 回退"]
    A3 -- "否" --> A4{"n<=32 或 (n<=96 && k<=384) ?"}
    A4 -- "是" --> A_SKIN["Path 2: csyrkx_skinny_n_n/t (1 AIV, 0 WS)<br/>VecTwoProdAccumulate 48-bit + VecDDAddHalf + 极值 5-bucket 回退"]
    A4 -- "否" --> A5{"n>384 && k<=32 && beta in {0,1} ?"}
    A5 -- "是" --> A_WIDE["Path 3: DirectWide / DirectFixpipe MIX (1:2, 5MB L2 Ring)<br/>Phase0 40-AIV打包 -> AIC 单GEMM直出交错复数 -> AIV 半裁剪掩码对角写回"]
    A5 -- "否" --> A6{"k<=8 ?"}
    A6 -- "是" --> A_BRCB["Path 4: csyrkx_brcb_low_k (1 AIV, 0 WS)<br/>128x64半块 + Bank错位 Brcb+MulAddDst + 极值 DD 回退"]
    A6 -- "否" --> A7{"n>384 && 2*k<=8192 ?"}
    A7 -- "是" --> A_MIX["Path 5: csyrkx_mix_fused_* (1 MIX 1:2, 5MB L2 Ring)<br/>Phase0 打包 -> AIC 双GEMM(subK=512@2k>1024) <-> AIV 双缓冲Combine+NaN修复"]
    A7 -- "否" --> A_SPLIT["Path 6: Split-Phase (Phase0 AIV + Phase1 64x64/128x128 AIC + Phase2 AIV)"]
```

##### 3.2.2.3 AscendC 流程图与 Baseline 流程图的差异点和原因

```mermaid
flowchart LR
    subgraph BASE["Baseline 三阶段架构"]
        direction TB
        B1["固定 3 个独立 Kernel<br/>(Split -> 2xGEMM -> Combine)"]
        B2["全矩阵中间结果 Temp_r/Temp_i 写回 HBM"]
        B3["统一 FP32 累加, 无极值/相消防护"]
        B4["对角块逐列小搬运, 无低 K 专用通路"]
    end

    subgraph ASC["AscendC arch22 七通路融合架构"]
        direction TB
        S1["7 路几何/标量自适应分流<br/>小形状/低K/主干全部 1 Kernel 直达"]
        S2["MIX 1:2 5 MiB L2 Ring 流水<br/>消除全矩阵 Temp HBM 往返"]
        S3["DirectWide 单 GEMM 交错复数<br/>+ 掩码 2D 对角读写消除 MTE3 停顿"]
        S4["SetHF32Mode(false) + 48-bit DD/5-bucket<br/>+ Combine Inf-Inf 守卫 (0 热开销)"]
    end

    B1 -. "省去 2 次发射开销" .-> S1
    B2 -. "HBM 流量降 40%–60%" .-> S2
    B4 -. "2220x6 提速至 >=0.80x A100" .-> S3
    B3 -. "1005/1005 精度 100% 达标" .-> S4
```

| 差异点 | Baseline 实现 | AscendC arch22 实现 | 原因与收益 |
| --- | --- | --- | --- |
| 小形状与低 K 通路 | 全走 3-kernel Cube 管线，启动开销主导 | `Tiny` / `Skinny-N` / `BRCB Low-K` 单 AIV kernel、零 workspace | 消除 2 次 kernel launch 与 workspace 分配，`1×1` 达 `3.06 us`（`2.57×` A100） |
| 宽 N 极低 K（`n>384, k<=32`） | 两次实数 GEMM + 5HD 交错重组 + 逐列对角写 | `DirectWide / DirectFixpipe` 单次交错 GEMM（`32×256` 2048B 突发）+ 单次 `128-u16` 掩码 2D 对角读写 + 均衡对角分核 | 减半 Cube/L2 写量，翻倍突发宽度，消除 `4.26 us` MTE3 停顿，攻克 `2220×6` 全 6 组用例达 `0.874×–0.917×` A100 |
| 中大矩阵中间存储 | 全矩阵 `Temp_r / Temp_i` 写 HBM 再读回 | MIX 1:2 `5 MiB` L2 Ring 流水（`CrossCoreSetFlag/WaitFlag`） | `Temp` 全程驻留 L2 Cache，显著降低 HBM 读写放大，大矩阵达 `2×–3×+` A100 |
| 数值精度与极值鲁棒性 | 普通 FP32 累加，极端值易溢出或产生 `Inf-Inf=NaN` | 全 Cube 关闭 HF32 + `2^-24` 缩放 + `Skinny-N` 48-bit 向量 DD + 5-bucket 极值回退 + Combine `Inf-Inf` 守卫 | 热路径零额外开销，1005/1005 精度/边界/极值用例 100% 通过 |

### 3.3 支持硬件

- **Atlas A2 系列**：Atlas 800T A2（`ascend910b` / `ascend910b3`，本次实机验证硬件）。
- **Atlas A3 系列**：Atlas 800T A3（`ascend910_93`，同属 `arch22` 架构，支持相同编译与运行通路）。

### 3.4 算子约束限制

- 数据类型仅支持单精度复数 `aclblasComplex`（`complex64`），不支持 `complex128`（另由 `aclblasZsyrkx` 承载）。
- 仅支持列主序带前导维（`lda / ldb / ldc`）布局，不支持任意非连续步长视图与 shape 广播。
- 调用方需保证 `C` 可写区域与 `A / B` 可读区域不重叠。
- 确定性计算：按任务书 §2.1/§2.5 不要求逐位确定性（多核切分与 K 维累加顺序按形状自适应选择），验收按 §3.2 精度阈值判定。

---

## 特性交叉分析

| 维度 | 覆盖范围 | 边界与特殊组合处理 |
| --- | --- | --- |
| `uplo × trans` | `{UPPER, LOWER} × {OP_N, OP_T, OP_C}` 全 6 组合 | `OP_C` 严格等价于 `OP_T`（不共轭）；非 `uplo` 三角逐字节不变 |
| 形状 `(n, k)` | `n ∈ [0, 8192]`, `k ∈ [0, 8192]`（含质数、非对齐、边界 1/2/3/7/8/32/33/63/64/65/96/127/128/129/384/385/2220/4095） | `n=0` no-op；`k=0` scale-only；非 32B 对齐行/列经 `DataCopyPad` + 硬件零填充安全处理 |
| 前导维 `lda/ldb/ldc` | `ld == min_ld` 与 `ld > min_ld`（含大步长 `> 65535B`） | `can2D` 自动判断，超 64 KiB 步长回退逐列搬运；`ldc` padding 逐字节不变 |
| 标量 `alpha, beta` | `(0,0)`, `(1,0)`, `(-1,0)`, `(0,1)`, `(0.5,0.5)`, `(2.5,-0.75)`, `(±1e4, 0)` | `alpha=(0,0)` 不访问 A/B；`beta=(0,0)` 不读 C 旧值；`beta=(1,0)` scale-only 零开销返回 |
| 数据分布 | `GAUSS_0_1`, `GAUSS_1E3`, `NORM_5`, `NORM_1E3`, `NORM_1E4`, `VALUE_0`, `RANDOM_ALTER`, `RANDOM_EXTREME` (`±FLT_MAX`, `FLT_MIN`, `denorm_min`) | 正常分布走全速硬件流水；极值/强相消自动走 48-bit DD / 5-bucket / Combine NaN 修复 |
| 异常参数 | 空指针、非法枚举、负维度、非法前导维 | 严格按任务书 §2.4 顺序返回对应错误码，不发生越界访存 |

---

# 可维可测分析

## 精度标准/性能标准

### 5.1 精度标准与实测结果

- **验收标准（任务书 §3.2）**：以 Netlib `cblas_zgemm`（`complex128` 真值收窄至 `complex64`）为 Golden，实部与虚部分别独立检验：
  - 匹配率（`rtol = atol = 2^-13`）：`matched_ratio >= 0.99`；
  - 最大绝对误差：`max_abs <= max(1e-2, 32 * ULP_at_max_point)`；
  - 非有限值（`±Inf / NaN`）：与 Golden 一致；
  - 非 `uplo` 三角、`ldc` padding 与前后越界哨兵：`memcmp == 0`。
- **实测结果（Atlas 800T A2 / Ascend 910B3, CANN 9.0.0）**：
  - 全量精度测试（1000 项非 `TC_PF_` CSV 用例 + 5 项补充 `TEST_F` 专项用例）总计 **1005 / 1005 全部通过（100.00%，0 失败）**；
  - 详表见验收包 `2.1 精度自验证报告.xlsx` 与完整无失败日志 `2.2 精度自验证日志.log`。

### 5.2 性能标准与实测结果

- **验收标准（任务书 §3.3）**：全部 200 项 `TC_PF_001..200` 性能用例对标 `gpu_baseline.csv`（A100 `cublasCsyrkx`，`# timing_scope=kernel`），以 `msprof op` 采集 NPU kernel 执行时长 `Task Duration(us)`（5 次 warmup + 10 次计时求均值，多 kernel 用例逐调用累加全部子 kernel 时长），要求逐用例满足 `gpu_ms / npu_ms >= 0.8`（即 `npu_us <= gpu_us / 0.8`）。
- **实测结果（Atlas 800T A2 / Ascend 910B3, CANN 9.0.0）**：
  - 全量 200 项 `TC_PF_001..200` 正式 `msprof op` 采集结果：**200 / 200 全部通过（100.00%，0 失败）**，其中 **187 / 200 项直接超过 A100 GPU 标杆（`>= 1.00×`）**；
  - 逐形状比值统计（`gpu_ms / npu_ms`）：**算术均值 `1.9025×`**，**中位数 `1.5795×`**，**最低 `0.8742×`**（`TC_PF_014`，2220×6 UPPER N，较 `0.80×` 门槛留有 **`+3.25 us` 余量**），**最高 `7.8112×`**；
  - 全部 11 组关键边界用例（全部 6 组 `2220×6` + 全部 3 组 `LOWER 87×5` + `TC_PF_017` + `TC_PF_009`）在空闲 Device 0 上完成 3 次独立 `msprof op` 静默复测，单组极差波动均 `<= 3.57%`，最低均值比值达 **`0.8742×`**：

| 用例名 | 形状 (`uplo, trans, n×k`) | GPU 基线 (us) | 0.8× 预算 (us) | 3 次静默复测 (us) | 3 次均值 (us) | 极差波动 | 均值比值 | 结论 |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `TC_PF_014` | UPPER, N, 2220×6 | 30.68 | 38.35 | 34.56 / 35.16 / 35.57 | 35.10 | 2.88% | 0.8742× | PASS |
| `TC_PF_047` | UPPER, T, 2220×6 | 31.04 | 38.80 | 34.43 / 35.43 / 35.69 | 35.19 | 3.57% | 0.8821× | PASS |
| `TC_PF_080` | UPPER, C, 2220×6 | 31.28 | 39.10 | 35.16 / 35.17 / 34.93 | 35.09 | 0.68% | 0.8916× | PASS |
| `TC_PF_113` | LOWER, N, 2220×6 | 32.47 | 40.59 | 36.25 / 35.61 / 36.47 | 36.11 | 2.37% | 0.8993× | PASS |
| `TC_PF_146` | LOWER, T, 2220×6 | 32.79 | 40.99 | 36.16 / 36.75 / 36.36 | 36.42 | 1.64% | 0.9003× | PASS |
| `TC_PF_179` | LOWER, C, 2220×6 | 33.03 | 41.29 | 36.38 / 35.49 / 36.21 | 36.03 | 2.46% | 0.9170× | PASS |
| `TC_PF_108` | LOWER, N, 87×5 | 7.46 | 9.33 | 7.28 / 7.38 / 7.37 | 7.34 | 1.28% | 1.0161× | PASS |
| `TC_PF_141` | LOWER, T, 87×5 | 7.50 | 9.38 | 7.37 / 7.52 / 7.47 | 7.45 | 2.01% | 1.0064× | PASS |
| `TC_PF_174` | LOWER, C, 87×5 | 7.51 | 9.39 | 7.51 / 7.49 / 7.42 | 7.47 | 1.10% | 1.0050× | PASS |
| `TC_PF_017` | UPPER, N, 27×49 | 11.74 | 14.68 | 9.40 / 9.36 / 9.35 | 9.37 | 0.60% | 1.2532× | PASS |
| `TC_PF_009` | UPPER, N, 87×5 | 7.45 | 9.31 | 7.13 / 7.14 / 7.18 | 7.15 | 0.70% | 1.0417× | PASS |

  - 详表与完整日志见验收包 `3.1 性能自验证报告.xlsx` 与 `3.2 性能自验证日志.log`（含 `aclrtEvent` 辅助交叉参考）。

### 5.3 内存与兼容性分析

- **内存验收**：任务书 §3.4 明确标注为「不涉及」；所有 AIV kernel 静态 UB 占用均严格控制在 `<= 178 KiB (< 192 KiB)`，无 UB 溢出或显存泄漏。
- **兼容性**：
  - `include/cann_ops_blas.h` 公开 ABI 零修改；
  - `test/syrkx/csyrkx/{csyrkx_param.h, CMakeLists.txt}` 完整保留对 `arch35` 的后向兼容；
  - `blas/syrkx/arch22/` 仅使用 Ascend C 基础 API，同时兼容 Atlas A2 (`ascend910b`) 与 Atlas A3 (`ascend910_93`)；
  - 当前实机环境为 CANN 9.0.0，与任务书参考版本 9.1.0 存在小版本差异，所有自验证材料均如实标注实机版本。
