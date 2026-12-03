# aclblasSsyrkx 算子设计文档（Atlas A2 / A3，arch22）

## 一、需求背景

### 1.1 需求来源

本设计文档面向昇腾社区算子开发任务「CANN训练营创智学院 — `aclblasSsyrkx` 算子开发（A2/A3）」，在开源仓库 `cann/ops-blas` 中为 Atlas A2（`ascend910b`）与 Atlas A3（`ascend910_93`）系列产品（`arch22` / `dav-c220` 架构）提供高性能、高精度的单精度浮点对称秩-k 扩展更新算子 `aclblasSsyrkx` 实现及配套全量自测工程。

### 1.2 背景介绍

#### 1.2.1 `aclblasSsyrkx` 参考路径与基线来源

`aclblasSsyrkx` 属于 BLAS Level-3 算子，无传统 TBE Python kernel，仓内现有参考实现与公共头文件如下：

1. **公开 C API 声明**：`cann/ops-blas/include/cann_ops_blas.h`（L844–846，声明已存在，跨产品线共用，不定义私有平行 API）。
2. **arch35（Ascend 950）参考实现**：
   - Host 侧：`cann/ops-blas/blas/syrkx/arch35/ssyrkx_host.cpp`
   - Kernel 侧：`cann/ops-blas/blas/syrkx/arch35/ssyrkx_kernel.cpp`
   - 测试工程：`cann/ops-blas/test/syrkx/ssyrkx/arch35/ssyrkx_test.cpp`
3. **arch22 同族 BLAS-3 参考实现**：`cann/ops-blas/blas/syrk/arch22/csyrk_host.cpp`、`cann/ops-blas/blas/syrk/arch22/csyrk_kernel.cpp` 及公共头文件 `cann/ops-blas/blas/common/cblas3_host_utils.h`。
4. **外部性能基线**：任务包 `test_cases/gpu_baseline.csv`（NVIDIA A100 cuBLAS `cublasSsyrkx` kernel-only 耗时 `gpu_ms`）与精度黄金参考（FP64 扩宽累加后舍入 FP32）。

#### 1.2.2 现有 arch35 / Baseline 实现分析

##### 1.2.2.1 支持的数据类型与数据格式

- 数据类型：输入矩阵 `A`、`B`，输出矩阵 `C` 以及标量 `alpha`、`beta` 均为 `FLOAT32`（`float`）。
- 数据格式：列主序（Column-Major）二维矩阵，支持任意合法 leading dimension（`lda`、`ldb`、`ldc` 含非对齐 padding）。
- 参数范围：`uplo ∈ {ACLBLAS_UPPER, ACLBLAS_LOWER}`，`trans ∈ {ACLBLAS_OP_N, ACLBLAS_OP_T, ACLBLAS_OP_C}`（实数域 `OP_C` 等价于 `OP_T`）。

##### 1.2.2.2 现有 arch35 参考实现描述

arch35（Ascend 950）实现采用两阶段解耦管线：
1. Host 侧校验句柄与维度参数（注意 arch35 对非法枚举返回 `ACLBLAS_STATUS_INVALID_VALUE`），对 `n == 0` 直接返回；对 `k == 0 || alpha == 0` 启动纯缩放 kernel；其余路径申请 `n * align(n, 8) * 4` 字节全矩阵临时工作区 `temp`。
2. 阶段 1（GEMM）：调用高阶 Matmul 计算 `temp = op(B) * op(A)^T`（写满或写半矩阵）。
3. 阶段 2（Combine）：AIV 读取 `temp` 与 `C`，执行 `C = alpha * temp + beta * C` 并仅回写 `uplo` 三角，对角块通过原值回写保护非 `uplo` 元素。

##### 1.2.2.3 现有 arch35 / Baseline 实现流程图

```mermaid
flowchart TD
    A["aclblasSsyrkx(handle, uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc)"] --> B["Host 参数校验 & 标量探测"]
    B --> C{"n == 0?"}
    C -- 是 --> D["立即返回 SUCCESS"]
    C -- 否 --> E{"k == 0 || alpha == 0?"}
    E -- 是 --> F["纯缩放 Kernel: C_uplo = beta * C_uplo"]
    E -- 否 --> G["申请 n * align(n,8) * 4 字节工作区 temp"]
    G --> H["阶段 1: 全/三角 Matmul -> 写回 GM temp"]
    H --> I["阶段 2: AIV 读 temp + C -> 线性融合 -> 仅回写 uplo 三角"]
```

---

## 二、需求分析

### 2.1 外部组件依赖

- CANN Toolkit（实测版本 9.0.0，`bisheng` / Ascend C 编译器、`aclrt` 运行时、`msprof` 性能分析工具）。
- 测试依赖：GoogleTest、Netlib CBLAS / Reference BLAS（用于 FP64 黄金参考与交叉校验）。

### 2.2 内部适配模块

- 算子实现目录：`blas/syrkx/arch22/`（`ssyrkx_host.cpp`、`ssyrkx_kernel.cpp`、`ssyrkx_mix_kernel.cpp`、`ssyrkx_kernel.h`、`ssyrkx_tiling_data.h`）。
- 测试工程目录：`test/syrkx/ssyrkx/arch22/`（`ssyrkx_test.cpp`、`ssyrkx_npu_wrapper.h`、`ssyrkx_test.csv`）及共享参数解析 `test/syrkx/ssyrkx/ssyrkx_param.h`。
- 算子文档：`blas/syrkx/README.md`。

### 2.3 需求模块设计

#### 2.3.1 Ascend C 算子原型

严格复用 `include/cann_ops_blas.h`（L844–846）已有声明：

```cpp
aclblasStatus_t aclblasSsyrkx(
    aclblasHandle_t handle,
    aclblasFillMode_t uplo,
    aclblasOperation_t trans,
    int n,
    int k,
    const float* alpha,
    const float* A,
    int lda,
    const float* B,
    int ldb,
    const float* beta,
    float* C,
    int ldc);
```

核心数学定义（列主序 FP32，仅更新 `uplo` 三角）：

$$C_{\text{uplo}} = \alpha \cdot \operatorname{op}(A)\operatorname{op}(B)^T + \beta \cdot C_{\text{uplo}}$$

#### 2.3.2 算子约束与错误码口径

- `handle == nullptr` → `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`。
- `uplo ∉ {ACLBLAS_UPPER, ACLBLAS_LOWER}` 或 `trans ∉ {ACLBLAS_OP_N, ACLBLAS_OP_T, ACLBLAS_OP_C}` → **`ACLBLAS_STATUS_INVALID_ENUM`**（任务书 §2.3/§2.5 明确要求，与 arch35 的 `INVALID_VALUE` 口径差异已在 `blas/syrkx/README.md` 显式记录）。
- `n < 0`、`k < 0`、`alpha == nullptr`、`beta == nullptr`、`n > 0 && C == nullptr`、`n > 0 && k > 0 && alpha != 0 && (A == nullptr || B == nullptr)`、`lda < minLd`、`ldb < minLd`、`ldc < max(1, n)` → `ACLBLAS_STATUS_INVALID_VALUE`。
- `n == 0` 校验通过后直接返回 `ACLBLAS_STATUS_SUCCESS`；`k == 0 || alpha == 0` 不解引用 `A`/`B`；`beta == 0` 不读取 `C` 的 `uplo` 三角旧值（阻断 NaN 传播）；非 `uplo` 三角及 `ldc` padding 列逐位不变（`memcmp == 0`）。
- 支持 `alpha`/`beta` 位于 Host 或 Device 内存（通过 `aclrtPointerGetAttributes` 自动识别）。

---

## 三、需求详细设计

### 3.1 使能方式

算子直接编译入 `libops_blas.so`，通过 `aclblasSsyrkx` C API 同步提交至 `handle->stream` 异步执行，不依赖外部 ACLNN 框架。

### 3.2 需求总体设计

针对 Atlas A2/A3（以 Atlas 910B3 为例：20 AIC + 40 AIV，1.8 GHz，192 KB UB，512 KB L1，64 KB L0A/L0B，128 KB L0C）硬件特征，若对所有 `(n, k)` 统一走「分离 GEMM + Combine」两 kernel 管线，在以下三类形状上会出现严重瓶颈：
1. **极小形状（`n <= 128, k <= 64`）**：两 kernel 发射与工作区读写开销主导，单 AIV 直算可消除额外发射与 GM 往返。
2. **中等规模薄 K 形状（`128 < n <= 2304, k <= 64`，如 `2220×6`、`1868×28`）**：输出三角仅 ~10 MB，但分离两 kernel 会把 `temp` 完整落盘 HBM 再读回（`3×` 带宽放大）并叠加 kernel launch 间隙；采用 **1:2 AIC+AIV 单 kernel 融合（MIX）**，通过小容量 L2 驻留环状缓冲（Ring Arena）与硬件 `CrossCoreSetFlag` / `CrossCoreWaitFlag` 流水衔接，实现 Cube 与 Vector 并行重叠。
3. **大规模矩阵（`n > 2304` 或 `k > 64`）**：Cube 算力或 HBM 带宽主导，采用 **三角分块 AIC `Matmul`（HF32 禁用）+ AIV `Combine`**；其中当 `trans = T/C && n > 2304 && k <= 64 && (k % 8 != 0)` 时，先用独立 AIV `transpose_ab` kernel 将窄 `k` 非 32B 对齐矩阵转为 32B 对齐列主序，避免 Cube `Nd2Nz` 窄 `dValue < 8` DMA 悬崖。

#### 3.2.1 Host 侧设计

##### 3.2.1.1 路径分流与分核策略

| 路径 | 触发条件 | 启动核类型与核数 | 工作区大小 |
|------|----------|------------------|------------|
| 路径 0：快速返回 / 纯缩放 | `n == 0` 或 `k == 0 \|\| alpha == 0` | `beta == 1` 无发射；否则 `min(aivCount, ceil(n/colBand))` AIV（`combine` 纯缩放） | 0 B |
| 路径 1：小规模直算 AIV (`ssyrkx_direct_*`) | `1 <= n <= 128 && 1 <= k <= 64` | `n <= 4 ? 1 : min(aivCount, ceil(n/4))` AIV | 0 B |
| 路径 2：中等薄 K 融合 MIX (`ssyrkx_mix_*`) | `128 < n <= 2304 && 1 <= k <= 64 && lda,ldb <= 65535 && ceil(n/(2*units)) <= 64` | `unitNum = min(aicCount, aivCount / 2)` 个 MIX 组（910B3 上 20 AIC + 40 AIV） | 3 槽环状区（`unitNum * unitSlotFloats * 4`，约 15.5 MB）+ `trans=T/C` 时的 `2 * abLd * k * 4` 转置区 + `flag` 区 |
| 路径 3：大规模 Cube+AIV (`[transpose_ab] + gemm + combine`) | 其余所有 `(n, k)`（含大 `n > 2304` 与大 `k > 64`） | `gemm`：`min(triTiles, aicCount)` AIC（`128×128` 三角块）；`combine`：`min(aivCount, triBlocks)` AIV | `n * align(n, 16) * 4` 字节 `temp` + 可选 `transpose_ab` 区 |

##### 3.2.1.2 数据分块与片上内存（UB / L1 / L0）计算公式

1. **路径 2（MIX 融合核）分块与内存预算**：
   - 列带均衡划分：将 `n` 划分为 `totalBands = 2 * unitNum`（910B3 上为 40）个列带 `b ∈ [0, totalBands)`，列范围 `[c0, c1) = [floor(b*n/totalBands), floor((b+1)*n/totalBands))`，每带宽度 `cw <= 64`（满足 `SSYRKX_RAW_M = 64`）。
   - 对称配对（首尾负载均衡）：每个 AIC 单元 `unit` 处理 1 个短带与 1 个长带（`UPPER`：`bFirst = unit, bSecond = totalBands - 1 - unit`；`LOWER` 镜像），短带优先发射以错峰打散各核 GM/L2 写压力。
   - 行向分块：`SSYRKX_CHUNK_N = 1152`（4608 B = 9 × 512 B，非 2 的幂次以规避 4 KB L2 组冲突），`2 × 1152 = 2304 >= n`，确保每个单元至多 3 个 chunk；`MixNonPow2Stride(rw)` 将各 chunk 步长向上对齐 128 float 且跳过 `{256, 512, 1024}`，同时将 `unitSlotFloats` 错开 512 B（非 4 KB 倍数）以消除 20 核 L2 组冲突。
   - **`LOWER + TRANS` `aShift` 对齐策略**：在 `LOWER` 且 `trans = T/C` 时，对 `aT` 施加 `aShift = (128 - ((n - 1152) & 127)) & 127`（如 `n = 2220` 时 `aShift = 84`），使 chunk-2 起始位置 `split + aShift = 1068 + 84 = 1152` 严格 512 B 对齐，同时保持 `rw2 == rowStride == 1152` 命中全速线性 `DataCopy`（`denseRingCopy = true`）。
   - **Cube 片上缓冲预算（AIC）**：
     - L1：`a1[0..1]` = `2 × 64 × 32 × 4 B = 16 KB`；`b1[0..1]` = `2 × 32 × 1152 × 4 B = 288 KB`；总计 **304 KB ≤ 512 KB L1**。
     - L0A：`a2[0..1]` = `2 × 64 × 32 × 4 B = 16 KB ≤ 64 KB L0A`。
     - L0B（双缓冲）：`b2[0..1]` = `2 × 32 × 256 × 4 B = 64 KB ≤ 64 KB L0B`。
     - L0C（双缓冲）：`c1[0..1]` = `2 × 64 × 256 × 4 B = 128 KB ≤ 128 KB L0C`。
   - **Vector 片上缓冲预算（AIV）**：
     - 双缓冲主槽位：`SSYRKX_BATCH_COLS = 10`，`SSYRKX_BATCH_FLOATS = 10 × 1152 = 11520` floats（45 KB）。
     - 4 个双缓冲张量（`tempBuf0/1`, `cInBuf0/1`）= `4 × 45 KB = 180 KB`；加上 `cornerMask0/1`（`512 B`），总计 **180.5 KB ≤ `SSYRKX_RAW_STORAGE_BYTES`（184 KB）≤ 192 KB UB**。
2. **路径 3（大规模 Cube+AIV）分块与内存预算**：
   - AIC `Matmul`：`SSYRKX_TILE_M = 128, SSYRKX_TILE_N = 128`，仅计算覆盖 `uplo` 三角的 `(mBlocks * (mBlocks + 1)) / 2` 个瓦片（计算量减半）；`k` 维度按 `SSYRKX_SINGLE_K = 4096` 分段累加（`enAtomic = (kBase > 0)`），全程 `SetHF32Mode(HF32Mode::DISABLE)` 保证标准 FP32 精度。
   - AIV `Combine`：按 64×64 或列带读取 `temp` 与 `C`，UB 占用严格控制在 180 KB 以内。

##### 3.2.1.3 Kernel 实例化与分流策略（tilingKey / 模板特化）

为消除 `bisheng` 编译器在单一大 kernel 中混入多分支与冷路径回退代码导致的寄存器溢出与调度退化（实测单大核会劣化 +5~7 µs），MIX 路径将热点 `alpha == 1.0 && beta == 1.0` 拆分为 4 个零分支编译期特化入口 + 1 个通用保护入口：
- `ssyrkx_mix_u_n_fast_kernel`（`UPPER, N, alpha=1, beta=1`）
- `ssyrkx_mix_u_t_fast_kernel`（`UPPER, T/C, alpha=1, beta=1`）
- `ssyrkx_mix_l_n_fast_kernel`（`LOWER, N, alpha=1, beta=1`）
- `ssyrkx_mix_l_t_fast_kernel`（`LOWER, T/C, alpha=1, beta=1`）
- `ssyrkx_mix_general_kernel`（任意 `alpha/beta`，含 A/B 极值检测 `CheckABSafeGeneral` 与扩展指数精确回退 `RecomputeSubBlockSafe`）

#### 3.2.2 Kernel 侧设计

##### 3.2.2.1 Kernel 侧实现描述

1. **MIX 融合核（`ssyrkx_mix_kernel.cpp`）**：
   - **Phase 0（仅 `IS_TRANS == true`）**：40 个 AIV 按 `rowTile`（如 `n = 2220` 时 `rowTile = 112`，40/40 核满载各 1 任务）将 `A`/`B` 从 GM 搬入 UB，用 `CreateVecIndex + Muls + Gather` 完成转置写回 `aT`/`bT`（`LOWER` 带 `aShift` 偏移），随后通过两级硬件同步（每 AIV 发 `CrossCoreSetFlag<2, PIPE_MTE3>(7U)` → 每 AIC 收 `CrossCoreWaitFlag<2>(7U)` 后执行 20 核 AIC-only 屏障 `CrossCoreSetFlag<0, PIPE_FIX>(6U)` + `CrossCoreWaitFlag<0>(6U)`）完成全局同步，**严禁使用 `SyncAll` 或 GM 轮询**。同步等待期间 AIC 并行完成 L1 尾部零初始化（`MixZeroL1Fast`，修正 `k % 16 ∈ [1, 8]` 时 `LoadData3D` 与 `Mmad` 的 C0-fractal 步长契约）。
   - **AIC 主循环（`RunRawCubeLoop`）**：`Nd2Nz` 加载当前 chunk 的 `a1`/`b1` → `LoadData3D` 载入 `a2`/`b2[p]` → `Mmad` 写入双缓冲 `c1[p]`（`64×256`）→ `Fixpipe` 输出至 `ringUnitGm`。当 chunk 满足选择性早唤醒条件（`ci == 0 && rw > 512`，或 `ci == 1 && chunks[0].rw <= 512 && rw > 512`）时，在首个 256 行 `Fixpipe` 完成后立即发 `CrossCoreSetFlag<2, PIPE_FIX>(4U)` 提前唤醒 AIV；整个 chunk 完成后发 `CrossCoreSetFlag<2, PIPE_FIX>(ci)`。
   - **AIV 主循环（`RunMixAivFastT`）**：1 个 AIC 对应 2 个 AIV，将 `cw` 列一分为二（`sub=0/1`）。连续跨 chunk 保持 `slotToggle` 乒乓状态消除跨 chunk MTE3→MTE2 气泡；通过独立 `V_MTE2`/`MTE2_V` 信号将 `cInBuf0/1` 的生命周期与 `tempBuf0/1` 的 `MTE3` 写回解耦，在 `CrossCoreWaitFlag` 等前预取 1 个 batch（10 列）矩阵 `C`（`NO-TRANS` 全 chunk 预取；`LOWER+TRANS` 仅在末块 `ci==2` 预取以规避 Phase-0 带宽竞争；`UPPER+TRANS` 依赖 `ci==1` 早唤醒掩盖等待），与 AIC `Fixpipe` 完全重叠；矩形内部用 10 列双缓冲 `UpdateMixRectFast`（`Add` + `DataCopyPad`）；对角三角角块用 `UpdateMixCornerFast`（64-float 步长 2D `DataCopyPad` + 预构 `uint64_t` 掩码 + 单发 `Select` 精确保留非 `uplo` 比特位，`preservedViolations == 0`）。
2. **数值溢出保护（`CheckABSafeGeneral` / `RecomputeSubBlockSafe` 与 `combine` / `direct` 路径）**：
   - 当 `alpha != 1 || beta != 1` 且输入幅度超过安全阈值（如 `RANDOM_EXTREME` 的 `±1e20` 与极小 `alpha = 1e-4` 导致中间乘积 `A*B^T` 溢出 FP32 而 `alpha * A * B^T` 有限）时，自动回退至扩展指数尾数/指数分离累加（`MixExtF32`），逐元素精确对齐 Netlib FP64 黄金参考。
   - `alpha == 1.0 && beta == 1.0` 时不存在缩放顺序引起的中间溢出差异，零开销直走特化快路径。

##### 3.2.2.2 Ascend C（arch22）实现流程图

```mermaid
flowchart TD
    S0["aclblasSsyrkx(handle, uplo, trans, n, k, ...)"] --> S1["Host 参数校验 (空句柄/INVALID_ENUM/INVALID_VALUE) & Host/Device 标量读取"]
    S1 --> S2{"n == 0?"}
    S2 -- 是 --> S3["直接返回 SUCCESS"]
    S2 -- 否 --> S4{"k == 0 || alpha == 0?"}
    S4 -- 是 --> S5{"beta == 1?"}
    S5 -- 是 --> S3
    S5 -- 否 --> S6["AIV 纯缩放: 仅更新 uplo 三角, 零工作区"]
    S4 -- 否 --> S7{"规模分流"}
    S7 -- "n <= 128 && k <= 64" --> S8["路径 1: 纯 AIV 直算 ssyrkx_direct_n/t (零工作区, 含极值回退)"]
    S7 -- "128 < n <= 2304 && k <= 64" --> S9["路径 2: 单 Kernel 1:2 MIX 融合 (20 AIC + 40 AIV)"]
    S7 -- "n > 2304 || k > 64" --> S10["路径 3: [可选 AIV transpose_ab] -> 三角分块 AIC Matmul(FP32, 无HF32) -> AIV Combine(含极值回退)"]

    subgraph MIX["路径 2: MIX 1:2 融合流水 (ssyrkx_mix_*_fast / general)"]
        M1["IS_TRANS: 40 AIV Phase-0 Gather 转置 -> aT/bT (LOWER 含 aShift 512B 对齐)"]
        M2["两级硬件同步: AIV CrossCoreSetFlag<2>(7) -> AIC Wait(7) + AIC mode-0 Barrier(6)"]
        M3["AIC: Nd2Nz -> LoadData3D -> 双缓冲 L0B/L0C Mmad(64x256) -> Fixpipe 写非2幂 Ring 槽位"]
        M4["AIC 选择性 256 行早唤醒 CrossCoreSetFlag<2>(4) & Chunk 完成标志(ci)"]
        M5["AIV: 跨 Chunk slotToggle 乒乓 10 列双缓冲 Add + 单发 64 步长 Select 角块写回 C_uplo"]
        M1 --> M2 --> M3 --> M4 --> M5
    end
    S9 --> M1
```

##### 3.2.2.3 Ascend C（arch22）与 arch35 / Baseline 流程图的差异点和原因

```mermaid
flowchart LR
    B1["arch35 / Baseline: 全规模统一两段式<br/>全矩阵 temp(4*n^2) + 分离 GEMM/Combine"]
    A1["arch22 优化方案: 四路径自适应分流<br/>小核直算 + 中等薄K 1:2 MIX + 大矩阵三角GEMM"]
    B1 -- "差异 1: 极小形状消除多核发射与GM往返" --> A1
    B1 -- "差异 2: 中等薄K(128<n<=2304,k<=64)<br/>单Kernel MIX + 15MB非2幂L2驻留Ring<br/>+ 双缓冲L0C + 256行早唤醒" --> A1
    B1 -- "差异 3: trans=T/C 窄k(k<8)<br/>AIV Phase-0 Gather转置 + aShift 512B对齐<br/>规避Nd2Nz 84us DMA悬崖" --> A1
    B1 -- "差异 4: 4路零分支模板特化快核<br/>+ 通用核极值检测与扩展指数回退<br/>兼顾峰值性能与极端数值精度" --> A1
```

| 差异点 | arch35 / Baseline | arch22 实际设计 | 设计原因与收益 |
|--------|-------------------|-----------------|----------------|
| 1. 架构路径分流 | 统一走 GEMM + Combine | 4 路径按 `(n, k)` 自动分流（纯缩放 / Direct AIV / 1:2 MIX / 三角 GEMM+Combine） | 覆盖极小、薄 K、超大矩阵三类不同瓶颈区间，单路径无法同时达标 |
| 2. 中等薄 K 融合 | 两 kernel 分离，全 `n×n` 工作区落 HBM | 单 kernel 1:2 AIC+AIV MIX，3 槽非 2 幂 L2 驻留环状区（`1152` 步长）+ 512 B 核间 L2 错峰 + `UPPER`/`LOWER` 镜像角块在前、`denseRingCopy` 1152 行矩形在尾 + 选择性 256 行早唤醒 + 独立 `V_MTE2` 等前 `C` 预取 + 跨 chunk `slotToggle` | 将 `2220×6` 耗时从分离方案 ~40+ µs 降至 18.27~19.90 µs，所有 6 组 `(uplo, trans)` 全面达到 A100 0.828x~0.889x（开启默认硬件 PMU 亦 6/6 全量达标） |
| 3. `trans=T/C` 窄 K 搬运 | 直接由 Cube 读取 | MIX 核内 Phase-0 40-AIV 并行 Gather 转置 + 两级硬件 `CrossCore` 同步；`LOWER` 增加 `aShift` 使 chunk-2 512 B 对齐；大矩阵窄 K 走独立 `transpose_ab` | 规避 Atlas A2 `Nd2Nz` 在 `dValue < 8` 时的 84 µs DMA 性能悬崖，并使 `LOWER+T/C` 与 `UPPER+T/C` 耗时对齐 |
| 4. 对角角块非 `uplo` 保护 | 逐列拷贝或条件回写 | 快路径使用 64-float 步长单次 2D `DataCopyPad` + `uint64_t` 位掩码 + 单发 `Select` 写回 | 逐位保留非 `uplo` 与 `ldc` padding（`preservedViolations = 0`），同时大幅降低 AIV 标量与搬运开销 |
| 5. 错误码、长 K 截断与极值精度 | `INVALID_VALUE`；标准 FP32 | 非法枚举返回 `ACLBLAS_STATUS_INVALID_ENUM`；`SetHF32Mode(DISABLE)` + `k%16∈[1,8]` L1 零初始化；长 K（`n<=512 && k>512`）核内 `innerStepK=64` 经 L2 IEEE 原子累加消除 L0C 截断漂移；极值回退采用纯 FP32 双浮扩展指数（`ExtF32` 48-bit 尾数 + `int32_t` 指数）规避 `±1e41` 抵消丢精度 | 满足任务书 §2.3/§2.5/§3.2 全部错误码、长 K 精度与极端数值精度要求，1008/1008 全量通过 |

### 3.3 支持硬件

- Atlas A2 训练/推理系列产品（`ascend910b` / `dav-c220`，实测设备：Atlas 910B3，20 AIC / 40 AIV）。
- Atlas A3 训练/推理系列产品（`ascend910_93` / `dav-c220`）。

### 3.4 算子约束限制

- 仅支持 `FLOAT32` 列主序输入/输出，不支持复数或 FP16/BF16（对应接口为其他 BLAS 入口）。
- `A`、`B`、`C` 须位于 Device 内存；`alpha`、`beta` 支持 Host 或 Device 指针（两者须同侧）。
- 大规模路径总工作区超过 `ACLBLAS_MAX_WORKSPACE_SIZE`（2 GiB）时返回 `ACLBLAS_STATUS_ALLOC_FAILED`。

---

## 四、特性交叉分析

| 维度 | 覆盖范围 | 边界与交叉保护 |
|------|----------|----------------|
| `uplo × trans` | `{UPPER, LOWER} × {N, T, C}` 全部 6 组合 | 实数域 `C == T`；非 `uplo` 区域与 `ldc` padding 列填充哨兵并 `memcmp == 0` 精确校验 |
| `n × k` 规模 | 0, 1, 2, 3, 5, 7, 16, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 511, 512, 1023, 1024, 1868, 2047, 2048, 2220, 4095, 4096, 8192 | 覆盖非对齐、边界跃迁（128↔129、64↔65、2304↔2305）、窄 `k`（`k%16∈[1,8]`）与超大 `k=8192` |
| `alpha × beta` | `0`, `1`, `-1`, `0.5`, `2`, `±1e4`, 极小/极大及随机值 | `alpha=0` 不读 `A/B`（含 NaN）；`beta=0` 不读 `C_uplo`（含 NaN）；极值自动触发 `MixExtF32` 回退 |
| `lda / ldb / ldc` | 紧凑值与 `+1/+8/+64` padding | 全部搬运指令支持非 32B 对齐 leading dimension |
| 负向用例 | 空句柄、非法 `uplo`/`trans`、负 `n`/`k`、过小 `lda`/`ldb`/`ldc`、空指针 | 全部精确匹配预期错误码 |

---

## 五、可维可测分析

### 5.1 精度标准与性能标准

- **精度标准（任务书 §3.2）**：
  - 黄金参考：FP64 扩宽计算后舍入 FP32。
  - 混合容差：`atol = rtol = 2^-13`（`1.2207e-4`），`matched_ratio >= 0.99`，单点最大绝对误差 `<= max(1e-2, 32 * ULP(|golden|))`，非有限值精确匹配，非 `uplo` 三角与 `ldc` padding 列逐位不变（`preservedViolations = 0`）。
  - 覆盖范围：1000 条 CSV 精度用例（12 `TC_L0` + 961 `TC_PW` + 27 `TC_ED`）+ 8 条独立 `TEST_F` 契约单测。
- **性能标准（任务书 §3.3）**：
  - 正式判据：200 条 `TC_PF_*` 用例（覆盖 35 个唯一 `(n, k)` 形状，跨极小/小/中/大/超大五档），warmup 5 次后有效采样 10 次取算术平均，要求每条用例 NPU kernel `Task Duration(us)` 与 NVIDIA A100 `gpu_baseline.csv` 之比 `ratio = gpu_us / npu_us >= 0.8`（即 `npu_us <= 1.25 * gpu_us`）。
  - 交叉验证：同时采集 GTest `aclrtEvent` 端到端 `[PERF] avg_us` 及代表形状 `msprof op` 结果。
- **内存标准（任务书 §3.4）**：本任务书明确标注「不涉及」，工作区分配仍通过安全溢出检查与 2 GiB 上限保护。

### 5.2 实测结果摘要

- **验证环境**：
  - 硬件：Atlas 800T A2（昇腾 910B3，20 AIC / 40 AIV，1800 MHz，64 GiB HBM；实例 `DevEnvC_wzPYs`；精度使用 NPU 5，性能使用 NPU 2）。
  - 软件：Ubuntu 20.04.5 LTS（aarch64，`5.10.0-182.0.0.95.r2673_211.hce2.aarch64`）、CANN 9.0.0（`/home/developer/Ascend/cann-9.0.0`）、BiSheng `clang 15.0.5`、`g++ 9.4.0`、`npu-smi 25.5.0`。
  - 代码基线与构建指纹：`ops-blas` 基线提交 `ed1914b387e59d2ff21941b990f0ddda80f98d6f` + `arch22` 完整实现；实测产物 `build/libops_blas.so` SHA256 为 `32c9c19936699c6a33690c518519da23d0c3194b711b8b00c9f42c521fbd1892`，测试二进制 `ssyrkx_test` SHA256 为 `63d59ff3711297babfb6761f01da0e0b8c494d5a8cbeeec55ad20c2eb2f71660`。
- **全量精度实测（NPU 5）**：
  - 1000 条 CSV 精度用例（12 `TC_L0` + 961 `TC_PW` + 27 `TC_ED`）+ 8 条独立 `TEST_F` 契约单测（含空句柄、非法枚举、Host 标量、`beta=0`/`alpha=0` NaN 屏蔽、`cblas_sgemm` 交叉比对、`OP_C == OP_T` 实数等价与非对称 `A != B`、`n=0`/`k=0` 空指针契约），共计 **1008 / 1008 全部 PASS（100%）**，0 失败，0 跳过，非 `uplo` / padding 越界数 `preservedViolations = 0`。
  - 典型难点用例：`TC_PW_079`（`RANDOM_GAUSS_1E3 × RANDOM_EXTREME` 极值抵消）通过 48-bit 双浮扩展指数回退达到 `maxAbsErr = 0.0000e+00`、`nonFinite = 2139/2139`；长 K 用例 `TC_PW_119/289/483/680/708/733/736/762/792/819/821` 经核内 `innerStepK = 64` 切分全部以 `3~8×` 余量通过。
- **全量性能实测（NPU 2，正式 kernel-to-kernel 口径）**：
  - 采集方式：`BLAS_DEVICE_ID=2 msprof --ai-core=off --application=".../ssyrkx_test --gtest_filter=*TC_PF_*"`（无硬件 PMU 采样开销，直接提取 `op_summary` 中 NPU kernel `Task Duration(us)`，按每条用例 warmup 5 次 + 10 次有效采样算术平均，逐条对比 NVIDIA A100 `cublasSsyrkx` `gpu_baseline.csv`）。
  - 总体结果：**200 / 200 全部 PASS（100%，单条均 `>= 0.8x`）**；倍率分布：`min = 0.8277x`、`median = 1.6171x`、`mean = 2.5126x`、`max = 14.2021x`。
  - 最严苛边界用例（6 组 `2220×6` 薄 K）：`TC_PF_047 (U T) = 19.842 µs (0.8277x)`、`TC_PF_080 (U C) = 19.895 µs (0.8301x)`、`TC_PF_146 (L T) = 19.520 µs (0.8411x)`、`TC_PF_014 (U N) = 18.992 µs (0.8553x)`、`TC_PF_179 (L C) = 19.153 µs (0.8601x)`、`TC_PF_113 (L N) = 18.272 µs (0.8893x)`，全部具备充裕余量（在开启默认硬件 PMU 的 `msprof` 下 6 组亦全部达标 `0.813x~0.868x`）；长 K 与大矩阵用例 `512×8192` 达 `8.89x~9.83x`、`8192×8192` 达 `3.38x`。
  - 交叉验证：同步采集了 200 条 GTest `aclrtEvent` 端到端 `[PERF] avg_us` 以及代表性形状（`TC_PF_001` / `TC_PF_014` / `TC_PF_199`）的 `msprof op` 采样结果用于核对。
- **内存指标**：任务书 §3.4 明确标注「不涉及」，工作区上限与整数溢出保护已静态与运行时校验。

### 5.3 兼容性分析

- 接口与 `include/cann_ops_blas.h` 完全一致，不影响 `arch35`（Ascend 950）现有实现与 `aclblasCsyrkx`。
- `arch22` 与 `arch35` 在非法枚举错误码上的口径差异已在 `blas/syrkx/README.md` 显式说明，确保调用方与验收方可查阅无歧义。
