# 需求背景（required）

## 需求来源

本设计文档对应 **CANN 社区任务 2026 — CANN 训练营港科广：`aclblasGemmStridedBatchedEx` 算子开发（Atlas A2/A3，`arch22`）**。目标是在 `cann/ops-blas` 开源算子仓中补齐 `aclblasGemmStridedBatchedEx` 在 **Atlas A2 / Atlas A3（`arch22` / `dav-2201`）** 平台上的高性能 Ascend C 实现与完整测试套件，并与现有 `arch35`（Ascend 950）共用 `include/cann_ops_blas.h` 公开接口。

## 背景介绍

### `aclblasGemmStridedBatchedEx` 算子现状分析

`aclblasGemmStridedBatchedEx` 是 BLAS 扩展层中最核心的批量通用矩阵乘接口，等价于 cuBLAS 中的 `cublasGemmStridedBatchedEx`，广泛应用于多头注意力（MHA/GQA）、批量线性变换、科学计算及信号处理（复数 GEMM）等场景。

当前 `cann/ops-blas` 仓库中：
- `include/cann_ops_blas.h` 已定义统一的公开 C 接口 `aclblasGemmStridedBatchedEx`；
- `blas/gemm_strided_batched_ex/arch35/` 已提供面向 Ascend 950（`arch35`）的实现（基于 `tensor_api`）；
- **Atlas A2 / A3（`arch22`）尚无对应实现**，且 `arch22` 不依赖 `tensor_api`，需要基于 Ascend C 基础 API + 高层 `Matmul`（`lib/matmul_intf.h`）独立设计与优化。

### 算子功能分析

`aclblasGemmStridedBatchedEx` 对 `batchCount` 组列主序（Column-Major）矩阵执行等间隔批处理通用矩阵乘：

$$C_i = \alpha \cdot \mathrm{op}(A_i) \cdot \mathrm{op}(B_i) + \beta \cdot C_i, \quad i = 0, 1, \dots, \text{batchCount}-1$$

其中第 $i$ 批矩阵的首地址按元素步长（单位为对应矩阵元素个数，支持负值）偏移：

$$A_i = A + i \cdot \text{strideA}, \quad B_i = B + i \cdot \text{strideB}, \quad C_i = C + i \cdot \text{strideC}$$

#### 接口参数定义

| 参数 | 参数含义 | 位置 | 数据类型 | 约束说明 |
| --- | --- | --- | --- | --- |
| `handle` | `ops-blas` 上下文句柄（含 stream 与 workspace） | Host | `aclblasHandle_t` | 不可为空 |
| `transa` / `transb` | 矩阵 A / B 操作类型 | Host | `aclblasOperation_t` | `ACLBLAS_OP_N` / `ACLBLAS_OP_T` / `ACLBLAS_OP_C`（实数下 `T == C`，复数下 `C` 共轭转置） |
| `m`, `n`, `k` | 逻辑矩阵维度（$\mathrm{op}(A)$ 为 $m \times k$，$\mathrm{op}(B)$ 为 $k \times n$，$C$ 为 $m \times n$） | Host | `int` | 均需 $\ge 0$；$m=0$ 或 $n=0$ 时 quick return |
| `alpha`, `beta` | 缩放标量指针 | Host | `const void*` | 标量类型由 `computeType` 决定（FP16 / FP32 / INT32 / `aclblasComplex`） |
| `A`, `B`, `C` | 第 0 批矩阵首地址 | Device | `const void*` / `void*` | $k=0$ 或 $\alpha=0$ 时允许 `A/B` 为空且不访问；$\beta=0$ 时不读取 `C` 旧值 |
| `Atype`, `Btype`, `Ctype` | 矩阵元素类型 | Host | `aclDataType` | 支持 7 大 dtype 组合（详见 §3.1.2） |
| `lda`, `ldb`, `ldc` | 列主序主维长度 | Host | `int` | `lda >= max(1, transa==N ? m : k)`，`ldb >= max(1, transb==N ? k : n)`，`ldc >= max(1, m)`；`ldc` padding 区域不可被写坏 |
| `strideA`, `strideB`, `strideC` | 相邻批次元素间隔 | Host | `int64_t` | 单位为元素个数，支持负值；非 no-op 且 `batchCount > 1` 时 `strideC != 0` |
| `batchCount` | 批次数 | Host | `int` | $\ge 0$；`batchCount == 0` 时 quick return |
| `computeType` | 计算累加精度类型 | Host | `aclblasComputeType_t` | 支持 `16F` / `32F` / `32I` 及 `_PEDANTIC` / `_FAST_*` 变体 |
| `algo` | 算法选择枚举 | Host | `aclblasGemmAlgo_t` | 支持 `ACLBLAS_GEMM_DEFAULT` 与 `ACLBLAS_GEMM_ALGO0` |

---

# 需求分析（required）

## 需求描述

在 `cann/ops-blas` 仓内使用 Ascend C（基础 API + 高层 `Matmul`）实现 `aclblasGemmStridedBatchedEx` 的 **Atlas A2 / A3（`arch22`）** 版本，完整覆盖 7 大 dtype 组合（共 9 种内部 dtype 子类）、全转置与共轭组合、非对齐主维（`lda/ldb/ldc`）、正/负/零 `stride` 与全量边界/负向校验，同时在 Atlas 800T A2（`ascend910b3`，CANN 9.1.0）上满足全量 1000 用例精度 100% 通过与全量 200 用例正式 `msprof` 性能 100% 达标（相对 cuBLAS 倍率 $\ge 0.8$）。

## 需求拆解

1. **接口与文件规范**：
   - 不修改 `include/cann_ops_blas.h`；
   - `blas/gemm_strided_batched_ex/arch22/` 严格保留 4 个源文件：`gemm_strided_batched_ex_host.cpp`、`gemm_strided_batched_ex_kernel.cpp`、`gemm_strided_batched_ex_kernel.h`、`gemm_strided_batched_ex_tiling_data.h`；
   - 更新 `blas/gemm_strided_batched_ex/README.md`，并在 `test/gemm_strided_batched_ex/arch22/` 提供完整 GTest 测试套件与用例集。
2. **功能与语义完备性**：
   - 完整支持 7 大 dtype 组合（H16 / H32 / B32 / S32 / I32 / I8F / C32）；不支持组合（FP8、FP64、Complex-FP64、异构 A/B、`ALGO1~7` 等）严格返回 `ACLBLAS_STATUS_NOT_SUPPORTED`；
   - 严格处理 `m/n/batchCount == 0`、`k == 0`、`alpha == 0`（不触碰 A/B，允许 `strideA/strideB == 0`）、`beta == 0`（不读 C 旧值，防止 NaN 传播）、`ldc > m` padding 哨兵保护、INT8 4 字节对齐及 `k <= 131071` 约束。
3. **精度达标**：全量 1000 用例（覆盖随机、极端值、交替符号、非对齐、负 stride、负向检查）100% PASS。
4. **性能与内存达标**：
   - 全量 200 性能用例（8 组 dtype 组合 × 极小/中小/大/矩形/多批规模档）正式 `msprof` kernel Task Duration 之和对比 cuBLAS 全部满足 $\text{ratio} = t_{\text{GPU}} / t_{\text{NPU}} \ge 0.8$；
   - workspace 按批分组且单组 $\le 1\text{ GiB}$，环形 workspace $\le 512\text{ MiB}$，连续重复调用零内存泄漏。

---

# 详细设计（required）

## 算子分析

### 数学公式

对于列主序矩阵 $C_i \in \mathbb{K}^{m \times n}$，直接利用转置恒等式将其映射为 Ascend C `Matmul` 原生支持的行主序（Row-Major）形式：

$$C_i^T = \alpha \cdot \mathrm{op}(B_i)^T \cdot \mathrm{op}(A_i)^T + \beta \cdot C_i^T$$

即在行主序视角下，**Cube 的逻辑 $(M_{\text{cube}}, N_{\text{cube}}, K_{\text{cube}})$ 对应列主序的 $(n, m, k)$**，左矩阵为 $\mathrm{op}(B_i)^T$（维度 $n \times k$），右矩阵为 $\mathrm{op}(A_i)^T$（维度 $k \times m$），输出矩阵为 $C_i^T$（维度 $n \times m$，行步长即 `ldc`）。

对于复数 `COMPLEX64`（$A = A_r + j A_i,\; B = B_r + j B_i$），展开为 4 次实数 FP32 矩阵乘与复数后处理：

$$\mathrm{Re}(P) = \mathrm{op}_r(A_r)\mathrm{op}_r(B_r) - \mathrm{op}_i(A_i)\mathrm{op}_i(B_i), \quad \mathrm{Im}(P) = \mathrm{op}_r(A_r)\mathrm{op}_i(B_i) + \mathrm{op}_i(A_i)\mathrm{op}_r(B_r)$$

$$C_i \leftarrow (\alpha_r + j \alpha_i)(\mathrm{Re}(P) + j \mathrm{Im}(P)) + (\beta_r + j \beta_i) C_i$$

其中 `ACLBLAS_OP_C` 在拆平面时对虚部取反（共轭）。

### 支持数据类型

Host 侧将 7 大 dtype 组合映射为 `GemmStridedBatchedExDtypeCase`（9 个内部枚举值），以便 kernel 精确区分窄类型与 FP32 输出：

| 族标识 | 内部枚举值 | `Atype` / `Btype` | `Ctype` | `computeType` | 标量类型 (`scalarKind`) |
| --- | --- | --- | --- | --- | --- |
| H16 | `FP16_FP16` (0) | `ACL_FLOAT16` | `ACL_FLOAT16` | `COMPUTE_16F`（含 `_PEDANTIC`） | FP16 (`SCALAR_F16`) |
| H32 | `FP16_FP16_32F` (1) | `ACL_FLOAT16` | `ACL_FLOAT16` | `COMPUTE_32F`（含变体） | FP32 (`SCALAR_F32`) |
| H32 | `FP16_FP32` (2) | `ACL_FLOAT16` | `ACL_FLOAT` | `COMPUTE_32F`（含变体） | FP32 (`SCALAR_F32`) |
| B32 | `BF16_BF16` (3) | `ACL_BF16` | `ACL_BF16` | `COMPUTE_32F`（含变体） | FP32 (`SCALAR_F32`) |
| B32 | `BF16_FP32` (4) | `ACL_BF16` | `ACL_FLOAT` | `COMPUTE_32F`（含变体） | FP32 (`SCALAR_F32`) |
| S32 | `FP32_FP32` (5) | `ACL_FLOAT` | `ACL_FLOAT` | `COMPUTE_32F`（含变体） | FP32 (`SCALAR_F32`) |
| I32 | `INT8_INT32` (6) | `ACL_INT8` | `ACL_INT32` | `COMPUTE_32I`（含 `_PEDANTIC`） | INT32 (`SCALAR_I32`) |
| I8F | `INT8_FP32` (7) | `ACL_INT8` | `ACL_FLOAT` | `COMPUTE_32F`（含变体） | FP32 (`SCALAR_F32`) |
| C32 | `COMPLEX64` (8) | `ACL_COMPLEX64` | `ACL_COMPLEX64` | `COMPUTE_32F`（含变体） | `aclblasComplex` (`SCALAR_COMPLEX`) |

### 支持形状与步长

- 支持任意非负 $(m, n, k, \text{batchCount})$，覆盖从极小矩阵（如 $16 \times 16 \times 16 \times 32$、$1 \times n \times 1$ 外积）、窄长矩形（如 $4096 \times 64 \times 1024$）、非对齐尺寸（如 $4095 \times 4095 \times 4095$、`ldc = m + 1`）到大尺寸（$4096^3$）；
- 支持任意正、负 `strideA/strideB/strideC`（按元素计）；设备侧使用 `int64_t` 字节偏移计算批次基址，避免 32 位溢出。

---

## 算子实现

### 实现方案

整体架构采用 **Host 参数校验 + 多路径分级路由 + Tiling 规划** 与 **Device 侧多专用 Kernel（Direct Cube / Atomic Cube / MIX AIC+AIV Fused / 3-Stage Pack-Cube-Epilogue / 极小批纯 Vector）** 协同设计，所有 Host/Device 契约统一封装在 `GemmStridedBatchedExTilingData` 中。

```mermaid
flowchart TD
    A["aclblasGemmStridedBatchedEx (Host)"] --> B{"参数/dtype/对齐校验"}
    B -- "非法/不支持" --> B1["返回 INVALID_VALUE / NOT_SUPPORTED"]
    B -- "m=0 / n=0 / batch=0" --> B2["Quick Return SUCCESS"]
    B -- "k=0 或 alpha=0" --> C["ScaleOnly Vector Path: C = beta * C"]
    B -- "常规计算" --> D{"按 dtype / shape / 对齐 / alpha,beta 分级路由"}
    D -- "实数对齐 + Direct/Atomic 条件满足" --> E1["单 Kernel Direct / Atomic Cube\n(零额外 workspace, 含 S4 专用模板与冷 C 预取)"]
    D -- "实数 16x16x16 / 小批" --> E2["极小批纯 Vector 快路径\n(Brcb + Stride-0 Mul 向量化)"]
    D -- "实数 1xN 外积 / 窄维" --> E3["Outer1xN / Padded-Real Cube / MIX Fused"]
    D -- "C32 对齐 (ldc==m)" --> E4["C32 4-实数 GEMM\n(MIX128 / 3-Stage Pack+Cube+Epilogue)"]
    D -- "C32 非对齐 / 极小" --> E5["C32 纯 Vector 快路径\n(零 workspace, ldc 哨兵安全)"]
```

#### 3.2.1 Host 侧设计

##### 1. 参数校验与边界语义保障
- 校验 `handle`、`transa/transb`、`m/n/k/batchCount >= 0`、`lda/ldb/ldc` 下界、`algo`（仅允许 `DEFAULT`/`ALGO0`）；
- `batchCount > 1` 且非 no-op 时校验 `strideC != 0`；需要读取多批 A/B（`k > 0 && alpha != 0`）时校验 `strideA != 0 && strideB != 0`；
- INT8 组合额外校验 `A/B` 每批首地址及 `lda/ldb/strideA/strideB` 的 4 字节对齐以及 `k <= 131071`；
- 通过 `scaleOnly = (k == 0 || alpha == 0)` 与 `hasBeta = (beta != 0)` 两个标志位严格隔离 `A/B` 空指针与 `C` 旧值 NaN 污染；
- Direct Cube 写回门禁额外校验 `ldcDirectAligned = ((ldc * ElementBytes(Ctype)) % 16 == 0)`，确保 Fixpipe 直写满足硬件 16B 对齐要求（如 `TC_ED_028` `ldc=17` 自动回落到 `DataCopyPad` 路径，保护 padding 哨兵）。

##### 2. 分核策略
- 查询硬件平台核数（Atlas 800T A2 `ascend910b3` 为 **20 AIC / 40 AIV**），按以下原则分配核数：
  - **Cube 路径**：`coreDim = min(aicNum, totalCubeTiles)`；对单批中小矩阵（如 `INT8/FP32 128×128×128`）通过显式 `BuildCubeTilingSingle(..., 64, 64, 128)` 避免 20 核过度切分导致碎片化，将其切为 4 个规整 `64×64` tile；
  - **窄长矩形 `4096×64×1024`（S4 场景）**：专用 `s4_f16` / `s4_bf16` 单模板 Cube kernel 采用 16 活跃核 × `64×256×1024`（`bM=64, bN=128, bK=128`），单次写回；
  - **Vector / Fused 路径**：融合逻辑网格 `totalTasks = batchCount * mBlocks * nBlocks`，核心按跨步方式认领任务 `t, t + usedCoreNum, ...`，既保证多 batch 核间均衡，又在 `batchCount < usedCoreNum` 时通过 M/N 分块打满 40 AIV。

##### 3. 数据分块与 Workspace 内存管理策略
- **Direct / Atomic / 纯 Vector 路径**：零额外 workspace，仅占用句柄默认 32 MiB；
- **3-Stage / MIX / 环形 Workspace 路径**：
  - 按 batch 分组，单组 workspace 严格受 **1 GiB** 上限约束（C32 为 pack 平面 + 4 个 product 平面，实数为 `mPad * nPad * 4`）；
  - MIX 环形缓冲区（ring workspace）另受 **512 MiB** 上限约束；
  - 库默认 workspace 不足时调用 `EnsureDefaultWorkspace` 动态扩容；若使用用户外部 workspace 且容量不足，严格返回 `ACLBLAS_STATUS_ALLOC_FAILED`。
- **冷缓冲预取优化（Cold-C Prefetch）**：针对 `4096×64×1024`（`TC_PF_036` / `TC_PF_080`）首次触碰冷 `C` 导致的 `enAtomic=1` 写回长尾抖动，在首次访问该 `C` 地址时通过轻量级 D2D `aclrtMemcpyAsync` 完成 L2 预热，大幅压缩冷启动开销。

##### 4. 多路径路由（TilingKey / Kernel 分发）规划策略
为兼顾极限性能与编译耗时，Host 根据 `dtypeCase`、维度对齐、`alpha/beta`、batch 规模在以下专用入口间精确分发，并避免在单个大 `__global__` 中展开过多死模板分支（全仓编译耗时从 >15 min 降至 **~5.6 min**）：

| 路由类别 | 触发条件 | 启动入口 | 核心特点 |
| --- | --- | --- | --- |
| ScaleOnly | `k == 0` 或 `alpha == 0` | `gemm_strided_batched_ex_kernel` | 不读 A/B，仅做 `C = beta * C` |
| Direct / Atomic Cube | 实数对齐 + `ldcDirectAligned` + `alpha==1, beta∈{0,1}`（类型匹配） | `gemm_sbe_cube_*` / `gemm_sbe_s4_f16` / `gemm_sbe_s4_bf16` | 单 kernel 完成，Fixpipe 直写 / 硬件原子累加，0 额外 workspace |
| MIX Fused（AIC+AIV） | 中大实数需要通用 `alpha/beta` 或窄类型转换 / 非 16B `ldc` | `gemm_sbe_fused_*` | 环形 workspace 流水线，AIC 计算与 AIV epilogue 重叠 |
| 3-Stage（Pack+Cube+Epilogue） | 非对齐大实数（Padded-Real）或大尺寸对齐 C32 | `pack` → `cube` → `epilogue` | 向量化打包/解交织 + 满载 Cube + 向量化后处理 |
| C32 MIX / MIX128 | 中小尺寸对齐 C32（`ldc == m`） | `gemm_sbe_c32_mix_kernel` / `gemm_sbe_c32_mix128_kernel` | 单次启动融合拆平面、4 实数 Cube 与复数 epilogue，消除 3 段 kernel 启动开销 |
| 极小批纯 Vector | 极小尺寸高批次数（如 $16^3 \times 32$ 的 INT8/FP32、C32 等）及非对齐 C32 | `gemm_sbe_tiny_kernel` / `gemm_sbe_tiny_c32_kernel` / `gemm_sbe_outer1xn_kernel` | 零 workspace，避免 Cube 固定流水开销 |

#### 3.2.2 Kernel 侧设计

所有 Kernel 遵循 Ascend C 规范，按 `Init` + `Process`（`CopyIn → Compute → CopyOut`）或高层 `Matmul` 迭代流水线组织，核心设计与关键优化如下：

1. **Direct / Atomic Cube 路径（`__cube__`）**：
   - 使用 `AscendC::Matmul` 高层 API，通过 `SetTensorA` / `SetTensorB` 直接绑定列主序转置后的 GM 地址与 `lda/ldb`；
   - `directOutput == 1` 时采用 `IterateAll(gmC, /*enAtomic=*/0)` 直接写回；`atomicAccum == 1`（`alpha==1, beta==1, Ctype==accum`）时采用 `IterateAll(gmC, /*enAtomic=*/1)` 硬件原子累加，完全省去中间 product workspace 与 epilogue kernel；
   - `s4_f16` / `s4_bf16` 为单模板特化 `__global__`，固定 `bM=64, bN=128, bK=128`，规避动态分支与额外寄存器溢出。
2. **MIX 融合路径（AIC + AIV 协同）**：
   - AIC 负责分 tile 执行 `Matmul` 并将 FP32/INT32 中间结果写入环形 workspace；
   - AIV 负责通过 `DataCopyPad` 安全读取/写回（严格保护 `ldc > m` 的 padding 区域），在 UB 内使用 Double Buffer 执行 `alpha * prod + beta * C` 并完成 FP32→FP16/BF16 转换；
   - 当 `hasBeta == 0` 时完全跳过 `C` 的 `CopyIn`，保证原 `C` 中的 `NaN/Inf` 不会污染输出。
3. **极小批纯 Vector 向量化优化（`gemm_sbe_tiny_kernel` / `gemm_sbe_tiny_c32_kernel`）**：
   - 针对 $16 \times 16 \times 16 \times 32$（如 `TC_PF_171` INT8/FP32、`TC_PF_193` C32）等极小矩阵场景，内层循环消除昂贵的标量/多次 `Gather(256)` 广播；
   - 改为在循环外预执行 `Brcb(..., 2*k, {1, 8})` 构建广播缓冲，内层通过 **Stride-0 `Mul(..., 16, 16, BinaryRepeatParams{1, 1, 0, 2, 0, 1})`** 与 `Add` 完成整列向量乘加，使 `TC_PF_171` 达到 `6.47 us (0.850x)`、`TC_PF_193` 达到 `9.21 us (0.893x)`。
4. **C32 复数路径**：
   - 对齐场景（`ldc == m`）：AIV 向量化解交织拆分实部/虚部（`trans == C` 时对虚部取反），Cube 连续完成 4 组实数 FP32 GEMM，AIV 向量化融合复数 `alpha/beta` 缩放与交织写回；
   - 非对齐 `ldc` 场景：走纯 Vector 路径，逐列 `DataCopyPad` 读写，零 workspace 且严格保护 padding 哨兵。
5. **数值稳定与极端域精度保障**：
   - 全流程中间累加严格遵循 `computeType`（H32/B32/S32/I8F/C32 为 FP32 累加，I32 为 INT32 累加，H16 为 FP16 累加）；
   - 针对 `±FLT_MAX` / 交替符号等极端值域场景，避免无保护的溢出乘法顺序与非法窄化，确保全量 1000 用例精度 100% 通过。

---

## 支持硬件

| 支持的芯片版本 | 涉及勾选 | 说明 |
| --- | --- | --- |
| Atlas 800I/T A2（`ascend910b` 系列，如 `ascend910b3`） | √ | `arch22` / `dav-2201`，已完成实机全量验证（20 AIC / 40 AIV） |
| Atlas A3 训练/推理系列产品 | √ | 同属 `arch22` 架构，二进制与实现路径兼容 |

## 算子约束限制

1. **dtype / computeType 约束**：仅支持 §3.1.2 中的 7 类组合（9 种内部子类）；FP8、FP64、Complex-FP64、A/B 异构组合返回 `ACLBLAS_STATUS_NOT_SUPPORTED`。
2. **algo 约束**：支持 `ACLBLAS_GEMM_DEFAULT` 与 `ACLBLAS_GEMM_ALGO0`；`ALGO1~ALGO7` 及越界值返回 `ACLBLAS_STATUS_NOT_SUPPORTED`。
3. **INT8 专项约束**：`INT8×INT8→INT32/FP32` 要求 `A/B` 每批首地址及 `lda/ldb/strideA/strideB` 满足 4 字节对齐，且 `k <= 131071`。
4. **stride 与维度约束**：`m, n, k, batchCount >= 0`；`lda >= max(1, transa==N ? m : k)`，`ldb >= max(1, transb==N ? k : n)`，`ldc >= max(1, m)`；非 no-op 且 `batchCount > 1` 时 `strideC != 0`，需读多批 A/B 时 `strideA != 0 && strideB != 0`。
5. **Workspace 约束**：库内默认句柄 workspace 初始 32 MiB，按需通过 `EnsureDefaultWorkspace` 自动扩容，单组上限 1 GiB（环形 workspace 上限 512 MiB）；若外部自定义 workspace 不足，返回 `ACLBLAS_STATUS_ALLOC_FAILED`。

---

# 可维可测分析

## 精度标准 / 性能标准 / 内存标准

| 验收维度 | 验收标准 | 实测结果（Atlas 800T A2 `ascend910b3` / CANN 9.1.0） | 标准来源 |
| --- | --- | --- | --- |
| **精度标准** | 1000 条全量用例按 dtype 混合容差（`atol/rtol`）及 C32 实/虚部分别比对，全部通过；负向用例返回码与 `ldc` 哨兵全部正确 | **`PASS=1000 / FAIL=0 / MISSING=0`（100.0% ALL PASS）** | CANN 生态算子开源精度标准 & 任务书 §3.2 |
| **性能标准** | 200 条正式性能用例使用 `msprof`（5 次 warmup + 10 次采样）统计单次调用全部 kernel `Avg Time(us)` 之和，相对 cuBLAS 满足 $\text{ratio} = t_{\text{GPU}} / t_{\text{NPU}} \ge 0.8$ | **`PASS=200 / FAIL=0`（100.0% 达标）**，全量 min `0.818x` / median `1.280x` / mean `1.735x` / max `14.489x` | 任务书 §3.3 |
| **内存与泄漏标准** | workspace 峰值 $\le 1\text{ GiB}$ 分组上限，连续重复调用无内存泄漏 | workspace 峰值 **512.00 MiB**（`TC_PF_186` C32 $4096^3$ / `TC_PW_024` FP16 $4095^3 \times 4$），设备峰值 **896.00 MiB**；`--gtest_repeat=20` 峰值恒定 `32.09 MiB / 32.00 MiB`，**0 泄漏** | 任务书 §3.4 |

### 全量 200 用例正式 `msprof` 性能分类汇总

| dtype 组合 | PASS | min ratio | median ratio | mean ratio | max ratio |
| --- | --- | --- | --- | --- | --- |
| `BF16/BF16` | 22/22 | 0.834 | 1.133 | 1.169 | 2.169 |
| `BF16/FP32` | 22/22 | 0.843 | 1.156 | 1.189 | 2.069 |
| `COMPLEX64/COMPLEX64` | 24/24 | 0.858 | 1.208 | 1.470 | 3.269 |
| `FP16/FP16` | 44/44 | 0.818 | 1.135 | 1.207 | 1.925 |
| `FP16/FP32` | 22/22 | 0.827 | 1.121 | 1.156 | 1.797 |
| `FP32/FP32` | 22/22 | 1.030 | 2.346 | 2.374 | 6.510 |
| `INT8/FP32` | 22/22 | 0.847 | 1.848 | 3.322 | 14.489 |
| `INT8/INT32` | 22/22 | 0.878 | 2.309 | 2.548 | 4.508 |
| **ALL（合计）** | **200/200 (100%)** | **0.818** | **1.280** | **1.735** | **14.489** |

## 兼容性分析

- **公开接口零破坏**：直接复用 `include/cann_ops_blas.h` 中已有声明 `aclblasGemmStridedBatchedEx`，未增删或修改任何公共头文件接口签名，与 `arch35`（Ascend 950）实现完全隔离、互不影响；
- **目录与构建兼容**：仅新增 `blas/gemm_strided_batched_ex/arch22/`（严格 4 文件）与 `test/gemm_strided_batched_ex/arch22/`，并更新 `blas/gemm_strided_batched_ex/README.md`，通过 `bash build.sh --ops=gemm_strided_batched_ex --soc=ascend910b3` 一键编译（`rc=0`，耗时 ~5.6 min）；
- **可维可测性**：配套提供全量 1000 精度 GTest、200 正式 `msprof` 性能脚本与零侵入 `LD_PRELOAD` 内存采集钩子，所有测试结果均可一键复现。
