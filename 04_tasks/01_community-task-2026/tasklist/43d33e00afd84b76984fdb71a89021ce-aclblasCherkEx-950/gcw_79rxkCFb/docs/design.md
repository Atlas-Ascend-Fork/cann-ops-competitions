# `aclblasCherkEx` 算子设计文档（Ascend 950PR / `arch35`）

## 1. 概述与接口规格

### 1.1 功能定义

`aclblasCherkEx` 在 Ascend 950PR（`arch35` / `dav-3510`）上实现列主序单精度复数 Hermitian 秩-$k$ 更新（对标 cuBLAS `cublasCherkEx`）：

$$C = \alpha \cdot \operatorname{op}(A)\operatorname{op}(A)^H + \beta \cdot C, \quad \operatorname{op}(A) = \begin{cases} A & (\text{ACLBLAS\_OP\_N},\ A \in \mathbb{C}^{n \times k}) \\ A^H & (\text{ACLBLAS\_OP\_C},\ A \in \mathbb{C}^{k \times n}) \end{cases}$$

- 仅读写 `uplo`（`ACLBLAS_UPPER` / `ACLBLAS_LOWER`）指定的三角区域（含对角线）；非目标三角与 `ldc` 填充区保持按位不变。
- `C` 为 Hermitian 矩阵（`ACL_COMPLEX64`），计算后对角元素虚部强制清零；输入对角虚部被忽略。
- `alpha`、`beta` 为实数 FP32 标量，自动探测 Host / Device 指针位置。
- `Atype` 支持 `ACL_COMPLEX64`（8 字节/元素）与 `ACL_INT8`（交错 2 字节 `(int8 real, int8 imag)`，新增 `aclblasComplex8I`，对应 cuBLAS `CUDA_C_8I`）；`Ctype` 固定为 `ACL_COMPLEX64`。

### 1.2 公共接口与文件布局

声明于 `include/cann_ops_blas.h`（类型 `aclblasComplex8I` 定义于 `include/cann_ops_blas_common.h`）：

```cpp
aclblasStatus_t aclblasCherkEx(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans,
    int n, int k, const float* alpha, const void* A, aclDataType Atype, int lda,
    const float* beta, aclblasComplex* C, aclDataType Ctype, int ldc);
```

仓内文件布局（完全自包含于 `blas/herk/arch35/` 与 `test/herk/cherk_ex/arch35/`，零侵入 `blas/CMakeLists.txt` 与 `blas/gemm/`）：

| 文件路径 | 职责 |
| --- | --- |
| `include/cann_ops_blas_common.h` | 新增 `aclblasComplex8I` 交错 complex-int8 结构定义 |
| `include/cann_ops_blas.h` | 声明 `aclblasCherkEx` |
| `cmake/asc_devkit_version.cmake` | `CHERK` 条目注册 `cherk_ex` 依赖 `asc-devkit >= 9.1` |
| `blas/herk/arch35/cherk_ex_tiling_data.h` | Tiling 结构（AIV/SIMT 与 Cube/MIX 两套紧凑结构）与片上硬件预算常量 |
| `blas/herk/arch35/cherk_ex_kernel.h` | 全部 8 个设备核启动封装声明 |
| `blas/herk/arch35/cherk_ex_host.cpp` | 严格参数校验序、标量自动探测、6 路径自适应调度器与 workspace 管理 |
| `blas/herk/arch35/cherk_ex_kernel.cpp` | Scale、SmallDirect、SmallWarp（8/16/32-lane）、SmallVec（UB-SIMD）、Pack 4M/3M、Split-K Combine 核 |
| `blas/herk/arch35/cherk_ex_cube_kernel.cpp` | 片上融合 4M (`MIX_AIC_1_2`)、片上融合 3M (`MIX_AIC_1_2`)、Split-K 4M (`AIC_ONLY`) Cube 核 |
| `blas/herk/README.md` | 算子说明、约束与精度标准文档 |
| `test/herk/cherk_ex/{CMakeLists.txt,README.md,arch35/cherk_ex_test.cpp,arch35/cherk_ex_test.csv}` | 1200 条 CSV 驱动 + 4 项扩展单测 GTest 工程 |

### 1.3 参数校验序与边界语义

严格遵循任务书 §2.5 校验顺序：
1. `handle == nullptr` → `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`
2. `n < 0` → `ACLBLAS_STATUS_INVALID_VALUE`
3. `k < 0` → `ACLBLAS_STATUS_INVALID_VALUE`
4. `uplo ∉ {UPPER, LOWER}` → `ACLBLAS_STATUS_INVALID_ENUM`
5. `trans ∉ {OP_N, OP_C}`（含 `ACLBLAS_OP_T`）→ `ACLBLAS_STATUS_INVALID_ENUM`
6. `lda < max(1, trans == OP_N ? n : k)` → `ACLBLAS_STATUS_INVALID_VALUE`
7. `ldc < max(1, n)` → `ACLBLAS_STATUS_INVALID_VALUE`
8. `alpha == nullptr || beta == nullptr` → `ACLBLAS_STATUS_INVALID_VALUE`
9. `Atype ∉ {ACL_COMPLEX64, ACL_INT8} || Ctype != ACL_COMPLEX64` → `ACLBLAS_STATUS_NOT_SUPPORTED`
10. **`n == 0` 快返回** → `ACLBLAS_STATUS_SUCCESS`（不豁免第 2~9 项结构校验，不解引用 `A/C/alpha/beta`）
11. `C == nullptr` → `ACLBLAS_STATUS_INVALID_VALUE`
12. 自动探测并读取 `alpha`、`beta`
13. `k > 0 && alpha != 0 && A == nullptr` → `ACLBLAS_STATUS_INVALID_VALUE`
14. `(k == 0 || alpha == 0) && beta == 1` → 快返回 `ACLBLAS_STATUS_SUCCESS`（`C` 保持原值）
15. `beta == 0` 时所有计算路径严禁读取旧 `C`（彻底屏蔽旧 `C` 中 `NaN`/`Inf`）。

---

## 2. 硬件架构映射与多路径调度设计（Ascend 950PR / `dav-3510`）

Ascend 950PR 单芯片包含 28 个 AIC（Cube）核与 56 个 AIV（Vector/SIMT）核（1:2 比例），主频 1650 MHz，每 AIC 具备 512 KiB L1、64 KiB L0A/L0B、256 KiB L0C，支持 `FixpipeParamsC310<CO2Layout::ROW_MAJOR>`（`dualDstCtl = 1`）将 L0C 直接写回配对 2 个 AIV 的 256 KiB UB，**无需经过 GM 中间乘积平面**。

### 2.1 六路径自适应调度总览

```mermaid
flowchart TD
    Entry["aclblasCherkEx (validated)"] --> Q0{"n==0 or ((k==0||alpha==0)&&beta==1)?"}
    Q0 -- Yes --> P0["Path 0: Quick Return"]
    Q0 -- No --> Q1{"k==0 or alpha==0?"}
    Q1 -- Yes --> P1["Path 1: ScaleTriangleVf (AIV SIMT)"]
    Q1 -- No --> Q2C{"n in {16,24,32}, k<=32, OP_N, compact, beta==0, FP32?"}
    Q2C -- Yes --> P2C["Path 2C: SmallVecUb (UB-Cached SIMD, 1 col/AIV)"]
    Q2C -- No --> Q2B{"n<=32 and k<=128?"}
    Q2B -- Yes --> P2B["Path 2B: SmallWarpVf (8/16/32-lane SIMT, O(1) decode)"]
    Q2B -- No --> Q4{"ldc>16384 or (k>512 && n<=448 && triTiles<aicCores)?"}
    Q4 -- Yes --> P4["Path 4: Split-K 4M (Pack + AIC Split-K + AIV Combine)"]
    Q4 -- No --> Q3B{"n>=512 and k>=256 and BS>=64?"}
    Q3B -- Yes --> P3B["Path 3B: Fused On-Chip 3M (Pack3M + MIX_AIC_1_2, BS=64/128)"]
    Q3B -- No --> P3A["Path 3A: Fused On-Chip 4M (In-Kernel/Ext Pack + MIX_AIC_1_2, BS=32/64/128)"]
```

### 2.2 数学公式与列主序交换（ColMajorSwap）

令输入矩阵经 Pack 后统一记为实部 $R$ 与共轭符号吸收后的虚部 $I$（`OP_N` 时 $I = +A_i$，`OP_C` 时 $I = -A_i$，`ACL_INT8` 时直接精确提升至 FP32，无额外量化）。列主序矩阵 $C(r, c)$ 等价于行主序矩阵 $\text{Out}(\text{row}=c, \text{col}=r)$，使得 `left` 索引列 $c$、`right` 索引行 $r$：

- **精确 4M（Path 3A / Path 4）**：
  - $t_1 = R_c R_r^T,\ t_2 = I_c I_r^T,\ t_3 = I_c R_r^T,\ t_4 = R_c I_r^T$
  - $\operatorname{Re}(C) = t_1 + t_2,\ \operatorname{Im}(C) = t_4 - t_3$
  - L1 仅加载 4 平面 `(left_R, left_I, right_R, right_I)`，L0A/L0B 复用每份数据 2 次（1.0 MTE1/Mmad）。
- **片上融合 Gauss 3M（Path 3B，`n >= 512, k >= 256`）**：
  - 预打包 4 平面 $R, I, S = R + I, D = R - I$（单遍读取 `A`）。
  - 3 个实矩阵乘：$T_1 = R_c R_r^T,\ T_2 = I_c I_r^T,\ T_3 = D_c S_r^T = (R_c - I_c)(R_r + I_r)^T = T_1 - T_2 + (I_r R_c^T - R_r I_c^T)$
  - 合并：$\operatorname{Re}(C) = T_1 + T_2,\ \operatorname{Im}(C) = (T_3 - T_1) + T_2$
  - **Cube FLOPs 降低 25%（1.333× 理论加速）**，同时采用 **Pair-Pipelined L1/L0**（每 stage 仅 2 平面 L1、1 平面 L0A/L0B），使 `K_PANEL` 翻倍至 `256`、`K_INNER` 翻倍至 `64`（`BS=128`）/ `128`（`BS=64`），且单一扁平循环跨越 `T1 → T2 → T3` 消除产物间 L1/L0 流水气泡。
  - **非有限值安全回退**：在 AIV 合并 VF 中顺带检测 `(bits(im) & 0x7f800000) == 0x7f800000`（仅 2 条向量指令，对正常有限输入零回退开销），一旦检测到 `R±I` 溢出引起的非有限虚部，直接由 `(packedR, packedI)` 精确 4M 修复对应元素。

### 2.3 精度保障机制

1. **禁用 HF32**：所有 AIC Cube 核入口显式调用 `AscendC::SetHF32Mode(AscendC::HF32Mode::DISABLE)`，保持全 FP32 尾数精度。
2. **片上 `span = 512` K 分段归约**：针对大 $K$（如 `k = 4096`）下正平方项累加（尤其 `ACL_INT8` 对角线值域达 $6.7 \times 10^7$）在单一 FP32 累加器中超过 `32 * ULP` 风险，AIC 每 512 深度通过 `Fixpipe` 将局部积刷入配对 AIV 的 UB 进行分块累加，实测 `k = 4096` 时 `ACL_COMPLEX64` 与 `ACL_INT8` 全部满足 `outside_cap == 0`。
3. **快速数学免疫的非有限检测**：BiSheng 默认启用 `--cce-use-fast-math=true`，导致 `__builtin_isfinite` 被常量折叠；小矩阵 SIMT 核统一改用无 `volatile` 的 `union` 位掩码检测 `(u & 0x7f800000U) == 0x7f800000U`，并在非有限冷路径调用严格顺序 `DirectHermitianDot`，确保 `RANDOM_EXTREME`、`VALUE_NORM_INF`、`VALUE_NORM_NAN` 与 Netlib `cherk.f` 逐位一致。

### 2.4 关键性能优化点

1. **片上融合 3M（Zero GM Product Planes）**：对 `n >= 512, k >= 256` 场景从 4M（`aic_cube_ratio = 96.2%` 已达 4M 物理上限）切换为 Pair-Pipelined 3M，实测 `2664×2664` 从 `3865 us (0.382x)` 降至 `2959 us (0.499x)`，`4096×4096` 从 `12578 us (0.401x)` 降至 `~9.1 ms (0.55x)`。
2. **基于 28 AIC 波次与填充代价模型的动态 `BS ∈ {64, 128}`**：直接比较 `waves(n, 128) * 128^2` 与 `waves(n, 64) * 64^2 * 1.06`，消除如 `n = 1555 / 1804 / 2664` 等尺寸在 `BS = 128` 下的严重尾波不均衡。
3. **`n = 64` 路由至片上融合 Cube 4M + In-Kernel Pack**：将 `64×64` 从 SIMT 迁移至 `MIX_AIC_1_2`（`BS=32`，AIV 在核内完成 `A` 拆分后跨核同步给 AIC），`msprof` 耗时从 `9.87 us (0.273x)` 降至 `4.23 us (0.637x)`。
4. **小矩阵 UB-SIMD 向量核（`SmallVecUb`）与无分支三角解码**：针对 `16×16 / 32×32` 消除多核写 `C` 缓存行争用与 SIMT `volatile` 栈溢出，每 AIV 核负责 1 列、单次 DMA 载入 8 KiB `A` 至 UB 后用 `MicroAPI` 向量寄存器完成整列累加，`TC_PF_1012 (32×32)` 的 `msprof op` 耗时从 `5.607 us` 降至 `3.257 us (0.565x)`（`msprof` 流水口径 `2.42 us = 0.759x`）。
5. **长 $K$ 瘦高矩阵 Split-K 4M（Path 4）**：当 `n <= 448, k > 512` 且三角块数不足以填满 28 AIC 时沿 $K$ 维并行切分，`55×3308`、`79×3197`、`66×2816` 达到 **`3.2×–4.7×` GPU**。

---

## 3. 实机验证结果（Ascend 950PR / CANN 9.2.2）

### 3.1 精度验证汇总

- **`verify_accuracy.py`（官方 1000 条 CSV 用例）**：**`PASS = 1000 / 1000`，`FAIL = 0`（ALL PASS）**
- **`cherk_ex_test --gtest_filter="-*TC_PF_*"`（含 4 项扩展单测）**：**`1004 / 1004 PASSED`，`0 FAILED`**
- 所有正向用例实部/虚部均满足 `matched_ratio >= 0.99` 与 `outside_cap == 0`，对角虚部全部为 `0`，非 `uplo` 三角与 `ldc` 填充区哨兵 100% 按位未改写。

### 3.2 性能验证汇总（全部 200 条 `TC_PF_1001..1200`）

| 口径 | 通过数 | 最小倍率 (`gpu/npu`) | 中位倍率 | 算术平均倍率 | 最大倍率 | 验收判定 |
| --- | --- | --- | --- | --- | --- | --- |
| **`msprof` 硬件 kernel-only（正式口径）** | **200 / 200** | **0.4896x** (≥0.40) | **0.6395x** | **0.7612x** (≥0.50) | **4.6952x** | **PASS** |
| `verify_performance.py`（`aclrtEvent` 交叉验证） | 200 / 200 | ≥0.45x | — | 0.739x | 4.61x | PASS |

典型与边界用例实测（`msprof` kernel-only）：

| 用例 | 规格 (`uplo, trans, Atype, n×k`) | NPU kernel (us) | GPU kernel (us) | 倍率 (`gpu/npu`) | 执行路径 |
| --- | --- | ---: | ---: | ---: | --- |
| `TC_PF_1001` | `UPPER, N, COMPLEX64, 1024×1024` | 174.01 | 154.19 | **0.8861x** | Fused 3M (`BS=64`) |
| `TC_PF_1002` | `UPPER, N, COMPLEX64, 2048×2048` | 1272.41 | 795.68 | **0.6253x** | Fused 3M (`BS=128`) |
| `TC_PF_1003` | `LOWER, C, COMPLEX64, 1024×1024` | 177.54 | 191.51 | **1.0787x** | Fused 3M (`BS=64`) |
| `TC_PF_1004` | `LOWER, C, COMPLEX64, 2048×2048` | 1279.66 | 857.06 | **0.6698x** | Fused 3M (`BS=128`) |
| `TC_PF_1005` | `UPPER, N, INT8, 1024×1024` | 181.99 | 154.22 | **0.8474x** | Fused 3M (`BS=64`) |
| `TC_PF_1006` | `UPPER, N, INT8, 2048×2048` | 1335.39 | 796.32 | **0.5963x** | Fused 3M (`BS=128`) |
| `TC_PF_1007` | `UPPER, N, COMPLEX64, 1×1` | 1.08 | 1.48 | **1.3675x** | SmallWarp SIMT |
| `TC_PF_1012` | `UPPER, N, COMPLEX64, 32×32` | 2.42 | 1.84 | **0.7593x** | SmallVec UB-SIMD |
| `TC_PF_1013` | `UPPER, N, COMPLEX64, 64×64` | 4.23 | 2.69 | **0.6368x** | Fused 4M (In-Kernel Pack) |
| `TC_PF_1068` | `LOWER, C, COMPLEX64, 3383×3383`（最差项） | 5854.44 | 2866.39 | **0.4896x** | Fused 3M (`BS=128`) |
| `TC_PF_1128` | `LOWER, C, COMPLEX64, 55×3308`（最快项） | 21.27 | 99.87 | **4.6952x** | Split-K 4M |

### 3.3 内存与 Workspace 审计

- 最大单次算子 workspace：**`256.000 MiB`**（`4096×4096` Fused 3M，4 打包平面，零 GM 乘积平面），设备峰值显存 **`512.000 MiB`**，远低于 2 GiB workspace 上限与 128 GiB HBM。
