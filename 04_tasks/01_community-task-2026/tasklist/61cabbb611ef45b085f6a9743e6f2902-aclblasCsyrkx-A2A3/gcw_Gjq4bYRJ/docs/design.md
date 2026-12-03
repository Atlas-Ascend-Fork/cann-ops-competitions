# 一、需求背景

## 1.1 需求来源

本设计对应 CANN 社区任务（CANN 训练营上海创智学院专场）：**`aclblasCsyrkx` 算子开发（Atlas A2/A3，arch22）**。

- 任务链接：https://www.hiascend.com/activities/task-center/details/61cabbb611ef45b085f6a9743e6f2902
- 目标开源仓：https://gitcode.com/cann/ops-blas
- 代码合入 PR：https://gitcode.com/cann/ops-blas/merge_requests/1946
- 涉及目录：实现位于 `blas/syrkx/arch22/`，测试位于 `test/syrkx/csyrkx/arch22/`，文档更新 `blas/syrkx/README.md`；公开头文件 `include/cann_ops_blas.h` 中 `aclblasCsyrkx` 声明已存在，本次不修改。

## 1.2 算子功能与接口语义

`aclblasCsyrkx` 执行单精度复数（`complex64`）对称秩-k 扩展更新，对标 cuBLAS `cublasCsyrkx`：

$$C_{\text{out}}[i][j] = \alpha \sum_{p=0}^{k-1} \operatorname{op}(A)[i][p] \cdot \operatorname{op}(B)[j][p] + \beta \cdot C_{\text{in}}[i][j]$$

核心语义约束：
1. **选区更新与非操作区保护**：矩阵均按列主序存储（`M(i, j) = M[i + j * ld]`，`aclblasComplex = {float real, float imag}`，8 字节/元素）。仅更新 `uplo` 指定三角（`ACLBLAS_UPPER`: `0 <= i <= j < n`；`ACLBLAS_LOWER`: `0 <= j <= i < n`）；另一三角及 `n <= i < ldc` 的 padding 区域必须与调用前逐 bit 一致。
2. **对称但不共轭**：
   - `ACLBLAS_OP_N`：`A, B` 逻辑形状为 `n x k`，计算 `C = alpha * A * B^T + beta * C`；
   - `ACLBLAS_OP_T` / `ACLBLAS_OP_C`：`A, B` 逻辑形状为 `k x n`，计算 `C = alpha * A^T * B + beta * C`（**不取共轭**，`OP_C` 按 `OP_T` 处理为 `ops-blas` 扩展语义）。
   - 与 `cherkx` 不同，对称更新**不清零对角线虚部**。
3. **退化路径与 IEEE-754 边界**：
   - `n == 0` 立即返回 `ACLBLAS_STATUS_SUCCESS`（不触碰 `A/B/C`）；
   - `k == 0` 或 `alpha == (0, 0)` 时不读取 `A/B`；若同时 `beta == (1, 0)` 直接返回（保留 `-0` / `NaN` 原始位型）；
   - `beta == (0, 0)` 时不读取 `C` 旧值（避免 `C` 中原有 `NaN/Inf` 污染写回）；
   - 乘加内部不跳过 `0.0f` 因子对 `Inf/NaN` 的乘法传播，保持与 Netlib `cblas_cgemm` 一致的非有限值语义。

| 参数 | 方向 | 类型 / 内存域 | 约束与非法返回值 |
| --- | --- | --- | --- |
| `handle` | 输入 | `aclblasHandle_t` | `nullptr` -> `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| `uplo` | 属性 | `aclblasFillMode_t` | 仅 `ACLBLAS_UPPER` / `ACLBLAS_LOWER`，否则 `ACLBLAS_STATUS_INVALID_ENUM` |
| `trans` | 属性 | `aclblasOperation_t` | `OP_N` / `OP_T` / `OP_C`，否则 `ACLBLAS_STATUS_INVALID_ENUM` |
| `n`, `k` | 属性 | `int` | `n >= 0, k >= 0`，否则 `ACLBLAS_STATUS_INVALID_VALUE` |
| `alpha`, `beta` | 输入 | `const aclblasComplex*`（Host） | `nullptr` -> `ACLBLAS_STATUS_INVALID_VALUE` |
| `A`, `B` | 输入 | `const aclblasComplex*`（Device） | `n > 0 && k > 0 && alpha != 0` 时为空 -> `ACLBLAS_STATUS_INVALID_VALUE` |
| `lda`, `ldb` | 属性 | `int` | `OP_N`: `>= max(1, n)`；`OP_T/C`: `>= max(1, k)`，否则 `ACLBLAS_STATUS_INVALID_VALUE` |
| `C` | 输入/输出 | `aclblasComplex*`（Device） | `n > 0` 时为空 -> `ACLBLAS_STATUS_INVALID_VALUE` |
| `ldc` | 属性 | `int` | `>= max(1, n)`，否则 `ACLBLAS_STATUS_INVALID_VALUE` |

---

# 二、需求分析

## 2.1 软硬件与依赖约束

- **目标硬件**：Atlas A2（Ascend 910B，如 910B2C / 910B3）与 Atlas A3（Ascend 910_93），架构目录 `arch22`。
- **软件栈**：CANN 9.1.0+，采用 `ops-blas` 句柄式直调与 Ascend C 基础 API（不依赖 arch35 `tensor_api`，不引入 PyTorch / TBE / CPU 回退）。
- **Workspace 约束**：复用句柄内部 workspace 池，受 `ACLBLAS_MAX_WORKSPACE_SIZE`（2 GiB）上限约束，超限时自动切换紧凑模式或返回 `ACLBLAS_STATUS_ALLOC_FAILED`。
- **复用公共基础设施**：直接复用 `blas/common/helper/complex_blas3_arch22.h`、`complex_blas3_host_utils.h` 中的分块、workspace 计算与 `GemmBody` 基础组件，不改动公共头文件及其他算子。

## 2.2 文件组织

为了满足仓内代码规范（单源文件非空非注释行 <= 2000）并隔离 MIX 与独立三阶段内核的编译依赖，arch22 实现按职责拆分为 5 个文件：

| 文件（相对 `ops-blas` 根目录） | 职责 |
| --- | --- |
| `blas/syrkx/arch22/csyrkx_tiling_data.h` | Split / Combine / Direct / FusedMix 四类 kernel 的 tiling 结构体定义 |
| `blas/syrkx/arch22/csyrkx_kernel.h` | Host 侧调用的 kernel launcher 声明（`*_do`）与 `csyrkx_gemm_single_k()` |
| `blas/syrkx/arch22/csyrkx_host.cpp` | 参数校验、quick return、多路径自适应分派与 workspace 管理 |
| `blas/syrkx/arch22/csyrkx_kernel.cpp` | `direct`、`split_single`、`split_ab`、`split_ab_trans_to_tl`、`gemm`、`gemm_dual`、`combine` 内核与 launcher |
| `blas/syrkx/arch22/csyrkx_fused_kernel.cpp` | AIC+AIV 1:2 融合 `csyrkx_fused_mix_tl_kernel` 及其 launcher |

---

# 三、详细设计

## 3.1 复数乘积的 2-GEMM K-拼接构造

设 $A = A_r + i A_i$，$B = B_r + i B_i$，令 $P = \operatorname{op}(A)\operatorname{op}(B)^T = P_r + i P_i$：

$$P_r = \operatorname{op}(A)_r \operatorname{op}(B)_r^T - \operatorname{op}(A)_i \operatorname{op}(B)_i^T, \qquad P_i = \operatorname{op}(A)_r \operatorname{op}(B)_i^T + \operatorname{op}(A)_i \operatorname{op}(B)_r^T$$

沿 $K$ 轴拼接为长度 $2k$ 的实数矩阵：

$$P_a = [A_r \mid A_i], \quad P_b = [B_r \mid -B_i], \quad R_b = [B_i \mid B_r]$$

列主序存储的紧凑实数矩阵在行主序视角下即为转置，令左操作数为 $B$ 侧、右操作数为 $A$ 侧，Cube 以行主序写出 $P^T$（供 Combine 阶段直接按列主序 `temp[col * tempLdc + row]` 读取）：
- `Pr = Gemm(Pb, Pa)` -> `out[col * tempLdc + row] = (op(A)_r * op(B)_r^T - op(A)_i * op(B)_i^T)[row, col]`
- `Pi = Gemm(Rb, Pa)` -> `out[col * tempLdc + row] = (op(A)_r * op(B)_i^T + op(A)_i * op(B)_r^T)[row, col]`

相比拆为 4 次实数 GEMM 再加减：
1. 仅需 **2 次实数 GEMM**，且 $A_r B_r^T$ 与 $-A_i B_i^T$ 在同一条 FP32 Cube 累加链内完成（显式调用 `AscendC::SetHF32Mode(false)` 关闭 HF32 截断），避免了两次独立舍入后再相减带来的大 $K$ 相消误差；
2. `trans=N` 时采用 $K$ 维交错排布 `[Xr_0, Xi_0, Xr_1, Xi_1, ...]`，使每一组 $p$ 的正负项紧邻累加，降低中间溢出风险；
3. 结合 `cblas3::GemmTileIsNeeded` 对行主序输出做镜像三角裁剪，跳过约 50% 无效 Cube 瓦片。

## 3.2 多路径自适应分派策略

`aclblasCsyrkx` 在 Host 侧按规模、标量特征与内存预算自动选择执行路径：

```mermaid
flowchart TD
    S["参数校验与 quick return"] --> Q1{"skipTemp (k==0 或 alpha==0)"}
    Q1 -- 是 --> P_SCALE["csyrkx_combine_kernel 仅缩放 uplo 三角"]
    Q1 -- 否 --> Q2{"小矩阵 (n<=96,k<=8) 或 (n<=31,k<=52,单位标量)"}
    Q2 -- 是 --> P_DIR["csyrkx_direct_kernel (零 workspace, 单次 AIV)"]
    Q2 -- 否 --> Q3{"实标量 alpha/beta 且 n>=64, k<=1024 且工作区不超限"}
    Q3 -- 是 --> P_MIX["csyrkx_fused_mix_tl_kernel (AIC+AIV 1:2 单次 MIX 启动)"]
    Q3 -- 否 --> Q4{"3 packed + 2 temp <= 2 GiB"}
    Q4 -- 是 --> P_FAST["Fast 路径: split_ab(_trans_to_tl) -> gemm_dual -> combine"]
    Q4 -- 否 --> P_COMP["Compact 路径: 复用 B packed -> 分两次 gemm -> combine"]
```

各路径设计要点如下：

### 3.2.1 小矩阵直算路径（`csyrkx_direct_kernel`，AIV）
- **触发条件**：`(n <= 96 && k <= 8) || (n <= 31 && k <= 52 && alpha==(1,0) && (beta==(0,0) || beta==(1,0)))`。
- **设计要点**：零 workspace、单次 AIV 启动。将 `A` 与 `B` 搬入 UB，对 `trans=T/C` 利用 `CreateVecIndex + Gather` 在 UB 内转置（避免标量逐元素搬运引发 `V_S` 停顿）；K 轴按两路独立累加器（`accR/accI` 与 `prRun/piRun`）展开隐藏向量指令延迟；`C_old` 预取与 K 累加流水重叠；所有 `Muls/Axpy` 无条件执行，严格保留 IEEE-754 `0 * Inf/NaN = NaN` 传播。

### 3.2.2 AIC+AIV 1:2 融合 MIX 路径（`csyrkx_fused_mix_tl_kernel`，位于 `csyrkx_fused_kernel.cpp`）
- **适用场景**：实标量（`alpha.imag == 0 && beta.imag == 0`）、中等及较大矩阵（`n >= 64`、未触及 compact 上限、且满足融合内存与对齐条件）。
- **核心思路**：将 Split、Cube Matmul 与三角 Combine/DirectStore 融合进**单次 MIX kernel 启动**，消除多 kernel 调度间隙及 `Pr/Pi` 整矩阵落盘 HBM 的带宽开销：
  1. **内联 Split 阶段（AIV）**：48 个 AIV 复用 epilogue 的 4×32 KB UB 缓冲，将 `A` 打包为实虚交错布局 `paInter`（行宽 `(2n + 15) & ~15`），将 `B` 打包为共享 `pbShared`（拼接在 `paInter` 尾部），完成后通过 `CrossCoreSetFlag/WaitFlag` 通知 AIC。
  2. **Cube 瓦片计算（AIC）**：瓦片尺寸 `FUSED_TM = 64`（逻辑列）× `FUSED_CN = 512`（逻辑复数行，即 `FUSED_CUBE_N = 1024` float），`FUSED_TK = 64`。静态 tiling 设 `singleM = 2 * FUSED_TM = 128 > baseM = 64`，避免 `GetMatmulApiTiling` 启用跨 `IterateAll` 的 L1A 常驻复用导致非首块读错 `A`。
  3. **零临时直写与 2-slot L2 环形缓冲**：当 `ldc % 4 == 0 && alpha == (1, 0) && beta == (0, 0)` 时，完全落入 `uplo` 内部的瓦片由 AIC 直接 `IterateAll` 写回 `C`；其余内部瓦片与对角瓦片写入每组 2-slot 的 L2 环形 scratch（总占用 `24 * 2 * 64 * 1024 * 4B = 12 MiB << L2`），通过 `FUSED_READY_FLAG` / `FUSED_FREE_FLAG` 与配对的两个 AIV（各负责 32 列）异步流水完成缩放写回。

### 3.2.3 三阶段 Cube 路径（Fast / Compact）
- **Phase 0（Split，AIV）**：
  - Fast 模式：`trans=N` 使用 `csyrkx_split_ab_kernel` 单次读入 `A, B` 并输出 `Pa, Pb, Rb`（小行宽走批量 `Gather` 打包）；`trans=T/C` 且 `k <= 32` 时使用 `csyrkx_split_ab_trans_to_tl_kernel` 在 UB 内完成转置打包，直接喂给更高效的 `TRANS_LEFT` Cube 路径；其余 `trans=T/C` 按 16-float（64B）对齐 `packedLd` 输出。
  - Compact 模式：超大尺寸（如 `n=8191, k=8192`）3 packed 会超过 2 GiB 时，复用 `ws.packed[1]` 依次执行 `Pa` -> `Pb -> Pr` -> `Rb -> Pi`，将总工作区控制在 ~1.61 GiB 内。
- **Phase 1（GEMM，AIC）**：
  - Fast 模式使用 `csyrkx_gemm_dual_kernel` 单次 AIC 启动同时调度 `Pr` 与 `Pi` 的有效三角瓦片，复用 L2 中的 `Pa`；
  - `2k > SINGLE_K (8192)` 时按 `K_CHUNK` 自动分段累加（首段 `beta=0`，后续段 `beta=1`）。
- **Phase 2（Combine，AIV）**：
  - `COMBINE_CHUNK = 2048`，采用对称列配对负载均衡（将第 `j` 列与第 `n-1-j` 列成对分配给同一核，使每核总元素量均衡）；
  - 双缓冲预取 `Pr/Pi/C_old`，`Gather` 重交织为 `complex64` 后经 `DataCopyPad` 精确写回 `[lo, hi]` 区间，确保非 `uplo` 三角与 `ldc` padding 零写入；
  - 所有 AIV kernel 退出前调用 `ResetMask()`，避免遗留 `VECTOR_MASK` 状态告警。

---

# 四、支持硬件与约束

| 硬件平台 | 支持情况 |
| --- | --- |
| Atlas 800I/T A2（Ascend 910B） | 支持 |
| Atlas 800I/T A3（Ascend 910_93） | 支持 |

约束说明：
1. `A/B/C` 位于 Device 内存、`alpha/beta` 位于 Host 内存，不支持广播，不支持 `C` 与 `A/B` 内存重叠。
2. 默认工作区上限为 `ACLBLAS_MAX_WORKSPACE_SIZE`（2 GiB），超限时返回 `ACLBLAS_STATUS_ALLOC_FAILED`。

---

# 五、验证方案与实测结果

## 5.1 验收口径

- **精度**：实部/虚部分别满足 `rtol = atol = 2^-13`、`matched_ratio >= 0.99`、`max_abs_error <= max(1e-2, 32 * ULP(|golden_at_max_abs_point|))`，非 `uplo` 三角及 `ldc` padding 逐 bit 一致（参照 `test/syrkx/csyrkx/csyrkx_golden.h`）。
- **性能**：Atlas A2 上 `msprof --task-time=on` 采集单算子 kernel Task Duration（warmup 5 次 + 连续采样 10 次均值），全部 200 条 `TC_PF_*` 用例达到 NVIDIA A100 `cublasCsyrkx` 基线的 `0.80x` 以上。
- **内存安全**：`mssanitizer --tool=memcheck` 覆盖全部核心路径，0 错误、0 告警。

## 5.2 Atlas 910B2C 实测汇总

1. **性能自验证（200 条 `TC_PF_*`，`msprof` kernel-to-kernel）**：**200 / 200 全部 PASS（100%）**，相对 A100 加速比 **最低 `0.89x`、中位数 `1.67x`、最高 `5.92x`**。
2. **精度与边界验证**：`TC_L0_*`、`TC_ED_*`、`TC_PW_*` 覆盖 `UPPER/LOWER`、`N/T/C`、非对齐 `lda/ldb/ldc`、大 $K$ 相消、Fused MIX 路径及 `RANDOM_EXTREME` 非有限值传播，非操作区 100% 逐 bit 保护。
3. **内存安全验证**：`mssanitizer --tool=memcheck` 覆盖 `direct`、`split_ab`、`split_ab_trans_to_tl`、`gemm_dual`、`combine`、`fused_mix_tl` 全部路径，结果 `No error detected.`（0 errors, 0 warnings）。
4. **门禁规范**：已通过 `cann/ops-blas` 官方 `CodeCheck`、`CodeCheck_style` 与全平台编译。
