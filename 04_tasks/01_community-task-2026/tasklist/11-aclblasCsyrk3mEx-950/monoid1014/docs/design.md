# aclblasCsyrk3mEx 算子（Ascend 950PR）设计文档

| 项目 | 内容 |
| --- | --- |
| 任务名称 | 11月社区任务-aclblasCsyrk3mEx算子开发（950） |
| 任务编号 | 2026 年 11 月 25 日社区任务 |
| 贡献者目录 | `monoid1014` |
| 目标仓库 | `cann/ops-blas` |
| 目标架构 | Ascend 950PR，`arch35`（`DAV_3510`） |
| CANN 版本 | 9.1.0 及以上 |
| 文档状态 | 设计阶段；功能、精度与性能数据待编码及真机验证 |

## 一、需求背景（required）

### 1.1 需求来源

本任务来自 2026 年 11 月 25 日 CANN 社区算子开发活动，目标是在 Ascend 950PR（`arch35` / `DAV_3510`）平台上基于 `cann/ops-blas` 仓库新增并实现单精度复数对称矩阵秩-k 更新（扩展 3M 版）算子 `aclblasCsyrk3mEx`，完整对标 cuBLAS `cublasCsyrk3mEx` 的接口语义、单次发射 3M 融合算法、复数 INT8 扩展输入支持及性能验收标准。

- [任务详情页](https://www.hiascend.com/activities/task-center/details/3d67a5f992894ea8b43e472342c122e6)
- [任务讨论帖](https://gitcode.com/cann/ops-blas/discussions/88)
- [设计文档提交参考 PR #1960](https://gitcode.com/cann/cann-ops-competitions/pull/1960)
- [ops-blas 仓库](https://gitcode.com/cann/ops-blas)
- [Netlib CSYRK 参考语义](https://www.netlib.org/blas/csyrk.f)

设计文档提交路径：

```text
04_tasks/01_community-task-2026/tasklist/11-aclblasCsyrk3mEx-950/monoid1014/docs/design.md
```

算子实现与测试计划目录：

```text
blas/syrk/arch35/
test/syrk/csyrk3m_ex/arch35/
```

### 1.2 背景与价值

`CSYRK3M_EX`（Complex Symmetric Rank-k Update with 3M & Extended Input Types）执行复数**对称**（非 Hermitian）秩-k 更新：

$$
C \leftarrow \alpha \cdot \operatorname{op}(A) \cdot \operatorname{op}(A)^{T} + \beta \cdot C
$$

其中 $\alpha, \beta \in \mathbb{C}$ 为 `COMPLEX64` 标量，$C \in \mathbb{C}^{n \times n}$ 为复对称矩阵（$C = C^{T}$，仅更新 `uplo` 指定的上三角或下三角，且**对角元素的虚部为有效数据，必须保留、不得置 0**），输入矩阵 $A$ 支持 `ACL_COMPLEX64` 及交错 2 字节复数 `ACL_INT8`（`(int8 real, int8 imag)`，对应 cuBLAS `CUDA_C_8I`）。通过对称专用 Gauss 3M 算法在单次 kernel 启动内用 3 次实数矩阵乘替代 4 次实数矩阵乘，并结合仅计算有效三角块，可在电磁场矩量法（复对称阻抗矩阵）、射频/雷达互耦建模与混合精度科学计算中显著提升 Ascend 950PR 吞吐。

### 1.3 仓库现状

经核对上游 `cann/ops-blas` 仓库 `master` 分支：

- 公共头文件 `include/cann_ops_blas.h` **尚未声明 `aclblasCsyrk3mEx`**，本任务需在 `include/cann_ops_blas.h` 中按同族风格新增公开声明。
- `blas/syrk/arch35/` 仅有非 Ex 版本的 `csyrk_*`（`csyrk_host.cpp`、`csyrk_cube_kernel.cpp`、`csyrk_direct_kernel.cpp`、`csyrk_gemm_fused.h` 等）与 `ssyrk_*`，无任何 `Ex` 后缀接口或实现；`blas/gemm/arch35/` 已有 `cgemm3m_host.cpp`、`cgemm3m_rounding_kernel.cpp` 可供参考 3M 分解与舍入处理。
- 任务书明确规定：`aclblasCsyrkEx` 与 `aclblasCsyrk3mEx` 为独立新增接口，**严禁调用尚未合入的 `aclblasCsyrkEx`，且 3 次实数矩阵乘必须在同一次 kernel launch 内完成，不得用三次独立 GEMM 调用拼接**。
- `test/syrk/` 当前仅有 `csyrk/` 与 `ssyrk/`，需新建 `test/syrk/csyrk3m_ex/arch35/` 并注册构建目标。

### 1.4 接口定义

```cpp
// 在 include/cann_ops_blas.h 中新增公开声明
aclblasStatus_t aclblasCsyrk3mEx(
    aclblasHandle_t handle,
    aclblasFillMode_t uplo,
    aclblasOperation_t trans,
    int n, int k,
    const aclblasComplex* alpha,
    const void* A, aclDataType Atype, int lda,
    const aclblasComplex* beta,
    aclblasComplex* C, aclDataType Ctype, int ldc);
```

| 参数 | 输入/输出 | 类型 | 含义 |
| --- | --- | --- | --- |
| `handle` | 输入 | `aclblasHandle_t` | ops-blas 上下文句柄，携带 stream |
| `uplo` | 属性 | `aclblasFillMode_t` | `ACLBLAS_UPPER` 或 `ACLBLAS_LOWER`，仅读写指定三角，另一三角由 $C = C^{T}$ 隐含 |
| `trans` | 属性 | `aclblasOperation_t` | `{ACLBLAS_OP_N, ACLBLAS_OP_T, ACLBLAS_OP_C}`；**对称算子中 `OP_C` 等价于 `OP_T`（不做共轭）** |
| `n` / `k` | 属性 | `int` | $C$ 的阶数与秩-k 维度，均要求 `>= 0` |
| `alpha` / `beta` | 输入 | `const aclblasComplex*` | 复数标量乘数（`COMPLEX64`），支持 Host/Device 指针位置 |
| `A` | 输入 | `const void*` | 设备侧列主序输入矩阵（`OP_N` 为 `n×k`，`OP_T/C` 为 `k×n`） |
| `Atype` | 属性 | `aclDataType` | `{ACL_COMPLEX64, ACL_INT8}`（`ACL_INT8` 按交错 `(int8_t re, int8_t im)` 2 字节解释） |
| `lda` | 属性 | `int` | `trans == OP_N` 时 `lda >= max(1, n)`，否则 `lda >= max(1, k)` |
| `C` | 原地输出 | `aclblasComplex*` | 设备侧列主序对称复数矩阵（`ldc×n`），原地覆写指定三角，保留对角虚部 |
| `Ctype` | 属性 | `aclDataType` | 仅支持 `{ACL_COMPLEX64}` |
| `ldc` | 属性 | `int` | `ldc >= max(1, n)` |

## 二、需求分析（required）

### 2.1 功能需求

1. 新增公开声明并在 Ascend 950PR（`arch35`）上实现 `aclblasCsyrk3mEx`。
2. 完整支持两种 `(Atype, Ctype)` 组合：`(ACL_COMPLEX64, ACL_COMPLEX64)` 与 `(ACL_INT8, ACL_COMPLEX64)`，其余组合返回 `ACLBLAS_STATUS_NOT_SUPPORTED`。
3. 严格执行**对称**语义：`trans = ACLBLAS_OP_C` 与 `ACLBLAS_OP_T` 完全等价（绝不对 $A$ 取共轭），且对角元素 $C_{i,i}$ 的虚部正常参与更新并原样保留，绝不清零。
4. **单次 kernel 启动内完成对称专用 3M 三次实数矩阵乘**，仅修改 `C` 的 `uplo` 指定三角（保护另一三角与 `ldc` padding 不被写入）。
5. 支持 `n = 0`（no-op）、`k = 0` 或 `alpha = (0,0)`（`beta = (1,0)` quick return；`beta != (1,0)` 仅对 `uplo` 三角执行 `C = beta * C` 且不读 `A`）、`beta = (0,0)`（不读旧 `C`）。
6. 通过 `handle` 绑定 stream 异步下发，不阻塞 Host。

### 2.2 参数校验与边界语义

按任务书 §2.5 校验顺序执行：

| 校验序号 | 条件 | 返回状态码 / 处理方式 |
| --- | --- | --- |
| 1 | `handle == nullptr` | 返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| 2 | `uplo` 不在 `{UPPER, LOWER}` 或 `trans` 不在 `{OP_N, OP_T, OP_C}` | 返回 `ACLBLAS_STATUS_INVALID_ENUM` |
| 3 | `n < 0 \|\| k < 0` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 4 | `lda < max(1, trans==OP_N ? n : k)` 或 `ldc < max(1, n)` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 5 | `alpha == nullptr \|\| beta == nullptr` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 6 | `Ctype != ACL_COMPLEX64` 或 `Atype` 不在 `{ACL_COMPLEX64, ACL_INT8}` | 返回 `ACLBLAS_STATUS_NOT_SUPPORTED` |
| 7 | `n == 0` | 结构合法后直接返回 `ACLBLAS_STATUS_SUCCESS`，允许 `A`/`C` 为 `nullptr` |
| 8 | `C == nullptr` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 9 | `k == 0` 或（Host `alpha == (0,0)`） | 允许 `A == nullptr`：若 Host `beta == (1,0)` 返回 `SUCCESS`，否则仅对 `C` 的 `uplo` 三角执行 `beta` 缩放 |
| 10 | `A == nullptr` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |

- 当 `alpha`/`beta` 为 Device 指针时，通过 `aclrtPointerGetAttributes` 识别后将设备指针传入 kernel，在设备侧完成零标量早退与缩放判定。

### 2.3 任务拆解

| 模块 | 主要工作 |
| --- | --- |
| 头文件声明 | `include/cann_ops_blas.h` 新增 `aclblasCsyrk3mEx` 公开声明 |
| Host 接口层 | 参数与 `(Atype, Ctype)` 校验、Host/Device 标量判定、Ascend 950PR 平台硬件查询、三角块任务网格与单发射 3M tiling 计算 |
| 单发射 3M 融合 Kernel | 基于 `DAV_3510`（248 KB UB / 256 KB L0C / L0C→UB & UB→L1 直通通路）在单次 kernel 内完成 `A` 解交织（含 `ACL_INT8 → float` 精确提升）+ 3 次实数乘 + 复数重构 + 三角掩码写回 |
| 测试与自验层 | 新建 `test/syrk/csyrk3m_ex/arch35/`，覆盖 1000 条精度（含 4 条 `TC_3M_*`）、200 条 COMPLEX64 性能与补充 `ACL_INT8` 性能测试 |
| 文档与交付层 | 设计文档、`blas/syrk/README.md` 更新、`task_submission` 自测材料与主仓 PR |

## 三、详细设计（required）

### 3.1 数学定义与对称专用 3M 分解

令 $X = \operatorname{op}(A) = X_r + i X_i \in \mathbb{C}^{n \times k}$（当 `Atype == ACL_INT8` 时，先将交错 `(int8_t re, int8_t im)` 无损精确转换为 `float32` 实虚部；当 `trans == OP_T || trans == OP_C` 时，$X$ 为 $A^T$，**不做共轭**）。

本算子计算复对称乘积 $P = X \cdot X^{T}$：

$$
P = (X_r + i X_i)(X_r^T + i X_i^T) = (X_r X_r^T - X_i X_i^T) + i (X_r X_i^T + X_i X_r^T)
$$

利用**对称专用 Gauss 3M 分解**（仅需 3 次实数矩阵乘）：

$$
P_0 = X_r X_r^T, \qquad P_1 = X_i X_i^T, \qquad P_2 = (X_r + X_i)(X_r + X_i)^T
$$

$$
\operatorname{Re}(X X^T) = P_0 - P_1, \qquad \operatorname{Im}(X X^T) = P_2 - P_0 - P_1
$$

> **与 Hermitian 秩-k（`Cherk3mEx`）的核心区别**：
> 1. $P_0, P_1, P_2$ 三项全为对称外积形态 $U U^T$，右操作数即是左操作数的转置，片上可大幅复用 $X_r, X_i, X_r + X_i$ 面板！
> 2. 虚部为 $X_r X_i^T + X_i X_r^T = P_2 - P_0 - P_1$（对称矩阵，主对角 $2 \sum_p X_{r,ip} X_{i,ip}$ 一般非零，**必须完整保留**）；绝不可错误套用 Hermitian 的 $X X^H$ 分解（后者虚部为 $X_i X_r^T - X_r X_i^T$）。

随后应用复数标量 $\alpha = \alpha_r + i\alpha_i$、$\beta = \beta_r + i\beta_i$ 更新 `uplo` 三角：

$$
C_r^{\text{new}} = (\alpha_r P_r - \alpha_i P_i) + (\beta_r C_r - \beta_i C_i), \qquad C_i^{\text{new}} = (\alpha_r P_i + \alpha_i P_r) + (\beta_r C_i + \beta_i C_r)
$$

### 3.2 Ascend 950PR（`DAV_3510`）单发射融合架构设计

充分发挥 Ascend 950PR（`arch35` / `DAV_3510`）相比 `arch22` 的关键架构红利——**248 KB UB、256 KB L0C、UB→L1 与 L0C→UB 片上直通通路、BufferID 同步机制**——将全部 3 次实数乘与三角写回无缝融合在**单次 kernel launch** 中：

1. **仅调度有效三角输出块（减半计算量）**：
   - 将 $n \times n$ 输出划分为 $B_m \times B_n$（如 $64 \times 64$ 或 $128 \times 128$）块网格，仅保留位于 `uplo` 三角内及跨越主对角线的块（有效块数 $T_{\text{tri}} = \frac{T(T+1)}{2}$，相比全方阵 $T^2$ 减少近 50% 计算与访存）。
   - 将 $T_{\text{tri}}$ 个块按 2D 三角编号线性映射并做 L2 Swizzle 排布，均匀分配至 Ascend 950PR 的全部可用 AI Core（如 28/32 核，运行时通过 `PlatformAscendC` 查询，严禁硬编码）。
2. **单核单发射 3M 流水（L0C→UB + UB→L1 直通免 GM 中转）**：
   - 对任一有效输出块 $(I, J)$（$I \le J$ 用于 `UPPER`，$I \ge J$ 用于 `LOWER`），沿 $K$ 维以 `tileK` 步进：
     - **AIV 解交织与片上三面板生成**：从 GM 读取行块 $I$ 与行块 $J$ 的原始复数分片（`ACL_INT8` 按 2 字节读取，带宽直降 75%，在 UB 内精确 `Cast` 为 `float32`；`ACL_COMPLEX64` 按 8 字节读取解交织），在 UB 内生成 `Xr, Xi, Xsum = Xr + Xi` 三个实数面板（当为对角块 $I == J$ 时仅需读取一份行块并复用为左右两操作数，访存再减半！），通过 `UB → L1` 直通送入 Cube（或走轻量 L1 staging）。
     - **Cube 3M 连续累加**：利用 256 KB L0C（足以同时驻留多个高精度累加块或双缓冲切换），在同一次 K-loop 或 3 段连续 K-loop 中完成 $P_0, P_1, P_2$ 三次实数块乘累加，**单次 launch 全程无额外 kernel 启动**！
     - **L0C→UB 直通 3M 重构与三角掩码写回**：通过 `DAV_3510` 的 `L0C → UB` 直通通路将 $P_0, P_1, P_2$ 直接送入 UB，无需落盘中转 GM！在 UB 内即时计算 $P_r = P_0 - P_1$、$P_i = P_2 - P_0 - P_1$ 与复数 `alpha/beta` Epilogue；对于非对角整块全量写回，对于对角块 $(I == J)$ 仅写回 `uplo` 侧（含主对角，**保留对角虚部**），绝不触碰对侧三角与 `ldc` padding！
3. **小规模与退化快路径**：
   - `n <= 64` 或极小 $k$ 时（对应 `gpu_ms` 下界 `2.5 us`），启用单发射轻量直算路径（参考 `csyrk_direct_kernel.cpp` 的低延迟组织思路），规避大块填充和复杂同步头开销。
   - `k == 0 || alpha == (0,0)` 时下发纯三角缩放/清零路径，仅读写 `uplo` 三角。

### 3.3 总体实现架构

```mermaid
flowchart TD
    A["aclblasCsyrk3mEx Host 入口 (arch35)"] --> B["参数、枚举与 Atype/Ctype 校验"]
    B --> C{"n == 0?"}
    C -->|是| D["返回 SUCCESS"]
    C -->|否| E{"k==0 || alpha==(0,0)?"}
    E -->|是| F["beta==(1,0) 返回 / 否则下发纯三角缩放 Kernel"]
    E -->|否| G["构造有效三角块网格 T*(T+1)/2 与单发射 3M Tiling"]
    G --> H["单次 Launch Ascend 950PR 融合 Kernel"]
    H --> I["UB 解交织 (INT8 精确升 FP32) 生成 Xr/Xi/(Xr+Xi)"]
    I --> J["Cube 单 Launch 内完成 P0/P1/P2 三次实数矩阵乘"]
    J --> K["L0C→UB 直通重构 Re=P0-P1, Im=P2-P0-P1 + 复数 Epilogue"]
    K --> L["仅写回 uplo 三角（完整保留对角虚部），保护另一三角与 ldc padding"]
```

计划新增/修改以下文件：

```text
include/cann_ops_blas.h                         # 新增 aclblasCsyrk3mEx 声明
blas/syrk/arch35/csyrk3m_ex_tiling_data.h
blas/syrk/arch35/csyrk3m_ex_host.cpp
blas/syrk/arch35/csyrk3m_ex_kernel.h
blas/syrk/arch35/csyrk3m_ex_kernel.cpp
test/syrk/csyrk3m_ex/CMakeLists.txt
test/syrk/csyrk3m_ex/csyrk3m_ex_param.h
test/syrk/csyrk3m_ex/csyrk3m_ex_golden.h
test/syrk/csyrk3m_ex/arch35/csyrk3m_ex_npu_wrapper.h
test/syrk/csyrk3m_ex/arch35/csyrk3m_ex_test.cpp
test/syrk/csyrk3m_ex/arch35/csyrk3m_ex_test.csv
```

同时更新 `blas/syrk/README.md` 的 `aclblasCsyrk3mEx` 章节。

#### 3.3.1 Host 侧设计

1. 按 §2.2 顺序完成校验：非法 `uplo/trans` 返回 `ACLBLAS_STATUS_INVALID_ENUM`，非法 `Atype/Ctype` 组合返回 `ACLBLAS_STATUS_NOT_SUPPORTED`。
2. 归一化 `isTrans = (trans != ACLBLAS_OP_N)`（`OP_C` 与 `OP_T` 完全等价）。
3. 通过 `PlatformAscendC` 动态查询 Ascend 950PR 核数与 L0C/UB 容量，计算三角块网格、分块尺寸与直算/Cube 路由标志，保证整次计算仅执行**单次 kernel 下发**。
4. 透传 kernel 发射状态码，严禁假成功。

#### 3.3.2 Tiling 设计

| 字段 | 类型 | 用途 |
| --- | --- | --- |
| `aAddr` / `cAddr` / `alphaAddr` / `betaAddr` | `uint64_t` | GM 基址与标量地址 |
| `alphaR` / `alphaI` / `betaR` / `betaI` | `float` | Host 标量值 |
| `n` / `k` / `lda` / `ldc` | `int32_t` | 矩阵尺寸与列主序前导维 |
| `uplo` / `isTrans` / `aType` / `scalarOnDevice` | `int32_t` | 三角模式、转置、输入类型（COMPLEX64 / INT8）、标量位置 |
| `tileM` / `tileN` / `tileK` / `routeMode` | `int32_t` | 块尺寸与直算/Cube 3M 路由 |
| `triBlocks` / `usedCores` / `betaIsZero` | `int32_t` | 有效三角块总数、活跃核数与绕过读 C 标志 |

#### 3.3.3 Kernel 侧分级策略

1. **`ACL_INT8` 无损精确提升**：`Atype == ACL_INT8` 时每个复元素为 2 字节交错 `(int8_t real, int8_t imag)`，加载入 UB 后分别无损转为 `float32`（`[-128.0f, 127.0f]` 在 FP32 中可 100% 精确表示），再进入完全相同的 3M 对称分解路径，既省去 75% `A` 读带宽，又杜绝 int8 乘加量化溢出。
2. **对角块与非对角块精细写回**：
   - 非对角块完全处于 `uplo` 侧，直接整块连续写回；
   - 对角块按 `i <= j`（`UPPER`）或 `i >= j`（`LOWER`）逐列截取有效行长精确写出，确保另一半三角原始数据与 `ldc` padding 一字节不动，同时主对角元素保留完整 `(re, im)`。
3. **高精度 3M 舍入控制**：参考仓内 `blas/gemm/arch35/cgemm3m_rounding_kernel.cpp` 对极值/交替符号抵消场景的经验，3 次实数乘保持 FP32 等效尾数精度（绝不降为 HF32/FP16 截断），满足全部 `TC_3M_*` 专项高精度用例。

### 3.4 数据搬运与内存安全

1. 仅读写 `C` 的 `uplo` 指定三角区域，未指定三角与 `ldc > n` 的 padding 区域严格只读不动。
2. 对角块复用同一份 `A` 行块作为左右两操作数，非对角块通过 2D Swizzle 顺序共享行/列块提高 L2 命中率。
3. 所有地址计算使用 `int64_t`，防止 `n = 4096`、`lda/ldc = 4096 + 64` 偏移溢出。
4. UB 预算严格控制在 Ascend 950PR 单核 248 KB 以内（留裕量 ≤ 216 KB），L0C 控制在 256 KB 以内。

### 3.5 精度策略

- 全程以 FP32 精度域计算 `P0, P1, P2` 及复数 `alpha/beta` 线性组合；`Atype = ACL_INT8` 精确提升为 FP32 后计算，保证 `VALUE_INT8_EXTREME`（`±128/±127`）在大 $k = 2048$ 下不溢出、不丢精度。
- 严格保留对角元素虚部（`RANDOM_DIAG_IMAG` 专项用例验证），与 `cblas_csyrk` 数学语义一致。
- `alpha = (0,0)` 不读 `A`，`beta = (0,0)` 不读旧 `C`，防止 `NaN` 污染。

### 3.6 硬件资源使用

| 硬件资源 | 使用方式 | 瓶颈与优化重点 |
| --- | --- | --- |
| Ascend 950PR AI Core（Cube + Vector） | 单次发射执行三角块 3M 融合（AIV 解交织/提升 + Cube 3 次实数乘 + AIV 重构写回） | 有效三角块减半计算量 + 3M 减算 25% + 单 launch 消除多次发射与 GM 中转开销 |
| L0C（256 KB） / UB（248 KB） | `DAV_3510` L0C→UB & UB→L1 直通交互 | 充分利用 950PR 大容量片上存储与直通通路隐藏搬运延迟 |
| MTE2 / MTE3 | `A` 分块突发读（INT8 仅 2B/元素）与 `uplo` 三角精确写回 | 对角块复用单份 `A` 与 Swizzle 块序提升 L2 复用率 |
| GM | 仅访问 `A`、`C`，单发射直通方案零大体积中间矩阵落盘 | 满足 950PR 高带宽低开销要求 |

## 四、可维可测分析

### 4.1 测试环境与基准

| 项目 | 计划配置 |
| --- | --- |
| 目标硬件 | Ascend 950PR（`arch35`） |
| CANN 版本 | CANN 9.1.0 及以上 |
| 精度参考 | Netlib BLAS 3.10.0 `cblas_csyrk`（`Atype=ACL_INT8` 先精确升 FP32 再调 `cblas_csyrk`；可对照 `cblas_zsyrk`），实/虚部分别比对 |
| 性能采集（正式） | `msprof op --application="./build/test/syrk/csyrk3m_ex/csyrk3m_ex_test --gtest_filter=*TC_PF*"`（warmup 5 + 10 有效样本平均） |
| 性能交叉验证 | GTest `[PERF] case=<name> ... avg_us=<val>` + `verify_performance.py`（仅辅助回归，非正式判据） |

### 4.2 精度验收

| 指标 | 要求（`COMPLEX64` 实部/虚部按 `FLOAT32` 分量独立判定） |
| --- | --- |
| `rtol` / `atol` | $2^{-13} \approx 1.2207 \times 10^{-4}$ |
| `required_matched_ratio` | $\ge 0.99$ |
| `max_abs_error_limit` | $\le 10^{-2}$ 或 $\le 32 \times \text{ULP}$ |
| 附加一致性 | 对角虚部原样参与更新并保留（不清零）；未指定三角与 `ldc` padding 保持原始值；`OP_C` 与 `OP_T` 结果一致 |

### 4.3 性能目标

以下为任务包 `test_cases/gpu_baseline.csv`（200 条 `ACL_COMPLEX64` 用例，GPU kernel-only 耗时）统计与 950PR 正式验收门槛，**并非当前实测结果**：

| 指标 | 任务包基线统计（200 条 `gpu_ms`） | Ascend 950PR 正式判据（`msprof op`） |
| --- | --- | --- |
| 最小 `gpu_ms` | `0.0025 ms`（`2.5 us`） | 单 case `<= 2.5 * gpu_ms`（`>= 0.4x`） |
| 中位 `gpu_ms` | `0.9813 ms`（`981.3 us`） | 单 case `<= 2.5 * gpu_ms`（`>= 0.4x`） |
| 最大 `gpu_ms` | `8.6362 ms`（`8.64 ms`） | 单 case `<= 2.5 * gpu_ms`（`>= 0.4x`） |
| 整体与 INT8 要求 | 全部 200 条 `ACL_COMPLEX64` + 开发者补采 `ACL_INT8` | **单 case 加速比 `>= 0.4x` 且全部性能用例加速比算术平均 `>= 0.5x`**；`ACL_INT8` 沿用 `ACL_COMPLEX64` 的 `gpu_ms` 基线补充采集并记录 |

### 4.4 功能用例设计

任务包规定精度全量 1000 条（含 4 条 `TC_3M_*` 专项用例）+ 性能子集 200 条（`ACL_COMPLEX64`）+ 补充 `ACL_INT8` 性能用例：

| 测试类别 | 覆盖点 |
| --- | --- |
| 枚举与类型 | `uplo ∈ {UPPER, LOWER}`、`trans ∈ {OP_N, OP_T, OP_C}`（验证 `OP_C == OP_T`）；`Atype ∈ {ACL_COMPLEX64, ACL_INT8}`、`Ctype = ACL_COMPLEX64` |
| 规模与填充 | `n ∈ {0..4096}`、`k ∈ {0..2048}`；`lda`/`ldc` 紧凑及 `+1/+8/+64` padding；未指定三角与 padding 哨兵保护 |
| 3M 专项 `TC_3M_*` | 交替/极值填充下的实虚部抵消、`VALUE_INT8_EXTREME`（int8 极值）、`RANDOM_DIAG_IMAG`（对角虚部保留） |
| 边界与标量 | `alpha ∈ {(0,0),(1,0),(0,1),±1e4}`、`beta ∈ {(0,0),(1,0)}`；`alpha=0` 且 `A=NaN`；`beta=0` 且 `C=NaN`；`k=0 && beta!=(1,0)` |
| 负向校验 | 空句柄、非法 `uplo/trans`（`INVALID_ENUM`）、负 `n/k`、非法 `lda/ldc`、不支持 `Atype/Ctype`（`NOT_SUPPORTED`）、空指针 |

### 4.5 调试与定位能力

- Host 参数检查清晰区分 `INVALID_ENUM`、`INVALID_VALUE` 与 `NOT_SUPPORTED` 并打印非法字段。
- 使用 `msprof op` 验证单次 `aclblasCsyrk3mEx` 调用在 `OpBasicInfo.csv` 中仅产生 **1 条 kernel 记录**，同时核查单 case `>= 0.4x` 与均值 `>= 0.5x` 两项指标。

### 4.6 兼容性与维护性

1. 新增公开声明遵循 `include/cann_ops_blas.h` 一致风格，不改动现有非 Ex `aclblasCsyrk`。
2. 独立实现于 `blas/syrk/arch35/csyrk3m_ex_*` 与 `test/syrk/csyrk3m_ex/arch35/`，不依赖未合入的 `aclblasCsyrkEx`。

## 五、交付件与计划

| 阶段 | 交付内容 | 完成标准 |
| --- | --- | --- |
| 设计阶段 | 本设计文档与设计文档 PR | 社区评审通过并合入 `cann-ops-competitions` |
| 声明与实现 | `include/cann_ops_blas.h` 新增声明 + `blas/syrk/arch35/csyrk3m_ex_*` 单发射 3M 实现 | `build.sh --ops=csyrk3m_ex --soc=ascend950` 编译通过 |
| 精度自验 | `test/syrk/csyrk3m_ex/arch35/` 1000 条精度测试（含 `TC_3M_*` 与 `ACL_INT8`） | 实部/虚部 100% 满足 `rtol=atol=2^-13` 验收标准 |
| 性能优化 | 950PR 单发射融合、L0C→UB 直通、小规模直算与 `ACL_INT8` 补采 | 200 条性能用例单 case `>= 0.4x` 且均值 `>= 0.5x`，`ACL_INT8` 性能完整建档 |
| 验收交付 | `task_submission/` 报告日志与 `cann/ops-blas` PR | 通过社区验收并完成主仓合入 |

## 六、风险与应对

| 风险 | 影响 | 应对措施 |
| --- | --- | --- |
| 将 3 次实数乘拆为多次独立 GEMM 启动 | 直接违反任务书单发射红线且被验收驳回 | 强制在单一 `csyrk3m_ex_kernel` 内完成全部 3M 计算并通过 `msprof op` 核验仅 1 条 kernel 记录 |
| 误套用 Hermitian $X X^H$ 公式或误将对角虚部清零 | 虚部与对角结果全部错误 | 严格采用对称式 $P_2 = (X_r+X_i)(X_r+X_i)^T$、$\operatorname{Im} = P_2 - P_0 - P_1$，且显式保留对角虚部 |
| 最小 `gpu_ms` 仅 `2.5 us`（极小 `n/k`） | 单 case `<= 6.25 us` 门槛极严，重型 Cube 启动易超线 | 为小规模设置轻量直算路由，压缩 kernel 执行时间至微秒级 |
| `ACL_INT8` 误按平面分离而非交错 2 字节读取 | INT8 精度用例全挂 | 严格按交错 `(int8_t real, int8_t imag)` 步长 2 字节解包并精确转为 `float32` |

## 七、评审检查项

- [ ] 在 `include/cann_ops_blas.h` 按规范新增 `aclblasCsyrk3mEx` 公开声明，未依赖 `aclblasCsyrkEx`。
- [ ] 对称专用 3M 公式（$X X^T$）与 `OP_C == OP_T`（不共轭）、对角虚部保留语义全部正确。
- [ ] 3 次实数矩阵乘严格在单次 kernel launch 内完成，未用三次 GEMM 调用拼接。
- [ ] 完整支持 `(ACL_COMPLEX64, ACL_COMPLEX64)` 与 `(ACL_INT8, ACL_COMPLEX64)`（2 字节交错），其他类型返回 `NOT_SUPPORTED`。
- [ ] 保护非 `uplo` 三角与 `ldc` padding 不被写入，覆盖 4 条 `TC_3M_*` 专项用例。
- [ ] 明确 Ascend 950PR 双门槛（单 case `>= 0.4x` 且均值 `>= 0.5x`）与 `ACL_INT8` 性能补采计划，目标与实测明确区分。
