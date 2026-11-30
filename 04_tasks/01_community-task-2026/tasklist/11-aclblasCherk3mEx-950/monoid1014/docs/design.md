# aclblasCherk3mEx 算子（Ascend 950PR）设计文档

| 项目 | 内容 |
| --- | --- |
| 任务名称 | 11月社区任务-aclblasCherk3mEx算子开发（950） |
| 任务编号 | 2026 年 11 月 25 日社区任务 |
| 贡献者目录 | `monoid1014` |
| 目标仓库 | `cann/ops-blas` |
| 目标架构 | Ascend 950PR，`arch35`（`DAV_3510`） |
| CANN 版本 | 9.1.0 及以上 |
| 文档状态 | 设计阶段；功能、精度与性能数据待编码及真机验证 |

## 一、需求背景（required）

### 1.1 需求来源

本任务来自 2026 年 11 月 25 日 CANN 社区算子开发活动，目标是在 Ascend 950PR（`arch35` / `DAV_3510`）平台上基于 `cann/ops-blas` 仓库新增并实现单精度复数 Hermitian 矩阵秩-k 更新（扩展 3M 版）算子 `aclblasCherk3mEx`，对标 cuBLAS `cublasCherk3mEx` 的接口语义、单次发射 Hermitian 专用 3M 算法、复数 INT8 扩展输入及性能门槛。

- [任务详情页](https://www.hiascend.com/activities/task-center/details/5f0045789d554794aca26d146e93d6b7)
- [任务讨论帖](https://gitcode.com/cann/ops-blas/discussions/89)
- [设计文档提交参考 PR #1960](https://gitcode.com/cann/cann-ops-competitions/pull/1960)
- [ops-blas 仓库](https://gitcode.com/cann/ops-blas)
- [Netlib CHERK 参考语义](https://www.netlib.org/blas/cherk.f)

设计文档提交路径：

```text
04_tasks/01_community-task-2026/tasklist/11-aclblasCherk3mEx-950/monoid1014/docs/design.md
```

算子实现与测试计划目录：

```text
blas/herk/arch35/
test/herk/cherk3m_ex/arch35/
```

### 1.2 背景与价值

`CHERK3M_EX`（Complex Hermitian Rank-k Update with 3M & Extended Input Types）执行复数 **Hermitian** 秩-k 更新：

$$
C \leftarrow \alpha \cdot \operatorname{op}(A) \cdot \operatorname{op}(A)^{H} + \beta \cdot C
$$

其中 $\alpha, \beta \in \mathbb{R}$ 为**实数 `FLOAT32` 标量**，$C \in \mathbb{C}^{n \times n}$ 为 Hermitian 复数矩阵（$C = C^{H}$，仅读写 `uplo` 指定的上三角或下三角，且**主对角元素 $C_{i,i}$ 的虚部在输入时被忽略、计算后强制置为 `0.0f`**），输入 $A$ 支持 `ACL_COMPLEX64` 与交错 2 字节复数 `ACL_INT8`（`(int8 real, int8 imag)`）。该算子是复数 Cholesky 分解（`CPOTRF`）、大规模阵列信号协方差估计与无线通信信道相关矩阵计算的核心瓶颈，在 Ascend 950PR 上通过单次发射 Hermitian 专用 3M 融合与仅算半三角优化可显著提升能效与吞吐。

### 1.3 仓库现状

经核对上游 `cann/ops-blas` 仓库 `master` 分支：

- 公共头文件 `include/cann_ops_blas.h` **尚未声明 `aclblasCherk3mEx`**，本任务需在 `include/cann_ops_blas.h` 中按同族风格新增公开声明。
- `blas/herk/arch35/` 仅有非 Ex 版本的 `cherk_host.cpp`、`cherk_kernel.cpp`、`cherk_kernel.h`、`cherk_tiling_data.h`，无任何 `Ex` 后缀接口或实现；`blas/gemm/arch35/` 已有 `cgemm3m_host.cpp`、`cgemm3m_rounding_kernel.cpp` 可供参考 3M 舍入与分块经验。
- 任务书明确要求：`aclblasCherkEx` 与 `aclblasCherk3mEx` 均为独立新增接口，**严禁调用尚未合入的 `aclblasCherkEx`，且 3 次实数矩阵乘必须在同一次 kernel launch 内完成，不得用三次独立 GEMM 调用拼接**。
- `test/herk/` 当前仅有 `cherk/`，需新建 `test/herk/cherk3m_ex/arch35/` 并注册构建目标。

### 1.4 接口定义

```cpp
// 在 include/cann_ops_blas.h 中新增公开声明
aclblasStatus_t aclblasCherk3mEx(
    aclblasHandle_t handle,
    aclblasFillMode_t uplo,
    aclblasOperation_t trans,
    int n, int k,
    const float* alpha,
    const void* A, aclDataType Atype, int lda,
    const float* beta,
    aclblasComplex* C, aclDataType Ctype, int ldc);
```

| 参数 | 输入/输出 | 类型 | 含义 |
| --- | --- | --- | --- |
| `handle` | 输入 | `aclblasHandle_t` | ops-blas 上下文句柄，携带 stream |
| `uplo` | 属性 | `aclblasFillMode_t` | `ACLBLAS_UPPER` 或 `ACLBLAS_LOWER`，仅读写指定三角 |
| `trans` | 属性 | `aclblasOperation_t` | 仅支持 `{ACLBLAS_OP_N, ACLBLAS_OP_C}`；**传入 `ACLBLAS_OP_T` 必须返回 `ACLBLAS_STATUS_INVALID_ENUM`** |
| `n` / `k` | 属性 | `int` | $C$ 的阶数与秩-k 维度，均要求 `>= 0` |
| `alpha` / `beta` | 输入 | `const float*` | **实数 `FLOAT32`** 标量指针，支持 Host/Device 指针位置 |
| `A` | 输入 | `const void*` | 设备侧列主序输入矩阵（`OP_N` 为 `n×k`，`OP_C` 为 `k×n`） |
| `Atype` | 属性 | `aclDataType` | `{ACL_COMPLEX64, ACL_INT8}`（`ACL_INT8` 为 2 字节交错 `(int8_t re, int8_t im)`） |
| `lda` | 属性 | `int` | `trans == OP_N` 时 `lda >= max(1, n)`，否则 `lda >= max(1, k)` |
| `C` | 原地输出 | `aclblasComplex*` | 设备侧列主序 Hermitian 矩阵（`ldc×n`），原地覆写指定三角，对角虚部强制置 0 |
| `Ctype` | 属性 | `aclDataType` | 仅支持 `{ACL_COMPLEX64}` |
| `ldc` | 属性 | `int` | `ldc >= max(1, n)` |

## 二、需求分析（required）

### 2.1 功能需求

1. 新增公开声明并在 Ascend 950PR（`arch35`）上实现 `aclblasCherk3mEx`。
2. 完整支持 `(ACL_COMPLEX64, ACL_COMPLEX64)` 与 `(ACL_INT8, ACL_COMPLEX64)` 两种组合，其他组合返回 `ACLBLAS_STATUS_NOT_SUPPORTED`。
3. 严格执行 **Hermitian** 语义：`trans` 仅接受 `ACLBLAS_OP_N` 与 `ACLBLAS_OP_C`（`ACLBLAS_OP_T` 返回 `ACLBLAS_STATUS_INVALID_ENUM`，属任务书规定的有意收窄）；标量 `alpha`、`beta` 为实数 `float`；主对角元素 $C_{i,i}$ 输入虚部被忽略、输出虚部强制清零为 `0.0f`（包括 `k = 0` 或 `alpha = 0` 且 `beta != 1` 做缩放时的对角虚部清零）。
4. **单次 kernel 启动内完成 Hermitian 专用 3M 三次实数矩阵乘**，仅修改 `C` 的 `uplo` 指定三角（保护另一三角与 `ldc` padding 不被写入）。
5. 完整支持 `n = 0`（no-op）、`k = 0` 或 `alpha = 0`（`beta = 1` 时 quick return；`beta != 1` 时仅对 `uplo` 三角执行实数缩放并对角虚部清零，不读 `A`）、`beta = 0`（不读旧 `C`）。
6. 通过 `handle` 绑定 stream 异步下发。

### 2.2 参数校验与边界语义

按任务书 §2.5 校验顺序执行：

| 校验序号 | 条件 | 返回状态码 / 处理方式 |
| --- | --- | --- |
| 1 | `handle == nullptr` | 返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| 2 | `uplo` 不在 `{UPPER, LOWER}` 或 `trans` 不在 `{OP_N, OP_C}`（含 `OP_T`） | 返回 `ACLBLAS_STATUS_INVALID_ENUM` |
| 3 | `n < 0 \|\| k < 0` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 4 | `lda < max(1, trans==OP_N ? n : k)` 或 `ldc < max(1, n)` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 5 | `alpha == nullptr \|\| beta == nullptr` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 6 | `Ctype != ACL_COMPLEX64` 或 `Atype` 不在 `{ACL_COMPLEX64, ACL_INT8}` | 返回 `ACLBLAS_STATUS_NOT_SUPPORTED` |
| 7 | `n == 0` | 结构合法后直接返回 `ACLBLAS_STATUS_SUCCESS`，允许 `A`/`C` 为 `nullptr` |
| 8 | `C == nullptr` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 9 | `k == 0` 或（Host `alpha == 0.0f`） | 允许 `A == nullptr`：若 Host `beta == 1.0f` 返回 `SUCCESS`，否则仅对 `uplo` 三角执行 `C = beta * C`（且对角虚部置 0） |
| 10 | `A == nullptr` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |

### 2.3 任务拆解

| 模块 | 主要工作 |
| --- | --- |
| 头文件声明 | `include/cann_ops_blas.h` 新增 `aclblasCherk3mEx` 公开声明 |
| Host 接口层 | 参数与 `OP_T` 拒绝校验、`(Atype, Ctype)` 支持集检查、Host/Device 实标量判别、三角网格与单发射 3M tiling 计算 |
| 单发射 Hermitian 3M Kernel | 基于 `DAV_3510`（248 KB UB / 256 KB L0C / L0C→UB & UB→L1 直通）完成 `A` 解交织（含 `OP_C` 共轭与 `INT8 → float` 提升）+ 3 次 Hermitian 专用实数乘 + 对角虚部清零写回 |
| 测试与自验层 | 新建 `test/herk/cherk3m_ex/arch35/`，覆盖 1000 条精度（含 4 条 `TC_3M_*`）、200 条 COMPLEX64 性能与补充 `ACL_INT8` 性能测试 |
| 文档与交付层 | 设计文档、`blas/herk/README.md` 更新、`task_submission` 自测材料与主仓 PR |

## 三、详细设计（required）

### 3.1 数学定义与 Hermitian 专用 3M 分解

令 $X = \operatorname{op}(A) = X_r + i X_i \in \mathbb{C}^{n \times k}$：

- 当 `trans == ACLBLAS_OP_N` 时，$X = A$（$X_r = A_r, X_i = A_i$）；
- 当 `trans == ACLBLAS_OP_C` 时，$X = A^{H}$（$X_r = A_r^T, X_i = -A_i^T$，虚部在加载解交织阶段即取负）；
- 当 `Atype == ACL_INT8` 时，先将交错 `(int8_t re, int8_t im)` 无损提升为 `float32`。

本算子计算 Hermitian 乘积 $P = X \cdot X^{H}$（第二操作数 $B = X^H$ 满足 $B_r = X_r^T, B_i = -X_i^T$）：

$$
P = (X_r + i X_i)(X_r^T - i X_i^T) = (X_r X_r^T + X_i X_i^T) + i (X_i X_r^T - X_r X_i^T)
$$

应用任务书 §2.1 规定的 **Hermitian 专用 Gauss 3M 分解**（3 次实数矩阵乘）：

$$
P_0 = X_r X_r^T, \qquad P_1 = X_i X_i^T, \qquad P_2 = (X_r + X_i)(X_r - X_i)^T
$$

验证代数恒等性：$P_2 = X_r X_r^T - X_r X_i^T + X_i X_r^T - X_i X_i^T = P_0 - P_1 + (X_i X_r^T - X_r X_i^T)$，因此：

$$
\operatorname{Re}(X X^H) = P_0 + P_1, \qquad \operatorname{Im}(X X^H) = P_2 - P_0 + P_1
$$

> **核心防错校验**：
> - 对比对称版 `Csyrk3mEx`：$P_2$ 右因子变为 $(X_r - X_i)^T$（不再等于左因子 $(X_r + X_i)$），实部由 $P_0 - P_1$ 变为 $P_0 + P_1$，虚部由 $P_2 - P_0 - P_1$ 变为 $P_2 - P_0 + P_1$。
> - 主对角元素上 $X_i X_r^T - X_r X_i^T \equiv 0$（反对称矩阵主对角恒为 0），浮点舍入可能残留极小非零尾数，因此在 Epilogue 中对主对角元素**强制覆写虚部为 `0.0f`**，同时只读取旧 $C_{i,i}$ 的实部参与 $\beta \cdot \operatorname{Re}(C_{i,i})$ 计算（避免输入对角虚部含非零值或 `NaN` 污染结果）：

$$
\operatorname{Re}(C_{i,j}^{\text{new}}) = \alpha \cdot \operatorname{Re}(P_{i,j}) + \beta \cdot \operatorname{Re}(C_{i,j}^{\text{old}})
$$

$$
\operatorname{Im}(C_{i,j}^{\text{new}}) = \begin{cases} 0.0\text{f}, & i = j \\ \alpha \cdot \operatorname{Im}(P_{i,j}) + \beta \cdot \operatorname{Im}(C_{i,j}^{\text{old}}), & i \neq j \end{cases}
$$

### 3.2 Ascend 950PR（`DAV_3510`）单发射融合策略

充分利用 Ascend 950PR 的 `DAV_3510` 硬件架构特性（248 KB UB、256 KB L0C、UB→L1 与 L0C→UB 直通通路、BufferID 同步），实现单发射高性能融合：

1. **三角有效块调度（减半计算量）**：
   - 将 $n \times n$ 矩阵按 `tileM × tileN` 划分为 $T \times T$ 块网格，仅保留 `uplo` 侧的 $T(T+1)/2$ 个有效块，经 L2 Swizzle 线性编号分配至 Ascend 950PR 全部可用 AI Core（运行时通过 `PlatformAscendC` 查询）。
2. **单发射 Hermitian 3M 片上流水**：
   - 对有效块 $(I, J)$，沿 $K$ 维以 `tileK` 分块推进：
     - **AIV 预处理面板生成**：读取行块 $I$（生成 $X_r^{(I)}, X_i^{(I)}, X_r^{(I)} + X_i^{(I)}$）与行块 $J$（生成 $X_r^{(J)}, X_i^{(J)}, X_r^{(J)} - X_i^{(J)}$）；其中 `OP_C` 在解交织阶段即对虚部取反，`ACL_INT8` 按交错 2 字节读取并精确转为 `float32`。对于对角块 $I == J$，只需从 GM 读一次行块即可同时构造 $X_r + X_i$ 与 $X_r - X_i$，访存再降 50%！
     - **Cube 3 次实数乘单 launch 完成**：依次（或利用 256 KB L0C 多累加区交错）完成 $P_0 = X_r^{(I)} (X_r^{(J)})^T$、$P_1 = X_i^{(I)} (X_i^{(J)})^T$ 与 $P_2 = (X_r^{(I)} + X_i^{(I)})(X_r^{(J)} - X_i^{(J)})^T$，全程不退出 kernel。
     - **L0C→UB 直通重构 + 实数缩放 + 对角清零**：经 `L0C → UB` 直通把 $P_0, P_1, P_2$ 送入 UB，即时完成 $\operatorname{Re} = P_0 + P_1$、$\operatorname{Im} = P_2 - P_0 + P_1$ 与实数标量 $\alpha/\beta$ 线性组合（实数标量比复数标量省去交叉项乘加！）；对角块 $(I == J)$ 仅写回 `uplo` 侧并在主对角强制写 `Im = 0.0f`。
3. **小规模直算与退化快路径**：
   - 极小 `n`/`k`（对应 `gpu_ms` 最小 `2.6 us`）路由至低延迟直算内核，压低单 case 启动开销。
   - `k == 0 || alpha == 0.0f` 且 `beta != 1.0f` 时下发轻量纯三角实数缩放 kernel（`beta == 0.0f` 直接清零 `uplo` 三角；`beta != 0.0f` 缩放非对角并仅缩放对角实部、强制对角虚部置 0）。

### 3.3 总体实现架构

```mermaid
flowchart TD
    A["aclblasCherk3mEx Host 入口 (arch35)"] --> B["校验 handle/uplo/trans(拒 OP_T)/n/k/lda/ldc/Atype/Ctype"]
    B --> C{"n == 0?"}
    C -->|是| D["返回 SUCCESS"]
    C -->|否| E{"k==0 || alpha==0?"}
    E -->|是| F["beta==1 返回 / 否则下发三角实缩放+对角虚部清零 Kernel"]
    E -->|否| G["构造有效三角块网格 T*(T+1)/2 与单发射 3M Tiling"]
    G --> H["单次 Launch Ascend 950PR 融合 Kernel"]
    H --> I["UB 解交织 (INT8 升 FP32, OP_C 虚部取反) 生成 Xr/Xi/Xr+Xi/Xr-Xi"]
    I --> J["Cube 单 Launch 完成 P0/P1/P2 三次实数矩阵乘"]
    J --> K["L0C→UB 直通重构 Re=P0+P1, Im=P2-P0+P1 + 实 alpha/beta Epilogue"]
    K --> L["仅写回 uplo 三角并强制对角虚部置 0，保护另一三角与 ldc padding"]
```

计划新增/修改以下文件：

```text
include/cann_ops_blas.h                         # 新增 aclblasCherk3mEx 声明
blas/herk/arch35/cherk3m_ex_tiling_data.h
blas/herk/arch35/cherk3m_ex_host.cpp
blas/herk/arch35/cherk3m_ex_kernel.h
blas/herk/arch35/cherk3m_ex_kernel.cpp
test/herk/cherk3m_ex/CMakeLists.txt
test/herk/cherk3m_ex/cherk3m_ex_param.h
test/herk/cherk3m_ex/cherk3m_ex_golden.h
test/herk/cherk3m_ex/arch35/cherk3m_ex_npu_wrapper.h
test/herk/cherk3m_ex/arch35/cherk3m_ex_test.cpp
test/herk/cherk3m_ex/arch35/cherk3m_ex_test.csv
```

同时更新 `blas/herk/README.md` 的 `aclblasCherk3mEx` 章节。

#### 3.3.1 Host 侧设计

1. 按 §2.2 校验顺序完成全部检查，显式将 `trans == ACLBLAS_OP_T` 判为 `ACLBLAS_STATUS_INVALID_ENUM`。
2. 判别实标量 `alpha`/`beta` 指针位于 Host 还是 Device：Host 侧直接检查 `alpha == 0.0f`、`beta == 0.0f`、`beta == 1.0f`；Device 侧传入地址由核内读取分支处理。
3. 查询 Ascend 950PR 平台硬件参数，生成三角块切分和单发射 3M Tiling，透传发射返回状态码。

#### 3.3.2 Tiling 设计

| 字段 | 类型 | 用途 |
| --- | --- | --- |
| `aAddr` / `cAddr` / `alphaAddr` / `betaAddr` | `uint64_t` | GM 基址与实标量地址 |
| `alphaVal` / `betaVal` | `float` | Host 实标量值 |
| `n` / `k` / `lda` / `ldc` | `int32_t` | 矩阵维度与列主序前导维 |
| `uplo` / `isConjTrans` / `aType` / `scalarOnDevice` | `int32_t` | 三角模式、`OP_C` 标志、输入类型（COMPLEX64 / INT8）、标量位置 |
| `tileM` / `tileN` / `tileK` / `routeMode` | `int32_t` | 块尺寸与直算/Cube 3M 路由 |
| `triBlocks` / `usedCores` / `betaIsZero` | `int32_t` | 有效三角块总数、活跃核数与绕过读 C 标志 |

#### 3.3.3 Kernel 侧分级策略

1. **对角块特别处理**：主对角元素仅取 `Re(C_old[i,i])`（屏蔽输入 `Im(C_old[i,i])`，防止输入对角含 `NaN` 虚部经 `beta * NaN` 传播），计算 `Re(C_new[i,i]) = alpha * (P0[i,i] + P1[i,i]) + beta * Re(C_old[i,i])` 并强制 `Im(C_new[i,i]) = 0.0f`。
2. **反对称虚部与抵消防护**：对角块内若仅计算 `uplo` 侧，`Im = P2 - P0 + P1` 存在 $P_0, P_1$ 相消；全程保持 FP32 有效精度（严禁使用 HF32 截断）以通过全部 `TC_3M_*` 虚部抵消与 int8 极值专项测试。
3. **`ACL_INT8` 高效解包**：2 字节交错 `(int8 real, int8 imag)` 加载入 UB 后无损提升至 `float32`，若 `isConjTrans == 1` 则对虚部取负，再生成 `Xr + Xi` 与 `Xr - Xi`。

### 3.4 数据搬运与内存安全

1. 仅读写 `C` 的 `uplo` 三角，非 `uplo` 三角与 `ldc` padding 严禁修改。
2. 全部 GM 偏移以 `int64_t` 计算；UB 工作集严格限制在 `<= 216 KB`（248 KB 上限）、L0C 限制在 `<= 256 KB`。
3. 严格保证 `alpha == 0` 物理绕过读 `A`、`beta == 0` 物理绕过读旧 `C`。

### 3.5 精度策略

- 全程保持 FP32 计算与累加域；`ACL_INT8` 无损升为 FP32 后计算，保证 `VALUE_INT8_EXTREME` 与大 $k = 2048$ 不溢出不失真。
- 对角元素输入虚部完全忽略、输出虚部强制清零，严格满足 Hermitian 数学不变量与 `RANDOM_DIAG_IMAG` 用例要求。
- 针对 `TC_3M_*` 交替/极值抵消用例，在核内验证 `P2 - P0 + P1` 累加顺序并保持原生 FP32 尾数精度。

### 3.6 硬件资源使用

| 硬件资源 | 使用方式 | 瓶颈与优化重点 |
| --- | --- | --- |
| Ascend 950PR AI Core（Cube + Vector） | 单发射执行 Hermitian 三角 3M 融合（AIV 解交织/共轭 + Cube 3 次实数乘 + AIV 重构与对角清零） | 半三角减算 50% + 3M 减算 25% + 实数 Epilogue 更轻量 |
| L0C（256 KB） / UB（248 KB） | 利用 `DAV_3510` L0C→UB 与 UB→L1 直通交互 | 消除 GM 中转矩阵写回，提升有效计算密度 |
| MTE2 / MTE3 | `A` 突发加载（INT8 仅 2B/复数）与 `uplo` 三角写回 | 对角块单次读 `A` 同构 `Xr+Xi` 与 `Xr-Xi`，降低带宽压力 |
| GM | 仅访问 `A`、`C`，无大体积中间落盘 | 避免多次 kernel 启动和额外 HBM 带宽占用 |

## 四、可维可测分析

### 4.1 测试环境与基准

| 项目 | 计划配置 |
| --- | --- |
| 目标硬件 | Ascend 950PR（`arch35`） |
| CANN 版本 | CANN 9.1.0 及以上 |
| 精度参考 | Netlib BLAS 3.10.0 `cblas_cherk`（`Atype=ACL_INT8` 先精确升 FP32 再调 `cblas_cherk`；可对照 `cblas_zherk`），实/虚部分别比对 |
| 性能采集（正式） | `msprof op --application="./build/test/herk/cherk3m_ex/cherk3m_ex_test --gtest_filter=*TC_PF*"`（warmup 5 + 10 有效样本平均） |
| 性能交叉验证 | GTest `[PERF] case=<name> ... avg_us=<val>` + `verify_performance.py`（仅辅助回归，非正式判据） |

### 4.2 精度验收

| 指标 | 要求（`COMPLEX64` 实部/虚部按 `FLOAT32` 分量独立判定） |
| --- | --- |
| `rtol` / `atol` | $2^{-13} \approx 1.2207 \times 10^{-4}$ |
| `required_matched_ratio` | $\ge 0.99$ |
| `max_abs_error_limit` | $\le 10^{-2}$ 或 $\le 32 \times \text{ULP}$ |
| 附加一致性 | 对角虚部输入忽略、输出严格为 `0.0f`；未指定三角与 `ldc` padding 不被修改 |

### 4.3 性能目标

以下为任务包 `test_cases/gpu_baseline.csv`（200 条 `ACL_COMPLEX64` 用例，GPU kernel-only 耗时）统计与 950PR 正式验收门槛，**并非当前实测结果**：

| 指标 | 任务包基线统计（200 条 `gpu_ms`） | Ascend 950PR 正式判据（`msprof op`） |
| --- | --- | --- |
| 最小 `gpu_ms` | `0.0026 ms`（`2.6 us`） | 单 case `<= 2.5 * gpu_ms`（`>= 0.4x`） |
| 中位 `gpu_ms` | `1.0170 ms`（`1017.0 us`） | 单 case `<= 2.5 * gpu_ms`（`>= 0.4x`） |
| 最大 `gpu_ms` | `9.9341 ms`（`9.93 ms`） | 单 case `<= 2.5 * gpu_ms`（`>= 0.4x`） |
| 整体与 INT8 要求 | 全部 200 条 `ACL_COMPLEX64` + 开发者补采 `ACL_INT8` | **单 case 加速比 `>= 0.4x` 且全部性能用例加速比算术平均 `>= 0.5x`**；`ACL_INT8` 沿用 `ACL_COMPLEX64` 的 `gpu_ms` 基线补充采集并记录 |

### 4.4 功能用例设计

任务包规定精度全量 1000 条（含 4 条 `TC_3M_*` 专项用例）+ 性能子集 200 条（`ACL_COMPLEX64`）+ 补充 `ACL_INT8` 性能用例：

| 测试类别 | 覆盖点 |
| --- | --- |
| 枚举与类型 | `uplo ∈ {UPPER, LOWER}`、`trans ∈ {OP_N, OP_C}`（`OP_T` 为负向用例返回 `INVALID_ENUM`）；`Atype ∈ {ACL_COMPLEX64, ACL_INT8}` |
| 规模与填充 | `n ∈ {0..4096}`、`k ∈ {0..2048}`；`lda`/`ldc` 紧凑及 `+1/+8/+64` padding；非 `uplo` 三角与 padding 哨兵保护 |
| 3M 专项 `TC_3M_*` | 交替/极值填充下虚部抵消、`VALUE_INT8_EXTREME`（int8 极值）、`RANDOM_DIAG_IMAG`（输入对角虚部非零但输出清零） |
| 边界与标量 | 实数 `alpha ∈ {0,1,-1,±1e4}`、`beta ∈ {0,1}`；`alpha=0` 且 `A=NaN`；`beta=0` 且 `C=NaN`；`k=0 && beta!=1` |
| 负向校验 | 空句柄、非法 `uplo`、`trans = OP_T` 或非法值（`INVALID_ENUM`）、负 `n/k`、非法 `lda/ldc`、不支持 `Atype/Ctype`（`NOT_SUPPORTED`）、空指针 |

### 4.5 调试与定位能力

- Host 参数检查精准区分 `INVALID_ENUM`（含 `OP_T`）、`INVALID_VALUE` 与 `NOT_SUPPORTED`。
- `msprof op` 核查单次调用仅 1 条 kernel 记录，跟踪单 case `>= 0.4x`（尤其 `2.6 us` 极小用例）与全局均值 `>= 0.5x` 双判据。

### 4.6 兼容性与维护性

1. 新增 `aclblasCherk3mEx` 公开声明与 `include/cann_ops_blas.h` 风格一致，不改动既有非 Ex `aclblasCherk`。
2. 与 `aclblasCherkEx` 完全解耦，独立实现于 `blas/herk/arch35/cherk3m_ex_*` 与 `test/herk/cherk3m_ex/arch35/`。

## 五、交付件与计划

| 阶段 | 交付内容 | 完成标准 |
| --- | --- | --- |
| 设计阶段 | 本设计文档与设计文档 PR | 社区评审通过并合入 `cann-ops-competitions` |
| 声明与实现 | `include/cann_ops_blas.h` 新增声明 + `blas/herk/arch35/cherk3m_ex_*` 单发射 3M 实现 | `build.sh --ops=cherk3m_ex --soc=ascend950` 编译通过 |
| 精度自验 | `test/herk/cherk3m_ex/arch35/` 1000 条精度测试（含 `TC_3M_*`、`OP_T` 负向、`ACL_INT8`） | 实部/虚部 100% 满足 `rtol=atol=2^-13` 且对角虚部全为 0 |
| 性能优化 | 950PR 单发射融合、L0C→UB 直通、小规模直算与 `ACL_INT8` 补采 | 200 条性能用例单 case `>= 0.4x` 且均值 `>= 0.5x`，`ACL_INT8` 性能建档完成 |
| 验收交付 | `task_submission/` 报告日志与 `cann/ops-blas` PR | 通过社区验收并完成主仓合入 |

## 六、风险与应对

| 风险 | 影响 | 应对措施 |
| --- | --- | --- |
| 误用对称公式 $X X^T$ 或漏翻转 `OP_C` 虚部符号 | 虚部结果符号反转导致全部复数用例失败 | 严格按 Hermitian 专用分解 $P_2 = (X_r+X_i)(X_r-X_i)^T$、$\operatorname{Re} = P_0 + P_1$、$\operatorname{Im} = P_2 - P_0 + P_1$ 实现并用小矩阵逐元素对拍 |
| `beta != 0` 且输入对角虚部含 `NaN` | 若直接做 `beta * C_diag.imag` 会导致 `NaN` 残留 | 主对角仅读实部，输出虚部无条件赋 `0.0f` |
| 将 `trans = ACLBLAS_OP_T` 误放行 | 违背任务书定义域收窄要求导致负向用例 FAIL | 入口明确仅放行 `ACLBLAS_OP_N` 与 `ACLBLAS_OP_C`，`OP_T` 返回 `ACLBLAS_STATUS_INVALID_ENUM` |
| 多 kernel 拼接或小规模 `2.6 us` 超标 | 违反单发射红线或单 case `>= 0.4x` 失败 | 全程单 kernel 融合，极小 `n/k` 路由轻量直算路径 |

## 七、评审检查项

- [ ] 在 `include/cann_ops_blas.h` 新增 `aclblasCherk3mEx` 公开声明（实标量 `alpha/beta`），未依赖 `aclblasCherkEx`。
- [ ] `trans = ACLBLAS_OP_T` 明确返回 `ACLBLAS_STATUS_INVALID_ENUM`；`OP_C` 正确共轭转置。
- [ ] Hermitian 专用 3M 公式（$X X^H$）经手工验证无误，且 3 次实数乘在单次 kernel launch 内完成。
- [ ] 主对角忽略输入虚部并强制输出虚部为 `0.0f`；未指定三角与 `ldc` padding 不被写入。
- [ ] 支持 `(ACL_COMPLEX64, ACL_COMPLEX64)` 与 `(ACL_INT8, ACL_COMPLEX64)`（2 字节交错），覆盖 4 条 `TC_3M_*` 专项用例。
- [ ] 明确 Ascend 950PR 双门槛（单 case `>= 0.4x` 且均值 `>= 0.5x`）与 `ACL_INT8` 补充性能测试计划，未将目标值写为实测值。
