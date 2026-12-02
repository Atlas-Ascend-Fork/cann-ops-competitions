# 一、需求背景

## 1.1 需求来源

本项目对应昇腾社区 11 月任务“aclblasCherk3mEx算子开发（950）”，目标是在昇腾 950PR（`arch35`）NPU 上基于 `ops-blas` 开源仓新增并实现单精度复数 Hermitian 矩阵秩-k 更新（扩展版）算子 `aclblasCherk3mEx`，对标 cuBLAS `cublasCherk3mEx` 接口。

- 任务中心地址：`https://www.hiascend.com/activities/task-center/details/5f0045789d554794aca26d146e93d6b7`
- 正式任务书：`aclblasCherk3mEx_Atlas950PR_task_doc.md`
- 任务书及测试附件：`https://www.hiascend.com/p/resource/202611/81ebf8cdaf4f42ea838d68821eb60e9b.zip`（SHA-256：`7BC8AEFD57E14374C2E981F64E448B2DE38B7AC55D4718298456D9659`）

## 1.2 背景介绍

Hermitian 秩-k 更新扩展算子（CHERK3M_EX）计算：

$$C \leftarrow \alpha \cdot \operatorname{op}(A)\operatorname{op}(A)^H + \beta \cdot C$$

其中 $\alpha$、$\beta$ 为**实数（`FLOAT32`）标量**，$C$ 为 $n \times n$ Hermitian 复数矩阵（$C = C^H$），仅读写 `uplo` 指定的上三角或下三角，且**对角元素 $C(i,i)$ 的虚部在计算后强制置 0**；支持 `Atype ∈ {ACL_COMPLEX64, ACL_INT8}` 与 `Ctype = ACL_COMPLEX64`。

### 1.2.1 aclblasCherk3mEx 实现优化

`ops-blas` 仓采用句柄式（handle + stream）直调 Ascend C kernel 工程模式，不涉及 TBE、图信息库或 ACLNN executor：

- **头文件与独立性**：`include/cann_ops_blas.h` 需新增 `aclblasCherk3mEx` 声明；不得依赖尚未合入的 `aclblasCherkEx`，也不得用三次独立 GEMM 拼接，三次实数矩阵乘必须在同一次 kernel launch 内完成。
- **参考基础**：可参考 `blas/herk/arch35/cherk_host.cpp`（参数校验、`uplo` 三角处理、对角虚部清零与缩放）及 `blas/gemm/arch35/cgemm3m_host.cpp`（3M 分解与舍入），在 `blas/herk/arch35/` 新增 `cherk3m_ex_host.cpp` / `cherk3m_ex_kernel.cpp`。

### 1.2.2 标杆算子现状分析

功能与性能标杆为 cuBLAS `cublasCherk3mEx`，CPU 侧数值参考 golden 由 Netlib CBLAS `cblas_cherk`（或 FP64 `cblas_zherk` 收窄）生成。

#### 1.2.2.1 标杆支持的数据类型和数据格式

| 对象 | 数据类型 / 枚举 | 存储位置与布局 | 说明 |
| --- | --- | --- | --- |
| `alpha`、`beta` | `FLOAT32` | Host 或 Device 标量指针 | 实数标量（区别于 `csyrk3mEx` 的复数标量） |
| `A` | `ACL_COMPLEX64`（8B）或 `ACL_INT8`（交错 `int8 real, int8 imag` 2B） | Device 列主序矩阵 | `OP_N` 时 `n×k`，`OP_C` 时 `k×n`（**禁止 `OP_T`**） |
| `C` | `ACL_COMPLEX64` | Device 列主序矩阵，原地覆写 | `ldc×n`，仅读写 `uplo` 三角，对角虚部强制置 0 |

#### 1.2.2.2 标杆算子实现描述

令 $X = \operatorname{op}(A) = X_r + i X_i$（`Atype == ACL_INT8` 时先精确提升为 `float`）。因目标乘积为 Hermitian 形式 $X \cdot X^H$（对应 $B = X^H$，即 $B_r = X_r^T$、$B_i = -X_i^T$），非融合 3M 分解为：
- $P_0 = X_r X_r^T$，$P_1 = X_i X_i^T$，$P_2 = (X_r + X_i)(X_r - X_i)^T$；
- $\operatorname{Re}(X X^H) = P_0 + P_1$，$\operatorname{Im}(X X^H) = P_2 - P_0 + P_1$（即 $X_i X_r^T - X_r X_i^T$，严禁套用对称分解 $X_i X_r^T + X_r X_i^T$）。

#### 1.2.2.3 标杆算子实现流程图

```mermaid
flowchart TD
    A["入口：aclblasCherk3mEx / cublasCherk3mEx"] --> B{"结构参数与 Atype/Ctype 是否合法？（OP_T 报错）"}
    B -->|否| E["返回 INVALID_ENUM / INVALID_VALUE / NOT_SUPPORTED"]
    B -->|是| C{"n == 0？"}
    C -->|是| Z["Quick Return 成功返回"]
    C -->|否| D{"k == 0 或 alpha == 0.0f？"}
    D -->|是| S["若 beta==1.0f 返回；否则对 uplo 三角做 C=beta*C 且对角虚部置 0"]
    D -->|否| F["AIV 拆分（int8 升 FP32）得到 Xr, Xi, Xr+Xi, Xr-Xi"]
    F --> G["同次下发内执行 3 次实数矩阵乘 P0, P1, P2"]
    G --> H["按 Hermitian 3M 组合 (P0+P1)+i(P2-P0+P1)，写回 uplo 三角且对角虚部置 0"]
    S --> Z
    H --> Z
```

# 二、需求分析

## 2.1 外部组件依赖

- **基础软件栈**：CANN 9.1.0+，基于昇腾 950PR（`arch35`）的 AscendCL 与 Ascend C（AIV 拆包/提升/合并 + AIC Cube 矩阵乘）。
- **验证与采集工具**：Netlib CBLAS `cblas_cherk` / `cblas_zherk` 提供 golden；`msprof op` 采集 `Task Duration(us)` 进行 0.4×/0.5× kernel-to-kernel 性能验收。

## 2.2 内部适配模块

| 模块路径 | 现有能力 | 本次设计适配重点 |
| --- | --- | --- |
| `include/cann_ops_blas.h` | 尚无 `aclblasCherk3mEx` | 新增 `aclblasCherk3mEx` 公开声明 |
| `blas/herk/arch35/` | 已有非 Ex `cherk_host.cpp` | 新增 `cherk3m_ex_host.cpp`/`kernel.cpp`，支持 `ACL_INT8` 与单次 launch Hermitian 3M |
| `blas/common/helper/` | 提供 `syrk_host_utils.h`、`host_utils.h` | 复用实数标量读取与跨度工具 |
| `test/herk/cherk3m_ex/arch35/` | 尚无目录 | 新建测试工程并覆盖 1000 精度（含 `TC_3M_*` 与 `RANDOM_DIAG_IMAG`）+ 200 性能 |

## 2.3 需求模块设计

### 2.3.1 Ascend C 算子原型

```cpp
aclblasStatus_t aclblasCherk3mEx(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans,
    int n, int k, const float* alpha,
    const void* A, aclDataType Atype, int lda,
    const float* beta, aclblasComplex* C, aclDataType Ctype, int ldc);
```

### 2.3.2 算子相关约束

Host 侧按任务书 §2.5 顺序校验：
1. `handle == nullptr` → `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`；
2. `uplo ∉ {ACLBLAS_UPPER, ACLBLAS_LOWER}` 或 `trans ∉ {ACLBLAS_OP_N, ACLBLAS_OP_C}`（`ACLBLAS_OP_T` 必须拒绝）→ `ACLBLAS_STATUS_INVALID_ENUM`；
3. `n < 0 || k < 0` 或 `lda < max(1, trans==N ? n : k)` 或 `ldc < max(1, n)` → `ACLBLAS_STATUS_INVALID_VALUE`；
4. `Atype ∉ {ACL_COMPLEX64, ACL_INT8}` 或 `Ctype != ACL_COMPLEX64` → `ACLBLAS_STATUS_NOT_SUPPORTED`；
5. `alpha == nullptr || beta == nullptr` → `ACLBLAS_STATUS_INVALID_VALUE`；
6. `n == 0` → `ACLBLAS_STATUS_SUCCESS`（允许 `A`/`C` 为空）；
7. `C == nullptr` → `ACLBLAS_STATUS_INVALID_VALUE`；`k > 0` 且 `alpha != 0.0f` 时 `A == nullptr` → `ACLBLAS_STATUS_INVALID_VALUE`。

# 三、需求详细设计

## 3.1 调用方式

绑定流后传入参数，支持 Host 与 Device 侧 `FLOAT32` 实数标量 `alpha`/`beta`。当 `k == 0` 或 `alpha == 0.0f` 且 `beta == 1.0f` 时直接返回（不改对角）；若 `beta != 1.0f` 则仅对 `uplo` 三角执行 `C = beta * C` 并置零对角虚部。

## 3.2 需求总体设计

### 3.2.1 Host 侧设计

#### 3.2.1.1 分核策略

参考 `cherk_host.cpp` 按输出 `C` 的 `uplo` 三角块划分 AIC/AIV 核任务，避免另一半非目标三角的无效计算，各核写回区域互不重叠。

#### 3.2.1.2 数据分块和内存优化策略

按 `arch35` 片上存储与句柄 workspace 规划 `Xr`、`Xi`、`Xr+Xi`、`Xr-Xi` 及 `P0/P1/P2` 中间缓冲；`Atype == ACL_INT8` 时每复元素占 2 字节，在 AIV 拆包时直接提升为 FP32。

#### 3.2.1.3 tilingKey 规划策略

通过 Tiling 结构传递 `n`、`k`、`uplo`、`trans`、`Atype`、`lda`、`ldc`、`alpha`、`beta` 及 3M 分块参数，区分 `ACL_COMPLEX64` / `ACL_INT8` 与 `scale-only` 路径。

### 3.2.2 Kernel 侧设计

#### 3.2.2.1 Kernel 实现描述

1. **AIV 预处理**：按 `Atype` 读取交错 `COMPLEX64` 或 `INT8`（转 FP32），生成 `Xr`、`Xi`、`Xr+Xi`、`Xr-Xi`；`trans == ACLBLAS_OP_C` 时在索引与共轭符号上体现 $A^H$。
2. **AIC Hermitian 3M 矩阵乘**：在同一次 kernel launch 框架内完成 `P0`、`P1`、`P2` 三次实数矩阵乘。
3. **AIV 合并与写回**：计算 $\alpha((P_0+P_1) + i(P_2-P_0+P_1)) + \beta C_{\text{old}}$（`beta == 0.0f` 不读旧 `C`），仅写回 `uplo` 三角，**对角元素虚部强制写回 `0.0f`**。

#### 3.2.2.2 Ascend C 实现流程图

```mermaid
flowchart TD
    A["Host 校验：handle -> uplo/trans(禁OP_T) -> n/k/lda/ldc -> Atype/Ctype -> alpha/beta"] --> B{"n == 0？"}
    B -->|是| Z["返回 ACLBLAS_STATUS_SUCCESS"]
    B -->|否| C["读取实数 alpha/beta 并校验 C 非空"]
    C --> D{"k==0 或 alpha==0.0f？"}
    D -->|是| S["beta=1.0f 返回；否则对 uplo 三角缩放 C=beta*C 且置零对角虚部"]
    D -->|否| F["AIV 拆包 A（INT8 升 FP32）并生成 Hermitian 3M 因子"]
    F --> G["AIC 计算 Hermitian 3M：P0, P1, P2"]
    G --> H["AIV 组合实部 P0+P1、虚部 P2-P0+P1，写回 uplo 三角并置零对角虚部"]
    S --> I["流同步后可读"]
    H --> I
```

#### 3.2.2.3 与标杆流程的差异及原因

1. **Hermitian 3M 专用分解**：3M 舍入不同于 `cblas_cherk`，按 §3.2 混合容差验收。
2. **定义域收窄**：明确拒绝 `ACLBLAS_OP_T`（返回 `ACLBLAS_STATUS_INVALID_ENUM`），与 `ops-blas` Hermitian 算子定义域保持一致。

## 3.3 支持硬件

- **昇腾 950PR（`arch35`）**：唯一目标适配与自验证硬件。

## 3.4 算子约束限制

- 仅支持 `(ACL_COMPLEX64, ACL_COMPLEX64)` 与 `(ACL_INT8, ACL_COMPLEX64)`；禁止 `ACLBLAS_OP_T`；禁止调用未合入的 `aclblasCherkEx` 或三次独立 GEMM 拼接。
- 对角虚部计算后强制置 `0.0f`；`C` 不可与 `A` 内存重叠。

# 四、特性交叉分析

| 交叉维度 | 重点验证场景与处理策略 |
| --- | --- |
| `OP_T` 拒绝 × `OP_C` 共轭 | 验证 `trans=ACLBLAS_OP_T` 返回 `INVALID_ENUM`，`OP_C` 正确执行共轭转置 |
| `RANDOM_DIAG_IMAG` × `beta=0/1` | 注入非零对角虚部，验证更新或缩放时忽略输入虚部且输出置 0；`beta=1` 且 `alpha=0` 时保持原缓冲不变 |
| `Atype=ACL_INT8` × `TC_3M_*` | 验证 `INT8` 极值与虚部抵消场景在 `rtol=atol=2^-13` 下通过 |
| Quick Return × 不支持类型 | `n=0` 且 `Atype` 非法须先报 `ACLBLAS_STATUS_NOT_SUPPORTED` |

# 五、可维可测分析

## 5.1 精度标准/性能标准

- **用例规模**：精度全量 1000 条（含 4 条 `TC_3M_*` 专项与 `ACL_INT8` 用例）+ 性能子集 200 条。
- **精度标准**：以 `cblas_cherk` / `cblas_zherk` 为 golden，满足 `FLOAT32` 混合容差：`rtol = atol = 2^-13`、`matched_ratio >= 0.99`、`max_abs_error <= max(1e-2, 32*ULP)`。
- **性能标准**：在昇腾 950PR（`arch35`）上通过 `msprof op` 采集 `Task Duration(us)`（warmup 5 + 采样 10 取平均），要求**单 case $\le 2.5 \times \text{gpu\_ms}$（$\ge 0.4\times$）且全部性能 case 平均加速比 $\ge 0.5\times$**；`ACL_INT8` 性能沿用 `COMPLEX64` 基线补充采集。

## 5.2 兼容性分析

- 在 `include/cann_ops_blas.h` 新增 `aclblasCherk3mEx` 公开声明，独立于 `aclblasCherkEx` 与非 Ex `aclblasCherk`，不影响仓内已有算子行为。
