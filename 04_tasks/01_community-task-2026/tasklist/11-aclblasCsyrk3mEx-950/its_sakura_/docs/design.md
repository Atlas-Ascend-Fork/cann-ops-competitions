# 一、需求背景

## 1.1 需求来源

本项目对应昇腾社区 11 月任务“aclblasCsyrk3mEx算子开发（950）”，目标是在昇腾 950PR（`arch35`）NPU 上基于 `ops-blas` 开源仓新增并实现单精度复数对称矩阵秩-k 更新（扩展版）算子 `aclblasCsyrk3mEx`，对标 cuBLAS `cublasCsyrk3mEx` 接口。

- 任务中心地址：`https://www.hiascend.com/activities/task-center/details/3d67a5f992894ea8b43e472342c122e6`
- 正式任务书：`aclblasCsyrk3mEx_Atlas950PR_task_doc.md`
- 任务书及测试附件：`https://www.hiascend.com/p/resource/202611/a34a01ae360a451bb9abfcbc4421dcb5.zip`（SHA-256：`2089E8EB1E4B21F135FA969144D0C907121322774FABD0DD5B9F450B02EBCB2D`）

## 1.2 背景介绍

对称秩-k 更新扩展算子（CSYRK3M_EX）计算：

$$C \leftarrow \alpha \cdot \operatorname{op}(A)\operatorname{op}(A)^T + \beta \cdot C$$

其中 $C$ 为 $n \times n$ 对称复数矩阵（$C = C^T$），仅读写 `uplo` 指定的上三角或下三角，且**对角元素虚部为有效数据，计算后原样保留不置 0**；支持 `Atype ∈ {ACL_COMPLEX64, ACL_INT8}` 与 `Ctype = ACL_COMPLEX64`。

### 1.2.1 aclblasCsyrk3mEx 实现优化

`ops-blas` 仓采用句柄式（handle + stream）直调 Ascend C kernel 工程模式，不涉及 TBE、图信息库或 ACLNN executor：

- **头文件与独立性**：`include/cann_ops_blas.h` 需新增 `aclblasCsyrk3mEx` 声明；不得依赖同批尚未合入的 `aclblasCsyrkEx`，也不得用三次独立 GEMM 拼接，三次实数矩阵乘必须在同一次 kernel launch 内完成。
- **参考基础**：可参考 `blas/syrk/arch35/csyrk_host.cpp`（参数校验、`uplo` 三角处理、对称语义对角虚部保留与 `ReadComplexScalarsFromDevice`）及 `blas/gemm/arch35/cgemm3m_host.cpp`（3M 分解与舍入处理），在 `blas/syrk/arch35/` 新增 `csyrk3m_ex_host.cpp` / `csyrk3m_ex_kernel.cpp`。

### 1.2.2 标杆算子现状分析

功能与性能标杆为 cuBLAS `cublasCsyrk3mEx`，CPU 侧数值参考 golden 由 Netlib CBLAS `cblas_csyrk`（或 FP64 `cblas_zsyrk` 收窄）生成。

#### 1.2.2.1 标杆支持的数据类型和数据格式

| 对象 | 数据类型 / 枚举 | 存储位置与布局 | 说明 |
| --- | --- | --- | --- |
| `alpha`、`beta` | `COMPLEX64` | Host 或 Device 标量指针 | 复数标量 |
| `A` | `ACL_COMPLEX64`（8B）或 `ACL_INT8`（交错 `int8 real, int8 imag` 2B） | Device 列主序矩阵 | `OP_N` 时 `n×k`，`OP_T/C` 时 `k×n`（`OP_C` 不共轭） |
| `C` | `ACL_COMPLEX64` | Device 列主序矩阵，原地覆写 | `ldc×n`，仅读写 `uplo` 指定三角，对角虚部保留 |

#### 1.2.2.2 标杆算子实现描述

令 $X = \operatorname{op}(A) = X_r + i X_i$（`Atype == ACL_INT8` 时先将交错 `int8` 实/虚部分别精确提升为 `float`）。因目标乘积为对称形式 $X \cdot X^T$（而非 Hermitian $X \cdot X^H$），非融合 3M 分解为：
- $P_0 = X_r X_r^T$，$P_1 = X_i X_i^T$，$P_2 = (X_r + X_i)(X_r + X_i)^T$；
- $\operatorname{Re}(X X^T) = P_0 - P_1$，$\operatorname{Im}(X X^T) = P_2 - P_0 - P_1$。

#### 1.2.2.3 标杆算子实现流程图

```mermaid
flowchart TD
    A["入口：aclblasCsyrk3mEx / cublasCsyrk3mEx"] --> B{"结构参数与 Atype/Ctype 是否合法？"}
    B -->|否| E["返回 INVALID_ENUM / INVALID_VALUE / NOT_SUPPORTED"]
    B -->|是| C{"n == 0？"}
    C -->|是| Z["Quick Return 成功返回"]
    C -->|否| D{"k == 0 或 alpha == (0,0)？"}
    D -->|是| S["若 beta==(1,0) 返回；否则仅对 uplo 三角做 C=beta*C"]
    D -->|否| F["AIV 拆分（int8 升 FP32）得到 Xr, Xi, Xr+Xi"]
    F --> G["同次下发内执行 3 次实数矩阵乘 P0, P1, P2"]
    G --> H["按对称 3M 组合 (P0-P1)+i(P2-P0-P1)，写回 uplo 三角（保留对角虚部）"]
    S --> Z
    H --> Z
```

# 二、需求分析

## 2.1 外部组件依赖

- **基础软件栈**：CANN 9.1.0+，基于昇腾 950PR（`arch35`）的 AscendCL 与 Ascend C（AIV 拆包/类型提升/合并 + AIC Cube 矩阵乘）。
- **验证与采集工具**：Netlib CBLAS `cblas_csyrk` / `cblas_zsyrk` 提供 golden；`msprof op` 采集 `Task Duration(us)` 进行 0.4×/0.5× kernel-to-kernel 性能验收。

## 2.2 内部适配模块

| 模块路径 | 现有能力 | 本次设计适配重点 |
| --- | --- | --- |
| `include/cann_ops_blas.h` | 尚无 `aclblasCsyrk3mEx` | 新增 `aclblasCsyrk3mEx` 公开声明 |
| `blas/syrk/arch35/` | 已有非 Ex `csyrk_host.cpp` | 新增 `csyrk3m_ex_host.cpp`/`kernel.cpp`，支持 `ACL_INT8` 与单次 launch 对称 3M |
| `blas/common/helper/` | 提供 `syrk_host_utils.h`、`host_utils.h` | 复用标量读取与跨度工具 |
| `test/syrk/csyrk3m_ex/arch35/` | 尚无目录 | 新建测试工程并覆盖 1000 精度（含 `TC_3M_*` 与 `RANDOM_INT8`）+ 200 性能 |

## 2.3 需求模块设计

### 2.3.1 Ascend C 算子原型

```cpp
aclblasStatus_t aclblasCsyrk3mEx(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans,
    int n, int k, const aclblasComplex* alpha,
    const void* A, aclDataType Atype, int lda,
    const aclblasComplex* beta, aclblasComplex* C, aclDataType Ctype, int ldc);
```

### 2.3.2 算子相关约束

Host 侧按任务书 §2.5 顺序校验：
1. `handle == nullptr` → `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`；
2. `uplo` / `trans` 非法 → `ACLBLAS_STATUS_INVALID_ENUM`（`OP_C` 合法且等价于 `OP_T`）；
3. `n < 0 || k < 0` 或 `lda < max(1, trans==N ? n : k)` 或 `ldc < max(1, n)` → `ACLBLAS_STATUS_INVALID_VALUE`；
4. `Atype ∉ {ACL_COMPLEX64, ACL_INT8}` 或 `Ctype != ACL_COMPLEX64` → `ACLBLAS_STATUS_NOT_SUPPORTED`；
5. `alpha == nullptr || beta == nullptr` → `ACLBLAS_STATUS_INVALID_VALUE`；
6. `n == 0` → `ACLBLAS_STATUS_SUCCESS`（允许 `A`/`C` 为空）；
7. `C == nullptr` → `ACLBLAS_STATUS_INVALID_VALUE`；`k > 0` 且非零 `alpha` 时 `A == nullptr` → `ACLBLAS_STATUS_INVALID_VALUE`。

# 三、需求详细设计

## 3.1 调用方式

绑定流后传入参数，支持 Host 与 Device 侧 `alpha`/`beta` 标量（通过 `aclrtPointerGetAttributes` 解析）。当 `k == 0` 或 `alpha == (0,0)` 且 `beta == (1,0)` 时直接返回；否则单次或按阶段在同一流上异步发射 kernel，读取 `C` 前需同步流。

## 3.2 需求总体设计

### 3.2.1 Host 侧设计

#### 3.2.1.1 分核策略

参考 `csyrk_host.cpp` 的分核与三角块调度策略，按输出 `C` 的 `uplo` 三角块划分 AIC/AIV 核任务，跳过另一半非目标三角，避免无效计算与写冲突。

#### 3.2.1.2 数据分块和内存优化策略

按 `arch35` 片上存储（L1/UB）与句柄 workspace 规划 `Xr`、`Xi`、`Xr+Xi` 及 `P0/P1/P2` 中间缓冲；`Atype == ACL_INT8` 时每复元素仅占 2 字节输入，在 AIV 拆包阶段直接提升为 FP32，降低 GM 读带宽。

#### 3.2.1.3 tilingKey 规划策略

通过 Tiling 结构传递 `n`、`k`、`uplo`、`trans`、`Atype`、`lda`、`ldc`、`alpha`、`beta` 及 3M 分块参数，区分 `ACL_COMPLEX64` 与 `ACL_INT8` 预处理路径及 `scale-only` 路径。

### 3.2.2 Kernel 侧设计

#### 3.2.2.1 Kernel 实现描述

1. **AIV 预处理**：按 `Atype` 读取交错 `COMPLEX64` 或交错 `INT8`（转 FP32），拆分为 `Xr`、`Xi` 与 `Xr+Xi`；`OP_T`/`OP_C` 均按纯转置索引（不共轭）。
2. **AIC 对称 3M 矩阵乘**：在同一次 kernel launch 框架内完成 `P0`、`P1`、`P2` 三次实数矩阵乘（严禁套用 Hermitian `X·X^H` 分解）。
3. **AIV 合并与写回**：计算 $\alpha((P_0-P_1) + i(P_2-P_0-P_1)) + \beta C_{\text{old}}$（`beta == (0,0)` 不读旧 `C`），仅写回 `uplo` 三角，**保留对角元素实部与虚部**。

#### 3.2.2.2 Ascend C 实现流程图

```mermaid
flowchart TD
    A["Host 校验：handle -> uplo/trans -> n/k/lda/ldc -> Atype/Ctype -> alpha/beta"] --> B{"n == 0？"}
    B -->|是| Z["返回 ACLBLAS_STATUS_SUCCESS"]
    B -->|否| C["读取 alpha/beta 并校验 C 非空"]
    C --> D{"k==0 或 alpha==(0,0)？"}
    D -->|是| S["beta=(1,0) 直接返回；否则仅对 uplo 三角缩放 C=beta*C"]
    D -->|否| F["AIV 拆包 A（INT8 升 FP32）并生成 Xr, Xi, Xr+Xi"]
    F --> G["AIC 计算对称 3M：P0, P1, P2"]
    G --> H["AIV 组合实部 P0-P1、虚部 P2-P0-P1，写回 uplo 三角（不置零对角虚部）"]
    S --> I["流同步后可读"]
    H --> I
```

#### 3.2.2.3 与标杆流程的差异及原因

1. **对称 3M 专用分解**：3M 舍入不同于 `cblas_csyrk`，按 §3.2 混合容差验收。
2. **错误码区分**：非法枚举返回 `ACLBLAS_STATUS_INVALID_ENUM`，不支持类型组合返回 `ACLBLAS_STATUS_NOT_SUPPORTED`。

## 3.3 支持硬件

- **昇腾 950PR（`arch35`）**：唯一目标适配与自验证硬件。

## 3.4 算子约束限制

- 仅支持 `(ACL_COMPLEX64, ACL_COMPLEX64)` 与 `(ACL_INT8, ACL_COMPLEX64)`；禁止调用未合入的 `aclblasCsyrkEx` 或三次独立 GEMM 拼接。
- `OP_C` 按 `OP_T` 等价处理，对角虚部不置 0；`C` 不可与 `A` 内存重叠。

# 四、特性交叉分析

| 交叉维度 | 重点验证场景与处理策略 |
| --- | --- |
| `OP_C` × 对称语义 × 对角虚部 | 验证 `OP_C` 与 `OP_T` 结果一致且 `RANDOM_DIAG_IMAG` 对角虚部被保留不置 0 |
| `Atype=ACL_INT8` × `VALUE_INT8_EXTREME` | 验证交错 `(int8 real, int8 imag)` 精确提升至 FP32 及极值不溢出 |
| `TC_3M_*` 专项 × 容差边界 | 验证实/虚部抵消与 3M 舍入在 `rtol=atol=2^-13` 范围内通过 |
| Quick Return × 不支持类型 | `n=0` 且 `Atype` 非法须先报 `ACLBLAS_STATUS_NOT_SUPPORTED` |

# 五、可维可测分析

## 5.1 精度标准/性能标准

- **用例规模**：精度全量 1000 条（含 4 条 `TC_3M_*` 专项与 `ACL_INT8` 用例）+ 性能子集 200 条。
- **精度标准**：以 `cblas_csyrk` / `cblas_zsyrk` 为 golden，满足 `FLOAT32` 混合容差：`rtol = atol = 2^-13`、`matched_ratio >= 0.99`、`max_abs_error <= max(1e-2, 32*ULP)`。
- **性能标准**：在昇腾 950PR（`arch35`）上通过 `msprof op` 采集 `Task Duration(us)`（warmup 5 + 采样 10 取平均），要求**单 case $\le 2.5 \times \text{gpu\_ms}$（$\ge 0.4\times$）且全部性能 case 平均加速比 $\ge 0.5\times$**；`ACL_INT8` 性能沿用 `COMPLEX64` 基线补充采集。

## 5.2 兼容性分析

- 在 `include/cann_ops_blas.h` 新增 `aclblasCsyrk3mEx` 公开声明，完全独立于 `aclblasCsyrkEx` 与非 Ex `aclblasCsyrk`，不影响仓内已有算子行为。
