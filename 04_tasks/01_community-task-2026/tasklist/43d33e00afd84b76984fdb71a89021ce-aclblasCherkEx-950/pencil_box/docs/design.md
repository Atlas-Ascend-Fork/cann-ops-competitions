# 需求背景（required）

## 需求来源

本设计文档对应 **CANN 社区任务 2026《CANN训练营创智学院-aclblasCherkEx算子开发（950）》**（任务编号 `43d33e00afd84b76984fdb71a89021ce`）。任务目标为在昇腾 950PR（`arch35`）硬件上，基于昇腾 `ops-blas` 开源仓（https://gitcode.com/cann/ops-blas ）句柄式直调工程框架，使用 Ascend C 实现单精度复数 Hermitian 矩阵秩-k 更新扩展算子 `aclblasCherkEx`，全面对标 cuBLAS `cublasCherkEx` 与 Netlib BLAS `cherk` 语义。

## 背景介绍

### aclblasCherkEx 算子实现背景

Hermitian 矩阵秩-k 更新（HERK）是信号处理、无线通信协方差矩阵估计、特征值求解与科学计算中的核心 Level-3 BLAS 算子。`ops-blas` 仓内已有面向单精度复数（`ACL_COMPLEX64`）的非 Ex 接口 `aclblasCherk`（`blas/herk/arch35/`）以及 `aclblasCsyrk` 的融合四路实数 Cube GEMM 驱动（`blas/syrk/arch35/csyrk_cube_kernel.cpp`、`csyrk_gemm_fused.h`）。

`aclblasCherkEx` 在此基础上提供扩展数据类型入口，核心增量包括：

1. **新增公共 API 与数据类型结构体**：在 `include/cann_ops_blas.h` 新增 `aclblasCherkEx` 13 参数接口声明；在 `include/cann_ops_blas_common.h` 新增交错存储的 2 字节复数整型结构体 `aclblasComplexInt8`（对应 `Atype = ACL_INT8` / cuBLAS `CUDA_C_8I`）。
2. **运行时类型组合校验与多路径调度**：支持 `(ACL_COMPLEX64, ACL_COMPLEX64)` 与 `(ACL_INT8, ACL_COMPLEX64)` 两种 `Atype/Ctype` 组合；针对小规模、短 K 浅层、中等 K 交错 Gram、中长 K HF32 残差补偿 Cube、超长 K 检查点分段误差修正及常规大矩阵实现自适应多路径调度。
3. **代码组织与仓内复用架构**：算子对外入口位于 `blas/herk/arch35/cherk_ex_host.cpp`，测试工程与 CSV 用例位于 `test/herk/cherk_ex/arch35/`；底层复数秩-k 四平面融合 Cube 内核及共享调度/向量模块统一复用 `blas/syrk/arch35/`（`csyrk_cube_kernel.cpp`、`csyrk_gemm_fused.h`、`csyrk_hf32_residual.h` 与 `complex_rankk_ex*.h/cpp`）及 `test/utils/rankk_ex_*.h`，避免在 `blas/herk/arch35/` 中重复拷贝大型 Cube 模板代码，同时完全保持既有 `aclblasCsyrk` 与 `aclblasCherk` 行为兼容。

### aclblasCherkEx 算子接口与能力分析

函数原型如下（与 cuBLAS `cublasCherkEx` 逐参数对应）：

```cpp
aclblasStatus_t aclblasCherkEx(
    aclblasHandle_t handle,
    aclblasFillMode_t uplo,
    aclblasOperation_t trans,
    int n,
    int k,
    const float* alpha,
    const void* A,
    aclDataType Atype,
    int lda,
    const float* beta,
    aclblasComplex* C,
    aclDataType Ctype,
    int ldc);
```

参数定义与约束如下：

| 参数 | 参数含义 | 输入/输出/属性 | 数据类型 | 支持数据类型 | 约束与异常行为 | 形状 |
| --- | --- | --- | --- | --- | --- | --- |
| `handle` | ops-blas 库上下文句柄，携带 stream 与工作区 | 输入 | `aclblasHandle_t` | 有效句柄指针 | 为 `nullptr` 时返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` | 标量句柄 |
| `uplo` | 矩阵 `C` 的存储三角模式 | 属性 | `aclblasFillMode_t` | `ACLBLAS_UPPER`、`ACLBLAS_LOWER` | 非上述枚举返回 `ACLBLAS_STATUS_INVALID_ENUM` | 属性 |
| `trans` | `op(A)` 的变换模式 | 属性 | `aclblasOperation_t` | `ACLBLAS_OP_N`、`ACLBLAS_OP_C` | 取 `ACLBLAS_OP_T` 或其他非法值返回 `ACLBLAS_STATUS_INVALID_ENUM`（按 HERK 定义域收窄，属有意差异） | 属性 |
| `n` | Hermitian 矩阵 `C` 的阶数 | 属性 | `int` | 非负整数 | `n < 0` 返回 `ACLBLAS_STATUS_INVALID_VALUE`；`n = 0` 为合法 no-op（不豁免结构参数校验） | 属性 |
| `k` | 秩-k 更新的归约维度 | 属性 | `int` | 非负整数 | `k < 0` 返回 `ACLBLAS_STATUS_INVALID_VALUE`；`k = 0` 仅按 `beta` 处理 `C` | 属性 |
| `alpha` | 实数标量乘数 `alpha` | 输入 | `const float*` | `FLOAT32`（Host 或 Device 指针） | 为 `nullptr` 返回 `ACLBLAS_STATUS_INVALID_VALUE` | 标量 |
| `A` | 输入列主序复矩阵 `A` | 输入 | `const void*` | `ACL_COMPLEX64`（8B/元）、`ACL_INT8`（`aclblasComplexInt8`，2B/元） | `n > 0 && k > 0` 时为 `nullptr` 返回 `ACLBLAS_STATUS_INVALID_VALUE` | `trans=N` 时 `lda × k`；`trans=C` 时 `lda × n` |
| `Atype` | 矩阵 `A` 的数据类型枚举 | 属性 | `aclDataType` | `ACL_COMPLEX64`、`ACL_INT8` | 不在支持集返回 `ACLBLAS_STATUS_NOT_SUPPORTED` | 属性 |
| `lda` | 矩阵 `A` 的前导维度（按复元素计） | 属性 | `int` | 正整数 | `trans=N` 时 `lda >= max(1, n)`；`trans=C` 时 `lda >= max(1, k)`；否则返回 `ACLBLAS_STATUS_INVALID_VALUE` | 属性 |
| `beta` | 实数标量乘数 `beta` | 输入 | `const float*` | `FLOAT32`（Host 或 Device 指针） | 为 `nullptr` 返回 `ACLBLAS_STATUS_INVALID_VALUE` | 标量 |
| `C` | 原地更新的列主序 Hermitian 复矩阵 `C` | 输入/输出 | `aclblasComplex*` | `ACL_COMPLEX64`（8B/元） | `n > 0` 时为 `nullptr` 返回 `ACLBLAS_STATUS_INVALID_VALUE`；仅更新 `uplo` 三角，对角虚部置 `+0.0f` | `ldc × n`（逻辑 `n × n`） |
| `Ctype` | 矩阵 `C` 的数据类型枚举 | 属性 | `aclDataType` | `ACL_COMPLEX64` | 非 `ACL_COMPLEX64` 返回 `ACLBLAS_STATUS_NOT_SUPPORTED` | 属性 |
| `ldc` | 矩阵 `C` 的前导维度（按复元素计） | 属性 | `int` | 正整数 | `ldc < max(1, n)` 返回 `ACLBLAS_STATUS_INVALID_VALUE` | 属性 |

计算公式：

$$C = \alpha \cdot \operatorname{op}(A)\operatorname{op}(A)^H + \beta \cdot C$$

### aclblasCherkEx 算子功能分析

- **核心功能**：计算 $C \leftarrow \alpha \cdot \operatorname{op}(A)\operatorname{op}(A)^H + \beta \cdot C$，其中 `alpha`、`beta` 为实数 `float` 标量；`trans = ACLBLAS_OP_N` 时 $\operatorname{op}(A) = A$，`trans = ACLBLAS_OP_C` 时 $\operatorname{op}(A) = A^H$。
- **输入**：`handle`、`uplo`、`trans`、`n`、`k`、`alpha`、`A`、`Atype`、`lda`、`beta`、`C`（旧值）、`Ctype`、`ldc`。
- **输出**：原地覆写 `C` 的 `uplo` 指定三角（含对角线）；对角元素虚部强制置为 `+0.0f`；未选中的另一三角及每列超出 `n` 的 `ldc` 填充区严格保持原值不改写。
- **支持数据类型组合**：`(Atype=ACL_COMPLEX64, Ctype=ACL_COMPLEX64)` 与 `(Atype=ACL_INT8, Ctype=ACL_COMPLEX64)`，其中 `ACL_INT8` 按 `aclblasComplexInt8{int8_t real; int8_t imag;}` 交错 2 字节存储并无损提升至 `FP32` 参与计算。
- **支持广播**：不支持（矩阵参数按 BLAS 列主序及前导维度语义独立访问）。

---

# 需求分析（required）

## 需求描述

在昇腾 950PR（`arch35`）硬件平台上，使用 Ascend C 编程语言与 `ops-blas` 句柄式直调框架实现 `aclblasCherkEx` 算子，完整支持 `ACL_COMPLEX64` 与交错 `ACL_INT8`（`aclblasComplexInt8`）输入、列主序带 `lda`/`ldc` 填充布局、Host/Device 双指针模式实数标量及全量边界与异常校验；同时满足生态算子精度标准与对标 GPU `cublasCherkEx` 的 kernel-to-kernel 性能要求。

## 需求拆解

1. **接口与类型扩展**：在 `include/cann_ops_blas.h` 新增 `aclblasCherkEx` 声明，在 `include/cann_ops_blas_common.h` 新增 2 字节交错结构体 `aclblasComplexInt8`，并完善 `blas/herk/README.md` 接口文档。
2. **参数校验与特殊语义对齐**：严格按任务书 §2.5 校验顺序完成参数合法性校验；支持 `n = 0` 结构校验后 quick return、`k = 0` 或 `alpha = 0` 时 `beta = 1` quick return / `beta ≠ 1` 纯缩放、`beta = 0` 不读取 `C` 旧值（屏蔽旧值中的 `NaN/Inf`）、输入对角虚部非零时自动忽略并将输出对角虚部置 `0`。
3. **精度保障（含大 K 累加与极端数值）**：实部、虚部分别满足 FLOAT32 混合容差标准（`atol = rtol = 2^-13`、`matched_ratio ≥ 0.99`、`max_abs_error ≤ max(1e-2, 32·ULP)`）；针对 `k` 高达 2048–4096 时的浮点舍入累积、HF32 乘法截断误差及 `NaN/Inf` 传播问题，设计 HF32 残差补偿、检查点分段修正、对角范数安全门控与非有限值参考顺序回退机制。
4. **全尺寸高性能调度**：覆盖小矩阵低延迟（`n ≤ 128`）、浅层共轭转置（`k = 8`）、中等 K 交错 Gram（`8 < k < 64`）、大矩阵融合四路 Cube 及超长 K 分段路径，在 200 条官方性能用例上确保单用例相对 GPU `cublasCherkEx` kernel 加速比 ≥ 0.4×、全量算术平均 ≥ 0.5×。
5. **可测性与自动化自验证**：在 `test/herk/cherk_ex/arch35/` 落地 GTest 测试工程与 1200 条官方 CSV（1000 精度 + 200 性能），补充非对齐用户工作区、Device 标量指针、类型与错误优先级专项用例，完成 950PR 实机精度与 `msprof op` 性能闭环。

---

# 详细设计（required）

## 算子分析

### 数学公式

设 $X = \operatorname{op}(A) \in \mathbb{C}^{n \times k}$，按实部、虚部分解为 $X = R + iI$（其中 `trans = ACLBLAS_OP_N` 时 $X = A$；`trans = ACLBLAS_OP_C` 时 $X = A^H$，记原矩阵 $A$ 的实、虚平面为 $A_r, A_i$，则 $X = A_r^T - iA_i^T$）。

Hermitian 秩-k 更新 $C \leftarrow \alpha X X^H + \beta C$ 的分量形式为：

- **当 `trans = ACLBLAS_OP_N`**（计算 $\alpha A A^H + \beta C$）：
  - $\operatorname{Re}(A A^H) = A_r A_r^T + A_i A_i^T$
  - $\operatorname{Im}(A A^H) = A_i A_r^T - A_r A_i^T$
- **当 `trans = ACLBLAS_OP_C`**（计算 $\alpha A^H A + \beta C$）：
  - $\operatorname{Re}(A^H A) = A_r^T A_r + A_i^T A_i$
  - $\operatorname{Im}(A^H A) = A_r^T A_i - A_i^T A_r$
- **更新规则**（仅对满足 `uplo` 条件的 $(row, col)$ 位置，即 `UPPER` 时 $row \le col$，`LOWER` 时 $row \ge col$）：
  - 非对角元素（$row \ne col$）：$C_{row,col} \leftarrow \alpha \cdot (X X^H)_{row,col} + \beta \cdot C_{row,col}$
  - 对角元素（$row = col$）：$\operatorname{Re}(C_{row,row}) \leftarrow \alpha \cdot \operatorname{Re}((X X^H)_{row,row}) + \beta \cdot \operatorname{Re}(C_{row,row})$，$\operatorname{Im}(C_{row,row}) \leftarrow +0.0\text{f}$
  - 当 $\beta = 0$ 时直接写回 $\alpha \cdot (X X^H)_{row,col}$，不读取 $C$ 旧值参与乘加。

### 支持数据类型

| 组合编号 | `Atype` | `A` 物理元素布局 | `Ctype` | `alpha` / `beta` | 内部计算精度域 |
| --- | --- | --- | --- | --- | --- |
| 1 | `ACL_COMPLEX64` | `aclblasComplex`（`float real, float imag`，8 字节） | `ACL_COMPLEX64` | `FLOAT32` 实数 | FP32 / HF32x3 残差补偿（FP32 累加） |
| 2 | `ACL_INT8` | `aclblasComplexInt8`（`int8_t real, int8_t imag`，2 字节交错） | `ACL_COMPLEX64` | `FLOAT32` 实数 | 精确升至 FP32（HF32 无损表示 int8，FP32 累加） |

### 支持形状

- 矩阵阶数与秩：$n \ge 0$，$k \ge 0$（运行时动态传参，支持任意奇数、素数、非 2 的幂及大尺寸如 $n, k \le 4096$）。
- 存储格式：列主序二维矩阵（ND），支持紧凑前导维度及任意合法 padding：
  - `trans = ACLBLAS_OP_N`：$A$ 为 $lda \times k$，$lda \ge \max(1, n)$；
  - `trans = ACLBLAS_OP_C`：$A$ 为 $lda \times n$，$lda \ge \max(1, k)$；
  - $C$ 为 $ldc \times n$，$ldc \ge \max(1, n)$。
- 不支持多维 Batch 与广播。

---

## 算子实现

### 实现方案

#### host 侧设计

##### 1. 参数校验与标量读取顺序

Host 入口 `blas/herk/arch35/cherk_ex_host.cpp` 委托至 `rankk_ex::Run<float>`（`blas/syrk/arch35/complex_rankk_ex_host.h`），严格按以下顺序校验：

1. `handle == nullptr` → `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`；
2. `n < 0 || k < 0` → `ACLBLAS_STATUS_INVALID_VALUE`；
3. `uplo ∉ {ACLBLAS_UPPER, ACLBLAS_LOWER}` → `ACLBLAS_STATUS_INVALID_ENUM`；
4. `trans ∉ {ACLBLAS_OP_N, ACLBLAS_OP_C}`（含 `ACLBLAS_OP_T`）→ `ACLBLAS_STATUS_INVALID_ENUM`；
5. `lda < max(rows, 1) || ldc < max(n, 1) || alpha == nullptr || beta == nullptr` → `ACLBLAS_STATUS_INVALID_VALUE`（`rows = (trans == N) ? n : k`）；
6. `(Atype ∉ {ACL_COMPLEX64, ACL_INT8}) || Ctype != ACL_COMPLEX64` → `ACLBLAS_STATUS_NOT_SUPPORTED`；
7. `n == 0` → 直接返回 `ACLBLAS_STATUS_SUCCESS`（不校验 `A`/`C` 指针，不启动 kernel）；
8. `C == nullptr || (k > 0 && A == nullptr)` → `ACLBLAS_STATUS_INVALID_VALUE`；
9. 调用 `ReadScalars`：通过 `CheckPtrLocation` 分别判断 `alpha`、`beta` 位于 Host 还是 Device 内存；若任一为 Device 指针，先调用 `aclrtSynchronizeStream(h->stream)` 确保上游写入可见，再执行同步 D2H 拷贝读出标量；若均为 Host 指针则直接解引用（零同步开销）；
10. 若 `(k == 0 || alpha == 0.0f) && beta == 1.0f`，直接 quick return 返回 `ACLBLAS_STATUS_SUCCESS`。

##### 2. Tiling 与多路径自适应调度策略

Host 根据 `n`、`k`、`trans`、`Atype`、`alpha`、`beta`、AIC/AIV 物理核数以及对齐后的有效工作区容量 `capacity`（以 `float` 元素数计），按优先级分派至最优执行路径：

| 优先级 | 执行路径 | 核心触发条件 | 调用核函数序列 | 工作区需求（floats） | 设计目的 |
| --- | --- | --- | --- | --- | --- |
| P0 | Quick Return | `n == 0` 或 `(k == 0 \|\| α == 0) && β == 1` | 无 | `0` | 零内核开销快速返回 |
| P1 | Shallow Conjugate Vector | `trans=C`, `COMPLEX64`, `k=8, lda=8`, `256≤n≤1280`, `α=1, β=0` | `rankk_ex_update` | `0` | 针对浅 K 共轭转置直算，避免拆平面与 Cube 启动开销 |
| P2 | Short Panel Vector | `trans=N`, `COMPLEX64`, `16≤n≤256`, `n%64==0 \|\| (n≤32 && n%8==0)`, `lda==n`, `0<k≤128`, `n·k≤16384`, `α=1, β=0` | `rankk_ex_update`（UB `ShortPanelDot` / `SmallColumns`） | `0` | UB 驻留短面板向量点积，消除片外工作区往返 |
| P3 | Warp-Level Short Dot | `COMPLEX64`, `((16≤n≤32 && k≤64) \|\| (trans=N && 32≤n≤128 && k≤128))`, `α=1, β=0` | `rankk_ex_update` | `0` | 单核低 warp 并发降低短内积尾延迟 |
| P4 | Interleaved Real Gram Cube | `trans=N`, `COMPLEX64`, `256≤n≤1024`, `8<k<64`, `lda%4==0`, `A` 32B / `C` 8B 对齐, `α=1, β=0`, 空间足够 | `rankk_ex_interleaved_gram` → `rankk_ex_update` | `align8(2n) × 2n` | 利用列主序交错复矩阵等价 `2n×k` 实矩阵的特性，省去 Pack 阶段一步由 Cube 算出 Gram 块 |
| P5 | Long-K Checkpoint Two-Stage Cube | `COMPLEX64`, `n≥256`, `3072<k≤4096`, `α=1, β=0`, `cubes≥4`, 空间足够 | `rankk_ex_pack_checkpoints` → `csyrk_cube_kernel_do`（前段）→ `csyrk_cube_kernel_do`（后段）→ `rankk_ex_finish_checkpoints` | `8n² + 4(front+back) + striped` | 将长 K 按 256 对齐拆成双检查点 HF32x3 Cube，UB 内筛选并按参考顺序修正风险元素，兼顾大 K 精度与吞吐 |
| P6 | Long-K Prefix Panels / Ordered | `COMPLEX64`, `k≥2048` 且未命中 P5/补偿 Cube, `α=1, β=0` | `rankk_ex_pack_prefix_panels` + Cube + `rankk_ex_finish_prefix_panels`（或 `PackHermitian` + `OrderedHermitian`） | `4(headPlane+n²)+tail` 或 `2·planeLd·k` | 对超长 K 保持尾部按参考顺序累加，严控舍入漂移 |
| P7 | Four-Plane Fused Cube + Update | 非跳过、`!orderedInt8`、`cubes≥4`、`n>16`、`k>8`（或 `trans=C, n≥256, k≥4`）、空间足够 | `rankk_ex_pack` → `csyrk_cube_kernel_do` → `rankk_ex_update` | `2·plane + 4n²`（常规/INT8）或 `4·plane + 4n²`（HF32 残差补偿，`256≤n, 64≤k≤2688, α=1, β=0`） | 通用大中规模高吞吐主路径；`INT8` 启用无损 HF32 输入，`COMPLEX64` 中等 K 启用 HF32x3 残差补偿 |
| P8 | Direct AIV / Pure Scale / Ordered INT8 | `k=0 \|\| α=0`、`n≤16`、`orderedInt8`（`trans=N && INT8 && β≠0`）或工作区不足 | `rankk_ex_update` | `0` | 纯 `beta` 缩放、小尺寸（`smallUnit` 32-lane）、`INT8` 非零 `beta` 逐列舍入对齐与无工作区安全兜底 |

##### 3. 分核策略

遵循优先满核、避免空核与小矩阵过度切分的原则：

- **AIV 分核**：通过 `GetAivCoreCount()` 获取可用向量核数 `vec`。
  - `rankk_ex_pack` 按每核 256 线程切分平面元素：`blocks = min(vec, ceil(plane / 256))`；
  - `rankk_ex_update` 通用路径按 `lanes = smallUnit ? 32 : 256` 切分输出矩阵：`blocks = min(vec, ceil(n² / lanes))`；
  - `Short Panel` 路径按 `min(vec, ceil(n/64) × n)` 分配；`Warp-Level` 路径按 `rowLanes = nonTrans ? 4 : 2`、`groups = ceil(n / rowLanes) × n`、`min(vec, ceil(groups / 8))` 分配；
  - `Long-K` 打包/修正与 `Interleaved Gram` 后处理均按 `vec` 满核并发，并在核内以三角 tile/列步进实现核间负载均衡。
- **AIC 分核**：通过 `GetAicCoreCount()` 获取可用矩阵核数 `cubes`。
  - `csyrk_cube_kernel_do` 按 64×64 输出分块网格数 `tileSide = ceil(n / 64)` 计算 `usedCoreNum = min(cubes, max(4, tileSide²))`，既保证至少 4 核以进入固定 64×64 融合四路驱动，又不在小矩阵上浪费过多空核；
  - `rankk_ex_interleaved_gram` 按 128×128 输出 tile 网格向 `cubes` 满核动态派发三角块。

##### 4. 数据分块和内存优化策略

- **片外工作区对齐与防溢出**：
  - 若使用用户注入工作区（`AclblasWorkspaceOwner::User`），Host 先计算相对 32 字节边界的对齐偏移 `prefix`，并从可用字节数中扣除 `prefix`；默认工作区按需经 `EnsureDefaultWorkspace` 申请，受 `ACLBLAS_MAX_WORKSPACE_SIZE` 上限保护；
  - 所有平面与缓冲大小均使用 `uint64_t` 运算（避免 `n × k`、`n × n` 32 位整型溢出），输入平面前导维向上对齐至 8 个 `float`（32 字节）：`packedLd = (rows + 7) & ~7u`。
- **Cube 侧片上缓冲复用**：
  - `csyrk_cube_kernel_do` 复用 `csyrk_gemm_fused.h` 的 64×64 融合四路驱动，通过 `triangleMode`（`1 = UPPER, 2 = LOWER`）跳过非目标三角的完整 64×64 tile，计算量减半；
  - 对 `ACL_INT8` 输入，每个 `[-128, 127]` 整数均可被 HF32（10-bit 尾数）无损表示，Cube 直接开启 HF32 乘加 + FP32 累加（无需低位残差平面）；对 `ACL_COMPLEX64` 中长 K 路径（`64 ≤ k ≤ 2688` 及检查点路径），通过 `CsyrkHf32Residual` 拆分高位 `xh` 与残差 `xl = x - round_hf32(x)`，在 Cube 侧执行三项 HF32 乘加（`xh·yh + xl·yh + xh·yl`）达到接近 FP32 的精度同时保持 HF32 吞吐。
- **UB 空间规划与双缓冲**：
  - **DMA 三角合并（`DmaMergeTriangle`）**：当 `n ≥ 1024` 且为单元缩放时，以 `MERGE_TILE = 1024`（双缓冲槽 `2 × (6 × 1024 + 64)` floats）通过 `DataCopyPad` 批量搬入 4 平面分片，在 UB 内使用 SIMD `MergePlaneVector` 向量合成复数实虚部并批量写回 `C`，大幅降低非连续标量访存；`n < 1024` 时采用紧凑三角合并以减少流水线建立成本；
  - **长 K 检查点修正（`rankk_ex_finish_checkpoints`）**：UB 静态分配 `CHECKPOINT_LOCAL_FLOATS`（编译期 `static_assert <= 192 KiB`），单批处理 `CHECKPOINT_ROW_BATCH = 1024` 行，在容量允许时双缓冲预取下一行条纹面板，结合 `CheckpointExclusive` 前缀规约在 UB 内完成风险元素重算；
  - **对角线安全门控（`VectorDiagonal` + `TryCubeNormTile`）**：对角块以 `DIAG_ROWS = 16, DIAG_K = 128` 分块；先检查 Cube 对角累加值 `norm = RR_ii + II_ii` 是否满足 `norm >= 0 && (2k + 8) * 2^-24 * norm <= 0.009f`，满足时直接复用并写 `imag = +0.0f`，否则自动回退至 UB 向量参考顺序累加。

##### 5. 调度参数规划策略

本算子采用 `ops-blas` 句柄式核函数直调架构，通过轻量级值传递结构 `rankk_ex::Params` 与 `CsyrkCubeTilingData` 替代传统框架中的单一整数 `tilingkey`：

- `rankk_ex::Params`：`{n, k, lda, ldc, planeLd, nonTrans, upper, int8, hermitian, alphaRe, alphaIm, betaRe, betaIm, cubePrefixK, interleavedGram}`；
- `CsyrkCubeTilingData`：`{n, k, isTransN, usedCoreNum, arLdc, tempLdc, triangleMode, hf32}`。

不同路径直接对应独立的 `__global__ __aicore__` 入口函数，避免在单一核函数内叠加全部路径导致寄存器压力增大。

#### kernel 侧设计

Kernel 侧按 **Pack（输入重排/类型转换）→ Cube（四路/Gram 矩阵乘）→ Update/Finish（三角合并、对角处理与异常修正）** 三阶段协同执行：

1. **Pack 阶段（`rankk_ex_pack` / `rankk_ex_pack_checkpoints` / `rankk_ex_pack_prefix_panels`）**：
   - 每个 AIV Block 使用 256 逻辑线程（`LAUNCH_BOUND(256)`），相邻线程沿同一列的连续行合并读取 GM 中的 `A`，跳过 `lda` padding，尾部对齐补零；
   - `Atype = ACL_INT8` 时读取 `aclblasComplexInt8` 并符号扩展无损转换为 `float` 写入实/虚平面；
   - 启用残差补偿时同步计算 `CsyrkHf32Residual`（对 `NaN/Inf` 残差置 `0.0f`）写入低位平面。
2. **Cube 阶段（`csyrk_cube_kernel_do` / `rankk_ex_interleaved_gram`）**：
   - 四平面模式输出 $RR^T, II^T, RI^T, IR^T$ 四份 `n × n` FP32 暂存平面（仅写 `uplo` 覆盖的 64×64 tile）；
   - 交错 Gram 模式直接将 `trans=N` 的复矩阵 `A` 视作 `2n × k` 实矩阵，按 128×128 tile 计算实数 Gram 矩阵。
3. **Update / Finish 阶段（`rankk_ex_update` / `rankk_ex_finish_checkpoints` / `rankk_ex_finish_prefix_panels` / `rankk_ex_ordered_hermitian`）**：
   - 严格过滤 `uplo`（`UPPER`: `row <= col`；`LOWER`: `row >= col`），使用 64 位偏移 `2 * (uint64_t(col) * ldc + row)` 读写 `C`，保证非目标三角与 `ldc` 填充区绝对不被改写；
   - 合成实部 `RR + II`，虚部 `trans=N` 时为 `IR - RI`、`trans=C` 时为 `RI - IR`；乘以 `alpha`，`beta != 0` 时累加 `beta * C_old`，`beta == 0` 时直接覆写新值；对角元素虚部强制写 `+0.0f`；
   - **非有限值参考回退**：当合并结果出现 `NaN/Inf`（或 `orderedInt8`、长 K 风险筛选命中）时，按 Netlib BLAS 3.10.0（Fortran 复数乘法与实数提升语义）逐项从原始输入重算该元素，确保 IEEE-754 边界行为与参考库完全一致。

**算子执行流程图**：

```mermaid
flowchart TD
    A["Host 入口: aclblasCherkEx"] --> B["参数校验 (handle/n/k/uplo/trans/lda/ldc/alpha/beta/Atype/Ctype)"]
    B -->|参数非法| E1["返回对应错误码 (HANDLE_IS_NULLPTR / INVALID_ENUM / INVALID_VALUE / NOT_SUPPORTED)"]
    B -->|n == 0| E2["合法 no-op, 返回 SUCCESS"]
    B -->|n > 0| C["校验 A/C 指针 & ReadScalars (自动探测 Host/Device 标量)"]
    C -->|(k==0 或 alpha==0) 且 beta==1| E2
    C -->|有效计算| D{"Host 自适应路径分派"}
    D -->|纯 beta 缩放 / 小尺寸 / orderedInt8 / 浅K / 短面板 / Warp| K1["AIV 直算: rankk_ex_update (0 工作区)"]
    D -->|trans=N, 256<=n<=1024, 8<k<64, alpha=1, beta=0| K2["Interleaved Gram: rankk_ex_interleaved_gram (Cube) -> rankk_ex_update (AIV)"]
    D -->|COMPLEX64, n>=256, 3072<k<=4096, alpha=1, beta=0| K3["Long-K Checkpoint: rankk_ex_pack_checkpoints -> 双段 HF32x3 Cube -> rankk_ex_finish_checkpoints (UB 风险修正)"]
    D -->|其余 k>=2048 长K| K4["Long-K Prefix/Ordered: PackPrefixPanels + Cube + FinishPrefixPanels / OrderedHermitian"]
    D -->|常规大中规模 (COMPLEX64 / INT8)| K5["四平面主路径: rankk_ex_pack (AIV) -> csyrk_cube_kernel_do (64x64 融合四路 Cube) -> rankk_ex_update (AIV 三角合并+对角门控+非有限回退)"]
    K1 --> O["仅更新 C 的 uplo 三角, 对角虚部置 +0.0f, 保持另一三角与 ldc padding 不变"]
    K2 --> O
    K3 --> O
    K4 --> O
    K5 --> O
```

## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Atlas 950PR（Ascend 950PR / `arch35`） | √ |
| Atlas A2 / Atlas A3（`arch22`） | 不涉及（本任务范围仅限 950PR） |

## 算子约束限制

1. **维度与布局约束**：`n >= 0`，`k >= 0`；矩阵 `A`、`C` 为列主序 ND 存储，`trans = ACLBLAS_OP_N` 时 `lda >= max(1, n)`，`trans = ACLBLAS_OP_C` 时 `lda >= max(1, k)`，`ldc >= max(1, n)`；不支持任意非连续步长与广播。
2. **枚举约束**：`uplo` 仅支持 `ACLBLAS_UPPER` / `ACLBLAS_LOWER`；`trans` 仅支持 `ACLBLAS_OP_N` / `ACLBLAS_OP_C`，传入 `ACLBLAS_OP_T` 按 Hermitian 秩-k 更新定义域收窄返回 `ACLBLAS_STATUS_INVALID_ENUM`。
3. **数据类型约束**：`Atype` 仅支持 `ACL_COMPLEX64` 与 `ACL_INT8`（按 2 字节交错 `aclblasComplexInt8` 解释），`Ctype` 仅支持 `ACL_COMPLEX64`；其他组合返回 `ACLBLAS_STATUS_NOT_SUPPORTED`。
4. **内存与指针约束**：`alpha`、`beta` 不可为 `nullptr`，支持 Host 或 Device 指针（任一为 Device 指针时在当前 handle stream 上执行一次同步读取）；`n > 0` 时 `C` 不可为空，`n > 0 && k > 0` 时 `A` 不可为空；`C` 原地覆写区域与 `A` 只读区域不得重叠。
5. **工作区与异步执行**：默认工作区受 `ACLBLAS_MAX_WORKSPACE_SIZE` 上限保护，用户工作区按 32 字节对齐；空间不足以走 Cube 路径时自动回退至 AIV 直算路径；算子在 `handle` 绑定 stream 上异步执行，Host 读回结果前需同步 stream。

---

# 可维可测分析

## 精度标准/性能标准

| 验收标准 | 描述(不涉及说明原因) | 标准来源 | 950PR 实机自验结果 |
| --- | --- | --- | --- |
| 精度标准 | 实部、虚部分别与 Netlib CBLAS `cblas_cherk`（`Atype=ACL_INT8` 先精确升精度再调用）按 FLOAT32 混合容差比对：`atol = rtol = 2^-13`、`matched_ratio >= 0.99`、`max_abs_error <= max(1e-2, 32 * ULP)`；核验对角虚部置 0、未更新三角与 `ldc` padding 写保护及全部负向错误码 | 生态算子开源精度标准 & 任务书 §3.2 | **通过**：官方 1,000/1,000 精度用例 + 3/3 接口专项（非对齐工作区、Device 标量指针、错误优先级）+ 200/200 性能尺寸原尺寸数值复核全通过（Ascend 950PR / CANN 9.2.2） |
| 性能标准 | 以 `msprof op` 采集 `OpBasicInfo` 的 kernel `Task Duration(us)`（每例 5 次 warmup 后取 10 次有效调用全部 kernel 时长之和的算术平均）与 `gpu_baseline.csv`（GPU `cublasCherkEx` kernel-only）对比：单用例加速比（GPU/NPU）`>= 0.4`，200 例总体算术平均 `>= 0.5` | 任务书 §3.3 | **通过**：200/200 正式 `msprof op` 采集全部达标，最低单用例加速比 **0.4195**（`TC_PF_1145`），200 例平均加速比 **0.6533**（Ascend 950PR / CANN 9.2.2） |
| 内存标准 | 不涉及（任务书 §3.4 明确标注本题不涉及内存专项） | 任务书 §3.4 | 不适用 |

## 测试与验证方案

1. **测试工程位置**：`test/herk/cherk_ex/arch35/cherk_ex_test.cpp` 与 `cherk_ex_test.csv`（1,000 条精度用例 + 200 条性能用例），共用测试辅助头 `test/utils/rankk_ex_param.h`、`test/utils/rankk_ex_test.h`。
2. **构建与参考库**：使用 `ops-blas` 仓内脚本准备 Netlib BLAS 3.10.0 参考库后，执行 `OPS_BLAS_REFBLAS_MODE=source bash build.sh --soc=ascend950 --ops=cherk_ex` 编译库与测试程序 `build/test/herk/cherk_ex/cherk_ex_test`。
3. **精度验证**：执行 `--gtest_filter='*-*TC_PF_*'` 覆盖全量 1,000 条精度用例及 `UnalignedUserWorkspace`、`DeviceScalarPointers`、`TypeAndErrorPrecedence` 专项；设置 `OPS_BLAS_RANKK_EX_CHECK_PERF_NUMERIC=1` 可额外对 200 条 `TC_PF_*` 性能形状执行完整数值复核。
4. **正式性能采集**：使用 `msprof op --aic-metrics=BasicInfo --warm-up=0 --launch-count=<15*内核数> --replay-mode=application` 对 `TC_PF_*` 用例采集 `OpBasicInfo*.csv`，对每次算子调用聚合全部 kernel 的 `Task Duration(us)`，去除前 5 次 warmup 后对后 10 次求平均并与 GPU kernel 基线计算 `GPU / NPU` 比值。

## 兼容性分析

- **接口兼容性**：`aclblasCherkEx` 与 `aclblasComplexInt8` 均为 `include/cann_ops_blas.h` / `include/cann_ops_blas_common.h` 中的增量新增符号，完全复用既有 `aclblasHandle_t`、`aclblasFillMode_t`、`aclblasOperation_t`、`aclblasStatus_t` 体系，不改变任何已有接口签名或 ABI。
- **仓内实现兼容性**：对 `blas/syrk/arch35/csyrk_kernel.cpp` 仅提取公共内联函数 `CsyrkHf32Residual` 至独立头 `csyrk_hf32_residual.h`，对 `csyrk_cube_kernel.cpp` 与 `csyrk_gemm_fused.h` 扩展 HF32 chunk 发射及新增 `rankk_ex_interleaved_gram` 入口，不改变既有 `aclblasCsyrk` 与 `aclblasCherk` 的默认行为与精度。
- **已知有意差异**：`trans = ACLBLAS_OP_T` 与非法枚举值统一返回 `ACLBLAS_STATUS_INVALID_ENUM`（cuBLAS 文档中 `OP_T` 为模板残留且非法枚举返回 `INVALID_VALUE`），与任务书 §2.1、§2.3、§2.4 及 `ops-blas` 仓规范完全一致。
