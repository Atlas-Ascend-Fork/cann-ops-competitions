# 需求背景（required）

## 需求来源

| 项 | 内容 |
| --- | --- |
| 任务 | 2026 年 11 月社区任务「aclblasCsyrk3mEx 算子开发（950）」，任务书 `aclblasCsyrk3mEx_Atlas950PR_task_doc.md` |
| 对标接口 | cuBLAS `cublasCsyrk3mEx`；数学语义参考 Netlib `csyrk`（https://www.netlib.org/blas/csyrk.f ） |
| 合入仓库 | `cann/ops-blas`（https://gitcode.com/cann/ops-blas ） |
| 实现目录 | `blas/syrk/arch35/`：`csyrk3m_ex_host.cpp`、`csyrk3m_ex_kernel.cpp`、`csyrk3m_ex_kernel.h`、`csyrk3m_ex_tiling_data.h` |
| 测试目录 | `test/syrk/csyrk3m_ex/arch35/`（CSV 驱动 GTest + CPU golden） |
| 公开声明 | `include/cann_ops_blas.h`（新增 13 参声明及其文档注释） |
| 算子文档 | `blas/syrk/README.md` 的 `aclblasCsyrk3mEx` 章节 |
| 软硬件 | 昇腾 950PR（arch35 / DAV_3510）、CANN 9.1.0 及以上、Ascend C |

任务是新增一个句柄式 BLAS 接口：单精度复数（complex64）**对称**矩阵秩-k 更新（扩展版），A 支持 complex64 与 complex-int8（cuBLAS `CUDA_C_8I`）两种元素类型，按 3M 分解实现。
交付件按任务书 §4 为四项：设计文档（本文）、测试用例包（精度 1000 条 + 性能 200 条）、自测报告、待验收代码地址。

## 背景介绍

**ops-blas 现状。** 1125 之前仓内没有 `Ex` 后缀的接口或实现：`blas/syrk/arch35/` 只有非 Ex 的 `aclblasCsyrk`（固定 complex64 的 A/C，`csyrk_host.cpp` / `csyrk_kernel.cpp`），`test/syrk/` 只有 `csyrk` 与 `ssyrk` 两个测试工程。
3M 分解在仓内的参考实现位于 GEMM 家族（`blas/gemm3m/arch35/sgemm3m_host.cpp`），本算子复用其分解思路；
其中大规模 Phase 1 进一步复用复数 GEMM 家族已实现的三角三产品算子
（`blas/gemm/arch35/cgemm_compute_kernel.cpp` 的 `gemm_cgemm_triangular_products_do`，
含三角掩码与 K 分片），小规模仍走自有的 tile 循环。
`aclblasCsyrkEx` 与 `aclblasCsyrk3mEx` 都是 1125 新增的独立接口，二者不得互相依赖：本算子的 3M 路径基于非 Ex `csyrk` 的参数校验 / uplo 三角处理，加上 `cgemm3m` 的 3M 分解自行实现，既不调用尚未合入的 `aclblasCsyrkEx`，也不允许用三次独立 GEMM 调用拼接。

**对称与 Hermitian 的差异。** 这是本算子最容易实现错的地方，三处差异必须同时成立：

| 维度 | Hermitian（`cherk` 语义，或把 `X·X^H` 的 3M 直接套用） | 对称（本算子 `C = α·X·X^T + β·C`） |
| --- | --- | --- |
| `OP_C` | 共轭转置 | 与 `OP_T` 等价，**不共轭** |
| 对角 `C(i,i)` 虚部 | 数学上恒为 0，需置 0 | **有效数据，计算后保留**（`2·Σ_t xr·xi`） |
| 虚部展开 | `Xi·Xr^T − Xr·Xi^T` | `Xi·Xr^T + Xr·Xi^T`（符号相反） |

第三处最隐蔽：套用 Hermitian 的 3M 公式后结果"看起来像复数结果"，但虚部符号错误。
`work/csyrk3m_ex/study_3m.py` 的 float64 恒等式实验量化了这一点（同一份 n=7、k=5 数据）：3M 虚部与 `Im(X·X^T)` 的最大偏差 1.776e-15（纯舍入），与 `Im(X·X^H)` 的最大偏差 1.806e+01。

**为什么用 3M。** cube 单元没有复数乘加，complex64 的矩阵乘必须拆成实数乘。
Gauss 3M 把复数乘写成 3 次实数矩阵乘加线性组合，比 4M 少一次乘法，代价是一次额外的加减组合与中间乘积的 fp32 舍入。
任务书要求这三次实数乘**在同一次 kernel launch 内**完成，因此不能以"调三次 GEMM"的方式实现。

# 需求分析（required）

## 需求描述

新增接口（`include/cann_ops_blas.h`，与 `cublasCsyrk3mEx` 逐参数对应）：

```cpp
aclblasStatus_t aclblasCsyrk3mEx(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k,
    const aclblasComplex* alpha, const void* A, aclDataType Atype, int lda, const aclblasComplex* beta,
    aclblasComplex* C, aclDataType Ctype, int ldc);
```

| 参数 | 方向 | 类型 | 语义与约束 |
| --- | --- | --- | --- |
| `handle` | 输入 | `aclblasHandle_t` | 携带 stream；`nullptr` → `HANDLE_IS_NULLPTR` |
| `uplo` | 属性 | `aclblasFillMode_t` | `UPPER`(121) / `LOWER`(122)，仅该三角被读写，另一半由 `C = C^T` 隐含 |
| `trans` | 属性 | `aclblasOperation_t` | `OP_N`(111) / `OP_T`(112) / `OP_C`(113)；`OP_C` 不共轭、等价 `OP_T` |
| `n` | 属性 | `int` | C 的阶数，`n ≥ 0`；`n = 0` 为合法 no-op |
| `k` | 属性 | `int` | 秩-k 维度，`k ≥ 0`；`k = 0` 时秩-k 贡献为 0 |
| `alpha` | 输入 | `const aclblasComplex*` | complex64 标量，Host 或 Device 指针，不可为空 |
| `A` | 输入 | `const void*` | 列主序；`trans=N` 为 n×k，否则 k×n；按 `Atype` 解释 |
| `Atype` | 属性 | `aclDataType` | `ACL_COMPLEX64` 或 `ACL_INT8`（complex-int8，`(int8 re, int8 im)` 交错 2 字节） |
| `lda` | 属性 | `int` | `trans=N` 时 `≥ max(1,n)`，否则 `≥ max(1,k)` |
| `beta` | 输入 | `const aclblasComplex*` | complex64 标量，Host 或 Device 指针，不可为空 |
| `C` | 输入/输出 | `aclblasComplex*` | n×n 列主序，原地覆写，仅 uplo 三角被读写 |
| `Ctype` | 属性 | `aclDataType` | 仅 `ACL_COMPLEX64` |
| `ldc` | 属性 | `int` | `≥ max(1,n)`；padding 行不读不写 |

功能语义：

1. 计算 `C = alpha · op(A) · op(A)^T + beta · C`，`op(A)` 为 n×k，`C` 为 n×n；C 对称，只读写 uplo 三角，另一三角保持原字节。
2. 对称语义下对角 `C(i,i)` 的虚部是有效数据，**不置 0**。
3. `Atype = ACL_INT8` 为 complex-int8，提升为 float 是精确转换、无缩放，与 CBLAS golden 口径一致。
4. `n = 0` 为合法 no-op（不引用 A、C，不启 kernel）；`k = 0` 或 `alpha = (0,0)` 时秩-k 贡献为 0：`beta = (1,0)` 则 quick return，否则只做 uplo 三角上的 `C = beta·C` 且不引用 A。
5. alpha/beta 可为 Host 或 Device 指针；接口异步，结果在 handle 绑定的 stream 上可见。
6. 返回值：枚举类非法（uplo/trans）→ `INVALID_ENUM`；阶数 / 前导维 / 空标量 / 空 A·C → `INVALID_VALUE`；Atype/Ctype 不在支持集 → `NOT_SUPPORTED`；handle 为空 → `HANDLE_IS_NULLPTR`。

验收口径：精度按 FLOAT32 分量阈值判定（rtol = atol = `2^-13`、`matched_ratio ≥ 0.99`、`max_abs ≤ 1e-2` 或 32×ULP）；性能按 kernel-to-kernel 判据（单 case ≤ `gpu_ms`/0.4、全部 case 平均倍率 ≥ 0.5）；测试规模 1000 条精度 + 200 条性能（详见"可维可测分析"）。

## 需求拆解

| # | 工作项 | 落地位置 | 验收要点 |
| --- | --- | --- | --- |
| 1 | 公开声明与文档注释 | `include/cann_ops_blas.h` | 13 参与 cuBLAS 逐一对应；与其他产品线共用，不新增私有 API |
| 2 | host 入口：校验 / quick return / 状态码 | `csyrk3m_ex_host.cpp` | 校验顺序与任务书 §2.5 一致；负向用例返回码精确匹配 |
| 3 | tiling 与 workspace | `csyrk3m_ex_tiling_data.h` + host | 4 组 tiling；K 分块受 L1 预算约束；2 GiB 上限检查 |
| 4 | Phase 0 / 2 / 3 SIMT kernel | `csyrk3m_ex_kernel.cpp` | 拆分与尾部清零、对角直算、combine 三角写保护 |
| 5 | Phase 1 cube kernel（单 launch 三乘） | 同上 | 三次实数乘一次 launch 完成，不拼接 GEMM |
| 6 | 特殊值兜底 | host | 小规模 D2H + Netlib 参考 + H2D，热路径无同步 |
| 7 | 测试工程 | `test/syrk/csyrk3m_ex/` | 1200 条 CSV（1000 精度 + 200 性能）+ GTest + golden |
| 8 | 算子 README 与精度/性能验证 | `blas/syrk/README.md`、`verify_accuracy.py`、`verify_performance.py`、`msprof op` | 产品支持情况与调用示例；阈值判定与 kernel-to-kernel 口径 |

# 详细设计（required）

## 算子分析

### 数学公式

记 `X = op(A) = Xr + i·Xi`（n×k 复数矩阵，`Xr`、`Xi` 为实部/虚部面板），目标式为

```
C = alpha · X · X^T + beta · C          （对称，无共轭）
```

其中 `(X·X^T)_{ij} = Σ_t X_{it}·X_{jt}`（**不是** `X_{it}·conj(X_{jt})`）。
3M（Gauss 三次乘法）令 `P0 = Xr·Xr^T`、`P1 = Xi·Xi^T`、`P2 = (Xr+Xi)·(Xr+Xi)^T`，则

```
Re(X·X^T) = P0 − P1
Im(X·X^T) = P2 − P0 − P1
```

展开推导（虚部）：由 `P2 = (Xr+Xi)(Xr+Xi)^T = Xr·Xr^T + Xr·Xi^T + Xi·Xr^T + Xi·Xi^T = P0 + P1 + (Xr·Xi^T + Xi·Xr^T)`，故 `P2 − P0 − P1 = Xr·Xi^T + Xi·Xr^T`，即虚部为 `Xr·Xi^T + Xi·Xr^T`。
若误用 Hermitian 分解 `X·X^H`，虚部会变成 `Xi·Xr^T − Xr·Xi^T`，符号相反——这正是本文档与代码注释反复强调的差异。

组合与缩放（`alpha = αr + i·αi`，`beta = βr + i·βi`）：

```
Cr = P0 − P1,  Ci = P2 − P0 − P1
Re(C)_new = αr·Cr − αi·Ci + βr·Re(C) − βi·Im(C)
Im(C)_new = αr·Ci + αi·Cr + βr·Im(C) + βi·Re(C)
```

对角元素（`i = j`）退化为 `C(i,i) = Σ_t (xr² − xi²) + i·Σ_t (2·xr·xi)`，虚部 `2·Σ_t xr·xi` 一般非零，是有效数据；
Hermitian 算子会把它置 0，本算子保留。
`P0/P1/P2` 均为对称矩阵，因此只计算/使用 uplo 三角在数学上封闭。

### 支持数据类型

| 张量/标量 | 类型 | 说明 |
| --- | --- | --- |
| `A` | `ACL_COMPLEX64`（8 B/元素） | 列主序 `(float real, float imag)` |
| `A` | `ACL_INT8`（2 B/元素） | complex-int8，`(int8 real, int8 imag)` 交错，对应 cuBLAS `CUDA_C_8I` |
| `C` | `ACL_COMPLEX64` | 唯一支持的 C 类型 |
| `alpha` / `beta` | `aclblasComplex`（complex64） | `{float real, float imag}`，Host 或 Device |
| 中间面板 / 临时结果 | fp32 | `Xr`、`Xi`、`Xp = Xr+Xi` 与 `P0/P1/P2` 全部为 fp32 |

`(Atype, Ctype)` 白名单只有两对：`(ACL_COMPLEX64, ACL_COMPLEX64)` 与 `(ACL_INT8, ACL_COMPLEX64)`；
其余组合（`ACL_FLOAT`、`ACL_DOUBLE`、`ACL_FLOAT16`、`ACL_BF16` 作 A 或 C）一律 `ACLBLAS_STATUS_NOT_SUPPORTED`。

### 支持形状

| 项 | 说明 |
| --- | --- |
| `n` / `k` | `0 … INT_MAX`（n 实际受 workspace 2 GiB 约束）；`n = 0` 合法 no-op，`k = 0` 无秩-k 贡献 |
| A 物理尺寸 | `lda × k`（`trans=N`）或 `lda × n`（`trans=T/C`），逻辑 n×k |
| C 物理尺寸 | `ldc × n`，逻辑 n×n；`lda`/`ldc` 的 padding 部分不读不写 |
| 批量 / 广播 / 非连续 | 均不支持：单矩阵、列主序带前导维，不做 AutoContiguous / ViewCopy |

## 算子实现

### 实现方案

四段流水：AIV（SIMT）负责拆分、对角与组合，AIC（cube）负责三次实数乘。Phase 0 把 A 拆成三块实数面板（`Xr`、`Xi`、`Xp = Xr + Xi`，列主序、`xLdc` 行）；
Phase 1 一次 launch 完成 `P0 = Xr·Xr^T`、`P1 = Xi·Xi^T`、`P2 = Xp·Xp^T` 写入 `temp`；
Phase 2 在需要时直算对角到 `diagRe`/`diagIm`；
Phase 3 在 uplo 三角上组合 `α·(Cr + i·Ci) + β·C` 并原地写回 C。

`n ≤ 64` 时走单独的单 launch 直算路径（`csyrk3m_ex_direct_kernel`），不经面板/cube/temp——四次 launch 的固定开销在该规模上就是全部耗时。

| 阶段 | 执行单元 | 输入 → 输出 | 职责 |
| --- | --- | --- | --- |
| Phase 0 | AIV / SIMT | A → `Xr`、`Xi`、`Xp` | 提升/拆分（complex64 或 complex-int8），`Xp = Xr + Xi` |
| Phase 1 | AIC / cube | 三个面板 → `temp` | **单次 launch** 完成三个实数乘积（两条实现，见下） |
| Phase 2 | AIV / SIMT（可选） | A（或面板）→ `diagRe`、`diagIm` | 大 k 抵消风险时的对角直算兜底，两种归约方式见下 |
| Phase 3 | AIV / SIMT | `temp`(+diag) → C | 三角上的 `α·(Cr + i·Ci) + β·C` |

**Phase 2 的两种归约方式**（按 golden 能否区分误差决定）：

| 输入 | 方式 | 依据 |
| --- | --- | --- |
| `ACL_INT8` | 严格按 k 升序串行 | `k·128²` 可超 2²⁴（k=4096 时 6.7e7），fp32 参考自身就不精确，只有复现其升序才能复现其位。实测 n=k=4096 的 int8 用例 `max_abs_error = 0`。 |
| `ACL_COMPLEX64` | 32 lane 分摊 k + Neumaier 补偿 + warp 归约 | 参考精度约 1 ULP，补偿后差 1~2 ULP，比用例上限小三个数量级，但快 32 倍。串行方式实测访存仅 13 GB/s——trans=T 下相邻 lane 对应不同 j，地址相隔 `lda·8` 字节，32 个 lane 各自产生独立缓存行，无法合并。 |

#### 中大规模的三产品 GEMM 复用仓内 cgemm

Phase 1 有两条实现，按 `n` 与数据的安全性选择，两者都满足"三次实数乘必须在同一次 kernel launch 内完成"的约束：

| 路径 | 适用 | Phase 1 实现 |
| --- | --- | --- |
| 本地 cube | 默认兜底；workspace 不足时 | 仓内 syrk GEMM helper 逐 tile 计算（`csyrk3m_ex_cube_kernel`） |
| products | `n > 64` 且 workspace 充足（默认启用，`CSYRK3M_EX_USE_PRODUCTS=0` 可关闭） | 复用 `gemm_cgemm_triangular_products_do` |

products 路径的依据：仓内复数 GEMM 已经实现了同一件事，且带三角掩码与更合理的 tile/核分配。

- `cgemm_compute_kernel.cpp` 的 `gemm_cgemm_triangular_products_do(..., upper)` 支持只算活 tile；
- 三产品模式下 `InitCgemmProductTensors` 的产品映射为
  `t1 = br·ar`、`t2 = bi·ai`、`t3 = auxiliaryB·auxiliaryA`。
  因此传 `ar = Xr, ai = Xi, br = Xr, bi = Xi`，并把 `Xp` 同时作为 `auxiliaryA`/`auxiliaryB`，
  即得 `t1 = Xr·Xr^T`、`t2 = Xi·Xi^T`、`t3 = Xp·Xp^T`；
- `cgemm_epilogue_kernel.cpp` 的 `standardThreeProducts` 分支公式为 `real = t1 - t2`、`imag = t3 - t1 - t2`，
  与任务书 §2.1 的 3M 完全一致。

cgemm 的 epilogue 写整矩阵，本算子必须保留非 uplo 三角，因此只委托 products，组合仍由 Phase 3 完成；
Phase 3 的 `tempLdc` / `slabStride` / `splitK` 契约正好等于 cgemm 的 temp 布局
（列主序、`partStride = ldc·RoundUp(m,16)`，三块产品平面连续）。

三个实现要点（均由实测定位，非推测）：

1. **`lda`/`ldb` 必须传面板宽度 `xLdc`**，不是逻辑行数 `aRows`。二者只在 `aRows` 是 8 的倍数时相等；
   n=65 时 `xLdc=72`，误传 `aRows=65` 会让 cube 按错误列偏移读取，结果量级与 golden 相当但完全不相关。
2. **第三个产品必须走 `auxiliary` 操作数**。传 `nullptr` 时 `t3 ≡ 0`，虚部 `t3-t1-t2` 退化为 `-(t1+t2)`。
3. **diag 与 `temp` 的间距要用 cgemm 的 `partStride`**，即 `paddedN²`（`paddedN = align16(n)`），
   而不是 `n·tempLdc`；n 非 16 倍数时两者不同。

#### host侧设计

文件 `blas/syrk/arch35/csyrk3m_ex_host.cpp`，按仓内规范拆为 `ValidateCsyrk3mExParams`、`LaunchCsyrk3mExKernel` 与入口 `aclblasCsyrk3mEx`；
入口只做 handle 校验、参数校验、`n == 0` 快速返回与转发。
日志统一走 `OP_LOGE`（校验失败、D2H/H2D 失败、workspace 不足）与 `OP_LOGD`（tiling 字段、kernel 下发参数），不使用 `printf` / `std::cout`。

**(1) 参数校验顺序与状态码映射**（前面的检查优先返回）：

| 步骤 | 检查 | 失败状态码 |
| --- | --- | --- |
| 0 | `handle != nullptr` | `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| 1 | `uplo ∈ {UPPER, LOWER}` | `ACLBLAS_STATUS_INVALID_ENUM` |
| 2 | `trans ∈ {OP_N, OP_T, OP_C}` | `ACLBLAS_STATUS_INVALID_ENUM` |
| 3 | `n >= 0` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 4 | `k >= 0` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 5 | `lda >= (trans==OP_N ? max(1,n) : max(1,k))` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 6 | `ldc >= max(1,n)` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 7 | `alpha != nullptr`、`beta != nullptr` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 8 | `(Atype, Ctype)` 在白名单内 | `ACLBLAS_STATUS_NOT_SUPPORTED` |
| 9 | `!(A == nullptr && n > 0 && k > 0)` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 10 | `!(C == nullptr && n > 0)` | `ACLBLAS_STATUS_INVALID_VALUE` |

第 9/10 步刻意放宽：`n == 0` 时 A、C 均允许为空；`k == 0` 或 `alpha = (0,0)` 时 A 允许为空（此时 A 不被引用）。
校验全部发生在 quick return 之前，因此 `n == 0` 但 `alpha` 为空仍返回 `INVALID_VALUE`，与仓内 `aclblasCsyrk` 及测试 golden 的校验顺序同一口径。

**(2) quick return 矩阵**（`n == 0` 在校验后、读标量前直接返回）：

| 条件 | `beta` | 行为 |
| --- | --- | --- |
| `n == 0` | 任意 | `SUCCESS`，不读标量、不引用 A/C、不启 kernel |
| `k == 0` 或 `alpha == (0,0)` | `(1,0)` | `SUCCESS`，C 不变（quick return） |
| `k == 0` 或 `alpha == (0,0)` | 其它 | 仅 Phase 3：uplo 三角上 `C = beta·C`，不申请 workspace、不读 `temp` |
| 其它 | 任意 | 完整四阶段；`beta == (0,0)` 时 Phase 3 跳过旧 C 读取 |

`beta` 是否为零通过 tiling 的 `betaZero` 标志下传，Phase 3 据此决定是否读旧 C；
`skipQuads` 标志下传后 Phase 3 完全不访问 `temp`（此时 `temp` 指针为 `nullptr`）。

**(3) dtype 白名单。** `IsSupportedAtype()` / `IsValidDtypeCombination()` 是唯一判定 `NOT_SUPPORTED` 的地方，集中一处便于扩展。
与 GEMM Ex 家族不同，本算子没有 `computeType`，唯一随 dtype 变化的是 Phase 0 的提升方式，因此不生成 per-combination 模板实例，kernel 由 tiling 里的 `fromInt8` 运行期标志选择提升分支。

**(4) 标量 host-or-device 读取。** `ReadComplexScalars()` 走仓内共享探针 `ReadScalarFromHostOrDevice()`（issue #652）：Host 指针直接解引用，Device 指针走异步 D2H + 同步；
读出的四个分量进入 `Csyrk3mExGeom`，之后的 quick return 判定、tiling 与 kernel 参数全部使用 Host 侧标量值。

**(5) tiling 计算。** 四组 tiling 结构定义在 `csyrk3m_ex_tiling_data.h`（host 以 const 引用、kernel 以值传递共享）。
几何量：`aRows = (trans==N ? n : k)`、`aCols = (trans==N ? k : n)`、`xLdc = CeilAlign(aRows, 8)`（8 个 fp32 = 32 B 对齐）、`tempLdc = CeilAlign(n, 8)`。
cube 切分沿用 `ssyrk`/`csyrk` 的核间分配（`GetUsedAicCoreNum(n, 16, ...)`）：`coreDim = CeilDiv(n, usedAicCoreNum)`、`singleCoreM = singleCoreN = max(coreDim, 16)`、`tileM = min(128, singleCoreM)`、`tileN = min(128, singleCoreN)`（`n < 128` 时改为 `min(singleCore*, CeilAlign(n,16))`）。
K 分块受单缓冲 L1 预算约束（`L1_BUF_NUM = 2`、fp32 4 B、预算 512 KiB × 9/10）：

```
denom       = 2 × 4 × (CeilAlign(tileM,16) + CeilAlign(tileN,16))
maxAlignedK = (512 KiB × 9/10) / denom
maxKChunk   = max(floor(maxAlignedK / 8) × 8, 8)
tileKChunk  = min(256, maxKChunk, max(k, 8))
```

也即**一个 K 分块内左右两个面板之和必须放得进每缓冲的 L1 切片**，超过时向下取 8 的整数倍、最小 8。
diag 与 combine 的 tiling 只带形状、线程数与标量，属轻量结构。

**(6) workspace 布局。** 单块库 workspace 顺序切分，两条 Phase 1 实现的 temp 规格不同：

公共部分：`Xr`、`Xi`、`Xp` 各 `xLdc × aCols × 4` 字节。

| 路径 | `temp` 大小 | n=k=4096 时 |
| --- | --- | --- |
| 本地 cube | `3 × n × tempLdc × 4`（`tempLdc = CeilAlign(n,8)`） | 3 × 4096 × 4104 × 4 ≈ 201.7 MB |
| products | `3 × parts × partStride × 4`（`partStride = paddedN²`，`paddedN = CeilAlign(n,16)`，`parts = k>256 ? 2 : 1`，`k>=4000` 时 4） | 3 × 4 × 4096² × 4 ≈ 805.3 MB |

products 的 temp 在 `n` 非 16 倍数或 `k` 较大时明显大于本地路径（最大约 4 倍），
因此 `Csyrk3mExPrepareProductsLayout` 在累计前先与 90% 的 `ACLBLAS_MAX_WORKSPACE_SIZE` 比较，
超出则逐次把 `parts` 减半而不是直接失败；`ALLOC_FAILED` 时 host 回退本地路径。

`diagRe` / `diagIm`：本地路径各 `CeilAlign(n,8) × 4` 字节（仅 `useDirectDiag` 时分配）；
products 路径各 `n × 4` 字节，**总是预留**（该路径的 diag kernel 与 temp 布局解耦）。

`total = align32(3·panel + temp + diag)`，全部乘加走 `SyrkMulU64` / `SyrkAddU64` 做 64 位溢出检查（失败 → `ALLOC_FAILED`），随后与 `ACLBLAS_MAX_WORKSPACE_SIZE`（2 GiB）比较，超限同样 `ALLOC_FAILED` 并打印所需字节数。
容量满足后 `EnsureDefaultWorkspace()` 申请、`GetEffectiveWorkspace()` 取基址，各段指针由基址加偏移得到（32 B 对齐保证面板与 `temp` 段起始地址对齐到 GM 访问粒度）。

**(7) 特殊值兜底。** 3M 把乘积路由经过 `(Xr+Xi)(Xr+Xi)^T` 与两次减法，inf/nan 传播路径与 Netlib 逐元素参考不同（`inf − inf = nan` 会额外产生 NaN，相消后 inf 也可能消失）。
因此当 `n × k ≤ 128 × 128 = 16384` 时，host 侧做一次安全检查：D2H 读回 A（按 `Atype` 解释，int8 先精确提升）并扫描 alpha/beta 与 A 的每个分量；
判"不安全"的条件是 `nan`、`inf`、`|v| > 1e19`（平方即溢出 fp32）、非零次正规数（cube 可能 flush 而参考实现不会）；
不安全则 D2H 读回 C，调用 `CsyrkNetlibReferenceCore()` 在 host 算出结果并 H2D 写回，安全则直接落回 kernel 路径。
体积门限保证热路径上不出现任何 D2H 同步；兜底路径的 D2H/H2D 失败映射为 `ACLBLAS_STATUS_INTERNAL_ERROR`。
该路径也是让 Inf/NaN 填充用例（`TC_FL_324`~`327`）与 `TC_ED_403/404` 的特殊值语义与 CBLAS golden 一致的原因。

**(8) launch 序列与并行度。** Phase 0 用 `max(min(aCols, aivCoreNum), 1)` 个 block（每 block 负责一段 A 列）；
Phase 1 用 `GetUsedAicCoreNum(n, 16, ...)` 个 AIC（为 0 则 `INTERNAL_ERROR`），单次 launch 三个乘积；
Phase 2 用 `max(min(CeilDiv(n, 512), aivCoreNum), 1)` 个 block，仅 `useDirectDiag` 时下发；
Phase 3 用 `max(min(n, aivCoreNum), 1)` 个 block 做行带划分。AIV/AIC 核数都由运行时动态获取（R2），不硬编码。

#### kernel侧设计

文件 `blas/syrk/arch35/csyrk3m_ex_kernel.cpp`，六个 `__global__` 入口：

| kernel | TaskType | 并行模型 | 职责 |
| --- | --- | --- | --- |
| `csyrk3m_ex_deinterleave_kernel` | `AIV_ONLY` | SIMT（`asc_vf_call`，512 线程/block） | 拆分/提升 A → `Xr`/`Xi`/`Xp` |
| `csyrk3m_ex_cube_kernel` | `AIC_ONLY` | cube（`SyrkGemmRunTileLoop`） | 本地路径：单 launch 三乘 → `temp` |
| `csyrk3m_ex_diag_kernel` | `AIV_ONLY` | SIMT | 本地路径直算对角，读面板 → `diagRe`/`diagIm` |
| `csyrk3m_ex_combine_kernel` | `AIV_ONLY` | SIMT（行带） | `α·(Cr + i·Ci) + β·C`，只写 uplo 三角 |
| `csyrk3m_ex_diag_direct_kernel` | `AIV_ONLY` | SIMT | products 路径直算对角，读原始 A → `diagRe`/`diagIm` |
| `csyrk3m_ex_direct_kernel` | `AIV_ONLY` | SIMT | `n ≤ 64` 时的单 launch 直算，不经面板/cube/temp |

**SIMT 与 cube 的选择理由。** Phase 1 是唯一矩阵乘形状的工作，必须用 cube（L1/L0 分块），也是性能主体。
Phase 0/2/3 则是"逐元素 + 跨步索引"形状：Phase 0 每个复元素一次读写、源地址带 `lda` 跨步；Phase 2 每行一次 k 长归约、跨步方向随 trans 变化；
Phase 3 每个元素一次三角判定与两次复数缩放且必须严格避免写非三角区。
SIMT 让一个线程直接算出元素的地址与判定，不必为 8 元素对齐把逻辑包成 tile，也不会为 padding 产生额外搬运；
SIMD tile 化只会把三角掩码与跨步 gather 变成额外的掩码/搬运开销。Phase 0 的 int8/complex64 差异也退化成同一函数里的一个类型分支。
Phase 3 曾实现过一版向量化 combine，实测反而慢 13~29%（见风险表）且约 1% 元素不匹配，
已整体移除，反向印证了这个判断。

**Phase 0（拆分）。** 一线程处理 `xLdc × aCols` 索引空间中的一个位置：`col = idx / xLdc`、`row = idx − col·xLdc`；
`row < aRows` 时读 `A[col·lda + row]` 的交错两分量写入 `xr/xi/xp[col·xLdc + row]`（`xp = re + im`），`row >= aRows` 时写 0。**尾部必须清零**：面板按 `xLdc`（8 的倍数）行存放，cube 的 16 元素分形会把边缘 tile 向上舍入，从而读到 `row ∈ [aRows, xLdc)` 的填充行；
若那里是未初始化 workspace（可能是别的算子留下的 NaN），会被累加进本该丢弃的累加器行并污染结果，故在 Phase 0 一次性写 0。
int8 分支把两个分量分别 `static_cast<float>`，精确无舍入，与 golden 的提升口径一致。

**Phase 1（单 launch 三次实数乘）。** 这是"不得用三次独立 GEMM 拼接"的落地方式，有两条实现，都由 host 在**一次 launch** 内完成三个产品：

- **products 路径（默认，`n > 64`）**：复用仓内 `gemm_cgemm_triangular_products_do`，
  传 `ar=Xr, ai=Xi, br=Xr, bi=Xi`，`Xp` 同时作为 `auxiliaryA`/`auxiliaryB`。
  该函数的三产品映射（`InitCgemmProductTensors`）为
  `t1 = br·ar`、`t2 = bi·ai`、`t3 = auxiliaryB·auxiliaryA`，
  因而正好得到 `P0 = Xr·Xr^T`、`P1 = Xi·Xi^T`、`P2 = Xp·Xp^T`。
  它与三角掩码（`upper` 参数）、K 分片一并由仓内实现承担。
- **本地路径（`n ≤ 64` 或 workspace 不足）**：`Csyrk3mExQuadBody` 绑定六个面板 tensor
  （左/右各三份）与三个输出 slab，`operator()` 对一个 tile range 连续调用三次共享的
  `SyrkGemmProcessTile`——`Process(Xr, Xr^T, q0)`、`Process(Xi, Xi^T, q1)`、`Process(Xp, Xp^T, q2)`，
  而 `SyrkGemmRunTileLoop(tiling, body)` 只走一遍 tile 循环；三次乘积共用同一组
  `abL1LoopCnt` / `l0PingPong` / `l0cPingPong` 计数，L1 分块与 L0 乒乓状态在三次乘积间连续推进。
  `temp` 用 `te::NDExtLayoutPtn(n, tempLdc)` 建三块 slab。

`trans=N` 时左操作数按 `DNExt(xLdc, k)`（n×k 列主序）、右操作数按 `NDExt(k, xLdc)`（同一面板的转置视图）；
`trans=T/C` 时左操作数按 `NDExt(n, xLdc)`、右操作数按 `DNExt(xLdc, n)`，即同一份 `A^T` 面板的两种 layout 视图——两种情形都表达 `op(A)·op(A)^T`，且 `OP_C` 不被共轭。

本地路径的 cube kernel 入口第一件事是 `SetHF32Mode(HF32Mode::DISABLE)`：HF32 是 per-core `PIPE_S` 状态，可能被前一个 kernel 留在开启状态，开启时会把 L0A/L0B 的 fp32 操作数舍入到 10 bit 尾数，三次实数乘不能继承这个精度损失。

**Phase 2（对角直算）。** 触发条件 `useDirectDiag = (k >= 511) || (n <= 64 && k > 128)`。
理由是误差与规模强相关：quad 路径的对角是 `P0 − P1` 与 `P2 − P0 − P1` 两个大数相减，相对精度按 `~sqrt(k)` 退化，而 `n` 越小对角元素占比越高、越容易被 `max_abs` 判据抓住。

归约方式按"golden 能否区分误差"分流：

| 输入 | 方式 | 依据 |
| --- | --- | --- |
| `ACL_INT8` | 严格按 k 升序串行 | `k·128²` 可超 2²⁴（k=4096 时 6.7e7），fp32 参考自身就不精确，只有复现其升序才能复现其位。实测 `n=k=4096` 的 int8 用例 `max_abs_error = 0`（逐位一致） |
| `ACL_COMPLEX64` | 32 lane 分摊 k + Neumaier 补偿 + warp 归约 | 参考精度约 1 ULP，补偿后差 1~2 ULP，比用例上限小三个数量级，但快 32 倍。串行方式实测访存仅 13 GB/s——trans=T 下相邻 lane 对应不同 j，地址相隔 `lda·8` 字节，32 个 lane 各自产生独立缓存行，无法合并 |

products 路径用 `csyrk3m_ex_diag_direct_kernel`（直接读原始 A，不依赖 temp 布局）；
本地路径用 `csyrk3m_ex_diag_kernel`（读面板）。

**Phase 3（combine）。** 采用与 `csyrk` 一致的**行带划分**：block `b` 负责行区间 `[rowLo, rowHi)`（`rowsPer = CeilDiv(n, blockNum)`）在**所有列**上的元素，线程索引展开为 `j = t / band`（列）、`i = rowLo + t − j·band`（行，最快维），因此同一列上 `temp` 的读与 C 的写都连续。

三角判定 `upper ? (j >= i) : (j <= i)` 之外直接 `continue`，**不读不写**另一三角与 `ldc` padding，从而保证写保护（测试工程逐字节比对这两块）。
地址按列主序：`temp[q·qStride + s·slabStride + j·tempLdc + i]`（`temp` 为列主序 slab，`slabStride` 在本地路径是 `n·tempLdc`、在 products 路径是 cgemm 的 `partStride`），
`C[(j·ldc + i)·2]` 取实部、`+1` 取虚部。

三个 tiling 标志控制分支：`skipQuads`（alpha=0 或 k=0）跳过整个 `temp` 读取；`betaZero` 跳过旧 C 读取；
`useDirectDiag` 在 `i == j` 时用 `diagRe[i]`/`diagIm[i]` 覆盖 quad 结果。

**小规模直算路径（`n ≤ 64`）。** 四次 launch 的固定开销在小阶数上就是全部耗时（实测 `n=1` 端到端 21.4 μs，而实际计算仅 1 个元素 × 1 项），
因此 `n ≤ 64` 走 `csyrk3m_ex_direct_kernel`：一个 launch、每线程负责一个 uplo 三角元素、按 k 升序朴素累加，
与参考逐位同序，也不产生面板与 `temp`。该路径同样按 int8/complex64 区分特殊值处理（见风险表）。

**launcher 形态。** 各启动器统一用 `kernel<<<blocks, nullptr, stream>>>` 语句形式下发，与仓内 `csyrk` 一致。
`aclrtGetFuncBySymbol` + `aclrtLaunchKernelWithHostArgs` 能返回 launch 的 `aclError`，但每次调用都要解析符号；
`<<<>>>` 保持提交路径最短，代价是丢弃运行期状态——这是 `csyrk` 已做的同一取舍。

### 支持硬件

| 产品 | 支持情况 | 说明 |
| --- | --- | --- |
| Ascend 950PR | 支持 | arch35（DAV_3510），本任务验证目标 |
| Ascend 950DT | 支持 | 同 arch35 实现 |
| Atlas A2 训练 / 推理系列 | 不支持 | arch22，无 arch35 实现，且 SIMT 仅 arch35 可用 |
| Atlas A3 训练 / 推理系列 | 不支持 | 同上 |

### 算子约束限制

| 约束项 | 内容 |
| --- | --- |
| workspace 上限 | 单次调用最多 2 GiB（`ACLBLAS_MAX_WORKSPACE_SIZE`），超出返回 `ACLBLAS_STATUS_ALLOC_FAILED` 并打印所需字节数 |
| 确定性 | 不保证逐位可复现：3M 分解、K 方向分块与核间划分由形状/片上容量决定；验收按精度阈值判定 |
| 不支持的 dtype 组合 | A 仅 `ACL_COMPLEX64`/`ACL_INT8`，C 仅 `ACL_COMPLEX64`；其余组合 `NOT_SUPPORTED`。无 `computeType` 参数（与 cuBLAS 一致） |
| 与 ublas 约定差异 | 非法 `uplo`/`trans` 返回 `ACLBLAS_STATUS_INVALID_ENUM`，cuBLAS 返回 `CUBLAS_STATUS_INVALID_VALUE`；这是 ops-blas 仓约定，**有意差异**，测试用例按 `INVALID_ENUM` 断言 |
| 三角与写保护 | 只写 uplo 三角，另一三角与 `ldc` padding 不读不写；调用方须保证 C 可写区与 A 可读区不重叠 |
| 特殊值语义 | 仅 `n·k ≤ 16384` 走 host 兜底以对齐 Netlib 的 inf/nan 传播；更大规模沿用 3M 路径，传播可能与逐元素参考不同 |
| 中间精度 | 面板、三次乘积与组合均为 fp32；3M 的中间舍入使其与直接复数乘不逐位一致 |
| 依赖边界 | 不调用 `aclblasCsyrkEx`（同期未合入接口），不拼三次 GEMM 调用 |

### 风险与已知限制

| 风险 / 限制 | 影响 | 现状与缓解 |
| --- | --- | --- |
| **3M 抵消在超大 k 下的精度下限** | 官方 CSV 中 `TC_SQ_181`（n=k=4095）与 `TC_EX_0931`（n=1025,k=4095）的 `max_abs_error` 分别超用例上限 12% 与 10%（0.01123 / 0.01099 对 0.01000） | **已定位为 3M 分解的固有下限**：`real = P0 - P1` 且二者均在 `k·|x|² ≈ 4e3` 量级，相减放大 `eps·|P0|`，误差约 `sqrt(k)·eps·|P0| = 0.015`（k=4095），**与 K 如何分片无关**（8 片实测 0.01123、4 片 0.01196）。本地 cube 路径同样只在这 2 条失败，两条独立实现收敛到同一对用例。已由 Phase 2 直算对角消除对角分量（int8 大 k 用例 `max_abs_error = 0`），非对角分量为该分解极限。CSV 全量 998/1000 |
| 性能实测值 | 200 条 perf 用例平均倍率 0.669（要求 ≥0.5，单条 ≥0.4× 判据下 179 条通过） | 已在 950PR 上以 `msprof`/`aclrtEvent` 采集；剩余 20 条分为三类：8 条 `n ≤ 128` 的小形状（launch 固定开销主导）、11 条大 n 小 k（combine 的 O(n²) 组合作业主导，kernel-only 与端到端几乎相等）、1 条 n=27/k=648 的 direct 路径并行度不足 |
| **cube 已无优化空间** | Phase 1 占大 n 大 k 用例的 65~80% 耗时 | `msprof` 实测 `gemm_cgemm_products_kernel` 的 `cube_utilization` **97.0%**、`aic_mac_ratio` **0.991**——MAC 阵列近 100% 时间在工作，访存（`aic_mte2_ratio` 0.218）完全被掩盖。这是纯算力受限的满负荷状态，tile/核分配调优不再有收益 |
| 大 n 小 k 的结构性差距 | 11 条用例倍率 0.24~0.38，低于单 case 0.4 门槛 | `combine` 的 C 读写（占其带宽 57%）无法省略；即使 products 与 combine 融合成单 kernel，估算也只到倍率 0.36。根因是 GPU 侧单 kernel 完成 vs 本实现必须 `deinterleave → products → combine` 三段 |
| 向量化 combine 曾实现后移除 | 曾有的 `combine_simd` 实验路径 | 因每块 `DataCopyPad` 后跟 `PipeBarrier<PIPE_ALL>`，把 MTE2→V→MTE3 串行化并暴露全部搬运延迟；实测慢 13~29%（`TC_PF_1200` 277 vs 245 μs、`TC_PF_1177` 5698 vs 4431 μs），且 n=512 时约 1% 元素不匹配。连同它引入的 192 行超大函数与重复代码一并删除 |
| 另一处被否的优化：`deinterleave` 与 `diag` 合批 | 两者都是独立 AIV 阶段，理论上可并行 | 实测两者 `aiv_vec_ratio` 分别为 0.956 / 0.981，**都是向量单元受限**，分核即分时间：合并后 `max(207, 202) ≈ 208 μs` 与串行 `96+108 = 204 μs` 持平，仅省一次 launch（约 10 μs）。已放弃 |
| 特殊值兜底的形状门限 | `n·k > 16384` 的 inf/nan 输入不走 host 兜底 | 该门限与仓内 `aclblasCsyrk` 的 `CSYRK_FALLBACK_MAX_ELEMS` 一致；精度判定对 inf/nan 用例按"双方同为 inf/nan 视为一致"处理 |
| int8 性能用例缺失 | 测试工程 README 声称性能子集含 2 条 `Atype=ACL_INT8` 的 8I 用例（`pf_int8_*`），但随包 CSV 的 200 条性能用例全部为 `ACL_COMPLEX64`（`gen_csv.py` 自检断言 `n_int8_pf == 0`） | 任务书 §3.3.6 要求 int8 性能由开发者补充采集；本交付按官方 200 条为准 |
| 并行复用仓内 cgemm 的源文件保留 | 单算子构建时 `blas/CMakeLists.txt` 需保留 `cgemm_compute_kernel.cpp` | 已加入与 `csyrkx` 同款的保留规则 |

# 可维可测分析

## 精度标准/性能标准

**精度标准。** 按任务书 §3.2 与 opbase `mixed_tolerance_standard`，COMPLEX64 的实部、虚部分别按 FLOAT32 判定：

| 项 | 取值 |
| --- | --- |
| rtol / atol | `2^-13`（≈1.2207e-4）／`2^-13`（≈1.2207e-4） |
| required_matched_ratio | `0.99` |
| max_abs_error_limit | `1e-2` 或 `32 × ULP`（按元素锚定为 `max(1e-2, 32·ULP(|golden|))`） |
| 判定 | 逐分量 `|actual − golden| ≤ atol + rtol·|golden|` 记 matched；用例同时满足 `matched_ratio ≥ 0.99` 且 `max_abs_error ≤ limit` 即通过 |
| 比对范围 | 仅 uplo 三角（含对角），实部/虚部分别比对；非三角与 `ldc` padding 要求**逐字节不变** |
| golden | CBLAS `cblas_csyrk`（Netlib BLAS 3.10.0）；`Atype=ACL_INT8` 先精确提升为 float 再调用；float64 可用 `cblas_zsyrk` |

**验证手段。** `test/syrk/csyrk3m_ex/` 的 GTest 工程（目标 `csyrk3m_ex_test`）加载 1200 条 CSV，逐条打印 `[PRECISION] case=... comp=real|imag count=... matched_ratio=... max_abs_error=... abs_cap_violations=...`，并同时用仓内 `applyMixedTolerance(..., ACL_FLOAT, ...)` 做等口径交叉校验；
`verify_accuracy.py` 负责编译 + 过滤 + 汇总，负向用例逐条 `EXPECT_EQ(ret, expect_result)`。
CSV 规模：精度 1000 条（含 `TC_3M_*` 4 条，`Atype=ACL_INT8` 493/1200 行）、性能 200 条（`TC_PF_*`）、负向 18 条（13 条 `INVALID_VALUE`、2 条 `INVALID_ENUM`、3 条 `NOT_SUPPORTED`）；
`handle` 为空与 Host 侧标量两条用例无法用 CSV 表达，由 `NullHandle`、`HostScalarAlphaBeta` 固定覆盖。

**数值设计的实测证据**（`work/csyrk3m_ex/study_3m.py`、`model_check.py` 的 CPU fp32 模型输出，非 NPU 实测）：

| 结论 | 实测数据 |
| --- | --- |
| 3M 恒等于 `X·X^T`（fp64 恒等式，n=7、k=5） | `max|3M_re − Re(X·X^T)| = 1.776e-15`、`max|3M_im − Im(X·X^T)| = 1.776e-15`（纯舍入） |
| 套用 Hermitian 分解是错的 | 同数据 `max|3M_im − Im(X·X^H)| = 1.806e+01` |
| `P1`/`P2` 对称，转置视图成立 | `max|P1 − P1^T| = 0`、`max|P2 − P2^T| = 0`；对角虚部保留（`Im(C00)` −0.689182 与 `Im(X·X^T)` 一致） |
| 3M 的误差全部集中在对角 | 68 组尺寸/分布扫描中每组的 `max_abs` 与对角列 `diag` 完全相等；`uniform[-5,5]` 上 61/68 组按阈值通过，7 组失败全是大 k 的 uniform 组（1024²：1.09e-2；2048²：1.46e-2/1.76e-2；4096²：3.08e-2/3.18e-2；512×2048：1.64e-2/1.32e-2） |
| 直算对角可把 max_abs 拉回阈值内 | 512×2048：1.25e-2（FAIL）→ 8.73e-3（PASS）；1024×1024(T)：1.10e-2 → 6.41e-3；2048×2048：1.71e-2 → 9.77e-3 |
| int8 路径与 golden 一致 | 512×512 与 256×1024 的 `ACL_INT8` 用例 max_abs = 0.00e+00（int8 精确提升，小值域内乘积和可精确表示） |
| 三角写保护与 quick return | 模型全部用例 `untouched = True`；`k=0,beta=(1,0)` 时 C 逐位不变；`k=0,beta=(2,−3)` 时 uplo 三角精确缩放 |
| 高斯分布输入余量充足 | `N(0,1)` 输入在 4096² 上 max_abs 仅 3.74e-3/3.16e-3，直算对角非必需 |

**性能标准。** 口径为 **kernel-to-kernel**（任务书 §3.3）：`gpu_baseline.csv` 的 `gpu_ms` 是 GPU 侧 cuBLAS `cublasCsyrk3mEx` 由 nsys/profiling 采集的 **kernel-only** 耗时；
NPU 侧用 `msprof op` 采集单算子 kernel 的 `Task Duration(us)`，除以 1000 转 ms 后比较。

| 项 | 判据 / 方法 |
| --- | --- |
| 单 case | NPU kernel 平均耗时 ≤ `gpu_ms` / 0.4（即达到 `gpu_ms` 的 0.4 倍以上） |
| 整体 | 全部性能 case 的加速比算术平均 ≥ 0.5；与单 case 判据**同时**满足 |
| 采样 | warmup 5 次（不计入）+ 后续 10 次有效样本算术平均；返回非 SUCCESS 的样本剔除 |
| 正式依据 | `msprof op` 的 `Task Duration(us)`（`OPPROF_*/OpBasicInfo.csv`）；**不得**用 GTest 的 `[PERF] avg_us` 代替 |
| 快速回归 | `verify_performance.py` 解析 `[PERF] avg_us`（`aclrtEvent` 夹 10 次下发，含下发开销），只作趋势判断 |
| int8 补充 | `Atype=ACL_INT8` 路径性能由开发者补充采集，为便于对比沿用 `ACL_COMPLEX64` 的 `gpu_ms` 基线 |

性能用例共 200 条（`TC_PF_*`），前 5 条为典型 case（`gpu_ms` 取自 `gpu_baseline.csv`，GPU 实测回填）：`UPPER/N/512/512` 0.045306、`UPPER/N/1024/1024` 0.2543576、`UPPER/N/2048/2048` 1.4173186、`LOWER/T/2048/2048` 1.270021、`UPPER/C/1024/256` 0.063767。

## 兼容性分析

| 维度 | 结论 |
| --- | --- |
| ABI / 既有接口 | 纯新增接口，不改动任何既有声明与实现；`include/cann_ops_blas.h` 仅在 C++ 区内追加一条声明与文档注释 |
| 与 cuBLAS 参数对应 | 13 参逐一对应：`void* A` + `Atype`/`Ctype` 是 cuBLAS Ex 家族的标准形态，调用方可直接迁移 |
| 与 `aclblasCsyrk` 的关系 | 语义一致（同一数学定义），但 3M 舍入过程不同，**不保证逐位一致**；`Atype = ACL_COMPLEX64` 时两者可互换调用，差异在精度阈值内 |
| 与 `aclblasCsyrkEx` 的关系 | 独立接口，互不依赖、互不调用；本算子行为不因 `CsyrkEx` 是否合入而改变 |
| 与 `cgemm3m` / `cgemm` 的关系 | 3M 分解的数学形式来自 `cgemm3m`；中大规模 Phase 1 复用 `cgemm` 的 `gemm_cgemm_triangular_products_do`（三角三产品），但 workspace 布局与 tiling 由本算子自行管理，互不影响。单算子构建时需在 `blas/CMakeLists.txt` 保留该源文件（与 `csyrkx` 同款规则） |
| 状态码约定 | 与仓内其他 BLAS 接口一致（枚举非法 → `INVALID_ENUM`）；与 cuBLAS 的 `INVALID_VALUE` 差异已在 README 与"算子约束限制"中明示 |
| 标量位置 | 同时接受 Host 与 Device 指针（共享探针 `ReadScalarFromHostOrDevice()`），老代码只传 Host 指针不会退化 |
| 测试框架 | 复用 `test/syrk/` 的 CSV 驱动框架（`csv_loader.h`、`fill.h`、`verify.h`、`blas_test.h`）与 `ops_blas_add_gtest_tests` 构建宏，不影响既有测试目标 |
| 下游可维性 | 四个 kernel 与四组 tiling 结构一一对应 `csyrk3m_ex_kernel.h` / `csyrk3m_ex_tiling_data.h`；host 侧 `Validate`/`Launch` 拆分 + `OP_LOG*` 符合仓内 host.cpp 规范，新增 dtype 只需改白名单与 Phase 0 分支 |
