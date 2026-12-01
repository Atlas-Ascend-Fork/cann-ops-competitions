# aclblasGemmEx / aclblasSgemmEx / aclblasCgemmEx 类算子设计文档（Atlas A2/A3，arch22）

> 依据《aclblasGemmEx_SgemmEx_CgemmEx_AtlasA2_A3_task_doc.md》（2026-10-28 发布）编写，按官方设计模板组织。
> 交付目标仓：https://gitcode.com/cann/ops-blas （实现 `blas/gemm_ex/arch22/`，三个接口同目录）。

---

# 1. 需求背景（required）

## 1.1 需求来源

CANN 生态 10 月社区任务「3个GemmEx类算子开发（A2/A3）」。在 ops-blas 仓为 Atlas A2/A3（arch22，
性能测试设备 Atlas 800T A2 (910B3)）补齐三个扩展版通用矩阵乘接口（参数口径一律以 cuBLAS 官方文档为准）：

```text
C = alpha · op(A) · op(B) + beta · C        （列主序；op(A) m×k、op(B) k×n、C m×n）
aclblasGemmEx  ：19 参，与 cublasGemmEx 同构（computeType + algo 入参）
aclblasSgemmEx ：17 参，与 cublasSgemmEx 同构（实数 alpha/beta，无 computeType/algo）
aclblasCgemmEx ：17 参，与 cublasCgemmEx 同构（复数 alpha/beta，无 computeType/algo）
```

| 材料 | 用途 |
| --- | --- |
| 任务书 `aclblasGemmEx_SgemmEx_CgemmEx_AtlasA2_A3_task_doc.md` | 三接口口径与仓内现状差异表（§2.1/§2.3）、校验顺序（§2.5）、精度/性能门槛（§3）、交付件（§4–§5） |
| `test_cases/`（gemm_ex / sgemm_ex / cgemm_ex 各 200 条基线、gen_csv.py、verify_*.py、README） | 官方用例、GPU 标杆、msprof op 采样口径 |
| ops-blas 仓 | 工程框架与同族模板 |

## 1.2 背景介绍

### ops-blas 现状分析

| 对象 | 现状 | 对本任务的意义 |
| --- | --- | --- |
| `include/cann_ops_blas.h` | `aclblasGemmEx`（L702，19 参，与 cuBLAS 同构）、`aclblasSgemmEx`（L707）、`aclblasCgemmEx`（L712）声明**均已存在**（任务书发布时 SgemmEx 为 15 参强类型变体、CgemmEx 无声明——窗口期内已按 cuBLAS 口径修正/新增） | 按 cuBLAS 同构声明实现 arch22 版本；合入前核对声明与任务书 §2.3 逐参数一致，禁止私有平行接口 |
| `blas/gemm_ex/` | 仅 `arch35/` 实现；`README.md` 标注 Atlas A2/A3「不支持」 | 本任务补齐 `arch22/` 实现并把 README 产品支持表 A2/A3 更新为「支持」（任务书 §2.1 说明） |
| `blas/gemm/arch22/`（本仓开发分支 `gemm_ex/arch22` 亦有同族组织） | 单精度 Sgemm 的 Matmul API 管线（INNER_PRODUCT/ND/双缓冲） | 实数主路径的直接 fork 底座：tile 网格、K 轮次、epilogue α/β 折叠 |
| `test/gemm_ex/` | arch35 测试组织已有 | 扩展 arch22 目标注册（CSV 驱动 GTest） |

### 功能缺口与本任务差异点

**arch22 三接口缺失**。相对底座（Sgemm arch22）的差异即主要工作量：

1. **dtype 分派（Ex 扩展口径）**：Atype/Btype/Ctype/computeType 入参——主路径
   `ACL_FLOAT`（GemmEx/SgemmEx）与 `ACL_COMPLEX64`（CgemmEx）；扩展混合精度组合
   （FP16/BF16 等）按 §2.4/§3.5 覆盖要求执行，超出支持集返回 `NOT_SUPPORTED`；
2. **GemmEx 的 computeType/algo 支持集**：校验顺序中位于 A/B/C 指针校验之后、
   no-op 短路之前；algo 不支持 → `NOT_SUPPORTED`；
3. **CgemmEx 复数语义**：alpha/beta 为复数，A/B/C interleaved complex64；OP_C 为
   共轭转置（与 OP_T 有区别）；实部/虚部分别参与乘加；
4. **特殊短路**：`beta == 0 且 C == nullptr` 时直接返回 SUCCESS（全程不访问 C）——
   区别于常规「C 在 beta 非零时不可为空」；`alpha = 0 且 beta 给定` 时 `C = beta·C`
   结果须位精确（任务书 §2.5 特例）；
5. **校验顺序**（§2.5）：handle → m/n/k 非负 → lda/ldb/ldc → alpha/beta 判空 →
   Atype/Btype/Ctype 支持集 → transA/transB 枚举 → A/B/C 指针 →（GemmEx）
   computeType/algo → no-op 短路。

# 2. 需求分析（required）

## 2.1 需求描述

在 `blas/gemm_ex/arch22/` 实现三接口：transA/transB 全组合（N/T/C）× m/n/k 扫描
（含 4096³ 大档）× lda/ldb/ldc（紧凑与 padding）× alpha/beta 特殊值（含 α=0/β=0/
β=1）× dtype 主路径与扩展组合 × Inf/NaN 与负向用例（非法枚举/负维度/低前导维/
空指针/不支持 dtype 组合与 computeType/algo）。

精度按生态开源精度标准（FLOAT32 档：rtol = atol = 2⁻¹³，matched_ratio ≥ 0.99，
max_abs ≤ 1e-2 或 32·ULP；扩展 dtype 按对应档；Inf/NaN 等效规则）；golden：
GemmEx/SgemmEx 用 Netlib `cblas_sgemm`，CgemmEx 用 Netlib `cblas_cgemm`
（实部/虚部分别全矩阵比对）。性能 msprof op 模式 task duration，5 次 warmup +
10 次有效采样均值，逐 case ≤ GPU gpu_ms × **1.25**（≥ 0.8× GPU）。

## 2.2 需求拆解

| # | 需求 | 来源 | 设计对应 |
| --- | --- | --- | --- |
| R01 | 三接口同目录落位、声明与 cuBLAS 同构 | §2.2/§2.3 | 文件布局 + 声明核对（§3.2.0） |
| R02 | dtype 分派（主路径 FLOAT32/COMPLEX64，扩展组合按支持集） | §2.1/§2.4 | dtype 分派表 + 转换平面（§3.2.2） |
| R03 | 校验顺序（含 GemmEx computeType/algo 支持集位置） | §2.5 | Host 校验链（§3.2.1） |
| R04 | no-op/短路：m/n=0；k=0 仅 β 缩放；α=0 按 β 缩放（位精确）；β=0 且 C 空直接 SUCCESS | §2.1/§2.5 | Host 快速分支 + 位精确 β 缩放 kernel（§3.2.1/§3.2.2） |
| R05 | CgemmEx OP_C 共轭转置 ≠ OP_T；实/虚部分别乘加 | §2.1/§2.5 | 复数平面 pack 符号翻转（§3.2.2） |
| R06 | 精度 FLOAT32 档 + golden 三口径 | §3.2 | 测试工程（§4.2） |
| R07 | 性能逐 case ≤ 1.25×GPU（msprof op） | §3.3 | 性能反算与预算（§3.2.5） |
| R08 | README 产品支持表 A2/A3 → 支持 | §2.1 | 文档更新（§4.2） |

# 3. 详细设计（required）

## 3.1 算子分析

### 3.1.1 数学公式

```text
C = alpha · op(A) · op(B) + beta · C
实数路径（GemmEx/SgemmEx）：op(A)=A / Aᵀ / Aᴴ（实数 C≡T）
复数路径（CgemmEx）：OP_T 为转置、OP_C 为共轭转置（虚部取负），二者结果不同；
  复数乘加 (a+bi)(c+di) = (ac−bd) + (ad+bc)i，实部/虚部分别累加
alpha/beta：GemmEx 为 void*（类型随 computeType）、SgemmEx 为 float*、CgemmEx 为 aclblasComplex*（Host 指针）
```

### 3.1.2 支持数据类型

主路径：GemmEx/SgemmEx Atype/Btype/Ctype = `ACL_FLOAT`；CgemmEx = `ACL_COMPLEX64`。
扩展混合精度组合（FP16/BF16 等）按 README 宣称支持范围；超出支持集返回
`NOT_SUPPORTED`。m/n/k/ld 与 trans 为运行时入参。

## 3.2 算子实现

### 3.2.0 文件布局（对齐仓内族组织）

```text
blas/gemm_ex/arch22/
├── gemm_ex_host.cpp            # aclblasGemmEx 入口（19 参）：校验链/dtype 分派/computeType-algo/tiling/发射
├── sgemm_ex_host.cpp           # aclblasSgemmEx 入口（17 参）：共用校验与 tiling 组装
├── cgemm_ex_host.cpp           # aclblasCgemmEx 入口（17 参）：复数标量与平面参数
├── gemm_ex_kernel.cpp/.h       # 实数 Matmul 管线 kernel（fork gemm/arch22 组织）
├── cgemm_ex_kernel.cpp/.h      # 复数平面 kernel（四实积/或 3M 路径）
└── gemm_ex_tiling_data.h       # tiling 结构（dtype 平面参数 + tile 网格 + 尾块）
include/cann_ops_blas.h         # 声明已存在（L702/L707/L712），合入前核对与 §2.3 逐参数一致
blas/gemm_ex/README.md          # 产品支持表 A2/A3：支持（任务书 §2.1）
test/gemm_ex/arch22/            # CSV 驱动 GTest（三接口按 op 列分派）
```

### 3.2.1 Host 侧设计

1. **校验链**（严格按任务书 §2.5 顺序）：handle 判空（`HANDLE_IS_NULLPTR`）→
   m/n/k < 0（`INVALID_VALUE`）→ lda/ldb/ldc 前导维约束（`INVALID_VALUE`）→
   alpha/beta 判空（`INVALID_VALUE`）→ Atype/Btype/Ctype 支持集
   （`NOT_SUPPORTED`）→ transA/transB 枚举合法性（`INVALID_ENUM`）→ A/B 指针
   （k>0 且 α≠0 时非空）/ C 指针（β≠0 时非空；**β==0 时 C 允许为空**）→
   （仅 GemmEx）computeType/algo 支持集（`NOT_SUPPORTED`）→ no-op 短路。
2. **快速分支**：m=0 或 n=0 → SUCCESS；k=0 或 α=0 → 仅 `C = beta·C`
   （β=1 不变、β=0 置零、其余逐元素缩放，不引用 A/B；**α=0 时 C=beta·C 须位精确**
   ——β 缩放走单乘法、无加法链）；**β==0 且 C==nullptr → 直接 SUCCESS**。
3. **dtype 分派 tiling**：按 (Atype, Btype, Ctype, computeType) 查分派表得到
   装载平面布局（FP32 直入 / 半精度转换 / 复数 deinterleave）与 tile 参数；
   经 kernel 直调发射（handle 绑定 stream）。

### 3.2.2 Kernel 侧设计（Matmul 管线 + 复数平面，本任务技术主体）

AIC+AIV 协同（fork `blas/gemm/arch22` Matmul API 管线组织）：

- **实数路径（GemmEx/SgemmEx）**：A/B tile 双缓冲 ping-pong 装载 → Mmad 累加
  （FP32 路径或 FP16 hi/lo 补偿，对齐仓内 Sgemm arch22 双路线）→ epilogue
  α/β 折叠 → 仅写 C 逻辑 m×n 区域；
- **dtype 转换平面**：扩展 dtype（FP16/BF16）在 AIV pack 阶段转换为计算平面
  （FP32 或 FP16 Mmad），C 按输出 dtype 收窄写回；转换与装载同 pass 完成；
- **复数路径（CgemmEx）**：AIV pack 把 interleaved complex64 deinterleave 为
  Ar/Ai、Br/Bi 平面（OP_T 转置视图装载；OP_C 对虚部平面符号翻转——与 OP_T
  区分）→ AIC 四实积（T0=ArBr、T1=AiBi、T2=ArBi、T3=AiBr，两对共享 tile）→
  epilogue `Re=T0−T1、Im=T2+T3` + 复数 α/β 交叉缩放 → interleave 写回；
  精度平面：FP16 Mmad 叠 hi/lo 补偿或 Matmul FP32 路径（spike 对拍择优）；
- **β 缩放短路径**：k=0/α=0 时跳过乘积，仅 β 缩放 kernel（位精确单乘）；
- **小形状路径**：m 或 n ≤ 16 走 AIV 单发射（向量 FMA + 树归约；复数为平面化
  复数 FMA）；
- **管线纪律**（910B 实测事件定律）：事件 id 0/1 = MTE2→V ping-pong 奇偶、
  Set/Wait 相邻配对、id 7 不可用、等待对不足补 PipeBarrier。

### 3.2.3 调用与执行流程

```text
aclblas{GemmEx,SgemmEx,CgemmEx} ─校验链（§2.5 顺序）→ 标量读取 → 快速分支
  → dtype 分派 tiling → kernel<<<grids, stream>>>
       ├─ AIV: pack（实数直入/半精度转换/复数 deinterleave + OP_C 符号翻转）
       ├─ AIC+Matmul: 乘积（实数管线 / 复数四实积）
       └─ AIV: epilogue（α/β 折叠（复数交叉缩放）+ 裁剪写回）
```

### 3.2.4 关键技术点与风险

| 风险 | 缓解 |
| --- | --- |
| 声明与 cuBLAS 口径核对（SgemmEx 参数个数、CgemmEx 复数标量） | 合入前逐参数核对任务书 §2.3 与头文件 L702/L707/L712 |
| 扩展 dtype 组合支持集与 NOT_SUPPORTED 判定 | 分派表单点维护；负向用例覆盖不支持组合与 algo |
| α=0 时 C=beta·C 位精确 | β 缩放单乘法 kernel（无加法链），专项用例位比对 |
| 复数 OP_C/OP_T 混淆 | pack 符号位单点维护 + 非对称复数矩阵专项对拍 cblas_cgemm |
| CgemmEx 4096³ 四实积效率（§3.2.5） | 两对共享 tile + Cube 效率 ≥0.85×Sgemm；spike 校准 |

### 3.2.5 性能设计反算（R07）

判据 = GPU gpu_ms × 1.25（msprof op task duration）。官方 gpu_baseline.csv 锚点：

| 接口 | case | m×n×k | GPU gpu_ms | 达标线(ms) |
| --- | --- | --- | --- | --- |
| aclblasGemmEx | gemm_ex-base-002 | 4096³ | 7.231 | 9.04 |
| aclblasSgemmEx | sgemm_ex-base-002 | 4096³ | 7.231 | 9.04 |
| aclblasCgemmEx | cgemm_ex-base-002 | 4096³ | 28.650 | 35.81 |

实数两接口与 Sgemm 等价（复用 arch22 Matmul 管线，4096³ 既有覆盖）；CgemmEx
四实积 ≈ 4× 实数工作量（H100 复数档 28.6ms ≈ 4× 实数档）——两对共享 tile 摊薄
装载，预算 ~4×7.2/0.9 ≈ 32ms 对 35.8ms 达标线留 ~10% 余量，spike 以 4096³
N/N 实测校准后回填自测报告。

### 3.2.6 UB 与调度预算

AIC Cube grid × AIV pack/combine 协同；每 tile UB：实数两平面 + 累加器（复数四平面，
hi/lo 翻倍 → tile 位宽 64/128 自适应，UB ≤ 190KB）；无 GM 中转 workspace
（除 Matmul API 内部）。

## 3.3 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Atlas A2 系列产品（性能测试设备 Atlas 800T A2 (910B3)） | √ |
| Atlas A3 系列产品 | √ |

自验证只需覆盖一种款型（精度建议 910B3 或 A3，性能建议 910B3，任务书 §3.1）。

## 3.4 算子约束限制

三接口列主序前导维布局（不支持任意非连续与广播）；dtype 组合超出支持集 →
`NOT_SUPPORTED`；`β==0 且 C==nullptr` 直接 SUCCESS；α=0 时 `C=beta·C` 位精确；
C 原地覆写；alpha/beta Host 指针；异步执行依赖 handle 绑定 stream；
确定性不要求（浮点累加非 bit-exact，除 α=0 特例）。

# 4. 可维可测分析

## 4.1 精度/性能标准

- 精度：FLOAT32 档（rtol = atol = 2⁻¹³，ratio ≥ 0.99，max_abs ≤ 1e-2 或 32·ULP）；
  扩展 dtype 按对应档；Inf/NaN 等效规则（同 NaN/同号 Inf/NaN~±Inf 等效）；
  golden：GemmEx/SgemmEx = `cblas_sgemm`；CgemmEx = `cblas_cgemm`（实/虚部分别全矩阵）。
- 性能：msprof op task duration，5 warmup + 10 有效样本均值，逐 case ≤ 1.25×GPU；
  GTest `[PERF] avg_us` 仅作交叉验证。

## 4.2 测试方案

1. **用例**：官方三接口 CSV 全量接入（trans 全组合、m/n/k 扫描含 4096³、
   lda/ldb/ldc 紧凑与 padding、alpha/beta 特殊值（含 α=0 位精确、β=0 且 C 空）、
   dtype 主路径与扩展组合、复数输入全零/纯实/纯虚/一般四类、Inf/NaN、负向用例
   （非法枚举/负维度/低前导维/空指针/不支持 dtype 组合/computeType/algo））；
2. **工程**：`test/gemm_ex/arch22/` CSV 驱动 GTest（三接口按 op 列分派）；
   编译入口 `bash build.sh --ops=gemm_ex --soc=ascend910b3`（A3 对应 --soc）；
3. **精度回归**：三接口全量（CgemmEx 实/虚部分别统计；α=0 特例位比对）；
4. **性能回归**：PERF 用例逐条 msprof op 采集，输出 vs 标杆余量表；
5. **README**：`blas/gemm_ex/README.md` 产品支持表 A2/A3 更新为「支持」；
   复现步骤（构建、gtest filter、msprof、golden 三口径构建说明）。

## 4.3 兼容性分析

- 声明已存在与 950PR 共用（合入前核对 cuBLAS 同构），禁止私有平行接口；
- arch22 与 arch35 实现并存互不影响（只读引用 arch35 参考实现）；
- 与 `blas/gemm/arch22`（Sgemm）底座只读引用，不改 Sgemm 路径；
- 不引入仓外依赖（golden Netlib CBLAS 随测试工程提供）。

# 5. 参考链接

1. 任务书：aclblasGemmEx_SgemmEx_CgemmEx_AtlasA2_A3_task_doc.md（2026-10-28）
2. cuBLAS cublasGemmEx / cublasSgemmEx / cublasCgemmEx：https://docs.nvidia.com/cuda/cublas/index.html
3. Netlib sgemm / cgemm：https://www.netlib.org/blas/sgemm.f 、https://www.netlib.org/blas/cgemm.f
4. 生态算子开源精度标准：https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md
5. ops-blas 仓：https://gitcode.com/cann/ops-blas
