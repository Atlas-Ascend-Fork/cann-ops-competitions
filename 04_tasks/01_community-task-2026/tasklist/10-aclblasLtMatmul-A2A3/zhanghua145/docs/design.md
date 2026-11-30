# aclblasLtMatmul 算子设计文档（Atlas A2/A3，arch22）

> 依据《aclblasLtMatmul_A2_task_doc.md》（2026-10-28 发布）编写，按官方设计模板组织。
> 交付目标仓：https://gitcode.com/cann/ops-blas （实现 `blas/lt_matmul/arch22/`，接口实现挂接仓内 blasLt 框架）。

---

# 1. 需求背景（required）

## 1.1 需求来源

CANN 生态 10 月社区任务「aclblasLtMatmul算子开发（A2/A3)」。在 ops-blas 仓为
Atlas A2/A3（arch22，性能测试设备 Atlas 800T A2 (910B3)）实现 cuBLASLt 风格单精度
矩阵乘 `aclblasLtMatmul`（对标 cuBLAS `cublasLtMatmul`）：

```text
D = alpha · op(A) · op(B) + beta · C
D 可与 C 原地（C == D）或异地（C != D，dtype/行列数/memory order 须一致）计算
主路径 FLOAT32（Atype/Btype/Ctype = ACL_FLOAT，computeType/scaleType = FLOAT32）
四个 layout 描述符固定 order = ACLBLASLT_ORDER_ROW：前导维按行主序解释为「一行元素数（行宽）」，
ld == 0 时按行宽归一（等价紧凑布局）；本任务仅支持单 batch（batchCount = 1、stridedBatchOffset = 0）
epilogue（Bias/ReLU/GELU）不在主路径范围（对齐 EPILOGUE_DEFAULT）
```

| 材料 | 用途 |
| --- | --- |
| 任务书 `aclblasLtMatmul_A2_task_doc.md` | 接口签名（§2.3）、参数/校验语义（§2.4–§2.5）、精度/性能门槛（§3.2–§3.5）、交付件要求（§4–§5） |
| `test_cases/`（blasLtMatmul_test.csv 200 条、gpu_baseline.csv、gen_csv.py、verify_*.py、README） | 官方用例、GPU 标杆、msprof op 采样口径 |
| ops-blas 仓 | blasLt 框架与同族模板 |

## 1.2 背景介绍

### ops-blas 现状分析

| 对象 | 现状 | 对本任务的意义 |
| --- | --- | --- |
| `include/cann_ops_blasLt.h` | `aclblasLtMatmul` 声明**已存在**（L909-924，与现网/950PR 共用；句柄 `aclblasLtHandle_t`、显式 workspace/stream 入参） | 本任务仅补齐 A2/A3 实现，禁止私有平行接口（任务书 §2.1/§2.3） |
| `blasLt/`（仓内框架） | api/internal/matmul/matrix_transform/common 分层已存在（api 层 `aclblaslt_matmul.cpp` 为现网入口） | 挂接点：A2/A3 路径在框架内分派到 `blas/lt_matmul/arch22/` kernel |
| `test/blasLtMatmul/` | 测试工程已有（golden/param 公共件 + arch35 目标） | 复用通用测试框架，注册 arch22 目标（任务书 §5 惯例） |
| `blas/gemm/arch22/` | 实数 Sgemm（Matmul API 管线） | 行主序等价转换为列主序单 GEMM 的复用底座 |

### 功能缺口与本任务差异点

**arch22 LtMatmul 缺失**。相对底座（Sgemm arch22）的差异即主要工作量：

1. **描述符化接口**：computeDesc（transA/transB、computeType/scaleType、
   pointerMode）+ 四个 MatrixLayout 描述符（dtype/order/ld/batchCount/
   stridedBatchOffset）——Host 侧解析描述符并校验（order 非 ROW →
   `NOT_SUPPORTED`；batchCount ≠ 1 → 布局非法 `INVALID_VALUE`）；
2. **行主序语义**：ORDER_ROW 下 ld = 行宽——行主序 m×k 的 A 转换为
   「列主序 k×m 的 Aᵀ 视图」（B/C/D 同理），复用列主序 Matmul 管线（零拷贝视图
   变换：仅交换维度解释与 ld 语义，不改物理数据）；
3. **C/D 原地与异地双路径**：C==D 原地（Cdesc 须与 Ddesc 相同布局，不得省略）；
   C!=D 异地（D 独立覆写，C 只读——β 缩放源为 C，写回目标为 D）；
4. **显式 workspace/stream 契约**：workspace 由调用方分配（16B 对齐校验、
   非空时容量按 algo->max_workspace_bytes 校验）；stream 为显式入参
   （非 handle 绑定）；
5. **校验顺序特殊**：handle → 描述符判空 → alpha/beta 判空 → pointerMode →
   `m=0/n=0` no-op（此时布局非法或 A/B/D 空也返回 SUCCESS）→ 布局合法性 →
   A/B/D 判空 → workspace（任务书 §2.5 明确顺序）。

# 2. 需求分析（required）

## 2.1 需求描述

在 `blas/lt_matmul/arch22/` 实现 `aclblasLtMatmul`：m/n/k 扫描（含 4096³ 大档与
非对齐档）× transA/transB 全组合（N/T/C，实数 C≡T）× ld 归一（ld==0 紧凑与
ld>行宽 padding）× alpha/beta 特殊值（含 α=0/β=0/β=1 quick 分支）×
原地/异地双路径 × 负向用例（描述符空/布局非法/order 非 ROW/batchCount≠1/
workspace 未对齐/容量不足等）。

精度按生态开源精度标准 FLOAT32 档（rtol = atol = 2⁻¹³，matched_ratio ≥ 0.99，
max_abs ≤ 1e-2 或 32·ULP；Inf/NaN 等效规则）；golden 由 cblas（Netlib 实数 GEMM）
按行主序语义生成。性能 msprof op 模式 task duration，5 次 warmup + 10 次有效采样
均值，逐 case ≤ GPU gpu_ms × **1.25**（≥ 0.8× GPU）。

## 2.2 需求拆解

| # | 需求 | 来源 | 设计对应 |
| --- | --- | --- | --- |
| R01 | `D = α·op(A)·op(B) + β·C`（描述符化、行主序） | §2.1 | 行主序→列主序视图变换 + Matmul 管线（§3.2.2） |
| R02 | C==D 原地 / C!=D 异地双路径 | §2.1/§2.5 | epilogue 双路径（§3.2.2） |
| R03 | 校验顺序（m=0/n=0 no-op 先于布局/A/B/D/workspace） | §2.5 | Host 校验链（§3.2.1） |
| R04 | order 非 ROW → `NOT_SUPPORTED`；batchCount≠1/stridedBatchOffset≠0 → `INVALID_VALUE` | §2.4/§2.5 | 描述符校验（§3.2.1） |
| R05 | m=0/n=0 no-op；k=0 仅 β 缩放；α=0 按 β 缩放 D | §2.1/§2.5 | Host 快速分支（§3.2.1） |
| R06 | workspace 16B 对齐 + algo 容量校验；显式 stream | §2.4 | Host 校验 + 下发（§3.2.1） |
| R07 | 精度 FLOAT32 档 + Inf/NaN 等效 | §3.2 | 测试工程（§4.2） |
| R08 | 性能逐 case ≤ 1.25×GPU（msprof op） | §3.3 | 性能反算与预算（§3.2.5） |

# 3. 详细设计（required）

## 3.1 算子分析

### 3.1.1 数学公式

```text
D = alpha · op(A) · op(B) + beta · C
op(A)：transA ∈ {N, T, C}（实数 C≡T），op(A) 为 m×k；op(B) 为 k×n；C/D 为 m×n
行主序布局（ORDER_ROW）等价变换：行主序 m×k 矩阵 X（行宽 ld）≡ 列主序 k×m 矩阵 Xᵀ'
（ld 为列数）——四个操作数统一按「列主序 + 交换行列解释」装载，复用列主序
Matmul 管线（零拷贝视图变换）
ld == 0 归一：ld = 行宽（紧凑布局）
```

β 项源为 C（读），α 项写 D（原地时 C/D 同址）。

### 3.1.2 支持数据类型

主路径 A/B/C/D = FLOAT32（layout dtype = `ACL_FLOAT`）；alpha/beta 类型对应
computeType/scaleType（FLOAT32；pointerMode 由 computeDesc 描述，Host 或 Device）。
m/n/k 与描述符为运行时入参。

## 3.2 算子实现

### 3.2.0 文件布局（挂接仓内 blasLt 框架）

```text
blasLt/api/aclblaslt_matmul.cpp      # 框架入口（已有）：描述符解析 → 架构分派
                                        #（新增 arch22 分派分支）
blas/lt_matmul/arch22/
├── lt_matmul_host.cpp               # arch22 路径：校验链/视图变换/tiling/发射
├── lt_matmul_kernel.cpp/.h          # Matmul 管线 kernel（fork gemm/arch22 组织）
└── lt_matmul_tiling_data.h          # tiling 结构（行主序视图参数 + 尾块）
test/blasLtMatmul/arch22/            # 注册 arch22 目标（复用通用 golden/param）
include/cann_ops_blasLt.h            # 声明已存在（L909-924），无需修改
```

### 3.2.1 Host 侧设计

1. **校验链**（严格按任务书 §2.5 顺序）：lightHandle 判空（`NOT_INITIALIZED`）→
   computeDesc/Adesc/Bdesc/Cdesc/Ddesc 判空与 pointerMode 支持（`INVALID_VALUE`）→
   alpha/beta 判空（`INVALID_VALUE`）→ **m=0 或 n=0 → SUCCESS no-op**（描述符与
   alpha/beta 已非空即可，布局/A/B/D 状态不再校验）→ 布局合法性（order 非
   `ACLBLASLT_ORDER_ROW` → `NOT_SUPPORTED`；batchCount ≠ 1 或
   stridedBatchOffset ≠ 0 → `INVALID_VALUE`；ld 约束：transA=N 时 lda ≥ max(1,k)
   否则 ≥ max(1,m)；transB=N 时 ldb ≥ max(1,n) 否则 ≥ max(1,k)；ldc/ldd ≥
   max(1,n)；ld==0 按行宽归一）→ A/B/D 指针判空（需执行计算时，`INVALID_VALUE`）→
   workspace 非空须 16B 对齐（`INVALID_VALUE`）；algo 非空时
   workspaceSizeInBytes ≥ algo->max_workspace_bytes（`INVALID_VALUE`）。
2. **快速分支**：k=0 → 仅 β 缩放（不引用 A/B）；α=0 → β=1 时 D=C（原地直通或
   C→D 拷贝）、β=0 时 D 置零、其余 β 逐元素缩放（不引用 A/B）。
3. **视图变换 tiling**：行主序→列主序「交换行列解释 + ld 语义转换」参数
   （零拷贝）；尾块/padding 参数；经 kernel 直调发射到**显式 stream** 入参。

### 3.2.2 Kernel 侧设计（视图变换 + Matmul 管线 + 双路径 epilogue）

AIC+AIV 协同（fork `blas/gemm/arch22` Matmul 管线组织）：

- **视图变换装载**：行主序 m×k 的 A（行宽 lda）按列主序 k×m 装载（元素地址
   A[i + j×lda]（行主序 (i,j)）≡ 列主序 Aᵀ'[j + i×lda]——MTE2 装载按交换后的
   连续段组织，物理布局零拷贝；transA 语义在视图基础上叠加（N/T/C 组合归一为
   4 种装载形态：NN/NT/TN/TT）；
- **Matmul 管线**：A/B tile 双缓冲 ping-pong → Mmad 累加（FP32 路径或 FP16 hi/lo
   补偿，对齐仓内 Sgemm arch22 双路线）→ epilogue；
- **epilogue 双路径**：α·P 折叠后——原地（C==D）：`D = α·P + β·C_old`
  （读改写同址，段内一次完成）；异地（C!=D）：`D = α·P + β·C`（C 只读段装载、
  D 独立写回，两条 MTE2/MTE3 流）；仅写 D 的逻辑 m×n 区域（ld padding 不写）；
- **k=0/α=0 短路**：跳过乘积，仅 β 缩放路径（原地/异地同分派）；
- **显式 stream**：kernel 直调发射到接口 stream 入参（非 handle 绑定——与
  cublasLt 一致）。

### 3.2.3 调用与执行流程

```text
aclblasLtMatmul ─框架描述符解析→ arch22 分派 ─校验链（§2.5 顺序）
  → 快速分支（m/n=0、k=0、α=0）→ 视图变换 tiling → kernel<<<grids, stream(显式)>>>
       ├─ AIC：视图化 tile 装载 → Matmul 管线
       └─ AIV：epilogue{原地：读改写同址 / 异地：C 读段 + D 写流} + 短路 β 缩放
```

### 3.2.4 关键技术点与风险

| 风险 | 缓解 |
| --- | --- |
| 行主序 ld 语义转换错误（行列解释交换） | 视图变换参数单点维护 + 行主序专项对拍 golden（含 ld==0 归一与 padding 档） |
| 异地路径 C 读/D 写双流开销 | C 段与 P 段重叠装载（ping-pong）；β=0 时跳过 C 读 |
| m=0/n=0 先于布局校验的顺序 | 校验链单点维护（任务书 §2.5 明确：no-op 时布局非法也返回 SUCCESS） |
| workspace/algo 契约 | 16B 对齐 + algo 容量校验单点；本设计 workspace 需求 = Matmul 内部（无额外） |

### 3.2.5 性能设计反算（R08）

判据 = GPU gpu_ms × 1.25（msprof op task duration）。官方 gpu_baseline.csv 锚点：

| case | transA/B | m×n×k | GPU gpu_ms | 达标线(ms) |
| --- | --- | --- | --- | --- |
| blasLtMatmul-base-002 | N/N | 4096³ | 7.218 | 9.02 |

大档与单 GEMM 基线等价（GPU 同 7.2ms 档）：复用 Sgemm arch22 Matmul 管线
（4096³ 既有覆盖）+ 视图变换零拷贝 + 描述符解析 Host 开销（≤ 5us）——对
9.02ms 达标线余量充足；非对齐档（m=1088/n=955/k=2027 等）按尾块 tile 裁剪
核算。采集口径：msprof op 自带 5 warmup + 10 采样均值；spike 以 4096³ N/N +
非对齐 T/N 双锚点校准后回填自测报告。

### 3.2.6 内存与 workspace

workspace 需求 = Matmul 管线内部（无额外 GM 中转）；algo=null 时走隐式
heuristics 默认路径（无容量校验）；无持久缓存。

## 3.3 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Atlas A2 系列产品（性能测试设备 Atlas 800T A2 (910B3)） | √ |
| Atlas A3 系列产品 | √ |

自验证只需覆盖一种款型（精度建议 910B3 或 A3，性能建议 910B3，任务书 §3.1）。

## 3.4 算子约束限制

四个 layout order 固定 ROW、batchCount=1、stridedBatchOffset=0（order 非 ROW →
`NOT_SUPPORTED`，batch 违例 → `INVALID_VALUE`）；C/D dtype/行列数一致；
原地时 Cdesc 与 Ddesc 相同布局（不得省略）；ld==0 按行宽归一；workspace 非空
须 16B 对齐；stream 为显式入参；异步执行读回前须同步该 stream；
epilogue 主路径 EPILOGUE_DEFAULT。

# 4. 可维可测分析

## 4.1 精度/性能标准

- 精度：FLOAT32 档（rtol = atol = 2⁻¹³，ratio ≥ 0.99，max_abs ≤ 1e-2 或 32·ULP）；
  Inf/NaN 等效规则（同 NaN/同号 Inf/NaN~±Inf 等效，非有限值单独统计）；
  golden = cblas（Netlib 实数 GEMM）按行主序语义生成。
- 性能：msprof op task duration，5 warmup + 10 有效样本均值，逐 case ≤ 1.25×GPU；
  GTest `[PERF] avg_us` 仅作交叉验证。

## 4.2 测试方案

1. **用例**：官方 200 条全量接入（m/n/k 扫描含 4096³ 与非对齐档、transA/B
   全组合、ld 归一（ld==0）与 padding、alpha/beta 特殊值（α=0/β=0/β=1）、
   原地/异地双路径、Inf/NaN、负向用例（nullptr handle/描述符空/alpha、beta 空/
   order 非 ROW/batchCount≠1/布局非法/A、B、D 空/workspace 未对齐/容量不足））；
2. **工程**：`test/blasLtMatmul/arch22/` 注册 arch22 目标（复用通用
   blasLtMatmul_golden/param）；编译入口 `bash build.sh --ops=blaslt_matmul
   --soc=ascend910b3`（A3 对应 --soc）；
3. **精度回归**：200 条全量 VerifyMixed（原地/异地分别统计）；
4. **性能回归**：PERF 用例逐条 msprof op 采集，输出 vs 标杆余量表；
5. **README**：复现步骤（构建、gtest filter、msprof 命令、golden 生成说明）。

## 4.3 兼容性分析

- 声明已存在（blasLt 框架 L909-924）与现网/950PR 共用，禁止私有平行 API；
- arch22 路径在 blasLt 框架内分派（api 层零改动、internal 分派新增 arch22 分支）；
- 与 `blas/gemm/arch22` 底座只读引用（不复制、不改 Sgemm 路径）；
- 不引入仓外依赖（golden Netlib CBLAS 随测试工程提供）。

# 5. 参考链接

1. 任务书：aclblasLtMatmul_A2_task_doc.md（2026-10-28）
2. cuBLAS cublasLtMatmul：https://docs.nvidia.com/cuda/cublas/index.html
3. Netlib sgemm：https://www.netlib.org/blas/sgemm.f
4. 生态算子开源精度标准：https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md
5. ops-blas 仓：https://gitcode.com/cann/ops-blas
