# aclblasGemmGroupedBatchedEx 算子设计文档（Atlas A2/A3，arch22）

> 依据《aclblasGemmGroupedBatchedEx_A2_task_doc.md》（2026-10-28 发布）编写，按官方设计模板组织。
> 交付目标仓：https://gitcode.com/cann/ops-blas （实现 `blas/gemm_grouped_batched_ex/arch22/`，测试 `test/gemm_grouped_batched_ex/`）。

---

# 1. 需求背景（required）

## 1.1 需求来源

CANN 生态 10 月社区任务「aclblasGemmGroupedBatchedEx算子开发（A2/A3）」。在 ops-blas 仓为
Atlas A2/A3（arch22，性能测试设备 Atlas 800T A2 (910B3)）实现单精度实数扩展版分组批量
通用矩阵乘 `aclblasGemmGroupedBatchedEx`（对标 cuBLAS `cublasGemmGroupedBatchedEx`）：

```text
groupCount 个分组，每组 groupSize[g] 个独立矩阵乘：
C_{g,i} = alpha_g · op(A_{g,i}) · op(B_{g,i}) + beta_g · C_{g,i}
各组独立 m_g/n_g/k_g、transa_g/transb_g、lda_g/ldb_g/ldc_g、alpha_g/beta_g（逐组数组）
problemCount = Σ groupSize[i]；实数路径 OP_C ≡ OP_T
```

| 材料 | 用途 |
| --- | --- |
| 任务书 `aclblasGemmGroupedBatchedEx_A2_task_doc.md` | 接口签名（§2.3）、参数/校验语义（§2.4–§2.5）、精度/性能门槛（§3.2–§3.5）、交付件要求（§4–§5） |
| `test_cases/`（gemm_grouped_batched_ex_test.csv 200 条、gpu_baseline.csv、gen_csv.py、verify_*.py、README） | 官方用例、GPU 标杆、msprof op 采样口径 |
| ops-blas 仓 | 工程框架与同族模板 |

## 1.2 背景介绍

### ops-blas 现状分析

| 对象 | 现状 | 对本任务的意义 |
| --- | --- | --- |
| `include/cann_ops_blas.h` | `aclblasGemmGroupedBatchedEx` 声明**已存在**（与现网/950PR 共用，§2.3 原型一致：逐组数组 + dtype/computeType 枚举） | 按既有声明实现 arch22 版本，禁止私有平行接口（任务书 §2.1/§2.3） |
| `blas/gemm_grouped_batched_ex/arch35/` | 950PR 版已有（同族先例：分组调度、packet 组织） | 分组调度与逐组 tiling 的实现参照（不得直接复制 SDK 不兼容代码） |
| `blas/gemm_grouped_batched/arch22/`（本仓开发分支） | 实数分组批量 GEMM 的 arch22 先例（`sgemm_gb_cube_*`：Cube packet 化组织） | 本任务 arch22 实现的直接 fork 底座：分组打包、Cube tile 网格与 packet 队列模式 |
| `blas/gemm/arch22/` | 单矩阵 Sgemm（Matmul API 管线） | 单组大矩阵路径的复用底座 |
| `test/gemm_grouped_batched_ex/` | 目录不存在（需新建并注册构建目标） | 测试工程新建（任务书 §5） |

### 功能缺口与本任务差异点

**arch22 GemmGroupedBatchedEx 缺失**。相对底座（gemm_grouped_batched arch22）的差异
即主要工作量：

1. **逐组异构参数**：m/n/k/trans/ld/alpha/beta 均为逐组数组（非全组共享）——
   tiling 须逐组实例化，调度按「问题级」（problemCount 个独立 GEMM）组织；
2. **Ex 扩展口径**：Atype/Btype/Ctype/computeType 枚举入参与 NOT_SUPPORTED
   拒绝路径（主路径 FLOAT32，扩展 dtype 按 README 宣称范围）；
3. **逐组标量数组**：alphaArray/betaArray（FLOAT32，Host 或 Device 内存）——
   Host 数组直读逐组下发；Device 数组经 kernel 侧装载；
4. **组级 no-op 语义**：`groupCount=0` 直接 SUCCESS（不再校验其余参数）；
   `m_g/n_g/groupSize[g]=0` 为合法 no-op；`k_g=0` 仅 beta 缩放；
   `alpha_g=0` 按 beta 缩放 C（cuBLAS/Netlib quick return 口径）。

# 2. 需求分析（required）

## 2.1 需求描述

在 `blas/gemm_grouped_batched_ex/arch22/` 实现 `aclblasGemmGroupedBatchedEx`：
groupCount × groupSize × m/n/k 扫描（含 4096³ 单问题大档、多分组×组内批数组合）×
transa/transb 全组合（N/T/C）× 逐组 ld（紧凑与 padding）× alpha/beta 特殊值 ×
Inf/NaN 与负向用例（零维、空指针数组、非法维度/前导维/枚举/dtype 组合）。

精度按生态开源精度标准 FLOAT32 档（rtol = atol = 2⁻¹³，matched_ratio ≥ 0.99，
max_abs ≤ 1e-2 或 32·ULP；Inf/NaN 等效规则）；golden 由 cblas（Netlib 实数 GEMM）
逐组生成（全矩阵验证）。性能 msprof op 模式 task duration，5 次 warmup + 10 次
有效采样均值，逐 case ≤ GPU gpu_ms × **1.25**（≥ 0.8× GPU）。

## 2.2 需求拆解

| # | 需求 | 来源 | 设计对应 |
| --- | --- | --- | --- |
| R01 | 逐组独立 GEMM（异构 m/n/k/trans/ld/标量） | §2.1 | 问题级 packet 调度引擎（§3.2.2） |
| R02 | 校验顺序：dtype 组合 → groupCount<0 → groupCount=0 直返 → 各组 host 数组非空与逐组维度/前导维 → problemCount 级指针数组 | §2.5 | Host 校验链（§3.2.1） |
| R03 | no-op：m_g/n_g/groupSize[g]=0；k_g=0 仅 β 缩放；α_g=0 按 β 缩放 | §2.1/§2.5 | Host 快速分支（§3.2.1） |
| R04 | 非法枚举 → `INVALID_ENUM`；不支持 dtype/computeType → `NOT_SUPPORTED` | §2.4 | Host 校验链（§3.2.1） |
| R05 | alphaArray/betaArray Host 或 Device | §2.4 | 标量装载双路径（§3.2.2） |
| R06 | 精度 FLOAT32 档 + Inf/NaN 等效 | §3.2 | 测试工程（§4.2） |
| R07 | 性能逐 case ≤ 1.25×GPU（msprof op） | §3.3 | 性能反算与预算（§3.2.5） |

# 3. 详细设计（required）

## 3.1 算子分析

### 3.1.1 数学公式

```text
对每组 g（0 ≤ g < groupCount）与组内问题 i（0 ≤ i < groupSize[g]）：
C_{g,i} = alpha_g · op(A_{g,i}) · op(B_{g,i}) + beta_g · C_{g,i}
op 按 transaArray[g]/transbArray[g] ∈ {N, T, C}（实数 C≡T）
维度：op(A_{g,i}) m_g×k_g（A 物理 lda_g×k_g（N）或 lda_g×m_g（T/C）），余同单 GEMM
problemCount = Σ groupSize[i]；问题间完全独立（无数据依赖）
```

### 3.1.2 支持数据类型

主路径 Atype/Btype/Ctype = `ACL_FLOAT`，computeType = FLOAT32 计算类型（扩展 dtype
组合按 README 宣称范围，不在支持集返回 `NOT_SUPPORTED`）；alpha/beta 为 FLOAT32
逐组数组（Host 或 Device）。m/n/k/groupCount/groupSize/各数组均为运行时入参。

## 3.2 算子实现

### 3.2.0 文件布局（对齐仓内族组织）

```text
blas/gemm_grouped_batched_ex/arch22/
├── gemm_grouped_batched_ex_host.cpp     # 入口：校验链/标量装载/问题清单构建/调度发射
├── gemm_grouped_batched_ex_kernel.cpp/.h # AIC+AIV kernel（问题级 packet 调度 + Cube 管线）
└── gemm_grouped_batched_ex_tiling_data.h # tiling 结构（逐组 tile 参数 + packet 队列）
test/gemm_grouped_batched_ex/
├── gemm_grouped_batched_ex_test.cpp    # CSV 驱动 GTest（精度 VerifyMixed + 性能 PERF）
├── gemm_grouped_batched_ex_test.csv    # 官方 200 条
├── gpu_baseline.csv                     # 官方 GPU 标杆 200 条
└── README.md                            # 复现步骤
include/cann_ops_blas.h                  # 声明已存在，无需修改
```

### 3.2.1 Host 侧设计

1. **校验链**（严格按任务书 §2.5 顺序）：handle 判空（`HANDLE_IS_NULLPTR`）→
   dtype/computeType 组合校验（不在支持集 → `NOT_SUPPORTED`）→ groupCount<0
   （`INVALID_VALUE`）→ **groupCount=0 → SUCCESS（不再校验其余参数）** →
   transaArray/transbArray/mArray/nArray/kArray/ldaArray/ldbArray/ldcArray/
   groupSize/alphaArray/betaArray 非空（`INVALID_VALUE`）→ 逐组维度（m_g/n_g/k_g
   /groupSize[g] ≥ 0）与 trans 枚举（`INVALID_ENUM`）与前导维约束
   （transa=N：lda_g ≥ max(1,m_g)，否则 ≥ max(1,k_g)；transb 同理；ldc_g ≥
   max(1,m_g)）→ 按 problemCount = Σ groupSize[i] 校验 Aarray/Barray/Carray
   数组本体非空（元素由调用方保证）。
2. **问题清单构建**：Host 侧把 (组, 组内序) 展开为 problemCount 个「问题描述」
   （维度/trans/ld/标量/矩阵地址），按规模归类（大问题/常规/微型）生成调度表；
   标量数组 Host 直读逐问题下发（Device 数组经小拷贝读回或 kernel 侧装载）。
3. **tiling 组装**：逐问题 tile 参数（复用单 GEMM tiling 常量按问题维度实例化）
   + packet 队列（对齐仓内 `sgemm_gb_cube` packet 组织：问题→tile 网格→packet
   序列，按核数均衡装填）；经 kernel 直调发射（handle 绑定 stream）。

### 3.2.2 Kernel 侧设计（问题级 packet 调度，本任务技术主体）

AIC+AIV 协同（fork 仓内 arch22 `sgemm_gb_cube_*` 的 packet 化组织）：

- **packet 队列**：每个「问题 × tile」映射为一个 packet（含问题局部 tiling 常量、
   矩阵基地址、trans 位、标量标志）；队列按核均衡装填（大问题的 tile 网格跨核
   切分、小问题整问题成 packet）——问题级并行度天然充足（problemCount 任意）；
- **单问题 Cube 管线**：packet 内按单 GEMM Matmul 管线执行（A/B tile 装载 →
   Mmad 累加 → epilogue α/β 折叠）；逐问题 tiling 常量从 packet 参数区装载
   （UB/GM 只读，不随问题数增长）；
- **大问题路径**：m/n/k ≥ 512 的问题按 tile 网格跨核切分（与单 GEMM 等价效率）；
   groupCount=1×groupSize=1 时退化为单 GEMM（性能锚点即单 GEMM 基线）；
- **微型问题路径**：m·n·k ≤ 16 的问题（含 m_g/n_g=0 的 no-op 直接跳过）走
   AIV flat/小 kernel（避免 Cube 启动开销）；
- **k_g=0 / α_g=0 短路**：packet 标志位置位，跳过乘积仅 epilogue β 缩放
   （β_g=0 置零、β_g=1 不变、其余逐元素缩放——不引用 A/B）；
- **标量装载**：alpha/beta 逐组数组 Host 直读（随 packet 参数下发）；Device 数组
   由 AIV 辅助 block 预取装载后按 packet 索引引用；
- **零额外 workspace**：packet 队列在 kernel 参数区/GM 常量区（规模 =
   O(problemCount + tile 总数)），随调用一次性下发，无持久缓存。

### 3.2.3 调用与执行流程

```text
aclblasGemmGroupedBatchedEx ─校验链（§2.5 顺序）→ 标量装载 → 问题清单展开
  → packet 队列构建（大/常/微三级）→ kernel<<<grids, stream>>>
       ├─ AIC：packet 消费{单问题 Matmul 管线（跨核 tile 切分）}
       ├─ AIV：微型问题 flat + 标量/描述符预取 + epilogue
       └─ 短路 packet：仅 β 缩放
```

### 3.2.4 关键技术点与风险

| 风险 | 缓解 |
| --- | --- |
| 逐组异构 tiling 常量规模 | packet 参数区只存每问题 tile 常量（非每 tile），队列条目 O(问题+tile) 轻量化 |
| 小问题发射开销占比高（多分组×组内小批） | packet 装填跨问题合并（微型问题 AIV flat 批量化） |
| 大档效率须对齐单 GEMM | 大问题 tile 网格跨核切分（与 Sgemm 同构）+ packet 内双缓冲 |
| groupCount=0 直返与其余校验的顺序 | 校验链单点维护（任务书 §2.5 明确顺序） |

### 3.2.5 性能设计反算（R07）

判据 = GPU gpu_ms × 1.25（msprof op task duration）。官方 gpu_baseline.csv 锚点：

| case | groupCount×groupSize | m×n×k | GPU gpu_ms | 达标线(ms) |
| --- | --- | --- | --- | --- |
| gemm_grouped_batched_ex-base-002 | 1×1 | 4096³ | 7.786 | 9.73 |

单问题大档与单 GEMM 基线等价（GPU 侧同为 7.2~7.8ms 档）：arch22 复用单 GEMM
Matmul 管线（Sgemm 4096³ 既有覆盖）+ packet 化调度开销 ≤ 30us——大档预算对
9.73ms 达标线余量充足；多分组小问题档以 packet 合并装填压固定开销
（≤ 50us 目标）。采集口径：msprof op 自带 5 warmup + 10 采样均值；spike 以
4096³ 单问题 + 16 组×8 批小问题双锚点校准后回填自测报告。

### 3.2.6 内存与 workspace

packet 队列随调用一次性下发（O(问题+tile 数) 字节级）；无与问题规模无关的
持久 Device 缓存；除 Matmul API 内部外无 GM 中转。

## 3.3 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Atlas A2 系列产品（性能测试设备 Atlas 800T A2 (910B3)） | √ |
| Atlas A3 系列产品 | √ |

自验证只需覆盖一种款型（精度建议 910B3 或 A3，性能建议 910B3，任务书 §3.1）。

## 3.4 算子约束限制

m_g/n_g/k_g/groupCount/groupSize[g] ≥ 0（负值 `INVALID_VALUE`）；前导维逐组约束
（§2.4）；A/B/C 列主序、C 原地覆写；不支持超出 ld 语义的非连续访问与广播；
alphaArray/betaArray Host 或 Device；异步执行依赖 handle 绑定 stream；
确定性不要求（任务书 §2.5）。

# 4. 可维可测分析

## 4.1 精度/性能标准

- 精度：FLOAT32 档（rtol = atol = 2⁻¹³，ratio ≥ 0.99，max_abs ≤ 1e-2 或 32·ULP）；
  Inf/NaN 等效规则（同 NaN/同号 Inf/NaN~±Inf 等效，非有限值单独统计）；
  golden = cblas（Netlib 实数 GEMM）逐组生成，输出 C 全矩阵验证。
- 性能：msprof op task duration，5 warmup + 10 有效样本均值，逐 case ≤ 1.25×GPU；
  GTest `[PERF] avg_us` 仅作交叉验证。

## 4.2 测试方案

1. **用例**：官方 200 条全量接入（小 shape 基础、shape 扫描、填充模式、对齐偏移、
   转置组合、多分组×组内批数组合、边界与负向（零维、空指针 Aarray/Barray/Carray、
   非法维度/前导维/枚举/dtype 组合）、Inf/NaN、性能用例）；
2. **工程**：`test/gemm_grouped_batched_ex/` 新建（CSV 驱动 GTest，含 csv 文件，
   任务书 §5）；编译入口 `bash build.sh --ops=gemm_grouped_batched_ex
   --soc=ascend910b3`（A3 对应 --soc）；
3. **精度回归**：200 条全量 VerifyMixed（逐组全矩阵比对）；
4. **性能回归**：PERF 用例逐条 msprof op 采集，输出 vs 标杆余量表；
5. **README**：复现步骤（构建、gtest filter、msprof 命令、golden 生成说明、
   verify_accuracy.py / verify_performance.py 用法）；README 产品支持表标注
   Atlas A2/A3：支持（任务书 §4）。

## 4.3 兼容性分析

- 声明已存在与现网/950PR 共用，禁止私有平行 API；
- arch22 与 arch35 版本并存互不影响；fork 仓内 gemm_grouped_batched arch22
  packet 先例（只读引用，独立目录）；
- 不引入仓外依赖（golden Netlib CBLAS 随测试工程提供）。

# 5. 参考链接

1. 任务书：aclblasGemmGroupedBatchedEx_A2_task_doc.md（2026-10-28）
2. cuBLAS cublasGemmGroupedBatchedEx：https://docs.nvidia.com/cuda/cublas/index.html
3. Netlib sgemm：https://www.netlib.org/blas/sgemm.f
4. 生态算子开源精度标准：https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md
5. ops-blas 仓：https://gitcode.com/cann/ops-blas
