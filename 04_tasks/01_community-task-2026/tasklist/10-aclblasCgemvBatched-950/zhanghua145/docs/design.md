# aclblasCgemvBatched 算子设计文档（昇腾 950PR，arch35）

> 依据《aclblasCgemvBatched_Atlas950PR_task_doc.md》（2026-10-28 发布）编写，按官方设计模板组织。
> 交付目标仓：https://gitcode.com/cann/ops-blas （实现 `blas/gemv_batched/arch35/`；同步修正 `include/cann_ops_blas.h:234-237` 声明与 `blas/gemv_batched/arch22/cgemv_batched_host.cpp` 的单指针形态）。

---

# 1. 需求背景（required）

## 1.1 需求来源

CANN 生态 10 月社区任务「aclblasCgemvBatched算子开发（950）」。在昇腾 950PR（arch35）
上实现单精度复数批量矩阵-向量乘 `aclblasCgemvBatched`（对标 cuBLAS legacy
`cublasCgemvBatched`）：

```text
y_i = alpha · op(A_i) · x_i + beta · y_i，i = 0..batchCount-1
A_i 为 m×n 列主序（lda ≥ max(1,m)，与 trans 无关）；op ∈ {N, T, C}（复数 C 为
共轭转置，≠ T）；Aarray/xarray/yarray 为指针数组（与 cuBLAS 一致）
alpha/beta 为复数标量（Host 内存，与 cuBLAS 默认 pointer mode = HOST 一致）
```

| 材料 | 用途 |
| --- | --- |
| 任务书 `aclblasCgemvBatched_Atlas950PR_task_doc.md` | 接口签名与**头文件修正要求**（§2.3）、参数/校验语义（§2.4–§2.5）、精度/性能门槛（§3.2–§3.3）、交付件（§4–§5） |
| `test_cases/`（cgemvBatched_test.csv 200 条、gpu_baseline.csv、gen_csv.py、verify_*.py、README） | 官方用例、GPU 标杆（NVIDIA 驱动 550.54 / CUDA 12.4）、msprof op 采集口径 |
| ops-blas 仓 | 工程框架与同族模板 |

## 1.2 背景介绍

### ops-blas 现状分析

| 对象 | 现状 | 对本任务的意义 |
| --- | --- | --- |
| `include/cann_ops_blas.h:234-237` | **现存单指针声明**（`const aclblasComplex* A/x/y`）——与同族 `aclblasSgemvBatched`（L243-246，指针数组）及 cuBLAS 均不一致，属**接口缺陷** | 本任务须按 §2.3 修正为指针数组形态（同步 arch22 host），禁止保留单指针重载、禁止私有平行接口 |
| `blas/gemv_batched/arch22/` | 复数 `cgemv_batched_*`（复指针单矩阵形态的实现所在） | 头文件修正后同步其入参与批量循环（任务书 §2.3 明确） |
| `blas/gemv_batched/arch35/` | 950 版实数 5 变体（S/HSH/HSS/TST/TSS）已有 | arch35 落点与同族工程模式（batch 调度、变体分派、tiling 组织参照） |
| `test/gemv_batched/` | arch35 通用测试 + cgemv_batched 组织 | 测试工程扩展复数变体（CSV 驱动 GTest） |

### 功能缺口与本任务差异点

**arch35 CgemvBatched 缺失 + 既有声明形态缺陷**。主要工作量：

1. **头文件声明修正**：`aclblasCgemvBatched` 由单指针改为指针数组形态
   （`const aclblasComplex* const Aarray[]` 等，参数序列与 cuBLAS 逐位一致），
   并同步 `blas/gemv_batched/arch22/cgemv_batched_host.cpp` 入参与批量循环——
   声明修正属于本任务交付件（任务书 §4 交付件 4 明确要求）；
2. **复数批量语义**：op=C 共轭转置（≠ T）；alpha/beta 复数标量；
   **指针数组逐元素空指针校验**（调用前逐元素校验，不得解引用空元素）——
   数组为 Device 内存，校验经 device 侧预检 kernel 完成（§3.2.1）；
3. **零维非 no-op**：`m ≤ 0`、`n ≤ 0`、`batchCount ≤ 0` 返回
   `ACLBLAS_STATUS_INVALID_VALUE`（本仓 arch35 同族口径，区别于 arch22 的
   no-op 语义——任务书 §2.4 明确）；
4. **确定性要求**：算子需支持确定性计算——相同输入多次执行结果一致
   （固定分派与归约顺序，任务书 §2.1/§2.5）。

# 2. 需求分析（required）

## 2.1 需求描述

在 `blas/gemv_batched/arch35/` 实现 `aclblasCgemvBatched`：trans ∈ {N, T, C} ×
m/n 扫描（含 4096² 大档与非对齐档）× batchCount 覆盖（含 4/8 档）×
lda（紧凑与 padding）× incx/incy（±1 与大步长抽样；0/INT_MIN 负向）×
alpha/beta 复数特殊值 × Inf/NaN 与负向用例（零维按 `INVALID_VALUE` 断言、
指针数组本体与逐元素空指针、非法枚举/前导维）。

精度按生态开源精度标准 FLOAT32 分量档（COMPLEX64 实/虚分别判定：rtol = atol
= 2⁻¹³，matched_ratio ≥ 0.99，max_abs ≤ 1e-2 或 32·ULP；Inf/NaN 等效规则）；
golden 由 cblas（Netlib 复数实现）逐 batch 生成。性能 msprof op 模式
task duration，5 次 warmup + 10 次有效采样均值，逐 case ≤ GPU gpu_ms × **2.5**
（≥ 0.4× GPU，950 口径）。

## 2.2 需求拆解

| # | 需求 | 来源 | 设计对应 |
| --- | --- | --- | --- |
| R01 | 逐 batch 复数 GEMV（指针数组寻址、N/T/C 三路径） | §2.1 | batch 维调度 + 复数双路径（§3.2.2） |
| R02 | 头文件声明修正为指针数组 + arch22 host 同步（禁单指针重载） | §2.3/§4 | 声明与同步改动（§3.2.0） |
| R03 | m/n/batchCount ≤ 0 → `INVALID_VALUE`（零维非 no-op） | §2.4 | Host 校验链（§3.2.1） |
| R04 | 指针数组本体与**逐元素**空指针校验（不得解引用空元素） | §2.4 | device 侧预检 kernel（§3.2.1） |
| R05 | incx/incy = 0 或 INT_MIN → `INVALID_VALUE`；负步长反向 | §2.4 | Host 守卫 + X/YPhysPos（§3.2.2） |
| R06 | 确定性：相同输入多次执行一致 | §2.1/§2.5 | 固定分派/归约顺序（§3.2.3） |
| R07 | 精度 FLOAT32 分量档 + Inf/NaN 等效 | §3.2 | 测试工程（§4.2） |
| R08 | 性能逐 case ≥ 0.4×GPU（msprof op，950PR） | §3.3 | 性能反算与预算（§3.2.5） |

# 3. 详细设计（required）

## 3.1 算子分析

### 3.1.1 数学公式

```text
对每个 batch i（0 ≤ i < batchCount）：
N：y_i(r) = α·Σ_j A_i(r,j)·x_i(j) + β·y_i(r)        r ∈ [0,m)，j ∈ [0,n)
T：y_i(c) = α·Σ_r A_i(r,c)·x_i(r) + β·y_i(c)        c ∈ [0,n)
C：y_i(c) = α·Σ_r conj(A_i(r,c))·x_i(r) + β·y_i(c)  （共轭转置，≠ T）
A_i 恒为 m×n 列主序（lda ≥ max(1,m)，与 trans 无关）
复数乘加：(a+bi)(c+di) 实/虚分组；α/β 复数交叉缩放 epilogue
```

### 3.1.2 支持数据类型

A_i/x_i/y_i/alpha/beta = COMPLEX64（`aclblasComplex`，interleaved float32）；
Aarray/xarray/yarray 为 Device 侧指针数组（长度 batchCount）；alpha/beta 为
Host 内存标量。m/n/lda/incx/incy/batchCount 为运行时入参。

## 3.2 算子实现

### 3.2.0 文件布局与声明修正

```text
include/cann_ops_blas.h        # 修正 L234-237：单指针 → 指针数组形态（任务书 §2.3 签名）
blas/gemv_batched/arch22/cgemv_batched_host.cpp   # 同步入参与批量循环（单指针 → 数组遍历）
blas/gemv_batched/arch35/
├── cgemv_batched_host.cpp     # 950 入口：校验链（含逐元素预检）/tiling/发射
├── cgemv_batched_kernel.cpp/.h  # AIV kernel（batch 维调度 + N/T/C 复数双路径）
└── cgemv_batched_tiling_data.h  # tiling 结构（batch slab + 组批参数）
test/gemv_batched/cgemv_batched/arch35/  # CSV 驱动 GTest（复数变体）
```

### 3.2.1 Host 侧设计

1. **校验链**：handle 判空（`HANDLE_IS_NULLPTR`）→ trans 非法（`INVALID_ENUM`）→
   **m ≤ 0 / n ≤ 0 / batchCount ≤ 0 → `INVALID_VALUE`（零维非 no-op，不启动
   kernel）** → lda < max(1,m)（`INVALID_VALUE`）→ incx/incy = 0 或 INT_MIN
   （`INVALID_VALUE`）→ alpha/beta 指针判空（`INVALID_VALUE`）→
   Aarray/xarray/yarray 本体判空（`INVALID_VALUE`）→ **逐元素空指针预检**
   （数组为 Device 内存：发射轻量预检 kernel 扫描三数组各 batchCount 个元素，
   任一为空即置错误标志；Host 同步读回标志后返回 `INVALID_VALUE`——不得解引用
   空元素，任务书 §2.4）；
2. **标量读取**：alpha/beta 为 Host 内存 complex64，直读实/虚部（含 α=0/β=0/β=1
   快速标志——alpha=(0,0) 只做 y=βy、β=(0,0) 不读 y 旧值）；
3. **tiling 组装**：trans 路径（N/T/C 三态）× batch slab 均衡（K ≤ AIV 核数，
   每核认领整数个 batch）× 组批参数（多矩阵驻留 UB 摊薄发射开销，复数密度
   8B/元素）；经 kernel 直调发射（handle 绑定 stream）。

### 3.2.2 Kernel 侧设计（batch 维调度 + 复数双路径，技术主体）

AIV 向量引擎（BLAS-2 批量访存受限，无 Cube 收益；fork arch35 实数 5 变体的
batch 调度骨架 + arch22 cgemv 的复数平面组织）：

- **batch 维调度**：每核认领 batch slab（round-robin），核内组批块推进——
  每块从本核数组段按元素寻址 `A_i/x_i/y_i`（指针数组 kernel 侧装载，段表
  UB 驻留），块内多矩阵驻留 UB（复数 8B/元素，CalMaxMatNum 思路自适应）；
- **N 路径（行 dot）**：x_i 全量驻留 UB（平面 re/im 拆分后各 ≤ 16KB）；
  A_i 按行段块流读（列主序行段跨列按 lda 步进）→ deinterleave re/im 平面 →
  复数乘加（4 Mul + 2 Add/Sub per 元素对）→ 行段树归约 → α 复数交叉缩放
  epilogue（β 项读 y 旧值或跳过）→ interleave 按步长 scatter 写回；
- **T/C 路径（列 dot）**：A_i 按列块流读（列主序天然连续 burst）→ x_i 广播
  驻留 → 逐列复数点积（T：直接乘加；C：**A 列元素取共轭**（re 平面不变、
  im 平面取负——装载阶段符号翻转，与 T 共享归约结构））→ 树归约 → epilogue；
- **负步长**：X/YPhysPos 反向映射（物理 span 尾端起算）；
- **α=0 短路 kernel**：只执行 y_i=βy_i 重写（不装载 A/x）；
- **确定性**：batch slab/组批/归约顺序均为 m/n/batchCount 的固定规则（不随
  数据或运行变化）→ 相同输入多次执行逐位一致（任务书确定性要求）；
- **管线纪律**（950PR 事件口径）：MTE2→V ping-pong 双缓冲、Set/Wait 相邻配对。

### 3.2.3 调用与执行流程

```text
aclblasCgemvBatched ─校验链（零维非 no-op）→ 标量直读 → 逐元素预检 kernel（同步读回）
  → batch slab tiling → cgemv_batched_kernel<<<grids, stream>>>
       └─ AIV: 每核 batch slab{指针段装载 → 组批块循环{
            N 行 dot / T、C 列 dot（deinterleave + 复数乘加 + 树归约）
            → α/β 复数 epilogue → interleave 按步长写回}}
```

### 3.2.4 关键技术点与风险

| 风险 | 缓解 |
| --- | --- |
| 头文件声明修正牵动 arch22 既有实现 | 单点修正 + arch22 host 同步批量循环（声明与实现同 PR 交付，任务书 §4 要求） |
| 逐元素空指针校验（Device 数组） | 轻量预检 kernel + 同步标志读回（不得解引用空元素）；预检开销 O(batchCount) 可忽略 |
| 零维非 no-op 口径（与 arch22 族差异） | 校验链单点维护（m/n/batchCount ≤ 0 → INVALID_VALUE） |
| C ≠ T 的共轭装载 | im 平面装载阶段符号翻转单点维护 + 非对称复数矩阵专项对拍 |
| 确定性（多次执行一致） | 固定分派/归约规则 + 复跑用例验证 |

### 3.2.5 性能设计反算（R08）

判据 = GPU gpu_ms × 2.5（msprof op task duration，0.4× 门槛）。官方 gpu_baseline.csv
锚点（NVIDIA 驱动 550.54 / CUDA 12.4）：

| case | trans | m×n | batch | GPU gpu_ms | 达标线(ms) |
| --- | --- | --- | --- | --- | --- |
| cgemvBatched-base-002 | T | 4096² | 1 | 1.352 | 3.381 |

大档：A_i 67MB（复数 8B）@950PR HBM → 流读底线 ~50~60us 量级 + 复数乘加
（4× 实数 FLOP）与组批开销——预算相对 3.38ms 达标线余量充足（0.4× 门槛为
950 保守口径）；多 batch 小矩阵档以组批驻留压固定开销。采集口径：msprof op
自带 5 warmup + 10 采样均值；spike 以 4096² T 单 batch + 多 batch 小矩阵双锚点
校准后回填自测报告。

### 3.2.6 UB 与调度预算

K ≤ AIV 核数；每核 UB：指针段表（≤ 4KB）+ x_i 平面驻留（re/im 各 ≤ 16KB）+
组批矩阵块（自适应，ping-pong ≤ UB 上限）；无 GM 中转 workspace。

## 3.3 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| 昇腾 950PR（arch35） | √ |

CANN 9.1.0；性能标杆环境 NVIDIA 驱动 550.54 / CUDA 12.4（任务书 §3.3）。

## 3.4 算子约束限制

m/n/batchCount ≥ 1（≤ 0 → `INVALID_VALUE`，零维非 no-op）；lda ≥ max(1,m)
（与 trans 无关）；incx/incy ≠ 0 且非 INT_MIN；指针数组本体与逐元素非空
（预检校验）；alpha/beta Host 内存；A_i 列主序带填充访问（不支持任意非连续
布局）；y_i 原地覆写；异步执行依赖 handle 绑定 stream；确定性计算要求
（相同输入多次执行一致）。

# 4. 可维可测分析

## 4.1 精度/性能标准

- 精度：FLOAT32 分量档（COMPLEX64 实/虚分别判定：rtol = atol = 2⁻¹³，
  ratio ≥ 0.99，max_abs ≤ 1e-2 或 32·ULP）；Inf/NaN 等效规则（同 NaN/同号
  Inf/NaN~±Inf 等效，非有限值单独统计）；golden = cblas（Netlib 复数实现）
  逐 batch 生成。
- 性能：msprof op task duration，5 warmup + 10 有效样本均值，逐 case ≤
  2.5×GPU（≥ 0.4×）；GTest `[PERF] avg_us` 仅作交叉验证。
- 确定性：相同输入多次执行结果一致（复跑用例验证并记录）。

## 4.2 测试方案

1. **用例**：官方 200 条全量接入（小尺寸基础、尺寸扫描（含 4096² 大档）、
   标量特殊值（复数 α/β 含 (0,0)/(1,0)/(0,1)）、前导维 padding、步长组合
   （含负步长）、边界/负向（m/n/batchCount 非正按 INVALID_VALUE 断言——
   **零维不是 no-op**、空指针（本体与逐元素）、非法枚举、非法前导维、零步长
   与 INT_MIN）、Inf/NaN（§3.2 第 4 条等效规则）、性能用例）；
2. **工程**：`test/gemv_batched/cgemv_batched/arch35/` CSV 驱动 GTest
   （复用同族通用测试框架）；编译入口 `bash build.sh --ops=cgemv_batched
   --soc=ascend950`；
3. **精度回归**：200 条全量（实/虚部分别统计）+ 确定性复跑比对；
4. **性能回归**：PERF 用例逐条 msprof op 采集，输出 vs 标杆余量表；
5. **交付件**：PR 须包含 `include/cann_ops_blas.h` 声明修正（单指针 →
   指针数组）与 `blas/gemv_batched/arch22/cgemv_batched_host.cpp` 同步改动
   （任务书 §4 交付件 4 明确）；
6. **README**：复现步骤（构建、gtest filter、msprof 命令、golden 构建说明）。

## 4.3 兼容性分析

- 头文件修正与同族 `aclblasSgemvBatched`（指针数组形态）对齐——**修正既有
  接口缺陷**（单指针声明无既有调用方依赖时安全；随 PR 附 arch22 同步改动，
  禁止单指针重载并存）；
- arch35 与实数 5 变体同目录共存互不影响；arch22 复数实现同步后与 arch35
  版本共享声明；
- 不引入仓外依赖（golden Netlib CBLAS 随测试工程提供）。

# 5. 参考链接

1. 任务书：aclblasCgemvBatched_Atlas950PR_task_doc.md（2026-10-28）
2. cuBLAS cublasCgemvBatched（legacy）：https://docs.nvidia.com/cuda/cublas/index.html
3. Netlib cgemv：https://www.netlib.org/blas/cgemv.f
4. 生态算子开源精度标准：https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md
5. ops-blas 仓：https://gitcode.com/cann/ops-blas
