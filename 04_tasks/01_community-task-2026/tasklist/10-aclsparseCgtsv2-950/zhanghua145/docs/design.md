# aclsparseCgtsv2 算子设计文档（Ascend 950，arch35）

> 依据《aclsparseCgtsv2_950_task_doc.md》（2026-10-28 发布）编写，按官方设计模板组织。
> 交付目标仓：https://gitcode.com/cann/ops-sparse （实现 `sparse/cgtsv2/arch35/` Kernel 与 Host 调度；公共 Host 在 `sparse/cgtsv2/` 与 A2/A3 解耦）。

---

# 1. 需求背景（required）

## 1.1 需求来源

CANN 生态 10 月社区任务「aclsparseCgtsv2算子开发（950）」。面向 Ascend 950（DAV_3510，arch35，A5），
在 ops-sparse 仓实现复数三对角线性方程组求解接口 `aclsparseCgtsv2`（对标 cuSPARSE
`cusparseCgtsv2`）：complex64、带部分主元选取、B 原地覆盖、workspace 查询、异步 stream 执行。

```text
A · X = B；A 由 dl/d/du 表示（零基：A_{i,i}=d_i、A_{i,i-1}=dl_i（1≤i<m）、A_{i,i+1}=du_i（0≤i<m-1），
边界 dl_0=du_{m-1}=0）；m 为阶数（m ≥ 3）、n 为 RHS 列数（非 batchCount）；B 为 [ldb, n] 列主序，
结果 X 原地写回 B（m ≤ i < ldb 的 padding 保持不变）；dl/d/du 只读；无独立 X
```

新增公开 `aclsparseComplex_t`（连续 float real/imag，编译期断言 sizeof == 8、alignof == alignof(float)）；
新增独立 `aclsparseCgtsv2*` ABI，不修改既有 `aclsparseSgtsv2(float*)` ABI。

| 材料 | 用途 |
| --- | --- |
| 任务书 `aclsparseCgtsv2_950_task_doc.md` | 接口定义（§2.3）、参数/约束（§2.4）、算法要求（§2.1：主元选取、不允许纯 Thomas）、验收（§3：ATK 口径、203 条每条 ≥ 0.3×） |
| `test_cases/`（ATK YAML/插件、203 条性能清单、200 条精度用例、特殊值/契约用例、性能与内存说明） | 官方 ATK 用例与采集口径 |
| ops-sparse 仓 `sparse/cgtsv2/`（公共 Host/工具与 README） | 三段式 API 工程模式 fork 底座；公共算法与 A2/A3 解耦（任务书 §2.1/§5） |
| cuSPARSE cusparseCgtsv2 | 对标基线与主元选取语义 |

## 1.2 背景介绍

### ops-sparse 现状与缺口

| 对象 | 现状 | 对本任务的意义 |
| --- | --- | --- |
| `include/cann_ops_sparse.h` | `aclsparseComplex_t` 与 `aclsparseCgtsv2*` 声明：A2/A3 任务已合入则复用，否则本任务新增（一次合入，不动 Sgtsv2 声明） | 先后合入时后续 PR 基于已合入版本处理公共 Host 冲突并交叉回归 |
| `sparse/cgtsv2/` | 公共 Host/工具代码（校验、workspace 查询）与 README | 公共层与平台解耦：本任务只补 `arch35/` Kernel 与 Host 调度 |
| `sparse/cgtsv2/arch35/` | 本任务落点（A5 Kernel + Host 调度） | 缺失 → 本任务交付 |
| `test/cgtsv2/arch35/` | 本平台 C++ UT/ST | 缺失 → 本任务交付 |
| `sparse/gtsv2_nopivot/` 等 | 无主元 Thomas 变体（对照） | 任务书明确不能仅实现无主元 Thomas——本设计带部分主元 |

功能缺口：**A5（arch35）带主元复数三对角求解路径缺失**。相对 A2/A3 版本的差异：DAV_3510
的向量/矩阵寄存器组织（RegBase/MicroAPI）、更高并发核数与 UB 规模下的分块参数重标定，
以及性能判据不同（本任务 203 条每条 ≥ 0.3×）。

# 2. 需求分析（required）

## 2.1 接口定义（任务书 §2.3）

```c
typedef struct { float real; float imag; } aclsparseComplex_t;
aclsparseStatus_t aclsparseCgtsv2_bufferSizeExt(
    aclsparseHandle_t handle, int m, int n,
    const aclsparseComplex_t *dl, const aclsparseComplex_t *d,
    const aclsparseComplex_t *du, const aclsparseComplex_t *B,
    int ldb, size_t *pBufferSizeInBytes);
aclsparseStatus_t aclsparseCgtsv2(
    aclsparseHandle_t handle, int m, int n,
    const aclsparseComplex_t *dl, const aclsparseComplex_t *d,
    const aclsparseComplex_t *du, aclsparseComplex_t *B,
    int ldb, void *pBuffer);
```

三段式：`bufferSizeExt → 分配 128 字节对齐 workspace → 执行`；`n=0` 时 bufferSizeExt 返回 0
且执行跳过计算。

## 2.2 需求拆解

| # | 需求 | 来源 | 设计对应 |
| --- | --- | --- | --- |
| R01 | 带部分主元的复数三对角求解（模长比较、行交换、第二上对角填充、回代），非无主元 Thomas | §2.1 | 消去引擎（§3.2.2） |
| R02 | B 原地写回、dl/d/du 只读、padding 不变 | §2.4 | 写回裁剪（§3.2.2） |
| R03 | 三段式与 workspace：闭式大小、128B 对齐校验、n=0 零 workspace | §2.1/§2.4 | Host 设计（§3.2.1） |
| R04 | m ≥ 3、n ≥ 0、ldb ≥ max(1,m)；空指针/未对齐 workspace → 参数错误 | §2.4 | Host 校验链（§3.2.1） |
| R05 | 确定性：恢复原始 B 后复跑输出一致 | §2.1/§3 | 固定分块与递推顺序（§3.2.3） |
| R06 | 奇异系统不崩溃不越界，返回码/输出如实记录 | §2.1 | 零主元守卫（§3.2.2） |
| R07 | 精度：有限分量逐点 2⁻¹³ 容差；特殊值 NaN/Inf 分类 mask 与 Inf 符号一致；200 + 800 条均过 | §3.2 | 测试工程（§4.2） |
| R08 | 性能：203 条每条倍率 ≥ 0.3（cuSPARSE Kernel 总耗时中位数 / NPU Kernel 总耗时中位数） | §3.3 | 分块并行反算（§3.2.5） |
| R09 | 公共算法与 A2/A3 解耦；A5 Kernel 在 `sparse/cgtsv2/arch35/` | §2.1/§5 | 文件布局（§3.2.0） |

# 3. 详细设计（required）

## 3.1 算子分析

### 3.1.1 数学模型（带部分主元的消去）

消去第 i 步（对每个 RHS 列 j 同步进行，n 列构成向量并行维）：

```text
主元比较：|dl_{i+1}| vs |d_i|（复数模长，模平方比较保序免开方）——相邻行候选
  若 |dl_{i+1}| > |d_i|：交换行 i 与 i+1（系数与 B 两行同步交换，产生第二上对角 fill u2）
消去：mult = dl_{i+1}/d_i；d'_{i+1} = d_{i+1} − mult·du_i；u2'_{i+1} = −mult·u2_i
      B 行同步更新（全部 n 列）
回代：X_{m-1} → X_{m-2}（含 u2 项）→ … → X_0
零主元守卫：d_i == 0（或非有限）→ 置奇异标志、跳过除法、安全递推
```

行间沿 i 递推（串行链），RHS 列间完全独立——并行度 = n（列宽向量化）+ 分块块间并行。

### 3.1.2 支持数据类型

`aclsparseComplex_t`（8B）；dl/d/du/B 全 complex64；B 为 [ldb, n] 列主序；pBuffer 为
128B 对齐字节地址。m/n/ldb 为运行时 int32。

## 3.2 算子实现

### 3.2.0 文件布局（任务书 §5）

```text
include/cann_ops_sparse.h            # 复数类型与接口声明（已合入则复用；不改 Sgtsv2 声明）
sparse/cgtsv2/                       # 公共 Host/工具代码及 README（与 A2/A3 共用、解耦）
sparse/cgtsv2/arch35/
├── cgtsv2_arch35_host.cpp           # A5 Host 调度：校验/workspace 查询/分块参数/发射
├── cgtsv2_arch35_kernel.cpp/.h      # Ascend C arch35 Kernel（RegBase/MicroAPI 分块消去引擎）
└── cgtsv2_arch35_tiling_data.h      # 分块参数 + 奇异标志布局
test/cgtsv2/arch35/                  # A5 C++ UT/ST（接口/Host/Kernel/复数布局/端到端）
根目录及相关 CMakeLists.txt           # 按既有构建模式接入（不新增重复 build 目录）
```

### 3.2.1 Host 侧设计（三段式，公共层解耦）

1. **bufferSizeExt**：校验 handle/m ≥ 3/n ≥ 0/ldb ≥ max(1,m)/指针非空（n>0）/
   pBufferSizeInBytes 非空 → 按 §3.2.6 布局闭式计算（128B 向上对齐；n=0 → 0）；
2. **执行**：同上校验 + pBuffer 非空且 128B 对齐（需非零 workspace 时）→ 分块参数
   （A5 核数与 UB 规模下重标定：P ≤ 64）→ kernel 直调（handle 绑定 stream）；
3. **公共层解耦**：校验与 workspace 闭式放在 `sparse/cgtsv2/`（平台无关），arch35 仅
   实现调度与 Kernel——A2/A3 与 A5 先后合入时后续 PR 处理公共 Host 冲突并交叉回归；
4. **乘法溢出守卫**：ldb×n、m×带宽乘法在 int64 域校验。

### 3.2.2 Kernel 侧设计（arch35 分块消去引擎，本任务技术主体）

DAV_3510（RegBase/MicroAPI）向量路径：

- **双路径分派**（Host 按 m 定阈值，固定规则保确定性）：
  - **小 m（阈值按 A5 核数标定）单核扫描**：消去/回代沿 i 递推，每步主元比较（标量）→
    条件行交换 → 消去 → B 两行 × n 列同步更新（MicroAPI 向量寄存器按 n 分段 pass）；
  - **大 m 分块并行（SPIKE 型）**：m 划分为 P 块——Phase 1 各块并行局部消去（块内完整
    部分主元链：模长比较 + 行交换 + fill 维护）；Phase 2 接口方程（块边界 P−1 个小系统，
    单核轻量）；Phase 3 各块并行回代（含 u2，接口解注入）——保留主元能力，**非无主元 Thomas**；
- **确定性**：P 与块长由 m 的固定规则决定；递推与接口归约顺序固定 → 复跑逐位一致；
- **奇异守卫**：d_i == 0 或非有限 → 奇异标志（workspace 内），跳过除法，继续安全递推；
- **写回裁剪**：X 写回仅 [0,m)×[0,n)，m ≤ i < ldb 的 padding 行零写；
- **复数算术**：实/虚分组展开；模长比较用模平方（`re²+im²`）保序；
- **UB/寄存器**：每块 B 行段平面化驻留（n 宽）；系数递推在向量寄存器/UB 槽。

### 3.2.3 调用与执行流程

```text
bufferSizeExt ─校验→ workspace 闭式（128B 对齐）→ 返回字节数
aclsparseCgtsv2 ─校验（含对齐）→ 分派{小 m 单核 / 大 m 分块}
  → kernel<<<grids, stream>>>（异步）
       ├─ P1 各块并行局部消去（主元/交换/fill/n 宽 B 更新）
       ├─ P2 接口方程（块边界修正，单核）
       └─ P3 各块并行回代（含 u2）→ X 原地写回 B（padding 零写）
```

### 3.2.4 关键技术点与风险

| 风险 | 缓解 |
| --- | --- |
| 递推链串行瓶颈（大 m） | 分块 SPIKE 型并行 + n 宽向量化；0.3× 门槛核算（§3.2.5） |
| 分块接口等价性与主元能力 | 块内完整部分主元；接口方程精确修正；对角占优/需 pivot/零主对角专项对拍 |
| 奇异系统崩溃/越界 | 零主元守卫 + 奇异专项用例（返回码如实记录） |
| 与 A2/A3 公共 Host 合入冲突 | 公共层解耦（平台无关校验/闭式在 `sparse/cgtsv2/`），交叉回归 |
| padding 行被写 | 写回裁剪 + padding 哨兵用例 |

### 3.2.5 性能设计反算（R08）

判据：203 条每条 `cuSPARSE Kernel 总耗时中位数 / NPU Kernel 总耗时中位数 ≥ 0.3`
（NPU 取求解范围内全部 Kernel 耗时求和；Event 耗时单列不用于倍率）。主场景标杆：

| 编号 | 场景 | m×n（ldb） | 标杆 Kernel 中位数(us) | 达标上限(us) |
| --- | --- | --- | --- | --- |
| P-01 | Llama 3.1 70B | 8192×64（8192） | 640.9 | 2136 |
| P-02 | Qwen3-235B-A22B | 4096×64（4096） | 628.9 | 2096 |
| P-03 | DeepSeek-V3 | 7168×128（7168） | 1220.0 | 4067 |

P-01（m=8192, n=64，P=64 块长 128）：Phase 1 每核 ~128 递推步 × 每步 ~10 次复数运算 +
n=64 宽向量更新；Phase 2/3 轻量——A5 向量吞吐下 kernel 估算 ~0.5~1.5ms，对 2136us 上限
留有余量；小 m 单核档按同档 GPU 基线逐条核算。采集口径：Profiler（NPU 全 Kernel 求和）
与 NCU（GPU）；spike 以 P-01~P-03 + 小 m 扩展锚点校准后回填自测报告。

### 3.2.6 workspace 布局（128B 对齐）

```text
[系数工作副本：dl/d/du/u2 × m 复数（消去破坏性更新；原 dl/d/du 只读）]
[分块接口表：P × (边界系数 + 修正项)]
[奇异/非有限标志 64B]
总量 O((4m + 6P) × 8B)，随 bufferSizeExt 闭式返回；n=0 → 0
```

## 3.3 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Ascend 950（A5，DAV_3510，arch35） | √ |

## 3.4 算子约束限制

m ≥ 3；n ≥ 0（n=0 跳过、零 workspace）；ldb ≥ max(1,m)（padding 零写）；dl[0]=du[m−1]=0
约定；dl/d/du 只读、B 原地；dtype 统一 complex64（raw C ABI 不推断元数据，调用方保证）；
workspace 128B 对齐、按查询值足量分配；异步 stream；与 A2/A3 公共 Host 解耦。

# 4. 可维可测分析

## 4.1 精度/性能标准

- 精度：有限分量逐点 `|actual − golden| ≤ 2⁻¹³ + 2⁻¹³×|golden|`（不适用 0.99 匹配率与
  ULP 放宽）；特殊值套件：NaN/Inf 分类 mask 一致、Inf 符号一致（不比 NaN payload）；
  golden = 同一 complex64 输入升 complex128 的带主元带状 CPU 求解；随包 200 条 +
  官方 ATK 另生成 800 条独立运行均须通过；
- 性能：203 条（3 主场景 + 200 扩展）每条倍率 ≥ 0.3；ATK 原生命令采集
  （GPU NCU / NPU Profiler，预热 ≥10 次）；
- 确定性：恢复原始 B 后复跑输出一致；内存：全部性能用例内存统计随自测报告。

## 4.2 测试方案

1. **ATK 精度/性能**：随包 accuracy/perf YAML 与 atk_plugins.py 原生接入；Tensor 分布按
   标准 §1.2（四输入各 50% 均匀 [-5,5] / 50% 正态，正交遍历；仅 dl[0]/du[m−1] 置零）；
   特殊值/契约用例独立运行；
2. **C++ UT/ST（`test/cgtsv2/arch35/`）**：复数类型布局断言、bufferSizeExt→执行→释放
   全流程、错误码、NPU Dispatch 证据、系数只读/B 原地/padding 不变、确定性复跑、奇异安全；
3. **交叉回归**：与 A2/A3 版本公共 Host 合入时的冲突处理与回归记录；
4. **README**：环境、编译、ATK 生成与运行、GPU/NPU 同口径采集、内存统计步骤。

## 4.3 兼容性分析

- 不修改 `aclsparseSgtsv2` float ABI；Cgtsv2 ABI 与复数类型一次声明合入（若 A2/A3 任务
  已合入则复用）；A2/A3 与 A5 PR 先后合入按已合入版本处理公共 Host 冲突；
- 仓内构建模式接入（不新增重复 build 目录）；不引入仓外依赖（golden 与 ATK 随任务包）。

# 5. 参考链接

1. 任务书：aclsparseCgtsv2_950_task_doc.md（2026-10-28）
2. cuSPARSE cusparseCgtsv2：https://docs.nvidia.com/cuda/cusparse/index.html
3. ops-sparse 仓：https://gitcode.com/cann/ops-sparse
4. ATK（官方测试框架，随任务包 test_cases/）
