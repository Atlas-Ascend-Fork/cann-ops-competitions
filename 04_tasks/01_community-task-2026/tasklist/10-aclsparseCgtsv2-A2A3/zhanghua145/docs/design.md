# aclsparseCgtsv2 算子设计文档（Atlas A2/A3，arch22）

> 依据《aclsparseCgtsv2_A2A3_task_doc.md》（2026-10-28 发布）编写，按官方设计模板组织。
> 交付目标仓：https://gitcode.com/cann/ops-sparse （实现 `sparse/cgtsv2/`（arch22 Kernel）+ `include/cann_ops_sparse.h` 新增复数类型与接口声明）。

---

# 1. 需求背景（required）

## 1.1 需求来源

CANN 生态 10 月社区任务「aclsparseCgtsv2算子开发（A2/A3）」。在 ops-sparse 仓为
Atlas A2/A3（DAV_2201，arch22）实现复数三对角线性方程组求解接口 `aclsparseCgtsv2`
（对标 cuSPARSE `cusparseCgtsv2`）：

```text
A · X = B（带部分主元选取的复数三对角求解）
A 由 dl/d/du 表示（零基：A_{i,i}=d_i、A_{i,i-1}=dl_i（1≤i<m）、A_{i,i+1}=du_i（0≤i<m-1），
边界 dl_0=du_{m-1}=0）；m 为阶数（m ≥ 3）、n 为 RHS 列数（n ≥ 0，非 batchCount）
B 为 [ldb, n] 列主序，结果 X 原地写回 B（m≤i<ldb 的 padding 保持不变）
支持 bufferSizeExt → 分配 128 字节对齐 workspace → 执行 三段式调用；
dl/d/du 只读；无独立 X；异步 stream 执行
```

新增公开 `aclsparseComplex_t`（连续 `float real/imag`，编译期断言
`sizeof == 8`、`alignof == alignof(float)`）；新增独立 `aclsparseCgtsv2*` ABI，
不修改既有 `aclsparseSgtsv2(float*)` ABI。

| 材料 | 用途 |
| --- | --- |
| 任务书 `aclsparseCgtsv2_A2A3_task_doc.md` | 接口定义（§2.3）、参数/约束（§2.4）、算法要求（§2.1：主元选取、不允许纯 Thomas）、验收标准（§3：ATK 口径、0.25×/0.35× 性能倍率） |
| `test_cases/atk/`（accuracy/perf YAML 与插件、203 条性能清单、200 条精度用例、特殊值/契约用例） | 官方 ATK 用例与采集口径 |
| ops-sparse 仓 `sparse/cgtsv2/`（同族 Sgtsv2 float 实现所在） | 同族三段式 API 工程模式与 Host/workspace 组织的 fork 底座 |
| cuSPARSE cusparseCgtsv2 / Netlib 参考语义 | 对标基线与主元选取语义 |

## 1.2 背景介绍

### ops-sparse 现状分析

| 对象 | 现状 | 对本任务的意义 |
| --- | --- | --- |
| `include/cann_ops_sparse.h` | 既有 `aclsparseSgtsv2*`（float ABI）与三段式（bufferSizeExt → 执行）模式 | 新增 `aclsparseComplex_t` 与 `aclsparseCgtsv2*` 声明（一次合入），不动 Sgtsv2 声明（任务书 §2.3/§5） |
| `sparse/cgtsv2/` | 同族 float 版实现（Host 校验、workspace 查询、NPU 调度组织） | 本任务落点（arch22 Kernel + Host）；三段式生命周期与错误码口径沿用 |
| `sparse/gtsv2_nopivot/` 等 | 无主元 Thomas 变体（对照） | 任务书明确**不能仅实现无主元 Thomas**——本设计带部分主元，与该目录语义区分 |
| ATK 测试框架 | 官方 ATK（YAML + atk case 命令 + 插件） | 自验统一走 ATK 原生入口（任务书 §3.3，不用独立生成脚本替代） |

### 功能缺口与本任务差异点

**复数 Cgtsv2（带主元）缺失**。相对 float 版 Sgtsv2 的差异即主要工作量：

1. **复数算术与主元比较**：消去/回代全程 complex64（乘除/加减按实虚分组展开）；
   主元比较按**复数模长**（当前主元 vs 相邻候选）——标量比较链逐步执行；
2. **主元交换与第二上对角填充**：行交换同步更新全部 n 列 RHS；交换/消去产生的
   第二上对角（fill）项须维护（非 Thomas 的三带宽不变结构）；
3. **确定性要求**：相同设备/版本/输入/配置下复跑（恢复原始 B 后重复执行）输出
   一致——分块划分与归约顺序固定；
4. **奇异系统安全**：真正奇异系统保证不崩溃、不越界，返回码与输出如实记录
   （不以非有限输出作为精度通过依据）；
5. **A5 解耦与交叉回归**：公共算法与 A5（950）解耦，先后合入时后续 PR 基于已
   合入版本处理公共 Host 冲突（任务书 §2.1/§5）。

# 2. 需求分析（required）

## 2.1 需求描述

在 `sparse/cgtsv2/` 实现 `aclsparseCgtsv2_bufferSizeExt` 与 `aclsparseCgtsv2`：
m ≥ 3 × n ∈ {0, 1, 单列, 多列（≤ 64+）} × ldb（紧凑与 padding）× 对角占优 /
需要 pivot / 零主对角但非奇异 / 病态与奇异系统 / 边界与特殊值（Inf/NaN 分类语义）
输入；`n=0` 跳过求解（bufferSizeExt 返回 0，不要求工作区）。

精度：有限分量逐点 `|actual − golden| ≤ 2⁻¹³ + 2⁻¹³×|golden|`（无 0.99 匹配率
或 ULP 上限放宽——本任务特殊语义）；golden 由同一已量化 complex64 输入升
complex128 的带主元带状求解生成（CPU 参考随 ATK 提供）；特殊值套件要求
NaN/Inf 分类 mask 一致、Inf 符号一致（NaN/NaN 仅表示该位置特殊语义通过）；
随包 200 条精度 + 官方验收另生成 800 条独立运行，两组均须通过。
性能（仅 910B3 验收）：203 条性能用例（3 主场景 + 200 扩展）**每条倍率 ≥ 0.25**、
**全部算术平均 ≥ 0.35**（GPU 基线 kernel_mean_us，ATK Event/Profiler 采集）。

## 2.2 需求拆解

| # | 需求 | 来源 | 设计对应 |
| --- | --- | --- | --- |
| R01 | 带部分主元的复数三对角求解（模长比较、行交换、第二上对角填充、回代） | §2.1 | 消去引擎（§3.2.2） |
| R02 | B 原地写回、`dl/d/du` 只读、padding（m≤i<ldb）不变 | §2.4 | 写回裁剪（§3.2.2） |
| R03 | `aclsparseComplex_t` 公开类型（编译期断言 8B/float 对齐）+ 独立 Cgtsv2 ABI | §2.1/§2.3 | 头文件新增（§3.2.0） |
| R04 | 三段式：bufferSizeExt → 128B 对齐 workspace → 执行；workspace 生命周期与错误码 | §2.1/§2.4 | Host 设计（§3.2.1） |
| R05 | m ≥ 3、n ≥ 0、ldb ≥ max(1,m)、n=0 跳过；空指针/非法 ldb/未对齐 workspace → 参数错误 | §2.4 | Host 校验链（§3.2.1） |
| R06 | 确定性：复跑（恢复 B）输出一致 | §2.1/§3 | 固定划分与归约顺序（§3.2.3） |
| R07 | 奇异系统不崩溃不越界，返回码/输出如实记录 | §2.1/§3.2 | 零主元守卫（§3.2.2） |
| R08 | 性能：203 条每条 ≥ 0.25×、均值 ≥ 0.35×（910B3） | §3.3 | 分块并行反算（§3.2.5） |

# 3. 详细设计（required）

## 3.1 算子分析

### 3.1.1 数学模型（带部分主元的消去）

对每个 RHS 列 j 求解 `A·X_{·,j} = B_{·,j}`。带部分主元的顺序消去（消去第 i 步）：

```text
比较主元候选：|d_i|（当前行） vs |dl_{i+1}|（相邻行，复数模长）——
  若 |dl_{i+1}| > |d_i|：交换行 i 与 i+1（dl/d/du 与 B 的两行同步交换，产生
  第二上对角 fill 项 u2_i）
消去：mult = dl_{i+1}/d_i；d'_{i+1} = d_{i+1} − mult·du_i；du'_{i+1} = du_{i+1}；
      u2'_{i+1} = −mult·u2_i（fill 维护）；B 行同步更新（全部 n 列）
回代（上三角含第二上对角）：X_{m-1} → X_{m-2}（含 u2 项）→ … → X_0
零主元（奇异）守卫：d_i == 0 时跳过消去并置奇异标志（不除零、不越界），
输出按未消去残量记录，返回码如实上报
```

关键性质：消去/回代链沿 i 顺序递推（行间依赖），**RHS 列间完全独立**——
并行度 = n（列宽向量化）+ 分块块间并行（§3.2.2）。

### 3.1.2 支持数据类型

`aclsparseComplex_t`（float real/imag 连续，8B）；dl/d/du/B 全 complex64
（须一致）；B 为 [ldb, n] 列主序（B[i+j·ldb]）；pBuffer 为 uint8 字节地址
（128B 对齐）。m/n/ldb 为运行时 int32 入参。

## 3.2 算子实现

### 3.2.0 文件布局（对齐仓内族组织）

```text
include/cann_ops_sparse.h        # 新增 aclsparseComplex_t + bufferSizeExt/执行声明（一次合入）
sparse/cgtsv2/
├── cgtsv2_host.cpp              # Host：校验链/workspace 查询/调度发射（fork Sgtsv2 组织）
├── cgtsv2_kernel.cpp/.h         # Ascend C arch22 kernel（分块消去引擎）
├── cgtsv2_tiling_data.h         # 分块参数 + 奇异标志布局
test/../cgtsv2/（UT/ST）         # C++ UT/ST：接口/Host/Kernel/复数布局/端到端
test_cases/atk/                  # ATK YAML + atk_plugins.py（官方口径接入）
```

### 3.2.1 Host 侧设计（三段式生命周期）

1. **`aclsparseCgtsv2_bufferSizeExt`**：校验（handle 非空、m ≥ 3、n ≥ 0、
   ldb ≥ max(1,m)、指针非空（n>0 时）、pBufferSizeInBytes 非空）→
   按 §3.2.2 布局闭式计算 workspace 字节数（系数副本 + 分块接口表 + 奇异标志，
   128B 向上对齐；n=0 返回 0）；
2. **`aclsparseCgtsv2`**：校验（同上 + pBuffer 非空（需非零 workspace 时）与
   128B 对齐）→ kernel 直调发射（handle 绑定 stream，异步返回）；
   错误码口径沿用仓内 aclsparse（参数错误/句柄错误/执行失败）；
3. **乘法溢出守卫**：ldb×n、m×带宽乘法在 int64 域校验；
4. **workspace 生命周期**：调用方分配/释放（三段式契约）；本设计 workspace 与
   问题规模线性相关（O(m·带宽 + 接口表)），无规模无关持久缓存。

### 3.2.2 Kernel 侧设计（分块消去引擎，本任务技术主体）

AIV 向量引擎（递推链为主，无 Cube 收益）：

- **双路径分派**（Host 按 m 定阈值，固定规则保确定性）：
  - **小 m（≤ 512）单核扫描**：消去/回代沿 i 递推（每步：模长主元比较（标量）→
    条件行交换 → 消去系数计算 → **B 两行 × 全部 n 列同步更新（n 宽向量 pass）**→
    fill 维护）；回代同构（自 m−1 反向，含 u2 项）——n 并行度完全展开；
  - **大 m 分块并行（SPIKE 型）**：m 划分为 P 块（P ≤ 32，块长 m/P）：
    Phase 1 各块**并行**局部消去（块内主元链，AIV 每核一块，n 宽向量 pass）；
    Phase 2 接口方程求解（块边界 P−1 个 2×2 小系统 + 修正项，单核串行轻量）；
    Phase 3 各块**并行**回代（块内反向递推 + 接口解注入）——块内消去仍为
    部分主元（模长比较 + 行交换 + fill 维护），块间接口按等价变换处理，
    保留主元能力（任务书「数学等价并行算法」许可，**非无主元 Thomas**）；
- **确定性**：P 与块长由 m 的固定规则决定（不随数据/运行变化）；递推顺序、
  接口表归约顺序固定 → 相同输入复跑输出逐位一致（恢复原始 B 后复跑验证）；
- **奇异守卫**：消去遇 d_i == 0（或非有限）→ 置奇异标志（workspace 内），
  跳过除法（不产生 NaN 传染路径崩溃），继续安全递推；Host 侧执行后按需读回
  标志如实上报返回码（不崩溃、不越界）；
- **写回裁剪**：X 写回 B 仅 [0,m)×[0,n) 区域（B[i+j·ldb]），m ≤ i < ldb 的
  padding 行**零写**（读-改-写仅作用于有效行段）；
- **复数算术**：实/虚分组展开（乘除 6 Mul + 2 Div 等）+ 模长比较
  `sqrt(re²+im²)`（或平方比较避免开方——模长比较等价于模平方比较，保序）；
- **UB/管线**：每块 B 行段平面化（n 宽）驻留 UB ping-pong；系数（dl/d/du/u2）
  寄存器/UB 槽递推。

### 3.2.3 调用与执行流程

```text
bufferSizeExt ─校验→ workspace 闭式计算（128B 对齐）→ 返回字节数
aclsparseCgtsv2 ─校验（含对齐）→ 分派{小 m 单核 / 大 m 分块}
  → kernel<<<grids, stream>>>（异步）
       ├─ P1 各块并行局部消去（主元比较/行交换/fill/n 宽 B 更新）
       ├─ P2 接口方程（块边界修正，单核）
       └─ P3 各块并行回代（含 u2）→ X 原地写回 B（padding 零写）
```

### 3.2.4 关键技术点与风险

| 风险 | 缓解 |
| --- | --- |
| 递推链串行瓶颈（大 m 单核扫描） | 分块 SPIKE 型并行（P ≤ 32）+ n 宽向量化；0.25×/0.35× 门槛核算（§3.2.5） |
| 分块接口等价性与主元能力 | 块内保留完整部分主元（模长比较 + 交换 + fill）；接口方程精确处理边界修正；对角占优/需 pivot/零主对角专项对拍 golden |
| 奇异系统崩溃/越界 | 零主元守卫（跳过除法 + 奇异标志）+ 奇异专项用例（返回码如实记录） |
| 确定性（复跑一致） | 固定划分规则 + 固定递推/归约顺序；复跑用例（恢复 B 重执行比对） |
| padding 行被写 | 写回裁剪（仅 [0,m) 行段）+ padding 哨兵用例 |

### 3.2.5 性能设计反算（R08）

判据：203 条用例**每条 ≥ 0.25×**（NPU kernel 耗时 ≤ 4×GPU kernel_mean_us）、
**均值 ≥ 0.35×**（910B3）。官方性能清单锚点（kernel_mean_us）：

| case | m | n | ldb | GPU kernel_mean_us |
| --- | --- | --- | --- | --- |
| 201（扩展） | 1280 | 32 | 1288 | 518.4 |
| 202（扩展） | 1920 | 64 | 1920 | 909.7 |

反算（m=1920, n=64，分块 P=16、块长 120）：Phase 1 每核 ~120 递推步 × 每步
~10 次复数运算 + n=64 宽向量更新（~64 元素 pass ×6）；Phase 2/3 轻量——
按 910B AIV 向量吞吐（~10¹¹ FLOP/s 有效）估算 kernel ≈ 1.5~2.5ms vs 达标上限
（0.25× = 3.64ms）——大档满足每条门槛；小 m 单核档（m ≤ 512）递推链
~m×(10 复数运算) + n 宽更新，单核 ~50~200us 量级 vs 同档 GPU 基线，均值门槛
（0.35×）以全 203 条算术平均核算。采集口径：ATK 原生命令（Event + Profiler
双口径）；spike 以 3 主场景 + 大/小 m 扩展锚点校准后回填自测报告。

### 3.2.6 workspace 布局（128B 对齐）

```text
[系数工作副本：dl/d/du/u2 × m 复数（消去破坏性更新，dl/d/du 原始只读）]
[分块接口表：P × (边界系数 + 修正项)]
[奇异/非有限标志 64B]
总量 O((4m + 6P) × 8B)，闭式随 bufferSizeExt 返回；n=0 → 0
```

## 3.3 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Atlas A2 训练系列 910B3（性能验收机型） | √ |
| 910B4 与 Atlas A3（功能/精度覆盖，不要求性能） | √ |

## 3.4 算子约束限制

m ≥ 3；n ≥ 0（n=0 跳过、零 workspace）；ldb ≥ max(1,m)（padding 行零写）；
dl[0]=du[m−1]=0 约定；dl/d/du 只读、B 原地；dtype 统一 complex64（raw C ABI
不推断元数据，调用方保证）；workspace 128B 对齐、按查询值足量分配；
异步 stream 执行；A5/950 公共 Host 解耦（先后合入交叉回归）。

# 4. 可维可测分析

## 4.1 精度/性能标准

- 精度：有限分量逐点 `|actual − golden| ≤ 2⁻¹³ + 2⁻¹³×|golden|`（特殊语义：
  不适用 0.99 匹配率与 ULP 上限）；golden = 同一 complex64 输入升 complex128
  的带主元带状 CPU 求解（ATK 提供）；特殊值套件：NaN/Inf 分类 mask 一致、
  Inf 符号一致（不比较 NaN payload/符号；分类/位置/符号任一不符整例失败）；
  随包 200 条 + 官方验收 800 条独立运行均须通过；
- 性能（仅 910B3）：203 条（3 主场景 + 200 扩展）每条倍率 ≥ 0.25、算术平均
  ≥ 0.35；ATK 原生命令采集（`atk case -f case_designs/*.yaml -p atk_plugins.py
  -s 1028` 风格入口），交付 Tensor/Attr YAML 与插件；
- 确定性：复跑（恢复原始 B 后重复执行）输出一致，保存复跑记录；
- 内存：全部性能用例的内存统计随自测报告（ATK 口径）。

## 4.2 测试方案

1. **ATK 精度/性能**：随包 accuracy/perf YAML 与 atk_plugins.py 原生接入
   （200 精度 + 203 性能）；Tensor 分布按标准 §1.2（四输入各 50% 均匀
   [-5,5] / 50% 正态，正交遍历；仅 dl[0]/du[m−1] 置零，不用对角占优变换替代
   精度输入）；特殊值/契约用例（accuracy_special/accuracy_contract）独立运行；
2. **C++ UT/ST（必须）**：复数类型布局断言（sizeof/alignof 编译期 +
   运行期）、bufferSizeExt→执行→释放 全流程、错误码（空句柄/m<3/n<0/非法
   ldb/空指针/未对齐 workspace）、NPU Dispatch 证据、系数只读/B 原地/padding
   不变、确定性复跑、奇异系统安全；
3. **覆盖审计**：因子组合（m/n/ldb × 分布 × 场景）覆盖表；未执行项列明
   资源需求（不静默移除）；
4. **README**：环境、编译、ATK 生成与运行、GPU/NPU kernel 与 Event 采集、
   内存统计步骤（任务书 §3.3 全量 GPU 命令）。

## 4.3 兼容性分析

- 不修改 `aclsparseSgtsv2` float ABI（新增独立 Cgtsv2 ABI + 公开复数类型，
  一次声明合入）；A2/A3 与 A5（950）PR 先后合入时公共 Host 冲突按已合入版本
  处理并交叉回归；
- 仓内构建模式接入（不新增重复 build 目录，任务书 §5）；
- 不引入仓外依赖（golden 与 ATK 随任务包提供）。

# 5. 参考链接

1. 任务书：aclsparseCgtsv2_A2A3_task_doc.md（2026-10-28）
2. cuSPARSE cusparseCgtsv2：https://docs.nvidia.com/cuda/cusparse/index.html
3. ops-sparse 仓：https://gitcode.com/cann/ops-sparse
4. ATK（官方测试框架，随任务包 test_cases/atk/）
5. Netlib 参考语义（带主元带状求解，golden complex128 域）
