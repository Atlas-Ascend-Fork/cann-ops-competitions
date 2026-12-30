# Rosetta Flex ddG 端到端加速（Ascend 950PR）设计文档

| 项目 | 内容 |
| :--- | :--- |
| **社区任务** | `11-rosetta-flex-ddg-950` |
| **贡献者 / 团队** | QianYiPan |
| **文档版本** | v1.0，设计评审稿 |
| **编写日期** | 2026-12-16 |
| **目标产品** | Ascend 950PR（`arch35` / `DAV_3510`；基准集 `1×950PR + 24 核 CPU`，泛化集 `2×950PR + 48 核 CPU`） |
| **开发环境** | CANN 9.0.0+、Ascend C（SIMT / Vector）、C++17 / Python 3、Rosetta 2026.29（`80a0635615`） |
| **目标代码仓** | `rosetta_flex_ddg`（按社区合入目录规范组织） |
| **目标代码路径** | `rosetta_flex_ddg/{README.md, build.sh, env/, pipeline/, kernels/, tests/}` |

---

# 需求背景（required）

## 需求来源

- **任务页面**：CANN 社区任务 2026（2026 年 11 月）——`11-rosetta-flex-ddg-950` 端到端异构加速任务
- **任务目标**：在 Ascend 950PR 平台上，面向蛋白质-蛋白质结合界面突变自由能变化（ΔΔG）预测的主流蒙特卡洛系综协议 **Rosetta Flex ddG**（对标开源 Rosetta `2026.29` / `80a0635615` 与 `flex_ddG_tutorial` 官方 `ddG-backrub.xml`），使用 Ascend C / CANN 软件栈结合 C++/Python 异构调度，开发端到端异构加速模块。在不改变 `talaris2014` 力场精度与官方协议语义的前提下，端到端完成 **BD-623（50 突变）基准集**与 **11 复合物（1,750 突变）泛化集**，并相对纯 CPU 基线实现 **$\ge 10.0\times$** 墙钟加速比。
- **适配硬件**：Ascend 950PR（基准集 `1×950PR + 24 核 CPU`；泛化集 `2×950PR + 48 核 CPU`）
- **软件栈版本**：CANN 9.0.0 及以上、Ascend C、C++/Python
- **提交团队/账号**：QianYiPan

## 背景介绍

### Rosetta Flex ddG 端到端实现优化

Rosetta Flex ddG 通过蒙特卡洛系综采样模拟蛋白-蛋白结合界面在单点突变前后的构象弛豫与能量变化，其核心计算流程分为四大阶段：

1. **结构准备与初始约束最小化**：加载全原子 PDB 与突变清单，构造 `cb8`（8 Å）邻域及其前后相邻残基 `neighbor_shell`，施加 CA 距离约束后执行 L-BFGS（`lbfgs_armijo_nonmonotone`，`max_iter = 5000`，`abs_score_convergence_threshold = 1.0`）最小化；
2. **Backrub / Sidechain 蒙特卡洛采样**：每突变独立运行 `nstruct = 35` 条轨迹，每条轨迹执行 `backrub_trials = 35,000` 步采样（`mc_kt = 1.2`，`pivot_residue_selector = neighbor_shell`，`-ex1 -ex2`）；
3. **WT / MUT 后处理（Repack + Minimization）**：对每条轨迹终点构象分别执行野生型 repack（`UseMultiCoolAnnealer states=6`）+ 约束 L-BFGS 最小化，以及突变体 `mutate` packing + 约束 L-BFGS 最小化；
4. **四态接口打分与 ZEMu GAM 重加权**：计算 $\Delta\Delta G = (E_{\text{bound,mut}} + E_{\text{unbound,wt}}) - (E_{\text{bound,wt}} + E_{\text{unbound,mut}})$，输出 `ddG_mean(REU)`、7 个分子间能量项双差及 `ddG_gam_mean(kcal/mol)`。

纯 CPU 上计算开销极大（BD-623 50 突变在 48 核 CPU 上耗时 **55,653.4 s / 15.46 h**；1,750 突变在 96 核 CPU 上耗时 **898,038.2 s / 249.46 h**）。通过热点剖析，主要瓶颈集中在：

- **非键能量与梯度评估**（`fa_atr`, `fa_rep`, `fa_sol`, `fa_elec`, `hbond_*`）在 35,000 步 MC 与 5,000 步 L-BFGS 中被高频重复调用；
- **多轨迹串行/进程级独立执行**导致大量重复的蛋白拓扑加载、邻域表构建与内存拷贝。

本方案将高频非键能量/梯度评估、局部构象提案评估与批量轨迹计算下沉至 Ascend 950PR AI Core，结合 Host 侧多核异步流水线与双卡动态负载均衡，在严格等价原版 `talaris2014` 数学公式与采样预算的前提下实现 $\ge 10.0\times$ 端到端加速。

### Rosetta Flex ddG 实现路径和相关 API 路径

- **端到端入口**：`pipeline/run_flexddg_npu.py`（统一命令行入口，对齐 `06b_ddG_flex_antigen.py`）
- **异构调度与协议解析**：`pipeline/`（PDB/XML 解析、突变校验、双卡任务分发、22 列 `results.csv` 与 `run_summary.json` 汇总）
- **NPU 算子与扩展源码**：`kernels/`（Ascend C `talaris2014` 能量/梯度核函数、批量 Backrub MC 评估、L-BFGS 线搜索与包装接口）
- **构建与环境脚本**：`build.sh`、`CMakeLists.txt`、`env/`、`README.md`
- **测试与验证脚本**：`tests/`（UT/ST 及对接 `verify_bd623.py` / `verify_1750.py`）

### Rosetta Flex ddG 现状分析

命令行与输入/输出契约如下：

| 参数名 | 方向 | 类型 | 约束与异常行为 |
| :--- | :---: | :--- | :--- |
| `--selected` | 输入 | `file(CSV)` | `[N, 6]`（`pdb_id,chain,pdb_position,icode,wt_aa,mut_aa`）；缺列、空表、位点不存在或 `wt_aa` 不匹配返回非零退出码 |
| `--pdb-dir` | 输入 | `dir(PDB)` | 标准 PDB（支持 `icode`，无 `HETATM`）；缺失对应 PDB 返回非零退出码 |
| `--xml` | 输入 | `file(XML)` | 官方 `ddG-backrub.xml`；不存在或解析失败返回非零退出码 |
| `--move-chain` | 属性 | `string` | 解离态移开链 ID（本任务为 `'A'`）；链不存在返回非零退出码 |
| `--nstruct` | 属性 | `int` | 每突变轨迹数（正式验收固定 `35`）；`<= 0` 返回非零退出码 |
| `--trials` | 属性 | `int` | 每轨迹 backrub 步数（正式验收固定 `35000`）；`<= 0` 返回非零退出码 |
| `--cpu-cores` | 属性 | `int` | 绑定 CPU 核数（基准集 `24`，泛化集 `48`）；`<= 0` 或超 `24 × n_cards` 报错 |
| `--device-id` | 属性 | `int/list` | 逻辑卡号（基准集 `0`，泛化集 `0,1`）；不可用、重复或越界报错 |
| `--seed` | 属性 | `int` | 随机种子起始值（默认 `111111`） |
| `--work` | 输出 | `dir` | 中间临时目录；不可写返回非零退出码 |
| `--out` | 输出 | `file(CSV)` | 22 列 `results.csv`，`abs(ddG_residual) <= 0.01`，无 NaN/Inf |
| `--summary` | 输出 | `file(JSON)` | `run_summary.json`（含 `wall_time_s`, `mutations_completed`, `n_cards`, `cards` 明细等） |

### Rosetta Flex ddG 功能分析

- **算子/模块功能**：端到端完成蛋白-蛋白复合物单点突变 `ΔΔG` 预测，输出 22 列 `results.csv` 与 `run_summary.json`；
- **通用性要求**：原生支持任意合法抗体-抗原复合物（含最大 445 残基 / 3,463 重原子 `CV2-75.pdb`、含 6 个 CDR `icode` 的 `BG7-15.pdb`、5–6 对二硫键及脯氨酸/组氨酸突变），严禁硬编码残基数/原子数上限或静默截断；
- **三条不可修改红线**：
  1. 力场严格保持 `talaris2014`；
  2. 采样与收敛预算不得调低（`nstruct=35`、`backrub_trials=35000`、`Neighborhood=8.0 Å`、`max_iter=5000`、`abs_score_convergence_thresh=1.0`）；
  3. 严格等价原版 Rosetta `2026.29` 计算过程，不得引入公式近似、结构裁剪或自由度冻结。

---

# 需求分析（required）

## 需求描述

在 Ascend 950PR 异构平台上实现 Rosetta Flex ddG 端到端加速模块，严格遵循 `ddG-backrub.xml` 协议与 `talaris2014` 力场语义，在 `24 核 CPU + 1×950PR`（BD-623 50 突变）与 `48 核 CPU + 2×950PR`（11 复合物 1,750 突变）约束下，一次端到端完成全部计算并同时满足精度与 $\ge 10.0\times$ 性能门槛。

## 需求拆解

1. **协议与入口对齐**：实现 `run_flexddg_npu.py` 统一入口，支持混合 `pdb_id` 清单、`icode` 解析、严格参数校验及 22 列 `results.csv` / `run_summary.json` 输出；
2. **Host-NPU 异构分工与 `talaris2014` 算子下沉**：将高频 `talaris2014` 非键能量/梯度评估、Backrub MC 局部能量差分及 L-BFGS 线搜索核心计算下沉至 Ascend 950PR；
3. **动态容量与多复合物通用性**：所有残基数、原子数、邻域表及二硫键拓扑按输入 PDB 动态分配，片上缓冲区超限时自动分块回退，严禁静默截断；
4. **多轨迹批量化与异步流水**：同一突变内 35 条轨迹及跨突变批量化调度，重叠 Host 构象准备与 NPU 核函数执行；
5. **双卡 48 核端到端负载均衡**：泛化集 1,750 突变在 2 张 950PR（每卡绑定 24 核 CPU）间动态队列调度，避免长尾复合物导致的单卡闲置；
6. **统计精度与性能双达标**：满足 BD-623（大效应中位相对误差 `< 5%`、小效应 `< 1.0σ`）与 1,750 泛化集（大效应 `< 10%`、小效应 `< 1.0σ`），且端到端墙钟耗时分别 `<= 5,565.3 s` 与 `<= 89,803.8 s`。

---

# 详细设计（required）

## 算子分析

### 数学公式

1. **四态接口能量双差（REU）**：
   $$\Delta\Delta G = (E_{\text{bound,mut}} + E_{\text{unbound,wt}}) - (E_{\text{bound,wt}} + E_{\text{unbound,mut}})$$
   其中 $E$ 为 `talaris2014` 全原子力场总能量，7 个核心分子间能量项为 `fa_atr`、`fa_rep`、`fa_sol`、`fa_elec`、`hbond_sc`、`hbond_bb_sc`、`hbond_lr_bb`，且须满足自洽性约束：`abs(ddG_residual) = abs(ddG_mean - sum(7_terms)) <= 0.01`。

2. **ZEMu GAM 重加权公式（kcal/mol）**：
   $$\text{gam}(x, \text{term}) = -\exp(a_{\text{term}}) + \frac{2 \exp(a_{\text{term}})}{1 + \exp\big(-x \cdot \exp(b_{\text{term}})\big)}, \qquad \Delta\Delta G_{\text{gam}} = \sum_{\text{term} \in \text{7\_terms}} \text{gam}(\Delta\Delta G_{\text{term}}, \text{term})$$

3. **Backrub MC 接受准则**：
   在 `mc_kt = 1.2` 下按 Metropolis 准则接受或拒绝构象提案：$P_{\text{accept}} = \min\big(1, \exp(-\Delta E / k_B T)\big)$，使用可通过 `--seed` 控制的统计等价 RNG（或 counter-based 并行 RNG）。

### 支持数据类型

- 原子坐标、能量、梯度及 `ddG` 输出均采用 `float32` / `float64`（关键能量累加与 L-BFGS 收敛判据采用双精度/高精度补偿累加，确保与 `talaris2014` 数值一致）；
- 残基索引、原子索引及邻域表采用 `int32` / `uint32`。

### 支持形状

- 动态支持任意合法蛋白-蛋白复合物尺寸（覆盖 411–445 残基、3,140–3,463 重原子及更大体系），支持 `icode` 插入码与任意合法单点突变清单 `[N, 6]`。

---

## 算子实现

### 实现方案

#### 3.2.1 host侧设计

```mermaid
flowchart LR
    In["--selected CSV + PDB + XML"] --> Val["Host 参数与 PDB/wt_aa 校验\n构造 cb8 邻域与 neighbor_shell"]
    Val --> Pool["CPU 任务池 (24 核/卡)\n按突变/轨迹动态队列调度"]
    Pool -->|"异步流绑定"| NPU["Ascend 950PR NPU\n批量 talaris2014 能量/梯度 + MC + L-BFGS"]
    NPU -->|"H2D/D2H 流水重叠"| Post["四态打分与 GAM 重加权"]
    Post --> Out["results.csv (22列) + run_summary.json"]
```

##### tiling策略

- **批量粒度**：将同一复合物的多个突变及其 35 条独立轨迹打包为批量任务送入 NPU，摊薄单次 Kernel Launch 与 Host-Device 通信开销；
- **动态分块**：针对不同蛋白原子数 $N_{\text{atoms}}$ 与邻域对数，Host 侧动态计算片上缓冲区大小，超出单次容量时自动按残基对/原子对分块迭代，绝不静默截断。

##### 任务均分

- **单卡模式（BD-623，24 核 CPU + 1×950PR）**：24 个 CPU 工作线程负责 PDB 预处理、拓扑构建与结果汇总，通过多 Stream 并发向单卡 950PR 投递批量轨迹；
- **双卡模式（1,750 泛化集，48 核 CPU + 2×950PR）**：采用动态共享任务队列按突变粒度在 2 张 950PR（每卡绑定独立 24 核 CPU：`0-23`、`24-47`）间按需领取，消除不同复合物/位点耗时差异导致的负载倾斜。

##### 批量搬运

- 同一 `pdb_id` 的只读拓扑参数、力场系数表与初始坐标在每张卡上仅执行一次 H2D 常驻缓存，多突变共享只读参数，仅增量传输突变位点坐标与自由度状态。

##### 1. 分核策略

- NPU 侧根据当前批量轨迹数与残基对数量动态分配 AI Core（AIV/SIMT 线程网格），充分打满 Ascend 950PR 算力。

##### 2. 数据分块和内存优化策略

- **片上缓存防溢出**：原子坐标、邻域表及能量累加器按硬件容量动态分块；当蛋白规模超过单块片上缓存时自动切换多块循环归约；
- **Device 显存复用**：为每张 NPU 卡预分配固定轨迹槽位缓冲池并跨突变复用，避免频繁 `aclrtMalloc`/`aclrtFree` 带来的碎片与延迟。

##### 3. tilingkey规划策略

- 根据输入体系规模与阶段（初始 Minimization、Backrub MC 批量采样、Repack + Minimization）通过纯 POD Tiling 结构体静态分派至对应 NPU 核函数。

##### 数据检测

- 严格校验 `--selected`（文件存在、6 列完整、非空、位点存在于对应 PDB、PDB 残基与 `wt_aa` 一致）、`--pdb-dir`、`--xml`、`--move-chain`、`--nstruct > 0`、`--trials > 0`、`--cpu-cores <= 24 * n_cards`、`--device-id` 有效性；任一非法即返回非零退出码；
- 输出前校验 `results.csv` 完整性（`nstruct_done == 35`、`backrub_trials == 35000`、无 NaN/Inf、`abs(ddG_residual) <= 0.01`）。

---

#### 3.2.2 kernel侧设计

1. **阶段 1：初始约束 L-BFGS 最小化**：在 NPU 上并行计算全蛋白 `talaris2014` 能量与解析梯度，结合 CA 距离约束执行 `lbfgs_armijo_nonmonotone`（`tolerance=1e-6`, `max_iter=5000`）；
2. **阶段 2：批量 Backrub / Sidechain MC 采样**：多轨迹并行执行 35,000 步 Backrub/Sidechain 提案与局部能量差分评估（仅重算受扰动残基邻域的非键相互作用），严格保持 `mc_kt = 1.2` 与 `neighbor_shell` 范围；
3. **阶段 3：WT / MUT 后处理与四态打分**：完成 `UseMultiCoolAnnealer` 打包、全蛋白 L-BFGS 最小化及 `bound/unbound` 四态能量双差与 7 项分子间能量项归约。

---

## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| :--- | :---: |
| Ascend 950PR（`arch35` / `DAV_3510`，基准集 1 卡 + 24 核 / 泛化集 2 卡 + 48 核） | √ |

---

## 算子约束限制

1. **红线约束**：力场必须为 `talaris2014`，`nstruct = 35`、`backrub_trials = 35000`、`Neighborhood = 8.0 Å`、`max_iter = 5000`、`abs_score_convergence_thresh = 1.0` 不得调低；
2. **CPU 核数约束**：基准集严格绑定 24 核 CPU（`taskset -c 0-23`），泛化集严格绑定 48 核 CPU（`taskset -c 0-47`，每卡 24 核）；
3. **通用性约束**：不得针对 `BD-623` 硬编码残基数/原子数上限或化学拓扑，必须原生支持 `icode` 与混合多 PDB 输入；
4. **种子与确定性**：支持 `--seed` 统一设置，严禁针对特定测试集硬编码种子或剔除离群轨迹重采。

---

# 可维可测分析

## 精度标准/性能标准

| 验收标准 | 描述(不涉及说明原因) | 标准来源 |
| :--- | :--- | :--- |
| **基准集精度**（BD-623，50 突变） | 1. 大效应样本（$\lvert \overline{\Delta\Delta G}_{\text{ref}} \rvert > 1.0\ \text{REU}$，15 个）：中位相对误差 `< 5%`；<br>2. 小效应样本（$\le 1.0\ \text{REU}$，35 个）：全部样本误差 `< 1.0 · std_ref`；<br>3. 50/50 完成，`nstruct_done == 35`，`backrub_trials == 35000`，`abs(ddG_residual) <= 0.01`，无 NaN/Inf。 | 任务书 §3.2.1 |
| **泛化集精度**（11 复合物，1,750 突变） | 1. 大效应样本（$\lvert \overline{\Delta\Delta G}_{\text{ref}} \rvert > 1.0\ \text{REU}$，495 个）：中位相对误差 `< 10%`；<br>2. 小效应样本（$\le 1.0\ \text{REU}$，1,255 个）：全部样本误差 `< 1.0 · std_ref`；<br>3. 1,750/1,750 完成（61,250 条轨迹），`abs(ddG_residual) <= 0.01`，无 NaN/Inf。 | 任务书 §3.2.2 |
| **基准集性能**（24 核 + 1×950PR） | 端到端墙钟耗时 `wall_time_s <= 5,565.3 s`（≤ 92.8 min / ≤ 1.55 h），相对 48 核 CPU 基线（55,653.4 s）加速比 **$\ge 10.0\times$**。 | 任务书 §3.3.1 |
| **泛化集性能**（48 核 + 2×950PR） | 端到端墙钟耗时 `wall_time_s <= 89,803.8 s`（≤ 1,496.7 min / ≤ 24.95 h，均摊 ≤ 51.3 s/突变），相对 96 核 CPU 基线（898,038.2 s）加速比 **$\ge 10.0\times$**。 | 任务书 §3.3.2 |

## 兼容性分析

1. **命令行与接口兼容性**：`run_flexddg_npu.py` 入口参数与官方基线脚本 `06b_ddG_flex_antigen.py` 一一对应（将 `--nproc` 映射为 `--cpu-cores` 并扩展 `--device-id`、`--seed`、`--summary`），输出严格对齐 22 列 `results.csv` 与 `run_summary.json` 规范；
2. **协议与验证工具兼容性**：完全兼容官方 `ddG-backrub.xml`、标准 PDB（含 `icode`）以及配套验收脚本 `verify_bd623.py` 与 `verify_1750.py`。
