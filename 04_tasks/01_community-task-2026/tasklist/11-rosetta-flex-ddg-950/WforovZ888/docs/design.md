# 需求背景（required）

## 需求来源

本设计面向昇腾 CANN 社区任务《11月社区任务-生命科学flexddg ΔΔG 计算加速（24核CPU+950）》，基于开源 Rosetta（`RosettaCommons/rosetta` `2026.29` / commit `80a0635615`）与 Kortemme 实验室开源协议 `flex_ddG_tutorial`（官方 `ddG-backrub.xml`），在 **24 核 CPU（`taskset -c 0-23`）+ 单卡 Ascend 950PR（CANN 9.0.0+）** 平台上完成端到端异构加速模块的设计与实现。

## 背景介绍

### Rosetta Flex ddG 端到端加速实现优化

Rosetta Flex ddG 是蛋白质-蛋白质结合界面单点突变自由能变化（ΔΔG）预测的主流蒙特卡洛系综协议。原版开源实现在纯 CPU 上开销极大：以抗体-抗原复合物 `BD-623`（PDB `7E7Y`，420 残基，链 `A`=抗原、`H/L`=抗体，3,217 个重原子，全原子补氢后约 6,400 原子）的 50 个抗原侧单点突变（每突变 35 条轨迹 × 35,000 步 Backrub，共 1,750 条轨迹）为评测基线，在 48 核 CPU 上累计消耗 **742.05 CPU·h**，48 核满载端到端墙钟耗时 **55,653.4 秒（15.46 小时 / 927.6 分钟）**。

本方案将原本在 CPU 串行执行的 `talaris2014` 力场能量与解析梯度评估、35,000 步 Backrub/Sidechain 蒙特卡洛采样、`UseMultiCoolAnnealer (states=6)` 侧链打包以及全蛋白约束 L-BFGS 最小化，重构为**24 核 CPU 异步调度 + Ascend 950PR 全量显存常驻大 Batch 异构流水线**，在不改变官方协议语义与力场精度的前提下，实现相对 48 核 CPU 基线 **≥ 10.0×** 的端到端墙钟加速（目标 `wall_time_s <= 5,565.3 s`）。

### 原版基线现状分析

| 参数 | 参数含义 | 数据类型 | 支持数据类型 | 约束 | 形状 |
| --- | --- | --- | --- | --- | --- |
| `--selected` | 突变清单 CSV | file(CSV) | string / int | 含 6 列表头，位点须存在于 PDB 且 `wt_aa` 精确匹配（含 `icode`） | `[N, 6]`（本任务 `N=50`） |
| `--pdb-dir` | 全原子 PDB 目录 | dir(PDB) | float32 / float64 坐标 | 标准 PDB `ATOM` 记录，无 `HETATM` | 420 残基（3,217 重原子） |
| `--xml` | 官方 Flex ddG 协议 | file(XML) | string | 须为官方 `ddG-backrub.xml` | 单文件 |
| `--move-chain` | 解离态移开链 ID | attr | string | 非空链 ID，须存在于 PDB（本任务 `'A'`） | 标量 |
| `--nstruct` | 单突变独立轨迹数 | scalar | int | 正式验收固定 `35`，`<=0` 报错 | 标量 |
| `--trials` | 单轨迹 Backrub 步数 | scalar | int | 正式验收固定 `35000`，`<=0` 报错 | 标量 |
| `--cpu-cores` | 主机绑定 CPU 核数 | scalar | int | 正式验收固定 `24`，`<=0` 或 `>24` 报错 | 标量 |
| `--device-id` | Ascend 950PR 卡号 | scalar | int | 有效逻辑卡号 `>=0` | 标量 |
| `--seed` | 随机种子起始值 | scalar | int | 32/64 位整数（默认 `111111`） | 标量 |
| `--out` | 端到端汇总 CSV | file(CSV) | string / float / int | 严格 22 列，无 NaN/Inf，`abs(ddG_residual) <= 0.01` | `[N, 22]`（本任务 `[50, 22]`） |
| `--summary` | 运行摘要 JSON | file(JSON) | JSON Object | 必含 `wall_time_s`、`mutations_completed` 等 8 个字段 | JSON Object |

### 核心计算特征分析

对 `BD-623.pdb` 与 `bd623_mutations.csv` 的结构分析表明：
- **显存常驻可行性**：1,750 条轨迹的全原子 FP64 坐标仅约 **270 MB**，可一次性常驻 Ascend 950PR HBM，消除 Host-Device 频繁拷贝；
- **按位点天然聚簇**：50 个突变集中在 **21 个唯一 `pdb_position`**（最大桶 `A:486` 含 6 突变 × 35 = 210 条轨迹，其次 `A:487` 含 140 条，7 个位点各含 105 条）。Backrub 阶段在野生型序列上执行，同位点多突变共享完全一致的原子拓扑与 `neighbor_shell` 掩码（最大仅 **29 残基 / 215 重原子**，占全蛋白 < 7%）。

# 需求分析（required）

## 需求描述

在严格绑定 **24 核 CPU（`taskset -c 0-23`）+ 单卡 Ascend 950PR（CANN 9.0.0+）** 的资源约束下，使用 C++/Python 异构调度结合 `torch_npu` / Triton Ascend 融合算子，完整等价实现 Rosetta Flex ddG（`talaris2014` 力场 + `ddG-backrub.xml` 全流程），达成相对 48 核 CPU 开源基线 ≥ 10.0× 加速并满足分层统计精度与全部接口规范。

## 需求拆解

1. **严格守住三条红线**：完整等价 `talaris2014`（开启 `-corrections::restore_talaris_behavior true`）全部能量项与解析梯度；严格保持 `nstruct=35`、`backrub_trials=35000`、`cb8` 8.0 Å 邻域（`bubble` + `neighbor_shell`）、`max_minimization_iter=5000`、`abs_score_convergence_thresh=1.0`、`UseMultiCoolAnnealer(states=6)`、全蛋白 `MinMover` L-BFGS；禁止公式近似、结构裁剪、局部自由度冻结或硬编码测试集。
2. **达成端到端性能目标**：24 核 CPU + 单卡 950PR 端到端完整墙钟耗时 `wall_time_s <= 5,565.3 s`（冲刺目标 `<= 5,000 s`），计入输入解析、参数导出、核函数加载/编译、采样、后处理与落盘全过程。
3. **达成统计精度与边界健壮性**：大效应组（15 突变）中位相对误差 `< 5%`，小效应组（35 突变）全部 `< 1.0 × std_ref`，`abs(ddG_residual) <= 0.01`，支持 `--seed` 可复现统计稳定性，覆盖全部负向边界报错场景。

# 详细设计（required）

## 算子分析

### 数学公式

1. **`talaris2014` 全原子能量函数**（含 CA 距离约束 `atom_pair_constraint`）：
   - 非键与溶剂化：`fa_atr`（权重 0.800）、`fa_rep`（0.440）、`fa_sol`（0.750）、`fa_elec`（0.700）、`fa_intra_rep`（0.004）
   - 多体几何氢键：`hbond_sr_bb`（1.170）、`hbond_lr_bb`（1.170）、`hbond_bb_sc`（1.170）、`hbond_sc`（1.100）
   - 内坐标与统计势：`fa_dun`（0.560）、`rama`（0.200）、`p_aa_pp`（0.320）、`omega`（0.500）、`pro_close`（1.000）、`dslf_fa13`（1.000）、`yhh_planarity`（0.625）、`ref`（1.000）
2. **四态结合自由能双差**：
   $$\Delta\Delta G = (E_{\text{bound,mut}} + E_{\text{unbound,wt}}) - (E_{\text{bound,wt}} + E_{\text{unbound,mut}})$$
   仅 7 个分子间项（`fa_atr`, `fa_rep`, `fa_sol`, `fa_elec`, `hbond_sc`, `hbond_bb_sc`, `hbond_lr_bb`）在双差后非零，求和时严格排除 `total_score`，验证 `abs(ddG_residual) <= 0.01`。
3. **ZEMu GAM 重加权公式**（严格复用官方 `flexddg_lib.py` 中的 `ZEMU_GAM_PARAMS` 7 组 `(a, b)` 系数）：
   $$\text{gam}(x, \text{term}) = -e^{a} + \frac{2 e^{a}}{1 + e^{-x \cdot e^{b}}}, \quad \Delta\Delta G_{\text{gam}} = \sum_{\text{term} \in 7\text{ terms}} \text{gam}(\Delta\Delta G_{\text{term}}, \text{term})$$

### 支持数据类型

- **FP64（核心精度防线）**：全原子三维坐标、35,000 步 Backrub 罗德里格斯旋转累积、内坐标扭转角、能量规约与全蛋白 L-BFGS 线搜索（`tolerance=1e-6`）强制采用 **FP64**。实测表明：35,000 步 Backrub 后 FP64 下脯氨酸五元环键长漂移 `< 1e-12 Å`，而 FP32 会劣化至 `1e-4 ~ 6e-4 Å`。
- **FP32（可选成对加速）**：在确保与 FP64 黄金参考误差可控前提下，仅对非键成对距离筛选或部分中间表征评估 FP32，规约与梯度累加一律升至 FP64。
- **Int32 / Bool**：拓扑索引、`neighbor_shell` 掩码、静态/移动原子对索引与 counter-based RNG 状态。

### 支持形状

- 通用支持任意全原子 PDB 蛋白复合物（动态残基数 $R$、动态原子数 $A$）与任意长度突变清单 $[N, 6]$，不针对 `BD-623` 硬编码残基数或维度；
- NPU 侧采用 `[B, A, 3]` 批量坐标张量，其中 $B$ 为按 `pdb_position` 动态分桶的轨迹批大小（如 `BD-623` 中 $B \in [35, 210]$）。

## 算子实现

### 实现方案

#### 3.2.1 Host 侧设计（严格 24 核 CPU：`taskset -c 0-23`）

1. **输入校验与负向边界拦截**（`pipeline/run_flexddg_npu.py`）：
   - 启动即校验文件存在性、CSV 6 列完整度、位点与 `icode` 精确匹配及 `wt_aa` 一致性、`--move-chain` 合法性、`--nstruct > 0`、`--trials > 0`、`1 <= --cpu-cores <= 24`、`--device-id >= 0`、`--work` 可写性，任一异常立即报错并返回非零退出码。
2. **PyRosetta 2026.29 自动参数与拓扑导出**（`env/run_gate2_align_950pr.sh`）：
   - 在 `-corrections::restore_talaris_behavior true` 模式下自动导出残基拓扑、原子参数、Dunbrack 2010 旋转异构体库、氢键多项式系数及 `PRO` `ResidueType` 真实 ICOOR 参数，确保与原版 Rosetta 2026.29 逐项对齐。
3. **按 `pdb_position` 分桶调度与负载均衡**（`pipeline/bucket_scheduler.py`）：
   - 将输入突变按唯一 `pdb_position` 归组形成同构 Batch，同位点多突变在 Backrub 阶段共享 WT 拓扑与 `neighbor_shell` 掩码，但**每条轨迹严格分配独立的 counter-based RNG 流**（由 `--seed` 确定性派生），绝不跨突变共享采样结果；
   - 24 核 CPU 负责异步数据预取、Batch 队列编排、结果聚合、ZEMu GAM 计算及 `results.csv` / `run_summary.json` 落盘，与 NPU 计算重叠隐藏 Host 开销。
4. **两项数学等价去冗余设计（提请评审一并确认口径）**：
   - **口径确认 1（内存态四态打分）**：在不改变 `InterfaceDdGMover` 四态打分任何数学步骤的前提下，直接在内存中完成四态能量双差与聚合，不再为 1,750 条轨迹逐一落盘生成大体积 `ddG.db3` / `struct.db3`（消除 ~3 GB SQLite 磁盘 I/O 抖动）；
   - **口径确认 2（同 PDB 确定性初始 WT 最小化缓存复用）**：`ddG-backrub.xml` 中初始 CA 约束全蛋白 L-BFGS 仅作用于未突变的野生型 PDB，与具体突变无关且完全确定性。在单次运行内按唯一 PDB 计算一次初始最小化并复用起点构象，与原版重复计算 1,750 次逐比特等价。

#### 3.2.2 Kernel 侧设计（Ascend 950PR AI Core：`torch_npu` + Triton Ascend）

1. **Stage 2 设备常驻 Backrub/Sidechain MC 融合核函数（`kernels/triton_mc_step.py`）**：
   - **无损移动原子裁剪（Exact Mobile-Atom Pruning）**：Backrub 单步仅扰动 `neighbor_shell` 内被选中片段的移动原子，静止原子对能量差分恒为 0。核函数在 NPU 侧仅计算“移动-移动”与“移动-静止”非键交互，将 `BD-623` 单步非键对从 784 万降至 41.5 万（提速约 15×），实测与全对计算误差 `< 1e-12 REU`，数学上 100% 严格等价；
   - **核内 Metropolis 判定与原地回滚**：坐标提案、能量差分计算、counter-based RNG 抽样与 accept/reject 全部驻留 NPU 显存完成，消除 35,000 步逐 step 的 Host-Device 同步。
2. **批量 `talaris2014` 能量与解析梯度核函数（`kernels/npu_backend.py`）**：
   - 覆盖全部 17 个可微能量项 + CA 距离约束 + 全蛋白内坐标自由度（`omega/phi/psi/chi` + 6-DOF Jump）的批量解析求导；本地有限差分审计全部 19 项相对误差在 `4.61e-11 ~ 7.36e-08` 之间。
3. **批量 `MultiCoolAnnealer(states=6)` 与全蛋白 L-BFGS `MinMover`**：
   - 在 NPU 侧批量计算 rotamer 单体/双体相互作用能量表并执行 6-state 多温退火打包；
   - 对 WT 与 MUT 构象执行全蛋白（420 残基、2,011 自由度）批量 `lbfgs_armijo_nonmonotone` 最小化，严格对齐 Rosetta `max_iter=5000`、`tolerance=1e-6` 与 `abs_score_convergence_threshold=1.0` 收敛语义。

## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Ascend 950PR（单卡）+ 24 核 CPU | √ |

## 算子约束限制

1. 运行环境要求 CANN 9.0.0 及以上，主机侧通过 `taskset -c 0-23` 或容器 `--cpuset-cpus=0-23` 严格限制 24 核 CPU；
2. 输入 PDB 须为标准全原子蛋白复合物结构（无 `HETATM`），且突变清单中 `wt_aa` 须与对应链、残基编号及插入码（`icode`）精确匹配；
3. 正式验收固定 `--nstruct 35`、`--trials 35000`、`--cpu-cores 24`。

# 可维可测分析

## 精度标准/性能标准

| 验收标准 | 描述(不涉及说明原因) | 标准来源 |
| --- | --- | --- |
| 精度标准 | 1. 完整性：50/50 突变全完成，22 列无 NaN/Inf，`nstruct_done=35`，`backrub_trials=35000`，`abs(ddG_residual) <= 0.01`；<br>2. 大效应组（15 突变，`|ddG_mean_ref| > 1.0`）：中位相对误差 `< 5%`；<br>3. 小效应组（35 突变，`|ddG_mean_ref| <= 1.0`）：全部 35 个满足 `|ddG_mean - ddG_mean_ref| < 1.0 * std_ref`；<br>4. 重点保障 4 个脯氨酸位点（`N440P/N481P/N501P/F486P`）及换种子复测稳定性 | 任务书第 3.2 节 & `test_cases/verify_bd623.py` |
| 性能标准 | 24 核 CPU（`taskset -c 0-23`）+ 单卡 Ascend 950PR 端到端完整墙钟耗时 `wall_time_s <= 5,565.3 s`（相对 48 核 CPU 基线 `55,653.4 s` 加速比 `>= 10.0×`） | 任务书第 3.3 节 |

## 兼容性分析

本模块为面向 Ascend 950PR 的全新端到端科学计算加速模块，接口参数与输出 22 列 Schema 完全兼容开源基线脚本 `06b_ddG_flex_antigen.py` 与自动化验收脚本 `verify_bd623.py`，不涉及历史算子向后兼容问题。
