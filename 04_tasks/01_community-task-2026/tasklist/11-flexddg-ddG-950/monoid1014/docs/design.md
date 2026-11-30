# 生命科学 Rosetta Flex ddG ΔΔG 端到端计算加速（24核CPU + Ascend 950PR）设计文档

| 项目 | 内容 |
| --- | --- |
| 任务名称 | 11月社区任务-生命科学flexddg ΔΔG 计算加速（24核CPU+950） |
| 任务编号 | 2026 年 11 月 25 日社区任务 |
| 贡献者目录 | `monoid1014` |
| 目标仓库 | `cann/bio-ops-molecule` |
| 目标架构 | 24 核 CPU（`taskset -c 0-23`）+ 单卡 Ascend 950PR（`arch35` / `DAV_3510`） |
| CANN 版本 | 9.0.0 及以上 |
| 文档状态 | 设计阶段；功能、精度与性能数据待编码及真机验证 |

## 一、需求背景（required）

### 1.1 需求来源

本任务来自 2026 年 11 月 25 日 CANN 社区开发活动，面向生命科学蛋白-蛋白结合界面突变自由能变化（$\Delta\Delta G$）预测场景，要求在 **24 核 CPU + 单卡 Ascend 950PR** 异构硬件平台上，构建严格等价于开源 Rosetta `2026.29` 与 Kortemme 实验室官方 `ddG-backrub.xml` 协议的 **Rosetta Flex ddG 端到端加速引擎**，并在不违反力场、采样预算与算法等价红线的前提下，将抗体-抗原复合物 `BD-623`（50 突变 × 35 轨迹 × 35,000 步）的端到端墙钟时间压缩至 48 核 CPU 开源基线的 **1/10 及以内（加速比 ≥ 10.0×）**。

- [任务详情页](https://www.hiascend.com/activities/task-center/details/4373d1139dfe4ba7b448a8ef5cc3596b)
- [任务讨论帖](https://atomgit.com/cann/bio-ops-molecule/discussions/1)
- [设计文档提交参考 PR #1960](https://gitcode.com/cann/cann-ops-competitions/pull/1960)
- [目标代码仓 cann/bio-ops-molecule](https://gitcode.com/cann/bio-ops-molecule)
- [Rosetta 开源仓（基线 2026.29 / 80a0635615）](https://github.com/RosettaCommons/rosetta)
- [Kortemme-Lab Flex ddG 官方协议](https://github.com/Kortemme-Lab/flex_ddG_tutorial)

设计文档提交路径：

```text
04_tasks/01_community-task-2026/tasklist/11-flexddg-ddG-950/monoid1014/docs/design.md
```

模块实现与测试计划目录（目标仓 `cann/bio-ops-molecule`）：

```text
rosetta_flex_ddg/
├── README.md
├── build.sh
├── env/
├── pipeline/
├── kernels/
└── tests/
```

### 1.2 背景与价值

Rosetta Flex ddG（Barlow et al., *J. Phys. Chem. B* 2018）通过结合主链局部柔性扰动（Backrub 蒙特卡洛采样）、侧链构象重排（MultiCoolAnnealer 模拟退火打包）、全蛋白带约束 L-BFGS 能量最小化以及结合/解离四态双差打分与 ZEMu GAM 非线性重加权，显著提升了蛋白质-蛋白质界面突变亲和力变化 $\Delta\Delta G$ 的预测准确性：

$$
\Delta\Delta G = (E_{\text{bound,mut}} + E_{\text{unbound,wt}}) - (E_{\text{bound,wt}} + E_{\text{unbound,mut}})
$$

$$
\text{gam}(x, t) = -e^{a_t} + \frac{2 e^{a_t}}{1 + e^{-x \cdot e^{b_t}}}, \qquad \Delta\Delta G_{\text{gam}} = \sum_{t \in \mathcal{T}_7} \text{gam}(\Delta\Delta G_t, t)
$$

其中 $\mathcal{T}_7 = \{\text{fa\_atr}, \text{fa\_rep}, \text{fa\_sol}, \text{fa\_elec}, \text{hbond\_sc}, \text{hbond\_bb\_sc}, \text{hbond\_lr\_bb}\}$ 为 7 个分子间能量项（单链内部构象项在四态双差中精确抵消）。然而该协议在纯 CPU 上计算极为昂贵：在 2×Xeon Platinum 8360Y（48 核满载）上运行 `BD-623`（PDB `7E7Y`，420 残基）的 50 个抗原单点突变（共 1,750 条轨迹、6,125 万步 backrub）需消耗 **742.05 CPU 小时（2,671,363.3 s）**，48 核端到端墙钟耗时高达 **55,653.4 s（15.46 小时）**。将其核心物理计算下沉至 Ascend 950PR AI Core 并结合 24 核 CPU 异步批处理流水线，可将抗体亲和力成熟筛选周期从十余小时缩短至 1.5 小时以内，具备极高的科研与生物制药工程价值。

### 1.3 仓库现状

经核对 `cann/bio-ops-molecule` 仓库 `master` 分支：

- 仓库顶层已有 `docs/`、`models/`、`prediction/`、`simulation/` 与 `build.sh`，尚未包含 `rosetta_flex_ddg/` 端到端加速模块。
- 任务包已随附完整的 `BD-623.pdb`（420 残基，链 `A`=抗原、链 `H/L`=抗体，无 `HETATM`）、`bd623_mutations.csv`（50 突变，含 15 个大效应位点、35 个小效应位点及 `N440P/N481P/N501P/F486P` 4 个脯氨酸几何敏感位点）、官方只读 `ddG-backrub.xml`、48 核实测参考真值 `bd623_reference.csv`、开源基线脚本 `baseline/` 与一键验收脚本 `verify_bd623.py`。

### 1.4 接口定义

端到端统一命令行入口 `pipeline/run_flexddg_npu.py`（严格对齐 `test_cases/baseline/06b_ddG_flex_antigen.py` 与任务书 §2.3）：

```bash
taskset -c 0-23 python3 pipeline/run_flexddg_npu.py \
  --selected   test_cases/bd623_mutations.csv \
  --pdb-dir    test_cases/PDB \
  --xml        test_cases/ddG-backrub.xml \
  --out        ./out_bd623/results.csv \
  --summary    ./out_bd623/run_summary.json \
  --work       /tmp/flexddg_npu_work \
  --move-chain A \
  --nstruct    35 \
  --trials     35000 \
  --cpu-cores  24 \
  --device-id  0 \
  --seed       111111
```

| 参数 | 输入/输出 | 类型 | 值域与异常行为 |
| --- | --- | --- | --- |
| `--selected` | 输入 | CSV 文件 | 6 列 `pdb_id,chain,pdb_position,icode,wt_aa,mut_aa`（BD-623 为 50 行）；缺列、空表、位点不存在或 `wt_aa` 与 PDB 实际残基不匹配时立即返回非零退出码 |
| `--pdb-dir` | 输入 | 目录 | 全原子 PDB 目录；目录或对应 PDB 缺失立即报错返回非零 |
| `--xml` | 输入 | XML 文件 | 官方 `ddG-backrub.xml`；不存在或解析失败返回非零 |
| `--move-chain` | 属性 | string | 解离态移开链 ID（本任务为 `'A'`）；PDB 中不存在该链返回非零 |
| `--nstruct` | 属性 | int | 每突变独立轨迹数，要求 `> 0`（正式验收固定 `35`） |
| `--trials` | 属性 | int | 每轨迹 backrub 步数，要求 `> 0`（正式验收固定 `35000`） |
| `--cpu-cores` | 属性 | int | 绑定主机 CPU 核数，要求 `1 <= cpu-cores <= 24`（正式验收固定 `24`） |
| `--device-id` | 属性 | int | Ascend 950PR 逻辑卡号（`>= 0` 且有效）；设备不可用返回非零 |
| `--seed` | 属性 | int | 随机种子起始值（默认 `111111`），非法整数格式返回非零 |
| `--work` | 中间目录 | dir | 临时缓存目录，不可写时返回非零（大体积 `.db3` 不入库） |
| `--out` | 输出 | CSV 文件 | 22 列标准汇总表 `[50, 22]`，严格按输入顺序逐行对应，无 NaN/Inf 且 `abs(ddG_residual) <= 0.01` |
| `--summary` | 输出 | JSON 文件 | 必含 `wall_time_s`, `mutations_completed`, `cpu_cores_limit`, `npu_device`, `cann_version`, `seed`, `git_commit`, `command` |

## 二、需求分析（required）

### 2.1 功能需求与三条不可修改红线

本设计严格恪守任务书 §2.1 规定的全部协议阶段与**三条不可修改红线**：

1. **红线一：力场严格保持 `talaris2014`**
   - 等价开启 `-corrections::restore_talaris_behavior true`，完整保留 `talaris2014` 全部权重项（非键 `fa_atr`、`fa_rep`、`fa_sol`、`fa_elec`、`hbond_sr_bb`、`hbond_lr_bb`、`hbond_bb_sc`、`hbond_sc`；键合/二面角/旋转异构体与参考项 `fa_intra_rep`、`fa_dun`、`rama`、`omega`、`p_aa_pp`、`pro_close`、`yhh_planarity`、`dslf_fa13`、`ref`；以及最小化阶段 `atom_pair_constraint` 权重 `1.0`、`fa_max_dis = 9.0`），绝不替换为 REF2015 或删减任何能量项。
2. **红线二：采样与收敛预算绝不调低**
   - 完整保持 `nstruct = 35`、`backrub_trials = 35000`、`mc_kt = 1.2`、`Neighborhood distance="8.0"`（`cb8` 邻域）叠加 `PrimarySequenceNeighborhood lower="1" upper="1"` 形成 `neighbor_shell`、`-ex1 -ex2`、`extrachi_cutoff = 0`、`UseMultiCoolAnnealer states="6"`、CA 谐波距离约束（`coord_dev=0.5`, `max_distance=9`, `CA_only=1`, `bound_width=0.0`）以及全蛋白 `MinMover`（`chi=1, bb=1, type=lbfgs_armijo_nonmonotone, tolerance=1e-6, max_iter=5000, abs_score_convergence_threshold=1.0`）。
3. **红线三：全阶段算法数学严格等价于原版 Rosetta `2026.29`**
   - 不引入简化能量公式近似、蛋白结构裁剪、搜索空间裁剪或局部自由度冻结；
   - 支持 `--seed` 统一驱动统计等价的并行 counter-based RNG（如 Philox4x32），绝不针对测试集/位点硬编码种子，绝不对离群轨迹进行剔除或换种重采。

### 2.2 参数校验与边界语义

| 校验点 | 异常条件 | 处理方式 |
| --- | --- | --- |
| 输入文件与列格式 | `--selected` 缺失、空表、缺少 6 个必选列或存在重复突变键 | 启动即报错退出，返回非零退出码 |
| PDB 与位点一致性 | `--pdb-dir` 无对应 PDB、链 ID（含 `--move-chain`）缺失、`(chain, pdb_position, icode)` 定位失败（注意区分插入码如 `H100` vs `H100A`）或实际残基 `name1 != wt_aa` | 拒绝计算，打印具体位点差异并返回非零 |
| 协议与运行约束 | `--xml` 解析失败、`--nstruct <= 0`、`--trials <= 0`、`--cpu-cores <= 0 \|\| > 24`、`--device-id` 不可用 | 立即报错返回非零 |
| CPU 核数强约束 | 进程亲和性或工作池线程数超过 `--cpu-cores`（最大 24） | 运行时读取 `os.sched_getaffinity(0)` 核验并强制约束线程/进程池上限 `<= cpu_cores` |
| 输出自洽校验 | 任意突变未完成 35 条轨迹、存在 NaN/Inf、`abs(ddG_residual) > 0.01` 或缺失 22 列 | 写入失败标记并返回非零退出码 |

### 2.3 任务拆解

| 模块 | 主要工作 |
| --- | --- |
| 协议前端与参数导出（CPU） | 解析 PDB/CSV/XML、严格校验位点与 `wt_aa`、从 Rosetta `2026.29` 数据库导出 `talaris2014` 精确参数表/样条表/Dunbrack 旋转异构体库与拓扑结构 |
| 批处理调度与 IPC 引擎（24 核 CPU） | 跨 50 突变 × 35 轨迹（1,750 条轨迹）动态微批调度、内存四态汇总（消除 1,750×SQLite `.db3` 磁盘 I/O）、进度与摘要落盘 |
| NPU 核心计算引擎（Ascend 950PR） | （1）批量 `talaris2014` 精确能量与解析梯度算子；（2）常驻 NPU 批量 Backrub/Sidechain MC 采样引擎；（3）批量旋转异构体交互图（IG）与 MultiCoolAnnealer 加速；（4）批量全蛋白 L-BFGS 约束最小化引擎 |
| 等价性与统计自验（Tests） | 单项能量/梯度与 Rosetta `2026.29` 逐项对拍测试、负向参数单测、BD-623 全量 50 突变 `verify_bd623.py` 自动化精度与端到端墙钟验收 |

## 三、详细设计（required）

### 3.1 热点剖析与加速预算建模

按原版 Rosetta `ddG-backrub.xml` 在 48 核 CPU 上 `55,653.4 s`（单轨迹平均 `1,526 s`）的阶段耗时占比分析，单条轨迹主要由四大热点构成：

| 协议阶段 | 原始计算特征 | CPU 耗时占比（估算） | 异构加速策略与目标加速比 |
| --- | --- | ---: | --- |
| 1. 初始约束 L-BFGS 最小化 | 全蛋白 420 残基（~6,500 原子，自由度 `bb+chi`）`lbfgs_armijo_nonmonotone`（每突变逻辑独立，同突变 35 条轨迹初始结构一致可共享已验证等价前状态或在批内并发） | ~8%–12% | 同突变初始构象一致（决定性 L-BFGS）+ NPU 批量全蛋白能量/梯度加速 |
| 2. Backrub + Sidechain MC（35,000 步） | 每次提案旋转 `neighbor_shell` 局部 3 残基主链段或单残基侧链，随后做局部增量 `talaris2014` 打分与 Metropolis 判定 | ~55%–65% | **核心瓶颈**：NPU 驻留多轨迹并行（跨 1,750 条轨迹同时运行 $B = 128 \sim 256$ 条独立轨迹），设备侧完成坐标变换、邻居表更新、精确 `talaris2014` 增量打分与 Philox RNG 接收判定，零 Host-Device 往返 |
| 3. WT Repack + MUT Mutate Packing | `neighbor_shell`（通常 15~22 个残基）在 `-ex1 -ex2`、`extrachi_cutoff=0` 下构建约数千个旋转异构体，计算 1-body/2-body 交互图并跑 6-state MultiCoolAnnealer | ~10%–15% | 2-body 旋转异构体成对能表完全可并行，下沉至 NPU 批量矩阵/成对能核函数；6-state MultiCoolAnnealer 在 NPU/24 核 C++ 高速缓存内并行执行 |
| 4. WT + MUT 两次全蛋白 L-BFGS 最小化 + 四态打分 | 每次 500~5000 次能量+解析梯度评估（420 残基全原子非键对 + 键合/扭转导数）+ `InterfaceDdGMover` 移开 A 链四态打分 | ~15%–25% | NPU 批量全蛋白能量与解析梯度（`dfunc`）算子 + 并行 Armijo 非单调线搜索 + 内存直接汇总 7 个分子间项与 ZEMu GAM（消除 SQLite 磁盘写开销） |

**端到端墙钟预算目标**：
- 48 核 CPU 墙钟基线 = `55,653.4 s`；目标门槛 = **`<= 5,565.3 s`**（即 `1,750` 条轨迹均摊每条墙钟 `<= 3.18 s`）。
- 当 Ascend 950PR 并发批大小 $B = 128 \sim 256$ 条轨迹、单轨迹 NPU 等效吞吐提升至 `~1.5 ~ 2.0 s/轨迹` 时，50 突变端到端墙钟预计落在 **`2,800 ~ 4,000 s`（加速比 14× ~ 20×）**，为冷启动加载、参数导出与尾部负载不均留足安全裕量。

### 3.2 核心物理计算与算法严格等价设计

#### 3.2.1 `talaris2014` 精确能量与解析梯度引擎（NPU）

为确保与 Rosetta `2026.29` 逐能量项严格一致，所有物理参数与查表数据直接从 Rosetta `2026.29`（`80a0635615`）数据库导出为紧凑二进制张量（驻留 950PR HBM/L2），绝不手工近似：

1. **短程非键成对势（`fa_atr`, `fa_rep`, `fa_sol`, `fa_elec`）**：
   - 精确复现 `talaris2014` 的 Lennard-Jones 线性化短距截断（`d < 0.6 * sigma` 线性外推）、平滑三次多项式开关（`4.5 Å ~ 6.0 Å`、`fa_max_dis = 6.0 Å` / 约束态 `9.0 Å`）、Lazaridis-Karplus 溶剂化排斥能及距离相关介电常数静电势（`fa_elec` 平滑截断与 count-pair 1-2/1-3/1-4 权重屏蔽）。
   - 解析力（梯度）严格按链式法则由 $\frac{\partial E}{\partial r_{ij}} \cdot \frac{\mathbf{r}_{ij}}{r_{ij}}$ 累积，再经 Rosetta 内坐标 `AtomTree` 雅可比矩阵（扭矩公式 $\tau = \mathbf{u} \cdot ((\mathbf{r}_a - \mathbf{p}) \times \mathbf{F}_a)$）精确投影至主链/侧链二面角梯度，确保 L-BFGS 下降方向与原版 `MinMover` 一致。
2. **氢键势（`hbond_sr_bb`, `hbond_lr_bb`, `hbond_bb_sc`, `hbond_sc`）**：
   - 严格复现 `talaris2014` SP2/SP3 杂化轨道氢键多维多项式势（距离 $A\text{-}H$、角度 $A\text{-}H\text{-}D$、基角 $B\text{-}A\text{-}H$、$\chi$ 二面角项及环境权重），与原版导数解析式完全一致。
3. **单体与扭转势（`fa_dun`, `rama`, `p_aa_pp`, `omega`, `pro_close`, `fa_intra_rep`, `yhh_planarity`, `dslf_fa13`, `ref`）**：
   - 将 Dunbrack 2010 旋转异构体概率/方差三次样条表、Ramachandran 双三次插值表、`p_aa_pp` 查表与脯氨酸闭环势（**对 `N440P / N481P / N501P / F486P` 四个脯氨酸几何敏感位点尤为关键！**）原样常驻设备只读内存，保证能量与一阶导数与 Rosetta `2026.29` 单点偏差 `< 1e-5 REU`。
4. **CA 谐波距离约束（`atom_pair_constraint`）**：
   - 按 `AddConstraintsToCurrentConformationMover` 精确生成所有距离 `<= 9.0 Å` 的 CA-CA 初始参考距离对（`coord_dev = 0.5, bound_width = 0.0`），在最小化期间以权重 `1.0` 叠加，并在 `ClearConstraintsMover` 阶段清除。

#### 3.2.2 缓存代次与导数有效性管理

Backrub MC（35,000 步）每次仅扰动极少数残基（1～3 个残基的主链或 1 个残基的侧链），若全蛋白重算代价过高。本设计引入**细粒度残基脏标记 + 缓存代次（Cache Generation）与导数有效性控制**：

- 每条轨迹在 NPU 设备内存中维护全蛋白残基坐标、邻居残基列表（基于 $C_\beta$ 缓冲半径并按残基位移阈值自动重建，绝不裁剪真实交互对）以及成对残基能量缓存矩阵 `E_pair[R_i, R_j]`。
- 当提案仅修改残基集合 $S_{\text{dirty}}$（$|S_{\text{dirty}}| \in [1, 3]$）时，仅重算与 $S_{\text{dirty}}$ 邻接的残基对能量差 $\Delta E = \sum_{u \in S_{\text{dirty}}, v \in \mathcal{N}(u)} (E'_{uv} - E_{uv})$，复杂度从 $O(N_{\text{res}}^2)$ 降至 $O(|S_{\text{dirty}}| \cdot \bar{d})$（约 30～60 对残基），同时与完整评分保持数学逐项精确等价！
- 提案被接受时递增残基坐标版本号并更新缓存表，同时将全蛋白导数缓存置为失效（`deriv_valid = false`）；提案被拒绝时零拷贝回滚少量修改残基坐标，避免整蛋白拷贝。

#### 3.2.3 跨轨迹并行批处理与异步异构流水

```mermaid
flowchart TD
    A["run_flexddg_npu.py (24核CPU taskset -c 0-23)"] --> B["输入校验：CSV/PDB/XML/wt_aa/icode/move-chain"]
    B --> C["一次性加载 PDB、talaris2014 参数表与 950PR NPU 引擎"]
    C --> D["构建 50 突变 × 35 轨迹 = 1,750 轨迹任务队列（带确定性 Philox Seed）"]
    D --> E["阶段 1：初始约束 L-BFGS 最小化（NPU 批量能量+梯度）"]
    E --> F["阶段 2：NPU 常驻批量 Backrub/Sidechain MC（35,000 步 × B 并发轨迹）"]
    F --> G["阶段 3：WT Repack & MUT Mutate Packing（NPU 批量 2-body IG + 6-state MultiCoolAnnealer）"]
    G --> H["阶段 4：WT & MUT 全蛋白约束 L-BFGS 最小化（NPU 批量能量+解析梯度）"]
    H --> I["阶段 5：四态 InterfaceDdG 精确打分（bound/unbound × wt/mut）"]
    I --> J["24 核汇总 7 分子间项 + ddG_residual 自检 + ZEMu GAM 重加权"]
    J --> K["落盘 22 列 results.csv 与 run_summary.json"]
```

### 3.3 工程目录与模块划分

按任务书 §5 目录规范组织：

```text
rosetta_flex_ddg/
├── README.md                              # 环境依赖、编译与一键复现步骤
├── build.sh                               # Ascend C/C++ 原生扩展与 NPU 算子一键编译
├── CMakeLists.txt
├── env/
│   └── setup_env.sh                       # CANN 9.0+ 与 Python 依赖激活脚本
├── pipeline/
│   ├── run_flexddg_npu.py                 # 统一 CLI 入口（严格对齐 §2.3/§2.4）
│   ├── validator.py                       # 输入 CSV/PDB/wt_aa/icode/CPU 核数强校验
│   ├── rosetta_bridge.py                  # Rosetta 2026.29 参数/拓扑/旋转异构体库导出器
│   ├── scheduler.py                       # 24 核 CPU 异步微批调度与跨突变负载均衡
│   └── aggregator.py                      # 四态双差、7 分子间项、残差校验与 ZEMu GAM 汇总
├── kernels/
│   ├── talaris2014_tables.h               # 力场常量、样条与多维多项式参数结构
│   ├── talaris2014_energy_kernel.cpp      # Ascend 950PR 批量非键/氢键/单体能量算子
│   ├── talaris2014_grad_kernel.cpp        # Ascend 950PR 批量解析梯度与 AtomTree 扭矩投影算子
│   ├── backrub_mc_kernel.cpp              # Ascend 950PR 常驻批量 Backrub/Sidechain MC 引擎
│   ├── rotamer_ig_kernel.cpp              # Ascend 950PR 批量旋转异构体交互图构建算子
│   ├── lbfgs_batch_engine.cpp             # C++/NPU 协同 lbfgs_armijo_nonmonotone 引擎
│   └── host_runtime.cpp                   # NPU 内存池、多流异步执行与 Python pybind11 接口
└── tests/
    ├── test_energy_parity.py              # 与 Rosetta 2026.29 单点能量/梯度逐项对拍测试
    ├── test_cli_negative.py               # 缺列/wt_aa 不匹配/cpu-cores>24/nstruct<=0 等负向测试
    └── run_e2e_bd623.sh                   # taskset -c 0-23 一键端到端运行 + verify_bd623.py
```

#### 3.3.1 Host 24 核 CPU 调度设计

1. **严格 24 核绑定**：入口检查 `cpu_cores <= 24` 且通过 `os.sched_getaffinity` 与 `OMP_NUM_THREADS`/`OPENBLAS_NUM_THREADS` 强制锁核，绝不在后台派生超核线程。
2. **细粒度任务池（轨迹级而非突变级）**：由于 50 个突变中各界面位点的 `neighbor_shell` 残基数与旋转异构体数存在 ±15% 差异，以**单条轨迹（1,750 个独立任务）**为调度粒度，按预估工作量降序（LPT 调度）喂入 NPU 微批队列，彻底消除末尾长尾拖慢。
3. **零磁盘 `.db3` 瓶颈**：原版基线每条轨迹创建独立 SQLite `ddG.db3` 与 `struct.db3`（累计近 3 GB 碎片随机写）；加速引擎在内存中精确维护 4 态（`bound_wt`, `unbound_wt`, `bound_mut`, `unbound_mut`）全部能量项与残差校验，仅在最终落盘 22 列 `results.csv` 与 `run_summary.json`（可选开启 `--dump-debug-db` 用于抽检对拍）。

#### 3.3.2 Ascend 950PR Kernel 侧设计

1. **数据布局（SoA 批对齐）**：对并发的 $B$ 条轨迹采用 `[B, N_atoms]` 的 SoA 坐标阵列 `(x, y, z)` 与按 32 字节对齐的原子属性索引，使 Ascend 950PR 的 SIMT / SIMD-RegBase 向量通道对同一残基对跨 $B$ 条轨迹实现 100% 合并访存与零分支发散。
2. **双流重叠（Compute / Dispatch Overlap）**：将 1,750 条轨迹划分为两组双缓冲微批（Stream 0 执行当前 $B$ 条轨迹的 NPU Backrub MC / L-BFGS，Stream 1 与 24 核 CPU 并行准备下一批 Packing/四态汇总），使 950PR AI Core 利用率长期维持高位。
3. **Counter-based 并行 RNG（Philox4x32）**：为每条轨迹的每一步确定性派生独立随机流 `key = (seed, mut_id, traj_id)`、`counter = (stage_id, step_id)`，既消除并发竞态、保证跨运行可复现与统计独立性，又满足验收方更换内部固定种子集复测的要求。

### 3.4 内存规划与安全边界

1. **Ascend 950PR 显存预算（112 GB / 128 GB HBM 充裕）**：
   - 共享只读力场样条表与 Dunbrack 库：约 `~120 MB`；
   - $B = 256$ 条并发轨迹的全蛋白坐标、邻居表、能量缓存矩阵（$420 \times 420 \times 4\text{ B} \approx 705\text{ KB/轨}$）、梯度与 L-BFGS 历史缓冲：约 `~1.8 GB`；
   - 批量旋转异构体 2-body 交互图临时池：按需复用固定显存池（约 `~2–4 GB`）。
   - 总 HBM 峰值控制在 `< 8 GB`，杜绝 OOM 与频繁 `aclrtMalloc`/`aclrtFree` 碎片开销。
2. **UB（248 KB/核）规划**：每个 AI Core 仅缓存当前处理残基对的原子坐标、力场参数切片与局部累加缓冲（单核占用 ≤ 180 KB），绝不溢出片上存储。

### 3.5 精度与统计等价性保障策略

1. **数值计算精度域**：
   - 坐标变换（Backrub 刚体旋转、内坐标键长/键角重建）、L-BFGS 步长线搜索及全蛋白能量归约核心均采用 **FP64（或双字补偿 FP32）** 维持数值稳定，防止 35,000 步刚体旋转产生累计几何漂移或 L-BFGS 线搜索提前停滞。
   - 非键对能量求和中对高频项保留充足尾数精度，保证单构象与 Rosetta `2026.29` 的各能量项绝对误差 `< 1e-4 REU`、解析梯度相对误差 `< 1e-4`。
2. **逐阶段与原版 Rosetta `2026.29` 强对拍门禁**（进入全量 50 突变跑测前的必过测试）：
   - **Gate 1（能量对拍）**：随机抽取 100 个 WT/MUT/Backrub 中间构象，核对 `talaris2014` 全部 18+ 能量项（特别是 7 个分子间项与 `pro_close`）与 PyRosetta `2026.29` 偏差 `< 1e-4 REU`。
   - **Gate 2（梯度与 L-BFGS 对拍）**：核对解析梯度与有限差分/PyRosetta `dfunc` 一致，且相同起点运行 `MinMover` 收敛后总能量差 `< 1e-2 REU`。
   - **Gate 3（残差守恒自检）**：四态相减后检查 `abs(ddG_residual) <= 0.01`（理论接近 `0.000`），实时拦截任何单链项未抵消或四态顺序错位缺陷。
   - **Gate 4（多种子统计稳定性）**：使用至少 3 组不同 `--seed` 运行代表性大/小效应突变子集，确认统计分布稳定无系统偏移。

### 3.6 硬件资源使用

| 硬件资源 | 使用方式 | 瓶颈与优化重点 |
| --- | --- | --- |
| 24 核 CPU（`taskset -c 0-23`） | 拓扑与参数初始化、轨迹微批调度、MultiCoolAnnealer/L-BFGS 协调、结果汇总与校验 | 严防超核；消除 Python GIL 与 SQLite 磁盘 I/O 瓶颈，核心调度逻辑 C++ 化 |
| Ascend 950PR AI Core（28/32 核） | 批量 `talaris2014` 能量与解析梯度、常驻批量 Backrub MC、旋转异构体 2-body 交互图 | 通过跨轨迹批处理（$B = 128 \sim 256$）把单轨迹串行 MC/L-BFGS 转化为高吞吐并行算力 |
| 950PR HBM & UB（248 KB） | 驻留力场只读表、SoA 坐标阵列与分块邻居能量缓存 | 细粒度脏残基增量更新 + SoA 合并访存，消除 Host-Device 往返延迟 |

## 四、可维可测分析

### 4.1 测试环境与基准

| 项目 | 计划配置 |
| --- | --- |
| 目标硬件 | 24 核 CPU（`taskset -c 0-23` 或容器 `--cpuset-cpus=0-23`）+ 单卡 Ascend 950PR |
| CANN 版本 | CANN 9.0.0 及以上，配套对应驱动固件 |
| 参考基线 | 开源 Rosetta `2026.29`（`80a0635615`）+ `flex_ddG_tutorial` `ddG-backrub.xml`，48 核实测 `test_cases/bd623_reference.csv` |
| 自动化验收脚本 | `python3 test_cases/verify_bd623.py --pred results.csv --ref test_cases/bd623_reference.csv --summary run_summary.json --json-out verify_report.json` |

### 4.2 精度验收（分层统计标准）

依据任务书 §3.2 与 `verify_bd623.py` 正式判据：

| 验收组别 | 样本筛选（BD-623） | 误差指标 | 正式通过判据 |
| --- | --- | --- | --- |
| **大效应样本** | $|\overline{\Delta\Delta G}_{\text{ref}, i}| > 1.0\text{ REU}$（共 **15** 个） | 相对误差 $\text{rel\_err}_i = \frac{|\overline{\Delta\Delta G}_i - \overline{\Delta\Delta G}_{\text{ref}, i}|}{|\overline{\Delta\Delta G}_{\text{ref}, i}|}$ | **中位数** $\text{median}(\text{rel\_err}) < 5\%$（`< 0.05`） |
| **小效应样本** | $|\overline{\Delta\Delta G}_{\text{ref}, i}| \le 1.0\text{ REU}$（共 **35** 个） | 归一化偏差 $\sigma_i = \frac{|\overline{\Delta\Delta G}_i - \overline{\Delta\Delta G}_{\text{ref}, i}|}{\text{std}_{\text{ref}, i}}$ | **全部 35 个**满足 $|\overline{\Delta\Delta G}_i - \overline{\Delta\Delta G}_{\text{ref}, i}| < 1.0 \cdot \text{std}_{\text{ref}, i}$（即 $\max(\sigma) < 1.0$） |
| **完整性与自洽性** | 全部 **50** 个突变 | 字段、轨迹数、步数、残差、有限性 | 50/50 齐全；精确 22 列；`nstruct_done == 35`；`backrub_trials == 35000`；`ddG_all` 含 35 个有限值；`abs(ddG_residual) <= 0.01`；无 NaN/Inf |

同时监控全 50 突变的 Pearson 相关系数 $r$、中位 $\sigma$ 与最大 $\sigma$，排查是否存在系统性偏移。

### 4.3 性能目标

以下为任务书 §3.3 规定的基线数据与正式验收门槛，**并非当前实测结果**：

| 对比项 | 硬件配置 | 评测规模 | 端到端墙钟耗时 | 加速比 |
| --- | --- | --- | ---: | ---: |
| 开源 CPU 基线 | 2×Xeon Platinum 8360Y（48 核满载） | BD-623 50 突变 × 35 轨迹 × 35,000 步（742.05 CPU·h） | `55,653.4 s`（15.46 h / 927.6 min） | 1.0× |
| **本方案验收门槛** | **24 核 CPU（`taskset -c 0-23`）+ 单卡 Ascend 950PR** | BD-623 完整 50 突变端到端（含解析、参数导出、加载、计算、落盘） | **`<= 5,565.3 s`**（≤ 92.8 min / ≤ 1.55 h） | **≥ 10.0×** |

### 4.4 功能用例设计

| 测试类别 | 覆盖点 |
| --- | --- |
| 正向全量集 | `bd623_mutations.csv` 全部 50 个抗原侧单点突变（15 大效应 + 35 小效应 + 4 个脯氨酸几何敏感位点 `N440P/N481P/N501P/F486P`） |
| 物理分量对拍 | 单构象 `talaris2014` 全能量项、7 分子间项、ZEMu GAM 公式与解析梯度逐项对拍 Rosetta `2026.29` |
| 多种子复测 | 使用 `--seed` 切换至少 3 组种子跑测抽样突变集，验证统计稳定性与零硬编码 |
| 负向与边界用例 | 缺失 PDB、缺失 CSV 必选列、`wt_aa` 与 PDB 残基不一致、`icode` 插入码不匹配、非法 `--move-chain`、`--cpu-cores > 24`、`--nstruct <= 0`、`--trials <= 0`，确认全部明确报错返回非零退出码 |

### 4.5 调试与定位能力

- `run_summary.json` 除必选元信息外，同时记录分阶段耗时拆分（初始化与参数导出、初始最小化、Backrub MC、WT/MUT Packing、WT/MUT 最小化、四态汇总落盘），便于结合 `msprof` 精准定位瓶颈。
- 提供单轨迹调试导出模式，支持将指定突变单条轨迹与原版 PyRosetta 逐步能量曲线对齐排障；正常验收运行默认关闭大文件落盘，不向 Git 仓提交 `.db3` 文件。

### 4.6 兼容性与维护性

1. 命令行接口与 `baseline/06b_ddG_flex_antigen.py` 保持参数语义一一对应，输出 CSV 22 列与 `verify_bd623.py` 100% 兼容。
2. 力场参数表与协议解析通过独立数据驱动层接入，便于后续扩展至其他抗体-抗原复合物或突变清单，不针对 `BD-623` 硬编码任何位点参数。

## 五、交付件与计划

| 阶段 | 交付内容 | 完成标准 |
| --- | --- | --- |
| 设计阶段 | 本设计文档与设计文档 PR | 社区评审通过并合入 `cann-ops-competitions` |
| 阶段 1：物理核对拍 | `talaris2014` 能量与解析梯度 NPU 算子 + 单元测试 | 全部能量项与 Rosetta `2026.29` 偏差 `< 1e-4 REU`，梯度通过有限差分校验 |
| 阶段 2：端到端闭环 | Backrub MC、Rotamer IG/MultiCoolAnnealer、L-BFGS 与 24 核调度全链路打通 | 单突变 35 轨迹端到端运行无错，`|ddG_residual| <= 0.01` |
| 阶段 3：全量验收与调优 | 跨轨迹批处理优化、双流异步重叠与全量 BD-623 50 突变自验 | `verify_bd623.py` 全项 PASS（大效应 `< 5%`、小效应全 `< 1.0σ`、墙钟 `<= 5,565.3 s`） |
| 阶段 4：交付与合入 | `task_submission/` 自测报告日志、`rosetta_flex_ddg/` 源码与主仓 PR | 通过社区验收并合入目标开源仓 |

## 六、风险与应对

| 风险 | 影响 | 应对措施 |
| --- | --- | --- |
| 脯氨酸突变（`N440P/N481P/N501P/F486P`）涉及闭环几何约束 `pro_close` | 若简化环约束会导致该 4 个位点系统性偏移或最小化发散 | 严格复现 Rosetta `2026.29` `pro_close` 虚拟原子几何势与解析导数，在 Gate 1 专项对拍脯氨酸位点 |
| Backrub 35,000 步频繁 Host-Device 同步拖垮吞吐 | 1,750 条轨迹若每步同步 Host，通信延迟将远超 5,565 s | 将 Backrub/Sidechain MC 完整常驻 NPU 执行，以 $B = 128 \sim 256$ 批并发跑完 35,000 步仅同步极少数检查点/终态 |
| FP32 连续刚体旋转或 L-BFGS 线搜索引入数值漂移 | 影响能量守恒或小效应组 35/35 全 `< 1.0σ` 过线率 | 刚体旋转、坐标累加与 L-BFGS 线搜索采用 FP64（或双字补偿精度），严格通过单点与长程漂移单测 |
| 4 个阶段间轨迹收敛步数差异导致 24 核/NPU 尾部长尾空转 | 端到端墙钟被最慢 L-BFGS 轨迹拖长 | 采用动态紧凑微批（Active Compaction）：已收敛轨迹立即出队并补入待执行轨迹，保持 NPU 满载 |
| 后台隐式派生超额 CPU 线程违反 24 核约束 | 验收核查 `taskset -c 0-23` / cpuset 合规性不通过 | 启动时统一锁定线程池上限与底层库线程数，并在 `run_summary.json` 如实记录核数绑定证据 |

## 七、评审检查项

- [ ] 严格遵守三条红线：完整 `talaris2014` 力场、不降低 `35 × 35,000` 与 `cb8 / 5000 iter / 1.0` 预算、无算法近似或结构/搜索空间裁剪。
- [ ] 命令行参数与 `results.csv` 22 列、`run_summary.json` 必选字段 100% 对齐任务书 §2.3/§2.4 及 `verify_bd623.py`。
- [ ] 明确 24 核 CPU 严格限核机制（`taskset -c 0-23`）与端到端全墙钟计时边界（含初始化/参数导出/加载/计算/落盘）。
- [ ] 使用 `--seed` 驱动统计等价并行 RNG，无硬编码种子、无离群轨迹剔除或重采。
- [ ] 设计覆盖 4 个脯氨酸几何敏感位点（`pro_close`）、`icode` 插入码定位、残差守恒检查及全部负向输入用例。
- [ ] 目标性能门槛（`<= 5,565.3 s` / `>= 10.0x`）与实测结果明确区分，不向仓库提交 `.db3` 大文件。
