# Rosetta Flex ddG 端到端异构加速（24核CPU + Ascend 950PR）技术设计方案

| 项目 | 说明 |
| --- | --- |
| 对应社区任务 | 11月社区任务-生命科学flexddg ΔΔG 计算加速（24核CPU+950） |
| 贡献者目录 | `m0_64481238` |
| 合入目标仓 | `cann/bio-ops-molecule`（`rosetta_flex_ddg/` 模块） |
| 运行硬件规格 | 主机固定 24 核 CPU（`taskset -c 0-23`）+ 单卡 Ascend 950PR（`DAV_3510` / `arch35`） |
| 软件栈要求 | CANN 9.0.0 及以上、开源 Rosetta `2026.29`（`80a0635615`）协议基线 |
| 当前状态 | 设计评审稿；功能实现、数值对拍及全量 BD-623 实测将在评审通过后开展 |

---

## 一、需求背景（required）

### 1.1 任务来源与交付位置

在抗体亲和力成熟与蛋白-蛋白复合物（PPI）界面工程中，评估单点氨基酸突变对结合自由能的影响（$\Delta\Delta G$）是高价值核心计算环节。2026 年 11 月 CANN 社区任务要求开发者在 **24 核 CPU + 单卡 Ascend 950PR** 上完成开源 Rosetta Flex ddG 协议的端到端异构加速，在严格维持 `talaris2014` 力场与官方协议数学等价的前提下，将 `BD-623` 50 突变全量任务的端到端墙钟耗时压缩至 48 核 CPU 开源基线的 1/10 及以内。

相关参考入口：

- [昇腾社区任务详情页](https://www.hiascend.com/activities/task-center/details/4373d1139dfe4ba7b448a8ef5cc3596b)
- [社区任务讨论区（cann/bio-ops-molecule #1）](https://atomgit.com/cann/bio-ops-molecule/discussions/1)
- [目标开源仓 cann/bio-ops-molecule](https://gitcode.com/cann/bio-ops-molecule)
- [设计文档格式参考 PR #1960](https://gitcode.com/cann/cann-ops-competitions/pull/1960)
- [Rosetta 上游源码仓（2026.29 / 80a0635615）](https://github.com/RosettaCommons/rosetta)
- [Kortemme Lab flex_ddG_tutorial](https://github.com/Kortemme-Lab/flex_ddG_tutorial)

设计文档路径与后续代码落位规划：

```text
设计文档: 04_tasks/01_community-task-2026/tasklist/11-flexddg-ddG-950/m0_64481238/docs/design.md
目标代码: cann/bio-ops-molecule/rosetta_flex_ddg/
```

### 1.2 BD-623 评测基线数据特征分析

针对随任务包发布的 `BD-623.pdb`、`bd623_mutations.csv` 与 48 核实测参考真值 `bd623_reference.csv` 进行前置静态画像，识别本方案必须直面的关键工程约束：

1. **复合物结构规模**：`BD-623.pdb`（源自 PDB `7E7Y`，无 `HETATM`）共含 **3,217 个重原子、420 个氨基酸残基**，其中抗原 `A` 链 189 残基、抗体重链 `H` 链 124 残基、抗体轻链 `L` 链 107 残基；补全氢原子后全原子 Rosetta Pose 规模约 6,500 原子。
2. **计算量分布与瓶颈尺度**：50 个抗原界面单点突变 × 35 条独立轨迹 × 35,000 步 Backrub MC = **1,750 条轨迹、6,125 万次蒙特卡洛采样步**。48 核 CPU（2×Xeon Platinum 8360Y）实测累计耗时 **2,671,363.3 s（742.05 CPU·h）**，单突变核时介于 **50,617.5 s ～ 60,126.7 s**（中位数 `53,019.8 s`，不同位点波动约 ±10%），48 核满载墙钟基线为 **55,653.4 s（15.46 小时）**。
3. **高精度统计约束特征**：
   - **大效应组**（15 个突变，$|\overline{\Delta\Delta G}_{\text{ref}}| > 1.0\text{ REU}$）：强失稳热点集中在 `F486P`（`+8.892 REU`）、`F486G`（`+7.576`）、`F486S`（`+6.795`）、`N487Y`（`+6.091`）、`F486N`（`+5.889`）等界面疏水核心，要求相对误差中位数 `< 5%`。
   - **小效应组**（35 个突变，$|\overline{\Delta\Delta G}_{\text{ref}}| \le 1.0\text{ REU}$）：35 个位点的参考轨迹标准差 $\text{std}_{\text{ref}}$ 分布为 **最小 `0.259 REU`、中位数 `0.465 REU`、最大 `1.474 REU`**（`A:N481P`）。要求 **35/35 全部满足** $|\overline{\Delta\Delta G} - \overline{\Delta\Delta G}_{\text{ref}}| < 1.0 \cdot \text{std}_{\text{ref}}$，意味着任何超过 `0.10 REU` 的系统性力场或梯度偏差都极易在最窄标准差位点触发验收失败。
   - **脯氨酸几何敏感位点**：50 个突变中共涉及 **7 处脯氨酸相关突变**——4 处突变为脯氨酸（`N440P`、`N481P`、`F486P`、`N501P`）以及 3 处由脯氨酸突变（`P479D`、`P479L`、`P479V`）。这些位点直接牵涉 `pro_close` 环闭合约束与 `fa_dun`/`rama` 特殊分支，必须在核函数级严格逐项对齐。

### 1.3 仓库现状与外部基线

- `cann/bio-ops-molecule` 当前已包含 `docs/`、`models/`、`prediction/`、`simulation/` 及 `build.sh`，尚未集成 Flex ddG 模块。
- 任务包 `test_cases/` 提供了只读官方协议 `ddG-backrub.xml`、CPU 基准脚本 `baseline/{06b_ddG_flex_antigen.py, ddG_flex_lib.py, flexddg_lib.py, run_baseline.sh}` 以及自动验收脚本 `verify_bd623.py`，本方案的 CLI 契约与 22 列输出格式将与上述基线工具 100% 对齐。

---

## 二、需求分析（required）

### 2.1 协议等价性与三条红线拆解

| 协议维度 | 官方 `ddG-backrub.xml` 精确要求 | 本方案合规保障 |
| --- | --- | --- |
| **力场红线** | 严格 `talaris2014`（`-corrections::restore_talaris_behavior true`），最小化附加 `atom_pair_constraint = 1.0`、`fa_max_dis = 9.0` | 参数与样条表直接从 Rosetta `2026.29` 数据库只读导出，不删减或近似任何能量项，不切换至 REF2015 |
| **预算红线** | `nstruct = 35`、`backrub_trials = 35000`、`mc_kt = 1.2`、`Neighborhood distance=8.0`（`cb8`）+ `PrimarySequenceNeighborhood(±1)`、`-ex1 -ex2`、`extrachi_cutoff=0`、`UseMultiCoolAnnealer states=6`、`max_iter = 5000`、`tolerance = 1e-6`、`abs_score_convergence_threshold = 1.0` | 所有超参通过 XML 解析与只读配置校验锁定，不在任何分支做步数裁剪、邻域缩水或自由度冻结 |
| **算法红线** | 初始约束 L-BFGS → 35,000 步 Backrub/Sidechain MC → WT Repack + L-BFGS → MUT Mutate + L-BFGS → `InterfaceDdGMover`（`chainstomove=A`）四态打分与 ZEMu GAM 重加权 | 保持全蛋白自由度（`bb=1, chi=1`）与完整 `lbfgs_armijo_nonmonotone` 轨迹，支持 `--seed` 统一控制并行随机流，严禁硬编码种子或剔除离群轨迹 |
| **算力与计时红线** | 主机严格绑定 24 核（`taskset -c 0-23`）+ 单卡 Ascend 950PR，全量端到端 `wall_time_s <= 5,565.3 s`（≥ 10.0×） | 进程亲和性与内部线程池硬锁 ≤ 24 核；端到端计时覆盖启动、解析、参数装载、全部 1,750 轨迹计算及 CSV/JSON 落盘 |

### 2.2 命令行接口与输入/输出契约

端到端入口脚本规划为 `pipeline/run_flexddg_npu.py`，完整兼容任务书 §2.3 参数序列：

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

输入前检与异常防护规则：

1. **突变表与结构强校验**：启动阶段校验 `--selected` 必含 6 列（`pdb_id,chain,pdb_position,icode,wt_aa,mut_aa`）且非空、无重复行；逐行按 `(chain, pdb_position, icode)`（精确区分抗体插入码如 `H100` 与 `H100A`）定位 PDB 残基，确认实际残基单字母码严格等于 `wt_aa`，并校验 `--move-chain` 存在于结构中；任一不符立即拒绝执行并返回非零退出码。
2. **资源与预算防呆**：检查 `--nstruct > 0`、`--trials > 0`、`1 <= --cpu-cores <= 24`、`--device-id >= 0` 且 950PR 卡可用、`--xml` 语法有效、`--work` 可写；若当前进程实际绑定 CPU 核数超过 24 或参数越界则立即中止。
3. **22 列主输出与摘要契约**：
   - `results.csv` 严格按输入突变顺序输出 22 列（含 7 个分子间项 `fa_atr` / `fa_rep` / `fa_sol` / `fa_elec` / `hbond_sc` / `hbond_bb_sc` / `hbond_lr_bb`、`ddG_all(REU)` 35 轨迹分号列表、`ddG_residual(REU)`、ZEMu GAM 均值/标准差、`nstruct_done=35`、`backrub_trials=35000`、`cpu_time(s)`），写入前强断言无 `NaN`/`Inf` 且 `abs(ddG_residual) <= 0.01`。
   - `run_summary.json` 完整记录 `wall_time_s`、`mutations_completed`、`cpu_cores_limit`、`npu_device`、`cann_version`、`seed`、`git_commit`、`command` 及各阶段分项耗时统计。

---

## 三、详细设计（required）

### 3.1 总体异构架构：双平面协同（24核原生控制面 + 950PR 共享内存协处理服务）

与“把整套 Rosetta 重写为单一黑盒脚本”的做法不同，本方案采用 **控制面与计算面解耦的双平面微批协处理架构**：

- **控制与协议面（Host 24 核 CPU，C++ 原生扩展 + Python CLI 封装）**：保留精准的 `ddG-backrub.xml` 状态机、原子拓扑、内坐标 `AtomTree` 与协议逻辑（完全避免分子拓扑、氢原子补全及残基选区出现边缘语义偏差），将 24 核显式划分为 **20 个原生轨迹工作上下文 + 2 个无锁共享内存微批汇聚线程 + 2 个结果汇总/I/O 监控线程**，彻底消除多进程 Python 重复初始化与 1,750 份 SQLite `.db3` 磁盘随机写瓶颈。
- **计算加速面（Ascend 950PR 常驻协处理计算服务）**：通过 POSIX 共享内存环形队列（`shm_open` + `aclrtHostRegister` 锁页零拷贝 DMA）接收来自 20 个 CPU 工作上下文的并发请求，动态聚合成批大小 $B \in [32, 128]$ 的连续张量批次，交由驻留在 Ascend 950PR 上的 **4 个专用计算引擎** 高吞吐执行。

```mermaid
flowchart LR
    subgraph CPU["Host 24核CPU控制面 (taskset -c 0-23)"]
        CLI["run_flexddg_npu.py\n输入校验/锁核/落盘"]
        W["20x 原生轨迹工作上下文\n协议状态机 + AtomTree 拓扑"]
        BATCH["2x 无锁 SHM 微批汇聚器\n动态拼批 B=32..128"]
        AGG["2x 内存四态归约器\n7项双差 + GAM + 残差断言"]
        CLI --> W --> BATCH
        W --> AGG --> CLI
    end

    subgraph SHM["锁页共享内存环形队列 (零拷贝 DMA)"]
        Q1["请求队列 (坐标/脏残基/旋转体批次)"]
        Q2["响应队列 (能量/梯度/接收结果)"]
    end

    subgraph NPU["Ascend 950PR 计算面 (DAV_3510, 248KB UB / 256KB L0C)"]
        VAULT["HBM 只读力场参数库\ntalaris2014 样条/多项式/Dunbrack"]
        E1["引擎1: Verlet 单元列表短程打分核\n(Backrub 35,000步增量打分)"]
        E2["引擎2: 分块旋转体 2-body 交互图核\n(WT Repack / MUT Mutate)"]
        E3["引擎3: 全蛋白能量+解析梯度核\n(L-BFGS dfunc + CA 约束)"]
        E4["引擎4: 多流异步执行调度器\n双流掩盖 H2D/Compute/D2H"]
        VAULT --> E1
        VAULT --> E2
        VAULT --> E3
        E4 --> E1
        E4 --> E2
        E4 --> E3
    end

    BATCH --> Q1 --> E4
    E4 --> Q2 --> BATCH
```

### 3.2 端到端单突变 35 轨迹生命周期时序

```mermaid
sequenceDiagram
    participant C as "24核CPU调度与工作池"
    participant S as "SHM 零拷贝微批队列"
    participant N as "Ascend 950PR 常驻计算引擎"

    C->>C: 一次性校验 50 突变/PDB/XML 并加载 talaris2014 参数库至 950PR HBM
    C->>S: 下发初始全蛋白坐标与 CA 9Å 约束对 (Phase 1 Init MinMover)
    S->>N: 批量执行全蛋白能量与解析梯度 dfunc (lbfgs_armijo_nonmonotone)
    N-->>C: 返回收敛构象 (同突变 35 轨迹共用确定性初始最小化前状态检查点)
    loop "Backrub / Sidechain MC (35,000 trials, 设备侧分窗口批推进)"
        C->>S: 按独立 Threefry-2x64 随机流提交多轨迹提案窗口
        S->>N: 引擎1 执行 Verlet 邻居增量打分 + coord_epoch 缓存更新 + Metropolis 判定
        N-->>C: 仅在窗口末回传接收态坐标与轨迹状态
    end
    C->>S: 提交 WT repack 与 MUT mutate 旋转异构体集合 (-ex1 -ex2, extrachi=0)
    S->>N: 引擎2 并行计算全对 1-body/2-body 交互图能量矩阵
    N-->>C: 返回紧凑 IG 表，24核 C++ 引擎执行 6-state MultiCoolAnnealer
    C->>S: 批量提交 WT 与 MUT 约束最小化迭代 (Phase 4 MinMover, max_iter=5000)
    S->>N: 引擎3 计算全蛋白 420 残基能量与内坐标扭矩梯度
    N-->>C: 返回 WT/MUT 收敛终态构象
    C->>N: 引擎3 同步计算四态能量 (bound_wt / unbound_wt / bound_mut / unbound_mut)
    N-->>C: 返回 7 分子间项与全量能量项，内存完成残差自检与 ZEMu GAM 汇总落盘
```

### 3.3 四大核心加速引擎详细设计

#### 3.3.1 引擎 1：基于空间单元列表与坐标代次的 Backrub MC 增量打分引擎

`BackrubProtocol`（35,000 步/轨迹，占原版总 CPU 耗时 ~60%）的核心痛点在于每步仅微调 `neighbor_shell` 中 1～3 个残基，却要高频执行近距离非键与氢键打分。本方案采用 **多步窗口设备侧批推进 + 数学精确的 Verlet 单元列表**：

1. **零裁剪空间哈希（Conservative-Skin Verlet Pairlist）**：
   - 将 420 残基按质心/原子包围球映射到 3D 网格单元（单元边长 ≥ 最大截断半径 + 安全缓冲皮层 `skin = 1.5 Å`），确保真实交互距离在 `6.0 Å`（及氢键/静电截断）内的所有原子对 **100% 落入候选列表**，不丢失任何一对有效作用。
   - 每步跟踪最大残基位移，仅当累计位移超过 `skin / 2` 时在设备侧自动刷新单元列表，在保持与全对扫描逐项等价的同时把复杂度降至 $O(N_{\text{dirty}})$。
2. **残基对能量缓存与坐标代次（`coord_epoch`）**：
   - 在 950PR HBM 中为每条活跃轨迹维护 $420 \times 420$ 对称残基对能量缓存（FP64 仅占 ~1.4 MB/轨）与长度为 420 的 `coord_epoch[r]` 数组。
   - 提案扰动残基集合 $\Delta R$（1～3 个残基）时，仅对满足 $u \in \Delta R$ 的邻居残基对 $(u, v)$ 在 Ascend 950PR 上调用向量化短程势核函数（`fa_atr`, `fa_rep`, `fa_sol`, `fa_elec`, `hbond_*` 及单体 `fa_dun`/`rama`/`p_aa_pp`/`pro_close`），求得精确能量差 $\Delta E$；若 Metropolis 接收（$u < \exp(-\Delta E / 1.2)$），则原位写回受影响行/列并递增 `coord_epoch`，否则直接丢弃临时坐标零开销回滚。
3. **跨轨迹窗口驻留执行**：
   - 将 35,000 步切分为 35 个 1,000 步窗口（或单窗口连续推进），设备侧借助确定性 `Threefry-2x64`（以 `--seed`、突变编号、轨迹编号与步序号为输入，零锁零竞态）在 950PR 上连续推进数百至数千步，将每条轨迹的 Host-Device 通信次数由 `35,000` 次压缩至 `< 50` 次！

#### 3.3.2 引擎 2：分块旋转异构体交互图（Rotamer IG）矩阵加速引擎

WT `repack` 与 MUT `mutate` 在 `-ex1 -ex2`、`extrachi_cutoff=0` 条件下，对 `neighbor_shell`（约 15～22 个可重排残基）会扩展出数千个候选侧链旋转异构体（Rotamer）。原版 CPU 构造 2-body 交互图需逐对计算任意两相邻残基 $(u, v)$ 的 $R_u \times R_v$ 个旋转体原子对能量，计算规整度极高：

- **规则二维块计算映射至 Ascend 950PR**：将每一对相邻残基 $(u, v)$ 的 $R_u$ 个与 $R_v$ 个旋转体原子坐标按最大重原子数对齐打包为规整张量块，利用 Ascend 950PR（`DAV_3510`）的大容量 **248 KB UB** 与 **SIMD-RegBase / SIMT** 单元，在单次核函数中并行完成所有 $(r_u, r_v)$ 旋转体对之间的 `fa_atr`/`fa_rep`/`fa_sol`/`fa_elec`/`hbond` 能量矩阵填充（对距离远超包围球之和的旋转体对借助粗粒度球体距离跳过，数学等价零损失）。
- **精确 6-state `UseMultiCoolAnnealer`**：生成的紧凑稀疏 2-body 交互图直接留在高速缓存内，由 24 核 C++ 原生退火引擎（或 NPU 并行多链退火）严格按照 `states=6` 的原始冷却曲线执行模拟退火，保证与原版 `PackRotamersMover` 采样分布完全一致。

#### 3.3.3 引擎 3：全蛋白 `talaris2014_cst` 能量与解析内坐标梯度（`dfunc`）引擎

每条轨迹需执行 3 次全蛋白带约束最小化（初始、WT 终态、MUT 终态），均采用 `lbfgs_armijo_nonmonotone`（`chi=1, bb=1, tolerance=1e-6, max_iter=5000, abs_score_convergence_threshold=1.0`）：

1. **批量笛卡尔力与能量计算**：将同一时刻处于 L-BFGS 迭代中的 $B$ 条活跃轨迹（420 残基 × ~6,500 原子）打包为连续批次送入 950PR，在单次融合核函数中并行计算所有非键原子对能量与解析笛卡尔力 $\mathbf{F}_a = -\nabla_{\mathbf{r}_a} E$、氢键解析导数、单体扭转导数（含 `pro_close` 虚拟原子环闭导数）以及 `atom_pair_constraint`（CA 谐波约束 `coord_dev=0.5, max_distance=9.0`）的力项。
2. **精确 `AtomTree` 扭矩归约**：根据 Rosetta 内坐标运动学树，通过自底向上的树形归约将原子力 $\mathbf{F}_a$ 精确累加为各自由度旋转轴上的扭矩 $\tau_k = \hat{\mathbf{u}}_k \cdot \sum_{a \in \text{subtree}(k)} ((\mathbf{r}_a - \mathbf{p}_k) \times \mathbf{F}_a)$，输入严格等价的 `lbfgs_armijo_nonmonotone` 历史更新与非单调 Armijo 线搜索，杜绝梯度近似引发的收敛偏移或线搜索震荡。
3. **动态紧凑批调度（Active Compaction）**：由于不同轨迹 L-BFGS 收敛步数差异较大（数百至数千步），已满足 `abs_score_convergence_threshold=1.0` 或 `tolerance=1e-6` 的轨迹即时移出当前微批并补入队列中待运行的轨迹，避免快轨迹陪跑慢轨迹造成 NPU 算力空转。

#### 3.3.4 引擎 4：无 `.db3` 内存四态归约与 ZEMu GAM 计算

原版脚本在 `InterfaceDdGMover` 中每条轨迹写入 `ddG.db3` 与 `struct.db3` 两套 SQLite 数据库，1,750 条轨迹产生数千次磁盘同步与近 3 GB 随机 I/O。本方案在内存中严格复现 `BATCH_ORDER = (bound_wt, unbound_wt, bound_mut, unbound_mut)` 四态计算（将 `A` 链沿界面法向刚体移开构造解离态并调用同一精确 `talaris2014` 评分引擎），直接按公式计算：

$$
\Delta\Delta G_{\text{raw}} = \sum_{t \neq \text{total\_score}} \big(E_{\text{bound,mut}}^{(t)} + E_{\text{unbound,wt}}^{(t)} - E_{\text{bound,wt}}^{(t)} - E_{\text{unbound,mut}}^{(t)}\big)
$$

$$
\text{ddG\_residual} = \Delta\Delta G_{\text{raw}} - \sum_{t \in \mathcal{T}_7} \Delta\Delta G^{(t)}
$$

并按官方 `flexddg_lib.py` 中精确标定的 7 组 `(a, b)` 系数逐项计算 ZEMu GAM 重加权均值与样本标准差（`ddof=1`）：

| 分子间能量项 | `fa_atr` | `fa_rep` | `fa_sol` | `fa_elec` | `hbond_sc` | `hbond_bb_sc` | `hbond_lr_bb` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 系数 $a$ | `2.313` | `1.659` | `6.940` | `0.697` | `1.902` | `0.063` | `2.738` |
| 系数 $b$ | `-1.649` | `-0.836` | `-6.722` | `-0.122` | `-1.999` | `0.452` | `-1.179` |

### 3.4 仓库代码组织规划

严格遵循任务书 §5 目录规范，在目标仓 `cann/bio-ops-molecule` 下组织 `rosetta_flex_ddg/`：

```text
rosetta_flex_ddg/
├── README.md                              # 软硬件依赖、构建步骤、24核+950PR一键复现命令
├── build.sh                               # CMake + Ascend C + C++ 原生扩展一键编译脚本
├── CMakeLists.txt
├── env/
│   └── activate_cann_flexddg.sh           # CANN 9.0+ 与运行时库环境变量激活脚本
├── pipeline/
│   ├── run_flexddg_npu.py                 # 端到端统一 CLI 入口（§2.3/§2.4 完全对齐）
│   ├── input_guard.py                     # CSV/PDB/wt_aa/icode/move-chain/24核亲和性校验
│   ├── npu_daemon_ctl.py                  # Ascend 950PR 常驻计算服务生命周期与健康管理
│   └── gam_exporter.py                    # 22 列 results.csv、残差校验与 run_summary.json 输出
├── kernels/
│   ├── rosetta_native/
│   │   ├── forcefield_vault.h             # Rosetta 2026.29 talaris2014 精确参数/样条导出结构
│   │   ├── flex_worker.cpp                # 20x 轨迹原生协议状态机、AtomTree 运动学与 MultiCoolAnnealer
│   │   └── lbfgs_driver.cpp               # 严格等价 lbfgs_armijo_nonmonotone 线搜索与紧凑批协调
│   ├── npu_service/
│   │   └── shm_ring_server.cpp            # 锁页 POSIX SHM 环形队列、动态微批汇聚与双流调度
│   └── ascendc/
│       ├── pair_energy_verlet.cpp         # 引擎1：Verlet 单元列表与增量短程/氢键打分核
│       ├── rotamer_twobody_tiled.cpp      # 引擎2：分块旋转体 2-body 交互图计算核
│       └── full_pose_dfunc.cpp            # 引擎3：全蛋白 420 残基能量、解析力与 CA 约束梯度核
└── tests/
    ├── tier0_term_parity.py               # Tier-0：逐能量项/梯度与 Rosetta 2026.29 数值对拍（含 7 脯氨酸位点）
    ├── tier1_smoke_multiseed.py           # Tier-1：代表性大/小效应突变多种子统计稳定性测试
    ├── test_negative_cli.py               # 异常与负向输入覆盖（缺文件/错wt_aa/超24核/nstruct<=0等）
    └── tier2_bd623_e2e.sh                 # Tier-2：taskset -c 0-23 全量 BD-623 自验与 verify_bd623.py
```

### 3.5 硬件资源预算与数值精度设计

| 资源维度 | 配置与占用规划 | 精度与性能保障要点 |
| --- | --- | --- |
| **Host 24 核 CPU** | `taskset -c 0-23` 绑定；20 轨迹工作上下文 + 2 SHM 汇聚线程 + 2 汇总线程 | 强制设置 `OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1` 严防隐式超核派生 |
| **Ascend 950PR AI Core** | 动态微批 $B = 32 \sim 128$ 并发轨迹，双 ACL Stream 重叠 H2D/Compute/D2H | 将单轨迹强串行 MC 与 L-BFGS 转化为跨轨迹高并行批计算 |
| **950PR 片上 UB（248 KB）** | 单核工作集严格 ≤ 192 KB（残基对原子坐标切片 + 查表系数 + 局部累加器） | 通过 `PlatformAscendC` 动态查询，杜绝 UB 溢出与硬编码 |
| **950PR HBM（112/128 GB）** | 只读力场样条库 ~120 MB + 128 轨迹状态与残基对缓存 ~1.2 GB + IG 复用池 ~3 GB（峰值 < 6 GB） | 启动时一次性预分配显存池，全程零运行期动态碎片分配 |
| **数值计算精度域** | 刚体旋转、内坐标更新、全蛋白总能量归约与 L-BFGS 线搜索保持 **FP64**；短程原子对求和保持 FP64 或双精度补偿累加 | 控制单点 `talaris2014` 误差 `< 1e-5 REU`，确保 35 个小效应位点（最小 $\text{std}_{\text{ref}} = 0.259\text{ REU}$）无系统漂移 |

---

## 四、可维可测分析

### 4.1 三级渐进验收测试体系

为降低大型异构科学计算项目的调试与排障成本，设计三级门禁递进验证流程：

| 验证层级 | 验证目标 | 执行规模与工具 | 通过门禁 |
| --- | --- | --- | --- |
| **Tier 0：物理核数值对拍** | 验证 NPU 能量/梯度核函数与 Rosetta `2026.29` 数学逐项等价 | 抽取 WT/Backrub/MUT 100 帧构象 + 全部 7 处脯氨酸相关突变（`N440P/N481P/F486P/N501P/P479D/L/V`） | 全 18+ 能量项误差 `< 1e-4 REU`；解析梯度与中心有限差分相对误差 `< 1e-4`；Verlet 列表与全对扫描零漏对 |
| **Tier 1：负向边界与多种子冒烟** | 验证 CLI 健壮性、随机种子独立性与阶段性能 | `test_negative_cli.py`（全部负向用例）+ 5 个代表突变（2 大效应 + 3 小效应）× 3 组不同 `--seed` | 负向用例 100% 返回非零并明确报错；多种子结果无系统偏置；单轨迹墙钟折算满足 ≥ 12× 加速预期 |
| **Tier 2：全量 BD-623 正式验收** | 24 核 + 950PR 全量 50 突变端到端精度与墙钟验收 | `taskset -c 0-23` 运行完整 50 突变并执行官方 `test_cases/verify_bd623.py` | `verify_bd623.py` 返回退出码 `0`（完整性 + 分层精度 + 性能全部 `PASS`） |

### 4.2 精度与性能验收标准（设计目标，非当前实测结果）

| 验收维度 | 指标定义 | 官方验收门槛 |
| --- | --- | --- |
| **完整性与格式** | 覆盖全部 50 突变、严格 22 列、有限值、`nstruct_done`、`backrub_trials`、残差 | `50/50` 齐全；`nstruct_done == 35`；`backrub_trials == 35000`；`ddG_all` 含 35 有限值；`abs(ddG_residual) <= 0.01`；无 `NaN`/`Inf` |
| **大效应精度组** | 15 个 $|\overline{\Delta\Delta G}_{\text{ref}}| > 1.0\text{ REU}$ 突变相对误差中位数 | $\text{median}(\text{rel\_err}) < 5\%$（`< 0.05`） |
| **小效应精度组** | 35 个 $|\overline{\Delta\Delta G}_{\text{ref}}| \le 1.0\text{ REU}$ 突变归一化偏差 $\sigma_i = |\Delta\overline{\Delta\Delta G}_i| / \text{std}_{\text{ref}, i}$ | **35/35 全部**满足 $\sigma_i < 1.0$（$\max(\sigma) < 1.0$） |
| **端到端性能** | 24 核 CPU（`taskset -c 0-23`）+ 单卡 Ascend 950PR 完整墙钟 `wall_time_s`（含解析、导出、加载、计算与落盘） | **`wall_time_s <= 5,565.3 s`**（相对 48 核基线 `55,653.4 s` 加速比 **≥ 10.0×**） |

### 4.3 性能预算拆解与可观测性

- 在 `run_summary.json` 中内置 6 段端到端计时探针：`init_and_export_s`、`phase1_init_min_s`、`phase2_backrub_mc_s`、`phase3_pack_ig_s`、`phase4_post_min_s`、`phase5_four_state_io_s`，配合 Ascend `msprof` 采集设备核函数利用率与 SHM 队列排队延迟，实现毫秒级瓶颈定位。
- 预估时间预算分配（目标总墙钟 `< 4,500 s`，较 `5,565.3 s` 留有 > 1,000 s 裕量）：
  - 一次性加载与参数装载：`< 30 s`；
  - 初始约束最小化（50 突变）：`< 120 s`；
  - Backrub/Sidechain MC（1,750 轨 × 35,000 步，950PR 批并发）：`~2,000 – 2,600 s`；
  - WT/MUT Packing（950PR 2-body IG + 24 核 MultiCoolAnnealer）：`~400 – 600 s`；
  - WT/MUT 全蛋白约束 L-BFGS + 四态内存汇总落盘：`~900 – 1,200 s`。

### 4.4 风险矩阵与缓解策略

| 风险项 | 潜在后果 | 针对性缓解措施 |
| --- | --- | --- |
| 脯氨酸 `pro_close` 或 `fa_dun` 样条导数边界存在细微差异 | 导致 `F486P`/`N481P` 等 7 处脯氨酸相关位点能量或 L-BFGS 轨迹偏移 | Tier 0 专门纳入全部 7 处脯氨酸突变，与 Rosetta `2026.29` 逐项能量与有限差分梯度双校验至 `< 1e-4` |
| 35 个小效应位点中最小 `std_ref` 仅 `0.259 REU` | 微小系统误差或随机流相关性会导致个别位点 $\sigma_i \ge 1.0$ 直接判 FAIL | 严禁任何公式简化，核心归约与坐标旋转保持 FP64，使用独立无碰撞 `Threefry-2x64` 并行 RNG 并在 Tier 1 多组种子复测 |
| 20 个工作线程向 NPU 高频提交小粒度单步请求引发 IPC 抖动 | Host-Device 同步开销吞噬 NPU 计算加速收益 | Backrub MC 采用设备侧多步窗口驻留推进（单次请求覆盖数百～千步），并利用双流微批汇聚把 NPU 吞吐拉满 |
| 局部长尾突变（如耗时最长的 `Y369C` 类高邻域密度位点）拖慢收尾 | 末尾仅剩少数轨迹运行导致 950PR 算力闲置 | 以单条轨迹为最小粒度并按 `neighbor_shell` 残基数降序（LPT）入队，结合 L-BFGS 紧凑批调度消除长尾 |
| 临时工作目录残余 `.db3` 大文件或绝对路径误入仓库 | 违反任务书 §5/§7 交付规范 | 内存直算默认不落盘 `.db3`，`.gitignore` 屏蔽临时目录，交付前执行洁净仓库扫描 |

### 4.5 里程碑与交付清单

1. **阶段 1（设计锁定）**：完成本设计文档评审并合入 `cann/cann-ops-competitions`。
2. **阶段 2（Tier 0 物理核闭环）**：实现 `forcefield_vault`、950PR 能量/梯度核与 Verlet 增量打分引擎，通过 Rosetta `2026.29` 逐项精度与梯度对拍。
3. **阶段 3（全协议端到端打通）**：集成 24 核 SHM 微批服务、2-body IG 加速核与内存四态 GAM 汇总，通过 Tier 1 负向与多种子冒烟测试。
4. **阶段 4（BD-623 全量调优与交付）**：在 `taskset -c 0-23` + Ascend 950PR 上跑通全量 50 突变并通过 `verify_bd623.py` 验收，整理 `task_submission/` 报告日志并向 `cann/bio-ops-molecule` 提交代码 PR。
