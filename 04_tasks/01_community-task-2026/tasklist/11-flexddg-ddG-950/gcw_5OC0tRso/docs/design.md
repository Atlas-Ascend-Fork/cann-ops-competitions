# 需求背景（required）

## 需求来源

本设计对应昇腾 CANN 社区任务 `4373d1139dfe4ba7b448a8ef5cc3596b`（生命科学方向：Rosetta Flex ddG $\Delta\Delta G$ 计算加速，固定 24 核 CPU + 单卡 Ascend 950PR）。基准输入资产来自任务测试包：开源 Rosetta（参考版本 `2026.29`，commit `80a0635615`）、Kortemme 实验室协议文件 `ddG-backrub.xml`、抗体-抗原复合物晶体结构 `BD-623.pdb`（源自 PDB `7E7Y`，含 420 个标准氨基酸残基，3,217 条重原子 `ATOM` 记录，0 条 `HETATM` 记录）、50 个抗原链 `A` 单点突变清单 `bd623_mutations.csv`、48 核 Xeon Platinum 8360Y 参考真值表 `bd623_reference.csv` 以及自动评测脚本 `verify_bd623.py`。

当前工程状态：算子与异构调度代码已在目标硬件（`2 × AMD EPYC 9575F` 严格绑核 `0-23` + 单卡 `Ascend950PR V100`，驱动 `25.7.rc1.10`，`CANN 9.2.1`）完成开发与全量 50 突变端到端实测，`verify_bd623.py` 退出码为 `0`。

## 背景介绍

### Flex ddG 协议流程与耗时分布

Flex ddG 通过主链局部 Backrub 蒙特卡洛采样与野生型/突变型侧链重打包、能量最小化评估界面单点突变引起的结合自由能双差 $\Delta\Delta G$。`BD-623` 评测集包含 50 个抗原侧突变，每个突变独立运行 `nstruct = 35` 条轨迹（整批共 `1,750` 条轨迹），每条轨迹执行 `backrub_trials = 35,000` 步采样（累计 `6.125 × 10^7` 步蒙特卡洛迭代）与两轮全蛋白 `2,053` 自由度拟牛顿最小化。在 48 核 CPU 标杆环境中，整批累计消耗 `2,671,363.3` CPU 秒（`742.05` CPU 小时），48 进程满载并行墙钟耗时为 `55,653.4 s`（`15.46` 小时）。

在目标机单物理核上对全氢化后的 `BD-623`（`6,315` 个原子）位点 `A:Y369C` 逐阶段剖析原版协议耗时，分布如下：

| 协议阶段 | 对应 `ddG-backrub.xml` 组件 | 单轨迹单核实测耗时 | 计算特征与去重空间 |
| --- | --- | ---: | --- |
| 阶段 1：邻域锁定与初始约束最小化 | `addcst`、`apply_score`、`neighbor_shell_storer`、`minimize`（`fa_talaris2014_cst`）、`clearcst` | `96.89 s` | 进入蒙特卡洛循环前无随机数消耗，初始野生型最小化结果仅依赖输入结构 `BD-623.pdb`；逐轨迹重复执行 1,750 次在 24 核上需约 `7,065 s`，单独即超出端到端总时间上限 |
| 阶段 2：Backrub / Sidechain 蒙特卡洛采样 | `BackrubProtocol`（`ntrials=35000`, `mc_kt=1.2`, `fa_talaris2014 + mm_bend=1.0`） | `241.49 s`（`6.90 ms/步`） | 占去重后单轨迹计算时间的 `91.7%`；75% 步为 `neighbor_shell`（`9~29` 个残基）内主链片段刚体旋转，25% 步为侧链二面角抽样；1,750 条轨迹相互独立 |
| 阶段 3：终点 WT/MUT 打包、最小化与四态打分 | `repack` + WT `minimize` + `mutate` + MUT `minimize`（`MultiCoolAnnealer states=6`）+ `InterfaceDdGMover` | `21.81 s`（纯计算） | `repack` `0.081 s`、`mutate` `0.070 s`、`wt_min` `9.96 s`、`mut_min` `11.54 s`、`int_ddg` `0.150 s`，其中 `AtomTreeMultifunc` 能量与偏导求值的 `81%` 时间消耗在长程 `Etable + Coulomb` 原子对遍历；原版另写 3 次 `struct.db3` 耗费 `30.56 s` 磁盘 I/O |

### 命令行与输出接口约定

端到端入口 `run_flexddg_npu.py` 的参数与标杆脚本 `06b_ddG_flex_antigen.py` 对齐：

| 参数 | 方向 | 类型与正式取值 | 校验规则与异常退出行为 |
| --- | --- | --- | --- |
| `--selected` | 输入 | CSV 文件（`[50, 6]`） | 列为 `pdb_id,chain,pdb_position,icode,wt_aa,mut_aa`；缺文件、缺列、空表、重复突变或 `wt_aa` 与 PDB 实际残基不一致时返回退出码 `2` |
| `--pdb-dir` | 输入 | 目录（含 `BD-623.pdb`） | 须含标准氨基酸重原子 `ATOM` 记录且含主链 `CA`；缺失文件或含 `HETATM` 记录时返回退出码 `2` |
| `--xml` | 输入 | XML 文件（`ddG-backrub.xml`） | 启动时解析 XML 语法树，核验 `talaris2014`、`cb8=8.0`、`states=6`、`lbfgs_armijo_nonmonotone`、`mc_kt=1.2` 未被改动 |
| `--move-chain` | 属性 | 字符串（`A`） | 解离态沿界面平移 `1000 Å` 的链标识；目标 PDB 不含该链时返回退出码 `2` |
| `--nstruct` / `--trials` | 属性 | 整数（`35` / `35000`） | `<= 0` 返回退出码 `2`；开启 `--strict-acceptance` 时偏离 `(35, 35000)` 返回退出码 `2` |
| `--cpu-cores` / `--device-id` | 属性 | 整数（`24` / `0`） | `--cpu-cores` 超出 `[1, 24]`、进程亲和核数 `> 24` 或目标 NPU 不可用时返回非零退出码 |
| `--seed` | 属性 | 64 位整数（默认 `111111`） | 经 `splitmix64` 无碰撞双射派生 `(mut_idx, struct_idx)` 独立种子 |
| `--work` / `--out` / `--summary` | 输出 | 中间目录、22 列 `results.csv`、`run_summary.json` | 落盘后自检行数、无 `NaN/Inf`、`|ddG_residual(REU)| <= 0.01` 及 8 个摘要必选键 |

# 需求分析（required）

## 需求描述

在主机侧固定绑定 24 核 CPU（`taskset -c 0-23`）与单张 Ascend 950PR 的硬件约束下，保持 `talaris2014` 力场、采样与收敛预算（`nstruct=35`、`trials=35000`、`cb8=8.0 Å`、`max_iter=5000`、`abs_score_convergence_thresh=1.0`）及原版 Rosetta 计算步骤不变，完成 `BD-623` 全部 50 个突变的端到端计算，使完整墙钟时间 `wall_time_s <= 5,565.3 s`（相对 48 核基线 `55,653.4 s` 加速比 `>= 10.0x`），并满足大/小效应两组统计精度判据。

## 需求拆解

1. **协议物理语义等价**：保留 `talaris2014` 全部非零能量项（含 `BackrubProtocol` 启用的 `mm_bend = 1.0`、`decompose_bb_hb_into_pair_energies = true` 及 `CA` 中心键角打分配置）、420 残基完整蛋白结构、`UseMultiCoolAnnealer(states=6)` 退火打包与全蛋白 `lbfgs_armijo_nonmonotone` 最小化；在原始晶体结构上按 `ddG-backrub.xml` 顺序先行锁定 `neighbor_shell` 残基子集，并在侧链采样列表中排除二硫键半胱氨酸（`CYS:disulfide`）与脯氨酸（`PRO`）以维持全部 6 对二硫键和五元环拓扑完整。
2. **双算子异构卸载**：针对阶段 2 的 `6.125 × 10^7` 步采样实现 Ascend 950PR 多轨迹驻留蒙特卡洛核函数 `flexddg_backrub_mc_kernel`；针对阶段 3 约 `1.20 × 10^7` 次全蛋白能量与梯度求值，实现基于上三角 `asc_atomic_add` 的批量 Atom-CSR 对势与库仑力核函数 `flexddg_etable_elec_kernel`。
3. **前置消重与双精度自由度传递**：对输入 `BD-623.pdb` 执行 1 次确定性初始约束最小化，提取 `2,053` 个 `AtomTree` 双精度自由度（`float64`）分发给全部突变任务，避免重复计算与 PDB 文本 `%.3f` 坐标截断误差；去除无下游消费者的中间 `.db3` 数据库落盘。
4. **24 核 CPU 与 32 GiB 容器内存边界控制**：1 个主核专职运行 POSIX 共享内存（`/dev/shm`）微批聚合 Broker，其余 23 个物理核通过 `FUTEX_WAIT / FUTEX_WAKE` 双缓冲绑定 40 个常驻工作进程；工作进程采用单突变滚动缓存与 `glibc malloc_trim(0)` 主动归还原生堆页，将容器 `32.00 GiB` cgroup 内的总内存占用稳定控制在 `24.41 GiB`。
5. **分层精度与残差约束**：15 个大效应样本（$|\overline{\Delta\Delta G}_{\text{ref}}| > 1.0\ \text{REU}$）相对误差中位数 `< 5%`；35 个小效应样本（$|\overline{\Delta\Delta G}_{\text{ref}}| \le 1.0\ \text{REU}$）全部满足 $|\overline{\Delta\Delta G} - \overline{\Delta\Delta G}_{\text{ref}}| < 1.0 \cdot \text{std}_{\text{ref}}$；全部 50 个突变满足 `|ddG_residual(REU)| <= 0.01`。

# 详细设计（required）

## 算子分析

### 数学公式

1. **四态自由能双差与 ZEMu GAM 重加权**：
   记单条轨迹后处理所得四个状态（结合野生型 `bound_wt`、解离野生型 `unbound_wt`、结合突变型 `bound_mut`、解离突变型 `unbound_mut`）在能量项 $t$ 上的取值为 $E_{s, t}$，双差与原始总值定义为：
   $$\Delta\Delta G_t = \bigl(E_{\text{bound\_mut}, t} + E_{\text{unbound\_wt}, t}\bigr) - \bigl(E_{\text{bound\_wt}, t} + E_{\text{unbound\_mut}, t}\bigr), \qquad \Delta\Delta G_{\text{raw}} = \sum_{t \neq \text{total\_score}} \Delta\Delta G_t$$
   单链内部项在同基因型的结合态与解离态之间相等并相减归零，非零贡献集中于 7 个分子间项 $T_{\text{inter}} = \{\text{fa\_atr}, \text{fa\_rep}, \text{fa\_sol}, \text{fa\_elec}, \text{hbond\_sc}, \text{hbond\_bb\_sc}, \text{hbond\_lr\_bb}\}$。GAM 重加权值按官方拟合参数 $(a_t, b_t)$ 计算：
   $$\operatorname{gam}(x, t) = -e^{a_t} + \frac{2e^{a_t}}{1 + \exp(-x \cdot e^{b_t})}, \qquad \Delta\Delta G_{\text{gam}} = \sum_{t \in T_{\text{inter}}} \operatorname{gam}(\Delta\Delta G_t, t)$$

2. **驻留蒙特卡洛增量能量与 Metropolis 准则**：
   单步 Backrub 或 Sidechain 提案仅改变局部残基集合 $M$ 的原子坐标，全蛋白能量增量由 $M$ 耦合的单体项（`rama`、`p_aa_pp`、`omega`、`fa_dun`、`yhh_planarity`、`mm_bend`、`dslf_fa13`）与局部候选邻域 $\mathcal{N}(M)$ 内的双体项（`Etable`、`Coulomb`、4 类 `sp2` 方向氢键）决定：
   $$\Delta E = \sum_{r \in M} \bigl(E_1^{\text{new}}(r) - E_1^{\text{old}}(r)\bigr) + \sum_{i \in \text{atoms}(M)} \sum_{j \in \mathcal{N}(i)} w_{\text{cp}}(i,j)\bigl(E_2^{\text{new}}(i,j) - E_2^{\text{old}}(i,j)\bigr)$$
   Metropolis 接受准则取 $P_{\text{acc}} = \min\!\bigl(1, \exp(-\Delta E / 1.2)\bigr)$。

3. **混合 L-BFGS 哈密顿量正交分解与子树力旋量投影**：
   带约束打分函数 `fa_talaris2014_cst`（`fa_max_dis = 9.0 Å`、`atom_pair_constraint = 1.0`）按加和性分解为 NPU 上三角原子对项、Host 双精度 `CA-CA` 谐振约束项与 CPU 短程拓扑项（13 项）：
   $$E(\mathbf{q}) = E_{\text{etable+elec}}^{\text{950PR}}\bigl(\mathbf{x}(\mathbf{q})\bigr) + \sum_{(a,b) \in \mathcal{C}} \frac{\bigl(\|\mathbf{x}_a - \mathbf{x}_b\| - d_{ab}^0\bigr)^2}{\sigma_{ab}^2} + E_{\text{13terms}}^{\text{CPU}}(\mathbf{q})$$
   对 NPU 输出的原子笛卡尔梯度 $\mathbf{g}_i = \partial E / \partial \mathbf{x}_i$，在质心参考系 $\mathbf{c}$ 下沿 `MinimizerMap` 从叶节点向根节点递推子树合力 $\mathbf{G}_d = \sum_{i \in T(d)} \mathbf{g}_i$ 与合力矩 $\mathbf{M}_d = \sum_{i \in T(d)} (\mathbf{x}_i - \mathbf{c}) \times \mathbf{g}_i$，第 $d$ 个扭转自由度（轴单位向量 $\mathbf{u}_d$、支点 $\mathbf{s}_{1,d}$、比例因子 $s_d$）的偏导数为：
   $$\frac{\partial E}{\partial q_d} = \frac{\mathbf{u}_d \cdot \mathbf{M}_d - \bigl(\mathbf{u}_d \times (\mathbf{s}_{1,d} - \mathbf{c})\bigr) \cdot \mathbf{G}_d}{s_d}$$

### 支持数据类型

- Host 构象坐标、`CA-CA` 谐振约束、子树力旋量自由度投影、L-BFGS 拟牛顿更新、四态打分与双差均值汇总：`float64`。
- NPU 侧质心中心化后的原子坐标 `AtomXyzc`、对势与静电核计算：`float32`；能量归约采用高低双单精度补偿对 `Pair {float hi, lo}`，核函数编译固定添加 `-O3 -fno-fast-math -ffp-contract=off` 保留硬件 `fmaf`。
- 压缩原子类型（`<= 40` 类）、Atom-CSR 邻接压缩边（32 位位域打包目标原子下标、拓扑排除权重码、氢门控标志与原子类型）及 Philox4x32-10 随机状态：`int32` / `uint32` / `uint64`。

### 支持形状

- 单蛋白规模：阶段 2 驻留核静态上限为 `MC_MAX_RES = 448`、`MC_MAX_ATOMS = 6,656`，阶段 3 微批梯度核静态上限为 `MAX_ATOMS_CAP = 8,192`、`MAX_DOFS_CAP = 3,072`、`MAX_ATOM_EDGES_CAP = 1,048,576`（上三角有向边）；`BD-623` 实测为 `420` 残基、`6,310 ~ 6,332` 原子、`2,053 ~ 2,057` 个扭转自由度，50 个突变位点的 `cb8` `bubble` 含 `5~14` 个残基，`neighbor_shell` 含 `9~29` 个残基。
- 并发批规模：阶段 2 单波次并发轨迹数 $B_{\text{mc}} \in [1, 448]$（正式运行每波次 12 个突变 = `420` 条轨迹）；阶段 3 微批并发构象数 $B_{\text{min}} \in [1, 40]$。

## 算子实现

### 实现方案

#### 3.2.1 host侧设计：

1. **力场常数直导与阶段 1 原始晶体邻域锁定**：
   主进程在 `PyRosetta` 中直接读取 `ScoringManager::etable(emo)`、`Coulomb`、`FA_ElecEnergy`（聚合物肽键采用 `CP_CROSSOVER_4`，二硫键 `Etable` 采用 `CP_CROSSOVER_3`、`fa_elec` 采用 `CP_CROSSOVER_4`）、`HBondDatabase`（`sp2_elec_params`）及 `SingleResidueRotamerLibraryFactory`，导出无手工近似的二进制参数结构。对每个突变，先在未最小化的 `BD-623.pdb` 克隆构象上执行 `addcst -> sf_cst -> neighbor_shell_storer` 固化 `neighbor_shell`，再将阶段 1 产出的野生型 `float64` 最小化自由度写入构象。
2. **阶段 2 波次调度与稀疏片段混合重建**：
   按脯氨酸突变优先、邻域残基数降序（LPT）将 50 个突变排成 5 个波次（`420, 420, 420, 420, 70` 条轨迹）提交至 `flexddg_mc_host_driver`。波次返回后，对未参与主链刚体旋转的约 94% 残基调用双精度 `Pose::set_chi` 写入终态侧链角，仅对参与 Backrub 主链片段的稀疏残基集调用 `batch_set_xyz` 写入终态三维坐标。
3. **阶段 3 共享内存 `futex` 微批 Broker 与工作核并行卸载**：
   `0` 号 CPU 核专职运行 `BrokerLoop`，自适应等待 `120 ~ 260 μs` 聚合至多 24 个就绪槽位合并下发一次 NPU 批处理核函数。`1 ~ 23` 号物理核运行 40 个工作进程（每进程通过原子 CAS 与 `kill(owner_pid, 0)` 存活检查认领独立槽位），等待 NPU 期间进入 `FUTEX_WAIT` 休眠让出同核伙伴进程执行 CPU 短程势。为消除 `0` 号核串行瓶颈，三维网格邻居表构建（`BuildAtomCsr`，固定每轮外层 `MinMover` 重建一次，Verlet 蒙皮 `1.25 Å`）、坐标质心平移、`CA-CA` 谐振约束求值以及子树力旋量自由度投影全部下放到 40 个工作进程各自并行完成，`BrokerLoop` 仅执行固定页 DMA 搬运与核函数发射。解离态打分时按当前构象（野生型或突变型）实时采集移动链 `A` 的原子列表平移 `1000 Å`，兼容任意氨基酸原子数增减。

##### 1. 分核策略：

`Ascend950PR` 具备 `56` 个 AIV 核，两类核函数均声明为 `KERNEL_TYPE_AIV_ONLY` 并按 `56` 核满核启动（每核 `256` 个 SIMT 线程 = `8` 个 32 线程 Warp，全卡 `448` 个并发硬件 Warp）：
- `flexddg_backrub_mc_kernel`：1 个硬件 Warp（32 线程）绑定 1 条独立蒙特卡洛轨迹，单波次 `420` 条轨迹直接映射至前 `420` 个硬件 Warp 独立跑完 `35,000` 步，跨核无同步开销。
- `flexddg_etable_elec_kernel`：将当次微批 $B_{\text{min}}$ 个构象各自的原子行按 32 原子切分为 `warp_tile` 并计算前缀和 `total_warp_tiles`（例如 `16` 个构象共 `16 × 198 = 3,168` 个 tile），全卡 `448` 个 Warp 以网格跨步循环负载均衡消费所有构象的原子块。

##### 2. 数据分块和内存优化策略：

- HBM 与 L2 驻留：阶段 2 的 `McGlobalParams`（`509 KiB`）与 16 个突变槽位的 `McMutationData`（每槽 `2.30 MiB`）常驻 HBM，448 条轨迹的工作集共约 `64 MiB`；阶段 3 将 `93%` 以上非键原子对命中的排斥零区参数压缩为 64 字节单缓存行热表 `PairEtableHot`（`40 × 40 × 64 B = 100 KiB`），全部常驻片上 L2 缓存。
- 规避 `dav-3510` SIMT UB 8 KiB 访问异常：两个 SIMT 核函数均不访问超过 8 KiB 的 UB 空间，全部利用寄存器、32 路 `asc_shfl_down` 归约与 HBM 16 字节对齐 `AtomXyzc` 向量化访存；重型 `__simt_callee__` 辅助函数标记 `__attribute__((noinline))` 并禁用循环展开，使单入口 SIMT 代码体积保持在 16 位跳转偏移上限（`64 KiB`）以内；Warp 内共享全局内存同步使用 `asc_threadfence_block()` 搭配 `asc_shfl` 栅栏。

##### 3. tilingkey规划策略：

- 驻留 MC 核通过 `mode_eval_only` 参数切换两类执行路径：`mode_eval_only = 0` 执行完整 `n_trials = 35,000` 步增量采样；`mode_eval_only = 1` 执行全蛋白成对与单体能量遍历校验，用于同构象 `PyRosetta` 回归对拍。
- 批处理对势核通过每个作业描述符 `PoseEvalJobDesc::compute_grad` 字段动态分流：线搜索试探步（`compute_grad = 0`）仅计算能量并跳过梯度写回；梯度步（`compute_grad = 1`）先在流上异步清零 `d_grad_xyz`，再遍历上三角邻接表并用硬件 `asc_atomic_add` 同时累加正向力与散射反向力。

#### 3.2.2 kernel侧设计：

1. **`flexddg_backrub_mc_kernel`（多轨迹驻留采样核）**：
   每个轨迹步 `step` 由 Philox4x32-10 产生无状态随机四元组：若命中 Backrub 主链步（概率 `0.75`），随机选取主链片段并在支点 `N-CA-C` 键角可行域内抽取旋转角，先用 32 线程并行备份移动段坐标并由包围球筛出局部候选残基，计算旧态双体与支点簇单体能量（含跨二硫键的解析 `FullatomDisulfideParams13`），再执行 Rodrigues 主链旋转与支点 `CB/HA` 球面标定更新、重算新态能量并执行 Metropolis 判定；若命中侧链步（概率 `0.25`），对非二硫键、非脯氨酸的可打包残基按 `90%` Dunbrack 转角阱高斯抽样（含半转角周期网格与酪氨酸羟基扭转）或 `10%` 均匀抽样逐级旋转 $\chi_1 \dots \chi_4$，计算局部双体与 `fa_dun + yhh_planarity` 能量差完成接受或回滚。
2. **`flexddg_etable_elec_kernel`（批量上三角原子对能量与力核）**：
   每个线程负责当前构象内的 1 个中心原子 $a$，顺序读取其上三角（$b > a$）32 位压缩邻居边：先用 `raw_d2 > max_any_d2` 单指令跳过约 `32%` 位于 `[9.0 Å, 10.25 Å]` Verlet 蒙皮区内的零能边；对含氢跨残基对校验母重原子距离门控（`et_h_cutoff2` 与 `coul_h_cutoff2`）；非键远距对直接走 64B `PairEtableHot` 快速路径计算 `fa_atr + fa_sol`，近距与残基内原子对走完整分段三次多项式与 `fa_intra_rep` 路径，叠加库仑分段函数得到成对能量 $e_{ab}$ 与力向量 $\mathbf{f}_{ab}$。能量经 `Pair` 补偿累加后做 Warp 归约写入 `partial_energy`；开启梯度时，中心原子力在线程寄存器内补偿累加后一次性执行 `asc_atomic_add(gxyz + 3a, g_a)`，邻居反作用力即时执行 `asc_atomic_add(gxyz + 3b, -f_ab)`，使单次梯度批评估的超越函数调用次数与邻居表存储体积同步减半。

## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Ascend 950PR（单卡 `dav-3510`）+ 固定 24 核 CPU（`taskset -c 0-23`） | √ |

## 算子约束限制

- 全程受 `taskset -c 0-23`（最多 24 个逻辑核）与单张 Ascend 950PR 约束，启动期若检测到可见亲和核数大于 24 且开启 `--strict-acceptance` 立即报错退出。
- 输入 PDB 须为不含 `HETATM` 配体的标准 20 种氨基酸蛋白结构，力场固定为 `talaris2014`（`fa_talaris2014` 与 `fa_talaris2014_cst`）。
- 端到端墙钟 `wall_time_s` 完整覆盖参数校验、力场表导出、阶段 1 初始最小化、阶段 2 采样、阶段 3 混合最小化与四态打分落盘；中间工作目录不产出 `.db3` 轨迹文件。

# 可维可测分析

## 精度标准/性能标准

目标环境（`AMD EPYC 9575F` `taskset -c 0-23` + 单卡 `Ascend950PR V100`，`CANN 9.2.1`）上的门禁要求与 `BD-623` 全量 50 突变（`50 × 35 × 35,000`，`seed = 111111`）实测结果对照如下：

| 验收维度 | 任务书门槛与标准来源 | 950PR 实测结果 |
| --- | --- | --- |
| 单构象对势与自由度梯度对拍 | 与原版 `PyRosetta` 双精度 `AtomTreeMultifunc` 逐自由度比对 | `BD-623`（`6,315` 原子、`2,053` 自由度）总能量差 `1.414 × 10^-3 REU`，自由度梯度最大绝对差 `1.198 × 10^-4`；16 构象批延迟仅能量 `2.63 ms`、能量+梯度 `3.59 ms` |
| 驻留 MC 万步累积能量对拍 | 连续采样后与原版 `PyRosetta` 重算全原子总能量变分比对 | 连续 10,000 步采样后 NPU 累积能量变分 `+77.439 REU`，`PyRosetta` 重算变分 `+77.578 REU`（偏差 `0.139 REU`） |
| 完整性与残差自洽（§2.4.2 / §3.2） | 50/50 完成，22 列齐全，`nstruct_done == 35`，`backrub_trials == 35000`，`|ddG_residual(REU)| <= 0.01`，无 `NaN/Inf` | `50/50` 全部完成，全部 50 行 `ddG_residual(REU) == 0.0` |
| 大效应样本精度（§3.2，`n = 15`） | $|\overline{\Delta\Delta G}_{\text{ref}}| > 1.0\ \text{REU}$ 组相对误差中位数 `< 5.00%` | 实测相对误差中位数 **`2.93%`**（`< 5.00%`） |
| 小效应样本精度（§3.2，`n = 35`） | $|\overline{\Delta\Delta G}_{\text{ref}}| \le 1.0\ \text{REU}$ 组 35/35 全部满足偏差 `< 1.0 × std_ref` | 实测 **`35/35`** 达标，最大归一化偏差 **`0.5806`**，中位偏差 `0.1725`（全集 50 突变 `Pearson r = 0.9950`，最大 $\sigma = 0.620$） |
| 端到端性能标准（§3.3） | `wall_time_s <= 5,565.3 s`（相对 48 核基线 `55,653.4 s` 加速比 `>= 10.0x`） | 实测端到端墙钟 **`4,677.84 s`**（`77.96 min`，其中阶段 1 `20.80 s`、阶段 2 `1,206.25 s`、阶段 3 `3,446.74 s`、启动与落盘 `4.05 s`），相对 48 核基线加速比 **`11.90x`** |
| 内存与异常边界（§3.4 / §3.5.3） | 内存免检；缺文件、缺列、`wt_aa` 错配、超核、篡改 XML 等负向用例须非零退出 | 容器 `32.00 GiB` cgroup 内实测峰值稳定 `24.41 GiB`；17 项异常入参与红线篡改单测全部返回非零退出码 |

## 兼容性分析

本模块为新增的独立端到端异构加速程序，命令行参数兼容标杆脚本 `06b_ddG_flex_antigen.py`（将 `--nproc` 替换为受限核参数 `--cpu-cores` 并补充 `--device-id`、`--seed`、`--summary`），不改动现有算子仓公共头文件或二进制接口；在未安装 Ascend CANN 工具链的主机环境下，`CMake` 自动切换编译纯主机端验证动态库供离线契约与公式回归测试使用。
