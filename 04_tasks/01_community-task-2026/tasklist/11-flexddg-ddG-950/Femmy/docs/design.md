# 需求背景（required）

## 需求来源

本方案对应华为 CANN 开源社区生命科学专项任务：**`11月社区任务-生命科学flexddg ΔΔG计算加速（24核CPU+950）`**（设计文档归档路径：`cann/cann-ops-competitions` 仓 `04_tasks/01_community-task-2026/tasklist/11-flexddg-ddG-950/Femmy/docs/design.md`；开源交付目标仓：`cann/bio-ops-molecule`；作者 GitCode/AtomGit 账号：`Femmy`）。

## 背景介绍

### Rosetta Flex ddG 协议与计算瓶颈

Rosetta Flex ddG（Barlow et al., *J. Phys. Chem. B* 2018）是蛋白质–蛋白质结合界面突变自由能变化（ΔΔG）预测的业界基准蒙特卡洛系综协议。以官方协议 `ddG-backrub.xml` 与抗体–抗原复合物 `BD-623`（PDB `7E7Y`，420 残基：原始 PDB 链序 **`H` 124 aa / `L` 107 aa / `A` 189 aa**，6,315 全原子，含 3,217 重原子与现场补氢）的 50 个抗原侧单点突变为例：

- 每突变须独立运行 `nstruct = 35` 条轨迹，每条轨迹执行 `35,000` 步 Backrub/Sidechain 蒙特卡洛采样（合计 `1,750` 条轨迹、`61,250,000` 步 MC 采样），随后分别进行野生型 `repack`（`UseMultiCoolAnnealer states=6`）与突变体 `mutate` 打包、全蛋白约束 L-BFGS 最小化（`3,500` 次，实测 `2,053/2,054` DOF）及四态（`bound_wt / unbound_wt / bound_mut / unbound_mut`）接口打分与 ZEMu GAM 重加权。
- 在 2×Xeon Platinum 8360Y（48 核 CPU）上，开源 Rosetta `2026.29`（commit `80a0635615`）端到端累计消耗 **742.05 CPU·h（2,671,363.3 s）**，48 核满载墙钟耗时 **55,653.4 s（15.46 小时）**。

### 现有纯 CPU 实现与 950PR 异构优化目标

1. **端到端算子下沉目标**：在严格保持 `talaris2014`（17+1=18 项）力场公式、完整采样预算（`35 × 35,000`、`cb8` 8.0 Å、`max_iter=5000`、`abs_conv=1.0`）与全部协议步骤不变的前提下，依托 **24 核 CPU（`taskset -c 0-23`）+ 单卡 Ascend 950PR（CANN ≥ 9.0.0）**，利用 1,750 条独立轨迹的天然并行性，通过 **SoA 批量化数据结构 + 三大核心 NPU 算子（增量 MC `ΔE`、全蛋白能量与 `AtomTree` 解析梯度、旋聚体交互矩阵）+ 异步流水线**，将 BD-623 全量端到端墙钟压至官方验收硬指标 **`wall_time_s <= 5,565.3 s`（相对 48 核 CPU 基线 `>= 10.0×`）**。在全 18 项物理对齐完成并在 BD-623 实测之前，本文不对 BD-623 端到端最终耗时作无实测依据的提前承诺。
2. **互斥时间预算模型与 `1BRS` 真机阶段剖析（首轮基线实测 → 第二轮多核向量化实测）**：
   $$T_{\text{wall}} = T_{\text{serial\_host}} + \max\!\left(T_{\text{host\_overlap}},\ T_{\text{npu\_device}}\right) + T_{\text{sync\_bubble}} + T_{\text{unattributed}}$$
   下表对比了 **Phase 1 BD-623 PyRosetta 2026.29 单轨迹实测剖析**（`profile_bd623_report.json`，代表性 Pro 突变 `A:F486P`，35,000 步外推单轨迹 `433.53 s`）与 **1BRS 非病原原型在 `Ascend950PR_9579:0 (ascend_c)` / `CANN 9.2.2` / `taskset -c 0-23` 上的首轮基线 → 第二轮多核向量化实测时间线**（5 突变 × `nstruct=4` × `trials=1,000`、`twosum`、`B=20`、`hardware_event_measured=True`）：

| 协议阶段 | 互斥时间归属 | BD-623 CPU 单轨迹实测占比（PyRosetta 2026.29） | `1BRS` 950PR 金丝雀真机实测与异构演进（首轮基线 → 第二轮多核向量化，`B=20` `FF_baseline`） |
| --- | --- | --- | --- |
| Stage A：校验/拓扑与 Initial Min | `T_serial_host` + `T_npu_device` | `107.06 s` (**24.7%**) | 第二轮实测 `95` 次 `K2_InitMin` 核调用、`acl_device_ms = 1,738.62 ms`（占设备总耗时 `17.59%`）；开启 `--init-min-cache`（7 维全指纹）使 `1BRS` 墙钟在首轮基线由 `129.57 s` 降至 `102.54 s`，在第二轮实测由 `21.4233 s` 降至 `19.1770 s`（净省 `2.2463 s` / `1.117×`，`max\|ΔddG_traj\| = 0.0 REU`） |
| Stage B：Backrub/Sidechain MC | `T_npu_device` | `233.68 s` (**53.9%**, 35k 外推) | 解除按 `R_shell` 拆批后复用 K1 原生 `shell_is_per_traj=1` + `shell_cnt[B]` 整批下发；第二轮实测 `B=20` 仅 `1` 次 `K1_BackrubMC` 核调用，`acl_device_ms = 489.69 ms`（占设备耗时 `4.95%`） |
| Stage C：WT/MUT MultiCoolAnnealer 打包 | `T_npu_device` + `T_host_overlap` | `0.46 s` (**0.1%**) | NPU K3 交互矩阵受 `B_pack <= 35` 防 OOM 约束；第二轮实测 `10` 次 `K3_RotamerIG` 核调用、`acl_device_ms = 238.95 ms`（`2.42%`）；`--shared-ig-cache` 复用 `4,060/4,468` 对且偏差 `0.0 REU`（首轮基线净收益 `-0.1156 s`，第二轮实测 `+0.1473 s`），出厂默认维持 `False` |
| Stage D：全蛋白约束 L-BFGS MinMover | `T_npu_device` + `T_host_overlap` | `92.16 s` (**21.3%**) | NPU K2 解析梯度 + 活跃压缩 L-BFGS + 紧凑 FK 同步；第二轮实测 `46` 次 `K2_LBFGS_Min` 核调用、`acl_device_ms = 7,142.15 ms`（占设备总耗时 **`72.25%`**）；`lbfgs_host_s = 0.0394 s` |
| Stage E：四态打分与原子汇总落盘 | `T_npu_device` + `T_serial_host` | `0.17 s` (**<0.1%**) | 第二轮实测 `4` 次 `K2_FourStateScore` 核调用、`acl_device_ms = 276.50 ms`（`2.80%`）；`io_flush_s = 0.0013 s` |
| 端到端 8 维 ACL Event 归口与未归因残差披露 | `T_npu_device` / `T_host` / `T_unattributed` | CPU 三大热点（A+B+D）占 **99.9%** | 首轮基线 → 第二轮多核向量化（`FF_baseline`）：总墙钟由 `129.5690 s` 降至 **`21.4233 s`（`6.05×`）**，`npu_device_exec_s` 由 `117.9447 s` 降至 **`9.8859 s`（`11.93×`，占墙钟 `46.1%`）**，`host_prep_s = 9.2045 s`（占墙钟 **`43.0%`**，已上升为并列主瓶颈），`h2d+d2h+enqueue+lbfgs+io = 0.1608 s`（`0.75%`），净 `sync_wait_bubble_s = 0.0009 s`（`0.93 ms`）。**残差分轮披露**：在第二轮全 7 组实测（4 消融 + `B=4/8/20`，净气泡口径）中，8 维采集项合计覆盖 **`89.4%–91.7%`** 墙钟（`FF_baseline` 合计 `19.2521 s` 占 `89.87%`），未归因残差为 **`2.02–2.17 s`（`8.3%–10.6%`）**；在首轮基线（扣除同步重合窗后）绝对残差同量级（**`2.08–2.27 s`**），占其总墙钟（`102.36–157.79 s`）的 **`1.36%–2.06%`**（覆盖 **`97.9%–98.6%`**）。该约 2 s 固定残差源于 Python 进程调度、输入校验/回调及计时器间隔开销；Host 侧已完成 10 子桶 `host_prep_breakdown` 埋点与向量化/C++17 OpenMP 加速（待下一轮真机复验连同残差全额分解） |

---

# 需求分析（required）

## 需求描述

面向 **Ascend 950PR（单卡）+ 24 核 CPU** 平台实现端到端 `rosetta_flex_ddg` 加速模块，对齐标准 CLI 入口 `run_flexddg_npu.py` 及 22 列 `results.csv` / `run_summary.json` 输出规范，满足：

1. **竞赛官方验收标准（BD-623 分层统计精度）**：以 48 核开源 Rosetta `2026.29 (80a0635615)` 输出 `test_cases/bd623_reference.csv` 为参考真值：
   - 大效应组（`|ddG_mean_ref| > 1.0 REU`，n=15）：中位相对误差 `< 5.0%`；
   - 小效应组（`|ddG_mean_ref| <= 1.0 REU`，n=35）：全部 35 个突变满足 `|ddG_mean - ddG_mean_ref| < 1.0 * std_ref`（`max σ < 1.0`）；
   - 完整性与复现性：50/50 突变、`nstruct_done == 35`、`backrub_trials == 35000`、`abs(ddG_residual) <= 0.01`、无 NaN/Inf，并通过验收方多隐藏 `--seed` 复测稳定性校验。
2. **团队内部单点数值开发门禁（与官方统计标准分层）**：为确保物理还原无隐性公式偏差，团队内部设立更严格的单点开发准入门禁——逐项能量误差 **`< 1e-4 REU`**、AtomTree 解析梯度误差 **`< 1e-4 REU/rad`**（仅作为团队内部物理核准入门槛，不等同于竞赛官方统计验收口径）。
3. **端到端性能指标**：在 `taskset -c 0-23` 严格限核条件下，全量 50 突变端到端墙钟 **`wall_time_s <= 5,565.3 s`**（相对 48 核 CPU 基线 `55,653.4 s` 加速比 `>= 10.0×`）。

## 需求拆解

1. **物理真值零偏移拆解（含 `BD-623` 实测边界）**：
   - 精确还原 `talaris2014` **`17+1 = 18` 项能量**（17 项常规能项含真实 `yhh_planarity=0.625` + `atom_pair_constraint`，动态 `addcst` `min_seq_sep=0` 下 CA `HarmonicFunc` 无 `1/2` 因子，实测初始 **3,207 对** = 420 自对 + 2,787 异对，经 Backrub 移动后于 Stage D 动态更新如 **3,210 对**）：
     - **双 Etable 截断半径**：`fa_max_dis = 6.0 Å`（Backrub/Pack/Score）vs `<Set fa_max_dis="9.0"/>`（MinMover），`fa_sol` LK 去溶剂化前导系数严格为 `-2 / (4π^{3/2} λ)`；
     - **6 对二硫键与 `CYD` / `HIS_D`**：含热点区内 **`A:C480-A:C488`**、`dslf_fa13`，严格区分游离 `CYS (L:91)` 与 `CYD`、`HIS/HIS_D` 互变异构体；
     - **7 个脯氨酸相关突变 & `A:516-522` 内部缺环**：覆盖 `pro_close` 与 Pro exo/endo pucker；通过 `res_is_cutpoint` 严禁跨 `A:516-522`（`8.774 Å`）断环执行 Backrub 或邻域展开。
2. **两类可独立关闭的复用机制与出厂默认门禁**：
   - **Initial Min 确定性缓存（`--init-min-cache / --no-init-min-cache`）**：缓存键覆盖 7 维全指纹 `(pdb_sha256, cst_hash, xml_sha256, params_npz_sha256, precision_mode, engine_schema_version, backend_name)`，参数包或代码版本变更自动失效；
   - **WT/MUT 非突变子矩阵共享（`--shared-ig-cache / --no-shared-ig-cache`）**：可独立开关，用于验证 Pro 突变等上下文边界的零偏差；
   - **出厂门禁铁律**：两项开关出厂均默认关闭（已通过 `factory_defaults_verified == True` 校验）；在 BD-623 全 18 项实测消融证明无偏且有净收益前，维持出厂默认 `False`；1,750 条 Backrub 轨迹 100% 独立执行 35,000 步。
3. **跨突变跨轨迹运行时批标定（Batching）**：
   - 以独立轨迹为并行单元，按唯一突变位点聚集组批；Stage C 强制子批上限 `B_pack <= 35`（严守 HiDevLab 32 GiB Host RAM `<= 24 GiB` 安全线）。`1BRS` 第二轮多核向量化扫测表明 `B=4 → 8 → 20` 总墙钟由 `25.3000 s → 23.6465 s → 21.4210 s`（设备侧 `npu_device_exec_s` 由 `13.6860 s → 12.0949 s → 9.9001 s`），后续将在 BD-623 全 18 项齐备后完成 `B ∈ {32, 64, 128, 175}` 实测标定。
4. **工程规范、防静默降级与故障隔离边界**：
   - 默认 `--backend auto|npu` 无真实 NPU 必报错拒绝，严禁静默降级 `cpu_ref_mock`；
   - 聚合器按 `(mut_idx, traj_idx)` 唯一去重校验，全部轨迹就绪后通过单文件临时文件 + `os.replace` 写入 `results.csv` 与 `run_summary.json`（`"status": "COMPLETED"`）；中途任一批次失败仅输出 `.partial` + `"status": "FAILED_PARTIAL"` 并返回非零退出码。**当前验证状态诚实说明**：**单文件 `os.replace` 已验证；`results.csv` 与 `run_summary.json` 双文件替换窗口一致性待故障注入验证**（规划在 `run_summary.json` 绑定 `run_id` 与 `results_sha256` 联合校验，并在整仓验收前补测“两次 `os.replace` 间强制退出”故障注入）。

---

# 详细设计（required）

## 算子分析

### 数学公式（`talaris2014` 17+1 项 + `ddG-backrub.xml` + ZEMu GAM）

1. **全原子能量函数（`17+1 = 18` 项）**：
   $$E_{\text{total}}(\mathbf{r}) = \sum_{k \in \text{17 terms}} w_k E_k(\mathbf{r}) + w_{\text{cst}} E_{\text{atom\_pair\_cst}}(\mathbf{r})$$
   两体长程/短程项包括 `fa_atr`、`fa_rep`、`fa_sol`（Etable 样条，区分 `6.0 / 9.0 Å` 及 CountPair 路径屏蔽与缩放，LK 去溶剂化前缀 `-2/(4π^{3/2}λ)`）、`fa_elec`（$\epsilon(r)=10r$）、4 类氢键 `hbond_{sr_bb, lr_bb, bb_sc, sc}`（`sp2_elec_params`）、`dslf_fa13`；单体/扭转/平面项包括 `fa_intra_rep`、`rama`、`omega`、`fa_dun`、`p_aa_pp`、`pro_close`、`ref` 以及 **`yhh_planarity`（`w=0.625`）**；CA 约束 $E_{\text{cst}} = \sum ((r - r_0)/0.5)^2$（无 $1/2$ 因子，`min_seq_sep=0` 含自对与异对）。
2. **AtomTree `F1/F2` 解析梯度**：
   由全原子笛卡尔受力 $\mathbf{f}_a = -\nabla_{\mathbf{r}_a} E_{\text{total}}$ 通过残基子树空间力偶规约输出损失上升方向 $\partial E / \partial \theta_d$：
   $$\mathbf{F}_1 = \sum_{a \in \text{subtree}(d)} \mathbf{f}_a, \quad \mathbf{F}_2 = \sum_{a \in \text{subtree}(d)} (\mathbf{r}_a \times \mathbf{f}_a), \quad \frac{\partial E}{\partial \theta_d} = -\mathbf{u}_d \cdot \left(\mathbf{F}_2 - \mathbf{p}_d \times \mathbf{F}_1\right)$$
3. **四态接口自由能与 ZEMu GAM**：
   $$\Delta\Delta G_{\text{raw}} = (E_{\text{bound,mut}} + E_{\text{unbound,wt}}) - (E_{\text{bound,wt}} + E_{\text{unbound,mut}})$$
   $$\Delta\Delta G_{\text{gam}} = \sum_{t \in \text{7\_inter\_terms}} \left[-e^{a_t} + \frac{2 e^{a_t}}{1 + e^{-\Delta\Delta G_t \cdot e^{b_t}}}\right]$$

### 全局 SoA 张量接口、旧版输入设备一致性实测与候选精度路径评估

采用 **Structure-of-Arrays (SoA)** 布局，原子维按 32 对齐（BD-623 `N_atom_pad = 6656`）：
- `pos_x, pos_y, pos_z`: `[B, N_atom_pad]`，Host 侧维持 `float64`；`torsions`: `[B, N_dof_pad]` (`float64`)；`rng_seed_key`: `[B, 2]` (`uint32`)；`rng_step_counter`: `[B]` (`uint64`，统一 53-bit `Philox 4x32-10`)；静态拓扑含 `atom_type_id [N_atom_pad] int16`、`atom_charge float64`、`atom_res_id int16`、`atom_chain_id int8`、`atom_is_bb uint8`、`res_is_cutpoint [N_res_pad] uint8`、`disulfide_atoms [N_ss, 6] int32`、`proline_res_ids [N_pro] int32`、`neighbor_list [B, N_res, MAX_NBR] int16`。
- **硬件精度探测结论**：在 `Ascend950PR_9579`（32 AI Cores，`UB = 192 KB`，`L1 = 512 KB`，`CANN 9.2.2`）实机微基准（`bench_950pr_fp64_ub.py`）确认 BiSheng AICore **不支持原生 `double`**（`native_aicore_fp64_supported = false`），必须采用 `FP32` 或软件双单精度模拟（`TwoSum/TwoProd`、`DF64`）。微基准算力实测：`FP32 = 3,412.32 GFLOPS`、`Vec TwoSum = 1,885.011 GFLOPS`、`Vec DF64 = 173.636 GFLOPS`、`Scalar DF64 = 6.735 GFLOPS`。
- **旧版输入上，已实现 8 项算子对自研 CPU FP64 的设备一致性测试（首轮基线 → 第二轮多核向量化，各 201 次核发射 = 100×K2(6Å) + 100×K2(9Å+Cst) + 1×K1(4 步)，真实 ACL Event）**：

| 轮次与精度模式 | 6Å 能量最大误差 (REU) | 9Å+Cst 梯度最大误差 (REU/rad) | K1 增量 ΔE 误差 (REU) | 201 次核发射累计 ACL 设备时间 (ms) | 单次核调用平均设备耗时 / 100-Pose 摊分累计设备时间 | 团队内部单点门禁 (`< 1e-4`) 结论 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| 首轮基线 `fp32` | `1.329e-1` | `4.158e+0` | `9.862e-5` | `162,229.66` | `0.807 s/次核调用`（`1.622 s 累计设备时间/Pose`） | **FAIL**（碰撞壁 `fa_rep` 严重超差） |
| 首轮基线 `twosum` | `1.133e-2` | `3.333e-2` | `2.721e-6` | `183,549.18` | `0.913 s/次核调用`（`1.835 s 累计设备时间/Pose`） | **FAIL**（梯度超 `1e-4` **333 倍**，`fa_rep` 超差） |
| 首轮基线 `df64` | `5.554e-8` | `7.628e-7` | `2.303e-6` | `477,757.23` | `2.377 s/次核调用`（`4.778 s 累计设备时间/Pose`） | **PASS**（仅限旧输入 8 项设备 vs 自研 CPU FP64 一致性） |
| **第二轮多核向量化 `df64`** | **`5.529e-8`** | **`7.628e-7`** | **`2.721e-6`** | **`42,852.87`** | **`0.213 s/次核调用`（`0.429 s 累计设备时间/Pose`，提速 `11.15×`）** | **PASS**（仅限旧输入 8 项设备 vs 自研 CPU FP64 一致性） |
| 第二轮多核向量化 `hybrid_df64`（**候选**） | `3.782e-5` | **`4.652e-4`** | `3.019e-6` | `8,014.27` | `0.0399 s/次核调用`（`0.0801 s 累计设备时间/Pose`） | **FAIL**（能量 `< 1e-4`，但梯度 `4.652e-4` 仍超 `1e-4` 4.65 倍） |

- **共享错误风险与已知旧导出缺陷坦承披露**：
  上述“PASS”仅验证了在旧版输入文件上 **Device Ascend C 算子与自研 CPU FP64 实现对相同 8 项能项输出一致**，**无法排除输入导出链或自研 CPU 参考本身与 PyRosetta 之间的共享错误，不能替代独立参考盲测**。离线红队审计已定位旧导出链存在 4 项确定性缺陷：① 对拉伸构象重新 `detect_disulfides` 误拆 `CYD` 为 `CYS`，造成 Pose 13/17 后产生 `+6` 原子偏移并导致后续 82 个 Pose 坐标错位；② 裸 `ScoreFunction()` 丢失 `talaris2014` `METHOD_WEIGHTS ref` 权重（固定偏移 `-74.59 REU`）；③ `CountPair` 漏裁 `bd == 4` 及相邻残基 `bb-bb` 对；④ 在 `A:516-522` 断环处误生成伪共价边。因此当前相对独立 PyRosetta Oracle 的直接盲测结果为 `FAIL`；本地修复脚本的 `--dry-run` 仅证明导出脚本语法与流程可执行，新版云端 v2 数据导出与独立参考验证待执行。
- **`hybrid_df64` 与查表 LUT 严控为候选路径（现有数据不足以认定合规或等价）**：
  - `twosum`（`max_grad = 3.333e-2 REU/rad`，超 `1e-4` 333 倍）与第二轮多核向量化 `hybrid_df64`（`grad9A = 4.652e-4 REU/rad`）实测均表明：**单点能量误差小于 `1e-4 REU` 不能证明梯度精度达标，更不能证明 L-BFGS 优化轨迹、线搜索求值次数或收敛停止点不变**。
  - 因此 `hybrid_df64` 与 `Etable/Elec` 查表 LUT 目前仅作为**候选加速方案**（全路径 `df64` 作为精确基线完整保留）。在决定是否采用任何候选路径前，我们承诺在非病原 `1BRS` 上完成严格的 **2×2 独立消融**（`① 全精度解析 DF64` / `② 仅改精度` / `③ 仅改查表 LUT` / `④ 精度与查表同启`），除报告同输入能量与梯度误差外，**必须完整报告 L-BFGS 求值次数、停止原因（stopping reason）与最终目标值差异**。
  - **初略算力边界估算口径说明**：按当前微基准算力（`Vec DF64 = 173.636 GFLOPS`）、第二轮实测 `df64` 单次核调用 `0.213 s`（`B=1`，8 项核）及假设 Stage D 平均每条最小化轨迹 65 次求值（`3,500 × 65 = 227,500` 次求值）的粗略算力估算：现有 `B=1` 吞吐与 `5,565.3 s` 仍有显著差距，但该估算受大 `B` 批量扩展效率、尚未接入的 10 项能项开销及双流重叠增益共同制约；因此在全 18 项端到端实测前，不对 `df64` 耗时下限或 BD-623 最终墙钟作提前断言或承诺，仅锁定官方硬指标 `wall_time_s <= 5,565.3 s`（`>= 10.0×`）。最终精度路径选择取决于上述 2×2 消融结果、真实全 18 项端到端实测以及社区评审对中间计算精度的书面确认。

### 算子规划与硬件匹配度（基于 950PR 实测 `UB = 192 KB`、90% 安全线 `172.8 KB`）

旧版 K2 循环结构（`for(ai)` 在外、`for(nb)` 在内）每次仅搬入单个邻居残基约 `16–24` 个原子，相对 **单次 64-lane FP32 向量宽度** 仅占 **`25.0%–37.5%`**（`16–24 / 64`），相对 **256-atom 超级块打包目标容量** 仅占 **`6.25%–9.375%`**（`16–24 / 256`）。第二轮多核向量化重构通过 256-Atom 紧致打包与多核负载拆分提升向量与核间利用率：

| 算子模块 | 计算特征 | 950PR 硬件映射与源码实算单连续 `ub_pool_`（`TQue=0`）预算 |
| --- | --- | --- |
| **Kernel 1 (`npu_backrub_mc_batch`)** | 35,000 步串行依赖、单步仅局部 ~17.7 残基改变 | 按 `traj_id` 均分，带 `res_is_cutpoint` 守卫与 `[B, max_shell]` + `shell_cnt[B]`；动残基提至循环外 UB 驻留 + 256-atom 邻居超级块；单连续 `ub_pool_`（`49 + 2` slots），UB 占用 **51.0 KiB (26.6%)** |
| **Kernel 2 (`npu_eval_energy_and_grad_batch`)** | 全蛋白邻域双循环 + 原子归约 + `F1/F2` 树规约 | 循环翻转（`nb` 外、`ai` 内）+ 256-Atom 紧致打包 + UB 常驻 `atom_params` + 32 核并行 16-DOF 树规约；单连续 `ub_pool_`（`80` slots），UB 占用 **80.0 KiB (41.7%)** |
| **Kernel 3 (`npu_rotamer_ig_batch`)** | 1-body/2-body 旋聚体坐标与交互能构建 | Stage-3a/3b 包围球无损剪枝 + 100% `PIPE_V` 256-atom 向量化 + `rot_pro_pucker/tautomer`；单连续 `ub_pool_`（`42` slots），UB 占用 **42.0 KiB (21.9%)** |

## 算子实现

### 实现方案

#### 3.2.1 Host 侧设计（24 核严格限核、ACL Event 分阶段/函数级时间线与纯 Host 加速）

1. **资源锁定与反静默降级**：校验 `os.sched_getaffinity(0)` 核数 `<= 24`，严格限制内部 Worker 线程、BLAS 线程与 OpenMP 线程数 `<= 24`；校验 `active_backend in ("ascend_c", "triton_ascend")`，并透传 7 档 `--precision-mode`（`auto / fp32 / twosum / df64 / hybrid_df64 / fp64 / fp32_fp64`，默认锁定 `auto`）。
2. **Host Tiling、整批打包与纯 Host 热点消除**：
   - 将独立轨迹按同一突变位点聚集组批，Stage B 复用 K1 原生 `shell_is_per_traj=1` + `shell_cnt[B]` 整批下发（Philox RNG 零偏差）；结合 950PR 实测 DMA 带宽（`B=35..350`：H2D `36.59→51.50 GB/s`，D2H `46.78→55.86 GB/s`，D2D `1,028→1,450 GB/s`），在 Stage C 强制子批上限 `B_pack <= 35`；
   - 针对第二轮 `1BRS` 金丝雀实测暴露的 `host_prep_s = 9.2045 s`（占总墙钟 `43.0%`）瓶颈，已完成纯 Host 向量化与无 GIL 加速（零物理变化）：① `AtomTree` DAG 分层全批量 Rodrigues 正向运动学 `vectorized_torsions_to_coords`；② 向量化 CSR `reduceat` 约束梯度投影与无 CA 子树精确早退；③ BLAS DGEMM 质心归零 + 批内共享骨架帧去重 `build_verlet_neighbor_list`；④ 向量化 `_build_rotamer_library_subbatch`；⑤ 256-counter 块缓冲 `PhiloxStream` 与严格隔离至源码树外 `/tmp/rosetta_flex_ddg_build` 编译的纯 Host C++17 + OpenMP（`<= 24` 核）`MultiCoolAnnealer(states=6)` 加速器（待下一轮 950PR 上机实测验证实际端到端压缩效果）。
3. **ACL Event 8 维时间线、分阶段/函数级埋点与部分失败隔离**：
   - 采集 8 维互斥耗时（`host_prep_s, h2d_s, npu_enqueue_s, npu_device_exec_s, d2h_s, sync_wait_bubble_s, lbfgs_host_s, io_flush_s`，其中净 `sync_wait_bubble_s = max(0, sync_blocking_s - npu_device_exec_s)` 严格扣除设备执行重合窗，保留 `sync_blocking_s` 参考字段）、5 阶段 `stage_breakdown` 与 10 子桶函数级 `host_prep_breakdown`，写入 `run_summary.json["async_timeline"]`，并诚实计量与 `wall_time_s` 之间的未归因残差。
   - 严格校验唯一 `(mut_idx, traj_idx)` 齐备后，按临时文件 + `os.replace` 写入 `results.csv` 与 `run_summary.json`；中途失败仅输出 `.partial` + `"status": "FAILED_PARTIAL"` 与非零退出码。双文件替换窗口一致性将通过 `run_id + results_sha256` 绑定校验及故障注入测试进一步闭环。

#### 3.2.2 Kernel 侧设计（Ascend C 算子与 Phase 2B 攻关路线图）

1. **单连续 `ub_pool_`（`TQue=0`）无队列内存布局**：全核采用单块连续 `VECCALC ub_pool_` 取代 `VECIN/VECOUT TQue` 队列（规避 CANN 9.2.2 硬件同步事件槽位耗尽风险），严格控制 UB 峰值 `<= 90%`（当前源码实测最高 K2 仅 **80.0 KiB / 41.7%**），编译产物统一输出至源码树外构建目录（默认 `/tmp/rosetta_flex_ddg_build`，由 `ROSETTA_FLEX_DDG_BUILD_DIR` 控制），绝不污染开源源码树。
2. **Kernel 1（增量 MC 核心）**：内置 `Philox 4x32-10` 与 `res_is_cutpoint` 断链保护，仅遍历动残基 Verlet 邻域计算 6.0 Å `ΔE`，支持 `[B, max_shell]` 稠密批次与 `shell_cnt[B]`。
3. **Kernel 2（全蛋白能量与 `F1/F2` 解析梯度核心）**：切换 `MODE_MIN_CST_9A`（9.0 Å + CA 无 1/2 约束）与 `MODE_SCORE_6A_TERMS`（6.0 Å + 7 项分子间拆分，支持 `move_chain_id` 整链平移）；显式传递 `nnz_subtree` 防越界，完整包含 `w_sol * d_sol_dr`。
4. **Kernel 3（旋聚体交互图核）**：Bridge 完整传递 `rot_atom_charge` 与 `rot_atom_type`（零空指针），支持 `rot_pro_pucker` / `HIS_D` 互变异构及可关闭 `shared_nonmut_cache`；当前已完成 Stage-3b `ComputeTwoBodyPair` 100% `PIPE_V` 256-atom 向量化与无损包围球剪枝，Phase 2B 持续扩展至满量 BD-623 `-ex1 -ex2` 旋聚体库与剩余 10 项能项。
5. **当前原型实测基线 → Phase 2B 攻关路线图**：
   - **已达成**：K1/K2/K3 在 `Ascend950PR_9579`（CANN 9.2.2）全链路真机跑通；第二轮多核向量化重构将 100-Pose 旧输入 8 项 `df64` 设备耗时由 `477,757.23 ms` 压至 `42,852.87 ms`（**`11.15×`**），将 `1BRS` 金丝雀总墙钟由 `129.57 s` 压至 `21.4233 s`（**`6.05×`**，其中 `npu_device_exec_s` 由 `117.94 s` 降至 `9.89 s` / **`11.93×`**）。
   - **Phase 2B 主攻任务**：① 重导修复后无缺陷的 `v2` 参数包与独立参考数据集，并按下方 18 项独立验证矩阵逐项补齐剩余 10 项 `talaris2014` 物理项（`fa_intra_rep`, 4 类 `hbond_*`, `rama`, `omega`, `fa_dun`, `p_aa_pp`, `yhh_planarity`）及 `CountPair`（`1-2/1-3/1-4/1-5` 与相邻 `bb-bb`）；② 在非病原 `1BRS` 上完成 `全精度解析 DF64 / 仅改精度 / 仅改 LUT / 两者同启` 2×2 消融（含 L-BFGS 求值次数/停止原因/最终目标值），并验证纯 Host 加速在真机上的收益与 8 维残差分解；③ 完成 BD-623 全量 `50×35×35,000` 实测、多隐藏种子复测与 `B ∈ {32, 64, 128, 175}` 标定，达成官方验收硬指标 `wall_time_s <= 5,565.3 s` 与分层统计精度门控。

## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Ascend 950PR（单卡，`Ascend950PR_9579` 实测通过，CANN ≥ 9.0.0 / 实测 `9.2.2`） | √ |
| 主机侧约束 | 固定 24 核 CPU（`taskset -c 0-23`），32 GiB RAM 下 Stage C 严控 `B_pack <= 35` |

## 算子约束限制

1. **协议与参数约束**：仅面向全原子蛋白复合物体系（支持标准 20 AA + `CYD` + `HIS_D`，无非标准 `HETATM` 配体），力场固定为 Rosetta `2026.29 (80a0635615)` `talaris2014` `17+1=18` 项（含 `yhh_planarity=0.625`、`6.0 Å` / `9.0 Å` 双截断）。
2. **规模对齐约束**：原子维向上对齐至 32 倍数；DMA/UB 切块满足 32B 对齐；Stage C 子批强制 `B_pack <= 35`。
3. **数值精度约束**：`Ascend950PR_9579` AICore 不支持原生 `double`（`native_aicore_fp64_supported=false`）；旧 100-Pose 实测表明 `fp32`、`twosum`（`max_grad=3.333e-2 REU/rad`）及当前候选版 `hybrid_df64`（`grad9A=4.652e-4 REU/rad`）均未通过 `< 1e-4` 团队单点门禁，目前仅全路径 `df64` 在旧输入 8 项设备一致性测试中达到 `< 1e-4`。后续任何精度/查表候选路径须经 `1BRS` 2×2 消融（含 L-BFGS 轨迹与停止点验证）及社区评审书面确认后方可启用。

---

# 可维可测分析

## 精度标准/性能标准

### 1. 分层验收标准与已验证实测状态

| 验收层级与维度 | 描述与已验证实测状态 | 标准来源 |
| --- | --- | --- |
| **竞赛官方统计精度**（BD-623 终验硬指标） | 对标 48 核 Rosetta `2026.29 (80a0635615)` 参考真值：大效应组（15 个，`\|ddG_ref\| > 1.0`）中位相对误差 **`< 5%`**；小效应组（35 个）全部 **35/35** 满足 `\|ddG_mean - ddG_ref\| < 1.0 * std_ref`（`max σ < 1.0`）；50/50 突变、`nstruct_done=35`、`backrub_trials=35000`、`abs(ddG_residual) <= 0.01`、多隐藏 `--seed` 稳定通过（**状态**：待 Phase 2B 全 18 项齐备后全量实测） | 任务书 §3.2 & `verify_bd623.py` |
| **竞赛官方端到端性能**（BD-623 终验硬指标） | 24 核 CPU（`taskset -c 0-23`）+ 单卡 950PR 完整 50×35×35,000 端到端 **`wall_time_s <= 5,565.3 s`（加速比 `>= 10.0×`）**（**状态**：待 Phase 2B 全 18 项齐备后实测，当前不作未实测承诺） | 任务书 §3.3 |
| **团队内部单点数值门禁**（非官方统计门槛） | 逐项能量 `< 1e-4 REU`、AtomTree 解析梯度 `< 1e-4 REU/rad`。**已验证状态**：仅在旧版输入上完成 8 项算子对自研 CPU FP64 的设备一致性测试（第二轮多核向量化 `df64`：`e6A=5.529e-8 REU`, `grad9A=7.628e-7 REU/rad`, `k1=2.721e-6 REU`, `42,852.87 ms / 201 calls`）；相对独立 PyRosetta Oracle 盲测因旧导出 4 项缺陷及待补 10 项目前为 `FAIL`，待 v2 导出与 Phase 2B 核实现后按下方 18 项矩阵独立验证 | 团队内部开发质量门禁 |
| **`1BRS` 非病原原型消融与时间线** | 已在 `Ascend950PR_9579`（CANN 9.2.2，24 核，`hw_event=True`）完成首轮基线 → 第二轮多核向量化（5×4×1,000，`twosum`）4 组合消融与 `B=4/8/20` 扫测：第二轮实测 `FF 21.4233 s`（`npu_device_exec_s=9.8859 s [46.1%]`, `host_prep_s=9.2045 s [43.0%]`, `h2d+d2h+enqueue+lbfgs+io=0.1608 s`, 净 `sync_wait_bubble_s=0.0009 s`, 未归因残差 `2.1712 s [10.1%]`）、`TF 19.1770 s (+2.2463 s)`、`FT 21.2760 s (+0.1473 s)`、`TT 19.0130 s (+2.4103 s)`，四路偏差 `0.000e+00 REU`，`factory_defaults_verified=True`；`B=4→8→20` 耗时 `25.3000 → 23.6465 → 21.4210 s`（第二轮 7 组 8 维合计覆盖 `89.4%–91.7%`、残差 `2.02–2.17 s [8.3%–10.6%]`；首轮基线扣除同步重合窗后绝对残差同量级 `2.08–2.27 s`，占总墙钟 `1.36%–2.06%`，覆盖 `97.9%–98.6%`） | 社区评审规范 & 架构设计约定 |
| **鲁棒性、负向入参及原子写盘** | 全仓离线单测 **127/127 PASS**：覆盖 §3.5 全量负向边界（31/31）、管线单测（26/26，含 10 子桶 `host_prep_breakdown` 与纯 Host 向量化等价验证）、Schema/GAM 校验（16/16）、核内与物理单测（42/42）、脏缓存指纹失效拦截及红队门控与静态全仓扫描（12/12，46 文件 0 违例 0 告警）。原子写盘：**单文件 `os.replace` 已验证；`results.csv` 与 `run_summary.json` 双文件替换窗口一致性待故障注入验证**（将引入 `run_id + results_sha256` 联合校验） | 任务书 §3.5 & 工程鲁棒性规范 |
| **内存标准** | 不涉及（任务书 §3.4 明确说明不涉及）。注：`1BRS` 小原型实测单进程峰值 RSS 为 `325.79–330.06 MiB`，**不以此直接外推 BD-623 满载 32 GiB 容量余量**，须在规模测试中实测全作业含子进程树峰值内存 | 任务书 §3.4 |

### 2. `talaris2014` 全 18 项独立验证矩阵设计表与盲测隔离纪律

- **盲测隔离纪律**：① 逐能项与解析导数调试严格仅在非病原 **`1BRS`** 体系上进行；② 现有 100-Pose 开发集保留作**内部回归集**；③ 另行留存一组完全不参与任何调试与参数调优的**独立盲测集**用于验收前独立抽检。
- 下表列出全部 17+1=18 项能项及 AtomTree 解析梯度的独立参考验证矩阵（当前旧输入存在前述 4 项已知导出缺陷，独立参考值与最差样本误差将在云端 v2 导出及 Phase 2B 核实现落地后以实测值逐行回填）：

| 能项 | 参考实现与版本 | 输入指纹（v2 导出后固化） | 独立参考值 | 误差单位 | 最差样本与误差 | 状态 |
| --- | --- | --- | --- | --- | --- | --- |
| `fa_atr` (`6Å` / `9Å`) | PyRosetta `2026.29` (`80a0635615`) | `v2_inputs_sha256 + v2_params_sha256` | 待 v2 导出回填 | `REU` | 待 v2 盲测回填 | 旧输入 8 项设备一致已过；待 v2 + CountPair 独立验证 |
| `fa_rep` (`6Å` / `9Å`) | PyRosetta `2026.29` (`80a0635615`) | `v2_inputs_sha256 + v2_params_sha256` | 待 v2 导出回填 | `REU` | 待 v2 盲测回填 | 旧输入 8 项设备一致已过；待 v2 + CountPair 独立验证 |
| `fa_sol` (`6Å` / `9Å`) | PyRosetta `2026.29` (`80a0635615`) | `v2_inputs_sha256 + v2_params_sha256` | 待 v2 导出回填 | `REU` | 待 v2 盲测回填 | 旧输入 8 项设备一致已过；待 v2 + CountPair 独立验证 |
| `fa_intra_rep` | PyRosetta `2026.29` (`80a0635615`) | `v2_inputs_sha256 + v2_params_sha256` | 待 v2 导出回填 | `REU` | 待 Phase 2B 回填 | 待 Phase 2B 阶段 A 核实现后独立验证 |
| `fa_elec` (`6Å` / `9Å`) | PyRosetta `2026.29` (`80a0635615`) | `v2_inputs_sha256 + v2_params_sha256` | 待 v2 导出回填 | `REU` | 待 v2 盲测回填 | 旧输入 8 项设备一致已过；待 v2 + CountPair 独立验证 |
| `pro_close` | PyRosetta `2026.29` (`80a0635615`) | `v2_inputs_sha256 + v2_params_sha256` | 待 v2 导出回填 | `REU` | 待 Phase 2B 回填 | 旧输入 8 项设备一致已过；待 Phase 2B 阶段 B NV 虚拟原子对齐验证 |
| `hbond_sr_bb` | PyRosetta `2026.29` (`80a0635615`) | `v2_inputs_sha256 + v2_params_sha256` | 待 v2 导出回填 | `REU` | 待 Phase 2B 回填 | 待 Phase 2B 阶段 C 核实现后独立验证 |
| `hbond_lr_bb` | PyRosetta `2026.29` (`80a0635615`) | `v2_inputs_sha256 + v2_params_sha256` | 待 v2 导出回填 | `REU` | 待 Phase 2B 回填 | 待 Phase 2B 阶段 C 核实现后独立验证 |
| `hbond_bb_sc` | PyRosetta `2026.29` (`80a0635615`) | `v2_inputs_sha256 + v2_params_sha256` | 待 v2 导出回填 | `REU` | 待 Phase 2B 回填 | 待 Phase 2B 阶段 C 核实现后独立验证 |
| `hbond_sc` | PyRosetta `2026.29` (`80a0635615`) | `v2_inputs_sha256 + v2_params_sha256` | 待 v2 导出回填 | `REU` | 待 Phase 2B 回填 | 待 Phase 2B 阶段 C 核实现后独立验证 |
| `dslf_fa13` | PyRosetta `2026.29` (`80a0635615`) | `v2_inputs_sha256 + v2_params_sha256` | 待 v2 导出回填 | `REU` | 待 Phase 2B 回填 | 旧输入 8 项设备一致已过；待 Phase 2B 阶段 B 6-DOF 精确对齐验证 |
| `rama` | PyRosetta `2026.29` (`80a0635615`) | `v2_inputs_sha256 + v2_params_sha256` | 待 v2 导出回填 | `REU` | 待 Phase 2B 回填 | 待 Phase 2B 阶段 B 双三次样条实现后独立验证 |
| `omega` | PyRosetta `2026.29` (`80a0635615`) | `v2_inputs_sha256 + v2_params_sha256` | 待 v2 导出回填 | `REU` | 待 Phase 2B 回填 | 待 Phase 2B 阶段 B 核实现后独立验证 |
| `fa_dun` | PyRosetta `2026.29` (`80a0635615`) | `v2_inputs_sha256 + v2_params_sha256` | 待 v2 导出回填 | `REU` | 待 Phase 2B 回填 | 待 Phase 2B 阶段 C Dunbrack 2010 实现后独立验证 |
| `p_aa_pp` | PyRosetta `2026.29` (`80a0635615`) | `v2_inputs_sha256 + v2_params_sha256` | 待 v2 导出回填 | `REU` | 待 Phase 2B 回填 | 待 Phase 2B 阶段 B 双三次样条实现后独立验证 |
| `ref` | PyRosetta `2026.29` (`80a0635615`) | `v2_inputs_sha256 + v2_params_sha256` | 待 v2 导出回填 | `REU` | 待 v2 盲测回填 | 旧输入丢失 `METHOD_WEIGHTS`；待 v2 导出后独立验证 |
| `yhh_planarity` (`w=0.625`) | PyRosetta `2026.29` (`80a0635615`) | `v2_inputs_sha256 + v2_params_sha256` | 待 v2 导出回填 | `REU` | 待 Phase 2B 回填 | 待 Phase 2B 阶段 B 核实现后独立验证 |
| `atom_pair_constraint` | PyRosetta `2026.29` (`80a0635615`) | `v2_inputs_sha256 + v2_params_sha256` | 待 v2 导出回填 | `REU` | 待 v2 盲测回填 | 旧输入 8 项设备一致已过；待 v2 动态锚点独立验证 |
| `AtomTree F1/F2 解析梯度` | PyRosetta `2026.29` (`80a0635615`) | `v2_inputs_sha256 + v2_params_sha256` | 待 v2 导出回填 | `REU/rad` | 待 Phase 2B 回填 | 旧输入 8 项设备一致已过；待全 18 项齐备后独立验证 |

### 3. 下一份规模性能报告必报指标清单

除单一起止点端到端总墙钟、8 维 ACL Event 时间线（含未归因残差）、5 阶段 `stage_breakdown` 与 10 子桶 `host_prep_breakdown` 外，下一份规模性能报告**必须完整报告以下 3 项指标**：
1. **整批打包实际墙钟**：24 核 CPU 争用下全量 3,500 次 `MultiCoolAnnealer(states=6)` 打包（含 IG 构建与回写）的实际墙钟耗时；
2. **最小化求值次数分布**：每次 L-BFGS 最小化求值次数的 **P50 / P95 / 最大值**（连同 `1BRS` 2×2 精度/查表消融的停止原因与最终目标值对比）；
3. **全作业含子进程树峰值内存**：整程运行期间（覆盖主进程、所有子进程及 OpenMP 线程池）的实际峰值常驻内存 RSS，不以 `1BRS` 小原型 `325.79–330.06 MiB` 代替 BD-623 容量验证。

## 兼容性分析

本模块为 `cann/bio-ops-molecule` 新增的端到端加速模块，标准交付目录为 `rosetta_flex_ddg/{README.md,build.sh,env/,pipeline/,kernels/,tests/}`。`1BRS` 原型工具链与 PyRosetta 导出工具均严格隔离于开源合入树之外；所有构建输出（含 Ascend C 算子与纯 Host 加速共享库）均位于源码树外构建目录（默认 `/tmp/rosetta_flex_ddg_build`），不含本地绝对路径、`.db3` 大文件或编译产物；Phase 3 开源合入前将剥离生产 CLI 的开发期 `--backend mock` 选项。
