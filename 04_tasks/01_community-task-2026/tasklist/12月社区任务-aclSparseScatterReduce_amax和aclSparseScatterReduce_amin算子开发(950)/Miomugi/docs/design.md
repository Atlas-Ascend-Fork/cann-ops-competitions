# aclSparseScatterReduce_amax 与 aclSparseScatterReduce_amin（Ascend 950）设计方案

## 需求背景

### 需求来源

12 月社区任务《aclSparseScatterReduce_amax 与 aclSparseScatterReduce_amin 算子开发（950）任务书》及随包 `test_cases/`（含官方 ATK 固定 200 条用例、随机 800 条 YAML、203 条冻结性能清单及 GPU 标杆 CSV）。设备接口与 Ascend C 实现提交至 `cann/ops-sparse`，Torch 后端分发与注册适配提交至 `Ascend/op-plugin`。

官方 `04_tasks/01_community-task-2026/docs/README.md` 索引目前尚未列出 12 月任务编号，本次按任务书完整目录名建立提交目录，不推断任务编号。本文为开发前设计计划，实测精度、性能、内存与评审结论将在 950PR 完成自验后补充，不倒填实测结果。

### 背景介绍

分段最大值（`amax`）与分段最小值（`amin`）用于图神经网络的邻居极值聚合、点云体素/局部区域特征提取与稀疏上下界统计。在稀疏不均衡分组、并列极值梯度平分、非有限值（NaN/Inf/±0）传播及非连续视图下，需要完整高效的 NPU 设备实现以支撑 PyTorch 2.10 原生 `torch.scatter_reduce` 训练与推理。本任务面向昇腾 950（DAV_3510 / 950PR 与 950DT），沿用同系列统一的五模式 `ops-sparse` C ABI 与 `op-plugin` 分发框架，独立导出 `aclSparseScatterReduce_amax` 与 `aclSparseScatterReduce_amin` 设备接口并打通函数式、`out=`、原地入口及一阶反向。

## 需求分析

### 需求描述

#### 1. 公共设备 C ABI（ops-sparse）

与同系列 `sum`/`mean`、`prod` 任务共用同一套张量描述符、上下文句柄、错误码和工作区查询契约，独立导出以下两个具名设备符号（严格保持大小写与后缀）：

```cpp
aclSparseStatus_t aclSparseScatterReduce_amax_GetWorkspaceSize(
    aclSparseHandle_t handle, const aclSparseTensorDesc_t* self,
    int64_t dim, const aclSparseTensorDesc_t* index,
    const aclSparseTensorDesc_t* src, bool include_self,
    const aclSparseTensorDesc_t* output, uint64_t* workspaceSize);

aclSparseStatus_t aclSparseScatterReduce_amax(
    aclSparseHandle_t handle, const aclSparseTensorDesc_t* self,
    int64_t dim, const aclSparseTensorDesc_t* index,
    const aclSparseTensorDesc_t* src, bool include_self,
    aclSparseTensorDesc_t* output, void* workspace, uint64_t workspaceSize);

aclSparseStatus_t aclSparseScatterReduce_amin_GetWorkspaceSize(
    aclSparseHandle_t handle, const aclSparseTensorDesc_t* self,
    int64_t dim, const aclSparseTensorDesc_t* index,
    const aclSparseTensorDesc_t* src, bool include_self,
    const aclSparseTensorDesc_t* output, uint64_t* workspaceSize);

aclSparseStatus_t aclSparseScatterReduce_amin(
    aclSparseHandle_t handle, const aclSparseTensorDesc_t* self,
    int64_t dim, const aclSparseTensorDesc_t* index,
    const aclSparseTensorDesc_t* src, bool include_self,
    aclSparseTensorDesc_t* output, void* workspace, uint64_t workspaceSize);
```

逻辑参数序列固定为 `(handle, self, dim, index, src, include_self, output)`，支持独立输出与合法 `output == self` 原地别名。

#### 2. PyTorch 2.10 ATen 后端注册（op-plugin）

在统一的 `aten::scatter_reduce.two`、`aten::scatter_reduce.two_out`、`aten::scatter_reduce_.two` NPU 分发注册中接入 `reduce="amax"` 与 `reduce="amin"` 分支，路由至对应的两个 `aclSparse` 设备入口，确保 `torch.scatter_reduce`、`Tensor.scatter_reduce` 与 `Tensor.scatter_reduce_` 前反向均在 NPU 执行，无 CPU 回退。

### 需求拆解

1. 在 `ops-sparse` 实现并导出 `aclSparseScatterReduce_amax` / `aclSparseScatterReduce_amin`，共享统一的索引寻址、比较、掩码与工作区框架。
2. 覆盖 `float32`、`bfloat16`（必验）及按冻结 PyTorch 2.10 支持情况表允许的 `float16`、`float64`、有符号/无符号整数、bool 等合法组合（保留非法组合如不支持类型的错误契约）；覆盖 0D 标量、三维及更高维、正负 `dim`、连续与合法非连续 strided 视图。
3. 实现完整一阶反向（`grad_self`、`grad_src` 独立与联合求导），严格对齐 PyTorch `v2.10.0` `FunctionsManual.cpp` 的并列极值梯度平分规则（含 `self` 等于极值且 `include_self=False` 时计入分母后清零的冻结边界行为）。
4. 通过官方 ATK 固定 200 + 随机 800（原生与 Torch 各一套）、203 条冻结性能用例（逐例前/反向 `GPU/NPU >= 0.3`）及 HBM 额外峰值 / L2（112 MiB）内存门槛。

## 详细设计

### 算子分析

#### 数学公式

对 `index` 的每个有效位置 $p$，映射到目标位置 $q$（$q_{\text{dim}} = \text{index}[p]$，其余维与 $p$ 相同），设 $S(q) = \{p \mid \text{map}(p) = q\}$，$R \in \{\max, \min\}$：

- **前向**：
  - 当 $S(q) = \varnothing$：$\text{output}[q] = \text{self}[q]$；
  - 当 $S(q) \ne \varnothing$ 且 `include_self=False`：$\text{output}[q] = R_{p \in S(q)}(\text{src}[p])$；
  - 当 $S(q) \ne \varnothing$ 且 `include_self=True`：$\text{output}[q] = R(\text{self}[q],\, R_{p \in S(q)}(\text{src}[p]))$。
- **一阶反向**（冻结至 PyTorch `v2.10.0` `scatter_reduce_backward` 语义，`src.shape == index.shape`）：
  - 令 $M_{\text{src}}(p) = \mathbb{I}[\text{src}[p] == \text{output}[q]]$，$M_{\text{self}}(q) = \mathbb{I}[\text{self}[q] == \text{output}[q]]$；
  - 对 `include_self=False` 且被命中的位置 $q$，按照冻结 PyTorch `v2.10.0` 规则，先统计总平分计数：
    $$N(q) = M_{\text{self}}(q) + \sum_{p \in S(q)} M_{\text{src}}(p)$$
    对每个源位置 $p$：$\text{grad\_src}[p] = M_{\text{src}}(p) \cdot \frac{\text{grad\_output}[q]}{N(q)}$；
    对目标位置 $q$：
    - 若 $q$ 未命中：$\text{grad\_self}[q] = \text{grad\_output}[q]$；
    - 若 $q$ 被命中且 `include_self=False`：$\text{grad\_self}[q] = 0$（注意当 `self=[2], src=[2,2], index=[0,0], grad_out=1` 时 $N(0)=3$，$\text{grad\_src}=[1/3, 1/3]$，$\text{grad\_self}=[0]$，严格复现冻结行为）；
    - 若 $q$ 被命中且 `include_self=True`：$\text{grad\_self}[q] = M_{\text{self}}(q) \cdot \frac{\text{grad\_output}[q]}{N(q)}$。

#### 特殊值与符号零处理

- 严格对齐固定 PyTorch 2.10 CPU 传播规则：任一参与比较的输入为 NaN 时输出为 NaN（`include_self=False` 下被命中位置的 `self=NaN` 不参与比较，不得污染结果）；`+Inf`/`-Inf` 参与极值比较并保留精确符号；未命中位置原样保留 `self`（含 NaN/Inf/±0）；相同数值的正负零按冻结规则与比较器契约核对。

### 算子实现

#### Host 侧校验与 Tiling 策略

1. **校验与分发**：校验 `handle`/stream、device 一致性、`dim` 归一化与越界、dtype 支持情况表、形状约束、`out` 别名/内部重叠与 resize 规则；空 `index` 时零归约短路直接保留 `self`。
2. **维数泛化与非连续支持**：基于 `int64` 的 `(shape, stride, storage_offset)` 通用多维索引计算支持任意合法维数（含 0D、3D+ 与非连续视图），避免在 Host/设备强制全量 `contiguous()` 拷贝拉高额外 HBM 峰值。
3. **Ascend 950（DAV_3510）分桶路由**：
   - **Path A（小/中规模通用路径 — 950 SIMT 融合极值核）**：利用 Ascend 950 SIMT 线程级随机访存与整数/浮点位编码比较交换（CAS / 硬件原子极值），以单比特有序整型映射（FP32/BF16/FP16 IEEE-754 有序整数转换 + NaN 粘性传播规则）实现无锁极值原子归约，同步记录命中标记 `hit(q)`，在极少（1–2 个）kernel 内完成前向，确保 P-001（GPU 56.0 µs）等小规模稳过 0.3× 门槛。
   - **Path B（行内归约 / 高维局部轴 — 片上分块归约核）**：针对 P-003（`[16, 4095, 64] -> [16, 257, 64], dim=1`）等中/高维轴，按外层切片并行，单核/线程组在片上局部缓冲内完成极值比较与命中标记后一次性写回 GM，几乎零 GM 原子冲突与额外工作区。
   - **Path C（高重复长尾冲突 — 局部预归约 + 合并核）**：针对 P-002（`[65536, 64] -> [4096, 64], dim=0` 少数分组大量重复索引，GPU 前向 1044 µs），采用线程束/块内预归约后再更新全局极值，显著降低热点地址 CAS 重试，兼顾吞吐与低内存。

#### 一阶反向 NPU 融合设计

- 在 `src.shape == index.shape` 且合法浮点输入下，提供 NPU 全链路反向（优先复核 PyTorch Autograd 依赖在 950PR 的实际执行，并用专用低开销融合反向核覆盖比较掩码、命中计数 $N(q)$、`grad_self` 掩码清零与 `grad_src` 分发）：
  1. 核内一次遍历计算每个 $q$ 的平分计数 $N(q)$（按 PyTorch 2.10 规则包含 $M_{\text{self}}(q)$）与命中标志 `hit(q)`；
  2. 分别高效产出 `grad_self` 与 `grad_src`，避免多次临时大张量（如完整 bool 掩码 + 多次 `gather`/`scatter_add` 副本）造成 HBM 额外峰值暴涨，同时把 P-001 反向（GPU 42.1 µs）和 P-002 反向（GPU 321.1 µs）压在极低 kernel 耗时内。

#### 内存与工作区控制

- `amax`/`amin` 前向无需类型升精度累加缓冲：当 `include_self=True` 时，可直接在目标精度输出缓冲（或按 `output == self` 语义安全缓冲）执行极值更新，workspace 接近 0；当 `include_self=False` 时，仅需 `1 bit/elem` 或 `uint8` 命中标志（规模仅为 `self.numel()` 字节级），远小于 `max(16 MiB, 1.5 × GPU 额外峰值)` 及 `min(112 MiB, ACL_DEV_ATTR_L2_CACHE_SIZE)` 上限。
- 对物理 I/O > 500 MiB 的大用例，通过沿外层非归约维流式分片将工作区严格控制在 L2 预算内，并输出完整工作区计算公式与 native + 框架分配追踪。

### 支持硬件

| 硬件平台 | 架构代际 | 本次自验证计划 |
| --- | --- | --- |
| Ascend 950PR | DAV_3510 (arch35) | 正式功能、ATK 精度、203 条性能与内存全量实测 |
| Ascend 950DT | DAV_3510 (arch35) | 保持二进制与接口架构兼容；未实测部分如实标注 |

### 算子约束限制

- 严格按 PyTorch 2.10 冻结支持情况表拒绝不支持的 dtype（如复数 `complex` 等）和非法 shape/stride/重叠/越界索引。
- 反向并列极值梯度平分严格复现 PyTorch `v2.10.0` `FunctionsManual.cpp#L6754-L6772` 的计数行为，不擅自修改语义。

## 可维可测分析

### 精度与边界验证

| 验收项 | 覆盖范围与验收标准 | 标准来源 |
| --- | --- | --- |
| 原生与 Torch ATK 精度 | 各运行固定 200 条 + 现场生成随机 800 条（`python -m atk case/task`），覆盖 `amax`/`amin`、两种 `include_self`、三类入口、合法 dtype 与维数、独立与联合求导 | 任务书 §3.2 |
| 数值验收门槛 | 整型/bool 逐元素完全一致；有限浮点前向核对所选极值；反向梯度满足 FP32 `2^-13`、BF16 `2^-7`、FP16 `2^-10`、FP64 `2^-24` 混合容差（匹配率 ≥ 0.99 且最大有限绝对误差 ≤ `max(base, 32*ULP)`） | 任务书 §3.2、混合容差标准 |
| 代表场景与专项 | ACC-001（`[1024,32]->[37,32]` 每列独立索引）、ACC-002（`[513,17]->[41,17]` 并列极值含 `self=[2],src=[2,2],index=[0,0]` → `grad_self=[0],grad_src=[1/3,1/3]`）、ACC-003（`[7,19,33]->[7,11,33]` 高维非连续与 NaN/Inf/±0） | 任务书 §2.1 / §3.2 |

### 性能与内存验收

- **性能标准**：运行冻结 203 条 `official_performance.json`（含 P-001 FP32 amax 56.03/42.15 µs、P-002 BF16 amin 原地 1044.31/321.06 µs、P-003 FP32 amax 3D out 238.55 µs 及 200 条扩展），预热 ≥ 10 次、采样 ≥ 30 次取中位数，逐例前/反向满足 `GPU Kernel 中位数 / NPU Kernel 中位数 >= 0.3`，并提交 `_dispatch_dump_table` 与 NPU profiler 无 CPU 回退证据。
- **内存标准**：核验输入准备基线、实际峰值与额外峰值，满足 `<= max(16 MiB, 1.5 × GPU 额外峰值)`；`> 500 MiB` 专项通过 `--memory-only` 满足真实峰值 `<= 1.5 × GPU` 或 `workspace <= min(112 MiB, ACL_DEV_ATTR_L2_CACHE_SIZE)`，附 `ACL_DEV_ATTR_L2_CACHE_SIZE` 实测字节数。

### 兼容性分析

本任务复用与 `sum`/`mean` 一致的 `ops-sparse` 公共 ABI 与 `op-plugin` `aten::scatter_reduce` 统一分发框架，新增 `amax`/`amin` 两个具名导出符号，不破坏既有模式路径，并支持多模式回归验证。
