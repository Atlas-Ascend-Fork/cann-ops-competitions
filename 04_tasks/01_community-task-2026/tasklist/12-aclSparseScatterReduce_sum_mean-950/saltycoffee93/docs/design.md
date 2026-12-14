# aclSparseScatterReduce_sum / aclSparseScatterReduce_mean 算子设计文档

# 需求背景（required）

## 需求来源

12 月社区任务「aclSparseScatterReduce_sum / aclSparseScatterReduce_mean 算子开发（950）」。设备接口声明、导出、实现与测试合入 [ops-sparse](https://gitcode.com/cann/ops-sparse)；Torch 适配提交 [op-plugin](https://gitcode.com/Ascend/op-plugin) 既有 `scatter_reduce` 后端实现和注册配置；如需新增通用融合设备算子，将相关 ACLNN 接口与 Ascend C 实现提交 [ops-nn](https://gitcode.com/cann/ops-nn) 并注明仓间依赖与版本。设计文档提交至 cann-ops-competitions tasklist。

## 背景介绍

### 算子功能定位

| 接口 | 对标 | 作用 |
| --- | --- | --- |
| `aclSparseScatterReduce_sum(handle, self, dim, index, src, include_self, output)` | `torch.scatter_reduce(..., reduce="sum")` | 按 index 将 src 散射进 self 的 dim 维切片，逐位置求和归约 |
| `aclSparseScatterReduce_mean(handle, self, dim, index, src, include_self, output)` | 同上 `reduce="mean"` | 同上，按参与元素个数求均值（分母 = `count(q) + int(include_self)`） |

本任务同时统一五模式（amax/amin/prod/sum/mean）的公共接口约定与分发归属（§1）。

### 业界对标

PyTorch 2.10.0（冻结）`aten::scatter_reduce.two` 的 sum/mean 分支。环境事实（任务书 §3.1）：现环境 `scatter_reduce.two_out` 的 `mean, include_self=False` 路径回退 CPU；`index_add` + 计数 + 相除组合已过 FP32/BF16 前向和 grad_src 复核——设备路径须消除该 CPU 回退。

### 工程形态

ops-sparse 公共设备接口（统一 Tensor 描述、公共 ABI、错误码、当前流约定）+ Ascend C kernel（950，arch35）。Torch 侧注册原生 `scatter_reduce` NPU 后端，覆盖 `aten::scatter_reduce.two`、`.two_out`、`_.two` 三入口，`reduce` 由 Torch 适配映射到对应入口。仓内近亲：`sparse/scatter/`、`sparse/gather/`（描述符/上下文/适配层骨架）；仓内无 scatter_reduce 实现，归约语义新写。

### 接口规格

```cpp
aclSparseScatterReduce_sum(handle, self, dim, index, src, include_self, output)
aclSparseScatterReduce_mean(handle, self, dim, index, src, include_self, output)
```

约束（§2.1/§2.4）：`self/src/output` dtype 一致，`index` int64，同 device；三者维数一致，`index.size(d)≤src.size(d)`，非归约轴 `index.size(d)≤self.size(d)`，索引 ∈ `[0, self.size(dim))`；正负 `dim`、零维、空 index、非连续 strided 均支持。`output` 为可写设备缓冲，原地模式按合法别名关联 `self`；两种 `include_self` 均必须支持。

### 数学公式

- 前向：`sum: output[q] = self[q]·int(include_self) + Σ src[p], p ∈ S(q)`；`mean: output[q] = output_sum(q) / (count(q) + int(include_self))`。空分组与未命中位置保留 `self[q]`；`include_self=False` 只排除命中位置的初值。
- 一阶反向（`src.shape==index.shape`、浮点合法输入）：`grad_src[p] = grad_output[q(p)] / (count(q)+int(include_self))`（mean）或 `grad_output[q(p)]`（sum）；`grad_self[q]` = 未命中保留上游梯度、命中置零（include_self=False），sum 下命中即上游梯度；`index` 不求导。

# 需求分析（required）

## 需求描述

以 Ascend C 维护 sum/mean 两个设备归约入口：多 dtype 前向（FP32/BF16 必验）+ 一阶反向，经 op-plugin 注册原生 NPU 后端并消除 mean 的 CPU 回退，混合容差精度，203 条冻结性能用例 GPU Kernel 中位比 ≥0.3。

## 需求拆解

| # | 必须回答 | 本算子结论 |
| --- | --- | --- |
| 1 | 数学定义 | 分组求和/求均值归约（分母含 include_self）+ 线性反向 |
| 2 | 接口原型 | 两入口统一 ABI 七参数序（§2.3） |
| 3 | 参数规格 | §2.4 逐参表；维数/索引/别名约束见详细设计 |
| 4 | 支持数据类型 | FP32/BF16 必验；其余基线合法 dtype 逐项入支持情况表并保留错误语义 |
| 5 | 目标芯片 | 950PR / ascend950，arch35 |
| 6 | 精度要求 | FP32 `atol=rtol=2^-13`、BF16 `2^-7`，匹配率 ≥0.99；CPU 参考升 float64 计算；BF16 梯度用升精度 Golden，记录重复累加次序影响（§3.2/§7） |
| 7 | 性能预期 | 203 条冻结用例 `GPU Kernel 中位 / NPU Kernel 中位 ≥ 0.3`，预热 ≥10、采样 ≥30（§3.3） |
| 8 | 代码架构选型 | 前向：index_add 形态的分组求和（FP32 原子加，BF16 升精度累加）+ mean 除计数；反向：sum 直通 scatter_add，mean 加分母乘法；复用 scatter/gather 工程骨架，已核对环境组合路径 |
| 9 | 评测来源 | ATK 固定 200 + 随机 800（原生与 Torch 各一套）+ 3 个 ACC 场景两 dtype 变体；性能 `official_performance.json` 203 条；Segment 模型 80 步 AMP 训练验收（§3.5） |

# 详细设计（required）

## 算子分析

### 支持数据类型

前向：FP32/BF16 必验（CPU 参考升 float64）；其余基线合法 dtype 逐项入支持情况表。反向：浮点合法输入，BF16 梯度升精度 Golden。

### 支持形状

与 amax/amin/prod 同构：self/index/src/output 同维；`index.size(d)≤src.size(d)` 全轴、非归约轴 `≤self.size(d)`；覆盖零维、一维、二维及三维以上、连续与非连续布局、各切片不同索引（二维以上）。

## 算子实现

### 实现方案

#### 总体架构与数据流

前向：

1. **Init/Scatter kernel**：output 初始化（include_self=True 并入 `self[q]`，否则命中位置清零、未命中保留 `self[q]`）；随后按 src 元素并行，`q=index[p]` 分组累加（FP32 原子加；BF16 以 FP32 累加平面中转，写回时降精度）。
2. **Mean 除法 kernel**：计数平面（int64/分组）+ `int(include_self)` 作分母，逐分组一次除法；count+include_self=0 的空分组不除（保留初值约定）。

反向：

1. sum：`grad_src` 直通 scatter_add（每元素 `grad_output[index[p]]` gather 后写出）；`grad_self` 按命中掩码赋值。
2. mean：在 scatter_add 后按分母逐元素除（`grad_src[p] = grad_out[q]/denom(q)`）；分母平面与前向共享计数。

数据流：GM(self/src/index) → UB tile → 累加/除法 → GM(output/grad)；BF16 中转平面走 GM workspace。

#### host 侧设计

- **分核策略**：前向按 src 元素量满核切分；反向按元素量切分，计数平面在前向/反向间复用。
- **数据分块与内存**：workspace = 计数平面（int64）+ BF16 累加中转平面（仅 BF16 路径）；非连续输入按 strides 索引，避免整张拷贝。
- **tilingkey 规划**：dtype × include_self × sum/mean × 空分组档。
- **数据检测**：handle/device → dtype 组合 → 维数与索引关系 → dim 越界 → 空张量全元数据 → 别名/重叠与版本计数（原地按 PyTorch 叶子张量约束）；校验顺序与冻结基线一致。

#### kernel 侧设计

- 累加顺序：FP32 原子加不保证顺序（与 PyTorch CPU 确定性开关契约一致，开启确定性时按冻结规则拒绝或走可重复路径，报告所选规则）；BF16 升精度累加消除次序误差主项。
- 原地入口（`scatter_reduce_`）直接以 self 为 output，走同一 kernel 别名模式；函数式输出独立分配；每次原地测量恢复相同初始值。
- profiler 证据覆盖前向累加与反向 gather/除法全部设备任务（§2.2）。

#### 性能优化要点（终态）

- sum 路径即 index_add 形态（环境已验证其可行性与性能形态），mean 增益仅一层计数平面 + 一次除法，开销占比小。
- 性能门槛：203 条冻结用例逐例 GPU/NPU Kernel 中位比 ≥0.3（代表基线：P-001 mean FP32 前向 23.6µs / 反向 26.3µs）。本机 NPU 冒烟未通过（PREWARM: INVALID），上板数字**未在本机实测**，以官方验收环境为准。
- 内存：NPU 额外峰值 ≤ max(16 MiB, 1.5×对照)；>500 MiB 二选一（≤1.5×GPU 或 workspace ≤112 MiB=L2 容量），统计含中转平面与 workspace/L2 证据。

## 支持硬件

| 支持的芯片版本 | 涉及 |
| --- | --- |
| Atlas 950PR（ascend950，arch35） | ✅ 本任务目标 |
| Atlas A2/A3（arch22） | ❌ 不涉及 |

## 算子约束限制

- 反向支持范围 `src.shape==index.shape`、浮点输入；`index` 不求导。
- mean 空分组（count=0 且 include_self=False）保留初值约定，不执行除法。
- 确定性开关遵循冻结 PyTorch/torch_npu 契约；`out=` 在启用梯度记录且输入需要梯度时按框架规则报错。

# 可维可测分析（required）

## 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度标准 | FP32/BF16 混合容差（2^-13 / 2^-7），匹配率 ≥0.99；CPU 参考升 float64；BF16 梯度升精度 Golden + 累加次序记录 | 任务书 §3.2/§7 |
| 性能标准 | 203 条冻结用例逐例 GPU/NPU Kernel 中位比 ≥0.3；kernel 为主、Event 仅参考 | 任务书 §3.3 |
| 内存标准 | 额外峰值 ≤ max(16 MiB, 1.5×对照)；>500 MiB 二选一路线，含 workspace/L2 证据 | 任务书 §3.4 |

## 测试概览

- 精度：ATK 固定 200 + 随机 800（原生与 Torch 各一套）+ 3 个 ACC 场景两 dtype 变体；覆盖两种 include_self、正负 dim、零维、空 index、重复索引、空分组、非连续布局、共享分发跨模式回归（五 reduce 互测）。
- Torch：Dispatcher 三入口端到端 + mean 无 CPU 回退的 profiler 证据 + Segment 模型 80 步 AMP 训练（§3.5）。
- 复现入口：交付件 `task_submission/1 自验证步骤说明.md`。

## 兼容性分析

ops-sparse 侧新增公共接口并固化五模式统一 ABI 契约；op-plugin 侧接入既有 `scatter_reduce` 后端的 sum/mean 分支，统一注册归属，回归所有已合入模式（§5）；如新增通用融合设备算子则另提交 ops-nn 并注明仓间依赖。无跨 arch/产品线波及。
