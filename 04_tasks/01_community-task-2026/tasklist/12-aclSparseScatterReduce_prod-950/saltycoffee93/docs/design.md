# aclSparseScatterReduce_prod 算子设计文档

# 需求背景（required）

## 需求来源

12 月社区任务「aclSparseScatterReduce_prod 算子开发（950）」。公共设备入口、Ascend C 实现与测试合入 [ops-sparse](https://gitcode.com/cann/ops-sparse) scatter 归约目录；Torch 适配与回归测试提交 [op-plugin](https://gitcode.com/Ascend/op-plugin) 既有 `scatter_reduce` 后端，注明设备库依赖版本；设计文档提交至 cann-ops-competitions tasklist。

## 背景介绍

### 算子功能定位

| 接口 | 对标 | 作用 |
| --- | --- | --- |
| `aclSparseScatterReduce_prod(handle, self, dim, index, src, include_self, output)` | `torch.scatter_reduce(..., reduce="prod")` | 按 index 将 src 散射进 self 的 dim 维切片，逐位置做乘积归约 |

### 业界对标

PyTorch 2.10.0（冻结）`aten::scatter_reduce.two` 的 `prod` 分支。与 amax/amin 的关键差异在反向：乘积的梯度**不是简单的掩码选择**，而是「上游梯度 × 其余参与因子的乘积」，禁止使用 `out/in` 除法计算（数值与符号均不可靠），须用前缀/后缀乘积相乘的形态实现。

### 工程形态

ops-sparse 公共设备接口（统一 Tensor 描述、公共 ABI、错误码、当前流约定）+ Ascend C kernel（950，arch35）。Torch 侧注册原生 `scatter_reduce` NPU 后端，覆盖 `aten::scatter_reduce.two`、`.two_out`、`_.two` 三入口，`reduce="prod"` 路由至本入口。与 amax/amin、sum/mean 任务共用统一 ABI 约定。仓内近亲：`sparse/scatter/`、`sparse/gather/`（描述符/上下文/适配层骨架），本任务实现为全新归约语义。

### 接口规格

```cpp
aclSparseScatterReduce_prod(handle, self, dim, index, src, include_self, output)
```

约束（§2.1/§2.4）：`self/src/output` dtype 一致，`index` int64，同 device；三者维数一致，`index.size(d)≤src.size(d)`，非归约轴 `index.size(d)≤self.size(d)`，索引 ∈ `[0, self.size(dim))`；正负 `dim`、零维、空 index、非连续 strided 均支持。`output` 为可写设备缓冲，独立输出与合法 `output==self`（原地）均文档化并验证。

### 数学公式

- 前向：`output[q] = (∏ src[p], p ∈ S(q)) · (self[q])^(include_self)`；`S(q) = {p : index[p] = q}`；空分组与未命中位置保留 `self[q]`。
- 一阶反向（`src.shape==index.shape`、有限因子、非空分组）：参与集合 = `src[S(q)]` ∪ `{self[q]}`（include_self=True）；每个参与因子的梯度 = 上游梯度 × 其余参与因子的乘积：
  - 无零因子：逐因子核对梯度与符号。
  - 恰一个零：该零因子梯度 = 其余因子乘积 × 上游梯度，其余因子梯度为零。
  - ≥2 个零：全部参与因子梯度为零。
  - include_self=False：命中位置 `grad_self=0`，未命中位置 `grad_self` 保留上游梯度；空 index 时 `grad_self=上游梯度`。
- 有限输入的 NPU 反向将每组中当前因子之前与之后的乘积相乘（排除因子乘积），**禁止 `out/in`**。

# 需求分析（required）

## 需求描述

以 Ascend C 维护 `aclSparseScatterReduce_prod`：多 dtype 前向（FP32/BF16 必验，CPU Golden 升 float64 计算乘积）+ 前后缀乘积形态的一阶反向，经 op-plugin 注册原生 NPU 后端，混合容差精度，203 条冻结性能用例 GPU Kernel 中位比 ≥0.3。

## 需求拆解

| # | 必须回答 | 本算子结论 |
| --- | --- | --- |
| 1 | 数学定义 | 分组乘积归约 + 排除因子乘积的反向分配 |
| 2 | 接口原型 | 统一 ABI 七参数序（§2.3） |
| 3 | 参数规格 | §2.4 逐参表；维数/索引/别名约束见详细设计 |
| 4 | 支持数据类型 | FP32/BF16 必验；FP16/FP64/整数/bool/complex 前向范围逐项入支持情况表；整数输入验收前向 |
| 5 | 目标芯片 | 950PR / ascend950，arch35 |
| 6 | 精度要求 | FP32 `atol=rtol=2^-13`、BF16 `2^-7`，匹配率 ≥0.99；CPU Golden 升 float64；单零/多零/self 为零专项（§3.2） |
| 7 | 性能预期 | 203 条冻结用例 `GPU Kernel 中位 / NPU Kernel 中位 ≥ 0.3`，预热 ≥10、采样 ≥30（§3.3） |
| 8 | 代码架构选型 | 前向：分组内对数/串行乘积归约（UB tile 聚合）；反向：前缀×后缀排除乘积 kernel（每分组两趟扫描，无除法）；复用 scatter/gather 工程骨架，归约语义新写 |
| 9 | 评测来源 | ATK 固定 200 + 随机 800（原生与 Torch 各一套）；性能 `official_performance.json` 203 条；数值范围受限场景单独判定 |

# 详细设计（required）

## 算子分析

### 支持数据类型

前向：FP32/BF16 必验，其余基线合法 dtype 逐项入支持情况表（保留不支持组合的错误语义）；整数输入仅验收前向（逐元素精确一致）。反向：浮点合法输入。

### 支持形状

与 amax/amin 同构：self/index/src/output 同维；`index.size(d)≤src.size(d)` 全轴、非归约轴 `≤self.size(d)`；覆盖零维、一维、二维及三维以上、连续与非连续布局、各切片不同索引（二维以上）。

## 算子实现

### 实现方案

#### 总体架构与数据流

前向：

1. **Init kernel**：include_self=False 时空分组/命中位置约定——命中位置 output 初始化为 1（乘法单位元），未命中/空分组保留 `self[q]`。
2. **ProdScatter kernel**：按 src 元素并行，`q=index[p]` 分组做乘积归约（同组串行化或按 tile 聚合，乘法交换律保证结果唯一；溢出/下溢按浮点规则传播，与 float64 Golden 分类一致）。

反向（两趟排除乘积）：

1. **计数与因子扫描 kernel**：对每组先扫出参与因子序列与零因子计数（含 `self[q]` 是否计入）。
2. **ExcludedProduct kernel**：每组维护前缀乘积 `pre` 与后缀乘积 `suf` 两趟扫描，`grad_src[p] = grad_output[q] · pre[p] · suf[p]`；零因子按计数规则分派（恰一零取「其余乘积」，多零置零）；`grad_self` 按 include_self 与命中情况赋值。

数据流：GM(src/index/self) → UB tile → 乘积归约/前后缀扫描 → GM(output/grad)。

#### host 侧设计

- **分核策略**：前向按 src 元素量满核；反向按分组数切核，组内两趟串行。
- **数据分块与内存**：workspace = 零计数平面（int32/分组）+ 命中标记平面；原地路径复用 output 缓冲不额外分配因子平面（两趟直接在 UB 内完成时）。
- **tilingkey 规划**：dtype × include_self × 空分组档 × 反向/前向。
- **数据检测**：handle/device → dtype 组合 → 维数与索引关系 → dim 越界 → 空张量元数据 → 别名/重叠（原地按 PyTorch 叶子张量、视图、版本计数约束）；校验顺序与冻结基线一致。

#### kernel 侧设计

- 前向乘积归约次序影响末位误差：常规模式按浮点规则验收（分组内固定按元素下标升序累积，保证可重复）；普通有限用例控制分组乘积与梯度的数值范围，特殊值单独判定。
- 反向无除法：全部用乘法实现，符号与零因子行为由构造保证而非数值技巧。
- 原地入口测量每次恢复相同初始值；反向需要保存的值与索引的复制纳入接口成本口径（§2.2）。

#### 性能优化要点（终态）

- 前缀/后缀扫描在 UB 内完成小分组（常见形态），避免额外 GM 往返。
- 性能门槛：203 条冻结用例逐例 GPU/NPU Kernel 中位比 ≥0.3（代表基线：P-002 BF16 [65536,64] GPU 前向 423075.8µs / 反向 847263.2µs，数值范围受限场景）。本机 NPU 冒烟未通过（PREWARM: INVALID），上板数字**未在本机实测**，以官方验收环境为准。
- 内存：NPU 额外峰值 ≤ max(16 MiB, 1.5×对照)；>500 MiB 二选一（≤1.5×GPU 或 workspace ≤112 MiB=L2 容量）；统计含零因子计数与排除因子乘积的临时分配。

## 支持硬件

| 支持的芯片版本 | 涉及 |
| --- | --- |
| Atlas 950PR（ascend950，arch35） | ✅ 本任务目标 |
| Atlas A2/A3（arch22） | ❌ 不涉及 |

## 算子约束限制

- 反向支持范围 `src.shape==index.shape`、有限因子构成的非空分组；`index` 不求导。
- `out=` 在启用梯度记录且输入需要梯度时按 PyTorch 报错契约。
- 非有限因子及乘积溢出/下溢的传播按冻结 PyTorch CPU 参考分类核对，不保证与 float64 Golden 逐位一致（按混合容差）。

# 可维可测分析（required）

## 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度标准 | FP32/BF16 混合容差（2^-13 / 2^-7），匹配率 ≥0.99；CPU Golden 升 float64；整数前向逐元素精确一致；零因子专项（ACC-002） | 任务书 §3.2 |
| 性能标准 | 203 条冻结用例逐例 GPU/NPU Kernel 中位比 ≥0.3；kernel 为主、Event 仅参考 | 任务书 §3.3 |
| 内存标准 | 额外峰值 ≤ max(16 MiB, 1.5×对照)；>500 MiB 二选一路线 | 任务书 §3.4 |

## 测试概览

- 精度：ATK 固定 200 + 随机 800（原生与 Torch 各一套）；专项覆盖正负因子、单位因子、重复索引、空分组、分布很不均衡分组、单零/多零、self 为零、Inf/NaN/有符号零、溢出下溢；反向覆盖五类零因子/未命中/空 index 用例。
- Torch：Dispatcher 三入口端到端 + profiler 证据（无 CPU 回退）。
- 复现入口：交付件 `task_submission/1 自验证步骤说明.md`。

## 兼容性分析

ops-sparse 侧新增公共接口（与 amax/amin、sum/mean 共用统一 ABI 契约）；op-plugin 侧接入既有 `scatter_reduce` 后端注册位的 prod 分支，记录设备库依赖版本；不改其他 op 注册。无跨 arch/产品线波及。
