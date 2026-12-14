# aclSparseScatterReduce_amax / aclSparseScatterReduce_amin 算子设计文档

# 需求背景（required）

## 需求来源

12 月社区任务「aclSparseScatterReduce_amax / aclSparseScatterReduce_amin 算子开发（950）」。设备接口合入 [ops-sparse](https://gitcode.com/cann/ops-sparse)，Torch 适配提交 [op-plugin](https://gitcode.com/Ascend/op-plugin) 既有 `scatter_reduce` 后端；设计文档提交至 cann-ops-competitions tasklist。

## 背景介绍

### 算子功能定位

| 接口 | 对标 | 作用 |
| --- | --- | --- |
| `aclSparseScatterReduce_amax(handle, self, dim, index, src, include_self, output)` | `torch.scatter_reduce(..., reduce="amax")` | 按 index 将 src 散射进 self 的 dim 维切片，逐位置取最大值归约 |
| `aclSparseScatterReduce_amin(handle, self, dim, index, src, include_self, output)` | 同上 `reduce="amin"` | 同上，取最小值归约 |

### 业界对标

PyTorch 2.10.0（冻结）`aten::scatter_reduce.two` 语义：`output[q] = reduce(self[q], src[S(q)])`，`S(q) = {p : index[p] = q}` 为 dim 维切片分组。与 cuSPARSE 无关，对标基准为 PyTorch CPU 原生实现与 `scatter_reduce_backward`（FunctionsManual.cpp L6754-L6772，冻结 v2.10.0）。

### 工程形态

ops-sparse 公共设备接口（统一 Tensor 描述、公共 ABI、错误码、当前流约定）+ Ascend C kernel（950，arch35）。Torch 侧注册原生 `scatter_reduce` NPU 后端，覆盖函数式 `aten::scatter_reduce.two`、`out=` 对应 `.two_out`、原地 `_.two`，经 Dispatcher 到达本任务入口。仓内近亲：`sparse/scatter/`（纯搬运散射骨架）、`sparse/gather/`（反散射）、`sparse/scatter/torch_extension/`（aten 适配模板：TORCH_CHECK 校验链、描述符管理、RunAclSparse 上下文、RecordTensors 防异步释放）。仓内无 scatter_reduce 实现，本任务为全新归约语义开发。

### 接口规格

```cpp
aclSparseScatterReduce_amax(handle, self, dim, index, src, include_self, output)
aclSparseScatterReduce_amin(handle, self, dim, index, src, include_self, output)
```

`self`、`index`、`src`、`output` 为统一 Tensor 描述（data、shape、stride、dtype、device、存储偏移）；`output` 为调用方可写设备缓冲，原地模式按合法别名关联 `self`；`include_self` 为布尔标量；workspace 按查询分配。

参数约束（§2.1/§2.4）：`self/src/output` dtype 一致，`index` int64，全部同 device；三者维数一致，`index.size(d)≤src.size(d)`，非归约轴 `index.size(d)≤self.size(d)`，索引 ∈ `[0, self.size(dim))`；支持正负 `dim`、零维标量、任意合法维数（覆盖三维及以上）、非连续 strided。include_self=False 只排除命中位置的初值，空分组保留 `self[q]`。

### 数学公式

- `output[q] = amax/amin( {self[q]}^(include_self) ∪ {src[p] : p ∈ S(q)} )`；浮点比较 `NaN` 的内部编码不比较（按固定规则传播，报告所选规则）；有符号零按冻结规则集合核验。
- 一阶反向（浮点合法输入、`src.shape==index.shape`）：按冻结 PyTorch `scatter_reduce_backward` 分别计算 `grad_self`/`grad_src`，`index` 不求导；并列极值分配专项冻结：`self=[2]`、`src=[2,2]`、`index=[0,0]`、`include_self=False`、上游梯度 1 → `grad_self=[0]`、`grad_src=[1/3,1/3]`（三项和 2/3）。

# 需求分析（required）

## 需求描述

以 Ascend C 维护 amax/amin 两个设备归约入口：多 dtype 前向（FP32/BF16 必验）+ 一阶反向，经 op-plugin 注册到原生 `scatter_reduce` NPU 后端，混合容差精度，203 条冻结性能用例达到 GPU Kernel 中位比 ≥0.3。

## 需求拆解

| # | 必须回答 | 本算子结论 |
| --- | --- | --- |
| 1 | 数学定义 | 分组 max/min 归约 + 冻结的反向分配规则 |
| 2 | 接口原型 | 两入口逻辑参数序一致，统一 ABI（§2.3） |
| 3 | 参数规格 | §2.4 逐参表；维数/索引关系与校验顺序见详细设计 |
| 4 | 支持数据类型 | FP32、BF16 必验；FP16/FP64/有符号与无符号整数/bool/complex 原生支持情况逐项列入支持表并保留错误语义 |
| 5 | 目标芯片 | 950PR / ascend950，arch35 |
| 6 | 精度要求 | FP32 `atol=rtol=2^-13`、BF16 `2^-7`，匹配率 ≥0.99；反向并列分配专项用例逐条冻结（§2.1/§3.2） |
| 7 | 性能预期 | 203 条冻结用例 `GPU Kernel 中位 / NPU Kernel 中位 ≥ 0.3`，预热 ≥10、采样 ≥30（§3.3） |
| 8 | 代码架构选型 | 复用 scatter/gather 的描述符/上下文/适配层骨架；归约 kernel 按"初始化 output → 分组散射比较 → （反向）计数+gather+掩码"三段式新写；已核对仓内无现成 reduce 可直接复用 |
| 9 | 评测来源 | ATK 固定 200 + 随机 800（原生与 Torch 各一套）；性能 `official_performance.json` 203 条；Segment 模型训练验收（§3.5） |

# 详细设计（required）

## 算子分析

### 支持数据类型

前向：self/src/output 同型，FP32/BF16 必验，其余基线合法 dtype 逐项入支持情况表（含索引位宽、标量、布局、确定性模式、空输出全元数据检查）。反向：仅浮点合法输入。

### 支持形状

| 维度 | 约束 |
| --- | --- |
| 维数 | self/index/src/output 同维，覆盖零维、一维、二维及三维以上 |
| index/src | `index.size(d)≤src.size(d)` 全轴；`index.size(d)≤self.size(d)`（d≠dim） |
| 布局 | 连续与合法非连续 strided 均支持 |

## 算子实现

### 实现方案

#### 总体架构与数据流

前向两 kernel：

1. **Init/Scatter kernel**：`include_self=False` 时先按 `self[q]` 初始化 output（空分组保留）；随后按 `src` 元素并行，每元素 `p` 计算分组位置 `q=index[p]`，对 output[q] 原子/串行化执行 max/min 比较（同组内次序无关紧要——max/min 满足交换律，但 NaN/±0 传播按固定规则在比较器内实现）。
2. 反向（`scatter_reduce_backward` 形态）：比较标记 kernel（找每组的极值来源）+ 计数 kernel + gather kernel + 掩码除法 kernel，逐依赖对应冻结实现，`grad_src[p]=grad_output[q]·[p 是被选中的极值来源]`，并列极值按冻结分配规则；`grad_self[q]` 未命中保留上游梯度、命中清零（include_self=False）。

数据流：GM(self/src/index) → UB tile → 比较/归约 → GM(output)；反向经 GM 中间平面（标记/计数）。

#### host 侧设计

- **分核策略**：前向按 `src` 元素总量满核切分；反向按分组数与元素量两级切分。
- **数据分块与内存**：workspace = 标记平面（int32/元素）+ 计数平面（int64/分组）；非连续输入先做 strides 索引计算，避免整张拷贝。
- **tilingkey 规划**：dtype × include_self × 是否空分组 × 维数档（0/1/2+）。
- **数据检测**：handle/device 一致性 → dtype 组合 → 维数关系（含索引范围）→ dim 越界 → 空张量元数据 → 别名/重叠检查（原地入口按 PyTorch 规则）；错误语义与原生接口逐条对齐（§2.1）。

#### kernel 侧设计

- 比较器封装 max/min 语义：NaN 编码不参与比较、按固定规则决定是否替换；±0 按冻结规则集合核验并在报告中说明所选规则。
- 原地入口（`scatter_reduce_`）直接以 self 为 output，走同一 kernel 的别名模式；函数式输出独立分配。
- 反向四依赖（比较、计数、scatter_add/gather、掩码）各为独立可测 kernel；profiler 证据覆盖全部依赖（§2.2）。

#### 性能优化要点（终态）

- 极值比较在 UB 内按 tile 聚合，减少原子操作；分组稀疏时按 index 预排序分桶可选（本任务先按直通原子路径交付，标注为后续优化项）。
- 性能门槛：203 条冻结用例逐例 GPU/NPU Kernel 中位比 ≥0.3（代表基线：P-001 amax FP32 [1024,32]/[37,32] 前向 56.03µs、P-002 amin BF16 [65536,64] 前向 1044.3µs）。本机 NPU 冒烟未通过（PREWARM: INVALID），上板数字**未在本机实测**，以官方验收环境为准。
- 内存：NPU 额外峰值 ≤ max(16 MiB, 1.5×对照)；I/O>500 MiB 二选一（≤1.5×GPU 或 workspace ≤112 MiB=L2 容量）。

## 支持硬件

| 支持的芯片版本 | 涉及 |
| --- | --- |
| Atlas 950PR（ascend950，arch35） | ✅ 本任务目标 |
| Atlas A2/A3（arch22） | ❌ 不涉及 |

## 算子约束限制

- 反向支持范围 `src.shape==index.shape`、浮点输入；`index` 不求导。
- 确定性模式遵循冻结 PyTorch/torch_npu 契约（可重复性或明确拒绝）。
- `out=` 在启用梯度记录且输入需要梯度时按 PyTorch 规则报错。

# 可维可测分析（required）

## 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度标准 | 混合容差 FP32 2^-13 / BF16 2^-7 / FP16 2^-10（支持时），匹配率 ≥0.99；反向并列分配专项冻结用例（grad_self=[0]、grad_src=[1/3,1/3]、和 2/3） | 任务书 §2.1/§3.2 |
| 性能标准 | 203 条冻结用例逐例 GPU/NPU Kernel 中位比 ≥0.3；kernel 为主、Event 仅参考 | 任务书 §3.3 |
| 内存标准 | 额外峰值 ≤ max(16 MiB, 1.5×对照)；>500 MiB 二选一路线 | 任务书 §3.4 |

## 测试概览

- 精度：ATK 固定 200 + 随机 800（原生与 Torch 各一套）；覆盖两种 include_self、正负 dim、零维、空 index、重复索引、NaN/Inf/±0、并列极值反向专项、空输出全元数据。
- Torch：Dispatcher 注册三种入口的端到端验证 + profiler 证据（无 CPU 回退）。
- 复现入口：交付件 `task_submission/1 自验证步骤说明.md`。

## 兼容性分析

ops-sparse 侧为新增公共接口与目录；op-plugin 侧接入既有 `scatter_reduce` 后端注册位，不改动其他 op 注册；`scatter_reduce.two/.two_out/_.two` 三入口统一路由本任务 amax/amin 分支。与后续 prod、sum/mean 任务共用统一 ABI 约定（本任务先行固化公共描述符契约），注册归属以目标分支已合入框架为准。
