# 需求背景

## 需求来源

[CANN 12 月社区任务](https://www.hiascend.com/activities/task-center/details/975ada695d6944a18f63f6deb5c4a296)要求在昇腾 950 上实现 `aclSparseScatterReduce_amax` 和 `aclSparseScatterReduce_amin`。Torch 语义以 PyTorch 2.10.0 的 [scatter_reduce 接口](https://docs.pytorch.org/docs/2.10/generated/torch.Tensor.scatter_reduce_.html)及[一阶反向实现](https://github.com/pytorch/pytorch/blob/v2.10.0/torch/csrc/autograd/FunctionsManual.cpp#L6754-L6772)为准。

## 背景介绍

图神经网络的邻居选择、点云体素聚合和分组边界统计需要按元素索引归约。索引可以重复，未命中的组需要保留初值，少数热点组可能聚集大量源元素。训练还需要为并列极值分配梯度。

# 需求分析

## 需求描述

ops-sparse 提供两个真实导出的 C 接口和工作区查询。Torch 适配覆盖函数式、预分配 `out=` 和合法原地调用，支持两个 `include_self` 取值。浮点输入在 `src.shape == index.shape` 时提供一阶反向，分别计算 `grad_self` 和 `grad_src`。索引不求导。

## 需求拆解

1. 定义统一张量视图、设备接口、工作区约定及错误行为。支持负轴、空索引、步长访问和合法的输出别名。
2. 在 arch35 上完成极值归约和适用的一阶反向。用 Dispatcher 表和 profiler 记录设备执行。
3. 使用 ATK 对比独立 CPU Golden，按冻结用例逐段对照 GPU Kernel 和设备内存。

# 详细设计

## 算子分析

对每个索引位置 \(p\)，用 `index[p]` 替换其第 `dim` 轴坐标，得到目标 \(q\)，其余坐标保持不变。记映射到 \(q\) 的源位置集合为 \(S_q\)。

| 条件 | `output[q]` |
| --- | --- |
| \(S_q\) 为空 | `self[q]` |
| \(S_q\) 非空且 `include_self=False` | 对 \(S_q\) 对应的 `src` 求极值 |
| \(S_q\) 非空且 `include_self=True` | 对 \(S_q\) 对应的 `src` 和 `self[q]` 求极值 |

非空索引时，`self`、`index` 和 `src` 维数一致。每轴的 `index.size(d) <= src.size(d)`，非归约轴还满足 `index.size(d) <= self.size(d)`。标量按单元素轴寻址。输出保留 `self` 的形状、数据类型和设备。

| 项目 | 数据类型或行为 |
| --- | --- |
| 浮点 | FP16、BF16、FP32、FP64 |
| 整数和布尔 | int8、uint8、int16、int32、int64、bool |
| 非空索引 | int32、int64 |
| 非空归约的原生拒绝组合 | complex、uint16、uint32、uint64 |
| 布局 | strided，支持非零存储偏移和合法非连续视图 |

## 算子实现

### Host 侧设计

两个设备入口复用参数校验、工作区查询和 tiling。公共张量视图记录存储首地址、存储容量、shape、stride、存储偏移、dtype 和 device。Host 归一化负轴，检查容量和形状，拒绝不合法的输出重叠，并允许输出与 `self` 表达同一视图。实际索引值由设备内核检查，越界在流同步时报告。

`aclsparseHandle_t` 绑定设备和流。Torch 适配使用调用线程当前设备和流，并记录输入、输出和工作区的流用途。裸接口的调用方须在流完成前保持这些缓冲有效。Host 按元素数和设备 Vector Core 数选择分块，每块使用 256 个 SIMT 线程。tiling 记录输入输出几何信息、索引类型和快路径条件。

### Kernel 侧设计

1. 发布 tiling，并按输出逻辑坐标初始化顺序键。
2. 按 `index` 和 `src` 的 stride 定位元素，将候选值转换成有序整数键，再按目标位置执行原子归约。适用的连续外轴归约在线程内先合并同目标候选，降低热点索引的原子争用。
3. 解码键并按输出 stride 写回。未命中位置保留初值的位表示。浮点归约传播 NaN，保留 Inf 符号，并列零按 amax 取 +0、amin 取 -0 的规则处理。

常规非空前向的工作区包含 4096 B tiling 头和每个 `self` 位置的顺序键。FP16、BF16、FP32、int8、uint8、int16 和 bool 需要 4 B/位置，FP64 和 int32 需要 8 B/位置，int64 最多需要 12 B/位置。空索引在需要独立输出时仅保留 tiling 和复制路径。

### Torch 注册与一阶反向

验收扩展注册 `aten::scatter_reduce.two`、`aten::scatter_reduce.two_out` 和 `aten::scatter_reduce_.two`。Torch 的 resize、原地版本及 Autograd 保存张量约定与 PyTorch 2.10 一致。带梯度的 `out=` 按原生规则拒绝。公共 Torch 后端合入时复用目标分支已有注册。

反向先计数等于输出极值的源元素，并将等于极值的原始 `self` 计入分母。上游梯度按该计数分配给并列极值。若 `include_self=False`，随后把命中位置的 `grad_self` 清零。任务书专项 `self=[2], src=[2,2], index=[0,0]` 在上游梯度为 1 时，得到 `grad_self=[0]`、`grad_src=[1/3,1/3]`。

FP32、FP16 和 BF16 的适用一阶反向分为工作区准备、计数、归一化和写出源梯度四个阶段。仅计算 `grad_self` 时，占用 2048 B 加 4 B/输出位置。计算 `grad_src` 时，每个输出位置再占用 4 B。其他浮点类型和高阶求导继续使用现有 Autograd 路径。两个存储互不重叠的至多二维 ND 视图可使用无临时缓冲的设备复制。

## 支持硬件

| 硬件 | 验证状态 |
| --- | --- |
| Ascend 950PR | 实测功能、精度、性能和 HBM。实测 L2 容量为 134217728 B |
| Ascend 950DT | 设备库构建和 Torch 扩展链接通过，实机兼容性待验证 |

## 算子约束限制

设备张量视图当前支持 0 至 64 维。冻结验收清单最高为 4 维，64 维通过专项实测，65 维目前返回参数错误。支持合法自别名和独立输出。跨张量部分重叠由参数校验拒绝，输入与输出缓冲不得越过声明的存储范围。

# 可维可测分析

## 精度标准与性能标准

| 验证项 | 门槛及验证方式 |
| --- | --- |
| 精度 | 裸接口与 Torch 各 200 条固定和 800 条随机 ATK 用例。整数逐元素一致，浮点按任务书容差比较，特殊值独立判定。测试单项及同时求两组输入梯度 |
| 设备路径 | 检查 Dispatcher 注册和同一流上的前后向 profiler，核对三种入口及两种归约 |
| 性能 | 对 203 条冻结用例分别预热 10 次、采样 30 次。按阶段计算 GPU Kernel 中位数与 NPU Kernel 中位数的比值，门槛为 0.30。Event 作为参考 |
| HBM | 捕获设备分配与释放，两端适用相同的输入和梯度生命周期。额外峰值门槛为 `max(16 MiB, 1.5 × GPU 额外峰值)`，大于 500 MiB 的用例另以总峰值倍率不超过 1.5 判定 |

950PR 自验通过 2000 条精度用例及 340 个性能阶段。两种缓存策略各 204 例 HBM 达标。大输入 MEM-001 两种策略的峰值分别为 GPU 的 0.8042 倍及 0.8954 倍。C++ 探针和 ATK 日志保存非法参数、边界形状和独立求导结果。

## 兼容性分析

以 CANN 9.2.0-beta.2、PyTorch 2.10.0 和 torch_npu 2.10.0.post6 为复现基线。原生函数名和 ABI 独立于 Torch 适配。公开注册合入时需保留其他 `reduce` 分支并回归各模式。正式验收使用 950PR，950DT 的实机结果另行记录。
