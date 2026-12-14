# aclSparseScatterReduce_amax / aclSparseScatterReduce_amin 设计文档

## 需求背景

[12 月社区任务书](https://www.hiascend.com/activities/task-center/details/975ada695d6944a18f63f6deb5c4a296)要求在 Ascend 950PR 上提供按索引取最大值、最小值的设备入口，并接入 PyTorch 的前向与合法一阶反向。两个模式共用索引和调度结构，比较规则分别实例化。

## 需求分析

```text
aclSparseScatterReduce_amax(handle, self, dim, index, src, include_self, output)
aclSparseScatterReduce_amin(handle, self, dim, index, src, include_self, output)
```

设备入口使用统一张量描述，读取各张量的 shape、stride、dtype、device 和存储偏移。`output` 由调用方提供，设备和执行流取自有效的 `handle`。Torch 侧将 `aten::scatter_reduce.two`、`aten::scatter_reduce.two_out` 和 `aten::scatter_reduce_.two` 的 `amax/amin` 分支接到对应设备符号，遵循当前流及原生的返回对象、resize、重叠和求导限制。

`index` 决定归约轴上的目标坐标，其他坐标保持不变。未命中的位置保留 `self`；命中时由 `include_self` 决定初值是否参加比较。以 `self=[8,2,-1]`、`src=[3,5]`、`index=[1,1]` 为例，沿轴 0 求 `amin` 时，计入初值得到 `[8,2,-1]`，排除初值得到 `[8,3,-1]`。边界语义以 PyTorch v2.10.0 为准，覆盖正负轴、合法非连续视图、空索引、重复索引及高维输入。

## 详细设计

### 参数校验和设备调度

Host 校验元数据，归一化负轴，依据 stride 计算设备寻址所需的步长。索引值在设备上按原生契约验证。连续路径批量搬运索引和源数据；通用路径使用各张量的独立 stride，保留其布局。工作区随执行流保持有效，支持独立输入的并发调用。FP32 和 BF16 必须覆盖，其余类型按冻结支持表实现或拒绝；NaN、Inf、有符号零和确定性模式不能用普通 `min/max` 指令结果直接代替参考契约。

### 前向：按目的地控制冲突

优先按非归约轴分核，让同一输出分块有唯一写回者。目标域可驻留片上时，使用片上极值和命中标记；命中标记将空组与合法极值区分开。目的地分布长尾或目标段超出片上容量时，按源位置分段生成局部极值，再按目标坐标合并。分段和目标区间均使用有界窗口；原地模式在对应初值读取结束后写回，避免后续分段读到更新后的初值。

### 反向：沿用冻结梯度规则

对 `src.shape == index.shape` 的合法浮点输入复用 PyTorch v2.10.0 的比较、计数、`gather` 和掩码规则，并在 NPU 上实现所需依赖。原地路径按框架要求保存反向所需的原值。任务书的两个模式均须通过并列专项：`self=[2]`、`src=[2,2]`、`index=[0,0]`、`include_self=False`、上游梯度为 1 时，分母计入同值 `self`，随后其梯度清零，得到 `grad_self=[0]`、`grad_src=[1/3,1/3]`。

## 可维可测分析

- **精度**：原生和 Torch 各运行官方 ATK 200 条固定及 800 条现场随机用例。核对两种模式、三个入口、两种 `include_self`、前向与适用反向、非法输入和特殊值。按任务书 §3.2 的分 dtype 容差和特殊值规则判定。
- **性能**：使用 203 条冻结用例。至少预热 10 次，逐次累计调用关联的全部设备 kernel 耗时，至少 30 个有效样本取中位数。逐例核对前向和合法反向的 `GPU / NPU ≥ 0.3`，另列前后向合计和 Event。原地输入恢复在计时外，接口内的必要复制和计数纳入计时。
- **内存**：对别名存储去重，按实测分配追踪计算额外 HBM 峰值，门限为 `max(16 MiB, 1.5 × GPU 对照额外峰值)`。物理 I/O 超过 500 MiB 时，以分段窗口约束工作区，验收验证不超过 112 MiB 和实查 L2 容量，并提供片上访问证据；若采用峰值路径，则按任务书核对 NPU 总峰值不超过 GPU 的 1.5 倍。
