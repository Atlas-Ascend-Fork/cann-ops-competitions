# aclSparseScatterReduce_sum / aclSparseScatterReduce_mean 算子设计（昇腾 950）

## 需求背景

[12 月 CANN 社区任务](https://www.hiascend.com/activities/task-center/details/bc51d102d5464735995aab2945ff0625)要求在昇腾 950 上提供按元素索引的 sum 和 mean，并接通 PyTorch 2.10 的 `torch.scatter_reduce`。Segment 聚合等模型用例需要前向和一阶反向均在 NPU 执行，且不能假定不同列共享索引。本设计覆盖 950PR、950DT；正式功能、精度、性能和内存验收在 950PR 执行。

## 需求分析

- 设备层在 `ops-sparse` 提供 `aclSparseScatterReduce_sum`、`aclSparseScatterReduce_mean` 两个公共 C ABI，调用方提供输出；按调用线程的设备和流异步提交。
- 框架层在 `op-plugin` 复用已有 ATen 算子注册：`aten::scatter_reduce.two`、`aten::scatter_reduce.two_out` 和 `aten::scatter_reduce_.two`。分别保留函数式、`out=` 和原地入口的对象和别名语义。保留其他 reduce 模式的既有分发。
- 必测 FP32、BF16、int64 索引、负维规范化、非连续布局、标量、空索引、重复索引、合法原地及非法参数。其他 dtype 和确定性模式遵循冻结 PyTorch 2.10 合法组合，不扩展语义。

## 详细设计

### 数学语义

对输出位置 $j$，令 $S_j$ 表示把归约轴替换为 `index[u]` 后映射到 $j$ 的源坐标集合，$m_j=|S_j|$，$b=1$ 当且仅当 `include_self=True`。$m_j=0$ 时，输出等于原 `self[j]`；否则令 $a_j=b\,self[j]+\sum_{u\in S_j}src[u]$，sum 输出 $a_j$，mean 输出 $a_j/(m_j+b)$。整数及非有限值的处理以冻结接口为准。BF16 和 FP32 使用 FP32 或等精度累加，最后转换成输出 dtype。

浮点反向中，每个命中的源位置取其目标位置上游梯度：sum 直接 gather，mean 额外除以 $m_j+b$。未命中位置的 `grad_self` 直传；命中位置在不含初值时为 0，含初值时分别取上游梯度（sum）或其除以 $m_j+1$ 的值（mean）。超出 `index` 覆盖范围的 `src` 梯度为 0。框架保留函数式和合法原地的一阶 Autograd 契约；`out=` 不绕开 PyTorch 对梯度的限制。

### Host 与后端分发

逻辑参数为 `(handle, self, dim, index, src, include_self, output)`。Host 检查描述符、dtype、shape、stride、device、维数、别名和容量，规范化 `dim`，向 kernel 传入真实 stride、元素数、归约维和路由信息。索引边界由设备执行，不把索引拷回 Host 做计算；非法值进入相应的设备错误路径。Torch 端由既有 Dispatcher 在当前流调用原生入口，保持临时 Tensor 的流生命周期与原地版本计数。

### Kernel 与切分

- 通用路径在设备上组合 ScatterAdd、ScatterValue、Cast、Div 等操作，完成校验、累加、计数和写回；不支持融合条件的合法布局或确定性场景沿用满足契约的设备路径。
- 融合路径按线性逻辑坐标分块，将地址映射回真实 stride。以源元素或可处理的输出切片为单位分配 AIV 核，处理尾块。竞争集中的输入先在核内聚合重复索引，再写回全局，避免大量原子写落到同一地址；启动时显式声明局部缓冲容量。FP32 sum 可在适用路径直接原子累加到输出。mean 完成独立计数，写回阶段再除法和转换，未命中位置保留原值。
- BF16 mean 反向计数使用 FP32 或整数等精度计数，避免重复索引导致 BF16 计数偏差；保留已高效且语义完整的设备 gather 或厂商实现。不同路由均要求前后向无 CPU 计算回退。
- 典型融合路径若为每输出元素分配一项 FP32 和一项 int32，显式累加与计数缓冲为 (8N_mathrm{out}) 字节，另计对齐、转换副本及库内部临时空间。实际额外 HBM 与 L2/工作区不能仅从这个公式判定，以完整分配追踪和任务书要求为准。

## 可维可测分析

- 精度采用量化后同输入的独立 FP64 Golden，覆盖前向、联合及独立的 `grad_self` 和 `grad_src`、三类入口、特殊值和非法参数；原生和 Torch 分别执行官方 ATK 的固定 200 条及随机 800 条，并保存非默认流、FP32/BF16 AMP 各 80 步训练和设备路由轨迹。
- 性能用冻结 203 条用例比较同输入的 GPU 与 950PR。每次公开调用内关联的设备 Kernel 先求和，再分别取前向和适用反向的中位数；预热不少于 10 次，正式采样不少于 30 次，每例每阶段要求 GPU/NPU ≥ 0.30。Event 单列参考。内存按同输入、同生命周期统计设备额外峰值。
- 当前在 950PR 的优化版完成 10 个定向输入的精度检查；18 个对应阶段中 16 个达到性能阈值。203 条全量回归仍在执行，正式验收尚未完成。此 PR 仅提交设计文档，不提交实现代码或申请最终验收。

