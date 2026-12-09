# 需求背景

## 需求来源

本设计对应昇腾社区 2026 年 12 月 `aclSparseScatterReduce_sum` 和 `aclSparseScatterReduce_mean` 算子开发任务。采用 2026-12-09 UTC 下载的任务书及配套验收工程，资料快照为 `20261209T020514.509716Z-c6aa3f`。 [任务页面](https://www.hiascend.com/activities/task-center/details/bc51d102d5464735995aab2945ff0625) · [任务书及附件](https://www.hiascend.com/p/resource/202612/8bb18ce6963e49e79a2dcaf7deedfbf7.zip)

## 背景介绍

分组特征聚合按索引合并 GNN 邻居的消息。求和直接聚合特征，均值按实际命中数归一化。支持原生 Torch 三种入口和一阶反向，可让 Segment 模型在 950 上保持原有的调用和训练方式。

# 需求分析

## 接口与范围

| 层 | 接口 | 职责 |
|---|---|---|
| ops-sparse | `aclSparseScatterReduce_sum`、`aclSparseScatterReduce_mean` | 共用描述符、状态码和 stream/workspace 契约。分别导出具名设备入口，异步提交。 |
| op-plugin | `aten::scatter_reduce.two`、`aten::scatter_reduce.two_out`、`aten::scatter_reduce_.two` | 统一接管五种模式的分发。sum 和 mean 调用本任务的符号，其余三种保持该版本已有路径和错误行为。 |
| Torch Autograd | 函数式与合法原地的一阶反向 | 沿用生成的 Autograd 与 ADInplaceOrView 注册。检测 scatter_add、gather、除法和掩码依赖的设备覆盖，补齐发生回退的本任务路径。 |

self、src 和写入目标必须是同设备、同 dtype 的 strided 张量，非空 index 使用 int64。按 PyTorch 2.10 CPU 实际入口冻结 dtype 支持和失败矩阵，覆盖 FP32、BF16、FP16、FP64、整数和 sum 可用的布尔或复数变体。按 mode 核对复数、布尔、整数均值及未实现格式的错误。将负 dim 规范化成对应轴，按固定版本处理零维和空 index。非空输入的 index 形状逐轴不得大于 src，非归约轴也不得大于 self。每个索引须在归约轴的有效范围。out 保留合法 stride，在框架允许时调整 shape，并遵守内部重叠和别名检查。合法原地调用保留对象身份和版本计数行为。梯度记录期间，out 与要求梯度的输入组合按 Autograd 规则报错。 [PyTorch 接口](https://docs.pytorch.org/docs/2.10/generated/torch.Tensor.scatter_reduce_.html) · [PyTorch 2.10 结构化实现](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/TensorAdvancedIndexing.cpp)

## 精度、性能和内存

950PR 正式验收功能、精度、性能及内存，950DT 验证可运行性及适用正确性。FP16、BF16、FP32、FP64 的混合容差分别为 2^-10、2^-7、2^-13、2^-24，有限元素匹配率至少 99%，并应用任务书对应最大绝对误差门槛。整数要求逐元素一致。特殊值单列 NaN、Inf 和符号，检查未命中原值及排除初值场景。性能对每条冻结用例的前向及适用反向分别判定，PyTorch 2.10.0 cu126 的 Kernel 耗时中位数除以 NPU 对应值须至少 0.3。正式测量至少预热 10 次、采样 30 次。额外 HBM 峰值上限为 max(16 MiB, 1.5 × GPU 额外峰值)，大于 500 MiB 的专项优先按实测全程峰值比对。若采用片上工作区方式，须同时给出实际片上访问证据，容量限于 112 MiB 和实测 L2 的较小值。 [混合容差标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)

# 详细设计

## 算子分析

对每个 index 坐标 p，仅将其 dim 轴坐标替换为 `index[p]` 以得到输出坐标 q。每个输出位置 q 单独计数 `c[q]`。若 `c[q] == 0`，原样保留 `self[q]`。否则通过同一索引遍历累加对应 src，按 include_self 决定是否包含 self。sum 写回累加值，mean 除以 `c[q] + int(include_self)`。整数 sum 用目标位宽的无符号运算实现明确的环绕语义。整数 mean 冻结实际 PyTorch 计数类型、溢出及 floor 除法边界。FP16 和 BF16 使用 FP32 累加，FP32 使用 FP32 或等效精度，FP64 保留双精度。只在最终写回时转换到目标 dtype。命中且排除 self 时，累加初始化为零，避免 NaN 或 Inf 初值被误读。空组走原值写回，保留非有限值和零符号。

设 I 为 index 元素数、O 为输出元素数。通用设备归约以 O 次初始化及写回和 I 次索引更新为目标。跨列共享索引属于可选优化，仅在 stride 或明确的索引表示能证明各列共享时启用。普通分段输入按逐元素索引处理，避免将任意二维 index 退化成首列索引。

## 算子实现

### Host/Tiling 设计

两个具名入口共用参数校验和执行计划。ABI 复用 ops-sparse 的 `aclsparseHandle_t` 和 `aclsparseStatus_t`。公共只读及可写张量描述符记录设备地址、存储偏移、shape、元素 stride、dtype 及设备序号，ABI 预留规格版本。高维 shape/stride 数组由调用方提供并在 API 返回前完成读取。handle 绑定执行流，输入、输出和工作区的设备存储由调用方持有至流完成。提供工作区查询及容量检查。调用只读取当前上下文，跨流使用独立 handle 或绑定后的独立请求状态。

Host 将标量映射为归约轴长度为一，空 index 跳过归约。它验证元数据、设备序号、已知重叠和元素数量乘法溢出。非空 index 的值在设备上检查，使用范围谓词保护每次读写。越界通过框架约定的异步错误路径呈现，错误探测测试使用独立进程以隔离设备队列状态。索引值保留在设备侧。Torch 入口先沿用既有的可写性、输出对象和 Autograd 检查，把当前设备和 stream 上的工作区交给 ops-sparse。临时张量由框架分配，通过当前流生命周期或 allocator 的记录机制持有。

紧致布局折叠为归约轴前后的逻辑二维切片，允许快速的整数地址计算。有存储偏移或任一输入输出 stride 不规则时使用通用坐标映射。分块保存输入有效坐标和各张量的独立 stride，尾块按元素数保护。以输出片和 运行时可用计算核数为基础分配工作。归约轴不足一块时合并多个独立切片。长归约轴和热点索引以小数据实测选择是否在块内进行局部合并。

### Kernel 设计

首轮复用通过能力探测的 ACLNN ScatterAdd/ScatterReduce、计数、掩码和除法建立设备基线。ACLNN 路径须通过包括 950、BF16、特殊值、重复索引、非连续视图和反向依赖的实测。sum 且 include_self 的通用实现可直接从 self 初始化累加值。其余分支用设备计数区分未命中位置和归约结果，mean 在设备上按有效计数归一化。不能覆盖固定契约的分支由 950 Ascend C 实现补齐。

面向热点和内存约束的融合方案分初始化、归约和写回三阶段。流顺序保证跨阶段可见性。普通模式按 index 元素分块，映射后更新累加区，mean 及需要命中掩码的分支同时更新计数。通用计数按归约轴上界选择位宽，融合布局优先在 UB 保留单组或输出片的临时状态。确定性可计算组合使用固定遍历次序与固定归并顺序，避免浮点原子到达顺序影响结果。其余组合执行固定版本公开文档规定的报错或告警逻辑。最后一阶段按独立输出 stride 写回，并以命中标记选择原值或有效结果。对共享索引或长尾场景，只有能保持精度及索引全量覆盖的局部合并才进入快速路径。

临时区上界按实现路径区分。以每输出元素的累加字节 A、计数字节 C 和本轮活跃输出数 B 估算融合中间空间为 B×(A+C)，另加元数据、对齐、越界标志和必要的别名副本。FP32 sum include_self 可复用合法的紧致写入缓冲，省去独立计数区。采用 NPU 小算子时，所有布局转换与中间张量均计入峰值。内存紧张时以独立输出片分批处理，限制同时存活的累加区和计数区。

### 一阶反向与兼容性

`src.shape == index.shape` 且 dtype 可求导时，sum 的 grad_src 读取映射处的上游梯度，mean 先按有效计数除法再 gather。grad_self 在未命中处保持原梯度，命中处按模式与 include_self 保留、除以计数或置零。测试分别只启用 self、只启用 src 和同时启用两者的梯度。若现有 ATen 自动反向的依赖覆盖和 BF16/FP32 精度满足判据，则复用该反向。若需要补齐，使用共用的设备计数与梯度掩码，保留框架生成的 Autograd 包装、版本及错误规则。 [Autograd 定义](https://github.com/pytorch/pytorch/blob/v2.10.0/tools/autograd/derivatives.yaml) · [反向实现](https://github.com/pytorch/pytorch/blob/v2.10.0/torch/csrc/autograd/FunctionsManual.cpp) · [op-plugin 既有入口](https://github.com/Ascend/op-plugin/blob/master/op_plugin/ops/opapi/ScatterReduceKernelNpuOpApi.cpp)

独立验收以可加载的注册库接入现有 PrivateUse1 后端。正式合入改动位于 op-plugin 的现有实现和注册配置，在同一分发点为两种模式接到具名设备符号。保留其他模式并用前向、别名和错误场景回归。具名设备符号和公共 ABI 放在 ops-sparse，通用融合算子需要单独入库时遵循 ops-nn 约定。 [ops-sparse 贡献指南](https://gitcode.com/cann/ops-sparse/blob/master/CONTRIBUTING.md) · [op-plugin 贡献指南](https://gitcode.com/Ascend/op-plugin/blob/master/CONTRIBUTING.md)

## 支持硬件与约束

| 平台 | 计划 |
|---|---|
| Ascend 950PR | 开发与正式精度、Kernel 性能、HBM 及模型训练验收。用 ACL 查询实际 L2 字节数。 |
| Ascend 950DT | 构建及适用功能正确性检查，记录实际设备和运行时版本。 |

SIMT 实现按目标芯片的地址空间、核数、UB 和原子指令能力选择 tile。局部区和 DMA 搬运遵循架构对齐和尾部约束。性能用例的额外 HBM 峰值结合框架与原生分配器轨迹判定，缓存容量作为可用上界，须用实际执行记录证明选用的片上方案。不同 CANN、torch_npu 或 op-plugin 版本重新验证 Dispatcher 和 NPU 设备路由。

# 可维可测分析

| 检查 | 数据和判据 |
|---|---|
| ABI 和设备路由 | 检查两个导出符号和三个 ATen dispatch table，采集 profiler 并核对同一调用的设备计算与反向依赖。检查非默认流、并发流、异步错误、工作区不足及资源释放。 |
| 精度与功能 | 两套 ATK 分别执行 200 固定和 800 随机用例，记录 ATK wheel、独立种子、输入 SHA-256、shape/stride、模式与比较器版本。覆盖逐列索引、重复与空组、高维、标量及空张量、整数边界、特殊值和异常。使用独立 CPU Golden 核对完整输出和两个梯度，并记录 PyTorch 固定版本兼容性结果。 |
| 模型 | 对 Segment 聚合执行 FP32 与 BF16 AMP 各 80 步，核对前向、输入梯度、loss、参数更新及真实设备路由。 |
| 性能 | 测量 203 条冻结用例，按前后向关联全部计算 Kernel，每例恢复原地输入。单列 CUDA/NPU Event、Host 端到端和合计时间，保留原始 trace 和逐例对标结果。融合方案增加实际设备小算子组合对照。 |
| 内存 | 核对输入就绪基线、实际峰值、额外峰值及反复创建和释放。合并框架与设备运行时分配记录，对别名去重。对大于 500 MiB 的专项按任务书保留对应证据。 |
| 交付复现 | 在独立检出中绑定源码 commit、依赖和用例快照，复核 ATK、模型、性能、内存命令及报告生成。附件保留冻结清单和实测证据，记录环境、计时范围、GPU/NPU 输入校验和。 |

[ATK 发布仓](https://gitcode.com/AscendTest/ATK)
