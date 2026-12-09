# 需求背景（required）

## 需求来源

昇腾社区 12 月任务要求在昇腾 950 上用 C++ 和 Ascend C 实现两个设备接口 `aclSparseScatterReduce_amax`、`aclSparseScatterReduce_amin`，并使 PyTorch 原生 `scatter_reduce` 的前向和浮点一阶反向在 NPU 执行。本设计对应同一份任务书中的两个归约模式。[任务详情](https://www.hiascend.com/activities/task-center/details/975ada695d6944a18f63f6deb5c4a296?menu=tasks) · [任务书与验收用例](https://www.hiascend.com/p/resource/202612/2ae35818fd3748cda8625d82a104094a.zip)

## 背景介绍

图网络按目标节点聚合邻居特征，点云按体素选取各通道的极值。同一节点可被多次命中，不同通道的索引也可不同。ops-sparse 已有的 `aclsparseScatter` 面向稀疏向量到稠密向量的赋值，重复写入无法完成极值归约。新接口沿用工程的 handle、stream 和构建方式，为每个输出位置归约全部候选值，并在反向时识别所有并列极值。[现有 Scatter 接口](https://gitcode.com/cann/ops-sparse/blob/master/sparse/scatter/README.md)

# 需求分析（required）

## 需求描述

设备侧固定导出如下两个符号，共用张量描述及执行器。张量描述包含设备数据指针、逻辑 shape、以元素为单位的 stride、dtype、device、storage offset 及可访问存储范围。调用者提供可写的 output，函数返回公共 ABI 约定的状态码，提交的工作在 handle 所绑定的流上执行。

```text
aclSparseScatterReduce_amax(handle, self, dim, index, src, include_self, output)
aclSparseScatterReduce_amin(handle, self, dim, index, src, include_self, output)
```

## 需求拆解

| Torch 入口 | ATen schema | 输出与求导契约 |
| --- | --- | --- |
| torch.scatter_reduce、Tensor.scatter_reduce | aten::scatter_reduce.two | 返回独立存储。浮点输入按需保存反向所需张量。 |
| torch.scatter_reduce(..., out=out) | aten::scatter_reduce.two_out | 返回原 out 对象。使用 ATen 的 resize、重叠和别名检查，复用合法非连续 out 的 stride。启用梯度记录且输入需要梯度时按原生行为报错。 |
| Tensor.scatter_reduce_ | aten::scatter_reduce_.two | 返回并更新原 self。由框架处理叶子、视图、版本计数和保存值的检查，为合法原地反向保留更新前的 self。 |

在公共 Torch 后端现有三个实现的归约分支中接入两个符号。每次调用从线程当前 NPU 设备及流取得执行上下文，将 reduce 映射到固定入口。其余合法模式交还原有分发逻辑。若目标分支尚无公共注册，独立验收包提供可加载的注册，集成时由同一处维护 schema 实现，避免重复注册。构建检查包含头文件、动态库导出表、两个符号的直接调用以及三条 Torch 路径的 profiler 记录。[op-plugin 路由](https://gitcode.com/Ascend/op-plugin/blob/master/op_plugin/ops/opapi/ScatterReduceKernelNpuOpApi.cpp)

# 详细设计（required）

## 算子分析

### 数学公式

对 index 的每个逻辑坐标 p，令 q(p) 在 dim 轴取 index[p]，其他轴取 p 的对应坐标。令 S(q) 为所有映射到 q 的源坐标，R 由入口确定为 max 或 min。初值是否参与只影响已命中的位置。

| 条件 | 输出 y[q] |
| --- | --- |
| S(q) 为空 | self[q] |
| S(q) 非空，include_self=False | 对 S(q) 内所有 src[p] 取 R |
| S(q) 非空，include_self=True | 对 self[q] 和 S(q) 内所有 src[p] 取 R |

浮点一阶反向沿用 PyTorch 2.10.0 的 `scatter_reduce_backward`。对有限输入，设 A[q] 为 self[q] 等于 y[q] 的指示量，B[p] 为 src[p] 等于 y[q(p)] 的指示量。按冻结版本的转换与累加语义计算分母，然后分配梯度。

```text
N[q]        = A[q] + sum(B[p] for p in S(q))
D[q]        = grad_output[q] / N[q]
grad_src[p] = B[p] * D[q(p)]
grad_self[q] = A[q] * D[q]
若 include_self=False，对所有已命中的 q 将 grad_self[q] 置零。
```

例如 self=[2]、src=[2,2]、index=[0,0]，上游梯度为 1。两个模式的 N 都是 3。排除初值后 grad_self=[0]，grad_src=[1/3,1/3]。未命中的有限位置将上游梯度传给 self。遇到 NaN 时保留原生比较、除法、乘法及最后清零的顺序，单列分类结果。index 无梯度。[PyTorch 反向实现](https://github.com/pytorch/pytorch/blob/v2.10.0/torch/csrc/autograd/FunctionsManual.cpp)

### 支持数据类型

下表用于两个模式的实现和回归。完整验收表按模式、三个入口、是否求导、空与非空、确定性开关分别记录 PyTorch 2.10 CPU 的实际结果、拒绝阶段和设备比对结果。self、src、output 的 dtype 和 device 一致。[CPU 极值分发](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/cpu/ScatterGatherKernel.cpp) · [索引检查](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/ScatterGatherChecks.h)

| 参数 | 实现范围 | 边界检查 |
| --- | --- | --- |
| self、src、output | FP32、BF16 必测，另覆盖 FP16、FP64、int8/16/32/64、uint8 和 bool 的合法前向 | 整数按原宽比较，bool 的最大与最小等价于 OR 与 AND。浮点按输入精度选择原值。uint16/32/64、complex 不在 CPU 通用非空极值分发集合中，逐模式核对原生错误与空输入特例。 |
| index | 非空按冻结版本处理 int64 和 int32，读取后以有符号 64 位校验、寻址 | 浮点、负值、等于轴长的索引单列错误测试。空 index 遵循原生空路径的检查顺序。 |
| grad_output、grad_self、grad_src | 合法浮点训练组合，梯度的 shape、dtype、device 分别匹配对应张量 | 分别测试只求 self、只求 src 和同时求导；比较 FP64 与大整数时避免经 FP32 转换。 |

### 支持形状

非空常规张量满足 self、src、index 同秩，各轴 index.size(d) ≤ src.size(d)，非归约轴还须 ≤ self.size(d)。index 与 src 逐元素配对，无广播。合法负轴按秩规范化。标量按原生虚拟长度 1 的轴规则处理，输出保留标量元数据。空 index 仍走原生元数据和输出处理，函数式拷贝 self，out 写入 self，原地保持数据。反向验收限定 src.shape == index.shape。逐轴 64 位 stride 描述转置、切片和 storage offset，支持三维及以上；合并维度须对所有操作数同时保持寻址等价。运行时按秩传递通用描述，验证框架的合法秩边界和设备资源上限。[PyTorch 形状契约](https://docs.pytorch.org/docs/2.10/generated/torch.Tensor.scatter_reduce_.html)

## 算子实现

### 实现方案

#### 3.2.1 Host/Tiling 设计

Host 先验证 handle、输入输出设备、归约轴、可写性、类型、可访问范围和调用形式。计算元素数、最大偏移、字节数和对齐长度时使用带溢出检查的整数运算。Torch 层先处理 out 的 resize 与重叠规则，原始设备入口只接收已分配好的缓冲。保留原生允许的精确别名；若合法别名会覆盖以后仍要读取的 src 或 index，先在流上保存相关输入。非法重叠在调度前报错。

##### 分核策略

按 self 的全部非 dim 轴坐标分线，每条线拥有一组独立的输出位置。若该坐标落在 index 有效区域之外，整条线复制旧 self（原地时保留原值）。按连续内轴将相邻线组合成组，每个组的全部输出归属一个核；不同核之间不竞争同一逻辑目标。设组数 G、可用向量核数 C，使用 min(G,C) 个核，商余分配组数。非连续 out 或短尾可能共享写回对齐块，此时先写分离的连续暂存，再由按目标存储分配的写回阶段精确写入合法位置。小输入单核处理。

当线数不足且 dim 轴很长时，将源轴切成连续的 K 段。第一阶段按段并行生成私有的极值和命中标志；第二阶段由唯一负责该输出的核按段号合并，再应用一次 self。相同值的选择须保留冻结规则要求的顺序。即使所有 index 都命中同一位置，部分结果也没有跨核写冲突。阶段间通过同一流的 kernel 顺序建立依赖。

##### 数据分块和内存优化策略

Tiling 记录模式、include_self、输入索引宽度、规范化轴、各张量 shape/stride/offset、分组范围、源段长度、输出轴窗口宽度、尾块有效长度、工作区偏移及错误状态位置。向平台查询核数与可用 UB。令 L 为每 tile 的源元素数，U 为当前窗口的输出槽数；双缓冲源数据和索引占约 2L × (值宽 + 索引宽)，累加区占 U × (值宽 + 命中标志宽)。另计地址计算、掩码、对齐和 API 临时区，按各缓冲对齐后的总和反推可行的 L、U。

设一批处理 B 条归约线、每条窗口有 W 个目标，K 段的部分结果上界为 K × B × W × (值宽 + 命中标志宽)，再按实际布局计入对齐、状态和必要暂存。超过预算则缩小 B、W 或 K。窗口划分会使对应源段被重读，优先让目标轴完整驻留；用 profiler 检查重读流量与增核收益。每轮初始化命中位，第一份候选直接建立极值，避免用有限常量模拟整型端点或浮点无穷。临时存储按调用隔离，在使用它的最后一项流任务完成后才可回收。

##### TilingKey 规划策略

| 路径 | 触发条件 | Kernel 行为 |
| --- | --- | --- |
| 空索引 | 通过空路径元数据检查 | 按入口复制或保留 self，保留 shape/stride 和梯度关系 |
| 连续整线 | 连续布局、归约线充足且窗口可驻留 | 按组读取相邻通道，每个目标只完成一次最终写回 |
| 源分段 | 线数少而源轴长且有可用工作区 | 段内私有归约，同流第二阶段合并 |
| 通用步长 | 合法非连续、高秩或需切目标窗口 | 按各自 stride 计算地址并限制读写范围 |

模式和 dtype 选择比较器与索引加载器，include_self 只作用于最终归并。确定性开关遵循冻结版本的可用性；对接受的组合采用固定源顺序、固定段序和可复现的相等值处理，其他组合由适配层按原生规则报告。

#### 3.2.2 Kernel 设计

1. **Init**。解析 tiling 和本核边界，绑定 GM 张量、UB 队列与私有工作区。先在当前流运行索引预检 kernel，发现非法值即设置本次调用的设备错误标志。同流后续写入 kernel 在预检结束后读取标志，错误时跳过所有写入。同步的 Host 参数错误直接返回，运行期错误按公共 ABI 的同步点上报。
2. **CopyIn**。坐标以 index 的逻辑 shape 展开。连续 tile 分批搬入 src 与 index，对每个通道独立加载目标轴坐标。通用路径按各自的 stride 与 offset 取值，尾部只读有效元素；未覆盖的 src 区域不参与归约。
3. **Compute**。按目标槽更新命中位与局部极值。浮点比较单独处理 NaN、Inf 和有符号零，按冻结规则选择结果；合并段时传播 NaN 和命中标志。在原地模式先读取本组需要的旧 self，再完成最终合并。没有来源的槽保留旧 self。
4. **CopyOut**。按 output 真实布局写回，每个目标只有一个最终写者，尾部使用有界写入。跨步长视图保留保护区。反向优先复用原生 Autograd 的设备端比较、类型转换、scatter_add、gather、除法、乘法和掩码。逐项用 trace 验证依赖，缺失的 NPU 实现按相同顺序补齐，并检查合法原地路径读取的是前向前的 self。

## 支持硬件

| 平台 | 验证范围 |
| --- | --- |
| 昇腾 950PR | 正式功能、精度、性能和内存验收。记录设备型号及通过 ACL_DEV_ATTR_L2_CACHE_SIZE 得到的原始字节数，任务书参考设备为 117,440,512 字节。 |
| 昇腾 950DT | 构建、符号加载、设备执行和兼容性回归，单独记录型号、UB 与核数。 |

## 算子约束限制

设备端计算遵循调用线程的当前流。跨流消费先建立事件依赖，显式跟踪临时缓冲与保存张量的生命周期。准确区分描述符错误、设备或流错误、索引越界、地址溢出和工作区不足。合法非连续布局以实际可访问存储为界，拒绝原生不允许的可写重叠；非法轴、异设备、原地修改叶子或已保存张量的版本冲突按对应框架阶段报告。性能统计计入为满足这些契约而发生的复制、索引检查与临时处理。

# 可维可测分析

## 精度标准/性能标准

下列数值为实现阶段的验收目标。正式结果须绑定软硬件版本、输入哈希及原始 trace。

| 项目 | 覆盖与判定 |
| --- | --- |
| 用例与 Golden | 原生设备入口和 Torch 各使用 ATK 固定 200 条、现场随机 800 条，使用同版本 wheel 运行 atk case 和 atk task。CPU Golden 独立按逻辑坐标分组，读取相同量化后的输入，构造完整输出和两路梯度。记录 case ID、seed、分布、shape/stride、模式、入口、输入 SHA256 和比较器版本。 |
| 前向 | 整数和 bool 逐元素一致，有限浮点应是相应分组中被选的输入值。核对 NaN 位置、Inf 位置和符号；零符号按冻结 CPU 的逐模式规则或任务允许的结果集合检查并记录。所有入口检查空输出元数据、输出顺序与别名。 |
| 反向 | 对 FP16、FP32、BF16、FP64 分别取 atol=rtol 为 2^-10、2^-13、2^-7、2^-24。逐点误差应 ≤ atol + rtol × abs(golden)，匹配率 ≥ 0.99。最大有限绝对误差 ≤ max(类型下限, 32 × ULP(g_low))，相应下限为 1e-1、1e-2、1e-1、1e-10。g_low 在最大误差处按输出类型 RNE 舍入，ULP 取向 +Inf 的间距，端点取相邻有限值。按任务书另核非有限分类；前向或任一梯度不达标即整例失败。 |
| 性能 | 冻结清单 203 条逐例测前向及合法反向。GPU 使用 PyTorch 2.10.0 cu126，各端预热 ≥10 次，正式 ≥30 次，每次先求该接口范围内所有设备 kernel 耗时之和，再取中位数。每一适用方向的 GPU/NPU 比值 ≥0.3。另报前后向合计及同流 Event 数据，原地输入在计时外恢复。 |
| 内存 | 从输入和约定预分配输出就绪的实际在用基线开始，采集完整分配轨迹。所有规模 NPU 额外峰值 ≤ max(16 MiB, 1.5 × GPU 额外峰值)。本设计选择实测峰值路线，对输入输出物理存储去重后超过 500 MiB 的用例，再要求 NPU 实际总峰值 ≤ 1.5 × GPU。计入原地保存、框架外分配、连续化、掩码、计数及工作区。 |

专项按任务书中的 ACC-001 对 [1024,32] 的逐通道索引和空分组逐值检查，ACC-002 用 [513,17] 验证并列梯度，ACC-003 用 [7,19,33] 和 dim=1/-2 检查切片、非连续回写及特殊值。覆盖两个 reduce、两种 include_self、FP32/BF16、单独与联合求导，保留 [2] 与 [2,2] 的回归断言。性能定位分别跟踪 P-001 小输出启动开销、P-002 长尾重复和 P-003 高维非幂尾块。按 trace 区分瓶颈来自读放大、分段合并还是反向依赖。

## 兼容性分析

固定回归组合为 CANN 9.2.0-beta.2、PyTorch 2.10.0、torch_npu 2.10.0.post6，另记录驱动、固件、编译器、Python、op-plugin、ops-sparse、ATK wheel 和发布版本。两个设备符号分别用导出清单和直接调用验证；Torch 侧保存三个 schema 的 Dispatcher 表、加载库版本、正反向 profiler 和对应 stream。连续运行默认流、非默认流、双流并发及释放后重用测试，检查输出、版本计数和内存回落。集成新版本时按相同输入重放所有已接入模式，并对照被冻结的 CPU 支持表核对接口行为。
