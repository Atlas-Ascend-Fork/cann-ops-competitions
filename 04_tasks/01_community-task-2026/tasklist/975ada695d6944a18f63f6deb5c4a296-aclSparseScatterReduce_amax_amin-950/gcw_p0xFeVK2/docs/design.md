# aclSparseScatterReduce_amax / aclSparseScatterReduce_amin 算子设计文档（950）

# 需求背景（required）

## 需求来源

[12月社区任务：aclSparseScatterReduce_amax和aclSparseScatterReduce_amin算子开发（950）](https://www.hiascend.com/activities/task-center/details/975ada695d6944a18f63f6deb5c4a296)。以任务附件 `aclSparseScatterReduce_amax_amin_950_task_doc.md` 及配套冻结用例为验收依据。

## 背景介绍

面向图神经网络邻居特征选择、点云分组特征提取和分段上下界统计，在 ops-sparse 中提供最大值、最小值两种索引归约。Torch 用户沿用函数式、`out=`、原地接口和一阶自动微分。重复索引、空分组、非连续视图及并列极值梯度均属于必要功能。

# 需求分析（required）

## 需求描述

使用 C++ 和 Ascend C 实现两个真实导出的公共设备接口 `aclSparseScatterReduce_amax`、`aclSparseScatterReduce_amin`，并将以下三个 ATen 入口的两种 reduce 路由到相应接口：

- `aten::scatter_reduce.two`
- `aten::scatter_reduce.two_out`
- `aten::scatter_reduce_.two`

交付版本对齐 CANN `9.2.0-beta.2`、PyTorch `2.10.0`、torch_npu `2.10.0.post6`。950PR执行正式精度、性能和内存验收。按任务方确认，950DT与本次950PR为同一环境，已完成的950PR实测覆盖该项；实际型号仍记录为Ascend950PR_9579。正式验收启动时选择最新官方 ATK，并记录 wheel、版本和输入 SHA256。

## 需求拆解

| 工作项 | 设计与验证内容 |
| --- | --- |
| 公共设备接口 | Tensor 描述、ABI、状态码、工作区查询、动态符号、handle device/stream |
| 前向 | 两种 reduce、两种 include_self、空分组、重复及长尾索引、多维、合法 stride |
| Torch 适配 | 三个 Dispatcher 入口、返回对象身份、resize、重叠检查、版本计数 |
| 一阶反向 | 按冻结PyTorch计数公式实现设备反向，核对grad_self、grad_src与NPU依赖执行 |
| 精度 | 原生与 Torch 各固定200、现场随机800，独立 Golden 和特殊值专项 |
| 性能与内存 | 冻结203例，前反向分别计时，完整分配追踪、多流和资源回收 |

# 详细设计（required）

## 算子分析

### 数学公式

对 index 的逻辑位置 p，目标 q 除 dim 轴替换为 index[p] 外，其余坐标与 p 相同。令 S(q) 为所有映射到 q 的位置集合，R 为 max 或 min：

```text
S(q) 为空：                         output[q] = self[q]
S(q) 非空，include_self=False：     output[q] = R(src[p], p ∈ S(q))
S(q) 非空，include_self=True：      output[q] = R(self[q], src[p], p ∈ S(q))
```

### 支持数据类型

依据固定 PyTorch 2.10.0 CPU 接口逐模式核对，amax、amin 的支持情况如下。索引使用 int64；空 index 的位宽、维度跳过规则与冻结版本一致，但输入输出的 dtype、device、容量等元数据仍校验。

| self/src/output dtype | 前向 | 一阶反向 |
| --- | --- | --- |
| float16、bfloat16、float32、float64 | 支持 | src.shape==index.shape 时支持 |
| int8、uint8、int16、int32、int64、bool | 支持 | 不适用 |
| uint16、uint32、uint64、complex64、complex128 | 拒绝 | 不适用 |

整数和 bool 精确比较。INT64 不转换为浮点；FP64 使用位序比较，不依赖设备 FP64 比较算术。FP16/BF16 保留所选值的原始有效位。NaN 分类传播但不保证 payload；混合零符号选择 amax 为 +0、amin 为 -0，未命中位置保留 self 原位。特殊值最终依据冻结版本规则在设备上复核。

### 支持形状

支持标量、空张量、1至64维、正负 dim，以及合法的非连续输入输出。标量按冻结版本的有效一维规则处理。非空 index 满足各轴 index.size(d)<=src.size(d)，非归约轴额外满足 index.size(d)<=self.size(d)。不广播 index 与 src。

输入可以包含合法零步长视图，输出必须无内部重叠，输出形状等于 self。支持不同 stride、storageOffset 和带空洞的可写视图。原地仅允许 output 与 self 对应同一视图；拒绝危险的部分重叠，以及 output 与有效 src/index 的重叠。共享分配的互不重叠视图通过实际地址集合检查。

## 算子实现

### 公共 ABI 与 Host

新增 `aclSparseTensor`：data 指向分配起始地址，sizes、strides 为 Host 元数据，rank、storageOffset、storageBytes、dtype、device 明确描述存储；偏移与步长以元素为单位。设备内存保持存活直到流执行完成，Host 元数据在调用返回前复制到 launch 参数。

```cpp
aclSparseScatterReduceGetWorkspaceSize(&self, &bytes);
aclsparseSetWorkspace(handle, workspace, bytes);
aclSparseScatterReduce_amax(handle, &self, dim, &index, &src, includeSelf, &output);
aclSparseScatterReduce_amin(handle, &self, dim, &index, &src, includeSelf, &output);
```

两个设备入口返回 ops-sparse 状态码。Host 检查 handle、dtype/device、维度、轴、shape/stride、乘积溢出、容量、输出重叠与 workspace，归一化 dim 并生成 `ScatterReduceMeta`。handle 所属设备与调用线程当前设备保持一致，所有核使用 handle 的 stream。越界索引在设备端检查并触发设备异常，异步错误需在同步边界检查。

### 分核与 Kernel

采用元数据发布与 arch35 SIMT 三阶段设计，每个 block 256线程，block 数依据实际 AIV 核数与 max(outputNumel,indexNumel) 限制；线程使用 grid-stride 循环覆盖尾部。元数据包含至多64维的形状、各输入输出 stride 与存储偏移，避免错误地将非连续输入连续化。

0. **Metadata**：单block把元数据写入4KiB工作区头部并刷新数据缓存。SIMT阶段仅传递全局元数据指针，避免线程栈复制64维数组。
1. **Init**：将 self 编码为有序 key（64位输入使用uint64，其他输入使用uint32）；include_self=False 时初始化最小 key。每个输出位置的 hit 标记置零。
2. **Reduce**：按 index 逻辑坐标独立计算 index/src 物理地址及目标逻辑位置。对 key 执行对应位宽的原子 max，整数对 hit 执行原子交换；浮点编码的0是未命中哨兵，省去命中标记原子操作。amin 通过反转数值顺序复用同一归约流程。
3. **Finish**：已命中位置解码最终 key；未命中位置读取原 self。按 output stride 写回，保护视图空洞及其他输入存储。

四个 kernel 在同一 stream 顺序提交，阶段之间依靠流顺序建立全局依赖。更新阶段不写 output，Finish 中读取/写入的 self/output 允许相同视图，因此合法原地执行不破坏归约输入。重复索引只经过原子操作，不依赖线程到达顺序选择有限极值。

二维dim=0的FP32/BF16路径直接按行列寻址，连续命中同一目标时先在寄存器合并再原子更新。源行数不超过256的小规模输出采用每线程负责输出位置的扫描归约，先读取该位置self再独立写回，避免全局原子争用；中等规模按32源行分段扫描，并将段结果原子归约；三维中间轴FP32直接展开坐标。专用寻址仅在索引计数可用32位表达时启用，其余输入保留64位通用路径。

有序编码区分有符号整数、无符号整数、IEEE 浮点和 BF16。符号位映射保持数值大小顺序，NaN 映射为最高 key，amin 的 NaN 仍单独映射最高 key。FP16/BF16 的全部65536种位模式分别纳入 CPU 编码专项。

### 工作区与生命周期

二维FP32/FP16/BF16且self.numel()≥1048576时采用UB分块路径，归约轴0/1均支持。每个任务处理一个非归约坐标和最多16384个目标行；比较键或反向计数数组声明为`__ubuf__ uint32_t[16384]`，单数组65536字节，循环复用。索引、输入、结果和梯度按原stride直接读写；比较掩码、类型转换只使用标量寄存器。元数据以176字节标量参数传入，前向公共workspace查询返回0，融合反向无GM计数/掩码/连续化临时张量。反向源归约长度小于2^31−1时使用该路径，计数低31位记录并列数，高位记录索引命中。

正式最大规模self=[262144,16]、src/index=[4194304,16]，FP32、dim=0、非连续视图、amax、include_self=False，物理IO=1979711468字节。实际设备56个AIV，L2查询134217728字节。每核三种dtype分支数组保守合计196608字节；将链接ELF中编译器前缀及对齐也计入，最高UB地址端点为245760字节/核，总上界245760×56=13762560字节（13.125MiB），小于min(117440512,134217728)。前后向顺序执行并复用片上空间，不相加。实际调用追踪分别只有`scatter_reduce_onchip`和`scatter_reduce_backward_onchip`，对象ELF含对应`.ubuf`段。对象、原始trace、公式和可复核解析脚本均随交付保存。

形状和轴影响分块任务数，dtype选择编译分支，索引分布影响原子竞争；三者不增加UB分配上界。functional/out/原地入口复用同一设备路径，原地求导保存初值属于输出生命周期中的HBM占用，单独计入分配追踪。其余规模、秩和类型保留通用路径：前向GM工作区4096+align_up(12×self.numel(),256)，融合反向8192+8×self.numel()。这些GM路径的实际分配计入对应常规用例追踪。

handle默认4MiB缓存按native分配计入HBM。Torch分配历史、官方runtime申请、输入就绪标记按地址和生命周期核算，reserved段与张量allocated分开报告。常规340阶段最大额外上界11018240字节；大规模前向首次额外20971520字节包含16MiB返回输出和4MiB缓存，反向285212672字节为返回梯度分配。工作区上界与这些输出/梯度实际HBM占用分别记录，见`onchip_workspace_validation.md`和`memory_reconciliation.md`。

## 支持硬件

| 硬件 | 用途 | 当前设备验证状态 |
| --- | --- | --- |
| 昇腾950PR | 正式精度、性能、内存验收 | CANN编译、3项原生冒烟与Torch专项通过，正式验收进行中 |
| 昇腾950DT | 按任务方确认与本次950PR为同一环境 | 已由上述950PR实测覆盖 |

## 算子约束限制

- 布局为 strided，设备实现维度上限64；不支持负 stride、重叠可写输出和稀疏布局。
- self/src/output 的 dtype 与 device 一致，非空 index 为 int64，同一设备。
- 一阶反向范围为浮点且 src.shape==index.shape；整数不求导，out 求导遵循框架拒绝行为。
- workspace 容量、对齐、独占使用与异步内存生命周期由接口契约约束。
- 950PR前后向、并发/释放、FP64精细掩码及确定性专项已验证；完成官方runtime及Torch逐事件内存核算，并完成大规模片上UB工作区专项。

# 可维可测分析

## 精度标准/性能标准

| 验收项 | 标准与执行方式 |
| --- | --- |
| 官方精度 | 原生、Torch 各固定200+独立种子随机800，使用最新官方 ATK case/task 流程，原始附件及输入保留 SHA256 |
| 前向 | 独立 CPU Golden 按逻辑坐标分组；整数/bool精确，浮点核对所选值，特殊值分类及符号单列 |
| 梯度 | FP16/BF16/FP32 分别使用任务书混合容差2^-10/2^-7/2^-13，FP64使用2^-24，匹配率和最大误差同时满足任务书阈值 |
| 行为 | 三个入口、原地身份与版本、resize、标量/64维、空index、非法参数、保护区、确定性和多流 |
| 性能 | 冻结203例；前向及合法反向分别 GPU Kernel/NPU Kernel>=0.3，至少10次预热、30次正式采样；一次调用的核耗时求和后取中位数 |
| 内存 | 各规模额外峰值<=max(16MiB,1.5×GPU额外峰值)；超过500MiB物理输入输出时采用片上工作区路线，提交UB实现、ELF段、运行trace及完整分配追踪 |

精度比较器完整沿用任务附件规定的元素匹配率>=0.99与最大有限绝对误差限制：FP16/BF16为 max(1e-1,32×ULP)，FP32为 max(1e-2,32×ULP)，FP64为 max(1e-10,32×ULP)。NaN内部编码不比较，Inf及零符号按固定规则检查，任一梯度失败则整例失败。

### 已执行的无卡开发验证

macOS arm64、Python3.12、PyTorch2.10.0、NumPy1.26.4 下统一运行2325项，全部通过：

- 1261项语义与共用编码/索引检查，包括固定200属性、随机800属性、独立 Golden、并列梯度与 FP16/BF16全位模式。
- 1063项实际 Host/Kernel 便携执行检查，使用测试专用 ACL/SIMT 声明与启动替换，启用未定义行为检查；覆盖存储边界、非法元数据、标量组合、空输入、工作区、别名和保护区。
- 1项独立进程编译并执行实际 Torch 桥接的综合检查，覆盖96种前反向组合及三类入口、版本/别名和确定性专项。

上述便携测试运行于CPU测试环境，不能代替设备验收。950PR_9579、CANN9.2.0-beta.2、Python3.10.12、torch2.10.0+cpu、torch_npu2.10.0.post6、官方ATK26.11.11实机编译通过；原生3项gtest及Torch入口/版本/并列极值/特殊值/别名/stride/流回归通过。最终官方ATK原生固定200、随机800，Torch固定200、随机800均通过，共2000例0失败，按逐route原始profiler确认设备执行。补充120组复制、480组梯度、FP64精细掩码及90次反向释放/40次双流并发回归通过，释放后Torch allocated回到0。

203例/340阶段已完成10次预热、每阶段50次正式Kernel/Event采集并与任务附件GPU CSV逐例SHA256和spec对应，全部达到0.3。最终NaN及工作区检查版本全量复测340/340达标，最低倍率0.309902；结果以task_submission/3.1报告和绑定源码哈希为准。计时采用显式Event::record的begin/end，内部recordStream事件单独排除，保留原始trace和设备时钟派生区间，附件28个文件保持原字节。

203例和超过500MiB专项均采集Torch完整分配历史及ACL/runtime分配记录。官方msprof补采203+1例，119次runtime申请与独立日志地址、字节数及顺序一致。逐事件重放核对41040个allocated基线/结束点和40836个snapshot，全部一致。框架预留段按地址去重，张量分配与框架外native的常规最大额外上界为11018240字节，340个阶段均低于16MiB。大规模物理IO1979711468字节，前向含首次handle缓存的额外上界71307264字节，反向318775296字节。统计口径及342阶段报告见`memory_reconciliation.md`。实际L2查询为134217728字节。

指定torch_npu2.10.0.post6配套源码完整主库已构建、链接并加载。构建入口使用公开的入口及辅助函数版本回移补丁，11个编译文件哈希逐项核对一致。Torch固定200+随机800全部通过，489+875条route有设备kernel；120复制、480梯度及释放/并发专项通过。同一完整主库203例/340阶段全量性能复测全部≥0.3，最低0.309902。构建基线、补丁及原始日志见`release_integration_validation.md`。

实现PR：[ops-sparse #767](https://gitcode.com/cann/ops-sparse/pull/767)、[op-plugin #6508](https://gitcode.com/Ascend/op-plugin/pull/6508)。两者均由gcw_p0xFeVK2（🦄）提交，开放评审；设计PR #4345保持开放。

### 上卡执行与交付

按安装依赖、构建、环境预检、原生 gtest、Torch设备专项、官方 ATK、性能和内存专项的顺序执行。预检保存驱动/固件、CANN、编译器、Python、torch/torch_npu、op-plugin/ops-sparse/ATK版本与提交、导出符号及注册表。记录实际型号及 `ACL_DEV_ATTR_L2_CACHE_SIZE` 原始查询值。

性能对照读取任务附件GPU CSV，逐项核对spec及输入SHA256。大规模内存采用任务书3.4第2项片上工作区路线。交付包含NPU原始trace、Kernel/Event样本、完整分配历史、重复释放/多流记录及精度/性能/内存xlsx与日志。

## 兼容性分析

仅新增两种 aclSparse 设备入口、描述与查询接口，不改变已有算子语义。Torch 分支限定950上的 amax/amin，其余模式沿用现有路由。正式合入时按目标分支统一注册归属并回归已合入模式。设备实现与 Torch 适配分别提交 ops-sparse、op-plugin，动态库导出和安装头文件同步交付。

参考：[PyTorch2.10接口](https://docs.pytorch.org/docs/2.10/generated/torch.Tensor.scatter_reduce_.html)、[冻结反向实现](https://github.com/pytorch/pytorch/blob/v2.10.0/torch/csrc/autograd/FunctionsManual.cpp)、[官方ATK](https://gitcode.com/AscendTest/ATK)、[ops-sparse](https://gitcode.com/cann/ops-sparse)、[op-plugin](https://gitcode.com/Ascend/op-plugin)。


## 最终UB版本验证

原生及指定post6完整集成库正式ATK共2000例通过，72组UB轴/dtype/模式/include/入口组合通过，4项原生gtest通过，本地2337项通过。最终203例340阶段性能全部≥0.3，最低0.309901692。新版内存203+1例、342阶段、20520次调用已完成逐事件核算，41040个allocated端点及40836个snapshot核对一致。详细证据见`task_submission/evidence/onchip`。
