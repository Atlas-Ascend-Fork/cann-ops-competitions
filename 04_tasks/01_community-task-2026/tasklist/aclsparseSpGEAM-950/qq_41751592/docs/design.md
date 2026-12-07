# 需求背景（required）

## 需求来源

任务：aclsparseSpGEAM/aclsparseSpGEAM_nnz 算子开发（950），
任务 ID `9156235b6a5e4705ac2aa63882aaa51f`。
本文结构依据本仓库 `04_tasks/01_community-task-2026/resources/design_template.md`。
实现位于 ops-sparse，设计归档位于本仓库，不重复建设算子工程。

## 背景介绍

### SpGEAM 算子实现与优化

稀疏线性组合用于图计算、迭代求解和科学计算。需要在不将 A/B 稠密化的前提下，
生成排序 CSR 结构并计算数值，且支持在结构不变时复用分析结果。
Generic 三阶段 API 与 torch.add 的结构和计时合同不同，必须分别实现并验证。

### SpGEAM 实现现状分析

本次从 ops-sparse 提交 `6ca310f56fe33e051038358302a13935057fd61a` 扩展，
复用已有上下文、CSR 描述符和构建框架，新增 SpGEAM 三阶段接口及 arch35 实现。
这是新增算子，不是将模板中的 Addcdiv/TBE 算法迁移到本任务，也不以 SpGEMM 稀疏乘法代替稀疏加法。
已有 torch.add 公共接口不能独立暴露 Generic workspace/nnz，不能作为本任务三阶段基线。

| 参数 | 含义 | 内存/数据类型 | 支持类型 | 约束 | 形状 |
| --- | --- | --- | --- | --- | --- |
| handle | 库上下文和 stream | Host opaque handle | aclsparseHandle_t | 有效句柄 | 标量 |
| A/B | 只读输入 CSR | Device row/col/value，Host 描述符 | FLOAT32/COMPLEX64；INT32/INT64 索引 | 同形状、同类型、同 base，逐行严格有序无重复 | 逻辑 [m,n]；row=[m+1]，col/value=[nnz] |
| alpha/beta | 只读输入系数 | Host scalar pointer | 与 computeType 相同 | 不支持 Device 标量 | 各 1 个 |
| C | 独立输出 CSR | Device 数组，Host 描述符 | 与 A/B 相同 | 不别名，nnz 后绑定列/值，保留行指针 | [m,n] |
| opA/opB | 操作属性 | enum | NON_TRANSPOSE | 其他操作明确拒绝 | 标量 |
| alg | 算法属性 | enum | DEFAULT/ALG1 | 当前共用自动分派实现 | 标量 |
| spgeamDescr | 查询/分析状态 | Host opaque descriptor | aclsparseSpGEAMDescr_t | 按阶段使用 | 标量 |
| bufferSize/externalBuffer | 工作区大小/设备空间 | Host size_t / Device bytes | 字节容量 | 足量、128B 对齐且不与输入输出重叠 | 查询结果决定 |

### SpGEAM 算子功能分析

输入为 A、B、alpha、beta 和操作/类型/算法属性；输出为 C 的 nnz、rowOffsets、colIndices、values。
查询只确定工作区；nnz 独立确定结构；compute 在已有结构上计算当前数值。
Generic 计算双系数线性组合；ATen 计算 A+gamma*B，支持范围与零系数结构规则分别说明。
前向不广播、不稠密化 A/B，不提供 CPU fallback。

# 需求分析（required）

## 需求描述

计算 `C = alpha*A + beta*B`。A/B 同形状 m×n，CSR 行内严格有序无重复。
本期仅非转置，FLOAT32/COMPLEX64，统一 INT32/INT64，base 0/1，无混合精度。
提供 create/destroy、bufferSize、nnz、compute；ATen 支持 FP32/COMPLEX64 前向和 FP32 一阶反向。
不支持类型/格式/转置须显式拒绝，不静默降精度或回退 CPU。

## 需求拆解

1. Host 校验描述符、类型、标量、地址、别名、索引与 workspace 的可表示范围。
2. nnz 独立生成行指针和 nnz，不能触碰尚未分配的 C 列/值。
3. compute 读取当前值/标量，在设备生成有序列索引和数值。
4. 保存稀疏分析映射，结构合同变化时强制重新查询和分析。
5. 真正注册 ATen，并区分 gamma=0 与 C API 零系数语义；实现 FP32 VJP。
6. 提供官方 ATK、原生专项、性能原始证据和明确的未测清单。

# 详细设计（required）

## 算子分析

### 数学公式

`C = alpha × A + beta × B`；ATen 为 `C = A + gamma × B`。

alpha/beta 非零时取两侧结构并集；单侧零取活跃侧；双零输出空结构。
零系数按输入精度的精确零判断，复数实虚部均为零才是零。
显式零与相消不剪枝。零系数侧数值不参与计算，防止 NaN/Inf 污染。
COMPLEX64 使用实虚分量进行乘加，无高精度混算承诺。

### 支持数据类型

value/compute 为 FLOAT32 或 COMPLEX64，保持输入与计算精度相同；
row/col 统一 INT32 或 INT64，支持 base 0/1。
DEFAULT/ALG1 两枚举采用同一自动分派实现。
不支持 FLOAT64、COMPLEX128、FP16、BF16 或混合值/索引类型。

INT64 公共接口和数组访问不会静默转 INT32；仅经 Host 范围检查后的内部位置映射可用 INT32。
不能把“小型 INT64 用例通过”视为已验证所有极限地址空间。

### 支持形状

A/B/C 为同形状二维 m×n CSR，m/n≥0，不支持广播和 batch。
设备物理缓冲区为连续一维 rowOffsets[m+1]、colIndices[nnz]、values[nnz]。
合法空维度、单行/列、长宽不等、非对齐和长行均有专项；零长度列/值允许空地址。
尺寸、偏移和实际申请容量必须可由索引类型与 size_t 表示，极限容量不以小样本通过代替证明。

## 算子实现

### 实现方案

#### 3.2.1 host侧设计：

文件：`sparse/spgeam/arch35/spgeam_host.cpp`。
复用库的 handle、CSR 描述符、stream、GetSize 和 SetPointers，无新增平行矩阵模型。
Host 检查元数据、Host 标量、设备指针属性、128 字节 workspace 对齐及输入/输出交叠。
数组的真实分配容量无法从当前裸指针 ABI 完整获知，由调用方保证。

SpGEAM 描述符保存 queried/analyzed、identity、workspace、输出行指针与 nnz。
状态机为 `Created → Queried → Analyzed → 可重复 Compute`；新查询清除 analyzed。
identity 包含矩阵/结构指针、m/n/nnz、handle、stream 与 epoch、dtype/index/base/alg、标量零类别。
值指针和非零标量数值不属于结构身份，可在结构不变时更新。
同址原地修改 CSR 结构不能通过地址身份检测，调用方必须重新查询和分析。

nnz 先清除分析有效标记，提交结构 Kernel，同步本 stream，回传 16 字节 nnz/错误码；
成功后更新 matC.nnz 和分析状态。compute 检查 workspace/C 行指针/nnz 与分析一致，
只提交数值 Kernel；调用方同步后方可释放资源。
描述符注册与阶段检查由进程互斥锁保护，会串行化相应 Host 临界区，不声明无限并发。

##### 1. 分核策略：

`SpGeamTiling` 传递行列规模、nnz、base、index64/complex、useA/useB、mapped/compact/narrow、
分块数、错误槽位和标量实虚部。核心数从运行时查询，不固定假设 56 核。
小输入采用较少调度；较大输入根据 m、nnz 和索引范围选择通用映射或逐行分析路径。
mapped 路径分核上限为可用 AIV 核数，并依据 max(rows, activeNnzA, activeNnzB) 分摊任务；
row-analysis 路径以每组 64 行确定 block 数；小路径使用较少 block 降低启动成本。
尾行和非整块按实际 m/nnz 屏蔽，不能越界读取补齐元素。

##### 2. 数据分块和内存优化策略：

固定参数包括扫描 chunk=512、映射/快速线程=512、tile/analysis rows=64。
本实现采用这些固定局部块布局和对应 UB 临时区，不声称已实现运行时 UB 容量自动寻优或通用 double buffer。

workspace 查询预留 128 字节元数据，元素空间以 int64 容量预算，最终向上对齐 128 字节：

```text
small: elements = rows + chunks
mapped: elements = 2*activeNnzA + activeNnzB + 1 + chunks + errors
row-analysis: mapped elements + 2*rows
bytes = align_up(128 + elements*8, 128)
```

实际使用紧凑位置映射时可小于保守容量，但报告必须统计完整实际申请块。
算子自身无额外隐式设备 workspace 申请；库 handle 既有工作区另记，不能漏算。
有界数组的布局和索引计算有 Host 范围检查及设备错误标记，不等同完整越界工具证明。

##### 3. tilingkey规划策略：

Generic API 直接下发 SpGeamTiling，没有额外的图模式 TilingKey 注册；
通过 index64/complex、useA/useB、mapped/compact/narrow、blocks/chunks 等字段选择模板和路径。
Host 只给规模和候选提示，连续/交错/边界结构必须在设备验证，不能以提示省略校验。
支持四种 value/index 组合；编码不满足条件或遇异构行时回到通用稀疏映射。

#### 3.2.2 kernel侧设计：

文件：`sparse/spgeam/arch35/spgeam_kernel.cpp`。
小输入进行有序归并计数；一般输入构造稀疏元素的归并位置映射，
以分块计数/前缀写出 C 行指针。数值阶段按映射写出列与 alpha*a+beta*b，
不使用浮点原子归约，无 m×n 中间稠密矩阵。
顺序由有序索引和确定性前缀确定；重复执行需逐位比对结构与数值。

对运行时可验证的行，提供连续区间、互补 stride-2、连续区间含 stride-2 子集、
边界前后双区间路径。编码元数据代替逐元素映射读写。
负 int64 元数据包含起点、长度、nnz 与类型标志；宽索引/宽行或结构不满足编码条件时回退。
分派提示不替代验证：异构后续行、无序/重复索引仍必须走校验或返回错误。
tile flags 区分通用映射、边界和未压缩区间，混合 tile 不可误用首行结构。

连续、strided、mixed 数值模板分离，消除不需要的动态分支；分块前缀偏移可使用局部 UB，
减少重复 GM 读取。各路径复用同步安全的调度结构，不保留临时 flush/debug 路径。
这些特化依据实时 CSR 内容，不依据用例 ID、种子或预存结果。

#### 零系数与空输入

useA/useB 从 Host 标量精确零产生，非活跃侧不会读取 values。
m=0 时行指针仍长 1；n=0、单侧空、双空输出合法 base 行指针及 nnz。
nnz 成功后的 C 行指针保留，不可被 SetPointers 阶段重新清零。
输入值只读，C/workspace 不与输入别名。

#### ATen 注册和结构转换

Python OpBuilder 首次真实调用 JIT 加载 C++ 桥接；使用当前 torch 选择的 C++ 标准，
不以 C++17 覆盖 torch 2.14 所需的 C++20。
注册 SparseCsrPrivateUse1 的 add.Tensor/add.out 和 AutogradPrivateUse1 包装；
非 CSR 路径重新分派框架原实现，不修改 torch.add 或 Tensor 方法。
公共注册框架避免与 SpGEMM 的 backward helpers 重复注册。
成功前向真实调用 bufferSize、nnz、compute，可查询 C API 调用计数。

Torch gamma=0 必须保留 B 独有坐标。桥接为 B 构造设备零值暂存并传非零系数，
保留并集同时隔离 B 的 NaN/Inf；不将 A/B 稠密化。
out= 使用独立计算结果更新用户输出，拒绝输入别名及启用梯度且需要梯度的调用。
当前 compressed-index invariant checker 的框架 CPU 回退由本扩展设备校验替代：
仅支持非 batch 连续 INT32/INT64 CSR/CSC 索引，Host 只取布尔检查结果。
这是进程级 ATen 注册影响，不能描述为只影响一个算子对象。

#### FP32 Autograd 与保存状态

`dA=G`，`dB=gamma*G`；按 ctx.needs_input_grad 仅生成所需梯度。
值叶子的梯度通过设备 sparse_mask，在原 CSR 顺序收集 G 的坐标值。
支持稠密 G 与合法 CSR G，后者使用设备 scatter 构造稠密逻辑梯度；缺失坐标为零。
gamma=0 对 B 产生显式零梯度，避免非有限 G 乘零污染。
不修改上游梯度；只支持一阶，COMPLEX64 需要求导、原地和高阶求导明确拒绝。

自定义 Function 不保存 A/B Tensor，仅保存 Host 系数和求导需求。
values 叶子链的 CSR 构造器仍保存框架状态；不能把自定义层无 save_for_backward 解释为整图零保存。
稠密 G/完整稠密梯度是 O(m*n) 训练 IO，必须申报，不属于将 A/B 稠密化的前向捷径。
两类叶子各 100 轮回收专项通过，但全图保存状态、临时区和异常路径的完整峰值证据待补齐。

## 支持硬件

| 芯片/编译目标 | 实现覆盖 | 已实测状态 |
| --- | --- | --- |
| Ascend 950PR / arch35 / DAV_3510 | 本次新增路径 | Ascend950PR_9579 已测 |
| Ascend 950DT / arch35 | 任务要求覆盖，尚不能据 PR 结果认定通过 | 未测，需独立环境验证 |
| 非 arch35 平台 | 本次不新增实现 | 不声明支持 |

## 算子约束限制

不支持混合 dtype/index、转置、其他稀疏格式、batch、非连续裸数组和输入输出别名。
所有底层资源需在 stream 完成后释放；描述符销毁不代替调用方同步。
本设计不声称已通过 950DT、GPU/NCU 或完整社区门禁。

# 可维可测分析

## 精度标准/性能标准

### 验收标准与来源

| 验收标准 | 判定方法 | 标准来源 |
| --- | --- | --- |
| Generic 结构精度 | nnz、rowOffsets、colIndices 的 dtype、shape、值逐项完全一致；列有序无重复，显式零和相消不剪枝 | 任务书 2.1、3.2；附件 accuracy_compare.py |
| 有限值 FP32/COMPLEX64 | 以已量化输入升 float64/complex128 的独立稀疏公式作 Golden；复数实虚分量独立比较；abs(actual-golden)≤2^-13+2^-13×abs(golden) 的比例≥0.99，最大误差点再满足 absErr≤max(1e-2,32×ULP) | 任务书 3.2；附件 spgeam_mixed 比较器 |
| 特殊值 | NaN/Inf 位置与分类、Inf 符号一致；零系数隔离非活跃值；特殊值单独统计，不抵扣有限值精度 | 任务书 2.1、3.2；附件 spgeam_special 比较器 |
| 确定性/只读 | 固定输入连续至少3次逐位一致；输入和系数不被改写 | 任务书 2.1、3.5 |
| ATen 前向/反向 | 官方前向/反向各200+800；前向 CSR 结构逐项比较，FP32 VJP 按相同混合精度合同验证，gamma=0 保留并集 | 任务书 2.2、2.3、3.5 |
| 性能 | 950PR/950DT 分别对203输入×3范围，每项预热≥10、采样≥30；每次全部 Kernel 总耗时再取中位数，GPU/NPU≥0.3 | 任务书 3.3；附件 performance_cases.json |
| 内存与生命周期 | 独立记录实际 IO/工作区/handle/峰值及 L2 来源；按任务书 L2 分支验证，创建释放和训练回收≥100轮，并有完整内存/越界证据 | 任务书 3.4；附件性能适配器合同 |

标准来源对应任务附件 `aclsparseSpGEAM_950_task_doc.md` 和 `test_cases/atk/accuracy_compare.py`，
原始字节归档在个人代码仓 `task_submission/fixtures/task/`。不套用模板示例的 Addcdiv/TBE 指标。

### 当前修订与复测（不代替验收标准）

实际测量源码提交 `b0228d0384c65a2c419caf31bfaa6224151fb4a3`。
针对静态检查拆分Host校验、SIMT计数/映射/计算和ATen桥接辅助函数，使用受检复制；
Python参数校验拆分并补充20项CPU-only校验回归、整理导入、日志和profiler路径。
官方输入、Golden、比较器、误差阈值、Kernel策略及API合同保持不变。

新主机 `f1b8189fbf03`：Ascend950PR_9579、openEuler24.03 LTS-SP4、Python3.11.6、
CANN9.2.2、driver25.7.rc1.10、cmake3.31.12、GCC12.3.1；ATK仍为26.9.8。
SSH、真实卡型、健康及最小计算预检通过后，重新编译并安装原生库及Python桥接。
已测库及安装库SHA256相同：`768240ecffbd435cc5f04e946418f77cec2771be52c0c71f0ccf2004bf576901`。
原生28/28、完整Python81项和24 subtests通过，含ATen37项，不重复相加；
离线42项与完整组合存在包含关系。两类训练叶子各100轮正常回收，原始JSON保留。

两轮完整性能各203×3=609/609过线，最低附件GPU汇总/NPU Kernel比为
0.31691091882158756、0.31956423059464373。工作区含handle最大29634048 bytes，
含实际Device IO最大63386624 bytes；设备L2为134217728 bytes，统计边界不变。
2026-12-04T03:40:07Z至03:56:37Z完成六组官方精度3000/3000：
C API固定200（有限184、特殊16）及独立800（有限776、特殊24），
ATen前向和反向各200+800。全部同次实际输出由原版比较器离线复核通过，
适用有限分量最小matchedRatio=1.0，最大有限分量maxAbsErr=4.908620866217461e-06。
空输出和特殊值比例仍明确不适用；复数实虚部分列，反向包含梯度。
本轮六张真实SSH终端截图覆盖环境、执行中、C API、ATen、误差和两轮性能结果核验。
186例、1648个张量只是明确披露的原始输出样本；3000例官方报告和误差明细全量提交。
全量原始张量保留远端，不作为Git或验收ZIP的强制附件。
新证据位于个人报告仓 `task_submission/evidence/ci20261204/`、`ci20261204-perf{,-repeat}/`、`install-b0228d0/`。

### 历史 v57 实测结果（不作为当前修订通过依据）

| 验收项 | 当前实现/证据 | 状态 |
| --- | --- | --- |
| C API 官方固定 200 | finite 184/184，special 16/16，当前 v57 | 已测通过 |
| 当前库新种子独立 800 | finite 776/776，special 24/24，冻结v57 | 已测通过 |
| ATen 官方前向/反向各 200+800 | 前向1000/1000，反向1000/1000，冻结v57 | 已测通过 |
| 原生专项 | 28/28，另有内存复用重复专项 | 已测通过，不等于全量验收 |
| 安装后 Python | 55 passed、24 subtests passed，含 ATen 37 | 已测通过 |
| 950PR 203×3 对照 | 两轮各 609/609；最低 0.3163255117 / 0.3155692798 | 附件 GPU 汇总开发门槛通过 |
| 950DT / GPU 原始基线 | 未取得对应设备及完整原始证据 | 未完成 |
| 完整内存/越界/训练证据 | 只有局部计量及回收专项 | 未完成 |

最终六组官方精度共3000/3000通过，精度主机44c5c8e08378为Ascend950PR_9579，
Ubuntu22.04.5 LTS；与旧性能主机74866808dbe2不同，冻结库SHA256一致。
同次保存DUT/Golden由原版比较器离线复算，适用有限分量最小matchedRatio=1.0，
最大有限分量maxAbsErr=4.908620866217461e-06。空输出和特殊值比例标记不适用，
复数实虚部分列，反向包含梯度；全部误差、原始报告和五张真实终端截图见代码仓库
`task_submission/evidence/final-v57/`。全量张量不提交Git，另附明确标注的输出样本。

性能每项预热 10 次、采样 30 次；按实际 stream 的设备 Event 边界归属全部 Kernel，
每次先求 Kernel 时长总和再取中位数。nnz/compute/combined 独立采集，
Host 和 ACL Event 指标另列，不能替代 Kernel；不把双阶段中位数相加充作 combined。
两轮相同库 SHA256：`b0227c6fd4abbea8ad7767d4fe94e97166c0c8113705f4d514ebeb1cc967d9b4`。

附件 GPU 仅汇总表，缺少原始 GPU profiler/环境和输入绑定，因此正式状态保持
`formal_acceptance=false`。未测项不能由本表推断为通过。

## 内存预算与证据边界

查询实际 L2=134217728 bytes，来源 `aclrtGetDeviceInfo(..., ACL_DEV_ATTR_L2_CACHE_SIZE=302)`。
采样中最大 workspace+handle 原生设备申请=29634048 bytes，
最大实际 Device IO+workspace+handle=63386624 bytes，低于该设备 L2。
有效 IO 与实际预分配容量分开记录，框架 allocated/reserved、设备 free/total、Host 快照另列。
上述是适配器记账范围，不是含 Golden/profiler 全进程峰值证明；GPU/950DT 仍缺证据。

## 可复跑与版本

原始实现提交 `bdc9812`，源基线 `6ca310f56fe33e051038358302a13935057fd61a`；
当前静态检查修订测量源码 `b0228d0384c65a2c419caf31bfaa6224151fb4a3`，新旧库和环境分别记录。
CANN 9.2.2、驱动 25.7.rc1.10、torch 2.14.0+cpu、torch_npu 2.14.0、ATK 26.9.8。
ATK 固定官方提交 `2bac3a567c97c4665ed10ea7dbe2a80b5de71792`，
与参考 26.9.24 差异已披露，不能声称参考版本兼容性全部验收。
命令、官方输入/原始报告、两轮 trace/逐次采样、内存字段和 SHA256 位于代码个人仓
`task_submission/`；核心复现说明位于 `test/spgeam/README.md`。

## 兼容性分析

新增 opaque 类型、算法枚举与 C API，不改变既有 ABI 参数。
公共 OpBuilder 不再硬编码 C++17；按 torch 自身标准编译，新增 lifecycle 回归测试。
共享 ATen 注册预留外部 kernel 所有权，避免重复定义；完整已有算子回归仍待执行。
社区设计评审、CLA、CI 状态以真实平台记录为准，不以本地专项替代。

## 第二轮剩余三项整改（2026-12-04）

最新源码提交 `a3678f6623910c05d9843f7fe9b6794ab9a20220`。根据
`CANN_ops-sparse_全量导出（未解决）_20261204122406.xlsx` 的三项记录：

- G.FMT.03：嵌套训练函数前补空行。
- NBNC2140：Kernel分析/映射定义机械迁入私有头 `spgeam_analysis.h`；CPP及头文件各自非空行均少于2000。
- G.CLS.08：`Operation.__init__` 显式初始化 `self.nnz`，并断言构造完成后的实际值。

本次在已预检健康的Ascend950PR_9579上重新构建、安装，原生28/28、Python81项和24 subtests通过；
本地CPU预检42项通过。重编译及安装库SHA256均为
`768240ecffbd435cc5f04e946418f77cec2771be52c0c71f0ccf2004bf576901`，
与此前完整批量、性能测量库逐字节一致。3000例精度及两轮609项性能保留原测量时间和b0228d0源码绑定，
并未冒充本次重新运行完整批量。新增原始日志见个人报告仓 `task_submission/evidence/codecheck-remaining3/`。
官方CodeCheck需等待新流水线，不用本地通过替代官方结论；formal_acceptance=false及未测范围不变。
