# 【社区任务】aclsparseCgtsv2 算子设计文档

任务：10月社区任务-aclsparseCgtsv2算子开发（950）
开发者：gcw_DvUFRDYr（childishfoam）
目标仓库：[cann/ops-sparse](https://gitcode.com/cann/ops-sparse)，目标分支 master
个人代码：[gcw_DvUFRDYr/ops-sparse](https://gitcode.com/gcw_DvUFRDYr/ops-sparse)，分支 `feat/cgtsv2-a5`

# 需求背景（required）

## 需求来源

用户提供的《aclsparseCgtsv2算子开发 任务书》，适用 Ascend 950（DAV-3510、arch35）。
遵循[社区任务流程](https://gitcode.com/org/cann/discussions/39)及本仓设计模板。
任务包给出 complex64 C++ 接口、200 条精度配置、203 条冻结性能配置及 cuSPARSE 基线，
要求补齐带部分主元选取的复数三对角求解、官方 ATK 和设备实测交付。

## 背景介绍

现有 Sgtsv2 为实数接口，不能表示复数系统。本任务新增独立 Legacy C++ API，使用 Ascend C
NPU 计算；不改变 Sgtsv2(float*) 或既有复数类型。ABI 语义对齐任务书指定的
cuSPARSE 13.3 Update 1 `cusparseCgtsv2`。

# 需求分析（required）

## 需求描述

求解 `A*X=B`，A 由 dl/d/du 三条复数对角线表示，B 原地覆盖为 X。

| 参数 | 类型/形状 | 约束与行为 |
| --- | --- | --- |
| handle | aclsparseHandle_t | 已创建，使用其当前 stream |
| m/n/ldb | int32 | m>=3，n>=0，ldb>=m；动态输入 |
| dl/d/du | const aclsparseComplex_t*，[m] | complex64，连续，只读；dl[0]=du[m-1]=0 |
| B | aclsparseComplex_t*，[ldb,n] | 列主序 B[i+j*ldb]；前 m 行原地更新，padding 不变 |
| pBufferSizeInBytes | size_t* | 非空，返回查询字节数 |
| pBuffer | void* | 调用者分配足量设备存储，地址按 128 字节对齐 |

`aclsparseComplex_t={float real; float imag;}`，编译期断言 sizeof=8、alignof=alignof(float)。
公开 `aclsparseCgtsv2_bufferSizeExt` 和 `aclsparseCgtsv2`，完整签名按任务书写入
`include/cann_ops_sparse.h`。n=0 查询返回0、执行不启动 kernel，允许数据/workspace 空指针，
但仍验证 handle 和尺寸。执行异步返回，输入和 workspace 保持到 stream 完成。
不广播、不支持任意 stride 或单独输出 X。raw C ABI 无 dtype/分配长度信息，由调用者保证。

## 需求拆解

1. 公开类型/接口、Host 校验、溢出安全 workspace 查询和 stream 调度。
2. 复数模长相邻主元消去、第二上对角填充与回代，正确处理零主对角但非奇异系统。
3. 大尺寸并行优化，保留带主元能力；计算、条件判定均在 NPU 上进行。
4. C++ UT/ST、官方 ATK 200+800、完整覆盖/特殊/合同配置、确定性和内存安全检查。
5. 全部203条 Kernel/Event/内存采集、私仓原文件名报告及原始证据、架构回归。

# 详细设计（required）

## 算子分析

### 数学公式

`dl[i]*X[i-1,j]+d[i]*X[i,j]+du[i]*X[i+1,j]=B[i,j]`，越过边界的项省略。
各 RHS 具有相同 A，可以独立求解；相邻行交换须同时作用于该列 RHS。

### 支持数据类型和形状

仅 complex64；系数一维 `[m]`，B 二维列主序 `[ldb,n]`。工作区按 uint8 字节管理。
非奇异输入按确定性语义复跑。奇异系统保证不越界、不崩溃，实际状态及 NaN/Inf 输出单独记录，
不以非有限输出代替常规精度通过。非有限输入按任务包特殊值套件独立检查。

## 算子实现

### Host 侧设计

共用 `sparse/cgtsv2/cgtsv2_common.h` 实现无架构依赖的尺寸和 workspace 计算。
`arch35/cgtsv2_host.cpp` 通过 aclsparseGetStream 校验 handle 并取得 stream；
验证 m/n/ldb、非空数据指针、B 地址跨度和 workspace 计算溢出，执行另检查对齐。
查询不读取 NPU 数据；执行不做 CPU fallback，不分配内部 workspace，不同步 stream。

令每个处理槽的字节数 q 为 m<=128 时 `80*m`，否则为 `80*m+1024`。
`slots=min(n,max(1,floor(64MiB/q)))`，n>0 时返回 `align_up(q*slots,128)`。
每槽四组复数因子，各含16字节高低 float 尾数和4字节二进制指数；大系统另含1024字节线程标记。
单列需求超过64MiB时仍分配足够一列；任务 m<=2^20 时最大83,887,104字节，
低于目标设备通过 PlatformAscendC 查询的128MiB L2。
各槽循环处理 RHS，限制多 RHS 的固有 workspace。所有地址索引使用 int64_t。
核数取实际 AIV 核数；小系统每线程一槽，大系统每 block 一槽，按可用核数分派。

### Kernel 侧设计

SIMD 入口调用 SIMT VF，采用 AIV 计算。

一般路径对当前主元 p 和相邻候选 dl[i] 比较欧氏模长，使用共同缩放避免平方溢出。
若保留当前行，以 `f=dl[i]/p` 更新下一对角和 RHS；若交换相邻行，以 `f=p/dl[i]`
更新当前上对角、下一对角和 RHS，并保存原 du[i] 形成的第二上对角。
最后逐行回代，包含第二上对角项。复数除法采用 Smith 形式，避免直接计算分母模长平方。
一般路径采用 float 高低部分保留乘加和除法余项，以减少病态系统误差；复数另带独立二进制
指数，在消去和回代期间保持缩放形式，避免中间值超出 float32 后污染后续结果。
最终输出进行 float32 舍入，溢出保留对应符号 Inf。二进制缩放用 IEEE 位构造，
处理正常数、次正规数、舍入和溢出，避免设备 scalbnf 在大指数转换时引入附加误差。
每个 RHS 的操作次序固定，没有原子累加或跨 RHS 数据竞争。

m<=128 时32线程 block 并行处理 RHS。m>128 时256线程协作处理一列，先在设备逐行验证
严格行对角占优 `abs(d)>abs(dl)+abs(du)`。满足者采用 PCR，双缓冲保存 a/d/c/rhs，
依次使用距离1、2、4……消除相邻项，线程间每轮同步；最后逐行除以剩余对角。
不满足者使用同一带主元消去路径，包括零主对角、一般随机及非有限系统。
算法选择依赖当前系数，不依赖 case_index、输入种子或性能元数据。
尾行边界显式控制，B 只访问前m行，所有工作区都在对应槽内部。

### 工程组织

| 位置 | 内容 |
| --- | --- |
| include/cann_ops_sparse.h | 新复数类型和两个独立公开 ABI |
| sparse/cgtsv2/ | 公共尺寸工具和 README |
| sparse/cgtsv2/arch35/ | Host、kernel、launch 声明 |
| test/cgtsv2/ | 独立 C++ Golden、README、ATK 原包、Python 真实 NPU 适配 |
| test/cgtsv2/arch35/ | C++ 接口与端到端 UT/ST |

利用根构建的 OP_LIST 与 arch 过滤接入，测试使用 ops_sparse_add_test。
SIMT 代码不进入公共头，不增加 arch22 的 Cgtsv2 实现，不改既有 Sgtsv2 ABI。
报告和设备日志放个人私仓，不混入上游代码。

## 支持硬件

| 芯片 | 本任务实现 |
| --- | --- |
| Ascend 950，DAV-3510，arch35 | 支持 |

## 算子约束限制

调用者须保证设备指针、实际长度、类型、布局、输入边界系数及异步生命周期正确。
共享同一 B/workspace 的并行调用由调用者串行化；不同 stream 的独立存储可以并行。
不提供同步数值奇异状态；执行成功仅表示提交成功，后续运行时错误在 stream 同步时检查。

# 可维可测分析

## 精度标准/性能标准

| 验收项 | 标准与验证方式 | 来源 |
| --- | --- | --- |
| 精度 | 相同 complex64 输入升 complex128，SciPy/LAPACK 带主元带状 Golden；实虚部各自 atol=rtol=2^-13，匹配率>=.99；最大误差<=max(.01,32*ULP(float32 Golden误差锚点)) | 任务书3.2及 opbase a5e8e716 |
| 用例 | 官方ATK26.9.8固定9504bee6；发布200与额外800独立运行；66,432因子域审计及明确未执行项；8特殊、12合同另报 | 任务书3.5及原包YAML |
| 性能 | 固定203条，10次预热、30次采样；单次求解全部计算kernel求和后取中位数；每条GPU/NPU倍率>=.3 | 任务书3.3及冻结GPU CSV |
| Event | 无profiler独立进程、同stream Event，恢复B不计时；独立列示 | 任务书3.3 |
| 内存 | IO/查询workspace/实际对齐/恢复副本分别披露；allocator基线峰值增量、device free/total、原生handle分配；workspace<=实测L2或>500MB IO时满足GPU额外内存门槛 | 任务书3.4 |

官方 ATK Tensor 分布保持均匀[-5,5]/正态各50%，正态 mu∈[-5,5]、sigma∈[.1,2]，
四输入组合正交；仅结构端点置零，不把常规精度改成对角占优输入。
冻结性能数据保持原构造，不能与新版输入混配。GPU原包仅提供汇总CSV，其原始NCU/版本
缺失应在报告中注明，不推定已补齐。

C++ 检查真实返回码、类型布局、空RHS、非法参数/空指针/溢出、workspace边界与对齐、
系数只读、padding、原地输出、跨stream独立调用及逐字节复跑。小规模独立 dense complex128
全行主元 Golden，与设备三对角递推独立。
Profiler 保留真实 NPU Dispatch 和全部计算kernel trace。
当前非空调用恰有一个 cgtsv2_kernel。30次调用合并导出 trace 后必须检查恰有30个唯一任务号、
全部为该求解 kernel；恢复 B 用同 stream ACL D2D copy engine，恢复并同步后再提交求解。
出现其他计算任务、缺失或重复任务则采集失败，不报告部分求解耗时。
ATK命令退出0不等于报告通过；失败项和未执行项均随私仓报告交付。

## 兼容性分析

新增类型有独立名字，不替换既有 `aclsparseComplex`；Sgtsv2 的 float* 签名保持不变。
公共工具不含 SIMT/架构头，arch35 由现有构建规则选择。
兼容性记录包含 A2/A3 交叉构建的源文件过滤和 A5 上既有 Sgtsv2 算子的回归。
其他平台 Cgtsv2 合入后，以最新 master 处理公共声明/Host冲突。

## 交付与评审

设计按社区流程先提交评审；个人私仓根目录 `task_submission` 保留模板要求的7个原文件名，
包含三份XLSX、三份日志和自验证步骤，并附原始ATK、Profiler、内存、失败/未执行记录及截图。
代码在个人 ops-sparse 分支供验收；按社区流程收到验收通过通知后提交代码合入PR。
维护者的设计审核和验收结论以实际评审记录为准。
