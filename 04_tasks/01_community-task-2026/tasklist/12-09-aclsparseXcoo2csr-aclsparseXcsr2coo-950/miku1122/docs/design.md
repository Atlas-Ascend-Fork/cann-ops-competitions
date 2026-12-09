# 需求背景（required）

## 需求来源

正式任务：aclsparseXcoo2csr / aclsparseXcsr2coo Torch 适配（950）。原附件 SHA256 为 `2c672b1c697e4d89cc3bd9fefc22428e1d32c845bf2174ae315b26ef5e41a073`。使用原始任务书与 ATK 用例，全部文件哈希见 `evidence/official-manifest.json`。设计章节遵循社区 `design_template.md`，模板已从最新社区仓 master e044b1bce790e4cf7b3037f82a487058fe732a71 重新读取，SHA256 a6ed8b29fbe1850499e1f5bb08db951cd6d75cac00dddda692c86b54b97114d5，证据在 evidence/official-process。

## 背景介绍

当前最新 ops-sparse master `cf568b67061cc9d323d3438be697500448d76159` 已包含 950 int32 原生转换与 SpMM，尚无两项 ATen 转换的 NPU 注册。图邻接索引默认为 int64，必须在设备上完成校验、窄化、转换和结果扩宽。

# 需求分析（required）

## 需求描述

保持原生 base0/base1 公共 ABI；Torch 固定零基，两个方向 default/out，int32/int64 输入与输出，非连续输入输出、完整双轴与 transpose。固定拓扑训练复用转置结构，values 更新不复用旧值。

## 需求拆解

1. 原生 int32 C 接口经框架当前流接入，作为分步设备对照。
2. 融合校验和索引写回，保留范围错误、stride 和容量拒绝。
3. 复用统一 Torch Extension 构建与 ATen 分发；队列闭包持有所有 Tensor，recordStream 保证跨流释放安全。
4. 固定拓扑转置结构按结构身份与版本失效，缓存字节、首次与稳态成本分别记录。
5. 原始 ATK 四套 200+800、406 条性能、完整内存追踪、100 轮回收及 80 步训练。

# 详细设计（required）

## 算子分析

### 数学公式

COO→CSR：`crow[r]=count(row<r)`；CSR→COO：`crow[r]<=p<crow[r+1]` 时输出行号 r 与原 col[p]，transpose 交换稀疏坐标轴。保持存储顺序和重数，不修改 values。

### 支持数据类型

索引 int32/int64，输出由 out_int32 决定。窄化前在设备检查范围，溢出禁止截断。SpMM 浮点验收 FP32/BF16，独立量化输入升 float64 Golden。

### 支持形状

COO 标量或一维；CSR 主路径两个一维输入，批路径按 PyTorch 2.10 元数据输出 batch_rank+2 个坐标轴。空输入仍验证完整元数据。

## 算子实现

### 实现方案

#### 3.2.1 host侧设计：

先校验 dtype/device、尺寸字节溢出、out resize/stride/别名，再提交当前流队列。原生基线调用 aclsparseXcoo2csr / aclsparseXcsr2coo，必要 cast 与 copy 都使用设备 Tensor。当前候选2d81749在设备校验结构后，由第二个AIV DMA Kernel将有界flags写入VA_FLAG=1注册映射内存。提交线程等待当前stream，读flags后显式注销、释放，再抛可恢复范围异常；不把原始结构数组复制到CPU。该状态边界同步，不能称为主机无等待接口。回调持有Tensor并recordStream，原始stream在提交线程捕获，不能在队列worker中等待自身。

##### 1. 分核策略：

原生基线保留已有动态 AIV 查询和分核。融合路径按输出与校验工作量选择实际核心数，不能硬编码设备核心数量。

##### 2. 数据分块和内存优化策略：

对照完整统计临时窄化、扩宽、双轴搬运与校验。融合路径直接按stride写输出。主转换按warp覆写校验flags；工作量低于65536使用128线程，否则1024线程，block数取实际AIV核数与工作量上界的较小值。flags为4*statusCount字节；映射host区按4096字节对齐，不能与HBM混记。原生handle每stream保留4MiB默认workspace，完整原生与框架分配仍须追踪，不能仅凭flags公式宣称实际峰值。

##### 3. tilingkey规划策略：

按方向、输入输出位宽和 transpose 分发；合法 int64 列坐标超 int32 且输出 int64 时保持其值，不无条件截断。

#### 3.2.2 kernel侧设计：

保留原生base0/base1；Torch零基融合双轴写回。COO在已排序输入上按相邻边界填充行指针，极稀疏区间使用二分，按shape/stride/位宽分发，不读取case编号。CSR小规模二分定位，低行并行度长行用warp分段遍历；行数充分多时按行并行展开并同时写列轴。所有范围、单调性、首尾和窄化检查在设备执行。状态flags同步回读不承担结构计算。

对m或nnz超INT32_MAX且请求int64输出的合法调用，单独使用64位SIMT兼容VF，保持普通32位优化VF不变；检查实际stride/width/span溢出。三大形状（COO宽nnz、CSR宽m、CSR宽nnz）六个default/out路径及out32拒绝已在真机全量通过，最大去重I/O为51,539,607,592字节。

SpMM反向为conj(alpha)*Aᴴ@G。固定结构缓存按稀疏owner弱引用、设备、流、布局、storage和version匹配；结构变化重建，values变化只刷新当前values。共享版本变化时用设备精确比较结构快照判定失效；稳态不重复扫描结构。缓存最多32项、64MiB，按consumer stream记录事件和存储生命周期。SpMM空结构、int64窄化及结构快照比较均由设备归约为flags，再复用映射状态检查，不读取CPU索引数组。先完成设备准备再取得native handle锁，任何需要等待queue的fallback先临时解锁；三个SpMM及四个转换binding释放GIL，受控同stream双host会合回归已通过。

### SpMM设备预处理

旧native DEFAULT会为贪心调度和部分数值打包同步读取CPU结构/values。正式Torch路径改用固定行序ALG3，取消这些预处理和cube预留。240字节POD metadata按值提交到调用者stream，由设备初始化kernel写调度表，再调用现有950数值kernel。非空CSR也在取得handle锁前完成设备范围、端点、单调性和列边界校验。Torch要求私有ABI能力版本1；状态辅助符号通过dlsym检查，缺能力时明确报错。任务wheel明确用于950/CANN9.2系列，不能据此宣称旧平台22兼容。

## 支持硬件

目标 950PR / 950DT。当前已连设备为 950PR，驱动 25.7.rc1.10，容器 32 GiB 内存、32 CPU、XFS 数据盘（构建前按资源脚本检查可用容量）。CANN 9.2.0-beta.2 Toolkit 与 950 ops 已完整私有安装。PyTorch 2.10.0+cpu / torch_npu 2.10.0.post6 的 int64 设备加法真机预检通过，实际加载的全部 CANN/HCCL/profiler 库均来自指定私有 SDK。L2 查询 `aclrtGetDeviceInfo(0, ACL_DEV_ATTR_L2_CACHE_SIZE=302)` 返回码0，原始字节为134217728（128MiB）；工作区门槛仍取 min(117440512,134217728)=117440512。早期9.2.1结果仅作独立诊断。

## 算子约束限制

当前生产候选 `2d81749e0ec3b9444ae20776f70ee784cbf64f6e`，完整原生库 SHA256 `c349971bbde6bffe3303a5bc61867b888ce8a2916c68468bc5dd96a6407fbcaf`；wheel SHA256 `25f70215be2b2bd4e034b00be5311439e79abb7bf0f1ff45c1e6714cd8cd4a0a`。使用私有完整 beta2 SDK 与独立 JIT 目录。生产源码保持冻结，报告和测试工具的后续提交不更换该二进制身份。

已完成本版21项设备路径与13项缓存/反向专项，共34项通过且进程正常退出。原始ACC001异步COO producer→SpMM 在int32/int64、baseline/fused四组均通过原Golden。公开ACL memcpy五类API作用域审计在SpMM区间记录的D2H/H2D请求均为0；相同interposer在旧DEFAULT正对照记录到24,552字节D2H，正对照和原失败日志保留。该审计是公开API请求证据，不据此声称总线物理传输测量为0。

本版7项ATen接口契约已通过，10项严格性能代表及全部4000精度、406性能、完整HAL/allocator内存和100轮回收正在重新资格。旧版本完成的2000 native精度、200 Torch固定精度、320步补充模型训练和稳态计时均作为历史证据，不能计入本版通过数。原profiler计算类型分类失败与透明类别/事件关联兼容结果分列，保留所有compute并逐调用求和，兼容执行的官方接受仍待评审。

三种超过INT32_MAX的宽维路径六个default/out和窄化拒绝已在独立真机证据中全量通过；本版普通路径变更仍须以对应新库测试记录为准。范围校验使用有界映射状态，接口具有当前stream同步边界。支持可证明分离的共享存储out；与输入重叠、共享存储resize及内部重叠明确拒绝，不能声称完全复制CPU所有别名行为。

目前仅有950PR真实环境，950DT兼容尚未验证。附件未包含任务书提到的原模型脚本，补充重建图模型与原模型验收分开标注；原模型入口待官方确认。报名页仍审核中，源码私有，尚未发布设计PR、源码PR或提交正式验收。

# 可维可测分析

## 精度标准/性能标准

严格沿用任务书和原始 ATK Golden/阈值。整数逐项精确；FP32/BF16 混合容差及特殊值按原附件。正式逐例 GPU Kernel/NPU Kernel>=0.3，预热>=10、采样>=30；完整调用 kernel 先相加再求中位数。default/out 分别采集。

## 兼容性分析

不改变原生接口。Torch 2.10.0 / torch_npu 2.10.0.post6 使用独立 venv；不覆盖 SpMVOp 2.7.1 环境。批语义、输出身份、非连续 out、非法参数和超范围请求单列回归。缺少任何平台/版本结果明确未执行。
