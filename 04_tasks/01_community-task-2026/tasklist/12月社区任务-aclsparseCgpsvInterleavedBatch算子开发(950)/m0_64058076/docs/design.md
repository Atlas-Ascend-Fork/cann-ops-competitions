# aclsparseCgpsvInterleavedBatch 算子设计文档（昇腾 950）

## 1 需求背景

12 月 CANN 社区任务要求使用 Ascend C 实现交错存储的 complex64 五对角方程组批量求解。典型输入来自高阶差分离散，每组只有五条对角线。直接处理带状矩阵能把每组的存储量和计算量控制在 O(m)。目标平台是昇腾 950PR、950DT，功能、精度、性能和内存的正式验收设备为 950PR。

ops-sparse 的 `sparse/gpsv_interleaved_batch/arch35/` 已有 FP32 的 `aclsparseSgpsvInterleavedBatch`。可复用工程入口、handle/stream 获取及带状回代的组织方式。复数路径需要独立的酉旋转、共轭乘法和稳定除法。FP32 的旋转系数不能直接用于复数矩阵。[现有实现](https://gitcode.com/cann/ops-sparse/tree/master/sparse/gpsv_interleaved_batch)

## 2 需求分析

每个批次 b 求解 Aᵇxᵇ = rhsᵇ。输入的五条带 ds、dl、d、du、dw 分别表示第 −2、−1、0、+1、+2 条对角线。每个数组有 m × batchCount 个元素，行 i、批次 b 的下标为 `i * batchCount + b`。例如 m=3、batchCount=2 时，一条带的前四个元素为 (0,0)、(0,1)、(1,0)、(1,1)。对角分量指向矩阵外时由调用者填零，如前两行的 ds 和末两行的 dw。各组共用尺寸，每组一个 RHS。输入 x 在原地址接收解，五个系数数组逐位保持原值。

```c
aclsparseStatus_t aclsparseCgpsvInterleavedBatch_bufferSizeExt(
    aclsparseHandle_t handle, int algo, int m,
    const aclsparseComplex64* ds, const aclsparseComplex64* dl,
    const aclsparseComplex64* d, const aclsparseComplex64* du,
    const aclsparseComplex64* dw, const aclsparseComplex64* x,
    int batchCount, size_t* pBufferSizeInBytes);

aclsparseStatus_t aclsparseCgpsvInterleavedBatch(
    aclsparseHandle_t handle, int algo, int m,
    aclsparseComplex64* ds, aclsparseComplex64* dl,
    aclsparseComplex64* d, aclsparseComplex64* du,
    aclsparseComplex64* dw, aclsparseComplex64* x,
    int batchCount, void* pBuffer);
```

| 参数 | 位置与约束 |
|---|---|
| handle、algo、m、batchCount | Host 句柄和标量。algo=0 表示 QR。m、batchCount 均在 [1, INT_MAX]，且实际字节数、索引和地址范围可表示。 |
| ds、dl、d、du、dw、x | Device 上连续、同设备的 complex64 数组。求解接口保留对标 API 的可写系数指针声明，设备侧通过只读视图访问系数。 |
| pBufferSizeInBytes | Host 可写输出，单位为字节。查询阶段仅处理元数据。 |
| pBuffer | Device 临时区，起点对齐 128 字节，容量达到同参数查询值，并与六个数据区分离。 |

公共头目前有 `aclsparseComplex`，两个 FP32 成员名为 x/y。本接口按任务书公开 `aclsparseComplex64` 的 real/imag，在公共头统一定义并检查 size=8、成员偏移 0/4。两个公共类型分别保持自己的成员名，现有函数签名和调用者继续使用原类型；设备侧按各自声明读取。用 C 和 C++ 调用方分别编译、链接、读写同一对已知分量，验证公共 ABI。

## 3 详细设计

### 3.1 Host 校验与 stream

工作区查询和执行共用形状及大小计算。先检查 handle、algo、正尺寸和必需指针，再以宽整数检查元素数、乘 8、对齐、段长度求和以及指针区间终点。非法规模或地址区间交叠返回参数错误，未支持的算法返回不支持。根据设备指针属性和 handle 核对设备，调用前可定位的错误直接返回库状态。Torch 封装另检查 dtype、连续性、二维 shape、容量、设备及重叠视图，并显式拒绝转置、广播、分组独立尺寸和多 RHS。裸指针 ABI 不携带 shape、stride 或容量，这些是 C 调用方的前置条件。边界零值由输入构造和专项验证核对。

求解取 handle 已绑定的 stream 下发 kernel，在 Host 返回时检查下发状态。执行期错误由调用者在该 stream 的同步点观察。数据和工作区的生命周期覆盖执行完成；同 stream 可顺序复用，同步关系独立的 stream 分别持有 x 和工作区，可共享只读系数。实现无全局可写临时区，求解入口不做设备全局同步。

### 3.2 五对角复数 QR

沿列从左向右消元。第 k 列仅需消去有效的 k+1、k+2 行元素。每次把主行与待消行组成一对，对列 k 至 min(k+4,m−1) 以及这两行的 RHS 应用同一复 Givens 旋转。完成后，第 k 行只留下 R 的主对角线和最多四条上对角线。以滚动行窗口保存仍会被下一列使用的系数和 RHS，原始系数始终从只读 GM 地址载入。每完成一行，即存其 R 带并将变换后的 RHS 写回 x。无需显式生成 Q。

对当前主元 f 与消去项 g，采用矩阵 `[[c,s],[-conj(s),c]]`。当 g=0 时取 c=1、s=0；当 f=0 且 g≠0 时取 c=0、s=conj(g)/|g|。其余情形用缩放后的 hypot 求模长 ρ=hypot(|f|,|g|)，取 c=|f|/ρ、s=(f/|f|)·conj(g)/ρ。先将分量按最大幅值归一化，再计算比值，避免直接对大数平方。每个二行更新都从更新前的两个值计算。实部、虚部分开运算，第二行保留负号和共轭。

从行 m−1 逆序回代，只读取接下来最多四个已求解的复数，结果写回 x 原地址。复数除法按分母两分量绝对值大小选择 Smith 分支，对极端指数先做等比缩放。m=1 直接做复数除法；m=2、3 仅加载实际存在的带。零主元、NaN 或 Inf 的传播局限于对应系统，专项测试分别记录其状态和输出分类，并对同批正常系统继续作数值比较。

### 3.3 分核与工作区

以独立系统作为并行单位。核按连续 batch 段分工，同一行相邻批次连续访问 GM；每个 lane 顺序完成本系统的消元与回代。保留尾批有效 lane 掩码。长系统、小批量时优先保持活动行、旋转系数和四个回代值在片上，通过 profiler 区分串行依赖开销与搬运开销。该路径保持原始交错布局。

同时处理的系统数取 B=min(batchCount,1024,max(64,floor(262144/m)))。短系统可让更多批次并行，用于缓解高批量时重复执行消元波次的开销；长系统按行数限制并行槽，控制工作区。工作区分为五段，每段长度 S=align_up(8 × m × B, 128) 字节。m>1 时 W=5S。每个活动批次占用自己的列槽，从消元到回代独占该槽，之后处理间隔 B 的下一个系统，并复用该槽。m=1 定义查询值为 128 字节，沿用统一的工作区对齐和容量契约。实际可处理的最大尺寸还受设备可分配空间限制。查询不分配 HBM；执行直接使用调用者的 pBuffer。检测调用者分配失败、封装中可见的容量不足、下发失败时分别报告对应错误。

以任务附件的冻结性能清单计算，203 例的设计工作区上界为 10 MiB。内存专项 m=4096、batchCount=4096，五带和原地 RHS 共 768 MiB，W 也是 10 MiB。该数值是设计预算。大规模专项采用总峰值对标路线，记录实际 HBM 峰值和额外峰值；工作区上界不能代替实测。

## 4 可维可测分析

| 项目 | 实施方案与验收规则 |
|---|---|
| 设备与可复现性 | 在 950PR 验证 complex64 双 FP32 读写、Smith 除法及 hypot/开方，保留最小 kernel、独立参考和日志。950DT 做兼容性运行。记录设备、驱动、固件、OS、CANN、编译器、Python、PyTorch、torch_npu、ATK wheel/发布版本、代码 commit 及 ACL_DEV_ATTR_L2_CACHE_SIZE 原始字节数。 |
| 功能与边界 | 核对 x 的输入输出地址、六个数组保护区和五带逐位快照。覆盖 m=1/2/3、batchCount=1、奇数尾批、交错组间隔离、错误 algo、空指针、尺寸乘积溢出、错误设备、工作区偏移/容量不足，以及并发和异步错误。重复调用前恢复原始 RHS。 |
| ATK 精度 | 使用同一版官方 ATK 执行固定 200 例和独立种子随机 800 例，经 atk case、atk task 运行 CPU/NPU 配对。普通采样按任务书均匀与正态各半，保存 seed、采样参数、结构映射及输入摘要。重点覆盖 ACC-001（7×3）、ACC-002（1023×16）、ACC-003（257×64）。CPU 从实际 complex64 输入升为 complex128 独立构造并 QR 求解。 |
| 数值判定 | 实、虚分别满足混合容差 atol=rtol=2⁻¹³，匹配率各 ≥0.99，分量最大有限绝对误差各 ≤max(0.01,32×ULP(g_low))。g_low 取该分量最大有限误差位置的 Golden 按 RNE 舍入到 FP32 的值，端点按任务书取有限邻距。记录每个 RHS 的无穷范数残差及归一化后向误差。非有限/奇异用例单列，有定义的位置核对 NaN/Inf 分类、符号和有限值，同时复核未受影响系统。 |
| 性能 | 使用同一冻结清单 203 例，同一布局、输入和 algo=0，GPU 对标 CUDA Toolkit 12.6.3 对应的 cuSPARSE typed QR。两端各预热至少 10 次并采样至少 30 次，对每次 solve 内全部计算 kernel 耗时求和，再取中位数。每例 GPU/NPU ≥0.3；同流 Event 单列。输入生成/传输、RHS 恢复、查询和分配均在计时区外。保存每次调用与 kernel 的关联、原始 trace、时长、版本、输入摘要及清单 SHA256。 |
| 内存 | 所有规模分别采集输入就绪基线、运行总峰值和峰值减基线；NPU 额外峰值须 ≤max(16 MiB,1.5×GPU 额外峰值)。大于 500 MiB 的专项另要求 NPU 总峰值 ≤1.5×GPU 总峰值。用独立进程结合设备/原生分配记录覆盖框架外分配、workspace 和 RHS 备份，共享存储计一次，辅以保护区和设备内存检查。 |

性能剖析重点选取 P-001（4096×32）、P-002（16384×8）和 P-003（1024×256），分别覆盖中长系统适中批量、长系统小批量和高批量。三者均纳入 203 例逐项判断。正式交付自验证步骤、精度/性能/内存三套报告和对应日志，各项结论关联实际运行版本及原始样本。[ATK 发布仓](https://gitcode.com/AscendTest/ATK) · [混合容差标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)

## 5 兼容性分析与参考资料

新增两个 C 符号，复用公共 handle、状态码和 stream 机制。算子代码并入 ops-sparse 的五对角模块中，按架构注册构建，随库导出查询与求解入口。在同一构建内覆盖原 FP32 接口和新 complex64 接口，分别用旧调用方、新 C/C++ 调用方以及 Torch 适配器检验链接与行为。算子 README 补齐参数位置、工作区、并发约束以及查询、分配、求解、回读示例。[ops-sparse 贡献指南](https://gitcode.com/cann/ops-sparse/blob/master/CONTRIBUTING.md) · [cuSPARSE 12.6.3 接口文档](https://docs.nvidia.com/cuda/archive/12.6.3/cusparse/index.html)
