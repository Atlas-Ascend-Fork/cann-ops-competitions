# 需求背景

## 需求来源

`aclsparseCgtsv2StridedBatch` 求解固定跨度的 complex64 批量三对角方程组。系统内的行连续存放，系统间由调用者给定元素跨度。算子在原 RHS 缓冲中写回解，同时保留系数和填充。GPU 对标为 CUDA Toolkit 12.6.3 对应的 cuSPARSE 同名固定跨度接口。 [任务页](https://www.hiascend.com/activities/task-center/details/14040d489b0648cf80cf68f31e156a87) [cuSPARSE](https://docs.nvidia.com/cuda/archive/12.6.3/cusparse/index.html#cusparse-t-gtsv2stridedbatch)

## 背景介绍

ops-sparse 的 `arch35` 已有 FP32 固定跨度接口和紧凑循环消元实现。complex64 版本新增复数符号与数值路径，沿用公共 handle、绑定流、编译集成及仓内测试机制。CPU Golden 独立计算复数解及残差。 [现有算子目录](https://gitcode.com/cann/ops-sparse/tree/864ab4d80b32cdcc406fa464d5b3f43f1e4f7697/sparse/gtsv2_strided_batch)

# 需求分析

| 要求 | 设计和验收依据 |
| --- | --- |
| 固定跨度 | `m>=3`、`batchCount>0`、`batchStride>=m`，跨度单位为 complex64 元素。 |
| 数值接口 | 三带系数通过 const 指针传入。RHS 地址不变，有效区更新，填充和保护区保持原值。 |
| 无主元策略 | 复数 CR 用独立 CPU complex128 Golden 比较。非有限、奇异和不稳定输入单独诊断。 |
| 工作区及绑定流 | 同一布局函数计算查询和执行所需空间，128 字节对齐。只在绑定流下发。 |
| 真机验收 | 用同一物理输入及 CUDA 库完成 ATK 精度、203 例配对性能与内存峰值。 |

# 详细设计

## 公共 ABI

```c
aclsparseStatus_t aclsparseCgtsv2StridedBatch_bufferSizeExt(
    aclsparseHandle_t handle, int m,
    const aclsparseComplex64* dl, const aclsparseComplex64* d,
    const aclsparseComplex64* du, const aclsparseComplex64* x,
    int batchCount, int batchStride, size_t* bufferSizeInBytes);

aclsparseStatus_t aclsparseCgtsv2StridedBatch(
    aclsparseHandle_t handle, int m,
    const aclsparseComplex64* dl, const aclsparseComplex64* d,
    const aclsparseComplex64* du, aclsparseComplex64* x,
    int batchCount, int batchStride, void* workspace);
```

在公共头中使用唯一的 `aclsparseComplex64` 定义，由 `float real` 和 `float imag` 组成，大小 8 字节，成员偏移分别为 0、4。复数两入口通过 C/C++ 头文件编译、动态导出符号及仓内 FP32 兼容测试核对。验收清单中的 algo 字段用于统一的测试架构，接口本身没有 algo 参数。

## 固定跨度及参数校验

对批次 `b` 的第 `i` 行，索引为 `b*batchStride+i`。每份缓冲最小物理长度为 `(batchCount-1)*batchStride+m`。每系统的 `dl[b*batchStride]` 和 `du[b*batchStride+m-1]` 是结构零。求解只读取各系统有效系数，写回 `x[b*batchStride+i]` 的范围为 `0<=i<m`。内部按二次幂扩充的逻辑行用单位方程填充，扩充与调用方填充地址无关。

查询与执行均先验证句柄、尺寸和跨度，再以 64 位检查乘加与字节数。执行检查非空设备指针的自然对齐、输出和工作区地址区间及不允许的别名。工作区容量由查询值约定。Torch 适配层掌握 shape、dtype、device 及分配容量，负责对应验证并区分非法参数、工作区不足与分配失败。端点零通过适配层或用例构造校验，设备 kernel 仅读取存在的有效边界。调用方保持输入、输出及 workspace 到对应流结束，可在同一流顺序复用工作区。

## 循环消元和数值路径

用固定主元顺序做紧凑 CR。当前活动行 `i` 的三个系数和 RHS 记作 `a_i,b_i,c_i,r_i`，为去掉相邻奇数行，取 `u=a_i/b_L` 和 `v=c_i/b_R`。更新为 `a'_i=-u*a_L`、`b'_i=b_i-u*c_L-v*a_R`、`c'_i=-v*c_R`、`r'_i=r_i-u*r_L-v*r_R`。缺失邻行的贡献为零。逐层保留偶数位置并保存被消去行的原系数及 RHS，直至活动规模为 1。对保存的行按层倒序，以 `(r_i-a_i*x_L-c_i*x_R)/b_i` 恢复。两种设备路径使用相同的无主元递推。

复数状态采用两个 FP32 槽位。常规除法用共轭乘积及分母平方和。较大的分母分量幅值在 `[2^-30,2^30]` 内，且分子分量幅值不超过 `2^30` 时，平方和介于 `2^-60` 和 `2^61`，其平方和与倒数均在 FP32 正规范围内。其余量级按分母实、虚分量模大小选择 Smith 分支，并对输入用二进制尺度调整。设备最小核直接调用求解器使用的复除原语，以 complex128 验证常规、最小次正规和极大有限输入。输入含非有限值或消元遇到零主元时，把该系统的有效 RHS 置为 quiet NaN，其他系统独立求解。数值困难输入记录输出分类和残差，稳定有限输入按正式容差裁决。

## 分核、存储及资源上界

令 `P=next_pow2(m)`。当 `P=128` 且批量足以为每个 AIV 分配 16 个 warp 时，每个 warp 求解一个系统。每条 lane 持有相邻四行，先在寄存器中执行两层消元，随后在 warp 的 32 条 lane 间交换邻行，继续归约到根并逐层回代。无效行以单位方程补齐，回写以 `i<m` 为界。各 warp 独立轮转，失败标志在 warp 内汇总，布局无需设备工作区。

暂存路径在 `P<64` 时存有效输入行，取 `N=P`。`P>=64` 时直接从只读系数和原 RHS 邻行计算首层的偶数行，取 `N=P/2`。求得偶数行的解后，用原奇数行的系数和原 RHS 恢复奇数行。每对行独立写回，奇数 RHS 在该对写回前读完。令 `A(n)=align_up(n,128)`，单系统暂存量为

```text
Q = A(32*N) + A(8*N) + A(4*N) + (P >= 64 ? A(4*N) : 0)
```

各段依次存放行数据、交错复数解、消元主元倒数以及首层原奇数行的主元倒数。行数据用八个长度为 `N` 的 FP32 分量平面存储，顺序为下对角、主对角、上对角、RHS，各字段实部在前。首先反转行号的低 `log2(N)` 位，使同层活动偶数行落入连续前缀。若 `log2(N)>5`，行数据在各平面按 `slot=index ^ (index >> (log2(N)-5))` 存放，把反转行号的高位折入低位以分散片上访问。此变换可逆，倒数段沿用未折叠的反转行号。每层原位更新偶数行，保留奇数行至回代使用。解区从根开始写入已知行，再按相反层序写入求解的奇数倍位置。块内屏障保证层间可见性，GM 路径同时使用块内存栅栏。

向量核使用可用 UB 扣除 40 KiB 的 SIMT 动态内存预算。小批次优先分布到不同向量核，让单个系统使用更多行线程。每块组数受 UB 预算、单系统暂存量及线程配置共同限制。若每块有 `G` 组且每组 `L` 个线程，则组号为 `threadIdx.x/L`，批号为 `blockIdx*G+group+j*blockCount*G`。尾部无效组使用单位行参与同步，跳过用户缓冲读写。片上路径查询返回 0，允许 `workspace=nullptr`。

单系统暂存量无法放入 UB 时使用 GM 工作列，按 `C=min(batchCount,AIV,max(1,floor(8 MiB/Q)))` 选择并发，查询和执行共用 `C*Q` 字节。8 MiB 是调度预算，单列超出预算时仍返回单列所需字节数。工作列 `w` 依次处理 `w+j*C` 个系统，前一系统完成回代后复用。`65536/1024/65552` 形状的暂存预算为 5 列，共 `7,864,320` 字节。CANN 9.1 构建对该复数设备源文件使用 `-O2`。

同流调用可以在顺序生效的条件下复用工作区。跨流独立求解使用独立可写区域或调用者显式同步。工作区地址按 128 字节对齐，数据指针满足 `aclsparseComplex64` 自然对齐。工作区分段偏移以字节计。设备 launch 失败按库状态报告，后续执行错误在相应流同步时观测。

# 可维可测分析

## 精度和功能

运行同版 ATK 的固定 200 和现场独立种子的随机 800。两套各保留 ACC-001（257×8，stride 272）、ACC-002（4096×32，stride 4096）、ACC-003（63×17，stride 80）及特殊值用例，逐例留存 seed、配置、形状、输入哈希、CPU Golden 和 950 解。CPU Golden 从进入设备的 complex64 系数和 RHS 恢复各系统，独立使用 complex128 带状 Givens QR。实虚分别检查 `2^-13+2^-13*abs(golden)` 的通过比例至少 0.99，最大有限误差满足 `max(1e-2,32*ULP(g_low))` 上限。残差用于诊断，按 Mixed Tolerance 裁决。检查系数、填充区和保护区保持。专项覆盖 `m=3`、单批、相等或加宽的跨度、流上重复调用恢复、容量不足、资源不足、别名和地址溢出。

## 性能与内存

对同一清单 203 例逐例核对输入 SHA256、实际 cuSPARSE/NPU kernel 及执行流，预热至少 10 次、正式记录至少 30 次、逐次求解 kernel 求和后取中位数。逐例要求 `GPU/NPU>=0.3`。数据准备、查询、分配和 RHS 恢复在计时外。203 例最大物理 I/O 为 33,554,432 字节，三个尾部代表形状分别为 `4096/256/4096`、`3071/128/3136`、`127/4096/144`。

同一输入下，昇腾 950 与 GeForce RTX 4060 Laptop GPU 的配对自测覆盖 203 例，GPU 侧调用 cuSPARSE 12.5.4.2 的 `cusparseCgtsv2StridedBatch`。逐例对比本机采集和任务附件中的 GPU kernel 中位数，两份基线均为 203/203 达标，最低比值分别为 0.589685 和 0.361503。

采用任务书的总峰值路线。四个缓冲的最小物理容量为 `32*((batchCount-1)*batchStride+m)` 字节，RHS 原位缓冲计一次。额外峰值包括两端的 RHS 备份、实际工作区和运行时分配。所有规模要求 `extra_NPU<=max(16 MiB,1.5*extra_GPU)`。另测 `65536/1024/65552` 大规模专项，最小 I/O 容量为 2,148,007,424 字节，测量封装实际分配 `batchCount*batchStride` 个元素每缓冲，总 I/O 为 2,148,007,936 字节。大规模输入按固定种子分批构造，核对 GPU/NPU 物理缓冲哈希及总峰值比不超过 1.5。NPU 用驱动 HBM 与 HAL 生命周期核对，GPU 用具有进程归属的设备显存事件结合 CUDA 分配追踪核对。保留设备与软件版本、工作区查询与分配、L2 原始查询、输入及代码哈希。
