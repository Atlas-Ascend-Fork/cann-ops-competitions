# aclsparseCgtsv2StridedBatch 算子设计（Ascend 950）

版本：v1.0，2026-12-09。任务 ID：`14040d489b0648cf80cf68f31e156a87`。

代码基线：ops-sparse `cf568b67061cc9d323d3438be697500448d76159`。本文区分“设计选择”“原型实测”和“正式验收”：已完成 950PR 设备查询、最小复数/搬运内核验证及 CPU CR 模型验证；完整求解内核、ATK 和性能/内存验收尚未完成。

# 一、需求背景（required）

## 1.1 需求来源与应用场景

来源为“12月社区任务-aclsparseCgtsv2StridedBatch算子开发（950）”任务书及配套验收工程，对标 CUDA Toolkit 12.6.3 的 `cusparseCgtsv2StridedBatch_bufferSizeExt`、`cusparseCgtsv2StridedBatch`。面向网格线扫描、隐式时间推进等批量三对角求解场景。

每个系统求解 `A·X=B`，三对角系数由 dl、d、du 保存。不同系统阶数相同、系数独立，各自按固定元素跨度存放；x 调用前保存 B，调用后在原地址保存 X。不得为方便计算修改系数或要求用户预先补齐、重排输入。

## 1.2 现状与改造范围

上游 `sparse/gtsv2_strided_batch/arch35/` 已有 FP32 紧凑 CR 及外层 GM 分块路径，可参考其工程组织、stream 下发和归约/回代结构。当前公共接口没有本任务的 complex64 strided-batch 版本。

现有 FP32 host 要求 stride 按 8 元素对齐且覆盖二次幂补齐后的长度。本任务只要求 `batchStride>=m`；照搬旧条件会拒绝冻结性能集中的 134/203 例。因此新增复数路径必须同时解决任意合法 stride 的搬运、非幂次补齐和 UB 容量问题，保持原 FP32 路径行为。

# 二、需求分析（required）

## 2.1 功能与接口约束

| 项目 | 约定 |
|---|---|
| 硬件 | Ascend950PR、Ascend950DT；正式验收在 950PR |
| 类型 | complex64，实部/虚部各 FP32，交错存储，每元素 8 B |
| 规模 | `m>=3`、`batchCount>0`、`batchStride>=m` |
| 起点 | 第 k 个系统起点为 `base+k*batchStride`，stride 单位为复数元素 |
| 最小容量 | 每个数组至少 `(batchCount-1)*batchStride+m` 个元素，最后一个系统后不要求完整 stride |
| 端点 | 每系统 `dl[0]=0`、`du[m-1]=0` |
| 原位语义 | 只更新 x 的各系统有效 m 个元素，返回逻辑解仍位于原 RHS 地址 |
| 只读区域 | dl/d/du 全部物理存储、x 的 padding 和所有保护区保持位级不变 |
| 算法 | 无选主元；对适用且数值稳定的有限输入验收；奇异、不稳定及非有限输入单列诊断 |
| 执行 | 使用 handle 绑定 stream，异步下发；不在求解接口中同步设备 |
| 工作区 | 先查询再分配，非零时要求 128 B 对齐；无逐次内部 HBM 分配 |

## 2.2 公共 ABI 与兼容性

任务书指定以下类型和接口，公共头只定义一次：

```cpp
typedef struct aclsparseComplex64 {
    float real;
    float imag;
} aclsparseComplex64;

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

增加 `sizeof==8`、`offsetof(real)==0`、`offsetof(imag)==4` 及标准布局验证；C/C++ 编译分别验证公共声明。上游已有 `aclsparseComplex{x,y}` 和其别名 `aclsparseComplex_t`，本方案保留它们，新增任务要求的类型；相同字节布局不等于成员名称相同，不能只加 typedef 冒充 real/imag 成员。Host 通过字节地址传入 GM，避免在 C++ 代码中将两种不同 struct 的对象直接互相解引用。公共类型统一方式作为方案评审点，确认后同步更新文档与实现。

## 2.3 Host 校验与错误责任

Host 检查 handle、host 查询输出指针、非空数据指针、尺寸、stride、自然对齐、可计算地址区间和 workspace 对齐。乘加计算逐步检查 `uint64_t/size_t/uintptr_t` 溢出，GM 偏移及二次幂 P 使用 64 位。最大 int m 的 P 可能为 `2^31`，不得沿用 FP32 实现的 `2^30` 人为上限；实际能否运行取决于合法地址范围和可分配容量。

复用仓库 handle 管理/校验入口；不能通过直接解引用任意外部 handle 地址来宣称支持安全识别所有无效地址。标量、空指针、重叠等非法参数按库既有错误码返回；launch 错误映射执行失败，资源失败映射现有资源/内部错误分类并保留 ACL 原始诊断。

读只系数之间允许共享只读存储。x 的覆盖区间不得与任何系数区间重叠；workspace 不得与输入或 x 重叠。按最小物理容量的连续包络做保守区间检查，不支持将各数组交织到彼此 padding 中的重叠子视图。workspace 为零时不解引用该指针，允许 nullptr。

本接口未传 dtype、设备标签、shape、实际分配长度或 workspace 容量，不能从裸指针完整恢复这些信息。Torch 适配层负责相关检查，专项使用容量明确的包装与内存检查器验证。端点值及有限/奇异分类由测试或调用方检查，不在 host 中同步读回全部输入。查询接口不读写设备数据；不通过“预运行求解”决定空间大小。实际执行与查询共用同一 tiling/空间计算函数。

# 三、详细设计（required）

## 3.1 总体结构与实现选择

采用 **紧凑 CR 正向归约＋反向回代** 作为基线路径。每个活跃 AIV 独立处理一组系统并复用私有工作区，避免跨核通信和跨核归约屏障。初版保持单次 kernel launch。极小系统允许标量收尾；其余复数加、减、乘、除和聚集展开使用双 FP32 向量。PCR 保留为实测后可选择的局部优化，不作为初版正确性依赖。

```mermaid
flowchart LR
    A[Host 校验与统一 tiling] --> B[绑定 stream 异步下发]
    B --> C[各 AIV 领取系统组]
    C --> D{P 是否不超过 T}
    D -->|是| E[UB 内 CR 归约与回代]
    D -->|否| F[分块外层 CR / 私有 GM slot]
    F --> E
    E --> G[需要时外层回代]
    G --> H[只写原 x 的有效元素]
```

GM 保持复数实虚交错，UB 使用实部和虚部分离的 FP32 向量。局部补齐至 `P=2^ceil(log2(m))`；补齐行设置 `(a,b,c,r)=(0,1,0,0)`，解为零，且与实际系统解耦。用户数据仍只读取 m 个元素。以下 a/b/c/r 分别表示 dl/d/du/RHS，内部 r 与输出变量 X 区分。

## 3.2 CR 数学公式与正确性

对当前长度 N 的系统保留奇数位置 `i=2j+1`，消去偶数位置。定义：

```text
alpha_j = -a_i / b_(i-1)
beta_j  = -c_i / b_(i+1)       （i+1 不存在时 beta_j=0）

a'_j = alpha_j * a_(i-1)
b'_j = b_i + alpha_j*c_(i-1) + beta_j*a_(i+1)
c'_j = beta_j * c_(i+1)
r'_j = r_i + alpha_j*r_(i-1) + beta_j*r_(i+1)
```

边界不存在的项使用零系数和单位分母，不进行越界加载。保存本层所有偶数方程的 a/b/c/r，活跃长度减半，直到单方程 `X=r/b`。逆序回代时，已知奇数位置解，恢复偶数位置：

```text
X_(2j+1) = X'_j
X_(2j)   = (r_(2j) - a_(2j)*X'_(j-1) - c_(2j)*X'_j) / b_(2j)
```

其中 `j=0` 的左邻解为零。每一轮只依赖旧层数据；当前层输出不得提前覆盖仍有邻居要读的数据。CPU complex64 模型已对上述方程做 13 组验证，独立 Golden 为附件 complex128 带状 QR，而非 CR 本身。无选主元不保证任意非奇异矩阵均可稳定求解；不得将零消元分母强行替换成 epsilon 后报告普通精度通过。

## 3.3 复数运算与数值处理

复乘使用 `(ar*br-ai*bi, ar*bi+ai*br)`；复除避免直接计算未经缩放的 `br²+bi²`。有限非零分母的完整设计采用分别规格化分子、分母的指数缩放：

```text
A = 2^(-f)*(ar,ai)，其中 f 为分子最大分量的二进制指数
B = 2^(-e)*(br,bi)，其中 e 为分母最大分量的二进制指数
q = 2^(f-e) * ((A.real*B.real+A.imag*B.imag),
                (A.imag*B.real-A.real*B.imag)) / (B.real²+B.imag²)
```

零分子单独处理；指数由 FP32 位模式及次正规数规格化获得，缩放分步执行，避免构造超出 FP32 可表示范围的单个 `2^(f-e)`。规格化后的中间乘积有界；抵消严重位置评估现有复数数学模块的 TwoSum/TwoProduct 补偿，不依赖设备 FP64。禁止 fast-math 对明确的补偿舍入步骤重新结合。完整宽幅和次正规数路径需独立 UT 及实测。

当前已运行的最小内核仅验证了“按分母最大分量缩放”的标量原语、`1/1e30/1e-30` 三类同时缩放输入和非对齐 DataCopyPad；未完成上述完整向量复除及宽幅边界验证。该证据不能替代 SIMD 求解性能或全部特殊值语义。

NaN/Inf、零分母、奇异及不适用系统单列状态和输出分类。一个系统的异常不得影响其他系统；依靠系统私有状态保证隔离。语义明确的部分仍比较实虚分量，数值结果未定义的部分保留诊断，不承诺与 QR 的 NaN 传播位置完全一致。

## 3.4 UB 预算与分档

设备实际查询值：AIV=56，UB=221184 B（216 KiB）。初始内层阈值 `T=1024`；SDK 或 950DT 属性不同则通过共同公式选择可容纳的二次幂阈值，查询与求解保持一致。使用单缓冲，不隐含 double buffer。

设内层长度为 Q，每条实向量 32 B 对齐，`A(Q)=Σ(j=1..log2Q) align8(Q/2^j)`。以下是拟定的同时存活上界，要求实现按此拆分并检查实际分配：

| 区域 | 字节数 | 生命周期 |
|---|---:|---|
| 当前四组复数系数/RHS，容量 Q | 32Q | 归约输入/回代复用 |
| 下一层四组复数数据，容量 Q/2 | 16Q | 归约输出，旧层读取完成后交换角色 |
| 每层保存的偶数四元组，实虚分离 | 32A(Q) | 正向保存至相应反向层消费完 |
| 八条 FP32 临时向量 | 32Q | alpha/beta、复乘除和回代阶段复用 |
| 两条 uint32 聚集/展开索引 | 8Q | 单次初始化，跨系统复用 |
| 一组交错复数 I/O staging | 8Q | CopyIn/CopyOut 分阶段复用 |
| 对齐、halo、流水与实现预留 | 4096 | 固定预留，实际若不足必须扩大预算 |

总预算 `U(Q)=96Q+32A(Q)+4096`。Q=1024 时为 **135680 B**；Q=2048 时为 **266752 B**，超出当前 UB。因此不能直接沿用 FP32 的 2048 阈值。临时向量具体别名必须以数据依赖和存活期验证，若实现新增缓冲，则调整公式并降低阈值，不可只修改检查值。

外层每 tile 初选 256 个输出行，读取至多 512 个源行及左右 halo，放入已有较大 current/staging 区域；与内层计算分阶段执行。外层 CR 保存区和 halo 与内层索引/临时区按生命周期复用，另加空间必须纳入上述预算。

## 3.5 任意 stride、精确尾写与分核所有权

1. 只搬运实际有效字节 `m*8`，使用 DataCopyPad 字节长度及当前 SDK 的非对齐 GM 地址支持；超过单次长度上限时按 tile 拆分。GM 起点使用 `8*k*batchStride` 的已校验 64 位偏移。
2. 在 UB/内部 workspace 中构造单位补齐行；不从用户数组读取 P 个元素，尤其不能假定最后一个系统有尾部 padding。
3. 只向原 x 写回 m 个复数。前后保护区和 padding 均不做读改写式“补齐输出”。
4. 为保守保证跨核 32 B 写回所有权，x 基址 32 B 对齐时按 `g=4/gcd(batchStride,4)` 个系统组成工作组；每核领取连续的完整组，组边界与 32 B 对齐。组内系统串行完成 MTE3 后再处理下一个，避免跨核共享一个输出块。最后不足 g 个系统仍归一个核。
5. x 仅自然对齐而未对齐至 32 B 时采用单核批处理回退，不增加 stride 或地址对齐限制。后续若以真实并发测试证明安全，可优化分组，但须保留保护区域专项。

这一分组策略不改变用户布局；输入只读，无须将输入数组也重排。当前原语已实测 m/stride 为 3/3、5/7、63/80、127/129，包含 8 B 地址偏移；它验证单核字节搬运，不代表跨核写回已完成验收。

## 3.6 外层 CR 与有界并发 workspace

P>T 时，外层归约 K=log2(P/T) 层，再由 UB 内核完成 T 阶求解；按相反顺序回代。一个 AIV 复用一个 slot，不按总 batchCount 为每个系统单独申请 slot。

slot 使用以下 GM 区域，所有数组起点至少 32 B 对齐、slot 按 128 B 对齐。`align4` 单位为 complex64 元素：

```text
LA = align4(P+4)             # 4 个元素用于边界/对齐空间
LB = align4(P/2+4)
RegionA = 4*LA*8            # 四条当前数组
RegionB = 4*LB*8            # 四条紧凑输出数组
Save    = 4*(P-T)*8         # 所有外层被消去偶数方程的几何和
Wslot   = align128(RegionA+RegionB+Save)
```

对当前二次幂 P 和 T，`Wslot=align128(80P-32T+256)`。当前层与下一层按奇偶交换 A/B，每次输出长度至多 P/2。内层加载完成后，原 current 系数生命周期结束；A/B 首数组可复用为解的展开缓冲。令内层解最初写入 `buffer[K mod 2]`，逐层切换，使最终 P 长度结果落入较大的 A 区域；所有 save 记录在其反向层结束前保持只读。

分核组数 `G=ceil(batchCount/g)`；非 32 B 基址回退时 G=1。以 16 MiB 为并发调度预算 C，活跃 slot 数：

```text
S = min(AIV数, G, max(1, floor(C/Wslot)))
Wtotal = S*Wslot
```

每核处理其连续分组区间，整个调用不跨核交换 slot。单 slot 已超过 C 的极大合法输入仍可查询其真实空间并以 S=1 执行；C 是调度预算，不是对所有合法 m 的虚假硬上限。工作区不足或申请失败由可见容量的适配层/调用方返回资源诊断。

| 场景（x/stride 对齐） | Wslot | S | 查询设计值 Wtotal |
|---|---:|---:|---:|
| m=127、batch=4096、stride=144 | 0 | — | 0 |
| m=4096、batch=256、stride=4096 | 295168 B | 56 | 16529408 B |
| m=3071、batch=128、stride=3136 | 295168 B | 56 | 16529408 B |
| m=4096、batch=4096、stride=4096 | 295168 B | 56 | 16529408 B |
| m=65536、batch=1024、stride=65552 | 5210368 B | 3 | 15631104 B |

以上是**公式计算值**，尚不是交付 API 的实测查询结果或峰值数据。工作区查询不分配设备内存，求解不隐式另申请 GM 缓冲。并发调用必须使用互不重叠的 workspace；调用方保证输入和工作区生命周期覆盖 stream 完成时刻。

## 3.7 同步、stream 与错误传播

MTE2→向量和向量→MTE3 通过 TQue/事件同步。标量初始化索引与向量 Gather/Scatter 之间显式建立依赖；复用数组前确保旧读者、写回 DMA 均已完成。每个系统和 slot 的拥有核唯一，无全局自旋屏障。

Host 从 handle 取得有效 stream，遵循现有库的显式绑定策略；不擅自切换默认流。按上游约定在本次 launch 前处理线程级旧错误，launch 后用 `aclrtPeekAtLastError` 读取 enqueue 错误；运行期异步错误由调用方同步流时观察，不能声称返回 SUCCESS 就表示计算已完成。接口没有返回完整数值诊断的参数，不向公共 ABI 添加隐藏同步或隐藏输出。

## 3.8 代码组织

```text
include/cann_ops_sparse.h                        公共复数类型、C API
sparse/gtsv2_strided_batch/arch35/
  cgtsv2_strided_batch_host.cpp                  校验、统一 tiling/workspace、异步调度
  cgtsv2_strided_batch_tiling_data.h             64 位容量和偏移、分组与 slot 参数
  cgtsv2_strided_batch_kernel.h/.cpp             launcher、分阶段 CR 和回代
  cgtsv2_strided_batch_complex_math.h            有界向量复数原语
test/gtsv2_strided_batch/                        C ABI/UT/ST 与回归
test/.../december_npu_adapter.py                 附件 execute/prepare 适配
sparse/gtsv2_strided_batch/README.md、README_en.md 调用约束和运行说明
```

复用现有算子构建项并增加 complex64 测试，核实导出符号及依赖；不将用户的 SSH 配置、凭据或设备连接信息放入提交。新增接口按上游贡献指南提交设计讨论，并保持实现 PR 可独立评审。

# 四、可维可测分析

## 4.1 精度与功能验收

独立 CPU Golden 使用附件 `banded._qr_solve` 的 complex128 带状 QR/Givens 求解，并用 complex128 计算残差与归一化 backward error。Golden 以真实舍入后的 complex64 系数/RHS 为输入，不能从 NPU 输出或预设解反推。

正式使用最新已发布 ATK 的同一版本执行 `atk case`、`atk task`，保留固定 200 例及现场独立种子随机 800 例。固定集 SHA256 已核对为 `51047e29624258b71fdb0f9d4739aab93a0ec62a1c5e84f876bcd5d6bd831d65`；原生成版本 26.11.11。固定集普通/特殊/非法为 160/32/8，均匀/正态各 100。新版兼容性先核对，不静默改写冻结 JSON。

实部、虚部分别要求：满足 `abs(actual-golden)<=2^-13*(1+abs(golden))` 的比例至少 0.99，最大有限绝对误差不超过 `max(1e-2,32*ULP(g_low))`。ULP 的 RNE 收窄、有限端点、Inf 符号和 NaN 分类严格沿用任务书及附件比较器。普通、特殊及非法参数分开统计。

| 专项 | 核验内容 |
|---|---|
| ACC-001 | m=257、batch=8、stride=272，非幂次、padding、残差、系数不变 |
| ACC-002 | m=4096、batch=32、stride=4096，长系统、独立相位、原位与重复调用 |
| ACC-003 | m=63、batch=17、stride=80，非幂次、多批、尾保护 |
| 最小与边界 | m=3、batch=1、stride=m/m+1、最小物理容量、合法未对齐地址 |
| 非法与资源 | m<3、batch<=0、stride<m、溢出、空指针、输出/系数重叠、workspace 对齐/容量不足、分配/launch 失败 |
| 保护与异步 | 输入字节不变、x 地址不变、前后保护区、不同流/事件依赖、并发独立 workspace、重复运行恢复 RHS |
| 数值诊断 | NaN/Inf、奇异、非奇异但无选主元不适用、同批异常隔离、宽幅复除和次正规数 |

随机输入遵循 ATK 原始采样与确定性映射协议，记录映射前后真实分布和种子。固定 ACC 的运行选择索引为 `strategy.case_index=0/1/2`，与 JSON id 163/199/152 区分。

## 4.2 验收适配

`DECEMBER_NPU_ADAPTER.execute(name,spec,data,device_id)` 调用真实 C API，普通返回 `(solution,guard)`；solution 逻辑形状 `(m,batch_count)`、complex64，guard 为真实保护区检查所得的 int64 `[1]`。先记录 RHS 的 data_ptr，计算后从同一物理地址取有效解。非法用例实际传非法参数并验证返回，不能构造假拒绝证据。

`prepare(...)` 返回 `harness.Operation`：`phases={"solve":...}`、reset、真实 io_bytes、环境 metadata 和 close。分配输入/工作区、查询与 RHS 复位均在计时外；不在性能阶段执行 CPU 算法。close 在相关流完成后释放资源，异常退出也回收句柄、stream 和分配。

## 4.3 性能验收与优化顺序

冻结性能清单 203 例已与 GPU CSV 逐条核对 case ID/spec。GPU/NPU 使用相同 Torch 封装、物理输入指纹和计时范围；GPU 调用指定 cuSPARSE 接口。至少预热 10 次、正式 30 次；单次调用的全部求解 kernel 耗时求和后取中位数。逐例要求 `GPU Kernel/NPU Kernel>=0.3`，Event 仅参考，保留完整 profiler trace 和原始样本。

| 场景 | NPU Kernel 中位上限 |
|---|---:|
| 最紧小系统 m=31、batch=1，case 40/96 | 13.76 µs |
| P-001：4096/256/4096 | 287.63 µs |
| P-002：3071/128/3136 | 129.71 µs |
| P-003：127/4096/144 | 94.83 µs |

先验证最紧小系统的单 launch 延迟，再验证非幂次搬运和大批短系统；最后依据 203 例 trace 决定是否引入局部 PCR、复除倒数复用或更大内层阈值。倒数近似或 FMA 结合变化必须重新过精度。任何阈值优化不得根据 case ID、seed 或数值内容选择特例答案。

## 4.4 内存验收

主验收路线选择**超过 500 MiB 的同口径总峰值比例**，所有规模仍检查额外峰值。附件 memory-only 规模 4096/4096/4096 的四个复数缓冲合计 536870912 B（512 MiB）。task 另列 65536/1024/65552 示例，采用每数组最小物理容量时四缓冲为 2148007424 B，均需在选定最大验收范围内覆盖和记录。

NPU 额外峰值必须 `<=max(16 MiB,1.5*GPU同口径额外峰值)`；大 I/O 总峰值另须 `<=1.5*GPU总峰值`。测量输入就绪基线、整个生命周期总峰值和相对基线额外峰值，覆盖 handle 默认 workspace、显式 slot、RHS 备份、框架外 ACL/runtime 分配，不叠加不同时间的峰值。调度预算只能限制本算子的显式 workspace，不能代替真实总峰值证明。

附件 GPU CSV 的 `actual_native_inclusive_peak_proven=False`，perf 脚本也标注尚未测到纯输入基线，因此必须补充 native 分配记录和真实峰值采集点。框架 allocated/reserved 或低频 HBM 轮询仅作辅助，不能单独证明通过。

本机 `ACL_DEV_ATTR_L2_CACHE_SIZE` 实测为 **134217728 B（128 MiB）**，与任务书参考设备 112 MiB 不同，报告保留原始返回值。若后续改选 workspace 路线，上限仍取 `min(117440512,134217728)=117440512 B`，还必须证明实际片上使用范围；仅 Wtotal 小于 L2 不构成驻留证明。本设计不以这一假设申请内存验收通过。

## 4.5 设计阶段可行性验证

已在 Ascend950PR / CANN 9.3.0-beta.1 上完成设备属性查询及目标 dav-3510 的最小内核编译。设备查询得到 56 个 AIV、每核 221184 B UB 和 134217728 B L2。

最小内核的 4 组复数除法与单核非对齐搬运检查通过，覆盖 m/stride 为 3/3、5/7、63/80、127/129 以及 8 B 地址偏移；最大分量绝对误差约 1.14e-7，输入、padding 和保护区保持不变。CPU complex64 紧凑 CR 模型与独立 complex128 带状 QR 对比 13 组通过，覆盖 m=3 至 65536，最大分量绝对误差约 1.74e-7、最大残差约 4.32e-7。

以上验证用于确认设计可行性。完整向量求解内核、正式 ATK 200+800、203 例性能、HBM 峰值和 950DT 兼容性将在实现阶段验证；UB/workspace 数值仍为设计公式计算值。

## 4.6 实施与交付顺序

1. 设计评审：公共类型兼容、任意 stride/分组所有权、UB/slot 公式、内存路线。
2. 功能实现：公共 C API、统一参数计算、复数原语、内层/外层 CR 与 NPU 适配；先过最小尺寸和三条 ACC。
3. 完整自验：正式 ATK 固定/随机流程、参数/异常专项、stream 和所有保护区证据。
4. 性能/内存：逐例 trace 优化、GPU 同指纹基线、native 内存与最大规模采集、950DT 功能验证。
5. 工程交付：UT/ST、公共头/导出、双语说明、复现脚本、提交号、版本、输入/JSON 哈希及原始日志。

## 4.7 参考资料

- 随任务提供的 `aclsparseCgtsv2StridedBatch_950_task_doc.md` 及 test_cases 验收工程。
- [cuSPARSE CUDA 12.6.3 Batched Tridiagonal Solve](https://docs.nvidia.com/cuda/archive/12.6.3/cusparse/legacy-api/preconditioners-reference.html#cusparse-t-gtsv2stridedbatch)。
- [ops-sparse](https://gitcode.com/cann/ops-sparse)、[贡献指南](https://gitcode.com/cann/ops-sparse/blob/master/CONTRIBUTING.md)。
- [混合容差标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)。
- [ATK 发布仓](https://gitcode.com/AscendTest/ATK)。
