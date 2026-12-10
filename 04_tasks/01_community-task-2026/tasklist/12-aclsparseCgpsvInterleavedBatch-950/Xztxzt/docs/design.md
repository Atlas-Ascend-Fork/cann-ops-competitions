# 一、需求背景

## 1.1 需求来源

CANN 社区任务要求在昇腾 950 上以 Ascend C 实现 `aclsparseCgpsvInterleavedBatch` 及工作区查询接口，交付仓为 `cann/ops-sparse`。功能、精度、性能和内存以任务包内 `aclsparseCgpsvInterleavedBatch_950_task_doc.md` 为准。本文对应用户提供的 ZIP，SHA256 为 `67f751529a0ad372f521ab6988f35f4a2145f4a12255ccf31f410ff709d62341`。任务详情页用于标识来源。[昇腾社区任务](https://www.hiascend.com/activities/task-center/details/73a6ef6e26434862897adab87b298746)

## 1.2 背景介绍

一维高阶差分的隐式更新可产生多组大小相同、系数各异的五对角方程。每组只有一个右端项。保留五条对角带能把每组的输入存储从平方量级降到线性量级，同一网格行跨组连续存储，适合并行处理。

### 1.2.1 CgpsvInterleavedBatch 算子实现优化

上游固定提交 `98828712991f3a1c4e443383e03cb3f7bf742096` 的公共头已有实数单精度 S 查询和求解接口。arch35 Host 校验后获取 handle 上的 stream，按 AIV 核数启动 kernel。SIMT 实现按 batch 分配工作，实数 Givens 消元产生两条填充带，回代最多读取四个后继。该代码提供目录、调度与带存储参考。C 接口拟新增双 FP32 载荷、带共轭的酉旋转和复数除法。该库的注册边界是公共头和库导出符号，TBE 源文件、算子信息库和 ACLNN 注册均不适用。[公共头](https://gitcode.com/cann/ops-sparse/blob/98828712991f3a1c4e443383e03cb3f7bf742096/include/cann_ops_sparse.h) · [S 接口 Host](https://gitcode.com/cann/ops-sparse/blob/98828712991f3a1c4e443383e03cb3f7bf742096/sparse/gpsv_interleaved_batch/arch35/gpsv_interleaved_batch_host.cpp) · [S 接口 Kernel](https://gitcode.com/cann/ops-sparse/blob/98828712991f3a1c4e443383e03cb3f7bf742096/sparse/gpsv_interleaved_batch/arch35/gpsv_interleaved_batch_kernel.cpp)

### 1.2.2 CgpsvInterleavedBatch 标杆现状分析

#### 1.2.2.1 标杆算子支持的数据类型和数据格式

CUDA Toolkit 12.6.3 的 typed 家族有 S/D/C/Z 四型。本任务对标其中 C 型查询与求解，六个数组均为 `cuComplex`，求解时 `x` 原址返回结果。性能与内存均限定 `algo=0`。手册本节的布局文字引用了 strided 接口，参数表还出现了未定义的维度 n。任务书给出了可执行的地址定义，附件 `banded.py` 的 `_layout` 对本任务取连续的行优先 `[m,B]`，其中 `B=batchCount`。两端据此构造相同物理字节，使用组间不同的哨兵值检测布局误读。[cuSPARSE 12.6.3 §5.7.5.1](https://docs.nvidia.com/cuda/archive/12.6.3/cusparse/index.html#cusparse-t-gpsvinterleavedbatch)

#### 1.2.2.2 标杆算子实现描述

附件 `test_cases/acceptance_common/banded.py` 的 `_GpuSolver` 将五带和 RHS 送入 GPU，保留初值，创建 cuSPARSE handle 并绑定当前 CUDA stream。先调用 `cusparseCgpsvInterleavedBatch_bufferSizeExt`，再从多申请的 127 字节余量中取 128 字节对齐的工作区，调用 `cusparseCgpsvInterleavedBatch`。每个样本重置初值，solve 阶段按底层设备 kernel 归集。手册公开的算法是 QR；图中仅描述可核验的库调用，库内线程排布和复数 QR 的具体变换顺序未公开。12.6.3 手册本节只把 m 描述为系统阶数，未给出对 1、2 阶的可用性承诺。小阶以 950PR 和独立 CPU Golden 验收，GPU 应另记真实版本、查询及调用状态。若指定库在小阶拒绝请求，也须保持本任务 m≥1 的支持范围。[cuSPARSE 12.6.3](https://docs.nvidia.com/cuda/archive/12.6.3/cusparse/index.html#cusparse-t-gpsvinterleavedbatch)

#### 1.2.2.3 标杆算子实现流程图

```mermaid
flowchart TD
    A["冻结交错五带和原 RHS"] --> B["准备设备数组和初值副本，绑定 CUDA stream"]
    B --> C["C 型 bufferSizeExt 查询"]
    C --> D["分配并对齐工作区，恢复初值"]
    D --> E["同一流调用 C 型 solve，algo 为 0"]
    E --> F["cuSPARSE 执行五对角 QR，解覆盖 RHS"]
    F --> G["测试端等待完成，按调用归集 trace 与 Event"]
```

# 二、需求分析

## 2.1 外部组件依赖

设备实现依赖适配 950 的 CANN Runtime、Ascend C 编译器与运行库。验收工具依赖分开安装：CPU/950PR 使用 Python、NumPy、PyTorch、torch_npu 和官方 ATK；GPU 节点需实际加载 CUDA Toolkit 12.6.3 对应、导出两个 C 型符号的 cuSPARSE。CPU Golden 是唯一精度参考。CUDA 仅供性能与内存对标，业务库不依赖 CUDA 或 Python。[ATK 发布仓](https://gitcode.com/AscendTest/ATK)

## 2.2 内部适配模块

| 模块 | 固定提交已有能力 | C 变体拟增加的能力 |
| --- | --- | --- |
| `include/cann_ops_sparse.h` | `aclsparseHandle_t`、`aclsparseStatus_t`、`aclsparseGetStream`、复数结构及 S 接口 | 公共 C64 类型、两个 C 链接符号、字段偏移断言；C/C++ 调用者使用同一个安装头 |
| `sparse/gpsv_interleaved_batch/arch35/` | S 型 Host、tiling 参数、kernel 启动封装 | 共用库入口约定，新增受检 64 位地址与工作区计算、复数路径和异步错误映射 |
| `sparse/CMakeLists.txt`、`test/gpsv_interleaved_batch/` | 按架构收集实现源码，同族用例与构建入口 | 接入 950 构建和导出检查，加入 ABI、设备最小 kernel、边界与并发用例、调用样例及接口文档 |

公共头中已有 `aclsparseComplex {float x; float y;}`。字段名称与任务书规定的 `real/imag` 不同，直接起别名无法让调用方访问所需字段。拟保留现有结构，补充具名公共结构 `aclsparseComplex64`，分别检查两者的大小、对齐和两字段偏移；需要互操作时按字段或字节复制，避免通过不相容结构指针解引用。固定提交的公共头无本任务的两个 C 型导出声明。[公共 ABI](https://gitcode.com/cann/ops-sparse/blob/98828712991f3a1c4e443383e03cb3f7bf742096/include/cann_ops_sparse.h) · [构建入口](https://gitcode.com/cann/ops-sparse/blob/98828712991f3a1c4e443383e03cb3f7bf742096/sparse/CMakeLists.txt)

## 2.3 需求模块设计

### 2.3.1 Ascend C 算子原型

```c
typedef struct aclsparseComplex64 {
    float real;
    float imag;
} aclsparseComplex64;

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

| 参数 | 位置与类型 | 合同 |
| --- | --- | --- |
| handle | Host，库句柄 | 有效、设备与流一致，查询及求解使用同一配置 |
| algo、m、batchCount | Host 传值，32 位有符号 int | 仅 0；两个尺寸均为 1 到 INT_MAX，另受地址及资源边界约束 |
| ds、dl、d、du、dw | Device，complex64，各 mB 个元素 | 行内列偏移依次为 −2、−1、0、+1、+2；solve 签名可写，实现只读 |
| x | Device，complex64，mB 个元素 | 查询只读，solve 输入 RHS，输出同地址、同尺寸的解 |
| pBufferSizeInBytes | Host，可写 size_t 指针 | 成功时写所需字节数，查询不启动 kernel |
| pBuffer | Device，字节工作区 | 独占、首址为 128 的倍数，容量至少为查询值 |

### 2.3.2 Ascend C 算子相关约束

元素 `(i,b)` 的字节偏移为 `8*(i*B+b)`，同组下一行的步长为 B 个元素，相邻组同一行相距一个元素。每组计算 `A[b] X[b] = rhs[b]`；第 i 行仅累加合法列 `j=i+offset` 的系数与解分量的乘积。越界列对应的存储分量必须置复零，例如 `m=1` 时四条邻带都为零，`m=2` 时两条距二带全零。所有系数包括端点与有符号零须逐位保存。

每组一个 RHS，无转置、共轭转置、广播、混合类型、组内尺寸差异、指针数组、独立批步长或 leading dimension。附件的 `batch_stride=m` 是通用清单字段，C ABI 没有该参数。带 shape、dtype、stride 或操作标志的封装在调用前拒绝这些扩展；裸指针层以接口契约解释六段连续内存。零尺寸是非法输入，无空操作路径。普通数值域为有限、非奇异且适于 QR 求解的系统。

# 三、需求详细设计

## 3.1 调用方式

调用者创建库 handle、绑定计算 stream，准备五带与 RHS，调用查询，在同设备分配对齐工作区，再将原指针传入求解。函数在该流上直接启动 Ascend C kernel，返回值报告校验和提交状态。调用者用同流后续操作或事件等待取得结果，必要时在流完成点接收异步错误。算子内部无设备全局同步。调用者持有数组、工作区和执行上下文直至设备使用完成；同流按队列顺序复用，多流并发须使用独立工作区与可写 RHS，或用事件明确串行化。工作区由显式 `pBuffer` 提供，不借用 handle 内部默认缓冲。[句柄结构](https://gitcode.com/cann/ops-sparse/blob/98828712991f3a1c4e443383e03cb3f7bf742096/sparse/common/aclsparse_handle_internal.h)

## 3.2 需求总体设计

每个系统的前向 QR 与逆向回代在同一执行单元完成。前向只在三行活动窗口中旋转，最终确定的 R 行写到调用者工作区，变换后的 RHS 写回 x。回代从同一工作区读 R，并以解覆盖 x。这样即使五带被下一次求解复用，也不必为系数分配全量副本。

### 3.2.1 Host 侧设计

查询与求解共用形状和工作区计算，按以下顺序在 launch 前处理错误。

1. 检查 handle、运行环境、设备与流的归属；空句柄返回 `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`，未初始化环境与不支持的架构分别处理。查询先确认 Host 输出指针可写。可访问性依赖已知分配元数据，不尝试解引用来历不明的地址。
2. 检查 `algo=0`、正尺寸，拟将枚举域外值（含 −1）归入 `INVALID_VALUE`，已知同族算法选择 1、2 在本接口归入 `NOT_SUPPORTED`。将尺寸安全提升后计算 mB、数组字节、工作区分段、启动规模与地址终点。失败保持 Host 输出和设备数据原状。
3. 两接口均要求六个数组非空，满足公共类型自然对齐。已知设备与声明不一致或地址区间冲突返回 `INVALID_VALUE`。本设计要求六段物理区间两两独立，x 仅允许接口规定的输入输出原址复用。用半开区间和 checked-add 检查部分重叠及端点回绕。查询成功时写字节数并返回。
4. solve 另验 pBuffer、128 字节对齐及与六段区间不交。带长度封装核对容量，对过短分配在 launch 前报错；裸 ABI 没有容量、类型、布局、端点值信息，由调用者保证。端点数据由准备阶段和测试核对，设备计算显式跳过无效列，Host 不回读数据。超可用资源、分配失败分别对应库的 `INSUFFICIENT_RESOURCES`、`ALLOC_FAILED` 类别；显式工作区外部分配失败由调用者报告。立即启动失败映射到 `EXECUTION_FAILED`，异步执行故障在流完成点报告。

#### 3.2.1.1 分核策略

先为 L 个同时活动的系统各分配一个工作区槽（L 的计算见下一节）。以连续槽号分组，组宽 T 由目标可用的执行资源决定，组数 `G=ceil(L/T)`，启用 `K=min(G,可用AIV核数)` 个核。核 k 领取组 k、k+K 等，同组的有效 lane 按连续槽号 s 处理系统 `b=s+n*L < B`。一个槽由唯一执行单元顺序处理，完成该组的全部回代再复用。最后一组仅访问有效 lane。数据的行距始终为 B，只有工作区的行距为 L。小批量长系统可缩小 T 分散到更多核；单系统沿行存在递推依赖，不将同一列切给多个核独立消元。

#### 3.2.1.2 数据分块和内存优化策略

用五个平面保存 R 的偏移 0 至 4。下式以字节计，16 MiB 是设计选择的并发工作区预算，不代表硬件容量。单个很长的系统可超此预算，此时保留一槽并按真实可分配资源检查。

```text
C = 128 * floor(16 MiB / (5*128)) = 3,355,392
L = min(B, max(1, floor(C / (8*m))))
S = 128 * ceil((8*m*L) / 128)
W = 5*S
addr(R[i,i+j], slot s) = pBuffer + j*S + 8*(i*L+s)
```

所有合法 algo 均按此式查询（仅 0 合法），包括小阶，统一用正工作区。每个平面末尾的对齐区无需初始化；只读本系统已经写入的合法 `j<m-i` 单元。最大合法规模由不等式确定：`m,B<=INT_MAX`，`8*m*B`、`48*m*B`、S、W 都可由目标 size_t 表示，各段末地址可由 uintptr_t 表示，并能在同一设备实际分配六段和 W。对给定 m，B 的算术上界含 `min(INT_MAX,floor(SIZE_MAX/(48*m)))`；实际还须满足分配及工作区约束。计算按除法预检乘法、对齐增量和加法，索引与倒序边界用宽整数，避免先按 int 乘法或 `i+4` 回绕。

每个活动 lane 最多暂存 3 行 ×（5 个当前列系数 + 1 个 RHS），回代只保留最近 4 个复数解。前向与回代生命周期互斥，因此每 lane 按至少 `8*max(18,4)` 字节有效状态估算，另加复数旋转快照、缩放/除法临时量和索引。实现时按寄存器分配报告分别核算寄存器、溢出和 UB；若按数组形式暂存，保守 UB 约束为 `T*(144+t_lane)+q*aligned_tile_bytes+control <= UB_available`。其中 t_lane 为每 lane 实际临时字节，q 为搬运缓冲份数；按编译布局逐段对齐，查询目标 UB、预留运行库开销后选 T。基线让同一 lane 直接按元素读写 GM，无需双缓冲。批块搬运作为候选，只有在不覆盖相邻 batch/行的尾部、且 copy 完成再计算、写完再复用的条件下启用。

以附件规模代入，固定 200 例 W 最大 657,920 B，随机定义除三个 ACC 外至多 `257×64`，故上界相同。203 个性能例最大 10,485,760 B。内存专项 `4096×4096` 的 L=102、W=16,711,680 B，循环复用槽直到 4096 个系统完成。这里计算的是显式工作区，HBM 真实额外峰值还包括库、包装、备份和运行时分配。

#### 3.2.1.3 tilingKey 规划策略

拟在直调启动参数中传 m、B、L、S、T、K 及路径选择；设备按小阶或通用 QR 分派，库接口无需图编译 tilingKey 注册。m=1 仅对角回代，m=2 做一次复旋转后回代，m≥3 使用活动窗口。所有路径采用相同布局、工作区查询规则、数值类型和异步约定。小阶路径也可沿用通用循环作为校对基线。数据已经按 batch 连续排列，基线无需全量重排或 Pack；窄带消元每步更新两行少量复数，选用 AIV，避免展开为稠密矩阵送 Cube。

### 3.2.2 Kernel 侧设计

#### 3.2.2.1 Kernel 侧实现描述

对每个 b，初始化 `rhs0=x[:,b]` 的逻辑输入视图。设备只在某行首次进入活动窗口时读取该行原 RHS。第 k 列加载或保留行 k 到 min(k+2,m−1)，列窗口为 k 到 min(k+4,m−1)。初始从原五带读入，仅对有效行列寻址，其余窗口位置补复零。依次以行为 k 的主行同 k+1、k+2 的有效行做左旋转，将该列两个下带位置清零。

设一次旋转的主元和待消元为 f、g。取 `G=[[c,s],[-conj(s),c]]`，c 为非负实数。g=0 时取单位旋转。否则令 `rho=hypot(abs(f),abs(g))`，`alpha=f/abs(f)`（f=0 时取 1），`c=abs(f)/rho`，`s=alpha*conj(g)/rho`，故 `G*[f,g]^T=[alpha*rho,0]^T`。对两行同一列的旧值 u、v 同时计算 `u'=c*u+s*v`、`v'=-conj(s)*u+c*v`，RHS 的两项也使用相同旋转。保存旧实虚分量到临时量后再写，旋转后把已消元槽置精确零。依次施加的 G 的乘积等于 Q 的共轭转置，无需存储 Q。

本列中最下输入行 k+2 的原始最右非零列为 k+4，旧活动行只可能含前列带来的更近填充，因此新主行在 k+4 以右仍为零。将最终 `R[k,k:k+5]` 的有效项写工作区，将变换后的 `y[k]=(Qᴴ rhs0)[k]` 写回 x。移出行 k，保留其余活动行，列窗口右移并补零，装入下一原始行，再处理 k+1。尾端按 m 裁剪。这给出主带加四条上带，固定行窗完成全部填充。最后从 i=m−1 到 0 计算

```text
v = y[i] - sum(R[i,i+j] * sol[i+j], j=1..min(4,m-1-i))
sol[i] = SmithDivide(v, R[i,i])
x[i*B+b] = sol[i]
```

实虚分量使用 FP32，乘加允许同精度融合；禁用会破坏诊断的有限值假设和无条件快速倒数。计算复模和 rho 时先按二进制指数共同比例缩放实虚分量，再求平方和及根；方向 alpha 独立按 f 的尺度归一化。计算 c、s 时使用已缩放的模与共轭，避免先形成溢出的真实 rho 再相除。对接近表示界限的行，可用共享的二次幂同时缩放该系统的 A 和 RHS，比例在整次消元和回代中保持一致；启用前须验证不会丢失决定解的非零分量，额外扫描计入 solve。

回代计算 `(a+ib)/(u+iv)`，先分别将分子和分母按二次幂归一化，记录指数差。若 `abs(u)>=abs(v)`，取 `t=v/u,h=u+v*t`，结果为 `((a+b*t)/h,(b-a*t)/h)`；否则取 `t=u/v,h=v+u*t`，结果为 `((a*t+b)/h,(b*t-a)/h)`。最后恢复指数差。有限零分子单独处理，零分母或非有限分量按系统进入诊断分支，保留分类信息并继续处理其他 batch。禁止跨组传播异常或用人为最小主元掩盖奇异性。设备最小验证需分别覆盖复数载荷读写、两个 Smith 分支、模/根缩放、两种零旋转以及非零虚部的共轭方向。

#### 3.2.2.2 Ascend C 实现流程图

```mermaid
flowchart TD
    A["Host 核验 ABI、参数、区间与工作区"] --> B{"查询或求解"}
    B -->|查询| C["写回 W 字节"]
    B -->|求解| D["handle 绑定流上按独占槽启动"]
    D --> E["读入当前系统的活动行及 RHS"]
    E --> F["逐列施加有效复 Givens 旋转"]
    F --> G["已完成行的 R 写入五平面，y 写入 x"]
    G --> H{"还有前向列"}
    H -->|有| I["滑动窗口并补入下一行"]
    I --> F
    H -->|无| J["倒序读 R 与 y，Smith 除法回写解"]
    J --> K{"本槽还有 batch"}
    K -->|有| E
    K -->|无| M["本槽完成，调用方按流读取原 RHS 地址"]
```

#### 3.2.2.3 Ascend C 与标杆流程的差异及原因

两端共有查询、显式工作区、绑定流和原地 QR 求解。NPU 设计可从源码核查旋转方向、工作区分槽和系数写保护；GPU 使用库公开合同与实际 trace 确定计时边界。CPU 参考将已收窄的系数及 RHS 独立提升至 complex128，用单独的带存储与 QR 求解，可在小规模再用稠密 QR 交叉核查。GPU 的时间和设备结果均不参与精度 Golden 的生成。

每系统最多进行 `max(m-1,0)+max(m-2,0)` 次复旋转，每次至多处理五列和一个 RHS，每行回代最多四个复乘减。原数组的物理占用为 48mB 字节（此处 mB 表示 m 与 B 的乘积）。若每个输入只读一次、保存再读回 y、R 的五平面各写读一次、最终解写一次，逻辑访存上界模型为每元素 `48+8+8+80+8=152` 字节，未含事务放大、溢出访存或候选缩放扫描。实际 HBM 流量取决于缓存。P-002 的长链与低批量优先测旋转、除法及活跃核数，P-003 优先测跨 batch 的访存合并、尾槽和寄存器压力，短系统核对启动固定开销。附件 case_index=120 的 GPU Kernel 中位数为 19.904 µs，对应 NPU 预算约 66.35 µs，适合作为短路径检验点。调 T 或改变搬运粒度时对照相同输入、全 solve kernel 合计和残差；这些是待实测的优化候选。基线全程保持逐列 QR。

## 3.3 支持硬件

950PR 承担正式功能、精度、性能和内存验收；950DT 验证同一公开接口可编译、可运行、结果及错误行为符合合同。记录实际设备型号、驱动、固件、CANN、编译器、OS、Python、PyTorch、torch_npu、ATK 和 ops-sparse 提交号。AIV 可用核数和局部存储按目标设备与编译产物取值。

## 3.4 算子约束限制

只实现 complex64 原生 API 的 QR。S、D、Z 型精度或三对角库接口的算法枚举均不能外推到本接口。没有每系统数值状态的输出参数，异步返回成功只表示已入队；奇异、非有限及数值困难系统需结合执行状态、输出分类和残差解释。同一 handle 的流重绑定由调用方串行化。工作区以及 x 不允许与其他在途任务的可写区冲突，跨流共享只读系数须保证生命周期。

# 四、特性交叉分析

| 交叉特性 | 可能暴露的问题 | 验证证据 |
| --- | --- | --- |
| 公共 ABI 与旧接口 | 字段名、填充、错误码或导出变化 | C 与 C++ 分别用安装头编译链接，断言 `sizeof(float)==4`、结构大小 8、偏移 0/4，对齐与已有类型兼容；验证新旧符号可并存 |
| 异步与原地写 | 过早复用工作区、重复求解上一次的解 | 两个流独立工作区及 x，共享只读系数；同流顺序复用、跨流事件交接、各系统用不同初值；从原 RHS 地址回读并记录前后地址 |
| 边界与写保护 | 端点越界、尾槽污染、读未初始化 R | 对 `m=1,2,3`、B=1、非整组和多轮复用逐项检查；原系数字节镜像，数组和工作区首尾保护区，组间哨兵，正负零位模式 |
| 错误与资源 | 参数拒绝时启动、设备不一致、整数回绕或空间不足 | 交叉测试错误 algo、m/B≤0、空指针、部分别名、错设备、溢出、对齐/偏一字节、带容量封装少一字节、立即及异步失败；记录状态与 launch 数 |
| 重复性与数值语义 | 错读原 RHS、共轭符号反转、某一批异常截断整批 | 每次先恢复原始字节，混合同批有限/异常系统；按组给出分类、残差、保护结果及重跑记录 |

# 五、可维可测分析

## 5.1 精度标准/性能标准

**功能与精度。** 在同一 950PR 上先以最小 kernel、独立 Golden 与日志核对两 FP32 分量读写、Smith 除法和开方或 hypot，再从原生符号运行完整用例。适配模块 `execute` 核实原地址、类型、形状、系数及保护区后才可返回保护状态。性能适配的 `prepare` 提供 `solve`、复原与释放回调，绑定同一计算流。封装返回的保护标记应能追溯到逐字节检查记录。

| 套件或场景 | 实际内容 | 验收动作 |
| --- | --- | --- |
| 固定集 | `accuracy_fixed_200.json` 共 200 条，160 普通、32 特殊、8 非法；种子 1240，附件 manifest 记载 ATK 26.11.11 | 保持冻结文件顺序，按 `strategy.case_index` 关联 0 至 199 和逐例 seed，文件物理顺序不等于编号顺序 |
| 随机集 | `accuracy.yaml` 定义 800 条，独立种子现场生成；插件每 25 例安排四类特殊与一例非法 | 按生成规则预期 640 普通、128 特殊、32 非法，实际以 ATK 产物逐条核对；将随机种子与固定种子区分 |
| ACC-001 | m=7、B=3，非对称复数五带与已知解 | 核对地址映射、端点、非零虚部、原址解及五带字节 |
| ACC-002 | m=1023、B=16，严格对角占优，各组系数不同 | 检查非二幂长度及批间隔离；用收窄后的系数和 RHS 重新求 Golden |
| ACC-003 | m=257、B=64，尺度差异与非均匀已知解 | 保存邻带模值范围、归一化后向误差及重跑结果；附件通用映射未显式为该场景构造大小尺度分层，正式套件保留，另补明确混合尺度专项 |
| 小阶与错误 | 固定集有 m=1，固定与随机生成尺寸列表均无 m=2；附件非法分支对本题传入 algo=−1 | 补 m=2 的 2×2 复数 QR（含零首主元但满秩）、m=3、B=1 和第四章的错误交叉用例，两套 ATK 用例仍全部执行 |

验收启动时安装发布仓最新的 ATK wheel，保存 wheel 文件名、标签、`python -m pip show atk`、运行节点配置。用同版本 `atk case` 与 `atk task` 生成和运行，复核固定 JSON 与 manifest 的 SHA256，随机集另存 JSON、seed 和 SHA。若新版重生成的固定文件与冻结字节不同，保留两份证据核对差异，正式固定输入按冻结文件。通过 `atk/generate_cases.sh` 与 `atk/run_accuracy_atk.sh` 的原生 `cpu_npu` 路径校核 200+800 个 ID，保存选择清单、生成/运行命令与原始日志。CPU 冒烟不能替代 950PR。[ATK 发布仓](https://gitcode.com/AscendTest/ATK)

原始有限采样形状为 `[6,m,B,2]`。均匀和正态各占一半，实虚分量均匀范围 [−5,5]，正态均值来自 [−5,5]、标准差来自 [0.1,2]。按例保存 seed、分布和调整前后数据指纹。插件把分量组成复数 z，经 `z/(1+abs(z))` 压缩、缩放邻带、置端点零，再以 `2+各邻带模之和` 作主对角实部，构造已知解和 complex64 RHS。CPU 读取这六份最终输入，构造五对角 complex128 系统做独立 QR；设备和参考不共享实现或中间 R。记录每组 `r=||A*x-rhs0||∞` 和 `r/(||A||∞*||x||∞+||rhs0||∞)`，分母为零时记录原始分母并注明约定。残差用于定位，精度另按以下双门槛判定。

- 对每个普通用例的实部、虚部分别计算，分母为该分量全部元素数。有限值满足 `abs(actual-golden)<=2^-13*(1+abs(golden))` 的位置加同号无穷的位置，比例须 ≥0.99。NaN 不计通过，普通比较器遇 NaN 判失败；Inf 分类和符号须相同，actual 为 Inf 而 Golden 有限时先将该 Golden 按 RNE 收窄判断溢出。
- 对双方都有限的位置找最大绝对误差及其参考分量，把该点 Golden 按 RNE 收窄到 FP32 得 g_low，要求误差 ≤ `max(1e-2,32*ULP(g_low))`。ULP 取向正无穷的相邻 FP32 间距；舍入为 Inf 时取同号最大有限值，端点用相邻有限间距。无有限对时单列分类检查。任一分量、地址、布局、形状、类型或保护校验失败即整例失败。[混合容差标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)
- 在同一 ATK 套件和报告中分别汇总普通、特殊、非法。signed_zero 与其他有定义的结果逐点核对有限容差、NaN 掩码、Inf 位置与正负号，忽略 NaN 载荷和符号。附件把 NaN RHS、Inf RHS、奇异系统注入第 0 组，并对该组单独输出分量分类，对其余组继续比较。保留第 0 组状态、输入系数、保护区与输出分类；先由 CPU 判定有无定义，只对未定义系统采用诊断口径。补记附件诊断路径未导出的各有定义组的 complex128 残差及后向误差。B=1 且唯一组未定义时仍需分类及写保护证据。严禁把被排除的组计作普通通过。

**性能。** `official_performance.json` 与 `performance/gpu_performance_cgpsvInterLeavedBatch.csv` 分别含 203 个用例与 203 条 solve 数据（CSV 另有表头）。前 200 例覆盖 m∈{31,63,127,257,511,1024,2048,4096}、B∈{1,2,3,8,17,32,64} 的抽样组合，末三例列于下表。表中 GPU 数据来自附件，NPU 耗时预算由 GPU Kernel 中位数除以 0.3 得出，判定使用未舍入原值。

| 场景 / case_index | m × B | GPU Kernel / Event 中位数（µs） | NPU Kernel 预算（µs，约） |
| --- | --- | --- | --- |
| P-001 / 200 | 4096 × 32 | 3118.0585 / 3133.7919 | 10393.53 |
| P-002 / 201 | 16384 × 8 | 12612.1560 / 12630.8002 | 42040.52 |
| P-003 / 202 | 1024 × 256 | 818.5750 / 833.6640 | 2728.58 |

两端直接读取同一冻结 JSON，核对 case_index、case_id、spec、seed、文件 SHA256 和逐例输入指纹。附件指纹覆盖 spec 和原始采样，另保存实际六数组摘要以确认构造后输入一致。预热至少 10 次、采样至少 30 次（采集器默认 10/50），生成、传输、查询、分配、数据复原均在计时外。每次复原同一 RHS，再对齐流。以调用标签关联 Host 启动与所有属于 solve 的设备计算 kernel，先在每次调用内求和，再对调用取中位数；每条均须 `GPU_median/NPU_median >= 0.3`。绑定流上的 Event 另测样本和中位数，仅作参考。保存每条 backend、case_id、sample、launch/kernel 标识、duration_us、原始 profiler trace、版本及异步条件。附件按隔离的同步标签时间窗汇总，交付时还须从原始 trace 保留可复查的逐 launch 关联。缺兼容 CUDA 库、真实采样或任何可核实的 kernel 明细即标未执行，纯复制、缺活动、trace 错误均不能用 Event 补判。

**内存。** 203 条性能用例的物理输入输出最大仅 12,582,912 B。独立 `--memory-only` 专项使用 m=B=4096，五带及原地 RHS 共 805,306,368 B（768 MiB），严格超过 524,288,000 B。在独立进程记录输入就绪、工作区与备份尚未分配时的同口径 HBM 基线，追踪准备到执行完成的全过程峰值和 `extra=peak−baseline`。共享存储去重，记录 RHS 备份、工作区、handle 内存、库/框架池及原生分配。GPU 包装会克隆六个原始数组，须明确计入同口径实测。保存设备、驱动、CUDA/cuSPARSE 实际库、编译、分配器、执行流等条件。附件的动态加载器按 CUDA 主版本搜索可用库，符号存在本身不能证明实际版本符合 12.6.3 对标要求，须核实最终加载路径和运行库版本。

全部规模均要求 `extra_NPU <= max(16 MiB,1.5*extra_GPU)`。物理 I/O 严格大于 500 MiB 时叠加以下任一路线：

1. 同输入条件下全过程 `peak_NPU <= 1.5*peak_GPU`。优先按此路线准备原生分配轨迹，记录每次分配、释放及峰值时点。
2. 工作区路线要求最大验收规模 `W <= min(117440512, 实测L2字节数)`。报告型号及 `ACL_DEV_ATTR_L2_CACHE_SIZE` 原始读数、上文公式、最大规模、各例上界、内部临时分配和实际片上使用范围。通过带区地址访问记录和设备缓存/片上执行证据建立对应关系，仅从 W 小于 112 MiB 不能推出驻留或通过。

附件采集器区分准备前与预热后快照，后者已含工作区，不是输入就绪基线。CSV 的 203 行 `actual_native_inclusive_peak_proven` 均为 False，分配器峰值和 NVML 采样只作补充。应补输入就绪时点及包含 native 分配的精确追踪；性能比较器即使全部过线，内存仍独立判定。固定 JSON 的通用 `mem` 字段不覆盖任务书内存规则。

## 5.2 兼容性分析

发布前分别在 950PR、950DT 校核新符号的 C ABI、流语义与同族 S 接口回归。在 950PR 保存环境与提交号、两个 C 符号绑定、最小 kernel、独立 Golden、200+800 精度、203 条性能及内存专项原始证据。按任务书归档 `task_submission/1 自验证步骤说明.md`、2.1/2.2 精度报告与日志、3.1/3.2 性能报告与日志、4.1/4.2 内存报告与日志。报告逐项区分附件给定数据、理论预算和本次设备实测。本设计阶段仅核对资料与静态模型，950PR 正式验收及 950DT 兼容运行均待实施。
