# 一、需求背景

## 1.1 需求来源

10 月社区任务要求在 Atlas 950PR 上用 Ascend C 提供 Level-3 BLAS 接口 `aclblasCgemm3m`。一次调用用三次实矩阵乘法完成一次单精度复矩阵乘加，写回调用方的 C。任务范围为一个公开接口、一个复数类型以及 A、B 各三种运算的全部组合。正式任务书为 `aclblasCgemm3m_Atlas950PR_task_doc.md`，任务包 SHA-256 为 `4eee431f9e79a4287a164ea18b43b8276fcf693fc3333598dcb646d6f6dd24f8`。[任务详情](https://www.hiascend.com/activities/task-center/details/b6f3238e73084a0ebba5bbfc1312cdf8) · [正式任务书及测试附件](https://www.hiascend.com/p/resource/202610/e95f0e5a86d54f39a8f97d79f9efb8a0.zip)

## 1.2 背景介绍

复数乘法逐项展开需要四个实数乘积。3m 先对实、虚部作加减，把一次实 GEMM 的成本换成若干次矩阵加减、拆分和合并。小矩阵主要关注拆分和发射开销，大矩阵还要控制部分积的读写量以及长点积相消产生的误差。

### 1.2.1 aclblasCgemm3m 实现优化

任务书以“补齐能力”描述立项时的需求。ops-blas 固定提交 `88b052e9c60e4b69fc48ec58fe4e728d819aa109` 已有公开原型和 arch35 入口。入口在 `ASC_DEVKIT_GE_9_1` 下调用 `LaunchComplexGemm(..., true)`，最后一个参数强制该接口使用三积路径。本文沿用此实现，拟补强超大尺寸的下发边界、特殊输入覆盖及验收计量。工程通过 handle 获取 stream 直接发射 kernel，模板中 TBE 实现文件及算子信息库两项均不适用。[公开头文件](https://gitcode.com/cann/ops-blas/blob/88b052e9c60e4b69fc48ec58fe4e728d819aa109/include/cann_ops_blas.h) · [arch35 接口入口](https://gitcode.com/cann/ops-blas/blob/88b052e9c60e4b69fc48ec58fe4e728d819aa109/blas/gemm/arch35/cgemm3m_host.cpp)

### 1.2.2 aclblasCgemm3m 现状分析

性能标杆是 CUDA 12.4 的句柄式 `cublasCgemm3m`。精度 golden 由 Netlib BLAS 3.10.0 的 `cblas_cgemm` 产生。两个标杆承担不同的验证职责，CPU 可以按普通复数 GEMM 计算同一数学结果。任务书称接口为 legacy，参数顺序以其第 2.3 节列出的带 handle 签名为准。[cuBLAS GEMM3M](https://docs.nvidia.com/cuda/archive/12.4.1/cublas/index.html#cublas-t-gemm3m) · [Netlib CGEMM 源码](https://github.com/Reference-LAPACK/lapack/blob/aa631b4b4bd13f6ae2dbab9ae9da209e1e05b0fc/BLAS/SRC/cgemm.f)

#### 1.2.2.1 标杆算子支持的数据类型和数据格式

| 对象 | 本接口类型及位置 | 物理形状与格式 |
| --- | --- | --- |
| A、B | 设备内存，均为只读 COMPLEX64 | 列主序稠密 ND。A 在 N 下为 m×k，在 T/C 下为 k×m。B 在 N 下为 k×n，在 T/C 下为 n×k |
| C | 设备内存，COMPLEX64，可写 | m×n 列主序。一般情形为 in/out，beta 为零时仅输出 |
| alpha、beta | Host 端各一个只读 COMPLEX64 标量指针 | 每个值为相邻的 FP32 实、虚分量，和矩阵元素类型相同 |
| m、n、k、lda、ldb、ldc | ABI 类型均为 `int` | 维数和列间距以元素计。handle 及两个运算枚举单独传入 |

#### 1.2.2.2 标杆算子实现描述

令 `op(A)=X+iY`、`op(B)=U+iV`。N 直接取值，T 交换行列，C 交换行列并将虚部取反。取 `P=XU`、`Q=YV`、`R=(X+Y)(U+V)`，则乘积实部为 `P−Q`，虚部为 `(R−P)−Q`。alpha 乘整个乘积，beta 乘旧 C，两者相加。另一种等价三积形式见第 3.2.2.1 节。该分解解释 cuBLAS 文档中的 Gauss 算法；其设备内核的分块、加法次序和调度细节未公开。

#### 1.2.2.3 标杆算子实现流程图

图中列出合法调用在任务口径下的可观察语义，普通乘积分支以一种可核算的 3m 形式表示。

```mermaid
flowchart TD
    A["列主序 A、B、C 和复数标量"] --> B{"m 或 n 为零？"}
    B -->|是| Z["保留 C"]
    B -->|否| D{"k 为零或 alpha 为零？"}
    D -->|是| E{"beta 的值"}
    E -->|一| Z
    E -->|零| F["将有效 C 置零"]
    E -->|其他| G["按复数 beta 缩放有效 C"]
    D -->|否| H["取 op 并形成 X、Y、U、V"]
    H --> I["三次实 GEMM 得 P、Q、R"]
    I --> J["重组两个分量并乘 alpha"]
    J --> K{"beta 为零？"}
    K -->|是| L["直接写 C"]
    K -->|否| M["加上 beta 乘旧 C 后写回"]
```

# 二、需求分析

## 2.1 外部组件依赖

目标环境为 Atlas 950PR、CANN 9.1.0、Ascend C 和 ACL Runtime。精度测试依赖 C++ GTest 与可追溯到 Netlib BLAS 3.10.0 的 CBLAS，性能测试依赖 msprof op。GPU 参考数据来自附件标注的 NVIDIA H100、驱动 550.104.05、CUDA 12.4；正式报告应记录实际链接的 CPU BLAS、设备与工具版本。

## 2.2 内部适配模块

| 模块 | 固定版本已有职责 | 本设计采用方式 |
| --- | --- | --- |
| `include/cann_ops_blas_common.h`、`include/cann_ops_blas.h` | 公共类型、状态码及原型 | 共用符号与复数 ABI |
| `blas/gemm/arch35/cgemm_host.cpp` | 校验、三积选择、workspace 布局与 GEMM tiling | 复用列主序交换及 GEMM 模板，补核对尺寸窄化边界 |
| 同目录的 `cgemm_kernel.cpp`、`cgemm_compute_kernel.cpp`、`cgemm_epilogue_kernel.cpp`、`cgemm3m_rounding_kernel.cpp` | 拆分输入、计算三积、更新 C、可选舍入修正 | 按实际发射的全部阶段测量一次调用 |
| `test/gemm/cgemm3m/` | CSV 参数、CBLAS golden、分量比较、arch35 GTest | 用任务包逐行对齐输入，再补混合分布与采样记录 |

任务书给出的实现目录是 `blas/gemm/arch35`，测试目标目录概括为 `test/gemm/arch35`。附件 README 和两个验证脚本假定 `test/gemm3m/cgemm3m/arch35` 且称测试工程待建。固定提交已有 GEMM 家族下的专用测试，其两份 CSV 与附件去除行尾 CR 后内容一致。集成应调整附件驱动的目录和二进制定位，保留同一份用例。[实现目录](https://gitcode.com/cann/ops-blas/tree/88b052e9c60e4b69fc48ec58fe4e728d819aa109/blas/gemm/arch35) · [现有测试工程](https://gitcode.com/cann/ops-blas/tree/88b052e9c60e4b69fc48ec58fe4e728d819aa109/test/gemm/cgemm3m)

## 2.3 需求模块设计

### 2.3.1 Ascend C 算子原型

```cpp
aclblasStatus_t aclblasCgemm3m(
    aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb,
    int m, int n, int k, const aclblasComplex* alpha,
    const aclblasComplex* A, int lda, const aclblasComplex* B, int ldb,
    const aclblasComplex* beta, aclblasComplex* C, int ldc);
```

`aclblasComplex` 依次包含 `float real`、`float imag`，每个复数元素占 8 字节。A、B 各支持 `ACLBLAS_OP_N`、`ACLBLAS_OP_T`、`ACLBLAS_OP_C`，组合为 NN、NT、NC、TN、TT、TC、CN、CT、CC。任一组合均适用相同的标量与输出语义。[公共类型](https://gitcode.com/cann/ops-blas/blob/88b052e9c60e4b69fc48ec58fe4e728d819aa109/include/cann_ops_blas_common.h)

### 2.3.2 Ascend C 算子相关约束

对 `0≤i<m`、`0≤j<n`、`0≤s<k`，以下均为从基址起的零基复数元素偏移。附件使用 BLAS 的一基数学下标，对物理首元素的偏移仍为零。

| 有效值 | N | T | C | 前导维下限 |
| --- | --- | --- | --- | --- |
| `op(A)[i,s]` | A[i+s·lda] | A[s+i·lda] | conj(A[s+i·lda]) | max(1, N 时 m，T/C 时 k) |
| `op(B)[s,j]` | B[s+j·ldb] | B[j+s·ldb] | conj(B[j+s·ldb]) | max(1, N 时 k，T/C 时 n) |
| C[i,j] | C[i+j·ldc] | 同左 | 同左 | max(1,m) |

列内步长固定为 1，允许前导维大于物理行数；任意非连续视图、广播、负前导维均超出本接口约定。任务书第 3.5 节的负步长条目只适合作负向检查，原型没有 incx/incy、batchCount、指针数组或以元素计的批间 stride。一次调用只有一组矩阵。A/B 只读，C 与 A/B 的存储不得重叠；这属于调用前提，裸指针无法给出原始分配范围，不为非法重叠承诺专用错误码。只改 C 的有效行，列尾 padding 和前后哨兵保持原字节。

# 三、需求详细设计

## 3.1 调用方式

调用方创建 handle、绑定 stream，准备设备矩阵以及 Host 标量，然后调用公共接口。Host 按值取得复数标量，将 tiling 和地址下发到 handle 的 stream。返回值表示参数处理及任务下发状态；读取结果前需等待该 stream 完成，并检查同步状态。矩阵及使用中的工作区须在最后一个消费者完成前有效。此路径无需构图、ACLNN 两阶段 executor 或图算子注册。[公共入口与调用链](https://gitcode.com/cann/ops-blas/blob/88b052e9c60e4b69fc48ec58fe4e728d819aa109/blas/gemm/arch35/cgemm_host.cpp)

## 3.2 需求总体设计

正常路径分三步。向量核从列主序复数阵列生成供三次乘法复用的 FP32 平面，Cube 按输出块与 K 段计算，尾处理在各输出位置重组并应用标量。单位 alpha、零 beta 的部分形状可在片上合并三个乘积，省去部分积落 GM。合法空输出与零乘积在预处理之前分流。

### 3.2.1 Host 侧设计

1. 首先检查 handle，空值返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`。依次检查两个枚举、非负 m/n/k 及三个前导维下限，再检查 alpha、beta 非空。此处错误均返回 `ACLBLAS_STATUS_INVALID_VALUE`。共享检查器内部使用的 `INVALID_ENUM` 在本接口入口映射回 `INVALID_VALUE`。
2. 通过上述校验后，若 m=0 或 n=0，返回 `ACLBLAS_STATUS_SUCCESS`，不解引用任何矩阵、不写 C。非空输出读 Host 标量并要求 C 非空，即使最终为恒等更新也如此。
3. 仅在 k>0 且 alpha 的实虚分量并非同时为零时要求 A、B 均非空。否则完全跳过 A/B，beta=(1,0) 保留 C，beta=(0,0) 只写零，其余 beta 只做复数缩放。复数零比较接受正负零，含 NaN 的分量不判为零。
4. 对要访问的非空矩阵，以物理行列数 r、c 计算所需跨度 `8×((c−1)×ld+r)`。设计要求以受检宽整数完成乘法、加法、对齐和基址偏移；同时核对 tiling 字段、单次任务计数及 DMA 参数窄化。上游部分积 kernel 对超过 uint32 的任务数直接返回。拟将过大的网格在 Host 分成可表示的独立输出子网格，或在不能表示地址时提前报错，避免成功下发却漏算。分段后全局索引仍按原 ld 取值。参数错误在写 C 前返回，工作区分配失败传播 `ACLBLAS_STATUS_ALLOC_FAILED`。

#### 3.2.1.1 分核策略

普通三积路径设输出块大小为 BM×BN，K 划分为 h 个非空段，`T=ceil(m/BM)×ceil(n/BN)`。任务坐标为（段、乘积号、输出块），总数 3hT，使用核数取该数与可用 Cube 核数的较小值。每核从自己的编号开始，按已发射核数递增领取任务；一个坐标独占一个对齐部分积槽。尾处理以输出元素为单位独占写 C，按段号递增归并。融合路径每个输出块自行完成三个乘积及全部 K 段，使用至多 T 个核。通过 `GetAicCoreCount`、`GetAivCoreCount` 分别获取两类核数。

选择 h 时要比较增加的并行度和部分积流量。窄 M/N、长 K 时可增加 h，短 K 或足以铺满设备的方阵优先减少部分积；长宽尾块按剩余实际行、列、深度截断。固定输入和执行配置使用固定分段、累加次序及唯一写回者，避免多核浮点原子加导致的次序变化。[Host 分解选择](https://gitcode.com/cann/ops-blas/blob/88b052e9c60e4b69fc48ec58fe4e728d819aa109/blas/gemm/arch35/cgemm_host.cpp)

#### 3.2.1.2 数据分块和内存优化策略

普通路径为 A、B 各打包三个无列尾空洞的实数平面。令 M′、N′ 为 m、n 按 Cube 粒度向上对齐，GM 临时区有效字节为 `12(mk+kn)+12hM′N′`。前项为六个输入平面，后项为三个 FP32 分段结果。每一区起点单独向上对齐后再加区长。融合路径仍需输入平面，但片上合并时可省去后项。启用舍入修正还要按实际 n、向量核数与排列后宽度，另计路径量、两个打包矩阵、两个重排矩阵、行列能量、候选索引及每核计数；分配以 `AllocateCgemmWorkspace` 的各区求和为准。空输出和纯缩放不需要三积临时区。

片上按流水阶段算峰值。普通方块边长 b、L1 和 L0 的 K 深度分别为 d1、d0 时，两路操作数双缓冲占 L1 `4×b×d1×4` 字节，每个 L0A/L0B 占 `2×b×d0×4` 字节，L0C 为 `输出槽数×b²×4` 字节。融合时另计每级存活的六个输入平面及三个累加块。UB 对每段按实际对齐后的输入、输出、暂存及 ping-pong 槽求和，顺序执行的阶段取最大值。选块需满足各级独立容量校验。上游 `ValidateCgemmProductBuffers` 有编译期判定；修正路径还由 Host 查询实际 UB 容量，不足时重新规划普通路径。附件的 512 MiB 是用例生成器的 Host 矩阵预算。[计算内核](https://gitcode.com/cann/ops-blas/blob/88b052e9c60e4b69fc48ec58fe4e728d819aa109/blas/gemm/arch35/cgemm_compute_kernel.cpp) · [分块与缓冲定义](https://gitcode.com/cann/ops-blas/blob/88b052e9c60e4b69fc48ec58fe4e728d819aa109/blas/gemm/arch35/cgemm_tiling_data.h)

工作区由 handle 持有。同 stream 按发射顺序复用，扩展库持有的默认区前同步原 stream。用户绑定的区不足时返回分配失败，所有权仍在用户。跨 stream 重绑、复用或释放前需等前一使用者完成；并行调用可各用独立 handle 和互不重叠的工作区。正常调用无需逐 kernel 做 Host 同步。[工作区所有权与扩容](https://gitcode.com/cann/ops-blas/blob/88b052e9c60e4b69fc48ec58fe4e728d819aa109/blas/common/helper/aclblas_handle_internal.h)

#### 3.2.1.3 tilingKey 规划策略

直调以 Host 分派和 tiling 字段表达路径，不分配图框架 tilingKey。先分空输出、零乘积、普通乘积；后者按 N/T/C、紧凑或带 padding、块形和 K 段数传参。共轭位在拆分输入时消费，后续实 GEMM 只需 N/T。上游 `BuildGemmTilingData` 后调用 `ApplyGemmColMajorSwap`，利用乘积转置后交换操作数的关系匹配内部布局，对外地址仍遵守第 2.3.2 节。

`SelectCgemmFusedTile` 只为 alpha=(1,0)、beta=(0,0) 且 K 足够短或输出块足够多的形状选择融合。紧凑方阵 m=n=k、2048≤k≤4096 且已选择融合的场景才进一步评估舍入修正与 UB 容量。其余标量和布局保留通用路径。以上为固定版本的选择条件，优化候选应以同输入跨路径的精度、确定性和全调用耗时比较后再采用。

### 3.2.2 Kernel 侧设计

输入解交织、矩阵乘积和尾处理均在同一 stream 内按数据依赖下发。普通路径在 GM 的平面与部分积上交接；融合路径在 Cube 和向量核间用就绪与空闲信号交接片上输出槽。

#### 3.2.2.1 Kernel 侧实现描述

1. 按物理列和 ld 装入有效复数，分离 FP32 实、虚部，对 C 枚举仅做一次虚部取反，保存平面并传递转置方向。稀疏的列尾空洞不进入归约；最后一个 tile 的片上补齐位置填零，写回长度仍为有效元素数。[输入变换](https://gitcode.com/cann/ops-blas/blob/88b052e9c60e4b69fc48ec58fe4e728d819aa109/blas/gemm/arch35/cgemm_kernel.cpp)
2. 普通路径对每个 K 段计算第 1.2.2.2 节的 P、Q、R，实 GEMM 复用 L1、L0A/B 分级搬运与 `Mmad`，FP32 累加，关闭 HF32。以每段 `P−Q` 和 `(R−P)−Q` 更新两个 FP32 和。融合路径的输入变换另取 `D=(X+Y)U`、`E=X(V−U)`、`F=Y(U+V)`，消费端配对还原 `Re=D−F`、`Im=D+E`。两种分解均做三次实 GEMM；变换和重组必须成对选择。
3. 融合时 Cube 在槽空闲后用 Fixpipe 移交部分积，发出 ready 信号。向量侧等待对应槽，完成重组和搬出，再归还该槽；双缓冲下一次覆盖前等待消费者完成。普通路径通过 stream 上后续的 epilogue 读取所有已写完的段。以 `alpha=a+i·b`、`beta=c+i·d`、乘积 `u+i·v`、旧值 `x+i·y` 表示，输出为 `(au−bv)+(cx−dy)` 和 `(av+bu)+(cy+dx)`。beta 为零直接省略后面的整项及 C 的读取。[三积计算与同步](https://gitcode.com/cann/ops-blas/blob/88b052e9c60e4b69fc48ec58fe4e728d819aa109/blas/gemm/arch35/cgemm_compute_kernel.cpp) · [尾处理](https://gitcode.com/cann/ops-blas/blob/88b052e9c60e4b69fc48ec58fe4e728d819aa109/blas/gemm/arch35/cgemm_epilogue_kernel.cpp)
4. 加减预组合可能溢出，`R−P−Q` 在虚部接近零时也可能损失有效位。有限输入先采用 FP32 平面、固定短 K 段和固定归并顺序。上游可选修正路径按累加轨迹及输入能量筛选坐标，对候选点重新分段累加；筛选阈值只用于调度。设计以接近抵消、近溢出、纯实/纯虚及非有限分量核对两种分解；若预组合溢出而 golden 有限，须追溯该点的原始操作数，在写回前以可表示的缩放或更宽中间量复算三积，并检查能否恢复两个分量。此处理为待验证候选，不得仅凭输出出现 NaN 就判通过。[固定版本的精度修正](https://gitcode.com/cann/ops-blas/blob/88b052e9c60e4b69fc48ec58fe4e728d819aa109/blas/gemm/arch35/cgemm3m_rounding_kernel.cpp)

#### 3.2.2.2 Ascend C 实现流程图

```mermaid
flowchart TD
    A["handle 与公共参数检查"] --> B{"检查通过？"}
    B -->|否| X["返回对应错误码"]
    B -->|是| D{"空输出？"}
    D -->|是| Z["返回 SUCCESS"]
    D -->|否| E["读取标量并检查本次需要的矩阵指针"]
    E -->|非法| X
    E -->|合法| F{"零乘积？"}
    F -->|是| G["按 beta 选保留、置零或缩放"]
    G --> Z
    F -->|否| H["选块并校验资源和地址"]
    H -->|失败| X
    H -->|成功| I["按 ld 拆分、共轭、生成配对平面"]
    I --> J{"融合条件满足？"}
    J -->|否| K["Cube 分块计算三组部分积"]
    K --> L["向量核按段归并并执行 alpha 和 beta 更新"]
    J -->|是| M["Cube 与向量核按槽交接并融合写 C"]
    M --> N{"需要舍入修正？"}
    N -->|是| O["按能量与轨迹筛选并复算选中坐标"]
    N -->|否| Z
    O --> Z
    L --> Z
```

#### 3.2.2.3 Ascend C 流程与标杆流程的差异及原因

标杆图描述单次复数 GEMM 的数学语义。设备图显式给出列主序打包、K 分段、片上槽交接和可选修正，原因是交织复数需映射到实数矩阵单元，且三个乘积的合并顺序影响 FP32 舍入。两端对齐的是同一有效 C 区域、标量与转置语义，以及按分量比较的误差标准；逐位复现要求针对同一 NPU 实现、执行配置与相同初值的两次运行。

## 3.3 支持硬件

| 适配对象 | 软件 | 路径 |
| --- | --- | --- |
| 昇腾 Atlas 950PR | CANN 9.1.0 | ops-blas GEMM 家族 arch35 直调 |

## 3.4 算子约束限制

维度和前导维在一次调用下发时已知；无需实现编译期未知的图 shape。零尺寸矩阵合法，前导维仍至少为 1。矩阵元素和标量分量按 FLOAT32 全值域处理，包括零、非规格化值、极值、Inf 和 NaN。输入的非有限值不得在装入时一律置零；未被数学分支引用的 A/B 或旧 C 不得引入 NaN。所有输出只更新调用方给定的 C，无新张量或视图。本任务限单矩阵接口和 Host 标量，未定义设备标量模式、其他精度或行主序调用。

# 四、特性交叉分析

| 交叉场景 | 验证点 |
| --- | --- |
| 转置、共轭与矩形 padding | 用 m、n、k 互异且虚部非零的矩阵区分 T 与 C。三个 ld 分别加 padding，逐列校验 C 的有效项与哨兵，同时回读 A/B 核对只读约束 |
| 空输出与错误参数 | 合法 m=0/n=0 可以传空矩阵指针；叠加非法枚举、负维度、非法 ld 或空标量仍返回规定错误。错误用例对 C 初值做字节检查 |
| 零乘积与旧 C | k=0 或 alpha=0 允许 A/B 为空，分别测 beta 为零、一、一般复数。beta=0 用旧 C 为 NaN、非零乘积仍应得到对应纯乘积；beta=1 的零乘积保留有符号零及 NaN 位型 |
| 尾块与并发 | 对 2 的幂及相邻值、短宽和细长输出检查边界块、工作区大小刚好和差一字节。不同 stream 用独立工作区；两次运行均恢复原始 C 后逐字节比较 |
| 3m 与 FLOAT32 特殊值 | 在 A、B、C 分别注入正负 Inf、NaN，并构造近抵消、大有限数和次正规数。分别核对实、虚部的有限性与误差，记录造成差异的坐标、K 段和路径 |

# 五、可维可测分析

## 5.1 精度标准与性能标准

**用例账目。** 附件 `test_cases/cgemm3m_test.csv` 除表头有 1200 行，21 列。精度及边界共 1000 行，分别为 L0 18、SQ 108、MN 81、AB 32、LD 16、FL 18、CV 32、ED 32、EX 663。其中 984 行期望 SUCCESS，16 行期望 INVALID_VALUE。另有 200 行 TC_PF，全部期望 SUCCESS。基础集覆盖全部九种运算组合，性能集实际覆盖 NN 54、NT 50、TN 45、CC 49、NC 1、CN 1。空 handle 由独立 GTest 覆盖。

选择用例时保留小质数、幂及其相邻值、非对齐矩形、ld 加 4/8、零与非法负尺寸。任务书还要求随机数据的实部和虚部独立采样，alpha、beta、A、B、C 各自覆盖 50% 均匀分布于 [−5,5]、50% 正态分布（μ 在 [−5,5]，σ 在 [0.1,2]）。附件 `gen_csv.py` 的种子是 20261028，mixed 参数目前仍按均匀分布生成用例，CSV 标量也是显式实虚数对。自验应保留原始用例，另给混合分布用例记录种子、分布参数与两类计数，并覆盖 (0,0)、(±1,0)、纯虚数及大值。README 将 alpha=0 且 A 为空概括为“不写 C”；附件 `TC_ED_319` 的 beta 恰为一，其他 beta 应按 `TC_ED_313` 和公式执行缩放。

**精度。** 对每个有效成功用例，恢复相同 A/B/C 初值，以列主序 `cblas_cgemm` 生成 golden；合法空输出、零乘积和 beta=0 在参考侧也须短路，避免读无效地址或未初始化值。实部、虚部各扫描完整 m×n。有限对中，`abs(actual−golden) ≤ 2⁻¹³ × (1+abs(golden))` 计为匹配；各分量都须达到匹配率 ≥0.99，且最大绝对误差 ≤ `max(0.01,32×ULP(g*))`，`g*` 为该分量最大绝对误差位置的 FP32 golden。零和次正规数的 ULP 为 2⁻¹⁴⁹。记录分量、坐标、误差、`g*` 和实际使用的上限。[任务指定的 opbase 固定版精度标准](https://gitcode.com/cann/opbase/blob/28a1ce52ae856353589841226a0002af73314a6b/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) · [分量比较实现](https://gitcode.com/cann/ops-blas/blob/88b052e9c60e4b69fc48ec58fe4e728d819aa109/test/gemm/cgemm3m/cgemm3m_verify.h)

任一侧非有限的点单列计数。NaN/NaN、同号 Inf/Inf、NaN 与任一符号 Inf 的配对通过；异号 Inf 或仅一侧有限的配对失败。全部非有限对必须通过；有限对为零时记录分母为零并跳过有限统计。空输出另以状态及 C 哨兵判定。确定性另做同配置两次执行，复位旧 C、等待 stream 完成，对有效输出逐字节比对，并检查 padding。负向用例按状态及写保护判定。附件 README 提到可说明后过滤部分特殊值例；第 3.2 节要求单列核对非有限值，原始用例的失败应保留。

CSV 的 `mere_threshold=0.00012207031`、`mare_multiplier=10.0` 是附件测试框架的附加配置，单列 MERE/MARE 结果，生态判据仍逐分量执行。`verify_accuracy.py` 排除 TC_PF、解析 GTest 行；零命中或超时时仅凭其退出码可能漏报。正式报告须逐项对齐 1000 个唯一 ID、记录实际状态、分量指标和确定性，列出所有缺失、跳过或失败。

**性能。** 以附件 `gpu_baseline.csv` 中 200 个有正值的 `gpu_ms` 为对照。将 ms 乘以 1000 得 µs，按 TC_PF 行与基线 ID 顺序映射并逐项复核 transa/transb、m/n/k、lda/ldb/ldc。前四条是附件标为典型的用例；正式任务书第 3.3 节引用 CSV，未另列四行表。

| 基线 ID 尾号 | 运算 | m=n=k | 附件 H100 耗时（µs） | 第 3.3 节 NPU 单例上限（µs） |
| --- | --- | ---: | ---: | ---: |
| base-000 | NN | 256 | 15.311 | 38.2775 |
| base-001 | NN | 1024 | 178.718 | 446.795 |
| base-002 | NC | 2048 | 1417.110 | 3542.775 |
| base-003 | CN | 4096 | 10875.700 | 27189.250 |

每例先 warmup 5 次。以 msprof op 的 `Task Duration(us)` 按调用、stream 和发射序号归集，单次样本为同次调用全部顺序设备任务时长之和，含输入变换、部分积、尾处理和实际触发的修正。剔除 warmup，排除 Host 准备和 golden；一次调用需返回 SUCCESS 且同步成功。失败样本记原因并补采，不能用部分 kernel 或 GTest 整数毫秒替代。对样本取算术平均得到 t，倍率 `r=1000×gpu_ms/t`，保留全精度参与判定。

| 来源 | 有效样本和门槛 | 验收数据处理 |
| --- | --- | --- |
| 任务书第 3.3 节 | 连续 10 次；每例 r≥0.4 且全部 200 个 r 的算术平均 ≥0.5 | 单列预热后的首 10 个连续成功样本；若中断则记录并重采该组 |
| 任务书第 7 节第 4 项 | 超过 10 次且“达到 ≥ GPU 数据” | 保留更严的逐例 r≥1.0 对照，单独报告 |
| 附件 README | 超过 50 次，逐例 0.4、全体平均 0.5 | 同轮采集至少 51 个有效样本，另列全样本均值和两组倍率 |

`verify_performance.py` 以五元组 (transa,transb,m,n,k) 建字典，200 行只有 198 个不同键。NN 256³ 的 base-000、perf-012、perf-014 具有相同耗时但各占一个用例权重。脚本读取 GTest 的整数毫秒、对倍率舍入后求平均，且 NO_REF 可不导致非零退出。应按 200 行完整配对，以原始设备样本重新计算；缺项、NO_REF 或失败不能计作达标。采样数和门槛存在上述文本差异，报告应并列给出三种口径与原始记录，判据未统一前保留差异。

**交付证据。** 自验报告应含工程版本、测试说明、逐例参数与状态、精度指标、确定性字节比较、性能样本及截图、日志和实现提交标识。性能候选优先比较小形状的发射次数、长 K 窄输出的分段开销、大方阵的 GM 部分积流量和修正耗时。仅在同口径数据支持且精度、确定性同时满足时调整分派。任务书第 3.4 节未设独立内存性能门槛。

## 5.2 兼容性分析

复用 `include/cann_ops_blas.h` 的公共 ABI 和现有 GEMM 家族入口。Cgemm3m 专属的三积选择、非法枚举映射和 alpha=0 时允许空 A/B 限定在该入口，维护共享 helper 时须回归已有 Cgemm 及其他调用者。测试工程沿用已有 `test/gemm/cgemm3m/arch35` 数据与 GTest，保留九组运算、列主序 ld 及 Host 复数标量调用兼容性。文中上板精度、性能和确定性均为待验证项目。
