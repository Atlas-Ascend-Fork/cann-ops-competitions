# 一、需求背景

## 1.1 需求来源

10 月社区任务要求在 Ascend 950PR 上实现 `aclblasChpr2`。它将两个复数向量产生的秩 2 修正量原地加到一个 Hermitian 矩阵，只存取调用方提供的压缩三角。接口和性能对标 cuBLAS，数值结果对标 Netlib BLAS 3.10.0。本设计依据任务包中的 `aclblasChpr2_Atlas950PR_task_doc.md` 及 `test_cases/`，归档 SHA-256 为 `0df98fe0d51b28a68f2a744eb612409eeee1bd8cab5419d4644f3d1cbabd2d5c`。[任务页面](https://www.hiascend.com/activities/task-center/details/8e6e450ec9a44869a4956675200cc05b) · [官方任务包](https://www.hiascend.com/p/resource/202610/6933b64564804b64902e0b26ec9fc2a9.zip)

## 1.2 背景介绍

令 `H` 表示共轭转置，更新为 `A ← A + αxyᴴ + conj(α)yxᴴ`。后两项互为共轭转置，故每个非对角元素只需计算一次，另一半由共轭对称性确定。对角虚部在有效更新后必须为零。直接在 packed 数组中操作可以省去展开和重新压缩矩阵的两次转换。

### 1.2.1 aclblasChpr2 算子实现优化

任务书 §2.3 的“需新增声明”描述立项状态。核对 ops-blas 提交 `92a674c7de12f754dd1da905c667f79c7567ec91`，公共头文件已声明同一签名，`blas/spr2/arch35/` 已包含 Chpr2 的 Host、tiling 数据和 SIMT kernel，`test/spr2/chpr2/arch35/` 也已有测试。本设计沿用这条直调路径，第 3 章区分已有数据流和待实测的优化候选。TBE 源文件、算子信息库和 ACLNN 图算子注册在此调用链中均不适用。[公共头文件](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/include/cann_ops_blas.h) · [arch35 Host](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/blas/spr2/arch35/chpr2_host.cpp) · [arch35 kernel](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/blas/spr2/arch35/chpr2_kernel.cpp)

### 1.2.2 aclblasChpr2 算子现状分析

#### 1.2.2.1 标杆算子支持的数据类型和数据格式

| 对象 | 类型与位置 | BLAS 布局 |
| --- | --- | --- |
| α | 单精度复数，任务采用 Host 标量指针 | 一个实部和一个虚部，均为 FLOAT32 |
| x、y | 单精度复数 Device 向量，只读 | 各有 n 个逻辑元素，分别以 incx、incy 个复数为间距 |
| ap | 单精度复数 Device 数组，可读写 | 列主序逐列紧排上三角或下三角，共 P=n(n+1)/2 个元素 |
| uplo、n、incx、incy | Host 枚举及整数 | UPPER 或 LOWER；阶数及步长为 int |

cuBLAS 的 `cublasChpr2` 使用 `cuComplex`。ops-blas 的 `aclblasComplex` 按 `float real`、`float imag` 的顺序存放，每个复数 8 字节。转置和共轭由公式确定，接口没有 `trans`、`lda` 或批次参数。[cuBLAS 12.4 HPR2](https://docs.nvidia.com/cuda/archive/12.4.1/cublas/index.html#cublas-t-hpr2) · [ops-blas 公共类型](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/include/cann_ops_blas_common.h)

#### 1.2.2.2 标杆算子实现描述

精度参考采用 Netlib 3.10.0 的 `BLAS/SRC/chpr2.f`。它先检查 UPLO、N、INCX、INCY，再处理空阶数或零 α。双单位步长直接用行列下标访问；其余步长分别设置首元素和列游标。每列检查 `x[j]` 和 `y[j]` 是否同时为复零。若同时为零，仅保留对角实部并清零虚部，跳过非对角乘加；否则复用列因子 `t1=α·conj(y[j])`、`t2=conj(α·x[j])`，使每个非对角元素成为 `(ap[p]+x[i]·t1)+y[i]·t2`。对角处计算 `real(ap[p])+real(x[j]·t1+y[j]·t2)`。上三角最后处理对角，下三角先处理对角，随后列指针分别增加该列的存储长度。GPU 内部调度不作为精度参考的实现依据。[Netlib 3.10.0 CHPR2 源码](https://github.com/Reference-LAPACK/lapack/blob/aa631b4b4bd13f6ae2dbab9ae9da209e1e05b0fc/BLAS/SRC/chpr2.f)

#### 1.2.2.3 标杆算子实现流程图

```mermaid
flowchart TD
    A["Netlib CHPR2"] --> B{"UPLO、N、INCX、INCY 合法？"}
    B -->|否| C["XERBLA 后返回"]
    B -->|是| D{"空阶数或零 α？"}
    D -->|是| E["返回"]
    D -->|否| F["选择三角与单位或带步长遍历，定位首列"]
    F --> G{"当前列 x 和 y 均为零？"}
    G -->|是| H["仅清零对角虚部"]
    G -->|否| I["计算两个列因子"]
    I --> J{"存储上三角？"}
    J -->|是| K["更新对角上方，再更新实对角"]
    J -->|否| L["更新实对角，再更新对角下方"]
    H --> M["推进 packed 与向量的列游标"]
    K --> M
    L --> M
    M --> N{"还有列？"}
    N -->|是| G
    N -->|否| E
```

# 二、需求分析

## 2.1 外部组件依赖

运行端使用 CANN 9.1.0、Ascend C 和 ACL Runtime。自验端使用 ops-blas C++ GTest 框架，链接 Netlib BLAS 3.10.0 的 CBLAS，精度路径调用 `cblas_chpr2(CblasColMajor, ...)`。GPU H100、驱动 550.54 和 CUDA 12.4 是附件性能基线的环境，NPU 运行不依赖 GPU 库。[仓内 golden 调用](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/test/spr2/chpr2/chpr2_golden.h)

## 2.2 内部适配模块

| 模块 | 固定版本中的职责 |
| --- | --- |
| `include/cann_ops_blas.h`、`include/cann_ops_blas_common.h` | 公共声明、句柄类型、复数、枚举和返回码 |
| `blas/spr2/arch35/chpr2_host.cpp` | 参数返回顺序、Host 标量读取、范围计算、核数选择和 stream 下发 |
| `blas/spr2/arch35/chpr2_tiling_data.h`、`chpr2_kernel.h` | 按值传递布局与切分信息，约定 Host 到 launcher 的调用 |
| `blas/spr2/arch35/chpr2_kernel.cpp` | 在 AIV 上按 packed 区间更新，分别实例化两种三角 |
| `test/spr2/chpr2/` | 复数参数解析、CBLAS golden、arch35 用例及设备缓冲区检查 |

## 2.3 需求模块设计

### 2.3.1 Ascend C 算子原型

```cpp
aclblasStatus_t aclblasChpr2(
    aclblasHandle_t handle, aclblasFillMode_t uplo, const int n,
    const aclblasComplex* alpha,
    const aclblasComplex* x, const int incx,
    const aclblasComplex* y, const int incy,
    aclblasComplex* ap);
```

九个参数与 `cublasChpr2` 依次对应。返回值描述 Host 调用状态，计算结果位于原来的 `ap` 地址。任务仅含此 complex64 单矩阵接口；实数 Sspr2、双精度复数、Batched、StridedBatched 均没有本任务的接口变体。

### 2.3.2 Ascend C 算子相关约束

| 校验顺序 | 条件 | 行为 |
| --- | --- | --- |
| 1 | handle 为空 | 返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| 2 | n < 0 | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 3 | n = 0 | 返回 `ACLBLAS_STATUS_SUCCESS`，不检查后续参数 |
| 4 | alpha 为空 | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 5 | uplo 不属于 `ACLBLAS_UPPER`、`ACLBLAS_LOWER` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 6 | incx 或 incy 为 0 或 INT_MIN | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 7 | x、y、ap 任一为空 | 返回 `ACLBLAS_STATUS_INVALID_VALUE`，即使 α 为零 |
| 8 | 读取 Host α 后，实部和虚部都等于 0 | 返回 `ACLBLAS_STATUS_SUCCESS`，不访问设备缓冲区 |
| 9 | 有效更新 | 校验字节跨度、准备 tiling 并在绑定的 stream 上下发 |

零判断接受两种符号的浮点零。两个成功短路均完整保留 ap 的位模式，包括原来的对角虚部。非法枚举的特定错误码取自任务书 §2.5。该节将顺序类比为 Sspr2，但在固定提交中实数 Sspr2 先判断零 α 再检查数据指针，复数 Chpr2 采用上表顺序。负向用例以 Chpr2 合同判定。[Chpr2 Host](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/blas/spr2/arch35/chpr2_host.cpp) · [Sspr2 Host](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/blas/spr2/arch35/sspr2_host.cpp)

# 三、需求详细设计

## 3.1 调用方式

调用方用 `aclblasCreate` 创建句柄并以 `aclblasSetStream` 绑定 stream，在 Device 上准备 x、y、ap 后传入 Host α 的地址。Host 取 α 的值随 tiling 下发，launcher 以 `chpr2_kernel<<<numBlocks, nullptr, stream>>>` 启动。固定版本的 Chpr2 launcher 返回 void，正常下发路径随即返回 SUCCESS。读取 ap 或释放 Device 缓冲区前，调用方应检查 `aclrtSynchronizeStream` 的结果。跨流写同一 ap 须由调用方建立事件依赖；销毁句柄和释放缓冲区安排在相关工作完成后。[kernel 与 launcher](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/blas/spr2/arch35/chpr2_kernel.cpp)

## 3.2 需求总体设计

对 `0 ≤ j < n` 定义列首偏移 `U(j)=j(j+1)/2`、`L(j)=j(2n-j+1)/2`，两者在 `j=n` 的哨兵均为 P。对上三角 `0 ≤ i ≤ j`，`p=U(j)+i`；对下三角 `j ≤ i < n`，`p=L(j)+(i-j)`。列长分别为 `j+1` 与 `n-j`。例如 n=3 时，上三角的坐标顺序为 00、01、11、02、12、22，下三角为 00、10、20、11、21、22。下三角第 1 列的对角位置为 p=3，不能将行号直接加到列首。

### 3.2.1 Host 侧设计

对任一向量，令 `s=inc`，n>0 时物理元素数下限为 `N(s)=1+(n-1)·abs(s)`。调用方始终传入物理存储基址。逻辑位置 k 的元素偏移为 `start+k·s`，其中负步长取 `start=(1-n)·s`，正步长取 0。例如 n=3、incx=-2、incy=3 时，依次读 x 的 4、2、0 和 y 的 0、3、6 号元素。只有在换算浮点分量下标时，复数偏移才乘 2。

通过第 2.3.2 节校验后，先提升为 64 位再计算乘积、负步长起点及 P；有符号步长乘加完成后才转无符号偏移。检查 `N(incx)`、`N(incy)`、P 各自不超过 `SIZE_MAX / sizeof(aclblasComplex)`，失败返回 INVALID_VALUE。这只验证字节跨度可表示；实际分配容量由调用方保证。

#### 3.2.1.1 分核策略

固定版本令线程数 `T=512`，`Q=ceil(P/T)`，从 `GetAivCoreCount()` 查询当前设备 AIV 核数 C。若 C=0 返回 `ACLBLAS_STATUS_EXECUTION_FAILED`。使用 `B=min(Q,C)` 个 block，`S=ceil(Q/B)·T`。第 b 核负责 `[b·S, min((b+1)·S,P))`，起点达到 P 的核直接退出。所有有效地址只属于一个核，尾核按实际元素数截断。三角形各列的工作量随 j 变化，按 packed 元素数分配可避免按等列数切分时两端负载悬殊。[核数查询](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/blas/common/helper/host_utils.h) · [Host 分核](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/blas/spr2/arch35/chpr2_host.cpp)

#### 3.2.1.2 数据分块和内存优化策略

GM 最低存储量为 `8·(N(incx)+N(incy)+P)` 字节（按三个独立缓冲区计），没有稠密 n×n 临时矩阵或全局 workspace。固定 SIMT 路径不显式分配 UB 队列、共享 tile 或双缓冲，显式 UB tile 预算为 0；每个活跃线程持有固定数目的索引、列因子和实虚分量，寄存器占用及溢出由目标编译结果确认。tiling 随启动按值传递，线程局部量随该次 kernel 结束而失效，没有跨调用缓存或需要查询、释放的 workspace。[tiling 结构](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/blas/spr2/arch35/chpr2_tiling_data.h)

核内 lane 从 `begin+lane` 起以 T 递增，同一轮相邻 lane 写相邻 packed 元素。对有效列，ap 每个复数至多读 8、写 8 字节，行向量 x、y 合计最多读 16 字节，另有列因子的装载。最后一个不满 T 的区间只发出有效字的访问，步长空洞与 ap 末尾都无需额外 padding。

#### 3.2.1.3 tilingKey 规划策略

直调 ABI 传递 `n, uplo, alphaReal, alphaImag, incx, incy, xStart, yStart, packedLength, elementsPerBlock`。kernel 根据 uplo 选择 `Chpr2Packed<true>` 或 `Chpr2Packed<false>`，两种三角共享有符号步长路径。没有图编译 tilingKey，也无需按 n 或步长注册算子。小 n 的较小线程组、双单位步长专用寻址是待测候选，仅在逐用例比对收益并复核完整精度后考虑引入。

### 3.2.2 Kernel 侧设计

#### 3.2.2.1 Kernel 侧实现描述

1. 由 block 序号得到 packed 半开区间。每个有效 lane 对首个 p 作整数二分，确定唯一满足 `base(j) ≤ p < base(j+1)` 的列。后续 p 递增时只向前推进列边界，避免浮点平方根反解在大下标处舍入错列。
2. 由列首反推出行，UPPER 取 `i=p-base(j)`，LOWER 取 `i=j+p-base(j)`。列改变才更新该线程缓存的列因子。若该列对应的两个向量分量 `x[j]`、`y[j]` 同为复零，跳过该列乘加，以免无关行上的 Inf 参与零乘；对角元素仍写虚部零。
3. 活跃列按第 1.2.2.2 节的两项乘积更新。每个复乘 `(a+bi)(c+di)` 用 FLOAT32 的 `ac-bd` 与 `ad+bc` 展开，保留第二项共轭和对角实部的加法次序。非对角先将旧值与第一项相加，再加第二项。对角仅读取旧实部，写回更新实部和字面值 `0.0f`。不使用半精度中间量，也不将含非有限值的表达式重写成 `2·real(...)`。
4. 以 p 为单位唯一写回，线程间没有归约、原子加或共享 scratch。kernel 内无跨核同步点；同流后继任务按 stream 顺序消费结果。

#### 3.2.2.2 Ascend C 实现流程图

```mermaid
flowchart TD
    A["aclblasChpr2"] --> B["依序检查 handle 与 n"]
    B -->|错误或空阶数| R["返回相应状态"]
    B -->|正阶数| C["检查 alpha 指针、uplo、步长、x、y、ap 指针"]
    C -->|非法| R
    C -->|合法| D{"Host α 为零？"}
    D -->|是| R
    D -->|否| E["检查跨度，查询核数，计算 packed 切分"]
    E -->|失败| R
    E -->|成功| F["按值传 tiling，在 handle 的 stream 启动 AIV"]
    F --> H["Host 返回 SUCCESS"]
    F --> G["各核截断区间，按 uplo 选择 SIMT 函数"]
    G --> I{"lane 有有效 p？"}
    I -->|否| Z["线程结束"]
    I -->|是| J["定位列和行，换列时刷新列因子"]
    J --> K{"列操作数同时为零？"}
    K -->|是| L["仅在对角写零虚部"]
    K -->|否| M["普通元素两次复乘加，对角更新实部并清零虚部"]
    L --> N["p 增加线程组宽度"]
    M --> N
    N --> I
```

#### 3.2.2.3 与标杆流程的差异及原因

Netlib 按列单遍扫描，共享一对列因子；设备 kernel 将连续输出分到各核和 lane，允许多个线程独立暂存同列因子，换取无写冲突的并行更新。Netlib 的参数错误经 XERBLA 返回，Host 使用任务规定的状态码与空阶数优先级。两条流程均保留零列分支和实对角，浮点融合及舍入差异按第 5.1 节逐分量判断。性能诊断时，小 n 关注单核有效 lane 数，大 n 分别对比 packed 写带宽和列定位开销，一般步长另看 x/y 有效读取带宽。候选分核可将 Q 个线程组按商与余数分给 B 核，减少固定 S 使部分尾核为空的情形；其效果需在相同输入和 stream 设置下实测。

## 3.3 支持硬件

| 验收设备 | 软件 | 执行资源 |
| --- | --- | --- |
| Ascend 950PR（Atlas 950PR） | CANN 9.1.0 | arch35，AIV-only SIMT kernel，运行时查询 AIV 核数 |

固定版本的产品支持表还列有其他产品。本任务的环境、性能门槛及报告均针对 950PR。[spr2 产品支持表](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/blas/spr2/README.md)

## 3.4 算子约束限制

仅支持 ND 一维复数存储，x/y 的逻辑长度由运行时 n 指定。除 incx/incy 外没有其他非连续视图描述，无输入广播、指针数组、element-stride 批间偏移或额外动态 shape 编译要求。Host α 须可读，Device 标量模式超出本任务。ap 是唯一的原地输入输出。x 和 y 可以作为对同一只读存储的引用，须各自满足跨度。任务书未定义 ap 与输入重叠时的快照语义；设计要求实际写区间与仍需读取的 x/y 元素不重叠，避免覆盖其他线程的输入。接口不返回视图，也不承诺检测别名或跨实现逐位确定性。

# 四、特性交叉分析

| 组合 | 设计行为与验证观察点 |
| --- | --- |
| n=0 × 非法 uplo、INT_MIN 或空指针 | 有效 handle 下成功，不构造 Device 地址；另测空 handle × n=0，句柄错误优先 |
| 零 α × 空 x/y/ap 或零步长 | 正阶数先报 INVALID_VALUE；指针及属性皆合法时比较 ap 的原始字节，含对角污染值 |
| 负步长 × 上下三角 × 非对齐尾部 | 从物理基址推导逻辑 x/y，输入间隙设哨兵；比对整个 ap 并检查首尾保护区和输入均未被改写 |
| 零列 × Inf/NaN × 对角 | 零列非对角保留原位，对角保留实部并清零虚部；活跃列只忽略旧对角虚部，其他非有限分量按第 5.1 节判定 |
| 同一 ap 多次更新 × 多流 | 单流按提交顺序生效；跨流对同一输出显式排序。精度试验和性能重放分别准备初始 ap，避免把重复更新当作单次 golden |

# 五、可维可测分析

## 5.1 精度标准与性能标准

**附件覆盖。** 以 CSV 数据行计数，`chpr2_test.csv` 有 1,200 个唯一 case_name。其中 1,000 条精度及边界用例由 L0 4、SQ 46、AB 16、INC 72、FL 18、CV 16、ED 28、EX 800 组成，另有 PF 200 条。INC 对两种 uplo 各覆盖 incx、incy 在 ±1、±2、±3 中的全部 36 种配对。全部 1,200 条中 14 条预期 INVALID_VALUE，其他预期 SUCCESS。空 handle 没有 CSV 列，应另做接口单测。实施时同时覆盖 n=1、小质数、2 的幂及其邻值、极端步长的字节跨度、对角虚部污染和保护区。

**输入与精度。** 用同一 seed 及初始 ap 的独立副本执行设备端和 CBLAS 单次更新。对 α、x、y、ap 的随机实虚分量按任务书独立采样，均匀分布 [-5,5] 与正态分布各占 50%，正态的 μ 在 [-5,5]，σ 在 [0.1,2]；保留全零、交替、极值、Inf、NaN、特殊 α 专项。附件生成器的 `--dist mixed` 仍产生均匀填充标记，固定标量池也不能证明随机标量比例。应在 GTest 实际填充和记录分布，另列额外用例。固定版本测试的 `Fill` 已交替取均匀和正态样本，并附加 `TC_EXTRA_` 场景。[arch35 GTest](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/test/spr2/chpr2/arch35/chpr2_test.cpp)

| 检查项 | 每个用例的验收条件 |
| --- | --- |
| 有限值匹配率 | 扫描全部 P 个复数，实、虚两组分开。令 e=abs(actual−golden)，两者均有限时按 e ≤ 2⁻¹³ + 2⁻¹³·abs(golden) 计为匹配。每组有限值 matched_ratio ≥ 0.99 |
| 有限值最大误差 | 每组另取最大绝对误差点，其误差须 ≤ max(0.01, 32·ULP(g_low))。g_low 为该点 FLOAT32 golden；保留最大误差、索引、golden 和 ULP |
| 非有限值 | 单列总数与通过数。双方 NaN、同号 Inf、NaN 与任一符号 Inf 配对均通过；异号 Inf、有限与非有限配对失败。要求全部通过。无有限点时报告分母为 0，仅判定特殊值及结构约束 |
| 对角及写保护 | 有效更新时逐个检查 actual 和 golden 对角虚部等于零，检查原始结果，不对输出事后清零。短路及参数失败检查 ap 保持，所有分支检查只读输入和保护区 |
| 工程诊断 | CSV 的 mere_threshold=0.00012207031、mare_multiplier=10.0 另外记录，任务判定仍需上面各项 |

最大误差上限采用任务书引用的固定版本标准。非有限值按任务书 §3.2 单列，固定 GTest 的 `CollectStats` 只认可双方 NaN 或同号 Inf，且其逐点上限统计与最大误差点判据不同。自验应保留分量原值并输出任务口径与工程口径的差异。`verify_accuracy.py` 只解析 GTest 行，超时或未解析到 case 时也可能返回零退出码，须逐名核对 1,000 条用例、返回码和各分量明细。[生态混合容差标准](https://gitcode.com/cann/opbase/blob/28a1ce52ae856353589841226a0002af73314a6b/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) · [固定版本测试统计](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/test/spr2/chpr2/arch35/chpr2_test.cpp)

**性能。** `gpu_baseline.csv` 有 200 个基线 ID，逐行与 200 个 PF 用例的 uplo、n、incx、incy 一致，均为双单位步长、α=(1,0)，n 从 1 到 4096。四元组只有 198 种，UPPER/512 与 LOWER/4096 各重复一次，对应基线数值相同。按 PF 行与基线 ID 一一保留，避免去重漏测。非单位步长有精度覆盖，可扩展性能观测；附件未给这部分 H100 时间。判定为每条 `Avg_NPU_us ≤ 2500·gpu_ms`，等价于相同单位下 GPU 耗时/NPU 耗时 ≥ 0.4。附件首四行给出的换算示例如下，表中上限均为推导值。

| 基线 ID | uplo | n | H100 基线（ms） | NPU 平均耗时上限（μs） |
| --- | --- | ---: | ---: | ---: |
| chpr2-base-000 | UPPER | 512 | 0.013540 | 33.8500 |
| chpr2-base-001 | UPPER | 1024 | 0.033915 | 84.7875 |
| chpr2-base-002 | LOWER | 2048 | 0.099118 | 247.7950 |
| chpr2-base-003 | LOWER | 4096 | 0.592301 | 1480.7525 |

任务书 §3.3 指定 msprof op 预热 5 次后连续 10 次有效样本，§7 要求预热 5 次后有效样本 >10，附件 README 要求 >50。每条 PF 拟预热 5 次后采集至少 51 个有效样本，同时报告预先指定的前 10 次和全体有效样本算术均值，两个窗口分别对同一门槛判定。按 case_name 和实际 Chpr2 kernel 匹配 `OpBasicInfo.csv` 的 `Task Duration(us)`，逐次核对调用状态和 stream 完成；记录异常原因与数量，异常样本剔除并补采，首个连续 10 次有效窗口内发生异常则重新采该窗口。保存原始样本，准备数据与恢复 ap 在 kernel 计时之外。

附件 `verify_performance.py` 实际读取 GTest 整数毫秒，涵盖 Host 与比较开销，且 NO_REF 可能随成功退出码出现。验收需全部 200 个 PF 的设备耗时与非空基线，缺采或无参考列为待测。生成器会输出空基线占位，复现时应保留归档中的已回填数据。README 的 512 MiB 是生成器对主机侧操作数的筛选预算；任务书 §3.4 没有单列设备内存验收阈值。

## 5.2 兼容性分析

保持 `include/cann_ops_blas.h` 的公共 ABI、Host 标量模式和产品分目录，arch35 的内部线程数、列映射和分核方式可单独调整。兼容性回归应覆盖第 2.3.2 节返回顺序、两种 packed 排列、正负步长、短路的逐字节保持和同流有序更新。交付自验材料时应记录环境与源码提交、可复现步骤、完整 CSV 与额外用例清单、返回码、实虚分量统计及截图、每条 PF 的采样日志及判据；产品表和测试目录与任务书 §4、§5 对齐。本设计给出验收方法，实机精度和耗时留待该环境验证。
