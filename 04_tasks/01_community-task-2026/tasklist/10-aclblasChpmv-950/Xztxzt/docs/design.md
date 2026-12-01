# 一、需求背景

## 1.1 需求来源

10 月社区任务要求在 Atlas 950PR、CANN 9.1.0 上支持 `aclblasChpmv`。调用方只保存 Hermitian 方阵的一个三角，算子直接用这段压缩数据计算复数矩阵向量积，原地更新向量 y。接口语义对标 cuBLAS，精度标杆为 Netlib BLAS 3.10.0，性能标杆为附件中的 H100 数据。[任务详情][task]、[正式任务书与测试附件][package]

## 1.2 背景介绍

### 1.2.1 aclblasChpmv 实现优化

任务书 §2.3 描述的是共享头文件尚无声明时的开发要求。核对 ops-blas 提交 `92a674c7de12f754dd1da905c667f79c7567ec91`，共享声明、arch35 的 host、kernel 和测试工程均已存在。本设计沿用这个入口及计算路径，拟对齐任务书的校验顺序、错误码和验收记录。BLAS 由 handle 绑定的 stream 直接启动 kernel，模板中的 TBE 实现、算子信息库与 ACLNN 两阶段接口在这里均不适用。[共享声明][api]、[arch35 host][host]、[arch35 kernel][kernel]、[现有接口测试][test]

### 1.2.2 标杆算子现状分析

#### 1.2.2.1 标杆支持的数据类型与格式

| 对象 | 本任务对标范围 | 存储与访问 |
| --- | --- | --- |
| A | complex64 Hermitian 方阵，阶数 n | 设备一维 AP，列主序、无间隙打包指定三角，共 P = n(n+1)/2 个复数 |
| x、y | 各 n 个 complex64 逻辑元素 | 物理步长独立，以复数元素计，可正可负。x 只读，y 原地更新 |
| alpha、beta | 各一个 complex64 标量 | 两个 FP32 分量，按本任务从主机内存取值 |
| uplo、n、incx、incy | 上/下三角枚举，三个整数 | 单次调用描述一个矩阵及两条向量 |

cuBLAS 的 `cublasChpmv` 给出 packed 下标及复数运算语义。性能取该算子的 H100 基线；下面的算法流程取自可核验的 Netlib 源码。[CUDA 12.4 cuBLAS HPMV][cublas]、[Netlib CHPMV 3.10.0][netlib]

#### 1.2.2.2 标杆实现描述

Netlib 先校验 uplo、n、incx、incy，再对空矩阵或 alpha 为零且 beta 为一直接返回。按步长确定起点，将逻辑 y 缩放为 beta·y。beta 为零时直接写零，为一时保留原值。若 alpha 为零，到此结束。

随后逐列顺读 AP。列 j 的非对角元素 a 同时贡献给两个输出：给行 i 加上 `(alpha*x[j])*a`，并向列 j 的局部和 s 累加 `conj(a)*x[i]`。上三角按 i 从 0 到 j−1 扫描，最后将对角实数项和 alpha·s 加入 y[j]。下三角先累加对角实数项，扫描 j+1 至 n−1，再加 alpha·s。单位步长直接索引，其他步长沿各自向量移动。这样一个非对角存储元素只需取一次。[Netlib 列循环][netlib]

#### 1.2.2.3 标杆实现流程图

```mermaid
flowchart TD
    A["Netlib CHPMV 检查 uplo、n 和两个步长"] --> B{"参数合法？"}
    B -->|否| E["调用 XERBLA 后返回"]
    B -->|是| C{"n 为零或 alpha 为零且 beta 为一？"}
    C -->|是| Z["返回"]
    C -->|否| D["计算带符号步长的起点，按 beta 初始化 y"]
    D --> F{"alpha 为零？"}
    F -->|是| Z
    F -->|否| G{"本次存储哪个三角？"}
    G -->|上| U["逐列更新对角上方各行，再合入对角实部项和共轭和"]
    G -->|下| L["逐列先加对角实部项，再更新下方各行并合入共轭和"]
    U --> Z
    L --> Z
```

# 二、需求分析

## 2.1 外部组件依赖

运行依赖 CANN 9.1.0 的 Ascend C 编译及运行时、AscendCL stream 和 Atlas 950PR。自验工程使用 CSV 驱动的 C++ GTest，按 `CblasColMajor` 调用 Netlib 3.10.0 的 `cblas_chpmv`。逐例计时依赖 msprof op；H100、驱动 550.54、CUDA 12.4 是附件 GPU 参考值的环境。调用 NPU 算子无需加载 GPU 库或 CPU golden。[任务书 §§3.1–3.5][package]

## 2.2 内部适配模块

| 固定提交的模块 | 职责及设计处理 |
| --- | --- |
| `include/cann_ops_blas.h`、`include/cann_ops_blas_common.h` | 复用公共 ABI、复数结构、枚举和状态码 |
| `blas/spmv/arch35/chpmv_host.cpp` | 校验、查询标量位置与平台资源、按值封装 tiling，拟修正两处状态行为 |
| `blas/spmv/arch35/chpmv_kernel.h`、`chpmv_kernel.cpp`、`chpmv_tiling_data.h` | 复用直调包装、行所有权和分策略数值路径 |
| `test/spmv/chpmv/arch35/` 及其父目录 | 复用 CSV 解析、输入生成、golden 和分量比对；将验收清单同任务包逐条对账 |

arch22 与 arch35 共用头文件；本设计仅针对 arch35。正式包 README 中“需新建复数工程”的描述早于该提交。[公共类型][types]、[实现目录][impl]、[测试目录][tests]

## 2.3 需求模块设计

### 2.3.1 Ascend C 算子原型

```cpp
aclblasStatus_t aclblasChpmv(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n,
    const aclblasComplex* alpha, const aclblasComplex* AP,
    const aclblasComplex* x, int incx,
    const aclblasComplex* beta, aclblasComplex* y, int incy);
```

`aclblasComplex` 的字段按 `float real, imag` 排列，一个元素占 8 字节。handle、枚举、整数及标量值由主机提供，AP、x、y 为设备地址，ND 表示其线性物理存储。n 为运行时阶数。没有转置选项和 leading dimension；单个矩阵的隐含共轭来自 Hermitian 性质。接口不含广播、batchCount、pointer-array 或批间 element-stride。[函数声明][api]、[类型定义][types]

### 2.3.2 Ascend C 算子相关约束

按任务书 §2.5，自上而下命中首条即处理。失败路径不下发计算，不修改 y。

| 顺序 | 条件 | 结果 |
| --- | --- | --- |
| 1 | n < 0，包括同时传入空 handle | `ACLBLAS_STATUS_INVALID_VALUE` |
| 2 | handle 为空，包括 n = 0 | `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| 3 | n = 0 且 handle 有效 | `ACLBLAS_STATUS_SUCCESS`，跳过剩余所有检查、解引用和启动 |
| 4 | uplo 非 `ACLBLAS_UPPER` / `ACLBLAS_LOWER`，或 incx / incy 为零 | `ACLBLAS_STATUS_INVALID_VALUE` |
| 5 | alpha、beta、AP、x、y 任一为空 | `ACLBLAS_STATUS_INVALID_VALUE`，包括 beta 为零却没有可写 y 的情形 |
| 6 | 其余有效形参 | 解引用前确认 alpha、beta 在主机侧；设备标量位置错误返回 `ACLBLAS_STATUS_INVALID_VALUE`。读取标量后处理退化分支或下发 |

现有 `ChpmvValidateInput` 先查 handle，且正 n 的非法 uplo 返回 `ACLBLAS_STATUS_INVALID_ENUM`。拟在 arch35 入口调整前两项的优先级，并对非法 uplo 返回任务约定的 `INVALID_VALUE`。现有架构测试中的 `ValidationOrder`、`InvalidUploBeforeOtherArguments` 和仓内 `TC_ED_191` 的期望须一并核对。正式附件的这条 CSV 已写明 `INVALID_VALUE`。[任务书与 CSV][package]、[host 校验][host]、[回归测试][test]

# 三、需求详细设计

## 3.1 调用方式

调用方创建 handle，通过 `aclblasSetStream` 绑定 stream，将主机标量地址与设备数组地址传给公共入口。host 在下发前复制两个标量值。固定提交通过 `chpmv_kernel_do` 在 `handle->stream` 上启动 AIV kernel，tiling 按值传入。平台对象无效、可用核数为零或启动失败时按 host 的错误路径返回。正常下发返回成功，调用方在读回 y 或释放设备缓冲前同步该 stream 并检查异步执行结果。[host 与启动包装][host]、[kernel 启动][kernel]

## 3.2 需求总体设计

对任一输出行 i，从逻辑矩阵取 `A(i,j)` 与逻辑 `x[j]` 形成贡献。令上三角列基址 `U(j)=j*(j+1)/2`、下三角列基址 `L(j)=j*(2*n-j+1)/2`，i、j 均从 0 开始。

| 条件 | UPPER 的 A(i,j) | LOWER 的 A(i,j) |
| --- | --- | --- |
| i < j | `AP[U(j)+i]` | `conj(AP[L(i)+j-i])` |
| i = j | `real(AP[U(j)+j])` | `real(AP[L(j)])` |
| i > j | `conj(AP[U(i)+j])` | `AP[L(j)+i-j]` |

对角项分别用实数乘 x 分量，对角虚部无需初始化。n > 0 时，对向量 v 的物理首址和复数步长 d，逻辑下标 k 的元素偏移为 `k*d`（d > 0）或 `(n-1-k)*(-int64(d))`（d < 0），跨度至少为 `1+(n-1)*abs(int64(d))`。例如 n=3、incx=−2 时依次取 x[4]、x[2]、x[0]。调用方传物理基址，不预移到末端。列基址、乘积和负步长求反先提升至 64 位；字节数乘 8 和末地址另做可表示性检查，避免在有限地址空间回绕。n=1 时任一非零 int 步长均只用偏移零，包括 `INT_MIN`。[压缩布局与步长约定][package]

### 3.2.1 host 侧设计

#### 3.2.1.1 分核策略

按输出行分配工作。每个行块遍历全部列，逻辑 y[i] 只有一个写者。固定提交查询可用 AIV 核数 C，并以 `min(C, ceil(n / rowsPerBlock))` 启动。小 n 使用单线程负责一行；中等 n 由 32 个线程协作一行，每 block 的 256 个线程负责 8 行；分块路径按 64 行计算一个块，各 block 以网格大小为间隔领取后续块。末块只写有效行。每行共有 n 个矩阵贡献，三角两侧的访存方向不同，行算术量基本一致。[host 分派][host]、[线程与 tile 参数][tiling]

#### 3.2.1.2 数据分块和内存优化策略

大矩阵沿列分块，工作区只容纳当前行列交叉块。令 R 为行块高、K 为非对角列块宽、S 为带填充的列间距。复用现有单缓冲预算如下；这些常量描述固定实现的内存布局。

| 核内区域 | 字节数 | 用途 |
| --- | --- | --- |
| 矩阵暂存 | 8·S·K | 以复数为单位按列存放，S=68 对应 64 个有效行和 4 个填充位置 |
| x 暂存 | 16·K+512 | 每列保存原始 x 和 alpha·x，并计入源码预留 |
| 行累加区 | 16·R | 每行保存输出和共轭侧部分和 |
| 入选条件 | 三项之和 + 64 KiB ≤ 查询到的单核 UB 容量 | 64 KiB 是该实现的调度余量 |

现有 R=64、K=256，显式 arena 为 144,896 字节，入选门槛为 210,432 字节。host 通过 `GetCoreMemSize` 取得 UB 容量。arena 在 kernel 内静态声明，替换 tile 时还须检查整个入口的编译资源占用，包括回退路径。AP 保持 packed，输出按元素直接写回，调用者额外 GM workspace 为 0 字节；UB 随核内执行复用，调用间不保存数据。[预算常量][tiling]、[资源查询][host]、[UB 声明][kernel]

#### 3.2.1.3 tilingKey 规划策略

直调通过 `ChpmvTilingData.strategy` 和 uplo 选择内部路径。固定提交在 n≥512、alpha 非零且 UB 达到门槛时使用策略 2（SIMT 整理数据、SIMD 跨行计算）；余下 n≥16 使用策略 1（线程组有序累加），n<16 使用策略 0（逐行有序累加）。tiling 同时携带 n、uplo、线程数、两个已扩宽的步长及两个复数标量。校验后 alpha=0、beta=1 可在 host 返回，其他 alpha=0 情况只缩放或清零 y。阈值是待 950PR 用例复核的实现选择。[策略判定][host]、[tiling 结构][tiling]

### 3.2.2 kernel 侧设计

#### 3.2.2.1 kernel 实现描述

每个输出行先取 beta 对应的初值：beta=0 直接置零，beta=1 直接采用旧值，其他情况采用复数乘法。alpha=0 时以此值结束，n>0 的指针校验仍生效。一般路径按列递增，将存储侧的 `(alpha*x[j])*a` 加到输出，将镜像侧的 `conj(a)*x[j]` 加到单独的复数累加器，按上、下三角各自的顺序与对角项及 alpha 合并。复数乘法分别计算四个 FP32 乘积，再求实部差与虚部和；保持参考的加法次序，减少长向量相消及重排造成的误差。任务按混合容差验收，不要求逐位复现。

分块路径将横跨对角边界的列块截断。非对角块由 SIMT 按 packed 方向取数、必要时将虚部变号，再写入按列组织的 UB；SIMD 逐列广播 x 或 alpha·x，在不同行上并行累加。对角块由线程组拆为左侧、实对角、右侧，单独加载对角 FP32 实部，避免未定义虚部或零乘无穷污染。各线程按真实尾长读写；补齐的 UB 槽不对应 GM 元素。生产、消费和复用暂存区之间沿用 Vector 流水屏障与 UB 可见性屏障，写回完成后再初始化下一个行块。核间无部分和交换或原子写回。[有序、分块及同步实现][kernel]

#### 3.2.2.2 Ascend C 实现流程图

```mermaid
flowchart TD
    A["共享 host 入口，依次检查负 n 与空 handle"] --> B{"通过？"}
    B -->|否| E["返回对应状态码"]
    B -->|是| N{"n 为零？"}
    N -->|是| S["成功返回"]
    N -->|否| V["检查 uplo、步长、五个指针和标量位置"]
    V --> Q{"参数有效？"}
    Q -->|否| E
    Q -->|是| F{"alpha 为零且 beta 为一？"}
    F -->|是| S
    F -->|否| H["按规模和 UB 选择策略，在绑定 stream 启动"]
    H -->|启动失败| E
    H -->|成功入队| S
    H -->|设备执行| I["领取输出行，按 beta 初始化，beta 为零跳过旧 y"]
    I --> J{"alpha 为零？"}
    J -->|是| W["按 incy 写回本核有效行"]
    J -->|否| K{"分块策略？"}
    K -->|否| L["线程或线程组逐行有序计算"]
    K -->|是| M["非对角块暂存后向量累加，对角块由线程组处理"]
    L --> W
    M --> W
```

#### 3.2.2.3 与标杆流程的差异及原因

Netlib 按存储列更新多个 y 元素，直接并行列循环会让多个核写同一行。本设计将行独占，非对角元素在两行中分别引用，换取无需跨核归约和全局临时矩阵。一般路径的 AP 逻辑读取量约为 `8*n*(n-1)+4*n` 字节（每个非对角存储值取两次、对角只取实部），实际 HBM 流量取决于缓存和事务粒度。x 可在一块内供多行复用。性能候选按小规模单核启动开销、中规模线程组利用率、大规模 packed 读取和 UB 屏障耗时分别对比；若调整列宽或尝试双缓冲，须重算相应暂存预算，保留分量精度、尾块保护并逐例实测收益。接口层另按任务书优先处理合法空矩阵，避免触碰空参数。[Netlib 源码][netlib]、[arch35 数据通路][kernel]

## 3.3 支持硬件

| 平台 | 工程路径 | 验收软件栈 |
| --- | --- | --- |
| Atlas 950PR（Ascend 950PR） | `blas/spmv/arch35/` | CANN 9.1.0，Ascend C AIV kernel 直调 |

## 3.4 算子约束限制

调用方负责提供可寻址且足长的 AP、x、y；裸指针不携带分配长度。任务定义的原地更新是 y 自身的输入输出复用。y 的写集合不得覆盖调用期间仍需读取的 AP 或 x；任务书未定义此类别名结果，本设计不承诺重叠输入的快照语义。写操作仅限 `y[offset(i)]`，保留步长空隙和相邻内存。接口仅支持由 incx、incy 表达的非连续访问。n=0 时无形状推断、缓冲分配或 kernel；alpha=0 时任务仅约定缩放结果，含 Inf/NaN 的 AP、x 用例按任务要求与该退化分支分开。

# 四、特性交叉分析

| 交叉场景 | 设计不变量 | 验证方法 |
| --- | --- | --- |
| UPPER/LOWER × 正负步长 | 同一 Hermitian 矩阵、同一逻辑 x 应给出同一逻辑 y | 两种 packed 表示使用共轭的非实数非对角项，独立翻转 x、y 的物理顺序 |
| 实对角 × 特殊值 | 对角只取实部，beta=0 只写输出 | 在对角虚部注入 NaN、±Inf，在旧 y 注入 NaN，与干净输入的 golden 分别比较 |
| 分核 × 尾块 × incy | 读写均限于有效元素，每个输出仅写一次 | 在 15/16、63/64/65、255/256/257、511/512/513 附近检查首尾保护区、y 空隙、AP/x 字节快照 |
| 异步 × 重复调用 | 同 stream 保序，不同 stream 的无别名调用各自持有参数 | 同流连续调用观察上次 y 对本次 beta 项的贡献；独立 handle/stream 使用独立缓冲，同步后读回 |
| 退化尺寸 × 非法参数 | 命中规定的首个检查，失败时 y 完整保留 | 同测空 handle 与负 n、空 handle 与零 n、有效 handle 与零 n 并叠加其余非法参数 |

# 五、可维可测分析

## 5.1 精度标准与性能标准

**用例清单。** `chpmv_test.csv` 含 1,200 条数据行。精度及状态类共 1,000 条，其中 L0 基础 4、SQ 尺寸 46、AB 标量 16、INC 步长 72、FL 填充 18、CV 中等尺寸 16、ED 边界 25、EX 扩展 803。包含两个 uplo 与 ±1、±2、±3 的步长组合、含负 n 和 n=0 的状态检查、正尺寸至 2048，以及零、一、纯虚和大标量。另有 200 条 PF 性能用例，n=1 至 8192，全部为 incx=incy=1、alpha=(1,0)、beta=(0,0)。任务书 §3.3 提及更多步长组合，附件 PF 仅含单位步长；非单位步长应补充计时，获得同条件 H100 参考后另列对比。附件 512 MiB 是生成器对 AP、x、y 合计的主机数据预算，任务书 §3.4 未设设备内存验收门槛。[任务包用例及指导][package]

**输入与状态。** 保留全部原始 ID 和种子，使用 17 列实际字段，空标量解析为 `null`、空设备指针为 `NULLPTR`。另在接口层注入 CSV 无法表达的空 handle。对正常随机输入，alpha、beta、AP、x、y 的实虚分量独立采样，均匀分布 [−5,5] 和正态分布各占一半，后者的 μ∈[−5,5]、σ∈[0.1,2]。附件生成器的 `--dist mixed` 仍输出均匀填充，标量主要取固定组合。验收时复用仓内正态及标量分布用例，逐类核对比例并补齐，分开记录特殊值、负向和随机组。正常 AP 对角虚部设零，另测对角虚部毒值。[附件生成器与 README][package]、[仓内参数生成][param]

**精度判据。** 对成功且 n>0 的用例，用同一物理输入副本执行 Netlib 3.10.0 `cblas_chpmv(CblasColMajor, …)`。按 incy 提取全部 n 个输出，实、虚部独立判定，二者均通过才算成功。

- 双方均有限时，逐点检验 `abs(actual-golden) ≤ 2⁻¹³ + 2⁻¹³·abs(golden)`。每个分量的有限点匹配率须 ≥0.99，最大绝对误差须 ≤`max(0.01, 32·ULP(g*))`；g* 为该分量最大绝对误差所在点的 FP32 golden。
- 一侧或两侧非有限时单独计数。同为 NaN、同号 Inf、NaN 与任一符号 Inf 配对通过；异号 Inf 或仅一方有限失败。全部非有限点均须通过。无有限点时记录分母为零，单独给出特殊值判定；合法空输出只核对状态和无访存行为。
- CSV 的 `mere_threshold=0.00012207031`、`mare_multiplier=10.0` 属框架相对误差配置，另行记录，不能替代混合容差。核对每条 case 的实际分量统计、错误位置和状态；`verify_accuracy.py` 仅解析 GTest 输出，超时或未解析出用例也可能得到零失败。须同时检查进程、完整用例集合和逐例记录。[精度标准固定版本][precision]、[任务书 §§3.2、3.5][package]

**性能判据。** 在指定 950PR 栈，以 msprof op 的 `Task Duration(us)` 计时。逐个 PF 用例独立采样，只计成功下发且同步执行成功的样本。§3.3 要求预热 5 次后连续 10 次有效样本的算术平均，§7.4 要求有效样本 >10，附件 README 及性能脚本说明要求 >50。设计采用预热 5 次后记录至少 51 次连续有效耗时，同时报告前 10 次及全部样本的均值，两种均值均逐例核对上限。记录异常样本及原因，重采连续窗口。每例上限为 `2.5 × 1000 × gpu_ms` 微秒，即 H100 时间与 NPU 时间之比 ≥0.4。以下为附件前五行换算的上限。

| uplo | n | H100 基线（ms） | NPU 单次平均上限（µs） |
| --- | ---: | ---: | ---: |
| UPPER | 512 | 0.031209 | 78.0225 |
| LOWER | 1024 | 0.059440 | 148.6000 |
| UPPER | 2048 | 0.121020 | 302.5500 |
| LOWER | 4096 | 0.503773 | 1259.4325 |
| UPPER | 8192 | 1.161690 | 2904.2250 |

`gpu_baseline.csv` 的 200 行均已给出正的 gpu_ms。生成器会输出空占位，验收应保留原始附件。按 PF 顺序逐条绑定 case_name 和基线 id，再复核 (uplo,n,incx,incy)；200 行仅有 197 个不同参数键，UPPER/512、UPPER/3608、LOWER/4631 各出现两次。两次均须留证。`verify_performance.py` 按参数键建字典，取 GTest 的整数毫秒（含主机准备、golden 与比对），甚至可能将失败或零毫秒记为 NO_REF。验收从 profiler 原始记录独立计算，漏例、缺参考、失败和 NO_REF 均不得计为达标。逐例报告参数、H100 参考、有效样本、平均值、倍率及截图。[附件性能脚本与 H100 数据][package]

## 5.2 兼容性分析

所有产品线继续使用同一声明；arch35 拟调整的两个错误行为对依赖原返回码的调用方可见，评审时需列出旧值、目标值和相关测试。仓内与任务包的 1,200 行 CSV 逐字段比较，唯一差异为 `TC_ED_191.expect_result`。以原始任务包作为验收清单，并单列既有回归用例，避免用仓内期望掩盖差异。arch35 测试应输出只读区、保护区、步长空隙及同步后的验证结果。后续验收交付件包括可复现步骤、测试代码与用例、含分量精度及性能截图的自测报告、日志、实现提交与算子目录、注明 950PR 支持情况的 README。本设计提供方案及参考基线，实测结果待实现验收阶段采集。[仓内 arch35 测试][test]、[任务书 §§4–5][package]

[task]: https://www.hiascend.com/activities/task-center/details/98f093461b0747fb93b3f2c3f2d1d8dd
[package]: https://www.hiascend.com/p/resource/202610/ea8bca1cb2c54a19b446566b3188356a.zip
[api]: https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/include/cann_ops_blas.h
[types]: https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/include/cann_ops_blas_common.h
[impl]: https://gitcode.com/cann/ops-blas/tree/92a674c7de12f754dd1da905c667f79c7567ec91/blas/spmv/arch35
[host]: https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/blas/spmv/arch35/chpmv_host.cpp
[kernel]: https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/blas/spmv/arch35/chpmv_kernel.cpp
[tiling]: https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/blas/spmv/arch35/chpmv_tiling_data.h
[tests]: https://gitcode.com/cann/ops-blas/tree/92a674c7de12f754dd1da905c667f79c7567ec91/test/spmv/chpmv
[test]: https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/test/spmv/chpmv/arch35/chpmv_test.cpp
[param]: https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/test/spmv/chpmv/chpmv_param.h
[netlib]: https://github.com/Reference-LAPACK/lapack/blob/aa631b4b4bd13f6ae2dbab9ae9da209e1e05b0fc/BLAS/SRC/chpmv.f
[cublas]: https://docs.nvidia.com/cuda/archive/12.4.0/cublas/index.html#cublas-t-hpmv
[precision]: https://gitcode.com/cann/opbase/blob/28a1ce52ae856353589841226a0002af73314a6b/docs/zh/ops_precision_standard/mixed_tolerance_standard.md
