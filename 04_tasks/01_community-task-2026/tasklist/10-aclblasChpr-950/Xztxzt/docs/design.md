# 一、需求背景

## 1.1 需求来源

10 月社区任务要求在 Ascend 950PR 上实现 BLAS Level 2 接口 `aclblasChpr`。调用方以一段连续内存保存 Hermitian 矩阵的一个三角，只需更新这段内存即可完成一次秩 1 更新。功能对齐 cuBLAS，精度由 Netlib BLAS 3.10.0 的 CBLAS 接口给出参考值，性能按附件 H100 基线逐例判定。[任务详情](https://www.hiascend.com/activities/task-center/details/f783b3800ad744ef8af7f50ba237de04) · [正式任务书及测试附件](https://www.hiascend.com/p/resource/202610/7c5e3abfe8fa4e80bd5a1a6095999801.zip)

## 1.2 背景介绍

### 1.2.1 aclblasChpr 算子实现优化

任务书发布时要求补齐 `blas/hpr/arch35/`。在本文核对的 ops-blas 提交 `dac88a5db29e0c5d5ee1271ccb0c05fb52fa083c`，arch22、arch35 已共用公开声明，arch35 已有 Host 校验、SIMT kernel 和测试。本文以该实现为起点，给出任务书所需的校验优先级、资源边界与验收设计。模板中 TBE 实现、算子信息库和 ACLNN 适配项在此对应 BLAS 头文件、Host 入口与直调 kernel。[公共声明](https://gitcode.com/cann/ops-blas/blob/dac88a5db29e0c5d5ee1271ccb0c05fb52fa083c/include/cann_ops_blas.h) · [arch22 Host](https://gitcode.com/cann/ops-blas/blob/dac88a5db29e0c5d5ee1271ccb0c05fb52fa083c/blas/hpr/arch22/chpr_host.cpp) · [arch35 Host](https://gitcode.com/cann/ops-blas/blob/dac88a5db29e0c5d5ee1271ccb0c05fb52fa083c/blas/hpr/arch35/chpr_host.cpp)

### 1.2.2 标杆算子现状分析

#### 1.2.2.1 标杆算子支持的数据类型和数据格式

`cublasChpr` 接受单精度实数系数及单精度复数向量和矩阵，更新 `A ← A + αxxᴴ`。每个复数含两个 FP32 分量。向量元素可有间隔，矩阵按列紧凑打包；UPPER 和 LOWER 对同一个矩阵给出不同的物理序列。任务采用 Host 标量。双精度复数 HPR 属于另一接口。[cuBLAS 12.4 HPR](https://docs.nvidia.com/cuda/archive/12.4.0/cublas/index.html#cublas-t-hpr)

#### 1.2.2.2 标杆算子实现描述

数值流程取自可核验的 Netlib `CHPR`。它先依次检查 UPLO、N、INCX，非法时调用 XERBLA，合法时检查零阶或零系数。随后按步长确定 x 的逻辑首元素。每列 j 若 x[j] 为复零，保留该列数据，仅将对角虚部清零；否则形成 `t = α·conj(x[j])`，对列中非对角位置累加 `x[i]·t`，对角只累加乘积的实部。上三角先处理非对角再处理对角，下三角顺序相反。列游标分别前进 j+1 或 n−j 个元素（以下 j 从 0 起）。这一分支在其他 x 元素或 α 非有限时也有意义。[Netlib 3.10.0 参考实现](https://github.com/Reference-LAPACK/lapack/blob/aa631b4b4bd13f6ae2dbab9ae9da209e1e05b0fc/BLAS/SRC/chpr.f)

#### 1.2.2.3 标杆算子实现流程图

```mermaid
flowchart TD
    A["检查 UPLO、N、INCX"] --> B{"参数合法"}
    B -->|否| E["XERBLA 后返回"]
    B -->|是| C{"零阶或零系数"}
    C -->|是| R["返回"]
    C -->|否| D["确定 x 首地址、列方向及 packed 游标"]
    D --> J{"还有下一列"}
    J -->|否| R
    J -->|是| Z{"当前列的 x 分量为复零"}
    Z -->|是| Q["仅将对角虚部置零"]
    Z -->|否| T["形成实系数乘共轭列因子"]
    T --> U{"上三角"}
    U -->|是| H["更新非对角段，再更新实对角并清零虚部"]
    U -->|否| L["更新实对角并清零虚部，再更新非对角段"]
    H --> N["推进 packed 游标与逻辑列"]
    L --> N
    Q --> N
    N --> J
```

# 二、需求分析

## 2.1 外部组件依赖

目标环境为 Ascend 950PR、CANN 9.1.0，依赖 Ascend C 编译链和 ACL Runtime 管理 Device 内存与 stream。测试工程以 C++ GTest 装配 CSV，在 CPU 上调用 `cblas_chpr(CblasColMajor, …)`。H100 只提供逐性能用例的比较时长，精度 golden 来自相同输入的 Netlib 计算。

## 2.2 内部适配模块

| 模块 | 固定版本已有职责 | 本设计涉及的工作 |
| --- | --- | --- |
| 公共头文件 | `include/cann_ops_blas.h` 声明接口，`include/cann_ops_blas_common.h` 定义状态、枚举与复数结构 | 共用声明和返回类型 |
| `blas/hpr/arch35/` | `chpr_host.cpp` 解析标量并取得核数，`chpr_tiling_data.h` 描述值传参数，`chpr_kernel.cpp` 在指定 stream 发射 AIV kernel | 核对 Host 边界优先级，复用按列更新设计 |
| `test/hpr/chpr/` | `chpr_param.h` 读 CSV，`arch35/chpr_test.cpp` 计算 golden 并检查结果，`arch35/chpr_bench.cpp` 组织重复调用 | 按 case ID 关联附件基线，补齐冲突边界的验收记录 |

源码入口见 [公共类型](https://gitcode.com/cann/ops-blas/blob/dac88a5db29e0c5d5ee1271ccb0c05fb52fa083c/include/cann_ops_blas_common.h)、[tiling 结构](https://gitcode.com/cann/ops-blas/blob/dac88a5db29e0c5d5ee1271ccb0c05fb52fa083c/blas/hpr/arch35/chpr_tiling_data.h) 和 [arch35 测试](https://gitcode.com/cann/ops-blas/blob/dac88a5db29e0c5d5ee1271ccb0c05fb52fa083c/test/hpr/chpr/arch35/chpr_test.cpp)。

## 2.3 需求模块设计

### 2.3.1 Ascend C 算子原型

```cpp
aclblasStatus_t aclblasChpr(
    aclblasHandle_t handle, aclblasFillMode_t uplo, const int n,
    const float* alpha, const aclblasComplex* x, const int incx,
    aclblasComplex* ap);
```

| 参数 | 类型与位置 | 语义 |
| --- | --- | --- |
| handle | Host，`aclblasHandle_t` | 携带绑定的 stream |
| uplo | Host，`aclblasFillMode_t` | `ACLBLAS_UPPER`（121）或 `ACLBLAS_LOWER`（122） |
| n | Host，int | 运行时矩阵阶数、x 逻辑长度 |
| alpha | Host，指向单个 FP32 实数的只读指针 | 支持 FLOAT32 值域，含有符号零、Inf、NaN |
| x | Device，`const aclblasComplex*` | ND 一维，只读，实、虚两个 float 顺序交错，每元素 8 B |
| incx | Host，int | 相邻逻辑向量元素的有符号距离，单位为复数元素 |
| ap | Device，`aclblasComplex*` | ND 一维，先读旧值，在同一地址写入更新后的 packed 三角 |

参数顺序与 `cublasChpr` 一一对应，也与实数 `aclblasSspr` 对应。Chpr 的 x 和 ap 为复数，形成外积时第二个向量须取共轭。uplo 选择物理三角，接口无转置位、lda、批数、批指针数组或批间 element-stride，不涉及广播。任务书第 406–408 行的声明在固定提交中位于第 532–534 行，按值 int 的顶层 const 不改变函数类型。

### 2.3.2 Ascend C 算子相关约束

按任务书 §2.1、§2.5，从上到下命中即结束。所有短路路径均保持 ap 原字节，包括旧对角虚部。

| 次序 | 条件 | 行为 |
| --- | --- | --- |
| 1 | n < 0 | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 2 | n = 0 | 返回 `ACLBLAS_STATUS_SUCCESS`，跳过其余校验及所有数据访问 |
| 3 | uplo 非法，其次 incx 为 0 或 INT_MIN | 返回 `ACLBLAS_STATUS_INVALID_VALUE`，在取步长绝对值前拦截 |
| 4 | 依次检查 alpha、x、ap，其中有空指针 | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 5 | handle 为空 | 返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| 6 | 读取合法标量后 α 为 +0 或 −0 | 返回 `ACLBLAS_STATUS_SUCCESS`，无 kernel 发射 |
| 7 | 其余合法调用 | 绑定 stream 上发射，查询到零可用核或发射失败返回 `ACLBLAS_STATUS_EXECUTION_FAILED` |

§2.4 单参数表给出的空 handle 错误与 §2.1 的零阶无条件成功应按组合入参区分。上述次序采用任务书要求；固定版本 Host 及其组合参数单测实际以 handle 判空为先。由此 `handle=null, n=0` 在两者中分别得到 SUCCESS、HANDLE_IS_NULLPTR，`handle=null, n=-1` 分别得到 INVALID_VALUE、HANDLE_IS_NULLPTR。实现阶段须显式核对这项可观察的兼容性差异。

# 三、需求详细设计

## 3.1 调用方式

调用方创建 handle，使用 `aclblasSetStream` 绑定执行流，准备 Device 上的 x、初始 ap 和 Host 上的实数 α，再调用 `aclblasChpr`。Host 在返回前取到标量值，tiling 按值随 kernel 启动传递。常规成功返回表示已下发，读回 ap、复用或释放缓冲区前须确认流完成并检查同步状态。连续更新同一 ap 在同一 stream 排序；跨 stream 共用可写区须由调用方建立依赖。输入 x 可由多个调用并发只读。

## 3.2 需求总体设计

令 `P=n(n+1)/2`。下表给出 0 基、以复数为单位的地址。以物理分配起点作为 x 指针；负 incx 由实现一次定位逻辑首元素。

| 布局 | 列首 B(j) | 行区间与 packed 下标 p | 对角下标 |
| --- | --- | --- | --- |
| UPPER | `j(j+1)/2` | `0 ≤ i ≤ j`，`p=B(j)+i` | `B(j)+j` |
| LOWER | `j(2n−j+1)/2` | `j ≤ i < n`，`p=B(j)+(i−j)` | `B(j)` |

对于 `0 ≤ k < n`，正步长的 `q(k)=k·incx`，负步长的 `q(k)=(n−1−k)·abs(incx)`。n>0 时 x 至少有 `S=1+(n−1)·abs(incx)` 个元素。实虚分量分别在 `2p, 2p+1` 或 `2q, 2q+1` 个 float 处。计算列基、步长乘积前先提升至 64 位，计算字节数前检查 `S,P ≤ SIZE_MAX/8`，构造地址时检查基址加最大字节偏移可表示。裸指针无法提供分配长度，调用方负责实际容量。尺寸校验用的算术应避开在 32 位执行 `n+1` 或对 INT_MIN 取负。

例如 n=2、incx=−2，x 物理序列为 `[2−i, 填充, 1+i]`，α=1、初始 ap 为零。逻辑向量为 `[1+i, 2−i]`。UPPER 输出 `[2, 1+3i, 5]`，LOWER 输出 `[2, 1−3i, 5]`。这个例子能同时检出忘记共轭、重复反向定位和三角选择错误。

### 3.2.1 Host 侧设计

#### 3.2.1.1 分核策略

沿用 arch35 的列所有权分配。查询可用 AIV 数 C，取 `B=min(C,ceil(n/4))` 个 block。每 block 128 个线程，按 32 个 lane 分成四组。块 b 内组 g 从 `j=4b+g` 开始，以 `4B` 为步长循环取列。每列只归一个组；各 lane 从该列起始行加 lane 号起步，每次加 32。相邻 lane 访问相邻 packed 元素，尾端由行界限保护。列长度随 j 变化，循环分列可分散长列；当列数接近单轮覆盖上限时仍可能有核间负载差异。

#### 3.2.1.2 数据分块和内存优化策略

基线以列内连续的至多 32 项为一轮，ap 在 GM 就地更新，x 为各列复用。固定实现声明 `2×4096` 个 float 的块内 UB 缓存，n≤4096 时整块协作装入逻辑 x，实际读写缓存 `8n` B，声明占 32 KiB；n>4096 时直接从 GM 访问。这里的 4096 是实现分界。每个块的缓存彼此独立，负步长也按逻辑顺序收集，填充不进入计算。[arch35 kernel](https://gitcode.com/cann/ops-blas/blob/dac88a5db29e0c5d5ee1271ccb0c05fb52fa083c/blas/hpr/arch35/chpr_kernel.cpp)

设计预算令 U 为该配置可用的每块 UB 字节数，R 为编译资源报告中的其他 UB 占用及保留量，A 为所需对齐。缓存变体须满足 `alignUp(8×4096,A)+R ≤ U`；直接读取变体须核对编译资源报告，避免把源码中未使用的数组当作已释放容量。预算不足时选不声明缓存的专用变体。无 ap 双缓冲、无全局临时矩阵，调用方 workspace 为 0 B。缓存仅在各块执行期间存活，tiling 无跨调用状态。

#### 3.2.1.3 tilingKey 规划策略

沿用 `ChprTilingData` 的 n、useCoreNum、uplo、alpha、incx，调度核数即 useCoreNum。kernel 根据 uplo 与 x 是否可缓存选择四个 SIMT 模板实例，各组复用有符号 incx 映射，无需面向图引擎注册 tilingKey。两个 no-op 在 Host 完成。可评估小 n 减少启动开销、对单位步长简化寻址以及按长短列配对分核三个候选；以短向量耗时、跨 4096 分界的 x 读取量和每核实际更新项数分别判断收益。对一般非零列，ap 的逻辑流量约为 16P B（一次读和一次写，对角少读虚部），全 x 缓存额外产生约 `8 × n × B` 字节的 GM 读取，其中 B 为 block 数。小 n 可比较单块与当前配置，大 n 可观察 ap 吞吐与核间尾差，分别记录同输入的 Task Duration；完整 PF 集合仍需逐例达标。

### 3.2.2 Kernel 侧设计

#### 3.2.2.1 Kernel 侧实现描述

缓存分支由所有线程先装载 x，再在统一控制流执行 `asc_syncthreads()`，之后才允许整组跳过无效列或零列。GM 直读分支按 q(k) 取数。设 x[j]=c+di，先计算 FP32 列因子 `tr=αc, ti=−αd`；x[i]=a+bi 时，实部增量为 `a·tr−b·ti`，虚部增量为 `a·ti+b·tr`。非对角分别加到旧实部、虚部，对角仅使用旧实部和实增量，直接存入 +0.0f 为虚部。若 c 和 d 同为零，仅由一个 lane 清该列对角虚部，防止零列与无穷值相乘污染其余结果。

从读入到写回使用 FP32，不降为 FP16/BF16，不先计算平方和再乘 α，以保留参考运算的中间舍入和溢出行为。每个 packed 元素只有一个写者，无跨核归约、原子累加或核间屏障。逐项精度阈值允许浮点舍入差异；不会以调整对角 golden 或滤除失败元素来满足阈值。

#### 3.2.2.2 Ascend C 实现流程图

```mermaid
flowchart TD
    A["Host 按 2.3.2 依次检查"] --> V{"需要发射"}
    V -->|否| R["返回对应状态，保留 ap"]
    V -->|是| D["取核数并在 handle 的 stream 上提交"]
    D --> H["Host 检查发射状态"]
    D -->|已下发| K{"本块采用 x 缓存"}
    K -->|是| C["协作读 x 并执行块内屏障"]
    K -->|否| G["按需从 GM 取 x"]
    C --> J{"本组尚有负责的列"}
    G --> J
    J -->|否| F["本组结束"]
    J -->|是| Z{"列因子对应的 x 为复零"}
    Z -->|是| Q["单 lane 将对角虚部置零"]
    Z -->|否| P["按所选三角计算列首及 FP32 共轭因子"]
    P --> W["各 lane 循环更新有效行，对角只累加实部"]
    Q --> N["前进四倍块数列"]
    W --> N
    N --> J
```

#### 3.2.2.3 两种实现流程的差异及原因

Netlib 将整段 ap 顺序扫描一次，列基址和 x 下标可以递推。Ascend C 各组直接从 j 计算列首，组内 lane 分担不同行，故不要求列间按序执行。每个结果仍取同一旧元素、同一对逻辑 x 做一次更新。Netlib 的 Fortran 错误处理与 Host 状态码分开测试，尤其是 n=0 合并非法步长的优先级。cuBLAS 用作接口与性能标杆，上图的线程配置来自固定版本 Ascend C 源码。

## 3.3 支持硬件

| 验收设备 | 软件栈 | 计算与测量 |
| --- | --- | --- |
| Ascend 950PR（arch35） | CANN 9.1.0、ops-blas | AIV 上执行 SIMT kernel，msprof op 采集单算子 Task Duration |
| NVIDIA H100（附件性能参考） | 驱动 550.54、CUDA 12.4 | 采用附件中已填的 gpu_ms |

## 3.4 算子约束限制

仅支持单向量、单矩阵、实数 α 的 COMPLEX64 HPR。n 由每次调用提供，不涉及动态形状编译或返回视图。实际更新只涉及 ap 的前 P 项。调用期间调用方应保证 x 的有效读位置与 ap 写区不重叠，任务书未约定部分重叠或同址别名结果；过量分配的尾部及 x 的步长空洞均应保持原值。越界保护用首尾哨兵验证，不将分配长度、指针归属或别名推断为 BLAS 接口可检测的属性。

# 四、特性交叉分析

| 交叉场景 | 应观察的结果 | 核对方法 |
| --- | --- | --- |
| n=0 × 非法枚举、INT_MIN 或空指针 | 任务书语义下直接成功，无访问 | 使用空参数组合与哨兵，另测空 handle 的优先级 |
| α=±0 × 非法入参或特殊值 | 非法入参先报错；合法时保留整个 ap，包括对角的原始位模式 | 检查状态、原样回读及无发射 |
| 双三角 × 稀疏步长 × 复数共轭 | 只有存储的三角发生更新，对角虚部精确为零 | 独立生成逻辑向量，用含非零虚部的数据及反向步长逐项核对 |
| x[j]=0 × Inf/NaN | 有效更新时该列非对角保持旧值，对角仅清虚部 | 分别向 α、其他 x 元素及旧对角虚部注入特殊值 |
| 原地写 × 并发调用 | 同流多次更新按序串行，不同流和不同 ap 可独立推进 | 两个 handle 各自绑流，复用只读 x，同步后各自比对 |
| UB 缓存 × GM 直读 | 两侧采用相同地址和数值语义 | 取 n=4095、4096、4097，覆盖两种 uplo，对宽正负步长检查 x 空洞和 ap 边界 |

# 五、可维可测分析

## 5.1 精度标准与性能标准

**用例清单。** 附件 `test_cases/chpr_test.csv` 有 1200 个唯一 case_name（不含表头）。1000 个精度用例按前缀分为 L0 4、SQ 46、AB 16、INC 12、FL 12、CV 16、ED 25、EX 869；其中 11 个预期 INVALID_VALUE。覆盖正负尺寸边界、质数、2 的幂及其相邻尺寸、两种三角、±1/±2/±3 步长、零/交替/极值/Inf/NaN 填充及空指针。余下 200 个 PF 用例均为 incx=1、α=1，范围 n=1 至 4096。任务书所说“更多 uplo/incx 组合”在该 PF 表中只有 uplo 与规模变化，负步长在精度组验证。

**生成与复现。** C++ GTest 按 case_name、random_seed 复现，按 `x_fill/ap_fill` 填充，保留 `null`（标量）及 `NULLPTR`（张量）的字面语义。README 提及的裸列名问题在固定版 `chpr_param.h` 已兼容。附件 `gen_csv.py` 的 mixed 选项仍生成均匀填充，α 列为离散固定值。保留原 1200 行，另设随机验证组，使 α、x、ap 各覆盖 50% 均匀分布 [−5,5] 与 50% 正态分布（μ∈[−5,5]，σ∈[0.1,2]），复数两分量独立采样，正常输入将对角虚部置零。可复用上游 8+8 个固定种子分布用例，并独立验证标准对角输入和旧对角虚部为 NaN 的写保护边界。空 handle 无 CSV 字段，另以直接 API 组合测试。[参数解析](https://gitcode.com/cann/ops-blas/blob/dac88a5db29e0c5d5ee1271ccb0c05fb52fa083c/test/hpr/chpr/chpr_param.h)

**精度判定。** 为参考端和 Device 端分别复制同一份初始 ap，以原始 x 分配起点和原 incx 向 Netlib BLAS 3.10.0 的 `cblas_chpr` 传参。同步后对全部 P 项的实部、虚部分别统计，更新路径同时检查原始输出的对角虚部为零。空操作、失败、x（含空洞）和保护区按字节比对。状态码负测按 §2.3.2 的顺序给期望值，避免向 Netlib 传非法参数。

- 有限值以 `abs(actual−g) ≤ 2⁻¹³ + 2⁻¹³·abs(g)` 判单点。每个分量的有限值匹配率须 ≥0.99，最大绝对误差须 ≤`max(0.01,32·ULP(g*))`，其中 g* 为最大误差处的 FP32 golden。记录索引、误差、ULP 与阈值。上游测试另在每个有限点检查其局部硬上限，保留这项更严的检查。[固定版混合容差标准](https://gitcode.com/cann/opbase/blob/28a1ce52ae856353589841226a0002af73314a6b/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)
- 非有限值单列计数。按任务书 §3.2，双 NaN、同号 Inf、NaN 对任一符号 Inf 通过；异号 Inf、有限对非有限失败。非有限项全部须通过，均不进入有限值分母或最大误差；无有限项时记录有限计数为 0，按特殊值及结构约束判定。
- `mere_threshold=0.00012207031`、`mare_multiplier=10.0` 是 CSV 的 MERE/MARE 补充诊断列。附件 `verify_accuracy.py` 排除 TC_PF 并解析 GTest 文本，其退出码在无解析行时也可能为零。验收须核对完整 ID 集、预期状态、两分量指标与截图，列出缺失或失败的用例。

**性能判定。** `gpu_baseline.csv` 有 200 行 H100 数值，按附件 PF 行序绑定基线 id，并核对 (uplo,n,incx)。共有 193 个不同三元组，重复键的基线相同，须保留全部 200 个用例各自的样本。附件生成器重新生成的是空基线模板，验收使用任务包原表。统一换算 `Tgpu_us=1000·gpu_ms`，每个 case 须满足 `Tgpu_us/AvgNpu_us ≥ 0.4`。前四项可作单位与关联检查。

| 基线 id | uplo | n | H100 附件值（ms） | 950PR 平均时长上限（µs） |
| --- | --- | ---: | ---: | ---: |
| chpr-base-000 | UPPER | 512 | 0.011909 | 29.7725 |
| chpr-base-001 | LOWER | 1024 | 0.030999 | 77.4975 |
| chpr-base-002 | UPPER | 2048 | 0.096491 | 241.2275 |
| chpr-base-003 | LOWER | 4096 | 0.570764 | 1426.91 |

任务书 §3.3 指定预热 5 次、连续 10 次有效样本；§7 写有效采样 >10 次，附件 README 与性能脚本说明写 >50 次。为保留各自口径，计划每例统一预热 5 次后，连续记录至少 51 个成功的 msprof op Task Duration（µs），分别报告首 10 次和全组的算术平均、倍率，两组均按 0.4 判定。按 case、stream、kernel 及发射序号匹配，标明预热来源并只扣除一次；失败发射、同步错误和缺失时长记录原因并重采完整窗口。固定版 bench 已支持默认 5+51 次及逐例发射序号。[arch35 性能驱动](https://gitcode.com/cann/ops-blas/blob/dac88a5db29e0c5d5ee1271ccb0c05fb52fa083c/test/hpr/chpr/arch35/chpr_bench.cpp)

`verify_performance.py` 从 GTest 提取整例整数毫秒，包含 Host 准备、golden 及比对开销，缺记录或 0 ms 等情况可得到 NO_REF。验收以可追溯的设备侧逐次时长为准。§3.4 未设独立内存达标线，附件的 512 MiB 是生成器对输入规模的 Host 预算。复现材料应含软硬件版本、代码提交和目录、测试步骤与种子、状态与两分量精度截图、每个 PF 的原始 trace、基线 id、两组平均值和判定。表中上限为基线换算值，950PR 结果待实测。

## 5.2 兼容性分析

公开 ABI 和 arch22/arch35 的族目录均可复用。任务只要求 Host FP32 α；固定版本通过 `CheckPtrLocation` 识别位置，并为既有 Device α 调用保留按流回读的扩展。设计沿用该扩展，分别验证既有调用方行为与任务要求的 Host 路径。组合错误优先级是本设计与固定版本的明确差异，须以相同输入同时记录当前行为和任务书预期，再评审对既有调用方及测试断言的影响。接口文档、产品支持表及测试记录应注明 950PR、CANN 9.1.0 与实际验证的提交。
