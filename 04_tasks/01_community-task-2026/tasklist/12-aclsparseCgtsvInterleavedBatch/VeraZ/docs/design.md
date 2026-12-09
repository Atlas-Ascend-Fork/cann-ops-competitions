# 需求背景（required）

## 需求来源

昇腾社区「12月社区任务-aclsparseCgtsvInterleavedBatch算子开发（950）」要求在 ops-sparse 新增复数批量三对角求解接口，以 CUDA Toolkit 12.6.3 的 cuSPARSE 同名求解和工作区查询接口为对标，按任务书定义的尺寸范围、算法语义和交错布局交付。 [任务页面](https://www.hiascend.com/activities/task-center/details/b5a36659572745859a4bcdd5fd080a77) · [任务书及验收工程](https://www.hiascend.com/p/resource/202612/5526ea1009444c72b7d2039ed385f531.zip) · [cuSPARSE 12.6.3](https://docs.nvidia.com/cuda/archive/12.6.3/cusparse/index.html)

## 背景介绍

隐式网格更新、批量一维边值问题和物理求解模块常需对多组独立三对角方程求解。输入每一行的多个系统连续存放，设备可沿批维并行，并直接消费上游交错数据。Thomas、部分选主元 LU 和 QR 对应不同数值条件，调用方通过 `algo` 选择。工程上参考 ops-sparse 已有的实数交错求解目录组织和 `Cgtsv2` 的复数 ABI 校验模式，新接口按本任务的布局和算法约定实现。 [ops-sparse](https://gitcode.com/cann/ops-sparse)

# 需求分析（required）

## 需求描述

使用 Ascend C 在昇腾 950PR 和 950DT 执行 complex64 求解，在 handle 绑定的 stream 异步下发。调用前 `x` 保存右端项，调用后在同一地址保存解；`dl`、`d`、`du` 在调用前后逐字节一致。查询和执行使用同一套工作区布局。三种合法算法独立调度和验收，非法枚举在下发前拒绝。

## 需求拆解

1. 在公共头声明复数类型和两个 C 接口，接入构建、符号导出及架构分发。复用同库已有 handle、stream、地址跨度检查和状态码。
2. 交付按系统分块的 Thomas、部分选主元 LU 和 QR 内核，覆盖 `m=1/2/3`、单批和非整块尾批。最小 Kernel 在同一台 950PR 验证两个 FP32 分量的存取、Smith 除法、Thomas 递推和 QR 开方或 `hypot`，附独立 Golden 与日志。
3. 建立参数、防越界、重复调用、stream 和批次隔离的 UT/ST。对接任务包 ATK 固定 200、现场随机 800 和性能固定 203 条用例，分别记录各算法正确性、耗时、工作区和 HBM 峰值。

# 详细设计（required）

## 算子分析

### 数学公式

对系统 `j` 和行 `i`，以 `idx(i,j)=i*batchCount+j` 寻址。方程为 `dl[i,j]*X[i-1,j] + d[i,j]*X[i,j] + du[i,j]*X[i+1,j] = B[i,j]`。首行省略下对角项，末行省略上对角项。各系统的计算相互独立，三种算法均为每系统 O(m) 工作量。

### 支持数据类型

`aclsparseComplex64` 含 `float real` 和 `float imag`，`sizeof=8`，字段偏移为 0 和 4。它单独声明，保留现有 `aclsparseComplex_t` 的 `x/y` 成员。公共定义在 C/C++ 编译侧校验布局，设备侧按两个 FP32 分量载入与保存，局部计算可拆为实部和虚部向量。枚举、阶数和批数为 `int`，字节大小为 `size_t`。精度参考使用独立 CPU complex128。

### 支持形状

| 参数 | 物理布局和约束 |
| --- | --- |
| `dl / d / du` | 均为紧凑行主序 `[m,batchCount]`，各含 `m*batchCount` 个 complex64。对每个系统，`dl[0,j]=0`，`du[m-1,j]=0` |
| `x` | 同形同布局，原位从 B 更新为 X |
| `algo / m / batchCount` | `algo ∈ {0,1,2}`，`m≥1`，`batchCount>0` |
| `workspace` | 与 handle 同设备，容量至少为查询值，基址 128 B 对齐 |

每行的物理步长为 `batchCount`。接口只接收以上紧凑布局，无广播、隐式转置或独立 batch stride。有效输入输出物理总量为 `32*m*batchCount` 字节，原位缓冲 `x` 只计一次。

## 算子实现

### 实现方案

#### 3.2.1 Host/Tiling 设计

```cpp
aclsparseStatus_t aclsparseCgtsvInterleavedBatch_bufferSizeExt(
    aclsparseHandle_t handle, int algo, int m,
    const aclsparseComplex64* dl, const aclsparseComplex64* d,
    const aclsparseComplex64* du, const aclsparseComplex64* x,
    int batchCount, size_t* bufferSizeInBytes);

aclsparseStatus_t aclsparseCgtsvInterleavedBatch(
    aclsparseHandle_t handle, int algo, int m,
    aclsparseComplex64* dl, aclsparseComplex64* d,
    aclsparseComplex64* du, aclsparseComplex64* x,
    int batchCount, void* workspace);
```

求解接口沿用对标 ABI 的可写指针类型，送入 Kernel 的三条对角线视图只读。头文件纳入现有 C 链接声明，实现在独立算子目录接入 ops-sparse 构建和 950 后端。

查询、执行共用参数校验和 tiling 计划。校验 handle、架构、`algo`、正尺寸和必需指针。用受检宽整数计算 `m*batchCount`、每个数组字节数、各区域跨度和对齐后工作区，地址加法也检查溢出。拒绝 `x` 与任一系数的区间重叠，以及 workspace 与任一输入输出的重叠。只读系数区间重叠时按各自输入语义读取。查询成功才写入主机侧 `bufferSizeInBytes`。执行检查工作区非空及 128 B 对齐。前端适配层持有张量和分配元数据，负责设备归属、shape、dtype、步长、容量及工作区不足校验，裸指针接口校验可表示跨度，实际分配边界用适配层和设备内存工具复核。

复用库状态码区分无效 handle、非法参数、架构不匹配、资源不足和下发失败。适配层分别记录参数/资源错误与适配错误。下发返回后调用方须保证数据和 workspace 在绑定 stream 上存活至完成。并发 stream 应提供独立的写区域和工作区，执行入口不做隐式同步或设备到主机回读。

##### 1. 分核策略

以连续 `T` 个系统为一个 tile，每个 tile 的整条前扫、回代和写回由同一核负责。查询可用 Vector 核数 `C`，核数 `P` 从 `min(C, ceil(batchCount/T))` 开始选择，按工作区预算收缩。第 `k` 核处理序号 `k, k+P, ...` 的 tile，复用同一个片区。按实际 `validBatch` 处理末 tile，系统数少于核数时只启动有任务的核。禁止沿方程行直接拆核后独立消元，跨行依赖由同一核保留。

##### 2. 数据分块和内存优化策略

`T` 优先取 16，小批或大阶的资源受限路径可用 4 或 1。候选值根据 `m`、批数、平台 UB 和向量临时区预算确定，由查询和执行共同选出。UB 预算同时计入输入行窗口、复数/旋转临时向量、有效与失败掩码、回代窗口、DMA 对齐及启用的缓冲数。小阶若能完整容纳中间量，则保留在 UB。否则在 GM 的调用方工作区为每核保存一个 tile 的中间状态，分行装入或写回，前扫保留下一行所需的活动行，回代保留后续一到两行已求解值。GM 每个平面内部按 `row*T+lane` 寻址；相邻有效 lane 连续，行和尾列严格限制在有效范围内。首版以单缓冲预算为准，有明确收益再使用双缓冲并计入容量。

定义 `Align128(n)=ceil(n/128)*128`。Thomas 的 `F=2`，保存归一化上对角及变换右端项；LU 和 QR 的 `F=4`，保存 U/R 的主对角、第一/第二上对角和变换右端项。GM 路径的每核片区为 `S=F*Align128(8*m*T)`，第 `k` 核以 `k*S` 为基址，总查询量 `W=P*S`。UB 或单阶路径查询最小保留块 128 B，满足统一地址约束，内核不使用该保留块。GM 路径以 8 MiB 为并发工作区目标，优先缩小 tile 或活动核数；单系统所需字节已超过目标时按实际单核用量查询。目标为调度参数，验收使用实测额外峰值。无全批系数复制，设计不引入每次调用的库内动态设备分配。

##### 3. TilingKey 规划策略

以 `algo` 和存储路径编码 Kernel 分支。包括 Thomas、部分选主元 LU、QR 的 UB/GM 路径，以及带原算法标识的 `m=1` 退化路径。将 `m`、`batchCount`、`T`、tile 数、`P`、分配平面跨度及 UB 行块参数传给 Kernel。工作区计划不依赖输入数值或地址对齐特化，便于查询、执行和重复调用得到一致计划。

#### 3.2.2 Kernel 设计

`Init` 绑定 GM 区间，建立核独占片区和有效 lane 掩码。`Process` 依次搬入当前窗口、前向消元或旋转、逆序回代和原位写回。行内优先用连续搬运和向量化复数操作，尾批或非对齐地址使用边界安全搬运，避免普通对齐块写覆盖相邻系统。任何尾部补齐仅发生在内部缓冲。前扫消耗原始 RHS 后才写解，三条系数从不作为输出目的地址。对 `m=1` 只计算 `B[0]/d[0]`，`m=2` 的回代没有第二上对角访问。

- **Thomas（`algo=0`）**。令归一化上对角为 `u`、变换 RHS 为 `y`。第 0 行分母是 `d[0]`，之后 `p=d[i]-dl[i]*u[i-1]`，`u[i]=du[i]/p`，`y[i]=(B[i]-dl[i]*y[i-1])/p`。首行 RHS 直接除以首个主元，末行上对角为零。回代 `X[i]=y[i]-u[i]*X[i+1]`。按 Smith 式较大分量选分支，使用比值和必要的指数缩放，避免直接计算复数分母的模平方。
- **部分选主元 LU（`algo=1`）**。令活动行为 `(p,u,y)`，下一行尚未变换的下对角、主对角、上对角和 RHS 为 `(l,q,v,z)`。比较 `|p|` 与 `|l|`（用共同尺度比较，等值保留当前行）。若保留，取 `f=l/p`，保存 `(p,u,0,y)`，下一活动行为 `(q-f*u,v,z-f*y)`。若交换，取 `f=p/l`，保存 `(l,q,v,z)`，下一活动行为 `(u-f*q,-f*v,y-f*z)`。这两种分支都对 RHS 应用同一次行操作，并显式保留交换产生的第二上对角。 [LAPACK CGTSV](https://netlib.org/lapack/explore-html/d6/ddb/group__gtsv_gac08dc71738d3b12b8985b86723d3619a.html)
- **QR（`algo=2`）**。对 `(p,l)` 构造复数 Givens 旋转 `G=[[c,s],[-conj(s),c]]`，令 `G*(p,l)^T=(r,0)^T`。用缩放后 `hypot` 计算 `rho=sqrt(|p|²+|l|²)`。两输入非零时，`c=|p|/rho`，`s=(p/|p|)*conj(l)/rho`，`r=(p/|p|)*rho`；`l=0` 时取恒等旋转；`p=0,l≠0` 时取 `c=0,s=conj(l)/|l|,r=|l|`。同一旋转作用于两行的后续列与 RHS，保存 `(r,c*u+s*q,s*v,c*y+s*z)`，下一活动行为 `(-conj(s)*u+c*q,c*v,-conj(s)*y+c*z)`。只保存两条上对角及主对角，旋转参数在本步消费。 [LAPACK 复数 Givens 旋转](https://www.netlib.org/lapack/explore-html/da/dd3/group__lartg_ga45afd4405cf6da478ce4de9576303369.html)

LU/QR 最后保存剩余活动行，逆序执行 `X[i]=(Y[i]-U1[i]*X[i+1]-U2[i]*X[i+2])/D[i]`，越界项省略。活跃 lane 的分母为零时独立标记该系统，屏蔽其后续计算和写回；如前扫完成后检测到数值上未定义的中间结果，也只影响该系统。对于前扫已识别的失败系统保留原 RHS。数值异常传播由适配层按用例约定分类，回代 FP32 越界的输出按诊断记录。设备侧掩码在向量除法前替换无效 lane 的分母，避免未选分支或尾批参与计算；设备下发成功只表示入队成功，单系统诊断由验收侧结合输入与输出记录。三种算法均无自动切换。

## 支持硬件

| 芯片 | 支持与验证范围 |
| --- | --- |
| 昇腾 950PR | 支持；同一设备完成功能、精度、性能和内存正式验收 |
| 昇腾 950DT | 支持；验证编译、装载及三种算法基本执行 |
| 其他架构 | 返回库的架构不匹配状态 |

## 算子约束限制

`dl` 首行和 `du` 末行必须为零，内核边界分支省略这些项。适配层专项检查布局、边界和指针保护；设备数据校验保留异步语义。Thomas 适用于无需选主元即可稳定消元的系统，奇异、近奇异或不适用输入单独诊断。相关限制、调用方对 workspace 的持有与复用约定、异常后的读取条件需写入公共 API 文档。

# 可维可测分析

## 精度标准/性能标准

| 项目 | 验收标准 | 标准来源 |
| --- | --- | --- |
| 精度 | 950PR 解与独立 complex128 Golden 比较。实部和虚部分别要求满足 `abs(actual-golden)≤2^-13+2^-13*abs(golden)` 的比例 ≥0.99，且最大有限绝对误差 ≤`max(1e-2,32*ULP(g_low))`，两分量均通过才算整例通过 | 任务书 §3.2 |
| 性能 | 203 个冻结用例逐例达到同 algo 的 GPU Kernel 中位数 / NPU Kernel 中位数 ≥0.3 | 任务书 §3.3 |
| 内存 | 全规模额外 HBM 峰值 ≤`max(16 MiB,1.5×同口径 GPU 额外峰值)`。物理 I/O 超 500 MiB 的专项选用总峰值路线，NPU 总峰值 ≤同封装、同口径 GPU 总峰值的 1.5 倍 | 任务书 §3.4 |

**精度与功能复现。** 从发布仓安装验收启动时最新已发布的 ATK wheel，生成和执行用同一已记录版本。用 `atk case` / `atk task` 运行随包固定 200 与验收现场独立随机 800，分别在同一 JSON 内保留普通、ACC 和特殊类别，记录 seed、采样配置、algo、比较器和后端。原始复数按实部和虚部分别采样，均匀/正态各半，均匀区间 `[-5,5]`，正态均值和标准差逐例从 `[-5,5]` 与 `[0.1,2]` 选取，再按包内确定性规则构造目标矩阵。ACC-001 覆盖 `257×32` 三种算法，ACC-002 覆盖 `2048×64` 的 LU/QR，ACC-003 覆盖 `63×17` 三种算法及边界。独立 CPU complex128 三对角参考解与 `AX-B` 残差都记录。混合容差通过率分母为全部分量位置（实、虚分开），同号 Inf 计通过，有限参考在溢出类别比较时先按输出类型收窄。最大误差取双方有限的误差位置，`g_low` 为该位置参考值 RNE 收窄值，ULP 使用朝 +Inf 的间距，端点取相邻有限值间距，收窄溢出用同号最大有限值。普通用例 NaN 不通过。特殊值按规则单列，核对已定义的 NaN、Inf 位置与 Inf 符号及有限点误差；未定义传播或奇异样本单列诊断，同时继续比较同批次中有定义的系统。 [混合容差标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) · [ATK 安装包发布仓](https://gitcode.com/AscendTest/ATK)

**性能与内存复现。** GPU 和 NPU 读取同一 `official_performance.json` 并交叉核对输入指纹、物理交错布局及 algo；GPU 用同名 cuSPARSE 接口，使用任务包标杆 CSV 并保存复测原始样本。逐例预热至少 10 次、采样至少 30 次，每次调用归集所有设备 Kernel 后取中位数。输入生成、传输、查询、分配和 RHS 复位放在计时外，Event 在 handle 的 stream 上采集供参考。关注长阶低并发和非对齐尾批的核占用、递推带宽与耗时。全规模统计输入就绪基线、总峰值和同一过程中相对基线的额外峰值，覆盖框架分配器内外、库和运行时，不把不同时刻的峰值相加。按 algo 保存查询字节、实际分配、上界和分配来源。记录通过 `ACL_DEV_ATTR_L2_CACHE_SIZE` 查询的原始字节及设备信息，任务书参考值为 117,440,512 B。

在任务包的 `--memory-only` 模式执行 `m=4096, batchCount=4096, algo=0`，物理 I/O 为 512 MiB。若选定 GM 路径且 `T=16`，公式给出 Thomas 每核片区为 1 MiB，并发至多 8 核时工作区上界 8 MiB。此数值是规划上界，GPU 与 NPU 的总峰值仍须通过相同 Torch 封装和包含原生分配的追踪实测。

**测试和诊断。** UT 覆盖 64 位尺寸和地址溢出、工作区公式与对齐、尾批分区、空指针、别名、资源不足和非法枚举。ST 验证 `x` 原地址、系数与保护区逐字节不变、分支选主元、单批异常隔离、重复调用和非默认 stream 事件顺序。同一 stream 重复复用工作区需服从队列顺序。报告绑定代码提交、ATK wheel 版本和发布标签（如有）、用例 SHA256、输入指纹、设备、驱动、固件、软件栈和工具版本。GPU 另记 CUDA/cuSPARSE、分配器和执行流。本文记录设计及验收计划，950PR/950DT 设备结果与内存实测待验证。

## 兼容性分析

通过新增符号提供本接口，已有 ops-sparse 求解接口的签名和行为无变更。双 FP32 存储、参数顺序、工作区对齐和三个 algo 映射保持任务书 ABI。对接 Torch 时先验证紧凑 complex64 张量与同设备工作区，结果沿用原 RHS 存储。现有 StridedBatch、实数交错求解和非 950 后端继续走各自入口。
