# 一、需求背景

## 1.1 需求来源

10 月社区任务要求在 Atlas A2/A3 上实现单精度复数三对角方程组求解。接口以 CUDA Toolkit 13.3 Update 1 的 cuSPARSE 为基线，交付目标是 ops-sparse 的 Legacy API。下文的验收数字取自任务包，其 SHA-256 为 `fd717ed7dae4e87971776fdad12615fd356eceefa903d8a328ac4badafaf20b6`。[任务页](https://www.hiascend.com/activities/task-center/details/b8289b3a952d4e13a9e79c3a242a8338) · [正式任务书与测试附件](https://www.hiascend.com/p/resource/202610/ba49d1ec93a843349cb8e77f6f0d0894.zip)

## 1.2 背景介绍

### 1.2.1 aclsparseCgtsv2 算子实现优化

对同一三对角矩阵 A 的多列右端项复用一次分解，使系数处理量为 O(m)，求解量为 O(mn)。部分主元允许主对角元素为零但矩阵可逆的系统继续求解。交换相邻行会产生第二上对角，必须将它保留到回代。

### 1.2.2 aclsparseCgtsv2 算子现状分析

在 ops-sparse 提交 `98828712991f3a1c4e443383e03cb3f7bf742096`，公开头已有 `aclsparseComplex`（成员 x/y）和实数 Sgtsv2 接口。既有 `sparse/gtsv2/arch35/gtsv2_host.cpp` 用 handle 取 stream 并调度实数 Kernel。该快照未提供本任务的 Cgtsv2 或 arch22 求解实现。TBE 源文件、算子信息库和 ACLNN 注册在此调用链中均不适用。[公开头](https://gitcode.com/cann/ops-sparse/blob/98828712991f3a1c4e443383e03cb3f7bf742096/include/cann_ops_sparse.h) · [实数 Host 源码](https://gitcode.com/cann/ops-sparse/blob/98828712991f3a1c4e443383e03cb3f7bf742096/sparse/gtsv2/arch35/gtsv2_host.cpp)

#### 1.2.2.1 标杆算子支持的数据类型和数据格式

对标 C 前缀变体，三个系数数组和 B 每元素均为两个连续 FP32 分量，依次为实部、虚部。系数各有 m 项，B 为列主序；D、S、Z、无主元和批处理属于其他接口。[cuSPARSE gtsv2 参考](https://docs.nvidia.com/cuda/cusparse/index.html#cusparse-t-gtsv2)

#### 1.2.2.2 标杆算子实现描述

调用者先查询临时空间，再将 128 字节对齐的工作区传入带主元求解调用。库在关联 stream 上异步求解 AX=B，把解覆盖到 B。公开规范给出了主元能力、内存合同和外部可观察结果，未给出内部 Kernel 划分；附件的 GPU 绑定见 `test_cases/common/gpu_cusparse.py`。[cuSPARSE 参考手册](https://docs.nvidia.com/cuda/cusparse/index.html#cusparse-t-gtsv2)

#### 1.2.2.3 标杆算子实现流程图

```mermaid
flowchart TD
    A["准备 handle、三条对角线与列主序 B"] --> Q["cusparseCgtsv2_bufferSizeExt"]
    Q --> W["分配对齐的设备工作区"]
    W --> S["向 stream 提交 cusparseCgtsv2"]
    S --> P["带主元求解并覆盖 B 的有效行"]
    P --> E["stream 完成后读取解并释放工作区"]
```

# 二、需求分析

## 2.1 外部组件依赖

部署使用 CANN 9.0.0 及后续配套版本、Ascend C 编译器与 ACL Runtime。自测采用 ATK 26.9.8（Python 3.10/3.11、NumPy < 2）、SciPy/LAPACK；测试注册层使用 PyTorch ≥ 2.7、torch_npu ≥ 26.0.0 的实测配套组合。GPU 基线依赖 cuSPARSE 和 Nsight Compute。保存设备及软件、驱动、固件、编译和代码版本。[ATK 指定提交](https://gitcode.com/Ascend/ATK/tree/9504bee6076820ca74259fb919a790a12ef88cf8)

## 2.2 内部适配模块

拟在 `include/cann_ops_sparse.h` 增加两条声明和任务指定的结构体。公共参数校验、空间布局和 README 放在 `sparse/cgtsv2/`，平台调度和计算放在 `sparse/cgtsv2/arch22/`。公共 Golden、用例和 ATK 附件归入 `test/cgtsv2/`，C++ UT/ST 归入其 `arch22/`；由现有 CMake 构建系统按平台纳入。端到端适配模块导入后须注册 `torch.ops.ops_sparse_test.cgtsv2_buffer_size_ext_npu` 和 `torch.ops.ops_sparse_test.cgtsv2_npu`，分别转调下述接口，使用当前设备和 stream，测试器直接读取原 B。

## 2.3 需求模块设计

### 2.3.1 Ascend C 算子原型

```cpp
typedef struct {
    float real;
    float imag;
} aclsparseComplex_t;

static_assert(sizeof(aclsparseComplex_t) == 8);
static_assert(alignof(aclsparseComplex_t) == alignof(float));
static_assert(offsetof(aclsparseComplex_t, imag) == sizeof(float));

aclsparseStatus_t aclsparseCgtsv2_bufferSizeExt(
    aclsparseHandle_t handle, int m, int n,
    const aclsparseComplex_t *dl, const aclsparseComplex_t *d,
    const aclsparseComplex_t *du, const aclsparseComplex_t *B,
    int ldb, size_t *pBufferSizeInBytes);

aclsparseStatus_t aclsparseCgtsv2(
    aclsparseHandle_t handle, int m, int n,
    const aclsparseComplex_t *dl, const aclsparseComplex_t *d,
    const aclsparseComplex_t *du, aclsparseComplex_t *B,
    int ldb, void *pBuffer);
```

| 参数 | 数据与方向 | 调用合同 |
| --- | --- | --- |
| handle | 已创建的稀疏库句柄 | 决定执行 stream |
| m、n、ldb | Host int32 标量 | m ≥ 3，n ≥ 0，ldb ≥ m；每次调用可变 |
| dl、d、du | 设备只读 complex64，各为连续 [m] | 分别保存下、主、上对角；dl[0]、du[m−1] 为复零 |
| B | 设备 complex64，查询只读、执行读写 | 分配 ldb×n 项，列 j 的有效区为从 j×ldb 开始的 m 项 |
| pBufferSizeInBytes | Host 可写 size_t 指针 | 查询成功写入所需字节数 |
| pBuffer | 设备可写字节区 | 非空问题按查询值足量分配，首地址按 128 字节对齐 |

### 2.3.2 Ascend C 算子相关约束

A 的第 i 行满足 `dl[i]*X[i-1,j] + d[i]*X[i,j] + du[i]*X[i+1,j] = B_in[i,j]`，首尾缺项直接省略。各列共享 A；接口没有 batchCount、指针数组、批间步长、转置、增量或广播参数。B 的元素步长是 (1, ldb)，末列也保留 padding。执行中唯一约定的原地别名为 B 输入输出同址。调用方保证 B、工作区与只读系数的有效地址范围互不发生写冲突；只读输入之间无需通过写操作消除重叠。

# 三、需求详细设计

## 3.1 调用方式

查询与执行共用同一份布局计算。先检查 handle（空值返回 `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`），查询还检查独立输出指针，再检查 m、n、ldb。合法 n=0 时查询写 0，执行直接成功，无需数据指针或工作区，不启动 Kernel。非法 m 或 ldb 即使 n=0 也返回 `ACL_SPARSE_STATUS_INVALID_VALUE`。这个顺序取自复数任务书的整数合同；实数参考实现的提前返回位置不同。

n>0 时两入口均检查 dl/d/du/B 非空，按无符号宽整数做受检乘加：先算 ldb×n、再算字节跨度和各工作区段的对齐偏移，每步在运算前检查可表示范围，包括地址末端。执行再查工作区非空和地址模 128 为零。上述参数错误在入队前返回 INVALID_VALUE；查询成功才写大小。执行通过 `aclsparseGetStream` 取流，传递取流错误并检查每次 launch 的提交状态。若后续 launch 失败，先前已入队的访问仍须等待完成。成功提交与设备完成由 stream 事件区分。

调用者对相同参数查询、分配、入队，等待最后一次使用完成后释放。串行同流调用可复用工作区；独立并发使用各自的 B 与工作区，跨流复用需显式事件依赖。ABI 无工作区长度、dtype 或分配描述符；原始指针的容量、设备归属和布局由调用方保证，Tensor 适配层另验同设备、复数类型、shape、stride、workspace 可用长度及对齐。

## 3.2 需求总体设计

### 3.2.1 Host 侧设计

#### 3.2.1.1 分核策略

分解阶段以一条有前后依赖的行链处理 A。将乘子与每步交换位记录一次，避免对每个 RHS 重复选主元。求解阶段令可用向量核数为 C，启动 K=min(C,n) 核，第 k 核独占列区间 [⌊kn/K⌋,⌊(k+1)n/K⌋)，下标乘法用宽整数。列内按顺序前代、逆序回代，核间仅读共享因子。n=1 的并行度受行依赖限制，小规模优先比较单核融合版本以减少两次提交的开销。

#### 3.2.1.2 数据分块和内存优化策略

以 `align(x)=128×ceil(x/128)` 表示受检向上取整。基准路径为主对角 D、第一上对角 U、第二上对角 V、消去乘子 L 各留 m 项 complex64，为交换标记 P 留 m 字节，并独立留一段奇异标志。拟查询 `W=4×align(8m)+align(m)+128` 字节，n=0 单列为 W=0。每次重新初始化边界、标志和所用因子；B 有效区保存前代中间值，无需构造稠密矩阵或独立解。查询与融合候选沿用同一上界，原生分配的对齐损耗另记。

以行块长度 t、每核一次处理 c 列为参数，从平台查询可用 UB 并扣除运行时保留量。保守预算按每块四个复数因子、一个标记、c 列 RHS 分别作本地搬运对齐，行缓冲均预留两行边界；若流水深度为 q，总预算为 `q×[(4+c)×roundUB(8(t+2))+roundUB(t+2)]+S ≤ UB可用量`。roundUB 服从所选搬运指令约束，S 单列重排区、复数运算临时向量和流水事件开销；实现按实际生命周期复核 S。优先减小 c、t 或退为单缓冲，整列不必装进 UB。逆向块携带后两行解，正向块携带更新后的下一行。首尾及非对齐列首采用有界精确搬运，必要时逐元素写尾，禁止跨列覆盖相邻核的数据。

#### 3.2.1.3 tilingKey 规划策略

直调以 Host 调度分支和按值传入的尺寸、列区间、t、c 描述计划。空 RHS 无 launch；小问题的融合候选在预算允许且实测有益时启用，其余走分解、按列求解两阶段。不注册图模式 tilingKey。以三条主场景和窄 RHS、奇数 ldb、长行链对照提交开销、流水等待与访存；阈值需用 910B3 正式口径标定。

### 3.2.2 Kernel 侧设计

#### 3.2.2.1 Kernel 侧实现描述

初始化 D=d、U=du、V=0。在 i=0 至 m−2 的每一步，令 a=D[i]、h=dl[i+1]、u=U[i]、b=D[i+1]，若 i+2<m，再取 v=U[i+1]。以下赋值均使用更新前的局部量。

| 步骤 | 系数分解 | 对每列 RHS 的对应前代 |
| --- | --- | --- |
| 模长 abs(a) ≥ abs(h)，a 非零 | P[i]=0，L[i]=h/a，D[i+1]=b−L[i]×u | 令 r、s 为相邻两行旧值，写 (r, s−L[i]×r) |
| 模长 abs(h) > abs(a) | P[i]=1，L[i]=a/h，D[i]=h，U[i]=b，D[i+1]=u−L[i]×b；若 i+2<m，则 V[i]=v，U[i+1]=−L[i]×v | 相邻两行写 (s, r−L[i]×s) |
| a 与 h 均为零，或最后一个 D 为零 | 置工作区奇异标志并结束分解；后继按标志退出 | 保留 B；记录 API 状态、同步状态和实际输出 |

从末行逆序计算 `x[i]=(y[i]−U[i]×x[i+1]−V[i]×x[i+2])/D[i]`，末两行只访问存在的项。y 是同列完成相邻交换和前代后的 RHS。跨块仅依赖上一块已完成的边界状态。核内对搬入完成、计算结束、写回以及缓冲区复用建立事件依赖。两 Kernel 在同一 stream 顺序提交，第二阶段只在分解完成后读因子，无 Host 回读或核间自旋。

复乘加按 FP32 实虚分量展开；有限主元比较先用两个候选四个分量的共同最大绝对值缩放，再比较平方和，等模固定保留当前行。复除采用按分母分量指数缩放的稳定实现，检查极端指数、微小非零主元和抵消误差；不可用固定 epsilon 将可逆系统判奇异。固定运算次序和列所有权，禁止使用低精度近似倒数替代基线。特殊值套件须按 CPU Golden 的实际输出分类复核零乘非有限值、复数除法及符号传播；不能以“单位矩阵”假设输出位模式。病态样例记录分量误差、最差位置及归一化残差，残差仅用于诊断。

#### 3.2.2.2 Ascend C 实现流程图

```mermaid
flowchart TD
    H["校验句柄、尺寸与查询输出"] --> N{"空 RHS？"}
    N -->|是| Z["查询写零或执行直接成功"]
    N -->|否| A["检查指针与字节跨度，计算布局"]
    A --> Q{"查询调用？"}
    Q -->|是| W["返回工作区字节数"]
    Q -->|否| F["校验工作区，在关联流分解三对角矩阵"]
    F --> P{"出现零主元且无法换行？"}
    P -->|是| E["记录奇异标志，结束本次求解"]
    P -->|否| S["各核按列重放换行与消去"]
    S --> B["含第二上对角的回代，仅写有效行"]
```

#### 3.2.2.3 与标杆流程的差异及原因

公开标杆流程只规定带主元求解的行为。arch22 方案显式存储交换标记、乘子和第二上对角，把行依赖集中在一次分解中；列间并行的交换顺序天然一致。相比每列各自分解，代价是共享因子搬运和阶段间的一次流依赖。对宽 RHS，候选方案在 UB 内把小列组重排为同一行的连续分量，以向量化多列复乘加，评估重排成本后择优。

## 3.3 支持硬件

面向 DAV_2201（arch22）。910B3、910B4 和任务环境提供的 Atlas A3 具体型号分别验功能和精度；仅 910B3 验性能。各平台分别记录实际 SoC、核数、可用 UB 和 L2 容量。A5 仅作共用 Host/ABI 的交叉回归。

## 3.4 算子约束限制

仅接受 m≥3 的单个三对角系统；动态尺寸受整数、地址空间与设备实际资源限制。系数端点为调用方结构约束，Host 不为扫描设备值强制同步。奇异输入要求内存安全和可观测的状态记录，ABI 无独立 info 输出；不能以同步错误码承诺异步检测结果。非有限系数的行为单列记录，正式特殊值检查按附件规定输入与 Golden 分类执行。

# 四、特性交叉分析

多 stream 并发测试为各次调用设置不同 B 和工作区，对照串行解；同 stream 恢复初始 B 并重复入队，核对非奇异输入的输出逐位一致。分别快照 dl/d/du、给 padding 与工作区前后边界设哨兵，检查只读性、原地指针、列尾和最小合法工作区。覆盖零主对角可逆、连续相邻交换、最后一步换行、等模不同相位、严格对角占优、病态和真正奇异系统。C++ UT/ST 独立检查空句柄、空查询输出、非法尺寸含 n=0、非空问题空数据、算术溢出、错位工作区、合法空工作区和释放时序。适配层额外检查短分配、错类型和布局。Profiler 须能定位实际 NPU Dispatch；报告记录失败项和原始 trace。

# 五、可维可测分析

## 5.1 精度标准/性能标准

CPU Golden 从同一已量化的 complex64 输入升到 complex128，以 SciPy `solve_banded((1,1), ...)` 带主元求解。比较原 B 的前 m 行，实部和虚部分开计数。两分量各自匹配率 ≥ 0.99，有限点的匹配条件是 `abs(actual−golden) ≤ 2^-13 × (1+abs(golden))`。各分量还须取最大有限绝对误差所在点，将该点 Golden 收窄到 float32 得 g_low；硬上限为 `max(1e-2,32×ULP(g_low))`，附件取朝正无穷的 nextafter 间距。非有限点不作 ULP 锚。常规组有 NaN 即失败；同号 Inf 可匹配，有限 Golden 对 Inf 输出仅在 RNE 收窄为同号 Inf 时匹配。[精度标准指定版本](https://gitcode.com/cann/opbase/blob/a5e8e716743b20bfb2ffa16e0213c4aa73b823b3/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)

| 验证组 | 输入与判定 |
| --- | --- |
| 随包 200 与独立新增 800 | 分组使用官方 ATK 原生生成与运行，分别通过。两组各含 4 条合法 n=0；四个真实 Tensor 各半数为均匀 [-5,5]、半数正态（μ∈[-5,5]，σ∈[0.1,2]）。只置零两端系数，保留列主序重排前的数值 |
| 完整因子域 | 38 种 m、40 种正 n 取至 2^20 的合法 2 的幂或幂减一，padding 取 0/1/32，四输入有 16 种分布组合。以 ldb≤2^20、3m+ldb×n≤2^34 过滤得 66,432 项。逐组提交元数据审计和数值运行记录；ATK 通用 oversize 检查与此元素上限不同，单列失败及待验证资源 |
| 8 条非有限 | 单位三对角，B 注入 NaN、正 Inf、负 Inf 或混合 Inf，两种尺寸。与收窄前 Golden 比较分量分类、位置和 Inf 符号，忽略 NaN 符号与 payload。其余有限点全部满足混合容差；此组不使用 0.99 或 ULP 门槛 |
| 12 条拒绝合同 | 四输入的空或标量形状、全一尺寸、m<3、n<0、ldb<m。仅指定拒绝标记计合同通过；另由真实 C++ 接口验证指针与返回码 |

附件 README 将四条空 RHS 描述为清单末尾，随包 200 条 JSON 中实际位于零基索引 0、1、22、23。应按 n 和 shape 识别这四例，不能按文件位置截取。

从附件 `test_cases/atk/` 使用 `atk case -f case_designs/accuracy.yaml -p atk_plugins.py -s 1028`；新增组用 `accuracy_acceptance_800.yaml` 和独立种子，另运行 full、special、contract 各自的 YAML 和覆盖审计。`atk task` 读取各自原生 JSON、节点和插件，带 `--disable_id_seed` 使用保存的种子。保存采样、序列化、覆盖审计与数值判定的独立结果。脚本依据为 `atk/accuracy_compare.py`、`atk/audit_atk_cases.py`、`common/cgtsv2_operation.py`。

性能清单为 `test_cases/performance/performance_cases.json`。冻结的历史输入与新精度分布分别使用；按 case_index、m/n/ldb、seed、distribution 配对 GPU/NPU 并确认实际输入一致。附件 `gpu_baseline.csv` 有 203 行数据、35 列，前三行如下，时间单位为 μs。

| 场景 | m / n / ldb | GPU Kernel 中位数 | GPU Event 中位数 |
| --- | --- | ---: | ---: |
| P-01 Llama 3.1 70B | 8192 / 64 / 8192 | 732.032 | 770.048 |
| P-02 Qwen3-235B-A22B | 4096 / 64 / 4096 | 717.120 | 748.544 |
| P-03 DeepSeek-V3 | 7168 / 128 / 7168 | 1390.480 | 1443.840 |

使用 `performance/collect_performance.py` 和 `performance/performance_parsers.py`，两端每例预热 ≥10 次、采样 ≥30 次。查询、初始化、编译、输入传输均在计时外；每次恢复同一原始 B 并待恢复完成，复用工作区。GPU NCU 与 NPU Profiler 对每次求解先累加全部计算 Kernel 时长，再对各次总时长取中位数。910B3 的全部 203 例（3+200）逐例 GPU/NPU 中位数倍率 ≥0.25，203 个倍率算术平均 ≥0.35。空 RHS 无倍率。另以同 stream 的 Event 包围同一次求解，独立无 profiler 采样并报告；保存内存数据、逐次样本与两端版本。附件仅有 GPU 汇总，预热次数、张量字节和原始采样需另补证据。

内存验收满足以下任一条件：逻辑 IO 超过 500 MB 时，相同 Torch API 口径下 NPU 相对 GPU 的额外内存 ≤ GPU 使用内存总量的 5%；或固有 workspace 申请绝对值 ≤ 实际 SoC 的 L2 容量。每例记录逻辑 IO `8×(3m+ldb×n)`（B 只计一次）、查询量、实际对齐分配量、独立恢复副本 `8×ldb×n` 和原生库分配。独立进程记录准备前、预热后、采样后的 device free/total，以及 allocator allocated/reserved 基线、峰值和分别相对两个基线的增量。全设备快照与进程峰值分别归档。例如 P-01 的 GPU IO 为 4,390,912 B，查询 942,720 B，实际申请 942,847 B，恢复副本为 4,194,304 B。冻结 203 例中最大的逻辑 IO 为 7,512,064 B，未触及 500 MB 条件；对这组用例应实测工作区并与目标 SoC 的 L2 容量核对。复跑检查泄漏、越界和非法同步。

## 5.2 兼容性分析

公共头只新增一次 real/imag 布局类型及复数符号，保留既有 x/y 类型、实数 Sgtsv2 签名及行为；A5 同名实现先合入时复用其公共声明和 Host 合同，通过 arch22 单独选择平台 Kernel。交叉验证已有调用方编译链接、复数成员偏移、两接口符号、各平台 workspace 查询与求解，回归 Sgtsv2。验收交付按任务书归档自验证步骤、精度/性能/内存三组报告及日志、C++ 与端到端用例和可复现的构建安装步骤。本文给出设计和验收方法，实际设备结果待开发验证。
