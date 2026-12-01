# 一、需求背景

## 1.1 需求来源

10 月社区任务要求在 Atlas 950PR 上以 Ascend C 实现 BLAS Level 2 的单精度复数 Hermitian 秩一更新。任务包的正式依据为 `aclblasCher_Atlas950PR_task_doc.md` 及其 `test_cases/` 附件，压缩包 SHA-256 为 `2526436676d4c5a3be253b4a706cd5e184c3c0b00ff9f08847920e9e49198320`。[任务详情](https://www.hiascend.com/activities/task-center/details/56b693d9d8ef417da7715f76a3f50cf8) · [正式任务包](https://www.hiascend.com/p/resource/202610/6849787b34144159a5b9c5de562e35c2.zip)

## 1.2 背景介绍

Hermitian 矩阵满足 `A[j,i] = conj(A[i,j])`。调用方只提供一个有效三角，复向量的外积与实系数的乘积保持这一性质，因此一次更新只需处理 `n(n+1)/2` 个位置。隐含三角无需补齐。

### 1.2.1 aclblasCher 实现与优化对象

任务书成文时要求新增声明。固定核查的 ops-blas 提交 `92a674c7de12f754dd1da905c667f79c7567ec91` 已包含公共声明、arch35 的 Host、kernel、tiling 结构和测试。后续实现应复用这一入口，在现有分支中补齐与任务语义的差距。复数类型取公共头中的两个 float 字段 real、imag。TBE 算子信息库及图注册文件在此调用链中均不适用。[公共声明](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/include/cann_ops_blas.h) · [公共类型](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/include/cann_ops_blas_common.h) · [arch35 源码](https://gitcode.com/cann/ops-blas/tree/92a674c7de12f754dd1da905c667f79c7567ec91/blas/syr/arch35)

### 1.2.2 标杆算子现状

cuBLAS 的 `cublasCher` 提供接口语义及 GPU 性能基线。可审阅的数值参考为 Netlib BLAS 3.10.0 的 CHER，验收由 CBLAS 以列主序调用。下述标杆流程描述公开的 Netlib 程序。[cuBLAS HER](https://docs.nvidia.com/cuda/archive/12.4.0/cublas/index.html#cublas-t-her) · [Netlib 3.10.0 CHER](https://github.com/Reference-LAPACK/lapack/blob/v3.10.0/BLAS/SRC/cher.f)

#### 1.2.2.1 标杆数据类型与布局

| 参数 | 类型与位置（任务模式） | 逻辑及物理解释 |
| --- | --- | --- |
| handle、uplo | Host 句柄、填充枚举 | stream 上的一次单矩阵更新，UPPER 或 LOWER |
| n、incx、lda | Host int | 阶数、向量元素增量、相邻列首元素的距离 |
| alpha | Host const float 指针 | 一个实数，可取任意 FP32 值 |
| x | Device 只读 complex64，ND | n 个逻辑元素，非空计算需至少 `1+(n-1)·abs(incx)` 个物理元素 |
| A | Device 可写 complex64，ND | n 列，每列占 lda 个元素；逻辑行数 n，原地更新 |

#### 1.2.2.2 标杆实现描述

Netlib 校验 UPLO、N、INCX、LDA，合法后遇空矩阵或零系数返回。对第 j 列，若 xj 为复零，保留该列非对角旧值并将对角取实。否则先算 `t = alpha·conj(xj)`；上三角先更新行 0 至 j−1 再写对角，下三角先写对角再更新行 j+1 至 n−1。非对角增量为 `xi·t`，对角只累加乘积实部。单位步长直接下标，非单位步长以 INCX 递进，负增量从物理高端开始。

#### 1.2.2.3 标杆流程图

```mermaid
flowchart TD
    S[检查 UPLO N INCX LDA] --> V{参数有效}
    V -->|否| E[XERBLA 后返回]
    V -->|是| Q{n 或 alpha 为零}
    Q -->|是| F[返回]
    Q -->|否| J[设置 x 起点并取当前列 j]
    J --> Z{xj 为复零}
    Z -->|是| D[仅将对角取实]
    Z -->|否| T[计算 alpha 乘 xj 的共轭]
    T --> U{上三角}
    U -->|是| A[更新对角上方再写实对角]
    U -->|否| B[写实对角再更新对角下方]
    A --> N{还有下一列}
    B --> N
    D --> N
    N -->|是| J
    N -->|否| F
```

# 二、需求分析

## 2.1 外部组件依赖

开发与运行环境为 CANN 9.1.0、Atlas 950PR 及 Ascend C。精度工程依赖 C++ GTest 与 Netlib CBLAS 3.10.0；性能使用 msprof op 及附件 H100 基线（驱动 550.54、CUDA 12.4，默认 Host 标量模式）。

## 2.2 内部适配模块

复用 ops-blas 的 handle、stream、状态码和 `blas/syr/arch35/cher_host.cpp`。该文件通过 `GetAivCoreCount` 取得核数，以 `CherTilingData` 按值传递参数，经 `cher_kernel_do` 下发。精度与性能测试接入已有 `test/syr/cher/arch35/`。其中 CPU golden 当前为显式公式；正式验收需接入指定版本的 `cblas_cher`，保留公式作独立诊断。[Host](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/blas/syr/arch35/cher_host.cpp) · [CPU golden](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/test/syr/cher/cher_golden.h)

## 2.3 需求模块设计

### 2.3.1 公共接口原型

```cpp
aclblasStatus_t aclblasCher(
    aclblasHandle_t handle, aclblasFillMode_t uplo, const int n,
    const float* alpha, const aclblasComplex* x, const int incx,
    aclblasComplex* A, const int lda);
```

参数顺序与 cuBLAS 一一对应。共轭固定作用在右侧的 x 上，无转置选择器、广播、批量指针数组或批间 element-stride。运行时 n 决定循环范围。A 为完整列存储，不能传入压缩三角数组。

### 2.3.2 参数与状态约束

1. handle 为空返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`；随后 n<0 返回 `ACLBLAS_STATUS_INVALID_VALUE`。n=0 立即成功，跳过其余参数。
2. n>0 时先检查 uplo 为 `ACLBLAS_UPPER` 或 `ACLBLAS_LOWER`，否则返回 `ACLBLAS_STATUS_INVALID_ENUM`。再依次检查 lda≥n、incx≠0 和 alpha 非空，失败返回 `ACLBLAS_STATUS_INVALID_VALUE`。
3. 解引用 Host alpha 一次。+0.0 和 −0.0 均立即返回 `ACLBLAS_STATUS_SUCCESS`，包括 x、A 为空或旧对角虚部含哨兵的情形。任务书 §2.5 的“(0,0)”依 §2.3 的签名解释为实零。
4. 非零时要求 x、A 非空，否则返回 `ACLBLAS_STATUS_INVALID_VALUE`。通过检查后计算可寻址范围并下发，成功提交返回 SUCCESS，执行结果在 stream 完成后读取。

# 三、需求详细设计

## 3.1 调用方式

调用方创建句柄并用 `aclblasSetStream` 绑定 stream，准备 Host 标量与 Device 缓冲区，用同一 A 指针读旧值、写新值。下发前将 Host 标量快照放入 tiling。x 和 A 在该 stream 完成前保持有效，跨流共享可写数据由调用方建立事件依赖。没有用户 workspace、两阶段大小查询或 ACLNN executor。单次调用的设备临时数据仅在所属 block 执行期间有效。

## 3.2 需求总体设计

### 3.2.1 Host 侧设计

以零基坐标表示 `a(i,j)=j·lda+i`。设 s 为提升到有符号 64 位后的 incx，`p(k)=k·s`（s>0）或 `p(k)=(n−1−k)·(−s)`（s<0）。例如 n=3、s=−2，x 的物理下标依次为 4、2、0；调用方传分配区起始地址。所有跨度以复数元素为单位，换算字节时乘 8。先宽化再取负、乘加，提交前按可寻址字节上限除以元素大小核验跨度，避免回绕。

#### 3.2.1.1 分核策略

复用现有分派：n≤16 取一个 block；其余取 `B=min(n,可用 AIV 核数)`，查询为零返回 EXECUTION_FAILED。连续快径按列轮转，列 j 归核 `j mod B`，核内相邻线程取连续行。大矩阵可按 64×64 三角块轮转，块列 c 含 c+1 块，块号 `c(c+1)/2+r`（0≤r≤c），下三角交换块行列。最后一块按 n 截断，对角块叠加 uplo 谓词。通用路径由线程按全网格步长领行。三种划分均为每个有效元素指定唯一写者，无原子累加或跨核屏障。

#### 3.2.1.2 数据分块和存储预算

设 T=n(n+1)/2，常规非零稠密输入的 A 三角读写量约 16T 字节，另计 x 的重复读取；选择沿列连续行访问以降低事务数。已有微型路径在 UB 声明 4096×2 个 float，共 32768 字节，实际单位步长小向量仅搬 8n 字节；核内线程装入 x 后统一同步再读。拟将此路径的静态数组缩至覆盖 n≤16 的 128 字节，按编译对齐计费。采用前核查每 block 的数组对齐后大小加运行时保留空间不超过实际可用 UB，检查编译资源报告。其他路径直接在 GM 读写 A，以寄存器保存标量和复数分量，不分配全矩阵副本。

#### 3.2.1.3 tilingKey 规划策略

直调入口按形状和地址选择模板，无图模式 tilingKey。现有 Host 对 n≤32、33～512、n>512 分别选 64、512、1024 个线程。8 字节对齐、incx=1、lda≤4096、56 个实际启动块和 1024 线程同时成立，且 n 落在 (1024,1600] 或 (2048,4096] 时，可选三角块路径。56 是已调度分支的匹配值；核数从运行时获取。连续对齐且 n≤4096 的其余情形选择微型 UB 或循环列路径，其余使用通用 GM 路径。uplo 分模板；连续路径可对 alpha=1 省略标量乘。上述边界取自固定提交，收益仍须逐例测量。[kernel 分派源码](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/blas/syr/arch35/cher_kernel.cpp)

### 3.2.2 Kernel 侧设计

#### 3.2.2.1 元素更新与保护

对各路径先判行、列、三角谓词，再形成 A 的访问地址。拟统一以列系数 `t=(alpha·Re(xj),−alpha·Im(xj))` 更新；令 xi=(a,b)，t=(c,d)，则非对角增量为 `(a·c−b·d, a·d+b·c)`。对角只取旧实部并累加 `a·c−b·d`，显式写 +0.0 到虚部。若 xj 的两个分量均为零，复用 Netlib 的按列跳过语义，只在对角写零虚部。这在其他行含 Inf 或 NaN 时可防止额外的零乘无穷污染。所有分支采用 FP32 运算，避免低精度转换；评测应覆盖乘加舍入、先平方溢出而先缩放可有限的输入，以及正负零、Inf、NaN。

固定实现的循环列路径预乘行向量，通用路径先算复乘再乘 alpha。数学等价式在 FP32 极值下可产生不同分类，现有公式 golden 还可能掩盖差异。拟用上述列系数顺序与零列处理约束快慢路径，并用 §5.1 的逐分量判据比较。遇到三角边界、列尾 padding 或错位尾部时，只对有效元素访存，禁止跨边界的整块读改写。

#### 3.2.2.2 Ascend C 实现流程图

```mermaid
flowchart TD
    H[按接口顺序校验 handle 和 n] --> Q{n 为零}
    Q -->|是| F[成功返回]
    Q -->|否| V[检查 uplo lda incx 及 alpha 指针]
    V --> Z{实标量为零}
    Z -->|是| F
    Z -->|否| P[检查 x 和 A 以及地址范围]
    P --> K[按对齐 步长 规模和核数在 stream 启动]
    K --> M{选择访存路径}
    M -->|微型| U[单核装入 x 并同步]
    M -->|连续| C[循环列或三角分块]
    M -->|通用| G[按行分工及有符号步长定位 x]
    U --> R[裁剪有效行列及三角]
    C --> R
    G --> R
    R --> W[按列系数更新 唯一写者处理对角及零列]
    W --> E[有效三角原地写回]
```

#### 3.2.2.3 与标杆流程的差异及原因

Netlib 串行扫列，NPU 将无归约的数据并行分到核及线程，同时保留每个元素对旧 A 的一次更新。微型路径用核内共享的 x 减少重复访存；三角块路径通过块内裁剪排除隐含半区。Host 的状态码、空指针检查及 n=0 的优先级按任务书执行，不能直接沿用 Fortran 的 XERBLA 顺序。

## 3.3 支持硬件

本任务的目标和验收范围为 Atlas 950PR（arch35），软件版本为 CANN 9.1.0。算子 README 产品支持表应在实现验证后据实标记此平台。

## 3.4 算子约束限制

x 为独立只读向量，A 唯一允许的原地别名是输入和输出 A 自身。任务书未定义 x 与可写 A 重叠时的结果；调用方需提供无写读冲突的区域。另一三角与每列行号 n 至 lda−1 都禁止读取和改写。输入连续性的例外仅限 incx、lda；无任意视图步幅支持。

任务书要求任意非零 incx；附件 `incx_intmin`（n=16）及现有 Host 均要求 INT_MIN 报 INVALID_VALUE。两者不能同时满足。保留该负例和正式合同两项记录，交评审确认，不能因实现使用 32 位绝对值而推断数学上非法。固定 Host 还在 quick return 判 alpha 之前拒绝 lda·n 或 x 跨度超过 UINT32_MAX。拟保留安全的窄索引快径、为可寻址的大跨度启用宽索引通路；仅在真正访存时验证字节范围。设备实存是否足够由调用方负责。极限用例以索引模型及 n=1 的合法小分配优先验证，避免构造不可用的大缓冲区。

# 四、特性交叉分析

Host 零系数和空矩阵快速返回覆盖整个矩阵，连对角也保持原位。普通更新只强制所选三角的对角为实；前后各用不同哨兵填充对侧三角、列尾与 x 的空隙，按字节检查受保护区及只读 x。哨兵不变只证明未改写；验证未读还需审查所有加载的地址集合，以毒化值对照、可用的访存检测辅助验证。跨流并写同一三角或在 kernel 完成前回收 x、A 均破坏调用方的数据依赖。任务未要求跨硬件位级确定性。

# 五、可维可测分析

## 5.1 精度标准与性能标准

附件 `cher_test.csv` 有 1200 条数据。1000 条精度及状态用例按前缀分别为 L0 4、SQ 46、AB 20、LD 18、INC 12、FL 12、CV 16、ED 25、EX 847。另有 PF 200 条。GTest 应逐 case_name 核对期望状态、真实执行数和遗漏项。`verify_accuracy.py` 解析 GTest 日志并排除 PF，但零匹配且零失败时也可能以 0 退出，须对照清单检查。

保留所有 CSV 行，并补空 handle 与复合非法参数、−0.0、n=1 的负步长、错位地址、对角旧虚部污染、零列与非有限行组合。覆盖上下三角、±1/±2/±3、n=0/1、质数、幂次两侧以及 padding 1/8/16。随机输入按任务书对 alpha、x 和 A 各采用均匀与正态各半，实虚分量独立；均匀区间为 [−5,5]，正态均值在 [−5,5]、标准差在 [0.1,2]。保留种子与分布标签，并叠加指定特殊值。附件生成器即使指定 mixed 仍使用均匀生成，标量列还含固定离散值；需扩展测试输入以补足分布，不能仅凭 CSV 行数判覆盖。

非空更新从相同 A 初值运行 Netlib 3.10.0 的 `cblas_cher(CblasColMajor, …)`，负 incx 传原始基址。上、下三角含对角的实部和虚部分开统计，有限分量需满足下列两个条件，另对正常更新逐个断言对角虚部为零。README 的对角绝对容差作为辅助指标。无有限分量时报告计数为零并跳过有限统计。

- 逐元素误差 ≤ `2^-13 × (1 + abs(golden))` 的比例至少 0.99；同时检查任务书规定的最大绝对误差上限 1e−2 或 32 ULP，报告最大差及对应位置、参考值、ULP 判定。
- 非有限分量单独计总数和通过数，要求全部匹配。双 NaN、同号 Inf、NaN 对任意 Inf 通过；异号 Inf 或仅一侧有限失败。同一复数的另一分量仍独立检查。CSV 的 MERE 阈值 0.00012207031、MARE 倍率 10.0 按工程规则另报，两套统计均保留。[固定版生态精度标准](https://gitcode.com/cann/opbase/blob/28a1ce52ae856353589841226a0002af73314a6b/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)

固定提交的测试函数 `CollectUploVectors` 在任一侧任一分量非有限时，将两侧的实虚四个值一起置零。该处理会让有限对非有限的错误通过。验收工程需在原始分量上分类，保留每个不匹配的位置和分类，再将有限值送入容差统计。[已有 arch35 测试](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/test/syr/cher/arch35/cher_test.cpp)

性能 CSV 的 200 条 PF 均为 alpha=1、incx=1、lda=n，n 从 1 到 4096。虽任务书提到更多步长组合，附件性能基线仅覆盖连续快径；负步长等另测作诊断。200 条 `gpu_baseline.csv` 均有 gpu_ms，归一化键 (uplo,n,alpha,incx) 仅 193 种，7 个重复键的耗时各自相同。逐行核对键并保留基线 id 与 case_name，不能将重复用例合并计数。前四组基线及逐例耗时上限如下。

| n | uplo | H100 基线（μs） | 950PR 上限（μs） |
| --- | --- | ---: | ---: |
| 512 | UPPER | 5.574 | 13.935 |
| 1024 | LOWER | 5.937 | 14.8425 |
| 2048 | UPPER | 11.113 | 27.7825 |
| 4096 | LOWER | 54.050 | 135.125 |

每例以 msprof op 的 `Task Duration(us)` 采样，确认调用成功及 stream 同步成功。先预热 5 次，再采集至少 51 个有效样本，同时报告前 10 次和全部有效样本算术平均，分别对应任务书 §3.3 的 10 次、§7 的 >10 次和附件的 >50 次。记录失败及补采样原因，逐项核对各口径均满足 `Avg_us ≤ 2.5 × gpu_ms × 1000`。`verify_performance.py` 提取的是 GTest 整例整数毫秒，还可能把 NO_REF 计入正常退出条件；正式结果需与逐调用 profiler 明细匹配，缺失或失败的用例单列。候选优化以微型 UB 与直接 GM 的启动代价、循环列与三角块在切换边界两侧的耗时作比较，同时复核两种 uplo 的精度。

任务书无独立内存验收门槛；附件的 512 MB 为测试侧单用例预算。按 A 每份 `8·lda·n` 字节和 x 跨度计算输入、输出、golden、哨兵副本的同时存活量，按需分阶段复用缓冲。后续自测交付应包含可复现步骤、源码版本、用例参数、逐分量统计及截图、逐例性能与原始日志。本文未产生设备测量值。

## 5.2 兼容性分析

沿用公共头中的同一签名、状态码及句柄生命周期，arch35 实现在原有入口内选择路径。固定 Host 还识别 Device alpha；本任务只验收 Host alpha，后续改动需保留已有调用方使用的 Device 路径并单列回归。仓中 arch22 同名实现与 `aclblasCherk`（Level 3 秩 k 更新）均不属于本次适配范围。最终一致性以接口状态、两种三角访问集合、指定 CBLAS golden 和 200 条同参数性能基线共同核验。
