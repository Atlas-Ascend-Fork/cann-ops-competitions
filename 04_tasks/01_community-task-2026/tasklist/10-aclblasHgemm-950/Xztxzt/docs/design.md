# 一、需求背景

## 1.1 需求来源

10 月社区任务要求在 Atlas 950PR 上以 Ascend C 实现 Level-3 BLAS 接口 `aclblasHgemm`。设计范围为一次调用更新一个半精度实矩阵，覆盖任务包内全部转置组合、边界和负向用例。任务包 SHA-256 为 `86bb4ffb9ef509fc5cb6b6a31373a623960403b8d3c8496de970ad070efe61d4`，下文节号“任务书 §”均指包内 `aclblasHgemm_Atlas950PR_task_doc.md`。[任务详情](https://www.hiascend.com/activities/task-center/details/f0160348759e46018f2609cfb2b7f9df) · [正式任务书及验收附件](https://www.hiascend.com/p/resource/202610/160a8d320b4a416584a74e12630bd93c.zip)

## 1.2 背景介绍

### 1.2.1 aclblasHgemm 实现优化

任务书 §2.3 以“公共头文件尚无声明”为起点。核对 ops-blas 固定提交 `dac88a5db29e0c5d5ee1271ccb0c05fb52fa083c`，该版本已声明同签名接口，且在 `blas/gemm/arch35/` 中实现了校验、调度、Cube 乘法与 Vector 后处理。设计沿用此入口与 GEMM 家族模板，重点核验列主序映射、单次舍入、异步写保护和验收证据。这里采用 handle 绑定 stream 的 kernel 直调，TBE 源文件、算子信息库与 ACLNN executor 均不适用。[公共接口](https://gitcode.com/cann/ops-blas/blob/dac88a5db29e0c5d5ee1271ccb0c05fb52fa083c/include/cann_ops_blas.h) · [Hgemm Host 实现](https://gitcode.com/cann/ops-blas/blob/dac88a5db29e0c5d5ee1271ccb0c05fb52fa083c/blas/gemm/arch35/hgemm_host.cpp)

### 1.2.2 标杆算子现状分析

#### 1.2.2.1 标杆支持的数据类型和数据格式

性能标杆为 cuBLAS `cublasHgemm`。其 A、B、C 及两个标量均为 `__half`，矩阵驻留 Device，按列主序通过 leading dimension 描述。其标量指针支持 Host 或 Device，任务书只要求 Host 标量。CPU 精度标杆采用 Netlib BLAS 3.10.0 的 `cblas_sgemm`，先将实际输入的半精度值精确提升为 float，计算后把逻辑输出按最近偶数舍入到 binary16。[cuBLAS GEMM 参数表](https://docs.nvidia.com/cuda/cublas/index.html#cublas-gemm) · [Netlib 3.10.0 CBLAS 入口](https://github.com/Reference-LAPACK/lapack/blob/aa631b4b4bd13f6ae2dbab9ae9da209e1e05b0fc/CBLAS/src/cblas_sgemm.c)

#### 1.2.2.2 标杆算子实现描述

cuBLAS 文档给出公式及存储契约。可逐行复核的算法来自 Netlib：CBLAS 将列主序转置枚举转换为字符并调用 SGEMM，后者先检查枚举、维数和前导维，再做快速返回。主计算中，A 为 N 时先按 β 初始化输出列，再以 `α·op(B)[p,j]` 乘 A 的第 p 列并累加；A 为 T/C 时先对每个输出元素求点积，再合并 α 和 β。B 的转置决定读取 B 的行或列。两路均在 β=0 时跳过旧 C。参考程序的参数错误由 BLAS 报错路径处理，ops-blas 的空指针和状态码由接口层单测验证。[Netlib SGEMM 源码](https://github.com/Reference-LAPACK/lapack/blob/aa631b4b4bd13f6ae2dbab9ae9da209e1e05b0fc/BLAS/SRC/sgemm.f)

#### 1.2.2.3 标杆算子实现流程图

下图给出 CPU golden 的取值过程。退化用例直接按任务契约构造期望值，避免向参考库传入允许为空的矩阵指针。

```mermaid
flowchart TD
    A["保存调用前的半精度输入"] --> B{"输出为空或无输出目标？"}
    B -->|是| C["核对状态与未访问矩阵的约定"]
    B -->|否| D{"k 或 alpha 为零？"}
    D -->|是| E["仅对逻辑 C 保留、清零或以 FP32 缩放"]
    D -->|否| F["提升到 FP32，按列主序调用 cblas_sgemm"]
    F --> G{"A 为 N？"}
    G -->|是| H["按 beta 初始化列，再沿 k 更新整列"]
    G -->|否| I["按 B 的模式取数求点积，合并标量"]
    H --> J["逻辑输出舍入到 FP16，逐元素比较"]
    I --> J
    E --> J
```

# 二、需求分析

## 2.1 外部组件依赖

目标软件环境为 CANN 9.1.0。Ascend C 编译 arch35 核函数，ACL Runtime 提供设备内存、stream 和有序异步操作。测试侧使用 C++ GTest、CSV 驱动、Netlib BLAS 3.10.0 与 msprof op；H100 标杆时间取自附件 `test_cases/gpu_baseline.csv`，部署库无需链接 cuBLAS 或 CPU BLAS。

## 2.2 内部适配模块

| 已有模块（相对 ops-blas） | 职责与本设计复用点 |
| --- | --- |
| `include/cann_ops_blas.h`、`include/cann_ops_blas_common.h` | 共享声明、半精度位表示、枚举及状态码 |
| `blas/gemm/arch35/hgemm_host.cpp`、`gemm_host_common.h`（同目录） | 校验、读取 Host 标量、生成 GemmTilingData、交换列主序描述、选择启动路径 |
| `blas/gemm/arch35/hgemm_kernel.h`、`hgemm_kernel.cpp`（同目录） | Cube 模板和两个 Vector 入口，按 stream 启动 |
| `blas/common/helper/aclblas_handle_internal.h` | 区分用户与库拥有的 workspace，检查容量和扩容时序 |
| `test/gemm/hgemm/` | 复用参数装载、FP32 golden、arch35 wrapper 与 GTest；固定提交的 `arch35/hgemm_test.csv` 与附件逐字节一致 |

拟补核的部分是测试侧的逻辑区与 padding 分开统计、混合分布和长轴覆盖，以及按 case 名留存 msprof 样本。下述性能候选均须经过独立测量才可选用。[核实现](https://gitcode.com/cann/ops-blas/blob/dac88a5db29e0c5d5ee1271ccb0c05fb52fa083c/blas/gemm/arch35/hgemm_kernel.cpp) · [现有测试入口](https://gitcode.com/cann/ops-blas/blob/dac88a5db29e0c5d5ee1271ccb0c05fb52fa083c/test/gemm/hgemm/arch35/hgemm_test.cpp)

## 2.3 需求模块设计

### 2.3.1 Ascend C 算子原型

```cpp
aclblasStatus_t aclblasHgemm(
    aclblasHandle_t handle,
    aclblasOperation_t transa, aclblasOperation_t transb,
    int m, int n, int k,
    const aclblasHalf* alpha,
    const aclblasHalf* A, int lda,
    const aclblasHalf* B, int ldb,
    const aclblasHalf* beta,
    aclblasHalf* C, int ldc);
```

`aclblasHalf` 以 `uint16_t` 承载 IEEE 754 binary16 位模式。alpha、beta 是只读 Host 标量指针；A、B 是只读 Device 指针；C 是可写 Device 指针，承载同一块输入/输出内存。尺寸和前导维均为按值传入的 Host `int`。两个操作枚举分别支持 `ACLBLAS_OP_N`、`ACLBLAS_OP_T`、`ACLBLAS_OP_C`，形成 NN、NT、NC、TN、TT、TC、CN、CT、CC 九种公开组合。

### 2.3.2 Ascend C 算子相关约束

对 `0 ≤ i < m`、`0 ≤ j < n`，输出 `C[i+j·ldc] = RNE16(α·Σ op(A)[i,p]·op(B)[p,j] + β·C旧[i+j·ldc])`，求和区间为 `0 ≤ p < k`。下表的步长、偏移均以元素计，换算字节乘 2。实数 C 操作与 T 共用寻址。

| 操作数和模式 | 物理形状（行 × 列） | 前导维下界 | 逻辑元素的物理偏移 |
| --- | --- | --- | --- |
| A，N | m × k | max(1,m) | i + p·lda |
| A，T/C | k × m | max(1,k) | p + i·lda |
| B，N | k × n | max(1,k) | p + j·ldb |
| B，T/C | n × k | max(1,n) | j + p·ldb |
| C | m × n | max(1,m) | i + j·ldc |

接口只接受上述二维 ND 布局。列内步长为 1，列间允许 padding；没有广播、负 inc、任意 stride、batchCount、指针数组或批间 element-stride 参数。运行时给出 m、n、k，无动态 shape 图编译要求。标量与矩阵元素允许半精度的有限值、±0、次正规数、±Inf 和 NaN。

# 三、需求详细设计

## 3.1 调用方式

调用方创建 handle、绑定 stream，准备有效期覆盖异步工作的 Device 缓冲区，按公共原型调用。Host 先按顺序校验，非空输出时读取两个 Host 标量并转换为 FP32，将值随启动参数传入，核函数不保留 Host 指针。正常路径在该 stream 上排队；调用者在消费结果、复用异步输入或释放内存前建立完成依赖。返回 SUCCESS 可表示无操作或成功提交，执行完成情况在同步点核对。

1. 空 handle 返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`；随后按 transa、transb 检查，非法枚举返回 `ACLBLAS_STATUS_INVALID_ENUM`。
2. 检查 m、n、k 非负及表中三个前导维下界，再检查 alpha、beta 非空。任一失败返回 `ACLBLAS_STATUS_INVALID_VALUE`，即使 m 或 n 为 0 也适用。
3. 若 m=0 或 n=0，直接返回 `ACLBLAS_STATUS_SUCCESS`，允许 A/B/C 全空。否则，k>0 且 α≠0 时要求 A、B 均非空；k>0 或 β≠0 时要求 C 非空，违反任一条件返回 INVALID_VALUE。
4. k=0 或 α=±0 时跳过 A/B。C 存在时，β=±0 仅写零，β=1 保留原值，其余值在 FP32 中缩放后回写 FP16。任务书 §2.1 的“置零”与 §2.4/§2.5 的条件判空在无输出目标时有歧义：附件 `TC_ED_133` 明确要求 k=0、β=0、C 为空时成功且不写；相邻 `TC_ED_132` 要求同条件有 C 时确实清零。k>0 即使 α=β=0 也须有 C。

## 3.2 需求总体设计

### 3.2.1 Host 侧设计

沿用 `BuildGemmTilingData` 保存原始 `cLdc`，再由 `ApplyGemmColMajorSwap` 在 Cube 描述中交换 m/n、lda/ldb 及两个转置标志，启动时交换 A/B 指针。依据 `(op(A)·op(B))ᵀ = op(B)ᵀ·op(A)ᵀ`，列主序矩阵的相同字节可视作转置后的行主序矩阵。交换后的两个标志只交换位置，无需再次翻转。Vector 尾处理保留原始 m/n 与用户 ldc。[GEMM 公共 Host 辅助函数](https://gitcode.com/cann/ops-blas/blob/dac88a5db29e0c5d5ee1271ccb0c05fb52fa083c/blas/gemm/arch35/gemm_host_common.h)

#### 3.2.1.1 分核策略

以交换后的行列数 M=n、N=m 对输出切二维 tile。固定实现取 BM=BN=128。令 `U=ceil(M/BM)`、`V=ceil(N/BN)`，从实际可用 Cube 核数 P 枚举 `a=1…min(U,P)`，取 `b=min(V,floor(P/a))`。源代码按最重分区中的 2×2 tile 组估计乘加、搬运及每组流水重启代价，选估计用时最小的 (a,b)，同分优先更多核。模型常数只参与候选排序。

每轴将 T 个 tile 给 q 个分区：序号 x 的起点为 `x·floor(T/q)+min(x,T mod q)`，前 `T mod q` 个多取一块，最后一块截至有效长度。每个输出 tile 的全部 K 段归同一核，核间没有归约或原子累加。Vector 用 `min(可用 AIV 核数,n)` 个分区按列分工，每列的 m 个元素分段写回。

#### 3.2.1.2 数据分块和内存优化策略

Cube 组内最多各有 `gM=gN=2` 个 128 元素方向的 tile，L1 K 面板深度 KC=128，L0 每步 BK=64。下表是固定源码配置的**占用量**。评估其他分块时逐层检查目标平台可用预算，计入格式对齐、队列复制和保留空间。

| 位置 | 单核载荷预算（字节） | 固定配置 |
| --- | --- | --- |
| L1 | `s1·2·KC·(gM·BM+gN·BN)` | 每级 128 KiB，四级共 512 KiB |
| L0A、L0B | 分别为 `s0·2·gM·BM·BK`、`s0·2·gN·BN·BK` | 双缓冲，每侧 64 KiB |
| L0C | `4·gM·gN·BM·BN` | 每组 256 KiB 的 FP32 累加块 |
| Vector UB | 对 Q=256 个元素，尾处理双缓冲的 FP32 乘积与两个 FP16 队列占 `2Q·(4+2+2)`，另有 `8Q` 临时量；缩放路径占 `2Q·(2+2)+4Q` | 尾处理载荷 6 KiB，缩放 3 KiB，另核对框架开销 |

普通乘法且 α=1、β=0 时 Cube 直接输出 FP16，不需乘积工作区。其他非退化组合先以 FP32 写入 `W[j·ldw+i]`，`ldw=ceil(m/16)·16`，所需 Device workspace 为 `4·ldw·n` 字节。预检时应在宽类型中做上取整、偏移与字节数运算；若对齐值无法装入 tiling 字段，需选择可表示的分段或显式返回相应错误。对非空物理 r×c 矩阵，最后访问的元素是 `(c−1)·ld+r−1`，首尾及字节换算均须落在有效分配内。裸指针 ABI 由调用方保证分配容量。

库拥有的 workspace 可复用，容量不足时 `EnsureDefaultWorkspace` 检查上限，同步该 handle 的 stream 后扩容；用户 workspace 不由库重分配，不足返回 `ACLBLAS_STATUS_ALLOC_FAILED`。先确认容量再启动 Cube，直到同 stream 的 Vector 读完 W 才可复用或释放。多 stream 并发用独立工作区和 handle，或由调用者建立顺序。非 512 字节对齐在所核版本的 Hgemm Host 路径记录警告。[handle 工作区实现](https://gitcode.com/cann/ops-blas/blob/dac88a5db29e0c5d5ee1271ccb0c05fb52fa083c/blas/common/helper/aclblas_handle_internal.h)

#### 3.2.1.3 tilingKey 规划策略

直调通过状态、函数入口和模板参数分派。校验后的空输出直接返回；退化时按 β 选保留、紧凑区 `aclrtMemsetAsync`、带 padding 的按列清零或 `hgemm_scale_do`。乘法路径由 `outputFp32` 选择 half 直出或 float 工作区，由交换后的两个转置位选四种模板实例；需要尾处理时追加 `hgemm_alpha_beta_do`。这些是内部选择条件，公共接口无需图模式 tilingKey。

### 3.2.2 Kernel 侧设计

#### 3.2.2.1 Kernel 侧实现描述

1. Cube 核由分区号算出实际行列界限，通过带原始 ld 的视图将所需 A/B 面板从 GM 搬入 L1，再按转置模板搬至 L0A/L0B。内部按 16 元素的 FP16 分形组织，外部 ND 数据无需调用方预转置。边缘 tile 保留实际 M、N、K 长度，内部对齐不得扩大对用户缓冲区的读取或写回。
2. 每个组的第一个 K 步初始化 L0C，后续 `Mmad` 使用 FP32 累加到同一输出 tile，最后经 Fixpipe 按有效行列写回。普通直出在最终存储时转 FP16；一般标量路径先落 FP32 乘积。L1 槽位通过 MTE2 与 MTE1 的生产/消费事件交接，L0 槽位等矩阵单元消费后复用；上一组的 Fixpipe 读完 L0C 后才允许下一组覆盖，循环末尾排空在途组。
3. 同 stream 的 AIV 在 Cube 写完 W 后读取 FP32 乘积，乘以 α，仅在 β≠0 时读取并提升旧 C，再做乘加。`Cast(..., CAST_RINT, ...)` 在回写前一次舍入到 half。按列片段的真实字节数搬出，W 的步长 ldw 与 C 的步长 ldc 独立。退化缩放核也只访问有效区，β=0 时直接生成零，避免 `0·NaN` 污染结果。

#### 3.2.2.2 Ascend C 实现流程图

```mermaid
flowchart TD
    H["Host 校验 handle、枚举、尺寸、ld 和标量指针"] --> E{"m 或 n 为零？"}
    H -->|非法| X["返回对应状态码"]
    E -->|是| Z["成功返回"]
    E -->|否| P["读取标量，依条件校验矩阵指针"]
    P -->|非法| X
    P -->|合法| D{"k 或 alpha 为零？"}
    D -->|是| S["无目标或 beta 为一则返回，否则仅清零或缩放逻辑 C"]
    S --> Z
    D -->|否| T["交换列主序描述，选核数和分块"]
    T --> F{"alpha 为一且 beta 为零？"}
    F -->|是| G["Cube 分块累加 FP32，写 FP16 到 C"]
    F -->|否| W["取得 FP32 工作区"]
    W -->|失败| X
    W -->|成功| M["Cube 分块累加 FP32，写 W"]
    M --> V["同 stream 的 Vector 合并标量，按 ldc 写 FP16"]
    V --> Z
    G --> Z
```

#### 3.2.2.3 与标杆流程的差异及原因

Netlib 的列更新或逐点内积便于构造独立参考值。950PR 把多个输出点放进同一 tile，使同一 A 或 B 面板被组内多次乘加复用；交换操作数省去整矩阵转置。Cube 分段累加的运算顺序可以改变 FP32 尾数，故按任务混合容差验收。一般 α/β 若先写 half 再合并，会增加一次舍入并可能提前溢出；FP32 工作区保留中间结果。以 `k=2`、`A=[256,256]`、`B=[256,256]ᵀ`、`α=0.25`、`β=0` 为例，乘积 131072 超出 FP16 范围，最终输出 32768 仍须为有限值。

## 3.3 支持硬件

| 产品 | 目标环境 | 适配范围 |
| --- | --- | --- |
| Atlas 950PR（Ascend 950PR） | CANN 9.1.0，ops-blas arch35 | FP16 输入输出，Cube 乘法、AIV 尾处理及退化缩放 |

所核 Hgemm 源文件使用 `ASC_DEVKIT_GE_9_1` 编译条件。核数取当前设备的 AIC/AIV 查询结果。任务书 §3.4 没有独立的内存验收限值；附件单 case 的 512 MiB 是测试数据预算，不代表芯片容量或接口尺寸限制。

## 3.4 算子约束限制

C 只允许原地更新逻辑元素，不返回视图。A/B 可以共享只读数据；对需要读取的输入与可写 C 重叠的调用，任务书没有定义快照语义，调用方需提供互不覆盖的区域。设备 workspace 与用户矩阵也应分离。β=0 免读旧 C，与是否需要可写输出由 3.1 的条件分别决定。padding、相邻子矩阵及保护区保持原位。任务不要求位级确定性，分块或编译版本变化仍须满足同一精度标准。

# 四、特性交叉分析

| 场景 | 交叉影响 | 核验方法 |
| --- | --- | --- |
| 实数共轭转置 × 矩形 × padding | 方阵可能掩盖交换 m/n、lda/ldb 的错误 | 对 `(m,n,k)=(3,5,7)` 的九种组合使用不同 ld、可识别的行列值，核对逻辑 C 和三块矩阵的前后哨兵 |
| 退化路径 × 特殊值 | β=0 时旧 C 可能含 NaN；α=0 时 A/B 可以为空，k=0 时即使 α 为 Inf 也只缩放 C | 在紧凑及 padded C 上分别覆盖 ±0、1、其他 β 和空指针组合，按位核对保留区 |
| 尾块 × 异步写入 | 非整块 K 或 ldc 较大时，补齐写回可能污染隔列元素 | 扫描 tile 边界 ±1，单独逐位验证 padding；在同 stream 连续排入乘法与清零，完成后核对最后一次输出 |
| 同一 handle 的两阶段乘法 × workspace 容量 | 两个 kernel 间共享 FP32 中间结果，扩容会涉及在途工作 | 预留恰足容量和短一字节的用户空间，分别核对输出与错误码；不同 stream 使用独立缓冲区 |

# 五、可维可测分析

## 5.1 精度标准/性能标准

**用例清单。** 按 CSV 实际数据行计，`hgemm_test.csv` 共 1,200 条，case 名唯一。1,000 条功能/精度用例包括 L0 18、MN 47、AB 10、LD 15、FL 18、CV 16、ED 37、EX 839；其中 980 条期望成功，16 条 INVALID_VALUE、3 条 INVALID_ENUM、1 条 HANDLE_IS_NULLPTR。另有 PF 200 条，均期望成功，α=1、β=0 且紧凑布局。测试加载器须把标量 `null`、矩阵 `NULLPTR`、非法枚举 `999`、`handle_null` 映射到真实入参；空 ld 按物理行数推导。保留失败、遗漏和超时的 case 名，零条结果不能作为通过。

**范围补充。** 附件在单轴上实际最大为功能 4096、性能 8192。任务书 §3.5 给出的用例规模上限为 16384，拟分别取 `(16384,3,5)`、`(3,16384,5)`、`(3,5,16384)` 检查长轴地址，不要求 16384³ 方阵。为 A/B/C 和普通 α/β 另设固定种子的 50% 均匀 [-5,5]、50% 正态（μ∈[-5,5]，σ∈[0.1,2]）数据，先量化到 FP16 再供两端使用。附件生成器的 `--dist mixed` 仅提示后沿用均匀生成，CSV 中固定的标量组合也不能代表随机标量。保留全零、±1、交替、65504、大 k 抵消、次正规数、Inf/NaN 及 β=0 时 C 含 NaN 的独立用例。正负用例与原 1,200 条分别登记。

**精度判定。** 以调用前相同 FP16 位模式构造 FP32 golden，再按 IEEE 754 最近偶数舍入到 FP16。仅统计 `i<m、j<n` 的逻辑输出；固定提交的 GTest 将 `ldc·n` 整段传给比较器，拟拆出 padding 的逐位保持检查，防止未参与计算的相等元素抬高匹配率。按任务书 §3.2 和固定 opbase 标准，对双方均有限的元素，`abs(actual−golden) ≤ 2⁻¹⁰·(1+abs(golden))` 计作匹配。匹配率须 ≥0.99，最大绝对误差须 ≤`max(0.1,32·ULP(g*))`，g* 为最大误差点的 FP16 golden，次正规数和零取 ULP=2⁻²⁴。记录误差坐标及数值；上游 Hgemm 专用比较器还逐点检查各自的绝对误差上限，应另记该项结果。[任务引用的 opbase 精度标准](https://gitcode.com/cann/opbase/blob/28a1ce52ae856353589841226a0002af73314a6b/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) · [Hgemm 比较器](https://gitcode.com/cann/ops-blas/blob/dac88a5db29e0c5d5ee1271ccb0c05fb52fa083c/test/gemm/hgemm/hgemm_golden.h)

凡一方非有限，单独计数：双 NaN、同号 Inf、NaN 与任一符号 Inf 配对通过；异号 Inf、有限与非有限配对失败。此组须全部通过。没有有限点时只报告非有限组；空输出检查状态和未访问约定。大 k 若超阈值，保留相同输入的 CPU 对照、误差随 k 的曲线、累加及舍入档位，按任务书举证。附件 `verify_accuracy.py` 只汇总 GTest 文本，横幅为 `2^-9`；README 另列 MERE < 2⁻¹⁰、MARE < 32·2⁻¹⁰，CSV 对应列为 0.0009765625 与 32.0。这些辅助指标单列记录，任务精度判定始终使用上述 FP16 混合容差及特殊值规则。

**性能判定。** 保留 200 个 `TC_PF_` 身份，逐行对应 `gpu_baseline.csv` 的 200 个 id 和正值 `gpu_ms`。README 称来自 H100 锁频实测；生成脚本写空占位，但发放的 CSV 已填值。`(transA,transB,m,n,k)` 只有 192 个不同键，重复键的基线值相同，须保留原行权重。前四条按附件顺序如下，任务书 §3.3 将具体数据指向 CSV。

| 性能 case | m=n=k | transa/transb | H100 基线（ms） |
| --- | ---: | --- | ---: |
| TC_PF_1001 | 512 | NN | 0.009054 |
| TC_PF_1002 | 1024 | NN | 0.015077 |
| TC_PF_1003 | 2048 | TN | 0.028199 |
| TC_PF_1004 | 4096 | NT | 0.182406 |

- 任务书 §3.3 取 950PR 上 msprof op 的 task duration（µs），预热 5 次，连续 10 个成功有效样本算术平均。按每例 `r=1000·gpu_ms/mean_npu_us` 计算，全部 200 例分别须 `r≥0.4`（NPU 耗时 ≤2.5 倍 GPU），且 `sum(r)/200≥0.5`。不对各例比值先行舍入。现有 PF 均为单 Cube 路径；若候选拆为多 kernel，需记录每次调用的全部任务并给出同一调用的合计。
- 任务书 §7 另要求预热 5 次、有效样本 >10 且性能 ≥GPU；附件 README 要求有效采样 >50。拟在预热后保留至少 51 个有效样本，单列首个连续 10 次有效样本的 §3.3 结果，同时给出完整样本均值、逐例 `r≥1` 及总体倍率，对照 §7。异常调用说明原因、保留日志并补采有效序列。两套结论分别列示，验收口径差异待任务方确认。
- `verify_performance.py` 取 GTest 整数毫秒墙钟时间，包含 Host、准备和验证，忽略零毫秒/缺基线的比值，对舍入后的有效子集求平均；脚本退出成功可能仍有 NO_REF。固定源码另有 NPU event 计时，默认 5 次预热、50 次测量。二者可帮助诊断，正式报告按 200/200 个 case 核对原始 msprof 样本、SUCCESS 和同步完成状态。
- 候选调优按瓶颈分组：小方阵比较更小 tile 的单核启动；大方阵比较 2×2 组与较浅 L1 预取；瘦长形状比较不同核网格及退化组的负载。分别记录有效 tile 数、尾块占比、Cube 有效计算量 `2mnk`、搬运字节与 task duration。所有候选先复核九种转置和写保护，再用同一组性能 case 比较。一般 α/β 路径另计 W 一写一读至少 `8mn` 字节的代价。

后续自验交付需按任务书 §4–§5 留存测试代码、CSV、复现步骤、软硬件及代码版本、精度与性能报告、日志和截图，注明实现目录 `blas/gemm/arch35/`、测试目录 `test/gemm/hgemm/arch35/` 及产品支持范围。本文中的算例、预算和基线均为设计依据，950PR 运行数据待采集。

## 5.2 兼容性分析

接口沿用公共 C 符号、参数次序、`int` 尺寸、Host 半精度指针和 ops-blas 状态码，其他产品线可共用声明。对接 cuBLAS 调用者时，需将 handle/stream、枚举和半精度位模式对应到本库，标量应放在 Host。升级时以紧凑和 padded 两种布局回归公共入口，复核工作区所有权、既有状态码、同 stream 的异步顺序以及 β=0 免读旧 C 的行为。
