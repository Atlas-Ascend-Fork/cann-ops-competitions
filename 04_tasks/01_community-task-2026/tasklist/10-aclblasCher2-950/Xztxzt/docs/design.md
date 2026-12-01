# 一、需求背景

## 1.1 需求来源

10 月社区任务要求在 Atlas 950PR 上使用 Ascend C 实现单精度复数 Hermitian 秩 2 更新 `aclblasCher2`。功能对齐 cuBLAS，精度对照 Netlib，性能对照任务包提供的 GPU 基线。任务包 SHA-256 为 `5cbdbd3b13a694c7f0c8028db54568216f637b4891c053d5b453bff2b3adabb8`，以下条款号均指包内 `aclblasCher2_Atlas950PR_task_doc.md`。[任务详情](https://www.hiascend.com/activities/task-center/details/a02b1193767b4b26a31e7a198375c25c) · [正式任务书与测试附件](https://www.hiascend.com/p/resource/202610/eb80f609e68a4b27ad7601ba02f4f49a.zip)

## 1.2 背景介绍

HER2 用两个复向量更新 Hermitian 矩阵，数学定义为 `A ← A + alpha·x·yᴴ + conj(alpha)·y·xᴴ`，其中 H 表示共轭转置。调用方只提供一个有效三角，另一半由共轭对称性隐含。按列访问这一三角，可直接原地累加，省去构造两张外积矩阵的存储和搬运。

### 1.2.1 aclblasCher2 实现优化

任务书 §2.3 记录的是发布任务时缺少公共声明的状态。在本文核对的 ops-blas 提交 `92a674c7de12f754dd1da905c667f79c7567ec91` 中，公共声明、arch35 Host、SIMT 与向量内核均已存在。设计沿用这一条调用链，关注地址范围、向量路径准入和验收覆盖。TBE 源文件、算子信息库和 ACLNN 两段式接口均不适用于这个 BLAS 入口。[公共头文件](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/include/cann_ops_blas.h) · [arch35 源码目录](https://gitcode.com/cann/ops-blas/tree/92a674c7de12f754dd1da905c667f79c7567ec91/blas/syr2/arch35)

### 1.2.2 aclblasCher2 标杆现状分析

cuBLAS `cublasCher2` 提供接口语义和性能参照。可逐行核对的计算流程来自精度标杆 Netlib BLAS 3.10.0 的 `BLAS/SRC/cher2.f`，经 `cblas_cher2(CblasColMajor, ...)` 调用。下图描述该参考实现。[cuBLAS 12.4 HER2](https://docs.nvidia.com/cuda/archive/12.4.1/cublas/index.html#cublas-t-her2) · [Netlib 3.10.0 CHER2 源码](https://github.com/Reference-LAPACK/lapack/blob/aa631b4b4bd13f6ae2dbab9ae9da209e1e05b0fc/BLAS/SRC/cher2.f)

#### 1.2.2.1 标杆算子支持的数据类型和数据格式

| 对象 | 类型与位置（任务接口） | 存储和用途 |
| --- | --- | --- |
| alpha | Host 上的一个 complex64 | 实、虚各一个 FP32；无 beta |
| x、y | Device 上的 complex64 数组 | 各含 n 个逻辑元素，物理起点与有符号元素步长共同确定地址 |
| A | Device 上的 complex64 数组 | 普通列主序 ND，逻辑 n × n，物理 lda × n；只引用所选三角含对角 |
| handle、uplo、n、incx、incy、lda | Host 句柄、填充枚举和四个 int | UPPER / LOWER 决定有效区域；接口无转置参数 |

#### 1.2.2.2 标杆算子实现描述

采用零基下标。对列 `j`，置 `p = alpha * conj(y[j])`，`q = conj(alpha * x[j])`。非对角按 `(A[i,j] + x[i]*p) + y[i]*q` 更新。对角取旧实部加 `Re(x[j]*p + y[j]*q)`，写回纯实数。若列头 `x[j]` 和 `y[j]` 同为复零，Netlib 跳过该列乘加，仅把对角置为原实部。这一分支避免其他行的 Inf 与零相乘污染本应保留的值。

Netlib 先检查 uplo、n、两个步长和 lda，非法参数交给 XERBLA，合法时才检查空规模或零 alpha。随后按三角与单位步长组合遍历，非单位步长分别维护 x、y 下标。上三角先更新对角上方再处理对角，下三角先处理对角再更新下方。负步长从物理数组高端向低端遍历。

#### 1.2.2.3 标杆算子实现流程图

```mermaid
flowchart TD
    A["Netlib CHER2"] --> B{"结构参数合法"}
    B -->|否| E["XERBLA 并返回"]
    B -->|是| C{"n 或 alpha 为零"}
    C -->|是| F["返回"]
    C -->|否| D["按 uplo 和步长设置行区间与起点"]
    D --> J{"还有下一列"}
    J -->|否| F
    J -->|是| K{"两个列头均为复零"}
    K -->|是| Z["仅保留对角实部"]
    K -->|否| P["计算两项列系数"]
    P --> U{"上三角"}
    U -->|是| H["更新上方元素 再写实对角"]
    U -->|否| L["写实对角 再更新下方元素"]
    H --> J
    L --> J
    Z --> J
```

# 二、需求分析

## 2.1 外部组件依赖

运行目标为 CANN 9.1.0 和 Ascend 950PR，依赖 Ascend C 编译与运行时、ACL stream。测试侧用 C++ GTest 加载 CSV，链接 Netlib CBLAS 3.10.0 产生 golden。附件记录的 H100 基线环境为 NVIDIA 驱动 550.54、CUDA 12.4、cuBLAS Host pointer mode。GPU 和 CBLAS 均不进入 NPU 算子的运行路径。

## 2.2 内部适配模块

| 模块 | 固定提交中已有的职责 | 本设计采用方式 |
| --- | --- | --- |
| `include/cann_ops_blas.h`、`include/cann_ops_blas_common.h` | 公共符号、状态码、枚举和 `aclblasComplex {float real; float imag;}` | 950PR 与其他产品线共用 ABI |
| `blas/syr2/arch35/cher2_host.cpp`、`cher2_tiling_data.h`（同目录） | 参数校验、按值传递形状、步长、alpha、线程数及选择启动函数 | 核对结构错误优先级，补充可表达地址范围的设计检查 |
| 同目录 `cher2_kernel.cpp`、`cher2_aiv_kernel.cpp` | 通用有符号步长 SIMT 路径和单位步长向量路径 | 两者共享列所有权、共轭公式与写保护合同 |
| `test/syr2/cher2/` | 公共参数、CBLAS golden、精度与性能工具；arch35 子目录含用例与回归测试 | 按任务包原始 case 名逐项回查，附加用例单列 |

源码定位见[公共类型](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/include/cann_ops_blas_common.h)、[Host 实现](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/blas/syr2/arch35/cher2_host.cpp)和[测试目录](https://gitcode.com/cann/ops-blas/tree/92a674c7de12f754dd1da905c667f79c7567ec91/test/syr2/cher2)。

## 2.3 需求模块设计

任务只有一个接口。上下三角、连续与带步长向量都由同一入口处理。

### 2.3.1 Ascend C 算子原型

```cpp
aclblasStatus_t aclblasCher2(
    aclblasHandle_t handle, aclblasFillMode_t uplo, const int n,
    const aclblasComplex* alpha,
    const aclblasComplex* x, const int incx,
    const aclblasComplex* y, const int incy,
    aclblasComplex* A, const int lda);
```

按值 int 的顶层 const 不改变函数类型。alpha 只在 Host 解引用，x、y 为只读 Device 物理基址，A 为唯一的读写 Device 指针。普通标量返回值为状态码，矩阵结果在原存储上可见。

### 2.3.2 Ascend C 算子相关约束

设 `n > 0`，`0 ≤ k < n`。向量最少占 `1+(n-1)*abs(inc)` 个复数，元素偏移在 `inc>0` 时为 `k*inc`，在 `inc<0` 时为 `(n-1-k)*abs(inc)`。例如 n=3、incx=-2 时顺序为 4、2、0；调用方传物理首地址。A 的元素偏移为 `j*lda+i`，每元素 8 字节。UPPER 只访问 `0 ≤ i ≤ j < n`，LOWER 只访问 `0 ≤ j ≤ i < n`，每列 `[n,lda)` 都是 padding。此处的共轭转置由公式确定。接口无广播、批次数、指针数组、批间 element-stride 或通用视图参数。

§2.1 要求支持任意非零步长；附件 `TC_ED_219/220` 却将 n=16 的 incx/incy=`INT_MIN` 列为 `INVALID_VALUE`。固定提交也在 quick return 前排除此值。64 位扩展可以表达该步长，不能用 32 位 abs 溢出证明任务书禁止它。复现附件时保留两条原判据，将与正式值域的差异单列；按任务书完整值域设计时，应仅拒绝零步长，使用 64 位偏移和受检字节跨度；例如 n=1 时即使 inc 为 INT_MIN 也只访问元素 0。此方案与两条附件期望不能同时成立，需在验收前确认契约，同时保留现行结果与正式要求的差异。

# 三、需求详细设计

## 3.1 调用方式

调用方创建 handle 并用 `aclblasSetStream` 绑定 stream，准备 Host alpha 和 Device 数组，单次调用公共入口。Host 将 alpha 的两个分量复制进按值传递的 `Cher2TilingData`，在 `handle->stream` 上直调一个 kernel。quick return 不启动任务。正常下发返回后，调用方在读取 A、复用或释放相关 Device 内存前等待该 stream 完成；其他 stream 使用同一矩阵需建立依赖。Host 返回 SUCCESS 表示通过同步检查并完成下发流程，执行结果还需核对同步状态。

## 3.2 需求总体设计

对每列先求两个系数，再流式读改写一个连续三角列段。每个元素只归一个核所有，运算无跨核归约，也无需为两个外积申请 Device 全局 workspace。

### 3.2.1 Host 侧设计

校验按下列次序短路。状态名均带 `ACLBLAS_STATUS_` 前缀。

1. handle 为空返回 `HANDLE_IS_NULLPTR`。先判 `n<0` 返回 `INVALID_VALUE`，再判非法 uplo 返回 `INVALID_ENUM`，分别覆盖附件中的负 n 与非法枚举组合、非法枚举与空 alpha 组合。
2. 检查 `incx/incy ≠ 0`、`lda ≥ max(1,n)`、`alpha != nullptr`；失败返回 `INVALID_VALUE`。现有实现还在此处理 2.3.2 所列的 `INT_MIN` 差异。
3. 结构合法后，若 n=0，或 Host alpha 实虚部均为零（含有符号零），返回 SUCCESS。x、y、A 均可为空，不访问其存储，对角也维持原字节。
4. 其余调用要求 x、y、A 非空；任一为空返回 `INVALID_VALUE`。现有 Host 检查 `n*lda` 是否超过 `SIZE_MAX/8`。设计同时检查 x/y 的跨度，将 inc 先提升至 int64，再取绝对值；用除法上界校验元素数、字节数和地址端点可表达后再乘加。裸指针的实际分配长度由调用方保证。
5. 从平台读取可用 AIV 核数，固定实现读得零时返回 `EXECUTION_FAILED`。其余按下列规则组装启动参数并下发。[平台查询实现](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/blas/common/helper/host_utils.h)

#### 3.2.1.1 分核策略

令 C 为平台返回的 AIV 数。通用路径取 `B=min(C,n)` 个 block，每核线程数为 `min(256,max(32,32*ceil(n/32)))`；向量路径取 `B=8*floor(C/8)`。block b 处理 `j=b,b+B,...<n` 的整列，列内有效长度分别为 `j+1` 或 `n-j`。循环分列将长短列分散给各核，跨核之间没有重复列。SIMT 线程 t 从有效行下界加 t 开始，以 block 内线程数为步幅更新。向量路径的 B 为 8 的倍数，使同一核的下三角起始行保持同一模 8 余数。

#### 3.2.1.2 数据分块和内存优化策略

现有向量路径的 `CAPACITY=4096+64` 是每个 FP32 平面的元素数。x、y 的实虚分量占四个平面，交错复数暂存区占两个，两组复系数再占四个。每核显式 UB 合计 `10*(4096+64)*4 = 166400 B`，附加的 64 个元素容纳尾部整寄存器访问。这是该实现的申请量。设计准入时应验证“申请量 + 同时存活的其他 UB 开销 ≤ 目标平台可用 UB”；预算不足则选通用路径。SIMT 直接访问 GM，使用线程私有中间值，无上述整向量 UB 申请。[向量内核](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/blas/syr2/arch35/cher2_aiv_kernel.cpp)

UPPER 搬全长 x/y；LOWER 的核 b 从 `shift=b mod 8` 搬至 n，列 j 对应本地行首 `j-shift`。交错输入在 UB 中拆成实虚平面，系数只算一次。A 每列从 `j*lda+begin` 起搬 `8*count` 字节，UPPER 为 `(begin,count)=(0,j+1)`，LOWER 为 `(j,n-j)`。向量末轮按 64 个 FP32 lane 分组，补齐和掩码限于 UB；GM 搬出长度仍是 `8*count`。对于普通非零输入，三角共有 `T=n*(n+1)/2` 个元素，仅 A 的一读一写即有 `16*T` 字节有效流量。测试侧还需另计原矩阵、golden、备份和向量同时驻留的内存；附件的 512 MB 是测试预算，任务书 §3.4 未规定硬件容量指标。

#### 3.2.1.3 tilingKey 规划策略

固定实现直接选择启动函数。双步长均为 +1、`256 ≤ n ≤ 4096` 且 `C ≥ 8` 时使用 `cher2_aiv_kernel_do`，其他规模和步长使用 `cher2_kernel_do`；前述 UB 准入检查为设计补充。后者按 uplo 和 x/y 首地址是否都满足 8 字节对齐选模板，未满足成对读取条件时按两个 FP32 分量加载。公开接口维持结构体的自然对齐。分派不依赖图引擎的 tilingKey 注册。[SIMT 入口](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/blas/syr2/arch35/cher2_kernel.cpp)

### 3.2.2 Kernel 侧设计

#### 3.2.2.1 Kernel 侧实现描述

通用路径按有符号步长获取逻辑行、列向量值，64 位计算 GM 下标。复乘 `(a+ib)(c+id)` 分解为 `(ac-bd, ad+bc)`，各乘积和加减使用 FP32。保持 1.2.2.2 的括号顺序和零列头分支，对角只用旧实部得到新实部，再显式写入虚部零。SIMT 源码用独立舍入的中间值；向量核拆开乘与加减，避免改用低精度、融合重排，或把对角简化成两倍某一项而改变溢出与抵消行为。列头含 NaN 时不能走双零分支。

向量核先搬向量并计算 p、q，循环中复用同一个 A 列段缓冲。搬入完成后通过 MTE2 到向量的事件再消费，向量计算后完成屏障再修正对角和搬出；等待 MTE3 到 MTE2 的事件后才能复用该缓冲。搬入可能包含有效对角的旧虚部，最终对角结果独立由旧实部重算，忽略原虚部。SIMT 直接跳过旧虚部读取。两条路径的核内临时值随调用结束释放，没有跨调用缓存或用户 workspace 生命周期。

#### 3.2.2.2 Ascend C 实现流程图

```mermaid
flowchart TD
    H["Host 校验 handle 和结构参数"] --> V{"结构合法"}
    V -->|否| E["返回对应状态码"]
    V -->|是| Q{"n 或 alpha 为零"}
    Q -->|是| R["成功返回"]
    Q -->|否| M["核对数据指针 地址范围和核数"]
    M --> G{"可下发"}
    G -->|否| E
    G -->|是| S{"符合向量路径条件"}
    S -->|是| A["在绑定流启动 AIV 向量核 缓存向量与系数"]
    S -->|否| T["在绑定流启动 SIMT 核 按步长取值"]
    A --> J["各核循环处理所属列"]
    T --> J
    J --> K{"两列头均为复零"}
    K -->|是| Z["保留实对角 清零对角虚部"]
    K -->|否| U["更新选中列段 单独写纯实对角"]
    Z --> N{"本核还有列"}
    U --> N
    N -->|是| J
    N -->|否| F["核结束 调用方同步后读取 A"]
```

#### 3.2.2.3 与标杆流程的差异及原因

Netlib 依 Fortran 顺序扫描，检查枚举先于 n；任务附件以状态码区分复合错误，Host 因而先判 n。计算阶段按列并行，向量路径在核内缓存各列系数，SIMT 将行分给线程。各列无数据依赖，元素内部仍按标杆次序累加。所有有效列都要写纯实对角，包括列头均为零的列；只有整次调用 quick return 才完全保留输入。对应三角以外的元素从始至终不进入读写区间。

## 3.3 支持硬件

| 目标产品 | 软件环境 | 适配范围 |
| --- | --- | --- |
| Atlas 950PR（Ascend 950PR） | CANN 9.1.0，arch35 | 单矩阵、complex64、两种 uplo、Host alpha、handle 绑定 stream |

## 3.4 算子约束限制

A 的有效三角必须可读写，x/y 的所有被引用元素必须可读。两个只读向量可共享存储；若 A 的写区域与向量读区域重叠，其他列可能读到更新后的输入，任务书未约定这种别名的结果，本设计要求调用方避开该重叠。跨 stream 并发写同一矩阵同样需由调用方排序。n 为运行时 int 标量，不依赖动态 shape 编译。接口没有紧凑三角打包、行主序、Device alpha 或额外 dtype 变体；无跨平台逐位一致性要求。

# 四、特性交叉分析

| 交叉场景 | 重点观察 |
| --- | --- |
| 下三角 × 负步长 × lda padding | 例如 n=3、lda=5、incx=-2、incy=3，列 1 只更新偏移 6、7，读取列头 x[2]、y[3]；偏移 5、8、9 必须原样保留 |
| 零列头 × 非有限值 | 用其他行含 Inf、当前两列头为零的输入，核对非对角旧值；将旧对角虚部设为 NaN，正常更新后精确为零 |
| 零 alpha × 非法结构 | 空 x/y/A 在合法 no-op 上成功；非法 lda、零步长或空 alpha 仍返回结构错误。非零 n 的 no-op 逐字节比整张 A |
| 分派边界 × 尾块 | 在 255/256、4096/4097、非 64 倍数、4 字节但非 8 字节对齐及最后一个短列处，对比两路径输出，检查列间和末列边界 |
| 异步 × 原地 | 同一 stream 连续两次更新，顺序构造 golden；独立 stream 用独立缓冲验证并行，读回前检查同步结果 |

# 五、可维可测分析

## 5.1 精度标准/性能标准

**用例清单。** 附件 `test_cases/cher2_test.csv` 扣除表头有 1,200 行。精度及接口用例 1,000 行，包括 L0 4、SQ 46、AB 16、LD 18、INC 72、FL 18、CV 16、ED 32、EX 778；另有 PF 200 行。两个三角均覆盖，INC 为 ±1/±2/±3 全组合；有效精度规模含 0 至 2048 的边界及非对齐尺寸，另有 n<0 的负例。对每个 case 核对名称、状态与输入参数；额外覆盖空 handle、同时出错时的优先级、只空一个数据指针、`n=1` 纯虚 alpha、强抵消、列头双零和边界尾列。基准用例的快返、状态错误与数值更新应分别计数。

**数据分布。** 任务书要求 x、y、A 与随机 alpha 的实虚部独立采样，均匀分布 [-5,5] 与正态分布各 50%，正态的 μ∈[-5,5]、σ∈[0.1,2]，另测全零、交替、极值、Inf、NaN 及固定 alpha。附件 `gen_csv.py --dist mixed` 仍按均匀方式生成，alpha 使用预置值。原始 1,000 条保留；固定提交的 GTest 已为每条非 PF 用例增加 NORMAL 派生项，另有 32 条配平的随机 alpha 用例，记录种子、分布和特殊填充。附件脚本默认重新生成基线会清空 gpu_ms，验收使用原包数据。[arch35 GTest](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/test/syr2/cher2/arch35/cher2_test.cpp)

**精度。** 从同一份 A 初值分别运行 NPU 和 Netlib 3.10.0 的 `cblas_cher2`，原始 x/y 基址、inc、lda 和 uplo 相同。输出同步后，仅在有效三角逐项比较实部与虚部，两组分别判定。按 §3.2 和指定版本的生态精度标准执行下列规则。[固定版混合容差标准](https://gitcode.com/cann/opbase/blob/28a1ce52ae856353589841226a0002af73314a6b/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) · [上游比对实现](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/test/syr2/cher2/cher2_golden.h)

- 双方有限时，单点条件为 `abs(actual-golden) ≤ 2⁻¹³ * (1+abs(golden))`。每个分量须同时满足有限点匹配率 ≥ 0.99 和最大绝对误差 ≤ `max(0.01,32*ULP(g))`，g 是最大误差点的 FP32 golden。额外记录测试工程指标，按 CSV 的 `mere_threshold=0.00012207031`、`mare_multiplier=10.0` 分别检查 MERE 和最大相对误差，保留生态判据。
- 含非有限值的点单独计数。双 NaN、同号 Inf、NaN 与任一符号 Inf 配对为通过；异号 Inf 或仅一方有限为失败。要求非有限点全部通过，有限点为空时记录数量为零，避免除零。
- 对角虚部正常更新后须精确为零，比附件 README 的容差断言更严格。给未引用三角及 lda padding 填入能区分地址的哨兵，前后逐字节比对；对 x/y 连同步长空隙作只读校验。哨兵能发现写坏，读边界还须审查两路径的 GM 访问区间，并在后续测试中配合内存访问检查。用不同哨兵重复运行可检查未选中数据对结果的影响。
- 附件 `verify_accuracy.py` 解析 GTest 行、排除 PF，本身不计算混合容差，超时或零匹配也可能得到零失败。验收须核对进程退出状态、预期 case 全集、逐分量统计与结构断言，缺项记为未验证。

**性能。** `gpu_baseline.csv` 有 200 条非空 H100 毫秒值，与 200 条 PF 按顺序及七个参数（uplo、n、alpha 两分量、incx、incy、lda）对应。共有 195 种参数键，五组重复键的基线值相同，保留每个 case 名和基线 id。附件全部 PF 均为 alpha=(1,0)、incx=incy=1、lda=n，n 从 1 到 4096。任务书 §3.3 还提到更多步长组合，拟补两种 uplo 的正负非单位步长、混合步长和 padding，在相同 GPU 条件取得对应基线后逐例验收，不套用连续数据。下表取原附件前四条，右栏仅为按阈值换算的上限。

| n | uplo | H100 基线（ms） | NPU 耗时上限（µs） |
| ---: | --- | ---: | ---: |
| 512 | UPPER | 0.005768 | 14.420 |
| 1024 | LOWER | 0.006101 | 15.2525 |
| 2048 | UPPER | 0.011525 | 28.8125 |
| 4096 | LOWER | 0.054474 | 136.185 |

每例使用 msprof op 的 `Task Duration(us)`，成功下发并同步后取有效样本。§3.3 指定预热 5 次后连续 10 次的算术平均，§7 要求有效样本 >10，附件 README 又要求 >50。采用固定提交测试工程的 5 次预热 + 60 次有效采样，同一序列分别报告首 10 次与全部 60 次均值，逐例都要求 `Avg_us ≤ 2.5*1000*gpu_ms`（即 GPU/NPU 耗时比 ≥ 0.4）。保存原始样本；异常返回或同步失败的记录单列并重采完整序列。控制每组 A 初值，复位、同步、传输和 golden 计算在计时段外。[上游性能采集脚本](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/test/syr2/cher2/verify_performance.py)

附件同名 `verify_performance.py` 读取 GTest 整数毫秒墙钟，可能把不足 1 ms 或失败用例标为 NO_REF，不能给出上述 kernel 均值。后续调优按规模比较 SIMT 与向量路径，在相同输入下观察小 n 的 task duration、大 n 的有效带宽 `16*T/耗时` 及跨步读取开销，再决定是否调整 256 的分界。保留全部原始 case、输入种子、分量统计、性能明细、截图和日志，附复现环境、代码提交与步骤。本稿没有上板测量结果。

## 5.2 兼容性分析

公共签名及 `aclblasComplex` 的实虚布局已由固定提交中的各产品线共享。950PR 的启动策略、分块、预算检查或测试扩展均放在已有 arch35 工程内；保留公共状态码、物理基址约定和原地异步可见性。后续验收材料按任务书给出实现与测试的固定版本、`blas/syr2/arch35/` 和 `test/syr2/cher2/arch35/` 目录、产品支持表及复现说明。对于 `INT_MIN`，在任务书与附件统一前同时披露正式要求、既有行为和用例结果。
