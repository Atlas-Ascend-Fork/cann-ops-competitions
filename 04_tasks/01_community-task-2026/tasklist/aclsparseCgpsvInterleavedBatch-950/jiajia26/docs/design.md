# aclsparseCgpsvInterleavedBatch（Ascend 950）算子设计文档

## 一、需求背景

### 1.1 需求来源

本设计文档对应 2026 年 12 月社区任务 `aclsparseCgpsvInterleavedBatch 算子开发（950）`。任务要求使用 C++、Ascend C 与 `ops-sparse` 工程，在昇腾 950 上新增 complex64 五对角线性方程组批量求解能力，接口对标 CUDA Toolkit 12.6.3 对应 cuSPARSE 的 `cusparseCgpsvInterleavedBatch_bufferSizeExt` 与 `cusparseCgpsvInterleavedBatch`，算法固定为 QR（通过正交分解求解）。

实现目标仓库为 [`cann/ops-sparse`](https://gitcode.com/cann/ops-sparse) 的 `master`；设计文档按社区流程提交至 `cann/cann-ops-competitions` 对应任务与贡献者目录的 `docs/design.md`。设计依据包括：当前任务书、随包 `test_cases/accuracy_fixed_200.json` 与 `test_cases/accuracy.yaml`、`test_cases/acceptance_common/` 的输入构造/比较器/采集器、`test_cases/official_performance.json` 冻结的 203 条性能用例，以及 `test_cases/performance/gpu_performance_cgpsvInterLeavedBatch.csv` 的 GPU 实测基线。

### 1.2 背景介绍

#### 1.2.1 现有实现与复用边界

`ops-sparse` 已有三条相邻能力，可直接复用工程约定，但不能直接复用数值实现：

| 现有路径 | 可复用内容 | 不可复用原因 |
| --- | --- | --- |
| `sparse/gpsv_interleaved_batch/arch35/` | 实数五对角 SIMT QR/Givens、32 batch/block 的 launcher、5 段 workspace、参数校验顺序、`aclrtPeekAtLastError` 下发检查 | 只处理 `float`，旋转、回代与除法均为实数运算 |
| `sparse/gtsv_interleaved_batch/arch35/` | 交错布局的 batch 并行方式与测试接入方式 | 三对角、实数 |
| `sparse/cgtsv2/`（arch22/arch35） | 复数 ABI、复数缩放除法与 workspace 生命周期的设计经验 | 三对角、RHS 按列连续（非交错 batch）、带选主元，算法与布局均不同 |

因此 Cgpsv 需要新增：公共 complex64 类型与两条接口、复数 Givens 旋转、复数 Smith 除法、复数 `hypot`、复数回代，以及独立的 `sparse/cgpsv_interleaved_batch/arch35/` 目录与测试工程。不能通过修改 `aclsparseSgpsvInterleavedBatch(float*)` 的参数类型完成扩展。

公共头已有 `aclsparseComplex {float x; float y;}`（别名 `aclsparseComplex_t`），Cgtsv2 复用了该类型。本任务要求公共 ABI 使用 `aclsparseComplex64 {float real; float imag;}`，因此计划新增独立结构体：两者内存布局兼容（均为 2×float32，偏移 0/4，大小 8 字节），但在 C++ 中是不同类型，不通过指针强转混用，也不改动既有类型与实数接口。

#### 1.2.2 算法与布局分析

每个批次 `b ∈ [0, batchCount)` 对应一个 m 阶五对角复矩阵 `A^(b)`，五条对角线距主对角线偏移 −2、−1、0、+1、+2，分别由 `ds/dl/d/du/dw` 给出：

```text
A^(b)[i, i-2] = ds[i,b]    A^(b)[i, i-1] = dl[i,b]    A^(b)[i, i] = d[i,b]
A^(b)[i, i+1] = du[i,b]    A^(b)[i, i+2] = dw[i,b]
```

五条系数数组与右端项 `x` 统一采用行主序交错布局，逻辑 shape 为 `[m, batchCount]`，元素 `(i,b)` 位于 `i*batchCount+b`。`x` 输入 RHS、输出解，原地覆盖；五条系数数组只读，求解前后逐位不变。

对每个批次，QR 分解用复 Givens 旋转逐行消去两条下对角线 `ds`、`dl`，得到上三角带状矩阵 `R`（填充产生第 4、5 条上对角线），同时对 `x` 施加相同酉变换得到 `b'`，再回代求解。算法不做选主元，与本任务"固定 QR"的口径一致；奇异或数值困难输入按 IEEE-754 传播 Inf/NaN，不作为常规精度通过。

端点零约束是**输入契约**：`ds[0..1]=0`、`dl[0]=0`、`du[m-1]=0`、`dw[m-2..m-1]=0`。裸指针 ABI 无法检查设备数组内容，Kernel 也不能跳过这些位置（旋转会读取 `du[m-1]`、`dw[m-2]`、`dw[m-1]`），因此该约束由调用方保证，测试用例逐例构造并核对。

规模上，最大性能用例为 `m=16384, batchCount=8`；内存专项为 `m=batchCount=4096`，仅系数与 RHS 的逻辑数据量即 `6*m*batchCount*8 = 805,306,368 B`（768 MiB），超过任务书 500 MiB 阈值。这决定了后文内存验收路线的选择。

#### 1.2.3 任务包与验证边界

| 材料 | 设计用途与约束 |
| --- | --- |
| 任务书 | 公开 ABI、动态尺寸、950PR 正式验收、精度/性能/内存及交付要求 |
| `accuracy_fixed_200.json` + manifest | 官方 ATK 输出的 200 条固定用例（manifest 记录 `atk_version=26.11.11` 与 SHA256），逐例 spec/seed 冻结，不再改写 |
| `accuracy.yaml` + `atk/` 插件 | 现场生成 800 条随机用例；分布、特殊值与非法参数由插件按固定规则注入 |
| `official_performance.json` / GPU CSV | 203 条冻结性能清单与 cuSPARSE 实测中位数；GPU/NPU 读同一清单并核对输入指纹 |
| `acceptance_common/` | CPU complex128 Golden、物理布局、输入保护校验、Kernel/Event 采集、内存采集与正式比较器 |
| ATK | 用例生成与执行的唯一官方入口（`atk case` / `atk task`），不得用自制 JSON 替代 |

## 二、需求分析

### 2.1 需求描述

计划采用 aclsparse Legacy C++ API 直接调度 arch35（DAV-3510）Ascend C SIMT Kernel，实现 complex64、`algo=0`（QR）、交错布局、RHS 原地更新、workspace 查询与异步 stream 执行。求解不在接口内做设备同步，不把系数或中间状态回读到 Host。

### 2.2 接口与参数分析

#### 2.2.1 公共复数 ABI 与接口

在 `include/cann_ops_sparse.h` 新增类型与两条声明（不修改既有声明）：

```cpp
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

头文件内提供布局断言，C++ UT 另补 standard-layout 与 trivially-copyable 检查：

```cpp
static_assert(sizeof(aclsparseComplex64) == 8, "aclsparseComplex64 must be 8 bytes");
static_assert(alignof(aclsparseComplex64) == alignof(float), "unexpected alignment");
static_assert(offsetof(aclsparseComplex64, real) == 0, "real must be at offset 0");
static_assert(offsetof(aclsparseComplex64, imag) == 4, "imag must be at offset 4");
```

系数指针沿用对标接口的可写声明，但昇腾实现只更新 `x`；`ds/dl/d/du/dw` 不写入。声明沿用公共头既有导出与语言链接约定（`extern "C"`）。状态码、`aclsparseHandle_t`、128 字节对齐的 workspace 约定全部复用公共库既有定义，不新增枚举或句柄类型；兼容性由 C++ UT 同时覆盖新旧复数类型。

#### 2.2.2 输入、输出和属性

| 参数 | 角色 | 类型 | Shape / 布局 | 约束与行为 |
| --- | --- | --- | --- | --- |
| `handle` | 输入 | `aclsparseHandle_t` | 标量 | 有效句柄，提供执行 stream；空句柄报错且不下发。与数据同设备由调用方保证（裸指针无法校验设备归属） |
| `algo` | 属性 | int32 | 标量 | 仅 `0`（QR）；`1/2` 明确拒绝为不支持，其余整数拒绝为非法值 |
| `m` | 属性 | int32 | 标量 | `m>=1`；与 `batchCount` 的乘积须 checked 无溢出 |
| `ds/dl/d/du/dw` | 输入，只读 | complex64 | 交错 `[m,batchCount]`，各 `m*batchCount` 元素 | 端点零约束见 1.2.2；求解前后逐位不变 |
| `x` | 输入输出，原地 | complex64 | 交错 `[m,batchCount]`，至少 `m*batchCount` 元素 | 输入 RHS，输出解；逻辑 shape 不变 |
| `batchCount` | 属性 | int32 | 标量 | `batchCount>=1` |
| `pBufferSizeInBytes` | 独立输出 | `size_t*` | Host 标量指针 | 非空；查询写所需字节数，不访问设备数据 |
| `pBuffer` | 工作区 | `void*` | 连续字节地址 | `m>1` 时非空、128 字节对齐、容量不小于查询值，且与输入输出不重叠 |

元素地址为 `i*batchCount+b`（`0<=i<m`，`0<=b<batchCount`），不得把每个批次当作连续矩阵拼接。没有独立 X、组内独立尺寸、广播、转置视图或任意 stride 入口；`m`、`batchCount` 为运行时参数，性能清单中的尺寸上限不是公开 ABI 上限。裸指针 API 无法获知调用者缓冲区容量、实际 dtype 或 Tensor stride，容量由上层封装保证；不声称底层必能发现任意越界指针。

#### 2.2.3 参数校验与错误边界

query 与 compute 共用整数校验与布局计算函数。compute 的错误优先级由 C++ UT 固定如下；query 的顺序为 handle → `pBufferSizeInBytes` → algo → m → batchCount → checked 布局（与既有 Sgpsv 的 query 一致，输出指针检查先于整数校验）：

| 顺序 | 条件（compute；第 5 项仅 query） | 计划行为 |
| --- | --- | --- |
| 1 | 空 `handle` | `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` |
| 2 | `algo<0` 或 `algo>2` | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 3 | `algo==1` 或 `algo==2` | `ACL_SPARSE_STATUS_NOT_SUPPORTED`（非本任务范围，明确拒绝） |
| 4 | `m<1`、`batchCount<1` | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 5 | （query）`pBufferSizeInBytes` 为空；在 query 顺序中紧接 handle 检查 | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 6 | compute 中 `ds/dl/d/du/dw/x` 任一为空 | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 7 | `m>1` 且 `pBuffer` 为空或未按 128 字节对齐 | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 8 | `m*batchCount*8`、分段对齐或 5 段字节数 checked 溢出 | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 9 | 取 stream / 查询 AIV 核数失败 | 沿用现有错误码（`INTERNAL_ERROR`），不下发 Kernel |
| 10 | Kernel enqueue 失败 | `ACL_SPARSE_STATUS_EXECUTION_FAILED`（`aclrtPeekAtLastError`） |
| 11 | 异步执行失败 | Host 返回 SUCCESS 不代表设备完成；调用方同步后按既有契约观察 |

补充约定：

1. `m==1` 时不需要 workspace，query 写 0，compute 允许 `pBuffer` 为空；`m>1` 的要求见上表第 7 项。
2. 库内不做任何设备内存分配，因此不产生 `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`；资源不足只可能出现在下发阶段（按第 10 项报告）。
3. 真正奇异、非有限或病态输入不改变返回码（仍为 SUCCESS），由 IEEE-754 在解中产生 Inf/NaN；任务书要求此类输入单列诊断，不并入常规精度通过率。
4. query 不 dereference 设备指针，允许系数与 `x` 为空指针；compute 的指针检查不能被 query 的宽松规则绕过。

### 2.3 需求拆解

| 工作项 | 实现边界 | 完成判据 |
| --- | --- | --- |
| 公共 ABI 与 Host | 新类型、两条接口、布局断言、checked 布局、stream 调度 | 类型/符号、错误码优先级、空 RHS/溢出/生命周期 UT |
| 复数 QR 数值路径 | 复数 Givens、缩放 `hypot`、Smith 除法、前向消去与回代 | 定向数值用例与官方 200+800 精度 |
| 动态尺寸与存储 | 5 段 workspace、int64 寻址、32 batch/block 的 grid-stride | 对齐/非对齐、m=1..4 边界、大 m、批量隔离 |
| 官方 ATK 适配 | `execute`/`prepare` 两个真实 NPU 入口，调用实际 C++ API | 当前 NPU stream 执行，无 CPU fallback，输入保护校验 |
| 性能与内存 | 203 条逐例 Kernel 中位数、内存专项 | 逐例倍率 ≥0.3；内存按选定路线达标 |
| 兼容与交付 | 既有 Sgpsv/Gtsv/Cgtsv2 与公共类型不回归 | 原路径回归、设计/代码/自测/验收状态分别记录 |

### 2.4 交付件与证据

| 交付件 | 计划内容 |
| --- | --- |
| 设计文档 | 本文（算法、布局、workspace、异步/并发/错误语义） |
| 算子源码 | `include/cann_ops_sparse.h` 增量、`sparse/cgpsv_interleaved_batch/arch35/`、接口文档 README |
| 测试与工具 | `test/cgpsv_interleaved_batch/` 的 GTest/CSV/CPU Golden、官方 ATK 200+800、性能与内存采集入口 |
| 自测报告 | 950PR/950DT 逐用例结果、环境、提交号、原始日志与 Profiler/内存证据 |
| `task_submission/` | 按任务书保留 `1 自验证步骤说明.md`、`2.1/2.2`、`3.1/3.2`、`4.1/4.2` 报告与日志 |

## 三、详细设计

### 3.1 算子分析

#### 3.1.1 数学定义与内存布局

对每个批次 `b`：

```text
A^(b) * x^(b) = rhs^(b),    x^(b) <- solution,    0 <= b < batchCount
```

`A^(b)` 只在五条对角线上非零。交错布局使同一行索引 `i` 的所有批次元素连续，这一点是选择 SIMT（一个线程处理一个批次）的关键：一个 warp 的 32 个线程访问 `i*batchCount+b` 时地址连续，形成合并访问；若按批次连续拼接则每个线程跨 `m` 步长访问，无法合并。

#### 3.1.2 复数 Givens 旋转的构造

旋转 `G` 作用于两行（当前主元行 `a` 与待消去行 `b`，`a,b ∈ C`），目标是使第二分量变为 0 且变换酉。计划采用 LAPACK `zlartg` 风格的实数余弦约定，与随包 CPU Golden 的构造一致：

```text
n     = hypot(|a|, |b|)
alpha = 1          ,  |a| == 0
      = a / |a|    ,  否则
c     = |a| / n          （实数）
s     = alpha * conj(b) / n
```

于是

```text
[  c        s ] [ a ]   [ alpha * n ]
[ -conj(s)  c ] [ b ] = [     0     ]
```

即新主元为 `α·n`（复数，模为 n），`c` 为实数、`s` 为复数。`n=0` 时取 `(c,s)=(1,0)`、主元为 0，旋转退化为恒等（与 Golden 的 `norm==0 → cosine=1, sine=0` 一致），后续行仍可能提供非零主元。

为避免中间量溢出/下溢：

1. `hypot` 不用 `sqrt(|a|²+|b|²)` 直接计算，而是先取 `scale=max(|a|,|b|)`；`scale==0` 走退化分支；否则用二次幂因子把 `|a|/scale`、`|b|/scale` 归一到 `[0,1]` 后再开方并乘回。二次幂指数按实数 Sgpsv 的上下界钳位（`[1,127]` 附近），保证放大/缩小因子本身是规范的 float。
2. `α=a/|a|`、`s=α·conj(b)/n` 的除法统一调用下文 Smith 除法助手（分母为纯实数时走 `|c|≥|d|` 分支，结果精度与直接除以实数一致），不在 QR 路径里出现裸 `z/w`。

旋转作用于任意一对复数元素时使用同一公式：

```text
u' = c*u + s*v
v' = -conj(s)*u + c*v
```

该式只包含复数乘加与一次共轭，不做除法，因此批量更新 5 条上对角与 RHS 时误差来源单一、可复现。

#### 3.1.3 前向消去与填充

按行推进（与实数 Sgpsv 的结构一致），对 `i=2..m-1` 执行两步：

1. **Step 1**：以 `(a,b)=(r_{i-2}.d, ds[i])` 构造旋转，消去 `ds[i]`。旋转后第 `i-2` 行被定稿：其 `d',du',dw',d4',d5'` 与 `b'` 写入 workspace，同时第 `i` 行的 `dl,d,du,dw,b` 被更新。
2. **Step 2**：以 `(a,b)=(r_{i-1}.d, dl[i])` 构造旋转，消去 `dl[i]`。旋转后第 `i-1` 行定稿并成为新的 `r_p2`，第 `i` 行成为新的工作行 `r_p1`。

`m>=3` 时第 1 行只需 Step 2（因为 `ds[1]=0`）；`m=2` 只有一次旋转；`m=1` 直接做一次复数除法。消去完成后，R 的上带宽为 4（`d'` 之外还有 `du'/dw'/d4'/d5'` 四条上对角线），这正是 workspace 需要 5 段的根本原因。

每次调用都从只读输入重建全部状态，不复用 workspace 中的旧因子；`d4'/d5'` 在行末位置不写入也不读取，回代访问范围受 `i<=m-4`、`i<=m-5` 约束。

Golden 采用按列消去（对每列依次消去距离 1、2 的行），本 Kernel 采用按行消去（每行两次旋转）。两种顺序都是酉 QR，解的差异仅来自 FP32 舍入；精度按 3.2 节容差判定，不要求逐位一致。

#### 3.1.4 回代与 Smith 复数除法

设 `b'` 已写回 `x`，R 的五条对角线在 workspace 中。回代从 `i=m-1` 递减：

```text
x[i] = ( b'[i] - sum_{j=i+1..min(m-1,i+4)} R[i,j] * x[j] ) / R[i,i]
```

其中 `m-1`、`m-2`、`m-3`、`m-4` 四行分别只涉及 0、1、2、3 个上对角项，用展开分支处理；其余行进入主循环，循环携带 `x_{i+1}..x_{i+4}` 四个复数寄存器。

复数除法使用 Smith 两分支缩放算法（与 LAPACK `SLADIV` 同类）：

```text
被除数 z = (a, b)，除数 w = (c, d)：

若 |c| >= |d|:
    r   = d / c
    den = c + d * r
    q   = ( (a + b*r) / den , (b - a*r) / den )

否则:
    r   = c / d
    den = d + c * r
    q   = ( (a*r + b) / den , (b*r - a) / den )
```

计算前按分母最大分量的二进制指数做二次幂预缩放，结束后再缩放回来，避免 `c²+d²` 型中间量在极端幅值下溢出/下溢；分母全零时不抛错、不做特殊分支，直接由 IEEE-754 产生 Inf/NaN。该助手同时用于 `α=a/|a|`、旋转系数与回代除法，保证整条 QR 路径只有一种除法语义。

#### 3.1.5 数值性质与奇异语义

1. **无选主元**：算法固定为 QR，不引入行交换或其它数值路径，不使用迭代改进，不按用例编号、种子或分布标签切换分支。任务书明确"QR 与带选主元/其它数值路径不得混标"。
2. **输入前提**：普通有限值输入要求矩阵非奇异且适于 QR 求解；本设计不承诺对任意非奇异但高度病态的矩阵给出容差内的解，验收以任务书规定的用例与比较器为准。
3. **对角占优输入**：官方用例的主对角按 `d = 2 + Σ|非对角|`（实部）构造，配合 `z/(1+|z|)·0.25` 的非对角缩放，矩阵严格对角占优，旋转角接近恒等，主元模长有界，长系统（`m=16384`）的 FP32 累积误差预计在 2^-13 容差内，最终以实测判定。
4. **奇异/非有限**：`R_{ii}=0` 时回代产生 Inf/NaN，返回码仍为 SUCCESS（与既有 Sgpsv、cuSPARSE 的契约一致）；不得通过跳过零项、特判 case 或引用未定义行为放宽任务规则。NaN/Inf 按 IEEE-754 自然传播，`0*Inf` 等语义与 CPU Golden 同式比较。
5. **确定性**：批次之间无共享可变状态，无原子操作、无跨线程归约；同一输入重复执行应得到逐位相同结果（`-0` 符号不影响比较口径）。

#### 3.1.6 支持数据类型和形状

| 对象 | GM 存储 / 计算 | 范围 |
| --- | --- | --- |
| `ds/dl/d/du/dw/x` | complex64（2×FP32 交错） | 交错 `[m,batchCount]`，不广播 |
| R 因子（workspace） | complex64，5 段（`d',du',dw',d4',d5'`） | `m>=2`；`m==1` 无 workspace |
| 地址与字节跨度 | int64 / checked size_t | `m`、`batchCount` 仍为公开 int32，乘法先扩宽 |
| CPU Golden | 同一 complex64 输入升 complex128 | 独立 banded QR（复数 Givens），不复用被测实现 |

### 3.2 算子实现

#### 3.2.1 整体架构

单 Kernel、单阶段：Host 完成校验、workspace 计算与一次下发；Kernel 内每个线程独立完成一个批次的"前向消去 + 回代"。批次之间没有依赖，不需要跨核同步或第二个 Kernel。

```mermaid
flowchart TD
    A["调用公开接口"] --> B{"handle / algo / m / batchCount 合法?"}
    B -->|否| E["返回错误码，不下发计算"]
    B -->|是| C{"调用为 bufferSizeExt?"}
    C -->|是| Q{"输出指针非空，布局 checked 无溢出?"}
    Q -->|否| E
    Q -->|是| W["写所需字节数，返回 SUCCESS"]
    C -->|否| D{"m>1 时 pBuffer 非空且 128B 对齐?"}
    D -->|否| E
    D -->|是| H["checked 计算 workspace 与 numBlocks，取 stream"]
    H --> I{"取流/核数成功?"}
    I -->|否| E
    I -->|是| J["同 stream 下发单个 SIMT Kernel"]
    J --> K{"enqueue 失败?"}
    K -->|是| L["返回 EXECUTION_FAILED"]
    K -->|否| M["返回 SUCCESS（异步）"]
    M --> N["调用方同步并检查异步状态与结果"]
```

#### 3.2.2 Host 侧设计

**工程接入。** 在 `include/cann_ops_sparse.h` 增量添加 `aclsparseComplex64` 与两条声明；平台实现置于 `sparse/cgpsv_interleaved_batch/arch35/`（`*_tiling_data.h`、`*_kernel.h`、`*_kernel.cpp`、`*_host.cpp`）；接口文档为 `sparse/cgpsv_interleaved_batch/README.md`（及 `README_en.md`）。`sparse/CMakeLists.txt` 的 `file(GLOB_RECURSE ...)` 会自动收集新目录的 `.cpp`，再按 `SOC_ARCH_DIRS` 只保留当前架构：`ascend950*` 映射到 `arch35`（DAV-3510），`ascend910b*/910_93*` 映射到 `arch22`。因此本算子只在 950 构建中产生符号，A2/A3 构建不编译它（与既有 `aclsparseSgpsvInterleavedBatch` 的 arch35-only 约定一致），不需要为此新增 A2/A3 桩实现。

测试接入 `test/cgpsv_interleaved_batch/CMakeLists.txt`，调用现有注册函数：

```cmake
ops_sparse_add_gtest_tests(cgpsv_interleaved_batch ${OPS_SPARSE})
```

`cmake/test.cmake` 会按 `SOC_ARCH_DIRS` 查找 `test/cgpsv_interleaved_batch/arch35/cgpsv_interleaved_batch_test.cpp`；非 950 构建自动跳过该 target 并写入 skip 清单，不影响 A2/A3 回归。

**checked 布局与 workspace。** 记 `A128(x)=⌈x/128⌉·128`，`m>=2` 时工作区为 5 个互不重叠、各自 128 字节对齐的 complex64 段：

```text
W = 5 * A128(8 * m * batchCount),   m >= 2
W = 0,                              m == 1
```

每段依次存放 `d',du',dw',d4',d5'`，索引与输入同一交错规则 `i*batchCount+b`，因此 Kernel 内 R 的读写与输入读一样是 warp 合并访问。没有额外状态区、没有全量解副本、没有转置缓冲；`b'` 直接写回 `x`，不额外占内存。

代表规模的工作区：

| m / batchCount | 元素数 | 每段 | workspace |
| --- | --- | --- | --- |
| 7 / 3（ACC-001） | 21 | 256 B | 1,280 B |
| 1023 / 16（ACC-002） | 16,368 | 127.875 KiB | 639.375 KiB |
| 257 / 64（ACC-003） | 16,448 | 128.5 KiB | 642.5 KiB |
| 4096 / 32（P-001） | 131,072 | 1 MiB | 5 MiB |
| 16384 / 8（P-002） | 131,072 | 1 MiB | 5 MiB |
| 1024 / 256（P-003） | 262,144 | 2 MiB | 10 MiB |
| 4096 / 4096（内存专项） | 16,777,216 | 128 MiB | 640 MiB |

计算顺序：先做 `int64` checked 乘法 `m*batchCount`，再乘 8 并做 128 字节对齐；若 `8*m*batchCount` 或 5 段总字节不可表示（以 `2^40` 字节为上限，与既有 Sgpsv 的溢出保护同口径），query 与 compute 均返回 `INVALID_VALUE`，不静默截断。按此公式，接口允许的最大合法规模为 `m*batchCount ≤ 2^40/40 ≈ 2.7×10^10` 个元素（`m`、`batchCount` 各自不超过 `INT_MAX`），实际可用规模还受设备 HBM 限制。Kernel 内所有元素下标用 `int64` 计算，避免 `i*batchCount` 在 int32 上溢出。

query 只做整数运算，返回主机字节数，不访问设备数据；实际容量由调用方按 query 保证，ABI 不传容量，Host 不承诺发现"分配过小"。

**分核与调度。** `kCgpsvBatchPerBlock=32`（一个 warp 处理 32 个批次），

```text
numBlocks = min( ceil(batchCount / 32), AIV 核数 )
```

批次按 `myBatch = blockIdx.x*32 + threadIdx.x` 起步、以 `numBlocks*32` 为步长 grid-stride 覆盖全部批次；`batchCount>=1` 保证 `numBlocks>=1`。`batchCount` 小于 32 时只有一个 block（甚至只用部分线程），此时不再人为拆分单个批次——单批次内部是严格串行的旋转链，拆行会引入跨核依赖，收益为负。

**stream 与错误。** 通过 `aclsparseGetStream(handle, &stream)` 取得执行流，Kernel 与该流异步；Host 不做 `aclrtSynchronizeStream`，不回读 device 指针，不做 D2H。下发前后执行 `aclrtGetLastError(ACL_RT_THREAD_LEVEL)` 清除 + `aclrtPeekAtLastError` 检查，避免把上一次无关错误归因到本次调用；异步执行错误由调用方同步时观察。输入、输出、workspace 与 handle 须存活至对应计算完成；不使用共享可变 workspace 的并发调用。

#### 3.2.3 Kernel 侧设计

Kernel 采用与实数 Sgpsv 相同的混合 SIMT 结构：`__global__ __aicore__` 入口 + `asc_vf_call<Fn>(dim3{32}, ...)` + `__simt_vf__ __launch_bounds__(32)` 的向量函数，入口声明 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`。设备侧复数类型与 `add/mul/conj/div`（Smith）全部为 `__simt_callee__ inline`，不引入 UB 数组：每个线程的全部中间状态（两个 `RowState`、四个回代窗口寄存器、临时量）都在寄存器中，因此没有 UB 分块与 MTE 队列预算问题。

`RowState` 为一行在 R 空间的状态：

```cpp
struct RowState { Cplx d, du, dw, d4, d5, b; };   // Cplx = {float real, imag}
```

线程主流程（伪代码，`bc = batchCount`）：

```text
for myBatch in grid-stride over [0, bc):
    idx(i) = i*bc + myBatch
    if m == 1: x[idx(0)] = cdiv(x[idx(0)], d[idx(0)]); continue
    r0 = {d[0], du[0], dw[0], 0, 0, x[0]}
    if m == 2:
        rotate(r0, row1, dl[1]); store R rows 0..1; backSub(2); continue
    rotate rows (0,1) by dl[1]            // 第 1 行只需 Step 2
    r_p2 = 新第 0 行; r_p1 = 新第 1 行
    for i = 2 .. m-1:
        load ds[i], dl[i], d[i], du[i], dw[i], b=x[i]
        (c1,s1) = givens(r_p2.d, ds[i])       // Step 1 消 ds[i]
        store R row i-2: d',du',dw',d4',d5'; x[idx(i-2)] = b'
        update r_p2 的 du..b 与 row i 的 dl..b
        (c2,s2) = givens(r_p1.d, dl[i])       // Step 2 消 dl[i]
        r_p2 = 更新后的第 i-1 行; r_p1 = 更新后的第 i 行
    store R rows m-2, m-1 与对应 b'
    backSub(m)                                 // 5 条 R 上对角 + x
```

关键点：

1. **读写所有权**：每个线程只写 `x[i*bc+myBatch]` 与 `ws*[i*bc+myBatch]`，与其它线程物理地址不相交，因此不需要原子操作或同步；同一 warp 内 32 个线程访问相邻 8 字节，形成合并访问。
2. **边界行**：`m=1/2/3/4` 分别走独立分支，回代的 `m-1`、`m-2`、`m-3`、`m-4` 展开行保证不越界读 `d4'/d5'`；主循环 `i=m-5..0` 才同时访问 5 条上对角。
3. **端点零约束**：旋转按上述顺序读取 `ds[i](i>=2)`、`dl[i](i>=1)`、`du[i](i<=m-1)`、`dw[i](i<=m-1)`；`ds[0..1]` 与 `dl[0]` 不会被读取，`du[m-1]`、`dw[m-2..m-1]` 会被读取，故任务书要求调用方将其置零。Kernel 不自行清零、不修改系数。
4. **特殊值**：不做 NaN/Inf 预检、不做零项跳过、不做分支特判；`0*Inf`、`Inf-Inf` 等完全按 IEEE-754 传播，以便与 CPU Golden 的分类结果一致。
5. **无设备同步**：Kernel 内无 `SyncAll`、无跨 block 通信；`asc_vf_call` 仅做一次线程映射。

#### 3.2.4 复杂度与性能预算

每个批次的算术量为 `O(m)`：前向每行 2 次旋转（每次约 10 个复数乘加），回代每行最多 4 个复数乘加加 1 次复数除法；GM 流量为前向每行每批次约 6 次读 + 5 次写，回代 5 次读 + 1 次读 + 1 次写，合计约 `18*8 = 144 B` 每（行, 批次）。最大性能用例 `16384×8` 的流量约 18.9 MB，远低于 HBM 带宽量级，性能主要由旋转链的串行延迟决定，而非带宽。

任务书口径为 `GPU Kernel 中位数 / NPU Kernel 中位数 >= 0.3`，即 NPU 上限约为 GPU 的 3.33 倍：

| 用例 | m / batchCount | GPU Kernel 中位数（µs） | NPU 逐例上限（µs） |
| --- | --- | --- | --- |
| P-001 | 4096 / 32 | 3118.0585 | 10393.53 |
| P-002 | 16384 / 8 | 12612.1560 | 42040.52 |
| P-003 | 1024 / 256 | 818.5750 | 2728.58 |

冻结清单前 200 条（覆盖 31～4096 阶、1～64 批量）的 GPU Kernel 中位数为最小 19.904 µs、中位数 261.797 µs，对应逐例上限约为 66 µs 起。按每行 2 次串行旋转、每次约 30 个 FP32 操作（含依赖延迟）、单核约 1.4 GHz 的保守估算，`m=16384` 的串行链约 1M～4M 周期（毫秒量级以下），相对 42 ms 的逐例上限有数量级余量；`batchCount` 较小时（P-001 仅 32 个批次、P-002 仅 8 个）设备利用率低，但上限同样宽松。上表上限是本设计的性能预算依据，实际结果以 950PR 上的 `msprof`/Profiler 采集为准，不以复杂度估算宣称达标。

### 3.3 支持硬件

| 设备 | 计划验证范围 |
| --- | --- |
| Ascend 950PR | 功能、全部精度、203 条性能、内存专项（正式验收） |
| Ascend 950DT | 功能、全部精度、内存/生命周期记录 |
| Atlas A2/A3 | 不支持：本算子只在 `arch35`（DAV-3510）编译；构建系统不生成符号，测试 target 自动跳过 |

报告须记录实际芯片型号、驱动/固件、CANN、编译器、操作系统、Python、PyTorch、torch_npu、ATK 版本及 `ops-sparse` 提交号；须用 `ACL_DEV_ATTR_L2_CACHE_SIZE` 查询并记录原始字节数（参考值 112 MiB = 117,440,512 B），不得根据未知 L2 容量推定通过。

### 3.4 算子约束限制

1. 仅支持 `algo=0`；其它算法值明确拒绝。不支持转置、非交错布局、分组独立尺寸、广播、每组多个 RHS。
2. 仅 complex64；无混合 dtype；`m`、`batchCount` 为 int32，乘积须 checked 无溢出。
3. 端点零约束由调用方保证；系数只读，RHS 原地覆盖，逻辑 shape 不变。
4. workspace 须足量、128 字节对齐、与输入输出不重叠；`m==1` 不需要 workspace。ABI 不传容量，Host 不承诺检测"容量不足"。
5. 不选主元，奇异/病态输入产生 Inf/NaN，单独诊断，不计常规精度通过。
6. 合法动态 `m/batchCount` 不得因实现假设而静默截断；资源不足按接口错误码报告，不转 CPU fallback。
7. 数组间不支持的重叠别名（例如 `pBuffer` 与输入输出重叠、`x` 与系数数组重叠）由调用方避免；实现不做别名分析，也不承诺检测。

## 四、特性交叉分析

### 4.1 精度特性

| 验收项 | 判据（与随包比较器一致） |
| --- | --- |
| 常规有限精度 | 实、虚分量分别比较：`abs(actual-golden) <= 2^-13 * (1 + abs(golden))` 视为该点匹配，匹配点比例 ≥ 0.99；各分量最大有限绝对误差 ≤ `max(1e-2, 32*ULP(anchor))`；anchor 为最大误差位置 Golden 按 RNE 收窄到 float32 的值，ULP 取 `nextafter(anchor,+Inf)` 间距，anchor 收窄为 Inf 时改用相邻有限值 |
| 特殊值 | NaN 掩码、Inf 掩码、Inf 符号逐点一致；RNE 收窄后才允许"参考值有限、实测 Inf"的溢出特例；剩余有限分量逐点满足混合容差 |
| 常规套件中的非有限值 | 出现 NaN 直接判失败；Inf 计为匹配点但需满足掩码/符号规则 |
| CPU Golden | 同一 complex64 输入升 complex128，独立构造五对角矩阵并做 complex128 QR；不复用被测算法实现，不调用 NPU/Torch 求解 |
| 附加证据 | 每个 RHS 的 `||A*x-rhs0||∞` 与归一化后向误差；五个系数数组求解前后逐位不变；`rhs0` 仅用于检查，不计入单端计时 |

实测为 Inf 而 CPU 参考为有限时，要求参考值按 RNE 收窄后与实测同号 Inf 才通过；NaN 不参与最大有限误差统计，且 NaN payload/符号不比较。

### 4.2 与既有算子/ABI 的交叉

1. **实数 Sgpsv/Gtsv**：仅在公共头新增类型与声明，新算子独占 `sparse/cgpsv_interleaved_batch/`，不修改既有源文件与 ABI；回归须证明原实数路径不受影响。
2. **Cgtsv2**：继续使用 `aclsparseComplex_t`（字段 `x/y`）。新增的 `aclsparseComplex64`（字段 `real/imag`）与其布局兼容但类型不同，不做指针强转；两类类型定义在公共头中共存，不引入重定义。
3. **公共类型体系**：新增结构体后，`sizeof/alignof/offsetof` 断言与 C++ UT 共同保证 ABI；测试不得在私有头中伪造声明，必须 `#include "cann_ops_sparse.h"`。
4. **构建交叉**：arch35-only，A2/A3 构建既无源文件也无测试 target；`OP_LIST` 包含该算子时，测试注册函数会写入 skip 清单并跳过 target，不会因缺少符号导致 A2/A3 构建或回归失败。

### 4.3 异步、并发与确定性

1. 接口不添加设备全局同步；Kernel 与 handle 绑定的 stream 异步执行，Host 只做参数校验与一次下发。
2. 同一 handle 上多次调用按 stream 顺序执行；不同 stream 并发调用时，各调用必须使用独立的 `pBuffer`，不得共享可变 workspace；只读系数可被多个调用同时读取。
3. 每个批次的结果只依赖本批次的输入与自身地址，因此不同批次之间无串扰；同一输入重复求解（每次先恢复原始 RHS）应得到逐位一致的结果。
4. 无原子操作、无跨线程归约、无按线程数变化的累加顺序，因此结果对分核数不敏感。

### 4.4 内存特性

1. 逻辑 IO：`IO = 6*m*batchCount*8` 字节（五条系数 + RHS，原地 RHS 只计一次）。内存专项 `4096×4096` 为 `805,306,368 B`（768 MiB），严格超过 500 MiB。
2. 工作区：`W = 5*A128(8*m*batchCount)`；该规模为 640 MiB。它按 R 的五条上对角逐行存储，没有全量解副本与额外转置。
3. **验收路线选择**：任务书 3.4 的两条路线中，路线 2（工作区不超过 112 MiB 且不超过设备 L2）在最大验收规模下不成立（640 MiB ≫ 112 MiB），因此**明确选择路线 1**：物理 IO 超过 500 MiB 时，NPU 总峰值实际内存不超过 GPU 峰值的 1.5 倍。
4. 路线 1 的证据方式：分别记录输入就绪基线、全过程峰值与额外峰值（peak−baseline），覆盖框架/运行时/库内实际分配与 RHS 备份；GPU 侧以同一 CUDA/cuSPARSE 版本的 `bufferSizeExt` 查询值为准，与 NPU 的 640 MiB 对比；不以 Torch allocator 单独统计冒充真实峰值，也不按未知 L2 容量推定通过。
5. 若实测发现 1.5× 门槛有风险，备选方案是"旋转角存储"路线：workspace 仅保存每行两组旋转系数（实数 c + 复数 s，约 12 B/行/批次），回代时用局部窗口重算 R 行；该方案把 workspace 从约 40 B/元素降到约 12 B/元素（约 3.3 倍），但增加回代计算量且需要独立精度验证，不作为首选，除非验收数据要求。

## 五、可维可测分析

### 5.1 测试分层

| 层 | 内容 | 证据 |
| --- | --- | --- |
| ABI/Host UT | 类型布局、错误码优先级、workspace 公式、溢出、`m=1` 无 workspace | `test/cgpsv_interleaved_batch/` 的 C++ GTest |
| Kernel ST | CSV 驱动的数值用例、边界 m、批量隔离、系数只读、原地语义、重复调用 | 950PR GTest + CPU complex128 Golden |
| 官方 ATK | 固定 200 + 随机 800，`--pair cpu_npu` | ATK 报告、原始日志、`acceptance_summary.json` |
| 性能 | 203 条冻结清单，Kernel 主口径、Event 参考口径 | `collect_npu.py` / `compare_gpu_npu.py`、原始 trace |
| 内存 | 内存专项 `m=batchCount=4096`，路线 1 | baseline/peak/extra 明细、分配跟踪、L2 查询原始字节数 |

### 5.2 C++ GTest 与定向用例

CSV 维度：`case_name, m, batch_count, algo, is_diag_dominant, seed, value_lo, value_hi, expect_result, mere_threshold, mare_multiplier`。覆盖：

1. `m = 1,2,3,4,5,7,16,31,33,63,127,257,1023`（含非 2 的幂）与 `batchCount = 1,2,3,8,17,32,64`。
2. 错误路径：空 handle；`algo = -1,1,2,3`；`m = 0,-1`；`batchCount = 0,-1`；六个数据指针逐一为空；`m>1` 时 `pBuffer` 为空；`pBuffer` 人为偏移 4/64 字节（未对齐）；`m*batchCount` 溢出（如 `INT_MAX/INT_MAX`）；query 输出指针为空；query 传入空系数的宽松路径。
3. 正确性：五个系数数组在调用前后 `memcmp` 逐位不变；`x` 逻辑 shape `[m,batchCount]` 解正确；批次隔离（把某一批次的 RHS 改成不同值，其它批次解不变）；端点约束构造；`m=1` 纯除法；`m=2` 单旋转。
4. 数值：对角占优、非对角占优但非奇异、纯实、纯虚、极端幅值（接近 FP32 上下限）、subnormal、主元为零的非奇异构造（后续行提供主元）。
5. 特殊值：NaN RHS、±Inf RHS、全零批次（奇异）、混合批次（部分奇异、部分可解）——按任务书单列诊断，可解批次仍与 Golden 比较。
6. 生命周期：同地址换输入重复调用、workspace 复用、非默认 stream、两个 stream 各持独立 workspace 并发。

Golden 为独立 C++ complex128 banded QR（与 3.1 节同式但独立实现），带自检用例，禁止调用被测 Kernel 或设备库。

### 5.3 官方 ATK 用例

| 套件 | 组成（随包实测） | 执行方式 |
| --- | --- | --- |
| 固定 200 | 160 常规 + 32 特殊（signed_zero / nan_rhs / inf_rhs / singular 各 8）+ 8 非法（`invalid=algo`）；`m ∈ {1,3,7,16,31,63,127,128,257,1023}`，`batchCount ∈ {1,2,3,8,17,32,64}`；均匀/正态各 100 | `bash atk/run_accuracy_atk.sh --suite fixed --pair cpu_npu` |
| 随机 800 | 每 25 条一组：常规 20、`signed_zero/nan_rhs/inf_rhs/singular` 各 1、`invalid=algo` 1；合计 640 常规 + 128 特殊 + 32 非法；均匀/正态按索引奇偶交替 | `bash atk/generate_cases.sh --suite random` + 同法运行 |

要点：

1. 输入构造由随包 `banded.py` 的 `materialize` 固定：ATK 采样的 6 组因子经 `z/(1+|z|)*0.25` 缩放，非对角置端点零，主对角取 `2+Σ|非对角|`（实部），RHS 由已知解 `A*x` 生成；固定集顺序与种子冻结，随机集使用独立种子。
2. 特殊值批次 0 单列诊断：记录 NaN/Inf 位置、符号、有限点数，不做通过判定；同一用例其余批次仍逐点与 CPU Golden 比较。
3. 非法用例调用 `algo=-1`，NPU 侧返回 `INVALID_VALUE`，适配层将其转换为协议要求的保护状态，不算作精度通过。
4. NPU 适配层提供 `execute(name, spec, data, device_id)` 与 `prepare(name, spec, data, device_id)`：在当前 `torch_npu` stream 上调用真实 `libops_sparse.so`（ctypes 绑定公开 ABI），分配 128B 对齐 workspace，同步后返回复杂 Tensor，并逐字节核对五个系数数组与线性保护区域；不实现 CPU/reference fallback。`prepare` 的 `reset` 在计时区间外恢复 RHS，`phases={"solve"}` 与 GPU 采集口径一致。

### 5.4 性能测试设计

1. 读取冻结的 203 条 `official_performance.json`，GPU/NPU 使用同一清单、同一 spec、同一 seed，并核对 `input_sha256`。
2. 每例预热 ≥10 次、正式采样 ≥30 次（采集器默认 `--warmup 10 --repeat 50`，`formal_sampling` 要求 `warmup>=10 && repeat>=30`）；每次采样前恢复原始 RHS，恢复与 workspace 查询/分配在计时区间外。
3. Kernel 口径：把一次调用内所有 solve 设备 Kernel 的时长求和后再取样本中位数（`kernel_median_us`）；Event 口径在同一 stream 包围 solve 调用，仅作参考，不参与判定。
4. 判定：逐例 `GPU_kernel_median / NPU_kernel_median >= 0.3`；203 条全部满足才通过；`kernel_trace_status` 非 `kernel` 的阶段记为 `not_evaluated`，整体报告为未完成。
5. 采集须保留每次调用的 Kernel 名称/数量/时长、原始 trace、环境与输入 SHA256；Phase 恒为 `solve`（单 Kernel 设计，无分解/求解拆分）。

### 5.5 内存测试设计

1. 内存专项 `m=batchCount=4096` 的 IO 为 768 MiB，严格超过 500 MiB，使用 `--memory-only` 的独立进程采集；同一进程内先记录输入就绪基线，再记录准备与预热后、执行采样后的 allocator allocated/reserved 峰值以及设备 free/total。
2. 按路线 1 计算：`extra_peak = peak - baseline`，门槛 `NPU extra_peak <= max(16 MiB, 1.5 × GPU extra_peak)`；GPU 侧使用同口径（同一 CUDA 12.6.3 + cuSPARSE，`bufferSizeExt` 查询 + 与 NPU 相同的分配/采样流程）。
3. 记录 workspace 上界公式、各验收规模的工作区数值（3.2.2 表）、内存专项的 640 MiB，以及 `ACL_DEV_ATTR_L2_CACHE_SIZE` 原始字节数；由于不选路线 2，不把 640 MiB 与 112 MiB 的关系作为通过依据，而是明确说明路线 2 在本规模不成立。
4. 补充循环创建/执行/释放、异常后释放与连续多请求的分配轨迹，证明无泄漏、无隐藏的全量副本。

### 5.6 风险与缓解

| 风险 | 影响 | 缓解/验证 |
| --- | --- | --- |
| `m=16384` 的 FP32 QR 累积误差 | 个别元素超出 2^-13 或 0.99 匹配率 | 采用与 Golden 同构的旋转构造（c 实数、s 复数）与固定消去顺序；对角占优输入降低条件数；以官方用例实测判定，必要时评估补偿累加但不静默改语义 |
| 奇异/病态输入 | 输出 Inf/NaN | 按任务书单列诊断，不计常规通过；不增加隐藏的选主元或迭代路径 |
| 内存路线 1 的 1.5× 门槛 | 内存专项不达标 | 记录 GPU `bufferSizeExt` 实测并与 640 MiB 对比；备选"旋转角存储"路线（4.4 第 5 条） |
| 小批量（8/32）设备利用率低 | 性能余量缩小 | 逐例上限为 GPU 的 3.33 倍，串行链估算余量充足；实测为准 |
| SIMT 编译开关 | 与 SIMD 头混用编译失败 | 沿用实数 Sgpsv 的混合模型：`kernel_operator.h` + `simt_api/asc_simt.h`，不启用纯 SIMT 编译选项 |
| 公共类型重复 | 与 `aclsparseComplex_t` 混淆 | 新增独立结构体 + 布局断言 + UT；不改既有类型，不做指针强转 |
| 越界/未对齐 workspace | 设备异常 | Host 校验 128B 对齐；Kernel 只按合法 `m/batchCount` 寻址；ST 覆盖未对齐与 m 边界 |

## 六、交付件

| 交付项 | 路径/内容 |
| --- | --- |
| 设计文档 | 本文（提交至 `cann/cann-ops-competitions` 任务目录 `docs/design.md`） |
| 公共 ABI | `include/cann_ops_sparse.h`：`aclsparseComplex64` + 两条接口 + 注释 |
| 算子实现 | `sparse/cgpsv_interleaved_batch/arch35/{*_tiling_data.h,*_kernel.h,*_kernel.cpp,*_host.cpp}` |
| 接口文档 | `sparse/cgpsv_interleaved_batch/README.md`、`README_en.md`（产品支持、参数、workspace 公式、错误码、示例） |
| 测试工程 | `test/cgpsv_interleaved_batch/{CMakeLists.txt,*_param.h,*_golden.h,arch35/*}` |
| 验收适配 | 官方 ATK 插件使用的 NPU 适配模块（真实设备执行）与性能/内存采集入口 |
| 自测与报告 | 950PR/950DT 结果、ATK 报告、Profiler/内存原始数据、`task_submission/` 全部规定文件 |

本文档为设计阶段交付；代码、测试与自测报告按后续提交逐项补齐，未在 950PR 上实际执行的性能、内存与精度项在报告中标记为未执行，不以设计估算替代实测结论。
