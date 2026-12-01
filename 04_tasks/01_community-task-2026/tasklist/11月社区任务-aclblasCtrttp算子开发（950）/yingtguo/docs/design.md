# aclblasCtrttp 算子设计文档

| 项目 | 内容 |
| --- | --- |
| 算子名 / 接口名 | aclblasCtrttp / `aclblasCtrttp` |
| 所属社区任务 | 11月社区任务-aclblasCtrttp算子开发（950） |
| 适配硬件 | Ascend 950PR（arch35 / DAV_3510） |
| CANN 版本 | CANN 9.1.0 |
| 工程模式 | ops-blas 仓 Kernel 直调（无 TBE Python 源码、无 ACLNN 两段 API） |
| 实现落位 | `blas/trttp/arch35/` 新增 `ctrttp_host.cpp`、`ctrttp_kernel.cpp`、`ctrttp_tiling_data.h` |
| 测试落位 | `test/trttp/ctrttp/arch35/` 新增 `ctrttp_test.cpp`、`ctrttp_npu_wrapper.h`、`ctrttp_test.csv` 及 CPU golden |
| 开发者 / 团队 | yingtguo |
| 文档状态 | 待评审 |

> 说明：本设计文档在 AI 辅助下编写，任务事实取自同一任务下已合入的设计文档（见“六、参考资料”）。本文为设计阶段文档，尚未上板实测，不含作者实测数据。

# 一、需求背景

## 1.1 需求来源

本任务属于 2026 年 11 月社区任务，任务目录名为“11月社区任务-aclblasCtrttp算子开发（950）”，同一任务在任务清单中另有一个别名目录“CANN训练营华南师范-aclblasCtrttp算子开发（950）”。任务要求在 Ascend 950PR 上为 ops-blas 仓补齐 COMPLEX64 三角矩阵压缩接口 `aclblasCtrttp`，交付内容包括公共头声明、arch35 Host/Tiling/Kernel 实现、独立测试工程（含 CPU golden 与 CSV 用例）、构建脚本以及族 README 与 API 支持列表的更新。

## 1.2 背景介绍

### 1.2.1 算子功能与算子分析

算子把列主序方阵 A 的指定三角（上三角或下三角，含对角）按列优先顺序压缩进一维数组 AP，属于纯数据搬移，不含任何浮点算术。设零基列 j 的 packed 起点为 S(j)，有效行起点为 rowBegin(j)、长度为 len(j)，则：

```text
UPPER: S(j) = j*(j+1)/2;              rowBegin(j)=0; len(j)=j+1
LOWER: S(j) = j*(2n-j+1)/2;           rowBegin(j)=j; len(j)=n-j
AP[S(j) + i - rowBegin(j)] = A[i + j*lda]
```

输入 A 为只读，输出 AP 为独立缓冲区；每个 COMPLEX64 元素由两个 FLOAT32 分量组成，占 8 Byte。逻辑元素总数 `K = n(n+1)/2`，理想有效访存为读 `8K` Byte、写 `8K` Byte，合计 `8n(n+1)` Byte；n=8192 时 K=33,558,528，有效读写量约 536.9 MB。计算量为零，性能完全由搬运效率与段调度决定。

### 1.2.2 标杆算子支持的数据类型和数据格式

| 项目 | 标杆（cuBLAS `cublasCtrttp` / LAPACK `ctrttp_`） | 本算子（Ascend 950PR） |
| --- | --- | --- |
| 数据类型 | COMPLEX64（2×FLOAT32） | COMPLEX64（2×FLOAT32） |
| 矩阵存储 | 列主序，前导维 lda | 列主序，前导维 lda |
| 输出存储 | 按列 packed 一维数组，长度 K | 同左 |
| 三角选择 | uplo = Upper / Lower | `ACLBLAS_UPPER` / `ACLBLAS_LOWER` |
| 批量 / stride | 无 | 无 |
| 共轭 / 转置 | 无 | 无 |

### 1.2.3 标杆算子实现描述

1. 校验 uplo 合法性、n 非负、`lda >= max(1,n)`；n=0 直接成功返回。
2. 置 packed 位置 p=0，按列 j=0..n-1 枚举所选三角的行区间。
3. 对区间内每个 i，把 A[i+j*lda] 的两个 32 位字原样复制到 AP[p]，p 自增。
4. 列枚举结束后 AP 的前 K 个元素即为结果，A 不被修改。

### 1.2.4 标杆算子实现流程图

```text
开始
  │
  ├─ 校验 uplo / n / lda ──失败──> 返回 INVALID_VALUE
  │
  ├─ n == 0 ? ──是──> 成功返回
  │
  ├─ p = 0, j = 0
  │
  ├─<─ j < n ? ──否──> 结束
  │        │是
  │   枚举本列有效行 i ∈ [rowBegin(j), rowBegin(j)+len(j))
  │        │
  │   逐元素复制 A[i+j*lda] → AP[p]，p++
  │        │
  └── j++ 并回到列判断
```

### 1.2.5 现状分析

ops-blas 仓已有同族实数实现 `strttp`（`blas/trttp/arch35/strttp_host.cpp`、`strttp_kernel.cpp`、`strttp_tiling_data.h`），但公共头 `include/cann_ops_blas.h` 中尚无复数声明，`include/cann_ops_blas_common.h` 已提供 `aclblasComplex` 类型。本任务新增复数 Host/Tiling/Kernel 三个文件、公共声明、独立测试目录与构建注册，并更新 `blas/trttp/README.md` 与 `docs/zh/api_list.md`；现有实数接口保持不变。实数实现把部分偏移保存为 uint32，复数版本不能沿用该做法。

# 二、需求分析

## 2.1 需求描述

在 Ascend 950PR 上提供与 cuBLAS `cublasCtrttp` 功能一致的 COMPLEX64 三角压缩接口，验收目标为：AP 前 K 个元素与所选三角逐位一致、AP 尾部保护区不被写、A 全缓冲不被修改；200 条性能用例相对 H100 基线的单条比值与均值同时达标（见 5.1）。

## 2.2 需求拆解

| 编号 | 需求 | 设计对应章节 |
| --- | --- | --- |
| R1 | 公共头新增 `aclblasCtrttp` 声明 | 2.5.1 |
| R2 | 参数校验顺序与返回码符合任务书 | 2.5.2、3.4 |
| R3 | UPPER/LOWER 两种 packed 映射正确 | 3.2.1.1、3.2.2.1 |
| R4 | 64 位地址计算，避免大 n 溢出 | 3.2.1.1、3.4 |
| R5 | 多核分片且输出块独占 | 3.2.1.1 |
| R6 | UB 预算与 tile 划分 | 3.2.1.2 |
| R7 | 位模式透传（NaN/Inf/±0/subnormal） | 3.2.2.1 |
| R8 | 独立测试工程与 CPU golden | 5.2 |
| R9 | 性能达标（PF 用例） | 5.1 |

## 2.3 外部组件依赖

| 组件 | 用途 | 说明 |
| --- | --- | --- |
| ACL Runtime | context / stream / handle 管理 | CANN 9.1.0 |
| Ascend C 搬运与事件 API | DataCopy、DataCopyPad、MTE2/MTE3 事件 | arch35 定义为准 |
| ops-blas CMake / GTest / CSV 框架 | 构建与用例驱动 | 沿用仓内既有框架 |
| LAPACK 3.12.0 `ctrttp_` | 可选交叉核对 | 需核对 Fortran ABI 与 complex64 布局 |

## 2.4 内部适配模块

| 模块 | 改动 |
| --- | --- |
| `include/cann_ops_blas.h` | 新增 `aclblasCtrttp` 声明 |
| `blas/trttp/arch35/ctrttp_host.cpp` | 参数校验、Tiling、kernel 启动 |
| `blas/trttp/arch35/ctrttp_kernel.cpp` | 段式搬运 kernel |
| `blas/trttp/arch35/ctrttp_tiling_data.h` | Tiling 结构体 |
| `test/trttp/ctrttp/` | 测试 target、wrapper、CSV、golden |
| `blas/trttp/README.md`、`docs/zh/api_list.md` | 能力说明更新 |

## 2.5 需求模块设计

### 2.5.1 Ascend C 算子原型（接口定义）

```cpp
aclblasStatus_t aclblasCtrttp(
    aclblasHandle_t handle,
    aclblasFillMode_t uplo,
    const int n,
    const aclblasComplex* A,
    const int lda,
    aclblasComplex* AP);
```

| 参数 | 方向 | 含义 |
| --- | --- | --- |
| handle | 入 | `aclblasHandle_t`，需非空且已绑定 stream |
| uplo | 入 | `ACLBLAS_UPPER` 或 `ACLBLAS_LOWER` |
| n | 入 | 矩阵阶数，非负 |
| A | 入 | Device 列主序矩阵，物理长度 `lda*n` |
| lda | 入 | 前导维，`lda >= max(1,n)`，以复数元素计 |
| AP | 出 | Device packed 数组，长度 `K=n(n+1)/2` |
| 返回值 | 出 | 成功 `ACLBLAS_STATUS_SUCCESS`；空 handle 返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`；其余非法参数返回 `ACLBLAS_STATUS_INVALID_VALUE` |

### 2.5.2 与标杆算子相比的约束与差异

1. 校验顺序固定为：handle 判空 → n<0 → uplo 合法性 → `lda>=max(1,n)` → n=0 成功早返回 → A/AP 非空检查。同族实数 Host 在 lda 校验前处理 n=0，本算子不沿用该顺序。
2. 非法 uplo 返回 `ACLBLAS_STATUS_INVALID_VALUE`，不返回 INVALID_ENUM。
3. n=0 且 lda>=1、uplo 合法时允许空数据指针，不启动 kernel、不写输出；n=0 且 lda=0 报错。
4. 地址与尺寸计算从乘法起使用 uint64/size_t，先提升 n 再算 `n+1`、`2n`。
5. 不扫描输入数值，Inf/NaN/±0/subnormal 按原始位模式搬运。
6. A 与 AP 不允许重叠，重叠行为未定义。

# 三、需求详细设计

## 3.1 调用方式

Host 侧创建 context、stream 与 BLAS handle，绑定 stream 后分配互不重叠的 A/AP，预填 AP 保护区哨兵，调用接口并同步 stream 后回读比对。计时只统计 kernel 执行，不含分配、H2D、golden 与比对。

```cpp
aclblasHandle_t handle;
aclblasCreateHandle(&handle);
aclblasSetStream(handle, stream);
// A: device 列主序 COMPLEX64, lda*n; AP: device, 长度 >= K
aclblasStatus_t st = aclblasCtrttp(handle, ACLBLAS_UPPER, n, dA, lda, dAP);
aclrtSynchronizeStream(stream);
```

## 3.2 需求总体设计

采用“列内连续段 + MTE2→UB→MTE3 复制”的纯搬移方案，按输出所有权划分任务，不使用 GM 中间矩阵、全局同步或原子操作。小规模走单核单槽精确路径，大规模走多核分片与双槽流水候选。

### 3.2.1 Host 侧设计（Tiling）

Tiling 结构体携带 uplo、n、lda、uint64 型 K、分片起点/长度、有效核数、每槽元素数 T 与槽数 B。

#### 3.2.1.1 分核策略

设平台查询到的可用 AIV 核数为 C，最小每核有效元素数为 G（上板标定），则：

```text
P = min(C, ceil(K / G))
R = align_up(ceil(K / P), 4)          // 4 个复数 = 32 Byte
有效核数 P' = ceil(K / R)
核 b 负责 [b*R, min((b+1)*R, K))
```

内部边界均为 32 Byte 对齐，最后一核只写到第 K 个元素之前。每核对起始 packed 下标 p 做整数二分，求满足 `S(j) <= p < S(j+1)` 的列 j，再令 `i = rowBegin(j) + p - S(j)`，之后逐段推进，遇列末进入下一列，不对每个元素做开方或二分。按 packed 元素数均衡而非按列数均衡，避免上下三角长短列失衡。AP 基址非 32 Byte 对齐或规模过小时退化为单核精确搬运。

#### 3.2.1.2 数据分块和内存优化策略

每个复数按两个 uint32 word 搬运，避免浮点载入改变 NaN 载荷。设每槽最多 T 个复数、槽数 B∈{1,2}、事件与对齐开销 H、可用 UB 为 U：

```text
B * align_up(8*T, 32) + H <= U
段长 = min(T, S(j+1) - p, coreEnd - p)
DMA 字节数 = 8 * 段长
```

T=4096、B=2 时两槽占 64 KiB，仅作候选值，不照搬实数实现的 MAX_CHUNK_SIZE。每次 DMA 只请求真实段长，输入 UB 尾部可补齐但目的 GM 只写实际长度；源列首偏移与目的列首偏移分别计算，不假定对齐余数相同。单槽在 MTE2→MTE3 事件完成后才复用；双槽每槽独立维护在用状态与事件，仅在下一槽可用时预取，kernel 结束前排空全部搬出。

#### 3.2.1.3 tilingKey 规划策略

| 条件 | tilingKey | kernel 分支 |
| --- | --- | --- |
| UPPER 且规模小于多核阈值 | 0 | 单核单槽精确复制 |
| LOWER 且规模小于多核阈值 | 1 | 单核单槽精确复制 |
| UPPER 且满足多核条件 | 2 | 输出独占分片 + 双槽候选 |
| LOWER 且满足多核条件 | 3 | 输出独占分片 + 双槽候选 |

n=0 不启动 kernel，不产生 tilingKey。两种 uplo 的 S(j)、rowBegin(j)、len(j) 分别计算，下三角不复用上三角列起点。

### 3.2.2 Kernel 侧设计

#### 3.2.2.1 Kernel 侧实现描述

1. 从 Tiling 取本核区间 `[coreStart, coreEnd)`，二分定位首个 p 对应列 j 与行 i。
2. 计算段长 `min(T, S(j+1)-p, coreEnd-p)`，源地址 `A + (uint64)j*lda + i`，目的地址 `AP + p`，全程 64 位。
3. MTE2 将 `8*段长` Byte 读入当前槽，等待事件后 MTE3 精确写回 AP，不读取 A 的另一三角与 lda padding。
4. 推进 p、i；到达 `S(j+1)` 时 j 加一、i 重置为 rowBegin(j)。
5. 本核结束前排空搬出流水；最后一核不写 AP 第 K 个元素之后的对齐尾部。

整个路径只有地址计算与原始 word 搬运，不做共轭、加零、乘一或类型收窄，结果与核执行顺序无关。

#### 3.2.2.2 Ascend C 实现流程图

```text
Kernel 开始
  │
  ├─ 读取 Tiling：uplo / n / lda / coreStart / coreEnd / T / B
  │
  ├─ 二分定位 p=coreStart 所在列 j 与行 i
  │
  ├─<─ p < coreEnd ?
  │        │是
  │   段长 = min(T, S(j+1)-p, coreEnd-p)
  │        │
  │   选择空闲槽（必要时等待事件）
  │        │
  │   MTE2 读 A 段 → UB（uint32 word）
  │        │
  │   MTE3 写 UB → AP[p, p+段长)
  │        │
  │   p += 段长；若 p == S(j+1) 则 j++、i = rowBegin(j)
  │        │
  └── 回到循环判断
  │
  ├─ 排空所有槽的搬出事件
  │
结束
```

#### 3.2.2.3 与标杆算子流程图的差异点和原因

1. 标杆逐元素复制，设备按连续有效段交给 DMA：减少指令数，提升搬运效率，元素映射与位模式完全一致。
2. 标杆单线程按列推进，设备按 packed 元素数分核且每个 32 Byte 输出块归属唯一核：避免相邻 packed 列共享输出块导致的跨核争写。
3. 标杆无显式对齐概念，设备区分“输入可补齐”与“输出只写真实长度”：保证 AP 尾部保护区不被覆盖。
4. 标杆同步执行，设备引入槽位与事件管理：在保证正确性的前提下为读写重叠留出空间。
5. 设备不做整方阵复制后掩码：避免触碰不属于本次操作的 A 元素。

## 3.3 支持硬件

| 芯片版本 | 涉及勾选 |
| --- | --- |
| Ascend 950PR（arch35 / DAV_3510） | 是 |
| Ascend 950DT | 否 |
| Atlas A2 / A3 | 否 |

核数与可用 UB 由平台查询获得，不假设所有 950 款型一致。

## 3.4 算子约束限制

- 仅支持 COMPLEX64、列主序、按列 packed 输出；n>=0，`lda>=max(1,n)`。
- 不支持广播、批量、任意 stride、共轭与转置。
- A 与 AP 不得重叠；测试框架应识别并拒绝该输入，不以结果正确宣称支持原地执行。
- 有效路径需校验宽整数尺寸与字节地址可表示，禁止截断为 32 位。
- 仅保证 AP 前 K 个元素被写，K 之后不写。

# 四、特性交叉分析

| 交叉项 | 影响与措施 |
| --- | --- |
| UPPER/LOWER × packed 地址 | 两套 S(j) 公式独立实现，n=1/2/3/5 穷举映射校验 |
| 分核 × 输出写块 | 每个 32 Byte 输出块唯一归属一核，短段不跨核 |
| 尾部 × 三角保护 | 按真实段长访问，只操作合法源/目的交集 |
| 复数 × 特殊值 | uint32 按位传输，保留 NaN 载荷、Inf 符号、±0 |
| 空矩阵 × 前导维 | lda 校验先于 n=0 早返回 |
| 大规模 × 中间整数 | n+1、2n、乘法与字节偏移全程宽整数 |
| 双槽 × 异步复用 | 每槽独立确认读写完成，末尾统一排空 |
| 与同族 strttp | 共享目录与构建框架，公共头新增声明不影响实数接口 |

# 五、可维可测分析

## 5.1 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 位级精度 | AP 前 K 个元素与所选三角逐位相同（实虚各比 uint32），匹配率 1.0 | 任务包精度要求 |
| 保护区 | AP 第 K 个元素之后不被写 | 任务包精度要求 |
| 输入不变 | A 全缓冲前后位级一致 | 任务包精度要求 |
| 单条性能 | 每条 PF 用例 `r_i = GPU_ms*1000/NPU_avg_us >= 0.4` | 任务包性能门槛 |
| 整体性能 | 200 条 r 的算术平均 >= 0.5 | 任务包性能门槛 |

性能测量方式：950PR 上 warmup 5 次后取至少 10 次成功执行的 msprof op task duration 算术平均；H100 基线环境为任务包注明的 H100 80GB、CUDA 13.2、cuBLAS 13.3、驱动 580.65 及以上。两项门槛须同时满足，不得改用总耗时比。按 `16K/耗时` 得到的是有效搬运带宽，不等同于实测 HBM 事务带宽。

## 5.2 测试方案

- 用例规模：CSV 共 1200 行，1000 条非 PF、200 条 PF，其中 12 条期望返回 `ACLBLAS_STATUS_INVALID_VALUE`；200 个 PF 的 `(n,uplo,lda)` 组合唯一，与 GPU 基线一一匹配。精度输入含 406 条 `GAUSS_NORM_5_2`，PF 为固定均匀分布。
- CPU golden：用逐列递增 packed 位置的循环实现，与设备侧闭式 S 公式不共用地址 helper，便于检出公式错误；普通数据可另用 LAPACK 3.12.0 交叉核对。
- 特殊值：直接构造 uint32 位模式覆盖 NaN payload、sNaN、±Inf、±0、subnormal，避免宿主浮点操作先改变输入。
- 补充用例：空 handle；n=0 与非法 uplo/lda/空指针组合；负 n；n=1/2/3/5 映射穷举；32 Byte 边界与非标准基址；tile 与核切点；lda=n、n+1、n+3、2n；n=8192；宽整数地址模型；反复执行确定性。
- 执行方式：GTest 驱动，AP 预填与输入不同的哨兵并另设保护区，A 做前后位级比较；非法尺寸使用最小 dummy 缓冲，不按非法值分配。

## 5.3 兼容性分析

新增公共复数接口与独立 arch35 实现，不改动现有实数接口签名与行为，其他产品线构建不受影响。接口能力表注明仅支持 Ascend 950PR。本文包含输入契约、映射公式、分核、内存预算、golden 与测试方案，可独立实现与评审。

## 5.4 风险与遗留项

| 风险 / 遗留项 | 说明与应对 |
| --- | --- |
| 分核阈值 G 未标定 | 需上板标定后再固定，当前按平台核数上限截断 |
| 双槽收益不确定 | 仅在位级正确性全部通过后与单槽做性能比较 |
| 非对齐 AP 基址 | 退化为单核精确路径，性能可能下降 |
| 越界读证明 | 哨兵未变不足以证明未读另一三角，需补充地址访问模型与可用的设备内存访问检查 |
| 性能验收未完成 | 当前为设计阶段，尚未上板实测，后续按社区流程提交自测报告 |

# 六、参考资料

1. 11月社区任务-aclblasCtrttp算子开发（950）任务下 Xztxzt 团队设计文档：`04_tasks/01_community-task-2026/tasklist/11月社区任务-aclblasCtrttp算子开发（950）/Xztxzt/docs/design.md`（仓库采用 MIT License）。
2. 同任务别名目录 CANN训练营华南师范-aclblasCtrttp算子开发（950）下的已合入设计文档，仓库采用 MIT License；与上述文档在任务事实上保持一致，本文以多数说法为准。
