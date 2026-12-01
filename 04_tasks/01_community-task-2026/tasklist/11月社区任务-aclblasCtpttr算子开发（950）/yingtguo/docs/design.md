# aclblasCtpttr 算子设计文档

| 项目 | 内容 |
| --- | --- |
| 算子名 / 接口名 | aclblasCtpttr / aclblasCtpttr |
| 所属社区任务 | 11月社区任务-aclblasCtpttr算子开发（950） |
| 适配硬件 | Ascend 950PR（arch35 / DAV_3510） |
| CANN 版本 | CANN 9.1.0 |
| 工程模式 | ops-blas 仓 Kernel 直调（无 TBE / ACLNN 两段式） |
| 实现落位 | blas/tpttr/arch35 下新增 ctpttr_host.cpp、ctpttr_kernel.cpp、ctpttr_tiling_data.h |
| 测试落位 | test/tpttr/ctpttr/arch35 下新增 ctpttr_test.cpp、ctpttr_npu_wrapper.h、ctpttr_test.csv |
| 开发者 / 团队 | yingtguo |
| 文档状态 | 待评审 |

> 说明：本设计文档在 AI 辅助下编写，任务事实取自同一任务下已合入的设计文档（见“六、参考资料”）。本文为设计阶段文档，尚未上板实测，不含作者实测数据。

# 一、需求背景

## 1.1 需求来源

本任务属于 11 月社区任务，任务目录名为“11月社区任务-aclblasCtpttr算子开发（950）”，同一任务另有别名目录“CANN训练营华南师范-aclblasCtpttr算子开发（950）”。任务事实依据独立任务包 aclblasCtpttr_Atlas950PR_task_doc.md、test_cases/ctpttr_test.csv 与 gpu_baseline.csv。交付物为 ops-blas 仓中 Ascend 950PR 平台上的 COMPLEX64 三角矩阵解包接口，包含公共头声明、Host/Tiling、Kernel、独立测试工程、构建运行说明与自测报告。

## 1.2 背景介绍

### 1.2.1 算子功能与算子分析

aclblasCtpttr 把按列 packed 存储的三角矩阵 AP 还原为列主序方阵 A 的指定三角，仅做位模式复制，不做任何浮点运算。设 n 为矩阵阶数，K=n(n+1)/2 为 packed 长度，零基列 j 的 packed 起点 S(j) 与有效行区间如下：

```text
UPPER: S(j)=uint64(j)*(j+1)/2;              rowBegin(j)=0; len(j)=j+1
LOWER: S(j)=uint64(j)*(2*uint64(n)-j+1)/2;  rowBegin(j)=j; len(j)=n-j
S(n)=K
A[i + j*lda] = AP[S(j) + i - rowBegin(j)]
```

输入 AP 为只读、长度 K 的 COMPLEX64 连续数组；输出 A 为列主序、物理长度 lda*n 的 COMPLEX64 矩阵，仅所选三角被写，另一三角与 lda padding 保持调用前内容。每个复数 8 Byte（两个 FLOAT32 分量）。理想访存量：读 8K Byte、写 8K Byte，合计 16K=8n(n+1) Byte；n=8192 时 K=33,558,528，packed 占 268,468,224 Byte，有效读写量约 536,936,448 Byte。无乘加，计算量为零，性能完全由搬运带宽与段调度决定。

### 1.2.2 标杆算子支持的数据类型和数据格式

| 项目 | 标杆 cuBLAS cublasCtpttr | 本算子 aclblasCtpttr |
| --- | --- | --- |
| 数据类型 | COMPLEX64 | COMPLEX64 |
| 存储格式 | 列主序 A + 按列 packed AP | 同左 |
| uplo | UPPER / LOWER | UPPER / LOWER |
| lda 约束 | lda>=max(1,n) | 同左 |
| 原位操作 | 不支持（A 与 AP 不重叠） | 同左 |
| 批量 / stride | 无 | 无 |

### 1.2.3 标杆算子实现描述

数值参考取 LAPACK 3.12.0 的 CTPTTR（CBLAS 无 cblas_ctpttr），其步骤为：校验 uplo、n、lda；n=0 直接返回；令 packed 位置 p=0；按列枚举所选三角的行段，逐元素把 AP(p) 复制到 A(i,j) 并推进 p；列结束进入下一列，直至完成。cuBLAS 内部调度未公开，其性能数据不能解释为本设计的调度方式。

### 1.2.4 标杆算子实现流程图

```text
开始
  │
  ├─ 校验 uplo / n / lda
  ├─ n == 0 ? ──是──> 返回成功
  │
  ├─ p = 0
  ├─ for j = 0 .. n-1
  │     ├─ 取本列有效行区间 [rowBegin, rowBegin+len)
  │     ├─ for i in 区间
  │     │     ├─ A[i + j*lda] = AP[p]
  │     │     └─ p = p + 1
  │     └─ 本列结束
  └─ 返回成功
```

### 1.2.5 现状分析

ops-blas 仓已有实数同族实现 stpttr（arch35 下 stpttr_host.cpp / stpttr_kernel.cpp / stpttr_tiling_data.h），可作为 Host 封装与构建框架的参照，但其固定 UB chunk 常量与按列均分策略是按 4 Byte 实数标定的，不能直接用于 8 Byte 复数与不均衡的三角工作量。公共头 include/cann_ops_blas.h 当前无复数三角解包声明，需新增 aclblasCtpttr；复数类型复用 include/cann_ops_blas_common.h 中的 aclblasComplex。本任务新增复数接口与独立测试 target，不改动既有实数接口行为。

# 二、需求分析

## 2.1 需求描述

在 Ascend 950PR 上提供 aclblasCtpttr，实现 COMPLEX64 packed 三角到列主序方阵指定三角的位精确复制；参数校验顺序、返回码、精度与性能门槛、测试用例规模按任务包约定执行；交付源码、独立测试工程、构建运行说明与自测报告。

## 2.2 需求拆解

| 编号 | 需求 | 设计对应章节 |
| --- | --- | --- |
| R1 | 公共头新增 aclblasCtpttr 声明 | 2.5.1 |
| R2 | 参数校验顺序与返回码 | 2.5.1、2.5.2 |
| R3 | UPPER/LOWER 的 packed 映射 | 3.2.1.1、3.2.2.1 |
| R4 | 多核分片与输出块独占 | 3.2.1.1 |
| R5 | UB 预算与 chunk 切分 | 3.2.1.2 |
| R6 | tilingKey 与 kernel 分支 | 3.2.1.3 |
| R7 | 位精确搬运与保护区不被改写 | 3.2.2.1、5.1 |
| R8 | 精度与性能验收 | 5.1、5.2 |

## 2.3 外部组件依赖

| 依赖 | 用途 | 说明 |
| --- | --- | --- |
| ACL Runtime | context / stream / 设备内存管理 | CANN 9.1.0 |
| Ascend C 搬运与事件 API | DataCopy / DataCopyPad、MTE2/MTE3 事件 | arch35 定义为准 |
| ops-blas CMake + GTest + CSV 框架 | 构建与用例驱动 | 沿用仓内既有框架 |
| LAPACK 3.12.0 ctpttr_ | 普通数据交叉核对 | 需核对 Fortran ABI、整数宽度与 complex64 布局，也可用独立 CPU 参考 |

## 2.4 内部适配模块

| 模块 | 改动 |
| --- | --- |
| include/cann_ops_blas.h | 新增 aclblasCtpttr 声明 |
| blas/tpttr/arch35/ctpttr_host.cpp | 参数校验、tiling 计算、kernel 启动 |
| blas/tpttr/arch35/ctpttr_kernel.cpp | 设备侧分段复制 |
| blas/tpttr/arch35/ctpttr_tiling_data.h | tiling 结构体 |
| test/tpttr/ctpttr/CMakeLists.txt 与 arch35 测试文件 | 注册独立 ctpttr_test target、CPU golden、CSV 用例 |
| blas/tpttr/README.md、docs/zh/api_list.md | 接口与支持列表更新 |

## 2.5 需求模块设计

### 2.5.1 Ascend C 算子原型（接口定义）

```cpp
aclblasStatus_t aclblasCtpttr(
    aclblasHandle_t handle,
    aclblasFillMode_t uplo,
    const int n,
    const aclblasComplex* AP,
    aclblasComplex* A,
    const int lda);
```

| 参数 | 方向 | 含义 |
| --- | --- | --- |
| handle | 入 | ACL BLAS 句柄，需非空且已绑定 stream |
| uplo | 入 | ACLBLAS_UPPER 或 ACLBLAS_LOWER |
| n | 入 | 矩阵阶数，非负 |
| AP | 入 | Device 端 packed 三角数组，长度 K=n(n+1)/2 |
| A | 出 | Device 端列主序矩阵，物理长度 lda*n |
| lda | 入 | A 的主维，以复数元素计，lda>=max(1,n) |
| 返回值 | 出 | 成功返回 ACLBLAS_STATUS_SUCCESS；空 handle 返回 ACLBLAS_STATUS_HANDLE_IS_NULLPTR；其余非法参数返回 ACLBLAS_STATUS_INVALID_VALUE |

返回码枚举完整定义（aclblasStatus_t，取值与仓内公共头一致）：

| 枚举值 | 含义 | 本算子是否可能返回 |
| --- | --- | --- |
| ACLBLAS_STATUS_SUCCESS | 执行成功 | 是 |
| ACLBLAS_STATUS_HANDLE_IS_NULLPTR | handle 为空 | 是 |
| ACLBLAS_STATUS_INVALID_VALUE | 参数取值非法 | 是 |
| ACLBLAS_STATUS_INVALID_ENUM | 枚举参数非法 | 否 |
| ACLBLAS_STATUS_NOT_SUPPORTED | 功能未支持 | 否 |
| ACLBLAS_STATUS_INTERNAL_ERROR | 内部错误 | 否 |

非法 uplo 不返回 INVALID_ENUM 的依据：任务包在参数校验条款中只约定两类返回码——空 handle 返回 HANDLE_IS_NULLPTR，其余列举的非法参数（含 uplo）统一返回 INVALID_VALUE，并显式写明“非法 uplo 不返回 INVALID_ENUM”；同族实数 Host 的 uplo 分支同样归入 INVALID_VALUE。因此本算子按任务包约定实现，不引入 INVALID_ENUM 分支，测试用例中 12 条期望 INVALID_VALUE 亦覆盖非法 uplo。

Tiling 结构体包含 uplo、n、lda、uint64 packed 长度、分片边界、有效核数、每槽元素数 T 与槽数 B；不增加私有平行 API。

### 2.5.2 与标杆算子相比的约束与差异

1. 校验顺序固定为：handle 判空 → n<0 → uplo 合法性 → lda>=max(1,n) → n=0 成功早返回 → A/AP 非空检查。同族实数 Host 在 lda 校验前处理 n=0，本算子不沿用该顺序。
2. 非法 uplo 返回 INVALID_VALUE，不返回 INVALID_ENUM（依据见 2.5.1 返回码表）。
3. n=0 且 lda>=1、uplo 合法时允许空数据指针，不启动 kernel、不写输出；n=0 且 lda=0 时 lda 校验先于早返回执行，判为非法并返回 ACLBLAS_STATUS_INVALID_VALUE，与第 1 条顺序一致。
4. 输入值不做扫描，Inf、NaN、±0、subnormal 按原始位模式透传，不做共轭、乘一、加零或 dtype 收窄。
5. A 与 AP 不允许重叠；任务将重叠列为测试场景但行为未定义，测试框架应识别并拒绝启动。
6. 仅支持 COMPLEX64 与列主序，无批量、stride、转置。

# 三、需求详细设计

## 3.1 调用方式

Host 侧创建 ACL context 与 stream，初始化 BLAS handle 并绑定 stream，分配互不重叠的 A、AP 设备内存，H2D 拷贝输入并对 A 预填哨兵值；调用 aclblasCtpttr 后同步 stream，再 D2H 读回比对。计时区间不含分配、H2D 与 golden 比对。

```cpp
aclblasHandle_t handle;
aclblasCreate(&handle);
aclblasSetStream(handle, stream);

// AP: K 个复数；A: lda*n 个复数，已预填哨兵
aclblasStatus_t st = aclblasCtpttr(handle, ACLBLAS_UPPER, n, dAP, dA, lda);
aclrtSynchronizeStream(stream);
```

## 3.2 需求总体设计

采用“按输出物理块所有权分核 + 列内连续段 MTE2→UB→MTE3 复制”的方案：Host 计算分片与 chunk 参数，Kernel 只做地址计算与原始 word 搬运。不使用 GM 中间矩阵、不做全局同步、不做原子更新，结果与核执行顺序无关。

### 3.2.1 Host 侧设计（Tiling）

#### 3.2.1.1 分核策略

设平台查询到的可用 AIV 核数为 C，最小每核有效元素数为 G，有效核数：

```text
P = min(C, ceil(K / G))，K = n*(n+1)/2
G 候选值：{4096, 8192, 16384}（单位：有效复数元素）
选取依据：G 需使 P>=1 且单核工作量不低于一次 DMA 启动开销的等效元素量；
         上板标定方法为固定 n 扫描 G，取 r_i 达标且核间耗时差最小的最小值；
         标定前默认取中位候选 8192，并在自测报告中记录实际取值。
```

A 基址满足 32 Byte 对齐时按输出物理块划分：对 b=0..P 计算有效元素秩切点 r_b=floor(b*K/P)，用整数二分查找满足 S(j)<=r_b<S(j+1) 的列 j，再求 i=rowBegin(j)+r_b-S(j)、物理下标 q=j*lda+i；q 向下对齐到 4 个复数，首尾固定为 0 与 lda*n，去除重复边界。核 b 只处理 [q_b, q_(b+1)) 与列三角有效段的交集，从而保证任一 32 Byte 写块只归属一个核，即使 lda 非 4 的倍数、相邻列间仅有少量 padding 也不会跨核争写。被对齐移动的少量元素归入相邻核，不得丢弃。A 基址非 32 Byte 对齐或规模过小时退化为单核精确搬运；后续多核扩展必须按绝对输出地址证明块所有权，不能把 packed 连续区间等分后散写 A。

#### 3.2.1.2 数据分块和内存优化策略

每个复数按两个 uint32 word 搬运，避免浮点载入改变 NaN 载荷。设 T 为单槽最多复数数、B 为槽数（1 或 2）、H 为事件与对齐开销、U 为查询到的可用 UB：

```text
B * align_up(8*T, 32) + H <= U
T 候选值：{2048, 4096, 8192}（复数/槽）
B 候选值：{1, 2}
选取依据：先满足 UB 预算不等式，再取使单次 DMA 段长覆盖多数列段的最大 T；
         B 由位级正确性通过后的性能对比决定，标定前默认 T=4096、B=2（两槽 64 KiB）。
```

T=4096、B=2 时两槽占 64 KiB，仅作为候选值，不照搬实数实现的 MAX_CHUNK_SIZE。每次 DMA 只请求真实段长 8*count Byte：输入 UB 尾部可补齐，目的 GM 只写实际长度，对齐扩展不得变成额外读或越界写。源、目的列首偏移分别计算，不假设对齐余数相同。

DataCopyPad 在 arch35 上的具体上限常量与编译期断言（以 CANN 9.1.0 arch35 头文件定义为准，实现时在 ctpttr_tiling_data.h 中固化下列常量并用 static_assert 断言，减少对头文件的隐式依赖）：

| 维度 | 常量名（实现内定义） | 断言值 | 超限拆分策略 |
| --- | --- | --- | --- |
| 单次字节数 | CTPTTR_MAX_PAD_BYTES | 32768（=8*T，T=4096） | 按 T 切 chunk，逐 chunk 搬入搬出 |
| 块数 blockCount | CTPTTR_MAX_PAD_BLOCKS | 4096 | 按块数均分为多段，段间复用同一槽位 |
| 块长 blockLen | CTPTTR_MAX_PAD_BLOCKLEN | 32768，且 32 Byte 对齐 | 缩短块长并增加块数，保持总字节不变 |
| src/dst stride | CTPTTR_MAX_PAD_STRIDE | 4294967295（2^32-1） | 超出则拆为多次非 stride 连续搬运 |

断言写法示例：`static_assert(CTPTTR_MAX_PAD_BYTES == 8 * 4096, "pad bytes limit mismatch");`，其余三项同理；若头文件上限调整，编译期即报错，避免运行期越界。

单槽基线为 MTE2→MTE3 完成后写回、再等 MTE3→MTE2 才复用。双槽预取的槽位状态机与事件复用条件如下：

| 状态 | 进入条件 | 允许动作 | 迁移 |
| --- | --- | --- | --- |
| FREE | 初始 / 该槽 MTE3 完成事件已到达 | 可发起 MTE2 搬入 | MTE2 下发后 → LOADING |
| LOADING | 已下发 MTE2 | 仅等待本槽 MTE2 完成事件 | 事件到达 → READY |
| READY | 本槽 MTE2 完成 | 可下发 MTE3 搬出 | MTE3 下发后 → STORING |
| STORING | 已下发 MTE3 | 仅等待本槽 MTE3 完成事件 | 事件到达 → FREE |

事件复用条件：每槽独占一对事件（MTE2 完成、MTE3 完成），不复用另一槽的事件；同一槽再次进入 LOADING 前必须观察到本槽上一轮 STORING→FREE 的 MTE3 完成事件，即“写回完成才可重写缓冲”。预取规则：仅当另一槽处于 FREE 且尚有未处理 chunk 时，才对另一槽下发 MTE2；两槽同时处于 LOADING/STORING 时不再下发新搬运。末尾排空：停止预取后，对每个非 FREE 槽等待其事件链走完至 FREE。由于每槽的读、写事件串行且互不共享，异步复用不存在同槽读写竞争，也不存在跨槽事件误等待。

#### 3.2.1.3 tilingKey 规划策略

tilingKey 由 uplo 与分核模式两个维度编码，槽数 B 不进入 tilingKey，而由 tiling 数据字段下发，kernel 按该字段选择单槽或双槽路径，避免 key 与槽数组合爆炸导致分支与数据不一致：

| tilingKey | 条件 | kernel 分支 | 槽数来源 |
| --- | --- | --- | --- |
| 0 | UPPER，单核（P=1 或基址非对齐） | 单核精确复制 | tiling.B，单核固定 B=1 |
| 1 | LOWER，单核（P=1 或基址非对齐） | 单核精确复制 | tiling.B，单核固定 B=1 |
| 2 | UPPER，多核（P>1 且基址对齐） | 输出独占分片 | tiling.B ∈ {1,2} |
| 3 | LOWER，多核（P>1 且基址对齐） | 输出独占分片 | tiling.B ∈ {1,2} |

一致性约束：Host 写 tiling 时先定 tilingKey 再定 B，且单核 key 强制 B=1；Kernel 入口用 `assert(tilingKey<2 || tiling.B<=2)` 与 `assert(tilingKey>=2 || tiling.B==1)` 校验组合合法，非法组合直接走单槽保守路径。T、分片边界同样由 tiling 数据下发；n=0 不启动 kernel。UPPER 与 LOWER 的 S、rowBegin、len 分别计算，不共用同一套列起点公式。

### 3.2.2 Kernel 侧设计

#### 3.2.2.1 Kernel 侧实现描述

1. 从 tiling 数据读取 uplo、n、lda、本核物理区间 [q_begin, q_end)、T、B 与 tilingKey，定位涉及的首列 j0=q_begin/lda。
2. 对每列 j 求三角有效行区间 [rowBegin, rowBegin+len) 与本核区间的交集；交集为空直接跳过。
3. 对有效行段 [i0,i1)，源地址 AP + S(j) + i0 - rowBegin，目的地址 A + j*lda + i0，段长 i1-i0 个复数；地址与字节偏移全程使用 uint64/size_t，先提升 n 再计算 n+1 与 2n。
4. 段按不超过 T 个复数切 chunk，按 2*count 个 uint32 word 搬入 UB；等 MTE2 完成后以精确 8*count Byte 写回 A。
5. 槽位按 3.2.1.2 的状态机管理：当前槽 MTE3 完成后才可再次用于搬入；仅当另一槽为 FREE 时预取后续 chunk。
6. 全部段处理完后停止预取，逐槽等待事件链走完至 FREE，结束。整个路径只有地址计算与原始 word 搬运，不做浮点比较或类型转换。

#### 3.2.2.2 Ascend C 实现流程图

```text
Kernel 开始
  │
  ├─ 读取 tiling：uplo / n / lda / 本核区间 / T / B / tilingKey
  ├─ 校验 tilingKey 与 B 组合，非法则 B=1
  ├─ j = q_begin / lda
  ├─ while j < n 且 j*lda < q_end
  │     ├─ 计算 S(j)、rowBegin(j)、len(j)
  │     ├─ 求 [rowBegin, rowBegin+len) ∩ 本核区间
  │     ├─ 交集为空 ? ──是──> j++，继续
  │     ├─ 按 T 切 chunk
  │     │     ├─ 选 FREE 槽，MTE2 读入 AP 段（2*count 个 uint32）→ LOADING
  │     │     ├─ 等本槽 MTE2 完成 → READY
  │     │     ├─ MTE3 写 8*count Byte 到 A → STORING
  │     │     ├─ 等本槽 MTE3 完成 → FREE
  │     │     └─ 另一槽 FREE 且有余 chunk ? ──是──> 预取下一 chunk
  │     └─ j++
  ├─ 排空全部非 FREE 槽
  └─ Kernel 结束
```

#### 3.2.2.3 与标杆算子流程图的差异点和原因

1. 粒度差异：CPU 参考逐元素复制，设备把列内连续有效行段整体交给 DMA，减少指令与地址计算开销。
2. 并行方式差异：CPU 单线程按列推进，设备按输出物理块所有权分核，避免多核写同一 32 Byte 块。
3. 缓冲差异：CPU 直接读写内存，设备引入 UB 单/双槽与 MTE2/MTE3 事件，用异步重叠掩盖搬运延迟。
4. 边界处理差异：CPU 依赖循环自然结束，设备显式计算尾段长度并按真实字节数写回，保证未选三角与 padding 不被触碰。
5. 不变部分：元素映射关系、packed 下标推进顺序与位模式完全一致，因此结果可与 CPU 参考逐位比对。

## 3.3 支持硬件

| 芯片版本 | 涉及勾选 |
| --- | --- |
| Ascend 950PR（arch35 / DAV_3510） | 是 |
| 950DT、A2/A3 | 否（不在本任务范围） |

核数与可用 UB 通过平台接口查询，不假设各款型一致；自测报告需记录实际型号、SoC、驱动、编译器、CANN 版本与源码提交号。

## 3.4 算子约束限制

- 仅支持 COMPLEX64、列主序 A 与按列 packed AP。
- n>=0，lda>=max(1,n)，A 与 AP 不得重叠。
- 不支持批量、任意 stride、共轭、转置、广播。
- 不支持 n=0 且 lda=0 的调用；n=0 合法调用不启动 kernel。
- 超大尺寸下所有偏移必须可由宽整数表示，不得截断为 32 位。

# 四、特性交叉分析

| 交叉项 | 影响与措施 |
| --- | --- |
| UPPER/LOWER × packed 地址 | 两套独立列起点公式，用 n=1/2/3/5 穷举映射验证 |
| 工作量均衡 × 输出写块 | 以有效元素秩均衡、以物理块边界切分，保证写块独占 |
| 尾段 × 三角保护区 | 只按真实段长访问，目的区间严格限定在所选三角内 |
| 复数 × 特殊值 | 以 uint32 word 位模式传输，保留 NaN 载荷、Inf 符号与 ±0 |
| 空矩阵 × lda 校验 | lda 校验先于 n=0 早返回，避免非法 lda 被放过 |
| 大规模 × 中间整数 | n+1、2n、乘法与字节偏移从起点使用宽整数 |
| 双槽 × 异步复用 | 每槽独立状态机与事件，写回完成才复用，末尾统一排空 |
| tilingKey × 槽数 | 槽数走 tiling 字段而非 key，入口断言组合合法 |
| 与实数 stpttr 共存 | 新增独立文件与测试 target，不修改实数接口行为 |

# 五、可维可测分析

## 5.1 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 位精确 | 所选三角与 AP 对应元素实、虚部 uint32 位模式完全相同；未选三角与 padding 与调用前快照逐字节相同 | 任务包精度要求 |
| 匹配率 | 匹配率必须为 1.0，位差异为零；NaN 与 Inf 不得互相视为等效 | 任务包精度要求 |
| 单用例性能 | 每条用例 r_i = GPU_ms*1000 / NPU_avg_us >= 0.4 | 任务包性能要求 |
| 整体性能 | 全部 200 条 PF 用例 r 的算术平均 >= 0.5，两项同时满足 | 任务包性能要求 |
| 计时方式 | 950PR 上 warmup 5 次，取至少 10 次成功执行的 msprof op task duration 算术平均 | 任务包性能要求 |

精度比对必须使用位比较，不能用浮点相等替代（NaN 不等于自身，±0 数值相等但位不同）。性能基线环境为任务包注明的 H100 80GB、CUDA 13.2、cuBLAS 13.3、驱动 580.65 及以上；随包 verify_performance.py 解析的 GTest 总时间含准备与比对，不能替代正式 task duration。

## 5.2 测试方案

- 用例规模：附件共 1200 行，其中 1000 条非 PF、200 条 PF，12 条期望 INVALID_VALUE；200 条 PF 的 (n,uplo,lda) 组合唯一，与 GPU 基线一一匹配。
- 数据分布：精度输入含 406 条 GAUSS_NORM_5_2，PF 为固定均匀分布；需按有效随机子集审计均匀/正态配额与 uplo 比例，记录 μ/σ、截断范围与随机种子。
- 独立补充用例：空 handle；n=0 与非法 uplo/lda/空指针组合；负 n；n=1/2/3/5 映射穷举；32 Byte 边界与非标准基址；tile 与核切点；lda=n、n+1、n+3、2n；n=8192；宽整数地址模型；重复执行确定性。
- 保护区检查：A 的未选三角与 padding 预填非零且互不相同的位级哨兵，逐字节对照调用前快照；AP 前后加保护区核对未被改写。
- golden：独立 CPU 参考用逐列递增 packed 位置的循环实现，与设备侧闭式 S 公式不共用地址 helper，以便检出公式错误；普通数据可另用 LAPACK 3.12.0 交叉核对。
- 执行方式：GTest 驱动 CSV 用例，非法尺寸使用最小 dummy 缓冲，不按非法值分配内存；地址模型检查不替代实际 NPU 执行。

## 5.3 兼容性分析

新增公共复数接口与独立 arch35 实现，保留现有实数 stpttr 接口及其他产品线构建；接口能力表标注仅支持 950PR。本文包含输入契约、映射公式、分核策略、内存预算、返回码定义、golden 与测试方案，可独立实现与评审，不依赖其他任务文档或提交。

## 5.4 风险与遗留项

| 风险 / 遗留项 | 说明与应对 |
| --- | --- |
| 分核阈值 G 未标定 | 已给出候选值 {4096, 8192, 16384} 与标定方法，默认 8192，需上板确认 |
| 单槽/双槽收益未验证 | 位级正确性全部通过后再比较两种配置的性能 |
| DataCopyPad 上限常量 | 已按 arch35 头文件固化常量并加编译期断言，头文件变更时需同步复核 |
| 非对齐基址退化单核 | 大 n 且基址非对齐时性能可能不足，需评估对齐切分扩展 |
| 重叠输入行为未定义 | 测试框架识别并拒绝启动，不假定返回特定错误码 |
| 性能门槛达成情况 | 尚未上板实测，r_i 与均值门槛需在实现阶段验证 |

# 六、参考资料

1. 04_tasks/01_community-task-2026/tasklist/11月社区任务-aclblasCtpttr算子开发（950）/Xztxzt/docs/design.md（团队 Xztxzt，仓库采用 MIT License）。关键结论摘录：分核公式 P=min(C,ceil(K/G)) 且 G 需上板标定；T=4096、B=2 时两槽占 64 KiB 仅为候选；校验顺序为 handle→n<0→uplo→lda→n=0 早返回→指针非空；非法 uplo 不返回 INVALID_ENUM；n=0 且 lda=0 必须报错；用例共 1200 行（1000 非 PF、200 PF、12 条 INVALID_VALUE），精度输入含 406 条 GAUSS_NORM_5_2；性能门槛 r_i>=0.4 且 200 条均值 >=0.5。
2. 同一任务别名目录 CANN训练营华南师范-aclblasCtpttr算子开发（950）下已合入的设计文档（仓库采用 MIT License）。各文档在 tilingKey 取值与槽数候选等细节上表述略有差异，本文按多数说法取值并在正文中注明。
