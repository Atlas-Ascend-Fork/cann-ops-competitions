# aclsparseCcsr2gebsr、aclsparseCgebsr2gebsc、aclsparseCnnz 详设

# 需求背景

本设计对应 2026 年 12 月社区任务「aclsparseCcsr2gebsr、aclsparseCgebsr2gebsc、aclsparseCnnz 算子开发（950）」。目标是在 `ops-sparse` 里为昇腾 950（arch35，DAV_3510）补齐三条 complex64 稀疏能力：CSR 到通用块 CSR、通用块 CSR 到通用块 CSC，以及列主序稠密复数矩阵的非零计数。代码分别落在 `sparse/csr2gebsr`、`sparse/gebsr2gebsc`、`sparse/nnz`。公共复数类型复用已有 `aclsparseComplex`，布局 `{ float x; float y; }`，8 字节，实部偏移 0，虚部偏移 4，不另造同布局结构体。

块稀疏训练和推理经常先把局部成块的 CSR 收成 GEBSR，再按块列访问时转成 GEBSC。Cnnz 用在稠密转稀疏之前，按行或按列给出非零个数，用来分配索引和值缓冲。三条路径都对标 cuSPARSE 的 typed API：`cusparseCcsr2gebsr_bufferSize` / `cusparseXcsr2gebsrNnz` / `cusparseCcsr2gebsr`，`cusparseCgebsr2gebsc_bufferSize` / `cusparseCgebsr2gebsc`，以及 `cusparseCnnz`。库内已有实数或窄类型实现，complex64 的差异集中在 8 字节搬运、显式零仍占块、NaN/Inf/`+0`/`-0` 的判零，以及尾块补 `+0`。这些语义必须在 950 的 AIV 上完成，不能在运行时退回 CPU。

CANN 发行包里没有与这三个 legacy 接口同名的独立 TBE kernel。对照时以 `aclsparse` 公共头和 cuSPARSE 行为为准：原型看 `include/cann_ops_sparse.h`，信息库不另注册同名条目。本设计只规定 Host 校验、tiling、workspace 和 AIV kernel，Torch 适配与验收日志放到后续代码 PR。

# 需求分析

## 功能需求

| 算子 | 对标 | 必须交付的阶段 |
|---|---|---|
| `aclsparseCcsr2gebsr` | bufferSize、Xcsr2gebsrNnz、Ccsr2gebsr | 工作区查询、只根据索引的结构统计、按块内方向写值和列索引 |
| `aclsparseCgebsr2gebsc` | bufferSize、Cgebsr2gebsc | 工作区查询；`SYMBOLIC` 只写结构，`NUMERIC` 再按字节搬块 |
| `aclsparseCnnz` | Cnnz | `ROW` 逐行计数或 `COLUMN` 逐列计数，并返回逻辑非零总数 |

`mb = ceil(m / rowBlockDim)`，`nb = ceil(n / colBlockDim)`。块尺寸必须为正。`dir` 只决定块内元素按行主序还是列主序存放，块网格本身不转置，也不是共轭。输入、输出 descriptor 都是 GENERAL，索引起始值各自取 0 或 1。GEBSR 到 GEBSC 只有一个 `baseIdx`，同时解释输入和输出。

非零判定是 `(x != 0) || (y != 0)`。`+0` 与 `-0` 都视为零；任一浮点分量为 NaN 或 Inf 时该复数计为非零。块是否存在只看存储坐标：显式零仍然占块，块内多个值按槽位分别写入，不做加法。`SYMBOLIC` 不得改写调用前的 `bscVal`。

## 依赖与模块

外部依赖是 CANN 9.x 运行时、昇腾 950 驱动、`aclsparse` 的 handle、descriptor、action、index base、状态码和绑定 stream。调用服从该 stream，不在库内改绑默认流。工作区查询写 host 侧 `size_t`，执行阶段使用查询结果分配的设备缓冲。

内部模块分成三层。公共头声明 typed 入口。`arch35` Host 做参数校验、空输入短路、tiling 和 workspace 绑定。`arch35` Kernel 只在 AIV 上跑：Cnnz 用向量双缓冲，两个块转换用 SIMT。测试放在 `test/nnz`、`test/csr2gebsr`、`test/gebsr2gebsc`，Golden 在 CPU 上独立计算，设备结果与之比较。

## 约束与非目标

`m`、`n`、`mb`、`nb`、`nnzb`、块尺寸和索引都是 int32。`m * n`、`lda * n`、`mb + 1`、`nb + 1`、`nnzb * rowBlockDim * colBlockDim` 溢出 int32 或 size 计算溢出时，Host 在下发前返回 `ACL_SPARSE_STATUS_INVALID_VALUE`。空 handle、非法 enum、空必需指针、`nnz > 0` 且行数为 0，同样在 Host 拒绝。不支持的 dtype 返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`。

本任务不交付转置、共轭、FP32/FP16 等其他值类型、自动微分，也不把稠密矩阵直接送进两个块转换。GEBSR 到 GEBSC 的 typed 入口固定 `valType = ACL_COMPLEX64`、`dirA = ROW`，块尺寸相同，走 direct copy；块内转置留在通用 kernel 里，本接口不进入。

# 算子分析

三个算子共享 complex64 布局和 950 AIV 执行，切分轴不同。

| 算子 | 范式 | 切分轴 | 主输出 |
|---|---|---|---|
| `aclsparseCnnz` | SIMD，UB 双缓冲 | 逻辑列 `n` | 行或列计数，加非零总数 |
| `aclsparseCcsr2gebsr` | SIMT，一块行一段 | 块行 `mb` | `bsrRowPtrC`、`bsrColIndC`、`bsrValC`、`nnzb` |
| `aclsparseCgebsr2gebsc` | SIMT，按存储块分段 | 存储块 `nnzb` | `bscColPtr`、`bscRowInd`，数值模式再写 `bscVal` |

Cnnz 的元素地址是 `A[j * lda + i]`。逻辑区是 `0 <= i < m`、`0 <= j < n`，`m <= i < lda` 的填充不参与计数。`m = 0` 或 `n = 0` 时不启动 kernel，总数写 0，所选方向的计数清 0。

CSR 到 GEBSR 分成查询、结构、数值三段。结构阶段不读 `csrValA`。`nnzb` 是非空块数，可由 `bsrRowPtrC[mb] - bsrRowPtrC[0]` 恢复。尾部凑不满一块的行列填 complex64 的 `+0`。`m = 0` 时工作区为 0；`n = 0` 时块行计数全 0，`nnzb = 0`。

GEBSR 到 GEBSC 把块 `(i, j)` 归到列 `j`，输出行索引为 `i`。块内字节顺序不变。全零块仍保留。`nnzb = 0` 时不启动转换 kernel，仍写满 `nb + 1` 个列指针。`mb = 0`、`nb = 0` 或 `nnzb = 0` 时查询字节数为 0。

# Host/Tiling 设计

Host 统一顺序是：校验 handle 与枚举，检查形状、指针和溢出，处理空输入，计算 workspace 与核数，写入 tiling，在绑定 stream 上下发。下发前用 `aclrtGetLastError(ACL_RT_THREAD_LEVEL)` 清掉线程上的旧错误，下发后 `aclrtPeekAtLastError`，失败返回 `ACL_SPARSE_STATUS_EXECUTION_FAILED`。

Cnnz 的核数 `numBlocks = min(n, AIV 核数)`。第 `block` 个核的列区间按余数均分，前 `n % numBlocks` 个核多 1 列。`HOST` pointer mode 用 handle 工作区里的 4 字节设备缓冲接总数，再按 stream 做 D2H；`DEVICE` 模式直接写调用方指针。`ROW` 的行计数在启动前清 0，供多核原子加。

CSR 到 GEBSR 的 `bufferSize` 不读值。`m > 0` 时

```text
workspaceBytes = (mb + 1 + mb * nb + aivCoreNum) * sizeof(int32)
```

布局是 `nnzBlocksPerRow(mb)`、`nnzbDev(1)`、`marker(mb * nb)`、`segSum(aivCoreNum)`。`marker` 先填 `0xFF`。结构阶段和前缀和必须同一核数，因为前缀和里有 `SyncAll`：`useBlocks = min(aivCoreNum, ceil(mb / 128))`。`mb <= 128` 走单核前缀和。数值阶段改为 `useBlocks = min(aivCoreNum, mb)`，各核的值区间由 `bsrRowPtrC` 切开，互不重叠。

GEBSR 到 GEBSC 把 `nnzb` 切成 stripe，避免所有块打到同一组原子计数：

```text
stripeCount = min(ceil(nnzb / 256), aivCoreNum, floor(16 MiB / ((nb + 1) * 4)))
stripeSize  = ceil(nnzb / stripeCount)
workspace   = (1 + stripeCount) * (nb + 1) * 4 + nb * 4 + nnzb * 4 * 2
```

16 MiB 只限制直方图。`nb` 很大时减少 stripe。`nnzb < 131072` 用 stripe 私有游标；大于等于该阈值时按列原子加。`NUMERIC` 的拷贝按输出位置再均分到满核。

# Kernel 设计

Cnnz 固定 `m_tile = 256`、`n_tile = 60`，输入队列深度 2。向量一次处理 64 个 complex64：两次 `LoadAlign<float>` 再 `DeInterleave`。`ROW` 沿本核逻辑列累加到 `rowPart`，出 tile 后原子加到 `nnzPerRow`。`COLUMN` 沿逻辑行归约到 `colPart`，直接写本核独占的列。核内 `ReduceSum` 得到 `coreTotal`，再原子加到总数。

CSR 到 GEBSR 分三阶段。计数阶段一个 SIMT 线程扫若干块行，列块号用 `colBlock = (int)((float)col * (1 / colBlockDim))`，`marker` 去重后写入 `nnzBlocksPerRow`。前缀和在多核时合成一个 kernel：段内 inclusive scan、`SyncAll`、核 0 对 `segSum` 做 exclusive scan、再 `SyncAll` 后把段偏移加回 `bsrRowPtrC`。数值阶段按密度选列表、位图或 32 路归并。块内槽位是 `dir = ROW` 时 `inRow * colBlockDim + inCol`，`COLUMN` 时 `inCol * rowBlockDim + inRow`。本核先 `Fill(0)`，空槽保持 `+0`；显式零、NaN、Inf 按 `uint64` 原样写入。

GEBSR 到 GEBSC 的流水是分段列计数、直方图求和、列指针前缀和、按列放置、按源块下标 `k` 插入排序恢复行序、按需拷值。排序后同一列的 `bscRowInd` 严格递增。`SYMBOLIC` 写出行索引后返回，不读 `bsrVal`。direct copy 的块字节数是 `rowBlockDim * colBlockDim * 8`，对齐时一次搬 4 个 `uint64`。

# 硬件与约束

目标芯片是昇腾 950PR（DAV_3510）。三条 kernel 都是 `KERNEL_TYPE_AIV_ONLY`，不用 Cube。3510 的 UB 按 248 KiB 预算；SIMT 从中划出 128 KiB DCache，动态 UB 120 KiB，编译器另留约 8 KiB。Cnnz 的双缓冲 tile 必须落在这条 UB 预算内，因此 `m_tile` 与 `n_tile` 取固定值而不是运行时拼到 UB 上限。CSR 到 GEBSR 的共享位图最多 `24576` 个 `uint32`；`nb > 8192` 或 `rowBlockDim > 32` 时改走单线程归并，避免位图或每线程 32 项列表溢出。SIMT 线程上限：结构阶段 128，GEBSC 每 block 最多 256，warp 都是 32。

dav-3510 上 `__simt_vf__` 内的 `blockDim.x` 不是 SIMT 线程数。线程数和 block 号由 Host 写入 tiling，或在 VF 外用 `AscendC::GetBlockIdx()` 取出再传入。跨核同步只出现在 GEBSR 前缀和的两次 `SyncAll`，核数与计数阶段一致。GEBSC 的直方图区受 16 MiB 上限约束。所有设备写都走 handle 绑定的 stream。同输入重复调用时，整数计数、块结构和搬运的位模式保持一致。

# 可维可测

## 精度与确定性

索引和计数与 CPU Golden 做 int32 逐元素比较。complex64 比较 8 字节位模式：显式 `+0`、`-0`、NaN、Inf 都要保留，空槽必须是实部和虚部均为 `+0` 的位。`SYMBOLIC` 用例在调用前把 `bscVal` 填成哨兵，返回后哨兵不变。同一输入连续调用两次，行指针、列索引、块值和计数必须一致。Cnnz 的 Golden 用 `(x != 0) || (y != 0)` 独立计数，不把 NaN 当成零。

## 功能与非法参数

板上功能至少覆盖：Cnnz 的 `ROW`/`COLUMN`、`lda > m` 的填充列、空的 `m` 或 `n`、Host/Device pointer mode、`+0`/`-0`/NaN/Inf；CSR 到 GEBSR 的四种 base 组合、非方阵、`rowBlockDim != colBlockDim`、显式零仍产生块、尾块补零、`m = 0` 与 `nnzb = 0`；GEBSR 到 GEBSC 的 `SYMBOLIC`/`NUMERIC`、空列、`nnzb = 0` 仍写 `nb + 1` 个列指针、全零块仍出现、base 0 和 1。

非法参数在 Host 返回确定状态码，不启动 kernel：空 handle 为 `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`；负维度、非法 base/action/dir、必需指针为空、int32 溢出为 `ACL_SPARSE_STATUS_INVALID_VALUE`；工作区不足为 `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`；AIV 核数为 0 为资源或内部错误。日志使用 `OP_LOGE`，标签分别是算子名，消息里带上非法参数的名字和数值。不在设备上读未初始化的 workspace，也不把这些错误改成 CPU 计算。

## 构建、日志与后续验收

功能测试用

```text
cmake -S ops-sparse -B build -DSOC_VERSION=ascend950 -DOP_LIST=<op> -DBUILD_TEST=ON
cmake --build build --target <op>_test
```

`<op>` 取 `nnz`、`csr2gebsr`、`gebsr2gebsc`。gtest 从 `build/test/<op>` 启动，以便读到同目录 CSV。运行日志保留用例名、状态码和首个不一致下标。性能与内存采集沿用任务书的阶段计时和 workspace 字节数，本设计 PR 不附带原始日志；那些证据随代码实现 PR 提交。失败用例保留原始输出，不通过删日志改变结论。

# 详细设计

三个算子都在昇腾 950（arch35）上处理 complex64。公共值类型是已有的 `aclsparseComplex`，布局 `{ float x; float y; }`，8 字节，实部偏移 0，虚部偏移 4。`mb = ceil(m / rowBlockDim)`，`nb = ceil(n / colBlockDim)`。块尺寸必须为正。`dir` 只决定块内元素按行主序还是列主序存放，块网格本身不转置。

| 算子 | 范式 | 切分轴 |
|---|---|---|
| `aclsparseCnnz` | SIMD，UB 双缓冲 | 逻辑列 `n` |
| `aclsparseCcsr2gebsr` | SIMT，块行一段一块 | 块行 `mb` |
| `aclsparseCgebsr2gebsc` | SIMT，按块分段 | 存储块 `nnzb` |

## 1. aclsparseCnnz

### 1.1 算子定义

对标 `cusparseCnnz`。对 `m×n` 的 complex64 列主序稠密矩阵统计非零元素。`ROW` 输出 `m` 个行计数，`COLUMN` 输出 `n` 个列计数，并返回逻辑矩阵非零总数。

元素 `(i, j)` 地址为 `A[j * lda + i]`。逻辑区域为 `0 <= i < m`、`0 <= j < n`。填充区 `m <= i < lda` 不参与统计。

非零判定为 `(x != 0) || (y != 0)`：`+0` 与 `-0` 都等于 `0`，任一分量为 NaN 或 Inf 时计为非零。

```c
aclsparseStatus_t aclsparseCnnz(
    aclsparseHandle_t handle, aclsparseDirection_t dirA,
    int m, int n, const aclsparseMatDescr_t descrA,
    const aclsparseComplex* A, int lda,
    int* nnzPerRowColumn, int* nnzTotalDevHostPtr);
```

`m = 0` 或 `n = 0` 时不启动 kernel。总计数写 0；所选方向的输出长度为正时，把对应计数清 0。

### 1.2 输入输出

| 参数 | 方向 | dtype | shape / 约束 |
|---|---|---|---|
| `A` | 输入 | complex64 | 列主序，逻辑 `m×n`，`lda >= max(1, m)`，物理容量 `lda * n` |
| `dirA` | 属性 | enum | `ROW` 或 `COLUMN` |
| `m`, `n` | 属性 | int32 | `>= 0`，`m * n` 必须落在 int32 |
| `lda` | 属性 | int32 | 列跨度，元素单位 |
| `nnzPerRowColumn` | 输出 | int32 | `ROW` 长度 `m`，`COLUMN` 长度 `n`，设备指针 |
| `nnzTotalDevHostPtr` | 输出 | int32 | 非零总数。Host 或 Device 由 handle pointer mode 决定 |

`HOST` 模式用 handle 工作区里的 4 字节设备缓冲接总数，kernel 结束后按绑定 stream 做 D2H。`DEVICE` 模式直接写调用方指针。`ROW` 的行计数在启动前清 0，因为多个核会原子加到同一行。

### 1.3 实现方案

列主序的搬运单位是逻辑列。分核固定按 `n` 均匀切分。`dirA` 不改变搬运大小和分核轴，只选择两套向量模板。

| 模板 | 输出 | 核内归约 | 核间写回 |
|---|---|---|---|
| `ROW` | `(m,)` | 沿本核逻辑列累加，部分和 `rowPart` 长度 `m_tile` | 原子加到 `nnzPerRow` |
| `COLUMN` | `(n,)` | 沿逻辑行归约，部分和 `colPart` 长度 `n_tile` | 直接写 `nnzPerColumn` |

总数在核内用 `ReduceSum` 收成标量 `coreTotal`，出核时原子加到 `nnzTotal`。

### 1.4 核间切分

核数 `numBlocks = min(n, AIV 核数)`。第 `block` 个核的逻辑列区间：

```text
base = n / numBlocks
rem  = n % numBlocks
nBegin = block * base + (block < rem ? block : rem)
nCount = base + (block < rem ? 1 : 0)
```

前 `rem` 个核多拿 1 列。核与核的列区间不重叠。`COLUMN` 因此可以独占写回。`ROW` 的同一行会被多个核碰到，写回必须原子加。

### 1.5 核内切分与片上资源

UB 按 248 KiB 预算。输入 tile 是 `n_tile` 个逻辑列、每列 `m_tile` 个 complex64。固定

```text
m_tile = 256
n_tile = 60
```

向量一次处理 64 个 complex64：两次 `LoadAlign<float>` 各 64 个 float，再 `DeInterleave` 拆成实部和虚部。

| name | 队列 | shape | 字节 |
|---|---|---|---|
| in_tile | VECIN，深度 2 | `(n_tile, m_tile)` complex64，另加 32 字节对齐保护 | `2 * (60 * 256 * 8 + 32) = 245824` |
| countPart | VECOUT，深度 1 | `max(m_tile, n_tile)` 个 int32 | `256 * 4 = 1024` |
| reduceDst | VECCALC | 标量 | 32 |
| reduceWork | VECCALC | `max(m_tile, n_tile)` 个 int32 | 1024 |

合计 247904 字节，小于 `248 * 1024`。深度 2 的输入队列用来让下一块的 MTE2 与当前向量计算重叠：`CopyIn` 入队后立刻再发下一块，然后才 `DeQue` 做 `Compute`。

`CopyIn` 用 `DataCopyPad`。每个逻辑列搬 `m_tile_real * 8` 字节，源间隔 `(lda - m_tile_real) * 8`，所以 `m <= i < lda` 留在 GM，不进 UB。目的侧每列占满 `256 * 8 = 2048` 字节槽，尾块用 `m_tile_real` 截断有效行。

### 1.6 计算逻辑

两套模板共用同一条非零判断。`preg` 只打开本块剩余行，谓词外的 lane 不累加。

```text
LoadAlign low, high          # 64 个 complex64 = 128 个 float
DeInterleave real, imag
realZero = (real == 0)
imagZero = (imag == 0)
bothZero = realZero & imagZero
nnz = bothZero ? 0 : 1
```

`dirA = ROW`。外层按逻辑行切 `m_tile`，内层扫本核的逻辑列。`rowPart` 跨列累加，一整段行写回一次。

```text
coreTotal = 0
for m_offset in range(0, m, 256):
    m_tile_real = min(256, m - m_offset)
    rowPart[0:m_tile_real] = 0
    for n_offset in range(nBegin, nBegin + nCount, 60):
        n_tile_real = min(60, nBegin + nCount - n_offset)
        CopyIn A[n_offset : n_offset + n_tile_real, m_offset : m_offset + m_tile_real]
        for row in range(0, m_tile_real, 64):
            acc = rowPart[row : row + 64]
            for j in range(n_tile_real):
                acc += nnz_mask(column j, this 64 rows)
            rowPart[row : row + 64] = acc
    AtomicAdd nnzPerRow[m_offset : m_offset + m_tile_real], rowPart
    coreTotal += sum(rowPart)
AtomicAdd nnzTotal, coreTotal
```

`dirA = COLUMN`。外层按本核逻辑列切 `n_tile`，内层沿逻辑行把每列收成一个 int32。这些列只属于本核，直接存储。

```text
for n_offset in range(nBegin, nBegin + nCount, 60):
    n_tile_real = min(60, nBegin + nCount - n_offset)
    colPart[0:n_tile_real] = 0
    for m_offset in range(0, m, 256):
        m_tile_real = min(256, m - m_offset)
        CopyIn A[n_offset : n_offset + n_tile_real, m_offset : m_offset + m_tile_real]
        for row in range(0, m_tile_real, 64):
            for j in range(n_tile_real):
                colPart[j] += ReduceSum(nnz_mask(column j, this 64 rows))
    Store nnzPerColumn[n_offset : n_offset + n_tile_real] <- colPart
    coreTotal += sum(colPart)
AtomicAdd nnzTotal, coreTotal
```

## 2. aclsparseCcsr2gebsr

### 2.1 算子定义

对标 `cusparseCcsr2gebsr_bufferSize`、`cusparseXcsr2gebsrNnz`、`cusparseCcsr2gebsr`。三段分开：先查工作区，再只根据行列索引生成 `bsrRowPtrC` 和 `nnzb`，最后按块内方向写入 `bsrColIndC` 和 `bsrValC`。

输入是 `m×n` 通用 CSR。输出逻辑尺寸是 `mb * rowBlockDim × nb * colBlockDim`。尾部凑不满一块的行、列填 complex64 的 `+0`。块是否存在只看 CSR 里有没有落到该块的存储坐标。显式零仍然占块，同一块里的多个值按槽位分别写入，不做加法。

`descrA` 与 `descrC` 都是 GENERAL，索引起始值各自取 0 或 1。`aclsparseXcsr2gebsrNnz` 与数值类型无关，complex64 继续用它。数值阶段把一个 complex64 当成 `uint64_t` 搬位模式，`valSize = 8`。

```c
aclsparseStatus_t aclsparseCcsr2gebsr_bufferSize(
    aclsparseHandle_t handle, aclsparseDirection_t dir, int m, int n,
    const aclsparseMatDescr_t descrA, const aclsparseComplex* csrValA,
    const int* csrRowPtrA, const int* csrColIndA,
    int rowBlockDim, int colBlockDim, size_t* pBufferSizeInBytes);

aclsparseStatus_t aclsparseXcsr2gebsrNnz(
    aclsparseHandle_t handle, aclsparseDirection_t dir, int m, int n,
    const aclsparseMatDescr_t descrA, const int* csrRowPtrA, const int* csrColIndA,
    const aclsparseMatDescr_t descrC, int* bsrRowPtrC,
    int rowBlockDim, int colBlockDim, int* nnzTotalDevHostPtr, void* pBuffer);

aclsparseStatus_t aclsparseCcsr2gebsr(
    aclsparseHandle_t handle, aclsparseDirection_t dir, int m, int n,
    const aclsparseMatDescr_t descrA, const aclsparseComplex* csrValA,
    const int* csrRowPtrA, const int* csrColIndA, const aclsparseMatDescr_t descrC,
    aclsparseComplex* bsrValC, int* bsrRowPtrC, int* bsrColIndC,
    int rowBlockDim, int colBlockDim, void* pBuffer);
```

`m = 0` 时工作区为 0，不启动数值 kernel。`n = 0` 时块行计数全 0，前缀和写出 `nnzb = 0`。

### 2.2 工作区

`bufferSize` 在 Host 上算出字节数，不读 `csrValA`。`m > 0` 时

```text
workspaceBytes = (mb + 1 + mb * nb + aivCoreNum) * sizeof(int32)
```

布局：

```text
[ nnzBlocksPerRow (mb)
| nnzbDev          (1)
| marker           (mb * nb)
| segSum           (aivCoreNum) ]
```

`marker` 启动前按字节填 `0xFF`，每个 int32 初值是 `-1`。`n = 0` 时只把 `nnzBlocksPerRow` 清 0。

### 2.3 核间切分

块行是唯一的分核轴。第 `outerId` 个核拿到连续块行 `[blockRowStart, blockRowEnd)`。前 `mb % useBlocks` 个核多拿 1 行。

结构统计和前缀和共用一次切分，因为前缀和里有 `SyncAll`，核数必须和计数阶段一致：

```text
useBlocks = min(aivCoreNum, ceil(mb / 128))
```

`useBlocks == 1`（`mb <= 128`）走单核串行前缀和。`useBlocks > 1` 把三段扫描合成一个 kernel，用两次 `SyncAll` 代替额外启动。

数值阶段不需要跨核同步，按块行铺满向量核：

```text
useBlocks = min(aivCoreNum, mb)
```

各核负责的 `bsrValC` 区间由 `bsrRowPtrC` 切出，互不重叠。本核先对这段做一次 `Fill(0)`，空槽保持实部和虚部都是 `+0`。complex64 按两个 `uint32` 填零。

### 2.4 核内切分与片上资源

SIMT 从 UB 划出 DCache。3510 的 UB 是 248 KiB，DCache 128 KiB，启动时动态 UB 为 120 KiB。编译器另留 8 KiB，不在这个数里扣。

| 资源 | 大小 | 用途 |
|---|---|---|
| SIMT DCache | 128 KiB | 线程栈、访存缓存 |
| 动态 UB | 120 KiB | `SetLocalMemorySize` |
| 共享位图 `rowMask` | `96 KiB / 4 = 24576` 个 `uint32` | 一块行一组列块位图 |
| 列表缓存 | 每线程 32 项 | 列块号、原列号、行槽、源下标 |
| SIMT 线程上限 | 128，warp 32 | 结构阶段按本核块行数取，再向上对齐到 32 |

位图字数 `words = ceil(nb / 32)`。`nb <= 8192` 时一块行的位图不超过 256 个 `uint32`。数值阶段在 `2 <= rowBlockDim <= 32` 且 `nb <= 8192` 时，按 `rowBlockDim` 分组起线程：一组线程覆盖一条块行，组内第 `lane` 个线程负责块内第 `lane` 行。能同时驻留的组数受共享位图容量限制：

```text
groups = min(coreRows, floor(24576 / words) / rowBlockDim)
threads = align_down_or_up(groups * rowBlockDim, 32)
```

`words >= 128` 时不按位图容量缩线程，线程上限仍是 128。这时先统计每条块行的存储元个数，全部不超过 32 才走列表；任意一条超过 32 就改走位图，避免列表溢出后退回单线程归并。

### 2.5 计算逻辑

列块号用乘法代替除法：`colBlock = (int)((float)col * (1 / colBlockDim))`。块内槽位：

```text
dir = ROW:    inRow * colBlockDim + inCol
dir = COLUMN: inCol * rowBlockDim + inRow
```

**阶段一，按块行计数。** 一个 SIMT 线程负责本核的若干块行，步长是本核线程数。线程扫该块行覆盖的 CSR 行。坐标落到列块 `colBlock` 时，若 `marker[br * nb + colBlock] != br`，写成 `br` 并让计数加 1。同一块行里重复落到同一列块只计一次。结果写入 `nnzBlocksPerRow[br]`。这一阶段不读值。

**阶段二，前缀和。** 多核融合 kernel：

```text
Phase1  每核 1 个线程，对本核块行做 inclusive scan
        bsrRowPtrC[i + 1] = 段内前缀
        segSum[coreId] = 本段总和
        SyncAll
Phase2  仅核 0，对 segSum 做 exclusive scan，nnzbDev[0] = 总和
        SyncAll
Phase3  本核线程把 segSum[coreId] + baseC 加到本段的 bsrRowPtrC
        核 0 的 0 号线程写 bsrRowPtrC[0] = baseC
```

`nnzb = bsrRowPtrC[mb] - bsrRowPtrC[0]`。`nnzTotalDevHostPtr` 按 pointer mode 从 `nnzbDev` 回写。单核时不做 `SyncAll`，一条线程顺序扫完 `mb`。

**阶段三，填列索引和块值。** 三条路径，按块行密度选择。

1. 列表。`words >= 128` 且本核每条块行的存储元都不超过 32。一个线程收集 `(colBlock, rawCol, rowLane, src)`，插入排序后按列块去重。同一列块的多个槽写到同一个输出块。超过 32 项的块行在线程内改走归并。
2. 位图。一组线程处理一条块行。每个线程把自己那一行出现过的列块置位，`syncthreads` 后按字做 popcount，得到该列块在本块行输出里的序号 `rank`，再写 `bsrColIndC` 和对应槽的 `uint64` 值。`words <= 16` 时位图先放在线程私有的 16 字缓存里。
3. 归并。`rowBlockDim > 32`、`nb > 8192`，或位图放不进共享区。一个线程负责一条块行，对最多 32 行 CSR 做多路归并，按列块顺序写出。块值用行内二分找到该列块区间，只写真实存在的槽。

空槽不再单独写，它们已经在本核的 `Fill(0)` 里变成 `+0`。显式存储的 `+0`、`-0`、NaN、Inf 按原位模式写入。

## 3. aclsparseCgebsr2gebsc

### 3.1 算子定义

对标 `cusparseCgebsr2gebsc_bufferSize` 和 `cusparseCgebsr2gebsc`。输入 GEBSR 有 `mb` 个块行、`nb` 个块列、`nnzb` 个存储块，每块 `rowBlockDim * colBlockDim` 个 complex64。输出是同一逻辑矩阵的 GEBSC：块 `(i, j)` 归到列 `j`，输出行索引为 `i`。块的行列尺寸和块内字节顺序保持不变。

`SYMBOLIC` 只写 `bscColPtr` 和 `bscRowInd`。`NUMERIC` 同时按字节搬走块值。全零块仍然保留。`baseIdx` 同时解释输入和输出，只有 0 和 1。`nnzb = 0` 时不启动转换 kernel，仍写满 `nb + 1` 个列指针。

```c
aclsparseStatus_t aclsparseCgebsr2gebsc_bufferSize(
    aclsparseHandle_t handle, int mb, int nb, int nnzb,
    const aclsparseComplex* bsrVal, const int* bsrRowPtr, const int* bsrColInd,
    int rowBlockDim, int colBlockDim, size_t* pBufferSizeInBytes);

aclsparseStatus_t aclsparseCgebsr2gebsc(
    aclsparseHandle_t handle, int mb, int nb, int nnzb,
    const aclsparseComplex* bsrVal, const int* bsrRowPtr, const int* bsrColInd,
    int rowBlockDim, int colBlockDim, aclsparseComplex* bscVal, int* bscRowInd,
    int* bscColPtr, aclsparseAction_t copyValues, aclsparseIndexBase_t baseIdx,
    void* pBuffer);
```

typed 入口固定 `valType = ACL_COMPLEX64`、`dirA = ROW`，输入输出块尺寸相同，因此走 direct copy。通用 kernel 里还有块尺寸对调时的块内转置，本接口进不去。

### 3.2 工作区

把 `nnzb` 个块切成 `stripeCount` 段。每段先有自己的列直方图，避免所有块打到同一组原子计数上。

```text
stripeCount = min(ceil(nnzb / 256), aivCoreNum, floor(16 MiB / ((nb + 1) * 4)))
stripeSize  = ceil(nnzb / stripeCount)
```

16 MiB 只限制直方图区。`nb` 很大时自动减少 stripe，避免 `nb * stripeCount` 把工作区和后续按列扫描同时放大。

```text
segment     = (nb + 1) * sizeof(int32)
histBytes   = (1 + stripeCount) * segment
workspace   = histBytes + nb * sizeof(int32) + nnzb * sizeof(int32) * 2
```

布局：

```text
[ colCount      (nb + 1)
| stripeHist    (stripeCount * (nb + 1))
| cursor        (nb)
| slotK         (nnzb)     源块下标
| slotRow       (nnzb)     源块行号 ]
```

`mb = 0`、`nb = 0` 或 `nnzb = 0` 时查询结果是 0。启动前把工作区清 0。

### 3.3 核间切分

计数和 legacy scatter 的核数等于 `stripeCount`。第 `s` 段覆盖存储块 `[s * stripeSize, min(nnzb, (s + 1) * stripeSize))`。段与段的块区间不重叠，同一段里的列游标私有。

列直方图求和、列指针前缀和、以及 `nnzb >= 131072` 的 scatter，按 AIV 核数铺开。前缀和把 `nb` 个列均分成 `coreNum` 段，每核先扫自己的列，再把前驱核的段和加进来。

`NUMERIC` 的块值拷贝单独起满核。`slotK[pos]` 已经是该输出位置的源块下标，拷贝核按输出位置均分，不再抢游标。

### 3.4 核内切分与片上资源

结构用 SIMT。每 block 最多 256 线程，warp 32。线程数取 `min(256, work)` 再向上对齐到 32。`work` 在计数阶段是本段块数，在按列阶段是 `nb`。

前缀和在 UB 里放一块 `256 * items` 的 int32 tile，warp 内 `shfl` 做扫描，再把 8 个 warp 的边界接起来。列指针和直方图都在 GM，UB 只放这一小段扫描缓存。

块值不进 UB 队列。一个 SIMT 线程拿到输出位置后，按 8 字节从 GM 读到 GM。对齐到 8 字节时一次搬 4 个 `uint64`；不对齐时按字节搬。一块的字节数是 `rowBlockDim * colBlockDim * 8`。

### 3.5 计算逻辑

流水是：分段计数、按列求和、列指针前缀和、按列放置、按源下标恢复行序、按需拷值。

```text
CountCols
    线程扫本 stripe 的 bsrColInd
    col = bsrColInd[k] - base
    atomicAdd stripeHist[stripe * (nb + 1) + col], 1

SumStripeHist
    线程按列把 stripeCount 个直方图加到 colCount[col]

PrefixSum
    exclusive scan colCount -> bscColPtr
    bscColPtr[j] = base + sum(colCount[0:j])
    bscColPtr[nb] = base + nnzb

Place
    线程二分 bsrRowPtr 找到自己负责的第一块所在块行
    沿行指针走到后续块
    slot = atomicAdd(cursor[col], 1)          # 大 nnzb
         或 stripe 私有游标                     # nnzb < 131072
    pos = (bscColPtr[col] - base) + slot
    slotK[pos] = k
    slotRow[pos] = row

Order
    每列按 slotK 插入排序
    bscRowInd[pos] = slotRow[pos] + base
```

GEBSR 按块行存放，同一列上源下标 `k` 随块行增大。按 `k` 排序后，该列的 `bscRowInd` 严格递增。

`nnzb < 131072` 时先做 `StripeBase`：对每个列，把各 stripe 的直方图做前缀，得到该 stripe 在此列上的私有游标基址。legacy scatter 一个线程处理一个 stripe，写 `bscRowInd` 和 `slotK`，不再对游标原子加。`NUMERIC` 随后用满核 `copy` kernel 按 `slotK` 搬块。

`nnzb >= 131072` 时放置、排序和拷值放在同一个满核 scatter 里。游标用原子加，因为一个列会被多个核同时命中。`SYMBOLIC` 在写出 `bscRowInd` 后返回，不读 `bsrVal`，也不写 `bscVal`。

direct copy 的源、目的块内布局相同：

```text
blockBytes = rowBlockDim * colBlockDim * 8
dst[pos * blockBytes : (pos + 1) * blockBytes] =
    src[slotK[pos] * blockBytes : (slotK[pos] + 1) * blockBytes]
```

显式零、NaN、Inf 都原样留在这 8 字节里。块结构由输入的每个存储块决定，与块值是否为零无关。
