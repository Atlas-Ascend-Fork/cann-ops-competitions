# 需求背景

## 需求来源

本设计文档面向 CANN 社区任务「12月社区任务-`aclsparseCcsr2gebsr`/`aclsparseCgebsr2gebsc`/`aclsparseCnnz`算子开发（950）」，任务链接：<https://www.hiascend.com/activities/task-center/details/7f030688f9fa4b2892c3432047053414>。

目标是在 `cann/ops-sparse` 仓库中，面向 Ascend 950（`arch35` / DAV-3510）补齐单精度复数（`complex64`）稀疏块格式转换与稠密非零元统计算子族，对标 NVIDIA cuSPARSE 的 `cusparseCcsr2gebsr_bufferSize` / `cusparseXcsr2gebsrNnz` / `cusparseCcsr2gebsr`、`cusparseCgebsr2gebsc_bufferSize` / `cusparseCgebsr2gebsc` 以及 `cusparseCnnz`，同时保持仓库既有实数路径零回归。

## 背景介绍

稀疏块压缩行（GEBSR）、稀疏块压缩列（GEBSC）格式重排与稠密矩阵非零元计数是电磁仿真、量子化学、频域有限元及复数预处理求解器中的高频基础算子。

### 既有实现现状分析

通过对 `cann/ops-sparse` 仓库既有代码的逐文件核查，现状与待解决的关键问题如下：

1. **公共头文件与复数 ABI（`include/cann_ops_sparse.h`）**：当前仅定义 `aclsparseComplex { float x; float y; }`，尚未提供符合新复数 ABI 规范的 `aclsparseComplex64 { float real; float imag; }`，也未声明 `aclsparseCcsr2gebsr_bufferSize`、`aclsparseCcsr2gebsr`、`aclsparseCgebsr2gebsc_bufferSize`、`aclsparseCgebsr2gebsc` 与 `aclsparseCnnz` 五个公共入口。
2. **`sparse/csr2gebsr/arch35/` 现状与瓶颈**：
   - 既有实现（支持 `S`/`H`/`Bh`/`I`）在 workspace 中分配了 `marker[mb * nb]` 整型数组（`mb = ceil(m / rowBlockDim)`，`nb = ceil(n / colBlockDim)`），并在每个块行全扫 `[0, nb)`。在代表性性能规模 `P-003`（`m=131071, n=65537, block=3×7`）下光 `marker` 即达 `1.636 GiB`，超出任务书 `112 MiB` L2 工作区上限；在内存专项规模（`m=n=1048576, block=4×4`）下因 `mb * nb > INT32_MAX` 被 `ValidateDimUpperBound` 直接拒绝。
   - 既有 `aclsparseXcsr2gebsrNnz` 的 `ValidateNnzParams` 拒绝了 `nnzTotalDevHostPtr == nullptr`，而 cuSPARSE 规范与本任务要求支持 `NULL` 总数指针（调用方通过 `bsrRowPtrC[mb] - bsrRowPtrC[0]` 恢复 `nnzb`）。
3. **`sparse/gebsr2gebsc/arch35/` 现状与瓶颈**：
   - 既有泛型接口 `aclsparseGebsr2gebsc` 参数顺序为 `(..., bscVal, bscColPtr, bscRowInd, ...)` 且仅支持 2B/4B 类型；而本次定型接口 `aclsparseCgebsr2gebsc` 对标 cuSPARSE，参数顺序为 `(..., bscVal, bscRowInd, bscColPtr, copyValues, baseIdx, pBuffer)`，元素大小 8 字节，且带 `ACL_SPARSE_ACTION_SYMBOLIC` / `ACL_SPARSE_ACTION_NUMERIC` 动作区分（块内元素布局按存储位置原样重排，非稠密矩阵转置、非复数共轭、非块内转置）。
   - 既有 `Scatter` 核采用 `dim3{1}` 单线程按 `uint8_t` 逐字节拷贝块数据，在大块流量（如 `nnzb=524288, block=3×7`，复数块数据约 `88 MiB`）下带宽受限；同时超大 `nb` 时需约束核间局部直方图份数以确保总 workspace 严格落在 L2 容量内。
4. **`sparse/nnz/arch35/` 现状与瓶颈**：
   - 既有 `aclsparseSnnz` 仅支持 `float32`，在空逻辑矩阵（`m == 0 || n == 0`）且所选方向长度大于 0（如 `m=0, n=9, dirA=COLUMN` 或 `m=5, n=0, dirA=ROW`）时未将 `nnzPerRowColumn` 清零，且每次调用在 `HOST` 模式下执行运行时 `aclrtMalloc`/`aclrtFree`，增加调度开销与瞬时分配记录。

### 接口参数与功能分析

本任务涉及 6 个公共 C ABI 接口（5 个新增 + 1 个共享增强），完整 C 函数原型如下：

```cpp
// 1. CSR -> GEBSR 三阶段接口（参数名为 dir）
aclsparseStatus_t aclsparseCcsr2gebsr_bufferSize(
    aclsparseHandle_t handle, aclsparseDirection_t dir, int m, int n,
    const aclsparseMatDescr_t descrA,
    const aclsparseComplex64* csrValA, const int* csrRowPtrA,
    const int* csrColIndA, int rowBlockDim, int colBlockDim,
    size_t* pBufferSizeInBytes);

aclsparseStatus_t aclsparseXcsr2gebsrNnz(
    aclsparseHandle_t handle, aclsparseDirection_t dir, int m, int n,
    const aclsparseMatDescr_t descrA, const int* csrRowPtrA,
    const int* csrColIndA, const aclsparseMatDescr_t descrC,
    int* bsrRowPtrC, int rowBlockDim, int colBlockDim,
    int* nnzTotalDevHostPtr, void* pBuffer);

aclsparseStatus_t aclsparseCcsr2gebsr(
    aclsparseHandle_t handle, aclsparseDirection_t dir, int m, int n,
    const aclsparseMatDescr_t descrA,
    const aclsparseComplex64* csrValA, const int* csrRowPtrA,
    const int* csrColIndA, const aclsparseMatDescr_t descrC,
    aclsparseComplex64* bsrValC, int* bsrRowPtrC, int* bsrColIndC,
    int rowBlockDim, int colBlockDim, void* pBuffer);

// 2. GEBSR -> GEBSC 两阶段接口（注意 bscRowInd 在前、bscColPtr 在后，单一 baseIdx）
aclsparseStatus_t aclsparseCgebsr2gebsc_bufferSize(
    aclsparseHandle_t handle, int mb, int nb, int nnzb,
    const aclsparseComplex64* bsrVal,
    const int* bsrRowPtr, const int* bsrColInd,
    int rowBlockDim, int colBlockDim,
    size_t* pBufferSizeInBytes);

aclsparseStatus_t aclsparseCgebsr2gebsc(
    aclsparseHandle_t handle, int mb, int nb, int nnzb,
    const aclsparseComplex64* bsrVal,
    const int* bsrRowPtr, const int* bsrColInd,
    int rowBlockDim, int colBlockDim,
    aclsparseComplex64* bscVal,
    int* bscRowInd, int* bscColPtr,
    aclsparseAction_t copyValues,
    aclsparseIndexBase_t baseIdx,
    void* pBuffer);

// 3. 稠密复数矩阵非零元统计接口（参数名为 dirA）
aclsparseStatus_t aclsparseCnnz(
    aclsparseHandle_t handle, aclsparseDirection_t dirA,
    int m, int n, const aclsparseMatDescr_t descrA,
    const aclsparseComplex64* A, int lda,
    int* nnzPerRowColumn, int* nnzTotalDevHostPtr);
```

# 需求分析

## 需求描述

使用 Ascend C（`arch35` SIMT 与片上 UB 协同）在 `cann/ops-sparse` 仓库中实现面向 Ascend 950 的 `aclsparseCcsr2gebsr`、`aclsparseCgebsr2gebsc`、`aclsparseCnnz` 算子及配套缓冲查询接口，全流程由真实 NPU 核函数与设备侧 DMA 执行（严禁任何形式的静默主机 CPU 回退），满足结构与数值精确一致、IEEE-754 特殊值按位保真、L2 工作区内存预算与性能基线要求。

## 需求拆解

1. **统一复数 ABI 与符号导出**：在 `include/cann_ops_sparse.h` 中定义 8 字节 `aclsparseComplex64 { float real; float imag; }`（附静态布局断言），声明并导出新增公共 API，更新 `docs/zh/api_list.md` 与算子目录 `README.md`。
2. **精确语义与 IEEE-754 特殊值保真**：
   - `Ccsr2gebsr`：`aclsparseXcsr2gebsrNnz` **仅访问结构数组 `csrRowPtrA`/`csrColIndA`，严禁读取 `csrValA`**；CSR 中存储的显式零元素同样产生 `nnzb` 中的存储块；块内未覆盖坐标填 `+0.0f + 0.0fi`，已覆盖坐标按位原样写入（保留 `-0.0`、`NaN` payload、`±Inf`）；`dir` 仅控制块内元素存储主序（`ROW`/`COLUMN`），非矩阵转置或复数共轭；支持 `baseA`/`baseC` 独立 `0`/`1` 基址与 `nnzTotalDevHostPtr == NULL`。
   - `Cgebsr2gebsc`：完成 CSR↔CSC 式的按列块稳定聚集重排（列内 `bscRowInd` 按块行严格递增；**非**稠密转置、**非**复数共轭、**非**块内转置，块内 `rowBlockDim * colBlockDim` 复数顺序原样保留）；单一 `baseIdx` 同时解释 GEBSR 输入与 GEBSC 输出；`SYMBOLIC` 模式严禁修改 `bscVal` 保护字节；`NUMERIC` 模式按 64-bit 位模式搬运块值。
   - `Cnnz`：`(±0.0, ±0.0)` 判零，其余有限非零、`NaN`、`±Inf` 均计 1；严格忽略 `lda > m` 填充区；空矩阵正长度方向输出逐元素写 0。
3. **健壮的错误契约、空指针边界与流/指针语义**：前置完成空指针、负维度、块尺寸 `<= 0`、非法枚举、矩阵类型非 `GENERAL`、`int32`/`size_t` 乘积溢出、指针模式错配与读写地址重叠校验（明确返回 `ACL_SPARSE_STATUS_INVALID_VALUE` 等公共错误码，禁止静默退回 CPU）；`DEVICE` 标量模式保持绑定流异步执行，`HOST` 模式同步至主机可读。
4. **性能与 L2 工作区预算**：203 例性能套件各必测阶段均满足 `GPU Kernel 中位耗时 / NPU Kernel 中位耗时 >= 0.30`；所有规模显式 workspace 与句柄默认工作区之和设计上界控制在 `<= 112 MiB`（Ascend 950 L2 Cache 容量内），消除运行时隐式设备内存分配。
5. **存量兼容**：保持既有 `Scsr2gebsr`/`Hcsr2gebsr`/`Bhcsr2gebsr`/`Icsr2gebsr`、`Gebsr2gebsc`、`Snnz` 功能与精度零回归。

# 详细设计

## 算子分析

### 数学定义与格式语义

1. **`aclsparseCcsr2gebsr`**：
   设输入 CSR 矩阵 $A \in \mathbb{C}^{m \times n}$，块尺寸 $R = \text{rowBlockDim}, C = \text{colBlockDim}$，则块网格维度为：

   $$
   m_b = \left\lceil \frac{m}{R} \right\rceil, \quad n_b = \left\lceil \frac{n}{C} \right\rceil
   $$

   任一 CSR 存储项 $(r, c, v)$（其中 $0 \le r < m, 0 \le c < n$ 由减去 `baseA` 得到）映射到块坐标 $(b_r, b_c) = (\lfloor r / R \rfloor, \lfloor c / C \rfloor)$ 与块内局部坐标 $(i_r, i_c) = (r \bmod R, c \bmod C)$。块行 $b_r$ 内所有出现过的 $b_c$ 去重升序排列构成 `bsrColIndC`（加上 `baseC`），第 $k$ 个存储块内元素偏移由 `dir` 决定：

   $$
   \text{offset}(k, i_r, i_c) = k \cdot (R \cdot C) + \begin{cases}
   i_r \cdot C + i_c, & \text{dir} = \text{ACL\_SPARSE\_DIRECTION\_ROW} \\
   i_c \cdot R + i_r, & \text{dir} = \text{ACL\_SPARSE\_DIRECTION\_COLUMN}
   \end{cases}
   $$

2. **`aclsparseCgebsr2gebsc`**：
   给定 $m_b \times n_b$ 块稀疏矩阵（共 $\text{nnzb}$ 个存储块，每块含 $W = R \cdot C$ 个 `aclsparseComplex64`，输入输出共用索引基址 `baseIdx`），按列块重排构造 GEBSC 结构：对每个列块 $b_c \in [0, n_b)$，其包含的块行索引按 $b_r$ 严格递增写入 `bscRowInd`（加上 `baseIdx`），列偏移写入 `bscColPtr[0..n_b]`；当 `copyValues == ACL_SPARSE_ACTION_NUMERIC` 时，整块数据原样搬运 $\text{bscVal}[\text{pos} \cdot W : (\text{pos}+1) \cdot W] \leftarrow \text{bsrVal}[k \cdot W : (k+1) \cdot W]$（不改变块内元素相对顺序与数值符号）。

3. **`aclsparseCnnz`**：
   给定列主序稠密复数矩阵 $A$（逻辑维度 $m \times n$，主维步长 $\text{lda} \ge \max(1, m)$），指示函数为：

   $$
   I(r, c) = \mathbb{I}\big[(\text{Re}(A_{r + c \cdot \text{lda}}) \neq 0.0\text{f}) \lor (\text{Im}(A_{r + c \cdot \text{lda}}) \neq 0.0\text{f})\big]
   $$

   当 `dirA == ACL_SPARSE_DIRECTION_ROW` 时输出 $\text{nnzPerRow}[r] = \sum_{c=0}^{n-1} I(r, c)$（长度 $m$）；当 `dirA == ACL_SPARSE_DIRECTION_COLUMN` 时输出 $\text{nnzPerCol}[c] = \sum_{r=0}^{m-1} I(r, c)$（长度 $n$）；总非零元数 $\text{nnzTotal} = \sum_{r=0}^{m-1}\sum_{c=0}^{n-1} I(r, c)$。

### 复数 ABI 定义

在 `include/cann_ops_sparse.h` 中统一定义：

```cpp
typedef struct aclsparseComplex64 {
    float real;
    float imag;
} aclsparseComplex64;
```

结构体大小固定为 8 字节，`real` 偏移 0、`imag` 偏移 4，在 C++ 编译单元附 `static_assert(sizeof(aclsparseComplex64) == 8 && offsetof(aclsparseComplex64, real) == 0 && offsetof(aclsparseComplex64, imag) == 4)`，与 `torch.complex64`、`std::complex<float>` 及 `cuComplex` 二进制完全兼容。

### 支持数据类型与形状

- **数据类型**：`aclsparseComplex64`（新增 5 个 `C*` 接口）；`aclsparseXcsr2gebsrNnz` 为类型无关结构接口，同时服务复数与实数路径。
- **形状范围**：支持 $m = 0$ 或 $n = 0$ 空矩阵、$\text{nnz} = 0$ / $\text{nnzb} = 0$ 零存储项矩阵、$1 \times 1$ 退化块、方形与非方形任意正整数分块（如 $2 \times 3, 3 \times 7, 4 \times 4, 8 \times 4, 16 \times 16$）、不可整除尾块以及 $m, n$ 达 $10^6$ 级的大规模稀疏矩阵（受 `int32` 索引与计数不溢出约束）。

## 算子实现

### 实现方案

三个算子分别落地于 `sparse/csr2gebsr/arch35/`、`sparse/gebsr2gebsc/arch35/` 与 `sparse/nnz/arch35/`，均遵循 Host 前置契约调度 + Ascend C（DAV-3510 SIMT / UB 协同）Kernel 架构，全路径设备侧执行，无任何 CPU 回退分支。

#### 3.2.1 Host 侧设计

1. **按接口解耦的前置契约与合法空指针边界校验**：
   - 公共校验：`handle != nullptr` 且内部签名合法（`kAclSparseHandleSignature`）；采用 `int64_t` / `__int128` 先验检查索引与字节乘积上界（如 `mb + 1 <= INT32_MAX`、`nb + 1 <= INT32_MAX`、`nnzb * R * C * 8` 不溢出、`int64_t(lda) * n * 8` 不溢出、`m * n` 计数上界，以及工作区字节数不超出对标 `int` 查询上界 `INT32_MAX`），在截断前返回 `ACL_SPARSE_STATUS_INVALID_VALUE`；校验输入与输出/workspace 无非法地址重叠。
   - **各接口枚举与空指针边界表**：

     | 接口组 | 枚举/描述符校验 | 合法空指针（`nullptr`）边界规则 |
     | --- | --- | --- |
     | `Ccsr2gebsr_bufferSize` / `Xcsr2gebsrNnz` / `Ccsr2gebsr` | `dir` 仅限 `ROW`/`COLUMN`；`descrA`/`descrC` 非空且类型为 `GENERAL`、基址为 `ZERO`/`ONE`；`m, n >= 0`，`rowBlockDim, colBlockDim > 0` | `m == 0` 时允许 `csrRowPtrA`/`csrColIndA`/`csrValA`/`bsrColIndC`/`bsrValC`/`pBuffer` 为空（若 `bsrRowPtrC` 非空仍写 `bsrRowPtrC[0] = baseC`）；`m > 0` 且 `nnz == 0`（或 `n == 0`）时 `csrRowPtrA`（长 `m+1`）与 `bsrRowPtrC`（长 `mb+1`）必须非空，允许 `csrColIndA`/`csrValA`/`bsrColIndC`/`bsrValC` 为空；`Xcsr2gebsrNnz` **不访问 `csrValA`** 且允许 `nnzTotalDevHostPtr == nullptr` |
     | `Cgebsr2gebsc_bufferSize` / `Cgebsr2gebsc` | `copyValues` 仅限 `SYMBOLIC`/`NUMERIC`；`baseIdx` 仅限 `ZERO`/`ONE`；`mb, nb, nnzb >= 0`，`rowBlockDim, colBlockDim > 0` | `bufferSize == 0` 时允许 `pBuffer == nullptr`；`mb == 0` 时允许 `bsrRowPtr` 为空（`nb >= 0` 时 `bscColPtr` 仍需非空并写满 `nb+1` 个 `baseIdx`）；`nnzb == 0` 时允许 `bsrColInd`/`bsrVal`/`bscRowInd`/`bscVal` 为空；`copyValues == SYMBOLIC` 时允许 `bsrVal`/`bscVal` 为空，非空时亦严禁写入 `bscVal` |
     | `Cnnz` | `dirA` 仅限 `ROW`/`COLUMN`；`descrA` 非空且类型为 `GENERAL`、基址为 `ZERO`/`ONE`；`m, n >= 0`，`lda >= max(1, m)` | `nnzTotalDevHostPtr` 必须非空且内存空间与 `pointerMode` 一致；`m == 0 || n == 0` 时允许 `A == nullptr`；当所选方向输出长度 `len = (dirA == ROW ? m : n) == 0` 时允许 `nnzPerRowColumn == nullptr`，当 `len > 0` 时 `nnzPerRowColumn` 必须非空（即使另一维为 0 亦逐元素清零） |

2. **L2 友好的 Workspace 设计公式与理论上界推导（待 950PR 真机实测核验）**：
   - **`Ccsr2gebsr`（含 `Xcsr2gebsrNnz`）**：移除 `mb * nb` 全局 `marker` 表。当 `m == 0` 时 `bufferSize = 0`；当 `m > 0` 时：
     - 若 `rowBlockDim <= 64`（常规多路游标路径）：workspace 布局为 `[nnzBlocksPerRow(mb) | nnzbDev(1) | segSum(aivCoreNum)]`，公式为 `alignUp((mb + 1 + aivCoreNum) * 4, 128)` 字节。最坏验收规模 `m = n = 1,048,576, block = 1×1`（按 56 AIV 推导）理论显式工作区为 `4,194,560 B`（约 `4.00 MiB`），`block = 4×4` 时为 `1,048,832 B`（约 `1.00 MiB`）。
     - 若 `rowBlockDim > 64`（超宽块行分窗路径）：额外附加每活跃线程固定窗口位图（每核 256 线程 × 512 B = 128 KiB/核，56 核理论附加 `7.00 MiB`），理论显式上界 `< 12 MiB`。
   - **`Cgebsr2gebsc`**：当 `mb == 0 || nb == 0 || nnzb == 0` 时 `bufferSize = 0`；否则动态约束直方图核数 `histBlocks = min({aivCoreNum, mb, max(1, kMaxHistInts / (nb + 1))})`（取 `kMaxHistInts = 16,777,216`），workspace 公式为 `(2 + histBlocks) * (nb + 1) * 4` 字节。在 `P-003`（`nb = 131071, histBlocks = 56`）下理论值为 `30,408,704 B`（`29.00 MiB`），在内存专项 `mb = nb = 262,144` 下理论值为 `60,817,640 B`（`58.00 MiB`），任意合法规模理论上界不超过 `66 MiB`（且远小于 `INT32_MAX`）。
   - **`Cnnz`**：无外部 `pBuffer` 参数。`DEVICE` 模式下直接向 `nnzTotalDevHostPtr` 写出（`0 B` 临时分配）；`HOST` 模式下复用 `aclsparseContext` 预分配 `4 MiB` 默认工作区的首 64 字节槽位暂存设备侧总计数，异步 D2H 后在绑定流同步，实现执行期零 `aclrtMalloc`/`aclrtFree`。
   - 计入句柄 `4 MiB` 默认工作区后，三算子理论工作区峰值均低于任务书 `112 MiB` L2 工作区预算，将在 950PR 真机通过 `ACL_DEV_ATTR_L2_CACHE_SIZE` 查询与内存分配追踪逐项核实。
3. **分核策略与流语义**：
   - 缓存硬件 `ACL_DEV_ATTR_VECTOR_CORE_NUM`（Ascend 950 为 56 AIV），按有效块行数或行列工作量自适应缩放 `useBlocks`，小规模避免多核 `SyncAll` 同步开销，大规模铺满全部 AIV 核。
   - 所有 Kernel 与异步内存操作均提交至 `handle->stream`；仅在 `HOST` 标量输出模式下对 `handle->stream` 同步以保证返回即主机可读，`DEVICE` 模式及无主机标量回传接口保持流上异步。

#### 3.2.2 Kernel 侧设计

1. **`Ccsr2gebsr`：零全局 Marker 的行游标归并与无二分直写 Kernel**
   - **Nnz Kernel（`csr2gebsr_nnz_kernel`，严格只读 `csrRowPtrA` 与 `csrColIndA`，绝不触碰 `csrValA`）**：
     - **`rowBlockDim == 1` 特化快路径**：当 `colBlockDim == 1` 时每块行存储块数直接等于 `csrRowPtrA[r+1] - csrRowPtrA[r]`，$O(1)$ 计算无需扫描列索引；当 `colBlockDim > 1` 时单行线性扫描比较相邻 `cb = (col - baseA) / colBlockDim` 去重计数。
     - **`2 <= rowBlockDim <= 64` 多路有序游标归并路径**：利用合法 CSR 每行 `csrColIndA` 严格递增的性质，块行 `br` 内 `R_eff` 行的块列号各自单调非递减。每线程在寄存器/片上缓冲维护 `cur[0..R_eff-1]` 与 `end[0..R_eff-1]`，循环求未耗尽行的最小块列 `minCb`，一次性推进所有等于 `minCb` 的行游标并令 `cnt++`，复杂度 $O(\text{nnz}_A \cdot R)$。
     - **`rowBlockDim > 64` 列块分窗路径**：按固定窗口宽度 `W = 4096`（位图 512 B）分段扫描列块区间 `[winBase, winBase + W)`，消除对 `nb` 线性全局内存的依赖。
   - **融合前缀和 Kernel（`csr2gebsr_prefixsum_fused_kernel`）**：`mb <= 256` 走单核前缀和；`mb > 256` 走单次 Launch 三阶段 `SyncAll` 融合前缀和，写出 `bsrRowPtrC[0..mb]` 与 `nnzbDev`（当 `nnzTotalDevHostPtr == nullptr` 时跳过总数拷贝，`bsrRowPtrC` 完整有效）。
   - **Convert Kernel（`csr2gebsr_convert_kernel`）**：
     - 先将本核负责块行输出区间对应的 `bsrValC` 按 64-bit 零值批量清零，填充所有块内未覆盖槽位为 `+0.0f + 0.0fi`。
     - 随后复用与 Nnz 同构的多路有序游标扫描：每识别出一个唯一块列 `minCb`（对应输出块序号 `outBlockIdx`），写出 `bsrColIndC[outBlockIdx] = minCb + baseC`，并在推进等于 `minCb` 的游标时直接按 `dir` 计算块内槽位，以 `uint64_t` 原位搬运 `csrValA[idx]` 至 `bsrValC`（无二分查找开销，按位保留 `-0.0`、`NaN`、`±Inf`）。

2. **`Cgebsr2gebsc`：确定性 Stripe 计数重排与 Warp 向量化 64-bit 块搬运 Kernel**
   - **Stage 1（`Histogram`）**：将块行区间 `[0, mb)` 均分给 `histBlocks` 个核，每核 256 线程在独立 `localHist[coreId]` 上统计各列块出现频次。
   - **Stage 2 & 3（`ColScan` + `CoreOffset`）**：汇总各核直方图求列前缀和写入 `bscColPtr[0..nb]`（加 `baseIdx`），并回填每个核在每列块的独立写入起始游标 `localHist[coreId][c]`。
   - **Stage 4（`Deterministic Warp Scatter`）**：
     - 每个块行分条（stripe）由 **1 个 Warp（32 线程）** 协作处理：按块行 `r` 递增扫描本分条内的每个块 `k`，由 lane 0 计算目标槽位 `pos = localCursor[col]++` 并写出 `bscRowInd[pos] = r + baseIdx`（确保同一列块内行块号严格递增），广播 `pos` 后：
       - 若 `copyValues == ACL_SPARSE_ACTION_SYMBOLIC`：跳过数值写入，`bscVal` 零触碰；
       - 若 `copyValues == ACL_SPARSE_ACTION_NUMERIC`：整 Warp 32 个 lane 按 `uint64_t`（8 字节复数）步进并行原样搬运块内 `W = rowBlockDim * colBlockDim` 个元素。

3. **`aclsparseCnnz`：双方向自适应合并访存与零分配归约 Kernel**
   - **空矩阵快速路径（`m == 0 || n == 0`）**：总计数置 `0`；若 `totalUnits = (dirA == ROW ? m : n) > 0`，调用 `aclrtMemsetAsync` 将 `nnzPerRowColumn[0..totalUnits-1]` 置 `0`。
   - **COLUMN 方向 Kernel**：列内元素地址连续（步长 8 B）。每 Warp（32 线程）协作处理一列（列数较少且 `m` 较大时启用多 Warp 分段归约），以 64-bit 对齐读取复数并判定 `(real != 0.0f) || (imag != 0.0f)`，Warp 内蝴蝶归约写出 `nnzPerCol[c]`，核内二次归约后单次原子累加至设备总计数槽位。
   - **ROW 方向 Kernel**：采用 **2D 线程块分块合并计数（Tile Coalesced Row Count）**，线程块沿列分批加载连续行段 `[rowBase, rowBase + TileM)` × `TileN` 列，使全局内存读取在 `r` 维保持连续合并访存，在片上完成行向累加后写出 `nnzPerRow[r]` 并汇总总数。

```mermaid
flowchart TD
    subgraph G1["1. aclsparseCcsr2gebsr 三阶段流水"]
        A1["aclsparseCcsr2gebsr_bufferSize<br/>O(1) 查询: O(mb + aivCores)"] --> A2["aclsparseXcsr2gebsrNnz (不读 csrValA)<br/>R路有序游标去重计数 -> 融合前缀和 -> bsrRowPtrC & 三态 nnzb"]
        A2 --> A3["aclsparseCcsr2gebsr<br/>输出块清零(+0.0) + 游标同步按 dir 64-bit 原位填块"]
    end
    subgraph G2["2. aclsparseCgebsr2gebsc 两阶段流水 (块列重排, 非转置/共轭)"]
        B1["aclsparseCgebsr2gebsc_bufferSize<br/>自适应 histBlocks 约束工作区"] --> B2["Histogram -> ColScan(bscColPtr) -> CoreOffset"]
        B2 --> B3["Warp 协作稳定 Scatter (单一 baseIdx):<br/>SYMBOLIC 仅写索引 / NUMERIC 64-bit 原样搬块"]
    end
    subgraph G3["3. aclsparseCnnz 单阶段流水"]
        C1["Host 溢出/别名校验 & 空矩阵正方向清零"] --> C2{"dirA 方向"}
        C2 -- "COLUMN" --> C3["Warp 连续合并访存 + 蝴蝶归约"]
        C2 -- "ROW" --> C4["2D Tile 行段合并读取 + 片上行向归约"]
        C3 & C4 --> C5["DEVICE 直接异步写出 / HOST 借默认工作区流同步回传"]
    end
```

## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Ascend 950PR / 950DT（`arch35` / DAV-3510） | √ |

## 算子约束限制

- `aclsparseCcsr2gebsr*` 的 `descrA`、`descrC` 与 `aclsparseCnnz` 的 `descrA` 均仅支持 `ACL_SPARSE_MATRIX_TYPE_GENERAL`，索引基址均支持 `ACL_SPARSE_INDEX_BASE_ZERO` 与 `ACL_SPARSE_INDEX_BASE_ONE`；`aclsparseCgebsr2gebsc` 由单一参数 `baseIdx`（`ZERO` 或 `ONE`）同时解释 GEBSR 输入与 GEBSC 输出索引基址。
- `Ccsr2gebsr` 要求输入 CSR 结构合法（`csrRowPtrA` 单调非递减、每行 `csrColIndA` 严格递增且位于 `[baseA, baseA + n)`）；`Cgebsr2gebsc` 要求输入 GEBSR 每块行内块列索引递增且位于 `[baseIdx, baseIdx + nb)`。
- `Cnnz` 要求稠密矩阵按列主序存储且 `lda >= max(1, m)`，总非零元数不超过 `INT32_MAX`。
- 输入缓冲区、输出缓冲区与外部 `pBuffer` 之间不允许非法地址重叠；全路径严禁静默退回主机 CPU 执行。

# 可维可测分析

## 精度标准/性能标准/内存标准

| 验收维度 | 验收标准描述 | 标准来源 |
| --- | --- | --- |
| 精度标准 | 三个算子通过官方 ATK 独立完成固定集 `accuracy_fixed_200.json`（200 例）与现场随机集 `accuracy.yaml`（800 例）。格式转换与整数计数全部采用**精确比较**：索引/行指针/列指针/计数逐元素完全一致；有限复数值实部与虚部按位精确一致；`NaN` 核对实虚部位置，`±Inf` 核对位置与正负号；未覆盖块内槽位数值为零；`SYMBOLIC` 模式 `bscVal` 哨兵字节逐字节不变；非法参数用例精确返回 `ACL_SPARSE_STATUS_INVALID_VALUE` | 任务书 §3.2 |
| 性能标准 | 三个算子各自完成 203 例官方性能集（预热 `>= 10` 次，采样 `>= 30` 次取中位数，单次调用内关联 device kernel 求和），逐例逐必测阶段（`ccsr2gebsr`: `nnz`/`convert`/`combined`；`cgebsr2gebsc`: `symbolic`/`numeric`；`cnnz`: 对应方向及 `P-003` 双方向，其中 **`aclsparseCnnz` 性能验收固定使用 `ACL_SPARSE_POINTER_MODE_DEVICE`** 以排除 Host 标量同步干扰）满足 `GPU Kernel 中位耗时 / NPU Kernel 中位耗时 >= 0.30`（`ccsr2gebsr` 中 7 条 `1×1` 分块 GPU 免 kernel 用例按规则标为 `not_evaluated`） | 任务书 §3.3 |
| 内存标准 | 满足所有规模额外设备内存峰值 `<= max(16 MiB, 1.5 × GPU 额外峰值)`；`> 500 MiB` 大规模走 **L2 工作区分支**：三个算子显式 workspace 与句柄默认工作区之和设计上界 `<= 112 MiB`（且不大于真机 `ACL_DEV_ATTR_L2_CACHE_SIZE`），在 950PR 真机提交工作区公式、上界核对与 100 轮重复创建/执行/释放回收验证 | 任务书 §3.4 |

## 兼容性分析

1. **新增符号与头文件兼容**：`aclsparseComplex64` 及 5 个新增 C 接口为纯增量声明与导出，不改变任何既有结构体大小、枚举值或已有函数签名。
2. **共享 `aclsparseXcsr2gebsrNnz` 与实数 `csr2gebsr` 兼容**：
   - 将内部算法由 `mb * nb` 全局 `marker` 升级为多路有序行游标归并后，`aclsparseScsr2gebsr` / `Hcsr2gebsr` / `Bhcsr2gebsr` / `Icsr2gebsr` 的输出结果保持 100% 精确一致，且同步受益于 workspace 缩减与大矩阵（`mb * nb > INT32_MAX`）支持。
   - 按 cuSPARSE `cusparseXcsr2gebsrNnz` 标准放开 `nnzTotalDevHostPtr == nullptr`（仅跳过总数写出，保留 `bsrRowPtrC` 完整前缀和），同步更新 `csr2gebsr_test.cpp` 中针对旧版内部 workspace 公式与空指针拦截的白盒断言，确保既有实数功能与异常单测全量通过。
3. **`gebsr2gebsc` 与 `nnz` 兼容**：`aclsparseCgebsr2gebsc` 与既有泛型接口 `aclsparseGebsr2gebsc` 入口独立、共享底层增强后的多核直方图与 Warp 搬运核函数；`aclsparseCnnz` 与 `aclsparseSnnz` 入口独立，既有单测零破坏。

## 测试与验收用例设计

1. **C++ GTest 单元测试（`test/csr2gebsr/`、`test/gebsr2gebsc/`、`test/nnz/`）**：
   - 覆盖 `aclsparseComplex64` 8 字节布局静态断言、空矩阵（`m=0`/`n=0`/`mb=0`/`nb=0`/`nnz=0`）、`1×1` 退化块、非整除尾块、`ROW`/`COLUMN` 方向、`0`/`1` 基址、`HOST`/`DEVICE`/`NULL` 指针模式、`Xcsr2gebsrNnz` 不读 `csrValA` 验证、`SYMBOLIC` 保护字节不变性、`lda > m` 脏填充隔离、显式零与 `(±0.0, NaN, ±Inf)` 特殊值以及全部非法参数/溢出/重叠负向用例。
2. **官方 ATK 精度与随附 `test_cases/` 套件验收**：
   - 基于 `ctypes` 直接封装 `libops_sparse.so` 真实公共 C ABI 实现 `DECEMBER_NPU_ADAPTER`，配合官方 ATK 工具与任务书随附 `test_cases/acceptance_common/evaluate.py` 完成三算子 `200 + 800` 精度验收、203 例双源（Event + `msprof`）性能采集、L2 工作区上界核验与 100 轮生命周期回收验证。
