# aclsparseCcsr2gebsr、aclsparseCgebsr2gebsc、aclsparseCnnz 算子设计文档（Ascend 950）

---

## 1. 需求背景（required）

### 1.1 需求来源

本设计文档面向 CANN 2026 年 12 月社区任务 **「aclsparseCcsr2gebsr、aclsparseCgebsr2gebsc、aclsparseCnnz 算子开发（950）」**，目标代码仓为 [`cann/ops-sparse`](https://gitcode.com/cann/ops-sparse)，目标硬件架构为昇腾 950 系列（Ascend 950PR / 950DT，`arch35` / `dav-3510`），功能、精度、性能与内存正式验收均在 Ascend 950PR 平台完成。

### 1.2 背景介绍与应用价值

在科学计算、稀疏线性代数、图计算与结构化稀疏神经网络推理/训练中，稀疏格式转换与非零统计是上游存储分配、重排与块稀疏计算（如 BSR/GEBSR SpMV、SpMM）的基础能力：

- **`aclsparseCcsr2gebsr`**（对标 `cusparseCcsr2gebsr_bufferSize` / `cusparseXcsr2gebsrNnz` / `cusparseCcsr2gebsr`）：将 `complex64` 的 `m×n` 通用 CSR 矩阵转换为矩形块维度 `rowBlockDim × colBlockDim` 的通用块行压缩格式（GEBSR），并将尾部不足完整块的行/列按 complex64 零填充；严格区分工作区查询、块结构统计（`nnz`）与数值转换三个阶段。
- **`aclsparseCgebsr2gebsc`**（对标 `cusparseCgebsr2gebsc_bufferSize` / `cusparseCgebsr2gebsc`）：将 `mb×nb` 块网格（含 `nnzb` 个 `rowBlockDim × colBlockDim` 复数块）从 GEBSR 转换为按块列压缩的 GEBSC 格式，保持块内行列尺寸与字节排布原样不变，支持 `ACL_SPARSE_ACTION_SYMBOLIC`（仅结构、严格保护 `bscVal` 不被写入）和 `ACL_SPARSE_ACTION_NUMERIC`（结构+块值搬运）两种模式。
- **`aclsparseCnnz`**（对标 `cusparseCnnz`）：统计列主序 `m×n` 稠密 `complex64` 矩阵（列跨度 `lda >= max(1, m)`，逻辑元素地址 `A[j * lda + i]`）的逐行（`ROW`）或逐列（`COLUMN`）非零计数及总非零数，严格忽略 `m <= i < lda` 填充区，按 IEEE 复数判零规则 `(real != 0) || (imag != 0)` 统计（`±0` 计为零，任意分量 `NaN`/`±Inf` 均计为非零）。

### 1.3 `cann/ops-sparse` 现有实现现状与关键差距分析

经调研 `cann/ops-sparse` 当前 `master` 分支源码，三个算子目录已存在部分实数/通用骨架，但距离本任务 950 `complex64` 验收要求存在关键缺失与性能/内存瓶颈：

| 模块 | 仓内现有实现路径 | 现有能力 | 本任务需补齐与重构的关键点 |
|---|---|---|---|
| 公共头/复数 ABI | `include/cann_ops_sparse.h` | 仅有 `aclsparseComplex { float x, y; }` | 按任务书统一定义 8 字节 `aclsparseComplex64 { float real; float imag; }` 及静态布局断言，保持与 `aclsparseComplex` 二进制兼容且零回归；新增三个算子的 `complex64` 公共 C API 声明。 |
| CSR→GEBSR | `sparse/csr2gebsr/arch35/` | 仅有 `S/H/Bh/I` 四个实数/整型版本；采用 `O(mb*nb)` 稠密 marker 工作区，且 `col / colBlockDim` 使用 `float invColBlockDim` 近似除法；`aclsparseXcsr2gebsrNnz` 拒绝 `nnzTotalDevHostPtr == nullptr` | 1) 新增 `aclsparseCcsr2gebsr_bufferSize` / `aclsparseCcsr2gebsr`，复用 `aclsparseXcsr2gebsrNnz` 并支持 `nnzTotalDevHostPtr == nullptr`；<br>2) **彻底消除 `O(mb*nb)` marker 工作区**（`P-003` 原需 1.64 GiB，`MEM-001` 原需 274 GiB 直接溢出），改用基于有序 CSR 行的 **K-路归并（K-way Merge）** 与精准整数魔数除法，将工作区降至 `O(mb)` 级别（远低于 112 MiB L2）；<br>3) 融合单 kernel 执行与全 64-bit（`uint64_t`）位精确块值搬运，消除 `O(mb*nb)` 扫描与二分查找瓶颈。 |
| GEBSR→GEBSC | `sparse/gebsr2gebsc/arch35/` | 仅有泛化接口 `aclsparseGebsr2gebsc*`（不支持 `ACL_COMPLEX64`）；启动 5 次独立 kernel 且 Scatter 阶段仅单线程/核逐字节拷贝；`nnzb==0, base==1` 使用同步 H2D 拷贝 | 1) 新增对标 cuSPARSE 的强类型公共接口 `aclsparseCgebsr2gebsc_bufferSize` / `aclsparseCgebsr2gebsc`，并在通用入口补充 `ACL_COMPLEX64` 复用支持；<br>2) 重构为**全并行稳定基数/分桶转置 + 融合 kernel + 全线程并行 64-bit 向量化块值搬运**，彻底消除单线程逐字节 Scatter 与大 `nb` 下的 `O(nb * stripeCount)` 瓶颈，工作区严格受限于 `O(nnzb)`（远低于 112 MiB L2）；<br>3) `nnzb==0` 全异步按 `stream` 填充 `bscColPtr`，支持全部 `baseIdx ∈ {0, 1}`。 |
| Dense NNZ | `sparse/nnz/arch35/` | 仅有 `aclsparseSnnz`（FP32）；`m==0 || n==0` 时未对非空方向输出 `nnzPerRowColumn` 清零；线程块仅 64 线程且缺乏 2D 并行切分 | 1) 新增 `aclsparseCnnz` 及 `complex64` 位精确判零 kernel；<br>2) 修复空维度（`m=0,n>0` 或 `m>0,n=0`）下有效输出方向逐元素写零与 `HOST` 指针模式同步读回语义；<br>3) 采用 256+ 线程块、64-bit/128-bit 对齐合并访存及小维度 2D 并行归约，确保 `ROW`/`COLUMN` 及窄长矩阵全场景逼近 HBM 带宽峰值。 |

---

## 2. 需求分析（required）

### 2.1 需求拆解与支持矩阵

| 维度 | `aclsparseCcsr2gebsr` | `aclsparseCgebsr2gebsc` | `aclsparseCnnz` |
|---|---|---|---|
| 数据类型 | `aclsparseComplex64` (`complex64`, 8B) | `aclsparseComplex64` (`complex64`, 8B) | `aclsparseComplex64` (`complex64`, 8B) |
| 索引类型 | `int32` | `int32` | `int32` |
| 索引基数 | `descrA`/`descrC` 各自独立 `0`/`1`（全部 4 种组合） | 单一 `baseIdx ∈ {0, 1}` 统一作用于输入与输出 | `descrA` 支持 `GENERAL` 且 `base ∈ {0, 1}` |
| 方向 / 动作 | `dir ∈ {ROW, COLUMN}`（仅控制块内主序） | `copyValues ∈ {SYMBOLIC, NUMERIC}`（保持块内布局不转置） | `dirA ∈ {ROW, COLUMN}`（物理输入恒为列主序 `j*lda+i`） |
| 指针模式 | `nnzTotalDevHostPtr` 支持 `HOST`、`DEVICE` 及 `NULL` | N/A（`pBufferSizeInBytes` 为 host `size_t*`） | `nnzTotalDevHostPtr` 支持 `HOST`（同步可读）与 `DEVICE`（异步按流） |
| 尺寸与边界 | `m>=0, n>=0, R>=1, C>=1`，支持非方阵、矩形块、非整除尾块补零、空矩阵、空行、显式零保留 | `mb>=0, nb>=0, nnzb>=0, R>=1, C>=1`，支持空行/空列、`nnzb=0`、全零块保留、`SYMBOLIC` 保护 `bscVal` | `m>=0, n>=0, lda>=max(1,m)`，忽略 `[m, lda)` 填充区，`m=0`/`n=0` 正确写零，拒绝 `int32` 溢出 |
| 特殊值语义 | `+0/-0/NaN/±Inf` 均保留在块结构中且按原始位精确搬运；填充零为数值零 | 全零块/显式零/`NaN`/`±Inf` 均保留并逐位原样搬运 | IEEE 复数判零：`(real != 0) \|\| (imag != 0)`，`±0` 为零，任一分量 `NaN`/`±Inf` 为非零 |
| 异步与流 | 全流程服从 `handle` 绑定设备与 `stream`，零静默 CPU 回退 | 全流程服从 `handle` 绑定设备与 `stream`，零静默 CPU 回退 | 服从 `handle` 绑定设备与 `stream`（HOST 模式同步至可读），零静默 CPU 回退 |
| 强泛化性约束 | 严禁针对固定样例、固定 shape、固定块大小或随机种子特化硬编码，对任意合法维度与稀疏分布通用生效 | 同左 | 同左 |

### 2.2 验收指标门槛

1. **功能与精度**：
   - 使用官方最新 ATK 工具链在 Ascend 950PR 上对比独立 CPU Golden：三算子各自 **Fixed-200（200 条）+ Random-800（800 条）** 100% 通过（普通用例、特殊值用例、非法参数拒绝用例分项统计均 100% PASS），覆盖各算子 3 个代表性 ACC 用例。
   - 结构索引、整数计数精确一致；搬运的有限 `complex64` 实/虚部逐位一致、`NaN` 位置一致、`±Inf` 位置与符号一致；只读输入及填充/哨兵保护区调用前后逐位不变。
2. **性能**：
   - 三算子各自 203 条冻结性能清单（`official_performance.json`，预热 `>= 10` 次、正式采样 `>= 30` 次取中位数，单次调用内所有设备 Kernel 耗时求和）：所有可评估用例及阶段逐项满足 **GPU Kernel 中位耗时 / NPU Kernel 中位耗时 ≥ 0.3**（目标实现留足余量，争取 `>= 0.5–1.5x`）。
   - `aclsparseCcsr2gebsr` 分测 `nnz`、`convert`、`combined`（跳过 1×1 块无 Kernel 的 7 例与 GPU 对齐）；`aclsparseCgebsr2gebsc` 分测 `symbolic`、`numeric`；`aclsparseCnnz` 固定 `DEVICE` 总数模式，P-003 分测 `count_row`/`count_column`。
3. **内存**：
   - 全规模 NPU 额外峰值不超过 `max(16 MiB, 1.5 × GPU 额外峰值)`；
   - 物理 I/O 严格超过 `500 MiB (524,288,000 B)` 的专项满足总峰值不超过 GPU 的 `1.5` 倍，且工作区路线严格控制在 `min(112 MiB, ACL_DEV_ATTR_L2_CACHE_SIZE)` 以内，并提交工作区公式、最大规模上界、设备 L2 容量查询原值及 100 轮创建/执行/释放零泄漏验证。

---

## 3. 详细设计（required）

### 3.1 公共 C ABI 与复数类型设计

在 `include/cann_ops_sparse.h` 中统一定义复数 ABI 并提供 C/C++ 静态布局断言，复用现有 `aclsparseHandle_t`、`aclsparseMatDescr_t`、`aclsparseDirection_t`、`aclsparseAction_t`、`aclsparseIndexBase_t`、`aclsparseStatus_t`：

```c
typedef struct aclsparseComplex64 {
    float real;
    float imag;
} aclsparseComplex64;

#if defined(__cplusplus)
static_assert(sizeof(aclsparseComplex64) == 8, "aclsparseComplex64 must be 8 bytes");
static_assert(alignof(aclsparseComplex64) == 4, "aclsparseComplex64 must be 4-byte aligned");
static_assert(offsetof(aclsparseComplex64, real) == 0, "real offset must be 0");
static_assert(offsetof(aclsparseComplex64, imag) == 4, "imag offset must be 4");
#endif
```

同时保留既有 `aclsparseComplex` / `aclsparseComplex_t` 不变，确保 `cgtsv2`、`spmv` 等现有调用者 100% 零回归。新增与复用的公共接口如下：

1. **`aclsparseCcsr2gebsr` 三步法接口**（`sparse/csr2gebsr/arch35/`）：
   - `aclsparseCcsr2gebsr_bufferSize(handle, dir, m, n, descrA, csrValA, csrRowPtrA, csrColIndA, rowBlockDim, colBlockDim, pBufferSizeInBytes)`
   - `aclsparseXcsr2gebsrNnz(handle, dir, m, n, descrA, csrRowPtrA, csrColIndA, descrC, bsrRowPtrC, rowBlockDim, colBlockDim, nnzTotalDevHostPtr, pBuffer)`（复用并扩展兼容 `nnzTotalDevHostPtr == nullptr` 及无 `O(mb*nb)` 限制）
   - `aclsparseCcsr2gebsr(handle, dir, m, n, descrA, csrValA, csrRowPtrA, csrColIndA, descrC, bsrValC, bsrRowPtrC, bsrColIndC, rowBlockDim, colBlockDim, pBuffer)`
2. **`aclsparseCgebsr2gebsc` 两步法接口**（`sparse/gebsr2gebsc/arch35/`）：
   - `aclsparseCgebsr2gebsc_bufferSize(handle, mb, nb, nnzb, bsrVal, bsrRowPtr, bsrColInd, rowBlockDim, colBlockDim, pBufferSizeInBytes)`
   - `aclsparseCgebsr2gebsc(handle, mb, nb, nnzb, bsrVal, bsrRowPtr, bsrColInd, rowBlockDim, colBlockDim, bscVal, bscRowInd, bscColPtr, copyValues, baseIdx, pBuffer)`
   - 同步为已有 `aclsparseGebsr2gebsc*` 增加 `ACL_COMPLEX64` 支持以保持内部实现单点复用。
3. **`aclsparseCnnz` 接口**（`sparse/nnz/arch35/`）：
   - `aclsparseCnnz(handle, dirA, m, n, descrA, A, lda, nnzPerRowColumn, nnzTotalDevHostPtr)`

### 3.2 代码目录与模块分工

严格遵循 `cann/ops-sparse` 的 `arch35` 多架构并存规范，不新建重复目录：

```text
include/cann_ops_sparse.h                  # aclsparseComplex64 布局断言与三算子 C API 声明
sparse/csr2gebsr/arch35/
  ├── csr2gebsr.h                          # 内部辅助与常量
  ├── csr2gebsr_tiling_data.h              # 精确魔数除法与 K-way 归并 TilingData
  ├── csr2gebsr_host.cpp                   # 参数/溢出校验、工作区计算、核函数调度（兼容 S/H/Bh/I/C）
  ├── csr2gebsr_kernel.h                   # Kernel 声明
  └── csr2gebsr_kernel.cpp                 # 融合 Nnz+PrefixSum 与 K-way Merge Convert 核函数
sparse/gebsr2gebsc/arch35/
  ├── gebsr2gebsc_tiling_data.h            # 并行基数转置与向量化块拷贝 TilingData
  ├── gebsr2gebsc_host.cpp                 # 参数/溢出校验、工作区计算、Cgebsr2gebsc 与 Gebsr2gebsc 统一调度
  ├── gebsr2gebsc_kernel.h                 # Kernel 声明
  └── gebsr2gebsc_kernel.cpp               # 融合并行基数转置（Symbolic）+ 全并行 64-bit 块搬运（Numeric）核函数
sparse/nnz/arch35/
  ├── nnz_tiling_data.h                    # 1D/2D 自适应切分 TilingData
  ├── nnz_host.cpp                         # Snnz/Cnnz 参数/溢出校验、空矩阵处理、HOST/DEVICE 指针模式调度
  ├── nnz_kernel.h                         # Kernel 声明
  └── nnz_kernel.cpp                       # 位精确复数判零、64-bit 合并访存与 2D 归约核函数
test/csr2gebsr/arch35/                     # C++ GTest（含精度、边界、特殊值、负向校验、复数专项）
test/gebsr2gebsc/arch35/                   # C++ GTest
test/nnz/arch35/                           # C++ GTest
```

此外，提供面向官方验收工程的原生 Python/Torch 适配层模块（通过 `DECEMBER_NPU_ADAPTER` 挂载），直接经 `ctypes` / C++ 绑定调用编译产出的 `libops_sparse.so` 公共 C 接口，并绑定当前 `torch_npu.npu.current_stream()`，实现与 GPU `cuSPARSE` 完全一致的测量范围。

### 3.3 算法与核函数详细设计（Ascend 950 / `arch35` SIMD+SIMT 混合架构）

#### 3.3.1 `aclsparseCcsr2gebsr`：无稠密 Marker 的融合 K-路归并架构

**核心痛点与设计原则**：
原仓 `csr2gebsr` 分配 `mb * nb * 4B` 稠密 marker，在 `P-003`（`mb=43691, nb=9363`）需 1.64 GiB、在 `MEM-001`（`mb=262144, nb=262144`）需 274 GiB；同时 Convert 阶段遍历 `0..nb-1` 并执行二分查找，导致大 `nb` 稀疏矩阵性能崩塌。利用输入 CSR **每行列索引严格递增** 的通用性质，每行元素的块列号 `cb = col / colBlockDim` 天然单调非递减，因此每个块行 `br`（覆盖至多 `R = rowBlockDim` 条 CSR 行）的非空块列发现与值映射本质上是 **`numR`-路有序序列的流式归并去重（K-way Streaming Merge）**：

1. **精确无误差整数块列除法（消除浮点精度缺陷）**：
   - Host 侧为任意 `colBlockDim >= 1` 预计算无符号 32 位精确魔数 `(mul, shift)`（Barrett/Granlund-Montgomery 常数），Kernel 内仅用单次 64 位整数乘法与右移计算 `cb = (uint32_t)((((uint64_t)col * mul) >> 32) >> shift)`（或 `colBlockDim` 为 2 的幂时直接移位），对全部 `0 <= col <= INT32_MAX` 100% 精确，彻底修复原 `float invColBlockDim` 的截断错误且避免硬件整数除法高延迟。
2. **工作区计算与 L2 上界保证**：
   - 当 `rowBlockDim <= 32`（覆盖常规与矩形块尺寸）时，K-路归并游标 `cur[32] / end[32]` 全部驻留线程私有寄存器/栈空间，无需任何 marker 缓冲。工作区仅需存储：
     - `nnzBlocksPerRow[mb]`（`4 * mb` 字节）
     - `nnzbDev[1]`（`4` 字节，按 64B 对齐）
     - `segSum[aivCoreNum]`（`4 * aivCoreNum` 字节）
     - 总工作区上界为 `align64(4 * (mb + aivCoreNum + 16))` 字节。即使在最大验收规模 `MEM-001`（`m = 1,048,576, R = 4, mb = 262,144`）下，工作区仅 **~1.0 MiB**，不足 112 MiB L2 容量的 **1%**！
   - 当 `rowBlockDim > 32`（强泛化性通用路径，支持任意大正整数 `R`）时，在工作区中为受控上限并发工作线程分配流式游标/小顶堆缓冲 `T_workers * rowBlockDim * 2 * sizeof(int32_t)`，并发数自动按工作区预算（例如 `<= 16 MiB`）封顶，从而对任意合法 `(m, n, R, C)` 均保持正确、通用且工作区有界（`<< 112 MiB`）。
3. **阶段 1：`aclsparseXcsr2gebsrNnz` 单核融合（Count + Parallel PrefixSum）**：
   - 消除 `aclrtMemsetAsync` 开销与跨 kernel 启动间隙：将 **块行非空块计数** 与 **多核并行前缀和** 融合为单个 `__global__` AIV kernel：
     - **Pass 1**：按 `mb` 均匀切分到 `useBlocks` 个 AIV Core（每核最多 `256` SIMT 线程），每线程独立对块行 `br` 执行 `numR`-路流式归并计数（`numR == 1` 时单行线性去重），写入 `nnzBlocksPerRow[br]`；核内用 warp/block 归约得出本核段总和写入 `segSum[coreId]`。
     - **SyncAll**（`useBlocks > 1` 时）：`AscendC::SyncAll<true>()` 等待全核计数落盘。
     - **Pass 2**：仅 Core 0 对 `segSum[0..useBlocks-1]` 做段间 exclusive prefix sum，写出 `nnzbDev[0]` 及 `bsrRowPtrC[0] = baseC`。
     - **SyncAll**：等待段偏移广播完成。
     - **Pass 3**：各核并行对本核负责区间做前缀和并加上 `segOffset + baseC`，写出 `bsrRowPtrC[br + 1]`。
   - 仅 `1` 次 kernel launch 完成全部 `nnz` 统计！最后仅在 `nnzTotalDevHostPtr != nullptr` 时按 `pointerMode` 执行 D2H/D2D 回传（`HOST` 模式保证同步可读，`DEVICE` 模式全异步在 `stream` 上执行；`nnzTotalDevHostPtr == nullptr` 时安全跳过回传，调用方可由 `bsrRowPtrC[mb] - bsrRowPtrC[0]` 恢复 `nnzb`）。
4. **阶段 2：`aclsparseCcsr2gebsr` 单核流式归并写块**：
   - 根据 `bsrRowPtrC` 直接定位每块行输出块起始偏移 `blockStart = bsrRowPtrC[br] - baseC` 与块数 `rowBlocks = bsrRowPtrC[br + 1] - bsrRowPtrC[br]`（空块行 `rowBlocks == 0` 立即跳过）。
   - 执行同源 `numR`-路流式归并：每发现一个去重后的最小块列 `minCb`：
     1. 写出 `bsrColIndC[blockStart + bIdx] = minCb + baseC`；
     2. 按 `uint64_t`（8 字节）对 `bsrValC[blockOffset .. blockOffset + R*C - 1]` 零初始化（尾部未覆盖区域与块内空洞自动补 complex64 零）；
     3. 对所有落在 `minCb` 的 `k ∈ [0, numR)` 及其行内元素，直接计算块内槽位 `slot = (dir == ROW) ? (k * C + inCol) : (inCol * R + k)`，使用 **`uint64_t` 原样按位拷贝** `csrValA[cur]` 至 `bsrValC[blockOffset + slot]`，严格保留 `-0.0`、`NaN`、`±Inf` 比特位且避免任何二分查找。
   - 长行/极端不均衡保护：对于存在超大行（如少数块行包含数十万元素）的泛化场景，进一步按块行工作量采用动态/warp 协作或块内并行拷贝，避免单线程拖尾。

#### 3.3.2 `aclsparseCgebsr2gebsc`：全并行稳定基数转置 + 向量化块搬运架构

**核心痛点与设计原则**：
原仓 `gebsr2gebsc` 启动 5 次 kernel 且 Scatter 阶段 `dim3{1}` 每核单线程逐字节搬运，无法满足 `P-001/P-002/P-003`（`nnzb` 高达 524,288、`nb` 高达 131,071）的性能要求。GEBSR→GEBSC 要求按块列 `col` 归组且同一块列内块行号严格递增——这等价于以块列号 `col` 为键对 `(col, origIdx)` 做 **稳定排序（Stable Counting / LSD Radix Sort）**，再并行构造 `bscColPtr`、`bscRowInd` 并（在 `NUMERIC` 下）并行搬运块值：

1. **工作区计算与 L2 上界保证**：
   - 工作区组成（按 64 字节对齐）：
     - 双缓冲键/源索引数组：`keysA[nnzb]`, `keysB[nnzb]`, `idxA[nnzb]`, `idxB[nnzb]`，合计 `16 * nnzb` 字节；
     - 块行号映射（或在线二分查找，可选 `4 * nnzb` 字节或零额外空间）：在初始构建阶段由 `bsrRowPtr` 并行展开 `rowOfBlock[nnzb]`（或合并打包）仅需 `4 * nnzb` 字节；
     - 基数直方图：`aivCoreNum * RADIX * sizeof(int32_t)`，取 `RADIX = 256`（8-bit）时 `40 * 256 * 4B = 40 KiB`（可全驻留片上 UB/L2！），取 `RADIX = 2048`（11-bit）时仅 `320 KiB`；
     - **工作区总上界**：`<= 20 * nnzb + 512 KiB`。
     - 验证关键规模：
       - `P-003`（`nnzb = 524,288`）：工作区仅 **~10.5 MiB**（远低于 112 MiB L2）；
       - `MEM-001`（`nnzb = 1,048,576`）：工作区仅 **~20.5 MiB**（仅占 112 MiB L2 的 **18.3%**），且完全不随 `nb` 线性膨胀！
2. **全并行稳定基数转置流水线（单核/融合调度）**：
   - **步骤 1（初始化与展开）**：全核 256 线程并行读取 `bsrColInd[k] - baseIdx` 写入 `keysA[k]`、写 `idxA[k] = k`，同时结合 `bsrRowPtr` 并行计算每块所属行 `rowOfBlock[k]`（空矩阵/空行全安全）。
   - **步骤 2（动态轮数 LSD 稳定基数排序）**：根据 `nb` 自动计算有效位宽 `bits = ceil(log2(max(nb, 1)))`，以 8-bit（256 桶）分轮执行 `ceil(bits / 8)` 轮（`nb <= 256` 仅 1 轮，`nb <= 65536` 仅 2 轮，`nb <= 16M` 仅 3 轮；无需硬编码，天然适应任意合法 `nb`）：
     - 每轮利用 `AscendC::SyncAll<true>()` 融合为单 kernel 内的三小步：
       1. 各核按有序分片 `[tileStart, tileEnd)` 统计 256 桶直方图 `hist[coreId][bucket]`（可在片上/寄存器累加后一次性回写）；
       2. `SyncAll` → 对 `hist` 按 `(bucket, coreId)` 做全局排他前缀和，得到每核每桶精确写基址（严格保证跨核稳定性！）；
       3. `SyncAll` → 各核按原序扫描本分片，使用私有每桶游标（无需原子操作、单核多段并行）稳定散射 `(key, origIdx)` 至输出缓冲；
     - 同一列内的原始块索引 `origIdx` 严格保序，由于输入 GEBSR 行递增且行内列唯一，保序即天然保证输出每列内 `bscRowInd` 严格递增且唯一！
   - **步骤 3（并行生成 `bscColPtr` 与 `bscRowInd`）**：
     - 由已排好序的 `sortedCols[0..nnzb-1]` 直接构造 `bscColPtr[0..nb]`：先并行清零/初始化边界，或利用最后一次统计/边界差分（`pos == 0` 及 `sortedCols[pos] != sortedCols[pos-1]` 精确标定非空列起止位置，配合空列传播/并行前缀和），时间复杂度 `O(nnzb + nb)`，全核并行；
     - 全核并行映射 `bscRowInd[pos] = rowOfBlock[sortedIdx[pos]] + baseIdx`。
   - **步骤 4（`NUMERIC` 模式全并行 64-bit 向量化块值搬运；`SYMBOLIC` 模式严格跳过）**：
     - 当 `copyValues == ACL_SPARSE_ACTION_SYMBOLIC` 时，完全不访问/不写入 `bsrVal` 与 `bscVal`，保证调用前哨兵值逐字节不变；
     - 当 `copyValues == ACL_SPARSE_ACTION_NUMERIC` 时，设每块复数元素数 `B = rowBlockDim * colBlockDim`，将全部 `nnzb * B` 个 8 字节 `uint64_t` 元素按连续输出块切分给全芯片所有 SIMT 线程（`tid` 负责 `pos = e / B, inner = e % B`，使用精确魔数除法定位 `src = sortedIdx[pos] * B + inner`），执行 **全合并 64-bit 写入 `bscVal_u64[pos * B + inner] = bsrVal_u64[src]`**，彻底替代原单线程逐字节循环，实现全芯片 HBM 带宽饱和与 100% 比特精确搬运！
   - **`nnzb == 0` 边界**：在绑定 `stream` 上通过轻量设备 kernel（或 `baseIdx == 0` 时 `aclrtMemsetAsync`）异步填充 `nb + 1` 个 `baseIdx` 到 `bscColPtr`，彻底消除原同步 H2D 拷贝导致的跨流冒险。

#### 3.3.3 `aclsparseCnnz`：位精确 IEEE 判零与自适应 1D/2D 高带宽归约架构

1. **位精确复数判零规则**：
   - IEEE 754 FP32 中 `+0.0f` 为 `0x00000000`，`-0.0f` 为 `0x80000000`，其余所有非零有限值、次正规数（subnormal）、`±Inf` 和所有 `NaN` 位模式均满足 `(u32 & 0x7FFFFFFFu) != 0u`。
   - 因此对任意 `complex64 = (real, imag)`，`((real_u32 | imag_u32) & 0x7FFFFFFFu) != 0u`（8 字节对齐时可直接单次 64-bit 加载 `(u64 & 0x7FFFFFFF7FFFFFFFULL) != 0ULL`）与 `(real != 0.0f) || (imag != 0.0f)` 在全部 IEEE 754 位模式上 **100% 数学等价**，免疫任何浮点刷新至零（FTZ）或 `NaN` 比较优化异常，且为单周期整数运算。
2. **自适应并行策略与合并访存**：
   - 输入 `A` 物理排布为列主序 `A[j * lda + i]`（`0 <= i < m, 0 <= j < n`），填充区 `m <= i < lda` 严格不读取/不参与统计。
   - **`dirA == ACL_SPARSE_DIRECTION_ROW`**：
     - 主路径（`m >= aivCoreNum * 64`）：每线程处理一行（256 线程/核，warp 内 32 线程访问连续 32 行 `A[j * lda + i .. i + 31]`，实现 100% 合并 8 字节读）；寄存器内累加 `count`（展开循环隐藏访存延迟），结束时直接写 `nnzPerRowColumn[i] = count`（零行间原子竞争），并在 warp 内 `asc_reduce_add` 后汇总至核局部和。
     - 窄行高宽比路径（`m < aivCoreNum * 64` 且 `n` 较大，强泛化覆盖如 `m=8, n=65536`）：启用 2D 列分块切分，多个块协同扫描不同列区间并原子累加到 `nnzPerRowColumn[i]`，避免小 `m` 下核空闲。
   - **`dirA == ACL_SPARSE_DIRECTION_COLUMN`**：
     - 主路径（`n >= aivCoreNum * 4`）：每 warp（32 线程）协作处理一列，lane `l` 步长 32 顺序读取 `A[col * lda + i]`（100% 连续合并 8 字节读），通过 `asc_reduce_add` 归约得列计数由 lane 0 写出 `nnzPerRowColumn[col]`。
     - 窄列高长比路径（`n < aivCoreNum * 4` 且 `m` 较大，如 `m=65536, n=4`）：启用 2D 行分块切分，多 warp 协作扫描同一列的不同行段并原子累加。
   - **总数汇总与零额外 Memset**：
     - 利用 `handle` 默认 4 MiB 工作区中的前 `aivCoreNum * 4B`（或 `nnzTotal` 槽位）与单 kernel 内部 `SyncAll` 归约各核局部和，写出 `devTotalPtr[0]`，**全过程仅需 1 次 kernel launch、0 次额外 `aclrtMemsetAsync`**！
     - `pointerMode == ACL_SPARSE_POINTER_MODE_HOST` 时，将 `devTotalPtr` 异步 D2H 拷贝至 `nnzTotalDevHostPtr` 后执行 `aclrtSynchronizeStream(stream)`，严格遵守任务书“host 输出同步至数据可读”契约；`DEVICE` 模式全异步在 `stream` 上执行。
3. **空矩阵与溢出安全检查**：
   - `m == 0 || n == 0` 时：当 `totalUnits = (dirA == ROW ? m : n) > 0` 时在 `stream` 上异步将 `nnzPerRowColumn[0..totalUnits-1]` 全部清零；总计数置 `0`（HOST 模式同步写 `*nnzTotalDevHostPtr = 0`，DEVICE 模式在 `stream` 上异步写 0），绝不越界访问空维度。
   - 溢出校验：Host 侧严格检查 `lda >= max(1, m)`、物理字节数 `int64_t(lda) * n * 8` 不溢出 `size_t`/有符号范围、且总逻辑元素上界及可能计数不发生 `int32` 静默回绕（超过 `INT32_MAX` 明确返回 `ACL_SPARSE_STATUS_INVALID_VALUE` / 错误码）。

### 3.4 参数校验、错误处理与资源生命周期

三算子在 Host 入口统一执行完备前置校验（按 `ops-sparse` 公共错误码体系拒绝，绝不发生越界、未初始化读或静默 CPU 回退）：

| 检查项 | 具体拒绝条件 | 返回状态码 |
|---|---|---|
| 句柄合法性 | `handle == nullptr` 返回 `HANDLE_IS_NULLPTR`；签名失效返回 `INVALID_VALUE` | `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` / `INVALID_VALUE` |
| 矩阵描述符 | `descr == nullptr`、非 `GENERAL`、非法 `indexBase`（非 `0/1`） | `ACL_SPARSE_STATUS_INVALID_VALUE` / `MATRIX_TYPE_NOT_SUPPORTED` |
| 枚举属性 | 非法 `dir` / `dirA`（非 `ROW/COLUMN`）、非法 `copyValues`（非 `SYMBOLIC/NUMERIC`）、非法 `baseIdx`（非 `0/1`）、非法 `pointerMode` | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 尺寸与块维度 | `m < 0`、`n < 0`、`mb < 0`、`nb < 0`、`nnzb < 0`、`rowBlockDim <= 0`、`colBlockDim <= 0`、`lda < max(1, m)`、`(mb==0 \|\| nb==0) && nnzb > 0` | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 整数与字节溢出 | `mb+1` / `nb+1` / `nnzb+base` / `nnzb*R*C` / `nnzb*R*C*8` / `lda*n*8` / 计数上界超范围 | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 必需空指针 | 非空规模下必需输入/输出/工作区指针为 `nullptr`；查询 `pBufferSizeInBytes == nullptr`；`SYMBOLIC` 下允许且不触碰 `bsrVal`/`bscVal`；`Xcsr2gebsrNnz` 允许 `nnzTotalDevHostPtr == nullptr` | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 指针位置与别名 | 校验 `handle->pointerMode` 与指针所在地址空间（可结合 `aclrtPointerGetAttributes` 检测 host/device 错配及设备不一致）；校验 `A` 与 `nnzPerRowColumn` 等不可重叠区域 | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| Stream 与下发错误 | 全流程使用 `h->stream`，下发前后采用 `aclrtGetLastError` / `aclrtPeekAtLastError` 检测错误，失败及时清理不泄漏 | `ACL_SPARSE_STATUS_EXECUTION_FAILED` |

---

## 4. 验证方案与交付计划

> 说明：本节描述当前拟定的验证与交付计划；实际测试数据将在 Ascend 950PR 环境完成开发与运行后记录至验收报告，本文档不包含未实测结果。

### 4.1 精度与功能验证计划

1. **C++ 单元测试（GTest）**：在 `test/csr2gebsr/arch35/`、`test/gebsr2gebsc/arch35/`、`test/nnz/arch35/` 补充 `complex64` 全功能、ACC-001~003、特殊值（`+0/-0/NaN/±Inf`）、空边界、4 种 base 组合、HOST/DEVICE/NULL 指针模式、SYMBOLIC 哨兵保护、多 stream 跨流依赖、100 轮循环分配释放与全套负向非法参数单测。
2. **官方 ATK 精度套件**：在 Ascend 950PR 上安装发布仓最新 ATK wheel，逐算子执行 `atk/run_accuracy_atk.sh --suite fixed --pair cpu_npu`（200 条）及 `atk/generate_cases.sh --suite random` + `--suite random --pair cpu_npu`（800 条），核验三算子普通/特殊值/非法参数 100% 通过。
3. **样例外泛化性回归测试**：额外构造任务书样例之外的非对齐大/小维度、超大块尺寸（`R > 32` 与 `C > 32`）、极端长尾行/全空块行/单非零块/高密度全满矩阵、极端窄长 `lda` 填充及多组独立随机种子用例，验证零特化、100% 通用正确。

### 4.2 性能与内存验证计划

1. **203 条冻结性能验收**：在 Ascend 950PR 空闲单卡上运行三算子 `performance/collect_npu.py`（`--warmup 10 --repeat 50`）与 `compare_gpu_npu.py`，对照冻结 GPU 标杆 CSV 验证所有可评估用例及阶段逐项满足 `GPU Kernel / NPU Kernel >= 0.3`；通过 `torch_npu.profiler` / `msprof` 核验所有非 1×1 阶段均为真实设备计算 Kernel（无 `memory_only` / `missing_activity`）。
2. **内存与 L2 容量举证**：
   - 调用 `aclrtGetDeviceAttr(..., ACL_DEV_ATTR_L2_CACHE_SIZE, ...)` 实测并记录 950PR L2 容量原始字节数；
   - 对全规模及 `--memory-only`（物理 I/O `> 500 MiB`）专项采集输入就绪基线、总峰值、额外峰值、allocator allocated/reserved 与原生 `aclrtMalloc` 轨迹；
   - 核验所有算子最大规模工作区远小于 `min(112 MiB, L2_size)`，并运行 `>= 100` 轮创建/执行/释放验证内存零泄漏。

### 4.3 风险分析与应对措施

| 风险项 | 影响 | 缓解与应对策略 |
|---|---|---|
| `csr2gebsr` 小规模用例（如 GPU `convert` 仅 `3.2 us`）受启动开销制约 | NPU/GPU 比值逼近 `0.3` 门槛 | 1) `nnz` 融合为单 kernel 且消除 `aclrtMemsetAsync`；2) `convert` 单 kernel 内直接清零与写值，消除 `memset` 与多余同步；3) 精简 host 参数校验路径与 kernel 寄存器占用。 |
| `gebsr2gebsc` 大 `nb` / 大 `nnzb`（如 `P-003`）下散射冲突与随机写带宽低 | `SYMBOLIC`/`NUMERIC` 性能不达标或工作区超 L2 | 采用 `RADIX=256` 多轮稳定基数转置（直方图仅 ~40 KiB 常驻片上），工作区仅 `O(nnzb)`（`~10.5 MiB`）；`NUMERIC` 阶段全芯片线程 64-bit 合并写搬运块值。 |
| `cnnz` 极端窄矩阵（极小 `m` 配极大 `n` 或反之）并行度不足 | 核利用率低导致个别用例超时 | 引入自适应 1D/2D 切分策略，小主维自动沿副维切块归约；全路径使用 64-bit 位掩码判零。 |
| `aclsparseComplex64` 与既有 `aclsparseComplex` 符号/类型冲突 | 影响仓内 `cgtsv2` 等既有算子编译或回归 | 保留既有 `aclsparseComplex` 定义不变，新增同布局 8 字节 `aclsparseComplex64 { float real; float imag; }`，并全量回归 `csr2gebsr`/`gebsr2gebsc`/`nnz`/`cgtsv2` 既有编译与单测。 |

### 4.4 交付计划

1. **M1（设计文档 PR）**：提交本设计文档至 `cann/cann-ops-competitions` 并完成 CLA 与 CI 门禁校验。
2. **M2（算子开发与功能首通）**：在 `cann/ops-sparse` fork 独立分支完成三算子公共 ABI、Host/Kernel 实现、GTest 与 `DECEMBER_NPU_ADAPTER` 适配，跑通全部 GTest 与官方 ATK Fixed-200 / Random-800。
3. **M3（性能调优、内存举证与泛化回归）**：在 950PR 跑通三算子 203 例性能对比（全量 `>= 0.3x`）、`> 500 MiB` 内存与 L2 专项及样例外泛化回归测试。
4. **M4（Clean-Room 复测与验收交付）**：在远端全新空目录拉仓完整复跑验收步骤，整理代码 PR / 验收仓与 `task_submission/` 全套报告、原始日志及自验证说明。
