# aclsparseCcsr2gebsr / aclsparseCgebsr2gebsc / aclsparseCnnz 算子设计文档

# 需求背景（required）

## 需求来源

12 月社区任务「aclsparseCcsr2gebsr / aclsparseCgebsr2gebsc / aclsparseCnnz 算子开发（950）」。三个算子合入 [ops-sparse](https://gitcode.com/cann/ops-sparse)，分别落在 `sparse/csr2gebsr/`、`sparse/gebsr2gebsc/`、`sparse/nnz/` 的 arch35 目录。设计文档提交至 cann-ops-competitions tasklist。

## 背景介绍

### 算子功能定位

| 接口 | 对标 cuSPARSE | 作用 |
| --- | --- | --- |
| `aclsparseCcsr2gebsr`（三步法：`_bufferSize` / `aclsparseXcsr2gebsrNnz` / 主转换） | `cusparseCcsr2gebsr_bufferSize` / `cusparseXcsr2gebsrNnz` / `cusparseCcsr2gebsr` | complex64 CSR 稀疏矩阵转 general ELL 块状 BSR（R×C 块，尾部补零） |
| `aclsparseCgebsr2gebsc`（`_bufferSize` + 主转换） | `cusparseCgebsr2gebsc_bufferSize` / `cusparseCgebsr2gebsc` | complex64 BSR 块列重排（BSR→BSC），SYMBOLIC 只搬结构、NUMERIC 连值一起搬 |
| `aclsparseCnnz` | `cusparseCnnz` | 列主序稠密 complex64 矩阵逐行/列统计非零元个数 |

### 业界对标

语义逐条对齐 CUDA Toolkit 12.6.3 cuSPARSE 同名接口：base 0/1 四种组合、块存在性由存储坐标决定（显式零保留）、`nnzTotalDevHostPtr` 双指针回写、`aclsparseAction_t`（SYMBOLIC/NUMERIC）。

### 工程形态

ops-sparse 公共接口（Host C API + Ascend C kernel），950 平台 arch35。仓内近亲：

- `sparse/csr2gebsr/arch35/`：已有 S/H/Bh/I 精度三步法，SIMT 三 kernel 结构（Nnz CountBlocksPerRow → PrefixSum → Convert）。
- `sparse/gebsr2gebsc/arch35/`：type-generic 五阶段散射流水线（CountCols → SumStripeHist → PrefixSum → StripeBase → Scatter）。
- `sparse/nnz/arch35/`：已有 FP32 版 `aclsparseSnnz`。

### 接口规格

```cpp
aclsparseStatus_t aclsparseCcsr2gebsr_bufferSize(aclsparseHandle_t handle,
    aclsparseDirection_t dir, int m, int n, const aclsparseMatDescr_t descrA,
    const aclsparseComplex64* csrValA, const int* csrRowPtrA, const int* csrColIndA,
    int rowBlockDim, int colBlockDim, size_t* pBufferSizeInBytes);
aclsparseStatus_t aclsparseXcsr2gebsrNnz(aclsparseHandle_t handle,
    aclsparseDirection_t dir, int m, int n, const aclsparseMatDescr_t descrA,
    const int* csrRowPtrA, const int* csrColIndA, const aclsparseMatDescr_t descrC,
    int* bsrRowPtrC, int rowBlockDim, int colBlockDim,
    int* nnzTotalDevHostPtr, void* pBuffer);
aclsparseStatus_t aclsparseCcsr2gebsr(aclsparseHandle_t handle,
    aclsparseDirection_t dir, int m, int n, const aclsparseMatDescr_t descrA,
    const aclsparseComplex64* csrValA, const int* csrRowPtrA, const int* csrColIndA,
    const aclsparseMatDescr_t descrC, aclsparseComplex64* bsrValC,
    int* bsrRowPtrC, int* bsrColIndC, int rowBlockDim, int colBlockDim, void* pBuffer);

aclsparseStatus_t aclsparseCgebsr2gebsc_bufferSize(aclsparseHandle_t handle,
    int mb, int nb, int nnzb, const aclsparseComplex64* bsrVal,
    const int* bsrRowPtr, const int* bsrColInd, int rowBlockDim, int colBlockDim,
    size_t* pBufferSizeInBytes);
aclsparseStatus_t aclsparseCgebsr2gebsc(aclsparseHandle_t handle,
    int mb, int nb, int nnzb, const aclsparseComplex64* bsrVal,
    const int* bsrRowPtr, const int* bsrColInd, int rowBlockDim, int colBlockDim,
    aclsparseComplex64* bscVal, int* bscRowInd, int* bscColPtr,
    aclsparseAction_t copyValues, aclsparseIndexBase_t baseIdx, void* pBuffer);

aclsparseStatus_t aclsparseCnnz(aclsparseHandle_t handle,
    aclsparseDirection_t dirA, int m, int n, const aclsparseMatDescr_t descrA,
    const aclsparseComplex64* A, int lda, int* nnzPerRowColumn,
    int* nnzTotalDevHostPtr);
```

参数规格（逐参约束见任务书 §2.4.1–§2.4.3）：`m,n≥0`，块维 `rowBlockDim/colBlockDim` 为正且可不等；`descrA/descrC` 为 GENERAL、base 0/1 四种组合；CSR 行索引非递减、行内列索引严格递增且位于 `[baseA, n-1+baseA]`；`lda≥max(1,m)`；I32 地址与容量计算不得溢出。dtype：值 complex64（实/虚部各 float32），索引 int32，工作区字节数 size_t。

### 数学公式

- csr2gebsr：块坐标 `(br, bc)`，`mb=⌈m/R⌉`、`nb=⌈n/C�┘`；非零块 ⇔ 块内存在存储坐标；块内值按 `dir`（ROW/COLUMN）存入 `bsrValC[blk*R*C + r*C + c]`（ROW）或 `[blk*R*C + c*R + r]`（COLUMN），块边界填零。
- gebsr2gebsc：BSC 块列指针 `bscColPtr[j]` 统计每块列的块数（含 baseIdx 偏移），`bscRowInd` 为块行号，块内值经转置搬运。
- cnnz：列主序 `A[j*lda+i]`，`nnzPerRowColumn[j] = #{i : (A[j*lda+i].real≠0) || (A[j*lda+i].imag≠0)}`；NaN/±Inf 计非零，+0/−0 计零；填充区 `m≤i<lda` 不统计。

# 需求分析（required）

## 需求描述

以 Ascend C 在 950（arch35）上维护三个 complex64 稀疏格式转换/统计接口：复用既有 S/H/Bh/I 精度版本的结构与 kernel 骨架，新增 complex64 值路径与 C 版 ABI 包装，精确比较精度，203 条性能用例达到 GPU Kernel 中位比 ≥0.3。

## 需求拆解

| # | 必须回答 | 本算子结论 |
| --- | --- | --- |
| 1 | 数学定义 | 纯结构/搬运类：块划分、块列重排、稠密计数，无浮点运算（见"数学公式"） |
| 2 | 接口原型 | 三步法 csr2gebsr + 两步 gebsr2gebsc + 单步 cnnz，签名见上（与 §2.3 一致） |
| 3 | 参数规格 | 任务书 §2.4 逐参表；非法值按公共错误码拒绝 |
| 4 | 支持数据类型 | complex64 值 + int32 索引（其余精度版本仓内已有） |
| 5 | 目标芯片 | 950PR / ascend950，arch35 SIMT（AIV）路径 |
| 6 | 精度要求 | 整数计数与搬运值**精确比较**（§3.2）：计数逐元素一致、搬运值实/虚部逐位一致、NaN 查位置、Inf 查位置与符号 |
| 7 | 性能预期 | 各 203 条冻结用例，`GPU Kernel 中位 / NPU Kernel 中位 ≥ 0.3`（§3.3）；基线 CUDA 12.6.3 cuSPARSE |
| 8 | 代码架构选型 | 复用 csr2gebsr/gebsr2gebsc/nnz 既有 arch35 流水线，新增 complex64 精度实例化 + C 版参数校验包装（可行性：三者差异仅在值宽度与判零条件，已核对仓内源码） |
| 9 | 评测来源 | 官方 ATK 固定 200 + 随机 800；203 条冻结性能用例 `test_cases/official_performance.json` |

# 详细设计（required）

## 算子分析

### 支持数据类型

complex64（`aclsparseComplex64`，8 B：real/imag 各 float32，头文件已有 ABI 别名与 static_assert 布局校验）、索引 int32、计数 int32、工作区 size_t。

### 支持形状

| 接口 | 形状约束 | 退化 |
| --- | --- | --- |
| csr2gebsr | m,n≥0；mb=⌈m/R�报复┘、nb=⌈n/C⌉ | m=0 或 n=0 → nnz=0，仍写 `(mb+1)` 行指针；`1×1` 块等价于逐元素转换 |
| gebsr2gebsc | mb,nb,nnzb≥0；R,C>0 | nnzb=0 → 仍写 `(nb+1)` 个列指针；SYMBOLIC 不写 bscVal |
| cnnz | m,n≥0，`lda≥max(1,m)` | 列主序，填充区不统计；空维度不启动 kernel |

## 算子实现

### 实现方案

#### 总体架构与数据流

三算子共用 arch35 SIMT（AIV）多核模型。csr2gebsr 三 kernel 流水：

1. **Nnz CountBlocksPerRow**：按 mb 切满核，marker 标记非零块（marker[w] 记块内任一坐标命中），GM workspace `(mb+1+mb*nb+aivCoreNum)*4B`。
2. **PrefixSum**：mb≤128 单核串行退化；mb>128 单 kernel 三 Phase 融合前缀和。
3. **Convert**：marker BinarySearch 定位块序号，按 dir 填 `bsrColIndC`/`bsrValC`，尾部块补零；complex64 每块搬运 `R*C*8B`。

gebsr2gebsc 沿用五阶段散射流水线（与 csr2csc_ex2 同构）：CountCols 原子直方图 → SumStripeHist → PrefixSum → StripeBase → Scatter（块转置写入，SYMBOLIC 跳过 bscVal）。workspace `(1+stripeCount)*(nb+1)*4B`。

cnnz：按行/列切片满核，逐元素判零 `(real!=0)||(imag!=0)`，每核局部计数 + 原子归约得每行/列计数与总数；`nnzTotalDevHostPtr` 按 handle pointer-mode 决定回写到 Host 或 Device。

#### host 侧设计

- **分核策略**：按输出规模（mb / nb / 行或列数）均分，余块尾核处理。
- **数据分块与内存**：complex64 值 8 B 对齐搬运；workspace 布局表随接口查询返回，128 字节对齐。
- **tilingkey 规划**：按 `dir`（ROW/COLUMN）、`baseIdx`（0/1）、mb 档位（≤128 / >128）、SYMBOLIC/NUMERIC 组合取值。
- **数据检测**（按任务书 §2.4 顺序）：handle 空 → descr/base 组合非法 → 维度为负/块维非正 → 索引越界或有序性破坏（仅结构参数与指针判空，逐元素有序性按 cuSPARSE 惯例不在设备侧校验）→ 容量乘法溢出（uint64 校验）→ `nnzTotalDevHostPtr` 空指针行为按标杆核定。

#### kernel 侧设计

复用既有 Init/Process（CopyIn/Compute/CopyOut）两阶段流水与 tiling data 结构；complex64 仅扩值类型实例化，判零/搬运逻辑如下：

- cnnz 判零：两 float 分量分别比较，NaN（自比较不等）计非零。
- gebsr2gebsc 块转置：块值 `R*C` 以 UB 中转，行主↔列主重排后整块写出。
- 数据流：GM(marker/值) → UB → GM，前缀和全程 GM workspace。

#### 性能优化要点（终态）

- 复用 marker BinarySearch 避免 atomic；前缀和三 Phase 融合减少 kernel 启动。
- 块 1×1 时 csr2gebsr 退化为 CSR→CSR 重排，7 条用例（case 4/52/62/70/133/148/186）只记设备内存操作、倍率不可评估（§3.3）。
- 性能数字以本机实测为准；本机 NPU 冒烟未通过（PREWARM: INVALID），以下涉及上板的数字**未在本机实测**，以官方验收环境为准：门槛 GPU/NPU Kernel 中位比 ≥0.3，各 203 条用例，预热 ≥10、采样 ≥30 取中位。
- 内存：NPU 额外峰值 ≤ max(16 MiB, 1.5×GPU 额外峰值)；I/O>500 MiB 走 1.5× 峰值比或 workspace ≤112 MiB（L2 容量）路线之一。输入下界：ccsr2gebsr `8·nnz+8·(m+1)` B，cgebsr2gebsc `8·nnzb·R·C+4·(mb+1)+4·nnzb` B，cnnz `8·lda·n` B。

## 支持硬件

| 支持的芯片版本 | 涉及 |
| --- | --- |
| Atlas 950PR（ascend950，arch35） | ✅ 本任务目标 |
| Atlas A2/A3（arch22） | ❌ 不涉及 |

## 算子约束限制

- 仅 complex64 值 + int32 索引（本任务）；不保证多核散射次序确定（块内有序由前缀和保证）。
- csr2gebsr 不校验 CSR 行内列索引的有序性/唯一性（按 cuSPARSE 惯例由调用方保证）。
- gebsr2gebsc 单一 `baseIdx` 同时解释输入与输出，不允许分别指定。

# 可维可测分析（required）

## 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度标准 | 整数计数与搬运值精确比较（逐位一致；NaN/Inf 查位置与符号）；ATK 固定 200 + 随机 800 | 任务书 §3.2 |
| 性能标准 | 203 条冻结用例，GPU/NPU Kernel 中位比 ≥0.3，预热 ≥10、采样 ≥30；基线 CUDA 12.6.3 cuSPARSE | 任务书 §3.3 |
| 内存标准 | 额外峰值 ≤ max(16 MiB, 1.5×GPU)；>500 MiB 二选一路线（≤1.5×GPU 或 workspace ≤112 MiB） | 任务书 §3.4 |

## 测试概览

- 精度：官方 ATK 固定 200 + 随机 800，三算子各自独立成套；固定 + 代表用例覆盖 `nnz=0`、1×1 块、四种 base 组合、SYMBOLIC/NUMERIC、NaN/±Inf/±0 判零、填充区。
- 性能：`official_performance.json` 203 条；kernel 为主、Event 仅参考；msprof op 口径。
- 复现入口：交付件 `task_submission/1 自验证步骤说明.md`。

## 兼容性分析

三个算子均为既有精度族新增 complex64 实例 + C 版包装，不修改公共头（`aclsparseComplex64` 别名与 `aclsparseXcsr2gebsrNnz` 类型无关接口已存在），无跨 arch/产品线波及。需在交付时核对：现有 `nnzTotalDevHostPtr` 空指针行为与任务书 NULL 语义的差异（如有，在 host 侧补齐而非改既有签名）。
