# aclsparseCcsr2gebsr、aclsparseCgebsr2gebsc、aclsparseCnnz 算子设计文档

# 需求背景（required）

## 需求来源
- 任务：12月社区任务-aclsparseCcsr2gebsr、aclsparseCgebsr2gebsc、aclsparseCnnz算子开发（950）（任务书 `aclsparseCcsr2gebsr_Cgebsr2gebsc_Cnnz_950_task_doc.md`）。
- 合入目标仓与目录：[ops-sparse](https://gitcode.com/cann/ops-sparse)，`sparse/csr2gebsr/`、`sparse/gebsr2gebsc/`、`sparse/nnz/`（实现）+ `include/cann_ops_sparse.h`（公共声明）+ `test/ccsr2gebsr/`、`test/cgebsr2gebsc/`、`test/cnnz/`（测试）。
- 验收流程：ATK 官方精度两套（各固定 200 + 随机 800，独立 CPU Golden）+ 独立 203 例性能（GPU cuSPARSE 12.6.3 基线）+ 内存判据；950PR 正式验收（任务书 §3.1）。

## 背景介绍

### 算子功能定位
- 三个算子共用一套公共 sparse C 接口体系（handle / descriptor / direction / action / 索引起始值 / 状态码 / stream / workspace 管理）：

| 接口 | 对标（cuSPARSE） | 作用 |
|---|---|---|
| aclsparseCcsr2gebsr | `cusparseCcsr2gebsr_bufferSize` / `cusparseXcsr2gebsrNnz` / `cusparseCcsr2gebsr` | complex64 CSR → 通用块 GEBSR：工作区查询 → 非空块统计（nnz 阶段）→ 数值转换 |
| aclsparseCgebsr2gebsc | `cusparseCgebsr2gebsc_bufferSize` / `cusparseCgebsr2gebsc` | complex64 GEBSR → GEBSC：块列聚集重排，SYMBOLIC 仅结构 / NUMERIC 结构+值 |
| aclsparseCnnz | `cusparseCnnz` | 列主序稠密 complex64 矩阵逐行/逐列非零计数与总数 |

- 核心数学语义：CSR→GEBSR 输出块由输入 CSR 存储坐标 `(row//rowBlockDim, col//colBlockDim)` 决定（显式零仍计入，不按数值过滤）；尾部不足完整块的行/列补 complex64 零；块内多坐标各写各位，不做归并。GEBSR→GEBSC 将块 `(i,j)` 归到输出第 `j` 块列、块行索引 `i`，块内布局原样保留。Cnnz 地址 `A[j*lda+i]`（`lda>=max(1,m)`，填充区不参与），复数判零规则 `(real != 0) || (imag != 0)`（NaN/±Inf 分量计非零，±0 计零）。

### 业界对标
- cuSPARSE（CUDA Toolkit 12.6.3）同名 C 接口：查询→结构统计→数值转换的三段式流程、`aclsparseAction_t`（SYMBOLIC/NUMERIC）语义、单一 `baseIdx` 同时解释输入输出基数。
- 语义差异点：错误经 aclsparseStatus_t 返回而非 cuSPARSE status 枚举直传；GPU 对标 bufferSize 以 `int*` 返回字节数，本工程公共接口用 host `size_t*`，适配层校验窄化溢出（任务书 §2.3）。

### 工程形态
- 工程模式：公共 sparse C API（Host C 接口 + Ascend C kernel，统一 handle/stream/工作区），复数 ABI `aclsparseComplex64`（float real / float imag，8 字节、成员偏移 0/4，公共头统一定义并带布局断言）。
- 代码落位：`sparse/csr2gebsr/arch35/`、`sparse/gebsr2gebsc/arch35/`、`sparse/nnz/arch35/`（各为 host.cpp / kernel.cpp / kernel.h / tiling_data.h 套件）。
- 仓内近亲（已合入、本设计直接复用其结构）：`aclsparseScsr2gebsr_*` 全家族（S/H/Bh/I 变体——**nnz 结构统计阶段类型无关，int32 索引逻辑原样复用，仅数值阶段新增 complex64 搬运**）；`sparse/gebsr2gebsc/arch35`（块列聚集骨架）；`aclsparseSnnz`（逐行/列计数骨架，新增复数判零）。

### 接口规格
- 公共头 `include/cann_ops_sparse.h` 新增三个 complex64 声明组（任务书 §2.3 逐字签名）：

```cpp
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

aclsparseStatus_t aclsparseCgebsr2gebsc_bufferSize(
    aclsparseHandle_t handle, int mb, int nb, int nnzb,
    const aclsparseComplex64* bsrVal,
    const int* bsrRowPtr, const int* bsrColInd,
    int rowBlockDim, int colBlockDim, size_t* pBufferSizeInBytes);

aclsparseStatus_t aclsparseCgebsr2gebsc(
    aclsparseHandle_t handle, int mb, int nb, int nnzb,
    const aclsparseComplex64* bsrVal,
    const int* bsrRowPtr, const int* bsrColInd,
    int rowBlockDim, int colBlockDim,
    aclsparseComplex64* bscVal, int* bscRowInd, int* bscColPtr,
    aclsparseAction_t copyValues, aclsparseIndexBase_t baseIdx, void* pBuffer);

aclsparseStatus_t aclsparseCnnz(
    aclsparseHandle_t handle, aclsparseDirection_t dirA,
    int m, int n, const aclsparseMatDescr_t descrA,
    const aclsparseComplex64* A, int lda,
    int* nnzPerRowColumn, int* nnzTotalDevHostPtr);
```

- 参数规格固定表（官方栏目，以任务书 §2.4 为准；此处列关键行）：

| 参数 | 参数含义 | 数据类型 | 支持数据类型 | 约束 | 形状 |
|---|---|---|---|---|---|
| dir / dirA | 块内或计数方向 | aclsparseDirection_t | ROW/COLUMN | 非法值拒绝 | 标量 |
| m, n（mb, nb） | 逻辑行/列（块行/块列）数 | int32 | — | ≥0；容量计算不得溢出 I32 | 标量 |
| descrA/descrC | 矩阵描述符 | aclsparseMatDescr_t | GENERAL | base 0/1 四种组合均覆盖 | 标量 |
| csrValA | CSR 值 | aclsparseComplex64* | complex64 | nnz 阶段不读；nnz=0 空指针边界按标杆核定 | [nnz] |
| csrRowPtrA | CSR 行偏移 | int* | int32 | 首值 baseA、末值 nnz+baseA、非递减 | [m+1] |
| csrColIndA | CSR 列索引 | int* | int32 | 行内严格递增，`[baseA, n-1+baseA]` | [nnz] |
| row/colBlockDim | 块尺寸 | int32 | — | 均为正；可不相等 | 标量 |
| bsrRowPtrC / bsrColIndC / bsrValC | GEBSR 输出 | int*/int*/aclsparseComplex64* | int32/complex64 | base=baseC；块索引有序唯一；尾块补零 | [mb+1]/[nnzb]/[nnzb*R*C] |
| bscColPtr / bscRowInd / bscVal | GEBSC 输出 | int*/int*/aclsparseComplex64* | int32/complex64 | NUMERIC 才写 bscVal；SYMBOLIC 保持调用前内容 | [nb+1]/[nnzb]/[nnzb*R*C] |
| copyValues | 转换动作 | aclsparseAction_t | SYMBOLIC/NUMERIC | 非法值拒绝 | 标量 |
| baseIdx | 索引起始值 | aclsparseIndexBase_t | 0/1 | 输入输出统一，仅此一个 base 参数 | 标量 |
| A | 稠密输入 | aclsparseComplex64* | complex64 | 列主序；`lda>=max(1,m)`；只读（调用前后逐位不变） | [lda*n] |
| nnzPerRowColumn | 计数输出 | int* | int32 | ROW 长度 m / COLUMN 长度 n；device 输出 | [m 或 n] |
| nnzTotalDevHostPtr | 总数输出 | int* | int32 | host/device 位置由 handle pointer mode 决定 | 标量 |
| pBuffer | 工作区 | void* | — | ≥查询字节数；容量不足拒绝 | — |

### 数学公式
- 转换与计数均为整数/搬运语义，与精度 Golden（CPU 独立扫描）同构：CSR→GEBSR 按存储坐标分组填块；GEBSC 按块列聚集；Cnnz 计数规则 `(real != 0) || (imag != 0)`。

# 需求分析（required）

## 需求描述
- 用 Ascend C（AIV 向量核）实现 complex64 的 CSR→GEBSR（查询/nnz/数值三段式）、GEBSR→GEBSC（SYMBOLIC/NUMERIC）与稠密非零计数；结构与计数输出整数精确比较，搬运值逐位比较；203 例性能逐例满足 GPU Kernel 中位耗时 / NPU Kernel 中位耗时 ≥ 0.3；NPU 额外内存峰值 ≤ max(16 MiB, 1.5×GPU)。

## 需求拆解（必须回答表）

| # | 必须回答 | 本算子结论 |
|---|---|---|
| 1 | 数学定义与可白嫖的代数量 | 三项均为存储坐标的整数映射与字节搬运，无浮点代数化简；结构阶段（csr2gebsr nnz、gebsr2gebsc 结构输出）类型无关，实数版近亲整体复用 |
| 2 | 接口原型 | 上节六个签名；复用公共 handle/descriptor/direction/action/base 体系，不建重复入口 |
| 3 | 参数规格 | 非法 dir/action/base/块尺寸/负维度/损坏偏移/I32 与字节容量溢出均明确报错；标量与设备数组分别校验 |
| 4 | 支持数据类型 | complex64（双 FP32 分量独立读写）；结构/索引均 int32 |
| 5 | 目标芯片与 arch 映射 | Ascend 950PR/950DT → arch35（AIV 向量核） |
| 6 | 精度要求 | 结构、计数、搬运值全部**精确比较**（逐元素相等；搬运值实部虚部逐位一致；NaN 位置、Inf 位置与符号核对），任务书 §3.2 |
| 7 | 性能预期 | 各算子 203 例 kernel 中位倍率 ≥0.3 逐例（§3.3）；GPU 基线见任务书三张代表用例表 |
| 8 | 代码架构选型 + 可行性 | 三算子各自单 kernel + tiling 分支；结构阶段复用实数版（int32 类型无关）；数值阶段按"每核一块行带、块内映射填值/搬运"的数据并行方案；已排除：host 侧 CPU 回退（任务书明令禁止）、结构+数值合并单接口（§2.1.1 明令禁止） |
| 9 | 评测来源 | ATK（精度两套）、msprof op_summary（性能 203 例，warmup≥10、采样≥30 取中位）、设备内存查询（内存门槛） |

# 详细设计（required）

## 算子分析

### 数学公式
- CSR→GEBSR：对每个输入存储坐标 `(r, c, v)`，目标块号 `(br = r/R, bc = c/C)`，块内位置 `(r%R, c%C)`；`dir=ROW` 时块内偏移 `(r%R)*C + (c%C)`，`dir=COLUMN` 时 `(c%C)*R + (r%R)`；无输入坐标的块内位置写 complex64 零。
- GEBSR→GEBSC：输入块 `(i, j)` → 输出块列 `j` 内的块行 `i`；块内 R*C 元素按存储位置原样搬运（不转置、不共轭）。
- Cnnz：`cnt_row(i) = #{ j : (A[j*lda+i].real != 0) || (A[j*lda+i].imag != 0), 0<=j<n }`（ROW）；COLUMN 对称；total = 逻辑区域非零总数。

### 支持数据类型
- 数值：complex64（real/imag 双 FP32，GM 侧成员级 float 读写 + 64 位打包搬运）；结构与索引：int32；工作区：字节。

### 支持形状
- csr2gebsr：`m,n ≥ 0`，`R,C ≥ 1`；`mb=ceil(m/R)`、`nb=ceil(n/C)`；`m=0`/`n=0`/`nnz=0` 合法空边界逐项按标杆版本核定并写入接口说明。
- gebsr2gebsc：`mb,nb,nnzb ≥ 0`，`R,C ≥ 1`；空块行/空块列、`nnzb=0`（仍完整写 `nb+1` 个列指针）正确处理。
- cnnz：`m,n ≥ 0`；`m=0`/`n=0` 空逻辑矩阵 total=0、方向输出按长度写 0 或不写；`lda>=max(1,m)`。

## 算子实现

### 实现方案

#### 总体架构与数据流
- 三个独立入口各配 host 校验 + Ascend C kernel；csr2gebsr 内部保持 nnz（结构统计）与数值转换两阶段、两组 kernel：
  - nnz 阶段：只读 `csrRowPtrA/csrColIndA`（不读 `csrValA`），输出 `bsrRowPtrC[mb+1]` 与 `nnzb`（`nnzTotalDevHostPtr` 可为 host/device 指针，或 NULL 时可由 `bsrRowPtrC[mb]-bsrRowPtrC[0]` 恢复）。
  - 数值阶段：读全量 CSR，按块映射写 `bsrValC` 与 `bsrColIndC`。
- 数据流（数值阶段为例）：GM(CSR) → UB（行偏移窗口 + 索引/值 tile）→ 块号计算与块内散射 → GM(bsrValC/bsrColIndC)。gebsr2gebsc 为 GM→UB→GM 的整块搬运；cnnz 为 GM(A tile)→UB 判零归约→GM(counts)。

#### host 侧设计
- **分核策略**：按输出块行/块列满核均分（mb 或 nb 个自然单元，余块尾核处理）；`nnzb=0` 或 `m=0`/`n=0` 直接快路径写零元数据。
- **数据分块和内存优化策略**：CSR 行偏移窗口按核内连续行带驻留 UB；块值搬运按 64 位打包（complex64 单条 uint64 搬运）；workspace 仅存阶段间尺寸表（如核内块计数前缀），复杂度 O(核数)，工作区远小于 112 MiB 上界。
- **tilingkey 规划策略**：dir（ROW/COLUMN）× base（0/1）× action（gebsr2gebsc SYMBOLIC/NUMERIC）编入 tiling key/tiling data，kernel 内分支消隐。
- **数据检测**（对齐任务书 §2.4）：handle/descriptor/dir/action/base/块尺寸/负维度 → INVALID 类错误码；I32 与字节容量溢出（`nnzb*R*C`、`lda*n`、`nb+1` 等）在发生前拒绝；损坏偏移、越界/乱序/重复索引、空必需指针、指针位置与 pointer mode 不符、非法设备指针明确报错；禁止越界、读未初始化内容与静默 CPU 回退。

#### kernel 侧设计
- csr2gebsr 数值阶段（两分支 dir）：
  ```
  每核处理一个块行带：
    CopyIn：本带 CSR 行偏移/列索引/值 → UB
    Compute：逐存储坐标算 (br,bc,块内偏移)，dir 分支决定块内布局
    CopyOut：块值（64 位打包）与块列索引写 GM；带外补零块由尾核清零
  ```
- gebsr2gebsc：每核处理输出一个/一组块列，收集该列块行（SYMBOLIC 只写 bscColPtr/bscRowInd，bscVal 不触碰）；NUMERIC 整块 64 位打包搬运，块内顺序不变。
- cnnz：每核处理一行/列 tile，UB 内按 `(real!=0)||(imag!=0)` 归约计数；总数经 device 归约，host/device 输出按 pointer mode 写回。
- workspace 布局：三算子均只需核间计数前缀表等 O(核数) int32 段，无 O(nnz) 临时。

#### 性能优化要点（终态）
- 结构阶段与实数版同构（复用已合入实现），优化重点在数值搬运与判零归约：64 位打包访存、块内映射去分支化、cnnz 判零用分量或运算避免复数模长计算。实测数字在开发会话 S5 冲刺后按 `results/perf_*.json` 回填本表，未实测前不预填。

## 支持硬件

| 支持的芯片版本 | 涉及 |
|---|---|
| Atlas A2 系列（ascend910b） | ✗（本任务不涉及） |
| Ascend 950PR / 950DT（arch35） | ✓（950PR 正式验收，任务书 §3.1） |

## 算子约束限制
- 仅 complex64 数值类型；不要求转置/共轭、自动微分、稠密输入（cnnz 除外）、其他 dtype（§2.1）。
- csr2gebsr 的 `dir` 只控制块内布局，不是矩阵转置/共轭；gebsr2gebsc 仅一个 `baseIdx` 参数（输入输出统一），不扩展为双 base。
- 所有接口服从 handle 绑定 stream，不内部固定默认 stream；同输入重复调用输出确定性一致。
- 超出 I32 可表示范围的偏移/索引/块数/元素容量明确拒绝，不允许 wraparound。

# 可维可测分析（required）

## 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
|---|---|---|
| 精度标准 | 结构（mb/nb/nnzb/行指针/块列索引）与整数计数逐元素精确一致；搬运值实部虚部逐位一致；NaN 位置、Inf 位置与符号核对；SYMBOLIC 下值缓冲哨兵不变 | 任务书 §3.2；opbase mixed_tolerance_standard 第 0 节（整数/搬运交由任务制定，精确比较） |
| 精度流程 | 三算子各 ATK 固定 200 + 现场随机 800（seed/分布/SHA256 审计），独立 CPU Golden（坐标映射 / 逻辑扫描判零） | 任务书 §3.2/§3.5 |
| 性能标准 | 203 例逐例 GPU Kernel 中位 / NPU Kernel 中位 ≥ 0.3（Event 同流单列参考）；块尺寸 1×1 仅内存操作、倍率不可评估的 7 条按任务书口径单列 | 任务书 §3.3 |
| 内存标准 | NPU 额外峰值 ≤ max(16 MiB, 1.5×同口径 GPU)；输入输出 >500 MiB 时走 1.5×GPU 或 workspace ≤112 MiB 且 ≤L2 路线，提交工作区公式与片上使用证明 | 任务书 §3.4 |

## 测试概览
- 用例：三算子各 ATK 固定 200（含非方阵补齐、显式零跨块、NaN/±Inf、全零块、空维度、lda 填充保护值等 ACC 代表用例）+ 随机 800；非法参数专项（负维度、非正块尺寸、损坏偏移、容量溢出、指针模式不符等）单列统计。
- 性能口径：msprof op_summary，每例 kernel 求和、warmup ≥10 + 正式采样 ≥30 取中位；SYMBOLIC/NUMERIC、ROW/COLUMN、nnz/数值/完整调用分阶段验收。
- 复现入口：task_submission/1 自验证步骤说明（ATK/msprof/内存逐条命令）。

## 兼容性分析
- 公共头 `include/cann_ops_sparse.h` 纯新增三个 complex64 声明组（复数类型 `aclsparseComplex64` 与枚举体系已在公共头定义）；不改既有声明，无 ABI 波及面。
- 与同族实数版（S/D/H/Bh/I）接口并存，参数顺序与对标逐参一致；结构阶段与实数版共享类型无关实现路径，回归覆盖实数版既有用例即可验证未破坏。
- stream/pointer mode 语义与公共体系一致：device 输出跟随 handle stream，host 输出同步可读后返回；重复调用无跨调用状态。
