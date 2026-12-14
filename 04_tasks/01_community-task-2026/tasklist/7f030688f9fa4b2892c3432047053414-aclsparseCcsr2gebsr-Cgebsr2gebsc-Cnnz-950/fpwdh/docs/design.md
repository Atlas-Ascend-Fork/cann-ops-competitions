# 需求背景（required）

## 需求来源

本设计文档对应 2026 年 12 月 CANN 社区任务「aclsparseCcsr2gebsr、aclsparseCgebsr2gebsc、aclsparseCnnz 算子开发（950）」。

- 任务中心：<https://www.hiascend.com/activities/task-center/details/7f030688f9fa4b2892c3432047053414>
- 任务书：`aclsparseCcsr2gebsr_Cgebsr2gebsc_Cnnz_950_task_doc.md`（随任务下发）
- 合入仓：`cann/ops-sparse`，<https://gitcode.com/cann/ops-sparse>
- 硬件：昇腾 950PR / 950DT；功能、性能、精度、内存均在 950PR 正式验收
- 软件基线：CANN `9.2.0-beta.2`、PyTorch `2.10.0`、torch_npu `2.10.0.post6`；GPU 对标 cuSPARSE（CUDA Toolkit 12.6.3）
- 验收工具：官方 ATK，<https://gitcode.com/AscendTest/ATK>

## 背景介绍

### 算子来源与对标接口

本任务在 950 平台使用 Ascend C 实现 complex64 稀疏格式转换与统计，对标 cuSPARSE：

| 算子 | 对标接口 | 交付能力 |
| --- | --- | --- |
| `aclsparseCcsr2gebsr` | `cusparseCcsr2gebsr_bufferSize`、`cusparseXcsr2gebsrNnz`、`cusparseCcsr2gebsr` | 工作区查询、非空块统计、数值转换 |
| `aclsparseCgebsr2gebsc` | `cusparseCgebsr2gebsc_bufferSize`、`cusparseCgebsr2gebsc` | 工作区查询、SYMBOLIC/NUMERIC 转换 |
| `aclsparseCnnz` | `cusparseCnnz` | 逐行/逐列非零计数与总数返回 |

### 现有实现与源码路径分析

| 组件 | 现状 | 本任务需要补齐的能力 |
| --- | --- | --- |
| `cann/ops-sparse` | `sparse/csr2gebsr/arch35/` 已有 `csr2gebsr.h`、`csr2gebsr_host.cpp`、`csr2gebsr_kernel.cpp` 等 FP32/FP16/BF16 实现；`sparse/gebsr2gebsc/arch35/`、`sparse/nnz/arch35/` 已有对应目录；公共头已声明 `aclsparseScsr2gebsr_*`、`aclsparseXcsr2gebsrNnz` 等，尚无 complex64 版本 | 在既有目录新增 complex64 host/kernel 分支与公共声明/导出；保持共用 handle/descriptor/direction/action/base/status 体系；补充 complex64 的 bufferSize/Nnz/转换/计数能力 |
| 公共复数 ABI | `include/cann_ops_sparse.h` 已有 `aclsparseComplex`（成员 `x`/`y`，8 字节，偏移 0/4），并已被 Cgtsv2 等接口使用 | 按任务书在公共头统一定义 `aclsparseComplex64`（成员 `real`/`imag`，8 字节，偏移 0/4，含布局断言）；与既有 `aclsparseComplex` 通过匿名 union 命名视图保证二进制一致，二者可零拷贝互操作 |
| 测试与构建 | `test/` 下按算子分目录；`build.sh` 统一构建 | 新增 `test/csr2gebsr`、`test/gebsr2gebsc`、`test/nnz` 的 complex64 UT/ST；ATK 三套验收工程 |

### 参数与语义分析

**CSR→GEBSR**：输入 `A` 为 `m×n` 通用 CSR；输出逻辑尺寸 `mb*rowBlockDim × nb*colBlockDim`，`mb=ceil(m/rowBlockDim)`、`nb=ceil(n/colBlockDim)`。尾部不足整块的行/列以 complex64 零填充。输出块存在性由输入 CSR 的**存储坐标**决定：显式零仍是存储坐标，不能因数值为零丢弃所在块；同一块内多个输入值分别写入对应位置，不做加法归并。`dir` 只控制块内元素的 ROW/COLUMN 主序，不改变块坐标，也不是转置/共轭。输入可为非方阵，`rowBlockDim`、`colBlockDim` 可不同且必须为正。`nnz` 阶段只依赖 `csrRowPtrA`/`csrColIndA`，不读取 `csrValA`；`nnzb` 为块数而非标量 nnz。

**GEBSR→GEBSC**：输入块网格 `mb×nb`、`nnzb` 个块、块尺寸 `R×C`；输出按块列 `j` 归组，输出行索引为 `i`。`SYMBOLIC` 只写 `bscColPtr`/`bscRowInd`，`bscVal` 保持调用前内容不变；`NUMERIC` 同时写结构和值，值按块内存储位置原样搬运。每个存储块（含全零块）都必须出现在输出中。只有一个 `baseIdx` 参数，同时解释输入并定义输出基数。

**Cnnz**：`m×n` complex64 稠密矩阵按列主序存储，`lda >= max(1,m)`，元素 `(i,j)` 地址为 `A[j*lda+i]`；`m <= i < lda` 为填充，不参与统计。`ROW` 输出 `m` 个行计数，`COLUMN` 输出 `n` 个列计数，另返回逻辑矩阵非零总数。复数非零判定固定为 `real != 0 || imag != 0`（IEEE 比较：`±0` 视为零；任一分量 NaN 计为非零；Inf 计为非零）。

# 需求分析（required）

## 需求描述

在 `cann/ops-sparse` 新增三个 complex64 公共接口：`aclsparseCcsr2gebsr_bufferSize` / `aclsparseXcsr2gebsrNnz` / `aclsparseCcsr2gebsr`、`aclsparseCgebsr2gebsc_bufferSize` / `aclsparseCgebsr2gebsc`、`aclsparseCnnz`；实现对应 Ascend C kernel、构建、UT/ST、ATK 验收工程与文档，保证句柄绑定 stream、错误码、workspace 与内存语义符合任务书。

## 需求拆解

1. **公共 ABI**：复用 `aclsparseComplex`/`aclsparseComplex64`、`aclsparseAction_t`、`aclsparseDirection_t`、`aclsparseMatDescr_t`、`aclsparseIndexBase_t`；新增 6 个函数声明与导出；容量/字节计算全部用 64 位中间量并拒绝 I32 溢出。
2. **Ccsr2gebsr 三阶段**：`bufferSize` 主机查询；`Nnz` 结构统计 + 前缀和；`Ccsr2gebsr` 数值搬运 + 尾部补零 + `dir` 块内布局；支持 baseA/baseC 四种组合、非方阵、矩形块、显式零、空行/空矩阵。
3. **Cgebsr2gebsc**：计数排序按块列重组；`SYMBOLIC` 保护 `bscVal`；`NUMERIC` 原样搬运块值；`baseIdx` 统一输入输出；空块列/空块行/`nnzb=0` 正确写指针。
4. **Cnnz**：列主序扫描、跳过填充、复数判零、`ROW`/`COLUMN` 两种输出、Host/Device 两种总数指针模式、整数精确计数与溢出拒绝。
5. **性能/内存**：三个算子各 203 条冻结性能用例；`Kernel 中位比 >= 0.3`（块尺寸 1×1 的 7 条用例按任务书标注不可评估）；workspace/L2 与内存公式举证。
6. **测试**：每个算子 ATK 固定 200 + 随机 800；ACC-001/002/003 场景；特殊值（显式零、NaN/Inf 分量、混合有限值）；非法参数与容量不足。

### 外部接口设计与调用方式

六个 public C 接口与调用顺序（bufferSize → Nnz → 转换、SYMBOLIC/NUMERIC、Cnnz）见“详细设计-接口设计”。调用方式为公共 C 接口直调（ACLNN 风格），由 handle 绑定设备与 stream。

### 内部接口模块

Host 公共校验/容量与溢出检查/workspace 规划、Device 格式转换 kernel、Cnnz 计数 kernel、公共复数 ABI/枚举复用；模块间以 descriptor、handle/stream、状态码交互。

### 算子模型设计（Ascend C 算子原型）

本任务为 ops-sparse 公共 C ABI 算子，不注册 Ascend C 自定义算子原型与算子信息库；算子原型即六个 C 函数声明，参数顺序与 cuSPARSE 对标接口按数据类型命名规则对齐。


# 详细设计（required）

## 算子分析

### 数学定义

**Ccsr2gebsr**：对每个存储项 `(i, j, v)`（`i` 行、`j` 列、complex64 值 `v`），块坐标

$$
b_r = \left\lfloor i/R \right\rfloor,\quad b_c = \left\lfloor j/C \right\rfloor,\quad
\text{dir}=\text{ROW}:\ p = (i \bmod R)\cdot C + (j \bmod C),\quad
\text{dir}=\text{COLUMN}:\ p = (j \bmod C)\cdot R + (i \bmod R)
$$

$$
\text{bsrValC}[b_r, b_c, p] = v
$$

未映射的块内位置写复数零；块存在当且仅当至少一个输入存储项映射到该块。

**Cgebsr2gebsc**：对每个输入块 `(i, j)`，输出块列 `j` 中追加块行 `i`，并原样搬运 `R*C` 个 complex64 值：

$$
\text{bscColPtr}[j] = \text{base} + \sum_{j' < j} \text{count}(j'),\quad
\text{bscRowInd}[\text{pos}] = i,\quad
\text{bscVal}[\text{pos}\cdot R\cdot C + p] = \text{bsrVal}[b(i,j), p]
$$

**Cnnz**：对逻辑区域 `0<=i<m, 0<=j<n`：

$$
\text{nz}(i,j) = \left[\text{Re}(A[j\cdot lda+i]) \ne 0 \lor \text{Im}(A[j\cdot lda+i]) \ne 0\right]
$$

`ROW` 输出 `rowCnt[i] = Σ_j nz(i,j)`；`COLUMN` 输出 `colCnt[j] = Σ_i nz(i,j)`；total 为全区域计数和。

### 支持数据类型与形状

- 值类型：`complex64`（`aclsparseComplex64`，双 FP32 分量，8 字节，偏移 0/4）。
- 索引/指针：`int32`；`m,n,mb,nb,nnzb,R,C,lda` 为 I32 标量，计算中间量用 `int64` 防溢出。
- 描述符：`GENERAL`，base 0/1；CSR 行内列索引严格递增且唯一；GEBSR 块列索引行内严格递增且唯一；输出 GEBSC 块行索引严格递增且唯一。
- 块尺寸为正，`R != C` 合法；`m%R != 0`、`n%C != 0` 的尾块补零；空矩阵/空行/空块列/`nnzb=0` 合法。

## 接口设计

### 公共复数 ABI

在 `include/cann_ops_sparse.h` 统一定义并按任务书要求提供布局断言：

```cpp
typedef struct aclsparseComplex64 {
    union {
        struct { float real; float imag; };  // 任务书要求命名
        struct { float x;    float y;    };  // 与既有 aclsparseComplex 命名兼容
    };
} aclsparseComplex64;

static_assert(sizeof(aclsparseComplex64) == 8, "complex64 must be 8 bytes");
static_assert(offsetof(aclsparseComplex64, real) == 0, "real offset 0");
static_assert(offsetof(aclsparseComplex64, imag) == 4, "imag offset 4");
```

- 匿名 union + 匿名 struct 在 C11/GNU C 与 C++ 中均受主流编译器支持；若目标分支编译选项不允许匿名 struct，则退化为 `aclsparseComplex64 { float real, imag; }`，并用 `memcpy`/布局断言的适配函数与既有 `aclsparseComplex` 互转，成员偏移与总大小保持不变。
- 新 complex64 接口统一使用 `aclsparseComplex64`；既有 Cgtsv2/SpMM 等接口继续使用 `aclsparseComplex_t`，两者二进制布局一致，可零拷贝互操作，不产生第二套数据布局。

### Ccsr2gebsr

```cpp
aclsparseStatus_t aclsparseCcsr2gebsr_bufferSize(
    aclsparseHandle_t handle, aclsparseDirection_t dir, int m, int n,
    const aclsparseMatDescr_t descrA,
    const aclsparseComplex64* csrValA, const int* csrRowPtrA, const int* csrColIndA,
    int rowBlockDim, int colBlockDim, size_t* pBufferSizeInBytes);

aclsparseStatus_t aclsparseXcsr2gebsrNnz(
    aclsparseHandle_t handle, aclsparseDirection_t dir, int m, int n,
    const aclsparseMatDescr_t descrA, const int* csrRowPtrA, const int* csrColIndA,
    const aclsparseMatDescr_t descrC, int* bsrRowPtrC,
    int rowBlockDim, int colBlockDim, int* nnzTotalDevHostPtr, void* pBuffer);

aclsparseStatus_t aclsparseCcsr2gebsr(
    aclsparseHandle_t handle, aclsparseDirection_t dir, int m, int n,
    const aclsparseMatDescr_t descrA,
    const aclsparseComplex64* csrValA, const int* csrRowPtrA, const int* csrColIndA,
    const aclsparseMatDescr_t descrC,
    aclsparseComplex64* bsrValC, int* bsrRowPtrC, int* bsrColIndC,
    int rowBlockDim, int colBlockDim, void* pBuffer);
```

- 查询使用 `size_t*`；若适配层对接 `int*` 历史接口，须在窄化前校验范围并拒绝溢出。
- `m=0/n=0/nnz=0` 的空指针边界逐项按固定版本核对并写入接口说明。
- `Nnz` 的 `nnzTotalDevHostPtr` 支持 host/device 两种位置（按 handle pointer mode）；为空指针时可用 `bsrRowPtrC[mb]-bsrRowPtrC[0]` 恢复块数，同步行为按冻结版本说明。
- 容量：`bsrRowPtrC` 长度 `mb+1`，`bsrColIndC` 长度 `nnzb`，`bsrValC` 容量 `nnzb*R*C`。

### Cgebsr2gebsc

```cpp
aclsparseStatus_t aclsparseCgebsr2gebsc_bufferSize(
    aclsparseHandle_t handle, int mb, int nb, int nnzb,
    const aclsparseComplex64* bsrVal, const int* bsrRowPtr, const int* bsrColInd,
    int rowBlockDim, int colBlockDim, size_t* pBufferSizeInBytes);

aclsparseStatus_t aclsparseCgebsr2gebsc(
    aclsparseHandle_t handle, int mb, int nb, int nnzb,
    const aclsparseComplex64* bsrVal, const int* bsrRowPtr, const int* bsrColInd,
    int rowBlockDim, int colBlockDim,
    aclsparseComplex64* bscVal, int* bscRowInd, int* bscColPtr,
    aclsparseAction_t copyValues, aclsparseIndexBase_t baseIdx, void* pBuffer);
```

- 一个 `baseIdx` 同时解释输入并定义输出；不得拆成输入/输出两个基数。
- `SYMBOLIC` 下 `bscVal` 必须保持原内容；`bsrVal` 的合法空指针规则按标杆版本确认。`nnzb=0` 仍完整写 `nb+1` 个列指针。

### Cnnz

```c
aclsparseStatus_t aclsparseCnnz(
    aclsparseHandle_t handle, aclsparseDirection_t dirA,
    int m, int n, const aclsparseMatDescr_t descrA,
    const aclsparseComplex64* A, int lda,
    int* nnzPerRowColumn, int* nnzTotalDevHostPtr);
```

- `nnzPerRowColumn` 为设备输出，容量至少为 `m`（ROW）或 `n`（COLUMN）。
- `nnzTotalDevHostPtr` 支持 Host/Device 两种模式，位置须与 handle 当前 pointer mode 一致；Host 输出需同步至数据可读，Device 输出跟随 handle stream。
- `m=0/n=0` 仍需检查输出长度与零计数语义；总数超过 `INT32_MAX` 前以明确错误拒绝，不允许回绕。

## 算子实现

### 总体架构

```mermaid
flowchart LR
    A[调用方] --> B[bufferSize 查询]
    B --> C[workspace 分配]
    A --> D[aclsparseXcsr2gebsrNnz]
    D --> E[块行计数 / 行内块列去重 / 前缀和]
    E --> F[bsrRowPtrC + nnzb]
    F --> G[aclsparseCcsr2gebsr]
    G --> H[块值零初始化 + 按 dir 搬运]
    A --> I[aclsparseCgebsr2gebsc]
    I --> J[按块列计数排序 + 结构写出 + 可选值搬运]
    A --> K[aclsparseCnnz]
    K --> L[列主序扫描 + 复数判零 + 行/列/总数归约]
```

### Host 侧设计

1. **公共校验**：handle/descriptor/指针非空；矩阵类型 GENERAL；base ∈ {0,1}；`m,n,mb,nb,nnzb >= 0`；`R,C > 0`；`lda >= max(1,m)`；方向/action 合法；设备一致；容量与字节计算使用 `int64` 并拒绝 I32 溢出。
2. **workspace 规划**：
   - `Ccsr2gebsr`：`Nnz` 阶段以 `bsrRowPtrC` 暂存逐块行计数，workspace 仅放跨核前缀和/长行调度控制结构；上界按 `mb+1` 与核数计算并 128B 对齐。转换阶段不额外需要大缓冲（输出先清零后写入）。
   - `Cgebsr2gebsc`：workspace 放块列计数与前缀和（`nb+1`）及核间偏移；`SYMBOLIC/NUMERIC` 共用。
   - `Cnnz`：小 `m` 时 UB 内行计数；大 `m` 时使用设备全局行计数缓冲（`4*m` 字节）+ 核间总和；`COLUMN` 仅需 `n` 个计数。
3. **stream 与 pointer mode**：所有执行服从 handle 绑定 stream；`nnzTotalDevHostPtr` 按 pointer mode 处理，Host 模式执行必要的同步/回读，Device 模式异步写设备；不得静默 CPU 回退。
4. **错误释放**：异常路径释放临时资源；跨流依赖用事件管理。

### Kernel 侧设计

**1. Ccsr2gebsr**

- **Nnz 阶段**：
  - 以块行为单位并核；对每个块行，读取其覆盖的 CSR 行区间，将列索引映射为块列 `j/C`；因 CSR 行内列索引严格递增，块列序列非递减，采用相邻比较去重得到该块行的非空块列集合，计数写入 `bsrRowPtrC[br+1]`。
  - 对 `bsrRowPtrC` 做跨核前缀和（含 baseC），把每块行的块列写偏移回填；同时写出 `bsrColIndC` 的块列索引（严格递增）与 `nnzb`。
  - `Nnz` 不读取 `csrValA`；`nnzTotalDevHostPtr` 为空时以 `bsrRowPtrC[mb]-bsrRowPtrC[0]` 可恢复。
- **转换阶段**：
  - 先对整个 `bsrValC` 容量做向量化复数零初始化（尾部块与未映射位置保持零）。
  - 对每个存储项 `(i,j,v)`：`br=i/R`、`bc=j/C`，从 `bsrRowPtrC` 二分/线性定位该块在 `bsrColIndC` 中的位置，按 `dir` 计算块内偏移 `p`，写 `bsrValC[blockPos*R*C + p]`；同一块内不同 `(i,j)` 位置互不冲突。
  - 行内列索引有序，块列查找可复用行内游标，避免逐元素二分。
- **边界**：`m%R`/`n%C` 尾块补零；`nnzb=0` 仅写 `bsrRowPtrC`；显式零仍生成块。

**2. Cgebsr2gebsc**

- **结构阶段（SYMBOLIC 与 NUMERIC 共用）**：读取 `bsrRowPtr`/`bsrColInd`，按块列 `j` 做直方图计数；前缀和得到 `bscColPtr`（含 base）；稳定计数排序把每个块 `(i,j)` 的块行 `i` 写入 `bscRowInd`，同时记录每块源的块索引 `pos`，保证输出块行在同一块列内严格递增。
- **值阶段（仅 NUMERIC）**：按 `pos` 将源块 `R*C` 个 complex64 值原样搬运到 `bscVal`；不转置、不共轭、不重排块内元素。`SYMBOLIC` 完全不触碰 `bscVal`。
- **边界**：`nnzb=0` 写满 `nb+1` 个列指针；空块行/空块列不产生元素；全零块仍保留。

**3. Cnnz**

- 以列为单位并核，按 `A[j*lda+i]` 的列主序连续读取；向量化读取实部/虚部，按 `(re != 0) || (im != 0)` 生成 0/1 掩码；填充区 `i>=m` 不读取/不计数。
- `COLUMN`：每列掩码求和得到 `colCnt[j]`，同时累加 total。
- `ROW`：小 `m`（行计数可驻留 UB/寄存器）时在核内维护行计数，核间合并；大 `m` 时按列 tile 扫描并对行计数做设备侧原子加（整数加法精确，确定性），total 单独全局累加；两种路径均保证逐行/逐列输出精确。
- 特殊值：NaN 分量按 IEEE `!=` 计为非零；`±0` 计为零；Inf 计为非零；输入与填充区二进制表示不变。

### 内存与布局核算

| 算子 | 物理存储下界（任务书口径） | workspace 计算 |
| --- | --- | --- |
| Ccsr2gebsr | 输入 `8*nnz + 4*(m+1) + 4*nnz`；输出 `8*nnzb*R*C + 4*(mb+1) + 4*nnzb`，另计 `nnzb` 输出 | `4*(mb+1)` 计数暂存（复用 bsrRowPtrC）+ 跨核前缀和 `O(核数×mb/核数)` + 对齐余量；转换阶段无额外大缓冲 |
| Cgebsr2gebsc | 输入 `8*nnzb*R*C + 4*(mb+1) + 4*nnzb`；NUMERIC 输出 `8*nnzb*R*C + 4*(nb+1) + 4*nnzb` | `4*(nb+1)` 计数 + 稳定排序偏移 + 核间前缀和；SYMBOLIC 值缓冲不参与 |
| Cnnz | A 为 `8*lda*n`；输出 `4*(方向长度+1)` | `ROW` 大 m：`4*m` 全局行计数 + 总和；`COLUMN`：`4*n`；含对齐与核 scratch |

### 与标杆实现的对比

| 维度 | cuSPARSE（CUDA 12.6.3） | 本设计 | 差异与原因 |
| --- | --- | --- | --- |
| 阶段划分 | bufferSize → Nnz → 转换 | 相同三阶段，结构/数值严格分离 | 任务书要求 `Nnz` 不读取值；便于结构复用与容量规划 |
| 块结构判定 | 由存储坐标决定 | 相同；显式零保留块 | 与 cuSPARSE 语义对齐，避免数值过滤 |
| 块内布局 | `dir` 控制 ROW/COLUMN 主序 | 相同；不转置、不共轭 | 任务书明确 `dir` 仅控制块内存储位置 |
| SYMBOLIC | 只写结构，值缓冲不变 | 相同，并以哨兵测试保护 | 避免误写调用方值缓冲 |
| 能力边界 | complex64 系列 | 仅 GENERAL、complex64、base 0/1；不支持转置/共轭/自动微分 | 按任务书范围收敛 |

参考源码：任务书给出的 cuSPARSE 对应接口；本任务实现拟落在 `sparse/csr2gebsr/arch35/`、`sparse/gebsr2gebsc/arch35/`、`sparse/nnz/arch35/`，公共声明位于 `include/cann_ops_sparse.h`。


## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Ascend 950PR / 950DT（arch35） | √ |

## 算子约束限制

- 仅支持 GENERAL 描述符、base 0/1、`complex64` 值类型；不支持转置/共轭、其它 dtype、自动微分、稠密矩阵输入。
- CSR 行内列索引严格递增且唯一；块列/块行输出严格递增且唯一；输入结构损坏明确报错。
- 所有必需指针非空；容量不足、设备不一致、索引越界、I32/字节乘积溢出明确拒绝；不允许越界写、读未初始化内容或静默 CPU 回退。
- `Cnnz` 的方向、pointer mode 与总数指针位置必须匹配；总数溢出拒绝。

# 可维可测分析

## 精度标准/性能标准/内存标准

| 验收标准 | 要求 | 标准来源 |
| --- | --- | --- |
| 精度 | 结构与整数输出逐元素完全一致；complex64 搬运值逐位比较实部/虚部；NaN 位置、Inf 位置与符号单列；填充零按数值零检查并报告零符号；SYMBOLIC 保护值逐字节不变 | 任务书 3.2 节；混合容差标准第 0 节（整数/搬运精确比较） |
| 性能 | 三个算子各 203 条冻结用例；每次调用全部 kernel 求和，≥30 次采样中位、预热 ≥10；可计算倍率的用例满足 `GPU Kernel 中位 / NPU Kernel 中位 >= 0.3`；1×1 块 7 条用例按任务书标注不可评估；报告 Event 参考 | 任务书 3.3 节；cuSPARSE 12.6.3 |
| 内存 | 额外峰值 `<= max(16 MiB, 1.5 × GPU 对照)`；I/O >500 MiB 走“峰值比 ≤1.5”或“workspace ≤112 MiB 且 ≤L2”路线；分算子提交公式/上界/查询字节与实际分配 | 任务书 3.4 节；L2 112 MiB |
| 设备执行 | 三个算子的转换与计数均在 NPU；同输入重复调用结构/搬运值/计数一致 | 任务书 2.1/2.2 节 |

> 设计阶段仅冻结口径；实测数据在 `task_submission/2.1~4.2` 中提交。

## 测试设计

1. **ATK 套件**：每算子固定 200（`test_cases/<op>/accuracy_fixed_200.json`）+ 随机 800（`accuracy.yaml`）；逐例保存配置、seed、生成命令、JSON SHA256、独立 CPU Golden 与原始日志。
2. **代表场景**：
   - Ccsr2gebsr：ACC-001 非方阵双边补齐与矩形块（`m=5,n=7,R=2,C=3,dir=ROW`，baseA/baseC=0/1）；ACC-002 显式零跨块及空块行（含 NaN/Inf 块，`dir=COLUMN`，base=1/0）；ACC-003 块内多坐标与方向交叉（`m=11,n=6,R=4,C=2`，ROW/COLUMN 双跑，base=1/1）。
   - Cgebsr2gebsc：ACC-001 矩形块列聚集（`mb=4,nb=5,nnzb=7,R=2,C=3`，NUMERIC）；ACC-002 单块列边界与仅结构（`mb=5,nb=1,nnzb=3`，SYMBOLIC 保护字节）；ACC-003 特殊值全零块混合映射（`mb=3,nb=4,nnzb=5`，NUMERIC）。
   - Cnnz：ACC-001 非方阵与列填充（`m=5,n=3,lda=8`，ROW/COLUMN）；ACC-002 复数零与非有限值（`m=4,n=6,lda=7`）；ACC-003 空维度及边界规模（`(0,9),(7,0),(1,1)`）。
3. **专项**：空结构完整指针、尾部补零、显式零保留、块内方向、base 四组合、SYMBOLIC 哨兵、pointer mode 错配、I32 溢出拒绝、容量不足、输入/填充区不变、重复调用确定性、跨流与异常释放。
4. **设备路由**：ATK 直接调用公共接口；GPU 端 cuSPARSE 同输入同属性采集，输入 SHA256 校验。

## 兼容性分析

- 复用既有 `aclsparseComplex` 与枚举/描述符体系；新增 complex64 符号与既有 FP32/FP16/BF16 实现并存，不修改既有声明 ABI。
- 共享 `aclsparseXcsr2gebsrNnz` 的行为变更须回归既有 FP32 调用；实现上将 complex64 与既有精度分支隔离，避免影响已有路径。
- 构建体系沿用 `build.sh` 与 950 架构目录；文档更新 `docs/zh/api_list.md`。

- 本任务在 ops-sparse 公共 C ABI 层实现，不新增 ops-math 算子原型/算子信息库条目；调用框架为公共 C 接口直调（ops-sparse）。

## 风险与应对

| 风险 | 影响 | 应对 |
| --- | --- | --- |
| 块结构统计与数值阶段混合 | 违反任务书三阶段要求 | 独立 `Nnz` 接口，仅依赖行列索引；转换阶段只读值 |
| 显式零被误过滤 | 结构错误 | 以存储坐标决定块；UT 覆盖显式零唯一块 |
| 大 m 的 ROW 计数原子冲突 | 性能下降 | 小 m 用 UB 行计数；大 m 分块原子加，整数精确且可控 |
| 尾部块/非整除尺寸 | 越界或漏零 | 统一 `ceil` 与块内偏移公式，UT 覆盖 `m%R!=0`、`n%C!=0` |
| I32/字节溢出 | 内存破坏 | 全部容量用 int64 计算，超限返回明确错误 |

## 交付件与合入计划

| 交付项 | 内容 |
| --- | --- |
| ops-sparse | 6 个 complex64 接口声明/导出、三个目录的 host/kernel/tiling、构建、UT/ST、API 文档 |
| 验收材料 | 三套 ATK 固定/随机工程、独立 CPU Golden、比较插件、性能/内存采集与报告 |
| PR 计划 | 设计文档 PR（本文件）→ 开发/自验 → 代码 PR 合入 `cann/ops-sparse` |

## 附录：修订记录

| 日期 | 版本 | 说明 |
| --- | --- | --- |
| 2026-12-09 | v1.0.0 | 初版：三算子语义、ABI、kernel、测试与验收口径 |