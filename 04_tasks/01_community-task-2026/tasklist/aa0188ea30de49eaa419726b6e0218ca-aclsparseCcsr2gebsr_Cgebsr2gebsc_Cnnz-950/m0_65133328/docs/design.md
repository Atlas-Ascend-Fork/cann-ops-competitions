# aclsparseCcsr2gebsr、aclsparseCgebsr2gebsc、aclsparseCnnz 算子设计文档

| 项 | 内容 |
|---|---|
| 任务 | 2026 年 12 月社区任务：三个 complex64 稀疏格式算子开发（950） |
| 目标硬件 | Ascend 950PR、Ascend 950DT，`arch35` |
| 实现方式 | 公共 sparse C 接口 + Ascend C SIMT Kernel |
| 代码仓 | `cann/ops-sparse` |
| 贡献者 | `m0_65133328` |

## 1. 需求背景

`ops-sparse` 已提供 CSR 到 GEBSR、GEBSR 到 GEBSC 以及稠密矩阵非零计数的基础实现，
但现有 typed 入口主要面向实数类型。本任务补充 complex64 的公共 ABI 与设备实现，
用于复数块稀疏数据的格式准备。

本任务包含三个接口：

1. `aclsparseCcsr2gebsr_bufferSize`、公共结构统计入口
   `aclsparseXcsr2gebsrNnz`、`aclsparseCcsr2gebsr`；
2. `aclsparseCgebsr2gebsc_bufferSize`、`aclsparseCgebsr2gebsc`；
3. `aclsparseCnnz`。

实现复用仓库中的主机端参数校验、workspace 规划、结构统计和 Kernel 调度框架，
不新建平行工程。

## 2. 接口设计

### 2.1 complex64 ABI

公共头新增独立类型：

```c
typedef struct aclsparseComplex64 {
    float real;
    float imag;
} aclsparseComplex64;
```

该类型占用 8 字节，`real` 与 `imag` 的偏移分别为 0 和 4。现有
`aclsparseComplex` 继续服务 `aclsparseCgtsv2`，两套类型具有相同二进制布局。

### 2.2 CSR 到 GEBSR

```c
aclsparseStatus_t aclsparseCcsr2gebsr_bufferSize(
    aclsparseHandle_t handle, aclsparseDirection_t dir, int m, int n,
    const aclsparseMatDescr_t descrA, const aclsparseComplex64* csrValA,
    const int* csrRowPtrA, const int* csrColIndA, int rowBlockDim,
    int colBlockDim, size_t* pBufferSizeInBytes);

aclsparseStatus_t aclsparseCcsr2gebsr(
    aclsparseHandle_t handle, aclsparseDirection_t dir, int m, int n,
    const aclsparseMatDescr_t descrA, const aclsparseComplex64* csrValA,
    const int* csrRowPtrA, const int* csrColIndA, const aclsparseMatDescr_t descrC,
    aclsparseComplex64* bsrValC, int* bsrRowPtrC, int* bsrColIndC,
    int rowBlockDim, int colBlockDim, void* pBuffer);
```

结构统计继续使用类型无关的 `aclsparseXcsr2gebsrNnz`。块结构由 CSR 存储坐标决定，
显式零仍保留其所在块。`nnzTotalDevHostPtr` 非空时按 handle pointer mode 写回；
为空时可由 `bsrRowPtrC[mb]-bsrRowPtrC[0]` 得到块数。

定义块行 \(r_b=\lfloor r/R\rfloor\)、块列 \(c_b=\lfloor c/C\rfloor\)，其中
\(R\) 和 \(C\) 分别为 `rowBlockDim` 与 `colBlockDim`。输入坐标 \((r,c)\) 写入
GEBSR 块 \((r_b,c_b)\)。块内偏移由 `dir` 决定：`ROW` 使用
\((r\bmod R)C+(c\bmod C)\)，`COLUMN` 使用
\((c\bmod C)R+(r\bmod R)\)。没有输入坐标的块内位置写 complex64 零。

### 2.3 GEBSR 到 GEBSC

```c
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

输入块 \((i,j)\) 输出到块列 \(j\)，输出块行索引为 \(i\)。每个块保持原有尺寸和
块内字节顺序。`SYMBOLIC` 只写 `bscColPtr` 与 `bscRowInd`，不修改 `bscVal`；
`NUMERIC` 同时写结构和块值。输入、输出的索引统一使用 `baseIdx`。

### 2.4 complex64 非零计数

```c
aclsparseStatus_t aclsparseCnnz(
    aclsparseHandle_t handle, aclsparseDirection_t dirA,
    int m, int n, const aclsparseMatDescr_t descrA,
    const aclsparseComplex64* A, int lda,
    int* nnzPerRowColumn, int* nnzTotalDevHostPtr);
```

矩阵按列主序存放，元素 \((i,j)\) 的地址为 \(A[j\cdot\mathrm{lda}+i]\)。
逻辑区域是 \(0\leq i<m,\ 0\leq j<n\)，填充区 \(m\leq i<\mathrm{lda}\)
不参与计数。

complex64 的非零条件为：

$$
(\mathrm{real}\neq0)\lor(\mathrm{imag}\neq0)
$$

比较遵循 IEEE 浮点语义。有符号零视为零，NaN 和无穷计为非零。总计数为逻辑区域
中满足该条件的元素数。`dirA=ROW` 输出 \(m\) 个行计数，`dirA=COLUMN` 输出
\(n\) 个列计数。

## 3. Host 设计

### 3.1 参数校验

三个接口统一校验 handle、矩阵描述符、方向、action、索引基址、维度、块尺寸和
必需指针。描述符仅接受 `ACL_SPARSE_MATRIX_TYPE_GENERAL` 与 0/1 索引基址。
维度、块数、`mb+1`、`nb+1`、块值元素数和对应字节数使用 64 位中间量检查，
超过接口可表示范围时返回 `ACL_SPARSE_STATUS_INVALID_VALUE`。

workspace 查询写入 host `size_t`。执行调用使用调用方按查询值分配的 workspace；
handle 绑定 stream，所有 Kernel、清零和数据拷贝提交到该 stream。

### 3.2 流与同步

CSR 到 GEBSR 保持“查询、结构统计、数值转换”三个阶段。结构统计与转换均在绑定
stream 上执行。`nnzTotalDevHostPtr` 为 device 指针时保持异步；为 host 指针时，
调用方可按设备流语义同步后读取。Count 的 host 总数模式在返回前同步，保证总数
可读。

### 3.3 空输入

- `m=0` 时 CSR 到 GEBSR 写 `bsrRowPtrC[0]=baseC`，块数为 0；
- `nb=0` 或 `nnzb=0` 时 GEBSC 写完整的 `bscColPtr`，所有项等于 `baseIdx`；
- Cnnz 在 `m=0` 或 `n=0` 时写总计数 0；方向对应输出长度大于 0 时，将全部输出写 0。

## 4. Kernel 设计

### 4.1 CSR 到 GEBSR

结构阶段沿用现有 marker、块行计数和多核前缀和：每个块行扫描其 CSR 存储列，
记录出现过的列块，构造严格递增的 `bsrColIndC`，前缀和生成 `bsrRowPtrC`。

数值阶段沿用二分查找块内输入坐标的方案。Dispatcher 增加 8 字节值宽分支，
以 `uint64_t` 承载完整 complex64 元素，实部和虚部作为一个整体搬运。这样有限值、
显式零、NaN、Inf 和填充零都保持正确位置与二进制内容。

### 4.2 GEBSR 到 GEBSC

结构阶段沿用 stripe 列直方图、列前缀和和 scatter 流水线。每块记录的块行号按
输出块列聚集，输出行索引严格递增。

数值阶段复用字节级块搬运路径，值宽为 8 字节。direct-copy 模式按块整体拷贝，
不改变块内布局，不执行转置、共轭或数值过滤。`SYMBOLIC` 分支不写值缓冲。

### 4.3 Cnnz

每个 SIMT 线程处理一个行方向计数单元；列方向由 warp 协作扫描一列并归约。complex64
元素在相邻两个 `float` 上读取，分别与零比较后取逻辑或。Kernel 将行或列计数
写入设备数组，并在 warp 级汇总后原子累加到总计数。

## 5. 支持范围与错误码

| 项 | 约定 |
|---|---|
| 数据类型 | complex64，交错布局 `{real, imag}` |
| 描述符 | GENERAL，base 0/1 |
| 块尺寸 | 正 I32，行、列块尺寸可不同 |
| 方向 | ROW、COLUMN |
| action | SYMBOLIC、NUMERIC |
| pointer mode | HOST、DEVICE |

| 场景 | 状态码 |
|---|---|
| handle 为空 | `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` |
| 参数、维度或必需指针非法 | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 描述符类型不受支持 | `ACL_SPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED` |
| workspace 不足 | `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES` |
| Kernel 入队或设备执行失败 | `ACL_SPARSE_STATUS_EXECUTION_FAILED` |

## 6. 测试设计

### 6.1 精度

三个算子分别执行固定 200 例和随机 800 例官方 ATK 用例。CPU Golden 独立构造：

- CSR 到 GEBSR 直接按存储坐标分组，生成行指针、块列索引和块值；
- GEBSR 到 GEBSC 按输入块列分组，NUMERIC 按块位置搬运值；
- Cnnz 独立扫描列主序逻辑区域，按复数非零规则累计行列计数和总数。

结构、搬运值和整数计数采用精确比较。特殊值检查 NaN 所在位置、Inf 位置与符号；
符号零按任务定义计为零。非法参数用例单独统计，不混入普通精度通过率。

### 6.2 性能

使用三份随任务提供的 203 条冻结性能清单。每个阶段预热不少于 10 次，正式采样
不少于 30 次，对同一调用内全部设备 Kernel 求和后取中位数。可评估阶段满足

$$
\frac{T_{\mathrm{GPU,Kernel}}}{T_{\mathrm{NPU,Kernel}}}\geq0.3
$$

Event 耗时单独记录，仅作参考。

### 6.3 内存

记录输入就绪基线、全过程峰值和额外峰值。NPU 额外峰值不超过
\(\max(16\ \mathrm{MiB},1.5T_{\mathrm{GPU,extra}})\)。输入输出物理存储超过
500 MiB 时补充总峰值比较；或按任务书使用不超过 112 MiB 且不超过设备 L2 容量的
workspace 证明。报告 workspace 查询值、实际分配值、对齐开销和 100 轮释放回收结果。

## 7. 兼容性与交付

新增类型和接口不修改现有实数 typed 入口的签名与语义。公共头、实现、导出符号、
API 文档和测试工程保持一致。交付包含三个算子实现、三套精度与性能工程、内存材料、
自验步骤、精度/性能/内存报告及原始日志。
