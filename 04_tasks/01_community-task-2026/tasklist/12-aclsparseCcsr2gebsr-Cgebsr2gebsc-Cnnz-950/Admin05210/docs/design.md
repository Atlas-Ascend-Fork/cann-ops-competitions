# aclsparseCcsr2gebsr、aclsparseCgebsr2gebsc、aclsparseCnnz 算子设计文档

> 依据《aclsparseCcsr2gebsr、aclsparseCgebsr2gebsc、aclsparseCnnz 算子开发（950）任务书》编写，目标交付仓：`https://gitcode.com/cann/ops-sparse`（面向昇腾 Ascend 950 `arch35` 平台，涵盖 950PR / 950DT 运行支持，在 950PR 上完成功能、精度、性能与内存正式验收）。

---

# 1. 需求背景

## 1.1 需求来源

本需求来源于 CANN 2026 年 12 月社区任务《aclsparseCcsr2gebsr、aclsparseCgebsr2gebsc、aclsparseCnnz 算子开发（950）》。单精度复数（`complex64`）稀疏格式转换与非零统计是科学计算、电磁仿真、信号处理及块稀疏神经网络建模中的基础数据准备原语：

- **`aclsparseCcsr2gebsr`**：对标 `cusparseCcsr2gebsr_bufferSize`、`cusparseXcsr2gebsrNnz`、`cusparseCcsr2gebsr`，将具有局部块结构的 `complex64` 标量 CSR 矩阵组织为通用矩形块 CSR（GEBSR），为后续块稀疏计算准备规则块输入；
- **`aclsparseCgebsr2gebsc`**：对标 `cusparseCgebsr2gebsc_bufferSize`、`cusparseCgebsr2gebsc`，将 `complex64` GEBSR 按块列重组为通用块 CSC（GEBSC），同时严格保留块内元素存储布局，服务于按块列访问的求解与矩阵运算；
- **`aclsparseCnnz`**：对标 `cusparseCnnz`，在列主序 `complex64` 稠密矩阵转换为稀疏表示前精确统计每行或每列非零数及总非零数，用于精确分配稀疏索引与值缓冲区容量。

## 1.2 背景介绍

### 算子功能现状分析

当前 `ops-sparse` 算子库在 Ascend 950（`arch35`）架构下已具备 `sparse/csr2gebsr/arch35`（面向实数/整型的 `aclsparse{S,H,Bh,I}csr2gebsr_*` 与类型无关的 `aclsparseXcsr2gebsrNnz`）、`sparse/gebsr2gebsc/arch35`（通用 `aclsparseGebsr2gebsc_*`）以及 `sparse/nnz/arch35`（单精度实数 `aclsparseSnnz`），公共头文件 `include/cann_ops_sparse.h` 已定义 `aclsparseHandle_t`、`aclsparseMatDescr_t`、`aclsparseDirection_t`、`aclsparseAction_t`、`aclsparseIndexBase_t`、`aclsparsePointerMode_t` 与统一状态码 `aclsparseStatus_t`。

但在单精度复数（`complex64`）能力上仍存在以下缺口：

1. **缺少统一的 `aclsparseComplex64` 公共 ABI**：公共头尚未以 `{ float real; float imag; }` 成员命名及显式布局断言统一定义 `aclsparseComplex64`；
2. **缺少 `complex64` CSR→GEBSR 与 GEBSR→GEBSC 类型化接口与原生 8 字节块值内核**：现有实数路径无法直接覆盖 `complex64` 的 8 字节双 FP32 无损搬运、尾部复数补零及全套异常/溢出/空指针边界；
3. **缺少 `complex64` 稠密非零计数 `aclsparseCnnz`**：复数非零判定需要同时检查实部与虚部（`+0/-0` 判零，`NaN`/`±Inf`/任意非零分量判非零），无法直接复用单精度实数判零逻辑。

### 算子功能分析

| 算子 | 对标接口 | 核心能力 | 关键语义 |
| --- | --- | --- | --- |
| `aclsparseCcsr2gebsr` | `cusparseCcsr2gebsr_bufferSize`、`cusparseXcsr2gebsrNnz`、`cusparseCcsr2gebsr` | 工作区查询、非空块统计、数值搬运 | 两阶段严格分离；块存在性由存储坐标决定（显式零所在块保留）；尾部不足完整块补复数零；`dir` 仅控制块内主序 |
| `aclsparseCgebsr2gebsc` | `cusparseCgebsr2gebsc_bufferSize`、`cusparseCgebsr2gebsc` | 工作区查询、`SYMBOLIC` 与 `NUMERIC` 转换 | 块 `(i, j)` 按块列 `j` 归组且列内行号严格递增；保持块内布局不转置；`SYMBOLIC` 严格不写 `bscVal` |
| `aclsparseCnnz` | `cusparseCnnz` | 逐行或逐列非零计数与总数返回 | 列主序地址 `A[j*lda+i]`，排除 `m <= i < lda` 填充区；IEEE-754 位级复数判零；支持 `HOST`/`DEVICE` 指针模式 |

---

# 2. 需求分析

## 2.1 需求描述

在 `ops-sparse` 仓中面向昇腾 950（`arch35`）使用 Ascend C 实现 `aclsparseCcsr2gebsr`、`aclsparseCgebsr2gebsc`、`aclsparseCnnz` 三个算子的公共 C ABI、Host 侧校验与调度逻辑、NPU 设备侧 Ascend C Kernel 以及对应验收封装与测试工程：

1. **统一复数 ABI 与公共上下文**：在 `include/cann_ops_sparse.h` 统一定义 `aclsparseComplex64 { float real; float imag; }`（8 字节、成员偏移 0 与 4，附静态布局断言），全面复用既有 handle、descriptor、direction、action、indexBase、pointerMode、stream 与状态码体系；
2. **纯 NPU 确定性执行**：三项算子的结构统计、排序搬运与非零计数全部在 NPU 设备上遵循 handle 绑定 stream 执行，禁止静默 CPU 回退；同输入重复调用输出确定性一致；
3. **精度、性能与内存全面达标**：结构、整数计数与搬运值与独立 CPU Golden 精确一致；203 条冻结性能用例中可评估阶段逐项满足 `GPU Kernel 中位耗时 / NPU Kernel 中位耗时 >= 0.3`；工作区与峰值内存严格满足额外峰值与大规模/112 MiB L2 门槛。

## 2.2 公共 ABI 与接口定义

### 公共复数类型（`include/cann_ops_sparse.h`）

```c
typedef struct aclsparseComplex64 {
    float real;
    float imag;
} aclsparseComplex64;
/* 编译期静态断言：sizeof == 8，offsetof(real) == 0，offsetof(imag) == 4 */
```

### 1. `aclsparseCcsr2gebsr` 三阶段接口

```c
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
```

### 2. `aclsparseCgebsr2gebsc` 两阶段接口

```c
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
```

### 3. `aclsparseCnnz` 接口

```c
aclsparseStatus_t aclsparseCnnz(
    aclsparseHandle_t handle, aclsparseDirection_t dirA,
    int m, int n, const aclsparseMatDescr_t descrA,
    const aclsparseComplex64* A, int lda,
    int* nnzPerRowColumn, int* nnzTotalDevHostPtr);
```

## 2.3 需求拆解

### 功能语义与参数校验矩阵

所有接口在 Host 侧按统一顺序执行前置校验，采用 64 位中间算术完成容量与字节溢出检测，严禁整数回绕或越界访问：

| 校验类别 | 触发条件 | 返回状态码 | 关键语义说明 |
| --- | --- | --- | --- |
| 句柄合法性 | `handle == nullptr` 或未初始化 | `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` / `NOT_INITIALIZED` | 遵循绑定设备与 stream |
| 描述符与枚举 | `descrA`/`descrC` 为空或非 `GENERAL`；`dir`/`copyValues`/`baseIdx`/`pointerMode` 非法 | `ACL_SPARSE_STATUS_INVALID_VALUE` / `MATRIX_TYPE_NOT_SUPPORTED` / `NOT_SUPPORTED` | `csr2gebsr` 支持 `(baseA, baseC)` 四种组合；`gebsr2gebsc` 统一使用单一 `baseIdx` |
| 尺寸与块维度 | `m < 0`、`n < 0`、`mb < 0`、`nb < 0`、`nnzb < 0`、`rowBlockDim <= 0`、`colBlockDim <= 0` 或 `lda < max(1, m)` | `ACL_SPARSE_STATUS_INVALID_VALUE` | 支持空尺寸 `m=0`/`n=0`/`mb=0`/`nb=0`/`nnz=0`/`nnzb=0` |
| 容量与溢出 | `mb+1`、`nb+1`、`nnzb*R*C`、`lda*n`、元素总数或字节容量超出 `int32`/`size_t` 安全范围，或 `Cnnz` 累计计数超 `int32` 上界 | `ACL_SPARSE_STATUS_INVALID_VALUE` / `NOT_SUPPORTED` | 在可能回绕前显式拒绝，禁止静默截断 |
| 指针与结构完整性 | 必需指针为空、`pBufferSizeInBytes == nullptr`、指针位置与 `pointerMode` 不一致、输入输出非法别名、CSR/GEBSR 偏移损坏或索引越界/非严格递增 | `ACL_SPARSE_STATUS_INVALID_VALUE` | `Ccsr2gebsr` 支持 `nnzTotalDevHostPtr` 为 `HOST`/`DEVICE`/`NULL`；`SYMBOLIC` 下严禁写 `bscVal` |
| 空规模边界 | `m=0`/`n=0`/`nnz=0`/`nnzb=0` | `ACL_SPARSE_STATUS_SUCCESS` | 完整写入 `bsrRowPtrC`（`mb+1` 项）、`bscColPtr`（`nb+1` 项）、`nnzPerRowColumn`（正长度全写 0）及总计数 0 |
| 运行时错误 | 设备内存分配或异步 kernel 启动失败 | `ACL_SPARSE_STATUS_ALLOC_FAILED` / `EXECUTION_FAILED` / `INSUFFICIENT_RESOURCES` | 错误路径确保临时资源无泄漏 |

### 工程化与质量拆解

1. **目录复用与增量扩展**：在 `ops-sparse` 既有 `sparse/csr2gebsr`、`sparse/gebsr2gebsc`、`sparse/nnz` 目录中增量扩展 `complex64` 接口与 `arch35` 内核，复用 `aclsparseXcsr2gebsrNnz`，避免创建重复入口；
2. **工作区与片上缓存友好**：`Ccsr2gebsr` 免除 $O(mb \cdot nb)$ 稠密标记矩阵，`Cgebsr2gebsc` 将工作区控制在 $O(\text{nnzb})$ 线性规模，最大验收规模下均远低于 950PR 112 MiB L2 容量上界；
3. **测试与自验齐备**：每个算子具备 ATK 固定 200 + 随机 800 精度套件、203 条冻结性能清单、独立 CPU Golden、特殊值与非法参数专项及 100 轮内存回收验证。

---

# 3. 详细设计

## 3.1 算子分析

### 数学公式

#### 1. `aclsparseCcsr2gebsr`

设输入 CSR 矩阵 $A \in \mathbb{C}^{m \times n}$ 的存储坐标集合为 $S_A = \{(r, c)\}$，块尺寸为 $R = \text{rowBlockDim} > 0$、$C = \text{colBlockDim} > 0$，则输出块网格维度为：

$$mb = \left\lceil \frac{m}{R} \right\rceil, \qquad nb = \left\lceil \frac{n}{C} \right\rceil$$

块坐标 $(bi, bj)$ 的非空存在性完全由存储坐标决定（含显式零元素）：

$$(bi, bj) \in B_C \iff \exists (r, c) \in S_A \text{ s.t. } \left\lfloor \frac{r}{R} \right\rfloor = bi \land \left\lfloor \frac{c}{C} \right\rfloor = bj$$

输出块行指针满足 $\text{bsrRowPtrC}[0] = b_C$、$\text{bsrRowPtrC}[bi+1] - \text{bsrRowPtrC}[bi] = |\{bj : (bi, bj) \in B_C\}|$，且总非空块数 $\text{nnzb} = |B_C| = \text{bsrRowPtrC}[mb] - b_C$。对每个存储块序号 $k \in [0, \text{nnzb})$ 及块内偏移 $r_{\text{in}} = r \bmod R,\ c_{\text{in}} = c \bmod C$，目标偏移为：

$$\text{offset}(k, r_{\text{in}}, c_{\text{in}}) = \begin{cases} k \cdot R C + r_{\text{in}} \cdot C + c_{\text{in}}, & \text{dir} = \text{ROW} \\ k \cdot R C + c_{\text{in}} \cdot R + r_{\text{in}}, & \text{dir} = \text{COLUMN} \end{cases}$$

块内存在输入存储坐标处按原始 `complex64` 位模式直接搬运，其余未覆盖位置及尾块越界行列均填复数零 $(0.0, 0.0)$。

#### 2. `aclsparseCgebsr2gebsc`

输入 GEBSR 块网格为 $mb \times nb$，共 $\text{nnzb}$ 个大小为 $R \times C$ 的 `complex64` 块，输入输出共享统一索引基址 $b \in \{0, 1\}$。每个输入存储块 $p \in [0, \text{nnzb})$ 位于块坐标 $(bi_p, bj_p)$。转换为 GEBSC 后：

- 所有块按块列 $bj_p$ 升序归组，同一块列内按块行 $bi_p$ 严格递增排列，形成双射置换 $\pi: [0, \text{nnzb}) \to [0, \text{nnzb})$；
- $\text{bscColPtr}[0] = b$，$\text{bscColPtr}[bj+1] - \text{bscColPtr}[bj] = |\{p : bj_p = bj\}|$，$\text{bscRowInd}[\pi(p)] = bi_p + b$；
- 当 `copyValues == ACL_SPARSE_ACTION_NUMERIC` 时，对每个块按块内存储位置逐元素原样搬运（不发生块内转置或共轭）：
  $$\text{bscVal}[\pi(p) \cdot R C + t] = \text{bsrVal}[p \cdot R C + t], \quad \forall t \in [0, R C)$$
- 当 `copyValues == ACL_SPARSE_ACTION_SYMBOLIC` 时仅写 `bscColPtr` 与 `bscRowInd`，严格不修改 `bscVal`。

#### 3. `aclsparseCnnz`

给定列主序 `complex64` 稠密矩阵 $A$（逻辑维度 $m \times n$，物理列跨度 $\text{lda} \ge \max(1, m)$），逻辑元素 $(i, j)$ 位于 $A[j \cdot \text{lda} + i]$（$0 \le i < m,\ 0 \le j < n$），填充区 $m \le i < \text{lda}$ 严格排除。定义 IEEE-754 复数非零指示函数：

$$\mathbb{I}_{\text{nz}}(z) = \begin{cases} 0, & \text{Re}(z) \in \{+0, -0\} \land \text{Im}(z) \in \{+0, -0\} \\ 1, & \text{其他情况（含有限非零、}\text{NaN}\text{、}\pm\infty\text{）} \end{cases}$$

按方向输出：

$$\text{ROW: } c_i = \sum_{j=0}^{n-1} \mathbb{I}_{\text{nz}}(A[j \cdot \text{lda} + i]),\quad \text{COLUMN: } d_j = \sum_{i=0}^{m-1} \mathbb{I}_{\text{nz}}(A[j \cdot \text{lda} + i]),\quad \text{total} = \sum_{i=0}^{m-1}\sum_{j=0}^{n-1} \mathbb{I}_{\text{nz}}(A[j \cdot \text{lda} + i])$$

### 支持数据类型

| 角色 | 数据类型 | 字节宽 / 布局 | 说明 |
| --- | --- | --- | --- |
| 矩阵元素值 | `aclsparseComplex64` | 8 字节 `{ float real; float imag; }`，偏移 `0 / 4` | 格式转换按原始 64 位位模式无损搬运；`Cnnz` 按双 IEEE-754 FP32 分量判零 |
| 索引、偏移、维度与计数 | `int32` | 4 字节有符号整型 | 内部地址及容量使用 64 位算术校验防溢出 |
| 工作区大小查询输出 | `size_t` | Host 无符号字节数 | 对接历史 `int*` 标杆接口时在适配层校验窄化溢出 |

### 支持形状与边界行为

- **空矩阵与空结构**：完整覆盖 `m=0`、`n=0`、`nnz=0`、`mb=0`、`nb=0`、`nnzb=0`，在合法空输入下完整初始化输出指针数组与零计数，不越界写空数据数组；
- **非方阵与非整除矩形块**：支持任意 $m \ne n$、$R \ne C$、$m \bmod R \ne 0$、$n \bmod C \ne 0$ 及 `1×1` 退化块；
- **稀疏结构极端分布**：覆盖全空行/全空块行、全空列、单元素散布、单块多 CSR 坐标、极端长尾行、显式零与全零块、`NaN`/`±Inf`/`±0` 混合输入；
- **列主序填充隔离**：`aclsparseCnnz` 覆盖 `lda == max(1, m)` 与 `lda > m` 填充区，确保填充区数据既不影响计数也不被修改。

## 3.2 算子实现

### 工程目录规划

遵循 `ops-sparse` 既有目录结构与 `arch35` 隔离规范，增量扩展公共头与三个算子目录，构建与导出统一纳入 `sparse/CMakeLists.txt`：

```text
ops-sparse/
├── include/cann_ops_sparse.h                  # 统一定义 aclsparseComplex64 及 3 个算子 C API 声明
├── sparse/
│   ├── csr2gebsr/
│   │   ├── README.md                          # 补充 aclsparseCcsr2gebsr_* 接口与边界说明
│   │   └── arch35/                            # Host 校验/tiling + Ascend C 950 Kernel（含 complex64 路径与复用 Xcsr2gebsrNnz）
│   ├── gebsr2gebsc/
│   │   ├── README.md                          # 补充 aclsparseCgebsr2gebsc_* 接口与边界说明
│   │   └── arch35/                            # Host 校验/tiling + Ascend C 950 Kernel（含基数排序与 complex64 块搬运）
│   └── nnz/
│       ├── README.md                          # 补充 aclsparseCnnz 接口与复数判零语义说明
│       └── arch35/                            # Host 校验/tiling + Ascend C 950 SIMT 归约内核
└── test/                                      # C++ 单元测试及自定义 Torch/原生验收封装
```

### 实现方案

#### Host 侧设计

三项算子的 Host 侧入口均采用「参数与溢出校验 → 空规模快速处理 → Tiling 与工作区规划 → 绑定 stream 异步下发」统一流水线；需要向 Host 指针回传标量（如 `HOST` 模式下的 `nnzTotalDevHostPtr`）时在绑定 stream 上完成精确同步，确保调用返回后 Host 数据立即可读。

##### 1. 分核策略

- **平台自适应核数**：运行时通过平台接口查询 Ascend 950 可用计算核数，不硬编码硬件核数上限；小规模输入按有效工作单元数动态收缩启动规模，避免空核调度开销；
- **`aclsparseCcsr2gebsr`**：`nnz` 与 `convert` 阶段均按块行（`mb`）或块行区间均衡切分至各核；对高不均衡长尾行分布，依据行区间工作量进行分片平衡，减少尾核长尾等待；
- **`aclsparseCgebsr2gebsc`**：排序各趟、直方图统计、前缀和、列指针构建与块值搬运均按 `nnzb` 或 `nb` 均匀划分到多个并行块，各阶段完全避免全局热点原子写争用；
- **`aclsparseCnnz`**：`ROW` 与 `COLUMN` 方向均面向列主序访存局部性规划并行粒度——`COLUMN` 方向按列并行使相邻线程连续读取同一列元素；`ROW` 方向采用二维分块并行累加与跨核归约，避免跨步访存导致的带宽退化。

##### 2. 数据分块和内存优化策略

- **`aclsparseCcsr2gebsr` 工作区策略**：摒弃会随网格平方膨胀的 $O(mb \cdot nb)$ 稠密标记矩阵，改以每块行多路归并（K-way merge）直接合并行内有序 CSR 列索引；工作区仅用于跨核块行前缀和与大 `rowBlockDim` 回退时的紧凑索引缓冲，空间复杂度远低于 112 MiB 片上 L2 容量上界，并保证在覆盖全支持规模时给出严格上界公式；
- **`aclsparseCgebsr2gebsc` 工作区策略**：多趟基数排序采用双缓冲索引/键数组及分块直方图数组，工作区总大小随 `nnzb` 呈 $O(\text{nnzb})$ 线性增长（仅存储 32 位键/索引与直方图元数据，不在排序阶段复制块值），在最大验收规模下稳定低于 112 MiB 片上 L2 上界；
- **`aclsparseCnnz` 内存策略**：无外部 `pBuffer` 接口；逐行/逐列主计数值直接输出至 `nnzPerRowColumn`，仅在需要跨核归约汇总 `nnzTotalDevHostPtr` 或处理宽矩阵按行分片归约时使用极小规模设备临时缓冲，所有库内部临时分配均纳入内存报告统计并随 stream 生命周期安全回收；
- **对齐与零写放大**：工作区内部各分段按缓存行对齐偏移排布；`complex64` 值按 8 字节整体读写，避免拆分实部/虚部导致的双倍访存事务。

##### 3. 路径分派策略（kernel 直调，无 TilingKey）

本任务属于 `ops-sparse` Legacy C API kernel 直调架构，不使用图模式 TilingKey 机制，而是由 Host 侧依据运行参数特征与标量 Tiling 参数直调对应特化内核：

- **`aclsparseCcsr2gebsr`**：按 `1×1` 块尺寸专用快路径、常规 `rowBlockDim` 多路归并路径与超大 `rowBlockDim` 紧凑排序回退路径进行分支分派，同时将 `dir`（ROW/COLUMN）与 `(baseA, baseC)` 通过轻量 Tiling 参数传入；
- **`aclsparseCgebsr2gebsc`**：按 `copyValues`（`SYMBOLIC` / `NUMERIC`）及 `nb` 规模决定的基数排序有效趟数动态分派执行计划，`SYMBOLIC` 路径完全跳过 `bsrVal`/`bscVal` 搬运核函数；
- **`aclsparseCnnz`**：按 `dirA`（`ROW` / `COLUMN`）与 `pointerMode`（`HOST` / `DEVICE`）分别派发针对列主序优化的归约内核与总计数写回路径。

#### Kernel 侧设计

核函数均显式声明 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`，充分发挥 Ascend 950 SIMT 线程级高并发与细粒度访存优势。

##### 1. `aclsparseCcsr2gebsr` Kernel 设计

1. **常规路径——行内有序 CSR 列索引多路归并（K-way Merge）**：
   - 利用输入 CSR 每行列索引严格递增且唯一的契约，对于任意输出块行 $bi$，其覆盖的至多 $R = \text{rowBlockDim}$ 条 CSR 输入行各自对应的块列号 $bj = \lfloor c / C \rfloor$ 天然非递减；
   - 在单块行内对这至多 $R$ 路有序输入流执行 K-way merge，实时去重得到该块行所有唯一且严格递增的块列号 $bj$：
     - **`nnz` 阶段**：融合块行非空块计数与跨核前缀和计算，直接写出完整 `bsrRowPtrC`（含 `baseC` 偏移），并按 `HOST` / `DEVICE` / `NULL` 模式输出 `nnzTotalDevHostPtr`，全程不读取 `csrValA`；
     - **`convert` 阶段**：按相同顺序写出严格递增且唯一的 `bsrColIndC`（含 `baseC`），同时先将目标块值区清零再将落入当前块 $(bi, bj)$ 的所有 CSR 元素的 `complex64` 原始 64 位位模式按 `dir`（`ROW`/`COLUMN`）精确写入对应块内槽位，天然完成未覆盖位置及边界尾块复数补零。
2. **`1×1` 块尺寸专用快路径**：当 `rowBlockDim == 1 && colBlockDim == 1` 时，块结构与输入 CSR 一一对应，免除归并开销，直接并行完成基址调整、索引搬运与复数位模式直拷。
3. **超大 `rowBlockDim` 紧凑排序回退路径**：当单个块行覆盖的输入行数极大导致 K-way merge 路数超出片上快速状态容量时，自动回退为对该块行内实际非零项提取块列键、执行紧凑排序去重并映射写回，保证在任意合法 `rowBlockDim` 下均正确执行且无需 $O(mb \cdot nb)$ 稠密标记。

##### 2. `aclsparseCgebsr2gebsc` Kernel 设计

1. **坐标展开与多趟基数排序（Radix Sort）**：
   - 并行将输入 `bsrRowPtr` 与 `bsrColInd` 展开为长度 `nnzb` 的 `(blockCol, origBlockIdx)` 键-索引对（扣除 `baseIdx`），初始序列天然按块行 `bi` 升序排列；
   - 仅针对块列维度 $nb$ 所需的有效位宽执行多趟无全局原子争用的稳定基数排序（分块直方图统计 → 前缀和扫描 → 无冲突稳定散射），排序完成后所有块按块列 `bj` 归组，且稳定性自动保证同一块列内块行号 `bi` 严格递增；
2. **并行构建 `bscColPtr` 与 `bscRowInd`**：
   - 基于排好序的块列键与原块索引并行计算每列块数与前缀和生成 `bscColPtr`（加上 `baseIdx`，空列与尾部空列自动保持相邻指针相等），同时映射写出 `bscRowInd`（加上 `baseIdx`）；
   - 当 `nnzb == 0` 时，直接将 `bscColPtr[0..nb]` 全部写为 `baseIdx` 后返回。
3. **`NUMERIC` / `SYMBOLIC` 分离执行**：
   - `NUMERIC` 模式按排序置换索引并行启动块搬运核函数，以 8 字节复数位模式粒度逐块搬运 `R * C` 个 `complex64` 元素，严格保持块内存储顺序不变（不转置、不共轭，完整保留全零块、`NaN`、`±Inf`、`±0` 的二进制位模式）；
   - `SYMBOLIC` 模式完全不调度值搬运核函数，确保 `bscVal` 内存调用前后逐位不变。

##### 3. `aclsparseCnnz` Kernel 设计

1. **列主序安全边界与 IEEE-754 位级非零判定**：
   - 仅访问逻辑区域 $0 \le i < m,\ 0 \le j < n$ 的物理地址 `A[j * lda + i]`，对 $m \le i < \text{lda}$ 填充区零读取、零写入；
   - 将每个 `aclsparseComplex64` 的 `real` 与 `imag` 按 32 位 IEEE-754 位模式读取，屏蔽符号位后判断 `((bits_real & 0x7FFFFFFFu) | (bits_imag & 0x7FFFFFFFu)) != 0`：
     - `+0.0`（`0x00000000`）与 `-0.0`（`0x80000000`）屏蔽符号位后均为 0，双分量均为 ±0 时精确判零；
     - 任意有限非零值、次正规数、`±Inf` 以及任何位型的 `NaN` 屏蔽符号位后均非零，精确判为非零，完全免除浮点异常标志干扰且与任务书定义等价。
2. **高并发 SIMT 归约与跨核汇总**：
   - `COLUMN` 方向沿列连续读取实现合并访存，线程束/线程块内完成局部累加后写回 `nnzPerRowColumn[j]`，同步归约得到总计数；
   - `ROW` 方向采用列主序分块缓存转置归约，保证从全局内存按列连续合并读取，再在块内完成按行聚合与跨核汇总，大幅提升非连续行方向的访存效率；
   - 总计数及各行/列计数在归约过程使用 64 位无符号/有符号整型防中间溢出，写回前校验结果不超过 `INT32_MAX`，若超限返回错误；根据 `handle` 的 `pointerMode` 写入 `DEVICE` 目标或同步拷贝至 `HOST` 指针。

## 支持硬件

| 支持的芯片系列 | 架构代号 | 涉及勾选 | 说明 |
| --- | --- | --- | --- |
| Ascend 950PR | `arch35`（dav-3510） | √ | 正式验收平台（功能、精度、性能与内存验收） |
| Ascend 950DT | `arch35`（dav-3510） | √ | 同架构完整运行兼容 |

## 算子约束限制

1. 三个算子仅面向昇腾 950（950PR / 950DT）平台，值类型固定为 `aclsparseComplex64`（双 FP32，8 字节）；不支持自动微分、转置/共轭及其他数值类型。
2. `aclsparseCcsr2gebsr` 与 `aclsparseCnnz` 的矩阵描述符仅支持 `ACL_SPARSE_MATRIX_TYPE_GENERAL`，索引基址支持 `0` / `1`；`aclsparseCgebsr2gebsc` 仅接受单一 `baseIdx`（`0` / `1`），统一作用于输入与输出。
3. 输入 CSR 每行列索引及输入 GEBSR 每行块列索引必须位于合法值域内、严格递增且唯一；`rowBlockDim > 0`、`colBlockDim > 0`、`lda >= max(1, m)`。
4. 所有偏移、索引、块数、元素容量及字节数不得超出 `int32` / `size_t` 合法范围，超界或溢出必须显式返回错误码。
5. `aclsparseCcsr2gebsr` 与 `aclsparseCgebsr2gebsc` 的调用方须依据对应 `*_bufferSize` 接口查询值分配 `pBuffer`；所有接口严格遵循 `handle` 绑定设备与 stream，不允许输入与输出缓冲区非法重叠。

---

# 4. 可维可测分析

## 4.1 精度标准、性能标准与内存门槛

### 精度验收标准

依据《生态算子开源精度标准（`mixed_tolerance_standard.md`）》第 0 节与任务书 §3.2，两项格式转换仅做结构重组与无损数据搬运，非零计数输出精确整数，均以独立 CPU Golden 为唯一参考，在 950PR 上执行精确比较：

| 算子 | 精确比对要求 | 特殊值与边界专项 | ATK 套件规模与入口 |
| --- | --- | --- | --- |
| `aclsparseCcsr2gebsr` | `mb`、`nb`、`nnzb`、`bsrRowPtrC`、`bsrColIndC` 逐元素完全一致；搬运有限值实部/虚部逐位一致；补零位置数值为零（附报零符号） | 显式 `±0`、`NaN`（核对位置）、`±Inf`（核对位置与符号）均参与块结构统计；覆盖 4 种 `(baseA, baseC)`、双 `dir`、矩形非整除尾块、空块行及非法参数/I32 溢出专项 | 固定 200（`test_cases/ccsr2gebsr/accuracy_fixed_200.json`）+ 随机 800（`accuracy.yaml`），含 ACC-001~ACC-003 |
| `aclsparseCgebsr2gebsc` | `bscColPtr`、`bscRowInd` 逐元素完全一致；`NUMERIC` 下 `bscVal` 按块坐标逐位一致且无块内转置；`SYMBOLIC` 下 `bscVal` 哨兵字节逐位不变 | 保留全零块与显式零；核对 `NaN` 位置与 `±Inf` 位置/符号；覆盖 `base=0/1`、双 action、单块列、空块行/空列、非对称矩形块及非法参数专项 | 固定 200（`test_cases/cgebsr2gebsc/accuracy_fixed_200.json`）+ 随机 800（`accuracy.yaml`），含 ACC-001~ACC-003 |
| `aclsparseCnnz` | 逐行或逐列计数及总计数与 CPU Golden 逐整数完全一致；输入 `A` 及填充区调用前后逐位不变 | 覆盖 `±0`、纯实/纯虚非零、`NaN`、`±Inf`、填充区非零哨兵、空矩阵 `(0,9)/(7,0)/(1,1)`、`HOST`/`DEVICE` 指针模式及 `int32` 计数溢出专项 | 固定 200（`test_cases/cnnz/accuracy_fixed_200.json`）+ 随机 800（`accuracy.yaml`），含 ACC-001~ACC-003 |

### 性能验收标准与 GPU 标杆

- **统一口径**：每个算子执行 203 条冻结性能用例（200 条扩展 + 3 条代表 P 用例）；预热不少于 10 次，正式采样不少于 30 次；单次调用关联设备 Kernel 全部求和后取中位数，仅将计算调用纳入计时（输入构建/传输、bufferSize 查询、内存分配、回读与 Golden 校验位于计时范围之外）。
- **通过判据**：所有可计算 Kernel 耗时倍率的用例与阶段须逐项满足：
  $$\frac{\text{GPU Kernel 中位耗时}}{\text{NPU Kernel 中位耗时}} \ge 0.3$$
  其中 GPU 标杆基线为 CUDA Toolkit 12.6.3 对应 cuSPARSE；Event 耗时同流采集单列供参考。`aclsparseCcsr2gebsr` 中 7 条 `1×1` 块尺寸用例（`case_index` 为 4、52、62、70、133、148、186）在 GPU 端仅记录设备内存操作，其 Kernel 耗时留空且性能倍率记为不可评估，其余用例与阶段逐项验收。`aclsparseCnnz` 性能固定使用 `DEVICE` 总数返回模式。

#### 1. `aclsparseCcsr2gebsr` 代表性能标杆（单位：µs）

| 用例 | `case_index` | 规模与结构 | 必测阶段 | GPU Kernel / Event 中位耗时（µs） |
| --- | ---: | --- | --- | --- |
| P-001 | 0 | `m=4096, n=6144`，块 `4×8`，均匀短行、双维整除 | nnz、数值转换、完整调用 | 结构统计 `15.6325 / 98.5280`<br>数值转换 `12.7680 / 38.8000`<br>完整调用 `28.4005 / 125.8720` |
| P-002 | 1 | `m=65535, n=32771`，块 `8×4`，长尾行、双维尾块 | nnz、数值转换、完整调用 | 结构统计 `132.3705 / 154.5120`<br>数值转换 `147.6985 / 164.1760`<br>完整调用 `280.0850 / 302.8480` |
| P-003 | 2 | `m=131071, n=65537`，块 `3×7`，稀疏不均、矩形块 | nnz、数值转换、完整调用 | 结构统计 `250.2765 / 268.7040`<br>数值转换 `299.0135 / 311.9840`<br>完整调用 `549.3215 / 566.8000` |

#### 2. `aclsparseCgebsr2gebsc` 代表性能标杆（单位：µs）

| 用例 | `case_index` | 规模与结构 | 必测阶段 | GPU Kernel / Event 中位耗时（µs） |
| --- | ---: | --- | --- | --- |
| P-001 | 0 | `mb=4096, nb=6144, nnzb=32768`，块 `2×4`，均匀分布 | `SYMBOLIC`、`NUMERIC` 分测 | 仅结构 `160.3860 / 549.1360`<br>结构和值 `162.1460 / 546.7840` |
| P-002 | 1 | `mb=32771, nb=65535, nnzb=262144`，块 `4×8`，非方形块网格 | `SYMBOLIC`、`NUMERIC` 分测 | 仅结构 `188.8825 / 1138.8960`<br>结构和值 `238.8045 / 1180.2720` |
| P-003 | 2 | `mb=65537, nb=131071, nnzb=524288`，块 `3×7`，大规模块网格 | `SYMBOLIC`、`NUMERIC` 分测 | 仅结构 `235.7315 / 1235.0560`<br>结构和值 `319.9730 / 1297.2800` |

#### 3. `aclsparseCnnz` 代表性能标杆（单位：µs）

| 用例 | `case_index` | `m / n / lda` | 场景 | `dirA` | GPU Kernel / Event 中位耗时（µs） |
| --- | ---: | --- | --- | --- | --- |
| P-001 | 200 | `4096 / 2048 / 4104` | 中等非方形、低密度交错非零 | `ROW` | `134.2910 / 1539.5200` |
| P-002 | 201 | `2048 / 8192 / 2056` | 宽矩阵、列计数及填充 | `COLUMN` | `154.6755 / 2061.1520` |
| P-003 | 202 | `8192 / 8192 / 8208` | 大矩阵、均匀及分块稀疏区域 | `ROW` / `COLUMN` 分测 | 按行 `555.1790 / 4004.3839`<br>按列 `706.3510 / 2917.9200` |

### 内存验收门槛与核对重点

三个算子（含 `Cgebsr2gebsc` 的 `SYMBOLIC` 与 `NUMERIC`）分别记录输入就绪基线、运行总峰值与额外峰值，覆盖框架内外及底层运行库分配，并执行不少于 100 轮创建-执行-释放回收验证：

1. **全规模额外峰值门槛**：NPU 额外峰值须满足 $\le \max(16\text{ MiB},\ 1.5 \times \text{相同测量范围 GPU 额外峰值})$（$1\text{ MiB} = 1,048,576\text{ B}$）。
2. **超 500 MiB 大规模双路线门槛**：当输入与输出实际物理存储合计严格超过 $500\text{ MiB}$（$524,288,000\text{ B}$）时，满足以下任一路线：
   - **路线 1（同口径峰值比）**：在两端相同封装、输入输出存活区间与调用范围下，NPU 实际峰值 $\le 1.5 \times$ GPU 实际峰值；
   - **路线 2（片上 L2 工作区约束）**：最大验收规模工作区 $\le 112\text{ MiB}$（$117,440,512\text{ B}$，同时不超过实测 `ACL_DEV_ATTR_L2_CACHE_SIZE`），提供覆盖全支持规模的工作区公式、对齐开销、查询与实际申请核对记录及片上使用证据。
3. **各算子物理存储核对口径**：
   - `aclsparseCcsr2gebsr`：CSR 输入 $\ge 8\cdot\text{nnz} + 4(m+1) + 4\cdot\text{nnz}$ 字节，GEBSR 输出 $\ge 8\cdot\text{nnzb}\cdot R\cdot C + 4(mb+1) + 4\cdot\text{nnzb}$ 字节，另计 `nnzb` 输出与工作区；
   - `aclsparseCgebsr2gebsc`：输入 $\ge 8\cdot\text{nnzb}\cdot R\cdot C + 4(mb+1) + 4\cdot\text{nnzb}$ 字节，`NUMERIC` 输出 $\ge 8\cdot\text{nnzb}\cdot R\cdot C + 4(nb+1) + 4\cdot\text{nnzb}$ 字节，`SYMBOLIC` 按实际存活值缓冲计量；
   - `aclsparseCnnz`：物理 `A` 为 $8\cdot\text{lda}\cdot n$ 字节，输出为 $4\cdot(\text{direction\_length}+1)$ 字节，同时计入库内部临时分配。

## 4.2 兼容性分析

1. **公共 ABI 与向后兼容**：新增 `aclsparseComplex64` 与复数接口声明仅做增量扩展，不修改 `ops-sparse` 既有 `aclsparseComplex`、`aclsparseSnnz`、`aclsparse{S,H,Bh,I}csr2gebsr*`、`aclsparseGebsr2gebsc*` 及其他算子的签名、二进制布局与行为；`aclsparseXcsr2gebsrNnz` 保持完全向后兼容并回归已有调用方。
2. **构建与多架构隔离**：新实现严格落在 `arch35` 子目录并由 `sparse/CMakeLists.txt` 按编译目标自动纳入，不影响 `arch22` 既有构建与符号导出。
3. **测试工具链兼容**：精度验证完整对接官方 ATK 发布包（统一 `atk case` / `atk task` 流程与 SHA256 指纹校验），块转换采用两端测量范围一致的自定义 Torch 封装，`aclsparseCnnz` 两端直接调用原生库接口。
