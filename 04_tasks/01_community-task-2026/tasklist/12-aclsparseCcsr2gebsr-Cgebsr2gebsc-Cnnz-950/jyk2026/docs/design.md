# aclsparseCcsr2gebsr / aclsparseCgebsr2gebsc / aclsparseCnnz 算子设计文档（950）

# 需求背景（required）

## 需求来源

- 任务名称/批次：12 月社区任务「aclsparseCcsr2gebsr、aclsparseCgebsr2gebsc、aclsparseCnnz 算子开发（950）」。
- 合入目标仓：[cann/ops-sparse](https://gitcode.com/cann/ops-sparse)（设计文档 MR 提交至 [cann/cann-ops-competitions](https://gitcode.com/cann/cann-ops-competitions) 对应任务目录）。
- 验收流程：官方 ATK（`atk case` / `atk task`），三算子各固定 200 + 随机 800、各 203 条冻结性能清单、内存三口径报告，全部在 950PR 正式验收。
- 版本基线：CANN `9.2.0-beta.2`；GPU 性能/内存标杆 CUDA Toolkit 12.6.3 对应 cuSPARSE。

## 背景介绍

### 算子功能定位

complex64 稀疏格式转换与统计三件套，为块稀疏计算、按块列访问及稀疏存储分配提供能力：

| 算子 | 对标接口 | 交付能力 |
| --- | --- | --- |
| aclsparseCcsr2gebsr | `cusparseCcsr2gebsr_bufferSize`、`cusparseXcsr2gebsrNnz`、`cusparseCcsr2gebsr` | 工作区查询、非空块统计（nnz 阶段）与数值转换两阶段 |
| aclsparseCgebsr2gebsc | `cusparseCgebsr2gebsc_bufferSize`、`cusparseCgebsr2gebsc` | 工作区查询、SYMBOLIC / NUMERIC 两种 action |
| aclsparseCnnz | `cusparseCnnz` | 列主序稠密复数矩阵逐行/逐列非零计数与总数 |

### 业界对标

- CSR→GEBSR：查询 → 结构统计 → 数值转换三步流程，结构与数值阶段不得混为单接口；`nnz` 阶段只依赖行列索引、不读 `csrValA`。
- GEBSR→GEBSC：块 `(i,j)` 按列 `j` 归组、输出行索引 `i`，块内字节布局原样保留（不转置、不共轭）；SYMBOLIC 只写结构、`bscVal` 保持调用前内容。
- Cnnz：复数非零判定规则本任务明确定义为 `(real != 0) || (imag != 0)`（±0 分量视为零，任一分量 NaN 或 Inf 计非零）。

### 工程形态

- 工程模式：公共 sparse C 接口（handle、矩阵描述符、direction、action、索引基数、状态码、stream、workspace 管理）+ Ascend C kernel；公共复数 ABI `aclsparseComplex64`（`{float real; float imag;}`，8 字节，偏移 0/4，布局断言）。
- 代码落位（计划）：ops-sparse 稀疏格式转换与统计对应目录 `arch35` 子目录，复用统一构建与导出体系。

### 接口规格

三个接口的完整 C 声明按任务书 §2.3（与对标按数据类型命名的 API 逐参对应，仅替换公共类型）；关键语义约束：

- CSR→GEBSR：输出 C 逻辑尺寸 `mb*rowBlockDim × nb*colBlockDim`（`mb=ceil(m/rowBlockDim)`、`nb=ceil(n/colBlockDim)`），尾块补 complex64 零；块存在性由输入存储坐标决定，显式零不丢块；块内多值逐位写入不归并；`dir` 只控制块内行/列主序，不是转置。
- GEBSR→GEBSC：单一 `baseIdx` 同时解释输入与输出（不得扩展为分别设置）；`mb,nb,nnzb,R,C` I32 非负、块尺寸为正，容量乘积防溢出。
- Cnnz：地址 `A[j*lda+i]`，`lda>=max(1,m)`，填充位置 `m<=i<lda` 不参与统计；总数输出支持 host/device 两种位置（由 handle pointer mode 决定）。

参数规格固定表见任务书 §2.4.1–§2.4.3（逐行：非法类型/容量/设备/值按公共错误码拒绝）。

### 数学公式

本任务为数据搬运与整数计数，无浮点变换公式：

```text
csr2gebsr:  块坐标 (I,J) = (row//rowBlockDim, col//colBlockDim)
            块内位置    = dir==ROW ? (row%R, col%C) 行主序 : 列主序
            无输入值的块内存储位置填 complex64 零
gebsr2gebsc: GEBSC 块列 j 的块行集合 = { i | GEBSR 块 (i,j) 存储 }
            每块列内块行索引严格递增且唯一；块值按块内位置原样搬运
cnnz:       nnzPerRow(i) = |{ (i,j) : 0<=j<n, (A[j*lda+i].real != 0 || A[j*lda+i].imag != 0) }|
```

# 需求分析（required）

## 需求描述

以 Ascend C 在 950（arch35）实现三个真实导出的格式转换/统计接口：结构与计数为精确比较（整数输出），搬运值逐位比较；性能逐例（可评估阶段）满足 `GPU/NPU Kernel 中位 >= 0.3`；内存额外峰值 ≤ `max(16 MiB, 1.5 × GPU 对照)` 或 workspace ≤ L2 112 MiB；全部计算在 NPU 执行，同输入重复调用结果确定性一致。

## 需求拆解

| # | 必须回答 | 本算子结论 |
| --- | --- | --- |
| 1 | 数学定义 | 纯搬运/计数：块坐标整除映射、列主序地址 `j*lda+i`、复数判零 `(real!=0)\|\|(imag!=0)` |
| 2 | 接口原型 | 三算子五入口（ccsr2gebsr 三入口、cgebsr2gebsc 两入口、cnnz 单入口），与对标逐参对应 |
| 3 | 参数规格 | 任务书 §2.4 固定表；base 四种组合、dir 两值、action 两值均覆盖 |
| 4 | 支持数据类型 | complex64 单一 dtype（双 FP32 分量）；不要求其他 dtype/自动微分/转置共轭 |
| 5 | 目标芯片与 arch 映射 | 950PR/950DT（arch35），L2 标称 112 MiB |
| 6 | 精度要求 | 结构/计数/索引逐元素精确一致；搬运值实虚部逐位比较；NaN 位置、Inf 位置与符号、±0 单列（混合容差标准第 0 节交由任务制定 → 精确比较） |
| 7 | 性能预期 | 各 203 条；ccsr2gebsr 分 nnz/数值/合计三段，cgebsr2gebsc 分 SYMBOLIC/NUMERIC，cnnz 分 ROW/COLUMN；1×1 块 7 条仅内存操作标记不可评估 |
| 8 | 代码架构选型 + 可行性 | 统计与转换两阶段独立 kernel；cnnz 按行/列方向两个计数 kernel；已排除「结构+数值合一单接口」（对标流程明确禁止） |
| 9 | 评测来源 | 官方 ATK + 独立 CPU Golden（坐标映射/逻辑扫描）+ cuSPARSE 12.6.3 标杆实测 |

# 详细设计（required）

## 算子分析

### 数学公式

见上文；补充 I32 溢出防护点：`mb+1`、`nb+1`、`nnzb*R*C` 元素容量及全部字节乘积在 host 侧预检，超出 I32/size_t 可表示范围明确拒绝，不允许 wraparound。

### 支持数据类型

| 类别 | 范围 |
| --- | --- |
| 值类型 | complex64（双 FP32 分量），布局 8 字节、偏移 0/4 |
| 索引/偏移 | int32（I32），base 0/1 |
| 计数输出 | int32（host 或 device，按 pointer mode） |

### 支持形状

- ccsr2gebsr：`m,n>=0` 非方阵，`rowBlockDim,colBlockDim` 为可不相等的正数；覆盖整除与非整除尾块。
- cgebsr2gebsc：块网格 `mb×nb`、块 `R×C`（可不等）、`nnzb>=0`；空行/空列与 `nnzb=0` 正确处理。
- cnnz：`m,n>=0` 任意组合（含 `(0,9)`、`(7,0)`、`(1,1)`），`lda>=max(1,m)`。

## 算子实现

### 实现方案

#### 总体架构与数据流

```text
C API / Host（Validate + Query）
  handle/descriptor/dir/action/base/块尺寸/容量溢出校验
    → bufferSize（host size_t）→ pBuffer 由调用方按查询值分配
        ↓
Device Kernel（Ascend C, arch35）
  ccsr2gebsr:  [nnz 阶段]  标记块坐标 → 去重有序 → bsrRowPtrC/bsrColIndC/nnzb
               [数值阶段]  块值搬运 + 尾块补零（dir 决定块内序）
  cgebsr2gebsc: 块列计数 → bscColPtr 前缀和 → 块行索引散布 → [NUMERIC] 块值搬运
  cnnz:        逻辑区域扫描 → 判零规则 → 行/列计数 + 归约总数
```

#### host 侧设计

**分核策略**：

- ccsr2gebsr nnz 阶段：按 CSR 行均分（余数给前 rem 核）；数值阶段按非空块均分。
- cgebsr2gebsc：按块列（输出侧）或输入块行（读取侧）均分；前缀和用单核或双遍（计数→偏移）策略。
- cnnz：按列（列主序内存连续方向）均分，每列内连续段向量化判零与规约。

**数据分块和内存优化策略**：

- 索引数组（int32）大块 DataCopy 搬入 UB；块值按 `R*C` 连续段搬运，尾块以复数零填充缓冲复用。
- 双遍法（先计数后填值）避免 device 侧动态扩容；中间标记/计数缓冲放 workspace，最大验收规模 ≤ 112 MiB（L2 路线备案）。
- 全部阶段服从 handle 绑定 stream，不引入内部默认流与隐藏同步（host 总数输出按 pointer mode 同步语义约定）。

**tilingkey 规划策略**：

| tilingKey | 条件 | 行为 |
| --- | --- | --- |
| DIR_ROW / DIR_COL | ccsr2gebsr 块内方向 | 块内行主序/列主序写值 |
| ACTION_SYM / ACTION_NUM | cgebsr2gebsc | 是否搬运块值 |
| NNZ_ROW / NNZ_COL | cnnz 方向 | 行计数/列计数 |
| TAIL_PAD | 尾块存在 | 边界补零路径 |

**数据检测**（对齐任务书 §2.4 与 §3.5 非法参数清单）：负尺寸、非正块尺寸、非法 descriptor/base/方向/action、损坏偏移（RowPtr 非递减/首末值不符）、越界/乱序/重复索引、nnzb 与 rowPtr 不符、容量不足、I32 与字节乘积溢出、空必需指针、设备不一致、错误 stream、别名与分配失败均明确报错，不静默 CPU 回退。

#### kernel 侧设计

1. **ccsr2gebsr nnz 阶段**：逐 CSR 元素计算块坐标 → 核内排序去重 → 与相邻核合并（rowPtr 前缀）；只读行列索引，不触碰 `csrValA`。
2. **ccsr2gebsr 数值阶段**：对每个非空块，将其覆盖的全部 CSR 坐标值写入块内对应位置（互不相同的存储坐标，无归并），未覆盖位置写复数零；`dir` 决定块内排列。
3. **cgebsr2gebsc**：第一遍统计每块列块数得 `bscColPtr`（前缀和，长度 `nb+1`，含 base）；第二遍按列散布块行索引（列内有序），NUMERIC 时整块连续搬运 `R*C` 个值。
4. **cnnz**：每列连续段载入 UB，按 `(real!=0)||(imag!=0)` 判零并规约；DIR_ROW 输出 m 个行计数、DIR_COLUMN 输出 n 个列计数；总数按方向归约写出，host/device 输出位置按 pointer mode。

```mermaid
flowchart TD
    A[Host Validate + bufferSize] --> B{算子分支}
    B -->|csr2gebsr| C[nnz 阶段: 块坐标去重有序]
    C --> D[数值阶段: 块值搬运+尾块补零]
    B -->|gebsr2gebsc| E[bscColPtr 前缀和]
    E --> F{action}
    F -->|SYMBOLIC| G[仅结构, bscVal 不写]
    F -->|NUMERIC| H[结构+块值原样搬运]
    B -->|cnnz| I[列连续段判零规约 + 总数]
    D & G & H & I --> J[异步返回]
```

#### 性能优化要点（终态）

| 优化项 | 预期效果 |
| --- | --- |
| nnz 阶段核内排序 + 归并避免全局排序 | 结构统计接近 P-001 量级 GPU 15.6 µs × (1/0.3) 预算 |
| 块值按 `R*C` 连续段整块搬运 | 数值转换免逐元素寻址 |
| 前缀和复用（计数即偏移） | cgebsr2gebsc 单遍产出结构 |
| 列连续段向量化判零 | cnnz 大矩阵（8192²）逼近 GPU×0.3 门限 |

未实测数字（上表为设计目标，未在本机实测）；上板数据在开发与验收阶段补齐。

## 支持硬件

| 支持的芯片版本 | 涉及 |
| --- | :---: |
| Ascend 950PR / 950DT（arch35/DAV_3510） | √ |
| Atlas A2/A3 | 本任务不交付 |

## 算子约束限制

1. complex64 单一 dtype；不要求转置/共轭、其他 dtype、自动微分或稠密输入。
2. ccsr2gebsr 结构统计与数值转换保持两阶段接口；`nnzb` 是非空块数而非 CSR 标量 nnz。
3. cgebsr2gebsc 单一 base 参数；SYMBOLIC 下 `bscVal` 保持调用前内容（保护值验证）。
4. cnnz 填充区不参与统计；A 与输出不可重叠；总数溢出 I32 前明确拒绝。
5. 所有接口服从 handle 绑定 stream，禁止静默 CPU 回退。
6. 同输入重复调用的结构、搬运值与整数计数确定性一致。

# 可维可测分析

## 精度标准/性能标准

### 精度验收标准

结构与计数、搬运值均为**精确比较**（混合容差标准第 0 节交由本任务制定）：

- ccsr2gebsr：`mb/nb/nnzb/bsrRowPtrC/bsrColIndC` 逐元素全等；搬运有限值实虚部逐位一致；填充零按数值零检查并报告零符号；NaN 核对位置、Inf 核对位置与符号；显式零所在块保留（ACC-001 非方阵双边补齐、ACC-002 显式零跨块与空块行、ACC-003 块内多坐标与方向交叉）。
- cgebsr2gebsc：`bscColPtr/bscRowInd` 逐元素全等；NUMERIC 值按块坐标映射全等；SYMBOLIC 保护值不变（ACC-001 矩形块列聚集、ACC-002 单块列边界与仅结构、ACC-003 特殊值全零块混合）。
- cnnz：逐行/列计数与总数全等；覆盖 ±0、纯实/纯虚非零、NaN、±Inf 与填充区保护值（ACC-001~003）；输入 A 调用前后逐位不变。

依据：[混合容差标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)。

### 性能验收标准

- 三算子各 203 条冻结清单；≥30 次采样取中位、预热 ≥10；可评估阶段逐项 `GPU_kernel_median / NPU_kernel_median >= 0.3`。
- 必测阶段：ccsr2gebsr 分 nnz / 数值 / 合计；cgebsr2gebsc 分 SYMBOLIC / NUMERIC；cnnz 固定 Device 总数模式、ROW/COLUMN 分测（P-003 两方向）。
- ccsr2gebsr 块尺寸 1×1 的 7 条（case_index 4、52、62、70、133、148、186）仅记录设备内存操作，倍率标记不可评估。
- 两端同输入/shape/分布/方向/base/块尺寸/lda/action/pointer mode；查询、分配、回读、比较在计时外。

### 内存验收标准

- 额外峰值 ≤ `max(16 MiB, 1.5 × GPU 对照额外峰值)`；物理存储 >500 MiB 时满足峰值 ≤ GPU×1.5 或 workspace ≤ 112 MiB（L2）路线之一。
- 分算子核对重点（任务书 §3.4 表）：CSR 输入 ≥ `8*nnz+4*(m+1)+4*nnz` 字节、块值按完整容量分配、SYMBOLIC 值缓冲按实际存活计量、cnnz 物理 A 为 `8*lda*n` 字节；查询字节数与实际申请量核对。

## 兼容性分析

1. 复用 ops-sparse 统一 handle、descriptor、direction、action、索引基数、状态码与构建体系；若目标仓已有同职责通用接口则复用扩展，不建重复入口。
2. 公共 ABI 变更回归已有调用者；声明、实现、导出与资源生命周期一致。
3. 历史对标 `int* pBufferSize` 语义在适配层校验窄化溢出；`m=0/n=0/nnz=0` 空指针边界按验收固定版本核对并写入接口说明。
4. 兼容回归绑定 CANN 9.2.0-beta.2 + cuSPARSE 12.6.3 标杆版本组合。

## 测试与验收方案

| 项 | 内容 |
| --- | --- |
| 功能/精度 | 三算子各自 ATK 固定 200 + 随机 800；结构/计数精确比较 + 值逐位比较；特殊值单列 |
| 性能 | 各 203 条分阶段验收；1×1 块 7 条不可评估标记；Event 参考 |
| 内存 | 分算子 baseline/peak/extra；workspace 公式与 L2 证据 |
| 非法参数 | 任务书 §3.5 清单逐项（负尺寸/溢出/别名/设备不一致等） |
| 交付件 | `task_submission/` 自验证说明、精度/性能/内存报告与日志 + API 文档 |
