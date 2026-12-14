# aclsparseCgtsv2StridedBatch 算子设计文档（950）

# 需求背景（required）

## 需求来源

- 任务名称/批次：12 月社区任务「aclsparseCgtsv2StridedBatch 算子开发（950）」。
- 合入目标仓：[cann/ops-sparse](https://gitcode.com/cann/ops-sparse)（设计文档 MR 提交至 [cann/cann-ops-competitions](https://gitcode.com/cann/cann-ops-competitions) 对应任务目录）。
- 验收流程：官方 ATK（`atk case` / `atk task`），固定 200 + 随机 800 精度用例、203 条冻结性能清单、内存三口径报告，全部在 950PR 正式验收。
- 版本基线：CANN `9.2.0-beta.2`；GPU 性能/内存标杆 CUDA Toolkit 12.6.3 对应 cuSPARSE。

## 背景介绍

### 算子功能定位

在昇腾 950 平台使用 Ascend C 实现 complex64 批量三对角线性方程组求解：每组求解 `A × X = B`，`dl/d/du` 分别存放下、主、上对角线；`x` 调用前存 RHS B，求解后在原地址存解 X。系统按固定元素跨度 `batchStride`（complex64 元素计）顺序存放，第 i 个系统各数组起点为 `base + i*batchStride`。对标 cuSPARSE `cusparseCgtsv2StridedBatch_bufferSizeExt` 与 `cusparseCgtsv2StridedBatch`，提供工作区查询及求解双接口。

应用价值：固定跨度布局适用于网格线扫描、隐式时间推进等多组独立三对角系统求解，支持带填充的批次布局免批前重排，原地写回复用迭代缓冲。

### 业界对标

- 算法：对标接口无选主元，使用循环消元（CR，Cyclic Reduction）与并行循环消元（PCR）；本算子与其无选主元行为一致，不承诺任意非奇异系统数值稳定。
- 语义要点：每系统首项 `dl[i*batchStride]=0`、末项 `du[i*batchStride+m-1]=0`；`dl/d/du` 只读逐元素不变；`batchStride>m` 时只写有效 m 个元素、填充区保持原值。

### 工程形态

- 工程模式：ops-sparse 公共 C 接口 + Ascend C kernel；host 参数校验、workspace 查询、kernel 调度、公共头与导出符号、UT/ST 与说明文档。
- 代码落位（计划）：ops-sparse 稀疏求解器对应目录 `arch35` 子目录；公共复数 ABI `aclsparseComplex64`（双 float，8 字节，偏移 0/4，布局断言）。

### 接口规格

```c
aclsparseStatus_t aclsparseCgtsv2StridedBatch_bufferSizeExt(
    aclsparseHandle_t handle, int m,
    const aclsparseComplex64* dl, const aclsparseComplex64* d,
    const aclsparseComplex64* du, const aclsparseComplex64* x,
    int batchCount, int batchStride, size_t* bufferSizeInBytes);

aclsparseStatus_t aclsparseCgtsv2StridedBatch(
    aclsparseHandle_t handle, int m,
    const aclsparseComplex64* dl, const aclsparseComplex64* d,
    const aclsparseComplex64* du, aclsparseComplex64* x,
    int batchCount, int batchStride, void* workspace);
```

| 参数 | 语义 | 约束 | 非法值行为 |
| --- | --- | --- | --- |
| handle | 库上下文及绑定 stream | 有效 | 无效返回错误 |
| m | 系统阶数 | `>=3` | 越界拒绝 |
| dl/d/du | 三条对角线 | complex64，只读 | 非法指针/设备拒绝 |
| x | RHS 输入/解输出 | complex64 原位写入 | 非法指针/设备拒绝 |
| batchCount | 系统数 | 正整数 | 非法拒绝 |
| batchStride | 系统起始偏移（元素数） | `>=m` | 非法拒绝 |
| bufferSizeInBytes | workspace 查询结果 | 有效 host 输出地址 | 空指针拒绝 |
| workspace | 求解临时区 | 查询容量 + 128 字节对齐 | 不足/不对齐拒绝 |

每缓冲至少容纳 `(batchCount-1)*batchStride+m` 个元素；元素数与字节数乘法检查溢出；stride 间填充区与缓冲保护区保持不变。查询接口保持输入不变，执行只写 x 有效位置。

### 数学公式

三对角系统 `A x = b`（`m>=3`）：

```text
a_i x_{i-1} + b_i x_i + c_i x_{i+1} = f_i,   a=dl, b=d, c=du, f=x(RHS)
```

CR（循环消元）：奇偶行分组递归消元，odd 方程以 even 方程线性表出，规模减半迭代至小规模直接解，再回代还原偶行解。PCR（并行循环消元）：每步同时对奇偶行消元，`log2(m)` 步收敛到 1×1。batch 间无耦合。复数除法使用复除原语（Smith 分情况缩放）。

# 需求分析（required）

## 需求描述

以 Ascend C 在 950（arch35）实现 complex64 批量三对角求解（workspace 查询 + 原地求解双接口）：固定 `batchStride` 布局、无选主元 CR/PCR、complex64 双 FP32 与复除原语；精度按 complex128 CPU Golden 混合容差（分量 `atol=rtol=2^-13`）；性能逐例 `GPU/NPU Kernel 中位 >= 0.3`（203 条）；内存额外峰值 ≤ `max(16 MiB, 1.5 × GPU 对照)` 或 workspace ≤ L2 112 MiB。

## 需求拆解

| # | 必须回答 | 本算子结论 |
| --- | --- | --- |
| 1 | 数学定义 | 三对角无选主元 CR/PCR 批求解；batch 间独立可并行 |
| 2 | 接口原型 | bufferSizeExt + 求解双入口（§2.3） |
| 3 | 参数规格 | 任务书 §2.4 表；`m>=3`、`batchStride>=m`、端点零、填充区不变 |
| 4 | 支持数据类型 | complex64 单一；复除原语 Smith 缩放 |
| 5 | 目标芯片与 arch 映射 | 950PR/950DT（arch35），L2 标称 112 MiB |
| 6 | 精度要求 | complex128 独立 Golden + 残差复核；分量 `atol=rtol=2^-13`、匹配率 ≥0.99、最大误差 ≤ `max(1e-2, 32*ULP(g_low))` |
| 7 | 性能预期 | 203 条逐例 `GPU/NPU >= 0.3`（P-001 86.3 µs 至 P-003 28.4 µs GPU 量级） |
| 8 | 代码架构选型 + 可行性 | 短系统 PCR 全组驻 UB（大批短系统 P-003 场景）；长系统 CR 分段 + batch 维满核；已排除选主元路径（对标无选主元，任务书禁止混标） |
| 9 | 评测来源 | 官方 ATK + complex128 独立 CPU Golden + cuSPARSE 12.6.3 标杆实测 |

# 详细设计（required）

## 算子分析

### 数学公式

见上文 CR/PCR 递推；workspace 字节公式按变体计算（PCR 需两套交错缓冲按迭代翻倍跨度，CR 需分段系数缓冲），全部验收规模上界 ≤ 112 MiB（L2 路线备案）。

### 支持数据类型

| 类别 | 范围 |
| --- | --- |
| 值类型 | complex64（实虚各 FP32）；内部 FP32 计算 + Smith 复除 |
| 索引/尺寸 | int32（m、batchCount、batchStride）；乘法溢出预检 |
| 工作区 | byte buffer，128 字节对齐 |

### 支持形状

- `m>=3`（幂次/非幂次：63、257、3071、4096）、`batchCount>0`、`batchStride>=m`（等于与大于均覆盖）。
- 代表场景：ACC-001 `m=257,b=8,stride=272`；ACC-002 `m=4096,b=32,stride=4096`；ACC-003 `m=63,b=17,stride=80`；专项 `m=3,batchCount=1`。

## 算子实现

### 实现方案

#### 总体架构与数据流

```text
C API / Host（Validate + Query）
  handle/m/batchCount/batchStride 校验 → 端点零与容量/溢出检查 → workspace 公式
        ↓
Device Kernel（Ascend C, arch35）
  batch 维满核映射（每核若干系统）
  短系统（m ≤ 阈值）：PCR 全组驻 UB，log2(m) 步到 1×1 直接回写
  长系统：分段 CR（段内 PCR + 段间回代），系数按 batchStride 交错访问
  解原位写回 x 有效位置，填充区不触碰
```

#### host 侧设计

**分核策略**：batch 维满核——`coreNum = min(可用核数, batchCount)`，短系统多批（P-003：127×4096）天然高并行；长系统少批（P-001：4096×256）每核多系统内 PCR 步间全组同步仅限核内。

**数据分块和内存优化策略**：

- `batchStride == m` 时各系统连续、整段 DataCopy；`batchStride > m` 时按 `[batchCount, m]` 分段载入，跳过填充区。
- PCR 两套缓冲在 workspace 内乒乓翻转；workspace 公式 + 全部验收规模上界随查询接口返回。
- dl/d/du 只读（kernel 不回写）；x 原位写回仅 m 个有效位置。

**tilingkey 规划策略**：

| tilingKey | 条件 | 行为 |
| --- | --- | --- |
| PCR_UB | 全系统驻 UB | 短系统快速路径 |
| CR_SEG | 长系统 | 分段 CR + 回代 |
| STRIDED_PAD | batchStride > m | 分段访存跳填充 |

**数据检测**（对齐任务书 §2.1 末条）：handle → `m>=3`、`batchCount>0`、`batchStride>=m` → 元素/字节乘法溢出 → 指针非空与设备一致 → workspace 容量与 128 字节对齐 → 别名/重叠 → 资源申请失败错误码。

#### kernel 侧设计

Init：绑定 GM 指针与 TilingData，分配本核系统区间。Process（每系统/系统段独立）：

1. CopyIn：按 stride 布局载入本系统（段）dl/d/du/x。
2. Compute（消元）：PCR——按 2^k 跨度更新奇偶行系数与 RHS（复数乘加 + Smith 复除）；CR——段内前向消元得缩减系统，段间拼接回代。
3. 回代：解出 x，原位写回。
4. CopyOut：仅写有效位置；系数与填充区零写入。

```mermaid
flowchart TD
    A[Host Validate + Query] --> B[Init: 本核系统区间]
    B --> C{m ≤ UB 阈值?}
    C -->|是| D[PCR: 全组驻 UB, log2(m) 步]
    C -->|否| E[CR: 分段消元 + 段间回代]
    D --> F[1×1 直接解]
    E --> F2[回代还原全部行]
    F --> G[原位写回 x 有效位置]
    F2 --> G
    G --> H[异步返回]
```

奇异/病态/含非有限值输入按 CPU 诊断单独报告，不冒充普通正确性用例；同批内明确系统继续比较。

#### 性能优化要点（终态）

| 优化项 | 预期效果 |
| --- | --- |
| batch 维满核 + 核内 PCR 无全局同步 | 大批短系统（P-003）接近带宽受限 |
| PCR 乒乓缓冲驻 UB | 免中间 GM 往返 |
| stride 分段访存 | 带填充布局（P-002）不搬运填充区 |
| 复除用 Smith 缩放原语 | 减少溢出分支与中间量 |

未实测数字（上表为设计目标，未在本机实测）；上板数据在开发与验收阶段补齐。

## 支持硬件

| 支持的芯片版本 | 涉及 |
| --- | :---: |
| Ascend 950PR / 950DT（arch35/DAV_3510） | √ |
| Atlas A2/A3 | 本任务不交付 |

## 算子约束限制

1. 无选主元（与对标一致）；不承诺任意非奇异系统数值稳定，奇异/敏感输入单独报告。
2. 系数只读逐元素不变；解原位写 x；填充区与缓冲保护区不变。
3. `m>=3`、`batchStride>=m`；每缓冲容量 ≥ `(batchCount-1)*batchStride+m`；溢出预检。
4. workspace 128 字节对齐、按查询值分配；重复运行前恢复相同 RHS 由验收流程保证。
5. 绑定 stream 异步执行；错误参数/资源不足/适配错误码独立记录。
6. workspace 走 L2 路线时不超过设备查询的 L2 容量（标称 112 MiB）。

# 可维可测分析

## 精度标准/性能标准

### 精度验收标准

| 输出 | CPU Golden | 判据 |
| --- | --- | --- |
| complex64 解 | 独立 complex128 三对角求解 + complex128 残差复核，不复用被测实现 | 实、虚分量分别满足 `abs(actual-golden) <= 2^-13*(1+abs(golden))` 的元素比例 ≥0.99；最大有限绝对误差 ≤ `max(1e-2, 32*ULP(g_low))` |

依据：[混合容差标准第 2.1～2.3 节](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)。系数与填充区逐元素核验不变；ACC-001 严格对角占优非幂次、ACC-002 长幂次批系统（批间无串扰、重复调用）、ACC-003 非幂次多批（填充区保护值）；NaN/Inf 位置与 Inf 符号单列，NaN 内部编码不比较。

### 性能验收标准

- 203 条冻结于 `test_cases/official_performance.json`；逐例 `GPU_kernel_median / NPU_kernel_median >= 0.3`，≥30 次采样、≥10 预热；kernel 为主、Event 仅参考。
- GPU 基线必须为 `cusparseCgtsv2StridedBatch`，不借用其它算法或批布局；两端同输入/布局/workspace 配置；查询、分配、RHS 复位在计时外。
- 代表用例：P-001 `4096/256/4096`（GPU 86.29 µs）；P-002 `3071/128/3136`（38.91 µs）；P-003 `127/4096/144`（28.45 µs）。

### 内存验收标准

- 额外峰值 ≤ `max(16 MiB, 1.5 × GPU 对照额外峰值)`；物理总量 >500 MiB 时满足峰值 ≤ GPU×1.5 或 workspace 路线之一（任务书示例 m=65536、b=1024、stride=65552 四缓冲约 2,148,007,424 字节）。
- 提交 workspace 公式、全部验收规模查询结果与上界、库/运行时临时分配记录；即使对标接口无需额外存储也须核对本实现内部分配。

## 兼容性分析

1. 公共 ACLSparse 接口命名、stride 单位（complex64 元素）、只读输入与 RHS 原位语义按 ops-sparse 公共 ABI 冻结。
2. GPU 标杆绑定 CUDA 12.6.3 cuSPARSE 实际可加载接口；未测量项不写通过、不填估算基线。
3. 兼容回归绑定 CANN 9.2.0-beta.2 + 950PR/950DT；ATK JSON SHA256 与输入指纹随报告归档。

## 测试与验收方案

| 项 | 内容 |
| --- | --- |
| 功能/精度 | ATK 固定 200 + 随机 800；complex128 Golden + 残差；系数/填充区不变核验 |
| 专项 | m=3、batchCount=1、stride 边界、端点零、重复调用恢复、stream/异步、溢出/空指针/workspace 不足/对齐 |
| 性能 | 203 条逐例 Kernel 主口径 + Event 参考；原始 trace 与输入摘要 |
| 内存 | baseline/peak/extra；workspace/L2 或比例路线证据 |
| 交付件 | `task_submission/` 自验证说明、精度/性能/内存报告与日志 + UT/ST 与调用文档 |
