# aclsparseCgtsvInterleavedBatch 算子设计文档（950）

# 需求背景（required）

## 需求来源

- 任务名称/批次：12 月社区任务「aclsparseCgtsvInterleavedBatch 算子开发（950）」。
- 合入目标仓：[cann/ops-sparse](https://gitcode.com/cann/ops-sparse)（设计文档 MR 提交至 [cann/cann-ops-competitions](https://gitcode.com/cann/cann-ops-competitions) 对应任务目录）。
- 验收流程：官方 ATK（`atk case` / `atk task`），固定 200 + 随机 800 精度用例（覆盖三种 algo）、203 条冻结性能清单、内存三口径报告，全部在 950PR 正式验收。
- 版本基线：CANN `9.2.0-beta.2`；GPU 性能/内存标杆 CUDA Toolkit 12.6.3 对应 cuSPARSE。

## 背景介绍

### 算子功能定位

在昇腾 950 平台使用 Ascend C 实现 complex64 批量三对角线性方程组求解：每组求解 `A × X = B`，`x` 调用前存 RHS B，求解后在原地址存解 X。各系统按「同一方程位置的 batch 元素连续」交错存放：行主序二维 `[m, batchCount]`，元素 `offset(row,batch) = row*batchCount + batch`（与 StridedBatch 布局完全不同）。对标 cuSPARSE `cusparseCgtsvInterleavedBatch_bufferSizeExt`、`cusparseCgtsvInterleavedBatch`，支持三种算法由 `algo` 选择：

| algo | 算法 | 特点 |
| --- | --- | --- |
| 0 | Thomas（无选主元） | 逐行消元递推；奇异/敏感输入单独记录 |
| 1 | 部分选主元 LU | 消元时选合适主元，数值更稳 |
| 2 | QR | 正交分解求解 |

### 业界对标

- 对标求解接口将 dl/d/du 声明为可写指针；本任务保持该 ABI 签名，但要求求解后 dl/d/du **逐元素不变**（不得以 const 改签名隐藏差异，也不得实际改写）。
- 禁止静默以其他 algo 替换后仍按原 algo 报告通过；GPU 性能基线按相同 algo 的 `cusparseCgtsvInterleavedBatch` 实测，禁止用 StridedBatch 或别的 algo 代替。

### 工程形态

- 工程模式：ops-sparse 公共 C 接口 + Ascend C kernel；host 校验、workspace 查询、kernel 调度、公共声明/导出、UT/ST 与文档。
- 代码落位（计划）：ops-sparse 稀疏求解器对应目录 `arch35` 子目录；公共复数 ABI `aclsparseComplex64`（双 float，8 字节，偏移 0/4，布局断言）。

### 接口规格

```c
aclsparseStatus_t aclsparseCgtsvInterleavedBatch_bufferSizeExt(
    aclsparseHandle_t handle, int algo, int m,
    const aclsparseComplex64* dl, const aclsparseComplex64* d,
    const aclsparseComplex64* du, const aclsparseComplex64* x,
    int batchCount, size_t* bufferSizeInBytes);

aclsparseStatus_t aclsparseCgtsvInterleavedBatch(
    aclsparseHandle_t handle, int algo, int m,
    aclsparseComplex64* dl, aclsparseComplex64* d,
    aclsparseComplex64* du, aclsparseComplex64* x,
    int batchCount, void* workspace);
```

| 参数 | 语义 | 约束 | 非法值行为 |
| --- | --- | --- | --- |
| handle | 库上下文及绑定 stream | 有效 | 无效返回错误 |
| algo | 求解策略 | 0 Thomas / 1 部分选主元 LU / 2 QR | 非法枚举明确拒绝 |
| m | 系统阶数 | `>=1` | 越界拒绝 |
| dl/d/du | 交错三对角数据 | complex64；ABI 可写指针但结果不变 | 非法指针/设备拒绝 |
| x | RHS 与解 | complex64，原位更新 | 非法指针/设备拒绝 |
| batchCount | 系统数 | 正整数 | 非法拒绝 |
| bufferSizeInBytes | workspace 查询大小 | 有效 host 输出地址 | 空指针拒绝 |
| workspace | 临时工作区 | 查询容量，128 字节对齐 | 不足/不对齐拒绝 |

所有数组长度 `m*batchCount` 个元素；位置按 `row*batchCount+batch`；计算溢出必须在地址访问前拒绝。每系统 `dl[batch]=0`、`du[(m-1)*batchCount+batch]=0`。

### 数学公式

三对角系统 `A x = b`（`a=dl, b=d, c=du, f=x`）：

- **Thomas（algo=0）**：前向消元 `c'_i = c_i / b_i`、`f'_i = (f_i - a_i f'_{i-1}) / b'_i` 递推，再回代；不选主元。
- **部分选主元 LU（algo=1）**：逐行在 `a/b` 间选模大者为主元，交换等效变换并记录行交换系数，LU 分解后前代回代。
- **QR（algo=2）**：Givens 旋转逐行正交消元，`A = QR`，旋转即时作用于 RHS，上三角回代；复数旋转用 Smith 复除与 `hypot`。

# 需求分析（required）

## 需求描述

以 Ascend C 在 950（arch35）实现 complex64 交错布局三对角批求解，覆盖三种 algo 并按 algo 分别记录精度、workspace 与性能：精度按 complex128 CPU Golden 混合容差（分量 `atol=rtol=2^-13`）；性能逐例 `GPU/NPU 求解 Kernel 中位 >= 0.3`（203 条，同 algo GPU 基线）；内存额外峰值 ≤ `max(16 MiB, 1.5 × GPU 对照)` 或按 algo workspace ≤ L2 112 MiB。

## 需求拆解

| # | 必须回答 | 本算子结论 |
| --- | --- | --- |
| 1 | 数学定义 | 三对角批求解 × 三算法（Thomas/LU/QR）；batch 维独立并行 |
| 2 | 接口原型 | bufferSizeExt + 求解双入口，`algo` 入参（§2.3） |
| 3 | 参数规格 | 任务书 §2.4 表；`m>=1`、端点零、系数不变、RHS 原位 |
| 4 | 支持数据类型 | complex64 单一；Smith 复除 + `hypot` |
| 5 | 目标芯片与 arch 映射 | 950PR/950DT（arch35），L2 标称 112 MiB |
| 6 | 精度要求 | complex128 独立 Golden + 残差复核；分量 `atol=rtol=2^-13`、匹配率 ≥0.99、最大误差 ≤ `max(1e-2, 32*ULP(g_low))` |
| 7 | 性能预期 | 203 条逐例 `GPU/NPU >= 0.3`，三 algo 同基线实测（P-001 LU 439.6 µs、P-002 QR 2539.1 µs、P-003 Thomas 89.2 µs GPU 量级） |
| 8 | 代码架构选型 + 可行性 | 交错布局按 batch 维满核（同位置连续，向量化读 batch 段）；三 algo 独立 kernel 共享寻址骨架；已排除「调用前转置成系统连续」（任务书禁止重排） |
| 9 | 评测来源 | 官方 ATK + complex128 独立 CPU Golden + cuSPARSE 12.6.3 同 algo 标杆实测 |

# 详细设计（required）

## 算子分析

### 数学公式

见上文三算法递推；workspace 按 algo 分别给出公式（Thomas 最小、LU 需选主元行交换记录、QR 需旋转参数），全部验收规模上界 ≤ 112 MiB（L2 路线备案）。

### 支持数据类型

| 类别 | 范围 |
| --- | --- |
| 值类型 | complex64（实虚各 FP32）；内部 FP32 计算 + Smith 复除 + `hypot` |
| 索引/尺寸 | int32（m、batchCount）；`m*batchCount` 与字节乘法溢出预检 |
| 工作区 | byte buffer，128 字节对齐 |

### 支持形状

- `m>=1`（专项 m=1/2/3）、`batchCount>0`；幂次/非幂次（63、257、2048、4093）。
- 代表场景：ACC-001 `m=257,b=32`（algo=0/1/2）；ACC-002 `m=2048,b=64`（algo=1/2）；ACC-003 `m=63,b=17`（algo=0/1/2 + 选主元/近奇异行为约定用例）。

## 算子实现

### 实现方案

#### 总体架构与数据流

```text
C API / Host（Validate + Query）
  handle/algo/m/batchCount 校验 → 溢出预检 → workspace 公式（按 algo）
        ↓
Device Kernel（Ascend C, arch35，三 algo 独立 kernel 共享寻址）
  batch 维满核映射：每核连续 batch 段（同方程位置元素连续，天然向量化）
  algo=0：Thomas 前向递推 + 回代
  algo=1：部分选主元 LU（行内选主元 + 交换系数）+ 前代回代
  algo=2：Givens 旋转 QR（Smith 复除 + hypot）+ 上三角回代
  解原位写回 x；dl/d/du 不回写
```

#### host 侧设计

**分核策略**：batch 维满核——`coreNum = min(可用核数, batchCount)`，每核连续 batch 段；组内 m 维串行递推，无组间同步。大批短系统（P-003：127×4096）高并行；长系统（P-002：4093×64）每核内全方程递推。

**数据分块和内存优化策略**：

- 交错布局下同方程位置的 batch 元素连续：按 `[row] × [batch 段]` tile 载入，向量化读写；这是本布局相对 StridedBatch 的访存优势。
- Thomas/LU 递推的中间量（`c'`、主元/交换系数、旋转参数）按行存放于 workspace，行间独立于 batch 维。
- workspace 按 algo 公式查询；128 字节对齐在 host 校验；查询与执行使用同一 algo/m/batchCount。

**tilingkey 规划策略**：

| tilingKey | 条件 | 行为 |
| --- | --- | --- |
| ALGO_THOMAS / ALGO_LU / ALGO_QR | algo 值 | 三条计算路径（或分 kernel） |
| SMALL_M | m ≤ UB 容纳行数 | 全组驻 UB |
| BATCH_VEC | batch 段长度 ≥ 向量宽 | 向量化载入 |

**数据检测**（对齐任务书 §2.1 末条与 §3.5）：handle → algo 合法枚举 → `m>=1`、`batchCount>0` → 尺寸乘积溢出（地址访问前）→ 指针非空/设备一致 → workspace 容量与对齐 → 别名/重叠 → 资源不足错误码。

#### kernel 侧设计

Init：绑定 GM 指针与 TilingData，分配本核 batch 段。Process（每系统独立）：

1. CopyIn：按交错布局载入本系统 dl/d/du/x。
2. Compute：
   - Thomas：前向 `b'_i, f'_i` 递推（复数乘除 Smith 缩放），后向回代。
   - LU：行内 `|a_i·x_{i-1}|` 与 `|b'_i|` 比较（模长用实虚平方和比较，不开方），选主元并记录交换系数；LU 后前代回代。
   - QR：Givens 旋转逐行消下双对角，`hypot` 计算模，旋转作用于 RHS；上三角回代。
3. CopyOut：解写回 x 原地址；dl/d/du 零写入。

```mermaid
flowchart TD
    A[Host Validate + Query] --> B[Init: 本核 batch 段]
    B --> C{algo}
    C -->|0 Thomas| D[前向递推 + 回代]
    C -->|1 LU| E[行内选主元 LU + 前代回代]
    C -->|2 QR| F[Givens 旋转 + 上三角回代]
    D & E & F --> G[解原位写 x, 系数不动]
    G --> H[异步返回]
```

algo=0 的奇异/敏感输入单独记录；非有限传播仅当行为定义清楚时纳入，否则归拒绝/分类专项；同批明确系统继续与 CPU Golden 比较。

#### 性能优化要点（终态）

| 优化项 | 预期效果 |
| --- | --- |
| 交错布局 batch 段向量化访存 | 同位置连续读写，接近满带宽（相对 Strided 布局免转置） |
| 三 algo 独立 kernel 免运行时分支 | 消元内层无枚举判断 |
| QR 旋转即时作用 RHS | 免存完整 Q，workspace 降为 O(m·b) |
| LU 主元比较用平方和 | 免 `hypot` 开方（QR 路径才需要） |

未实测数字（上表为设计目标，未在本机实测）；上板数据在开发与验收阶段补齐。

## 支持硬件

| 支持的芯片版本 | 涉及 |
| --- | :---: |
| Ascend 950PR / 950DT（arch35/DAV_3510） | √ |
| Atlas A2/A3 | 本任务不交付 |

## 算子约束限制

1. 交错地址 `row*batchCount+batch`；调用前不得转置或重排数据。
2. algo 不被静默替换；非法枚举明确拒绝；dl/d/du 求解后逐元素不变。
3. Thomas 无选主元，不承诺任意矩阵稳定；algo=0 奇异/敏感输入单独记录。
4. workspace 查询与执行同 algo/m/batchCount；128 字节对齐；不足拒绝。
5. 绑定 stream 异步语义；系数与填充语义、重复调用恢复由验收流程保证。
6. workspace 走 L2 路线时不超过设备查询的 L2 容量（标称 112 MiB）。

# 可维可测分析

## 精度标准/性能标准

### 精度验收标准

| 输出 | CPU Golden | 判据 |
| --- | --- | --- |
| complex64 解（分 algo） | 独立 complex128 三对角求解 + 残差复核，不复用待测实现 | 实、虚分量分别满足 `abs(actual-golden) <= 2^-13*(1+abs(golden))` 的比例 ≥0.99；最大有限绝对误差 ≤ `max(1e-2, 32*ULP(g_low))` |

依据：[混合容差标准第 2.1～2.3 节](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)。系数逐元素不变、`AX-B` 残差记录；ACC-001~003 覆盖三 algo 与非幂次；每例保存 seed、采样配置、algo、比较器与实际后端；NaN/Inf 位置与 Inf 符号单列，NaN 内部编码不比较。

### 性能验收标准

- 203 条冻结于 `test_cases/official_performance.json`（覆盖 m、batchCount、三 algo、幂次/非幂次）；逐例 `GPU/NPU 求解 Kernel 中位 >= 0.3`，≥30 次采样、≥10 预热；kernel 为主、Event 仅参考。
- GPU 基线同 algo 实测，禁止代用；输入生成、传输、查询/分配、RHS 复位在计时外；性能输入有限稳定。
- 代表用例：P-001 `1024/128/algo=1`（GPU 439.56 µs）；P-002 `4093/64/algo=2`（2539.15 µs）；P-003 `127/4096/algo=0`（89.25 µs）。

### 内存验收标准

- 额外峰值 ≤ `max(16 MiB, 1.5 × GPU 对照额外峰值)`；I/O 物理总量 >500 MiB（`32*m*batchCount` 字节，x 原位只计一缓冲）时满足峰值 ≤ GPU×1.5 或 workspace 路线之一。
- 按 algo=0/1/2 分别提交 workspace 查询结果、公式与全部验收规模上界；128 字节对齐与实际分配分别报告；不只依 Torch 分配器统计。

## 兼容性分析

1. 公共 ACLSparse 接口、交错布局语义与 ABI 冻结；保持对标签名（dl/d/du 可写指针）而实现不改写。
2. GPU 标杆绑定 CUDA 12.6.3 cuSPARSE 同 algo 接口；未测项目写未验证、不填估算基线。
3. 兼容回归绑定 CANN 9.2.0-beta.2 + 950PR/950DT；ATK JSON SHA256 与输入指纹随报告归档。

## 测试与验收方案

| 项 | 内容 |
| --- | --- |
| 功能/精度 | ATK 固定 200 + 随机 800；complex128 Golden + 残差；三 algo 与非法枚举专项 |
| 专项 | 交错 offset、m=1/2/3、batchCount=1、系数不变、RHS 原位、对齐/不足、溢出、stream 异步、重复调用 |
| 性能 | 203 条同 algo GPU 基线；Kernel 主口径 + Event 参考；trace 与指纹归档 |
| 内存 | 按 algo workspace 证据；L2 或 500 MiB 峰值比例路线 |
| 交付件 | `task_submission/` 自验证说明、精度/性能/内存报告与日志 + UT/ST 与接口/布局说明 |
