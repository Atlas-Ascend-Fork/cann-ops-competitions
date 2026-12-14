# aclsparseCgpsvInterleavedBatch 算子设计文档（950）

# 需求背景（required）

## 需求来源

- 任务名称/批次：12 月社区任务「aclsparseCgpsvInterleavedBatch 算子开发（950）」。
- 合入目标仓：[cann/ops-sparse](https://gitcode.com/cann/ops-sparse)（设计文档 MR 提交至 [cann/cann-ops-competitions](https://gitcode.com/cann/cann-ops-competitions) 对应任务目录）。
- 验收流程：官方 ATK（`atk case` / `atk task`），固定 200 + 随机 800 精度用例、203 条冻结性能清单、内存三口径报告，全部在 950PR 正式验收。
- 版本基线：CANN `9.2.0-beta.2`；GPU 性能/内存标杆 CUDA Toolkit 12.6.3 对应 cuSPARSE。

## 背景介绍

### 算子功能定位

在昇腾 950 平台使用 Ascend C 实现 complex64 多组五对角线性方程组求解，对标 cuSPARSE `cusparseCgpsvInterleavedBatch_bufferSizeExt` 与 `cusparseCgpsvInterleavedBatch`，算法固定为 QR（正交分解）。每组方程 `A^(b) x^(b) = rhs^(b)`，`A^(b)` 为 m 阶五对角矩阵（`ds/dl/d/du/dw` 为距主对角线 −2/−1/0/+1/+2 的对角线），求解结果原地覆盖 RHS。数组交错存储：逻辑 shape `[m, batchCount]`，元素 `(i,b)` 位于 `i*batchCount+b`。

应用价值：五对角系统由一维高阶差分与窄带离散产生，用于数值模拟和科学机器学习中的批量隐式更新；QR 为复数窄带系统提供设备执行能力，避免展开为稠密矩阵。

### 业界对标

- 双接口流程：`bufferSizeExt` 查询 → `aclsparseCgpsvInterleavedBatch` 求解（`algo=0` 固定 QR）。
- 语义要点：交错索引必须为 `i*batchCount+b`（不可按整矩阵连续拼接）；端点行对应分量置零；求解前后五个系数数组逐位不变；QR 与带选主元等其它数值路径不得混标。

### 工程形态

- 工程模式：公共 sparse C 接口 + Ascend C kernel；公共复数 ABI `aclsparseComplex64`（`{float real; float imag;}`，8 字节，偏移 0/4，布局断言）。
- 代码落位（计划）：ops-sparse 稀疏求解器对应目录 `arch35` 子目录；workspace 查询与执行分立，公共头统一定义。

### 接口规格

```c
aclsparseStatus_t aclsparseCgpsvInterleavedBatch_bufferSizeExt(
    aclsparseHandle_t handle, int algo, int m,
    const aclsparseComplex64* ds, const aclsparseComplex64* dl,
    const aclsparseComplex64* d, const aclsparseComplex64* du,
    const aclsparseComplex64* dw, const aclsparseComplex64* x,
    int batchCount, size_t* pBufferSizeInBytes);

aclsparseStatus_t aclsparseCgpsvInterleavedBatch(
    aclsparseHandle_t handle, int algo, int m,
    aclsparseComplex64* ds, aclsparseComplex64* dl,
    aclsparseComplex64* d, aclsparseComplex64* du,
    aclsparseComplex64* dw, aclsparseComplex64* x,
    int batchCount, void* pBuffer);
```

| 参数 | 参数含义 | 数据类型 | 支持数据类型 | 约束 | 形状 | 非法值行为 |
| --- | --- | --- | --- | --- | --- | --- |
| handle | 库句柄 | 公共类型 | 公共类型 | 设备一致 | scalar | 无效返回错误，不启动 kernel |
| algo | 算法选择 | int32 | int32 | 仅 0（QR） | scalar | 其它值明确拒绝 |
| m | 方程阶数 | int32 | int32 | `1<=m<=INT_MAX` 且无溢出 | scalar | 小于 1 拒绝 |
| ds/dl/d/du/dw | 五条对角线系数 | device `aclsparseComplex64*` | complex64 | 交错布局；端点分量置零；求解前后逐位不变 | `m*batchCount` | 非法指针/设备拒绝 |
| x | RHS 输入 / 原地解输出 | device `aclsparseComplex64*` | complex64 | 交错；输出逻辑 shape `[m,batchCount]` | `m*batchCount` | 非法指针/设备拒绝 |
| batchCount | 批次数 | int32 | int32 | `1<=batchCount<=INT_MAX` 且总数无溢出 | scalar | 非法拒绝 |
| pBufferSizeInBytes | 查询输出 | host `size_t*` | size_t | 可写 | scalar | 空指针拒绝 |
| pBuffer | 工作区 | device byte buffer | — | ≥ 查询值、128 字节对齐、与输入输出不重叠 | — | 容量/对齐不足拒绝 |

接口名称及 ABI 与公共库实际类型体系一致；workspace 查询返回主机字节数；说明最大合法规模、并发 stream 约束及资源不足错误行为；不声称底层能发现任意越界指针（容量由上层封装保证）。

### 数学公式

QR 求解 `A x = rhs`：`A = Q·R`（Q 正交、R 上三角），`x = R^{-1}·Q^H·rhs`。五对角结构下 QR 可沿行/列递推消元；复数除法采用 Smith 算法（分情况缩放减少中间计算溢出），开方或 `hypot` 用于模长计算。batch 间无耦合，天然可并行。

# 需求分析（required）

## 需求描述

以 Ascend C 在 950（arch35）实现 complex64 五对角 QR 批求解（workspace 查询 + 原地求解双接口）：交错布局 `i*batchCount+b`，complex64 双 FP32 存储读写，Smith 复数除法；精度按 complex128 CPU Golden 混合容差（实虚分量 `atol=rtol=2^-13`）；性能逐例 `GPU/NPU Kernel 中位 >= 0.3`（203 条）；内存额外峰值 ≤ `max(16 MiB, 1.5 × GPU 对照)` 或 workspace ≤ L2 112 MiB。

## 需求拆解

| # | 必须回答 | 本算子结论 |
| --- | --- | --- |
| 1 | 数学定义 | 五对角 QR 批求解；QR 递推消元 + Smith 复数除法 + `hypot` |
| 2 | 接口原型 | bufferSizeExt + 求解双入口（§2.3）；仅 `algo=0` |
| 3 | 参数规格 | 任务书 §2.4 固定表；端点零约束、128 字节对齐、系数逐位不变 |
| 4 | 支持数据类型 | complex64 单一；不支持混合 dtype |
| 5 | 目标芯片与 arch 映射 | 950PR/950DT（arch35），L2 标称 112 MiB |
| 6 | 精度要求 | CPU 升 complex128 QR Golden；分量 `atol=rtol=2^-13`、匹配率 ≥0.99、最大误差 ≤ `max(1e-2, 32*ULP(g_low))` |
| 7 | 性能预期 | 203 条逐例 `GPU/NPU >= 0.3`（P-001 3118 µs 至 P-003 818 µs GPU 量级） |
| 8 | 代码架构选型 + 可行性 | batch 维满核并行、组内 QR 递推串行的映射；workspace 存旋转参数；已排除「高斯消元/选主元路径」（任务书固定 QR 且不得混标） |
| 9 | 评测来源 | 官方 ATK + complex128 独立 CPU Golden + cuSPARSE 12.6.3 标杆实测 |

# 详细设计（required）

## 算子分析

### 数学公式

对每个批次 b 独立求解：构造五对角 `A^(b)`（`ds/dl/d/du/dw` 交错读取），QR 分解 `A^(b) = Q^(b)·R^(b)`，前代/回代得 `x^(b)` 原地写入 `x` 的 RHS 区。端点约束：`i+offset` 超出 `[0,m)` 的对角分量在计算中按零处理，且输入数组这些位置的值由调用方置零（逐位不变检查覆盖全部五条对角线）。`m>=1`、`batchCount>=1`；尺寸乘法与 workspace 字节计算防溢出。

### 支持数据类型

| 类别 | 范围 |
| --- | --- |
| 值类型 | complex64（实虚各 FP32）；内部计算 FP32（或双精度累加评估），Smith 复数除法 |
| 索引/尺寸 | int32；`m*batchCount`、`6*m*batchCount*8` 字节等防溢出 |
| 工作区 | byte buffer，128 字节对齐 |

### 支持形状

- `m>=1` 任意整数（非 2 幂覆盖：ACC-002 `m=1023`、ACC-003 `m=257`）；`batchCount>=1`（1/3/16/64/256 量级覆盖）。
- 逻辑 shape `[m, batchCount]` 交错；六个数组（五对角 + x）同布局。
- 代表场景：ACC-001 `m=7,batchCount=3`；ACC-002 `m=1023,batchCount=16`；ACC-003 `m=257,batchCount=64`；另验 `m=3,batchCount=1` 边界。

## 算子实现

### 实现方案

#### 总体架构与数据流

```text
C API / Host（Validate + Query）
  handle/algo/m/batchCount 校验 → 溢出检查 → workspace 公式（host size_t）
        ↓
Device Kernel（Ascend C, arch35）
  batch 维满核映射：每核处理若干批次 b
  QR 消元：沿 i=0..m-1 递推，计算旋转/乘数并立即作用于 rhs（避免存全矩阵）
  回代：R x = Q^H rhs 原地写回 x
```

#### host 侧设计

**分核策略**：batch 维满核并行——`coreNum = min(可用核数, batchCount)`，每核 1 或多个批次；`batchCount < 核数` 时核收缩。组内 m 维递推天然串行，不跨核切分（避免组间同步）。

**数据分块和内存优化策略**：

- 交错布局下同一批次相邻元素步长为 batchCount：读取按 batch 分段（同 b 连续 m 个元素间步长 batchCount），tile 按 `[段数, 每段定长]` 组织；batchCount 为 2 幂时转置式载入提访存效率。
- workspace 布局：QR 消元的旋转/乘数参数（每行一组）+ rhs 变换缓冲；公式 `~ (参数行字节数) * m * batchCount + 对齐余量`，最大验收规模 ≤ 112 MiB（L2 路线备案）。
- 系数数组只读使用（kernel 内不回写），保证「求解前后系数逐位不变」。
- pBuffer 128 字节对齐检查在 host 校验完成。

**tilingkey 规划策略**：

| tilingKey | 条件 | 行为 |
| --- | --- | --- |
| BATCH_POW2 | batchCount 为 2 幂 | 交错访存向量化 |
| SMALL_M | m ≤ 单核 UB 容纳行数 | 全组驻 UB 消元 |
| GENERIC | 其他 | 分段递推 |

**数据检测**（对齐任务书 §2.4）：handle 有效性 → `algo==0`（其余明确拒绝）→ `m>=1`、`batchCount>=1` → 尺寸乘法与字节数溢出检查 → 指针非空与设备一致 → pBuffer 容量/对齐/重叠 → 资源不足错误行为。

#### kernel 侧设计

Init：绑定 GM 指针与 TilingData，分配本核批次区间。Process（每批次独立）：

1. CopyIn：按交错布局载入本批五条对角线与 RHS（tile 分段）。
2. QR 消元（Compute）：`i` 从 0 递推到 m−1，处理主对角下方两条次对角线；复数旋转用 Smith 除法（按实/虚分量模长分情况缩放）与 `hypot` 计算模；变换即时作用于 RHS（Givens 旋转向量法），旋转参数写入 workspace 供回代前重建 `R` 所需信息。
3. 回代（Compute）：上三角回代得解，原地覆盖本批 RHS 区。
4. CopyOut：写回本批 x；五条对角线数组不写回。

```mermaid
flowchart TD
    A[Host Validate + Query] --> B[Init: 本核批次区间]
    B --> C[CopyIn: 交错载入对角线+RHS]
    C --> D[QR 消元: Smith 除法+hypot, 变换作用于 RHS]
    D --> E[旋转参数写 workspace]
    E --> F[上三角回代]
    F --> G[CopyOut: 原地写解, 系数不动]
    G --> H[异步返回]
```

NaN/Inf/奇异矩阵按独立专项记录（不计入普通精度通过率）；同批次中仍有定义明确的系统继续与 CPU Golden 比较。

#### 性能优化要点（终态）

| 优化项 | 预期效果 |
| --- | --- |
| batch 维满核 + 组内纯本地递推 | 无组间同步，长批次场景（P-001：m=4096）扩展良好 |
| 交错访问按 batchCount 分段载入 | 2 幂 batchCount 向量化，接近连续带宽 |
| 旋转向量即时作用于 RHS | 免存完整 Q/R 矩阵，workspace 从 O(m²·b) 降到 O(m·b) |
| double buffer | RHS 与系数 tile 搬运隐藏 |

未实测数字（上表为设计目标，未在本机实测）；上板数据在开发与验收阶段补齐。

## 支持硬件

| 支持的芯片版本 | 涉及 |
| --- | :---: |
| Ascend 950PR / 950DT（arch35/DAV_3510） | √ |
| Atlas A2/A3 | 本任务不交付 |

## 算子约束限制

1. 仅支持 `algo=0`（QR）；其它算法值、转置、非交错布局、分组独立尺寸、广播、多 RHS/每组不在范围，明确拒绝。
2. 交错索引必须为 `i*batchCount+b`；QR 与带选主元/其它数值路径不得混标。
3. 端点零约束、workspace 128 字节对齐、RHS 原地覆盖、系数逐位不变均需用例证据。
4. 不得在算子接口内添加设备全局同步；支持同 handle stream 异步执行。
5. 数组间不支持的重叠别名拒绝；workspace 不足/不对齐拒绝。
6. workspace 走 L2 路线时不超过设备查询的 L2 容量（标称 112 MiB）。

# 可维可测分析

## 精度标准/性能标准

### 精度验收标准

| 输出 | CPU Golden | 判据 |
| --- | --- | --- |
| complex64 解 | complex64 系数与 RHS 升 complex128，独立构造五对角矩阵用 complex128 QR 求解；不复用被测算法 | 实、虚分量分别 `atol=rtol=2^-13`，逐点 `abs(actual-golden)<=atol+rtol*abs(golden)` 比例 ≥0.99；最大有限绝对误差 ≤ `max(1e-2, 32*ULP(g_low))` |

依据：[混合容差标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)。特殊值/奇异输入按 CPU 诊断单独分类并保存证据；记录每个 RHS 的 complex128 残差 `||A*x-rhs0||∞` 与归一化后向误差；ACC-001 小规模非对称、ACC-002 长系统多组交错（严格对角占优）、ACC-003 高批量与尺度差异；`m=3,batchCount=1` 边界与错误行为专项（错误 algo、空指针、未对齐 workspace、workspace 不足、异步失败传播、stream 并发隔离）。

### 性能验收标准

- 203 条冻结于 `test_cases/official_performance.json`（200 扩展 + 3 代表）；逐例满足 `GPU_kernel_median / NPU_kernel_median >= 0.3`（归并 solve 全部 device kernel，≥30 次采样中位、≥10 预热）。
- GPU 基线为同一 `cusparseCgpsvInterleavedBatch`（algo=0）；两端相同冻结输入、布局与计时范围；生成/传输、查询与分配、RHS 恢复在计时外。
- 代表用例：P-001 `m=4096/b=32`（GPU 3118.06 µs）；P-002 `m=16384/b=8`（12612.16 µs）；P-003 `m=1024/b=256`（818.58 µs）。

### 内存验收标准

- 额外峰值 ≤ `max(16 MiB, 1.5 × GPU 对照额外峰值)`；物理存储 >500 MiB（数据量 `6*m*batchCount*8` 字节 + workspace + 备份）时满足峰值 ≤ GPU×1.5 或 workspace 路线之一。
- 提交随 m、batchCount 变化的 workspace 公式、最大验收规模与全部验收规模上界；不能只依赖 Torch 分配器统计或未知 L2 容量推定。

## 兼容性分析

1. 与 ops-sparse 公共复数 ABI、状态码、handle/stream 体系一致；接口名与 ABI 与公共头逐参一致。
2. 若公共头已存在统一类型/状态码则复用并补兼容测试，不在私有测试头伪造声明。
3. GPU 标杆绑定 CUDA 12.6.3 cuSPARSE 实际可加载接口，不得虚构版本下限或基线耗时；未执行项标注未执行。
4. 兼容回归绑定 CANN 9.2.0-beta.2 + 950PR/950DT。

## 测试与验收方案

| 项 | 内容 |
| --- | --- |
| 功能/精度 | ATK 固定 200 + 随机 800；complex128 独立 Golden；残差与后向误差记录 |
| 边界/错误 | m=3/b=1、溢出拒绝、错误 algo、空指针、对齐、资源不足、异步失败、并发隔离 |
| 性能 | 203 条逐例 Kernel 主口径 + Event 参考；原始 trace 与输入 SHA256 归档 |
| 内存 | baseline/peak/extra；workspace 公式与 L2 证据 |
| 交付件 | `task_submission/` 自验证说明、精度/性能/内存报告与日志 |
