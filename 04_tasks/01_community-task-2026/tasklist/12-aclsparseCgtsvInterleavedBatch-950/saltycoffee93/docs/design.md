# aclsparseCgtsvInterleavedBatch 算子设计文档

# 需求背景（required）

## 需求来源

12 月社区任务「aclsparseCgtsvInterleavedBatch 算子开发（950）」，合入 [ops-sparse](https://gitcode.com/cann/ops-sparse)，设计文档提交至 cann-ops-competitions tasklist。

## 背景介绍

### 算子功能定位

批量复数三对角线性方程组求解（interleaved 布局）：对 `batchCount` 个独立的 `m×m` 复数三对角系统 `A_i·x_i = d_i` 求解，按 `algo` 选择三种算法之一（Thomas / 部分选主元 LU / QR）。对标 cuSPARSE 三步法（`_bufferSizeExt` + 主求解）。

### 业界对标

`cusparseCgtsvInterleavedBatch_bufferSizeExt` / `cusparseCgtsvInterleavedBatch`（CUDA Toolkit 12.6.3 cuSPARSE）。语义差异点：求解接口的 dl/d/du 形式上为可写指针（对标 ABI），但**结果须逐元素不变**；`algo` 非法值明确拒绝，不得静默替换。

### 工程形态

ops-sparse Host C API + Ascend C kernel，950（arch35）SIMT 路径。仓内近亲：

- `sparse/gtsv_interleaved_batch/arch35/`：FP32 interleaved 批量版，SIMT 每线程独立解一个 batch 的 Thomas 前向消元 + 回代（当前仅 algo=0）。
- `sparse/cgpsv_interleaved_batch/arch35/`（op/cgpsvInterleavedBatch 分支）：complex64 SIMT per-batch 模型、酉 Givens 旋转 QR（五对角）、复数原语（SubProduct/DivideComponent）、SIMT Launcher 与 workspace 公式模板。

### 接口规格

```cpp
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

约束（任务书 §2.3/§2.4）：`m≥1`、`batchCount>0`；布局行主序 `[m, batchCount]`，元素 `(row, batch)` 位于 `row·batchCount + batch`；`dl[batch]=0`、`du[(m-1)·batchCount+batch]=0`；数组含 `m·batchCount` 个 complex64。`algo`：0=Thomas（无主元）、1=部分选主元 LU、2=QR；非法 algo 拒绝。workspace 128 字节对齐。dtype complex64（实/虚部各 float32）。

### 数学公式

第 b 个系统：三对角 `A_b x_b = d_b`，`x_b[k] = x[k·batchCount + b]`。三种算法分别：Thomas 前向消元 + 回代；带行交换的部分选主元 LU 分解 + 两三角求解；基于酉 Givens 旋转的 QR 分解 + 上三角回代。

# 需求分析（required）

## 需求描述

用 Ascend C 维护 `aclsparseCgtsvInterleavedBatch`：complex64、interleaved 布局、三种算法可选，混合容差精度，203 条性能用例逐例达到 GPU Kernel 中位比 ≥0.3。

## 需求拆解

| # | 必须回答 | 本算子结论 |
| --- | --- | --- |
| 1 | 数学定义 | 批量三对角求解，algo 0/1/2 三算法（§2.3） |
| 2 | 接口原型 | bufferSizeExt + 主求解两步，algo 入参 |
| 3 | 参数规格 | m≥1、batchCount>0；interleaved 行主序布局；dl/d/du 求解后逐位不变（§2.3/§2.4） |
| 4 | 支持数据类型 | complex64 全程 |
| 5 | 目标芯片 | 950PR / ascend950，arch35 |
| 6 | 精度要求 | 实/虚部分别 `|a-g| ≤ 2^-13+2^-13·|g|` 比例 ≥0.99，最大有限误差 ≤ max(1e-2, 32·ULP(g_low))；覆盖三种 algo（§3.2） |
| 7 | 性能预期 | 203 条冻结用例逐例 `GPU Kernel 中位 / NPU Kernel 中位 ≥ 0.3`，基线必须同 algo 的 cusparseCgtsvInterleavedBatch（禁用 StridedBatch 或换 algo 替代，§3.3） |
| 8 | 代码架构选型 | algo=0 复用 FP32 gtsv_interleaved_batch 的 Thomas 骨架换 complex64；algo=1 新写部分选主元 LU（batch 内行交换在寄存器/UB 内完成）；algo=2 复用 cgpsv 的酉 Givens QR（三对角退化到无填充对角线）；可行性已核对两份近亲源码 |
| 9 | 评测来源 | ATK 固定 200 + 随机 800；ACC-001/002/003 三场景逐 algo；性能 203 条 `test_cases/official_performance.json` |

# 详细设计（required）

## 算子分析

### 支持数据类型

complex64 全程（系数、解与 workspace 因子平面）。

### 支持形状

| 参数 | 约束 | 退化 |
| --- | --- | --- |
| m | ≥1 | m=1 单方程直接除 |
| batchCount | >0 | — |
| 布局 | 行主序 [m, batchCount]，数组 m·batchCount 个 complex64 | �末项为零约束见 §2.3 |

## 算子实现

### 实现方案

#### 总体架构与数据流

SIMT per-batch 模型（每线程独立处理一个 batch 的整个三对角系统），单 kernel 按 algo 分支：

1. **algo=0（Thomas）**：前向消元系数 `d'[i]` 存 workspace（`m×batchCount` complex64 平面），`b'[i]` 原位写入 x，回代反向读出。
2. **algo=1（部分选主元 LU）**：batch 内三对角 LU 带相邻行部分选主元（行交换与乘数在寄存器完成），L 乘数与 U 因子写 workspace 两平面，回代两段。
3. **algo=2（QR）**：酉 Givens 旋转逐行消除次/超对角（复用 cgpsv 的 CgpsvGivens），R 因子平面存 workspace，后向酉变换回代；三对角系统无五对角 fill-in，workspace 小于 cgpsv。

数据流：GM(dl/d/du/x interleaved) → 每线程 UB/寄存器载入本 batch 序列 → 消元/分解 → GM(x)。

#### host 侧设计

- **分核策略**：block 数 = min(⌈batchCount/线程组宽�quist┘, AIV 核数)，网格跨步覆盖全部 batch。
- **数据分块与内存**：workspace 按 algo 分别给出公式（bufferSizeExt 返回），因子平面 128 B 对齐；interleaved 访问天然按 batch 跨步，每线程顺序读 `x[b], x[bc+b], …`。
- **tilingkey 规划**：按 algo（0/1/2）取值；m=1 快路径单列。
- **数据检测**：handle 空 → algo 非法（明确拒绝）→ m<1/batchCount≤0 → 指针空 → `m·batchCount` 乘法溢出 → workspace 不足/未对齐。

#### kernel 侧设计

- 复数原语复用 cgpsv：`Complex` 结构、SubProduct、DivideComponent（缩放除法），`-ffp-contract=off -fno-fast-math` 编译选项。
- **dl/d/du 逐位不变**：kernel 只读三系数数组；algo=1 的行交换仅在 workspace 因子平面与 x 上体现，原数组不写。
- 消元/回代次序固定，跨 run 一致；奇异/零主元行为按 cuSPARSE（无保护），由 CPU complex128 golden 按相同算法形态生成参考。
- workspace 布局表：按 algo 给出平面数与大小公式（Thomas 1 平面、LU 2 平面、QR 1~2 平面），上限校验溢出返回 INVALID_VALUE。

#### 性能优化要点（终态）

- interleaved 布局下同 batch 元素跨步 `batchCount`，全局访存合并依赖同线程连续读多 batch 或按线程块内转置预取——采用块内转置预取（batch 维 × m 维 tile）降低跨步访问。
- algo=1/2 分支独立 kernel 实例化，避免运行时分支惩罚。
- 性能门槛逐例同 algo GPU 基线中位比 ≥0.3（GPU 基线示例：P-001 1024/128/1→439.559µs、P-003 127/4096/0→89.2495µs）。本机 NPU 冒烟未通过（PREWARM: INVALID），上板数字**未在本机实测**，以官方验收环境为准。
- 内存：NPU 额外峰值 ≤ max(16 MiB, 1.5×GPU)；>500 MiB 二选一（≤1.5×GPU 或 workspace ≤112 MiB=L2 容量），按 algo=0/1/2 分别提交 workspace 查询/公式/上界。

## 支持硬件

| 支持的芯片版本 | 涉及 |
| --- | --- |
| Atlas 950PR（ascend950，arch35） | ✅ 本任务目标 |
| Atlas A2/A3（arch22） | ❌ 不涉及 |

## 算子约束限制

- 仅 interleaved 布局；strided 布局由 `aclsparseCgtsv2StridedBatch` 承担。
- 无主元 Thomas 的数值不稳定性按 cuSPARSE 同等行为；algo 非法显式报错。
- dl/d/du 求解后必须逐位不变（对标 ABI 可写指针的历史包袱）。

# 可维可测分析（required）

## 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度标准 | 实/虚部分别混合容差（≥0.99 且 max err ≤ max(1e-2, 32·ULP)）；CPU complex128 Golden；三 algo 全覆盖 | 任务书 §3.2 |
| 性能标准 | 203 条冻结用例逐例同 algo GPU/NPU Kernel 中位比 ≥0.3；预热 ≥10、采样 ≥30 | 任务书 §3.3 |
| 内存标准 | 额外峰值 ≤ max(16 MiB, 1.5×GPU)；>500 MiB 二选一路线，workspace ≤112 MiB 且 ≤ 实测 L2 | 任务书 §3.4 |

## 测试概览

- 精度：ATK 固定 200 + 随机 800；ACC-001（m=257/bc=32）、ACC-002（m=2048/bc=64）、ACC-003（m=63/bc=17）逐 algo；dl/d/du 前后哈希比对；特殊值（NaN/Inf/±0）与奇异系统单列诊断。
- 性能：203 条固定清单逐例同 algo 基线；kernel 为主、Event 仅参考。
- 复现入口：交付件 `task_submission/1 自验证步骤说明.md`。

## 兼容性分析

新增接口，不修改公共头与既有算子；`aclsparseComplex64` 复用仓内 ABI 别名。FP32 同布局算子与 cgpsv 五对角算子保持不变。无跨 arch/产品线波及。
