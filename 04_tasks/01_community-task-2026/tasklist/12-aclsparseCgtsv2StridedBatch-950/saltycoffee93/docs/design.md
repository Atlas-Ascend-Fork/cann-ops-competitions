# aclsparseCgtsv2StridedBatch 算子设计文档

# 需求背景（required）

## 需求来源

12 月社区任务「aclsparseCgtsv2StridedBatch 算子开发（950）」，合入 [ops-sparse](https://gitcode.com/cann/ops-sparse)，设计文档提交至 cann-ops-competitions tasklist。

## 背景介绍

### 算子功能定位

批量复数三对角线性方程组求解（strided 布局）：对 `batchCount` 个相互独立的 `m×m` 复数三对角系统 `A_i · x_i = d_i` 原地求解。对标 cuSPARSE 三步法（`_bufferSizeExt` + 主求解）。

### 业界对标

`cusparseCgtsv2StridedBatch_bufferSizeExt` / `cusparseCgtsv2StridedBatch`（CUDA Toolkit 12.6.3 cuSPARSE）：无主元批量求解，x 原位覆盖；语义差异——本任务 `batchStride` 仅要求 `≥m`（cuSPARSE 部分版本要求对齐扩展），stride 填充区须保持原值。

### 工程形态

ops-sparse Host C API + Ascend C kernel，950（arch35）SIMT 路径。仓内近亲：

- `sparse/gtsv2_strided_batch/arch35/`：FP32 strided 批量版，Cyclic Reduction（CR）两级紧凑化实现，全套 host/kernel/tiling_data。
- `sparse/cgtsv2/arch35/`：复数非批量三对角求解（含复数除法/精度处理惯例，`-ffp-contract=off -fno-fast-math` 编译选项）。
- `sparse/cgpsv_interleaved_batch/arch35/`：complex64 SIMT per-batch 模型与复数运算原语（SubProduct/DivideComponent）。

### 接口规格

```cpp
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

约束（任务书 §2.3/§2.4）：`m≥3`、`batchCount>0`、`batchStride≥m`（complex64 元素计）；每系统首项 `dl[i·batchStride]=0`、末项 `du[i·batchStride+m-1]=0`；dl/d/du 只读，x 原位覆盖，stride 填充区保持原值；每缓冲 ≥ `(batchCount-1)·batchStride+m` 个元素，乘法溢出须拒绝；workspace 128 字节对齐。dtype：complex64（实/虚部各 float32，8 B），`aclsparseComplex64` 别名与布局断言已在 `include/cann_ops_sparse.h` 定义。

### 数学公式

第 i 个系统：三对角矩阵 `A_i`（次对角 dl、主对角 d、超对角 du）作用于未知向量 `x_i`，`x_i[k]` 位于 `x[i·batchStride+k]`。CR 将系统奇偶分解为两个半尺寸三对角系统递归消元，最后回代。

# 需求分析（required）

## 需求描述

用 Ascend C 维护 `aclsparseCgtsv2StridedBatch`：complex64、strided 批量布局、无主元 CR 两级算法，混合容差精度，203 条性能用例达到 GPU Kernel 中位比 ≥0.3。

## 需求拆解

| # | 必须回答 | 本算子结论 |
| --- | --- | --- |
| 1 | 数学定义 | 批量三对角求解 `A_i x_i = d_i`，CR 无主元消元 |
| 2 | 接口原型 | bufferSizeExt + 主求解两步，签名见上 |
| 3 | 参数规格 | m≥3、batchCount>0、batchStride≥m；首末项为零；填充区不变（§2.3） |
| 4 | 支持数据类型 | complex64（实/虚 float32；实部虚部独立满足容差） |
| 5 | 目标芯片 | 950PR / ascend950，arch35 |
| 6 | 精度要求 | 实/虚部分别 `|a-g| ≤ 2^-13+2^-13·|g|` 的比例 ≥0.99，且最大有限绝对误差 ≤ max(1e-2, 32·ULP(g_low))；CPU complex128 Golden + 残差复核（§3.2） |
| 7 | 性能预期 | 203 条冻结用例逐例 `GPU Kernel 中位 / NPU Kernel 中位 ≥ 0.3`，预热 ≥10、采样 ≥30（§3.3）；基线 cusparseCgtsv2StridedBatch |
| 8 | 代码架构选型 | 复用 FP32 gtsv2_strided_batch 的 CR 两级骨架，值路径换 complex64 并复用 cgpsv 复数除法原语；FP32 版要求 batchStride 对齐 8 的限制须去掉，改为任意 `batchStride≥m`（DMA 分段按元素处理，已核对两份源码确认该差异可实现） |
| 9 | 评测来源 | ATK 固定 200 + 随机 800；性能 `test_cases/official_performance.json` 203 条 |

# 详细设计（required）

## 算子分析

### 支持数据类型

complex64 全程（系数与解）；workspace 为 complex64 中间系数平面。

### 支持形状

| 参数 | 约束 | 退化 |
| --- | --- | --- |
| m | ≥3 | m=3 最小系统直接消元 |
| batchCount | >0 | — |
| batchStride | ≥m（元素计） | stride=m 时系统紧密连续；填充区 `[k≥m)` 保持原值 |
| 缓冲长度 | ≥(batchCount-1)·batchStride+m | 溢出检查用 uint64 |

## 算子实现

### 实现方案

#### 总体架构与数据流

CR 两级紧凑化（与 FP32 版同构，值路径 complex64 化）：

1. **m≤2048**：单 batch 单线程/单核纯 UB 求解——正向逐层消元（奇偶下标抽取，紧凑化为半尺寸系数），递归至 1 后反向逐层回代。
2. **m>2048**：外层 GM 分块 CR——每轮消元按 batch 并行处理多个系统，归约系数写入 workspace 平面，剩余 ≤2048 规模落入 UB 内层路径；回代反向执行。

数据流：GM(dl/d/du/x) → UB 系数平面 → CR 消元/回代 → GM(x)，workspace 存中间紧凑系数。

#### host 侧设计

- **分核策略**：核数 = min(AIV 核数, batchCount)，每核处理连续 batch 段；batchCount < 核数时按 m 维度二分辅助切分。
- **数据分块与内存**：workspace = 中间系数平面（约 `40×m_pad` 字节/系统量级，公式随 bufferSizeExt 返回），128 B 对齐；复数 DMA 搬运按 8 B 元素对齐处理，stride 填充区读写跳过。
- **tilingkey 规划**：`m≤2048`（纯 UB）与 `m>2048`（两级）两档 + stride 对齐档（连续/跳跃）。
- **数据检测**：handle 空 → m<3/batchCount≤0/batchStride<m → 指针空 → `(batchCount-1)*batchStride+m` 溢出 → bufferSizeExt 空输出指针 → workspace 不足/未对齐拒绝。

#### kernel 侧设计

- 复数运算沿用 cgpsv 的 `Complex` 结构与除法原语（DivideComponent 采用缩放除法，避免 `out/in` 型病态），配 `-ffp-contract=off -fno-fast-math` 编译选项保证可复现精度。
- 每 batch 的 CR 消元次序固定（自上而下），保证跨 run 结果一致；奇偶抽取下标在寄存器内计算，不落 GM。
- x 原位覆盖：回代阶段直接写 `x[i·batchStride+k]`，填充区间隙不触碰。
- workspace 布局表：紧凑后系数平面 A/B（各按 batch 分块）、对齐填充。

#### 性能优化要点（终态）

- batch 内按 m 维度向量化（每线程处理一个 batch 的连续方程段），提高 UB 内层并行度。
- 大 m 场景 GM 往返是主要开销，采用 double buffer 预取下一轮系数。
- 性能门槛逐例 GPU/NPU Kernel 中位比 ≥0.3（GPU 基线示例：P-001 4096/256/4096→86.29µs、P-003 127/4096/144→28.449µs）。本机 NPU 冒烟未通过（PREWARM: INVALID），上述及后续上板数字**未在本机实测**，以官方验收环境为准。
- 内存：NPU 额外峰值 ≤ max(16 MiB, 1.5×GPU)；I/O>500 MiB（complex64 四缓冲按 `(batchCount-1)·batchStride+m` 计，示例 m=65536、bc=1024、stride=65552 时约 2.15 GB）时二选一：① ≤1.5×GPU 峰值；② workspace ≤112 MiB（117,440,512 B，= L2 容量）并提交片上使用证据。

## 支持硬件

| 支持的芯片版本 | 涉及 |
| --- | --- |
| Atlas 950PR（ascend950，arch35） | ✅ 本任务目标 |
| Atlas A2/A3（arch22） | ❌ 不涉及 |

## 算子约束限制

- 无主元求解：数值不稳定性按 cuSPARSE 同等行为处理（不做奇异保护，golden 以 CPU complex128 全精度消元为准）。
- 仅 strided 布局；interleaved 布局由另一接口 `aclsparseCgtsvInterleavedBatch` 承担。
- 不支持 m<3、batchStride<m；填充区写入禁止。

# 可维可测分析（required）

## 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度标准 | 实/虚部分别混合容差（比例 ≥0.99 且 max err ≤ max(1e-2, 32·ULP)）；CPU complex128 Golden；残差、系数及填充区检查 | 任务书 §3.2 |
| 性能标准 | 203 条冻结用例逐例 Kernel 中位比 ≥0.3；预热 ≥10、采样 ≥30；Event 仅参考 | 任务书 §3.3 |
| 内存标准 | 额外峰值 ≤ max(16 MiB, 1.5×GPU)；>500 MiB 二选一路线，workspace ≤112 MiB 且 ≤ 实测 L2 | 任务书 §3.4 |

## 测试概览

- 精度：ATK 固定 200 + 随机 800、complex128 CPU Golden、逐例比较与残差复核；专项覆盖 m=3、batchCount=1、stride 边界、端点零、系数不变、RHS 原位更新、填充区不变、重复调用恢复。
- 性能：203 条固定清单（`official_performance.json`），GPU/NPU 同清单逐例核对输入指纹。
- 复现入口：交付件 `task_submission/1 自验证步骤说明.md`。

## 兼容性分析

新增接口，不修改公共头与既有算子；`aclsparseComplex64` 复用仓内 ABI 别名。FP32 同布局算子保持不变。无跨 arch/产品线波及。
