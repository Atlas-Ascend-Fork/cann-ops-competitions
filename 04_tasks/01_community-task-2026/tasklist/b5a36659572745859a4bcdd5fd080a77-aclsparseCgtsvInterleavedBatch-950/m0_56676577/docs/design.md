# aclsparseCgtsvInterleavedBatch（Ascend 950）算子设计文档

| 文档版本 | 日期 | 作者/团队 | 说明 |
| --- | --- | --- | --- |
| v1.0 | 2026-12-09 | m0_56676577 | 昇腾 950 平台（950PR / 950DT）`complex64` 交错布局批量三对角线性方程组求解算子 `aclsparseCgtsvInterleavedBatch` 及其工作区查询接口的设计方案与验收计划 |

> **说明**：本 PR 仅提交社区任务设计文档（计划书），阐述任务需求、公共 C ABI 契约、数学原理、高层工程与架构规划及可维可测验收方案，不包含算子源代码、核函数实现细则或内部测试日志。最终代码与工程交付将按任务书要求提交至 [ops-sparse](https://gitcode.com/cann/ops-sparse) 仓库。

# 需求背景（required）

## 需求来源

昇腾 CANN 社区任务 2026——「12月社区任务-aclsparseCgtsvInterleavedBatch算子开发（950）」。任务要求基于昇腾稀疏算子开源仓 [ops-sparse](https://gitcode.com/cann/ops-sparse) 工程框架，使用 Ascend C 在昇腾 950 平台（950PR 与 950DT）实现单精度复数（`complex64`）交错布局批量三对角线性方程组求解算子 `aclsparseCgtsvInterleavedBatch` 及其工作区查询接口 `aclsparseCgtsvInterleavedBatch_bufferSizeExt`，接口与语义对标 cuSPARSE `cusparseCgtsvInterleavedBatch_bufferSizeExt` 与 `cusparseCgtsvInterleavedBatch`。

## 背景介绍

### aclsparseCgtsvInterleavedBatch 算子应用背景与挑战

批量三对角线性方程组求解（$A^{(b)} X^{(b)} = B^{(b)},\; b = 0, \dots, \text{batchCount}-1$）是数值线性代数与科学计算中的核心基础算子。与按系统连续存储的 StridedBatch 布局不同，交错布局（Interleaved Batch）将不同批次中处于同一方程行号的元素连续存放，天然契合网格隐式时间推进、批量一维边值问题、交替方向隐式（ADI）求解以及科学机器学习中的物理约束层等场景，可在保持批量张量布局的前提下直接完成求解，避免前处理转置与格式重排开销。

在昇腾 950 平台上落地满足功能、精度、性能与内存约束的 `aclsparseCgtsvInterleavedBatch` 算子，主要面临以下挑战：

1. **交错布局寻址与严格内存契约**：数据按行主序二维 `[m, batchCount]` 组织，元素偏移为 `row * batchCount + batch`。调用前不得对输入执行转置或重排；求解接口在 ABI 层将三条对角线声明为可写指针，但算子实现须保证求解完成后 `dl`/`d`/`du` 逐元素保持不变，同时将解 `X` 原地写回右端项缓冲区 `x`，并确保批次间严格隔离。
2. **多算法独立语义与复数数值稳定性**：需完整支持三种算法枚举（`algo=0` Thomas 无主元消元、`algo=1` 部分选主元 LU、`algo=2` QR 正交分解），严禁在内部静默替换算法。复数 `complex64` 在消元与旋转过程中易受中间量上溢/下溢和舍入误差影响，需采用稳健的复数除法（如 Smith 缩放除法）与稳健模长/旋转计算保障精度。
3. **跨尺度性能与内存预算控制**：覆盖从小阶边界、非幂次尺寸到长系统与大批量场景，需在充分发挥昇腾 950 并行计算与向量化访存能力的同时，严格控制设备侧额外 HBM 峰值与工作区（workspace）规模，满足 128 字节对齐与片上缓存/内存约束。

### 拟交付模块与仓库路径规划

最终工程交付面向 `ops-sparse` 仓库，主要模块规划如下（具体内部文件组织与实现细节在代码 PR 阶段提交）：

| 模块 | 规划位置（`ops-sparse`） | 职责说明 |
| --- | --- | --- |
| 公共头文件与符号导出 | `include/cann_ops_sparse.h` 及公共导出配置 | 声明公共复数类型 `aclsparseComplex64` 及工作区查询/求解两个公共 C ABI 接口 |
| 昇腾 950 算子实现 | `sparse/` 下 `cgtsv_interleaved_batch` 对应 `arch35` 目录 | Host 侧校验、工作区查询、任务调度与 Ascend C Kernel 实现 |
| 测试与验收工程 | `test/` 下对应测试目录 | 公共 C 接口单元测试（UT）、系统测试（ST）、ATK 精度流程与性能/内存自验脚本 |
| 接口与使用文档 | 算子 README 及 API 说明文档 | 接口参数说明、布局约定、构建与复现方式 |

### 对标接口与参数能力分析

公共复数类型 `aclsparseComplex64` 包含两个 `float` 成员 `real` 与 `imag`，总大小 8 字节，成员偏移分别为 0 字节与 4 字节。公共 C 接口原型如下：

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

参数规格与约束如下表所示：

| 参数 | 输入/输出/属性 | 参数含义 | 数据类型 | 维度/布局 | 约束与异常行为 |
| --- | --- | --- | --- | --- | --- |
| `handle` | 输入 | `ops-sparse` 库上下文句柄（含绑定 stream） | `aclsparseHandle_t` | Host 句柄 | 须有效；非法/空指针明确拒绝 |
| `algo` | 属性 | 求解算法选择枚举 | `int` | Host 标量 | 仅支持 `0`（Thomas）、`1`（部分选主元 LU）、`2`（QR）；非法枚举明确拒绝 |
| `m` | 属性 | 单个三对角线性系统的阶数 | `int` | Host 标量 | `m >= 1`；非法维度明确拒绝 |
| `dl` | 输入 | 交错存储的下副对角线（每组 `dl[batch] = 0`） | `aclsparseComplex64*` | Device `[m, batchCount]` | 长度 `m * batchCount`，求解接口 ABI 为可写指针，但须保持逐元素不变 |
| `d` | 输入 | 交错存储的主对角线 | `aclsparseComplex64*` | Device `[m, batchCount]` | 长度 `m * batchCount`，求解接口 ABI 为可写指针，但须保持逐元素不变 |
| `du` | 输入 | 交错存储的上副对角线（每组 `du[(m-1)*batchCount+batch] = 0`） | `aclsparseComplex64*` | Device `[m, batchCount]` | 长度 `m * batchCount`，求解接口 ABI 为可写指针，但须保持逐元素不变 |
| `x` | 输入/输出（原位） | 调用前为右端项 $B$，求解后原位存放解 $X$ | `aclsparseComplex64*` | Device `[m, batchCount]` | 长度 `m * batchCount`，原地更新，保持批次间隔离 |
| `batchCount` | 属性 | 批量求解的独立线性系统个数 | `int` | Host 标量 | `batchCount > 0`；非法值或与 `m` 乘积溢出须在访存前拒绝 |
| `bufferSizeInBytes` | 输出 | 工作区查询接口返回的所需字节数 | `size_t*` | Host 指针 | 有效 Host 输出地址，空指针明确拒绝 |
| `workspace` | 输入（临时内存） | 执行接口使用的设备侧临时工作区 | `void*` | Device 内存 | 容量不小于查询字节数，地址须满足 128 字节对齐 |

### 算子功能分析

- **核心功能**：对 `batchCount` 组独立的三对角复数线性方程组 $A^{(b)} X^{(b)} = B^{(b)}$ 进行交错批量求解；
- **输入**：`handle`、`algo`、`m`、`dl`、`d`、`du`、`x`（输入右端项 $B$）、`batchCount`、`workspace`；
- **输出**：`x`（原位输出解 $X$）；工作区查询接口输出 `bufferSizeInBytes`；
- **支持数据类型**：`complex64`（`aclsparseComplex64`，双 `float32` 实虚部表示）；
- **支持算法**：`algo=0`（Thomas 无主元）、`algo=1`（部分选主元 LU）、`algo=2`（QR 分解）；
- **支持广播**：不支持。

# 需求分析（required）

## 需求描述

基于昇腾 950 平台（950PR / 950DT）和 `ops-sparse` 公共工程规范，使用 Ascend C 完成 `aclsparseCgtsvInterleavedBatch_bufferSizeExt` 与 `aclsparseCgtsvInterleavedBatch` 的工程化开发与验证。算子须完整支持交错布局、三种独立求解算法、原地求解、输入系数保护、128 字节对齐工作区管理与异步 stream 执行语义；在 950PR 上通过独立 CPU `complex128` Golden 的 ATK 固定 200 + 随机 800 精度验收、203 条同算法 GPU 基线性能验收以及 HBM/工作区内存约束验收。

## 需求拆解

1. **公共 ABI 与 Host 侧完备校验**：严格按照任务书声明导出 C 接口与 `aclsparseComplex64` 类型；在设备访问前完成空指针、非法 `algo`、`m < 1`、`batchCount <= 0`、`m * batchCount` 尺寸溢出、工作区对齐与容量不足、设备/张量形态与别名冲突等检查，并将错误参数、资源不足与适配错误清晰区分报告。
2. **三种求解算法严格独立实现**：按 `algo` 分别实现 Thomas（0）、部分选主元 LU（1）和 QR（2）三条独立求解路径，禁止算法间静默降级或替换；对复数除法与正交旋转采用防溢出数值策略。
3. **交错布局、原位写回与输入保护**：直接基于 `offset(row, batch) = row * batchCount + batch` 访问设备数据，不引入前置转置或重排；保证 `x` 在原缓冲地址写回解 `X`，且调用前后 `dl`、`d`、`du` 逐元素一致。
4. **工作区与内存控制**：确保工作区查询接口与求解接口在同一 `(algo, m, batchCount)` 下语义一致，严格校验 128 字节地址对齐，并将运行期额外 HBM 峰值与工作区规模控制在任务书要求范围内。
5. **全流程可复现自验闭环**：基于官方 ATK 流程完成精度用例生成、独立 CPU `complex128` Golden 对比与残差/特殊值诊断；基于冻结性能清单完成同算法 GPU/NPU Kernel 耗时与内存采集对比。

# 详细设计（required）

## 算子分析

### 数学公式与算法原理

对于每个批次索引 $b \in \{0, 1, \dots, \text{batchCount}-1\}$，三对角系数矩阵 $A^{(b)} \in \mathbb{C}^{m \times m}$ 由下副对角线 $dl^{(b)}$、主对角线 $d^{(b)}$ 与上副对角线 $du^{(b)}$ 定义（其中边界元素满足 $dl^{(b)}_0 = 0$、$du^{(b)}_{m-1} = 0$）：

$$
A^{(b)} =
\begin{pmatrix}
d^{(b)}_0 & du^{(b)}_0 & 0 & \cdots & 0 \\
dl^{(b)}_1 & d^{(b)}_1 & du^{(b)}_1 & \cdots & 0 \\
0 & dl^{(b)}_2 & d^{(b)}_2 & \ddots & \vdots \\
\vdots & \ddots & \ddots & \ddots & du^{(b)}_{m-2} \\
0 & \cdots & 0 & dl^{(b)}_{m-1} & d^{(b)}_{m-1}
\end{pmatrix}
$$

所有数组按交错布局存储，第 $r$ 行、第 $b$ 组的逻辑元素物理偏移为：

$$
\text{offset}(r, b) = r \cdot \text{batchCount} + b, \qquad 0 \le r < m,\; 0 \le b < \text{batchCount}
$$

针对不同数值条件，算子按 `algo` 提供三种标准求解策略：

1. **Thomas 无主元消元（`algo = 0`）**：
   面向严格对角占优或无须选主元的良态三对角系统，通过前向逐行消元消去下副对角线元素，随后反向回代求得 $X^{(b)}$。算法不进行行交换，计算与访存复杂度均为 $O(m)$。
2. **带部分选主元的 LU 分解（`algo = 1`）**：
   面向一般非奇异三对角系统。在前向消元第 $r$ 步比较当前主元与下副对角元素的模长，必要时执行局部行交换以抑制增长因子；交换行后引入局部次上副对角填充项（带宽增至二阶上副对角），并在回代阶段按更新后的上三角带宽反向求解 $X^{(b)}$。
3. **复数 QR 正交分解（`algo = 2`）**：
   面向条件数较敏感或需更高数值稳定性的三对角系统。在前向阶段通过一系列复数 Givens 正交旋转依次消去下副对角元，同步将旋转作用于上副对角元、填充元及右端项 $B^{(b)}$，化为上三角三带宽系统后执行反向回代求解 $X^{(b)}$。
4. **复数基础运算数值保护**：
   复数除法采用 Smith 分情况缩放算法以降低大/小量级下中间平方和上溢或下溢风险；QR 旋转中的模长计算采用稳健开方/缩放 `hypot` 策略，保障单精度复数动态范围与精度。

### 支持数据类型

- 输入与输出：`complex64`（公共类型 `aclsparseComplex64`，包含两个连续 IEEE-754 `float32` 分量 `real`、`imag`，总长 8 字节）；
- 精度参考（测试侧）：独立 CPU `complex128` 求解及残差校验。

### 支持形状

- 阶数 `m >= 1`（完整覆盖 `m = 1, 2, 3` 等小阶边界、非幂次尺寸及数千阶长系统）；
- 批次 `batchCount > 0`（完整覆盖 `batchCount = 1`、非对齐小批次及数千级大批量系统）；
- 物理元素总数 `m * batchCount` 须在安全整数范围内不发生溢出。

## 算子实现

### 实现方案

整体采用 **Host 侧契约校验与调度 + Ascend C Device 侧多核并行求解** 的分层架构，不引入外部重排或额外格式转换步骤：

```text
aclsparseCgtsvInterleavedBatch_bufferSizeExt / aclsparseCgtsvInterleavedBatch
  │
  ├─► 1. Host 侧前置校验
  │     ├─► 句柄、algo 枚举（0/1/2）、m >= 1、batchCount > 0
  │     ├─► m * batchCount 尺寸与字节数 64 位溢出检查
  │     ├─► 指针有效性、工作区 128 字节对齐与容量检查
  │     └─► 查询接口返回真实工作区字节数；执行接口进入调度
  │
  └─► 2. Device 侧多核并行执行（绑定 handle 关联 stream，保持异步语义）
        ├─► 任务划分：沿 batchCount 维度切分独立求解任务至多核，保证批次间完全隔离
        ├─► 访存模型：直接按 row * batchCount + batch 交错偏移访问，保持 dl/d/du 只读
        └─► 算法路由（严格按 algo 独立执行，禁止静默替换）：
              ├── algo = 0 : Thomas 无主元前向消元 + 反向回代
              ├── algo = 1 : 部分选主元 LU 前向消元 + 反向回代
              └── algo = 2 : 复数 Givens QR 正交消元 + 反向回代
                    └─► 原位写回解 X 至参数 x 指向缓冲区
```

#### 3.2.1 Host 侧设计

1. **参数校验与错误分级**：
   - 在任何设备内存访问前，依次校验 `handle`、`algo`（仅允许 `0/1/2`）、`m >= 1`、`batchCount > 0`、输入输出指针及 `bufferSizeInBytes` 指针；
   - 使用带溢出检测的 64 位整数计算 `m * batchCount` 及对应字节规模，防止极端尺寸下的地址回绕；
   - 对 `workspace` 指针校验 128 字节地址对齐及容量满足性，将非法参数、工作区不足和底层运行时错误明确区分返回。
2. **工作区查询与执行一致性**：
   - `bufferSizeExt` 与执行接口共享同一套工作区需求规划逻辑，确保同一 `(algo, m, batchCount)` 下的查询值与实际执行需求一致，并严格满足任务书工作区上界与片上/HBM 内存预算。
3. **分核与异步调度策略**：
   - 由于 `batchCount` 个线性系统相互独立且在交错布局下同一行跨批次连续存储，Host 侧依据 `batchCount`、`m` 及设备硬件核数动态规划多核任务分配，兼顾小批量低延迟与大批量高并发；
   - 执行阶段严格绑定 `handle` 关联的 `aclrtStream`，不插入阻塞式全流同步，保持标准异步调用语义。

#### 3.2.2 Kernel 侧设计

1. **标准流水与访存隔离**：
   - 采用 Ascend C 算子开发范式，划分为初始化（Init）与处理（Process：数据搬入 CopyIn、计算 Compute、数据写回 CopyOut）阶段；
   - 充分利用交错布局下相邻批次在内存中连续排布的特征，按批次块连续访存与向量化处理，降低非连续访存开销；
   - 输入三对角系数 `dl`/`d`/`du` 在整个求解过程中仅作只读访问，绝不回写源地址；求解结果原位写回 `x` 对应偏移，保证批次间零串扰。
2. **三算法独立路径与数值稳健性**：
   - `algo=0/1/2` 各自对应独立的消元与回代计算路径，遵循各算法数学语义，不发生跨算法静默回退；
   - 在复数运算中统一使用防溢出的缩放复数除法与稳健模长计算，处理 `m=1`、`m=2`、`m=3` 等边界阶数及非对齐批次尾块；
   - 对非有限输入或奇异/病态矩阵按任务书定义保持确定性行为，并保护输入系数与周边内存区域不被破坏。

## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Ascend 950PR（正式功能、精度、性能、内存验收平台） | √ |
| Ascend 950DT（按任务书适配支持） | √ |

## 算子约束限制

1. 仅支持 `complex64`（`aclsparseComplex64`）数据类型与行主序二维交错布局 `[m, batchCount]`（`offset = row * batchCount + batch`），不支持 StridedBatch 布局或广播；
2. 须满足 `m >= 1`、`batchCount > 0`，`algo` 仅支持 `{0, 1, 2}`；调用方须保证 `dl[batch] = 0`、`du[(m-1)*batchCount + batch] = 0`，且 `x` 与 `dl`/`d`/`du`/`workspace` 内存区域不存在非法别名重叠；
3. `workspace` 地址须满足 128 字节对齐且容量不小于同参数调用 `bufferSizeExt` 返回的字节数；
4. 求解接口为异步执行，绑定于 `handle` 所关联的 `aclrtStream`，Host 侧读取解 `X` 前须同步该 stream；
5. `algo=0`（Thomas 无主元）仅对满足无主元稳定条件（如严格对角占优）的矩阵保证数值稳定，奇异或病态输入按任务书规范单独诊断记录。

# 可维可测分析

## 精度标准 / 性能标准 / 内存标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度标准 | 以 950PR 设备输出为待测值、独立 CPU `complex128` 求解结果为唯一精度参考，完整接入官方 ATK（`atk case` / `atk task`）流程，覆盖固定 200 条用例与现场随机 800 条用例（均嵌入 ACC-001 交错稳定短系统、ACC-002 长系统多批、ACC-003 非幂次边界）。复数实部与虚部分别独立按 FLOAT32 混合容差判定：满足 `\|actual - golden\| <= 2^-13 + 2^-13 * \|golden\|` 的元素比例须 `>= 0.99`，且最大有限绝对误差不超过 `max(1e-2, 32 * ULP(g_low))`。同时逐例核对解的残差 $AX-B$、`dl`/`d`/`du` 系数逐元素不变及原位写回；特殊值（NaN/Inf）与奇异输入按规则独立统计诊断 | 任务书 §3.2 & [混合容差标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) |
| 性能标准 | 对标 CUDA Toolkit 12.6.3 同算法 `cusparseCgtsvInterleavedBatch`（禁止以 StridedBatch 或其他算法替代），基于冻结的 203 条性能用例清单（含 P-001 `1024/128/1`、P-002 `4093/64/2`、P-003 `127/4096/0`），每例预热至少 10 次、正式采样至少 30 次取中位数。以单次接口调用全部设备 kernel 耗时之和为主口径，要求逐例满足 `GPU Kernel 中位数 / NPU Kernel 中位数 >= 0.30`；Event 耗时同步采集作为参考 | 任务书 §3.3 & 配套 GPU 性能基线 |
| 内存标准 | 记录输入准备完成基线、运行期总峰值及额外 HBM 峰值（覆盖框架内外实际分配），要求 NPU 额外峰值不超过 `max(16 MiB, 1.5 × 同口径 GPU 额外峰值)`；当 I/O 物理总量（`32 * m * batchCount` 字节）超过 500 MiB 时，满足同封装峰值不超过 GPU 1.5 倍，或满足工作区上界不超过 112 MiB 且不超过实机 `ACL_DEV_ATTR_L2_CACHE_SIZE` 查询值；工作区严格 128 字节对齐 | 任务书 §3.4 |

## 兼容性分析

- **公共 ABI 兼容性**：遵循 `ops-sparse` 公共头文件与命名约定新增 `aclsparseComplex64` 及两个 `aclsparseCgtsvInterleavedBatch*` 接口，保持与 cuSPARSE 对应的参数顺序及可写指针签名兼容，不破坏已有接口的二进制兼容性；
- **模块隔离性**：算子实现与测试均置于独立的 `cgtsv_interleaved_batch` 目录与构建目标下，不影响 `ops-sparse` 仓库中既有稀疏算子的编译、导出与运行行为；
- **测试与工具链兼容**：遵循任务书要求接入官方 ATK 发布包及 PyTorch / `torch_npu` 统一封装，确保验收脚本、输入指纹与哈希校验流程在目标环境可独立复现。
