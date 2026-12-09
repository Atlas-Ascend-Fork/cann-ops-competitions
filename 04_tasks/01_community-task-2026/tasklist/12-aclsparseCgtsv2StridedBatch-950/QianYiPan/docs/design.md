# aclsparseCgtsv2StridedBatch（Ascend 950）算子设计文档

| 项目 | 内容 |
| :--- | :--- |
| **社区任务** | `12-aclsparseCgtsv2StridedBatch-950` |
| **贡献者 / 团队** | QianYiPan |
| **文档版本** | v1.0，设计评审稿 |
| **编写日期** | 2026-12-09 |
| **目标产品** | Ascend 950 系列（Ascend 950PR / 950DT；架构标识 `DAV_3510`，仓内目录 `arch35`） |
| **开发环境** | CANN 9.1.0+、Ascend C（SIMT）、ATK、独立 CPU `complex128` Golden |
| **目标代码仓** | [cann/ops-sparse](https://gitcode.com/cann/ops-sparse) |
| **目标代码路径** | 实现：`sparse/gtsv2_strided_batch/arch35/`；测试：`test/gtsv2_strided_batch/arch35/` |

---

# 需求背景（required）

## 需求来源

- **任务页面**：CANN 社区任务 2026（2026 年 12 月）——`12-aclsparseCgtsv2StridedBatch-950` 算子开发任务
- **任务目标**：在昇腾 950 平台（Ascend 950PR / 950DT，`arch35` / `DAV_3510`）上，基于 [ops-sparse](https://gitcode.com/cann/ops-sparse) 开源仓工程框架，使用 Ascend C 编程语言实现 `complex64`（`aclsparseComplex64`）批量三对角线性方程组求解算子 `aclsparseCgtsv2StridedBatch_bufferSizeExt` 与 `aclsparseCgtsv2StridedBatch`，分别对标 cuSPARSE `cusparseCgtsv2StridedBatch_bufferSizeExt` 与 `cusparseCgtsv2StridedBatch`，完成设计、开发、测试全流程工作，验收通过后合入昇腾算子开源仓。
- **适配硬件**：Ascend 950PR（正式验收）、Ascend 950DT（`arch35` / `DAV_3510`，纯 Vector Core `KERNEL_TYPE_AIV_ONLY` + SIMT）
- **软件栈版本**：CANN 9.1.0+，Ascend C SIMT API
- **目标代码仓**：https://gitcode.com/cann/ops-sparse
- **提交团队/账号**：QianYiPan

## 背景介绍

### aclsparseCgtsv2StridedBatch 算子实现优化

`aclsparseCgtsv2StridedBatch` 用于求解 `batchCount` 组相互独立的 $m \times m$ 复数三对角线性方程组：

$$A^{(b)} X^{(b)} = B^{(b)}, \quad b \in [0, \text{batchCount})$$

其中每个系统由下对角线 `dl`、主对角线 `d`、上对角线 `du` 组成，右端项 $B^{(b)}$ 在调用前存放于 `x + b * batchStride`，求解完成后原位写回解向量 $X^{(b)}$；各数组按固定 `complex64` 元素跨度 `batchStride`（`batchStride >= m`）顺序存放。

固定跨度批量三对角求解广泛应用于网格线扫描、隐式时间推进（ADI）以及科学机器学习中的离散物理求解模块。与单系统三对角求解（如 `aclsparseCgtsv2`）相比，`aclsparseCgtsv2StridedBatch` 需要同时兼顾：
1. **无选主元并行算法（PCR / CR）**：对标 cuSPARSE 无选主元行为，采用循环消元（CR, Cyclic Reduction）与并行循环消元（PCR, Parallel Cyclic Reduction）融合策略，在 Ascend 950 SIMT 架构上实现无分支冲突的细粒度并行求解；
2. **多尺度自适应调度**：
   - 小阶数系统（如 `m <= 512`）可在单个线程块内通过共享内存（UB/SMEM）或寄存器直接完成 PCR/CR 归约，**0 额外全局 Workspace 读写**；
   - 大阶数系统（如 `m = 4096`、`m = 65536`）采用 CR 缩减 + 块内 PCR 求解 + CR 回代的分层流水，将全局 Workspace 严格控制在 L2 容量（112 MiB）以内；
3. **非对齐填充区严格保护**：当 `batchStride > m` 时，仅写回每个系统前 `m` 个有效 `complex64` 元素，严格保持 `[m, batchStride)` 填充区及保护区原值不变；`dl/d/du` 保持只读逐元素不变。

### aclsparseCgtsv2StridedBatch 算子实现路径和相关API路径

- **公共接口声明路径**：`include/cann_ops_sparse.h`（导出 `aclsparseCgtsv2StridedBatch_bufferSizeExt` 与 `aclsparseCgtsv2StridedBatch`，复用公共复数类型 `aclsparseComplex64`）
- **Host 侧实现路径**：`sparse/gtsv2_strided_batch/arch35/`（Host 参数校验、Workspace 查询、Tiling 推导与 Kernel 调度）
- **Kernel 侧实现路径**：`sparse/gtsv2_strided_batch/arch35/`（Ascend C SIMT 核函数与安全复数算术原语）
- **算子说明文档**：`sparse/gtsv2_strided_batch/README.md` 与 `README_en.md`（补充 `aclsparseCgtsv2StridedBatch` 规格、Workspace 说明与示例）
- **测试工程路径**：`test/gtsv2_strided_batch/arch35/`（C++ UT/ST、ATK 精度/性能/内存验收脚本）
- **相关 API 路径**：Ascend C SIMT API（`simt_api/asc_simt.h`、`__simt_vf__`、`__simt_callee__`、`asc_vf_call`、`SyncThreads` / 块内同步与原子/共享内存原语）

### aclsparseCgtsv2StridedBatch 算子现状分析

通过对任务书规范与 `ops-sparse` 仓现有 `gtsv2_strided_batch` / `cgtsv2` 实现的分析，算子参数契约如下：

| 参数 | 参数含义 | 方向 | 内存位置 | 数据类型 | 约束条件 |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `handle` | 稀疏计算上下文句柄，携带 stream | 输入 | Host | `aclsparseHandle_t` | 非空有效句柄 |
| `m` | 单个三对角系统阶数 | 属性 | Host 值 | `int` | `m >= 3` |
| `dl` | 下对角线数组（只读） | 输入 | Device | `const aclsparseComplex64*` | 每系统首项 `dl[i * batchStride] = (0, 0)` |
| `d` | 主对角线数组（只读） | 输入 | Device | `const aclsparseComplex64*` | 有限、非奇异且数值稳定 |
| `du` | 上对角线数组（只读） | 输入 | Device | `const aclsparseComplex64*` | 每系统末项 `du[i * batchStride + m - 1] = (0, 0)` |
| `x` | 右端项输入与解向量原位输出 | 输入/输出 | Device | `aclsparseComplex64*` | 原位覆盖，仅写每系统有效 `m` 个元素 |
| `batchCount` | 批量系统总数 | 属性 | Host 值 | `int` | 正整数（`batchCount > 0`） |
| `batchStride` | 相邻系统起始元素偏移 | 属性 | Host 值 | `int` | 以 `complex64` 元素计，`batchStride >= m` |
| `bufferSizeInBytes` | Workspace 查询结果输出 | 输出 | Host | `size_t*` | `bufferSizeExt` 接口有效输出指针 |
| `workspace` | 求解临时工作区 | 输入/输出 | Device | `void*` | 按查询字节数分配，**128 字节对齐** |

仓内现状：`ops-sparse` 仓在 `sparse/gtsv2_strided_batch/arch35/` 已有实数（`S/D`）实现，在 `sparse/cgtsv2/arch35/` 已有单系统复数 `complex64` 实现；本任务在 `arch35` 下补齐 `aclsparseCgtsv2StridedBatch` 复数跨步批量求解的完整 Host、Kernel、Workspace 查询与验收工程。

### aclsparseCgtsv2StridedBatch 算子功能分析

- **算子功能**：提供 `aclsparseCgtsv2StridedBatch_bufferSizeExt`（工作区大小查询）与 `aclsparseCgtsv2StridedBatch`（批量求解），求解 `batchCount` 组 `m` 阶 `complex64` 三对角线性方程组；
- **支持数据类型**：`aclsparseComplex64`（8 字节，含 `float real` 与 `float imag`，偏移分别为 0 和 4）；
- **支持广播**：不支持广播；
- **核心优化方向**：
  1. **CR + PCR 混合并行求解**：小规模单块内 PCR/CR 一次完成（0 全局 Workspace 往返）；大规模采用 CR 归约压缩问题规模后执行块内 PCR，再行 CR 回代，兼顾并行度与 HBM 带宽；
  2. **安全复数算术原语**：在 Ascend 950 SIMT 中实现高精度、防溢出的 `complex64` 复数乘加与 Smith 复数除法（避免直接平方求和导致中间 `float32` 上溢/下溢）；
  3. **严格内存与填充区管控**：Workspace 查询值按 128 字节对齐且最大验收规模不超过 L2 容量（112 MiB）；`batchStride > m` 时填充区严格保持不变。

---

# 需求分析（required）

## 需求描述

在 Ascend 950 系列（`arch35` / `DAV_3510`）硬件上，使用 Ascend C 编程语言开发 `aclsparseCgtsv2StridedBatch_bufferSizeExt` 与 `aclsparseCgtsv2StridedBatch` 算子，通过 `handle` 绑定的 stream 异步执行，支持 `m >= 3`、`batchCount > 0`、`batchStride >= m` 的 `complex64` 批量三对角方程组原位求解，功能、精度、性能与内存占用严格对标 cuSPARSE 12.6.3 同名接口。

## 需求拆解

1. **公共 ABI 与双接口实现**：在 `include/cann_ops_sparse.h` 声明并导出 `aclsparseCgtsv2StridedBatch_bufferSizeExt` 与 `aclsparseCgtsv2StridedBatch`，使用统一 `aclsparseComplex64` 布局；
2. **Host 侧完备校验与溢出防护**：校验 `handle`、stream、`m >= 3`、`batchCount > 0`、`batchStride >= m`、空指针、别名重叠、`workspace` 128B 对齐与容量充足性，以及 `(batchCount - 1) * batchStride + m` 元素数与字节数乘法溢出；
3. **CR + PCR 无选主元并行求解 Kernel**：基于 Ascend 950 SIMT 架构实现高性能 `complex64` 复数三对角求解，支持任意合法 `m`（幂次与非幂次）与 `batchCount`；
4. **原位写回与填充区保护**：`x` 原位覆写有效 `m` 个元素，`batchStride > m` 时填充区与保护区逐元素不变，`dl/d/du` 只读不变；
5. **Workspace 与内存路线达标**：`bufferSizeExt` 查询结果按 128B 对齐，最大验收规模所需 Workspace $\le 112\text{ MiB}$（117,440,512 B）且不超过设备 `ACL_DEV_ATTR_L2_CACHE_SIZE`，额外峰值不超过 `max(16 MiB, 1.5 × GPU 额外峰值)`；
6. **精度、性能与自验全量闭环**：完成 ATK 固定 200 + 随机 800 条精度用例（含 ACC-001/002/003）与 203 条性能用例（NPU Kernel 中位耗时达到 GPU Kernel 标杆的 $\ge 0.3\times$）。

---

# 详细设计（required）

## 算子分析

### 数学公式

对于第 $b \in \{0, 1, \dots, \text{batchCount} - 1\}$ 个系统，设起始元素偏移为 $\text{off}_b = b \cdot \text{batchStride}$，系数与右端项为：
- 下对角线 $a_j = \text{dl}[\text{off}_b + j]$（其中 $a_0 = 0$）
- 主对角线 $b_j = \text{d}[\text{off}_b + j]$
- 上对角线 $c_j = \text{du}[\text{off}_b + j]$（其中 $c_{m-1} = 0$）
- 右端项 $y_j = \text{x}[\text{off}_b + j]$

求解三对角方程组：

$$a_j x_{j-1} + b_j x_j + c_j x_{j+1} = y_j, \quad j = 0, 1, \dots, m - 1$$

#### 1. 并行循环消元（PCR）迭代公式

在第 $s$ 步（步长 $h = 2^{s-1}$），对每个索引 $j$ 消去 $j - h$ 与 $j + h$ 项：

$$\alpha_j = -\frac{a_j}{b_{j-h}}, \qquad \gamma_j = -\frac{c_j}{b_{j+h}}$$

$$a_j^{(s)} = \alpha_j a_{j-h}^{(s-1)}, \qquad c_j^{(s)} = \gamma_j c_{j+h}^{(s-1)}$$

$$b_j^{(s)} = b_j^{(s-1)} + \alpha_j c_{j-h}^{(s-1)} + \gamma_j a_{j+h}^{(s-1)}, \qquad y_j^{(s)} = y_j^{(s-1)} + \alpha_j y_{j-h}^{(s-1)} + \gamma_j y_{j+h}^{(s-1)}$$

经过 $\lceil \log_2 m \rceil$ 步后，系统解耦为对角方程 $b_j x_j = y_j$，直接求得 $x_j = y_j / b_j$。

#### 2. 复数安全除法（Smith 公式）

为防止 `complex64` 分母 $u + \text{i}v$ 在 $|u|, |v|$ 较大或较小时直接计算 $u^2 + v^2$ 发生 `float32` 上溢/下溢，采用 Smith 复数除法：
- 若 $|u| \ge |v|$：令 $r = v / u$，$d = u + v \cdot r$，则 $\frac{p + \text{i}q}{u + \text{i}v} = \frac{(p + q r) + \text{i}(q - p r)}{d}$；
- 若 $|v| > |u|$：令 $r = u / v$，$d = u \cdot r + v$，则 $\frac{p + \text{i}q}{u + \text{i}v} = \frac{(p r + q) + \text{i}(q r - p)}{d}$。

### 支持数据类型

- 输入系数 `dl`、`d`、`du` 与输入/输出向量 `x` 均为 `aclsparseComplex64`（`struct { float real; float imag; }`，8 字节对齐）。

### 支持形状

- 系统阶数 `m >= 3`（覆盖最小阶数 `m=3`、非幂次 `63 / 127 / 257 / 3071` 及大阶数 `4096 / 65536`）；
- 批次数 `batchCount > 0`（覆盖单批 `1` 及大批 `4096`）；
- 系统跨度 `batchStride >= m`（支持紧凑 `batchStride == m` 与带填充 `batchStride > m`）；
- 总元素跨度 `(batchCount - 1) * batchStride + m` 须满足 `size_t` 乘法不溢出。

---

## 算子实现

### 实现方案

#### 3.2.1 host侧设计：

##### tiling策略：

根据系统阶数 `m` 与 `batchCount` 的规模特征，Host 侧动态选择两级求解路径：

| 路径 | 判定条件 | 求解策略 | Workspace 需求 |
| :--- | :--- | :--- | :--- |
| **Path 0：单块内 PCR 直解** | `m <= 512`（如 `P-003: 127 / 4096 / 144`） | 每个系统或若干短系统映射至单个 SIMT 线程块，块内共享内存完成全量 PCR | **0 Bytes**（或仅 128B 对齐占位） |
| **Path 1：CR + PCR 分层求解** | `m > 512`（如 `P-001: 4096 / 256`、`P-002: 3071 / 128`） | 1. 块内 CR 前向消元将 $m$ 阶系统缩减为紧凑块边界系统；<br>2. 块间 PCR 求解边界未知量；<br>3. 块内 CR 反向回代并原位写回 `x` | 仅存储缩减后的边界系数与中间 RHS，**$\ll 112\text{ MiB}$** |

##### 任务均分：

- **短系统大批（Path 0）**：按 `batchCount` 均分给可用 AIV 核，每核内多个线程协同处理一个或多个系统；
- **长系统（Path 1）**：每个系统按固定块大小（如 `B = 256` 或 `512`）划分为 `numTiles = ceil(m / B)` 个子块，总网格按 `(batchCount, numTiles)` 展平调度至全部 AIV 核。

##### 批量搬运：

- SIMT 线程按连续下标 `j` 合并加载 `dl, d, du, x` 至寄存器或块内共享内存，充分利用 Ascend 950 的 128 KB Data Cache 合并访存；
- 写回阶段仅对 `j < m` 的有效索引执行写回，严格跳过 `[m, batchStride)` 填充区。

##### 1. 分核策略：

- 动态获取当前设备 AIV 核数 `GetAivCoreCount()`，结合 `batchCount` 与 `numTiles` 计算实际发射核数 `blockDim`，避免空核调度开销。

##### 2. 数据分块和内存优化策略：

- **Workspace 计算与 128B 对齐**：
  - `aclsparseCgtsv2StridedBatch_bufferSizeExt` 严格按照路径需求计算所需字节数，并向上对齐至 `128 Bytes`；
  - 对于最大验收规模（如 `m = 65536, batchCount = 1024`），CR 缩减因子取 `B >= 256` 时，中间边界系统仅含 `<= 256` 个节点/系统，总 Workspace 远低于 L2 容量上限 **112 MiB（117,440,512 B）**；
- **原位与只读保护**：`dl/d/du` 全程只读，绝不原地修改输入系数；中间消元系数仅保存在片上或 `workspace` 中。

##### 3. tilingkey规划策略：

通过 `Cgtsv2StridedBatchTilingData` 中的 `pathMode`（Path 0 / Path 1）静态分发至对应 SIMT 核函数模板，POD 结构体按值传参，无额外 Tiling 显存拷贝开销。

##### 数据检测：

Host 侧按顺序执行完备的参数与安全校验：
1. `handle == nullptr` 或 stream 无效 $\rightarrow$ 返回 `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` / `INVALID_VALUE`；
2. `m < 3`、`batchCount <= 0` 或 `batchStride < m` $\rightarrow$ 返回 `ACL_SPARSE_STATUS_INVALID_VALUE`；
3. `(batchCount - 1) * batchStride + m` 元素数及字节数乘法溢出检查 $\rightarrow$ 溢出返回 `ACL_SPARSE_STATUS_INVALID_VALUE`；
4. `bufferSizeInBytes == nullptr`（查询接口）或 `dl / d / du / x == nullptr` $\rightarrow$ 返回 `ACL_SPARSE_STATUS_INVALID_VALUE`；
5. `workspace == nullptr`（当查询需求 $> 0$ 时）或 `workspace` 未按 128 字节对齐 $\rightarrow$ 返回 `ACL_SPARSE_STATUS_INVALID_VALUE`；
6. 别名重叠检查：`x` 与 `dl / d / du / workspace` 存储区间不得重叠。

---

#### 3.2.2 kernel侧设计：

```mermaid
flowchart LR
    In["GM: dl, d, du (只读), x (RHS)"] --> Path{"系统阶数 m?"}
    Path -- "m <= 512 (Path 0)" --> P0["SIMT 块内 PCR 直解\n0 全局 Workspace 往返"]
    Path -- "m > 512 (Path 1)" --> CR1["Stage 1: 块内 CR 前向消元\n写入缩减边界至 Workspace"]
    CR1 --> PCR["Stage 2: 边界系统 PCR 求解"]
    PCR --> CR2["Stage 3: 块内 CR 反向回代"]
    P0 --> Out["GM: 仅写回 x[b*batchStride + 0..m-1]\n严格保护填充区不变"]
    CR2 --> Out
```

1. **SIMT 核函数属性**：首行声明 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);`，通过 `__simt_vf__` 发射细粒度线程网格；
2. **复数安全计算**：所有复数乘、加、减、除均封装为 `__aicore__ __simt_callee__` 内联原语，除法统一使用 Smith 公式防溢出；
3. **填充区与系数保护**：所有写回操作均以 `if (j < m)` 严格门控，确保 `batchStride > m` 时的填充区及保护区零踩踏，`dl/d/du` 零写入。

---

## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| :--- | :---: |
| Ascend 950PR（`arch35` / `DAV_3510`，正式验收） | √ |
| Ascend 950DT（`arch35` / `DAV_3510`） | √ |

---

## 算子约束限制

1. **数据类型**：`dl`、`d`、`du`、`x` 仅支持 `aclsparseComplex64`（8 字节复数）；
2. **维度约束**：`m >= 3`、`batchCount > 0`、`batchStride >= m`；
3. **输入边界约束**：每个系统首项 `dl[i * batchStride] = (0, 0)`，末项 `du[i * batchStride + m - 1] = (0, 0)`；正式精度与性能输入须有限、非奇异且数值稳定；
4. **无主元选择**：算法不交换主元，与 cuSPARSE 无选主元行为一致，奇异或病态矩阵不保证数值稳定；
5. **工作区与内存对齐**：`workspace` 须按 128 字节对齐且容量不小于 `bufferSizeExt` 查询值；`x` 原位覆写，`dl/d/du` 只读，各缓冲区不得重叠。

---

# 可维可测分析

## 精度标准/性能标准

| 验收标准 | 描述(不涉及说明原因) | 标准来源 |
| :--- | :--- | :--- |
| **精度标准** | 1. **参考真值**：独立 CPU `complex128` 三对角求解与残差复核；<br>2. **混合容差**：按实部与虚部分别独立判定，满足 `abs(actual - golden) <= 2^-13 + 2^-13 * abs(golden)` 的比例 `>= 0.99`，且最大有限绝对误差 `<= max(1e-2, 32 * ULP(g_low))`；<br>3. **用例规模**：ATK 固定 200 条 + 随机 800 条（含 ACC-001/002/003），同步核验 `dl/d/du` 与 `batchStride` 填充区逐元素不变。 | 任务书 §3.2 验收规范 |
| **性能标准** | 1. **正式判据**：203 条性能用例逐例满足 `GPU Kernel 中位耗时 / NPU Kernel 中位耗时 >= 0.3`（预热 $\ge 10$ 次、正式采样 $\ge 30$ 次取中位数，汇总全部求解 device kernel）；<br>2. **参考数据**：CUDA Event 仅作参考，不替代 Kernel 验收；<br>3. **典型标杆（GPU Kernel / Event）**：P-001 (`4096/256/4096`): `86.29 / 116.32 µs`；P-002 (`3071/128/3136`): `38.91 / 65.41 µs`；P-003 (`127/4096/144`): `28.45 / 44.30 µs`。 | 任务书 §3.3 验收规范 |
| **内存标准** | 1. NPU 额外峰值不超过 `max(16 MiB, 1.5 × 相同测量范围 GPU 额外峰值)`；<br>2. I/O 超过 500 MiB 时 NPU 峰值不超过 GPU 的 1.5 倍，或最大验收规模 Workspace 不超过 L2 容量 **112 MiB（117,440,512 B）**。 | 任务书 §3.4 验收规范 |

## 兼容性分析

1. **接口与 ABI 兼容性**：严格按照 `include/cann_ops_sparse.h` 公共 ABI 声明 `aclsparseCgtsv2StridedBatch_bufferSizeExt` 与 `aclsparseCgtsv2StridedBatch`，复用公共 `aclsparseComplex64` 类型，与 cuSPARSE 12.6.3 同名接口保持参数序列与语义一致；
2. **多架构工程兼容性**：实现代码独立收敛于 `sparse/gtsv2_strided_batch/arch35/`，测试代码置于 `test/gtsv2_strided_batch/arch35/`，与仓内现有 `S/D` 实数实现及 `cgtsv2` 单系统实现共存且无符号冲突。
