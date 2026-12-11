# aclsparseCgpsvInterleavedBatch（Ascend 950）算子设计文档

| 项目 | 内容 |
| :--- | :--- |
| **社区任务** | `12-aclsparseCgpsvInterleavedBatch-950` |
| **贡献者 / 团队** | QianYiPan |
| **文档版本** | v1.0，设计评审稿 |
| **编写日期** | 2026-12-10 |
| **目标产品** | Ascend 950 系列（Ascend 950PR / 950DT；架构标识 `DAV_3510`，仓内目录 `arch35`） |
| **开发环境** | CANN 9.1.0+、Ascend C（SIMT）、ATK、独立 CPU `complex128` QR Golden |
| **目标代码仓** | [cann/ops-sparse](https://gitcode.com/cann/ops-sparse) |
| **目标代码路径** | 实现：`sparse/gpsv_interleaved_batch/arch35/`；测试：`test/gpsv_interleaved_batch/arch35/` |

---

# 需求背景（required）

## 需求来源

- **任务页面**：CANN 社区任务 2026（2026 年 12 月）——`12-aclsparseCgpsvInterleavedBatch-950` 算子开发任务
- **任务目标**：在昇腾 950 平台（Ascend 950PR / 950DT，`arch35` / `DAV_3510`）上，基于 [ops-sparse](https://gitcode.com/cann/ops-sparse) 开源仓工程框架，使用 Ascend C 编程语言实现 `complex64`（`aclsparseComplex64`）多组五对角线性方程组交错批量求解算子 `aclsparseCgpsvInterleavedBatch_bufferSizeExt` 与 `aclsparseCgpsvInterleavedBatch`，分别对标 cuSPARSE `cusparseCgpsvInterleavedBatch_bufferSizeExt` 与 `cusparseCgpsvInterleavedBatch`，算法固定为 `algo = 0`（QR 正交分解），完成设计、开发、测试全流程工作，验收通过后合入昇腾算子开源仓。
- **适配硬件**：Ascend 950PR（正式验收）、Ascend 950DT（`arch35` / `DAV_3510`，纯 Vector Core `KERNEL_TYPE_AIV_ONLY` + SIMT）
- **软件栈版本**：CANN 9.1.0+，Ascend C SIMT API
- **目标代码仓**：https://gitcode.com/cann/ops-sparse
- **提交团队/账号**：QianYiPan

## 背景介绍

### aclsparseCgpsvInterleavedBatch 算子实现优化

`aclsparseCgpsvInterleavedBatch` 用于求解 `batchCount` 组相互独立的 $m \times m$ 复数五对角线性方程组：

$$A^{(b)} x^{(b)} = \text{rhs}^{(b)}, \quad b \in [0, \text{batchCount})$$

其中每个五对角矩阵 $A^{(b)}$ 由五条对角线 `ds`（次下对角线，偏移 $-2$）、`dl`（下对角线，偏移 $-1$）、`d`（主对角线，偏移 $0$）、`du`（上对角线，偏移 $+1$）、`dw`（次上对角线，偏移 $+2$）描述；五个系数数组及右端项 `x` 均采用**交错存储（Interleaved Layout）**，逻辑 shape 为 `[m, batchCount]`，即第 $b$ 组第 $i$ 行的元素位于偏移 `i * batchCount + b`；求解结果原地覆盖 `x`。

五对角系统常见于一维高阶差分、窄带离散与科学机器学习物理求解模块。交错存储允许同一网格行位置跨样本连续存放，天然契合 Ascend 950 SIMT 线程束的合并访存（Coalesced Memory Access）模型：
1. **跨批次高度并行（SIMT 线程级合并访存）**：将不同 `batch` 映射至连续 SIMT 线程，同一时间步内所有线程访问同一行 `i` 的连续 `batchCount` 个 `complex64` 元素，实现 100% 顺序合并读写，彻底消除跨步散射访存开销；
2. **基于 Givens 旋转的复数带状 QR 分解（`algo = 0`）**：严格按照任务书固定使用 QR 正交分解（不混用带选主元或其他数值路径），通过复数 Givens 旋转逐行消去次下对角线 `ds` 与下对角线 `dl`，将五对角系统正交约化为上带状三角系统（主对角线 + 两个上对角线 + 填充项），随后执行反向回代求得解向量 `x`；
3. **高精度安全复数算术原语**：在 Ascend 950 SIMT 中封装基于 Smith 缩放的复数除法与防溢出模长计算（`hypot` / 缩放开方），避免中间 `float32` 平方求和上溢或下溢。

### aclsparseCgpsvInterleavedBatch 算子实现路径和相关API路径

- **公共接口声明路径**：`include/cann_ops_sparse.h`（声明 `aclsparseCgpsvInterleavedBatch_bufferSizeExt` 与 `aclsparseCgpsvInterleavedBatch`，复用公共复数类型 `aclsparseComplex64`）
- **Host 侧实现路径**：`sparse/gpsv_interleaved_batch/arch35/`（Host 参数校验、Workspace 查询、Tiling 推导与 Kernel 调度）
- **Kernel 侧实现路径**：`sparse/gpsv_interleaved_batch/arch35/`（Ascend C SIMT 核函数与安全复数 Givens QR 原语）
- **算子说明文档**：`sparse/gpsv_interleaved_batch/README.md` 与 `README_en.md`（补充 `aclsparseCgpsvInterleavedBatch` 规格、Workspace 公式与示例）
- **测试工程路径**：`test/gpsv_interleaved_batch/arch35/`（C++ UT/ST、ATK 精度/性能/内存验收脚本）
- **相关 API 路径**：Ascend C SIMT API（`simt_api/asc_simt.h`、`__simt_vf__`、`__simt_callee__`、`asc_vf_call`、`sqrtf`、`hypotf` 等）

### aclsparseCgpsvInterleavedBatch 算子现状分析

通过对任务书规范与 `ops-sparse` 仓现有 `gpsv_interleaved_batch` 实现的分析，算子参数契约如下：

| 参数 | 参数含义 | 方向 | 内存位置 | 数据类型 | 约束条件 |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `handle` | 稀疏计算上下文句柄，携带 stream | 输入 | Host | `aclsparseHandle_t` | 非空有效句柄，设备一致 |
| `algo` | 求解算法枚举 | 属性 | Host 值 | `int32_t` | 仅支持 `0`（QR）；其他值明确拒绝 |
| `m` | 五对角系统阶数 | 属性 | Host 值 | `int32_t` | `1 <= m <= INT_MAX`，乘积无溢出 |
| `ds, dl, d, du, dw` | 五条对角线数组（偏移 `-2,-1,0,+1,+2`） | 输入 | Device | `aclsparseComplex64*` | 各含 `m * batchCount` 元素，交错布局，端点置零，求解前后逐位不变 |
| `x` | 右端项输入与解向量原位输出 | 输入/输出 | Device | `aclsparseComplex64*` | 至少 `m * batchCount` 元素，逻辑 shape `[m, batchCount]` |
| `batchCount` | 批量系统总数 | 属性 | Host 值 | `int32_t` | `1 <= batchCount <= INT_MAX`，总元素数无溢出 |
| `pBufferSizeInBytes` | Workspace 查询结果输出 | 输出 | Host | `size_t*` | 可写，返回所需字节数 |
| `pBuffer` | 求解临时工作区 | 输入/输出 | Device | `void*` | 容量不小于查询值，**128 字节对齐**，与输入输出不重叠 |

仓内现状：`ops-sparse` 仓在 `sparse/gpsv_interleaved_batch/arch35/` 已有实数（`S/D`）实现；本任务在 `arch35` 下补齐 `complex64` 复数五对角 QR 求解接口 `aclsparseCgpsvInterleavedBatch_bufferSizeExt` 与 `aclsparseCgpsvInterleavedBatch` 的完整实现与验收工程。

### aclsparseCgpsvInterleavedBatch 算子功能分析

- **算子功能**：提供 `aclsparseCgpsvInterleavedBatch_bufferSizeExt`（工作区大小查询）与 `aclsparseCgpsvInterleavedBatch`（交错批量求解），求解 `batchCount` 组 `m` 阶 `complex64` 五对角线性方程组；
- **支持数据类型**：`aclsparseComplex64`（8 字节，含 `float real` 与 `float imag`，偏移分别为 0 和 4），不支持混合 dtype；
- **支持广播**：不支持广播、转置、非交错布局及分组独立尺寸；
- **核心优化方向**：
  1. **交错布局天然合并访存**：`i * batchCount + b` 布局使同一行不同 batch 在 HBM 中连续存放，SIMT 线程按 `b` 连续映射即可实现 100% 合并读写；
  2. **Workspace 原地化复用与紧凑布局**：Workspace 仅存储 QR 消元过程中的上带状临时对角线（如约化后的主对角线、第一/二/三上对角线），按 `128B` 对齐且严格控制在 L2 容量（112 MiB）以内，同时保持 `ds, dl, d, du, dw` 只读逐位不变；
  3. **安全复数 Givens 旋转**：采用 Smith 复数除法与缩放模长计算，确保长系统与大尺度差异（如 ACC-003）下的数值稳定性。

---

# 需求分析（required）

## 需求描述

在 Ascend 950 系列（`arch35` / `DAV_3510`）硬件上，使用 Ascend C 编程语言开发 `aclsparseCgpsvInterleavedBatch_bufferSizeExt` 与 `aclsparseCgpsvInterleavedBatch` 算子，通过 `handle` 绑定的 stream 异步执行，固定采用 QR 算法（`algo = 0`）求解交错存储的 `complex64` 批量五对角线性方程组，功能、精度、性能与内存占用严格对标 cuSPARSE 12.6.3 同名接口。

## 需求拆解

1. **公共 ABI 与双接口实现**：在 `include/cann_ops_sparse.h` 声明并导出 `aclsparseCgpsvInterleavedBatch_bufferSizeExt` 与 `aclsparseCgpsvInterleavedBatch`，使用统一 `aclsparseComplex64` 布局；
2. **Host 侧完备校验与溢出防护**：校验 `handle`、stream、`algo == 0`、`m >= 1`、`batchCount >= 1`、`m * batchCount` 与 Workspace 字节数乘法溢出、空指针、别名重叠、`pBuffer` 128B 对齐与容量充足性；
3. **交错布局复数 Givens QR 求解 Kernel**：基于 Ascend 950 SIMT 架构实现前向 Givens QR 消元与反向回代，支持任意合法 `m`（含 `m = 1, 2, 3` 及非 2 幂长系统）与 `batchCount`；
4. **原位写回与系数只读保护**：`x` 原位覆写有效 `m * batchCount` 个元素，`ds, dl, d, du, dw` 全程只读且求解前后逐位不变；
5. **Workspace 与内存路线达标**：`pBuffer` 按 128B 对齐，最大验收规模所需 Workspace $\le 112\text{ MiB}$（117,440,512 B）且不超过设备 `ACL_DEV_ATTR_L2_CACHE_SIZE`，额外峰值不超过 `max(16 MiB, 1.5 × GPU 额外峰值)`；
6. **精度、性能与自验全量闭环**：完成 ATK 固定 200 + 随机 800 条精度用例（含 ACC-001/002/003）与 203 条性能用例（NPU Kernel 中位耗时达到 GPU Kernel 标杆的 $\ge 0.3\times$）。

---

# 详细设计（required）

## 算子分析

### 数学公式

对于第 $b \in \{0, 1, \dots, \text{batchCount} - 1\}$ 个系统，交错索引为 $\text{idx}(i, b) = i \cdot \text{batchCount} + b$。矩阵 $A^{(b)}$ 第 $i$ 行方程为：

$$\text{ds}_{i,b} x_{i-2,b} + \text{dl}_{i,b} x_{i-1,b} + \text{d}_{i,b} x_{i,b} + \text{du}_{i,b} x_{i+1,b} + \text{dw}_{i,b} x_{i+2,b} = \text{rhs}_{i,b}$$

其中越界对角分量（$i + \text{offset} \notin [0, m)$）必须为 $(0, 0)$。

#### 1. 复数 Givens 旋转 QR 分解

前向消元阶段按行 $i = 0, 1, \dots, m - 1$ 顺序消去次下对角线 `ds`（位于第 $i+2$ 行）与下对角线 `dl`（位于第 $i+1$ 行）：
- 构造复数 Givens 旋转矩阵 $G = \begin{pmatrix} c & s \\ -\bar{s} & c \end{pmatrix}$（其中 $c \in \mathbb{R}, s \in \mathbb{C}, c^2 + |s|^2 = 1$），将主元 $a$ 与待消元 $b$ 旋转为：
  $$r = \sqrt{|a|^2 + |b|^2}, \qquad c = \frac{|a|}{r}, \qquad s = \frac{a}{|a|} \cdot \frac{\bar{b}}{r}$$
  使得 $G \begin{pmatrix} a \\ b \end{pmatrix} = \begin{pmatrix} \frac{a}{|a|} r \\ 0 \end{pmatrix}$；
- 旋转作用至当前两行的上对角线（产生最多 3 条上对角线 $u_0, u_1, u_2$ 及主对角线 $r_0$）与右端项 $x$；
- 前向消元完成后，原五对角系统正交约化为上带状三角系统（带宽 3），随后从 $i = m - 1$ 降至 $0$ 执行反向回代求得 $x_{i,b}$。

#### 2. 安全复数除法（Smith 公式）与防溢出模长

- **模长计算**：采用缩放 `hypot`（提取 $\max(|u|, |v|)$ 作为缩放因子）计算 $\sqrt{|a|^2 + |b|^2}$，避免 `float32` 平方和上溢/下溢；
- **Smith 复数除法**：计算 $\frac{p + \text{i}q}{u + \text{i}v}$ 时，按 $|u| \ge |v|$ 或 $|v| > |u|$ 分情况缩放，彻底消除分母平方和溢出风险。

### 支持数据类型

- 输入系数 `ds, dl, d, du, dw` 与输入/输出向量 `x` 均为 `aclsparseComplex64`（`struct { float real; float imag; }`，8 字节对齐）。

### 支持形状

- 系统阶数 `1 <= m <= INT_MAX`（覆盖 `m = 1, 2, 3` 小阶边界、非 2 幂 `7 / 257 / 1023` 及长系统 `4096 / 16384`）；
- 批次数 `1 <= batchCount <= INT_MAX`；
- 逻辑 shape 恒为 `[m, batchCount]`，交错索引 `i * batchCount + b`，`m * batchCount` 及 Workspace 字节数计算须无溢出。

---

## 算子实现

### 实现方案

#### 3.2.1 host侧设计：

##### tiling策略：

Host 侧根据 `m` 与 `batchCount` 推导 `CgpsvInterleavedBatchTilingData`：
- **线程映射**：每个 SIMT 线程负责 1 个或多个完整 `batch`（`b = tid`），在单次 Kernel 内顺序遍历行 $i = 0 \dots m-1$ 完成前向 Givens QR 消元，再逆序遍历 $i = m-1 \dots 0$ 完成反向回代；
- **交错合并访存**：由于相邻线程 `b, b+1, ...` 在同一行 `i` 访问 `i * batchCount + b, i * batchCount + b + 1, ...`，硬件自动合并为连续的 128B/256B 缓存行突发访存。

##### 任务均分：

- 按 `batchCount` 均分给可用 AIV 核数 `GetAivCoreCount()`；
- 当 `batchCount` 较大（如 `256`、`64`）时，全部 AIV 核充分并发；当 `batchCount` 较小（如 `8`、`3`）时，仅启动有效核数避免空核调度开销。

##### 批量搬运：

- SIMT 线程通过合并全局访存读取只读系数 `ds, dl, d, du, dw` 至线程寄存器；
- 中间生成的上带状三角系数（$u_0, u_1, u_2, r_0$）按交错布局 `[m, batchCount]` 写入 `pBuffer`（Workspace），回代阶段再合并读回，充分利用 Ascend 950 的 128 KB Data Cache。

##### 1. 分核策略：

- 动态获取当前设备 AIV 核数 `GetAivCoreCount()`，结合 `batchCount` 与每块线程数（如 `threadsPerBlock = min(256, AlignUp(batchCount, 32))`）计算 `blockDim`。

##### 2. 数据分块和内存优化策略：

- **Workspace 大小公式与 128B 对齐**：
  - 前向 QR 消元需要存储约化后的上三角带状矩阵（主对角线 $r_0$ 及三条上对角线 $u_0, u_1, u_2$，共 4 条 `complex64` 对角线，每条 `m * batchCount` 个元素）：
    $$\text{bufferSizeInBytes} = \text{AlignUp}_{128}\big(4 \times m \times \text{batchCount} \times 8\big)$$
  - 对于代表性能规模（如 `P-001: 4096 × 32` 约 4.0 MiB、`P-002: 16384 × 8` 约 4.0 MiB、`P-003: 1024 × 256` 约 8.0 MiB），均远低于 L2 容量上限 **112 MiB（117,440,512 B）**；
- **系数只读保护**：`ds, dl, d, du, dw` 全程只读，绝不原地修改。

##### 3. tilingkey规划策略：

算子固定支持 `algo = 0`（QR）与 `complex64`，Host 侧通过纯 POD `CgpsvInterleavedBatchTilingData` 按值传参至 SIMT 核函数，无需动态 tilingkey 查找开销。

##### 数据检测：

Host 侧按顺序执行完备的参数与安全校验：
1. `handle == nullptr` 或 stream 无效 $\rightarrow$ 返回 `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` / `INVALID_VALUE`；
2. `algo != 0` $\rightarrow$ 返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED` / `INVALID_VALUE`；
3. `m < 1` 或 `batchCount < 1` $\rightarrow$ 返回 `ACL_SPARSE_STATUS_INVALID_VALUE`；
4. `m * batchCount` 及 Workspace 字节数乘法溢出检查 $\rightarrow$ 溢出返回 `ACL_SPARSE_STATUS_INVALID_VALUE`；
5. `pBufferSizeInBytes == nullptr`（查询接口）或 `ds / dl / d / du / dw / x == nullptr` $\rightarrow$ 返回 `ACL_SPARSE_STATUS_INVALID_VALUE`；
6. `pBuffer == nullptr` 或 `pBuffer` 未按 128 字节对齐 $\rightarrow$ 返回 `ACL_SPARSE_STATUS_INVALID_VALUE`；
7. 别名重叠检查：`x` 与 `ds / dl / d / du / dw / pBuffer` 存储区间不得重叠。

---

#### 3.2.2 kernel侧设计：

```mermaid
flowchart LR
    In["GM: ds, dl, d, du, dw (只读), x (RHS)\n交错索引 i*batchCount + b"] --> QR1["Stage 1: 前向复数 Givens QR 消元\n逐行消去 dl 与 ds，Smith 除法 + 缩放 hypot"]
    QR1 --> WS["Workspace (pBuffer, 128B 对齐)\n存放约化后上带状矩阵 r0, u0, u1, u2"]
    WS --> QR2["Stage 2: 反向回代\n从 i=m-1 至 0 求解"]
    QR2 --> Out["GM: 原位写回 x[i*batchCount + b]\n严格保持系数数组逐位不变"]
```

1. **SIMT 核函数属性**：首行声明 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);`，通过 `__simt_vf__` 发射细粒度线程网格；
2. **安全复数算术原语**：所有复数加、减、乘、Smith 除法与缩放 `hypot` 均封装为 `__aicore__ __simt_callee__` 内联原语，确保 `float32` 域下高动态范围数值稳定性；
3. **只读与原位保护**：`ds, dl, d, du, dw` 仅作只读访问，中间上带状因子全部写入 `pBuffer`，最终解原位写回 `x`。

---

## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| :--- | :---: |
| Ascend 950PR（`arch35` / `DAV_3510`，正式验收） | √ |
| Ascend 950DT（`arch35` / `DAV_3510`） | √ |

---

## 算子约束限制

1. **数据类型**：`ds, dl, d, du, dw, x` 仅支持 `aclsparseComplex64`（8 字节复数），不支持混合 dtype；
2. **算法枚举**：仅支持 `algo = 0`（QR 正交分解），其他算法枚举明确拒绝；
3. **维度与布局**：`m >= 1`、`batchCount >= 1`，逻辑 shape 恒为 `[m, batchCount]`，交错索引必须为 `i * batchCount + b`；
4. **端点零约束**：每个有效行 `i` 若对角偏移 `i + offset` 超出 `[0, m)`，对应输入分量必须置零；
5. **工作区与内存对齐**：`pBuffer` 须按 128 字节对齐且容量不小于 `bufferSizeExt` 查询值；`x` 原位覆写，`ds, dl, d, du, dw` 只读不变，各缓冲区不得重叠。

---

# 可维可测分析

## 精度标准/性能标准

| 验收标准 | 描述(不涉及说明原因) | 标准来源 |
| :--- | :--- | :--- |
| **精度标准** | 1. **参考真值**：独立 CPU `complex128` QR 求解与残差复核；<br>2. **混合容差**：按实部与虚部分别独立判定，满足 `abs(actual - golden) <= 2^-13 + 2^-13 * abs(golden)` 的比例 `>= 0.99`，且最大有限绝对误差 `<= max(1e-2, 32 * ULP(g_low))`；<br>3. **用例规模**：ATK 固定 200 条 + 随机 800 条（含 ACC-001/002/003），同步核验 `ds/dl/d/du/dw` 逐位不变及 `complex128` 残差。 | 任务书 §3.2 验收规范 |
| **性能标准** | 1. **正式判据**：203 条性能用例逐例满足 `GPU solve Kernel 中位数 / NPU solve Kernel 中位数 >= 0.3`（预热 $\ge 10$ 次、正式采样 $\ge 30$ 次取中位数，汇总全部 solve device kernel）；<br>2. **参考数据**：CUDA Event 仅作参考，不替代 Kernel 验收；<br>3. **典型标杆（GPU Kernel / Event）**：P-001 (`4096/32`): `3118.06 / 3133.79 µs`；P-002 (`16384/8`): `12612.16 / 12630.80 µs`；P-003 (`1024/256`): `818.58 / 833.66 µs`。 | 任务书 §3.3 验收规范 |
| **内存标准** | 1. NPU 额外峰值不超过 `max(16 MiB, 1.5 × 相同测量范围 GPU 额外峰值)`；<br>2. I/O 超过 500 MiB 时 NPU 峰值不超过 GPU 的 1.5 倍，或最大验收规模 Workspace 不超过 L2 容量 **112 MiB（117,440,512 B）**。 | 任务书 §3.4 验收规范 |

## 兼容性分析

1. **接口与 ABI 兼容性**：严格按照 `include/cann_ops_sparse.h` 公共 ABI 声明 `aclsparseCgpsvInterleavedBatch_bufferSizeExt` 与 `aclsparseCgpsvInterleavedBatch`，复用公共 `aclsparseComplex64` 类型，与 cuSPARSE 12.6.3 同名接口保持参数序列与语义一致；
2. **多架构工程兼容性**：实现代码独立收敛于 `sparse/gpsv_interleaved_batch/arch35/`，测试代码置于 `test/gpsv_interleaved_batch/arch35/`，与仓内现有 `S/D` 实数实现共存且无符号冲突。
