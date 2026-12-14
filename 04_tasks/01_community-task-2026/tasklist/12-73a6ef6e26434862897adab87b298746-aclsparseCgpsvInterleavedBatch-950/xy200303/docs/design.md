# aclsparseCgpsvInterleavedBatch 算子设计文档

# 需求背景（required）

## 需求来源

本设计面向 2026 年 12 月昇腾 CANN 社区任务「12月社区任务-aclsparseCgpsvInterleavedBatch算子开发（950）」（任务编号：`73a6ef6e26434862897adab87b298746`），目标代码仓为 `cann/ops-sparse`。

## 背景介绍

### aclsparseCgpsvInterleavedBatch 算子实现背景

一维高阶有限差分、窄带偏微分方程隐式时间推进以及科学计算中的物理约束层常归结为批量独立五对角线性方程组求解。当网格节点状态按「同一空间节点跨样本连续」组织时，五条对角线与右端项天然呈交错行主序（Interleaved Batch）布局。直调带状 QR 求解器可在设备侧原地完成分解与回代，无需在求解前后做样本维与方程维的全局转置，更无需展开为稠密矩阵。

目前 `cann/ops-sparse` 仓内已在 `sparse/gpsv_interleaved_batch/arch35/` 下提供单精度实数接口 `aclsparseSgpsvInterleavedBatch` 及 `aclsparseSgpsvInterleavedBatch_bufferSizeExt`（基于 `arch35` SIMT 模型实现 Givens QR 分解），并在 `include/cann_ops_sparse.h` 与 `sparse/cgtsv2/` 中定义了单精度复数类型及复数三对角求解算子，但尚缺单精度复数（`complex64`）交错批量五对角求解接口 `aclsparseCgpsvInterleavedBatch`。本任务对标 cuSPARSE `cusparseCgpsvInterleavedBatch_bufferSizeExt` 与 `cusparseCgpsvInterleavedBatch`，补齐昇腾 950（`arch35`）平台上的 `complex64` 实现。

### aclsparseCgpsvInterleavedBatch 算子功能分析

| 参数 | 参数含义 | 数据类型 | 存储位置与读写属性 | 约束说明 | 逻辑形状与物理布局 |
| --- | --- | --- | --- | --- | --- |
| `handle` | ACLSparse 库上下文句柄（含绑定执行流） | `aclsparseHandle_t` | Host 输入 | 须为有效非空句柄，为空返回 `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` | 标量句柄 |
| `algo` | 求解算法编号 | `int` | Host 输入 | 仅支持 `0`（QR 分解）；`< 0` 或 `> 2` 返回 `ACL_SPARSE_STATUS_INVALID_VALUE`，`1` 或 `2` 返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED` | 标量 |
| `m` | 单个五对角方程组阶数 | `int` | Host 输入 | `1 <= m <= INT_MAX`，`< 1` 或尺寸乘积溢出返回 `ACL_SPARSE_STATUS_INVALID_VALUE` | 标量 |
| `ds` | 下二对角线（偏移 `-2`） | `aclsparseComplex64*` | Device 输入（ABI 为可写指针，求解前后逐位只读不变） | 非空；每批次满足端点零约束 `ds[0,b] = ds[1,b] = 0` | `[m, batchCount]`，偏移 `i * batchCount + b` |
| `dl` | 下一对角线（偏移 `-1`） | `aclsparseComplex64*` | Device 输入（求解前后逐位只读不变） | 非空；每批次满足端点零约束 `dl[0,b] = 0` | `[m, batchCount]`，偏移 `i * batchCount + b` |
| `d` | 主对角线（偏移 `0`） | `aclsparseComplex64*` | Device 输入（求解前后逐位只读不变） | 非空 | `[m, batchCount]`，偏移 `i * batchCount + b` |
| `du` | 上一对角线（偏移 `+1`） | `aclsparseComplex64*` | Device 输入（求解前后逐位只读不变） | 非空；每批次满足端点零约束 `du[m-1,b] = 0` | `[m, batchCount]`，偏移 `i * batchCount + b` |
| `dw` | 上二对角线（偏移 `+2`） | `aclsparseComplex64*` | Device 输入（求解前后逐位只读不变） | 非空；每批次满足端点零约束 `dw[m-2,b] = dw[m-1,b] = 0` | `[m, batchCount]`，偏移 `i * batchCount + b` |
| `x` | 输入为右端项 `rhs`，输出原地保存解 `X` | `aclsparseComplex64*` | Device 输入/原地输出 | 非空，不与系数或工作区非法重叠 | `[m, batchCount]`，偏移 `i * batchCount + b` |
| `batchCount` | 批量方程组个数 | `int` | Host 输入 | `1 <= batchCount <= INT_MAX`，`< 1` 或尺寸溢出返回 `ACL_SPARSE_STATUS_INVALID_VALUE` | 标量 |
| `pBufferSizeInBytes` | 工作区所需字节数查询输出 | `size_t*` | Host 输出 | 非空可写指针 | 标量 |
| `pBuffer` | 设备侧临时工作区 | `void*` | Device 工作区 | `m > 1` 时非空、起始地址 128 字节对齐、容量不少于查询值且不与输入输出重叠 | 字节缓冲区 |

计算公式：对每个批次 $b \in \{0, 1, \dots, \mathrm{batchCount}-1\}$，独立求解 $m \times m$ 复数五对角线性方程组

$$A^{(b)} x^{(b)} = \mathrm{rhs}^{(b)}$$

其中第 $i$ 行（$0 \le i < m$）的矩阵向量乘定义为（越出 $[0, m)$ 的项为 $0$）：

$$\mathrm{ds}_{i,b} x_{i-2,b} + \mathrm{dl}_{i,b} x_{i-1,b} + \mathrm{d}_{i,b} x_{i,b} + \mathrm{du}_{i,b} x_{i+1,b} + \mathrm{dw}_{i,b} x_{i+2,b} = \mathrm{rhs}_{i,b}$$

通过一系列 $2 \times 2$ 复数酉 Givens 平面旋转左乘消去下二对角线 `ds` 与下一对角线 `dl`，得到上带宽为 4 的上三角带状矩阵 $R^{(b)} = (Q^{(b)})^H A^{(b)}$ 与变换右端项 $\tilde{b}^{(b)} = (Q^{(b)})^H \mathrm{rhs}^{(b)}$，随后自底向上带状回代求出 $x^{(b)}$ 并原地写回 `x`。

# 需求分析（required）

## 需求描述

基于 Ascend C 在昇腾 950（`arch35`）平台实现 `aclsparseCgpsvInterleavedBatch_bufferSizeExt` 与 `aclsparseCgpsvInterleavedBatch` 两个公共 C 接口，支持 `complex64` 数据类型与 `algo = 0`（QR 分解），满足昇腾 950PR 上的官方 ATK 精度（固定 200 例 + 随机 800 例）、203 例性能（逐例 `GPU solve Kernel 中位数 / NPU solve Kernel 中位数 >= 0.3`）及 HBM / L2 工作区内存验收标准。

## 需求拆解

1. **公共头文件与复数 C ABI 对齐**：
   - 在 `include/cann_ops_sparse.h` 中定义 `aclsparseComplex64`（`{ float real; float imag; }`，大小 8 字节，成员偏移 0 与 4，附编译期 `static_assert` 布局与 `aclsparseComplex` 二进制兼容校验），导出两个 C 符号；
   - 保持求解接口中 `ds, dl, d, du, dw` 非 `const` 指针签名与对标接口一致，同时在实现中严格只读访问系数数组。
2. **完备的 Host 参数、溢出、对齐与别名校验**：
   - 区分句柄空指针（`ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`）、不支持的算法枚举（`algo = 1, 2` 返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`）与非法参数（`algo < 0` 或 `algo > 2`、`m < 1`、`batchCount < 1`、空数据指针、未 128 字节对齐工作区、尺寸或地址跨度溢出、缓冲区指针重叠别名，均返回 `ACL_SPARSE_STATUS_INVALID_VALUE`）；
   - 绑定 `handle` 关联的 `aclrtStream` 异步下发，不插入全局同步，并通过下发前 `aclrtGetLastError` 清理与下发后 `aclrtPeekAtLastError` 捕获入队错误。
3. **无中间上下溢的复数 QR 与 Smith 除法**：
   - 复数 Givens 旋转对实虚四分量按最大模长的 2 的幂次做无损指数缩放，避免 $|a|^2 + |b|^2$ 在大数溢出或小数下溢；
   - `m = 1` 直接退化求解与 `m >= 2` 上三角回代均采用 Smith 分支缩放复数除法，正确传播 `NaN`/`Inf` 与奇异主元的 IEEE-754 分类信号。
4. **L2 容量有界的工作区槽位复用设计**：
   - 利用 SIMT 网格步长循环中并发活跃线程数有界的特性，按并发线程槽位（`activeSlots`）分配 5 段上三角带状工作区，使小批量场景零额外开销，超大规模批量（如 I/O > 500 MiB 的 `m = 4096, batchCount = 4096` 内存专项）工作区严格控制在 950PR 的 112 MiB L2 容量以内。

# 详细设计（required）

## 算子分析

### 数学公式

#### 1. 缩放防溢出复数酉 Givens 旋转

设主元 $a = a_r + i a_i \in \mathbb{C}$，待消元项 $b = b_r + i b_i \in \mathbb{C}$。取四分量绝对值上界

$$M = \max(|a_r|, |a_i|, |b_r|, |b_i|)$$

- 当 $M == 0$ 时，无需旋转，置 $c = 1,\ s = 0,\ r = 0$；
- 当 $M$ 非有限（含 `NaN` 或 `Inf`）时，走 IEEE 非有限传播分支，保持异常分类可诊断；
- 当 $0 < M < \infty$ 时，提取 $M$ 的浮点数指数构造精确 2 的幂次缩放因子 $2^{-e}$ 与 $2^{e}$，令 $\tilde{a} = 2^{-e} a$、$\tilde{b} = 2^{-e} b$，此时最大分量落在规格化区间内：
  - 若 $|\tilde{a}| == 0$，取 $c = 0,\ s = \overline{\tilde{b}} / |\tilde{b}|,\ r = 2^{e} |\tilde{b}|$；
  - 若 $|\tilde{a}| > 0$，令 $|\tilde{a}| = \sqrt{\tilde{a}_r^2 + \tilde{a}_i^2}$，$h = \sqrt{|\tilde{a}|^2 + |\tilde{b}|^2}$，单位相位 $\alpha = \tilde{a} / |\tilde{a}|$，构造酉旋转参数：
    $$c = \frac{|\tilde{a}|}{h} \in \mathbb{R}_{\ge 0}, \qquad s = \frac{\alpha \overline{\tilde{b}}}{h} \in \mathbb{C}, \qquad r = \alpha \cdot (2^{e} h) \in \mathbb{C}$$
    满足 $c^2 + |s|^2 = 1$ 且
    $$\begin{pmatrix} c & s \\ -\bar{s} & c \end{pmatrix} \begin{pmatrix} a \\ b \end{pmatrix} = \begin{pmatrix} r \\ 0 \end{pmatrix}$$

对同列上下两行元素 $(u, v)$ 及右端项的作用统一为（乘加采用 `fmaf` 降低舍入误差）：

$$u' = c u + s v, \qquad v' = -\bar{s} u + c v$$

#### 2. 前向五对角消元与填充带

消除下带宽 2 会产生上带宽 4，即上三角因子 $R$ 共有 5 条非零对角线：$d'$（主对角）、$du'$（`+1`）、$dw'$（`+2`）、$d_4'$（`+3`）、$d_5'$（`+4`）：

- $m = 1$：无需消元与工作区，直接计算 $x_{0,b} = \mathrm{rhs}_{0,b} / d_{0,b}$；
- $m = 2$：仅对行 $(0, 1)$ 做一次 Givens 旋转消去 $\mathrm{dl}_{1,b}$，随后两行回代；
- $m \ge 3$：
  - 第 $i = 1$ 行：$\mathrm{ds}_{1,b} = 0$，仅对行 $(0, 1)$ 旋转一次消去 $\mathrm{dl}_{1,b}$，在行 $0$ 产生填充项 $d_4'[0] = s \cdot \mathrm{dw}_{1,b}$；
  - 第 $i = 2 \dots m-1$ 行：
    1. 对行 $(i-2, i)$ 旋转消去 $\mathrm{ds}_{i,b}$，行 $i-2$ 产生最终定型的 $(d', du', dw', d_4', d_5')$ 与 $\tilde{b}_{i-2}$，写入工作区及 `x`；
    2. 对行 $(i-1, i)$ 旋转消去更新后的 $\tilde{\mathrm{dl}}_{i,b}$，更新驻留在寄存器中的两行滑动窗口 `r_p2`（行 $i-1$）与 `r_p1`（行 $i$）。

#### 3. Smith 复数除法与后向带状回代

对 $i = m-1, m-2, \dots, 0$，维护寄存器滑动解窗口 $(x_{i+1}, x_{i+2}, x_{i+3}, x_{i+4})$：

$$\mathrm{num}_i = \tilde{b}_i - \sum_{k=1}^{\min(4,\, m-1-i)} R_{i, i+k} \, x_{i+k}, \qquad x_i = \mathrm{SmithDiv}(\mathrm{num}_i, d'_i)$$

其中 $\mathrm{SmithDiv}(p, q)$ 按 $|q_r| \ge |q_i|$ 与 $|q_r| < |q_i|$ 分支以较大分量为基准求比值 $t$ 与缩放分母，并在乘积项为零时跳过无关乘法以避免在有限项上混入伪 `NaN`。

### 支持数据类型

- 系数 `ds, dl, d, du, dw` 与右端项/解 `x`：全部为 `aclsparseComplex64`（`complex64`，实部与虚部均为 IEEE-754 `float32`），不支持混合数据类型。

### 支持形状

- 矩阵阶数 `1 <= m <= INT_MAX`，批量数 `1 <= batchCount <= INT_MAX`，且 `m * batchCount` 与字节跨度无整数溢出；
- 内存布局固定为交错行主序 `[m, batchCount]`，涵盖 $m = 1, 2, 3$ 极小边界、非 2 幂尺寸（如 `m = 7, 31, 63, 257, 1023`）、长系统（如 `m = 16384`）及大批量系统。

## 算子实现

### 实现方案

#### host侧设计：

tiling策略：Host 侧计算实际并发线程槽位数 `activeSlots`、单核线程宽度 `blockBatch`、网格跨度 `gridStride` 与 128 字节对齐后的单段复数步长 `wsSegComplex`，连同 `m`、`batchCount`、`slotStride` 通过值传递结构体 `CgpsvInterleavedBatchTilingData` 直接下发至核函数形参，不在每次调用时额外发起动态 Tiling 设备内存分配。

##### 1. 分核策略：

- 通过 `GetAivCoreCount()` 获取昇腾 950PR 的可用 AIV 核数（56 核），最大并发槽位上限 `kMaxCgpsvSlots = 1792`（`56 * 32`）；
- **128B 缓存行感知自适应单核线程宽度**：当 `batchCount >= 32` 且为 16 的整数倍时，`x` 每行天然按 128 字节（16 个 `aclsparseComplex64`）缓存行对齐，单核采用 `blockBatch = 16` 线程使并发度在 56 个 AIV 核上翻倍展开且零跨核伪共享；当 `batchCount` 非 16 倍数或 `< 32` 时，单核采用 `blockBatch = 32` 线程（单 warp），将相邻批次收敛在同一 AIV 核内避免跨核写回乒乓；
- 同时根据单批次 5 条复数工作区对角线随 `m` 的字节开销计算 L2 工作区预算上限 `l2CapWarps = max(1, min(56, floor(96 MiB / (5 * 8 * m * 32))))`，使 `_bufferSizeExt` 与求解端完全确定且一致；
- 实际启动块数 `numBlocks = max(1, min({ ceil(batchCount / blockBatch), aivCoreNum, activeSlots / blockBatch }))`。

##### 2. 数据分块和内存优化策略：

- **寄存器级行滑动窗口**：在单个 SIMT 线程内部，前向消元将活跃的两行状态 `r_p2`、`r_p1`（共 12 个复数 = 96 字节）全程保存在线程私有寄存器中；后向回代将最近 4 个已求解分量 `x_ip1..x_ip4`（32 字节）保存在寄存器中，消除跨行同步开销。
- **128 字节对齐的并发槽位复用工作区（防多路组相联冲突且严格驻留 112 MiB L2）**：
  - 当 `m <= 1` 时，`wsBytes = 0`；
  - 当 `m > 1` 时，由 `rawActive = min(batchCount, l2CapWarps * 32)` 对齐得到 `activeSlots`（默认按 32 槽位对齐；对单块小批量 `rawActive < 32` 且 32 槽位填充超过 `15 MiB` 的长系统如 `16384 x 8`，自动收缩至 16 槽位或 `rawActive` 以满足 16 MiB 额外内存门槛），单段复数容量按 16 个 `aclsparseComplex64`（128 字节）向上取整，并在预算内偏向奇数倍 128B 缓存行步长以消除 `wsD/wsDU/wsDW/wsD4/wsD5` 五段同偏移访问的 L1/L2 组相联冲突：
    $$\mathrm{alignedComplex} = \left\lceil \frac{m \times \mathrm{activeSlots}}{16} \right\rceil \times 16, \qquad \mathrm{wsBytes} = 5 \times \mathrm{segComplex} \times 8 \text{ bytes}$$
  - 在 203 例性能套件全部规模（最大 `m * batchCount = 262,144`）下，最大工作区仅 `10.0006 MiB <= 16 MiB`；在超 500 MiB I/O 的内存专项（如 `m = 4096, batchCount = 4096`，输入输出共 `768 MiB`）下，`l2CapWarps = 19`（`608` 个并发线程槽位在网格步长循环中逐轮复用各自槽位），工作区精确封顶在 `95.0006 MiB`（`99,615,360 B`），严格小于 950PR 的 `112 MiB` L2 有效预算且远低于对标 GPU 工作区（`256 MiB`），同时同一线程块内按 `row * slotStride + slot` 保持连续合并读写。
- **零冗余清零**：前向消元按行覆盖写入回代所需的全部有效索引（`wsD4` 覆盖 `0..m-4`，`wsD5` 覆盖 `0..m-5`），Host 侧无需调用 `aclrtMemsetAsync` 预清零工作区，保证单次求解仅产生 1 个计算 Kernel、零额外设备内存清零活动。

##### 3. tilingkey规划策略：

- 本算子数据类型（`complex64`）、布局（Interleaved）与算法（`algo = 0` QR）均单一确定，`m == 1`、`m == 2` 与 `m >= 3` 为统一 SIMT 入口内的线程级标量常量分支（同一调用内所有线程 `m` 相同，warp 内零分支发散），`blockBatch`（`16` 或 `32`）在 `cgpsv_interleaved_batch_kernel` 内按 `tiling.blockBatch` 选择 `dim3{16}` 或 `dim3{32}` 分派同一 `CgpsvSimtCompute` 核函数，将指令体积远控制在 L1 I-Cache 预算之内。

#### kernel侧设计：

- 采用 `arch35` SIMD+SIMT 混合启动框架：
  `cgpsv_interleaved_batch_kernel_do` → `cgpsv_interleaved_batch_kernel<<<numBlocks, nullptr, stream>>>`（声明 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`）→ `CgpsvInterleavedBatchSimtLauncher::Init/Process` → `asc_vf_call<CgpsvSimtCompute>(dim3{16 或 32}, ...)`；
- 在 `CgpsvSimtCompute` 内：
  - 每个硬件线程绑定固定工作区槽位 `slot = blockIdx.x * blockDim.x + threadIdx.x`；
  - 外层按 `for (uint32_t myBatch = slot; myBatch < batchCount; myBatch += gridStride)` 遍历所负责的批次；
  - `m == 1`：走 `CgpsvSolveM1`，从 `d[myBatch]` 与 `x[myBatch]` 读取复数，经 `SmithDiv` 一步写回 `x[myBatch]`；
  - `m == 2`：走 `CgpsvSolveM2`，在寄存器内完成行 `(0, 1)` 单次复数 Givens 旋转与 2 阶回代（无需读写全局工作区，进一步降低极小阶延迟）；
  - `m >= 3`：走 `CgpsvProcessOneBatch`，先完成行 `(0, 1)` 首步消元初始化 `r_p2, r_p1`，再经 `CgpsvForwardMainLoop` 逐行读取 `ds, dl, d, du, dw, x` 并向本线程专属 `slot` 写出 `wsD, wsDU, wsDW, wsD4, wsD5` 与变换后右端项，最后调用 `CgpsvBackwardSub` 自 `m - 1` 至 `0` 带状回代原地更新 `x`；
- 编译期对该 Kernel 源文件附加 `-ffp-contract=off -fno-fast-math`，确保显式 `fmaf` 生效且编译器不做破坏缩放/Smith 除法数值语义的代数重排。

## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Ascend 950PR（`arch35`，正式验收硬件） | √ |
| Ascend 950DT（`arch35`，兼容运行） | √ |
| Atlas A2 / A3（`arch22`） | 不涉及（任务书指定昇腾 950 平台；非 `arch35` 构建提供符号级 `ACL_SPARSE_STATUS_NOT_SUPPORTED` 桩以保持全仓跨架构编译兼容） |

## 算子约束限制

1. 仅支持 `aclsparseComplex64` 单精度复数与 `algo = 0`（QR 分解）；其它 `algo`、转置、非交错布局、变长分组批量、广播及单系统多列右端项均不支持并显式返回对应错误状态码。
2. 调用方须保证输入五条对角线满足端点越界位置置零约定（`ds[0]=ds[1]=0`、`dl[0]=0`、`du[m-1]=0`、`dw[m-2]=dw[m-1]=0`）。
3. `m > 1` 时 `pBuffer` 须不少于 `aclsparseCgpsvInterleavedBatch_bufferSizeExt` 查询所得字节数、满足 128 字节对齐，且与 `ds, dl, d, du, dw, x` 互不重叠；裸指针容量合法性由调用方或上层封装保证。

# 可维可测分析

## 精度标准/性能标准

| 验收标准 | 描述(不涉及说明原因) | 标准来源 |
| --- | --- | --- |
| 精度标准 | 在昇腾 950PR 上通过官方 ATK 执行固定集 `accuracy_fixed_200.json`（200 例）与现场随机集 `accuracy.yaml`（800 例），覆盖 `ACC-001`～`ACC-003`、`m=1/2/3` 边界、特殊值与非法参数专项；以独立 CPU `complex128` 五对角 QR 为唯一 Golden，实部与虚部独立满足 `atol = rtol = 2^-13` 通过比例 `>= 0.99` 且最大有限绝对误差 `<= max(1e-2, 32 * ULP(g_low))`，五个输入系数数组求解前后逐位不变 | 任务书 §3.2 及混合容差标准第 2.1～2.3 节 |
| 性能标准 | 在昇腾 950PR 上执行冻结清单 `official_performance.json` 全部 203 例（含 `P-001`～`P-003`），预热不少于 10 次、正式采样不少于 30 次取单次调用全部 solve device kernel 耗时之和的中位数，逐例满足 `GPU solve Kernel 中位数 / NPU solve Kernel 中位数 >= 0.3`（对照 CUDA 12.6.3 `cusparseCgpsvInterleavedBatch` 实测基线，Event 耗时同步采集作参考） | 任务书 §3.3 |
| 内存标准 | 全规模记录输入就绪基线、总峰值与额外峰值，`NPU 额外峰值 <= max(16 MiB, 1.5 * 同口径 GPU 额外峰值)`；同时基于并发槽位复用工作区设计，全部验收规模（含 I/O > 500 MiB 的 `4096 x 4096` 专项）工作区上界为 `95.00 MiB`，严格不超过 950PR 经 `ACL_DEV_ATTR_L2_CACHE_SIZE` 查询的 L2 容量（112 MiB）及 GPU 峰值 1.5 倍门槛 | 任务书 §3.4 |

## 兼容性分析

本设计新增 `aclsparseComplex64`（与仓内既有 `aclsparseComplex` / `aclsparseComplex_t` 保持相同 8 字节 `{real, imag}` 二进制布局）及 `aclsparseCgpsvInterleavedBatch_bufferSizeExt`、`aclsparseCgpsvInterleavedBatch` 两个独立 C 接口，不修改既有实数接口 `aclsparseSgpsvInterleavedBatch` 及仓内其它算子的签名、结构体与执行路径；同时在非 `arch35` 架构目标下提供统一返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED` 的轻量兼容桩，确保 `ops-sparse` 全仓在各架构构建目标下符号与 ABI 一致。
