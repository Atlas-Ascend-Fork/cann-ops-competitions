# aclsparseCgpsvInterleavedBatch（Ascend 950）算子设计文档

# 需求背景（required）

## 需求来源

本设计文档对应 2026 年 12 月 CANN 社区开源任务：**[12月社区任务-aclsparseCgpsvInterleavedBatch算子开发（950）](https://www.hiascend.com/activities/task-center/details/73a6ef6e26434862897adab87b298746)**，目标仓库为 [`cann/ops-sparse`](https://gitcode.com/cann/ops-sparse)（关联需求 Issue `#575`，代码实现 PR：[`cann/ops-sparse!798`](https://gitcode.com/cann/ops-sparse/merge_requests/798)）。

## 背景介绍

### 算子功能定位

`aclsparseCgpsvInterleavedBatch` 面向昇腾 950（`Ascend 950PR` / `Ascend 950DT`，`arch35` / `dav-3510`）提供批量单精度复数（`complex64` / `aclsparseComplex64`）五对角线性方程组的交错布局求解能力。在高频电磁仿真、声波/地震有限差分隐式格式、量子力学高阶紧致差分与频域信号处理等科学计算场景中，往往需要同时求解数百至数千个独立的复数五对角线性系统 $A^{(b)} x^{(b)} = rhs^{(b)}$。采用行主序交错布局（`offset(row, batch) = row * batchCount + batch`）可将同一行跨批次的元素在内存中连续排布，天然契合昇腾 950 AIV 64-lane SIMD 宽向量访存与高吞吐计算。

### 业界对标与现有实现分析

- **业界标杆**：对标 NVIDIA CUDA Toolkit 12.6.3 cuSPARSE 中的 `cusparseCgpsvInterleavedBatch_bufferSizeExt` 与 `cusparseCgpsvInterleavedBatch`，固定算法 `algo = 0`（基于复数酉 Givens 旋转的正交 QR 分解，无选主元行交换、无算法静默替换）。
- **仓库现状**：`cann/ops-sparse` 已有实数五对角交错批求解 `aclsparseSgpsvInterleavedBatch`（采用单层标量 SIMT、`1 thread = 1 batch` 直读直写 GM、全量 $O(m \cdot B)$ 工作区），尚无 `complex64` 版本。若直接将标量 SIMT 方案平移到复数版本，会面临三大瓶颈：
  1. **长系统小批量核利用率极低**：当 $B \le 32$、$m \ge 1024$（如 `P-002: m=16384, B=8`）时，`1 thread = 1 batch` 仅使用 1 个 AIV 上的少量线程，其余 55 个 AIV 完全空转；
  2. **标量 GM 访存延迟受限**：短/中阶数系统反复经由 GM 读写 5 条上三角 $R$ 因子，导致相对 GPU 退化到 `~0.3x` 边缘；
  3. **大输入规模工作区超限**：全量 $O(m \cdot B)$ 工作区在 `MEM-001 (m=4096, B=4096, 768 MiB I/O)` 上需 `640 MiB`，远超 950PR 的 128 MiB L2 与任务书路线 2 的 `112 MiB` 上限。
- **本方案目标**：基于 Ascend 950 (`dav-3510`) 硬件微架构，从零设计 **Pure 64-lane RegBase SIMD 4-Mode 动态分派引擎 + 二维并行 1-Level / 2-Level 块 QR + 112 MiB 有界片上 L2 工作区**，在严格满足精度、数值鲁棒性与内存安全契约的前提下，实现全量 203 例全面大幅超越 CUDA 12.6.3 cuSPARSE。

### 实现路径与公共接口路径

- 公共头文件：`include/cann_ops_sparse.h`（复用主干 `struct aclsparseComplex64 { float real; float imag; }` 并补齐 C11 `_Static_assert` / C++ `static_assert` 布局断言；声明 `aclsparseCgpsvInterleavedBatch_bufferSizeExt` 与 `aclsparseCgpsvInterleavedBatch`）
- 算子源码目录：`sparse/cgpsv_interleaved_batch/arch35/`
  - `cgpsv_interleaved_batch_tiling_data.h`：Host/Device 共享 Tiling 结构
  - `cgpsv_interleaved_batch_kernel.h`：核函数启动声明与全局常量
  - `cgpsv_interleaved_batch_host.cpp`：参数/溢出/别名校验、解析 Tiling、工作区计算与异步下发
  - `cgpsv_interleaved_batch_simd_common.h`：64-lane 复数 SIMD 原语、4 路纯 FMA 酉 Givens、4-FMA 回代、边界掩码与 UB 搬运辅助
  - `cgpsv_interleaved_batch_m2_p2_2lvl.h`：Mode 2 二级并行 Phase 2（P2a/P2b）`< 6 KB` 拆分 VF 实现
  - `cgpsv_interleaved_batch_scalar_fb.h`：精确 $2^k$ 预缩放与硬化 Smith 复除法的标量 QR 回退路径
  - `cgpsv_interleaved_batch_simd_serial_kernel.cpp`：Mode 0 / Mode 1（Full-UB 零 WS）/ Mode 3（L2-Streamed & Checkpointed）独立编译单元
  - `cgpsv_interleaved_batch_simd_m2_kernel.cpp`：Mode 2（1-Level / 2-Level 二维并行块 QR）独立编译单元
- 算子文档与测试目录：`sparse/cgpsv_interleaved_batch/README{,_en}.md`、`test/cgpsv_interleaved_batch/`、`README{,_en}.md`、`docs/{zh,en}/api_list.md`

---

# 需求分析（required）

## 需求描述

在昇腾 950（`Ascend 950PR` / `Ascend 950DT`，`arch35`）平台上实现 `aclsparseCgpsvInterleavedBatch_bufferSizeExt` 与 `aclsparseCgpsvInterleavedBatch` 两个 C ABI 接口，支持 `aclsparseComplex64` 交错布局批量五对角线性方程组的 QR（`algo = 0`）求解，满足功能契约、混合容差精度标准（ATK 固定 200 + 随机 800）、全量 203 例性能门禁（逐例 $\ge 0.30\times$ CUDA 12.6.3 cuSPARSE）以及路线 2 片上 L2 工作区内存门禁（最大工作区 $\le \min(112\text{ MiB}, \text{L2})$ 且零泄漏）。

## 需求拆解

| 需求项 | 核心规格与验收目标 | 设计落地方式 |
| --- | --- | --- |
| 公共 C ABI 与复数类型 | `aclsparseComplex64 { float real; float imag; }`，8 字节，偏移 0/4，C11/C++ 编译期断言 | 复用 `include/cann_ops_sparse.h` 既有结构体并添加 `_Static_assert` / `static_assert` |
| 交错布局与边界零契约 | `offset(i, b) = i * batchCount + b`；`ds[0..1], dl[0], du[m-1], dw[m-2..m-1]` 按数学 0 处理，不读不写 | Host/Kernel 所有读写严格按行号屏蔽越界对角线，即便边界为 `NaN`/`Inf` 亦不影响求解 |
| 只读输入与原地输出 | `ds/dl/d/du/dw` 逐位不变；`x` 原地覆盖为解；禁止 `x` 与系数数组及 `pBuffer` 重叠 | Host 校验 `RangesOverlap` 与 `IsAddressSpanRepresentable`，Kernel 仅读系数、原地写 `x` |
| 算法契约与错误语义 | 仅支持 `algo = 0`（QR）；`1/2` 返回 `NOT_SUPPORTED`，其余非法值返回 `INVALID_VALUE`；128B 对齐工作区；异步流执行 | `ValidateDataPtrs` + `ValidateWorkspace` + clear-launch-peek 异步错误捕获 |
| 极端尺度与批次隔离 | 单列奇异、`NaN`/`Inf`、接近 $2^{120}$ 或 $2^{-126}$ 次正规数不得污染其他 batch | SIMD 路径做快速尺度/有限性检测，异常 batch 组自动降级至逐列独立精确 $2^k$ 预缩放 + Smith 除法标量 QR |
| 性能目标 | 203 例逐例 $\ge 0.30\times$ GPU（目标全线反超 GPU） | 4-Mode 64-lane SIMD + 2D 并行 2-Level 块 QR + 奇数 UB stride + `< 6 KB` VF + 4 路纯 FMA |
| 内存与 L2 目标 | 路线 2：工作区 $\le 112\text{ MiB}$ 且 $\le \text{L2}$；`MEM-001`（768 MiB I/O）受控且稳态零泄漏 | `m <= 72` 零工作区；`Mode 2 Stream <= 84 MiB`；`Mode 2/3 Ckpt <= 64 MiB`；全 203 例最大 `74.86 MiB`，`MEM-001` 仅 `18.38 MiB` |

---

# 详细设计（required）

## 算子分析

### 数学公式

对每个独立批次 $b \in [0, \text{batchCount} - 1]$，求解 $m \times m$ 复数五对角线性方程组 $A^{(b)} x^{(b)} = rhs^{(b)}$：

$$ds[i, b] \cdot x[i - 2, b] + dl[i, b] \cdot x[i - 1, b] + d[i, b] \cdot x[i, b] + du[i, b] \cdot x[i + 1, b] + dw[i, b] \cdot x[i + 2, b] = rhs[i, b]$$

其中 $0 \le i < m$，越界项视为数学 0：$ds[0..1, b] = 0$，$dl[0, b] = 0$，$du[m - 1, b] = 0$，$dw[m - 2..m - 1, b] = 0$。

#### 1. 复数酉 Givens 旋转 QR 分解（`algo = 0`）

通过自上而下依次左乘一系列 $2 \times 2$ 复数酉 Givens 旋转矩阵 $G$，将五对角矩阵 $A$ 约化为带宽为 4 的上三角矩阵 $R$（$Q^H A = R$，同时更新 $y = Q^H rhs$）：

对第 $i = 0, \dots, m - 2$ 列，依次消去次下对角元 $A[i + 1, i]$（若存在）及次次下对角元 $A[i + 2, i]$（若 $i + 2 < m$）。给定主元 $f \in \mathbb{C}$ 与待消元 $g \in \mathbb{C}$，采用 LAPACK `clartg` 酉约定（实余弦 $c \in [0, 1]$，复正弦 $s \in \mathbb{C}$，满足 $c^2 + |s|^2 = 1$）：

$$r = \sqrt{|f|^2 + |g|^2}, \quad c = \frac{|f|}{r}, \quad s = \frac{f \cdot \bar{g}}{|f| \cdot r} \quad (f \ne 0)$$

左乘酉变换：

$$\begin{pmatrix} c & s \\ -\bar{s} & c \end{pmatrix} \begin{pmatrix} f & u_1 & u_2 & u_3 & u_4 \\ g & v_1 & v_2 & v_3 & v_4 \end{pmatrix} = \begin{pmatrix} r' & u_1' & u_2' & u_3' & u_4' \\ 0 & v_1' & v_2' & v_3' & v_4' \end{pmatrix}$$

消元产生的填入项（fill-in）使上三角矩阵 $R$ 每行至多包含 5 条非零对角线：$r_0[i] = R[i, i]$、$r_1[i] = R[i, i+1]$、$r_2[i] = R[i, i+2]$、$r_3[i] = R[i, i+3]$、$r_4[i] = R[i, i+4]$。

#### 2. 带宽 4 上三角回代

按 $i = m - 1, m - 2, \dots, 0$ 逆序回代求解：

$$x[i] = \frac{y[i] - r_1[i] x[i+1] - r_2[i] x[i+2] - r_3[i] x[i+3] - r_4[i] x[i+4]}{r_0[i]}$$

#### 3. 数值稳定复数除法与 $2^k$ 精确预缩放

- **SIMD 快速路径**：当块内元素均满足有限且落在安全动态范围（无中间平方上溢/下溢风险、无零主元）时，直接采用 `vsqrt` / `vdiv` 与纯 FMA 展开执行复数 Givens 与回代（复除法先算 $\text{invB} = \bar{b} / (b_r^2 + b_i^2)$ 再乘 $a$，避免分子中间乘积上溢）。
- **标量回退路径（`cgpsv_interleaved_batch_scalar_fb.h`）**：对触发异常掩码的 64-lane 批次组，逐列独立执行无舍入误差的 $2^k$ 幂次缩放（`ldexpf` 级动态移指数，覆盖 $2^{120}$ 与 $2^{-126}$ 次正规数）+ 硬化 Smith 复数除法与防溢出 `hypot` 复数 Givens，确保单列奇异或 `NaN`/`Inf` 严格隔离不扩散至相邻 batch。

### 支持数据类型

| 参数 | 数据类型 | 内存布局 | 备注 |
| --- | --- | --- | --- |
| `ds`, `dl`, `d`, `du`, `dw` | `aclsparseComplex64*` | `[m, batchCount]` 行主序交错 | `{float real; float imag;}`，8B，偏移 0/4，调用前后逐位不变 |
| `x` | `aclsparseComplex64*` | `[m, batchCount]` 行主序交错 | 输入为 RHS，输出原地覆盖为解 |
| `pBuffer` | `void*` | 128 字节对齐 Device 工作区 | `bufferSizeExt` 返回 0 时允许 `nullptr` |

### 支持形状

- `m >= 1`、`batchCount >= 1`（支持任意奇偶、素数与非 64 对齐批次数，如 `m = 1..16384+`、`batchCount = 1..4096+`）；
- `m * batchCount * 8` 不得溢出 `size_t` / `ptrdiff_t` / Device 地址空间。

---

## 算子实现

### 实现方案

#### 总体架构与数据流

```text
Host: aclsparseCgpsvInterleavedBatch / _bufferSizeExt
  ├─ 参数校验 (handle -> algo -> m/batchCount -> 指针/溢出/别名 -> pBuffer 128B 对齐)
  └─ PlanTilingAndWorkspace (基于 aivCores=56, UB=240KB, 64-lane SIMD, 84/64MiB L2 有界上限)
       ├─ Mode 0 (m == 1)                : 0 B WS  -> cgpsv_simd_serial_kernel (直接复除)
       ├─ Mode 1 (2 <= m <= 72)          : 0 B WS  -> cgpsv_simd_serial_kernel (Full-UB 全片上零 GM 中间态)
       ├─ Mode 3 Stream (73 <= m <= 160) : <=64MiB -> cgpsv_simd_serial_kernel (3级 ping-pong L2-Streamed)
       ├─ Mode 2 (m > 72, pb <= 28)      : <=84MiB -> cgpsv_simd_m2_kernel (2D 并行 1-Level / 2-Level 块 QR)
       │    ├─ L2-Streamed (useStream=1) : 零重算 U 因子流，最大 84 MiB (P-002=74.86 MiB)
       │    └─ Checkpointed (useStream=0): 块内检查点，最大 64 MiB
       └─ Mode 3 Ckpt (大 B 或兜底)      : <=64MiB -> cgpsv_simd_serial_kernel (63行检查点，MEM-001=18.38 MiB)
                                                       └─ 任意 64-lane 组异常 -> noinline ScalarSolveGmFallback
```

#### 1. Host 侧设计（`cgpsv_interleaved_batch_host.cpp`）

##### (1) Tiling 策略与 4-Mode 路由（`PlanTilingAndWorkspace`）

- 设单 SIMD 向量宽度 `kCgpsvSimdLanes = 64`（每 plane 为 64 个 FP32 = `256 B`，天然满足 128B 对齐），批组数 `pb = ceil(batchCount / 64)`，可用 AIV 核数 `aivCores = GetAivCoreCount()`（950PR 为 56），UB 池上限 `kCgpsvSimdUbPoolBytes = 240 KB`（预留 8 KB 校验 `GetUbSize() >= 248 KB`）。
- 路由决策顺序（保证 `bufferSizeExt` 与执行接口 100% 共享同一规划器）：
  1. **Mode 0（`m == 1`）**：`numBlocks = min(aivCores, pb)`，`wsBytes = 0`，直接向量化复除 $x = rhs / d$。
  2. **Mode 1（`2 <= m <= 72`）**：`kCgpsvFullUbMaxM = 72`，`numBlocks = min(aivCores, pb)`，`wsBytes = 0`，全部前向消元上三角 $R$ 与 $y$ 驻留 240 KB UB，零 GM 工作区读写。
  3. **Mode 3 L2-Streamed（`73 <= m <= 160`）**：`kCgpsvSerialStreamMaxM = 160`，`streamK = 17`（奇数 stride），每行保存 5 个 `complex64`（`10 planes`），当 `wsBytes <= 64 MiB` 时直接走零重算 L2 流水（每核独立无需核间同步）。
  4. **Mode 2 二维并行块 QR（`m > 72` 且 `pb <= 28` 且 `aivCores / pb >= 2`）**：
     - 沿 `m` 维切分 `pm` 个行块、`pb` 个批组，总启动 `pb * pm <= aivCores` 个核打满全部 56 AIV。
     - 通过硅片标定解析代价模型 `ChooseMode2PmAndPm2` 自动联合搜索最优 `(pm, pm2)`：
       - 单级 Phase 2（`pm2 = 0`）：$C_1 = 0.62 \cdot n_{\text{int}} + 3.5 \cdot \mathbb{I}[n_{\text{int}} > 39] + 1.40 \cdot pm + 3.0$
       - 二级并行 Phase 2（$4 \le pm_2 \le \min(16, \lfloor pm/2 \rfloor)$）：$C_2 = 0.62 \cdot n_{\text{int}} + 3.5 \cdot \mathbb{I}[n_{\text{int}} > 39] + 5.00 \cdot (\lceil pm / pm_2 \rceil - 1) + 1.40 \cdot pm_2 + 7.0$
     - 工作区优先尝试 `TryPlanMode2Stream`（`streamK = 14`，`18 planes/row`，上限 `kWsStreamCapBytes = 84 MiB << 112 MiB`）实现零重算回代；若超出则自动切至 `TryPlanMode2` 检查点模式（`ubChunkK <= 39` 奇数，`76 planes/ckpt`，上限 `kWsSoftCapBytes = 64 MiB`）。
  5. **Mode 3 Checkpointed（兜底与大批量场景，如 `MEM-001: 4096×4096`）**：
     - `ubChunkK = 63`（奇数 stride），每子块边界保存 2 行 carry 状态（奇数 11-plane 步长，`kCgpsvM3CkptPlanes = 21`），每核工作区仅 `ceil((m-2)/63 - 1) * 21 * 256 B`，并通过 `capBlocks = max(1, 64 MiB / wsPerBlockBytes)` 严格封顶总工作区在 `64 MiB` 内。例如 `MEM-001 (4096, 4096)` 实测总工作区仅 **`18.38 MiB`**（占 `112 MiB` 上限的 16.4%）。

##### (2) 精确工作区字节数公式（128 字节对齐）

设 `planeBytes = 256 B`（`64 × sizeof(float)`），`pb = ceil(batchCount / 64)`：
- **Mode 0 / Mode 1（`m <= 72`）**：$W = 0\text{ B}$；
- **Mode 3 L2-Streamed**：$W = \text{Align}_{128}\big(\min(\text{aivCores}, pb) \cdot \lceil (m-2)/17 \rceil \cdot 17 \cdot 10 \cdot 256\big) \le 64\text{ MiB}$；
- **Mode 2（1-Level / 2-Level）**：
  - 基础界面/归约平面数 $P_{\text{base}}(pm, pm_2) = pm \cdot 78 + 8 \cdot pm + 1 + \begin{cases} pm \cdot 52, & pm_2 = 0 \\ (pm - pm_2)\cdot 84 + pm_2\cdot(78 + 52 + 8) + \mathbb{I}[\text{ckpt}]\cdot pm_2 \cdot 18 \cdot K, & pm_2 \ge 4 \end{cases}$
  - Stream 子模式：$W = \text{Align}_{128}\big(pb \cdot (P_{\text{base}} + pm \cdot \lceil n_{\text{int}}/14 \rceil \cdot 14 \cdot 18) \cdot 256\big) \le 84\text{ MiB}$；
  - Checkpointed 子模式：$W = \text{Align}_{128}\big(pb \cdot (P_{\text{base}} + pm \cdot (\text{numSub} - 1) \cdot 76) \cdot 256\big) \le 64\text{ MiB}$；
- **Mode 3 Checkpointed**：$W = \text{Align}_{128}\big(\text{numBlocks} \cdot (\lceil (m-2)/63 \rceil - 1) \cdot 21 \cdot 256\big) \le 64\text{ MiB}$。

##### (3) 参数校验、溢出防护与异步下发

- 严格校验顺序：`handle == nullptr` → `algo` 校验（`1/2` 报 `NOT_SUPPORTED`，其余非 `0` 报 `INVALID_VALUE`）→ `m < 1 || batchCount < 1` → `CheckedMulSize` 事前乘法判溢 → `ValidateDataPtrs`（空指针、`IsAddressSpanRepresentable` 地址跨度判溢、`RangesOverlap` 禁止 `x` 与 5 条系数重叠）→ `ValidateWorkspace`（128B 对齐、必选非空、不与输入输出重叠）。
- 启动采用 `clear-launch-peek` 范式，将异步 kernel 入队错误精确映射为 `ACL_SPARSE_STATUS_EXECUTION_FAILED`。

#### 2. Kernel 侧设计（`arch35` Pure-SIMD + Wave 3 微架构优化）

##### (1) 2D 并行块 QR 三阶段协议（`cgpsv_simd_m2_kernel.cpp` & `cgpsv_interleaved_batch_m2_p2_2lvl.h`）

对于 `Mode 2`，同一批组内的 `pm` 个 AIV 核通过硬件 `AscendC::SyncAll<true>()` 在单次 kernel 启动内完成全量求解：
1. **Phase 1（全核并行块内消元）**：每个行块独立对内部行执行五对角复数 Givens QR，同时追踪左边界 2 列耦合填入项（`fill-in`），将每个行块压缩为 4 行界面方程（含 2 行左耦合、2 行右耦合与 RHS）写入 L2 驻留工作区。
2. **Phase 2（单级 / 二级并行界面系统求解）**：
   - 当 `pm2 == 0`：单核直接求解 `4 * pm` 阶紧凑界面五对角/块带状系统；
   - 当 `pm2 >= 4`（长系统如 `P-001 (4096×32)`、`P-002 (16384×8)`）：采用 **4-`SyncAll` 二级并行协议**：
     - **P2a（`pm2` 核并行超块约化）**：将 `pm` 个界面块划为 `pm2` 个超块，并行消除超块内部界面并写出紧凑上三角因子；
     - **P2b（顶层缩减与并行回代）**：顶层单核求解仅 `4 * pm2 <= 64` 阶全局核心系统，随后 `pm2` 核并行回代还原全部 `pm` 个块界面解。
3. **Phase 3（全核并行块内回代）**：利用 Phase 2 得到的精确界面边界解，通过向量化 `SimdM2P3PrepBndVf` 准备边界并沿块内逆序回代写回 `x`（Stream 模式下直接消费 L2 驻留上三角因子零重算；Checkpoint 模式按子块局部前向重演并回代）。

##### (2) Ascend 950PR（`dav-3510`）Wave 3 微架构专项优化

结合 `msprof op` 硬件 PMU 剖析与 `dav-3510` 硬件约束，落地 5 项定向微架构优化：
1. **冷路径 `noinline` 剥离 100 KB+ 标量 I-Cache 膨胀**：将 `ScalarSolveGmFallback`、`ScSolveSingleColumn` 及各模式编排函数标记为 `__attribute__((noinline))`，使 `cgpsv_simd_m2_kernel` 入口体积从 `132.95 KB` 降至 `3.09 KB`，`cgpsv_simd_serial_kernel` 从 `119.89 KB` 降至 `1.41 KB`。
2. **严守 8 KB SIMD VF I-Cache 上限**：针对 Mode 2 P2a 超块消元体量大的特点，使用两个 `noinline` 壳函数将其强制拆分为 `SimdM2P2aLoadAndElim01Vf`（`5.70 KB`）与 `SimdM2P2aElim23AndShiftVf`（`3.43 KB`），防止 BiSheng 编译器 VF 融合，确保全核所有 SIMD VF 严格 `< 6 KB << 8 KB`（实测 `m72_ub`/`m127_s` 指令缓存缺失率 `ic_miss = 0.00%`）。
3. **全链路奇数 UB Stride 消除 16-Bank 冲突**：Serial 路径采用 `11`-plane carry 步长、`subChunkK = 63`、`streamK = 17`、`capRows | 1u`；Mode 2 采用原生 `19`-plane carry / `78`-plane `redBlk`、`P2Win = 19`、`P2a = 27` 与奇数 `ubChunkK <= 39`，彻底规避 16-Bank Bank-0 冲突（实测 Serial `ldu_cflt` 降幅 >90%，降至 `0.87%`）。
4. **4 路独立纯 FMA 复数旋转与回代**：14-VReg `TreeRot4` + 精简无溢出旋转核（16/12 指令纯 FMA）、预取反 4-FMA 回代（`SimdSubMulUbNegX`）及 4 路批量 `Sqrt/Div`，充分隐藏 `dav-3510` Vector 流水线延迟。
5. **非对齐尾部批次安全掩码与零边界保护**：对最后一个批组中 `batch >= batchCount` 的冗余 lane 全程使用安全单位对角填充，且所有 GM 搬运严格限制在 `[0, batchCount)` 有效区间内，绝不越界访问。

## 支持硬件

- **支持**：Ascend 950PR / Ascend 950DT 系列产品（`arch35` / `dav-3510`，CANN 9.2.0+）
- **不支持**：Atlas A2（`arch22`）、Atlas A3（`arch22`）、Atlas 310P（`arch20`）

## 算子约束限制

1. 仅支持 `algo = 0`（复数酉 Givens QR），`algo = 1 / 2` 返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`，其余非法 `algo` 返回 `ACL_SPARSE_STATUS_INVALID_VALUE`。
2. 仅支持 `aclsparseComplex64`（`complex64`）与行主序交错布局 `[m, batchCount]`；`m >= 1`、`batchCount >= 1`。
3. 越界端点 `ds[0..1, :]`、`dl[0, :]`、`du[m-1, :]`、`dw[m-2..m-1, :]` 按数学 0 处理，不读取也不修改。
4. 五个系数指针与 `x` 均不可为空；系数数组调用前后逐位不变；`x` 原地写回且不得与任何系数数组重叠。
5. `pBuffer` 任意非空指针须满足 128 字节对齐；查询结果大于 0 时不可为空且容量不小于 `bufferSizeExt` 返回值，不得与输入输出重叠。
6. 异步执行于 `handle` 绑定流上，多流并发须各自提供独立 `pBuffer`。

---

# 可维可测分析（required）

## 精度标准/性能标准

- **精度标准**：遵循 CANN 生态算子混合容差标准与任务书要求，使用官方 ATK `26.11.11` 对比独立 CPU `complex128` 酉 Givens QR Golden，覆盖固定 200 例（ordinary 160 / special 32 / invalid 8）与现场生成随机 800 例（ordinary 640 / special 128 / invalid 32），同时校验相对残差、越界 NaN/Inf 忽略、奇异单列批次隔离及系数逐位不变。
- **性能标准**：官方 203 例性能清单（`warmup >= 10, repeat >= 30`），对标冻结 CUDA 12.6.3 `cusparseCgpsvInterleavedBatch` CSV，逐例校验 `input_sha256` 一致且满足 `GPU_kernel_us / NPU_kernel_us >= 0.30`。
- **内存标准**：路线 2（片上 L2 工作区），所有验收规模及 `MEM-001 (m=4096, B=4096, 768 MiB I/O)` 工作区严格 $\le \min(112\text{ MiB}, \text{L2})$，提供设备真实 L2 容量查询、`msprof op L2Cache` 片上命中实测与稳态循环零泄漏证据。

## 测试概览与 Ascend 950PR 实测验证

全部验证均在 **Ascend 950PR（`Ascend950PR_9579`，56 AIV @ 1650 MHz，128 GiB HBM，128 MiB L2，CANN 9.2.0）** 上完成（PR [`cann/ops-sparse!798`](https://gitcode.com/cann/ops-sparse/merge_requests/798) 单提交 `8ad2962`，冻结 `libops_sparse.so` SHA-256 `bec095e81b7457ad763f0f95724b5c0b6ec1a614bc139844cae6374cd3fe0d48`）：

| 验证维度 | 验证内容与工具 | Ascend 950PR 实测结果 | 结论 |
| --- | --- | --- | --- |
| 编译与 CI 门禁 | `build.sh --ops=cgpsv_interleaved_batch --soc=ascend950 --run` & `cann/ops-sparse!798` CI | 本地 0 警告；PR `#798` CI **16/16 项一次全绿**（含 8 路全平台编译、`codecheck`、`codecheck_style`、`SCA`、`PreSmoke_A900`） | PASS |
| C++ GTest 与文档示例 | 22 组 `m=1..16384` 参数化用例 + 7 项 ABI/契约/越界/隔离/极端尺度(`2^120`, `2^-126`)/双流并发 + 中英文 RAII 示例 | **29/29 PASS**；双语 README 示例 `-std=c++17 -O2 -Wall -Wextra -Werror` 0 警告实跑逐字一致 | PASS |
| 内存安全与竞争 | `mssanitizer --tool memcheck` & `racecheck` 覆盖全 Mode 0/1/2/3 与标量回退 | 全部核函数均报告 **`No error detected`**（9/9 PASS，0 Error / 0 Data Race） | PASS |
| 官方 ATK 精度 | ATK `26.11.11`（CPU `complex128` QR Golden）：Fixed-200 + Random-800（`seed=3363173335`） | **1,000 / 1,000 PASS**（ordinary 800/800、special 160/160、invalid 40/40） | PASS |
| 全量 203 例性能 | `warmup=10, repeat=30`，对标冻结 CUDA 12.6.3 cuSPARSE CSV（`sha256_mismatches = 0`） | **203/203 PASS 且 100% >= 2.851x GPU**：`min=2.851x` \| `p10=3.166x` \| `med=6.614x` \| **`geomean=7.309x`** \| **`max=54.673x`**；`P-001 (4096,32)=98.47 us (31.67x)`、`P-002 (16384,8)=230.68 us (54.67x)`、`P-003 (1024,256)=76.05 us (10.76x)` | PASS |
| 内存、L2 与零泄漏 | `ACL_DEV_ATTR_L2_CACHE_SIZE` + 全 203 例 WS + `MEM-001` + `msprof op L2Cache` + 200 轮循环 | `L2=128 MiB`（上限 `112 MiB`）；203 例最大 WS **`74.86 MiB`**；`MEM-001` WS **`18.38 MiB`**（总 HBM `1.197x I/O`，采样增量 `0 B`）；`P-001/P-002/P-003` L2 写命中 `64.85%–78.58%` 且 **`write_close_miss = far_miss = 0`**；200 轮稳态循环 **`0 B` 泄漏** | PASS |

## 兼容性分析

- **接口与 ABI 兼容**：完整复用 `include/cann_ops_sparse.h` 主干定义的 `aclsparseComplex64 { float real; float imag; }`，不破坏任何既有实数或复数稀疏算子的 ABI、导出符号与构建流程；头文件独立通过 C11 与 C++17 编译检查。
- **多架构共存**：算子源码全部隔离于 `sparse/cgpsv_interleaved_batch/arch35/` 与 `test/cgpsv_interleaved_batch/arch35/`，零改动根 `CMakeLists.txt` 与 `sparse/CMakeLists.txt`，不影响 Atlas A2/A3（`arch22`）及已有算子的编译和运行（已由 PR `#798` 的 A2/A5 × X86/ARM 8 路全平台 CI 编译与 `PreSmoke_A900` 验证通过）。
- **CANN 版本兼容**：已通过本地 CANN 9.2.0 与开源仓 CI（CANN 9.3.0）双版本全量编译与回归。
