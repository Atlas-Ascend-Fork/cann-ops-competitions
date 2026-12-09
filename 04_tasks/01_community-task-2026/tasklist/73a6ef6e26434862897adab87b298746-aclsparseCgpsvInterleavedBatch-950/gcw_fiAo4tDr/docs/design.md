# 需求背景（required）

## 需求来源

来自昇腾 CANN 12 月社区任务「aclsparseCgpsvInterleavedBatch 算子开发（950）」（任务 ID：`73a6ef6e26434862897adab87b298746`），目标仓库为 `cann/ops-sparse`，在昇腾 950 平台（`Ascend 950PR` / `Ascend 950DT`，`arch35` / `dav-3510`）上提供对标 cuSPARSE `cusparseCgpsvInterleavedBatch_bufferSizeExt` 与 `cusparseCgpsvInterleavedBatch` 的原生 Ascend C 实现。

## 背景介绍

### 应用价值与场景

五对角线性方程组广泛出现在一维高阶有限差分、紧致格式、样条插值、窄带偏微分方程隐式时间推进以及科学机器学习（AI4Science）物理求解模块中。批量交错存储（Row-Major Interleaved）将同一网格行跨样本连续存放，天然适配 SIMT/向量化访存与批量隐式更新。在昇腾 950 平台上提供复数（`complex64`）五对角批量 QR 求解能力，可避免展开为稠密矩阵带来的 $O(m^2)$ 存储与 $O(m^3)$ 计算膨胀。

### 对标接口与现状分析

`cann/ops-sparse` 仓中当前仅在 `arch35` 提供了 FP32 实数版本 `aclsparseSgpsvInterleavedBatch` / `aclsparseSgpsvInterleavedBatch_bufferSizeExt`，尚未提供复数（`complex64`）版本 `aclsparseCgpsvInterleavedBatch` / `aclsparseCgpsvInterleavedBatch_bufferSizeExt`。

| 参数 | 参数含义 | 类型/内存位置 | 支持数据类型 | 约束 | 逻辑形状 |
| --- | --- | --- | --- | --- | --- |
| `handle` | `aclsparseHandle_t` 库句柄 | Host 句柄 | opaque handle | 非空且签名合法；携带绑定 stream | 标量 |
| `algo` | 求解算法选择 | Host `int` | `int32` | 仅支持 `0`（QR/Givens）；`1/2` 返回 `NOT_SUPPORTED`，`<0` 或 `>2` 返回 `INVALID_VALUE` | 标量 |
| `m` | 五对角矩阵阶数 | Host `int` | `int32` | `1 <= m <= INT_MAX` 且无整数/字节溢出 | 标量 |
| `ds, dl, d, du, dw` | 距主对角线 `-2, -1, 0, +1, +2` 的五条对角线 | Device `aclsparseComplex64*` | `complex64` | 交错存储 `i*batchCount+b`；越界端点须置零；求解前后逐位只读不变 | `[m, batchCount]` |
| `x` | 右端项 RHS（输入）/ 原地解 X（输出） | Device `aclsparseComplex64*` | `complex64` | 交错存储 `i*batchCount+b`；原地覆写；不得与系数或 `pBuffer` 重叠 | `[m, batchCount]` |
| `batchCount` | 独立方程组批次数 | Host `int` | `int32` | `1 <= batchCount <= INT_MAX` 且总元素数无溢出 | 标量 |
| `pBufferSizeInBytes` | 查询工作区字节数输出指针 | Host `size_t*` | `size_t` | `_bufferSizeExt` 中不可为 `nullptr` | 标量 |
| `pBuffer` | 临时工作区设备指针 | Device `void*` | `uint8` byte buffer | `m > 1` 时非空、128 字节对齐、容量 `>=` 查询值、与输入输出不重叠 | `[pBufferSizeInBytes]` |

# 需求分析（required）

## 需求描述

在昇腾 950 平台使用 Ascend C 实现 `aclsparseCgpsvInterleavedBatch_bufferSizeExt` 与 `aclsparseCgpsvInterleavedBatch`，按固定算法 `algo=0`（复数 Givens 正交 QR 分解 + 回代）批量求解复数五对角线性方程组 $A^{(b)} x^{(b)} = \text{rhs}^{(b)}$（$b = 0, \dots, \text{batchCount}-1$），并将解原地写回 `x`。

## 需求拆解

1. **公共复数 ABI 与接口导出**：复用 `include/cann_ops_sparse.h` 既有 `aclsparseComplex { float x; float y; }` 定义 `typedef aclsparseComplex aclsparseComplex64;`（大小 8 字节、4 字节对齐、偏移 0/4，附 `static_assert` 及运行时布局测试），导出 `aclsparseCgpsvInterleavedBatch_bufferSizeExt` 与 `aclsparseCgpsvInterleavedBatch`。
2. **数值算法与精度**：采用防溢出 2 的幂精确缩放的复数 Givens QR 正交分解与 Smith 复数除法；覆盖小阶边界（`m=1/2/3`、`batchCount=1`）、极端尺度（`1e-25/1e+25`）、特殊值与奇异批次隔离（`signed_zero`、`nan_rhs`、`inf_rhs`、`singular`）；通过官方 ATK 200 固定 + 800 随机全量用例（对标独立 CPU `complex128` QR Golden，实/虚部满足 FLOAT32 混合容差 `atol=rtol=2^-13` 通过率 `>= 0.99`，最大有限误差 `<= max(1e-2, 32*ULP)`）。
3. **健壮性与异步执行**：全量校验 `handle`、`algo`、`m`、`batchCount`、尺寸与工作区乘法溢出、地址跨度溢出、空指针、128 字节对齐及输入/输出/工作区重叠别名；严格复用绑定 stream 异步入队，算子内无设备全局同步，支持多 stream 并发。
4. **性能与内存达标**：冻结 203 条性能用例（含 `P-001/002/003`）逐例满足 `GPU Kernel 中位数 / NPU Kernel 中位数 >= 0.30`（实测 203/203 全过，最小 `0.3353×`，中位 `0.5118×`）；全规模额外内存峰值满足 `<= max(16 MiB, 1.5 × GPU 额外峰值)`，超 500 MiB 专项（`4096×4096`，768 MiB I/O）工作区有界在 `95.0 MiB`（`99,614,720 B`）`<= min(112 MiB, 950PR 实测 L2 128 MiB)` 且总峰值低于 GPU。

# 详细设计（required）

## 算子分析

### 数学公式

对每个批次 $b \in \{0, \dots, \text{batchCount}-1\}$，五对角线性系统为：

$$ds_{i,b} x_{i-2,b} + dl_{i,b} x_{i-1,b} + d_{i,b} x_{i,b} + du_{i,b} x_{i+1,b} + dw_{i,b} x_{i+2,b} = \text{rhs}_{i,b}, \quad i = 0, \dots, m-1$$

其中越界索引项严格为零。采用酉 Givens 旋转将 $A^{(b)}$ 化为上带宽为 4 的上三角带状矩阵 $R^{(b)} = (Q^{(b)})^H A^{(b)}$（含 5 条上三角对角线 `d', du', dw', d4', d5'`）及变换右端项 $b'^{(b)} = (Q^{(b)})^H \text{rhs}^{(b)}$：

1. **前向消元**：
   - 第 1 行（$m \ge 2$）：对行 $(0, 1)$ 施加复数 Givens 旋转消去 $dl_1$；
   - 第 $i$ 行（$2 \le i < m$）：
     - Step 1：对行 $(i-2, i)$ 施加 Givens 旋转消去 $ds_i$，定型行 $i-2$ 并写出 $R$ 的 5 条上对角线及 $b'_{i-2}$；
     - Step 2：对行 $(i-1, i)$ 施加 Givens 旋转消去更新后的 $dl'_i$，滚动更新行 $(i-1, i)$ 的寄存器状态。
2. **实主元酉 Givens 旋转**：对复数主元 $a$ 与消去目标 $b$，取：
   $$G = \frac{1}{r}\begin{pmatrix}\overline{a} & \overline{b} \\ -b & a\end{pmatrix}, \quad r = \sqrt{|a|^2 + |b|^2}$$
   满足 $G G^H = G^H G = I$ 且新主元 $r \ge 0$ 为**纯实数**：
   - 仅需一次精确 2 的幂缩放（防 $[10^{-38}, 10^{+38}]$ 中间平方上溢/下溢）+ 单次硬件 `rsqrtf` 及 1 步 Newton-Raphson 迭代（达完整 24-bit FP32 精度，无 `sqrtf` 与额外除法）；
   - Step 1 中行 $i-2$ 的主元恒为实数，自动退化为实余弦 $c \in \mathbb{R}$ 的轻量旋转；
   - 回代阶段第 $0 \dots m-2$ 行主对角元均为纯实数，无复数平方溢出且仅需单次实数倒数；第 $m-1$ 行（以及 $m=1, 2$ 场景）使用纯 **Smith 复数除法**（含极端指数预缩放与 IEEE 零/Inf/NaN 符号语义保护）。
3. **后向回代**：
   $$x_i = \frac{b'_i - du'_i x_{i+1} - dw'_i x_{i+2} - d4'_i x_{i+3} - d5'_i x_{i+4}}{d'_i}, \quad i = m-1, \dots, 0$$

### 支持数据类型

仅支持 `complex64`（`aclsparseComplex64`），不支持混合 dtype。

### 支持形状与布局

逻辑形状 `[m, batchCount]`，物理布局为行主序交错（Row-Major Interleaved），元素 `(i, b)` 位于 `i * batchCount + b`。不支持转置、非交错布局、分组独立尺寸、广播及多 RHS/每组。

## 算子实现

### 实现方案

#### Host 侧设计（`sparse/gpsv_interleaved_batch/arch35/cgpsv_interleaved_batch_host.cpp`）

1. **参数与安全校验**：
   - `aclsparseGetStream(handle, &stream)` 校验句柄非空（返回 `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`）及内部魔数签名（非法返回 `ACL_SPARSE_STATUS_INVALID_VALUE`），获取绑定 stream 且不做同步；
   - 校验 `algo`（`algo == 0` 合法，`1/2` 返回 `NOT_SUPPORTED`，其余返回 `INVALID_VALUE`）、`m >= 1`、`batchCount >= 1`；
   - 防溢出乘法校验 `m * batchCount * 8 <= PTRDIFF_MAX`、`workspaceBytes <= 1 TiB`，校验全部数据指针非空、地址跨度不回绕、`pBuffer` 128 字节对齐，以及 `x` 与 `ds..dw`、`pBuffer` 与 `ds..dw/x` 无重叠别名。
2. **工作区大小公式与 L2 有界槽位规划**：
   - `m == 1`：`pBufferSizeInBytes = 0`；
   - `m > 1`：每个活跃 SIMT 线程复用私有工作区列 `slot`（$0 \le \text{slot} < \text{wsBatch}$）：
     - 单行单 batch 需存 5 个 `aclsparseComplex64`（40 B）；目标预算 `B_target = 96 MiB`（`100,663,296 B`，低于参考 112 MiB 及 950PR 实测 128 MiB L2）；
     - `slotsByBudget = max(1, floor_mult32(B_target / (40 * m)))`；
     - `wsBatch = min(batchCount, 1024, slotsByBudget)`；
     - `segAligned = align_up(m * wsBatch, 16)`（128 字节对齐）；
     - `pBufferSizeInBytes = 5 * segAligned * 8` 字节。
   - 在超 500 MiB 专项（`m=4096, batchCount=4096`，物理 I/O = `768 MiB`）下，`wsBatch = 608`，工作区仅 **`95.0 MiB`（`99,614,720 B`）**，同时满足总峰值路线与 L2 工作区路线。
3. **分核与防伪共享 Tiling 策略**：
   - 读取 `aivCoreNum = GetAivCoreCount()`；
   - 为避免小批量或非 8 倍数批量（如 `batchCount=17`）在 64B 缓存行上产生跨核伪共享，当 `slotCap < 32` 或 `batchCount % 8 != 0` 时使用单 warp `blockThreads = 32`；当 `slotCap >= 32` 且 `batchCount % 8 == 0` 时，按 `8`（`<= aivCoreNum * 8`）或 `16`（`<= aivCoreNum * 16`）线程/核切分至多核并行，保证块边界严格对齐 64B/128B 缓存行。
4. **异步入队错误归因**：
   - 下发前 `aclrtGetLastError(ACL_RT_THREAD_LEVEL)` 清错，调用 `cgpsv_interleaved_batch_kernel_do` 入队，随后 `aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL)` 捕获入队期失败并返回 `ACL_SPARSE_STATUS_EXECUTION_FAILED`。

#### Kernel 侧设计（`sparse/gpsv_interleaved_batch/arch35/cgpsv_interleaved_batch_kernel.cpp`）

1. **三层 SIMT 分层结构**：`cgpsv_interleaved_batch_kernel_do` → `cgpsv_interleaved_batch_kernel<<<numBlocks, nullptr, stream>>>`（`KERNEL_TYPE_AIV_ONLY`）→ `CgpsvInterleavedBatchSimtLauncher::Process()` → `asc_vf_call<CgpsvSimtCompute>(dim3{tiling.blockThreads}, ...)`。
2. **专用快路径**：
   - `m == 1`：直接执行 `CgpsvSmithDiv(x[b], d[b])`，零 workspace 访问；
   - `m == 2`：单次复数 Givens + 2 行回代全寄存器完成，零 workspace 读写；
   - `m >= 3`：内部循环 `i = 2 .. m - 3` 全无分支展开，末尾 `m - 2` / `m - 1` 显式置零越界对角元。
3. **行紧凑工作区访存布局**：行 `row` 的 5 条上对角线按 `ws[(row * 5 + k) * wsBatch + slot]` 连续排布，同一 warp 内相邻 `slot` 100% 合并访存，且前向写出与后向回代均命中 L1/L2 连续预取流。
4. **编译选项**：`CMakeLists.txt` 对该 Kernel 源文件单独配置 `-fno-fast-math`，确保 IEEE-754 `NaN`/`Inf` 符号与 `-0.0` 语义严格生效，同时保留显式 `fmaf` 融合乘加。

## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Ascend 950PR | √ |
| Ascend 950DT | √ |

## 算子约束限制

1. 仅支持 `algo = 0`（QR/Givens）与 `complex64`（`aclsparseComplex64`）交错布局，不支持非交错、转置、广播或多 RHS。
2. 调用方须保证越界端点对角元置零、输入缓冲区容量合法以及良态非奇异（奇异与非有限输入按 IEEE-754 语义局部隔离在对应批次，不污染同批其它方程组）。
3. `m > 1` 时 `pBuffer` 须 128 字节对齐且不与输入/输出重叠。

# 可维可测分析

## 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度标准 | 官方 ATK 固定 200 + 随机 800（`cpu_npu`），对标独立 CPU `complex128` QR Golden；实/虚部分别满足 FLOAT32 混合容差（`atol=rtol=2^-13` 通过率 `>= 0.99`，最大有限误差 `<= max(1e-2, 32*ULP)`）；系数逐位只读、RHS 原地覆盖、特殊值/奇异批次隔离 | 任务书 §3.2、混合容差标准 |
| 性能标准 | 203 条冻结性能用例（含 `P-001/002/003`，`warmup >= 10, repeat >= 30`），逐例满足 `GPU solve Kernel 中位数 / NPU solve Kernel 中位数 >= 0.30` | 任务书 §3.3、CUDA 12.6.3 cuSPARSE 标杆 |
| 内存标准 | 全规模额外峰值 `<= max(16 MiB, 1.5 × GPU 额外峰值)`；超 500 MiB 专项（`4096×4096`，768 MiB I/O）满足总峰值 `<= 1.5 × GPU` 且工作区 `95.0 MiB <= min(112 MiB, 950PR 实测 L2)` | 任务书 §3.4 |
| UT/ST 覆盖 | 新增 `test/gpsv_interleaved_batch/arch35/cgpsv_interleaved_batch_test.cpp`（与现有 `Sgpsv` 共 65 项 GTest），覆盖 ABI、ACC-001~003、边界/极值、特殊值隔离、双 stream 并发与全量错误码 | `ops-sparse` 贡献规范 |

## 兼容性分析

新增独立复数接口 `aclsparseCgpsvInterleavedBatch` 与 `aclsparseCgpsvInterleavedBatch_bufferSizeExt`，复用既有公共类型 `aclsparseComplex`（类型别名 `aclsparseComplex64`），不改变任何已有接口签名或 `aclsparseSgpsvInterleavedBatch` 行为（56 项既有 `Sgpsv` 回归测试全量保持通过）。