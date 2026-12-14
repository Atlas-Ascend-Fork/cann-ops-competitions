# 需求背景（required）

## 需求来源

本设计文档对应 2026 年 12 月 CANN 社区任务「`aclsparseCgtsvInterleavedBatch` 算子开发（950）」。

- **社区任务页**：`https://www.hiascend.com/activities/task-center/details/b5a36659572745859a4bcdd5fd080a77`
- **任务书**：`aclsparseCgtsvInterleavedBatch_950_task_doc.md`
- **合入目标仓**：`cann/ops-sparse`（`https://gitcode.com/cann/ops-sparse`，对应实现 PR：`https://gitcode.com/cann/ops-sparse/pull/784`）
- **目标硬件**：Ascend 950PR / 950DT（`arch35` / `dav-3510`），功能、精度、性能与内存正式验收均在 Ascend 950PR 上执行
- **业界对标**：CUDA Toolkit 12.6.3 cuSPARSE `cusparseCgtsvInterleavedBatch_bufferSizeExt` / `cusparseCgtsvInterleavedBatch`
- **验收框架**：官方 ATK（`ATK 26.11.11`）

## 背景介绍

批量三对角线性方程组求解广泛存在于隐式时间推进（ADI / Crank-Nicolson）、偏微分方程离散、量子波包演化、频域信号处理与科学机器学习物理求解模块中。将 `batchCount` 个独立 $m \times m$ 复数三对角系统按行主序交错（row-major interleaved）布局 `[m, batchCount]` 存放时，同一行索引下相邻 batch 在内存中连续排布，可直接在昇腾 950 上实现连续突发访存与 64-lane SIMD 向量化并行，避免调用方在前后处理阶段引入额外转置开销。

每个独立系统求解 $A^{(k)} X^{(k)} = B^{(k)}$（$0 \le k < \text{batchCount}$），其中系数矩阵 $A^{(k)}$ 由下对角线 `dl`、主对角线 `d` 与上对角线 `du` 表示，输入右端项 `B` 存放于 `x`，求解完成后解向量 `X` 原地覆盖 `x`。算子按 `algo` 参数支持三种数值算法：`algo = 0`（Thomas 无选主元）、`algo = 1`（部分选主元 LU）、`algo = 2`（复数 Givens 旋转 QR）。

### 现状分析

| 组件 | 现状 | 本任务补齐内容 |
| --- | --- | --- |
| `cann/ops-sparse` 交错三对角算子 | `sparse/gtsv_interleaved_batch/arch35/` 仅提供 FP32 `aclsparseSgtsvInterleavedBatch`（仅支持 `algo = 0` Thomas） | 新增 `complex64` 版本 `aclsparseCgtsvInterleavedBatch` 与 `aclsparseCgtsvInterleavedBatch_bufferSizeExt`，完整支持 `algo = 0 / 1 / 2` 三种算法及昇腾 950 纯 64-lane RegBase SIMD 加速引擎 |
| 公共复数 ABI 与头文件 | `include/cann_ops_sparse.h` 已有 `aclsparseComplex { float x; float y; }` 供 `cgtsv2` 等接口使用 | 新增任务书要求的 `aclsparseComplex64 { float real; float imag; }`（8 字节，偏移 0 / 4，附编译期 `static_assert` / `_Static_assert`），并注册公开 C API、构建配置、中英文 API README 与 GTest 套件 |

### 算子功能分析

输入数组 `dl`、`d`、`du` 与输入/输出数组 `x` 均为物理连续的 `[m, batchCount]` 行主序交错二维布局，元素偏移为 `offset(row, batch) = row * batchCount + batch`。该问题天然具有两维并行结构：
- **Batch 维度**：`batchCount` 个系统彼此完全独立，适合按 64-lane RegBase SIMD 连续向量化并行；
- **行维度 `m`**：单个系统内前向消元与后向回代存在行间串行依赖；当 `m` 较大而 `batchCount` 中小时，仅靠 Batch 维无法打满 56 个 AIV 核，需要引入基于 Schur 补 / 分块 LU / 分块 Givens QR 的二维并行分块求解（并在大 `m` 时引入 2-Level 并行 Phase 2 约化）释放全核并发。

# 需求分析（required）

## 需求描述

在昇腾 950（Ascend 950PR / 950DT，`arch35` / `dav-3510`）上基于 Ascend C 实现 `aclsparseCgtsvInterleavedBatch_bufferSizeExt` 与 `aclsparseCgtsvInterleavedBatch`，语义与 cuSPARSE `cusparseCgtsvInterleavedBatch` 对齐，覆盖 `algo = 0 / 1 / 2` 三种算法，完成 Host 参数与安全校验、6 模式自适应 Tiling 与 Device 工作区规划、纯 64-lane RegBase SIMD 核函数与标量回退、完整 GTest/ATK 精度、203 例性能与内存/零泄漏验证。

## 需求拆解

| 维度 | 需求规格与约束 |
| --- | --- |
| 公共 C API 与 ABI | `include/cann_ops_sparse.h` 声明 `aclsparseComplex64 { float real; float imag; }`（`sizeof == 8`，`real@0`，`imag@4`）及 `_bufferSizeExt` / 求解两个 C 接口，严格复用 `handle` 绑定的 `aclrtStream` |
| 功能与契约 | 支持 `m >= 1`、`batchCount >= 1`、`algo ∈ {0, 1, 2}`；严禁静默替换算法；`dl / d / du` 求解前后逐位不变；`x` 原地覆盖；逻辑边界 `dl[0, k] = 0`、`du[m - 1, k] = 0` 不读取不修改；批间完全隔离 |
| 参数保护与异常 | Host 校验空 `handle`、非法 `algo`/`m`/`batchCount`、尺寸与地址跨度溢出、空数据指针、`x` 与 `dl/d/du` 别名重叠、非空 `workspace` 128 字节对齐及容量/重叠、空 `bufferSizeInBytes` 并返回规范 `aclsparseStatus_t` |
| 精度验收 | 官方 ATK 固定 200 例 + 现场生成随机 800 例（1,000 例，三算法全覆盖），以独立 CPU `complex128` Givens QR 为 Golden，双分量混合容差 `rtol = atol = 2^-13` 全部通过，含奇异/非有限与极端尺度 |
| 性能验收 | 冻结 203 例清单同 `algo` 逐例对标 CUDA 12.6.3 cuSPARSE，全部满足 `GPU Kernel / NPU Kernel >= 0.30x`（目标全面反超 GPU） |
| 内存与零泄漏 | 全规模 Device 工作区不超过 `min(112 MiB, 设备 L2 容量)`；`MEM-001`（>500 MiB I/O）满足任务书路线 2；提供 `msprof op L2Cache` 片上驻留实证；稳态循环严格 `0 B` 泄漏；`mssanitizer` `memcheck`/`racecheck` 零告警 |

# 详细设计（required）

## 算子分析

### 数学公式

对每个独立批次 $k \in \{0, 1, \dots, \text{batchCount} - 1\}$ 与行号 $i \in \{0, 1, \dots, m - 1\}$，求解复数三对角线性方程组：

```text
dl[i, k] * X[i - 1, k] + d[i, k] * X[i, k] + du[i, k] * X[i + 1, k] = B[i, k]
0 <= i < m, 0 <= k < batchCount；越界项为 0，dl[0, k] = 0，du[m - 1, k] = 0。
```

- 物理存储采用 row-major interleaved 布局：`offset(i, k) = static_cast<int64_t>(i) * batchCount + k`（64 位寻址防止大矩阵下 `int32` 溢出）。
- 当 `m == 1` 时，直接退化为单行复数除法 $X[0, k] = B[0, k] / d[0, k]$。
- 三种算法定义：
  - `algo = 0`（Thomas 无选主元）：标准追赶法（高阶二维分块采用 Schur 补界面约化，且在向量快路径中使用精确 `vsqrt` 检验严格对角占优；奇异或零主元按 IEEE-754 暴露 `Inf`/`NaN`，不静默切换算法）。
  - `algo = 1`（部分选主元 LU）：每步比较当前主元 $|d_i|$ 与下对角元 $|dl_{i+1}|$，必要时交换相邻行并引入第二上对角填入项 $w_i$，保证乘子 $|L_{i+1, i}| \le 1$；二维分块采用三路部分选主元块 LU + 约化窄带求解。
  - `algo = 2`（复数 Givens QR）：每步以复数 Givens 旋转消去下对角元，生成实非负对角元 $r_i$、上对角 $u_i$ 与第二上对角填入项 $w_i$；二维分块采用双复数 Givens 块 QR + 约化窄带求解。

### 支持数据类型

设备侧系数与右端项/解数组均为 `complex64`，公共结构体定义于 `include/cann_ops_sparse.h`：

```cpp
typedef struct aclsparseComplex64 {
    float real;
    float imag;
} aclsparseComplex64;
```

结构体大小 8 字节，`real` 偏移 0 字节、`imag` 偏移 4 字节，与 C++ `std::complex<float>`、PyTorch `torch.complex64` 及 cuSPARSE `cuComplex` 二进制布局完全一致，并在头文件中通过 `static_assert` / `_Static_assert` 强制校验。

### 接口原型与参数约束

```cpp
aclsparseStatus_t aclsparseCgtsvInterleavedBatch_bufferSizeExt(
    aclsparseHandle_t handle, int algo, int m,
    const aclsparseComplex64 *dl, const aclsparseComplex64 *d,
    const aclsparseComplex64 *du, const aclsparseComplex64 *x,
    int batchCount, size_t *bufferSizeInBytes)

aclsparseStatus_t aclsparseCgtsvInterleavedBatch(
    aclsparseHandle_t handle, int algo, int m,
    aclsparseComplex64 *dl, aclsparseComplex64 *d,
    aclsparseComplex64 *du, aclsparseComplex64 *x,
    int batchCount, void *workspace)
```

| 参数名 | 输入/输出 | 类型 | 内存位置 | 说明与约束 |
| --- | --- | --- | --- | --- |
| `handle` | 输入 | `aclsparseHandle_t` | Host | 有效库上下文句柄，携带执行 `aclrtStream`；为空返回 `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` |
| `algo` | 输入 | `int` | Host | `0` = Thomas，`1` = 部分选主元 LU，`2` = Givens QR；越界返回 `ACL_SPARSE_STATUS_INVALID_VALUE` |
| `m` | 输入 | `int` | Host | 单系统阶数，`m >= 1` |
| `dl` / `d` / `du` | 输入 | `(const) aclsparseComplex64*` | Device | 长度 `m * batchCount`；求解接口要求非空且保持逐位不变；`_bufferSizeExt` 不解引用，允许 `nullptr` |
| `x` | 输入/输出 | `(const) aclsparseComplex64*` | Device | 长度 `m * batchCount`；输入 `B` 原地覆盖为解 `X`，不得与 `dl/d/du` 别名重叠；`_bufferSizeExt` 不解引用 |
| `batchCount` | 输入 | `int` | Host | 批次数，`batchCount >= 1` |
| `bufferSizeInBytes` | 输出 | `size_t*` | Host | `_bufferSizeExt` 输出的 128 字节对齐 Device 工作区大小（可为 `0`），不可为 `nullptr` |
| `workspace` | 输入 | `void*` | Device | 外部 Device 全局内存工作区；非空时必须 128 字节对齐；查询值 `> 0` 时必须非空、容量足够且不与 `dl/d/du/x` 重叠；查询值为 `0` 时允许 `nullptr` |

### 支持形状

支持任意合法二维交错形状 `[m, batchCount]`（`m >= 1`、`batchCount >= 1` 且 `m * batchCount * 8` 不溢出 `size_t` / `ptrdiff_t`），覆盖极小阶（`m = 1, 2, 3`）、中小阶大批量（如 `m = 31..127, batchCount = 4096`）、大阶中小批量（如 `m = 511..4096, batchCount = 1..256`）、超大 I/O（如 `m = 4096, batchCount = 4096`，512 MiB）以及超长阶数（如 `m = 16384+`）。

## 算子实现

### 实现方案

代码按模块化结构组织于 `sparse/cgtsv_interleaved_batch/arch35/`，包含 Host 校验调度与 4 个独立 Ascend C Kernel 编译单元（将大核函数解耦为独立 TU 以消除寄存器互扰并满足 CodeCheck 全部复杂度与文件行数门禁）：

- `cgtsv_interleaved_batch_host.cpp`：公开 C API、参数/溢出/别名/对齐校验、6 模式解析 Tiling 与 Device 工作区规划、异步 Kernel 下发。
- `cgtsv_interleaved_batch_tiling_data.h` / `cgtsv_interleaved_batch_kernel.h`：Host/Device 共享 Tiling 结构体与常量定义（240 KB 纯 SIMD UB 池、208 KB SIMT 静态 UB 池、128 B 对齐、模式/算法枚举）。
- `cgtsv_interleaved_batch_math.h` / `cgtsv_interleaved_batch_scalar_fb.h`：高精度复数运算（Smith 除法、`fmaf`、严格 IEEE `Inf`/`NaN` `hypot` 语义、无舍入精确 `2^k` 预缩放逐 lane 标量回退）。
- `cgtsv_interleaved_batch_simd_common.h`：64-lane RegBase SIMD 公共加载/存储/复数算术与同步原语。
- `cgtsv_interleaved_batch_simd_kernel.cpp`：Mode 4（全 UB 批量路径、投机零交换 LU 快路径、流式双缓冲与连续 128-lane 双 Tile 交错 Thomas）。
- `cgtsv_interleaved_batch_simd_m2_thomas_kernel.cpp`：Mode 5 `algo = 0`（Schur 补约化二维并行 Thomas）。
- `cgtsv_interleaved_batch_simd_m2_luqr_kernel.cpp`：Mode 5 `algo = 1 / 2`（三路部分选主元块 LU / 双 Givens 块 QR + 1-Level 与 2-Level 并行 Phase 2）。
- `cgtsv_interleaved_batch_kernel.cpp`：Mode 0（`m == 1`）、Mode 1（UB 常驻批量）、Mode 2（SIMT 二维并行块兜底）、Mode 3（超大 `m` 有界 GM 兜底）及统一分派入口 `cgtsv_interleaved_batch_kernel_do`。

#### Host 侧设计

1. **严格校验与状态码映射**：
   - `ValidateCommonParams` / `ValidateDataPtrs` / `ValidateCgtsvParams` 依次校验：`handle != nullptr`（否则 `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`）、`algo ∈ [0, 2]`、`m >= 1`、`batchCount >= 1`、`aclsparseGetStream(handle, &stream)`、`CheckedMulSize` 防 `m * batchCount * 8` 溢出、`IsAddressSpanRepresentable` 校验地址跨度、`RangesOverlap` 禁止 `x` 与 `dl/d/du` 及 `workspace` 与输入/输出别名重叠、非空 `workspace` 严格满足 `% 128 == 0`；失败返回 `ACL_SPARSE_STATUS_INVALID_VALUE`。
   - 硬件能力查询（`GetAivCoreCount() == 0`）失败返回 `ACL_SPARSE_STATUS_INTERNAL_ERROR`；资源/工作区规划溢出返回 `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`；下发前清空线程残留错误并在 `kernel_do` 后以 `aclrtPeekAtLastError` 检查入队结果，失败返回 `ACL_SPARSE_STATUS_EXECUTION_FAILED`。
2. **分核策略**：
   - 运行时动态查询物理 AIV 核数（`GetAivCoreCount()`，950PR 为 56 核）与 UB 容量（`GetUbSize()`，256 KB/核），遵循满核并行优先原则：
     - **Mode 5（二维分块）**：`P_b = ceil(batchCount / 64)`，在每组可用核预算 `min(aivCores / P_b, 56)` 内解析搜索最优块数 `P_m`（及大 `m` 时的二级超块数 `P_{m2}`，或专用 Phase 2 核 `dedP2`），总核数 `numBlocks = P_b * (P_m + dedP2)`。
     - **Mode 4（SIMD 批量）**：按 64-lane Tile 划分 `totalTiles = ceil(batchCount / 64)`，`numBlocks = min(aivCores, totalTiles)`；当 `algo = 0`、`m > 64` 且 `totalTiles > numBlocks` 时，将 `dualSlots = min(numBlocks, totalTiles - numBlocks)` 个核配对为连续 128-lane 双 Tile 交错执行。
     - **Mode 0 / 1 / 2 / 3**：按 `aivCores` 与有效批块/槽位数均衡切分，确保零空转核且无越界访问。
3. **数据分块、内存优化与 6 模式 Tiling 规划（`PlanTilingAndWorkspace`）**：
   - 优先级顺序：`Mode 0 → Mode 5 → Mode 4 → Mode 2 → Mode 1 → Mode 3`，所有模式均严格在单 Kernel 内完成，所需工作区全部为 128 字节对齐的外部 Device 全局内存（Global Memory）缓冲区：

| 模式 | 触发条件 | 核心定位与 UB 策略 | Device 工作区公式（128 B 对齐） |
| --- | --- | --- | --- |
| **Mode 0** | `m == 1` | 单趟复数 Smith 除法 | `0 B` |
| **Mode 5** | `65 <= m <= 6144` 且 `batchCount <= 256`（240 KB 纯 SIMD UB 池满足） | 主加速路径：64-lane RegBase SIMD 二维并行块求解（`algo=2` 在 `m >= 511`、`algo=1` 在 `m >= 1200` 启用 `P_{m2}` 2-Level 并行 P2） | `algo=0`: `align128(P_b * (24 * P_m + 1) * 256 B)`（≤ 0.35 MiB）<br>`algo=1/2`: `align128(P_b * (26 * (P_m + P_{m2}) + 1) * 256 B)`（≤ 0.42 MiB） |
| **Mode 4** | `2 <= m <= 64`（全批）或 `65 <= m <= 132`（未进 Mode 5） | 64-lane RegBase SIMD 批量路径（`m <= 64` 全 UB 预取 + 投机零交换 LU；`m > 64` 流式 ping-pong 或 128-lane 双 Tile Thomas） | `algo=0 && m>64 && totalTiles>blocks`: `align128(dualSlots * m * 1024 B)`（如 P-003 仅 `0.9922 MiB`）<br>其余情形：`0 B` |
| **Mode 2** | UB 不满足 Mode 5 时的 `m >= 133, batchCount <= 256` | SIMT 二维并行块单 Kernel 回退 | `align128(P_m * batchCount * (algo == 0 ? 64 : 96))` |
| **Mode 1** | 单系统消元态可常驻 208 KB UB | UB 常驻批量求解（覆盖 `MEM-001` `m=4096, B=4096` 全三算法） | `0 B` |
| **Mode 3** | 单系统超过 UB 容量（如 `m = 16384+`） | 有界并发槽（`gmSlots <= 256`）GM 回退 | `align128(gmSlots * m * (algo == 0 ? 16 : 24))` |

#### Kernel 侧设计

所有 Kernel 遵循 `Init → Process（CopyIn → Compute → CopyOut）` 流水架构，并针对昇腾 950（DaVinci v5 / `dav-3510`）微架构深度定制：

1. **纯 64-lane RegBase SIMD 引擎（Mode 5 / Mode 4）**：
   - 将交错布局的 64 个复数（512 B）拆分为实部 64×FP32（256 B）与虚部 64×FP32（256 B）两路 SoA 向量，完全规避 SIMT 标量/DCache 冲突，释放全宽 Vector 吞吐。
   - 采用 `DivAlgo::PRECISION_1ULP_FTZ_TRUE` / `SqrtAlgo::PRECISION_1ULP_FTZ_TRUE` 直接发射单指令硬件 `vdiv`/`vsqrt`；在 QR 路径中双路并行调度独立 `vsqrt + vdiv`；在 MTE2/V 与 V/MTE3 间全面使用 ping-pong 双缓冲掩盖访存延迟；在 UB 写读边界精确插入 `Reg::LocalMemBar<VEC_STORE, VEC_LOAD>()` 消除 DaVinci v5 解耦写读冒险。
2. **Mode 5 二维并行块求解与 2-Level 并行 Phase 2**：
   - 单 Kernel 内通过 `AscendC::SyncAll<true>()` 完成三阶段融合（Phase 1 各块并行局部分解与缩减 → Phase 2 界面约化系统求解 → Phase 3 各块并行局部回代），界面工作区仅 0.29–0.42 MiB，全部驻留片上 L2 缓存。
   - **2-Level 并行 Phase 2**：针对大阶数（`algo = 2, m >= 511`；`algo = 1, m >= 1200`）单核 Phase 2 串行瓶颈，引入 4 次 `SyncAll` 协议将 `P_m` 个块聚合成 `P_{m2} ≈ sqrt(P_m)` 个超块并行约化（`P2a` 并行超块约化 → `P2b` 顶层窄带求解 → `P2c` 并行超块回代，配合 ping-pong MTE2 双缓冲），将界面复杂度从 $O(P_m)$ 降至 $O(\sqrt{P_m})$ 并释放全部 56 个 AIV 核并发。
3. **Mode 4 投机零交换 LU 与连续 128-lane 双 Tile 交错 Thomas**：
   - **投机零交换部分选主元 LU（`m <= 64, algo = 1`）**：全 UB 零工作区路径先逐行精确检验 `|diag|^2 >= |dl|^2` 执行无交换快路径（省去 `w2`、交换标记与每行向量选通），一旦任意 lane 触发行交换即从只读系数重载并无缝切换至完整选主元 LU，数值与算法 100% 等价。
   - **连续 128-lane 双 Tile 交错 Thomas（`m > 64, algo = 0` 大批量）**：合并连续两 Tile 为 1024 B/行突发搬运，锁步交错发射双 Tile `vdiv` 与 FMA 掩盖除法流水延迟。
4. **数值安全与逐 lane 精确 IEEE 标量回退**：
   - 向量路径对安全数值域、零/次正规分母及 `algo = 0` 严格对角占优条件进行精确位掩码检测；任一 lane 越界或非有限时自动转入逐 lane 标量 UB 回退，仅重算触发回退的 lane，不污染其他正常批次。
   - 标量回退内置**无舍入精确 2 的幂次（`2^k`）系统预缩放**、Smith 复数除法（含零除保护与预缩放）及严格符合 IEEE-754 `hypot` 的 `Inf`/`NaN` 模长比较，完整覆盖 `2^124` 近上溢与 `2^-130` 次正规数输入。

## 支持硬件

| 支持的芯片版本 | 涉及勾选 | 说明 |
| --- | --- | --- |
| Ascend 950PR&950DT 系列产品 | √ | `arch35` / `dav-3510`，全部 6 模式与三算法支持 |
| Atlas A3 系列产品 | 不支持 | 本社区任务仅面向 Ascend 950（`arch35`） |
| Atlas A2 系列产品 | 不支持 | 本社区任务仅面向 Ascend 950（`arch35`） |

## 算子约束限制

- `m >= 1`、`batchCount >= 1`、`algo ∈ {0, 1, 2}`；非法 `algo` 返回 `ACL_SPARSE_STATUS_INVALID_VALUE`，不静默替换算法。
- `dl[0, k] = 0`（`dl[k]`）与 `du[m - 1, k] = 0`（`du[(m - 1) * batchCount + k]`），$0 \le k < \text{batchCount}$；实现不读取也不修改逻辑 0 边界。
- 求解接口中 `dl / d / du / x` 均不可为 `nullptr`，`dl / d / du` 保持逐位不变，`x` 原地覆盖且不得与 `dl / d / du` 重叠。
- 传入求解接口的任意非空 `workspace` 必须满足 128 字节对齐；查询结果 `> 0` 时必须非空且不与 `dl / d / du / x` 重叠；查询结果为 `0` 时允许 `nullptr`。
- 接口保持异步执行语义，调用方须在 `aclrtSynchronizeStream` 后再读取 `x` 或释放/复用缓冲区；并发流须使用独立 `workspace`。
- `algo = 0`（Thomas）无选主元，仅保证严格对角占优或良态系统数值稳定；奇异或零主元场景该 batch 按 IEEE-754 暴露 `Inf`/`NaN`，请按需选用 `algo = 1`（LU）或 `algo = 2`（QR）。

# 可维可测分析

## 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度标准 | 固定 200 + 现场生成随机 800 共 1,000 例（覆盖 `algo = 0 / 1 / 2`、普通/特殊/非法参数），与独立 CPU `complex128` Givens QR Golden 比对，双分量混合容差 `rtol = atol = 2^-13`、`match_rate >= 0.99`、后向误差 `< 1e-4`、`dl/d/du` 逐位不变，100% PASS | 任务书 §3.2 & 官方 ATK |
| 性能标准 | 冻结 203 例性能清单逐例同 `algo` 对比 CUDA 12.6.3 cuSPARSE 求解 Kernel 中位耗时（`warmup >= 10, repeat >= 30`），全部满足 `GPU Kernel / NPU Kernel >= 0.30x` | 任务书 §3.3 & 官方性能基线 |
| 内存标准 | 全规模 Device 工作区 `<= min(112 MiB, 设备实测 L2 容量)`；`MEM-001`（>500 MiB I/O）满足路线 2 且提供 `msprof op L2Cache` 片上命中实证；稳态循环严格 `0 B` 泄漏；`mssanitizer` 零错误零竞争 | 任务书 §3.4 |

## 兼容性分析

新增 `complex64` 批量交错三对角接口 `aclsparseCgtsvInterleavedBatch` 与 `aclsparseCgtsvInterleavedBatch_bufferSizeExt` 以及公共类型 `aclsparseComplex64`，不修改 `cann/ops-sparse` 中已有 `aclsparseSgtsvInterleavedBatch`、`aclsparseCgtsv2` 等任何既有接口的 ABI、头文件符号或运行时行为，完全向后兼容。

## 真机自验结果摘要（Ascend 950PR）

已在 `Ascend950PR_9579`（56 AIV 核、256 KB UB、实测 `L2 = 128.00 MiB`、CANN `9.2.0`、驱动 `26.2.rc1`、`ATK 26.11.11`）完成全量自验（对应实现 PR：`https://gitcode.com/cann/ops-sparse/pull/784`，核心提交 `3e992fdb6a6a17432fe76c00e3dc8dc5f92ecc7f` + 文档同步提交 `65e9383b44e750db5f3147310d9c245ad15b29da`）：

- **编译、静态检查与单测**：编译 **0 警告**；CodeCheck 全部门禁 **0 缺陷**；C++ GTest **38 / 38 PASS**（含 ABI、非法参数/溢出/别名、逐位保护、零主元三算法区分、`2^124` / `2^-130` 极端缩放、边界 NaN 忽略、批次隔离、2-Level Mode 5 与异步重复调用）；双语 README 内嵌 RAII C++ 调用示例在 950PR 真机 `-Wall -Wextra -Werror` 0 警告编译运行且与预期输出逐字符一致。
- **内存安全与竞争**：`mssanitizer --tool memcheck` 与 `--tool racecheck` 覆盖全部 4 个 Kernel 与三算法，均 **`No error detected`**。
- **官方 ATK 精度（1,000 / 1,000 PASS）**：固定 200 例 **200 / 200 PASS**（`ordinary 160 / special 32 / invalid 8`）；现场随机 800 例（seed `1971607086`）**800 / 800 PASS**（`ordinary 640 / special 128 / invalid 32`）；极端复数除法专项（`1e-19 / 1e-20`、`1e30 / 1e10`）**9 / 9 PASS**。
- **全量 203 例性能（203 / 203 PASS，全部 >= 3.20x GPU）**：总体 `min = 3.199x`、`p10 = 4.247x`、`median = 15.445x`、`geomean = 14.976x`、`max = 115.247x`（`algo=0` geomean `18.068x`、`algo=1` geomean `11.447x`、`algo=2` geomean `16.259x`）。代表用例（模块化终态抽检）：`P-001 (1024, 128, a1)` **`17.959 us`（`24.475x` GPU）**、`P-002 (4093, 64, a2)` **`26.805 us`（`94.727x` GPU）**、`P-003 (127, 4096, a0)` **`14.346 us`（`6.221x` GPU）**、`Peak (4096, 32, a0)` **`22.975 us`（`114.748x` GPU）**。
- **内存、L2 命中与零泄漏**：203 例最大工作区 **`0.9922 MiB`**（`algo=1/2` 仅 `0.4001 MiB <= 0.31%` L2，远低于 112 MiB 上限）；`MEM-001`（512 MiB I/O）全三算法工作区 **`0 B`**，额外设备峰值 `3.95 MiB << 16 MiB`；`msprof op L2Cache` 写命中率 `94.79%–97.74%`（0 写缺失，P-001 P2 读命中 **`98.25%`**）；200 轮稳态循环设备 HBM 严格 **`0 B` 泄漏**。
