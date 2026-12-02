# 需求背景（required）

## 需求来源

本设计文档对应昇腾 CANN 社区任务 **“11月社区任务-aclblasChpr2算子开发（A2/A3）”**，目标是在 `cann/ops-blas` 开源仓工程框架中，面向 Atlas A2（Ascend 910B3/910B4）与 Atlas A3（Ascend 910_93）硬件架构（`arch22` / `DAV_2201`），采用 Ascend C 语言与句柄式 Kernel 直调模式开发并优化单精度复数（`complex64`）Hermitian 压缩存储秩-2 更新算子 `aclblasChpr2`，对标 cuBLAS `cublasChpr2` 及 Netlib BLAS `chpr2` 语义，在满足精度、功能、内存安全与高性能验收标准后合入 `ops-blas` 主干仓。

- 算子实现目标目录：`ops-blas/blas/spr2/arch22/`
- 测试代码目标目录：`ops-blas/test/spr2/chpr2/arch22/`
- 公共接口声明：`ops-blas/include/cann_ops_blas.h`（已声明 `aclblasChpr2`，本任务直接复用，不新增平行 API）

## 背景介绍

### aclblasChpr2 算子概述

`aclblasChpr2` 是 Level-2 BLAS 中针对 **Hermitian 复数矩阵压缩存储（Packed Storage）** 的秩-2 更新算子，广泛用于复数特征值分解（Householder 三对角化 / Lanczos）、复数 Cholesky/LDL^H 分解更新、雷达信号处理与量子化学计算等场景。

与常规二维矩阵秩-2 更新（`cher2`）相比，`chpr2` 将 $n \times n$ Hermitian 矩阵仅按列主序无间隙存储其上三角或下三角（共 $n(n+1)/2$ 个复数元素，无 `lda` 参数），显存占用减半；但也带来**非规则列长度、非 32 字节对齐列首地址（尤其 `LOWER` 模式）、跨核 L2 缓存行伪共享以及高带宽访存瓶颈**等工程挑战。

### 主干现状分析与本次升级目标

当前 `ops-blas` 主干已包含一份基础 `arch22` 实现，但与本次社区任务书存在以下关键差距，需在本次实现中系统性修复与重构：

1. **参数校验顺序与错误码不符任务书 §2.4 / §2.5**：主干实现在 `n == 0` 时过早返回 `ACLBLAS_STATUS_SUCCESS`，未校验非法 `uplo`、`incx/incy`（含 `0` / `INT_MIN`）与空 `alpha`；且非法 `uplo` 返回了 `ACLBLAS_STATUS_INVALID_VALUE` 而非规定的 `ACLBLAS_STATUS_INVALID_ENUM`。
2. **缺少 Device 侧 `alpha` 指针模式支持**：主干直接对 `alpha` 做 Host 解引用，未按任务书 §2.5 同时支持 Host 与 Device 标量指针及纯异步执行语义。
3. **Kernel 性能与访存存在明显瓶颈**：
   - 缺少极小矩阵（`n <= 12`）单核低延迟专用路径，每次启动均重建 2112 元素索引表，导致 `n = 1..32` 延迟敏感区无法达标；
   - 原实现逐列串行 `DataCopyPad` + 多次 `Gather` + 对角线 GM 标量回读（`apGm_.GetValue`）+ `Muls`/`Axpy`/`Add` 额外临时 UB 缓冲，未做列分批双缓冲 Ping-Pong 重叠、未做 `SetMaskCount()` 4-Pass `Axpy` 与 V-pipe 掩码对角虚部清零，且循环条带分核易导致相邻列跨核 L2 缓存行伪共享；
   - 非单位步长（含负步长与大步长 `incx/incy` 达 `127`）退化为标量循环，搬运效率低。
4. **测试工程与任务书自验契约不齐**：缺少 `RANDOM_GAUSS_0_1` 与 `RANDOM_DIAG_IMAG` 填充支持、缺少 1200 条官方用例接入（1000 精度 + 200 `TC_PF` 性能）以及 `[PERF]` 事件计时与 `msprof op` 采集流程。

---

# 需求分析（required）

## 需求描述

在昇腾 Atlas A2/A3（`arch22` / `DAV_2201`，CANN 9.1.0+）硬件上，使用 Ascend C 编程语言实现高性能 `aclblasChpr2` 算子及其完整测试工程，计算：

$$A \leftarrow \alpha x y^H + \bar{\alpha} y x^H + A$$

其中 $A$ 为 $n \times n$ 单精度复数（`complex64`，实部与虚部均为 `float32`）Hermitian 矩阵，以列主序压缩格式原地存放于 `AP`（长度 $n(n+1)/2$），$\alpha$ 为单精度复数标量，$x, y$ 为逻辑长度 $n$ 的单精度复数向量（支持任意非零正/负步长 `incx`、`incy`）。

## 需求拆解

1. **接口与参数语义完全对齐任务书**：
   - 函数签名与 `include/cann_ops_blas.h` 一致：
     ```cpp
     aclblasStatus_t aclblasChpr2(
         aclblasHandle_t handle,
         aclblasFillMode_t uplo,
         int n,
         const aclblasComplex* alpha,
         const aclblasComplex* x, int incx,
         const aclblasComplex* y, int incy,
         aclblasComplex* AP);
     ```
   - 严格按任务书 §2.5 校验顺序检查参数并返回对应状态码；支持 Host 与 Device 两种 `alpha` 指针位置且保持接口异步执行。
   - 非 quick return 时忽略对角元素输入虚部，计算后强制将对角元素虚部置 `0.0f`；`n = 0` 或合法 `alpha = (0, 0)` 时不修改 `AP`。
   - 支持任意 `n >= 0`（含 `n > 4096` 分块回退）及任意非零且非 `INT_MIN` 的正/负步长 `incx/incy`，支持 `size_t` 字节跨度溢出保护。
2. **精度完全达标**：
   - 实部、虚部分别按 FLOAT32 混合容差标准（`atol = rtol = 2^-13 ≈ 1.2207e-4`，`matched_ratio >= 0.99`，`max_abs_error <= max(1e-2, 32 * ULP)`）通过全部 1000 条官方精度用例 + 边界/Device `alpha`/大尺寸单测；
   - `Inf` 非有限输入输出与 cuBLAS `cublasChpr2` 保持一致（`0.0f * Inf = NaN`，对角虚部置 `0.0f`）。
3. **性能全面达标**：
   - 在 Atlas 800T A2（910B3）上，200 条 `TC_PF_*` 性能用例（涵盖 `n = 1..4096`、`UPPER/LOWER`、大步长与负步长）经 `msprof op` 采集（warmup 5 次 + 有效采样 10 次算术平均）的 NPU kernel `Task Duration` 均满足 `gpu_ms / npu_ms >= 0.8`（即 `npu_ms <= 1.25 * gpu_ms`），不引入额外 GM workspace。
4. **内存安全与代码规范**：
   - 零越界读写、零泄漏，通过 `mssanitizer --tool=memcheck --leak-check=yes` 与 canary 哨兵校验；
   - 严格遵守 `ops-blas` 仓代码结构（`blas/spr2/arch22/` 仅保留 4 个核心文件）、`.clang-format` 与 OAT 开源协议规范。

---

# 详细设计（required）

## 算子分析

### 数学公式

对 $0 \le i, j < n$：

$$A_{ij} \leftarrow A_{ij} + \alpha x_i \overline{y_j} + \overline{\alpha} y_i \overline{x_j}$$

令每列 $j$ 的复数标量系数：

$$t_1 = \alpha \overline{y_j} = (\alpha_r y_{j,r} + \alpha_i y_{j,i}) + i(\alpha_i y_{j,r} - \alpha_r y_{j,i})$$

$$t_2 = \overline{\alpha} \overline{x_j} = \overline{\alpha x_j} = (\alpha_r x_{j,r} - \alpha_i x_{j,i}) + i(-\alpha_r x_{j,i} - \alpha_i x_{j,r})$$

记交错存储的复数向量 $x_i = (x_{i,r}, x_{i,i})$ 及其 $90^\circ$ 旋转伴随向量 $\tilde{x}_i = i \cdot x_i = (-x_{i,i}, x_{i,r})$，同理 $\tilde{y}_i = (-y_{i,i}, y_{i,r})$。则在实虚交错 FP32 视图下，单列复数秩-2 更新完全等价于 **4 条原地 FP32 `Axpy`（FMA）向量指令**：

$$A_{\cdot, j} \leftarrow A_{\cdot, j} + t_{1,r} \cdot x + t_{1,i} \cdot \tilde{x} + t_{2,r} \cdot y + t_{2,i} \cdot \tilde{y}$$

并对对角线元素 $A_{jj}$ 强制执行 $\text{Im}(A_{jj}) \leftarrow 0.0\text{f}$。由于实部计算通道与虚部计算通道在 4 次 `Axpy` 中完全独立，对角元素输入虚部（即便为 `NaN` 或非零脏值）不会污染对角实部。

当 $x_j = (0, 0)$ 且 $y_j = (0, 0)$ 时，按 Netlib `chpr2.f` 语义跳过该列累加更新，仅将对角元素虚部置 `0.0f`。

### 压缩存储布局与步长映射

- **UPPER（`ACLBLAS_UPPER = 121`）**：列 $j$ 包含行 $i \in [0, j]$，长度 $L_j = j + 1$，起始复数下标 $\text{base}_U(j) = \frac{j(j+1)}{2}$，对角元素位于列尾（列内偏移 $j$）。
- **LOWER（`ACLBLAS_LOWER = 122`）**：列 $j$ 包含行 $i \in [j, n-1]$，长度 $L_j = n - j$，起始复数下标 $\text{base}_L(j) = \frac{j(2n - j + 1)}{2}$，对角元素位于列首（列内偏移 $0$）。
- **向量步长映射**（64 位整型防溢出）：
  $$\text{phys}(k) = \begin{cases} k \cdot \text{inc}, & \text{inc} > 0 \\ (n - 1 - k) \cdot (-\text{inc}), & \text{inc} < 0 \end{cases}$$

### 支持数据类型与参数规格

| 参数名 | 输入/输出/属性 | 数据类型 | 内存位置 | 合法取值范围 | 异常行为 |
| --- | --- | --- | --- | --- | --- |
| `handle` | 输入 | `aclblasHandle_t` | Host | 有效非空句柄 | `nullptr` 返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| `uplo` | 属性 | `aclblasFillMode_t` | Host | `{ACLBLAS_UPPER, ACLBLAS_LOWER}` | 其余取值返回 `ACLBLAS_STATUS_INVALID_ENUM` |
| `n` | 属性 | `int` | Host | $n \ge 0$ | $n < 0$ 返回 `ACLBLAS_STATUS_INVALID_VALUE`；$n = 0$ 为合法 quick return |
| `alpha` | 输入 | `const aclblasComplex*` | Host / Device | 非空指针，实虚各 FP32 | `nullptr` 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| `x` | 输入 | `const aclblasComplex*` | Device | $n > 0$ 非空，物理长度 $\ge 1+(n-1)|\text{incx}|$ | $n > 0$ 为 `nullptr` 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| `incx` | 属性 | `int` | Host | 非零且 $\ne \text{INT\_MIN}$ | `0` 或 `INT_MIN` 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| `y` | 输入 | `const aclblasComplex*` | Device | $n > 0$ 非空，物理长度 $\ge 1+(n-1)|\text{incy}|$ | $n > 0$ 为 `nullptr` 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| `incy` | 属性 | `int` | Host | 非零且 $\ne \text{INT\_MIN}$ | `0` 或 `INT_MIN` 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| `AP` | 输入/输出（原地） | `aclblasComplex*` | Device | $n > 0$ 非空，长度 $\ge n(n+1)/2$ | $n > 0$ 为 `nullptr` 返回 `ACLBLAS_STATUS_INVALID_VALUE` |

### 严格参数校验顺序

```text
1. handle == nullptr                 -> ACLBLAS_STATUS_HANDLE_IS_NULLPTR
2. n < 0                             -> ACLBLAS_STATUS_INVALID_VALUE
3. alpha == nullptr                  -> ACLBLAS_STATUS_INVALID_VALUE
4. uplo not in {UPPER, LOWER}        -> ACLBLAS_STATUS_INVALID_ENUM
5. incx/incy in {0, INT_MIN}         -> ACLBLAS_STATUS_INVALID_VALUE
6. n == 0                            -> ACLBLAS_STATUS_SUCCESS (quick return, 不引用 x/y/AP, 不启动 kernel)
7. x/y/AP == nullptr                 -> ACLBLAS_STATUS_INVALID_VALUE
8. CheckPtrLocation(alpha):
   - Host && alpha == (0, 0)         -> ACLBLAS_STATUS_SUCCESS (quick return, 不访问 x/y/AP, 不启动 kernel)
   - Device                          -> 不做流同步，透传 alpha GM 指针至 kernel 入口异步判零
9. lenX/lenY/lenAP 字节跨度溢出校验   -> 超过 size_t 上限返回 ACLBLAS_STATUS_INVALID_VALUE
10. Tiling 决策与 Kernel 发射        -> 捕获 aclrtGetLastError，失败返回 ACLBLAS_STATUS_EXECUTION_FAILED
```

---

## 算子实现

### 实现方案

#### 3.2.1 Host 侧设计（`chpr2_host.cpp`、`chpr2_tiling_data.h`）

1. **AIV 核数查询缓存**：通过 `PlatformAscendCManager::GetInstance()->GetCoreNumAiv()` 动态获取设备物理 AIV 核数（如 910B3 为 40 核，Atlas A3 为 40/48 核，绝不硬编码），仅在首次成功获取后进程内静态缓存，消除高频小算子发射约 400ns 的 Host 查询开销。
2. **Host / Device 双指针模式异步支持**：调用仓内公共工具 `CheckPtrLocation(alpha, &alphaIsDevice)`：
   - Host 指针：直接解引用，若 `alpha == (0, 0)` 立即 quick return；否则写入 `Chpr2TilingData` 传值下发，零额外 GM 访问。
   - Device 指针：不调用 `aclrtSynchronizeStream`，将 `alpha` 设备地址和 `alphaIsDevice = 1` 直接下发至 Kernel，由 Kernel 入口通过 `DataCopyPad` 异步读取并判定 `(0, 0)` 快速退出，保证纯异步流语义。
3. **四路执行路径选择（`kernelPath`）**：
   - `CHPR2_PATH_TINY`（`n <= 12`）：单核启动（`numBlocks = 1`），一次连续搬入 `AP` 并在 UB 内直接完成更新，消除多核分发与向量流水线启动开销，面向 `n = 1..12` 极低延迟区。
   - `CHPR2_PATH_RESIDENT_UPPER`（`12 < n <= 2560 && uplo == ACLBLAS_UPPER`）：常驻向量 + 单位步长 `mergePack` 合并搬运 + 2-Slot Ping-Pong 双缓冲 Slab + `SetMaskCount()` 4-Pass `Axpy` + V-pipe 掩码 `Duplicate` 对角虚部清零特化核函数。
   - `CHPR2_PATH_RESIDENT_LOWER`（`12 < n <= 2560 && uplo == ACLBLAS_LOWER`）：常驻向量 + 单位步长 `mergePack` + 2-Slot Ping-Pong 双缓冲 + 硬件 `DataCopyPad` `leftPadding` 零位移对齐 Slab 特化核函数。
   - `CHPR2_PATH_TILED`（`n > 2560`）：2048 行分块双缓冲核函数（含核内 512 列标量缓存 `xSeg/ySeg` 预加载、硬件 `leftPadding` 下三角对齐与 2-Slot Ping-Pong），既彻底解决 `n = 2561..4096` 常驻向量占满 UB 导致的单列 Slab 拥塞，也支持任意更大 `n` 在 188 KiB UB 预算内高效运行。
4. **小尺寸节核策略（Core Thrift）**：
   - `Tiny` 路径固定使用 `1` 核；
   - 其余路径取 `numBlocks = max(1, min(n, min(aivCoreNum, ceil(n / 8))))`（如 `n = 16 -> 2 核`、`n = 22 -> 3 核`、`n = 32 -> 4 核`、`n = 64 -> 8 核`、`n = 128 -> 16 核`、`n = 248 -> 31 核`、`n >= 320 -> 满核`），避免中小矩阵唤醒满核放大核启动开销，同时让 `n = 16, 22` 跳过标量循环进入单 Slab 向量快路。
5. **发射状态检查**：发射前清空线程级残留错误 `(void)aclrtGetLastError(ACL_RT_THREAD_LEVEL)`，发射后检查返回值，失败时返回 `ACLBLAS_STATUS_EXECUTION_FAILED`，杜绝静默假成功。

#### 3.2.2 Kernel 侧设计（`chpr2_kernel.cpp`）

##### 1. 核间加权连续切分与最近 32B 对齐防伪共享

每核通过闭式前缀权重的二分查找（`CoreColBoundary<UPPER>`）独立计算所属连续列区间 `[segStart, segEnd)`：

$$W(j) = \text{PackedColBase}(j, n) + C_{\text{col}} \cdot j, \quad C_{\text{col}} = 128$$

- 由于每 Slab 最多批处理 64 列且仅需 3 次 `PipeBarrier<PIPE_V>`，单列固定摊销开销极低，取 $C_{\text{col}} = 128$ 可将带宽敏感区（`n = 1024..4096`）最重核与平均元素量比值压至 `1.11× ~ 1.40×`（40 核下 `n = 2209` 仅 `1.15×`，`n = 4096` 仅 `1.11×`）；
- 对每个内部核边界 `lo` 向**最近**的 32 字节对齐列首 `PackedColBase(j, n) % 4 == 0` 吸附（比较 `lo - dn <= up - lo`，在固定有序对齐点集上可严格证明单调无重叠、无空洞），相比单向向上取整将量化不均减半，同时确保相邻核永不共享 `AP` 的同一 32B L2 Cache Sector，杜绝跨核伪共享与 RMW 竞争。

##### 2. 向量加载与伴随旋转向量构造（单位步长 `mergePack` 合并搬运）

每个核仅加载其负责列区间实际访问的最小向量切片：
- `UPPER`：`vecBase = 0, vecLen = segEnd`（前端短列核无需加载尾部无用向量）；
- `LOWER`：`vecBase = segStart, vecLen = n - segStart`（后端短列核无需加载头部无用向量）。

按步长 `inc` 自动走最优硬件搬运路径（临时缓冲复用空闲的 `slabSlot[1]`，不占永久 UB）：
- **`incx == 1 && incy == 1`（94% 性能用例，`mergePack` 合并快路）**：在 `n <= 2560` 时，`2 * RoundUp8(2 * vecLen) <= slotTotalFloats` 恒成立，将 `x / ix / tmpX`、`y / iy / tmpY`（临时区放 `slabSlot[1]`）与 **AP 首块 Slab（`slabSlot[0]`）合并为同 1 批 `MTE2` 并行下发**；等待 DMA 期间于 `PIPE_V` 并行构建 `LOWER` 的 8 元素 `headIdx`，到达后仅用 2 条偶数位掩码（`0x5555555555555555`）`Muls(..., -1.0f)` 并发构造 `ix` 与 `iy`。对 `n = 13..512`，整个算子仅需 **1 次 `MTE2 -> V -> MTE3` 往返**；
- **`inc > 1` 且 `(inc - 1) * 8 <= UINT32_MAX`（大正步长 DMA 路）**：分块使用 `DataCopyPad` 2D 跨步突发搬运（每批次最多 255 块 × 8B 到 32B 槽位）+ 单条 `GatherMask<float>(..., pattern=7, mask=2)` 压缩，17 次 DMA 即可搬完 `n = 4096, incx = 127`；随后经 `BuildRotFromLocal` 向量构造 `ix`；
- **`inc == -1` 与 `inc < -1`（负步长向量反转路）**：正向连续/跨步 DMA 搬入后，利用 `CreateVecIndex` + 偶/奇掩码 `Adds` + `Maxs(..., 0)` 安全截断 + `Gather` 在 UB 内完成复数级向量反转，再构造 `ix`；
- **超大步长回退（`(|inc| - 1) * 8 > UINT32_MAX`）**：通过 `DataCopyPad` 8B 标量安全搬运，覆盖 `INT_MAX` 等极限步长且保证 `int64` 偏移无溢出。

##### 3. 2-Slot Ping-Pong 双缓冲 Slab + `leftPadding` 零位移 `LOWER` + V-pipe 掩码清零

- **UB 内存规划**（总预算严格约束在 `CHPR2_ARCH22_UB_BUDGET_BYTES = 192,512 B = 188 KiB`，低于 DAV_2201 192 KiB 物理上限并留 4 KiB 安全余量；每个 Ping-Pong Slot 尾部额外预留 `CHPR2_DUP_TAIL_FLOATS = 64` = 256 B 安全区，确保掩码 `Duplicate` 256B 向量窗口严格在 UB 界内）：

| 规模 `n`（最坏核 `vecLen = n`） | 标量/头部索引与缓冲 | `x / ix / y / iy`（4 路常驻含 8-float 保护尾） | 2-Slot Ping-Pong `apSlab`（单 Slot 可用） | 合计 UB 占用 |
| --- | --- | --- | --- | --- |
| `n <= 12`（Tiny 路） | `256 B` | `x, y <= 192 B` + `AP <= 640 B`（跨步另含 32 KiB 窗） | — | `<= 33.1 KiB` |
| `n = 512`（LOWER / UPPER） | `4.3 KiB` / `256 B` | `4 × 4,128 B = 16.1 KiB` | `2 × 83.5 KiB` / `2 × 85.5 KiB`（单 Slab 装完） | `<= 188.0 KiB` |
| `n = 1024`（LOWER / UPPER） | `4.3 KiB` / `256 B` | `4 × 8,224 B = 32.1 KiB` | `2 × 75.5 KiB` / `2 × 77.5 KiB` | `<= 188.0 KiB` |
| `n = 2209`（LOWER / UPPER） | `4.3 KiB` / `256 B` | `4 × 17,728 B = 69.3 KiB` | `2 × 57.0 KiB`（~3.3 整列/Slot） | `<= 188.0 KiB` |
| `n = 2560`（LOWER / UPPER） | `4.3 KiB` / `256 B` | `4 × 20,512 B = 80.1 KiB` | `2 × 51.5 KiB`（~2.6 整列/Slot） | `<= 188.0 KiB` |
| `n > 2560`（Tiled 2048 行路） | `4.3 KiB` + `xSeg/ySeg 8 KiB` | `4 × 16,416 B = 64.1 KiB`（2048 行块） | `2 × 55.5 KiB`（~3.5 列块/Slot） | `<= 188.0 KiB` |

- **2-Slot Ping-Pong 双缓冲流水线（`slabSlot[0]` / `slabSlot[1]`）**：
  1. **读算写全双工重叠**：在等待 `MTE2_V(curSlot)` 完成后，立即在相反槽位 `nextSlot = curSlot ^ 1`（等待其上一轮 `MTE3_MTE2(nextSlot)` 释放后）发起下一批 `AP` 的 `DataCopyPad(GM -> UB)`，使 **`MTE2(s+1)` 与当前槽位的 `PIPE_V(s)` 及 `MTE3(s)` 真正并行执行**；当整核仅需 1 个 Slab（`n <= 512`）时不触发 `nextSlot` 搬运与 `V_MTE2` 等待，零额外延迟；
  2. **Counter 模式 4-Pass Slab `Axpy`**：进入计算前一次性调用 `SetMaskCount()`，对本批最多 64 片按 Pass 1（`x`）→ `PipeBarrier<PIPE_V>` → Pass 2（`ix`）→ `PipeBarrier<PIPE_V>` → Pass 3（`y`）→ `PipeBarrier<PIPE_V>` → Pass 4（`iy`）调用 `Axpy<float, float, false>(..., MASK_PLACEHOLDER, 1U, {1, 1, 8, 8})`，整批仅 3 次 `PipeBarrier<PIPE_V>` 且仅切 1 次 Mask 模式，随后 `SetMaskNorm(); ResetMask();` 还原；
  3. **V-pipe 单比特掩码 `Duplicate` 清零对角虚部**：若本批含对角片，直接在 `PIPE_V` 对每片对角所在 32B 块执行 `Duplicate(apSlab[aligned], 0.0f, {1ULL << (diagFloatOff & 7U), 0ULL}, 1U, 1U, 8U)`（对 `NaN`/`Inf` 同样直接覆写 `0.0f`），**彻底消除每 Slab 一次的 `V_S` → 标量写 → `S_MTE3` 跨管线停顿**，计算完毕直接经 `V_MTE3` 放行写回。

- **LOWER 硬件 `leftPadding` 零位移对齐方案（彻底消除 4 轮分裂与 UB 向量左移）**：
  - LOWER 任意列 $j$ 的起始行在 `xLocal` 中的复数偏移为 `relRow = (j - vecBase) + c`，记 `alignedRow = relRow & ~3U`（32B 对齐），余数 `d = relRow & 3U`（`d ∈ {0, 1, 2, 3}`）；
  - **搬入阶段**：`DataCopyPad` 直接设置 `leftPaddingNum = 2 * d`（`0, 2, 4, 6` 个 float），使 `AP[j, j]` 落在 `apSlab` 对应 32B 块的 `2 * d` 槽位，与 `xLocal[2 * alignedRow]` 中的 `x[j]` 天然逐 lane 对齐，内层 4-Pass `Axpy` 长度取 `2 * (d + cl)`，**完全无需 UB 向量移位、无需分 4 轮残差类**；
  - **写回阶段**：`d == 0` 直接整列写出；`d > 0` 时，在 `PIPE_V` 末尾用 1 条 8-float `Gather` 将前 `headCplx = min(cl, 4 - d)` 个复数（1~3 个元素）打包至 32B 对齐的 `headSlot[curSlot]`，随后 `MTE3` 写回短头 `headCplx * 8 B` 并直接从 32B 对齐的 `apSlab[slabFloatOff + 8]` 零拷贝写出剩余 99.8% 尾部 `(cl - headCplx) * 8 B`，左/右 padding 槽永不写回 GM（即使输入含 `Inf`/`NaN` 亦无污染）。

- **Tiled 路径核内列标量预加载（`n > 2560`）**：
  - 进入 2048 行 tile 循环前，一次性把本核列区间的前 `min(segEnd - segStart, 512)` 个 `x[j], y[j]` 批量加载进 `xSeg/ySeg`（覆盖 32/40/48 核配置下 `n <= 8192` 的全部跨 tile 列标量），彻底消除 `ReadScalarFromGm` 逐列标量读；`LOWER` 的 Part A（`j < tileStart`，`leftPad = 0`）与 Part B（`j >= tileStart`，`leftPad = (j - tileStart) & 3`）统一进入同一 Ping-Pong 循环，零重复切分与额外屏障。

##### 4. 执行流程图

```mermaid
flowchart TD
    A["aclblasChpr2 Host Entry"] --> B["1~5: 校验 handle / n>=0 / alpha / uplo(INVALID_ENUM) / incx,incy"]
    B --> C{"6: n == 0 ?"}
    C -- "Yes" --> Z1["Quick Return SUCCESS"]
    C -- "No" --> D["7: 校验 x/y/AP 非空 & 8: CheckPtrLocation(alpha)"]
    D --> E{"Host alpha == (0,0) ?"}
    E -- "Yes" --> Z2["Quick Return SUCCESS"]
    E -- "No" --> F["9: size_t 跨度溢出校验 & 10: 路径/核数决策"]
    F --> P1["Path 1: n <= 12 Tiny 单核路"]
    F --> P2["Path 2: 12<n<=2560 UPPER Ping-Pong 常驻路"]
    F --> P3["Path 3: 12<n<=2560 LOWER leftPadding Ping-Pong 路"]
    F --> P4["Path 4: n > 2560 2048-行 Tiled Ping-Pong 路"]
    P2 --> S1["最近32B对齐切分 -> mergePack(x/y+Slab0同批MTE2) -> 双缓冲Ping-Pong(MTE2||V||MTE3) + 掩码Duplicate清零对角"]
    P3 --> S2["最近32B对齐切分 -> mergePack + DataCopyPad leftPadding零位移对齐 -> 双缓冲Ping-Pong + 头部Gather写回"]
```

##### 5. 同步与内存安全设计

- **独立事件 ID 隔离与严格 1-to-1 配对**：Ping-Pong 双缓冲按 `(管线对, 槽位)` 分配完全隔离的硬件 Event ID（`MTE2_V = 0/1`、`V_MTE3 = 2/3`、`MTE3_MTE2 = 4/5`、`MTE2_S = 6`、`V_MTE2/S_MTE2 = 7`、`S_V = 4`、`V_S = 5`、`S_MTE3 = 6`），零预置事件，循环收尾排空全部活跃 `mte3Busy[0/1]` 并执行 `PipeBarrier<PIPE_ALL>()`，彻底杜绝 DAV_2201 `VECTOR_CORE_TIMEOUT` 死锁风险；
- **零越界与零 Workspace**：GM 侧全部读写采用 `DataCopyPad` 精确字节长度，不向分配区间外多读或多写 1 字节；每个 Ping-Pong Slot 预留 256B `Duplicate` 安全尾；不申请额外 GM Workspace。

## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Atlas 800I/T A2（Ascend 910B3 / 910B4，arch22） | √ |
| Atlas 800I/T A3（Ascend 910_93，arch22） | √ |

## 算子约束限制

- 不支持广播（`x`、`y`、`AP` 各自独立，长度由 `n`、`incx`、`incy` 确定）；
- 调用方须保证 `AP` 的可写区域与 `x`、`y` 的可读区域无重叠，且传入设备内存长度满足 `1 + (n - 1) * |inc|` 及 `n * (n + 1) / 2` 复数元素要求；
- 接口在 `handle` 绑定的 `stream` 上异步执行，Host 侧读回 `AP` 或释放缓冲区前需同步该 `stream`。

---

# 可维可测分析

## 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度标准 | 输出 `AP` 按实部、虚部分别按 FLOAT32 混合容差判定：`atol = rtol = 2^-13 ≈ 1.2207e-4`，`matched_ratio >= 0.99`，`max_abs_error <= max(1e-2, 32 * ULP)`；所有对角元素虚部严格为 `0.0f`；`Inf` 输入输出与 cuBLAS `cublasChpr2` 一致 | 任务书 §3.2、生态算子开源精度标准、讨论帖 #87 |
| 性能标准 | 在 Atlas 800T A2（910B3）上，200 条 `TC_PF_*` 用例经 `msprof op` 采集（warmup 5 次 + 有效采样 10 次取算术平均）的 kernel `Task Duration` 满足单用例 `gpu_ms / npu_ms >= 0.8`（即 `npu_ms <= 1.25 * gpu_ms`） | 任务书 §3.3、`test_cases/gpu_baseline.csv` |
| 内存安全标准 | 零 GM Workspace，通过前后 canary 哨兵检查与 `mssanitizer --tool=memcheck --leak-check=yes` 零错误 | 任务书 §3.4、`ops-blas` 仓质量门禁 |

## 测试覆盖策略

测试工程位于 `test/spr2/chpr2/arch22/`，覆盖：
1. **1000 条官方精度 CSV 用例**：涵盖 `TC_L0`（4）、`TC_SQ`（68，含 `n = 1..4096` 奇数/非对齐/2 的幂±1）、`TC_AB`（16，含 `0/1/-1/i/复数`）、`TC_INC`（72，`±1/±2/±3` 全组合）、`TC_ST`（8，大步长 `{7,8,16,31,64,127}` 含负值）、`TC_FL`（18，均匀/全零/交替/极值/Inf/NaN）、`TC_CV`（16）、`TC_ED`（29，零维叠加非法结构参数、`alpha=0` 叠加空指针/NaN、非法枚举、`INT_MIN` 步长、`RANDOM_DIAG_IMAG` 对角脏虚部）、`TC_EX`（769，混合 50% `RANDOM_NORM_5_5` + 50% `RANDOM_GAUSS_0_1` 扩展采样）。
2. **4 组补充特性单测**：`NullHandlePrecedesAll`（空句柄最高优先级）、`DeviceAlphaNonZeroAndZero`（Device 侧非零与零标量异步验证）、`ByteSpanAndLargeStride`（`INT_MAX` 溢出防护与极端步长）、`LargeOrderTiledFallback`（`n = 4100` 上/下三角分块回退路径验证）。
3. **200 条性能用例（`TC_PF_*`）**：支持 `verify_performance.py`（`aclrtEvent` 交叉验证）与 `msprof op` 正式 kernel-only 耗时采集。

## 兼容性分析

- 接口原型严格沿用 `include/cann_ops_blas.h` 中已有声明，与 `arch35` 共享接口头文件与 `test/spr2/chpr2/chpr2_param.h`、`chpr2_golden.h`，不破坏 `arch35` 编译与运行。
- 本次 `arch22` 实现修正了旧主干中 `n = 0` 校验顺序与非法 `uplo` 状态码（对齐任务书 §2.4 / §2.5 及 cuBLAS 约定），并新增 Device 侧 `alpha` 指针模式支持，对所有合法历史调用完全向后兼容。
