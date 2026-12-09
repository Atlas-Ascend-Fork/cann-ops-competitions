# 需求背景（required）

## 需求来源

来自 CANN 社区任务 2026（12 月社区任务）：**`aclsparseCgpsvInterleavedBatch` 算子开发（昇腾 950）**，目标合入代码仓为 `cann/ops-sparse`（目录 `sparse/gpsv_interleaved_batch/arch35/`）。

## 背景介绍

五对角线性方程组批量求解广泛应用于一维高阶有限差分、窄带偏微分方程隐式时间推进、信号处理及科学机器学习物理求解模块。采用交错存储布局（Interleaved Layout，`[m, batchCount]` 行主序，元素 `(i, b)` 位于 `i * batchCount + b`）可使同一网格位置跨批次数据在内存中连续排布，天然契合 SIMT 线程束合并访存。

`cann/ops-sparse` 已在昇腾 950（`arch35`）上实现 FP32 版本 `aclsparseSgpsvInterleavedBatch`。本任务在此工程体系下补齐 `complex64` 版本 `aclsparseCgpsvInterleavedBatch` 及工作区查询接口 `aclsparseCgpsvInterleavedBatch_bufferSizeExt`，对标 cuSPARSE `cusparseCgpsvInterleavedBatch` / `cusparseCgpsvInterleavedBatch_bufferSizeExt`（`algo=0`，QR 正交分解）。

---

# 需求分析（required）

## 需求描述

在昇腾 950（950PR / 950DT）平台使用 Ascend C（SIMT 编程模型）实现 `complex64` 批量五对角线性方程组求解算子：
- 对每个批次 $b \in [0, \text{batchCount})$，求解 $m$ 阶五对角复数线性方程组 $A^{(b)} x^{(b)} = \text{rhs}^{(b)}$。
- 算法固定为 `algo = 0`（基于复数 Givens 旋转的 QR 正交分解 + 回代）。
- 右端项 `x` 原地覆盖为解向量；五个系数数组 `ds`、`dl`、`d`、`du`、`dw` 求解前后**逐位不变**。

## 需求拆解

1. **公共 ABI 与头文件**：在 `include/cann_ops_sparse.h` 中定义 `aclsparseComplex64 { float real; float imag; }`（8 字节、字段偏移 0/4，与现有 `aclsparseComplex` 二进制兼容并提供 `static_assert` 布局断言），导出 `aclsparseCgpsvInterleavedBatch_bufferSizeExt` 与 `aclsparseCgpsvInterleavedBatch`。
2. **严格参数与错误处理**：
   - `handle` 非空且设备一致；无效返回 `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` / 对应错误码，不启动 kernel。
   - 仅支持 `algo == 0`：非法 `algo`（如 `< 0` 或 `> 2`）返回 `ACL_SPARSE_STATUS_INVALID_VALUE`，不支持的已定义算法（如 `1`/`2`）返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`。
   - `1 <= m <= INT_MAX`、`1 <= batchCount <= INT_MAX`，所有元素数及工作区字节乘法均做 64 位溢出检查。
   - 系数与 RHS 指针非空且不允许不支持的重叠别名；`m > 1` 时 `pBuffer` 非空且 **128 字节对齐**。
   - 异步执行于 `handle` 绑定的 stream，接口内**严禁**添加设备全局同步；发射前清除线程级错误、发射后 `aclrtPeekAtLastError` 捕获入队失败。
3. **精度达标**：对标独立 CPU `complex128` QR Golden，通过 ATK 200 固定 + 800 随机用例（含 ACC-001~003、特殊值 `signed_zero`/`nan_rhs`/`inf_rhs`/`singular` 及非法参数），实/虚部分别满足混合容差（`atol = rtol = 2^-13` 通过率 $\ge 99\%$，最大有限绝对误差 $\le \max(10^{-2}, 32 \cdot \text{ULP}(g_{\text{low}}))$）。
4. **性能达标**：203 条官方冻结性能用例逐例满足 `GPU solve Kernel 中位数 / NPU solve Kernel 中位数 >= 0.3`。
5. **内存达标**：全规模额外峰值 $\le \max(16\text{ MiB}, 1.5 \times \text{GPU 额外峰值})$；物理 I/O 超过 500 MiB（如 `m=4096, batchCount=4096`，768 MiB）时，通过按活跃线程槽位复用工作区，确保总工作区严格小于 112 MiB（及设备 `ACL_DEV_ATTR_L2_CACHE_SIZE` 实测值）且总峰值不超过 GPU 峰值的 1.5 倍。

---

# 详细设计（required）

## 算子分析

### 数学公式与数据布局

五对角矩阵 $A^{(b)} \in \mathbb{C}^{m \times m}$ 由 5 条对角线定义：
- `ds`：偏移 $-2$（$A_{i, i-2}$），端点约束 $i \in \{0, 1\}$ 时置零；
- `dl`：偏移 $-1$（$A_{i, i-1}$），端点约束 $i = 0$ 时置零；
- `d`：主对角线（$A_{i, i}$）；
- `du`：偏移 $+1$（$A_{i, i+1}$），端点约束 $i = m - 1$ 时置零；
- `dw`：偏移 $+2$（$A_{i, i+2}$），端点约束 $i \in \{m - 2, m - 1\}$ 时置零。

所有数组均按 `[m, batchCount]` 交错存储，元素 $(i, b)$ 位于 `array[i * batchCount + b]`，数据类型为 `aclsparseComplex64`（`{float real; float imag;}`）。

### 复数 Givens 旋转 QR 分解

对每个批次 $b$，通过一系列 $2 \times 2$ 酉 Givens 旋转 $G(c, s)$ 逐行消去两条下对角线 `ds` 与 `dl`，将 $A^{(b)}$ 化为上带宽为 4 的上三角带状矩阵 $R^{(b)}$（产生两条 fill-in 上对角线 $d_4'[i] = R_{i, i+3}$、$d_5'[i] = R_{i, i+4}$）：

$$G(c, s) = \begin{pmatrix} c & s \\ -\bar{s} & c \end{pmatrix}, \quad c \in \mathbb{R}_{\ge 0}, \quad s \in \mathbb{C}, \quad c^2 + |s|^2 = 1$$

给定主元 $a \in \mathbb{C}$ 与待消元项 $b \in \mathbb{C}$：
1. **防溢出的指数缩放复数模长与旋转参数**（对齐 LAPACK `CLARTG`）：
   - 令 $\text{scale} = \max(|a_r|, |a_i|, |b_r|, |b_i|)$。
   - 若 $\text{scale} \le 0$ 或 $b = 0$，直接取 $c = 1, s = 0, r = a$（零旋转恒等）。
   - 提取 $\text{scale}$ 的 FP32 指数并钳位到 $[1, 253]$，构造精确 2 的幂缩放因子 $\text{scaleUp} = 2^{127-e}$ 与 $\text{scaleDown} = 2^{e-127}$（无舍入误差）。
   - 缩放得 $\tilde{a} = a \cdot \text{scaleUp}$、$\tilde{b} = b \cdot \text{scaleUp}$，计算 $|\tilde{a}| = \sqrt{\tilde{a}_r^2 + \tilde{a}_i^2}$、$\tilde{n} = \sqrt{|\tilde{a}|^2 + |\tilde{b}|^2} \in [1, 2\sqrt{2})$。
   - 若 $|\tilde{a}| = 0$：$c = 0$，$s = \bar{\tilde{b}} / |\tilde{b}|$，$r = (\tilde{n} \cdot \text{scaleDown}, 0)$。
   - 否则：$\alpha = \tilde{a} / |\tilde{a}|$，$c = |\tilde{a}| / \tilde{n}$，$s = \alpha \cdot \bar{\tilde{b}} / \tilde{n}$，$r = \alpha \cdot (\tilde{n} \cdot \text{scaleDown})$。
2. **行对更新**：对同一列上的 $(u, v)$，更新 $u' = c \cdot u + s \cdot v$，$v' = -\bar{s} \cdot u + c \cdot v$。由于 $c$ 为实数，每对复数更新仅需 1 次复数乘加与 2 次实数乘，显著降低计算量。
3. **复数回代与 Smith 复数除法**：
   - 从 $i = m - 1$ 倒序至 $0$：
     $$x_i = \frac{b'_i - d_{u}'[i] x_{i+1} - d_{w}'[i] x_{i+2} - d_{4}'[i] x_{i+3} - d_{5}'[i] x_{i+4}}{d'[i]}$$
   - 复数除法 $(a + bi) / (c + di)$ 采用 **Smith 算法**：
     - $|c| \ge |d|$ 时：$r = d / c$，$\text{denom} = c + d \cdot r$，$\text{re} = (a + b \cdot r)/\text{denom}$，$\text{im} = (b - a \cdot r)/\text{denom}$；
     - $|d| > |c|$ 时：$r = c / d$，$\text{denom} = d + c \cdot r$，$\text{re} = (b + a \cdot r)/\text{denom}$，$\text{im} = (-a + b \cdot r)/\text{denom}$。
   - 对奇异矩阵不做人为截断，遵循 IEEE-754 自然产生 Inf/NaN，与 cuSPARSE 行为一致。

### 接口定义

```c
typedef struct aclsparseComplex64 {
    float real;
    float imag;
} aclsparseComplex64;

aclsparseStatus_t aclsparseCgpsvInterleavedBatch_bufferSizeExt(
    aclsparseHandle_t handle, int algo, int m,
    const aclsparseComplex64* ds, const aclsparseComplex64* dl,
    const aclsparseComplex64* d, const aclsparseComplex64* du,
    const aclsparseComplex64* dw, const aclsparseComplex64* x,
    int batchCount, size_t* pBufferSizeInBytes);

aclsparseStatus_t aclsparseCgpsvInterleavedBatch(
    aclsparseHandle_t handle, int algo, int m,
    aclsparseComplex64* ds, aclsparseComplex64* dl,
    aclsparseComplex64* d, aclsparseComplex64* du,
    aclsparseComplex64* dw, aclsparseComplex64* x,
    int batchCount, void* pBuffer);
```

## 算子实现

### Host 侧设计

1. **参数与别名检查**：
   - 校验 `handle != nullptr`、`algo == 0`、`m >= 1`、`batchCount >= 1`、指针非空；检查 `ds/dl/d/du/dw/x/pBuffer` 之间不存在非法指针重叠（`m > 1` 时 `pBuffer` 须 128 字节对齐）。
   - 校验 `static_cast<uint64_t>(m) * static_cast<uint64_t>(batchCount)` 不超过 `SIZE_MAX / sizeof(aclsparseComplex64)`，防止尺寸与工作区字节溢出。
2. **分核与活跃线程槽位（Workspace 有界化策略）**：
   - 每个 Block 使用 `kCgpsvBatchPerBlock = 32` 个 SIMT 线程（1 个 warp），每线程独立完成单个 batch 的完整前向 QR + 回代。
   - **关键优化：工作区按活跃线程槽位 `activeSlots` 分配与复用**，而非盲目按 `batchCount` 全量分配：
     - 常规规模：`maxBlocks = min(ceil(batchCount / 32), aivCoreNum)`，`activeSlots = min(batchCount, maxBlocks * 32)`。
     - 超大内存规模（如 `m=4096, batchCount=4096`）：设定工作区软上限 `kMaxWsBytes = 80 MiB`（严格低于 950PR 的 112 MiB L2 容量与 1.5× GPU 额外峰值），当 `5 * m * activeSlots * 8 > kMaxWsBytes` 时，将 `activeSlots` 按 32 的倍数缩减至 `max(32, floor(kMaxWsBytes / (40 * m)) / 32 * 32)`（若单槽位已超上限则降为 `min(batchCount, 32)` 或 `1`），同步约束 `numBlocks = ceil(activeSlots / 32)`。
   - **Workspace 字节公式**：
     - $m = 1$：$\text{workspaceBytes} = 0$；
     - $m \ge 2$：$\text{segElems} = \text{AlignUp}(m \times \text{activeSlots}, 16)$（128 字节对齐），$\text{workspaceBytes} = 5 \times \text{segElems} \times 8$ 字节。
   - 典型规模验证：
     - `P-001 (m=4096, batch=32)`：`activeSlots = 32`，工作区 = `5 MiB`；
     - `P-002 (m=16384, batch=8)`：`activeSlots = 8`，工作区 = `5 MiB`；
     - `P-003 (m=1024, batch=256)`：`activeSlots = 256`，工作区 = `10 MiB`；
     - 内存专项 `(m=4096, batch=4096, I/O=768 MiB)`：`activeSlots = 512`（16 blocks × 32 threads），工作区 = **`80 MiB`**（`83,886,080 B < 112 MiB`）。
3. **异步发射与错误传播**：
   - 通过 `aclsparseGetStream(handle, &stream)` 获取绑定流；发射前调用 `(void)aclrtGetLastError(ACL_RT_THREAD_LEVEL)`，发射后调用 `aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL)`，若非 `ACL_SUCCESS` 返回 `ACL_SPARSE_STATUS_EXECUTION_FAILED`。

### Kernel 侧设计

- 采用与 `aclsparseSgpsvInterleavedBatch` 一致的四层结构：`cgpsv_interleaved_batch_kernel_do` → `cgpsv_interleaved_batch_kernel<<<numBlocks, nullptr, stream>>>` → `CgpsvInterleavedBatchSimtLauncher::Process()` → `asc_vf_call<CgpsvSimtCompute>(dim3{kCgpsvBatchPerBlock}, ...)`。
- **合并访存与寄存器驻留**：
  - 同一 warp 内 32 个线程处理连续 32 个 `myBatch`，读取输入 `ds/dl/d/du/dw/x[i * bc + myBatch]` 与读写工作区 `ws[diag][i * activeSlots + tid]` 均为 100% 连续合并访问（每线程 8 字节 `float2`）。
  - 前向主循环中将两行滑动状态 `CpxRowState r_p2, r_p1`（`d, du, dw, d4, d5, b` 共 12 个 `float2`）完全驻留寄存器，每行仅做 1 次输入读、1 次 R 因子写，无需任何 `memset`。
  - 回代阶段将最近 4 个解 `x_ip1..x_ip4` 驻留寄存器，逆序线性扫描一次并原地写回 `xGm`。
- **代码合规**：不使用 `TPipe` 成员变量，所有辅助函数按 `__simt_callee__ inline` 拆分，确保 `NBNC <= 50`、`CCN <= 20`、无除零与不安全 C 函数调用。

## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Ascend 950PR | √ |
| Ascend 950DT | √ |

## 算子约束限制

1. 仅支持 `complex64`（`aclsparseComplex64`）输入输出，不支持混合 dtype。
2. 仅支持 `algo = 0`（QR/Givens），不支持其它算法、转置、非交错布局、变长分组、广播或多 RHS。
3. 输入五对角数组需满足端点零约束，且在求解期间与 `x`、`pBuffer` 之间不得存在非法重叠；`m > 1` 时 `pBuffer` 须 128 字节对齐。
4. 并发多 stream 调用需为每个并发请求提供独立 `x` 与 `pBuffer`。

---

# 可维可测分析

## 精度标准 / 性能标准 / 内存标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度标准 | 对标独立 CPU `complex128` QR Golden；ATK 200 固定 + 800 随机全通过；实/虚部分别满足 `atol=rtol=2^-13` 通过率 $\ge 99\%$，最大有限绝对误差 $\le \max(10^{-2}, 32 \cdot \text{ULP}(g_{\text{low}}))$；输入系数逐位不变 | 任务书第 3.2 节 & 混合容差标准 |
| 性能标准 | 203 条官方性能用例逐例满足 `GPU solve Kernel 中位数 / NPU solve Kernel 中位数 >= 0.3`（至少 10 预热、30 次采样取中位数） | 任务书第 3.3 节 & `gpu_performance_cgpsvInterLeavedBatch.csv` |
| 内存标准 | 全规模额外峰值 $\le \max(16\text{ MiB}, 1.5 \times \text{GPU 额外峰值})$；I/O $> 500\text{ MiB}$ 时工作区 $\le \min(112\text{ MiB}, \text{实测 L2 容量})$ 且总峰值 $\le 1.5 \times \text{GPU 峰值}$ | 任务书第 3.4 节 |

## 兼容性分析

- 新增 `aclsparseComplex64` 与 `aclsparseCgpsvInterleavedBatch*` 公共接口，不影响已有 `aclsparseSgpsvInterleavedBatch` 及其他算子 ABI。
- `aclsparseComplex64` 与库内已有 `aclsparseComplex`（`{float x; float y;}`）保持完全一致的 8 字节内存布局与对齐。
