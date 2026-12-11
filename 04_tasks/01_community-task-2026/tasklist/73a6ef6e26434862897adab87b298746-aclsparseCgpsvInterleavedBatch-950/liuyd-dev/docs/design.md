# aclsparseCgpsvInterleavedBatch 算子设计文档（Ascend 950 / arch35）

# 需求背景（required）

## 需求来源

本设计对应 2026 年 12 月 CANN 社区任务「`aclsparseCgpsvInterleavedBatch` 算子开发（950）」（任务 ID：`73a6ef6e26434862897adab87b298746`），目标仓库为 `https://gitcode.com/cann/ops-sparse`。

## 背景介绍

### 应用场景与对标接口

批量五对角线性方程组求解广泛存在于一维高阶差分、窄带离散偏微分方程隐式更新及科学计算物理求解模块中。`aclsparseCgpsvInterleavedBatch` 对标 cuSPARSE 的 `cusparseCgpsvInterleavedBatch_bufferSizeExt` 与 `cusparseCgpsvInterleavedBatch` 接口，在昇腾 950（`arch35`）平台上采用 Ascend C 实现 `complex64` 数据类型的交错批量五对角线性方程组 QR 求解：

$$A^{(b)} x^{(b)} = \mathrm{rhs}^{(b)}, \quad b = 0, 1, \dots, \mathrm{batchCount} - 1$$

其中每个系数矩阵 $A^{(b)} \in \mathbb{C}^{m \times m}$ 由五条对角线 `ds`（$-2$）、`dl`（$-1$）、`d`（$0$）、`du`（$+1$）、`dw`（$+2$）定义，所有系数与右端项均按交错行主序 `[m, batchCount]` 存放（元素 $(i, b)$ 位于偏移 `i * batchCount + b`），求解结果原地覆盖 `x`。

### 仓内现有实现现状分析

核查 `cann/ops-sparse` `master` 分支（基准提交 `cf568b67`），当前仓内已有实数单精度版本 `aclsparseSgpsvInterleavedBatch`（`arch35`），具体源码路径如下：

- 公共头文件：`include/cann_ops_sparse.h`
  - 已有公共复数类型 `aclsparseComplex { float x; float y; }`（L205–208）及别名 `aclsparseComplex_t`（L217），8 字节布局、偏移 0/4；
  - 已有实数五对角接口声明 `aclsparseSgpsvInterleavedBatch` / `aclsparseSgpsvInterleavedBatch_bufferSizeExt`（L2211–2234）。
- 算子实现目录：`sparse/gpsv_interleaved_batch/arch35/`
  - `gpsv_interleaved_batch_host.cpp`（259 行）：参数校验、128 字节对齐 workspace 计算、SIMT 核函数下发及 `aclrtGetLastError`/`aclrtPeekAtLastError` 异常捕获；
  - `gpsv_interleaved_batch_kernel.cpp`（398 行）：基于 `asc_vf_call` 的 SIMT QR/Givens 旋转求解器（每线程独立求解 1 个 batch，支持 `m == 1`、`m == 2` 与 `m >= 3` 三分支，前向 5 条 R 因子对角线写入 workspace，后向带状回代）；
  - `gpsv_interleaved_batch_kernel.h`（45 行）：定义 `kGpsvBatchPerBlock = 32u` 及 `gpsv_interleaved_batch_kernel_do`；
  - `gpsv_interleaved_batch_tiling_data.h`（30 行）：`GpsvInterleavedBatchTilingData { int32_t m; int32_t batchCount; int64_t wsStride; }`。
- 测试目录：`test/gpsv_interleaved_batch/arch35/` 及 `test/gpsv_interleaved_batch/host/`。

仓内目前缺少 `complex64` 版本 `aclsparseCgpsvInterleavedBatch` 及 `aclsparseCgpsvInterleavedBatch_bufferSizeExt`，本任务在此架构基础上进行复数扩展与工程化交付。

# 需求分析（required）

## 需求描述

在 `cann/ops-sparse` 的 `arch35`（昇腾 950PR / 950DT）平台上实现 `aclsparseCgpsvInterleavedBatch_bufferSizeExt` 与 `aclsparseCgpsvInterleavedBatch`，提供公共 C ABI、参数与溢出校验、128 字节对齐 workspace 查询、Ascend C 复数 QR/Givens 求解 kernel、UT/ST 及接口文档，并通过 950PR 实机精度、性能与内存自验证。

## 需求拆解

1. **公共 C 接口与复数 ABI**：
   - 导出 `aclsparseCgpsvInterleavedBatch_bufferSizeExt` 与 `aclsparseCgpsvInterleavedBatch`；
   - 复数类型遵循 `aclsparseComplex64` / `aclsparseComplex` 的 8 字节 `{real, imag}` 紧凑布局（偏移 0/4，提供静态布局断言），复用公共头文件类型体系与状态码，不在私有头中伪造声明；
   - 求解接口沿用对标签名的可写系数指针，但保证求解前后 `ds`/`dl`/`d`/`du`/`dw` 逐位不变，仅原地覆盖 `x`。
2. **参数与边界语义**：
   - `algo` 仅支持 `0`（QR/Givens）；非法值（`< 0` 或 `> 2`）返回 `ACL_SPARSE_STATUS_INVALID_VALUE`，不支持的算法（如 `1`/`2`）返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`；
   - `m >= 1`、`batchCount >= 1`，对 `m * batchCount` 及 workspace 字节数乘法做显式溢出检查；
   - `m > 1` 时 `pBuffer` 不可为空且必须满足 128 字节对齐；
   - 严格使用 `handle` 绑定 `stream` 异步执行，接口内不调用设备全局同步。
3. **数值稳定性与功能覆盖**：
   - 复数 QR 采用酉 Givens 旋转（按 2 的幂次缩放防中间平方上下溢）与 Smith 复数除法（分情况缩放防分母平方溢出），覆盖 `m = 1, 2, 3` 及任意非 2 幂尺寸；
   - 保持奇异/非有限输入的 IEEE-754 语义传播，不静默替换算法或吞错。
4. **验收指标**：
   - 精度：950PR 实测通过官方 ATK 固定 200 例 + 随机 800 例（含 ACC-001/002/003、特殊值与负向专项），对标独立 CPU `complex128` QR Golden，实虚分量分别满足 `atol = rtol = 2^-13`、`matched_ratio >= 0.99`、`max_abs_err <= max(1e-2, 32 * ULP(g_low))`；
   - 性能：203 例冻结性能套件（含 P-001/P-002/P-003）逐例满足 `GPU solve Kernel 中位数 / NPU solve Kernel 中位数 >= 0.3`；
   - 内存：全规模额外峰值不超过 `max(16 MiB, 1.5 * GPU 额外峰值)`，且最大验收规模 workspace 严格不超过 950PR 实测 L2 容量（112 MiB，117,440,512 字节）。

# 详细设计（required）

## 算子分析

### 接口原型与参数约束

```c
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

| 参数 | 类型与存储 | 约束及非法处理 |
| --- | --- | --- |
| `handle` | `aclsparseHandle_t`（Host） | 不可为 `nullptr`，返回 `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` |
| `algo` | `int`（Host） | 仅支持 `0`（QR）；`< 0` 或 `> 2` 返回 `INVALID_VALUE`，其余非 0 返回 `NOT_SUPPORTED` |
| `m` | `int`（Host） | `1 <= m <= INT_MAX`；`< 1` 或尺寸/字节溢出返回 `INVALID_VALUE` |
| `ds, dl, d, du, dw` | Device `aclsparseComplex64*` | 逻辑 `[m, batchCount]` 交错存储，端点越界分量为 0；求解时不可为空且保持只读逐位不变 |
| `x` | Device `aclsparseComplex64*` | 输入 RHS，输出原地解 `X`，长度 `m * batchCount` |
| `batchCount` | `int`（Host） | `1 <= batchCount <= INT_MAX`；`< 1` 或溢出返回 `INVALID_VALUE` |
| `pBufferSizeInBytes` | Host `size_t*` | 查询接口不可为空，输出所需字节数 |
| `pBuffer` | Device `void*` | `m > 1` 时不可为空、须 128 字节对齐且不与输入输出重叠 |

### 数学公式与复数数值算法

#### 1. 五对角矩阵与交错寻址

第 $b$ 组系统第 $i$ 行方程为：

$$ds[i,b] x_{i-2} + dl[i,b] x_{i-1} + d[i,b] x_i + du[i,b] x_{i+1} + dw[i,b] x_{i+2} = rhs[i,b]$$

交错物理地址为 `idx(i, b) = (int64_t)i * batchCount + b`，端点满足 `ds[0]=ds[1]=0`、`dl[0]=0`、`du[m-1]=0`、`dw[m-2]=dw[m-1]=0`。

#### 2. 无溢出复数酉 Givens 旋转

对当前主元 $a \in \mathbb{C}$ 与待消元项 $b \in \mathbb{C}$，构造 $2 \times 2$ 酉矩阵 $G$ 满足 $G^H G = I$ 且 $G \begin{pmatrix} a \\ b \end{pmatrix} = \begin{pmatrix} r \\ 0 \end{pmatrix}$：

$$G = \begin{pmatrix} c & s \\ -\bar{s} & c \end{pmatrix}, \quad c \in \mathbb{R}_{\ge 0}, \quad s \in \mathbb{C}, \quad c^2 + |s|^2 = 1$$

为避免中间平方上下溢，按实虚四分量绝对值最大值 $\mathrm{scale} = \max(|a_r|, |a_i|, |b_r|, |b_i|)$ 提取 FP32 指数并构造 2 的幂次缩放因子 `scaleUp` / `scaleDown`（零额外舍入误差）：

- 若 $\mathrm{scale} \le 0$：$c = 1,\ s = 0,\ r = 0$；
- 若缩放后 $|a_s| == 0$（而 $|b_s| > 0$）：取 $c = 0,\ s = 1,\ r = b$，即交换并变号；
- 否则令 $a_s = a \cdot \mathrm{scaleUp},\ b_s = b \cdot \mathrm{scaleUp}$，计算 $|a_s| = \sqrt{a_{sr}^2 + a_{si}^2}$、$h_s = \sqrt{|a_s|^2 + |b_s|^2}$、单位相位 $u = a_s / |a_s|$，则：
  $$c = \frac{|a_s|}{h_s}, \quad s = \frac{u \cdot \bar{b_s}}{h_s}, \quad r = u \cdot (h_s \cdot \mathrm{scaleDown})$$

对任意同行两复数元素 $(p, q)$ 的旋转更新为：

$$p' = c \cdot p + s \cdot q, \qquad q' = -\bar{s} \cdot p + c \cdot q$$

#### 3. Smith 复数除法

用于 `m == 1` 与带状上三角回代 $z = p / q$（$p = p_r + i p_i,\ q = q_r + i q_i$）：

- 若 $|q_r| \ge |q_i|$：$t = q_i / q_r$，$d = q_r + q_i \cdot t$，$z_r = (p_r + p_i \cdot t) / d$，$z_i = (p_i - p_r \cdot t) / d$；
- 否则：$t = q_r / q_i$，$d = q_i + q_r \cdot t$，$z_r = (p_r \cdot t + p_i) / d$，$z_i = (p_i \cdot t - p_r) / d$。

当分母为 0 或含非有限值时自然保留 IEEE-754 Inf/NaN 行为，不人为截断。

#### 4. 五对角 QR 分解与回代流程

- 前向消元（$i = 1 \dots m-1$）：
  - 当 $i = 1$：仅对行 $(0, 1)$ 做一次复数 Givens 旋转消去 $dl[1]$，产生填充 $d_4'[0] = R[0, 3]$；
  - 当 $i \ge 2$：
    - Step 1：对行 $(i-2, i)$ 做复数 Givens 旋转消去 $ds[i]$，定型行 $i-2$ 的上三角系数 $d'[i-2], du'[i-2], dw'[i-2], d_4'[i-2], d_5'[i-2]$ 并写出至 workspace，同时写出旋转后的 $b'[i-2]$ 至 `x`；
    - Step 2：对行 $(i-1, i)$ 做复数 Givens 旋转消去更新后的 $dl_i$，更新滑动寄存器状态 `r_p2`、`r_p1`；
  - 循环结束后写出末两行 $m-2, m-1$ 的 $d', du', dw'$ 与 $b'$。
- 后向带状回代（$i = m-1$ 递减至 $0$，上带宽为 4）：
  $$x[i] = \frac{b'[i] - du'[i] x_{i+1} - dw'[i] x_{i+2} - d_4'[i] x_{i+3} - d_5'[i] x_{i+4}}{d'[i]}$$
  其中 $x_{i+1} \dots x_{i+4}$ 保留在寄存器滑动窗口内，除数调用 Smith 复数除法。

## 算子实现

### 实现方案

#### Host 侧设计

1. **参数与溢出校验**：
   - 校验 `handle != nullptr`、`algo == 0`、`m >= 1`、`batchCount >= 1`、6 个数据指针非空（求解接口）；
   - 使用 64 位无符号整数校验 `elems = (uint64_t)m * (uint64_t)batchCount` 及其 128 字节对齐后的段长度与总 workspace 字节数，防止 `size_t` / `int64_t` 溢出；
   - `m > 1` 时校验 `pBuffer != nullptr` 且 `reinterpret_cast<uintptr_t>(pBuffer) % 128 == 0`；
   - 检测明显的输入输出与 workspace 指针完全重合别名（基于可推导逻辑跨度进行区间重叠校验，对非法重叠返回 `ACL_SPARSE_STATUS_INVALID_VALUE`）。
2. **Workspace 大小公式与内存布局**：
   - `m <= 1`：返回 `0` 字节；
   - `m > 1`：每个对角线复数段按 128 字节（即 `16` 个 `complex64` 元素）向上对齐：
     $$\mathrm{segAligned} = \left\lceil \frac{m \times \mathrm{batchCount}}{16} \right\rceil \times 16$$
     总字节数为 5 个复数段（`wsD`, `wsDU`, `wsDW`, `wsD4`, `wsD5`）：
     $$\mathrm{wsBytes} = 5 \times \mathrm{segAligned} \times 8 = 40 \times \mathrm{segAligned} \text{ bytes}$$
   - 对应官方 203 例性能套件最大规模（`m = 4096, batchCount = 64`，`m * batchCount = 262,144`），理论 workspace 为 `10.00 MiB`，远低于 950PR 的 `112 MiB` L2 容量上界，且无需前向 `memset`（回代仅读取前向已写区间）。
3. **分核策略与流调度**：
   - 查询 AIV 物理核数 `aivCoreNum = GetAivCoreCount()`；
   - 计算 `numBlocks = min(ceil(batchCount / kGpsvBatchPerBlock), aivCoreNum)`，其中初始每块线程数对齐现有 `kGpsvBatchPerBlock = 32u`（实机调优阶段根据 950PR 寄存器压力与 203 例实测评估 32/64 线程块配置及小 `batchCount` 并行策略）；
   - 仅从 `aclsparseGetStream(handle, &stream)` 获取绑定流并异步下发 kernel，下发前调用 `aclrtGetLastError(ACL_RT_THREAD_LEVEL)` 清残留、下发后调用 `aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL)` 捕获入队错误，不引入设备全局同步。

#### Kernel 侧设计

1. **目录与文件规划**（遵循 `sparse/gpsv_interleaved_batch/arch35/` 现有结构）：
   - `include/cann_ops_sparse.h`：声明 `aclsparseComplex64` 兼容类型及 `aclsparseCgpsvInterleavedBatch` / `aclsparseCgpsvInterleavedBatch_bufferSizeExt`；
   - `sparse/gpsv_interleaved_batch/arch35/gpsv_interleaved_batch_host.cpp`（或独立 `cgpsv_interleaved_batch_host.cpp`）：复数 Host 校验、workspace 查询与下发；
   - `sparse/gpsv_interleaved_batch/arch35/cgpsv_interleaved_batch_kernel.cpp`、`cgpsv_interleaved_batch_kernel.h`：复数 SIMT QR/Givens 核函数实现，编译选项按精度需要关闭隐式 FP contraction（`-ffp-contract=off -fno-fast-math`）以保证缩放与 Smith 除法数值稳定性；
   - `test/gpsv_interleaved_batch/arch35/`：补充 `complex64` UT/ST、ABI 布局断言、边界与负向用例测试；
   - `sparse/gpsv_interleaved_batch/README.md`：补充复数接口说明。
2. **执行结构与内存访问**：
   - 沿用 `kernel_do -> __global__ kernel -> Launcher::Process() -> asc_vf_call<CgpsvSimtCompute>` 的 SIMT 分层；
   - 每个线程通过网格步长循环 `myBatch = blockIdx.x * blockThreads + threadIdx.x; myBatch < batchCount; myBatch += gridStride` 独立处理若干 batch；
   - 同一 warp 内连续线程访问 `row * batchCount + (myBatch..myBatch+31)`，天然形成连续合并访存（每元素 8 字节 `float2` / `aclsparseComplex64`）；
   - 将当前滑动两行状态 `r_p2`、`r_p1`（每行 6 个复数 = 12 个 float）常驻线程寄存器，避免反复读写中间行；`wsD/wsDU/wsDW/wsD4/wsD5` 写回后停留在 950PR 112 MiB L2 缓存中供后向回代高速复用。
3. **性能优化预留方向（待 950PR 实测驱动）**：
   - 核对 203 例分布中 `batchCount` 较小但 `m` 较大（如 P-002：`m=16384, batchCount=8`）与 `batchCount` 较大（如 P-003：`m=1024, batchCount=256`）两类场景的指令吞吐与 L2 命中率；
   - 评估将 `ds/dl/d/du/dw/x` 8 字节对齐合并加载（`float2` / 向量化读写）及寄存器压力优化，确保全部 203 例达到 `GPU Kernel / NPU Kernel >= 0.3`。

## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Ascend 950PR（arch35，正式验收款型） | √ |
| Ascend 950DT（arch35，兼容运行） | √ |

## 算子约束限制

1. 仅支持 `complex64` 数据类型与 `algo = 0`（QR/Givens），不支持混合精度、转置、非交错布局、分组不同尺寸或多 RHS；
2. 要求 `m >= 1`、`batchCount >= 1` 且满足端点越界对角分量为零；
3. `m > 1` 时调用方须传入至少为 `_bufferSizeExt` 查询字节数且 128 字节对齐的 `pBuffer`，且不与输入输出张量重叠；
4. 裸指针接口无法校验外部缓冲区真实物理容量，容量合法性由调用方或上层适配层保证。

# 可维可测分析

## 精度标准/性能标准/内存标准

| 验收维度 | 验收标准与工具口径 | 标准来源 |
| --- | --- | --- |
| 精度标准 | 950PR 实测 + 官方 ATK（固定 200 例 `accuracy_fixed_200.json` + 随机 800 例 `accuracy.yaml`，含 ACC-001/002/003、特殊值、边界 `m=1,2,3` 及错误码专项）；对标独立 CPU `complex128` QR Golden；实部与虚部分别满足 `atol = rtol = 2^-13`、`matched_ratio >= 0.99`、`max_abs_err <= max(1e-2, 32 * ULP(g_low))`；输入系数逐位不变 | 任务书 §3.2、生态算子混合容差标准 |
| 性能标准 | 203 例冻结清单 `official_performance.json`（含 P-001/P-002/P-003），预热 ≥ 10 次、采样 ≥ 30 次取中位数，以 `msprof` 归集全部 solve device kernel 耗时为主口径，逐例满足 `GPU Kernel 中位数 / NPU Kernel 中位数 >= 0.3`；Event 耗时单列参考 | 任务书 §3.3、随包 GPU 标杆 CSV |
| 内存标准 | 记录输入就绪基线、总峰值与额外峰值（`peak - baseline`），全规模额外峰值不超过 `max(16 MiB, 1.5 * 同口径 GPU 额外峰值)`；工作区路线验证最大验收规模 workspace（公式 `40 * segAligned` 字节，203 例套件最大 10.00 MiB）不超过 950PR 经 `ACL_DEV_ATTR_L2_CACHE_SIZE` 实测的 L2 容量（112 MiB） | 任务书 §3.4 |

> 说明：本文档为开发前纯设计文档，所有 NPU 实测精度、性能及内存数据将在 950PR 环境开发完成并执行全量自验证后统一回填至最终交付件与报告中。

## 兼容性分析

新增 `aclsparseCgpsvInterleavedBatch` 与 `aclsparseCgpsvInterleavedBatch_bufferSizeExt` 两个 C 接口，不改变既有 `aclsparseSgpsvInterleavedBatch` 的函数签名、ABI 行为与已有测试用例；开发完成后回归原有 `gpsv_interleaved_batch` 实数单测以保证零退化。
