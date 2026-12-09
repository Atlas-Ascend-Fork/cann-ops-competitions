# aclsparseCgpsvInterleavedBatch 算子设计文档（Ascend 950）

团队及开发者：Qianqiuer。设计日期：2026-12-09。

# 需求背景（required）

## 需求来源

本设计依据 12 月社区任务书 `aclsparseCgpsvInterleavedBatch_950_task_doc.md` 及随附验收工程 `test_cases/`（含 `test_cases/README.md`、`accuracy_fixed_200.json`、`accuracy.yaml`、`official_performance.json`、`performance/gpu_performance_cgpsvInterLeavedBatch.csv` 与 `acceptance_common/`）。任务目标是在昇腾稀疏算子库 [cann/ops-sparse](https://gitcode.com/cann/ops-sparse) 中，对标 CUDA Toolkit 12.6.3 cuSPARSE 接口 `cusparseCgpsvInterleavedBatch_bufferSizeExt` 与 `cusparseCgpsvInterleavedBatch`，完成 Ascend 950 平台 `complex64` 交错批量五对角线性方程组 QR 求解算子的设计、实现、官方 ATK 精度与性能/内存自验，以及源码合规合入。

本文档为算子开发前提交至竞赛仓 `04_tasks/01_community-task-2026/tasklist/12月社区任务-aclsparseCgpsvInterleavedBatch算子开发(950)/Qianqiuer/docs/design.md` 的技术设计方案，不包含任何未经实机验证的测试结果或性能数字。

## 背景介绍

### 应用场景与计算价值

五对角带状线性系统常见于一维高阶有限差分、紧致差分格式、窄带样条插值以及科学机器学习（SciML）中的隐式物理更新模块。在批量求解多个独立五对角系统 $A^{(b)} x^{(b)} = \text{rhs}^{(b)}$ 时，采用按行交错（row-major interleaved）内存布局 `[m, batchCount]`，将同一网格行下标跨所有样本的数据连续排布，能够使多样本求解线程以合并访存访问同一行对角元素，避免将窄带矩阵展开为 $m \times m$ 稠密矩阵带来的存储与计算放大。固定选用基于复数酉 Givens 旋转的 QR 分解算法（`algo=0`），可在无需行主元交换破坏带状结构的前提下保持良好数值稳定性。

### ops-sparse 代码仓基线核查

基于 `cann/ops-sparse` 主干提交 `cf568b67` 核查，仓内现有基础设施与同族算子模式如下：

1. **公共头文件与状态码体系（`include/cann_ops_sparse.h`）**：
   - 已定义完整状态码枚举 `aclsparseStatus_t`（包含 `ACL_SPARSE_STATUS_SUCCESS`、`ACL_SPARSE_STATUS_NOT_INITIALIZED`、`ACL_SPARSE_STATUS_ALLOC_FAILED`、`ACL_SPARSE_STATUS_INVALID_VALUE`、`ACL_SPARSE_STATUS_ARCH_MISMATCH`、`ACL_SPARSE_STATUS_EXECUTION_FAILED`、`ACL_SPARSE_STATUS_INTERNAL_ERROR`、`ACL_SPARSE_STATUS_NOT_SUPPORTED`、`ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`、`ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`）；
   - 已定义单精度复数结构体 `aclsparseComplex { float x; float y; }`（L205-208）及别名 `typedef aclsparseComplex aclsparseComplex_t;`（L217，供 `aclsparseCgtsv2` 复用）；
   - 已声明 FP32 五对角接口 `aclsparseSgpsvInterleavedBatch` 与 `aclsparseSgpsvInterleavedBatch_bufferSizeExt`（L2211-2234），尚未声明 `aclsparseComplex64`、`aclsparseCgpsvInterleavedBatch` 及 `aclsparseCgpsvInterleavedBatch_bufferSizeExt`。
2. **五对角同族实现（`sparse/gpsv_interleaved_batch/`）**：
   - 已有 `arch35/` 目录（`gpsv_interleaved_batch_host.cpp`、`gpsv_interleaved_batch_kernel.cpp`、`gpsv_interleaved_batch_kernel.h`、`gpsv_interleaved_batch_tiling_data.h`）及 `README.md`、`README_en.md`，实现 FP32 `aclsparseSgpsvInterleavedBatch`（`algo=0` Givens QR，SIMT 32 线程/块，128B 对齐 workspace）。
   - 该目录当前无非 `arch35` 架构兜底文件；既有 FP32 版工作区按全批量 `5 * align_up(m * batchCount) * 4` 字节分配，若直接套用到 `complex64` 大批量内存专项（`m=4096, batchCount=4096`）将需要 `640 MiB` 工作区，超出 950PR `112 MiB` L2 容量，必须在 `Cgpsv` 中改用有界活跃槽位复用策略。
3. **复数窄带求解先例（`sparse/cgtsv2/`）**：
   - 采用公共校验入口 `cgtsv2_api.cpp` + 后端接口 `cgtsv2_backend.h` + 非支持架构兜底 `cgtsv2_unsupported.cpp` + 架构目录 `arch35/` 的分层模式；
   - `arch35/` 通过有界并发槽位复用控制工作区上界、使用 Smith 复数除法避免分母平方溢出、使用 64 位地址跨度安全检查（`IsAddressSpanRepresentable` / `CheckedMultiply`），并在根 `CMakeLists.txt` 中仅为对应 kernel 源文件设置 `-ffp-contract=off -fno-fast-math`。
4. **构建与测试体系（`CMakeLists.txt`、`sparse/CMakeLists.txt`、`cmake/test.cmake`）**：
   - `sparse/CMakeLists.txt` 按 `SOC_ARCH_DIRS` 自动收集 `arch35`（`ascend950*` -> `dav-3510`）源文件并过滤其他架构目录；
   - 根 `CMakeLists.txt` 在 Debug 配置下启用 `-ftrapv` 捕获有符号整数溢出，且在编译参数中禁止对混合 SIMD/SIMT 核函数全局传 `--enable-simt`；
   - `test/gpsv_interleaved_batch/` 已有 FP32 GTest/CSV 用例，`test/cgtsv2/` 提供独立的 `complex64` 测试组织范式。

# 需求分析（required）

## 需求描述

在 `cann/ops-sparse` 仓库中实现 `complex64` 交错批量五对角线性方程组 QR 求解接口 `aclsparseCgpsvInterleavedBatch_bufferSizeExt` 与 `aclsparseCgpsvInterleavedBatch`，面向 Ascend 950PR 与 Ascend 950DT（`arch35` / `dav-3510`）运行，并在 950PR 上完成官方 ATK 精度、cuSPARSE 12.6.3 性能对标与内存正式验收。

公共接口原型如下：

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

核心需求约束：

- **公共复数 ABI 与头文件统一**：提供大小 8 字节、实虚部分别位于偏移 0 与 4 字节的 `aclsparseComplex64`，与仓内既有 `aclsparseComplex` 类型体系保持一致并提供编译期布局断言与 C/C++ ABI 兼容测试；
- **算法与数值路径**：仅支持 `algo=0`（复数 Givens 旋转 QR 分解 + 后向回代）；Givens 模长计算使用指数防溢出缩放与开方/`hypot`，复数除法使用 Smith 分情况缩放算法；
- **布局与读写契约**：`ds, dl, d, du, dw, x` 均为设备端 `complex64` 交错数组，逻辑形状 `[m, batchCount]`，元素 `(i, b)` 位于 `i * batchCount + b`；`ds, dl, d, du, dw` 求解前后保持逐位不变，`x` 输入 RHS 并原地覆盖为解向量；
- **合法范围与非法拒绝**：支持 `1 <= m <= INT_MAX`、`1 <= batchCount <= INT_MAX`（受 64 位地址跨度、workspace 字节溢出及设备可用内存约束）；显式拒绝非 `algo=0`、`m < 1`、`batchCount < 1`、空指针、无效 handle/设备不一致、128 字节未对齐 `pBuffer`、`x`/系数/`pBuffer` 非法内存重叠与尺寸乘法溢出；
- **异步与并发语义**：绑定 `handle` 关联 stream 异步下发，接口内禁止添加全设备或全流同步；不同调用使用独立 `x` 与 `pBuffer` 时支持同流顺序或跨流并发执行。

## 需求拆解

| 维度 | 拆解项 | 设计目标与实现边界 |
| --- | --- | --- |
| 接口与公共 ABI | `aclsparseComplex64` 与双接口导出 | 在 `include/cann_ops_sparse.h` 对齐复用 `aclsparseComplex`（8B、`alignof == 4`、偏移 0/4），补齐 `aclsparseComplex64` 声明与双 API Doxygen 注释；保持已有 `Sgpsv`/`Cgtsv2` 零回归 |
| Host 校验链 | 确定性校验顺序与错误归类 | 严格按 `handle -> pBufferSizeInBytes -> algo -> m/batchCount -> 64位溢出 -> 设备/平台 -> 数据指针/对齐/跨度/重叠` 校验，区分 `HANDLE_IS_NULLPTR`、`INVALID_VALUE`、`NOT_SUPPORTED`、`NOT_INITIALIZED`、`INTERNAL_ERROR`、`EXECUTION_FAILED` |
| 复数 QR 数值核 | 指数缩放 Givens + Smith 除法 | 实系数 $c \in \mathbb{R}_{\ge 0}$ 与复系数 $s \in \mathbb{C}$ 组成酉变换 $G$，利用带宽-2 结构零不变式减少运算量；寄存器缓存活跃两行状态 `RowState`；回代采用 Smith 复数除法并保留 IEEE-754 零/非有限语义 |
| 有界 Workspace | 活跃槽位复用 + L2 片上驻留 | 采用有界并发槽位上限 `wsSlots = min(batchCount, min(512, floor(96 MiB / (40*m))))`，`m=1` 返回 `0`；所有验收规模下 workspace 均不超过 `80 MiB`（低于 `112 MiB` L2 参考容量），支持 `> 500 MiB` 内存路由 2 |
| 多核调度与性能 | 全 AIV 核负载均衡 + 64b 访存 | 按 `numBlocks = min(aivCoreNum, activeSlots)` 与 `threadsPerBlock = CeilDiv(activeSlots, numBlocks)` 分配网格，消除固定 32 线程块导致小批量仅占单核的问题；64 位单次读写与增量步长寻址冲刺 203 例 `GPU/NPU >= 0.3` |
| 工程与验收体系 | 仓内 UT/ST + 官方 ATK 闭环 | 源码并入 `sparse/gpsv_interleaved_batch/`，新增 `test/cgpsv_interleaved_batch/` C/C++ UT/ST 与非 950 兜底；通过独立 `DECEMBER_NPU_ADAPTER` 衔接 `test_cases/` 完成 ATK 200+800 精度、203 性能与内存自验 |

# 详细设计（required）

## 算子分析

### 数学定义与交错布局

给定批次数 `batchCount >= 1` 与系统阶数 `m >= 1`，第 $b \in [0, \text{batchCount})$ 组 $m \times m$ 复数五对角线性方程组 $A^{(b)} x^{(b)} = \text{rhs}^{(b)}$ 由五条复数对角线向量定义，其中物理存储按 `[m, batchCount]` 行主序交错排布，逻辑坐标 `(i, b)` 映射至物理下标 `idx = i * batchCount + b`（使用 `int64_t` 计算避免溢出）：

$$
A^{(b)}_{i, j} =
\begin{cases}
\text{ds}[i \cdot \text{batchCount} + b], & j = i - 2 \quad (2 \le i < m) \\
\text{dl}[i \cdot \text{batchCount} + b], & j = i - 1 \quad (1 \le i < m) \\
\text{d}[i \cdot \text{batchCount} + b],  & j = i     \quad (0 \le i < m) \\
\text{du}[i \cdot \text{batchCount} + b], & j = i + 1 \quad (0 \le i < m - 1) \\
\text{dw}[i \cdot \text{batchCount} + b], & j = i + 2 \quad (0 \le i < m - 2) \\
0,                                        & |i - j| > 2
\end{cases}
$$

调用方须遵守越界位置置零契约：

- 当 $m \ge 1$ 时，`dl[0, b] = 0`、`ds[0, b] = 0`、`du[m - 1, b] = 0`、`dw[m - 1, b] = 0`；
- 当 $m \ge 2$ 时，额外有 `ds[1, b] = 0`、`dw[m - 2, b] = 0`。

计算完成后，原 `ds, dl, d, du, dw` 缓冲区保持逐位不变，原输入 `x[i * batchCount + b]`（承载 $\text{rhs}^{(b)}_i$）被原地覆写为解 $x^{(b)}_i$。

### 公共复数 ABI 兼容性分析

任务书 §2.2 给出 `aclsparseComplex64` 为 `{float real; float imag;}`（8 字节、偏移 0/4），同时 §2.3 明确规定「接口名称及 ABI 须与公共库实际类型体系一致；如公共头已存在统一类型或状态码，应复用并补充兼容测试，不能在私有测试头中伪造声明」。

核查 `include/cann_ops_sparse.h`（L205-217）可见，公共头已存在 binary-compatible 的复数结构：

```c
typedef struct aclsparseComplex {
    float x;
    float y;
} aclsparseComplex;

typedef aclsparseComplex aclsparseComplex_t;
```

该结构大小为 8 字节、对齐为 4 字节、`x`（实部）偏移 0、`y`（虚部）偏移 4，与 `cuComplex` 及 `{float real; float imag;}` 的二进制内存布局完全一致（同仓 `aclsparseCgtsv2` 即直接复用 `aclsparseComplex_t`）。为同时满足「不重复定义互不兼容的第二套 C 结构体」与「任务书指定类型名 `aclsparseComplex64`」两项要求，设计采用以下方案：

1. 在 `include/cann_ops_sparse.h` 中复用 `aclsparseComplex` 的公共定义，新增 `typedef aclsparseComplex aclsparseComplex64;`，不引入字段顺序或对齐属性不同的新结构体（避免并行 PR 定义冲突导致的 ABI 分裂）；
2. 关于成员命名（`x/y` vs `real/imag`）：若项目编译器 flags 与 CodeCheck 静态检查允许 C11/C++11 匿名结构体联合（`union { struct { float x; float y; }; struct { float real; float imag; }; }`）且对既有 `-Wall` 无告警，则在保持 ABI 完全不变的前提下同时兼容 `.x/.y` 与 `.real/.imag` 源码访问；若目标仓编译选项（如 `-Wpedantic`）或 CodeCheck 禁止匿名结构体，则沿用 `sparse/cgtsv2/README.md` 的评审先例，保留 `{ float x; float y; }` 成员并使用 `typedef aclsparseComplex aclsparseComplex64;`；
3. 在 `test/cgpsv_interleaved_batch/` 中直接 `#include "cann_ops_sparse.h"` 编写 C 与 C++17 编译期/运行期 ABI 测试，执行 `static_assert` 检查 `sizeof(aclsparseComplex64) == 8`、`alignof(aclsparseComplex64) == 4`、字段偏移 `0/4`、`std::is_standard_layout`、`std::is_trivially_copyable`，以及与 `aclsparseComplex`、`float[2]` 的二进制兼容转换。

### 复数 Givens 旋转 QR 与 Smith 除法数值算法

#### 1. 复数酉 Givens 旋转（GpsvComplexGivens）

对任意两个复数分量 $a$（主元）与 $b$（待消去下对角元素），构造函数 $G = \begin{pmatrix} c & s \\ -\bar{s} & c \end{pmatrix}$ 满足 $G^H G = I_2$ 且将向量 $\begin{pmatrix} a \\ b \end{pmatrix}$ 旋转为 $\begin{pmatrix} d' \\ 0 \end{pmatrix}$：

- 若 $a$ 与 $b$ 的四个实虚分量绝对值最大值 $\text{scale} = \max(|a_r|, |a_i|, |b_r|, |b_i|) == 0$：返回恒等旋转 $c = 1.0\text{f}$，$s = (0, 0)$，$d' = (0, 0)$，确保零旋转不引入额外舍入或除以零；
- 若 $\text{scale}$ 为有限正数：按 FP32 二进制指数（clamping exponent 至 $[1, 253]$，复用 `gpsv_interleaved_batch_kernel.cpp` 的纯幂次缩放思路）构造精确 2 的幂次缩放因子 `scaleUp` 与 `scaleDown`，将 $(a_r, a_i, b_r, b_i)$ 同步缩放到安全范围 $[-4, 4]$ 内，彻底避免中间平方项 $|a|^2 + |b|^2$ 在极端数值（近 `FLT_MAX` 或次正规数）下溢出或下溢：
  $$r_{\text{sc}} = \sqrt{|a_{\text{sc}}|^2 + |b_{\text{sc}}|^2}, \quad \text{invR}_{\text{sc}} = \frac{1}{r_{\text{sc}}}$$
  - 当 $|a_{\text{sc}}| == 0$ 时：$c = 0.0\text{f}$，$s = \overline{b_{\text{sc}}} \cdot \text{invR}_{\text{sc}}$，$d' = (\text{scaleDown} \cdot r_{\text{sc}}, 0.0\text{f})$；
  - 当 $|a_{\text{sc}}| > 0$ 时：$|a_{\text{sc}}| = \sqrt{a_{r,\text{sc}}^2 + a_{i,\text{sc}}^2}$，单位相位 $\alpha = a_{\text{sc}} / |a_{\text{sc}}|$，$c = |a_{\text{sc}}| \cdot \text{invR}_{\text{sc}} \in \mathbb{R}_{\ge 0}$，$s = \alpha \cdot \overline{b_{\text{sc}}} \cdot \text{invR}_{\text{sc}} \in \mathbb{C}$，$d' = \alpha \cdot (\text{scaleDown} \cdot r_{\text{sc}})$；
- 若 $\text{scale}$ 非有限（`NaN`/`Inf`）：跳过幂次指数裁剪缩放循环，按标准 `hypotf`/IEEE 规则处理，防止死循环或 `0 * Inf` 异常污染正常分量。

行变换公式统一为（与 `acceptance_common/banded.py` 的复数 QR 语义一致）：

```text
new_upper = c * upper + s * below
new_below = -conj(s) * upper + c * below
```

注意 $c$ 为纯实数，因此 `c * z` 只需 2 次实数乘法而非 4 次，相比通用复数乘法可减少近一半的旋转乘法指令。

#### 2. 五对角 QR 前向消元与结构零不变式

- **$m = 1$**：无需工作区与旋转，直接执行单点 Smith 复数除法 $x[b] = \text{rhs}[b] / d[b]$。
- **$m = 2$**：仅在第 $(0, 1)$ 行执行 1 次 Givens 旋转消去 $\text{dl}[1]$，将上三角因子 $R$ 的 `d'[0..1], du'[0..1], dw'[0..1]` 写入工作区（或直接保留于寄存器）并更新 $b'[0..1]$，随后回代求解。
- **$m \ge 3$**：
  - 预剥离第 $1$ 行：因 $\text{ds}[1] = 0$，仅对行 $(0, 1)$ 执行一次旋转消去 $\text{dl}[1]$，生成初始两行活跃状态寄存器 `r_p2`（对应第 $0$ 行）与 `r_p1`（对应第 $1$ 行）；
  - 主循环 $i = 2 \dots m - 1$：
    - **Step 1**：对 `r_p2`（第 $i-2$ 行）与当前读入的第 $i$ 行执行旋转消除 $\text{ds}[i]$，完成第 $i-2$ 行的最终化，将 $R$ 的 5 条上对角线 `d'[i-2], du'[i-2], dw'[i-2], d4'[i-2], d5'[i-2]` 一次性写入对应槽位工作区，并将更新后的 $b'[i-2]$ 写回 `x`；
    - **Step 2**：对 `r_p1`（第 $i-1$ 行）与更新后的第 $i$ 行执行旋转消除 $\text{dl}[i]$，生成下一轮的 `r_p2`（原 `r_p1`）与 `r_p1`（原第 $i$ 行），全程保持在寄存器内流转，不经过工作区 GM 反复读写。
  - **带宽-2 结构零不变式**：由带状填充规律可知，进入 Step 1 时恒有 `r_p2.d5 == 0`；进入 Step 2 时恒有 `r_p1.d4 == 0` 且 `r_p1.d5 == 0`。利用该不变式可省略每步 4 组恒为零的复数乘加运算，进一步降低寄存器占用与算术延迟。
  - 循环结束后将最后两行 `r_p2`（$m-2$）与 `r_p1`（$m-1$）的 `d', du', dw'` 及 `b'` 落盘（$m-2$ 与 $m-1$ 行回代不读取 `d4', d5'`）。

#### 3. 后向回代与 Smith 复数除法

从 $i = m - 1$ 递减至 $0$ 依次求解（用寄存器滚动维护 $x_{i+1}, x_{i+2}, x_{i+3}, x_{i+4}$）：

$$x[i] = \frac{b'[i] - \text{du}'[i] x_{i+1} - \text{dw}'[i] x_{i+2} - \text{d4}'[i] x_{i+3} - \text{d5}'[i] x_{i+4}}{\text{d}'[i]}$$

对最后一步复数除法 $z = a / b$ 实现标准 Smith 算法（参考 `cgtsv2_kernel.cpp` 并结合 `fmaf`）：

1. 若输入分子有限且除数实轴/虚轴严格为零（`b.imag == 0` 或 `b.real == 0`），直接执行单分量除并保持 IEEE-754 零除数符号与 `Inf`/`NaN` 语义；
2. 当 $|b_r| \ge |b_i|$ 时，令 $r = b_i / b_r$，缩放分母 $\text{den} = \text{fmaf}(b_i, r, b_r)$，计算实部 $(a_r + a_i r)/\text{den}$、虚部 $(a_i - a_r r)/\text{den}$；
3. 当 $|b_i| > |b_r|$ 时，令 $r = b_r / b_i$，缩放分母 $\text{den} = \text{fmaf}(b_r, r, b_i)$，计算实部 $(a_r r + a_i)/\text{den}$、虚部 $(a_i r - a_r)/\text{den}$；
4. 若 $\text{den} == 0$（如奇异系统主元为 0），按分子是否为 0/`NaN` 与异号表征准确输出 `NaN` 或带符号 `±Inf`，保证特殊值与奇异用例的分类可诊断性。

### 访存复杂度与 GPU 标杆性能剖析

统计任务随包 `test_cases/performance/gpu_performance_cgpsvInterLeavedBatch.csv`（203 条 cuSPARSE 12.6.3 实测数据），各阶数 $m$ 的 GPU Kernel 中位数分布及对应 NPU 验收上限（`GPU / 0.3`）如下：

| 阶数 $m$ | 用例数 | `batchCount` 范围 | GPU Kernel 中位数（us） | NPU 目标上限（us，`GPU / 0.3`） | 代表点 |
| --- | ---: | --- | --- | --- | --- |
| `31` | 25 | `1 ~ 64` | `19.904 ~ 20.511` | `66.35 ~ 68.37` | — |
| `63` | 25 | `1 ~ 64` | `40.064 ~ 43.633` | `133.55 ~ 145.44` | — |
| `127` | 25 | `1 ~ 32` | `81.808 ~ 91.298` | `272.70 ~ 304.33` | — |
| `257` | 25 | `1 ~ 64` | `165.377 ~ 195.268` | `551.26 ~ 650.89` | — |
| `511` | 25 | `1 ~ 64` | `328.329 ~ 389.208` | `1094.43 ~ 1297.36` | — |
| `1024` | 26 | `1 ~ 256` | `658.012 ~ 818.575` | `2193.37 ~ 2728.58` | `P-003` (`bc=256`: GPU `818.575`) |
| `2048` | 25 | `1 ~ 64` | `1315.668 ~ 1574.544` | `4385.56 ~ 5248.48` | — |
| `4096` | 26 | `1 ~ 64` | `2635.630 ~ 3158.840` | `8785.43 ~ 10529.47` | `P-001` (`bc=32`: GPU `3118.059`) |
| `16384` | 1 | `8` | `12612.156` | `42040.52` | `P-002` (`bc=8`: GPU `12612.156`) |

关键性能特征与瓶颈识别：

1. **串行行扫依赖主导延时**：单个 batch 内必须严格按 $i = 0 \dots m-1$ 顺序进行 Givens 旋转与 $m-1 \dots 0$ 回代，GPU 耗时基本与 $m$ 呈线性比例（约 `0.64 ~ 0.77 us/行`），在 $m=31$ 时核心预算仅约 `66 us`（包含启动开销在内每行需控制在 `~2 us` 以内）。因此单线程内减少 GM 访问、合并 64 位 `complex64` 读写、消去 64 位乘法寻址及简化实系数乘加至关重要；
2. **中等批量场景下的全芯片 AIV 核心利用率**：既有的 FP32 `aclsparseSgpsvInterleavedBatch` 采用固定 `kGpsvBatchPerBlock = 32` 与 `numBlocks = min(CeilDiv(batchCount, 32), aivCoreNum)`。在 `P-001`（`batchCount = 32`）下仅发射 **1 个 AIV 核**，在 `P-003`（`batchCount = 256`）下仅发射 **8 个 AIV 核**，导致绝大多数物理 AIV 核闲置。本设计将优先跨 AIV 核铺满 Block（`numBlocks = min(aivCoreNum, activeSlots)`），在同批规模下把核间并发与 L1/内存端口带宽利用提高至多核满载水平；
3. **小批量与长系统（`P-002`: `m=16384, bc=8`）单核吞吐**：当 `batchCount < aivCoreNum` 时，最多仅 `batchCount` 个核心工作，性能完全取决于单核每行迭代的指令发射、L2 命中率以及 GM 读写延迟。采用工作区总大小受限于 L2（`< 112 MiB`）且跨线程 slot 连续排布后，R 因子五条对角线可完整常驻 L2 缓存，消除回代阶段 HBM 读往返开销。

## 算子实现

### Host 侧参数校验与错误契约

#### 1. 校验顺序与错误码映射

Host 侧入口（`aclsparseCgpsvInterleavedBatch_bufferSizeExt` 与 `aclsparseCgpsvInterleavedBatch` 共用核心校验函数）严格按确定顺序拦截非法输入，所有检查均在访问任何设备内存或发射 Kernel 之前完成：

| 顺序 | 检查对象与条件 | 适用接口 | 返回状态码 |
| --- | --- | --- | --- |
| 1 | `handle == nullptr` | 查询 + 求解 | `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` |
| 2 | `aclsparseGetStream(handle, &stream)` 失败（无效签名或损坏句柄） | 查询 + 求解 | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 3 | `pBufferSizeInBytes == nullptr` | 仅查询 | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 4 | `algo < 0 \|\| algo > 2` | 查询 + 求解 | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 5 | `algo != 0`（`algo == 1 \|\| algo == 2`） | 查询 + 求解 | `ACL_SPARSE_STATUS_NOT_SUPPORTED` |
| 6 | `m < 1 \|\| batchCount < 1` | 查询 + 求解 | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 7 | `elems = m * batchCount`、`dataBytes = elems * 8` 或 workspace 字节计算溢出 `size_t` / `ptrdiff_t::max()` / `int64_t::max()` | 查询 + 求解 | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 8 | 当前 SoC 非 `arch35`（非 950 架构构建） | 求解（或查询） | `ACL_SPARSE_STATUS_ARCH_MISMATCH` / `NOT_SUPPORTED` |
| 9 | ACL 设备上下文未就绪（`aclrtGetDevice` 失败）或 `GetAivCoreCount() == 0` | 仅求解 | `ACL_SPARSE_STATUS_NOT_INITIALIZED` / `ACL_SPARSE_STATUS_INTERNAL_ERROR` |
| 10 | `ds, dl, d, du, dw, x` 任一为 `nullptr`，或 `[ptr, ptr + dataBytes)` 地址跨度回绕 `uintptr_t::max()` | 仅求解 | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 11 | `m > 1` 时，`pBuffer == nullptr`、`reinterpret_cast<uintptr_t>(pBuffer) % 128 != 0` 或 `[pBuffer, pBuffer + wsBytes)` 跨度回绕 | 仅求解 | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 12 | 非法别名重叠：`x` 与 `{ds, dl, d, du, dw}` 字节区间交叠；或 `m > 1` 时 `pBuffer` 与 `{ds, dl, d, du, dw, x}` 字节区间交叠 | 仅求解 | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 13 | Kernel 入队前清错（`aclrtGetLastError`）+ 入队后检查（`aclrtPeekAtLastError` != `ACL_SUCCESS`） | 仅求解 | `ACL_SPARSE_STATUS_EXECUTION_FAILED` |

注：`bufferSizeExt` 不解引用 `ds, dl, d, du, dw, x` 设备数据指针（允许查询阶段传 `nullptr`，对齐 cuSPARSE 与仓内 `Sgpsv_bufferSizeExt` 契约）；资源分配失败（如调用方 `aclrtMalloc` 不足）由 ACL 运行时体现为 `ACL_ERROR_RT_MEMORY_ALLOCATION` 等错误，算子本身不在内部额外申请 `default_workspace`。

#### 2. 裸指针容量边界与并发约束说明

- **裸指针边界**：底层 C API 接收原始设备指针 `ds, dl, d, du, dw, x, pBuffer`，C 语言 ABI 无法向底层传递实际 `aclrtMalloc` 分配长度或物理边界；保证每个缓冲区容量不少于 `m * batchCount * 8` 字节（以及 `pBuffer` 不少于 `bufferSizeExt` 查询值）属调用方/上层封装责任。算子通过 64 位区间重叠与地址跨度回绕检测拦截可观测的非法别名与整型溢出，不声称能发现任意调用方越界指针；
- **并发与异步执行**：同一 `handle` 绑定的同一 stream 上连续调用天然保序；不同 `handle` 或不同 stream 并发调用时，只读系数数组 `{ds, dl, d, du, dw}` 可安全共享，但各自必须传入互不重叠的可写 `x` 与独立 `pBuffer`。Kernel 以异步方式发射至 `handle` 当前 stream，不引入 `aclrtSynchronizeStream` 或 `aclrtSynchronizeDevice`；异步执行期设备错误（如非法设备地址访存）由调用方在后续流同步或事件检查中捕获。

### Workspace 公式、L2 驻留设计与最大规模

#### 1. 有界活跃槽位 Workspace 公式

每个处于执行中的线程在求解单个 batch 时需要保存 $R$ 因子的 5 条上行对角线（`d', du', dw', d4', d5'`），每元素为 8 字节 `aclsparseComplex64`，即每个 `(行, 槽位)` 占 `40` 字节。由于每个线程在进入下一波次 `myBatch += activeSlots` 之前已经完整完成当前 batch 的前向消元与后向回代，上一批的 $R$ 因子可直接被同一槽位覆写复用。

定义确定性工作区计算函数（仅依赖于 `m`、`batchCount` 与 `algo=0`，不依赖运行时核数查询，确保 `bufferSizeExt` 与求解契约严格一致）：

- 常量参数：
  - `kWsAlignment = 128`（字节）
  - `kComplexBytes = sizeof(aclsparseComplex64) = 8`
  - `kWsDiagCount = 5`（`wsD, wsDU, wsDW, wsD4, wsD5`）
  - `kBytesPerRowSlot = kWsDiagCount * kComplexBytes = 40`
  - `kMaxWsSlots = 512`（确保在 `950PR` 全核满载下拥有充足跨核与 Warp 并发度）
  - `kOnChipBudgetBytes = 96 * 1024 * 1024 = 100,663,296` 字节（预留 16 MiB 安全裕量，低于 950PR 参考 L2 容量 `112 MiB = 117,440,512` 字节）
- 当 `m == 1` 时：`bufferSize = 0` 字节；
- 当 `m > 1` 时（全部采用 `uint64_t` / `size_t` 无溢出检查）：
  1. `slotBudget = max<size_t>(1, kOnChipBudgetBytes / (kBytesPerRowSlot * static_cast<size_t>(m)))`
  2. `wsSlots = min<size_t>(static_cast<size_t>(batchCount), min<size_t>(kMaxWsSlots, slotBudget))`
  3. `segElems = static_cast<size_t>(m) * wsSlots`
  4. `segBytes = align_up(segElems * kComplexBytes, kWsAlignment)`
  5. `bufferSize = kWsDiagCount * segBytes`

工作区采用按槽位交错分段排布：`ws[diag][row * wsSlots + slot]`（或内核启动传入实际 `activeSlots <= wsSlots`，按 `row * activeSlots + slot` 索引，由于 `m * activeSlots * 8 <= segBytes`，绝不越界）。相邻线程 `slot` 与 `slot + 1` 访问连续的 8 字节复数地址，实现高合并度访存与 L2 缓存行高效利用。

#### 2. 各验收规模与极限规模 Workspace 预算表

| 用例 / 场景 | `m` / `batchCount` | 输入输出总量（`48*m*bc`） | `wsSlots` | Workspace 大小 | 占 112 MiB L2 比例 |
| --- | --- | ---: | ---: | ---: | ---: |
| 最小边界 | `1 / 1` | `48 B` | `0` | `0 B` | `0.00%` |
| `ACC-001` | `7 / 3` | `1,008 B` | `3` | `1,280 B` | `< 0.01%` |
| `ACC-002` | `1023 / 16` | `785,664 B`（`0.75 MiB`） | `16` | `655,360 B`（`0.63 MiB`） | `0.56%` |
| `ACC-003` | `257 / 64` | `789,504 B`（`0.75 MiB`） | `64` | `657,920 B`（`0.63 MiB`） | `0.56%` |
| `P-001` | `4096 / 32` | `6,291,456 B`（`6.00 MiB`） | `32` | `5,242,880 B`（`5.00 MiB`） | `4.46%` |
| `P-002` | `16384 / 8` | `6,291,456 B`（`6.00 MiB`） | `8` | `5,242,880 B`（`5.00 MiB`） | `4.46%` |
| `P-003` | `1024 / 256` | `12,582,912 B`（`12.00 MiB`） | `256` | `10,485,760 B`（`10.00 MiB`） | `8.93%` |
| `MEM-001`（`> 500 MiB`） | `4096 / 4096` | `805,306,368 B`（`768.00 MiB`） | `512` | `83,886,080 B`（`80.00 MiB`） | `71.43%` |

- **全验收规模上界**：在官方 200 固定 + 800 随机精度、203 性能及 `MEM-001` 全部规模下，Workspace 上界为 **`80.00 MiB`（`83,886,080` 字节）**，严格低于 `112 MiB`（`117,440,512` 字节）参考 L2 容量；验收时将通过 `ACL_DEV_ATTR_L2_CACHE_SIZE` 实测设备 L2 容量并结合内存访问/profiler 数据证明 `wsD..wsD5` 在片上安全驻留；
- **最大合法规模与内部临时分配**：单数组 `m * batchCount * 8` 受 64 位 `ptrdiff_t::max()` 约束（要求 `m * batchCount <= (2^63 - 1) / 8` 且不超过设备可用 HBM），`m * 40 <= 96 MiB`（即 `m <= 2,516,582`）时全系列均保持片上工作区预算内；更大 `m` 退化为 `wsSlots = 1` 直到触达 `ptrdiff_t` / HBM 上限。算子内部临时设备分配恒为 **`0` 字节**。

### Kernel 侧设计（Ascend 950 / `arch35` / `dav-3510`）

#### 1. Tiling 与多核自适应网格调度

```cpp
struct CgpsvInterleavedBatchTilingData {
    int32_t m;
    int32_t batchCount;
    uint32_t activeSlots;
    uint32_t threadsPerBlock;
    int64_t wsSegElems;   // 单个 R 对角线分段容量（单位：aclsparseComplex64 元素数）
};
```

Host 侧动态查询 `aivCoreNum = GetAivCoreCount()`（若 `m == 1`，可简化为按 `min(aivCoreNum, batchCount)` 铺满核心、`threadsPerBlock = min(32u, CeilDiv(batchCount, numBlocks))`）：

- 设单核最大 SIMT 线程上限 `kMaxThreadsPerBlock = 32u`（若实测 `16`/`64` 对特定高批量场景更优，将在 950PR 上结合寄存器压力测试调优）；
- `activeSlots = min<uint32_t>(static_cast<uint32_t>(wsSlots), aivCoreNum * kMaxThreadsPerBlock)`；
- `numBlocks = min(aivCoreNum, activeSlots)`；
- `threadsPerBlock = CeilDiv(activeSlots, numBlocks)`；
- Kernel 入口内：`uint32_t tid = blockIdx.x * threadsPerBlock + threadIdx.x; if (tid >= activeSlots) { return; }`。

对比 `Sgpsv` 固定 `kGpsvBatchPerBlock = 32` 的效果：

- `P-001`（`batchCount = 32`）：`numBlocks` 从 `1` 提升至 `min(aivCoreNum, 32)`（如 32 核满载，每核处理 1 个 batch），消除 31 核闲置；
- `P-002`（`batchCount = 8`）：`numBlocks = 8, threadsPerBlock = 1`，8 核并行各算 1 组；
- `P-003`（`batchCount = 256`）：`numBlocks = min(aivCoreNum, 256)`（如 32 核每核 8 线程），全部 AIV 核同时完成单波次求解；
- `MEM-001`（`batchCount = 4096`）：`activeSlots = 512`，32 核每核 16 线程以 8 个波次循环覆盖全部 4096 组，相邻批互不干扰。

#### 2. Kernel 执行流水与数值保护细节

采用 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)` 与 `__simt_vf__` 混合编译模型：

1. **向量化 64 位读写**：将 `__gm__` 指针按 `aclsparseComplex64`（等价 `float2` / 8 字节）单条指令读写，避免拆成两次 32 位事务，降低访存指令发射密度；
2. **增量寻址取代循环内 64 位乘法**：`inIdx` 初始为 `static_cast<int64_t>(row) * batchCount + myBatch`，每步迭代仅执行 `inIdx += batchCount`（前向）与 `inIdx -= batchCount`（后向）；`wsIdx` 初始为 `static_cast<int64_t>(row) * activeSlots + slot`，每步仅做 `wsIdx += activeSlots` / `wsIdx -= activeSlots`；
3. **精细编译契约**：在根 `CMakeLists.txt` 中仅为 `cgpsv_interleaved_batch_kernel.cpp` 单文件追加 `-ffp-contract=off -fno-fast-math`（对齐 `cgtsv2_kernel.cpp` 并坚持不改动全仓编译策略），保障显式 `fmaf` 融合与标准 IEEE-754 舍入语义；
4. **批次隔离与异常传播**：每个线程仅读写归属自身 `myBatch` 的 `x` 元素与归属自身 `slot` 的 `ws` 槽位，无任何跨线程共享状态或 `SyncAll`。当第 0 组处于 `nan_rhs`、`inf_rhs` 或 `singular`（全零矩阵）时，第 `1 .. batchCount-1` 组解保持全精度数值正确。

### 工程组织与构建适配

参照 `cann/ops-sparse` 仓 `sparse/gpsv_interleaved_batch/` 与 `sparse/cgtsv2/` 约定，规划变更文件清单如下（本设计 PR 仅提交 `design.md`，源码文件待设计评审通过后实施）：

```text
ops-sparse/
├── include/
│   └── cann_ops_sparse.h                                      # 新增 aclsparseComplex64 及双 C API 声明
├── CMakeLists.txt                                             # 仅为 cgpsv_interleaved_batch_kernel.cpp 添加 fp-contract=off
├── README.md                                                  # 「算子支持情况」表补充 Cgpsv 说明
├── docs/zh/api_list.md                                        # 「算子 API」表与详情新增 Cgpsv 条目
├── sparse/
│   └── gpsv_interleaved_batch/
│       ├── README.md / README_en.md                           # 补充 aclsparseCgpsvInterleavedBatch 说明与支持表
│       ├── cgpsv_interleaved_batch_api.cpp                    # 公共参数校验与平台分发（参考 cgtsv2_api.cpp）
│       ├── cgpsv_interleaved_batch_backend.h                  # Host/Arch 内部接口及 workspace 公式
│       ├── cgpsv_interleaved_batch_unsupported.cpp            # 非 arch35 架构兜底（返回 ARCH_MISMATCH / NOT_SUPPORTED）
│       └── arch35/
│           ├── cgpsv_interleaved_batch_host.cpp               # 950 AIV 分核调度与 clear-then-launch-then-peek
│           ├── cgpsv_interleaved_batch_kernel.h               # kernel_do 声明
│           ├── cgpsv_interleaved_batch_tiling_data.h          # CgpsvInterleavedBatchTilingData
│           └── cgpsv_interleaved_batch_kernel.cpp             # SIMT Complex Givens QR + Smith 除法核函数
└── test/
    └── cgpsv_interleaved_batch/
        ├── CMakeLists.txt                                     # 注册独立 C++ GTest 与 C ABI 测试目标
        ├── cgpsv_interleaved_batch_golden.h                   # 独立 complex128 Givens QR Golden（测试侧）
        ├── host/
        │   └── cgpsv_abi_c_test.c                             # 纯 C 编译 ABI 布局、sizeof/offsetof 与非支持架构测试
        └── arch35/
            └── cgpsv_interleaved_batch_test.cpp               # UT/ST（边界、溢出、对齐、别名、异步、并发、ACC-001~003）
```

构建与验证命令：

```bash
# 独立构建并运行 aclsparseCgpsvInterleavedBatch UT/ST（Ascend 950PR）
bash build.sh --ops=cgpsv_interleaved_batch --soc=ascend950pr --run --device=0

# 回归既有 FP32 SgpsvInterleavedBatch 确保零破坏
bash build.sh --ops=gpsv_interleaved_batch --soc=ascend950pr --run --device=0

# 非 950 架构构建检查（验证符号导出与 ARCH_MISMATCH/NOT_SUPPORTED 拒绝）
bash build.sh --ops=cgpsv_interleaved_batch --soc=ascend910b3
```

所有新增源文件统一使用 2026 Huawei CANN Open Software License Agreement Version 2.0 许可证头，公共头文件禁止全局 `using namespace`。

## 支持硬件

| 硬件系列 | 架构目录 | 支持状态 | 说明 |
| --- | --- | :---: | --- |
| Ascend 950PR 系列 | `arch35`（`dav-3510`） | √ | 主开发与正式验收平台（功能、精度、性能、内存全部在 950PR 实测） |
| Ascend 950DT 系列 | `arch35`（`dav-3510`） | √ | 共享 `arch35` 源码实现；实际验证状态在验收报告中如实单独标注 |
| Atlas A2 / A3 训练与推理系列 | `arch22` | × | 不在本任务支持范围；构建期经 `unsupported` 桩拒绝并返回不支持/架构不匹配 |
| Atlas 200I/500 A2 及历史系列（310P 等） | `arch20` / 其他 | × | 不在本任务支持范围 |

## 算子约束限制

| 约束维度 | 具体限制与设计处理 |
| --- | --- |
| 数据类型 | 输入输出固定为 `complex64`（`aclsparseComplex64`），不支持混合精度、实数重载或其他精度前缀 |
| 算法选项 | 仅支持 `algo=0`（QR/Givens）；`algo=1/2` 返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`，其余返回 `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 布局与边界 | 严格 row-major interleaved `[m, batchCount]`（`i * batchCount + b`）；不支持转置、非交错布局、分组变长、广播及多 RHS；越界位置 `ds[0..1], dl[0], du[m-1], dw[m-2..m-1]` 须由调用方置零 |
| 只读与原地语义 | `ds, dl, d, du, dw` 求解前后逐位不变；`x` 原地覆盖输出解；`x` 与系数、或 `pBuffer` 与输入输出不允许内存重叠 |
| Workspace 要求 | `m=1` 返回 0 字节；`m>1` 须提供非空、128 字节对齐且容量不小于 `bufferSizeExt` 的设备缓冲区 `pBuffer` |
| 数值条件与特殊输入 | 普通高精度验收要求输入非奇异且良态；奇异矩阵或含 `NaN`/`Inf` RHS 可能导致某些分量输出 `NaN`/`±Inf`，由专项诊断规则单列统计 |

# 可维可测分析

## 精度标准/性能标准

### 1. 精度与功能验收方案（官方 ATK 200 固定 + 800 随机）

严格使用 [官方 ATK](https://gitcode.com/AscendTest/ATK) 最新已发布 wheel（与 [混合容差标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) 对齐），通过环境变量 `DECEMBER_NPU_ADAPTER` 接入 NPU 原生 C API 适配模块：

- **独立 CPU Golden**：将相同 `complex64` 系数与 RHS 升维至 `complex128`，独立构造五对角矩阵并执行 `complex128` Givens QR 求解（`test_cases/acceptance_common/banded.py`），绝不复用被测 NPU Kernel 或同源码路径；
- **数值判定标准**：
  - `ordinary` 普通用例：实部与虚部分别检查，使用 `atol = rtol = 2^-13`（逐点满足 `abs(actual - golden) <= 2^-13 * (1 + abs(golden))`），通过元素比例 `>= 0.99`（以全元素为分母，同号无穷计入通过）；最大有限绝对误差不超过 `max(1e-2, 32 * ULP(g_low))`（`g_low` 为最大有限误差处 Golden 按 RNE 收窄至 float32 的值）；实虚任一分量失败则整例失败；
  - `special` 特殊值与诊断用例：`signed_zero` 要求全元素满足容差；`nan_rhs`、`inf_rhs`、`singular` 中第 0 组（异常批次）单列记录 NPU 返回状态、残差及 `NaN`/`±Inf`/有限值分类证据，同批次其余有效系统（`1 .. batchCount-1`）继续与 CPU Golden 比对并要求全量有限元素满足混合容差；
  - `invalid` 非法用例：验证按规范拒绝并返回预期状态码，且保护区间不被修改。
- **套件与代表用例覆盖**：
  - `test_cases/accuracy_fixed_200.json`（200 固定：160 ordinary + 32 special + 8 invalid，种子 `1240`，SHA256 `29849041c06592258321f7e76bb4c9396758956ae56b622f0c5130a03f471f93`）与 `test_cases/accuracy.yaml`（现场 ATK 生成 800 随机，50% `[-5, 5]` 均匀采样 + 50% `mean in [-5, 5], std in [0.1, 2]` 正态采样）；
  - 代表点：`ACC-001`（`m=7, batchCount=3`）、`ACC-002`（`m=1023, batchCount=16`）、`ACC-003`（`m=257, batchCount=64`）；
  - 专项残差与 UT/ST：逐组计算 `complex128` 残差 `||A * x - rhs0||_inf` 与归一化后向误差；覆盖 `m=1/2/3`、`batchCount=1`、多次重复调用前显式还原 RHS、handle/设备错误、溢出/未对齐/重叠 `pBuffer` 及同/跨 stream 并发隔离。

### 2. 性能验收方案（203 例 Frozen 清单）

- **测试基线**：直接读取冻结清单 `test_cases/official_performance.json`（203 条，`case_index = 0..202`），与 `test_cases/performance/gpu_performance_cgpsvInterLeavedBatch.csv` 的 CUDA 12.6.3 `cusparseCgpsvInterleavedBatch`（`algo=0`）实测数据逐例比对（禁止虚构或替换其他求解器）；
- **测量与判定口径**：
  - 每条执行至少 `10` 次预热（`--warmup 10`）与 `30` 次以上有效采样（`--repeat 50`），`reset` 还原 RHS 与输入在计时区间外完成；
  - 每次调用归并全部属于 solve 的 device kernel 耗时后取中位数作为主验收口径（Event 端到端作为辅助参考），校验输入 JSON SHA256 与逐例 `input_sha256` 完全一致；
  - **203 条逐例全部满足 `GPU solve Kernel median / NPU solve Kernel median >= 0.3`**（重点校验 `P-001` `3118.0585 us`、`P-002` `12612.1560 us`、`P-003` `818.5750 us` 及 `m=31` 短阶区）。

### 3. 内存验收方案

- 全规模记录准备完成基线（输入+输出+pBuffer）、执行期总峰值（含运行时与框架外真实 HBM 分配，不仅依赖框架分配器统计）及额外峰值（`peak - baseline <= max(16 MiB, 1.5 * GPU 额外峰值)`）；
- 对物理 I/O 超过 `500 MiB`（`524,288,000 B`）的大规模专项 `MEM-001`（`m=4096, batchCount=4096`，I/O `768 MiB`）：
  - 按任务书路线 2 验证工作区大小（`80 MiB <= min(112 MiB, 设备查询 L2 容量)`），附上 `ACL_DEV_ATTR_L2_CACHE_SIZE` 实测原始字节数、片上驻留/访存轨迹与内部零临时分配记录；同时同步汇报总峰值相比 GPU 峰值的比值以佐证路线 1。

## 兼容性分析

### 同族接口兼容性与交付边界

- **同族接口兼容性**：新增 `aclsparseCgpsvInterleavedBatch` 与 `aclsparseCgpsvInterleavedBatch_bufferSizeExt` 独立增量扩展 `cann_ops_sparse.h` 与 `sparse/gpsv_interleaved_batch/`，不修改既有 `aclsparseSgpsvInterleavedBatch` 或 `aclsparseCgtsv2` 的签名、结构体布局及运行时行为；
- **交付物边界分离**：上游 `cann/ops-sparse` PR 仅提交算子源码、公共头、构建注册、标准 C/C++ UT/ST 与长期维护的 `README.md` / `api_list.md`；官方 ATK 验收适配胶水、日志、Excel 报告及原始 trace 归档在任务验收目录 `task_submission/` 中，不混入正式代码仓。

### 主要技术风险与控制措施

| 风险项 | 影响范围 | 控制与缓解措施 |
| --- | --- | --- |
| `m=31` 超短系统下 `NPU <= 66.35 us` 裕量偏紧 | 性能验收（`case 0..199` 中 `m=31` 组） | 精简 Kernel Launch 参数体积、利用 64 位复数合并读写与增量步长、用实系数 `c` 减半乘法并利用带宽-2 结构零不变式降低寄存器压力；若端到端仍偏高，评估将 `m <= 31` 极小阶或小矩阵中间状态缓存在 UB 内的可行性 |
| `-ffp-contract=off` 下每个线程寄存器升高 | `threadsPerBlock` 并发度与占用率 | 将 `RowState`（12 个 float）和回代窗口 $x_{i+1..i+4}$（8 个 float）严格限制在最小生命周期内，通过 `kMaxThreadsPerBlock`（16 / 32 / 64）在 950PR 实测择优，必要时局部标量复用 |
| `aclsparseComplex64` 字段命名差异引发编译告警 | 公共头 ABI 与外部测试编译 | 实测 `cann/ops-sparse` Bisheng/GCC 编译标志下匿名联合与 `typedef aclsparseComplex aclsparseComplex64;` 的兼容性，并在设计评审及 C/C++ ABI 测试中闭环确认 |
| 奇异/非有限输入触发缩放死循环或跨 batch 污染 | 精度专项（`nan_rhs`/`inf_rhs`/`singular`） | 在 `GpsvComplexGivens` 显式加 `!isfinite(scale)` 与 `scale <= 0` 保护分支；严格一线程一槽位隔离，确保第 0 组异常绝不波及同 Warp 其余批次 |

# 参考资料

- [cann/ops-sparse 代码仓](https://gitcode.com/cann/ops-sparse)
- [ops-sparse 贡献指南](https://gitcode.com/cann/ops-sparse/blob/master/CONTRIBUTING.md)
- [生态算子混合容差标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)
- [官方 ATK 测试工具仓](https://gitcode.com/AscendTest/ATK)
- [Ascend C 开发文档](https://www.hiascend.com/document)
- [社区算子设计文档模板](https://gitcode.com/cann/cann-ops-competitions/blob/master/04_tasks/01_community-task-2026/resources/design_template.md)
