# aclsparseCgtsv2StridedBatch 算子设计文档（Ascend 950，arch35）

> 依据《aclsparseCgtsv2StridedBatch_950_task_doc.md》（2026-12 发布）编写。
> 代码交付仓：https://gitcode.com/cann/ops-sparse （实现目录 `sparse/cgtsv2_strided_batch/`，
> 测试目录 `test/cgtsv2_strided_batch/`）。

## 1. 需求背景（required）

### 1.1 需求来源

CANN 生态 12 月社区任务「aclsparseCgtsv2StridedBatch 算子开发（950）」。任务要求在
ops-sparse 仓为 Ascend 950PR / 950DT（DAV-3510，`arch35`）实现 complex64 批量三对角
线性方程组求解，对标 cuSPARSE（CUDA Toolkit 12.6.3）：

| 对标接口 | 语义 |
| --- | --- |
| `cusparseCgtsv2StridedBatch_bufferSizeExt` | 查询求解所需 workspace 字节数 |
| `cusparseCgtsv2StridedBatch` | 求解 `batchCount` 个独立三对角系统，解原位覆盖右端项 |

对第 `i` 个系统（`0 <= i < batchCount`）：

```text
A^(i) · x^(i) = b^(i)，A^(i) 为 m×m 复三对角矩阵
A^(i)[j][j-1] = dl^(i)[j]，A^(i)[j][j] = d^(i)[j]，A^(i)[j][j+1] = du^(i)[j]
边界契约：dl^(i)[0] = 0，du^(i)[m-1] = 0（算法不引用）
```

数组按“元素跨度”组织，而不是按字节跨度：

```text
arr^(i)[j] := arr_base[i * batchStride + j]，j ∈ [0, m)
x 输入为 b^(i)，求解后前 m 个元素原位写为解；batchStride > m 的填充区保持不变
dl / d / du 为只读输入，逐元素不变
```

### 1.2 背景介绍

#### 目标仓库现状分析

| 对象 | 现状 | 对本任务的影响 |
| --- | --- | --- |
| `include/cann_ops_sparse.h` | 已有 `aclsparseComplex`（`float x; float y;`）及别名 `aclsparseComplex_t`；无 `aclsparseComplex64` 和本任务接口声明 | 需要新增公共 complex64 类型与两条 C ABI 声明 |
| `sparse/gtsv2_strided_batch/arch35/` | FP32 批量三对角求先例，CR 算法；batchStride 对齐约束更严 | 可参考工程结构与 tiling 传递；其对齐契约不能直接复用 |
| `sparse/cgtsv2/arch35/` | complex64 单系统多 RHS 实现，含复数运算与精度经验 | 可参考复数运算原语；无批量与 stride 维度 |
| `sparse/common/aclsparse_host_utils.h` | `GetUbSize()`、`GetAivCoreCount()`、`CeilDiv` | 用于分核与容量计算 |

#### 功能缺口

complex64 × strided-batch 的组合在仓内缺失：FP32 版本没有复数语义，Cgtsv2 没有批量
系统维度。本任务需要在同一 kernel 中同时处理“复数运算”和“多系统按 stride 排布”两个
维度，并满足原位写回、填充区保持、无选主元语义与 workspace 上限等约束。

## 2. 需求分析（required）

### 2.1 需求描述

公共接口：

```cpp
aclsparseStatus_t aclsparseCgtsv2StridedBatch_bufferSizeExt(
    aclsparseHandle_t handle, int m,
    const aclsparseComplex64* dl, const aclsparseComplex64* d,
    const aclsparseComplex64* du, const aclsparseComplex64* x,
    int batchCount, int batchStride, size_t* bufferSizeInBytes);

aclsparseStatus_t aclsparseCgtsv2StridedBatch(
    aclsparseHandle_t handle, int m,
    const aclsparseComplex64* dl, const aclsparseComplex64* d,
    const aclsparseComplex64* du, aclsparseComplex64* x,
    int batchCount, int batchStride, void* workspace);
```

- 数据类型：complex64（两个 FLOAT32 分量，共 8 字节）。
- 参数约束：`m >= 3`，`batchCount > 0`，`batchStride >= m`；每个缓冲至少容纳
  `(batchCount - 1) * batchStride + m` 个 complex64 元素。
- `x` 为 RHS 输入与解输出，原位覆盖有效的前 `m` 个元素；`dl / d / du` 只读。
- 不做主元交换；奇异、非有限输入的 NaN/Inf 分类按 IEEE 语义传播，单独统计。
- workspace 查询不读取 Device 数据；返回字节数按 128 字节对齐；调用方须按该字节数
  分配 128B 对齐的 Device workspace。
- 求解异步下发到 handle 绑定的 stream；`SUCCESS` 仅表示 Host 校验与下发成功。

### 2.2 需求拆解

1. 公共 C ABI：新增 `aclsparseComplex64` 类型、两条接口声明与导出符号；
2. Host 侧：参数、指针、span、workspace 对齐与别名校验，workspace 字节数计算，tiling 与后端调度；
3. Kernel 侧：arch35 complex64 批量三对角求解，按 batch 规模选择 Thomas / PCR 两条无选主元路径；
4. 工程：ops-sparse CMake 注册、公共头导出、非 arch35 后端返回 `NOT_SUPPORTED`；
5. 测试：GTest + CSV 驱动功能/精度/异常用例，独立 complex128 CPU Golden；
6. 文档：算子 README（中/英文）与接口说明。

## 3. 详细设计（required）

### 3.1 算子分析

#### 3.1.1 数学公式

对单个系统（省略上标 `i`），三对角方程：

```text
d[0]   * x[0]   + du[0]   * x[1]                        = b[0]
dl[j]  * x[j-1] + d[j]    * x[j] + du[j] * x[j+1]       = b[j]，1 <= j < m-1
dl[m-1]* x[m-2] + d[m-1]  * x[m-1]                      = b[m-1]
```

**Thomas 算法（无选主元）**：

```text
前向（j = 1..m-1）：
    factor[j]   = dl[j] / pivot[j-1]
    pivot[j]    = d[j] - factor[j] * du[j-1]
    rhs'[j]     = b[j] - factor[j] * rhs'[j-1]
回代（j = m-1..0）：
    x[m-1] = rhs'[m-1] / pivot[m-1]
    x[j]   = (rhs'[j] - du[j] * x[j+1]) / pivot[j]
```

前向过程中把 `pivot[j-1]` 存入 workspace、`rhs'[j-1]` 原地写回 `x`，因此不需要额外保存
整个矩阵。

**块级并行循环消元（PCR）**：对每一行维护 `(lower, diagonal, upper, rhs)` 四元组，
第 `k` 层距离 `dist = 2^k`：

```text
left  = lower[row] / diagonal[row - dist]
right = upper[row] / diagonal[row + dist]
diagonal'[row] = diagonal[row] - left * upper[row-dist] - right * lower[row+dist]
lower'[row]    = -left * lower[row-dist]
upper'[row]    = -right * upper[row+dist]
rhs'[row]      = rhs[row] - left * rhs[row-dist] - right * rhs[row+dist]
```

`dist` 逐层加倍，约 `ceil(log2(m))` 层后每行成为 1×1 系统，`x[row] = rhs[row] / diagonal[row]`。

#### 3.1.2 支持数据类型

- 输入/输出均为 complex64，公共类型定义：

```cpp
typedef struct aclsparseComplex64 {
    float real;   // 实部，偏移 0
    float imag;   // 虚部，偏移 4
} aclsparseComplex64;   // sizeof == 8
```

- 编译期使用 `static_assert` 校验大小与成员偏移，保证与仓库既有 `aclsparseComplex`
  （`float x; float y;`）的二进制布局一致。
- 复数运算在 kernel 中展开为 float32 分量运算：乘加使用 `fmaf`；复除采用 Smith 算法
  避免分母平方溢出/下溢；除零按 IEEE 分类传播带符号 Inf/NaN。

#### 3.1.3 支持形状与 stride 语义

| 维度 | 支持范围 |
| --- | --- |
| `m` | `>= 3`（受 int32 与 size_t 可表示范围约束） |
| `batchCount` | `> 0` |
| `batchStride` | `>= m`，单位：complex64 元素 |
| 缓冲元素数 | `(batchCount - 1) * batchStride + m`，检查乘法与地址 span 溢出 |
| 填充区 | `batchStride > m` 时，`[m, batchStride)` 必须逐字节保持不变 |

### 3.2 算子实现

#### 3.2.1 文件布局

```text
sparse/cgtsv2_strided_batch/
├── cgtsv2_strided_batch_api.cpp          # 公共 C 接口与参数校验
├── cgtsv2_strided_batch_backend.h        # API 层与架构后端的内部契约
├── cgtsv2_strided_batch_workspace.h      # workspace/缓冲尺寸计算（公共工具）
├── cgtsv2_strided_batch_unsupported.cpp  # 未编译 arch35 后端时的 NOT_SUPPORTED 实现
├── arch35/
│   ├── cgtsv2_strided_batch_host.cpp     # arch35 调度与 tiling
│   ├── cgtsv2_strided_batch_kernel.cpp   # Thomas / PCR kernel
│   ├── cgtsv2_strided_batch_kernel.h
│   └── cgtsv2_strided_batch_tiling_data.h
├── README.md
└── README_en.md
```

#### 3.2.2 Host 侧设计

1. **接口入口**：`cgtsv2_strided_batch_api.cpp` 实现两个 `extern "C"` 接口；所有公共声明
   集中在 `include/cann_ops_sparse.h`。
2. **校验顺序**：
   - `handle == nullptr` → `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`；
   - `m < 3` / `batchCount <= 0` / `batchStride < m` → `ACL_SPARSE_STATUS_INVALID_VALUE`；
   - `aclsparseGetStream` 获取绑定 stream（允许空 stream 的合法 handle）；
   - `dl / d / du`（以及求解时的 `x`）非空；
   - 缓冲元素数与字节数乘法不溢出，指针地址 span 可表示；
   - 求解时 `workspace` 非空、128B 对齐且 span 可表示；
   - `dl / d / du / x / workspace` 五段地址区间互不重叠（别名不支持，返回
     `ACL_SPARSE_STATUS_INVALID_VALUE`）。
3. **workspace 计算**（`cgtsv2_strided_batch_workspace.h`）：
   - Thomas 路径：`slots = min(batchCount, 2048, floor(8MiB / (m * 8)))`，
     `bytes = alignUp(slots * m * 8, 128)`；
   - PCR 路径（仅 `batchCount <= 256`）：`pcrBlocks = min(batchCount, 32, floor(8MiB / (8 * m * 8)))`，
     `bytes = alignUp(pcrBlocks * 8 * m * 8, 128)`；
   - 取两条路径的较大值作为查询结果，按 128B 上取整。
   - 上限约 8 MiB + 一个 block 的余量，远小于任务书 112 MiB 的硬约束。
4. **调度**：
   - `pcrBlocks != 0` → PCR 模式，`blocks = max(1, min(GetAivCoreCount(), pcrBlocks))`；
   - 否则 → Thomas 模式，`slots` 为活跃 lane 数，
     `blocks = max(1, min(GetAivCoreCount(), ceil(slots / 32)))`；
   - tiling 通过 `Cgtsv2StridedBatchTilingData { m, batchCount, batchStride, mode, slots, blocks }`
     同时传给 Host 调度和 Kernel。
5. **错误归属**：下发前清理线程级错误，下发后用 `aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL)`
   检查入队结果；入队失败返回 `ACL_SPARSE_STATUS_EXECUTION_FAILED`。
6. **非 arch35 后端**：`cgtsv2_strided_batch_unsupported.cpp` 提供同名内部函数并返回
   `ACL_SPARSE_STATUS_NOT_SUPPORTED`，保证非 950 产品可编译但不误报支持。

#### 3.2.3 Kernel 侧设计

kernel 入口根据 tiling 的 `mode` 选择两条 SIMT 路径：

**Thomas 路径（`batchCount > 256`，`cgtsv2_strided_batch_kernel`）**

- 一个 SIMT thread 负责一个 batch slot；每个 block 32 个线程（`kThreadsPerBlock = 32`）。
- 线程按 `blocks * 32` 的步长做 grid-stride 循环，覆盖所有 batch：
  `batch = lane; batch < batchCount; batch += activeLanes`。
- 每个活跃 lane 在 workspace 中占有 `m` 个 complex64 作为修正主对角线 `diag`：
  `diag = workspace + lane * m`。
- 前向消元：按 §3.1.1 公式计算 `factor`，把 `pivot[j-1]` 写入 `diag[j-1]`，把 `rhs'[j-1]`
  原地写回 `x`；回代读取 `diag`、原始 `du` 与原地 `rhs'`，把解写回 `x`。
- 该路径适合大批量：workspace 只与活跃 slot 数相关，`batchCount` 再大也只增加循环次数，
  不会线性占用 workspace。

**PCR 路径（`batchCount <= 256`，`cgtsv2_strided_batch_pcr_kernel`）**

- 一个 AIV block 负责一个 batch，block 内 256 个线程（`kPcrThreads = 256`）按行并行；
  block 之间用 grid-stride 覆盖多个 batch。
- 每个 block 使用 `8 * m` 个 complex64 的 workspace（两组乒乓的
  `(lower, diagonal, upper, rhs)`，每组 `4 * m`）。
- 装载阶段把 `dl/d/du/x` 按行写入第一组；随后逐层执行 `PcrBlockStep`：
  `dist` 从 1 倍增到 `>= m`，两组乒乓交替；层间用 `asc_threadfence_block()` +
  `asc_syncthreads()` 保证同 block 内读写顺序。
- 最后一层结束后，`x[row] = rhs[row] / diagonal[row]` 写回原 buffer。
- 该路径适合小批量：块内行级并行充分利用单 block 的 256 线程，批量小时仍能保持并发。

**复数与特殊值处理**

- `Divide`：分母为实数或纯虚数时走分量除法；一般情况使用 Smith 算法；
  `DivideComponent` 对零分母保留 IEEE 分类与符号。
- `SubProduct`：当乘子结构为零（`0+0i`）时直接返回被减数，避免 `Inf*0`/`NaN*0` 把无关分量
  污染为 NaN，保证奇异、非有限输入的分类稳定。
- kernel 只访问每个 batch 的前 `m` 个元素；`batchStride > m` 的填充区不读写，保持原值。

#### 3.2.4 调用与执行流程

```text
1. aclsparseCgtsv2StridedBatch_bufferSizeExt(handle, ..., &bytes)
2. 调用方分配 128B 对齐的 Device workspace（bytes 字节）
3. aclsparseCgtsv2StridedBatch(handle, ..., workspace)  // 异步下发到 handle stream
4. 调用方同步 stream 后读取 x 的前 m 个有效元素
```

- `bufferSizeExt` 不读取 Device 数据，`x` 允许为 `nullptr`；
- 求解接口在 Host 侧完成全部校验后异步下发，`SUCCESS` 仅表示校验与下发成功；
- 重复调用前需恢复相同 RHS（`x` 已被上一次次覆盖为解）。

#### 3.2.5 关键技术点与风险

| 关键点 | 设计对策 |
| --- | --- |
| 无选主元的数值稳定性 | 与 cuSPARSE 对标接口一致；奇异、病态输入单独报告，不冒充普通精度用例 |
| 非有限值分类 | `DivideComponent` 保留 IEEE 符号与 NaN；`SubProduct` 避免结构零乘子污染 |
| stride 任意（不要求 32B 对齐） | 全部使用标量 `ReadComplex`/`WriteComplex` 逐元素访问，不依赖 `DataCopy` 对齐约束 |
| 填充区保护 | 只写 `[0, m)`，从不写 `[m, batchStride)` |
| workspace 上限 | 活跃 slot/block 数受 8 MiB 预算限制，超出部分 grid-stride 复用 |
| 溢出与非法尺寸 | Host 侧检查 `(batchCount-1)*batchStride+m` 的 int64/size_t 溢出与地址 span |
| 别名 | 五段缓冲区间两两检查，重叠即拒绝 |

### 3.3 支持硬件

| 芯片版本 | 支持情况 |
| --- | --- |
| Ascend 950PR / 950DT（arch35，DAV-3510） | 支持 |
| 其他产品 | 未编译 arch35 后端时返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED` |

### 3.4 算子约束限制

- `m >= 3`，`batchCount > 0`，`batchStride >= m`（元素数）。
- 每个数组至少容纳 `(batchCount - 1) * batchStride + m` 个 complex64 元素。
- `dl[i * batchStride] == 0`，`du[i * batchStride + m - 1] == 0`，由调用方保证。
- 求解不做主元交换；正式精度与性能输入应有限、非奇异且数值稳定。
- 不支持输入/输出/workspace 之间的别名。
- workspace 必须非空且按 128 字节对齐；容量必须不小于查询返回值。
- 裸指针不携带容量信息，接口只能校验可表示的地址 span，不能自动验证真实分配大小。

## 4. 可维可测分析

### 4.1 精度标准 / 性能标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度标准 | complex64 实部、虚部分别按 FLOAT32 混合容差比较：`abs(actual-golden) <= 2^-13 + 2^-13*abs(golden)` 的元素比例 >= 0.99，且最大有限绝对误差 <= `max(1e-2, 32*ULP(g_low))`；NaN/Inf 按声明语义单独核对 | 任务书 §3.2；CANN 生态算子开源精度标准（混合容差） |
| 性能标准 | 在 950PR 上与 cuSPARSE 使用相同布局、相同物理输入与计时范围逐例对比（203 例固定清单）；Kernel 明细为主、Event 仅参考 | 任务书 §3.3 |

说明：当前交付环境无 950 实机，精度与功能已在 950PR 仿真器（cannsim）上验证；
真实 950PR 性能、内存验收数据待实机环境补充，不将未测量项写作通过。

### 4.2 测试方案

- **测试工程**：`test/cgtsv2_strided_batch/`，CSV 驱动 GTest；Golden 为独立 CPU complex128
  三对角求解（Thomas），不复用被测实现或设备输出。
- **用例覆盖**：
  - L0 小规模：`m = 3 / 7 / 16 / 63 / 128 / 257`，覆盖 `batchCount = 1/2/3/5/8/17` 与
    `batchStride = m / m+1 / m+7 / 对齐 / 非对齐`；
  - L1 大规模：`m = 512 / 1024 / 2048 / 3071 / 4096`，覆盖 PCR 与 Thomas 两条路径、
    `batchCount = 300` 的 Thomas grid-stride；
  - 特殊值：奇异、NaN、Inf、signed zero、极值；
  - 异常参数：空 handle/指针、`m < 3`、`batchCount <= 0`、`batchStride < m`、
    workspace 未对齐/空、缓冲别名。
- **校验点**：实部/虚部通过率与最大误差、系数 `dl/d/du` 逐元素不变、`x` 填充区逐字节不变、
  重复调用恢复 RHS、stream/异步执行。
- **已执行**：`--soc=ascend950` 与 `--soc=ascend910b` 编译通过；950PR 仿真器通过
  小/中/大代表性用例及异常用例（实部/虚部通过率 1.0）。

### 4.3 兼容性分析

- 新增算子，不修改既有算子行为；公共头新增 `aclsparseComplex64` 类型与两条接口声明，
  为纯增量变更，与既有 `aclsparseComplex` 二进制布局兼容。
- 非 arch35 产品编译时由 `cgtsv2_strided_batch_unsupported.cpp` 返回
  `ACL_SPARSE_STATUS_NOT_SUPPORTED`，不影响其他算子。

## 5. 参考链接

- 任务书：`aclsparseCgtsv2StridedBatch_950_task_doc.md`
- ops-sparse 仓：https://gitcode.com/cann/ops-sparse
- cuSPARSE 文档：https://docs.nvidia.com/cuda/archive/12.6.3/cusparse/index.html
- 混合容差标准：https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md
- 代码 PR：https://gitcode.com/cann/ops-sparse/merge_requests/780
