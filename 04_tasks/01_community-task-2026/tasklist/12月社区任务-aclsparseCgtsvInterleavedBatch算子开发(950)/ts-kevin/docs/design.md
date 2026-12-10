# 需求背景（required）

## 需求来源

本设计文档对应 2026 年 12 月 CANN 社区任务「aclsparseCgtsvInterleavedBatch 算子开发（950）」。

- 任务中心：<https://www.hiascend.com/activities/task-center/details/b5a36659572745859a4bcdd5fd080a77>
- 任务书：`aclsparseCgtsvInterleavedBatch_950_task_doc.md`（随任务下发）
- 合入仓：`cann/ops-sparse`，<https://gitcode.com/cann/ops-sparse>
- 硬件：昇腾 950PR / 950DT；功能、性能、精度、内存均在 950PR 正式验收
- GPU 对标：CUDA Toolkit 12.6.3 的 cuSPARSE `cusparseCgtsvInterleavedBatch_bufferSizeExt` / `cusparseCgtsvInterleavedBatch`
- 验收工具：官方 ATK，<https://gitcode.com/AscendTest/ATK>

## 背景介绍

科学计算的隐式迭代、批量一维边值问题与科学机器学习中的物理求解模块会产生大量相互独立的带状线性方程组。当数据按“同一方程位置的 batch 元素连续”交错存放时，同一线程束的相邻线程访问的是连续复数元素，内存访问天然连续。算子直接处理这种交错布局，避免调用方在训练/推理前处理中做格式转置或重排。

每组求解 `A^(b)·x^(b) = B^(b)`，系数矩阵由下对角线 `dl`、主对角线 `d`、上对角线 `du` 三条对角线表示；参数 `x` 在调用前存放右端项 `B`，求解后在原地址存放解 `X`。本算子支持三种求解算法（由 `algo` 选择）：`0` Thomas 无主元、`1` 部分选主元 LU、`2` Givens QR，让调用方按系统的数值条件选择求解路径。

### 现状分析

| 组件 | 现状 | 本任务需要补齐的能力 |
| --- | --- | --- |
| `cann/ops-sparse` | `sparse/gtsv_interleaved_batch/arch35/` 已有 FP32 `aclsparseSgtsvInterleavedBatch`（仅 Thomas，algo=0），数据布局与 950 SIMT 支持已就绪；`sparse/gtsv2/`、`sparse/cgtsv2/` 已有三对角求解与 complex64 数值基础 | 新增 complex64 版本 `aclsparseCgtsvInterleavedBatch` 及 `_bufferSizeExt`；扩展 algo=0/1/2 三种算法；复用既有交错寻址与 128 B workspace 约定；新增公共声明/导出、UT/ST、文档 |
| 公共复数 ABI | `include/cann_ops_sparse.h` 已有 `aclsparseComplex`（成员 x/y，8 字节，偏移 0/4）供 Cgtsv2 等使用 | 按任务书 §2.3 新增 `aclsparseComplex64`（成员 real/imag，8 字节，偏移 0/4），编译期断言布局，与 cuComplex/PyTorch complex64 二进制兼容 |

### 算子功能分析

每批由长度为 `m` 的 `dl`、`d`、`du` 和右端项 `x` 定义。四个数组均为物理连续的 `[m, batchCount]` 行主序交错布局，元素地址 `offset(row, batch) = row * batchCount + batch`。每个系统只依赖自己的系数和右端项，可按 batch 并行；单个系统内部，前向消元/旋转依赖上一行生成的状态，随后反向回代，是典型的跨行串行依赖 + 跨批并行结构。

# 需求分析（required）

## 需求描述

在昇腾 950PR / 950DT 上以 Ascend C 实现 complex64 批量三对角线性方程组的 workspace 查询与异步原位求解，对齐 cuSPARSE `cusparseCgtsvInterleavedBatch` 接口语义。正式精度、性能和内存验收在 950PR 上进行。实现包括 Host 校验、workspace 规划、Ascend C SIMT Kernel、公共声明与导出、UT/ST 及正式验收适配。

## 需求拆解

| 项目 | 设计约束及判定依据 |
| --- | --- |
| 公共接口 | 保留任务书 §2.3 的两个 C 函数签名与 `aclsparseComplex64` 布局（real/imag，8 字节，偏移 0/4），正确传递 handle 绑定的 stream |
| 功能 | 支持 `m >= 1`、`batchCount > 0`，按 `algo=0/1/2` 执行对应算法；`dl/d/du` 逐元素保持不变，`x` 原位覆盖，批间无串扰 |
| 参数保护 | Host 检查尺寸、枚举、空指针、`m*batchCount` 溢出、128 B 工作区对齐；`dl[0]=0`、`du[m-1]=0` 由调用方保证（与 cuSPARSE 一致），不额外强制 |
| 精度 | 950PR 执行 ATK 固定 200 例与现场随机 800 例，与独立 CPU complex128 Golden 对比，保留残差、系数保护和特殊值分类 |
| 性能 | 冻结的 203 例逐例比较同算法 GPU/NPU 求解 Kernel 中位耗时，比例 `GPU/NPU >= 0.3` |
| 内存 | 采用 workspace（L2）路线：全规模记录 workspace 查询结果与上界，证明不超 112 MiB 与设备 L2 查询值两者中的较小值 |

# 详细设计（required）

## 算子分析

### 数学公式

以 0 为起点记行号为 `i`，批号为 `b`。对每个独立系统求解

```
dl[i,b]·X[i-1,b] + d[i,b]·X[i,b] + du[i,b]·X[i+1,b] = B[i,b]
```

首行（`i=0`）不含下对角邻项且要求 `dl[0,b]=0`，末行（`i=m-1`）不含上对角邻项且要求 `du[m-1,b]=0`。读取与写回均使用 `offset(i,b) = int64(i) * batchCount + b`（int64 索引，杜绝 `m*batchCount` 超出 int32 时的地址回绕）。边界行仅使用存在的邻居；`m=1` 时结果为 `X[0,b] = B[0,b] / d[0,b]`。

### 支持数据类型

设备数组为 complex64。公共类型 `aclsparseComplex64` 由按顺序存储的两个 `float` 成员构成：

```c
typedef struct aclsparseComplex64 {
    float real;
    float imag;
} aclsparseComplex64;
```

大小 8 字节，成员偏移 0 字节与 4 字节，与 C++ `std::complex<float>`、PyTorch `torch.complex64` 及 cuSPARSE `cuComplex` 内存布局完全一致，无需跨语言重排。以编译期 `static_assert`/`_Static_assert` 断言 `sizeof == 8` 与成员偏移。

### 接口原型与参数约束

```c
aclsparseStatus_t aclsparseCgtsvInterleavedBatch_bufferSizeExt(
    aclsparseHandle_t handle, int algo, int m,
    const aclsparseComplex64* dl, const aclsparseComplex64* d,
    const aclsparseComplex64* du, const aclsparseComplex64* x,
    int batchCount, size_t* bufferSizeInBytes);

aclsparseStatus_t aclsparseCgtsvInterleavedBatch(
    aclsparseHandle_t handle, int algo, int m,
    aclsparseComplex64* dl, aclsparseComplex64* d,
    aclsparseComplex64* du, aclsparseComplex64* x,
    int batchCount, void* workspace);
```

| 参数 | 语义 | 约束 |
| --- | --- | --- |
| `handle` | 库上下文及绑定 stream | 非空 |
| `algo` | 求解策略 | 0 Thomas，1 部分选主元 LU，2 Givens QR；非法值明确拒绝，不静默替换 |
| `m` | 系统阶数 | `>= 1` |
| `dl/d/du` | 交错三对角数据 | complex64，接口 ABI 为可写指针（对齐 cuSPARSE），求解后逐元素不变 |
| `x` | 右端项与解 | complex64，原位更新 |
| `batchCount` | 系统数 | `>= 1` |
| `bufferSizeInBytes` | 查询工作区大小 | 有效 host 输出地址 |
| `workspace` | 临时工作区 | 查询容量，128 字节对齐 |

返回状态码：`ACL_SPARSE_STATUS_SUCCESS`（校验通过且入队成功）、`ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`（handle 为空）、`ACL_SPARSE_STATUS_INVALID_VALUE`（维度/枚举/指针/溢出/对齐非法）、`ACL_SPARSE_STATUS_INTERNAL_ERROR`（取核数失败）、`ACL_SPARSE_STATUS_EXECUTION_FAILED`（kernel 入队失败）。

## 算子实现

整体分为 Host 校验调度层与 Device SIMT 核函数层，代码位于 `sparse/cgtsv_interleaved_batch/arch35/`，公共声明位于 `include/cann_ops_sparse.h`，测试位于 `test/cgtsv_interleaved_batch/`。

### Host 侧设计（`cgtsv_interleaved_batch_host.cpp`）

1. **参数校验（`ValidateCgtsvInterleavedBatchParams`）**：依次校验 `handle` 非空、`algo ∈ [0,2]`、`m >= 1`、`batchCount >= 1`、`dl/d/du/x` 非空、`workspace` 128 字节对齐（`m>1` 时非空）、以及 `m*batchCount` 在 int64 域内不溢出（`CheckedBatchTotal`），任一失败返回对应状态码。尺寸乘积溢出在地址访问前即被拒绝。
2. **分核策略（`LaunchCgtsvInterleavedBatchKernel`）**：SIMT 模型下 `numBlocks = min(ceil(batchCount / kCgtsvBatchPerBlock), aivCoreNum)`，其中 `kCgtsvBatchPerBlock = 32`（每 block 32 线程，1 线程处理 1 个 batch）。`aivCoreNum` 通过 `GetAivCoreCount()` 取真实 AIV 核数，避免 batch 很大时 block 数超出物理 AI Core 数量；`numBlocks` 至少为 1。当 `numBlocks` 被核数截断时，kernel 内部按 grid-stride 顺序处理多批。
3. **workspace 规划（`aclsparseCgtsvInterleavedBatch_bufferSizeExt`）**：workspace 按 algo 分带——Thomas 1 带（`d'`）、LU 4 带（diag/upper/upper2/rhs）、QR 3 带（band1/band2/band3），每带 `m × batchCount` 个 complex64（8 字节），行主序交错。查询公式（m==1 时返回 0）：

   ```
   workspace = roundup_128(bands(algo) × m × batchCount × 8)
   bands(0)=1, bands(1)=4, bands(2)=3
   ```

   查询与执行共用同一套 algo/m/batchCount 参数路径，二者天然一致。
4. **异步语义与错误回传**：kernel 入队到 `handle` 绑定的 `aclrtStream`；入队前清除线程级 last error，入队后 `aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL)` 捕获 enqueue 期错误，失败返回 `ACL_SPARSE_STATUS_EXECUTION_FAILED`，不静默按成功返回。`m==1` 时 kernel 不访问 workspace，但为避免 SIMT 硬件对 `GM_ADDR(0)` 的敏感，以 `x` 地址作 dummy 传入。

### Kernel 侧设计（`cgtsv_interleaved_batch_kernel.cpp`）

层次结构：`kernel_do → __global__ kernel → Launcher::Process() → asc_vf_call<CgtsvSimtCompute>`。SIMT 模型下每个线程独立处理 1 个 batch，grid-stride 映射；线程局部状态（`dPrev/bPrev/pivot/rhs/x1/x2`）在寄存器中贯穿 `m` 行扫描，跨行依赖不经过 workspace 的 GM 读写往返；消元因子写入 workspace 分带，系数 `dl/d/du` 只读不写，RHS 原位覆写为解。

#### 复数运算库（`cgtsv_interleaved_batch_complex_math.h`）

三种算法共用的复数运算，语义对齐 `cgtsv2/arch35` 已验证实现：

- **`Divide`（Smith 复数除法）**：避免分母平方带来的中间溢出/下溢；对 `b` 实/虚为 0、或分子分母均有限且 `|b|²` 为正规数的情况走单倒数快速路径（1 次浮点除法 + 4 次乘法，精度约 5 ULP，仍远在混合容差 `2^-13`/`32*ULP` 内），任一守卫不满足即回退 Smith 通用路径（3 次除法，约 3 ULP），保证极端量级输入与既有实现一致。`DivideComponent` 保留 IEEE 非有限分类与零分母符号（0/0、非零/0 → ±Inf 符号正确）。
- **`SubProduct`**：用 `fmaf` 做精确复数乘减，结构零乘数不混入无关 Inf/NaN 分量。
- **`Magnitude` / `Hypot`**：缩放后的 `sqrtf` 求稳定模长（选主元比较 / Givens 构造）；`MagnitudeGreaterEqual` 快速路径用平方和比较，仅在平方和溢出（Inf/NaN）时回退稳定缩放比较。

#### algo=0 Thomas（`CgtsvThomasOneBatch`）

无主元三对角求解（复刻 FP32 `gtsv_interleaved_batch`，float→Complex）。前向消元计算 `d'[i] = d[i] - dl[i]/d'[i-1]·du[i-1]`、`b'[i] = b[i] - dl[i]/d'[i-1]·b'[i-1]`，`d'` 写入 workspace 1 带、`b'` 原位覆写 `x`；随后反向回代 `x[i] = (b'[i] - du[i]·x[i+1]) / d'[i]`。无奇异性防护（对齐 cuSPARSE：病态系统由 IEEE 除零产生 Inf/NaN 信号）。

#### algo=1 部分选主元 LU（`CgtsvLuOneBatch`）

workspace 4 带（diag/upper/upper2/rhs），带内 `bandStride = m * batchCount`。选主元用 `|pivot| >= |lower|` 模长比较：

- **快速路径（`CgtsvLuFastPath`）**：对角占优（全程无交换）时退化为 Thomas 等价，仅写 2 带（diag/rhs），回代与 Thomas 一致。一旦检测到需选主元立即返回，由调用方回退慢速路径。
- **慢速路径（`CgtsvLuSlowForward` + `CgtsvLuBackward`）**：完整 4 带部分选主元。不交换时消去下对角；交换时引入第二上对角 `upper2`（fill-in），`pivotUpper` 相应取 `-factor·nextUpper`。回代含 `upper2` 对 `x[i+2]` 的贡献。

#### algo=2 Givens QR（`CgtsvQrOneBatch`）

严格复刻验收 Golden `banded.py::_qr_solve`（带宽 w=1）的 device SIMT 化。workspace 3 带（band1=主对角 R、band2=上 1、band3=上 2 fill-in），R 上带宽 2；下对角（band0）不落盘——消去它时直接读 `dl`，消元结果此后不再被读取。

- **`CgtsvQrInitBands`**：初始化 band1/2 来自 d/du（边界清零），band3 清零。
- **`CgtsvQrMakeGivens`**：构造 Givens 旋转 `(c, s, -conj(s))` 消去 lower，快速路径直接平方和，溢出时回退 Magnitude/Hypot 稳定实现。
- **`CgtsvQrApplyRotation`**：逐列构造旋转，就地更新上带（main/upper1/upper2 槽）与 RHS（原位 x）。
- **`CgtsvQrBackward`**：`x[row] = (b[row] - band2·x[row+1] - band3·x[row+2]) / band1`。

#### SIMT 入口与映射（`CgtsvSimtCompute` / `Launcher`）

`CgtsvSimtCompute` 以 `__launch_bounds__(kCgtsvBatchPerBlock)` 声明，`for (myBatch = blockIdx.x*32 + threadIdx.x; myBatch < batchCount; myBatch += numBlocks*32)` 做 grid-stride 映射后按 `tiling.algo` 分发到三种算法。`Launcher::Process()` 通过 `asc_vf_call` 启动 VF。

### 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Ascend 950PR / 950DT（arch35 / DAV-3510） | √ |
| Atlas A3 / A2 系列 | ✗（不涉及） |

## 算子约束限制

- 仅支持交错布局（row-major interleaved，`offset = row*batchCount + batch`），不支持 StridedBatch 布局。
- `dl[0,b] = 0`、`du[m-1,b] = 0` 由调用方保证（与 cuSPARSE 语义一致），算子不额外改写系数。
- Thomas（algo=0）无主元，仅对对角占优/良态系统稳定；奇异、病态或含非有限值的系统分别通过专项契约与特殊值套件检验，不承诺任意矩阵稳定。
- `workspace` 需按查询结果分配且 128 字节对齐；`dl/d/du/x/workspace` 须位于 handle 对应设备且生命周期覆盖异步 stream 执行结束。

# 可维可测分析

## 精度标准 / 性能标准 / 内存标准

以下为在 `Ascend950PR_9579` 真机、CANN `9.1.0`、PyTorch `2.9.1`、torch_npu `2.9.1`、Python `3.10.12` 上的实测结论（ops-sparse 提交号 `328f3905`）。

| 验收标准 | 要求与实测结论 | 标准来源 |
| --- | --- | --- |
| 精度标准 | 950PR 输出与独立 CPU complex128 Golden 比较，实/虚分量按混合容差（`abs(actual-golden) <= 2^-13 + 2^-13·abs(golden)`，通过率 ≥ 0.99，最大有限绝对误差 ≤ `max(1e-2, 32·ULP(g_low))`）。ATK 固定 200 例（普通 160 + 特殊值 32 + 非法 8）**200/200 全通过**；ATK 现场随机 800 例（普通 640 + 特殊值 128 + 非法 32）**800/800 全通过**；特殊值（NaN/Inf 位置与符号、奇异、零主元）单列统计，系数逐元素不变 | 任务书 §3.2 与 CANN 混合容差标准 |
| 性能标准 | 冻结 203 例逐例比较同算法 GPU/NPU 求解 Kernel 中位耗时，`GPU/NPU >= 0.3`。warmup 10、repeat 50，Kernel 为主口径、Event 参考。实测 **203/203 全通过**，ratio min `0.3125` / median `0.5420` / max `1.0286`。代表用例：P-001（m=1024/batch=128/algo=1）`0.4426`、P-002（m=4093/batch=64/algo=2）`0.3419`、P-003（m=127/batch=4096/algo=0）`0.3754` | 任务书 §3.3 与官方冻结 GPU 标杆 CSV |
| 内存标准 | 采用 workspace（L2）路线：设备 L2 查询值 `134,217,728 B`（128 MiB），任务书参考 112 MiB（117,440,512 B），上界取两者较小值 112 MiB。203 例 workspace 最大 `6,291,456 B`（6 MiB，m=4096/batch=64/algo=2），仅占上界的 5.4%，远小于 112 MiB。workspace 查询公式与全部验收规模上界均有记录 | 任务书 §3.4 |

## 兼容性分析

- 新增 `aclsparseComplex64`、`aclsparseCgtsvInterleavedBatch_bufferSizeExt`、`aclsparseCgtsvInterleavedBatch` 位于既有 `include/cann_ops_sparse.h` 与 `sparse/cgtsv_interleaved_batch/arch35/`，不破坏任何已有公开符号 ABI。
- 与 FP32 `aclsparseSgtsvInterleavedBatch` 共存，仅新增复数算子族，不改动既有实数接口签名与行为。
- 复用 `handle`/`stream` 生命周期管理与 `GetAivCoreCount()` 硬件查询，无侵入式修改框架内核。

## 真机自验记录

在 `Ascend950PR_9579`（CANN 9.1.0 / torch 2.9.1 / torch_npu 2.9.1 / Python 3.10.12）上完成自验：

| 验证项 | 实测结论 |
| --- | --- |
| 精度（官方 ATK） | 固定 200/200、随机 800/800 全通过（普通 + 特殊值 + 非法参数均在 `cpu_npu` 路由比对） |
| 性能 | 203/203 逐例满足 `GPU/NPU >= 0.3`（min 0.3125，无失败例），Kernel 主口径，Event 参考 |
| 内存 | workspace（L2）路线，最大 6 MiB 远小于 112 MiB 上界；L2 容量已通过 ACL 接口查询并记录原始字节数 |

GPU 标杆使用任务包冻结的 203 条 `official_performance.json` 与官方 GPU 标杆 CSV，本机为 NPU-only 环境，GPU 端三方比对按任务书标注“未执行”，GPU 基线来自冻结 CSV。
