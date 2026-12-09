# aclsparseCgtsvInterleavedBatch 算子设计文档

> 社区任务：aclsparseCgtsvInterleavedBatch 算子开发（950）
>
> 目标平台：Ascend 950PR / 950DT（arch35 / DAV_3510）
>
> 目标仓库：`cann/ops-sparse`
>
> 对标接口：`cusparseCgtsvInterleavedBatch_bufferSizeExt`、`cusparseCgtsvInterleavedBatch`（CUDA Toolkit 12.6.3 cuSPARSE）

| 项目 | 内容 |
| --- | --- |
| 算子名称 | `aclsparseCgtsvInterleavedBatch` |
| 数据类型 | complex64（两个连续 float32：real、imag） |
| 算法 | algo=0 Thomas；algo=1 部分选主元 LU；algo=2 QR |
| 布局 | row-major interleaved，`offset(row,batch)=row*batchCount+batch` |
| 输入/输出 | dl、d、du 只读；x 原位存放 RHS 并写回解 X |
| 工作区 | 128 字节对齐，查询与执行使用同一组 `(algo,m,batchCount)` |
| 验收环境 | 功能、精度、性能、内存在 950PR 正式验收；950DT 要求正常运行 |
| 精度参考 | 独立 CPU complex128 三对角求解 + 残差复核 |
| 性能参考 | 同 algo 的 cuSPARSE GPU Kernel 中位数，GPU/NPU Kernel 比值 ≥ 0.3 |

---

# 需求背景（required）

## 需求来源

本设计文档面向 CANN 开源社区任务「aclsparseCgtsvInterleavedBatch 算子开发（950）」。任务要求在 `cann/ops-sparse` 仓库中，使用 Ascend C 实现 complex64 批量三对角线性方程组求解，提供公共 C 接口、Ascend 950PR/950DT Kernel、PyTorch 封装、UT/ST、接口文档与验收资产，对标 NVIDIA cuSPARSE 的 `cusparseCgtsvInterleavedBatch_bufferSizeExt` 与 `cusparseCgtsvInterleavedBatch`。

验收口径如下：

- 功能与精度：以 950PR 设备输出与独立 CPU complex128 Golden 的逐例比较为准，使用官方 ATK 流程生成并运行固定 200 条与随机 800 条用例。
- 性能：以 203 条固定性能用例逐例比较同 algo 的 GPU Kernel 中位数与 NPU Kernel 中位数，要求 `GPU Kernel / NPU Kernel ≥ 0.3`；CUDA Event 仅作参考。
- 内存：统计输入准备完成时 HBM 占用、运行期总峰值与相对基线额外峰值；额外峰值不超过 `max(16 MiB, 1.5 × 同口径 GPU 额外峰值)`。
- 工程：交付公共头/导出、host 校验、workspace 查询、Kernel 调度、UT/ST、README/接口说明、复现方式与日志。

## 背景介绍

### 算子语义

对 `batchCount` 个相互独立的三对角线性方程组分别求解：

$$
A^{(k)} X^{(k)} = B^{(k)},\quad k=0,1,\ldots,\text{batchCount}-1
$$

每个 $A^{(k)}$ 为 $m\times m$ 三对角矩阵，由三条对角线描述：

- `dl`：下对角线；
- `d`：主对角线；
- `du`：上对角线。

第 $k$ 个系统的第 $i$ 行为：

$$
\text{dl}[i,k]\,x^{(k)}_{i-1}+\text{d}[i,k]\,x^{(k)}_{i}+\text{du}[i,k]\,x^{(k)}_{i+1}=b^{(k)}_{i}
$$

其中边界项约定为 0，即 `dl[0,k]=0`、`du[m-1,k]=0`。接口参数 `x` 在调用前存放右端项 $B$，求解完成后在原地址写回解 $X$，不额外分配输出张量。

### 交错布局

三条对角线与 `x` 均采用 row-major interleaved 布局，逻辑形状为 `[m, batchCount]`，物理元素偏移为：

$$
\text{offset}(i,k)=i\times\text{batchCount}+k
$$

即“同一方程位置 $i$ 的所有 batch 元素在内存中连续”。该布局与按系统连续存储的 StridedBatch 布局不同，调用方不得在调用前转置或重排。四个数组（`dl`、`d`、`du`、`x`）各含 `m*batchCount` 个 complex64 元素，共 8 字节/元素。

### 三种求解算法

| algo | 算法 | 数值特性 | 适用场景 |
| --- | --- | --- | --- |
| 0 | Thomas（无主元） | 对角占优时稳定；不选主元 | 严格对角占优、良态系统；大批短系统 |
| 1 | 部分选主元 LU | 每列在 `d[i]` 与 `dl[i+1]` 间选模最大者为主元 | 一般良态系统、中长系统 |
| 2 | QR（Givens 正交变换） | 正交变换，后向稳定，无主元增长问题 | 一般良态系统、长系统 |

algo 取值必须严格映射到上述算法；非法 algo 必须明确拒绝，禁止静默替换为其他算法后仍按原 algo 报告通过。algo=0 对奇异、接近奇异或对微小误差敏感的系统不作稳定性承诺，相关输入单独记录与诊断。

### 典型应用场景

- 网格隐式更新、批量一维边值问题；
- 科学机器学习中的物理求解模块；
- 需要保持“同一方程位置跨 batch 连续”布局的批量三对角求解；
- 训练/推理前处理中不希望做格式整理或转置的批量系数数据。

### 现有实现与差距

`ops-sparse` 仓库已有以下相邻能力，但均不满足本任务：

| 现有算子 | 能力 | 与本任务的差距 |
| --- | --- | --- |
| `aclsparseSgtsvInterleavedBatch` | float32 三对角、interleaved、仅 algo=0 Thomas | 非复数；仅一种算法 |
| `aclsparseSgpsvInterleavedBatch` | float32 五对角、interleaved、QR/Givens | 非复数；矩阵类型不同；仅一种算法 |
| `aclsparseCgtsv2` | complex64 单系统、多 RHS、部分选主元 LU | 非批量交错布局；无 Thomas/QR 的 algo 选择 |
| `aclsparseCgtsv2StridedBatch` 等 | 批量但使用 strided 布局 | 布局语义不同；不复用本任务的交错寻址 |

因此，本任务需要新增 complex64、interleaved、三算法可选的批量三对角求解算子，并复用仓库既有的 SIMT Kernel、host 校验、workspace 与 Torch facade 工程模式。

# 需求分析（required）

## 需求描述

使用 Ascend C 在昇腾 950 平台实现 `aclsparseCgtsvInterleavedBatch`，对外提供：

```cpp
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

要求：

1. 支持 `m ≥ 1`、`batchCount > 0`，所有数组长度为 `m*batchCount` 个 complex64。
2. 严格按 `row*batchCount+batch` 寻址，不得转置或重排输入。
3. `x` 在原地址从 RHS 写回解；`dl/d/du` 求解前后逐元素保持不变。
4. 提供 workspace 查询与执行接口；查询与执行使用相同 `(algo,m,batchCount)`；workspace 基地址 128 字节对齐。
5. 三种算法独立实现，algo 不被静默替换；非法 algo 同步拒绝。
6. 绑定 handle 的 stream，保持异步语义；不得在 API 内做隐式同步。
7. 覆盖空指针、尺寸乘积溢出、workspace 对齐、m/batchCount 边界、重复调用等情况；设备、dtype、shape 与资源不足由适配层/契约处理并记录。
8. 交付 Ascend C Kernel、公共 C 接口、PyTorch 封装、UT/ST、README/接口文档、精度/性能/内存验收资产。

## 需求拆解

| 编号 | 需求 | 拆解说明 |
| --- | --- | --- |
| R1 | complex64 数据通路 | 每元素两个 float32 分量；real 偏移 0，imag 偏移 4；大小 8 字节 |
| R2 | 交错布局 | 四个数组统一 `[m,batchCount]` row-major interleaved；不接受 strided |
| R3 | 三算法 | algo=0 Thomas、algo=1 部分选主元 LU、algo=2 QR；独立分支，不互相替代 |
| R4 | 原位更新 | `x` 输入 RHS、输出解；`dl/d/du` 只读且逐元素不变 |
| R5 | Workspace | 查询/执行一致；128 字节对齐；按 algo 给出规模公式与上界 |
| R6 | 数值稳定 | Smith 复数除法；QR 使用缩放 hypot；特殊值/奇异输入分类诊断 |
| R7 | 异步与错误 | 绑定 stream；host 校验失败同步返回；发射失败返回执行错误；设备错误由调用方同步流观察 |
| R8 | 精度 | 与 CPU complex128 Golden 的实/虚分量分别满足混合容差；通过率与最大绝对误差双门槛 |
| R9 | 性能 | 203 条性能用例逐例满足 GPU/NPU Kernel 比值 ≥ 0.3；同 algo 比较 |
| R10 | 内存 | 额外峰值满足比例门槛；workspace 上界满足任务书路线要求 |
| R11 | 工程 | 公共头/导出、README、UT/ST、ATK 资产、复现日志与哈希 |
| R12 | 兼容 | 不改变既有 float32/其他 complex 接口；新增类型与符号保持 ABI 清晰 |

## 接口定义

### 公共复数类型

任务要求公共类型为 `aclsparseComplex64`，包含两个 `float` 成员 `real` 与 `imag`。设计新增该类型，并在公共头中做布局断言：

```cpp
typedef struct aclsparseComplex64 {
    float real;  // offset 0
    float imag;  // offset 4
} aclsparseComplex64;

static_assert(sizeof(aclsparseComplex64) == 8, "complex64 must be 8 bytes");
static_assert(offsetof(aclsparseComplex64, real) == 0, "real must be at offset 0");
static_assert(offsetof(aclsparseComplex64, imag) == 4, "imag must be at offset 4");
```

该类型与仓库既有的 `aclsparseComplex {float x; float y;}` 二进制布局一致（均为连续两个 float32），但成员命名遵循任务书。实现内部统一通过 `real/imag` 访问；Torch 封装将 complex64 张量按 8 字节元素直接映射，不做逐元素转换。

布局断言在 C++ 编译单元使用 `static_assert`；C 编译单元由 UT 对 `sizeof` 与 `offsetof` 做运行时断言，确保公共头在不同语言环境下都被验证。

### 求解接口

```cpp
aclsparseStatus_t aclsparseCgtsvInterleavedBatch(
    aclsparseHandle_t handle, int algo, int m,
    aclsparseComplex64* dl, aclsparseComplex64* d,
    aclsparseComplex64* du, aclsparseComplex64* x,
    int batchCount, void* workspace);
```

- `dl/d/du` 在 ABI 上保持可写指针类型，以对齐 cuSPARSE 声明；实现内部按只读使用，求解后逐元素不变。
- `x` 为输入/输出原地缓冲。
- `workspace` 至少为 `bufferSizeExt` 返回值，且基地址 128 字节对齐。

### Workspace 查询接口

```cpp
aclsparseStatus_t aclsparseCgtsvInterleavedBatch_bufferSizeExt(
    aclsparseHandle_t handle, int algo, int m,
    const aclsparseComplex64* dl, const aclsparseComplex64* d,
    const aclsparseComplex64* du, const aclsparseComplex64* x,
    int batchCount, size_t* bufferSizeInBytes);
```

查询不读取设备数据；`dl/d/du/x` 可为 `nullptr`。`bufferSizeInBytes` 必须为非空 host 输出地址。

## 参数说明

| 参数 | 方向 | 类型 | 语义 | 约束 |
| --- | --- | --- | --- | --- |
| `handle` | 输入 | `aclsparseHandle_t` | 库上下文，携带执行 stream | 非空；已初始化 |
| `algo` | 输入 | `int` | 求解策略 | 0/1/2；其他值拒绝 |
| `m` | 输入 | `int` | 系统阶数 | `m ≥ 1` |
| `dl` | 输入 | `aclsparseComplex64*` | 交错下对角线 `[m,batchCount]` | 非空（执行）；`dl[0,k]=0` |
| `d` | 输入 | `aclsparseComplex64*` | 交错主对角线 `[m,batchCount]` | 非空（执行） |
| `du` | 输入 | `aclsparseComplex64*` | 交错上对角线 `[m,batchCount]` | 非空（执行）；`du[m-1,k]=0` |
| `x` | 输入/输出 | `aclsparseComplex64*` | RHS，求解后原位写回解 | 非空（执行） |
| `batchCount` | 输入 | `int` | 独立系统数 | `batchCount ≥ 1` |
| `bufferSizeInBytes` | 输出 | `size_t*` | 查询得到的 workspace 字节数 | 非空 host 地址 |
| `workspace` | 输入 | `void*` | 临时工作区 | 容量 ≥ 查询值；128 字节对齐；`m>1` 时非空 |

所有数组长度为 `m*batchCount` 个 complex64。位置按 `row*batchCount+batch` 计算；任何地址计算前必须完成尺寸乘积溢出检查。

## 需求追踪矩阵

| 需求 | 设计落点 | 验证方式 |
| --- | --- | --- |
| R1 complex64 | 公共类型 + Kernel 复数运算库 | UT 布局断言；ST 复数结果 |
| R2 交错布局 | offset 公式 + 跨 batch 合并访问 | ACC-001/003；交错寻址专项 |
| R3 三算法 | algo 分支 + 独立伪代码 | 三种 algo 精度/性能逐例 |
| R4 原位/系数保护 | x 原地写；dl/d/du 只读 | 字节级 before/after 比较 |
| R5 workspace | 查询/执行共用 `WorkspaceSize` | 查询/执行一致性、对齐、m=1 |
| R6 数值稳定 | Smith 除法、缩放 hypot、Givens | 特殊值/奇异/ACC |
| R7 异步/错误 | stream 绑定 + 发射错误检查 | UT 错误码；stream 异步用例 |
| R8 精度 | 混合容差 + 残差 | ATK 200+800 |
| R9 性能 | SIMT + 合并访问 + 有界 workspace | 203 逐例 GPU/NPU |
| R10 内存 | slot 复用 + Wcap | HBM 峰值/额外峰值 |
| R11 工程 | 目录/README/UT/ST | 交付件清单 |
| R12 兼容 | 新增符号/类型，不改旧接口 | 构建与回归 |

# 详细设计（required）

## 算子分析

### 数学定义

对每个 batch $k$：

$$
\begin{bmatrix}
d_0 & u_0 & & & \\
l_1 & d_1 & u_1 & & \\
 & \ddots & \ddots & \ddots & \\
 & & l_{m-2} & d_{m-2} & u_{m-2} \\
 & & & l_{m-1} & d_{m-1}
\end{bmatrix}
\begin{bmatrix}
x_0\\x_1\\\vdots\\x_{m-2}\\x_{m-1}
\end{bmatrix}
=
\begin{bmatrix}
b_0\\b_1\\\vdots\\b_{m-2}\\b_{m-1}
\end{bmatrix}
$$

其中 $l_i=\text{dl}[i,k]$、$d_i=\text{d}[i,k]$、$u_i=\text{du}[i,k]$、$b_i=x[i,k]$。边界 $l_0=0$、$u_{m-1}=0$。

### 支持数据类型

| 类别 | 类型 | 说明 |
| --- | --- | --- |
| 数值 | complex64 | 两个连续 float32：real、imag |
| 计算精度 | float32 分量运算 | 复数乘加使用 `fmaf`；除法使用 Smith 算法；模长使用缩放 hypot |
| 参考精度 | complex128 | 仅 CPU Golden 使用 |

不支持 complex128、float64、float32 实数接口；实数接口由既有 `SgtsvInterleavedBatch` 提供。

### 支持形状与范围

- `m ≥ 1`，`batchCount ≥ 1`；
- 四个数组各 `m*batchCount` 个 complex64；
- 支持 `m=1`（退化为逐 batch 标量除法）、`m=2`、`m=3` 与非幂次尺寸；
- 支持 `batchCount=1`、非 2 的幂、超大 batch；
- 逻辑形状固定为 `[m,batchCount]`，无 padding、无 stride 参数；
- 尺寸乘积须在地址访问前完成溢出检查。

### 交错布局与访问模式

对固定行 $i$，所有 batch 的元素在内存中连续：

```text
dl[i*batchCount + 0], dl[i*batchCount + 1], ..., dl[i*batchCount + batchCount-1]
```

Kernel 将相邻 batch 映射到相邻 SIMT lane，使同一行的 load/store 在 warp/block 内合并为连续事务。跨行步长为 `batchCount*8` 字节。该访问模式是本算子性能设计的基础。

## 总体方案

### 软件分层与落位

```text
ops-sparse/
├── include/cann_ops_sparse.h                         # 新增 aclsparseComplex64 与两个 API 声明
├── sparse/
│   └── cgtsv_interleaved_batch/
│       ├── README.md                                 # 语义/接口/参数/约束/示例
│       ├── cgtsv_interleaved_batch_api.cpp           # 公共 C 入口与状态码映射
│       ├── cgtsv_interleaved_batch_backend.h         # 后端分发声明
│       ├── cgtsv_interleaved_batch_workspace.h       # workspace 公式（host/kernel 共用）
│       └── arch35/
│           ├── cgtsv_interleaved_batch_host.cpp      # 校验、tiling、launch
│           ├── cgtsv_interleaved_batch_kernel.cpp    # SIMT Kernel 与三算法
│           ├── cgtsv_interleaved_batch_kernel.h      # kernel_do 声明
│           └── cgtsv_interleaved_batch_tiling_data.h # TilingData
├── test/cgtsv_interleaved_batch/                     # gtest UT
└── torch_extension/cann_ops_sparse/ops/...           # PyTorch facade
```

- `arch35` 为目标实现；本任务不要求 arch22。
- 编译期由 `--soc` 选择 950PR/950DT；两者共用 DAV_3510 源文件。
- 既有 `SgtsvInterleavedBatch`、`SgpsvInterleavedBatch`、`Cgtsv2` 的源文件与符号保持不变。

### 执行时序

```text
应用：
  1. 设置 handle 的 stream（aclsparseSetStream）
  2. bufferSizeExt(handle, algo, m, dl, d, du, x, batchCount, &bytes)
  3. 分配 >= bytes 的设备 workspace，并按 128 字节对齐
  4. aclsparseCgtsvInterleavedBatch(handle, algo, m, dl, d, du, x, batchCount, ws)
  5. 在调用方 stream 上同步，读取 x

库内：
  Validate -> WorkspaceSize/Launch 参数计算 -> 单 Kernel 下发 -> Peek 发射错误 -> 返回
```

实现不做 host-device 同步；成功返回表示校验通过且 Kernel 已成功入队，设备执行错误由调用方同步 stream 时观察。

### 算法选择语义

- `algo=0`：无主元前向消元 + 后向回代；
- `algo=1`：部分选主元 LU，每列比较当前主元与下一条对角元素，按模长选主元；
- `algo=2`：Givens 旋转 QR，消去下对角线后对 R 回代。

Host 校验 `algo ∈ {0,1,2}`，否则返回 `ACL_SPARSE_STATUS_INVALID_VALUE`。Kernel 根据 `tiling.algo` 走固定分支；同一 block 内所有线程 algo 一致，分支不产生 warp 内发散。

## Host 侧设计

### 参数校验

校验顺序与返回码：

| 检查 | 条件 | 返回 |
| --- | --- | --- |
| handle | `handle == nullptr` | `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` |
| algo 范围 | `algo < 0 || algo > 2` | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| m | `m < 1` | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| batchCount | `batchCount < 1` | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 尺寸溢出 | `(uint64_t)m * batchCount > SIZE_MAX / 8` 或超过 `INT64_MAX` | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 空指针（执行） | `dl/d/du/x == nullptr` | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 空指针（查询） | `bufferSizeInBytes == nullptr` | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| workspace（执行） | `m > 1 && workspace == nullptr` | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| workspace 对齐 | `workspace != nullptr && (uintptr_t)workspace % 128 != 0` | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 区间重叠（可选加固） | `dl/d/du/x/workspace` 的可计算字节区间两两重叠 | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 核数 | `GetAivCoreCount() == 0` | `ACL_SPARSE_STATUS_INTERNAL_ERROR` |
| stream | `aclsparseGetStream` 失败 | 透传状态码 |
| Kernel 入队 | `aclrtPeekAtLastError != ACL_SUCCESS` | `ACL_SPARSE_STATUS_EXECUTION_FAILED` |

说明：

- 裸指针 ABI 无法获知设备归属、dtype、逻辑 shape 与分配容量；这些由 PyTorch 封装校验，C 接口在文档中明确调用方责任。
- 尺寸溢出必须在任何地址计算前拒绝；Kernel 内部索引统一使用 `int64_t`。
- 区间重叠检查使用 `uintptr_t` 做溢出安全比较；仅作为防御性加固，不替代调用方契约。
- 查询接口不读取设备数据，`dl/d/du/x` 可为空；但仍校验 handle、algo、m、batchCount 与输出指针。

### Workspace 查询

定义：

| 符号 | 含义 |
| --- | --- |
| `T = 64` | 每个 SIMT block 的线程数（lane 组宽度） |
| `C = GetAivCoreCount()` | 可用 AIV 物理核数 |
| `R(algo)` | 每个系统每行的临时 complex64 数：algo0=1，algo1=3，algo2=3 |
| `rowBytes = 8` | complex64 字节数 |
| `slotBytes = R * align128(m * rowBytes)` | 单系统槽位字节数，每个数组分别 128 字节对齐 |
| `Wcap = 64 MiB` | workspace 软上限（67,108,864 B） |

查询公式（`m > 1`）：

```text
maxSlots   = max(1, floor(Wcap / slotBytes))
target     = min(batchCount, C * T, maxSlots)
blocks     = ceil(target / T)
gridStride = blocks * T
activeSlots= min(batchCount, gridStride)
W          = activeSlots * slotBytes
```

- `m == 1` 时 `W = 0`，允许 `workspace == nullptr`。
- `W` 已按 128 字节对齐（`slotBytes` 为 128 的倍数）。
- 向上取整 `blocks` 可能使 `gridStride > maxSlots`，最坏多出不足 `T` 个槽位；在验收规模（`m ≤ 4096`）下额外量不超过约 6 MiB，故 `W ≤ 70 MiB < 112 MiB`。
- 查询结果依赖实际设备的 AIV 核数 `C`；查询与执行必须在同一设备/同一 handle 语境下进行，避免跨设备得到的容量差异。
- 查询与执行共用同一 `WorkspaceSize(algo,m,batchCount)` 实现，避免两处公式漂移；UT 对多组参数做一致性断言。
- 实现不在库内额外分配设备内存；Kernel 的所有临时量均来自调用方 workspace，`x` 与原输入数组之外无隐藏缓冲。

各 algo 的槽位内容：

| algo | `R` | 槽位数组 | 用途 |
| --- | ---: | --- | --- |
| 0 | 1 | `diagPrime[m]` | 前向消元得到的 $d'_i$，供回代使用 |
| 1 | 3 | `uDiag[m]`、`uSuper1[m]`、`uSuper2[m]` | 选主元 LU 的 U 三条对角线，供回代使用 |
| 2 | 3 | `rDiag[m]`、`rSuper1[m]`、`rSuper2[m]` | QR 的 R 三条对角线，供回代使用 |

变换后的 RHS（$b'_i$ 或 $y_i$）始终原位存放在 `x` 中，不额外占用 workspace。

### 分核与 Tiling

采用 SIMT 模型，一线程处理一个 batch 系统：

- `numBlocks = blocks = ceil(target/T)`，并受 `C` 与 `maxSlots` 约束；
- `gridStride = blocks*T`，Kernel 以 grid-stride 方式遍历 batch；
- 同一 wave 内，全局线程 `slot = blockIdx.x*T + threadIdx.x` 处理 batch `batch = wave*gridStride + slot`；
- 相邻线程对应相邻 batch，固定行的访问连续，利于合并；
- `slot` 同时作为 workspace 槽位索引，不同 wave 复用同一槽位，workspace 规模与 `batchCount` 解耦；
- 当 `batchCount` 很大时，通过多 wave 顺序处理；当 `batchCount` 很小时，减少 block 数，避免空 block。

TilingData：

```cpp
struct CgtsvInterleavedBatchTilingData {
    int32_t m;
    int32_t batchCount;
    int32_t algo;
    int32_t gridStride;
    int32_t blocks;
};
```

`blocks` 同时作为 Kernel 参数传入，保持与仓库既有 SIMT 算子的写法一致。

### 启动与异步

```text
st = Validate(...)
if st != SUCCESS: return st
st = aclsparseGetStream(handle, &stream)
if st != SUCCESS: return st
cores = GetAivCoreCount()
if cores == 0: return INTERNAL_ERROR
tiling = BuildTiling(algo, m, batchCount, cores)
(void)aclrtGetLastError(ACL_RT_THREAD_LEVEL)   // 清除线程级历史错误，便于归因
cgtsv_interleaved_batch_kernel_do(dl, d, du, x, workspace, tiling, blocks, stream)
if aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) != ACL_SUCCESS:
    return EXECUTION_FAILED
return SUCCESS
```

- 单次调用只下发一个 Kernel，避免多 Kernel 的启动开销与中间状态。
- 不清零 workspace：三种算法在前向阶段都会显式写入回代所需的所有元素；末行/次末行的越界对角线写 0，保证回代读取确定。
- 不在 API 内调用 `aclrtSynchronizeStream`。

## Kernel 侧设计

### SIMT 线程模型

Kernel 采用 `KERNEL_TYPE_AIV_ONLY`，通过 `asc_vf_call` 以 `dim3{T}` 启动：

```cpp
for (uint32_t batch = blockIdx.x * T + threadIdx.x;
     batch < batchCount;
     batch += gridStride) {
    slot = blockIdx.x * T + threadIdx.x;
    switch (algo) {
        case 0: ThomasSystem(dl, d, du, x, wsSlot(slot), m, batchCount, batch); break;
        case 1: LuSystem(dl, d, du, x, wsSlot(slot), m, batchCount, batch);      break;
        case 2: QrSystem(dl, d, du, x, wsSlot(slot), m, batchCount, batch);      break;
    }
}
```

- 每个线程只读写自己的 `batch` 列，天然保证 batch 隔离；
- 行内状态（当前主元行、RHS）保存在寄存器，减少 GM 往返；
- 行索引使用增量：`idx = i*batchCount + batch`，每行 `idx += batchCount`，避免循环内 64 位乘法；
- 对 `m=1` 直接 `x[batch] = x[batch] / d[batch]`，不访问 workspace。

### 复数运算库

实现一组 `__simt_callee__ inline` 辅助函数，复数按 `{real, imag}` 值类型在寄存器中传递。

#### 加、减、乘

```text
add(a,b) = {a.re+b.re, a.im+b.im}
sub(a,b) = {a.re-b.re, a.im-b.im}
mul(a,b) = {fmaf(-a.im, b.im, a.re*b.re), fmaf(a.re, b.im, a.im*b.re)}
```

#### 结构化零保护

当乘数在结构上为 0（如 `dl[0]`、`du[m-1]`、选主元产生的零元素）时，跳过 `0*other`：
若 `factor == 0`，`subProduct(value, factor, other)` 直接返回 `value`。该保护避免结构性零与 `Inf/NaN` 相乘产生与当前系统无关的污染，同时保持 IEEE 语义下的奇异传播。

#### Smith 复数除法

设 $a=a_r+ia_i$，$b=b_r+ib_i$：

若 $|b_r| \ge |b_i|$：

$$
t=\frac{b_i}{b_r},\quad
\text{den}=b_r+b_i t,\quad
q_r=\frac{a_r+a_i t}{\text{den}},\quad
q_i=\frac{a_i-a_r t}{\text{den}}
$$

否则：

$$
t=\frac{b_r}{b_i},\quad
\text{den}=b_r t+b_i,\quad
q_r=\frac{a_r t+a_i}{\text{den}},\quad
q_i=\frac{a_i t-a_r}{\text{den}}
$$

特例：

- `b.imag == 0` 且分子有限：`{a.re/b.re, a.im/b.re}`；
- `b.real == 0` 且分子有限：`{a.im/b.im, -a.re/b.im}`；
- 分母为 0：按 IEEE 传播 `Inf/NaN`，并保留零的符号；
- 上述特例避免 Smith 分支在实轴/虚轴分母上引入不必要的舍入。

#### 模长与 hypot

```text
mag(z):
    s = max(|z.re|, |z.im|)
    if s == 0: return 0
    return s * sqrt((z.re/s)^2 + (z.im/s)^2)

hypot(x,y):
    s = max(|x|, |y|)
    if s == 0: return 0
    return s * sqrt((x/s)^2 + (y/s)^2)
```

缩放避免 $x^2+y^2$ 的中间溢出/下溢；非有限输入按 IEEE 传播，作为特殊值诊断处理。

#### 复数 Givens 旋转

给定主元 $a$ 与待消元素 $b$，求实数 $c\ge 0$ 与复数 $s$：

$$
r=\text{hypot}(|a|,|b|),\quad
c=\frac{|a|}{r},\quad
s=\frac{a}{|a|}\cdot\frac{\overline{b}}{r}\quad(a\ne 0)
$$

- `r == 0`：`c=1, s=0`；
- `a == 0, b != 0`：`c=0, s=\overline{b}/|b|`；
- `b == 0`：`s=0`。

对行 $i$、$i+1$ 的列 $j\in\{i,i+1,i+2\}$ 及 RHS 应用：

$$
\text{row}_i' = c\,\text{row}_i + s\,\text{row}_{i+1},\qquad
\text{row}_{i+1}' = -\overline{s}\,\text{row}_i + c\,\text{row}_{i+1}
$$

旋转保范数，QR 无主元增长问题。

### algo=0：Thomas

前向消元（`i=1..m-1`）：

```text
d'[0] = d[0]
b'[0] = x[0]
for i = 1 .. m-1:
    w    = (dl[i] == 0) ? 0 : CDiv(dl[i], d'[i-1])
    d'[i] = d[i] - CMul(w, du[i-1])
    b'[i] = x[i] - CMul(w, b'[i-1])
    ws.diagPrime[i] = d'[i]
    x[i] = b'[i]
```

后向回代（`i=m-1..0`）：

```text
x[m-1] = CDiv(b'[m-1], d'[m-1])
for i = m-2 .. 0:
    x[i] = CDiv(b'[i] - CMul(du[i], x[i+1]), d'[i])
```

- `b'[i]` 原位写入 `x[i]`；
- `d'[i]`（`i≥1`）写入 workspace；`d'[0]` 直接读只读的 `d[0]`；
- `dl[0]` 与 `du[m-1]` 不参与计算，不产生越界读取；
- 无主元：奇异或接近奇异时 `CDiv` 产生 `Inf/NaN`，作为该 batch 的诊断信号，不作 host 同步错误返回。

### algo=1：部分选主元 LU

采用流式两行状态实现，不显式存储 L 乘子与置换数组：

- 当前主元行 `P = {pDiag, pSuper1, pSuper2, pRhs}`，分别对应列 `i`、`i+1`、`i+2` 与 RHS；
- 下一行 `N = {nSub, nDiag, nSuper, nRhs}`，分别对应列 `i`、`i+1`、`i+2` 与 RHS。

初始化 `P = row0 = {d[0], du[0], 0, x[0]}`，`N = row1 = {dl[1], d[1], du[1], x[1]}`。对 `i = 0 .. m-2`：

```text
if mag(N.nSub) > mag(P.pDiag):                 // 选主元：交换第 i、i+1 行的三元素状态
    tmp = {P.pDiag, P.pSuper1, P.pSuper2, P.pRhs}
    P   = {N.nSub, N.nDiag, N.nSuper, N.nRhs}
    N   = tmp
factor = (N.nSub == 0) ? 0 : CDiv(N.nSub, P.pDiag)
N.nDiag  = N.nDiag  - CMul(factor, P.pSuper1)
N.nSuper = N.nSuper - CMul(factor, P.pSuper2)
N.nSub   = 0
N.nRhs   = N.nRhs   - CMul(factor, P.pRhs)

store ws.uDiag[i]   = P.pDiag
store ws.uSuper1[i] = P.pSuper1
store ws.uSuper2[i] = P.pSuper2
x[i] = P.pRhs                                   // 行 i 的变换后 RHS

// 行 i+1 成为下一列的主元行：diag/super1 来自 N，super2 暂为 0
P = {N.nDiag, N.nSuper, 0, N.nRhs}
if i + 2 < m:
    N = {dl[i+2], d[i+2], du[i+2], x[i+2]}
```

循环结束后，`P` 即第 `m-1` 行；写入 `ws.uDiag[m-1] = P.pDiag`、`ws.uSuper1[m-1] = 0`、`ws.uSuper2[m-1] = 0`、`x[m-1] = P.pRhs`。

要点：

- 换行只交换两行的状态与 RHS 寄存器，**不交换 `x[i]`、`x[i+1]` 的内存**；`x[i]` 在该行最终确定时写入，避免读到尚未变换的旧 RHS。
- 不存储 L 乘子与置换数组；回代只需 U。
- 最后两行的越界上对角线按 0 写入；最后一行的 `uSuper1/uSuper2` 为 0。

后向回代：

```text
x[m-1] = CDiv(x[m-1], ws.uDiag[m-1])
x[m-2] = CDiv(x[m-2] - CMul(ws.uSuper1[m-2], x[m-1]), ws.uDiag[m-2])
for i = m-3 .. 0:
    t = x[i] - CMul(ws.uSuper1[i], x[i+1])
    t = t - CMul(ws.uSuper2[i], x[i+2])
    x[i] = CDiv(t, ws.uDiag[i])
```

数值特性：部分选主元抑制增长因子，适用于一般良态系统；若某列主元与下一条对角元素同时为 0，则奇异，`CDiv` 产生 `Inf/NaN`。

### algo=2：QR / Givens

第 `i` 列（`i = 0 .. m-2`）：

```text
// 保存旧主元行，避免更新顺序错误
oldP = {P.pDiag, P.pSuper1, P.pSuper2, P.pRhs}
compute c, s, r via complex Givens(P.pDiag, N.nSub)

// 更新行 i：R 的第 i 行
P.pDiag   = c*oldP.pDiag   + s*N.nSub      // 数值上等于 r
P.pSuper1 = c*oldP.pSuper1 + s*N.nDiag
P.pSuper2 = c*oldP.pSuper2 + s*N.nSuper
P.pRhs    = c*oldP.pRhs    + s*N.nRhs

// 更新行 i+1；nSub 数值上应为 0，可不回写
N.nDiag   = -conj(s)*oldP.pSuper1 + c*N.nDiag
N.nSuper  = -conj(s)*oldP.pSuper2 + c*N.nSuper
N.nRhs    = -conj(s)*oldP.pRhs    + c*N.nRhs

store ws.rDiag[i]   = P.pDiag
store ws.rSuper1[i] = P.pSuper1
store ws.rSuper2[i] = P.pSuper2
x[i] = P.pRhs

// 行 i+1 成为下一列的主元行：diag/super1 来自 N，super2 暂为 0
P = {N.nDiag, N.nSuper, 0, N.nRhs}
if i + 2 < m:
    N = {dl[i+2], d[i+2], du[i+2], x[i+2]}
```

循环结束后，`P` 即第 `m-1` 行；写入 `ws.rDiag[m-1] = P.pDiag`、`ws.rSuper1[m-1] = 0`、`ws.rSuper2[m-1] = 0`、`x[m-1] = P.pRhs`。最后两行的越界上对角线按 0 写入。

后向回代（R 上带宽 2）：

```text
x[m-1] = CDiv(x[m-1], ws.rDiag[m-1])
x[m-2] = CDiv(x[m-2] - CMul(ws.rSuper1[m-2], x[m-1]), ws.rDiag[m-2])
for i = m-3 .. 0:
    t = x[i] - CMul(ws.rSuper1[i], x[i+1])
    t = t - CMul(ws.rSuper2[i], x[i+2])
    x[i] = CDiv(t, ws.rDiag[i])
```

边界：`m=1` 直接标量除法；`m=2` 只需一次旋转；最后两行的 `rSuper2` 按 0 写入。

### 边界、特殊值与 batch 隔离

- **m=1**：`x[batch] = CDiv(x[batch], d[batch])`；不访问 workspace；`bufferSizeExt` 返回 0。
- **m=2/3**：使用通用循环；`m=2` 时行状态中的 `super2` 为 0。
- **结构零**：`dl[0]`、`du[m-1]`、选主元/旋转产生的零元素不参与乘法；由 `SubProduct` 的零因子保护实现。
- **NaN/Inf 输入**：按 IEEE 复数运算传播；同一 batch 内的位置遵循算术规则；其他 batch 不受影响。
- **奇异系统**：不做 host 端逐系统错误返回；`CDiv` 除零产生 `Inf/NaN`，测试侧按“诊断用例”分类，不纳入普通精度通过率。同一 `batchCount` 中仍有定义明确的系统时，继续与 CPU Golden 比较其解，只把诊断系统的解作为分类证据单独统计。
- **algo=0 不适用的输入**：非对角占优、接近奇异或对舍入敏感的系统单独记录；不静默切换到 algo=1/2。
- **batch 隔离**：线程只访问 `batch` 列；workspace 槽位按线程独立；不存在跨 batch 的读写或共享归约。

### Workspace 布局

Workspace 基地址 `W0` 由 host 校验为 128 字节对齐。第 `s` 个槽位起始于：

```text
slotBase(s) = W0 + s * slotBytes
slotBytes   = R * align128(m * 8)
```

槽位内数组：

| algo | 偏移 0 | 偏移 `align128(m*8)` | 偏移 `2*align128(m*8)` |
| --- | --- | --- | --- |
| 0 | `diagPrime[m]` | — | — |
| 1 | `uDiag[m]` | `uSuper1[m]` | `uSuper2[m]` |
| 2 | `rDiag[m]` | `rSuper1[m]` | `rSuper2[m]` |

- 每个数组内部元素为 complex64，按行索引 `i` 连续；
- 槽位之间不重叠；不同 wave 复用同一槽位；
- 前向阶段写入回代所需的所有元素；越界对角线写 0；
- 不写 `dl/d/du`，不写 `x` 之外的输入区域。

## 精度设计

### 误差来源

1. 前向消元/旋转中的 float32 舍入；
2. 复数除法与模长的中间量；
3. 长系统（`m` 达 4096）的误差累积；
4. 矩阵条件数与增长因子。

### 控制措施

- 复数乘法使用 `fmaf` 减少一次舍入；
- 除法使用 Smith 算法，避免分母平方溢出/下溢；
- QR 的模长与 Givens 使用缩放 hypot，避免中间溢出；
- 选主元 LU 按模长选主元，抑制增长；
- 仅使用 float32 分量运算，不引入低精度中间类型；
- 对结构性零跳过乘法，避免非有限值污染无关分量；
- 若验收发现长系统系统性超差，可在保持接口与 algo 语义不变的前提下，在 `algo=1/2` 增加补偿累加或 twofold 中间量作为后续优化；默认设计不引入，以控制复杂度与性能。

### 精度判据

对每个复数解的实部与虚部分别判定：

$$
|a-g| \le 2^{-13} + 2^{-13}|g|
$$

- 通过元素比例须达到 0.99；实部、虚部分量任一失败即整例失败；
- 最大有限绝对误差不超过 $\max(10^{-2}, 32\,\text{ULP}(g_{\text{low}}))$；
- `g_low` 取最大有限绝对误差位置的 Golden 值，按 RNE 收窄到 float32，ULP 取朝 `+Inf` 的相邻 float32 间距；
- 参考值舍入后为无穷时，按同号最大有限值计算 ULP；在可表示范围端点取相邻有限值间距；
- `Inf` 同号计为通过；待测为 `Inf` 而参考有限时，先将参考舍入到输出类型再比较；
- 最大绝对误差只统计两边均为有限值的位置；
- 常规用例中 `NaN` 不判通过；语义明确的特殊值用例独立核对 `NaN/Inf` 位置与 `Inf` 符号，有限位置逐点满足混合容差；`NaN` 的内部编码与符号不参与比较；
- 系数 `dl/d/du` 逐元素字节级不变；解误差与 $AX-B$ 残差同时记录。

### CPU Golden

使用独立 CPU complex128 实现三对角求解（可复用验收工程 `test_cases/acceptance_common/banded.py` 的独立 QR 路径），不复用设备实现或设备输出。Golden 同时输出：

- 解 $X$；
- 残差 $\|AX-B\|_\infty$（按系统）；
- 归一化后向误差；
- 输入是否含 `NaN/Inf`、是否奇异、算法是否适用的分类结果。

## 性能设计

### 复杂度与并行度

- 时间：$O(m\cdot\text{batchCount})$；
- 空间：$O(m\cdot\text{activeSlots}\cdot R)$，与 `batchCount` 解耦；
- 并行：batch 维度映射到 SIMT lane 与 block；同一 wave 覆盖连续 batch；
- 访存：固定行跨 batch 连续，合并访问；跨行步长 `batchCount*8`。

### 访存估算

每个系统每行的近似 GM 流量：

| algo | 读 | 写 | 估计字节/行/系统 |
| --- | --- | --- | ---: |
| 0 | `dl,d,du,x` 各一次 + 回代读 `x,d' / du` | `x` 两次 + `d'` 一次 | ~56 B |
| 1 | `dl,d,du,x` + U 三条回代 | `x` 两次 + U 三条 | ~104 B |
| 2 | `dl,d,du,x` + R 三条回代 | `x` 两次 + R 三条 | ~104 B |

大规模（`m=4096,batchCount=4096`）时 IO 约 0.5–1.7 GB，性能主要受 HBM 带宽约束；小规模时主要受启动开销与单线程串行依赖约束。

### 优化措施

1. **一线程一系统**：避免系统间同步；跨 batch 合并访问。
2. **寄存器驻留**：当前主元行、RHS、旋转系数保留在寄存器，减少 GM 往返。
3. **增量索引**：循环内只做 `idx += batchCount`，避免 64 位乘加。
4. **分支均匀**：algo 与 m 边界分支在 block 内一致，避免 warp 内发散。
5. **快速路径**：分母实部或虚部为 0 时走两次实数除法；结构零跳过乘法。
6. **有界 workspace + grid-stride**：槽位复用，避免大 batch 下的巨量临时内存与 TLB 压力。
7. **单 Kernel**：查询与执行均只下发一个 Kernel；不在 host 侧做逐系统循环。
8. **核数约束**：`blocks` 不超过物理 AIV 核数，避免无效调度。

### 性能验收

- 203 条固定用例覆盖 `m`、`batchCount`、三种 algo 与幂次/非幂次尺寸；末 3 例为 P-001/P-002/P-003 代表场景；
- 性能输入有限、稳定，避免非法矩阵造成虚假低耗时；
- 每例预热 ≥ 10 次、正式采样 ≥ 30 次，取 Kernel 中位数；
- 输入生成、传输、workspace 查询/分配与 RHS 复位在计时区间外；
- 一次调用包含的全部 device kernel 耗时求和后计入本次调用；
- GPU 与 NPU 使用相同 algo、相同物理交错布局、相同 Torch 封装；GPU 按实际 algo 调用对应的 `bufferSizeExt` 与 solve；
- GPU 必须调用 `cusparseCgtsvInterleavedBatch`，禁止用 StridedBatch 或其他 algo 代替；
- 各算法 GPU 基线须实际采集，不能复制其他算法测量值；
- Event 记录在被测 handle stream 上，与 Kernel 明细关联到单次调用；Event 同时报告但不替代 Kernel；
- 逐例判定 `GPU Kernel / NPU Kernel ≥ 0.3`。

GPU 标杆 CSV：`test_cases/performance/gpu_performance_CgtsvInterleavedBatch.csv`。GPU 报告记录设备型号、驱动版本、实际 CUDA/cuSPARSE 版本、内存分配器配置、执行流、algo 参数、代码提交号、ATK JSON 的 SHA256、输入指纹与工具版本。

任务书给出的三个代表 GPU 基线（仅供设计参考，最终以实测为准）：

| 用例 | `m / batchCount / algo` | GPU Kernel / Event（µs） |
| --- | --- | ---: |
| P-001 | 1024 / 128 / 1 | 439.5590 / 467.1040 |
| P-002 | 4093 / 64 / 2 | 2539.1475 / 2554.3040 |
| P-003 | 127 / 4096 / 0 | 89.2495 / 103.6320 |

### 性能风险与预案

- **低 batch（1–3）**时 SIMT 仅少量线程活跃，长系统可能受单线程串行依赖限制。验收门槛为 GPU/NPU ≥ 0.3，GPU 在低 batch 下同样较慢；先用当前 SIMT 方案实测。若个别用例不达标，可在保持 API 与 algo 语义不变的前提下增加：
  - algo=0：按行分块/并行循环约化（PCR）路径；
  - algo=1/2：面板消元 + 2×2 接口 Schur 补求解路径。
  两条路径均作为后续优化，不改变默认数值定义。
- **启动开销**：小 `m` 大 `batch` 时 Kernel 启动与调度占比高；通过减少 block 数与单 Kernel 下发控制。

## 内存设计

### Workspace 规模

按 algo 给出上界（`m ≤ 4096`、`batchCount ≤ 4096` 的验收范围）：

| algo | `R` | `slotBytes`（m=4096） | `maxSlots`（Wcap=64 MiB） | workspace 上界 |
| --- | ---: | ---: | ---: | ---: |
| 0 | 1 | 32,768 B | 2,048 | ≤ 64 MiB |
| 1 | 3 | 98,304 B | 682 | ≤ ~70 MiB |
| 2 | 3 | 98,304 B | 682 | ≤ ~70 MiB |

- 查询结果与执行使用同一公式；
- `m=1` 返回 0；
- 验收规模下 workspace 不超过 112 MiB，满足任务书工作区路线上限；
- 实际执行中仅 `activeSlots` 个槽位被使用，槽位在 wave 间复用，工作集为 `slotBytes` 量级。

### 输入/输出占用

- 四个 complex64 数组：`32*m*batchCount` 字节；
- `x` 原位，只计一个缓冲；
- 4096×4096 时 IO = `32*4096*4096 = 536,870,912 B`，超过 500 MiB 门槛（524,288,000 B），因此内存专项同时准备：
  1. 路线 1：同口径 GPU/NPU 实际峰值比较，NPU 额外峰值 ≤ `max(16 MiB, 1.5×GPU 额外峰值)`；
  2. 路线 2：workspace 上界（≤ ~70 MiB）与设备 L2 查询值（设计目标 112 MiB = 117,440,512 B）比较，并提交实现/访问记录证明片上使用范围。

### 内存采集

- 记录输入准备完成时的 HBM 占用、运行期总峰值、相对基线额外峰值；
- 统计框架内外的实际分配；同一块内存复用只计一次；
- 不只依赖 Torch 分配器统计，结合设备侧内存记录；
- 同一流程测量，避免不同时刻峰值相加；
- 按 algo 分别报告 workspace 查询值、公式、全部验收规模上界与库/运行时临时分配。

## 支持硬件

| 芯片 | 架构 | 支持 | 说明 |
| --- | --- | --- | --- |
| Ascend 950PR | arch35 / DAV_3510 | 是 | 正式验收平台 |
| Ascend 950DT | arch35 / DAV_3510 | 是 | 要求正常运行 |
| Atlas A2/A3 | arch22 / DAV_2201 | 否 | 本任务不要求；不提供 arch22 源文件 |

Kernel 使用 AIV SIMT 路径，不依赖 Cube；`KERNEL_TYPE_AIV_ONLY`。

## 算子约束限制

1. `m ≥ 1`、`batchCount ≥ 1`；四个数组各 `m*batchCount` 个 complex64。
2. 布局固定为 row-major interleaved，偏移 `row*batchCount+batch`；不支持 strided、转置或任意 stride 参数。
3. `dl[0,k]=0`、`du[m-1,k]=0` 为调用方责任；结构零位置不参与有效耦合。
4. `dl/d/du` 在求解后必须逐元素保持不变；`x` 原位更新。
5. `workspace` 基地址 128 字节对齐，容量不少于查询值；`m=1` 可为空。
6. 裸指针 ABI 无法校验设备归属、dtype、shape、分配容量与别名；由 PyTorch 封装与调用方契约保证。容量不足属于调用方违约，API 无法在不解同步的情况下检测。
7. algo=0 不选主元，仅对对角占优或良态系统稳定；奇异/接近奇异输入输出 `Inf/NaN`，作为诊断而非普通精度通过。
8. algo=1/2 对一般良态系统稳定；奇异系统同样按 IEEE 传播。
9. 不支持并发复用同一 workspace；并发调用须使用独立 workspace 与独立 stream。
10. 成功返回仅表示 host 校验与异步派发成功；设备执行错误在调用方同步 stream 时观察。
11. 不支持 complex128、double、float32 实数签名；不改变既有接口。
12. 本任务仅提供 arch35 实现；其他架构返回不支持或编译期不提供。

# 可维可测分析

## 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度 | 与独立 CPU complex128 Golden 比较；实/虚分量分别满足 `abs(a-g) ≤ 2^-13 + 2^-13*abs(g)` 的比例 ≥ 0.99；最大有限绝对误差 ≤ `max(1e-2, 32*ULP(g_low))`；系数逐元素不变；记录残差 | 任务书 3.2；混合容差标准 2.1–2.3 |
| 特殊值 | 普通用例 `NaN` 不判通过；`Inf` 分类与符号一致；特殊值用例独立核对位置与符号；奇异/非有限诊断单列 | 任务书 3.2 |
| 性能 | 203 条逐例 `GPU Kernel / NPU Kernel ≥ 0.3`；Kernel 为主，Event 参考；同 algo 比较 | 任务书 3.3 |
| 内存 | NPU 额外峰值 ≤ `max(16 MiB, 1.5×GPU 额外峰值)`；超过 500 MiB 时按路线 1 或路线 2 举证 | 任务书 3.4 |
| 工程 | UT/ST、README、接口说明、复现日志、哈希、未测项标记 | 任务书 3.5/4 |

## 测试设计

### UT（gtest）

| 类别 | 用例 |
| --- | --- |
| Host 校验 | 空 handle；algo=-1/3；m=0/-1；batchCount=0；执行空指针；查询空输出指针；未对齐 workspace；m>1 空 workspace；尺寸溢出；m=1 空 workspace |
| Workspace | 三种 algo 的公式金值；查询/执行一致性；128 字节对齐；m=1 返回 0；不同 `m/batchCount` 组合；容量不足用 canary/内存工具验证（契约外，API 不同步检测） |
| 数值正确性 | m=1/2/3/7/31/63；batchCount=1/2/3/17；三种 algo；与 CPU complex128 Golden 比较 |
| 布局 | 手工构造可区分 batch 的系统，核验 `row*batchCount+batch` 寻址 |
| 系数保护 | 调用前后 `dl/d/du` 字节级相等 |
| 原位更新 | `x` 原地址写回解；无额外输出分配 |
| batch 隔离 | 单 batch 注入 `NaN/Inf` 或奇异，其他 batch 仍与 Golden 一致 |
| 特殊值 | `NaN`、`±Inf`、有符号零、奇异；分类与位置记录 |
| 重复调用 | 同一 handle/stream 多次调用；不同 algo 交替调用 |
| 异步 | 调用后未同步前不读取结果；同步后结果正确 |
| 错误路径 | 发射失败模拟（可选）；非法参数不启动 Kernel |

### ST / ATK 精度

- 固定 200 条：`test_cases/accuracy_fixed_200.json`；
- 随机 800 条：`test_cases/accuracy.yaml` 现场生成，固定种子；
- 两集合均嵌入 ACC-001/002/003：
  - ACC-001：`m=257,batchCount=32`，algo=0/1/2，严格对角占优，核对交错寻址、复数误差、残差、系数不变；
  - ACC-002：`m=2048,batchCount=64`，algo=1/2，长向量、批间无串扰；
  - ACC-003：`m=63,batchCount=17`，algo=0/1/2，非幂次边界、非法枚举与输入保护。
- 普通采样：实部/虚部均匀 `[-5,5]` 与正态各 50%；正态均值 `[-5,5]`、标准差 `[0.1,2]`，逐例记录；
- ATK 原始采样按记录的确定性规则构造成算法适用矩阵（严格对角占优、受控条件数、零值/特殊值/结构约束映射），规则与 seed 一并写入用例元数据；
- 特殊值/奇异：按 CPU 分类单独诊断，保存 NPU 返回状态、输出分类、输入系数与保护区域不变证据；
- 同一 JSON 包含普通、ACC、特殊值；每例保存 seed、实际采样配置、algo、比较器和实际执行的后端；
- 验收直接传入交错布局数据，适配层不得转置或重排；从 `x` 的原地址读回解；
- 通过率以全部元素为分母；同号无穷计为通过；`NaN` 的内部编码与符号不参与比较；
- 小阶边界（`m=1/2/3`）按声明范围用独立 CPU Golden 核对 950PR 输出与错误行为约定。

### ATK 环境

验收启动时从发布仓安装最新已发布的 ATK wheel；用例生成与运行使用同一版本，分别执行 `atk case` 与 `atk task`。记录 `python -m pip show atk` 的版本、wheel 文件名与发布标签。

### 错误与资源分类

验收报告将失败按三类分开统计，不得合并为同一“失败”计数：

- **非法参数**：handle、algo、m、batchCount、空指针、workspace 对齐、尺寸溢出；返回同步错误码，不启动 Kernel。
- **资源不足**：workspace 容量不足（裸指针契约外，由 canary/内存工具验证）、设备内存分配失败、AIV 核数获取失败。
- **适配错误**：device、dtype、shape、连续性、架构不匹配；由 Torch 封装或注册层拒绝，并给出明确异常。

未执行的设备验证明确标注“未验证”；不填写估算基线。

### 性能

- 203 条固定用例：`test_cases/official_performance.json`；
- GPU 与 NPU 读取同一清单，逐例核对输入指纹；
- 预热 ≥ 10、采样 ≥ 30，取 Kernel 中位数；
- 保存 trace、输入指纹、设备/软件版本、algo、异步条件与原始样本；
- 对比脚本输出逐例比值与失败清单。

### 内存

- 按 algo 分别采集 workspace 查询值、实际分配、峰值；
- 输入准备完成时基线、运行期总峰值、额外峰值，并报告输入基线、实际峰值、额外峰值、库内与底层库/运行时分配来源；
- GPU 端按实际 algo 调用对应的 `bufferSizeExt` 与 solve 接口；NPU 与 GPU 使用同一测量范围；
- 超过 500 MiB 的专项按路线 1 与路线 2 分别举证；
- 记录 `ACL_DEV_ATTR_L2_CACHE_SIZE` 原始字节数、实际设备型号；
- 记录芯片、驱动、固件、CANN、编译器、OS、Python、PyTorch、torch_npu、ATK 与 ops-sparse 提交号；
- 禁止虚构 GPU 基线、L2 容量、workspace 查询值或峰值数据；未执行项标记“未验证”。

## 兼容性分析

- 新算子，不改变既有 `SgtsvInterleavedBatch`、`SgpsvInterleavedBatch`、`Cgtsv2` 等接口与符号。
- 公共头新增 `aclsparseComplex64` 与两个 API 声明；新类型为独立 struct，布局与既有 `aclsparseComplex` 二进制兼容，但不改变既有类型的成员命名。
- 求解接口保持 `dl/d/du` 可写指针的 ABI，不改为 `const`，避免与 cuSPARSE 声明产生 ABI 差异；实现内部只读。
- 新增 `sparse/cgtsv_interleaved_batch/` 目录与构建目标；不影响既有构建。
- Torch facade 新增算子入口，遵循仓库 `TORCH_NPU_SPARSE_FACADE_APIS` 收集机制；不改变既有 Python 接口。
- 不支持 arch22 不构成兼容性回归：既有 arch22 算子保持不变，本算子仅在 arch35 编入。

## 风险与应对

| 风险 | 影响 | 应对 |
| --- | --- | --- |
| float32 长链误差累积 | 个别长系统精度超差 | ACC 使用对角占优构造；实测评估；必要时为 algo=1/2 增加补偿/twofold 中间量（不改接口与算法语义） |
| 低 batch 下并行度不足 | 个别性能用例不达标 | 先实测；必要时增加 algo=0 PCR 或 algo=1/2 面板 Schur 路径 |
| workspace 容量无法从裸指针校验 | 调用方传入不足容量时无法同步报错 | 文档明确契约；查询返回精确值；ST 用 canary/内存工具验证越界；PyTorch 封装按查询值分配 |
| 设备/dtype/shape/别名无法在 C ABI 校验 | 非法调用可能进入 Kernel | PyTorch 封装做设备、dtype、shape、连续性校验；C 接口文档声明责任；可选区间重叠检查 |
| 复数类型成员命名差异 | 与既有 complex 类型的源码兼容性 | 独立 struct + 布局 static_assert；内部统一 real/imag；不做指针 reinterpret 依赖 |
| 950DT 与 950PR 差异 | 迁移问题 | 同一 arch35 源文件；在两平台运行 UT/ST 与冒烟 |
| 奇异/非有限传播未定义 | 精度统计争议 | 明确 IEEE 传播与诊断分类；特殊值单独报告；不纳入普通通过率 |
| workspace 上界随 m 增长 | 超大 m 超过 112 MiB | 验收规模 m≤4096 下 ≤ ~70 MiB；更大 m 在查询中如实返回，文档标注超出工作区路线上限 |

## 验收自检清单

| 检查项 | 设计保证 | 验收证据 |
| --- | --- | --- |
| 交错寻址 | 固定 `row*batchCount+batch`；适配层不转置 | 交错 offset 专项、ACC-001/003 |
| 三算法不被替换 | host 严格校验 algo；Kernel 固定分支 | 三种 algo 精度/性能逐例 |
| workspace 查询/执行一致 | 共用 `WorkspaceSize`；同一 `(algo,m,batchCount)` | 查询值、执行分配、UT 一致性 |
| 128 字节对齐 | host 校验；大小按 128 round-up | 对齐用例、实际分配记录 |
| RHS 原位更新 | `x` 原地址写回；无额外输出 | 地址核验、ST 结果 |
| 系数不变 | `dl/d/du` 只读 | 字节级 before/after |
| 精度 | ATK 200 固定 + 800 随机；含 ACC-001/002/003 | 逐例结果、残差、分类报告 |
| 性能 | 203 条同 algo GPU/NPU；Kernel 主口径 | 逐例比值、trace、Event 样本 |
| 内存 | 按 algo 公式、上界、峰值与额外峰值 | 路线 1/2 证据、L2 查询值 |
| 一致性与可复现 | 结果绑定代码/用例哈希与环境 | 日志、SHA256、未验证标记 |

# 交付件

| 交付 | 内容 |
| --- | --- |
| 算子 | Ascend C Kernel、host API、公共头/导出、workspace、三种 algo 行为约定 |
| 接口文档 | `README.md`：语义、签名、参数、约束、调用示例、错误码 |
| 精度 | ATK 固定 200 + 随机 800、ACC-001/002/003、complex128 Golden、残差、系数保护结果 |
| 性能 | 203 条清单、同 algo GPU 基线、逐例 Kernel 数据、Event 参考样本、trace 与指纹 |
| 内存 | 按 algo 的 workspace 公式与查询值、峰值/额外峰值、L2 查询值、路线 1/2 证据 |
| 工程 | UT/ST、构建脚本、复现方式、日志、哈希、未验证项标记 |

# 参考

- 任务书：`/workspace/cann_mission/aclsparseCgtsvInterleavedBatch_950PR/task/Readme.md`
- 混合容差标准：<https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md>
- 官方 ATK：<https://gitcode.com/AscendTest/ATK>
- Ascend C 开发文档：<https://www.hiascend.com/document>
- ops-sparse 仓库：<https://gitcode.com/cann/ops-sparse>
- 设计模板：<https://atomgit.com/cann/cann-ops-competitions/blob/master/04_tasks/01_community-task-2026/resources/design_template.md>
- 参考实现：`ops-sparse/sparse/gtsv_interleaved_batch`（float32 Thomas）、`ops-sparse/sparse/gpsv_interleaved_batch`（float32 QR）、`ops-sparse/sparse/cgtsv2`（complex64 单系统）
