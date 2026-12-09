# aclsparseCgpsvInterleavedBatch 算子设计（Ascend 950）

## 需求背景（required）

### 需求来源

社区任务《aclsparseCgpsvInterleavedBatch 算子开发（950）》，目标仓库为
[cann/ops-sparse](https://gitcode.com/cann/ops-sparse)，目标平台为 Ascend 950PR
和 950DT。接口语义对标 cuSPARSE `cusparseCgpsvInterleavedBatch_bufferSizeExt`
和 `cusparseCgpsvInterleavedBatch`。

### 背景介绍

五对角线性系统可由一维高阶差分和窄带离散产生。该算子同时求解若干独立
complex64 五对角系统，并采用交错存储，使同一行索引在不同样本上的数据连续。
求解算法固定为 `algo=0` 的 QR 分解，使用复数 Givens 旋转转换为上三角带状系统，
再执行回代。RHS 输入缓冲区在调用后原地保存解。

仓库已有 FP32 `aclsparseSgpsvInterleavedBatch` 的 QR/Givens SIMT 实现、Host
workspace 查询和参数校验。本任务沿用其 ABI、目录与调度模式，新增 complex64
公共符号、复数 Givens 运算和复数 workspace。

## 需求分析（required）

### 接口

公共头复用仓内已有的 `aclsparseComplex_t`，即
`typedef aclsparseComplex aclsparseComplex_t`。该类型由两个连续 FP32 字段
`x,y` 组成，大小 8 字节，字段偏移为 0 和 4。

```cpp
aclsparseStatus_t aclsparseCgpsvInterleavedBatch_bufferSizeExt(
    aclsparseHandle_t handle, int algo, int m,
    const aclsparseComplex_t *ds, const aclsparseComplex_t *dl,
    const aclsparseComplex_t *d, const aclsparseComplex_t *du,
    const aclsparseComplex_t *dw, const aclsparseComplex_t *x,
    int batchCount, size_t *pBufferSizeInBytes);

aclsparseStatus_t aclsparseCgpsvInterleavedBatch(
    aclsparseHandle_t handle, int algo, int m,
    aclsparseComplex_t *ds, aclsparseComplex_t *dl,
    aclsparseComplex_t *d, aclsparseComplex_t *du,
    aclsparseComplex_t *dw, aclsparseComplex_t *x,
    int batchCount, void *pBuffer);
```

### 数据合同

每组矩阵为 \(m\) 阶五对角矩阵。五条对角线的偏移分别为
\(-2,-1,0,1,2\)，依次对应 `ds,dl,d,du,dw`。所有数组采用交错布局，逻辑
`(i,b)` 的地址为

$$
index(i,b)=i\cdot batchCount+b.
$$

`m>=1`、`batchCount>=1`。每个批次的第 \(b\) 个 RHS 为 `x[:,b]`，调用后同一
地址保存解。`ds,dl,d,du,dw` 在求解前后逐位保持不变。越界结构分量由调用方
置零：`ds[0:2]`、`dl[0]`、`du[m-1]`、`dw[m-2:m]`。

只实现 `algo=0`。`algo=1,2` 返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`，范围为
`[0,2]` 之外的其它值返回 `ACL_SPARSE_STATUS_INVALID_VALUE`。实现不新增转置、
分组尺寸、广播、多 RHS 或非交错布局路径。

### 需求拆解

1. 在公共头增加 complex64 五对角求解及 workspace 查询声明。
2. Host 侧完成 handle、算法、维度、空指针、workspace 对齐和字节溢出检查。
3. kernel 侧实现 complex64 Givens QR 前向消元与回代。
4. 保持 RHS 原地更新、五条系数只读、批次隔离和 handle stream 异步执行。
5. 配套 UT/ST、官方 ATK 固定 200 例与随机 800 例、性能及内存证据。

## 详细设计（required）

### 算子分析

对第 \(b\) 个批次，矩阵元素定义为

$$
A_{i,i-2}=ds_i,\quad A_{i,i-1}=dl_i,\quad A_{i,i}=d_i,
\quad A_{i,i+1}=du_i,\quad A_{i,i+2}=dw_i.
$$

需要求

$$
A^{(b)}x^{(b)}=rhs^{(b)}.
$$

#### 复数 Givens 旋转

对主元 \(a\) 和待消元素 \(c\)，使用缩放后的双分量模长

$$
n=\sqrt{|a|^2+|c|^2},
$$

并构造

$$
\cos\theta=\frac{|a|}{n},\qquad
\alpha=\begin{cases}a/|a|,&a\ne0\\1,&a=0\end{cases},\qquad
\sin\theta=\frac{\alpha\,\overline c}{n}.
$$

旋转作用于两行的方式为

$$
\begin{bmatrix}r_0'\\r_1'\end{bmatrix}
=
\begin{bmatrix}\cos\theta&\sin\theta\\
-\overline{\sin\theta}&\cos\theta\end{bmatrix}
\begin{bmatrix}r_0\\r_1\end{bmatrix}.
$$

当 \(a=c=0\) 时使用单位旋转。模长计算先按最大分量缩放，避免平方中间量
提前上溢或下溢。

#### QR 与回代

对第 \(i\) 行依次消去 `ds[i]` 和 `dl[i]`。消元后上三角因子 \(R\) 的主对角线、
上 1 至上 4 对角线分别存入五段 workspace，变换后的 RHS 继续存于 `x`。
随后从最后一行开始计算

$$
x_i=
\frac{\hat b_i-\sum_{k=1}^{\min(4,m-1-i)}R_{i,i+k}x_{i+k}}{R_{i,i}}.
$$

复数除法采用 Smith 缩放分式，按实部与虚部的较大绝对值选择计算分支，避免
直接平方分母。普通有限非奇异输入走该路径。奇异或特殊输入按 IEEE 浮点语义
传播 Inf/NaN，专项日志记录状态与分类。

### Host 侧设计

Host 入口执行以下顺序：

1. 校验 handle；空 handle 返回
   `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`。
2. 校验 `algo,m,batchCount`；非法维度返回
   `ACL_SPARSE_STATUS_INVALID_VALUE`。
3. 求解接口校验六个设备指针；任一为空返回
   `ACL_SPARSE_STATUS_INVALID_VALUE`。
4. `m>1` 时要求 workspace 非空且地址按 128 字节对齐。
5. 计算并检查全部尺寸乘法、对齐加法和 workspace 字节数。
6. 从 handle 取得 stream，异步提交 kernel，不使用设备全局同步。
7. 使用线程级 last-error 清除与 peek 检查捕获 kernel enqueue 错误；异步运行
   错误由调用方同步 stream 后观察。

`bufferSizeExt` 不读取设备数据，因此设备指针可以为空；`pBufferSizeInBytes`
必须非空。两个接口使用同一套算法、维度和溢出校验。

### workspace 设计

QR 因子需要保存五条上行对角。令
\(N=m\cdot batchCount\)，并以 1,048,576 个交错元素作为内存分波阈值。
对 \(N\le1,048,576\)，并行批次槽数为
\(B_w=batchCount\)；对 \(N>1,048,576\)，采用 32 槽分波，
\(B_w=\min(batchCount,32)\)。单段元素数为

$$
S=\operatorname{alignUp}(m\cdot B_w,16),
$$

其中 16 个 complex64 元素为 128 字节。对于 \(m>1\)，查询值公式为

$$
workspaceBytes=5\cdot S\cdot sizeof(aclsparseComplex_t).
$$

`m=1` 仅执行标量除法，返回 0 字节。每个分段均从 128 字节边界开始，总大小也
是 128 字节的整数倍。阈值的分支只取决于公开尺寸，不依赖 case、seed 或输入
值。最大正式规模 `m=4096,batchCount=4096` 的查询值为 5,242,880 字节。
实现先检查对齐后的乘法能否表示为 `int64_t`，再检查五段乘法和 `size_t` 上界。

### kernel 侧设计

采用 arch35 SIMT 模型。一个线程独立处理一个批次；每个 block 使用 32 个线程。
普通路径使用 `numBlocks=min(ceil(batchCount/32), AIV核数)`，线程按 grid stride
覆盖剩余批次。大工作区分波路径固定使用一个 block，线程按 32 的 grid stride
覆盖全部批次，并以 `batch % 32` 选择 workspace 槽位；同一 warp 内每个 lane
使用独立槽位。

每个线程维护当前两行的 `d,du,dw,d4,d5,b` 状态。对于 `i>=2`：

1. 在第 \(i-2\) 行和第 \(i\) 行之间旋转，消去 `ds[i]`，写出第 \(i-2\) 行的五条
   R 对角线。
2. 在第 \(i-1\) 行和第 \(i\) 行之间旋转，消去 `dl[i]`。
3. 将第 \(i-1\) 行作为新的前二行状态，将旋转后的第 \(i\) 行作为前一行状态。

`m=1` 和 `m=2` 使用独立快速路径。回代针对 `m-1` 至 0 行执行，最近四个已求
解值保存在寄存器中，逐步覆盖 `x`。批次之间没有共享可写状态，kernel 不检查
输入值，也不修改五个系数数组。

### 异步、并发与错误语义

接口使用 handle 绑定的 stream。同一 handle 的多个调用按 stream 顺序执行；
不同 stream 可并发使用不同 RHS 和 workspace。调用方需保证所有设备指针在
stream 完成前有效。workspace 大小由查询值决定，裸指针 ABI 不提供调用者容量
字段，容量由上层封装保证。

状态码按以下类别区分：

| 场景 | 状态码 |
|---|---|
| 成功 | `ACL_SPARSE_STATUS_SUCCESS` |
| 空 handle | `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` |
| 非法维度、空数据指针、空或未对齐 workspace、字节溢出 | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| `algo=1,2` | `ACL_SPARSE_STATUS_NOT_SUPPORTED` |
| AIV 核数查询失败 | `ACL_SPARSE_STATUS_INTERNAL_ERROR` |
| kernel enqueue 失败 | `ACL_SPARSE_STATUS_EXECUTION_FAILED` |

## 支持硬件

| 芯片 | 支持情况 |
|---|---|
| Ascend 950PR | 支持，正式精度、性能、内存验收平台 |
| Ascend 950DT | 支持，运行与功能回归 |
| Atlas A2/A3 | 不提供 arch35 二进制 |

## 可维可测分析

### 精度标准

CPU Golden 将相同 complex64 系数和 RHS 提升为 complex128，独立构造五对角
矩阵并执行 complex128 QR。实部和虚部分别按混合容差检查：
`atol=rtol=2^-13`，逐点通过率不低于 0.99，最大有限误差不超过
`max(1e-2,32*ULP)`。

官方 ATK 套件由固定 200 例和随机 800 例组成，覆盖 ACC-001、ACC-002、
ACC-003、`m=3,batchCount=1`、特殊值、奇异输入和错误算法。固定套件直接读取
`accuracy_fixed_200.json`；随机套件由 `accuracy.yaml` 通过同一 ATK 流程生成。

### 功能与合同场景

UT/ST 覆盖：

1. `m=1,2,3,7,1023,257` 与多批次交错索引。
2. 五条复数对角均含非零实部与虚部，非 2 次幂长度。
3. 非法 `m`、非法 `batchCount`、`algo=-1,1,2`、空 handle、空数据指针。
4. workspace 空指针、未对齐地址和查询/执行一致性。
5. 异步错误传播、同 stream 顺序和不同 stream 隔离。
6. 每次调用前恢复 RHS；五条系数数组和保护区逐位不变。

### 性能标准

正式清单为 `test_cases/official_performance.json` 的 203 条用例。GPU 和 NPU
读取同一冻结输入与指纹。每次求解归并全部 solve device kernel，至少 10 次预热，
至少 30 次调用取中位数。逐例要求

$$
\frac{GPU\ solve\ kernel\ median}{NPU\ solve\ kernel\ median}\ge0.3.
$$

CUDA Event 端到端时间作为参考。生成、传输、workspace 查询与分配、RHS 恢复均
位于计时区间外。

### 内存标准

记录输入准备完成时 HBM、运行峰值和相对基线额外峰值，统计框架内外实际分配。
额外峰值门槛为 `max(16 MiB,1.5*GPU额外峰值)`。最大正式规模
`m=4096,batchCount=4096` 的物理输入输出超过 500 MiB，因此同时采用工作区路线：
最大正式所需 workspace 为 5,242,880 字节，不超过 112 MiB 和实际查询 L2 两者
中的较小值。950PR 的 `ACL_DEV_ATTR_L2_CACHE_SIZE` 实查值为 134,217,728 字节。
报告归档逐规模 workspace 上界、输入就绪基线、实际峰值、额外峰值、L2 查询和
片上 kernel 执行记录。

### 交付与复现

交付包包含源码、公共接口、build/UT/ST、ATK 固定与随机用例、CPU Golden、
950PR 原始日志、性能与内存采集、环境版本和复现命令。所有正式数据绑定同一
代码 commit、测试程序、CANN/runtime 和 NPU。ATK 使用发布仓最新 wheel，
报告记录 wheel、版本、种子和输入摘要。
