# aclsparseCgtsvInterleavedBatch（Ascend 950）算子设计文档

| 版本 | 日期 | 作者 | 说明 |
| --- | --- | --- | --- |
| v1.0 | 2026-12-09 | gai0718 | 按 12 月社区任务 aclsparseCgtsvInterleavedBatch（950）任务书编写 |

任务页面：[12 月社区任务](https://www.hiascend.com/activities/task-center/details/b5a36659572745859a4bcdd5fd080a77)

任务书与验收工程：[5526ea1009444c72b7d2039ed385f531.zip](https://www.hiascend.com/p/resource/202612/5526ea1009444c72b7d2039ed385f531.zip)

目标仓库：[ops-sparse](https://gitcode.com/cann/ops-sparse)

## 1. 需求背景（required）

### 需求来源

本设计对应昇腾社区“12 月社区任务-aclsparseCgtsvInterleavedBatch 算子开发（950）”。任务要求在 ops-sparse 中新增 complex64 批量三对角线性方程组求解接口，对标 CUDA Toolkit 12.6.3 对应 cuSPARSE 的 `cusparseCgtsvInterleavedBatch_bufferSizeExt` 和 `cusparseCgtsvInterleavedBatch`。

### 背景介绍

隐式网格更新、批量一维边值问题和科学计算模块通常同时对大量独立三对角系统求解。交错布局把同一方程行上的各 batch 连续存放，设备可直接沿 batch 维并行，不经过额外转置。任务定义 Thomas、相邻行部分选主元 LU 和复数 Givens QR 三条算法路径，由调用方通过 `algo` 选择。

仓库已有实数 `aclsparseSgtsvInterleavedBatch`、complex64 `aclsparseCgtsv2` 和共享 handle/stream 基础设施。本任务新增独立接口和独立 complex64 ABI，不修改既有实数求解接口。

## 2. 需求分析（required）

### 需求描述

在昇腾 950PR 和 950DT 上执行 complex64 批量三对角求解。调用前 `x` 保存右端项 \(B\)，调用后在同一地址保存解 \(X\)。`dl/d/du` 的接口类型为可写指针，kernel 只读取这三条系数，求解前后逐字节一致。查询和执行使用同一 `algo/m/batchCount`，全部 kernel 下发到 handle 绑定的 stream。

### 需求拆解

1. 公共头新增 `aclsparseComplex64`、`aclsparseCgtsvInterleavedBatch_bufferSizeExt` 和执行接口。
2. Host 完成 handle、枚举、尺寸、溢出、指针范围、别名和 workspace 对齐校验。
3. 设备端实现 Thomas、部分选主元 LU、复数 Givens QR 三条独立数值路径。
4. 提供 UT/ST、接口 README、ATK 200+800、203 条性能采集脚本对接和内存证据。
5. 功能、精度、性能、内存在 950PR 验收；950DT 验证编译、装载和三种算法基本执行。

## 3. 详细设计（required）

## 3.1 接口与数据布局

公共复数类型为：

```cpp
typedef struct aclsparseComplex64 {
    float real;
    float imag;
} aclsparseComplex64;
```

类型占 8 字节，成员偏移分别为 0 和 4。接口声明如下：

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

四个数组均按行主序 \(m \times batchCount\) 交错布局。对第 \(i\) 行、第 \(b\) 个系统：

$$
\operatorname{offset}(i,b)=i\cdot batchCount+b.
$$

第 \(b\) 个系统满足：

$$
dl_{i,b}X_{i-1,b}+d_{i,b}X_{i,b}+du_{i,b}X_{i+1,b}=B_{i,b},
\quad 0\le i<m.
$$

越界项由 `dl[0,b]=0` 和 `du[m-1,b]=0` 表示。支持范围是 \(m\ge1\) 和 \(batchCount>0\)。一个调用内各系统独立，不共享系数或临时状态。

## 3.2 Host 设计

### 参数检查

Host 侧按以下顺序处理：

1. 校验 handle。空 handle 返回 `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`。
2. 校验 \(0\le algo\le2\)、\(m\ge1\)、\(batchCount\ge1\)。非法枚举和非法尺寸返回 `ACL_SPARSE_STATUS_INVALID_VALUE`。
3. 用 64 位中间类型计算 \(m\cdot batchCount\)，并在访问设备地址前检查元素数、字节数和 workspace 对齐上界溢出。
4. 校验四个设备指针非空。检查 coefficient/RHS 区间和 workspace 区间不重叠。
5. workspace 容量非零时检查非空和 128 字节对齐。
6. 从 handle 获取 stream，下发一个 AIV-only SIMT kernel，并在下发后检查线程级 Runtime 错误。

查询接口计算与执行相同的 workspace 大小，不读设备数据、不分配设备内存、不启动 kernel。裸指针 ABI 看不到设备分配长度；Torch 适配层按张量 `numel`、dtype 和 workspace 查询值执行容量保护。

### Workspace 公式

令 \(N=m\cdot batchCount\)，\(A_{128}(n)=\lceil n/128\rceil\cdot128\)。

$$
W_0=0\quad(m=1),
$$

$$
W_0=A_{128}(8N),
$$

$$
W_1=W_2=A_{128}(24N)\quad(m>1).
$$

Thomas 保存归一化主对角元；LU 和 QR 保存主对角元及第一、第二上对角元。变换后的 RHS 始终写入 `x` 原位。查询和执行使用同一 `algo` 分支。

## 3.3 Kernel 设计

### 并行映射

Kernel 采用 AIV-only SIMT 模型。每个线程完整负责一个 batch；线程块宽度为 64。Host 读取实际 AIV 核数 \(C\)，启动块数：

$$
P=\max\left(1,\min\left(\left\lceil\frac{batchCount}{64}\right\rceil,C\right)\right).
$$

线程按 `blockIdx * 64 + threadIdx` 映射 batch，并以 \(64P\) 为 grid stride 处理剩余 batch。每个 batch 的前向递推、回代和临时写回由同一线程完成，跨行依赖只经过寄存器和本 batch 的独立 workspace 区域。

### algo=0：Thomas 无主元

首个主元 \(p_0=d_0\)，变换 RHS \(y_0=B_0\)。第 \(i\) 行执行：

$$
w_i=\frac{dl_i}{p_{i-1}},\qquad
p_i=d_i-w_i du_{i-1},\qquad
y_i=B_i-w_i y_{i-1}.
$$

\(p_i\) 写入 workspace，\(y_i\) 写回 `x`。回代：

$$
X_{m-1}=\frac{y_{m-1}}{p_{m-1}},\qquad
X_i=\frac{y_i-du_iX_{i+1}}{p_i}.
$$

该路径不交换行。奇异或近奇异系统的数值传播按设备算术结果记录为专项诊断。

### algo=1：相邻行部分选主元 LU

活动行保存主元列、第一上对角、第二上对角和 RHS。当处理第 \(i\) 列时，比较当前活动主元 \(p\) 与下一行下对角 \(l\) 的复数模，选择较大者作为主元，相等时保持原行序。

保持原行时：

$$
w=\frac{l}{p},\qquad
d_{i+1}\leftarrow d_{i+1}-w u_1,\qquad
u_{1,i+1}\leftarrow u_{1,i+1}-w u_2,
$$

并对 RHS 应用同一消元。交换行时，第二上带保存交换产生的填充：

$$
w=\frac{p}{l},\qquad
d_{i+1}\leftarrow u_1-w d_{i+1},\qquad
u_{1,i+1}\leftarrow u_2-w u_{1,i+1},\qquad
u_{2,i+1}\leftarrow -w u_{2,i+1}.
$$

回代按

$$
X_i=\frac{Y_i-U_{1,i}X_{i+1}-U_{2,i}X_{i+2}}{U_{0,i}}
$$

处理，越界上对角项取零。系数输入不承载 LU 分解结果，全部分解状态位于 workspace。

### algo=2：复数 Givens QR

对活动行主元 \(f\) 和下一行下对角 \(g\) 构造

$$
G=\begin{bmatrix}c&s\\-\overline{s}&c\end{bmatrix},
\qquad G\begin{bmatrix}f\\g\end{bmatrix}
=\begin{bmatrix}r\\0\end{bmatrix}.
$$

令 \(a=|f|\)、\(b=|g|\)。两个输入非零时：

$$
\rho=\operatorname{hypot}(a,b),\qquad
c=\frac{a}{\rho},\qquad
s=\frac{f\overline{g}}{a\rho}.
$$

当 \(g=0\) 取恒等旋转；当 \(f=0,g\ne0\) 取 \(c=0,s=g/|g|\)。模 \(|\cdot|\) 先按较大分量缩放，再计算平方和，避免模平方直接溢出。

旋转同时作用于两行的主对角、第一/第二上对角和 RHS，得到 R 的上三对角和 \(Q^HB\)。回代与 LU 路径共用三对角带公式，不显式形成 \(Q\)。

三条路径使用相同物理交错寻址，但计算顺序、主元规则和中间量不同；`algo` 不静默映射到其他算法。

### 复数运算

复数乘加拆成 FP32 实部、虚部运算。复数除法采用 Smith 形式：按 \(|u|\ge|v|\) 是否成立选择 \(v/u\) 或 \(u/v\)，避免直接计算 \(u^2+v^2\) 造成的中间溢出。结构化零乘子不混入无关键的非有限分量。

### stream 与异步语义

Host 只负责校验和异步下发。Kernel 使用 handle 当前 stream。成功返回表示参数检查和任务入队成功；设备执行错误由调用方在同步 stream 时观察。调用方在 stream 完成前保持 `dl/d/du/x/workspace` 有效；并发调用使用独立可写 RHS 和 workspace。

## 3.4 支持硬件

| 芯片 | 支持范围 |
| --- | --- |
| 昇腾 950PR | 支持；功能、精度、性能、内存正式验收 |
| 昇腾 950DT | 支持；验证编译、装载及三种算法基本执行 |
| 其他架构 | 返回该架构后端的对应状态 |

## 3.5 算子约束

- `dl[0,b]=0`、`du[m-1,b]=0` 由调用方保证。
- workspace 至少达到查询值，基地址按 128 字节对齐。
- Thomas 适用于无需选主元即可稳定消元的系统。
- LU 在每列比较当前主元与下一行下对角；QR 使用酉旋转。
- 非法 algo 在 Host 阶段拒绝。奇异和数值未定义样本单独诊断，不进入普通精度通过率。
- 裸指针接口无法获知实际设备分配长度，适配层和设备内存工具分别验证容量与保护区域。

## 4. 可维可测分析

## 4.1 精度标准

普通有限输入以 950PR 输出和独立 CPU complex128 三对角求解比较。实部、虚部分别判定。每个分量满足

$$
|a-g|\le 2^{-13}+2^{-13}|g|
$$

的元素比例不低于 0.99，且最大有限绝对误差不超过

$$
\max(1e-2,32\cdot\operatorname{ULP}(g_{\mathrm{low}})).
$$

\(g_{\mathrm{low}}\) 取最大有限绝对误差位置的 Golden 值，按 RNE 收窄到 float32；ULP 取朝 \(+\infty\) 的相邻 float32 间距。通过率分母为该分量全部元素，同号无穷计为通过。参考值舍入为无穷时使用同号最大有限值计算 ULP。常规用例中的 NaN 不通过。

特殊值用例独立统计 NaN、Inf 的位置、Inf 符号及有限位置的混合容差。奇异或不稳定系统保存 NPU 返回状态、输出分类、系数输入和保护区域不变证据；同批次中有定义的系统继续比较。

固定 200 条与随机 800 条均按任务工程使用官方 ATK 生成和运行流程。两集合嵌入 ACC-001 `(257,32,algo=0/1/2)`、ACC-002 `(2048,64,algo=1/2)`、ACC-003 `(63,17,algo=0/1/2)`，并覆盖 `m=1/2/3`、batch 变化、三种算法及合法/非法枚举。

不修改 `accuracy_fixed_200.json` 和 `accuracy.yaml`。随机集现场生成，记录 seed、分布、采样配置、实际 backend 和比较器。`python -m pip show atk` 记录 ATK 版本，生成和执行使用同一 wheel。

## 4.2 性能标准

读取冻结的 203 条 `official_performance.json`。每个案例预热至少 10 次、正式采样至少 30 次。每个采样归集一次接口调用产生的全部 device kernel 并求和，再取中位数。逐例要求：

$$
\frac{\operatorname{median}(T_{\mathrm{GPU,kernel}})}
{\operatorname{median}(T_{\mathrm{NPU,kernel}})}\ge0.3.
$$

GPU 调用同一 `cusparseCgtsvInterleavedBatch` 和相同 `algo`，使用 CUDA Toolkit 12.6.3 对应 cuSPARSE。Event 时间在同一 handle stream 上采集并作为参考。输入生成、传输、workspace 查询/分配和 RHS 复位位于计时区间外。

性能采集分开保存 JSON、CSV、逐例输入指纹、原始 kernel trace 和全部 Event 样本。代表场景为：

| 用例 | 规模 | 算法 |
| --- | --- | --- |
| P-001 | 1024 x 128 | LU |
| P-002 | 4093 x 64 | QR |
| P-003 | 127 x 4096 | Thomas |

性能输入有限且稳定。矩阵奇异或错误参数造成的低耗时不计入正式性能通过。

## 4.3 内存标准

记录输入准备完成时的 HBM 占用、运行期间总峰值和相对基线的额外峰值，覆盖框架、库和运行时分配。NPU 额外峰值要求：

$$
P_{\mathrm{extra,NPU}}\le
\max(16\,\mathrm{MiB},1.5P_{\mathrm{extra,GPU}}).
$$

物理 I/O 超过 500 MiB（524,288,000 B）时选择以下任一路线：

1. 同 Torch 封装下，NPU 实际总峰值不超过 GPU 的 1.5 倍。
2. 全部正式规模的工作区查询上界不超过 112 MiB（117,440,512 B）和实际 950PR L2 容量二者中的较小值，并提供实际片上执行证据。

工作区按 algo 分别报告查询结果、计算公式、验收规模上界和实际分配来源。验收时通过 `ACL_DEV_ATTR_L2_CACHE_SIZE` 查询原始字节数并记录设备型号。

## 4.4 功能与异常测试

| 类别 | 覆盖 |
| --- | --- |
| 布局 | `row*batchCount+batch`、非幂次尾块、非相邻 batch 隔离 |
| 算法 | `algo=0/1/2`、非法负数和大于 2 的枚举、需要交换主元的 LU 样本、纯虚/复数 QR 样本 |
| 原位语义 | RHS 原地址更新、`dl/d/du` 逐字节不变 |
| 边界 | `m=1/2/3`、单 batch、多 batch、大小 batch |
| workspace | 查询结果一致、128 字节对齐、空指针和未对齐拒绝 |
| 安全 | 尺寸乘积溢出、空指针、区间重叠、非法 handle |
| 异步 | 非默认 stream 顺序、重复调用、同步前后结果一致 |
| 精度 | 固定 200、随机 800、独立 complex128 Golden、残差和系数保护 |
| 性能 | 203 条同 algo GPU/NPU kernel 中位数、逐例输入指纹、trace |
| 内存 | HBM 基线/总峰值/额外峰值、L2 查询、工作区上界 |

## 4.5 交付物

交付包括公共头与符号、Host、arch35 kernel、UT/ST、README、设计文档、ATK 固定/随机报告、203 条性能结果、内存证据、环境版本、真实终端截图和验收代码 commit 链接。未执行设备验证的项目明确标记为未验证。

## 5. 兼容性分析

本任务新增 `aclsparseComplex64` 和 `aclsparseCgtsvInterleavedBatch*` 符号。既有 `aclsparseSgtsvInterleavedBatch` 使用 `float*`，既有 `aclsparseCgtsv2` 使用 `aclsparseComplex_t`，两组 ABI 保持原样。

新接口继续复用 aclSPARSE handle、状态码、stream、日志和架构源文件收集机制。arch35 源文件仅由 ascend950 构建选择；其他架构沿用各自现有后端和状态码。
