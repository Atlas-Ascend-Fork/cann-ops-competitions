# 需求背景（required）

## 需求来源

昇腾 CANN 12 月社区任务《aclsparseCgtsvInterleavedBatch 算子开发（950）》要求在 `cann/ops-sparse` 中提供 complex64 批量三对角方程的工作区查询和求解接口。设计以任务书 §2–§5、随附 ATK 用例及 GPU 标杆清单为依据。 [社区任务目录说明](https://gitcode.com/cann/cann-ops-competitions/blob/master/04_tasks/01_community-task-2026/README.md)

## 背景介绍

### aclsparseCgtsvInterleavedBatch 算子实现

科学计算中的隐式迭代会产生大量相互独立的带状线性方程组。将相同方程位置的批元素连续存放，可以让同一线程束的相邻线程访问连续的复数元素。算子直接处理这种交错布局，支持 Thomas、部分选主元 LU 和 QR。三条系数对角线保留原值，解写回右端项 `x` 的原地址。

### 对标与上游实现现状

| 现有实现 | 已有能力 | 本任务使用方式 |
| --- | --- | --- |
| CUDA Toolkit 12.6.3 的 cuSPARSE `cusparseCgtsvInterleavedBatch` | complex64 交错批处理，`algo=0/1/2`，工作区查询与原位求解 | 对齐接口、布局及算法编号，用相同算法逐例对标设备耗时 |
| ops-sparse `aclsparseSgtsvInterleavedBatch` | Ascend 950 的 FP32 交错批处理，Thomas 路径 | 沿用公共接口组织、绑定 stream、SIMT 启动方式与交错寻址，新增复数计算与三种算法路径 |

上游实数实现位于 `sparse/gtsv_interleaved_batch/arch35/`，公共接口位于 `include/cann_ops_sparse.h`。本任务在同一算子族中增加公共 C 符号，保留实数接口和行为。 [cuSPARSE 12.6.3 API 参考](https://docs.nvidia.com/cuda/archive/12.6.3/cusparse/index.html#cusparse-t-gtsvinterleavedbatch) · [ops-sparse 实数算子说明](https://gitcode.com/cann/ops-sparse/blob/master/sparse/gtsv_interleaved_batch/README.md)

### 算子功能分析

每批由长度为 `m` 的下对角线 `dl`、主对角线 `d`、上对角线 `du` 和右端项 `x` 定义。四个数组均为物理连续的 `[m, batchCount]` 行主序。每个系统只依赖自己的系数和右端项，可按批并行。对单个系统，前向消元或旋转依赖上一行生成的状态，随后反向回代。

# 需求分析（required）

## 需求描述

在 Ascend 950PR 和 950DT 上实现 complex64 查询与异步求解，正式精度、性能和内存验收在 950PR 上进行。实现包括 Host 校验、工作区规划、Ascend C Kernel、公共声明和导出、接口说明、UT/ST 及正式验收适配。

## 需求拆解

| 项目 | 设计约束及判定依据 |
| --- | --- |
| 公共接口 | 保留任务书 §2.3 的两个 C 函数签名和 `aclsparseComplex64` 布局。正确传递 handle 绑定的 stream |
| 功能 | 支持 `m >= 1`、`batchCount > 0`，按 `algo=0/1/2` 执行对应算法。系数保持不变，`x` 原位覆盖，批之间无串扰 |
| 参数保护 | Host 检查尺寸、枚举、指针、可获得的设备和分配信息、重叠及 128 B 工作区对齐。Torch 适配层校验实际 shape、dtype、视图容量与设备 |
| 精度 | 950PR 执行 ATK 固定 200 例和现场随机 800 例，与独立 CPU complex128 Golden 对比，保留残差、系数保护和特殊值分类 |
| 性能 | 冻结的 203 例逐例比较同算法 GPU/NPU 求解 Kernel 中位耗时，比例 `GPU/NPU >= 0.3` |
| 内存 | 全规模记录物理 HBM 基线、实际总峰值和额外峰值。I/O 大于 500 MiB 时执行专项验收 |

# 详细设计（required）

## 算子分析

### 数学公式

以 0 为起点记行号为 $i$，批号为 $b$。对每个独立系统求解

$$
dl_{i,b}X_{i-1,b}+d_{i,b}X_{i,b}+du_{i,b}X_{i+1,b}=B_{i,b}.
$$

首行的下对角线和末行的上对角线由调用方置零。读取和写回使用 `offset(i,b) = int64(i) * batchCount + b`。边界行仅使用存在的邻居，`m=1` 时结果为 `B[0,b] / d[0,b]`。

### 支持数据类型

设备数组为 complex64。公共类型 `aclsparseComplex64` 包含按顺序存储的两个 `float` 成员 `real`、`imag`，大小为 8 B，成员偏移为 0 B 和 4 B。以编译期断言核对 ABI。复数运算及工作区系数使用 FP32 分量，验收参考使用独立的 complex128 计算。

### 支持形状

四个设备数组各包含 `m * batchCount` 个元素。单数组字节数为 `D = 8 * m * batchCount`，I/O 物理总量为 `4 * D`。形状在运行时传入，覆盖单阶、单批、非幂次和尾批。尺寸乘积、字节换算、地址范围及向上对齐均在地址访问前检查溢出。

## 算子实现

### 实现方案

查询与执行通过 ops-sparse 公共 C ABI 调用。调用方先查询字节数，再提供 128 B 对齐且容量充足的设备工作区。传入的设备数据直接按交错布局访问，Torch 适配保持同一物理布局和算法编号。

~~~cpp
aclsparseStatus_t aclsparseCgtsvInterleavedBatch_bufferSizeExt(
    aclsparseHandle_t handle, int algo, int m,
    const aclsparseComplex64 *dl, const aclsparseComplex64 *d,
    const aclsparseComplex64 *du, const aclsparseComplex64 *x,
    int batchCount, size_t *bufferSizeInBytes);

aclsparseStatus_t aclsparseCgtsvInterleavedBatch(
    aclsparseHandle_t handle, int algo, int m,
    aclsparseComplex64 *dl, aclsparseComplex64 *d,
    aclsparseComplex64 *du, aclsparseComplex64 *x,
    int batchCount, void *workspace);
~~~

沿用 `ops-sparse` 的 handle、流获取和错误码机制。在 `sparse/gtsv_interleaved_batch/arch35/` 接入复数 Host、Tiling 与 Kernel，在公共头文件和构建产物中补齐两个 API 声明及导出。测试沿用 `test/gtsv_interleaved_batch/` 的框架，随附 ATK 工程通过 `DECEMBER_NPU_ADAPTER` 调用真实设备后端。

#### 3.2.1 host侧设计：

查询和执行共用尺寸与工作区规划逻辑。查询检查 handle、`algo`、尺寸及 Host 输出指针，仅写回字节数，四个数据指针用于保留接口签名。执行还检查四个设备数组、当前设备和工作区。能够查询分配范围时，检查指针偏移后的可用字节。Torch 适配层以张量视图元数据检查物理布局、dtype、设备与实际可用容量，并覆盖工作区不足的负例。公共 C ABI 仅传裸指针，调用方须保证运行时无法取得分配范围时仍有足够空间。

`x` 与任一系数数组重叠，或有效工作区与任一设备数组重叠时，启动前返回参数错误。查询与求解使用相同的 `algo`、`m`、`batchCount`。参数非法、资源不足和启动失败分别记录。Host 从 handle 获取 stream，异步提交 Kernel。成功返回表示已完成参数校验和提交，调用方通过 stream 同步获取结果及执行状态。

##### 1. 分核策略：

每个 SIMT 线程负责一个系统的完整前向处理与回代。设 `T=64` 为每个 AIV 核的线程数，`C` 为运行时取得的可用 AIV 核数，`S_plan` 为按工作区预算算出的槽位数。

- `blockDim = min(C, ceil(S_plan / T))`，有效并发数为 `S = min(S_plan, blockDim * T)`。
- 线程编号 `t = blockIdx * T + threadIdx`。仅 `t < S` 的线程工作，依次处理批号 `t, t + S, t + 2*S, ...`，批号小于 `batchCount` 才访问。
- 每个线程完成一个系统的前向及回代后复用自己的槽位。不同线程的槽位和逻辑输出列互不相交，无跨核交换或全局屏障。相邻线程在同一行访问相邻批元素。

##### 2. 数据分块和内存优化策略：

按批复用工作区。设 `Q=1` 用于 Thomas，`Q=2` 用于 LU 与 QR，`A128(n) = ceil(n/128)*128`。当 `m > 1` 时，查询公式为

$$
\begin{aligned}
P &= 8mQ,\\
S_{\mathrm{plan}} &= \min(\mathrm{batchCount}, \max(1,\lfloor 8\,\mathrm{MiB}/P\rfloor)),\\
W &= A_{128}(P\,S_{\mathrm{plan}}).
\end{aligned}
$$

其中 `P` 是每个系统所需的系数临时空间，`W` 是接口返回的工作区字节数。Kernel 使用实际并发槽数 `S <= S_plan` 划分 `Q` 个连续平面，每个平面逻辑形状为 `[m,S]`，平面内偏移为 `row*S+t`。各平面合计访问范围为 `Q*m*S*8 <= W`。工作区首地址和查询返回值均按 128 B 对齐。

Thomas 保存一个归一化上带，LU 和 QR 保存两个归一化上带。将前向规约后的右端项分行写入 `x`，回代时在同一位置写解，避免另分配一个 RHS 缓冲区。线程用寄存器保留相邻行和复数中间量，数据直接从 GM 读写，不分配与总批数成正比的内部临时张量。

当 `m=1` 时 `W=0`、`S_plan=batchCount`，允许工作区为空。对于 `m>1` 且单槽空间不超过 8 MiB 的形状，`W <= 8 MiB`。单槽空间更大的形状按一个槽位查询其实际需求，仍执行溢出及资源检查。8 MiB 是分批预算，片上驻留能力由设备证据确认。

##### 3. tilingkey规划策略：

Host 向 Kernel 传递 `m`、`batchCount`、`S`、`algo` 和启动核数。按 `algo` 选择 Thomas、部分选主元 LU 或 Givens QR。三条路径的 `m=1` 边界均为单次复数除法。尾批依照实际批号保护，寻址使用宽整数。分支条件只取决于接口参数和运行时资源。

#### 3.2.2 kernel侧设计：

前向阶段每步读取下一行的原始系数与 RHS，将已消元的上带和归一化 RHS 写至当前线程的槽位及 `x`。回代阶段反向读上带和归一化 RHS，使用寄存器保存最近的一个或两个已求解值，再覆盖对应的 `x`。每个系统的时间复杂度为 $O(m)$。

| algo | 前向处理 | 回代 |
| --- | --- | --- |
| 0，Thomas | $\alpha_i=d_i-dl_i c'_{i-1}$，$c'_i=du_i/\alpha_i$，$y_i=(B_i-dl_i y_{i-1})/\alpha_i$。首行省略带 $i-1$ 的项。写入 $c'_i$ 和 $y_i$ | $X_i=y_i-c'_iX_{i+1}$，末行直接取 $y_i$ |
| 1，部分选主元 LU | 用共同尺度归一化后比较当前主元和下一行同列元素的模平方。下一行模严格更大时交换两行的局部带宽窗口及 RHS，再做一次消元。上三角因子最多产生第二上对角线。将两个上带和 RHS 除以该行主元后存储 | $X_i=y_i-u'_{1,i}X_{i+1}-u'_{2,i}X_{i+2}$，边界省略越界项 |
| 2，Givens QR | 构造复数酉旋转 $G=\left[\begin{smallmatrix}c&s\\-\bar{s}&\bar{c}\end{smallmatrix}\right]$，对两行系数与 RHS 施加同一旋转，消去下一行的下对角项。将形成的上三角行按其主对角线归一化 | 使用两个上带执行回代，边界与 LU 一致 |

对 QR，设待消元列值为 `a` 和 `l`，取两者实虚分量绝对值的最大值 `h`。当 `h>0` 时，令 `p=a/h`、`q=l/h`、`rho=sqrt(|p|²+|q|²)`，得到 `c=conj(p)/rho` 和 `s=conj(q)/rho`。旋转后当前行的主对角值为 `h*rho`，上带及 RHS 依次除以 `rho` 和 `h` 完成归一化。当 `a` 与 `l` 同为零时使用恒等旋转，零主元纳入奇异诊断。LU、Thomas 及最后一行的复数除法采用 Smith 形式。模长缩放与分情况除法用于降低中间值溢出的风险，计算仍受 FP32 可表示范围约束。

Thomas 的有效输入需满足无主元递推的数值条件。零主元、近奇异系统和非有限输入单列诊断，记录设备返回状态和对应系统的输出分类。同批其他有效系统继续按所选算法求解。系数、邻批及缓冲区保护均纳入验证。

~~~mermaid
flowchart TD
    A["查询工作区并按要求分配"] --> B["检查执行参数，取得 handle stream"]
    B --> C["在 AIV 上启动 SIMT Kernel"]
    C --> D["线程领取批号及专属工作区槽位"]
    D --> E{"m = 1"}
    E -- "是" --> F["求 B 除以主对角元素"]
    E -- "否" --> G{"algo"}
    G -- "0" --> H["Thomas 递推"]
    G -- "1" --> I["相邻行选主元及 LU 消元"]
    G -- "2" --> J["复数 Givens QR"]
    H --> K["反向回代"]
    I --> K
    J --> K
    F --> L["将解写回原 x"]
    K --> L
    L --> M{"线程还有后续批次"}
    M -- "是" --> D
    M -- "否" --> N["线程结束"]
~~~

## 支持硬件

| 支持的芯片版本 | 适配与验证 |
| --- | --- |
| Ascend 950PR | `arch35`，功能、精度、性能和内存正式验收设备 |
| Ascend 950DT | `arch35`，构建与功能兼容性验证 |

产品表描述目标支持范围，设备结论以对应芯片的实际构建及运行结果为准。 [ops-sparse 贡献指南](https://gitcode.com/cann/ops-sparse/blob/master/CONTRIBUTING.md)

## 算子约束限制

- 数据为 complex64 交错布局，且 `m >= 1`、`batchCount >= 1`。调用方将每批的 `dl[0,b]` 与 `du[m-1,b]` 置零。
- `algo` 只接受 0、1、2。Host 签名保留 `dl`、`d`、`du` 的可写类型，设备执行将三个系数数组作为只读数据。
- 有效工作区的地址按 128 B 对齐，其容量至少为查询值。设备缓冲区及 workspace 的生存期覆盖对应 stream 上的任务。跨 stream 并发时对可写区域使用独立存储或建立执行依赖。
- 常规精度保证适用于有限、且所选算法适用的输入。奇异、近奇异及原始输入含 NaN/Inf 时按已定义语义或诊断用例验收。

# 可维可测分析

## 精度标准/性能标准

| 验收项目 | 判据与证据 | 标准来源 |
| --- | --- | --- |
| 功能 | UT/ST 和 950PR 最小 Kernel 覆盖双 FP32 布局、Smith 除法、Thomas 递推和 QR 模长。检查 `m=1/2/3`、单批、尾批、非法 algo、非零选主元、交错寻址、空指针、溢出、别名、设备、对齐及容量。比对 `x` 原地址、系数保护和 stream 顺序 | 任务书 §2、§3.5 |
| 精度 | ATK 固定 200 例及现场随机 800 例覆盖三类 ACC 场景。独立 CPU complex128 Golden，记录残差 `AX-B`。实部和虚部各自有至少 99% 元素满足 `abs(actual-golden) <= 2^-13 + 2^-13*abs(golden)`，且最大有限绝对误差不超过 `max(1e-2,32*ULP(g_low))`。特殊值按位置、分类及 Inf 符号独立统计 | 任务书 §3.2，[混合容差标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) |
| 性能 | `official_performance.json` 的 203 例按相同布局、输入及 algo 比较。每例预热至少 10 次，正式采样至少 30 次。每次调用汇总全部设备 Kernel 耗时再取中位数。逐例 `GPU/NPU >= 0.3`，Event 仅作参考 | 任务书 §3.3，随附 GPU CSV |
| 内存 | 全规模记录设备 HBM 基线、实际总峰值、额外峰值、工作区查询值及实际分配。`NPU 额外峰值 <= max(16 MiB, 1.5 × GPU 同口径额外峰值)`。I/O 超过 500 MiB 时，按同一 Torch 封装与底层分配追踪验证 `NPU 总峰值 <= 1.5 × GPU 总峰值` | 任务书 §3.4，随附内存采集脚本 |

精度中 `g_low` 取最大有限误差位置的 Golden，按 RNE 转为 FP32。ULP 使用对应相邻 FP32 间距，舍入到 Inf 时使用同号最大有限值，端点使用相邻有限值的间距。通过率以全部元素为分母，最大绝对误差在双方为有限值的位置统计。常规用例的 NaN 计为未通过，同号 Inf 计为通过。遇到 NPU 输出为 Inf、CPU 参考为有限值时，先按 FP32 舍入 CPU 参考。已明确定义的特殊值按位置与分类核对，有限位置逐点满足混合容差。未定义的异常系统仅作诊断，同批有确定解的系统继续做精度比较。

固定集及随机集均覆盖 ACC-001 短系统交错访问（`257×32`，三种 algo）、ACC-002 长系统批间隔离（`2048×64`，LU 与 QR）及 ACC-003 非幂次边界（`63×17`，三种 algo）。性能采集把输入生成、数据传输、workspace 查询与分配及 RHS 复位放在计时区间外。

以工作区公式代入随附性能清单，各算法的查询上界如下。表中为设计计算值。

| algo | 性能用例数 | 最大 `m*batchCount` | 性能清单内的 `W` 上界 |
| --- | ---: | ---: | ---: |
| 0，Thomas | 68 | 520192 | 4,161,536 B |
| 1，部分选主元 LU | 68 | 131072 | 2,097,152 B |
| 2，QR | 67 | 262144 | 4,194,304 B |

专项脚本的 `m=4096`、`batchCount=4096` 使 I/O 达 512 MiB。该尺寸下三种算法按设计均查询 8 MiB，专项脚本默认执行 `algo=0`，LU 和 QR 另按相同规模补充工作区与分配证据。峰值分析需覆盖框架分配器之外的底层库与运行时内存。随附 GPU CSV 的 Kernel 数据可用于性能比较，内存结论需要补齐设备级分配证据。报告保留通过 `ACL_DEV_ATTR_L2_CACHE_SIZE` 取得的设备原始字节数。如果采用任务书的工作区验收路线，需额外证明工作区片上使用范围，并同时满足 112 MiB 和设备实测 L2 容量两项限制。

## 兼容性分析

沿用 ops-sparse 公共 C ABI、handle 和 stream 语义，新增复数符号，既有实数接口保持兼容。与 cuSPARSE 12.6.3 对齐交错数组、三个 algo 编号和 `x` 原位更新约定。工作区容量按本实现的查询结果分配。正式验收记录设备、驱动、固件、CANN、编译器、操作系统、Python、PyTorch、torch_npu、ATK、CUDA/cuSPARSE 及被测提交，以便复现。
