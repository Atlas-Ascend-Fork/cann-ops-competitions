# aclsparseCgtsv2StridedBatch 算子设计（950）

状态：设计草案，2026-12-09；实现、性能、精度和 950DT 兼容性均待验证。本文依据随附《aclsparseCgtsv2StridedBatch 算子开发（950）任务书》及 `test_cases`，按社区设计模板组织。提交至 cann-ops-competitions 对应任务目录；该目录名称参考同任务在审 PR，最终以社区审核为准。

# 需求背景（required）

## 需求来源

12 月社区任务：在 Ascend 950 上为 ops-sparse 增加 complex64 的无主元批量三对角方程求解和工作区查询，对标 CUDA 12.6.3 cuSPARSE 对应的 StridedBatch 接口。功能、精度、性能和内存正式验收在 950PR；交付还须支持 950DT。任务书第 2～5 节及附件是验收依据。

## 背景介绍

网格线扫描等场景需对多组独立三对角系统求解。每系统系数和 RHS 从 `base + batch * batchStride` 开始，元素为实部、虚部交错的两个 FP32。每组系数可以不同；RHS 在原地址覆盖为解。这里不是共享一组系数、多 RHS 的 Cgtsv2，也不交换主元。

# 需求分析（required）

## 需求描述与拆解

- 两个公共 C 接口：`aclsparseCgtsv2StridedBatch_bufferSizeExt` 和 `aclsparseCgtsv2StridedBatch`；按任务书参数顺序，复数类型 `aclsparseComplex64 { float real; float imag; }`，编译期验证大小 8、偏移 0/4。本地仓库已有 `aclsparseComplex_t`，字段为 `x/y` 而非 `real/imag`；二者虽可具有相同内存布局，但字段名与 C 类型兼容性不同，不能直接别名后声称满足任务声明。实现前需核对上游和任务要求，采用不破坏现有 ABI 的公共定义。
- `m >= 3`、`batchCount > 0`、`batchStride >= m`，stride 单位为复数元素，不额外要求对齐或向上补齐。每个数组至少 `(batchCount-1)*batchStride+m` 个复数元素；`dl[first]=0`、`du[last]=0` 是输入约束。
- `dl/d/du` 只读；`x` 有效位置原地写解，间隙和保护区不写。调用使用 handle 绑定 stream，异步下发；重复调用时由调用者恢复 RHS。
- 工作区地址按 128 字节对齐，查询和执行使用同一布局计算；校验可观测的参数、地址重叠和算术溢出。裸指针接口不能直接知道 dtype、shape、分配容量或 workspace 实际大小；这些由适配层及内存检查验证，不虚报 host 可检查能力。
- 算法无主元；有限、非奇异且数值稳定的输入进入普通精度与性能验收。奇异、病态、非有限值分别诊断，不承诺任意非奇异输入都稳定。

# 详细设计（required）

## 算子分析

令 `a_i=dl_i`、`b_i=d_i`、`c_i=du_i`、`r_i=x_i`，求 `a_i X_{i-1}+b_i X_i+c_i X_{i+1}=r_i`。第一个 `a` 和最后一个 `c` 为零。使用 FP32 分量复数计算，数值范围处理和中间舍入须由设备实验与精度结果决定；输入稳定不代表可以忽略复除溢出风险。

已有本地 ops-sparse 检出 `8ae010553dee5b8b06a09aa5b2023b29bca6898f`：`sparse/gtsv2_strided_batch/arch35/` 的实数实现以 batch 分核、UB 内 CR 和大系统 GM 分层 CR 为参考；其 host 对 stride 按补齐长度和 8 元素对齐作限制，不满足本任务，不能原样使用。`sparse/cgtsv2/arch35/` 的 handle/stream 和复数运算可供参考，但该算子带主元且多 RHS 共用系数，算法和接口不可直接替代。该检出仅用于设计参考，实际开发前须核对上游基线。


### 公共接口

```cpp
aclsparseStatus_t aclsparseCgtsv2StridedBatch_bufferSizeExt(
    aclsparseHandle_t handle,
    int m,
    const aclsparseComplex64* dl,
    const aclsparseComplex64* d,
    const aclsparseComplex64* du,
    const aclsparseComplex64* x,
    int batchCount,
    int batchStride,
    size_t* bufferSizeInBytes
);

aclsparseStatus_t aclsparseCgtsv2StridedBatch(
    aclsparseHandle_t handle,
    int m,
    const aclsparseComplex64* dl,
    const aclsparseComplex64* d,
    const aclsparseComplex64* du,
    aclsparseComplex64* x,
    int batchCount,
    int batchStride,
    void* workspace
);
```
## 算子实现

### 数值算法：循环消元与回代

以保留偶数行、消去相邻奇数行为例，下一层各行互不依赖。边界缺失邻居贡献为 0；设 `l=i-1`、`r=i+1`，对存在的邻居分别计算 `alpha=-a_i/b_l`、`beta=-c_i/b_r`，再更新：

```text
a'_i = alpha * a_l
b'_i = b_i + alpha * c_l + beta * a_r
c'_i = beta * c_r
r'_i = r_i + alpha * r_l + beta * r_r
```

消去前保存奇数行的 `a,b,c,r`；每层长度减半，直到剩余一行求解。回代时先恢复已保留偶数行，再按 `X_j=(r_j-a_j*X_{j-1}-c_j*X_{j+1})/b_j` 求被消去的奇数行。每层只读取上一层完整结果；回代只读取已完成的邻居。可以把非幂次系统内部补到 `P=next_pow2(m)`，补充行采用 `a=c=r=0,b=1`，但不得从用户 padding 读取数据，也不得写回补充行。首末与缺失邻居显式掩码；实现需验证复除分母和极值行为。若中间主元为零，结果诊断而非声称成功求解。

复除优先评估缩放除法（比较分母实虚部幅值，按比例计算），以避免直接计算 `real²+imag²` 导致不必要溢出；零、极小、NaN、Inf 分支及设备指令语义需实测。禁止在运行时读取输入判断“对角占优”后把不满足者静默视为合法普通结果。

### Host 设计与分派

1. 查询接口校验 handle、参数指针、`m/batchCount/batchStride` 和 `bufferSizeInBytes`；执行接口另外校验需要的 workspace 非空及 128 字节对齐。用无符号宽整数逐步检查 `(batchCount-1)*batchStride+m`、乘 8、地址区间和工作区计算的溢出。重叠区间、设备指针属性等仅在 API/运行时可可靠查询时检查；执行前由上层负责满足不可观测约束。实际返回码对齐 ops-sparse 约定并通过 UT 覆盖。
2. 从 handle 获取绑定 stream，查询可用 AIV 核数与 UB 容量。路径以资源公式而非固定 m 阈值选择：短系统在 UB 容纳全部活跃数组、回代保存区、临时复数算术与对齐空间时采用片上 CR；否则采用 GM 分层 CR。无隐式同步、无按次动态分配；工作区大小由相同规划器计算。
3. `blockNum = min(AIV核数, batchCount, workspace可提供的并发槽数)`，每核按 grid-stride 循环处理多个系统，单系统始终由一个核负责，槽独占直到该核完成该系统。小 batch 长系统并行不足是明确风险，后续可评估多核分层路径，但须重新设计阶段屏障与工作区并计入所有 kernel 时间。
4. 避免跨合法范围搬运：非对齐 stride 用目标架构支持的非对齐搬运或尾部安全加载，写回恰好 `m` 个元素；相关 API、对齐限制和性能须在 950PR 上通过原型验证，不能假定常规 DMA 会屏蔽越界。

### Kernel、缓冲与工作区

短路径中，每核一次读取一个系统的四个有效数组到 UB，补内部虚拟行；CR 正向、终止求解、回代均在 UB 中进行，最后只写回 `x[0:m]`。理论用户数据量每系统为读取 `4*m*8` 字节、写入 `m*8` 字节，未计对齐、指令和缓存影响。每层数据由 Vector 运算，初期核内顺序阶段执行；搬入/计算/搬出之间按所用 Ascend C API 的事件依赖同步。双缓冲仅在内存足够且实测有收益后采用。

长路径使用每核独占的 GM workspace 槽，依次执行外层缩减、内层 UB 求解、外层回代。正向每层按 tile 读取当前四数组及相邻 halo，形成下一层四数组，并保存被消去行的四数组；反向按保存数据与相邻已解值分 tile 回代。相邻层必须在本核前一层所有写完成并对后续读可见后开始，正确使用 MTE/Vector 事件及屏障；不得假定跨核隐式同步。每个系统由同一个核顺序完成，各核之间无数据依赖。

初始工作区规划上界（实际实现的分区偏移和溢出检查须与查询保持同源）：每槽四个当前数组和四个下一层数组各留 `P` 个 complex64，再为所有层保存四数组预留 `P` 个 complex64，共 `12*P*8` 字节，按 128 字节向上对齐；tile halo、内部临时和对齐若无法计入上述区间须额外明确加计。保存数组总行数小于 P；双区预留为保守设计，可在完成边界和生命周期证明后收紧。槽数不超过并发核数及 batchCount，优先按实际设备与 112 MiB 的较小值控制总分配，至少保留一个槽。若单槽本身超预算，则按完整公式返回实际需求并标记工作区路线不满足；不得因静默截断导致越界。最大验收规模、实际 L2 查询和是否可证明片上使用范围均待测；仅控制工作区大小不等于证明驻留 L2。若该路线不能举证，改用任务书允许的同口径总峰值路线。

UB 预算为 `align(片上活跃数组 + 保存区 + 复数运算临时 + 索引/掩码 + DMA 缓冲 + 栈与保留空间)`；外层 tile 从实测可用 UB 反推，并对所有 buffer 与尾部 halo 计入。具体各数组数量、生命周期、容量、事件和利用率须在最小 kernel 实现后按实际 API 精化，不能凭理论上限宣称已适配 950PR/DT。

### 性能预算与原型

正式要求 203 例逐例 `GPU kernel median / NPU kernel median >= 0.3`，因此 NPU 上限为 GPU 中位时间除以 0.3。代表例：P-001 287.633 µs、P-002 129.710 µs、P-003 94.830 µs。测量包括一次调用全部求解 kernel；预热至少 10 次、正式采样至少 30 次，Event 仅参考。当前没有 NPU 实测数据，不能推断达标。

优先验证三条机制：`m=63,batch=17,stride=80` 的非幂次及 padding；`m=4096,batch=32` 的长系统；`m=127,batch=4096,stride=144` 的多 batch 调度，并增加 batch=1、stride=m 的对照。先实现最小 CR 和复除探针，验证有效区写回、数值和内存边界，再以完整 API 样本检验工作区、复数运算与阶段开销；若 batch 很小暴露并行不足，设计带可证明屏障的多核路径，而非仅调小 tile。

## 支持硬件

目标：Ascend 950PR 与 950DT（arch35），实现与运行均待验证。当前已连接 950PR，`npu-smi` 状态 OK，CANN 环境路径为 `/usr/local/Ascend/cann-9.2.2`；未验证 950DT。实际 UB、核数、L2 字节数及完整软件版本以设备查询为准。

## 约束与兼容性

新增 C ABI，不改变已有实数及 Cgtsv2 符号；公开复数类型与已有定义冲突问题在实现前解决。只支持任务书的 complex64、固定跨度与无主元语义；用户必须提供满足端点、容量、生命周期和异步 stream 要求的有效设备缓冲。若输入输出或 workspace 发生不支持的重叠，按可检测范围报错并在文档中说明。实际发生的资源申请和运行错误按仓库约定映射，不假设所有设备错误都可同步返回。

# 可维可测分析

## 精度、性能和内存验收

- 正式精度：附件 ATK 固定 200 + 现场独立种子随机 800，普通、ACC 和特殊值同一混合集并审计每例 seed/分布/比较器/后端；CPU 独立 complex128 求解及残差复核。实部和虚部各满足 `2^-13 + 2^-13*abs(golden)` 比例至少 0.99，最大有限绝对误差不超过 `max(1e-2, 32*ULP(g_low))`；特殊值、奇异和不稳定情况依任务书单列。校验系数、padding、保护区、原地址和重复调用。
- 正式性能：附件 `official_performance.json` 203 例及 GPU CSV，采集每次调用全部 kernel，逐例对比；保留原始 trace、样本、输入摘要、版本与错误。不得把 Event 当 kernel 成绩。
- 全规模记录输入就绪 HBM 基线、总峰值和额外峰值，额外峰值不超过 `max(16 MiB, 1.5 × 同口径 GPU 额外峰值)`；物理 I/O 超过 500 MiB 的案例另按任务书选择总峰值或 workspace/L2 路线并完整举证。框架外分配与 RHS 备份计入。
- 专项覆盖最小尺寸、边界、非对齐 stride、非幂次、端点、原位与 padding、stream、整数溢出、别名、空指针、workspace 对齐及不足、资源错误。裸指针看不见的容量、dtype、shape 由适配层或内存检查器验证。
- 验收启动时按任务书安装并记录最新已发布 ATK wheel，同一版本运行 `atk case` 与 `atk task`。验收报告按任务书要求保留 ATK JSON 的 SHA-256、输入指纹、环境版本和日志；当前尚未执行任何正式测试。

## 待验证和待确认

1. 本次社区任务的线上任务页、报名状态及任务目录是否获得社区认可尚未核实。
2. 公共 `aclsparseComplex64` 与仓库已有类型的命名/布局兼容性；目标接口错误码及可用设备指针查询能力。
3. 950PR/950DT 的复数除法原语、非对齐搬运、UB/L2 属性及多核同步；长系统内存路线和大规模工作区上界。
4. 最小 kernel、独立 Golden、ATK、203 例性能与内存全量均未实施，所有性能数值仅为任务预算。
