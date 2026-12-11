# aclsparseCgtsv2StridedBatch 算子设计文档

> 任务：12 月社区任务-aclsparseCgtsv2StridedBatch 算子开发（950）  
> 任务页（唯一 ID：14040d489b0648cf80c6f8f31e156a87）：https://www.hiascend.com/activities/task-center/details/14040d489b0648cf80c6f8f31e156a87  
> 队名：dreamquster  
> 设计文档提交路径：`04_tasks/01_community-task-2026/tasklist/14040d489b0648cf80c6f8f31e156a87-aclsparseCgtsv2StridedBatch-950/dreamquster/docs/design.md`  
> 说明：任务列表尚未公布该任务的数字编号，目录名按仓库既有先例使用任务页唯一 ID（参考 `1346040879fe4915a93d6fe5d573d3d1-aclsparseCgtsv2_nopivot-950`）。  
> 目标代码仓：https://gitcode.com/cann/ops-sparse  
> 参考基线：ops-sparse `master`，`cf568b67061cc9d323d3438be697500448d76159`  
> 目标代码目录：`sparse/cgtsv2_strided_batch/arch35/`、`test/cgtsv2_strided_batch/`  
> 文档状态：设计评审稿；设备功能、精度、性能和内存均待 950PR 实测

# 需求背景（required）

## 需求来源

CANN 社区任务 2026 - 12 月社区任务。任务书要求：在昇腾 950PR / 950DT 上使用 Ascend C 实现 complex64 批量三对角线性方程组求解，提供 workspace 查询和求解两个公共 C 接口，分别对标 cuSPARSE：

- `cusparseCgtsv2StridedBatch_bufferSizeExt`
- `cusparseCgtsv2StridedBatch`

验收通过后合入昇腾稀疏算子开源仓 ops-sparse。

950PR 是功能、精度、性能和内存的正式验收设备；950DT 未实测时必须标记为未验证。正式精度参考只能是独立 CPU complex128 Golden，不能以 GPU 或设备输出构造 Golden。

## 背景介绍

### 应用场景

批量三对角求解广泛用于网格线扫描、隐式时间推进、样条插值等场景。固定跨度（strided）布局允许每个系统按 `batchStride` 等距存放，天然支持带填充的批次数据；解原地写回右端项，可复用迭代缓冲。

### 仓内现状分析

ops-sparse 仓库现状（master）：

- 已有 `sparse/gtsv2_strided_batch/arch35/`，实现 FP32（S 前缀）版本，采用 compact 循环消元（CR），包含纯 UB 路径（m ≤ 2048）与外层 GM 分块 CR 路径（m > 2048）。
- 公共头 `include/cann_ops_sparse.h` 已有 `aclsparseComplex`（`{float x; float y;}`，布局与 `float2` 兼容）及别名 `aclsparseComplex_t`。
- C（complex64）版本目前标注为不支持。

本任务在既有 FP32 版本工程骨架上新增 complex64 版本：

1. 新增两个公共接口及复数类型契约；
2. 新增复数 CR 运算与复数 workspace 布局；
3. 放宽 `batchStride` 约束（本任务只要求 `batchStride >= m`，不要求 8 对齐）；
4. 按任务书要求把额外内存峰值与 workspace 控制在验收门槛内。

### 工程基线与不可直接继承项

可复用工程骨架、host 下发方式和分层 CR 思路，但不能直接继承以下参数：

- FP32 的 `m <= 2048` 纯 UB 阈值不能直接用于 complex64；复数数据和工作缓冲区约占双倍空间，临时向量也更多。
- FP32 的 `batchStride % 8 == 0` 限制不符合本任务；C 版本须支持任意 `batchStride >= m`。
- FP32 按 batch 分配 GM workspace 的方式会随 batchCount 增长；本任务改为按活跃核分配并在核内顺序复用。
- 现有 `aclsparseComplex` 的成员为 `x/y`，不满足任务书要求的公共 `real/imag` 成员契约。

# 需求分析（required）

## 需求描述

### 接口定义

两个公共接口的签名严格采用任务书声明：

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

| 参数 | 语义 | 约束 |
|---|---|---|
| handle | 库上下文及绑定 stream | 有效 |
| m | 系统阶数 | >=3 |
| dl/d/du | 各系统三条对角线 | complex64，只读 |
| x | RHS 输入和解输出 | complex64，原位写入 |
| batchCount | 系统数 | 正整数 |
| batchStride | 系统起始偏移 | 元素数，>=m |
| bufferSizeInBytes | workspace 查询结果 | 有效 host 输出地址 |
| workspace | 求解临时区 | 查询所得容量，地址须 128 B 对齐 |

### 功能与布局

对 `i = 0 .. batchCount-1` 求解独立系统 `A^(i) · X^(i) = B^(i)`。`dl/d/du` 为三条只读对角线，`x` 调用前保存 RHS，调用后在同一地址保存解。

- `m >= 3`、`batchCount > 0`、`batchStride >= m`，stride 单位为 complex64 元素，不是字节。
- 四个数组的第 i 个系统均起始于 `base + i * batchStride`；最小物理元素数为 `(batchCount-1)*batchStride+m`。
- 每个系统 `dl[0]=0`、`du[m-1]=0`；不交换主元，不承诺任意非奇异或病态系统稳定。
- 只写 `x` 的每批前 m 个有效元素；`dl/d/du`、stride padding 和调用方保护区逐元素不变。
- 求解在 handle 绑定的 stream 上异步执行；重复调用前由调用方恢复原始 RHS。

## 需求拆解

### 验收指标

| 维度 | 要求 |
|---|---|
| ABI | 两个函数签名严格采用 `aclsparseComplex64`；该类型含 `float real, imag`，大小 8 B，成员偏移 0/4 |
| 精度 | ATK 固定 200＋现场随机 800；**两套集合均内嵌 ACC-001～003**；实部、虚部分别按 FLOAT32 混合容差；complex128 残差复核 |
| 采样分布 | 普通用例原始 complex64 采样均匀/正态各占 50%，逐例记录分布类型、采样范围及正态均值与标准差；固定集与随机集均须落盘 |
| 普通容差 | `abs(actual-golden) <= 2^-13 + 2^-13*abs(golden)` 的比例 ≥ 0.99；最大有限绝对误差 ≤ `max(1e-2,32*ULP(g_low))` |
| 特殊值 | NaN 位置、Inf 位置及符号按声明语义检查；NaN 内部编码与符号不参与比较；未定义的非有限、奇异和不稳定系统单列诊断，不计普通通过率 |
| 性能 | 冻结 203 例；预热 10 次、正式采样 50 次（不少于 30 次，有效 Kernel 样本 >10）；保存均值，按单次调用全部计算 Kernel 之和的中位数判定 `GPU/NPU >= 0.3` |
| GPU 基线 | 必须调用 `cusparseCgtsv2StridedBatch` 与 `cusparseCgtsv2StridedBatch_bufferSizeExt`，不得借用其他算法或批布局；记录内存分配器配置、执行流与实际调用接口 |
| Event | 与 Kernel 同 stream、同调用范围采集，只作参考，不能替代 Kernel |
| 内存 | 记录输入就绪基线、运行总峰值和额外峰值；额外峰值 ≤ `max(16 MiB,1.5×GPU 额外峰值)`；多张量共用同一块内存只计一次；统计须覆盖库内部、底层运行库和框架分配器以外的分配；不得只凭框架内存分配器统计宣布通过 |
| 大 I/O | 物理 I/O >500 MiB 时走总峰值比例路线或 workspace 路线；workspace 上限为 `min(112 MiB,实测 L2)`，并提交实际片上使用证据 |
| ATK | 从发布仓安装最新已发布 wheel，用例生成与运行使用同一版本；`python -m pip show atk` 核对并记录版本、wheel 文件名、发布标签及 ATK JSON 的 SHA256 |
| 封装 | 性能与内存测试中 GPU/NPU 使用相同自定义 Torch 封装、相同物理输入和相同调用计时范围 |
| 交付路径 | `test_cases/accuracy_fixed_200.json`、`test_cases/accuracy.yaml`、`test_cases/official_performance.json`、`test_cases/README.md`、`test_cases/performance/gpu_performance_Cgtsv2StridedBatch.csv` |
| 专项 | 最小形状、stride、端点零、只读/原位/padding、重复调用、stream、溢出、别名、非法参数、workspace、资源失败 |

### 范围与非目标

- 不实现选主元、通用稠密求解或 interleaved 布局。
- 裸指针不携带容量、dtype、device 和完整 shape 信息；native C 层只能校验可表达参数、基址相等别名和地址对齐，不能声称自动识别所有重叠、越界或 workspace 容量不足。
- 上述不可见信息由 Torch/FFI 适配层校验；native 容量边界再用 guard bytes、受控分配和内存检查器举证。
- 奇异、不稳定或语义未定义的非有限输入只作诊断，不以“返回 SUCCESS”冒充数值正确。

# 详细设计（required）

## 算子分析

### 数学公式

三对角第 r 行满足：

```text
dl[r] * X[r-1] + d[r] * X[r] + du[r] * X[r+1] = B[r]
```

采用 compact CR。正向每层消去当前活跃序列中的奇数位置，将剩余方程压缩到连续前半区。对保留行 i，其相邻活跃行为 L、R：

```text
kL       = a[i] / b[L]
kR       = c[i] / b[R]
a'[i]    = -kL * a[L]
c'[i]    = -kR * c[R]
b'[i]    = b[i] - kL * c[L] - kR * a[R]
rhs'[i]  = rhs[i] - kL * rhs[L] - kR * rhs[R]
```

缺少的边界邻行按 `a=c=rhs=0、b=1` 处理。重复至一个未知量，随后逆层回代：

```text
X[i] = (rhs[i] - a[i]*X[L] - c[i]*X[R]) / b[i]
```

`mPad = 2^ceil(log2(m))`；补齐行仅在私有工作区构造为单位行，不读取 GM padding。所有层数、保存区大小和偏移由 host 与 kernel 共用同一布局定义，避免双源计算。

### 支持数据类型

仅支持 complex64，存储和计算均为两个 FLOAT32 分量。公共类型为独立的标准布局结构，含 `float real` 与 `float imag`，大小 8 B，成员偏移分别为 0 和 4。

不新增其他复数精度；`aclsparseComplex` / `aclsparseComplex_t`（`x/y` 成员）保持不变，避免破坏既有接口。

### 支持形状

- `m >= 3`、`batchCount > 0`、`batchStride >= m`，stride 单位为 complex64 元素。
- 每个缓冲至少容纳 `(batchCount-1)*batchStride+m` 个元素；`batchStride > m` 时存在 stride padding。
- 三个精度代表场景：

| Case | m / batchCount / batchStride | 场景 |
|---|---|---|
| ACC-001 | 257 / 8 / 272 | 复数严格对角占优，非幂次、含 padding |
| ACC-002 | 4096 / 32 / 4096 | 长幂次系统，批间无串扰 |
| ACC-003 | 63 / 17 / 80 | 非幂次多批，尾部与 padding 放保护值 |

- 三个性能代表场景：

| 用例 | case_index | m / batchCount / batchStride | GPU Kernel / Event（µs） |
|---|---:|---|---|
| P-001 | 200 | 4096 / 256 / 4096 | 86.2900 / 116.3200 |
| P-002 | 201 | 3071 / 128 / 3136 | 38.9130 / 65.4080 |
| P-003 | 202 | 127 / 4096 / 144 | 28.4490 / 44.3040 |

## 算子实现

### 公共类型与 ABI

新增独立的标准布局类型，而不是把现有 `x/y` 类型简单改名：

```cpp
typedef struct aclsparseComplex64 {
    float real;
    float imag;
} aclsparseComplex64;
```

公共头在 C/C++ 编译模式分别验证 `sizeof == 8`、`alignof == 4`、两个成员偏移为 0 和 4。现有 `aclsparseComplex` 与 `aclsparseComplex_t` 保持不变，避免破坏其他接口。新增函数严格使用任务书声明（见「接口定义」）。

C 导出符号、库注册和构建清单同步增加；只增不改既有 S 版本符号。

### Host 侧设计

#### 参数校验与下发

| 检查 | 处理 |
|---|---|
| `handle == nullptr` | `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` |
| 查询输出指针为空 | `ACL_SPARSE_STATUS_INVALID_VALUE`，不访问设备数据 |
| `m < 3`、`batchCount <= 0`、`batchStride < m` | `ACL_SPARSE_STATUS_INVALID_VALUE`（与 S 版本的差异见下节） |
| `dl/d/du/x` 任一空指针 | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| `x` 与任一系数基址相同 | 拒绝并返回 `INVALID_VALUE`，防止只读输入被原位写坏（属对 S 版本的行为收紧） |
| `m > 2^30` | `ACL_SPARSE_STATUS_NOT_SUPPORTED`，查询接口同时置 `*bufferSizeInBytes = 0`；与 S 版本 `kMaxMPractical` 一致 |
| `log2(mPad)` 超过上限常量或外层层数超过上限常量 | `ACL_SPARSE_STATUS_NOT_SUPPORTED`，不下发 |
| 元素数、字节数、mPad、workspace 计算溢出 | 使用 uint64/size_t 上界检查并预留 128 B 对齐余量；统一返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED` 且置 `*bufferSizeInBytes = 0`，不下发 |
| GM 路径 workspace 为空或非 128 B 对齐 | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| handle stream 为空 | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 平台信息/资源申请失败 | 按实际来源返回 `ALLOC_FAILED`、`INSUFFICIENT_RESOURCES` 或 `INTERNAL_ERROR` |
| kernel enqueue 失败 | 清除先前线程错误后下发并 peek，本次失败返回 `EXECUTION_FAILED` |

查询接口成功时写入唯一所需字节数，失败时置 0；查询不修改设备输入。主接口不查询或分配调用方 workspace，不在 host 同步 stream。workspace 的实际容量、部分重叠、错误 dtype/device/shape 由适配层先行拒绝并保存证据。

#### 与既有 S 版本的行为差异

C 版本与仓库既有 `aclsparseSgtsv2StridedBatch` / `aclsparseSgtsv2StridedBatch_bufferSizeExt` 的校验规则不同。实现须按下表落地，并在 UT/ST 与接口文档中显式记录，避免对标比对误判。

| 项 | S 版本现有行为 | C 版本行为 | 依据 |
|---|---|---|---|
| `batchCount == 0` | 主接口返回 `SUCCESS` 并跳过 kernel；查询返回 `0`+`SUCCESS` | 返回 `INVALID_VALUE` | 任务书参数表要求 `batchCount` 为正整数 |
| `batchStride` | 要求 `>= align8(mPad)` 且 `% 8 == 0` | 要求 `>= m`，任意 stride | 任务书要求支持任意 `batchStride >= m` |
| `x` 与系数别名 | 无别名检查 | 基址相等即拒绝 | 任务书要求 `dl/d/du` 只读且逐元素不变 |
| `m` 上限 | `> 2^30` 返回 `NOT_SUPPORTED`，`bufferSize = 0` | 同左 | 沿用 `kMaxMPractical`，保证 `int32 batchStride >= mPad` 可满足 |
| workspace 溢出 | 返回 `NOT_SUPPORTED`，`bufferSize = 0` | 同左 | 沿用既有溢出防御口径 |
| UB 容量不足（`m <= I`） | 查询与主接口一致返回 `NOT_SUPPORTED`，`bufferSize = 0` | 同左 | 沿用既有契约；与 cuSPARSE“总是给出可用 buffer”存在对标差异，须在接口文档声明 |

`batchStride` 放宽后，32 B DataCopy 约束改由 Kernel 侧的对齐快速路径与通用路径承担，host 侧不再以对齐条件拒绝合法输入。

#### UB 内层阈值与分核

定义 `I` 为外层 GM 路径最终装入 UB 的内层 mPad。`I` 不再固定为 2048：

1. 按 complex64 真实队列、临时向量、save 区和 offset 表统计 `UbEstimate(mPad)`；双缓冲队列按实际深度（2 倍）计入，不得按单缓冲估算。
2. `I` 是**编译期常量**，由目标 arch35 的静态缓冲区清单确定，不在运行时按平台查询重选；运行时只校验“实际 UB 容量是否容纳该静态布局”。这样 host 查询、下发与 kernel 侧布局始终同源，不会出现 host 与 kernel 各自计算 `I` 的双源风险。
3. 运行时校验失败（实际 UB 容量不足以容纳静态布局）时，查询接口与主接口一致返回 `NOT_SUPPORTED` 且 `bufferSize = 0`；该行为与 S 版本一致，但与 cuSPARSE“总是返回可用 buffer”存在对标差异，须在接口文档声明。
4. 校验通过后，查询接口和下发共用同一 `I`、内层 save 大小及全部区域偏移；这些值由 host 计算后随 TilingData 下发，kernel 不独立重算。
5. `m <= I` 时全 CR 在 UB 内完成，workspace 为 0；`m > I` 时外层在 GM 分块 CR，归约到 `I` 后进入 UB 求解并逆层回代。

`numBlocks = min(GetAivCoreCount(), batchCount, workspaceCapCores)`，batch 按核均分，余数分给前若干核。每个核顺序处理自己的 batch，workspace 按 `blockIdx` 寻址，不使用全局 `batchIdx` 寻址，从而安全复用每核 scratch。

### Kernel 侧设计

#### complex64 运算

存储和计算均为两个 FLOAT32 分量。乘加可使用实部/虚部向量链：

```text
(a+bi)(c+di) = (ac-bd) + (ad+bc)i
```

不能直接使用 `c²+d²` 的无缩放复除作为唯一实现，因为有限输入也可能在平方时上溢或下溢。采用按分母分量缩放的 Smith 形式，并用向量 mask 合并两条路径：

```text
若 |c| >= |d|：r=d/c，den=c+d*r，
  (a+bi)/(c+di) = ((a+b*r) + (b-a*r)i) / den
否则：        r=c/d，den=d+c*r，
  (a+bi)/(c+di) = ((a*r+b) + (b*r-a)i) / den
```

对零分母和非有限值不做“修复”或静默替换；按 IEEE 传播并归入特殊值诊断。

两条缩放路径在向量化实现中会同时计算，再用 mask 选择结果；非活跃路径在 `den = 0` 时会产生 Inf/NaN 中间值。实现须保证：选择操作按掩码逐元素取值，活跃路径结果不被非活跃路径的 Inf/NaN 污染；掩码由 `|c| >= |d|` 的比较结果直接生成，不依赖中间值；最小 Kernel 须专门覆盖“两个分支各自出现零分母”的用例，验证选择后结果与标量参考一致。

需用最小 Kernel 验证 float2 读写、复乘、缩放复除和边界溢出，再接入完整 CR。

#### 任意 stride 与内存保护

- 快速路径：当前 batch 的 GM 起址与搬运字节数同时满足 32 B 对齐时，使用 `DataCopy` 批量搬运。
- 通用路径：起址或长度不满足 32 B 对齐时使用 `DataCopyPad`（其本身即支持非对齐搬运）；`DataCopyPad` 无法覆盖的尾部或极端偏移，通过每核对齐中转区或标量读写回退。两条路径都禁止越界读写到相邻 batch。
- 回写严格限制为 `m*8` 字节有效区；padding 不作为单位行输入，也不作为向量化回写目标。
- GM 地址计算使用 64 位；UB 内偏移、tile 长度和循环变量使用已证明足够的整数类型。
- 正式性能集包含 stride padding 0/1/7/16 等非对齐情形，并非只有最后三个代表场景；通用路径也需纳入性能分析。
- 外层 tile 尺寸固定为 `kOuterTileElems = 1024` 元素（与基线一致），随 TilingData 下发；kernel 不自行推导 tile 长度。

#### Kernel 流水

每个活跃核执行：

1. 由 `blockIdx` 得到 batch 范围和私有 workspace 基址。
2. 外层按 tile 搬入系数/RHS，完成复数 CR，将工作层和回代历史写入本核 GM scratch。
3. 归约到 `I` 后整体搬入 UB，完成内层 CR 和顶层求解。
4. 逆序读取各层保存数据并回代；只将本批 m 个有效解写回原 x 地址。
5. 继续下一批，复用同一 scratch。

MTE2 → V → MTE3 采用双缓冲，队列深度 2 已计入 `UbEstimate`；实部/虚部向量链复用分母和缩放因子，减少复除开销。小 m 大 batch 重点减少逐批 DMA 和同步开销；大 m 重点优化外层 GM 流量。

#### 迭代修正决策

是否增加一次迭代修正按下列准则决定，不得留到实现后临时决定：

1. 先在 fixed 200 与 random 800 的普通用例上统计混合容差失败率与最大绝对误差分布。
2. 若普通用例全部通过且最大有限绝对误差余量不小于 2 倍门限，不启用迭代修正。
3. 若存在失败用例，先定位是复除精度、CR 层间累积还是输入病态；确认属于算法累积误差时，才评估一次迭代修正。
4. 启用前必须在 203 例性能集上量化代价：若导致任一例 `GPU/NPU` 中位数比值跌破 0.3，则不启用，改用缩放复除或分块策略优化。
5. 决策结论、触发用例和代价数据写入验收报告。

### Workspace 与内存设计

以下以 complex64 元素为计算单位，最终统一转换为字节并按 128 B 对齐：

```text
C       = 8 bytes
S_A     = align4(mPad) + 4        // align4 = 32 B 对齐（4 个 complex64）；+4 为 32 B 尾部过读保护
S_B     = align4(mPad/2) + 4
P       = align128(4*(S_A+S_B)*C + 4*(mPad-I)*C)   // mPad > I
W       = min(112 MiB, ACL_DEV_ATTR_L2_CACHE_SIZE 实测值)
coresW  = floor(W/P)                                // 仅 P <= W 时有意义
blocks  = min(AIV 核数, batchCount, coresW)
bufferSize = align128(blocks*P)
```

- 公式中的 `4` 是 CR 需要保存的**四路系数**（`a/b/c/rhs`，对应基线 `GTSV2_NUM_SAVE_ARRAYS`），不是“层数”。Region A 按 `S_A` 保存外层当前层四路系数，Region B 按 `S_B` 保存下一层四路系数，二者构成外层正向消元的交替工作区。
- SaveRegion 保存外层回代历史，大小 `4*(mPad-I)` 元素：外层层数把 `mPad` 归约到内层 `I`，其回代所需四路系数历史按 `mPad-I` 的差值一次性预留；内层 `I` 层的回代历史位于 UB save 区，不占 GM workspace。
- 尾部保护 `+4` 元素等于 32 B，与基线 `GTSV2_GUARD_FLOATS = 8`（8 个 float = 32 B）**字节等价**。若 kernel 侧 halo 逻辑按元素个数而非字节使用该保护长度，须同步改为 4 个 complex64 元素，禁止直接沿用 8。
- 每核区域按 `blockIdx` 隔离，核内多批顺序复用同一 scratch。每批求解自包含，上一批内容不影响本批；但 halo/staging 窗口若依赖初值，须在每批开始时显式初始化，不得依赖上一批残留。
- `P > W` 时统一返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED` 且查询接口置 `*bufferSizeInBytes = 0`；不返回单核需求、不改走内存比例路线、不把核数截成 0。该情况说明该规模不满足 workspace 路线，须在验收记录中如实标注。
- 上述上界只约束本实现显式 workspace，不包括框架、运行时或其他库分配；这些仍须计入 HBM 峰值。

以 `I=1024` 为计算示例（最终取值必须由真实 UB 清单确认）：

| m | P/核 | 示例 blocks | 示例总 workspace |
|---:|---:|---:|---:|
| 4096 | 295,168 B | 64 | 18,890,752 B（约 18.02 MiB） |
| 65536 | 5,210,368 B | 22 | 114,628,096 B（约 109.32 MiB） |

第二个示例覆盖 `m=65536、batchCount=1024、stride=65552` 的大 I/O 验收规模，22 核总需求低于 112 MiB。示例中的 `blocks = 64` 是按 950PR AIV 核数为 64 的假设值，最终必须以 `GetAivCoreCount()` 实测结果重算并更新表格；该假设不得写入验收报告。

该计算不是实测证据。正式报告须记录两端查询值、实际分配、L2 原始字节数（`ACL_DEV_ATTR_L2_CACHE_SIZE`）和片上访问记录。workspace 位于 GM 时不因“小于 L2”自动视为常驻 L2，因此片上使用范围按下列方式举证，缺一即视为证据不足：

1. 记录 workspace 的实际分配地址区间、字节数和对齐方式，证明其落在预期范围且未与其他张量重叠。
2. 提交 msprof 或等价工具的原始 L2 访问/命中记录，覆盖最大验收规模的完整执行。
3. 记录 `kernel_trace_status` 与每次采样的设备活动明细，device copy/memset 单列。
4. 提交库与运行时的临时分配记录，证明除显式 workspace 外没有同量级隐藏分配。

另外 `blocks` 会被 `coresW` 截断：m=65536 时只用 22 核。该并行度损失直接作用于 `GPU/NPU >= 0.3` 的性能判定，必须在性能调优和风险表中显式跟踪。

### 精度保障

- Golden 使用独立 complex128 banded QR/Givens 求解，不复用 CR、Thomas 设备实现或 GPU 输出。
- 对 complex64 输出的 real/imag 两个 FLOAT32 分量分别比较，任一分量失败则整例失败。
- 最大有限误差位置确定 `g_low`；将其按 RNE 收窄到 float32，取朝 `+Inf` 的相邻间距作为 ULP。
- 端点处理：在可表示范围端点取相邻有限值的间距；`g_low` 收窄后为无穷时，改用**同号最大有限值**计算 ULP。
- 待测值为无穷而 CPU 参考值有限时，先把参考值舍入到输出类型（float32）再比较。
- 同号 Inf 计入通过元素；NaN 在普通用例不判通过；NaN 的内部编码与符号不参与比较。特殊值分类和未定义诊断分开统计。
- 每例保存原始 ATK seed、均匀/正态参数、调整后四个物理数组的摘要、实际后端、950PR 输出、混合容差结果和 complex128 残差。
- 对特殊批只剔除明确标记的异常系统，其他系统仍比较 Golden 和残差；系数、padding、guard 和 x 原地址必须核验。

## 支持硬件

- 昇腾 950PR：功能、精度、性能和内存的正式验收设备。
- 昇腾 950DT：须能正常运行；未实际运行时必须标注为未验证。
- 实现仅提交 `arch35` 目录。交付前须确认 950PR 与 950DT 是否均映射到 arch35；若 950DT 属于其他 arch，需补充对应实现或明确说明不支持，不得仅凭 950PR 结果推断 950DT 可用。
- 核数通过 `GetAivCoreCount()` 运行时查询；示例中的核数假设不得写入验收报告。
- 验收参考设备的 L2 容量为 112 MiB（117,440,512 字节），须用 `ACL_DEV_ATTR_L2_CACHE_SIZE` 查询并在报告中记录原始字节数。

## 算子约束限制

- `m >= 3`、`batchCount > 0`、`batchStride >= m`；stride 以 complex64 元素计。
- 每个系统 `dl[i*batchStride]=0`、`du[i*batchStride+m-1]=0`。
- 求解过程不交换主元，与对标接口的无选主元行为一致；不能承诺任意非奇异系统都数值稳定。
- `dl/d/du` 只读且必须逐元素不变；`x` 原位覆盖，`batchStride > m` 时只写有效 m 个元素，padding 保持原值。
- workspace 地址须按 128 B 对齐，容量为查询接口返回的字节数。
- 裸指针不携带容量信息，native 层不能声称自动校验越界或 workspace 容量不足。
- 奇异、不稳定或语义未定义的非有限输入只作诊断，不计入普通精度通过率。

# 可维可测分析

## 精度标准 / 性能标准

- 精度：950PR 输出为待测结果，独立 CPU complex128 计算为唯一精度参考；实部与虚部分别按 FLOAT32 混合容差判定，任一失败则整例失败。
- 普通容差：`abs(actual-golden) <= 2^-13 + 2^-13*abs(golden)` 的比例 ≥ 0.99，且最大有限绝对误差 ≤ `max(1e-2, 32*ULP(g_low))`。
- 性能：203 例逐例要求 GPU Kernel 中位耗时 / NPU Kernel 中位耗时 ≥ 0.3；单次调用汇总其全部求解 device kernel，再对不少于 30 次正式调用取中位数。
- Event：与 Kernel 同 stream 同步采集并报告，仅作参考，不替代 Kernel 验收要求。
- 内存：NPU 额外峰值 ≤ `max(16 MiB, 1.5 × 相同测量范围 GPU 额外峰值)`。

## 测试方案

保留固定 200、随机 800 和性能 203 三个官方集合，另增加 ATK contract 32 例补足专项，不用补充集替代正式精度集。

| 集合 | 内容 | 通过口径 |
|---|---|---|
| fixed 200 | 160 ordinary、32 special、8 invalid；含 ACC-001～003（`task_case_id` 标记，形状 257/8/272、4096/32/4096、63/17/80）；普通用例均匀/正态各 80 | CPU complex128 Golden、分量混合容差、残差与保护检查；invalid 单列，不计入普通精度通过率 |
| random 800 | 独立现场 seed，同一混合文件和分布规则；**同样内嵌 ACC-001～003** | 同 fixed；保存生成 manifest 和真实分布 |
| contract 32 | UB/GM 边界、非对齐 stride、重复调用、异步 stream、别名、空指针、溢出、dtype/device/shape、workspace、资源失败 | 非法与资源错误单列；正例仍比较 Golden |
| performance 203 | 相同物理输入、布局和 workspace；含 P-001～003 | Kernel 中位数比值 ≥0.3；均值和 Event 同时报告 |

采样分布必须逐例落盘：现有 `accuracy_fixed_200.json` 的 `case_parameters` 只含 `algo / batch_count / batch_stride / category / family / invalid / layout / m / task_case_id`，**没有分布字段**，也没有正态均值与标准差。固定集与随机集都须补齐分布类型（uniform/normal）、采样范围、正态均值与标准差，并在 manifest 中记录；补齐前不得声称满足任务书的分布与逐例记录要求。

精度比较器、contract 清单和性能采集需有 CPU 自验；CPU 自验只证明测试逻辑，不证明 NPU 算子通过。

## 性能与内存采集口径

- 每例预热 10 次、正式采样 50 次；正式配置不得少于 30 次，且每次采样的有效 Kernel 样本必须 >10。
- 数据生成、H2D/D2H、workspace 查询/分配、RHS reset 和同步准备均在计时范围外。
- 每次采样在 handle stream 上记录 start/end Event；单次调用的全部计算 Kernel 时长求和，device copy/memset 单列。
- 保存所有原始样本、有效样本数、算术均值、中位数、每次 Kernel 数和原始 trace；trace 缺 Kernel 时该例为未完成，不能用 Event 补齐。
- GPU/NPU 逐例核对 `test_cases/official_performance.json` 的 SHA256、seed、spec 和输入 SHA256，并单独记录 ATK JSON 文件的 SHA256。
- GPU 基线必须调用 `cusparseCgtsv2StridedBatch` 与 `cusparseCgtsv2StridedBatch_bufferSizeExt`，不得借用其他算法或批布局；报告须记录设备型号、驱动版本、实际 CUDA/cuSPARSE 版本、**内存分配器配置**、执行流和实际调用接口。
- GPU 与 NPU 使用相同自定义 Torch 封装、相同物理输入、相同布局、相同 workspace 配置和相同调用计时范围。
- 正式判定使用 Kernel 中位数比值；算术均值比值同时输出作为补充，Event 比值只作参考。
- 内存：记录输入准备完成时的 HBM 基线、运行总峰值、相对基线的额外峰值及分配来源；不能把不同时间点峰值直接相加。
- 内存统计范围包括框架内外的实际分配，覆盖库内部、底层运行库和框架分配器以外的分配；多个张量共用同一块内存时只计一次。
- 不得只凭框架内存分配器统计宣布通过；须结合 native 分配轨迹或等效证据。
- 大于 500 MiB 时优先按 workspace 公式举证，但仍需 native 分配记录和片上访问证据；证据不足时报告未完成。

## 兼容性分析

- 新类型和函数保持 C ABI 只增不改；不修改 S 版本约束和符号。
- 与 S 版本的校验规则差异见「与既有 S 版本的行为差异」，须在接口文档中声明。
- 仅提交 arch35 实现；950PR/950DT 构建均需验证，未实际运行的平台不得写“支持已验证”。

## 验证与交付计划

| 阶段 | 出口条件 |
|---|---|
| P0 环境 | 记录 950PR 芯片型号、驱动、固件、CANN、编译器、OS、Python、PyTorch、torch_npu、ATK 和 ops-sparse 代码提交号；从发布仓安装最新已发布 ATK wheel，用 `python -m pip show atk` 核对版本，并记录 wheel 文件名与发布标签 |
| P1 最小复数 Kernel | float2 读写、复乘、缩放复除和溢出专项通过 |
| P2 Host/ABI | 公共声明、导出、查询、错误码、stream 和构建 UT 通过 |
| P3 UB/GM 求解 | `I` 阈值两侧、非幂次、长系统与任意 stride 精度通过 |
| P4 ATK | fixed 200＋random 800＋contract 32 全量运行并保存原始报告 |
| P5 性能 | 203 例 GPU/NPU Kernel 中位数逐例 ≥0.3，均值、Event 和 trace 完整 |
| P6 内存 | 全规模峰值记录；大 I/O 路线的 L2/workspace/native 证据完整 |
| P7 交付 | UT/ST、README、**接口调用文档**、复现命令、原始日志、输入和文件 SHA256（含 ATK JSON）完整；未测项明确标注 |

## 风险与对策

| 风险 | 对策 |
|---|---|
| complex64 UB 估算超容量 | 不沿用 2048；以真实缓冲区清单确定编译期 `I`，查询与下发同源 |
| CR 最大误差超 FLOAT32 档 | 先分析误差分布；按迭代修正决策准则评估精度收益和性能代价 |
| 复除中间平方溢出 | 使用缩放复除并加入大/小有限值专项 |
| 非对齐 stride 越界或低效 | 对齐快速路径＋通用回退；guard 检查；将非对齐性能例纳入调优 |
| 每核复用导致批间串扰 | workspace 按 `blockIdx` 隔离；halo/staging 窗口每批显式初始化，不依赖上一批残留；多批与重复调用专项检查 |
| 大 m 单核需求超 L2 | `P > W` 统一返回 `NOT_SUPPORTED` 并如实标注，不伪称满足 workspace 路线 |
| 固定用例与生成器漂移 | 用同版 ATK 重新生成，核对 seed/spec/SHA256；禁止手改官方 JSON 冒充生成结果 |
| workspace 上限截断核数导致并行度不足 | m=65536 时 `coresW=22`，并行度显著低于 AIV 核数；须在 203 例上实测 `GPU/NPU` 比值，必要时降低 `I` 以压缩单核 `P`、换取更多核 |
| 用例缺分布字段导致分布要求无法举证 | 固定集与随机集补齐分布类型、采样范围、正态均值/标准差并写入 manifest；补齐前不声称满足分布要求 |
| 随机集漏嵌 ACC-001～003 | 生成流程显式注入三个代表场景并核对 `task_case_id`；固定集与随机集各验证一次 |
| invalid 用例混入精度集合影响通过率口径 | invalid 单列统计，不计入普通精度通过率；摘要分别给出普通/特殊/非法三类 |
| 复除 mask 选择被非活跃路径 Inf/NaN 污染 | 掩码直接由 `|c| >= |d|` 生成；最小 Kernel 覆盖两分支各自零分母用例并与标量参考比对 |
| 950DT 平台未覆盖 | 先确认 950DT 是否属于 arch35；未实际运行则标注未验证，不得由 950PR 结果推断 |
| 当前环境无 ATK/NPU | 仅完成 CPU 测试逻辑自验；真实设备结果全部保留为未验证 |
