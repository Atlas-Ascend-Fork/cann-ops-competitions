# 需求背景（required）

## 需求来源

本需求来源于昇腾 2026 年 12 月社区任务「aclSparseScatterReduce_amax 与 aclSparseScatterReduce_amin 算子开发（950）」。目标是在 **Ascend 950PR / 950DT（`arch35` / `DAV_3510`）**、兼容 CANN `9.2.0-beta.2`、PyTorch `2.10.0`、`torch_npu` `2.10.0.post6` 环境下，基于 `cann/ops-sparse` 开源仓（见 [ops-sparse](https://gitcode.com/cann/ops-sparse)），对标 PyTorch 原生 `torch.scatter_reduce` 的 `reduce="amax"` / `reduce="amin"`，交付两个真实导出的设备接口、Torch 函数式 / `out=` / 原地路径，以及浮点训练一阶反向，完成设计、开发与 950PR 正式验收后合入。

- **对标接口**：PyTorch 2.10 `torch.scatter_reduce` / `Tensor.scatter_reduce` / `Tensor.scatter_reduce_`；ATen `aten::scatter_reduce.two`、`aten::scatter_reduce.two_out`、`aten::scatter_reduce_.two`；一阶反向对齐 `scatter_reduce_backward`（冻结 [PyTorch v2.10.0](https://github.com/pytorch/pytorch/blob/v2.10.0/torch/csrc/autograd/FunctionsManual.cpp#L6754-L6772)）。
- **代码落位路径（计划）**：
  - C API 公共声明：`include/cann_ops_sparse.h`（新增 `aclSparseScatterReduce_amax` / `aclSparseScatterReduce_amin` 及统一 Tensor 描述类型约定）；
  - Host / Kernel：`sparse/scatter_reduce_amax/`、`sparse/scatter_reduce_amin/` 或共享 `sparse/scatter_reduce/{amax,amin}/arch35/`；
  - Torch 适配：ops-sparse / op-plugin 公共注册下的 `PrivateUse1` 后端，路由 `reduce="amax"|"amin"`；
  - 测试与验收：官方 ATK 固定 200 + 随机 800、203 条性能清单及配套 `task_submission/` 材料。

## 背景介绍

### aclSparseScatterReduce_amax / amin 算子实现优化

`scatter_reduce` 按 `index` 将 `src` 中的候选值归约写入 `self` 沿 `dim` 轴的目标位置。本任务仅交付极值归约：

- `reduce="amax"` → `aclSparseScatterReduce_amax`（分组最大值）
- `reduce="amin"` → `aclSparseScatterReduce_amin`（分组最小值）

典型场景包括图神经网络邻居极值聚合、点云体素 / 局部区域特征提取、分段数据上下界统计。相对已有 `aclsparseScatter`（稀疏向量 → 稠密向量的 **写入覆盖**，无归约），本算子需要：

1. **多源竞争同一目标槽**时正确执行 max/min，并处理 `include_self`；
2. **空分组**保留 `self` 初值；
3. **并列极值**的一阶反向按 PyTorch 2.10 计数 / 掩码规则均分梯度；
4. 覆盖函数式、`out=`、原地三类入口及合法非连续布局；
5. 前向与反向全程在 NPU 执行，禁止 CPU 计算回退。

性能上该算子属于 **不规则索引 + 归约写** 类：GPU 标杆 Kernel 中位耗时从数十 µs（邻居极值）到毫秒级（长尾重复索引）。NPU 设计须在 DAV_3510 上保证「GPU Kernel 中位 / NPU Kernel 中位 ≥ 0.3」，并控制额外 HBM 峰值与 workspace（≤ L2 112 MiB 路线可选）。

### 现有实现现状分析

当前 `cann/ops-sparse`：

1. **已有** `aclsparseScatter`（`sparse/scatter/arch35`）：SpVec → DnVec 覆盖写，SIMT + TilingData，Torch 侧适配 `aten::index_copy_`；**不含** Torch `scatter_reduce` 的 amax/amin 语义与反向。
2. **尚无** `aclSparseScatterReduce_amax` / `_amin` 公共导出、统一稠密多维 Tensor 描述（含 shape/stride）的极值归约实现，以及 `aten::scatter_reduce.*` 对 amax/amin 的 NPU 注册。
3. **可复用**：`aclsparseHandle_t` / stream、日志与 Host 校验骨架、`torch_extension` 异步生命周期、`build.sh --ops=... --soc=ascend950` 注册方式；极值比较 / 计数 / `gather` / `scatter_add` 等反向依赖优先复用或补齐 NPU 路径。

### 算子功能分析

对 `index` 的每个有效位置 `p`，输出位置 `q` 在 `dim` 轴坐标为 `index[p]`，其余轴与 `p` 相同。设 `S(q)` 为映射到 `q` 的源位置集合，`R` 为 max 或 min：

```text
S(q) 为空:
    output[q] = self[q]
S(q) 非空且 include_self = False:
    output[q] = R(src[p] for p in S(q))
S(q) 非空且 include_self = True:
    output[q] = R(self[q], src[p] for p in S(q))
```

- `self`、`index`、`src` 维数相同；对所有轴 `d`，`index.size(d) ≤ src.size(d)`，且对 `d ≠ dim` 有 `index.size(d) ≤ self.size(d)`；索引值域 `[0, self.size(dim))`。
- 支持合法正负轴、空索引、空分组、重复索引、长尾重复、合法非连续输入输出。
- 浮点合法输入在 `src.shape == index.shape` 时支持一阶反向：`grad_self`、`grad_src`；`index` 不求导。
- 并列极值冻结到 PyTorch `v2.10.0`：例如 `self=[2]`、`src=[2,2]`、`index=[0,0]`、`include_self=False`、上游梯度 1 → 期望 `grad_self=[0]`、`grad_src=[1/3,1/3]`（初值参与分母后清零）。

# 需求分析（required）

## 需求描述

交付两个真实导出的设备接口与完整 Torch 路径：

```text
aclSparseScatterReduce_amax(handle, self, dim, index, src, include_self, output)
aclSparseScatterReduce_amin(handle, self, dim, index, src, include_self, output)
```

```python
torch.scatter_reduce(input, dim, index, src, reduce="amax"|"amin", include_self=...)
input.scatter_reduce(...)
torch.scatter_reduce(..., out=out)
input.scatter_reduce_(...)
```

```text
aten::scatter_reduce.two(...)
aten::scatter_reduce.two_out(...)
aten::scatter_reduce_.two(...)
```

| 参数名 | 方向 | 描述 | 类型 / 约束 | 异常行为 |
| --- | --- | --- | --- | --- |
| `handle` | 输入 | device / stream 上下文 | ops-sparse handle | 无效返回明确状态 |
| `self` / `input` | 输入；原地时 I/O | 初值与空分组保留值 | 与 src/output 同 dtype/device；覆盖冻结支持表 | dtype/device/shape/布局错误按契约拒绝 |
| `dim` | 属性 | 归约轴 | int64；合法正负轴 | 非法轴拒绝 |
| `index` | 输入 | 目标轴坐标 | int64 必须；其他位宽按支持表 | 越界 / shape / device 错误拒绝 |
| `src` | 输入 | 候选极值 | 与 self 一致 | 不合法组合拒绝 |
| `reduce` | Torch 属性 | 映射到设备入口 | `"amax"` / `"amin"` | 非法值按框架拒绝 |
| `include_self` | 属性 | 命中位置是否纳入初值 | bool | 非法类型由框架拒绝 |
| `output` / `out` | 输出或合法原地 | 归约结果 | 与 self 同 shape/dtype | 容量、重叠、别名不合法拒绝 |
| `grad_output` | 反向输入 | 上游梯度 | 浮点梯度 dtype | shape/dtype/device 错误拒绝 |
| `grad_self` / `grad_src` | 反向输出 | 两输入梯度 | 对应输入浮点梯度 dtype | 缺失、回退或超差失败 |

## 需求拆解

1. **双入口设备 API**：`amax` / `amin` 各自真实导出，共享索引寻址、比较、掩码与梯度计数逻辑，Host 参数校验 / tiling / kernel / 构建 / 符号导出齐全。
2. **Torch 三入口**：函数式、`out=`、原地经 Dispatcher 到达对应后端；提交注册表、加载版本及 profiler 证据（前反向无 CPU 计算回退）。
3. **dtype 与布局**：主力验收 FP32 / BF16；验证 FP16 / FP64 / 有符号与无符号整数 / bool / complex 的原生支持情况表，保留不支持组合错误语义；覆盖标量、高维、非连续与空输出元数据。
4. **一阶反向**：复用 PyTorch Autograd 公式；NPU 上完成比较、计数、`scatter_add`、`gather`、除法与掩码；专项覆盖并列极值、`include_self=False` 排除初值、未命中位置。
5. **精度 / 性能 / 内存**：950PR 上 ATK 固定 200 + 随机 800；203 条性能（Kernel 中位 ≥ GPU×0.3）；额外峰值 ≤ `max(16 MiB, 1.5×GPU)` 或 workspace ≤ L2 112 MiB。
6. **工程合入**：实现合入 ops-sparse 对应目录；Torch 注册与公共框架对齐目标分支已有 scatter_reduce 合入方式。

# 详细设计（required）

## 算子分析

### 数学公式

记归一化轴 `dim' ∈ [0, rank)`，逻辑坐标映射：

\[
q = p\big|_{\mathrm{dim}' \leftarrow \mathrm{index}[p]}
\]

前向（`R ∈ \{ \max, \min \}`）：

\[
\mathrm{output}[q] =
\begin{cases}
\mathrm{self}[q], & S(q)=\emptyset \\
R\big(\{\mathrm{src}[p]:p\in S(q)\}\big), & S(q)\neq\emptyset,\ \neg\mathrm{include\_self} \\
R\big(\mathrm{self}[q]\ \cup\ \{\mathrm{src}[p]:p\in S(q)\}\big), & S(q)\neq\emptyset,\ \mathrm{include\_self}
\end{cases}
\]

一阶反向（有限浮点，对齐 PyTorch 2.10）：对取得极值的输入位置构造相等掩码并计数；梯度按计数均分到并列贡献者；当 `include_self=False` 且 `self[q]` 等于结果时，`self` 仍计入分母但其 `grad_self[q]=0`。NaN / Inf / 有符号零按冻结 CPU 版本可定义传播规则验收。

### 支持数据类型

| 类别 | 计划支持 / 验证范围 | 说明 |
| --- | --- | --- |
| 值类型 | FP32、BF16（验收主力）；验证 FP16、FP64、整数、bool、complex | 与冻结 PyTorch 支持表一致；不支持组合保留错误语义 |
| 索引类型 | int64 必须；其他原生合法位宽按支持表 | 值域 `[0, self.size(dim))` |
| 梯度类型 | 对应浮点梯度 dtype | 仅浮点合法输入在 `src.shape==index.shape` 时求导 |

### 支持形状

- 任意合法维数（含标量与 ≥3 维），维数上限与资源限制按框架规则验证。
- `index` 与 `src` 按原生规则处理 shape；允许 `index` 在末维等轴短于 `src`（非反向路径）。
- 合法 strided 非连续视图；空 `index` 仍校验 `self` / `out` 全部元数据。
- 代表场景：`src/index=[1024,32], self=[37,32], dim=0`；`[513,17]/[41,17]`；`[7,19,33]/[7,11,33], dim=1/-2`。

### 接口定义

设备侧使用统一 Tensor 描述（data、shape、stride、dtype、device、storage_offset），`output` 为调用方可写缓冲；原地模式合法别名关联到 `self`。每个设备入口固定一种归约，`reduce` 由 Torch 适配映射。

## 算子实现

### 实现方案

```text
+----------------------------------------------------------------------------------+
|              aclSparseScatterReduce_amax / amin 端到端架构（950 / arch35）          |
+----------------------------------------------------------------------------------+
  【Torch 适配层】
    aten::scatter_reduce.two / .two_out / _.two
      → reduce 字符串路由 → amax / amin 后端
      → 参数、别名、版本计数、当前 stream；out= 在需梯度时按框架拒绝
                                     |
                                     v
  【C API / Host（Validate + Launch）】
    handle / Tensor 元数据校验 → 规范化 dim → 形状与别名检查
      → 计算 TilingData / workspace → kernel_do 异步下发
                                     |
                                     v
  【Device Kernel（Ascend C，arch35）】
    路径 A：初始化 output←self（或合法别名原地）
    路径 B：按 index 竞争更新 max/min（含 include_self）
    反向：比较掩码 + 计数 + gather/scatter_add + 均分
+----------------------------------------------------------------------------------+
```

amax 与 amin **共享** Host 校验、索引线性化、tiling 与反向骨架，仅比较方向与哨兵初值不同（max 用最低可表示哨兵 / min 用最高可表示哨兵，或直接以 `self` 为初值按 `include_self` 分支）。

#### 3.2.1 host侧设计：

tiling策略：

Host 构造纯 POD `ScatterReduceTilingData`（随 `kernel_do` 按值 / const 引用传递，禁止 H2D malloc 传 tiling）：

| 字段（示意） | 含义 |
| --- | --- |
| `rank` / `dim` / `includeSelf` | 维数、归一化轴、是否纳入初值 |
| `selfSizes[]` / `selfStrides[]` | self/output 形状与步长 |
| `indexSizes[]` / `indexStrides[]` | index 形状与步长 |
| `srcSizes[]` / `srcStrides[]` | src 形状与步长 |
| `indexNumel` / `selfNumel` | 元素总数，用于均分与空路径 |
| `valueType` / `indexType` | dtype 编码 |
| `reduceMode` | 0=amax，1=amin（或分两个入口则省略） |
| `coreNum` / `tileIndexNum` / `ubBufSize` | 分核与 UB 切分 |
| `workspaceSize` | 比较掩码、计数、连续化临时等 |

任务均分：

1. **按 index 元素均分**（前向主路径）：`GetCoreNum()` 动态核数；`base = indexNumel / coreNum`，余数分给前 `rem` 核，保证小规模核收缩避免空转。
2. **按 self 切片均分**（初始化 / 未命中保留）：当需显式 `output = self` 拷贝或掩码清零时，按 `selfNumel` 均分向量拷贝。
3. **长尾重复索引**：Host 不读 Device 索引内容；Kernel 侧用原子比较交换或「先写私有缓冲再归约」处理冲突，避免 Host 预排序依赖。

批量搬运：

1. 连续布局优先 `DataCopy` / `DataCopyPad` 大块搬入 UB；非连续按 stride 组装或先连续化到 workspace（计入计时与内存）。
2. 索引与值成对搬入，保证 `index`/`src` 对齐消费。
3. UB 按 double buffer（`BUFFER_NUM=2`）隐藏 MTE2 与 V 流水间隙。

##### 1. 分核策略：

- **满核优先**：`coreNum = min(availableAiv, ceil(indexNumel / minElemsPerCore))`。
- **空 index**：不启动归约核，仅保证 output 元数据与 `output←self`（若非别名）后返回。
- **禁止**在无数据依赖时滥用 `SyncAll()`；仅多阶段（如「初始化 → 散射归约 → 反向计数」）在阶段边界同步。

##### 2. 数据分块和内存优化策略：

- 单核 UB 预算（arch35 约 248 KiB 量级，按平台查询为准）：为 index tile、src tile、self 片段、临时比较缓冲预留；BF16/FP16 可升精到 FP32 比较再写回。
- Workspace 可选用途：非连续 gather 缓冲、并列计数缓冲、反向掩码；**最大验收规模 workspace ≤ 112 MiB（L2）** 作为可选达标路线。
- 别名：合法原地时 `output` 与 `self` 同存储，跳过初始化拷贝；非法重叠按契约拒绝。

##### 3. tilingkey规划策略：

| tilingKey / 分支 | 条件 | Kernel 行为 |
| --- | --- | --- |
| `CONTIG_AMAX` / `CONTIG_AMIN` | self/index/src 关键 dim 相关轴连续 | 紧凑地址计算 + 向量比较 |
| `STRIDED_*` | 存在非单位 stride | 通用线性化寻址 |
| `INCLUDE_SELF_0/1` | `include_self` | 初值是否参与首轮比较 |
| `DTYPE_*` | FP32/BF16/FP16/… | 比较与写回路径 |
| `EMPTY_INDEX` | `indexNumel==0` | 短路 |

也可采用「独立入口 amax/amin + TilingData 字段」弱化 key 组合爆炸，与现有 `aclsparseScatter`「无 tilingKey、字段分发」风格对齐。

数据检测（Host）：

1. `handle` / stream 有效；指针与 Tensor 描述非空（空 index 允许空 data 指针）。
2. dtype/device 一致；dim 规范化；shape 约束；索引位宽白名单。
3. `out=` / 原地别名、重叠、resize/stride 契约。
4. 不支持组合返回 `NOT_SUPPORTED` / 与 Torch 一致的异常。

#### 3.2.2 kernel侧设计：

进行 Init 与 Process；Process 含 CopyIn → Compute → CopyOut。

1. **Init**：绑定 GM 指针与 TilingData；计算本核 index 区间。
2. **CopyIn**：搬入本 tile 的 `index`、`src`，必要时搬入对应 `self`/`output` 片段。
3. **Compute（前向）**：
   - 对每个 `p`：由多维坐标与 stride 计算 `src` 地址与 `output` 目标地址；
   - `include_self==false` 时，首个写入者用 `src` 覆盖，后续做 max/min；或使用原子 CAS / 两遍（先置哨兵再归约）保证确定性与 NaN 传播；
   - NaN：按冻结规则「NaN 内部编码不比较」，传播位置与 Inf 符号专项检查。
4. **CopyOut**：写回 output tile；连续化路径写回 workspace 后再 scatter。
5. **反向 Kernel（可拆多核函数）**：
   - 重算或读取保存的前向极值；
   - 构造 `src`/`self` 与结果相等的掩码；
   - `count = scatter_add(ones)`（含被排除 self 的分母规则）；
   - `grad_src = gather(grad_output / count) * mask`；
   - `grad_self` 按 include_self 与并列规则赋值，未命中为 0。

Ascend C 流程示意：

```mermaid
flowchart TD
    A[Host Validate + Tiling] --> B{indexNumel == 0?}
    B -->|是| C[output 保留 self 元数据/内容]
    B -->|否| D[Init: 绑定 GM / 本核区间]
    D --> E[CopyIn: index/src/self tile]
    E --> F[Compute: 按 dim 散射 max/min]
    F --> G[CopyOut: 写 output]
    G --> H{需要反向?}
    H -->|是| I[掩码 + 计数 + gather/scatter_add]
    H -->|否| J[异步返回]
    I --> J
```

编程模型选择：优先 **SIMD / RegBase** 做连续片内比较与归约；不规则散射与冲突更新评估 **SIMT**（`__simt_vf__`）或原子比较。与任务书「优先 SIMD，确有必要时才 SIMT」一致。

## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | :---: |
| Ascend 950PR / 950DT（`arch35` / `DAV_3510`） | √ |
| Atlas A2/A3 | 本任务不交付（仅 950） |

验收报告须记录实际型号，并附 `ACL_DEV_ATTR_L2_CACHE_SIZE` 原始字节（标称 112 MiB = 117,440,512）。

## 算子约束限制

1. 正式接口名固定为 `aclSparseScatterReduce_amax`、`aclSparseScatterReduce_amin`，大小写与导出一致。
2. 输入输出 dtype、device 一致；非法 dtype/shape/求导组合按原生契约拒绝。
3. 索引必须落在 `[0, self.size(dim))`；越界拒绝或按框架确定性模式处理并留证据。
4. 原地与 `out=` 遵循 PyTorch 别名、重叠、叶子 Tensor 与版本计数限制；需梯度时 `out=` 按框架报错。
5. 前反向均在 NPU 执行；profiler 须覆盖反向依赖算子。
6. 确定性算法开启时遵循冻结版本契约（可重复或明确拒绝）。
7. Workspace 若走 L2 路线，不得超过设备查询 L2 容量。

# 可维可测分析

## 精度标准/性能标准

### 精度验收标准

| 输出 dtype | 混合容差 | 元素匹配率 | 最大有限绝对误差 |
| --- | --- | --- | --- |
| float16（若支持） | `atol=rtol=2^-10` | ≥0.99 | `≤max(1e-1, 32*ULP(g_low))` |
| float32 | `atol=rtol=2^-13` | ≥0.99 | `≤max(1e-2, 32*ULP(g_low))` |
| bfloat16 | `atol=rtol=2^-7` | ≥0.99 | `≤max(1e-1, 32*ULP(g_low))` |
| float64（若支持） | `atol=rtol=2^-24` | ≥0.99 | `≤max(1e-10, 32*ULP(g_low))` |

依据：[混合容差标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)。

- 原生与 Torch 各 **固定 200 + 随机 800**（ATK）；整数/bool 完全一致；特殊值分类与符号单列。
- 代表场景 ACC-001/002/003 覆盖邻居极值、并列反向、高维非连续与 NaN/Inf/±0。
- 并列回归：`self=[2], src=[2,2], index=[0,0], include_self=False` → `grad_self=[0], grad_src=[1/3,1/3]`。

### 性能验收标准

- 冻结 203 条于 `test_cases/official_performance.json`；逐例前向与合法反向：`GPU_kernel_median / NPU_kernel_median ≥ 0.3`。
- 预热 ≥10，正式采样 ≥30，取中位数；恢复 self、数据生成、校验在计时外。
- 代表：P-001 邻居极值 FP32；P-002 长尾 amin BF16 原地；P-003 高维非幂 out 前向。

### 内存验收标准

- 额外峰值 ≤ `max(16 MiB, 1.5 × GPU 对照额外峰值)`；或 workspace ≤ 112 MiB L2。
- 大张量（>500 MiB 物理存储）满足峰值 ≤ GPU×1.5 或 workspace 路线之一。

## 兼容性分析

1. 与现有 `aclsparseScatter` 目录 / 符号隔离，不改变 SpVec 覆盖写语义。
2. Torch 注册复用目标分支已落地的 scatter_reduce 公共框架；本任务只挂 `amax`/`amin` 分支。
3. 公共 ABI、错误码、stream 约定与 ops-sparse 一致；验收工程可独立加载运行。
4. 兼容回归绑定 CANN `9.2.0-beta.2`、PyTorch / torch_npu `2.10.0` 版本组合。

## 测试与验收方案

| 项 | 内容 |
| --- | --- |
| 功能 / 精度 | ATK `atk case` / `atk task`；独立 CPU Golden；原生 + Torch 双套件 |
| 反向 | `torch.autograd.grad`；仅 self / 仅 src / 同时；profiler 证 NPU |
| 性能 | 203 条 + GPU CSV 对照；Kernel / Event 分列 |
| 内存 | baseline / peak / extra；分配追踪或 workspace 公式 |
| 交付件 | `task_submission/` 下自验证说明、精度/性能/内存 xlsx+log |
