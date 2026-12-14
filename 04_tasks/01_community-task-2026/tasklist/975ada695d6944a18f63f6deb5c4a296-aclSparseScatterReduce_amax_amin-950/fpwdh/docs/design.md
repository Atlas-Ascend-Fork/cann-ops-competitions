# 需求背景（required）

## 需求来源

本设计文档对应 2026 年 12 月 CANN 社区任务「aclSparseScatterReduce_amax 与 aclSparseScatterReduce_amin 算子开发（950）」。

- 任务中心：<https://www.hiascend.com/activities/task-center/details/975ada695d6944a18f63f6deb5c4a296>
- 任务书：`aclSparseScatterReduce_amax_amin_950_task_doc.md`（随任务下发）
- 设备实现与测试合入仓：`cann/ops-sparse`，<https://gitcode.com/cann/ops-sparse>
- Torch 适配合入仓：`Ascend/op-plugin`，<https://gitcode.com/Ascend/op-plugin>
- 硬件：昇腾 950PR / 950DT；功能、性能、精度、内存均在 950PR 正式验收
- 软件基线：CANN `9.2.0-beta.2`、PyTorch `2.10.0`、torch_npu `2.10.0.post6`，正式实现绑定交付版本重新验证
- 验收工具：官方 ATK，<https://gitcode.com/AscendTest/ATK>

## 背景介绍

### 算子来源与对标接口

本任务在 950 平台使用 C++、Ascend C 与 ops-sparse 工程对标 PyTorch 原生 `torch.scatter_reduce`，实现 `reduce="amax"` 与 `reduce="amin"` 两条归约分支，并适配函数式、`out=` 与原地 `scatter_reduce_` 三类入口以及浮点输入的一阶反向。

```python
torch.scatter_reduce(input, dim, index, src, reduce="amax", include_self=include_self)
input.scatter_reduce(dim, index, src, reduce="amin", include_self=include_self)
torch.scatter_reduce(input, dim, index, src, reduce=reduce,
                     include_self=include_self, out=out)
input.scatter_reduce_(dim, index, src, reduce=reduce, include_self=include_self)
```

```text
aten::scatter_reduce.two(Tensor self, int dim, Tensor index, Tensor src,
    str reduce, *, bool include_self=True) -> Tensor
aten::scatter_reduce.two_out(Tensor self, int dim, Tensor index, Tensor src,
    str reduce, *, bool include_self=True, Tensor(a!) out) -> Tensor(a!)
aten::scatter_reduce_.two(Tensor(a!) self, int dim, Tensor index, Tensor src,
    str reduce, *, bool include_self=True) -> Tensor(a!)
```

PyTorch 侧接口与约束以固定版本 `v2.10.0` 为准；一阶反向复用框架 `scatter_reduce_backward` 的计数、比较、`gather` 与掩码依赖（参考任务书给定的 `torch/csrc/autograd/FunctionsManual.cpp` L6754–L6772）。

### 算子现状分析

| 组件 | 现状 | 本任务需要补齐的能力 |
| --- | --- | --- |
| `cann/ops-sparse` | `sparse/` 下已有 `coo2csr`、`csr2coo`、`csr2gebsr`、`gebsr2gebsc`、`nnz`、`scatter` 等格式转换/稀疏算子；尚无 `scatter_reduce` 设备接口，`include/cann_ops_sparse.h` 中无 `aclSparseScatterReduce_*` 声明 | 新增 `aclSparseScatterReduce_amax`、`aclSparseScatterReduce_amin` 两个真实导出符号，统一张量描述、workspace 查询、状态码与当前流约定；Ascend C 前向与必要的反向依赖实现；UT/ST、ATK 验收工程与文档 |
| `Ascend/op-plugin` | 已有 `ScatterReduceKernelNpuOpApi.cpp` 适配文件（任务书参考链接），`scatter_reduce` 的其它 reduce 分支已有既有实现路径 | 注册 `amax`/`amin` 路由到本任务设备接口，打通 `aten::scatter_reduce.two`、`aten::scatter_reduce.two_out`、`aten::scatter_reduce_.two`，保证 Dispatcher 可达且无 CPU 计算回退 |
| PyTorch 2.10.0 | `scatter_reduce` 的 CPU/CUDA 语义、dtype 支持情况表、确定性模式与 autograd 注册均已冻结 | 逐模式补齐 NPU 合法组合；对原生拒绝的组合保留对应错误语义 |

### 算子功能分析

对 `index` 的每个有效位置 `p`，输出位置 `q` 满足：除 `dim` 轴外坐标与 `p` 相同，`dim` 轴坐标为 `index[p]`。设 `S(q)` 为映射到 `q` 的源位置集合，`R` 为最大值或最小值归约：

```text
S(q) 为空:
    output[q] = self[q]
S(q) 非空且 include_self = False:
    output[q] = R(src[p] for p in S(q))
S(q) 非空且 include_self = True:
    output[q] = R(self[q], src[p] for p in S(q))
```

输入约束（固定 PyTorch v2.10.0 公开接口契约）：

| 参数 | 含义 | 数据类型 | 约束 |
| --- | --- | --- | --- |
| `self` / `input` | 初值与空分组保留值；原地入口为输入输出 | FP32、BF16 必验；其余 dtype 按冻结支持情况表逐项确认 | strided ND，支持合法非连续视图；原地入口合法别名 `output == self` |
| `dim` | 归约轴 | int64 属性 | 合法正负轴；零维按冻结规则处理 |
| `index` | 每个源元素的目标轴坐标 | int64 必须；其它合法位宽按支持情况表 | 与 `self` 同维；`index.size(d) <= src.size(d)`，`d != dim` 时 `index.size(d) <= self.size(d)`；取值 `[0, self.size(dim))` |
| `src` | 候选极值 | 与 `self` 一致 | strided ND，覆盖 `index` 有效区域；支持合法非连续视图 |
| `reduce` | 归约模式 | str 属性 | 仅 `"amax"`、`"amin"`；由 Torch 适配映射到两个设备入口 |
| `include_self` | 命中位置是否纳入初值 | bool | `True` / `False` 均必须支持 |
| `output` / `out` | 独立输出或合法原地输出 | 与 `self` 一致 | shape 为 `self.shape`；容量/重叠/别名按框架契约 |
| `grad_output` | 反向输入 | 对应浮点梯度 dtype | shape 为 `self.shape` |
| `grad_self`、`grad_src` | 反向独立输出 | 对应输入的浮点梯度 dtype | 分别对应 `self.shape`、`src.shape`；冻结一阶反向公式 |

本任务重点覆盖：空索引、空分组、重复索引、少数分组收到大量重复索引、非连续输入输出、正负轴、三维及更高维、`include_self` 两种取值、三类入口以及合法一阶反向。

# 需求分析（required）

## 需求描述

在 `cann/ops-sparse` 新增 `aclSparseScatterReduce_amax` / `aclSparseScatterReduce_amin` 两个真实导出的设备接口，完成按索引分组的最大值/最小值归约；在 `Ascend/op-plugin` 完成 `reduce="amax"/"amin"` 的 ATen NPU 后端注册，覆盖函数式、`out=`、原地三类入口；浮点合法输入支持 `src.shape == index.shape` 的一阶反向 `grad_self`、`grad_src`，并保证前反向相关计算全部在 NPU 执行。

## 需求拆解

1. **公共 ABI 与设备接口**：统一定义张量描述符（data/shape/stride/dtype/device/storage offset）、handle/stream、workspace 查询、状态码与导出符号；两个归约入口名称、大小写与后缀固定为 `aclSparseScatterReduce_amax`、`aclSparseScatterReduce_amin`。
2. **Ascend C 前向实现**：索引映射、分组、极值比较、`include_self`、空分组保留、重复索引与长尾分组、非连续布局、`out=`/原地别名；NaN/Inf/有符号零按冻结规则处理并可核验。
3. **Torch 适配**：`PrivateUse1` 注册三条 ATen 入口；`reduce` 字符串路由；`out` 的 resize/dtype/device/stride/别名契约；原地入口的版本计数、叶子张量与保存张量限制；确定性模式遵循冻结契约。
4. **一阶反向**：复用 PyTorch Autograd 的 `scatter_reduce_backward`，补齐 NPU 依赖（比较、计数、`scatter_add`、`gather`、除法、掩码）；并列极值梯度分配与任务书冻结示例一致（`grad_self=[0]`、`grad_src=[1/3, 1/3]`）；必要时提供专用反向内核。
5. **精度/性能/内存**：ATK 固定 200 + 随机 800 用例；203 条冻结性能用例逐例满足 `GPU Kernel 中位 / NPU Kernel 中位 >= 0.3`；额外 HBM 峰值 `<= max(16 MiB, 1.5 × GPU 对照)`，超过 500 MiB 的 I/O 按任务书两条路线之一举证。
6. **交付与合入**：ops-sparse 设备实现/UT/文档，op-plugin 注册与测试；`task_submission/1~4` 自验材料；PR 按社区任务流程合入。

### 外部接口设计与调用方式

设备接口与 ATen 三入口见“详细设计-接口设计”。调用方式为：公共 C 接口直调（ops-sparse）+ PyTorch Dispatcher（op-plugin，PrivateUse1）；`reduce` 字符串映射到 amax/amin 设备入口。

### 内部接口模块

Host 校验/维度规范化/tiling/workspace、Device kernel、Torch 适配层、Autograd 反向四个模块；模块间以统一张量描述符、handle/stream 与状态码交互，不共享隐式全局状态。

### 算子模型设计（Ascend C 算子原型）

本任务为 ops-sparse 公共 C ABI 算子，不注册 Ascend C 自定义算子原型与算子信息库；算子原型即 `aclSparseScatterReduce_amax/_amin` 的 C 声明及三条 ATen schema，参数与标杆 PyTorch 接口逐项对齐（`handle/self/dim/index/src/include_self/output`）。


# 详细设计（required）

## 算子分析

### 数学公式

设非归约轴坐标组合为切片 `s`，切片内 `self_s[r]`（`r ∈ [0, M)`，`M = self.size(dim)`）、`src_s[k]`、`idx_s[k]`（`k ∈ [0, K)`，`K = src.size(dim)`），则：

$$
\text{out}_s[r] =
\begin{cases}
\text{self}_s[r], & S_s(r) = \varnothing \\
\max\left(\{\text{src}_s[k] \mid \text{idx}_s[k]=r\}\right), & S_s(r) \ne \varnothing,\ \text{include\_self}=\text{False} \\
\max\left(\{\text{self}_s[r]\} \cup \{\text{src}_s[k] \mid \text{idx}_s[k]=r\}\right), & S_s(r) \ne \varnothing,\ \text{include\_self}=\text{True}
\end{cases}
$$

`amin` 将 `max` 替换为 `min`。`include_self` 只影响“命中位置”是否把初值纳入比较；空分组始终保留 `self`。

一阶反向（有限值，按 PyTorch `v2.10.0` 语义）：

$$
c_s(r) = \sum_{k:\ \text{idx}_s[k]=r} \left[\text{src}_s[k] = \text{out}_s[r]\right] + \left[\text{self}_s[r] = \text{out}_s[r]\right]
$$

$$
\text{grad\_src}_s[k] =
\begin{cases}
\dfrac{\text{grad\_out}_s[\text{idx}_s[k]]}{c_s(\text{idx}_s[k])}, & \text{src}_s[k] = \text{out}_s[\text{idx}_s[k]] \\
0, & \text{otherwise}
\end{cases}
$$

$$
\text{grad\_self}_s[r] =
\begin{cases}
\text{grad\_out}_s[r], & S_s(r) = \varnothing \\
\dfrac{\text{grad\_out}_s[r]}{c_s(r)}, & S_s(r) \ne \varnothing,\ \text{include\_self}=\text{True},\ \text{self}_s[r]=\text{out}_s[r] \\
0, & \text{otherwise}
\end{cases}
$$

说明：并列计数 `c_s(r)` 包含与结果相等的 `self`，即使 `include_self=False`；该部分梯度随后按“`include_self=False` 时命中位置 `grad_self=0`”清零。任务书冻结示例 `self=[2]`、`src=[2,2]`、`index=[0,0]`、`include_self=False`、上游梯度 1，对应 `grad_self=[0]`、`grad_src=[1/3,1/3]`，本设计严格对齐。

### 支持数据类型

| 类别 | 类型 | 交付要求 |
| --- | --- | --- |
| 必验浮点 | `float32`、`bfloat16` | 前向与一阶反向均验收；BF16 以 FP32 升精度 Golden 与累加口径核对 |
| 需核验原生支持情况 | `float16`、`float64`、有符号/无符号整数、`bool`、`complex` | 逐项对照 PyTorch v2.10.0 CPU 支持情况表：合法组合纳入支持范围；不支持组合保留原生错误语义，不得静默转换 |
| 索引 | `int64` 必须；其它原生合法位宽按支持情况表 | 越界、非法 dtype/device 明确拒绝 |

`amax/amin` 返回被选中的输入值本身，不做数值累加，因此 BF16/FP16 输出不存在中间累加误差；实现上统一以“选值 + 位保真回写”为准。

### 支持形状与布局

- 任意合法维数（含零维标量边界，按冻结规则），覆盖三维及更高维；`dim` 支持合法正负轴。
- `index.size(d) <= src.size(d)`，且 `d != dim` 时 `index.size(d) <= self.size(d)`；`index` 取值 `[0, self.size(dim))`。
- `self`、`src`、`output` 支持 strided ND 与合法非连续视图；`out=` 支持合法非连续输出与按框架规则的 resize。
- 空索引：输出与 `self` 相等；空分组：保留 `self`；重复索引：全部参与归约与并列计数。
- 设备实现的维数上限与资源限制按框架接口规则验证，超限明确拒绝。

## 接口设计

### 设备接口（C ABI）

新增公共头声明（`include/cann_ops_sparse.h`），并纳入导出清单：

```cpp
typedef struct aclsparseScatterReduceTensorDesc {
    const void* data;        // 设备地址（output 时为可写地址）
    int64_t     ndim;        // 维数
    const int64_t* shape;    // 长度 ndim
    const int64_t* stride;   // 元素为单位，长度 ndim
    int64_t     storageOffset;
    aclDataType dtype;
    int32_t     deviceId;
} aclsparseScatterReduceTensorDesc;

aclsparseStatus_t aclSparseScatterReduce_amaxGetWorkspaceSize(
    aclsparseHandle_t handle,
    const aclsparseScatterReduceTensorDesc* self,
    int64_t dim,
    const aclsparseScatterReduceTensorDesc* index,
    const aclsparseScatterReduceTensorDesc* src,
    bool includeSelf,
    aclsparseScatterReduceTensorDesc* output,
    size_t* workspaceSizeInBytes);

aclsparseStatus_t aclSparseScatterReduce_amax(
    aclsparseHandle_t handle,
    const aclsparseScatterReduceTensorDesc* self,
    int64_t dim,
    const aclsparseScatterReduceTensorDesc* index,
    const aclsparseScatterReduceTensorDesc* src,
    bool includeSelf,
    aclsparseScatterReduceTensorDesc* output,
    void* workspace,
    size_t workspaceSizeInBytes);

/* aclSparseScatterReduce_amin 与 amax 参数序列完全一致 */
```

约定：

- `handle` 绑定设备与 stream；所有 kernel 入队到该 stream，不内部固定默认流。
- `output` 由调用方提供；原地模式下 `output` 与 `self` 是同一存储的合法别名（data 相同、shape/stride 一致）。
- 返回 `aclsparseStatus_t`：非法参数、越界索引、dtype/shape/device 不匹配、workspace 不足、资源不足分别返回明确状态码。
- 两个符号通过 `ops_sparse` 导出表真实导出；头文件、导出清单、调用示例随 PR 提交。

### Torch / ATen 接口

Torch schema 与固定 PyTorch 版本保持一致（`aten::scatter_reduce.two` / `.two_out` / `scatter_reduce_.two`），`reduce` 字符串 `"amax"` / `"amin"` 在 op-plugin 中映射到对应设备入口。`torch.scatter_reduce`、`Tensor.scatter_reduce`、`Tensor.scatter_reduce_` 均通过 Dispatcher 到达本任务注册的 NPU 分支。

## 算子实现

### 总体架构

```mermaid
flowchart LR
    A[torch.scatter_reduce / Tensor 方法 / 原地] --> B[ATen Dispatcher（PrivateUse1）]
    B --> C[op-plugin ScatterReduce NPU 适配层]
    C -->|reduce=amax| D[aclSparseScatterReduce_amax]
    C -->|reduce=amin| E[aclSparseScatterReduce_amin]
    D --> F[Host 校验 / 维度规范化 / tiling / workspace]
    E --> F
    F --> G[Ascend C Kernel：分组 + 段内极值]
    G --> H[输出回写 / 原地保护]
    C --> I[Autograd：scatter_reduce_backward]
    I --> J[NPU gather/eq/scatter_add/div/mask，缺失时专用反向内核]
```

### Host 侧设计

1. **参数校验**：
   - `handle`、描述符、data 指针非空；dtype/device 一致；`self`、`src`、`output` dtype 相同且属于冻结支持表。
   - `dim` 规范化到 `[0, ndim)`；校验 `index` 位宽、shape 约束、索引值域（必要时启动设备侧校验 kernel，错误状态回读按契约返回）。
   - 校验输出容量、负 stride/零 stride 视图、`out=` 的非连续输出与不允许的输入输出别名；原地模式只允许 `output == self` 的合法别名。
   - `out=` 在启用梯度记录且输入需要梯度时按 PyTorch 报错契约拒绝（由 Autograd/框架层抛出）。
2. **维度规范化**：将 `dim` 移到最内层逻辑轴：非归约轴展平为切片索引 `sliceId`，归约轴长度分别为 `M`、`K`。对非连续输入，依据 stride 生成逐切片基址表（必要时在设备侧连续化）；逐元素索引路径与 PyTorch 一致，按各轴坐标独立寻址。
3. **分核与 tiling**：
   - 以“切片 × 归约轴分块”为工作单元：优先按切片分核（切片数 `>= AIV` 时满核），切片数不足时对单切片内 `K` 做分段，段内结果通过二级归约合并。
   - 对每个切片，按 `M` 与 `K` 选择两条路径：
     - **分组路径（默认，确定性）**：直方图计数 + 前缀和 + 桶内稳定分组，按 `r` 生成连续段后归约；总工作量 `O(M + K)`，缓冲按桶容量有界（见 workspace 规划），极端长尾通过多趟归并完成。
     - **原子路径（仅 sum/mean 等可交换累加，按阈值启用）**：直接按 `index` 原子更新目标槽位；本任务 amax/amin 为保证并列/±0/NaN 语义一致与确定性，默认不走原子路径。
   - 长尾分组：当单组长度超过 UB 阈值时，组内分块两阶段归约（块内极值 + 块间极值），避免单核串行拖尾；组内极值比较采用 32-lane warp 协作，尾组用掩码收敛。
   - 空分组、空索引走快速路径：输出直接由 `self` 连续拷贝（或原地 no-op），不启动分组流程。
   - **tilingKey 规划**：按 dtype、路径（分组/原子/快速）、include_self、入口（函数式/out/原地）组合生成 tilingKey，kernel 侧按模板实例分派，避免运行时分支。
4. **workspace 规划（有界分块）**：不分配 O(K) 的全局分组缓冲，采用“桶计数 + 每核容量块 + 归并 scratch”的有界方案：
   - 计数区 `align(4 × min(M, 2^16))`（按高 16 位桶计数，必要时二级桶）；
   - 每核容量块 `AIV × 128 KiB（按实际核数调整，总额 ≤ 12 MiB）`（可按 UB 调整），用于暂存桶内 `(slot, value, srcPos)`；
   - 归并/状态 scratch ≤ 1 MiB。
   默认上界 ≤ 16 MiB（AIV 核数按实际平台查询），满足任务书“额外峰值 ≤ max(16 MiB, 1.5 × GPU 对照)”的门槛；对极端长尾分组按桶容量多趟扫描（趟数 = ceil(桶内元素数 / 容量)），每趟做部分极值并在输出上合并，保证峰值不随 K 线性增长。若实测 GPU 对照额外峰值更高，则按 1.5× 对照的较宽门槛验收；不依赖 112 MiB L2 作为豁免。
5. **异步与生命周期**：所有临时缓冲经 workspace 或框架 allocator 管理，生命周期覆盖 kernel 执行；非默认 stream、跨流事件与并发隔离在 UT/ST 中验证。

### Kernel 侧设计

单个 Ascend C kernel 完成“初始化 → 分组 → 极值归约 → 回写”，按 tiling key 区分路径：

1. **初始化**：将 `self` 切片按逻辑坐标写入输出缓冲（处理非连续 stride）；`include_self=False` 时仍需保留空分组值，但命中位置在归约后覆盖。
2. **分组构建**（分组路径）：
   - 阶段 A：对每个 `k` 读取 `idx_s[k]`，在共享/私有直方图中累加计数；私有直方图按 warp/核归并，降低跨核原子冲突。
   - 阶段 B：对 `M` 个计数做块内前缀和，得到每组的写偏移；空组偏移相等。
   - 阶段 C：稳定计数排序，将 `(src 值, 源位置 k)` 写入分组缓冲，保持同组内源位置升序，便于并列计数与确定性复现。
3. **段内极值**：
   - 每组从分组缓冲读取值序列，32-lane warp 以树形比较归约；组长度 `< 32` 时以掩码 + shuffle 收敛，避免分支发散。
   - `include_self=True` 时将 `self_s[r]` 作为首个比较项参与；`include_self=False` 时只比较源值。
   - 比较器对 NaN/Inf/±0 采用统一规则：NaN 按冻结 PyTorch CPU 语义处理（不依赖 NaN 内部编码），Inf 按数值比较，`+0/-0` 采用与 CPU Golden 对齐的比较规则；若 CPU 在 ±0 上存在允许结果集合，按任务书要求在报告中列明所选规则并在 ACC-003 中以允许集合核验。
   - 长组按 UB 容量分块，块内归约结果暂存，块间再做一次极值归约；块间比较保持结合律，结果与串行一致（除 ±0/NaN 允许集合外）。
4. **回写与原地保护**：结果按输出 stride 写回；原地模式下先完成 `self` 读取（初始化阶段已写入输出即为自身），分组路径不依赖后续 `self` 值，因此无需额外整张量备份；若走原子路径则先备份命中位置初值，避免读写竞争。
5. **dtype 处理**：BF16/FP16 读取后转为 FP32 比较仅用于“选择”，最终回写原始输入值（位保真）；不引入额外舍入。整数/bool 按原生比较语义实现。

### 反向设计

优先复用 PyTorch Autograd 的 `scatter_reduce_backward` 计算图，并保证以下依赖在 NPU 执行：

| 依赖 | 用途 | 设备实现策略 |
| --- | --- | --- |
| `gather`（沿 `dim`） | 取每个源位置对应的输出值 | 复用 op-plugin/ATen NPU 实现；缺失则新增 `scatter_reduce` 专用 gather kernel |
| `eq` | 源值/初值与极值相等判定 | NPU 逐元素比较 |
| `scatter_add` | 每组并列计数 | 复用 NPU `scatter_add`；若形状/索引模式不适用，用分组直方图 kernel 计数 |
| `div` / `where` / 掩码 | 梯度分配与清零 | NPU 逐元素实现 |
| `index` 不求导 | 整数索引 | 框架保证 |

反向语义按上节公式；`src.shape == index.shape` 范围内验收，`out=` 仅前向（启用梯度记录且输入需要梯度时按框架报错）。若 profiler 发现任一依赖回退 CPU，则在 ops-sparse 增加专用反向 kernel `scatter_reduce_backward_amax_amin`，输入 `grad_output`、`self`、`index`、`src`、`include_self`，一次 kernel 输出 `grad_self`、`grad_src`，并以同一 Golden 复核。

### Torch 适配层设计

- 在 op-plugin 的 `ScatterReduceKernelNpuOpApi` 中新增 `amax`/`amin` 分支：校验 `reduce` 字符串，调用对应设备接口；`out` 分支负责 resize、dtype/device/stride 检查与别名校验；原地分支更新并返回原 `self`，依赖 `ADInplaceOrView` 维护版本计数。
- 默认入口可由结构化注册转到 `out` 入口，二者均需 Dispatcher 可达；提交 Dispatcher 表与 profiler 证据。
- 确定性：分组路径本身无浮点原子累加，天然可复现；开启 `torch.use_deterministic_algorithms(True)` 时按冻结契约直接使用确定性路径，不抛错、不降级。原地入口在确定性模式下同样复用该路径。
- 设备/流：使用调用线程当前设备与当前流；临时张量通过框架 allocator 申请并记录跨流事件。

### 与标杆实现的对比

| 维度 | PyTorch 2.10 CUDA 参考 | 本设计 | 差异与原因 |
| --- | --- | --- | --- |
| 前向归约 | 逐元素 scatter + 设备原子/比较更新 | 直方图分组 + 稳定排序 + 段内 warp 极值 | 分组路径可保证确定性、统一 ±0/NaN 比较语义并均衡长尾分组；极值不使用浮点原子 |
| 反向 | `scatter_reduce_backward`：gather/eq/scatter_add/div/掩码 | 复用同一公式，依赖算子落地 NPU；缺失时专用反向 kernel | 保证与固定版本梯度分配一致（含并列计数包含 self 的边界） |
| 索引/布局 | 逐元素按 stride 寻址 | 相同语义；额外生成切片基址/分组缓冲 | 支持合法非连续视图与非默认流 |
| 能力边界 | 覆盖 sum/mean/prod/amax/amin 等 | 本任务仅 amax/amin；其余模式由兄弟任务交付 | 按任务书范围拆分，避免重复实现 |

参考源码：PyTorch `v2.10.0` 的 `aten/src/ATen/native/native_functions.yaml`（三入口 schema）、`tools/autograd/derivatives.yaml`（反向注册）、`torch/csrc/autograd/FunctionsManual.cpp`（极值反向，任务书 L6754–L6772）；op-plugin 参考 `op_plugin/ops/opapi/ScatterReduceKernelNpuOpApi.cpp`。本任务设备实现拟落在 `sparse/scatter_reduce/arch35/`，公共声明位于 `include/cann_ops_sparse.h`。


## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Ascend 950PR / 950DT（arch35） | √ |

## 算子约束限制

- `index` 必须为整数类型且取值位于 `[0, self.size(dim))`；越界、非法 dtype/shape/device 明确报错。
- `self`、`src`、`output` dtype 必须一致；`output` shape 必须等于 `self.shape`（`out=` 按框架 resize 规则处理）。
- 原地入口只允许合法别名；不允许与输入/workspace 发生重叠。
- 不支持自动微分之外的 `index` 求导；`out=` 不参与反向。
- 特殊值（NaN/Inf/±0）按冻结 PyTorch 规则验收；NaN 内部编码与符号不比较。

# 可维可测分析

## 精度标准/性能标准/内存标准

| 验收标准 | 要求 | 标准来源 |
| --- | --- | --- |
| 精度 | 原生接口与 Torch 接口各 200 条固定用例 + 800 条随机用例；整数/bool 逐元素完全一致；FP32/BF16 采用混合容差：FP32 `atol=rtol=2^-13`、BF16 `atol=rtol=2^-7`，元素匹配率 ≥ 0.99，最大有限绝对误差不超过 `max(1e-2, 32*ULP)` / `max(1e-1, 32*ULP)`；NaN/Inf/±0 单列规则核验；反向任一梯度失败即整例失败 | 任务书 3.2 节；<https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md> |
| 性能 | 203 条冻结用例（200 扩展 + 3 代表）；前向与合法一阶反向分别满足 `GPU Kernel 中位 / NPU Kernel 中位 >= 0.3`；一次调用全部 kernel 求和后取 ≥30 次正式采样中位，预热 ≥10 次；报告 Event 参考与前后向合计 | 任务书 3.3 节；GPU 标杆 PyTorch 2.10.0 `cu126` |
| 内存 | 额外 HBM 峰值 `<= max(16 MiB, 1.5 × GPU 对照额外峰值)`；I/O 物理存储 >500 MiB 时选择“NPU/GPU 峰值 ≤1.5”或“workspace ≤112 MiB 且 ≤ 设备 L2（112 MiB）”路线并提交证据 | 任务书 3.4 节；L2 容量以 `ACL_DEV_ATTR_L2_CACHE_SIZE` 实测字节为准 |
| 设备执行 | 前向与反向全部相关 kernel 在 NPU 执行；提交 profiler 原始数据与 Dispatcher 表，证明三入口可达、无 CPU 计算回退 | 任务书 2.2/3.2 节 |

> 本设计阶段给出验收口径与实现方案；精度/性能/内存的实测数据在开发完成后按 `task_submission/2.1~4.2` 模板提交，不在设计文档中预填任何未实测数值。

## 测试设计

1. **ATK 套件**：
   - 原生接口：`test_cases/accuracy_fixed_200.json` + `test_cases/accuracy.yaml`（随机 800，独立种子）。
   - Torch 接口：`test_cases/torch_accuracy_fixed_200.json` + `test_cases/torch_accuracy.yaml`。
   - 固定与随机用例覆盖 `amax`/`amin`、两种 `include_self`、三类入口、合法 dtype/维数、前向及合法一阶反向、特殊值与非法参数；逐例保存 ID、seed、分布参数、dtype、shape、stride、dim、reduce、include_self、入口、输入 SHA256、比较器版本。
2. **代表场景**：ACC-001 邻居特征极值（`src/index=[1024,32]`、`self=[37,32]`、`dim=0`）；ACC-002 并列极值反向（`src/index=[513,17]`、`self=[41,17]`）；ACC-003 高维非连续极值（`src/index=[7,19,33]`、`self=[7,11,33]`、`dim=1/-2`，含 NaN/Inf/±0 变体），均生成 amax/amin × FP32/BF16 变体。
3. **专项**：
   - 并列极值梯度：冻结示例 `self=[2]`、`src=[2,2]`、`index=[0,0]`、`include_self=False`，核对 `grad_self=[0]`、`grad_src=[1/3,1/3]`；覆盖 `self` 等于极值、`include_self=False` 排除初值、未命中位置梯度。
   - 原地入口：版本计数、叶子张量限制、保存张量限制；`out=` 在需要梯度时的拒绝行为。
   - 确定性：`torch.use_deterministic_algorithms` 开关下的重复结果一致性。
   - 非法输入：索引越界、非法 dtype/device、shape 不匹配、非法 dim、重叠输出、workspace 不足。
4. **设备路由**：Dispatcher 表 + NPU profiler，覆盖默认/非默认流、异步临时生命周期、并发隔离。

## 兼容性分析

- 新增两个导出符号与 `sparse/scatter_reduce/arch35/` 目录，不修改已有 API/ABI；共享的公共头增量声明需回归既有调用者编译。
- op-plugin 仅在 `ScatterReduceKernelNpuOpApi.cpp` 内新增分支，已有 reduce 模式（sum/mean/prod 等）路径不受影响，回归所有已合入模式。
- 与目标分支已落地的 Torch NPU 注册/公共框架对齐；若验收独立注册与目标分支重合，合入时复用目标分支注册。

- 本任务在 ops-sparse 公共 C ABI 层实现，不新增 ops-math 算子原型/算子信息库条目；调用框架为公共 C 接口直调 + PyTorch（op-plugin）。

## 风险与应对

| 风险 | 影响 | 应对 |
| --- | --- | --- |
| 长尾/单组大量重复索引 | 单核串行拖慢性能 | 组内分块两阶段归约 + warp 协作；性能清单冻结长尾用例逐例验收 |
| NaN/±0 语义与 CPU 不一致 | 特殊值用例失败 | 以 CPU Golden 为准；比较器不依赖 NaN 编码；±0 按允许集合报告 |
| 反向依赖（gather/scatter_add）回退 CPU | 反向设备执行证据不达标 | 逐依赖 profiler；缺失时落地专用反向 kernel |
| 非连续视图寻址复杂 | 功能错误或越界 | 统一 stride 寻址；UT 覆盖非连续输入/输出与负轴 |
| workspace 超额外峰值门槛 | 内存验收不达标 | 有界桶 + 每核容量块 + 多趟归并，峰值 ≤ max(16 MiB, 1.5×GPU)；实测追踪分配 |

## 交付件与合入计划

| 交付项 | 内容 |
| --- | --- |
| ops-sparse | 公共头声明与导出、`sparse/scatter_reduce/arch35/` host/kernel/tiling、构建、UT/ST、README/API 文档 |
| op-plugin | `amax`/`amin` 注册、三入口、别名/版本计数、回归测试 |
| 验收材料 | ATK 固定/随机入口、独立 Golden、比较插件、性能/内存采集脚本与报告（按 `task_submission` 模板） |
| PR 计划 | 设计文档 PR（本文件）→ 开发/自验 → 代码 PR（ops-sparse + op-plugin），按社区任务流程检视闭环 |

## 附录：修订记录

| 日期 | 版本 | 说明 |
| --- | --- | --- |
| 2026-12-09 | v1.0.0 | 初版：需求、接口、实现、反向、测试与验收口径 |