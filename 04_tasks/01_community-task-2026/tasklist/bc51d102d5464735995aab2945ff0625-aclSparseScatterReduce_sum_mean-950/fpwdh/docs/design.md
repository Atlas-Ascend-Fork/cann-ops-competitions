# 需求背景（required）

## 需求来源

本设计文档对应 2026 年 12 月 CANN 社区任务「aclSparseScatterReduce_sum 与 aclSparseScatterReduce_mean 算子开发（950）」。

- 任务中心：<https://www.hiascend.com/activities/task-center/details/bc51d102d5464735995aab2945ff0625>
- 任务书：`aclSparseScatterReduce_sum_mean_950_task_doc.md`（随任务下发）
- 设备实现与测试合入仓：`cann/ops-sparse`，<https://gitcode.com/cann/ops-sparse>
- Torch 适配合入仓：`Ascend/op-plugin`，<https://gitcode.com/Ascend/op-plugin>
- 硬件：昇腾 950PR / 950DT；功能、性能、精度、内存均在 950PR 正式验收
- 软件基线：CANN `9.2.0-beta.2`、PyTorch `2.10.0`、torch_npu `2.10.0.post6`
- 验收工具：官方 ATK，<https://gitcode.com/AscendTest/ATK>

## 背景介绍

### 算子来源与对标接口

本任务开发 `aclSparseScatterReduce_sum`、`aclSparseScatterReduce_mean` 两个设备接口，并对标 PyTorch 原生 `torch.scatter_reduce` 的 `reduce="sum"` / `reduce="mean"` 分支：

```python
torch.scatter_reduce(input, dim, index, src, reduce=reduce, include_self=include_self)
input.scatter_reduce(dim, index, src, reduce=reduce, include_self=include_self)
torch.scatter_reduce(input, dim, index, src, reduce=reduce, include_self=include_self, out=out)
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

PyTorch 侧接口与约束以固定版本 `v2.10.0` 为准；一阶反向复用框架 `scatter_reduce_backward` 的计数、`scatter_add`、`gather` 与掩码依赖。

### 算子现状分析

| 组件 | 现状 | 本任务需要补齐的能力 |
| --- | --- | --- |
| `cann/ops-sparse` | `sparse/` 下已有 `coo2csr`、`csr2coo`、`csr2gebsr`、`gebsr2gebsc`、`nnz`、`scatter` 等算子；尚无 `scatter_reduce` 设备接口，公共头无 `aclSparseScatterReduce_sum/_mean` 声明 | 新增两个真实导出符号，统一 ABI/workspace/状态码/当前流约定；求和、计数、除法与空分组处理；UT/ST、ATK 工程与文档 |
| `Ascend/op-plugin` | 已有 `ScatterReduceKernelNpuOpApi.cpp` 适配文件（任务书参考链接）；`mean, include_self=False` 等路径在既有环境存在 CPU 回退风险 | 注册 `sum`/`mean` 路由到本任务设备接口，三入口打通；以 profiler 证明无 CPU 计算回退 |
| PyTorch 2.10.0 | `sum`/`mean` 的 CPU/CUDA 语义、整数均值除法、确定性模式与 Autograd 注册冻结 | 逐模式补齐 NPU 合法组合；整数/特殊值按冻结语义实现 |

### 算子功能分析

对 `index` 的每个有效位置 `p`，输出位置 `q` 的 `dim` 轴坐标为 `index[p]`，其余轴坐标与 `p` 相同；`S(q)` 为映射到 `q` 的源位置集合，`count(q)=|S(q)|`：

```text
count(q) = 0:
    result[q] = self[q]
count(q) > 0:
    total(q) = sum(src[p] for p in S(q))
    if include_self: total(q) += self[q]
    sum:  result[q] = total(q)
    mean: result[q] = total(q) / (count(q) + int(include_self))
```

输入约束（固定 PyTorch v2.10.0 公开接口契约）：

| 参数 | 含义 | 数据类型 | 约束 |
| --- | --- | --- | --- |
| `self` / `input` | 初值与空分组保留值；原地为输入输出 | FP32、BF16 必验；其余按冻结支持情况表 | strided ND，支持合法非连续；`output == self` 合法别名 |
| `dim` | 归约轴 | int64 属性 | 非标量 `[-ndim, ndim-1]`；零维按冻结规则 |
| `index` | 每个源元素的输出轴索引 | int64 | 与 `self` 同维；`index.size(d) <= src.size(d)`，非归约轴 `index.size(d) <= self.size(d)`；取值 `[0, self.size(dim))` |
| `src` | 被聚合的源值 | 与 `self` 相同 | strided ND，覆盖 `index` 有效区域 |
| `reduce` | 归约模式 | str | 仅 `"sum"`、`"mean"` |
| `include_self` | 命中位置是否包含初值 | bool | `True` / `False` |
| `out` | `out=` 目标 | 与 `self` 相同 | 合法 strided；resize/别名/重叠按框架契约 |
| `result` / `output` | 函数式独立输出/原地 `self`/`out=` 调用方输出 | 与 `self` 相同 | `self.shape` |
| `grad_output` | 反向输入 | 浮点梯度 dtype | `self.shape` |
| `grad_self`、`grad_src` | 反向独立输出 | 对应输入梯度 dtype | 分别 `self.shape`、`src.shape` |

重点覆盖：空索引、空分组、重复索引、分组大小差异明显、非归约轴各切片不同索引、非连续布局、正负 `dim`、两种 `include_self`、三类入口、整数均值除法/溢出语义与合法一阶反向。

# 需求分析（required）

## 需求描述

在 `cann/ops-sparse` 新增 `aclSparseScatterReduce_sum`、`aclSparseScatterReduce_mean` 两个真实导出的设备接口，完成按索引分组的分段求和与均值；在 `Ascend/op-plugin` 注册 `reduce="sum"/"mean"` 的 ATen NPU 后端，覆盖函数式、`out=`、原地三类入口；浮点合法输入支持 `grad_self`、`grad_src` 一阶反向，相关计算全部在 NPU 执行。

## 需求拆解

1. **公共 ABI 与两个设备接口**：统一张量描述、handle/stream、workspace 查询与状态码；`aclSparseScatterReduce_sum`、`aclSparseScatterReduce_mean` 独立声明与导出。
2. **前向设备实现**：求和、计数、除法、空分组；支持重复索引、长尾分组、非连续布局、`include_self` 两种取值、`out=`/原地别名；整数 `mean` 的除法/舍入/溢出按冻结接口核对。
3. **Torch 适配**：`PrivateUse1` 三入口注册；`reduce` 路由；`out` resize/别名/版本计数；原地叶子/视图/保存张量限制；确定性模式按冻结契约。
4. **一阶反向**：复用 `scatter_reduce_backward`，确保 `scatter_add`、`gather`、计数、除法与初值梯度掩码在 NPU 执行；必要时补齐依赖或专用反向内核。
5. **精度/性能/内存**：ATK 固定 200 + 随机 800；203 条性能清单逐例 `GPU/NPU Kernel 中位 >= 0.3`；额外 HBM 峰值 `<= max(16 MiB, 1.5 × GPU 对照)`，>500 MiB I/O 按任务书路线举证。
6. **模型集成**：Segment 聚合 FP32/BF16 AMP 80 步训练回归，比对前向、输入梯度与参数更新。

### 外部接口设计与调用方式

设备接口与 ATen 三入口见“详细设计-接口设计”。调用方式为：公共 C 接口直调（ops-sparse）+ PyTorch Dispatcher（op-plugin，PrivateUse1）；`reduce` 字符串映射到 sum/mean 设备入口。

### 内部接口模块

Host 校验/维度规范化/tiling/workspace、Device kernel、Torch 适配层、Autograd 反向四个模块；模块间以统一张量描述符、handle/stream 与状态码交互。

### 算子模型设计（Ascend C 算子原型）

本任务为 ops-sparse 公共 C ABI 算子，不注册 Ascend C 自定义算子原型与算子信息库；算子原型即 `aclSparseScatterReduce_sum/_mean` 的 C 声明及三条 ATen schema。


# 详细设计（required）

## 算子分析

### 数学公式

对切片 `s`，`M = self.size(dim)`，`K = src.size(dim)`：

$$
\text{total}_s(r) = \sum_{k:\ \text{idx}_s[k]=r} \text{src}_s[k] + \left[\text{include\_self}\right]\cdot \text{self}_s[r]
$$

$$
\text{out}^{sum}_s(r) =
\begin{cases}
\text{self}_s[r], & S_s(r)=\varnothing \\
\text{total}_s(r), & S_s(r)\ne\varnothing
\end{cases}
\qquad
\text{out}^{mean}_s(r) =
\begin{cases}
\text{self}_s[r], & S_s(r)=\varnothing \\
\dfrac{\text{total}_s(r)}{\text{count}_s(r)+\left[\text{include\_self}\right]}, & S_s(r)\ne\varnothing
\end{cases}
$$

一阶反向（有限值，按 PyTorch `v2.10.0`）：

$$
\text{grad\_src}_s[k] =
\begin{cases}
\text{grad\_out}_s[\text{idx}_s[k]], & \text{sum} \\
\dfrac{\text{grad\_out}_s[\text{idx}_s[k]]}{\text{count}_s(\text{idx}_s[k])+\left[\text{include\_self}\right]}, & \text{mean}
\end{cases}
$$

$$
\text{grad\_self}_s[r] =
\begin{cases}
\text{grad\_out}_s[r], & S_s(r)=\varnothing \\
0, & S_s(r)\ne\varnothing,\ \text{include\_self}=\text{False} \\
\text{grad\_out}_s[r], & S_s(r)\ne\varnothing,\ \text{include\_self}=\text{True},\ \text{sum} \\
\dfrac{\text{grad\_out}_s[r]}{\text{count}_s(r)+1}, & S_s(r)\ne\varnothing,\ \text{include\_self}=\text{True},\ \text{mean}
\end{cases}
$$

### 支持数据类型

| 类别 | 类型 | 交付要求 |
| --- | --- | --- |
| 必验浮点 | `float32`、`bfloat16` | 前向与一阶反向；BF16/FP16 以 FP32 累加后按目标 dtype 写回 |
| 需核验原生支持情况 | `float16`、`float64`、有符号/无符号整数、`bool`、`complex` | 逐项对照 PyTorch v2.10.0 CPU 支持情况表：合法组合实现；整数均值除法、舍入与溢出按冻结行为；不支持组合保留错误语义 |
| 索引 | `int64` | 越界、非法 dtype/shape/device 明确拒绝 |

### 支持形状与布局

- 任意合法维数（含标量与空张量边界，按冻结接口处理），覆盖三维及更高维；`dim` 支持合法正负轴。
- `index.size(d) <= src.size(d)`，非归约轴 `index.size(d) <= self.size(d)`；`index` 取值 `[0, self.size(dim))`。
- `self`、`src`、`output` 支持 strided ND 与合法非连续视图；`out=` 支持合法非连续输出与 resize。
- 空 `index`：输出与 `self` 相等；未命中位置保留 `self`；重复索引全部累加。
- 整数 `mean`：除法按冻结接口逐例核对（含负数截断方向、`INT_MIN` 边界与溢出行为），不自行定义规则。

## 接口设计

### 设备接口（C ABI）

新增公共头声明并纳入导出清单（与 amax/amin 任务共用同一描述类型与 ABI 约定）：

```cpp
typedef struct aclsparseScatterReduceTensorDesc {
    const void* data;
    int64_t     ndim;
    const int64_t* shape;
    const int64_t* stride;
    int64_t     storageOffset;
    aclDataType dtype;
    int32_t     deviceId;
} aclsparseScatterReduceTensorDesc;

aclsparseStatus_t aclSparseScatterReduce_sumGetWorkspaceSize(
    aclsparseHandle_t handle,
    const aclsparseScatterReduceTensorDesc* self,
    int64_t dim,
    const aclsparseScatterReduceTensorDesc* index,
    const aclsparseScatterReduceTensorDesc* src,
    bool includeSelf,
    aclsparseScatterReduceTensorDesc* output,
    size_t* workspaceSizeInBytes);

aclsparseStatus_t aclSparseScatterReduce_sum(
    aclsparseHandle_t handle,
    const aclsparseScatterReduceTensorDesc* self,
    int64_t dim,
    const aclsparseScatterReduceTensorDesc* index,
    const aclsparseScatterReduceTensorDesc* src,
    bool includeSelf,
    aclsparseScatterReduceTensorDesc* output,
    void* workspace,
    size_t workspaceSizeInBytes);

/* aclSparseScatterReduce_mean 与 sum 参数序列一致 */
```

约定：`handle` 绑定设备与 stream；`output` 为可写设备缓冲，原地模式下为 `self` 的合法别名；workspace 按查询值分配；状态码覆盖非法参数、越界、dtype/shape/device 不匹配、workspace 不足与资源不足。两个符号真实导出，头文件/导出清单/调用示例随 PR 提交。

### Torch / ATen 接口

与固定 PyTorch 版本的三条 ATen schema 保持一致；`reduce="sum"` 路由至 `aclSparseScatterReduce_sum`，`reduce="mean"` 路由至 `aclSparseScatterReduce_mean`。`out` 返回调用方原对象并遵循 resize、dtype、device、stride 与别名契约。

## 算子实现

### 总体架构

```mermaid
flowchart LR
    A[torch.scatter_reduce / Tensor 方法 / 原地] --> B[ATen Dispatcher（PrivateUse1）]
    B --> C[op-plugin ScatterReduce NPU 适配层]
    C -->|reduce=sum| D[aclSparseScatterReduce_sum]
    C -->|reduce=mean| E[aclSparseScatterReduce_mean]
    D --> F[Host 校验 / 维度规范化 / tiling / workspace]
    E --> F
    F --> G[Ascend C Kernel：初始化 → 分组计数 → 分段累加 → 除法/回写]
    C --> H[Autograd：scatter_reduce_backward]
    H --> I[NPU scatter_add/gather/计数/除法/掩码]
```

### Host 侧设计

1. **参数校验**：描述符非空、dtype/device 一致、`dim` 规范化、`index` 位宽/shape/值域、`output` 容量与别名、`out=` 非连续输出与重叠、workspace 容量；启用梯度记录时 `out=` 的拒绝由 Autograd 层执行。
2. **维度规范化**：`dim` 移至逻辑最内轴，非归约轴展平为 `sliceId`；依据 stride 生成切片基址；非连续输入按需设备侧连续化（计入接口成本）。
3. **分核与 tiling**：
   - 以“切片 × `dim` 分段”为工作单元；切片数 ≥ AIV 时按切片分核，否则对单切片按 `K` 分段并以二级归约合并（sum 的二级归约仍为加法；mean 在合并后统一除以 `count + include_self`，避免重复除法误差）。
   - **分组路径（默认）**：直方图计数 + 前缀和 + 稳定计数排序，形成连续分组；组内两阶段/多级累加。复杂度 `O(M + K)`。
   - **原子路径（按阈值可选）**：`sum` 在 `M` 较大且冲突可控时可按槽位 `AtomicAdd`；`mean` 同样先累加计数与总和再一次除法。原子路径仅用于普通模式；确定性模式强制分组路径。
   - 长尾分组：单组超过 UB 阈值时组内分块累加（块内 + 块间），避免单核串行。
   - 空索引/空分组快速路径：输出由 `self` 拷贝或原地 no-op。
4. **数值口径**：FP32 累加；BF16/FP16 输入升 FP32 累加后按目标 dtype RNE 写回；FP64 按设备能力支持时以 FP64 累加；整数按冻结整数语义（含溢出）。重复索引的累加顺序在普通模式按普通精度要求验收，确定性模式使用固定分组顺序。
   - **tilingKey 规划**：按 dtype、路径（分组/原子/快速）、include_self、入口（函数式/out/原地）组合生成 tilingKey，kernel 侧按模板实例分派，避免运行时分支。
5. **workspace（有界分块）**：采用桶计数（`4 × min(M, 2^16)`）+ 每核容量块（`AIV × 128 KiB（按实际核数调整，总额 ≤ 12 MiB）`）+ 归并 scratch（≤1 MiB），默认上界 ≤16 MiB；极端长尾分组按桶容量多趟扫描（部分和/计数在输出上合并），峰值不随 K 线性增长，满足“额外峰值 ≤ max(16 MiB, 1.5 × GPU 对照)”。
6. **异步与生命周期**：kernel 入队当前流；临时缓冲生命周期覆盖执行；非默认流/跨流事件/并发隔离在 UT/ST 验证。

### Kernel 侧设计

1. **初始化**：按 stride 将 `self` 切片写入输出；空分组与未命中位置保留初值。
2. **分组计数**：读取 `idx_s[k]`，直方图累加（私有直方图 + 跨核归并）；前缀和得到组偏移；稳定计数排序生成 `(src 值, 源位置)` 分组序列。
3. **分段累加**：组内 32-lane warp 协作累加；`sum` 直接写回；`mean` 先得到 `total` 与 `count`，再执行 `total / (count + include_self)`。
   - 整数 `mean`：除法按冻结语义实现（向零截断/边界处理以 CPU Golden 校准后固化）；溢出按接口规则处理。
   - 浮点特殊值：NaN/Inf 按 IEEE 加法传播；`Inf + (-Inf) = NaN`；有符号零按冻结规则（`+0 + -0 = +0` 等）由硬件加法与 CPU Golden 对齐。
4. **回写**：按输出 stride 写回；原地模式下初始化已写自身，分组读取的是 `src` 与 `index`，不依赖被覆盖的 `self`（命中位置初值已在初始化阶段读取用于 `include_self`，需在覆盖前缓存该切片初值或按组先读后写）。
5. **长组处理**：组内分块 + 块间归约；块间顺序固定，保证确定性模式可复现。

### 反向设计

复用 PyTorch Autograd `scatter_reduce_backward`；确保以下依赖在 NPU：

| 依赖 | 用途 |
| --- | --- |
| `scatter_add`（沿 `dim`） | 计算每组 `grad_src` 的总和（`sum`）或先求和再除以计数（`mean`） |
| `gather` | 取每个源位置的计数/输出 |
| 计数（直方图/`scatter_add`） | `mean` 的分母；`include_self` 的 `+1` |
| `div` / `where` / 掩码 | `mean` 梯度缩放、初值梯度清零 |
| `index` 不求导 | 框架保证 |

若 profiler 发现回退，则落地专用反向 kernel：`sum` 反向为 `grad_src = gather(grad_out, index)`、`grad_self = grad_out * mask`；`mean` 反向为 `grad_src = gather(grad_out,index) / (count+include_self)`、`grad_self` 按上式，一次 kernel 输出两个梯度。

### Torch 适配层设计

- op-plugin 新增 `sum`/`mean` 分支；`out` 分支处理 resize、dtype/device/stride 与别名；原地分支返回并更新原 `self`，依赖 `ADInplaceOrView` 维护版本计数；叶子/视图/保存张量限制按 PyTorch 规则。
- 默认入口可结构化转到 `out` 入口；三入口均需 Dispatcher 可达并用 profiler 证明。
- 确定性：开启 `torch.use_deterministic_algorithms(True)` 时强制分组路径；普通模式允许框架契约内的累加顺序差异。
- 使用当前设备与当前流；临时张量经框架 allocator，记录跨流事件与并发隔离。

### 与标杆实现的对比

| 维度 | PyTorch 2.10 CUDA 参考 | 本设计 | 差异与原因 |
| --- | --- | --- | --- |
| 前向归约 | 逐元素 scatter + `atomicAdd`（浮点累加顺序不定） | 默认分组 + 固定顺序分段累加；普通模式可选原子路径 | 默认路径保证确定性模式可复现，并降低长尾分组拖尾；原子路径仅用于普通模式提速 |
| mean 除法 | `total / (count + include_self)` | 同一公式；整数除法按 CPU Golden 校准后固化 | 保证整数截断/溢出与冻结版本一致 |
| 反向 | `scatter_reduce_backward` 的 scatter_add/gather/div/掩码 | 复用公式并落地 NPU；缺失时专用反向 kernel | 保证 `grad_self`/`grad_src` 设备执行与精度 |
| 能力边界 | 覆盖 sum/mean/prod/amax/amin | 本任务仅 sum/mean；其余模式由兄弟任务交付 | 按任务书范围拆分 |

参考源码：PyTorch `v2.10.0` 的 `aten/src/ATen/native/native_functions.yaml`、`tools/autograd/derivatives.yaml`、`torch/csrc/autograd/FunctionsManual.cpp`；op-plugin 参考 `op_plugin/ops/opapi/ScatterReduceKernelNpuOpApi.cpp`。设备实现拟落在 `sparse/scatter_reduce/arch35/`。


## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Ascend 950PR / 950DT（arch35） | √ |

## 算子约束限制

- `index` 必须为整数且取值合法；越界/非法 dtype/shape/device 明确报错。
- `self`、`src`、`output` dtype 一致；`output` shape 为 `self.shape`（`out=` 按框架 resize）。
- 原地入口只允许合法别名，不允许与输入/workspace 重叠。
- `out=` 不参与反向；`index` 不求导。
- 整数均值/溢出、特殊值传播按冻结 PyTorch 语义验收。

# 可维可测分析

## 精度标准/性能标准/内存标准

| 验收标准 | 要求 | 标准来源 |
| --- | --- | --- |
| 精度 | 原生与 Torch 各 200 固定 + 800 随机；FP32 `atol=rtol=2^-13`、BF16 `atol=rtol=2^-7`、FP16 `2^-10`，元素匹配率 ≥0.99，最大有限绝对误差 `max(1e-2/1e-1, 32*ULP)`；整数逐元素一致；特殊值单列；任一梯度失败即整例失败 | 任务书 3.2 节；混合容差标准 |
| 性能 | 203 条冻结用例；前向与合法一阶反向逐例 `GPU Kernel 中位 / NPU Kernel 中位 >= 0.3`；≥30 次采样中位、预热 ≥10；报告 Event 与前后向合计、Host 端到端 | 任务书 3.3 节；GPU 标杆 PyTorch 2.10.0 `cu126` |
| 内存 | 额外峰值 `<= max(16 MiB, 1.5 × GPU 对照)`；>500 MiB I/O 走“峰值比 ≤1.5”或“workspace ≤112 MiB 且 ≤L2”路线 | 任务书 3.4 节；L2 112 MiB |
| 设备执行 | 前反向相关 kernel 全部 NPU 执行；Dispatcher 表 + profiler 证据；模型集成 80 步训练 | 任务书 2.2/3.2/3.5 节 |

> 设计阶段仅冻结口径；实测数据在 `task_submission/2.1~4.2` 中提交。

## 测试设计

1. **ATK 套件**：原生 `accuracy_fixed_200.json` + `accuracy.yaml`；Torch `torch_accuracy_fixed_200.json` + `torch_accuracy.yaml`；覆盖 `sum`/`mean`、两种 `include_self`、三类入口、合法 dtype/维数、正负 `dim`、前向与合法反向；逐例保存 ID/seed/参数/SHA256。
2. **代表场景**：
   - ACC-001 分段特征聚合：`src/index=[1024,32]`、`self=[32,32]`、`dim=0`、`include_self=False`，各列共享索引并留空分组。
   - ACC-002 每列不同索引：`src/index=[513,17]`、`self=[41,17]`，每列独立索引，`dim=0/-2` 与两种 `include_self`，防止只取 `index[:,0]`。
   - ACC-003 行内归约与非连续视图：`src/index=[37,129]`、`self=[37,23]`、`dim=1/-1`，非连续输入输出、极度不均衡分组、抵消与特殊值变体。
3. **专项**：空索引恒等、未命中 `self` 梯度、`include_self=False` 命中位置初值梯度为零、整数均值除法/边界、重复索引累加顺序、确定性开关、非法参数、非默认流与多流并发、80 步模型训练（FP32/BF16 AMP）。
4. **设备路由**：Dispatcher 表 + profiler；覆盖默认/非默认流与异步临时生命周期。

## 兼容性分析

- 新增两个符号与 `sparse/scatter_reduce/arch35/`，不修改既有 ABI；公共头增量声明回归既有调用者编译。
- op-plugin 仅新增 `sum`/`mean` 分支，已有 reduce 模式回归不受影响。
- 与目标分支已落地注册/公共框架对齐，重合时复用目标分支注册。

- 本任务在 ops-sparse 公共 C ABI 层实现，不新增 ops-math 算子原型/算子信息库条目；调用框架为公共 C 接口直调 + PyTorch（op-plugin）。

## 风险与应对

| 风险 | 影响 | 应对 |
| --- | --- | --- |
| BF16 累加顺序导致末位差异 | 精度超差 | FP32 累加 + 固定分组顺序；按混合容差与升精度 Golden 验收；记录累加次序影响 |
| 整数 mean 语义偏差 | 功能失败 | 以 v2.10.0 CPU 最小用例逐项校准除法/溢出后再固化 |
| 反向依赖回退 | 反向设备证据不达标 | 逐依赖 profiler；缺失时专用反向 kernel |
| 长尾分组拖慢 | 性能不达标 | 组内分块两级累加 + warp 协作；长尾用例纳入冻结清单 |
| `out=`/原地别名冲突 | 结果错误 | Host 校验别名与重叠；原地路径先读后写 |

## 交付件与合入计划

| 交付项 | 内容 |
| --- | --- |
| ops-sparse | 公共声明/导出、host/kernel/tiling、构建、UT/ST、文档 |
| op-plugin | `sum`/`mean` 注册与三入口、别名/版本计数、回归测试 |
| 验收材料 | ATK 入口/Golden/比较器、性能/内存采集与报告、模型集成日志 |
| PR 计划 | 设计文档 PR（本文件）→ 开发/自验 → 代码 PR（ops-sparse + op-plugin） |

## 附录：修订记录

| 日期 | 版本 | 说明 |
| --- | --- | --- |
| 2026-12-09 | v1.0.0 | 初版：需求、接口、实现、反向、测试与验收口径 |