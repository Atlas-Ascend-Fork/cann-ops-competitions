# 需求背景（required）

## 需求来源

- 任务来源：2026 年 12 月 CANN 社区任务「aclSparseScatterReduce_sum 与 aclSparseScatterReduce_mean 算子开发（950）」。
- 目标代码仓：
  - 设备接口与实现：https://gitcode.com/cann/ops-sparse
  - Torch 适配：https://gitcode.com/Ascend/op-plugin （既有 `scatter_reduce` 后端注册与分发）
  - 若需新增通用融合 ACLNN/Ascend C 算子：https://gitcode.com/cann/ops-nn
- 对标基线：PyTorch 2.10 原生 `torch.scatter_reduce` / `Tensor.scatter_reduce` / `Tensor.scatter_reduce_`（ATen `aten::scatter_reduce.two` / `.two_out` / `_.two`），以及同版本 CUDA 上的 GPU Kernel/Event 与内存标杆。
- 验收环境：昇腾 950PR（正式功能/精度/性能/内存）、950DT；软件基线参考 CANN 9.2.0-beta.2、torch_npu 2.10.0.post6 及对应 PyTorch 构建；ATK 使用发布仓最新 wheel。

## 背景介绍

`scatter_reduce` 按索引把源张量元素散射到输出轴上的目标位置，并对映射到同一输出位置的多个源值做归约。`sum` 与 `mean` 是图神经网络邻居消息聚合、Segment 特征融合、稀疏特征分组汇总中最常用的两种归约：`sum` 做分段累加，`mean` 按分组命中数（及可选的 `include_self`）归一化，使不同度数节点的聚合尺度可控。

当前 950 路径上，模型常用的 `mean, include_self=False` 等组合存在 CPU 回退；本任务要求：

1. 在 ops-sparse 中声明并导出设备符号 `aclSparseScatterReduce_sum`、`aclSparseScatterReduce_mean`，统一张量描述、错误码、handle/stream 与 workspace 约定；
2. 在 op-plugin 中把原生 `scatter_reduce` 的 `reduce="sum"|"mean"` 路由到上述设备入口，覆盖函数式、`out=`、原地三类入口；
3. 复用 PyTorch Autograd 一阶反向契约，在 NPU 上完成 `grad_self` / `grad_src`，前后向均不得 CPU 计算回退。

本任务只负责五种归约模式中的 `sum` / `mean` 两支；与同批 `amax`/`amin`/`prod` 任务共享公共 ABI、分发归属与 Torch 入口约定，但设备符号、Kernel 归约语义与验收用例彼此独立。

# 需求分析（required）

## 需求描述

在昇腾 950（arch35）上实现按维 `dim` 的逐元素索引散射归约：

```text
对 index 每个有效位置 p：
  q 除 dim 外坐标与 p 相同，q[dim] = index[p]
  S(q) = { p | 映射到 q }
  count(q) = |S(q)|

count(q) == 0:
  result[q] = self[q]
count(q) > 0:
  total(q) = sum(src[p] for p in S(q))
  if include_self: total(q) += self[q]
  sum:  result[q] = total(q)
  mean: result[q] = total(q) / (count(q) + int(include_self))
```

`self`、`src`、`index(int64)` 同设备；`self` 与 `src` dtype 相同。空 `index` 时输出恒等于 `self`；未命中位置保留 `self`。训练路径需支持一阶反向：`index` 不求导；对有限值，

| 模式 | `grad_src[p]` | 命中且 `include_self=True` 的 `grad_self[q]` | 命中且 `include_self=False` 的 `grad_self[q]` | 未命中 `grad_self` |
| --- | --- | --- | --- | --- |
| sum | `grad_output[q]` | 直接传递上游梯度 | 0 | 保留上游传入梯度 |
| mean | `grad_output[q] / (count(q)+int(include_self))` | 除以 `count(q)+1` | 0 | 保留上游传入梯度 |

## 需求拆解

| 编号 | 拆解项 | 说明 | 优先级 |
| --- | --- | --- | --- |
| R1 | 设备符号与 ABI | 导出 `aclSparseScatterReduce_sum` / `_mean`，统一描述符、状态码、handle/stream、workspace 查询与生命周期 | P0 |
| R2 | 前向 sum/mean | 支持两种 `include_self`、空分组保留、重复索引累加、逐列独立索引 | P0 |
| R3 | 三类 Torch 入口 | 注册 `aten::scatter_reduce.two` / `.two_out` / `_.two`，`reduce` 分流到对应设备符号 | P0 |
| R4 | dtype / 布局 | 冻结接口合法 dtype（必测 float32、bfloat16），合法 rank、正负 `dim`、strided 非连续输入输出 | P0 |
| R5 | 一阶反向 | `grad_self`/`grad_src` 设备实现；函数式与合法原地可求导；`out=` 在请求梯度时按框架契约拒绝 | P0 |
| R6 | 无 CPU 回退 | 前向归约与反向依赖（scatter_add/gather/计数/除法/掩码等）均在 NPU 执行，提交 profiler 证据 | P0 |
| R7 | 精度 | 原生与 Torch 各 200 固定 + 800 随机；混合容差；特殊值与整数均值规则按任务书 | P0 |
| R8 | 性能 | 203 条冻结用例，Kernel 中位倍率 ≥ 0.3（相对 PyTorch CUDA 同入口） | P0 |
| R9 | 内存 | 额外峰值 ≤ max(16 MiB, 1.5×对照)；大输入满足峰值或 workspace≤L2(112 MiB) 二选一 | P0 |
| R10 | 工程交付 | ops-sparse 实现+测试；op-plugin 注册；ATK 自验与 `task_submission` 报告 | P0 |

# 详细设计（required）

## 算子分析

### 数学公式

设归约轴为 `dim`（已规范化到 `[0, rank)`）。对每个源位置 `p`：

```text
q = p;  q[dim] = index[p]
```

定义命中集合与计数：

```text
S(q) = { p | scatter(p) = q }
count(q) = |S(q)|
denom(q) = count(q) + (include_self ? 1 : 0)
```

前向：

```text
if count(q) == 0:
    y[q] = self[q]
else:
    total = Σ_{p∈S(q)} src[p] + (include_self ? self[q] : 0)
    y[q] = (reduce==sum) ? total : total / denom(q)
```

反向（`src.shape == index.shape`，浮点有限值）：

```text
grad_src[p] = (reduce==sum) ? g[q] : g[q] / denom(q)

若 count(q)==0:
  grad_self[q] = g[q]          # 恒等路径
若 count(q)>0 且 include_self==False:
  grad_self[q] = 0
若 count(q)>0 且 include_self==True:
  grad_self[q] = (reduce==sum) ? g[q] : g[q] / denom(q)
```

float32 / bfloat16 累加采用 FP32 或精度等效累加器，写回目标 dtype。整数均值的除法、舍入与溢出按冻结 PyTorch 接口核对。

### 支持数据类型

| 张量 | 必测 / 优先 | 说明 |
| --- | --- | --- |
| `self` / `src` / `output` | float32、bfloat16 | 任务书必测；其余冻结合法 dtype（含整数）按接口表逐项补齐 |
| `index` | int64 | 与 PyTorch 契约一致 |
| 反向梯度 | 与对应输入梯度 dtype 一致 | BF16 梯度用升精度 Golden 比对 |

### 支持形状

| 约束 | 规则 |
| --- | --- |
| 维数 | 非标量：`index`/`src`/`self` 同 rank；合法标量与空张量按冻结接口 |
| 尺寸 | `index.size(d) ≤ src.size(d)`；对 `d ≠ dim`，`index.size(d) ≤ self.size(d)` |
| 索引域 | `index[p] ∈ [0, self.size(dim))`；负索引报错 |
| 输出 | shape/dtype/device 与 `self` 一致；`out=` 支持合法非连续输出 |
| 反向 | `src.shape == index.shape` 且处于框架允许求导范围 |

覆盖空输入、幂次与幂减一、非方阵、非连续视图、重复/空组/长尾索引、每列不同索引、正负 `dim`。

### 接口定义

**设备侧（ops-sparse 逻辑参数序）：**

```text
aclSparseScatterReduce_sum(handle, self, dim, index, src, include_self, output)
aclSparseScatterReduce_mean(handle, self, dim, index, src, include_self, output)
```

公开 C 类型、所有权与 workspace 查询在统一头文件定义。`output` 由调用方提供，元数据与 `self` 相符；在 handle 指定 stream 上异步提交。

**Torch / ATen：**

```text
aten::scatter_reduce.two(Tensor self, int dim, Tensor index, Tensor src, str reduce, *, bool include_self=True) -> Tensor
aten::scatter_reduce.two_out(..., Tensor(a!) out) -> Tensor(a!)
aten::scatter_reduce_.two(Tensor(a!) self, ..., *, bool include_self=True) -> Tensor(a!)
```

Python 入口：`torch.scatter_reduce` / `Tensor.scatter_reduce` / `Tensor.scatter_reduce_`。`reduce="sum"` → `_sum`，`reduce="mean"` → `_mean`。用 `_dispatch_dump_table` 与 NPU profiler 核验路由与设备执行。

## 算子实现

### 实现方案

采用「**公共 Host 校验 + 设备归约实现 + op-plugin 分发**」三层结构。设备实现优先路径：

1. **主路径（Ascend C 融合 / 半融合，arch35）**：Host 完成参数校验、dim 规范化、stride 线性化、tiling 与 workspace；Kernel 按索引散射做 FP32 累加与计数，`mean` 再做除法写回。适用于高冲突重复索引与大特征宽。
2. **组合路径（验收兜底）**：NPU 上 `index_add`/`scatter_add` 求和 + 计数张量 + `RealDiv`（mean）+ 未命中掩码；全部设备算子，禁止 Host 逐元素循环。用于快速打通 Torch 路由与反向，再以融合路径冲性能/内存。

本任务两符号共享同一套 Host/Tiling/Kernel 模板，仅归约模式枚举与最终写回公式不同，便于与同批 amax/amin/prod 对齐 ABI。

#### Host 侧设计

##### 1. 分核策略

- 以源元素数 `nnz = numel(index)` 为主并行维度；每个 AIV 处理一段连续的线性化源下标，按 `index` 寻址目标。
- 核数：`useCoreNum = min(deviceAivNum, ceil(nnz / minElemPerCore))`；小 `nnz` 降核，避免启动开销。
- 按核切分源区间 `[start, end)`；重复索引依赖设备原子累加/计数，不要求 Host 预分组。
- 空 `index`（`nnz==0`）：Host 将 `self` 拷贝或视图等价写到 `output`（函数式/`out=`），原地入口直接返回，不下发归约 Kernel。
- 反向：Host 复用前向保存的 `count`（或二次设备计数），对 `grad_src` 做 gather 缩放，对 `grad_self` 做掩码/缩放；优先走 NPU 小算子组合以对齐 Autograd 契约。

##### 2. 数据分块与内存优化

- **累加精度**：float32/bfloat16 在 workspace 或寄存器路径使用 FP32 累加器；BF16 输入先升精度再原子加。
- **mean workspace**：
  - `wsAcc`：与 `self` 同 shape 的 FP32（或目标累加 dtype）累加缓冲；
  - `wsCnt`：与输出同 shape 的 int32/int64 计数；
  - `include_self=True` 时，启动前将 `self` 播入 `wsAcc`、计数置 1；`False` 时清零，未命中位置最终写回原 `self`。
- **sum 快路径**：`include_self=True` 可先 D2D 拷贝 `self→output`，再对 `output` 做原子加 `src`；`include_self=False` 用「首写替换 + 后续原子加」或独立累加缓冲，避免污染未命中位置。
- **非连续布局**：Host 计算每维 stride，将 ND 索引映射为线性 offset；Kernel 使用 GM 绝对地址，不要求调用方先 contiguous（合法 strided 必须支持）。
- **workspace 上界**：计入计数数组、FP32 累加缓冲、必要时的 dtype 转换副本；最大验收规模目标不超过设备 L2（112 MiB / 117,440,512 B）或满足「额外峰值 ≤ 1.5×GPU」条款。提供 `GetWorkspaceSize` 查询接口。

##### 3. tilingkey 规划

| tilingkey | 含义 | 触发条件 |
| --- | --- | --- |
| 0 | 空 index 快路径 | `nnz==0` |
| 1 | sum + include_self | reduce=sum, include_self=True |
| 2 | sum + exclude_self | reduce=sum, include_self=False |
| 3 | mean + include_self | reduce=mean, include_self=True |
| 4 | mean + exclude_self | reduce=mean, include_self=False |
| 5 | 高维 strided | 任一张量非 contiguous 或 rank≥3 |
| 6 | BF16 升精度累加 | dtype=bfloat16 |
| 7 | 反向梯度 | 反向入口（或独立 reverse kernel） |
| 高位 | dtype/索引宽扩展 | float16/int 等冻结扩展位 |

tiling 结构体至少包含：`nnz`、`nSelf`、`dim`、`rank`、各张量 shape/stride、`includeSelf`、`reduceMode`、`valType`、`useCoreNum`、`threadsPerBlock`、workspace 偏移。

#### Kernel 侧设计

前向 Kernel（Ascend C，AIV_ONLY，950/arch35 可用 SIMT 原子）：

1. **Init**：解析 tiling，计算本核源区间；绑定 `self/src/index/output/wsAcc/wsCnt` GM 指针。
2. **CopyIn / 寻址**：按线性源下标 `i` 读取 `index[i]` 与 `src[i]`；将 ND 坐标与 `dim` 轴替换后映到输出线性地址 `q`。
3. **Compute（sum）**：
   - `include_self=True`：对 `output[q]`（已拷贝 self）`AtomicAdd(src)`；
   - `include_self=False`：`AtomicCas` 首写或经 `wsCnt` 区分首命中，后续 `AtomicAdd`。
4. **Compute（mean）**：对 `wsAcc[q]` `AtomicAdd(src)`，对 `wsCnt[q]` `AtomicAdd(1)`；第二阶段（或同 grid 收敛核）对命中位置 `output[q] = wsAcc[q] / wsCnt[q]`，未命中写回 `self[q]`。
5. **CopyOut**：写回目标 dtype；BF16 从 FP32 累加器 RNE 舍入。

反向要点：

- `grad_src`：按 `index` gather `grad_output`，mean 再除以 `denom(q)`；
- `grad_self`：未命中透传；命中且排除 self 置零；命中且包含 self 按上表缩放；
- 依赖的 gather / masked_fill / div 全部 NPU 执行。

```mermaid
flowchart TD
  A[Torch scatter_reduce] --> B{reduce}
  B -->|sum| C[aclSparseScatterReduce_sum]
  B -->|mean| D[aclSparseScatterReduce_mean]
  C --> E[Host 校验 / tiling / workspace]
  D --> E
  E --> F{nnz==0?}
  F -->|是| G[输出 = self]
  F -->|否| H[设备散射累加 / 计数]
  H --> I{mean?}
  I -->|是| J[除以 denom 写回]
  I -->|否| K[写回 sum 结果]
  J --> L[Autograd: grad_self / grad_src]
  K --> L
```

## 支持硬件

| 硬件 | 架构 | 支持 | 备注 |
| --- | --- | --- | --- |
| 昇腾 950PR | arch35 | ✅ | 正式功能/精度/性能/内存验收 |
| 昇腾 950DT | arch35 | ✅ | 需正常运行 |
| Atlas A2/A3（910B） | arch22 | ❌ 本期不做 | 本任务书限定 950 |

目录规划（ops-sparse）：

```text
include/cann_ops_sparse.h          # 声明两符号
sparse/scatter_reduce/
  arch35/
    scatter_reduce_sum_* / scatter_reduce_mean_*
    或共享 scatter_reduce_{host,kernel,tiling}.* + mode 枚举
  README.md
test/scatter_reduce/...
```

op-plugin：扩展既有 `ScatterReduceKernelNpuOpApi` 分发，按 `reduce` 字符串调用对应 aclSparse 符号；同步注册表与加载版本。

## 算子约束限制

| 编号 | 约束 |
| --- | --- |
| C1 | `self`/`src`/`index`/`output` 必须位于同一 NPU device |
| C2 | `index` 为 int64；越界与负索引按框架/接口规则报错 |
| C3 | 非标量时 rank 与尺寸约束见上表；非法 dim 报错 |
| C4 | 空 index → 输出恒等 self；未命中位置不改写为 0 |
| C5 | `include_self=False` 只排除命中位置的初值，空分组仍保留 self |
| C6 | 确定性模式按冻结 PyTorch 契约验收（结果或规定报错） |
| C7 | 前反向禁止 CPU 计算回退；异步提交服从当前 stream |
| C8 | 原地入口遵守视图、版本计数、叶张量限制；`out=` 求导拒绝契约对齐 PyTorch |
| C9 | 重复索引累加顺序按普通模式精度验收，不额外承诺跨核确定性次序 |
| C10 | workspace 峰值策略二选一满足任务书 3.4 节门槛 |

# 可维可测分析

## 精度标准 / 性能标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度（浮点） | 混合容差：fp16 `2^-10`、fp32 `2^-13`、bf16 `2^-7`；元素匹配率 ≥0.99；最大有限绝对误差按任务书 ULP 规则；CPU Golden 用更高精度（fp32/bf16→fp64） | 任务书 3.2 + 混合容差标准 |
| 精度（整数） | 独立整数参考，逐元素完全一致；均值除法/溢出按冻结接口 | 任务书 3.2 |
| 特殊值 | NaN/Inf 位置与 Inf 符号；未命中非有限 self；`include_self=False` 命中初值排除 | 任务书 3.2 |
| 反向精度 | `grad_self`/`grad_src` 任一超限整例失败；覆盖单侧与双侧求导 | 任务书 3.2 |
| 用例规模 | 原生/Torch 各 200 固定 + 800 随机；含 ACC-001/002/003 的 sum/mean×fp32/bf16 | 任务书 3.2 |
| 性能 | 203 条；warmup≥10、正式采样≥30；Kernel 中位倍率 GPU/NPU ≥0.3；报 Event 与 Host E2E 参考 | 任务书 3.3 |
| 内存 | 额外峰值 ≤ max(16 MiB, 1.5×对照)；>500 MiB 存储时峰值或 workspace≤L2 | 任务书 3.4 |
| 设备路由 | `_dispatch_dump_table` + profiler：前反向无 CPU 回退 | 任务书 2.2 / 3.5 |
| 模型集成 | Segment 聚合 FP32/BF16 AMP 约 80 步训练，比对前向、梯度与参数更新 | 任务书 3.5 |

## 兼容性分析

- **接口新增**：ops-sparse 新增两具名符号，不改既有 sparse 向量 Scatter 语义。
- **Torch 共存**：与同批 amax/amin/prod 共享 `scatter_reduce` 注册表；本 PR 只挂接 `sum`/`mean` 分支，其它 reduce 保持原状或兼容占位。
- **公共框架**：若目标分支已有公共分发，合入时复用注册归属，仅补本任务 reduce 分支与测试。
- **行为对齐**：严格对齐 PyTorch 2.10 CPU/CUDA 契约（含报错、空张量、别名、确定性），避免引入私有语义。
)
