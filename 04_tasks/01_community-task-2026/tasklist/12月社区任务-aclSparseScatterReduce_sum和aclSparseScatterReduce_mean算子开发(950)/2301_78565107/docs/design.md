# aclSparseScatterReduce_sum 与 aclSparseScatterReduce_mean（Ascend 950）设计方案

## 需求背景

### 需求来源

12 月社区任务《aclSparseScatterReduce_sum 与 aclSparseScatterReduce_mean 算子开发（950）任务书》及随包 `test_cases/`（含官方 ATK 固定 200 条用例、随机 800 条 YAML、203 条冻结性能清单及 GPU 标杆 CSV）。设备接口与 Ascend C 实现提交至 `cann/ops-sparse`，Torch 后端分发与注册适配提交至 `Ascend/op-plugin`。

官方 `04_tasks/01_community-task-2026/docs/README.md` 索引目前尚未列出 12 月任务编号，本次按任务书完整目录名建立提交目录，不推断任务编号。本文为开发前设计计划，实测精度、性能、内存与评审结论将在 950PR 完成自验后补充，不倒填实测结果。

### 背景介绍

分段求和（`sum`）与分段均值（`mean`）是图神经网络邻居消息聚合、点云稀疏特征汇总和 SegmentModel 分组池化的基础算子。既有环境中 `aten::scatter_reduce.two_out` 在 `mean, include_self=False` 等路径存在回退 CPU 的缺口，难以支撑端到端 NPU 训练。本任务面向昇腾 950（DAV_3510 / 950PR 与 950DT）平台，在 `ops-sparse` 中统一五种归约模式（`sum`、`mean`、`amax`、`amin`、`prod`）的公共 C ABI，交付 `aclSparseScatterReduce_sum` 与 `aclSparseScatterReduce_mean` 两个真实导出的设备接口、Ascend C 融合设备实现及 `op-plugin` 原生 PyTorch 2.10 `scatter_reduce` 前反向后端注册，实现全链路 NPU 执行、零 CPU 回退。

## 需求分析

### 需求描述

#### 1. 公共设备 C ABI（ops-sparse）

本任务与同系列 `amax`/`amin`、`prod` 任务共用同一套张量描述符、上下文句柄、状态码与两段式工作区查询约定，独立导出以下两个具名设备符号（归约模式由符号名决定）：

```cpp
aclSparseStatus_t aclSparseScatterReduce_sum_GetWorkspaceSize(
    aclSparseHandle_t handle, const aclSparseTensorDesc_t* self,
    int64_t dim, const aclSparseTensorDesc_t* index,
    const aclSparseTensorDesc_t* src, bool include_self,
    const aclSparseTensorDesc_t* output, uint64_t* workspaceSize);

aclSparseStatus_t aclSparseScatterReduce_sum(
    aclSparseHandle_t handle, const aclSparseTensorDesc_t* self,
    int64_t dim, const aclSparseTensorDesc_t* index,
    const aclSparseTensorDesc_t* src, bool include_self,
    aclSparseTensorDesc_t* output, void* workspace, uint64_t workspaceSize);

aclSparseStatus_t aclSparseScatterReduce_mean_GetWorkspaceSize(
    aclSparseHandle_t handle, const aclSparseTensorDesc_t* self,
    int64_t dim, const aclSparseTensorDesc_t* index,
    const aclSparseTensorDesc_t* src, bool include_self,
    const aclSparseTensorDesc_t* output, uint64_t* workspaceSize);

aclSparseStatus_t aclSparseScatterReduce_mean(
    aclSparseHandle_t handle, const aclSparseTensorDesc_t* self,
    int64_t dim, const aclSparseTensorDesc_t* index,
    const aclSparseTensorDesc_t* src, bool include_self,
    aclSparseTensorDesc_t* output, void* workspace, uint64_t workspaceSize);
```

逻辑入口严格对应任务书契约 `(handle, self, dim, index, src, include_self, output)`；张量描述符携带 device 数据指针、shape、stride、storage_offset、dtype 与 device 信息，`handle` 携带当前设备与 `aclrtStream`。同时提供合法 `output == self` 原地调用与独立 `output` 调用。

#### 2. PyTorch 2.10 ATen 后端注册（op-plugin）

在 `op-plugin` 中统一承接以下三个原生 ATen 入口的 NPU 后端注册，将 `reduce="sum"` 路由至 `aclSparseScatterReduce_sum`，`reduce="mean"` 路由至 `aclSparseScatterReduce_mean`（并为同系列 `amax`/`amin`/`prod` 预留同一分发归属）：

```text
aten::scatter_reduce.two(Tensor self, int dim, Tensor index, Tensor src, str reduce, *, bool include_self=True) -> Tensor
aten::scatter_reduce.two_out(Tensor self, int dim, Tensor index, Tensor src, str reduce, *, bool include_self=True, Tensor(a!) out) -> Tensor(a!)
aten::scatter_reduce_.two(Tensor(a!) self, int dim, Tensor index, Tensor src, str reduce, *, bool include_self=True) -> Tensor(a!)
```

### 需求拆解

1. 统一五模式 `ops-sparse` 公共头文件、错误码、描述符与工作区协议，交付 `aclSparseScatterReduce_sum` / `aclSparseScatterReduce_mean` 独立导出符号及 Ascend 950 构建体系。
2. 覆盖 `float32`、`bfloat16`（必验）及按冻结 PyTorch 2.10 基线支持的 `float16`、`float64`、整数等合法 dtype；覆盖 0D/1D/2D/高维、正负 `dim`、连续与合法非连续 strided 输入输出、空 `index`、空分组、每列不同索引、高重复长尾索引。
3. 接通函数式、`out=` 与原地三类 Torch 入口及一阶反向（`grad_self`、`grad_src` 独立与联合求导），遵循叶子张量、视图别名、版本计数及 `out=` 求导拒绝契约，全链路无 CPU 计算回退。
4. 通过官方 ATK 固定 200 + 随机 800（原生与 Torch 各一套）、80 步 Segment 聚合 FP32/BF16 AMP 训练、203 条冻结性能用例（逐例前/反向 `GPU/NPU >= 0.3`）及 HBM 额外峰值 / L2（112 MiB）内存门槛。

## 详细设计

### 算子分析

#### 数学公式

对 `index` 中每个有效逻辑坐标 $p = (p_0, \dots, p_{\text{dim}}, \dots, p_{r-1})$，目标坐标 $q$ 满足 $q_k = p_k\ (k \ne \text{dim})$ 且 $q_{\text{dim}} = \text{index}[p]$。令 $S(q) = \{p \mid \text{map}(p) = q\}$，$c(q) = |S(q)|$：

- **前向**：
  - 当 $c(q) = 0$（未命中 / 空分组）：$\text{result}[q] = \text{self}[q]$；
  - 当 $c(q) > 0$：$\text{total}(q) = \sum_{p \in S(q)} \text{src}[p] + \mathbb{I}[\text{include\_self}] \cdot \text{self}[q]$；
    - `sum`：$\text{result}[q] = \text{total}(q)$；
    - `mean`：$\text{result}[q] = \text{total}(q) / (c(q) + \mathbb{I}[\text{include\_self}])$（整数均值按冻结 PyTorch 2.10 截断除法与溢出语义实现）。
- **一阶反向**（合法浮点且 `src.shape == index.shape`，`index` 不求导）：
  - `grad_src[p]`：
    - `sum`：$\text{grad\_src}[p] = \text{grad\_output}[q]$；
    - `mean`：$\text{grad\_src}[p] = \text{grad\_output}[q] / (c(q) + \mathbb{I}[\text{include\_self}])$；
  - `grad_self[q]`：
    - $c(q) = 0$（未命中）：$\text{grad\_self}[q] = \text{grad\_output}[q]$；
    - $c(q) > 0$ 且 `include_self=False`：$\text{grad\_self}[q] = 0$；
    - $c(q) > 0$ 且 `include_self=True`：`sum` 为 $\text{grad\_output}[q]$，`mean` 为 $\text{grad\_output}[q] / (c(q) + 1)$。

#### 支持数据类型、形状与特殊值

- `self`、`src`、`output` dtype 一致，`index` 为 `int64`，所有张量在同一 NPU device。
- 非标量时 `self.dim() == src.dim() == index.dim()`，逐轴满足 `index.size(d) <= src.size(d)`，非归约轴满足 `index.size(d) <= self.size(d)`，`index` 元素落于 `[0, self.size(dim))`；0D 标量与空张量校验顺序对齐 PyTorch 2.10 冻结基线。
- `float32` / `bfloat16` / `float16` 累加采用 FP32（或等效高精度）中间缓冲，避免低精度累加下溢与大误差，写回时按目标 dtype RNE 舍入。
- 特殊值：单组 NaN 正确传播，同号 Inf 保持符号，异号 Inf 相加产生 NaN；`include_self=False` 时被命中位置的 `self`（即使为 NaN/Inf）绝不进入累加；未命中位置的非有限 `self` 原样保留。

### 算子实现

#### Host 侧校验与 Tiling 策略

1. **校验顺序**：先校验 `handle`/stream 有效、指针非空、device 一致，再做 `dim` 归一化（支持负轴）与越界检查、dtype 兼容检查、`index`/`src`/`self`/`output` 维数和形状约束、输出内部重叠与非法别名检查；若 `index.numel() == 0`，仅在非原地且 `output != self` 时执行设备端复制，避免启动多余归约核。
2. **维数折叠与坐标编码**：对任意 ND strided 张量，将 `dim` 以外的连续维度在满足步长线性条件时尽量折叠，通用非连续路径保留 `(shape, stride)` 数组传给核侧通过 `int64` 步长偏移寻址，不强制先物化全量连续副本，严控额外 HBM 峰值。
3. **Ascend 950（DAV_3510）分核与路由策略**：
   - 查询当前设备核数与 L2 容量（实机通过 `ACL_DEV_ATTR_L2_CACHE_SIZE` 获取，950PR 参考值 112 MiB），按 `(src_numel, self_numel, dim_len, layout)` 动态决策 `tilingKey` 与启动核数：
     - **Path A（小/中规模及高分散随机索引 — 950 SIMT 融合核）**：利用 Ascend 950 原生 SIMT 线程级细粒度随机访存与硬件原子累加能力，将 `self` 初始化/保留、FP32 累加缓冲、每输出位置命中计数 `count(q)` 与最终 `mean` 除法 / `include_self=False` 掩码融合在极少（1–2 个）设备 kernel 内完成，大幅削减 P-001（GPU 23.6 µs）这类小规模多 kernel 启动延迟。
     - **Path B（行内归约 / 最后维或大外维分组 — 分切片局部归约核）**：针对 P-003（`[2048, 4095] -> [2048, 257], dim=1`）这类每个外层切片独立且 `self.size(dim)` 可驻留片上共享缓冲/UB 的场景，单块/单核独占一条或多条外层切片，在片上完成局部分组累加与计数后一次写回 GM，彻底消除 GM 原子竞争与工作区 HBM 流量。
     - **Path C（极端长尾热点冲突 — 分块局部聚合 + 合并核）**：针对 P-002（`[65536, 64] -> [4096, 64], dim=0` 少数热点桶收到大量重复索引）场景，采用线程束/块内局部规约（或分段预聚合）后再写回全局累加器，避免数万线程同时争抢同一原子地址导致串行化；同时保持确定性开关开启时可切换无竞争确定性路径或遵循冻结 PyTorch 确定性契约。

#### Kernel 侧与一阶反向设计

- **前向融合流**：
  1. 当 `include_self=False` 时，累加缓冲初始化为 0，并同步维护紧凑的 `int32` 计数缓冲 `count(q)`（仅在需要区分 `count==0` 与 `count>0` 或计算 `mean` 时分配；`sum + include_self=True` 且 FP32 连续场景可直接原位累加到 `output`，实现近零 workspace！）。
  2. 核内通过 `int64` 计算 strided 偏移读写 `index[p]` 与 `src[p]`，在核内执行索引合法性防越界保护（必要时按契约报告越界错误），将 `src[p]` 升至 FP32 累加并对 `count[q]` 原子递增。
  3. 收尾阶段单核/单线程遍历输出位置 `q`：若 `count[q] == 0`，写入 `self[q]`（保持原值与非有限位语义）；若 `count[q] > 0`，对 `sum` 写入 `acc[q]`（`include_self=True` 加 `self[q]`），对 `mean` 除以 `count[q] + int(include_self)` 后按 RNE 写回目标 dtype。
- **一阶反向 NPU 全链路**：
  - 复用 PyTorch Autograd 契约并检查所有依赖算子（`gather`、`scatter_add`、掩码与除法）在 950PR 上的实际 NPU 路径；针对 `mean` 反向和 `include_self=False` 命中清零掩码提供低开销融合/专用设备反向内核（单次计算 `count(q)` 与 `grad_self`/`grad_src`），保证 P-001/P-002/P-003 反向耗时稳居 GPU 0.3× 门槛以上且 0 CPU 回退。

#### Torch 后端注册与生命周期管理

- 通过 `op-plugin`（以及独立可加载验收注册模块）将 `aten::scatter_reduce.two`、`aten::scatter_reduce.two_out`、`aten::scatter_reduce_.two` 注册至 `PrivateUse1` / `NPU` 分发键。
- 严格遵守：`two_out` 正确处理 `out` resize、stride、重叠检测、返回原 `out` 对象及 `requires_grad` 报错拒绝；`_.two` 正确触发版本计数递增、叶张量与视图原地保护以及反向前所需张量保存；异步提交绑定调用线程当前 NPU 设备与 `c10_npu::getCurrentNPUStream()`，workspace 生命周期交由当前流异步内存池管理，支持非默认 stream 与多流并发。

#### 内存与工作区控制

- `sum + include_self=True`（FP32）：workspace 为 `0` 字节（直接输出累加）。
- `sum + include_self=False` / `mean` / BF16 升精度：workspace 仅包含必要的 FP32 累加缓冲与 `int32` 计数缓冲，规模为 $O(\text{self.numel()})$（与 `src.numel()` 无关，远小于输入总存储）；对于片上局部归约路径（Path B）工作区为 0。
- 对超过 500 MiB 的大输入用例，额外峰值远低于 `max(16 MiB, 1.5 × GPU 额外峰值)` 且可按 `self` 沿外维分片把工作区严格限制在 `min(112 MiB, ACL_DEV_ATTR_L2_CACHE_SIZE)` 以内，满足任务书 §3.4 内存双路验收标准。

### 支持硬件

| 硬件平台 | 架构代际 | 本次自验证计划 |
| --- | --- | --- |
| Ascend 950PR | DAV_3510 (arch35) | 正式功能、ATK 精度、203 条性能、内存与 80 步训练全量实测 |
| Ascend 950DT | DAV_3510 (arch35) | 保持二进制与接口架构兼容；未实测部分如实标注 |

### 算子约束限制

- `index` 仅支持 `int64`（其余按冻结 PyTorch 2.10 支持情况表核对与拒绝）；索引越界、非法 `dim`、非法 `reduce`、非法重叠输出及非法原地修改均按框架契约显式报错。
- 并行浮点累加顺序可能导致末位舍入差异，常规模式满足混合容差标准；确定性模式按冻结 PyTorch/torch_npu 契约验证。

## 可维可测分析

### 精度与边界验证

| 验收项 | 覆盖范围与验收标准 | 标准来源 |
| --- | --- | --- |
| 原生接口 ATK 精度 | `accuracy_fixed_200.json`（固定 200）+ `accuracy.yaml`（现场随机 800），通过 `python -m atk case/task` 执行，对照独立 FP64/整型 CPU Golden | 任务书 §3.2、混合容差标准 |
| Torch 接口 ATK 精度 | `torch_accuracy_fixed_200.json`（固定 200）+ `torch_accuracy.yaml`（现场随机 800），覆盖函数式/`out=`/原地、单独与联合 `grad_self`/`grad_src` | 任务书 §3.2 |
| 混合容差阈值 | FP32：`atol=rtol=2^-13`，匹配率 ≥ 0.99，最大有限绝对误差 ≤ `max(1e-2, 32*ULP)`；BF16：`2^-7` / `max(1e-1, 32*ULP)`；FP16：`2^-10`；FP64：`2^-24`；整型逐元素完全一致 | 任务书 §3.2 |
| 代表场景 | ACC-001（`[1024,32]->[32,32]` 分段聚合与空组）、ACC-002（`[513,17]->[41,17]` 每列独立索引与正负轴）、ACC-003（`[37,129]->[37,23]` 行内非连续与特殊值） | 任务书 §3.2 |
| 特殊值与反向 | 单组 NaN、同/异号 Inf、未命中非有限 `self`、被排除非有限 `self`、`out=` 求导拒绝、非叶子原地求导与版本计数 | 任务书 §2.1 / §3.2 |
| 模型集成训练 | Segment 聚合模型 FP32 与 BF16 AMP 各 80 步训练，独立比对前向、输入梯度与参数更新，留存 loss 与有限梯度证据 | 任务书 §3.5 |

### 性能与内存验收

- **性能标准**：运行冻结 203 条 `official_performance.json`（含 P-001 FP32 mean 23.58/26.34 µs、P-002 BF16 sum 246.00/22.43 µs、P-003 FP32 mean 271.69/287.38 µs 及 200 条扩展），单次调用关联全部设备 kernel 求和，预热 ≥ 10 次、正式采样 ≥ 30 次取中位数，逐例满足前向与适用反向 `GPU Kernel 中位数 / NPU Kernel 中位数 >= 0.3`，并附加与等价 NPU 小算子组合的对比及 profiler 无 CPU 回退证据。
- **内存标准**：全规模核对输入就绪基线、实际峰值与额外峰值，满足 `NPU 额外峰值 <= max(16 MiB, 1.5 × GPU 额外峰值)`；物理 I/O > 500 MiB 专项通过 `--memory-only` 验证 `NPU 真实峰值 <= 1.5 × GPU` 或 `workspace <= min(112 MiB, ACL_DEV_ATTR_L2_CACHE_SIZE)`，提交 `ACL_DEV_ATTR_L2_CACHE_SIZE` 原始字节数与完整分配追踪。

### 兼容性分析

本任务首次统一五种 `aclSparseScatterReduce_*` 公共 C ABI 与 `op-plugin` 的 `aten::scatter_reduce` NPU 分发归属，保持与既有 `op-plugin` 路径向后兼容；后续 `amax`/`amin` 与 `prod` 任务直接复用同一 C ABI 与分发注册框架，避免重复注册冲突。
