# aclSparseScatterReduce_sum / aclSparseScatterReduce_mean 算子设计文档（950）

# 需求背景（required）

## 需求来源

- 任务名称/批次：12 月社区任务「aclSparseScatterReduce_sum 与 aclSparseScatterReduce_mean 算子开发（950）」。
- 合入目标仓：[cann/ops-sparse](https://gitcode.com/cann/ops-sparse)（设计文档 MR 提交至 [cann/cann-ops-competitions](https://gitcode.com/cann/cann-ops-competitions) 对应任务目录；Torch 适配提至 [op-plugin](https://gitcode.com/Ascend/op-plugin)，通用融合算子需要时提 [ops-nn](https://gitcode.com/cann/ops-nn)）。
- 验收流程：官方 ATK（`atk case` / `atk task`），原生 + Torch 双套件（固定 200 + 随机 800）、203 条冻结性能清单、内存三口径报告，全部在 950PR 正式验收。
- 版本基线：950PR + CANN `9.2.0-beta.2` + torch_npu `2.10.0.post6` + 对应 PyTorch 2.10 构建；对标语义冻结 PyTorch 2.10 CPU 参考及公开接口契约。

## 背景介绍

### 算子功能定位

对标 PyTorch 原生 `torch.scatter_reduce` 的 `reduce="sum"` 与 `reduce="mean"` 分支：按 `index` 将 `src` 分组求和 / 求均值写入 `self` 沿 `dim` 轴的目标位置，覆盖两种 `include_self`、函数式 / `out=` / 原地三类入口，并交付适用浮点输入的一阶反向。典型场景：SegmentModel 分组特征聚合、GNN 邻居消息累加与按度归一化。

本任务同时负责统一五种归约模式的 ops-sparse 公共设备接口约定、op-plugin 分发归属与三类 Torch 入口：`sum`/`mean` 经各自具名设备入口执行。

### 业界对标

- ATen 算子：`aten::scatter_reduce.two` / `.two_out` / `_.two`，`reduce` 字符串由 Torch 适配层路由。
- 一阶反向：`sum` 的 `grad_src[p] = grad_output[q]`；`mean` 的 `grad_src[p] = grad_output[q]/(count(q)+int(include_self))`；未命中位置 `grad_self` 保留上游梯度，命中且 `include_self=False` 时置零，命中且 `include_self=True` 时 `sum` 直接传递、`mean` 除以 `count(q)+1`。复用 PyTorch Autograd 契约（scatter_add、gather、计数、除法、初值梯度掩码）。
- 任务书记录的参考组合（950PR 实测过前向与 `grad_src` 复核）：设备侧 `index_add` 求和 → 计数 → `RealDiv` 相除，profiler 采集到 IndexAdd 与 RealDiv 设备任务；该组合可作为语义对照基线。

### 工程形态

- 工程模式：ops-sparse 公共接口（统一张量描述 + handle/stream + workspace 查询）+ Ascend C 实现（小算子组合或融合内核二选一；新增通用融合算子按任务书第 5 节提交 ops-nn）。
- 代码落位（计划）：公共声明与导出符号入 `include/cann_ops_sparse.h`；host/kernel 落 ops-sparse 对应 scatter 归约目录 `arch35` 子目录。
- 仓内近亲：与 amax/amin/prod 同族共享索引寻址、分组与反向骨架；`sum` 可复用设备归约与 `scatter_add`，`mean` 复用计数与除法。

### 接口规格

```text
aclSparseScatterReduce_sum(handle, self, dim, index, src, include_self, output)
aclSparseScatterReduce_mean(handle, self, dim, index, src, include_self, output)
```

五个归约入口（同族 amax/amin/prod/sum/mean）采用同一 ABI 约定，具体归约由设备符号名确定。`output` 为调用方可写张量，输出元数据与 `self` 相符；临时空间提供可查询的大小与生命周期约定。

| 参数 | 参数含义 | 数据类型 | 支持数据类型 | 约束 | 形状 | 非法值行为 |
| --- | --- | --- | --- | --- | --- | --- |
| self | 初值与空分组保留值；原地 I/O | Tensor | 冻结版本每模式合法 dtype（float32、bfloat16 必测） | 与 src 同 dtype | 冻结接口规则维数 | 非法 dtype/维数/设备/布局报错 |
| dim | 归约输出轴 | int 属性 | int64 标量 | 非标量 `[-self.dim(), self.dim()-1]`，零维按冻结规则 | scalar | 越界轴报错 |
| index | 输出轴索引 | Tensor | int64 | 值域 `[0, self.size(dim))`；逐轴 ≤ src，非归约轴 ≤ self | 与 self 同维 | 非法 dtype/shape/越界报错 |
| src | 被聚合源数值 | Tensor | 与 self 相同 | 覆盖 index 有效区域 | 与 self 同维 | 元数据不符报错 |
| reduce | 选择设备接口 | str 属性 | 字符串 | `"sum"` / `"mean"` | scalar | 非法值按冻结契约报错 |
| include_self | 命中位置是否含初值 | bool 属性 | bool | True/False | scalar | 非法类型框架拒绝 |
| out | out= 目标 | Tensor | 与 self 相同 | 合法 strided；调整/别名按冻结版本 | 匹配或调整到 self.shape | 重叠/别名不允许时报错 |
| handle | 库上下文与执行流 | handle | 公共类型 | 与张量设备一致 | scalar | 无效按公共错误码返回 |
| grad_self / grad_src | 反向输出 | Tensor | 对应输入梯度 dtype | 一阶反向公式 | self.shape / src.shape | 缺失或超限判失败 |

### 数学公式

对 `index` 每个有效位置 `p`，输出位置 `q` 除 `dim` 外坐标与 `p` 相同、`dim` 轴坐标为 `index[p]`，`S(q)` 为映射集合，`count(q)=|S(q)|`：

```text
count(q) = 0:  result[q] = self[q]
count(q) > 0:  total(q) = sum(src[p] for p in S(q))
               if include_self: total(q) += self[q]
               sum:  result[q] = total(q)
               mean: result[q] = total(q) / (count(q) + int(include_self))
```

空 `index` 时输出与 `self` 相等；未命中位置保留 `self` 原值；负索引按接口规则报错。

# 需求分析（required）

## 需求描述

以 Ascend C 在 950（arch35）实现 `aclSparseScatterReduce_sum` / `_mean` 两个真实导出接口与 Torch sum/mean 分支后端：float32/bfloat16 必测、合法高维与非连续输入输出；FP32 或精度等效累加；前向与一阶反向全程 NPU 执行；精度按 float64 独立 CPU Golden 混合容差验收，性能逐例 `GPU/NPU Kernel 中位 >= 0.3`，内存额外峰值 ≤ `max(16 MiB, 1.5 × GPU 对照)` 或 workspace ≤ L2 112 MiB。

## 需求拆解

| # | 必须回答 | 本算子结论 |
| --- | --- | --- |
| 1 | 数学定义与可复用代数量 | 分组求和 / �和除计数；反向为常数缩放的 scatter（sum 恒等、mean 除计数），复用分组寻址与 scatter_add 骨架 |
| 2 | 接口原型 | 双设备入口各固定一种归约（§2.3）；与同族 prod/amax/amin 共用 ABI |
| 3 | 参数规格 | 见接口规格固定表；负索引报错；整数均值除法/舍入/溢出按冻结接口核对 |
| 4 | 支持数据类型 | float32、bfloat16 必测；冻结范围内其他 dtype 按模式补齐；整数逐元素全等 |
| 5 | 目标芯片与 arch 映射 | 950PR/950DT（arch35），L2 标称 112 MiB |
| 6 | 精度要求 | 混合容差（float32 `atol=rtol=2^-13` 等，任务书 §3.2）；CPU 参考升 float64 |
| 7 | 性能预期 | 203 条逐例前向与反向 `GPU/NPU >= 0.3`（任务书 §3.3） |
| 8 | 代码架构选型 + 可行性 | Ascend C 融合内核（单 pass 完成求和+计数+除法，省中间张量）；备选 index_add+count+div 小算子组合（任务书记录已复核前向与 grad_src）；已排除 Host 侧分组预处理（D2H 同步） |
| 9 | 评测来源 | 官方 ATK + float64 独立 CPU Golden + GPU（PyTorch 2.10.0 cu126）标杆实测 + Segment 聚合 80 步训练集成验证 |

# 详细设计（required）

## 算子分析

### 数学公式

前向见上文规则。一阶反向（有限值，`src.shape == index.shape`）：`sum` 模式 `grad_src[p] = grad_output[q]`，`grad_self[q] = grad_output[q]`（命中且 include_self）或 0（命中且 include_self=False）或上游梯度（未命中/空组）；`mean` 模式除以 `count(q)+int(include_self)`。

### 支持数据类型

| 类别 | 范围 | 说明 |
| --- | --- | --- |
| 值类型 | float32、bfloat16 必测；冻结范围其余 dtype 逐模式补齐 | 整数按冻结接口处理舍入与溢出，逐元素完全一致 |
| 索引类型 | int64 | 值域 `[0, self.size(dim))` |
| 梯度类型 | 对应输入梯度 dtype | 仅固定 PyTorch 允许求导的输入 |

### 支持形状

- 冻结接口规则支持的维数与形状：空输入、1、幂次与幂减一、非方阵、合法标量与零维边界、正负 `dim`、连续与合法非连续视图。
- 代表场景：`src/index=[1024,32]、self=[32,32]、dim=0`；`[513,17]/[41,17]` 每列不同索引；`[37,129]/[37,23]、dim=1/-1` 行内归约。

## 算子实现

### 实现方案

#### 总体架构与数据流

```text
Torch 适配层（Dispatcher）
  aten::scatter_reduce.two / .two_out / _.two
    → reduce=="sum"|"mean" 路由 → 参数/别名/版本计数/当前流检查
        ↓
C API / Host（Validate + Tiling + Launch）
  handle 与元数据校验 → dim 规范化 → 形状/别名检查 → workspace 查询 → 异步下发
        ↓
Device Kernel（Ascend C, arch35，融合内核）
  前向：output 初始化（← self 或别名）→ 组内 FP32 累加 + 计数 → mean 再除以 count(+1)
  反向：grad_src 直接缩放回散（sum 恒等 / mean 除计数）+ grad_self 掩码
```

#### host 侧设计

**分核策略**：按 index 元素均分（余数给前 rem 核），小规模收缩核数；空 index 不启动归约核；初始化路径按 `selfNumel` 均分。同一目标位置被多核命中的情况通过「按目标位置划归唯一核」或原子加避免双计——Host 不读索引内容，划归策略在 kernel 内按地址哈希完成。

**数据分块和内存优化策略**：

- 连续布局 `DataCopy` 大块搬入 UB；BF16 输入升 FP32 累加（FP32 或精度等效累加，任务书 §2.1），写回按目标 dtype。
- 融合内核把求和、计数、除法合一，省去中间 total/count 张量的 GM 往返；workspace 仅存非连续连续化缓冲与反向掩码，最大验收规模 ≤ 112 MiB（L2 路线备案）。
- `out=` 支持合法非连续输出；原地合法别名跳过初始化拷贝。

**tilingkey 规划策略**：

| tilingKey | 条件 | 行为 |
| --- | --- | --- |
| CONTIG / STRIDED | 关键轴是否连续 | 紧凑寻址 vs 通用线性化寻址 |
| MODE_SUM / MODE_MEAN | 归约模式（或分入口省略） | 是否执行除法 |
| INCLUDE_SELF_0/1 | include_self | 初值参与与分母 +1 |
| DTYPE_* | FP32/BF16/… | 累加精度与写回 |
| EMPTY_INDEX | indexNumel==0 | 短路返回 |

**数据检测**（对齐任务书 §2.4）：handle/stream → 描述非空 → dtype/device 一致 → dim 规范化（含负轴与零维）→ 形状约束与索引值域 → out= 调整/别名/重叠 → 资源不足与异步异常按公共错误码。

#### kernel 侧设计

Init：绑定 GM 指针与 TilingData，计算本核区间。Process：

1. CopyIn：搬入本 tile 的 index、src，必要时搬入 self/output 片段。
2. Compute（前向）：逐元素线性化寻址分组；FP32 累加器累积 `total(q)` 与 `count(q)`；`mean` 模式收尾除以 `count(q)+int(include_self)`；空分组保留 `self`。
3. CopyOut：按目标 dtype 写回 output tile。
4. 反向：`grad_src = grad_output[q] / (count(q)+int(include_self))^{mean}` 回散到各 `p`；`grad_self` 按命中/未命中与 include_self 掩码赋值；反向依赖的 scatter_add、gather、计数、除法、掩码均在 NPU 执行并逐一 profiler 取证。

```mermaid
flowchart TD
    A[Host Validate + Tiling] --> B{indexNumel == 0?}
    B -->|是| C[output=self, 返回]
    B -->|否| D[Init: 绑定 GM/本核区间]
    D --> E[CopyIn: index/src tile]
    E --> F[Compute: FP32 累加+计数, mean 除法]
    F --> G[CopyOut: 按 dtype 写回]
    G --> H{反向?}
    H -->|是| I[grad_src 缩放回散 + grad_self 掩码]
    H -->|否| J[异步返回]
    I --> J
```

重复索引累加次序的末位差异按普通模式精度验收；确定性模式按冻结 PyTorch 契约给出确定性设备结果或规定报错。

#### 性能优化要点（终态）

| 优化项 | 预期效果 |
| --- | --- |
| 融合内核单 pass 求和+计数+除法 | 相比 index_add+count+div 组合减少 kernel 数与中间 GM 分配 |
| FP32 累加器常驻 UB | 长尾重复索引场景免反复读写 GM |
| 反向常数缩放直散 | sum 反向近恒等拷贝（P-002 反向 GPU 22.4 µs 量级），避免整图重算 |
| double buffer | 隐藏搬运流水 |

未实测数字（上表为设计目标，未在本机实测）；与等价 NPU 小算子组合的 kernel 数/耗时/临时分配对比在开发阶段补齐实测。

## 支持硬件

| 支持的芯片版本 | 涉及 |
| --- | :---: |
| Ascend 950PR / 950DT（arch35/DAV_3510） | √ |
| Atlas A2/A3 | 本任务不交付 |

## 算子约束限制

1. 正式接口名固定为 `aclSparseScatterReduce_sum`、`aclSparseScatterReduce_mean`，与声明、导出、文档一致。
2. `include_self=False` 只排除命中位置的初值；空分组保留原 `self`。
3. 负索引按接口规则报错；索引越界、非法 dim、重叠输出按契约拒绝。
4. `out=` 仅前向；启用梯度记录且输入需要梯度时按 PyTorch 报错契约。
5. 前反向均在 NPU 执行（`_dispatch_dump_table` + profiler 取证，无 CPU 回退）。
6. 原地入口遵循视图、版本计数、保存梯度输入与叶张量限制。
7. workspace 走 L2 路线时不超过设备查询的 L2 容量（标称 112 MiB）。

# 可维可测分析

## 精度标准/性能标准

### 精度验收标准

| 输出 dtype | 混合容差 | 元素匹配率 | 最大有限绝对误差 |
| --- | --- | --- | --- |
| float16（支持时） | `atol=rtol=2^-10` | ≥0.99 | ≤max(1e-1, 32*ULP(g_low)) |
| float32 | `atol=rtol=2^-13` | ≥0.99 | ≤max(1e-2, 32*ULP(g_low)) |
| bfloat16 | `atol=rtol=2^-7` | ≥0.99 | ≤max(1e-1, 32*ULP(g_low)) |
| float64（支持时，任务补充） | `atol=rtol=2^-24` | ≥0.99 | ≤max(1e-10, 32*ULP(g_low)) |

依据：[混合容差标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)。CPU Golden 升 float64 独立分组计算；整数逐元素全等；ACC-001 分段特征聚合（含空分组）、ACC-002 每列不同索引（防只取 `index[:,0]`）、ACC-003 行内归约与非连续视图；特殊值覆盖单组 NaN、同号/异号 Inf、未命中非有限 self、被排除初值；BF16 梯度用升精度 Golden 并记录累加次序影响。

### 性能验收标准

- 冻结 203 条于 `test_cases/official_performance.json`；逐例前向与适用反向 `GPU_kernel_median / NPU_kernel_median >= 0.3`。
- 预热 ≥10、采样 ≥30 取中位；图构建置于反向计时外；另报正反向合计与 Host 端到端时间。
- 代表用例：P-001 mean FP32 分段聚合（前向 GPU 23.6 µs）；P-002 sum BF16 长尾重复索引；P-003 mean FP32 大规模行内非幂长度。
- 集成验证：Segment 聚合 FP32、BF16 AMP 80 步训练，独立比对前向、输入梯度与参数更新。

### 内存验收标准

- 额外峰值 ≤ `max(16 MiB, 1.5 × GPU 对照额外峰值)`；物理存储 >500 MiB 时满足峰值 ≤ GPU×1.5 或 workspace ≤ 112 MiB（L2）路线之一。
- workspace 公式计入归约计数数组、FP32 累加缓冲、转换副本及内部临时；报告 baseline/peak/extra 三口径与资源回收检查。

## 兼容性分析

1. 与 scatter 归约族既有目录/符号隔离；五个入口统一 ABI，跨模式回归覆盖共享分发。
2. Torch 注册挂 op-plugin 既有 scatter_reduce 后端；公共框架未合入时随本任务交付可加载注册。
3. 公共 ABI、错误码、stream 约定与 ops-sparse 一致，验收工程可独立运行；环境已知问题（`two_out` 在 mean+include_self=False 模型路径回退 CPU）按完整任务范围重新验证逐元素索引、grad_self 与前后向设备执行。
4. 兼容回归绑定 950PR + CANN 9.2.0-beta.2 + torch_npu 2.10.0.post6 + 固定 PyTorch 构建。

## 测试与验收方案

| 项 | 内容 |
| --- | --- |
| 功能/精度 | ATK `atk case`/`atk task`；float64 独立 CPU Golden；原生 + Torch 双套件 |
| 反向 | `torch.autograd.grad` 仅 self / 仅 src / 同时；未命中/空 index 恒等关系；profiler 证明 NPU |
| 性能 | 203 条 + GPU CSV 对照；Kernel 主口径、Event 参考；融合内核对比等价小算子组合 |
| 内存 | baseline/peak/extra；分配追踪或 workspace/L2 证据 |
| 集成 | Segment 聚合 80 步训练（FP32/BF16 AMP），loss/梯度/参数更新证据 |
| 交付件 | `task_submission/` 自验证说明、精度/性能/内存报告与日志 |
