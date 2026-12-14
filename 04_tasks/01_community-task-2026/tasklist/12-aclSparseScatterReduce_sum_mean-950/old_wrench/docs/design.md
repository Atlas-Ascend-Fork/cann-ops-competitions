# aclSparseScatterReduce_sum / aclSparseScatterReduce_mean 算子设计文档

# 需求背景（required）

## 需求来源
- 任务：12月社区任务-aclSparseScatterReduce_sum 与 aclSparseScatterReduce_mean 算子开发（950）（任务书 `aclSparseScatterReduce_sum_mean_950_task_doc.md`）。
- 合入目标仓与目录：[ops-sparse](https://gitcode.com/cann/ops-sparse)（设备接口声明、导出、实现与测试）+ op-plugin（Torch 适配至既有 `scatter_reduce` 后端与注册配置）+ [ops-nn](https://gitcode.com/cann/ops-nn)（如需新增通用融合算子的 ACLNN 接口）。
- 验收流程：ATK 原生接口与 Torch 接口各两套精度（各固定 200 + 随机 800，float64 CPU Golden）+ 203 例性能（PyTorch 2.10.0 cu126 原生 `scatter_reduce` GPU 基线）+ 内存判据；950PR 正式验收（任务书 §3.1，环境 CANN 9.2.0-beta.2 / torch_npu 2.10.0.post6）。
- 本任务同时负责统一五种归约模式的 ops-sparse 公共设备接口约定、op-plugin 分发归属和三类 Torch 入口。

## 背景介绍

### 算子功能定位
- 一句话：对标 PyTorch `torch.scatter_reduce` 的 `reduce="sum"` / `"mean"` 两模式——对 `index` 每个有效位置 p，把 `src[p]` 散射到 `dim` 轴坐标 `index[p]` 的输出位置做求和/均值归约；覆盖两种 `include_self`、函数式 / `out=` / 原地三类入口与适用浮点输入的一阶反向。
- 核心语义（任务书 §2.1 逐字规则）：

  ```
  对输出位置 q，S(q) = 映射到 q 的位置集合，count(q)=|S(q)|：
  count(q) = 0:  result[q] = self[q]
  count(q) > 0:  total(q) = sum(src[p] for p in S(q))
                 if include_self: total(q) += self[q]
                 sum:  result[q] = total(q)
                 mean: result[q] = total(q) / (count(q) + int(include_self))
  ```

### 业界对标
- PyTorch 2.10.0 原生 `aten::scatter_reduce.two` / `.two_out` / `.two_` 的 sum/mean 分支（CPU 契约冻结该版本；反向复用 `scatter_reduce_backward` 及 scatter_add、gather、计数、除法、初值梯度掩码）。
- 语义差异点：`reduce` 字符串由 Torch 适配路由到 `aclSparseScatterReduce_sum` / `aclSparseScatterReduce_mean` 两个具名设备入口；整数均值的除法、舍入与溢出按冻结接口核对；环境已验证 `scatter_reduce.two_out` 的 `mean, include_self=False` 模型路径在设备侧以 index_add 求和 + 计数再相除组合通过（profiler 采到 IndexAdd 与 RealDiv 设备任务），正式交付按完整范围验证逐元素索引、`grad_self` 与前后向设备执行。

### 工程形态
- 工程模式：两个真实导出的公共设备接口（统一张量描述符/状态码/handle-stream/workspace 约定，五个归约入口同一 ABI）+ ATen NPU 后端注册（sum/mean 分支）+ 一阶反向依赖设备实现（求和、计数、除法、空分组处理）。
- 代码落位：ops-sparse 对应 scatter 归约目录；op-plugin 既有 `scatter_reduce` 后端注册；如新增通用融合算子按 §5 提交 ops-nn 并注明仓间依赖。
- 仓内近亲：`sparse/scatter`（散射寻址与 index 校验骨架）；scatter_reduce 家族其余已合入模式（amax/amin/prod 等公共注册框架，统一维护注册归属，本任务只增 sum/mean 分支）。

### 接口规格
- 设备接口逻辑参数序列（公开 C 类型与所有权在统一头文件定义）：

```text
aclSparseScatterReduce_sum(handle, self, dim, index, src, include_self, output)
aclSparseScatterReduce_mean(handle, self, dim, index, src, include_self, output)
```

- 参数规格固定表（官方栏目，任务书 §2.4）：

| 参数 | 参数含义 | 数据类型 | 支持数据类型 | 约束 | 形状 |
|---|---|---|---|---|---|
| self / input | 初值与空分组保留值 | Tensor | 冻结版本每模式合法 dtype（含 float32、bfloat16） | strided ND，合法非连续视图；原地入口为输入输出 | 固定版本接口规则支持的维数 |
| dim | 归约输出轴 | int（int64 标量） | — | 非标量 `[-rank, rank-1]`；零维按冻结规则；越界报错 | 标量 |
| index | 输出轴索引 | Tensor | int64 | 同维；`index.size(d)<=src.size(d)`、非归约轴 `<=self.size(d)`；值域 `[0,self.size(dim))`；负索引报错 | 与 self 同维 |
| src | 被聚合源数值 | Tensor | 与 self 相同 | 覆盖 index 有效区域；逐元素匹配 | — |
| reduce | Torch 属性 | str | "sum"/"mean" | 其他值按冻结契约报错 | 标量 |
| include_self | 命中位置是否含初值 | bool | True/False | 两种均支持 | 标量 |
| out | out= 目标 | Tensor | 与 self 相同 | 合法 strided；内部重叠/不允许别名报错；按规则匹配或 resize | self.shape |
| handle | 库上下文与执行流 | handle | 公共类型 | 与张量设备一致 | 标量 |
| grad_output | 反向输入 | Tensor | 输出梯度契约 | 常规有限值 + 专项 | self.shape |
| grad_self / grad_src | 反向输出 | Tensor | 对应梯度 dtype | 冻结一阶反向公式；缺失或超限判失败 | self.shape / src.shape |

### 数学公式
- 前向：分组求和/均值（§核心语义）。
- 一阶反向（`src.shape==index.shape`，index 不求导，有限值）：`sum` 的 `grad_src[p]=grad_output[q]`；`mean` 的 `grad_src[p]=grad_output[q]/(count(q)+int(include_self))`。未命中位置 `grad_self` 保留上游梯度；命中且 include_self=False 时 `grad_self=0`；命中且 include_self=True 时 sum 直接传递、mean 除以 `count(q)+1`。超出合法反向范围按框架错误语义。

# 需求分析（required）

## 需求描述
- 用 Ascend C（或设备算子组合）实现 sum/mean 前向（三类入口）与一阶反向，全部 NPU 执行（profiler 证明无 CPU 回退）；原生与 Torch 接口各 ATK 200+800 全过（整数逐元素精确、浮点按混合容差），203 例前向/反向 kernel 中位倍率 ≥0.3，NPU 额外内存峰值 ≤ max(16 MiB, 1.5×GPU)。

## 需求拆解（必须回答表）

| # | 必须回答 | 本算子结论 |
|---|---|---|
| 1 | 数学定义与可白嫖的代数量 | 分组求和 + 计数归一化；sum/mean 共享散射分组与累加骨架（mean 仅多一步除以 count+include_self）；反向 sum 即 scatter_add、mean 多计数除法——复用 PyTorch Autograd 契约 |
| 2 | 接口原型 | 两个具名设备入口 + 三个 ATen 注册分支；reduce 由适配层映射 |
| 3 | 参数规格 | index int64 越界/负索引/dtype/device 契约报错；dim 合法正负轴；out 重叠/别名契约；空 index 输出恒等 self、`grad_self=grad_output` |
| 4 | 支持数据类型 | FP32、BF16 必测（FP32 或精度等效累加，输出按目标 dtype 写回）；其他冻结范围合法 dtype 逐项；float64 反向补充 2^-24 |
| 5 | 目标芯片与 arch 映射 | Ascend 950PR/950DT → arch35（AIV 向量核） |
| 6 | 精度要求 | FP32 `atol=rtol=2^-13`、BF16 `2^-7`、FP16 `2^-10`（匹配率 ≥0.99、max_err≤max(1e-2/1e-1, 32ULP)）；float64 补充 2^-24；整数逐元素一致；NaN/±Inf/被排除非有限 self 单列（§3.2） |
| 7 | 性能预期 | 203 例前向与适用反向分别 kernel 中位倍率 ≥0.3（P-001 前向 23.6µs / P-002 前向 246.0µs / P-003 前向 271.7µs，§3.3） |
| 8 | 代码架构选型 + 可行性 | Ascend C 融合内核（散射分组→UB 累加/计数→写出单 kernel；反向 scatter_add+计数除法）；环境已验证 index_add+RealDiv 组合路径可作为算子组合兜底；已排除：CPU 回退（验收明令禁止） |
| 9 | 评测来源 | ATK（原生 + Torch 各两套）、msprof op_summary（203 例前后向分测）、分配追踪（内存）+ Segment 80 步训练集成检查 |

# 详细设计（required）

## 算子分析

### 数学公式
- 前向与反向公式同上（§背景介绍）；`include_self=False` 只排除命中位置的初值；空分组保留原 self。

### 支持数据类型
- 前向：FP32/BF16 必测 + 冻结范围合法 dtype（含整数——均值除法/舍入/溢出按冻结接口）；index int64。
- 反向：浮点梯度 dtype；BF16 梯度用升精度 Golden并记录重复累加次序影响。
- 非连续合法视图按 stride 逐元素寻址；必要连续化/转换纳入性能与内存口径。

### 支持形状
- 同维 self/index/src；非归约轴各切片独立索引（防止只取 index[:,0]）；空输入、1、幂次/幂减一、非方阵、非连续视图；单分组、全分散、重复、长尾、空分组索引分布。

## 算子实现

### 实现方案

#### 总体架构与数据流
- 前向融合单 kernel（谓词/模式模板：sum/mean）：散射寻址（复用 scatter 骨架）→ 组内 UB 累加（FP32 或精度等效累加，include_self 以 self[q] 作初值）→ mean 除以 count(q)+int(include_self) → 按目标 dtype 写回；count(q)=0 直写 self[q]。
- 反向：sum 走 scatter_add 依赖（grad_src=grad_output散射、grad_self 掩码传递）；mean 同 scatter_add + 组计数除法。优先复用 PyTorch Autograd 契约与既有设备依赖算子，缺口处补专用反向内核。
- 数据流：GM(self/src/index) → UB（分组窗口）→ 累加/归一化 → GM(output)；反向 GM(grad_output) → scatter_add/计数 → GM(grad_self/grad_src)。

#### host 侧设计
- **分核策略**：按输出元素量满核均分；分组大小差异明显时长尾由核内循环消化。
- **数据分块和内存优化策略**：非 dim 轴切片驻留 UB；FP32 累加缓冲与计数数组紧凑布局；workspace O(输出元素数)，远小于 112 MiB 上界。
- **tilingkey 规划策略**：归约模式（sum/mean）× include_self × dtype × 维数编入 tiling key；stride 进 tiling data。
- **数据检测**：dim 越界、index dtype/shape/值域、device 一致性、out 重叠与不允许的输入输出别名按框架规则报错；确定性模式按冻结契约验收设备结果或规定报错；异步提交走调用线程当前流，临时张量生命周期覆盖异步执行。

#### kernel 侧设计
- 前向（每组）：CopyIn（组内 src/index 窗口）→ Compute（FP32 累加树降深；mean 末步除法）→ CopyOut（按目标 dtype）。
- 反向（每组）：scatter_add grad_output → 计数 → grad_src 除法、grad_self 掩码（未命中保留/命中按 include_self 分支）。
- Workspace 布局表：

| 段 | 规模 | 用途 |
|---|---|---|
| acc | O(输出元素数) FP32 | FP32/精度等效累加 |
| cnt | O(输出元素数) int32 | 组计数（mean 反向与前向归一） |

- 流程图（前向 mean 分支；sum 免除法）：
  ```
  CopyIn: self[q], src[p∈S(q)] → UB
  Compute: acc = include_self ? self[q] : 0; c = 0
           for p in S(q): acc += src[p]; c++
           result = sum ? acc : acc/(c + int(include_self))
  CopyOut: result[q]（按目标 dtype）
  ```

#### 性能优化要点（终态）
- 少数分组大量重复索引（P-002 形态）按组 UB 归约一次落位；mean 的累加与计数融合单遍；BF16 用 FP32 累加保证精度同时保吞吐。
- 实测数字由开发会话 S5 按 `results/perf_*.json` 回填，未实测前不预填；融合内核与等价 NPU 小算子组合的 kernel 数/耗时/临时分配对比随性能报告提交。

## 支持硬件

| 支持的芯片版本 | 涉及 |
|---|---|
| Atlas A2 系列（ascend910b） | ✗（本任务不涉及） |
| Ascend 950PR / 950DT（arch35） | ✓（950PR 正式验收，任务书 §3.1） |

## 算子约束限制
- 仅 `reduce="sum"`/`"mean"` 两模式（其余由公共注册既有分支处理）；反向仅固定 PyTorch 允许求导的浮点输入且 `src.shape==index.shape`；index 不求导。
- `include_self=False` 只排除命中位置初值；空分组保留 self；未命中位置 grad_self 保留上游梯度。
- 确定性开关按固定契约；重复累加次序影响末位误差按精度容差吸收，确定性模式结果可重复。

# 可维可测分析（required）

## 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
|---|---|---|
| 精度标准 | FP32 2^-13 / BF16 2^-7 / FP16 2^-10 混合容差（匹配率 ≥0.99，max_err≤max(1e-2 或 1e-1, 32ULP)）；float64 补充 2^-24；整数逐元素一致（含舍入/溢出规则）；NaN 位置/Inf 位置与符号单列 | 任务书 §3.2；opbase mixed_tolerance_standard |
| 精度流程 | ATK 原生 + Torch 各固定 200 + 随机 800（seed/分布/SHA256 审计）；CPU Golden float64 独立分组计算 + 反向独立计数 | 任务书 §3.2/§3.5 |
| 性能标准 | 203 例前向与适用反向分别 kernel 中位倍率 ≥0.30（PyTorch 2.10.0 cu126 原生基线）；Event 单列参考；另报前后向合计与 Host 端到端 | 任务书 §3.3 |
| 内存标准 | NPU 额外峰值 ≤max(16 MiB, 1.5×对照)；>500 MiB 时 1.5×GPU 或 workspace ≤112 MiB 且 ≤L2 路线；计入计数数组、FP32 累加缓冲、转换副本与内部临时 | 任务书 §3.4 |

## 测试概览
- 用例：原生与 Torch 各 ATK 200+800；ACC-001 分段特征聚合（1024×32→32×32，空分组保留）、ACC-002 每列不同索引（513×17→41×17，dim=0/-2）、ACC-003 行内归约与非连续视图（dim=1/-1）三代表的 sum/mean × FP32/BF16 变体；三类入口全覆盖。
- 专项：Dispatcher（`_dispatch_dump_table`）+ profiler 核验入口可达与前后向设备执行；Segment 聚合 FP32/BF16 AMP 80 步训练集成（loss/梯度/参数更新证据）；非法参数、异步异常、多流隔离、重复调用。
- 复现入口：task_submission/1 自验证步骤说明（ATK/profiler/内存/训练逐条命令）。

## 兼容性分析
- 注册归属：PR 合入以目标分支已落地的 Torch NPU 注册与公共框架为准；本任务 sum/mean 分支、依赖与测试适配到已合入实现，统一维护注册归属并回归所有已合入模式；重合的独立注册合入时复用。
- 仓间依赖：op-plugin（Torch 适配）、ops-nn（如新增通用融合算子）注明依赖与版本；环境变更时重新执行功能与设备路由检查。
- 无跨调用可变状态；原地入口版本计数、out= 契约、异步临时生命周期与多 stream 并发走公共适配，逐项有测试证据。
