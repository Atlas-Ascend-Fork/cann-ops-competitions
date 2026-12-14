# aclSparseScatterReduce_amax / aclSparseScatterReduce_amin 算子设计文档

# 需求背景（required）

## 需求来源
- 任务：12月社区任务-aclSparseScatterReduce_amax 与 aclSparseScatterReduce_amin 算子开发（950）（任务书 `aclSparseScatterReduce_amax_amin_950_task_doc.md`）。
- 合入目标仓与目录：[ops-sparse](https://gitcode.com/cann/ops-sparse)（对应索引归约算子目录 + 公共 Torch NPU 注册）+ op-plugin 适配；接口名固定 `aclSparseScatterReduce_amax` / `aclSparseScatterReduce_amin`（大小写与导出、文档一致）。
- 验收流程：ATK 原生接口与 Torch 接口各两套精度（各固定 200 + 随机 800，独立 CPU Golden）+ 203 例性能（PyTorch 2.10.0 cu126 原生接口 GPU 基线）+ 内存判据；950PR 正式验收（任务书 §3.1，兼容回归 CANN 9.2.0-beta.2 / PyTorch 2.10.0 / torch_npu 2.10.0.post6）。

## 背景介绍

### 算子功能定位
- 一句话：对标 PyTorch `torch.scatter_reduce` 的 `reduce="amax"` / `reduce="amin"` 两个模式的设备实现——对 `index` 每个有效位置 p，把 `src[p]` 散射到 `dim` 轴坐标 `index[p]` 的输出位置，做最大/最小值归约；覆盖函数式、`out=`、原地 `scatter_reduce_` 三类入口与浮点训练一阶反向。
- 核心语义（任务书 §2.1 逐字规则）：

  ```
  对输出位置 q，S(q) = 映射到 q 的源位置集合，R = max/min：
  S(q) 为空:                    output[q] = self[q]
  S(q) 非空, include_self=False: output[q] = R(src[p] for p in S(q))
  S(q) 非空, include_self=True:  output[q] = R(self[q], src[p] for p in S(q))
  ```

### 业界对标
- PyTorch 2.10.0 原生 `aten::scatter_reduce.two` / `.two_out` / `.two_`（CPU 契约与支持情况表冻结到该版本；反向复用 `scatter_reduce_backward` 及其计数、比较、gather、掩码依赖）。
- 语义差异点：`reduce` 字符串由 Torch 适配路由到两个固定归约的设备入口；并列极值梯度分配（self 与极值相同计入分母、该初值梯度随后清零）冻结到 PyTorch v2.10.0 源码行为。

### 工程形态
- 工程模式：两个真实导出的 aclSparse 设备接口（统一 Tensor 描述：data/shape/stride/dtype/device/存储偏移）+ ATen NPU 后端注册（`aten::scatter_reduce.two`、`.two_out`、`.two_` 中 amax/amin 分支）+ 一阶反向的依赖设备实现（比较掩码、计数、scatter_add、gather、除法）。
- 代码落位：ops-sparse 索引归约算子目录（amax/amin 共享索引、比较、掩码与梯度计数逻辑）+ 公共注册表（公共框架未合入时随本任务交付可加载的注册与必要公共适配）。
- 仓内近亲：`sparse/scatter`（散射寻址与 index 校验骨架）；scatter_reduce 家族其余已合入模式（sum/prod/mean 等已由其他任务注册的公共框架，统一维护注册归属，本任务只增 amax/amin 分支）。

### 接口规格
- 设备接口逻辑参数序列（公共 C 声明/描述类型/状态返回/workspace 查询在公共适配统一固化，提交头文件、导出清单及调用示例）：

```text
aclSparseScatterReduce_amax(handle, self, dim, index, src, include_self, output)
aclSparseScatterReduce_amin(handle, self, dim, index, src, include_self, output)
```

- 参数规格固定表（官方栏目，任务书 §2.4）：

| 参数 | 参数含义 | 数据类型 | 支持数据类型 | 约束 | 形状 |
|---|---|---|---|---|---|
| handle | 上下文 | ops-sparse 公共 handle | — | 有效 device/stream；无效返回明确状态 | 标量 |
| self | 初值/空分组保留值 | Tensor 描述 | 冻结原生支持情况表（必含 FP32、BF16；验证 FP16/FP64/整型/bool/complex 并保留拒绝语义） | strided，合法非连续视图 | 冻结原生合法维数（含三维以上） |
| dim | 归约轴 | int（int64 属性） | — | 合法正负轴；非法轴拒绝 | 标量 |
| index | 目标轴坐标 | Tensor 描述 | int64 必须，其他原生合法位宽按支持情况表 | 同维，`index.size(d)<=src.size(d)`，`d!=dim` 时 `<=self.size(d)`，值域 `[0,self.size(dim))` | 与 self 同维 |
| src | 候选极值 | Tensor 描述 | 与 self 一致 | 覆盖 index 有效区域 | — |
| include_self | 命中位置是否纳入初值 | bool | True/False | 两种均支持 | 标量 |
| output | 归约结果 | Tensor 描述 | 与 self 一致 | 合法 strided；原地模式按合法别名关联 self；重叠/别名契约按原生 | self.shape |
| grad_output | 反向输入 | Tensor | 对应浮点梯度 dtype | 常规有限值 + 特殊值专项 | self.shape |
| grad_self/grad_src | 反向输出 | Tensor | 对应浮点梯度 dtype | 冻结一阶反向公式 | 对应输入 shape |

- dtype/device 一致性：输入与输出一致；空输出仍检查全部元数据；`out=` 启用梯度记录且输入需梯度时按框架规则报错。

### 数学公式
- 前向：分组极值（§核心语义），并列时取值由比较谓词决定（>= 与 > 之别冻结到原生规则）。
- 一阶反向（`src.shape==index.shape`）：对每处极值构造比较掩码与计数 c(q)，`grad_src[p] = grad_output[q]/c(q)`（p∈取得极值的位置集）；`grad_self` 同式且包含 include_self=True 时 self 命中（被排除/未命中位置梯度为 0；与极值相同的初值计入分母、其梯度随后清零）。验收钉死实例：`self=[2]`、`src=[2,2]`、`index=[0,0]`、include_self=False、上游梯度 1 ⇒ `grad_self=[0]`、`grad_src=[1/3,1/3]`、梯度合计 2/3。

# 需求分析（required）

## 需求描述
- 用 Ascend C + 公共注册实现 amax/amin 两个模式的前向（三类入口）与一阶反向，全部在 NPU 执行（profiler 证明无 CPU 回退）；原生与 Torch 接口各 ATK 200+800 全过（整数/bool 精确、浮点按混合容差），203 例前向/反向 kernel 中位倍率 ≥0.3，NPU 额外内存峰值 ≤ max(16 MiB, 1.5×GPU)。

## 需求拆解（必须回答表）

| # | 必须回答 | 本算子结论 |
|---|---|---|
| 1 | 数学定义与可白嫖的代数量 | 分组极值散射 + 极值计数反向；比较/掩码/计数逻辑 amax 与 amin 完全对称（谓词翻转），两模式共享一个 kernel 模板 |
| 2 | 接口原型 | 两个设备入口 + 三个 ATen 注册分支（two / two_out / two_）；reduce 由适配层映射 |
| 3 | 参数规格 | index 位宽/越界/shape/device 契约拒绝；dim 合法正负轴；out 重叠/别名检查；非法 reduce 在适配层拒绝 |
| 4 | 支持数据类型 | 必含 FP32、BF16；FP16/FP64/整型/bool/complex 按冻结支持情况表逐项验证或保留拒绝语义；float64 反向补充 2^-24 容差 |
| 5 | 目标芯片与 arch 映射 | Ascend 950PR/950DT → arch35（AIV 向量核） |
| 6 | 精度要求 | FP32 `atol=rtol=2^-13`、BF16 `2^-7`、FP16 `2^-10`（匹配率 ≥0.99、max_err≤max(1e-2/1e-1, 32ULP)）；整数/bool 逐元素精确；NaN/Inf/±0 按冻结规则单列（§3.2） |
| 7 | 性能预期 | 203 例前向与合法反向分别满足 kernel 中位倍率 ≥0.3（PyTorch cu126 原生基线；P-001 前向 56.0µs / P-002 前向 1044.3µs / P-003 前向 238.5µs） |
| 8 | 代码架构选型 + 可行性 | 两模式共用"散射分组→UB 内极值归约→写出"kernel（谓词模板参数化）；反向走"极值掩码 + 计数 + 除法"专用 kernel；复用 scatter 寻址与公共注册框架；已排除：排序分组法（额外 O(N log N) 与临时内存）、CPU 回退（验收明令禁止） |
| 9 | 评测来源 | ATK（原生 + Torch 各两套）、msprof op_summary（203 例前后向分测）、分配追踪（内存） |

# 详细设计（required）

## 算子分析

### 数学公式
- 前向与反向公式同上（§背景介绍）；并列极值、被排除 self、未命中位置三态梯度为反向核对重点。

### 支持数据类型
- 前向：FP32/BF16 必测 + 支持情况表逐项；index int64（其他合法位宽按表）；反向：浮点梯度 dtype 对应输入。
- 非连续合法视图直接按 stride 逐元素寻址，不强制连续化；必要连续化纳入性能与内存口径。

### 支持形状
- 同维 self/index/src，三维及以上覆盖（上限按框架接口规则验证并记录资源限制）；空 index、空分组、重复索引、长尾索引、单组全收均合法；标量按冻结规则。

## 算子实现

### 实现方案

#### 总体架构与数据流
- 前向单 kernel（谓词模板：amax/amin）：按输出位置 q 分组——先 scatter 计数/寻址（复用 scatter 骨架），再逐组在 UB 内做极值归约（include_self 以 self[q] 作初值成员），写回 output；空分组直写 self[q]。
- 反向路径：比较掩码（src[p]==output[q] 的谓词结果）→ 组内极值计数 → grad_src = grad_out/计数（scatter_add + 除法）、grad_self 同构（被排除 self 位置清零）——优先复用 PyTorch Autograd 的 `scatter_reduce_backward` 依赖算子并补齐 NPU 路径，必要时专用反向 kernel。
- 数据流：GM(self/src/index) → UB（分组窗口）→ 极值归约 → GM(output)；反向 GM(grad_output, 掩码) → 计数 → GM(grad_self/grad_src)。

#### host 侧设计
- **分核策略**：按输出元素量满核均分（dim 轴分组大小不均时长尾索引由核内循环消化）。
- **数据分块和内存优化策略**：非 dim 轴切片驻留 UB；比较掩码/计数用 int32 紧凑布局；workspace 仅反向计数与前缀表，O(N) 内、远小于 112 MiB 上界。
- **tilingkey 规划策略**：reduce 谓词 × include_self × dtype × 维数编入 tiling key；非连续视图 stride 进 tiling data。
- **数据检测**：handle/dim/index 位宽与值域/shape 约束/device 一致性 → 非法组合按契约拒绝；out 重叠与别名检查；原地限制（叶子 Tensor、需保存 Tensor）按 PyTorch 规则；版本计数与异步契约走公共适配。

#### kernel 侧设计
- 前向（每组）：CopyIn（组内 src/index 窗口）→ Compute（谓词比较极值归约，掩码向量随行生成）→ CopyOut（64 位打包写）。
- 反向（每组）：掩码与计数 → grad_src/grad_src 除法（乘倒数）；被排除 self 清零分支。
- Workspace 布局表：

| 段 | 规模 | 用途 |
|---|---|---|
| cnt | O(输出元素数) int32 | 组内极值计数（反向） |
| msk | O(src 元素数) int8/int32 | 极值比较掩码（反向） |

- 流程图（前向，amax 分支；amin 谓词翻转）：
  ```
  CopyIn: self[q], src[p∈S(q)] → UB
  Compute: acc = include_self ? self[q] : -Inf
           for p in S(q): acc = max(acc, src[p])（NaN/±0 规则冻结）
  CopyOut: output[q] = acc
  ```

#### 性能优化要点（终态）
- 少数分组大量重复索引（P-002 形态）按组内 UB 归约一次落位，避免逐元素原子写；非连续输入直接 stride 寻址免连续化拷贝；反向掩码与计数融合为一次遍历。
- 实测数字由开发会话 S5 按 `results/perf_*.json` 回填，未实测前不预填；组合/融合路径对比（kernel 数、耗时、临时内存）随性能报告提交。

## 支持硬件

| 支持的芯片版本 | 涉及 |
|---|---|
| Atlas A2 系列（ascend910b） | ✗（本任务不涉及） |
| Ascend 950PR / 950DT（arch35） | ✓（950PR 正式验收，任务书 §3.1） |

## 算子约束限制
- 仅 `reduce="amax"`/`"amin"` 两模式（其他模式由公共注册的既有分支处理）；一阶反向仅浮点合法输入且 `src.shape==index.shape`；index 不求导。
- 确定性模式按冻结版本契约执行并保存可重复性证据；并列极值梯度分配冻结 PyTorch v2.10.0。
- 原生接口拒绝的 dtype/shape/求导组合，适配层以对应错误拒绝，不静默回退 CPU。

# 可维可测分析（required）

## 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
|---|---|---|
| 精度标准 | 整数/bool 前向逐元素精确；浮点前向核对所选输入值；FP32 2^-13 / BF16 2^-7 / FP16 2^-10 混合容差（匹配率 ≥0.99，max_err≤max(1e-2 或 1e-1, 32ULP)）；float64 反向补充 2^-24；NaN 分类/Inf 符号/±0 单列 | 任务书 §3.2；opbase mixed_tolerance_standard |
| 精度流程 | ATK 原生 + Torch 各固定 200 + 随机 800（seed/分布/SHA256 审计）；独立 CPU Golden（分组极值 + 冻结反向公式）；并列极值专项（§2.1 钉死实例） | 任务书 §3.2/§3.5 |
| 性能标准 | 203 例前向与合法反向分别 kernel 中位倍率 ≥0.30（PyTorch 2.10.0 cu126 原生基线，同冻结输入与调用范围）；Event 单列参考 | 任务书 §3.3 |
| 内存标准 | NPU 额外峰值 ≤max(16 MiB, 1.5×对照)；>500 MiB 时 1.5×GPU 或 workspace ≤112 MiB 且 ≤L2 路线；计入掩码/计数/转换/连续化/临时 | 任务书 §3.4 |

## 测试概览
- 用例：原生与 Torch 各 ATK 200+800；ACC-001 邻居特征极值（1024×32→37×32）、ACC-002 并列极值反向（513×17→41×17）、ACC-003 高维非连续（dim=1/-2）三代表的 amax/amin × FP32/BF16 变体；三类入口全覆盖。
- 专项：Dispatcher 表 + NPU profiler 证明 2 设备接口与 3 ATen 入口可达、前反向无 CPU 回退；当前流/非默认流/异步临时生命周期/并发隔离；并列极值、排除 self、原地别名。
- 复现入口：task_submission/1 自验证步骤说明（ATK/profiler/内存逐条命令）。

## 兼容性分析
- 注册归属：PR 合入以目标分支已落地的 Torch NPU 注册与公共框架为准；本任务交付的 reduce 分支/依赖/测试适配到已合入实现，统一维护注册归属并回归所有已合入模式；与目标分支重合的独立注册在合入时复用。
- 版本绑定：兼容回归 CANN 9.2.0-beta.2 / PyTorch 2.10.0 / torch_npu 2.10.0.post6，正式实现绑定交付版本重新验证。
- 无跨调用可变状态；原地入口版本计数、out= 别名契约与异步临时生命周期均走公共适配，逐项有测试证据。
