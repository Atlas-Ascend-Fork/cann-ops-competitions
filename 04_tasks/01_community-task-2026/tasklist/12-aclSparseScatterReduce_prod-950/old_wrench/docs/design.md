# aclSparseScatterReduce_prod 算子设计文档

# 需求背景（required）

## 需求来源
- 任务：12月社区任务-aclSparseScatterReduce_prod算子开发（950）（任务书 `aclSparseScatterReduce_prod_950_task_doc.md`）。
- 合入目标仓与目录：[ops-sparse](https://gitcode.com/cann/ops-sparse)（对应 scatter 归约算子目录 + 公共 Torch NPU 注册，950 构建体系）+ op-plugin 适配（Torch 适配与回归测试）。
- 验收流程：ATK 原生接口与 Torch 接口各两套精度（各固定 200 + 随机 800，独立 CPU float64 Golden）+ 203 例性能（PyTorch 2.10.0 cu126 原生 `scatter_reduce(reduce="prod")` GPU 基线）+ 内存判据；950PR 正式验收（任务书 §3.1，兼容环境 CANN 9.2.0-beta.2 / PyTorch 2.10.0 / torch_npu 2.10.0.post6）。

## 背景介绍

### 算子功能定位
- 一句话：对标 PyTorch `torch.scatter_reduce` 的 `reduce="prod"` 模式——对 `index` 每个有效位置 p，把 `src[p]` 散射到 `dim` 轴坐标 `index[p]` 的输出位置做乘积归约；覆盖两种 `include_self`、函数式 / `out=` / 原地三类入口，以及合法浮点输入的一阶反向。
- 核心语义（任务书 §2.1 逐字规则）：

  ```
  对输出位置 q，S(q) = 映射到 q 的源位置集合：
  S(q) 为空:                    result[q] = self[q]
  S(q) 非空, include_self=False: result[q] = product(src[p] for p in S(q))
  S(q) 非空, include_self=True:  result[q] = self[q] * product(src[p] for p in S(q))
  ```

### 业界对标
- PyTorch 2.10.0 原生 `aten::scatter_reduce.two` / `.two_out` / `.two_` 的 `prod` 分支（CPU 契约与兼容情况表冻结到该版本；反向语义冻结 PyTorch v2.10.0 `FunctionsManual.cpp` 的乘积反向实现）。
- 语义差异点：`reduce="prod"` 字符串由 Torch 适配路由到 `aclSparseScatterReduce_prod` 公共设备入口；反向明确**禁止用 `out/in` 计算梯度**——设备反向用"当前因子之前与之后的乘积相乘"（前缀 × 后缀排除积）实现。

### 工程形态
- 工程模式：公共导出设备接口（统一张量描述 + handle/stream/公共 ABI，五个归约接口共用同一 ABI 约定）+ ATen NPU 后端注册（prod 分支）+ 一阶反向依赖设备实现。
- 代码落位：ops-sparse scatter 归约目录（host 校验 / tiling / kernel / workspace / 构建）+ op-plugin 注册。
- 仓内近亲：`sparse/scatter`（散射寻址与 index 校验骨架）；scatter_reduce 家族其余已合入模式（sum/amax/amin 等公共注册框架，统一维护注册归属，本任务只增 prod 分支）；并行乘积的树形归约可复用仓内归约原语。

### 接口规格
- 设备接口逻辑参数序列（公共 C ABI 冻结张量描述符、handle、workspace 查询与执行声明）：

```text
aclSparseScatterReduce_prod(handle, self, dim, index, src, include_self, output)
```

- 参数规格固定表（官方栏目，任务书 §2.4）：

| 参数 | 参数含义 | 数据类型 | 支持数据类型 | 约束 | 形状 |
|---|---|---|---|---|---|
| handle | 公共上下文与当前执行流 | handle | 公共上下文类型 | 与输入设备一致；无效报错 | 标量 |
| self / input | 初值与空分组保留值 | Tensor / 统一张量描述 | FP32、BF16 必验；其余按冻结兼容情况表 | strided ND，含合法非连续视图；原地入口为输入输出 | 冻结基线合法维数（含零维边界） |
| dim | 归约轴 | int（int64） | — | 合法正负轴；零维按基线；越界报错 | 标量 |
| index | 归约目标坐标 | Tensor / 统一张量描述 | int64 | 同维；`index.size(d)<=src.size(d)`；非归约轴 `<=self.size(d)`；值域 `[0,self.size(dim))` | 与输入同维 |
| src | 参与乘积的因子 | Tensor / 统一张量描述 | 与 self 相同 | 覆盖 index 有效区域；逐元素位置匹配 | — |
| include_self | 命中位置是否包含初值 | bool | True/False | 两种均支持 | 标量 |
| output / out | 可写结果目标 | Tensor / 统一张量描述 | 与 self 相同 | 合法 stride；`output==self` 原地别名行为文档化；重叠/容量契约报错 | self.shape |
| reduce | Torch 属性 | str | "prod" | 其他值按框架规则报错 | 标量 |
| grad_output | 反向输入 | Tensor | 浮点梯度契约 | 常规有限值 + 专项 | self.shape |
| grad_self / grad_src | 反向输出 | Tensor | 对应输入梯度 dtype | 冻结一阶反向公式；任一超差判失败 | 对应输入 shape |

### 数学公式
- 前向：分组乘积（§核心语义）。
- 一阶反向（`src.shape==index.shape`，index 不求导）：对非空有限分组，参与集合 P(q) = `src[S(q)]` ∪（include_self=True 时的 `self[q]`），`grad[u] = grad_output[q] × Π_{v∈P(q), v≠u} factor[v]`（排除当前因子的前缀 × 后缀乘积）。零因子分档：无零→各因子梯度=其余因子积×上游梯度；恰一个零→该零因子梯度=其余因子积×上游梯度、其余为 0；≥两个零→全部为 0。include_self=False 时命中位置 `grad_self=0`、未命中位置保留上游梯度；空 index 时 `grad_self=grad_output`。

# 需求分析（required）

## 需求描述
- 用 Ascend C + 公共注册实现 prod 模式前向（三类入口）与一阶反向（前缀/后缀排除积，全 NPU 执行）；原生与 Torch 接口各 ATK 200+800 全过（整数前向精确匹配、浮点按混合容差），203 例前向/反向 kernel 中位倍率 ≥0.3，NPU 额外内存峰值 ≤ max(16 MiB, 1.5×GPU)。

## 需求拆解（必须回答表）

| # | 必须回答 | 本算子结论 |
|---|---|---|
| 1 | 数学定义与可白嫖的代数量 | 分组乘积散射 + 前缀/后缀排除积反向；与前缀/后缀两次扫描构造"其余因子积"，O(N) 完成反向，禁除法路径 |
| 2 | 接口原型 | 一个设备入口 + 三个 ATen 注册分支（two / two_out / two_）；reduce="prod" 由适配层映射 |
| 3 | 参数规格 | index int64 越界/位宽/shape/device 契约拒绝；dim 合法正负轴；out 重叠/别名/容量检查；空 index 与零维按冻结基线校验顺序 |
| 4 | 支持数据类型 | FP32、BF16 必验（前向+反向）；float16/float64/整数等按冻结兼容情况表逐项交付或保留拒绝；整数仅前向 |
| 5 | 目标芯片与 arch 映射 | Ascend 950PR/950DT → arch35（AIV 向量核） |
| 6 | 精度要求 | FP32 `atol=rtol=2^-13`、BF16 `2^-7`、FP16 `2^-10`（匹配率 ≥0.99、max_err≤max(1e-2/1e-1, 32ULP)）；float64 反向补充 2^-24；并行乘积次序末位误差按容差吸收；整数前向逐元素精确；NaN/Inf/±0/溢出下溢单列（§3.2） |
| 7 | 性能预期 | 203 例前向与合法反向分别 kernel 中位倍率 ≥0.3（PyTorch cu126 原生基线；P-001 前向 86.7µs/反向 222.7µs、P-002 前向 4.23×10⁵µs、P-003 前向 507.1µs） |
| 8 | 代码架构选型 + 可行性 | 复用公共注册框架与 scatter 寻址骨架；前向"分组内 UB 乘积归约"单 kernel；反向"前缀/后缀排除积"两遍扫描专用 kernel（乘法树 + 零计数分档）；已排除：`out/in` 除法梯度（任务书明令禁止——零因子/下溢不安全）、CPU 回退（明令禁止） |
| 9 | 评测来源 | ATK（原生 + Torch 各两套）、msprof op_summary（203 例前后向分测）、完整分配追踪（内存） |

# 详细设计（required）

## 算子分析

### 数学公式
- 前向与反向公式同上（§背景介绍）；零因子三档梯度、被排除 self、未命中位置为反向核对重点；乘积数值范围用逐组长度相关的受控幅度映射控制在可验收范围（映射公式逐例保存）。

### 支持数据类型
- 前向：FP32/BF16 必验 + 兼容情况表逐项（float16/float64/整数/其他基线合法 dtype）；index int64；反向：浮点梯度 dtype。
- 非连续合法视图按 stride 逐元素寻址；必要连续化/转换纳入性能与内存口径。

### 支持形状
- 同维 self/index/src；一维/二维/更高维与零维合法边界；正负 dim（`dim=0/-2/2/-1` 入代表用例）；空 index、未命中位置、重复索引、长尾索引、每切片不同索引均合法。

## 算子实现

### 实现方案

#### 总体架构与数据流
- 前向单 kernel（prod 谓词）：按输出位置 q 分组——散射寻址（复用 scatter 骨架）→ UB 内乘积树归约（include_self 以 self[q] 为参与因子）→ 写回；空分组直写 self[q]。
- 反向专用 kernel：①组内扫描累计前缀积与零因子计数；②反向扫描后缀积；③`grad[u] = grad_out × prefix[u] × suffix[u]`（零因子分档覆盖）；include_self=False 时 self 命中位置梯度清零。
- 数据流：GM(self/src/index) → UB（分组窗口）→ 乘积归约 → GM(output)；反向 GM(grad_output, src) → 前缀/后缀扫描 → GM(grad_self/grad_src)。

#### host 侧设计
- **分核策略**：按输出元素量满核均分；元素数分布很不均衡的分组由核内循环消化，避免尾核空转。
- **数据分块和内存优化策略**：非 dim 轴切片驻留 UB；前缀/后缀积数组用输入 dtype 紧凑布局（受控幅度下不溢出）；workspace O(N)，远小于 112 MiB 上界；零因子计数 int32。
- **tilingkey 规划策略**：include_self × dtype × 维数 × 是否原地别名编入 tiling key；stride 进 tiling data。
- **数据检测**：handle/dim/index 位宽值域/shape 约束/device 一致性 → 契约拒绝；out 重叠与别名检查；原地限制（叶子 Tensor、视图、版本计数）按 PyTorch 规则；确定性开关遵循固定契约并保存验证记录。

#### kernel 侧设计
- 前向（每组）：CopyIn（组内 src/index 窗口）→ Compute（乘积树归约，受控幅度下 FP32 乘法）→ CopyOut。
- 反向（每组）：前缀/后缀双扫描 → 零因子分档 → grad 写出（乘法，无除法）。
- Workspace 布局表：

| 段 | 规模 | 用途 |
|---|---|---|
| pfx | O(组元素数) | 前缀积（反向） |
| zcnt | O(输出元素数) int32 | 零因子计数（反向分档） |

- 流程图（前向 prod 分支）：
  ```
  CopyIn: self[q], src[p∈S(q)] → UB
  Compute: acc = include_self ? self[q] : 1
           for p in S(q): acc = acc * src[p]（树形归约降深）
  CopyOut: result[q] = acc
  ```

#### 性能优化要点（终态）
- 少数分组大量重复索引（P-002 形态）按组 UB 树形归约一次落位；反向双扫描与零计数融合为一次遍历；非连续输入直接 stride 寻址免连续化拷贝。
- 实测数字由开发会话 S5 按 `results/perf_*.json` 回填，未实测前不预填；相对等价 NPU 组合的 kernel 数、耗时、临时分配随性能报告提交。

## 支持硬件

| 支持的芯片版本 | 涉及 |
|---|---|
| Atlas A2 系列（ascend910b） | ✗（本任务不涉及） |
| Ascend 950PR / 950DT（arch35） | ✓（950PR 正式验收，任务书 §3.1） |

## 算子约束限制
- 仅 `reduce="prod"` 模式（其他模式由公共注册既有分支处理）；反向仅合法浮点输入且 `src.shape==index.shape`；index 不求导。
- 零因子/非有限/溢出下溢的传播按冻结基线核对；长链乘积数值范围由受控映射保证可验收。
- `out=` 启用梯度记录且输入需梯度时按 PyTorch 契约报错；原地入口版本计数、叶子/视图限制逐项验证。

# 可维可测分析（required）

## 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
|---|---|---|
| 精度标准 | 整数前向逐元素完全匹配（含边界溢出行为）；FP32 2^-13 / BF16 2^-7 / FP16 2^-10 混合容差（匹配率 ≥0.99，max_err≤max(1e-2 或 1e-1, 32ULP)）；float64 反向补充 2^-24；NaN 位置/Inf 位置与符号/±0/溢出下溢单列 | 任务书 §3.2；opbase mixed_tolerance_standard |
| 精度流程 | ATK 原生 + Torch 各固定 200 + 随机 800（seed/分布/SHA256 审计）；CPU Golden float64 升维独立分组乘积 + 排除因子积反向（零因子分档） | 任务书 §3.2/§3.5 |
| 性能标准 | 203 例前向与合法反向分别 kernel 中位倍率 ≥0.30（PyTorch 2.10.0 cu126 原生基线，同冻结输入与调用范围）；Event 单列参考 | 任务书 §3.3 |
| 内存标准 | NPU 额外峰值 ≤max(16 MiB, 1.5×对照)；>500 MiB 时 1.5×GPU 或 workspace ≤112 MiB 且 ≤L2 路线；计入零因子计数、排除积、转换、掩码与内部临时 | 任务书 §3.4 |

## 测试概览
- 用例：原生与 Torch 各 ATK 200+800；ACC-001 分组门控乘积（1024×32→64×32，幅度近 1 含负号）、ACC-002 零因子梯度（无零/单零/多零/self 零，dim=0/-2）、ACC-003 三维非连续（dim=2/-1）三代表的 FP32/BF16 变体；三类入口全覆盖。
- 专项：Dispatcher + profiler 证明正式入口可达、前反向无 CPU 回退；单零/多零/self 零独立验收；非默认 stream、多流并发、异常释放；受控幅度映射逐例保存。
- 复现入口：task_submission/1 自验证步骤说明（ATK/profiler/内存逐条命令）。

## 兼容性分析
- 注册归属：PR 合入以目标分支已落地的 Torch NPU 注册与公共框架为准；本任务 prod 分支/依赖/测试适配到已合入实现，统一维护注册归属并回归所有已合入模式；与目标分支重合的独立注册在合入时复用。
- 版本绑定：兼容回归 CANN 9.2.0-beta.2 / PyTorch 2.10.0 / torch_npu 2.10.0.post6，最终验收绑定实际构建与共享库。
- 无跨调用可变状态；原地别名（output==self）行为、out= 契约与异步临时生命周期走公共适配，逐项有测试证据。
