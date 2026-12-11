# aclSparseScatterReduce_prod 算子设计文档（950）

# 需求背景（required）

## 需求来源

- 任务名称/批次：12 月社区任务「aclSparseScatterReduce_prod 算子开发（950）」。
- 合入目标仓：[cann/ops-sparse](https://gitcode.com/cann/ops-sparse)（设计文档 MR 提交至 [cann/cann-ops-competitions](https://gitcode.com/cann/cann-ops-competitions) 对应任务目录；Torch 适配提至 [op-plugin](https://gitcode.com/Ascend/op-plugin)）。
- 验收流程：官方 ATK（`atk case` / `atk task`），原生 + Torch 双套件（固定 200 + 随机 800）、203 条冻结性能清单、内存三口径报告，全部在 950PR 正式验收。
- 版本基线：CANN `9.2.0-beta.2`、PyTorch `2.10.0`、torch_npu `2.10.0.post6`；对标语义冻结 PyTorch v2.10.0 CPU 参考及公开接口契约。

## 背景介绍

### 算子功能定位

对标 PyTorch 原生 `torch.scatter_reduce` 的 `reduce="prod"` 分支：按 `index` 将 `src` 中因子分组做乘积归约，写入 `self` 沿 `dim` 轴的目标位置，覆盖两种 `include_self`、函数式 / `out=` / 原地三类入口，并交付合法浮点输入的一阶反向。典型场景：门控聚合、可靠度组合、显式乘法消息的图模型。

### 业界对标

- ATen 算子：`aten::scatter_reduce.two` / `.two_out` / `_.two`，`reduce="prod"` 字符串由 Torch 适配层路由到本设备入口。
- 一阶反向对齐 PyTorch v2.10.0 乘积及零因子反向语义；本任务明确**禁止用 `out / in` 计算梯度**——有限输入的 NPU 反向以「该因子之前与之后的乘积相乘」得到其余因子乘积（前缀/后缀排除自身乘积）。
- 语义差异点：单零/多零/self 为零的梯度规则独立验收；NaN/Inf/±0/溢出下溢按冻结基线分类核对。

### 工程形态

- 工程模式：ops-sparse 公共接口（handle + 统一张量描述 + workspace 查询）+ Ascend C 设备实现 + torch_npu/op-plugin 后端注册。
- 代码落位（计划）：公共声明与导出符号入 `include/cann_ops_sparse.h`；host/kernel 落 ops-sparse 对应 scatter 归约目录 `arch35` 子目录；Torch 注册挂公共框架的 prod 分支。
- 仓内近亲：scatter 归约族共享索引寻址、分组与反向骨架；乘法可复用设备乘法/归约/掩件实现。与 amax/amin（比较语义）不同，prod 为乘法累积，反向需前缀/后缀乘积结构。

### 接口规格

```text
aclSparseScatterReduce_prod(handle, self, dim, index, src, include_self, output)
```

`self`、`index`、`src`、`output` 使用统一张量描述（data、shape、stride、dtype、device 等），`output` 为可写目标，独立输出与契约内 `output==self` 原地别名均文档化并验证；workspace 按查询结果分配。

| 参数 | 参数含义 | 数据类型 | 支持数据类型 | 约束 | 形状 | 非法值行为 |
| --- | --- | --- | --- | --- | --- | --- |
| handle | 上下文/当前流 | 公共上下文类型 | 公共类型 | 与输入设备一致 | scalar | 无效报错 |
| self | 初值与空分组保留值；原地 I/O | Tensor 描述 | FP32、BF16 必验；其余按冻结兼容情况表 | 与 src 同 dtype | 冻结基线合法维数 | 非法 dtype/shape/device/别名拒绝 |
| dim | 归约轴 | int 属性 | int64 | 合法正负轴，零维按基线 | scalar | 越界报错 |
| index | 归约目标坐标 | Tensor 描述 | int64 | 值域 `[0, self.size(dim))` | 与输入同维 | 越界/元数据错误报错 |
| src | 参与乘积的因子 | Tensor 描述 | 与 self 相同 | 覆盖 index 有效区域 | 与 index 兼容 | 元数据错误拒绝 |
| include_self | 命中位置是否含初值 | bool 属性 | bool | True/False | scalar | 非法类型框架拒绝 |
| output | 可写结果 | Tensor 描述 | 与 self 相同 | 合法容量/别名 | self.shape | 重叠/容量不合法报错 |
| grad_output | 反向上游梯度 | Tensor | 浮点梯度契约 | 常规有限值及专项 | self.shape | 元数据错误报错 |
| grad_self / grad_src | 反向输出 | Tensor | 对应输入梯度 dtype | 一阶反向与特殊值契约 | 对应输入 shape | 缺失或超差判失败 |

### 数学公式

对 `index` 每个有效位置 `p`，输出位置 `q` 除 `dim` 外坐标与 `p` 相同、`dim` 轴坐标为 `index[p]`，`S(q)` 为映射到 `q` 的源位置集合：

```text
S(q) 为空, include_self=F:   result[q] = self[q]
S(q) 为空, include_self=T:   result[q] = self[q]
S(q) 非空, include_self=F:   result[q] = product(src[p] for p in S(q))
S(q) 非空, include_self=T:   result[q] = self[q] * product(src[p] for p in S(q))
```

约束：三者维数一致，`index.size(d) <= src.size(d)`，非归约轴 `index.size(d) <= self.size(d)`；`index` 与 `src` 逐元素位置匹配，二维及以上各切片可不同索引。

# 需求分析（required）

## 需求描述

以 Ascend C 在 950（arch35）实现 `aclSparseScatterReduce_prod` 公共导出接口与 Torch prod 分支后端：FP32/BF16 必验、兼容情况表逐项明确；前向覆盖正负/单位/零/Inf/NaN/±0 因子与溢出下溢；一阶反向以排除自身的其余因子乘积实现（禁 `out/in`），正确处理无零、单零、多零与被排除 `self`；精度按独立 CPU Golden 混合容差，性能逐例 `GPU/NPU Kernel 中位 >= 0.3`，内存额外峰值 ≤ `max(16 MiB, 1.5 × GPU 对照)` 或 workspace ≤ L2 112 MiB。

## 需求拆解

| # | 必须回答 | 本算子结论 |
| --- | --- | --- |
| 1 | 数学定义与可复用代数量 | 乘积散射归约；反向 = 排除自身的前缀×后缀乘积，可复用归约族分组寻址与掩码骨架 |
| 2 | 接口原型 | 单设备入口固定 `prod`（§2.3）；Torch 三类 ATen 签名经 Dispatcher 路由 |
| 3 | 参数规格 | 见接口规格固定表；空输入校验顺序与零维处理按冻结基线 |
| 4 | 支持数据类型 | FP32、BF16 必验；float16/float64/整数及其他基线合法 dtype 前向范围按兼容情况表；整数只验前向 |
| 5 | 目标芯片与 arch 映射 | 950PR/950DT（arch35），L2 标称 112 MiB |
| 6 | 精度要求 | 混合容差（float32 `atol=rtol=2^-13` 等，任务书 §3.2）；CPU Golden 升 float64 独立计算乘积 |
| 7 | 性能预期 | 203 条逐例前向（与合法反向）`GPU/NPU >= 0.3`（任务书 §3.3） |
| 8 | 代码架构选型 + 可行性 | host 校验/tiling + 前向乘积累积 kernel + 反向前/后缀乘积 kernel；已排除「除法 out/in 反向」（任务书明确禁止，且零因子除法无定义） |
| 9 | 评测来源 | 官方 ATK + 独立 float64 CPU Golden + GPU（PyTorch 2.10.0 cu126）标杆实测 |

# 详细设计（required）

## 算子分析

### 数学公式

前向见上文四分支规则。一阶反向（有限因子、非空分组，`src.shape==index.shape`）：参与集合 `P = src[S(q)]`（`include_self=True` 时前置 `self[q]`），对参与因子 `x_i`：

```text
grad(x_i) = grad_output[q] * product(x_j, j != i)      # 前缀×后缀乘积，禁止 out/in
无零因子:  各因子按上式核对符号
单零因子:  零因子梯度 = 其余因子乘积 × 上游梯度；其余因子梯度为 0
多零因子:  所有参与因子梯度为 0
include_self=False 命中位置: grad_self = 0；未命中位置: grad_self 保留上游梯度
空 index:   grad_self = grad_output；grad_src 遵循空输入契约
```

### 支持数据类型

| 类别 | 范围 | 说明 |
| --- | --- | --- |
| 值类型 | FP32、BF16 必验（前向+反向）；float16/float64/整数等按兼容情况表 | 整数输入验收前向，自动微分按冻结基线 |
| 索引类型 | int64 | 值域 `[0, self.size(dim))` |
| 梯度类型 | 对应浮点梯度 dtype | 仅 `src.shape==index.shape` 的合法浮点输入 |

### 支持形状

- 一维、二维及更高维、零维合法边界、合法正负 `dim`、连续与合法非连续输入输出。
- 空 `index` 与未命中位置保留 `self`；各切片不同索引、长尾重复、空分组均覆盖。
- 代表场景：`src/index=[1024,32]、self=[64,32]、dim=0`；`[513,17]/[41,17]` 零因子梯度；`[5,37,129]/[5,37,23]、dim=2/-1` 三维非连续。

## 算子实现

### 实现方案

#### 总体架构与数据流

```text
Torch 适配层（Dispatcher）
  aten::scatter_reduce.two / .two_out / _.two
    → reduce=="prod" 路由 → 参数/别名/版本计数/当前流检查
        ↓
C API / Host（Validate + Tiling + Launch）
  handle 与元数据校验 → dim 规范化 → 形状/别名检查 → workspace 查询 → 异步下发
        ↓
Device Kernel（Ascend C, arch35）
  前向：output 初始化（← self 或别名）→ 按 index 分组累积乘积（含 include_self）
  反向：组内前缀乘积 × 后缀乘积 → grad_src / grad_self（零因子分档）
```

#### host 侧设计

**分核策略**：按 index 元素均分（余数给前 rem 核），小规模自动收缩核数；空 index 不启动归约核，仅保证元数据与 `output←self`（非别名时）后返回；初始化/掩码路径按 `selfNumel` 均分。

**数据分块和内存优化策略**：

- 连续布局 `DataCopy`/`DataCopyPad` 大块搬入 UB，index 与 src 成对消费；非连续按 stride 组装或先连续化到 workspace（计入计时与内存）。
- 反向需要「排除自身的乘积」：按组计算前缀乘积 `pre[i] = x_0…x_{i-1}` 与后缀乘积 `suf[i] = x_{i+1}…x_n`，`grad_src[i] = grad_output * pre[i] * suf[i]`；工作区按组保存 pre/suf 或边扫边乘（常数个累加器），最大验收规模 workspace ≤ 112 MiB（L2 路线备案）。
- 零因子检测与分档在乘积扫描中一并完成（零计数、零位置掩码），不增加独立 pass。

**tilingkey 规划策略**：

| tilingKey | 条件 | 行为 |
| --- | --- | --- |
| CONTIG / STRIDED | 关键轴是否连续 | 紧凑寻址 vs 通用线性化寻址 |
| INCLUDE_SELF_0/1 | include_self | 初值是否参与首乘 |
| GRAD_PREFIX | 反向路径 | pre/suf 乘积策略 |
| DTYPE_* | FP32/BF16/… | 乘法与写回路径 |
| EMPTY_INDEX | indexNumel==0 | 短路返回 |

**数据检测**（对齐任务书 §2.4）：handle/stream 有效性 → 描述非空 → dtype/device 一致 → dim 规范化与形状约束 → 索引位宽与值域 → out=/原地别名、重叠与版本计数 → 不支持组合返回与冻结基线一致的错误。

#### kernel 侧设计

Init：绑定 GM 指针与 TilingData，计算本核 index 区间。Process：

1. CopyIn：搬入本 tile 的 index、src，必要时搬入 self/output 片段。
2. Compute（前向）：逐元素计算多维坐标与目标地址，按组累积乘积；`include_self=True` 以 `self[q]` 为初值；乘法次序导致的末位误差按常规精度验收。
3. CopyOut：写回 output tile。
4. 反向：组内前缀/后缀乘积扫描 → 零因子分档（无零/单零/多零）→ `grad_src` 与 `grad_self` 赋值（未命中保留上游梯度、命中排除 self 置零）。

```mermaid
flowchart TD
    A[Host Validate + Tiling] --> B{indexNumel == 0?}
    B -->|是| C[output 保留 self, 返回]
    B -->|否| D[Init: 绑定 GM/本核区间]
    D --> E[CopyIn: index/src tile]
    E --> F[Compute: 分组累积乘积 含 include_self]
    F --> G[CopyOut: 写 output]
    G --> H{反向?}
    H -->|是| I[前缀×后缀乘积 + 零因子分档]
    H -->|否| J[异步返回]
    I --> J
```

非有限因子（NaN/Inf）、±0 与乘积溢出下溢不进入常规数值统计，按冻结 CPU 参考的传播规则单独诊断；确定性开关遵循冻结 torch_npu 契约。

#### 性能优化要点（终态）

| 优化项 | 预期效果 |
| --- | --- |
| 组内单遍扫描同时产出乘积与零计数 | 前向零独立 pass |
| 反向 pre/suf 常数累加器复用 | 避免每组 O(n) 工作区，控制额外内存峰值 |
| 连续轴大块搬运 + double buffer | 长尾大组场景（P-002 量级）逼近 GPU×0.3 门限 |
| 反向与前向共享分组寻址骨架 | 减少重复地址计算 kernel |

未实测数字（上表为设计目标，未在本机实测）；上板数据在开发与验收阶段补齐。

## 支持硬件

| 支持的芯片版本 | 涉及 |
| --- | :---: |
| Ascend 950PR / 950DT（arch35/DAV_3510） | √ |
| Atlas A2/A3 | 本任务不交付 |

## 算子约束限制

1. 正式接口名固定为 `aclSparseScatterReduce_prod`，与公共声明、导出、文档一致。
2. 输入输出 dtype/device 一致；`index` int64；原生拒绝的组合按冻结基线拒绝。
3. 反向禁止 `out/in` 除法实现；单零/多零/self 为零按 §一 分档独立验收。
4. `out=` 仅前向；启用梯度记录且输入需要梯度时按 PyTorch 契约报错。
5. 前反向均在 NPU 执行，无 CPU 计算回退（Dispatcher + profiler 证据）。
6. 确定性开关遵循冻结 PyTorch/torch_npu 契约（设备路径或规定错误留验证记录）。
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

依据：[混合容差标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)。CPU Golden 将量化输入升 float64 独立构造分组乘积；整数前向逐元素完全匹配并核对边界溢出；ACC-001 分组门控乘积、ACC-002 零因子梯度（无零/单零/多零/self 为零）、ACC-003 三维非连续与特殊值变体；NaN 位置/Inf 符号/±0 单列，NaN 内部编码不比较。

### 性能验收标准

- 冻结 203 条于 `test_cases/official_performance.json`；浮点可求导用例前向与反向分别满足 `GPU_kernel_median / NPU_kernel_median >= 0.3`，整数用例验前向。
- 预热 ≥10、采样 ≥30 取中位；原地输入恢复、数据生成、传输与核验在计时外；函数式 / 预分配 out / 原地分别标注。
- 代表用例：P-001 短分组 FP32 前反向分测；P-002 长尾大组 BF16（前向 423075.789 µs 量级）；P-003 三维非幂行内乘积 FP32。

### 内存验收标准

- 额外峰值 ≤ `max(16 MiB, 1.5 × GPU 对照额外峰值)`；物理存储 >500 MiB 时满足峰值 ≤ GPU×1.5 或 workspace ≤ 112 MiB（L2）路线之一。
- workspace 公式计入零因子计数、排除自身乘积、类型转换、掩码及内部临时分配；报告 baseline/peak/extra 三口径与多流回收。

## 兼容性分析

1. 与 scatter 归约族既有目录/符号隔离，不改变 amax/amin 等已合入分支语义。
2. Torch 注册挂公共框架 prod 分支；公共框架未合入时随本任务交付可加载注册及必要公共适配。
3. 公共 ABI、错误码、stream 约定与 ops-sparse 一致，验收工程可独立运行。
4. 兼容回归绑定 CANN 9.2.0-beta.2 + PyTorch/torch_npu 2.10.0 组合，最终验收绑定实际构建与共享库。

## 测试与验收方案

| 项 | 内容 |
| --- | --- |
| 功能/精度 | ATK `atk case`/`atk task`；float64 独立 CPU Golden；原生 + Torch 双套件 |
| 反向 | `torch.autograd.grad` 仅 self / 仅 src / 同时；零因子分档与被排除 self 专项；profiler 证明 NPU |
| 性能 | 203 条 + GPU CSV 对照；Kernel 主口径、Event 参考；原地保存成本计入 |
| 内存 | baseline/peak/extra；分配追踪或 workspace/L2 证据 |
| 交付件 | `task_submission/` 自验证说明、精度/性能/内存报告与日志 |
