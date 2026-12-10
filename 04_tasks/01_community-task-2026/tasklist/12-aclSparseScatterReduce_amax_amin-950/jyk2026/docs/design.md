# aclSparseScatterReduce_amax / aclSparseScatterReduce_amin 算子设计文档（950）

# �求背景（required）

## �求来源

- 任务名称/批次：12 月社区任务「aclSparseScatterReduce_amax 与 aclSparseScatterReduce_amin 算子开发（950）」。
- 合入目标仓：[cann/ops-sparse](https://gitcode.com/cann/ops-sparse)（设计文档 MR 提交至 [cann/cann-ops-competitions](https://gitcode.com/cann/cann-ops-competitions) 对应任务目录）。
- 验收流程：官方 ATK（`atk case` / `atk task`），固定 200 + 随机 800 精度用例、203 条冻结性能清单、内存三口径报告，全部在 950PR 上正式验收。
- 版本基线：CANN `9.2.0-beta.2`、PyTorch `2.10.0`、torch_npu `2.10.0.post6`；对标接口冻结 PyTorch v2.10.0。

## 背景介绍

### 算子功能定位

对标 PyTorch 原生 `torch.scatter_reduce` 的极值分支，按 `index` 把 `src` 中候选值归约写入 `self` 沿 `dim` 轴的目标位置：

| 接口 | 对标 | 作用 |
| --- | --- | --- |
| `aclSparseScatterReduce_amax(handle, self, dim, index, src, include_self, output)` | `torch.scatter_reduce(..., reduce="amax")` | 分组最大值聚合 |
| `aclSparseScatterReduce_amin(handle, self, dim, index, src, include_self, output)` | `torch.scatter_reduce(..., reduce="amin")` | 分组最小值聚合 |

两类入口均覆盖函数式、`out=` 与原地 `scatter_reduce_`，支持 `include_self=True/False`，并交付浮点训练一阶反向（`grad_self`、`grad_src`）。典型场景：图神经网络邻居极值聚合、点云体素特征提取、分段数据上下界统计。

### 业界对标

- ATen 算子：`aten::scatter_reduce.two` / `aten::scatter_reduce.two_out` / `aten::scatter_reduce_.two`，`reduce` 字符串由 Torch 适配层路由到对应设备入口。
- 一阶反向对齐 PyTorch `scatter_reduce_backward`（冻结 [v2.10.0 FunctionsManual.cpp](https://github.com/pytorch/pytorch/blob/v2.10.0/torch/csrc/autograd/FunctionsManual.cpp#L6754-L6772)）：比较掩码 + 计数 + `gather`/`scatter_add` + 均分。
- 语义差异点：并列极值梯度均分且被排除/相等的 `self` 计入分母后自身梯度清零；NaN 内部编码不比较；±0 按冻结 CPU 规则核验。

### 工程形态

- 工程模式：C API（handle + 统一 Tensor 描述）+ Ascend C kernel，host 参数校验、tiling、kernel、构建、导出符号随实现交付。
- 代码落位（计划）：公共声明入 `include/cann_ops_sparse.h`；host/kernel 落 `sparse/scatter_reduce_amax/`、`sparse/scatter_reduce_amin/`（共享骨架，`arch35` 子目录）。
- 仓内近亲：已有 `aclsparseScatter`（SpVec→DnVec 覆盖写，无归约语义）可复用其 handle/stream、host 校验骨架与构建注册方式；本算子新增多源竞争归约、`include_self` 分支与一阶反向。

### 接口规格

设备接口使用统一 Tensor 描述（data、shape、stride、dtype、device、storage_offset），`output` 为调用方可写设备缓冲，原地模式按合法别名关联到 `self`。每个设备入口固定一种归约。

| 参数 | 参数含义 | 数据类型 | 支持数据类型 | 约束 | 形状 | 非法值行为 |
| --- | --- | --- | --- | --- | --- | --- |
| handle | 上下文/设备/流 | ops-sparse handle | 公共类型 | 当前设备 | scalar | 无效返回明确状态码 |
| self | 初值；原地时 I/O | Tensor 描述 | 覆盖冻结支持表（FP32/BF16 验收主力） | 与 src/output 一致 | 冻结合法维数 | dtype/device/shape/布局错误拒绝 |
| dim | 归约轴 | int 属性 | int64 | 合法正负轴 | scalar | 非法轴拒绝 |
| index | 目标轴坐标 | Tensor 描述 | int64 必须，其他位宽按支持表 | 值域 `[0, self.size(dim))` | 与 self 同维 | 越界/shape/device 错误拒绝 |
| src | 候选极值 | Tensor 描述 | 与 self 一致 | 覆盖 index 有效区域 | 与 index 兼容 | 不合法组合拒绝 |
| include_self | 命中位置是否纳入初值 | bool 属性 | bool | True/False | scalar | 非法类型框架拒绝 |
| output | 归约结果 | Tensor 描述 | 与 self 一致 | 可写、合法别名 | self.shape | 容量/重叠/别名不合法拒绝 |
| grad_output | 反向上游梯度 | Tensor | 对应浮点梯度 dtype | 有限值常规验收 | self.shape | shape/dtype/device 错误拒绝 |
| grad_self / grad_src | 反向输出 | Tensor | 对应输入浮点梯度 dtype | 冻结一阶反向公式 | 对应输入 shape | 缺失/回退/超差失败 |

### 数学公式

对 `index` 的每个有效位置 `p`，输出位置 `q` 在 `dim` 轴坐标为 `index[p]`、其余轴与 `p` 相同，`S(q)` 为映射到 `q` 的源位置集合，`R ∈ {max, min}`：

```text
S(q) 为空:                 output[q] = self[q]
S(q) 非空, include_self=F:  output[q] = R(src[p] for p in S(q))
S(q) 非空, include_self=T:  output[q] = R(self[q], src[p] for p in S(q))
```

约束：`self`/`index`/`src` 维数相同；`index.size(d) <= src.size(d)`，`d != dim` 时 `index.size(d) <= self.size(d)`。

# �求分析（required）

## �求描述

以 Ascend C 在 950（arch35）上实现两个真实导出的极值散射归约接口与完整 Torch 三入口路径，FP32/BF16 为验收主力并核验原生支持情况表；前向与一阶反向全程 NPU 执行；精度按独立 CPU Golden 混合容差验收，性能逐例达到 `GPU Kernel 中位 / NPU Kernel 中位 >= 0.3`，内存额外峰值不超过 `max(16 MiB, 1.5 × GPU 对照)` 或 workspace 不超过 L2 112 MiB。

## �求拆解

| # | 必须回答 | 本算子结论 |
| --- | --- | --- |
| 1 | 数学定义与可复用代数量 | 极值散射归约（§2.1 三分支规则）；反向 = 掩码 + 计数均分，可复用 PyTorch Autograd 公式与 NPU 侧比较/计数/scatter_add/gather 依赖 |
| 2 | 接口原型 | 双设备入口各固定一种归约（§2.3）；Torch 侧三类 ATen 签名经 Dispatcher 路由 |
| 3 | 参数规格 | 见「接口规格」固定表；非法 dim/索引越界/别名重叠均按契约拒绝 |
| 4 | 支持数据类型 | FP32、BF16 必须覆盖；FP16/FP64/整数/bool/complex 按冻结支持情况表验证并保留错误语义 |
| 5 | 目标芯片与 arch 映射 | 950PR/950DT（arch35/DAV_3510），L2 标称 112 MiB |
| 6 | 精度要求 | 混合容差（float32 `atol=rtol=2^-13` 等，任务书 §3.2），整数/bool 逐元素全等，特殊值单列 |
| 7 | 性能预期 | 203 条逐例 `GPU/NPU >= 0.3`（任务书 §3.3），预热 ≥10、采样 ≥30 取中位 |
| 8 | 代码架构选型 + 可行性 | host 统一校验/tiling + 双 kernel（前向散射归约、反向计数均分）；SIMD 优先、冲突更新评估原子路径——已排除「Host 预读索引排序」路线（Host 不读 Device 数据，且引入 D2H 同步） |
| 9 | 评测来源 | 官方 ATK + 独立 CPU Golden + GPU（PyTorch 2.10.0 cu126）标杆实测 |

# 详细设计（required）

## 算子分析

### 数学公式

前向见上文三分支规则。一阶反向（有限浮点，`src.shape == index.shape`）：对每个输出位置 `q` 构造相等掩码 `mask[p] = (src[p] == output[q])`，`count(q)` 为计入分母的贡献者数（`include_self=False` 且 `self[q]` 等于结果时 `self` 计入分母但 `grad_self[q]=0`），则 `grad_src[p] = grad_output[q] / count(q) · mask[p]`，未命中位置 `grad_self` 为 0。验收冻结例：`self=[2]`、`src=[2,2]`、`index=[0,0]`、`include_self=False`、上游梯度 1 → `grad_self=[0]`、`grad_src=[1/3,1/3]`，三项之和 2/3 < 1，须保留该分配结果。

### 支持数据类型

| 类别 | 范围 | 说明 |
| --- | --- | --- |
| 值类型 | FP32、BF16（验收主力）；FP16、FP64、有符号/无符号整数、bool、complex 按支持表验证 | 不支持组合保留原生错误语义 |
| 索引类型 | int64 必须，其他原生合法位宽按支持情况表 | 值域 `[0, self.size(dim))` |
| 梯度类型 | 对应浮点梯度 dtype | 仅浮点合法输入且 `src.shape==index.shape` |

### 支持形状

- 任意合法维数（含标量、三维及更高维），维数上限按框架接口规则验证。
- 合法 strided 非连续视图；空 index 仍校验 self/out 全部元数据。
- 代表场景：`src/index=[1024,32]、self=[37,32]、dim=0`；`[513,17]/[41,17]` 并列极值反向；`[7,19,33]/[7,11,33]、dim=1/-2` 高维非连续。

## 算子实现

### 实现方案

#### 总体架构与数据流

```text
Torch 适配层（Dispatcher）
  aten::scatter_reduce.two / .two_out / _.two
    → reduce 路由 amax|amin → 参数/别名/版本计数/当前流检查
        ↓
C API / Host（Validate + Tiling + Launch）
  handle 与元数据校验 → dim 规范化 → 形状/别名检查 → TilingData → 异步下发
        ↓
Device Kernel（Ascend C, arch35）
  前向：output 初始化（← self 或别名）→ 按 index 竞争 max/min（含 include_self 分支）
  反向：相等掩码 + 计数 + gather/scatter_add + 均分
```

amax 与 amin 共享 host 校验、索引线性化、tiling 与反向骨架，仅比较方向与哨兵初值不同。

#### host 侧设计

**分核策略**：满核优先，`coreNum = min(可用核数, ceil(indexNumel / 单核最小元素数))`，小规模自动收缩；按 index 元素均分（余数给前 rem 核）；初始化/掩码清理路径按 `selfNumel` 均分向量拷贝；空 index 不启动归约核，仅保证元数据与 `output←self` 后返回。

**数据分块和内存优化策略**：

- 连续布局用 `DataCopy`/`DataCopyPad` 大块搬入 UB；非连续按 stride 组装或先连续化到 workspace（计入计时与内存统计）。
- index 与 src 成对搬入、对齐消费；UB double buffer 隐藏 MTE2 与向量流水间隙。
- BF16/FP16 比较可升精 FP32 后写回；workspace 用作非连续 gather 缓冲、并列计数与反向掩码，最大验收规模下不超过 112 MiB（L2 路线备案）。

**tilingkey 规划策略**：

| tilingKey | 条件 | 行为 |
| --- | --- | --- |
| CONTIG / STRIDED | 关键轴是否连续 | 紧凑寻址 vs 通用线性化寻址 |
| INCLUDE_SELF_0/1 | include_self | 初值是否参与首轮比较 |
| DTYPE_* | FP32/BF16/… | 比较与写回路径 |
| EMPTY_INDEX | indexNumel==0 | 短路返回 |

**数据检测**（对齐任务书 §2.4）：handle/stream 有效性 → 描述非空 → dtype/device 一致性 → dim 规范化与形状约束 → 索引位宽白名单 → out=/原地别名、重叠与版本计数契约 → 不支持组合返回 `NOT_SUPPORTED` 或与 Torch 一致的异常。

#### kernel 侧设计

Init：绑定 GM 指针与 TilingData，计算本核 index 区间。Process：

1. CopyIn：搬入本 tile 的 index、src，必要时搬入 self/output 片段。
2. Compute（前向）：逐元素计算多维坐标与目标地址；`include_self=false` 首写覆盖、后续比较，或先置哨兵再归约；NaN 按冻结规则「内部编码不比较」，Inf 符号与 ±0 单列核验。
3. CopyOut：写回 output tile。
4. 反向：重算/读取前向极值 → 构造相等掩码 → `count = scatter_add(ones)` → `grad_src = gather(grad_output/count)·mask` → `grad_self` 按 include_self 与并列规则赋值。

```mermaid
flowchart TD
    A[Host Validate + Tiling] --> B{indexNumel == 0?}
    B -->|是| C[output 保留 self 元数据/内容, 返回]
    B -->|否| D[Init: 绑定 GM/本核区间]
    D --> E[CopyIn: index/src tile]
    E --> F[Compute: 散射 max/min 含 include_self]
    F --> G[CopyOut: 写 output]
    G --> H{反向?}
    H -->|是| I[掩码+计数+gather/scatter_add 均分]
    H -->|否| J[异步返回]
    I --> J
```

多源冲突更新采用「原子比较交换」或「先写私有缓冲再归约」保证确定性，避免 Host 预排序；阶段间仅在确有数据依赖处同步。

#### 性能优化要点（终态）

| 优化项 | 预期效果 |
| --- | --- |
| 连续轴大块 DataCopy + double buffer | 隐藏搬运流水，长尾重复索引场景（P-002 量级）逼近 GPU×0.3 门限 |
| 升精比较（BF16→FP32） | 消除比较误差分支，不增加额外 pass |
| 原子竞争写替代 Host 预排序 | 消除 D2H 同步与额外全量排序 kernel |
| 反向掩码/计数融合为单 pass | 减少中间 GM 往返，降低额外内存峰值 |

未实测数字（上表为设计目标，未在本机实测）；上板数据在开发与验收阶段补齐。

## 支持硬件

| 支持的芯片版本 | 涉及 |
| --- | :---: |
| Ascend 950PR / 950DT（arch35/DAV_3510） | √ |
| Atlas A2/A3 | 本任务不交付 |

## 算子约束限制

1. 正式接口名固定为 `aclSparseScatterReduce_amax`、`aclSparseScatterReduce_amin`，大小写与导出、文档一致。
2. 输入输出 dtype/device 一致；原生拒绝的组合由适配层以对应错误拒绝。
3. 索引越界、非法 dim、重叠输出、非法原地修改按契约拒绝。
4. `out=` 用于前向；启用梯度记录且输入需要梯度时按框架规则报错。
5. 前反向均在 NPU 执行，无 CPU 计算回退（profiler 证据）。
6. 确定性模式遵循冻结 PyTorch 版本契约（可重复或明确拒绝并留证据）。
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

依据：[混合容差标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)。原生与 Torch 各固定 200 + 随机 800（ATK）；整数/bool 逐元素全等；NaN/Inf/±0 分类单列；ACC-001/002/003 覆盖邻居极值、并列极值反向、高维非连续；并列回归例（`grad_src=[1/3,1/3]`）须保留。

### 性能验收标准

- 冻结 203 条于 `test_cases/official_performance.json`；逐例前向与合法反向满足 `GPU_kernel_median / NPU_kernel_median >= 0.3`。
- 预热 ≥10 次、正式采样 ≥30 次取中位数；输入恢复、数据生成、传输与校验在计时外。
- 代表用例：P-001 邻居极值 amax FP32；P-002 长尾 amin BF16 原地；P-003 高维非幂 out 前向。

### 内存验收标准

- 额外峰值 ≤ `max(16 MiB, 1.5 × GPU 对照额外峰值)`；物理存储 >500 MiB 时满足峰值 ≤ GPU×1.5 或 workspace ≤ 112 MiB（L2）路线之一。
- 报告 baseline/peak/extra 三口径，别名去重，覆盖分配器之外的实际分配与多 stream 回收。

## 兼容性分析

1. 与既有 `aclsparseScatter` 目录、符号完全隔离，不改变其覆盖写语义。
2. Torch 注册复用目标分支已落地的 scatter_reduce 公共框架，本任务只挂 amax/amin 分支；公共框架未合入时随本任务交付可加载注册。
3. 公共 ABI、错误码、stream 约定与 ops-sparse 一致，验收工程可独立加载运行。
4. 兼容回归绑定 CANN 9.2.0-beta.2 + PyTorch/torch_npu 2.10.0 组合。

## 测试与验收方案

| 项 | 内容 |
| --- | --- |
| 功能/精度 | ATK `atk case`/`atk task`；独立 CPU Golden；原生 + Torch 双套件 |
| 反向 | `torch.autograd.grad` 仅 self / 仅 src / 同时；profiler 证明 NPU 执行 |
| 性能 | 203 条 + GPU CSV 对照；Kernel 主口径、Event 参考 |
| 内存 | baseline/peak/extra；分配追踪或 workspace/L2 证据 |
| 交付件 | `task_submission/` 自验证说明、精度/性能/内存报告与日志 |
