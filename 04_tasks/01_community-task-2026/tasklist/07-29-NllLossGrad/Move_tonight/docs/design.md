# NllLossGrad 算子设计文档

> 任务来源：CANN 训练营 2026 暑期季 · 西北工业大学专场 —— NllLossGrad 算子开发。
> 交付目标仓：`https://gitcode.com/cann/ops-nn`；适配硬件：Atlas A2 训练系列产品 / Atlas A3 系列产品。
> 开发语言：Ascend C；本文按社区任务设计模板组织。

# 1. 需求背景（required）

## 1.1 需求来源

NllLossGrad 是负对数似然损失 `NLLLoss` 的反向算子。任务要求参考内置 TBE
实现，在昇腾 NPU 上使用 Ascend C 实现功能一致的算子，覆盖 1D/2D 输入、
三种 reduction、`ignore_index` 与非法 target 场景，并完成设计、开发、
自验证与 `ops-nn` 仓合入。

## 1.2 参考实现

| 对象 | 路径 |
| --- | --- |
| TBE 实现 | `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/nll_loss_grad.py` |
| 算子原型 | `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/` |
| 910B 信息库 | `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/` |

## 1.3 TBE 实现现状

输入 `x` 为 `[C]` 或 `[N,C]`，`y_grad`、`target`、`weight`、`total_weight`
为一维。前向 `NLLLoss` 只取 target 列的负值，因此反向梯度只在 target 位置
非零：

```text
valid(i) = (0 <= target[i] < C) && (target[i] != ignore_index)

s(i) = y_grad[i]                                  , reduction = none
       y_grad[0]                                  , reduction = sum
       div_no_nan(y_grad[0], total_weight[0])     , reduction = mean

x_grad[i,j] = -weight[j] * s(i) , valid(i) && j == target[i]
              0                 , otherwise
```

`x` 为 `[C]` 时按 `N=1` 处理。TBE 使用 flowtable 传递 tiling，按 `key=2000`
（NormalWeight）与 `key=2001`（BigWeight）两条路径执行。

| 参数 | 方向 | dtype | format | shape |
| --- | --- | --- | --- | --- |
| x | 输入 | float16 / float32 / bfloat16 | ND | `[C]` 或 `[N,C]` |
| y_grad | 输入 | 同 x | ND | `[N]` 或 `[1]` |
| target | 输入 | int32 / int64 / uint8 | ND | `[N]` |
| weight | 输入 | 同 x | ND | `[C]` |
| total_weight | 输入 | 同 x | ND | `[1]` |
| x_grad | 输出 | 同 x | ND | 同 x |

属性：`reduction`（none/sum/mean）、`ignore_index`（int，默认 -100）。

# 2. 需求分析（required）

## 2.1 需求描述

在 A2/A3 上用 Ascend C 实现 NllLossGrad，支持 FP16/FP32/BF16、1D/2D 输入、
三种 reduction、三种 target dtype、`ignore_index` 与非法 target；输出与 `x`
同 shape；精度满足 CANN Judge 默认阈值；全核场景性能不低于 TBE 的 95%。

## 2.2 需求拆解

| 编号 | 需求 | 说明 |
| --- | --- | --- |
| R01 | 仅 target 位置非零的稀疏梯度语义 | 与 TBE 一致 |
| R02 | none/sum/mean 三种缩放 | mean 使用 `div_no_nan` |
| R03 | 1D/2D 输入 | `[C]` 按 `N=1` 处理 |
| R04 | 非法 target / ignore_index | 输出保持 0 |
| R05 | FP16/FP32/BF16 + 三种 target dtype | 半精度内部 FP32 |
| R06 | 精度/性能 | CANN Judge + 95% TBE |

## 2.3 约束与边界

- 仅支持 ND；非连续输入由 `AutoContiguous` 转换。
- `weight` 长度必须等于 `C`；`target` 长度等于 `N`。
- `target < 0`、`target >= C`、`target == ignore_index` 时该行输出全 0。
- `reduction=mean` 且 `total_weight=0` 时按 `div_no_nan` 返回 0，避免除零。
- `y_grad` 在 sum/mean 下按标量读取；none 下按行读取。
- 输出 shape、dtype、format 与 `x` 一致。

# 3. 详细设计（required）

## 3.1 算子分析

### 3.1.1 计算语义

每个输出元素独立判断：

```text
for i in [0, N), j in [0, C):
    t = target[i]
    if valid(i) and j == t:
        s = scale(i)
        x_grad[i,j] = -weight[t] * s
    else:
        x_grad[i,j] = 0
```

### 3.1.2 两种实现策略

| 策略 | 条件 | 做法 |
| --- | --- | --- |
| NormalWeight | `weight` 与一个输出 Tile 可放入 UB | 整段搬入 `weight`，预乘 `-s`，按行/多行清零并写 target 列 |
| BigWeight | `C` 很大，完整 `weight` 或输出行放不进 UB | 逐行读 target，按列 Tile 清零写回；有效时只读取 `weight[t]` 写单点 |

Host 根据 UB 容量自动选择策略，对应 `bigWeight=0/1`。

## 3.2 工程结构

```text
nll_loss_grad/
├── docs/
│   ├── aclnnNllLossBackward.md
│   └── design.md
├── examples/
├── op_host/
│   ├── nll_loss_grad_def.cpp
│   ├── nll_loss_grad_infershape.cpp
│   ├── nll_loss_grad_tiling.cpp
│   └── CMakeLists.txt
├── op_kernel/
│   ├── nll_loss_grad.cpp
│   ├── nll_loss_grad.h
│   ├── nll_loss_grad_tiling_data.h
│   └── CMakeLists.txt
├── tests/
└── README.md
```

## 3.3 Host 侧设计

### 3.3.1 算子定义与 InferShape

- 5 输入 1 输出；属性 `reduction`、`ignore_index`。
- `x_grad.shape = x.shape`、`x_grad.dtype = x.dtype`。
- 校验：`x` rank ∈ {1,2}；`weight` 长度 = `C`；`target` 长度 = `N`；
  `y_grad` 长度符合 reduction；dtype 一致；`reduction` 合法。

### 3.3.2 Tiling 策略

```text
N, C = shape(x)
scale = 1                                , reduction = none/sum
        div_no_nan(y_grad[0], total_weight[0]) , reduction = mean
```

- 计算 `weight` 字节数与单输出 Tile 字节数，判断 NormalWeight/BigWeight；
- NormalWeight：按行分核，每核处理若干完整行；
- BigWeight：按行分核，行内按列 Tile 清零，再写单点；
- 多核按 `N` 切分，核间输出行不重叠，无需跨核同步；
- UB 预留 `weight`、输出 Tile、target 缓存与 FP32 临时量。

### 3.3.3 TilingKey 与 TilingData

| key | dtype | 策略 |
| ---: | --- | --- |
| 0 | FP16 | NormalWeight |
| 1 | FP32 | NormalWeight |
| 2 | BF16 | NormalWeight |
| 3 | FP16 | BigWeight |
| 4 | FP32 | BigWeight |
| 5 | BF16 | BigWeight |

TilingData：`N`、`C`、`reduction`、`ignoreIndex`、`scale`、`bigWeight`、
`lineTile`、`colTile`、`tailCol`、核间行范围。

## 3.4 Kernel 侧设计

### 3.4.1 NormalWeight

1. 搬入 `weight[0:C]`，FP16/BF16 转 FP32；
2. `sum/mean` 预乘 `-scale`；`none` 保持原值，逐行乘 `-y_grad[i]`；
3. 每行输出 Tile 先 `Duplicate(0)` 清零；
4. 读 `target[i]`，合法且非 ignore 时把 `-weight[target] * s` 写入目标列；
5. 连续写回 `x_grad` 行。

### 3.4.2 BigWeight

1. 逐行处理，按列 Tile 清零并写回；
2. 读 `target[i]`，非法或 ignore 时该行结束；
3. 合法时读取一次 `weight[target[i]]`，计算 `-weight * s`；
4. 用单点写回把梯度写到目标列，尾 Tile 修正列偏移。

### 3.4.3 边界与同步

- `target` 读取后先做范围判断，禁止越界访问 `weight`；
- `mean` 的 `total_weight=0` 走 `div_no_nan` 返回 0；
- 各核只写自己负责的行，无跨核依赖，不使用原子操作；
- 半精度在 UB 内转 FP32 计算，写回前按目标 dtype 舍入。

## 3.5 精度设计

- FP16/BF16 内部 FP32 计算与缩放，最终一次舍入；
- `scale` 以 FP32 计算；`div_no_nan` 与 TBE 语义一致；
- Golden：按公式用 FP64 计算后逐元素比较；
- 非法 target、ignore_index、`total_weight=0` 单独覆盖；
- 精度判定按 CANN Judge 默认阈值。

## 3.6 性能设计

- NormalWeight 复用整段 `weight`，输出连续写回；
- BigWeight 只随机读取一个 `weight` 元素，避免整行 `weight` 搬运；
- 按行分核，负载均衡；行数少于核数时按行拆分列 Tile；
- 清零与写回使用批量向量指令，不逐元素标量写；
- 性能对比使用相同输入、Stream、预热与重复次数。

## 3.7 测试方案

| 类别 | 内容 |
| --- | --- |
| reduction | none / sum / mean |
| 输入维度 | `[C]`、`[N,C]` |
| target | 合法、负数、越界、ignore_index、int32/int64/uint8 |
| dtype | FP16、FP32、BF16 |
| 边界 | N=1、C=1、C 很大触发 BigWeight、非对齐尾块 |
| 特殊值 | `total_weight=0`、Inf/NaN |
| 精度 | CANN Judge 默认阈值 |
| 性能 | NormalWeight/BigWeight 分别 ≥ TBE 95% |

# 4. 交付件

设计文档、aclnn API 文档、算子工程、README、自验证报告与性能对比数据。

# 5. 风险与规避

| 风险 | 规避 |
| --- | --- |
| target 越界读 weight | 先校验范围再访存 |
| mean 除零 | `div_no_nan` 语义 + 专项用例 |
| BigWeight 输出写放大 | 按列 Tile 清零，减少无效写 |
| 多核行划分不均 | 按行数动态分配，必要时列内再切分 |
| FP16 缩放误差 | FP32 计算，最终单次舍入 |

# 6. 验收标准

| 项 | 标准 |
| --- | --- |
| 功能 | 三种 reduction、1D/2D、非法 target 与 ignore_index 正确 |
| 精度 | CANN Judge 默认阈值 |
| 性能 | 全核场景 ≥ TBE 95% |
| 泛化 | 验收泛化用例全部通过 |
| 文档 | 设计、API、README、自验证报告完整 |
