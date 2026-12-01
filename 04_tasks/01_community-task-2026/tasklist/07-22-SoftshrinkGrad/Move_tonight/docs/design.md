# SoftshrinkGrad 算子设计文档

> 任务来源：CANN 训练营 2026 暑期季 · 西安交通大学专场 —— SoftshrinkGrad 算子开发。
> 交付目标仓：`https://gitcode.com/cann/ops-nn`；适配硬件：Atlas A2 训练系列产品 / Atlas A3 系列产品。
> 开发语言：Ascend C；本文按社区任务设计模板组织。

# 1. 需求背景（required）

## 1.1 需求来源

SoftshrinkGrad 是 Softshrink 激活函数的反向算子，内置接口为
`aclnnSoftshrinkBackward` / TBE `SoftShrinkGrad`。任务要求使用 Ascend C
重写该算子，功能、数据类型、属性和边界语义与 TBE 对齐，并完成设计、开发、
自验证与 `ops-nn` 仓合入。

## 1.2 参考实现

| 对象 | 路径 |
| --- | --- |
| TBE 实现 | `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/` |
| 算子原型 | `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/` |
| 910B 信息库 | `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/` |

## 1.3 TBE 实现现状

Softshrink 正向函数：

```text
softshrink(x) = x - lambd , x >  lambd
                x + lambd , x < -lambd
                0         , -lambd <= x <= lambd
```

反向梯度只保留「死区」之外的梯度：

```text
dead[i]     = |input_x[i]| <= lambd
output_y[i] = dead[i] ? 0 : input_grad[i]
```

边界 `input_x == lambd` 与 `input_x == -lambd` 均输出 0。TBE 为逐元素
实现，不支持广播；比较结果按逻辑真假参与选择。

| 参数 | 方向 | dtype | format | shape |
| --- | --- | --- | --- | --- |
| input_grad | 输入 | float16 / float32 / bfloat16 | ND | 任意 |
| input_x | 输入 | 同 input_grad | ND | 与 input_grad 相同 |
| lambd | 属性 | float | - | 标量，默认 0.5，要求 ≥ 0 |
| output_y | 输出 | 同 input_grad | ND | 与 input_grad 相同 |

# 2. 需求分析（required）

## 2.1 需求描述

在 A2/A3 上用 Ascend C 实现逐元素 SoftshrinkGrad，支持 FP16/FP32/BF16、
`lambd ≥ 0`、动态 Shape、非 32B 对齐尾块；精度满足 CANN Judge 默认阈值；
全核场景性能不低于 TBE 的 95%。

## 2.2 需求拆解

| 编号 | 需求 | 说明 |
| --- | --- | --- |
| R01 | `|x| > lambd` 透传梯度，否则 0 | 边界 ±lambd 输出 0 |
| R02 | FP16/FP32/BF16 | FP16/BF16 升 FP32 计算 |
| R03 | `lambd` 属性 | 默认 0.5，Host 校验非负 |
| R04 | 同 shape/dtype、无广播 | Host 强校验 |
| R05 | 动态 Shape + 尾块 | Tiling 运行时计算 |
| R06 | 精度/性能 | CANN Judge + 95% TBE |

## 2.3 约束与边界

- 仅支持 ND；非连续输入由 `AutoContiguous` 转换。
- `input_grad`、`input_x` 同 shape、同 dtype，否则返回失败。
- `lambd < 0` 时 Host 返回参数错误；`lambd = 0` 时全部位置透传梯度。
- NaN 输入：`|NaN| <= lambd` 为假，按透传处理，与 TBE 比较语义一致。
- 输出与输入同 shape、dtype、format。

# 3. 详细设计（required）

## 3.1 算子分析

### 3.1.1 数学公式

```text
y[i] = (abs(x[i]) <= lambd) ? 0 : grad[i]
```

等价写法：

```text
y[i] = (x[i] > lambd || x[i] < -lambd) ? grad[i] : 0
```

### 3.1.2 数据类型

| dtype | 计算精度 | 说明 |
| --- | --- | --- |
| FP32 | FP32 | 直接比较与选择 |
| FP16 | FP32 | Cast 后计算，结果回落 |
| BF16 | FP32 | Cast 后计算，按 BF16 舍入 |

## 3.2 工程结构

```text
softshrink_grad/
├── docs/
│   ├── aclnnSoftshrinkBackward.md
│   └── design.md
├── examples/
├── op_host/
│   ├── softshrink_grad_def.cpp
│   ├── softshrink_grad_infershape.cpp
│   ├── softshrink_grad_tiling.cpp
│   └── CMakeLists.txt
├── op_kernel/
│   ├── softshrink_grad.cpp
│   ├── softshrink_grad.h
│   ├── softshrink_grad_tiling_data.h
│   └── CMakeLists.txt
├── tests/
└── README.md
```

## 3.3 Host 侧设计

### 3.3.1 算子定义与 InferShape

- 输入 `input_grad`、`input_x`，属性 `lambd`（float），输出 `output_y`。
- dtype 支持 FP16/FP32/BF16；format 为 ND。
- `output_y.shape = input_grad.shape`、dtype 与输入一致；校验两输入
  shape/dtype/format 一致，`lambd >= 0`。

### 3.3.2 Tiling 策略

```text
totalNum    = shapeSize(input_grad)
blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), gmAlignElem)
blockNum    = CeilDiv(totalNum, blockFactor)
```

- `totalNum <= 2048` 单核执行；
- 大 Shape 满核切分，尾核处理剩余元素；
- UB 预算：两输入 + 一输出双缓冲，FP16/BF16 额外 FP32 临时 Tensor；
- Tile 元素数按 UB 容量与 32B 对齐计算，尾 Tile 记录有效长度。

### 3.3.3 TilingKey 与 TilingData

| key | dtype |
| ---: | --- |
| 0 | FP16 |
| 1 | FP32 |
| 2 | BF16 |

TilingData：`totalNum`、`blockFactor`、`tileNum`、`tileDataNum`、
`tailDataNum`、`lambd`。

## 3.4 Kernel 侧设计

### 3.4.1 流程

```text
GM(input_grad, input_x) -> CopyIn(双缓冲) -> Cast(FP32)
                        -> Abs -> CompareScalar(<= lambd) -> Select
                        -> Cast(原 dtype) -> CopyOut -> GM(output_y)
```

### 3.4.2 计算细节

1. FP16/BF16 输入 `Cast` 到 FP32；
2. `Abs(x)` 得到绝对值；
3. `CompareScalar(absX, lambd, LE)` 生成死区掩码；
4. `Select(0, grad, deadMask)` 得到输出；
5. 按目标 dtype `Cast` 后写回。

比较使用 `LE`，保证 `x = ±lambd` 落在死区输出 0；`lambd = 0` 时仅
`x = 0` 输出 0，其余透传。

### 3.4.3 搬运与尾块

每核按 `GetBlockIdx()` 计算起止元素；尾 Tile 使用 `DataCopyPad` 按有效
长度搬运；输出地址以本核起点为基址，各核写区间互不重叠。

## 3.5 精度设计

- 选择类算子不引入额外数值误差，FP16/BF16 仅 Cast 舍入；
- `lambd` 以 FP32 下发，比较在 FP32 域完成；
- Golden：按公式直接生成 0 或 `grad`；
- 边界与特殊值专项覆盖：`±lambd`、`±lambd±eps`、0、NaN、Inf；
- 精度判定按 CANN Judge 默认阈值。

## 3.6 性能设计

- 两输入一输出双缓冲，搬运与计算重叠；
- 小 Shape 单核快路径；
- 批量 `Abs/Compare/Select`，不逐元素标量处理；
- Tile 大小按平台 UB 计算，不硬编码；
- 性能对比使用相同输入、Stream、预热与重复次数。

## 3.7 测试方案

| 类别 | 内容 |
| --- | --- |
| 边界 | `x = lambd`、`x = -lambd`、`±lambd±eps` |
| 特殊值 | 0、NaN、+Inf、-Inf |
| dtype | FP16、FP32、BF16 |
| lambd | 0、0.5、1、较大值 |
| Shape | 1、7、33、1024、1024×1024、非对齐尾块 |
| 精度 | CANN Judge 默认阈值 |
| 性能 | 全核大 Shape ≥ TBE 95% |

# 4. 交付件

设计文档、aclnn API 文档、算子工程、README、自验证报告与性能对比数据。

# 5. 风险与规避

| 风险 | 规避 |
| --- | --- |
| 边界比较方向错误 | 统一使用 `|x| <= lambd` 死区语义 + 专项用例 |
| lambd 负数未拦截 | Host 参数校验 |
| FP16 比较精度偏差 | FP32 域比较 |
| 非对齐尾块越界 | `DataCopyPad` + 尾块长度校验 |
| 小 Shape 多核开销 | 单核阈值快路径 |

# 6. 验收标准

| 项 | 标准 |
| --- | --- |
| 功能 | 三 dtype、lambd 边界与特殊值正确 |
| 精度 | CANN Judge 默认阈值 |
| 性能 | 全核场景 ≥ TBE 95% |
| 泛化 | 验收泛化用例全部通过 |
| 文档 | 设计、API、README、自验证报告完整 |
