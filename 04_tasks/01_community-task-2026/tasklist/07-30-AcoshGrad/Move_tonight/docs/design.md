# AcoshGrad 算子设计文档

> 任务来源：CANN 训练营 2026 暑期季 · 西北工业大学专场 —— AcoshGrad 算子开发。
> 交付目标仓：`https://gitcode.com/cann/ops-math`；适配硬件：Atlas A2 训练系列产品 / Atlas A3 系列产品。
> 开发语言：Ascend C；本文按社区任务设计模板组织。

# 1. 需求背景（required）

## 1.1 需求来源

AcoshGrad 是反双曲余弦 `acosh` 的反向算子。任务要求参考内置 TBE 实现，
在昇腾 NPU 上使用 Ascend C 实现功能一致、支持动态 Shape 与泛化输入的算子，
并完成设计、开发、自验证与 `ops-math` 仓合入。

## 1.2 参考实现

| 对象 | 路径 |
| --- | --- |
| TBE 动态实现 | `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/acosh_grad.py` |
| 算子原型 | `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/` |
| 910B 信息库 | `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/` |

## 1.3 TBE 实现现状

设前向 `y = acosh(x)`，上游梯度为 `dy`，则：

```text
z = dy / sinh(y)
```

TBE 不直接调用 `sinh`，而是用 `y/8` 的 Taylor 展开配合三次倍角公式近似
`sinh(y)`，以减少高精度 `exp` 链路的开销：

```text
s   = y / 8
p(s)= s * (1 + s² * (1/3! + s² * (1/5! + s² * 1/7!)))
r(v)= 2 * v * sqrt(v² + 1)
sinh(y) ≈ r(r(r(p(s))))
z = dy / r(r(r(p(s))))
```

TBE 为纯 DSL elementwise 实现，无 flowtable 与多模式 TIK 分支：
`classify([y, dy], ELEWISE)` → `variable_shape` → 构造计算图 →
`auto_schedule` → `build`。`float16` 在平台支持时先转 `float32` 计算，
最后回落；`bfloat16` 由 DSL 的 bf16 路径支持。

| 参数 | 方向 | dtype | format | shape |
| --- | --- | --- | --- | --- |
| y | 输入 | float16 / float32 / bfloat16 | ND | 任意 |
| dy | 输入 | 同 y | ND | 与 y 相同 |
| z | 输出 | 同 y | ND | 与 y 相同 |

约束：`y`、`dy` dtype 与 shape 必须一致；输出同 dtype、同 shape；
输入元素总数受 TBE 的 `2147483648` 限制。

# 2. 需求分析（required）

## 2.1 需求描述

在 A2/A3 上用 Ascend C 实现逐元素 AcoshGrad，支持 FP16/FP32/BF16、动态
Shape、非 32B 对齐尾块；计算路径需复刻 TBE 的 Taylor + 三次倍角近似，保证
精度满足 CANN Judge 默认阈值；全核场景性能不低于 TBE 的 95%。

## 2.2 需求拆解

| 编号 | 需求 | 说明 |
| --- | --- | --- |
| R01 | 复刻 TBE `dy / sinh(y)` 近似路径 | Taylor + 三次 `r(v)` 倍角 |
| R02 | 支持 FP16/FP32/BF16 | FP16 升 FP32 计算，BF16 建议 FP32 中间 |
| R03 | 输入同 shape/dtype，无广播 | Host 强校验 |
| R04 | 动态 Shape 与非对齐尾块 | Tiling 运行时计算 |
| R05 | 特殊值语义 | `y=0` → Inf；NaN/Inf 按 IEEE 传播 |
| R06 | 精度与性能达标 | CANN Judge + 95% TBE |

## 2.3 约束与边界

- 仅支持 ND；非连续输入由 `AutoContiguous` 转换。
- `y`、`dy` 必须同 shape、同 dtype，否则失败。
- 定义域仅 `y >= 0`；`y = 0` 时分母为 0，输出 ±Inf，与 TBE 一致。
- 输入元素总数不超过 2³¹；超出时 Host 返回失败。
- 不引入任务书之外的属性或数据类型。

# 3. 详细设计（required）

## 3.1 算子分析

### 3.1.1 数学路径

```text
s    = 0.125 * y
s2   = s * s
poly = 1/5040
poly = 1/120 + s2 * poly
poly = 1/6   + s2 * poly
p    = s + s * s2 * poly
v1   = 2 * p * sqrt(p² + 1)
v2   = 2 * v1 * sqrt(v1² + 1)
v3   = 2 * v2 * sqrt(v2² + 1)
z    = dy / v3
```

其中 `1/3! = 1/6`、`1/5! = 1/120`、`1/7! = 1/5040`。三次倍角将近似区间
扩展到 TBE 覆盖的输入范围。

### 3.1.2 数据类型

| dtype | 中间精度 | 输出 |
| --- | --- | --- |
| FP32 | FP32 | FP32 |
| FP16 | FP32 | Cast 回 FP16 |
| BF16 | FP32 | 按 BF16 舍入 |

采用 FP32 中间计算可避免 FP16 在 `sqrt`、`div` 链路上的累计误差，同时
与 TBE 的高精度路径保持一致。

## 3.2 工程结构

```text
acosh_grad/
├── docs/
│   ├── aclnnAcoshGrad.md
│   └── design.md
├── examples/
├── op_host/
│   ├── acosh_grad_def.cpp
│   ├── acosh_grad_infershape.cpp
│   ├── acosh_grad_tiling.cpp
│   └── CMakeLists.txt
├── op_kernel/
│   ├── acosh_grad.cpp
│   ├── acosh_grad.h
│   ├── acosh_grad_tiling_data.h
│   └── CMakeLists.txt
├── tests/
└── README.md
```

## 3.3 Host 侧设计

### 3.3.1 算子定义与 InferShape

- 输入 `y`、`dy`，输出 `z`；无属性。
- dtype 支持 FP16/FP32/BF16；format 为 ND。
- `z.shape = y.shape`、`z.dtype = y.dtype`；校验 `y/dy` 的 shape、dtype、
  format 一致。

### 3.3.2 Tiling 策略

```text
totalNum    = shapeSize(y)
blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), gmAlignElem)
blockNum    = CeilDiv(totalNum, blockFactor)
```

- 小 Shape（`totalNum <= 2048`）单核，降低启动与同步开销；
- 大 Shape 满核划分，尾核处理剩余元素；
- UB 预算按双缓冲：两输入 + 一输出 + FP32 临时 Tensor；
- 单 Tile 元素数按 UB 容量与 32B 对齐计算，尾 Tile 单独记录长度。

### 3.3.3 TilingKey 与 TilingData

| key | dtype | 策略 |
| ---: | --- | --- |
| 1000 | FP16 | 双缓冲流水 |
| 1001 | FP32 | 双缓冲流水 |
| 1002 | BF16 | 双缓冲流水 |

TilingData：`totalNum`、`blockFactor`、`tileNum`、`tileDataNum`、
`tailDataNum`、`dtypeMode`。小 Shape 可选静态分支，但不改变对外语义。

## 3.4 Kernel 侧设计

### 3.4.1 流程

```text
GM(y, dy) -> CopyIn(双缓冲) -> Cast(FP32) -> Taylor + 三次倍角 -> Div
          -> Cast(原 dtype) -> CopyOut -> GM(z)
```

### 3.4.2 计算细节

1. FP16/BF16 `Cast` 到 FP32；
2. `Muls(y, 0.125)` 得 `s`，`Mul(s, s)` 得 `s2`；
3. 按 Horner 顺序生成 `p(s)`，减少中间 Tensor；
4. `r(v)` 使用 `Mul(v,v)` → `Adds(1)` → `Sqrt` → `Mul(v)` → `Muls(2)`；
5. 连续执行三次 `r(v)` 得到 `sinhApprox`；
6. `Div(dy, sinhApprox)` 得 `z`，按目标 dtype 回落并写回。

所有中间量使用复用 UB Tensor，按流水依赖插入同步，避免读写相关。

### 3.4.3 特殊值

- `y = 0`：`sinhApprox = 0`，`dy/0` 按 IEEE 产生 ±Inf；
- `y < 0`：公式外推，结果与 TBE 一致；
- NaN：经 `sqrt`/`div` 传播为 NaN；
- Inf：按浮点运算规则传播。

## 3.5 精度设计

- FP16/BF16 全程 FP32 中间计算，仅最终一次舍入；
- 多项式系数与 Horner 顺序与 TBE 对齐，避免近似路径差异；
- Golden 使用 TBE 同款近似或 FP64 `dy/sinh(y)` 对照，按 CANN Judge
  默认阈值判定；
- 对 `y` 接近 0、接近 1、较大值分别取样，覆盖近似误差敏感区间。

## 3.6 性能设计

- 两输入一输出双缓冲，搬运与计算重叠；
- 中间 Tensor 复用，降低 UB 占用并提升 Tile 大小；
- 小 Shape 单核快路径；
- 批量向量指令完成逐元素计算，不逐元素标量访问；
- 性能测试与 TBE 使用相同输入、Stream、预热与重复次数。

## 3.7 测试方案

| 类别 | 内容 |
| --- | --- |
| Shape | 1、7、33、1024、4096、非对齐尾块 |
| dtype | FP16、FP32、BF16 |
| 数值范围 | `y ∈ [0, 1e-6]`、`[1e-3, 1]`、`[1, 100]`、大值 |
| 特殊值 | `y=0`、NaN、+Inf、`dy` 含 Inf/NaN |
| 动态 | 不同 Shape 连续调用 |
| 精度 | CANN Judge 默认阈值 |
| 性能 | 全核大 Shape ≥ TBE 95% |

# 4. 交付件

设计文档、aclnn API 文档、算子工程、README、自验证报告与性能对比数据。

# 5. 风险与规避

| 风险 | 规避 |
| --- | --- |
| 近似路径与 TBE 不一致 | 复刻 Taylor 阶数与三次倍角顺序 |
| `y→0` 除零误差 | 专项边界用例，按 IEEE 语义比对 |
| FP16 累积误差 | FP32 中间计算，单次回落 |
| 中间 Tensor 过多 | Horner 复用 + UB 预算重算 |
| 动态 Shape Tiling 误差 | 运行时计算并保留尾块校验 |

# 6. 验收标准

| 项 | 标准 |
| --- | --- |
| 功能 | 三 dtype、动态 Shape、特殊值正确 |
| 精度 | CANN Judge 默认阈值 |
| 性能 | 全核场景 ≥ TBE 95% |
| 泛化 | 验收泛化用例全部通过 |
| 文档 | 设计、API、README、自验证报告完整 |
