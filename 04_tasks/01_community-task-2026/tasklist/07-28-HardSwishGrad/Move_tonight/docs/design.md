# HardSwishGrad 算子设计文档

> 任务来源：CANN 训练营 2026 暑期季 · 西北工业大学专场 —— HardSwishGrad 算子开发。
> 交付目标仓：`https://gitcode.com/cann/ops-nn`；适配硬件：Atlas A2 训练系列产品 / Atlas A3 系列产品。
> 开发语言：Ascend C；本文按社区任务设计模板组织。

# 1. 需求背景（required）

## 1.1 需求来源

HardSwishGrad 是 HardSwish 激活函数的反向算子，内置实现为
`aclnnHardSwishBackward` / TBE `hard_swish_grad`。任务要求使用 Ascend C
重写该算子，功能、数据类型、格式与边界语义与 TBE 对齐，并完成设计、开发、
自验证与 `ops-nn` 仓合入。

## 1.2 参考实现

| 对象 | 路径 |
| --- | --- |
| 动态 TBE | `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/dynamic/hard_swish_grad.py` |
| 静态 TBE | `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/hard_swish_grad.py` |
| 算子原型 | `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/nonlinear_fuc_ops.h` |
| 910B 信息库 | `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/kernel/config/ascend910b/ops_legacy/hard_swish_grad.json` |

## 1.3 TBE 实现现状

HardSwish 前向及其导数：

```text
hardswish(x) = x * clamp(x + 3, 0, 6) / 6

d hardswish(x) / dx = 0            , x < -3
                       x/3 + 0.5   , -3 <= x <= 3
                       1            , x > 3

y = grad * d hardswish(x) / dx
```

TBE 使用严格比较 `lt` / `gt`：`x == -3`、`x == 3` 均落入中间分支并取
`x/3 + 0.5`。`float16` 路径先升 `float32` 计算再回落；`float32`/`bfloat16`
路径对 NaN 输入输出常量系数 `1`（即 `y = grad`）。实现必须保持这些细节。

| 参数 | 方向 | dtype | format | shape |
| --- | --- | --- | --- | --- |
| grad | 输入 | float16 / float32 / bfloat16 | ND / NC1HWC0 / FRACTAL_NZ | 任意 |
| x | 输入 | 同 grad | 同 grad | 与 grad 相同 |
| y | 输出 | 同 grad | 同 grad | 与 grad 相同 |

算子不支持广播；`grad` 与 `x` 的 shape、dtype、format 必须一致。

# 2. 需求分析（required）

## 2.1 需求描述

在 A2/A3 上用 Ascend C 实现逐元素 HardSwishGrad，支持 FP16/FP32/BF16，
支持非 32B 对齐尾块与动态 Shape；精度满足 CANN Judge 默认阈值，全核场景
性能不低于 TBE 的 95%。

## 2.2 需求拆解

| 编号 | 需求 | 说明 |
| --- | --- | --- |
| R01 | 分段导数公式与 TBE 完全一致 | 严格比较、边界点归中间分支 |
| R02 | FP16/FP32/BF16 三 dtype | FP16 升 FP32 计算 |
| R03 | NaN 语义 | 输出系数 1，即 `y = grad` |
| R04 | 无广播、同 shape/dtype | Host 侧强校验 |
| R05 | 动态 Shape + 非对齐尾块 | Tiling 按运行时元素数计算 |
| R06 | 精度/性能达标 | CANN Judge + 95% TBE |

## 2.3 约束与边界

- 仅支持 ND 连续输入；非连续输入由 `AutoContiguous` 转换。
- `grad`、`x` 必须同 shape、同 dtype；否则返回失败。
- `x` 中的 ±3 边界按中间分支处理；NaN 按 TBE 常量分支处理。
- 浮点 Inf 输入按 IEEE 语义参与比较与计算。
- 输出与输入同 shape、同 dtype、同 format。

# 3. 详细设计（required）

## 3.1 算子分析

### 3.1.1 语义

```text
middle = x * (1/3) + 0.5
tmp    = select(x < -3, 0, middle)
coef   = select(x >  3, 1, tmp)
y      = grad * coef
```

NaN 分支在 FP32/BF16 路径上独立判定：`x != x` 时 `coef = 1`。

### 3.1.2 数据类型

| dtype | 计算精度 | 说明 |
| --- | --- | --- |
| FP32 | FP32 | 直接计算 |
| FP16 | FP32 | Cast 后计算，结果 Cast 回 FP16 |
| BF16 | FP32 | Cast 后计算，按 BF16 舍入回写 |

## 3.2 工程结构

```text
hard_swish_grad/
├── docs/
│   ├── aclnnHardSwishBackward.md
│   └── design.md
├── examples/
├── op_host/
│   ├── hard_swish_grad_def.cpp
│   ├── hard_swish_grad_infershape.cpp
│   ├── hard_swish_grad_tiling.cpp
│   └── CMakeLists.txt
├── op_kernel/
│   ├── hard_swish_grad.cpp
│   ├── hard_swish_grad.h
│   ├── hard_swish_grad_tiling_data.h
│   └── CMakeLists.txt
├── tests/
└── README.md
```

## 3.3 Host 侧设计

### 3.3.1 算子定义与 InferShape

- 输入 `grad`、`x`，输出 `y`；dtype 支持 FP16/FP32/BF16；format 支持
  ND/NC1HWC0/FRACTAL_NZ（按目标仓注册能力）。
- InferShape 直接令 `y.shape = grad.shape`，同时校验 `grad/x` 的 shape、
  dtype、format 一致，否则返回失败。

### 3.3.2 Tiling 策略

逐元素算子，Host 将输入展平为一维：

```text
totalNum = shapeSize(grad)
blockFactor = CeilDiv(totalNum, coreNum) 并按 32B 对齐向上取整
blockNum = CeilDiv(totalNum, blockFactor)
```

- `totalNum <= 2048` 时单核执行，减少启动开销；
- 大 Shape 满核划分，尾核按剩余元素数处理；
- UB 按双缓冲计算：`bytesPerElem = 3 × BUFFER_NUM × sizeof(T)`，
  FP16/BF16 额外预留 FP32 临时 Tensor；
- `tileNum` 与尾块元素数随 TilingData 下发。

### 3.3.3 TilingKey

| key | dtype |
| ---: | --- |
| 0 | FP16 |
| 1 | FP32 |
| 2 | BF16 |

TilingData 字段：`totalNum`、`blockFactor`、`tileNum`、`tileDataNum`、
`tailDataNum`、`nanToCoefOne` 标志。

## 3.4 Kernel 侧设计

### 3.4.1 流程

```text
GM(grad, x) -> CopyIn(双缓冲) -> Compute -> CopyOut -> GM(y)
```

每核按 `GetBlockIdx()` 计算起止元素；尾 Tile 使用 `DataCopyPad` 按有效
长度搬运，避免越界读写。

### 3.4.2 计算实现

1. FP16/BF16 输入 `Cast` 到 FP32；
2. `Muls(x, 1/3)` + `Adds(0.5)` 得到 `middle`；
3. `CompareScalar(x, -3, LT)` 与 `CompareScalar(x, 3, GT)` 生成掩码；
4. `Select(0, middle, ltMask)`、`Select(1, middle, gtMask)` 得到 `coef`；
5. NaN 处理：`Compare(x, x, NE)` 生成 NaN 掩码，`Select(1, coef, nanMask)`；
6. `Mul(grad, coef)` 得到输出，按目标 dtype `Cast` 后写回。

比较与选择均按逻辑真假参与，不使用逐位相等判断。

### 3.4.3 精度说明

- FP16 全程 FP32 中间计算，最后一次舍入；
- BF16 按 BF16 舍入输出，保持与 TBE 一致；
- 边界 `±3`、NaN、Inf 单独用例覆盖；
- Golden 按 TBE 公式与中间精度生成。

## 3.5 性能设计

- 两输入一输出双缓冲，计算与搬运重叠；
- 单核小 Shape 快路径，避免多核同步开销；
- 所有比较/选择使用批量向量指令，不逐元素 `GetValue/SetValue`；
- Tile 大小按平台 UB 计算，不硬编码；
- 性能对比使用相同输入、Stream、预热次数与重复次数。

## 3.6 测试方案

| 类别 | 内容 |
| --- | --- |
| 边界 | `x = -3`、`x = 3`、`x = -3±eps`、`x = 3±eps` |
| 特殊值 | NaN、+Inf、-Inf、±0 |
| dtype | FP16、FP32、BF16 |
| Shape | 1、7、33、1024、1024×1024、非对齐尾块 |
| 动态 | 同一算子多次不同 Shape 调用 |
| 精度 | CANN Judge 默认阈值 |
| 性能 | 全核大 Shape 对比 TBE，≥95% |

# 4. 交付件

设计文档、aclnn API 文档、算子工程、README、CANN Judge 通过截图与性能
对比报告。

# 5. 风险与规避

| 风险 | 规避 |
| --- | --- |
| NaN 语义与 TBE 不一致 | 独立 NaN 掩码分支并加专项用例 |
| FP16 中间精度偏差 | 全程 FP32 中间计算，单次回落 |
| 边界点分支错误 | 严格比较 + ±3 专项用例 |
| 非对齐尾块越界 | `DataCopyPad` + 尾块长度校验 |
| A2/A3 注册差异 | 双平台编译与运行验证 |

# 6. 验收标准

| 项 | 标准 |
| --- | --- |
| 功能 | 三 dtype、边界与特殊值全部正确 |
| 精度 | CANN Judge 默认阈值 |
| 性能 | 全核场景 ≥ TBE 95% |
| 泛化 | 验收泛化用例全部通过 |
| 文档 | 设计、API、README、自验证报告完整 |
