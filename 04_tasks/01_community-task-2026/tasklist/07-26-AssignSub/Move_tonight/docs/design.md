# AssignSub 算子设计文档

> 任务来源：CANN 训练营 2026 暑期季 · 西北工业大学专场 —— AssignSub 算子开发。
> 交付目标仓：`https://gitcode.com/cann/ops-math`；适配硬件：Atlas A2 训练系列产品 / Atlas A3 系列产品。
> 开发语言：Ascend C；本文按社区任务设计模板组织。

# 1. 需求背景（required）

## 1.1 需求来源

AssignSub 是逐元素减法赋值算子，语义为 `var_out = var - value`。任务要求
参考内置 AssignSub 的 TBE 实现，使用 Ascend C 在昇腾 NPU 上实现功能一致、
支持泛化输入与多数据类型的算子，并完成设计、开发、自验证与 `ops-math` 仓合入。

## 1.2 参考实现

| 对象 | 路径 |
| --- | --- |
| TBE 实现 | `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/` |
| 算子原型 | `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/` |
| 910B 信息库 | `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/` |

## 1.3 TBE 实现现状

TBE 将算子分类为 `ELEWISE`，按一维连续向量处理：

```text
res = vsub(var, value)
```

`int8` / `uint8` 路径先 `cast` 到 `float16` 做减法，再执行按 256 取模的
溢出环绕处理，最后转回原类型。其余类型直接使用对应精度的 `vsub`。

| 参数 | 方向 | dtype | format | shape |
| --- | --- | --- | --- | --- |
| var | 输入 | fp16 / fp32 / bf16 / int32 / int64 / int8 / uint8 | ND | 任意 |
| value | 输入 | 同 var | ND | 与 var 相同 |
| var_out | 输出 | 同 var | ND | 与 var 相同 |

约束：`var`、`value` 必须同 shape、同 dtype；不支持广播；输出与输入一致。

# 2. 需求分析（required）

## 2.1 需求描述

在 A2/A3 上用 Ascend C 实现逐元素 AssignSub，支持 7 种数据类型、动态 Shape、
非 32B 对齐尾块；整数按目标类型溢出语义计算；精度满足 CANN Judge 默认阈值；
全核场景性能不低于 TBE 的 95%。

## 2.2 需求拆解

| 编号 | 需求 | 说明 |
| --- | --- | --- |
| R01 | `var_out = var - value` | 与 TBE 语义一致 |
| R02 | 7 种 dtype | FP16/FP32/BF16/INT32/INT64/INT8/UINT8 |
| R03 | int8/uint8 环绕 | FP16 减法 + 按 256 取模 |
| R04 | 同 shape/dtype、无广播 | Host 强校验 |
| R05 | 动态 Shape + 尾块 | Tiling 运行时计算 |
| R06 | 精度/性能 | CANN Judge + 95% TBE |

## 2.3 约束与边界

- 仅支持 ND；非连续输入由 `AutoContiguous` 转换。
- `var`、`value` 同 shape、同 dtype，否则返回失败。
- 整数运算按模 2^N 环绕，不做饱和处理。
- `int8` 结果映射到 `[-128, 127]`，`uint8` 映射到 `[0, 255]`。
- 输出与输入同 shape、dtype、format。
- 若上层以原地方式调用，Kernel 对每个 Tile 先完成输入读取再写输出，
  不跨 Tile 复用未同步的输入数据。

# 3. 详细设计（required）

## 3.1 算子分析

### 3.1.1 数学公式

```text
var_out[i] = var[i] - value[i]
```

### 3.1.2 数据类型与计算策略

| dtype | 计算策略 | 说明 |
| --- | --- | --- |
| FP32 | FP32 `Sub` | 直接计算 |
| FP16 | FP32 `Sub` + Cast | 减少中间误差 |
| BF16 | FP32 `Sub` + BF16 舍入 | 对齐 TBE |
| INT32 | INT32 `Sub` | 模 2³² |
| INT64 | 循环展开逐元素 Sub | 向量能力受限场景兜底 |
| INT8 | FP16 `Sub` + 环绕映射 | 对齐 TBE 的 overflow 处理 |
| UINT8 | FP16 `Sub` + 环绕映射 | 对齐 TBE 的 overflow 处理 |

## 3.2 工程结构

```text
assign_sub/
├── docs/
│   ├── aclnnAssignSub.md
│   └── design.md
├── examples/
├── op_host/
│   ├── assign_sub_def.cpp
│   ├── assign_sub_infershape.cpp
│   ├── assign_sub_tiling.cpp
│   └── CMakeLists.txt
├── op_kernel/
│   ├── assign_sub.cpp
│   ├── assign_sub.h
│   ├── assign_sub_tiling_data.h
│   └── CMakeLists.txt
├── tests/
└── README.md
```

## 3.3 Host 侧设计

### 3.3.1 算子定义与 InferShape

- 输入 `var`、`value`，输出 `var_out`；无属性。
- dtype 支持 FP16/FP32/BF16/INT32/INT64/INT8/UINT8；format 为 ND。
- `var_out.shape = var.shape`、`var_out.dtype = var.dtype`；校验两输入
  shape、dtype、format 一致。

### 3.3.2 Tiling 策略

```text
totalNum    = shapeSize(var)
blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), gmAlignElem)
blockNum    = CeilDiv(totalNum, blockFactor)
```

- 小 Shape（`totalNum <= 2048`）单核；
- 大 Shape 满核切分，尾核处理剩余元素；
- UB 预算：两输入 + 一输出，双缓冲；INT8/UINT8 额外预留 FP16 临时 Tensor；
- Tile 元素数按 UB 容量与 32B 对齐计算，尾 Tile 记录有效长度。

### 3.3.3 TilingKey

| key | dtype |
| ---: | --- |
| 0 | FP16 |
| 1 | FP32 |
| 2 | BF16 |
| 3 | INT32 |
| 4 | INT64 |
| 5 | INT8 |
| 6 | UINT8 |

TilingData：`totalNum`、`blockFactor`、`tileNum`、`tileDataNum`、
`tailDataNum`、`dtypeMode`。

## 3.4 Kernel 侧设计

### 3.4.1 流程

```text
GM(var, value) -> CopyIn(双缓冲) -> Compute -> CopyOut -> GM(var_out)
```

### 3.4.2 计算实现

- FP16/FP32/BF16：`Cast`（FP16/BF16）→ `Sub` → `Cast` 回原 dtype；
- INT32：直接 `Sub`；
- INT64：四路循环展开，使用无符号中间量保证模 2⁶⁴ 语义；
- INT8/UINT8：
  1. `Cast` 到 FP16；
  2. `Sub` 得差值；
  3. 按 256 取模得到环绕值；
  4. 按目标类型映射：`int8` 将 `[128,255]` 映射到 `[-128,-1]`，
     `uint8` 保留 `[0,255]`；
  5. `Cast` 回目标类型。

取模使用与 TBE `uint8_int8_overflow_proc` 等价的实现，避免依赖
浮点到整数的饱和转换。

### 3.4.3 搬运与尾块

每核按 `GetBlockIdx()` 计算起止元素；尾 Tile 使用 `DataCopyPad` 按有效
长度搬运；输出地址以本核起点为基址，各核写区间互不重叠。

## 3.5 精度设计

- 浮点：满足 CANN Judge 默认阈值；FP16/BF16 使用 FP32 中间计算；
- 整数：要求逐元素二进制一致，重点覆盖 0、±1、类型边界、跨零环绕；
- Golden：`var.astype(int64) - value.astype(int64)` 后按目标类型模运算，
  浮点用 FP64 计算后按目标精度比较；
- 特殊值：NaN/Inf 按 IEEE 传播。

## 3.6 性能设计

- 两输入一输出双缓冲，计算与搬运重叠；
- 小 Shape 单核快路径；
- 整数路径避免逐元素标量访问，批量向量指令完成；
- INT64 使用循环展开与较大 Tile 降低控制开销；
- 性能对比使用相同输入、Stream、预热与重复次数。

## 3.7 测试方案

| 类别 | 内容 |
| --- | --- |
| dtype | 7 种类型全覆盖 |
| Shape | 1、7、33、1024、1024×1024、非对齐尾块 |
| 整数边界 | INT8/INT32/INT64 最大最小、0、跨零环绕 |
| 浮点特殊值 | NaN、±Inf、±0、极值 |
| 动态 | 不同 Shape 连续调用 |
| 精度 | CANN Judge 默认阈值 / 整数二进制一致 |
| 性能 | 全核大 Shape ≥ TBE 95% |

# 4. 交付件

设计文档、aclnn API 文档、算子工程、README、自验证报告与性能对比数据。

# 5. 风险与规避

| 风险 | 规避 |
| --- | --- |
| INT8/UINT8 环绕与 TBE 不一致 | 复刻按 256 取模并覆盖边界用例 |
| 浮点转整数饱和导致偏差 | 不使用直接 Cast，显式实现模运算 |
| INT64 向量能力受限 | 循环展开 + 多核 + 大 Tile |
| 原地调用读写相关 | 每 Tile 先读后写，必要时插入同步 |
| 非对齐尾块越界 | `DataCopyPad` + 尾块长度校验 |

# 6. 验收标准

| 项 | 标准 |
| --- | --- |
| 功能 | 7 种 dtype、整数环绕与特殊值正确 |
| 精度 | CANN Judge 默认阈值；整数二进制一致 |
| 性能 | 全核场景 ≥ TBE 95% |
| 泛化 | 验收泛化用例全部通过 |
| 文档 | 设计、API、README、自验证报告完整 |
