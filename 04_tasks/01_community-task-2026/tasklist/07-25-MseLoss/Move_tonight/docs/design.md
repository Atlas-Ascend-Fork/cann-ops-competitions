# MseLoss 算子设计文档

> 任务来源：CANN 训练营 2026 暑期季 · 西安交通大学专场 —— MseLoss 算子开发。
> 交付目标仓：`https://gitcode.com/cann/ops-nn`；适配硬件：Atlas A2 训练系列产品 / Atlas A3 系列产品。
> 开发语言：Ascend C；本文按社区任务设计模板组织。

# 1. 需求背景（required）

## 1.1 需求来源

MseLoss 计算预测值与目标值的均方误差，支持 `none` / `sum` / `mean` 三种
reduction。任务要求参考内置 `aclnnMseLoss` / TBE `mse_loss` 实现，使用
Ascend C 重写算子，功能、精度、数据类型与归约语义对齐，并完成设计、开发、
自验证与 `ops-nn` 仓合入。

## 1.2 参考实现

| 对象 | 路径 |
| --- | --- |
| TBE 实现 | `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/dynamic/mse_loss.py` |
| 算子原型 | `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/nn_norm_ops.h` |
| 910B 信息库 | `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info-legacy.json` |
| Ascend C 参考 | CANN 9.0 中 `MSELossV2` 的 reduction 实现（仅作工程参考） |

## 1.3 TBE 实现现状

```text
loss_i = (predict_i - label_i)²

y = loss_i                       , reduction = none
    Σ loss_i                     , reduction = sum
    (1/N) Σ loss_i               , reduction = mean（N 为全部元素数）
```

TBE 对 `float16` / `bfloat16` 先转 `float32` 计算，`none` 路径按 ELEWISE
调度，`sum` / `mean` 路径按 REDUCE 调度；`mean` 在全量求和后乘以
`1/N`，空 Tensor 时系数为 NaN。结果最后转回原 dtype。

| 参数 | 方向 | dtype | format | shape |
| --- | --- | --- | --- | --- |
| predict | 输入 | float16 / float32 / bfloat16 | ND | 任意 |
| label | 输入 | 同 predict | ND | 与 predict 相同 |
| reduction | 属性 | string | - | `none` / `sum` / `mean`，默认 `mean` |
| y | 输出 | 同输入 | ND | `none` 同输入；`sum`/`mean` 为单元素 |

约束：`predict`、`label` 必须同 shape、同 dtype；不支持广播；`reduction`
仅支持三种取值。

# 2. 需求分析（required）

## 2.1 需求描述

在 A2/A3 上用 Ascend C 实现 MseLoss，支持 FP16/FP32/BF16、三种 reduction、
动态 Shape、非 32B 对齐尾块；`none` 逐元素多核并行，`sum`/`mean` 采用
单核快路径 + 多核两级归约；精度满足 CANN Judge 默认阈值；全核场景性能
不低于 TBE 的 95%。

## 2.2 需求拆解

| 编号 | 需求 | 说明 |
| --- | --- | --- |
| R01 | 三种 reduction 语义与 TBE 一致 | 含空 Tensor 语义 |
| R02 | FP16/FP32/BF16 | 半精度升 FP32 计算 |
| R03 | 同 shape/dtype、无广播 | Host 强校验 |
| R04 | 动态 Shape + 非对齐尾块 | Tiling 运行时计算 |
| R05 | 多核归约正确性与确定性 | workspace 两级归约 |
| R06 | 精度/性能达标 | CANN Judge + 95% TBE |

## 2.3 约束与边界

- 仅支持 ND；非连续输入由 `AutoContiguous` 转换。
- `predict`、`label` 同 shape、同 dtype；否则返回失败。
- `none` 输出与输入同 shape；`sum`/`mean` 输出单元素。
- 空 Tensor：`sum` 为 0，`mean` 为 NaN，`none` 为空输出，与 TBE 对齐。
- 归约使用 FP32 累加，最终按输出 dtype 舍入。
- 不支持任务书之外的 reduction 字符串。

# 3. 详细设计（required）

## 3.1 算子分析

### 3.1.1 数学公式

```text
e_i = predict_i - label_i
l_i = e_i × e_i

y = l_i            , reduction = none
    Σ l_i          , reduction = sum
    (1/N) Σ l_i    , reduction = mean
```

### 3.1.2 数据类型

| dtype | 中间精度 | 输出 |
| --- | --- | --- |
| FP32 | FP32 | FP32 |
| FP16 | FP32 | Cast 回 FP16 |
| BF16 | FP32 | 按 BF16 舍入 |

## 3.2 工程结构

```text
mse_loss/
├── docs/
│   ├── aclnnMseLoss.md
│   └── design.md
├── examples/
├── op_host/
│   ├── mse_loss_def.cpp
│   ├── mse_loss_infershape.cpp
│   ├── mse_loss_tiling.cpp
│   └── CMakeLists.txt
├── op_kernel/
│   ├── mse_loss.cpp
│   ├── mse_loss.h
│   ├── mse_loss_tiling_data.h
│   └── CMakeLists.txt
├── tests/
└── README.md
```

## 3.3 Host 侧设计

### 3.3.1 算子定义与 InferShape

- 输入 `predict`、`label`，属性 `reduction`，输出 `y`。
- dtype 支持 FP16/FP32/BF16；format 为 ND。
- InferShape：校验两输入 shape/dtype 一致；`none` 时 `y.shape = predict.shape`，
  `sum`/`mean` 时 `y.shape = []`（单元素）；校验 reduction 合法。

### 3.3.2 分核与 Tiling

设 `totalNum = prod(predict.shape)`。

**none 路径**：逐元素多核切分。

```text
blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), gmAlignElem)
blockNum    = CeilDiv(totalNum, blockFactor)
```

**sum / mean 路径**：

1. 按 UB 预算计算单核可处理元素数 `singleCoreThreshold`；
2. `totalNum <= singleCoreThreshold` 时单核完成全量归约，`workspace = 0`；
3. 否则多核切分，每核归约本片到 FP32 部分和，写入 workspace；
4. `SyncAll()` 后由 0 号核读取全部部分和并二次归约；
5. `mean` 在最终结果上乘 `1/N`（N 为原始元素总数）。

workspace 大小按 `coreNum × sizeof(float)` 对齐分配；空 Tensor 由 aclnn
层按 reduction 语义 Fill（`sum`→0，`mean`→NaN）。

### 3.3.3 TilingKey 与 TilingData

| key | dtype | reduction |
| ---: | --- | --- |
| 0 | FP16 | none |
| 1 | FP32 | none |
| 2 | BF16 | none |
| 3 | FP16 | sum/mean |
| 4 | FP32 | sum/mean |
| 5 | BF16 | sum/mean |

TilingData：`totalNum`、`blockFactor`、`tileNum`、`tileDataNum`、
`tailDataNum`、`reduceCoeff`（mean 为 `1/N`，sum 为 1）、`isMultiCoreReduce`。

## 3.4 Kernel 侧设计

### 3.4.1 none 路径

```text
GM(predict, label) -> CopyIn(双缓冲) -> Cast(FP32) -> Sub -> Mul
                   -> Cast(原 dtype) -> CopyOut -> GM(y)
```

尾 Tile 使用 `DataCopyPad`，输出地址按本核起点计算。

### 3.4.2 归约路径

1. 每个 Tile 内计算平方误差；
2. 使用 `WholeReduceSum` / 分级 `ReduceSum` 得到 Tile 内部分和；
3. 核内累加所有 Tile 的部分和到 FP32 标量；
4. 多核场景写 workspace 对应槽位，`SyncAll()`；
5. 0 号核读取 workspace，累加后乘 `reduceCoeff`，写输出；
6. 单核场景直接写输出，不分配 workspace。

### 3.4.3 同步与确定性

- 多核归约使用 `SyncAll()` 保证 workspace 写读顺序；
- 部分和按核编号固定槽位，累加顺序固定，结果可复现；
- 核内累加与 Tile 顺序绑定，不使用原子操作，避免非确定性。

## 3.5 精度设计

- FP16/BF16 全程 FP32 中间计算与累加，最终一次舍入；
- `mean` 系数以 FP32 计算，避免 FP16 下溢；
- Golden：FP64 计算 `(predict-label)²` 与归约，再按目标精度比较；
- 空 Tensor、极小值、大 Shape 累加误差单独覆盖；
- 精度判定按 CANN Judge 默认阈值。

## 3.6 性能设计

- `none` 路径两输入一输出双缓冲，批量 `DataCopyPad`；
- 归约路径小 Shape 单核，避免 `SyncAll` 与 workspace 开销；
- 多核归约每核只写一个部分和，二次归约开销恒定；
- FP16/BF16 使用 FP32 向量计算，减少 Cast 次数；
- 性能对比使用相同输入、Stream、预热与重复次数。

## 3.7 测试方案

| 类别 | 内容 |
| --- | --- |
| reduction | none / sum / mean |
| dtype | FP16、FP32、BF16 |
| Shape | `[]`、1、7、33、1024、1024×1024、非对齐尾块 |
| 空 Tensor | sum→0、mean→NaN、none→空 |
| 动态 | 不同 Shape 连续调用 |
| 精度 | CANN Judge 默认阈值 |
| 性能 | 全核大 Shape、none 与 reduce 分别对比 TBE ≥95% |

# 4. 交付件

设计文档、aclnn API 文档、算子工程、README、自验证报告与性能对比数据。

# 5. 风险与规避

| 风险 | 规避 |
| --- | --- |
| 多核归约不同步 | `SyncAll` + 固定槽位 + 单元测试 |
| mean 空 Tensor 语义偏差 | aclnn 层 Fill NaN 并加专项用例 |
| FP16 累加精度不足 | FP32 累加，最终单次舍入 |
| workspace 越界 | 大小按核数对齐分配并校验 |
| 小 Shape 归约慢 | 单核快路径阈值动态计算 |

# 6. 验收标准

| 项 | 标准 |
| --- | --- |
| 功能 | 三种 reduction、三 dtype、空 Tensor 正确 |
| 精度 | CANN Judge 默认阈值 |
| 性能 | 全核场景 ≥ TBE 95% |
| 泛化 | 验收泛化用例全部通过 |
| 文档 | 设计、API、README、自验证报告完整 |
