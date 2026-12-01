# TruncateDiv 算子设计文档

> 任务来源：CANN 训练营 2026 暑期季 · 西安交通大学专场 —— TruncateDiv 算子开发。
> 交付目标仓：`https://gitcode.com/cann/ops-math`；适配硬件：Atlas A2 训练系列产品 / Atlas A3 系列产品。
> 开发语言：Ascend C；本文按社区任务设计模板组织。

# 1. 需求背景（required）

## 1.1 需求来源

TruncateDiv 实现逐元素除法后向零取整。任务要求参考内置 TBE 实现，在昇腾
NPU 上使用 Ascend C 实现功能一致、支持广播与泛化输入的算子，并完成设计、
开发、自验证与 `ops-math` 仓合入。

## 1.2 参考实现

| 对象 | 路径 |
| --- | --- |
| TBE 实现 | `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl` |
| 算子原型 | `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/` |
| 910B 信息库 | `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/` |

## 1.3 TBE 实现现状

```text
y[i] = trunc(x1[i] / x2[i])
```

`trunc` 表示向零取整：正数向下、负数向上舍去小数部分。TBE 按
`ELEWISE_WITH_BROADCAST` 处理，支持 `float16` / `float32` / `bfloat16`，
先推导广播后的输出 Shape，再逐元素执行除法与截断。

| 参数 | 方向 | dtype | format | shape |
| --- | --- | --- | --- | --- |
| x1 | 输入 | float16 / float32 / bfloat16 | ND | 与 x2 可广播 |
| x2 | 输入 | 同 x1 | ND | 与 x1 可广播 |
| y | 输出 | 同 x1 | ND | 广播结果 |

约束：`x1`、`x2` dtype 必须一致；维度数 ≤ 8；不支持除 ND 外的格式。

# 2. 需求分析（required）

## 2.1 需求描述

在 A2/A3 上用 Ascend C 实现 TruncateDiv，支持 FP16/FP32/BF16、任意合法
广播、动态 Shape、非 32B 对齐尾块；精度满足 CANN Judge 默认阈值；全核场景
性能不低于 TBE 的 95%。

## 2.2 需求拆解

| 编号 | 需求 | 说明 |
| --- | --- | --- |
| R01 | `y = trunc(x1/x2)` | 向零取整语义 |
| R02 | 支持 FP16/FP32/BF16 | BF16 需转 FP32 计算 |
| R03 | 广播 | 同形、标量、单轴、多轴、不同 Rank |
| R04 | 动态 Shape + 尾块 | Tiling 运行时计算 |
| R05 | 特殊值 | 除零、Inf、NaN 按 IEEE 传播 |
| R06 | 精度/性能 | CANN Judge + 95% TBE |

## 2.3 约束与边界

- 仅支持 ND；非连续输入由 `AutoContiguous` 转换。
- `x1`、`x2` 同 dtype；维度数 ≤ 8，超出时 Host 返回失败。
- 广播规则：右对齐后逐维相等或其中之一为 1。
- `x2 = 0` 时按 IEEE 产生 ±Inf/NaN，`trunc` 保持特殊值。
- 输出 dtype 与输入一致。

# 3. 详细设计（required）

## 3.1 算子分析

### 3.1.1 数学公式

```text
q[i] = x1[i] / x2[i]
y[i] = trunc(q[i]) = sign(q[i]) * floor(|q[i]|)
```

### 3.1.2 数据类型与计算路径

| dtype | 计算路径 | 说明 |
| --- | --- | --- |
| FP32 | `Div` → `Trunc` | 原生向量指令 |
| FP16 | `Cast(FP32)` → `Div` → `Trunc` → `Cast(FP16)` | 减少除法误差 |
| BF16 | `Cast(FP32)` → `Div` → `Trunc` → `Cast(BF16)` | BF16 无直接 Div |

`Trunc` 使用高阶 API 时需要 `sharedTmpBuffer`，按 UB 预算预留临时空间。

## 3.2 工程结构

```text
truncate_div/
├── docs/
│   ├── aclnnTruncateDiv.md
│   └── design.md
├── examples/
├── op_host/
│   ├── truncate_div_def.cpp
│   ├── truncate_div_infershape.cpp
│   ├── truncate_div_tiling.cpp
│   └── CMakeLists.txt
├── op_kernel/
│   ├── truncate_div.cpp
│   ├── truncate_div.h
│   ├── truncate_div_tiling_data.h
│   └── CMakeLists.txt
├── tests/
└── README.md
```

## 3.3 Host 侧设计

### 3.3.1 算子定义与 InferShape

- 输入 `x1`、`x2`，输出 `y`；无属性。
- dtype 支持 FP16/FP32/BF16；format 为 ND。
- InferShape：维度右对齐补 1，逐维校验广播合法性，输出维度取最大值；
  非法广播返回 `GRAPH_FAILED`；同时校验 dtype 一致与 Rank ≤ 8。

### 3.3.2 广播分类

| mode | 场景 | Kernel 策略 |
| ---: | --- | --- |
| 0 | 两输入与输出同形 | 两路连续 `DataCopyPad` |
| 1 | x1 标量 | x1 `Duplicate` |
| 2 | x2 标量 | x2 `Duplicate` |
| 3 | 一般广播 | 广播描述符 + 坐标映射兜底 |

### 3.3.3 分核与 UB 切分

```text
totalNum    = prod(outShape)
blockFactor = CeilAlign(CeilDiv(totalNum, coreNum), gmAlignElem)
blockNum    = CeilDiv(totalNum, blockFactor)
```

- `totalNum <= 1024` 单核；大 Shape 满核；
- UB 预算：双缓冲下 FP32 路径约 24 B/elem；FP16/BF16 带 Cast 临时量
  约 24 B/elem；再扣除 `Trunc` 临时 Buffer；
- Tile 元素数按 UB 容量与 32B 对齐计算，尾 Tile 单独记录。

### 3.3.4 TilingKey 与 TilingData

| key | dtype |
| ---: | --- |
| 0 | FP16 |
| 1 | FP32 |
| 2 | BF16 |

TilingData：`totalNum`、`blockFactor`、`tileNum`、`tileDataNum`、
`tailDataNum`、`outRank`、`outShape`、`x1/x2` 对齐 Shape/Stride、
`broadcastMode` 与快速广播描述字段。

## 3.4 Kernel 侧设计

### 3.4.1 流程

```text
GM(x1, x2) -> CopyIn/广播展开 -> Cast(FP32) -> Div -> Trunc
           -> Cast(原 dtype) -> CopyOut -> GM(y)
```

### 3.4.2 广播与搬运

- 同形：两输入连续搬入；
- 标量：`Duplicate` 填满 Tile；
- 简单/轴广播：按广播边界切分，连续段批量搬运，重复段 `Duplicate`；
- 一般广播：输出线性索引转多维坐标，用输入 Stride 求地址，坐标增量进位；
- 尾 Tile 使用 `DataCopyPad`，不越界读写。

### 3.4.3 计算细节

1. FP16/BF16 `Cast` 到 FP32；
2. `Div(x1, x2)` 得到商；
3. `Trunc` 向零取整；负数结果向零方向截断，不使用 `Floor`；
4. `Cast` 回原 dtype 并写回。

## 3.5 精度设计

- 除法在 FP32 域完成，减少 FP16/BF16 中间误差；
- `trunc` 本身不引入舍入误差，但除法结果的边界值（如 `1/3`、
  `-1/3`）可能落在整数附近，需按 golden 的十进制语义比对；
- Golden：`numpy.trunc(x1.astype(float64) / x2.astype(float64))` 后按
  目标精度比较；
- 特殊值：`x2=0`、Inf、NaN、±0 单独覆盖；
- 精度判定按 CANN Judge 默认阈值。

## 3.6 性能设计

- 两输入一输出双缓冲，搬运与计算重叠；
- 小 Shape 单核快路径；
- 广播按边界分段，减少地址计算与无效搬运；
- `Trunc` 临时 Buffer 与 Tile 大小联动计算，避免 UB 浪费；
- 性能对比使用相同输入、Stream、预热与重复次数。

## 3.7 测试方案

| 类别 | 内容 |
| --- | --- |
| Shape | 同形、标量、尾维/首维/中间维广播、不同 Rank |
| dtype | FP16、FP32、BF16 |
| 数值 | 正负、0、小数、整数边界、极大/极小 |
| 特殊值 | `x2=0`、Inf、NaN、±0 |
| 尾块 | 元素数 3、7、19、33、257 |
| 动态 | 不同 Shape 连续调用 |
| 精度 | CANN Judge 默认阈值 |
| 性能 | 全核大 Shape ≥ TBE 95% |

# 4. 交付件

设计文档、aclnn API 文档、算子工程、README、自验证报告与性能对比数据。

# 5. 风险与规避

| 风险 | 规避 |
| --- | --- |
| `trunc` 误用为 `floor` | 负数专项用例验证向零取整 |
| BF16 无直接 Div | 统一 Cast FP32 计算 |
| 一般广播寻址开销大 | 广播模式识别 + 边界分段 |
| `Trunc` 临时 Buffer 不足 | UB 预算扣减后重算 Tile |
| 非对齐尾块越界 | `DataCopyPad` + 尾块长度校验 |

# 6. 验收标准

| 项 | 标准 |
| --- | --- |
| 功能 | 三 dtype、广播、特殊值正确 |
| 精度 | CANN Judge 默认阈值 |
| 性能 | 全核场景 ≥ TBE 95% |
| 泛化 | 验收泛化用例全部通过 |
| 文档 | 设计、API、README、自验证报告完整 |
