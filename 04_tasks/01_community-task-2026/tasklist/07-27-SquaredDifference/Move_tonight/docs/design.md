# SquaredDifference 算子设计文档

> 任务来源：CANN 训练营 2026 暑期季 · 西北工业大学专场 —— SquaredDifference 算子开发。
> 交付目标仓：`https://gitcode.com/cann/ops-math`；适配硬件：Atlas A2 训练系列产品 / Atlas A3 系列产品。
> 开发语言：Ascend C；本文按社区任务设计模板组织，覆盖需求、分析、详细设计、测试与验收。

# 1. 需求背景（required）

## 1.1 需求来源

任务要求在昇腾 NPU 上使用 Ascend C 重新实现内置 `SquaredDifference` 算子（TBE 版本），
功能、数据类型与广播语义与内置实现完全对齐，并完成设计、开发、自验证与开源仓合入。
算子面向 `ops-math` 仓交付，采用标准算子工程目录，支持 A2/A3 双平台构建。

## 1.2 参考实现

| 参考对象 | 路径 |
| --- | --- |
| TBE 动态实现 | `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/squared_difference.py` |
| 算子原型 | `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/` |
| 910B 算子信息库 | `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/` |
| 工程参考 | `ops-math` 中同目录逐元素广播类算子（如 `sub`、`mul`） |

## 1.3 TBE 实现现状

TBE 先按右对齐规则推导广播后的输出形状，再把 `x1`、`x2` 分别广播到输出形状，
执行一次向量减法后对差值做平方：

```text
x1_b = broadcast(x1, out_shape)
x2_b = broadcast(x2, out_shape)
diff = vsub(x1_b, x2_b)
y    = vmul(diff, diff)
```

| 参数 | 方向 | 支持数据类型 | 格式 | 形状约束 |
| --- | --- | --- | --- | --- |
| x1 | 输入 | bfloat16 / float16 / float32 / int32 / int64 | ND | 与 x2 可广播 |
| x2 | 输入 | bfloat16 / float16 / float32 / int32 / int64 | ND | 与 x1 可广播 |
| y | 输出 | 与输入一致 | ND | 两输入的广播结果 |

约束：`x1`、`x2` 数据类型必须一致；输出类型与输入一致；动态 Shape 分类为
`ELEWISE_WITH_BROADCAST`，允许运行时 Shape 变化。

# 2. 需求分析（required）

## 2.1 需求描述

在 Atlas A2/A3 上用 Ascend C 实现 `SquaredDifference`，支持 5 种数据类型、
任意合法广播、动态 Shape、非 32 字节对齐尾块；精度满足 CANN Judge 默认阈值，
所有核参与场景性能不低于 TBE 的 95%，并交付算子定义、InferShape、Tiling、
Kernel、aclnn 调用样例与测试。

## 2.2 需求拆解

| 编号 | 需求 | 验收对应 |
| --- | --- | --- |
| R01 | `y = (x1 - x2)²`，语义与 TBE 完全一致 | 端到端功能用例 |
| R02 | 支持 BF16/FP16/FP32/INT32/INT64 同类型输入 | 5 组 dtype 用例 |
| R03 | 支持同形、标量、单轴、多轴及不同 Rank 广播 | 广播矩阵用例 |
| R04 | 动态 Shape：Tiling 按运行时 Shape 计算 | 动态档位用例 |
| R05 | 非对齐尾块不越界、不丢数据 | 尾块用例 |
| R06 | 精度满足 CANN Judge 阈值 | 平台精度报告 |
| R07 | 全核场景性能 ≥ TBE 95% | 性能对比报告 |
| R08 | A2/A3 分别编译、加载、运行通过 | 双平台构建记录 |

## 2.3 约束与边界

- 仅支持 `ND` 格式；非连续输入由 `AutoContiguous` 转换为连续存储。
- `x1`、`x2` dtype 必须一致，否则 Host 侧返回失败。
- 广播 Rank 范围 0～16；Rank 0 按单元素标量处理。
- 整数按目标类型溢出语义计算（模 2^N），不做饱和处理。
- 含 0 维度的空 Tensor 在目标 CANN 版本上需单独确认广播语义并补测。
- 单核数据量、Tile 大小由运行时平台信息计算，不硬编码 UB 容量。

# 3. 详细设计（required）

## 3.1 算子分析

### 3.1.1 数学公式

```text
y[i] = (x1[i] - x2[i])²
```

广播语义：两输入从最后一维向前对齐，维度相等或其中之一为 1 时合法；
输出维度取非 1 值；不满足时 InferShape 失败。

### 3.1.2 支持数据类型

| dtype | 计算策略 | 说明 |
| --- | --- | --- |
| FP32 | `Sub` + `Mul` | 原生向量指令 |
| FP16 | `Sub` + `Mul` | 按目标精度要求决定是否升 FP32 |
| BF16 | 升 FP32 减 → 舍入 BF16 → 升 FP32 平方 → 舍入 BF16 | 对齐 TBE 中间舍入 |
| INT32 | `Sub` + `Mul` | 模 2³² 溢出 |
| INT64 | 循环展开逐元素计算 | 向量指令能力受限场景兜底 |

## 3.2 工程结构

```text
squared_difference/
├── docs/
│   ├── aclnnSquaredDifference.md
│   └── design.md
├── examples/
│   └── test_aclnn_squared_difference.cpp
├── op_host/
│   ├── squared_difference_def.cpp
│   ├── squared_difference_infershape.cpp
│   ├── squared_difference_tiling.cpp
│   └── CMakeLists.txt
├── op_kernel/
│   ├── squared_difference.cpp
│   ├── squared_difference.h
│   ├── squared_difference_tiling_data.h
│   ├── squared_difference_tiling_key.h
│   └── CMakeLists.txt
├── tests/
│   └── ut/
├── CMakeLists.txt
└── README.md
```

## 3.3 Host 侧设计

### 3.3.1 算子定义

- 输入：`x1`、`x2`，必选 Tensor；输出：`y`，必选 Tensor。
- dtype：BF16/FP16/FP32/INT32/INT64；format：ND；启用 `AutoContiguous()`。
- 为 A2/A3 分别注册 AI Core 配置，编译期生成对应二进制。

### 3.3.2 InferShape

```text
out_rank = max(rank(x1), rank(x2))
for axis in [0, out_rank):
    d1 = align(x1)[axis]; d2 = align(x2)[axis]
    if d1 != d2 and d1 != 1 and d2 != 1: return GRAPH_FAILED
    out[axis] = max(d1, d2)
```

推导结果写入输出 Shape，并同步校验 dtype 一致性。

### 3.3.3 广播分类

Host 将场景归为 4 类，通过 `broadcastMode` 下发：

| mode | 场景 | Kernel 策略 |
| ---: | --- | --- |
| 0 | 两输入与输出同形 | 两路连续 `DataCopyPad` |
| 1 | x1 为单元素 | x1 `Duplicate`，x2 连续搬入 |
| 2 | x2 为单元素 | x2 `Duplicate`，x1 连续搬入 |
| 3 | 一般广播 | 广播描述符快速路径 + 坐标映射兜底 |

一般广播进一步识别连续内块、重复段与尾部连续块，尽量把逐元素寻址合并为
批量搬运；无法识别时保留正确性兜底。

### 3.3.4 分核与 UB 切分

```text
smallCoreDataNum = totalNum / coreNum
tailBlockNum     = totalNum % coreNum
bigCoreDataNum   = smallCoreDataNum + (tailBlockNum > 0 ? 1 : 0)
```

前 `tailBlockNum` 个核处理 `bigCoreDataNum`，其余处理 `smallCoreDataNum`；
小 Shape（`totalNum <= 2048`）单核执行，减少启动开销。核数不超过平台 AIV 核数。

UB 预算按双缓冲、两输入一输出计算：

```text
bytesPerElem = BUFFER_NUM × 3 × sizeof(T)
BF16 额外临时量：2 × sizeof(float)
tileDataNum  = AlignDown(UB / bytesPerElem, 32B)
```

### 3.3.5 TilingKey 与 TilingData

| schMode | dtype |
| ---: | --- |
| 0 | BF16 |
| 1 | FP16 |
| 2 | FP32 |
| 3 | INT32 |
| 4 | INT64 |

TilingData 包含大小核元素数、Tile 数、尾块长度、`x1/x2` 元素数、`broadcastMode`、
输出 Rank/Shape、对齐后的输入 Shape/Stride 及快速广播描述字段；Workspace 为 0。

## 3.4 Kernel 侧设计

### 3.4.1 总体流程

`Init` 后按 Tile 循环执行 `CopyIn → Compute → CopyOut`，输入输出使用 `TQue`
管理，`BUFFER_NUM = 2`；尾 Tile 使用 `DataCopyPad` 按有效长度搬运。

### 3.4.2 搬运与广播展开

- 同形：两输入连续 `DataCopyPad`；
- 标量：标量只读一次，`Duplicate` 填满当前 Tile；
- 简单/轴广播：按广播边界切分，连续段批量搬入、重复段 `Duplicate`；
- 一般广播：输出线性索引换算多维坐标，再用输入 Stride 求地址；缓存坐标并
  增量进位，避免逐元素除法与取模。

### 3.4.3 计算路径

| dtype | 实现 |
| --- | --- |
| FP16/FP32/INT32 | `Sub` 结果复用输出 Tensor，再执行 `Mul` |
| BF16 | FP32 减法 → BF16 舍入 → FP32 平方 → BF16 舍入 |
| INT64 | 四路循环展开，无符号中间量保证模运算定义明确 |

`Sub` 与 `Mul` 之间插入流水同步，避免同一 UB 地址读写相关。

### 3.4.4 数据搬出

按本核输出起点写回，各核区间互不重叠；最后一 Tile 只写 `tailDataNum` 个元素。

## 3.5 精度设计

- FP16/BF16/FP32：满足 CANN Judge 默认阈值；BF16 保留 TBE 的中间舍入点。
- INT32/INT64：要求逐元素二进制一致。
- 特殊值：NaN 位置一致，Inf 符号与位置一致。
- Golden：`(broadcast(x1) - broadcast(x2)) ** 2`，BF16/FP16 按目标中间精度生成。

## 3.6 性能设计

- 小 Shape 单核，避免多核启动开销；大 Shape 满核并保证大小核负载差 ≤ 1 元素。
- 两输入一输出全双缓冲，连续场景全部走批量 `DataCopyPad`。
- 广播按边界分段，减少无效搬运与地址计算。
- 输出 Tensor 复用为差值/平方中间结果，降低 UB 占用。
- 与 TBE 使用相同输入、Stream、预热与重复次数对比；不预填未实测数据。

## 3.7 测试方案

| 类别 | 代表 Shape |
| --- | --- |
| 同形 | `[1]`、`[19]`、`[1024,1024]` |
| 标量广播 | `[]` 与 `[2,3,4]` |
| 尾维/首维/中间维广播 | `[2,3,1]` 与 `[2,3,17]`、`[1,3,17]` 与 `[8,3,17]` |
| 不同 Rank | `[3,1]` 与 `[2,1,17]` |
| 多轴复杂广播 | `[2,1,4,1]` 与 `[1,3,1,5]` |
| 非对齐尾块 | 元素数 3、7、19、33、257 |
| 大 Shape | 可占满全部 AIV 核 |

覆盖 5 种 dtype、正负零、极值、Inf/NaN（浮点）与整数溢出边界；Host UT 覆盖
InferShape 合法性、Tiling 分核/尾块/TilingKey 与非法 dtype。

# 4. 交付件

设计文档、aclnn API 文档、算子工程（op_host/op_kernel/tests/examples）、
README、自验证报告（含 CANN Judge 通过截图与性能对比数据）。

# 5. 风险与规避

| 风险 | 影响 | 规避 |
| --- | --- | --- |
| 一般广播寻址开销大 | 性能不达标 | 广播模式识别 + 边界分段批量搬运 |
| INT64 向量能力受限 | 吞吐低 | 循环展开、多核、大 Tile |
| BF16 舍入顺序差异 | 精度偏差 | 复现 TBE 中间舍入 |
| A2/A3 配置差异 | 构建/加载失败 | 双平台分别编译验证 |
| 空 Tensor 语义差异 | Shape 推导异常 | 对照目标版本补测 0 维规则 |

# 6. 验收标准

| 项 | 标准 |
| --- | --- |
| 功能 | 5 种 dtype 与全部合法广播结果正确 |
| 精度 | CANN Judge 默认阈值 |
| 性能 | 全核场景 ≥ TBE 95% |
| 泛化 | 验收泛化用例全部通过 |
| 文档 | 设计、API、README、自验证报告完整 |
