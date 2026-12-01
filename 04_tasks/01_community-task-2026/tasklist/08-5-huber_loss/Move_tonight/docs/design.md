# HuberLoss 算子设计文档

> 任务来源：8 月社区任务 —— huber_loss 算子开发。
> 交付目标仓：`https://gitcode.com/cann/ops-nn`（`experimental/loss/huber_loss_v2/`）。
> 适配硬件：Atlas A2 训练系列产品；CANN 9.0.0 及以上。本文按社区任务设计模板组织。

# 1. 需求背景（required）

## 1.1 需求来源

`aten::huber_loss` 未被 NPU 后端支持，训练时 fallback 至 CPU，导致训练耗时
显著增长。任务要求参考 PyTorch 原生 `aten::huber_loss` 前向语义，使用
Ascend C 在昇腾 NPU 上实现功能一致的算子，支持 `none` / `mean` / `sum`
三种 reduction，并完成设计、开发、自验证与 `ops-nn` 仓合入。

## 1.2 参考实现

| 对象 | 路径 / 说明 |
| --- | --- |
| 算法语义 | PyTorch `aten::huber_loss`、`aten/src/ATen/native/Loss.cpp` |
| 工程参照 | ops-nn `experimental/loss/smooth_l1_loss_v2/`（host tiling、两级归约、aclnn 空张量 Fill） |
| 存量实现 | ops-nn `experimental/loss/huber_loss/`（仅逐元素，无 reduction/aclnn） |
| 交付目录 | ops-nn `experimental/loss/huber_loss_v2/` |
| 调用入口 | `aclnnHuberLossV2GetWorkspaceSize` / `aclnnHuberLossV2` |

## 1.3 语义与现状

设 `e = input - target`：

```text
loss_i = 0.5 * e²                    , |e| <= delta
         delta * (|e| - 0.5 * delta) , |e| >  delta

output = loss_i                      , reduction = 0 (none)
         (1/N) Σ loss_i              , reduction = 1 (mean)
         Σ loss_i                    , reduction = 2 (sum)
```

PyTorch 默认 `reduction=1 (mean)`、`delta=1.0`；`delta` 必须大于 0。
存量 HuberLoss 仅支持逐元素，不支持 reduction，aclnn/op_api 未完备，
因此以 `HuberLossV2` 独立目录交付，与存量实现并存。

| 参数 | 方向 | dtype | format | shape |
| --- | --- | --- | --- | --- |
| input | 输入 | float32 / float16 / bfloat16 | ND | 任意维度，各维 ≥ 0，支持非连续 |
| target | 输入 | 同 input | ND | 与 input 相同 |
| reduction | 属性 | int | - | 0/1/2，默认 1 |
| delta | 属性 | float | - | > 0，默认 1.0 |
| output | 输出 | 同 input | ND | none 同 input；mean/sum 为标量 |

约束：`input`、`target` 同 shape、同 dtype，不支持广播；不支持非 ND 格式。

# 2. 需求分析（required）

## 2.1 需求描述

在 Atlas A2 上用 Ascend C 实现 HuberLoss，支持 FP32/FP16/BF16、三种
reduction、动态 Shape、非连续输入与非对齐尾块；精度满足 AscendOpTest
默认阈值并与 CPU `aten::huber_loss` 对齐；性能达到 80% compute bound 或
memory bound。

## 2.2 需求拆解

| 编号 | 需求 | 说明 |
| --- | --- | --- |
| R01 | 分段 loss 公式与 PyTorch 一致 | 边界 `|e| = delta` 取二次分支 |
| R02 | none/sum/mean | mean 除以元素总数 N |
| R03 | FP32/FP16/BF16 | 半精度 FP32 中间计算与累加 |
| R04 | 同 shape/dtype、无广播 | Host 强校验 |
| R05 | 空 Tensor 语义 | none→空；sum→0；mean→NaN |
| R06 | 动态 Shape、非连续、尾块 | Tiling 运行时计算 |
| R07 | 精度与性能 | AscendOpTest 阈值 + 80% bound |

## 2.3 约束与边界

- `input`、`target` 必须同 shape、同 dtype；不支持 broadcast。
- `reduction` 仅支持 0/1/2；`delta > 0`，否则 Host 返回失败。
- 输出 dtype 与输入一致；mean/sum 输出 0 维标量。
- 空 Tensor：`none` 输出空；`mean` 产生 NaN；`sum` 为 0。
- 非连续输入由 aclnn 层 `Contiguous` 转换后进入 Kernel。

# 3. 详细设计（required）

## 3.1 算子分析

### 3.1.1 计算路径

```text
e     = input - target
absE  = |e|
quad  = 0.5 * e * e
lin   = delta * (absE - 0.5 * delta)
loss  = absE <= delta ? quad : lin
```

### 3.1.2 数据类型

| dtype | 中间精度 | 输出 |
| --- | --- | --- |
| FP32 | FP32 | FP32 |
| FP16 | FP32 | Cast 回 FP16 |
| BF16 | FP32 | 按 BF16 舍入 |

## 3.2 工程结构

```text
huber_loss_v2/
├── docs/
│   ├── aclnnHuberLossV2.md
│   └── design.md
├── examples/
├── op_host/
│   ├── huber_loss_v2_def.cpp
│   ├── huber_loss_v2_infershape.cpp
│   ├── huber_loss_v2_tiling.cpp
│   └── CMakeLists.txt
├── op_kernel/
│   ├── huber_loss_v2.cpp
│   ├── huber_loss_v2.h
│   ├── huber_loss_v2_tiling_data.h
│   └── CMakeLists.txt
├── tests/
└── README.md
```

## 3.3 Host 侧设计

### 3.3.1 算子定义与 InferShape

- 输入 `input`、`target`，属性 `reduction`、`delta`，输出 `output`。
- dtype 支持 FP32/FP16/BF16；format 为 ND。
- `reduction=0` 时 `output.shape = input.shape`；`reduction=1/2` 时为 0 维标量。
- 校验两输入 shape/dtype 一致，`reduction ∈ {0,1,2}`，`delta > 0`。

### 3.3.2 分核与 Tiling

设 `totalNum = prod(input.shape)`。

**none 路径**：逐元素多核切分，按 32B 对齐计算每核元素数。

**sum / mean 路径**：

1. 按 UB 预算计算单核阈值 `singleCoreThreshold`；
2. 小 Shape 单核完成全量归约，`workspace = 0`；
3. 大 Shape 多核切分，每核写 FP32 部分和到 workspace；
4. `SyncAll()` 后 0 号核汇总，`mean` 乘 `1/N`；
5. 空 Tensor 由 aclnn 层 Fill：`mean`→NaN，`sum`→0。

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
`tailDataNum`、`delta`、`reduceCoeff`、`isMultiCoreReduce`。

## 3.4 Kernel 侧设计

### 3.4.1 none 路径

```text
GM(input, target) -> CopyIn(双缓冲) -> Cast(FP32) -> Sub -> Abs
                   -> 分段计算 -> Select -> Cast(原 dtype) -> CopyOut
```

### 3.4.2 分段计算

1. `Sub` 得 `e`，`Mul` 得 `e²`，`Muls(0.5)` 得 `quad`；
2. `Abs(e)` 得 `absE`；
3. `Adds(absE, -0.5*delta)` 后 `Muls(delta)` 得 `lin`；
4. `CompareScalar(absE, delta, LE)` 生成掩码；
5. `Select(lin, quad, mask)` 得 `loss`。

### 3.4.3 归约路径

1. Tile 内计算 `loss` 后，用 `WholeReduceSum` 得 Tile 部分和；
2. 核内累加到 FP32 标量；
3. 多核写 workspace 固定槽位，`SyncAll()`；
4. 0 号核累加所有部分和，`mean` 乘 `1/N`，写输出；
5. 小 Shape 单核直接写输出，不启用 workspace。

## 3.5 精度设计

- FP16/BF16 全程 FP32 中间计算与累加，最终一次舍入；
- `mean` 系数以 FP32 计算，避免 FP16 下溢；
- Golden 使用 CPU `aten::huber_loss` 对齐，另用 FP64 公式交叉校验；
- 边界 `|e| = delta`、极小误差、大 Shape 累加误差单独覆盖；
- 精度判定按 AscendOpTest 默认阈值。

## 3.6 性能设计

- `none` 路径两输入一输出双缓冲，批量 `DataCopyPad`；
- 归约路径小 Shape 单核，避免 `SyncAll` 与 workspace 开销；
- 多核归约每核只写一个部分和，二次归约开销恒定；
- 半精度使用 FP32 向量计算，减少 Cast 次数；
- 非连续输入在 aclnn 层统一转连续，Kernel 只处理连续数据；
- 性能目标：达到 80% compute bound 或 memory bound。

## 3.7 测试方案

| 类别 | 内容 |
| --- | --- |
| reduction | none / mean / sum |
| dtype | FP32、FP16、BF16 |
| delta | 0.1、0.5、1.0、较大值 |
| 边界 | `|e| = delta`、`|e| = delta ± eps` |
| 空 Tensor | none→空、mean→NaN、sum→0 |
| Shape | 0、1、7、33、1024、1024×1024、非对齐尾块 |
| 非连续 | 转置/切片输入 |
| 精度 | AscendOpTest 默认阈值 + CPU 对齐 |
| 性能 | compute/memory bound 达 80% |

# 4. 交付件

设计文档、aclnn API 文档、算子工程、README、自测用例、自测报告与性能数据。

# 5. 风险与规避

| 风险 | 规避 |
| --- | --- |
| 分段边界与 PyTorch 不一致 | `|e| <= delta` 取二次分支 + 专项用例 |
| 空 Tensor 语义偏差 | aclnn 层按 reduction Fill |
| 多核归约不同步 | `SyncAll` + 固定槽位 |
| FP16 累加精度不足 | FP32 累加，最终单次舍入 |
| 非连续输入性能差 | aclnn 层统一转连续 |

# 6. 验收标准

| 项 | 标准 |
| --- | --- |
| 功能 | 三种 reduction、三 dtype、边界与空 Tensor 正确 |
| 精度 | AscendOpTest 默认阈值，与 CPU 对齐 |
| 性能 | 达到 80% compute/memory bound |
| 泛化 | 验收泛化用例全部通过 |
| 文档 | 设计、API、README、自测报告完整 |
