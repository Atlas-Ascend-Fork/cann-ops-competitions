# 需求背景（required）

## 需求来源

12 月 CANN 社区任务「aclSparseScatterReduce_prod 算子开发（950）」任务书。对标 PyTorch 2.10 原生 `torch.scatter_reduce` / `Tensor.scatter_reduce` / `Tensor.scatter_reduce_`（固定 `reduce="prod"`），在昇腾 950 上交付 `ops-sparse` 公共导出符号与 Torch NPU 后端，覆盖两种 `include_self`、函数式 / `out=` / 原地入口，以及合法浮点输入的一阶反向。

## 背景介绍

### aclSparseScatterReduce_prod 算子实现目标

分组乘积归约把 `src` 中按 `index` 映射到同一输出位置的因子相乘，可选是否把 `self` 初值纳入乘积。空分组保留 `self`。该能力用于门控聚合、可靠度组合与乘法消息图模型等场景。

当前 `ops-sparse` 仅有稀疏向量散布 `aclsparseScatter`，尚无多维 strided 稠密张量分组乘积归约接口；`op-plugin` 在 Ascend 950 上对 `reduce="prod"` 仍可能回退 CPU。本任务补齐 NPU 全路径实现，禁止前反向 CPU 计算回退。

### 功能分析

对 `index` 每个有效位置 `p`，输出位置 `q` 除 `dim` 外坐标与 `p` 相同，`q[dim]=index[p]`。令 `S(q)` 为映射到 `q` 的源位置集合：

```text
S(q) 为空:
    result[q] = self[q]
S(q) 非空，include_self=False:
    result[q] = product(src[p] for p in S(q))
S(q) 非空，include_self=True:
    result[q] = self[q] * product(src[p] for p in S(q))
```

一阶反向要求 `src.shape == index.shape`，`index` 不求导。参与因子梯度等于上游梯度乘以其余参与因子乘积；有限输入必须用分组前缀-后缀排除乘积计算，禁止 `out / in`。需正确处理无零、单零、多零、`self` 为零、未命中 `grad_self` 与空 `index`。

# 需求分析（required）

## 需求描述

使用 C++、Ascend C（arch35）与 `ops-sparse` 公共 ABI 实现 `aclSparseScatterReduce_prod`，并注册到 Torch Dispatcher：`aten::scatter_reduce.two` / `two_out` / `scatter_reduce_.two` 在 `reduce="prod"` 时路由至该符号。交付 Host 校验、tiling、kernel、有界 workspace、构建导出、ATK 精度与性能内存验收证据。

## 需求拆解

1. 公共接口：独立导出 `aclSparseScatterReduce_prod`（及必要的 workspace 查询 / 反向入口），统一 strided 张量描述与 stream 约定。
2. 设备实现：Ascend 950PR/950DT（arch35）前向乘积归约 + 无除法一阶反向，覆盖连续/非连续、正负 `dim`、空分组与长尾重复索引。
3. Torch 适配：三类入口、两种 `include_self`、叶子/视图/版本计数与 `out=` 梯度拒绝契约；profiler 证明无 CPU 计算回退。
4. 验收：Native/Torch 各固定 200 + 随机 800；203 条性能；HBM 额外峰值与 workspace/L2 证据。

## 外部组件依赖

| 组件 | 用途 |
| --- | --- |
| CANN ACL Runtime | 设备、stream、异步下发 |
| Ascend C SIMT/Vector | arch35 设备核实现 |
| ops-sparse | handle、公共导出、构建体系 |
| PyTorch 2.10 / torch_npu / op-plugin | Dispatcher、Autograd、当前 NPU stream |
| 官方 ATK | 精度固定/随机用例生成与 task 运行 |

# 详细设计（required）

## 算子分析

### 数学公式

前向见上文。反向对桶 `q` 的有序参与因子序列 \(F(q)=[f_0,\ldots,f_{M-1}]\)（`include_self=True` 时含 `self[q]`）：

\[
P_i=\prod_{j<i}f_j,\quad Q_i=\prod_{j>i}f_j,\quad E_i=P_i\cdot Q_i,\quad \nabla f_i=\mathrm{grad\_output}[q]\cdot E_i
\]

- 0 个零：\(E_i\) 为其余因子乘积；
- 1 个零位于 \(z\)：仅 \(\nabla f_z\) 非零；
- ≥2 个零：全部参与因子梯度为 0；
- `include_self=False` 且命中：`grad_self[q]=0`；未命中：`grad_self[q]=grad_output[q]`。

### 支持数据类型

| 类别 | dtype | 范围 |
| --- | --- | --- |
| 必验浮点 | float32、bfloat16 | 前向 + 一阶反向 |
| 扩展浮点 | float16、float64（接口支持时） | 前向 + 反向；混合容差按任务书 |
| 整数 | 冻结兼容情况表内整型 | 仅前向，按基线整数语义精确匹配 |
| 索引 | int64 | 其他 dtype 按契约拒绝 |

### 支持形状

- 维数：0D～高维（按冻结基线，建议覆盖至 8D）；`dim ∈ [-ndim, ndim-1]`。
- 尺寸：`index.size(d) ≤ src.size(d)`；非归约轴 `index.size(d) ≤ self.size(d)`；反向 `src.shape == index.shape`。
- 布局：连续与合法非连续 strided；空 `index`、未命中位置保留 `self`。

### 接口定义

公共设备入口（逻辑契约，最终在统一 C ABI 冻结）：

```text
aclSparseScatterReduce_prod(handle, self, dim, index, src, include_self, output)
```

Torch 入口：

```python
torch.scatter_reduce(input, dim, index, src, reduce="prod", include_self=...)
input.scatter_reduce(...)
torch.scatter_reduce(..., out=out)
input.scatter_reduce_(...)
```

对应 ATen：`aten::scatter_reduce.two` / `two_out` / `scatter_reduce_.two`。

## 算子实现

### 实现方案

#### Host 侧设计

##### 1. 分核策略

沿归约轴将问题分解为互不依赖的切片。Host 读取 shape/stride/dtype/device，归一化 `dim`，计算切片数 `B`、每切片源长与桶数。按设备 AIV 核数与负载均衡分配 block；空 `index` 走快速路径（拷贝或恒等）。

##### 2. 数据分块和内存优化策略（UB / workspace）

- 小切片：优先片上共享内存完成直方图、桶偏移与乘积/前缀后缀，workspace 可为 0。
- 大切片/长尾：波次调度，工作区硬上界设计目标 ≤ 64 MiB，且严格低于 `min(112 MiB, ACL_DEV_ATTR_L2_CACHE_SIZE 实测)`。
- workspace 公式随 `B_wave`、`L_self`、`L_src`、是否反向、累加精度字节数变化；提交计算公式与最大验收规模上界。
- 临时张量与 workspace 生命周期覆盖异步 stream；纳入 CachingAllocator 追踪。

##### 3. tilingKey 规划策略

| tilingKey / 路径 | 条件 | 行为 |
| --- | --- | --- |
| FastEmpty | 空 index / 合法 0D 边界 | 拷贝或标量处理，少 launch |
| OnChip | 切片适配片上缓冲 | 单 kernel、零或极小 workspace |
| BucketCSR | 一般/长尾分布 | 计数→前缀和→成员收集→按桶长分发 |

Host 通过 TilingData 下发 `StridedMeta`（ndim、shape、stride、dim、include_self、dtype、核数、波次边界与阈值）。

#### Kernel 侧设计

##### Kernel 侧实现描述（CopyIn / Compute / CopyOut）

1. **CopyIn**：按 stride 元数据从 GM 读取 `self`/`src`/`index`/`grad_output` 分片到 UB 或寄存器路径；低精度浮点升 FP32 参与乘积。
2. **Compute**：
   - 前向：按桶聚合乘积；轻桶单线程扫描；重桶（长度 > 阈值，如 256）块内分段乘积 + 共享内存树归约。
   - 反向：同桶前缀积与后缀积扫描得到排除乘积，写 `grad_src`/`grad_self`；禁止除法。
3. **CopyOut**：RNE 写回目标 dtype；未命中位置在 `output!=self` 时逐比特拷贝 `self`，原地则保持不动（含 `-0`/NaN/Inf）。

##### Ascend C 实现流程

```mermaid
flowchart TD
    A[Host 校验与 Tiling] --> B{空 index / 快路径?}
    B -->|是| C[拷贝或标量结果]
    B -->|否| D{片上路径?}
    D -->|是| E[单 Kernel 片上直方图+归约/前缀后缀]
    D -->|否| F[Workspace 波次: 计数/偏移/收集]
    F --> G{桶长}
    G -->|轻中| H[线程级乘积或前缀后缀]
    G -->|重| I[Block 树归约 + 双扫描]
    E --> J[写 output / 梯度]
    H --> J
    I --> J
```

##### 与标杆差异

| 项目 | 本设计 | 说明 |
| --- | --- | --- |
| 并行 | 桶驱动 CSR + 轻重双粒度 | 抗长尾争用，对齐 P-002 类热点 |
| 反向 | 前缀-后缀排除乘积 | 满足零因子契约，无 `out/in` |
| 回退 | 禁止 CPU 计算回退 | Profiler 验证 NPU 路径 |

## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Ascend 950PR | √（正式验收） |
| Ascend 950DT | √ |
| Atlas A2 / A3 | ×（本任务不交付） |

目标架构：arch35 / DAV_3510。兼容环境参考：CANN 9.2.0-beta.2、PyTorch 2.10.0、torch_npu 2.10.0.post6（最终以验收实机版本为准）。

## 算子约束限制

- `self` 与 `src` dtype 相同；`index` 为 int64；三者同 device、同维数。
- 索引值须在 `[0, self.size(dim))`；越界、非法别名、设备不一致按契约报错。
- 允许契约内 `output == self`；拒绝与 `src`/`index` 非法重叠。
- 确定性开关遵循固定 PyTorch/torch_npu 契约。
- 整数仅验收前向；浮点一阶反向范围按任务书。
- 工作区不得超过 112 MiB 且不超过设备查询 L2；HBM 额外峰值满足 `max(16 MiB, 1.5×GPU对照)`。

# 可维可测分析

## 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度 | Native/Torch 各 200 固定 + 800 随机；CPU Golden（升 float64 独立乘积）；float32 `atol=rtol=2^-13`，bfloat16 `2^-7`，float16（若支持）`2^-10`；匹配率 ≥0.99；特殊值单独统计 | 任务书 §3.2 + 混合容差标准 |
| 反向精度 | `grad_self`/`grad_src` 独立 Golden；零因子专项；任一梯度失败即整例失败 | 任务书 §3.2 |
| 性能 | 203 条冻结用例；预热≥10、采样≥30 取中位；`GPU Kernel中位 / NPU Kernel中位 ≥ 0.3` | 任务书 §3.3、gpu_performance_Reduce_prod.csv |
| 内存 | 额外峰值门槛；>500 MiB 时 1.5×GPU 或 workspace≤L2 路线二选一 | 任务书 §3.4 |

代表场景：ACC-001 分组门控、ACC-002 零因子梯度、ACC-003 多维非连续与特殊值；性能 P-001/P-002/P-003。

## 兼容性分析

- 公共符号与五类 ScatterReduce 共用 ABI 约定；本任务只落地 `prod` 分支。
- Torch 非 `"prod"` 归约不破坏既有路径。
- 与已有 `aclsparseScatter` 目录隔离（建议 `sparse/scatter_reduce/`），arch35 独立编译。
- 验收工程可独立加载注册；合入时复用目标分支统一注册表。

## 测试与验收方案

1. Host/Kernel UT：dtype、dim、空 index、别名、错误码。
2. ATK：`atk case` / `atk task`，记录版本、seed、SHA256、日志。
3. Profiler：正式 Torch 入口与公共 C 接口设备执行证据，无 CPU 计算回退。
4. 性能/内存脚本：与任务包 `test_cases/performance/` 口径一致。
5. 交付 `task_submission` 自验证说明与报告（精度/性能/内存）。
