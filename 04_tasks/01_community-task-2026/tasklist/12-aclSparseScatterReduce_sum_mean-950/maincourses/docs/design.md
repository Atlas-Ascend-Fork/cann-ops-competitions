# 需求背景

## 需求来源

12 月 CANN 社区任务《aclSparseScatterReduce_sum 与 aclSparseScatterReduce_mean 算子开发（950）》。实现昇腾 950 的逐元素索引求和、均值和一阶反向，并接入 PyTorch 原生 `scatter_reduce` 的三个入口。正式验收以任务书及其随附的 `test_cases/` 为准。[昇腾社区任务](https://www.hiascend.com/activities/task-center/details/bc51d102d5464735995aab2945ff0625)

图神经网络的邻居聚合和 Segment 模型需要在不规则索引下按组求和或求均值。融合计数、求和与写回可以减少设备调度和 HBM 临时张量，保持前向与训练梯度均在 NPU 执行。

## 上游现状

| 仓库与基线 | 关联位置 | 本设计的接入点 |
| --- | --- | --- |
| `cann/ops-sparse` `cf568b67061cc9d323d3438be697500448d76159` | `include/cann_ops_sparse.h`、`sparse/scatter/arch35/scatter_host.cpp`、`scatter_kernel.cpp` | 复用公开头、架构分派、构建和设备调度约定。现有 `aclsparseScatter` 的稀疏向量写入接口与本任务的 ND 逐元素归约分别维护。 |
| `Ascend/op-plugin` `d810b9a47701d3aff943d1ebc789bd6fb6fb4798` | `op_plugin/ops/opapi/ScatterReduceKernelNpuOpApi.cpp` | `scatter_reduce`、`scatter_reduce_out`、`scatter_reduce_` 现有 ACLNN 分支只覆盖特定的 950 之前平台、FP32 和带初值的求和，其余路径调用 CPU fallback。950 的 `sum` 和 `mean` 在已有注册归属内新增设备分支。 |
| `pytorch/pytorch` `v2.10.0` | `aten/src/ATen/native/TensorAdvancedIndexing.cpp`、`torch/csrc/autograd/FunctionsManual.cpp`、`tools/autograd/derivatives.yaml` | 对齐 structured meta、错误条件和生成的 Autograd 行为。上游均值反向以 `grad`/`src` 的 dtype 构造计数张量，BF16 长组需要升精度计数。 |

# 需求分析

## 接口和行为

| 项目 | 设计契约 |
| --- | --- |
| 输入 | `self`、`src` 同 dtype，同 NPU；`index` 必须为 int64。`dim` 用 PyTorch 2.10 的标量规则和负轴规则归一化。非标量时三者 rank 相同，`index.size(d) <= src.size(d)`，非归约轴上 `index.size(d) <= self.size(d)`。 |
| 布局 | 支持合法 strided ND、非零 storage offset、转置及非连续输出；`index` 可为零步长展开视图。shape、stride 和地址范围用检查过的 64 位算术计算。 |
| 数据类型 | 必测 FP32、BF16。固定精度包另含 FP16、FP64、uint8、int8、int16、int32、int64，逐模式验证冻结 PyTorch 2.10 的合法组合和异常行为。长组计数用整数，整数中间结果复现目标 dtype 溢出，均值执行整数向下取整。 |
| Torch 分发 | `aten::scatter_reduce.two`、`aten::scatter_reduce.two_out`、`aten::scatter_reduce_.two` 分别保留独立结果、`out` 对象与原地对象身份；两个模式分别调用具名设备符号。 |
| 前向 | 空索引为恒等，未命中位置复制原值。命中位置按 `include_self` 决定是否使用 `self`。负索引和上界越界依冻结契约报错。 |
| 反向 | 支持冻结版本允许求导的浮点输入且 `src.shape == index.shape`。覆盖仅 `self`、仅 `src`、双输入及合法原地。索引不求导，启用梯度时 `out=` 的拒绝行为由框架处理。 |
| 确定性 | 按冻结的 PyTorch 2.10 契约区分应提供确定性结果的组合、被拒绝的组合和 `warn_only` 行为。确定性路径使用固定归并顺序。 |

## 数学定义

对 `index` 每个位置 `p`，目的位置 `q` 的非归约轴坐标取自 `p`，归约轴坐标取 `index[p]`。记 `S(q)` 为映射到 `q` 的源位置集合，`c(q) = len(S(q))`，`s = int(include_self)`。

- `c(q) == 0` 时复制 `self[q]`，保留未命中值的 dtype、NaN 分类及无穷符号。
- `c(q) > 0` 时累加 `sum(src[p] for p in S(q))`。依据 `s` 加入 `self[q]`。求和直接写回，均值除以 `c(q) + s` 后写回。
- 浮点反向以 `g = grad_output`。未命中时 `grad_self[q] = g[q]`，命中且 `s == 0` 时 `grad_self[q] = 0`，其他命中位置的梯度在求和、均值下分别为 `g[q]`、`g[q] / (c(q) + 1)`。求和 `grad_src[p] = g[q]`，均值 `grad_src[p] = g[q] / (c(q) + s)`。

# 详细设计

## Host 与公共 ABI

在 `ops-sparse` 公共头文件声明并从共享库导出下列逻辑入口：

```text
aclSparseScatterReduce_sum(handle, self, dim, index, src, include_self, output)
aclSparseScatterReduce_mean(handle, self, dim, index, src, include_self, output)
```

五种归约共同使用一套 C ABI。张量描述符传递地址、内存范围、shape、stride、dtype 和设备。`self`、`src`、`index` 为只读输入，`output` 为调用方提供的可写描述符，显式支持与 `self` 的合法原地别名。共享的 workspace 查询返回字节数与对齐要求，并和执行使用相同的 tiling 计算。公共评审冻结实际 C 类型、错误码、工作区接口和兼容策略，其他任务可在同一 ABI 下增加具名入口。

Host 校验 handle、设备、dtype、rank、归约轴、地址可达范围、workspace 和输出合法性，遵循 PyTorch 2.10 对空输入、标量、别名与异常顺序的规则。Tensor 的有效基址计入 storage offset。shape 或 stride 乘法及最大字节偏移先做溢出检查。Host 无需读取索引数据。Kernel 每次在构造目标地址前验证索引值，用框架支持的设备异常通道上报非法索引，在调用或后续同步时传播错误。需要隔离输出写入的场景采用先校验、同流后续阶段再写出的形式。

`handle` 的 stream 取自调用线程目标设备上的当前 PyTorch NPU stream。Host 参数与 tiling 数据在提交时复制或由执行器持有。用户缓冲、工作区和临时 Tensor 在设备最后一次访问结束前保持有效。由框架分配的跨流存储登记实际使用流，连续提交之间只依赖同流顺序和显式事件，避免默认流依赖、常态全局同步和静态可写暂存。错误在原生接口和 Torch 层转换为各自约定的状态或异常。

## Tiling 与设备内核

把非归约轴合并成逻辑切片。设 `K = index.size(dim)`、`D = self.size(dim)`。每个切片可独立归约。对连续或满足 stride 合并条件的视图，tiling 把轴前、归约轴、轴后整理成外层、K/D 和内层特征。对于任意 strided 视图，从逻辑坐标分别计算 `src`、`index`、`self`、`output` 偏移。`index` 对每一元素寻址。只有通过描述符证明每列共享索引（例如对应轴确为零步长）时才允许每行读取一次索引。

| 条件 | 分核及执行 |
| --- | --- |
| 空 `index` | 函数式或 `out` 按布局复制 `self`，原地恒等。空输出沿用框架正常的结果路径。 |
| 足够多的独立切片，单切片 D 及计数可放入 UB | 每个核独占一组完整切片。行内归约按行分核，首轴归约按相邻特征列分核，尽量批量搬运连续元素。按 K 分块从 GM 流式读取索引和值，计数与累加放在 UB，在同次 kernel 内处理命中规则、除法和写回。 |
| 少切片、长 K 或 D 大于片上容量 | 对 `index` 的逻辑区间分块并行扫描，用每核局部聚合减少同址原子竞争。一般路径在全局累加和整数计数后同流执行融合终结。高冲突时按内存预算给若干分片独立的缓冲，再按分片归并。超预算时按非归约切片分窗；单切片超预算时按目标轴分段处理，不保存逐源元素的映射表。 |
| 确定性模式 | 每个分片以固定输入顺序累加，按分片顺序归并。若一个目标块跨越多个分片，保留固定分片编号与归并顺序。按冻结契约处理要求报错的组合。 |
| 小输入和合法标量 | 少量核心完成初始化、归约和写回。标量使用等效单元素寻址。尾块按有效元素谓词读写，未对齐视图走安全搬运路径。 |

Tiling 由归一化的 shape、stride、dtype、归约方式、工作区上界和设备 UB/核数决定。按平台查询容量选择目标 tile、输入 tile 和流水级数。单核独占消除跨核写冲突。需要全局初始化、积累、归并与写回的多阶段路径通过独立 kernel 的同流顺序建立边界。首先核验编译器和 arch35 对相应原子数据类型的支持；缺少所需原子操作的 dtype 使用有序独立分片及具备所需位宽的设备计算。任何路径都在写回前处理 `count == 0` 和 `include_self`。

FP16/BF16 输入转换至 FP32，FP32 普通路径用 FP32 累加，长组或强抵消路径按精度结果启用固定分片归并或补偿求和。FP64 保持任务要求的双精度语义；若目标设备原生指令覆盖不足，先验证双精度设备实现或软件等效算术，再启用该组合。整数路径先冻结 PyTorch 2.10 的求和回绕、计数 dtype、均值舍入和回写次序，再用边界样本验证。实现用无符号整数运算表达回绕，按冻结契约执行符号正确的 floor 除法。特殊值按独立的 NaN/Inf 规则验证。被排除的初值通过控制流跳过，避免被乘零后继续影响结果。

## Torch 后端与一阶反向

现有 `ScatterReduceKernelNpuOpApi.cpp` 保持三类入口的单一注册归属，950 对 `sum`、`mean` 走 `ops-sparse` 公共 ABI。公共框架尚未合入时，在交付的 op-plugin 构建中包含所需适配和注册。设备库需可由该构建定位，加载时核对 ABI 与架构。其他三种标准归约模式沿用目标分支已有路径，回归其行为及旧硬件分支。功能、兼容性和性能分别使用实际加载的 torch_npu/op-plugin 与设备库提交复现。

函数式入口分配符合冻结契约的结果；`out` 路径使用框架的输出检查和 resize，兼容合法 strided 输出。原地路径复用框架对 Autograd、视图、版本计数及叶张量的检查。原地 kernel 在完成该输出区域所需的输入读取后写回；冻结契约禁止的重叠在写入前拒绝。冻结版本允许但存在跨块读写依赖的别名，使用受控快照并计入临时显存。

沿用 PyTorch 的 Autograd 契约。设备组合基线使用 `gather` 提取梯度、整数 `scatter_add` 统计命中、设备掩码与除法产生梯度。`sum/include_self=True` 复用原 `grad_output` 作为 `grad_self`，只在需要 `grad_src` 时执行 gather。`mean` 以 int32（可证明范围时）或 int64 精确计数，低精度梯度升至 FP32 完成除法后回写。BF16 计数提升通过现有可用的 Autograd 公式扩展点接入；若固定 PyTorch 构建缺乏该扩展点，则在同一构建中为 PrivateUse1 的适用模式接入专用反向，复用对应的 ADInplaceOrView 行为并验证优先级。保存张量及版本检查沿用框架语义。融合实现复用正向计数逻辑，按需写两个梯度，使用输入索引遍历 `grad_src` 并在同一循环获取上游梯度及计数。性能基线先评估在反向内重算计数，将保存计数作为需同时验证峰值和跨阶段生命周期的备选。

## 性能和工作区

以三类代表场景定位瓶颈。P-001 优先减少小算子的多次发射。P-002 需要兼顾首轴的连续特征搬运与长尾重复索引下的竞争。P-003 按行和源块搬运，减少通用寻址和尾部分支。组数与核数、原子竞争、布局恢复和反向重复读取分别通过 kernel 数与 trace 定位。在独立切片路径，一次前向只需读 `index`、`src` 和涉及的 `self`，直接写输出。以冻结清单为回归范围，根据形状和布局选择分派。

设当前工作窗口中的输出元素数为 `B`，分片数为 `R`，累加器和计数器分别占 `A`、`C` 字节。FP32/BF16 下 `A = 4`，可证明计数不溢出时 `C = 4`，否则使用 8 字节。原子或分片路径的数据区上界为 `align(R × B × A) + align(R × B × C)`，另计 tiling/错误状态、别名快照及实际并存的布局缓冲；使用不分片全局归约时 `R = 1`。如果精度策略需要独立补偿数组，按其元素位宽纳入同一个工作区预算。空间查询结果与分窗策略使用相同上界。UB 路径的局部工作区由 `B × (A + C)`、输入双缓冲和输出 tile 确定，Host 按真实对齐和 UB 容量分配。

额外 HBM 峰值与官方 GPU 实测逐例比较。大物理输入输出采用总峰值对照路线，严格超过 500 MiB 时验证 HBM 总峰值倍率。官方包内普通性能 CSV 最大记录 I/O 为 142,606,336 字节，大内存专项用 `--memory-only` 单独验证。设备查询 `ACL_DEV_ATTR_L2_CACHE_SIZE` 并记录原始字节值，参考为 117,440,512 字节。若最终采用片上路线，工作区上限取 112 MiB 和实测 L2 中的较小者，并补充真实片上驻留证据。

## 支持硬件

| 环境 | 验证计划 |
| --- | --- |
| Ascend 950PR | 正式功能、精度、性能、内存和模型验证。参考环境为 CANN 9.2.0-beta.2、torch_npu 2.10.0.post6、对应 PyTorch 2.10、发布仓最新已发布的 ATK wheel。 |
| Ascend 950DT | 设备接口、必要 dtype、三类 Torch 路由、反向和异步行为在真实设备上运行验证。 |
| GPU 对标 | PyTorch 2.10.0 cu126，记录 CUDA、驱动、GPU 型号、Torch 提交和分配器配置。 |

## 算子约束限制

索引范围从归约轴容量得到。对非连续布局按描述符寻址。按冻结版本应用设备、dtype、shape、别名、可求导性和确定性约束。软件版本变化后重测功能与设备路由，并记录实际驱动、固件、工具链和各仓提交。

# 可维可测分析

## 精度标准与验证

| dtype | atol 与 rtol | 匹配率 | 最大有限绝对误差 |
| --- | --- | --- | --- |
| FP16 | 2⁻¹⁰ | ≥ 99% | ≤ max(0.1, 32 ULP) |
| BF16 | 2⁻⁷ | ≥ 99% | ≤ max(0.1, 32 ULP) |
| FP32 | 2⁻¹³ | ≥ 99% | ≤ max(0.01, 32 ULP) |
| FP64 | 2⁻²⁴ | ≥ 99% | ≤ max(1e-10, 32 ULP) |
| 整数 | 逐元素一致 | 100% | 0 |

普通值使用独立 CPU 高精度 Golden，按任务书在对应低精度参考值处取 ULP。任务包 `acceptance_common/scatter.py` 的部分整数路径先转 float64，计算均值后再转目标 dtype。窄整型累加溢出及超出 float64 精确整数范围的 int64，另用冻结版本和独立整数参考交叉检查。若与原包 Golden 有差异，保留原始结果并提请确认。特殊值核对 NaN/Inf 位置及 Inf 符号，有限位置按逐点混合容差验收。原生接口和 Torch 各运行 ATK 固定 200、现场随机 800，共 2,000 条。生成与执行使用同一 ATK 版本，经 `atk case` 和 `atk task` 保存 ID、seed、元数据、比较结果和原始日志。

重点复测 ACC-001 的空组保留、ACC-002 的列间独立索引和轴等价、ACC-003 的 strided 写回与特殊值。覆盖 rank、标量、空 `index`、负索引、上界越界、非法输出重叠、一阶梯度三种输入组合、多 stream 并发及分配失败后恢复。通过 `_dispatch_dump_table` 和 profiler 检查设备归约、计数、梯度及无 Host 拷贝回退。Segment 模型分别运行 FP32 与 BF16 AMP 80 步，记录 loss、两个输入梯度和参数更新对照。

## 性能与内存标准

| 项目 | 验收与证据 |
| --- | --- |
| 性能 | `official_performance.json` 含 203 条前向、其中 138 条含反向。每阶段在至少 10 次预热后采集至少 30 次，同调用下将设备计算 kernel 求和，再取中位数。每一阶段 `GPU kernel 中位时间 / NPU kernel 中位时间 >= 0.3`。同 stream Event 及 Host 端到端时间单列，记录原始样本及 trace。 |
| 两端口径 | 使用相同冻结输入和 Torch 入口，按官方规则核对输入指纹。原地恢复与反向测试图准备在对应计时区间外；调用内的真实转换、计数、同步和梯度保存费用归入发生的阶段。对仅含拷贝、缺失活动和 trace 错误的阶段排查原始记录，并保留比较器对其的状态。 |
| HBM | 输入和约定输出就绪作为基线。追踪分配器及 ACLNN/native 分配，按物理存储去重。额外峰值 ≤ max(16 MiB, 1.5 × GPU 额外峰值)；大 I/O 专项使用总峰值 ≤ 1.5 × GPU 总峰值。检查长循环创建、释放和跨流并发后的资源回收。 |

冻结 CSV 提供 203 条前向、138 条反向的 GPU kernel 样本汇总。CSV 的部分分配字段属于框架统计，完整 HBM 验收采集另外关联 native 分配。以上是实施和验收口径，待代码落地后在固定提交上采集。

## 兼容性与评审项

- `ops-sparse` 与其他归约任务共同确认公开 ABI、错误码、workspace 所有权、导出以及五个具名符号；前向和反向注册均由同一 op-plugin 构建管理。通用融合设备算子如需单独沉淀则提交到 `ops-nn`，标注仓间版本依赖。
- 在最终冻结的 PyTorch 2.10 构建核实低精度反向扩展点。验证既有 `prod/amax/amin` 与旧硬件的分发、函数式和原地行为。
- 按顺序完成设备基线、代表场景、首轮全量、定向优化和同一候选构建全量复验，交付实际日志与 trace。
