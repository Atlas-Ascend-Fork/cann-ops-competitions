# 需求背景

## 需求来源

本设计对应 2026 年 12 月 aclSparseScatterReduce_amax 与 aclSparseScatterReduce_amin（950）任务。依据[任务页面](https://www.hiascend.com/activities/task-center/details/975ada695d6944a18f63f6deb5c4a296)及[任务书附件](https://www.hiascend.com/p/resource/202612/2ae35818fd3748cda8625d82a104094a.zip)，采用 2026-12-09 UTC 获取的快照 `20261209T051217.686909Z-3a2e5b`。发布附件未标注可核实的 Git commit，快照与源码版本分别记录。

## 背景介绍

按索引取极值用于图邻居特征选择、点云体素聚合及分段上下界统计。前向需保留空分组，反向需正确分配并列极值梯度。以原生 Torch 接口接入训练，避免设备张量回到 CPU 计算。

# 需求分析

## 需求描述与拆解

在 ops-sparse 提供两个真实导出的 C ABI：`aclSparseScatterReduce_amax(handle,self,dim,index,src,include_self,output)` 与 `aclSparseScatterReduce_amin(...)`。handle、状态码复用公共类型，张量描述包含设备存储基址、存储元素数、偏移、shape、元素 stride、dtype 和设备编号。声明放入公共头，实现在 `sparse/scatter_reduce/arch35/`，测试和文档随实现交付。

Torch 的 `aten::scatter_reduce.two`、`aten::scatter_reduce.two_out` 与 `aten::scatter_reduce_.two` 在统一的 PrivateUse1 注册中将 amax、amin 路由到对应符号。保留其他模式现有路由，避免递归调用同一注册。函数式输出独立，out 返回原对象并按规则 resize，原地返回 self。维持框架 Autograd、ADInplaceOrView、版本计数、叶子限制和 out 求导拒绝。

以 PyTorch 2.10.0 CPU 冻结合法 dtype、索引位宽、标量、空输入、任意合法维数、stride、输出别名及确定性行为。必须覆盖 FP32/BF16，逐项确认 FP16/FP64、整数、bool、complex 的模式支持。对不支持组合保持拒绝。self、src、output 同设备、同 dtype，index 按冻结合法索引位宽且同设备；非空 index 与 self、src 同维，各轴 index 不大于 src，非 dim 轴 index 不大于 self。支持负轴、逐元素索引、重复/长尾索引、合法非连续和存储偏移。空 index 也校验元数据和输出契约。

950PR 正式验收，950DT 验证兼容可运行性。兼容基线为 CANN 9.2.0-beta.2、PyTorch 2.10.0、torch_npu 2.10.0.post6；交付版本重新冻结。记录设备、驱动、编译器、依赖 commit 和 `ACL_DEV_ATTR_L2_CACHE_SIZE` 原始字节数。

# 详细设计

## 算子分析

对 index 坐标 p，将 dim 轴替换为 index[p] 得到 q。记命中集合 S(q)。S 为空时 y[q]=self[q]；否则对 src 的命中值取极值，include_self 为真时加入 self。结果直接选择输入表示，避免整数或 FP64 经 FP32 转换丢失精度。NaN 分类传播、有符号零和 Inf 单列冻结规则。

有限值反向沿用 PyTorch 2.10 的比较和计数公式：`c[q]=(self[q]==y[q])+sum(src[p]==y[q])`。匹配源元素取得 `g[q]/c[q]`；self 匹配时取得同值，但 include_self=False 的命中位置最终清零其 self 梯度。未命中位置保留上游梯度。尤其 self=[2]、src=[2,2]、index=[0,0]、include_self=False 时，两个 grad_src 均为 1/3，grad_self 为 0，不把分母改成 2。[固定反向源码](https://github.com/pytorch/pytorch/blob/v2.10.0/torch/csrc/autograd/FunctionsManual.cpp)

通用确定性基线由线程独占输出元素并按逻辑顺序扫描对应索引切片。它无需跨线程竞争，能保留完整 stride 和特殊值语义，但复杂度为每切片 O(output_rows×source_rows×lanes)。热点优化采用输入线性遍历加分区极值归并，将复杂度降至 O(I+O×分区数)。分区策略必须处理逐列不同索引，不能以首列索引替代完整 index。

## 算子实现

### Host/Tiling 设计

Host 先验证 handle 当前设备、流、描述符、大小乘法溢出、存储边界与可写布局。除精确允许的 self/output 别名外，拒绝与 src/index 重叠以及非法内部重叠。维数上限按冻结框架及硬件资源规则核对；元数据通过 launch 参数传递，设备数据不回传到 host。索引值由设备边界谓词检查，越界以异步设备错误报告，并使用隔离进程测试。

标量归一成长度为一的轴。Host 将维度分成归约轴、相邻通道轴和外层切片；分别保留四个张量的 stride。按设备核数和元素量分配线程块，尾部范围逐元素保护。空输出不 launch；空 index 仅复制 self。非连续输出直接按 stride 写入，避免无条件连续化。

工作区查询报告当前路径完整上界。基线不分配数据工作区；优化路径按输出片 B、分区 P、极值表示宽度 V、命中状态 H 计入 `B×P×(V+H)`，另含对齐与元数据。按片分批可限制同时存活容量。工作区及临时张量在当前流完成前保持有效，handle 私有工作区不跨并发流共享；需要改变绑定或扩容时等待先前操作完成或采用独立上下文。

### Kernel 设计

采用 950 Ascend C SIMT。通用核每个线程独占一个输出点，读取原 self，按 src/index 独立 stride 扫描命中值。include_self=False 从首个命中值初始化，完全排除原 self 的 NaN/Inf；无命中则原样输出。比较选择原始输入表示，FP16/BF16 在精确可表示的 FP32 中比较后保留源值，整数按真实位宽比较，FP64 用原始 IEEE 位模式的有序比较和 NaN 分类补齐硬件能力。相等零的选择顺序固定并按允许集合验收。

快速路径使用初始化、局部归约、归并/写回的流顺序阶段。每个分区保存命中状态和极值；NaN 独立标记，不能被数值原子 max/min 静默忽略。长尾输入在 UB 中局部合并，跨分区按固定次序归并。非连续或不满足资源约束的分支保持通用路径。确定性模式只选择可证明固定次序的路径。每次 launch 检查实际提交错误。

反向优先复用框架 `scatter_reduce_backward`，用 profiler 核验比较、计数、scatter_add、gather、除法和掩码全部在 NPU。必要时补齐依赖设备实现或融合反向：按输出点统计匹配数并写 grad_self，再按源点 gather 梯度和计数写 grad_src。保存原地前的 self 满足梯度语义；FP64 的比较与除法保持双精度。自定义反向如需使用，保持框架保存张量的版本校验及可选输入梯度。

验收允许独立加载的注册库；将其与 ops-sparse 构建、加载版本、符号和注册归属一并交付，后续目标仓已有公共注册时只接入相应模式。已有 ACLNN 路径仅在确认 950、特殊值、完整 dtype 和无 CPU 回退契约后作为可选设备基线。[op-plugin 贡献指南](https://gitcode.com/Ascend/op-plugin/blob/master/CONTRIBUTING.md)

## 支持硬件与约束

目标为 Ascend950PR/950DT 的 arch35。核数、UB 和 L2 以实际平台查询为准，SIMT 原子、地址宽度、DMA 对齐和尾部限制按所用 CANN 编译器验证。任务 L2 参考值为 117440512 字节；仅有容量上界不能证明片上使用。若采用片上工作区验收路线，还需访问或执行证据。内存不足返回明确状态，不缩小必测规模或回退 CPU。

# 可维可测分析

| 项目 | 验证计划和判据 |
|---|---|
| 精度 | 官方最新发布 ATK 同版本执行 case/task；原生与 Torch 分别 200 固定+800 独立种子随机。保留用例 ID、分布参数、SHA256、dtype、shape/stride、属性和比较器版本。独立 CPU Golden 建立逐元素分组，整数/bool 完全一致，有限浮点前向选择输入值。 |
| 反向 | FP16/FP32/BF16/FP64 使用任务阈值 2^-10/2^-13/2^-7/2^-24、至少 99% 匹配率及最大误差门槛；分别 self-only/src-only/joint。包括并列极值锚点、未命中、排除初值、原地版本和非法 out 求导。 |
| 特殊与错误 | NaN/Inf 分类与符号、零符号允许集合；非法 dim/dtype/device/shape/index、别名、资源不足及确定性模式。保护区检查和异步错误隔离。 |
| 路由与流 | 导出符号、三个 Dispatcher 表、前反向 profiler，禁止 CPU 计算回退；验证当前设备、非默认流、跨流依赖、并发隔离和重复释放。 |
| 性能 | 203 冻结非空用例，同输入和 SHA256，预热至少 10 次、正式至少 30 次；每次调用计算 kernel 总和再取中位数。GPU 使用 PyTorch 2.10.0 cu126 原生接口，记录 GPU 型号、驱动、CUDA、分配器配置及逐模式前反向支持表；GPU/NPU 逐例前向及适用反向比值至少 0.3，另报告前后向合计耗时。Event 单列，原地恢复在计时外，复制及内部临时处理在范围内。 |
| 内存 | 框架与 native 完整分配追踪，输入就绪 baseline、全过程 peak、extra；额外峰值不超过 max(16MiB,1.5×GPU extra)。超过 500MiB 专项要求 NPU 真实总峰值不超过 GPU 的 1.5 倍，或工作区不超过 min(117440512 字节,实测 L2 字节数) 且提交片上实际使用证据。 |
| 兼容与复现 | 950PR 正式运行及 950DT 适用正确性；独立检出最终 commit，验证从空数据目录生成、构建、ATK、计时、报告命令。保留未执行和依赖限制，所有必测达标后才生成验收包。 |

交付公共接口、独立注册和反向、测试与 Golden，以及任务规定的自验证说明、精度/性能/内存 XLSX 和原始日志。GPU 原始 trace 与 NPU 同口径关联；报告不以汇总 CSV 替代必交追踪。[ops-sparse 贡献指南](https://gitcode.com/cann/ops-sparse/blob/master/CONTRIBUTING.md) · [ATK 发布仓](https://gitcode.com/AscendTest/ATK)
