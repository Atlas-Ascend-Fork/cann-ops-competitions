# gemvStridedBatched 系列五个算子（Atlas A2/A3）设计文档

## 需求背景

任务要求在 A2/A3 开发批量 GEMV 的固定跨距接口，包括 S、HSH、HSS、TST、TSS 五种变体。调用每个 batch 的 A、X、Y 地址由基址和各自跨距确定。 [官方任务页](https://www.hiascend.com/activities/task-center/details/404250b6e18c4c3b853c73526ed0570f) · [公开接口](https://gitcode.com/cann/ops-blas/blob/master/include/cann_ops_blas.h)

## 需求分析

计算 `Y_b = alpha * op(A_b) * X_b + beta * Y_b`。公开接口先传 handle、`trans`、`m/n`、FP32 `alpha`，再传 `A/lda/strideA`、`x/incx/stridex`、FP32 `beta`、`y/incy/stridey` 与 `batchCount`。三个 `stride` 为 `int64_t`，以对应缓冲区元素计数。对于列主序 `A`，`A(row,col)` 位于 `col*lda+row`，`lda` 下界为 `max(1,m)`。`N` 模式的 X/Y 逻辑长度为 `n/m`，`T/C` 为 `m/n`；实数路径的 `C` 与 `T` 计算一致。

| 变体 | A / X | Y | 累加与标量 |
| --- | --- | --- | --- |
| S | FP32 | FP32 | FP32 |
| HSH | FP16 | FP16 | FP32 |
| HSS | FP16 | FP32 | FP32 |
| TST | BF16 | BF16 | FP32 |
| TSS | BF16 | FP32 | FP32 |

切分前明确四类边界：空调用的返回顺序、非正批跨距是否允许、向量负步长的起点，以及输出批区间的重叠契约。现有 `arch22` Host 对非空调用拒绝非正 `stride` 与空指针，并在指针校验后按批数分核。对照正式任务书前，将这些行为作为现有实现记录，不扩展接口允许范围。

## 详细设计

Host 以 64 位乘加计算 `base + b*stride + intraBatchOffset` 的最大范围，使用每个 dtype 自身字节宽度并校验输出区间。先处理符合契约的空调用和只缩放，再进入计算切分。设备侧按批与输出 tile 枚举任务，无需额外拷贝设备指针表。跨距等于紧凑尺寸且对齐时批量搬运；带 gap 或逻辑步长时按实际偏移单独搬运，保持已有内存布局。

对长度 `L` 的非空向量，物理跨度为 `1 + (L-1)*abs(inc)`。负步长以内存基址加 `(L-1)*abs(inc)` 得到首逻辑元素，再沿有符号 `inc` 移动。整批上界还需考虑 `(batchCount-1)*stride`。当一个 tile 并不拥有全部 lane 时，仅写回有效逻辑位置，规避批间 gap 和非 unit-stride 的空洞。

`N` 方向复用 X 的 K 分块，用向量路径同时处理多个输出行。`T/C` 按独立输出列聚合，短 K 使用批内融合，长 K 通过分片加载及向量 reduction 维持资源占用。同一批的 Y 由唯一块拥有，避免原地计算时别的批覆盖同一地址；如任务书允许特殊跨距，单独实现其定义的语义。`beta=0` 直接写入实际位置，输出间隙留给调用者。

### 硬件和兼容性

目标为 Atlas A2/A3 的 `arch22` 路径。先用现有分核路径作为对照，再在 `batchCount` 小、单批输出较长的用例开启批内输出切分，保留大批次的纯批次并行。调优保持五个公开符号、参数顺序、列主序解释和 handle 绑定 stream 不变。正式测试报告写明所用芯片、CANN、输入 dtype 及核数。

## 可维可测分析

| 验证点 | 用例与证据 |
| --- | --- |
| 跨距以元素计 | 分别用 FP16 输入、FP32 输出及三个不同的 batch 间距检查地址；逐项核对输出空洞和批间哨兵 |
| 步长与转置 | `N/T/C` 各跑非方阵，覆盖负 `incx`、负 `incy` 和带 padding 的 `lda` |
| 数值 | CPU FP64 参考乘加，FP16/BF16 输出按契约收窄；覆盖随机值、次正规、`alpha=0` 与 `beta=0` |
| 错误路径 | 零维、零批数、非法枚举与最大跨度；零批跨距单独按任务书核对返回值 |
| 性能 | 在相同芯片、dtype 和测试件上比较现有路径与候选路径，记录 raw kernel、完整调用及 ACL Event 辅助数据 |

正式合格判断使用任务附件中的精度阈值、基线键、预热和样本条件。测试报告逐条标记失败原因、只缩放或外部工作区路径，并附完整实验命令。
