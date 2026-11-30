# gemvBatched 系列五个算子（Atlas A2/A3）设计文档

## 需求背景

任务在 A2/A3 上提供 `aclblasSgemvBatched` 及 HSH、HSS、TST、TSS 四种精度变体。每个矩阵或向量由设备端指针数组提供，批内地址可分散。 [官方任务页](https://www.hiascend.com/activities/task-center/details/d82eff6522c34a1a89710f93bb8926b7) · [公开接口](https://gitcode.com/cann/ops-blas/blob/master/include/cann_ops_blas.h)

## 需求分析

每批执行 `Y[b] = alpha * op(A[b]) * X[b] + beta * Y[b]`。公开接口按顺序接收 handle、`trans`、`m/n`、FP32 `alpha`、`Aarray/lda`、`xarray/incx`、FP32 `beta`、`yarray/incy`、`batchCount`。`Aarray`、`xarray`、`yarray` 分别提供设备矩阵、输入向量和输出向量的指针表。同一批内的列主序地址由 `Aarray[b] + col*lda + row` 得到。`op=N` 时 X/Y 长度为 `n/m`，`op=T/C` 时为 `m/n`。

| 变体 | A / X | Y | 累加与标量 |
| --- | --- | --- | --- |
| S | FP32 | FP32 | FP32 |
| HSH | FP16 | FP16 | FP32 |
| HSS | FP16 | FP32 | FP32 |
| TST | BF16 | BF16 | FP32 |
| TSS | BF16 | FP32 | FP32 |

低精度 Y 在写回最后一步收窄。实数 `C` 与 `T` 的数学结果一致。现有 `arch22` Host 对非正 `m/n/batchCount` 返回参数错误，检查三个表和两个标量指针。空尺寸、状态码顺序、标量位置以及空表项容许条件以任务书用例为准。

## 详细设计

Host 验证常规维度、列主序下的 `lda`、有符号步长、批数及地址跨度。只校验指针数组的参数和调用条件，实际数据地址由 kernel 从表中读取。使用 `(batch, logicalOutputTile)` 建立任务坐标，批内输出块严格分离，不假定不同 batch 的缓冲区连续。快速返回和只缩放输出按官方用例管理对象读取条件。

设备端在每批开始时读取与该批对应的三条指针，后续 tile 只访问必要的表项。对于长度 `L` 的负步长向量，逻辑首元素在物理偏移 `(L-1)*abs(inc)`，然后每步按有符号 `inc` 前进；正步长首偏移为零。以 `int64_t` 计算 `lda*n`、`(L-1)*abs(inc)` 等边界，最终缩窄的临时描述符在填入前检查可表示范围。输出表元素的有效性和不同批输出之间的别名约束按调用契约限定。

`N` 路径按输出行块读列并沿 K 累加，同一批的 X 片段在块内复用。`T/C` 路径把矩阵连续列映射为输出点积，可同时维护多个输出累加量。小问题让每核处理多个 batch，较大问题按输出块分散。首版完整归约在输出块内完成，根据 K 长向量的实测再决定是否使用局部归约与二次合并。

复用加载与缩放代码，通过 dtype 参数控制设备侧扩展和最终 round-to-nearest 写回。按 `incx/incy` 的逻辑坐标收集与散写，尾部只提交有效项。`beta=0` 跳过对旧 Y 的读，输出间隙和未选择位置保持不变。

### 硬件和兼容性

目标为 Atlas A2/A3。沿用 `arch22` 版入口和 handle 所绑定的 stream。现有小任务路径作为对照，只有在用例显示单批输出不足以填满核且指针表访问开销可接受时开启批内切分。两种路径共用相同标量和错误码处理。

## 可维可测分析

| 验证点 | 用例与证据 |
| --- | --- |
| 设备表寻址 | A、X、Y 分别以不同排列填表；用每批不同的值、不同物理地址和对齐偏移核对逻辑批号 |
| 输出所有权 | 检查表本身、输入、矩阵 padding、输出空洞和相邻内存；尾 tile 可用哨兵精确定位越写 |
| 步长与转置 | 五个变体均测 `N/T/C`、非方阵、不紧凑 `lda`、正负 `incx/incy` |
| 数值与状态 | 用 CPU FP64 计算参考，按目标类型收窄；覆盖 `beta=0` 的旧输出 NaN、错误枚举和负尺寸 |
| 性能 | 对比小批长向量与大批小矩阵两档，逐条记录用例键、使用的切分、完整调用 kernel 耗时和 GPU 参考值 |

测试日志注明芯片、CANN、dtype、官方 CSV 与 baseline 版本。精度和性能合格线以任务附件为准。
