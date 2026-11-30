# Atlas A2/A3 gemvBatched 五接口设计

## 需求背景

[社区任务](https://www.hiascend.com/activities/task-center/details/d82eff6522c34a1a89710f93bb8926b7) · [任务书及附件](https://www.hiascend.com/p/resource/202611/bb2f8dd22ceb4ff18fe7f38694cce557.zip)

每批矩阵与向量可以分别分配在设备内存中，批之间的地址不要求连续。三个 Device 指针数组是此接口与固定批间跨度实现的主要区别。 实现目录为 `blas/gemv_batched/arch22/`，测试接入 `test/gemv_batched/arch22/`。复用 ops-blas 的公开声明、返回值和 handle 绑定的 stream。

## 需求分析

五个入口共用 `y[b] = alpha * op(A[b]) * x[b] + beta * y[b]`。A 按列主序存储为 m×n、lda≥max(1,m)，实数 C 等同 T。N 时输入长 n、输出长 m；T/C 时输入长 m、输出长 n。Aarray、xarray、yarray 决定批地址，incx、incy 决定向量内部非零步长。alpha 和 beta 是 FP32 Host 标量。

| 入口前缀（后接 gemvBatched） | A 与 x | 累加及标量 | y |
| --- | --- | --- | --- |
| aclblasS | FP32 | FP32 | FP32 |
| aclblasHSH / aclblasHSS | FP16 | FP32 | FP16 / FP32 |
| aclblasTST / aclblasTSS | BF16 | FP32 | BF16 / FP32 |

## 详细设计

### Host 校验与短路

校验 handle、trans、m/n、lda、incx/incy、batchCount 和标量指针。枚举错误返回 INVALID_ENUM，非法维数或步长返回 INVALID_VALUE，空句柄使用 HANDLE_IS_NULLPTR。合法的空批或零维度成功返回，数据指针允许为空。工作非空时校验数据入口；alpha=0 仅缩放 y，beta=0 直接覆盖 y，避免被无贡献的 NaN 污染。非空操作在已绑定的 stream 上异步下发。

### 批地址与归约顺序

Host 只验证三个数组的顶层设备指针。kernel 依据批号 b 从各数组加载 Aarray[b]、xarray[b]、yarray[b]，再计算局部行列地址；不把设备指针表拷回 Host，也不根据相邻指针推断地址。各批 y 的写入区域由调用方保证互不重叠。构造独立分配、打乱指针表的测试，使错误的等距寻址在第二批即可被识别。 对负步长向量，从批内逻辑偏移 (1−len)·inc 起步。保持 `A[r+c*lda]` 的物理列主序，转置只改变归约方向。所有输出分片有唯一写入者，batchCount 和尾段在每次写回前界定。

N 路径令一块负责一段输出行，沿列分段取 x 标量，连续搬 A 的一段行，在 FP32 累加器内更新多行。T/C 路径令一块负责多列，沿连续的输入行计算点积并归约。FP16 和 BF16 在进入累加前按真实位模式转换；缩放与加旧 y 在 FP32 中完成，低精度输出只在最后写回时舍入一次。小矩阵将若干批归给同一核，摊薄单次下发和读取指针表的成本。大矩阵让不同核心分别负责一个批的多段输出；核内缓存当前批的三个基址，在 tile 循环中复用。

## 可维可测分析

每个变体验证 1,000 条精度用例、200 条性能用例，全族分别为 5,000 和 1,000 条。按附件冻结输入，逐批以 Netlib 3.10.0 sgemv 语义生成参考，记录附件 FP64 累加再收窄与直接 CBLAS FP32 结果的差异。按实际输出类型选择 rtol=atol（FP32 为 2^-13、FP16 为 2^-10、BF16 为 2^-7），匹配率至少 99%，同时满足任务书最大绝对误差上限。回归集覆盖 N/T/C、lda 填充、正负增量、空批、Inf/NaN、alpha=0、beta=0 和无效参数。性能基线按变体、全部寻址参数、标量和批数匹配；转置行须检查 lda 的新版口径，无法匹配的旧基线单列重采。

在 Atlas 800T A2（910B3）、CANN 9.1.0 上以同一个 case 的输入和标量分别做数值核对、事件计时与设备采集。每次采样从相同的初值开始，原地输出在计时区外复位。正式采集使用 `msprof op` 的 kernel replay，预热 5 次，随后取 10 次成功调用的设备时间算术平均；若一次调用下发多核，按调用汇总。由 `gpu_ms × 1000 / NPU平均微秒数` 逐例判定，门槛为 0.8。辅助采集以同一 stream 的 aclrtEvent 给出 GTest 的 `[PERF] ... avg_us=...`。失败样本记录返回值并单列原因。

报告保留 case_name、种子、参数、基线单位、设备型号、软件版本、提交号、十次采样和真实终端截图，使验收人能按同一 CSV 行复跑。
