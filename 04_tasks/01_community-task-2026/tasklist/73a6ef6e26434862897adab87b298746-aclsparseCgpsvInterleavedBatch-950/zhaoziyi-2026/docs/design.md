# 需求背景

## 需求来源

`aclsparseCgpsvInterleavedBatch` 批量求解 complex64 五对角线性系统 `A·X=B`。输入采用物理行交错布局，解写回原 RHS。GPU 对照使用 CUDA Toolkit 12.6.3 的 `cusparseCgpsvInterleavedBatch`。 [任务页](https://www.hiascend.com/activities/task-center/details/73a6ef6e26434862897adab87b298746) [cuSPARSE](https://docs.nvidia.com/cuda/archive/12.6.3/cusparse/index.html#cusparse-t-gpsvinterleavedbatch)

## 背景介绍

ops-sparse 已有 FP32 五对角交错求解器；复数入口复用公共 handle、绑定流、编译和仓内测试机制。复数旋转和布局计算由本算子的私有头实现。 [ops-sparse](https://gitcode.com/cann/ops-sparse)

# 需求分析

| 要求 | 接口或验证依据 |
| --- | --- |
| complex64、五条系数带及原位 RHS | 公共 ABI 为两个 FP32。读写位置按 `row*batchCount+batch`，系数和保护区逐元素核对。 |
| 一种 QR 算法 | `algo=0` 使用复数 Givens QR，非法枚举在下发前返回错误。 |
| 工作区及流 | 查询和执行共用计算布局，并校验 128 字节对齐。设备调度使用 handle 绑定流。 |
| 设备自验证 | 独立 CPU complex128 Golden，ATK 固定 200 与随机 800，GPU/NPU 同输入 203 例性能及内存峰值。 |

# 详细设计

## 公共接口

```c
aclsparseStatus_t aclsparseCgpsvInterleavedBatch_bufferSizeExt(
    aclsparseHandle_t handle, int algo, int m,
    const aclsparseComplex64* ds, const aclsparseComplex64* dl,
    const aclsparseComplex64* d, const aclsparseComplex64* du,
    const aclsparseComplex64* dw, const aclsparseComplex64* x,
    int batchCount, size_t* pBufferSizeInBytes);

aclsparseStatus_t aclsparseCgpsvInterleavedBatch(
    aclsparseHandle_t handle, int algo, int m,
    aclsparseComplex64* ds, aclsparseComplex64* dl,
    aclsparseComplex64* d, aclsparseComplex64* du,
    aclsparseComplex64* dw, aclsparseComplex64* x,
    int batchCount, void* pBuffer);
```

`aclsparseComplex64` 在 `cann_ops_sparse.h` 定义，大小 8 字节，`real`、`imag` 字段偏移为 0、4。公共 C ABI 使用真实头文件和动态符号测试核对。求解签名保留对标的可写指针类型，内核只读取五条带并写回 `x`。

令 `B=batchCount`、`N=m*B`，全部缓冲各包含 `N` 个元素。列差 `-2,-1,0,1,2` 分别对应 `ds,dl,d,du,dw`。越过有效列范围的系数为结构零。如 `m>=2`，`ds` 最前两行及 `dw` 最后两行置零，小阶情形按实际范围截断。

查询核对句柄、算法、正尺寸及 host 输出指针，设备输入地址可为空。求解核对非空地址、自然对齐、工作区对齐、区间溢出和不允许的重叠。shape、dtype、设备和可用容量由有元数据的适配层核对。求解在绑定流异步下发，调用方在流执行完成前保持缓冲有效。

## 复数带状 QR

第 `k` 列保留当前主行及后两行。按顺序旋转主行与下一行、主行与下第二行，逐次消去第 `k` 列中存在的两个下带元素。旋转同时更新 RHS，贡献的最远非零列为 `k+4`。主行定型后落盘到 R 的对角和四条上带，活动窗口向下一行推进。倒序回代仅读取同一系统已写入的有效 R 槽位。

复数 Givens 使用 `[c,s;-conj(s),c]` 作用于两行。行按二进制尺度归一化。常见区间使用受限平方模倒数，极端量级用分量最大模做独立相位归一化。Smith 除法在分母分量达到 `2^124` 时减小四位指数再构造分母，保证倒数落在 FP32 正规范围，最后恢复尺度。小量级通过二进制扩展保留次正规范围。精确零主元将该批次 RHS 置为双分量 quiet NaN。普通稳定输入按原混合容差裁决。

## 工作区与分核

令 `T=min(B,max(1,floor(32 MiB/(8*m*5))))`、`S=align_up(8*m*T,128)`。`m>1` 查询 `5*S` 字节，第 `j` 段存放 R 的列差 `j=0..4`，工作列地址为 `j*S+8*(row*T+w)`。`m=1` 查询 0，直接完成一次复除。对单系统工作列超过预算的规模保留一列实际所需容量。

普通路径每个线程依次处理 `w+n*G*L<B` 的系统，`w=blockIdx.x*L+threadIdx.x`。当 `T<B` 时限制线程宽度及 AIV 块数，使活动工作列数不超过 `T`，前一系统回代完毕再复用工作列。对 `m>=8`、`B<=64` 且 `T=B` 的小批长系统，八线程小组协作做旋转。每块安排一组，偶数 `B>32` 时安排两组。五个带槽和一个 RHS 槽通过 shuffle 共享旋转参数，前扫结束后在块内同步并按系统逆序回代。

源码实现和工作区布局分别由 `sparse/gpsv_interleaved_batch/arch35/` 下的私有数值与布局头维护。

# 可维可测分析

ATK 的 CPU Golden 使用实际传入的 complex64 系数和 RHS，升精度至 complex128，独立做七槽逻辑带的 Givens QR。实部和虚部分别以 `atol=rtol=2^-13` 比较，逐点满足 `abs(actual-golden)<=atol+rtol*abs(golden)` 的比例各不低于 0.99。各分量最大有限绝对误差不超过 `max(1e-2,32*ULP(g_low))`，ULP 锚点和端点取法按任务书 §3.2。逐 RHS 残差、后向误差及非有限类别用于诊断。

固定 200、随机 800 各含三个 ACC 代表场景及特殊值。记录输入哈希、算法及保护区结果。最小核单测 10 组输入，核验双 FP32 字节读写、复除和 QR 所用开方。小阶零首对角 QR 功能用例与近奇异诊断分别留档。

GPU/NPU 使用同一清单的 203 例、`algo=0` 和实际输入指纹。每例不少于 10 次预热、30 次正式采样。逐调用汇总求解 Kernel 耗时再取中位数，逐例要求 `GPU/NPU>=0.3`。Event 为参考。

I/O 物理存储为 `48*m*B` 字节，RHS 原位缓冲计一次。内存按任务书总峰值路线，NPU 驱动 HBM 包含 APP、RUNTIME、TSDRV 同时点数据，结合 HAL 分配生命周期复核。GPU 使用已校准的进程本地显存事件。门槛为 `extra_NPU<=max(16 MiB,1.5*extra_GPU)`，物理 I/O 超 500 MiB 时再检验总峰值比不超过 1.5。

实测源码提交为 `cf28aa8fd903145caa0b10cb84814723f3f51be6`，源码树为 `1bf94952a65f4a37940ee62b762beef4f1644e14`。同一实现库的昇腾 950PR 记录包括 58 项仓内测试、ATK 1000 个用例、203 个配对性能用例和 204 个内存窗口。大规模内存专项的总峰值比为 0.9277312992。近奇异 QR 输入的普通混合容差偏差保留在专项诊断。
