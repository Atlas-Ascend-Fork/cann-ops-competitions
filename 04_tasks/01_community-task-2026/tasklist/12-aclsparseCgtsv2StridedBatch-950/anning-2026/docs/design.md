# aclsparseCgtsv2StridedBatch 算子设计

## 需求背景（required）

在昇腾 950PR 和 950DT 上使用 Ascend C 实现固定跨距的 complex64 批量三对角求解，对标 cuSPARSE 的 `cusparseCgtsv2StridedBatch_bufferSizeExt` 和 `cusparseCgtsv2StridedBatch`。算子通过 `ops-sparse` 的公共 C 接口交付。

## 需求分析（required）

每批独立求解三对角系统 `A_i X_i = B_i`。批次起点为 `i * batchStride`，步长以 complex64 元素计。要求 `m >= 3`、`batchCount > 0`、`batchStride >= m`。每批 `dl[0]` 和 `du[m-1]` 为零。三个系数数组只读，`x` 原位覆盖有效解，保留填充区与缓冲尾部。

求解采用无主元交换算法，适用于有限、非奇异、数值稳定的系统。奇异、非有限和对微小误差敏感的输入按专项记录。在混合批次中独立核对有明确定义的系统。

## 详细设计（required）

### 接口、校验与下发

```cpp
typedef struct aclsparseComplex64 {
    float real;
    float imag;
} aclsparseComplex64;

aclsparseStatus_t aclsparseCgtsv2StridedBatch_bufferSizeExt(
    aclsparseHandle_t handle, int m, const aclsparseComplex64* dl,
    const aclsparseComplex64* d, const aclsparseComplex64* du,
    const aclsparseComplex64* x, int batchCount, int batchStride,
    size_t* bufferSizeInBytes);

aclsparseStatus_t aclsparseCgtsv2StridedBatch(
    aclsparseHandle_t handle, int m, const aclsparseComplex64* dl,
    const aclsparseComplex64* d, const aclsparseComplex64* du,
    aclsparseComplex64* x, int batchCount, int batchStride, void* workspace);
```

公共头校验复数布局为 8 字节，实部和虚部偏移分别为 0 和 4。Host 校验 handle、维度、空指针、可写区域的别名和工作区的 128 字节对齐，检查 `((batchCount - 1) * batchStride + m) * 8` 及地址区间的整数溢出。调用方分配查询返回的容量。裸指针无法核实分配容量或 dtype，由 Torch 适配层核验张量容量、dtype 和设备。

复用 `ops-sparse` 句柄和绑定流，在调用方流上异步下发。启动错误由 API 返回，异步错误由流同步获取。源码放在 `sparse/cgtsv2_strided_batch/`，测试放在 `test/cgtsv2_strided_batch/`。

### 并行消元与工作区

按向量核分配独立系统。片上路径通过分段 DMA 将每批有效系数和 RHS 搬到 UB，使用四个分平面保存下对角、主对角、上对角、右端项。每层循环消元保留间隔翻倍的行，从邻居消去对应系数。保留待回代的方程，到达顶层后求解并逐层回代。每层同步把读写分开。末批和非整齐形状以实际长度搬运和写回。

对满足可验证强对角占优条件的密集短批，可截断高层的微小耦合。以规范化后的非对角行和 `q <= 0.2` 和规范化 RHS 上界 2 为条件，一层消元后行和上界为 `q² / (1 - q²)`。三层后忽略剩余耦合引入的绝对误差上界小于 `8e-6`（未计有限精度舍入）。其余输入走完整循环消元。

UB 容量不足的长系统使用无主元 Thomas 前向消元和回代。每个并发槽保存 `8 * (m - 1)` 字节的修正上对角线，前向 RHS 复用 `x`。并发槽数受批数、核并行度和工作区预算约束并在批间复用。片上路径按 ABI 预留最小对齐空间，方程临时量驻留 UB。执行路径与工作区查询共用形状规则。

## 可维可测分析

- **精度**。在 950PR 用官方 ATK 执行固定 200 例和现场生成的随机 800 例，均覆盖 ACC-001 至 ACC-003。使用独立 CPU complex128 求解与残差检查。实部和虚部分别按 `atol = rtol = 2^-13`、匹配率至少 0.99 和最大有限绝对误差门槛判定，另验系数只读、原位写回、填充区、NaN/Inf 分类与重复调用。
- **性能**。对应冻结的 203 例逐项核对输入指纹。预热至少 10 次，至少采集 30 次，按调用汇总设备求解 Kernel 后取中位数。逐例要求 GPU Kernel / NPU Kernel ≥ 0.3。Event 用于补充记录，RHS 复位、传输和分配位于计时范围外。
- **内存**。记录 HBM 输入就绪基线、总峰值和额外峰值，应用 `max(16 MiB, 1.5 × GPU 额外峰值)` 门槛。超过 500 MiB 的规模补充工作区查询、设备 L2 查询和片上存储的使用证据，按任务书选定路线校验。
- **功能**。覆盖最小尺寸、非幂次、非对齐步长、长系统、异步流、错误尺寸和溢出、空指针、指针重叠、工作区不足或不对齐、设备或类型错误及资源申请失败。在 950DT 验证兼容性。
