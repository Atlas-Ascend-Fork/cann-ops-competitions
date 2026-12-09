# aclsparseCgtsvInterleavedBatch 算子设计

## 需求背景

本需求来自 CANN 12 月社区任务。隐式网格更新和一维边值问题会产生大量阶数相同的三对角系统。跨系统交错存储能把同一行的系数连续读入。接口对标 cuSPARSE 的 `cusparseCgtsvInterleavedBatch_bufferSizeExt` 和 `cusparseCgtsvInterleavedBatch`。

## 需求分析

在昇腾 950PR、950DT 上用 Ascend C 求解多组复数三对角方程。每一列对应一个独立系统，元素地址为 `row * batchCount + batch`。入口从 `x` 读取右端项，返回时由同一地址提供解。三条输入对角线保持逐元素不变。公共接口接入 `cann/ops-sparse`，使用句柄绑定的 stream 异步发射。

```cpp
aclsparseStatus_t aclsparseCgtsvInterleavedBatch_bufferSizeExt(
    aclsparseHandle_t handle, int algo, int m,
    const aclsparseComplex64* dl, const aclsparseComplex64* d,
    const aclsparseComplex64* du, const aclsparseComplex64* x,
    int batchCount, size_t* bufferSizeInBytes);

aclsparseStatus_t aclsparseCgtsvInterleavedBatch(
    aclsparseHandle_t handle, int algo, int m,
    aclsparseComplex64* dl, aclsparseComplex64* d,
    aclsparseComplex64* du, aclsparseComplex64* x,
    int batchCount, void* workspace);
```

公共类型 `aclsparseComplex64` 以两个 FP32 数存储实部、虚部。编译期检查结构大小 8 字节和成员偏移 0、4。四个输入数组均含 `m * batchCount` 个元素，首行下对角、末行上对角为零。主机侧统一校验句柄、算法编号、正尺寸、指针、地址区间及算术溢出。Torch 适配层另行检查 dtype、设备、交错步长、别名和可见分配容量，直接传入张量原地址。

## 详细设计

### 数学定义与计算路径

对批次列 `b` 和行 `i`，解满足 `dl[i,b] * X[i-1,b] + d[i,b] * X[i,b] + du[i,b] * X[i+1,b] = B[i,b]`，边界行省去越界项。四个数组的 dtype 均为 complex64，shape 均为 `[m, batchCount]`。Host 以合法的 `algo` 分派下表中的三个 kernel 实现，按设备可用核数和 batch 宽度确定启动规模；各核独立完成自己承担的系统。

| algo | 前向递推 | 回代 |
| --- | --- | --- |
| 0，Thomas | 用上一行的有效主元消去当前行下对角，更新主对角与 RHS。用 Smith 复数除法按分母实、虚部幅值选择分支。 | 自末行向上用一条上对角回代，将解写回 `x`。单独诊断零主元及不适定输入。 |
| 1，部分选主元 LU | 逐系统比较当前主元与下一行下对角的幅值。选中下一行时交换两行的活动系数和 RHS，保留消元产生的第二条上对角。 | 利用主对角及两条上对角回代，覆盖相邻行实际发生交换的情况。 |
| 2，QR | 用缩放范数构造复 Givens 旋转，分别处理零分量。对两行的活动系数与 RHS 应用同一旋转，保留上三角带。 | 对旋转后的上三角带回代。 |

按连续 batch 区间分核，令相邻计算通道处理同一行的不同系统。核内沿行递推，在末行转入逆序回代。首末行分别处理，`m=1` 直接完成复数标量求解，尾批由有效元素数约束读写。复用每核的行缓冲和一组活动系统的消元暂存，避免复制整个批次的四个数组。查询和执行共用一套按算法、阶数与并发系统数计算的空间布局，逐段检查容量并对齐至 128 字节。通过内存访问与分配记录核对各算法的实际上界。

## 可维可测分析

- **功能与精度**　在 950PR 先用最小 kernel 验证双 FP32 读写、Smith 除法、条件递推与开方，再从公开接口检查原位地址、系数保护、批间隔离、主元交换、短系统、异步 stream 和异常参数。使用发布版 ATK 运行固定 200 例和独立种子的随机 800 例，分别包含 ACC-001 至 ACC-003。独立 CPU complex128 求解并复核残差。对每个实、虚分量要求混合容差 `2^-13 * (1 + |golden|)` 的通过率至少为 99%，最大有限误差还须满足 `max(1e-2, 32 * ULP(g_low))`。特殊值逐点核对有限分量、NaN 位置和 Inf 符号，奇异或无定义输入另行诊断。
- **性能**　用同一份 203 例交错输入清单、相同 algo、相同输入指纹，对照 CUDA 12.6.3 对应的 cuSPARSE。预热至少 10 次，正式采样至少 30 次，各次调用的全部求解 kernel 耗时先求和再取中位数。每例 `GPU / NPU >= 0.3`。生成输入、复位 RHS 和分配工作区放在计时区间外，单独保存 stream Event 与原始 trace。
- **内存**　在全部规模实测输入基线、包含底层分配的总峰值和额外峰值。额外峰值上限为 `max(16 MiB, 1.5 × GPU 额外峰值)`。对 `32 * m * batchCount > 500 MiB` 的用例核对总峰值比例或按工作区路线提供实际访问证据，后者上限取 112 MiB 与设备 `ACL_DEV_ATTR_L2_CACHE_SIZE` 原始字节数的较小值。
- **交付**　源码仓包含公共头和导出、Host 校验与调度、设备实现、UT/ST、Torch 适配与接口说明。验收材料按算法记录设备与软件版本、代码和用例哈希、精度及残差、性能原始样本、工作区和内存数据。950DT 兼容性按实测情况记录。

本次改动为新增算子设计文档，由 AI 辅助编写。首次提交时尚未执行算子测试。
