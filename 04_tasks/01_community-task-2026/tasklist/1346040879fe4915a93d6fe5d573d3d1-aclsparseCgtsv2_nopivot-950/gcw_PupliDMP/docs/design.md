# 需求背景（required）

## 需求来源

CANN 训练营创智学院本题要求在 Ascend 950 上以 Ascend C 实现单精度复数三对角方程组的无选主元求解，对齐 cuSPARSE 的 `cusparseCgtsv2_nopivot` 接口语义。[任务详情](https://www.hiascend.com/activities/task-center/details/1346040879fe4915a93d6fe5d573d3d1)

## 背景介绍

三对角线性方程组在科学计算、偏微分方程离散和信号处理中广泛出现。利用下、主、上三条对角线紧凑存储系数矩阵，可在同一组系数下批量求解多个右端项，每个右端项的数据访问量与矩阵阶数成线性关系。

# 需求分析（required）

## 需求描述

针对同一组三对角复数系数和一个或多个右端项，提供 128 字节对齐的工作区大小查询入口与异步原地求解入口，输入与输出数据类型均为 `complex64`。

## 需求拆解

1. **接口与 ABI 对齐**：提供公共 `aclsparseComplex64` 类型定义及 C 接口，保证三条对角线只读，原地求解仅覆写各列 `B` 的前 `m` 个有效行，严格保留 `ldb > m` 的列尾填充字节。
2. 支持一个或多个右端项。调用方先查询所需工作区大小，再按接口约定分配和传入缓冲区。
3. **全面验收覆盖**：分别完成普通有限输入三方精度与残差验证、特殊值（NaN/Inf/零主元）与边界契约验证、203 组性能逐例达标验证及内存上界核算。

# 详细设计（required）

## 算子分析

### 数学公式

求解三对角线性系统 `A X = B₀`。对任意右端项列 `j ∈ [0, nrhs - 1]`，第 `i ∈ [0, m - 1]` 行满足：

```text
dl[i] * x[i - 1, j] + d[i] * x[i, j] + du[i] * x[i + 1, j] = B0[i, j]
```

其中首行（`i = 0`）不含下对角邻项且要求 `dl[0] = 0`，末行（`i = m - 1`）不含上对角邻项且要求 `du[m - 1] = 0`。

### 支持数据类型

公共 ABI 使用 `aclsparseComplex64`，由两个相邻 `float` 构成，总计 8 字节，实部与虚部偏移分别为 0 字节和 4 字节，与 PyTorch `complex64` 内存布局一致：

```c
typedef struct {
    float real;
    float imag;
} aclsparseComplex64;
```

### 接口原型与参数约束

```c
aclsparseStatus_t aclsparseCgtsv2_nopivot_bufferSizeExt(
    aclsparseHandle_t handle, int m, int nrhs,
    const aclsparseComplex64* dl, const aclsparseComplex64* d,
    const aclsparseComplex64* du, const aclsparseComplex64* B,
    int ldb, size_t* bufferSizeInBytes);

aclsparseStatus_t aclsparseCgtsv2_nopivot(
    aclsparseHandle_t handle, int m, int nrhs,
    const aclsparseComplex64* dl, const aclsparseComplex64* d,
    const aclsparseComplex64* du, aclsparseComplex64* B,
    int ldb, void* pBuffer);
```

| 接口参数 | 布局与约束 |
| --- | --- |
| `dl, d, du` | 三个只读的连续 `aclsparseComplex64[m]` 设备缓冲区，要求 `dl[0] = 0`、`du[m - 1] = 0` |
| `B` | 列主序可写设备缓冲区，元素地址为 `B[j * ldb + i]`；求解后每列前 `m` 个元素存放 `X`，其余填充保持原字节 |
| `m, nrhs, ldb` | 动态整数，`m >= 3`、`nrhs >= 1`、`ldb >= m`；物理容量至少为 `ldb * nrhs` 个复数 |
| `handle, pBuffer` | 使用 `handle` 绑定的设备与 stream；`pBuffer` 按查询值分配且地址 128 字节对齐；所有输入/输出/工作区互不重叠 |

| 返回状态码 | 触发场景 |
| --- | --- |
| `ACL_SPARSE_STATUS_SUCCESS` | 参数校验通过且查询/异步入队成功 |
| `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` | `handle` 为空指针 |
| `ACL_SPARSE_STATUS_INVALID_VALUE` | 维度非法、字节跨度溢出、空指针、设备归属不匹配、工作区未 128 字节对齐、缓冲区重叠或可查容量不足 |
| `ACL_SPARSE_STATUS_INTERNAL_ERROR` | 运行时获取设备上下文或核函数入队失败 |

## 接口调用与结果

调用方在目标设备上查询工作区大小，按查询结果分配符合对齐要求的缓冲区，再调用求解接口。求解在 handle 绑定的 stream 上异步执行。需要读取结果或复用缓冲区时，调用方应等待本次求解完成。

三个系数数组保持只读。对于每一列，只有 B 的前 `m` 个元素保存解；当 `ldb > m` 时，列尾填充保持原值。

## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Ascend 950（arch35，已在 Ascend950PR_9579 真机验证） | √ |

## 算子约束限制

- 本接口为无选主元三对角求解，适用于主元数值稳定的三对角系统（如严格对角占优矩阵）；奇异、病态或含非有限值的系统分别通过专项契约与特殊值套件检验。
- 调用者须确保 `dl / d / du / B / pBuffer` 均位于 `handle` 对应设备上且互不重叠、`B` 为列主序存储、`pBuffer` 按查询结果分配且 128 字节对齐、且所有缓冲区生命周期覆盖异步 stream 执行结束。

# 可维可测分析

## 精度标准/性能标准

| 检查项 | 方法与通过条件 |
| --- | --- |
| 普通精度 | 相同 `complex64` 输入送入 NPU、类型化 cuSPARSE GPU 基线与独立 `complex128` CPU 参考；实部、虚部分别按 `atol = rtol = 2^-13` 校验，匹配率 ≥ 0.99，最大有限绝对误差 ≤ `max(1e-2, 32 * ULP(g_low))` |
| 特殊值与边界 | 逐元素对齐 GPU 与 NPU 的 NaN 掩码、Inf 位置与符号，同时核对有限分量；覆盖端点异常、最小合法尺寸、非 2 的幂、padding、零主元、错误 dtype、工作区容量不足与未对齐等契约 |
| 残差与确定性 | 对每列以 `complex128` 核算绝对残差与归一化后向误差；重复求解前恢复 `B₀`，逐字节核对只读系数与列尾填充不变性 |
| 性能标准 | 使用任务包 203 组相同输入，每端每例 ≥ 30 次正式调用，每次累加当次求解全部设备 kernel 耗时后取中位数，逐例满足 `GPU / NPU >= 0.3`（Event 耗时另行采集记录） |
| 回归覆盖 | 基于官方 ATK 26.9.24 执行固定 200 例与随机 800 例验证；普通用例覆盖 `cpu_gpu`、`cpu_npu` 与 `gpu_npu` 三路，特殊值用例覆盖 `gpu_npu` 路由 |

### 真机自验记录

在 `Ascend950PR_9579` 与 `RTX 4090` 上对相同输入完成双端真机自验（固定 200 例 = 普通 168 + 特殊值 32；随机 800 例 = 普通 768 + 特殊值 32）：

| 验证项 | 实测结论 |
| --- | --- |
| 精度（官方 ATK 26.9.24） | 普通用例 936/936 通过 `cpu_gpu`、`cpu_npu` 与 `gpu_npu` 三方比对；特殊值用例 64/64 通过双节点 `gpu_npu` 分类比对；官方双节点报告固定 **200/200**、随机 **800/800** 全部通过 |
| 契约与单测 | C 接口 ABI、只读与 padding 不变性、参数/对齐/重叠边界及并发 stream 专项在真机全部通过 |
| 性能 | 任务包 203 组相同输入每端每例 30 次正式调用，**203/203** 例逐例满足 `GPU / NPU >= 0.3` 门槛 |
| 内存 | 采用 L2 容量路线，**203/203** 例通过任务评估器内存校验，验收域内固有内存预算上界严格低于实测板卡 L2 容量 |

## 兼容性分析

新增的 `aclsparseCgtsv2_nopivot_bufferSizeExt` 与 `aclsparseCgtsv2_nopivot` 沿用既有 `handle` 和 `stream` 生命周期管理，不改变已有 FP32 接口签名与行为。

设计评审聚焦公开接口契约、参数约束、内存路线与验收方法；完整算子源码、原始测量数据与正式自验报告按任务书要求通过私仓与任务中心交付。[竞赛仓提交规范](https://gitcode.com/cann/cann-ops-competitions/blob/master/04_tasks/01_community-task-2026/README.md)
