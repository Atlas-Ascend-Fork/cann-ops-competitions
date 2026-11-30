# 需求背景

## 需求来源

[11 月社区任务：aclblasChpr2 算子开发（A2/A3）](https://www.hiascend.com/activities/task-center/details/7a1275ee6b654459957fc27c8dde32b0?menu=tasks)。面向 Atlas A2/A3，基于 CANN 9.1.0 和 ops-blas，完成 complex64 Hermitian 压缩矩阵秩二更新，并按任务要求提交设计、自验和验收材料。

## 背景介绍

对标 cuBLAS `cublasChpr2` 接口与 Netlib BLAS 的 packed Hermitian 更新语义。ops-blas 已声明 `aclblasChpr2`，且 [PR #1038](https://gitcode.com/cann/ops-blas/pull/1038) 已合入 arch22 实现和测试；本方案在该基线上核对任务要求，处理已发现的参数校验和 alpha 所在内存位置等差异，不新增平行 API。启动错误的传播已由 [PR #1333](https://gitcode.com/cann/ops-blas/pull/1333) 处理。

设计对应的上游基线为 `cann/ops-blas` master `dac88a5db29e0c5d5ee1271ccb0c05fb52fa083c`。该基线不是最终验收版本；实现和验证结论以之后实际提交的代码及证据为准。

同期 [!1347](https://gitcode.com/cann/ops-blas/pull/1347)、[!1349](https://gitcode.com/cann/ops-blas/pull/1349) 等在审修改涉及校验或标量路径。本设计沿用 !1038 的分核和计算，不主张首创这些机制。已在[本题讨论帖](https://gitcode.com/cann/ops-blas/discussions/87#discussion-comment-f13a803913dd40128bcbd6f1dcf751c1) 请社区确认增量工作的验收范围。代码合入前应与实际主干及仍在审的改动对齐。

# 需求分析

## 需求描述

在 handle 绑定的 stream 上执行原地更新：

```text
A := A + alpha * x * yᴴ + conj(alpha) * y * xᴴ
```

其中 `x`、`y`、`AP` 和 `alpha` 为 complex64；`AP` 按列压缩保存 `n × n` Hermitian 矩阵的上三角或下三角，长度为 `n(n+1)/2`。每个复数包含实部、虚部各一个 float32。仅更新选定三角，活动更新后的对角虚部为 0。

## 需求拆解

1. 复用 `include/cann_ops_blas.h` 中已声明的 `aclblasChpr2` 接口，支持 Upper/Lower、正负非零步长和 Host/Device alpha。
2. 按任务书的次序校验参数、处理 `n=0` 和 `alpha=0`，并保持 handle stream 的执行顺序。
3. 基于现有 arch22 AIV 算子和 packed 访问策略完成修改，原地更新 AP，避免多核写入重叠元素。
4. 按任务书对照 Netlib `cblas_chpr2` 自验；910B3 的正式性能数据使用 `msprof op` 的 kernel Task Duration，与所附 GPU kernel 标杆逐例对比。

# 详细设计

## 算子分析

### 数学公式

对于被存储的元素，`A(i,j) += alpha*x(i)*conj(y(j)) + conj(alpha)*y(i)*conj(x(j))`。在执行有效更新时，对角元素按 Hermitian 语义忽略原虚部，并将输出虚部置零。`alpha=0` 为 no-op，AP 保持不变，包括对角虚部；`n=0` 也不访问向量或 AP。

以 0 为起点，压缩数组索引如下：

| 存储三角 | 有效坐标 | AP 下标 |
| --- | --- | --- |
| Upper | `0 ≤ i ≤ j < n` | `i + j*(j+1)/2` |
| Lower | `0 ≤ j ≤ i < n` | `i + j*(2*n-j-1)/2` |

`inc > 0` 时逻辑元素 `k` 的物理下标为 `k*inc`；`inc < 0` 时为 `(n-1-k)*abs(inc)`。索引和长度计算使用足够宽的整数，调用方提供的向量存储至少为 `1+(n-1)*abs(inc)` 个元素；调用方须保证 AP 写区域不与 x/y 读区域重叠。

### 接口和数据类型

```cpp
aclblasStatus_t aclblasChpr2(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n,
    const aclblasComplex* alpha, const aclblasComplex* x, int incx,
    const aclblasComplex* y, int incy, aclblasComplex* AP);
```

`uplo` 为 `ACLBLAS_UPPER` 或 `ACLBLAS_LOWER`；`n ≥ 0`；`incx`、`incy` 非零且不是 `INT_MIN`；不使用前导维度，不涉及广播或任意 view 的 stride。

## 算子实现

### 实现方案

#### Host 侧设计

- 参数校验顺序按任务书：`handle` 判空 → `n < 0` → `alpha` 判空 → `uplo` 校验 → `incx/incy` 校验 → `n=0` 返回 → `x/y/AP` 判空 → alpha 零值的快速返回。空 handle 返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`，非法 `uplo` 返回 `ACLBLAS_STATUS_INVALID_ENUM`，其他非法参数返回 `ACLBLAS_STATUS_INVALID_VALUE`。
- `n=0` 仍验证结构参数，但无需访问 `x/y/AP`。对于 `n>0`，即使 alpha 为零也先校验三个数据指针。
- 通过仓内 `CheckPtrLocation`（底层查询指针属性）识别 alpha 的 Host/Device 位置；查询失败向调用方返回错误。Host 标量按值传递，Host 零标量在校验后直接返回；Device 标量交由 kernel 在绑定 stream 上读取并判零，避免在 Host 解引用 Device 地址及破坏 stream 顺序。
- 沿用架构可用 AIV 核数与 `n` 的较小值作为有效核数，将矩阵大小、三角模式、步长、标量信息等传入 kernel。沿用启动错误检查；下发成功不表示异步计算已完成，调用方在读回之前须同步 stream。

#### Kernel 侧设计

1. 延续上游 arch22 的 AIV 列分配方案：按核数轮转分列，并在相邻轮交替方向，以缓解列长度渐变产生的负载差；每个 packed 元素只由所属列的一个逻辑工作单元负责。
2. 按行分块处理，每块至多 1024 个复数元素。对每列求出与当前行块相交的部分，再根据上、下三角公式得到连续 AP 地址，搬入、向量计算并写回。基线中每核静态 UB 缓冲区约 86.75 KiB；只要 x/y 任一步长非 1，再分配 32 KiB 窗口，总计约 118.75 KiB。这是代码中的分配量，不含运行时其他占用；是否满足设备资源约束需以编译和真机验证。
3. `inc=1` 的 x/y 数据可连续搬运；非单位步长按逻辑到物理索引映射，在覆盖范围合适时读取连续窗口后抽取，否则使用逐元素回退。负步长由物理反向映射处理；大步长回退的性能需在目标设备上实测。
4. 复数向量以实部、虚部交错的 float32 存储，在 UB 中组织所需数据，计算两项贡献并累加；对角元素单独写实部并清零虚部。实现须保持 Inf/NaN 和零分量的参考语义，使用专门用例验证，不以有限数正确性替代特殊值验证。
5. 当 alpha 位于 Device 时，kernel 先按 stream 次序读取 alpha；零值时不读取 x/y/AP。对其他情况，每核读取所需行块和列元素，写回对应 AP 片段。实际内存边界及相邻列小块写入的正确性需用设备测试验证。

### 支持硬件

| 产品 | 支持范围 |
| --- | --- |
| Atlas A2 / A3 系列 | arch22 路径；自验环境满足任务书要求的其中一种款型 |
| Atlas 800T A2 (910B3) | 任务书指定的正式性能测试设备 |

### 算子约束限制

- AP 原地写回；不支持 AP 与 x/y 有重叠的读写区域。
- 实际 Device alpha 的生命周期需覆盖 stream 上的计算；运行时不承担调用方提前释放缓冲区的行为。
- 若输入规模和步长导致最小数据跨度的字节数无法由 `size_t` 表示，Host 侧会拒绝 Device alpha 调用，即使 Device 中 alpha 的值为零；Host 零标量在该检查前返回成功。此边界差异有待结合接口契约与评审确认。
- 不支持广播；x/y 跨度通过 inc 指定，AP 为连续 packed 布局。
- `n=0`、alpha 为零以及对角虚部的处理分别遵循上述规则。输入含 Inf/NaN 时的结果以任务书和参考实现的可验证语义为准。

# 可维可测分析

## 精度标准/性能标准

| 验收标准 | 内容 | 标准来源 |
| --- | --- | --- |
| 精度 | Netlib `cblas_chpr2` 的 complex64 输出为 golden；实部、虚部分别按 FLOAT32 判定，`rtol=atol=2^-13`、`matched_ratio ≥ 0.99`，最大绝对误差按任务书中 `1e-2 or 32*ULP` 的标准判定。 | 任务书 §3.2、opbase 精度标准 |
| 性能 | 在 910B3 通过 `msprof op` 取 kernel Task Duration；warmup 5 次后取不少于 10 次有效样本平均，逐例满足 NPU 时间 ≤ `1.25 × gpu_ms`。 | 任务书 §3.3、`gpu_baseline.csv` |
| 内存 | 任务书不要求独立内存验收；测试仍检查输出边界和必要的缓冲区安全。 | 任务书 §3.4 |

### 验证设计

- 覆盖 Upper/Lower、0/1/奇数/非对齐/大矩阵、正负及大步长、Host/Device alpha、零值、非法枚举和空指针。对 `n=0` 与非法结构参数叠加、零 alpha 与空指针叠加单独验证状态码与先后次序。
- 检查非零对角输入虚部、零 alpha 的 AP 不变性、向量边界及特殊值；Device alpha 使用同一 stream 上的前置写入验证执行顺序。
- 按任务书准备精度全量 1000 条、性能子集 200 条及可复现数据包；保留用例、输入、golden、日志、环境和代码版本。正式性能数据只比较 kernel 对 kernel；事件计时仅作回归参考。
- 截至提交设计时，本地对上游和修改后的 Host 源码使用同一组 ACL/launch 替身运行了全部 1000 行官方精度 CSV 的返回码检查。上游在 TC_ED_205、206、207、208 和 222 上与期望不符，本地修改后 1000 行返回码一致。替身不执行设备算术。CANN 9.1.0 目标编译、NPU 精度、stream 执行顺序与 910B3 上的逐例性能尚待实测。

## 兼容性分析

继续使用现有公开签名和 handle stream，不新增接口或改变 packed 布局。当前基线与任务书对 `n=0` 结构参数检查、非法 `uplo` 的返回值以及 Device alpha 的处理存在需要核对的差异；修复会改变这些场景的可观察行为，合入前应结合 ops-blas 现有 API 约定、上游评审及对应测试确认。

## 参考资料

- [任务详情](https://www.hiascend.com/activities/task-center/details/7a1275ee6b654459957fc27c8dde32b0?menu=tasks)
- [社区任务流程及注意事项](https://gitcode.com/org/cann/discussions/39)
- [官方设计模板](https://gitcode.com/cann/cann-ops-competitions/blob/master/04_tasks/01_community-task-2026/resources/design_template.md)
- [Netlib CHPR2](https://www.netlib.org/blas/chpr2.f)
- [ops-blas](https://gitcode.com/cann/ops-blas)
- [混合容差精度标准（任务书指定版本）](https://gitcode.com/cann/opbase/blob/28a1ce52ae856353589841226a0002af73314a6b/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)
