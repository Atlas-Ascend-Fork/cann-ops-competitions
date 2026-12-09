# 需求背景（required）

## 需求来源

2026 年 12 月昇腾社区任务「aclsparseCgpsvInterleavedBatch 算子开发（950）」。目标代码仓为 `cann/ops-sparse`。接口、交错布局和 QR 算法语义参照 CUDA Toolkit 12.6.3 的 cuSPARSE 五对角批求解，验收以本任务书及配套套件为准。 [目标代码仓](https://gitcode.com/cann/ops-sparse) · [cuSPARSE 接口文档](https://docs.nvidia.com/cuda/archive/12.6.3/cusparse/index.html#batched-pentadiagonal-solve)

## 背景介绍

高阶差分和窄带离散会产生多组相互独立的五对角线性系统。交错布局使同一方程位置的相邻批次连续存放，适合 SIMT 线程沿批次并行访问。带状 QR 将消元和回代限制在固定带宽内。

# 需求分析（required）

## 需求描述

在 Ascend 950 上增加工作区查询接口 `aclsparseCgpsvInterleavedBatch_bufferSizeExt` 和求解接口 `aclsparseCgpsvInterleavedBatch`。每组系统使用一个 complex64 右端项，固定 `algo=0`（QR）。五个系数数组逐位保持不变，求解结果覆盖原 RHS 设备地址。查询在主机侧返回工作区字节数，求解提交到 handle 绑定的 stream。

## 需求拆解

| 范围 | 设计要求 |
| --- | --- |
| 公共接口 | 两个公开 C 符号，从公共头文件取得声明。沿用现有 handle、stream 和状态码。 |
| 输入与输出 | 五条复数对角线和一个 RHS，统一为 `[m, batchCount]` 交错存储。支持 `m>=1`、`batchCount>=1`，检查地址运算和工作区计算溢出。 |
| 资源与并发 | 调用方提供满足查询大小的工作区，按 128 字节对齐。求解使用与 handle、数据及工作区一致的设备。多 stream 使用独立工作区及 RHS。 |
| 验证 | 支持 950PR 和 950DT。正式功能、精度、性能及内存验收均在 950PR 执行，并验证 950DT 的构建与运行兼容性。 |

# 详细设计（required）

## 算子分析

### 数学公式

每个批次 `b` 求解 `A(b)x(b)=rhs(b)`。对角数组 `ds, dl, d, du, dw` 分别对应 `A[i,i-2]`、`A[i,i-1]`、`A[i,i]`、`A[i,i+1]`、`A[i,i+2]`。当 `i+offset` 越过矩阵范围时，该位置为结构零，调用方提供零值，Kernel 按边界生成结构零。

设待旋转列的上、下元素为 `a` 和 `f`。若 `f=0`，省去本次旋转，否则取 `rho=hypot(|a|, |f|)`，`alpha=a/|a|`（`a=0` 时取 1），`c=|a|/rho`，`s=alpha*conj(f)/rho`。左乘 `[[c,s],[-conj(s),c]]` 后，该列变为 `[alpha*rho,0]`。对这两行的余下带内系数及 RHS 应用同一旋转。

前向旋转完成后，`R` 的上带宽至多为 4。设 `y` 为旋转后的 RHS，从最后一行回代：

```text
x[i] = (y[i] - sum(R[i,i+k] * x[i+k], k=1..min(4,m-1-i))) / R[i,i]
```

每个系统的旋转和回代均为 `O(m)`，整个批次为 `O(m*batchCount)`。

### 支持数据类型

公共 ABI 使用 `aclsparseComplex64`，`real`、`imag` 依次为两个 FP32，元素大小为 8 字节，字段偏移为 0 和 4。公共头提供布局断言，并与既有 `aclsparseComplex` 的 8 字节布局核对。既有类型的 `x/y` 成员和已有接口签名保持原定义。设备按两路 FP32 读写和计算，CPU Golden 把原始 complex64 数据升为 complex128 后独立求解。

### 支持形状

每条对角线和 RHS 各有 `m*batchCount` 个元素，位置 `(i,b)` 的元素索引为 `i*batchCount+b`。两维均为正 int32。实际可调用的最大规模同时受每个数组的可表示字节范围、工作区计算、地址区间和可用设备内存约束。Host 对每个数组检查 `8*m*batchCount<=PTRDIFF_MAX`，检查 128 字节向上对齐及指针起止地址可表示。Kernel 的 GM 元素与平面索引先转为 64 位再相乘。

## 算子实现

### 实现方案

#### 3.2.1 host侧设计：

设计以 `cann/ops-sparse` 基线 `cf568b67061cc9d323d3438be697500448d76159` 为参考。借鉴 `sparse/gpsv_interleaved_batch/arch35/` 的库集成路径和 `sparse/cgtsv2/` 的复数求解接口组织。新增求解实现置于 `sparse/cgpsv_interleaved_batch/arch35/`，公开声明位于 `include/cann_ops_sparse.h`，仓内测试按同名算子目录注册。 [上游基线提交](https://gitcode.com/cann/ops-sparse/commit/cf568b67061cc9d323d3438be697500448d76159)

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

查询和求解复用参数及布局校验。查询成功时只写主机的 `pBufferSizeInBytes`。求解形参保留对标接口中的可写系数指针，AI Core 入口按只读地址接收五条对角线。

| 检查 | 行为 |
| --- | --- |
| handle 与设备 | 通过库接口获取 stream，核对 handle 和设备指针归属。无效 handle 沿用库返回码，handle 设备不匹配返回 `ACL_SPARSE_STATUS_ARCH_MISMATCH`。 |
| 尺寸、算法与地址 | 尺寸非法、计算溢出、指针为空、地址对齐不满足或半开区间重叠返回 `ACL_SPARSE_STATUS_INVALID_VALUE`。正的非零 `algo` 返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`，负值返回参数错误。 |
| 工作区 | 查询值大于零时，`pBuffer` 须为同设备的 128 字节对齐地址，并与六个数据区间互斥。查询为零的 `m=1` 路径允许空工作区。裸指针调用方或上层封装负责确认实际分配容量。 |
| 下发与执行 | 按当前 AIV 核数计算 launch 参数，执行资源不足时返回 `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`，下发错误返回 `ACL_SPARSE_STATUS_EXECUTION_FAILED`。下发成功后由调用方在 stream 同步时检查异步执行错误。 |

同一 stream 上后续调用可以依赖流顺序复用工作区。跨 stream 的在途求解使用独立 RHS 和工作区，共享的只读系数在所有读取完成前须保持有效且一致。调用方须在工作区、RHS、系数和 handle 释放前保证相应操作完成。重复测试先恢复原 RHS。

**分核及工作区。** 设 `S` 为同时驻留在工作区的系统槽数。对 `m>1`，每槽保存 `m` 行、每行 5 个 complex64 因子。

```text
m = 1:
  S = min(batchCount, 256)
  workspaceBytes = 0

m > 1:
  bytesPerSlot = 5 * 8 * m
  S = min(batchCount, 256, max(1, floor(12 MiB / bytesPerSlot)))
  workspaceBytes = align_up(bytesPerSlot * S, 128)

blockDim = min(availableAivCores, ceil(S / 8))
```

12 MiB 用于限制并行槽数。每槽大于该值时仍保留一个槽，查询返回对齐后的单槽大小。固定的 203 条性能用例中，最大工作区按公式为 10 MiB。`m=4096, batchCount=4096` 的内存专项为 76 槽，工作区为 12,451,840 B。两者均为设计计算值。真实设备分配、额外峰值与 L2 容量以验收记录为准。

#### 3.2.2 kernel侧设计：

每个 AIV 核启动 32 个 SIMT 线程，使用前 8 个线程处理槽。核号为 `core`、线程号为 `lane` 时，首槽为 `8*core+lane`，以 `8*blockDim` 为步长遍历小于 `S` 的槽。槽 `s` 依次求解批次 `s,s+S,s+2S,...`，遇到 `batchCount` 停止。最后一组不足 8 个槽时超出范围的线程退出。单个槽由唯一线程负责，批次之间无需核间同步。

| 阶段 | 数据流 |
| --- | --- |
| 单行快路径 | `m=1` 时只读主对角和 RHS 并直接进行复数除法，解写回原地址。 |
| 前向 QR | `m>=2` 时先消去第二行的第一下对角。对新读入的第 `i` 行，先与第 `i-2` 行旋转消去第二下对角，写出已定型的第 `i-2` 行，再与第 `i-1` 行旋转消去第一下对角。每次迭代保留最近两行，循环结束后写出最后两行。`m=2` 走初始化和末尾写出。 |
| 暂存 | 每行的主对角和四条上对角按五个平面存放，因子 `k` 在平面中的全局元素索引为 `k*(m*S)+i*S+s`。旋转后的 RHS 写回已消费的原地址。槽内前向写入完成后由同一线程读取。 |
| 回代 | 自底向上读取 `R` 和变换后的 RHS，线程中滚动保留后续最多四个已求出的解。每步只访问合法列，当前解写回原地址，完成后可复用当前槽。 |

```text
Host 校验并计算分核
  → AIV 分配槽和批次
  → m=1 时直接求解
    或逐行 Givens 旋转 → 暂存 R 并原地更新 RHS → 带状回代
  → 写回原 RHS → 同一槽继续下一个批次
```

复数范数先按分量绝对值的最大值缩放，再用 FP32 开方得到归一化范数。复数除法按除数实部、虚部的较大分量构造比值（Smith 方法）。有效系统计算各自独立，特殊数值或奇异系统的影响限于当前批次。设备侧工作区位于 GM，滚动状态为线程私有数据。由于行间旋转和回代有依赖，性能主要取决于单线程复数运算、有效批次并行度、GM 访问和寄存器占用。使用 profiler 分别检查长系统小批量与中等系统高批量，核对核利用率和端到端 Kernel 时延。

## 支持硬件

| 芯片 | 验证范围 |
| --- | --- |
| Ascend 950PR（DAV_3510 / arch35） | 构建及正式功能、精度、性能和内存验收 |
| Ascend 950DT（DAV_3510 / arch35） | 构建与运行兼容性验证 |

## 算子约束限制

接口面向非奇异、适合 QR 求解的有限输入系统。只支持统一尺寸、固定交错布局、每组一个 RHS 和 `algo=0`。矩阵转置、非交错布局、变长分组、广播、混合 dtype 和多 RHS 不在接口范围内。调用方负责满足端点补零和按区间分配的约束。奇异、非有限值或数值困难输入按任务书记录专项诊断，同一批次中有定义的系统仍按各自 Golden 验证。

# 可维可测分析

## 精度标准/性能标准

| 验收项 | 验证方式与判据 | 标准来源 |
| --- | --- | --- |
| 功能与接口 | 用最小设备 Kernel 和独立 Golden 验证双 FP32 布局、Smith 除法及缩放开方。覆盖 `m=1/2/3`、`batchCount=1`、尾槽、槽复用、地址对齐、非法尺寸及算法、重叠、设备不一致、上层容量校验和异步错误。保存系数逐位不变、原地址回读、保护区以及并发隔离的证据。 | 任务书 §2、§3.1–3.2 |
| 精度 | 同一版 ATK 生成并运行固定 200 例和现场随机 800 例。独立构造矩阵并用 complex128 QR 求参考解。实部和虚部各用 `atol=rtol=2^-13`，混合容差通过元素比例各至少 99%，各分量最大有限绝对误差不超过 `max(1e-2,32*ULP(g_low))`，`g_low` 为该误差位置按 RNE 收窄的 Golden。保留逐组残差、归一化后向误差和保护区结果。特殊值按位置、Inf 符号和有限分量分别核对，有定义的系统继续比较，未定义的系统单列诊断。 | 任务书 §3.2、§3.5。[混合容差标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) |
| 性能 | 用相同的 203 条冻结输入和 `algo=0`，每例至少预热 10 次。逐次合计该次 solve 的所有设备 Kernel，对至少 30 次调用取中位数。逐例要求 `GPU Kernel中位数 / NPU Kernel中位数 >= 0.3`。Event 单独记录，生成、传输、工作区查询与分配及 RHS 恢复在计时区间外。两端保留实际版本、用例标识、输入摘要和逐次 Kernel 原始证据。 | 任务书 §3.3 |
| 内存 | 记录设备型号、通过 `ACL_DEV_ATTR_L2_CACHE_SIZE` 查询的实际 L2 容量字节数，以及覆盖库、框架与运行时的输入就绪 HBM 基线、总峰值和额外峰值。共享存储只计一次，工作区与封装额外备份单列。要求 `NPU额外峰值 <= max(16 MiB, 1.5*GPU额外峰值)`。专项形状 `4096×4096` 的五条系数和原地 RHS 合计 768 MiB，选择实测总峰值路线，另要求 `NPU总峰值 <= 1.5*GPU总峰值`，两端统计范围一致。 | 任务书 §3.1、§3.4 |

精度覆盖小规模非对称复数五对角、非 2 幂长度的长系统，以及多批次与系数尺度差异三类代表场景。性能重点观察 `4096×32`、`16384×8` 和 `1024×256` 的三种并行形态，同时逐例验收全部 203 条。工作区公式用于设计审查，内存通过结论以框架内外实际采集及分配证据为准。

## 兼容性分析

现有 handle、stream、复数类型及实数 `Sgpsv` 的调用保持兼容。新增接口通过公共头编译、复数布局断言、动态库两条新符号的解析，以及从同一 RHS 地址读取设备结果验证 C/C++ 调用方和原生测试适配器的兼容性。950PR 与 950DT 共用 `arch35` 实现，分别按实际 SoC 构建并记录运行结果。
