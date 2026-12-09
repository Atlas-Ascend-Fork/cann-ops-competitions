# 需求背景（required）

## 需求来源

《12 月社区任务 aclsparseCgtsv2StridedBatch 算子开发（950）任务书》要求在昇腾端提供与 cuSPARSE 同语义的批量复数三对角求解接口。

| 项目 | 设计内容 |
| --- | --- |
| 任务与团队 | 12 月社区任务，`aclsparseCgtsv2StridedBatch`（950），团队 `gcw_EzaQN38n` |
| 改动类型 | 新增 `cann/ops-sparse` 公共 C 接口、Ascend C 内核、UT/ST 和接口说明 |
| 适用平台 | Ascend 950PR、950DT，正式验收设备为 950PR |
| AI 使用声明 | 使用 AI 辅助整理接口、算法与验证方案 |
| 测试状态 | 设计阶段。下列指标为验收目标，实测结果随实现交付 |

## 背景介绍

网格线扫描和隐式时间推进会产生许多相互独立的三对角系统。调用方可用固定跨度保存带填充的行数据，直接在右端项缓冲中取得结果。

# 需求分析（required）

## 需求描述

对每个批次独立求解复数三对角方程 `A·X=B`。`dl`、`d`、`du` 是三条只读对角线，`x` 在同一地址接收 `B` 并写回 `X`。`aclsparseComplex64` 由依次排列的 `float real, imag` 构成，公共头验证大小为 8 字节、成员偏移为 0、4 字节。

## 需求拆解

两个公共入口分别负责查询工作区字节数、在句柄绑定流上异步求解。交付同时包含原生接口、Torch 适配、精度和性能验证以及实际设备内存记录。

```c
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

# 详细设计（required）

## 算子分析

系统内第 `i` 行满足 `dl[i]·X[i−1]+d[i]·X[i]+du[i]·X[i+1]=B[i]`，边界项按零处理。四个数组均为一维物理存储的 complex64；逻辑形状为 `batchCount×m`，系统间距为 `batchStride` 个元素。

## 算子实现

### Host 侧设计

Host 复用库句柄绑定的 stream，在该流异步提交求解。`m≥3`、`batchCount>0`、`batchStride≥m`，跨度按复数元素计。每个缓冲的最小长度为 `(batchCount−1)×batchStride+m`。使用宽整数并在乘加、字节换算和地址区间运算前检查溢出。校验空指针、可判定的别名及工作区对齐（128 字节）。带元数据的 Torch 适配层校验 dtype、设备、形状、实际容量和工作区长度，分别报告参数与资源错误。

### Kernel 侧设计

对系统 `b`，核函数只访问从 `b×batchStride` 起的 `m` 个有效行，首行下对角线和末行上对角线为零。实部与虚部以 FP32 成对计算，复除按分母分量幅值缩放。消元保持行序，适用于稳定且无须选主元的系统。

短系统按批次分核，同一系统在片上并行消元。对第 `k` 轮距离 `s=2^k` 的左右邻行，分别取 `α=−dl[i]/d[i−s]`、`β=−du[i]/d[i+s]`，以 `row[i]+α·row[i−s]+β·row[i+s]` 更新对角线和 RHS，直到各行可独立复除。每轮只读上一轮，越出本系统的邻行跳过。非二次幂和有填充的布局沿用同一边界规则。

长系统按连续行段在片上消元，保留段端点构成较小的三对角系统。解出端点后回代段内行。根据片上容量、行数和活跃系统数选取段长与并发度；工作区按并发槽复用。查询与执行共享尺寸计算，所需字节按 `align_up(并发槽数×每槽跨段临时字节数,128)` 返回，片上完成的路径可返回零。回代写回前确保本段所需 RHS 已读完。所有 GM 写入限定在工作区及 `x` 的有效行。

## 支持硬件

Ascend 950PR 和 950DT 使用同一对外 ABI，在 950PR 完成功能、精度、性能和内存正式验收。

## 算子约束限制

正式数值验收采用有限、非奇异且适合无选主元消元的系统。裸指针只提供地址，容量由调用方保障，具备分配元数据的适配层负责容量检查。

# 可维可测分析

## 精度标准与功能验证

- 先在 950PR 运行双 FP32 读写及复除最小核，并与独立 CPU 结果核对。端到端检查原 RHS 地址、系数、填充与首尾保护区、重复恢复 RHS 和绑定流的异步执行。分别测试越界尺寸、非法跨度、别名、空指针、dtype/设备/形状错误、工作区短缺或错位及资源失败。
- 用同一发布版本 ATK 执行 `atk case` 和 `atk task`。运行固定 200 例及现场随机 800 例，两组均覆盖 ACC-001（257/8/272）、ACC-002（4096/32/4096）、ACC-003（63/17/80）。保存真实输入分布、种子、后端、JSON 哈希和逐例日志。
- 独立 CPU complex128 求解并复核残差。实、虚部分别要求至少 99% 的元素满足 `|actual−golden| ≤ 2⁻¹³(1+|golden|)`，且最大有限绝对误差不超过 `max(0.01,32×ULP(g_low))`。按任务书在最大误差位置以 FP32 RNE 求 ULP。单列 NaN/Inf 的位置与符号、奇异和不稳定系统，继续检查同批有定义的系统。

## 性能与内存标准

- 对固定 203 例使用相同物理输入、Torch 封装和计时范围。两端各预热至少 10 次、采样至少 30 次，在 handle stream 内逐调用汇总全部求解 Kernel，再取中位数。每例要求 `GPU Kernel / NPU Kernel ≥ 0.3`；保存 Event 样本作参考。生成、搬运、工作区准备和 RHS 复位均在计时区间外。GPU 标杆为 CUDA 12.6.3 对应的 cuSPARSE typed 接口。
- 逐规模记录输入就绪时的 HBM、实际总峰值及额外峰值，覆盖库、运行时和框架分配。NPU 额外峰值上限为 `max(16 MiB,1.5×同口径 GPU 额外峰值)`。物理 I/O 超过 500 MiB 时优先验证工作区路线，记录各规模的查询值、访问范围和临时分配，以 `ACL_DEV_ATTR_L2_CACHE_SIZE` 实测字节数及 112 MiB 的较小值为上限。`x` 原位缓冲只计一次。
- 交付公共声明与导出、Host/Kernel、UT/ST、调用和复现说明、双端环境、输入指纹、逐例结果、原始 trace 及内存证据。正式结果对应同一候选实现和实测设备。

标准来源为任务书 §3.2–3.5 及其固定清单、混合容差规范和 GPU 标杆 CSV。

## 兼容性分析

两个新增符号沿用 ops-sparse 的句柄、状态码和 stream 约定。调用方复用既有上下文；公共复数布局由编译期断言固定，便于 C/C++ 及 Torch 封装共享同一物理缓冲。
