# aclblasSgemvBatched 算子设计文档

| 项目 | 内容 |
|---|---|
| 算子名 / 接口名 | aclblasSgemvBatched（同族：aclblasHSHgemvBatched、aclblasHSSgemvBatched、aclblasTSTgemvBatched、aclblasTSSgemvBatched） |
| 所属社区任务 | 11-aclblasSgemvBatched-A2A3 |
| 适配硬件 | Atlas A2 / Atlas A3（arch22） |
| CANN 版本 | CANN 9.1.0 |
| 工程模式 | Kernel 直调（Host C API 校验 + Tiling，经 handle 绑定 stream 直调 NPU kernel） |
| 实现落位 | `ops-blas/blas/gemv_batched/arch22/` |
| 测试落位 | `ops-blas/test/gemv_batched/arch22/` |
| 开发者 / 团队 | yingtguo |
| 文档状态 | 待评审 |

> 说明：本设计文档在 AI 辅助下编写，任务事实取自同一任务下已合入的设计文档（见“六、参考资料”）。本文为设计阶段文档，尚未上板实测，不含作者实测数据。

# 一、需求背景

## 1.1 需求来源

本任务属于 11 月社区任务批次，任务目录名为 `11-aclblasSgemvBatched-A2A3`（同任务另有别名目录 `11-aclblasSgemvBatched类5-A2A3`、`d82eff6522c34a1a89710f93bb8926b7-aclblasSgemvBatched-A2A3`）。交付目标仓为 cann/ops-blas，实现落位 `blas/gemv_batched/arch22/`，测试落位 `test/gemv_batched/arch22/`。交付物包括 5 个批量 GEMV 接口的 arch22 实现核对、任务包用例对齐与 README 补充。设计文档以 PR 形式提交至 cann-competitions 仓 tasklist，评审合入后进入开发与验收。

## 1.2 背景介绍

### 1.2.1 算子功能与算子分析

算子族计算批量矩阵-向量乘：`y_i = alpha * op(A_i) * x_i + beta * y_i`，i = 0..batchCount−1。A/x/y 通过 Device 指针数组逐 batch 独立描述，A[i] 物理形状恒为 lda×n 列主序，与 trans 无关；trans=N 时 op(A_i) 为 m×n，trans=T/C 时（实数下 C≡T）为 n×m。

| 项 | 含义 |
|---|---|
| 输入 alpha/beta | FLOAT32 Host 标量 |
| 输入 Aarray | batchCount 个 A[i] 指针，每个 lda×n 列主序 |
| 输入 xarray / incx | 长度 n（N）或 m（T/C），步长任意非零（可负） |
| 输出 yarray / incy | 长度 m（N）或 n（T/C），原地覆写 |

计算量与访存量估计：每 batch 乘加次数约 `2·m·n`，A 读取字节数约 `lda·n·sizeof(dtype)`，x/y 各约 `m` 或 `n` 个元素。A 的流量占绝对主导，属 BLAS-2 带宽型算子，优化目标是访存效率而非算力利用率。

### 1.2.2 标杆算子支持的数据类型和数据格式

| 变体 | A/x dtype | y dtype | alpha/beta | cuBLAS 对标 |
|---|---|---|---|---|
| aclblasSgemvBatched | FP32 | FP32 | FLOAT32 | cublasSgemvBatched |
| aclblasHSHgemvBatched | FP16 | FP16 | FLOAT32 | cublasHSHgemvBatched |
| aclblasHSSgemvBatched | FP16 | FP32 | FLOAT32 | cublasHSSgemvBatched |
| aclblasTSTgemvBatched | BF16 | BF16 | FLOAT32 | cublasTSTgemvBatched |
| aclblasTSSgemvBatched | BF16 | FP32 | FLOAT32 | cublasTSSgemvBatched |

FP16/BF16 张量以 `uint16_t` 位模式承载；存储格式统一为列主序（column-major），A 支持 lda 填充。

### 1.2.3 标杆算子实现描述

cuBLAS 批量 GEMV 的典型实现路径：

1. Host 侧校验 handle、trans、m/n、lda、incx/incy、batchCount 与指针数组非空性，非法输入返回对应状态码。
2. 对 batchCount=0 或 m=0 或 n=0 做 quick return，不启动 kernel。
3. 读取 Device 侧指针数组，将 batchCount 个 GEMV 组织为单次 kernel launch，按 batch 与输出向量分段二维切分工作项。
4. 每个工作项按 trans 决定 A 的遍历方向，做 FP32 乘累加，再与 beta·y_old 合成。
5. 按输出 dtype 收窄后以 incy 步长写回 y[i]。

### 1.2.4 标杆算子实现流程图

```text
开始
  │
  ├─ 校验 handle / trans / m,n / lda / incx,incy / batchCount / alpha,beta
  │      └─ 非法 → 返回对应 ACLBLAS 状态码
  ├─ quick return 判定（batchCount=0 或 m=0 或 n=0）→ SUCCESS
  ├─ 校验 Aarray / xarray / yarray 非空
  ├─ alpha == 0 ? ──是──> 仅执行 y = beta*y（按 incy 步长）
  │                        └─ 结束
  └─ 否
       ├─ 读取 Device 指针数组，按 (batch, 输出分段) 切分工作项
       ├─ 逐工作项：按 trans 遍历 A[i]，与 x[i] 做 FP32 乘累加
       ├─ 合成 y = alpha*acc + beta*y_old
       └─ 按输出 dtype 收窄，按 incy 写回 y[i]
  │
结束
```

### 1.2.5 现状分析

ops-blas 仓内 5 个接口的公开声明已存在于 `include/cann_ops_blas.h`（约 L287-308），arch22 实现已合入（提交 `feb4f9c`，2026-11-23），包含 `gemv_batched_host.cpp`、`gemv_batched_kernel.cpp/.h`、`gemv_batched_tiling_data.h`；arch35 已有 5 变体实现可作口径参考；测试工程 `test/gemv_batched/arch22/` 已有通用 `gemv_batched_test` 与 CSV 加载机制；README 的 5 个变体章节已存在。本任务的新增/改动集中在：按任务书口径核对 arch22 实现与校验顺序、将测试用例对齐任务包规模（每变体精度 1000 条 + 性能 200 条）、补充 README 中 arch22 支持情况说明。公共头零改动。

# 二、需求分析

## 2.1 需求描述

在 Atlas A2/A3（arch22）上提供 5 个句柄式批量 GEMV 接口，覆盖 Device 指针数组批量语义、trans N/T/C、任意非零步长（含负）、batchCount 0..256。精度 golden 由 `cblas_sgemv` 逐 batch 生成（float64 累加后按输出 dtype 收窄），输出按变体 dtype 分档判定；性能目标为 GPU 标杆的 0.8 倍（kernel-to-kernel 口径）。

## 2.2 需求拆解

| 编号 | 需求 | 设计对应章节 |
|---|---|---|
| R1 | 5 个接口原型与参数语义对齐 cuBLAS 批量 GEMV | 2.5.1、2.5.2 |
| R2 | Host 侧参数校验顺序与返回码逐条对齐任务书 | 3.2.1、3.4 |
| R3 | 批量调度与分核策略，保证 batch 维度负载均衡 | 3.2.1.1 |
| R4 | UB 预算与 tile 切分，控制 A 的访存效率 | 3.2.1.2 |
| R5 | 变体 dtype 分派与 FP32 累加后收窄 | 3.2.1.3、3.2.2.1 |
| R6 | 精度判定按输出 dtype 分档，ratio ≥ 0.99 | 5.1 |
| R7 | 性能达 GPU 标杆 0.8 倍 | 5.1 |
| R8 | 测试用例对齐任务包规模与覆盖维度 | 5.2 |

## 2.3 外部组件依赖

| 组件 | 用途 | 依赖方式 |
|---|---|---|
| CANN Runtime（aclblasHandle_t / stream） | 句柄与异步执行载体 | 运行时链接 |
| Ascend C 编程框架 | Kernel 侧向量指令与数据搬运 | 编译期头文件 |
| ops-blas 公共头 `include/cann_ops_blas.h` | 接口声明与状态码枚举 | 零改动引用 |
| cblas（golden 生成） | 逐 batch 参考结果 | 仅测试侧使用 |
| msprof | 性能采样（Task Duration） | 验收工具 |

## 2.4 内部适配模块

| 模块 | 文件 | 职责 |
|---|---|---|
| Host 入口与校验 | `blas/gemv_batched/arch22/gemv_batched_host.cpp` | 5 个入口、`ValidateGemvBatchedParams`、`GemvBatchedImpl` 分派 |
| Tiling 数据结构 | `blas/gemv_batched/arch22/gemv_batched_tiling_data.h` | 变体号、维度、步长、分核参数 |
| Kernel | `blas/gemv_batched/arch22/gemv_batched_kernel.cpp/.h` | 批量 GEMV 主计算与快路 |
| 测试工程 | `test/gemv_batched/arch22/` | 通用 `gemv_batched_test` + CSV 用例加载 |

## 2.5 需求模块设计

### 2.5.1 Ascend C 算子原型（接口定义）

```cpp
aclblasStatus_t aclblasSgemvBatched(
    aclblasHandle_t handle, aclblasOperation_t trans, int m, int n,
    const float* alpha, const float *const Aarray[], int lda,
    const float *const xarray[], int incx,
    const float* beta, float *const yarray[], int incy, int batchCount);
```

其余 4 个变体仅 A/x/y 的元素类型不同（FP16/BF16 以 `uint16_t` 承载），参数序列完全一致。

| 参数 | 含义 | 类型 | 约束 | 非法返回码 |
|---|---|---|---|---|
| handle | 携带 stream 的句柄 | scalar | 非空 | `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| trans | op(A) 运算类型 | attr | {N, T, C}，实数 C≡T | `ACLBLAS_STATUS_INVALID_ENUM` |
| m / n | A 的行/列数 | attr | ≥0 | `ACLBLAS_STATUS_INVALID_VALUE` |
| alpha / beta | 标量乘数 | scalar | 非空 | `ACLBLAS_STATUS_INVALID_VALUE` |
| Aarray | A 指针数组 | tensor | m,n>0 且 batchCount>0 时非空 | `ACLBLAS_STATUS_INVALID_VALUE` |
| lda | A 前导维 | attr | ≥ max(1, m) | `ACLBLAS_STATUS_INVALID_VALUE` |
| xarray / incx | x 指针数组与步长 | tensor/attr | 非空；incx≠0 | `ACLBLAS_STATUS_INVALID_VALUE` |
| yarray / incy | y 指针数组与步长 | tensor/attr | 非空；incy≠0 | `ACLBLAS_STATUS_INVALID_VALUE` |
| batchCount | batch 数 | attr | ≥0 | `ACLBLAS_STATUS_INVALID_VALUE` |
| 返回值 | 执行状态 | `aclblasStatus_t` | 成功为 `ACLBLAS_STATUS_SUCCESS` | — |

### 2.5.2 与标杆算子相比的约束与差异

1. 非法 trans 返回 `ACLBLAS_STATUS_INVALID_ENUM`，cuBLAS 返回 `CUBLAS_STATUS_INVALID_VALUE`，属 ops-blas 状态码约定下的有意差异。
2. alpha/beta 恒为 Host 侧 FLOAT32 标量，不提供 Device 标量指针形式。
3. 不支持 broadcast、不支持 dynamic shape 声明，m/n/lda/incx/incy/batchCount 均为运行时入参。
4. 不要求确定性计算，不涉及 0 维 Tensor。
5. 各 batch 的 y[i] 不重叠、且不与 A[i]/x[i] 重叠，由调用方保证，Host 侧不做元素级扫描。
6. x/y 支持任意非零步长（含负，反向遍历），A 支持 lda 列主序填充，不使用 AutoContiguous/ViewCopy。

# 三、需求详细设计

## 3.1 调用方式

Host 侧以 C API 形式调用，kernel 在 handle 绑定的 stream 上异步执行；调用方负责保证指针数组位于 Device 可访问内存。

```cpp
aclblasHandle_t handle;
aclblasCreate(&handle);
const float alpha = 1.0f, beta = 0.0f;
aclblasStatus_t st = aclblasSgemvBatched(
    handle, ACLBLAS_OP_N, m, n,
    &alpha, dAarray, lda,
    dxarray, incx,
    &beta, dyarray, incy, batchCount);
// st == ACLBLAS_STATUS_SUCCESS 后，在 handle 的 stream 上同步取结果
```

## 3.2 需求总体设计

总体结构为「5 个入口 → 统一校验 → 统一 Impl 分派 → 单次批量 kernel launch」。Host 侧完成校验、quick return 判定与 tiling 计算；Kernel 侧按 (batch, 输出分段) 二维工作项并行执行。

### 3.2.1 Host 侧设计（Tiling）

#### 3.2.1.1 分核策略

设 AIV 核数为 `coreNum`，输出向量长度为 `outLen`（N 为 m，T/C 为 n），单核可处理的输出元素上限为 `outPerCore`，则：

```text
segPerBatch = ceil(outLen / outPerCore)          // 每 batch 的输出分段数
totalWork   = batchCount * segPerBatch           // 总工作项数
usedCores   = min(coreNum, totalWork)            // 实际启用核数
workPerCore = ceil(totalWork / usedCores)        // 每核工作项数
```

边界处理：`totalWork = 0`（batchCount=0 或 outLen=0）时不 launch kernel；`totalWork < coreNum` 时按实际工作项数启用核，剩余核直接退出，避免空转；工作项编号 `wid` 通过 `wid = coreIdx * workPerCore + j` 映射，越界即终止循环。

#### 3.2.1.2 数据分块和内存优化策略

UB 预算按双缓冲估算。设 UB 可用空间为 `ubSize`，单元素字节数为 `sizeofT`，x 与 y 各需一份缓冲，A 的 tile 需一份缓冲：

```text
ubBudget   = ubSize - reserveSize                 // reserveSize 为栈与对齐预留
tileLen    = floor(ubBudget / (2 * sizeofT + 4))  // 4 为 FP32 累加缓冲字节数
tileLen    = min(tileLen, outLen)
tileLen    = alignDown(tileLen, 32 / sizeofT)     // 按 32B 对齐
tileCount  = ceil(outLen / tileLen)
```

A 的访问按 trans 决定方向：N 时按行读取 A[i] 的连续段（列主序下同一行元素跨 lda 步长，按 tileLen 沿 n 方向切分以保证 x 连续）；T/C 时按列读取 A[i] 的连续段（同一列内元素连续），x 按 incx 步长 gather。两种方向都以「A 连续段 + x 连续段」为 tile 组织，减少 UB 与 GM 之间的往返次数。

#### 3.2.1.3 tilingKey 规划策略

不设编译期宏分支，变体差异通过 tiling 结构体中的变体号在 kernel 内做 dtype 转换选择；tilingKey 仅用于区分执行路径。

| 条件 | tilingKey | Kernel 分支 |
|---|---|---|
| batchCount=0 或 m=0 或 n=0 | 不 launch | Host 直接返回 SUCCESS |
| alpha=0 且 beta≠0 | 1 | 仅 y = beta*y 快路 |
| alpha=0 且 beta=0 | 2 | y 清零快路 |
| alpha≠0，变体 S | 10 | 批量 GEMV 主路径，FP32 读写 |
| alpha≠0，变体 HSH / TST | 11 | 批量 GEMV 主路径，FP16/BF16 读写 |
| alpha≠0，变体 HSS / TSS | 12 | 批量 GEMV 主路径，FP16/BF16 读、FP32 写 |

### 3.2.2 Kernel 侧设计

#### 3.2.2.1 Kernel 侧实现描述

1. Init 阶段：解析 tiling 数据，取 `coreIdx`，按 3.2.1.1 公式计算本核负责的工作项区间 `[widBegin, widEnd)`。
2. 指针解析阶段：对每个工作项 `wid`，由 `batch = wid / segPerBatch`、`seg = wid % segPerBatch` 得到 batch 号与输出分段，从 Device 指针数组读取 `Aarray[batch]`、`xarray[batch]`、`yarray[batch]`。
3. 主计算阶段：按 trans 选择遍历方向，将 A 的连续段与 x 的对应段搬入 UB，做 FP32 乘累加得到 `acc`；tile 间累加结果保留在寄存器/UB 累加缓冲中。
4. 合成阶段：读取 y_old（beta=0 时跳过读取），计算 `y = alpha * acc + beta * y_old`。
5. 写回阶段：按输出 dtype 收窄（FP16/BF16 变体），以 incy 步长写回 `yarray[batch]`。
6. 快路阶段：tilingKey=1/2 时跳过 A/x 读取，仅按 incy 遍历 y 做缩放或清零。

#### 3.2.2.2 Ascend C 实现流程图

```text
Kernel 开始
  │
  ├─ Init：解析 tiling，计算 [widBegin, widEnd)
  ├─ tilingKey 判定
  │     ├─ 1/2 → y 缩放或清零快路 → 结束
  │     └─ 10/11/12 → 主路径
  ├─ for wid in [widBegin, widEnd)
  │     ├─ batch = wid / segPerBatch；seg = wid % segPerBatch
  │     ├─ 从指针数组取 A[i] / x[i] / y[i]
  │     ├─ for tile in 0..tileCount-1
  │     │     ├─ DataCopy A 连续段 → UB
  │     │     ├─ DataCopy/gather x 段 → UB
  │     │     └─ FP32 乘累加 → acc
  │     ├─ 读 y_old（beta≠0）
  │     ├─ y = alpha*acc + beta*y_old
  │     └─ 按输出 dtype 收窄，按 incy 写回 y[i]
  └─ Kernel 结束
```

#### 3.2.2.3 与标杆算子流程图的差异点和原因

1. 增加 tilingKey 快路分支（alpha=0）：cuBLAS 在库内做同类短路，本设计将其显式化为独立 kernel 分支，避免主路径读取 A/x 造成无谓带宽消耗。
2. 工作项映射由「batch 优先」改为「batch × 输出分段」二维编号：性能子集中存在 batch=1 的长向量用例，仅按 batch 切分无法填满核数。
3. 指针数组在 kernel 内读取而非 Host 侧展开：避免 Host 侧对 Device 指针做逐 batch 拷贝，保持单次 launch。
4. 累加统一在 FP32 完成、收窄放在最末端：5 变体共用一套乘累加逻辑，减少分支与代码体积，同时满足 HSS/TSS 的 FP32 输出精度档要求。
5. 未使用 Cube 通道：BLAS-2 为带宽型，矩阵乘单元无收益，仅用 AIV 向量通路。

## 3.3 支持硬件

| 支持的芯片版本 | 涉及勾选 |
|---|---|
| Atlas A2 训练/推理系列产品（`ascend910b*`，arch22） | ✓ 本任务目标 |
| Atlas A3 训练/推理系列产品（`ascend910_93*`，arch22） | ✓ 本任务目标 |
| 昇腾 950PR / 950DT（arch35） | 已有实现，不在本任务范围 |

## 3.4 算子约束限制

1. 校验顺序固定为：handle → trans → m/n → lda → incx/incy → batchCount → alpha/beta → quick return → 指针数组非空 → alpha=0 快路。
2. quick return 在结构校验之后执行，batchCount=0 或 m=0 或 n=0 时指针数组允许为空。
3. lda 下界为 `max(1, m)`，与 trans 无关。
4. incx/incy 为 0 返回 `ACLBLAS_STATUS_INVALID_VALUE`，负值合法。
5. 各 batch 的 y[i] 之间不重叠，且不与 A[i]/x[i] 重叠，由调用方保证。
6. 不支持 broadcast、dynamic shape、0 维 Tensor；不要求确定性计算。
7. kernel 在 handle 绑定的 stream 上异步执行，调用方需自行同步。

# 四、特性交叉分析

| 交叉对象 | 影响 | 处置 |
|---|---|---|
| 同族 cgemv_batched（复数批量） | 同目录共存，共享批量组织思路 | 本任务不改动，零回归风险 |
| arch35 的 gemv_batched 实现 | 变体分派与 tiling 口径可参考 | 不复制代码，仅对齐语义 |
| 精度标准 mixed_tolerance_standard | 输出 dtype 决定容差档位 | 按变体分档判定，见 5.1 |
| 调用框架（aclblasHandle / stream） | 异步语义与句柄生命周期 | 不做隐式同步，不持有 handle 所有权 |
| 公共头 `include/cann_ops_blas.h` | 5 个声明已存在 | 零改动，无 ABI 影响 |

# 五、可维可测分析

## 5.1 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
|---|---|---|
| 逐元素判定 | `\|actual − golden\| ≤ atol + rtol·\|golden\|` 记为 matched | 任务书精度章节 |
| 用例通过条件 | matched_ratio ≥ 0.99 且 max_abs_error ≤ 限值 | 任务书精度章节 |
| FLOAT32 输出档（S/HSS/TSS） | 2^-13、1e-2 或 32ULP | 生态算子开源精度标准 mixed_tolerance_standard |
| FP16/BF16 输出档（HSH/TST） | 2^-10、1e-1 或 32ULP | 生态算子开源精度标准 mixed_tolerance_standard |
| 精度 golden | `cblas_sgemv` 逐 batch，float64 累加后按输出 dtype 收窄 | 任务书精度章节 |
| 性能 | 单 case NPU kernel 平均耗时 ≤ `gpu_ms` / 0.8 | 任务书性能章节 |
| 性能口径 | `msprof op` Task Duration，warmup 5 次不计入，取后续 10 次有效样本算术平均 | 任务书性能章节 |
| 内存 | 不涉及 | 任务书 |

## 5.2 测试方案

任务包按 5 个变体分子目录，每变体精度 1000 条 + 性能 200 条，合计 5000 + 1000 条；`gpu_baseline.csv` 全量回填，安装到 `test/gemv_batched/` 后由通用 `gemv_batched_test` 加载。

| 维度 | 覆盖范围 |
|---|---|
| 变体 | S / HSH / HSS / TST / TSS 全覆盖 |
| trans | N / T / C 全覆盖，另含非法枚举负向 |
| m / n | 尺寸池 0→4096，负值负向 |
| alpha / beta | 0 / 1 / −1 / ±1e4 与随机值；beta=0 且 y 为 NaN、alpha=0 且 x 为 NaN |
| lda | 紧凑与 +1/+8/+64 填充，非法负向 |
| incx / incy | ±1/±2/±3 与大步长 {7,8,16,31,64,127}（含负），零步长负向 |
| batchCount | 0、1、2、3、8、16、64、256；性能子集 1/8/64 |
| 半精度专项 | FP16/BF16 的 Inf/NaN 传播与收窄边界 |

执行方式：`bash build.sh --ops=sgemv_batched --soc=ascend910b3` 构建后，按 README 步骤运行任务包的 `verify_accuracy.py` 与 `verify_performance.py`；负向用例重点覆盖 batchCount=0（不引用指针数组）、y[i] 重叠、OP_C 与 OP_T 结果一致性。

## 5.3 兼容性分析

公共头 `include/cann_ops_blas.h` 零改动，5 个声明已存在，无源码与 ABI 兼容性风险。arch22 实现与测试已合入，本任务为口径核对与用例对齐，不改变既有函数签名与语义。同目录 `cgemv_batched_*` 与 arch35 实现零改动，无回归风险。README 的 5 个变体章节按核对结果补充 arch22 支持情况，属文档增量修改。

## 5.4 风险与遗留项

| 项 | 说明 | 处置 |
|---|---|---|
| 性能达标性 | 尚未上板，0.8 倍 GPU 标杆的可达性未验证 | 性能阶段以 `msprof op` 采样回填，必要时调整 tileLen 与分核粒度 |
| 负步长访存效率 | incx/incy 为负时反向遍历，可能降低合并访存效率 | 在 tile 组织上优先保证 A 连续段，x/y 按步长 gather |
| 极端 batch 分布 | batch=1 且向量极长时核数利用率受限 | 依赖输出分段数 segPerBatch 提升并行度 |
| 半精度收窄边界 | FP16/BF16 在 Inf/NaN 与溢出边界的收窄行为需与 golden 一致 | 用例已覆盖，按 5.1 分档判定 |
| 用例规模对齐 | 任务包 CSV 尚未全部安装到测试目录 | 按 5.2 逐变体安装并核对条数 |

# 六、参考资料

1. `04_tasks/01_community-task-2026/tasklist/11-aclblasSgemvBatched类5-A2A3/saltycoffee93/docs/design.md`，所属任务目录 `11-aclblasSgemvBatched类5-A2A3`，团队 saltycoffee93，仓库采用 MIT License。
2. 同任务别名目录 `11-aclblasSgemvBatched-A2A3` 与 `d82eff6522c34a1a89710f93bb8926b7-aclblasSgemvBatched-A2A3` 下的已合入设计文档，仓库采用 MIT License；其中接口签名、校验顺序、精度与性能门槛与参考资料 1 一致，本文按多数说法采用。
