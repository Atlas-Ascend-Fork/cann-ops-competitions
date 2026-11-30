# aclblasSgemmBatched / aclblasHgemmBatched 算子（Atlas A2/A3）设计文档

| 项目 | 内容 |
| --- | --- |
| 任务名称 | 11月社区任务-aclblasSgemmBatched/aclblasHgemmBatched算子开发（A2/A3） |
| 任务编号 | 2026 年 11 月 25 日社区任务 |
| 贡献者目录 | `monoid1014` |
| 目标仓库 | `cann/ops-blas` |
| 目标架构 | Atlas A2/A3，`arch22`（`DAV_2201`） |
| CANN 版本 | 9.1.0 |
| 文档状态 | 设计阶段；功能、精度与性能数据待编码及真机验证 |

## 一、需求背景（required）

### 1.1 需求来源

本任务来自 2026 年 11 月 25 日 CANN 社区算子开发活动，目标是在 `cann/ops-blas` 仓库中补齐 Atlas A2/A3（`arch22`）平台上的批量通用矩阵乘算子 `aclblasSgemmBatched`（`FLOAT32`）与 `aclblasHgemmBatched`（`FLOAT16` / `aclblasHalf`），对标 cuBLAS `cublasSgemmBatched` / `cublasHgemmBatched` 语义与性能指标。

- [任务详情页](https://www.hiascend.com/activities/task-center/details/55123ab3caa64d089f525f646155094c)
- [任务讨论帖](https://gitcode.com/cann/ops-blas/discussions/94)
- [设计文档提交参考 PR #1960](https://gitcode.com/cann/cann-ops-competitions/pull/1960)
- [ops-blas 仓库](https://gitcode.com/cann/ops-blas)
- [Netlib SGEMM 参考语义](https://www.netlib.org/blas/sgemm.f)

设计文档提交路径：

```text
04_tasks/01_community-task-2026/tasklist/11-aclblasSgemmBatched-HgemmBatched-A2A3/monoid1014/docs/design.md
```

算子实现与测试计划目录：

```text
blas/gemm_batched/arch22/
test/gemm_batched/sgemm_batched/arch22/
```

### 1.2 背景与价值

批量通用矩阵乘（Batched GEMM）一次下发即可对 `batchCount` 组独立地址的矩阵同时执行标准 GEMM：

$$
C[i] \leftarrow \alpha \cdot \operatorname{op}(A[i]) \cdot \operatorname{op}(B[i]) + \beta \cdot C[i], \qquad i = 0, 1, \dots, \text{batchCount} - 1
$$

其中每个 batch 共享 `transa`、`transb`、`m`、`n`、`k`、`lda`、`ldb`、`ldc`、`alpha`、`beta`，但矩阵地址由设备侧指针数组 `Aarray[]`、`Barray[]`、`Carray[]` 分别给出，允许内存离散分布。相比循环发起 `batchCount` 次单矩阵 GEMM，Batched GEMM 在 `batchCount` 高达 `16384 ~ 65536` 的小矩阵场景下可大幅摊薄下发开销，提升多头注意力（MHA）、科学计算批量小系统求解与物理仿真并行度。

### 1.3 仓库现状

经核对上游 `cann/ops-blas` 仓库 `master` 分支：

- 公共头文件 `include/cann_ops_blas.h` 已存在 `aclblasSgemmBatched`（L606）与 `aclblasHgemmBatched`（L616）公开声明，本任务无需修改头文件。
- `blas/gemm_batched/arch35/` 已有 `gemm_batched_host.cpp`（S）与 `hgemmBatched_host.cpp`（H）的 Ascend 950PR 参考实现；`test/gemm_batched/sgemm_batched/arch35/` 与 `test/gemm/hgemmBatched/arch35/` 有对应测试参考。
- `blas/gemm_batched/arch22/` 当前仅有复数实现 `cgemm_batched_*`，尚无 `aclblasSgemmBatched` 与 `aclblasHgemmBatched` 的 `arch22` 实现及测试工程，本任务需基于 Atlas A2/A3 硬件特性（`DAV_2201` 架构下 AIC/AIV 协同与 GM 中转通路）完成全新实现与验证。

### 1.4 接口定义

```cpp
aclblasStatus_t aclblasSgemmBatched(
    aclblasHandle_t handle,
    aclblasOperation_t transa,
    aclblasOperation_t transb,
    int m, int n, int k,
    const float* alpha,
    const float* const Aarray[], int lda,
    const float* const Barray[], int ldb,
    const float* beta,
    float* const Carray[], int ldc,
    int batchCount);

aclblasStatus_t aclblasHgemmBatched(
    aclblasHandle_t handle,
    aclblasOperation_t transa,
    aclblasOperation_t transb,
    int m, int n, int k,
    const aclblasHalf* alpha,
    const aclblasHalf* const Aarray[], int lda,
    const aclblasHalf* const Barray[], int ldb,
    const aclblasHalf* beta,
    aclblasHalf* const Carray[], int ldc,
    int batchCount);
```

| 参数 | 输入/输出 | 类型（S / H） | 含义 |
| --- | --- | --- | --- |
| `handle` | 输入 | `aclblasHandle_t` | ops-blas 上下文句柄，携带 stream |
| `transa` / `transb` | 属性 | `aclblasOperation_t` | `{ACLBLAS_OP_N, ACLBLAS_OP_T, ACLBLAS_OP_C}`；实数算子 `OP_C` 等价 `OP_T` |
| `m` / `n` / `k` | 属性 | `int` | `op(A[i])` 为 `m×k`，`op(B[i])` 为 `k×n`，`C[i]` 为 `m×n`，均要求 `>= 0` |
| `alpha` / `beta` | 输入 | `const float*` / `const aclblasHalf*` | Host 标量指针（ops-blas 约定 Host pointer mode） |
| `Aarray` / `Barray` | 输入 | Device 指针数组 | 长度 `batchCount`，各元素指向列主序带填充的设备侧矩阵 |
| `lda` / `ldb` | 属性 | `int` | `lda >= max(1, transa==N ? m : k)`，`ldb >= max(1, transb==N ? k : n)` |
| `Carray` | 原地输出 | Device 指针数组 | 长度 `batchCount`，各元素指向列主序 `ldc×n` 矩阵，原地覆写 |
| `ldc` | 属性 | `int` | `C[i]` 前导维度，要求 `ldc >= max(1, m)` |
| `batchCount` | 属性 | `int` | 批次数，要求 `batchCount >= 0` |

## 二、需求分析（required）

### 2.1 功能需求

1. 同时实现 `aclblasSgemmBatched`（FP32）与 `aclblasHgemmBatched`（FP16，`aclblasHalf` 按 IEEE 754 binary16 位模式解释）。
2. 完整支持 `transa × transb` 共 9 种组合，实数算子中 `ACLBLAS_OP_C` 与 `ACLBLAS_OP_T` 完全等价。
3. 支持任意合法 `lda/ldb/ldc` 列主序带填充布局，仅写回每个 `C[i]` 的逻辑 `m × n` 区域，绝不修改 `ldc` padding 区域。
4. 支持 `batchCount` 从 `0` 到 `65536`（如 `1×1×1` 超大批次小矩阵）及大立方矩阵（如 `4095³ / 4096³`）。
5. 严格处理 `m = 0`、`n = 0`、`batchCount = 0` 的 no-op 语义，`k = 0` 或 `alpha = 0` 时仅执行 `C[i] = beta * C[i]`（不引用 `Aarray`/`Barray`），`beta = 0` 时不读取 `C[i]` 旧值（容忍 `C[i]` 含 `NaN`）。
6. 遵循 `handle` 绑定 stream 异步下发，不在接口内执行无必要的流同步。

### 2.2 参数校验与边界语义

Host 入口按任务书 §2.5 校验顺序完成结构参数检查后，再进入 quick return：

| 校验序号 | 条件 | 返回状态码 / 处理方式 |
| --- | --- | --- |
| 1 | `handle == nullptr` | 返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| 2 | `transa` 或 `transb` 不在 `{OP_N, OP_T, OP_C}` | 返回 `ACLBLAS_STATUS_INVALID_ENUM` |
| 3 | `m < 0 \|\| n < 0 \|\| k < 0` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 4 | `lda < max(1, transa==N ? m : k)` 或 `ldb < max(1, transb==N ? k : n)` 或 `ldc < max(1, m)` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 5 | `batchCount < 0` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 6 | `alpha == nullptr \|\| beta == nullptr` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 7 | `batchCount == 0 \|\| m == 0 \|\| n == 0` | 直接返回 `ACLBLAS_STATUS_SUCCESS`，允许 `Aarray`/`Barray`/`Carray` 为 `nullptr`，不启动 kernel |
| 8 | `Carray == nullptr` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 9 | `k == 0 \|\| alpha == 0` | 允许 `Aarray`/`Barray` 为 `nullptr`：若 `beta == 1` 直接返回 `SUCCESS`，否则执行纯缩放/清零 `C[i] = beta * C[i]` |
| 10 | `Aarray == nullptr \|\| Barray == nullptr` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |

- `aclblasHgemmBatched` 判定 `alpha == 0`、`beta == 0`、`beta == 1` 时，按 IEEE FP16 位模式解析（兼容 `+0.0h` 与 `-0.0h` 均视为 0，仅 `0x3C00` 视为 `1.0h`）。
- Host 不对 Device 指针数组内部元素逐项解引用扫描；指针元素非空与 `C[i]` 互不重叠由调用方保证。

### 2.3 任务拆解

| 模块 | 主要工作 |
| --- | --- |
| Host 接口与调度 | S/H 公共参数校验、FP16 标量解码、平台 AIC/AIV 核数查询、按 `(m,n,k,batchCount)` 选择最优 kernel 模板与 tiling 参数 |
| Cube 主力路径 | Atlas A2/A3 AIC+AIV 协同（`__mix__`）矩阵乘：L1/L0A/L0B 分块搬运、Cube 乘加（H 为原生 FP16→FP32 累加；S 保证 FP32 精度不退化）、GM 中转至 AIV 执行 epilogue |
| Vector 轻量路径 | 超小矩阵大批次（如 `1×1×1`、`batchCount` 达 65536）、瘦长矩阵及 `k=0`/`alpha=0` 纯缩放的纯 AIV 批处理路径 |
| 测试与自验层 | `test/gemm_batched/sgemm_batched/arch22/` 复用统一 GTest 工程按 `op` 分派，覆盖 1000 条精度与 200 条性能用例 |
| 文档与交付层 | 设计文档、`blas/gemm_batched/README.md` 更新、`task_submission` 自测材料与代码 PR |

## 三、详细设计（required）

### 3.1 数学定义与列主序矩阵转置映射

列主序存储下，将原计算 $C_i = \alpha \operatorname{op}(A_i) \operatorname{op}(B_i) + \beta C_i$（$C_i$ 为列主序 $m \times n$，物理步长 $ldc$）等价映射为行主序视角（转置恒等式 $C_i^T = \alpha \operatorname{op}(B_i)^T \operatorname{op}(A_i)^T + \beta C_i^T$）：

- 物理上列主序 $m \times n$（`ldc`）等价于行主序 $n \times m$（行步长 `ldc`）。
- 实数算子中 `OP_C` 与 `OP_T` 在 Host 归一化为 `isTransA` / `isTransB` 布尔标志，所有 9 种枚举组合收敛为 4 种真实布局模式（NN / NT / TN / TT）。
- 对第 $b$ 个 batch，核内从设备侧 `Aarray[b]`、`Barray[b]`、`Carray[b]` 读取 64 位设备指针，随后以 64 位偏移 `col * ld + row` 访问矩阵元素，防止超大 `ld` 下整型溢出。

### 3.2 多维分型路由与精度保障策略

面对从 `1×1×1, batch=65536` 到 `4096×4096×4096, batch=1` 跨越 9 个数量级的形状空间，单一 kernel 无法兼顾延迟与算力利用率。本设计在 Host 侧基于 `(m, n, k, batchCount)` 与平台硬件参数实施四档路由：

1. **纯缩放 / 清零快速路径（`k == 0 || alpha == 0`）**：
   - `beta == 1` 直接在 Host 返回；否则下发纯 AIV kernel，按 `(batchCount, tile_m, tile_n)` 切分，直接执行 `C[i] = 0`（`beta == 0` 不读旧 `C`）或 `C[i] = beta * C[i]`（FP16 先转 FP32 缩放再四舍五入回 FP16）。
2. **超大批量小矩阵路径（如 `m, n, k <= 32` 且 `batchCount` 较大）**：
   - 规避 AIC/AIV 混合启动及 Cube 16×16 填充浪费：由纯 AIV 核直接以 batch 为粒度并行，每个 AIV 核一次批量预取连续 `P` 个（如 `P = 64`）指针表项至 UB，降低指针数组随机读延迟，连续完成小矩阵乘加与写回。
   - 对于极小形状（如 `1×1×1, batch=65536`），在单次 kernel 内以每核处理上千个 batch 的方式彻底消除核启动瓶颈。
3. **中等矩阵双维并行路径（Cube 批间+块内联合切分）**：
   - 令单矩阵输出切块数为 $T_m \times T_n = \lceil m / M_{\text{tile}} \rceil \times \lceil n / N_{\text{tile}} \rceil$，全局任务总数为 $G = \text{batchCount} \times T_m \times T_n$。
   - 将 $G$ 个逻辑块均匀映射到全部可用 AIC 核（如 910B3 为 20/24 AIC），通过 `taskId` 反解 `(batchIdx, tileM, tileN)`；对同 batch 连续 tile 优先聚簇调度以提高 L2 Cache 复用率。
4. **大矩阵高吞吐 Cube 路径（含 `4095³ / 4096³` 立方用例）**：
   - 采用 Swizzle/Z-order 块调度提升 L2 命中率，沿 $K$ 维以 `K_tile` 流水推进，开启 L1→L0A/L0B 双缓冲与 L0C 累加器 Ping-Pong；针对 `m, n, k` 非 16 对齐（如 `4095`、`1023`）采用尾块零填充加载 + 精确边界写回，严禁写越界或修改 `ldc` padding。

**FP32 精度关键保障（针对 Atlas A2/A3 `DAV_2201`）**：
- `aclblasHgemmBatched`：输入 FP16 直接送入 Cube 执行 `FP16 × FP16 -> FP32` 累加，在 AIV epilogue 以 FP32 执行 `alpha * acc + beta * C_fp32`，最后按 IEEE round-to-nearest 转回 FP16（`aclblasHalf`）。
- `aclblasSgemmBatched`：由于 Atlas A2/A3 的 `HF32` 模式仅有 10-bit 尾数，在 `[-5, 5]` 均匀分布和大 $K$ 累加下无法稳定满足 `rtol = atol = 2^-13` 与 `max_abs_error <= 1e-2` 要求；因此 S 路径绝不依赖单路 HF32 截断，而是采用 **原生 FP32 精确路径 / 双 FP16 误差补偿分解（Hi+Lo Split，在 Cube 上保持完整 FP32 有效尾数精度）+ FP32 Vector 累加**，在确保全部 500 条 FP32 用例稳定过线的同时释放 Cube 算力（小矩阵与窄维可直走精确 FP32 Vector/FMA 路径）。

### 3.3 总体实现架构

```mermaid
flowchart TD
    A["aclblasSgemmBatched / HgemmBatched Host"] --> B["按 §2.5 校验结构参数与指针数组本体"]
    B --> C{"batchCount==0 || m==0 || n==0?"}
    C -->|是| D["返回 SUCCESS"]
    C -->|否| E{"k==0 || alpha==0?"}
    E -->|是| F["beta==1 返回 / 否则下发纯缩放 AIV Kernel"]
    E -->|否| G["依据 dtype、m/n/k、batchCount 计算 Tiling"]
    G --> H{"问题规模档位"}
    H -->|极小矩阵大批次| I["纯 AIV 指针批预取 + 批并行路径"]
    H -->|中小/大矩阵| J["AIC/AIV 混合路径：batch×Tm×Tn 扁平调度"]
    J --> K["Cube K-loop 累加 + GM 中转 Workspace + AIV Epilogue"]
    K --> L["按 m×n 逻辑边界精确写回 Carray[b]，保护 ldc padding"]
```

计划新增/完善以下文件：

```text
blas/gemm_batched/arch22/sgemm_hgemm_batched_tiling_data.h
blas/gemm_batched/arch22/sgemm_hgemm_batched_host.cpp
blas/gemm_batched/arch22/sgemm_batched_kernel.cpp
blas/gemm_batched/arch22/hgemm_batched_kernel.cpp
blas/gemm_batched/arch22/gemm_batched_common_kernel.h
test/gemm_batched/sgemm_batched/arch22/sgemm_batched_test.cpp
test/gemm_batched/sgemm_batched/arch22/sgemm_batched_test.csv
test/gemm_batched/sgemm_batched/arch22/sgemm_batched_npu_wrapper.h
```

同时在 `test/gemm_batched/sgemm_batched/CMakeLists.txt` 注册 `arch22` 目标，并更新 `blas/gemm_batched/README.md`。

#### 3.3.1 Host 侧设计

1. 共享公共校验函数完成 `handle`、`transa`/`transb`、`m`/`n`/`k`、`lda`/`ldb`/`ldc`、`batchCount`、`alpha`/`beta` 与指针数组本体判空。
2. 对 `aclblasHgemmBatched` 使用纯位运算工具函数将 `aclblasHalf`（`uint16_t`）精确转为 `float`（正确处理次正规数、最大有限值 `±65504`、`Inf`/`NaN`、`±0.0h`）用于快速判断和 epilogue 缩放。
3. 查询当前平台 AIC 核数、AIV 核数、L1/L0/UB 容量，计算 tiling 参数；当采用 AIC+AIV 协同且需 GM 中转缓冲（Atlas A2/A3 `DAV_2201` 无 L0C→UB 直通通路，需经 GM 中转）时，按活跃 AIC 核数 × 单核 tile 大小从 handle 管理缓冲申请临时 workspace。
4. 异步发射 kernel 并检查返回状态码。

#### 3.3.2 Tiling 设计

| 字段 | 类型 | 用途 |
| --- | --- | --- |
| `aArrayAddr` / `bArrayAddr` / `cArrayAddr` / `wsAddr` | `uint64_t` | Device 指针数组与 CV 中转 workspace 地址 |
| `m` / `n` / `k` / `lda` / `ldb` / `ldc` / `batchCount` | `int32_t` | 矩阵尺寸、前导维度与批次数 |
| `transA` / `transB` / `dtypeMode` / `routeMode` | `int32_t` | 归一化转置标志、S/H 区分、执行路由 |
| `alphaF32` / `betaF32` / `betaIsZero` | `float` / `int32_t` | FP32 标量值与不读旧 `C` 标志 |
| `tileM` / `tileN` / `tileK` / `swizzleN` | `int32_t` | Cube/Vector 分块尺寸与 L2 Swizzle 宽度 |
| `tilesM` / `tilesN` / `totalTasks` / `usedBlocks` | `int64_t` | 扁平任务网格与活跃核数 |

#### 3.3.3 Kernel 侧分级策略

1. **AIC-AIV 协同数据流（`__mix__(1, 2)`，Atlas A2/A3 架构约束）**：
   - 在 `DAV_2201` 架构上，AIC（Cube）计算结果从 L0C 经 Fixpipe 写出至片外临时 GM workspace（`float32`），通过 `CrossCoreSetFlag` / `CrossCoreWaitFlag` 通知配对的两个 AIV 核；
   - AIV 将 workspace 分片搬入 UB，结合 `betaIsZero` 标志决定是否搬入 `C[b]` 旧值，在 UB 内完成 `alpha * acc + beta * C_old`（H 路径执行 FP32→FP16 舍入），再按 `m × n` 有效行列边界精准写回 `C[b]`；
   - 当 `alpha == 1 && beta == 0` 且 `ldc` 对齐满足 Fixpipe 条件时，评估启用 Cube Fixpipe 直写 GM 路径（配合 FP16 转换），省去一次 GM 往返，大幅提升中大矩阵性能！
2. **指针数组批预取**：核内按批次窗口一次 `DataCopy` 预取 32～64 个 `uint64_t` 设备指针到 UB，消除逐 batch 的小粒度标量 GM 读。
3. **非对齐与 padding 防护**：A/B 搬入越过 `m/n/k` 尾部的区域强制清零；C 写回严格限定 `row < m && col < n`，使用 `DataCopyPad` 保证 `ldc > m` 的填充元素绝对不被改写。

### 3.4 数据搬运与内存安全

1. `Aarray/Barray/Carray` 仅读取 `[0, batchCount)` 范围，不越界读取指针表。
2. 每个 batch 的 `C[i]` 区域仅修改逻辑 `m × n` 范围，`ldc > m` 时的 padding 区域通过单元测试哨兵值保护验证。
3. 指针数组元素及矩阵偏移全部以 `int64_t` 计算（`batch_ptr + (int64_t)col * ld + row`），防止 `4096 × (4096 + 64)` 等大矩阵与 padding 组合溢出。
4. `DAV_2201` 硬件缓冲预算：AIC 侧 L0C `<= 128 KB`（如 `tileM × tileN = 128 × 128 × 4B = 64 KB` 支持双缓冲），L1 合理分配 A/B 分块并保证不超出芯片 L1 容量；AIV 侧 UB `<= 160 KB`（留足系统保留区）。

### 3.5 精度策略

- **SgemmBatched（FP32）**：输入、中间乘加与输出均保持 FP32 等效精度，规避 HF32 10-bit 尾数导致的误差放大，确保大 $K$（至 `4096`）与均匀/正态输入满足 `rtol = atol = 2^-13`、`max_abs_error <= 1e-2` 或 `32 ULP`。
- **HgemmBatched（FP16）**：Cube 内部以 FP32 累加，epilogue 中将 `alpha`、`beta`、`C_old` 提升至 FP32 计算后再按 IEEE 754 round-to-nearest 收窄至 FP16；针对 FP16 次正规数、接近上限 `±65504`、`Inf`/`NaN` 按 IEEE 规则正确传播，不引入非法截断。
- `beta = 0` 时物理跳过 `C` 加载，`alpha = 0` 或 `k = 0` 时物理跳过 `A`/`B` 加载，避免 `0 * NaN = NaN`。

### 3.6 硬件资源使用

| 硬件资源 | 使用方式 | 瓶颈与优化重点 |
| --- | --- | --- |
| AIC（Cube 核） | 中大矩阵核心乘加，支持 `batch × Tm × Tn` 扁平调度 | `4096³` 等大用例为计算受限（Cube-bound），依靠双缓冲与 L2 Swizzle 提升 MFU |
| AIV（Vector 核） | Epilogue 缩放转换、超小矩阵大批次直算、纯缩放快路径 | 超大批次小矩阵（`batchCount=65536`）为调度与访存受限，靠指针批预取与纯 AIV 直算压低开销 |
| L1 / L0A / L0B / L0C（128 KB） | 矩阵分块缓存与 FP32 累加器 | L0C 双缓冲隐藏 Fixpipe 写回；合理选择 `tileM/tileN/tileK` 防 bank conflict |
| UB（192 KB） / GM | 指针数组缓存、Epilogue 计算与 AIC→AIV 中转 | `alpha=1, beta=0` 场景探索 Fixpipe 直写免去中转 GM 带宽开销 |

## 四、可维可测分析

### 4.1 测试环境与基准

| 项目 | 计划配置 |
| --- | --- |
| 目标硬件 | Atlas 800T A2（Ascend 910B3，正式性能测试设备）及 Atlas A3 |
| CANN 版本 | CANN 9.1.0 |
| 精度参考 | S 对标 Netlib `cblas_sgemm`（及 FP64 累加对照）；H 对标测试工程 FP64 累加→FP32→IEEE FP16 golden |
| 性能采集（正式） | `msprof op` 采集 kernel `Task Duration(us)`（warmup 5 + 10 有效样本平均）与 `gpu_ms` 做 kernel-to-kernel 对比 |
| 性能交叉验证 | GTest `[PERF] case=<name> ... avg_us=<val>` 配合 `verify_performance.py` 快速回归（非正式判据） |

### 4.2 精度验收

| 算子 | 精度档位 | `rtol` / `atol` | `required_matched_ratio` | `max_abs_error_limit` |
| --- | --- | --- | --- | --- |
| `aclblasSgemmBatched` | `FLOAT32` | $2^{-13}$ (`1.22e-4`) | $\ge 0.99$ | `1e-2` 或 `32 * ULP` |
| `aclblasHgemmBatched` | `FLOAT16` | $2^{-10}$ (`9.77e-4`) | $\ge 0.99$ | `1e-1` 或 `32 * ULP` |

两个算子均要求逐元素满足 `|actual - golden| <= atol + rtol * |golden|` 的比例 `>= 0.99` 且最大绝对误差不超限，且 `ldc` padding 哨兵值保持零改动。

### 4.3 性能目标

以下为任务包 `test_cases/sgemm_batched/gpu_baseline.csv`（100 条）与 `test_cases/hgemm_batched/gpu_baseline.csv`（100 条）的 GPU kernel-only 基线统计及正式验收门槛，**并非当前实测结果**：

| 算子 | 用例数 | 最小 `gpu_ms` | 中位 `gpu_ms` | 最大 `gpu_ms` | NPU 910B3 正式判据（`msprof op`） |
| --- | ---: | ---: | ---: | ---: | --- |
| `aclblasSgemmBatched` | 100 | `0.0086 ms` | `0.0713 ms` | `8.8079 ms` | 全部 `<= 1.25 * gpu_ms`（`>= 0.8x`） |
| `aclblasHgemmBatched` | 100 | `0.0099 ms` | `0.0204 ms` | `1.6636 ms` | 全部 `<= 1.25 * gpu_ms`（`>= 0.8x`） |

### 4.4 功能用例设计

任务包规定精度全量 1000 条（S 500 条 + H 500 条）、性能子集 200 条（S 100 条 + H 100 条，含约 12% 非默认 `alpha/beta`）：

| 测试类别 | 覆盖点 |
| --- | --- |
| 转置组合 | `transa × transb` 全 9 种组合，验证实数 `OP_C` 与 `OP_T` 结果一致 |
| 维度与批次 | `m,n,k ∈ {0..4096}`（含 `4095³`/`4096³`）；`batchCount ∈ {0,1,2,3,8,16,64,256,1024,4096,16384,65536}` |
| 前导维填充 | 紧凑下界与 `+1/+8/+64` padding，`ldc` 填充列设哨兵检测防误写 |
| 标量与特殊值 | `alpha,beta ∈ {0,1,-1,0.5,±1e4}`；`alpha=0` 且 `A/B` 含 `NaN`；`beta=0` 且 `C` 含 `NaN`；`k=0 && beta!=1` |
| FP16 边界 | 接近 `±65504` 上限、FP16 次正规数、`Inf`/`NaN` 传播验证 |
| 负向校验 | 空句柄、非法枚举、负 `m/n/k/batchCount`、非法 `lda/ldb/ldc`、空 `alpha/beta`、空指针数组 |

### 4.5 调试与定位能力

- Host 参数错误日志明确输出参数名、算子变体（S/H）与取值；Debug 开关可输出路由档位、`tileM/tileN/tileK` 与活跃核数。
- 借助 `msprof op` 区分 Cube 利用率、MTE2 带宽、Fixpipe 与 AIV Epilogue 耗时占比，针对小矩阵大批次与大立方矩阵独立调优。
- 分别输出 S 与 H 的精度误差直方图及与 FP64/Netlib 双口径差异说明。

### 4.6 兼容性与维护性

1. 复用 `include/cann_ops_blas.h`（L606/L616）已有声明，不修改现有 `cgemm_batched_*` 逻辑。
2. S 与 H 共享 Host 校验、指针数组预取与任务切分框架，仅按数据类型与 Cube 精度路径特化内核，代码结构清晰无冗余文件。

## 五、交付件与计划

| 阶段 | 交付内容 | 完成标准 |
| --- | --- | --- |
| 设计阶段 | 本设计文档与设计文档 PR | 社区评审通过并合入 `cann-ops-competitions` |
| 基础实现 | `blas/gemm_batched/arch22/` S/H Host 与多路径 Kernel | `build.sh --ops=sgemm_batched,hgemm_batched --soc=ascend910b3` 编译通过 |
| 精度自验 | `test/gemm_batched/sgemm_batched/arch22/` 1000 条全量测试 | S 500 条 + H 500 条精度与负向用例全部 PASS |
| 性能优化 | 小矩阵 AIV 批处理、大矩阵 Cube Swizzle 与 Fixpipe 优化 | 200 条性能用例 `msprof op` 全部达标（`<= 1.25x gpu_ms`） |
| 验收交付 | `task_submission/` 完整报告日志与 `cann/ops-blas` 合入 PR | 验收通过并合入主仓 |

## 六、风险与应对

| 风险 | 影响 | 应对措施 |
| --- | --- | --- |
| SgemmBatched 若误用 HF32 导致尾数截断 | 大 $K$ 或均匀分布下 FP32 误差超过 `2^-13` / `1e-2` | 采用精确 FP32 计算路径或 Hi+Lo 双 FP16 误差补偿分解，通过全量 500 条用例严格校验 |
| `batchCount = 65536` 小矩阵场景下发/取址瓶颈 | `gpu_ms` 仅 `~10 us`，Cube 启动与逐个解引用严重超时 | 路由至纯 AIV 路径并采用指针表块预取，彻底规避 Cube 启动与 CV 同步开销 |
| Atlas A2/A3 无 L0C→UB 直通导致中转写开销大 | 常规 `alpha=1, beta=0` 场景带宽浪费 | 对 `alpha=1, beta=0` 且对齐路径评估 Fixpipe 直写 GM，仅非平凡 `beta` 走 AIV Epilogue |
| 非 16 对齐尾块误写 `ldc` padding | 破坏调用方内存导致哨兵用例失败 | 写回阶段严格按 `m×n` 裁剪并使用 `DataCopyPad` 精确写回 |

## 七、评审检查项

- [ ] `aclblasSgemmBatched`（L606）与 `aclblasHgemmBatched`（L616）复用既有声明，未定义私有 API。
- [ ] 参数校验顺序与任务书 §2.5 一致，支持 `m/n/batchCount=0`、`k=0`、`alpha=0`、`beta=0` 全部退化语义。
- [ ] S 路径保障 FP32 精度不因 HF32 截断超差；H 路径在 FP32 内累加并按 IEEE 规则收窄回 FP16。
- [ ] 覆盖 `1×1×1, batchCount=65536` 与 `4095³/4096³` 极端形状，内存访问无越界且保护 `ldc` padding。
- [ ] S 与 H 共用 `test/gemm_batched/sgemm_batched/arch22/` 测试工程并按 `op` 列分派。
- [ ] `msprof op` 正式性能口径与 GTest `[PERF] avg_us` 辅助口径明确区分，无未测数据冒充实测。
