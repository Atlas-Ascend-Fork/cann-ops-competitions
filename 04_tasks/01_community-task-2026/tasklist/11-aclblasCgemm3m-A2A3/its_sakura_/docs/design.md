# 一、需求背景

## 1.1 需求来源

本项目对应昇腾社区 11 月任务“aclblasCgemm3m算子开发（A2/A3）”，目标是在 Atlas A2 / Atlas A3 系列 NPU 上基于 `ops-blas` 开源仓实现单精度复数（`COMPLEX64`）三乘法通用矩阵乘算子 `aclblasCgemm3m`，与 cuBLAS `cublasCgemm3m` 的功能、参数语义及错误处理保持对齐。

- 任务中心地址：`https://www.hiascend.com/activities/task-center/details/cae74cb900484862a2b43b24c0f7d9d3`
- 正式任务书：`aclblasCgemm3m_AtlasA2_A3_task_doc.md`
- 任务书及测试附件：`https://www.hiascend.com/p/resource/202611/21b52bc81a1f43b0b5f59e0f337e9665.zip`（SHA-256：`244C35C216F0A75BBEAD9CE8FA2038955BB9E29C253D64AAB94EE1CAD338C53F`）

## 1.2 背景介绍

通用复数矩阵乘（CGEMM3M）计算：

$$C \leftarrow \alpha \cdot \operatorname{op}(A)\operatorname{op}(B) + \beta \cdot C$$

其中 $\operatorname{op}(A)$ 为 $m \times k$、$\operatorname{op}(B)$ 为 $k \times n$、$C$ 为 $m \times n$ 列主序复数矩阵。通过 Gauss 3M 算法将 1 次复数矩阵乘分解为 3 次实数矩阵乘，减少乘法次数并充分利用 Cube 实数矩阵乘算力。

### 1.2.1 aclblasCgemm3m 实现优化

`ops-blas` 仓采用句柄式（handle + stream）直调 Ascend C kernel 工程模式，不涉及 TBE、图信息库或 ACLNN executor：

- **arch35 参考实现**（`blas/gemm/arch35/cgemm3m_host.cpp`）：通过 `LaunchComplexGemm(..., true)` 复用复数 GEMM 框架并开启 3M 路径，支持融合与非融合 3M 分解。
- **arch22 适配目标**（`blas/gemm/arch22/`）：需在 `blas/gemm/arch22/`（**注意**：严禁放在实数 `blas/gemm3m/` 目录）中补齐 `aclblasCgemm3m` 的 A2/A3 实现与测试（`test/gemm/cgemm3m/arch22/`），包括：
  1. 严格区分 `ACLBLAS_OP_T`（非共轭转置）与 `ACLBLAS_OP_C`（共轭转置，虚部取反）；
  2. 结合 A2/A3 的 AI Core（AIC/AIV）架构与 UB/L1 容量，按形状选择融合或非融合 3M 路径，并将 3 次实数矩阵乘在融合流水或最小 workspace 下高效完成；
  3. 对齐 `m=0/n=0` quick return、`k=0` 或 `alpha=(0,0)` 时仅做 `C = beta * C`、`beta=(0,0)` 不读 `C` 旧值以及 `ldc` padding 写保护。

### 1.2.2 标杆算子现状分析

功能与性能标杆为 NVIDIA cuBLAS `cublasCgemm3m`，CPU 侧数学参考 golden 由 Netlib BLAS 3.10.0 `cblas_cgemm`（参考 `cgemm.f`）生成（3M 与直接复数乘法中间舍入不同，按 §3.2 混合容差判定）。

#### 1.2.2.1 标杆支持的数据类型和数据格式

| 对象 | 数据类型 | 存储位置与布局 | 逻辑规模与约束 |
| --- | --- | --- | --- |
| `alpha`、`beta` | `COMPLEX64` | Host 标量指针 | 各 1 个复数元素，只读 |
| `A` | `COMPLEX64` | Device 列主序矩阵 | `transa=N` 时 `lda×k`（`lda≥max(1,m)`），否则 `lda×m`（`lda≥max(1,k)`） |
| `B` | `COMPLEX64` | Device 列主序矩阵 | `transb=N` 时 `ldb×n`（`ldb≥max(1,k)`），否则 `ldb×k`（`ldb≥max(1,n)`） |
| `C` | `COMPLEX64` | Device 列主序矩阵，原地覆写 | `ldc×n`（`ldc≥max(1,m)`），仅写逻辑 `m×n` 区域 |

#### 1.2.2.2 标杆算子实现描述

Gauss 3M 提供两种代数等价分解（$A = A_r + i A_i$，$B = B_r + i B_i$）：
- **非融合路径**：$P_0 = \operatorname{op}(A_r)\operatorname{op}(B_r)$，$P_1 = \operatorname{op}(A_i)\operatorname{op}(B_i)$，$P_2 = (\operatorname{op}(A_r)+\operatorname{op}(A_i))(\operatorname{op}(B_r)+\operatorname{op}(B_i))$，结果为 $(P_0 - P_1) + i(P_2 - P_0 - P_1)$；
- **融合路径**：$P_0 = (\operatorname{op}(A_r)+\operatorname{op}(A_i))\operatorname{op}(B_r)$，$P_1 = \operatorname{op}(A_r)(\operatorname{op}(B_i)-\operatorname{op}(B_r))$，$P_2 = \operatorname{op}(A_i)(\operatorname{op}(B_r)+\operatorname{op}(B_i))$，结果为 $(P_0 - P_2) + i(P_0 + P_1)$。

当 `m == 0 || n == 0` 时直接返回；当 `k == 0 || alpha == (0,0)` 时不读取 `A`、`B`，仅按 `beta` 更新 `C`（`beta == (0,0)` 时直接清零且不读 `C` 旧值）。

#### 1.2.2.3 标杆算子实现流程图

```mermaid
flowchart TD
    A["入口：aclblasCgemm3m / cublasCgemm3m"] --> B{"结构参数是否合法？"}
    B -->|否| E["返回对应错误码"]
    B -->|是| C{"m==0 或 n==0？"}
    C -->|是| Z["Quick Return 成功返回"]
    C -->|否| D{"k==0 或 alpha==(0,0)？"}
    D -->|是| S["不读 A/B，仅执行 C = beta * C（beta=0 直接清零）"]
    D -->|否| F["按形状选择 3M 分解路径：拆分实虚部（OP_C 虚部取反）"]
    F --> G["执行 3 次实数矩阵乘 P0, P1, P2"]
    G --> H["组合复数结果并叠加 beta * C，写回逻辑 m×n 区域"]
    S --> Z
    H --> Z
```

# 二、需求分析

## 2.1 外部组件依赖

- **基础软件栈**：CANN 9.1.0，依赖 AscendCL（流管理与设备内存管理）及 Ascend C（AIC Cube 矩阵乘、AIV 实虚部拆分/合并/缩放、`TPipe`、`DataCopy`）。
- **验证与采集工具**：精度 golden 由 Netlib CBLAS `cblas_cgemm`（或 FP64 `cblas_zgemm` 收窄）生成，GTest 加载 CSV；正式性能通过 `msprof op` 采集 `Task Duration(us)`，与 `gpu_baseline.csv` 对比。

## 2.2 内部适配模块

| 模块路径 | 现有能力 | 本次设计适配重点 |
| --- | --- | --- |
| `include/cann_ops_blas.h` | 已声明 `aclblasCgemm3m`（L584） | 直接复用公开签名，不新增平行 API |
| `blas/gemm/arch35/cgemm3m_host.cpp` | arch35 3M 入口参考 | 参考参数校验、3M 分解与舍入策略（不直接复制不兼容 SDK 代码） |
| `blas/gemm/arch22/` | 已有 `cgemm_host.cpp` / `gemm_host.cpp` | 新增 `aclblasCgemm3m` 入口及 3M 拆分/Cube/合并 kernel 路径 |
| `test/gemm/cgemm3m/arch22/` | 需新建并注册构建目标 | 对接 1000 精度 + 200 性能 CSV、`OP_C` 复数验证、`ldc` padding 写保护 |

## 2.3 需求模块设计

### 2.3.1 Ascend C 算子原型

```cpp
aclblasStatus_t aclblasCgemm3m(
    aclblasHandle_t handle,
    aclblasOperation_t transa, aclblasOperation_t transb,
    int m, int n, int k,
    const aclblasComplex* alpha,
    const aclblasComplex* A, int lda,
    const aclblasComplex* B, int ldb,
    const aclblasComplex* beta,
    aclblasComplex* C, int ldc);
```

### 2.3.2 算子相关约束

Host 侧按任务书 §2.4–2.5 顺序校验，结构非法优先于 quick return：

| 顺序 | 检查条件 | 返回状态码 / 行为 |
| --- | --- | --- |
| 1 | `handle == nullptr` | `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| 2 | `transa` 或 `transb` 不在 `{OP_N, OP_T, OP_C}` | `ACLBLAS_STATUS_INVALID_ENUM` |
| 3 | `m < 0 \|\| n < 0 \|\| k < 0` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 4 | `lda < max(1, transa==N ? m : k)` 或 `ldb < max(1, transb==N ? k : n)` 或 `ldc < max(1, m)` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 5 | `alpha == nullptr \|\| beta == nullptr` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 6 | `m == 0 \|\| n == 0` | `ACLBLAS_STATUS_SUCCESS`（quick return，允许 `A`/`B`/`C` 为空） |
| 7 | `C == nullptr` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 8 | `k == 0 \|\| alpha == (0,0)` | 允许 `A`/`B` 为空，仅执行 `C = beta * C`（若 `beta == (1,0)` 则直接返回） |
| 9 | `A == nullptr \|\| B == nullptr` | `ACLBLAS_STATUS_INVALID_VALUE` |

# 三、需求详细设计

## 3.1 调用方式

调用方通过 `aclblasCreate` 与 `aclblasSetStream` 绑定流，传入设备侧矩阵 `A`、`B`、`C` 与 Host 侧 `COMPLEX64` 标量 `alpha`、`beta`。Host 完成校验与 tiling 后在 `handle->stream` 上异步下发 3M 阶段 kernel，调用方在读取 `C` 前需同步该流。

## 3.2 需求总体设计

### 3.2.1 Host 侧设计

#### 3.2.1.1 分核策略

查询可用 AIC/AIV 核数，将输出矩阵 $C$（$m \times n$）按 `baseM × baseN` 网格切分为多核任务，确保各核写回 `C` 的区域互不重叠；针对 `m`、`n` 非对齐及 `k` 较大场景结合 K 方向分块或双缓冲调度提升 Cube 利用率。

#### 3.2.1.2 数据分块和内存优化策略

- 依据 A2/A3 的 L1/L0/UB 容量确定实虚部预处理块与 `P0/P1/P2` 中间累加块大小，并利用 handle 的有效 workspace 存放 `Ar`/`Ai`/`Br`/`Bi`/`Ar+Ai`/`Br+Bi` 或中间实数矩阵乘结果；
- `C` 的 `ldc` padding 列仅跳过不写，防止越界覆盖测试哨兵。

#### 3.2.1.3 tilingKey 规划策略

通过共享 Tiling 结构体传递 `m`、`n`、`k`、`lda`、`ldb`、`ldc`、`transa`、`transb`、`alpha`、`beta` 及 `is3M`/路径标志；Kernel 据此选择常规 3M 路径或 `scale-only`（`k=0` 或 `alpha=0`）路径。

### 3.2.2 Kernel 侧设计

#### 3.2.2.1 Kernel 实现描述

1. **预处理阶段（AIV）**：将交错存储的复数 `A`、`B` 拆分为 `Ar`、`Ai` 与 `Br`、`Bi`；若 `transa == ACLBLAS_OP_C`（或 `transb == ACLBLAS_OP_C`），对对应矩阵虚部取负号（`-Ai` / `-Bi`）；并生成 `Ar+Ai`、`Br+Bi`（或融合路径所需的 `Bi-Br`）。
2. **Cube 计算阶段（AIC）**：按 3M 公式执行 3 次 FP32 实数矩阵乘 `P0`、`P1`、`P2`（输入保持 FP32 精度）。
3. **后处理写回阶段（AIV）**：按 3M 公式组合实部与虚部，乘以复数 `alpha`；若 `beta == (0,0)` 直接写回而不读 `C` 旧值，否则叠加 `beta * C_old` 后按列主序写回逻辑 `m×n` 区域。

#### 3.2.2.2 Ascend C 实现流程图

```mermaid
flowchart TD
    A["Host 入口：按 §2.5 顺序校验参数"] --> B{"结构校验是否通过？"}
    B -->|否| E["返回对应错误码"]
    B -->|是| C{"m==0 或 n==0？"}
    C -->|是| Z["Quick Return 返回 SUCCESS"]
    C -->|否| D{"k==0 或 alpha==(0,0)？"}
    D -->|是| S["若 beta==(1,0) 直接返回；否则下发 C=beta*C 缩放"]
    D -->|否| F["AIV 拆分 A/B 实虚部并处理 OP_C 共轭"]
    F --> G["AIC 执行 3M 三次实数矩阵乘 P0, P1, P2"]
    G --> H["AIV 组合复数结果 + alpha/beta 缩放，仅写回逻辑 m×n"]
    S --> I["流同步后 C 结果可读"]
    H --> I
```

#### 3.2.2.3 与标杆流程的差异及原因

1. **3M 分解与舍入差异**：`cblas_cgemm` 采用直接 4 次实乘，而 `aclblasCgemm3m` 采用 3 次实乘，中间舍入不同，按任务书 §3.2 混合容差判定。
2. **枚举错误码约定**：非法 `transa`/`transb` 按 `ops-blas` 约定返回 `ACLBLAS_STATUS_INVALID_ENUM`。

## 3.3 支持硬件

| 硬件系列 | 架构代号 | 说明 |
| --- | --- | --- |
| Atlas A2 系列（含 Atlas 800T A2 / 910B3） | `arch22` | 正式精度与 `msprof op` 性能验收主设备 |
| Atlas A3 系列（含 Atlas 800T A3） | `arch22` | 同架构适配 |

## 3.4 算子约束限制

- 仅支持 `COMPLEX64`，`alpha`/`beta` 为 Host 指针；`C` 不可与 `A`/`B` 内存重叠。
- 不得把复数 `aclblasCgemm3m` 放入 `blas/gemm3m/`（该目录为实数 `aclblasSgemm3m`）。

# 四、特性交叉分析

| 交叉维度 | 重点验证场景与处理策略 |
| --- | --- |
| `OP_T` vs `OP_C` × 9 种组合 | 非对称复数矩阵全覆盖 `transa × transb`（9 组合），确保共轭与非共轭行为严格区分 |
| Quick Return × 空指针 | `m=0/n=0` 允许 `A/B/C` 为空；`k=0` 或 `alpha=(0,0)` 允许 `A/B` 为空但 `C` 必须非空 |
| `beta=(0,0)` × `NaN` & `ldc` padding | `beta=(0,0)` 且 `C` 含 `NaN` 不传染输出；`ldc > m` 时 padding 列哨兵逐字节不变 |
| 大尺寸立方矩阵 × 精度/性能 | 覆盖 `4095³` / `4096³` 规模下的误差累积与 Cube 吞吐 |

# 五、可维可测分析

## 5.1 精度标准/性能标准

- **用例规模**：精度全量 1000 条 + 性能子集 200 条（含 50% 均匀 `[-5, 5]` + 50% 正态 `N(0, 1)`、`Inf`/`NaN` 及纯实/纯虚/全零/一般复数）。
- **精度标准**：以 `cblas_cgemm`（或 `cblas_zgemm` 收窄）为 golden，实部/虚部分别比对，满足 `FLOAT32` 混合容差：`rtol = atol = 2^-13`、`matched_ratio >= 0.99`、`max_abs_error <= max(1e-2, 32*ULP)`。
- **性能标准**：在 Atlas 800T A2（910B3）上通过 `msprof op` 采集 `Task Duration(us)`（warmup 5 + 采样 10 取平均），要求单用例耗时 $\le 1.25 \times \text{gpu\_ms}$（达到 `gpu_baseline.csv` 0.8 倍以上）；GTest `[PERF] avg_us` 仅作辅助交叉验证。

## 5.2 兼容性分析

- 沿用 `include/cann_ops_blas.h`（L584）既有 `aclblasCgemm3m` 声明与 `ops-blas` 句柄流机制，与同族 `aclblasCgemm` 保持一致的接口规范与错误处理契约。
