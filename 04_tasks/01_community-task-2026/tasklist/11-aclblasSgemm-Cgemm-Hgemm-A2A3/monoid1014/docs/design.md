# aclblasSgemm / aclblasCgemm / aclblasHgemm 算子（Atlas A2/A3）设计文档

| 项目 | 内容 |
| --- | --- |
| 任务名称 | 11月社区任务-gemm类3个算子开发（A2/A3） |
| 任务编号 | 2026 年 11 月 25 日社区任务 |
| 贡献者目录 | `monoid1014` |
| 目标仓库 | `cann/ops-blas` |
| 目标架构 | Atlas A2/A3，`arch22`（`DAV_2201`） |
| CANN 版本 | 9.1.0 |
| 文档状态 | 设计阶段；功能、精度与性能数据待编码及真机验证 |

## 一、需求背景（required）

### 1.1 需求来源

本任务来自 2026 年 11 月 25 日 CANN 社区算子开发活动，目标是在 `cann/ops-blas` 仓库中完成 Atlas A2/A3（`arch22`）平台上三个基础单矩阵通用矩阵乘算子 `aclblasSgemm`（`FLOAT32`）、`aclblasCgemm`（`COMPLEX64`，直接复数乘加，非 3M）与 `aclblasHgemm`（`FLOAT16` / `aclblasHalf`）的设计、开发与全量自验，全面对标 cuBLAS `cublasSgemm` / `cublasCgemm` / `cublasHgemm`。

- [任务详情页](https://www.hiascend.com/activities/task-center/details/4b45f7b048224317a2ec62eab1e8df52)
- [任务讨论帖](https://gitcode.com/cann/ops-blas/discussions/92)
- [设计文档提交参考 PR #1960](https://gitcode.com/cann/cann-ops-competitions/pull/1960)
- [ops-blas 仓库](https://gitcode.com/cann/ops-blas)
- [Netlib SGEMM / CGEMM 参考语义](https://www.netlib.org/blas/cgemm.f)

设计文档提交路径：

```text
04_tasks/01_community-task-2026/tasklist/11-aclblasSgemm-Cgemm-Hgemm-A2A3/monoid1014/docs/design.md
```

算子实现与测试计划目录：

```text
blas/gemm/arch22/
test/gemm/arch22/
```

### 1.2 背景与价值

通用矩阵乘（GEMM）是 BLAS Level 3 的基石算子，也是科学计算、信号处理、量子仿真及 AI 推理的核心计算热点：

$$
C \leftarrow \alpha \cdot \operatorname{op}(A) \cdot \operatorname{op}(B) + \beta \cdot C
$$

本任务同步覆盖三种核心精度域：单精度实数 `Sgemm`、单精度复数 `Cgemm`（按直接复数乘法 $(a+bi)(c+di) = (ac - bd) + (ad + bc)i$ 计算，区别于 Gauss 3M 算法 `aclblasCgemm3m`）以及半精度实数 `Hgemm`。在 Atlas A2/A3 上统一补齐三者的接口、精度与高性能 `arch22` 实现，可为上层稠密求解器与通用科学计算提供完整的高吞吐基础算力。

### 1.3 仓库现状

经核对上游 `cann/ops-blas` 仓库 `master` 分支：

- 公共头文件 `include/cann_ops_blas.h` 已存在 `aclblasSgemm`（L575）与 `aclblasCgemm`（L579）声明，**尚无非批量 `aclblasHgemm` 声明**，本任务需按同族规范在 `include/cann_ops_blas.h` 中紧随 `aclblasCgemm` 之后新增 `aclblasHgemm` 公开声明。
- `blas/gemm/arch22/` 已有 `gemm_host.cpp`（`aclblasSgemm`）、`cgemm_host.cpp` 等基础文件，但尚未包含 `aclblasHgemm`，且三者需全面按 11 月 25 日任务书统一对齐边界校验、精度标准（1000 条）与 910B3 性能门槛（200 条 `<= 1.25x gpu_ms`）。
- `blas/gemm/arch35/` 已有 `gemm_host.cpp`、`cgemm_host.cpp`、`hgemm_host.cpp`、`hgemmStridedBatched_*` 等 Ascend 950PR 参考实现；`test/gemm/arch22/` 已有通用 `gemm_test.cpp` 与 `gemm_test.csv`，按任务书要求须直接在其基础上扩展，不新建 `test/gemm/sgemm/arch22/`。

### 1.4 接口定义

```cpp
aclblasStatus_t aclblasSgemm(
    aclblasHandle_t handle,
    aclblasOperation_t transa, aclblasOperation_t transb,
    int m, int n, int k,
    const float* alpha,
    const float* A, int lda,
    const float* B, int ldb,
    const float* beta,
    float* C, int ldc);

aclblasStatus_t aclblasCgemm(
    aclblasHandle_t handle,
    aclblasOperation_t transa, aclblasOperation_t transb,
    int m, int n, int k,
    const aclblasComplex* alpha,
    const aclblasComplex* A, int lda,
    const aclblasComplex* B, int ldb,
    const aclblasComplex* beta,
    aclblasComplex* C, int ldc);

// 新增公开声明（紧随 aclblasCgemm 之后）
aclblasStatus_t aclblasHgemm(
    aclblasHandle_t handle,
    aclblasOperation_t transa, aclblasOperation_t transb,
    int m, int n, int k,
    const aclblasHalf* alpha,
    const aclblasHalf* A, int lda,
    const aclblasHalf* B, int ldb,
    const aclblasHalf* beta,
    aclblasHalf* C, int ldc);
```

| 参数 | 输入/输出 | 类型（S / C / H） | 含义 |
| --- | --- | --- | --- |
| `handle` | 输入 | `aclblasHandle_t` | ops-blas 上下文句柄，携带 stream |
| `transa` / `transb` | 属性 | `aclblasOperation_t` | `{OP_N, OP_T, OP_C}`；C 中 `OP_C` 为共轭转置（区别于 `OP_T`）；S/H 中 `OP_C` 等价 `OP_T` |
| `m` / `n` / `k` | 属性 | `int` | 矩阵维度，`op(A)` 为 `m×k`，`op(B)` 为 `k×n`，`C` 为 `m×n`，均 `>= 0` |
| `alpha` / `beta` | 输入 | Host 标量指针 | S 为 `float`，C 为 `aclblasComplex`，H 为 `aclblasHalf` |
| `A` / `B` | 输入 | Device 矩阵指针 | 列主序存储，`A` 为 `lda×k`(N) 或 `lda×m`(T/C)，`B` 为 `ldb×n`(N) 或 `ldb×k`(T/C) |
| `lda` / `ldb` | 属性 | `int` | `lda >= max(1, transa==N ? m : k)`，`ldb >= max(1, transb==N ? k : n)` |
| `C` | 原地输出 | Device 矩阵指针 | 列主序存储，`ldc×n`（逻辑 `m×n`），原地覆写 |
| `ldc` | 属性 | `int` | `ldc >= max(1, m)` |

## 二、需求分析（required）

### 2.1 功能需求

1. 完整支持 `aclblasSgemm`（`FLOAT32`）、`aclblasCgemm`（`COMPLEX64`，直接 4M 复数乘法，严禁混入 3M 文件或路径）与 `aclblasHgemm`（`FLOAT16` / `aclblasHalf`）。
2. 支持 `transa × transb` 共 9 种组合：`aclblasCgemm` 准确区分 `ACLBLAS_OP_C`（共轭转置）与 `ACLBLAS_OP_T`（非共轭转置）；`Sgemm` / `Hgemm` 将 `OP_C` 等价视为 `OP_T`。
3. 严格保持列主序带填充语义，仅写回 `C` 的逻辑 `m × n` 区域，保护 `ldc` padding 列不被篡改。
4. 支持 `m = 0` / `n = 0` 合法 no-op、`k = 0` 或 `alpha = 0` 仅执行 `C = beta * C`（不读取 `A`/`B`）、`beta = 0` 不读取旧 `C`（容忍 `C` 含 `NaN`）。
5. 覆盖从 `1×1×1` 到 `4095³ / 4096³` 的广谱矩阵形态（方阵、瘦高、矮胖、向量外积/内积退化形态）。
6. 通过 `handle` 绑定的 stream 异步执行，不阻塞 Host。

### 2.2 参数校验与边界语义

按任务书 §2.5 校验顺序执行：

| 校验序号 | 条件 | 返回状态码 / 处理方式 |
| --- | --- | --- |
| 1 | `handle == nullptr` | 返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| 2 | `transa` 或 `transb` 不在 `{OP_N, OP_T, OP_C}` | 返回 `ACLBLAS_STATUS_INVALID_ENUM` |
| 3 | `m < 0 \|\| n < 0 \|\| k < 0` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 4 | `lda < max(1, transa==N ? m : k)` 或 `ldb < max(1, transb==N ? k : n)` 或 `ldc < max(1, m)` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 5 | `alpha == nullptr \|\| beta == nullptr` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 6 | `m == 0 \|\| n == 0` | 直接返回 `ACLBLAS_STATUS_SUCCESS`，允许 `A`/`B`/`C` 为 `nullptr` |
| 7 | `C == nullptr` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 8 | `k == 0 \|\| alpha == 0` | 允许 `A`/`B` 为 `nullptr`：若 `beta == 1` 返回 `SUCCESS`，否则执行 `C = beta * C` |
| 9 | `A == nullptr \|\| B == nullptr` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |

- `Cgemm` 中 `alpha == 0` 指 `alpha.real == 0.0f && alpha.imag == 0.0f`，`beta == 1` 指 `beta.real == 1.0f && beta.imag == 0.0f`。
- `Hgemm` 中标量判 0/1 按 IEEE FP16 位模式准确解析（`±0.0h` 视为 0，`0x3C00` 视为 1）。

### 2.3 任务拆解

| 模块 | 主要工作 |
| --- | --- |
| 公共声明 | 在 `include/cann_ops_blas.h` 新增 `aclblasHgemm` 函数声明（紧随 `aclblasCgemm`） |
| Host 公共框架 | 统一三算子参数校验、标量解析、quick return、平台硬件查询与按形状/dtype 路由 |
| Sgemm 路径 | 在现有 `arch22` `gemm_host.cpp` 基础上完善 FP32 精度保证与小/中/大（含 `4096³`）性能调优 |
| Cgemm 路径 | 直接 4M 复数乘加路径：实虚解交织（支持 `OP_C` 虚部取反）+ 4 次实数分块乘加融合 + 复数 `alpha/beta` Epilogue |
| Hgemm 路径 | 原生 FP16 Cube 高吞吐路径（FP32 累加 + FP32 Epilogue + IEEE FP16 舍入）与小矩阵 AIV 轻量路径 |
| 测试与自验层 | 扩展 `test/gemm/arch22/gemm_test.cpp` 与 `gemm_test.csv`，覆盖 1000 条精度与 200 条 910B3 性能用例 |

## 三、详细设计（required）

### 3.1 数学定义与三算子差异化路径

1. **实数 `Sgemm` / `Hgemm`**：
   $$C_{i,j} \leftarrow \alpha \sum_{p=0}^{k-1} \operatorname{op}(A)_{i,p}\operatorname{op}(B)_{p,j} + \beta C_{i,j}$$
   利用列主序到行主序的转置恒等式 $C^T = \alpha \operatorname{op}(B)^T \operatorname{op}(A)^T + \beta C^T$ 复用统一矩阵乘分块引擎，`OP_C` 归一化为 `OP_T`。
2. **直接复数 `Cgemm`（4M 算法，严禁混用 3M）**：
   记 $\operatorname{op}(A) = A_r + i A_i$、$\operatorname{op}(B) = B_r + i B_i$（其中若 `transa == OP_C`，则转置同时对虚部取反 $A_i \leftarrow -A_i$；`transb == OP_C` 同理 $B_i \leftarrow -B_i$），按标准 4M 复数乘展开：
   $$P_r = A_r B_r - A_i B_i, \qquad P_i = A_r B_i + A_i B_r$$
   随后在 Epilogue 中应用复数标量 $\alpha = \alpha_r + i\alpha_i$、$\beta = \beta_r + i\beta_i$：
   $$C_r^{\text{new}} = (\alpha_r P_r - \alpha_i P_i) + (\beta_r C_r - \beta_i C_i)$$
   $$C_i^{\text{new}} = (\alpha_r P_i + \alpha_i P_r) + (\beta_r C_i + \beta_i C_r)$$
   与 3M 相比，直接 4M 避免形成 $(A_r + A_i)$ 与 $(B_r + B_i)$ 和差项，在实虚部量级悬殊或大抵消场景下具有更优数值稳定性，且与 Netlib `cgemm` 数学结构严格一致。

### 3.2 核心计算与分块路由策略

针对 `gpu_baseline.csv` 中最小仅 `8.2 us`（极小矩阵）、最大达 `29.1 ms`（`4096³` 复数大矩阵）的巨大动态范围，设计三级分型策略：

1. **极小矩阵与退化形态快速路径（Pure AIV）**：
   - 当 $m \cdot n \cdot k$ 很小（如 $m, n \le 16$ 或 $k \le 8$）或 `k = 0` / `alpha = 0` 纯缩放时，直接启动轻量纯 AIV kernel，避免 Cube 16×16 填充浪费和 AIC/AIV 跨核同步延迟，压低小用例延迟至 `10 us` 级。
2. **中等与瘦长矩阵 Split-K 并行路径**：
   - 当 $T_m \times T_n$ 小于可用 AIC 核数而 $k$ 较大（如 $m = 32, n = 32, k = 4096$）时，沿 $K$ 维进行 `Split-K` 切分，使全部 AIC 核满载，再经极短的归约 Epilogue 汇总写入 `C`（Hgemm 归约保持在 FP32 域完成后再统一转 FP16，避免多次截断损精度）。
3. **大矩阵高吞吐 Cube 主路径（AIC + AIV `__mix__`）**：
   - **Hgemm**：原生 `FP16 × FP16 -> FP32` Cube `Mmad`，片上 `tileM × tileN` 取 `128 × 128`（或 `128 × 256` 依形状自适应），L2 侧采用 Z-order / Swizzle 块序提升权重复用；`alpha == 1 && beta == 0` 且满足对齐条件时优先走 Fixpipe 转换直写 GM，减少一次中转访存。
   - **Sgemm**：在 Atlas A2/A3 上严防 HF32 10-bit 尾数导致大 $K$ 精度超差，采用精度验证通过的 FP32 Cube 路径（或双 FP16 误差补偿分解 / 精确 FP32 累加路径）+ FP32 Epilogue，兼顾 `4096³` 吞吐与 `rtol = atol = 2^-13` 精度。
   - **Cgemm**：采用单次 kernel 内实虚片上/分块解交织（或预处理轻量分面 + 单发射 4M Cube 融合累加），利用 L0C 直接完成 $A_r B_r$ 累加与 $(-A_i) B_i$ 累加（同一 L0C 累加器即可直接得 $P_r$，另一累加或交替完成 $P_i$），减少中间大矩阵落盘流量，再在 AIV Epilogue 中一次性完成复数 `alpha/beta` 缩放与重交织写回 `C`。

### 3.3 总体实现架构

```mermaid
flowchart TD
    A["aclblasSgemm / Cgemm / Hgemm Host"] --> B["统一参数校验与 quick return"]
    B --> C{"k == 0 或 alpha == 0?"}
    C -->|是| D["纯缩放/清零 AIV Kernel"]
    C -->|否| E{"按算子类型与 (m,n,k) 路由"}
    E -->|Sgemm| F["FP32 精确 Cube/AIV 路径"]
    E -->|Hgemm| G["FP16 Cube→FP32 累加→FP16 Epilogue"]
    E -->|Cgemm| H["直接 4M 复数路径：OP_C 共轭处理 + 4 次实数乘累加 + 复数 Epilogue"]
    F --> I["按 m×n 逻辑边界精确写回，保护 ldc padding"]
    G --> I
    H --> I
```

计划新增/更新以下文件：

```text
include/cann_ops_blas.h              # 新增 aclblasHgemm 公开声明
blas/gemm/arch22/gemm_host.cpp       # 统一维护 Sgemm / 接入 Hgemm 与 Cgemm 入口
blas/gemm/arch22/hgemm_kernel.cpp    # 新增 Hgemm arch22 高性能 kernel
blas/gemm/arch22/hgemm_kernel.h
blas/gemm/arch22/cgemm_host.cpp      # 完善直接 4M Cgemm arch22 host
blas/gemm/arch22/cgemm_kernel.cpp    # 完善直接 4M Cgemm arch22 kernel
blas/gemm/arch22/cgemm_tiling_data.h
test/gemm/arch22/gemm_test.cpp       # 在既有通用测试工程上扩展 S/C/H 用例
test/gemm/arch22/gemm_test.csv
```

同时更新 `blas/gemm/README.md` 的三算子 Atlas A2/A3 支持说明。

#### 3.3.1 Host 侧设计

1. 三算子入口分别完成各自标量类型的解析与判零/判一，并复用统一的维度与前导维校验器。
2. 动态查询平台 AIC/AIV 核数与片上 L1/L0C/UB 容量，计算 `tileM/tileN/tileK`、`splitK` 与 Swizzle 步长。
3. 当启用 Split-K 或 Cgemm 分面/CV 中转 workspace 时，优先从 handle 托管内存申请，不修改用户接口。
4. 严格校验并透传 kernel 发射返回状态码。

#### 3.3.2 Tiling 设计

| 字段 | 类型 | 用途 |
| --- | --- | --- |
| `aAddr` / `bAddr` / `cAddr` / `wsAddr` | `uint64_t` | GM 矩阵基址与中转/Split-K workspace 地址 |
| `m` / `n` / `k` / `lda` / `ldb` / `ldc` | `int32_t` | 问题尺寸与列主序前导维度 |
| `transA` / `transB` / `conjA` / `conjB` | `int32_t` | 转置标志与 `Cgemm` 专属共轭标志 |
| `alphaR` / `alphaI` / `betaR` / `betaI` | `float` | 统一提升至 FP32 存储的标量实部/虚部 |
| `tileM` / `tileN` / `tileK` / `splitK` / `swizzle` | `int32_t` | 块划分、Split-K 因子与 L2 Swizzle 宽度 |
| `routeMode` / `betaIsZero` / `usedBlocks` | `int32_t` | 路由档位、绕过读 C 标志与活跃核数 |

#### 3.3.3 Kernel 侧分级策略

1. **Cgemm 直接 4M 融合累加**：在 L0C 内针对每个输出块 `(bm, bn)`，沿 $K$ 维连续推进，使 `acc_re` 同步累加 $A_r B_r$ 与 $(-A_i) B_i$、`acc_im` 同步累加 $A_r B_i$ 与 $A_i B_r$（通过 `conjA/conjB` 标志在解交织搬运至 L1 时就地翻转虚部符号），无需额外反转写回。
2. **Hgemm 高吞吐流水**：采用 `Mmad` 双缓冲流水，充分利用 Atlas A2/A3 Cube FP16 峰值算力；针对 `±65504` 与次正规数输入，由于 Cube 内部以 FP32 累加，可避免中间溢出，仅在最终写回前按 IEEE 规则转换回 FP16。
3. **Sgemm 精度兼顾优化**：小矩阵与窄维走纯 AIV FP32 FMA；中大矩阵走精度校准后的 Cube 路径，确保 `4096³` 吞吐达标的同时 100% 满足 FP32 混合容差。

### 3.4 数据搬运与内存安全

1. `A`、`B` 始终只读；尾块（`m/n/k` 非 16 倍数，如 `4095`、`1023`、`31`）在搬入 L1/UB 时严格做零填充（防止垃圾值污染乘加或引入 `NaN`）。
2. `C` 写回阶段严格按 `row < m && col < n` 边界掩码写出，确保 `ldc > m` 的 padding 列保持原始哨兵值。
3. 地址计算统一使用 `int64_t`，覆盖 `4096 × (4096 + 64)` 及复数 8 字节偏移无溢出。
4. `Cgemm` 严禁将任何代码放入 `cgemm3m` 相关文件，与 `aclblasCgemm3m` 完全解耦。

### 3.5 精度策略

- **Sgemm / Cgemm**：严格以 `FLOAT32` 精度域计算与累加，不降精至 FP16/HF32；`Cgemm` 实部与虚部分别满足 `FLOAT32` 混合容差，且在非对称复数矩阵上 `OP_C` 与 `OP_T` 产生准确可区分的结果。
- **Hgemm**：FP16 输入在 Cube 内以 FP32 累加，标量 `alpha/beta` 与 `C_old` 均在 FP32 下完成线性组合，最终一次性按 IEEE round-to-nearest 转回 FP16，避免中间重复舍入误差。
- 全部三算子在 `beta = 0` 时物理绕过读 `C`，在 `alpha = 0` 或 `k = 0` 时物理绕过读 `A`/`B`，满足 `Inf`/`NaN` 传播及无污染要求。

### 3.6 硬件资源使用

| 硬件资源 | 使用方式 | 瓶颈与优化重点 |
| --- | --- | --- |
| AIC（Cube 核） | 中大矩阵核心乘加（H 原生 FP16、S 精确 FP32 路径、C 直接 4M） | 大矩阵为强计算受限，通过 L2 Swizzle、K-loop 双缓冲与 Split-K 逼近峰值算力 |
| AIV（Vector 核） | Epilogue 复数/实数缩放、Cgemm 实虚解交织与重交织、极小矩阵直算 | 小矩阵受启动开销制约，纯 AIV 路径压缩延迟至 `10 us` 级；Cgemm 降低解交织/搬运开销 |
| L1 / L0A / L0B / L0C（128 KB） | 矩阵分块双缓冲与 FP32 累加器 | 控制 `tileM × tileN` 使 L0C 支持双缓冲（每块 `<= 64 KB`），隐藏 Fixpipe 写回 |
| UB（192 KB） / GM | Epilogue 计算、Split-K 归约与 CV 中转 | 合理复用缓冲，减少中间大矩阵往返 GM 带宽压力 |

## 四、可维可测分析

### 4.1 测试环境与基准

| 项目 | 计划配置 |
| --- | --- |
| 目标硬件 | Atlas 800T A2（Ascend 910B3，正式性能测试设备）及 Atlas A3 |
| CANN 版本 | CANN 9.1.0 |
| 精度参考 | S/C 对标 Netlib `cblas_sgemm`/`cblas_cgemm`（及 FP64 对照）；H 对标 FP64 累加→FP32→IEEE FP16 golden |
| 性能采集（正式） | `msprof op` 采集 kernel `Task Duration(us)`（warmup 5 + 10 有效样本平均）与 `gpu_ms` 逐条对比 |
| 性能交叉验证 | GTest `[PERF] case=<name> ... avg_us=<val>` 配合 `verify_performance.py` 快速回归 |

### 4.2 精度验收

| 算子 | 精度档位 | `rtol` / `atol` | `required_matched_ratio` | `max_abs_error_limit` |
| --- | --- | --- | --- | --- |
| `aclblasSgemm` | `FLOAT32` | $2^{-13}$ (`1.22e-4`) | $\ge 0.99$ | `1e-2` 或 `32 * ULP` |
| `aclblasCgemm` | `COMPLEX64`（实/虚按 `FLOAT32` 分量） | $2^{-13}$ (`1.22e-4`) | $\ge 0.99$ | `1e-2` 或 `32 * ULP` |
| `aclblasHgemm` | `FLOAT16` | $2^{-10}$ (`9.77e-4`) | $\ge 0.99$ | `1e-1` 或 `32 * ULP` |

### 4.3 性能目标

以下为任务包 3 个 `gpu_baseline.csv`（合计 200 条用例，GPU kernel-only 耗时）统计与正式验收门槛，**并非当前实测结果**：

| 算子 | 用例数 | 最小 `gpu_ms` | 中位 `gpu_ms` | 最大 `gpu_ms` | NPU 910B3 正式判据（`msprof op`） |
| --- | ---: | ---: | ---: | ---: | --- |
| `aclblasSgemm` | 67 | `0.0082 ms` | `0.0179 ms` | `8.8202 ms` | 全部 `<= 1.25 * gpu_ms`（`>= 0.8x`） |
| `aclblasCgemm` | 67 | `0.0085 ms` | `0.0268 ms` | `29.1271 ms` | 全部 `<= 1.25 * gpu_ms`（`>= 0.8x`） |
| `aclblasHgemm` | 66 | `0.0098 ms` | `0.0158 ms` | `1.6786 ms` | 全部 `<= 1.25 * gpu_ms`（`>= 0.8x`） |

### 4.4 功能用例设计

任务包规定精度全量 1000 条（约 S 333 / C 333 / H 334 条）与性能子集 200 条（67 / 67 / 66 条，含约 12% 非默认 `alpha/beta`）：

| 测试类别 | 覆盖点 |
| --- | --- |
| 枚举全组合 | `transa × transb` 全 9 种组合；`Cgemm` 用非对称复数矩阵验证 `OP_C != OP_T`，S/H 验证 `OP_C == OP_T` |
| 尺寸与边界 | `m,n,k ∈ {0..4096}`（含 `4095³`/`4096³` 大立方与瘦长/退化矩阵） |
| 前导维填充 | 紧凑下界及 `+1/+8/+64` padding，`ldc` 填充列哨兵防误写验证 |
| 标量与特殊值 | `alpha=0` 且 `A/B` 含 `NaN`；`beta=0` 且 `C` 含 `NaN`；`k=0 && beta!=1`；H 覆盖 `±65504`、次正规数、`Inf`/`NaN` |
| 负向用例 | 空句柄、非法 `transa/transb`（`INVALID_ENUM`）、负 `m/n/k`、低于下界的 `lda/ldb/ldc`、空指针 |

### 4.5 调试与定位能力

- Host 参数检查输出具体算子名（S/C/H）与非法字段；Debug 模式可打印路由档位、Split-K 因子及块尺寸。
- 使用 `msprof op` 分算子分析 Cube 利用率（MFU）、L2 命中率与 Epilogue 耗时，定位中位仅 `15.8~26.8 us` 小中型用例的启动与搬运瓶颈。

### 4.6 兼容性与维护性

1. 仅新增 `aclblasHgemm` 公开声明，完全保留既有 `aclblasSgemm`（L575）与 `aclblasCgemm`（L579）签名。
2. 复用并扩展 `test/gemm/arch22/` 既有通用测试工程，不新建重复目录；不将 `Cgemm` 逻辑混入 `cgemm3m` 文件。

## 五、交付件与计划

| 阶段 | 交付内容 | 完成标准 |
| --- | --- | --- |
| 设计阶段 | 本设计文档与设计文档 PR | 社区评审通过并合入 `cann-ops-competitions` |
| 接口与基础实现 | `include/cann_ops_blas.h` 新增 `aclblasHgemm` + `blas/gemm/arch22/` 三算子实现 | `build.sh --ops=sgemm,cgemm,hgemm --soc=ascend910b3` 编译通过 |
| 精度自验 | `test/gemm/arch22/` 1000 条全量用例验证 | S/C/H 全部精度、边界、特殊值与负向用例 PASS |
| 性能优化 | 小矩阵纯 AIV、Split-K、L2 Swizzle 与 4M 融合调优 | 200 条性能用例 `msprof op` 全部达标（`<= 1.25x gpu_ms`） |
| 验收交付 | `task_submission/` 完整报告日志与 `cann/ops-blas` PR | 通过社区验收并完成主仓合入 |

## 六、风险与应对

| 风险 | 影响 | 应对措施 |
| --- | --- | --- |
| 三算子中位 `gpu_ms` 仅 `15.8~26.8 us` | 小中型矩阵若走重型混合启动或预处理分面会明显超标 | 小矩阵走纯 AIV 直算，Cgemm 在单核内就地解交织，杜绝多 kernel 串联开销 |
| `aclblasHgemm` 公开声明需新增且须与全仓编译兼容 | 类型定义或头文件位置不规范会破坏其他架构构建 | 严格复用 `aclblasHalf` 并按 `cann_ops_blas.h` 风格紧随 `aclblasCgemm` 声明 |
| `Cgemm` 4M 实虚分面带来额外搬运带宽压力 | `4096³` 大矩阵（`29.1 ms`）可能被搬运拖慢 | 在 L1/UB 内边搬运边解交织并完成共轭取反，单次加载复用 L0C 累加，最小化 GM 流量 |
| `Sgemm` 大 $K$ 下精度与性能难以兼顾 | 降精则精度不达标，纯 Vector 则大矩阵性能不达标 | 采用精度校准的 Cube 精确路径 + AIV 小矩阵路径分层优化 |

## 七、评审检查项

- [ ] `include/cann_ops_blas.h` 保留既有 S/C 声明并按规范新增 `aclblasHgemm` 声明。
- [ ] `aclblasCgemm` 严格采用直接 4M 复数乘法，未与 `aclblasCgemm3m` 混用，且准确区分 `OP_C` 与 `OP_T`。
- [ ] 三算子参数校验顺序与边界语义均对齐任务书 §2.5，支持 `m/n/k=0`、`alpha=0`、`beta=0`。
- [ ] 复用 `test/gemm/arch22/` 测试工程扩展 S/C/H 全量 1000 精度 + 200 性能用例。
- [ ] `ldc` padding 写保护、FP16 极值与次正规数、`4095³/4096³` 大立方用例均纳入验证计划。
- [ ] 性能表严格标注为目标门槛，`msprof op` 与 GTest `[PERF] avg_us` 口径清晰隔离。
