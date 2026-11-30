# aclblasCgemm3m 算子（Atlas A2/A3）设计文档

| 项目 | 内容 |
| --- | --- |
| 任务名称 | 11月社区任务-aclblasCgemm3m算子开发（A2/A3） |
| 任务编号 | 2026 年 11 月 25 日社区任务 |
| 贡献者目录 | `monoid1014` |
| 目标仓库 | `cann/ops-blas` |
| 目标架构 | Atlas A2/A3，`arch22`（`DAV_2201`） |
| CANN 版本 | 9.1.0 |
| 文档状态 | 设计阶段；功能、精度与性能数据待编码及真机验证 |

## 一、需求背景（required）

### 1.1 需求来源

本任务来自 2026 年 11 月 25 日 CANN 社区算子开发活动，目标是在 `cann/ops-blas` 仓库中实现 Atlas A2/A3（`arch22`）平台上的单精度复数三乘法通用矩阵乘算子 `aclblasCgemm3m`，对标 cuBLAS `cublasCgemm3m` 接口语义与性能指标。

- [任务详情页](https://www.hiascend.com/activities/task-center/details/cae74cb900484862a2b43b24c0f7d9d3)
- [任务讨论帖](https://gitcode.com/cann/ops-blas/discussions/93)
- [设计文档提交参考 PR #1960](https://gitcode.com/cann/cann-ops-competitions/pull/1960)
- [ops-blas 仓库](https://gitcode.com/cann/ops-blas)
- [Netlib CGEMM 参考语义](https://www.netlib.org/blas/cgemm.f)

设计文档提交路径：

```text
04_tasks/01_community-task-2026/tasklist/11-aclblasCgemm3m-A2A3/monoid1014/docs/design.md
```

算子实现与测试计划目录：

```text
blas/gemm/arch22/
test/gemm/cgemm3m/arch22/
```

> **目录红线**：严禁将实现放入 `blas/gemm3m/`（该目录为实数 `aclblasSgemm3m` 三矩阵沿 K 拼接接口专用，与复数 Gauss 3M 算子 `aclblasCgemm3m` 属于不同算子族）。

### 1.2 背景与价值

标准单精度复数矩阵乘（`CGEMM`）需要执行 4 次实数矩阵乘法（4M）。Gauss 3M 算法利用代数重组将复数矩阵乘转化为 **3 次实数矩阵乘法**，在理论上可减少 25% 的矩阵乘计算量，显著提高大规模复数矩阵乘（如电磁仿真、合成孔径雷达成像、大规模声学与量子态演化）的硬件吞吐效率：

$$
C \leftarrow \alpha \cdot \operatorname{op}(A) \cdot \operatorname{op}(B) + \beta \cdot C
$$

由于 3M 算法引入了实部与虚部的加减组合（$A_r + A_i$、$B_r + B_i$ 或 $B_i - B_r$），其浮点舍入路径与直接 4M 乘法存在差异，因此在实现上必须同时兼顾 **3 次实数乘的高效融合调度** 与 **中间抵消场景下的 FP32 数值精度控制**。

### 1.3 仓库现状

经核对上游 `cann/ops-blas` 仓库 `master` 分支：

- 公共头文件 `include/cann_ops_blas.h`（L584）已存在 `aclblasCgemm3m` 公开声明，与 `aclblasCgemm` 参数序列完全一致，本任务无需修改头文件。
- `blas/gemm/arch35/` 已有 `cgemm3m_host.cpp` 与 `cgemm3m_rounding_kernel.cpp` 的 Ascend 950PR 参考实现，`test/gemm/cgemm3m/arch35/` 已有对应测试与验证脚本，可参考其 3M 路径选择与缩放语义，不得直接照搬依赖 `arch35` 专属指令或直通通路的代码。
- `blas/gemm/arch22/` 当前仅有 `gemm_*`（`Sgemm`）与 `cgemm_*`（4M `Cgemm`），尚无 `aclblasCgemm3m` 实现；`test/gemm/cgemm3m/` 尚无 `arch22` 子目录，本任务需完整补齐。

### 1.4 接口定义

```cpp
aclblasStatus_t aclblasCgemm3m(
    aclblasHandle_t handle,
    aclblasOperation_t transa,
    aclblasOperation_t transb,
    int m, int n, int k,
    const aclblasComplex* alpha,
    const aclblasComplex* A, int lda,
    const aclblasComplex* B, int ldb,
    const aclblasComplex* beta,
    aclblasComplex* C, int ldc);
```

| 参数 | 输入/输出 | 类型 | 含义 |
| --- | --- | --- | --- |
| `handle` | 输入 | `aclblasHandle_t` | ops-blas 上下文句柄，携带 stream |
| `transa` / `transb` | 属性 | `aclblasOperation_t` | `{ACLBLAS_OP_N, ACLBLAS_OP_T, ACLBLAS_OP_C}`；`OP_C` 为共轭转置，`OP_T` 为非共轭转置 |
| `m` / `n` / `k` | 属性 | `int` | `op(A)` 为 `m×k`，`op(B)` 为 `k×n`，`C` 为 `m×n`，均 `>= 0` |
| `alpha` / `beta` | 输入 | `const aclblasComplex*` | Host 侧复数标量指针 |
| `A` / `B` | 输入 | `const aclblasComplex*` | Device 侧列主序复数矩阵 |
| `lda` / `ldb` | 属性 | `int` | `lda >= max(1, transa==N ? m : k)`，`ldb >= max(1, transb==N ? k : n)` |
| `C` | 原地输出 | `aclblasComplex*` | Device 侧列主序复数矩阵（`ldc×n`，逻辑 `m×n`），原地覆写 |
| `ldc` | 属性 | `int` | `ldc >= max(1, m)` |

## 二、需求分析（required）

### 2.1 功能需求

1. 完整支持单精度复数 `COMPLEX64`（`aclblasComplex`）的 Gauss 3M 通用矩阵乘计算。
2. 完整支持 `transa × transb` 全 9 种组合，严格区分 `OP_C`（共轭转置）与 `OP_T`（转置）。
3. 严格支持列主序 `lda/ldb/ldc` 填充布局，仅写回 `C` 的逻辑 `m × n` 区域，绝不篡改 `ldc` padding。
4. 完整覆盖 `m = 0` / `n = 0`（no-op）、`k = 0` 或 `alpha = (0,0)`（仅做 `C = beta * C`，不引用 `A`/`B`）、`beta = (0,0)`（不读旧 `C`，容忍旧 `C` 含 `NaN`）。
5. 覆盖纯实、纯虚、全零、一般复数四类输入及 `1×1×1` 至 `4095³ / 4096³` 规模，满足 `rtol = atol = 2^-13` 混合容差与 910B3 性能门槛。
6. 通过 `handle` 绑定 stream 异步下发。

### 2.2 参数校验与边界语义

| 校验序号 | 条件 | 返回状态码 / 处理方式 |
| --- | --- | --- |
| 1 | `handle == nullptr` | 返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| 2 | `transa` 或 `transb` 不在 `{OP_N, OP_T, OP_C}` | 返回 `ACLBLAS_STATUS_INVALID_ENUM` |
| 3 | `m < 0 \|\| n < 0 \|\| k < 0` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 4 | `lda < max(1, transa==N ? m : k)` 或 `ldb < max(1, transb==N ? k : n)` 或 `ldc < max(1, m)` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 5 | `alpha == nullptr \|\| beta == nullptr` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 6 | `m == 0 \|\| n == 0` | 直接返回 `ACLBLAS_STATUS_SUCCESS`，允许 `A`/`B`/`C` 为 `nullptr` |
| 7 | `C == nullptr` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 8 | `k == 0 \|\| (alpha.r == 0 && alpha.i == 0)` | 允许 `A`/`B` 为 `nullptr`：若 `beta == (1,0)` 直接返回 `SUCCESS`，否则执行 `C = beta * C` |
| 9 | `A == nullptr \|\| B == nullptr` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |

- `C` 的可写区域与 `A`/`B` 的可读区域不重叠由调用方保证。
- 3M 路径选择（非融合 / 融合）仅由矩阵形状和硬件片上容量确定，严禁按测试编号或随机种子分派。

### 2.3 任务拆解

| 模块 | 主要工作 |
| --- | --- |
| Host 接口层 | 参数校验、quick return、平台 AIC/AIV/UB/L1 容量查询、3M 路径分型、workspace 规划与 kernel 发射 |
| 3M 分解与预处理 | 支持按形状选择片上即时解交织/求和（中小矩阵）或轻量 workspace 预打包 `Ar/Ai/(Ar+Ai)` 与 `Br/Bi/(Br+Bi)`（大矩阵复用） |
| 3M Cube 计算与组合 | 3 次实数矩阵乘（保持 FP32 有效精度）+ 实虚重构 + 复数 `alpha/beta` 缩放与重交织写回 |
| 测试与自验层 | `test/gemm/cgemm3m/arch22/` GTest 工程（注册于 `test/gemm/cgemm3m/CMakeLists.txt`），覆盖 1000 条精度与 200 条性能用例 |
| 文档与交付层 | 设计文档、`blas/gemm/README.md` 更新、`task_submission` 自测材料与主仓 PR |

## 三、详细设计（required）

### 3.1 数学定义与 Gauss 3M 双形式分解

令 $\tilde{A} = \operatorname{op}(A) = A_r + i A_i$（$m \times k$），$\tilde{B} = \operatorname{op}(B) = B_r + i B_i$（$k \times n$），其中共轭转置 `ACLBLAS_OP_C` 对应转置并对虚部取负（$A_i \leftarrow -A_i$ 或 $B_i \leftarrow -B_i$）。

Gauss 3M 提供两种代数等价的分解形式：

1. **标准非融合形式（对称平衡型）**：
   $$P_0 = A_r B_r, \qquad P_1 = A_i B_i, \qquad P_2 = (A_r + A_i)(B_r + B_i)$$
   $$\operatorname{Re}(\tilde{A}\tilde{B}) = P_0 - P_1, \qquad \operatorname{Im}(\tilde{A}\tilde{B}) = P_2 - P_0 - P_1$$
   特点：三个乘积形式高度对称；在纯实或纯虚矩阵输入时 $P_1 = 0$ 或 $P_0 = 0$，且中间和项 $(A_r + A_i)$ 只需在片上/缓冲形成 1 次即可复用于整行/整列所有输出块。
2. **融合形式（减少单边回写型）**：
   $$Q_0 = (A_r + A_i) B_r, \qquad Q_1 = A_r (B_i - B_r), \qquad Q_2 = A_i (B_r + B_i)$$
   $$\operatorname{Re}(\tilde{A}\tilde{B}) = Q_0 - Q_2, \qquad \operatorname{Im}(\tilde{A}\tilde{B}) = Q_0 + Q_1$$
   特点：$Q_0$ 同时贡献实部与虚部，可在单次块循环中直接复用 $Q_0$ 后累加 $-Q_2$ 与 $+Q_1$，降低 L0C/UB 中间寄存器占用；但两者在极端抵消场景下的 FP32 舍入行为不同，必须按各自公式严格分析误差与舍入边界。

完成复数积 $P = P_r + i P_i$ 后，执行复数缩放与旧值叠加：

$$
C_r^{\text{new}} = (\alpha_r P_r - \alpha_i P_i) + (\beta_r C_r - \beta_i C_i), \qquad C_i^{\text{new}} = (\alpha_r P_i + \alpha_i P_r) + (\beta_r C_i + \beta_i C_r)
$$

### 3.2 跨规模分层路由与单发射 3M 融合

为覆盖任务包中从 `gpu_ms = 0.0079 ms`（极小矩阵）到 `22.0393 ms`（`4096³` 复数立方）的跨度，设计三档执行路径：

1. **纯缩放快路径（`k == 0 || alpha == (0,0)`）**：
   - 仅启动纯 AIV 核，按 `m × n` 切分执行 `C = beta * C` 或清零（`beta == (0,0)` 不读旧 `C`），不读取 `A`、`B`。
2. **小矩阵单核/多核 AIV 直接 3M 融合路径**：
   - 当 $m, n, k$ 较小（如 $m \cdot n \cdot k$ 低于 Cube 起步阈值，对应 `gpu_ms` 最低 `7.9 us` 档位），在 AIV UB 内一次完成解交织、`OP_C` 虚部取反、3M 乘加与 Epilogue 写回，消除多次启动与 workspace 同步开销。
3. **中大矩阵 AIC/AIV 协同 3M 路径（`__mix__`）**：
   - **中规模单发射融合 3M**：将输出 $C$ 划分为 `tileM × tileN` 块，每个 AIC+2AIV 块组沿 $K$ 维同步消费 `Ar/Ai/(Ar+Ai)` 与 `Br/Bi/(Br+Bi)` 面板（由 AIV 在搬入/打包阶段就地构造并送入 L1/中转区），连续计算 $P_0, P_1, P_2$（或融合形式 $Q_0, Q_1, Q_2$），在 Epilogue 阶段合并实虚部并完成 `alpha/beta` 缩放写回 `C`，单次 kernel 完成全部计算。
   - **大规模高复用 3M（如 `m, n, k >= 512`，含 `4095³ / 4096³`）**：由于 $A$（`m×k`）与 $B$（`k×n`）会被复用于 $O(n / N_{\text{tile}})$ 和 $O(m / M_{\text{tile}})$ 个输出块，解交织与打包成本仅 $O(mk + kn)$，远小于 $O(mnk)$ 计算量。将 `A` 打包为连续 3 个实数面板 `[Ar, Ai, Ar+Ai]`（计入 `OP_C` 符号）、`B` 打包为 `[Br, Bi, Br+Bi]` 存入 handle 内部 workspace（总空间 $3(mk+kn)\cdot 4\text{ B}$，对 `4096³` 仅约 `402 MB`，远低于 A2/A3 64 GB HBM），随后 3 次实数矩阵乘均享受 100% 连续访问、零转置开销与最优 L2 Swizzle 命中率，最后在融合 Epilogue 中一次性由 $(P_0, P_1, P_2)$ 合成复数并应用 `alpha/beta` 写回 `C`。

### 3.3 总体实现架构

```mermaid
flowchart TD
    A["aclblasCgemm3m Host 入口"] --> B["参数校验与 m/n==0 快速返回"]
    B --> C{"k==0 或 alpha==(0,0)?"}
    C -->|是| D["纯缩放/清零 AIV Kernel"]
    C -->|否| E["按 m/n/k 与硬件容量选择 3M 路径"]
    E -->|小矩阵| F["纯 AIV 片上 3M 融合直算"]
    E -->|中等矩阵| G["单发射 AIC+AIV 融合 3M Kernel"]
    E -->|大矩阵| H["轻量 AIV 三面板打包（含 OP_C 共轭）"]
    H --> I["3 次高精度实数 Cube GEMM：P0 / P1 / P2"]
    I --> J["AIV 3M 重构 + 复数 alpha/beta Epilogue 写回 C"]
    G --> K["按 m×n 逻辑边界精确写回，保护 ldc padding"]
    J --> K
```

计划新增/完善以下文件：

```text
blas/gemm/arch22/cgemm3m_tiling_data.h
blas/gemm/arch22/cgemm3m_host.cpp
blas/gemm/arch22/cgemm3m_kernel.h
blas/gemm/arch22/cgemm3m_kernel.cpp
test/gemm/cgemm3m/arch22/cgemm3m_test.cpp
test/gemm/cgemm3m/arch22/cgemm3m_test.csv
test/gemm/cgemm3m/arch22/cgemm3m_npu_wrapper.h
```

同时在 `test/gemm/cgemm3m/CMakeLists.txt` 中注册 `arch22` 目标，并更新 `blas/gemm/README.md` 的 `aclblasCgemm3m` 章节。

#### 3.3.1 Host 侧设计

1. 完整实现 §2.2 校验顺序，严格区分 `ACLBLAS_STATUS_INVALID_ENUM`（非法 `transa/transb`）与 `ACLBLAS_STATUS_INVALID_VALUE`。
2. 解析 `transa`/`transb` 为 `(isTransA, isConjA)` 与 `(isTransB, isConjB)` 四元组。
3. 查询平台 AIC/AIV 核数与片上缓冲容量，根据 `m/n/k` 计算 3M 路由档位、块尺寸及所需临时 workspace 大小（通过 handle 托管内存分配，不改变公开接口）。
4. 在 `handle` 绑定 stream 上异步发射 kernel，并逐级校验发射状态码。

#### 3.3.2 Tiling 设计

| 字段 | 类型 | 用途 |
| --- | --- | --- |
| `aAddr` / `bAddr` / `cAddr` / `wsAddr` | `uint64_t` | GM 基地址与 3M 打包/中间结果缓冲地址 |
| `m` / `n` / `k` / `lda` / `ldb` / `ldc` | `int32_t` | 矩阵维度与列主序前导维度 |
| `isTransA` / `isConjA` / `isTransB` / `isConjB` | `int32_t` | 转置与共轭控制标志 |
| `alphaR` / `alphaI` / `betaR` / `betaI` | `float` | 复数标量分量 |
| `routeMode` / `form3m` / `betaIsZero` | `int32_t` | 规模档位、非融合/融合 3M 形态、绕过读 C 标志 |
| `tileM` / `tileN` / `tileK` / `splitK` / `swizzle` | `int32_t` | 分块与 L2 调度参数 |

#### 3.3.3 Kernel 侧分级策略

1. **三面板打包（含转置与共轭融合）**：单次读取 `A`（每个元素仅从 GM 读 1 次），在 UB 内完成 `Deinterleave`、`isConjA` 符号翻转、必要的块内转置，同时写出连续的 `Ar`、`Ai`、`Ar + Ai` 三个实数面板（`B` 同理），减少 `A/B` 重复访存。
2. **高精度实数矩阵乘内核**：3 次实数矩阵乘均保持完整 FP32 有效精度（规避 HF32 10-bit 尾数叠加 3M 加减放大误差的风险！），并在大矩阵下配合 L0C 双缓冲与 L2 Swizzle 保持高计算效率。
3. **3M 重构与 Epilogue 融合**：直接消费 `P0`、`P1`、`P2` 完成 `Re = P0 - P1`、`Im = P2 - P0 - P1`（或融合形式 `Re = Q0 - Q2`、`Im = Q0 + Q1`），紧接着在 UB 寄存器内完成复数 `alpha/beta` 线性组合并重交织写回 `C`，最小化 GM 读写次数。

### 3.4 数据搬运与内存安全

1. `A`、`B` 全程只读；非对齐尾块打包时补零至 16 对齐，确保不引入脏数据或 `NaN`。
2. `C` 写回阶段严格按 `row < m && col < n` 截断，结合 `DataCopyPad` 保证 `ldc > m` 的 padding 区域绝对不被写入。
3. 所有大矩阵与 workspace 偏移使用 `int64_t` 计算（`4096 × 4096 × 8B = 128 MB`，无 32 位溢出）。
4. 片上缓冲控制在 `DAV_2201` 硬件边界内（L0C ≤ 128 KB、UB ≤ 160 KB）。

### 3.5 精度策略

- **核心风险分析**：Gauss 3M 中计算 $(A_r + A_i)(B_r + B_i) - A_r B_r - A_i B_i$ 在实部与虚部符号相反、数值相近时容易产生有效位抵消（Catastrophic Cancellation）。
- **精度保障措施**：
  1. 绝不使用 HF32 或 FP16 近似计算 3 次实数矩阵乘；确保 3 次实数矩阵乘全程具备完整 FP32 有效尾数精度。
  2. 在打包形成 $A_r + A_i$ 与 $B_r + B_i$ 时严格以 `float32` 精确执行，并在 `Re = P0 - P1`、`Im = (P2 - P0) - P1` 的重构顺序与融合形式间进行真机全量 1000 用例精度对拍（含纯实、纯虚、全零、一般复数及极值交替场景），选择抵消误差更小的精确组合顺序。
  3. 参考 `arch35/cgemm3m_rounding_kernel.cpp` 的舍入边界分析经验，确保 1000 条精度用例（含 `4095³ / 4096³`）100% 满足 `rtol = atol = 2^-13`、`matched_ratio >= 0.99`、`max_abs_error <= 1e-2` 或 `32 * ULP`。

### 3.6 硬件资源使用

| 硬件资源 | 使用方式 | 瓶颈与优化重点 |
| --- | --- | --- |
| AIC（Cube 核） | 执行 3 次高精度实数矩阵乘（相对 4M 减少 25% 计算量） | 大矩阵为计算受限，需高 MFU + L2 Swizzle + 3M 减算红利才能跑赢 `cublasCgemm3m` |
| AIV（Vector 核） | 实虚解交织与 `Ar+Ai/Br+Bi` 打包、3M 重构 + 复数 Epilogue、小矩阵直算 | 控制打包与重构的总 GM 访存量，小矩阵纯 AIV 消除多次启动开销 |
| L1 / L0C（128 KB） / UB（192 KB） | 双缓冲分块与片上解交织 | 避免 L1 Bank Conflict 与 UB 溢出，保持流水饱满 |
| GM | 保存 `A/B/C` 与大矩阵 3M 打包缓冲 | 打包单读多写、Epilogue 融合重构，降低额外 GM 往返 |

## 四、可维可测分析

### 4.1 测试环境与基准

| 项目 | 计划配置 |
| --- | --- |
| 目标硬件 | Atlas 800T A2（Ascend 910B3，正式性能测试设备）及 Atlas A3 |
| CANN 版本 | CANN 9.1.0 |
| 精度参考 | Netlib `cblas_cgemm`（及测试工程 FP64 累加→complex64 参考），实部与虚部分别比对 |
| 性能采集（正式） | `msprof op` 采集 kernel `Task Duration(us)`（warmup 5 + 10 有效样本平均）与 `gpu_ms` 逐条对比 |
| 性能交叉验证 | GTest `[PERF] case=<name> ... avg_us=<val>` 配合 `verify_performance.py` 辅助回归 |

> 注：若大矩阵路径包含打包/计算/重构多个 kernel，正式验收须将单次 `aclblasCgemm3m` 调用对应的全部子 kernel `Task Duration` 求和后与 `gpu_ms` 对比（或通过单 kernel 融合保证单一 Task Duration），绝不遗漏任何前置/后置 kernel 耗时。

### 4.2 精度验收

| 指标 | 要求（`COMPLEX64` 实部/虚部均按 `FLOAT32` 分量独立判定） |
| --- | --- |
| `rtol` / `atol` | $2^{-13} \approx 1.2207 \times 10^{-4}$ |
| `required_matched_ratio` | $\ge 0.99$ |
| `max_abs_error_limit` | $\le 10^{-2}$ 或 $\le 32 \times \text{ULP}$ |
| 附加一致性 | 不要求与 `cblas_cgemm` 逐位一致；`ldc` padding 不被改写；`OP_C` 与 `OP_T` 在非对称复数矩阵上结果不同 |

### 4.3 性能目标

以下为任务包 `test_cases/gpu_baseline.csv`（200 条用例，GPU kernel-only 耗时）的统计特征与正式验收门槛，**并非当前实测结果**：

| 指标 | 任务包基线统计（200 条 `gpu_ms`） | NPU 910B3 正式目标（`msprof op`） |
| --- | --- | --- |
| 最小 `gpu_ms` | `0.0079 ms`（`7.9 us`） | `<= 9.88 us` |
| 中位 `gpu_ms` | `0.2529 ms`（`252.9 us`） | `<= 316.1 us` |
| 最大 `gpu_ms` | `22.0393 ms`（`22.04 ms`） | `<= 27.55 ms` |
| 正式通过判据 | 逐条对比 `gpu_baseline.csv`（基线键含 `alpha`/`beta`） | 全部 200 条用例满足 `NPU_kernel_ms <= 1.25 * gpu_ms`（即 `>= 0.8x` GPU kernel 性能） |

### 4.4 功能用例设计

任务包规定精度全量 1000 条 + 性能子集 200 条（含约 12% 非默认 `alpha/beta`）：

| 测试类别 | 覆盖点 |
| --- | --- |
| 转置与共轭 | `transa × transb` 全 9 种组合；非对称复数矩阵验证 `OP_C` 共轭转置与 `OP_T` 转置语义差异 |
| 复数类型全覆盖 | 实/虚全零、纯实、纯虚、一般复数四类输入；`[-5,5]` 均匀（50%）+ `N(0,1)` 正态（50%） |
| 规模与 padding | `m,n,k ∈ {0..4096}`（含 `4095³`/`4096³`）；`lda/ldb/ldc` 紧凑及 `+1/+8/+64` 填充与 `ldc` 哨兵保护 |
| 标量与边界 | `alpha/beta ∈ {(0,0),(1,0),(0,1),(-1,0),±1e4}`；`alpha=0` 且 `A/B` 为 `NaN`；`beta=0` 且 `C` 为 `NaN`；`k=0 && beta!=(1,0)` |
| 负向校验 | 空句柄、非法 `transa/transb`（`INVALID_ENUM`）、负 `m/n/k`、低于下界的 `lda/ldb/ldc`、空指针 |

### 4.5 调试与定位能力

- Host 参数错误日志清晰打印非法参数及取值；Debug 模式可打印 3M 路径模式（AIV 直算 / 单发射融合 / 面板打包）、`tileM/tileN/tileK` 与 workspace 字节数。
- 针对 3M 数值抵消问题，提供实/虚分量误差热区统计脚本，对照 `cblas_cgemm` 与 FP64 参考快速定界误差来源于实数乘还是加减重构。

### 4.6 兼容性与维护性

1. 复用 `include/cann_ops_blas.h`（L584）既有声明，不改动 `aclblasCgemm`（4M）或 `blas/gemm3m/`（实数 `aclblasSgemm3m`）。
2. `arch22` 实现完全隔离在 `blas/gemm/arch22/cgemm3m_*`，测试注册在 `test/gemm/cgemm3m/CMakeLists.txt` 的 `arch22` 分支下。

## 五、交付件与计划

| 阶段 | 交付内容 | 完成标准 |
| --- | --- | --- |
| 设计阶段 | 本设计文档与设计文档 PR | 社区评审通过并合入 `cann-ops-competitions` |
| 基础实现 | `blas/gemm/arch22/cgemm3m_*` Host/Tiling/Kernel | `build.sh --ops=cgemm3m --soc=ascend910b3` 编译通过 |
| 精度自验 | `test/gemm/cgemm3m/arch22/` 1000 条精度全量验证 | 实部/虚部 100% 满足 `rtol=atol=2^-13` 混合容差（含 4096³ 与极值） |
| 性能优化 | 3M 融合调度、小矩阵 AIV 快路径与大矩阵高精度 Cube 优化 | 200 条性能用例 `msprof op` 总耗时全部达标（`<= 1.25x gpu_ms`） |
| 验收交付 | `task_submission/` 完整报告日志与 `cann/ops-blas` PR | 通过社区验收并完成合入 |

## 六、风险与应对

| 风险 | 影响 | 应对措施 |
| --- | --- | --- |
| 3M 中间和差引起灾难性抵消导致 FP32 超差 | 极值或实虚异号相近用例超出 `max_abs_error_limit` | 严禁使用 HF32 近似，全程保持 FP32 有效尾数精度，并在两种 3M 形式间经全量 1000 用例实测择优 |
| 打包 + 3 次 GEMM + 重构多 kernel 串联导致中小用例超时 | `msprof op` 累加耗时在中小矩阵超出 `1.25x gpu_ms` | 对中小矩阵启用纯 AIV 或单发射融合 3M，仅在大矩阵高复用区开启面板预打包 |
| `OP_C` 共轭符号在形成 `Ar+Ai` 时位置弄反 | `OP_C` 用例结果全错 | 在打包/加载入口统一先施加 `conj`（虚部取反），再构造 `Ar+Ai` / `Br+Bi`，并用非对称复数矩阵单测校验 |
| 误将代码提交至 `blas/gemm3m/` | 目录归属违规被驳回 | 严格限定实现在 `blas/gemm/arch22/`、测试在 `test/gemm/cgemm3m/arch22/` |

## 七、评审检查项

- [ ] 复用 `include/cann_ops_blas.h`（L584）既有声明，未改动 `blas/gemm3m/` 与 `aclblasCgemm` 路径。
- [ ] 参数校验顺序与边界语义完整对齐任务书 §2.5。
- [ ] Gauss 3M 非融合/融合公式与 `OP_C` 共轭符号经手工与小矩阵验证无误。
- [ ] 全部 3 次实数矩阵乘保持 FP32 有效精度，无 HF32 截断风险。
- [ ] 若存在多子 kernel，性能统计口径明确为整次调用全部 kernel `Task Duration` 之和。
- [ ] 性能表明确区分目标基线与实测结果，测试目录注册在 `test/gemm/cgemm3m/arch22/`。
