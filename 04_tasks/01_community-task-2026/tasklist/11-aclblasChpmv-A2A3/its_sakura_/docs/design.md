# 一、需求背景

## 1.1 需求来源

本项目对应昇腾社区 11 月任务“aclblasChpmv算子开发（A2/A3）”，目标是在 Atlas A2 / Atlas A3 系列 NPU 上基于 `ops-blas` 开源仓实现单精度复数（`COMPLEX64`）Hermitian 压缩存储矩阵-向量乘算子 `aclblasChpmv`，与 cuBLAS `cublasChpmv` 的功能、参数语义及错误处理保持一致。

- 任务中心地址：`https://www.hiascend.com/activities/task-center/details/c596a05d90b9471683e41fcf4d026ae5`
- 正式任务书：`aclblasChpmv_AtlasA2_A3_task_doc.md`
- 任务书及测试附件：`https://www.hiascend.com/p/resource/202611/c07419f0566d426dacdcc1e3de6885c8.zip`（SHA-256：`0941CECCB5EBFE101BCD2585F1C05738F02E9A3335826E4C1F4233E24F5C3598`）

## 1.2 背景介绍

Hermitian 压缩矩阵-向量乘（HPMV）计算：

$$y \leftarrow \alpha A x + \beta y$$

其中 $A$ 为 $n \times n$ Hermitian 矩阵（$A = A^H$），按列主序紧致存储上三角或下三角的 $P = \frac{n(n+1)}{2}$ 个复数元素于 `AP` 中，对角元素虚部不被引用（按 `0.0f` 参与运算），另一半三角由共轭对称性隐含。

### 1.2.1 aclblasChpmv 实现优化

`ops-blas` 仓采用句柄式（handle + stream）直调 Ascend C kernel 工程模式，不涉及 TBE、图信息库或 ACLNN executor：

- **arch35 参考实现**（`blas/spmv/arch35/`）：提供 `aclblasChpmv` 的完整参考实现。
- **arch22 现有实现**（`blas/spmv/arch22/chpmv_host.cpp`、`chpmv_kernel.cpp`）：已基于两阶段方案（`chpmv_accum_kernel_do` 分核累加至 `workspace` + `chpmv_reduce_kernel_do` 归约写回 `y`，以及 `alpha=(0,0)` 时的 `chpmv_scale_kernel_do`）实现，但对照任务书仍需补齐以下关键点：
  1. **校验顺序对齐**：现有 `arch22/chpmv_host.cpp` 在 `n == 0` 时立即返回 `ACLBLAS_STATUS_SUCCESS`，跳过了 `uplo`/`incx`/`incy`/`alpha`/`beta` 校验；需按任务书 §2.5 将 `uplo`/`incx`/`incy`/`alpha`/`beta` 校验提前到 `n == 0` quick return 之前。
  2. **Host/Device 标量支持**：现有实现直接解引用 `*alpha` 和 `*beta`；需接入共享 helper `ReadScalarFromHostOrDevice`，以支持 Device 侧标量指针。
  3. **对角虚部忽略与性能调优**：确保主从两阶段或单阶段核函数均严格只取 `AP` 对角元素实部（忽略可能注入的非零/NaN 虚部），并在 `910B3` 上优化大尺寸 `n <= 8192` 的访存与 `workspace` 归约开销。

### 1.2.2 标杆算子现状分析

功能与性能标杆为 NVIDIA cuBLAS `cublasChpmv`，CPU 侧数值 golden 由 Netlib BLAS 3.10.0 `cblas_chpmv`（参考 `chpmv.f`）生成。

#### 1.2.2.1 标杆支持的数据类型和数据格式

| 对象 | 数据类型 | 存储位置与布局 | 逻辑规模与访问说明 |
| --- | --- | --- | --- |
| `alpha`、`beta` | `COMPLEX64`（2×FP32） | Host 或 Device 标量指针 | 各 1 个复数元素，只读 |
| `AP` | `COMPLEX64` | Device 一维列主序 packed 缓冲区 | $P = n(n+1)/2$ 个复数，只读，对角虚部忽略 |
| `x`、`y` | `COMPLEX64` | Device 一维连续/跨步缓冲区 | 逻辑长度 `n`，物理跨度 $1 + (n-1)\cdot|\text{inc}|$ |

#### 1.2.2.2 标杆算子实现描述

Netlib `chpmv.f` 首先校验 `UPLO`、`N`、`INCX`、`INCY`，非法参数交给 `XERBLA`。当 `N == 0` 或 `alpha == (0,0) && beta == (1,0)` 时直接返回。随后先按 `beta` 缩放 `y`（`beta == (0,0)` 时直接清零，不读取 `y` 旧值以阻断 `NaN` 传播）；若 `alpha != (0,0)`，则按列遍历 `AP`：对角元素只取实部乘以 `alpha * x[j]`，非对角元素同时贡献列方向 `temp1 * AP(i,j)` 与共轭行方向点积 `conj(AP(i,j)) * x[i]`，最终累加至 `y`。

#### 1.2.2.3 标杆算子实现流程图

```mermaid
flowchart TD
    A["入口：Netlib CHPMV"] --> B{"UPLO、N、INCX、INCY 是否合法？"}
    B -->|否| E["调用 XERBLA 并返回"]
    B -->|是| C{"N==0 或 (alpha==0 且 beta==1)？"}
    C -->|是| Z["直接返回（Quick Return）"]
    C -->|否| D["按 beta 缩放或清零 y（beta=0 不读 y 旧值）"]
    D --> F{"alpha == (0,0)？"}
    F -->|是| Z
    F -->|否| G["逐列遍历 j=0..n-1：对角取实部，非对角计算列累加与共轭点积"]
    G --> H["写回 y 并返回"]
```

# 二、需求分析

## 2.1 外部组件依赖

- **基础软件栈**：CANN 9.1.0，依赖 AscendCL（流管理、指针属性查询、D2H 拷贝）及 Ascend C（AIV 矢量计算、`TPipe`、`DataCopy` 等）。
- **验证与采集工具**：精度 golden 由 Netlib CBLAS 3.10.0 `cblas_chpmv`（`CblasColMajor`）生成，GTest 加载 CSV 执行；正式性能通过 `msprof op` 采集 `Task Duration(us)`，与 `gpu_baseline.csv` 对比。

## 2.2 内部适配模块

| 模块路径 | 现有能力 | 本次设计适配重点 |
| --- | --- | --- |
| `include/cann_ops_blas.h` | 已声明 `aclblasChpmv`（约 L161） | 复用公开 ABI，不新增平行接口 |
| `blas/common/helper/host_utils.h` | 提供 `ReadScalarFromHostOrDevice`、`GetAivCoreCount` | 复用以支持 Host/Device `alpha`/`beta` 标量读取 |
| `blas/spmv/arch22/chpmv_host.cpp` / `chpmv_tiling_data.h` | 已有两阶段 kernel 调度与 `scale` 分支 | 调整 `n == 0` 校验顺序、接入 `ReadScalarFromHostOrDevice`、核对大跨度溢出 |
| `blas/spmv/arch22/chpmv_kernel.h` / `chpmv_kernel.cpp` | 已有 `accum`/`reduce`/`scale` AIV kernel | 优化对角实部提取、负/大步长访问与两阶段归约效率 |
| `test/spmv/chpmv/arch22/` | 已有基础测试框架 | 对接 1000 精度 + 200 性能 CSV、`RANDOM_GAUSS_0_1` 与 `RANDOM_DIAG_IMAG` |

## 2.3 需求模块设计

### 2.3.1 Ascend C 算子原型

```cpp
aclblasStatus_t aclblasChpmv(
    aclblasHandle_t handle,
    aclblasFillMode_t uplo,
    int n,
    const aclblasComplex* alpha,
    const aclblasComplex* AP,
    const aclblasComplex* x, int incx,
    const aclblasComplex* beta,
    aclblasComplex* y, int incy);
```

### 2.3.2 算子相关约束

Host 入口严格按任务书 §2.5 校验顺序执行：

| 顺序 | 检查条件 | 返回状态码 / 行为 |
| --- | --- | --- |
| 1 | `handle == nullptr` | `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| 2 | `n < 0` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 3 | `uplo != ACLBLAS_UPPER && uplo != ACLBLAS_LOWER` | `ACLBLAS_STATUS_INVALID_ENUM` |
| 4 | `incx == 0 \|\| incy == 0 \|\| incx == INT_MIN \|\| incy == INT_MIN` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 5 | `alpha == nullptr \|\| beta == nullptr` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 6 | `n == 0` | `ACLBLAS_STATUS_SUCCESS`（豁免 `AP`/`x`/`y` 判空，不启动 kernel） |
| 7 | `AP == nullptr \|\| x == nullptr \|\| y == nullptr` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 8 | 读取 `alpha`、`beta`：`alpha == (0,0) && beta == (1,0)` | `ACLBLAS_STATUS_SUCCESS`（不读 `AP`/`x`/`y`，不启动 kernel） |
| 9 | 物理跨度检查与核函数下发 | `alpha == (0,0)` 时仅下发 `scale`；否则下发两阶段计算 |

# 三、需求详细设计

## 3.1 调用方式

调用方创建句柄并经 `aclblasSetStream` 绑定流后传入参数。Host 在第 7 步判空通过后，调用 `ReadScalarFromHostOrDevice` 读取 `alpha` 与 `beta`（支持 Host 普通/页锁定指针及同流 Device 指针）。若 `alpha == (0,0)` 且 `beta == (1,0)` 直接返回；若 `alpha == (0,0)` 且 `beta != (1,0)` 下发单阶段 `chpmv_scale_kernel_do`；否则依次在同一 `stream` 上异步下发 `chpmv_accum_kernel_do` 与 `chpmv_reduce_kernel_do`。

## 3.2 需求总体设计

采用 0 基下标。`uplo == ACLBLAS_UPPER` 时列 $j$ 的 $A(i,j)$（$i \le j$）位于 `AP[i + j*(j+1)/2]`；`uplo == ACLBLAS_LOWER` 时列 $j$ 的 $A(i,j)$（$i \ge j$）位于 `AP[i + j*(2*n-j-1)/2]`。对角元素 $A(j,j)$ 仅读取实部，虚部强制按 `0.0f` 参与运算。

### 3.2.1 Host 侧设计

向量跨度按 `uint64_t` 计算 $V(d) = 1 + (n-1)\cdot|d|$，并检查 `AP` 长度 $P = n(n+1)/2$ 与向量跨度不溢出 `size_t`。

#### 3.2.1.1 分核策略

- **Accum 阶段**：查询可用 AIV 核数 `aivCoreNum` 与句柄默认工作区大小 `wsSize`（每核需 `bytesPerCore = CeilAlign(n, 8) * 2 * sizeof(float)`），取 `accumBlocks = min(n, aivCoreNum, maxWsCores)`，各核按列分配计算 $\alpha A x$ 的局部向量累加和并写入各自的 `workspace` 槽位，避免写 `y` 冲突。
- **Reduce / Scale 阶段**：按行 tile（`CHPMV_ARCH22_TILE_ROWS`）分核：`reduceBlocks = min(CeilDiv(n, tileRows), aivCoreNum)`，各核归约 `accumBlocks` 份局部结果并加上 $\beta y$ 后写回 `y`。

#### 3.2.1.2 数据分块和内存优化策略

- 核内 UB 缓冲按单核可用 UB 容量及对齐要求划分 `x`/`AP`/`y` 分块与 FP32 累加区，避免越界访问。
- 仅使用 handle 自带的 `EffectiveWorkspace` 存放 `accumBlocks` 份长度为 `nPad` 的复数中间向量，无需额外分配临时输出。

#### 3.2.1.3 tilingKey 规划策略

`ChpmvTilingData` 携带 `n`、`nPad`、`uplo`、`accumBlocks`、`reduceBlocks`、`tileRows`、`alphaReal`、`alphaImag`、`betaReal`、`betaImag`、`incx`、`incy`。Host 按 `alpha`/`beta` 特值直接选择 `scale-only` 或 `two-stage` 入口。

### 3.2.2 Kernel 侧设计

#### 3.2.2.1 Kernel 实现描述

1. **Accum Kernel**：遍历所负责的列 $j$，读取 `x[j]`（支持负步长与大步长），对非对角元素同时完成列向乘加与行向共轭点积；对角位置仅取 `AP` 实部（忽略输入非零/NaN 虚部）参与计算。
2. **Reduce Kernel**：汇总 `workspace` 中各核的部分和，若 `beta == (0,0)` 则直接写回累加结果而不读取 `y` 旧值；否则按复数乘法叠加 `beta * y` 后按 `incy` 写回 GM。
3. **Scale Kernel**：当 `alpha == (0,0)` 且 `beta != (1,0)` 时直接执行 `y = beta * y`（`beta == (0,0)` 时直接写 `0.0f`），完全跳过 `AP` 与 `x` 读取。

#### 3.2.2.2 Ascend C 实现流程图

```mermaid
flowchart TD
    A["Host 入口：按 §2.5 顺序校验参数"] --> B{"结构校验是否通过？"}
    B -->|否| E["返回对应错误码"]
    B -->|是| C{"n == 0？"}
    C -->|是| Z["Quick Return 返回 SUCCESS"]
    C -->|否| D{"AP/x/y 非空且 alpha/beta 读取成功？"}
    D -->|否| E
    D -->|是| F{"alpha==(0,0) 且 beta==(1,0)？"}
    F -->|是| Z
    F -->|否| G{"alpha == (0,0)？"}
    G -->|是| H["下发 chpmv_scale_kernel_do（beta=0 直接清零）"]
    G -->|否| I["下发 chpmv_accum_kernel_do 写 workspace"]
    I --> J["下发 chpmv_reduce_kernel_do 归约并叠加 beta*y"]
    H --> K["流同步后 y 结果可读"]
    J --> K
```

#### 3.2.2.3 与标杆流程的差异及原因

1. **两阶段并行归约**：Netlib `chpmv.f` 单线程就地累加 `y`；NPU 端若多核按列并行直接写同一 `y` 会发生写冲突，因此拆分为 `accum`（写各自 `workspace`）与 `reduce`（无冲突写回 `y`）两阶段。
2. **错误码与 Device 标量**：非法 `uplo` 返回 `ACLBLAS_STATUS_INVALID_ENUM`；支持 `alpha`/`beta` 位于 Device 侧。

## 3.3 支持硬件

| 硬件系列 | 架构代号 | 说明 |
| --- | --- | --- |
| Atlas A2 系列（含 Atlas 800T A2 / 910B3） | `arch22` | 正式精度与 `msprof op` 性能验收主设备 |
| Atlas A3 系列（含 Atlas 800T A3） | `arch22` | 同架构适配，运行时动态查询 AIV 核数 |

## 3.4 算子约束限制

- 仅支持 `COMPLEX64`（实部/虚部均为 `FLOAT32`），不支持广播与通用非连续视图。
- 调用方需确保 `y` 可写区域不与 `x`、`AP` 重叠，且句柄工作区足够容纳至少 1 个核的 `nPad` 复数缓冲。
- `beta=(0,0)` 时不读 `y` 旧值；`AP` 对角虚部输入非零或 NaN 时必须被忽略。

# 四、特性交叉分析

| 交叉维度 | 重点验证场景与处理策略 |
| --- | --- |
| 空阶 × 多重错误 | `n=0, uplo=999` 必须返回 `ACLBLAS_STATUS_INVALID_ENUM`；`n=0, incx=0` 返回 `INVALID_VALUE`；合法 `n=0` 允许 `AP/x/y` 为空 |
| `alpha=(0,0)` / `beta=(0,0)` × `NaN` | `alpha=(0,0), beta=(1,0)` 且 `x` 含 `NaN` 须直接成功且 `y` 逐字节不变；`beta=(0,0)` 且 `y` 含 `NaN` 不得传染输出 |
| 对角虚部非零 × `UPPER/LOWER` | 注入 `RANDOM_DIAG_IMAG` 验证计算时严格忽略对角虚部 |
| 大跨度与负步长 | `±1/±2/±3` 及 `{7,8,16,31,64,127}` 步长覆盖，核对物理孔洞与保护区不被破坏 |

# 五、可维可测分析

## 5.1 精度标准/性能标准

- **用例规模**：精度全量 1000 条 + 性能子集 200 条（`n` 覆盖 `0..8192`），输入含 50% 均匀 `[-5, 5]` + 50% 正态 `N(0, 1)`、`RANDOM_DIAG_IMAG` 及 `Inf`/`NaN`。
- **精度标准**：以 Netlib `cblas_chpmv`（`CblasColMajor`）为 golden，实部与虚部分别比对，满足 `FLOAT32` 混合容差标准：`rtol = atol = 2^-13`、`matched_ratio >= 0.99`、`max_abs_error <= max(1e-2, 32*ULP)`。
- **性能标准**：在 Atlas 800T A2（910B3）上通过 `msprof op` 采集 `Task Duration(us)`（warmup 5 次 + 有效采样 10 次取平均），要求单用例耗时 $\le 1.25 \times \text{gpu\_ms}$（达到 `gpu_baseline.csv` 0.8 倍以上）。`verify_performance.py` 仅作交叉验证。

## 5.2 兼容性分析

- 沿用 `include/cann_ops_blas.h` 既有 `aclblasChpmv` 公开签名与 `aclblasComplex` 定义。
- 将 `uplo`/`incx`/`incy`/`alpha`/`beta` 校验提前到 `n == 0` 之前并支持 Device 标量，完全对齐任务书与 cuBLAS 契约，不影响合法 Host 标量调用的既有行为。
