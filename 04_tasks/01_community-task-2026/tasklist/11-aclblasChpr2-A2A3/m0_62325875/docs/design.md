# aclblasChpr2（Atlas A2/A3）算子设计文档

# 一、需求背景（required）

## 1.1 需求来源

- **任务名称**：11月社区任务-aclblasChpr2算子开发（A2/A3）
- **任务详情页**：`https://www.hiascend.com/activities/task-center/details/7a1275ee6b654459957fc27c8dde32b0`
- **适配硬件**：Atlas A2/A3 系列产品（性能验收设备：Atlas 800T A2 (910B3)，架构标识 `arch22`）
- **CANN 版本**：CANN 9.1.0
- **目标代码仓**：`https://gitcode.com/cann/ops-blas`
  - 算子实现目录：`blas/spr2/arch22/`
  - 测试工程目录：`test/spr2/chpr2/arch22/`
- **任务书依据**：`aclblasChpr2_AtlasA2_A3_task_doc.md`（任务包 SHA-256：`aa7244b8284cef52a79ad050ba9044b12a61adcf0f0b131989cc9ea82b95a194`）

## 1.2 背景介绍

### 1.2.1 `aclblasChpr2` 算子实现优化背景

`aclblasChpr2` 是面向昇腾 NPU 的单精度复数（`COMPLEX64`，`aclblasComplex` 结构包含独立的实部与虚部 `float32` 分量）Hermitian 压缩存储（Packed Storage）秩-2 更新算子，属于 BLAS Level-2 基础线性代数接口，在数学定义与接口语义上对标 NVIDIA cuBLAS `cublasChpr2` 及 Netlib BLAS `chpr2`。

在 `ops-blas` 开源工程中：
1. 工程采用**句柄式 BLAS 接口 + Ascend C Kernel 直调**模式，由接口内部通过 `handle` 关联的 `aclrtStream` 异步下发 NPU Kernel，无需额外的中间调度框架。
2. 仓库公共头文件 `include/cann_ops_blas.h`（约 L515）已声明 `aclblasChpr2` 接口原型，且 `blas/spr2/arch35/` 与 `test/spr2/chpr2/arch35/` 已包含面向更高代架构（950PR）的参考实现与测试框架。
3. 本次设计针对 **Atlas A2/A3（`arch22`）** 补齐 `aclblasChpr2` 的 Host 参数校验、AIV 多核负载均衡 Tiling、UB 向量化计算 Kernel 以及基于 CSV/ATK 的全量精度与性能测试工程，并对齐最新的 9 步校验顺序、Device 指针模式及 Hermitian 对角虚部归零契约。

### 1.2.2 标杆算子现状分析

#### 1.2.2.1 标杆支持的数据类型、格式与参数语义

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 | dtype | 排布格式 | 维度（shape） | 值域范围 | 异常行为 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `handle` | 输入 | `ops-blas` 上下文句柄，携带绑定 `stream` 与指针模式 | scalar | - | - | - | 有效已创建句柄 | 为 `nullptr` 时返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| `uplo` | 属性 | `AP` 存储三角模式（上三角或下三角），另一半由共轭对称隐含 | attr | `int`（枚举） | - | - | `{ACLBLAS_UPPER, ACLBLAS_LOWER}` | 非法枚举返回 `ACLBLAS_STATUS_INVALID_ENUM` |
| `n` | 属性 | Hermitian 方阵 $A$ 的阶数 | attr | `int` | - | - | $n \ge 0$ | $n < 0$ 返回 `ACLBLAS_STATUS_INVALID_VALUE`；$n = 0$ 为合法 no-op |
| `alpha` | 输入 | 复数标量乘数 $\alpha$（支持 Host/Device 指针） | scalar | `COMPLEX64` | - | - | 任意有限 `float` | 为 `nullptr` 时返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| `x` | 输入 | 复数向量，逻辑长度 $n$，物理元素数至少 $1 + (n-1)\cdot\lvert\text{incx}\rvert$ | tensor | `COMPLEX64` | ND | $n$ | 任意有限 `float`（含极端/Inf/NaN 测试场景） | $n > 0$ 且为空指针返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| `incx` | 属性 | 向量 `x` 的元素步长（支持负步长反向遍历） | attr | `int` | - | - | 非零 `int`（`INT_MIN` 除外） | `incx == 0` 或 `incx == INT_MIN` 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| `y` | 输入 | 复数向量，逻辑长度 $n$，物理元素数至少 $1 + (n-1)\cdot\lvert\text{incy}\rvert$ | tensor | `COMPLEX64` | ND | $n$ | 任意有限 `float` | $n > 0$ 且为空指针返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| `incy` | 属性 | 向量 `y` 的元素步长（支持负步长反向遍历） | attr | `int` | - | - | 非零 `int`（`INT_MIN` 除外） | `incy == 0` 或 `incy == INT_MIN` 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| `AP` | 原地输出 | Hermitian 压缩矩阵，仅读写 `uplo` 指定的一半三角，对角虚部置 `0` | tensor | `COMPLEX64` | ND（Packed） | $n(n+1)/2$ | 任意有限 `float` | $n > 0$ 且为空指针返回 `ACLBLAS_STATUS_INVALID_VALUE` |

#### 1.2.2.2 标杆算子实现描述

对标 `cublasChpr2` 与 Netlib `chpr2.f`，核心数学公式为：

$$\mathrm{AP} \leftarrow \alpha \cdot x \cdot y^H + \overline{\alpha} \cdot y \cdot x^H + \mathrm{AP}$$

1. **列主序压缩存储索引（0-based）**：
   - 当 `uplo = ACLBLAS_UPPER` 时，仅存储上三角元素 $A(i, j)\,(0 \le i \le j < n)$：
     $$\mathrm{idx}_{\mathrm{upper}}(i, j) = i + \frac{j(j + 1)}{2}$$
     第 $j$ 列共 $j + 1$ 个元素，列起始偏移为 $j(j+1)/2$，对角元素 $A(j, j)$ 位于该列末尾。
   - 当 `uplo = ACLBLAS_LOWER` 时，仅存储下三角元素 $A(i, j)\,(0 \le j \le i < n)$：
     $$\mathrm{idx}_{\mathrm{lower}}(i, j) = i + \frac{j(2n - j - 1)}{2} = \frac{j(2n - j + 1)}{2} + (i - j)$$
     第 $j$ 列共 $n - j$ 个元素，列起始偏移为 $j(2n - j + 1)/2$，对角元素 $A(j, j)$ 位于该列首位置。
2. **步长与负步长寻址语义**：
   - 逻辑下标 $k \in [0, n-1]$ 对应的物理元素下标为：
     $$\mathrm{pos}_x(k) = \begin{cases} k \cdot \text{incx}, & \text{incx} > 0 \\ (n - 1 - k) \cdot (-\text{incx}), & \text{incx} < 0 \end{cases}$$
     同理定义 $\mathrm{pos}_y(k)$。统一写为首地址偏移 $\text{start} = (\text{inc} < 0) \ ? \ (1 - n)\cdot\text{inc} : 0$，第 $k$ 个逻辑元素位于 $\text{start} + k \cdot \text{inc}$（使用 `int64_t` 计算防溢出）。
3. **Hermitian 对角虚部语义与 Quick Return**：
   - 矩阵更新时，$A(j, j)$ 的新实部为 $\mathrm{Re}(A(j, j)) + \mathrm{Re}(\alpha \cdot x_j \cdot \overline{y_j} + \overline{\alpha} \cdot y_j \cdot \overline{x_j}) = \mathrm{Re}(A(j, j)) + 2 \cdot \mathrm{Re}(\alpha \cdot x_j \cdot \overline{y_j})$，其虚部忽略原始 `AP` 中可能存在的非零虚部，**强制置为 `0.0f`**。
   - 当 $n = 0$ 时，在完成结构参数校验后直接返回 `ACLBLAS_STATUS_SUCCESS`，不触碰 `x`/`y`/`AP`；当 $\alpha = (0, 0)$ 时，在完成 `x`/`y`/`AP` 非空校验后直接返回 `ACLBLAS_STATUS_SUCCESS`，不读取 `x`/`y`（避免 `x`/`y` 含 NaN 时产生非法计算）。

#### 1.2.2.3 标杆算子实现流程图

```mermaid
flowchart TD
    A["入口: 接收 handle, uplo, n, alpha, x, incx, y, incy, AP"] --> B["结构参数校验: handle, n, alpha, uplo, incx/incy"]
    B -->|"校验失败"| E["返回对应错误码"]
    B -->|"通过且 n == 0"| OK1["直接返回 SUCCESS (不访问 x/y/AP)"]
    B -->|"通过且 n > 0"| C["指针校验: x, y, AP 非空"]
    C -->|"存在 nullptr"| E2["返回 INVALID_VALUE"]
    C -->|"均非空"| D{"alpha == (0, 0)?"}
    D -->|"是"| OK2["Quick Return: 不读写 x/y/AP, 返回 SUCCESS"]
    D -->|"否"| F["按 uplo 分支逐列 j = 0 .. n-1 顺序遍历"]
    F --> G["计算标量 t1 = alpha * conj(y[j]), t2 = conj(alpha) * conj(x[j])"]
    G --> H["内层循环更新列 j 中存储的 i 元素: AP[idx] += x[i]*t1 + y[i]*t2"]
    H --> I["对角元素 A(j,j) 虚部强制置 0.0f"]
    I -->|"下一列"| F
    I -->|"全部列完成"| OK3["返回 ACLBLAS_STATUS_SUCCESS"]
```

---

# 二、需求分析（required）

## 2.1 需求描述与拆解

### 2.1.1 需求描述

基于 `ops-blas` 开源工程与 Ascend C 编程模型，在 Atlas A2/A3（`arch22`）硬件平台上设计并实现 `aclblasChpr2` 算子及其完备自验测试工程，确保接口行为、边界错误码、计算精度全面对齐 `cublasChpr2`，并在 Atlas 800T A2 (910B3) 上达到标杆性能要求。

### 2.1.2 需求拆解

1. **接口与工程规范对齐**：复用 `include/cann_ops_blas.h` 现有声明，禁止新增私有平行 API；算子源码落盘至 `blas/spr2/arch22/`，测试工程落盘至 `test/spr2/chpr2/arch22/`。
2. **输入与布局支持**：完整支持 `ACLBLAS_UPPER` 与 `ACLBLAS_LOWER` 两种压缩三角存储格式，支持 `COMPLEX64`（实/虚部分别 `float32`），支持 Host 与 Device 两种 `alpha` 标量指针模式，支持任意合法非零步长（含负步长与大步长如 `127`）。
3. **严格 9 步参数校验**：对齐任务书 §2.5 及 `cublasChpr2` 错误检查顺序，确保 `n = 0` 不豁免结构参数校验、`alpha = (0,0)` 在空指针校验之后触发且不访问 `x`/`y`/`AP` 数据内容。
4. **精度与特殊语义达标**：满足混合精度容差（`rtol = atol = 2^-13`，`matched_ratio >= 0.99`，`max_abs_error <= 1e-2` 或 `32 * ULP`），严格保证对角元素输出虚部为 `0.0f`。
5. **性能达标**：在 Atlas 800T A2 (910B3) 上基于 `msprof op` 采集 kernel `Task Duration(us)`，全性能集单用例达到 `gpu_baseline.csv` 中 GPU kernel-only 耗时 `0.8x` 以上性能（即 `NPU_kernel_ms <= gpu_ms / 0.8`）。

## 2.2 外部组件与内部适配模块

### 2.2.1 外部组件依赖

| 组件/工具 | 版本/来源 | 作用说明 |
| --- | --- | --- |
| CANN 软件栈 | CANN 9.1.0 | 提供 AscendCL 运行时、Ascend C 编译工具链与基础向量指令库 |
| `ops-blas` 基础公共头 | `include/cann_ops_blas_common.h` 等 | 提供 `aclblasHandle_t`、`aclblasComplex`、`aclblasStatus_t` 及指针模式判断接口 |
| Netlib CBLAS | 3.10.0（`cblas_chpr2`） | CPU 侧 Golden 真值生成器，用于实部/虚部精度比对 |
| ATK / GoogleTest | `ops-blas` 测试框架 | CSV 驱动执行精度、负向与性能交叉验证用例 |
| `msprof op` | CANN Profiling 工具 | 采集正式验收用 NPU kernel `Task Duration(us)` |

### 2.2.2 内部适配模块规划

| 模块分类 | 仓内路径 | 拟适配与实现内容 |
| --- | --- | --- |
| 公共接口声明 | `include/cann_ops_blas.h` | 复用已有 `aclblasChpr2` 声明（约 L515），不做修改 |
| Host 侧接口与 Tiling | `blas/spr2/arch22/` | 实现 `aclblasChpr2` 参数校验、Host/Device 指针模式识别、AIV 核数选择、元素级均分 Tiling 与 TilingKey 生成及 Kernel Launch |
| Kernel 侧计算实现 | `blas/spr2/arch22/` | 实现 `arch22` 专用 Ascend C Kernel：小规模 UB 向量驻留优化、大规模分块流式计算、Deinterleave/Interleave SoA 向量化乘加及对角虚部置零 |
| 构建与算子注册 | `blas/spr2/CMakeLists.txt` 等 | 在 `arch22` 编译目标中接入 `spr2` / `chpr2` 源文件 |
| 自验测试工程 | `test/spr2/chpr2/arch22/` | 新建 `param` 解析（统一支持 `x_fill`/`y_fill`/`ap_fill`、`RANDOM_GAUSS_0_1`、`RANDOM_DIAG_IMAG` Token）、`cblas_chpr2` Golden 对接及 `[PERF] case=... avg_us=...` 计时打印 |

## 2.3 需求模块设计

### 2.3.1 Ascend C 算子原型

```cpp
aclblasStatus_t aclblasChpr2(
    aclblasHandle_t handle,
    aclblasFillMode_t uplo,
    int n,
    const aclblasComplex* alpha,
    const aclblasComplex* x, int incx,
    const aclblasComplex* y, int incy,
    aclblasComplex* AP);
```

- `aclblasComplex` 在内存中按交错格式（AoS）连续存放：`[re_0, im_0, re_1, im_1, ...]`，每个元素占 `8 Bytes`（`float real`, `float imag`）。

### 2.3.2 参数合法性校验顺序（9 步契约）

严格遵循任务书 §2.5 规定的检验次序，确保多异常叠加场景返回值确定：

| 校验序号 | 校验条件 | 返回状态码 | 设计说明 |
| --- | --- | --- | --- |
| 1 | `handle == nullptr` | `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` | 优先检查上下文句柄有效性 |
| 2 | `n < 0` | `ACLBLAS_STATUS_INVALID_VALUE` | 负阶数即刻拦截（即使同时伴随非法 `uplo` 也先返回 `INVALID_VALUE`） |
| 3 | `alpha == nullptr` | `ACLBLAS_STATUS_INVALID_VALUE` | 标量指针不可为空（`n = 0` 时同样校验） |
| 4 | `uplo != ACLBLAS_UPPER && uplo != ACLBLAS_LOWER` | `ACLBLAS_STATUS_INVALID_ENUM` | `ops-blas` 统一枚举错误码（与 cuBLAS 返回 `INVALID_VALUE` 属有意差异） |
| 5 | `incx == 0 \|\| incx == INT_MIN \|\| incy == 0 \|\| incy == INT_MIN` | `ACLBLAS_STATUS_INVALID_VALUE` | 排除零步长，同时拦截 `INT_MIN` 防止计算 `-inc` 时发生 32 位有符号整数溢出 |
| 6 | `n == 0` | `ACLBLAS_STATUS_SUCCESS` | 合法 no-op：前 5 步已通过后立即返回，豁免 `x`/`y`/`AP` 空指针检查，不启动 Kernel |
| 7 | `x == nullptr \|\| y == nullptr \|\| AP == nullptr` | `ACLBLAS_STATUS_INVALID_VALUE` | `n > 0` 时工作张量指针不可为空（即使 `alpha == (0,0)` 仍须校验） |
| 8 | Host 模式下 `*alpha == (0.0f, 0.0f)` | `ACLBLAS_STATUS_SUCCESS` | 直接 Quick Return，不访问 `x`/`y`/`AP`（防止 `x`/`y` 含 NaN 时污染 `AP`） |
| 9 | 通过全部校验 | 异步下发 Kernel | 若为 Device 指针模式，则将 `alpha` 设备地址传入 Kernel，由 Kernel 首条标量读取后判零 Quick Return（避免 Host 侧同步等待） |

---

# 三、详细设计（required）

## 3.1 算子分析

### 3.1.1 数学公式与 SoA 向量化拆解

令 $\alpha = \alpha_r + i\alpha_i$，$x_k = x_{k,r} + i x_{k,i}$，$y_k = y_{k,r} + i y_{k,i}$。对于矩阵第 $j$ 列，预先计算仅依赖列号 $j$ 的两个复数标量系数：

$$t_1 = \alpha \cdot \overline{y_j} = (\alpha_r y_{j,r} + \alpha_i y_{j,i}) + i(\alpha_i y_{j,r} - \alpha_r y_{j,i}) = t_{1r} + i t_{1i}$$
$$t_2 = \overline{\alpha} \cdot \overline{x_j} = (\alpha_r x_{j,r} - \alpha_i x_{j,i}) + i(-\alpha_i x_{j,r} - \alpha_r x_{j,i}) = t_{2r} + i t_{2i}$$

则对第 $j$ 列任意已存储行 $i$（上三角 $0 \le i \le j$，下三角 $j \le i < n$），向量化更新拆解为纯实数 FMA 运算：

$$\Delta\mathrm{re}_i = x_{i,r} \cdot t_{1r} - x_{i,i} \cdot t_{1i} + y_{i,r} \cdot t_{2r} - y_{i,i} \cdot t_{2i}$$
$$\Delta\mathrm{im}_i = x_{i,r} \cdot t_{1i} + x_{i,i} \cdot t_{1r} + y_{i,r} \cdot t_{2i} + y_{i,i} \cdot t_{2r}$$
$$\mathrm{AP}_{\mathrm{re}}[i, j] \leftarrow \mathrm{AP}_{\mathrm{re}}[i, j] + \Delta\mathrm{re}_i, \quad \mathrm{AP}_{\mathrm{im}}[i, j] \leftarrow \mathrm{AP}_{\mathrm{im}}[i, j] + \Delta\mathrm{im}_i$$

对角元素 $(i = j)$ 满足共轭自加性质（实部更新公式一致，理论虚部抵消），计算后**强制将对角元素虚部覆写为 `0.0f`**，以确保即使输入 `AP` 对角存在非零虚部也严格满足 Hermitian 输出语义。

### 3.1.2 支持数据类型与形状

- **支持数据类型**：`COMPLEX64`（单精度复数，实部/虚部各 1 个 `float32`，单元素 8 字节）。
- **支持形状**：
  - 矩阵阶数 $n \ge 0$；测试集覆盖 $n \in [0, 4096]$，含奇数、边界值（$1, 2$）、非 32B/64B 对齐值（$33, 65, 127, 1025$）及大尺寸（$4096$）。
  - 压缩矩阵 `AP` 长度 $M = n(n+1)/2$ 个复数元素（最大 $n=4096$ 时约 $8.39 \times 10^6$ 个复数，约 `64.02 MiB`）。
  - 向量 `x`、`y` 逻辑长度为 $n$，物理跨度由 `incx`、`incy` 决定。

### 3.1.3 性能瓶颈与设计导向

- **访存瓶颈（Memory-Bound）**：每更新 1 个复数矩阵元素，需要读写 `AP`（8B 读 + 8B 写 = 16B），并均摊读取少量 `x`、`y` 元素，执行约 16 次实数浮点运算（8 次乘 + 8 次加），算术强度约为 **1 FLOP/Byte**。在 Atlas A2/A3 上算子性能上限几乎完全取决于 **HBM 读写带宽利用率、Vector 核负载均衡度以及跨步向量访问效率**。
- **工程优化核心点**：
  1. **按压缩元素总数均衡分核**，消除三角矩阵“按列号均分导致部分核负载差数倍”的问题。
  2. **SoA 拆分（Deinterleave / Interleave）**：避免标量复数逐元素拆解，充分利用 Atlas A2/A3 Vector 单元 256B（64 个 `float32`）宽向量 `Muls`/`Axpy`/`Add`/`Sub` 指令。
  3. **64 位寻址**：索引 $j(j+1)/2$ 及大步长偏移 $(n-1)\cdot\lvert\text{inc}\rvert$ 全部采用 `int64_t` 运算，彻底规避溢出。

## 3.2 算子实现方案

### 3.2.1 Host 侧设计

#### 1. 分核策略（元素级负载均衡）

压缩矩阵总元素数为 $M = \frac{n(n+1)}{2}$。由于各列长度随 $j$ 线性变化（上三角列长为 $j+1$，下三角列长为 $n-j$），若按列数均分给各核，工作量呈平方级倾斜。本方案采用**按一维压缩元素下标空间 $[0, M)$ 均分**的策略：

1. **动态缩核（小规模延迟优化）**：获取当前平台 AIV 核心数 $C_{\max}$（如 Atlas 800T A2 为 40/48 核，视实际环境 `GetCoreNumAiv()` 而定）。设置单核最小有效任务粒度阈值 `MIN_ELEMS_PER_CORE = 512`（即 4KB `AP` 数据），实际使用核数：
   $$C = \min\left(C_{\max}, \max\left(1, \left\lceil \frac{M}{\text{MIN\_ELEMS\_PER\_CORE}} \right\rceil\right)\right)$$
   当 $n$ 较小（例如 $n \le 64$，$M \le 2080$）时仅启用少量核心，显著降低多核同步与启动调度开销；当 $n$ 较大（如 $n \ge 512$）时直接打满全部 AIV 核心。
2. **大小核尾块分配**：
   - `baseElems = M / C`，`remElems = M % C`。
   - 前 `bigCoreNum = remElems` 个核各负责 `baseElems + 1` 个压缩元素；其余核各负责 `baseElems` 个压缩元素。
   - 每个核拥有严格互斥的连续目标区间 $[s_c, e_c) \subset [0, M)$，**各核对 `AP` 的写操作完全无交集，无需锁或原子累加**。
3. **长列跨核切分与精确逆映射**：
   Kernel 内根据分得的起始一维下标 $s_c$，通过一元二次方程 $O(1)$ 求根直接定位起始列号 $j_0$ 与行号 $i_0$：
   - `ACLBLAS_UPPER`：解 $\frac{j(j+1)}{2} \le s_c < \frac{(j+1)(j+2)}{2}$，得 $j_0 = \left\lfloor \frac{\sqrt{8 s_c + 1} - 1}{2} \right\rfloor$（带 1 步整数微调修正浮点舍入），$i_0 = s_c - \frac{j_0(j_0+1)}{2}$。
   - `ACLBLAS_LOWER`：先求反向剩余元素下标 $r = M - 1 - s_c$，同样套用上式求得剩余列索引 $k = \left\lfloor \frac{\sqrt{8 r + 1} - 1}{2} \right\rfloor$，即 $j_0 = n - 1 - k$，再由列首偏移算出 $i_0$。
   后续随处理步进顺序递增推进至 $e_c$，同一列被切分到两个相邻核时各自仅处理自己的连续子段，对角元素自然仅归属唯一一核处理。

#### 2. 数据分块与 UB 内存优化策略

Atlas A2/A3 单 AIV 核 Unified Buffer（UB）容量为 **192 KiB**，`BLOCK_SIZE = 32 Bytes`（即 4 个 `complex64` 元素或 8 个 `float32`）。采用 `BUFFER_NUM = 2`（Double Buffer）流水线掩盖 GM 访存延迟，同时针对不同场景采取两级分块策略：

1. **常规流式分块（大规模路径）**：
   设定每个 Tile 最大处理元素数 `tileLen = 1024` 个 `complex64`（对应 `2048` 个 `float32`，8 KiB/缓冲区，8 的整数倍且 32B 满对齐）：
   - **输入/输出队列（Double Buffer × 2）**：
     - `inQueueAP`：1024 × 8B × 2 = 16 KiB
     - `inQueueX`：1024 × 8B × 2 = 16 KiB
     - `inQueueY`：1024 × 8B × 2 = 16 KiB
     - `outQueueAP`：1024 × 8B × 2 = 16 KiB
   - **临时计算 `TBuf`（SoA 实/虚部向量与乘加暂存）**：
     - `xRe`, `xIm`, `yRe`, `yIm`, `apRe`, `apIm`, `tmp1`, `tmp2`, `accRe`, `accIm`（按 `1024 × 4B = 4 KiB` 分配 10 个工作区）= 40 KiB
   - **总 UB 占用**：`64 KiB + 40 KiB = 104 KiB < 192 KiB`（预留约 88 KiB 余量给栈变量、Scalar/Deque 描述符及对齐填充，安全无溢出）。
2. **小/中规模 `x`/`y` 常驻复用优化（小规模路径）**：
   - 当 $n \le 512$ 且 `incx == 1 && incy == 1` 时，单条向量 `x` 或 `y` 仅占 $\le 4\text{ KiB}$。
   - 单核跨越多个连续短列时，可一次性将相关区间或整段 `x`、`y` 常驻 UB 缓存，循环更新多列 `AP` 时直接复用已拆分好的 `xRe/xIm/yRe/yIm`，将 `x`/`y` 的 GM 重复读取次数降至接近 1 次，大幅减轻带宽压力。
3. **跨步与负步长（`incx != 1 || incy != 1`）访存优化**：
   - 当 `inc == 1` 时，使用 `DataCopy` / `DataCopyPad` 突发搬运连续片段，带宽效率最高。
   - 当 `inc != 1`（负步长或大跨度如 `127`）时，若直接整段搬运会把大量无关间隙元素搬入 UB 导致带宽成倍浪费；因此采取**小步长紧凑阈值判定**：仅当 `|inc| <= 4` 且跨越字节数在单次 UB 缓冲区内时直接搬入后在 UB 内按步长抽取；当 `|inc| > 4` 或为负步长跨越大内存时，在 Kernel 内按逻辑段逐点/小批量从 GM 读取到 UB 紧凑缓冲，从而避免无谓搬运 127 倍冗余字节。
4. **列内合批与尾块保护**：
   - 对于长度小于 `tileLen` 的短列，不按单列单独等待流水排空，而是按列推进循环连续提交 CopyIn/Compute/CopyOut；对于非 32B 对齐的列尾或核边界尾块，写入 GM 时统一使用 **`DataCopyPad`** 精确按实际字节数 `copyLen * 8` 写回，确保**绝对不会越界覆写相邻列的内存**。

#### 3. TilingData 结构体与 TilingKey 规划策略

Host 侧将计算所需的标量、布局及切分参数封装至 `Chpr2TilingData`（按 8B/4B 自然对齐）：

```cpp
struct Chpr2TilingData {
    int64_t n;                 // 矩阵阶数
    int64_t totalElems;        // 压缩元素总数 n*(n+1)/2
    int64_t incx;              // x 步长
    int64_t incy;              // y 步长
    int64_t startX;            // x 逻辑首元素偏移: incx < 0 ? (1 - n) * incx : 0
    int64_t startY;            // y 逻辑首元素偏移: incy < 0 ? (1 - n) * incy : 0
    float   alphaRe;           // Host 模式下预解包 alpha 实部
    float   alphaIm;           // Host 模式下预解包 alpha 虚部
    uint32_t usedCoreNum;      // 实际启用 AIV 核数
    uint32_t bigCoreNum;       // 大核数量 (remElems)
    int64_t elemsPerBigCore;   // 大核处理压缩元素数
    int64_t elemsPerSmallCore; // 小核处理压缩元素数
    uint32_t tileLen;          // 单 Tile 复数元素上限 (默认 1024)
};
```

**TilingKey 编码规划表（4-bit 位图组合，精准裁剪 Kernel 分支开销）**：

| Bit 位 | 维度名称 | 取值 0 | 取值 1 | 规划意图 |
| --- | --- | --- | --- | --- |
| Bit 0 | `uploMode` | `ACLBLAS_UPPER` | `ACLBLAS_LOWER` | 静态消除内外层三角索引分支，编译期展开索引映射 |
| Bit 1 | `strideMode` | `incx == 1 && incy == 1`（纯连续） | `incx != 1 \|\| incy != 1`（通用跨步/负步长） | 高频连续路径直接走满带宽突发 `DataCopy`，零步长判断开销 |
| Bit 2 | `ptrMode` | `ACLBLAS_POINTER_MODE_HOST` | `ACLBLAS_POINTER_MODE_DEVICE` | Device 模式由 Kernel 入口读取设备侧 `alpha` 并支持设备端 `alpha == 0` Quick Return |
| Bit 3 | `scaleMode` | 小规模短向量复用路径（$n \le 512$ 且连续） | 大规模流式分块路径 | 小规模减少重复搬运 `x`/`y` 与多核调度，大规模稳守 UB 上限 |

### 3.2.2 Kernel 侧设计

#### 1. Kernel 实现描述（Init 与 Process 三级流水）

1. **Init 阶段**：
   - 根据 `GetBlockIdx()` 与 `bigCoreNum` 计算本核负责的全局压缩元素区间 $[elemStart, elemEnd)$；若区间为空直接返回。
   - 若为 `Device` 指针模式（`Bit 2 == 1`），在入口处先从 `alpha` GM 地址读取 `alphaRe`、`alphaIm`，若 `alphaRe == 0.0f && alphaIm == 0.0f`，**立即 return**（不读取 `x`/`y`/`AP`），确保设备指针模式下同样满足 `alpha = 0` 不受 `x`/`y` NaN 影响的语义。
   - 初始化 `TPipe`、各 `TQue`（`BUFFER_NUM = 2`）及 `TBuf` 工作空间。
   - 根据 `elemStart` 调用 $O(1)$ 逆映射函数定位起始行列 $(i, j)$ 及该核在列 $j$ 内的结束行上限，计算当前列段长度 `segLen`。
2. **Process 阶段（按列段遍历 $[elemStart, elemEnd)$）**：
   - **列首标量预计算**：每进入一个新列 $j$（或起始跨核列段）时，从 GM 读取该列锚点 $x_j$ 与 $y_j$，在 Scalar 单元上直接算出列系数 $t_1 = \alpha \cdot \overline{y_j}$ 与 $t_2 = \overline{\alpha} \cdot \overline{x_j}$。
   - **Tile 内三级流水**：将当前列待处理的 `segLen` 个元素按 `tileLen` 切块，每块执行：
     - **CopyIn**：将本块对应的 `AP` 段、`x` 段、`y` 段从 GM 搬入 UB（`strideMode == 0` 时直接 `DataCopyPad`；`strideMode == 1` 时按起始偏移与步长映射安全装载至紧凑本地缓冲）。
     - **Compute**：
       1. 使用向量 `Deinterleave`（或步长为 2 的拆包操作）将 `AP`、`x`、`y` 分别拆为实部向量与虚部向量（`apRe, apIm, xRe, xIm, yRe, yIm`）。
       2. 对 `x` 乘加 $t_1$：`Muls(tmp1, xRe, t1r)`、`Muls(tmp2, xIm, -t1i)`、`Add(accRe, tmp1, tmp2)`；`Muls(tmp1, xRe, t1i)`、`Muls(tmp2, xIm, t1r)`、`Add(accIm, tmp1, tmp2)`。
       3. 对 `y` 累加 $t_2$：同理叠加 `y * t2` 至 `accRe`、`accIm`，并与原 `apRe`、`apIm` 相加。
       4. **对角元素虚部清零**：判断本 Tile 是否包含当前列对角位置 $(j, j)$（`UPPER` 在列末，`LOWER` 在列首）。若包含，在向量 `Interleave` 打包前或打包后将对应下标的虚部槽位精确赋值为 `0.0f`。
       5. 向量打包为 AoS `complex64` 输出至 `outQueueAP`。
     - **CopyOut**：使用 `DataCopyPad` 将 `outQueueAP` 按精确字节数 `curLen * sizeof(aclblasComplex)` 写回 `AP` 对应 GM 地址，避免尾块跨界污染。

#### 2. Ascend C 实现流程图

```mermaid
flowchart TD
    K0["Kernel Init: 获取 BlockIdx 与本核区间 elemStart .. elemEnd"] --> K1{"Device 模式且 alpha == (0,0)?"}
    K1 -->|"是"| KEnd["直接退出 Kernel (不读 x/y/AP)"]
    K1 -->|"否"| K2["初始化 TPipe, TQue(DoubleBuffer), TBuf 与起始行列 (i, j)"]
    K2 --> K3{"还有未处理元素?"}
    K3 -->|"否"| KEnd
    K3 -->|"是"| K4["读取列锚点 x[j], y[j] 计算列系数 t1, t2"]
    K4 --> K5["按 tileLen 切分当前列段, 循环执行 CopyIn -> Compute -> CopyOut"]
    K5 --> K6["CopyIn: DataCopyPad/跨步安全装载 AP, x, y 至 UB"]
    K6 --> K7["Compute: Deinterleave 拆实虚部 -> Vector FMA 计算新 AP"]
    K7 --> K8{"当前 Tile 含对角元素 A(j,j)?"}
    K8 -->|"是"| K9["强制将该对角位置虚部置 0.0f"]
    K8 -->|"否"| K10["Interleave 重排为 complex64"]
    K9 --> K10
    K10 --> K11["CopyOut: DataCopyPad 精确写回 GM"]
    K11 --> K12["步进至下一 Tile 或下一列 j+1"]
    K12 --> K3
```

#### 3. 与标杆流程的差异及原因

| 维度 | 标杆实现（Netlib `chpr2` / 单线程参考） | 本 Ascend C 实现（`arch22`） | 差异原因 |
| --- | --- | --- | --- |
| 并行粒度 | 外层单层串行按列遍历 | 一维压缩元素空间 $M$ 均分至多 AIV 核，支持长列跨核切分 | 消除三角矩阵按列长度递增/递减带来的严重核间负载不均，充分压满多核与 HBM 带宽 |
| 复数计算方式 | 标量逐元素复数乘加 | `Deinterleave` 拆包为连续 `float32` 向量执行 SIMD FMA 后 `Interleave` | 发挥 Atlas A2/A3 Vector 单元 256B 宽指令吞吐，减少标量指令气泡 |
| `alpha=(0,0)` Device 模式处理 | CUDA/Host 常见由库侧判断或全核空跑 | TilingKey 区分 PointerMode，Device 模式在 Kernel 入口直接读取标量判零退出 | 无需 Host 同步拷贝 Device `alpha`，保持异步流下发无停顿 |
| 尾部保护 | 标量精确循环无越界问题 | 尾块统一使用 `DataCopyPad` 按字节粒度写回 | 防止 32B 对齐块搬运时覆写相邻列或下游缓冲区数据 |

## 3.3 支持硬件

| 支持的芯片版本 | 涉及勾选 | 说明 |
| --- | --- | --- |
| Atlas 800I/T A2 | √ | 对应 `arch22`，正式性能验收设备为 Atlas 800T A2 (910B3) |
| Atlas 800T A3 | √ | 对应 `arch22` |

## 3.4 算子约束限制

1. **不支持广播**：`x`、`y`、`AP` 均为独立操作数，不支持任何维度的广播语义。
2. **内存重叠约束**：`AP` 为原地覆写更新，调用方须保证 `AP` 的可写内存区域与 `x`、`y` 的可读内存区域不重叠。
3. **非连续内存限制**：仅通过 `incx`、`incy` 描述的一维步长访问 `x`、`y`，不支持超出步长语义的任意 Strided View，也不触发 `AutoContiguous`/`ViewCopy`。
4. **确定性约束**：浮点乘加按 Vector 向量化切分与归约顺序执行，不保证跨规模或跨并行分块的逐位一致性，结果以 §5.1 混合容差为准。
5. **异步执行语义**：Kernel 异步提交至 `handle` 绑定的 `aclrtStream`，调用方读取 Device 侧 `AP` 结果前须同步对应 `stream`。

---

# 四、特性交叉分析

| 交叉特性组合 | 潜在风险点 | 设计应对措施 |
| --- | --- | --- |
| 多流并发 × 原地输出 `AP` | 同一 `AP` 缓冲区若在无依赖的多条流上并发执行会导致数据竞争 | 严格遵守 `handle` 绑定 `stream` 异步执行语义，确保单次调用写回各核区间互不重叠；跨流读写顺序由调用方通过 Stream/Event 同步控制 |
| Host/Device 指针模式 × `alpha = (0,0)` × `x`/`y` 含 `NaN` | 若先读入 `x`/`y` 乘 `0` 再累加，IEEE 754 下 `0 * NaN = NaN` 会污染 `AP` | 严格在第 8 步（Host）或 Kernel 入口（Device）判 `alpha == (0,0)` 后立即 Quick Return，**完全不访问 `x`/`y`/`AP` 元素内容** |
| 大阶数 $n=4096$ × 大步长 `inc=127` | 跨步地址计算 $4095 \times 127 = 520,065$ 复数元素（约 4MB），若与 $n$ 更大场景叠加容易超出 32 位 `int` 索引 | Host 侧 `Chpr2TilingData` 与 Kernel 侧偏移计算全面使用 `int64_t`，测试集配合 512MB Host 内存预算约束校验 |
| 输入 `AP` 对角虚部非零 × Hermitian 语义 | 某些上游非标准输入可能在 `AP` 对角线上残留非零虚部 | 对角线计算不累加原有虚部，而是将更新后对角位置虚部强制置为 `0.0f`（专门由 `TC_ED` 中 `ap_diag_imag_nonzero` 用例验证） |

---

# 五、可维可测分析

## 5.1 精度标准/性能标准

### 5.1.1 精度标准与测试用例分布

依据生态算子开源精度标准及任务书 §3.2，`aclblasChpr2` 输出为 `COMPLEX64`，**实部与虚部分别按 `FLOAT32` 独立判定**，Golden 由 Netlib CBLAS `cblas_chpr2`（`CblasColMajor`）生成：

| 验收指标 | 阈值要求 | 说明 |
| --- | --- | --- |
| 相对误差容限 `rtol` | `2^-13`（约 `1.2207e-4`） | 对标 `FLOAT32` 精度标准 |
| 绝对误差容限 `atol` | `2^-13`（约 `1.2207e-4`） | 对标 `FLOAT32` 精度标准 |
| 匹配率 `matched_ratio` | `>= 0.99` | 满足 $\lvert \text{out} - \text{ref}\rvert \le \text{atol} + \text{rtol}\cdot\lvert\text{ref}\rvert$ 的元素占比 |
| 最大绝对误差 `max_abs_error_limit` | `<= 1e-2` 或 `32 * ULP` | 须同时满足 `matched_ratio >= 0.99` 且 `max_abs_error <= 1e-2`（或 `32 * ULP`） |
| 对角虚部约束 | 严格等于 `0.0f` | 即使输入 `AP` 对角含非零虚部，输出也须强制归零 |

随任务包提供的 `gen_csv.py`（默认种子 `20261112`）共生成 **1,200 条**测试用例（精度 **1,000 条** + 性能 **200 条**）：

| 用例类别 | 前缀 | 实际生成条数 | 覆盖重点 |
| --- | --- | --- | --- |
| L0 基础 | `TC_L0` | 4 | `uplo` × 小尺寸（4, 8） |
| L1 尺寸 | `TC_SQ` | 68 | 34 种尺寸（1~4096，含 2 的幂 ±1、奇数、非对齐）× `uplo` |
| L2 标量 | `TC_AB` | 16 | 8 组 `alpha`（含 `(0,0)`、`(1,0)`、`(0,1)`、负值及复数）× `uplo` |
| L4 步长 | `TC_INC` | 72 | `incx × incy ∈ {±1, ±2, ±3}` 全组合 × `uplo` |
| L4 大步长 | `TC_ST` | 8 | `incx × incy` 从 `{2, 7, 8, 16, 31, 64, 127}` 含负值抽样 × `uplo` |
| L5 填充 | `TC_FL` | 18 | 均匀随机、全零、交替、极端值、`Inf`、`NaN`（分别作用于 `x`/`y`/`AP`） |
| L5b 覆盖 | `TC_CV` | 16 | 中等尺寸（10~400）× `uplo` |
| L6 边界/负向 | `TC_ED` | 29 | `n=0` 叠加非法参数、`alpha=(0,0)` 叠加 `NaN`/空指针、空指针、非法枚举、`neg_n`、`inc=0/INT_MIN`、对角非零虚部 |
| EX 扩展 | `TC_EX` | 769 | 尺寸池 × `uplo` × `alpha` × 步长确定性扩展补齐至 1,000 条精度用例 |
| PF 性能 | `TC_PF` | 200 | 4 条典型基线 + 小尺寸延迟区 + 对数规模扫描 + 512MB 预算内混合规模 + 少量大步长与负步长 |

### 5.1.2 性能标准与采集方法

- **正式性能判据（Kernel-to-Kernel）**：在 Atlas 800T A2 (910B3) 上使用 `msprof op` 采集 `OPPROF_*/OpBasicInfo.csv` 中对应 Kernel 的 `Task Duration(us)`，**先执行 5 次 Warmup（不计入样本），再连续采样 10 次有效执行取算术平均值**，换算为毫秒后满足：
  $$\text{NPU\_kernel\_ms} \le \frac{\text{gpu\_ms}}{0.8} \quad (\text{即达到 GPU kernel 标杆性能的 } 0.8\times \text{ 及以上})$$
- **典型基线参考目标（取自随包 `test_cases/gpu_baseline.csv` 真实标杆值）**：

| 基线 ID | `uplo` | 阶数 `n` | `incx / incy` | GPU kernel-only 耗时 `gpu_ms` (ms) | NPU 验收上限目标 `gpu_ms / 0.8` (ms) |
| --- | --- | --- | --- | --- | --- |
| `chpr2-base-000` | `UPPER` | 512 | `1 / 1` | `0.0206592` | `<= 0.0258240` |
| `chpr2-base-001` | `LOWER` | 1024 | `1 / 1` | `0.0491967` | `<= 0.0614959` |
| `chpr2-base-002` | `UPPER` | 2048 | `1 / 1` | `0.1640791` | `<= 0.2050989` |
| `chpr2-base-003` | `LOWER` | 4096 | `1 / 1` | `0.8605967` | `<= 1.0757459` |

- **交叉验证说明**：`test_cases/verify_performance.py` 通过 `aclrtEvent` 解析 GTest 打印的 `[PERF] case=... avg_us=...`（含下发开销，与 `gpu_ms` kernel-only 口径不完全一致），仅用于快速回归与趋势监控，**不作为正式验收结论**；正式验收仅采信 `msprof op` 的 `Task Duration(us)`。

### 5.1.3 任务书与随附测试脚本口径差异对照表（供评审与开发核对）

经比对任务书 `aclblasChpr2_AtlasA2_A3_task_doc.md` 与任务包 `test_cases/` 中的 `README.md`、`gen_csv.py`，发现以下几处细节差异，后续开发与测试工程搭建须统一如下：

| 差异项 | 文档/注释现状 | 实际代码/正式契约 | 工程处理方案 |
| --- | --- | --- | --- |
| 校验顺序注释差异 | `gen_csv.py` 文件头注释仍写了旧顺序 `n >= 0 → handle → n = 0 → uplo...` | 任务书 §2.5 及 `gen_csv.py` 第 395~424 行实际生成的 `TC_ED` 用例均为先结构校验再 `n = 0`（如 `n0_invalid_uplo -> ENUM`、`n0_incx0 -> INV`） | 严格以**任务书 §2.5 9 步顺序**及 `gen_csv.py` 实际期望值为准 |
| `n0_incx_intmin` 文档误记 | `test_cases/README.md` 补充说明第 3 条误写为 `n0_incx_intmin（SUCCESS）` | 任务书 §2.4/§2.5 明确 `INT_MIN` 非法且 `n=0` 不豁免；`gen_csv.py` 第 399 行实际期望 `ACLBLAS_STATUS_INVALID_VALUE` | 以**任务书 §2.5 与 `gen_csv.py` 代码为准**（期望 `ACLBLAS_STATUS_INVALID_VALUE`） |
| 精度判定字段差异 | 任务书 §3.2 规定 `rtol=atol=2^-13`、`matched_ratio >= 0.99`、`max_abs_error <= 1e-2` | CSV 配置使用 `mere_threshold = 0.00012207031 (2^-13)` 与 `mare_multiplier = 10.0` | 测试工程同时兼容 ATK 框架校验与任务书双指标门限检查 |
| 分布与填充 Token 扩展 | `gen_csv.py` 注释指出 `ops-blas` 现有部分旧工程仅支持 `RANDOM_NORM_5_5` 与裸列名 | `gen_csv.py` 默认 `--dist mixed` 生成 `RANDOM_GAUSS_0_1`，特殊用例含 `RANDOM_DIAG_IMAG`，且列名为 `x_fill`/`y_fill`/`ap_fill` | 在新建 `test/spr2/chpr2/arch22/` 工程时一并实现 `RANDOM_GAUSS_0_1`、`RANDOM_DIAG_IMAG` 与 `_fill` 键名解析 |
| `TC_ED` 条数统计 | `test_cases/README.md` 分类表写 `TC_ED` 为 28 条 | `gen_csv.py` 第 391~431 行实际生成 **29 条**（含第 430 行 `ap_diag_imag_nonzero`），`TC_EX` 为 769 条，总精度仍为 1,000 条 | 无功能影响，执行全量 1,200 条用例即可 |

## 5.2 兼容性分析与状态声明

- **接口兼容性**：`aclblasChpr2` 直接沿用 `include/cann_ops_blas.h` 中既有的公共 API 原型与 `aclblasStatus_t` 状态码体系，对其他架构（如 `arch35`）及其他算子无破坏性影响；仅新增 `arch22` 实现与对应测试工程。
- **阶段状态声明**：**本文档为算子设计阶段产物，目前尚未在 Atlas A2/A3 硬件环境上开展代码实现、上板编译以及精度/性能实测，文中不包含任何 NPU 上板实测结果数据。**