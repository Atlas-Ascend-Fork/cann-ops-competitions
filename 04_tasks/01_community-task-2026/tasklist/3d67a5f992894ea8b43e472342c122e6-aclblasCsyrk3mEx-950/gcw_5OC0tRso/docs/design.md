# 【CANN社区任务】aclblasCsyrk3mEx 算子设计文档

## 1 需求背景与标杆路径

本设计对应昇腾 CANN 社区 11 月 Ascend 950PR（`arch35` / `dav-3510`）算子开发任务，目标是在 CANN 9.1.0 及以上版本的 `ops-blas` 开源仓中，基于 Ascend C 句柄式 BLAS 接口与 kernel 直调模式，实现单精度复数（`ACL_COMPLEX64`）及交错复数整型（`ACL_INT8`）输入的对称矩阵秩-k 更新扩展算子 `aclblasCsyrk3mEx`。[任务讨论帖](https://gitcode.com/cann/ops-blas/discussions/88)

- **功能与接口标杆**：cuBLAS `cublasCsyrk3mEx`（13 参数逐一对应）、Netlib BLAS 3.10.0 `csyrk` / `zsyrk`。
- **精度标准**：遵循生态算子开源精度标准（FLOAT32 分量 `atol = rtol = 2^-13`，`matched_ratio >= 0.99`，`max_abs <= 0.01` 或 `32 * ULP`），实部与虚部分别比对。
- **性能标杆**：与 GPU cuBLAS `cublasCsyrk3mEx` kernel-only 耗时做 kernel-to-kernel 对比，单例 `>= 0.4x`、200 条算术平均 `>= 0.5x`。

---

## 2 需求分析与算子规格

### 2.1 接口原型

公开声明位于 `include/cann_ops_blas.h`：

```cpp
aclblasStatus_t aclblasCsyrk3mEx(
    aclblasHandle_t handle,
    aclblasFillMode_t uplo,
    aclblasOperation_t trans,
    int n, int k,
    const aclblasComplex* alpha,
    const void* A, aclDataType Atype, int lda,
    const aclblasComplex* beta,
    aclblasComplex* C, aclDataType Ctype, int ldc);
```

### 2.2 数学定义与语义约束

令 $n$ 为方阵 $C$ 的阶数，$k$ 为内积深度，$X = \mathrm{op}(A) \in \mathbb{C}^{n \times k}$：

$$
C_{ij} \leftarrow \alpha \sum_{t=0}^{k-1} X_{it} X_{jt} + \beta C_{ij}
$$

- **对称语义（非 Hermitian）**：
  - `uplo = ACLBLAS_UPPER` 仅读写上三角（$i \le j$），`uplo = ACLBLAS_LOWER` 仅读写下三角（$i \ge j$）；另一三角及 `ldc` 列尾填充区严格保持原字节不变。
  - `trans = ACLBLAS_OP_N` 时 $A$ 为 $n \times k$（`lda >= max(1, n)`）；`trans = ACLBLAS_OP_T` 或 `ACLBLAS_OP_C` 时 $A$ 为 $k \times n$（`lda >= max(1, k)`），$\mathrm{op}(A) = A^T$，**`OP_C` 不做共轭**。
  - 对角元素 $C_{ii}$ 的虚部为有效数据，按公式计算并保留，**不置 0**。
- **数据类型组合**：支持 `(Atype=ACL_COMPLEX64, Ctype=ACL_COMPLEX64)` 与 `(Atype=ACL_INT8, Ctype=ACL_COMPLEX64)`。`ACL_INT8` 按 `(int8 real, int8 imag)` 交错 2 字节存储（对应 `CUDA_C_8I`），计算前精确提升至 float32。其他组合返回 `ACLBLAS_STATUS_NOT_SUPPORTED`。
- **边界与退化语义**：
  - `n = 0`：合法 no-op，校验通过后直接返回 `ACLBLAS_STATUS_SUCCESS`，不访问 $A/C$、不启动 kernel。
  - `k = 0` 或 `alpha = (0, 0)`：不引用 $A$（允许 `A == nullptr`）；若 `beta = (1, 0)` 则 quick return，否则仅对目标三角执行 $C \leftarrow \beta C$。
  - `beta = (0, 0)`：不读取旧 $C$ 值（旧 $C$ 中 NaN/Inf 不进入结果）。
  - `alpha`、`beta` 均独立支持 Host 或 Device 指针。

### 2.3 参数校验顺序与错误码

严格按以下顺序在 Host 入口校验，结构合法后再执行 quick return：

| 校验序号 | 检查对象 | 非法条件 | 返回状态码 |
| --- | --- | --- | --- |
| 1 | `handle` | `handle == nullptr` | `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| 2 | `uplo`、`trans` | 超出 `{UPPER, LOWER}` / `{OP_N, OP_T, OP_C}` | `ACLBLAS_STATUS_INVALID_ENUM` |
| 3 | `n`、`k`、`lda`、`ldc` | `n < 0`、`k < 0`、`lda < max(1, trans==N?n:k)`、`ldc < max(1, n)` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 4 | `alpha`、`beta` | `alpha == nullptr` 或 `beta == nullptr` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 5 | `Atype`、`Ctype` | 不在支持组合内 | `ACLBLAS_STATUS_NOT_SUPPORTED` |
| 6 | `C`、`A` 指针及地址范围 | `n > 0` 时 `C == nullptr` 或地址跨度溢出；非退化秩更新时 `A == nullptr` 或地址跨度溢出 | `ACLBLAS_STATUS_INVALID_VALUE` |

### 2.4 工程目录与模块分工

| 模块 | 文件路径 | 职责 |
| --- | --- | --- |
| 公开接口 | `include/cann_ops_blas.h` | 对外 C 接口声明 |
| Host 调度 | `blas/syrk/arch35/csyrk3m_ex_host.cpp` | 参数校验、标量位置识别、tiling 与 stream 异步下发 |
| Device Kernel | `blas/syrk/arch35/csyrk3m_ex_kernel.cpp` | MIX_AIC_1_2（Cube + 64 路 SIMD）主路径与 AIV 补偿路径 |
| Launch 契约 | `blas/syrk/arch35/csyrk3m_ex_kernel.h` | Host/Device 共用的按值 tiling 结构与入口声明 |
| 补偿算术 | `blas/syrk/arch35/csyrk3m_ex_math.h` | `TwoSum`、`TwoProduct`、复数重组与扩展指数 `Wide` |
| 面板计划 | `blas/syrk/arch35/csyrk3m_ex_panel_plan.h` | Produce/Multiply 共用的对角面板复用计划 |
| 设备验收测试 | `test/syrk/csyrk3m_ex/` | 1,200 条 CSV 驱动 GTest、CBLAS golden、写保护检查 |

---

## 3 详细设计

### 3.1 Host / Tiling 与异步分派设计

1. **标量位置探测与异步边界**：
   - 分别通过 `CheckPtrLocation` 探测 `alpha`、`beta` 位于 Host 或 Device。
   - Host 标量按值写入 `Csyrk3mExTilingData`；普通 Device 标量直接传指针在 handle 绑定的 stream 内异步读取，**不引入 Host 同步**。
   - 仅当 `n > 0 && k > 0 && A == nullptr && alphaOnDevice` 时，Host 在绑定 stream 上异步拷贝并同步读取 `alpha`，以区分合法 `alpha == (0, 0)` 与非法空指针 `ACLBLAS_STATUS_INVALID_VALUE`。
2. **零 GM Workspace 设计**：
   - 所有 3M 中间面板与部分和均驻留在片上 UB / L1 / L0C，**算子额外 GM Workspace 申请量为 0 字节**。
3. **路径与分块分派（无用例特化，完全按硬件与数值规律决策）**：
   - **AIV 直接路径**：`skipRank`（`k == 0` 或 `alpha == 0`）、`n <= 15`（`CSYRK3M_EX_DIRECT_MAX_N = 15`，低于 Cube `16×16` 最小硬件块）或已知标量实/虚分量绝对值 `> 64` 时进入直接路径（Device 标量在 kernel 内按同一阈值 `64` 分派）。
   - **Cube + SIMD 主路径**：`n >= 16` 且常规标量走 `MIX_AIC_1_2` 主路径。当 `n >= 256` 且 `64×64` 三角块总数 `>= availableAicCores` 时选择 `64×64` tile，否则选择 `32×32` tile，确保所有 AIC 核充分打满。
   - **核数计算**：仅枚举所选三角的 `tiles * (tiles + 1) / 2` 个块，发射 `min(availableCores, max(1, tasks))` 个 block，零无效三角计算。

### 3.2 Kernel 与单次 Launch 3M 算法设计

#### 3.2.1 三乘法（3M）对称分解与动态 L0C 累加跨度

将 $X = R + i I$ 在**同一次 kernel launch 内**分解为三次实数矩阵乘（禁止拆成三次独立 GEMM，禁止套用 Hermitian 的 $X X^H$ 公式）：

$$
P_0 = R R^T,\quad P_1 = I I^T,\quad P_2 = (R + I)(R + I)^T
$$
$$
\operatorname{Re}(X X^T) = P_0 - P_1,\quad \operatorname{Im}(X X^T) = P_2 - P_0 - P_1
$$

- **Cube 配置**：关闭 HF32，全程采用严格 FP32 `Mmad`，每次载入 `kBlock = 32` 深度，在 L0C 中累加后由 `Fixpipe` 输出部分和。
- **动态 L0C 累加跨度**：
  - `ACL_INT8`：默认累加 `128`（在 $K \le 128$ 内整数乘加与重组全部落在 FP32 精确整数域）。
  - `ACL_COMPLEX64`：默认配置下，`k <= 2048` 时每累计 `128` 项输出一次部分和，`k > 2048` 时每累计 `64` 项输出一次。若 alpha 的实部或虚部绝对值大于 `2`，跨度为 `32`。

#### 3.2.2 1:2 MIX 流水线、64 路 SIMD 向量化与 L1 双缓冲

每个 AIC 核配对两个 AIV 核（`peer0` / `peer1`），通过三角数反解映射 `(tileRow, tileCol)`：

1. **向量化 Produce（AIV → L1）**：
   - 非对角块两 AIV 分别读取行/列输入面板；对角块由 `peer0` 打包单一面板并共享给两操作数（`csyrk3m_ex_panel_plan.h` 控制复用，`peer1` 维持对称同步）。
   - MTE2 使用 `DataCopyPad` 搬入 UB（极大 `lda` 跨度走逐行回退）；随后使用 64 路 `__simd_vf__`（`AscendC::MicroAPI`）完成去交错（`DIST_DINTLV_B32`）、int8 按位精确转 FP32、$R+I$ 打包与 NZ 格式 `Scatter`，并写入 L1。
   - **L1 双缓冲**：L1 划分两组缓冲区交替使用（各自配对 `FREE` / `READY` 跨核同步事件），AIV 为下一 K 块备料与 AIC 计算当前 K 块完全并行，内核退出前回收全部事件。
2. **Cube Compute（AIC）**：
   - 等待当前 L1 槽就绪，利用 L0A/L0B 双槽依次执行 $P_0, P_1, P_2$ 三次 FP32 `Mmad`，达到跨度或 K 尾段时由 `Fixpipe` 将三个部分和写入两配对 AIV 的 UB（每 AIV 负责一半输出列）。
3. **向量化 Consume 与写保护（AIV → GM）**：
   - `SimdMergeIntermediate`：`ACL_COMPLEX64` 使用 Neumaier 单 `TwoSum` 补偿累加高低双分量并统计绝对值和 `risk`；`ACL_INT8` 使用精确整数重组并跨块保留高低双分量。
   - `SimdEpilogue`：最后一段直接从寄存器完成 `alpha * sum + beta * oldC` 与三角掩码更新（无分支 `MaskReg` 避免编译器 ISel PHI 异常）；`ACL_INT8` 路径对 `alpha*sum` 和 `beta*oldC` 均加入低寄存器开销 `TwoSum` 补偿消除 1 ULP 误差；`LOWER` 对角块在 MTE2/MTE3 前后通过 `SimdShiftLowerIn/Out` 实现 32 字节对齐的 `DataCopyPad` 读写，严格保证另一三角与 `ldc` padding 字节零修改。

#### 3.2.3 精度守卫、选择性修复与直接路径

- **抵消与非有限筛选**：`SimdMergeIntermediate` / `SimdEpilogue` 对预加损失、非有限分量及 `risk > 256 && |val| <= 2^-19 * risk` 的强抵消元素置位，标记压缩存放在 UB 起始 256 字节内（严格处于 `dav-3510` SIMT UB 8 KiB 安全窗口内）。
- **Warp 协作重算与 4M `Wide` 路径**：被标记元素由 32 线程 warp 沿 K 协作执行 `TwoProduct` + `TwoSum` 补偿重算；若出现非有限分量，进入扩展指数 `WideElementValue`（采用 4M 复乘分别形成实部与虚部），与 Netlib BLAS `cblas_zsyrk` 在 `(+Inf + i*Inf)^2 = (NaN, +Inf)` 语义完全一致。
- **小矩阵 / 短 K 直接路径**：`n <= 15 && k <= 32` 且常规标量时，采用跨核循环分配（每线程独立负责一个输出元素，执行快速原生 FP32 3M 并在非有限/抵消时自动回退补偿）；长 K 场景由 warp 协作归约；纯 beta 缩放每线程处理一个三角元素。

### 3.3 支持硬件与片上资源约束

- **适配硬件**：Ascend 950PR（`arch35` / `dav-3510`），依赖 CANN `>= 9.1.0`（编译选项固定 `-O3 -fno-fast-math -ffp-contract=off`，保留显式 `fmaf`）。
- **静态片上容量预算**（由 `csyrk3m_ex_kernel.cpp` `Buffers` 模板编译期 `static_assert` 强制约束）：

| 输出 Tile | `ACL_COMPLEX64` 每 AIV UB | `ACL_INT8` 每 AIV UB | 共享 L1（含双缓冲） | L0C（三乘积） | 额外 GM Workspace |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32×32 | 40 KiB | 32 KiB | 48 KiB | 12 KiB | **0 B** |
| 64×64 | 120 KiB | 100 KiB | 96 KiB | 48 KiB | **0 B** |

---

## 4 可维可测与实机验收分析

### 4.1 构建与自验入口

```bash
bash build.sh --ops=csyrk3m_ex --soc=ascend950

# 精度全量验收（Netlib BLAS 3.10.0 双精度参考 cblas_zsyrk，覆盖 1,000 CSV + 9 C++ 单测）
CSYRK3M_GOLDEN=double ./build/test/syrk/csyrk3m_ex/csyrk3m_ex_test --gtest_filter='-*TC_PF_*'
CSYRK3M_GOLDEN=double CSYRK3M_POINTER_MODE=device ./build/test/syrk/csyrk3m_ex/csyrk3m_ex_test --gtest_filter='-*TC_PF_*'

# 200 条 COMPLEX64 用例的系统级性能自测
CSYRK3M_GOLDEN=double msprof --output=./prof_200_sys --application='./build/test/syrk/csyrk3m_ex/csyrk3m_ex_test --gtest_filter=*TC_PF*'
```

### 4.2 Ascend 950PR 真机自测汇总（CANN 9.2.1 / Netlib BLAS 3.10.0）

本轮 200 条性能用例从系统级 `msprof` 导出的 `op_summary_*.csv` 读取内核 `Task Duration(us)`。每条用例舍弃前 5 次预热，取后 10 次有效采样的平均值。任务书 §3.3.1 指定以 `msprof op` 导出的 `OpBasicInfo.csv` 为正式证据，系统级采集方式的适用性正在向 CANN 确认。[性能采集确认](https://gitcode.com/cann/ops-blas/discussions/88#discussion-comment-f7946bb040d14d5aab35ea24f6790f15)

| 验收项目 | 实测结果 | 任务书标准 | 结论 |
| --- | --- | --- | --- |
| Host 标量模式精度（1,009 项） | `1,009 / 1,009 PASSED`（`0 FAILED`），`min matched_ratio = 0.996732`，`max_abs = 0.0078125`，`protected_changes = 0`，`nonfinite_mismatches = 0` | `matched_ratio >= 0.99`，`max_abs <= 0.01`，保护区/非有限 0 异常 | **PASS** |
| Device 标量模式精度（1,009 项） | `1,009 / 1,009 PASSED`（`0 FAILED`），全部最差指标与 Host 模式一致 | 同上 | **PASS** |
| 200 条 COMPLEX64 性能 | 单例最低 **`0.4085x`**（`TC_PF_1073`），均值 **`0.6777x`**，最高 **`1.8820x`**（`TC_PF_1139`） | 单例 `>= 0.4x`，均值 `>= 0.5x` | 系统级采集结果达到数值门槛 |
| 5 条 `ACL_INT8` 性能补充 | `5 / 5 PASS`，`0.501x ~ 1.114x`（均值 `0.743x`） | 补充采集 | **PASS** |
| 内存与接口兼容性 | 0 额外 GM workspace；完整覆盖枚举/维度/空指针/溢出错误码、`OP_C==OP_T`、对角虚部保留与 Host/Device 标量 | §2.4–§2.5、§3.4 | **PASS** |
