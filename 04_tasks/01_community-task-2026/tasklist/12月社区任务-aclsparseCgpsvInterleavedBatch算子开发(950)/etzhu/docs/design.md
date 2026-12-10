# 需求背景

## 需求来源

本设计目标是在 `cann/ops-sparse` 仓库中，为 Ascend 950（`arch35` / DAV-3510）新增单精度复数（`complex64`）交错批量五对角线性方程组求解公共算子 `aclsparseCgpsvInterleavedBatch` 及工作区查询接口 `aclsparseCgpsvInterleavedBatch_bufferSizeExt`，对标 cuSPARSE `cusparseCgpsvInterleavedBatch_bufferSizeExt` 与 `cusparseCgpsvInterleavedBatch`，算法固定为 `algo = 0`（基于 Givens 旋转的 QR 分解），同时保证既有 FP32 五对角接口 `aclsparseSgpsvInterleavedBatch` 及三对角复数接口 `aclsparseCgtsv2` 零回归。

## 背景介绍

### 应用背景与既有实现现状

五对角线性方程组常见于一维高阶有限差分、紧致差分格式、窄带离散偏微分方程及科学机器学习物理约束隐式更新模块。交错存储（interleaved layout）使同一网格行位置跨不同样本（batch）在内存中连续存放，便于 SIMT 线程束合并访存并通过正交分解（QR）稳定求解非对角占优乃至一般非对称复数五对角系统，避免稠密化带来的存储与计算爆炸。

当前 `ops-sparse` 仓库已在 [sparse/gpsv_interleaved_batch/arch35/](file:///d:/opss/ops-sparse/sparse/gpsv_interleaved_batch/arch35/gpsv_interleaved_batch_host.cpp) 提供了实数 FP32 版本 `aclsparseSgpsvInterleavedBatch`，在 [include/cann_ops_sparse.h](file:///d:/opss/ops-sparse/include/cann_ops_sparse.h#L205-L217) 定义了 `aclsparseComplex`（`{float x; float y;}`）与 `aclsparseComplex_t`（供 `aclsparseCgtsv2` 使用），但尚未提供复数 `complex64` 交错批量五对角求解能力，也未在公共头中统一导出标准字段名的 `aclsparseComplex64`。

### 数学定义与内存布局

对第 $b \in \{0, 1, \dots, \text{batchCount} - 1\}$ 个独立系统，求解 $m$ 阶复数五对角线性方程组：

$$
A^{(b)} x^{(b)} = \text{rhs}^{(b)}, \quad A^{(b)} \in \mathbb{C}^{m \times m}, \quad x^{(b)}, \text{rhs}^{(b)} \in \mathbb{C}^{m}
$$

矩阵 $A^{(b)}$ 由五条对角线数组 `ds`、`dl`、`d`、`du`、`dw` 共同刻画（相对主对角线的列偏移分别为 $-2, -1, 0, +1, +2$）：

$$
A^{(b)}_{i,j} = \begin{cases}
\text{ds}[i, b], & j = i - 2 \ge 0 \\
\text{dl}[i, b], & j = i - 1 \ge 0 \\
\text{d}[i, b],  & j = i \\
\text{du}[i, b], & j = i + 1 < m \\
\text{dw}[i, b], & j = i + 2 < m \\
0,               & \text{其它}
\end{cases}
$$

- **行主序交错布局（Row-Major Interleaved）**：逻辑形状为 `[m, batchCount]`，元素 `(i, b)` 位于线性偏移 `i * batchCount + b`。五个系数数组与右端项/解数组 `x` 均按此规则存储，每个元素为 8 字节 `aclsparseComplex64`。
- **端点零约束（调用方保证）**：对任意 $b \in [0, \text{batchCount})$，越界列对应的对角分量必须预先置零：
  - `ds[0, b] = 0`（$m \ge 1$），`ds[1, b] = 0`（$m \ge 2$）；
  - `dl[0, b] = 0`（$m \ge 1$）；
  - `du[m - 1, b] = 0`（$m \ge 1$）；
  - `dw[m - 2, b] = 0`（$m \ge 2$），`dw[m - 1, b] = 0`（$m \ge 1$）。
- **读写契约**：五个系数数组 `ds`、`dl`、`d`、`du`、`dw` 在计算过程中只读，求解前后保持逐位不变；`x` 在入口处存放 RHS，在出口处原地覆盖为解向量；仅支持 `algo = 0`（QR/Givens）。

### 接口与参数分析

| 参数名 | 参数含义 | 数据类型 | 内存位置与约束说明 |
| --- | --- | --- | --- |
| `handle` | 稀疏库上下文句柄 | `aclsparseHandle_t` | Host，非空且签名有效，关联当前设备上下文与 `aclrtStream` |
| `algo` | 算法选择器 | `int` | Host，仅支持 `0`（QR/Givens）；`1`/`2` 返回 `NOT_SUPPORTED`，其余返回 `INVALID_VALUE` |
| `m` | 方程组阶数（行数=列数） | `int` | Host，$1 \le m \le \text{INT\_MAX}$ 且尺寸/字节计算无溢出 |
| `ds, dl, d, du, dw` | 五条对角线系数数组 | `(const) aclsparseComplex64*` | Device，各含 `m * batchCount` 个元素，交错布局，4 字节对齐，满足端点零约束；求解前后逐位不变 |
| `x` | RHS 输入 / 原地解输出 | `(const) aclsparseComplex64*` | Device，至少 `m * batchCount` 个元素，交错布局，4 字节对齐；不得与系数或工作区重叠 |
| `batchCount` | 独立方程组批次数 | `int` | Host，$1 \le \text{batchCount} \le \text{INT\_MAX}$ 且 `m * batchCount` 无溢出 |
| `pBufferSizeInBytes` | 工作区查询输出字节数 | `size_t*` | Host（仅 `_bufferSizeExt`），非空可写 |
| `pBuffer` | 设备侧工作区缓冲区 | `void*` | Device（仅求解接口），`m >= 2` 时非空、128 字节对齐、容量不小于查询值且不与输入/输出重叠 |

# 需求分析

## 需求描述

在 Ascend 950（`arch35` ）平台上使用 Ascend C 实现符合公共 `aclsparseComplex64` ABI、IEEE-754 复数算术与溢出防护语义、严格参数/别名/流错误契约及 L2 受控有界工作区的高性能 `aclsparseCgpsvInterleavedBatch` 算子。

## 需求拆解

1. **公共 Complex64 ABI 与接口导出**：新增 `aclsparseComplex64`（`{float real; float imag;}`，8 字节、偏移 0/4、4 字节对齐），提供静态布局断言并导出 `aclsparseCgpsvInterleavedBatch_bufferSizeExt` 与 `aclsparseCgpsvInterleavedBatch`。
2. **数值稳定与 IEEE-754 精确语义**：
   - 采用酉实主元复数 Givens 旋转（`CgpsvGivensRealPivot` / `CgpsvGivensComplex`）结合 IEEE-754 2 的幂缩放心法（`CgpsvScaleFactors`，覆盖 $2^{-149}$ 至 `FLT_MAX` 防上溢/下溢）。
   - 采用带缩放的 Smith 复数除法（`CgpsvComplexDiv`）与实分母除法（`CgpsvDivByReal`），保留奇异/非有限输入下的 IEEE-754 `Inf`/`NaN` 与符号位传播语义（不人为截断主元）。
3. **有界槽位复用工作区规划**：通过 `kCgpsvMaxActiveSlots = 2048` 与 `kCgpsvTargetWorkspaceBudgetBytes = 64 MiB` 将高批量大阶数工作区上界控制在 64 MiB 以内（计入 `aclsparseCreate` 分配的 4 MiB 默认工作区合计 $\le 68\text{ MiB} < 112\text{ MiB}$ 950PR L2 容量），同时 `m = 1` 需 `0 B`、`m = 2` 采用全寄存器求解（工作区零读写流量）。
4. **Host 契约校验与异步并发**：完整覆盖 7 类状态码区分（`HANDLE_IS_NULLPTR`、`NOT_INITIALIZED`、`NOT_SUPPORTED`、`INVALID_VALUE`、`INSUFFICIENT_RESOURCES`、`INTERNAL_ERROR`、`EXECUTION_FAILED`）、溢出检查、设备指针与 128 B 对齐检查、地址重叠/别名校验、绑定 `aclrtStream` 异步提交及多流并发隔离。
5. **验收**：满足功能、混合容差精度（`atol = rtol = 2^-13`，通过率 $\ge 0.99$，最大有限误差 $\le \max(10^{-2}, 32 \cdot \text{ULP}(g_{\text{low}}))$）、性能（203 例 `GPU Kernel / NPU Kernel >= 0.3`）及内存门槛。

# 详细设计

## 算子分析

### 公共 Complex64 ABI 与接口定义

定义 `aclsparseComplex64`：

```c
typedef struct aclsparseComplex64 {
    float real;
    float imag;
} aclsparseComplex64;
```

- **内存布局与二进制兼容性**：`sizeof(aclsparseComplex64) == 8`、`alignof(aclsparseComplex64) == 4`、`offsetof(aclsparseComplex64, real) == 0`、`offsetof(aclsparseComplex64, imag) == 4`。与既有的 `aclsparseComplex { float x; float y; }`、C++ `std::complex<float>`、cuSPARSE `cuComplex` 及 PyTorch `torch.complex64` 二进制布局完全一致。
- **零回归隔离原则**：保留 `aclsparseComplex` 及 `typedef aclsparseComplex aclsparseComplex_t;` 不变，既有 `aclsparseCgtsv2*` 与 `aclsparseSgpsvInterleavedBatch*` 声明及实现均不做修改。在实现编译单元中添加 `static_assert` 校验 `sizeof`、`alignof`、`offsetof` 及与 `aclsparseComplex` 的布局一致性。
- **公共 C ABI 函数原型**：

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

> [!NOTE]
> `aclsparseCgpsvInterleavedBatch` 沿用对标 cuSPARSE 接口中系数指针的非 `const` 参数签名，但实现保证 `ds`、`dl`、`d`、`du`、`dw` 在设备侧仅做只读加载，执行前后逐位不变；`_bufferSizeExt` 仅依赖 `handle`、`algo`、`m`、`batchCount` 与 `pBufferSizeInBytes`，不解引用数组指针（允许为 `nullptr`）。

### 数学公式

#### 1. 五对角 QR 分解总流程

对每个独立批次 $b$，通过一系列左乘酉 Givens 旋转消去两条下对角线 `ds`（偏移 $-2$）与 `dl`（偏移 $-1$），将五对角系统等价变换为带状上三角系统 $Q^H A^{(b)} = R^{(b)}$、$Q^H \text{rhs}^{(b)} = b'^{(b)}$。Givens 填补（fill-in）会在主对角线上方产生第 4、第 5 条上对角线 $d'_4[i] = R[i, i+3]$ 与 $d'_5[i] = R[i, i+4]$：

- 若 $m = 1$：直接标量复数除法 $x[0] = \text{rhs}[0] / d[0]$。
- 若 $m = 2$：仅需对第 $(0, 1)$ 行执行一次复数 Givens 旋转消除 `dl[1]`，随后直接在寄存器内回代求解 $x[1], x[0]$。
- 若 $m \ge 3$：
  1. **初始行 $i = 1$**：因 `ds[1] == 0`，仅对第 $(0, 1)$ 行执行 `CgpsvGivensComplex` 消除 `dl[1]`，使第 0 行主元变为实非负数，并产生填补项 $d'_4[0] = s \cdot \text{dw}[1]$。
  2. **前向主循环 $i = 2, \dots, m - 1$**：
     - **Step 1**：对 $(i - 2, i)$ 行执行实主元 Givens 旋转 `CgpsvGivensRealPivot` 消除 `ds[i]`，将定型的第 $i - 2$ 行上三角因子 $(r, \text{du}', \text{dw}', d'_4, d'_5)$ 与 $b'[i - 2]$ 写回工作区及 `x`。
     - **Step 2**：对 $(i - 1, i)$ 行执行一般复数 Givens 旋转 `CgpsvGivensComplex` 消除更新后的 `dl_i`，更新滑动寄存器状态 `r_p2`（原行 $i-1$，主元变为实非负 `float`）与 `r_p1`（当前行 $i$）。
  3. **后向回代（Backward Substitution）**：
     - 行 $m - 1$：使用寄存器 `r_p1` 直接完成复数主元除法 $x[m - 1] = b'[m - 1] / d'[m - 1]$；
     - 行 $i = m - 2, \dots, 0$：利用实非负主元 `wsRealD[i]` 执行实分母除法：

$$
x_i = \frac{b'_i - u'_i x_{i+1} - w'_i x_{i+2} - d'_{4,i} x_{i+3} - d'_{5,i} x_{i+4}}{d'_i}
$$

其中超出 $m$ 范围的尾部耦合项自然为零（$d'_{4,i}$ 仅在 $i \le m - 4$ 读取，$d'_{5,i}$ 仅在 $i \le m - 5$ 读取）。

#### 2. 酉实主元复数 Givens 旋转（Step 1 / Step 2）

给定待消去列向量 $[a; b] \in \mathbb{C}^2$，构造 $2 \times 2$ 酉矩阵 $G$：

$$
G = \begin{bmatrix} c & s \\ -\bar{s} & \bar{c} \end{bmatrix}, \quad r = \sqrt{|a|^2 + |b|^2} \ge 0, \quad c = \frac{\bar{a}}{r}, \quad s = \frac{\bar{b}}{r}
$$

满足 $G^H G = I_2$ 且将 $[a; b]$ 映射为实非负主元与零元：

$$
G \begin{bmatrix} a \\ b \end{bmatrix} = \begin{bmatrix} \frac{|a|^2 + |b|^2}{r} \\ \frac{-ba + ab}{r} \end{bmatrix} = \begin{bmatrix} r \\ 0 \end{bmatrix}, \qquad
G \begin{bmatrix} u \\ v \end{bmatrix} = \begin{bmatrix} c u + s v \\ -\bar{s} u + \bar{c} v \end{bmatrix}
$$

- **Step 2 一般复数旋转（`CgpsvGivensComplex`）**：适用于 $a \in \mathbb{C}$ 的情形（$i = 1$ 初始化及所有主循环 Step 2）。由于 $G$ 的第一行输出主元始终为 $r \in \mathbb{R}_{\ge 0}$，经过 Step 2 后的 `r_p2.d` 在进入下一行 Step 1 时恒为实数且非负。
- **Step 1 实主元快速旋转（`CgpsvGivensRealPivot`）**：利用不变量 $a = r_{p2}.d \in \mathbb{R}_{\ge 0}$（$\text{Im}(a) = 0$），可得 $c = a / r \in \mathbb{R}$ 且 $\bar{c} = c$：
  - 求旋转参数省去 $\text{Im}(a)^2$ 计算及 `c.imag` 生成；
  - 旋转第 $(i - 2, i)$ 行的 4 组完整列对 $(\text{du}, \text{dl}_i)$、$(\text{dw}, d_i)$、$(d_4, \text{du}_i)$、$(b, b_i)$ 时，$c u$ 与 $\bar{c} v$ 退化为实数标量乘复数（2 次实乘替代 4 次 FMA），每组上/下行合计节省 $4 \text{ FMAs}$；第 5 组列对 $(0, \text{dw}_i)$ 省去 $c \cdot 0$ 及 $\bar{c} \cdot \text{dw}_i$ 虚部乘（合计节省 $4 \text{ FMAs}$），**每行总计节省 20 次 FMA**，同时减少寄存器占用与指令发射。

#### 3. IEEE-754 2 的幂缩放（`CgpsvScaleFactors`）

直接计算 $|a|^2 + |b|^2$ 在输入接近 `FLT_MAX` 时会上溢至 `Inf`，在输入接近次正规数 $2^{-149}$ 时会下溢至 $0$。采用指数钳位的 2 的幂无损缩放：

1. 计算 $\text{scale} = \max(|a_r|, |a_i|, |b_r|, |b_i|)$（实主元时为 $\max(a_r, |b_r|, |b_i|)$）。
2. 若 $\text{scale} \le 0.0\text{f}$，无需旋转：返回 $r = 0.0\text{f}, c = 1, s = 0$。
3. 若 $\text{scale}$ 为有限正数，提取 IEEE-754 FP32 8 位偏置指数 $e = (\text{as\_uint}(\text{scale}) \gg 23) \,\&\, \text{0xFF}$，将其钳位至闭区间 $[1, 253]$（设 $\text{twiceExponentBias} = 254$）：
   - $\text{scaleUp} = \text{as\_float}((254 - e) \ll 23) = 2^{127 - e}$；
   - $\text{scaleDown} = \text{as\_float}(e \ll 23) = 2^{e - 127}$。
   两者均为合法正规 FP32 2 的幂（位于 $[2^{-126}, 2^{126}]$），满足 $\text{scaleUp} \cdot \text{scaleDown} = 1$ 且缩放过程尾数零舍入误差。
4. 缩放后各分量幅值落在 $[2^{-23}, 4)$（正常输入落在 $[1, 4)$），其平方和 $|a'|^2 + |b'|^2 \in [2^{-46}, 64)$，绝不上溢或下溢；随后以 $\text{invNorm} = \text{rsqrtf}(\text{normSq})$ 计算 $c, s$，以 $r = \text{scaleDown} \cdot \sqrt{\text{normSq}}$ 还原范数。
5. 若输入含 `Inf` 或 `NaN`（非有限分支），不进行可能导致 `Inf * 0 = NaN` 失真的幂缩放或回退，按 IEEE-754 复数算术直接传播 `Inf`/`NaN`。

#### 4. Smith 复数除法（`CgpsvComplexDiv`）与实分母除法（`CgpsvDivByReal`）

- **Smith 复数除法（`CgpsvComplexDiv(num, den)`）**：用于 $m = 1$ 主元除法、$m = 2$ 第 1 行除法以及 $m \ge 3$ 第 $m - 1$ 行（唯一复主元 `r_p1.d`）除法。
  - 首先检查 `den` 与 `num` 的零/非有限语义：当 `den == 0` 或存在 `NaN`/`Inf` 时保留标准 IEEE-754 除法行为（例如有限非零除以 `0` 产生 `Inf`/`NaN`，不引入人造 $\epsilon$ 钳位），保证与奇异/特殊值定义一致。
  - 对一般有限非零复分母 $w = c + i d$ 与分子 $z = a + i b$，结合指数缩放避免 $c, d$ 极值场景溢出，按 $|c| \ge |d|$ 与 $|d| > |c|$ 两分支执行 Smith 公式：
    - 当 $|c| \ge |d|$：令 $t = d / c$（$|t| \le 1$），$\text{denom} = c + d \cdot t$，返回 $\frac{a + b \cdot t}{\text{denom}} + i \frac{b - a \cdot t}{\text{denom}}$；
    - 当 $|d| > |c|$：令 $t = c / d$（$|t| < 1$），$\text{denom} = c \cdot t + d$，返回 $\frac{a \cdot t + b}{\text{denom}} + i \frac{b \cdot t - a}{\text{denom}}$。
- **实分母除法（`CgpsvDivByReal(num, r)`）**：用于 Step 2 后所有实非负主元 $r \ge 0$ 的回代（$m = 2$ 第 0 行，及 $m \ge 3$ 第 $0 \dots m - 2$ 行）。直接计算 `(num.real / r, num.imag / r)`，在节省标量指令的同时严格保持 `0` 除产生 `Inf`/`NaN` 的 IEEE-754 语义。

### 支持数据类型

- 新增支持 `complex64`（`aclsparseComplex64`）。
- 不支持混合精度与其它复数/实数类型混用（FP32 由既有 `aclsparseSgpsvInterleavedBatch` 独立提供）。

### 支持形状

- 逻辑五对角维度：$1 \le m \le \text{INT\_MAX}$、$1 \le \text{batchCount} \le \text{INT\_MAX}$，且总元素数 $m \times \text{batchCount}$、地址跨度与工作区字节数不溢出。
- 仅支持非转置交错布局（`idx = i * batchCount + b`），不支持分步长（strided）、连续批（batched non-interleaved）或每组变长尺寸。

## 算子实现

### 实现方案

#### 1. Host 侧设计（`gpsv_interleaved_batch_host.cpp` / 公共校验）

##### 1.1 参数校验与错误状态码契约

`aclsparseCgpsvInterleavedBatch_bufferSizeExt` 与 `aclsparseCgpsvInterleavedBatch` 按以下优先级执行 Host 前置校验，保证**任一错误均不启动 Device Kernel**：

| 错误状态码 | 触发场景与校验规则 |
| --- | --- |
| `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` | `handle == nullptr` |
| `ACL_SPARSE_STATUS_NOT_INITIALIZED` | `aclrtGetDevice(&device) != ACL_SUCCESS`（当前线程未绑定有效 ACL 设备上下文）或库上下文未初始化 |
| `ACL_SPARSE_STATUS_INVALID_VALUE` | 1. `handle` 签名无效（`aclsparseGetStream` 校验 `kAclSparseHandleSignature` 失败）；<br>2. `_bufferSizeExt` 中 `pBufferSizeInBytes == nullptr`；<br>3. `algo < 0 \|\| algo > 2`；<br>4. `m < 1 \|\| batchCount < 1`；<br>5. 尺寸乘积 `m * batchCount`、数据跨度 `m * batchCount * 8` 溢出 `size_t` / `ptrdiff_t` / `uintptr_t`（`IsAddressSpanRepresentable`），或工作区超过 `kCgpsvMaxWorkspaceBytes`（1 TiB）；<br>6. 求解入口 `ds/dl/d/du/dw/x` 任一为空、未通过 `aclrtPointerGetAttributes` 设备归属检查（非设备指针或不属于当前 `device`）、或未满足 `alignof(aclsparseComplex64) == 4` 对齐；<br>7. `m >= 2` 时 `pBuffer == nullptr`、未按 `128` 字节对齐、或非当前设备合法设备指针；<br>8. 非法重叠别名：`x` 与任意系数数组（`ds/dl/d/du/dw`）或 `pBuffer` 地址区间重叠；`m >= 2` 时 `pBuffer` 与任意系数数组或 `x` 地址区间重叠 |
| `ACL_SPARSE_STATUS_NOT_SUPPORTED` | `algo == 1 \|\| algo == 2`（已定义的其它五对角算法，本任务明确拒绝） |
| `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES` | `m >= 2` 时通过 `aclrtMemGetAddressRange` 查询 `pBuffer` 所属设备内存分配的剩余可用字节 `allocBytes - (addr - base)` 严格小于所需工作区字节数（注：裸指针切片若位于更大预分配块内部，超出部分容量由上层封装保证，底层不对任意越界指针做必定拦截承诺） |
| `ACL_SPARSE_STATUS_INTERNAL_ERROR` | `GetAivCoreCount()` 返回 `0` 或平台信息查询失败 |
| `ACL_SPARSE_STATUS_EXECUTION_FAILED` | 采用 `clear-then-launch-then-peek` 模式：发射前调用 `(void)aclrtGetLastError(ACL_RT_THREAD_LEVEL)` 清除线程陈旧错误，发射后 `aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL) != ACL_SUCCESS` 立即返回 `EXECUTION_FAILED` |

##### 2.2 有界槽位复用工作区（Bounded Slot-Reusing Workspace）

为避免高批量大阶数时工作区膨胀超出 Ascend 950 112 MiB L2 容量并导致 HBM 峰值超标，采用**有界工作区槽位复用**策略。核心常量定义如下：

- `kCgpsvWorkspaceAlignment = 128`（Byte）
- `kCgpsvBatchPerBlock = 32`（Threads / Block）
- `kCgpsvMaxActiveSlots = 2048`（最大并发槽位数）
- `kCgpsvTargetWorkspaceBudgetBytes = 64 MiB`（`67,108,864 B`）
- `kCgpsvMaxWorkspaceBytes = 1 TiB`（`1ULL << 40`）

工作区字节数计算公式如下：

1. **$m = 1$**：`totalBytes = 0 B`（直接就地复数除法，无需工作区）。
2. **$m \ge 2$**：
   - 每个槽位需要存储 1 条实主元对角线（`float`, 4 B）与 4 条复上对角线（`du'`, `dw'`, `d4'`, `d5'`, 各 8 B `aclsparseComplex64`），单槽位每批占用：
     $$\text{perSlotBytes} = 36 \times m$$
   - 按目标预算计算可容纳槽位数并向下对齐到 Warp 粒度 `32`（当每槽超过预算时至少保留 1 槽，受 `1 TiB` 上界约束）：
     $$\text{rawBudget} = \left\lfloor \frac{\text{64 MiB}}{\text{perSlotBytes}} \right\rfloor, \quad \text{budgetSlots} = \begin{cases} \lfloor \text{rawBudget} / 32 \rfloor \times 32, & \text{rawBudget} \ge 32 \\ \max(1, \text{rawBudget}), & \text{rawBudget} < 32 \end{cases}$$
   - 实际并发槽位数：
     $$\text{activeSlots} = \min(\text{batchCount}, 2048, \text{budgetSlots})$$
   - 对齐步长与总字节数（保证每段起始 128 B 对齐：`wsRealStride` 按 32 个 `float` 对齐，`wsComplexStride` 按 16 个 `complex64` 对齐）：
     $$\text{wsRealStride} = \text{AlignUp}(m \times \text{activeSlots}, 32), \quad \text{wsComplexStride} = \text{AlignUp}(m \times \text{activeSlots}, 16)$$
     $$\text{totalBytes} = \text{wsRealStride} \times 4 + 4 \times \text{wsComplexStride} \times 8$$

当 $\text{rawBudget} \ge 32$（即 $m \le 58{,}254$）时，因 $\text{activeSlots} \le \text{budgetSlots}$，对齐前总大小 $\le 64\text{ MiB}$，加上至多约 5 个 128 B 段的微末对齐余量（$\le 640\text{ B}$）后仍严密贴近 `64 MiB`；加上 `aclsparseCreate` 预分配的 `4 MiB` 默认工作区，总驻留工作区约 `68 MiB < 112 MiB`（950PR 查询实测 L2 容量）。

##### 1.3 核函数网格调度、异步流与并发语义

- **Grid 调度**：获取 `aivCoreNum = GetAivCoreCount()`，对于 `m == 1` 取 `activeItems = batchCount`，对于 `m >= 2` 取 `activeItems = activeSlots`（当 `activeSlots > aivCoreNum * 32` 时，单块内 32 线程按 `slot += numBlocks * 32` 遍历槽位，实际工作块数 `numBlocks = min(CeilDiv(activeItems, 32u), aivCoreNum)`）。每个槽位独立按步长 `activeSlots` 遍历所属批次 `myBatch = slot, slot + activeSlots, ... < batchCount`，保证不同槽位间在工作区内完全隔离、无写冲突。
- **异步流与并发隔离**：
  - 所有核函数通过 `aclsparseGetStream(handle, &stream)` 入队到当前绑定 `stream` 后立即异步返回，**不在算子内部调用 `aclrtSynchronizeStream` 或 `aclrtSynchronizeDevice`**。
  - **同流并发**：同一 `stream` 上连续调用（甚至复用同一 `pBuffer`）按流 FIFO 语义天然串行执行，互不干扰。
  - **跨流并发**：多个不同 `stream` 上并行执行时，各路调用必须使用互不重叠的 `pBuffer` 与独立 `x` 缓冲，禁止跨流共享同一 `pBuffer`；不同批次只读共享系数指针（若互不写 `x`/`pBuffer`）可安全并发。

#### 2. Kernel 侧设计

##### 2.1 寄存器滑动状态与不变量

前向循环维护最近两行上三角化后的寄存器状态，避免对尚未定型的行反复读写全局工作区：

```cpp
struct CgpsvComplex {
    float real;
    float imag;
};

// 行 i-2 状态：Step 2 后其主元 d 必为实非负数；其 d5 恒为 0（无需字段存储）
struct CgpsvRowP2 {
    float d;
    CgpsvComplex du, dw, d4, b;
};

// 行 i-1 状态：数学不变量 r_p1.d4 == 0 且 r_p1.d5 == 0（无需字段存储）
struct CgpsvRowP1 {
    CgpsvComplex d, du, dw, b;
};
```


##### 2.2 分路径求解策略

1. **`m == 1` 零工作区路径（`CgpsvSolveM1`）**：
   - 每个线程直接按 `myBatch += numBlocks * 32` 遍历批次，读取 `dGm[myBatch]` 与 `xGm[myBatch]`，调用 `CgpsvComplexDiv` 原地写回 `xGm[myBatch]`，全程不访问工作区指针。
2. **`m == 2` 全寄存器零流量路径（`CgpsvSolveM2`）**：
   - 仅读取输入第 0、1 行（共 2 个元素/数组）到寄存器，执行一次 `CgpsvGivensComplex` 消除 `dl[1]`：
     - 第 1 行主元 `d_r1` 为复数，用 `CgpsvComplexDiv(b_r1, d_r1)` 在寄存器算得 `x_1` 并写回 `xGm[bc + myBatch]`；
     - 第 0 行主元 `d_r0` 为实非负 `float`，用 `CgpsvDivByReal(b_r0 - du_r0 * x_1, d_r0)` 在寄存器算得 `x_0` 并写回 `xGm[myBatch]`。
   - **工作区零读写流量**：`m == 2` 时 Kernel 完全不读写 `wsGm`（工作区指针仅用于兼容校验），零额外 HBM 带宽开销。
3. **`m >= 3` 前向消元 + 后向回代路径（`CgpsvProcessOneBatch`）**：
   - **工作区段基址**：
     - `wsRealD`（`__gm__ float*`）：偏移 `0`；
     - `wsDU`（`__gm__ CgpsvComplex*`）：紧随 `wsRealD + wsRealStride`；
     - `wsDW` / `wsD4` / `wsD5`（`__gm__ CgpsvComplex*`）：依次相隔 `wsComplexStride` 个复数元素；
     - 线程私有工作区下标：`idxWs = (int64_t)row * activeSlots + slot`；全局输入输出下标：`idxGm = (int64_t)row * bc + myBatch`。
   - **前向主循环**：先执行 `i = 1` 的 `CgpsvGivensComplex`，随后执行 `i = 2 .. m - 1` 的 `Step 1 (CgpsvGivensRealPivot)` + `Step 2 (CgpsvGivensComplex)`，Step 1 将第 `i - 2` 行因子写出到 `ws*[i - 2]` 和 `xGm[(i - 2) * bc + myBatch]`。
   - **尾部写回与后向回代**：
     - 循环结束后，行 $m - 1$ 仍留在寄存器 `r_p1` 中，直接执行 `x_ip1 = CgpsvComplexDiv(r_p1.b, r_p1.d)` 并写回 `xGm[(m - 1) * bc + myBatch]`（无需将复主元 `r_p1.d` 存入 `wsRealD`）；
     - 行 $m - 2$ 留在寄存器 `r_p2` 中（其 `r_p2.d` 为实非负 `float`），直接计算 `x_m2 = CgpsvDivByReal(r_p2.b - r_p2.du * x_ip1, r_p2.d)` 并写回 `xGm[(m - 2) * bc + myBatch]`（亦省去一次 `wsRealD`/`wsDU` 的全局回写与回读）；
     - 对 `m >= 4` 再依次对 `i = m - 3`（读 `wsDU, wsDW`）、`i = m - 4`（读 `wsDU, wsDW, wsD4`）及 `i = m - 5 .. 0`（读 `wsDU, wsDW, wsD4, wsD5`）执行 `CgpsvDivByReal`，保持寄存器滑窗 `x_ip1 .. x_ip4` 向后推进。由于 `wsD4`/`wsD5` 仅在有效区间 `[0, m-4]` / `[0, m-5]` 读取，且前向已完整写出 `[0, m-3]`，**无需预先对工作区做 `aclrtMemsetAsync` 清零**。


## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Ascend 950PR / 950DT（`arch35` / DAV-3510） | √ |

## 算子约束限制

- 仅支持 `algo = 0`（QR/Givens 旋转），`algo = 1` 或 `2` 返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`，其余值返回 `ACL_SPARSE_STATUS_INVALID_VALUE`。
- 仅支持 `complex64`（`aclsparseComplex64`）与行主序交错布局 `i * batchCount + b`；`m >= 1`、`batchCount >= 1`。
- 调用方必须保证端点零约束：`ds[0..1, *] = 0`、`dl[0, *] = 0`、`du[m-1, *] = 0`、`dw[m-2..m-1, *] = 0`。
- 五个系数数组求解前后逐位不变；`x` 原地覆盖输出；禁止 `x` 或 `pBuffer` 与输入数组或彼此发生地址重叠。
- `m >= 2` 时 `pBuffer` 必须为 128 字节对齐的设备内存且容量不小于 `aclsparseCgpsvInterleavedBatch_bufferSizeExt` 返回值；跨 `stream` 并发调用须使用互不重叠的 `pBuffer` 与 `x`。
- 对奇异或严重病态输入，算子不做人造主元截断，遵循 IEEE-754 除法语义产生 `Inf`/`NaN`；常规有限数值验收要求输入矩阵非奇异且适于 QR 求解。

# 可维可测分析

## 精度标准/性能标准

| 验收项 | 验收标准与测试设计 | 标准来源 | 当前状态 |
| --- | --- | --- | --- |
| 公共 ABI 与 C++ UT/ST | 验证 `aclsparseComplex64` 布局（8 B，偏移 0/4，4 B 对齐）；`algo=0`、无效/不支持 `algo`、`handle` 为空/无效/未初始化设备上下文、尺寸溢出、`m=1`（`0 B`）与 `m=3`、`batchCount=1` 边界、128 B 对齐/未对齐 `pBuffer`、容量不足（`INSUFFICIENT_RESOURCES`）、非法别名重叠、系数只读不变性、重复调用确定性、同/跨 `stream` 并发隔离及既有 `aclsparseSgpsvInterleavedBatch` / `aclsparseCgtsv2` 零回归 | 任务书第 2.2~2.4、3.2、4 节 | **待实机验证** |
| 常规精度（ATK 200 固定 + 800 随机） | 以独立 CPU `complex128` QR 求解为唯一 Golden，实部与虚部分别按 FLOAT32 混合容差 `atol = rtol = 2^-13` 验收：逐点通过率 $\ge 0.99$，最大有限绝对误差 $\le \max(10^{-2}, 32 \cdot \text{ULP}(g_{\text{low}}))$；覆盖代表用例 `ACC-001`（`7, 3`）、`ACC-002`（`1023, 16`）、`ACC-003`（`257, 64`）与 `m=3` / `batchCount=1` 边界 | 任务书第 3.2 节与混合容差标准 | **待实机验证** |
| 特殊值与奇异输入专项 | 单独分类统计含 `NaN`/`Inf`、零主元、奇异/病态及极端尺度（次正规至大尺度）输入：校验返回状态、已定义数值位置的 `NaN`/`Inf` 掩码与正负号、保护区与系数逐位不变及 `complex128` 残差 `\|\|A*x - rhs0\|\|_∞`；同批内正常系统继续与 CPU Golden 比对 | 任务书第 3.2 节 | **待实机验证** |
| 性能标准（203 例） | 使用冻结 `official_performance.json`（含 `P-001 (4096, 32)`、`P-002 (16384, 8)`、`P-003 (1024, 256)`），在相同 `warmup >= 10`、`repeat >= 30` 口径下归集 solve Kernel 中位耗时（Event 供参考），全部 203 例满足 `GPU solve Kernel 中位数 / NPU solve Kernel 中位数 >= 0.3` | 任务书第 3.3 节 | **待实机验证** |
| 内存与 L2 Workspace 标准 | 记录输入就绪基线、全过程总峰值与额外峰值（`peak - baseline <= max(16 MiB, 1.5 * GPU 额外峰值)`）；对于 `> 500 MiB` 规模（如 `MEM-001 (4096, 4096)` 逻辑数据量 `768 MiB`）满足工作区路线：显式查询最大 `<= 64 MiB`（`MEM-001` 为 `63.00 MiB`）+ 默认句柄工作区 `4 MiB <= 68 MiB < 112 MiB`（实机需附 `ACL_DEV_ATTR_L2_CACHE_SIZE` 查询值） | 任务书第 3.1、3.4 节 | **待实机验证** |


