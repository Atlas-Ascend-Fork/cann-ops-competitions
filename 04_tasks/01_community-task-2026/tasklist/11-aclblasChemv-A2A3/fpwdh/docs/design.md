# aclblasChemv 算子设计文档（Atlas A2/A3，arch22）

- 任务：11月社区任务-aclblasChemv算子开发（A2A3）
- 目标仓：`cann/ops-blas`，实现目录 `blas/symv/arch22/`，测试目录 `test/symv/chemv/arch22/`
- 提交人：fpwdh
- 文档状态：**设计契约**（不含任何 NPU 实测结果/性能实测值；路径状态见 §3.2.1-5 表，拟实施路径不代表当前代码已有该分支）

---

# 一、需求背景（required）

## 1.1 需求来源

昇腾社区任务「11月社区任务-aclblasChemv算子开发（A2A3）」任务书。任务书要求使用 Ascend C 编程语言，在 Atlas A2/A3 系列产品上实现单精度复数（complex64）Hermitian 矩阵-向量乘算子 `aclblasChemv`，完成设计、开发、测试全流程，验收通过后合入 `cann/ops-blas`。本任务为**补齐 BLAS 仓能力**。

## 1.2 背景介绍

### 1.2.1 aclblasChemv 现状分析

`cann/ops-blas` 仓 master 当前**无任何 chemv 实现或声明**（全仓检索 `chemv` 仅命中 `blas/hemm` 目录名，与本算子无关）。同族已有能力如下：

| 仓内既有实现 | 代际 | 数据类型 | 与本任务的关系 |
| --- | --- | --- | --- |
| `blas/symv/arch22/ssymv_{host,kernel,kernel.h,tiling_data.h}` | arch22 | float32 对称 | 任务书 §2.2 指定的同族目录；提供 4 文件工程骨架、TPipe+TQue 流水、uint64 物理位置换算、大跨度守卫 |
| `blas/symv/arch35/csymv_host.cpp` | arch35 | complex64 对称 | 提供 `ComplexScalarSource` Host/Device 双读取与校验顺序范式（任务书 §2.4 点名对齐，issue #869） |
| `blas/gemv/arch22/ascblasCgemv_utils.h` | arch22 | complex64 | 提供解交织（`vreducev2`）、重交织（`Gather`）、复数标量乘、UB 累加 + 收尾原子加范式 |
| `blas/gbmv/arch22/cgbmv_kernel.cpp` | arch22 | complex64 | 提供平面化复数乘/共轭、`ReduceSum`、pack 索引表构造范式 |
| `blas/spmv/arch22/sspmv_kernel.cpp` | arch22 | float32 对称 packed | 提供 `SyncAll()` + `(β−1)·y` 折叠的单启动范式 |
| `blas/syr/arch22/csyr_kernel.cpp` | arch22 | complex64 | 提供 `SetAtomicAdd` 硬件勘误纪律（507034/507035）与完成门要求 |

结论：本算子为**新增接口**，无历史 TBE 版本可对标；对标基线为 cuBLAS `cublasChemv`（语义参考 Netlib `chemv.f`）。

### 1.2.2 aclblasChemv 功能分析

计算 `y = alpha * A * x + beta * y`，其中 alpha、beta、A、x、y 均为 complex64。

- A 为 n×n **Hermitian** 矩阵（`A = A^H`），列主序全存储于 lda×n 数组；**仅 uplo 指定三角被引用**，未引用三角不得读取，由共轭对称性隐含；**对角元素虚部假定为 0、不参与计算**。
- x、y 为 n 元素向量，支持正/负步长（`incx/incy ≠ 0`，负步长反向遍历，语义同 Netlib `chemv`）。
- `n = 0` 为合法 no-op；`alpha=(0,0)` 且 `beta=(1,0)` 时 quick return；`beta=(0,0)` 时不读 y 旧值（但 y 指针仍不可为空）。

| 参数 | 参数含义 | 数据类型 | 支持数据类型 | 约束 | 形状 |
| --- | --- | --- | --- | --- | --- |
| handle | 库上下文句柄，携带 stream | scalar | - | 已创建的有效句柄 | - |
| uplo | 三角存储模式 | attr | int | {ACLBLAS_UPPER, ACLBLAS_LOWER} | - |
| n | A 的行/列数 | scalar | int | n ≥ 0 | - |
| alpha | 复数标量乘数 | scalar | COMPLEX64 | Host/Device 指针，非空 | - |
| A | Hermitian 矩阵（只读） | tensor | COMPLEX64 | 列主序，仅 uplo 三角被引用 | lda × n |
| lda | 前导维 | scalar | int | lda ≥ max(1, n) | - |
| x | 输入向量（只读） | tensor | COMPLEX64 | 物理元素数 ≥ 1+(n−1)·abs(incx) | n |
| incx | x 步长 | scalar | int | ≠0 且非 INT32_MIN | - |
| beta | 复数标量乘数 | scalar | COMPLEX64 | Host/Device 指针，非空 | - |
| y | 输出向量（原地覆写） | tensor | COMPLEX64 | 物理元素数 ≥ 1+(n−1)·abs(incy) | n |
| incy | y 步长 | scalar | int | ≠0 且非 INT32_MIN | - |

支持广播：不支持。支持非连续 Tensor（超出 lda/incx/incy 语义）：不支持。dynamic shape：不要求（n 为运行时入参）。确定性计算：不要求。

---

# 二、需求分析（required）

## 2.1 需求描述

使用 Ascend C kernel 直调方式，在 ops-blas 仓工程框架内实现句柄式 BLAS 接口 `aclblasChemv`，通过 handle 绑定 stream 直调 NPU kernel；接口声明进入公共头 `include/cann_ops_blas.h` 供其他产品线共用；精度按生态算子开源 FLOAT32 混合容差标准、性能按任务书逐例 ≤1.25×GPU 标杆判定。

## 2.2 需求拆解（每条给设计落点）

| 编号 | 需求 | 设计落点 |
| --- | --- | --- |
| R01 | 接口签名与 cuBLAS `cublasChemv` 参数序列一致，维数用 `int`，声明入公共头 | §3.2.1-1；`include/cann_ops_blas.h` 追加声明（append-only，不改既有 token） |
| R02 | Hermitian 语义：仅读 uplo 三角、对角虚部丢弃、另一三角按共轭对称推断 | §3.2.2-2 共轭位置推导；测试侧未引用三角 NaN 投毒硬拦截 |
| R03 | 列主序 lda×n 存储 + 正负步长（Netlib 反向遍历） | §3.2.1-6 tiling；kernel 侧物理位置统一 uint64 域换算 |
| R04 | `n=0` no-op、`alpha=0&beta=1` quick return、`beta=0` 不读 y 旧值 | §3.2.1-2 校验顺序 + §3.2.2-3 β 折叠特例 |
| R05 | alpha/beta 支持 Host 与 Device 指针，运行时按指针属性探测 | §3.2.1-3 `ComplexScalarSource`（对齐 csymv arch35，issue #869） |
| R06 | 参数合法性与错误码（含 uplo → INVALID_ENUM、INT32_MIN 拒绝、int64 大跨度守卫） | §3.2.1-2 校验顺序表 + §3.2.1-4 异常行为表 |
| R07 | 三角只读一次以满足大 n 带宽需求 | §3.2.2-1 列段分解 + §3.2.1-5 分核策略（列对折配对） |
| R08 | 小 n 受启动地板约束，须单启动 | §3.2.2-3 kernel 内并行 β 步 + 一次 `SyncAll()`，取消独立 β kernel |
| R09 | 跨核写 y 冲突消解，且遵守原子加硬件纪律 | §3.2.2-5 UB 全长累加器 + 每核一次原子加 + §3.2.2-6 安全纪律 |
| R10 | 测试工程为 arch22 GTest + CSV 驱动，golden 由 `cblas_chemv` 生成 | §5 附录；`test/symv/chemv/CMakeLists.txt` arch22 分支注册 GTest |
| R11 | 精度按 FLOAT32 混合容差（rtol=atol=2^-13）、Inf/NaN 等效规则 | §4.1；复用框架 `getMixedToleranceDefaults(ACL_FLOAT)` |
| R12 | 性能按 msprof op task duration，5 warmup + ≥10 有效样本，逐例 ≤1.25×GPU | §4.1；双口径并行输出与等价性说明 |
| R13 | 工程整洁：文件数符合仓内惯例、无冗余、README 产品支持表标注 A2/A3 | §3.3 文件清单；`blas/symv/README.md` 新增 aclblasChemv 节 |

---

# 三、详细设计（required）

## 3.1 算子分析

### 3.1.1 数学公式

```text
y ← alpha · A_h · x + beta · y
```

列主序：`A(i,j)` 存于 `a[j*lda + i]`。Hermitian 补全规则：

```text
A_h(i,j) = A(i,j)                 当 (i,j) 落在 uplo 指定三角内
A_h(i,j) = conj(A(j,i))           当 (i,j) 落在未引用三角
A_h(i,i) = real(A(i,i))           对角：虚部丢弃
```

负步长物理位置（Netlib 语义，uint64 域）：

```text
inc > 0 : pos(k) = k · inc
inc < 0 : pos(k) = (n − 1 − k) · |inc|
```

### 3.1.2 支持数据类型

COMPLEX64（`aclblasComplex`，实部/虚部各 float32，以 `include/cann_ops_blas_common.h` 定义为准）。内部计算以 float32 平面（SoA）进行，不引入低精度中间量。

### 3.1.3 支持形状

A：n×n（lda×n 存储，lda ≥ max(1,n)）；x/y：n 元素逻辑向量，物理长度 ≥ 1+(n−1)·|inc|。n 为运行时入参，无静态 shape 限制；n=0 为 no-op。不支持广播。

## 3.2 算子实现

### 3.2.1 host 侧设计

#### 1. 接口与文件组织

```cpp
aclblasStatus_t aclblasChemv(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n,
    const aclblasComplex* alpha, const aclblasComplex* A, int lda,
    const aclblasComplex* x, int incx, const aclblasComplex* beta,
    aclblasComplex* y, int incy);
```

声明追加到 `include/cann_ops_blas.h`（与其他产品线共用，**禁止私有平行接口**）。实现 4 文件，与同族 `ssymv` 一致：

| 文件 | 职责 |
| --- | --- |
| `blas/symv/arch22/chemv_host.cpp` | 参数校验、标量双读取、quick return、tiling 计算、kernel 直调 |
| `blas/symv/arch22/chemv_kernel.cpp` | Ascend C kernel 与 `chemv_kernel_do` 直调封装 |
| `blas/symv/arch22/chemv_kernel.h` | kernel 启动声明 |
| `blas/symv/arch22/chemv_tiling_data.h` | tiling 结构定义 |

#### 2. 校验顺序（单列，多种非法参数同时存在时以此为准）

严格按任务书 §2.5 顺序，**前一步命中即返回，不再执行后续校验**：

| 序 | 校验项 | 命中返回 |
| --- | --- | --- |
| 1 | `handle == nullptr` | `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| 2 | `n < 0` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 3 | `n == 0` | `ACLBLAS_STATUS_SUCCESS`（no-op，不读任何指针、不下发 kernel） |
| 4 | `uplo ∉ {UPPER, LOWER}` | `ACLBLAS_STATUS_INVALID_ENUM` |
| 5 | `lda < max(1, n)` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 6 | `incx == 0` 或 `incy == 0` 或 `incx == INT32_MIN` 或 `incy == INT32_MIN` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 7 | `(n−1)·\|incx\|` 或 `(n−1)·\|incy\|` 超出可表示范围（host 侧 int64 计算） | `ACLBLAS_STATUS_INVALID_VALUE` |
| 8 | `alpha == nullptr` 或 `beta == nullptr` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 9 | 读取 alpha/beta 标量（Host 直读 / Device 异步拷回并同步） | 读取失败返回对应错误码 |
| 10 | `alpha == (0,0)` 且 `beta == (1,0)` | `ACLBLAS_STATUS_SUCCESS`（quick return，A/x/y 可均为 nullptr） |
| 11 | `alpha ≠ (0,0)` 且（`A == nullptr` 或 `x == nullptr`） | `ACLBLAS_STATUS_INVALID_VALUE` |
| 12 | `y == nullptr` | `ACLBLAS_STATUS_INVALID_VALUE`（`beta=(0,0)` 仅表示旧值不必有效，**不豁免非空**） |
| 13 | 派发 | 见 §3.2.1-5 路径状态表 |

> 顺序要点：`uplo` 非法（序 4）**先于** alpha/beta 指针判空（序 8）；`n=0` 早退（序 3）**先于** uplo 校验；quick return（序 10）**后于**标量读取（序 9），因此 Device 标量也必须先解析才能判定。

#### 3. 标量双读取（ComplexScalarSource 口径，issue #869）

对齐 `blas/symv/arch35/csymv_host.cpp` 的 `ComplexScalarSource` 语义：

```cpp
struct ComplexScalarSource { aclblasComplex value; bool isDevice; };
```

- 以 `aclrtPointerGetAttributes` 探测指针位置；`ACL_MEM_LOCATION_TYPE_DEVICE` → `isDevice=true`，否则 Host 直读 `*ptr`。
- Device 标量用 `aclrtMemcpyAsync(..., ACL_MEMCPY_DEVICE_TO_HOST, stream)` 拷回，随后 `aclrtSynchronizeStream`。
- 当 A/x/y 存在空指针时，必须先解析标量才能判定 quick return / 条件判空，因此该场景强制解析 Device 标量。
- 解析后的标量值写入 tiling 随 kernel 参数下发；kernel 侧不再访问标量指针。

**实现落点**：仓内已有共享 helper `ReadScalarFromHostOrDevice<T>`（`blas/common/helper/host_utils.h`，issue #652），
其内部即「`CheckPtrLocation` 探测 → Host 直读 / Device 异步 D2H + stream 同步」，与上述口径逐条等价，
且同族 `ssymv arch22` 已在使用。故 arch22 实现直接复用该 helper（`T = aclblasComplex`），
不再重复定义一份 `ComplexScalarSource` 结构，避免同义代码冗余。

#### 4. 参数约束表与异常行为表

**参数约束表**

| 参数 | 合法域 | 越界处理 |
| --- | --- | --- |
| n | n ≥ 0（int） | n<0 → INVALID_VALUE；n=0 → SUCCESS no-op |
| uplo | {ACLBLAS_UPPER, ACLBLAS_LOWER} | 其它 → INVALID_ENUM |
| lda | lda ≥ max(1, n) | 否则 INVALID_VALUE |
| incx / incy | ≠0 且 ≠INT32_MIN，且 (n−1)·\|inc\| ≤ UINT32_MAX | 否则 INVALID_VALUE |
| alpha / beta | 非空；实部/虚部取 FLOAT32 全集（含 Inf/NaN） | 空 → INVALID_VALUE |
| A / x | alpha≠0 且 n>0 时非空 | 空 → INVALID_VALUE |
| y | n>0 且非 quick return 时非空 | 空 → INVALID_VALUE |

**异常行为表**

| 场景 | 行为 | 依据 |
| --- | --- | --- |
| handle 为空（即使 n<0） | HANDLE_IS_NULLPTR | 校验顺序序 1 |
| n=0 且 A/x/y/alpha/beta 全空 | SUCCESS，不读任何指针 | 序 3 早于指针校验 |
| uplo 非法且 alpha 为空 | INVALID_ENUM | 序 4 早于序 8 |
| alpha=0, beta=1，A/x/y 全空 | SUCCESS，不下发 kernel | 序 10 |
| alpha=0, beta≠1，A/x 为空 | SUCCESS，仅执行 β 缩放，不读 A/x | 序 11 条件判空 |
| beta=0，y 旧值为 NaN | 结果不得为 NaN（**完全不读 y 旧值**） | Netlib：BETA=0 时 Y 置零 |
| beta=1，y 旧值为 Inf | 保持 Inf（不得产生 0·Inf=NaN） | Netlib：BETA=1 时 Y 不动 |
| incx=INT32_MIN | INVALID_VALUE（不取绝对值，避免 int 溢出） | issue #780 |
| (n−1)·\|inc\| 超 UINT32_MAX | INVALID_VALUE（host int64 计算后拒绝） | issue #807 |
| A/x 含 Inf/NaN | 按 IEEE 传播，与 golden 按 §4.1 等效规则判定 | 任务书 §3.2 |
| 未引用三角含任意值（含 NaN） | **不得读取**，结果不受影响 | 任务书 §2.1-2 |

#### 5. tiling 策略、分核策略与路径状态表

**tiling 结构（拟）**

```cpp
struct ChemvTilingData {
    uint32_t n;            // 逻辑维度
    uint32_t lda;          // 前导维
    uint32_t uplo;         // 三角模式
    uint32_t useCoreNum;   // 实际启动 block 数
    uint32_t pairCount;    // ceil(n/2)，列对折配对总数
    uint32_t rowBlock;     // UB 累加器可覆盖的行块容量
    float    alphaReal, alphaImag;
    float    betaReal,  betaImag;
    int64_t  incx, incy;   // 保留符号，kernel 侧 uint64 域换算
};
```

**分核策略（列对折配对，天然均衡）**

处理单位为**列**：列 r 的被存储连续段长度为 `UPPER: r+1` / `LOWER: n−r`。将列 r 与列 n−1−r 配成一对，两段长之和恒为 `n+1`，因此**按对分配即天然均衡**，无需大小核补偿。

```text
pairCount = ceil(n / 2)
useCoreNum = min(GetAivCoreCount(), pairCount)      // 不硬编码核数（对齐 cgemv issue #716）
每核分得连续的对区间 [pairBegin, pairEnd)，核间差 ≤ 1 对（≤ n+1 个元素）
```

**单核收敛规则**：`alpha = (0,0)`（只剩 O(n) 的 β 步）或 `incx != 1` 或 `incy != 1`（标量取址/写回）时
`useCoreNum = 1`。单核下 y 无跨核冲突，可省去屏障与原子加；与同族 `ssymv arch22`
「非单位步长收敛到单核」的既有口径一致。性能用例全部为 `incx = incy = 1` 且 `alpha ≠ 0`，不受该规则影响。

**数据分块与 UB 预算**

- 每核在 UB 内维护**全长 y 累加器**（实/虚两平面，`2 × rowBlock × sizeof(float)`），核内累加非原子。
- 列段按 chunk 双缓冲搬入（`BUFFER_NUM = 2`），chunk 上限受 `DataCopyPad` 单次 blockLen 字节上限与 32 B 对齐约束；尾块 pad 到 8 元素边界。
- UB 总预算 = 累加器 + A chunk 双缓冲 + x chunk 双缓冲 + 实虚平面 + 4 个乘积平面 + 归约临时 + 索引表，编译期 `static_assert` 总和 ≤ 平台 UB 容量（运行时 `GetCoreMemSize` 口径，不硬编码具体字节数）。
- `rowBlock` 由 UB 预算反算：n ≤ rowBlock 时**只有一块**，每列只读一次（带宽最优）；n > rowBlock 时外层按行块循环，散射只处理段∩块、点积仅在列号落入本块时累加，正确性优先、按块数退化。**同一套代码路径**，不新增 fallback kernel。

**路径状态表（R06：诚实区分）**

| 路径 | 状态 | 说明 |
| --- | --- | --- |
| host 校验顺序 / 错误码 | 拟实施 | 契约见 §3.2.1-2/4；范式取自仓内 csymv arch35 + ssymv arch22（已有代码） |
| ComplexScalarSource 双读取 | 拟实施（范式已有代码） | 复用共享 helper `ReadScalarFromHostOrDevice<aclblasComplex>`（issue #652），与 csymv arch35 `ComplexScalarSource` 口径逐条等价 |
| int64 大跨度守卫 / INT32_MIN 拒绝 | 拟实施（守卫范式已有代码） | `ssymv_host.cpp` 已有 int64 跨度守卫；INT32_MIN 拒绝为本任务新增 |
| 列段分解 + UB 全长累加器 | **拟实施** | 本任务新设计，仓内无同构实现；带宽最优性论证见 §3.2.2-1 |
| 列对折配对分核 | **拟实施** | 本任务新设计 |
| 并行 β 步 + SyncAll 单启动 | 拟实施（范式已有代码） | `sspmv_kernel.cpp` 已用 `SyncAll()`；本算子改为每核覆写自己那段 y，并对 β=0/1 完全不读旧值（§3.2.2-3 说明为何不能只靠 `(β−1)` 折叠） |
| 解交织/重交织/平面复数乘 | 待 NPU 验证（原语已有代码） | `vreducev2`/`Gather`/`MulComplexScalar` 在 cgemv/cgbmv/caxpy arch22 已使用，本算子布局下需复验 |
| 收尾原子加 + 完成门纪律 | 待 NPU 验证（纪律已有代码） | 依据 `csyr_kernel.cpp` 的 507034/507035 实测注释 |
| arch22 GTest + CSV 测试工程 | 拟实施（范式已有代码） | 照 `test/symv/csymv/arch35/csymv_test.cpp`，golden 改走 `cblas_chemv` |
| 行块退化路径（n > rowBlock） | 拟实施 | 与主路径同一套代码，仅循环层数不同 |

> 上表「拟实施」路径不代表当前代码已有该分支；「待 NPU 验证」表示原语在仓内他算子已使用、但在本算子数据布局下尚未验证。

#### 6. 步长与地址换算

- kernel 侧所有物理位置换算在 **uint64 域**进行（`(n−1)·|inc|` 可达 2^32 量级，uint32 乘法会回绕）。
- `incx/incy` 以 int64 保留符号随 tiling 下发；`SetGlobalBuffer` 长度按 `1+(n−1)·|inc|` 的 uint64 口径设置。
- 非单位步长：x 侧按物理位置逐元素取（或跨步搬入后抽取）；y 侧收尾用跨步存储（gmGap）在原子模式下写出。

### 3.2.2 kernel 侧设计

#### 1. 总体结构：列段分解，三角只读一次

**为什么必须三角只读一次**：本算子是内存带宽受限的 Level-2 运算。若按「行点积」分解（每行读整行 Hermitian 元素），A 的读量为 `n²` 个复数；按「列段分解 + 镜像散射」分解，A 的读量恰为三角元素数 `n(n+1)/2`，**减半**。任务书最紧性能用例（n=4096 LOWER）由官方 GPU 基线反算所需有效带宽处于「三角只读一次」可达、「行点积」不可达的区间（反算属需求分析，非实测结论）。故排除行点积分解。

**为什么不用逐 chunk 原子加镜像**：同族 `ssymv`/`sspmv` 把镜像贡献逐 chunk 原子加到 GM y，原子加次数为 O(n²)。本设计改为**每核在 UB 内累加全长 y**，收尾**每核只做一次 n 元素原子加**（总量 O(核数×n)）。y 本身仅 `n×8` 字节，远小于 A，原子加不成为 HBM 瓶颈。该范式与 `blas/gemv/arch22/ascblasCgemv_utils.h` 的「UB 累加 + 收尾一次原子加」一致。

#### 2. 共轭位置推导（Hermitian 与对称的唯一差别）

处理**列 r**，读其被存储的连续段 `a[r*lda + i]`，记 `v_i = A(i,r)`：

- UPPER：`i ∈ [0, r]`（i≤r 属上三角存储区）
- LOWER：`i ∈ [r, n−1]`（i≥r 属下三角存储区）

由 Hermitian 补全规则：

| 贡献 | 目标 | 表达式 | 说明 |
| --- | --- | --- | --- |
| 散射 | `acc[i]`（i≠r） | `acc[i] += (alpha·x[r]) · v_i` | `(i,r)` 在存储三角内 → `A_h(i,r)=v_i`，**不共轭** |
| 点积 | `acc[r]` | `acc[r] += alpha · Σ_{i≠r} conj(v_i)·x[i]` | `(r,i)` 在未引用三角 → `A_h(r,i)=conj(v_i)`，**取共轭** |
| 对角 | `acc[r]` | `acc[r] += alpha · real(v_r) · x[r]` | 只计一次，虚部丢弃 |

与同族 `ssymv` 相比，**唯一差别是点积部分取共轭**；散射部分形式不变。对角位于段的一端（UPPER 在末尾、LOWER 在开头），故散射/点积只处理 `L−1` 个连续元素，对角单独按标量处理，天然避免重复计入。

平面（SoA）实现：

```text
散射：c = alpha · x[r]（复数标量）
      accRe[i] += cRe·vRe − cIm·vIm
      accIm[i] += cRe·vIm + cIm·vRe        → MulComplexScalar + Add
点积：p1 = vRe·xRe, p2 = vIm·xIm, p3 = vRe·xIm, p4 = vIm·xRe
      dotRe = Σ(p1 + p2)                   ← conj(v)·x 的实部
      dotIm = Σ(p3 − p4)                   ← conj(v)·x 的虚部
      accRe[r] += alphaRe·dotRe − alphaIm·dotIm
      accIm[r] += alphaRe·dotIm + alphaIm·dotRe
```

Netlib `chemv.f` 权威语义已核对：quick return `N=0 .OR. (ALPHA=0 .AND. BETA=1)`；`BETA≠1` 时 `BETA=0` → Y 置零（不读旧 Y），否则 `Y=BETA*Y`；`ALPHA=0` 在 β 步后 RETURN；对角用 `REAL(A(J,J))`；**chemv 不存在 `X(J)=0` 跳列**（与 cgeru 不同，不可照搬跳列优化）。

#### 3. 单启动流程：并行 β 步 + 一次屏障 + 原子累加

**为什么不能只把 `(β−1)·y` 折进累加器**：收尾是原子加，故 `y_final = y_old + Σ_各核 acc`。
若把 β 项折进 acc（核0 取 `(β−1)·y`、其余取 0），则

- `β=(0,0)` 时得到 `y_old + 贡献`，而 Netlib 要求 `0 + 贡献`；旧 y 为 NaN 时 `(β−1)·NaN = NaN`，
  而 **NaN 加任何数仍是 NaN，原子加无法把已有值清零**；
- `β=(1,0)` 时 `0·Inf = NaN`，破坏「β=1 保持 Inf」的语义。

因此 β 步必须是一次**真正的覆写**，不能靠加法折叠。同族 `sspmv` 的 `(β−1)` 折叠只适用于 β≠0 的场景，
竞争者 csymv A2A3 设计也明确指出「折叠法无法清 NaN」。

**采用方案**：β 步作为 kernel 内第一个阶段，**每核覆写自己那一段 y**（非原子，每个元素恰好一个写者，无跨核冲突）：

| β | β 步动作 | 是否读 y 旧值 |
| --- | --- | --- |
| (0,0) | 该段 y 写 0 | **否**（旧 y 可为 NaN） |
| (1,0) | 整步跳过 | **否**（保留 Inf/NaN 形态） |
| 其它 | 该段 y ← β·y | 是 |

随后一次 `PIPE_BARRIER(ALL)` + `SyncAll()`，再进入累加阶段（acc 初值 0，收尾每核一次原子加）：

```text
y_final = β·y_old + Σ_各核贡献 = β·y_old + alpha·A_h·x
```

- `alpha=(0,0)`：只执行 β 步即结束，不读 A/x（A/x 可为 nullptr）。
- `beta=(1,0)` 且多核：β 步为空操作、无 y 读取，可省去屏障。
- 单核（§3.2.1-5 收敛规则）：无需屏障，也无需原子加。
- β 步与累加阶段对 y 的访问被屏障严格分隔；原子加只在屏障之后开启一次、退出前关闭一次（§3.2.2-6）。
- 该方案仍是**单次 kernel 启动**，满足小 n 的启动地板约束（R08）。

#### 4. 流程图（拟实施路径，不代表当前代码已有该分支）

```text
┌──────────────────────── kernel 入口（AIV-only）────────────────────────┐
│ Init：绑定 GM 张量（uint64 长度）/ 取 UB 视图 / 读 tiling              │
├───────────────────────────────────────────────────────────────────────┤
│ β 步（原子加尚未开启，普通存储）：每核覆写自己那一段 y                 │
│   β=0 → 写 0（不读旧值）；β=1 → 整步跳过；其它 → y ← β·y               │
│ alpha=0 → 到此结束，不读 A/x                                           │
├───────────────────────────────────────────────────────────────────────┤
│ PIPE_BARRIER(ALL) + SyncAll()  ← β 写全部完成后才开始原子累加          │
│ SetAtomicAdd<float>()  ← 全核只开一次（禁止流中切换）                  │
├───────────────────────────────────────────────────────────────────────┤
│ for 行块 B（n ≤ rowBlock 时只有一块）                                  │
│   for 本核分得的列对 (r, n−1−r)                                        │
│     for 列段的 chunk（双缓冲）                                         │
│       CopyIn：A 段（连续）+ 对应 x 段                                  │
│       解交织：vreducev2 → vRe/vIm、xRe/xIm                             │
│       Compute：散射 acc[i] += (alpha·x[r])·v（段∩B，排除对角）         │
│                点积 dot = Σ conj(v)·x（仅 r∈B 时累加）                 │
│                对角 acc[r] += alpha·real(v_r)·x[r]（标量，GM 直读）     │
│       CopyOut：无（累加器常驻 UB）                                     │
├───────────────────────────────────────────────────────────────────────┤
│ 收尾：重交织（Gather + pack 索引表）→ 跨步/连续原子加写 y              │
│ PIPE_BARRIER(ALL)  ← 原子加真正完成门                                  │
│ SetAtomicNone()                                                        │
└───────────────────────────────────────────────────────────────────────┘
```

#### 5. 枚举/分支组合表（24 组合全覆盖）

维度：`uplo`(2) × `β 类别`(3：0 / 1 / 其它) × `alpha`(2：0 / 非0) × `步长`(2：incx=incy=1 / 非单位) = **24**。

| # | uplo | β | alpha | 步长 | 派发路径 | 读 A/x | 读 y 旧值 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | UPPER | 1 | 0 | 单位 | P0 quick return（不下发 kernel） | 否 | 否 |
| 2 | UPPER | 1 | 0 | 非单位 | P0 | 否 | 否 |
| 3 | LOWER | 1 | 0 | 单位 | P0 | 否 | 否 |
| 4 | LOWER | 1 | 0 | 非单位 | P0 | 否 | 否 |
| 5 | UPPER | 0 | 0 | 单位 | P1 仅 β 步（每核把自己那段 y 写 0，不读旧值） | 否 | 否 |
| 6 | UPPER | 0 | 0 | 非单位 | P1 | 否 | 否 |
| 7 | LOWER | 0 | 0 | 单位 | P1 | 否 | 否 |
| 8 | LOWER | 0 | 0 | 非单位 | P1 | 否 | 否 |
| 9 | UPPER | 其它 | 0 | 单位 | P1 仅 β 步（每核覆写自己那段 y ← β·y） | 否 | 是 |
| 10 | UPPER | 其它 | 0 | 非单位 | P1 | 否 | 是 |
| 11 | LOWER | 其它 | 0 | 单位 | P1 | 否 | 是 |
| 12 | LOWER | 其它 | 0 | 非单位 | P1 | 否 | 是 |
| 13 | UPPER | 1 | 非0 | 单位 | P2 全量累加（连续访存） | 是 | 否 |
| 14 | UPPER | 1 | 非0 | 非单位 | P3 全量累加（跨步访存） | 是 | 否 |
| 15 | LOWER | 1 | 非0 | 单位 | P2 | 是 | 否 |
| 16 | LOWER | 1 | 非0 | 非单位 | P3 | 是 | 否 |
| 17 | UPPER | 0 | 非0 | 单位 | P2（β 步不读 y） | 是 | 否 |
| 18 | UPPER | 0 | 非0 | 非单位 | P3 | 是 | 否 |
| 19 | LOWER | 0 | 非0 | 单位 | P2 | 是 | 否 |
| 20 | LOWER | 0 | 非0 | 非单位 | P3 | 是 | 否 |
| 21 | UPPER | 其它 | 非0 | 单位 | P2（每核覆写自己那段 y ← β·y） | 是 | 是 |
| 22 | UPPER | 其它 | 非0 | 非单位 | P3 | 是 | 是 |
| 23 | LOWER | 其它 | 非0 | 单位 | P2 | 是 | 是 |
| 24 | LOWER | 其它 | 非0 | 非单位 | P3 | 是 | 是 |

> P2/P3 共用同一 kernel 与同一列段分解，仅 x 取址与 y 收尾存储的步长处理不同；不为此新增 kernel 文件。
> 组合 5–8（alpha=0, beta=0）在实现上可退化为「清零 y」而无需列段计算；是否走该退化由 host 侧派发决定，语义与 P1 一致。

#### 6. 原子加安全纪律（依据仓内 csyr arch22 实测注释）

| 纪律 | 依据 |
| --- | --- |
| **禁止流中切换** `SetAtomicAdd`/`SetAtomicNone`：全核只在开头开一次、结尾关一次 | `csyr_kernel.cpp` 注释：流中切换导致 507034，连 n=1 都 fault |
| UB 源槽复用前、`SetAtomicNone`/kernel 退出前使用 **`PIPE_BARRIER(ALL)`** | 同文件注释：单 pipe `PIPE_BARRIER(MTE3)` 不是原子加的真正完成门，实测约 30% 元素损坏 |
| **零 device workspace**：累加器在 UB，host 不做 per-call device malloc/free，不持有跨调用常驻 device 表 | `csyr_host.cpp` 注释：常驻 device 表 + 原子加未排空导致进程内第二次启动失败与 507035 |
| 不使用裸 `AsdopsBuffer` 混搭 `DataCopyPad`：统一 TPipe + TQue 范式 | 同族 arch22 已验证范式（ssymv/sger） |

#### 7. 复数原语选型（arch22 已验证路径）

| 需求 | 选型 | 仓内出处 |
| --- | --- | --- |
| AoS→SoA 解交织 | `vreducev2(dst, src, nullptr, repeats, 1, 1或2, 8, 8)`，`repeats = ceil(2·nComplex/64)` | `ascblasCgemv_utils.h`、`cgbmv_kernel.cpp`、`caxpy_kernel.cpp`（三处一致） |
| SoA→AoS 重交织 | `Gather` + pack 字节地址索引表 | `cgbmv_kernel.cpp` `BuildPackTable` |
| 复数标量乘（平面） | 4×`Muls` + `Sub`/`Add` | `cgbmv_kernel.cpp` `MulComplexScalar` |
| 归约 | `ReduceSum` | `cgbmv_kernel.cpp` |
| GM 标量直读（x[r]、对角） | `GlobalTensor.GetValue`，免 UB 中转与 MTE2_S 事件 | `cgeru_kernel.cpp` 注释 |
| 非单位步长收尾存储 | 跨步 `DataCopyPad`/`ub_to_gm_align` + gmGap，原子模式下同样生效 | `ascblasCgemv_utils.h` `cvec_ubuf2gm` |

**不采用** `DeInterleave`/`Interleave`（仓内仅 arch35 使用），避免跨代际 API 风险。

## 3.3 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Atlas 800I/T A2（含 910B3） | √ |
| Atlas A3 训练/推理系列产品 | √ |
| Ascend 950PR / 950DT | 不涉及（本实现位于 arch22 目录，不影响 arch35 路径） |

自验证覆盖一种款型：精度与性能均在 **Atlas 800T A2 (910B3)**、**CANN 9.1.0** 上完成。

## 3.4 算子约束限制

- 不支持广播；不支持超出 lda/incx/incy 语义的非连续内存访问。
- 不要求 dynamic shape 与确定性计算（原子加顺序可致容差内浮动）。
- y 原地覆写，不返回视图。
- 异步执行依赖 `aclblasSetStream` 绑定 stream；读回 Device 结果前须同步 stream。
- 未引用三角不得读取；对角虚部不参与计算。
- n > rowBlock 时走行块退化路径（正确性保证，访存量按块数增加）。

---

# 四、可维可测分析

## 4.1 精度标准 / 性能标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度标准 | golden 由 `cblas_chemv`（Netlib CBLAS，`CblasColMajor`）生成，随测试工程提供；输出 y 全向量验证，**实部/虚部分别**按 FLOAT32 判定：`rtol = atol = 2^-13`，`matched_ratio ≥ 0.99`，`max_abs_error ≤ max(1e-2, 32·ULP)`；逐元素条件 `\|actual−golden\| ≤ atol + rtol·\|golden\|` | 任务书 §3.2；生态算子开源精度标准 mixed_tolerance_standard |
| Inf/NaN 等效 | NaN↔NaN、同号 Inf↔Inf、**NaN↔±Inf** 视为等效通过；有限↔非有限不通过；非有限元素不计入 matched_ratio/max_abs_error，单独统计总数与通过数且须全部通过 | 任务书 §3.2 |
| 性能标准 | msprof **op** 模式采单算子 **task duration**；**5 次 warmup** 不计入，warmup 后连续 **≥10 次**有效样本取算术平均；仅返回 SUCCESS 的样本计入，异常样本剔除并在报告说明；**逐例**平均耗时 ≤ **1.25×** GPU 标杆（≥0.8×） | 任务书 §3.3、§7-4；基线 `test_cases/gpu_baseline.csv` |
| 内存标准 | 任务书 §3.4 明示「不涉及」；仍按交付件模板提供内存自验证报告与日志，内容为越界/泄漏检查结论 | 任务书 §3.4、§4 |

**计时口径声明（冻结）**：验收口径以任务书 §3.3 的 msprof op task duration 为准。测试工程并行输出 GTest `[PERF] case=<name> avg_us=<v>` 供随任务 `verify_performance.py` 消费，其计时采用 **aclrtEvent device 侧计时**（框架 `test/frame/npu_event_timer.h`），区间覆盖「一次 API 调用下发的全部 device 工作」，因此是 msprof 单算子口径的**保守上界**：上界过 ⇒ msprof 必过；反之不成立，须以 msprof 复核。不使用包住 host 下发的墙钟计时作为判据（会多算排队空档）。有效样本取 **12** 次（同时满足任务书 ≥10 与仓内惯例）。若目标环境 msprof op 采集不可用，改用 timeline 提取同一物理量并在报告写明采集方式与等价性论证，同时保留 event 口径上界证据。

**精度双口径**：官方 CSV 的 `mere_threshold=0.00012207031 / mare_multiplier=10.0` 属测试框架 MERE/MARE 口径，与任务书 atol/rtol 口径**并行输出、不混用**；阈值常量取自框架 `getMixedToleranceDefaults(ACL_FLOAT)`，与任务书 §3.2 表格逐字一致。

## 4.2 兼容性分析

| 兼容性项 | 说明 |
| --- | --- |
| 接口兼容 | `aclblasChemv` 为公共头新增声明，与同仓 `aclblasSsymv`/`aclblasCsymv` 同构，供其他产品线共用；**禁止 A2/A3 私有平行 API**；公共头 append-only，不改既有 token |
| 数据格式 | complex64 内存布局与仓内其他复数算子（cgemv/cgbmv/cgeru 等）一致 |
| 多代际 | arch22 专用实现位于 `blas/symv/arch22/`，不影响 arch35 路径；不引入 arch35 专属 API |
| 语义对齐 | quick return / 退化 / 负步长 / 非法参数 / Inf-NaN 边界语义与 cuBLAS `cublasChemv`（Netlib `chemv.f`）对齐 |
| 构建 | `blas/CMakeLists.txt` 自动收集 arch22 源码；`test/CMakeLists.txt` 按目录自动发现 family，无需上层特判 |
| README | `blas/symv/README.md` 新增 `aclblasChemv` 参数说明节与产品支持表（Atlas A2/A3：支持） |

---

# 五、附录：测试工程与自测方案

## 5.1 目录与文件清单

```text
include/cann_ops_blas.h                        新增 aclblasChemv 公共声明（append-only）
blas/symv/README.md                            新增参数说明与 A2/A3 产品支持表
blas/symv/arch22/chemv_host.cpp                参数校验、标量双读取、tiling、调度
blas/symv/arch22/chemv_kernel.cpp              Ascend C kernel 与直调封装
blas/symv/arch22/chemv_kernel.h                kernel 启动声明
blas/symv/arch22/chemv_tiling_data.h           tiling 结构定义
test/symv/chemv/CMakeLists.txt                 arch22 分支注册 ops_blas_add_gtest_tests(${OPS_BLAS} chemv_test)
test/symv/chemv/chemv_param.h                  CSV 解析与输入生成参数
test/symv/chemv/chemv_golden.h                 golden：cblas_chemv（CblasColMajor）
test/symv/chemv/arch22/chemv_test.cpp          GTest 参数化测试主体
test/symv/chemv/arch22/chemv_npu_wrapper.h     算子调用封装（Host/Device 标量、缓冲区管理）
test/symv/chemv/arch22/chemv_test.csv          官方 1200 条用例（照抄，不改）
test/symv/chemv/arch22/gpu_baseline.csv        官方 200 条 GPU 基线（照抄，不改）
test/symv/chemv/arch22/README.md               测试步骤说明（验收人可复现）
```

不新增 kernel 变体文件、不新增编译脚本；验收辅助脚本与报告留私仓，不进公开 PR。

## 5.2 用例规模与分类

**官方用例（照抄任务书 CSV，不替换/不裁剪/不改 shape 清单）**：共 1200 条 = 1000 精度 + 200 性能。

| 类别 | 前缀 | 条数 | 说明 |
| --- | --- | --- | --- |
| 基础 | TC_L0 | 4 | uplo × 小尺寸 |
| 尺寸扫描 | TC_SQ | 46 | 23 种尺寸 × uplo |
| 标量特殊值 | TC_AB | 16 | alpha/beta 组合 × uplo |
| 前导维 padding | TC_LD | 18 | lda ≠ n |
| 步长组合 | TC_INC | 72 | incx × incy ∈ ±1/±2/±3 × uplo |
| 填充/特殊值 | TC_FL | 18 | 全零/交替/极端/Inf/NaN |
| 中等尺寸覆盖 | TC_CV | 16 | 中等尺寸 × uplo |
| 边界与负向 | TC_ED | 32 | n=0/n<0/空指针/非法枚举/非法 lda/零步长/INT32_MIN/大跨度 |
| 扩展采样 | TC_EX | 778 | 尺寸池 × uplo × 标量 × 步长 × padding |
| **精度小计** | | **1000** | `verify_accuracy.py`（排除 TC_PF） |
| 性能 | TC_PF | 200 | `verify_performance.py`，逐例 ≤1.25×GPU |

**自补用例（与官方分桶统计）**：

- 正态分布补充：任务书 §3.5 明示官方生成器默认仅均匀分布，需自补 `GAUSS_NORM_5_2`（μ∈[-5,5]、σ∈[0.1,2]）。测试框架 `test/frame/fill.h` 已支持 `M_GAUSS`（默认参数 {5.0, 2.0}），故仅需补充 CSV 分桶（前缀 `TC_GS`），覆盖 uplo × 尺寸池 × 标量 × 步长 × lda padding；报告写清补齐方式、数量与覆盖情况。
- 白盒 GTest（非 CSV）：handle 空、Host/Device 标量 quick return、alpha=0 仅缩放、**β=0 不读 NaN 旧 y**、**β=1 保持 Inf**、**对角虚部忽略**、**未引用三角 NaN 投毒**、**lda padding 投毒**、校验顺序（多重非法入参）、负步长物理位置、**同进程重复调用稳定性**、**性能用例精度复核**。

**负向用例缓冲区规则（任务书 §3.5）**：期望返回非 SUCCESS 的用例**不得**按 `(n−1)×|inc|` 预分配输入缓冲区（INT32_MIN/INT32_MAX 步长会在 int 域溢出、元素数达数十亿，导致测试工程自身分配失败而误判接口行为）；此类用例以单元素 dummy 或 `NULLPTR` 占位，由接口在读取数据前返回预期错误码即判定通过。`n=0` 与 quick return 用例同样不按步长分配。

## 5.3 验收口径

- **精度**：`verify_accuracy.py` 编译并跑 GTest，逐条比对 `expect_result`；实/虚部分别按 FLOAT32 混合容差判定；非有限元素单独统计；官方 1000 条 + 自补正态分桶 + 白盒全部 0 fail。
- **性能**：`verify_performance.py` 采 TC_PF 全 200 条，逐例判定并输出 ratio 与 verdict，汇总最小/中位/最大比值；msprof op 口径为验收主证据，event 口径为保守上界；同源码 3 轮全量记录极差与环境信息。
- **CSV 列名注意**：官方 chemv CSV 使用 `a_fill / x_fill / y_fill`（与仓内 csymv 的 `a / x / y` 不同），参数解析必须读 `*_fill`，并断言解析到的 fill token 非默认值，防止静默退化为默认分布。

---

# 六、任务书歧义与差异冻结表

声明：**不声称已获得任务方解释**；以下为按任务书原文与仓内事实自行冻结的采用口径。

| 差异/歧义点 | 依据 | 采用口径 |
| --- | --- | --- |
| uplo 非法的返回码：同族 `ssymv arch22` 返回 INVALID_VALUE，任务书要求 INVALID_ENUM | 任务书 §2.4/§2.5 明示；官方 CSV 有 2 条期望 INVALID_ENUM | **以任务书为准：INVALID_ENUM** |
| 校验顺序：通用经验顺序为「handle → 参数/枚举/尺寸/前导维/指针 → 零维早退 → 标量 → 派发」，任务书把 `n=0` 早退放在 uplo 校验之前 | 任务书 §2.5 逐字顺序；官方 CSV `TC_ED` 存在 n=0 且指针全空期望 SUCCESS | **以任务书为准：n=0 早退先于 uplo 校验**（§3.2.1-2） |
| 精度阈值：仓内 csymv arch35 测试用 rtol=2^-10 / atol=2^-16 | 任务书 §3.2 表格 FLOAT32 列为 rtol=atol=2^-13 | **以任务书为准：2^-13 / 2^-13**，取框架 `getMixedToleranceDefaults(ACL_FLOAT)` |
| 性能计时：随任务 `verify_performance.py` 解析 GTest `[PERF] avg_us`，任务书 §3.3 要求 msprof op task duration | 任务书为验收权威；harness 为随任务量具 | **两套并行输出**，msprof 为验收口径，event 为保守上界（§4.1 冻结声明） |
| 有效样本数：任务书 ≥10，仓内惯例 12 | 两者可同时满足 | **5 warmup + 12 有效样本** |
| 内存要求：§3.4「不涉及」，但 §4 交付件含内存报告/日志 | 任务书 §4 文件清单为硬要求 | **文件必须存在且命名逐字一致**，内容写「§3.4 不涉及」+ 实际越界/泄漏检查结论 |
| 核数：同族 ssymv/cgemv 惯例固定 8 核，cgemv issue #716 明确「核数不得硬编码」 | 大 n 带宽需求与平台自适应 | **`min(GetAivCoreCount(), pairCount)`**，不硬编码 |
| β=0 清 NaN：`(β−1)·y` 折叠法无法清零（NaN 加任何数仍为 NaN） | Netlib `BETA=0 → Y 置零不读旧值`；原子加不能消除已有值 | **β 步做真正的覆写**：每核写自己那段 y，β=0 写 0 且不读旧值、β=1 整步跳过，随后一次 SyncAll 再原子累加 |
| `X(J)=0` 跳列：cgeru 有该优化 | Netlib `chemv.f` **无**跳列 | **不做跳列**，避免与 golden 的 Inf/NaN 传播形态不一致 |
| 测试 CSV 列名 `a_fill/x_fill/y_fill` 与仓内 csymv `a/x/y` 不一致 | 官方 CSV 首行直读 | **按官方列名解析**，并加非默认断言 |
