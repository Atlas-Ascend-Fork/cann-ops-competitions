# 需求背景（required）

## 需求来源

11 月社区任务《aclblasChpr2 算子开发（Atlas A2/A3）》。在 ops-blas 中增加 Atlas A2 训练/推理、Atlas A3 训练/推理系列产品的复数 Hermitian packed 秩 2 更新能力，接口与 cuBLAS `cublasChpr2` 对应，计算语义参考 [Netlib CHPR2](https://www.netlib.org/blas/chpr2.f)。

## 背景介绍

### aclblasChpr2 算子说明

Hermitian 矩阵只需保存上三角或下三角，packed 按列连续保存该三角的 `n(n+1)/2` 个复数，可省去完整 `n×n` 矩阵存储。算子对 packed 存储原地执行秩 2 更新：

```
AP ← AP + α·x·yᴴ + conj(α)·y·xᴴ
```

仅更新 `uplo` 指定的三角；`x`、`y` 为复数向量，`incx`、`incy` 为复数元素步长（可为负）。

### 算子现状分析

ops-blas 中 CHPR2 只有 arch35（Ascend 950PR）的 SIMT 实现，arch22 为空缺。arch22 无 SIMT 能力，不能沿用线程级逐元素方案，必须在 membase 向量指令模型下重新设计：复数运算拆成实/虚平面，非单位步长用搬运 + `Gather` 重排解决，三角区按列轮转均衡到各 AIV 核。

### 算子功能分析

| 参数 | 位置及类型 | 形状或约束 |
| --- | --- | --- |
| handle | Host 句柄 | 已创建的有效句柄 |
| uplo | Host 枚举 | `ACLBLAS_UPPER` 或 `ACLBLAS_LOWER` |
| n | Host int | 非负矩阵阶数（用例覆盖 0~4096） |
| alpha | Host `const aclblasComplex*` | 单个 complex64 标量，仅 Host 指针模式 |
| x、y | Device `const aclblasComplex*` | 各至少 `1+(n-1)*abs(inc)` 个复数元素 |
| incx、incy | Host int | 非零且不为 `INT_MIN`，单位为复数元素 |
| ap | Device `aclblasComplex*` | 至少 `n*(n+1)/2` 个复数，原地输入输出 |

不支持广播、Device 标量指针和超出步长描述范围的非连续张量；`n` 为运行时参数，不要求 dynamic shape 能力。

# 需求分析（required）

## 需求描述

新增公共接口 `aclblasChpr2`，在 Atlas A2/A3 上对 packed 矩阵执行 `AP ← AP + αxyᴴ + conj(α)yxᴴ`。只更新 `uplo` 指定的三角；非 quick return 时对角虚部置零；支持任意非零正负步长；`alpha` 从 Host 读取，x、y、ap 位于 Device；接口异步，计算在 handle 绑定的 stream 上执行。

## 需求拆解

1. 复用仓内公共头文件、handle/stream 与状态码，不新增 950PR 私有 API。
2. 实现上下三角 packed 地址映射、复数运算、对角处理与负步长访问，读写不越出分配范围。
3. 严格遵循任务书参数检查顺序与 quick return：`n=0` 只豁免 tensor 指针校验与 kernel 启动，不豁免结构性参数校验。
4. 基于任务书提供的 CSV（1000 条精度）、扩展/边界用例、验收脚本与 Netlib `cblas_chpr2` golden 完成精度、边界、性能验证。

# 详细设计（required）

## 算子分析

### 数学公式

对存储元素 `(i,j)`：

```
A'ij = Aij + α·xi·conj(yj) + conj(α)·yi·conj(xj)
```

以列为单位复用列系数 `t1 = α·conj(yj)`、`t2 = conj(α)·conj(xj)`，则 `A'ij = Aij + xi·t1 + yi·t2`。

复数乘法按 `(a+bi)(c+di) = (ac-bd) + (ad+bc)i` 展开为 float32 实数运算。为避免交织复数在向量单元上跨 lane 相乘，引入旋转切片 `rot(z) = (-imag(z), real(z))`，于是 `c·z = cr·z + ci·rot(z)`，每个 packed 段只需实数标量乘加即可完成更新。

累加顺序与参考实现一致：`P1 = xi·t1r + rot(xi)·t1i`、`P2 = yi·t2r + rot(yi)·t2i` 分别成形后再累加到 AP，各乘积独立舍入，保证 ±1e10 极值相消输入与 CPU golden 逐位一致。

对角线只写实部更新结果、虚部置 0，输入对角虚部不参与计算。`n=0` 与零 alpha 为 quick return，完全不修改 ap，也不启动 kernel。

### 支持数据类型

| 数据 | 类型 |
| --- | --- |
| x、y、ap、alpha | complex64（实部、虚部均为 float32） |
| uplo | `aclblasFillMode_t` |
| n、incx、incy | int |

计算全程 float32，无混合精度路径，输入输出 dtype 与 arch35 实现保持一致。

### 支持形状

- `n ≥ 0`，本任务用例覆盖 `n ∈ [0, 4096]`；`n=0` 为 quick return。
- 无 batch、无 lda，packed 长度恒为 `n(n+1)/2`。
- `|incx|`、`|incy|` 任意非零 int（排除 `INT_MIN`），支持负步长。

### 存储与步长

下标均为 0-based。上三角 `0≤i≤j<n`：`p = i + j*(j+1)/2`；下三角 `0≤j≤i<n`：`p = i + j*(2n-j-1)/2`。未存储的另一半不引用。步长为正时起点 0，为负时起点 `(1-n)*inc`，逻辑元素 k 对应 `start + k*inc`。所有长度与偏移按 64 位计算并做可表示性检查，避免 int 中间溢出。

## 算子实现

### 接口

复用 `include/cann_ops_blas.h` 中与其他产品线共用的声明：

```cpp
aclblasStatus_t aclblasChpr2(
    aclblasHandle_t handle, aclblasFillMode_t uplo, const int n,
    const aclblasComplex* alpha,
    const aclblasComplex* x, const int incx,
    const aclblasComplex* y, const int incy,
    aclblasComplex* ap);
```

实现位于 `blas/spr2/arch22/`（`chpr2_host.cpp`、`chpr2_kernel.cpp`、`chpr2_tiling_data.h`），测试位于 `test/spr2/chpr2/arch22/`。

### 实现方案

#### 整体执行流程

```mermaid
graph TD
    A[aclblasChpr2 入口] --> B[handle/n/alpha/uplo/inc 校验]
    B --> C{n == 0 ?}
    C -->|是| D[返回 SUCCESS 不下发]
    C -->|否| E[tensor 指针校验]
    E --> F{alpha == 0 ?}
    F -->|是| D
    F -->|否| G[64 位 span 溢出检查]
    G --> H[填充 tiling：rowBlock/cores/xStart/yStart]
    H --> I[单次 AIV kernel 下发到 handle stream]
    I --> J[按行块搬入 x/y → Gather 生成 rot 平面]
    J --> K[按列轮转：搬 packed 段 → 6 条向量更新 → 搬出]
    K --> L[对角虚部置 0，尾块填充不回写]
```

#### Host 侧设计

**参数校验与 quick return**（严格按任务书顺序）：

1. handle 为空 → `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`；`n<0` → `INVALID_VALUE`。
2. alpha 为空 → `INVALID_VALUE`；uplo 非法 → `ACLBLAS_STATUS_INVALID_ENUM`；incx/incy 为 0 或 `INT_MIN` → `INVALID_VALUE`。
3. `n=0` → `SUCCESS`，不访问 x/y/ap、不下发 kernel（上述结构参数校验仍然生效）。
4. x/y/ap 任一为空 → `INVALID_VALUE`；alpha 实虚部均为零 → `SUCCESS`，不修改 ap。
5. 64 位 span 溢出检查 → `INVALID_VALUE`；否则填充 tiling 并下发单次 AIV kernel。

**tiling 与分核策略：**

- `rowBlock = min(1024, max(n, 4))`，取 4 的倍数，保证块内 packed 列段 32B 对齐；
- 列按 `j = core, core+cores, ...` 轮转分配，使上三角 `j+1`、下三角 `n-j` 的列长在核间自然均衡；
- `usedCoreNum = min(平台 AIV 核数, n)`，小规模自动减少核数；
- 向量起点 `xStart/yStart` 由 Host 按步长符号计算（正步长 0，负步长 `(1-n)*inc`）后传入 kernel；
- tiling 字段：`n`、`uplo`、`rowBlock`、`usedCoreNum`、`incx/incy`、`xStart/yStart`、`alpha` 实虚部。

**数据检测：**

- 结构性参数（handle、uplo、incx/incy）先于 `n` 判定，保证错误优先级与任务书一致；
- `n*(n+1)/2`、`1+(n-1)*|inc|` 等乘积全部以 int64 计算，并校验是否超出设备可寻址范围；
- `n=0`、零 alpha 两条 quick return 路径不触碰任何设备内存；
- 校验失败统一返回状态码，不产生部分写入。

#### Kernel 侧设计

每个 AIV 核按行块循环，块内只加载一次 x、y 切片并供所有轮转列复用：

1. GM 数据以 8B 元素块突发搬运（`DataCopyPad`，`blockLen=8`、`blockCount=rb`、`srcStride=(|inc|-1)*8`），一次 MTE2 指令覆盖任意 `|inc|` 与正负步长；落盘为每复数 32B 的 blocked 布局。
2. 用两张 `Gather` 索引表把 blocked 布局压缩为连续平面 `x`，并同时生成旋转平面 `rot(x)=(-imag, real)`（索引表按行块复用，含越界钳位）。
3. 对轮转到本核的每一列：从 UB 标量读取 `xj`、`yj` 计算 `t1/t2`，把该列在行块内的 packed 段搬入 UB，用 6 条向量指令完成更新（`Muls`+`Axpy` 形成 P1，`Muls`+`Axpy` 形成 P2，`Add` 合并，`Add` 累加回 AP 段），再搬回 GM。
4. 下三角列段起点仅当 `(j-r0)%4==0` 时对齐，前导 <4 个复数元素走标量 UB 运算，其余走向量通路；上三角段起点恒对齐，尾部按 32B 填充且填充 lane 不回写。
5. 对角元素在段内解析定位，用 `SetValue` 把虚部写 0 后统一搬出；负步长通过物理升序加载 + 反向 Gather 索引实现。
6. UB 仅使用常量缓冲（约 137.6 KB @ rowBlock=1024），不申请 workspace，无跨核同步与归约。

同步关系：`MTE2 → V`（搬运完成再算）、`V → MTE3`（算完再写回）；同一列内 packed 段的读、算、写严格串行，避免原地更新时的读写竞争。

#### 算子泛化功能设计

| 泛化维度 | 设计 |
| --- | --- |
| uplo | 上下三角各自独立的 packed 地址映射，同一 kernel 内按 `uplo` 分支；列段对齐规则分别处理 |
| 步长 | 任意 `inc`（含负步长、大步长）统一用 `DataCopyPad` + `srcStride` 描述；负步长用反向 Gather 索引恢复逻辑顺序 |
| n 规模 | `n=1` 极小规模到 `n=4096` 大规模；`n < 核数` 时 `usedCoreNum` 自动收缩，`n=1` 退化为单元素路径 |
| 尾块 | 行块按 `min(1024, max(n,4))` 切分，最后一块可不足 4 行；32B 填充 lane 不回写 |
| dtype | 固定 complex64（float32 实虚部），与 arch35 及接口声明一致 |
| 特殊值 | Inf/NaN 按 IEEE 语义传播，比较器把 NaN 与 NaN、同号 Inf 视为等效，非有限值单独统计 |

### 支持硬件

| 支持的芯片版本 | 支持情况 |
| --- | --- |
| Atlas A2 训练系列产品 / Atlas A2 推理系列产品（Ascend 910B3/B4） | 支持（910B3 真机验证） |
| Atlas A3 训练系列产品 / Atlas A3 推理系列产品（Ascend 910_93） | 支持（与 A2 共用同一份 arch22 实现） |

### 算子约束限制

alpha 为 Host 指针；x、y、ap 为 Device 指针。只访问指定三角的 packed 存储，无 lda。调用方保证缓冲区长度有效，且 ap 与输入向量不产生有害重叠。接口异步，读取结果前需同步 handle 绑定的 stream。`n=0` 与零 alpha 时 ap 完全不变（含对角虚部）。非单位步长路径依赖 Gather，极小 n 时固定开销占比偏高。

# 可维可测分析

## 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度 | 以 Netlib `cblas_chpr2` 为 golden，实部、虚部分别按 FLOAT32 混合容差判定：rtol、atol 均为 2^-13，匹配率 ≥ 0.99，单元素绝对误差上限 max(1e-2, 32 ULP) | 任务书及生态算子精度标准 |
| 特殊值 | NaN 与 NaN、同号 Inf、NaN 与任意 Inf 视为等效；有限值与非有限值不等效，非有限值单独统计 | 任务书 |
| 性能 | `msprof op` 采集 kernel Task Duration，单用例 NPU 平均耗时 ≤ GPU 基线耗时 / 0.8 | 任务书及 `test_cases/gpu_baseline.csv` |
| 内存 | Host 侧内存占用 ≤ 512 MB | 任务书 |

## 测试用例规划

| 测试场景分类 | 用例描述 | 规模/属性 | 预期结果 |
| --- | --- | --- | --- |
| 精度主集 | 任务书 CSV 全量用例：上下三角、`n=0/1`、小质数与 2 的幂及邻近值、大规模与非对齐尾块、正负步长组合、零/特殊 alpha、多种输入分布 | 1000 条 | 匹配率 ≥ 0.99 |
| 精度扩展 | `±1e10` 极值相消、Inf/NaN 组合、`|inc|` 大于 n、双向负步长、`n=4096` 满规模 | 32 条 | 逐位一致或符合特殊值规则 |
| 边界/异常 | 空 handle、负 n、非法 uplo、空 alpha、零及 `INT_MIN` 步长、空 x/y/ap，以及 `n=0`／零 alpha 与非法结构参数、空指针的组合 | 6 类组合 | 返回任务书规定状态码，检查优先级正确 |
| 性能 | 覆盖不同 n、步长、uplo 的代表性用例，对照 `gpu_baseline.csv` | 200 条 | 单用例 ≤ GPU/0.8 |

**验证方法：**

- 精度：`verify_accuracy.py` 逐元素比对 NPU 输出与 Netlib golden，按 rtol/atol=2^-13、匹配率 0.99、`max(1e-2, 32ULP)` 判定；
- 性能：`verify_performance.py` 调用 `msprof op` 采集 kernel Task Duration，与 GPU 基线按 `NPU ≤ GPU/0.8` 比对；
- 边界：按任务书 §2.5 的参数检查顺序逐条触发，核对返回码与 ap 是否被改写。

**自测结果（910B3 真机）：** 精度用例 1034/1034 通过（1000 条验收精度 + 32 条扩展 + 边界/校验），含 ±1e10 极值相消用例逐位一致；性能子集 200 条精度全部通过；事件计时下 192/200 条倍率 ≥ 0.8（中位数 2.38×，`n=4096` 为 4.24×），8 条极小 n/大步长用例为 0.13~0.78，受分块搬运固定开销影响。正式性能数据以 `msprof op` 为准。

## 兼容性分析

新增公共 API，不改变已有接口签名；实现仅针对 arch22，950PR（arch35）继续使用其 SIMT 实现，二者共享同一公共声明与状态码，互不影响。调用依赖 handle 绑定的 stream，保持仓内异步行为。

## 风险与降级预案

| 风险 | 影响 | 预案 |
| --- | --- | --- |
| Gather 索引表固定开销 | 极小 n（`n<32`）或极大步长时吞吐偏低 | 小 n 走标量/短向量分支，索引表按行块复用；性能以中大规模为准 |
| 下三角列段非 4 对齐 | 向量段起点错位导致读写越界 | 前导 <4 元素走标量运算，其余按 32B 对齐走向量通路 |
| 原地更新的读写竞争 | 同列 packed 段先读后写，若流水乱序会覆盖输入 | 段内显式 `MTE2→V→MTE3` 串行 |
| 特殊值传播差异 | Inf/NaN 比较误判 | 比较器实现任务书特殊值规则，非有限值单独统计 |
| 设备/驱动版本差异 | `msprof op` 数据波动 | 性能以多次采样的 Task Duration 均值为准，保留 `gpu_baseline.csv` 对照 |
| 步长 span 溢出 | 越界访问 | Host 侧 int64 计算并做可表示性检查，超限返回 `INVALID_VALUE` |

## 附录：修订记录

| 日期 | 修订版本 | 修改描述 | 作者 |
| --- | --- | --- | --- |
| 2026-11-20 | v1.0.0 | 初稿：arch22 CHPR2 设计（校验顺序、分核、Gather 压缩、列更新与精度/性能标准） | 2401_88896705 |
| 2026-12-06 | v1.1.0 | 补齐泛化设计、数据检测、测试用例规划表、风险与降级预案、修订记录 | 2401_88896705 |
