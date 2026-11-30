# aclblasChpr2（Atlas A2/A3，arch22）算子设计文档

## 1 需求背景

### 1.1 需求来源

11 月社区任务「aclblasChpr2 算子开发（A2/A3）」（taskId `7a1275ee6b654459957fc27c8dde32b0`）。
目标仓 `cann/ops-blas`，实现目录 `blas/spr2/arch22/`，测试目录 `test/spr2/chpr2/arch22/`。

### 1.2 背景介绍

cuBLAS 在 BLAS Level-2 中提供 `cublasChpr2`：对以 packed（压缩列主序）格式存放的 Hermitian 矩阵做秩-2 更新。
ops-blas 已声明同参数序列的 `aclblasChpr2`（`include/cann_ops_blas.h`，约 L515），arch35（Ascend 950PR/950DT）
已有 SIMT 实现；Atlas A2/A3（arch22，dav-2201）需要一个与本仓 arch22 向量单元特性匹配的实现与配套测试。

### 1.3 算子功能分析

```text
AP := alpha * x * y^H + conj(alpha) * y * x^H + AP
```

- `alpha` 为 complex64 标量（Host 指针）；
- `x`、`y` 为 complex64 向量，逻辑长度 `n`，物理步长 `incx`/`incy`（可正可负，非零且非 `INT_MIN`）；
- `AP` 为 `n(n+1)/2` 个 complex64 的 packed 数组，原地读写；只涉及 `uplo` 指定的三角；
- 对角元素在更新后虚部强制置 0；未存储的另一半由 Hermitian 共轭对称性隐含；
- `n=0` 与 `alpha=(0,0)` 为 quick return（不修改 AP、不下发 kernel），但 `n=0` 仍需校验结构参数。

压缩下标（0 基）：

| uplo | `A(i,j)` 的 AP 下标 | 条件 |
| --- | --- | --- |
| `ACLBLAS_UPPER` | `i + j*(j+1)/2` | `i <= j` |
| `ACLBLAS_LOWER` | `i + j*(2n-j-1)/2` | `i >= j` |

## 2 需求分析

### 2.1 需求描述

用 Ascend C 在 arch22 上实现 `aclblasChpr2` 句柄式接口，通过 handle 绑定 stream 直调 AIV kernel；
语义与 `cublasChpr2` 对齐（含负步长、`n=0`/`alpha=0` quick return、对角虚部置零），并提供 CSV 驱动的
精度/性能自验证工程。

### 2.2 需求拆解

1. 功能：完整覆盖 `uplo ∈ {UPPER, LOWER}` × `n ∈ [0, 4096]` × `alpha` 特殊值 × `incx/incy ∈ ±{1,2,3} 及大步长`；
2. 校验：按任务书 §2.5 顺序返回 `HANDLE_IS_NULLPTR` / `INVALID_ENUM`（非法 uplo）/ `INVALID_VALUE`（其余结构参数、空指针、负阶数）；
3. 精度：与 Netlib `cblas_chpr2` golden 比较，FLOAT32 分量容差 `rtol=atol=2^-13`、`matched_ratio ≥ 0.99`、`max_abs_error ≤ 1e-2`；
4. 性能：`msprof op` 的 kernel `Task Duration` ≤ 任务 GPU 基线的 1.25 倍（即达到 `gpu_ms` 的 0.8 倍以上）；
5. 自验：任务包 1200 条用例（1000 精度 + 200 性能）全部可执行、可复现。

## 3 详细设计

### 3.1 算子分析

#### 3.1.1 数学形式

记 `t1 = alpha * conj(y_j)`、`t2 = conj(alpha * x_j) = conj(alpha) * conj(x_j)`，则对三角内元素：

```text
AP(i,j) += x_i * t1 + y_i * t2
AP(j,j)  = Re(AP(j,j)) + Re(x_j * t1 + y_j * t2),  Im(AP(j,j)) = 0
```

每个 packed 元素恰好被一个核、一次乘加链更新，因此无需原子操作或跨核同步。

#### 3.1.2 数据类型

入参/出参均为 `aclblasComplex`（float32 实部 + float32 虚部），计算在 float32 上完成。

#### 3.1.3 支持形状与内存布局

- 无 lda；AP 为 packed 连续数组，长度 `n(n+1)/2`；
- x/y 由指针 + `n` + 步长描述，按逻辑序访问；负步长等价于物理起点在向量末元素；
- 不做广播、不做 AutoContiguous/ViewCopy，不产生临时显存。

### 3.2 算子实现

#### 3.2.1 Host 侧设计

**校验顺序**（与任务书 §2.5 一致，字节级顺序即错误码优先级）：

1. `handle == nullptr` → `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`；
2. `n < 0` → `INVALID_VALUE`；
3. `alpha == nullptr` → `INVALID_VALUE`；
4. `uplo ∉ {UPPER, LOWER}` → `ACLBLAS_STATUS_INVALID_ENUM`；
5. `incx/incy == 0` 或 `INT_MIN` → `INVALID_VALUE`；
6. `n == 0` → `SUCCESS`（不校验 x/y/AP，不下发 kernel）；
7. `x/y/AP == nullptr` → `INVALID_VALUE`；
8. `alpha == (0,0)` → `SUCCESS`（不读 x/y/AP 数值）；
9. 缓冲区字节跨度溢出 `size_t` → `INVALID_VALUE`（纯 Host 溢出防御，不下发 kernel）；
10. 计算 tiling 并下发 kernel。

**分核与 tiling**：

- `numBlocks = min(n, GetAivCoreCount())`，核数运行时获取，不硬编码；
- `TilingData` 仅携带标量：`n`、`uplo`、`numBlocks`、`alpha` 实/虚部、`incx`、`incy`（无数组，符合 R4）；
- 列到核的分配为蛇形：第 `ord` 轮中，偶数轮块 `b` 取列 `ord*numBlocks + b`，奇数轮取 `ord*numBlocks + (numBlocks-1-b)`，
  使上三角大小不等的列在各核间近似均衡；
- 每次调用只下发一个 AIV kernel（`KERNEL_TYPE_AIV_ONLY`），异步执行在 handle 绑定的 stream 上。

#### 3.2.2 Kernel 侧设计

- **行分块**：按 `CHPR2_ARCH22_TILE_ROWS = 1024` 行切 tile；每核每 tile 把 x/y 在 `[tileStart, tileEnd)` 的
  连续片段搬入 UB，并同时构造 `sprime = [-Im, Re]` 交错向量（`Gather` 分离实/虚部、取负后重新交错），
  供后续一次 `Muls + Axpy` 完成复数乘法；
- **列段处理**：对每个领取到的列 `j`，按 uplo 计算该列在 packed 数组中的连续段
  `[rowLo, rowHi)`，段首地址为 `ColumnBase(j) + (rowLo - colLo)`，一次 `DataCopyPad` 读入、两次复数乘加
  （`x_i * t1`、`y_i * t2`）、一次 `DataCopyPad` 写回，段外数据不触碰；
- **对角元素**：段内含 `j` 时单独重算实部并写 `Im=0`，避免浮点向量通道把虚部残差写回；
- **步长**：`incx/incy == 1` 用连续 `DataCopyPad`；一般步长按逻辑下标换算物理下标
  （负步长：`phys(k) = (n-1-k) * |inc|`），跨度不超过 4096 个复数时一次搬入 UB 窗口再在 UB 内重排，
  超过窗口时退化为逐元素 8B 装载；
- **UB 预算**：raw/sprime 各 2112 float（覆盖 1024 复数 tile），工作区 2112 float（实部区 + 负数虚部区 + 重排），
  AP/D1/D2 各 2112 float，索引表 2112 int32 + 1024 int32，标量暂存 64 float，跨步窗口 4096 复数（仅必要时申请）；
- **同步**：MTE2→V、V→S、S→MTE3、MTE3→MTE2 等事件在每个复用点上显式 Set/Wait，避免读改写竞争；
- **无核间写冲突**：列按核独占分配，同一列在各 tile 上的行段互不重叠。

### 3.3 支持硬件

| 项 | 取值 |
| --- | --- |
| 产品 | Atlas A2 训练/推理系列（`ascend910b3/b4`）、Atlas A3 训练/推理系列（`ascend910_93`） |
| 架构 | arch22（dav-2201） |
| 编译 | `bash build.sh --ops=chpr2 --soc=ascend910b3` |
| CANN | 9.1.0 及以上（自验使用 9.2.1） |
| 执行单元 | AIV（Vector）+ MTE2/MTE3，未使用 Cube |

### 3.4 算子约束限制

- 不支持广播、不接收 0 维 Tensor；
- `alpha` 仅支持 Host 指针（本接口按任务书与 cuBLAS Host pointer mode 对齐）；
- 调用方须保证 AP 可写区域与 x/y 可读区域不重叠；AP 长度 ≥ `n(n+1)/2`、x/y 长度 ≥ `1+(n-1)|inc|`；
- 接口异步：Host 读回或释放 Device 内存前须同步 handle 绑定的 stream；
- 确定性：不保证逐位一致，按 §3.2 阈值判定。

## 4 可维可测分析

### 4.1 精度标准

- golden：Netlib CBLAS 3.10.0 `cblas_chpr2`（`CblasColMajor`），单精度复数输出；
- 判定：实部、虚部分别按 FLOAT32 档 `rtol=atol=2^-13`、`matched_ratio ≥ 0.99`、`max_abs_error ≤ 1e-2`（或 32×ULP）；
- 附加断言：对角输出虚部严格为 0；x/y 为只读输入；quick return 时 AP 逐字节不变。

### 4.2 性能标准

- 正式判据：`msprof op` 采集的单算子 kernel `Task Duration(us)`，warmup 5 次后 10 个有效样本取平均；
- 与 `test_cases/gpu_baseline.csv` 的 `gpu_ms`（GPU kernel-only）做 kernel-to-kernel 比较，要求 ≤ 1.25 倍；
- `verify_performance.py` 的事件计时只作交叉验证，不作为验收结论。

### 4.3 兼容性分析

- 公共声明未改动；`aclblasChpr2` 与 arch35 共用同一签名与 packed 语义；
- 校验顺序与错误码以任务书 §2.4/§2.5 为准（非法 uplo 为 `INVALID_ENUM`，与 arch35 历史行为不同，已在
  `blas/spr2/README.md` 标注待对齐）；
- 无新增依赖、无 workspace、无全局状态。
