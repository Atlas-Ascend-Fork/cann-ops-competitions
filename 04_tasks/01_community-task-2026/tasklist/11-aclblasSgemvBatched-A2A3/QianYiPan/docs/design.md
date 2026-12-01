# aclblasSgemvBatched 类 5 算子（Atlas A2 / A3）算子设计文档

| 项目 | 内容 |
| :--- | :--- |
| **社区任务** | `11-aclblasSgemvBatched-A2A3` |
| **贡献者 / 团队** | QianYiPan |
| **文档版本** | v1.0，设计评审稿 |
| **编写日期** | 2026-12-01 |
| **目标产品** | Atlas A2 系列、Atlas A3 系列（Atlas 800T A2 / Atlas 800I A2 / Atlas 800T A3） |
| **指定性能设备** | Atlas 800T A2（`ascend910b3`，兼容 `ascend910_93`；架构标识 `DAV_2201`，仓内目录 `arch22`） |
| **开发环境** | CANN 9.1.0、Ascend C、Netlib BLAS 3.10.0（CPU Golden 参考实现） |
| **目标代码仓** | [cann/ops-blas](https://gitcode.com/cann/ops-blas) |
| **目标代码路径** | 实现：`blas/gemv_batched/arch22/`；测试：`test/gemv_batched/arch22/` |

---

# 需求背景（required）

## 需求来源

- **任务页面**：CANN 社区任务 2026（2026 年 11 月）——`11-aclblasSgemvBatched-A2A3` 算子开发任务
- **任务目标**：在 Atlas A2 / A3 系列产品（Ascend 910B3 / 910_93，`arch22`，`DAV_2201`）上，基于 [ops-blas](https://gitcode.com/cann/ops-blas) 开源仓工程框架，使用 Ascend C 编程语言开发单精度/半精度实数批量矩阵-向量乘算子族，包含 `aclblasSgemvBatched` 及 `HSH` / `HSS` / `TST` / `TSS` 四个精度变体（共 5 个 API），分别对标 cuBLAS 同名接口，完成设计、开发、测试全流程工作，验收通过后合入昇腾算子开源仓。
- **适配硬件**：Atlas 800I/T A2、Atlas 800I/T A3（架构标识 `DAV_2201`，仓内目录 `arch22`，纯 Vector Core `KERNEL_TYPE_AIV_ONLY`）
- **软件栈版本**：CANN 9.1.0，Ascend C 基础 API
- **目标代码仓**：https://gitcode.com/cann/ops-blas
- **提交团队/账号**：QianYiPan

## 背景介绍

### aclblasSgemvBatched 类 5 算子实现优化

`aclblasSgemvBatched` 类算子是 BLAS Level-2 批量矩阵-向量乘加（Batched General Matrix-Vector Multiplication）标准算子族，涵盖 5 个精度组合接口：
- `aclblasSgemvBatched`（S：FP32 输入、FP32 输出）
- `aclblasHSHgemvBatched`（HSH：FP16 输入、FP16 输出）
- `aclblasHSSgemvBatched`（HSS：FP16 输入、FP32 输出）
- `aclblasTSTgemvBatched`（TST：BF16 输入、BF16 输出）
- `aclblasTSSgemvBatched`（TSS：BF16 输入、FP32 输出）

对 `i = 0, 1, ..., batchCount - 1`，每个 batch 分别根据设备侧指针数组 `Aarray[i]`、`xarray[i]`、`yarray[i]` 独立执行：

$$y_i \leftarrow \alpha \cdot \operatorname{op}(A_i) \cdot x_i + \beta \cdot y_i$$

所有 5 个变体的标量 $\alpha, \beta$ 均为 Host 侧 `FLOAT32`，中间累加计算在 FP32 精度域完成，写回时按目标输出 dtype 进行高精度舍入收窄。

GEMV 属于典型的访存密集型（Memory-Bound）算子。Batched 版本接收显存指针数组，与 StridedBatched（固定步长定位）相比，其指针非连续且分布任意。若在 Host 侧循环启动单次 GEMV，多次 Kernel Launch 的调度延迟会严重拖垮小矩阵与大 batch 的吞吐。在 Atlas A2 / A3（40/48 个 AIV Core）上，本方案采用：
1. **单次纯 AIV Kernel 下发**：Host 侧仅下发一次 Kernel，将指针数组在核内批量加载寻址；
2. **多核自适应 Batch 切分与负载均衡**：按 `batchCount` 与多核拓扑动态分配 batch 任务区间，确保核间负载绝对均匀；
3. **列主序连续 DMA 双缓冲流水**：沿矩阵列方向采用 `DataCopyPad` 突发搬运，充分压榨 HBM 带宽；
4. **零额外显存（Zero-Workspace）**：所有分块计算与指针解析均在片上 UB 完成，无需任何临时显存分配。

### aclblasSgemvBatched 类算子实现路径和相关API路径

- **接口声明路径**：`include/cann_ops_blas.h`（约 L287-308，5 个接口声明均已存在，本任务无需修改公共头文件）
- **Host 侧实现路径**：`blas/gemv_batched/arch22/gemv_batched_host.cpp`、`blas/gemv_batched/arch22/gemv_batched_tiling_data.h`
- **Kernel 侧实现路径**：`blas/gemv_batched/arch22/gemv_batched_kernel.cpp`、`blas/gemv_batched/arch22/gemv_batched_kernel.h`
- **算子说明文档**：`blas/gemv_batched/README.md`（补充 Atlas A2/A3 产品支持说明）
- **测试工程路径**：`test/gemv_batched/arch22/` 及 `test/gemv_batched/CMakeLists.txt`（注册 `arch22` 目标）
- **相关 API 路径**：Ascend C 原生向量与搬运 API（`DataCopyPad`、`Cast`、`Axpy`、`Mul`、`MulAddDst`、`Muls`、`Adds`、`ReduceSum`、`Duplicate`、`SetFlag` / `WaitFlag` 等）

### aclblasSgemvBatched 类算子现状分析

通过对 BLAS Level-2 规范与 ops-blas 仓现有实现的分析，5 个变体统一参数契约如下：

| 参数 | 参数含义 | 方向 | 内存位置 | 数据类型 | 约束条件 | 形状 |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| `handle` | ops-blas 库上下文句柄，携带 stream | 输入 | Host | `aclblasHandle_t` | 非空指针，内部包含有效 `aclrtStream` | scalar |
| `trans` | $\operatorname{op}(A_i)$ 运算类型 | 属性 | Host 值 | `aclblasOperation_t` | `ACLBLAS_OP_N / T / C`（实数算子 `C ≡ T`） | attr |
| `m` | 矩阵 $A_i$ 的物理行数 | 属性 | Host 值 | `int` | $m \ge 0$；$m == 0$ 为合法 quick return | attr |
| `n` | 矩阵 $A_i$ 的物理列数 | 属性 | Host 值 | `int` | $n \ge 0$；$n == 0$ 为合法 quick return | attr |
| `alpha` | 乘法标量 | 输入 | Host | `const float*` | 非空指针，恒为 FLOAT32 | scalar |
| `Aarray` | $A_i$ 指针数组（Device 内存） | 输入 | Device | `const T* const []` | 元素数 `batchCount`；每个 $A_i$ 恒为 `lda × n`（与 `trans` 无关） | 指针数组 |
| `lda` | 矩阵 $A_i$ 的前导维度 | 属性 | Host 值 | `int` | $\text{lda} \ge \max(1, m)$（与 `trans` 无关） | attr |
| `xarray` | $x_i$ 指针数组（Device 内存） | 输入 | Device | `const T* const []` | 元素数 `batchCount`；逻辑长度 `lenX = (trans==N) ? n : m` | 指针数组 |
| `incx` | 向量 $x_i$ 的元素步长 | 属性 | Host 值 | `int` | 非零 `int`（支持负步长反向遍历） | attr |
| `beta` | 累加标量 | 输入 | Host | `const float*` | 非空指针，恒为 FLOAT32；$\beta == 0$ 不读 $y$ 旧值 | scalar |
| `yarray` | $y_i$ 指针数组（Device 内存） | 输出 | Device | `T* const []` | 元素数 `batchCount`；逻辑长度 `lenY = (trans==N) ? m : n`，原地覆写 | 指针数组 |
| `incy` | 向量 $y_i$ 的元素步长 | 属性 | Host 值 | `int` | 非零 `int`（支持负步长反向遍历） | attr |
| `batchCount` | 批次数 | 属性 | Host 值 | `int` | $\text{batchCount} \ge 0$；`0` 为合法 no-op | attr |

仓内现状：
- `include/cann_ops_blas.h` 已包含 5 个接口的完整公开声明；
- `blas/gemv_batched/arch35/` 已实现 Ascend 950PR 版本，`arch22/` 此前仅有复数 `cgemv_batched`，缺少 5 个实数变体实现，需按本方案补齐 `arch22` 实现与测试。

### aclblasSgemvBatched 类算子功能分析

- **算子功能**：对 `batchCount` 个独立的矩阵与向量执行批量矩阵-向量乘加计算；
- **变体 dtype 映射**：

| 变体接口 | 矩阵 $A$ | 向量 $x$ | 向量 $y$（输出） | 标量 $\alpha, \beta$ | 中间计算精度 |
| :--- | :---: | :---: | :---: | :--- :---: | :---: |
| `aclblasSgemvBatched`（S） | FP32 | FP32 | FP32 | FLOAT32 | FP32 |
| `aclblasHSHgemvBatched`（HSH） | FP16 (`uint16_t`) | FP16 (`uint16_t`) | FP16 (`uint16_t`) | FLOAT32 | FP32 |
| `aclblasHSSgemvBatched`（HSS） | FP16 (`uint16_t`) | FP16 (`uint16_t`) | FP32 (`float`) | FLOAT32 | FP32 |
| `aclblasTSTgemvBatched`（TST） | BF16 (`uint16_t`) | BF16 (`uint16_t`) | BF16 (`uint16_t`) | FLOAT32 | FP32 |
| `aclblasTSSgemvBatched`（TSS） | BF16 (`uint16_t`) | BF16 (`uint16_t`) | FP32 (`float`) | FLOAT32 | FP32 |

- **支持广播**：不支持广播（各 batch 独立，且各 batch 的 $y_i$ 之间不得重叠）；
- **核心优化方向**：
  1. **模板化五变体统一内核**：以 `<InType, OutType>` 模板统一覆盖 S / HSH / HSS / TST / TSS，输入端向量化 `Cast` 至 FP32 计算，输出端按 `OutType` 向量化 RNE 舍入写回；
  2. **指针数组异步批量加载**：核内根据 `blockIdx` 负责的 batch 区间，通过 `DataCopy` 将 `Aarray`、`xarray`、`yarray` 的 64 位指针批量读入片上 `bufPtr_`，消除多次离散访问；
  3. **列主序连续突发搬运**：无论 `OP_N`（按列 Axpy 累加）还是 `OP_T/OP_C`（按列 Dot 归约），均沿矩阵 $A_i$ 列主序连续读取，隐藏搬运延迟；
  4. **大中小 Batch 自适应负载均衡**：通过 `batchPerCore` 与 `batchTail` 计算，各核分配完全均衡的 batch 任务，全程 **0 核间同步、0 原子操作、0 Workspace**。

---

# 需求分析（required）

## 需求描述

使用 Ascend C 编程语言在 Atlas A2 / A3（`arch22`，Ascend 910B3 / 910_93）硬件上开发高性能句柄式算子族 `aclblasSgemvBatched`、`aclblasHSHgemvBatched`、`aclblasHSSgemvBatched`、`aclblasTSTgemvBatched`、`aclblasTSSgemvBatched`，通过 `handle` 绑定的 `aclrtStream` 异步下发 NPU kernel，计算行为与精度严格对标 cuBLAS 同名接口及 Netlib BLAS `cblas_sgemv`。

## 需求拆解

1. **严格 10 步参数校验与防重叠检查**：严格按 `handle` $\rightarrow$ `trans` $\rightarrow$ `m/n` $\rightarrow$ `lda >= max(1, m)` $\rightarrow$ `incx/incy != 0` $\rightarrow$ `batchCount >= 0` $\rightarrow$ `alpha/beta != nullptr` $\rightarrow$ `Aarray/xarray/yarray` 非空 $\rightarrow$ quick return 顺序校验；
2. **五精度变体 FP32 域高精度计算**：FP16/BF16 输入经 `uint16_t` 位模式载入并转 FP32 乘加累加，标量 $\alpha/\beta$ 始终以 FP32 参与运算，写回时按输出 dtype 舍入收窄；
3. **列主序 `OP_N` 与 `OP_T/OP_C` 双路径向量化流水**：`OP_N` 采用列向 `Axpy` 累加，`OP_T/OP_C` 采用列向 `Mul` + `ReduceSum` 归约，支持任意 `lda` padding 及正/负/大步长 `incx/incy`；
4. **全规模满核调度与零额外显存**：根据 `batchCount` 与多核拓扑（A2 为 40 核、A3 为 48 核）自动均分 batch 任务，Workspace 恒为 0 Bytes；
5. **特殊值与边界保护**：`batchCount=0 / m=0 / n=0` 直接 quick return；`alpha=0` 不读 $A/x$；`beta=0` 不读旧 $y$（防止旧 $y$ 中 `NaN` 污染）；
6. **双百达标验收**：5 变体合计 5000 条精度用例 100% PASS，1000 条性能用例 100% 达标（$\ge 0.80\times$ GPU Baseline，内控 $\ge 0.84\times$）。

---

# 详细设计（required）

## 算子分析

### 数学公式

对 $i \in \{0, 1, \dots, \text{batchCount} - 1\}$，令 $A_i = \text{Aarray}[i] \in \mathbb{R}^{m \times n}$（列主序存储，物理跨度 `lda`），$x_i = \text{xarray}[i]$，$y_i = \text{yarray}[i]$。

BLAS 步长寻址函数（支持负步长反向遍历）：

$$\text{idx}(k, \text{inc}, L) = \begin{cases} k \cdot \text{inc}, & \text{inc} > 0 \\ (L - 1 - k) \cdot (-\text{inc}), & \text{inc} < 0 \end{cases}$$

1. **当 `trans == ACLBLAS_OP_N` 时**（$\text{lenX} = n, \text{lenY} = m$）：
   $$y_i[\text{idx}(r, \text{incy}, m)] \leftarrow \alpha \sum_{c=0}^{n-1} A_i[r + c \cdot \text{lda}] \cdot x_i[\text{idx}(c, \text{incx}, n)] + \beta \cdot y_i[\text{idx}(r, \text{incy}, m)]$$

2. **当 `trans ∈ {ACLBLAS_OP_T, ACLBLAS_OP_C}` 时**（实数算子 `OP_C ≡ OP_T`，$\text{lenX} = m, \text{lenY} = n$）：
   $$y_i[\text{idx}(c, \text{incy}, n)] \leftarrow \alpha \sum_{r=0}^{m-1} A_i[r + c \cdot \text{lda}] \cdot x_i[\text{idx}(r, \text{incx}, m)] + \beta \cdot y_i[\text{idx}(c, \text{incy}, n)]$$

当 $\alpha = 0$ 时跳过 $A_i, x_i$ 读取，仅执行 $y_i \leftarrow \beta y_i$；当 $\beta = 0$ 时跳过旧 $y_i$ 读取，直接覆写新值。

### 支持数据类型

- **S**：`A, x, y` 为 `FLOAT32`（`float`）；
- **HSH / HSS**：`A, x` 为 `FLOAT16`（以 `uint16_t` 承载位模式），`y` 分别为 `FLOAT16` / `FLOAT32`；
- **TST / TSS**：`A, x` 为 `BFLOAT16`（以 `uint16_t` 承载位模式），`y` 分别为 `BFLOAT16` / `FLOAT32`；
- **标量 $\alpha, \beta$**：5 个变体均为 Host 侧 `const float*`。

### 支持形状

- $m \ge 0, n \ge 0, \text{batchCount} \ge 0$ 运行时任意维度（覆盖 $0, 1 \dots 4096$ 及以上）；
- $A_i$ 物理存储恒为 $\text{lda} \times n$，$\text{lda} \ge \max(1, m)$（与 `trans` 无关）；
- 步长 $\text{incx} \ne 0, \text{incy} \ne 0$（支持 $\pm 1$、小步长及大步长）；
- 各 batch 的 $y_i$ 存储区域不得相互重叠。

---

## 算子实现

### 实现方案

#### 3.2.1 host侧设计：

##### tiling策略：

Host 侧根据 `batchCount`、硬件可用 AIV 核数及矩阵维度推导 `GemvBatchedTilingData`：

| 调度策略 | 判定条件 | 核间切分逻辑 | 同步与写回机制 |
| :--- | :--- | :--- | :--- |
| **全核均分 Batch 模式** | $\text{batchCount} \ge \text{coreNum}$ | 每个 AIV 核分派 $\text{batchPerCore} = \lceil \text{batchCount} / \text{coreNum} \rceil$ 个 batch，尾核处理 $\text{batchTail}$ | 各核独立处理所属 batch，**0 核间同步、0 原子写回** |
| **小 Batch 压缩分核模式** | $0 < \text{batchCount} < \text{coreNum}$ | $\text{usedCoreNum} = \text{batchCount}$，每个激活核处理 1 个 batch | 仅启动有效核，消除空调度开销 |
| **极速 Quick Return 模式** | $\text{batchCount} == 0 \lor m == 0 \lor n == 0$ | 直接返回 `ACLBLAS_STATUS_SUCCESS` | 不下发 Kernel、不访问 Device 指针数组 |

##### Tiling 数据结构定义（`gemv_batched_tiling_data.h`）：

```cpp
#pragma once
#include <cstdint>

constexpr uint32_t GEMV_BATCHED_ARCH22_TILE = 2048U;
constexpr uint32_t GEMV_BATCHED_ARCH22_WIN_MAX = 4096U;

struct GemvBatchedTilingData {
    uint32_t dtype;        // 0: HSH, 1: S, 2: HSS, 3: TST, 4: TSS
    uint32_t trans;        // 0: OP_N, 1: OP_T / OP_C
    float alpha;
    float beta;
    uint32_t m;
    uint32_t n;
    uint32_t usedCoreNum;
    uint32_t batchCount;
    uint32_t batchPerCore;
    uint32_t batchTail;
    int32_t lda;
    int32_t incx;
    int32_t incy;
};
```

##### 任务均分：

- 总批次数 $B = \text{batchCount}$，可用 AIV 核数 $C = \text{GetAivCoreCount()}$；
- 每核处理最大 batch 数：$\text{maxPerCore} = (B + C - 1) / C$；
- 实际启用核数：$\text{usedCoreNum} = (B + \text{maxPerCore} - 1) / \text{maxPerCore}$；
- 尾核 batch 数：$\text{batchTail} = B - (\text{usedCoreNum} - 1) \times \text{maxPerCore}$。
- 每个 AIV 核心独立处理连续闭区间 $[\text{startBatch}, \text{startBatch} + \text{myBatches})$，彻底避免多核竞争。

##### 批量搬运：

- 矩阵 $A_i$ 沿列方向连续存储，使用 `DataCopyPad` 双缓冲（Ping-Pong）流水搬入片上 UB；
- 单位步长时输入/输出向量通过单条 `DataCopyPad` 突发读取与写回；非单位步长或负步长时在 UB 内以窗口缓存完成紧凑重组，保护步长间隙数据不被污染。

##### 1. 分核策略：

- 优先满核原则：$\text{usedCoreNum} = \min(\text{GetAivCoreCount()}, \text{batchCount})$（A2 最大 40 核，A3 最大 48 核）；
- 极小尺寸按实际 batch 数缩减核数，消除空核启动开销。

##### 2. 数据分块和内存优化策略：

UB 空间预算表（Atlas A2/A3 `DAV_2201` 单核 UB 上限 = 192 KiB，以 `TILE = 2048` float 为例）：

| Buffer 名称 | 用途 | 元素类型与大小 | 字节占用 | 生命周期 |
| :--- | :--- | :---: | :---: | :--- |
| `bufAIn_` | 矩阵列段搬入缓冲 | `float` $\times 2048$ | `8 KiB` | 列循环双缓冲 |
| `bufA32_` | FP16/BF16 转 FP32 矩阵计算缓冲 | `float` $\times 2048$ | `8 KiB` | 列循环内复用 |
| `bufXIn_` + `bufX32_` | 向量 $x$ 搬入与 FP32 转换缓冲 | `float` $\times 2048 \times 2$ | `16 KiB` | 块内常驻 |
| `bufYIn_` | 旧 $y$ 载入缓冲 | `float` $\times 2048$ | `8 KiB` | 块尾复用 |
| `bufAcc_` | 当前输出块 FP32 累加器 | `float` $\times 2048$ | `8 KiB` | 块内常驻 |
| `bufWork_` | 向量乘积与通用临时计算缓冲 | `float` $\times 2048$ | `8 KiB` | 列循环内复用 |
| `bufPtr_` | 批量加载的 Device 指针临时缓冲 | `uint64_t` $\times 64$ | `512 B` | batch 启动时复用 |
| `bufRed_` + `bufScalar_` | 归约求和与标量同步槽位 | `float` $\times 128$ | `512 B` | 列内积归约时复用 |
| `bufWin_`（条件使能） | 针对非单位步长的大窗口缓存 | `float` $\times 4096$ | `16 KiB` | 仅非单位步长申请 |
| **合计** | — | — | **`73 KiB`** | **远低于 192 KiB 上限（利用率 ~38%），安全余量充足** |

> **零额外 Workspace（Zero-Workspace）**：所有计算与指针解引用均在片上 UB 完成，Host 侧 **0 Bytes** 额外 Device Workspace 分配，无显存分配失败与 OOM 风险。

##### 3. tilingkey规划策略：

5 个变体通过 Host 侧模板实例化统一分派，`GemvBatchedTilingData` 以纯 POD 结构体按值下发至 Device 侧，核函数直接读取结构体字段执行，无需额外的动态 tilingkey 查找开销。

##### 数据检测：

严格按任务书 §2.5 规定的 10 步顺序执行 Host 侧防御校验：

```mermaid
flowchart TD
    Start["调用 aclblas*gemvBatched"] --> S1{"1. handle == nullptr?"}
    S1 -- Yes --> R1["返回 ACLBLAS_STATUS_HANDLE_IS_NULLPTR"]
    S1 -- No --> S2{"2. trans ∈ {N, T, C}?"}
    S2 -- No --> R2["返回 ACLBLAS_STATUS_INVALID_ENUM"]
    S2 -- Yes --> S3{"3. m < 0 || n < 0?"}
    S3 -- Yes --> R3["返回 ACLBLAS_STATUS_INVALID_VALUE"]
    S3 -- No --> S4{"4. lda < max(1, m)?"}
    S4 -- No --> R4["返回 ACLBLAS_STATUS_INVALID_VALUE"]
    S4 -- Yes --> S5{"5. incx == 0 || incy == 0?"}
    S5 -- Yes --> R5["返回 ACLBLAS_STATUS_INVALID_VALUE"]
    S5 -- No --> S6{"6. batchCount < 0?"}
    S6 -- Yes --> R6["返回 ACLBLAS_STATUS_INVALID_VALUE"]
    S6 -- No --> S7{"7. alpha == nullptr || beta == nullptr?"}
    S7 -- Yes --> R7["返回 ACLBLAS_STATUS_INVALID_VALUE"]
    S7 -- No --> S8{"8. batchCount==0 || m==0 || n==0?"}
    S8 -- Yes --> R8["Quick Return ACLBLAS_STATUS_SUCCESS (不访问指针数组)"]
    S8 -- No --> S9{"9. Aarray/xarray/yarray == nullptr?"}
    S9 -- Yes --> R9["返回 ACLBLAS_STATUS_INVALID_VALUE"]
    S9 -- No --> S10{"10. 形状跨度溢出 int32 域?"}
    S10 -- Yes --> R10["返回 ACLBLAS_STATUS_INVALID_VALUE"]
    S10 -- No --> S11{"alpha == 0 && beta == 1?"}
    S11 -- Yes --> R11["Quick Return ACLBLAS_STATUS_SUCCESS"]
    S11 -- No --> Launch["计算 Tiling 并异步启动 AIV Kernel"]
```

---

#### 3.2.2 kernel侧设计：

算子采用纯 AIV 核函数（`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`），核内主循环遍历所属 batch 区间 $[\text{startBatch}, \text{startBatch} + \text{myBatches})$：

##### 1. `OP_N` 路径（列向连续读取 + 向量 `Axpy` 累加）

1. 从 `AarrayGm_`、`xarrayGm_`、`yarrayGm_` 读取当前 batch 的指针 $A_i$、$x_i$、$y_i$；
2. 沿输出行区间按 `TILE = 2048` 分段，使用 `Duplicate` 将 `bufAcc_` 清零；
3. 沿列 $c \in [0, n)$ 循环：
   - 读取标量 $x_i[\text{idx}(c, \text{incx}, n)]$ 并转为 FP32；
   - 通过双缓冲 `DataCopyPad` 连续搬入列段 $A_i[r_0..r_0+\text{curM}, c]$；
   - 若输入为半精度，执行向量 `Cast<float, InType>`；
   - 执行向量 `Axpy(bufAcc_, bufA32_, x_val, curM)` 累加至输出累加器；
4. 列循环结束后，执行 `Muls(bufAcc_, bufAcc_, alpha, curM)`；若 $\beta \ne 0$，读取旧 $y_i$ 段转为 FP32 执行 `Axpy(bufAcc_, bufYIn_, beta, curM)`；
5. 若输出为半精度，执行 `Cast<OutType, float, RoundMode::CAST_RINT>`，写回 $y_i$ 对应区间。

##### 2. `OP_T / OP_C` 路径（列向连续读取 + 向量 `Mul` / `ReduceSum` 归约）

1. 从指针数组解引用当前 batch 的基址；
2. 沿输出列区间按 `TILE = 2048` 分段，对每个输出元素 $c$：
   - 沿行维按 `TILE` 分段：将 $x_i$ 载入片上，双缓冲搬入 $A_i[r_0..r_0+\text{curM}, c]$ 并转为 FP32；
   - 执行向量 `Mul(bufWork_, bufA32_, bufX32_, curM)` 并累加，通过 `ReduceSum` 获得列内积标量 `dot`；
3. 在 FP32 域计算最终结果 `res = alpha * dot + (beta == 0 ? 0.0f : beta * y_old)`；
4. 按 `OutType` 舍入并写回 $y_i[\text{idx}(c, \text{incy}, n)]$。

##### 3. 特殊值与边界保护

- **尾部车道屏蔽**：所有向量指令严格传入实际有效长度 `curM`，屏蔽无效车道，杜绝 `0.0f * Inf = NaN` 精度污染；
- **`beta == 0` 强保护**：严格跳过旧 $y_i$ 读取，防止旧 $y_i$ 含 `NaN` 时产生 `0 * NaN = NaN`；
- **`alpha == 0` 强保护**：跳过 $A_i$ 与 $x_i$ 的全部读取与乘法计算，仅做 $y_i = \beta y_i$；
- **步长间隙与 Padding 保护**：非单位步长仅读写逻辑映射位置，步长间隙与 `lda > m` 区域绝对不被覆盖。

---

## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| :--- | :---: |
| Atlas 800I/T A2（`ascend910b3`） | √ |
| Atlas 800I/T A3（`ascend910_93`） | √ |

---

## 算子约束限制

1. **数据类型**：5 个接口分别严格对应 S（FP32）、HSH（FP16→FP16）、HSS（FP16→FP32）、TST（BF16→BF16）、TSS（BF16→FP32），标量 `alpha/beta` 均为 Host `FLOAT32`；
2. **矩阵存储格式**：每个 $A_i$ 恒按列主序存储为 `lda × n`，$\text{lda} \ge \max(1, m)$（与 `trans` 无关）；
3. **步长限制**：`incx != 0`、`incy != 0`；
4. **内存重叠限制**：各 batch 的 $y_i$ 输出区域不得相互重叠；每个 batch 内部 $y_i$ 可写区域与 $A_i / x_i$ 可读区域不得重叠；
5. **广播限制**：不支持跨 batch 广播或维度广播。

---

# 可维可测分析

## 精度标准/性能标准

| 验收标准 | 描述(不涉及说明原因) | 标准来源 |
| :--- | :--- | :--- |
| **精度标准** | 1. 采用生态算子 **Mixed Tolerance（混合容差）** 标准：<br>   - `S / HSS / TSS`（FLOAT32 输出）：$\text{rtol} = \text{atol} = 2^{-13} \approx 1.22 \times 10^{-4}$，$\text{matched\_ratio} \ge 0.99$，$\text{max\_abs\_error} \le \max(10^{-2}, 32 \cdot \text{ULP})$；<br>   - `HSH`（FLOAT16 输出）：$\text{rtol} = \text{atol} = 2^{-10} \approx 10^{-3}$，$\text{matched\_ratio} \ge 0.99$，$\text{max\_abs\_error} \le \max(10^{-1}, 32 \cdot \text{ULP})$；<br>   - `TST`（BFLOAT16 输出）：$\text{rtol} = \text{atol} = 2^{-7} \approx 7.8 \times 10^{-3}$，$\text{matched\_ratio} \ge 0.99$，$\text{max\_abs\_error} \le \max(10^{-1}, 32 \cdot \text{ULP})$；<br>2. Golden 口径：由 CPU 侧 Netlib `cblas_sgemv` 逐 batch 生成（FP64 累加后按输出 dtype 收窄）；<br>3. 全量 5000 条精度用例（5 变体各 1000 条）100% PASS（0 FAIL / 0 SKIP）。 | 任务书 §3.2 验收规范 |
| **性能标准** | 1. 全量 1000 条性能基准用例（5 变体各 200 条）100% 达标（0 FAIL / 0 SKIP）；<br>2. 正式判据（kernel-to-kernel）：`msprof op` 采集 NPU kernel Task Duration（warmup 5 次 + 有效采样 $\ge 10$ 次取平均），逐例达到 `gpu_baseline.csv`（`gpu_ms`）的 $\ge 0.80\times$ 性能（`NPU_us <= GPU_us * 1.25`），内部自测预留 5% 安全余量（$\ge 0.84\times$）；<br>3. 辅助交叉验证：同步输出 GTest `[PERF] avg_us` 端到端事件计时，不替代正式判据。 | 任务书 §3.3 验收规范 |

## 兼容性分析

1. **接口兼容性**：严格按照 `include/cann_ops_blas.h`（约 L287-308）既有 5 个函数原型实现，零头文件改动，与 `arch35`（Ascend 950PR）版本保持完全一致的签名、状态码与语义；
2. **工程与构建兼容性**：实现代码独立收敛于 `blas/gemv_batched/arch22/`，测试代码注册于 `test/gemv_batched/arch22/`，支持 `bash build.sh --ops=sgemv_batched --soc=ascend910b3` 单算子与全量构建；
3. **生态对标兼容性**：参数顺序、指针数组结构、$A_i$ 恒为 `lda × n`（`lda >= max(1, m)`）存储布局、`OP_C ≡ OP_T` 实数转置语义、负步长反向遍历及 batch 输出不重叠校验均与 cuBLAS 对应接口及 Netlib BLAS `sgemv` 保持完全一致。
