# Ascend 950 平台 `aclsparseCcsrgeam2` 算子方案设计文档

> **所属任务**：CANN 社区任务 —— 《CANN训练营创智学院-aclsparseCcsrgeam2算子开发（950）》  
> **任务入口**：https://www.hiascend.com/activities/task-center/details/71d97095db5a4d0faacbd8057a259eb9  
> **目标仓库与硬件**：`cann/ops-sparse` · Ascend 950PR / 950DT（`arch35` / `dav-3510`）

---

## 1. 需求背景与问题定位（required）

### 1.1 任务目标

在科学计算（如电磁场有限元、量子化学哈密顿量组装、频域电网仿真）与大规模图计算中，复数稀疏矩阵的加权叠加 $C = \alpha A + \beta B$ 是高频基础内核。当前 `cann/ops-sparse` 在 Ascend 950 架构下仅提供了单精度实数版本 `aclsparseScsrgeam2`，尚缺少单精度复数 `complex64` 版本。

本方案旨在 `cann/ops-sparse` 仓内完整交付 `aclsparseCcsrgeam2`（包含 `aclsparseComplex64` 公共 ABI、`aclsparseCcsrgeam2_bufferSizeExt` 与 `aclsparseCcsrgeam2`），复用共享结构分析接口 `aclsparseXcsrgeam2Nnz`，并在确保 `aclsparseScsrgeam2` 零回归的前提下，达成 Ascend 950 全场景精度、性能与 L2 内存约束要求。

### 1.2 现有代码基线与瓶颈剖析

#### 1.2.1 涉及工程模块

| 模块职责 | 源码路径 | 核心变更 |
|---|---|---|
| 公共类型与 C API 声明 | `include/cann_ops_sparse.h` | 定义唯一公共 8B `aclsparseComplex64`，暴露 `Ccsrgeam2` 两项新接口 |
| Tiling 与显式 Workspace 协议 | `sparse/csrgeam2/arch35/csrgeam2_tiling_data.h` | 定义 128B 对齐多段 workspace 偏移公式与各阶段 TilingData |
| Host 侧契约校验与分核调度 | `sparse/csrgeam2/arch35/csrgeam2_host.cpp` | 全量参数/指针归属/溢出/别名校验、16 模式支持与多核调度 |
| Ascend C `arch35` 核函数 | `sparse/csrgeam2/arch35/csrgeam2_kernel.h/.cpp` | 208 KiB 动态 UB、MTE2/MTE3 流水与 5 路零溢出 SIMT 专核 |
| 单元测试与接口文档 | `test/csrgeam2/arch35/csrgeam2_test.cpp`、`sparse/csrgeam2/README.md` | 补齐 Complex64 ABI/16 模式/异常测试及完整接口文档 |

#### 1.2.2 基线参考管线（Baseline）与性能短板

原有 FP32 基线与 cuSPARSE 三阶段调用流程一致：

```mermaid
sequenceDiagram
    participant Caller as 调用方 (Host)
    participant API as ops-sparse Host API
    participant NPU as AIV Kernel (Baseline)
    Caller->>API: 1. bufferSizeExt(...)
    API-->>Caller: 返回 workspace 字节数
    Caller->>API: 2. aclsparseXcsrgeam2Nnz(...)
    API->>NPU: 发射逐行 GM 扫描计数 + 前缀和
    NPU-->>API: 回写 rowPtrC 与 nnzC
    API-->>Caller: HOST 同步返回 / DEVICE 异步返回
    Caller->>API: 3. aclsparseScsrgeam2(...) (仅 FP32)
    API->>NPU: 发射逐行 GM 双指针有序归并
    NPU-->>Caller: 写出 colIndC 与 valC
```

将上述基线直接推广至 Ascend 950 `complex64` 会暴露四类典型瓶颈：
1. **片上 UB 空间受限**：常规三尖括号发射默认仅开放 8 KiB SIMT UB，无法承载 MTE2/MTE3 批量搬运；
2. **标量与 GM 访存延迟放大**：`complex64` 单元素达 12B（4B `colInd` + 8B `float2`），逐行直接读 GM 在高行宽（`width = 32 / 128`）下受延迟主导；
3. **2 的幂次行宽触发 UB Bank 冲突**：若采用 1 线程处理 1 行，在 `width = 8 / 32 / 128` 场景下相邻线程地址步长为 32B/128B/256B，引发 8~32 路 Bank 冲突；
4. **单核/单核函数通吃导致寄存器溢出或空转**：将窄行、宽行、不交、全同全部塞入同一 `__simt_vf__` 核函数，会抬高寄存器占用并导致 1024 线程并发溢出；而在 `m = 1024`、`width = 8` 等小矩阵下若核数或活跃 Warp 不足，固定开销占比显著放大。

---

## 2. 功能与接口规格分析（required）

### 2.1 语义契约

给定同维度 $m \times n$ 的两个通用型 CSR 稀疏矩阵 $A, B$（仅支持非转置模式，`ACL_SPARSE_MATRIX_TYPE_GENERAL`），其每行列索引严格递增且无重复，输出同样按行严格递增的 CSR 矩阵 $C$：

- **结构语义**：$\mathcal{S}(C_i) = \mathcal{S}(A_i) \cup \mathcal{S}(B_i)$，保留显式零元素、$\alpha=0$、$\beta=0$ 及正负抵消后的零值位置；
- **数据类型**：数值与标量统一采用 8 字节复数结构体 `aclsparseComplex64`（`real` 偏移 0、`imag` 偏移 4，4 字节对齐），索引与行指针为 `int32_t`；
- **16 种运行模式**：`descrA/B/C` 各自独立支持 0-based / 1-based（$2^3=8$ 组合），与 `ACL_SPARSE_POINTER_MODE_{HOST, DEVICE}` 叉乘共 16 种模式全覆盖；
- **流与确定性契约**：全部设备任务严格入队 `handle` 绑定流；`DEVICE` 模式全程异步不触发 Host 同步；输入缓冲区只读；同结构更新 `valA/valB` 后可复用 `rowPtrC` 重复执行 `aclsparseCcsrgeam2`。

### 2.2 公开接口与参数约束

```cpp
typedef struct {
    float real;
    float imag;
} aclsparseComplex64;

aclsparseStatus_t aclsparseCcsrgeam2_bufferSizeExt(
    aclsparseHandle_t handle, int m, int n,
    const aclsparseComplex64 *alpha, const aclsparseMatDescr_t descrA, int nnzA,
    const aclsparseComplex64 *csrValA, const int *csrRowPtrA, const int *csrColIndA,
    const aclsparseComplex64 *beta, const aclsparseMatDescr_t descrB, int nnzB,
    const aclsparseComplex64 *csrValB, const int *csrRowPtrB, const int *csrColIndB,
    const aclsparseMatDescr_t descrC, const aclsparseComplex64 *csrValC,
    const int *csrRowPtrC, const int *csrColIndC, size_t *pBufferSizeInBytes);

aclsparseStatus_t aclsparseXcsrgeam2Nnz(
    aclsparseHandle_t handle, int m, int n,
    const aclsparseMatDescr_t descrA, int nnzA,
    const int *csrSortedRowPtrA, const int *csrSortedColIndA,
    const aclsparseMatDescr_t descrB, int nnzB,
    const int *csrSortedRowPtrB, const int *csrSortedColIndB,
    const aclsparseMatDescr_t descrC, int *csrSortedRowPtrC,
    int *nnzTotalDevHostPtr, void *workspace);

aclsparseStatus_t aclsparseCcsrgeam2(
    aclsparseHandle_t handle, int m, int n,
    const aclsparseComplex64 *alpha, const aclsparseMatDescr_t descrA, int nnzA,
    const aclsparseComplex64 *csrValA, const int *csrRowPtrA, const int *csrColIndA,
    const aclsparseComplex64 *beta, const aclsparseMatDescr_t descrB, int nnzB,
    const aclsparseComplex64 *csrValB, const int *csrRowPtrB, const int *csrColIndB,
    const aclsparseMatDescr_t descrC, aclsparseComplex64 *csrValC,
    int *csrRowPtrC, int *csrColIndC, void *pBuffer);
```

关键校验规则：
- **非法句柄 / 描述符**：`handle == nullptr` 返回 `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`；非 `GENERAL` 矩阵类型返回 `ACL_SPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED`；非法基址/负尺寸/I32 溢出（含 `m == INT32_MAX` 或 `nnz + base > INT32_MAX`）返回 `ACL_SPARSE_STATUS_INVALID_VALUE`；
- **指针空间校验**：通过 `aclrtPointerGetAttributes` 核对 `alpha/beta/nnzTotalDevHostPtr` 是否与当前 `pointerMode` 匹配，核对全部 CSR 数组与 `workspace` 位于当前 Device；
- **内存别名防护**：在 `Nnz` 与 `Compute` 入口检查输出区（`rowPtrC/colIndC/valC/pBuffer`）与输入区及彼此间无字节区间重叠。

---

## 3. 核心架构与详细设计（required）

### 3.1 复数运算模型与非有限值语义

对第 $r$ 行的任意归一化列坐标 $c \in \mathcal{S}(A_r) \cup \mathcal{S}(B_r)$（比较前分别减去 `baseA`、`baseB`，写出时统一加上 `baseC`），设复数标量 $\alpha = (\alpha_r, \alpha_i)$、$\beta = (\beta_r, \beta_i)$，元素值 $a = (a_r, a_i)$、$b = (b_r, b_i)$：

$$
C_{r,c} = \begin{cases}
(\alpha_r a_r - \alpha_i a_i,\; \alpha_r a_i + \alpha_i a_r), & c \in \mathcal{S}(A_r) \setminus \mathcal{S}(B_r) \\
(\beta_r b_r - \beta_i b_i,\; \beta_r b_i + \beta_i b_r), & c \in \mathcal{S}(B_r) \setminus \mathcal{S}(A_r) \\
\big((\alpha_r a_r - \alpha_i a_i) + (\beta_r b_r - \beta_i b_i),\; (\alpha_r a_i + \alpha_i a_r) + (\beta_r b_i + \beta_i b_r)\big), & c \in \mathcal{S}(A_r) \cap \mathcal{S}(B_r)
\end{cases}
$$

所有乘法与加法均直接在 IEEE-754 `float` 上执行，保证 `NaN`、`+Inf`、`-Inf` 及混合特殊值按标准浮点语义自然传播。

### 3.2 Ascend 950 分层执行架构图

```mermaid
flowchart LR
    subgraph Host["Host 校验与分流层 (csrgeam2_host.cpp)"]
        H1["参数/溢出/别名/PointerMode强校验"]
        H2["Workspace 128B对齐规划\n(最大8.04MiB = 6.28% L2)"]
    end

    subgraph NnzStage["Stage 2: Xcsrgeam2Nnz"]
        N_EMPTY["双空 -> FillKernel\n单侧空 -> CopyOffsetKernel"]
        N_SMALL["极小矩阵(m<=1024, nnz<=16384)\n单核融合 NnzFusedSmallKernel"]
        N_MULTI["通用多核(<=56 AIV, 208KiB UB)\nNnzKernel(1024T) + PrefixSumKernel"]
    end

    subgraph CompStage["Stage 3: Ccsrgeam2"]
        C_EMPTY["双空 -> EmptyComputeKernel\n单侧空 -> PingPong ScaleCopyCKernel"]
        C_UB["通用多核 ComputeCKernel (208KiB UB)\nMTE2预载rowPtr + 二分切批 + MTE3流水写回"]
        C_K1["2*C == A+B -> IdenticalUbSimt (512T)"]
        C_K2["C == A+B & 窄宽(<=64) -> DisjointSingleTileUbSimt (1024T)"]
        C_K3["C == A+B & 宽行(>64) -> DisjointWarpUbSimt (1024T)"]
        C_K4["通用交叠/小批 -> WarpUbSimt (512T, 单tile特化)"]
        C_K5["窄行/偏斜 -> TinyUbSimt (512T) / 超长行 -> LongRowSimt (256T)"]
    end

    H1 --> H2
    H2 --> N_EMPTY & N_SMALL & N_MULTI
    N_EMPTY & N_SMALL & N_MULTI --> C_EMPTY & C_UB
    C_UB --> C_K1 & C_K2 & C_K3 & C_K4 & C_K5
```

### 3.3 Host 分核与内存（L2 / UB）预算设计

1. **自适应多核切分（56 AIV）**：
   - 极小矩阵（`m <= 256 && nnzA + nnzB <= 8192`）走单核启动以最小化 launch 开销；
   - 中小矩阵（`m ∈ [512, 2048]`，如 `1024×8 block_graph`）按 `numBlocks = min(56, ceil(m / 16))` 铺满全部 56 核，消除空闲 AIV；
   - 其余大规模矩阵按 `numBlocks = min(56, ceil(m / 32))` 行均分，确保每核至少 1 个完整 Warp 的连续行任务。

2. **显式 Device Workspace 布局（L2 约束）**：
   显式工作区仅与行数 $m$ 相关、与稀疏分布和 $nnz$ 无关，各段均按 128B（950 缓存行粒度）对齐：

   | 分段 | 用途 | 字节公式 | `m = 1,048,576` 实测占用 |
   |---|---|---|---|
   | `nnzPerRow` | 每行并集非零元计数 | $\text{Align}_{128}(\max(m,1)\times 4)$ | `4,194,304 B` |
   | `blockSums` | 多核块级非零元汇总 | $\text{Align}_{128}(128 \times 4)$ | `512 B` |
   | `nnzCDev` | 设备侧 `nnzC` 回读槽 | `128 B` | `128 B` |
   | `warpScratch` | 块内 Scan/Reduce 暂存 | $\text{Align}_{128}(128 \times 8 \times 4)$ | `4,096 B` |
   | `longRowQueue` | 长行协同任务队列 | $\text{Align}_{128}(128 \times 65 \times 4)$ | `33,280 B` |
   | **显式合计** | `bufferSizeExt` 返回值 | 全部 13 种稀疏结构一致 | **`4,232,320 B` (4.04 MiB)** |
   | **总计（含句柄）** | 叠加 `aclsparseCreate` 4 MiB 默认区 | 运行期零额外动态申请 | **`8,426,624 B` (8.04 MiB，占 128 MiB L2 的 6.28%)** |

3. **208 KiB 动态 UB 切批预算**：
   通过 `aclrtLaunchKernelWithArgsArray` 配置 `ACL_RT_LAUNCH_KERNEL_ATTR_DYN_UBUF_SIZE = 208 KiB`：
   - **Nnz 核**：每批最多 1024 行、`colA/colB` 各 24,576 个 `int32`（`96 KiB × 2`），总 UB 约 `204.4 KiB`；
   - **ComputeC64 核**：每批最多 512 行、`A/B` 各 4,096 个元素（各 `48 KiB`）、`C` 输出 8,192 个元素（`96 KiB`），总 UB 约 `198.1 KiB`，恰好对齐 `w = 128 disjoint` 的 32 行整波容量；
   - **单侧 `ScaleCopyC` 核**：双槽 Ping-Pong 各 6,144 个复数元素（`72 KiB × 2 = 144 KiB`），实现 MTE2/SIMT/MTE3 流水重叠。

### 3.4 Kernel 关键算法与基线差异总结

1. **精确数学充要条件驱动的 5 路零溢出专核**：
   利用已知的批内元素数 `batchElemsA/B/C`，在 $O(1)$ 内做数学无损判定：
   - 对任意行 $r$ 均有 $|A_r \cup B_r| \ge \max(|A_r|, |B_r|) \ge \frac{|A_r|+|B_r|}{2}$，故 `2 * batchElemsC == batchElemsA + batchElemsB` **当且仅当** 批内每一行满足 $A_r = B_r$，直接走 1D 线性复数加 `IdenticalUbSimt`；
   - 同理 `batchElemsC == batchElemsA + batchElemsB` **当且仅当** 批内每一行严格不交 $A_r \cap B_r = \emptyset$，按行宽进一步分流至零 ballot 的 `DisjointSingleTileUbSimt`（`<= 64`，如 `w=32`）与宽行 `DisjointWarpUbSimt`（`> 64`，如 `w=128`），避免单核代码膨胀引发 1024T 寄存器溢出；
   - 通用交叠与小批（`batchRows <= 64 && avg >= 6`）走 `WarpUbSimt`（内置 `lenA <= 32 && lenB <= 32` 单 tile 无循环快速路径与 `LowerBoundUb32` 无分支 6 步二分）；
   - 极窄/偏斜批走 `TinyUbSimt`（32 行分类器：轻行 1T/row，重行由 Warp 接管），单行超过 UB 批容量则转 256 线程 GM Set-Union Merge-Path（`LongRowSimt`）。

2. **与 Baseline 实现的关键差异对比**：

| 维度 | Baseline 参考实现 | 本方案 Ascend 950 (`arch35`) 实现 | 工程收益 |
|---|---|---|---|
| 片上 UB 利用 | 8 KiB 默认上限，直接访问 GM | `DYN_UBUF_SIZE = 208 KiB` + MTE2/MTE3 `DataCopyPad` 批量搬运与异步事件重叠 | 消除高延迟 GM 随机读，支撑大吞吐复数归并 |
| 行指针切批 | 逐行标量读取 `rowPtr` | 整块 MTE2 预载 512/1024 行 + $O(1)$ 整块快判 + $O(\log N)$ 单调二分 | 标量流水占比从 >34% 降至 1%–3% |
| 宽行归并访存 | 1T/row 跨行扫描 | 32-lane stride-1 合并访存 + Shar 100% Warp 一致二分 + `LowerBoundUb32` | 消除 `w=8/32/128` UB Bank 冲突，零 `asc_shfl` |
| 核函数特化 | 单一通用归并核 | 5 路独立零溢出 `__simt_vf__` + `m∈[512,2048]` 56 核铺满 | `65536×128 disjoint` 降至 `394 µs`，`1024×8` 提速 24%，`w=32` 提速 18%–31% |
| 空侧/双空处理 | 走通用逻辑或 Host 空返回 | 单侧 Ping-Pong `ScaleCopyC`；双空发射轻量 `EmptyComputeKernel` | 单侧达 HBM 峰值带宽，双空具备完整流序与 profiler 可观测性 |

### 3.5 硬件支持与约束边界

- **支持芯片**：Ascend 950PR / Ascend 950DT（`arch35` / `dav-3510`）；Atlas A2 / A3 不在本任务交付范围。
- **使用约束**：仅支持非转置、`ACL_SPARSE_MATRIX_TYPE_GENERAL`、每行列索引严格升序无重复、维度与非零数满足 `int32` 上界约束；`aclsparseScsrgeam2` 保持向后兼容。

---

## 4. 特性交叉矩阵分析

| 交叉维度 | 覆盖矩阵 | 设计保障 |
|---|---|---|
| 索引基址 × 指针模式 | `(baseA, baseB, baseC) ∈ {0,1}^3 × {HOST, DEVICE}`（16 模式） | 归零比较 + `baseC` 写出；`aclrtPointerGetAttributes` 强检；HOST 同步 / DEVICE 异步 |
| 13 类稀疏结构 | `overlap` / `disjoint` / `identical` / `empty_a` / `empty_b` / `both_empty` / `empty_rows` / `long_row` / `skew` / `cancel` / `stencil` / `block_graph` / `hub_graph` | 5 路 UB 批专核 + 单侧 Ping-Pong + 双空核 + 256T Merge-Path 全覆盖无死角 |
| 特殊数值与零语义 | `alpha=0`、`beta=0`、双零、数值抵消、`NaN`、`+Inf`、`-Inf`、`special_mixed` | 严格保留并集结构与显式零；IEEE-754 自然传播非有限值 |
| 工程健壮性 | 非默认 `aclrtStream`、同结构复用 `rowPtrC`、输入只读、确定性复现、别名拦截 | 全程绑定 `handle->stream`，无全局状态残留，Host 入口全区间重叠检测 |

---

## 5. 可维可测与 Ascend 950 实机自验证结果

### 5.1 实机自验证总表（`Ascend950PR_9579` · CANN `9.2.1` · 驱动 `25.7.rc1.6`）

| 验证项 | 验收标准 | 实机验证结果（产物 SHA256 `7cb3b9bb...`） | 判定 |
|---|---|---|---|
| **ATK 固定 200 用例** | 结构精确一致 + 实虚部 FLOAT32 混合容差（`atol=rtol=2^-13`，≥99%，有限误差上界 `max(1e-2, 32·ULP)`） | **200 / 200 PASS (100.0%)**（含 ACC-001/002/003 及 64 例特殊值） | **达标** |
| **ATK 随机 800 用例** | `accuracy.yaml` 新 seed 随机生成 800 例全过 | **800 / 800 PASS (100.0%)**（seed=`589952834`） | **达标** |
| **ATK 特殊非有限专项** | NaN/Inf mask 与符号一致，有限分量逐点满足混合容差 | **64 / 64 PASS (100.0%)**（seed=`41109`） | **达标** |
| **C++ UT 与 §3.5 契约** | `Scsrgeam2` 零回归 + ABI + 异常/别名/流隔离/复用 | GTest **65 / 65 PASS** + §3.5 契约 **11 / 11 PASS** | **达标** |
| **203 例性能（`msprof`）** | 逐例 `nnz` 与 `compute` 均满足 `GPU Kernel / NPU Kernel >= 0.30`（`warmup=10, repeats=50`） | **203 / 203 PASS (100.0%)**：<br>- NNZ：`min=0.3734×`, `med=0.8334×`, `max=25.98×`<br>- Compute：`min=0.3989×`, `med=1.1196×`, `max=83.59×`<br>- Combined：`min=0.3854×`, `med=1.0261×`, `max=31.21×`<br>（全部 203 例 × 50 采样最差单次均 `>= 0.355×`） | **达标** |
| **内存与 L2 分支** | `MAX_ACCEPTANCE_SHAPE` 全 13 种结构总 workspace ≤ 950 单芯 L2 | 总 workspace **`8,426,624 B` (8.04 MiB)** ≤ `134,217,728 B` (128 MiB L2，占比 **6.28%**)；官方 `memory` 大例（808 MB I/O）实测通过 | **达标** |

### 5.2 环境与兼容性备注

- 原有 `aclsparseScsrgeam2` 接口经 50+ 项 GTest 回归验证，功能与性能无退化；
- 当前公开仓 `ATK` 最新版本为 `26.9.8`（与任务书提及的 `26.9.24` 在 `-tk accuracy` 下存在 `export_custom_data` 钩子差异），精度 1,064 例均由官方 ATK 原样执行，性能 203 例与内存采集在不修改 `test_cases/` 与 `ATK` 源码的前提下复用官方 `audit_atk_cases.py`、`collect_gpu.py:sample()`、`benchmark.py`、`records.py` 及 `kernel.py` 全量校验，并对标任务包随附的冻结 `gpu_performance_ccsrgeam.csv`。

---

## 附录：修订历史

| 日期 | 版本 | 修订内容 | 修订人 |
|---|---|---|---|
| 2026-12-03 | v1.0.0 | 完成 Ascend 950 `aclsparseCcsrgeam2` 分层架构、5 路零溢出 UB 核设计、L2 预算与全量实机自验归档 | `Y-TARL` |
