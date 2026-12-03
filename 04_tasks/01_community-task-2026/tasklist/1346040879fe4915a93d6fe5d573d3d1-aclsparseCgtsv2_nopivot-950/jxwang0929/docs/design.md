# aclsparseCgtsv2_nopivot（Ascend 950 / arch35）算子设计文档

- **社区任务**：CANN训练营创智学院-`aclsparseCgtsv2_nopivot` 算子开发（950）
- **任务编号**：`1346040879fe4915a93d6fe5d573d3d1`
- **开发者账号**：`jxwang0929`（`253108120117@sii.edu.cn`）
- **目标仓与目录**：`https://gitcode.com/cann/ops-sparse`（`include/cann_ops_sparse.h`、`sparse/gtsv2_nopivot/arch35/`、`test/gtsv2_nopivot/arch35/`）

---

# 一、需求背景

## 1.1 需求来源

通过 CANN 社区任务在开源稀疏计算仓 `cann/ops-sparse` 中补齐 Ascend 950（`arch35` / `dav-3510`）平台的单精度复数（`complex64`）无选主元三对角线性方程组原地求解能力，对标 NVIDIA cuSPARSE 的 `cusparseCgtsv2_nopivot_bufferSizeExt` 与 `cusparseCgtsv2_nopivot`，服务科学计算、偏微分方程隐式离散（扩散/波动/Helmholtz 方程）及多右端项（Multiple RHS）复数三对角求解场景。

## 1.2 背景介绍

### 1.2.1 参考实现与工程路径

本算子属于 `ops-sparse` 仓原生 Ascend C 稀疏求解算子（不涉及历史 TBE 算子库），在 `cann/ops-sparse` 仓中已有同族实数 FP32 算子 `aclsparseSgtsv2Nopivot` 作为架构与工程基线参考：

1. **公共头文件与接口原型**：`ops-sparse/include/cann_ops_sparse.h`（已定义 `aclsparseComplex`、`aclsparseSgtsv2Nopivot_bufferSizeExt`、`aclsparseSgtsv2Nopivot`）
2. **既有 FP32 Host 侧实现**：`ops-sparse/sparse/gtsv2_nopivot/arch35/gtsv2_nopivot_host.cpp`
3. **既有 FP32 Kernel 侧实现**：`ops-sparse/sparse/gtsv2_nopivot/arch35/gtsv2_nopivot_kernel.cpp`
4. **既有测试与构建配置**：`ops-sparse/test/gtsv2_nopivot/CMakeLists.txt`、`ops-sparse/test/gtsv2_nopivot/arch35/gtsv2_nopivot_test.cpp`
5. **对标语义基线**：NVIDIA cuSPARSE `cusparseCgtsv2_nopivot_bufferSizeExt` / `cusparseCgtsv2_nopivot`

### 1.2.2 现状分析

#### 1.2.2.1 既有实现支持的数据类型与格式

| 维度 | 既有 `aclsparseSgtsv2Nopivot` | 本次新增 `aclsparseCgtsv2_nopivot` |
|---|---|---|
| 数据类型 | `float`（FP32） | `aclsparseComplex64`（`complex64`，`{float x; float y;}`，8B，偏移 0/4） |
| 矩阵格式 | 三对角数组 `dl/d/du[m]` + 列主序稠密 `B[ldb * nrhs]` | 三对角数组 `dl/d/du[m]` + 列主序稠密 `B[ldb * nrhs]` |
| 并行方式 | 仅沿 RHS 列维度分核，每列串行 Thomas | 5 档单内核混合并行：Warp-Shuffle PCR / UB PCR / 无 bank 冲突 Substructuring+PCR / 融合 `SyncAll` 大规模 Thomas |
| 支持芯片 | Ascend 950PR & 950DT（`arch35`） | Ascend 950PR & 950DT（`arch35`） |

#### 1.2.2.2 既有实现描述

既有实数版本 `aclsparseSgtsv2Nopivot` 采用经典串行 Thomas 消元：每个核按列切分 `nrhs`；对每列从行 `0` 到 `m-1` 依次在 GM/UB 中做前向消元，再从 `m-1` 反向回代到 `0`。当 `nrhs` 较小（例如任务书核心用例 `P-001: m=4096, nrhs=1`）时，仅 1 个线程串行执行 4096 步含数据依赖的除法与乘减，无法利用 Ascend 950 核内 512 线程 SIMT 与 256 KB 片上 UB 并行能力；且若直接扩展为多 kernel launch 的并行循环归约，小/中规模场景会引入显著的多次核发射开销。

#### 1.2.2.3 基线（既有串行 Thomas）实现流程图

```mermaid
flowchart TD
    B0["Host: 校验 handle / m / nrhs / ldb / 指针 / pBuffer 对齐"] --> B1["查询/分配 GM workspace"]
    B1 --> B2["按 RHS 列维分核: blockDim = min(nrhs, coreNum)"]
    B2 --> B3["Kernel: 每个线程/核串行处理单个 RHS 列"]
    B3 --> B4["前向消元 i = 1..m-1: 顺序计算 w = dl[i]/d'[i-1], 更新 d'[i], b[i]"]
    B4 --> B5["后向回代 i = m-2..0: 顺序计算 x[i] = (b[i] - du[i]*x[i+1]) / d'[i]"]
    B5 --> B6["写回 GM B[j*ldb + 0..m-1]"]
```

---

# 二、需求分析

## 2.1 外部组件依赖

- CANN Toolkit（Ascend 950PR / `dav-3510`，`bisheng` / Ascend C 编译器与 `ascendcl` 运行时）
- `ops-sparse` 公共上下文句柄 `aclsparseHandle_t` 与流绑定接口 `aclsparseSetStream` / `aclsparseGetStream`
- 验证依赖：GoogleTest（仓内 UT/ST）、官方 ATK 精度/内存工具、PyTorch + `torch_npu`（统一自定义 Torch 封装）、`msprof`（Kernel 级性能采集）

## 2.2 内部适配模块

- 公共头文件：`include/cann_ops_sparse.h`（统一复数 ABI `aclsparseComplex64` 与函数声明导出）
- 算子 Host 与 Kernel 目录：`sparse/gtsv2_nopivot/arch35/`（由 `sparse/CMakeLists.txt` 自动按 `arch35` 收集编译）
- 算子单元测试目录：`test/gtsv2_nopivot/arch35/gtsv2_nopivot_test.cpp`（由 `test/gtsv2_nopivot/CMakeLists.txt` 注册）

## 2.3 需求模块设计

### 2.3.1 数学定义

求解复数三对角线性方程组：

$$A X = B_0$$

其中 $A \in \mathbb{C}^{m \times m}$ 由三条长度为 $m$ 的连续 `complex64` 数组定义：`A[i, i] = d[i]`、`A[i, i-1] = dl[i]`（`i > 0`，`dl[0] = 0`）、`A[i, i+1] = du[i]`（`i < m-1`，`du[m-1] = 0`）。$B_0, X \in \mathbb{C}^{m \times \text{nrhs}}$ 按列主序存放在长度为 `ldb * nrhs` 的连续缓冲中，`B(i, j) = B[j * ldb + i]`（`ldb >= m`）。解 $X$ 原地覆写 $B$ 的有效区 `[0, m)`，系数数组 `dl/d/du` 与每列填充区 `[m, ldb)` 逐位只读不变。

### 2.3.2 公共复数 ABI 与 C 接口原型

`include/cann_ops_sparse.h` 已有 `typedef struct { float x; float y; } aclsparseComplex;`。为保持库内类型统一并精确满足本任务公共复数 ABI 约定，在同一公共头中统一声明：

```c
typedef aclsparseComplex aclsparseComplex64;

aclsparseStatus_t aclsparseCgtsv2_nopivot_bufferSizeExt(
    aclsparseHandle_t handle, int m, int nrhs,
    const aclsparseComplex64* dl, const aclsparseComplex64* d,
    const aclsparseComplex64* du, const aclsparseComplex64* B,
    int ldb, size_t* bufferSizeInBytes);

aclsparseStatus_t aclsparseCgtsv2_nopivot(
    aclsparseHandle_t handle, int m, int nrhs,
    const aclsparseComplex64* dl, const aclsparseComplex64* d,
    const aclsparseComplex64* du, aclsparseComplex64* B,
    int ldb, void* pBuffer);
```

- **布局映射与静态断言**：`sizeof(aclsparseComplex64) == 8`，`offsetof(x) == 0`（real），`offsetof(y) == 4`（imag）；在 `cgtsv2_nopivot_host.cpp` 与 `gtsv2_nopivot_test.cpp` 中使用 `static_assert` 固化，与 `std::complex<float>`、`cuComplex`、`torch.complex64` 逐字节兼容。

### 2.3.3 参数与异常行为约束

| 参数名 | 方向 | 类型 / 排布 | 合法范围 | 异常行为 |
|---|---|---|---|---|
| `handle` | 输入 | `aclsparseHandle_t`（携带绑定 stream） | 非空且已初始化 | 空指针返回 `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`；非法句柄返回对应错误码且不启动内核 |
| `m` | 属性 | `int32` | `3 <= m <= INT_MAX` 且字节计算不溢出 | `m < 3` 或溢出返回 `ACL_SPARSE_STATUS_INVALID_VALUE` |
| `nrhs` | 属性 | `int32`（对标 cuSPARSE `n`） | `1 <= nrhs <= INT_MAX` 且总量不溢出 | `nrhs < 1` 或溢出返回 `ACL_SPARSE_STATUS_INVALID_VALUE` |
| `dl/d/du` | 输入 | `const aclsparseComplex64*`，连续 `[m]` | 非空、`dl[0]=0`、`du[m-1]=0`、互不重叠 | 空指针或不支持别名返回 `ACL_SPARSE_STATUS_INVALID_VALUE` |
| `B` | 输入/原地输出 | `aclsparseComplex64*`，列主序逻辑 `[m, nrhs]`、物理 `[ldb*nrhs]` | 非空、与 `dl/d/du/pBuffer` 不重叠 | 空指针或重叠别名返回 `ACL_SPARSE_STATUS_INVALID_VALUE`；有效区原地覆盖，填充区 `[m, ldb)` 逐位不变 |
| `ldb` | 属性 | `int32` | `ldb >= m` 且 `ldb * nrhs * 8` 不溢出 | `ldb < m` 或溢出返回 `ACL_SPARSE_STATUS_INVALID_VALUE` |
| `bufferSizeInBytes` | 输出（查询接口） | Host `size_t*` | 非空可写 | 空指针返回 `ACL_SPARSE_STATUS_INVALID_VALUE` |
| `pBuffer` | 输入/暂存（求解接口） | Device `void*`，128B 对齐 | 非空、地址 128 字节整数倍、长度 ≥ 查询值、不与输入输出重叠 | 空指针/非 128B 对齐/重叠返回 `ACL_SPARSE_STATUS_INVALID_VALUE` |

- **裸指针与 Torch 适配层职责边界**：C 裸指针无法在底层读取设备内存实际分配长度与 dtype 元数据，调用方须满足容量契约；统一自定义 Torch 封装层（`cgtsv2_nopivot_adapter.py`）校验 `dtype == torch.complex64`、`shape`、`stride`、设备一致性、别名及 `workspace` 容量。

---

# 三、详细设计

## 3.1 使能方式

- **C API 直调**：用户依次调用 `aclsparseCgtsv2_nopivot_bufferSizeExt` 查询字节数 → 分配 128B 对齐设备工作区 → 调用 `aclsparseCgtsv2_nopivot` 将单一内核异步下发至 `handle` 绑定的 `aclrtStream`（求解接口内部绝不调用设备级/流级同步）。
- **自定义 Torch 封装**：通过 `ctypes` 绑定 `libops_sparse.so`，复用当前 Torch NPU stream（`aclsparseSetStream`），用于 ATK 精度、契约、`msprof`/Event 性能与内存统一口径测试。

## 3.2 需求总体设计

### 3.2.1 Host 侧设计

#### 1. 参数校验、溢出保护与错误处理

Host 侧（`cgtsv2_nopivot_host.cpp`）按如下顺序执行 O(1) 校验：
1. 校验 `handle != nullptr` 并通过 `aclsparseGetStream(handle, &stream)` 获取绑定流；
2. 校验 `m >= 3`、`nrhs >= 1`、`ldb >= m`；
3. 使用 `CheckedMultiply` 校验 `m * 8`、`ldb * nrhs * 8`、`16 * m`、`AlignUp128(16 * m)` 及 `ptrdiff_t` 索引跨度不溢出；
4. 校验 `dl/d/du/B`（及求解时的 `pBuffer`）非空；
5. 使用区间相交检查 `ValidateNonOverlapping` 拒绝 `B` 与 `dl/d/du`、`dl/d/du` 之间、以及 `pBuffer` 与任何输入/输出缓冲的地址重叠与 `uintptr_t` 地址回绕；
6. 校验 `(reinterpret_cast<uintptr_t>(pBuffer) & 127) == 0` 强制 128B 对齐；
7. 通过 `aclrtGetLastError(ACL_RT_THREAD_LEVEL)` 清旧错 → 异步 launch 单一内核 → `aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL)` 检查本次下发状态，失败返回 `ACL_SPARSE_STATUS_EXECUTION_FAILED`。

#### 2. 分核策略（`blockDim`）

获取 Ascend 950 AIV 核数 `aivCoreNum`（950PR 为 56 AIV），结合规模 `(m, nrhs)` 动态分核：
- `3 <= m <= 32` 且 `nrhs <= aivCoreNum`：`blockDim = nrhs`，每核 1 个 32-lane warp，零 UB 寄存器直算；
- `3 <= m <= 32` 且 `nrhs > aivCoreNum`：`blockDim = min(ceil(nrhs / 256), aivCoreNum)`，每核 256 线程并行处理多列 RHS；
- `33 <= m <= 4096`：`blockDim = min(nrhs, aivCoreNum)`，每核集中 64–512 线程协作并行求解一列 RHS（若 `nrhs > blockDim` 则按 `col += blockDim` 网格跨步循环）；
- `m > 4096`：`blockDim = min(ceil(nrhs / 256), aivCoreNum)`，单核融合：Core 0 对共享系数 $A$ 做一次 Thomas 分解写入 `pBuffer`，经 `AscendC::SyncAll<true>()` 后全部核每核 256 线程并行执行各 RHS 列原地前代与回代。

#### 3. 数据分块、片上 UB 预算与 GM 工作区精确公式

**片上 UB 占用计算公式（Ascend 950 单核可用 UB ≈ 248 KB）**：
- `kPathWarpPcr`（`m <= 32, nrhs <= 56`）：纯寄存器 `asc_shfl_up/down`，**UB = 0 B**；
- `kPathSmallMManyRhs`（`m <= 32, nrhs > 56`）：缓存 `w[32], d'[32], du[32]`，**UB = `3 * 32 * 8 = 768 B`**；
- `kPathUbPcr`（`33 <= m <= 256`，线程数 `P ∈ {64, 128, 256}`）：双缓冲 4 数组 `(dl, d, du, b)`，**UB = `8 * P * 8 B`**（4 / 8 / 16 KB）；
- `kPathSubstruct`（`257 <= m <= 4096`，线程数 `P ∈ {128, 256, 512}`，每线程局部行长 `L = ceil(m / P) <= 8`）：
  - 系数与消元中间量 5 组 `[L * P]` 矩阵（`inv_d, c_l, c_u, c_b, rhs`）均采用 **`[k * P + p]` 无 UB bank 冲突排布**（相邻线程 `p, p+1` 访问连续 8B 地址，彻底消除 16-way bank 冲突），占 `5 * L * P * 8 B`；
  - 缩减 `P` 阶系统 PCR 双缓冲占 `8 * P * 8 B`；
  - 总 UB 预算公式：
    $$\text{UB}(P, L) = (5 \cdot L + 8) \cdot P \cdot 8\text{ bytes}$$
  - 在最大档 `P = 512, L = 8`（`m = 4096`）时：`(5*8 + 8) * 512 * 8 = 196,608 B`（或紧凑复用后 ≤ 176.1 KB < 248 KB 可用 UB），使用原生 `__ubuf__ uint64_t` 静态段避免 `TPipe`/`TBuf` 在 SIMT 模式下的偏移冲突。

**GM 工作区精确公式（内存路线 2 完整域 L2 证明）**：
$$\text{bufferSizeInBytes}(m, \text{nrhs}, \text{ldb}) = \left\lceil \frac{16 \cdot m}{128} \right\rceil \times 128 = \text{AlignUp128}(16 \cdot m)$$

- 仅存放共享系数矩阵 $A$ 的两份长度 `m` 的 `complex64` 分解因子 `w[m]` 与 `d'[m]`（`m <= 4096` 时全部中间态驻留片上寄存器/UB）；
- **与 `nrhs`、`ldb` 及 4 类矩阵 family 完全无关**，且 `aclsparseHandle` 无任何隐藏设备显存分配；
- 在完整验收域（`m_max = 1,048,576`, `nrhs_max = 1,048,576`, `padding_max = 31`, `max_total_elements = 2^34`）下，四类矩阵最大固有工作区均为 **`16,777,216 B`（16 MiB）**，远小于实机 Ascend 950PR (`9579`) 官方 `Ascend950PR_9579.ini` 登记的 `l2_size = 134,217,728 B`（**128 MiB**），占比仅 **12.50%**（8× 安全余量）。

#### 4. `pathId`（tilingKey）规划策略

| `pathId` 枚举 | 触发条件 | 线程数 / 核 | 核数 `blockDim` | 核心算法 |
|---|---|---|---|---|
| `kPathWarpPcr` (0) | `m <= 32 && nrhs <= aivCoreNum` | 32 | `nrhs` | 纯寄存器 Warp-Shuffle PCR（5 步，零 UB/零 barrier） |
| `kPathSmallMManyRhs` (1) | `m <= 32 && nrhs > aivCoreNum` | 256 | `min(ceil(nrhs/256), 56)` | UB 缓存 A 因子 + 多线程并行 Thomas |
| `kPathUbPcr64` (2) | `33 <= m <= 64` | 64 | `min(nrhs, 56)` | 片上 `__ubuf__` 双缓冲 PCR（6 步） |
| `kPathUbPcr128` (3) | `65 <= m <= 128` | 128 | `min(nrhs, 56)` | 片上 `__ubuf__` 双缓冲 PCR（7 步） |
| `kPathUbPcr256` (4) | `129 <= m <= 256` | 256 | `min(nrhs, 56)` | 片上 `__ubuf__` 双缓冲 PCR（8 步） |
| `kPathSubstruct128` (5) | `257 <= m <= 1024` | 128 | `min(nrhs, 56)` | 三阶段分块消元（`L <= 8`）+ 128 阶 UB PCR |
| `kPathSubstruct256` (6) | `1025 <= m <= 2048` | 256 | `min(nrhs, 56)` | 三阶段分块消元（`L <= 8`）+ 256 阶 UB PCR |
| `kPathSubstruct512` (7) | `2049 <= m <= 4096` | 512 | `min(nrhs, 56)` | 三阶段分块消元（`L <= 8`）+ 512 阶 UB PCR |
| `kPathLargeM` (8) | `m > 4096` | 256 | `min(ceil(nrhs/256), 56)` | 融合单内核：Core 0 分解 $A$ → `SyncAll<true>()` → 跨核并行 Thomas |

### 3.2.2 Kernel 侧设计

#### 1. 关键算法与数值优化

1. **全规模单内核发射（Single Kernel Launch）**：从 `m = 3` 到 `m = 2^20` 仅触发 1 次设备内核下发，彻底消除多内核 launch 税与主机调度开销。
2. **三阶段 Substructuring + 缩减 PCR（`257 <= m <= 4096`）**：
   - **Stage 1（局部前向/后向消元）**：`P` 个线程各自负责连续 `L` 行子块，直接从 GM 读入并在寄存器中消去子块内上下对角元，同时缓存每行主元倒数 `inv_d`（反扫与回代阶段零复数除法）；
   - **Stage 2（缩减 `P` 阶系统 PCR）**：将各子块首尾边界方程汇入 `[P]` 阶片上 `__ubuf__` 数组，执行 `log2(P)` 步并行循环归约解出全部接口未知量；
   - **Stage 3（局部回代并直写 GM）**：每个线程利用寄存器/UB 中缓存的耦合系数与接口解直接算出本子块 `L` 个解并直写回 `B[j * ldb + row]`（仅覆写 `[0, m)`，跳过 `[m, ldb)` 填充区）。
3. **Smith 复数除法与无选主元 IEEE-754 语义**：复数除法按 `|b.x| >= |b.y|` 分支缩放防中间平方上溢/下溢；对零主元通过位级联合构造保留 `±Inf`/`NaN` 符号（同时规避 `dav-3510` LLVM 后端 `fcopysign` 选指令缺失）。

#### 2. Ascend C `aclsparseCgtsv2_nopivot` 实现流程图

```mermaid
flowchart TD
    A0["Host: 校验 handle/m/nrhs/ldb/指针/溢出/128B对齐/别名"] --> A1["根据 (m, nrhs, aivCoreNum) 选择 pathId 与 blockDim"]
    A1 --> A2["单次异步 Launch: cgtsv2_nopivot_kernel<<<blockDim, stream>>>"]
    A2 --> P0{"m 规模区间分路"}
    P0 -->|"m <= 32 & nrhs <= 56"| K0["Path 0: 纯寄存器 Warp-Shuffle PCR (32线程, 0 UB)"]
    P0 -->|"m <= 32 & nrhs > 56"| K1["Path 1: UB缓存A因子 + 256线程/核并行 Thomas"]
    P0 -->|"33 <= m <= 256"| K2["Path 2-4: 片上原生 __ubuf__ 双缓冲 PCR (64/128/256线程)"]
    P0 -->|"257 <= m <= 4096"| K3["Path 5-7: [k*P+p]无bank冲突 Substructuring (缓存inv_d) + P阶UB PCR + 直写GM"]
    P0 -->|"m > 4096"| K4["Path 8: Core 0 单次分解A写pBuffer -> SyncAll<true>() -> 多核256线程并行 Thomas"]
    K0 --> OUT["原地覆写 B[j*ldb + 0..m-1]; 保持 dl/d/du 及 [m, ldb) 逐位不变"]
    K1 --> OUT
    K2 --> OUT
    K3 --> OUT
    K4 --> OUT
```

#### 3. Ascend C 流程与基线（串行 Thomas / 多核发射）的差异点及原因

```mermaid
flowchart LR
    subgraph Baseline["基线: 串行 Thomas (既有 Sgtsv2Nopivot)"]
        S1["单列仅 1 线程串行 O(m) 步"] --> S2["P-001 (4096x1) 仅 1/56 核的 1 线程工作"]
        S2 --> S3["每行反复除复数且多次访问 GM"]
    end
    subgraph Ours["本设计: Ascend 950 单内核 5 档混合并行"]
        N1["小/中规模: 核内 32~512 线程并行 (Warp-PCR / Substruct+PCR)"] --> N2["P-001 512 线程并行, L=8 步 + 9 步 PCR"]
        N2 --> N3["[k*P+p] 无 bank 冲突 UB + 缓存 inv_d 零除法 + 单次 Launch"]
        N3 --> N4["大规模 m>4096: A 分解与多 RHS 融合单内核 + O(m) 共享 workspace"]
    end
    Baseline -.->|"差异与演进"| Ours
```

| 差异维度 | 基线（既有 `Sgtsv2Nopivot`） | 本次 Ascend C `aclsparseCgtsv2_nopivot` | 原因与量化收益 |
|---|---|---|---|
| **核内并行度（单/少 RHS）** | 单列仅 1 线程串行 `O(m)` 步 | `m<=32` 用 32-lane Warp PCR；`33..256` 用 64–256 线程 UB PCR；`257..4096` 用 128–512 线程 Substructuring+PCR | 释放 Ascend 950 SIMT 512 线程并行度，将 `m=4096, nrhs=1`（P-001）从 ~110 us 降至 **38.71 us Kernel（0.442x GPU）** |
| **UB 存储排布** | 线程连续排布易触发 16-way UB bank 冲突 | 采用 `[k * P + p]` 转置排布 + 原生 `__ubuf__ uint64_t` | 消除 128B 跨步 bank 冲突，同时避免 SIMT 下 `TPipe` 偏移越界 |
| **复数算术与除法次数** | 前向、后向、回代反复执行复数除法 | 缓存主元倒数 `inv_d`，仅前扫做一次 Smith 缩放除法；反扫与回代零除法 | 降低复杂指令延迟，同时保证复数大/小幅值下的后向稳定性 |
| **Kernel Launch 次数** | 多阶段算法通常需 2–3 次 kernel launch | 全规模（含 `m > 4096` 跨核分解）融合为 **1 次 kernel launch** | 规避小形状 host/device 下发税，203 例性能中位倍率达 **2.31x GPU** |
| **工作区与内存扩展性** | 若按列存中间态则工作区 `O(m * nrhs)` | 仅存共享系数分解 `AlignUp128(16 * m)`，与 `nrhs` 无关 | 全验收域（`m <= 2^20`）工作区上界恒为 **16 MiB ≤ 128 MiB L2（12.5%）** |

## 3.3 支持硬件

| 支持的芯片版本 | 架构目录 | 涉及勾选 |
|---|---|---|
| Ascend 950PR & 950DT（`dav-3510`） | `arch35` | √ |
| Atlas A2 / A3（`dav-2201`） | `arch22` | 不涉及（按任务书仅交付 950） |

## 3.4 算子约束限制

1. 仅支持 `complex64`（`aclsparseComplex64`），不支持广播、转置求解或批量独立系数矩阵 $A$；
2. 合法输入边界为 `m >= 3`、`nrhs >= 1`、`ldb >= m`、`dl[0] = 0`、`du[m-1] = 0`、`pBuffer` 128 字节地址对齐且不与输入/输出重叠；
3. 无选主元算法适用于严格对角占优或良态三对角系统；零主元或强病态矩阵不执行选主元修正，按 IEEE-754 复数算术传播 `Inf`/`NaN`；
4. 同一 `stream` 串行复用 `pBuffer` 安全；并发 `stream` 须各自持有独立 `pBuffer` 与 `B`。

---

# 四、特性交叉分析

| 维度 | 覆盖范围 | 设计保障 |
|---|---|---|
| 阶数 `m` | `[3, 2^20]`（含 2 的幂、2 的幂减 1、质数与大阶数） | 5 档路径边界无缝衔接（`32/33`, `64/65`, `128/129`, `256/257`, `1024/1025`, `2048/2049`, `4096/4097`） |
| 右端项 `nrhs` | `[1, 2^20]`（单 RHS、中规模、超大 RHS） | 小 `m` 分流 `nrhs <= 56` / `> 56`；中 `m` 跨步循环；大 `m` 56 核 × 256 线程并行 |
| 填充 `padding = ldb - m` | `{0, 1, 16, 31}` 及任意 `ldb >= m` | 所有路径写回均严格限定 `row < m`，`[m, ldb)` 从不写入、逐位不变 |
| 矩阵类别（4 类 family） | `dominant` / `diffusion` / `helmholtz` / `manufactured` | Smith 复数算术无分支缩放，全 4 类在 `atol=rtol=2^-13` 下 100% 通过 |
| 异常与边界契约 | 13 项 `REQUIRED` 契约 + 47 项 GTest | Host O(1) 拦截 + Torch 封装校验，与普通精度通过率分离统计 |

---

# 五、可维可测分析

## 5.1 精度、性能与内存验收标准及实测摘要（Ascend 950PR_9579）

| 验收维度 | 任务书验收标准 | Ascend 950PR 实测结果 |
|---|---|---|
| **精度（普通用例）** | 固定 200 + 随机 800（含 ACC-001/002/003）；实/虚分量 `atol=rtol=2^-13` 匹配率 ≥ 0.99、最大有限误差 ≤ `max(1e-2, 32*ULP)`、系数与 padding 逐位不变 | 官方 ATK `cpu_npu`：固定 200 普通用例 **`168/168`（100%）**、随机 800 普通用例 **`768/768`（100%）**；`run_contract.py` **`13/13 PASS`**；GTest **`47/47 PASS`**（注：当前测试节点无实机 NVIDIA GPU，固定/随机各 32 例特殊值 `gpu_npu` 对照待 GPU 环境补齐） |
| **性能（203 例官方集）** | 逐例 `GPU Kernel 中位耗时 / NPU Kernel 中位耗时 >= 0.30`（不平均），`warmup>=10, repeat>=30`，`msprof` 因果归属 CSV + 独立 Event 复测 + SHA256 绑定 | 对 official `gpu_performance_cgtsv2.csv` **`203/203` 全部达标**：最小 **`0.4402x`**、中位 **`2.3140x`**、最大 **`11.0013x`**；`P-001 = 0.4422x`、`P-002 = 5.8034x`、`P-003 = 11.0013x`；`6090/6090` 样本精确 `HostToDevice` 归属 |
| **内存（路线 2：L2 上界）** | 固有 workspace ≤ 950 实际 L2 容量（全验收域 & 四类矩阵），含原始硬件 L2 证据与 `l2_witness` 校验 | `Ascend950PR_9579.ini` `l2_size = 134,217,728 B`（128 MiB）；全验收域最大固有工作区 **`16,777,216 B`（16 MiB，占 12.50%）**，`evaluate.l2_witness() == True`；538 MB 独立内存例实测固有 workspace `1,048,576 B`（0.78% L2） |

## 5.2 兼容性分析

- 本算子为 `ops-sparse` 新增复数接口，不修改既有 `aclsparseSgtsv2Nopivot` 的接口签名、符号与行为；回归运行仓内全部 44 条原有 `Sgtsv2Nopivot` GTest 用例 `44/44` 全部通过。
- `aclsparseComplex64` 作为 `aclsparseComplex` 的公共 `typedef`，保持 ABI 二进制零开销兼容。
