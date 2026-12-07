# 需求背景

## 需求来源

本设计文档面向 CANN 社区任务「CANN训练营创智学院 - `aclsparseCcsrgeam2` 算子开发（950）」，任务链接：<https://www.hiascend.com/activities/task-center/details/71d97095db5a4d0faacbd8057a259eb9>。

目标是在 `cann/ops-sparse` 仓库中，为 Ascend 950（`arch35` / DAV-3510）新增单精度复数（`complex64`）CSR 稀疏矩阵加权求和三阶段公共算子 `aclsparseCcsrgeam2`，并复用/增强共享结构统计接口 `aclsparseXcsrgeam2Nnz`，保证已有 FP32 接口 `aclsparseScsrgeam2` 零回归。

## 背景介绍

稀疏矩阵加权求和 $C = \alpha A + \beta B$ 是科学计算、有限元刚度矩阵装配、迭代求解器预处理和图算法中的基础稀疏算子。当前 `ops-sparse` 仓库已提供 FP32 版本的 `aclsparseScsrgeam2` / `aclsparseScsrgeam2_bufferSizeExt` 及共享接口 `aclsparseXcsrgeam2Nnz`，但缺少单精度复数 `complex64`（交错 8 字节）类型实现，且既有基础实现在 Ascend 950 硬件上的带宽利用、长尾行均衡与多核前缀和同步开销仍有较大优化空间。

### 接口参数与功能分析

算子遵循三阶段公共 C ABI（声明位于 `include/cann_ops_sparse.h`）：

1. `aclsparseCcsrgeam2_bufferSizeExt`：查询执行所需设备侧 workspace 字节数。
2. `aclsparseXcsrgeam2Nnz`：与 `aclsparseScsrgeam2` 共享，完成 CSR 行索引并集计数、合法性校验与全局前缀和，输出 `csrRowPtrC` 和总非零元数 `nnzC`。
3. `aclsparseCcsrgeam2`：读取 `csrRowPtrC`，完成逐行有序归并和复数标量乘加，输出 `csrColIndC` 和 `csrValC`。

| 参数 | 参数含义 | 数据类型 | 约束说明 |
| --- | --- | --- | --- |
| `handle` | 稀疏计算上下文句柄 | `aclsparseHandle_t` | 非空；绑定 `aclrtStream` 与 `pointerMode`（`HOST` / `DEVICE`） |
| `m`, `n` | 矩阵行数与列数 | `int` | `m >= 0, n >= 0`；空维度不允许携带正 `nnz`；`m + 1`、`n + base` 不超过 `INT32_MAX` |
| `alpha`, `beta` | 复数标量系数 | `const aclsparseComplex64 *` | 非空；内存空间须与当前 `pointerMode` 一致 |
| `descrA`, `descrB`, `descrC` | 矩阵描述符 | `const aclsparseMatDescr_t` | 非空；仅支持 `ACL_SPARSE_MATRIX_TYPE_GENERAL`，支持各自独立的 0-based / 1-based 索引基址 |
| `nnzA`, `nnzB` | 输入非零元个数 | `int` | `nnzA >= 0, nnzB >= 0`；`nnzA + nnzB + baseC <= INT32_MAX` |
| `csrRowPtrA/B/C` | 行指针数组 | `const int *` / `int *` | 长度 `m + 1`，设备内存，单调递增且首尾与 `base` / `nnz + base` 一致 |
| `csrColIndA/B/C` | 列索引数组 | `const int *` / `int *` | 设备内存，行内严格递增、无重复，取值位于 `[base, base + n)` |
| `csrValA/B/C` | 复数非零值数组 | `const aclsparseComplex64 *` / `aclsparseComplex64 *` | 设备内存，8 字节交错布局（`real` 偏移 0，`imag` 偏移 4，4 字节对齐） |
| `nnzTotalDevHostPtr` | 输出总非零元数指针 | `int *` | 非空；内存空间须与 `pointerMode` 一致 |
| `pBuffer` | 外部 workspace 缓冲区 | `void *` | 设备内存，至少 4 字节对齐，容量不小于 `bufferSizeExt` 查询值 |

# 需求分析

## 需求描述

基于 Ascend C（`arch35` / DAV-3510 SIMT + `TPipe` DMA 流水线）在 `ops-sparse` 仓库中实现高性能、符合 IEEE-754 复数语义和严格错误契约的 `aclsparseCcsrgeam2` 算子，并提供 C++ GTest 单元测试、Python `ctypes` 适配层与完整文档。

## 需求拆解

1. **公共接口与复数 ABI**：在 `include/cann_ops_sparse.h` 中定义 `aclsparseComplex64` 及 `aclsparseCcsrgeam2_bufferSizeExt` / `aclsparseCcsrgeam2`，更新 `aclsparseXcsrgeam2Nnz` 与 `docs/zh/api_list.md`。
2. **语义与精度**：严格保留 `structure(C) = structure(A) ∪ structure(B)`（零系数或正负抵消仍保留显式零坐标）；支持全部 16 种 `pointerMode × (baseA, baseB, baseC)` 组合；保留 `NaN` / `±Inf` 传播及符号位；保证重复运行按位确定性与固定结构复用正确性。
3. **契约与异常处理**：覆盖空指针、负维度、`int32` 溢出、非法 CSR（乱序/重复/越界/非单调/错起始）、双向 `pointerMode` 错配、工作区不足（`ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`）、非法地址别名（输出/工作区与输入/设备标量重叠）以及非默认流跨流事件隔离。
4. **性能与内存**：在 Ascend 950 上 203 例性能套件的 `nnz` 与 `compute` 阶段均满足 `GPU Kernel / NPU Kernel >= 0.30`；总固有 workspace（含句柄默认工作区）控制在 Ascend 950 128 MiB L2 容量以内，且 `bufferSizeExt` 保持 $O(1)$ 查询开销。
5. **回归兼容**：共享 `aclsparseXcsrgeam2Nnz` 改动不得引入 FP32 `aclsparseScsrgeam2` 精度或功能回归。

# 详细设计

## 算子分析

### 数学公式

对任意行 $r \in [0, m)$ 与列 $c \in [0, n)$：

$$
\text{structure}(C) = \text{structure}(A) \cup \text{structure}(B)
$$

$$
C_{r,c} = \begin{cases}
\alpha A_{r,c} + \beta B_{r,c}, & (r,c) \in A \cap B \\
\alpha A_{r,c}, & (r,c) \in A \setminus B \\
\beta B_{r,c}, & (r,c) \in B \setminus A
\end{cases}
$$

复数乘法与加法按实部/虚部显式展开：

$$
\text{Re}(s \cdot v) = s_r v_r - s_i v_i, \quad \text{Im}(s \cdot v) = s_r v_i + s_i v_r
$$

不在 `alpha == 0` 或 `beta == 0` 时跳过乘法直接写 0，以确保 `0 * Inf`、`0 * NaN` 等特殊值严格符合 IEEE-754 传播规则。

### 复数 ABI 定义

```cpp
typedef struct aclsparseComplex64 {
    float real;
    float imag;
} aclsparseComplex64;
```

结构体大小 8 字节、4 字节对齐，与 C++ `std::complex<float>`、PyTorch `torch.complex64` 及 cuSPARSE `cuComplex` 内存布局完全一致，无需跨语言数据重排。

### 支持数据类型与形状

- **数据类型**：`complex64`（新增 `aclsparseCcsrgeam2`），共享 `aclsparseXcsrgeam2Nnz` 同时兼容既有 `float32`（`aclsparseScsrgeam2`）。
- **矩阵格式**：非转置 CSR（`ACL_SPARSE_MATRIX_TYPE_GENERAL`），逻辑维度覆盖 $0 \le m, n \le 2^{20}$ 及一般合法稀疏尺寸（满足 `int32` 索引/计数不溢出）。

## 算子实现

### 实现方案

整体架构分为 Host 校验调度层与 Device 核函数层，代码位于 `sparse/csrgeam2/arch35/`。

#### Host 侧设计（`csrgeam2_host.cpp`）

1. **前置契约校验**：
   - 校验 `handle`、`descrA/B/C` 及必需指针非空，限制矩阵类型为 `GENERAL`、基址为 `0`/`1`，校验空维度无正 `nnz` 及 `int32` 上界（`m + 1`、`n + base`、`nnzA + nnzB + baseC`）。
   - 校验标量与 `nnzTotalDevHostPtr` 指针归属与当前 `pointerMode` 一致（`DEVICE` 模式下额外校验 4 字节对齐与设备内存 span；`HOST` 模式下清理未注册主机指针查询产生的线程错误状态）；校验设备缓冲区长度，workspace 不足返回 `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`。
   - 校验输出缓冲（`csrRowPtrC`/`csrColIndC`/`csrValC` 及 `DEVICE` 模式下的 `nnzTotalDevHostPtr`）与输入数组、workspace 以及设备侧 `alpha`/`beta` 之间不存在地址重叠。
2. **常数上界 Workspace 规划（$O(1)$ 查询）**：
   - 逐行计数直接暂存在调用方预分配的 `csrRowPtrC` 中，workspace 仅存放核间前缀和与长行调度控制结构，按最大 128 核静态上界分配并统一 128 字节对齐（末尾额外预留 128 字节余量以兼容调用方 4 字节对齐的 `pBuffer`）：

   | 路径 | 触发条件 | 查询字节数 | 主要布局内容 |
   | --- | --- | --- | --- |
   | 快速路径 | 空矩阵、单边为空或小规模单核 | `768 B` | `Csrgeam2NnzControl` + `segInvalid` + 对齐余量 |
   | 常规多核 | `nnzA + nnzB < 2048` | `18,176 B` | 上述内容 + `segSum64` + `warpPrefix64` |
   | 含长行协同 | `nnzA + nnzB >= 2048` | `575,744 B` | 上述内容 + `threadPrefix64` + `coreLongCount` + `coreLongRows` |

   - 即使在最大验收规模（`m = n = 1,048,576`，`nnzA = nnzB = 33,554,432`）下，显式工作区固定为 `575,744 B`（`562.25 KiB`）；计入 `aclsparseCreate` 分配的 `4 MiB` 默认工作区后总计 `4,770,048 B`（`4.55 MiB`），仅占 Ascend 950 `128 MiB` L2 容量的 `3.55%`。
3. **自适应分核策略（`ComputeGridBlocks`）**：
   - 通过无锁原子缓存（`std::atomic<uint32_t>`，且永不缓存 `0`）读取实际硬件 AIV 核数（Ascend 950 为 56 AIV）。
   - 小规模（`m <= 1024 && nnzA + nnzB <= 16384`）在 `Nnz` 阶段采用单核零 `SyncAll` 快速路径，避免多核同步延迟。
   - 中大规模基于每核行数与工作量代价模型（`kNnzSyncCapRowsPerCore = 80`、`kNnzSyncCapWorkPerCore = 5120`、`kNnzSmallMaxBlocks = 8`）动态缩放 `useBlocks`，在中等/小规模降低 `SyncAll` 尾延迟、大规模铺满全部 `aivCores`；`Compute` 阶段在无跨核同步场景优先铺满全部 `aivCores`。
4. **条件异步与流语义**：
   - 所有核函数入队到 `handle` 绑定的 `aclrtStream`。在输出与 workspace 预分配、`DEVICE` 标量模式且未触发主机回读/错误同步路径时保持异步返回；`HOST` 模式下 `aclsparseXcsrgeam2Nnz` 需将 `nnzC` 与错误状态回传主机并在绑定流上同步。

#### Kernel 侧设计（`csrgeam2_kernel.cpp`）

##### 1. Nnz 阶段：MTE2 双缓冲流水线与单次 Launch 融合前缀和

根据稀疏形态与数据流量在单次 kernel launch 内完成合法性检查、逐行并集计数、全局 64 位前缀和与 `csrRowPtrC`/`nnzC` 写出，常规无长行路径全流程仅需一次全芯片 `SyncAll`：

- **MTE2 双缓冲单边 Nnz 流水线（`csrgeam2_single_side_nnz_tile_kernel`）**：
  - 当单边为空且 `m >= numBlocks * 64 && nnzSrc >= 262144` 时启用，使用 142.25 KiB 静态 UB 池构筑 `MTE2 DataCopyPad || PIPE_V 128-bit int4 范围与单调性校验及行指针平移 || MTE3 写出 csrRowPtrC` 三级双缓冲流水线。
  - 全部行指针差值采用 `int64_t` 校验，杜绝畸形非单调 `rowPtr` 的 32 位符号回绕越界风险；超宽单行先排空在途 tile 并以 `PipeBarrier<PIPE_ALL>()` 隔离后回退 GM 校验。
- **MTE2 双缓冲双边 Nnz 流水线（`csrgeam2_nnz_tile_fused_kernel`）**：
  - 当双边非空且 `m >= numBlocks * 64`、满足宽行大流量（`nnzSum >= 2M && nnzSum >= 96m`）或窄行大流量（`nnzSum >= 512K && nnzSum <= 24m`）时启用，全程复用调用方 UB 池尾端 256 B scratch（零 VF 本地 `__ubuf__` 分配，规避 DAV-3510 UB aliasing）。
  - 宽行块（`numRows <= 64`）分派 1024 线程 `Csrgeam2NnzUbTileMode1Simt`，在 UB 内完成 `int4` 校验与寄存器缓存倍增/二分求交（满 Warp 128 列、16 字节对齐等长行启用无掩码单趟缓存快速路径，避免 1024 线程寄存器溢出）。
  - 中窄行块（`numRows > 64`）分派 512 线程 `Csrgeam2NnzUbTileCountSimt`（Mode 2 8-lane 子 Warp 协作 / Mode 3 单线程短行扫描）；Mode 3 内置 `asc_ballot` 宽行检出与 32-lane Warp 协作 Merge Path 回退，避免偏斜/幂律分布（`skew`）中个别宽行串行化拖慢整 Warp。
- **常规融合路径（`csrgeam2_nnz_fused_kernel`）**：
  - **Phase 1（`Csrgeam2NnzPhase1Simt`，512 线程 = 16 Warp）**：按核切分 `[0, m)`（全 64 位边界与 `int64_t` 步进），三级按行宽分派（短行 `lenA + lenB <= 32` 单线程扫描、中宽行 8-lane 子 Warp 读入 `alignas(32)` UB、宽行 32-lane 整 Warp UB Merge Path）；超长行入队配额严格限制为 `kMaxLongPerWarp = 4`（16 Warp 合计 `64 == kCsrgeam2MaxLongRowsPerCore`），杜绝静默丢行。
  - **循环外 64 位段内归约**：`Phase1`、`Rescan` 与 `TileFinalizePhase1` 均在循环内按 lane 独立累加 `int64_t threadSum`，循环外仅做一次全 Warp 64 位 `Csrgeam2WarpInclusiveScan64` 归约，既彻底消除 32 位 `asc_reduce_add` 溢出漏洞，又减少循环内 Warp shuffle 开销。
- **单次全芯片 `SyncAll` + Phase 2+3 融合（`Csrgeam2NnzPhase23FusedSimt`）**：每核 Warp 0 并行累加 `segSum64[0..coreId-1]` 得到全局起始偏移，随后在同一 VF 内写出 `csrRowPtrC`，末核写出 `nnzC` 与控制块状态（含溢出/非法 CSR 标志与缓存行一致性刷新）。
- **双模式超长行路径**：在 `PIPE_V` 结束后显式执行 `AscendC::PipeBarrier<PIPE_ALL>()` 与 128 字节缓存行刷新。单超长行全核协同 64 位 Merge Path 分块计数；多超长行核间轮询并发计数后统一重扫更新 `csrRowPtrC`。

##### 2. Compute 阶段：UB 三级双缓冲流水线与数学不变量快速路径

Compute 阶段已获得完整 `csrRowPtrC`，行间完全独立。Host 侧与核内按通用稀疏结构特征分派：

- **全空非退化矩阵（`nnzA == 0 && nnzB == 0`）**：发射 `csrgeam2_noop_kernel`，保持设备流上的事件与 profiling 语义一致。
- **单边为空（`empty_a` / `empty_b`）**：发射 `csrgeam2_single_side_compute_c64_kernel`，跳过归并，在 UB 内使用双缓冲 MTE2/MTE3 与 128-bit 向量流式完成列基址偏移和复数缩放。
- **常规多核主路径（`csrgeam2_compute_c64_tile_kernel`）**：
  - 使用静态 `alignas(32)` 208 KiB UB 池配合 `TPipe` 三级双缓冲流水（`MTE2 DataCopyPad 搬入 || PIPE_V UB-SIMT 归并计算 || MTE3 DataCopyPad 写出`），所有 `GlobalTensor` 均采用核内 **slice-relative** 寻址，tile 划分采用 `prevTileRows` 自适应首探（含 `<= 1` 恢复与防溢出二分中点）减少 `PIPE_S` 标量读。
  - **同结构流式快速路径**：当核内切片满足数学不变量 `2 * totalC == totalA + totalB`（且 `totalA, totalB > 0`）时，说明切片内每行 $A$ 与 $B$ 列结构完全一致，直接走双缓冲 128-bit 向量线性乘加。
  - **OneShot 单次搬运路径**：当单核切片可直接装入片上 UB（`<= 64` 行或平均行宽 `<= 32`）时，以 `depth=1` 单次 MTE2 搬入、单次 UB 归并、单次 MTE3 写出，省去多 tile 调度开销。
  - **UB 子 Warp 协作归并（`Csrgeam2UbGroupMergeRowC64`）**：
    - 强制采用奇数 UB 切片步长（`slice = ((totalLen + kStep - 1) >> kShift) | 1`）规避 DAV-3510 UB 8/16-way bank 冲突。
    - 采用无分支掩码选择 `Csrgeam2SelectOrAdd` 替代 3 路分支，降低 SIMT 分支发散。
    - 对 `GroupSize < 32`（`<8U>` / `<16U>`）及 `Csrgeam2UbTileMergeC64Simt` 宽行压实扫描，所有 32 个 lane 无条件一致参与 `asc_shfl_*`，确保奇数行和混合稀疏度下的严格 Warp 收敛。
    - `64 < numRows <= 128` 时分派至 1024 线程 1-VF `<8U>` 核函数（128 组 8-lane 子 Warp）；`32 < numRows <= 64` 时分派至 `<16U>` 核函数；tile 满足无交叠不变量 `tNnzC == tNnzA + tNnzB` 时分派至无 count/无 scan 专用 Disjoint 核函数；尾块 `<= 16` 行分派至 512 线程 `<32U>` 尾块核函数。
  - **长行溢出安全排空**：单核超宽行超过延迟槽位上限时，先排空在途 UB tile 并在前后以 `PipeBarrier<PIPE_ALL>()` 隔离，再调用 GM 长行回退核函数，杜绝 VF 本地 `__ubuf__` 与在途 `inQue` 重叠。
- **超长行与极小矩阵路径（`csrgeam2_compute_c64_kernel`）**：单条超长行采用全核协同两遍 Merge Path 写出，多条超长行采用核间轮询并发写出。

```mermaid
flowchart LR
    A["Host 参数/别名/容量校验"] --> B["aclsparseCcsrgeam2_bufferSizeExt (O(1) 常数查询)"]
    A --> C["aclsparseXcsrgeam2Nnz"]
    C --> C1["MTE2 双缓冲单边/双边 Nnz 或常规融合 Nnz -> 64位归约与单次 SyncAll -> Phase2+3 写出"]
    C1 --> C2{"存在超长行?"}
    C2 -- "否" --> D["aclsparseCcsrgeam2"]
    C2 -- "是" --> C3["单长行全核协同 / 多长行核间轮询 -> 重扫更新 rowPtrC"]
    C3 --> D
    D --> D1["空/单边空: noop 或 128-bit 向量流式缩放"]
    D --> D2["常规多核: 208 KiB UB 三级双缓冲流水 (同结构/OneShot/无交叠/重叠子Warp归并)"]
    D --> D3["超长行/小矩阵: 全核或核间协同 Merge-Path 写出"]
```

## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Ascend 950PR / 950DT（`arch35` / DAV-3510） | √ |

## 算子约束限制

- 仅支持常规非转置 CSR 矩阵（`ACL_SPARSE_MATRIX_TYPE_GENERAL`），不支持对称/三角/转置模式。
- 输入 CSR 必须合法：行指针单调递增且首尾与 `base` / `nnz + base` 匹配，行内列索引严格递增、无重复且落在 `[base, base + n)`。
- 输出缓冲区（`csrRowPtrC`、`csrColIndC`、`csrValC`）与输入数组、workspace、设备标量之间不允许非法地址重叠。
- `pBuffer` 需至少 4 字节对齐且容量不小于 `aclsparseCcsrgeam2_bufferSizeExt` 返回值。

# 可维可测分析

## 精度标准 / 性能标准 / 内存标准

| 验收标准 | 要求与实测结论（Ascend950PR_9579 / CANN 9.2.2 / ATK 26.9.24） | 标准来源 |
| --- | --- | --- |
| C++ UT/ST | `bash build.sh --ops=csrgeam2 --run --soc=ascend950` 共 **76/76 PASS**（14 项异常校验 + 12 项 Complex64 ABI/16 模式/4B 偏移 workspace/长行抵消/单多长行/单核超 64 长行防 UB 重叠与防丢行回归/奇数行混合稀疏 UB tile 回归/单边非法行指针 32 位回绕拒绝/DEVICE 标量别名与 4B 对齐校验 + 50 项 FP32 回归） | 任务书第 3.5 / 4 节 |
| 精度标准 | 结构（`nnzC`/`rowC`/`colC`）100% 精确一致；实部与虚部混合容差 `atol=rtol=2^-13` 通过率 `>= 99%` 且最大有限绝对误差 `<= max(1e-2, 32*ULP(g_low))`；特殊值 `NaN`/`±Inf` 掩码与符号位 100% 一致。实测 Fixed-200 **200/200 PASS**（有限 136/136，特殊值 64/64）、Random-800（`seed=2553583472`）**800/800 PASS**（有限 736/736，特殊值 64/64）；`check_reuse.py npu` 与跨流事件契约全部 PASS（当前环境无本地 CUDA GPU，GPU 端三方比对标注“未执行”） | 任务书第 3.2 节与 CANN 混合容差标准 |
| 性能标准 | 203 例官方性能套件经 `msprof` 采集全部关联 Kernel 并关闭 profiler 独立重测 Event（`warmup=10, repeat=50`），**203/203 PASS（0 失败）**，每例均满足 `GPU Kernel / NPU Kernel >= 0.30`；Nnz 倍率最小 `0.4107` / 中位数 `1.0817` / 最大 `58.6876`，Compute 倍率最小 `0.3141` / 中位数 `0.7016` / 最大 `84.1068`，Combined 倍率最小 `0.3754` / 中位数 `0.8664`；`bufferSizeExt` 单独统计中位数 `2.914 ~ 3.636 us` | 任务书第 3.3 节与官方冻结 GPU 标杆 CSV |
| 内存标准 | 通过 L2 Workspace 分支：最大验收规模及 13 种结构模式下显式查询最大 workspace `575,744 B`，计入句柄默认工作区 `4 MiB` 后合计 `4,770,048 B`（`4.55 MiB`）`<=` Ascend 950 `128 MiB` L2 容量（占比 `3.55%`）；显存 Ratio 分支因无本地 CUDA GPU 标注“未执行” | 任务书第 3.4 节 |

## 兼容性分析

- 新增 `aclsparseComplex64`、`aclsparseCcsrgeam2_bufferSizeExt` 与 `aclsparseCcsrgeam2` 均位于既有 `include/cann_ops_sparse.h` 与 `sparse/csrgeam2/arch35/` 下，不破坏任何已有公开符号 ABI。
- 共享接口 `aclsparseXcsrgeam2Nnz` 保持原有函数签名不变，全部 50 项既有 FP32 `aclsparseScsrgeam2` GTest 回归用例全部通过（0 outliers）。
- Python 适配层（`sparse/csrgeam2/torch_extension/ccsrgeam2_npu_adapter.py`）通过 `ctypes` 直接调用 `libops_sparse.so` 公共 C ABI，无侵入式修改框架内核。
