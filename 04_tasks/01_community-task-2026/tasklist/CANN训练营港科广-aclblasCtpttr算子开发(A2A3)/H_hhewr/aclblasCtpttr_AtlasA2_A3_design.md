#aclblasCtpttr 算子设计文档（Atlas A2/A3，arch22）

本文描述社区任务「aclblasCtpttr 算子开发（A2A3）」在 Atlas A2/A3（arch22 / dav-2201）上的设计方案：用 Ascend C 实现 complex64 压缩三角矩阵展开（packed → full）。本文处于设计阶段，凡未在目标实机采集的数据一律写“待实测/验收目标”，不引用未经本任务实测的性能数字或通过结论。

| 项目 | 内容 |
|---|---|
| 任务 | 社区任务「aclblasCtpttr 算子开发（A2A3）」 |
| 需求依据 | `CANN训练营港科广-aclblasCtpttr算子开发（A2A3）/aclblasCtpttr_AtlasA2_A3_task_doc.md`（下称任务书） |
| 设计基线 | ops-blas 仓库 HEAD `ea4af87`（只读参考，不修改该仓） |
| 目标架构 | arch22 / dav-2201；Atlas A2（如 `--soc=ascend910b3`）、Atlas A3（如 `--soc=ascend910_93`） |
| CANN 版本 | CANN 9.1.0 |
| 设计模板 | cann-competitions `04_tasks/01_community-task-2026/resources/design_template.md` |
| 结果状态 | 设计阶段；精度/性能结论均为“待实测/验收目标” |

# 需求背景（required）

## 需求来源

任务要求在昇腾 NPU（Atlas A2/A3）上，使用 Ascend C 并基于 ops-blas 仓开发 complex64 三角矩阵压缩格式展开算子 `aclblasCtpttr`，对标 cuBLAS `cublasCtpttr`，完成设计、开发、测试全流程。实现代码落在 `blas/tpttr/arch22/`，测试代码落在 `test/tpttr/ctpttr/arch22/`，并补充 `blas/tpttr/README.md` 章节。

## 背景介绍

### 算子功能与应用

压缩存储（packed format）按列主序、无间隙地只保存三角矩阵的一半，共 `P = n(n+1)/2` 个元素；常规存储则是带前导维 `lda` 的 `lda×n` 列主序矩阵。`aclblasCtpttr` 把两者衔接起来：只把 AP 的每个元素按下标映射搬回 A 的 `uplo` 三角，不做共轭、不做转置、不做任何数值运算，A 的另一三角与 lda padding 行保持调用前原值。该转换用于 packed 数据与完整矩阵存储之间的格式衔接。

复数类型 `aclblasComplex` 定义在 `include/cann_ops_blas_common.h`，实部、虚部各一个 float32、交织存储、共 8 字节。由于算子只改变存储位置，判定必须是 bit-exact：NaN（含 payload）、±Inf、±0 与次正规数的位模式必须随元素原样搬运。触发条件为 `handle` 非空且 `n>0`；`n=0` 是合法 no-op。

### 仓内现状与本任务边界

| 现状 | 事实来源 |
|---|---|
| 公开声明已存在 | `include/cann_ops_blas.h` 中 `aclblasStpttr` 之后、`aclblasStrttp` 之前已有 `aclblasCtpttr` 声明（当前约 566–567 行），本任务不新增/不修改公开声明 |
| arch35（950PR）已有复数实现 | `blas/tpttr/arch35/ctpttr_{host.cpp,kernel.cpp,kernel.h,tiling_data.h}`：按列连续段、`uint32_t` 双字复制、`DataCopyPad` 精确字节，launch 走 `aclrtGetFuncBySymbol`+`aclrtLaunchKernelWithHostArgs` |
| arch22 已有实数实现 | `blas/tpttr/arch22/stpttr_{host,kernel,kernel.h,tiling_data.h}`：列段搬运、单 `TBuf<TPosition::VECIN>`、`MTE2_MTE3`/`MTE3_MTE2` 事件配对、`<<<blocks, nullptr, stream>>>` + `aclrtGetLastError` |
| arch22 复数同族可参照 | `blas/trttp/arch22/strttp_*`（反向 full→packed）、`blas/tpmv/arch22/ctpmv_host.cpp`（arch22 复数参数校验与地址计算） |
| 测试现状 | `test/tpttr/ctpttr/arch35/` 已有 950 测试；`test/tpttr/ctpttr/CMakeLists.txt` 已注册 `ctpttr_test`；尚无 `arch22/` 目录 |
| README 现状 | `blas/tpttr/README.md` 已有 `aclblasCtpttr` 章节，但产品支持只列 Ascend 950PR/950DT，无 A2/A3 与 arch22 口径 |
| 构建门控 | `cmake/asc_devkit_version.cmake` 的 `TENSOR_API_OPS` 仅对 arch35 生效；arch22 只使用 Ascend C 基础 API，不受该门控影响 |

本任务边界：只新增 arch22（A2/A3）的复数列段搬运实现与对应测试、增补 README；不修改 arch35 实现与公开声明，不新增平行 API，不实现共轭/转置/补零/stride/broadcast，也不覆盖 950 产品线。

> 口径说明：950 版设计文档（同算子 950 提交）可作为章节结构参考，但其校验顺序（n→uplo→lda→n=0）、`INVALID_VALUE` 返回口径、n=0 与 lda 的关系以及其实测性能数字都不适用于本任务，本文不沿用。

# 需求分析（required）

## 需求描述

```cpp
// 仓内已存在的声明，本任务直接实现 arch22 版本
aclblasStatus_t aclblasCtpttr(
    aclblasHandle_t handle,
    aclblasFillMode_t uplo,
    int n,
    const aclblasComplex* AP,
    aclblasComplex* A, int lda);
```

| 参数 | 方向/属性 | 类型与布局 | 约束与异常行为 |
|---|---|---|---|
| handle | 输入 | `aclblasHandle_t`，携带 stream | nullptr 返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| uplo | 属性 | `aclblasFillMode_t`：`ACLBLAS_UPPER`(121)/`ACLBLAS_LOWER`(122) | 其他值返回 `ACLBLAS_STATUS_INVALID_ENUM` |
| n | 属性 | int，矩阵阶数 | `n<0` 返回 `ACLBLAS_STATUS_INVALID_VALUE`；`n=0` 合法 no-op |
| AP | 输入 | Device 连续 packed 向量，长度 `P=n(n+1)/2` 个 complex64 | `n>0` 时 nullptr 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| A | 输出（原地覆写） | Device `lda×n` 列主序，仅写 `uplo` 三角 | `n>0` 时 nullptr 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| lda | 属性 | int，A 的列间距（complex64 元素单位） | `lda<max(1,n)` 返回 `ACLBLAS_STATUS_INVALID_VALUE` |

## 需求拆解

| 编号 | 需求 | 设计落点 | 验证落点 |
|---|---|---|---|
| R1 | UPPER/LOWER 的 packed 下标映射 | 每列独立计算 packed 起点、起始行、列长；起点与偏移用 uint64 计算 | CSV 全量 + n=1/2/3/5 手工位模式用例 |
| R2 | 只写目标三角，另一三角与 lda padding 保持原值 | 列段只覆盖 `firstRow..firstRow+colLen-1`；`DataCopyPad` 精确字节 | 哨兵值逐位校验 + 保护区比较 |
| R3 | 纯搬运、复数位模式不变 | 每元素按 `uint32_t` 双字复制，不出现浮点运算 | 实部/虚部分别按位比较；NaN payload/Inf/±0 |
| R4 | 规定的校验顺序与返回码 | host 顺序：handle→uplo→n→n=0→lda→AP/A | 负向 CSV + 校验顺序 TEST_F |
| R5 | `n=0` quick return，不发射 kernel | host 在 lda/指针校验之前返回 SUCCESS | ED 用例 + 空缓冲保护 TEST_F |
| R6 | 多核切分、负载均衡 | column 为最小单元，`useCoreNum=min(AIV核数,n)`，round-robin 分配 | 功能全量 + 大尺寸/性能用例 |
| R7 | stream 异步、launch 可诊断、结果确定 | 绑定 `handle->stream`，`<<<>>>` 后取 `aclrtGetLastError` | 重复调用位一致 + 同步后检查 |
| R8 | 性能 ≤1.25×GPU kernel | 列段 DMA 搬运、32KB UB 单缓冲 | `msprof op` Task Duration（待实测） |

# 详细设计（required）

## 算子分析

### 数学公式

A 为列主序矩阵，`A(i,j)` 位于 `A[i + j×lda]`；AP 为长度 `P=n(n+1)/2` 的列主序 packed 向量。令 j 为列号（0≤j<n）：

```text
UPPER:
    packedStart(j)  = j×(j+1)/2
    firstRow(j)     = 0
    colLen(j)       = j+1
    packedIndex(i,j)= packedStart(j) + i              （0 ≤ i ≤ j）
LOWER:
    packedStart(j)  = j×(2n-j+1)/2 = j×n - j×(j-1)/2
    firstRow(j)     = j
    colLen(j)       = n-j
    packedIndex(i,j)= packedStart(j) + (i-j)          （j ≤ i < n）
展开方向：A[firstRow(j) + k + j×lda] = AP[packedStart(j) + k]，k=0..colLen(j)-1
其余位置（另一三角与 i≥n 的 padding 行）保持 A_in 原值，不补零。
```

对应元素偏移（uint32 word 寻址时需乘 2，见 kernel 设计）：

| n | uplo | packedStart(j) 序列 | colLen(j) 序列 | firstRow | P |
|---|---|---|---|---|---|
| 0 | 任意 | —（不发射 kernel） | — | — | 0 |
| 1 | UPPER/LOWER | 0 | 1 | 0 | 1 |
| 2 | UPPER | 0, 1 | 1, 2 | 0 | 3 |
| 2 | LOWER | 0, 1 | 2, 1 | j | 3 |
| 3 | UPPER | 0, 1, 3 | 1, 2, 3 | 0 | 6 |
| 3 | LOWER | 0, 3, 5 | 3, 2, 1 | j | 6 |
| 5 | UPPER | 0, 1, 3, 6, 10 | 1, 2, 3, 4, 5 | 0 | 15 |
| 5 | LOWER | 0, 5, 9, 12, 14 | 5, 4, 3, 2, 1 | j | 15 |

上表每列内容互不重叠、首尾相接覆盖 `[0,P)`，因此“AP 每个元素恰好写入 A 的一个位置、A 目标三角每个位置恰好被覆盖一次”可由构造直接验证。

### 支持数据类型

输入/输出均为 complex64（`aclblasComplex`：`float real; float imag;`），host 侧以 `static_assert(sizeof(aclblasComplex)==8U)` 固定 ABI。kernel 把 GM 指针重解释为 `__gm__ uint32_t*`，每个复数固定占 `WORDS_PER_COMPLEX=2` 个 uint32 字，只用数据搬运 API，不进入任何浮点指令。因此 NaN payload、±Inf、有符号零与次正规数均按 IEEE 754 位模式原样通过，精度判定为 bit-exact。

### 支持形状

`n`、`lda`、`uplo` 均为运行时参数。约束为 `n≥0`、`lda≥max(1,n)`，AP 至少包含 `n(n+1)/2` 个复数、A 至少容纳 `lda×n` 个复数；`n=0` 时不发射 kernel。本实现不解析任意 stride、batch 或 broadcast，AP 固定为连续 packed 存储、A 固定为 lda 描述的列主序带 padding 布局。host 不设 n 的硬上限；任务用例包覆盖到 n=8192（性能子集上界 8191，见 `gpu_baseline.csv`），更大规模由 Device 存储与资源决定。

### 访存与开销分析

本算子没有浮点运算，每个 packed 元素读 8 字节、写 8 字节，逻辑读写总量为 `16P = 8n(n+1)` 字节（不计未被读写的另一三角与 padding）。n=8192 时 `P=33,558,528`，合计 536,936,448 字节（512 MiB）。该数值是算法逻辑流量，不是实测 HBM 流量。

每列在 AP 与 A 中都是连续段，因此按列做 DMA 块搬运，避免逐元素 SIMT 寻址或从 packed 线性下标反解列号。列长在 UPPER 下随 j 递增、LOWER 下递减；单列最多 n 个复数（n=8192 时 64KB），按 32KB chunk 需 2 次搬运。n 较小时搬运总量小、kernel 发射与列循环开销占比更明显；n 较大时以数据搬运为主。总 chunk 数为 `Σ_j ceil(colLen(j)/4096)`，UPPER/LOWER 在 n=8192 下均为 12288 个 chunk（待实测验证该粒度对性能的影响）。

## 算子实现

### 实现方案

```mermaid
flowchart TD
    A[aclblasCtpttr 入口] --> B[handle→uplo→n 校验]
    B --> C{n == 0}
    C -->|是| D[返回 SUCCESS，不发射 kernel]
    C -->|否| E[lda 校验→AP/A 判空]
    E --> F[取 stream 与 AIV 核数，算 useCoreNum]
    F --> G[各核 round-robin 领取列 j]
    G --> H[按列算 packedStart/firstRow/colLen]
    H --> I[uint64 偏移 + 32KB chunk 循环]
    I --> J[GM→UB + MTE2_MTE3 事件]
    J --> K[UB→GM + MTE3_MTE2 事件]
    K --> L[列内下一 chunk / 下一列]
```

### host 侧设计

入口为 `blas/tpttr/arch22/ctpttr_host.cpp` 中的 `aclblasCtpttr`，按任务书 §2.5 固定校验顺序，不扫描 Device 元素，也不为校验把 AP/A 拷回 Host。

#### 1. 校验顺序与返回码

| 顺序 | 检查 | 失败返回 |
|---|---|---|
| 1 | `handle == nullptr` | `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| 2 | `uplo` 既非 `ACLBLAS_UPPER` 也非 `ACLBLAS_LOWER` | `ACLBLAS_STATUS_INVALID_ENUM` |
| 3 | `n < 0` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 4 | `n == 0` | 直接返回 `ACLBLAS_STATUS_SUCCESS`（quick return） |
| 5 | `lda < max(1,n)` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 6 | `AP == nullptr || A == nullptr` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 7 | `GetAivCoreCount() == 0`（n>0 的路径） | `ACLBLAS_STATUS_EXECUTION_FAILED` |
| 8 | launch 返回值非 `ACL_SUCCESS` | `ACLBLAS_STATUS_EXECUTION_FAILED`；否则 `ACLBLAS_STATUS_SUCCESS` |

顺序说明：uplo 先于 n、n 先于 lda；n=0 在 lda 校验和指针校验之前返回，因此 `n=0, lda=0, AP=nullptr, A=nullptr` 返回 SUCCESS，`n=0` 且 uplo 非法返回 INVALID_ENUM。这与仓内既有实现不同（arch35 `ctpttr_host.cpp` 与 arch22 实数 `stpttr_host.cpp` 都是先校验 lda 再判 n==0，对 `n=0, lda=0` 返回 INVALID_VALUE），差异按任务书 §2.5/§3.5 口径落地并在 README 记录。

返回码说明：`ACLBLAS_STATUS_INVALID_ENUM` 是 arch22 约定（arch22 `ctpmv_host.cpp` 对非法 uplo/trans/diag 同样返回 INVALID_ENUM），而 cuBLAS 对非法 uplo 返回 `CUBLAS_STATUS_INVALID_VALUE`，arch35 `aclblasStpttr`/`aclblasCtpttr` 现有实现也返回 INVALID_VALUE；本任务按任务书要求返回 INVALID_ENUM，属有意差异，须在 README 的约束章节记录。

#### 2. 分核策略

以 column 为最小切分单位：同一列只由一个核处理，避免多核写同一列的相邻片段。有效核数 `useCoreNum = min(GetAivCoreCount(), n)`（n>0 时至少为 1），实际发射块数等于 `useCoreNum`。kernel 用 `GetBlockIdx()` 与 `GetBlockNum()`（等于发射块数）做 round-robin：核 b 负责列 `j = b, b+B, b+2B, … < n`。

选择 round-robin 而非连续列区间的原因：UPPER 列长随 j 递增、LOWER 列长随 j 递减，连续区间会把长列集中到后几个核（UPPER）或前几个核（LOWER）；round-robin 让每个核同时领取长短列，列数与搬运量都更均衡。以 n=8、3 核为例（UPPER 列长 1…8）：

| 分配方式 | 核 0 | 核 1 | 核 2 | 最大/最小搬运量 |
|---|---|---|---|---|
| 连续列区间（3/3/2 列） | 列 0-2：1+2+3=6 | 列 3-5：4+5+6=15 | 列 6-7：7+8=15 | 2.5 |
| round-robin | 列 0,3,6：1+4+7=12 | 列 1,4,7：2+5+8=15 | 列 2,5：3+6=9 | 1.67 |

两种 uplo 的列长序列互为镜像，round-robin 的均衡性质对二者一致；n 很大时每核列数差不超过 1，列长差异的相对影响进一步减小。不宣称所有 n 下负载完全一致（很小 n 时列长仍不同），但此时不会发射超过列数的核。每列恰好由一个核处理、列内 chunk 串行，因此输出有效区间互不重叠，不需要核间屏障或原子操作。

#### 3. 数据分块与 UB 策略

```text
WORDS_PER_COMPLEX = 2            // 一个 complex64 = 2 个 uint32
CHUNK_WORDS       = 8192         // 32KB 暂存 = 4096 个 complex64
单核 UB 缓冲       = 1 × 32KB（TBuf<TPosition::VECIN>）
```

每列先算 `totalWords = 2×colLen`，再按 `chunkWords = min(totalWords-done, CHUNK_WORDS)` 串行搬完；`blockLen = chunkWords×4` 字节。`DataCopyExtParams{1, blockLen, 0, 0, 0}` 的 blockLen 就是精确有效字节数，`DataCopyPadExtParams<uint32_t>{false, 0, 0, 0}` 不依赖 UB 尾部填充，因此 UB 中未覆盖的尾部不会被写回 GM；列尾不足 32 字节（如 n=3 UPPER 的 24 字节列）也按实际字节搬运。选 32KB 而非更大缓冲的原因是：一个 chunk 覆盖 4096 个复数，n≤4096 的列单 chunk 完成、n=8192 的列两 chunk 完成，同时只占一个 VECIN buffer，无 double buffer、无额外临时空间；跨 MTE 的先后关系完全由事件配对保证，不依赖队列 EnQue/DeQue 推断。

每核只分配一个 `TBuf<TPosition::VECIN>` 串行复用；算子不申请 GM workspace，也不额外分配 Host→Device tiling 缓冲，tiling 作为直调参数按值传入。所有 `j×lda`、`firstRow`、`packedStart` 与 word 偏移都在 uint64 域计算，避免 n/lda 较大时 uint32 乘积回绕。

#### 4. tilingkey 规划与 tiling 结构

直调模式不注册数值 tiling key，也不做模板分发；kernel 仅按 `upper` 分支。`CtpttrTilingData` 定义于新增的 `blas/tpttr/arch22/ctpttr_tiling_data.h`：

| 字段 | 类型 | 含义 |
|---|---|---|
| n | uint32_t | 矩阵阶数 |
| lda | uint32_t | A 的前导维度（complex64 元素单位） |
| upper | uint32_t | UPPER 为 1，LOWER 为 0 |
| useCoreNum | uint32_t | host 动态确定的发射核数，`min(AIV核数,n)` |

#### 5. launch 方式

`ctpttr_host.cpp` 通过 handle 取 `handle->stream`（与 arch22 `stpttr_host.cpp` 一致）；`ctpttr_kernel_do` 的签名为 `aclError ctpttr_kernel_do(uint8_t* AP, uint8_t* A, const CtpttrTilingData& tiling, uint32_t numBlocks, void* stream)`：先 `(void)aclrtGetLastError(ACL_RT_THREAD_LEVEL)` 清历史错误，再 `ctpttr_aiv_kernel<<<numBlocks, nullptr, stream>>>(AP, A, tiling)`，最后返回 `aclrtGetLastError(ACL_RT_THREAD_LEVEL)`。host 把非 `ACL_SUCCESS` 的返回值映射为 `ACLBLAS_STATUS_EXECUTION_FAILED`，避免 launch 失败仍报 SUCCESS。该模式与 arch22 `stpttr_kernel.cpp` 相同，不使用 arch35 的 `aclrtGetFuncBySymbol`/`aclrtLaunchKernelWithHostArgs` 通路。

### kernel 侧设计

入口为新增 `blas/tpttr/arch22/ctpttr_kernel.cpp` 中的 AIV-only kernel：

```cpp
extern "C" __global__ __aicore__ void ctpttr_aiv_kernel(GM_ADDR ap, GM_ADDR a, CtpttrTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    CtpttrKernel op;
    op.Init(ap, a, tiling, &pipe);   // 绑定两个 __gm__ uint32_t 张量、分配 32KB TBuf
    op.Process();                    // FetchEventID(MTE2_MTE3 / MTE3_MTE2)，按列循环
}
```

对列 j 的统一计算（`upper` 为 1 或 0）：

```text
firstRow   = upper ? 0 : j
colLen     = upper ? j+1 : n-j
packedStart= upper ? j(j+1)/2 : j(2n-j+1)/2
srcBase    = 2 × packedStart                     // uint64，uint32 word
dstBase    = 2 × (j×lda + firstRow)              // uint64，uint32 word
totalWords = 2 × colLen
```

每个 chunk 的操作顺序固定为：`DataCopyPad(stage, apGM[srcBase+done], cp, loadParams)` → `SetFlag/WaitFlag<MTE2_MTE3>` → `DataCopyPad(aGM[dstBase+done], stage, cp)` → `SetFlag/WaitFlag<MTE3_MTE2>` → `done += chunkWords`。事件在所有 chunk（含最后一个尾块）上配对，保证 UB 复用时前一次搬入/搬出已完成；列内顺序执行，列间由不同核独立完成。

kernel 只读 AP、只写 A 的列段，不读 A 的旧值，也不对 AP 写入。`upper` 分支只影响两个公式的选择，不产生两份代码路径的语义差异。

### 输出与输入保护的正确性

- UPPER 列 j 写 A 的第 `0..j` 行，LOWER 列 j 写第 `j..n-1` 行；两者正好等于 `uplo` 选中的三角，且列内连续、列间由 lda 隔开，写入区间两两不重叠。
- 任意写入行号 `r` 满足 `firstRow ≤ r < firstRow+colLen ≤ n`，因此 `i≥n` 的 lda padding 行永远不在写区间内，不会被改写。
- 另一三角的列内行区间（UPPER 的 `r>j`、LOWER 的 `r<j`）同样不满足上述不等式，不会被写。
- 源读取范围为 AP 的 `[packedStart, packedStart+colLen)`，各列首尾相接覆盖 `[0,P)`，不会越界读。
- AP 仅作输入，kernel 中没有写 AP 的指令；测试回读 AP 有效元素及其尾部保护区（如 64 个保护元素）确认未改写。
- `n=0` 在 host 返回，不发射 kernel，因此不会出现空区间运算。
- AP/A 不重叠是调用方前置条件：host 不扫描地址区间，本接口不是原地操作，重叠时行为未定义，不能把重叠指针当作原地语义使用。

### 代码组织与依赖

| 文件/目录 | 类型 | 职责 |
|---|---|---|
| `include/cann_ops_blas.h` | 已存在，不修改 | 共用 `aclblasCtpttr` 声明 |
| `blas/tpttr/arch22/ctpttr_host.cpp` | 新增 | 参数校验、tiling 构造、stream 取用、launch 与错误映射 |
| `blas/tpttr/arch22/ctpttr_kernel.cpp` | 新增 | AIV kernel、列段/chunk 搬运、事件配对、`ctpttr_kernel_do` |
| `blas/tpttr/arch22/ctpttr_kernel.h`、`ctpttr_tiling_data.h` | 新增 | `ctpttr_kernel_do` 声明；`CtpttrTilingData` 与 host tiling 计算 |
| `test/tpttr/ctpttr/arch22/ctpttr_test.cpp` | 新增 | CSV 驱动 GTest + 负向/特殊值/保护 TEST_F |
| `test/tpttr/ctpttr/arch22/ctpttr_test.csv` | 新增 | 任务用例包 1200 条（1000 精度 + 200 性能）安装到仓内 |
| `test/tpttr/ctpttr/arch22/ctpttr_npu_wrapper.h` | 新增 | Device 内存分配/拷贝、调用与同步、尾保护 |
| `test/tpttr/ctpttr/arch22/ctpttr_golden.h` | 新增 | 独立 CPU golden：快照 A 旧值、按 uplo 只覆盖目标三角、实/虚位比较 |
| `test/tpttr/ctpttr/arch22/ctpttr_param.h` | 新增 | 任务包 11 列 CSV 的解析与枚举/填充词映射 |
| `test/tpttr/ctpttr/arch22/CMakeLists.txt` | 新增（按任务书 §2.2） | 测试目标注册；仓内 `test/tpttr/ctpttr/CMakeLists.txt` 已注册 `ctpttr_test` 且 `test.cmake` 会 GLOB 收集 arch 子目录源码，实际是否需此文件以实机编译为准 |
| `blas/tpttr/README.md` | 修改 | 增补 A2/A3 产品支持、参数/约束、INVALID_ENUM 差异、n=0 口径与精度/性能口径 |
| `cmake/`、`build.sh` | 不修改 | arch22 源码由 `blas/CMakeLists.txt` 的 GLOB 自动收集；构建入口 `bash build.sh --ops=tpttr --soc=ascend910b3`（A3 用对应 `--soc`） |

依赖：CANN ACL、Ascend C 基础 API（`kernel_operator.h`、`DataCopyPad`、`TPipe`/`TBuf`、`HardEvent`、`SetFlag/WaitFlag`）、平台查询 `GetAivCoreCount()`（`blas/common/helper/host_utils.h`）与 handle 内部 stream（`blas/common/helper/aclblas_handle_internal.h`）。不引入 tensor_api、不依赖 arch35 源码；arch22 与 arch35 的 `aclblasCtpttr` 实现按 SOC 二选一编译，不同时链接，符号签名一致。

# 支持硬件

| 芯片/产品 | 架构 | 本任务支持情况 |
|---|---|---|
| Atlas A2 训练系列产品（如 Atlas 800T A2，`ascend910b3`） | arch22 / dav-2201 | 支持；精度/功能与性能验证建议 910B3 |
| Atlas A2 推理系列产品（`ascend910b*`） | arch22 / dav-2201 | 支持（同一实现） |
| Atlas A3 训练/推理系列产品（`ascend910_93`） | arch22 / dav-2201 | 支持（同一实现） |
| Ascend 950PR/950DT | arch35 | 由已有 arch35 实现覆盖，不在本任务范围 |

# 算子约束限制

- 仅支持 complex64；AP 为连续 packed 向量（长度至少 `n(n+1)/2`），A 为列主序 `lda×n`（逻辑区域 n×n），不支持任意 stride、batch 或 broadcast。
- `n≥0`，`lda≥max(1,n)`；`n=0` 为合法 no-op，此时 `lda` 下界与 AP/A 指针均豁免校验，`n=0,lda=0,AP=nullptr,A=nullptr` 返回 SUCCESS 且不发射 kernel。
- 只写 `uplo` 三角；另一三角与 lda padding 行保持调用前原值，本算子不补零、不构造对称/埃尔米特矩阵。
- AP 与 A 不得重叠，这是调用方前置条件；host 不做地址区间检测，本接口不是原地操作，重叠行为未定义。
- 不做共轭、不做转置、不做数值运算；NaN payload、±Inf、±0、次正规数按位原样搬运。
- 确定性：纯数据搬运，相同输入重复执行结果逐位一致；列内 chunk 顺序固定，无原子操作或跨核归约。
- 非法 uplo 返回 `ACLBLAS_STATUS_INVALID_ENUM`（与 cuBLAS 的 INVALID_VALUE、arch35 现有实现的 INVALID_VALUE 不同，属有意差异）；空 handle 返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`；其余结构参数非法返回 `ACLBLAS_STATUS_INVALID_VALUE`。
- 接口异步：kernel 在 handle 绑定的 stream 上执行，调用方读回前须同步该 stream；算子不申请 workspace，不存在算子级内存专项。
- 多核以 column 为最小单元；`useCoreNum=min(AIV核数,n)`，超过列数的核不再发射。
- n 的可用上界由实际 Device 存储与资源决定；任务用例覆盖到 n=8192（性能子集 8191）。

# 特性交叉分析

| 特性交叉 | 处理与验证 |
|---|---|
| UPPER/LOWER × n=1/2/3/5 | 两种 uplo 的 packed 起点与列长不同，同一 AP 内容结果不同；用位模式手工用例分别核对 |
| uplo × lda=n / n+1 / n+8 / n+64 | 列段长度只由 colLen 决定，与 lda 无关；padding 行用哨兵值校验未被写 |
| n=0 × lda=0/1 × AP/A nullptr；非法 uplo × n=0/n=-1 | n=0 在 lda/指针校验前 quick return；uplo 非法时即使 n=0/n=-1 也返回 INVALID_ENUM；空 handle 优先于一切 |
| NaN payload/Inf/±0/次正规数 × 两种 uplo | kernel 只做 uint32 双字复制；按 IEEE 位模式逐位比较，不因“同为 NaN”放宽 |
| 多 chunk 长列 × 单 TBuf 复用 | 每 chunk 都做 MTE2_MTE3 与 MTE3_MTE2 配对；列尾精确字节数，UB 尾部不写回 |
| 输出初值不同 × 重复调用 | A 预置 VALUE_NORM_0/INDEX/RANDOM_EXTREME 等初值，重复调用后目标三角逐位一致、非目标区域不变 |
| A/AP 指针重叠 | 调用方错误场景只确认返回合法状态且上下文仍可用，不校验未定义输出，不宣称支持原地 |
| 小 n × 多核 | `useCoreNum≤n`，避免空核；n=1/2/3/5/8 与性能地板点用于观察发射开销 |
| 非对齐列尾 × 精确字节 | blockLen 按实际字节数下发，不按 32 字节向上取整，避免越界写 padding |

# 可维可测分析

## 精度标准/性能标准

| 验收标准 | 描述与判定方法 | 标准来源 |
|---|---|---|
| 精度 | 纯下标搬运，按 bit-exact：目标三角 `actual.real==golden.real` 且 `actual.imag==golden.imag`（IEEE 位模式），matched_ratio ≥ 1.0 且 max_abs_error == 0；不套用 mixed_tolerance 容差表 | 任务书 §3.2 |
| 特殊值 | NaN（含 payload）、±Inf、±0、次正规数按位一致；不把 +0/-0 视为等价 | 任务书 §3.2 |
| 输入/输出保护 | AP 有效元素与尾部保护区不变；A 的另一三角与 lda padding 行与调用前快照逐位一致，任一处被改写判 FAIL | 任务书 §2、§3.2、§3.5 |
| 性能 | `msprof op` 采集单算子 kernel Task Duration(us)；warmup 5 次不计入，取后续 10 个有效样本算术平均；单 case NPU 均值 ≤ GPU kernel 耗时 ÷ 0.8（即 ratio = gpu_ms/(npu_us/1000) ≥ 0.8，NPU ≤ 1.25×GPU） | 任务书 §3.3 |
| 交叉验证（非正式） | GTest 在 TC_PF 用例打印 `[PERF] case=<case_name> … avg_us=<数值>`：warmup 5 次后用 `aclrtEvent` 夹住连续 10 次下发取均值（含下发开销）；`verify_performance.py` 按同参数键与 `gpu_baseline.csv` 比对，`ratio≥0.8` 判 PASS | 任务书 §3.3、用例包 README |
| 内存 | 专项不涉及；不得填写虚构的 0 GB 结论，保护区检查归入功能测试 | 任务书 §3.4 |

结论状态：编译/1000 条精度/200 条性能/内存口径均**待实测**，本设计与文档不填任何虚构数值。

## 测试覆盖设计

### CSV 与用例构成

测试用例包位于 `CANN训练营港科广-aclblasCtpttr算子开发（A2A3）/test_cases/`，安装到 `test/tpttr/ctpttr/arch22/ctpttr_test.csv` 后由 GTest 加载。CSV 11 列为：

```text
case_name,description,uplo,n,ap_fill,a_fill,lda,expect_result,nullAP,nullA,random_seed
```

- `uplo` ∈ `UPPER`/`LOWER`；`expect_result` 写 `ACLBLAS_STATUS_SUCCESS`/`ACLBLAS_STATUS_INVALID_VALUE` 等全名；`nullAP`/`nullA` 为 1 表示传 nullptr 且不分配该缓冲；`random_seed` 为基种子。
- 规模：1200 条 = 1000 条精度（非 `TC_PF_` 前缀）+ 200 条性能（`TC_PF_` 前缀）。分类：`TC_L0` 4 条、`TC_PW` 972 条、`TC_ED` 24 条、`TC_PF` 200 条。
- 尺寸：n=0、n=1…64 连续、2 的幂邻域锚点（127/128/129、255/256/257、511/512/513、1023/1024/1025、2047/2048/2049、4095/4096/4097、8191/8192）与等距阶梯扫描混排，另含 n=-1 负向；lda 覆盖下界、下界+1/+8/+64、0、负值。
- 填充词表 8 个 token：`RANDOM_NORM_5`、`RANDOM_GAUSS_0_1`（任务书 §3.5 的均匀 [-5,5] 与 N(0,1) 两类主分布）、`RANDOM_NORM_1E3`、`RANDOM_NORM_1E4`、`RANDOM_GAUSS_1E3`、`VALUE_NORM_0`、`RANDOM_ALTER`、`RANDOM_EXTREME`。包内无 Inf/NaN token（用例包 README 已说明），特殊值由测试工程手工用例补足。
- 性能子集 200 条按 A 的物理占用（`lda×n×8`）与 AP 占用（`P×8`）的较大者分层（small ≤64KiB、medium ≤2MiB、large >2MiB），覆盖两种 uplo、剔除 n=0；`gpu_baseline.csv` 200 行（`id,uplo,n,ap_fill,a_fill,lda,gpu_ms`）与之一一对应，`gpu_ms` 为 GPU kernel-only 口径。

### golden 口径

`ctpttr_golden.h` 按任务书 §2.1 公式独立实现，不复用实数版 `stpttr_golden.h`，也不采用 arch35 的 `golden_cursor.h` 游标方式替代独立参考：

1. 先快照调用前 A 的完整值（含非目标三角与 padding 行）；
2. 按 uplo 只覆盖目标三角：UPPER 用 `AP[j(j+1)/2 + i]`、LOWER 用 `AP[i + j(2n-j-1)/2]`，逐列逐元素写入快照副本；
3. 实部、虚部分别按 uint32 位模式比较；非目标区域与哨兵值逐位比较；不得使用浮点容差，不得用普通减法判定。

### 负向与边界用例

| 用例 | 参数 | 期望返回 |
|---|---|---|
| 空 handle 优先 | handle=nullptr，uplo 非法，n=-1 | `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| 非法 uplo | uplo∈{120,123,INVALID}；含 n=-1/n=0 组合 | `ACLBLAS_STATUS_INVALID_ENUM` |
| 负阶数 | n=-1 | `ACLBLAS_STATUS_INVALID_VALUE` |
| n=0 quick return | n=0，lda=1，AP/A 有效或 nullptr | `ACLBLAS_STATUS_SUCCESS` |
| n=0 豁免 lda | n=0，lda=0，AP/A=nullptr（TEST_F 补，CSV 包未含） | `ACLBLAS_STATUS_SUCCESS` |
| lda 低于下界 | n=16，lda=15/8/0/-1 | `ACLBLAS_STATUS_INVALID_VALUE` |
| AP 或 A 为空 | n=16，nullAP=1 或 nullA=1 | `ACLBLAS_STATUS_INVALID_VALUE` |

CSV 的 `uplo` 列只取 `UPPER/LOWER`，非法枚举与 `n=0,lda=0` 由 `TEST_F` 补充（用例包 README 明确“开发者自加的 TEST_F 不在验收集内”）。

### GTest 工程与附加 TEST_F

沿用仓内 GTest/CSV 测试框架，`test/tpttr/ctpttr/arch22/ctpttr_test.cpp` 注册参数化用例并补充：

| TEST_F | 目的 |
|---|---|
| NullHandlePriority | 空 handle 优先于非法 uplo/n |
| ValidationOrder | 校验顺序：uplo 先于 n、n=0 先于 lda、lda 先于指针 |
| EmptyPreservesBuffers | n=0 时 AP/A 缓冲区逐字节不变、未发射 kernel |
| PayloadsAndPackedOffsets | NaN payload/±Inf/±0/次正规/极值位模式 × n=1/2/3/5/17 × 两种 uplo |
| OutputInitialValues | A 预置不同初值、重复调用后目标三角 bit-exact、非目标区保持 |
| MissingCsvColumnsRejected / ComparatorRejectsCorruption | 缺列/坏列/重复 case 名须报错；主动翻转目标/保护区域位后比较器必须判 FAIL |
| OverlapCallerError | A/AP 同指针时返回合法状态、不崩、后续正常用例可运行（不校验未定义输出） |
| PerfContract | TC_PF 用例打印 `[PERF]` 行并满足 warmup 5 + 10 次采样契约 |

### 精度与性能执行口径

```bash
# 精度（1000 条，默认排除 TC_PF；PASS/FAIL/MISSING 按 case_name 汇总）
python3 test_cases/verify_accuracy.py --repo <ops-blas> --soc ascend910b3
# 性能交叉验证（非正式判据）
python3 test_cases/verify_performance.py --repo <ops-blas> --soc ascend910b3
# 正式性能：msprof op 取 kernel Task Duration
msprof op --application="./build/test/tpttr/ctpttr/ctpttr_test --gtest_filter=*TC_PF*" --output=./prof_ctpttr
```

`verify_accuracy.py` 退出码 0=全 PASS 且无漏跑、1=有 FAIL/MISSING、3=CSV/编译/二进制/超时等环境问题；`verify_performance.py` 退出码 0=全 PASS 或全 NO_REF、1=有 FAIL（含 NO_PERF）、3=环境或 `[PERF]` 契约缺失。正式性能在 `--output` 目录的 `OPPROF_*/OpBasicInfo.csv` 中按 kernel 名统计 Task Duration(us)，warmup 5 次不计入、取后续 10 个有效样本均值。

## 兼容性分析

- 公开 ABI 不变：`aclblasCtpttr` 声明已在共用头文件，参数顺序与 cuBLAS `cublasCtpttr` 一一对应；本任务不新增/不修改声明，不引入私有平行 API。
- 符号共存：arch22 与 arch35 的实现文件都定义 `aclblasCtpttr`，但构建按 `SOC_ARCH_DIRS` 只编译当前架构目录，二者不会同时链接；arch35 实现与测试不受本任务影响。
- 行为差异（须记录/评审确认）：非法 uplo 在 arch22 返回 INVALID_ENUM（cuBLAS 与 arch35 为 INVALID_VALUE）；`n=0,lda=0` 在 arch22 返回 SUCCESS（arch35 `aclblasCtpttr` 与 arch22/arch35 实数 `aclblasStpttr` 先校验 lda 后判 n==0，返回 INVALID_VALUE）。两条均按任务书 §2.3/§2.5 落地，在 README 与测试中显式覆盖。
- 测试工程差异：任务包 CSV 为 11 列格式，与仓内 arch35 `ctpttr_test.csv` 列名不同，arch22 `ctpttr_param.h` 按任务包格式解析；CSV 由 `cmake/test.cmake` 从 arch22 子目录自动拷贝到可执行目录。
- 其他产品线/版本（arch20 等）未适配、未实测；是否适配需对应版本单独构建与回归，不能由本任务推断。

## 需求与证据追踪

| 需求 | 设计/代码证据 | 测试/结果证据（状态） |
|---|---|---|
| R1 下标映射 | 本文章节“数学公式”；`ctpttr_kernel.cpp` 列公式 | CSV 全量；n=1/2/3/5 手工位模式（待实测） |
| R2 三角与 padding 保护 | 列段行区间与精确 blockLen；`ctpttr_kernel.cpp` | 哨兵/保护区比较（待实测） |
| R3 bit-exact | `WORDS_PER_COMPLEX=2`、`uint32_t` 复制 | 实/虚位比较、payload 用例（待实测） |
| R4 校验顺序/返回码 | `ctpttr_host.cpp` 顺序表 | 负向 CSV + ValidationOrder（待实测） |
| R5 n=0 quick return | host 早返回、不发射 kernel | ED 用例 + EmptyPreservesBuffers（待实测） |
| R6 分核与均衡 | `useCoreNum=min(AIV,n)`、round-robin | 全量功能与性能用例（待实测） |
| R7 异步/launch/确定性 | `handle->stream`、`aclrtGetLastError`、事件配对 | 重复调用与同步检查（待实测） |
| R8 性能 | 32KB chunk 列段 DMA | `gpu_baseline.csv` + `verify_performance.py` + `msprof op`（待实测） |
| 依据材料 | 任务书 `aclblasCtpttr_AtlasA2_A3_task_doc.md`；`test_cases/README.md`、`ctpttr_test.csv`、`gpu_baseline.csv`、`gen_csv.py`、`verify_accuracy.py`、`verify_performance.py`；仓内参考 `blas/tpttr/arch22/stpttr_*`、`blas/tpttr/arch35/ctpttr_*`、`blas/trttp/arch22/strttp_*`、`blas/tpmv/arch22/ctpmv_host.cpp` | — |

# 风险与待确认事项

1. 测试 CMake 落点：任务书 §2.2 要求在 `test/tpttr/ctpttr/arch22/` 放 `CMakeLists.txt`，而仓内 `test/tpttr/ctpttr/CMakeLists.txt` 已注册 `ctpttr_test` 且 `cmake/test.cmake` 会 GLOB 收集 arch 目录源码/CSV；是否新增 arch22 级 CMakeLists 或复用父级，需在实机编译时确认，避免出现重复目标。
2. 跨产品线行为差异：`n=0,lda=0`（arch22 SUCCESS vs arch35 INVALID_VALUE）与非法 uplo（INVALID_ENUM vs INVALID_VALUE）是任务书要求的有意差异；arch35 `stpttr_host.cpp` 注释 #1016 表明其 lda 先于 n==0 的顺序是为保持两个 tpttr 接口一致而有意为之，是否需要在产品线层面统一或加注，建议评审时确认。
3. 平台与基线：AIV 核数、UB 容量、msprof 环境未在本设计环境获取；`gpu_baseline.csv` 由用例包提供（GPU kernel-only，A100 + cuBLAS 12.8）且未复采；`min(AIV核数,n)`、32KB chunk、round-robin 与正式判据均需在 910B3/A3 上实测确认。
4. 测试辅助依赖：arch22 测试工程可复用仓内 `test/common` 的 `device.h`/`blas_test.h`/`csv_loader.h` 等，但任务包 CSV 列为 11 列，需确认 `csv_loader.h` 的通用解析与本任务 `ctpttr_param.h` 的兼容边界。
