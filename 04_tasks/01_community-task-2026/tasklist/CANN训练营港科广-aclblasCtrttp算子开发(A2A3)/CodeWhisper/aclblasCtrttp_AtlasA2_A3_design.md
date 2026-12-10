# aclblasCtrttp 算子设计文档（Atlas A2/A3，arch22）

本文描述社区任务「aclblasCtrttp 算子开发（A2A3）」在 Atlas A2/A3（arch22 / dav-2201）上的设计方案：用 Ascend C 实现 complex64 三角矩阵压缩（full → packed）。本文处于设计阶段，凡未在目标实机采集的数据一律写“待实测/验收目标”，不引用未经本任务实测的性能数字或通过结论。

| 项目 | 内容 |
|---|---|
| 任务 | 社区任务「aclblasCtrttp 算子开发（A2A3）」 |
| 需求依据 | `CANN训练营港科广-aclblasCtrttp算子开发（A2A3）/aclblasCtrttp_AtlasA2_A3_task_doc.md`（下称任务书）与同级 `test_cases/` 用例包 |
| 设计基线 | ops-blas `ea4af87`（远端 `/data_work/cann_task/ops-blas`，只读参考，不修改该仓历史） |
| 目标架构 | arch22 / dav-2201；Atlas A2（如 `--soc=ascend910b3`）、Atlas A3（如 `--soc=ascend910_93`） |
| CANN 版本 | CANN 9.1.0 |
| 设计模板 | cann-competitions `04_tasks/01_community-task-2026/resources/design_template.md` |
| 结果状态 | 设计阶段；精度/性能结论均为“待实测/验收目标” |

# 需求背景（required）

## 需求来源

任务要求在昇腾 NPU（Atlas A2/A3）上，使用 Ascend C 并基于 ops-blas 仓开发 complex64 三角矩阵压缩算子 `aclblasCtrttp`，对标 cuBLAS `cublasCtrttp`，完成设计、开发、测试全流程。实现代码落在 `blas/trttp/arch22/`，测试代码落在 `test/trttp/ctrttp/arch22/`，并补充 `blas/trttp/README.md` 的 `aclblasCtrttp` 章节。

## 背景介绍

### 算子功能与应用

压缩存储（packed format）按列主序、无间隙地只保存三角矩阵的一半，共 `P = n(n+1)/2` 个元素；常规存储则是带前导维 `lda` 的 `lda×n` 列主序矩阵。`aclblasCtrttp` 把两者衔接起来：只把 A 的 `uplo` 三角按下标映射搬到 AP，不做共轭、不做转置、不做任何数值运算；A 为只读输入，其另一三角与 lda padding 行不被读取，也不被改写；AP 的 n(n+1)/2 个元素全部被写入。该转换用于完整矩阵与 packed 数据之间的格式衔接（LAPACK 格式转换例程）。

复数类型 `aclblasComplex` 定义在 `include/cann_ops_blas_common.h`（`float real; float imag;`），实部、虚部各一个 float32、交织存储、共 8 字节、4 字节自然对齐。由于算子只改变存储位置，判定必须是 bit-exact：NaN（含 payload）、±Inf、±0 与次正规数的位模式必须随元素原样搬运。触发条件为 `handle` 非空且 `n>0`；`n=0` 是合法 no-op。

### 仓内现状与本任务边界

| 现状 | 事实来源（基线 `ea4af87`） |
|---|---|
| 公开声明已存在 | `include/cann_ops_blas.h:602` 已有 `aclblasCtrttp`（位于 `aclblasStrttp` 之后，带接口注释块），参数序列与 cuBLAS `cublasCtrttp` 一致，本任务不新增/不修改公开声明 |
| arch35（950）已有复数实现 | `blas/trttp/arch35/ctrttp_{host.cpp,kernel.cpp,kernel.h,tiling_data.h}`：列连续段 DMA、`TQueBind<VECIN,VECOUT,4>` 4 槽流水、`DataCopyPad` 精确字节、host 侧按 UB 容量算 `tileElems`、launch 走 `<<<blocks, nullptr, stream>>>` + `aclrtGetLastError` |
| arch22 已有实数实现（同方向） | `blas/trttp/arch22/strttp_{host.cpp,kernel.cpp,kernel.h,tiling_data.h}`：列连续区间分核、单 `TBuf<TPosition::VECIN>`（28K float 上限）、`MTE2_MTE3`/`MTE3_MTE2` 事件配对、`<<<>>>` launch |
| arch22 复数实现缺失 | `blas/trttp/arch22/` 下只有 `strttp_*`，无 `ctrttp_*`；因此 `blas/trttp/README.md` 的 `aclblasCtrttp` 章节把 Atlas A2/A3 标为“不支持” |
| 反向算子已有 arch22 复数实现 | `blas/tpttr/arch22/ctpttr_*`（packed → full；工作树内由上一社区任务产出，基线 commit `ea4af87` 未包含）：列段搬运、`uint32_t` 双字复制、round-robin 分核、32KB 单缓冲；与本算子下标映射互为逆运算 |
| 测试现状 | `test/trttp/ctrttp/` 下已有共享 `ctrttp_golden.h`（LAPACK `ctrttp_` 参考 + 逐位比较）与 `ctrttp_param.h`（11 列 arch35 CSV 契约），`arch35/` 有 950 测试；`arch22/` 目录尚不存在 |
| 测试注册方式 | `test/trttp/ctrttp/CMakeLists.txt` 已注册 `ctrttp_test`；`cmake/test.cmake` 按 `SOC_ARCH_DIRS` 自动发现 arch 子目录的 `*_test.cpp` 与 CSV 并拷贝到可执行目录 |
| 构建入口 | `build.sh` 把 `ascend910b*`/`ascend910_93*` 映射到 `arch22`、`ascend950*` 映射到 `arch35`；`--ops=trttp` 作为家族名会展开为 `test/trttp/*/arch22` 存在的成员（本任务落地后为 `strttp,ctrttp`），`--ops=ctrttp` 可直接指向本算子测试目标 |
| 编译门控 | `cmake/asc_devkit_version.cmake` 的 `TENSOR_API_OPS` 只对 arch35 生效；arch22 只用 Ascend C 基础 API，不受该门控影响 |

本任务边界：只新增 arch22（A2/A3）复数压缩实现与对应 arch22 测试、增补 README；不修改 arch35 实现与公开声明，不新增平行 API，不实现共轭/转置/补零/stride/broadcast，也不覆盖 950 产品线。

> 口径说明 1：任务书 §2.2 把仓内参考描述为“arch35 已有单精度实数版 `aclblasStrttp`、`test/trttp/strttp/arch35/` 已有对应测试”。基线实际同时存在 **arch35 复数 `ctrttp_*`**（方向与本算子相同，`blas/trttp/arch35/`）与 **arch22 实数 `strttp_*`**（工程结构参考，`blas/trttp/arch22/`）。本设计以仓内实际为准：算法映射参考 arch35 `ctrttp`，arch22 工程结构与 API 约定参考 arch22 `strttp` 与 `ctpttr`。
>
> 口径说明 2：arch35 `ctrttp_host.cpp` 把“任务书 §2.5 顺序”写成 `handle → n → uplo → lda → n==0 → 指针`，并对非法 uplo 返回 `INVALID_VALUE`、对 `n=0,lda=0` 返回 `INVALID_VALUE`。这与本任务书 §2.3/§2.5 的 arch22 约定（`handle → uplo → n → n==0 → lda → 指针`，非法 uplo 返回 `INVALID_ENUM`，`n=0` 豁免 lda 与指针校验）不同；本文按任务书落地 arch22 行为，差异在 README 与测试中显式记录，不复用 arch35 的校验顺序。

# 需求分析（required）

## 需求描述

```cpp
// 仓内已存在的声明（include/cann_ops_blas.h:602），本任务直接实现 arch22 版本
aclblasStatus_t aclblasCtrttp(
    aclblasHandle_t handle,
    aclblasFillMode_t uplo,
    int n,
    const aclblasComplex* A, int lda,
    aclblasComplex* AP);
```

| 参数 | 方向/属性 | 类型与布局 | 约束与异常行为 |
|---|---|---|---|
| handle | 输入 | `aclblasHandle_t`，携带 stream | nullptr 返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| uplo | 属性 | `aclblasFillMode_t`：`ACLBLAS_UPPER`(121)/`ACLBLAS_LOWER`(122) | 其他值返回 `ACLBLAS_STATUS_INVALID_ENUM` |
| n | 属性 | int，矩阵阶数 | `n<0` 返回 `ACLBLAS_STATUS_INVALID_VALUE`；`n=0` 合法 no-op |
| A | 输入（只读） | Device `lda×n` 列主序，仅 `uplo` 三角被读取 | `n>0` 时 nullptr 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| lda | 属性 | int，A 的列间距（complex64 元素单位） | `n>0` 时 `lda<max(1,n)` 返回 `ACLBLAS_STATUS_INVALID_VALUE`；`n=0` 时豁免 |
| AP | 输出（独立输出） | Device 连续 packed 向量，长度 `P=n(n+1)/2` | `n>0` 时 nullptr 返回 `ACLBLAS_STATUS_INVALID_VALUE` |

## 需求拆解

| 编号 | 需求 | 设计落点 | 验证落点 |
|---|---|---|---|
| R1 | UPPER/LOWER 的 packed 下标映射 | 每列独立计算 packed 起点、起始行、列长；起点与偏移用 uint64 计算 | CSV 全量 + n=1/2/3/5 手工位模式用例 |
| R2 | 只读目标三角，另一三角与 lda padding 保持原值 | 列段只覆盖 `firstRow..firstRow+colLen-1`，且 `firstRow+colLen≤n`；`DataCopyPad` 精确字节 | 另一三角/ padding 行预置 NaN/Inf 哨兵，AP 仍逐位正确；A 快照逐位不变 |
| R3 | 纯搬运、复数位模式不变 | 每元素按 `uint32_t` 双字复制，不出现浮点运算 | 实部/虚部分别按位比较；NaN payload/Inf/±0/次正规 |
| R4 | 规定的校验顺序与返回码 | host 顺序：handle→uplo→n→n=0→lda→A/AP | 负向 CSV + ValidationOrder TEST_F |
| R5 | `n=0` quick return，不发射 kernel | host 在 lda/指针校验之前返回 SUCCESS | ED 用例（含 n=0/lda=0）+ EmptyNoOp TEST_F |
| R6 | 多核切分、负载均衡 | column 为最小单元，`useCoreNum=min(AIV核数,n)`，round-robin 分配 | 功能全量 + 大尺寸/性能用例 |
| R7 | stream 异步、launch 可诊断、结果确定 | 绑定 `handle->stream`，`<<<>>>` 后取 `aclrtGetLastError` | 重复调用位一致 + 同步后检查 |
| R8 | 性能 ≤1.25×GPU kernel | 列段 DMA、64KB×2 双缓冲流水（MTE2/MTE3 重叠） | `msprof op` Task Duration（待实测） |

# 详细设计（required）

## 算子分析

### 数学公式

A 为列主序矩阵，`A(i,j)` 位于 `A[i + j×lda]`；AP 为长度 `P=n(n+1)/2` 的列主序 packed 向量。令 j 为列号（0≤j<n）：

```text
UPPER:
    packedStart(j)  = j×(j+1)/2
    firstRow(j)     = 0
    colLen(j)       = j+1
    搬运：AP[packedStart(j) + k] = A[firstRow(j) + k + j×lda]，k=0..j
LOWER:
    packedStart(j)  = j×(2n-j+1)/2 = j×n - j×(j-1)/2
    firstRow(j)     = j
    colLen(j)       = n-j
    搬运：AP[packedStart(j) + k] = A[j + k + j×lda]，k=0..n-j-1
```

与任务书 §2.1 的公式等价：UPPER 下 `packedStart(j)+i = j(j+1)/2+i`；LOWER 下 `packedStart(j)+(i-j) = i + j(2n-j-1)/2`。源与目的在列内都是连续段，因此“一列 = 一次（或少数几次）DMA 块搬运”，无需逐元素 SIMT 寻址。

对应元素偏移：

| n | uplo | packedStart(j) 序列 | colLen(j) 序列 | firstRow | P |
|---|---|---|---|---|---|
| 0 | 任意 | —（不发射 kernel） | — | — | 0 |
| 1 | UPPER/LOWER | 0 | 1 | 0 | 1 |
| 2 | UPPER | 0, 1 | 1, 2 | 0 | 3 |
| 2 | LOWER | 0, 2 | 2, 1 | j | 3 |
| 3 | UPPER | 0, 1, 3 | 1, 2, 3 | 0 | 6 |
| 3 | LOWER | 0, 3, 5 | 3, 2, 1 | j | 6 |
| 5 | UPPER | 0, 1, 3, 6, 10 | 1, 2, 3, 4, 5 | 0 | 15 |
| 5 | LOWER | 0, 5, 9, 12, 14 | 5, 4, 3, 2, 1 | j | 15 |

各列目的区间首尾相接覆盖 `[0,P)` 且互不重叠（`packedStart(j)+colLen(j)=packedStart(j+1)`），因此“AP 每个元素恰好写入一次”由构造直接成立；源区间为 `[j×lda+firstRow, j×lda+firstRow+colLen)`，其行号范围恰好是 `uplo` 三角（UPPER `0..j`、LOWER `j..n-1`），不会触及另一三角，也不会触及 `i≥n` 的 padding 行。

### 支持数据类型

输入/输出均为 complex64（`aclblasComplex`），host 侧以 `static_assert(sizeof(aclblasComplex)==8U)` 固定 ABI。kernel 把 GM 指针重解释为 `__gm__ uint32_t*`，每个复数固定占 `WORDS_PER_COMPLEX=2` 个 uint32 字，只用数据搬运 API，不进入任何浮点指令。因此 NaN payload、±Inf、有符号零与次正规数均按 IEEE 754 位模式原样通过，精度判定为 bit-exact。

### 支持形状

`n`、`lda`、`uplo` 均为运行时参数。约束为 `n≥0`、`n>0` 时 `lda≥max(1,n)`，AP 至少包含 `P` 个复数、A 至少容纳 `lda×n` 个复数；`n=0` 时不发射 kernel。本实现不解析任意 stride、batch 或 broadcast，AP 固定为连续 packed 存储、A 固定为 lda 描述的列主序带 padding 布局。host 不设 n 的硬上限；任务用例覆盖到 n=8192（性能子集最大 8191，见 `gpu_baseline.csv`），更大规模由 Device 存储与资源决定。

### 访存与开销分析

本算子没有浮点运算，每个 packed 元素读 8 字节、写 8 字节，逻辑读写总量为 `16P = 8n(n+1)` 字节（不计未被读取的另一三角与 padding）。n=8192 时 `P=33,558,528`，合计 536,936,448 字节（约 512 MiB）；n=8191 时 536,805,376 字节。该数值是算法逻辑流量，不是实测 HBM 流量。

列内源、目的都是连续段；以 64KB（8192 个 complex64）为单次搬运上限时，`colLen(j)≤n≤8192`，故 **每列恰好一次 DMA 搬运**，一次调用的 burst 总数为 n（n=8192 时 8192 次，按 `GetAivCoreCount()` 实测核数均摊到各核）。相比逐元素搬运，DMA 描述符开销被摊薄到 8B～64KB 的可变 burst 上；n 较小时搬运总量小、kernel 发射开销占比更明显。

GPU 基准口径下的性能预算（`test_cases/gpu_baseline.csv`，A100-SXM4-80GB / cuBLAS 12.8，kernel-only，warmup 5 + 10 个有效样本均值；本设计未复采）：

| n | uplo | gpu_ms | 判据上限（NPU ≤ gpu_ms/0.8） | 说明 |
|---|---|---|---|---|
| 1 | UPPER | 0.0042401 | 0.00530 ms（5.30 us） | 发射开销主导 |
| 1 | LOWER | 0.0036351 | 0.00454 ms（4.54 us） | 发射开销主导 |
| 8 | UPPER | 0.0037025 | 0.00463 ms（4.63 us） | 发射开销主导 |
| 8191 | UPPER | 0.5602406 | 0.70030 ms | 带宽主导（512 MiB 级） |
| 8191 | LOWER | 0.5162179 | 0.64527 ms | 带宽主导 |

由上表可见两个相反的压力点：大尺寸要求 MTE2（读 A）与 MTE3（写 AP）重叠，否则有效带宽减半；小尺寸要求单次 launch 尽量轻（无 workspace、无额外 kernel、tiling 仅 16B）。这两点分别由“64KB×2 双缓冲队列”和“直调单 kernel + 值传递 tiling”应对，实测前不宣称达标。

## 算子实现

### 实现方案

```mermaid
flowchart TD
    A[aclblasCtrttp 入口] --> B[handle→uplo→n 校验]
    B --> C{n == 0}
    C -->|是| D[返回 SUCCESS，不发射 kernel]
    C -->|否| E[lda 校验→A/AP 判空]
    E --> F[取 stream 与 AIV 核数，算 useCoreNum]
    F --> G[各核 round-robin 领取列 j]
    G --> H[按列算 packedStart/firstRow/colLen]
    H --> I[uint64 偏移 + 64KB tile 循环]
    I --> J[GM→UB：AllocTensor + DataCopyPad + EnQue]
    J --> K[UB→GM：DeQue + DataCopyPad + FreeTensor]
    K --> L[列内下一 tile / 下一列]
```

### host 侧设计

入口为 `blas/trttp/arch22/ctrttp_host.cpp` 中的 `aclblasCtrttp`，按任务书 §2.5 固定校验顺序，不扫描 Device 元素，也不为校验把 A/AP 拷回 Host。

#### 1. 校验顺序与返回码

| 顺序 | 检查 | 失败返回 |
|---|---|---|
| 1 | `handle == nullptr` | `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| 2 | `uplo` 既非 `ACLBLAS_UPPER` 也非 `ACLBLAS_LOWER` | `ACLBLAS_STATUS_INVALID_ENUM` |
| 3 | `n < 0` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 4 | `n == 0` | 直接返回 `ACLBLAS_STATUS_SUCCESS`（quick return） |
| 5 | `lda < max(1,n)` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 6 | `A == nullptr || AP == nullptr` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 7 | `GetAivCoreCount() == 0`（n>0 的路径） | `ACLBLAS_STATUS_EXECUTION_FAILED` |
| 8 | launch 返回值非 `ACL_SUCCESS` | `ACLBLAS_STATUS_EXECUTION_FAILED`；否则 `ACLBLAS_STATUS_SUCCESS` |

顺序说明：uplo 先于 n、n 先于 lda；`n=0` 在 lda 校验和指针校验之前返回，因此 `n=0, lda=0, A=nullptr, AP=nullptr` 返回 SUCCESS，`n=0` 且 uplo 非法返回 INVALID_ENUM。该顺序与仓内既有实现均不同（arch35 `ctrttp_host.cpp`：n→uplo→lda→n==0→指针，非法 uplo 返回 INVALID_VALUE；arch22 实数 `strttp_host.cpp`：n→uplo→n==0→指针→lda），差异按任务书 §2.5 落地并在 README 记录、在 ValidationOrder TEST_F 中固定。

返回码说明：`ACLBLAS_STATUS_INVALID_ENUM` 是 arch22 约定（arch22 `ctpmv_host.cpp`、`ctpttr_host.cpp` 对非法枚举同样返回 INVALID_ENUM），而 cuBLAS 对非法 uplo 返回 `CUBLAS_STATUS_INVALID_VALUE`，arch35 `aclblasCtrttp` 现有实现也返回 INVALID_VALUE；本任务按任务书要求返回 INVALID_ENUM，属有意差异。

#### 2. 分核策略

以 column 为最小切分单位：同一列只由一个核处理，避免多核写同一列的相邻片段。有效核数 `useCoreNum = min(GetAivCoreCount(), n)`（n>0 时至少为 1），实际发射块数等于 `useCoreNum`。kernel 用 `GetBlockIdx()` 与 `GetBlockNum()`（等于发射块数）做 round-robin：核 b 负责列 `j = b, b+B, b+2B, … < n`。

选择 round-robin 而非连续列区间的原因：UPPER 列长随 j 递增、LOWER 列长随 j 递减，连续区间会把长列集中到后几个核（UPPER）或前几个核（LOWER）；round-robin 让每个核同时领取长短列，列数与搬运量都更均衡。以 n=8、3 核为例（UPPER 列长 1…8）：

| 分配方式 | 核 0 | 核 1 | 核 2 | 最大/最小搬运量 |
|---|---|---|---|---|
| 连续列区间（3/3/2 列） | 列 0-2：1+2+3=6 | 列 3-5：4+5+6=15 | 列 6-7：7+8=15 | 2.5 |
| round-robin | 列 0,3,6：1+4+7=12 | 列 1,4,7：2+5+8=15 | 列 2,5：3+6=9 | 1.67 |

两种 uplo 的列长序列互为镜像，round-robin 的均衡性质对二者一致；n 很大时每核列数差不超过 1，列长差异的相对影响进一步减小。不宣称所有 n 下负载完全一致（很小 n 时列长仍不同），但此时不会发射超过列数的核。每列恰好由一个核处理、列内 tile 串行，因此输出有效区间互不重叠，不需要核间屏障或原子操作。

#### 3. 数据分块与 UB 策略

```text
WORDS_PER_COMPLEX = 2            // 一个 complex64 = 2 个 uint32
TILE_COMPLEX      = 8192         // 64KB/槽 = 8192 个 complex64 = 16384 个 uint32
QUEUE_DEPTH       = 2            // 双缓冲：MTE2 与 MTE3 可重叠
UB 占用            = 2 × 64KB = 128KB（arch22 单核 UB 192KB，static_assert 约束）
```

每列先算 `colLen`，再按 `tileComplex = min(colLen-done, TILE_COMPLEX)` 循环；`blockBytes = tileComplex×8`。`DataCopyExtParams{1, blockBytes, 0, 0, 0}` 的 blockLen 就是精确有效字节数；UB 侧用 `DataCopyPadExtParams<uint32_t>{true, 0, rightPadWords, 0}`，其中 `rightPadWords = (8 - (tileWords % 8)) % 8`，即把一次 burst 的 UB 写入补齐到 32B 边界，避免非对齐列尾在 UB 中留下半拍。写回 GM 时仍按 `blockBytes` 下发，UB 尾部补齐部分不会写入 AP，因此列尾不足 32 字节（如 n=3 UPPER 的 24 字节列）也按实际字节搬运。

选 64KB/槽而非 32KB 的原因：`colLen≤n≤8192`，64KB 槽让 n≤8192 的任意列都只需一次 burst，减少 DMA 描述符与同步次数；两槽合计 128KB，仍在 192KB UB 内，其余留给框架与事件。跨 MTE 的先后关系由 `TQueBind` 的 EnQue/DeQue 完成，第 k 个 tile 的 MTE3 写回与第 k+1 个 tile 的 MTE2 读入可重叠；这是大尺寸带宽达标的前提（见“访存与开销分析”）。同族的 arch22 `aclblasCtpttr` 设计采用 32KB 单缓冲 + 显式事件；两者 DMA 特性相同，若 Ctrttp 实测证明双缓冲收益不足，可回退为单缓冲以与 Ctpttr 保持一致，该取舍列入风险 3。

每核只分配这一个双槽队列，串行复用；算子不申请 GM workspace，也不额外分配 Host→Device tiling 缓冲，tiling 作为直调参数按值传入。所有 `j×lda`、`firstRow`、`packedStart` 与 word 偏移都在 uint64 域计算，避免 n/lda 较大时 uint32 乘积回绕（以 n=8192、lda=8256 为例，最大元素偏移 67,633,087、word 偏移 135,266,174，仍在 2^32 内，但按 uint64 计算不给未来尺寸留隐患）。

#### 4. tilingkey 规划与 tiling 结构

直调模式不注册数值 tiling key，也不做模板分发；kernel 仅按 `upper` 分支。`CtrttpTilingData` 定义于新增的 `blas/trttp/arch22/ctrttp_tiling_data.h`：

| 字段 | 类型 | 含义 |
|---|---|---|
| n | uint32_t | 矩阵阶数 |
| lda | uint32_t | A 的前导维度（complex64 元素单位） |
| uplo | uint32_t | UPPER 为 1，LOWER 为 0 |
| useCoreNum | uint32_t | host 动态确定的发射核数，`min(AIV核数,n)` |

共 4×uint32 = 16 字节，无 TilingKey 结构、无 workspace 指针、无 GM tiling 描述符，保持小尺寸下的下发开销最小。

#### 5. launch 方式

`ctrttp_host.cpp` 通过 handle 取 `handle->stream`（与 arch22 `strttp_host.cpp`/`ctpttr_host.cpp` 一致）；`ctrttp_kernel_do` 的签名为 `aclError ctrttp_kernel_do(uint8_t* A, uint8_t* AP, const CtrttpTilingData& tiling, uint32_t numBlocks, void* stream)`：先 `(void)aclrtGetLastError(ACL_RT_THREAD_LEVEL)` 清历史错误，再 `ctrttp_kernel_impl<<<numBlocks, nullptr, stream>>>(A, AP, tiling)`，最后返回 `aclrtGetLastError(ACL_RT_THREAD_LEVEL)`。host 把非 `ACL_SUCCESS` 的返回值映射为 `ACLBLAS_STATUS_EXECUTION_FAILED`，避免 launch 失败仍报 SUCCESS。该模式与 arch22 `strttp_kernel.cpp` 相同，不使用 arch35 的 `aclrtGetFuncBySymbol`/`aclrtLaunchKernelWithHostArgs` 通路。

### kernel 侧设计

入口为新增 `blas/trttp/arch22/ctrttp_kernel.cpp` 中的 AIV-only kernel：

```cpp
extern "C" __global__ __aicore__ void ctrttp_kernel_impl(GM_ADDR a, GM_ADDR ap, CtrttpTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    CtrttpKernel op;
    op.Init(a, ap, tiling, &pipe);   // 绑定两个 __gm__ uint32_t 张量、分配 2×64KB TQueBind
    op.Process();                    // 按列 round-robin，列内 tile 流水
}
```

对列 j 的统一计算（`upper` 为 1 或 0）：

```text
firstRow   = upper ? 0 : j
colLen     = upper ? j+1 : n-j
packedStart= upper ? j(j+1)/2 : j(2n-j+1)/2
srcBase    = 2 × (j×lda + firstRow)     // uint64，uint32 word
dstBase    = 2 × packedStart            // uint64，uint32 word
totalWords = 2 × colLen
```

每个 tile 的操作顺序固定为：

```text
LocalTensor<uint32_t> in  = q.AllocTensor<uint32_t>();
DataCopyPad(in, aGm[srcBase + done], copyIn, padIn);   // MTE2，blockBytes 精确
q.EnQue<uint32_t>(in);
LocalTensor<uint32_t> out = q.DeQue<uint32_t>();       // 等待该槽 MTE2 完成
DataCopyPad(apGm[dstBase + done], out, copyOut);       // MTE3，blockBytes 精确
q.FreeTensor(out);                                     // 归还槽位，供后续 tile 复用
done += tileWords;
```

`TQueBind<VECIN,VECOUT,2>` 在 EnQue/DeQue/FreeTensor 处完成 MTE2↔MTE3 的同步：同一槽位在 MTE3 完成前不会被下一次 MTE2 覆盖，而另一个槽位可立刻开始下一次读入，从而形成“读完即写、写不阻塞下一次读”的双缓冲流水。`upper` 分支只影响公式选择，不产生两份代码路径的语义差异。

### 输出与输入保护的正确性

- UPPER 列 j 写 AP 的 `[j(j+1)/2, (j+1)(j+2)/2)`，LOWER 列 j 写 `[j(2n-j+1)/2, (j+1)(2n-j)/2)`；列间首尾相接，覆盖 `[0,P)` 且互不重叠，因此 AP 每个元素恰好写一次。
- 源行号满足 `firstRow ≤ r < firstRow+colLen ≤ n`：UPPER `r≤j`、LOWER `r≥j`，正好是 `uplo` 三角；`r<n` 保证 `i≥n` 的 lda padding 行永不被读。
- 源区间终点 `(j+1)×lda` 以内、且 `firstRow+colLen≤n≤lda`，因此不会越界读 A；AP 目的区间 `[0,P)` 不会越界写。
- A 仅作输入，kernel 中没有写 `aGm` 的指令；测试对 A 的完整物理区域（含另一三角与 padding 行）做调用前后逐位比较。
- AP 压缩长度之后的 64 个保护元素由测试预置哨兵，越界写即判 FAIL；AP 的 P 个元素预置哨兵，调用后不得残留哨兵（由逐位 golden 比较覆盖）。
- `n=0` 在 host 返回，不发射 kernel，因此不会出现空区间运算。
- A/AP 不重叠是调用方前置条件：host 不扫描地址区间，本接口不是原地操作，重叠时行为未定义，不能把重叠指针当作原地语义使用。

### 代码组织与依赖

| 文件/目录 | 类型 | 职责 |
|---|---|---|
| `include/cann_ops_blas.h` | 已存在，不修改 | 共用 `aclblasCtrttp` 声明（:602） |
| `blas/trttp/arch22/ctrttp_host.cpp` | 新增 | 参数校验、tiling 构造、stream 取用、launch 与错误映射 |
| `blas/trttp/arch22/ctrttp_kernel.cpp` | 新增 | AIV kernel、列段/tile 流水、`ctrttp_kernel_do` |
| `blas/trttp/arch22/ctrttp_kernel.h`、`ctrttp_tiling_data.h` | 新增 | `ctrttp_kernel_do` 声明；`CtrttpTilingData` |
| `test/trttp/ctrttp/arch22/ctrttp_test.cpp` | 新增 | CSV 驱动 GTest + 负向/特殊值/只读 A/保护 TEST_F |
| `test/trttp/ctrttp/arch22/ctrttp_test.csv` | 新增 | 任务用例包 1200 条（1000 精度 + 200 性能）安装到仓内 |
| `test/trttp/ctrttp/arch22/ctrttp_npu_wrapper.h` | 新增 | Device 内存分配/拷贝、调用与同步、A 回读、尾保护 |
| `test/trttp/ctrttp/arch22/ctrttp_param.h` | 新增 | 任务包 10 列 CSV 的解析与枚举/填充词映射（列契约与 arch35 共享版不同，见“兼容性分析”） |
| `test/trttp/ctrttp/arch22/CMakeLists.txt` | 新增（按任务书 §2.2） | 仅作 arch22 测试落点声明；目标由父级 `ops_blas_add_gtest_tests` 注册，避免重复目标 |
| `test/trttp/ctrttp/ctrttp_golden.h` | 复用，不修改 | LAPACK `ctrttp_` CPU golden 与 `CtrttpVerifyBitExact` 逐位比较 |
| `test/trttp/ctrttp/CMakeLists.txt`、`cmake/test.cmake` | 不修改 | 已注册 `ctrttp_test`，按 SOC 自动发现 arch22 测试源与 CSV |
| `blas/trttp/README.md` | 修改 | 增补 A2/A3 产品支持、参数/约束、INVALID_ENUM 与 n=0 口径、精度/性能口径 |
| `build.sh`、`cmake/` | 不修改 | arch22 源码由 `blas/CMakeLists.txt` 的 GLOB 自动收集；入口 `bash build.sh --ops=ctrttp --soc=ascend910b3`（或家族入口 `--ops=trttp`） |

依赖：CANN ACL、Ascend C 基础 API（`kernel_operator.h`、`DataCopyPad`、`TPipe`、`TQueBind`、`TBuf`）、平台查询 `GetAivCoreCount()`（`blas/common/helper/host_utils.h`）与 handle 内部 stream（`blas/common/helper/aclblas_handle_internal.h`）。不引入 tensor_api、不依赖 arch35 源码；arch22 与 arch35 的 `aclblasCtrttp` 按 SOC 二选一编译，不同时链接，符号签名一致。

# 支持硬件

| 芯片/产品 | 架构 | 本任务支持情况 |
|---|---|---|
| Atlas A2 训练系列产品（如 Atlas 800T A2，`ascend910b3`） | arch22 / dav-2201 | 支持；精度/功能与性能验证建议 910B3 |
| Atlas A2 推理系列产品（`ascend910b*`） | arch22 / dav-2201 | 支持（同一实现） |
| Atlas A3 训练/推理系列产品（`ascend910_93`） | arch22 / dav-2201 | 支持（同一实现） |
| Ascend 950PR/950DT | arch35 | 由已有 arch35 实现覆盖，不在本任务范围 |

# 算子约束限制

- 仅支持 complex64；AP 为连续 packed 向量（长度至少 `n(n+1)/2`），A 为列主序 `lda×n`（逻辑区域 n×n），不支持任意 stride、batch 或 broadcast。
- `n≥0`；`n>0` 时 `lda≥max(1,n)`；`n=0` 为合法 no-op，此时 `lda` 下界与 A/AP 指针均豁免校验，`n=0,lda=0,A=nullptr,AP=nullptr` 返回 SUCCESS 且不发射 kernel。
- 只读 `uplo` 三角；A 的另一三角与 lda padding 行允许为任意值（含未初始化、NaN/Inf），实现不得读取，也不得改写。
- AP 的 n(n+1)/2 个元素必须全部写入，不得留空洞；本算子不做共轭、不做转置、不做数值运算。
- AP 与 A 不得重叠，这是调用方前置条件；host 不做地址区间检测，本接口不是原地操作，重叠行为未定义。
- 不做共轭、不做转置、不做数值运算；NaN payload、±Inf、±0、次正规数按位原样搬运。
- 确定性：纯数据搬运，相同输入重复执行结果逐位一致；列内 tile 顺序固定，无原子操作或跨核归约。
- 非法 uplo 返回 `ACLBLAS_STATUS_INVALID_ENUM`（与 cuBLAS 的 INVALID_VALUE、arch35 现有实现的 INVALID_VALUE 不同，属有意差异）；空 handle 返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`；其余结构参数非法返回 `ACLBLAS_STATUS_INVALID_VALUE`。
- 接口异步：kernel 在 handle 绑定的 stream 上执行，调用方读回前须同步该 stream；算子不申请 workspace，不存在算子级内存专项。
- 多核以 column 为最小单元；`useCoreNum=min(AIV核数,n)`，超过列数的核不再发射。
- n 的可用上界由实际 Device 存储与资源决定；任务用例覆盖到 n=8192（性能子集最大 8191）。

# 特性交叉分析

| 特性交叉 | 处理与验证 |
|---|---|
| UPPER/LOWER × n=1/2/3/5 | 两种 uplo 的 packed 起点与源起始行不同，同一 A 的 AP 结果不同；用位模式手工用例分别核对 |
| uplo × lda=n / n+1 / n+8 / n+64 | 列段长度只由 colLen 决定，与 lda 无关；padding 行用 NaN/Inf 哨兵校验未被读、未被写 |
| n=0 × lda=0/1 × A/AP nullptr；非法 uplo × n=0/n=-1 | n=0 在 lda/指针校验前 quick return；uplo 非法时即使 n=0/n=-1 也返回 INVALID_ENUM；空 handle 优先于一切 |
| NaN payload/Inf/±0/次正规数 × 两种 uplo | kernel 只做 uint32 双字复制；按 IEEE 位模式逐位比较，不因“同为 NaN”放宽 |
| 非 uplo 三角含 NaN/Inf × 两种 uplo | 源区间行号被限定在目标三角内；AP 仍 bit-exact，证明未误读另一三角 |
| 多 tile 长列 × 双槽队列 | 每个 tile 完成 EnQue/DeQue/FreeTensor 配对；列尾精确字节数，UB 补齐部分不写回 |
| 64KB tile × 非 32B 对齐列尾 | `rightPadWords` 只补齐 UB 侧；写回 blockLen 为实际字节，不越界写 AP 及尾部保护区 |
| 输出初值不同 × 重复调用 | AP 预置 VALUE_NORM_0 哨兵，重复调用后 P 个元素逐位一致、64 个保护元素不变 |
| A/AP 指针重叠 | 调用方错误场景只确认返回合法状态且上下文仍可用，不校验未定义输出，不宣称支持原地 |
| 小 n × 多核 | `useCoreNum≤n`，避免空核；n=1/2/3/8 与性能地板点用于观察发射开销 |
| 大 n × UB 容量 | n≤8192 时列长≤64KB，单 tile 完成；`static_assert(2×64KB ≤ 192KB)` 固化 UB 预算 |

# 可维可测分析

## 精度标准/性能标准

| 验收标准 | 描述与判定方法 | 标准来源 |
|---|---|---|
| 精度 | 纯下标搬运，按 bit-exact：AP 的 P 个元素 `actual.real==golden.real` 且 `actual.imag==golden.imag`（IEEE 位模式），matched_ratio ≥ 1.0 且 max_abs_error == 0；不套用 mixed_tolerance 容差表 | 任务书 §3.2 |
| 特殊值 | NaN（含 payload）、±Inf、±0、次正规数按位一致；不把 +0/-0 视为等价 | 任务书 §3.2 |
| 输入/输出保护 | A 的完整物理区域（含另一三角与 lda padding 行）与调用前快照逐位一致，任一处被改写判 FAIL；AP 的 P 个元素预置哨兵必须全部被覆盖；AP 尾部 64 个保护元素保持哨兵 | 任务书 §2、§3.2、§3.5 |
| 性能 | `msprof op` 采集单算子 kernel Task Duration(us)；warmup 5 次不计入，取后续 10 个有效样本算术平均；单 case NPU 均值 ≤ GPU kernel 耗时 ÷ 0.8（即 ratio = gpu_ms/(npu_us/1000) ≥ 0.8，NPU ≤ 1.25×GPU） | 任务书 §3.3 |
| 交叉验证（非正式） | GTest 在 TC_PF 用例打印 `[PERF] case=<case_name> … avg_us=<数值>`：warmup 5 次后用 `aclrtEvent` 夹住连续 10 次下发取均值（含下发开销）；`verify_performance.py` 按同参数键与 `gpu_baseline.csv` 比对，`ratio≥0.8` 判 PASS | 任务书 §3.3、用例包 README |
| 内存 | 专项不涉及；不得填写虚构的 0 GB 结论，保护区检查归入功能测试 | 任务书 §3.4 |

结论状态：编译/1000 条精度/200 条性能/内存口径均**待实测**，本设计与文档不填任何虚构数值。

## 测试覆盖设计

### CSV 与用例构成

测试用例包位于 `CANN训练营港科广-aclblasCtrttp算子开发（A2A3）/test_cases/`，安装到 `test/trttp/ctrttp/arch22/ctrttp_test.csv` 后由 GTest 加载。CSV 10 列为：

```text
case_name,description,uplo,n,a_fill,lda,expect_result,nullA,nullAP,random_seed
```

- `uplo` ∈ `UPPER`/`LOWER`；`expect_result` 写 `ACLBLAS_STATUS_SUCCESS`/`ACLBLAS_STATUS_INVALID_VALUE` 等全名；`nullA`/`nullAP` 为 1 表示传 nullptr 且不分配该缓冲；`random_seed` 为基种子。
- 规模：1200 条 = 1000 条精度（非 `TC_PF_` 前缀）+ 200 条性能（`TC_PF_` 前缀）。分类实测：`TC_L0` 4 条、`TC_PW` 960 条、`TC_ED` 36 条、`TC_PF` 200 条。
- 尺寸：精度集合含 122 个不同 n 值（其中 n=1…64 连续，其后为 2 的幂邻域锚点 127/128/129、255/256/257、511/512/513、1023/1024/1025、2047/2048/2049、4095/4096/4097、8191/8192 与等距阶梯扫描混排，另含 n=0（4 条）与 n=-1 负向）。
- lda：覆盖紧凑 `lda=n` 与 padding `lda=n+1`/`n+8`/`n+64`（n=16 时为 17/24/80），另含 `lda=n-1`、`lda=0`、`lda=-1` 负向；CSV 中 lda 取值从 -1 到 8197。
- 填充词表 8 个 token：`RANDOM_NORM_5`、`RANDOM_GAUSS_0_1`（任务书 §3.5 的均匀 [-5,5] 与 N(0,1) 两类主分布）、`RANDOM_NORM_1E3`、`RANDOM_NORM_1E4`、`RANDOM_GAUSS_1E3`、`VALUE_NORM_0`、`RANDOM_ALTER`、`RANDOM_EXTREME`；AP 为纯输出缓冲，**不带填充列**，预填值由测试工程固定（`VALUE_NORM_0`），并配合压缩长度之后 64 个保护元素校验越界写。
- 期望返回：SUCCESS 1193 条、INVALID_VALUE 7 条；非法 uplo 由 TEST_F 补充（用例包内无非法 uplo 行），`n=0,lda=0` 已在 CSV（TC_ED_022，期望 SUCCESS）。
- 性能子集 200 条：uplo 各 100 条，n∈[1,8191]；按 A 物理占用（`lda×n×8`）与 AP 占用（`P×8`）的较大者分层，按 CSV 实算 small 64 / medium 56 / large 80 条（small ≤64KiB、medium ≤2MiB、large >2MiB）；`gpu_baseline.csv` 200 行（`id,uplo,n,a_fill,lda,gpu_ms`）与之一一对应，gpu_ms 范围 0.0036351–0.5602406，为 GPU kernel-only 口径（A100-SXM4-80GB / cuBLAS 12.8，warmup 5 + 10 样本均值）。

### golden 口径

复用仓内 `test/trttp/ctrttp/ctrttp_golden.h`（不做 arch22 私有副本）：

1. `aclblasCtrttp_cpu` 经 `ToLapackUplo` 调用 LAPACK `ctrttp_`，按 §2.1 公式由 A 的输入快照只读 `uplo` 三角、写入长度 P 的 AP；测试目标链 `REFLAPACK_LIB`（`cmake/test.cmake`）。
2. `CtrttpVerifyBitExact` 对实部、虚部分别用 `memcmp` 按 4 字节半字比较，避免 `Verifier` 的 EXACT 模式把 NaN==NaN、+0==-0 放宽成等价。
3. golden 的校验顺序（n→uplo→lda→n==0→指针）与 arch22 host 顺序不同，但测试只在 `host 返回 SUCCESS 且 packed>0` 时才调用 golden（负向与 n=0 提前返回），因此不会把两套顺序混用；状态语义只由 CSV 的 `expect_result` 与 TEST_F 判定。

### 负向与边界用例

| 用例 | 参数 | 期望返回 |
|---|---|---|
| 空 handle 优先 | handle=nullptr，uplo 非法，n=-1 | `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| 非法 uplo | uplo∈{120,123,255}（非 121/122）；含 n=-1/n=0 组合 | `ACLBLAS_STATUS_INVALID_ENUM` |
| 负阶数 | n=-1（TC_ED_009） | `ACLBLAS_STATUS_INVALID_VALUE` |
| n=0 quick return | n=0，lda=1，A/AP 有效或 nullptr（TC_ED_001/002/021） | `ACLBLAS_STATUS_SUCCESS` |
| n=0 豁免 lda | n=0，lda=0（TC_ED_022；TEST_F 再补 nullptr 组合） | `ACLBLAS_STATUS_SUCCESS` |
| lda 低于下界 | n=16，lda=15/8/0/-1（TC_ED_016/010/011/017） | `ACLBLAS_STATUS_INVALID_VALUE` |
| A 为空 | n=16，nullA=1（TC_ED_007） | `ACLBLAS_STATUS_INVALID_VALUE` |
| AP 为空 | n=16，nullAP=1（TC_ED_008） | `ACLBLAS_STATUS_INVALID_VALUE` |

### GTest 工程与附加 TEST_F

沿用仓内 GTest/CSV 测试框架，`test/trttp/ctrttp/arch22/ctrttp_test.cpp` 注册参数化用例（`GetCasesFromCsv<CtrttpParam>`）并补充：

| TEST_F | 目的 |
|---|---|
| NullHandlePriority | 空 handle 优先于非法 uplo/n |
| ValidationOrder | 校验顺序：uplo 先于 n、n=0 先于 lda、lda 先于 A/AP 指针；`n=0,lda=0` 与 `n=0,lda=-3` 均 SUCCESS |
| CsvComposition | 用 `VerifyCsvComposition` 固定 1200 条/200 条性能与 case_name 唯一性，CSV 退化时报错 |
| ReadOnlyAAndPadding | A 的完整物理区域（另一三角与 padding 行预置 NaN/±Inf 哨兵）调用前后逐位一致，AP 仍 bit-exact |
| PayloadsAndPackedOffsets | NaN payload/±Inf/±0/次正规/极值位模式 × n=1/2/3/5 × 两种 uplo，按位比较 |
| EmptyNoOp | n=0 时 AP/A 缓冲区逐字节不变（预置哨兵），不发射 kernel 路径 |
| TailGuard | AP 尾部 64 个保护元素保持哨兵，越界写即 FAIL |
| BothUploDistinct | 同一 A 在 UPPER/LOWER 下 AP 不同，且各自与 golden 一致 |
| DeterministicRepeat | 同参数连续调用结果逐位一致 |
| ComparatorRejectsCorruption | 主动翻转 AP 目标位/保护区位后比较器必须判 FAIL |
| MissingCsvColumnsRejected | 缺列/空列必须报错，不得静默回退默认值（`ctrttp_param.h` 的 require 逻辑） |
| OverlapCallerError | A/AP 同指针时返回合法状态、不崩，后续正常用例可运行（不校验未定义输出） |
| PerfContract | TC_PF 用例打印 `[PERF]` 行并满足 warmup 5 + 10 次采样契约 |

### 精度与性能执行口径

```bash
# 精度（1000 条，默认排除 TC_PF；PASS/FAIL/MISSING 按 case_name 汇总）
python3 test_cases/verify_accuracy.py --repo <ops-blas> --soc ascend910b3
# 自动安装 CSV（目标已存在则备份 .bak）
python3 test_cases/verify_accuracy.py --repo <ops-blas> --soc ascend910b3 --csv ./ctrttp_test.csv
# 性能交叉验证（非正式判据）
python3 test_cases/verify_performance.py --repo <ops-blas> --soc ascend910b3
# 正式性能：msprof op 取 kernel Task Duration
msprof op --application="./build/test/trttp/ctrttp/ctrttp_test --gtest_filter=*TC_PF*" --output=./prof_ctrttp
```

`verify_accuracy.py` 按 SOC 选择 arch22（`ascend910b3`/`ascend910b4`/`ascend910_93`）并把 CSV 装到 `test/trttp/ctrttp/arch22/`；退出码 0=全 PASS 且无漏跑、1=有 FAIL/MISSING、3=CSV/编译/二进制/超时等环境问题。`verify_performance.py` 退出码 0=全 PASS 或全 NO_REF、1=有 FAIL（含 `NO_PERF`）、3=环境或 `[PERF]` 契约缺失。正式性能在 `--output` 目录的 `OPPROF_*/OpBasicInfo.csv` 中按 kernel 名统计 Task Duration(us)，warmup 5 次不计入、取后续 10 个有效样本均值。

## 兼容性分析

- 公开 ABI 不变：`aclblasCtrttp` 声明已在共用头文件（:602），参数顺序与 cuBLAS `cublasCtrttp` 一一对应；本任务不新增/不修改声明，不引入私有平行 API。
- 符号共存：arch22 与 arch35 的实现文件都定义 `aclblasCtrttp`，构建按 `SOC_ARCH_DIRS` 只编译当前架构目录，二者不会同时链接；arch35 实现与测试不受本任务影响。
- 行为差异（须在 README 记录/评审确认）：
  1. 非法 uplo：arch22 返回 INVALID_ENUM；arch35 与 cuBLAS 返回 INVALID_VALUE。
  2. `n=0,lda=0`：arch22 返回 SUCCESS（quick return 豁免 lda）；arch35 `ctrttp_host.cpp` 先校验 `lda≥max(1,n)` 再判 n==0，返回 INVALID_VALUE；arch22 实数 `strttp` 返回 SUCCESS（其为 n==0 早返回、但指针先于 lda）。
  3. 指针/lda 校验优先级：arch22 `strttp` 先指针后 lda，本算子先 lda 后指针（按任务书 §2.5）。
- 测试工程差异：任务包 CSV 为 10 列（`a_fill`/`nullA`/`nullAP`），arch35 共享 `ctrttp_param.h` 绑定 11 列（`a`/`ap`/`mere_threshold`/`mare_multiplier`）。arch22 复用共享 golden，但需要 arch22 目录内自己的 `ctrttp_param.h` 解析 10 列契约；`#include "ctrttp_param.h"` 的引号形式优先命中同目录文件，因此不会与父级共享版冲突（该解析规则需在实机编译时确认，见风险 2）。
- 测试目录共存：`test/trttp/ctrttp/arch35/`（11 列 CSV）与 `arch22/`（10 列 CSV）按 SOC 二选一参与构建，互不影响；CSV 由 `cmake/test.cmake` 从当前 arch 子目录自动拷贝到可执行目录。
- 其他产品线/版本（arch20 等）未适配、未实测；是否适配需对应版本单独构建与回归，不能由本任务推断。

## 需求与证据追踪

| 需求 | 设计/代码证据 | 测试/结果证据（状态） |
|---|---|---|
| R1 下标映射 | 本文“数学公式”；`ctrttp_kernel.cpp` 列公式 | CSV 全量；n=1/2/3/5 手工位模式（待实测） |
| R2 只读三角与 padding 保护 | 列段行区间与精确 blockLen；`ctrttp_kernel.cpp` | NaN/Inf 哨兵 + A 快照比较（待实测） |
| R3 bit-exact | `WORDS_PER_COMPLEX=2`、`uint32_t` 复制 | 实/虚位比较、payload 用例（待实测） |
| R4 校验顺序/返回码 | `ctrttp_host.cpp` 顺序表 | 负向 CSV + ValidationOrder（待实测） |
| R5 n=0 quick return | host 早返回、不发射 kernel | ED 用例 + EmptyNoOp（待实测） |
| R6 分核与均衡 | `useCoreNum=min(AIV,n)`、round-robin | 全量功能与性能用例（待实测） |
| R7 异步/launch/确定性 | `handle->stream`、`aclrtGetLastError`、队列同步 | 重复调用与同步检查（待实测） |
| R8 性能 | 列段 DMA、64KB×2 双缓冲 | `gpu_baseline.csv` + `verify_performance.py` + `msprof op`（待实测） |
| 依据材料 | 任务书 `aclblasCtrttp_AtlasA2_A3_task_doc.md`；`test_cases/README.md`、`ctrttp_test.csv`、`gpu_baseline.csv`、`gen_csv.py`、`verify_accuracy.py`、`verify_performance.py`；仓内参考 `blas/trttp/arch35/ctrttp_*`、`blas/trttp/arch22/strttp_*`、`blas/tpttr/arch22/ctpttr_*`、`test/trttp/ctrttp/ctrttp_golden.h` | — |

# 风险与待确认事项

1. 参考实现口径：任务书 §2.2 只提到 arch35 实数 `strttp` 可参考，基线实际同时存在 arch35 复数 `ctrttp_*` 与 arch22 实数 `strttp_*`。本设计取“arch35 ctrttp 算法 + arch22 strttp 结构”的组合，需评审确认是否接受该参考组合。
2. 测试参数字典冲突：`test/trttp/ctrttp/arch22/ctrttp_param.h` 与父级同名。C++ 引号 include 先查当前文件目录，理论上 arch22 版胜出；若构建系统的 include 顺序或 IDE 索引导致父级版本被选中，10 列 CSV 解析会因缺 `a`/`ap` 列抛错。备选方案：改名为 `ctrttp_arch22_param.h` 并在 `ctrttp_test.cpp` 显式引用（偏离任务书 §2.2 的“复用 ctrttp_param.h”字面要求，需评审确认）。
3. 性能达标风险：大尺寸（n≈8191，GPU 0.56ms、预算 0.70ms）依赖 MTE2/MTE3 重叠与 ≥0.77TB/s 有效带宽，本设计按 64KB×2 双缓冲实现；若实测 ratio<0.8，备选调优依次为：槽位提到 80KB（160KB UB，仍留余量）、队列深度 3–4、把列段按 32B 块再切分给多核（列内多核需重算区间，且不改变“写区间不重叠”的性质）。
4. 小尺寸地板：n=1 的 GPU 基准 3.6–4.2us，NPU 预算 4.5–5.3us，几乎等于单次 kernel 发射开销；若实测 Task Duration 略超，需要与验收方明确“小尺寸发射开销”的判定口径（任务书 §3.3 未给豁免）。本设计通过 16B tiling、无 workspace、单 kernel 尽量压低发射开销。
5. UB 预算：`2×64KB=128KB` 基于 arch22 单核 UB 192KB（仓内多处 `static_assert(… ≤ 192*1024)` 佐证）；若 A3 某 SKU 的可用 UB 更小或框架预留更多，需回退到 2×32KB 方案。
6. GPU 基线未复采：`gpu_baseline.csv` 为用例包随附（A100-SXM4-80GB / cuBLAS 12.8，kernel-only），本设计环境无法复采，正式判据以现网基线为准；如基线更新需重新核对性能键（`uplo/n/a_fill/lda`）。
7. 行为差异统一：arch22 与 arch35 在非法 uplo 返回码、`n=0,lda=0` 语义上不一致，是否需要在产品线层面统一或仅在 README 记录，建议评审确认（任务书 §2.3 已明确 arch22 返回 INVALID_ENUM 属有意差异）。
8. 环境数据缺失：AIV 核数、UB 实测容量、`msprof op` 可用性、编译告警在本文编写环境未获取；`min(AIV核数,n)`、64KB tile、round-robin 与正式判据均需在 910B3/A3 上实测确认。
9. 构建入口：任务书 §2.2 写 `--ops=trttp`，`build.sh` 会把 `trttp` 当家族名展开为 `test/trttp/*/arch22` 存在的成员（本任务落地后 `strttp,ctrttp`），因此会连同实数 `strttp` 一起构建测试；只跑本算子应使用 `--ops=ctrttp`（与用例包脚本一致）。需在实机确认两条入口都能正确生成 `ctrttp_test` 目标。
10. 用例包与任务书条目差异：用例包 README 的内存预算（单用例 ≤800MB）与任务书 §3.4“不涉及”并存，本文按任务书 §3.4 记为“无算子级内存专项”，测试工程的 A/AP/golden 驻留属于用例设计，不作为算子指标。
