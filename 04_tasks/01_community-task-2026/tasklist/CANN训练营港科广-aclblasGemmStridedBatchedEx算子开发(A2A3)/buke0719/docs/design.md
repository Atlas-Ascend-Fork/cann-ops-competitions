# aclblasGemmStridedBatchedEx 算子设计文档（Atlas A2/A3）

| 项目 | 内容 |
| --- | --- |
| 算子名称 | `aclblasGemmStridedBatchedEx` |
| 目标仓库 | `cann/ops-blas` |
| 目标平台 | Atlas A2/A3，`arch22`；性能验收设备为 Atlas 800T A2（`ascend910b3`） |
| 软件版本 | CANN 9.1.0，标准 Ascend C 基础 API |
| 实现路径 | `blas/gemm_strided_batched_ex/arch22/` |
| 测试路径 | `test/gemm_strided_batched_ex/arch22/` |

# 需求背景（required）

## 需求来源

本任务来源于 CANN 训练营港科广社区任务“aclblasGemmStridedBatchedEx 算子开发（A2A3）”。目标是在 `ops-blas` 高性能基础线性代数库中补齐多数据类型等间隔批量通用矩阵乘扩展接口，语义对标 NVIDIA cuBLAS `cublasGemmStridedBatchedEx`，并在 Atlas A2/A3 上完成实现、测试、性能验证与合入。

`include/cann_ops_blas.h` 已声明公开接口，`blas/gemm_strided_batched_ex/arch35/` 已有 Ascend 950PR 实现。本任务仅新增 `arch22` 实现和对应测试，扩展公共测试 Golden，并更新算子 README；公开声明和 `arch35` 实现保持不变。

## 背景介绍

### 算子定位与应用场景

Strided Batched GEMM 以固定元素步长访问一批矩阵，适用于 Transformer 多头注意力中的批量 `Q·K^T` 与 `P·V`、混合精度训练/推理、INT8 量化推理，以及科学计算和信号处理中的批量单精度复数矩阵乘。接口同时覆盖 FP16、BF16、FP32、INT8 和 COMPLEX64 通路，需要统一处理列主序、前导维、转置/共轭转置、正负 stride、Host 标量和原地输出。

### 现有实现分析

| 仓内资产 | 可复用内容 | 本任务处理 |
| --- | --- | --- |
| `blas/gemm_strided_batched_ex/arch35/` | 接口分发、组合解析、Workspace 管理和测试组织 | 只读参考；不复制 `tensor_api`、SIMT 或 FP8 通路 |
| `blas/gemm_strided_batched/arch22/` | A2/A3 批量 GEMM、列主序映射、复数实虚部处理 | 复用基础 Ascend C 数据搬运、Cube 和 Epilogue 模式 |
| `blas/gemm/arch22/` | FP32/FP16 Cube 主循环、尾块、拆分与写回 | 参考高精度 FP32 和半精度计算流水 |
| `test/gemm_strided_batched_ex/` | CSV 参数解析、GTest 入口和 Golden 框架 | 扩展七类组合的 float64/complex128/int32 真值计算 |

### 功能分析

对每一批 `i` 计算：

```text
C_out_i[r][c] = alpha * Σ(p=0..k-1) op(A_i)[r][p] * op(B_i)[p][c]
                + beta * C_in_i[r][c]
```

其中 `r ∈ [0,m)`、`c ∈ [0,n)`、`i ∈ [0,batchCount)`。矩阵按列主序存储，第 `i` 批首地址分别为 `A+i*strideA`、`B+i*strideB`、`C+i*strideC`，stride 单位为对应矩阵的元素个数，支持负值。只更新每批 C 的逻辑 `m×n` 区域，`[m,ldc)` padding 和批间间隙不得读取或改写。

# 需求分析（required）

## 需求描述

### 接口原型

```cpp
aclblasStatus_t aclblasGemmStridedBatchedEx(
    aclblasHandle_t handle,
    aclblasOperation_t transa,
    aclblasOperation_t transb,
    int m, int n, int k,
    const void* alpha,
    const void* A, aclDataType Atype, int lda, int64_t strideA,
    const void* B, aclDataType Btype, int ldb, int64_t strideB,
    const void* beta,
    void* C, aclDataType Ctype, int ldc, int64_t strideC,
    int batchCount,
    aclblasComputeType_t computeType,
    aclblasGemmAlgo_t algo);
```

接口在 handle 绑定的 stream 上异步执行。`alpha/beta` 固定为 Host 指针；A/B/C 为 Device 指针。非法 `transa/transb` 按 `arch22` 约定返回 `ACLBLAS_STATUS_INVALID_ENUM`，这是相对 cuBLAS 的有意差异之一；另一处差异是本接口不提供 Device Pointer Mode。

### 参数与边界需求

| 参数 | 输入/输出 | 主要约束 | 异常行为 |
| --- | --- | --- | --- |
| handle | 输入 | 有效 ops-blas 句柄 | nullptr 返回 `HANDLE_IS_NULLPTR` |
| transa/transb | 输入 | `{OP_N,OP_T,OP_C}`；实数下 C 与 T 等价，复数下 C 为共轭转置 | 非法值返回 `INVALID_ENUM` |
| m/n/k/batchCount | 输入 | 均非负；m/n/batchCount 为 0 是合法 no-op | 负值返回 `INVALID_VALUE` |
| lda/ldb/ldc | 输入 | `lda≥max(1,transa==N?m:k)`，`ldb≥max(1,transb==N?k:n)`，`ldc≥max(1,m)` | 低于下界返回 `INVALID_VALUE` |
| alpha/beta | 输入 | Host 标量指针，类型由组合决定 | nullptr 返回 `INVALID_VALUE` |
| A/B | 输入 | 列主序 Device 矩阵，按 ld 和 stride 定位 | 活跃输入为 nullptr 返回 `INVALID_VALUE` |
| C | 原地输出 | 列主序 Device 矩阵，仅写逻辑 m×n 区域 | 非 quick-return 时 nullptr 返回 `INVALID_VALUE` |
| strideA/B/C | 输入 | 元素个数，支持负值；需读多批 A/B 时 strideA/B 非 0；非 no-op 多批时 strideC 非 0 | 冲突返回 `INVALID_VALUE` |
| computeType | 输入 | 与七类组合匹配，含规定的 PEDANTIC/FAST 变体 | 不匹配返回 `NOT_SUPPORTED` |
| algo | 输入 | 支持 `GEMM_DEFAULT` 与 `GEMM_ALGO0` | ALGO1~7 和越界值返回 `NOT_SUPPORTED` |

Quick Return 前仍校验 handle、枚举、非负维度、前导维、dtype/computeType、algo 和 alpha/beta 指针；通过后不检查 stride 与 A/B/C，不启动 Kernel。`k=0` 或 `alpha=0` 时不读取 A/B，允许 A/B 为 nullptr 及 strideA/B 为 0；`beta=0` 时不读取 C 旧值；`beta=1` 且无需读取 A/B 时直接成功返回。

## 需求拆解

### 七类数据类型组合

| 组合 | Atype/Btype | Ctype | 支持的 computeType（含变体） | alpha/beta | 内部计算域 |
| --- | --- | --- | --- | --- | --- |
| H16 | FP16/FP16 | FP16 | `COMPUTE_16F`、`16F_PEDANTIC` | FP16 | FP16；实现可采用更高精度累加后收窄 |
| H32 | FP16/FP16 | FP16/FP32 | `COMPUTE_32F`、`32F_PEDANTIC`、`32F_FAST_16F`、`32F_FAST_16BF`、`32F_FAST_TF32` | FP32 | FP32 |
| B32 | BF16/BF16 | BF16/FP32 | 同 H32 | FP32 | FP32 |
| S32 | FP32/FP32 | FP32 | 同 H32 | FP32 | BF16 三 limb 六乘积误差补偿 + FP32 汇总 |
| I32 | INT8/INT8 | INT32 | `COMPUTE_32I`、`32I_PEDANTIC` | INT32 | INT32 精确整数累加，`k≤131071` |
| I8F | INT8/INT8 | FP32 | `COMPUTE_32F` 及其规定变体 | FP32 | INT8 Cube 精确内积为 INT32，再转 FP32 合并 |
| C32 | COMPLEX64/COMPLEX64 | COMPLEX64 | `COMPUTE_32F` 及其规定变体 | COMPLEX64 | 实虚平面拆分，4M FP32 高精度累加 |

FP8（含 `ACL_FLOAT8_E4M3FN/E5M2`）、FP64、COMPLEX128、Atype≠Btype、Ctype 与 computeType 不匹配，以及 `ALGO1~ALGO7` 均返回 `ACLBLAS_STATUS_NOT_SUPPORTED`。`arch22` 不引入任何 `arch35` 专属 `tensor_api` 或 FP8 能力。

### 验收需求拆解

1. 1000 条精度用例全部通过：L0 324 条、PW 631 条、ED 45 条，另补空 handle、非法枚举、ALGO1~7、INT8 非对齐和负 stride 等 C++ 用例。
2. Golden 对浮点组合采用 float64 真值累加，C32 采用 complex128，I32 采用 int32 精确累加；按输出类型收窄。
3. 200 条 TC_PF 在 Atlas 800T A2 上以 `msprof op` 的 Kernel Task Duration 为正式口径，5 次预热后取 10 次有效样本均值，每条 `gpu_ms/npu_ms≥0.8`。
4. 实现和测试目录分别严格保持 4 个和 3 个新增文件，不夹带本地辅助脚本、日志或性能采集目录。

# 详细设计（required）

## 算子分析

### 数学公式与列主序零拷贝映射

利用列主序矩阵等价于其转置的行主序视图：

```text
(C^T)(n,m) = alpha * op(B)^T(n,k) * op(A)^T(k,m) + beta * C^T(n,m)
```

映射到 Ascend C 行主序 Cube 时设置：

```text
M=n, N=m, K=k, Left=B, Right=A, Out=C^T
ldL=ldb, ldR=lda, ldOut=ldc
```

原 `OP_N` 映射为行主序不转置，原 `OP_T/OP_C` 映射为转置；复数共轭标志分别来自 `transb==OP_C` 与 `transa==OP_C`。输出 `C^T` 每行的连续有效区间恰好对应原 C 每列的 `[0,m)`，无需显式转置 Kernel。

### 硬件与 Roofline 分析

Atlas 800T A2（910B3）采用 20 AIC + 40 AIV 的 1:2 分离架构，L1=512 KiB、L0A/L0B=64 KiB、L0C=128 KiB、单 AIV UB=192 KiB。单批计算量约为 `2mnk` Ops，访存量约为 `mk*sizeof(A)+kn*sizeof(B)+γmn*sizeof(C)` Bytes，其中 `beta=0` 时 `γ=1`，否则 `γ=2`。

| 区域 | 主要瓶颈 | 设计对策 |
| --- | --- | --- |
| 微矩阵与退化向量 | Kernel 启动、跨核同步和 16×16 分形补零主导，目标延迟约 4.4~6.0 us | 1~4 个 AIV，纯向量直通，避免 Cube/MIX 握手 |
| `batchCount=1` 瘦长/深 K | 固定方形 Tile 产生任务块过少，AIC 闲置 | Batch×M_tile×N_tile 展平，64×256/256×64 矩形块，必要时 Split-K |
| 大方形高精度/复数 | FP32 精度、S32/C32 拆分和重复搬运限制吞吐 | BF16 三 limb 六乘积、INT8 Cube、复数 4M、Tile 流水与全局预拆分 |
| beta≠0 的常规 Tile | Cube 与 C 读入/标量合并串行 | L2 双 Slot 环状缓冲，1 AIC 对 2 AIV，预取 beta*C 与 Cube 重叠 |

### 计算通路分析

- H16/H32/B32：使用半精度或 BF16 Cube，FP32 L0C；Epilogue 按 Ctype 收窄。H16 的 Host 标量先从 FP16 转 FP32，以获得稳定的边界行为。
- I32/I8F：INT8×INT8→INT32 Cube。`k≤131071` 保证最坏情况下内积不溢出 INT32；I32 全程整数运算保证 bit-exact，I8F 仅在精确内积完成后转 FP32。
- S32：拆为 `x=x_hi+x_lo`，其中 `x_hi=BF16_RINT(x)`、`x_lo=BF16_RINT(x-FP32(x_hi))`，计算 `A_hi*B_hi+A_hi*B_lo+A_lo*B_hi`。BF16 的 8 位指数域避免 FP16 在 ±1e4 和极端分布下溢出；非有限输入产生的无效残差按特殊值语义处理。
- C32：实虚解交织后按 4M 计算 `(Ar*Br-Ai*Bi, Ar*Bi+Ai*Br)`，OP_C 在对应输入平面打包时对虚部取负，最后执行复数 alpha/beta 合并并交织写回。

## 算子实现

### 实现方案

采用“Host 组合解析与严格校验 + 小尺寸单次 AIV + 中大尺寸同流分阶段 Kernel”的架构。常规路径由 AIV 打包、AIC Cube 和 AIV Epilogue 在同一 stream 上串行衔接；S32/C32 使用 padded Workspace 做全局预拆分。所有运行路径共享三维任务解码、负 stride 归一化、安全读写器和标量合并逻辑。

```mermaid
flowchart TD
    A["aclblasGemmStridedBatchedEx"] --> B["Host 13 步校验与组合解析"]
    B -->|Quick Return| OK["SUCCESS"]
    B -->|k=0 或 alpha=0| S["ZERO_C / SCALE_C / no-op"]
    B -->|微矩阵或退化向量| V["MICRO_AIV"]
    B -->|常规矩阵| T["列主序映射 + 自适应 Tiling"]
    T --> C["AIC Cube / Split-K"]
    C --> R["Padded Workspace 或直写"]
    R --> E["2×AIV alpha/beta Epilogue"]
    S --> O["安全写回逻辑 m×n"]
    V --> O
    E --> O
```

### Host 侧 13 步校验与分发

```mermaid
flowchart TD
    A["入口"] --> B["1. handle 判空 → HANDLE_IS_NULLPTR"]
    B --> C["2. transa/transb 枚举 → INVALID_ENUM"]
    C --> D["3. m,n,k,batchCount 非负 → INVALID_VALUE"]
    D --> E["4. lda,ldb,ldc 下界 → INVALID_VALUE"]
    E --> F["5. 七类 dtype/computeType 白名单 → NOT_SUPPORTED"]
    F --> G["6. algo 仅 DEFAULT/ALGO0 → NOT_SUPPORTED"]
    G --> H["7. alpha/beta 非空 → INVALID_VALUE"]
    H --> I{"8. m==0 或 n==0 或 batchCount==0"}
    I -->|是| Q["SUCCESS，不验 stride/A/B/C，不启 Kernel"]
    I -->|否| J["9. 解析标量，needReadAB=(k>0 且 alpha!=0)"]
    J --> K["10. 多批 strideC/strideA/strideB 规则 → INVALID_VALUE"]
    K --> L["11. C 及活跃 A/B 判空 → INVALID_VALUE"]
    L --> M["12. INT8 k 上限和 4B 对齐 → NOT_SUPPORTED"]
    M --> N{"13. 是否无需读取 A/B"}
    N -->|是| S["beta==1 直接 SUCCESS；beta==0 清零；其余缩放 C"]
    N -->|否| T["映射、负 stride 归一化、Tiling、Launch"]
```

标量按组合解析为 FP32 实虚分量或 INT32，避免 Kernel 解引用 Host 指针。负 stride 在 Host 侧独立归一化：将传入首址平移到最低批次地址，Tiling 保存非负绝对步长及反向标记；Kernel 用 `int64_t` 计算 `(rev ? batchCount-1-b : b)*absStride`。

### Tiling 数据与任务解码

Tiling POD 的 64 位字段前置并 `alignas(8)`，包含绝对批步长、M/N/K、物理 ld、组合与执行模式、baseM/N/K、mTiles/nTiles、splitK、usedCoreNum、totalWorkItems、反向标志和标量。主要计算为：

```text
mTiles=ceil(M/baseM), nTiles=ceil(N/baseN)
totalWorkItems=batchCount*mTiles*nTiles*splitK
workIdx → (batchIdx,mTileIdx,nTileIdx,kSliceIdx)
```

任务按 `blockIdx` 起步、`usedCoreNum` 步进；批内使用 4/8 行分组蛇形 Swizzle 提升 L2 面板复用。所有 Tile 的 actualM/actualN/actualK 单独计算，尾块不访问逻辑范围外数据。

### 四档自适应 Tiling

| 档位 | 选择条件 | baseM×baseN / baseK | 核与 Workspace 策略 |
| --- | --- | --- | --- |
| MICRO_AIV | `K==1 && (M==1||N==1)`；或 `M*N*K≤4096 && batchCount≤4` | 向量块按 UB 容量切分 | 总输出≤1024 用 1 核，否则最多 4 核；Workspace=0 |
| 自适应矩形 Cube | `M≤64,N≥256`；`N≤64,M≥256`；多批小矩阵；其余中大矩阵 | 64×256、256×64、64×64 或 128×128；baseK 为 64/128 | 三维展平，usedCoreNum=min(AIC 数,totalWorkItems) |
| CUBE_SPLIT_K | `spatialTiles<AIC数 && K≥1024` | 沿用空间 Tile，K 按 2~4 份切分 | 部分和写 Workspace，AIV 归约并合并 alpha/beta |
| AIC_ONLY / MIX_RING | 无 beta、alpha=1、splitK=1 且组合支持直写；否则 MIX | 128×128 或矩形块 | 前者 Fixpipe 直写 GM、Workspace=0；后者 L2 双 Slot + 2 AIV |

半精度 baseK 通常取 64，深 K 可取 128；I32/I8F 取 128；S32/C32 取 64。Host 通过平台接口获取 AIC/AIV 数量和存储容量，所有阈值在 910B3 上以同批用例标定，不按 case 名特判。

### UB 分配与安全搬运

MIX 通路按 1 个 AIC 绑定 2 个 AIV，每个 AIV 处理半个输出 Tile。Epilogue 的统一向量块 `ubTileElems` 按 32B 对齐，并受下表预算约束；AIC 的 L0/L1 由 Matmul 管理，不与 AIV UB 预算混算。

| 通路 | 主要 AIV Buffer（按每逻辑输出元素） | bufferCoefficient | ubTileElems 上限 | 最大 UB 预算 |
| --- | --- | --- | --- | --- |
| H16/H32_C16 | AB FP32 双缓冲 8B + C FP32 双缓冲 8B + 输入/输出 FP16 各 4B + 临时 FP32 4B | 28B/元素 | 4096 | 112 KiB |
| H32_C32/B32_CBF/B32_C32 | AB FP32 双缓冲 8B + C/输出双缓冲 8B + 转换/临时 8B；BF16 窄输出复用临时区 | 24B/元素 | 4096 | 96 KiB |
| S32/I8F | AB 与 C 的 FP32 双缓冲 16B + 合并/转换临时 8B | 24B/元素 | 4096 | 96 KiB |
| I32 | AB 与 C 的 INT32 双缓冲，输出复用合并区 | 16B/元素 | 4096 | 64 KiB |
| C32 | 实虚 AB/C 双缓冲及复数临时区 | 64B/复数元素 | 2048 | 128 KiB |

上述预算均低于 192 KiB，并为对齐和同步保留余量。Host 根据实际 UB 容量重新计算并向下对齐 `ubTileElems`；容量不足时减小块长，不突破硬件上限。

`DataCopyPad` 写回时，`srcStride` 使用 32B Block 单位，`blockLen=actualN*sizeof(T)` 与 `dstStride=(ldOut-actualN)*sizeof(T)` 使用 Byte 单位。仅当地址、有效行宽和 ld/stride 均满足 32B 对齐时使用整块 `DataCopy`；否则走精确字节写回，保护 `[N,ldOut)` 哨兵。读取同样按 actualN 截断，尾块补零。

### Workspace 设计

优先复用 handle 内置 Workspace，热路径不执行逐次 `aclrtMalloc/aclrtFree`。各段按 512B 对齐，大小计算使用 64 位溢出检查。

| 通路 | 计算公式 | 上界/说明 |
| --- | --- | --- |
| 纯半精度/整型直写，`beta=0,alpha=1,splitK=1` | 0 | Fixpipe 直接写 C |
| 常规 MIX L2 环状缓冲 | `usedAIC*2*baseM*baseN*sizeof(float)` | 128×128 或 256×64、20 AIC 时最大 2.56 MiB |
| Split-K | `spatialTiles*splitK*baseM*baseN*sizeof(float)` | 每空间 Tile 的每份部分和独立存放 |
| S32/C32 Tile 拆分 | `usedAIC*4*baseM*baseK*sizeof(float)` | 双缓冲平面切片，目标控制在 16 MiB 内 |
| 大矩阵预拆分优化 | S32：`2*(A elems+B elems)*sizeof(BF16)`；C32 另含实虚/共轭平面 | 仅在实测收益成立时启用，受 handle Workspace 上限约束 |

MIX Slot 和 Split-K 区域不重叠复用；生命周期由同一 stream 上的任务顺序和跨核 Flag 保证。容量不足时按 handle 既有策略扩容或降低并行/分组处理，分配失败返回相应错误，不越界使用。

### Kernel 流水线

```text
GM
 └─ MTE2 Double Buffer → L1
                         └─ MTE1 Double Buffer → L0A/L0B
                                                   └─ Cube Mmad → L0C
                                                                  └─ Fixpipe
                                                                      ├─ 直写 GM（AIC_ONLY）
                                                                      └─ L2 RingBuffer / Split-K Workspace
                                                                           └─ CrossCoreSetFlag
                                                                                └─ 2×AIV：预取 C_in、beta 合并、alpha 合并、类型转换
                                                                                     └─ DataCopy/DataCopyPad → GM
```

同一 API 的各阶段在同一 stream 上顺序执行，Workspace 按批次块复用；阶段间依赖由 stream 保序，不在 Kernel 内做 AIC/AIV 双向握手。微形状和小规模高精度路径使用单次 AIV Kernel；中大尺寸按打包、单趟 Cube、融合拆分下发。性能采集按用例汇总各阶段 Task Duration，不以固定任务条数代替聚合。

### 五阶段实现顺序

| 里程碑 | 通路 | 关键 Ascend C 操作 | 验证重点 |
| --- | --- | --- | --- |
| M1 | ZERO_C/SCALE_C/MICRO_AIV | `Duplicate`、`DataCopyPad`、`Cast`、`Muls`、`Add` | k=0、alpha=0、1³、退化向量、beta=0 不读 C |
| M2 | H16/H32/B32 | `Matmul.SetTensorA/B`、`SetTail`、`IterateAll`、`Fixpipe`、双 Slot Flag | 转置组合、MIX、Split-K、半精度收窄 |
| M3 | I32/I8F | INT8 `Matmul`、INT32 `Muls/Add`、`Cast<int32→float>` | k=131071、K 尾块补零、I32 bit-exact |
| M4 | S32 | `Cast<BF16>`、三 limb 残差、六次独立单趟 Cube、UB 汇总 | 大 K、±1e4、RANDOM_EXTREME、FP32 容差 |
| M5 | C32 | 奇偶 `GatherMask`、虚部 `Muls(-1)`、4M、实虚交织写回 | OP_C 共轭敏感性、复数 alpha/beta、padding |

## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Atlas 800T A2（910B3）及 Atlas A2 训练/推理系列 | √ |
| Atlas A3 训练/推理系列（含 910_93） | √ |
| Ascend 950PR（arch35） | 沿用仓内已有实现，本任务不修改 |

## 算子约束限制

1. 仅支持七类组合和 DEFAULT/ALGO0；FP8、FP64、COMPLEX128、A/B 异构、ALGO1~7 返回 `NOT_SUPPORTED`。
2. INT8 组合要求 `k≤131071`，活跃 A/B 基址、lda/ldb、strideA/strideB 满足 4B 对齐，否则返回 `NOT_SUPPORTED`。
3. 不支持批次广播；仅在无需读取多批 A/B 时允许 strideA/B=0。各批 C 不得重叠，A/B/C 可访问范围由调用方保证。
4. 仅支持列主序及 lda/ldb/ldc/stride 描述的布局，不做 AutoContiguous/ViewCopy，不接受任意非连续 Tensor。
5. 除 I32 精确整数通路外，不要求两次运行逐位一致；K 归约顺序由 Tiling 决定。
6. 仅写每批 C 的逻辑 m×n 区域；beta=0 不读 C，k=0/alpha=0 不读 A/B。

# 可维可测分析

## 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| FLOAT16 | `atol=rtol=2^-10`，matched_ratio≥0.99，max_abs_error≤1e-1 或 32 ULP | 生态算子开源精度标准、任务书 §3.2 |
| BFLOAT16 | `atol=rtol=2^-7`，matched_ratio≥0.99，max_abs_error≤1e-1 或 32 ULP | 同上 |
| FLOAT32/COMPLEX64 | `atol=rtol=2^-13`，matched_ratio≥0.99，max_abs_error≤1e-2 或 32 ULP；复数实虚分别统计 | 同上 |
| INT8→INT32 | 全量 bit-exact，max_abs_error=0 | 任务书 §3.2 |
| 性能 | 200/200 条满足 `ratio=gpu_ms/npu_ms≥0.8`，npu_ms 为 `msprof op` Task Duration 的 10 次有效样本均值/1000 | 任务书 §3.3 |
| 内存 | 专项测试不涉及；保留交付模板并注明约束 | 任务书 §3.4 |

### 测试与观测设计

1. 1200 条 CSV 安装到 `test/gemm_strided_batched_ex/arch22/`；`verify_accuracy.py` 以 `--gtest_filter=*TC_*:-*TC_PF_*` 驱动 1000 条精度用例，目标为 `PASS=1000 FAIL=0 MISSING=0`。
2. 自加 GTest 使用 `GemmStridedBatchedExApiTest.*`，名称不含 `TC_`，覆盖空 handle、非法枚举、ALGO1~7、INT8 非 4B 对齐和交叉正负 stride。
3. Host Golden 预填完整 C 缓冲区哨兵，仅比较逻辑区误差，并对 `[m,ldc)` padding 做 `memcmp` 逐字节检查；负 stride 以有符号 int64 定位。
4. 大矩阵 Golden 使用 Netlib CBLAS `cblas_dgemm/cblas_zgemm` 的 float64/complex128 计算，小矩阵和特殊分支使用显式高精度循环；I32 不经过浮点。
5. TC_PF 先 warmup 5 次，再执行 10 次，打印 `[PERF] case=<name> avg_us=<value>` 供事件口径交叉验证；正式结果只使用 `msprof op` 的 `OpBasicInfo.csv`，逐例丢弃前 5 条任务记录、平均后 10 条。
6. 性能异常按微形状、瘦长深 K、多批中小矩阵和大方形四类分析；结合 Block Dim、PipeUtilization 和 Task Duration 调整 Tile、splitK、Swizzle、AIC/AIV 配比及预拆分策略。

## 兼容性分析

- 公开接口声明不变，A2/A3 与既有 arch35 共用同一 API；按 SoC 编译期选择对应目录。
- 新增实现不依赖 `tensor_api`，不启用 FP8，不改变 arch35 的支持面和执行结果。
- 非法 trans 返回 `INVALID_ENUM`，与任务书及 arch22 同族接口约定一致；alpha/beta 固定 Host Pointer Mode。
- README 增量补充 Atlas A2/A3 产品支持、七类 dtype/computeType、algo、INT8 对齐与 Workspace 策略。
- 最终合入分支不包含本地验证脚本、性能输出或 `task_submission/`；实现目录与测试目录文件数分别固定为 4 和 3。

## 实现与证据检查清单

| 检查项 | 交付证据 |
| --- | --- |
| Host 13 步顺序、七类组合和短路 | ED 负向/Quick Return 用例与补充 API 测试 |
| 列主序映射、正负 stride、ldc 哨兵 | L0/PW 全组合与负 stride 专项结果 |
| M1~M5 全通路 | 1000 条精度汇总及七类组合分类报告 |
| 四档 Tiling、Workspace、同流分阶段执行 | 200 条 `msprof op` 原始 CSV、任务数与 ratio 汇总 |
| A2/A3 可构建 | `ascend910b3` 全量构建测试及 `ascend910_93` 编译冒烟 |
| 仓库洁净与文档完整 | 文件清单、README diff、无调试残留检查 |

# 参考资料

1. `cann/ops-blas` 任务书及 `include/cann_ops_blas.h`。
2. `blas/gemm_strided_batched_ex/arch35/`、`blas/gemm_strided_batched/arch22/`、`blas/gemm/arch22/` 参考实现。
3. [cuBLAS `cublasGemmStridedBatchedEx`](https://docs.nvidia.com/cuda/cublas/index.html#cublasgemmstridedbatchedex)。
4. [生态算子开源精度标准](https://gitcode.com/cann/opbase/blob/28a1ce52ae856353589841226a0002af73314a6b/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)。
5. Netlib BLAS 3.10.0 与 CANN 9.1.0 Ascend C 基础 API 文档。
