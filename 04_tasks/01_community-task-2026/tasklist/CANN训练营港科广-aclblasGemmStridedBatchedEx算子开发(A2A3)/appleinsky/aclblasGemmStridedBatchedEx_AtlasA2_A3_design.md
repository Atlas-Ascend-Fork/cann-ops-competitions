# aclblasGemmStridedBatchedEx 算子设计文档（Atlas A2/A3）

> 本文按 cann-competitions 社区任务设计模板编写，描述 `aclblasGemmStridedBatchedEx` 在 Atlas A2/A3
> （arch22 / DAV_2201）上的设计、实现方案与验收口径。只提交开发前设计，不含算子源码、实测性能数字或
> “已通过”结论；未实测处标注“待实测”。

| 项目 | 内容 |
| --- | --- |
| 任务 | CANN 训练营港科广·社区任务 `aclblasGemmStridedBatchedEx` 算子开发（A2A3） |
| 任务书 | `CANN训练营港科广-aclblasGemmStridedBatchedEx算子开发（A2A3）/aclblasGemmStridedBatchedEx_AtlasA2_A3_task_doc.md`（语义与验收第一来源） |
| 目标源码仓 | `cann/ops-blas`，设计基线 `ea4af87`（`ea4af876b39fb11e67f9393b52b85f66d91dd945`，2026-12-08） |
| 目标架构 | `arch22` / `dav-2201`；Atlas A2 训练/推理系列、Atlas A3 训练/推理系列 |
| CANN 版本 | CANN 9.1.0；Ascend C 基础 API（不依赖 tensor_api） |
| 实现/测试路径 | 新增 `blas/gemm_strided_batched_ex/arch22/`、`test/gemm_strided_batched_ex/arch22/` |
| 模板来源 | cann-competitions `04_tasks/01_community-task-2026/resources/design_template.md` |

# 一、需求背景（required）
## 1.1 需求来源

在昇腾 NPU（Atlas A2/A3，含 Atlas 800T A2 / 800T A3）上，使用 Ascend C 并基于
[ops-blas](https://gitcode.com/cann/ops-blas) 句柄式 BLAS 工程，开发多数据类型等间隔批量通用矩阵乘
`aclblasGemmStridedBatchedEx`，语义对标 cuBLAS `cublasGemmStridedBatchedEx`，验收通过后合入
`blas/gemm_strided_batched_ex/arch22/`。`include/cann_ops_blas.h` 中声明已存在，本任务不修改公开声明，只补齐
arch22 实现与测试，并在 `blas/gemm_strided_batched_ex/README.md` 中补 Atlas A2/A3 产品条目与该支持面。
## 1.2 背景介绍

算子计算 `C_i = alpha * op(A_i) * op(B_i) + beta * C_i`（`i = 0..batchCount-1`），第 i 批首地址为
`A + i*strideA`、`B + i*strideB`、`C + i*strideC`，stride 以**对应矩阵的元素个数**为单位、支持负值（负值
表示批次反向），全部矩阵列主序；`op` 支持 N/T/C（复数下 C 为共轭转置，实数下 C≡T）。相比普通 GEMM，新增
维度是 **dtype/computeType 运行时组合**与**批次/stride 语义**：同一份 kernel 需在 FP16、BF16、FP32、
INT8→INT32、INT8→FP32、COMPLEX64 六类通路上保持标量精度与累加域，并覆盖 `batchCount=0/1/大批次`、负
stride、ld padding、`k=0`/`alpha=0` 纯缩放等边界，因此骨架是“host 组合解析 + 按 dtype 分派的模板实例 +
批次展平单次 launch”，而非每种 dtype 一套算子。
## 1.3 仓内现状与本任务边界

| 仓内资产 | 现状（基线 ea4af87） | 本任务处理 |
| --- | --- | --- |
| `blas/gemm_strided_batched_ex/arch35/` | 完整实现：host 的 `ResolveDtypeCase`（FP16/BF16/FP32/Complex/INT8/FP8 六组 resolver）、`ValidateBasic/ValidateStorage`、`SelectAlgorithm`、`EnsureDefaultWorkspace`；kernel 为 `GEMM_STRIDED_CUBE_KERNEL`（BlockMmad）+ `simt_api` SIMT epilogue | 只读参考；SIMT/BlockMmad 与 FP8 均 arch35 专有，arch22 不可复用 |
| `blas/gemm_strided_batched/arch22/` | 单/复数批量跨步 GEMM：`CheckShape/CheckLayout`、`GemmSb22Cube/Tiny/BatchCube/Vector` 四路径、workspace 容量分组；cgemm 用 `C^T` 映射 + K 交错槽位 | batch 切分、列主序搬运、workspace 分组与复数分解的直接参考 |
| `blas/gemm/arch22/` | FP32 单矩阵流水：`sgemm_arch22_pack_do`(AIV) → `sgemm_arch22_matmul_rows_*`(Cube，四种转置特化) → `sgemm_arch22_accumulate_do`(AIV，`firstK`) → `sgemm_arch22_epilogue_do`(AIV)、`sgemm_arch22_scale_do`、`sgemm_arch22_small_do` | 主计算流水的直接参考 |
| `blas/gemm/arch22/hgemm_host.cpp` / `hgemm_kernel.cpp` | arch22 FP16 单矩阵 GEMM：Cube 模板 `Operand<..., half>` + `Result<T>`（T=half/float）、`hgemm_arch22_product/finish/direct` 流水、`halfOutput` 开关 | H16（half 输出）与 H32（float 输出）的 Cube 模板与写回参考 |
| `include/cann_ops_blas.h` / `test/gemm_strided_batched_ex/` | 声明已存在；测试有 `GemmStridedBatchedExGolden`（当前仅 FLOAT32 走 `cblas_sgemm`）、带 stride 的 `GemmStridedBatchedExParam`、`arch35/` 入口 | 声明不改；golden/param 复用并按 §2.3 扩展，新增 `arch22/` 入口 |

本任务边界：① 不实现 FP8/FP64/Complex-FP64/A≠B，一律 `NOT_SUPPORTED`，不得静默降级；② 不改 `arch35/`
源码与公共头、不新增私有平行 API；③ 不实现 `ALGO1~ALGO7`（允许 `NOT_SUPPORTED`），`ALGO0` 与 `DEFAULT`
同义；④ 不支持任意非连续布局（A/B/C 仅由 ld 与 stride 描述，不用 AutoContiguous/ViewCopy）；⑤ 不做 Device
元素级扫描，A/B 有效性与各批 C 不重叠由调用方保证。两处有意差异（任务书已写明，需评审确认）：非法
`transa/transb` 返回 `INVALID_ENUM`（arch35 的 `ValidateShapeAndOperation` 返回 `INVALID_VALUE`；arch22 的
`aclblasSgemmStridedBatched` 同样返回 `INVALID_ENUM`，本算子与之一致）；alpha/beta 固定为 Host 指针。

# 二、需求分析（required）
## 2.1 接口原型

```cpp
aclblasStatus_t aclblasGemmStridedBatchedEx(
    aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb,
    int m, int n, int k, const void* alpha,
    const void* A, aclDataType Atype, int lda, int64_t strideA,
    const void* B, aclDataType Btype, int ldb, int64_t strideB,
    const void* beta, void* C, aclDataType Ctype, int ldc, int64_t strideC,
    int batchCount, aclblasComputeType_t computeType, aclblasGemmAlgo_t algo);
```

返回值语义同 `include/cann_ops_blas_common.h`（`SUCCESS`/`INVALID_ENUM`/`INVALID_VALUE`/`NOT_SUPPORTED`/
`HANDLE_IS_NULLPTR`/`ALLOC_FAILED`/`EXECUTION_FAILED`/`INTERNAL_ERROR`）；kernel 在 `handle->stream` 上异步执行。
## 2.2 参数说明

| 参数 | 角色 | 类型 | 约束与异常行为 |
| --- | --- | --- | --- |
| handle | 输入 | `aclblasHandle_t` | 携带 stream/workspace（默认 32 MiB，上限 2 GiB）；nullptr → `HANDLE_IS_NULLPTR` |
| transa/transb | 属性 | `aclblasOperation_t` | {N=111, T=112, C=113}；越界 → `INVALID_ENUM` |
| m/n/k/batchCount | 属性 | int | 均 ≥0；负值 → `INVALID_VALUE`；m=0 或 n=0 或 batchCount=0 为 quick return；k=0 只做 `C=beta*C`；INT8 时 k>131071 → `NOT_SUPPORTED` |
| alpha/beta | 输入 | Host 指针 | 类型随组合（FP16/FP32/INT32/COMPLEX64）；nullptr → `INVALID_VALUE`；beta=0 不读 C |
| A/B | 输入 | Device 指针 | 列主序；`op(A)` m×k、`op(B)` k×n；物理 `lda×k`(N)/`lda×m`(T/C)、`ldb×n`(N)/`ldb×k`(T/C)；活跃时 nullptr → `INVALID_VALUE` |
| Atype/Btype/Ctype | 属性 | `aclDataType` | 按 §2.3 搭配；Atype≠Btype 或组合不在表内 → `NOT_SUPPORTED` |
| lda/ldb/ldc | 属性 | int | `lda≥max(1,transa==N?m:k)`、`ldb≥max(1,transb==N?k:n)`、`ldc≥max(1,m)`；低于下界 → `INVALID_VALUE` |
| strideA/strideB/strideC | 属性 | int64_t | 元素个数、支持负值；需读多批 A/B 时 strideA/B≠0；非 no-op 且 batchCount>1 时 strideC≠0；违规 → `INVALID_VALUE`；无上界校验，越界由调用方负责 |
| C | 输出（原地） | Device 指针 | 物理 `ldc×n`，逻辑 m×n；只写逻辑区，padding 与批间间隙不改；活跃时 nullptr → `INVALID_VALUE` |
| computeType / algo | 属性 | 枚举 | computeType 取 16F/16F_PEDANTIC/32F/32F_PEDANTIC/32F_FAST_16F/FAST_16BF/FAST_TF32/32I/32I_PEDANTIC 中与组合匹配者，64F 或不匹配 → `NOT_SUPPORTED`；algo 仅 DEFAULT(=0)/ALGO0(=1) 必支持，ALGO1~7 与越界 → `NOT_SUPPORTED` |
## 2.3 dtype/computeType 支持面（7 类组合）

| 组合 | computeType | Atype/Btype | Ctype | alpha/beta | 累加域 | arch22 实现映射 |
| --- | --- | --- | --- | --- | --- | --- |
| H16 | `COMPUTE_16F(_PEDANTIC)` | FP16/FP16 | FP16 | FP16 | FP16 | Cube half 输入/half 输出，temp FP16 |
| H32 | `COMPUTE_32F(_PEDANTIC)` | FP16/FP16 | FP16 或 FP32 | FP32 | FP32 | Cube half 输入/float 输出，epilogue 按 Ctype 收窄 |
| B32 | `COMPUTE_32F(_PEDANTIC)` | BF16/BF16 | BF16 或 FP32 | FP32 | FP32 | Cube bf16 输入/float 输出 |
| S32 | `COMPUTE_32F(_PEDANTIC/_FAST_16F/_FAST_16BF/_FAST_TF32)` | FP32/FP32 | FP32 | FP32 | FP32 | Cube float 输入/输出，关闭 HF32；`_FAST_*` 按 FP32 语义 |
| I32 | `COMPUTE_32I(_PEDANTIC)` | INT8/INT8 | INT32 | INT32 | INT32 | Cube int8→int32，C0=32，bit-exact |
| I8F | `COMPUTE_32F(_PEDANTIC)` | INT8/INT8 | FP32 | FP32 | INT32 | Cube 输出 int32 temp，epilogue 转 FP32 后合并 |
| C32 | `COMPUTE_32F(_PEDANTIC/_FAST_*)` | COMPLEX64/COMPLEX64 | COMPLEX64 | `aclblasComplex` | FP32（实数化） | 两个实数 Cube GEMM（K 交错 2k 槽位）+ 复数 epilogue |

标量类型由 computeType 唯一确定：`16F*`→FP16，`32I*`→INT32，其余非复数→FP32，复数→`aclblasComplex`（实/虚
各 float32，`sizeof==8`）；标量在 host 侧读入并展开为 tiling 的 float/int32 字段，kernel 不访问 Host 指针。
## 2.4 校验顺序与边界语义

host 侧严格按任务书 §2.5 顺序校验（下表 10 组合并展示其全部检查点，顺序即契约）：

| 步 | 校验 | 返回码 |
| --- | --- | --- |
| 1 | `handle == nullptr` | `HANDLE_IS_NULLPTR` |
| 2 | transa/transb 枚举 | `INVALID_ENUM` |
| 3 | m/n/k/batchCount 非负；lda/ldb/ldc 下界 | `INVALID_VALUE` |
| 4 | dtype/computeType 组合不在 §2.3 表内；algo 不在 {DEFAULT,ALGO0} | `NOT_SUPPORTED` |
| 5 | alpha/beta 为 nullptr | `INVALID_VALUE` |
| 6 | `m==0 \|\| n==0 \|\| batchCount==0` | `SUCCESS`（豁免 stride、指针校验与 kernel 启动） |
| 7 | 非 no-op 且 batchCount>1 时 strideC==0；需读多批 A/B 时 strideA/strideB==0 | `INVALID_VALUE` |
| 8 | A/B/C 按活跃性判空（A/B 仅 `k>0 && alpha≠0` 时必需，C 总必需） | `INVALID_VALUE` |
| 9 | INT8：A/B 地址/lda/ldb/strideA/B 的 4 字节对齐、k≤131071 | `NOT_SUPPORTED` |
| 10 | `k==0`/`alpha==0` → 纯缩放（beta=1 直接 SUCCESS，否则 scale kernel）；其余 → 主计算 | 分支 |

边界语义：m/n/batchCount 为 0 时结构参数（形状、前导维、dtype/computeType、algo）仍先校验，通过后返回
SUCCESS，不校验 stride 冲突（`strideC=0` 亦成功）、不引用 A/B/C、不启动 kernel；`k=0`/`alpha=0` 不引用 A/B，
允许 `strideA/strideB=0`，`beta≠1` 时执行 `C_i=beta*C_i`；`beta=0` 不读 C 旧值；仅写每批逻辑 m×n 区，ldc
padding 列（`m..ldc-1`）与批间 stride 间隙保持原值；负 stride 的每批基址按 `base + (int64_t)i*stride` 计算；
确定性不要求（INT8→INT32 按 bit-exact 判定除外）。
## 2.5 需求拆解

| 编号 | 需求 | 落点 |
| --- | --- | --- |
| R1 | 7 类组合全支持，其余 `NOT_SUPPORTED` | host dtype 解析 + kernel 模板分派（3.2.2/3.2.3） |
| R2 | 任务书一致的校验顺序与返回码 | host 五段式校验（2.4、3.2.2） |
| R3 | stride 元素语义、负值、int64 批次基址 | tiling `int64_t` stride + kernel int64 偏移（3.2.3） |
| R4 | batch 展平、少 launch、AIC/AIV 分工 | 单次 launch 的 (batch×tile) job 循环（3.2.3） |
| R5 | workspace 布局、容量检查、`ALLOC_FAILED` | `WorkspaceSize` + `EnsureDefaultWorkspace`（3.2.4） |
| R6 | alpha/beta epilogue、beta=0 不读 C、padding 保护 | AIV epilogue（3.2.3） |
| R7 | `k=0`/`alpha=0` 纯缩放、quick return | scale kernel + 入口短路（3.2.5） |
| R8 | 小 shape vector 路径与阈值 | tiny/vector 路径（3.2.3） |
| R9 | 1000 精度 + 200 性能用例、7 类 golden | 测试设计（7.3） |
| R10 | 性能 ≤1.25×GPU kernel、warmup 5 + 10 样本 | 性能标准与优化点（7.2） |

# 三、详细设计（required）
## 3.1 算子分析
### 3.1.1 数学公式

```text
C_out_i[r][c] = alpha * Σ_{p=0}^{k-1} op(A_i)[r][p] * op(B_i)[p][c] + beta * C_in_i[r][c]
                r ∈ [0,m), c ∈ [0,n), i ∈ [0,batchCount)
A_i = A + i*strideA,  B_i = B + i*strideB,  C_i = C + i*strideC   （单位：元素个数）
```

`op(X)=X`(N)、`Xᵀ`(T)、`Xᴴ`(C)，实数域 T 与 C 等价；trans=N 时 A 为 `lda×k`、B 为 `ldb×n`，trans=T/C 时 A 为
`lda×m`、B 为 `ldb×k`，C 恒为 `ldc×n`（逻辑区 m×n）。
### 3.1.2 复数与整数计算口径

**COMPLEX64** 按 `(a+bi)(c+di)=(ac−bd)+(ad+bc)i` 实数化。若把 `ac` 与 `bd` 拆成两次独立实数 GEMM 再相减，
两个 O(k) 量级结果各自在 FP32 舍入后相减得到 O(√k) 结果，相对误差会被放大约一个数量级；因此采用 **K 交错
槽位**：槽位 `2q` 承载第 q 列实部平面、`2q+1` 承载虚部平面，两个 GEMM 归约维均为 2k，相消项进入同一条
Cube 累加链：

```text
L (n×2k)  : L[j][2q]=Br(j,q),  L[j][2q+1]=Bi(j,q)
R1(2k×m)  : R1[2q][i]=Ar(q,i), R1[2q+1][i]=−Ai(q,i)   →  L*R1 = Re(C^T)
R2(2k×m)  : R2[2q][i]=Ai(q,i), R2[2q+1][i]= Ar(q,i)   →  L*R2 = Im(C^T)
```

结构与 `blas/gemm_strided_batched/arch22/cgemm_strided_batched_*` 一致；epilogue 按复数 alpha/beta 合并：
`C'_r=αr·Pr−αi·Pi+βr·Cr−βi·Ci`、`C'_i=αi·Pr+αr·Pi+βi·Cr+βr·Ci`。`OP_C` 的共轭以“打包时对虚部取负”表达，
`OP_T` 不变，故复数下 C 与 T 可区分。**INT8** 的 I32 组合累加域为 INT32，乘积 |a·b|≤128×128，故
`k ≤ ⌊INT32_MAX/(128×128)⌋ = 131071`（与 arch35 `MAX_INT8_K_WITH_I32_ACCUMULATION` 同值）；I8F 沿用同一
INT32 累加、epilogue 转 FP32 后合并；两者均要求 A/B 每批地址、lda/ldb、strideA/B 4 字节对齐以匹配 INT8 的
32 位搬运粒度。`COMPUTE_32F_FAST_16F/_FAST_16BF/_FAST_TF32` 在 arch22 按 FP32 语义实现（不做低精度快速
路径），精度不低于 `COMPUTE_32F`；`_PEDANTIC` 与基础变体走同一实现。
### 3.1.3 访存与开销分析

列主序与 Ascend C ND Matmul 的行主序相反，沿用仓内做法做**列主序→行主视角映射**：计算
`C^T = op(B)^T * op(A)^T`，于是 C 的一列（列主序连续）恰为 temp 的一行（行主序连续），epilogue 可按“一整列
连续读 temp、连续写 C”组织，不做全矩阵转置。Matmul 的 GM 操作数没有 leading-dimension 参数（
`blas/gemm/arch22/gemm_host.cpp` 注释明确），故 `lda>m`、`ldb>k` 等带 padding 的布局必须先 pack 到紧凑 workspace（pm×pk /
pn×pk，`pm/pn` 按 16、`pk` 按 8 个 float 对齐，尾部补零），仅操作数紧凑时才零拷贝直送 Cube。主要开销为每批
每阶段一次 launch 的 Host 提交开销（小 shape 大 batch 时主导）、pack 额外读写、尾块与 padding 空转，对应
手段是批次展平、零拷贝快路径、tile 与尾块对齐。负 stride 使批次基址非单调，沿用 `uint64_t` 偏移会回绕，故
新实现 stride 字段一律 `int64_t`（arch22 既有 Sgemm/Cgemm 在 host 侧直接拒绝负 stride，本算子不沿用）。
## 3.2 算子实现
### 3.2.1 实现方案

主方案：**列主序→C^T 视角 + AIC Cube 主计算 + AIV pack/epilogue + 按 dtype 分派的模板实例 +
(batch×tile) 展平单次 launch**，代码全部落在新增 `blas/gemm_strided_batched_ex/arch22/`。

```mermaid
flowchart TD
    A["aclblasGemmStridedBatchedEx"] --> B["host：按 §2.4 顺序校验"]
    B -->|quick return| OK["SUCCESS，不启 kernel"]
    B --> C{"dtype 组合"}
    C -->|不支持| NS["NOT_SUPPORTED"]
    C -->|"k=0 或 alpha=0"| S["AIV scale：C = beta*C"]
    C -->|COMPLEX64| X["pack 复数槽位 L/R1/R2"]
    C -->|"实数 / INT8"| P["pack A/B 到 pm×pk / pn×pk"]
    X --> G1["Cube GEMM ×2：L*R1、L*R2"]
    P --> G2["Cube GEMM：batch×tile 展平，按 dtype 实例"]
    G1 --> E1["AIV 复数 epilogue：alpha/beta 合并实虚部"]
    G2 --> E2["AIV epilogue：alpha*temp + beta*C，beta=0 不读 C，只写逻辑 m×n"]
    E1 --> W["写回 C，ldc padding 不动"]
    E2 --> W
    S --> W
    W --> OK2["返回 SUCCESS，stream 异步"]
```
### 3.2.2 host 侧设计（新增 `gemm_strided_batched_ex_host.cpp`）

职责：入口校验、dtype/computeType/algo 解析、路径选择、tiling 构造、workspace 规划与 launch。

1. **dtype 解析与标量读取**：沿用 arch35 的 resolver 结构（`ResolveFp16Case/ResolveBf16Case/ResolveFp32Case/
   ResolveComplexCase/ResolveInt8Case` 依次试探），arch22 的 `GemmStridedBatchedExDtypeCase` 只保留 8 个有效
   值（FP16_F16、FP16_F32、BF16_BF16、BF16_F32、FP32_F32、INT8_I32、INT8_F32、COMPLEX32_F32）与 `INVALID`，
   FP8 分支不进入；判据同 arch35（FP16：C=FP16 且 compute∈{16F,32F}，或 C=FP32 且 compute=32F；BF16：
   compute=32F；INT8：C=INT32&32I 或 C=FP32&32F；COMPLEX64：三处均 COMPLEX64 且 compute∈{32F,FAST_*}）。
   标量按 `SCALAR_F16`（`HalfToFloat`）/`_I32`/`_F32`/复数四分量读入 tiling，`alpha==0`/`beta==0`/`beta==1` 按组合判定。
2. **校验划分**：`ValidateBasic`（handle/枚举/形状/前导维/dtype/algo/标量指针）→ 入口判 quick return →
   `ValidateStorage`（stride 规则 → 指针活跃性 → INT8 对齐与 k 上限），顺序严格对应 §2.4。
3. **algo 策略**：`DEFAULT/ALGO0` → 统一 balanced 实现（无 per-algo kernel），其余直接 `NOT_SUPPORTED`。
4. **Tiling**（POD，host/kernel 共用头，按值传入 kernel）：逻辑 m/n/k/lda/ldb/ldc、batchCount、
   `int64_t strideA/B/C`、转置标志（实数路径 C≡T、复数路径区分）、dtypeCase、scalarKind、alpha/beta 四分量、
   pm/pn/pk、baseM/baseN/baseK、mBlocks/nBlocks、totalTasks、usedCoreNum、splitK/parts、`firstK`、workspace
   各段偏移与 batch 步长；内部维度交换：`tiling.m=逻辑n、tiling.n=逻辑m、tiling.k=k、tiling.lda=ldb、tiling.ldb=lda`。
5. **分核与 launch 形态**：`GetAicCoreCount()`/`GetAivCoreCount()`，任一为 0 返回 `INTERNAL_ERROR`；Cube
   网格 `min(aicCoreNum, mBlocks*nBlocks*batchCount)`，AIV 网格 `min(aivCoreNum, n*batchCount)`，job 编号确定性
   展平。workspace 预算内（本设计取展平上限 1 GiB，待实测标定）整通调用只下发 pack + GEMM(+accumulate) +
   epilogue 共 2~3 次 launch；超预算或 batchCount 极大时按 batch 分组多轮下发（沿用 `RunStridedBatchGroups`
   容量分组思路），轮内仍是单次 launch。各阶段在同一 `handle->stream` 顺序提交，workspace 复用由 stream 序
   保证，host 不做同步。
### 3.2.3 kernel 侧设计（新增 `_kernel.cpp/.h` + `_tiling_data.h`）

**模板分派**：按 dtypeCase 实例化不同 `MatmulImpl` 组合，同一份源码用宏/`if constexpr` 展开（与 arch35 用宏
枚举 `GEMM_STRIDED_CUBE_KERNEL` 同构，但 arch22 用 Ascend C `Matmul`/`MatmulImpl` 而非 BlockMmad）：

| dtypeCase | MatmulImpl 输入 → 输出 | 累加 | epilogue |
| --- | --- | --- | --- |
| FP16_F16 | half/half → half | FP16 | FP16 域 `alpha*P+beta*C`，落 FP16 |
| FP16_F32 | half/half → float | FP32 | FP32 合并后按 Ctype 收窄（FP16/FP32） |
| BF16_BF16 / BF16_F32 | bf16/bf16 → float | FP32 | 同上，收窄到 BF16/FP32 |
| FP32_F32 | float/float → float | FP32 | 关闭 HF32（`SetHF32(false)`），FP32 合并 |
| INT8_I32 / INT8_F32 | int8/int8 → int32 | INT32（C0=32） | I32 直接 int32 合并；I8F 转 FP32 后合并 |
| COMPLEX32_F32 | float（槽位）/float | FP32 | 复数合并（3.1.2），实/虚分平面读写 |

**Cube 主循环**（复用 `gemm_kernel.cpp` 的 rows 流水）：`SetOrgShape/SetSingleShape/SetTensorA/SetTensorB/
IterateAll`；K 超过单链上界（`kMaxK`/`kRowsShape` 的 1024 或按 baseK 分组）时循环
`IterateAll(out, enAtomic=startK!=0)` 原子累加，`firstK=1` 首次覆盖写、后续累加（对应
`sgemm_arch22_accumulate_do` 的 `firstK` 语义）。tile 建议 baseM×baseN=128×128、baseK=64（FP32/FP16/BF16），
INT8 取 128×128×32（C0=32），小 shape 退 64×64/32×32（待实测标定）；尾块以
`SetSingleShape(实际m,实际n,实际k)` 处理，不越界。

**批次展平**：`job = batch*mBlocks*nBlocks + row*nBlocks + col`，`for (job=blockIdx; job<total; job+=blockNum)`；
每批基址 `ag[batch*strideA]`、`bg[batch*strideB]`、`cg[batch*strideC]`（int64），故“大 batch 小矩阵”与“小
batch 大矩阵”共用同一 kernel 与网格计算方式，避免每批一次 launch。AIC 执行 Cube、AIV 执行 pack 与 epilogue，
两阶段以 stream 顺序 + workspace 分区解耦。

**pack kernel（AIV）**：对每个 (batch, 存储列) 做连续 burst 读 + 对齐写，把列主序 A/B 转成紧凑 pm×pk /
pn×pk（`pm/pn` align16、`pk` align8），尾块补零；`trans=T/C` 时按 `(q,row)` 读物理列，不做整矩阵转置。参考
`PackPlaneRows/PackOperands` 的 `DataCopyPad` 用法（一次 2D DMA 搬多列，UB 行按 32B 对齐）。

**复数 split/run**：复数元素在 GM 中是 `re,im` 相邻两个 float，一条存储列本身即一对交错槽位，打包只做
符号/交换/拆分：`[re,±im]` 与 `[±im,re]`；`op(B)=N` 时 B 列天然是 `[re,im]` 槽位，可零拷贝直送 GEMM（行步长
`2*ldb`）；`op(A)=C` 时共轭抵消槽位取负，R1 可直接用原始 A（行步长 `2*lda`）；两条快路径与
`cgemm_strided_batched` 一致。

**epilogue kernel（AIV）**：按“输出列×batch”分配 job，每列以 `DataCopyPad` 读 temp 的 m 个逻辑元素、读 C 的
m 个逻辑元素（`beta!=0` 时），`Muls(out,temp,alpha)`、`Muls(c,c,beta)`、`Add` 后写回
`C[(int64_t)batch*strideC + col*ldc + row]`。必须保证：`beta==0` 完全不读 C；只写 m 个逻辑元素
（`copyParams{1, m*size, 0,0,0}`），padding 与批间间隙不动；偏移用 int64，负 stride 同样成立；INT8/I8F/FP16
按上表在各自精度域合并后转换。**小 shape vector 路径**：`m*n*k ≤ 4096`（或 m,n,k≤16，与
`sgemm_arch22_small_do` 入口阈值同族）且输出可整列驻留 UB 时，AIV 直接按列 FMA 累加并在同一 kernel 内完成
alpha/beta 合并，省去 pack 与两次 launch；阈值是容量判断而非 case 边界，需 910B3 实测后冻结（待实测）。
超过阈值必须走 Cube，不得退回 CPU/cblas 或 arch35 二进制。
### 3.2.4 workspace 设计

由 handle 管理、跨调用复用（`EnsureDefaultWorkspace`/`GetEffectiveWorkspace`），按 512B 对齐分段：

```text
实数（每 batch 槽）：packA=align8(pm*pk)、packB=align8(pn*pk)（输入元素）；
                    product=align8(pm*pn)（Cube temp，float/int32）；accum=align8(pm*pn)（仅 split-K）
复数（每 batch 槽）：L(2k×n) + R1(2k×m) + R2(2k×m) + Pr(align128(m)×n) + Pi(align128(m)×n) 个 float
普通 epilogue 需 batchCount*pm*pn*sizeof(float)（与 arch35 README 的 batchCount*m*n*sizeof(float)（×splitK）同族）
```

所有乘法用 64 位 `CheckedMultiply`/`CheckedSignedMultiply`，溢出返回 `INVALID_VALUE`；需求字节数超
`ACLBLAS_MAX_WORKSPACE_SIZE`（2 GiB）或分配失败返回 `ALLOC_FAILED`（与 arch35 `PrepareCubeOutput`/README
口径一致）。展平形态按 batch 分配槽位，分组形态只分配当前轮槽位并在轮间复用；`alpha==1 && beta==0` 且布局
紧凑时走直写 C 快路径，product/accum 段不分配。
### 3.2.5 边界路径

| 场景 | 行为 |
| --- | --- |
| m=0 / n=0 / batchCount=0 | quick return SUCCESS，不引用指针、不启动 kernel |
| k=0 或 alpha=0 | beta=1 → 位精确 no-op 直接 SUCCESS；beta=0 → AIV scale 按列 `Duplicate(0)`；其他 beta → AIV scale 按列 `Muls(beta)` 读改写；均只覆盖 m×n 逻辑区且不读 A/B |
| beta=0（常规路径） | epilogue 跳过 C 读取；`ldc>m` 时按列写，padding 保持原值 |
| beta=1 | epilogue 执行 `alpha*P + C_old`，必须读 C |
| strideA/strideB=0 | 仅 k=0/alpha=0 时合法；kernel 自然退化为复用 batch0 基址 |
| 负 stride / batchCount=1 且 strideC=0 | 基址 int64 递减；单批偏移为 0，合法 |
| INT8 对齐不满足 / k>131071 | host 判定 `NOT_SUPPORTED`，不进 kernel |
| ldc padding | 只写 m 个逻辑元素；测试以哨兵值逐字节校验 |
### 3.2.6 代码组织与依赖

| 文件 | 状态 | 职责 |
| --- | --- | --- |
| `arch22/gemm_strided_batched_ex_host.cpp` | 新增 | 按 §2.4 顺序的 10 组校验、dtype/algo 解析、路径选择、tiling、workspace、launch |
| `arch22/gemm_strided_batched_ex_kernel.cpp` / `.h` | 新增 | pack / Cube GEMM（按 dtype 模板）/ accumulate / epilogue / scale / 复数 split·run；launcher 声明供 host 与 kernel 两 TU 共用 |
| `arch22/gemm_strided_batched_ex_tiling_data.h` | 新增 | POD tiling、dtypeCase/scalarKind 枚举（两侧字节布局一致） |
| `blas/gemm_strided_batched_ex/README.md` | 修改 | 补 A2/A3 产品条目、arch22 dtype/computeType/algo 支持面与 workspace 口径 |
| `test/gemm_strided_batched_ex/arch22/gemm_strided_batched_ex_test.cpp` | 新增 | CSV 驱动 GTest、哨兵 padding 校验、`[PERF]` 打印 |
| `test/gemm_strided_batched_ex/arch22/gemm_strided_batched_ex_test.csv` | 新增 | 1000 精度 + 200 性能用例 |
| `test/gemm_strided_batched_ex/arch22/gemm_strided_batched_ex_npu_wrapper.h` | 新增 | Host→Device 缓冲搬运封装（参考 arch35 wrapper） |
| `test/.../gemm_strided_batched_ex_golden.h` / `..._param.h` | 修改 / 复用 | golden 按 7 类组合扩展（7.3）；param 已有 stride 解析直接复用 |

构建与依赖：`blas/CMakeLists.txt` 与 `cmake/test.cmake` 按 `SOC_ARCH_DIRS` 自动收集 `arch22/*.cpp`（同名文件
与根目录版本互斥规则已存在），新增目录无需改 CMake；`cmake/asc_devkit_version.cmake` 的 `TENSOR_API_OPS`
只对 arch35 生效，arch22 不引入 tensor_api/arch35 helper。复用
`blas/common/helper/aclblas_handle_internal.h`（handle/stream/workspace）、`host_utils.h`
（`GetAicCoreCount`/`GetAivCoreCount`、`EnsureDefaultWorkspace`）、`dtype_cast.h`（`HalfToFloat`/
`Bf16ToFloat`）、`log/log.h`，以及 `blas/gemm_strided_batched/arch22/gemm_strided_batched_fp32.h` 的
`GemmSbFp32::Fma`（与 `blas/gemm_ex/arch22` 既有做法一致）。编译入口：
`bash build.sh --ops=gemm_strided_batched_ex --soc=ascend910b3`（A3 用 `--soc=ascend910_93`）。

# 四、支持硬件

| 产品 | 架构路径 | 本任务状态 |
| --- | --- | --- |
| Atlas 800T A2（910B3） | `arch22` / `dav-2201` | 实现目标；精度与性能自验设备 |
| Atlas A2 训练/推理系列 | `arch22` | 实现目标 |
| Atlas A3 训练/推理系列（910_93） | `arch22` | 实现目标 |
| Ascend 950PR / 950DT | `arch35` / `DAV-3510` | 保留现有实现，本任务不修改 |

环境：CANN 9.1.0 + Ascend C 基础 API；golden 三方件为 Netlib BLAS 3.10.0（cblas）。自验证只需覆盖一种款型，
精度建议 910B3 或 A3，性能固定 910B3。

# 五、算子约束限制

1. 仅支持 §2.3 的 7 类组合；FP8/FP64/Complex128/A≠B/`Ctype` 与 `computeType` 不匹配一律 `NOT_SUPPORTED`；
2. 仅 `DEFAULT`/`ALGO0`，`ALGO1~ALGO7` 返回 `NOT_SUPPORTED`；
3. A/B/C 为 Device 内存、alpha/beta 为 Host 内存；列主序，仅 lda/ldb/ldc + stride 描述的子矩阵；
4. C 原地覆写；各批 C 逻辑区不得重叠；C 可写、A/B 可读且区域不重叠由调用方保证；
5. INT8 组合要求 A/B 每批地址、lda/ldb、strideA/strideB 4 字节对齐且 k≤131071；
6. `beta=0` 不读 C；`k=0`/`alpha=0` 不引用 A/B；非 no-op 且 batchCount>1 时 strideC=0 必须报错；
7. 确定性不要求（INT8→INT32 bit-exact 判定除外）；stride 无上界强制校验，实现只做 64 位溢出保护；
8. CANN 9.1.0 为验收环境，其他版本需单独验证；不引入 tensor_api/devkit 新依赖。

# 六、特性交叉分析

| 交叉项 | 设计结论 |
| --- | --- |
| transa/transb × 实数 | 9 种组合等价为 4 种（C≡T）；kernel 按“左/右是否转置”选 4 个 Matmul 特化 |
| transa/transb × 复数 | C 与 T 结果不同（共轭敏感），打包时对虚部取负实现 C；用例须含 C/T 可区分场景 |
| dtype × computeType | 合法搭配见 §2.3；交叉非法（如 INT32 输出配 32F）→ `NOT_SUPPORTED` |
| dtype × 累加域 | H16=FP16；H32/B32/S32/I8F=FP32；I32=INT32；C32=FP32 实数化；`_FAST_*` 按 FP32 |
| batchCount × stride | batchCount=1 允许 strideC=0；>1 且非 no-op 时 strideC≠0；strideA/B=0 仅 k=0/alpha=0 合法 |
| 负 stride × 地址 | int64 计算每批基址，支持递减批次；越界责任在调用方 |
| alpha/beta × C 读写 | beta=0 不读 C；alpha=0 不读 A/B；两者成立且 beta=1 为位精确 no-op |
| ld padding × 输出 | 只写 m×n 逻辑区；`ldc>m` 与 strideC>ldc·n 的间隙均不动，测试以哨兵逐字节校验 |
| quick return × 指针 | m/n/batchCount 为 0 时豁免 stride 冲突与 A/B/C 判空，不启动 kernel |
| INT8 × k 上限 / 对齐 | k>131071 与对齐不满足均在 host 层 `NOT_SUPPORTED`；131071 为正向边界 |
| FP16 组合 × computeType | 16F 与 32F 输出同一 Ctype 时精度差异须落在各自阈值内 |
| 小 shape × 路径 | `m*n*k≤4096` 走 AIV 直算，其余 Cube；阈值不按 case 名特判 |

# 七、可维可测分析（required）
## 7.1 精度标准

按输出 C 的类型取档（`computeType` 只影响累加域），逐元素 `|actual-golden| ≤ atol + rtol*|golden|`：

| 数据类型 | rtol | atol | required_matched_ratio | max_abs_error_limit |
| --- | --- | --- | --- | --- |
| FLOAT16 | 2^-10 | 2^-10 | 0.99 | 1e-1 或 32×ULP |
| BFLOAT16 | 2^-7 | 2^-7 | 0.99 | 1e-1 或 32×ULP |
| FLOAT32 | 2^-13 | 2^-13 | 0.99 | 1e-2 或 32×ULP |
| COMPLEX64 | 按 FLOAT32 实/虚分量分别判定 | 同左 | 0.99 | 1e-2 或 32×ULP |
| INT8→INT32 | bit-exact（`actual==golden`，`max_abs_error==0`） | — | 1.0 | 0 |

用例通过 = `matched_ratio ≥ 0.99` 且 `max_abs_error ≤ max_abs_error_limit`；只比较每批 C 的 m×n 逻辑块，
ldc padding 不参与比对且须保持哨兵值；golden 按 float64 真值累加（复数 complex128、INT8 int32 精确）后按输出
dtype 收窄，不得先量化再算。Inf/NaN 不套用有限值公式：同为 NaN、同为同号 Inf、或一方 NaN 一方 ±Inf 视为
等效；有限值与 Inf/NaN 互配判失败；非有限元素不计入 matched_ratio 与 max_abs_error，单独统计总数与通过数。
随包 CSV 的 fill 词表暂无 Inf/NaN token，故该场景仅在补充用例中覆盖（7.3）。
## 7.2 性能标准

| 项目 | 口径 |
| --- | --- |
| 设备 / 采集 | Atlas 800T A2（910B3）；`msprof op` 单算子 kernel `Task Duration(us)`，按 `OPPROF_*/OpBasicInfo.csv` kernel 名统计 |
| 采样 | warmup 5 次不计入，其后连续 10 次有效样本算术平均；非 SUCCESS 样本剔除并记录原因 |
| 正式判据 | `NpuAvgUs ≤ 1.25 × GpuKernelUs`（达 GPU 标杆 0.8 倍以上），GPU 侧同为 kernel-only |
| 性能子集 | 200 条，按 dtype×规模档分层（small ≤64 KiB / medium ≤2 MiB / large >2 MiB），覆盖 N/N、N/T、T/N、T/T（复数含 C），剔除 0 维用例 |
| 交叉验证 | GTest `[PERF] case=… avg_us=…`（`aclrtEvent` 夹 10 次，含下发开销），仅趋势参考，不作正式判据 |

性能设计要点（均为验收目标，实测数据待补）：① batch×tile 展平把每批 2~3 次 launch 降为整通调用 2~3 次；
② `alpha==1 && beta==0 && ldc==m && 操作数紧凑` 时 Cube 直写 C，省 epilogue 与 temp；③ `transb=N && ldb==k`
（或 `transa=N && lda==m`）时零拷贝直送 Cube，省一段 pack；④ `COMPUTE_16F` 的 half 输入/half 输出通路免类型
转换；⑤ workspace 跨调用复用、分组形态按需分配；⑥ 小 shape 走 AIV 直算，避免 Cube 启动与 pack 固定开销。
## 7.3 测试覆盖设计

测试落 `test/gemm_strided_batched_ex/arch22/`，复用 `test/gemm_strided_batched_ex/` 的 param/golden 与 CSV
加载框架（`CMakeLists.txt` 的 `ops_blas_add_gtest_tests` 按 SOC 收集 arch 目录）。现有
`GemmStridedBatchedExGolden` 只支持 FLOAT32 走 `cblas_sgemm` 再量化，需扩展为按 dtypeCase 分派 7 类实现，
逐批按 `A + i*strideA` 等定位（含负 stride），`k=0`/`alpha=0` 只做 `beta*C` 且不引用 A/B：

| 组合 | golden 实现要求 |
| --- | --- |
| H16/H32/B32/S32 | 列主序 double 累加（`cblas_dgemm` 或等价循环）后按 Ctype 收窄，不得用 FP32 累加 |
| I32 | int32 精确累加，全量 bit-exact |
| I8F | int32 精确累加后转 double 乘 alpha 加 beta*C，再收窄 FP32 |
| C32 | complex128 累加 `(a+bi)(c+di)`，实/虚分别比对，OP_C 取共轭 |

随包共 1200 条（1000 精度 + 200 性能，`gen_csv.py` 固定种子 `SEED_BASE=20260000`）：

| 类别 | 条数 | 覆盖重点 |
| --- | --- | --- |
| L0 基础 | 324 | 16 种 A/B/C/computeType 组合（含 FP64/FP8/COMPLEX128 负向）× trans × algo × batch 形态 × 小尺寸 |
| PW 主覆盖 | 631 | 7 类组合的尺寸扫描 × trans × stride（紧凑/间隔/负值/0）× alpha/beta × fill |
| ED 边界 | 45 | m/n/k=0、m1n1k1、4096、k=131071/131072、batchCount=0/128、k=0/alpha=0 时 strideA/B=0、非 no-op 时 strideC=0、空 alpha/A/B/beta/C、dtype 不匹配、ld/负维度 |
| PF 性能 | 200 | 9 种代表性组合 × batchCount(1/4/8/16/32) × 规模分层 |

补充用例（开发者自加，不计入随包统计）：Inf/NaN 输入（含 `beta=0` 且 C 为 NaN、`alpha=0` 且 A/B 为 NaN）、
复数 C/T 可区分、负 stride 批次递减、INT8 对齐满足/不满足、`COMPUTE_16F` 与 `COMPUTE_32F` 同 Ctype 精度差异、
ldc padding 哨兵保持、float 极端值（`GemmSbFp32::Fma` 触发场景）。判定流程：CSV→GTest→分配 Device 缓冲并填
哨兵→调用→同步→按批比对逻辑区→逐字节校验 padding→输出 PASS/FAIL 与 maxAbsErr/matched_ratio；负向用例只判
返回码（`expect_result`）。
## 7.4 兼容性分析

- 接口：`include/cann_ops_blas.h` 不改签名，A2/A3 与 950PR 共用；不退化为私有平行 API；
- 架构并存：按 SoC 编译期选 `arch22`/`arch35`，本任务只新增 `arch22/`，不改 `arch35/` 源码与测试；
- 与同族算子一致性：非法 trans 返回 `INVALID_ENUM` 与 arch22 `aclblasSgemmStridedBatched` 一致
  （`aclblasCgemmStridedBatched` 将其并入 `INVALID_VALUE`，属既有差异，不在本任务修正范围）；
- README 分列“平台支持”与“dtype 支持面”，避免把 arch35 的 FP8 能力写成 A2/A3 支持；
- 无 fallback：不调用 cblas/CPU/参考实现/arch35 二进制生成结果，未支持条件必须 fail loud。
## 7.5 需求与证据追踪

| 需求 | 设计落点 | 验收证据 |
| --- | --- | --- |
| R1 7 类组合 / 其余 NOT_SUPPORTED | 3.2.2 dtype 解析、3.2.3 分派表 | 7 类正向 PASS；FP8/FP64/Complex128/A≠B/INT32+32F 负向返回码 |
| R2 校验顺序与返回码 | 2.4、3.2.2 | ED 负向 45 条逐条返回码比对 |
| R3 stride/负值/int64 | 3.1.3、3.2.3 | stride 为 0/负/间隔的用例；负 stride 批次地址校验 |
| R4 展平与 launch 数；R5 workspace | 3.2.2-5、3.2.3、3.2.4 | 大 batch 小 shape 性能样本与 launch 次数日志；workspace 上限/分组切换用例与返回码 |
| R6 epilogue / padding 保护 | 3.2.3、3.2.5 | padding 哨兵逐字节校验；beta=0 不读 C |
| R7 k=0/alpha=0/quick return；R8 小 shape | 2.4、3.2.3、3.2.5 | ED 用例 + 补充 no-op/小 shape 精度与性能样本 |
| R9 1000+200 用例与 golden | 7.3 | `verify_accuracy.py` 退出码 0；`verify_performance.py` 结果表 |
| R10 性能判据 | 7.2 | `msprof op` Task Duration 与 `gpu_baseline.csv` 逐条对比（待实测） |

# 待确认项（需人工/评审冻结）

1. **H16 累加域**：任务书 §2.1 述 `COMPUTE_16F` 为 FP16 累加而 §3.2 只按输出 dtype 分档；本设计采 FP16 累加，若大 k 实测 `matched_ratio` 不达标需确认是否允许改用 FP32 累加。
2. **路径阈值**：小 shape 阈值 `m*n*k≤4096`、展平上限 1 GiB、Cube tile（128×128×64 / INT8 128×128×32）为设计值，须在 910B3 实测后冻结并回填。
3. **校验顺序差异**：arch35 先判形状后判枚举且枚举非法返回 `INVALID_VALUE`，本设计按任务书 §2.5 先判枚举并返回 `INVALID_ENUM`，需确认该差异是有意约定。
4. **测试包组合口径**：随包 CSV 含 16 种组合，其中 FP16→INT32(16F)、BF16×FP16、FP64、FP8、COMPLEX128 应期望 `NOT_SUPPORTED`，实现前需核对 `expect_result` 与 §2.3 一致。
5. **GPU 基线来源**：随包 `gpu_baseline.csv` 头部已注明 `device=NVIDIA A100-SXM4-80GB`、`library=cuBLAS 12.8`、`warmup=5`、`statistic=mean of 10 valid samples`，但未含驱动/时钟元数据；正式性能验收前仍需任务方确认基线设备与采样口径（kernel-only `gpu_ms`）。
6. **workspace 返回码**：任务书 §2.5 未单列 workspace 不足的返回码，本设计按 arch35 README 口径返回 `ALLOC_FAILED`，需评审确认。
7. **ldc padding“行”语义**：任务书称“padding 列与行”，本设计实现为 ldc 列尾 padding（`m..ldc-1`）与批间 stride 间隙两类；若测试包按其它定义构造哨兵需对齐。
8. **BF16/INT8 仓内先例**：arch22 仓内目前只有 FP32/FP16/COMPLEX64 GEMM，没有 BF16、INT8 的 Cube GEMM 实现（arch35 的 `gemm_strided_batched_ex` 用 BlockMmad + 模板类型）。BF16/INT8 模板、C0 取值与 tile 应在 910B3 上先做最小 Matmul 探针验证，再冻结 §2.3 的累加域与 §3.2.3 的 tile 取值。

# 参考资料

1. `CANN训练营港科广-aclblasGemmStridedBatchedEx算子开发（A2A3）/aclblasGemmStridedBatchedEx_AtlasA2_A3_task_doc.md`（任务书）与同目录 `test_cases/README.md`
2. [ops-blas](https://gitcode.com/cann/ops-blas)（基线 `ea4af87`）：`blas/gemm_strided_batched_ex/arch35/`、
   `blas/gemm_strided_batched/arch22/`、`blas/gemm/arch22/`、`test/gemm_strided_batched_ex/`
3. [社区任务设计模板](https://gitcode.com/cann/cann-competitions/blob/master/04_tasks/01_community-task-2026/resources/design_template.md)
4. [生态算子开源精度标准](https://gitcode.com/cann/opbase/blob/28a1ce52ae856353589841226a0002af73314a6b/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)
5. [cuBLAS cublasGemmStridedBatchedEx](https://docs.nvidia.com/cuda/cublas/index.html#cublasgemmstridedbatchedex)、
   Netlib BLAS 3.10.0 `sgemm.f` / `cgemm.f`
