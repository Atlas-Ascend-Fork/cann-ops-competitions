# 一、需求背景

## 1.1 需求来源

10 月社区任务要求在 Atlas A2/A3 上通过 Ascend C 实现 `aclblasGemmBatchedEx`，以同一个 BLAS 调用处理尺寸相同、地址可独立分配的多对矩阵。功能对标 cuBLAS，精度以 Netlib BLAS 3.10.0 为准。本文依据任务包内 `aclblasGemmBatchedEx_A2_task_doc.md` 及 `test_cases/`；归档 SHA-256 为 `a46f326502f9b8a8abc39865e20331117b8a82893ffbb1b219df4b6e63f4c38b`。[任务详情](https://www.hiascend.com/activities/task-center/details/d945b8eabdc44fa98939d23f5cef0517) · [任务书与测试附件](https://www.hiascend.com/p/resource/202610/ce754b8845084306b84305ac68a84a5b.zip)

## 1.2 背景介绍

### 1.2.1 aclblasGemmBatchedEx 算子实现优化

ops-blas 固定提交 `88b052e9c60e4b69fc48ec58fe4e728d819aa109` 已包含公用声明、arch22 实现和 arch35 实现。arch22 在 handle 绑定的 stream 上直接下发内核，入口不经 ACLNN、TBE 或图引擎，因此无 TBE 实现文件、op-info 或图算子注册项。设计沿用现有调用链，拟完善 Device 标量退化分支的访问边界、窄字段搬运的回退条件及逐用例验收记录。[公用声明](https://gitcode.com/cann/ops-blas/blob/88b052e9c60e4b69fc48ec58fe4e728d819aa109/include/cann_ops_blas.h) · [arch22 Host 入口](https://gitcode.com/cann/ops-blas/blob/88b052e9c60e4b69fc48ec58fe4e728d819aa109/blas/gemm_batched_ex/arch22/gemm_batched_ex_host.cpp)

### 1.2.2 标杆算子现状分析

#### 1.2.2.1 数据类型和数据格式

cuBLAS 的 Ex 接口分别描述 A、B、C 的存储类型和计算类型。各批共享转置、维度、leading dimension、两个系数、类型和算法。每个输入输出矩阵采用列主序，设备端的三个地址表各有 `batchCount` 项；C 的各批写区必须独立。任务只要求对齐本产品声明支持的组合。[cuBLAS 12.5 GemmBatchedEx](https://docs.nvidia.com/cuda/archive/12.5.0/cublas/index.html#cublasgemmbatchedex)

| 产品或用例 | A、B → C | 计算类型与系数 | 设计处理 |
| --- | --- | --- | --- |
| A2/A3 正向 | FP32、FP32 → FP32 | `ACLBLAS_COMPUTE_32F`；alpha、beta 均为 FP32 | 唯一支持组合，算法 `ACLBLAS_GEMM_DEFAULT` |
| 950 声明的半精度组合 | FP16、FP16 → FP16（16F 或 32F 计算）；BF16、BF16 → BF16（32F） | 该版本 README 规定标量均按 float 传入 | 共用 ABI；在 arch22 返回 `ACLBLAS_STATUS_NOT_SUPPORTED` |
| 950 声明的 FP8 组合 | A、B 分别从 E4M3FN、E5M2 中选取，四种有序组合均输出 FP16 | 32F 计算、float 标量 | arch22 全部拒绝 |
| 其他组合 | 含 INT8、INT32、FP64、复数，或混合 A/B/C 不在首行 | 含其他 computeType、algo | arch22 返回 `ACLBLAS_STATUS_NOT_SUPPORTED` |

任务书 §2.1 和 §3.2 对扩展精度的要求以实现声明为条件。任务包没有低精度正例；仓库产品说明将 FP16/BF16/FP8 限定在 950。INT8 虽出现在任务书举例中，仓库该接口支持表未列为正例。[固定版本产品支持表](https://gitcode.com/cann/ops-blas/blob/88b052e9c60e4b69fc48ec58fe4e728d819aa109/blas/gemm_batched_ex/README.md)

#### 1.2.2.2 标杆算子实现描述

cuBLAS 给出接口契约，GPU 内核的分块与归约次序没有公开保证。可复核的数值参考是逐批调用 `cblas_sgemm(CblasColMajor, …)`。Netlib 校验转置、尺寸和 ld 后快速返回；A 不转置时先按 beta 初始化当前 C 列，再按归约下标递增，以 `alpha × op(B)[p,j]` 乘加 A 的一列。A 转置时先对 A 的物理列和 op(B) 的列求点积，再合并 alpha 和 beta。B 的转置只改变取数下标。测试驱动对零归约显式执行任务书规定的缩放，可避免特殊 alpha 参与空点积。[Netlib 3.10.0 SGEMM 源码](https://github.com/Reference-LAPACK/lapack/blob/aa631b4b4bd13f6ae2dbab9ae9da209e1e05b0fc/BLAS/SRC/sgemm.f) · [仓库 Golden 与比较器](https://gitcode.com/cann/ops-blas/blob/88b052e9c60e4b69fc48ec58fe4e728d819aa109/test/gemm_batched_ex/arch22/gemm_batched_ex_test.cpp)

#### 1.2.2.3 标杆算子实现流程图

图示为验收侧对合法输入生成 golden 的流程。负向用例在接口返回处核对状态码。

```mermaid
flowchart TD
    A["保存各批初始 C 和输入"] --> B{"还有非空输出批吗"}
    B -->|否| H["结束"]
    B -->|是| C{"k 或 alpha 为零吗"}
    C -->|是| D["beta 为一保留、为零清零、其余缩放"]
    C -->|否| E{"A 不转置吗"}
    E -->|是| F["按 beta 初始化 C 列，再按 p 累加"]
    E -->|否| G["逐元素按 p 求点积，再按系数组合"]
    D --> I["保存本批逻辑输出并前进一批"]
    F --> I
    G --> I
    I --> B
```

# 二、需求分析

## 2.1 外部组件依赖

目标环境为 CANN 9.1.0、Ascend C 和 ACL Runtime。精度工程依赖 GTest 及 Netlib BLAS 3.10.0 的 CBLAS 接口。CUDA/cuBLAS 用于提供 GPU 对标数据；NPU 运行时无需 GPU 库。性能采集用 msprof op，并记录 SoC、软件版本及完整测量区间。[任务包 §3](https://www.hiascend.com/p/resource/202610/ce754b8845084306b84305ac68a84a5b.zip)

## 2.2 内部适配模块

| 固定版本中的模块 | 已有职责 | 本设计关注点 |
| --- | --- | --- |
| `include/cann_ops_blas.h`、`include/cann_ops_blas_common.h` | 共用入口、枚举和状态码 | 保留参数顺序和 ABI |
| `blas/common/helper/aclblas_handle_internal.h` | stream 和库/用户工作区管理 | 按所有权和容量选路 |
| `blas/gemm_batched_ex/arch22/gemm_batched_ex_host.cpp`、`gemm_batched_ex_tiling.h` | Validate、标量定位、任务数及 workspace 规划、内部路由 | 在字段窄化前检查跨度及片上预算 |
| 同目录 `gemm_batched_ex_kernel.cpp`、`gemm_batched_ex_fp32.h` | 取批地址、Cube/Vector 分支、缩放和 FP32 补偿 | Device 退化路径先判标量，再取矩阵地址 |
| `test/gemm_batched_ex/arch22/` | CSV 驱动、逐批 golden、固定工作区与写保护测试 | 按任务包 ID 对齐覆盖，区分不同判据 |

[内部 tiling 定义](https://gitcode.com/cann/ops-blas/blob/88b052e9c60e4b69fc48ec58fe4e728d819aa109/blas/gemm_batched_ex/arch22/gemm_batched_ex_tiling.h) · [工作区管理](https://gitcode.com/cann/ops-blas/blob/88b052e9c60e4b69fc48ec58fe4e728d819aa109/blas/common/helper/aclblas_handle_internal.h) · [arch22 测试范围](https://gitcode.com/cann/ops-blas/blob/88b052e9c60e4b69fc48ec58fe4e728d819aa109/test/gemm_batched_ex/arch22/README.md)

## 2.3 需求模块设计

### 2.3.1 Ascend C 算子原型

```cpp
aclblasStatus_t aclblasGemmBatchedEx(
    aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb,
    int m, int n, int k,
    const void* alpha,
    const void* const Aarray[], aclDataType Atype, int lda,
    const void* const Barray[], aclDataType Btype, int ldb,
    const void* beta,
    void* const Carray[], aclDataType Ctype, int ldc,
    int batchCount, aclblasComputeType_t computeType, aclblasGemmAlgo_t algo);
```

对批 `b`、行 `i`、列 `j`，计算 `Cnew[b,i,j] = alpha × Σp(op(A_b)[i,p] × op(B_b)[p,j]) + beta × Cold[b,i,j]`，其中 `0 ≤ p < k`。API 共 20 个参数，handle、枚举、尺寸和 ld 在 Host 端传值。alpha、beta 分别可以是 Host 或 Device 指针。读出 Device 表项得到各批基址后按下表寻址；表中偏移以 FP32 元素为单位，字节偏移还需乘 4。

| 操作数 | 标志 | 每批物理形状（行×列） | 元素偏移 | leading dimension 下界 |
| --- | --- | --- | --- | --- |
| A | N | m×k | `i+p*lda` | `max(1,m)` |
| A | T 或 C | k×m | `p+i*lda` | `max(1,k)` |
| B | N | k×n | `p+j*ldb` | `max(1,k)` |
| B | T 或 C | n×k | `j+p*ldb` | `max(1,n)` |
| C | 原地读写 | m×n | `i+j*ldc` | `max(1,m)` |

### 2.3.2 接口约束与边界

固定版 `Validate` 的次序如下。所有显式参数校验先于 no-op，多个错误同时出现时沿用该次序。下表状态名均带 `ACLBLAS_STATUS_` 前缀。

| 顺序 | 检查或分支 | 结果与访存 |
| --- | --- | --- |
| 1 | handle 为空 | `HANDLE_IS_NULLPTR` |
| 2 | alpha 或 beta 为空 | `INVALID_VALUE`，对零批也适用 |
| 3 | transa 或 transb 不属于 N、T、C | `INVALID_ENUM` |
| 4 | m、n、k、batchCount 任一为负；随后检查三个 ld 下界 | `INVALID_VALUE` |
| 5 | batchCount 大于零且任一外层地址表为空 | `INVALID_VALUE`，即使 m、n、k 或 alpha 为零 |
| 6 | Atype、Btype、Ctype、computeType、algo 组合不受支持 | `NOT_SUPPORTED`，含 CSV 的 computeType/algo=999 |
| 7 | m、n 或 batchCount 为零 | `SUCCESS`；不读标量值、表项或矩阵，不发计算任务 |
| 8 | 其他合法输入 | 定位标量，按缩放或 GEMM 路径执行；下发错误报 `EXECUTION_FAILED`，工作区等公共辅助函数的失败状态向上传递 |

若 `k=0` 或 `alpha=±0`，跳过 A、B 的表项和数据读取。此时 `beta=1` 保留 C 的所有位；`beta=±0` 写正零；其余 beta 做一次 FP32 乘法。普通 GEMM 遇 `beta=±0` 也跳过 C 旧值，即使该旧值含 NaN。外层表非空和实际读写矩阵有效是两个条件；对用到的表项，调用方提供当前设备可达、具有足够跨度的地址，写 C 时始终需要有效输出。[任务书 §2.4–2.5](https://www.hiascend.com/p/resource/202610/ce754b8845084306b84305ac68a84a5b.zip)

# 三、需求详细设计

## 3.1 调用方式

调用方创建句柄，以 `aclblasSetStream` 绑定 stream，在同一设备准备矩阵及其指针数组，并保证上传先于接口任务执行。Host 标量在提交时取值并装入 launch 参数；Device 标量按地址传入，在绑定流上读取，使同流中前序写入可见。支持两系数位于不同内存域，不在 Host 上解引用 Device 指针。`SUCCESS` 表示合法空操作或下发成功；调用方同步该流后读回 C，并检查同步错误。设备标量、地址表、矩阵及用户工作区须存活至最后一个使用它们的任务完成。[Host 标量定位和调用入口](https://gitcode.com/cann/ops-blas/blob/88b052e9c60e4b69fc48ec58fe4e728d819aa109/blas/gemm_batched_ex/arch22/gemm_batched_ex_host.cpp) · [Kernel 下发封装](https://gitcode.com/cann/ops-blas/blob/88b052e9c60e4b69fc48ec58fe4e728d819aa109/blas/gemm_batched_ex/arch22/gemm_batched_ex_kernel.cpp)

## 3.2 需求总体设计

### 3.2.1 Host 侧设计

#### 3.2.1.1 分核策略

按输出块分工，同一元素的完整 K 归约归一名写者所有。以公开列主序坐标说明，令 `R=ceil(m/Mb)`、`S=ceil(n/Nb)`，总任务 `T=batchCount*R*S`。任务号 `q` 对应 `b=q/(R*S)`、`j0=((q/R)%S)*Nb`、`i0=(q%R)*Mb`，除法向下取整。普通 Cube 路径按 `blocks=min(T,GetAicCoreCount())` 启动，核 h 负责 `q=h,h+blocks,…`；最后一块取 `min(Mb,m-i0)` 和 `min(Nb,n-j0)`。这对应源码中对转置视图使用 `tileN=Mb`、`tileM=Nb`。小矩阵先合并多批到一次 launch；批数少而输出块不足时细分 M/N 以增加并行度。优先保持 K 在核内顺序归约，免去跨核原子加和整张输出的归并空间。

逐序 Vector 按“批、列、行段”划分；令每段有效行数至多 L，则任务数为 `batchCount*n*ceil(m/L)`，并行度受 `GetAivCoreCount()` 限制。只缩放路径也按列内连续行段分配，不让两个核读改写同一个元素。非对齐边界要求核间写入的最小存储粒度互不干扰；拟对无法证明安全的相邻短列归并到同一写者，或逐元素精确写出。核数和所有工作量均在零尺寸返回之后决策。

#### 3.2.1.2 数据分块和内存优化策略

库中 `PlanAvailableWorkspace`、`PlanWorkspace` 和 `PlanCubeTiles` 按转置、K 长度、输出规模和容量选择直接 ND、打包或条带路径。列主序输出在 Cube 内作为行主序转置视图计算，内部左右操作数交换，即 `Cᵀ=op(B)ᵀ op(A)ᵀ`（单位系数时），无需整体转置 C。若 K 补齐到 Kr、行列补齐到 Mr、Nr，完整打包的 FP32 数据占 `Wpack=4*batchCount*(Mr*Kr+Kr*Nr)` 字节，填充只写私有缓冲。源码限制输入打包最多 256 MiB，属于实现选择。长归约的批级策略区预算为 `Wpolicy=batchCount*(64+32*vectorCores)` 字节。环形交换另需 `Wring=4*activeCubeGroups*slots*stripRows*stripCols` 字节；对应宏块实现按预留组数分配两个槽。各段按原布局要求对齐后求和，并将计划最大偏移加上最后一次搬运长度与实际容量比较。

片上按每级独立校验。对实际对齐后的微块 `u×v×w`，FP32 面板的单份 A、B、累加块分别至少占 `4*u*w`、`4*w*v`、`4*u*v` 字节。L1 容纳驻留面板，L0A/L0B 分别按各自的缓冲份数计入输入，L0C 按活动累加块数计入输出；布局补齐、Matmul 库预留和每级对齐开销另计。对 Vector 的逐序路径，令 L 为现有 `REFERENCE_CAPACITY`（2048 个浮点槽），三个各占 L 个槽的数据缓冲、`5*L+64` 个工作槽及 64 字节标志共需 `4*(8*L+64)+64=65,856` 字节，再核对管线预留。缩放路径有三个单级队列，每个至多 2048 个 float。将各级峰值与目标 SoC 的可用容量分别比较；不满足时缩块或减少缓冲份数，保留能覆盖全部合法输入的逐序路径。[片上缓冲与 Cube 实现](https://gitcode.com/cann/ops-blas/blob/88b052e9c60e4b69fc48ec58fe4e728d819aa109/blas/gemm_batched_ex/arch22/gemm_batched_ex_kernel.cpp) · [FP32 槽位与补偿暂存](https://gitcode.com/cann/ops-blas/blob/88b052e9c60e4b69fc48ec58fe4e728d819aa109/blas/gemm_batched_ex/arch22/gemm_batched_ex_fp32.h)

用户固定 workspace 按实际容量选路，依次取消可选打包/流水，必要时走零额外 GM workspace 的逐序计算；不得移动或释放用户地址。库自有工作区通过 `EnsureDefaultWorkspace` 按需扩容，复用前保证流序，扩容释放旧区前按 helper 同步。报告分别记录逻辑请求、库实际分配峰值和外部预留。同一用户工作区别同时借给两个无依赖的流，流间复用须有前序完成关系。

#### 3.2.1.3 tilingKey 规划策略

直调接口的分派描述是 `GemmBatchedExArch22Tiling` 和内部 `GemmBatchedExRoute`；对外 `algo` 仅接受默认值。已有的 `Regular` 表示常规 Cube/打包或独立缩放，`ExactSmall` 处理小型逐序计算，`ReferenceOrder` 处理一般标量、Device 标量及容量回退，`MacroRing`、`RowStrips` 针对特定形状的混合流水。tiling 记录转置位、原始 ld/K、块尺寸、批数、标量位置及工作区偏移。T/C 共用实数转置模板，得到 NN、NT、TN、TT 四组访存实现。

保留“先判零和精度，再选性能路径”的约束。现有 Host 对 `k≥512` 且 `m*n>8192` 的非缩放候选预留策略区；可用时按实际 batch 统计输入的有符号和与绝对值和。两矩阵各取 `abs(sum)/sumAbs`（全零记 0）；出现非有限统计或两比值之积大于 `2^-12` 则该批走逐序参考，其余可走 Cube。该启发式依赖数据分布，不能证明误差上界。对强消去、同号长归约及混合批须分别对标，并将统计与回退开销计入接口耗时。[选路与分块](https://gitcode.com/cann/ops-blas/blob/88b052e9c60e4b69fc48ec58fe4e728d819aa109/blas/gemm_batched_ex/arch22/gemm_batched_ex_host.cpp) · [按批判定及分派](https://gitcode.com/cann/ops-blas/blob/88b052e9c60e4b69fc48ec58fe4e728d819aa109/blas/gemm_batched_ex/arch22/gemm_batched_ex_kernel.cpp)

### 3.2.2 Kernel 侧设计

#### 3.2.2.1 Kernel 侧实现描述

1. 先读取当前流上的标量或使用 Host 快照。拟在 `ComputeReferenceTask` 绑定 A/B 表项之前处理 `alpha=0`，并使 `beta=1` 直接结束；其他缩放分支只取必需的 C 表项。固定版本逐序函数在判断乘积前已调用 `BindMatrix`，跳过矩阵乘与完全跳过地址表读取须分别验证。
2. 普通乘积按 b 从 GM 读各表中的设备地址。ND 路径依据 ld 和实际块长搬入；可选 NZ 打包仅填私有面板尾部。列内原始尾段严格按有效字节传输，局部对齐所需的零仅写入片上或私有填充区。若块数、字节长度、源步距超出指令字段，拟拆小搬运或用宽地址逐段加载，避免从 64 位计算结果直接截断。
3. Cube 采用 FP32 路径并显式关闭 HF32；以有效尾形状计算，长 NN 归约可按 K 段在同一输出所有者内累加。逐序 Vector 在 A 不转置时先形成 beta 缩放的 C，再乘加 `alpha*op(B)[p,j]`；A 转置时先求点积再合并系数。保持 K 次序，使用已有残差补偿减小独立乘、加舍入误差；极值分支用逐元素融合语义，避免拆分大数造成伪溢出。`beta=0` 的任何路径都绕过旧 C 读取。[参考序与极值处理](https://gitcode.com/cann/ops-blas/blob/88b052e9c60e4b69fc48ec58fe4e728d819aa109/blas/gemm_batched_ex/arch22/gemm_batched_ex_fp32.h)
4. 同核队列以入队/出队或硬事件串接搬入、计算、搬出；混合流水中 Cube 发布当前槽数据就绪，Vector 等待、完成有效行写回后归还槽，生产者再复用。最后排干未消费的槽。统计、打包与消费若分属内核，依赖同一 stream 顺序；逐序批与 Cube 批按同一份策略标志互斥写 C。无跨批交叉累加。

#### 3.2.2.2 Ascend C 实现流程图

```mermaid
flowchart TD
    A["Host 校验 handle、标量指针、枚举、尺寸、ld、外层表和类型"] --> B{"校验通过吗"}
    B -->|否| X["返回对应错误"]
    B -->|是| C{"有非空输出吗"}
    C -->|否| S["成功返回"]
    C -->|是| D["定位系数，规划块、工作区和流内任务"]
    D --> E{"k 为零或有效 alpha 为零吗"}
    E -->|是| F{"beta 为一吗"}
    F -->|是| S
    F -->|否| G["只取 C，清零或逐元素缩放"]
    E -->|否| H["取各批基址，必要时统计并决定每批计算路径"]
    H --> I{"需要逐序累加吗"}
    I -->|是| J["Vector 按 K 次序计算并处理系数"]
    I -->|否| K["按需打包，Cube 直接或分条计算"]
    G --> L["完成本批有效区域写回"]
    J --> L
    K --> L
```

图中“有效 alpha”在 Host 标量路径已知，Device 标量路径在流内判断。图中写回描述设备任务的完成条件；Host 在任务提交后即可返回。

#### 3.2.2.3 与标杆流程的差异及原因

Netlib 按单批串行调用；NPU 将同一描述的多个批和输出块交给多核，减少小矩阵逐批下发开销。Cube 使用转置视图提高矩阵单元利用率，归约结合顺序可能与 Netlib 不同；逐序 Vector 用于控制长 K、一般标量和极值的误差。小 K 时，打包、判定和跨核同步可能比乘加本身更贵，比较“直接 ND”和“打包加流水”须覆盖一次调用的全部内核。除缩放等位精确特例，任务不要求逐位确定性。

## 3.3 支持硬件

目标为 Atlas A2 和 Atlas A3 系列（含 Atlas 800T A2、Atlas 800T A3），工程架构为 arch22，软件基线 CANN 9.1.0。任务允许自验证选一种款型；选择 Atlas 800T A2（910B3）可同时覆盖指定性能平台。A3 实测情况需单独列示，不从 A2 数字外推。[任务书 §3.1、§3.3](https://www.hiascend.com/p/resource/202610/ce754b8845084306b84305ac68a84a5b.zip)

## 3.4 算子约束限制

- 矩阵为 ND 列主序，连续行、列间可有 ld padding。批地址由表项决定，可离散、乱序分配。没有元素级广播、批间固定 element-stride 或向量 inc 参数，任意维步长及负 inc 不适用。运行时由 Host 接收 m/n/k/batchCount，无需动态图 shape 推断。
- A、B、标量及三张指针表只读；C 原地覆写，仅修改有效的 m 行、n 列。各批 C 写区互不重叠，与任何仍要读取的输入、表或 workspace 分离。重复只读地址可用于表达相同输入，调用方仍须提供各批表项。接口不逐项探测设备指针分配范围，也不给非法别名指定同步错误码。
- 对非空物理矩阵，最后元素偏移为 `(cols-1)*ld+rows-1`；最短可用字节数为 `4*((cols-1)*ld+rows)`。在乘加、字节换算、批任务数和私有区对齐前作溢出检查。公开 ld 合法但 DMA 字段装不下时选择可寻址的回退；实际地址仍须有 FP32 自然对齐及有效跨度，禁止为追求搬运对齐越过用户分配边界。

# 四、特性交叉分析

| 特性交叉 | 风险与验证设计 |
| --- | --- |
| Device 标量 × 快速返回 | 绑定流先后写 alpha=1、0 及 beta=1、0、其他值，再调用同一 handle；用有效外层表、退化时未分配矩阵的 A/B 表项检查跳读；对保持分支按位比较带符号零、NaN 位型 |
| T/C × 非紧凑 ld × 多批 | 九组转置均使用非方阵、互不等距的分配和不同批值；给每列间隙、前后保护区填哨兵，验证 A/B、三个表与 C 的无效区按位不变 |
| 工作区 × 混合流与精度 | 用库工作区、固定小区及刚好不足打包的容量验证回退；在用户区两端布置 guards。同批组构造同号、相消和非有限输入，核对策略不会跳写或重复写。流切换前确保旧任务完成，独立流用独立 handle/工作区 |
| 统计/打包 × 精度与性能 | 使用不同种子和参数生成相同形状的矩阵，记录数据分布、路由、各阶段耗时与按批误差。选路只依赖本次参数、容量和数据，不读用例 ID，不缓存输出 |
| 混合核 × 内存检查 | 固定版测试说明仍记录工作区越界及 FFTS_BASE_ADDR 告警。拟对宏块、分条、末槽归还和同步状态恢复分别运行内存检查；保留诊断及覆盖范围，不用数值通过代替内存检查结论 |

[上游 arch22 验证说明及已记录问题](https://gitcode.com/cann/ops-blas/blob/88b052e9c60e4b69fc48ec58fe4e728d819aa109/test/gemm_batched_ex/arch22/README.md)

# 五、可维可测分析

## 5.1 精度标准与性能标准

**用例清单。** 以归档原始 CSV 为输入，保留 case_name、seed、参数及期望状态。任务书 §3.5、§4 写“200 条”；`gemm_batched_ex_test.csv` 的实际数据行为 1,200 条，计数不含表头。全部纳入自验，另列补充用例。原包 1,000 条非性能用例中 978 条期望成功，22 条负向分别期望 INVALID_VALUE 14 条、NOT_SUPPORTED 5 条、INVALID_ENUM 2 条、HANDLE_IS_NULLPTR 1 条。200 条性能用例均期望成功。

| 附件类别 | 数量 | 验证重点 |
| --- | ---: | --- |
| L0 / MN / AB | 9 / 116 / 24 | 九组转置；方阵及矩形尺寸扫描；alpha/beta 缩放 |
| LD / FL / CV | 12 / 18 / 16 | ld 填充、Inf/NaN/极值、常用中等尺寸 |
| GRP / ED / EX | 16 / 36 / 753 | 小批至 128 批；退化和非法参数；形状、步长、标量的交叉 |
| PF | 200 | 按行对齐单个 GPU 对标用例，保留重复形状的独立测量 |

负向用例检查返回码，并核对输出未写；handle 置空由 description 中 `handle_null` 表示。正向逐批保存 Cold，独立生成 golden，核对全部有效元素、输入快照和 guards。补测不同基址偏移（保持 float 自然对齐）、连续列尾、退化与空标量/表同时出现、极大 ld 的字段边界、Host/Device 混合系数、固定工作区，以及每批不同的只读地址排列。按任务书 §3.5 为矩阵和两系数分别补充等占比均匀与正态样本，均匀取 [-5,5]、正态均值在 [-5,5]、标准差在 [0.1,2]；记录每种分布、种子和特殊值覆盖。附件离散标量扫描不能替代该分布要求。

**精度判定。** 有限数按 `abs(actual-golden) ≤ 2^-13*(1+abs(golden))` 判为匹配。逐批给出有限元素数、匹配数、matched_ratio（至少 0.99）、max_abs_error 及其位置，并给出整例汇总。任务书“1e-2 或 32 ULP”采用固定版 `Verify` 的逐元素硬界 `error ≤ max(0.01,32*ULP(golden))`，硬界失败数必须为零；ULP 取 FP32 绝对值到相邻可表示数的间距，在最大有限值处取朝零方向。避免用整批最大 ULP 放宽小数值元素。全部元素均非有限时标记有限统计为空，单独核对特殊值。扩展类型若另行宣称支持，FP16 的 atol/rtol 各为 `2^-10`，BF16 各为 `2^-7`，FP8/INT8 需按其输出与生态标准另立测试；本次 arch22 按 §1.2.2.1 做负向验证。

- 普通路径的非有限值单独计数。任务书允许 NaN/NaN、同号 Inf/Inf、NaN 与任一符号 Inf 配对；异号 Inf 或仅一侧有限均失败。每个非有限对都须满足规则。固定版主比较器 `EquivalentSpecial` 只接受双 NaN 或同号 Inf；同时列两种判定及坐标，保留更严格的仓库回归结果。
- 任务书 §3.2 要求 `alpha=0` 的缩放分支 EXACT；附件 README 的例子仅点出 `beta=1`。所有 beta 分支均逐位比较，拟对 `k=0` 同样逐位比较。`beta=1` 比较原始位串（含 NaN 载荷和 ±0），`beta=0` 比较正零位串；其余按 FP32 单次缩放生成期望。若特殊值的位级结果与普通路径分类不同，分别报告。
- `verify_accuracy.py` 只解析 GTest 日志，不计算数值指标；超时或未解析到用例也可能得到零失败。逐例保存测试程序退出码、实际运行 ID、期望 ID 和各批统计；漏例、超时、异常均单列。CSV 的 `mere_threshold=0.00012207031`、`mare_multiplier=10.0` 属于测试工程的 MERE/MARE 配置，不能替代混合容差和硬界。[任务包测试指导与脚本](https://www.hiascend.com/p/resource/202610/ce754b8845084306b84305ac68a84a5b.zip) · [固定版精度校验](https://gitcode.com/cann/ops-blas/blob/88b052e9c60e4b69fc48ec58fe4e728d819aa109/test/gemm_batched_ex/arch22/gemm_batched_ex_test.cpp)

**性能采集。** 在 910B3 上逐例采 msprof op 的 `Task Duration(us)`。按接口调用归集从首个设备任务到最终写回的记录，逐次求顺序下发的统计、打包、逐序、Cube、缩放等任务的时长之和；混合核父任务与子任务不重复相加。排除 Host 分配、golden 和 D2H，另记 launch 数、Host 端调用耗时、设备有效区间与间隙。以调用成功、流同步成功、内核记录完整为有效；异常样本列出原因并补足有效数。在连续更新 C 的用例中，每次计时外恢复相同输入条件。

| 来源 | 原始要求或差异 | 自验记录与判定 |
| --- | --- | --- |
| 任务书 §3.3 | 5 次预热，连续 10 个有效样本的算术平均；逐 case 的 NPU 均时 ≤ GPU 均时的 1.25 倍 | 单列预热后首 10 次均时，单位 µs；逐例检查 `speedup=1000*gpu_ms/mean_npu_us ≥ 0.8` |
| 任务书 §4、§7；附件 README | 报告要求有效采样 >10；§7 要求 A2 ≥ GPU；附件要求 >50 | 预先固定 5 次预热、随后至少 51 个有效样本，另算全样本均值，并检查逐例 ≥1.0× GPU；同时报告两窗口的两条门槛 |
| `gpu_baseline.csv` 与 README | 200 行 `gpu_ms` 全为正；README 前述 A100，后述 P102-100/CUDA 12.5，且称正式基线待回填；CSV 没有 GPU 型号列 | 以附件值出具注明来源待核的对照表；保存基线 ID、版本与采集条件。正式 GPU 型号、数据来源待核验，分别列出两档结果 |
| `verify_performance.py` | 解析 GTest 整数毫秒墙钟时间，打印表头却写 NPU_us；阈值固定 0.8，NO_REF 也可能正常退出 | 单独保存脚本结果。正式表使用 profiler 微秒值；不以零毫秒、NO_REF、漏例或脚本退出码判性能通过 |
| 任务书 §3.4 与 §4 | 前者称无内存要求，后者要求 workspace ≤ GPU 的 1.2 倍 | 同输入、同口径记录双方每次调用临时区峰值及库预留。GPU=0 时比较 NPU 是否为零，不做除法；附件缺 GPU workspace，暂不判达标 |

性能 CSV 与基线可按文件顺序逐行匹配六字段 `(transa,transb,m,n,k,batchCount)`。前四条 `TC_PF_1001` 至 `1004` 对应基线 000 至 003，依次为 NN 1024³×8、NN 2048³×8、NN 4096³×4、TN 1024³×8，附件记录 0.958208、7.214340、28.671900、0.967392 ms。README 称它们为 §3.3 典型形状，实际任务书该节仅指向 CSV。基线 013、015、033 的六字段相同，时间均为 0.102251 ms；脚本字典只留 198 个键，验收仍须保留 200 个 case_name 与 200 个基线 ID。`gen_csv.py` 会写出空 `gpu_ms`，核对时保留已回填的原始文件。README 的 512 MiB 是生成器预算，4096³×4 的 A/B/C 共需 768 MiB（约 805 MB），这部分属于矩阵存储，不计入算子 workspace。

**性能候选与交付证据。** 对退化、微小批乘优先看启动次数及每批时延；对长 K 方阵比较直接 Cube 和带输入打包的完整调用；对带 padding 或非对齐矩形比较直接、逐序、条带及选定回退。记录规模 `2*m*n*k*batchCount` 的主乘加运算量、额外打包字节、选路和逐例耗时，逐例达标后再汇总。后续验收件包括可复现的用例及测试代码、构建与运行步骤、代码提交定位、覆盖清单、精度和性能截图、原始 profiler 记录、异常样本及 workspace 数据；这些结果须绑定实际构建版本。

## 5.2 兼容性分析

复用 `include/cann_ops_blas.h` 的单一入口及既有枚举，保留 950 与 A2/A3 的编译分派边界。回归以产品分别列支持表，尤其核对 950 的低精度正例在 arch22 返回指定状态。固定版仓内主 CSV 已扩至 2,393 条，另有 144、72、432 条补充 CSV 和专项测试；以 case_name 和参数核对任务附件的 1,200 条，仓内扩展作为附加回归记录。Device 标量更新、流序、用户 workspace 所有权、输入写保护和特殊值双口径均纳入版本间比较。本文记录设计及验收方法，910B3 实际精度、逐例双门槛性能、A3 运行情况和 workspace 比例待实测。[arch22 产品与测试说明](https://gitcode.com/cann/ops-blas/blob/88b052e9c60e4b69fc48ec58fe4e728d819aa109/test/gemm_batched_ex/arch22/README.md)
