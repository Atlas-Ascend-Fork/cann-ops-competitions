# 一、需求背景

## 1.1 需求来源

10 月社区任务要求在 Atlas A2/A3 上用 Ascend C 实现单 batch、单精度实数的 `aclblasLtMatmul`。公开入口沿用 ops-blas 的 Lt 接口。本设计依据《aclblasLtMatmul 算子开发任务书》及同包 `test_cases/`，压缩包 SHA-256 为 `d7669f02610c31523240ec5e66f2121ee3b2e80d145a7554ebc281f21dab0c4f`。[官方任务页](https://www.hiascend.com/activities/task-center/details/96a87ecddfe140e7bc29fc6959205ac5) · [正式任务包](https://www.hiascend.com/p/resource/202610/d2ee7535fd9e4e448a89fd954a07a346.zip)

## 1.2 背景介绍

Lt 把运算属性与矩阵存储分开描述，调用者可以改变 A、B 的转置方式，独立指定四个行距，并选择保留 C、另写 D。实现必须同时处理逻辑矩阵、物理行宽和算法所需的临时存储。

### 1.2.1 aclblasLtMatmul 实现优化

任务书发布时将 arch22 列为待补齐能力。固定提交 `92a674c7de12f754dd1da905c667f79c7567ec91` 已有 A2/A3 实现。公共函数按 `OPS_BLASLT_ARCH22` 进入 `LtMatmul22Api`，经 `MatmulLaunch` 进入 `LtMatmul22Launch`。本设计复用这些入口和已有内核，拟重点核验快速返回的读写集合、显式算法容量和逐例性能；调整分块或选路以验收数据为依据。这里没有 TBE 实现、算子信息库或 ACLNN executor。[公共入口](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/blasLt/api/aclblaslt_matmul.cpp) · [计算引擎](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/blasLt/matmul/engine/matmul_engine.cpp) · [arch22 主机代码](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/blas/lt_matmul/arch22/lt_matmul_host.cpp)

### 1.2.2 aclblasLtMatmul 现状分析

`cublasLtMatmul` 提供接口语义标杆，Netlib BLAS 3.10.0 的 `cblas_sgemm` 提供数值标杆。GPU 时间采用任务包逐例数据；这三种依据分别回答接口怎么调用、D 应取何值以及一次执行允许用多久。

#### 1.2.2.1 标杆算子支持的数据类型和数据格式

cuBLASLt 支持由描述符指定计算、缩放和存储类型，以及普通行主序、列主序等布局。本任务从其类型组合中取 FP32 乘积、累加、标量和输出这一行。GPU 接口允许在特定条件下省略 Cdesc、以零行距广播 C，并要求 workspace 至少 256 B 对齐；A2/A3 按任务书要求传入 Cdesc，零行距表示紧凑，workspace 对齐为 16 B。Netlib 的 SGEMM 是 REAL 运算，CBLAS 的行主序包装将其映射到 Fortran 列主序内核。[cuBLAS 12.5 LtMatmul](https://docs.nvidia.com/cuda/archive/12.5.0/cublas/index.html#cublasltmatmul) · [CBLAS 行主序包装](https://github.com/Reference-LAPACK/lapack/blob/aa631b4b4bd13f6ae2dbab9ae9da209e1e05b0fc/CBLAS/src/cblas_sgemm.c)

#### 1.2.2.2 标杆算子实现描述

为每例创建独立参考输出 G，行距取 ldd。空输出保留初值。若 `alpha == 0` 或 `k == 0`，按 beta 对逻辑区域清零、逐位复制旧 C 或作一次 FP32 缩放。乘积路径仅在 beta 非零时把旧 C 的每行 n 个元素复制到 G，原地例从调用前的快照取值。随后调用 `cblas_sgemm(CblasRowMajor, …)` 原地更新 G。这一步将 Lt 的双矩阵 C/D 语义还原为 BLAS 的单累加矩阵。[固定版本 golden](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/test/lt_matmul/lt_matmul_golden.h)

CBLAS 行主序包装交换 A/B 及其转置标志、lda/ldb 和 m/n，将同一块行主序输出视作其转置的列主序矩阵。Fortran SGEMM 校验维度和前导维后，按两个转置标志选择循环。其左因子不转置时先按 beta 初始化输出，再按 K 递增把含 alpha 的项累加；左因子转置时先求点积，再缩放、合入原输出。浮点运算次序因而会影响极端值和长 K 的误差。下图描述可复核的 CPU golden 路径。[Netlib SGEMM v3.10.0](https://github.com/Reference-LAPACK/lapack/blob/aa631b4b4bd13f6ae2dbab9ae9da209e1e05b0fc/BLAS/SRC/sgemm.f)

#### 1.2.2.3 标杆算子实现流程图

```mermaid
flowchart TD
    A["保存旧输入和输出初值"] --> B{"m 或 n 为零"}
    B -->|是| Z["保留 G"]
    B -->|否| C{"alpha 为零或 k 为零"}
    C -->|是| D["按 beta 清零、复制或缩放到 G"]
    C -->|否| E["beta 非零时逐行将旧 C 复制到 G"]
    E --> F["行主序 CBLAS 交换操作数、转置标志及 m 和 n"]
    F --> H["列主序 SGEMM 校验并按转置分支累加"]
    H --> I["取 G 的逻辑元素作为 golden"]
    Z --> I
    D --> I
```

# 二、需求分析

## 2.1 外部组件依赖

目标环境为 CANN 9.1.0，使用 ACL Runtime 管理设备内存与 stream、Ascend C 编译和启动内核。精度验证锁定 Netlib BLAS 3.10.0 的 CBLAS 动态库并记录实际加载路径、版本和摘要。性能采集使用 `msprof op`；NVIDIA 库是语义和性能参考，运行 A2/A3 算子无需 CUDA。

## 2.2 内部适配模块

| 模块 | 复用位置及职责 |
| --- | --- |
| 公共 ABI | `include/cann_ops_blasLt.h` 声明 Lt 描述符、算法与 16 参数入口，`include/cann_ops_blas_common.h` 定义状态码 |
| Host | `blasLt/api/aclblaslt_matmul.cpp` 分架构，`blas/lt_matmul/arch22/lt_matmul_host.cpp` 校验、选择算法、计算容量和下发 |
| Heuristic | `blasLt/api/aclblaslt_matmul_algo.cpp` 将 arch22 查询交给 `LtMatmul22Heuristic`，使可执行算法及容量可在调用前获得 |
| Device | `lt_matmul_tiling.h` 传递尺寸、行距、转置与标量；同目录的 Cube、pack、split、vector、ordered 内核分别处理乘积、布局转换、部分和及尾部 |
| 测试 | 固定提交已有 `test/lt_matmul/arch22/` 及 `blasLtMatmul_test` 目标。附件脚本查找的 `test/blasLtMatmul/arch22/` 与此有差异，接入时按实际目录加载原 CSV 并核对注册的 case ID |

[固定版本算法查询](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/blasLt/api/aclblaslt_matmul_algo.cpp) · [arch22 测试工程](https://gitcode.com/cann/ops-blas/tree/92a674c7de12f754dd1da905c667f79c7567ec91/test/lt_matmul)

## 2.3 需求模块设计

Host 从描述符派生形状与物理行距。Device 对每个有效的 `(i,j)` 计算 `D[i,j] = alpha * Σ_p op(A)[i,p] * op(B)[p,j] + beta * C[i,j]`，其中 `0 ≤ p < k`。退化情形先按 3.2.2.1 确定参与运算的项。

### 2.3.1 Ascend C 算子原型

```cpp
aclblasStatus_t aclblasLtMatmul(
    aclblasLtHandle_t lightHandle, aclblasLtMatmulDesc_t computeDesc,
    const void* alpha, const void* A, aclblasLtMatrixLayout_t Adesc,
    const void* B, aclblasLtMatrixLayout_t Bdesc, const void* beta,
    const void* C, aclblasLtMatrixLayout_t Cdesc,
    void* D, aclblasLtMatrixLayout_t Ddesc,
    const aclblasLtMatmulAlgo_t* algo, void* workspace,
    size_t workspaceSizeInBytes, aclrtStream stream);
```

| 参数 | 存储位置、类型与作用 |
| --- | --- |
| lightHandle、computeDesc | Host 上已创建的 Lt 上下文和运算描述符；后者指定计算类型、scaleType、transA/B、pointerMode、epilogue |
| alpha、beta | 指向各一个 float32 标量的非空指针；arch22 接受 HOST 模式，Host 校验后取值传给内核。零、负数、Inf、NaN 按相应运算路径处理 |
| A/Adesc、B/Bdesc | A/B 为 Device 上只读 FP32 ND 矩阵；各用一个 Host layout 描述物理行列数、类型、order、ld、batchCount、stridedBatchOffset |
| C/Cdesc、D/Ddesc | C 为旧加数，D 为 Device 上可写的 FP32 ND 输出。两描述符均须传入。原地时归一后的布局一致，异地时行距可不同 |
| algo | Host 上由该架构支持的算法对象指针；空指针表示隐式选择，显式算法须匹配问题与容量 |
| workspace、workspaceSizeInBytes | 调用方提供的 Device 临时缓冲及有效字节数；无空间需求可传空指针、0 字节 |
| stream | 显式执行流，可传空指针使用默认流。handle 提供上下文，该次所有设备操作使用这个 stream |

任务书引用的声明行号为 909–924，固定提交中可按函数名定位到第 1297 行；无需新增产品专用 ABI。[固定版本公共声明](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/include/cann_ops_blasLt.h#L1297)

### 2.3.2 Ascend C 算子相关约束

四个 layout 均须显式设置 `ACLBLASLT_ORDER_ROW`、`batchCount=1`、`stridedBatchOffset=0`。无批间索引、指针数组、向量 inc 或广播。`computeType=ACLBLAS_COMPUTE_32F`、`scaleType=ACL_FLOAT`，四矩阵均为 `ACL_FLOAT`，后处理仅 `ACLBLASLT_EPILOGUE_DEFAULT`。任务书参数表把标量位置列为 Host 或 Device，§3.5 指定 HOST 正向用例；固定 arch22 对 DEVICE 及其他非 HOST 模式返回 `ACLBLAS_STATUS_INVALID_VALUE`。DEVICE 标量列入规格澄清，不解引用其地址。

| 操作数 | 转置属性 | 物理 rows × cols | 对逻辑乘积贡献的元素偏移 |
| --- | --- | --- | --- |
| A | N | m × k | `i*lda+p` |
| A | T 或 C | k × m | `p*lda+i` |
| B | N | k × n | `p*ldb+j` |
| B | T 或 C | n × k | `j*ldb+p` |
| C、D | 无 | m × n | `i*ldc+j`、`i*ldd+j` |

表内偏移和行距的单位均为 FP32 元素。对每个 layout，`ld==0` 取 `max(1,cols)`，否则要求 `ld≥max(1,cols)`；负 ld 非法。九种 N/T/C 组合在实数路径折叠为 NN、NT、TN、TT 四种寻址。例：`m=2,n=3,k=5`、`transA=C,transB=N`、`lda=4,ldb=6,ldc=5,ldd=7`，逻辑项 `(i,p,j)=(1,4,2)` 读取 A[17]、B[26]、C[7]，写 D[9]。每行尾部 padding 保留原值。

# 三、需求详细设计

## 3.1 调用方式

调用者创建 Lt handle、运算描述符和四个 layout，设置 ROW 及所需的转置。可按 workspace 预算查询 `aclblasLtMatmulAlgoGetHeuristic`，检查返回算法个数及状态，按结果的 `workspaceSize` 分配设备缓冲；也可用空算法、零容量执行默认路径。在目标设备上下文中调用同一公共函数，检查即时状态。设备工作异步入流；输出、活动输入和 workspace 的生命周期覆盖最后一次使用，读回、释放或跨流复用前同步该流或建立事件依赖。同流顺序复用无需在每个内核之间同步 Host。

## 3.2 需求总体设计

非空调用先在 Host 完成整组参数检查，再把归一后的参数按值传给设备。乘积、缩放、原地合并三类操作的合法读集合不同，决定空指针是否可接受，也决定可否把 D 用作乘积暂存。

### 3.2.1 host 侧设计

1. 检查 handle，空则返回 `ACLBLAS_STATUS_NOT_INITIALIZED`。依次检查五个描述符非空、alpha/beta 非空、运算描述符有效且 pointerMode 为 HOST；失败返回 `ACLBLAS_STATUS_INVALID_VALUE`。
2. 读取 Ddesc 的 rows、cols 为 m、n。任一为零直接返回 `ACLBLAS_STATUS_SUCCESS`，不读取标量值，不校验后续布局、矩阵指针或 workspace，不下发任务。空描述符与空标量指针仍是错误。
3. 校验四个 layout、order 和单批属性，再校验转置、epilogue、计算/存储类型。未知转置或 order 枚举返回 `ACLBLAS_STATUS_INVALID_ENUM`；已知非 ROW、非默认 epilogue 或不支持的 dtype/computeType/scaleType 返回 `ACLBLAS_STATUS_NOT_SUPPORTED`。batch 或 stride 非法返回 `ACLBLAS_STATUS_INVALID_VALUE`。`k` 由 A 的物理尺寸及 transA 推导，逐个验证表 2.3.2 的形状、行距。非空路径尺寸及有效行距须能用固定后端的有符号 32 位范围表示，乘加偏移用宽类型检查。CSV 负尺寸经描述符无符号字段传递时也须防止绕回合法小尺寸。
4. 取两个 Host float 值。D 必须有效；仅 `k>0 && alpha!=0` 要求 A/B 有效，仅 `beta!=0` 要求 C 有效。原地检查有效行距相等。对被访问的矩阵，非空物理跨度为 `4*((rows-1)*ld+cols)` 字节，空跨度为零。逐步检查乘、加和基址加跨度的溢出。拒绝 D 与活动 A/B 重叠、异地 D 与活动 C 部分重叠，以及 workspace 与任何活动矩阵重叠，返回 `ACLBLAS_STATUS_INVALID_VALUE`。
5. 校验非空 workspace 的 16 B 对齐，解码 algo 并检查形状、算法配置及空间。显式算法同时满足实际需求及 `algo->max_workspace_bytes`，实际需求大于零须提供缓冲。固定源码 `ValidateWorkspace` 对 H10 非平凡标量走有序回退时豁免容量检查，与任务书 §2.4 不同；拟保留无工作区回退计算，同时对显式算法执行任务书的容量下限，单列该兼容性差异。所有可预判的参数错误先于输出写入。下发失败返回 `ACLBLAS_STATUS_EXECUTION_FAILED`，已入流阶段及其缓冲须等流完成后处理。

#### 3.2.1.1 分核策略

常规路径按输出 M/N 平面分块。设分块为 `BM×BN`，工作区间的列宽为 `Nwork`，块数 `T=ceil(m/BM)*ceil(Nwork/BN)`。组数取 `min(T,可用 AIC 数)`；H0 原地 MIX 每组配两个 AIV，需再受 `floor(可用 AIV 数/2)` 限制。组 g 处理 `g,g+组数,…` 的块号，整除与取余得到块行和块列，块内顺序遍历 K。边缘用 `min(块宽,剩余宽度)`。H0 的整列段与剩余向量列段分属不相交区间；支持完整 ND 输出的路径只写逻辑列。纯缩放按行分给 AIV，有序路径按“行 × 64 列段”分给 AIV。拆 K 只允许写独立的部分和，归并阶段每个 D 元素仍有唯一写者。

#### 3.2.1.2 数据分块和内存优化策略

Host 通过 `GetCoreNumAic`、`GetCoreNumAiv`、`GetCoreMemSize` 获取本设备 UB、L1、L0A/B/C 及核数。设某级缓冲上一块填充后的 FP32 A/B 面板含 `MA*KA`、`KB*NB` 个元素，单份字节数分别为 `4*MA*KA`、`4*KB*NB`。L1 按 A/B 各自驻留份数求和，再计入 SDK 暂存和对齐；L0A/B 分别预算一份或双份内层面板，L0C 至少容纳 `4*BM*BN` 字节累加块。每级独立比较可用容量，不能用空闲 UB 抵扣 L1。实际候选以其静态 tiling、转置变体、队列深度和 `QueryHardware` 门限复核。上游 ordered 路径 UB 明细为 4096 B 的 A 暂存、512 B 的 A、32768 B 的 B 暂存、512 B 偏移及六块 256 B 工作区，共 39424 B；Host 另留 4096 B。这是该路径需求，并非芯片容量。[有序路径缓冲](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/blas/lt_matmul/arch22/lt_matmul_ordered.cpp)

设 `up(x,q)=q*ceil(x/q)`，`R=4*m*up(n,16)` 字节，`NZ(r,c)=4*up(r,16)*up(c,8)` 字节。以下为已有候选的 GM 容量合同，实际使用量随选路另记。

| 候选 | 适用动机 | 调用方工作区 |
| --- | --- | --- |
| H0 | 无额外 GM；非平凡原地需先保存旧 C | 0 |
| H1 | 通用 Cube；平凡标量直接写 D，其余可分开写乘积、执行后处理 | R |
| H2 / H4 | 转置或窄矩阵的重复装载代价高时，双侧 / 单侧打包再计算 | H2 为 R + NZ(A) + NZ(B) + 16，H4 为 R + NZ(A) + 16，NZ 按物理尺寸计算 |
| H3 | M/N 小而 K 长、输出块少时，比较四路 split-K 与额外归并的代价 | 4R + 16 |
| H5、H9、H10、H11/H12 | 短 K、转置小 M 或矩形输出的专门路径，按既有形状与硬件条件过滤 | H5/H9/H11/H12 为 R；H10 为 `4*(mp*kp+np*kp+mp*np)+496` 字节，其中 mp、np、kp 为 m、n、k 各自向上对齐到 16 的值 |

候选进入 heuristic 前核算完整布局的字节数、内部对齐余量、用户预算和任务峰值上限；预算不足时保留 H0。打包增加的 GM 流量与发射次数也计入完整调用成本。小矩阵先比较单次向量路径；大方阵比较双缓冲与直接写 D；长窄矩阵比较增加输出块数、打包和拆 K。每项取舍以同形状的精度、workspace、完整 API 所有内核时间为据。[已有算法与容量](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/blas/lt_matmul/README.md)

#### 3.2.1.3 tilingKey 规划策略

直调通过内部算法 ID、胶囊配置及 `LtMatmul22Tiling` 选择 kernel。先分空输出、纯缩放与乘积，再根据原地关系、标量、数值风险、转置对、尾块、设备资源及预算选路。显式算法解码失败返回 `INVALID_VALUE`，已识别但不支持的算法或配置返回 `NOT_SUPPORTED`（状态码均带 `ACLBLAS_STATUS_` 前缀）。空算法的固定实现以 H0 起步，有足够调用方空间时可取 H1；显式 heuristic 可产生更多候选。传给 kernel 的是按值的 m/n/k、四个有效 ld、两转置位、alpha/beta、块尺寸和临时乘积行距。此处无需图算子注册的 tilingKey。[内部 tiling 结构](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/blas/lt_matmul/arch22/lt_matmul_tiling.h)

### 3.2.2 kernel 侧设计

#### 3.2.2.1 kernel 侧实现描述

| 分支 | 有效读集合 | 对 D 逻辑区域的操作 |
| --- | --- | --- |
| m 或 n 为零 | 无矩阵 | Host 成功返回 |
| k 或 alpha 为零，beta 为零 | 无矩阵 | 写 FP32 正零，避免引入旧 C 或 A/B 的 NaN |
| k 或 alpha 为零，beta 为一 | 旧 C | 原地可直接返回，异地按 ldc/ldd 逐行逐位复制，保留有符号零及 NaN 位型 |
| k 或 alpha 为零，其他 beta | 旧 C | 一次 FP32 乘法，按 ldd 输出 |
| 乘积有效，beta 为零 | A、B | 写 alpha 乘积；alpha 为一且布局可直出时省去后处理 |
| 乘积有效，beta 非零 | A、B、旧 C | 计算乘积后用 FP32 合并；原地必须在覆盖 D 前保全旧 C |

Cube 路径以 FP32 面板作乘积、FP32 累加，关闭 HF32，按真实 ld 装载各 K 段。只在片上或工作区补齐内部形状，回写按有效范围。H1 可将暂存乘积和向量后处理分为同流两次下发，旧 C 保留到第二阶段。H0 原地 MIX 中，两 AIV 先把负责的旧 C 行段读进 UB，再通知 AIC 写乘积；收到乘积就绪事件后合并，写回完成才允许组内复用缓冲。即使尾部半块无有效元素也须参与同轮握手。核内搬入完成后才消费，搬出完成后才重用源缓冲；多 kernel 的打包、乘积、归并通过同流顺序衔接。[Cube 与 MIX 同步](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/blas/lt_matmul/arch22/lt_matmul_cube_kernel.cpp)

对小形状、放大系数与长 K 的组合、非有限标量等数值敏感情形沿用 `RequiresOrdered`。有序向量路径按行主序 CBLAS 对应的 SGEMM 分支保留 FP32 乘法、累加及 beta 初始化的顺序，避免宽累加抵消参考实现已发生的溢出。普通路径允许末位差异；扩大 tile、拆 K 或融合后处理均需复验最大绝对误差，不能仅看匹配率。

#### 3.2.2.2 Ascend C 实现流程图

```mermaid
flowchart TD
    A["Lt 入口检查句柄、描述符、标量指针和模式"] --> B{"输出为空"}
    B -->|是| Z["成功返回"]
    B -->|否| C["校验布局、活动指针、别名、算法与空间"]
    C --> K{"需要矩阵乘积"}
    K -->|否| S["按 beta 原地保留、复制、清零或缩放"]
    K -->|是| P{"有序数值回退"}
    P -->|是| V["向量按参考顺序累加并合入旧 C"]
    P -->|否| F["按算法直接取面板或先打包，分块作 Cube 乘积"]
    F --> H["按计划直写或归并部分和，按需合并旧 C"]
    S --> O["只更新有效输出，报告下发状态"]
    V --> O
    H --> O
```

#### 3.2.2.3 Ascend C 实现流程图与标杆算子流程图的差异及原因

参考程序可以复制旧 C 到私有 G，再让串行 SGEMM 原地更新。Device 端必须尊重调用方的 D 行距、workspace 容量与 stream 顺序，因此可以直接输出、分阶段合并，或在原地路径中显式等待旧 C 快照。行主序的 GPU/CBLAS 接口提供语义参照，Ascend C 在自己的物理面板上寻址，无需把完整矩阵转为列主序。CPU 的逐项加法与 Cube 分块归约运算次序不同，退化路径的位精确检查与普通路径的容差检查分别执行。

## 3.3 支持硬件

| 产品 | 目标与验证安排 |
| --- | --- |
| Atlas A2 系列，含 Atlas 800T A2 | arch22；按任务书在 910B3 取逐例性能与空间数据，可同时做精度自验 |
| Atlas A3 系列，含 Atlas 800T A3 | arch22；同一 FP32 接口与布局约束，可作精度自验设备。任务书允许自验覆盖一种款型，A3 数据不能代替指定的 A2 性能记录 |

## 3.4 算子约束限制

运行时尺寸由 Host tiling 解析，无图动态 shape 或任意视图协议。仅支持行距产生的行间 padding，各行内部连续。C/D 原地须同一基址和相同有效布局，异地时 dtype、行列、order、批信息一致；输出写操作限于每行的 n 个元素。调用方对活动矩阵提供足够的可访问设备内存。无混合精度、Bias/ReLU/GELU、列广播和多 batch 要求。任务不要求普通乘积跨算法位级确定；合法零输出、零系数及精确缩放按各自合同处理。

# 四、特性交叉分析

| 交叉条件 | 核验点 |
| --- | --- |
| no-op 与错误优先级 | 空 Adesc + m=0 返回 INVALID_VALUE；m=0 + 非 ROW 或空 D，前置检查均成功则返回 SUCCESS。未下发时 D 与 workspace 哨兵不变 |
| alpha/beta 与空指针 | alpha=0 或 k=0 时让 A/B 为空；beta=0 时令 C 为空或填 NaN。避免无效乘加或预读影响 D。beta 非零且 C 为空的拟定行为为 INVALID_VALUE |
| 原地、异地、padding | 原地旧 C 使用快照，异地可取 ldc≠ldd；比对全逻辑输出、A/B、异地 C、每行 padding 和缓冲前后哨兵 |
| 转置、尾块与拆 K | 覆盖 T/C 等价、行宽按物理矩阵选取；矩形尾块与非整 K 分段时检查边界读写与部分和顺序 |
| workspace、算法和 stream | 验证零字节、恰好容量、少一字节、16 B 对齐但非 32 B 对齐、未对齐、与活动矩阵重叠、显式算法不匹配；多流用独立 workspace 或显式事件防止串写 |
| 数值与调度 | 变化核数、tile 和打包算法时核对非有限值、最大误差位置和快路径位型。分阶段路径记录所有子 kernel 和调用状态 |

# 五、可维可测分析

## 5.1 精度标准/性能标准

**用例账目。** 任务书 §3.5、§4 写 200 条。附件 `blasLtMatmul_test.csv` 实际为 34 列、1200 个唯一 case ID，其中 1000 条精度/状态、200 条性能。按类别为 L0 13、MN 116、AB 24、LD 14、FL 24、CV 16、ED 49、EX 744、PF 200。`gpu_baseline.csv` 含 200 个非空正值，按 `(transA,transB,m,n,k)` 仅 198 个唯一键；NN 的 512³、1024³ 各重复一次且各自数值相同。按输入行和基线 ID 配对并复核参数，保留所有 200 个性能结果。任务包脚本按五字段建字典会合并重复键。[固定版本测试口径](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/test/lt_matmul/README.md)

**精度和状态。** 在 CANN 9.1.0 上以 Netlib 3.10.0 FP32 单标杆逐例验证整个逻辑 D。有限值对要求 `abs(actual-golden) ≤ 2^-13 + 2^-13*abs(golden)`，匹配率至少 0.99，同时 `max_abs_error ≤ max(1e-2,32*ULP)`。记录最差位置、两侧数值及 ULP；固定仓测试取最差位置 golden 的 FP32 间距，任务书未定义 ULP 取点，同时列出固定 0.01 上限的判定以便复核。无有限元素时记录计数零，按独立的非有限值规则核对。NaN/NaN、同号 Inf/Inf、NaN/任一 Inf 为匹配；异号 Inf 或仅一侧有限为失败。非有限值单独记录总数、匹配数，必须全匹配。alpha 为零时所有 beta 分支额外按位 EXACT；固定测试对 k=0 也按位检查。CSV 的 `mere_threshold=0.00012207031`、`mare_multiplier=10.0` 是测试工程配置，保留任务书的混合容差判据。[任务包精度条款](https://www.hiascend.com/p/resource/202610/d2ee7535fd9e4e448a89fd954a07a346.zip) · [现有比较器](https://gitcode.com/cann/ops-blas/blob/92a674c7de12f754dd1da905c667f79c7567ec91/test/lt_matmul/lt_matmul_golden.h)

正向覆盖 N/T/C 的九种组合、C/D 两种关系、两个 algo 模式、四路独立 ld 与零行距归一。尺寸按零、一、小质数、二次幂及其邻值、矩形和大尺寸扫描。补充固定种子的分布组：alpha/beta 各半取均匀 `[-5,5]` 和正态（均值 `[-5,5]`，标准差 `[0.1,2]`），A/B/C 覆盖各半均匀与正态并另设 Inf、NaN、极值、有符号零；CSV 固定标量与填充 token 本身不能证明分布占比。另列四个 layout 单独损坏、原地行距不一致、损坏算法、非法流、未对齐 workspace 及空维度与多项错误组合。负向用例先核对状态码和写保护。任务书将 beta 非零且 C 为空、算法支持性校验列为待确认，附件对前者期望 INVALID_VALUE，固定版本已校验两者；分别记录合同、实测及待确认项。容量不足例应选确实需要大于传入容量的显式算法。

**性能。** 每个 `TC_PF` 单独在 Atlas 800T A2 (910B3) 预热 5 次，随后收集 60 个成功且设备记录完整的调用。每次用 `msprof op` 的 `Task Duration(us)` 汇总同次 API 的所有内核，含打包、尾块、归并与后处理；不把 warmup、CPU golden 或内存分配计入。记录原始样本、缺样和失败原因，失败样本不可记作零耗时。前 10 次与全部 60 次均报告算术均值，确保任务书 §3.3 的 10 次、§4/§7 的 >10 次、附件 README 的 >50 次均有记录。

| 依据 | 逐例判据及证据处理 |
| --- | --- |
| 任务书 §3.3 | 前 10 次均值 ≤ `1.25*GPU_us`，即 `GPU_us/NPU_us ≥ 0.8`，其中 `GPU_us=1000*gpu_ms` |
| 任务书 §7 | A2 还要求达到 GPU 性能；对 60 次均值另判 `GPU_us/NPU_us ≥ 1.0`。两列均保留，任一未满足或基线未确认均不能给出无条件达标结论 |
| 附件基线 | README 分别写 A100 和 NVIDIA P102-100（CUDA 12.5），又称待回填；实际 200 行已填值，仅能核实数值，机型与测试条件待原始记录确认 |
| 附件脚本 | `verify_performance.py` 以 0.8 为阈值，解析 GTest 整数 ms，打印表头却标 NPU_us，零耗时或无参照可记 NO_REF；只作排查线索。验收采用设备采样、单位换算及逐例完整性核对 |
| 空间 §3.4 / §4 | 每例记录 heuristic 请求量、调用方分配量、实际使用峰值及 GPU 同口径峰值。分别判 NPU workspace 峰值 ≤ 输入输出总字节的 1.2 倍、≤ GPU workspace 峰值的 1.2 倍。附件无 GPU workspace 列，第二项待取证 |

空间分母同时列出逻辑字节数与按有效 ld 计算的物理跨度，对 C==D 去重，注明 beta=0 时 C 是否分配，避免 padding 或别名虚增允许值。GPU workspace 为零时直接比较两侧字节数；未知时标记缺证。例如首行的 129.383 µs 对应 §3.3 耗时上限 161.72875 µs、§7 上限 129.383 µs。首四项基线为 1024³ NN 129.383 µs、2048³ NN 972.992 µs、4096³ NN 7218.180 µs、1024³ TN 132.411 µs，均为附件数值换算。

`verify_accuracy.py` 调用 GTest 并解析文本，零条结果时仍可能以成功退出。验收先按 ID 对账，要求每例都有唯一结果，核对进程、逐例状态、数值指标、保护区及 stream 完成状态。自测材料应附可复现步骤、版本、源码与构建标识、参数与种子、精度和性能分表、原始日志、截图及 workspace 明细。本文给出验证方案，设备结果待测。

## 5.2 兼容性分析

复用现有 16 参数声明、状态码和算法描述符；A2/A3 对 HOST 标量、ROW、单 batch、默认 epilogue 的约束只在 arch22 分支生效。arch35 共用入口但有独立的能力范围和校验顺序，回归时分别固定设备、构建和算法对象。旧 layout 的 `ld=0` 在执行时归一，保留描述符原值。对 H10 显式容量豁免的收紧须覆盖旧调用者并在接口说明中标出；已有行为与任务书未取得一致之前，分别报告结果。任何候选算法均以相同公共入口、精度和性能口径复验。
