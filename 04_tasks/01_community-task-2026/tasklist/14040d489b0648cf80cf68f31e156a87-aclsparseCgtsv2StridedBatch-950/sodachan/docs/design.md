# 需求背景

## 需求来源

CANN 2026 年 12 月社区任务「aclsparseCgtsv2StridedBatch 算子开发（950）」。按任务书在 `cann/ops-sparse` 增加 complex64 固定跨度批量三对角求解，提供与 CUDA 12.6.3 cuSPARSE `cusparseCgtsv2StridedBatch_bufferSizeExt`、`cusparseCgtsv2StridedBatch` 对应的 ACLSparse C 接口。[任务页](https://www.hiascend.com/activities/task-center/details/14040d489b0648cf80cf68f31e156a87) · [任务讨论](https://atomgit.com/cann/ops-sparse/discussions/29) · [cuSPARSE 12.6.3 手册](https://docs.nvidia.com/cuda/archive/12.6.3/pdf/CUSPARSE_Library.pdf#page=138)

## 背景介绍

网格线扫描和隐式时间推进会求解多组相互独立的三对角系统。固定跨度使每个系统的系数和右端项在各自缓冲区内连续存放，允许批间保留对齐填充。解复用右端项缓冲区，便于后续迭代直接读取。工程内已有实数固定跨度三对角接口。本任务补充 complex64 公共类型和按数据类型命名的复数入口。[现有实数算子文档](https://gitcode.com/cann/ops-sparse/blob/master/sparse/gtsv2_strided_batch/README.md)

# 需求分析

## 需求描述

使用 Ascend C 在 950 系列设备上并行求解同阶的 complex64 三对角系统。调用者先查询 workspace 所需字节数，再向句柄绑定的 stream 异步提交求解。只读系数，解原位写回 `x` 各批次的有效行。

## 需求拆解

1. 在公共头声明复数 ABI、查询入口与求解入口，实现参数校验和运行时状态映射。
2. 按系统分核，为短、中、长系统选择无主元交换的求解路径，覆盖非幂次阶数与带填充的布局。
3. 以 ATK 的固定与随机集合验证精度。在同一物理布局和调用范围下，逐例与任务包 GPU 标杆比较 kernel 中位耗时。
4. 验证原位写回、输入与填充保护、流绑定、异常参数和资源清理，记录实际 workspace、设备内存和片上资源。

# 详细设计

## 算子分析

### 数学公式

对第 `b` 个系统，各数组的基址偏移为 `base = b * batchStride`。从原 `x[base+i]` 读得右端项 `r_i`，求解 `dl_i y_(i-1) + d_i y_i + du_i y_(i+1) = r_i`，再写回 `x[base+i] = y_i`。索引 `i` 取 `0..m-1`，每批的 `dl_0`、`du_(m-1)` 由调用者设为零。

归一化 CR/PCR 以步长 `s` 表示当前行，记 `a_i y_(i-s) + y_i + c_i y_(i+s) = r_i`。消去左右邻行后，新主元 `q = 1 - a_i c_(i-s) - c_i a_(i+s)`，新右端项 `r' = r_i - a_i r_(i-s) - c_i r_(i+s)`，新下、上对角系数分别为 `-a_i a_(i-s)` 和 `-c_i c_(i+s)`。再除以 `q`，步长翻倍。缺少的邻行项按零计。回代时用已求出的相邻两行与先前保留的奇数行方程计算该行解。

长系统使用无选主元 Thomas 法。设 `p_0=d_0`、`r'_0=r_0`。逐行求 `f_i=dl_i/p_(i-1)`、`p_i=d_i-f_i du_(i-1)`、`r'_i=r_i-f_i r'_(i-1)`。先求末行 `y_(m-1)=r'_(m-1)/p_(m-1)`，再由 `y_i=(r'_i-du_i y_(i+1))/p_i` 反向回代。

### 支持数据类型

公共类型 `aclsparseComplex64` 由相邻的 `float real` 和 `float imag` 组成，大小 8 B，成员偏移 0 B 和 4 B。公共头通过 C11 与 C++ 静态断言检查 ABI。内核直接操作这两个 FP32 分量，复乘减采用 FMA。复除在常用范围按平方模计算，风险区间采用指数缩放，另处理纯实和纯虚分母。

### 支持形状

四个数组均为一维设备缓冲区。每个数组的最小容量为 `(batchCount - 1) * batchStride + m` 个 complex64，同一调用内所有系统共享 `m` 与 `batchStride`。支持 `m >= 3`、`batchCount > 0` 与 `batchStride >= m`。

## 算子实现

### 实现方案

公共声明位于 `include/cann_ops_sparse.h`。Host 和 Kernel 位于 `sparse/cgtsv2_strided_batch/arch35`，测试位于 `test/cgtsv2_strided_batch`。

```c
aclsparseStatus_t aclsparseCgtsv2StridedBatch_bufferSizeExt(
    aclsparseHandle_t handle, int m,
    const aclsparseComplex64* dl, const aclsparseComplex64* d,
    const aclsparseComplex64* du, const aclsparseComplex64* x,
    int batchCount, int batchStride, size_t* bufferSizeInBytes);

aclsparseStatus_t aclsparseCgtsv2StridedBatch(
    aclsparseHandle_t handle, int m,
    const aclsparseComplex64* dl, const aclsparseComplex64* d,
    const aclsparseComplex64* du, aclsparseComplex64* x,
    int batchCount, int batchStride, void* workspace);
```

| 参数 | 含义与约束 |
| --- | --- |
| `handle` | ACLSparse 有效句柄，提供绑定的设备 stream |
| `m`、`batchCount`、`batchStride` | 分别为阶数、系统数、系统间 complex64 元素跨度，均使用有符号 `int` |
| `dl`、`d`、`du` | 下、主、上对角线设备地址，只读，可以共享彼此的存储 |
| `x` | 设备 RHS 地址，成功求解后有效行原位保存解。可写区与所有系数缓冲区分离 |
| `bufferSizeInBytes` | 有效 host 输出指针，查询成功时写入所需字节数 |
| `workspace` | 求解临时设备区。查询返回正值时须满足容量、128 B 首地址对齐和不与数据区重叠的要求。查询为零时可传空指针 |

#### 3.2.1 Host 侧设计

查询和执行复用校验逻辑。用 64 位计算单数组最小元素数，检查乘以 8 后不超过 `ptrdiff_t` 范围。校验地址非空、自然对齐、末端地址及可写区交叠，获取句柄 stream 和设备 AIV 核数。查询仅计算所需 workspace，执行使用调用方提供的空间并在句柄 stream 上 enqueue 一个求解 kernel。调用者在 stream 完成前保留数据及 workspace，复跑时先在正确的流顺序中恢复 RHS。

| 情况 | Host 状态 |
| --- | --- |
| 有效查询或提交 | `ACL_SPARSE_STATUS_SUCCESS` |
| 空查询输出指针 | `ACL_SPARSE_STATUS_INVALID_VALUE`，查询优先检查该参数 |
| 空句柄 | `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` |
| 尺寸非法、跨度或地址溢出、数据指针空或错对齐、禁止的重叠、必需 workspace 空或错对齐 | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 无法取得 AIV 核数 | `ACL_SPARSE_STATUS_INTERNAL_ERROR` |
| 求解 kernel 提交失败 | `ACL_SPARSE_STATUS_EXECUTION_FAILED` |

获取 stream 失败时原样返回库状态。异步执行状态由调用方同步 stream 时检查。裸指针 ABI 由调用者保证分配容量。自验适配层在交出地址前检查张量 dtype、设备、形状、连续性与对齐后的容量，工作区申请失败时释放已创建的句柄。

##### 1. 分核策略

`blocks = min(batchCount, AIV 核数)`。编号为 `k` 的 AIV 处理 `[floor(k * batchCount / blocks), floor((k + 1) * batchCount / blocks))`。每批始终在一个 AIV 内完成，分核计算和 GM 索引均使用 64 位。不同 AIV 的 RHS 写回及 workspace slot 互相独立。

##### 2. 数据分块和内存优化策略

| 阶数 | 片上数据和全局工作区 |
| --- | --- |
| `m <= 128` | 每个 warp 独立处理一个系统，方程保存在寄存器。用户 workspace 为 0 B |
| `129 <= m <= 4096` | 每个活跃 AIV 使用三个 4096 个 complex64 容量的 UB 数组，分别保存下对角线、上对角线与 RHS，合计 98,304 B，32 B 对齐。用户 workspace 为 0 B |
| `m > 4096` | 每个活跃 AIV 复用一个 GM slot 保存修正后的主对角线，前向 RHS 保存在 `x` 有效区。用户 workspace 为 `128 * ceil(m / 16) * blocks` B |

GM slot 大小由 16 个 complex64 的粒度取整。用户 workspace 查询仅覆盖算法需要调用者提供的空间。随句柄分配的 4 MiB、Torch 封装用于计时外复位的 RHS 备份、分配器块和运行时开销按实际分配事件计入 HBM。

##### 3. tilingkey 规划策略

Host 传入阶数、批数、跨度及 slot 元素数，kernel 按 `m` 分派。短系统的三个区间为 `3..32`、`33..64`、`65..128`，分别用每 lane 1、2、4 行的模板。中等系统在 `129..511` 使用每组 128 线程，在 `512..4096` 使用每组 256 线程。更长系统使用每块单线程的 Thomas 路径。

#### 3.2.2 Kernel 侧设计

1. 短系统使用寄存器内循环约简和 warp shuffle。每 lane 多行时先约简至每 lane 一行，再由 warp 执行 PCR，随后回代。归一路径合用一次复倒数，一般路径保留原对角系数参与消元。满足对齐和有效行条件时使用 `float2` 或 `float4` 装载及写回，尾部使用细粒度访存。
2. 中等系统由线程组从 GM 并行装入有效行并归一化至单位主对角线。在 UB 中逐级保留偶数行，经块内同步推进 CR，剩余行数不超过 32 后用 warp PCR 求粗层解。回代逐层恢复奇数行。最终每组只写回 RHS 的 `m` 个解。
3. 长系统逐行消元，最近的主元与右端项留在寄存器。前向结果和修正主元分别放在 RHS 有效区与该块的 slot，随后反向回代。每块串行复用 slot 处理后续系统。
4. 所有路径按各批实际阶数判断边界，并仅写 `x` 的有效区和分配给本块的临时区。以最小合法跨度和带保护区的分配验证端点访存。

```mermaid
flowchart TD
    A["校验参数并获取句柄 stream"] --> B{"查询或执行"}
    B -->|查询| C["返回 workspace 字节数"]
    B -->|执行| D["校验必需的 workspace 并提交求解 kernel"]
    D --> E{"按系统阶数分派"}
    E -->|"3..128"| F["warp 内 CR、PCR 与回代"]
    E -->|"129..4096"| G["UB 内归约、warp PCR 与分层回代"]
    E -->|"> 4096"| H["GM slot 保存主元并执行 Thomas"]
    F --> I["原位写回各批有效区"]
    G --> I
    H --> I
```

## 支持硬件

| 平台 | 角色 | 自验状态 |
| --- | --- | --- |
| Ascend 950PR | 功能、精度、性能及内存正式验收平台 | Ascend950PR_9579、CANN 9.2.2 已构建并运行 |
| Ascend 950DT | 兼容性目标 | 待实机验证 |

## 算子约束限制

- `dl` 首元素与 `du` 尾元素由调用方初始化为零。裸指针接口以调用者保证的设备分配、数据类型和容量为前提。
- 算法使用无主元交换的消元。普通验证使用有限、非奇异且数值稳定的输入。奇异或不稳定系统，以及语义未定义的非有限输入，单独保存返回状态与输出诊断。
- 长系统的 GM workspace 公式随 `m` 和可用 AIV 核数增大。验收尺寸按任务书核对 `min(112 MiB, 实查设备 L2 容量)`。更大调用由查询返回实际需求。

# 可维可测分析

## 精度标准/性能标准

| 验收项 | 标准与方法 | 本次 950PR 自验 |
| --- | --- | --- |
| 公共 ABI 与算子契约 | 原生 GTest 检查复数读写及除法、参数与边界。原生验算覆盖原位写回、系数、填充与保护区。适配层检查两条实际 stream、重复调用和工作区申请失败后的清理 | GTest 3/3、原生边界 5/5、适配层 5/5。资源不足通过注入分配失败验证清理 |
| 普通精度 | 固定 200 与现场随机 800 条 ATK 用例共用官方生成和运行流程。独立 CPU complex128 Golden 对照，分别核对实部和虚部，逐分量容差为 `2^-13 * (1 + abs(golden))`，通过比例至少 0.99，最大绝对误差按任务书 ULP 上限校验 | 固定 200/200、随机 800/800。可比较分量最低逐例通过率 100% |
| ACC 与特殊值 | 两套 ATK 文件各含 ACC-001（257/8/272）、ACC-002（4096/32/4096）、ACC-003（63/17/80）。按任务书单列特殊值与奇异诊断，同时比较同批内定义明确的系统 | 保留实际采样与映射分布、独立残差、CPU/NPU 输出和特殊系统分类 |
| 性能 | 共用冻结 203 例布局和输入指纹，每例预热 10 次、正式采样 30 次，以 CANN trace 重算全部设备求解 kernel 的中位耗时。逐例要求任务包 GPU kernel / 950PR kernel ≥ 0.30 | 203/203 达门槛，最低比值 0.3267。Event 单列 |
| 内存 | 逐例保存输入就绪基线、峰值、额外量和分配来源。异构对照要求同口径原生 GPU 数据，大规模场景另核对 GPU 绝对峰值比例或片上实际工作区 | 203 例用户 workspace 查询均为 0 B。201 例 HAL 与 ACL 快照观测额外量均 ≤ 16 MiB，P-001 与 P-003 的 HAL 额外峰值均为 26 MiB。同口径 GPU 原生内存对照待验证 |

在任务包 512 MiB 专项中，950PR 查询用户 workspace 为 0 B。设备构建产物的链接与重定位 ELF 确认每活跃 AIV 声明 96 KiB 静态 UB，HAL 观测额外峰值为 134 MiB。任务书示例 `65536 / 1024 / 65552` 的最小物理 I/O 为 2,148,007,424 B，已通过一次原位求解及保护区检查，workspace 实查 29,360,128 B。ACL 查询设备 L2 为 134,217,728 B。该示例的 GM workspace 驻留范围待验证。

## 兼容性分析

新增接口通过 `extern "C"` 导出，公共头用 C11 与 C++17 分别编译、链接并运行了调用探针。设备内核依赖 950 构建目标的 arch35 SIMT 能力，性能和数值结论对应本次 950PR 环境。ATK 和性能采集使用同一自验分支中的适配器，CUDA 冻结标杆沿用任务包发布值。
