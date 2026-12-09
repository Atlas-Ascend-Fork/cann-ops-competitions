# aclsparseCgtsvInterleavedBatch 算子设计（Ascend 950）

## 1. 需求背景

本任务在 Ascend 950 上用 Ascend C 求解一批独立的复数三对角方程组。隐式网格更新可按相同方程行连续存放多个系统，用一次调用求得各系统的解，并复用右端项缓冲区。交付目标为 950PR 和 950DT，正式功能、精度、性能和内存验收在 950PR 上进行。[任务详情与附件](https://www.hiascend.com/activities/task-center/details/b5a36659572745859a4bcdd5fd080a77)

设计基线为 `cann/ops-sparse` 的 `cf568b67061cc9d323d3438be697500448d76159`。现有 `sparse/gtsv_interleaved_batch/arch35/` 提供 FP32 的线程到 batch 映射、绑定流下发及 Thomas 内核，其 Host 对 algo 1、2 返回 NOT_SUPPORTED。现有 `aclsparseCgtsv2` 面向另一组接口与布局。拟在交错算子目录增加复数入口、三个求解内核及对应测试。[FP32 交错接口实现](https://gitcode.com/cann/ops-sparse/blob/cf568b67061cc9d323d3438be697500448d76159/sparse/gtsv_interleaved_batch/arch35/gtsv_interleaved_batch_host.cpp)

## 2. 需求分析

### 公开接口与布局

在 `include/cann_ops_sparse.h` 增加以下 C ABI。基线已有成员为 `x/y` 的 `aclsparseComplex` 和别名 `aclsparseComplex_t`。本接口使用任务规定的 `aclsparseComplex64`，统一在公共头提供 `float real, imag`，验证大小为 8 字节、成员偏移分别为 0、4。既有类型仍可按原成员名编译。设备侧按两个 FP32 分量加载，避免依赖不同结构体间的指针别名。[公共头基线](https://gitcode.com/cann/ops-sparse/blob/cf568b67061cc9d323d3438be697500448d76159/include/cann_ops_sparse.h)

```cpp
aclsparseStatus_t aclsparseCgtsvInterleavedBatch_bufferSizeExt(
    aclsparseHandle_t handle, int algo, int m,
    const aclsparseComplex64* dl, const aclsparseComplex64* d,
    const aclsparseComplex64* du, const aclsparseComplex64* x,
    int batchCount, size_t* bufferSizeInBytes);

aclsparseStatus_t aclsparseCgtsvInterleavedBatch(
    aclsparseHandle_t handle, int algo, int m,
    aclsparseComplex64* dl, aclsparseComplex64* d,
    aclsparseComplex64* du, aclsparseComplex64* x,
    int batchCount, void* workspace);
```

四个设备数组形状均为 `[m,batchCount]`，元素偏移为 `r*batchCount+b`。每个系统满足 `dl[r,b]*X[r-1,b] + d[r,b]*X[r,b] + du[r,b]*X[r+1,b] = B[r,b]`，首行的下对角、末行的上对角为零。例如两组二阶系统的 RHS 排列为 `[B00,B01,B10,B11]`，系统 0 访问元素 0、2。参数 `x` 在同一地址从 RHS 更新为解。执行 ABI 中的三条对角线保留可写指针签名，计算过程中仅从中读取。

### 参数和错误边界

查询及执行共用一份尺寸和算法校验，依次检查 handle、algo∈{0,1,2}、m≥1、batchCount≥1、必要指针，并用受检的宽整数计算元素数、字节数、分段偏移和向上对齐。查询写入 Host 的 `size_t`。执行还检查工作区的 128 字节对齐、非零需求时的空指针，以及会使写区覆盖输入的区间重叠。Torch 适配层持有张量元数据，校验设备、complex64、交错连续步长、可访问长度和 workspace 剩余容量。裸指针 ABI 没有长度参数，容量不足专项由带容量的适配器及设备内存工具覆盖。

非法参数在下发前返回库状态。合法调用在 handle 的 stream 上异步排队，区分 enqueue 失败、资源不足及同步后才可见的设备错误。数据相关的奇异性按系统在测试报告中分类；函数返回成功下发不表示每个系统均有唯一解。

## 3. 详细设计

### Host 调度与内存所有权

Host 获取当前架构与可用 AIV 核数，按 algo 选择内核，把 m、batchCount、每核处理的批宽、工作区分段传给设备。每个活跃 lane 负责一个独立系统，沿行推进，同一轮相邻 lane 的 GM 地址连续。尾批按有效 lane 掩码读写。短批时按可用系统数启动，长批时按块遍历后续批组。同一块完成一组的回代后才复用其工作区，各块拥有互不重叠的槽位。调用方持有所有 GM 缓冲区直到对应 stream 完成。测试用两个 stream 和独立 workspace 核对并发调用。

### 三种复数求解路径

| algo | 前向计算 | 回代与边界 |
| --- | --- | --- |
| 0 Thomas | 对每组令 `p₀=d₀`、`c'₀=du₀/p₀`、`y₀=B₀/p₀`。后续行算 `pᵣ=dᵣ−dlᵣ*c'ᵣ₋₁`、`yᵣ=(Bᵣ−dlᵣ*yᵣ₋₁)/pᵣ`，仅在存在下一行时计算 `c'ᵣ=duᵣ/pᵣ`。 | `x` 保存 y，自末行按 `Xᵣ=yᵣ−c'ᵣ*Xᵣ₊₁` 回写。遇零主元或对舍入敏感的系统记录 Thomas 诊断，保持本次算法选择。 |
| 1 部分选主元 LU | 在第 r 列比较更新后的对角元与下一行下对角元的复数模。较大者作主元，等模保留当前行。需交换时同时交换两行有效带段和 RHS，再用消元因子更新下行及 RHS。行交换引入第二条上对角，显式保留填充项。 | 前向时已作用行交换，反向按对角、第一和第二上对角解三带上三角系统。用首主元为零且下一行非零的可逆二阶例强制触发换行，核对解及残差。 |
| 2 QR | 对相邻行构造酉 Givens 旋转 `[[c,s],[-conj(s),c]]`。令 `a,b` 为待消元的两个数，`h=hypot(abs(a),abs(b))`。当 h 非零，取 `u=a/abs(a)`（a 为零时取 1），`c=abs(a)/h`、`s=u*conj(b)/h`；双零取恒等旋转。对有效带段和 RHS 应用同一旋转。 | 保留 R 的对角及两条上对角，回代原位生成 X。测试非零虚部、共轭方向、零旋转以及末两行的截断。 |

复数除法采用 Smith 分支，例如分母 `c+id` 满足 `|c|≥|d|` 且非零时先取 `r=d/c`，再用 `c+d*r` 计算实虚分量；另一支交换主次分量。模长与旋转使用缩放 hypot 以降低平方溢出风险。先在 950PR 运行最小 Kernel，逐项对双 FP32 读写、复除、Thomas 分支与递推、QR 开方或 hypot 留存独立 Golden 与设备输出。m=1 时三条路径均退化为一次复除；m=2 时回代只读取确实存在的上对角。

### 工作区预算

短系统在每核 UB 能容纳全部回代数据时采用片上路径。长系统按批组复用 GM 工作区，三条输入对角线始终只读，变换后的 RHS 保存在 x。设 `W` 为同时在途的系统槽数，`P=align128(8*m*W)`。Thomas 暂存归一化上对角，设计上界为 P；LU 和 QR 各暂存上三角的三个复数带，上界为 3P。m=1 或全片上路径返回 0。查询与执行调用相同的规划函数确定 W 和段偏移；选择 W 时先计入每核 UB 临时量和独立分段的对齐开销。初版以 8 MiB 为分批 GM 暂存目标，容量允许时才扩大并行度，至少保留一个完整系统的槽位。数值上界、实际查询值与 HBM 采样分别入表。

## 4. 可维可测分析

### 精度与功能

- 原始固定 JSON 含 200 例（seed 1223），已核对 SHA256 为 `7a74f191987c5e8f392126a1756b6087e90139e1e20d9736356ae0b30b9a5147`。现场用最新发布的同一 ATK wheel 经 `atk case` 生成独立随机 800 例，再以 `atk task`、`cpu_npu` 跑两套。记录 wheel、seed、采样配置、设备和用例哈希。
- 对照附件独立 CPU complex128 带状 QR Golden，计算各系统 AX−B 残差。实部、虚部分别要求 `|a−g| ≤ 2^-13*(1+|g|)` 的元素比例至少 0.99，且最大有限绝对误差不超过 `max(1e-2,32*ULP(g_low))`。按最大误差位置的 Golden 经 RNE 转 float32 取朝正无穷的间距，在有限端点用相邻有限值间距。特殊值单列 NaN/Inf 位置与 Inf 符号；奇异或未定义系统保留分类，同批其余有定义系统仍对照 Golden。
- 官方生成器对 ACC-001（257×32）、ACC-002（2048×64）、ACC-003（63×17）各固定一项 algo，分别为 0、1、2。保留原始集合，另补任务书指定的组合，三场景对应 {0,1,2}、{1,2}、{0,1,2}。另测 m=1/2/3、单批、非整批、需换主元、近奇异、重复调用及异常参数。检查 x 地址、系数逐字节快照、保护区和批间隔离。
- 在附件 `DECEMBER_NPU_ADAPTER` 的 `execute` 和 `prepare` 入口调用真实公共符号，绑定 Torch 当前 stream。通过 C/C++ 调用及动态链接验证导出、结构体布局、工作区不足和对齐。对照基线复跑原有 FP32 交错接口及既有复数调用。

### 性能与内存

冻结清单 `official_performance.json` 的 203 个 case_index、case_id 和 spec 已与 GPU CSV 逐项匹配。GPU 使用 CUDA Toolkit 12.6.3 对应的 cuSPARSE，双方保持相同 algo、输入指纹、Torch 封装及物理布局。每例预热至少 10 次，正式至少 30 次。还原 RHS、准备输入和分配 workspace 在计时外完成；每次调用先求其全部计算 Kernel 耗时之和，再对多次调用取中位数，逐例要求 GPU/NPU ≥ 0.3。Event 在绑定 stream 上另行报告。以下为附件 GPU Kernel 中位数，NPU 数值待采集。

| 用例 | m × batchCount | algo | GPU Kernel（µs） |
| --- | --- | --- | ---: |
| P-001 | 1024 × 128 | 1 | 439.5590 |
| P-002 | 4093 × 64 | 2 | 2539.1475 |
| P-003 | 127 × 4096 | 0 | 89.2495 |

所有规模按同一时序采集输入就绪时 HBM 基线、运行总峰值和相对基线的额外峰值，关联 Torch、库及运行时原生分配。要求 NPU 额外峰值 ≤ `max(16 MiB,1.5×GPU额外峰值)`。物理 I/O 为 `32*m*batchCount` 字节，其中 x 只计一次。额外的 4096×4096 专项为 512 MiB，超过 500 MiB，采用任务书 §3.4 的工作区路线。当前实现对 m≤4096 分批并将四个复数带缓存在每核 128 KiB UB，GM 调用方工作区需求为 0；更长的系统使用上文的分段暂存。计划逐算法记录实际查询、内存轨迹和目标核命中。设备 0 的 `ACL_DEV_ATTR_L2_CACHE_SIZE` 查询返回 134217728 B，按任务书规定取 112 MiB（117440512 B）为上限。设备内存检查选中目标核，覆盖尾批和工作区边界，保留核启动次数和诊断。

### 兼容性与验证状态

工程沿用现有 arch35 选择、handle 和 stream 机制，新增接口文档、算子 README、API 列表及 UT/ST。分别在 950PR、950DT 记录可运行性，在 950PR 归档正式验收结果、驱动/固件、CANN、编译器、Torch/torch_npu、ATK、源码提交和原始日志。当前已核对源码基线、任务附件和本机环境（Ascend950PR，CANN 9.2.2）；三个算法和最小验证 Kernel 已构建，设备输出、性能和运行期间内存峰值待 950PR 实测。

## 5. 参考资料

- [任务中心及任务书、验收脚本、GPU 标杆](https://www.hiascend.com/activities/task-center/details/b5a36659572745859a4bcdd5fd080a77)
- [ops-sparse 贡献指南](https://gitcode.com/cann/ops-sparse/blob/master/CONTRIBUTING.md)
- [CANN 混合容差标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)
- [ATK 发布仓](https://gitcode.com/AscendTest/ATK)
