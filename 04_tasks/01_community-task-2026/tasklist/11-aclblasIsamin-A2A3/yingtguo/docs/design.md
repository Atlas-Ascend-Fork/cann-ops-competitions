# aclblasIsamin 算子设计文档

| 项目 | 内容 |
| --- | --- |
| 算子名 / 接口名 | aclblasIsamin / aclblasIsamin |
| 所属社区任务 | 11-aclblasIsamin-A2A3 |
| 适配硬件 | Atlas A2/A3（arch22） |
| 工程模式 | Ascend C kernel 直调（host 入口 + 校验 + tiling + device kernel） |
| 实现落位 | `blas/iamin/arch22/` |
| 测试落位 | `test/isamin/arch22/` |
| 开发者 / 团队 | yingtguo |
| 文档状态 | 待评审 |

> 说明：本设计文档在 AI 辅助下编写，任务事实取自同一任务下已合入的设计文档（见“六、参考资料”）。本文为设计阶段文档，尚未上板实测，不含作者实测数据。

# 一、需求背景

## 1.1 需求来源
- 任务批次：2026 年 11 月社区任务，任务目录 `11-aclblasIsamin-A2A3`。
- 交付仓库：cann/ops-blas。交付件为 `blas/iamin/arch22/` 下的 host/kernel/tiling 源码，以及 `test/isamin/arch22/` 下的测试工程与 `test/isamin/CMakeLists.txt` 的 arch22 注册。
- 验收流程：按社区任务流程提交 PR 合入，需通过精度与性能两项门槛。

## 1.2 背景介绍

### 1.2.1 算子功能与算子分析
- 功能：在单精度实数向量中定位绝对值最小的元素，返回其 1-based 下标；并列时取最先出现者。
- 公式：`result = 1 + min{ i : |x[i·incx]| = min_k |x[k·incx]| }`，i 为 0 基逻辑下标，物理下标为 `i·incx`。
- 输入输出：x 为 Device 只读 FLOAT32 一维向量，物理长度 `1+(n−1)·|incx|`；result 为 Device 侧 INT32 标量。
- 数据类型：x 仅 FLOAT32，result 仅 INT32，无混合精度路径。
- 计算量与访存量：约 n 次取绝对值与比较，访存 `4n` 字节（按 incx=1 计），属典型 memory-bound 归约，性能上限由 GM 带宽决定。

### 1.2.2 标杆算子支持的数据类型和数据格式
| 维度 | 标杆 cublasIsamin | 本算子 aclblasIsamin |
| --- | --- | --- |
| 输入 dtype | float32 | float32 |
| 输出 dtype | int32 | int32 |
| 存储格式 | 一维连续 + 步长 | 一维连续 + 步长 |
| 步长约束 | 支持任意非零步长 | 仅 incx≥1，incx<1 快速返回 |
| 输出位置 | Host 指针 | Device 标量 |

### 1.2.3 标杆算子实现描述
1. 校验 handle、n、指针合法性，n<0 报错。
2. n=0 或 incx<1 时直接写 result=0 返回成功。
3. 以首元素绝对值为初始最小值，顺序扫描后续元素。
4. 逐元素取绝对值，严格小于当前最小值时更新最小值与下标，保证并列取最先出现。
5. 输出下标加 1 写入 result。

### 1.2.4 标杆算子实现流程图
```text
开始
  │
  ├─ handle 为空? ──是──> 返回 HANDLE_IS_NULLPTR
  ├─ n < 0? ──是──> 返回 INVALID_VALUE
  ├─ result 为空? ──是──> 返回 INVALID_VALUE
  ├─ n == 0 或 incx < 1? ──是──> result = 0，返回 SUCCESS
  ├─ x 为空? ──是──> 返回 INVALID_VALUE
  │
  ▼
minAbs = |x[0]|，idx = 0
  │
  ▼
i = 1 → n-1 顺序扫描：|x[i·incx]| < minAbs ? 更新 minAbs/idx
  │
  ▼
result = idx + 1，返回 SUCCESS
```

### 1.2.5 现状分析
- `blas/iamin/arch35/` 已有同族 isamin 实现（950PR），算法、host 校验口径与 tiling 结构可移植。
- `blas/iamax/arch22/` 的 isamax 已合入，提供 arch22 目录分层与 CMake 接入样例。
- `include/cann_ops_blas.h` 中 `aclblasIsamin` 声明已存在，本任务不改公共头。
- 缺口：arch22 下无 isamin 实现，`test/isamin/CMakeLists.txt` 仅注册 arch35 分支。本任务新增 arch22 实现与测试注册。

# 二、需求分析

## 2.1 需求描述
在 Atlas A2/A3 上用 Ascend C kernel 直调实现 aclblasIsamin：FLOAT32 向量绝对值最小索引归约，输出 1-based INT32，结果与 CPU 参考实现逐位一致；n=0 或 incx<1 快速返回 result=0；NaN 不参与最小值比较；平均单次耗时不超过 GPU 标杆的 1.25 倍。

## 2.2 需求拆解
| 编号 | 需求 | 设计对应章节 |
| --- | --- | --- |
| R1 | 接口与参数校验顺序、返回码对齐标杆 | 2.5.1、3.1 |
| R2 | 多核划分与 UB 分块 tiling | 3.2.1.1、3.2.1.2 |
| R3 | 核内局部 argmin（严格小于 + NaN 跳过） | 3.2.2.1 |
| R4 | 跨核汇总得全局最小索引 | 3.2.2.1 |
| R5 | 快速返回路径 result=0 | 3.2.1.3、3.4 |
| R6 | 精度 bit-exact、性能 ≤1.25× 标杆 | 5.1、5.2 |
| R7 | arch22 测试工程与 CMake 注册 | 5.2 |

## 2.3 外部组件依赖
| 组件 | 用途 | 说明 |
| --- | --- | --- |
| CANN Ascend C 基础库 | 向量指令、DataCopy、SyncAll 同步 | kernel 侧依赖 |
| aclblas handle / stream | 异步执行上下文 | host 侧依赖 |
| GTest 框架 | 测试用例组织 | 测试工程依赖 |
| msprof op | 性能采集 | 验收口径依赖 |

## 2.4 内部适配模块
| 模块 | 文件 | 职责 |
| --- | --- | --- |
| Host 入口 | `isamin_host.cpp` | 参数校验、快速返回、tiling 计算、kernel 下发 |
| Tiling 结构 | `isamin_tiling_data.h` | 传递 n、incx、各核区间、汇总缓冲偏移 |
| Kernel 入口 | `isamin_kernel.cpp` | 局部归约与跨核汇总 |
| Kernel 声明 | `isamin_kernel.h` | kernel 函数原型 |

## 2.5 需求模块设计

### 2.5.1 Ascend C 算子原型（接口定义）
```cpp
aclblasStatus_t aclblasIsamin(aclblasHandle_t handle, int n, const float* x, int incx, int* result);
```
| 参数 | 方向 | 类型 | 含义与约束 |
| --- | --- | --- | --- |
| handle | 输入 | aclblasHandle_t | 库上下文，携带 stream；为空返回 HANDLE_IS_NULLPTR |
| n | 输入 | int | 元素个数；n<0 返回 INVALID_VALUE；n=0 快速返回 |
| x | 输入 | const float* | Device 只读向量；n>0 且 incx≥1 时为空返回 INVALID_VALUE |
| incx | 输入 | int | 步长；incx<1 快速返回；`(n−1)·incx` 超 int32 返回 INVALID_VALUE |
| result | 输出 | int* | Device 标量；任意 n 下为空返回 INVALID_VALUE |
| 返回值 | — | aclblasStatus_t | SUCCESS / HANDLE_IS_NULLPTR / INVALID_VALUE |

### 2.5.2 与标杆算子相比的约束与差异
- 输出落在 Device 标量，读回前须同步 stream；标杆为 Host 指针。
- 不支持负步长与零步长反向遍历，incx<1 统一走快速返回 result=0。
- NaN 语义显式化，与 cublasIsamin 文档语义一致，差异不被允许：NaN 不参与最小值比较，全 NaN 向量结果为 1。
- 全 NaN 结果为 1 的推导：设基准初值 `minAbs=FLT_MAX`、`minIdx=0`；对每个元素，仅当 `absVal` 非 NaN 且 `absVal < minAbs` 时更新，NaN 元素恒被跳过；全 NaN 时无任何更新，`minIdx` 保持 0，输出 `0+1=1`。该推导同时说明基准初值必须为 FLT_MAX 而非首元素，否则首元素 NaN 时基准为 NaN、后续比较恒假。
- 归约划分顺序由多核决定，但必须满足“并列取最先出现”的语义。
- 公共头不改动，接口签名与既有声明逐参一致。

# 三、需求详细设计

## 3.1 调用方式
Host 侧同步调用库接口，handle 绑定 stream，kernel 异步执行，读回 result 前需同步。

```cpp
aclblasHandle_t handle = nullptr;
aclblasCreate(&handle);
int* dResult = nullptr;
aclrtMalloc((void**)&dResult, sizeof(int), ACL_MEM_MALLOC_HUGE_FIRST);
aclblasIsamin(handle, n, dX, 1, dResult);
aclrtSynchronizeStream(stream);
int hostResult = 0;
aclrtMemcpy(&hostResult, sizeof(int), dResult, sizeof(int), ACL_MEMCPY_DEVICE_TO_HOST);
```

## 3.2 需求总体设计
总体采用两级归约：host 侧完成校验、快速返回判定、分核与分块并下发；device 侧各核在 UB 内完成局部 argmin，再将局部结果写入全局汇总缓冲，经核间同步后由 0 号核汇总并写出 1-based 索引。该结构沿用同族 arch35 isamin 的成熟方案，改动集中在 arch22 目录与测试注册。

### 3.2.1 Host 侧设计（Tiling）
Host 侧按“校验 → 快速返回判定 → 分核 → 分块 → 填 tiling 结构 → 下发”顺序执行，tiling 结构含 n、incx、各核逻辑起止下标、汇总缓冲偏移。

#### 3.2.1.1 分核策略
- 设可用 AIV 核数为 `coreNum`，有效核数 `usedCore = min(coreNum, n)`。
- 每核基础块 `base = n / usedCore`，余数 `rem = n % usedCore`；前 `rem` 个核各多处理 1 个元素。
- 第 k 核逻辑区间：`start_k = k·base + min(k, rem)`，`len_k = base + (k < rem ? 1 : 0)`。
- 边界：n=0 已在 host 短路，不进入分核；len_k=0 的核直接跳过计算但仍参与汇总屏障。

#### 3.2.1.2 数据分块和内存优化策略
- UB 预算：设 `ubSize = 192KB`（arch22 单 AIV 可用 UB 容量），预留汇总缓冲 `usedCore·8B`（最大 48 核 × 8B = 384B）与对齐余量 256B，得 `ubAvail = ubSize − usedCore·8 − 256`。
- 单 tile 元素数 `tileNum = floor(ubAvail / (sizeof(float)·bufNum))`，`bufNum=2` 实现 double buffer。以 usedCore=48 为例：`ubAvail = 196608 − 384 − 256 = 195968B`，`tileNum = floor(195968 / 8) = 24496`。
- 步长处理：UB 中数据始终按**紧凑布局**存放，即 tile 内第 j 个逻辑元素位于 UB 偏移 `j·4`。incx>1 时由 CopyIn 按步长从 GM 取数：逐元素 `DataCopy` 单点搬运，或先按 `incx` 步长在 GM 侧构造连续视图后整块搬运；无论哪种方式，进入 UB 后均为紧凑排列，因此 `tileNum` 只与 UB 容量相关，与 incx 无关。incx=1 时走整块连续 `DataCopy` 快路径。
- 单核 tile 数 `tileCnt_k = ceil(len_k / tileNum)`，末 tile 有效长度 `len_k − (tileCnt_k−1)·tileNum`。
- 访存优化：CopyIn 与 Abs/比较计算流水重叠；局部结果只在核内寄存器累积，全部 tile 处理完后写一次 GM。
- 汇总缓冲：每核写一对 (abs, idx)，占用 `usedCore·8` 字节，规模与核数同阶。

#### 3.2.1.3 tilingKey 规划策略
| 条件 | tilingKey | kernel 分支 |
| --- | --- | --- |
| n=0 或 incx<1 | 不下发 | host 直接写 result=0 返回 |
| n>0 且 incx≥1 | 0 | 单一路径：多核局部归约 + 跨核汇总 |
| 其余非法输入 | 不下发 | host 返回 INVALID_VALUE / HANDLE_IS_NULLPTR |

本算子无 dtype 与形状分叉，故只保留单一 tilingKey，n/incx 通过 tiling 结构体传递，避免分支膨胀。

### 3.2.2 Kernel 侧设计

#### 3.2.2.1 Kernel 侧实现描述
- Init：解析 tiling 结构，SetGlobalBuffer 绑定 x、result、汇总缓冲，InitBuffer 申请双缓冲队列。
- 基准初始化：核内统一以 `minAbs = FLT_MAX`、`minIdx = 0` 为初值，**不**用本核首元素做基准。这样首元素为 NaN 时基准仍为 FLT_MAX，后续非 NaN 元素可正常更新；首元素非 NaN 时它作为第一个被比较的元素，因 `|x| < FLT_MAX` 必然成立而自动成为基准，无需额外分支区分首元素是否 NaN。
- CopyIn：按 tile 从 GM 搬运 `len_k` 段数据到 UB，incx=1 走连续 DataCopy，incx>1 按步长逐元素搬运；UB 内为紧凑布局。
- Compute：向量指令批量求 Abs；逐元素比较，判定式 `isValid = !(absVal != absVal)`（即非 NaN），仅当 `isValid && absVal < minAbs` 时更新 `minAbs = absVal`、`minIdx = 全局逻辑下标`。严格小于保证并列取最先出现；NaN 因 `isValid` 为假被跳过。
- 局部落盘：核内 (minAbs, minIdx) 写入汇总缓冲第 k 槽；本核全为 NaN 时该槽保持 (FLT_MAX, 0)。
- 核间同步：各核写完槽位后调用 `SyncAll()` 做全核屏障，保证 0 号核读取时所有槽位已可见；0 号核汇总完成后再次 `SyncAll()` 前不写 result，避免其它核提前退出竞争。
- 汇总：0 号核扫描 `usedCore` 个槽，取最小 abs，相等时取更小 idx。
- 输出：`result = globalIdx + 1` 写回 Device 标量。

#### 3.2.2.2 Ascend C 实现流程图
```text
host: 校验 → 分核 → tiling → 下发 kernel
  │
  ▼
各核 Init：解析 tiling、绑定 buffer、minAbs=FLT_MAX, minIdx=0
  │
  ▼
┌─> CopyIn：x 段 GM → UB（紧凑布局，double buffer）
│     │
│     ▼
│   Abs + 局部 argmin（isValid && absVal<minAbs 才更新）
│     │
└── 还有 tile? ──是──┘
      │否
      ▼
局部 (abs, idx) 写汇总缓冲第 k 槽
      │
      ▼
SyncAll() 全核屏障
      │
      ▼
0 号核扫描 usedCore 槽：取最小 abs，相等取最小 idx
      │
      ▼
result = idx + 1 写出
```

#### 3.2.2.3 与标杆算子流程图的差异点和原因
- 差异一：标杆单线程顺序扫描，本实现多核分段并行后汇总。原因：n 较大时单核受带宽与串行延迟限制。
- 差异二：标杆以首元素绝对值为初始基准，本实现各核统一以 FLT_MAX 为初值。原因：分段后各核首元素不同，统一初值可同时覆盖首元素为 NaN 与非 NaN 两种情况，无需分支。
- 差异三：标杆结果直接写 Host，本实现写 Device 标量。原因：遵循 CANN 异步执行模型。
- 差异四：快速返回判定提前到 host 侧，kernel 不感知 n=0/incx<1。原因：避免空 kernel 下发开销。
- 差异五：新增 `SyncAll()` 核间屏障。原因：汇总缓冲跨核共享，必须保证写后读顺序。

## 3.3 支持硬件
| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Atlas A2 训练系列（910B，arch22） | ✅ 本任务目标 |
| Atlas A3 训练系列（arch22） | ✅ 本任务目标 |
| Atlas 950PR（arch35） | ❌ 已有同族实现，本任务不改动 |

## 3.4 算子约束限制
- 仅支持 FLOAT32 输入、INT32 输出，不支持其他 dtype。
- 仅支持 incx≥1；incx<1 为合法快速返回，result=0，不报错。
- 不支持负步长反向遍历、原地更新、broadcast、dynamic shape。
- `(n−1)·incx` 须在 int32 范围内，host 侧用 int64 计算后判定。
- 异步执行依赖 handle 绑定的 stream，读回 result 前必须同步。

# 四、特性交叉分析
- 与同族算子：与 `aclblasIsamax`（arch22 已合入）共用目录分层与 CMake 接入方式；与 `aclblasIcamin`（arch35）共用归约骨架，差异仅在数据类型与 Abs 计算方式。
- 与精度标准：输出为索引，采用 actual==golden 精确比对，无浮点容差；NaN/Inf/±0 特殊值需与 golden 语义一致。
- 与调用框架：公共头 `include/cann_ops_blas.h` 零改动，不影响既有调用方；新增 arch22 目录与测试注册不影响 arch35 行为。
- 与性能采集：msprof op 采集口径与同族算子一致，warmup 5 次 + 有效采样 ≥10 次取平均。

# 五、可维可测分析

## 5.1 精度标准/性能标准
| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度标准 | 输出 INT32 索引与 golden 精确相等（matched_ratio 1.0、max_abs_error 0），无浮点容差 | 任务书 §3.2 |
| NaN 语义 | 基准初值 FLT_MAX，NaN 跳过，全 NaN 结果 1 | 任务书 §3.2 |
| 快速返回 | n=0 或 incx<1 时 result==0 且返回 SUCCESS | 任务书 §3.2 |
| 性能标准 | FLOAT32 平均单次耗时 ≤ cublasIsamin 同规模同 dtype 同步长的 1.25 倍 | 任务书 §3.3 + gpu_baseline.csv |
| 性能用例规模 | n = 1K、16K、256K、1M、4M、16M，incx = 1 与 incx = 3 各一组；每规模按 gpu_baseline.csv 中同 n/incx 行取 GPU 耗时作为分母 | 任务书 §3.3 |
| 采集口径 | msprof op，warmup 5 + 有效采样 ≥10 取平均，仅 SUCCESS 计入 | 任务书 §3.3 |

## 5.2 测试方案
- 测试工程：新建 `test/isamin/arch22/`，采用 CSV 参数 + GTest 驱动，复用 arch35 的 param/golden 范式；在 `test/isamin/CMakeLists.txt` 补 arch22 分支注册。
- 尺寸覆盖：0、1、小质数、2 的幂 ±1、非对齐长度、大规模。
- 步长覆盖：incx=1、incx>1 组合，以及 incx<1 快返（期望 result=0 且 SUCCESS）。
- 语义覆盖：平局构造（重复绝对值取最先出现）、首元素 NaN、中间 NaN、全 NaN、±Inf、±0。
- 负向覆盖：n<0、x/result 空指针、跨度溢出期望 INVALID_VALUE；handle 空指针期望 HANDLE_IS_NULLPTR。
- 输入生成：均匀 [-5,5] 占 50%，正态分布占 50%；负向用例不按 `(n−1)·incx` 预分配缓冲。
- 性能用例：按 5.1 所列规模构造，逐规模读取 gpu_baseline.csv 对应行作为基准，msprof op 采集后计算比值。

## 5.3 兼容性分析
- 公共头零改动，`aclblasIsamin` 声明已存在，签名与本文一致。
- 新增 `blas/iamin/arch22/` 与 `test/isamin/arch22/` 为纯增量，不修改 arch35 既有文件。
- CMake 注册为分支追加，不影响已注册的 arch35 测试目标。
- 返回码与快速返回口径与标杆一致，调用方可平滑迁移。

## 5.4 风险与遗留项
- 风险一：跨核汇总需核间同步，若同步开销占比高会影响小 n 场景性能，需在 tiling 中对小 n 减少启用核数。
- 风险二：NaN 语义依赖比较式实现细节，需在测试中用构造用例覆盖边界。
- 风险三：性能门槛以 GPU 标杆为基准，不同设备实测差异需在自测报告中说明采集条件。
- 遗留项：正态分布测试数据生成脚本需随测试工程补齐，并在自测报告中说明生成方式。

# 六、参考资料
- `04_tasks/01_community-task-2026/tasklist/11-aclblasIsamin-A2A3/jyk2026/docs/design.md`（所属任务目录 `11-aclblasIsamin-A2A3`，团队 jyk2026；仓库采用 MIT License）。
