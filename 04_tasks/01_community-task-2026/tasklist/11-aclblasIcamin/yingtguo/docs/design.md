# aclblasIcamin 算子设计文档

| 项目 | 内容 |
| --- | --- |
| 算子名 / 接口名 | aclblasIcamin / `aclblasIcamin` |
| 所属社区任务 | 11-aclblasIcamin（别名：11-7-aclblasIcamin-A2A3、11-aclblasIcamin-A2A3、11月社区任务-aclblasIcamin算子开发（A2A3）、aclblasIcamin-A2A3） |
| 适配硬件 | Atlas A2 训练系列、Atlas A3 系列 |
| CANN 版本 | CANN 9.1.0 |
| 工程模式 | ops-blas 仓，kernel 直调（句柄绑定 stream），arch22 构建路径 |
| 实现落位 | `blas/iamin/arch22/` |
| 测试落位 | `test/iamin/icamin/arch22/` |
| 开发者 / 团队 | yingtguo |
| 文档状态 | 待评审 |

> 说明：本设计文档在 AI 辅助下编写，任务事实取自同一任务下已合入的设计文档（见“六、参考资料”）。本文为设计阶段文档，尚未上板实测，不含作者实测数据。

# 一、需求背景

## 1.1 需求来源

本设计对应 2026 年 11 月社区任务《11月社区任务-aclblasIcamin算子开发（A2A3）》。任务要求在 ops-blas 仓中以 Ascend C 实现 BLAS 一级例程 `aclblasIcamin`，交付件包括 `blas/iamin/arch22/` 下的算子实现、`test/iamin/icamin/arch22/` 下的测试工程，以及本设计文档。接口声明复用仓内公共头文件，不新增私有 API。

## 1.2 背景介绍

### 1.2.1 算子功能与算子分析

算子在一维复数向量中找出“实部绝对值与虚部绝对值之和”最小的元素，返回其 1-based 逻辑索引。以 0-based 逻辑位置 `j` 计：

```text
p(j) = j * incx
m(j) = RN_float32(|Re(x[p(j)])| + |Im(x[p(j)])|)
j*   = min{ j | m(j) 为全部有效 m 中的最小值 }
result = j* + 1
```

输入 `x` 为 COMPLEX64（两个 FLOAT32 分量，实虚交错），逻辑形状 `[n]`；输出 `result` 为 Device 侧 INT32 标量。`incx` 为按复数元素计数的正步长。计算量 O(n)，连续路径有效访存约 `8n` 字节读 + 4 字节写；主要开销在 GM 搬运与向量归约，不涉及 Cube。

### 1.2.2 标杆算子支持的数据类型和数据格式

| 维度 | 标杆（cuBLAS `cublasI&lt;t&gt;amin`） | 本算子 |
| --- | --- | --- |
| 输入类型 | COMPLEX64（单精度复数） | COMPLEX64 |
| 输出类型 | INT32 索引 | INT32 索引 |
| 索引基准 | 1-based | 1-based |
| 存储格式 | 实虚交错一维向量 + 步长 | 实虚交错 ND 一维 + 步长 |
| 负步长 | 支持反向遍历 | 不支持，快速返回 |
| 负 n | 未定义 | 返回参数错误 |

### 1.2.3 标杆算子实现描述

1. 校验句柄与指针，`n <= 0` 或 `incx <= 0` 时直接返回；
2. 以首元素模值初始化最优值，记录索引 1；
3. 按步长遍历后续元素，计算 `|Re| + |Im|`；
4. 仅当新模值严格小于当前最优值时更新最优值与索引，保证并列取最小索引；
5. 将最优索引写回 Device 输出。

### 1.2.4 标杆算子实现流程图

```text
开始
  -> 校验 handle / n / incx / 指针
  -> n<=0 或 incx<=0 ? --是--> 写 0 / 直接返回
        |否
  -> best = m(0), idx = 1
  -> j = 1
  -> j < n ? --否--> 写 idx -> 结束
        |是
  -> 计算 m(j)
  -> m(j) < best ? --是--> best = m(j), idx = j+1
        |否
  -> j++ -> 回到判断
```

### 1.2.5 现状分析

ops-blas 仓已有 `blas/iamin/arch35/` 的同族归约实现，可作为接口组织参考，但其向量指令与寄存器能力不适用于 A2/A3。arch22 目录下本算子为新增，公共声明 `include/cann_ops_blas.h`、复数类型 `include/cann_ops_blas_common.h`、句柄与 workspace 机制均已存在，本任务只新增实现与测试，不改动公共头文件，也不影响 arch35 构建分支。

# 二、需求分析

## 2.1 需求描述

在 A2/A3 上以 Ascend C 实现 `aclblasIcamin`，功能与精度对齐 CPU 顺序参考实现，性能按用例比较不超过 GPU 标杆的 1.25 倍，并接入仓内 CSV/GTest 测试框架。

## 2.2 需求拆解

| 编号 | 需求 | 设计对应章节 |
| --- | --- | --- |
| R1 | COMPLEX64→INT32 最小模值索引归约，并列取最小逻辑索引 | 3.2.2.1 |
| R2 | 参数校验顺序与返回码（handle / n / result / x / 跨度） | 3.2.1、3.4 |
| R3 | 快速返回路径（`n==0` 或 `incx<1`）异步清零 result | 3.2.1.1 |
| R4 | 多核分片 + 核间归约，无竞争写 result | 3.2.1.1、3.2.2.1 |
| R5 | 特殊值语义（首元素 NaN、后续 NaN、Inf、±0、上溢、非正规数） | 3.2.2.1 |
| R6 | 精度逐位相等、性能 ≤1.25× GPU | 5.1 |
| R7 | 测试工程与覆盖矩阵 | 5.2 |

## 2.3 外部组件依赖

| 组件 | 用途 |
| --- | --- |
| CANN 9.1.0 Ascend C API | DataCopyPad、Gather/GatherMask、Abs/Add、ReduceMin、事件同步 |
| aclrt 运行时 | stream、`aclrtMemsetAsync`、Device 内存与 workspace 管理 |
| ops-blas 公共层 | `aclblasHandle_t`、`aclblasComplex`、状态码、workspace 分配 |
| 平台信息接口 | `GetAivCoreCount()`、`GetCoreMemSize(CoreMemType::UB, ...)` |

## 2.4 内部适配模块

| 模块 | 职责 |
| --- | --- |
| `icamin_host.cpp` | 参数校验、分核计算、workspace 校验、kernel 启动 |
| `icamin_tiling_data.h` | 标量 TilingData 与 tile 常量定义 |
| `icamin_kernel.h` | Host 可见的直调封装声明 |
| `icamin_kernel.cpp` | scan / merge kernel、模值计算与候选合并 |
| `test/iamin/icamin/arch22/` | CSV 驱动用例、CPU golden、验证脚本 |

## 2.5 需求模块设计

### 2.5.1 Ascend C 算子原型（接口定义）

```cpp
aclblasStatus_t aclblasIcamin(
    aclblasHandle_t handle,
    int n,
    const aclblasComplex* x,
    int incx,
    int* result);
```

| 参数 | 方向 | 说明 |
| --- | --- | --- |
| handle | 入 | 有效 ops-blas 句柄，提供 stream 与 workspace；为空返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| n | 入 | 逻辑复数元素数；`n<0` 返回 `ACLBLAS_STATUS_INVALID_VALUE`，`n==0` 快速返回 |
| x | 入 | Device 复数向量，只读；正常路径为空返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| incx | 入 | 复数步长；`incx<1` 快速返回，不做反向遍历 |
| result | 出 | Device INT32 标量，任意路径为空返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| 返回值 | — | `ACLBLAS_STATUS_SUCCESS` / `HANDLE_IS_NULLPTR` / `INVALID_VALUE` / `EXECUTION_FAILED` / `INTERNAL_ERROR` |

### 2.5.2 与标杆算子相比的约束与差异

1. 负 `n` 返回参数错误，而非未定义行为；
2. `incx < 1` 走快速返回并清零 result，不支持负步长反向访问；
3. 输出仅接受 Device 指针，Host 侧读取需先同步 stream；
4. 首元素任一分量为 NaN 时固定返回 1，该规则优先于分块归约；
5. 后续出现的 NaN 不作为候选，不参与最小值竞争；
6. 索引全程以整数表示，避免超过 `2^24` 后经 FLOAT32 转换丢精度。

# 三、需求详细设计

## 3.1 调用方式

Host 侧以句柄绑定 stream 的方式直调，调用返回表示任务已提交，结果需 stream 同步后读取：

```cpp
aclblasHandle_t handle = nullptr;
aclblasCreate(&handle);                 // 仓内公共接口
int* d_result = nullptr;
aclrtMalloc((void**)&d_result, sizeof(int), ACL_MEM_MALLOC_HUGE_FIRST);
aclblasStatus_t st = aclblasIcamin(handle, n, d_x, incx, d_result);
aclrtSynchronizeStream(stream_of(handle));
int host_result = 0;
aclrtMemcpy(&host_result, sizeof(int), d_result, sizeof(int), ACL_MEMCPY_DEVICE_TO_HOST);
```

## 3.2 需求总体设计

```text
aclblasIcamin
  -> 参数校验（handle -> n/result -> 快速返回 -> x -> 跨度 -> 平台资源 -> workspace）
  -> 快速返回：同 stream 异步清零 result
  -> Tiling：分核 + tile 规划 + TilingData 填充
  -> scan kernel（AIV）：CopyIn -> 模值 -> tile 归约 -> 核内候选
       单核：直接写 result
       多核：每核写独占 workspace 槽
  -> merge kernel（单核）：读全部槽 -> 全局最小索引 -> 写 result
```

### 3.2.1 Host 侧设计（Tiling）

Host 侧校验顺序固定为：handle → `n<0` 与 `result==nullptr` → 快速返回判定 → `x==nullptr` → 跨度上限 → 平台资源 → workspace。跨度用 int64 计算 `(n-1)*incx`，仅在 `n>0 && incx>0` 时进行，超过 INT32_MAX 返回参数错误。快速返回分支用 `aclrtMemsetAsync` 在 handle 的 stream 上清零 result 4 字节，不读 x、不申请临时空间、不启动 kernel；提交失败返回 `ACLBLAS_STATUS_EXECUTION_FAILED`。平台资源或 UB 容量不满足设计下限返回 `ACLBLAS_STATUS_INTERNAL_ERROR`；多核路径下 workspace 指针为空、容量不足或未按 32 字节对齐返回 `ACLBLAS_STATUS_EXECUTION_FAILED`，不提交部分计算。

#### 3.2.1.1 分核策略

记最大 tile 容量 `B = 4096` 个逻辑复数，平台可用 AIV 数为 `A`：

```text
C0      = (n <= B) ? 1 : min(A, ceil(n / B))
perCore = align_up(ceil(n / C0), 4)
cores   = ceil(n / perCore)
start(c)= c * perCore
count(c)= min(perCore, n - start(c))
```

边界处理：`cores` 只统计非空分片，末核按 `count(c)` 截断，不访问 `n` 之外的元素；每核起点按 4 个复数对齐（单位步长下 32 字节），但输入基地址仍可能合法偏移，搬运接口按实际对齐处理；`cores==1` 只启动 scan，多核时 scan 与 merge 为两个独立 kernel，省去核内自旋屏障与最后完成核的竞争。核数通过 `GetAivCoreCount()` 运行时获取，不写死卡型参数。

#### 3.2.1.2 数据分块和内存优化策略

连续或小步长 `1 <= incx <= 8` 时，核内 tile 有效复数容量与跨度：

```text
tileComplex = floor(floor(B / incx) / 64) * 64
spanBytes(v) = 8 * ((v - 1) * incx + 1)
```

末块只搬运 `spanBytes(v)` 个真实字节，UB 补齐通道标记为无效候选。输入队列深度 2，处理当前块时预取下一块；每批最多收集 32 个 tile 候选后统一标量合并，减少向量/标量流水切换。`incx > 8` 走稀疏精确路径，只读每个逻辑元素的两个分量，避免读取跨度间隙。

scan 的 UB 预算（设计分配值）：

| 缓冲 | 容量 | 字节 |
| --- | --- | --- |
| 双缓冲交错输入 | `2*B*2*sizeof(float)` | 65536 |
| 实部/模值 | `B*sizeof(float)` | 16384 |
| 虚部/选择临时值 | `B*sizeof(float)` | 16384 |
| Gather 偏移/索引 | `B*sizeof(uint32_t)` | 16384 |
| 比较掩码 | `B/8` | 512 |
| ReduceMin 临时空间 | `B*sizeof(float)` | 16384 |
| tile 候选槽 | `32*32` | 1024 |
| 输出临时块 | 32 字节 | 32 |
| 合计 | — | 132640 |

启动前用 `GetCoreMemSize(CoreMemType::UB, ...)` 扣除框架保留量后校验上述预算及归约 API 临时空间；不满足返回 `ACLBLAS_STATUS_INTERNAL_ERROR`，不静默降级。merge 的 UB 需求为 `32*cores + 32` 字节，同样前置校验。

workspace 按每核 32 字节槽布局：首个 UINT32 存模值位模式，第二个存全局 0-based 索引，其余为对齐保留区。需求量 `32*cores` 字节，单核路径为 0；要求起始地址至少 32 字节对齐，指针为空、容量不足或未对齐返回 `ACLBLAS_STATUS_EXECUTION_FAILED`。

#### 3.2.1.3 tilingKey 规划策略

本算子为 kernel 直调，不使用图模式 TilingKey 注册，以 TilingData 标量字段与入口数量分流。TilingData 字段：`n`（uint32_t）、`incx`（uint32_t）、`perCore`（uint32_t）、`cores`（uint32_t），不含数组与设备指针。

| 条件 | 分流标识 | kernel 分支 |
| --- | --- | --- |
| `cores == 1` | 单核 | scan 直接写 result，不启动 merge |
| `cores > 1` | 多核 | scan 写槽 + merge 归约 |
| `incx == 1` | 连续 | GatherMask 解交错 |
| `2 <= incx <= 8` | 小步长 | Gather 按字节偏移取两分量 |
| `incx > 8` | 稀疏 | 逐元素精确读取 |
| 核内有效元素 ≤ 8 | 小片段 | 标量精确路径，省去向量初始化 |

### 3.2.2 Kernel 侧设计

#### 3.2.2.1 Kernel 侧实现描述

kernel 为 AIV-only，TPipe 在入口栈上创建并贯穿生命周期，队列与缓冲随调用结束释放。

1. **Init**：绑定 x / result / workspace，计算核内区间，初始化无效候选 `(+Inf, UINT32_MAX)` 与 Gather 偏移。
2. **CopyIn**：使用 `DataCopyPad` 支持精确字节数与非对齐输入，源地址按 `uint64(logicalIndex) * incx * 8` 计算；`incx==1` 用 GatherMask 分离实虚部，小步长用 `j*incx*8` 与 `+4` 的字节偏移 Gather，偏移保持 UB 内 32 位局部量。
3. **Compute**：先检查全局首元素两分量位模式，含 NaN 时各核发布全局索引 0 的一致候选，最终输出 1；随后执行 Abs、Abs、Add 得到 FLOAT32 模值，上溢自然为 Inf；用 `m == m` 生成非 NaN 掩码并与有效长度掩码相与。
4. **局部归约**：`ReduceMin` 求最小模值，再对等于该值且有效的通道生成局部位置并二次 `ReduceMin`，保证并列取最早元素；局部位置在 `[0, B)` 内可被 FLOAT32 精确表示，恢复为整数后才叠加全局起点。最小模值为 Inf 时改用原始分量 NaN 有效性筛选，避免哨兵与真实 Inf 混淆。
5. **候选合并**：tile 间、核间统一按 `(magnitudeBits, logicalIndex)` 字典序合并，模值位模式按无符号整数比较。
6. **特殊精度路径**：设备浮点可能将非正规数刷新为零。精确路径从原始位模式清符号位、处理 NaN/Inf、对齐指数与尾数、保留 guard/round/sticky 位，完成加法与最近偶数舍入。向量路径在 tile 候选模值小于 `2^-102` 且非零时重扫该 tile；候选为零时先精确核对该元素，原始模值非零则重扫。
7. **CopyOut 与同步**：单核精确 4 字节写 result；多核各写独占槽，同 stream 单核 merge 在 MTE2→S 同步后合并并唯一写 result。使用 V→MTE2、V→S、S→MTE3 事件保证缓冲复用正确，不依赖语句顺序。

#### 3.2.2.2 Ascend C 实现流程图

```text
scan kernel 开始
  -> TPipe / TQue 初始化，绑定 x、result、workspace
  -> 计算本核 [start, start+count)
  -> 全局首元素含 NaN ? --是--> 发布 (0 索引) 候选 -> 跳至发布
        |否
  -> 循环 tile：
        CopyIn(DataCopyPad, spanBytes)
        -> Abs/Abs/Add 生成模值
        -> NaN 掩码 & 长度掩码
        -> ReduceMin 最小模值
        -> 二次 ReduceMin 取最早局部索引
        -> 极小候选 ? --是--> 精确重扫该 tile
        -> 合并到核内候选
  -> 发布：cores==1 写 result / 否则写本核槽
merge kernel 开始
  -> 读 cores 个槽（MTE2→S 同步）
  -> 按 (模值位模式, 索引) 字典序归约
  -> 写 result（4 字节）
  -> 结束
```

#### 3.2.2.3 与标杆算子流程图的差异点和原因

1. 增加快速返回分支并异步清零 result：接口约定 `n==0 || incx<1` 时输出 0，且不读 x。
2. 增加 Host 分核与 workspace 槽：单线程顺序扫描无法利用多 AIV，改为 scan+merge 两段式，避免核间自旋屏障与竞争写。
3. 增加首元素 NaN 的全局前置判定：该规则优先于分块归约，必须在任何块级初始化之前处理。
4. 增加掩码与二次归约：向量 `ReduceMin` 只给最小值不给位置，需再归约一次取最早索引以对齐并列语义。
5. 增加精确重扫分支：规避非正规数刷新导致的排序偏差，标杆在 CPU 上无此问题。
6. 增加按步长分流的搬运路径：标杆逐元素访存，NPU 侧需按连续/小步长/稀疏三类分别优化带宽。

## 3.3 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Atlas A2 训练系列（含 Atlas 800T A2 / 910B3） | AIV、UB、GM、MTE |
| Atlas A3 系列（含 Atlas 800T A3） | AIV、UB、GM、MTE |

不使用 Cube、矩阵布局转换或仅 arch35 提供的指令；AIV 数量与 UB 容量均按平台信息查询，不写死卡型参数。性能目标设备为 Atlas 800T A2（910B3），软件基线 CANN 9.1.0。

## 3.4 算子约束限制

- 仅支持单向量 COMPLEX64 输入、INT32 索引输出，不支持批量、多维广播、混合精度或 64 位索引接口。
- 正常路径要求 x / result 为有效 Device 指针、`incx >= 1`、跨度不超过 INT32_MAX；缓冲区实际大小由调用方保证。
- result 不得与 x、workspace 重叠；输入只读；跨步间隙中的数据不得影响输出。
- 同一 handle 的 stream 与 workspace 在本次异步执行期间保持一致，并发调用需遵循 handle 的隔离约束。
- 索引必须精确，不得用近似模值或容差改变并列关系。

# 四、特性交叉分析

| 交叉对象 | 影响与处理 |
| --- | --- |
| 同族 `iamin` arch35 实现 | 共享公共声明与状态码；arch22 独立编译，避免同名符号重复导出 |
| 其他 BLAS 一级例程 | 共用 handle、stream、workspace 管理机制；本算子不修改公共层，无回归风险 |
| 精度标准 | 结果为整数索引，逐位相等比较，不适用浮点容差；特殊值规则由 CPU golden 固化 |
| 调用框架 | 直调模式，不引入图模式注册；快速返回依赖 `aclrtMemsetAsync` 与调用方同 stream 顺序 |
| 性能基线 | 与 GPU 标杆逐用例比较，多核需将 scan 与 merge 的 task duration 合并统计 |

# 五、可维可测分析

## 5.1 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度 | 每例 result 与 CPU golden 的 INT32 值逐位相等，状态码单独比较 | 任务书 §3.2 |
| 性能 | 每例 `Avg_NPU <= 1.25 * Avg_GPU`，GPU 基准取自配套 `test_cases/gpu_baseline.csv` | 任务书 §3.3 |
| 采样 | msprof op 模式，5 次 warmup 后采集至少 10 次有效执行，单位 us，取算术平均 | 任务书 §3.3、§7 |
| 内存正确性 | 输入只读、输出仅写 4 字节、无越界访问 | 任务书 §3.4 |

CPU golden 使用 FLOAT32 运算与最近偶数舍入，不启用改变 NaN/Inf/非正规数规则的 fast-math；Netlib BLAS 3.10.0 无标准 icamin 例程，golden 自行实现，不调用不存在的 `cblas_icamin`。

## 5.2 测试方案

在 `test/iamin/icamin/CMakeLists.txt` 的 arch22 分支注册 `icamin_test`，复用 CSV 参数加载与 GTest 断言，保留 arch35 注册。

| 维度 | 覆盖内容 |
| --- | --- |
| 长度 | 0、1、2/3/5/7、2 的幂及邻值、4096 邻域、≥`2^20` 大向量 |
| 步长 | 1、2、3、8、9 及更大正值；0、-1、-2、INT32_MIN |
| 分布 | 均匀 `[-5,5]` 与正态（`μ∈[-5,5]`、`σ∈[0.1,2]`）各半，种子可复现 |
| 填充 | 全零、全相等、正负交替、首尾最小、跨 tile/跨核并列、间隙干扰值 |
| 特殊值 | 首/中/尾 NaN、非首块全 NaN、NaN+Inf 混合、全 Inf、有限上溢、±0、非正规数 |
| 负向 | 空 handle/x/result、负 n、跨度超限、workspace 不足，校验优先级 |

负向用例只分配单元素 dummy 缓冲或按条件传空指针，不按非法 n 预分配巨大数组。

## 5.3 兼容性分析

公共签名、复数布局与状态码沿用 ops-blas 定义；arch22 与 arch35 分别编译，互不覆盖。与 cuBLAS 一致的部分为参数顺序、模值定义、正步长寻址、并列取最小索引与 1-based 返回；差异为负 n 返回参数错误、结果限定 Device 指针、NaN 语义按任务书 CPU golden 明确化，测试框架需区分这些差异。

## 5.4 风险与遗留项

| 风险 | 说明与应对 |
| --- | --- |
| 非正规数刷新 | 依赖精确重扫路径，阈值 `2^-102` 为保守边界，需在特殊值用例中重点覆盖 |
| 稀疏大步长性能 | 逐元素读取带宽利用率低，需独立纳入性能用例，不按连续路径估算 |
| 大索引精度 | 全局索引全程整数表示，禁止经 FLOAT32 中转 |
| 多核并列一致性 | scan 与 merge 共用同一候选比较规则，避免两阶段解释不一致 |
| 平台资源差异 | AIV 数与 UB 容量运行时查询，资源不足返回内部错误而非静默降级 |

# 六、参考资料

1. `04_tasks/01_community-task-2026/tasklist/11-aclblasIcamin/Elyen41/docs/design.md`（任务目录 11-aclblasIcamin，团队 Elyen41；仓库采用 MIT License）。
2. 社区任务仓 `resources/design_template.md` 章节模板（仓库采用 MIT License）。
3. ops-blas 仓公共类型、句柄与测试接入机制说明（仓库采用 MIT License）。
