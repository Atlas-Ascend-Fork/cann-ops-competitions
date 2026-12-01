# aclblasScasum 算子设计文档

| 项目 | 内容 |
|---|---|
| 算子名 / 接口名 | aclblasScasum / `aclblasScasum` |
| 所属社区任务 | 11-aclblasScasum-A2A3（别名目录：09-aclblasScasum-A2A3、11-1-aclblasScasum-A2A3） |
| 适配硬件 | Atlas A2 / Atlas A3（arch22） |
| 工程模式 | Ascend C 算子工程（ops-blas 仓 blas/asum 目录） |
| 实现落位 | `blas/asum/arch22/`（host、kernel、tiling data） |
| 测试落位 | `test/asum/scasum/arch22/`（GTest + CSV 驱动） |
| 开发者 / 团队 | yingtguo |
| 文档状态 | 待评审 |

> 说明：本设计文档在 AI 辅助下编写，任务事实取自同一任务下已合入的设计文档（见“六、参考资料”）。本文为设计阶段文档，尚未上板实测，不含作者实测数据。

# 一、需求背景

## 1.1 需求来源

本任务来自 2026 年 11 月社区任务“aclblasScasum 算子开发（A2/A3）”，交付目标仓为 CANN 开源社区 ops-blas 仓，交付物为 arch22 架构下 complex64 向量绝对值和归约算子的 Host/Kernel 实现、GTest 测试与文档更新。任务目录名为 `11-aclblasScasum-A2A3`，同一任务在任务清单中另存在 `09-aclblasScasum-A2A3`、`11-1-aclblasScasum-A2A3` 两个别名目录。

## 1.2 背景介绍

### 1.2.1 算子功能与算子分析

算子计算单精度复数向量的“绝对值分量之和”，输出一个 FLOAT32 实数标量：

```text
result = Σ_{i=1..n} ( |Re(x[1+(i-1)*incx])| + |Im(x[1+(i-1)*incx])| )
```

- 输入 `x`：complex64 向量，实部与虚部各为 float32 且交错存放，逻辑长度 `n`，步长 `incx`（以复数元素为单位）。
- 输出 `result`：device 侧单个 float32 标量。
- 计算量：约 `3n` 次浮点运算（2 次取绝对值 + 1 次累加）；访存量：`incx==1` 时 `8n` 字节读、4 字节写，`incx>1` 时读放大为 `8*((n-1)*incx+1)` 字节。属于典型访存受限（memory-bound）归约算子。

### 1.2.2 标杆算子支持的数据类型和数据格式

| 维度 | 标杆（cuBLAS `cublasScasum` / Netlib `scasum`） | 本算子（aclblasScasum） |
|---|---|---|
| 输入数据类型 | complex64 | complex64（`aclblasComplex`） |
| 输出数据类型 | float32 标量 | float32 标量 |
| 存储格式 | 一维连续内存 + 步长 incx | 同左，Re/Im 交错 |
| 步长语义 | `incx` 以复数元素为单位 | 同左 |
| 归约顺序 | 库内部实现相关 | 不要求逐位一致，按阈值判定 |

### 1.2.3 标杆算子实现描述

1. 参数检查：`n <= 0` 或 `incx <= 0` 直接返回 0，不访问向量内存。
2. 以 `1 + (i-1)*incx` 生成索引序列，逐元素读取复数。
3. 对每个复数分别取实部、虚部绝对值后相加，累加到 float32（或更高内部精度）累加器。
4. 返回标量结果；GPU 侧通过多线程分块 + 树形/原子归约并行化。

### 1.2.4 标杆算子实现流程图

```text
开始
  │
  ├─ n<=0 或 incx<=0 ? ──是──> result=0，返回 SUCCESS
  │
 否
  │
  ├─ 线程/块划分：按 n 切分为若干 tile
  ├─ 每个 tile：按 incx 索引读取 complex64
  ├─ 每元素：|Re| + |Im| 累加到局部累加器
  ├─ 块内归约 → 全局归约（原子加/二级归约）
  └─ 写回 result，返回 SUCCESS
```

### 1.2.5 现状分析

ops-blas 仓现状：arch22 已有实数版 `sasum` 实现（AIV + Abs + ReduceSum + AtomicAdd 范式）；arch35 已有 complex64 版 `scasum` 实现（SIMT 范式）与对应测试；arch22 侧原先只有非 GTest runner，缺少 complex64 实现与 GTest 用例。公共头文件 `include/cann_ops_blas.h` 中 `aclblasScasum` 声明已存在（与 950PR 共用），本任务无需新增声明。

本任务新增/改动：arch22 下 `scasum_tiling_data.h`、`scasum_host.cpp`、`scasum_kernel.cpp`；`test/asum/scasum/arch22/` 下 GTest 用例与 CSV；测试 CMake 的 arch22 注册分支；`blas/asum/README.md` 与 `docs/zh/api_list.md` 的 A2/A3 支持矩阵。

# 二、需求分析

## 2.1 需求描述

- 功能：在 Atlas A2/A3 上以 Ascend C 实现 `aclblasScasum`，语义对齐 cuBLAS/Netlib。
- 合法 quick return：`n <= 0` 或 `incx <= 0` 时不启动 kernel，`result` 置 0.0f，返回 `ACLBLAS_STATUS_SUCCESS`。
- 异常返回：`handle == nullptr` → `HANDLE_IS_NULLPTR`；`result == nullptr`（任意 n）→ `INVALID_VALUE`；`n > 0 && incx > 0 && x == nullptr` → `INVALID_VALUE`；`(n-1)*incx` 超出 int32 范围 → `INVALID_VALUE`。
- 性能：平均单次耗时不高于 A100 标杆的 1.25 倍（即 GPU/NPU 耗时比 ≥ 0.8）。
- 验收：GTest 全路径（精度、quick return、负向、性能）通过，精度满足生态算子开源精度标准。

## 2.2 需求拆解

| 编号 | 需求 | 设计对应章节 |
|---|---|---|
| R1 | Host 侧参数校验与错误码返回 | 3.2.1、3.4 |
| R2 | quick return 路径不触发 kernel | 3.2.1、3.2.2.1 |
| R3 | 多核分核与 tiling 计算 | 3.2.1.1 |
| R4 | complex64 按 float 视图做 Abs + ReduceSum | 3.2.2.1 |
| R5 | incx==1 连续搬运、incx>1 成对 gather | 3.2.1.2、3.2.2.1 |
| R6 | 多核结果归并（atomic add） | 3.2.2.1 |
| R7 | GTest + CSV 测试与性能用例 | 5.2 |

## 2.3 外部组件依赖

| 依赖项 | 用途 | 说明 |
|---|---|---|
| CANN runtime（aclrt 接口） | 内存拷贝、stream 管理 | quick return 时 H2D 写 0 |
| CANN 基础算子库接口 | 获取 AIV 核数 | 用于分核上限 |
| Ascend C 编程框架 | Kernel 侧向量指令 | Abs / ReduceSum / DataCopy |
| GTest 框架 | 测试驱动 | 复用仓内测试脚手架 |
| `include/cann_ops_blas.h` | 对外接口声明 | 已存在，本任务直接对接 |

## 2.4 内部适配模块

| 模块 | 文件 | 职责 |
|---|---|---|
| Tiling 数据结构 | `blas/asum/arch22/scasum_tiling_data.h` | 定义按值下发的 tiling 结构 |
| Host 实现 | `blas/asum/arch22/scasum_host.cpp` | 校验、quick return、分核、下发 |
| Kernel 实现 | `blas/asum/arch22/scasum_kernel.cpp` | 向量归约与原子累加 |
| 测试用例 | `test/asum/scasum/arch22/scasum_test.cpp` 等 | CSV 驱动精度/负向/性能 |
| 构建注册 | `test/asum/scasum/CMakeLists.txt` | arch22 与 arch35 统一注册 GTest |

## 2.5 需求模块设计

### 2.5.1 Ascend C 算子原型（接口定义）

```cpp
aclblasStatus_t aclblasScasum(aclblasHandle_t handle,
                              int n,
                              const aclblasComplex *x,
                              int incx,
                              float *result);
```

| 参数 | 方向 | 含义 |
|---|---|---|
| `handle` | 入 | BLAS 句柄，不可为空 |
| `n` | 入 | 向量逻辑元素个数（复数个数） |
| `x` | 入 | device 侧 complex64 向量首地址 |
| `incx` | 入 | 元素步长，以复数元素为单位 |
| `result` | 出 | device 侧 float32 标量地址 |
| 返回值 | 出 | `aclblasStatus_t`，见 2.1 错误码约定 |

### 2.5.2 与标杆算子相比的约束与差异

1. 归约顺序与标杆不保证逐位一致，按精度阈值（atol/rtol=2^-13 等）判定。
2. 不支持广播，仅单向量归约；非连续访问只能由 `incx` 表达，不引入额外 leading dimension。
3. `incx <= 0` 与 `n <= 0` 一样按 quick return 处理，不遍历向量。
4. 接口为异步语义，API 内部不做 stream 同步，调用方需自行同步后读取 `result`。
5. 增加 `(n-1)*incx` 的 int32 溢出守卫，超出返回 `INVALID_VALUE`（标杆无此显式检查）。

# 三、需求详细设计

## 3.1 调用方式

调用方通过公共头文件声明直接调用，异步下发后在需要时同步 stream 再读取 `result`：

```cpp
aclblasHandle_t handle = nullptr;
aclblasCreate(&handle);
float *d_result = nullptr;
aclrtMalloc((void **)&d_result, sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
// x 为已拷贝到 device 的 complex64 向量
aclblasStatus_t st = aclblasScasum(handle, n, d_x, incx, d_result);
aclrtSynchronizeStream(stream);   // 调用方按需同步
float host_result = 0.0f;
aclrtMemcpy(&host_result, sizeof(float), d_result, sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
```

## 3.2 需求总体设计

Host 侧完成校验与 tiling 计算，tiling 结构按值随 kernel 参数下发；Kernel 侧在 AIV 上做分块向量归约，每核一次 atomic add 写回。

### 3.2.1 Host 侧设计（Tiling）

校验顺序固定为：`handle` → `result` → `x`（仅当 `n>0 && incx>0`）→ quick return → span 守卫。quick return 通过 `aclrtMemcpy(result, 4, &zero, 4, H2D)` 写 0 后返回 SUCCESS，不解引用 device 指针。span 守卫计算 `span = (int64)(n-1)*incx`，若 `span >= INT32_MAX` 返回 `INVALID_VALUE`（float 视图长度 `2*(span+1)` 需落在 uint32 内）。

#### 3.2.1.1 分核策略

```text
cores = min( GetAivCoreCount(), 40, ceil(n / 1024) )
totalBlockNum = n / 4          // 以 4 复数（8 float，32B）为分配粒度
remain        = n % 4
```

边界处理：

| 条件 | 分配方式 |
|---|---|
| `totalBlockNum == 0` | 单核处理 `remain` 个元素 |
| `totalBlockNum <= cores` | 每核一块，最后一块吸收 `remain` |
| 其他 | 均分，前 `remainBlock = totalBlockNum % cores` 核各多一块，最后一块吸收 `remain` |

小 n 缩核的目的：`n <= 1024` 时退化为单核，避免多核调度、`SyncAll` 与 atomic 的固定开销超过计算收益。

#### 3.2.1.2 数据分块和内存优化策略

UB 预算（A2/A3 单核 UB 上限 192KB）：

| 用途 | 大小 |
|---|---|
| 输入队列（双缓冲） | 2 × 80KB |
| ReduceSum workspace | 约 1.3KB（按 20480 float 最大 repeat 估算） |
| 核内标量累加器 | 8 float |
| 输出 | 1 float |
| 合计 | 约 165KB |

单次迭代处理复数个数取 `maxDataCount = 10240`，tile 数 `tileNum = ceil(calNum / maxDataCount)`。`DataCopyPad` 的 uint16 字节上限通过按 8192 复数再分块规避；尾部按 8 float 对齐补 0。tile 间采用软件流水：先预取下一 tile，再计算当前 tile，使 MTE2 搬运与向量计算重叠。

#### 3.2.1.3 tilingKey 规划策略

| 条件 | tilingKey | kernel 分支 |
|---|---|---|
| 单一 complex64 输入，`incx` 在 kernel 内运行时判定 | 不设置 tilingKey | 统一 kernel，`incx==1` 走连续 DataCopy，`incx>1` 走成对 gather |

理由：数据类型唯一、`incx` 分支代价低且不影响 UB 预算，引入 tilingKey 只会增加编译与维护成本。

### 3.2.2 Kernel 侧设计

#### 3.2.2.1 Kernel 侧实现描述

1. **视图转换**：complex64 按 2n 个 float 解释，复数 i 对应 float 下标 `2i`（Re）与 `2i+1`（Im），因此 `result = Σ|float|`。
2. **Init**：从按值传入的 tiling 结构解析 `n/incx/useCoreNum/startOffset[]/calNum[]`；构造 `GlobalTensor<float>`，长度 `incx==1 ? 2*n : 2*((n-1)*incx+1)`；初始化 UB 双缓冲输入队列、ReduceSum workspace、8 float 核内累加器与 1 float 输出；先将 `outGM[0]` 写 0，再 `SyncAll()` 保证所有核的 atomic add 发生在其后。
3. **Process**：进入 `SetAtomicAdd<float>()`；按 `maxDataCount` 分 tile 迭代，`incx==1` 用 `DataCopy` 连续搬入 `2*count` 个 float，`incx>1` 按 `(offset+i)*incx*2` 成对 `GetValue` gather（保证 Re/Im 不被拆散）；每 tile 做 `Abs` + `ReduceSum` 得到部分和并累加到 UB 标量累加器。
4. **写回**：循环结束后每核只做 1 次 atomic add 写 `outGM`，避免每 tile 一次 atomic 在单地址上串行化；随后 `SetAtomicNone()`。

#### 3.2.2.2 Ascend C 实现流程图

```text
Kernel 入口
  │
  ├─ 解析 tiling（n, incx, useCoreNum, startOffset, calNum）
  ├─ 构造 GlobalTensor<float>（长度按 incx 分支）
  ├─ 初始化 UB：输入队列×2 / workspace / 累加器 / 输出
  ├─ outGM[0] = 0；SyncAll()
  ├─ SetAtomicAdd<float>()
  │    └─ for tile in 0..tileNum-1
  │         ├─ 预取下一 tile（MTE2）
  │         ├─ incx==1 ? DataCopy 连续搬入 : 成对 GetValue gather
  │         ├─ Abs → ReduceSum → 累加到 UB 标量
  │         └─ 尾部按 8 float 对齐补 0
  ├─ 每核 1 次 atomic add 写 outGM
  ├─ SetAtomicNone()
  └─ 结束
```

#### 3.2.2.3 与标杆算子流程图的差异点和原因

1. 标杆按线程块并行归约，本实现按 AIV 核 + tile 两级划分，原因是昇腾 AI Core 的并行单元是 AIV 核，且 UB 容量决定 tile 粒度。
2. 标杆每元素独立累加，本实现先用 `ReduceSum` 做 tile 内树形归约再累加标量，减少指令条数。
3. 标杆全局归约用多级/原子归约，本实现采用“先清零 + `SyncAll` + 每核一次 atomic add”，把原子操作次数从 tile 级降到核级。
4. 标杆对 `incx>1` 直接按索引访问，本实现区分连续 DMA 与成对 gather 两条路径，以在常见 `incx==1` 场景拿到满带宽。

## 3.3 支持硬件

| 芯片版本 | 涉及勾选 |
|---|---|
| Atlas 800T A2 / Atlas 800I A2（ascend910b） | √ |
| Atlas 800T A3 / Atlas 800I A3（ascend910_93） | √ |

## 3.4 算子约束限制

- 仅支持 complex64 输入、float32 标量输出，不支持其他数据类型。
- 不支持广播与批量（batched）语义，单次调用只归约一个向量。
- 非连续访问仅由 `incx` 表达，不支持额外 leading dimension。
- `n <= 0` 或 `incx <= 0` 为合法 quick return，不遍历向量。
- `(n-1)*incx >= INT32_MAX` 视为非法输入，返回 `INVALID_VALUE`。
- 归约顺序不保证与标杆逐位一致，按精度阈值判定。

# 四、特性交叉分析

| 交叉对象 | 影响分析 |
|---|---|
| 同族实数算子 `aclblasSasum` | 复用同一 AIV + Abs + ReduceSum + AtomicAdd 范式与分核思路；complex64 版本仅多一层 float 视图转换，接口同构，便于统一维护 |
| arch35 `scasum`（SIMT 范式） | 两套实现共用公共头文件声明与 CSV 用例格式，行为语义需保持一致（quick return、错误码、精度阈值） |
| 精度标准 | 归约顺序不同导致结果非逐位一致，需依赖 atol/rtol 与 matched_ratio 判定，不能做位精确比对 |
| 调用框架（异步 API） | 内部不同步 stream，避免破坏调用方流水；quick return 路径的 H2D 写 0 需在同一 stream 上保序 |
| 测试框架 | arch22 与 arch35 共用 `scasum_test` 注册分支，CMake 改动需同时兼容两种架构目录 |

# 五、可维可测分析

## 5.1 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
|---|---|---|
| 精度 | FLOAT32 标量：atol=rtol=2^-13，matched_ratio ≥ 0.99，max_abs_error ≤ 1e-2 或 32 ULP | 生态算子开源精度标准 |
| 性能 | 平均单次耗时 ≤ A100 标杆 1.25 倍（GPU/NPU 耗时比 ≥ 0.8） | 任务书性能要求与 gpu_baseline 基准 |
| 内存 | 不涉及 | 任务书内存要求章节 |

## 5.2 测试方案

- 驱动方式：GTest + CSV 参数化，复用 `test/asum/scasum/scasum_param.h`、`scasum_golden.h`。
- 用例规模：任务书 CSV 1200 条；另追加 20 条 `GAUSS_NORM_5_2` 正态分布用例（n 取 16/64/256/1024/4096/65536，incx 取 1/2/3）；其中 200 条 `TC_PF_` 前缀为性能用例。
- 路径覆盖：

| 路径 | 校验方式 |
|---|---|
| 正常计算 | device buffer + CPU double 累加 golden + `verifyScalar` |
| quick return | `n<=0` / `incx<=0` 时断言 `result == 0.0f` 且返回 SUCCESS |
| 负向 | null handle / null result / null x / span 溢出，断言对应错误码 |
| 性能 | `[PERF]` 输出，warmup 10 次 + 100 次 aclrtEvent 计时取均值 |

- 执行方式：精度与性能分别由仓内 `verify_accuracy.py`、`verify_performance.py` 脚本按 SoC 与 device 参数驱动，性能用例通过 gtest filter 与精度用例隔离统计。

## 5.3 兼容性分析

本算子为 arch22 新增实现，不涉及历史版本兼容。接口声明位于公共头文件 `include/cann_ops_blas.h`（已存在，与 950PR 共用），arch22 实现直接对接，供其他产品线复用；与 arch35 实现保持相同的参数语义与错误码约定，调用方无需按架构区分。

## 5.4 风险与遗留项

| 风险/遗留项 | 说明 | 应对 |
|---|---|---|
| 大 n 且 incx>1 的访存放大 | gather 路径访存效率低于连续 DMA | 成对 gather 保证 Re/Im 合并访问，必要时后续评估按 tile 预取 |
| 单地址 atomic 竞争 | 多核同时 atomic add 到同一标量 | 已降为每核一次 atomic，并用 `SyncAll` 保证清零先行 |
| 精度阈值边界 | 大 n 累加误差随规模增长 | golden 用 double 累加，按 matched_ratio 与 ULP 双判据 |
| 上板数据缺失 | 本文为设计阶段文档，尚无作者实测数据 | 评审后按 5.2 方案执行精度与性能验证并补充结果 |

# 六、参考资料

1. 同一任务已合入设计文档，团队 Z3824，任务目录 `11-aclblasScasum-A2A3`，仓库路径：`04_tasks/01_community-task-2026/tasklist/11-aclblasScasum-A2A3/Z3824/docs/design.md`（仓库采用 MIT License）。
2. 同一任务别名目录 `09-aclblasScasum-A2A3`、`11-1-aclblasScasum-A2A3` 下的设计文档与上述文档任务事实一致，仅在目录命名上存在差异，本文以多数说法为准（仓库采用 MIT License）。
