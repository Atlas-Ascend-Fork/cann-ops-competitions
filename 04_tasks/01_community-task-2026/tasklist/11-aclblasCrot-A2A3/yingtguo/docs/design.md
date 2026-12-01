# aclblasCrot 算子设计文档

| 项目 | 内容 |
| --- | --- |
| 算子名 / 接口名 | aclblasCrot / aclblasCrot |
| 所属社区任务 | 11-aclblasCrot-A2A3 |
| 适配硬件 | Atlas A2/A3 训练系列（arch22） |
| 工程模式 | Ascend C kernel 直调（host 入口 + 校验 + tiling + device kernel，handle 绑定 stream） |
| 实现落位 | `blas/rot/arch22/` |
| 测试落位 | `test/rot/crot/arch22/` |
| 开发者 / 团队 | yingtguo |
| 文档状态 | 待评审 |

> 说明：本设计文档在 AI 辅助下编写，任务事实取自同一任务下已合入的设计文档（见“六、参考资料”）。本文为设计阶段文档，尚未上板实测，不含作者实测数据。

# 一、需求背景

## 1.1 需求来源
本任务属于 2026 年 11 月社区任务批次，任务目录名为 `11-aclblasCrot-A2A3`（同任务另有 `11-11-aclblasCrot-A2A3`、`11-4-aclblasCrot-A2A3`、`11-aclblasCrot`、`11月社区任务-aclblasCrot算子开发（A2A3）`、`7a42143a91d54df58451707188133781-aclblasCrot-A2A3` 等别名目录）。交付物合入 CANN 的 ops-blas 仓：算子实现落在 `blas/rot/arch22/`，测试工程落在 `test/rot/crot/arch22/`，并在 `test/rot/crot/CMakeLists.txt` 的 arch22 分支补注册。验收按社区任务流程执行，以任务书交付件清单与 PR 合入要求为准。

## 1.2 背景介绍

### 1.2.1 算子功能与算子分析
aclblasCrot 对一对长度为 n 的单精度复向量做逐元素 Givens 平面旋转，x、y 均原地更新：

- `x[i] ← c·x[i] + s·y[i]`
- `y[i] ← c·y[i] − conjg(s)·x[i]`（右侧 x 为旋转前的原始值）

其中 c 为 float 实标量，s 为 complex64 复标量，conjg 只作用于 y 更新项。输入输出均为 COMPLEX64 一维向量，逻辑长度 n，物理长度分别为 `1+(n−1)×|incx|` 与 `1+(n−1)×|incy|`，步长可正可负。计算量为每元素 2 次复数乘加（展开为 8 次 float 乘、8 次 float 加），访存量为每元素 2 读 2 写（x、y 各一次读一次写），属典型访存受限算子，优化重点在访存流水而非算力。

### 1.2.2 标杆算子支持的数据类型和数据格式
| 项目 | 标杆 cublasCrot | 本算子 aclblasCrot |
| --- | --- | --- |
| x / y 数据类型 | COMPLEX64 | COMPLEX64 |
| c 数据类型 | FLOAT32（实标量） | FLOAT32（实标量） |
| s 数据类型 | COMPLEX64（复标量） | COMPLEX64（复标量） |
| 存储格式 | 一维向量 + 正负步长 | 一维向量 + 正负步长 |
| 返回码 | cublasStatus_t | aclblasStatus_t |

### 1.2.3 标杆算子实现描述
1. 校验 handle 非空，为空返回句柄空指针错误。
2. 校验 n：n<0 返回非法参数；n=0 直接快速返回成功且不触碰 x/y。
3. 校验步长：incx/incy 为 0 或 INT32_MIN 时返回非法参数，跨度 `(n−1)×|inc|` 溢出 int32 亦返回非法参数。
4. n>0 时校验 x/y/c/s 指针非空。
5. 按步长定位物理下标，逐元素读取 x、y，暂存原始 x，计算 x'、y' 后原地写回。

### 1.2.4 标杆算子实现流程图
```text
开始
  │
  ├─ handle == nullptr ? ──是──> 返回 HANDLE_IS_NULLPTR
  │
  ├─ n < 0 ? ──是──> 返回 INVALID_VALUE
  │
  ├─ n == 0 ? ──是──> 返回 SUCCESS（不改 x/y）
  │
  ├─ incx/incy 非法或跨度溢出 ? ──是──> 返回 INVALID_VALUE
  │
  ├─ x/y/c/s 有空指针 ? ──是──> 返回 INVALID_VALUE
  │
  └─ 逐元素：读 x[i]、y[i] → 暂存 x[i] → 算 x'、y' → 写回
        │
        └─ i < n ? ──是──> 继续；否 ──> 返回 SUCCESS
```

### 1.2.5 现状分析
ops-blas 仓中 `blas/rot/arch35/` 已有 crot 的 950PR 实现，算法形态、host 校验顺序与 tiling 思路可直接借鉴；`blas/rot/arch22/` 已有同族 csrot 的工程骨架与 CMake 接入样例，可作为 arch22 分层参照。公共头 `include/cann_ops_blas.h` 中 `aclblasCrot` 声明已存在，签名与任务书一致，本任务不新增、不修改公共接口。本任务新增的是 arch22 路径下的 crot 算子实现与对应测试工程，以及 arch22 的测试注册项。

# 二、需求分析

## 2.1 需求描述
用 Ascend C 在 Atlas A2/A3（arch22）上以 kernel 直调方式实现 aclblasCrot：支持 COMPLEX64 的 x/y、FLOAT32 的 c、COMPLEX64 的 s，支持正负步长与 n=0 快速返回，c/s 支持 Host 与 Device 两种内存位置；精度按 mixed_tolerance 的 FLOAT32 口径（实部、虚部分别）对齐 crot 语义 golden；性能达到 cublasCrot 平均单次耗时的 0.8 倍以上（即耗时不超过标杆的 1.25 倍）。

## 2.2 需求拆解
| 编号 | 需求 | 设计对应章节 |
| --- | --- | --- |
| R1 | 接口与参数校验顺序、返回码对齐标杆 | 2.5.1、3.2.1 |
| R2 | COMPLEX64 逐元素旋转计算正确，y 使用原始 x | 3.2.2.1 |
| R3 | 正负步长与非连续访问支持 | 3.2.1.2、3.2.2.1 |
| R4 | c/s 双内存位置自动判定 | 3.2.1、3.2.2.1 |
| R5 | 分核与 UB 分块满足性能门槛 | 3.2.1.1、3.2.1.2 |
| R6 | 精度与性能验收、测试覆盖 | 5.1、5.2 |

## 2.3 外部组件依赖
| 组件 | 用途 | 说明 |
| --- | --- | --- |
| CANN runtime（aclrt） | 指针属性查询、stream 同步 | 用于 c/s 的 Host/Device 判定 |
| Ascend C 编程框架 | kernel 编写与向量指令 | arch22 向量指令集 |
| GTest | 测试工程框架 | 参照仓内 arch35 测试模式 |
| msprof op | 性能采集 | warmup 5 + 有效采样 ≥10 取平均 |

## 2.4 内部适配模块
| 模块 | 适配内容 |
| --- | --- |
| host 入口 | 参数校验、c/s 位置判定、tiling 计算与下发 |
| tiling | 分核、tile 切分、tilingKey 选择 |
| kernel | CopyIn / 计算 / CopyOut 三段流水 |
| 测试注册 | `test/rot/crot/CMakeLists.txt` arch22 分支补注册 |

## 2.5 需求模块设计

### 2.5.1 Ascend C 算子原型（接口定义）
```cpp
aclblasStatus_t aclblasCrot(
    aclblasHandle_t handle, int n, aclblasComplex* x, int incx,
    aclblasComplex* y, int incy, const float* c, const aclblasComplex* s);
```

| 参数 | 含义 | 类型 | 约束 |
| --- | --- | --- | --- |
| handle | 库上下文句柄，携带 stream | Host 标量 | 为空返回 HANDLE_IS_NULLPTR |
| n | 元素个数 | int32 | n<0 返回 INVALID_VALUE；n=0 快速返回 SUCCESS |
| x | 复向量 x，原地更新 | Device COMPLEX64 | n>0 时为空返回 INVALID_VALUE |
| incx | x 步长，可正可负 | int32 | 非 0、非 INT32_MIN，跨度不溢出 int32 |
| y | 复向量 y，原地更新 | Device COMPLEX64 | 同 x |
| incy | y 步长 | int32 | 同 incx |
| c | 旋转余弦 | FLOAT32 指针 | n>0 时为空返回 INVALID_VALUE，值不校验 |
| s | 旋转正弦 | COMPLEX64 指针 | 同 c |
| 返回值 | aclblasStatus_t | — | SUCCESS / INVALID_VALUE / HANDLE_IS_NULLPTR |

### 2.5.2 与标杆算子相比的约束与差异
- 校验顺序固定为 handle → n → 步长 → 指针，快速返回不得先于判空。
- c/s 允许 Host 或 Device 内存，运行时自动判定；标杆无此双位置语义。
- 步长跨度以 host 侧 int64 计算后再判溢出，避免中间结果回绕。
- 不涉及 broadcast 与动态 shape，形状固定为一维。
- x/y 原地更新，不返回视图。

# 三、需求详细设计

## 3.1 调用方式
调用方创建 handle 并绑定 stream，准备 Device 侧 x/y 与 c/s，调用接口后同步 stream 再读回结果。示例：

```cpp
aclblasHandle_t handle;
aclblasCreate(&handle);
aclblasSetStream(handle, stream);
int n = 1024;
float c = 0.6f;
aclblasComplex s = {0.8f, 0.0f};
aclblasStatus_t st = aclblasCrot(handle, n, dx, 1, dy, 1, &c, &s);
aclrtSynchronizeStream(stream);
```

## 3.2 需求总体设计
数据流为 GM(x 段, y 段) → UB（double buffer）→ 寄存器暂存原始 x → 计算 x'、y' → 写回 GM，单次遍历同时产出两个输出，无跨核依赖。

### 3.2.1 Host 侧设计（Tiling）

#### 3.2.1.1 分核策略
设可用 AIV 核数为 `coreNum`，总元素 n 按核均分：

- `perCore = ceil(n / coreNum)`
- 第 k 核处理区间 `[k×perCore, min((k+1)×perCore, n))`
- 实际启用核数 `usedCore = ceil(n / perCore)`，余块归末核

边界处理：n=0 时不下发 kernel；`perCore` 计算用 int64 防溢出；步长非 1 时按逻辑下标均分，物理地址在核内按 `base + i×inc` 计算。

#### 3.2.1.2 数据分块和内存优化策略
单核 UB 预算 `UB_BUDGET` 扣除双缓冲后用于 x/y 两个 tile：

- 单元素占用 `elemBytes = 8`（COMPLEX64）
- `tileElems = floor(UB_BUDGET / (2 × 2 × elemBytes))`，分母中两个 2 分别对应 x/y 两路与 double buffer
- 每核 tile 数 `tileNum = ceil(coreElems / tileElems)`

连续路径（|inc|=1）按 32B 对齐切块走 DataCopy；跨步路径按 `tileElems` 逐元素搬运。原始 x 暂存在 UB 内，避免 GM 二次遍历，访存量维持 2R+2W 每元素。

#### 3.2.1.3 tilingKey 规划策略
| 条件 | tilingKey | kernel 分支 |
| --- | --- | --- |
| incx==1 且 incy==1 | 0 | 连续对齐块 DataCopy 路径 |
| 其他（含负步长、非 1 步长） | 1 | 逐元素下标映射路径 |

c/s 的 Host/Device 来源在 host 侧消解为标量值随 tiling 下发，kernel 不感知，不额外占用 tilingKey。

### 3.2.2 Kernel 侧设计

#### 3.2.2.1 Kernel 侧实现描述
- Init：解析 tiling（n、incx、incy、本核起止、c/s 值），SetGlobalBuffer 绑定 x/y，InitBuffer 申请输入输出队列与暂存缓冲。
- CopyIn：按 tile 将 x 段、y 段搬入 UB，双缓冲流水。
- Compute：将原始 x 暂存；展开复数乘法 `x' = c·x + s·y` 与 `y' = c·y − conjg(s)·x_orig`，各为 4 次 float 乘加；跨步路径先做逻辑下标到物理下标的映射，负步长自尾端起算。
- CopyOut：将 x'、y' 写回 GM 原位置。
- 循环：tile 循环至本核区间结束。

#### 3.2.2.2 Ascend C 实现流程图
```text
kernel 开始
  │
  ├─ Init：解析 tiling、SetGlobalBuffer、InitBuffer
  │
  ├─ 取本核区间 [start, end)
  │
  ├─ tile 循环：
  │    ├─ CopyIn：x 段、y 段 GM → UB（双缓冲）
  │    ├─ 暂存原始 x 到 UB 暂存区
  │    ├─ Compute：x' = c·x + s·y；y' = c·y − conjg(s)·x_orig
  │    └─ CopyOut：x'、y' UB → GM
  │
  └─ 区间处理完 ──> kernel 结束
```

#### 3.2.2.3 与标杆算子流程图的差异点和原因
- 标杆为单线程逐元素循环，本实现按核并行切分区间，原因是昇腾多核架构需显式分核才能打满带宽。
- 标杆在寄存器内暂存原始 x，本实现在 UB 内划暂存区，原因是向量指令批量处理时寄存器容量不足。
- 标杆无 tiling 概念，本实现增加 tilingKey 区分连续与跨步两条路径，原因是连续路径可用对齐 DataCopy 提升搬运效率。
- 标杆 c/s 由调用方直接传值，本实现增加 Host/Device 位置判定，原因是接口允许两种内存位置。

## 3.3 支持硬件
| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Atlas A2/A3 训练系列（910B，arch22） | ✅ 本任务目标 |
| Atlas 950PR（arch35） | ❌ 已有实现，本任务不改 |

## 3.4 算子约束限制
- 仅支持 COMPLEX64 的 x/y、FLOAT32 的 c、COMPLEX64 的 s。
- incx/incy 不得为 0 或 INT32_MIN，跨度 `(n−1)×|inc|` 不得溢出 int32。
- 仅一维向量，不支持 broadcast 与动态 shape。
- 异步执行，读结果前须同步 stream。
- c/s 标量值不做校验，Inf/NaN 按 IEEE 规则自然传播。

# 四、特性交叉分析
- 与同族 csrot：共享 `blas/rot/arch22/` 目录与工程骨架，本任务只新增 crot 文件，不改动 csrot 既有代码路径。
- 与 arch35 crot：算法与校验顺序保持一致，差异仅在 arch22 的 tiling 与向量指令形态，二者互不影响。
- 与精度标准：mixed_tolerance 按实部、虚部分别判定，Inf/NaN 走等效规则单独判定。
- 与调用框架：公共头零改动，接口声明已存在，调用方无需适配新签名。

# 五、可维可测分析

## 5.1 精度标准/性能标准
| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度标准 | x/y 实部、虚部分别按 FLOAT32 判定：rtol=atol=2^-13，ratio 0.99，max_abs 1e-2 或 32×ULP；golden 按 Netlib/LAPACK crot 语义（含 conjg(s)）在测试工程内实现 | mixed_tolerance 标准、任务书 |
| 性能标准 | COMPLEX64 平均单次耗时 ≤ cublasCrot 标杆 ×1.25；msprof op 采集，warmup 5 + 有效采样 ≥10 取平均，仅 SUCCESS 计入 | 任务书、gpu_baseline.csv |

## 5.2 测试方案
- 测试工程：`test/rot/crot/arch22/` 新建 CSV + C++ GTest，参照仓内 arch35 模式，并在 `test/rot/crot/CMakeLists.txt` 补 arch22 注册。
- 尺寸覆盖：0、1、小质数、2 的幂 ±1、非对齐、大规模。
- 步长覆盖：±1、±2、±3 及正负组合。
- 标量覆盖：c=0/1，s=(0,0)/(1,0)/纯虚/大值。
- 负向用例：n=0 期望 SUCCESS；空指针、零步长、INT32_MIN、跨度溢出期望 INVALID_VALUE；handle 为空期望 HANDLE_IS_NULLPTR。
- 特殊值：Inf/NaN 用例单独判定。
- 输入生成：均匀 [-5,5] 50% 与正态 GAUSS_NORM_5_2 50%，实部虚部独立采样；负向用例不按跨度预分配缓冲。

## 5.3 兼容性分析
公共头 `include/cann_ops_blas.h` 中 `aclblasCrot` 声明已存在，本任务不新增不修改任何声明；`blas/rot/arch22/` 仅新增 crot 文件，`test/rot/crot/arch22/` 仅新增测试工程与 CMake 注册，不影响同目录 csrot 与 arch35 既有行为。

## 5.4 风险与遗留项
- 跨步路径逐元素搬运效率低于连续路径，大规模非 1 步长场景可能逼近性能门槛，需在实现阶段关注。
- c/s 的 Device 位置读取依赖 stream 顺序，若调用方在提交前修改标量内存，结果不确定，需在文档中提示。
- 正态分布测试用例需在测试工程内补齐生成逻辑，任务自带脚本仅覆盖均匀分布。
- 本设计阶段未上板实测，精度与性能结论待实现完成后按 5.1 口径验证。

# 六、参考资料
1. `04_tasks/01_community-task-2026/tasklist/11-aclblasCrot-A2A3/jyk2026/docs/design.md`（所属任务目录 `11-aclblasCrot-A2A3`，团队 jyk2026；仓库采用 MIT License）。
