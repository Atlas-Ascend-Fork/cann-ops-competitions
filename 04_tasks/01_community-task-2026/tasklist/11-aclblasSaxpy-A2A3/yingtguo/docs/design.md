# aclblasSaxpy 算子设计文档

| 算子名 / 接口名 | aclblasSaxpy |
| --- | --- |
| 所属社区任务 | 11-aclblasSaxpy-A2A3 |
| 适配硬件 | Atlas A2/A3（910B 系列，arch22） |
| 工程模式 | Host C API + Kernel 直调 |
| 实现落位 | blas/axpy/arch22/ |
| 测试落位 | test/saxpy/arch22/ |
| 开发者 / 团队 | yingtguo |
| 文档状态 | 待评审 |

> 说明：本设计文档在 AI 辅助下编写，任务事实取自同一任务下已合入的设计文档（见“六、参考资料”）。本文为设计阶段文档，尚未上板实测，不含作者实测数据。

# 一、需求背景

## 1.1 需求来源

- 任务出处：2026 年 11 月 CANN 开源社区任务，任务目录 `11-aclblasSaxpy-A2A3`（别名目录：`11-11-aclblasSaxpy-A2A3`、`11-2-aclblasSaxpy-A2A3`、`11月社区任务-aclblasSaxpy算子开发（A2A3）`）。
- 合入目标仓：cann/ops-blas；算子代码交付到 `blas/axpy/arch22/`，测试代码交付到 `test/saxpy/arch22/`。
- 交付内容：aclblasSaxpy 在 Atlas A2/A3（arch22）上的 Ascend C 实现（Host 入口、参数校验、Tiling 下发、Device Kernel），及对应精度/性能/负向测试工程。
- 验收流程：按 cann-competitions 社区任务流程提交 PR，经评审合入。

## 1.2 背景介绍

### 1.2.1 算子功能与算子分析

- 功能：BLAS Level-1 向量组合算子，完成 `y ← α·x + y`（单精度实数，y 原地覆写）。
- 数学公式（0 基展开）：`y[i·incy] = α × x[i·incx] + y[i·incy]`，i = 0..n−1；n ≤ 0 时 y 不修改。
- 输入：α（FLOAT32 Host 标量）、x/y（FLOAT32 一维向量，Device 内存，步长 incx/incy 可正可负）；输出：y 原地覆写。
- 计算量：n 次乘加，约 2n flops；访存量：读 2n + 写 n 个 float，共 12n 字节，属访存受限算子，性能目标是打满带宽。
- 需处理的快速返回：n≤0 与 α==0.0 均为合法 no-op（Netlib saxpy.f 语义，α==0 时不读取 x）。

### 1.2.2 标杆算子支持的数据类型和数据格式

| 项目 | 标杆（cublasSaxpy / cblas_saxpy） | 本算子 |
| --- | --- | --- |
| 向量 dtype | FLOAT32 | FLOAT32（一致） |
| 标量 dtype | FLOAT32 | FLOAT32（一致） |
| 向量格式 | 一维连续或跨步（incx/incy），物理长度 1+(n−1)×\|inc\| | 同左 |
| 步长 | 任意非零 int32，可正可负 | 同左 |
| 排布 | ND | ND |

### 1.2.3 标杆算子实现描述

以 Netlib BLAS 的 saxpy.f 参考实现为语义基准，cublasSaxpy 为性能标杆：

1. 入口校验句柄与参数；
2. `n ≤ 0` 直接 RETURN；`α == 0.0` 直接 RETURN；
3. 按步长正负确定起始物理下标（负步长自 span 尾端起始）；
4. 循环 n 次：`y[j] = y[j] + α·x[k]`，j/k 按步长累加，连续存储方向由步长符号决定。

### 1.2.4 标杆算子实现流程图

```text
开始
  │
  ├─ n ≤ 0 ? ──是──> 直接返回（no-op）
  ├─ α == 0 ? ──是──> 直接返回（不读 x）
  │
  ├─ 计算 x/y 的物理起点（按 inc 符号）
  ▼
i = 0
  │
  ▼
┌─> y[i·incy] = y[i·incy] + α·x[i·incx]
│   i = i + 1
│   i < n ?
└──是──┘
  │否
  ▼
结束
```

### 1.2.5 现状分析

- 仓内 `blas/axpy/arch35/` 已有 950PR 上的 saxpy 实现（算法、参数校验 `ValidateSaxpyParams` 与入口逻辑可直接复用），本任务为向 arch22 的移植。
- 公共头 `include/cann_ops_blas.h` 中 aclblasSaxpy 声明已存在（与 950PR 共用），不新增接口。
- arch22 下 `blas/axpy/` 目录已有 caxpy 骨架可参照工程接入；测试注册方面，`test/saxpy/CMakeLists.txt` 当前仅 arch35 注册 GTest，本任务需补 arch22 分支注册。

# 二、需求分析

## 2.1 需求描述

- 使用 Ascend C 在 Atlas A2/A3（arch22）上实现 aclblasSaxpy：Host C API + Kernel 直调。
- 支持 FLOAT32、任意非零步长（正负）、n≤0 快速返回；返回码对齐任务书口径。
- 精度：mixed_tolerance FLOAT32 标准对齐 cblas_saxpy golden。
- 性能：平均单次耗时 ≤ cublasSaxpy（同规模同 dtype 同步长）实测标杆的 1.25 倍。

## 2.2 需求拆解

| 编号 | 需求 | 设计对应章节 |
| --- | --- | --- |
| R1 | 接口签名与参数校验、返回码对齐 | 3.1 / 3.2.1 |
| R2 | 连续路径（incx==incy==1）高性能实现 | 3.2.1.1 / 3.2.2 |
| R3 | 跨步路径（任意非零步长，含负）实现 | 3.2.1.1 / 3.2.2 |
| R4 | Host 侧 Tiling 与 alpha Host 标量下发 | 3.2.1 |
| R5 | 精度达标（mixed_tolerance FLOAT32） | 5.1 / 5.2 |
| R6 | 性能达标（≤1.25× 标杆） | 5.1 / 5.2 |
| R7 | 测试工程与 CMake 注册 | 5.2 / 5.3 |

## 2.3 外部组件依赖

| 依赖 | 用途 | 说明 |
| --- | --- | --- |
| cann-competitions 任务流程 | 交付与验收 | 任务书定义交付件与 PR 流程 |
| Netlib BLAS saxpy.f | 语义基准 | n≤0 / α==0 快速返回口径 |
| cblas_saxpy（float32） | 精度 golden | 仓内 saxpy_golden.h 同口径 |
| cublasSaxpy | 性能标杆 | gpu_baseline.csv 中的同规模数据 |
| opbase 精度标准 | mixed_tolerance_standard | FLOAT32 阈值来源 |

## 2.4 内部适配模块

| 模块 | 改动 | 说明 |
| --- | --- | --- |
| include/cann_ops_blas.h | 不改动 | 声明已存在 |
| blas/axpy/arch22/ | 新增 saxpy 文件 | host/tiling/kernel 分文件 |
| test/saxpy/arch22/ | 新建测试工程 | CSV 用例 + GTest |
| test/saxpy/CMakeLists.txt | 补 arch22 GTest 注册 | arch35 行为不变 |

## 2.5 需求模块设计

### 2.5.1 Ascend C 算子原型（接口定义）

```cpp
aclblasStatus_t aclblasSaxpy(aclblasHandle_t handle, int n,
                             const float* alpha, float* x, int incx,
                             float* y, int incy);
```

| 参数 | 含义 | 数据类型 | 约束 |
| --- | --- | --- | --- |
| handle | 库上下文句柄 | attr | nullptr 返回 ACLBLAS_STATUS_HANDLE_IS_NULLPTR |
| n | 元素个数 | int32 | n≤0 时 no-op 返回 SUCCESS，不访问 alpha/x/y |
| alpha | 标量 α 指针（Host 内存） | FLOAT32 | n>0 时 nullptr 返回 INVALID_VALUE；标量值不校验 |
| x | 输入向量（Device） | FLOAT32 | n>0 时 nullptr 返回 INVALID_VALUE |
| incx | x 步长 | int32 | 非零、非 INT32_MIN，否则 INVALID_VALUE |
| y | 输入兼输出（Device） | FLOAT32 | 同 x |
| incy | y 步长 | int32 | 同 incx |
| 返回值 | 状态码 | aclblasStatus_t | SUCCESS / HANDLE_IS_NULLPTR / INVALID_VALUE / INTERNAL_ERROR |

### 2.5.2 与标杆算子相比的约束与差异

- 校验顺序以任务书为准：handle → n≤0 → 指针空 → 步长非法 → 跨度溢出（int64 计算）→ 返回，与 cublasSaxpy 语义一致但错误码用 ACLBLAS 体系。
- α==0.0 语义对齐 Netlib：直接返回，y 不变，不读取 x。
- (n−1)×|incx| 或 (n−1)×|incy| 超 int32 表示范围时返回 INVALID_VALUE（host 侧 int64 计算）。
- 工程形态差异：本算子为 Kernel 直调（非图模式），n/incx/incy 为运行时入参，host 按运行时 n 一次 Tiling，无 dynamic shape 需求。

# 三、需求详细设计

## 3.1 调用方式

Host C API + Kernel 直调，经 handle 绑定的 stream 异步下发。调用示例：

```cpp
aclblasHandle_t handle;
aclblasCreate(&handle);
int n = 1024, incx = 1, incy = 1;
float alpha = 2.0f;
// x, y 为 Device 内存，长度满足 1+(n-1)*|inc|
aclblasSaxpy(handle, n, &alpha, x, incx, y, incy);
aclrtSynchronizeStream(stream);   // 读结果前须同步
```

## 3.2 需求总体设计

### 3.2.1 Host 侧设计（Tiling）

#### 3.2.1.1 分核策略

- 连续路径（incx==1 && incy==1）：`numBlocks = min(coreNum, n)`，每核元素数
  `perCoreN = floor(n / numBlocks / alignUnit) × alignUnit`（alignUnit = 32B/4B = 8 元素，对齐向量指令块），
  余量 `remainder = n − perCoreN × numBlocks` 归末核；n ≥ 核数时所有核均有负载，满足满核原则。
- 跨步路径：`useCoreNum = min(aivCoreNum, n, 64)`，`baseCount = n / useCoreNum`，`remain = n % useCoreNum`，
  前 remain 核各承担 baseCount+1；逐核记录 startOffset 与 calCount，kernel 内直接按核索引取分片。
- 边界处理：n≤0 不下发 kernel；分到 calCount==0 的核在 kernel 内直接返回。

#### 3.2.1.2 数据分块和内存优化策略

- 连续路径 UB 预算：两路 VECIN buffer（xBuf、yBuf）+ 一路 VECOUT 复用 yBuf，每 tile 元素数
  `tileSize = UB_SIZE / (2 × sizeof(float))` 向下对齐 alignUnit，上限 32768 元素。
- 双 buffer 流水：CopyIn(x,y) 与 Axpy/CopyOut 交替，掩盖搬运延迟。
- 尾块处理：末核 remainder 与 tile 余块用 DataCopyPad 读入、计算后按实际长度写回。
- 跨步路径：无 UB 中转，SIMT 线程直接读写 GM，UB 无占用。
- workspace：逐元素原地覆写，无临时量，workSpace 传 nullptr。
- alpha 为 Host 内存标量：提交前在 Host 侧同步解引用，值随 tiling 结构下发，不引用 Host 指针到 Device 侧。

#### 3.2.1.3 tilingKey 规划策略

路径分派在 Host 侧完成，两 kernel 入口独立编译，kernel 内无按 shape 重编译的需求，因此不引入 tilingKey：

| 条件 | 分派目标 | kernel 分支 |
| --- | --- | --- |
| incx==1 && incy==1 | saxpy_aiv_kernel（AIV/UB 流水） | 单一主循环 + 尾块分支 |
| incx≠1 或 incy≠1 | saxpy_simt_kernel（SIMT） | grid-stride 线程循环 |

### 3.2.2 Kernel 侧设计

#### 3.2.2.1 Kernel 侧实现描述

- **Init 阶段**：解析 tiling（totalN / perCoreN / remainder / tileSize / alpha，或 incx / incy / useCoreNum / startOffset[] / calCount[] / nthreads）；SetGlobalBuffer 绑定 x/y；InitBuffer 分配 xBuf/yBuf 及对应 queue。
- **连续路径 Process**：
  1. 计算 myCount_（末核含 remainder）；myCount_==0 直接返回；
  2. 按 tileSize 分 tile 循环：CopyIn（x、y 两路 GM→UB）→ Axpy（`yLocal = yLocal + alpha × xLocal` 向量指令）→ CopyOut（y UB→GM）；
  3. 末尾余块：对齐部分 DataCopy，不足对齐部分 DataCopyPad，写回裁剪。
- **跨步路径 Process**：每核取自身 startOffset/calCount；calCount==0 直接返回；`asc_vf_call` 启动 nthreads 线程，线程束按 grid-stride 循环，每线程按下标公式 `y[j] = alpha·x[k] + y[j]`（k = start + i·incx，j = start + i·incy）直接读写 GM，负步长天然成立（下标公式保留符号）。
- **无 workspace**：原地覆写，无临时量。

#### 3.2.2.2 Ascend C 实现流程图

```text
Host: 校验(handle/n/指针/步长/跨度) ──失败──> 返回错误码
  │成功
  ▼
Host: alpha 解引用 → 生成 tiling → 按步长分派 kernel → 下发
  │
  ▼ Device
Init: 解析 tiling / SetGlobalBuffer / InitBuffer
  │
  ├─ 连续路径 ──> 分核 myCount_==0? ──是──> 返回
  │                  │否
  │                  ▼
  │          ┌─> CopyIn(x,y) → Axpy → CopyOut(y)
  │          │    tile 循环完? ──否──┐
  │          └───────────────────────┘
  │
  └─ 跨步路径 ──> calCount==0? ──是──> 返回
                     │否
                     ▼
             asc_vf_call 启动线程束
             grid-stride: y[j]=α·x[k]+y[j] 直接读写 GM
  │
  ▼
结束
```

#### 3.2.2.3 与标杆算子流程图的差异点和原因

1. 单线程循环 → 多核 + 线程束并行：标杆 CPU 循环逐元素；Ascend C 按 AIV 核与线程两级并行，提升带宽利用率。
2. 连续路径引入 UB 中转：先 DataCopy 到 UB 再执行向量指令 Axpy，最后写回；原因是向量指令要求操作数在 UB，且流水可掩盖搬运。
3. 跨步路径不走 UB：因非对齐跨步访问的 pad 语义复杂、性能劣于 SIMT 直接计算，故采用 `__simt_vf__` 直接读写 GM。
4. 新增 Host 侧校验与 Tiling 阶段：标杆在库内部简单分支，本算子需显式校验并生成分片参数下发。

## 3.3 支持硬件

| 支持的芯片版本 | 涉及 |
| --- | --- |
| Atlas A2/A3 训练系列（910B，arch22） | ✅ 本任务目标 |
| Atlas 950PR（arch35） | ❌ 已有实现，本任务不改 |

## 3.4 算子约束限制

- incx==0 或 incy==0、或为 INT32_MIN：非法输入，返回 INVALID_VALUE。
- (n−1)×|incx| 或 (n−1)×|incy| 超 int32 表示范围：返回 INVALID_VALUE。
- 非连续访问仅按 BLAS 步长语义支持，不支持 broadcast、0 维 tensor、图模式 dynamic shape。
- 原地语义：y 复用输入输出内存，x 只读。
- 异步执行：返回成功仅表示已提交；读结果前须 aclrtSynchronizeStream。
- 确定性：同输入同步长跨次执行 bit 级一致。

# 四、特性交叉分析

- 同族算子：`blas/axpy/arch22/` 既有 caxpy 与本算子共享目录与构建配置，新增 saxpy 文件不影响 caxpy；arch35 路径零改动。
- 接口层：公共头声明已存在，与 950PR 共用，无平行接口，无接口兼容性风险。
- 精度标准：统一采用 opbase mixed_tolerance_standard（FLOAT32），与仓内其他 BLAS-1 算子口径一致，不引入独立标准。
- 调用框架：Kernel 直调 + stream 异步，与仓内 axpy 族既有模式一致；不接图模式。
- 附带修改仅 `test/saxpy/CMakeLists.txt` 的 arch22 GTest 注册，向后兼容。

# 五、可维可测分析

## 5.1 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度 | FLOAT32：rtol=atol=2^-13(约1.2e-4)，required_matched_ratio=0.99，max_abs_error_limit=1e-2 or 32ULP；逐元素 \|actual−golden\| ≤ atol+rtol×\|golden\|；同为 NaN / 同号 Inf 视为等效，非有限值不计入统计 | mixed_tolerance_standard（opbase docs/zh/ops_precision_standard），任务书 §3.2 |
| 性能 | 平均单次耗时 ≤ cublasSaxpy 同规模标杆 ×1.25；msprof op 采集 task duration，warmup 5 次 + 有效采样 ≥10 次取平均，仅 SUCCESS 样本计入 | 任务书 §3.3 + test_cases/gpu_baseline.csv |

## 5.2 测试方案

- 测试工程：`test/saxpy/arch22/` 新建，CSV 用例描述 + C++ GTest 加载执行，并在 `test/saxpy/CMakeLists.txt` arch22 分支补 `ops_blas_add_gtest_tests(${OPS_BLAS} saxpy_test)` 注册。
- 用例规模：精度全量 1000 条、性能子集 200 条（单 dtype 按 dtype 面 100% 分摊）。
- 覆盖域：边界（n=0、n=1、全零向量、alpha=0.0/1.0）；跨步组合 {1,2,7,−1,−3}；负向（handle nullptr、n>0 时 alpha/x/y nullptr、incx/incy==0 或 INT32_MIN、跨度溢出）。
- 输入生成：均匀分布 [−5,5] 50% + 正态分布（μ∈[−5,5]、σ∈[0.1,2]）50%；任务自带 gen_csv.py 仅含均匀分布，正态用例由本任务补充生成器并在自测报告说明。
- 负向用例不按 (n−1)×|inc| 预分配缓冲，以单元素 dummy 或 nullptr 占位，防测试工程自身分配溢出误判。
- 执行方式：GTest runner 输出精度比对与负向返回码断言；性能用 msprof op 模式，复现步骤见 test_cases/README.md。

## 5.3 兼容性分析

- 新增 arch22 实现，不改公共头，无接口兼容性问题。
- arch35 既有实现与测试零改动，其他产品线不受影响。
- 同目录 caxpy 工程结构不受新增文件影响。

## 5.4 风险与遗留项

- 风险：跨步路径在极端大步长 + 小 n 场景下线程利用率低；通过 min(核数, n) 分核与负步长下标公式保证正确性，性能以实测为准。
- 风险：正态分布用例生成器需本任务补充，若与任务口径有出入在自测报告中说明。
- 遗留项：精度与性能实测数据待上板验证后回填自测报告，本文不预填任何数字。

# 六、参考资料

- 04_tasks/01_community-task-2026/tasklist/11-aclblasSaxpy-A2A3/jyk2026/docs/design.md（任务目录 11-aclblasSaxpy-A2A3，团队 jyk2026，MIT License）
