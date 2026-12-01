# aclblasSrot 算子设计文档

| 项目 | 内容 |
| --- | --- |
| 算子名 / 接口名 | aclblasSrot / `aclblasSrot` |
| 所属社区任务 | 11-aclblasSrot-A2A3 |
| 适配硬件 | Atlas A2 / Atlas A3（arch22） |
| CANN 版本 | CANN 9.1.0 |
| 工程模式 | Ascend C Kernel 直调（不经过图算子注册、ACLNN 两段式执行器或 TBE） |
| 实现落位 | `cann/ops-blas` 的 `blas/rot/arch22/` |
| 测试落位 | `cann/ops-blas` 的 `test/rot/srot/arch22/` |
| 开发者 / 团队 | yingtguo |
| 文档状态 | 待评审 |

> 说明：本设计文档在 AI 辅助下编写，任务事实取自同一任务下已合入的设计文档（见“六、参考资料”）。本文为设计阶段文档，尚未上板实测，不含作者实测数据。

# 一、需求背景

## 1.1 需求来源
本任务来自 2026 年 11 月 CANN 开源社区任务，任务目录名为 `11-aclblasSrot-A2A3`（同任务另有 `11-3-aclblasSrot-A2A3`、`11月社区任务-aclblasSrot算子开发（A2A3）` 等别名目录）。交付目标仓为 `cann/ops-blas`，需在 arch22（Atlas A2/A3）上补齐 FLOAT32 平面旋转 `aclblasSrot` 的 Host 与 Kernel 实现、测试用例与 README 支持说明。

## 1.2 背景介绍
### 1.2.1 算子功能与算子分析
`aclblasSrot` 对两个一维向量做 Givens 平面旋转，原地更新 x、y。零基逻辑下标 i∈[0,n)：

```text
px(i) = incx > 0 ? i*incx : (n-1-i)*abs(incx)
py(i) = incy > 0 ? i*incy : (n-1-i)*abs(incy)
x_new[px(i)] = c*x_old[px(i)] + s*y_old[py(i)]
y_new[py(i)] = c*y_old[py(i)] - s*x_old[px(i)]
```

输入为 Device 侧 FLOAT32 一维向量 x、y 与标量 c、s（c/s 可位于 Host 或 Device），输出为原地更新的 x、y。数据类型仅 FLOAT32，存储格式为 ND 一维逻辑向量，物理 span 由步长决定。计算量约 6n 次浮点运算，访存量约 4n 次元素读写（读旧 x/y、写新 x/y），属典型访存受限算子。

### 1.2.2 标杆算子支持的数据类型和数据格式
| 项目 | cuBLAS `cublasSrot` | Netlib BLAS `srot` / `cblas_srot` | 本算子（arch22） |
| --- | --- | --- | --- |
| 数据类型 | FLOAT32 | FLOAT32 | FLOAT32 |
| 数据格式 | 一维逻辑向量 + 步长 | 一维逻辑向量 + 步长 | ND 一维，步长索引 |
| 负步长 | 支持 | 支持 | 支持 |
| 标量位置 | Host / Device | Host | Host / Device（HH、HD、DH、DD） |
| 原地更新 | 是 | 是 | 是 |

### 1.2.3 标杆算子实现描述
1. 校验句柄与 n，n≤0 时直接返回成功。
2. 判定 c、s 分别来自 Host 还是 Device。
3. 按 incx、incy 是否均为 1 分派连续路径或跨步路径。
4. 连续路径先保存旧 x、y，分别生成两份新值后原地写回；跨步路径按步长索引逐元素处理，零步长退化为串行循环。
5. 写回后由调用方同步读取结果。

### 1.2.4 标杆算子实现流程图
```text
开始
  |
  v
[校验 handle]
  |-- 空 --> 返回句柄错误
  v
[判定 n]
  |-- n <= 0 --> 返回成功
  v
[检查 x/y/c/s 指针与步长]
  v
[识别 c、s 来源：Host 或 Device]
  v
[incx==1 且 incy==1 ?]
  |-- 是 --> [连续路径：保存旧值 -> 生成 newX/newY -> 写回]
  |-- 否 --> [跨步路径：步长溢出检查 -> 逐元素索引 -> 写回]
  v
结束（调用方同步后读取输出）
```

### 1.2.5 现状分析
`cann/ops-blas` 中 `blas/rot/arch35/` 已有 950 平台的 Srot 实现，公共头 `include/cann_ops_blas.h` 已存在同签名声明；`blas/rot/README.md` 的产品表标注 950 支持、A2/A3 尚不支持，`blas/rot/arch22/` 下仅有 `csrot` 等同族算子。本任务新增 arch22 的 Srot Host/Kernel/Tiling 源文件与专用测试，不改动 arch35 行为，不新增私有平行接口。

# 二、需求分析

## 2.1 需求描述
在 Atlas A2/A3 上提供与公共声明一致的 `aclblasSrot`：支持正负步长、c/s 四种 Host/Device 位置组合、异步 stream 下发；参数非法时按约定返回码拒绝；数值结果与 Netlib BLAS 3.10.0 的 `cblas_srot` 对拍满足精度门槛；连续路径性能达到任务书规定的 GPU 基线比例。

## 2.2 需求拆解
| 编号 | 需求 | 设计对应章节 |
| --- | --- | --- |
| R1 | 公共接口与 FLOAT32 原地旋转语义 | 2.5.1、3.2.2 |
| R2 | 正负步长索引、间隔元素不变、偏移溢出守卫 | 1.2.1、3.2.1.1、3.4 |
| R3 | handle / n / 指针 / 步长校验顺序与返回码 | 2.5.2、3.2.1.1 |
| R4 | c/s 四种位置组合与异步 stream | 3.2.1.1、3.2.2.1 |
| R5 | arch22 构建接入、Tiling、UB 预算与尾块正确 | 3.2.1.2、3.2.1.3、3.3 |
| R6 | 精度用例与混合容差判定 | 5.1、5.2 |
| R7 | 性能用例与计时口径 | 5.1、5.2 |
| R8 | 约束、兼容性与风险记录 | 3.4、5.3、5.4 |

## 2.3 外部组件依赖
| 组件 | 用途 | 说明 |
| --- | --- | --- |
| CANN 9.1.0 | 编译与运行时 | Ascend C arch22 工具链、ACL Runtime |
| ops-blas 公共设施 | 句柄、平台查询、构建脚本 | 复用现有 `build.sh --ops=srot` 过滤 |
| GTest | 测试框架 | 测试目标由现有 CMake 注册 |
| Netlib BLAS 3.10.0（CBLAS） | CPU golden | 仅测试侧使用，生产 kernel 不依赖 |

## 2.4 内部适配模块
| 模块 | 改动类型 | 内容 |
| --- | --- | --- |
| `blas/rot/arch22/srot_host.cpp` | 新增 | 参数校验、c/s 来源识别、tiling、kernel 启动 |
| `blas/rot/arch22/srot_kernel.cpp` | 新增 | AIV 计算与搬运 |
| `blas/rot/arch22/srot_kernel.h`、`srot_tiling_data.h` | 新增 | Host/Kernel 共用结构与声明 |
| `test/rot/srot/arch22/` | 新增 | 测试源、NPU 包装、用例 CSV |
| `blas/rot/README.md` | 修改 | 补充 A2/A3 支持说明 |

## 2.5 需求模块设计
### 2.5.1 Ascend C 算子原型（接口定义）
```cpp
aclblasStatus_t aclblasSrot(aclblasHandle_t handle, int n,
                            float* x, int incx, float* y, int incy,
                            const float* c, const float* s);
```

| 参数 | 方向 / 位置 | 类型与格式 | 约束与返回行为 |
| --- | --- | --- | --- |
| handle | 输入，Host | aclblasHandle_t | 非空，携带 stream；空返回 HANDLE_IS_NULLPTR，优先于 n=0 |
| n | 属性，Host | int32 | n<0 返回 INVALID_VALUE；n=0 在句柄检查后直接成功 |
| x | 输入/原地输出，Device | FLOAT32，ND 一维 | n>0 非空；物理长度 ≥ `1+(n-1)*abs(incx)` |
| incx | 属性，Host | int32，元素为单位 | n>0 时非零且非 INT_MIN；`(n-1)*abs(incx) ≤ INT32_MAX` |
| y | 输入/原地输出，Device | FLOAT32，ND 一维 | 同 x，长度按 incy 计算 |
| incy | 属性，Host | int32 | 校验同 incx |
| c / s | 输入，Host 或 Device | const float*，各一个 FLOAT32 | n>0 非空；独立查询地址属性，支持 HH/HD/DH/DD；值不校验 |

返回值为 `aclblasStatus_t`：SUCCESS、HANDLE_IS_NULLPTR、INVALID_VALUE、EXECUTION_FAILED、INTERNAL_ERROR。

### 2.5.2 与标杆算子相比的约束与差异
1. 校验顺序固定为 handle → n<0 → n==0 早退 → 指针 → 步长 → 偏移溢出 → 平台查询，与 arch35 的 n≤0 成功语义不同，arch22 按任务书返回 INVALID_VALUE。
2. n>0 时零步长与 INT_MIN 步长均判为非法；n=1 不因乘积为 0 而放行。
3. 所有索引与字节偏移以 64 位计算，避免 `4*px` 在 int32 上溢出。
4. 不移植 arch35 的 SIMT 指令与固定 UB 常数，两路统一采用 FP32 分步乘加。
5. 不要求 `c*c+s*s=1`，不对 c/s 做三角化改写，不短路 `0*Inf`。

# 三、需求详细设计

## 3.1 调用方式
调用方通过公共头引入接口，传入已创建的 handle（携带 stream）与 Device 侧向量，调用后在同 stream 上同步即可读取结果。Host 侧标量在 API 返回前完成取值；Device 侧标量与向量在 stream 完成前须保持有效。

```cpp
aclblasHandle_t handle;
aclblasCreate(&handle);
float *dx, *dy;            // Device 侧，长度按步长分配
float c = 0.6f, s = 0.8f;  // HH 组合
aclblasStatus_t st = aclblasSrot(handle, n, dx, incx, dy, incy, &c, &s);
aclrtSynchronizeStream(stream);   // 之后读取 dx/dy
```

## 3.2 需求总体设计
### 3.2.1 Host 侧设计（Tiling）
#### 3.2.1.1 分核策略
设 N=n>0，C 为平台查询得到的 AIV 核数，U=`(N+7)/8` 为 32B 粒度单元数，目标每核至少 G=4096 个逻辑元素：

```text
A = min(C, max(1, ceilDiv(N, G)), U)
q = U / A, r = U % A
unitBegin(b) = b*q + min(b, r)
begin(b) = 8*unitBegin(b)
end(b) = min(N, 8*(unitBegin(b) + q + (b<r ? 1 : 0)))
```

边界处理：A∈[1,C] 且 q≥1；相邻核区间首尾相接，首核从 0 起，末核截断为 N，故无遗漏无重叠；N≤G 时只启动一核。所有 ceilDiv 用 64 位运算，避免 `N+G-1` 溢出。平台为空、AIV=0 或 UB 不足最小 tile 时返回 INTERNAL_ERROR，不做零核启动。

#### 3.2.1.2 数据分块和内存优化策略
设 B 为查询到的 UB 字节数，R=8192B 为标量暂存、队列与对齐预留。连续路径使用五块 FP32 tile（旧 x、旧 y、newX、newY、work），每块 4T 字节：

```text
20*T + R <= B  =>  T = 8*floor((B-R)/160)
```

跨步路径每元素占一个 32B 槽（8 个 FP32），P 个元素：

```text
160*P + R <= B  =>  P = min(512, floor((B-R)/160))
```

B≤R 或向下取整为 0 时返回内部错误。输入/输出队列深度均为 1，不做 double buffer；workspace=0，无归约与二次 pack。tile 长度只影响单核循环次数，不限制合法 n。

#### 3.2.1.3 tilingKey 规划策略
| 条件 | tilingKey | kernel 分支 |
| --- | --- | --- |
| incx==1 且 incy==1 | 0 | 连续 DMA 搬入 → AIV SIMD → 连续精确写回 |
| 其他合法非零步长 | 1 | 逐元素 4B 搬入 32B 槽 → SIMD → 4B 精确写回 |

tiling 结构体包含 `tilingKey`、`totalN`、`activeBlocks`、`baseUnits`、`extraUnits`、`tileElems`、`cIsDevice`、`sIsDevice`、`incx`、`incy`、`cosValue`、`sinValue`；GM 基址与两个 Device 标量指针作为独立 kernel 参数传入。c/s 位置不为 tilingKey 增加组合。

### 3.2.2 Kernel 侧设计
#### 3.2.2.1 Kernel 侧实现描述
**Init**：由 `GetBlockIdx()` 与分核公式确定 `[begin,end)`，建立 x/y 的 GlobalTensor；Host 来源直接用 tiling 标量，Device 来源在核起始处各读一次 4B 并同步，之后每核固定该次调用的 c/s。

**CopyIn**：key0 用 `DataCopyPad` 按有效长度搬入两块输入队列，GM 长度取 4×len，不向上取整读取调用方未分配的尾部；key1 对每个逻辑元素按 px/py 计算 64 位偏移，用 4B 搬入 32B 对齐槽，槽内其余 7 个 float 补零。两路输入就绪后才进入计算。

**Compute**：队列 DeQue 等待 MTE2 后按依赖顺序执行，复用唯一 work 缓冲：

```text
newX = Muls(oldX, c);  work = Muls(oldY, s);  newX = Add(newX, work)
newY = Muls(oldY, c);  work = Muls(oldX, s);  newY = Sub(newY, work)
```

六步均为 FP32 且保持每步舍入，避免编译器融合为 FMA；key0 的 count=len，key1 的 count=8×len 且仅槽首元素有效。c=0、s=0 或单位旋转不短路，不夹断 NaN/Inf。

**CopyOut**：等待 Vector 完成后按精确长度写回，key1 只写槽首 4B，间隔元素与尾部哨兵保持原样；两输出均完成后才释放旧 x/y。

#### 3.2.2.2 Ascend C 实现流程图
```text
Host: 校验 handle/n/指针/步长/溢出
  |
  v
Host: 查询 AIV 数与 UB，计算分核与 tile，选定 tilingKey
  |
  v
Host: 在 handle stream 上异步启动 arch22 AIV kernel
  |
  v
Kernel Init: 计算本核 [begin,end)，快照 c/s
  |
  v
Kernel: tilingKey == 0 ?
  |-- 是 --> CopyIn 连续搬入 x/y
  |-- 否 --> CopyIn 按步长映射逐元素搬入 32B 槽
  v
Compute: 分步 FP32 乘加生成 newX/newY
  |
  v
CopyOut: 精确长度写回
  |
  v
本核还有 tile ? -- 是 --> 回到 CopyIn
  |-- 否 --> 结束，调用方同步后读取
```

#### 3.2.2.3 与标杆算子流程图的差异点和原因
1. 增加 Host 侧偏移溢出守卫与平台查询失败分支，原因是 arch22 需在启动前拒绝非法 span 并避免零核启动。
2. 连续与跨步路径统一为 CopyIn/Compute/CopyOut 三段式，原因是复用同一套 UB 预算与队列模型，减少分支维护成本。
3. 不使用 arch35 的 SIMT 与零步长串行循环，原因是 arch22 将零步长判为非法，无需退化路径。
4. c/s 在 kernel 起始处快照而非每次计算读取，原因是减少重复访存并保证同 stream 前序写入可见。
5. 计算序列固定为分步乘加而非 Muls+Axpy 混合，原因是两路输出口径一致，便于精度定位。

## 3.3 支持硬件
| 芯片版本 | 涉及勾选 |
| --- | --- |
| Atlas A2（ascend910b） | 是 |
| Atlas A3（ascend910_93） | 是 |
| Atlas 950（arch35） | 否，保持既有实现不变 |

## 3.4 算子约束限制
1. 仅支持 FLOAT32，不支持复数、FP16/BF16 与隐式类型提升。
2. n>0 时 incx、incy 非零且非 INT_MIN，且 `(n-1)*abs(inc) ≤ INT32_MAX`。
3. 调用方须按完整物理 span 分配缓冲，负步长由内核从尾端起算，调用方不再额外偏移指针。
4. 不定义 x/y 互相重叠、c/s 与输出重叠的语义，调用方须使用独立缓冲。
5. 不要求 c、s 满足单位旋转约束；特殊值按公式传播。
6. 异步设备错误由调用方同步检查报告，返回 SUCCESS 不代表设备已完成。

# 四、特性交叉分析
| 交叉对象 | 影响分析 |
| --- | --- |
| 同族 `aclblasCsrot`（arch22） | 复用其 arch22 独立 Host/Kernel 与直接启动方式，但不沿用其 D2H 同步读取标量的做法 |
| 同族 `aclblasCaxpy`（arch22） | 参考工程结构与 tiling 头组织，不复制复数布局与偏移表 |
| arch35 Srot | 公共声明与状态枚举共用，行为差异（n<0、零步长）在 README 分架构说明，不给公共测试强套 arch22 返回码 |
| 精度标准 | 采用混合容差判据，x、y 分别判定，非有限元素单独分类 |
| 调用框架 | 仅 kernel 直调，不引入图算子、ACLNN 执行器或 TBE 信息库条目 |

# 五、可维可测分析

## 5.1 精度标准/性能标准
| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度容差 | `atol = rtol = 2^-13`，有限值满足 `abs(actual-golden) <= atol + rtol*abs(golden)` | 任务书精度要求 |
| 匹配比例 | 有限值元素匹配比例 ≥ 0.99，x、y 分别统计 | 任务书精度要求 |
| 最大绝对误差 | 首次实现采用 `max_abs_error ≤ 1e-2` 固定判据，不自动放宽到 32 ULP 分支 | 任务书精度要求 |
| 非有限元素 | NaN/NaN、同号 Inf/Inf、NaN 与任意 Inf 视为通过；异号 Inf 与有限/非有限混合判失败 | 任务书精度要求 |
| 性能门槛 | 连续路径 200 条用例，`NPU_Avg_us ≤ 1.25 × GPU_us`，即性能比 ≥ 0.8 | 任务书性能要求与 GPU 基线附件 |
| 计时口径 | msprof op 采集 task duration，预热 5 次不计入，每例有效样本 ≥10 取算术平均 | 任务书性能要求 |

## 5.2 测试方案
用例规模按任务书：精度 1000 条、性能 200 条。覆盖维度如下：

| 维度 | 覆盖内容 |
| --- | --- |
| 规模 | n={0,1,2,3,1024,16384,262144,1048576}，含 8/64 边界±1、tile 边界±1、分核边界±1 |
| 步长 | {1,2,7,-1,-3} 双向组合，单负、双负，n=1 配极大合法步长，合法上界与越界两侧 |
| 溢出 | n=1048577/incx=4096、n=65537/incy=65536、INT_MIN、精确 INT32_MAX 合法偏移 |
| 标量 | c/s 覆盖 {0.6,1,0,-0.5}，另含 0.8、相消、极小/大值、NaN、±Inf、±0 |
| 内存位置 | HH、HD、DH、DD 四种组合 |
| 负向 | 空 handle、负 n、x/y/c/s 为空、步长 0/INT_MIN、偏移溢出 |
| 原地与越界 | 两输出独立比对，间隔与首尾哨兵逐位不变 |

执行方式：CPU golden 独立调用 Netlib BLAS 3.10.0 的 `cblas_srot`，使用原始 FP32 输入副本与相同步长；负向用例直接判断返回码。构建命令示例：

```bash
bash build.sh --ops=srot --soc=ascend910b
bash build.sh --ops=srot --soc=ascend910b --run
```

## 5.3 兼容性分析
1. API/ABI：复用现有声明与状态枚举，不改变参数顺序、类型与 stream 接口。
2. 跨架构：仅新增 arch22 源文件，arch35 行为保留；README 分架构说明 n/步长语义差异。
3. 类型与形状：仅 FLOAT32 一维逻辑向量，无 tensor descriptor、infer shape 与广播。
4. 确定性：非零步长下元素间无依赖，固定运算序列，无归约与原子操作，重复执行结果一致。
5. 软件版本：目标 CANN 9.1.0，`DataCopyPad` 用法须由 A2/A3 编译确认。

## 5.4 风险与遗留项
| 风险 / 遗留项 | 说明与应对 |
| --- | --- |
| 与 arch35 语义差异 | n<0、零步长按任务书 arch22 契约处理，需评审确认后固化测试 |
| 跨步路径性能 | key1 逐元素 4B 搬运可能限制吞吐，性能矩阵以连续路径为准，非连续性能另行记录 |
| 合法极大 span | API 以 int32 元素偏移边界校验，实际缓冲可能超出设备容量，Host 边界测试验证判定，设备未运行项显式记录 |
| 标量与输出别名 | 任务未定义重叠语义，当前分核证明仅适用于独立存储，评审若要求支持需重新设计 |
| 上板验证 | 本文为设计阶段文档，UB 预算与性能门槛均为推导或引用基线，尚未上板实测 |

# 六、参考资料
1. `04_tasks/01_community-task-2026/tasklist/11月社区任务-aclblasSrot算子开发（A2A3）/xiaoyux1/docs/design.md`（所属任务目录：11月社区任务-aclblasSrot算子开发（A2A3），团队：xiaoyux1；仓库采用 MIT License）。
2. `04_tasks/01_community-task-2026/tasklist/11-aclblasSrot-A2A3/` 下同任务其他已合入设计文档（所属任务目录：11-aclblasSrot-A2A3；仓库采用 MIT License）。
