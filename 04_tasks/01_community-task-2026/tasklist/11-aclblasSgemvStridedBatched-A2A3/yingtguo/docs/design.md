# aclblasSgemvStridedBatched 算子设计文档

| 项目 | 内容 |
| --- | --- |
| 算子名 / 接口名 | aclblasSgemvStridedBatched（含 S/HSH/HSS/TST/TSS 五变体） |
| 所属社区任务 | 11-aclblasSgemvStridedBatched-A2A3 |
| 适配硬件 | Atlas A2 系列、Atlas A3 系列（arch22） |
| 工程模式 | ops-blas 仓，实现落位 `blas/gemv_strided_batched/arch22/`，测试落位 `test/gemv_strided_batched/arch22/` |
| 开发者 / 团队 | yingtguo |
| 文档状态 | 待评审 |

> 说明：本设计文档在 AI 辅助下编写，任务事实取自同一任务下已合入的设计文档（见“六、参考资料”）。本文为设计阶段文档，尚未上板实测，不含作者实测数据。

# 一、需求背景

## 1.1 需求来源

本任务来自 CANN 生态 2026 年 11 月社区任务「gemvStridedBatched 类 5 个算子开发（A2/A3）」，交付目标仓为 ops-blas。需在 arch22（Atlas A2/A3）上补齐跨步批量矩阵-向量乘的五个实数变体：S、HSH、HSS、TST、TSS，分别对标 cuBLAS 的 cublasSgemvStridedBatched、cublasHSHgemvStridedBatched、cublasHSSgemvStridedBatched、cublasTSTgemvStridedBatched、cublasTSSgemvStridedBatched。交付物包括 arch22 目录下的 Host/Kernel 实现、测试工程与用例接入、README 复现说明。

## 1.2 背景介绍

### 1.2.1 算子功能与算子分析

对每个 batch i = 0..batchCount−1，独立完成一次 GEMV：

```text
y + i·stridey = alpha · op(A + i·strideA) · (x + i·stridex) + beta · (y + i·stridey)
trans = N：op(A_i) 为 m×n，x_i 长 n，y_i 长 m
trans = T/C：op(A_i) 为 A_iᵀ（n×m），x_i 长 m，y_i 长 n（实数下 C 与 T 等价）
```

A 恒按列主序 lda×n 存储（lda ≥ max(1,m)，与 trans 无关）；strideA/stridex/stridey 为 int64_t 元素偏移，batch 间无数据依赖。alpha/beta 为 FLOAT32 Host 标量，计算统一在 FP32 完成，再按 y 的 dtype 收窄。

访存量估计：单 batch 读 A 约 m·n·sizeof(dtype_A)、读 x 约 n·sizeof(dtype_x)、读写 y 约 2·m·sizeof(dtype_y)，计算量约 2·m·n 次乘加，属典型访存受限的 BLAS-2 负载，因此设计重心在带宽利用与批量调度而非算力。

### 1.2.2 标杆算子支持的数据类型和数据格式

| 变体 | A | x | y | alpha/beta | 对标接口 |
| --- | --- | --- | --- | --- | --- |
| S | FP32 | FP32 | FP32 | FLOAT32 | cublasSgemvStridedBatched |
| HSH | FP16 | FP16 | FP16 | FLOAT32 | cublasHSHgemvStridedBatched |
| HSS | FP16 | FP16 | FP32 | FLOAT32 | cublasHSSgemvStridedBatched |
| TST | BF16 | BF16 | BF16 | FLOAT32 | cublasTSTgemvStridedBatched |
| TSS | BF16 | BF16 | FP32 | FLOAT32 | cublasTSSgemvStridedBatched |

FP16/BF16 在头文件中以 `uint16_t` 承载位模式，计算前转换为 FP32。

### 1.2.3 标杆算子实现描述

以 cuBLAS 为标杆，其 strided batched GEMV 的处理可归纳为：

1. 校验 handle、trans、m/n、lda、incx/incy、stride 与 batchCount，非法返回错误码；
2. 由基址与 i×stride 计算第 i 个 batch 的 A/x/y 指针，不依赖设备指针数组；
3. 每 batch 内按 trans 选择行点积或列点积路径，alpha/beta 在累加后折叠；
4. 输出按 y 的 dtype 收窄写回，batch 间并行调度。

### 1.2.4 标杆算子实现流程图

```text
调用 aclblas*StridedBatched
        |
        v
  参数校验（handle/trans/m/n/lda/inc/stride/batch）
        |
        +-- 非法 --> 返回错误码
        |
        v
  quick return 判定（batch=0 或 m=0 或 n=0）--> 直接 SUCCESS
        |
        v
  按 batch 划分工作，i 从 0 到 batchCount-1
        |
        v
  base + i*stride 定位 A_i / x_i / y_i
        |
        v
  trans=N ? 行点积 : 列点积
        |
        v
  y_i = alpha*acc + beta*y_i，按 y dtype 收窄写回
        |
        v
  全部 batch 完成 --> 返回 SUCCESS
```

### 1.2.5 现状分析

ops-blas 仓中 `include/cann_ops_blas.h` 已存在五个变体的声明（约 L311-337），无需新增接口；`blas/gemv_strided_batched/` 目前只有 arch35 版本，arch22 目录整体缺失，是本任务的主要新增内容。同族的 `blas/gemv_batched/arch22/` 与 `blas/gemv/arch22/` 可作为寻址方式与 N/T 双路径的参照。测试侧已有 arch35 通用测试工程，需扩展注册 arch22 目标。

# 二、需求分析

## 2.1 需求描述

在 arch22 上实现五个变体入口，覆盖 trans ∈ {N, T, C}、m/n 覆盖 0/1/…/4095/4096、batchCount 覆盖 0/1/2/3/8/16/64/256（性能子集 1/8/64）、lda 紧凑与 +1/+8/+64 padding、incx/incy 取 ±1/±2/±3 及大步长抽样、stride 紧凑与带间隙、alpha/beta 特殊值以及 Inf/NaN 与负向用例。精度按生态开源精度标准分档验收，性能逐 case 不超过 H100 基线的 1.25 倍。

## 2.2 需求拆解

| 编号 | 需求 | 设计对应章节 |
| --- | --- | --- |
| R01 | 五变体共享计算核，按 load/compute/store 三点分派 dtype | 3.2.2.1 |
| R02 | stride 寻址：基址 + i×stride 闭式计算，int64 元素偏移 | 3.2.2.1 |
| R03 | 参数校验链与返回码严格对齐任务书顺序 | 3.2.1.1 |
| R04 | batchCount=0/m=0/n=0 快速返回；α=0 只做 y=β·y；β=0 不读 y | 3.2.1.3 |
| R05 | A 恒为 lda×n，N 走行点积、T 走列点积双路径 | 3.2.2.1 |
| R06 | 负步长按反向映射语义处理 | 3.2.2.1 |
| R07 | 精度按输出 dtype 三档，golden 逐 batch 用 Netlib cblas_sgemv | 5.1 |
| R08 | 性能逐 case ≤ 1.25×H100（msprof op 口径） | 5.1 |

## 2.3 外部组件依赖

| 组件 | 用途 | 说明 |
| --- | --- | --- |
| CANN 运行时与 Ascend C | kernel 编译与执行 | 仓内既有依赖 |
| Netlib CBLAS（cblas_sgemv） | golden 计算 | 随测试工程提供，无仓外新增依赖 |
| GTest | 测试框架 | 仓内测试工程已使用 |
| msprof op | 性能采集 | 取 task duration 作为判据 |

## 2.4 内部适配模块

| 模块 | 改动类型 | 说明 |
| --- | --- | --- |
| `include/cann_ops_blas.h` | 不改 | 五变体声明已存在，禁止新增平行接口 |
| `blas/gemv_strided_batched/arch22/` | 新建 | Host 入口、tiling、kernel 实现 |
| `test/gemv_strided_batched/arch22/` | 新建 | 测试用例、基线 csv、README |
| `test/gemv_strided_batched/CMakeLists.txt` | 修改 | 注册 arch22 目标 |
| `blas/gemv_strided_batched/README.md` | 修改 | 补充 A2/A3 支持说明 |

## 2.5 需求模块设计

### 2.5.1 Ascend C 算子原型（接口定义）

```cpp
aclblasStatus_t aclblasSgemvStridedBatched(
    aclblasHandle_t handle, aclblasOperation_t trans,
    int m, int n, const float* alpha,
    const float* A, int lda, long long int strideA,
    const float* x, int incx, long long int stridex,
    float beta, float* y, int incy, long long int stridey,
    int batchCount);
```

| 参数 | 方向 | 含义 |
| --- | --- | --- |
| handle | 入 | 绑定的 stream 句柄 |
| trans | 入 | N / T / C，实数下 T 与 C 等价 |
| m, n | 入 | 矩阵行数、列数，均 ≥ 0 |
| alpha | 入 | Host FLOAT32 标量指针 |
| A | 入 | 矩阵基址，列主序 lda×n |
| lda | 入 | 前导维，≥ max(1, m) |
| strideA | 入 | batch 间 A 的元素偏移，int64 |
| x | 入 | 向量基址 |
| incx | 入 | x 步长，非零 |
| stridex | 入 | batch 间 x 的元素偏移，int64 |
| beta | 入 | Host FLOAT32 标量 |
| y | 入出 | 结果基址，原地覆写 |
| incy | 入 | y 步长，非零 |
| stridey | 入 | batch 间 y 的元素偏移，int64 |
| batchCount | 入 | batch 数，≥ 0 |
| 返回值 | 出 | aclblasStatus_t，SUCCESS / INVALID_VALUE / INVALID_ENUM / HANDLE_IS_NULLPTR |

其余四个变体签名一致，仅 A/x/y 的指针类型按 1.2.2 的 dtype 变化。

### 2.5.2 与标杆算子相比的约束与差异

1. stride 必须为正且相邻 batch 区域不重叠，最小间距要求 strideA ≥ lda·n，不满足返回 INVALID_VALUE；
2. alpha/beta 固定为 Host FLOAT32 标量，不提供设备标量指针形式；
3. 计算统一在 FP32 完成，仅输出按 y 的 dtype 单点收窄，中间不引入低精度累加；
4. 浮点累加顺序不保证逐位一致，按 5.1 的容差判定；
5. 异步执行语义依赖 handle 绑定的 stream，不额外提供同步接口。

# 三、需求详细设计

## 3.1 调用方式

Host 侧通过 handle 绑定的 stream 异步下发，调用方负责保证 A/x/y 位于 Device 内存且各 batch 区域互不重叠。

```cpp
aclblasHandle_t handle;
aclblasCreate(&handle);
float alpha = 1.0f, beta = 0.0f;
long long strideA = (long long)lda * n;
long long stridex = n, stridey = m;
aclblasSgemvStridedBatched(handle, ACLBLAS_OP_N, m, n, &alpha,
                           dA, lda, strideA, dx, incx, stridex,
                           beta, dy, incy, stridey, batchCount);
aclblasDestroy(handle);
```

## 3.2 需求总体设计

### 3.2.1 Host 侧设计（Tiling）

Host 侧按固定顺序完成校验，随后做变体与路径分派并生成 tiling 参数，最后经 kernel 直调发射。校验顺序为：handle 判空 → trans 合法性 → m/n 非负 → lda ≥ max(1,m) → incx/incy 非零 → stride 为正 → 相邻 batch 区域重叠检测 → batchCount 非负 → alpha/beta 指针判空 → quick return 判定 → A/x/y 基址判空。stride 溢出防护以 int64 计算末 batch 地址 base + (batchCount−1)×stride + 跨度，超出可寻址范围返回 INVALID_VALUE。

#### 3.2.1.1 分核策略

设可用 AIV 核数为 K（不超过 40），batch 数为 B，则每核认领的 batch 数：

```text
perCore = ceil(B / K)
coreId 的 batch 区间 = [coreId·perCore, min((coreId+1)·perCore, B))
```

边界处理：若 B < K，则前 B 个核各认领 1 个 batch，其余核直接退出；若 B = 0 已在 Host 侧 quick return，不下发 kernel。单 batch 内若 m 或 n 超过单核可承载的块数上限，则在核内按行/列块串行推进，不跨核拆分单个 batch，以避免归约跨核同步。

#### 3.2.1.2 数据分块和内存优化策略

UB 预算按 x 驻留 + A 双缓冲 + y 暂存 + 对齐头开销分配：

```text
ubX   = align32(n · sizeof(dtypeX))            // x 常驻，n ≤ 4096 时 FP32 为 16KB
ubY   = align32(tileM · sizeof(dtypeY))        // y 段暂存
ubA   = UB_BUDGET − ubX − ubY − RESERVE        // 余量给 A 的 ping-pong
tileM = max(1, floor(ubA / (2 · n · sizeof(dtypeA))))
tileM = min(tileM, m)
```

其中 RESERVE 为对齐段切分与事件同步的固定开销。A 按 tileM 行（N 路径）或列（T 路径）分块流读，双缓冲掩盖 MTE2 延迟；不设 GM workspace，避免额外搬运。当 stride 导致地址非 32B 对齐时，块内按对齐段切分，首尾非对齐部分退化为标量处理。

#### 3.2.1.3 tilingKey 规划策略

| 条件 | tilingKey | kernel 分支 |
| --- | --- | --- |
| trans=N，α≠0，β≠0 | 0x01 | 行点积 + α/β 折叠 |
| trans=N，α≠0，β=0 | 0x02 | 行点积，不读 y 旧值 |
| trans=N，α=0 | 0x03 | 跳过 A/x，仅 y=β·y |
| trans=T/C，α≠0，β≠0 | 0x11 | 列点积 + α/β 折叠 |
| trans=T/C，α≠0，β=0 | 0x12 | 列点积，不读 y 旧值 |
| trans=T/C，α=0 | 0x13 | 跳过 A/x，仅 y=β·y |
| incx<0 或 incy<0 | 高位或 0x100 | 启用反向映射标量路径 |

dtype 组合由模板参数承载，不占用 tilingKey 位；tilingKey 只编码路径与短路标志，便于分支裁剪。

### 3.2.2 Kernel 侧设计

#### 3.2.2.1 Kernel 侧实现描述

1. 解析 tiling 参数，取本核 batch 区间，循环处理每个 batch；
2. 由 base + i×strideA/stridex/stridey 闭式计算 A_i/x_i/y_i 地址，不做设备指针数组读取；
3. 装载阶段：S 变体直接搬入 FP32 平面；HSH/HSS 将 FP16 位模式转 FP32；TST/TSS 将 BF16 位模式转 FP32；
4. 计算阶段：N 路径将 x_i 常驻 UB，A_i 按行块流读后做向量乘与树归约，跨块累加器折叠；T 路径按列块流读 A_i，x_i 广播后逐列归约；
5. 折叠阶段：acc = α·acc + β·y_old（β=0 时不读旧值，α=0 时整段跳过 A/x）；
6. 写回阶段：按 y 的 dtype 做 IEEE round-to-nearest 收窄，Inf/NaN 按目标 dtype 语义传播；负步长时按逻辑下标 i 映射到物理位置 (len−1−i)×|inc| 写回。

#### 3.2.2.2 Ascend C 实现流程图

```text
Kernel 入口
   |
   v
读取 tiling，计算本核 batch 区间
   |
   v
for i in [start, end):
   |
   +--> 闭式计算 A_i / x_i / y_i 地址
   |
   +--> tilingKey 判定
   |      |
   |      +-- α=0 --> 仅 y = β·y --> 收窄写回 --> 下一个 batch
   |      |
   |      +-- 否则 --> 装载 x_i 到 UB（dtype 转 FP32）
   |                   |
   |                   v
   |              按 N/T 路径分块流读 A_i（ping-pong）
   |                   |
   |                   v
   |              向量乘 + 树归约 + 跨块折叠
   |                   |
   |                   v
   |              acc = α·acc + β·y_old
   |                   |
   |                   v
   |              按 y dtype 收窄写回
   |
   v
全部 batch 完成，退出
```

#### 3.2.2.3 与标杆算子流程图的差异点和原因

1. 标杆以设备指针数组或内部展开方式定位 batch，本设计改为闭式 stride 寻址，原因是接口只给基址与 int64 偏移，闭式计算可省去指针数组读取与一次额外搬运；
2. 标杆在库内部完成全部参数校验，本设计把校验前移到 Host 并固定顺序，原因是需要与任务书规定的返回码逐条对齐，便于负向用例判定；
3. 标杆对 α=0 的处理未在文档层面约定，本设计显式短路为 y=β·y，原因是可跳过 A/x 的全部访存，在小 batch 场景收益明显；
4. 标杆的收窄点不对外暴露，本设计把 dtype 转换集中在装载与写回两点、计算恒为 FP32，原因是五个变体可共享同一计算核，只需替换模板参数；
5. 标杆的并行划分对调用方不可见，本设计采用按 batch 的 round-robin 分核且不跨核拆分单 batch，原因是避免归约跨核同步带来的额外开销。

## 3.3 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Atlas A2 系列产品（性能测试设备 Atlas 800T A2 / 910B3） | √ |
| Atlas A3 系列产品 | √ |

自验证覆盖一种款型即可，精度建议 910B3 或 A3，性能建议 910B3。

## 3.4 算子约束限制

- strideA/stridex/stridey 必须为正，且相邻 batch 区域不重叠，strideA ≥ lda·n 由调用方保证；
- A 恒按 lda×n 访问，lda ≥ max(1,m)，与 trans 无关，不使用自动连续化或 ViewCopy；
- y 为原地覆写，各 batch 的 y 区域互不重叠；
- alpha/beta 恒为 Host FLOAT32 标量；
- x/y 支持非零跨步含负步长，负步长走反向映射的标量门控路径；
- 异步执行依赖 handle 绑定的 stream；
- 浮点累加顺序不保证逐位一致，按 5.1 容差判定。

# 四、特性交叉分析

| 交叉对象 | 影响 | 处理 |
| --- | --- | --- |
| 同族 gemv / gemv_batched（arch22） | 共用 N/T 双路径与 tiling 框架风格 | 复用结构，但寻址改为闭式 stride，不引入指针数组 |
| arch35 版 gemv_strided_batched | 变体分派与缩放逻辑可参照 | 只读参照，不复制 SDK 不兼容代码，两目录并存互不影响 |
| 头文件声明 | 五变体声明已存在 | 不修改头文件，避免影响其他产品线 |
| 精度标准 | 按输出 dtype 分三档 | 见 5.1，golden 逐 batch 计算后收窄 |
| 调用框架 | 依赖 handle 绑定 stream | 不新增同步语义，保持与其他 BLAS 接口一致 |

# 五、可维可测分析

## 5.1 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| S/HSS/TSS 精度 | 输出按 FLOAT32 档，rtol = atol = 2⁻¹³，ratio ≥ 0.99，max_abs ≤ 1e-2 或 32 ULP | 生态算子开源精度标准 |
| HSH 精度 | 输出按 FLOAT16 档，2⁻¹⁰，1e-1 或 32 ULP | 生态算子开源精度标准 |
| TST 精度 | 输出按 BFLOAT16 档，2⁻⁷，1e-1 或 32 ULP | 生态算子开源精度标准 |
| golden | Netlib cblas_sgemv 逐 batch 计算后按 y dtype 收窄 | 任务书精度条款 |
| 性能 | msprof op task duration，5 次 warmup + ≥10 次有效采样均值，逐 case ≤ 1.25×H100 | 任务书性能条款与 gpu_baseline.csv |

## 5.2 测试方案

1. 用例规模：五个变体各 1000 条精度用例与 200 条性能用例，全量接入；
2. 覆盖维度：trans N/T/C、m/n 全档、batchCount 全档（性能子集 1/8/64）、lda 紧凑与 padding、incx/incy 正负与小/大步长、stride 紧凑与带间隙、alpha/beta 特殊值、FP16/BF16 的 Inf/NaN；
3. 负向用例：空 handle、非法枚举、负阶数、零步长、stride ≤ 0、相邻 batch 重叠、负 batchCount、空标量指针、空基址、α=0 叠加 x=NaN、β=0 叠加 y=NaN；
4. 执行方式：复用并扩展 `test/gemv_strided_batched/` 通用工程，在 CMakeLists 注册 arch22 目标，编译入口形如 `bash build.sh --ops=sgemv_strided_batched --soc=ascend910b3`（A3 对应替换 soc）；
5. 精度回归：逐 batch 逐元素比对，按输出 dtype 分档统计 ratio 与 max_abs；
6. 性能回归：逐条采集 task duration，输出与判据的余量表；
7. README 给出构建、gtest filter、msprof 采集与 golden 生成的复现步骤。

## 5.3 兼容性分析

五变体声明已存在于公共头文件，本任务不修改声明，保证与其他产品线共用同一接口；arch22 目录为新建，与 arch35 版并存且互不引用实现代码；测试工程在既有通用工程上扩展注册，不影响 arch35 目标；不引入仓外依赖，golden 所需的 Netlib CBLAS 随测试工程提供。

## 5.4 风险与遗留项

| 风险 | 影响 | 缓解措施 |
| --- | --- | --- |
| 任意 stride 导致地址非 32B 对齐 | 装载效率下降 | 对齐段切分 + 首尾标量段，紧凑 stride 为主档天然对齐 |
| int64 stride 组合溢出 | 地址越界 | Host 侧以 int64 闭式校验末 batch 地址，超界拒绝 |
| stride 带间隙浪费带宽 | 大档性能余量收窄 | 按实际流读量核算预算，性能子集以紧凑 stride 为主 |
| FP16/BF16 收窄误差 | HSH/TST 档精度临界 | FP32 统一计算 + 单点收窄，专项次正规与 Inf/NaN 用例对拍 |
| 负步长与大步长性能退化 | 个别用例超线 | 走门控标量路径，性能子集以单位步长为主 |

# 六、参考资料

1. `04_tasks/01_community-task-2026/tasklist/11-aclblasSgemvStridedBatched-A2A3/zhanghua145/docs/design.md`，所属任务目录 11-aclblasSgemvStridedBatched-A2A3，团队 zhanghua145，仓库采用 MIT License。
2. 任务目录别名 `11-aclblasSgemvStridedBatched类5-A2A3` 与 `404250b6e18c4c3b853c73526ed0570f-aclblasSgemvStridedBatched-A2A3` 指向同一任务，事实以多数说法为准；各参考文档在性能基线锚点数值上存在表述差异，本文只引用其量级结论，不引用具体实测数字。
3. Netlib BLAS 的 sgemv.f 参考实现与 cblas_sgemv 接口说明，用于 golden 计算口径。
4. 生态算子开源精度标准文档（mixed_tolerance_standard），用于 5.1 的分档容差。
