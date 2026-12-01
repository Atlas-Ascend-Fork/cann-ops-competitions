# aclblasCgemm3mStridedBatched 算子设计文档（昇腾 950PR，arch35）

> 依据《aclblasCgemm3mStridedBatched_Atlas950PR_task_doc.md》（2026-10-28 发布）编写，按官方设计模板组织。
> 交付目标仓：https://gitcode.com/cann/ops-blas （实现 `blas/gemm/arch35/`，与 cgemm3m 同族同目录分层）。

---

# 1. 需求背景（required）

## 1.1 需求来源

CANN 生态 10 月社区任务「aclblasCgemm3mStridedBatched算子开发（950）」。在昇腾 950PR（arch35）上
实现单精度复数跨步批量 3M 算法通用矩阵乘 `aclblasCgemm3mStridedBatched`（对标 cuBLAS legacy
`cublasCgemm3mStridedBatched`）：

```text
C_i = alpha · op(A_i) · op(B_i) + beta · C_i，i ∈ [0, batchCount)
A_i = A + i·strideA，B_i = B + i·strideB，C_i = C + i·strideC（连续基址 + int64 元素偏移）
stride = 0 表示该维度所有批次复用首矩阵（广播）；同一批次内 C 矩阵不得重叠（否则行为未定义）
3M：复数乘拆为三次实数乘的线性组合（Re = ac − bd、Im = ad +bc 由 A1·B1/A2·B2/A3·B3 组合得到）
op(A) m×k、op(B) k×n、C_i m×n，列主序；transa/transb ∈ {N, T, C}（复数 C 为共轭转置，≠ T）
```

| 材料 | 用途 |
| --- | --- |
| 任务书 `aclblasCgemm3mStridedBatched_Atlas950PR_task_doc.md` | 接口签名（§2.3）、参数/校验语义（§2.4–§2.5）、确定性要求（§2.1）、精度/性能门槛（§3）、交付件（§4–§5） |
| `test_cases/`（200 条基线、gen_csv.py、verify_*.py、README） | 官方用例、GPU 标杆、msprof op 采样口径 |
| ops-blas 仓 `blas/gemm/arch35/cgemm3m_*`（cgemm3m_host / cgemm3m_rounding_kernel / cgemm3m_strided_batched_*） | 单矩阵 3M 管线与跨步批量组织的同族参照 |

## 1.2 背景介绍

### ops-blas 现状分析

| 对象 | 现状 | 对本任务的意义 |
| --- | --- | --- |
| `include/cann_ops_blas.h` | `aclblasCgemm3mStridedBatched` 声明**已存在**（L834，参数序列与 cuBLAS 对标接口一致，维数/前导维 int、stride long long） | 按现有声明实现 arch35 版本，禁止 950PR 私有平行接口 |
| `blas/gemm/arch35/cgemm3m_host.cpp` + `cgemm3m_rounding_kernel.cpp` | 单矩阵 Cgemm3m 的 3M 路径选择与舍入处理 | 3M 分解公式、hi/lo 补偿平面与舍入处理参照 |
| `blas/gemm/arch35/cgemm3m_strided_batched_*`（上游） | 跨步批量 3M 的同族实现（host/kernel/tiling） | batch 维调度与 stride 寻址的直接参照（不得复制 SDK 不兼容代码） |
| `blas/gemm_strided_batched/arch35/`（本仓开发分支） | 跨步批量 GEMM 的 arch35 调度框架 | stride 闭式寻址与 batch slab 组织先例 |

### 功能缺口与本任务差异点

**arch35 Cgemm3mStridedBatched 缺失**。相对单矩阵 Cgemm3m 与实数 StridedBatched 的差异
即主要工作量：

1. **跨步批量 3M**：batch 维地址闭式计算（基址 + i×stride），每 batch 一次 3M 三实积
   （单 launch 内完成，不得三次独立 GEMM 拼接）；stride=0 广播复用首矩阵（A/B 侧
   只装载一次供全部 batch 复用；C 侧 strideC=0 行为未定义——同批次 C 重叠）；
2. **stride 符号语义**：任务书 §2.4 规定 stride 取 int64 可表示范围、**不因正负返回错误**
   （区别于实数 StridedBatched 的 stride ≥ 0 校验）——负 stride 按闭式地址计算；
3. **确定性要求（硬性）**：同输入两次执行逐位一致——batch 调度、tile 分配、K 归约顺序、
   hi/lo 补偿积序全部固定（无原子、无调度随机性）；
4. **复数 3M 语义**：OP_C 共轭转置（pack 阶段虚部符号翻转）；alpha/beta 复数 Host 标量
   交叉缩放；3M 与直接复数乘舍入过程不同，按阈值判定、不逐位比对 golden。

# 2. 需求分析（required）

## 2.1 需求描述

在 `blas/gemm/arch35/` 实现 `aclblasCgemm3mStridedBatched`：transa/transb 全组合（N/T/C）×
m/n/k 扫描（含 4096³ 大档）× batchCount（1 与多批）× lda/ldb/ldc（紧凑与 padding）×
strideA/B/C 组合（紧凑 / 带间隙 / 0 广播 / 负值）× alpha/beta 复数特殊值 ×
Inf/NaN 与负向用例（m/n/batchCount 为 0 的 quick return、负维度、低前导维、空指针、非法枚举）。

精度按生态开源精度标准 FLOAT32 分量档（COMPLEX64 实/虚分别判定：rtol = atol = 2⁻¹³，
matched_ratio ≥ 0.99，max_abs ≤ 1e-2 或 32·ULP；Inf/NaN 等效规则）；golden 由 Netlib
`cblas_cgemm` 逐 batch 生成（非 3M 直接复数乘，舍入差异按阈值判定）。性能 msprof op 模式
task duration，5 次 warmup + 10 次有效采样均值，逐 case ≤ GPU gpu_ms × **2.5**（≥ 0.4×）
且 L3 算子平均 ≥ 0.5×。

## 2.2 需求拆解

| # | 需求 | 来源 | 设计对应 |
| --- | --- | --- | --- |
| R01 | 逐 batch 3M 三实积单 launch（禁止三次 GEMM 拼接） | §2.1 | 3M Cube 管线 + batch 调度（§3.2.2） |
| R02 | stride 闭式寻址；stride=0 广播复用；负 stride 不报错 | §2.1/§2.4 | stride 寻址与广播装载（§3.2.2） |
| R03 | m/n/batchCount = 0 quick return；k=0 逐 batch β 缩放 | §2.5 | Host 快速分支（§3.2.1） |
| R04 | OP_C 共轭转置 ≠ OP_T；复数 α/β 交叉缩放 | §2.1/§2.5 | pack 符号翻转 + epilogue（§3.2.2） |
| R05 | 确定性：同输入两次执行逐位一致 | §2.1/§2.5 | 固定分配与归约序（§3.2.3） |
| R06 | 精度 FLOAT32 分量档 + golden cblas_cgemm | §3.2 | 测试工程（§4.2） |
| R07 | 性能逐 case ≥ 0.4×、平均 ≥ 0.5×（msprof op） | §3.3 | 性能反算与预算（§3.2.5） |

# 3. 详细设计（required）

## 3.1 算子分析

### 3.1.1 数学公式（3M 分解，非融合路径）

令 X = op(A_i) = Xr + i·Xi，Y = op(B_i) = Yr + i·Yi（OP_C 时虚部平面取负）：

```text
P0 = Xr·Yr，P1 = Xi·Yi，P2 = (Xr + Xi)(Yr + Yi)
Re(X·Y) = P0 − P1，Im(X·Y) = P2 − P0 − P1
C_i = alpha·(Re, Im) + beta·C_i_old   （复数 α/β 交叉缩放：Cr = αr·Pr − αi·Pi + βr·Cr − βi·Ci …）
```

三次实数矩阵乘在同一次 kernel launch 内完成（Cube 单发射三积，共享 band tile 划分）；
融合路径（P0=(Xr+Xi)Yr、P1=Xr(Yi−Yr)、P2=Xi(Yr+Yi)）可参照仓内 cgemm3m 等价公式，
按形状与片上容量选择，但须保证结果等于 X·Y。

### 3.1.2 支持数据类型

A/B/C = COMPLEX64（interleaved float32）；alpha/beta = `aclblasComplex*`（Host 指针）；
strideA/B/C = long long（int64，stride=0 广播）。m/n/k/ld/batchCount 为运行时入参。

## 3.2 算子实现

### 3.2.0 文件布局（对齐仓内族组织）

```text
blas/gemm/arch35/
├── cgemm3m_strided_batched_host.cpp           # 入口：校验链/标量/stride 守卫/batch tiling/发射
├── cgemm3m_strided_batched_kernel.cpp/.h      # AIC+AIV kernel（三阶段 3M 管线 + stride 寻址）
└── cgemm3m_strided_batched_tiling_data.h      # tiling 结构（batch slab + band tile + 平面参数）
test/gemm/cgemm3m_strided_batched/             # CSV 驱动 GTest
include/cann_ops_blas.h                        # 声明已存在（L834），无需修改
```

### 3.2.1 Host 侧设计

1. **校验链**：handle 判空（`HANDLE_IS_NULLPTR`）→ transa/transb 非法
   （`INVALID_ENUM`）→ m/n/k/batchCount < 0（`INVALID_VALUE`）→ lda/ldb/ldc 约束
   （`INVALID_VALUE`）→ alpha/beta 判空（`INVALID_VALUE`）→ A/B/C 基址判空
   （`INVALID_VALUE`）；**stride 不做符号校验**（任务书 §2.4：int64 可表示范围、
   不因正负返回错误）；
2. **int64 地址守卫**：末 batch 基址 = base + (batchCount−1)×stride（有符号乘加）+
   跨度以 int64 计算，超设备可寻址范围拒绝（`INVALID_VALUE`）；
3. **快速分支**：m/n/batchCount = 0 → SUCCESS（不写 C）；k=0 → 逐 batch
   `C_i = beta·C_i`（β=0 置零、β=1 不变）；alpha=(0,0) 同 k=0 路径；
4. **tiling 组装**：batch slab（每核整数 batch）× 单 batch band tile（bm ∈ {64,128}
   成本模型二选）× stride 闭式参数 + 广播标志（strideA/B=0 时对应矩阵只 pack 一次）；
   经 kernel 直调发射（handle 绑定 stream）。

### 3.2.2 Kernel 侧设计（三阶段 3M 管线 + stride 寻址，本任务技术主体）

沿用仓内 cgemm3m 三阶段组织并加 batch 维（AIC+AIV 协同）：

- **Phase 0 AIV pack**：每 batch（或 stride=0 广播时仅一次）把 interleaved complex64
  拆为 FP16 hi/lo 补偿平面（Xr、Xi、Xr+Xi 三平面各 hi/lo；OP_C 虚部平面符号翻转）
  + 值域检查（超 FP16 表示域置 range flag）+ 按 band 分核；
- **Phase 1 AIC cube**：3M 三积 band tile（单 launch）：T0=Xr·Xr^T 型三实积
  hi/lo 双积补偿（xh·yh + xl·yh + xh·yl）保 FP32 级精度、取 FP16 Mmad 2× 吞吐；
  batch 维由 grid 外层循环/slab 承载，三积共享 band tile 划分；
- **Phase 2 AIV combine**：`Pr=P0−P1、Pi=P2−P0−P1` 合成 + 复数 α/β 交叉缩放 +
  Interleave 写回 C_i 逻辑 m×n（padding 不写）；β=(0,0) 不读 C 旧值；
  读 range flag，超限整核切换 SIMT 直接复数乘参考兜底（Inf/NaN 语义与 golden 一致）；
- **小形状路径**：m/n ≤ 16 走 AIV 单发射（平面化复数 FMA，单遍完成 3M 公式）；
  batch=1 退化为单矩阵 Cgemm3m；
- **stride 寻址**：batch i 地址闭式计算（基址 + i×stride，有符号 int64）；非对齐
  首地址按 32B 对齐段切分 + 首尾标量段；
- **管线纪律**（950PR 事件口径）：MTE2→V ping-pong 双缓冲、Set/Wait 相邻配对。

### 3.2.3 确定性设计（R05）

- batch slab / band tile / 工作项分配为固定规则（仅依赖 m/n/k/batchCount/stride 与核数）；
- 归约顺序固定：Cube hi/lo 固定积序、combine 固定树序、参考路径 SIMT 固定序；
- 无原子、无锁、无调度随机性 → 同输入同 stream 串行两次执行逐位一致（超出任务书
  "不要求"口径的一般算子，本任务硬性要求）。

### 3.2.4 关键技术点与风险

| 风险 | 缓解 |
| --- | --- |
| stride=0 广播 + 多 batch 的 pack 复用与 C 不重叠约束 | 广播标志下单次 pack 全 batch 复用；C 重叠为调用方未定义行为（文档明示） |
| 负 stride 地址计算与守卫 | 有符号 int64 闭式 + 越界拒绝；负 stride 专项用例 |
| 确定性（逐位复现） | 固定分配 + 固定归约序 + 无原子；复跑位比对专项 |
| 3M 舍入与 golden（cblas_cgemm 非 3M）差异 | 按 FLOAT32 分量阈值判定；hi/lo 补偿保 FP32 级；超值域走直接复数乘兜底 |
| 4096³×batch 大档 Cube 效率（§3.2.5） | 三积共享 band tile；batch slab 均衡 |

### 3.2.5 性能设计反算（R07）

判据 = GPU gpu_ms × 2.5（单 case ≥ 0.4×）且 L3 平均 ≥ 0.5×。官方 gpu_baseline.csv 锚点：

| case | transa/transb | m×n×k | GPU gpu_ms | 单 case 上限(ms) |
| --- | --- | --- | --- | --- |
| cgemm3mStridedBatched-base-003 | C/N | 4096³ | 21.404 | 53.51 |

4096³ 单 batch：H100 cuBLAS Cgemm3mStridedBatched 21.4ms；950PR 三阶段 3M 管线
（同族 Csyrk3mEx/Cgemm3m 4096 档实测口径）预算 ~20~30ms 对 53.5ms 上限留余量；
多 batch 小矩阵档以 batch slab + 单发射压固定开销（≤ 30us 目标）。采集口径：msprof op
自带 5 warmup + 10 采样均值；spike 以 4096³ 单批 + 多批小矩阵双锚点校准后回填自测报告。

### 3.2.6 workspace 布局（512B 对齐，64 位溢出检查）

```text
[每 batch（广播时去重）pack 平面：Xr/Xi/Xr+Xi、Yr/Yi/Yr+Yi 各 hi/lo → 12 半平面 ×2B]
[三积 P0/P1/P2 全平面 FP32 ×4B ×batch]
[range flag 64B ×batch（随机 epoch 防陈旧误判）]
总量 > 2GiB → ACLBLAS_STATUS_ALLOC_FAILED
```

## 3.3 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| 昇腾 950PR（arch35） | √ |

## 3.4 算子约束限制

m/n/k/batchCount ≥ 0；前导维约束（§2.4）；stride int64 不校验符号、stride=0 广播复用；
同批次 C 矩阵不得重叠（否则未定义）；A/B/C 列主序带填充访问；C 原地覆写；alpha/beta
复数 Host 指针；异步执行依赖 handle 绑定 stream；确定性计算硬性要求。

# 4. 可维可测分析

## 4.1 精度/性能标准

- 精度：FLOAT32 分量档（rtol = atol = 2⁻¹³，ratio ≥ 0.99，max_abs ≤ 1e-2 或 32·ULP），
  实/虚分别判定；Inf/NaN 等效规则；golden = Netlib `cblas_cgemm` 逐 batch（非 3M，
  舍入差异按阈值判定、不逐位比对）；
- 性能：msprof op task duration，5 warmup + 10 有效样本均值，逐 case ≤ 2.5×GPU
  （≥ 0.4×）且平均 ≥ 0.5×；GTest `[PERF] avg_us` 仅作交叉验证；
- 确定性：同输入两次执行逐位一致（复跑位比对）。

## 4.2 测试方案

1. **用例**：官方 200 条全量接入（transa/transb 全组合、m/n/k 扫描含 4096³、
   batchCount 1 与多批、lda/ldb/ldc 紧凑与 padding、strideA/B/C 紧凑/带间隙/0 广播/
   负值、alpha/beta 复数特殊值（含 (0,0)/(1,0)/(0,1)）、复数输入四类、Inf/NaN、
   负向用例（m/n/batchCount=0 quick return、负维度、低前导维、空指针、非法枚举））；
2. **工程**：`test/gemm/cgemm3m_strided_batched/` CSV 驱动 GTest；编译入口
   `bash build.sh --ops=cgemm3m_strided_batched --soc=ascend950`；
3. **精度回归**：200 条全量（实/虚分别统计）+ 确定性复跑位比对；
4. **性能回归**：PERF 用例逐条 msprof op 采集，输出 vs 标杆余量表 + 平均倍率；
5. **README**：复现步骤（构建、gtest filter、msprof、golden 构建说明）。

## 4.3 兼容性分析

- 声明已存在（L834）与其他产品线共用，禁止私有平行 API；
- arch35 与单矩阵 cgemm3m / 实数 strided batched 实现同目录共存互不影响（只读参照）；
- 不引入仓外依赖（golden Netlib CBLAS 随测试工程提供）。

# 5. 参考链接

1. 任务书：aclblasCgemm3mStridedBatched_Atlas950PR_task_doc.md（2026-10-28）
2. cuBLAS cublasCgemm3mStridedBatched：https://docs.nvidia.com/cuda/cublas/index.html
3. Netlib cgemm：https://www.netlib.org/blas/cgemm.f
4. 生态算子开源精度标准：https://gitcode.com/cann/opbase/blob/28a1ce52ae856353589841226a0002af73314a6b/docs/zh/ops_precision_standard/mixed_tolerance_standard.md
5. ops-blas 仓：https://gitcode.com/cann/ops-blas
