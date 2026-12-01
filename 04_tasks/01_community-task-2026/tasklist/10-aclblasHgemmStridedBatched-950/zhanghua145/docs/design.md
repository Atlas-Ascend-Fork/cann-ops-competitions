# aclblasHgemmStridedBatched 算子设计文档（昇腾 950PR，arch35）

> 依据《aclblasHgemmStridedBatched_Atlas950PR_task_doc.md》（2026-10-28 发布）编写，按官方设计模板组织。
> 交付目标仓：https://gitcode.com/cann/ops-blas （实现 `blas/gemm/arch35/`，与 950PR 同族实现同目录分层）。

---

# 1. 需求背景（required）

## 1.1 需求来源

CANN 生态 10 月社区任务「aclblasHgemmStridedBatched算子开发（950）」。在昇腾 950PR（arch35）上
实现半精度实数跨步批量通用矩阵乘 `aclblasHgemmStridedBatched`（对标 cuBLAS
`cublasHgemmStridedBatched`）：

```text
C_i = alpha · op(A_i) · op(B_i) + beta · C_i，i ∈ [0, batchCount)
A_i = A + i·strideA，B_i = B + i·strideB，C_i = C + i·strideC（单一缓冲 + 固定步长，元素偏移 long long）
A_i/B_i/C_i 为 FLOAT16（aclblasHalf），alpha/beta 为 aclblasHalf（Host 指针）；
op(A) m×k、op(B) k×n、C_i m×n，列主序；实数 OP_C ≡ OP_T
```

| 材料 | 用途 |
| --- | --- |
| 任务书 `aclblasHgemmStridedBatched_Atlas950PR_task_doc.md` | 接口签名（§2.3）、参数/校验语义（§2.4–§2.5）、精度/性能门槛（§3.2–§3.3）、交付件（§4–§5） |
| `test_cases/`（hgemmSB 200 条基线、gen_csv.py、verify_*.py、README） | 官方用例、GPU 标杆（NVIDIA 驱动 550.54 / CUDA 12.4）、msprof op 采样口径 |
| ops-blas 仓 `blas/gemm/arch35/` 与 `blas/gemm_strided_batched/arch35/` | 950PR 同族分层组织与跨步批量调度先例 |

## 1.2 背景介绍

### ops-blas 现状分析

| 对象 | 现状 | 对本任务的意义 |
| --- | --- | --- |
| `include/cann_ops_blas.h` | `aclblasHgemmStridedBatched` 声明**已存在**（L829；任务书发布时标注"需新增"，窗口期内已合入） | 按现有声明实现 arch35 版本（签名与任务书 §2.3 一致），禁止 950PR 私有平行接口 |
| `blas/gemm/arch35/` | 950PR 同族实现所在目录（hgemmStridedBatched_host/kernel 等参考） | 本任务实现落点（任务书 §5：与 950PR 同族同目录分层） |
| `blas/gemm_strided_batched/arch35/`（本仓开发分支） | 跨步批量 GEMM 的 arch35 组织（5 变体 host/kernel/tiling） | stride 寻址与 batch 调度框架的参照 |
| `test/` 同族目录 | 通用测试组织存在 | 扩展 CSV 驱动 GTest 目标 |

### 功能缺口与本任务差异点

**arch35 HgemmStridedBatched 缺失**。相对同族 SgemmStridedBatched 的差异即主要工作量：

1. **全 FP16 链路**：A/B/C 为 `aclblasHalf`，alpha/beta 亦为 `aclblasHalf`（与 S 版 float
   标量不同）——位模式转 float 参与 epilogue，FP32 累加后 IEEE 就近舍入收窄 FP16 写回；
2. **固定步长批量**：strideA/B/C 为 `long long` 元素偏移（≥ 0），batch 维地址闭式计算
   （无 Device 指针数组读取）；int64 地址溢出防护（末 batch 基址 + 跨度校验）；
3. **no-op 与缩放**：m/n/batchCount = 0 → SUCCESS 且不访问 A/B/C；k=0 → 逐 batch
   `C_i = beta·C_i`；alpha=0 时按 beta 缩放（cuBLAS/Netlib quick return 口径）；
4. **950PR 性能门槛**：单 case ≥ 0.4×（≤ 2.5×GPU）且 L3 算子平均 ≥ 0.5×。

# 2. 需求分析（required）

## 2.1 需求描述

在 `blas/gemm/arch35/` 实现 `aclblasHgemmStridedBatched`：transa/transb 全组合（N/T/C）×
m/n/k 扫描（含 8192³ 大档）× batchCount（1 与多批）× lda/ldb/ldc（紧凑与 padding）×
strideA/B/C 组合 × alpha/beta 特殊值（0、±1、大值，FP16 可表示）× Inf/NaN 与负向用例
（m/n/batchCount 为 0 的 no-op 断言、负维度、负 stride、低前导维、空指针、非法枚举）。

精度按生态开源精度标准 FLOAT16 档（rtol = atol = 2⁻¹⁰，matched_ratio ≥ 0.99，
max_abs ≤ 1e-1 或 32·ULP；Inf/NaN 等效规则）；golden 由 FLOAT32 参考实现（Netlib
`cblas_sgemm` 逐 batch）按 IEEE 754 就近舍入转 FLOAT16 后逐 batch 全矩阵比对。
性能 msprof op 模式 task duration，5 次 warmup + 10 次有效采样均值，逐 case ≤ GPU
gpu_ms × **2.5**（≥ 0.4×）且 L3 算子平均 ≥ 0.5×。

## 2.2 需求拆解

| # | 需求 | 来源 | 设计对应 |
| --- | --- | --- | --- |
| R01 | 逐 batch GEMM（固定步长寻址、N/T/C 三路径） | §2.1 | stride 闭式寻址 + Cube 管线（§3.2.2） |
| R02 | m/n/batchCount = 0 no-op（不访问 A/B/C）；k=0 逐 batch β 缩放；α=0 按 β 缩放 | §2.1/§2.5 | Host 快速分支（§3.2.1） |
| R03 | stride ≥ 0（负 → `INVALID_VALUE`）；lda/ldb/ldc 约束；alpha/beta 非空 | §2.4 | Host 校验链 + int64 守卫（§3.2.1） |
| R04 | FP16 全链路（alpha/beta 为 aclblasHalf）；FP32 累加后收窄 | §2.1/§3.2 | dtype 分派与 epilogue（§3.2.2） |
| R05 | 精度 FLOAT16 档 + golden FP32→FP16 收窄 | §3.2 | 测试工程（§4.2） |
| R06 | 性能逐 case ≥ 0.4×、平均 ≥ 0.5×（msprof op） | §3.3 | 性能反算与预算（§3.2.5） |

# 3. 详细设计（required）

## 3.1 算子分析

### 3.1.1 数学公式

```text
C_i[r][c] = alpha · Σ_p op(A_i)[r][p] · op(B_i)[p][c] + beta · C_i[r][c]，i ∈ [0, batchCount)
A_i = A + i·strideA（op(A_i) m×k，物理 lda×k（N）或 lda×m（T/C）），B_i、C_i 同理
实数 OP_C ≡ OP_T；alpha/beta 为 FP16 位模式（转 float 参与 epilogue）
```

### 3.1.2 支持数据类型

A/B/C = FLOAT16（`aclblasHalf`）；alpha/beta = `aclblasHalf`（Host 指针）。strideA/B/C
为 long long（≥ 0）。m/n/k/ld/batchCount 为运行时入参。

## 3.2 算子实现

### 3.2.0 文件布局（对齐仓内族组织）

```text
blas/gemm/arch35/
├── hgemmStridedBatched_host.cpp        # 入口：校验链/标量读取/stride 守卫/batch tiling/发射
├── hgemmStridedBatched_kernel.cpp/.h   # AIC+AIV kernel（FP16 管线 + stride 闭式寻址）
└── hgemmStridedBatched_tiling_data.h   # tiling 结构（batch slab + tile 网格 + 尾块）
test/（同族目标目录）                    # CSV 驱动 GTest
include/cann_ops_blas.h                 # 声明已存在（L829），无需修改
```

### 3.2.1 Host 侧设计

1. **校验链**：handle 判空（`HANDLE_IS_NULLPTR`）→ transa/transb 非法
   （`INVALID_ENUM`）→ m/n/k/batchCount < 0（`INVALID_VALUE`）→ lda/ldb/ldc 约束
   （`INVALID_VALUE`）→ strideA/B/C < 0（`INVALID_VALUE`）→ alpha/beta 判空
   （`INVALID_VALUE`）→ A/B 指针（需执行计算时）/ C 指针判空（`INVALID_VALUE`）→
   结构合法后 no-op 短路；
2. **int64 地址守卫**：末 batch 基址 = base + (batchCount−1)×stride + 跨度以 int64 计算，
   超设备可寻址范围拒绝（`INVALID_VALUE`）；
3. **快速分支**：m/n/batchCount = 0 → SUCCESS（不访问 A/B/C）；k=0 或 α=0 → 仅
   `C_i = beta·C_i`（β=0 置零、β=1 不变；不引用 A/B）；
4. **tiling 组装**：batch slab（每核整数个 batch）× 单 batch tile 网格 × stride 闭式
   参数 × FP16 收窄标志；经 kernel 直调发射（handle 绑定 stream）。

### 3.2.2 Kernel 侧设计（FP16 Cube 管线 + stride 闭式寻址，本任务技术主体）

AIC+AIV 协同（对齐 950PR 同族 hgemmStridedBatched 组织与 gemm_strided_batched arch35
调度框架）：

- **batch 维调度**：每核认领 batch slab，batch i 地址闭式计算（基址 + i×stride，无指针
  数组读取，发射开销低于指针数组版）；任意 stride 非对齐装载按 32B 对齐段切分；
- **FP16 Cube 管线**：A/B FP16 tile 直入 Mmad（原生 dtype，无补偿需求——阈值 FLOAT16
  档 2⁻¹⁰），FP32 累加器；K 轮次双缓冲 ping-pong；
- **epilogue**：alpha/beta（位模式转 float）FP32 缩放后 IEEE round-to-nearest 收窄
  FP16 写回；±65504 饱和/次正规/Inf/NaN 按 FP16 语义；仅写 C_i 逻辑 m×n（padding 不写）；
- **k=0/α=0 短路**：全部 batch 跳过乘积，仅 epilogue β 缩放（β=0 不读 C 旧值）；
- **小形状路径**：m 或 n ≤ 16 走 AIV 单发射（向量 FMA）；batch=1 退化为单 GEMM
  （性能锚点即单 GEMM H100 基线）；
- **管线纪律**（950PR 事件口径）：MTE2→V ping-pong 双缓冲、Set/Wait 相邻配对。

### 3.2.3 调用与执行流程

```text
aclblasHgemmStridedBatched ─校验链（含负 stride/int64 守卫）→ 标量读取 → no-op/短路判定
  → batch slab × tile tiling → kernel<<<grids, stream>>>
       ├─ AIC：逐 batch Matmul 管线（stride 闭式寻址，跨核 tile 切分）
       └─ AIV：epilogue（α/β FP32 缩放收窄 FP16 + 裁剪写回）/ 短路 β 缩放
```

### 3.2.4 关键技术点与风险

| 风险 | 缓解 |
| --- | --- |
| alpha/beta 为 aclblasHalf（与 S 版 float 不同） | 位模式转 float 单点维护；FP16 可表示特殊值专项（±65504） |
| 任意 stride 非对齐装载 | 32B 对齐段切分 + 首尾标量段；紧凑 stride 主档天然对齐 |
| FP16 收窄精度（2⁻¹⁰ 档） | FP32 统一累加 + 单点收窄；次正规/Inf/NaN 专项对拍 |
| 8192³ 大档效率（§3.2.5） | batch=1 复用单 GEMM FP16 管线；多批 batch slab 均衡 |

### 3.2.5 性能设计反算（R06）

判据 = GPU gpu_ms × 2.5（单 case ≥ 0.4×）且 L3 平均 ≥ 0.5×。官方 gpu_baseline.csv 锚点：

| case | transA/B | m×n×k | batch | GPU gpu_ms | 单 case 上限(ms) |
| --- | --- | --- | --- | --- | --- |
| hgemmSB-perf-030 | T/T | 8192³ | 1 | 1.428 | 3.57 |

8192³ FP16 单 batch：H100 1.43ms（FP16 Tensor Core）；950PR FP16 Mmad 原生吞吐
+ batch=1 退化单 GEMM 管线——预算 < 2.5ms 量级对 3.57ms 上限留余量，平均门槛以
全 200 条算术平均核算；多批小矩阵档以 batch slab + 单发射压固定开销（≤ 30us 目标）。
采集口径：msprof op 自带 5 warmup + 10 采样均值；spike 以 8192³ 单批 + 多批小矩阵
双锚点校准后回填自测报告。

### 3.2.6 UB 与调度预算

AIC Cube grid × AIV epilogue 协同；每 tile UB：A/B FP16 tile（密度加倍）+ FP32 累加器
（ping-pong ≤ UB 上限）；无 GM 中转 workspace（除 Matmul API 内部）。

## 3.3 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| 昇腾 950PR（arch35） | √ |

## 3.4 算子约束限制

m/n/k/batchCount ≥ 0；strideA/B/C ≥ 0；前导维约束（§2.4）；A/B/C 列主序带填充访问；
C_i 原地覆写；alpha/beta 为 aclblasHalf Host 指针；异步执行依赖 handle 绑定 stream；
确定性不要求（任务书 §2.5）。

# 4. 可维可测分析

## 4.1 精度/性能标准

- 精度：FLOAT16 档（rtol = atol = 2⁻¹⁰，ratio ≥ 0.99，max_abs ≤ 1e-1 或 32·ULP）；
  Inf/NaN 等效规则；golden = Netlib `cblas_sgemm` 逐 batch FP32 计算后 IEEE 就近舍入
  转 FLOAT16，各 batch C_i 全矩阵比对；
- 性能：msprof op task duration，5 warmup + 10 有效样本均值，逐 case ≤ 2.5×GPU
  （≥ 0.4×）且平均 ≥ 0.5×；GTest `[PERF] avg_us` 仅作交叉验证。

## 4.2 测试方案

1. **用例**：官方 200 条全量接入（transa/transb 全组合、m/n/k 扫描含 8192³、
   batchCount 1 与多批、alpha/beta 特殊值（FP16 0/±1/大值）、前导维 padding、
   stride 组合、FP16 输入含接近上限/次正规/Inf/NaN、负向用例（m/n/batchCount=0 no-op、
   负维度、负 stride、低前导维、空指针、非法枚举））；
2. **工程**：`test/` 同族目标目录 CSV 驱动 GTest；编译入口
   `bash build.sh --ops=hgemm_strided_batched --soc=ascend950`；
3. **精度回归**：200 条全量（逐 batch 全矩阵统计）；
4. **性能回归**：PERF 用例逐条 msprof op 采集，输出 vs 标杆余量表 + 平均倍率；
5. **README**：复现步骤（构建、gtest filter、msprof、golden FP32→FP16 收窄说明）。

## 4.3 兼容性分析

- 声明已存在（L829）与其他产品线共用，禁止私有平行 API；
- arch35 与同族 SgemmStridedBatched/Hgemm 实现同目录共存互不影响；
- 不引入仓外依赖（golden Netlib CBLAS 随测试工程提供）。

# 5. 参考链接

1. 任务书：aclblasHgemmStridedBatched_Atlas950PR_task_doc.md（2026-10-28）
2. cuBLAS cublasHgemmStridedBatched：https://docs.nvidia.com/cuda/cublas/index.html
3. Netlib sgemm：https://www.netlib.org/blas/sgemm.f
4. 生态算子开源精度标准：https://gitcode.com/cann/opbase/blob/28a1ce52ae856353589841226a0002af73314a6b/docs/zh/ops_precision_standard/mixed_tolerance_standard.md
5. ops-blas 仓：https://gitcode.com/cann/ops-blas
