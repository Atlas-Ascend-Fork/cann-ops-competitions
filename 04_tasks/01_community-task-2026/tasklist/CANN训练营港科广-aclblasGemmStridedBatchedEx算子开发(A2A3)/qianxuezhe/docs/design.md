# aclblasGemmStridedBatchedEx（arch22）设计文档

> 依据官方模板 `design_template.md` 结构编写；
> 任务书：《CANN训练营港科广-aclblasGemmStridedBatchedEx算子开发（A2A3）》任务文档（下称"任务书"）。

# 需求背景（required）

## 需求来源

- 任务书（CANN 社区任务 2026，aclblasGemmStridedBatchedEx 算子开发 A2/A3），要求为 `ops-blas` 仓新增 `aclblasGemmStridedBatchedEx` 的 **arch22（Atlas A2=910B3 / A3=ascend910_93）** 实现：工程、测试工程与自验（精度 1000 条、性能 200 条 ratio≥0.8、内存、负向用例），并交付设计文档。
- 代码落位（任务书 §2.2）：`blas/gemm_strided_batched_ex/arch22/`（host/tiling/kernel/README）+ `test/gemm_strided_batched_ex/`（测试工程，复用 param/golden 头文件）。

## 背景介绍

- 仓内 `gemm_strided_batched_ex` 只有 arch35（Ascend 950PR，SIMT/VF + tensor_api + FP8）实现，**arch22 缺失**，无法在 A2/A3 上运行该算子。
- arch22 版以仓内已有工程为参照：
  - API/测试框架复用：`include/cann_ops_blas.h` 接口、`test/gemm_strided_batched_ex/{param,golden,CMakeLists}`、ATK/GTest 用例驱动；
  - 内核技术复用：`blas/gemm_strided_batched/arch22`（同族 strided-batched 算子）与 `blas/gemm_batched/arch22/gemm_batched_mix_common.h`（**MIX 单内核融合骨架：双 slot ring + CrossCore flag**）、`lib/matmul_intf.h`（Matmul API）。
- 芯片：任务书建议 910B3 测性能；本交付在 **Atlas A3（ascend910_93，CANN 9.2.1，9.1.0 共存）** 上完成全量自验。

# 需求分析（required）

## 需求描述

实现 handle 风格 BLAS 接口：

```cpp
aclblasStatus_t aclblasGemmStridedBatchedEx(handle, transA, transB, m, n, k,
    &alpha, A, Atype, lda, strideA, B, Btype, ldb, strideB,
    &beta,  C, Ctype, ldc, strideC, batchCount, computeType, algo);
```

语义：列主序，`C_i = alpha * op(A_i) * op(B_i) + beta * C_i`（i = 0..batchCount-1），`stride` 以**元素**为单位（可负），`batchCount==0` 快速返回。

## 需求拆解

1. **7 类 dtype 组合**（任务书 §2.1）：H16 / H32（Ctype FP16 或 FP32）/ B32（Ctype BF16 或 FP32）/ S32 / I32（INT8→INT32）/ I8F（INT8→FP32）/ C32；内部归一化为 **9 个 dtypeCase**（FP16_F16、FP16_C16_32F、FP16_C32_32F、BF16_BF16、BF16_C32、FP32_F32、INT8_I32、INT8_F32、COMPLEX32_F32）。
2. **约束与错误码**（任务书 §2.5，13 步校验顺序）：handle→enum→维度→lda/ldb/ldc→dtype/computeType→algo→alpha/beta 指针→快速返回→stride 规则→A/B/C 指针→INT8 对齐与 k≤131071→k=0/alpha=0 缩放；错误码 `HANDLE_IS_NULLPTR/INVALID_ENUM/INVALID_VALUE/NOT_SUPPORTED`。
3. **精度**（§3.2）：golden 复用 `GemmStridedBatchedExGolden`，float64（complex128）累加后收窄到 Ctype、INT8 用 int32 精确；容差 `|actual-golden| ≤ atol + rtol·|golden|`、matched_ratio≥0.99、max_abs_error≤max(fixed, 32·ULP)；INT8→INT32 **位精确**；padding 哨兵逐位校验；k=0/alpha=0 复用同一输入（strideA/B=0）。
4. **性能**（§3.3）：`msprof` 内核 Task Duration vs `gpu_baseline.csv` gpu_ms，**ratio = gpu_ms / npu_ms ≥ 0.8**；warmup 5 + 10 次取均值。
5. **内存**（§3.4）：**不涉及**。
6. **自验**（§3.5）：用 ops-blas ATK/GTest 框架 + 官方用例 CSV（1200 条 = 1000 精度 + 200 性能），结果计入自验证包，不回填仓内。

# 详细设计（required）

## 算子分析

### 数学公式

`C_i = alpha * op(A_i) * op(B_i) + beta * C_i`，i = 0..batchCount-1；`op = 原矩阵 / 转置 / 共轭转置`。Cube 侧用转置问题（列主序→Cube 行主序：交换 A/B 与 m/n/lda/ldb/stride/trans 语义）。

### 支持数据类型

| dtypeCase | A/B | C | computeType | 累加域 |
| --- | --- | --- | --- | --- |
| FP16_F16 / FP16_C16_32F | FP16 | FP16 | COMPUTE_16F / 32F | float（Cube） |
| FP16_C32_32F | FP16 | FP32 | 32F | float |
| BF16_BF16 / BF16_C32 | BF16 | BF16 / FP32 | 32F | float |
| FP32_F32 | FP32 | FP32 | 32F | float（委派兄弟 `aclblasSgemmStridedBatched`） |
| INT8_I32 / INT8_F32 | INT8 | INT32 / FP32 | 32I / 32F | int32（Cube 精确） |
| COMPLEX32_F32 | COMPLEX64 | COMPLEX64 | 32F | float（委派兄弟 `aclblasCgemmStridedBatched`） |

### 支持形状

m/n/k>0、batchCount>0、任意 lda/ldb/ldc（满足约束）、stride 可负；m/n 无对齐要求（内核做尾块处理）；INT8 要求 A/B 每批基址与 lda/ldb/strideA/strideB 4 字节对齐且 k≤131071。

## 算子实现

### 实现方案

宿主侧完成"参数校验 → tiling → 路径选择 → 下发"，设备侧 4 个内核按路径组合。核心思想：**让每种形状走代价最低的路径**（resolver 配方表），主力路径是 **MIX 单内核融合**（AIC 算 cube、AIV 在同一个 launch 里做 alpha/beta 合并），小形状用 **AIV-only 外积内核**避开 Cube 初始化开销，alpha=1/beta=0 用 **directOutput** 直写 C，k=0/alpha=0 用缩放内核。

**性能优化阶段（2026-12-12~13）在冻结骨架上新增的路径/规则**（均经独立轮次验证，详见过程报告）：

| 新增项 | 触发条件 | 收益（实测） | 轮次 |
|---|---|---|---|
| ksplit2（k 二分+peer 归约） | 宽-K 且核数不足（1024×64×4096 类） | 016/104 翻盘，−7~−10% | R1 |
| 下发宽度规则（规模感知） | tiny cap 16；MIX `tasks≥128→24`、`32~127→16`、`==16→8` | vec 族 −53%；大立方 −29% | R5/R16 |
| tiny-batch 整批驻留 | tiny + 批连续 + 小形状 | 16³b32 族 −35~−55% | R6/R7 |
| batch-iterate（IterateBatch 批合并） | α=β=1、N/N、C∈{half,bf16}、m=n=k=16、16≤b≤256 | 039/083 −50% | R9 |
| complex GM 偏移向量化 | complex 小形状/vec/16³bN | 179/197/198 翻盘（197 −90.8%） | R12 |
| 64×64 小网格 | under-filled（128-grid 任务≤1 且 64-grid≥4） | 128³ 五条 −34~−45% | R13 |
| complex 收尾（整块 strided DMA + 预旋转/Brcb/48 块） | complex 小立方/16³bN | 193 20.87→13.66µs（−34.6%）、178 −0.1%（未达靶但无回退） | R18 |

> **出货版本 = `80242cb3`（R16 宽度修复 + R18 complex 收尾）**；R18 虽未让 178/193 达靶（差 1.37/3.49µs），但把 193 的距离从 10.3µs 缩到 3.49µs 且全部护栏 <8%、已晋升路径零回退，故纳入最终交付。

#### 3.2.1 host侧设计

**① 校验**：严格按任务书 §2.5 的 13 步顺序实现，错误码逐一对应；负 stride 归一化（`NormalizeStride`：取负值批次的基址并翻转符号）。

**② tiling（BuildTiling）**：

| 字段 | 含义 |
| --- | --- |
| `usedCoreNum` | min(AIC 核数, totalTasks)，满核原则 |
| `rowTiles/colTiles/totalTasks` | ceil(n/TILE_H)×ceil(m/TILE_W)×batchCount |
| `paddedM` | ceil(m/TILE_W)·TILE_W；Cube 直写 C 的行步长（DIRECT_OUTPUT 路径下 host 覆写为 ldc） |
| `prodBatchStride` | Cube 直写 C 的批步长（DIRECT_OUTPUT 路径下 = strideC） |
| `ringTileElems` | TILE_H·TILE_W（MIX ring 每槽元素数） |
| `directOutput` | alpha==1 && beta==0 && Ctype==AccT |

TILE_H=TILE_W=128 为编译期常量（宿主网格与内核契约一致）。

**③ 分核策略**：AIC 任务按**每核连续区间**划分（`[aicIdx·perCore, min(total, ··))`），提高 L2 复用；MIX 的 AIV 用同一公式（`aicIdx = GetBlockIdx()>>1`）得到完全相同区间，两侧天然对齐。

**④ 内存/workspace 策略**：仅 FUSED 路径需要 workspace——MIX ring = `usedCoreNum·2·TILE_H·TILE_W·4B`（4096³ 时仅 3MB，`LaunchFused` 内按需 `EnsureDefaultWorkspace`）；SCALE/TINY/DIRECT_OUTPUT/兄弟委派均无 workspace 需求。

**⑤ 路径选择（resolver，`SelectPath`）**：

```
SCALE        k==0 || alpha==0                  → 缩放内核（AIV）
TINY         9 类中 FP16/BF16/FP32/complex 且 N/N 且门控（见下）  → AIV 外积/整批驻留/向量化路径
DIRECT_OUTPUT directOutput 且 Ctype==AccT       → cube 直写 C
FUSED        其余 FP16/BF16/INT8（默认路径）    → MIX 单内核（含 batch-iterate 子模式）
SIBLING_*    FP32/COMPLEX64（非 tiny 门控）     → 委派兄弟 strided-batched 算子
```

TINY 的门控细分（性能优化后）：
- 普通 tiny：`work≤4096`（`GSBE_TINY_LIMIT` 可调）、`k≤1024`、N/N；
- **tiny-batch 整批驻留**：批连续（lda==m/ldb==k/ldc==m）且 `m*n*k≤4096` 且 **C 为 FP32/INT32**（half 输出排除，见 §精度教训）、batch≥2；
- **complex**：`m,n,k≤8`（小形状 mask 向量化）或 `k==1` 的向量形（m==1 或 n==1 对称分支）、16³×bN（整批驻留）；
- `GSBE_NO_TINY=1` 全局关闭 tiny（回退对照用）。

FUSED 的 batch-iterate 子模式（R9）：`α=β=1 && N/N && 批连续 && lda==m/ldb==k/ldc==m && C∈{FP16,BF16} && m==n==k==16 && 16≤batch≤256` → kernel 内走 `IterateBatch` 批合并（模式复用 `kSplits=3` 字段编码，无新 tiling 字段）。

64 网格子模式（R13）：`tileMode` 复用 `kSplits=4` 字段；host 规则 = 冻结 128-grid 任务数 ≤1 且 64-grid 任务数 ≥4。

调参旋钮：`GSBE_TINY_LIMIT`（tiny 工作量阈值，默认 4096）、`GSBE_NO_TINY`、`GSBE_MIX_BLOCKS`（宽度覆盖，调参/回退用）。

**⑥ tilingkey 规划**：dtypeCase + transA/transB 编码进 tiling（`transA/transB` 位），内核入口按 dtypeCase/trans 分派模板；无需额外 tilingkey 枚举（arch22 内核由 resolver 直接选函数）。

#### 3.2.2 kernel侧设计

四个内核（`gemm_strided_batched_ex_{scale,cube,mixed,tiny}`）：

1. **scale（AIV_ONLY）**：k=0/alpha=0 时 `C = beta·C`；FP16/BF16 用 float 标量路径（`Muls` 无 bfloat16 标量版），INT8 用 int32 标量，complex 用复数乘。
2. **cube（AIC_ONLY，DIRECT_OUTPUT 专用）**：alpha==1/beta==0/Ctype==AccT 时直接写 C（host 置 `paddedM=ldc`、`prodBatchStride=strideC`）；每任务一个 tile；Matmul 参数：静态 `SHAPE{128,128,4096,128,128,128}`、`IterateOrder::ORDER_N + ScheduleType::OUTER_PRODUCT`（实测最优）、basicK=128、HF32 关闭、k 按 4096 分块迭代、每 chunk `SetSingleShape`；每核连续任务区间；`mm.End()` 收尾。
3. **mixed（MIX_AIC_1_2，主力）**：严格按 `gemm_batched_mix_common.h` 骨架：
   - 每 AIC 2 个 ring 槽：`slot = iter & 1`，`slotBase = (aicIdx·2 + slot)·ringTileElems`；
   - AIC：`iter>=2` 才 `CrossCoreWaitFlag<2>(9)`（前两槽初始空闲）→ cube k 循环写槽（ldc=TILE_W）→ `CrossCoreSetFlag<2, PIPE_FIX>(8)`；
   - AIV：`aicIdx = GetBlockIdx()>>1`、`subIdx = GetSubBlockIdx()` → `WaitFlag(8)` → 按 subIdx 把 tile 的**列**区间分半，逐 strip（lines 列）做 alpha/beta 合并写 C → `iter+2<myIters` 时 `SetFlag(9)`；
   - 布局要点：ring tile 是 Cᵀ tile，**product 行 i ↔ C 列 (row+i)**；product 行内 (TILE_W-curN) 间隙按行分块读（srcStride=TILE_W-curN）；C 侧列块读（srcStride=ldc-curN）。
   - **batch-iterate 子模式（R9）**：每个 AIC 用它负责的整个 batch 区间调一次 `IterateBatch`（8 块宽=4 批/调用，L0C MULTI_BATCH 组刷出）→ 写 fp32 product workspace → 一次 CrossCore flag 交给 AIV → AIV 复用冻结 epilogue（fp32 product + fp32 旧 C → 一次收窄，**逐位同舍入**）。批次相位 out-of-line，避免 icache 副作用。
   - **64 网格子模式（R13）**：host 把 under-filled 形状的 tile 网格改为 64×64（128³ b1：1→4 任务），内核走独立 out-of-line 冷函数，冻结 big 路径循环体字节不变。
4. **tiny（AIV_ONLY）**：任务=(batch, n 列)；列化搬运（B 列一次搬入、每 k 步搬一列 A）；**Axpy 外积累加** `acc[m] += A_col_kk · B[k][j]`（标量广播，与 epilogue 的 beta·C 同指令族）；输入 InT 缓冲与 AccT(float) 累加缓冲分离（Cast 宽化，INT8 因 vconv 无 int8→int32 Cast 而**不纳入普通 tiny**）。
   - **tiny-batch 整批驻留（R6/R7）**：task=batch；A/B/oldC 三块连续背靠背搬入（一次 MTE2_V 等待）+ 整批外积 + 一次 epilogue + 条带写回；16³ 用 Transpose→B^T + 单条 Brcb + Level-0 MulAddDst 64-lane 打包；C 去交织/交织 + beta=1 折叠进累加器初值。
   - **complex 向量化（R12）**：交错 [r,i,r,i,…] 上，预计算 P=αr·a₀−αi·b₀、Q=αr·b₀+αi·a₀；偶/奇 lane 掩码 + **GM 源 ±1 float 偏移加载**（绕开 VEC 32B 对齐限制）完成 re/im 运算，结果天然交错单次 store；向量形补 m==1/n==1 对称分支。

**同步审计**：MIX 靠 cross-core flag 8/9（死锁分析：myIters=0 两侧同时直接返回不触 flag；AIV 只在 `iter+2<myIters` 时置 9，与 AIC `iter>=2` 等待严格配对）；cube/tiny/scale 为单核型内核（AIC_ONLY/AIV_ONLY）无跨核同步。

## 支持硬件

| 支持的芯片版本 | 是否支持 |
| --- | --- |
| Atlas 800I A2（910B3，arch22） | √（交叉核验） |
| Atlas 800T A3（ascend910_93，arch22） | √（全量自验平台） |

## 算子约束限制

- 支持 dtype/computeType 组合见"支持数据类型"表；不支持 FP64/FP8/COMPLEX128、Atype≠Btype（任务书 §2.4）；
- INT8：A/B 每批基址、lda/ldb、strideA/strideB 需 4 字节对齐，k≤131071（任务书 §2.5）；
- stride 可负（元素单位）；batchCount==0/m=0/n=0 快速返回 SUCCESS；
- workspace 仅 FUSED 路径使用，上限 = usedCoreNum·2·TILE_H·TILE_W·4B（≈3MB，与形状无关）。

# 可维可测分析

## 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度标准 | golden 复用 `GemmStridedBatchedExGolden`（统一入口，float64/complex128 累加后收窄、INT8 int32 精确）；`\|actual-golden\| ≤ atol + rtol·\|golden\|`，matched_ratio≥0.99，max_abs_error≤max(fixed, 32·ULP)；INT8→INT32 位精确；padding 哨兵逐位 | 任务书 §3.2、test_cases/README |
| 性能标准 | classic msprof 内核 Task Duration vs gpu_baseline.csv：`steady_us ≤ target = gpu_ms/0.8`；主判据窗口 `calls[6:13)`（规避 DVFS 爬坡），贴线 case **3+ 独立进程中位数**，A/B 同窗交错 | 任务书 §3.3、test_cases/README |
| 内存标准 | 不涉及 | 任务书 §3.4 |
| 自验流程 | ops-blas ATK/GTest + 官方 CSV；`bash build.sh --ops=… --soc=ascend910_93` + `verify_accuracy.py/verify_performance.py`（精度 golden 必须 `LD_PRELOAD` Netlib BLAS 3.10.0） | 任务书 §3.5 |

**最终实测结果（A3 chip1，CANN 9.2.1，Netlib 3.10.0；出货实现 = `13ebf156`（R16+R18+R20））**：

| 项目 | 结果 |
| --- | --- |
| 精度（官方全量 1000） | **PASS 905 / FAIL 29 / MISSING 66**（29 = B 类 27 + C 类 2；66 = INT8 对齐非法行；修正实验 1004/1004 全过） |
| 性能（正式口径，196 可调优用例稳态台账） | **PASS 156 / FAIL 40**（≈80%；终验台账见 `analysis/final-verification/`） |
| 性能（200 全集） | 另 4 条 NO_DATA（INT8 对齐非法用例） |
| 口径 | classic msprof `op_summary` 内核 Task Duration；稳态窗口 `events[6:13)`（10 次迭代 smoke，规避 DVFS 爬坡）；贴线 case 3 独立进程中位数；A/B 同窗交错 |

**性能优化关键收益（逐轮实测，详见过程报告）**：
- MIX 融合：4096³ 648→617µs、2048³ 106→96µs、64³ 28→8µs；
- 下发宽度：1×4096×1 6.46→2.97µs（−54%）、512³ −17%、大立方 4096³ 874→615µs（−29%）；
- tiny-batch：16³×b32 族 12.9–15.4→5.9–6.5µs；INT8 小立方 −32~−34%；
- batch-iterate：half 输出 16³×b32 13.46→6.40 / 12.92→6.46µs；
- complex：179 17.0→6.96、197 41.8→3.85（−90.8%）、198 27.9→3.82；
- 64 网格：128³ 10.5–11.9→6.51–6.83µs（−45%）。

**架构限制（trans 15 条，已排除 7 条独立路径；剩余瓶颈 AIC scalar，R22 实验进行中，结论待更新）**：
1. `isVecND2NZ`（AIV ND2NZ）：A3 芯片 cap `ifSupportUBToL1=false` 关闭（`round11`）；
2. `CubeFormat::COLUMN_MAJOR`（DN2NZ 硬件转换）：仅 `__NPU_ARCH__==3510` 编译，A3 上拷贝不执行（aic_mte2 16.15→0.003µs，数值全错）（`round17`）；
3. 配置旋钮（UnitFlag/Preload/K 错峰/L1 bank）：`enUnitFlag` 部分有效但不足；
4. host tile/blocks 扫参（45 点）：tile128+16blocks 已最优；
5. 整矩阵预打包：带宽账净收益不足（乐观仍差 1.4–2.4µs）；
6. 64×64 小 tile：+39~134% 回归；
7. base 放大（P92）：冻结配置已是终态，全部变体回归。

**测量口径说明**：每个 msprof 进程的前 ~6 次 launch 处于 DVFS 爬坡，`events[3:13)` protocol 窗口会把 256³ 从 6.1µs 虚高到 10.7µs；本实现统一采用 `events[6:13)` 稳态窗口 + 贴线 3 进程中位数 + 同窗交错 A/B。FP32 组合每调用有 cube+vector 两个内核，聚合按"每次调用"而非"每内核"。

## 兼容性分析

新算子（arch22 新增实现），不涉及对既有接口的兼容性变更；arch35 实现与其测试工程不受影响（golden 头文件扩展为同名重载，原 float* 入口语义保持且累加域提升为 float64）。

## 已知问题与待决策处理方案

以下 **P1–P5 全部源自官方用例包/官方工具，均非算子实现缺陷**。表中"我方建议"是本提交目前采用的**提交口径**，最终处理方式**请任务方逐条确认**。

| # | 问题（官方侧） | 证据 | 我方建议（提交口径） | 请官方决策 |
| --- | --- | --- | --- | --- |
| P1 | 用例包 66 条 INT8 精度行 + 4 条 TC_PF 行违反任务书 §2.5 的 4 字节对齐约束（lda/ldb/stride 非 4 倍数）却期望 SUCCESS；算子按约束返回 NOT_SUPPORTED（正确行为） | 官方 CSV 与 §2.5 矛盾；逐条核对 70 行参数 | 按官方口径如实提交：精度记 **66 MISSING**、性能记 **4 NO_DATA** | ① 接受现状；② 修订用例包（对齐参数取整）并重新冻结（我们可提供逐行修订清单） |
| P2 | **29 条**精度行造数幅值越界（B 类 27：1E4/EXTREME 级 fill 使 FP16 中间量超出 65504 或 INT32 回绕，与 float64 真值 golden 物理不可判，含补登的 TC_PW_067；C 类 2：超 32×ULP 硬帽） | 修正实验：仅改对齐+幅值（不改算子与用例逻辑）后 **1004/1004 全过** | 按官方口径如实记 29 FAIL，附修正实验佐证 | ① 接受现状；② 修订造数（幅值有界）并重新冻结 |
| P3 | 用例包 `gen_csv.py` 的 `golden_dtype`（FP16/BF16 输出=float32）与 README L133/任务书 §3.2（float64）互相冲突 | 两文件不一致 | 本实现按 §3.2/README 用 **float64**（更严口径） | ① 以任务书 §3.2 为准；② 以 gen_csv 为准（需改 README） |
| P4 | 任务书交付物表（L249）规定测试用例包由 **repo-task-case-gen** 生成，含 cases.json / perf/ / inputs/ / golden/ / facts.json 五件套；实际收到的包只有 6 个文件：CSV、gen_csv.py（含 FACTS）、gpu_baseline.csv、README、verify_accuracy.py、verify_performance.py —— **五件套均缺失**（生成器本体也未随包）。原因推测：下发时只附了『生成器+CSV+校验脚本』最小集，生成器运行产物未打包；gen_csv.py 无参数重生成的 CSV 与官方 CSV 逐字节一致，故 CSV 部分是冻结的，但 inputs/golden/facts.json 无法由我方产出官方冻结版本 | 自验以 CSV+README 为准执行并留档（golden 按 §3.2 公式在 CPU 侧现算） | ① 补发五件套（推荐，验收方可对照冻结 golden 复核）；② 确认现有 CSV+gen_csv.py 即最终冻结依据 |
| P5 | **采集口径问题（工具缺陷 + 协议）**：任务书 §3.3 推荐 `msprof op` 的 kernel Task Duration，但该模式对本算子**只报 cube 行、丢失 AIV 内核**（A2/A3 均复现，OpBasicInfo.csv 缺 mixed/tiny/scale 行）→ 我方改用 classic `msprof` 的 op_summary 内核 Task Duration，并采用**稳态窗口**（10 次迭代取 calls[6:13)，规避进程前 ~6 次 launch 的 DVFS 爬坡；另附 calls[3:13) 历史口径对照） | `implementation/round4/`（探针分解：1.67µs 硬件地板 + 2.6µs 可省项）、`analysis/final-verification/`（双窗口对照：稳态 156/40 vs protocol 148/48） | 以 classic + 稳态窗口为正式判据；每 case 附 protocol 值供对照 | ① 确认 classic 稳态口径可作为 §3.3 判据的等效采集方式；② 或提供 op 模式修复版 |


---

> 附：本设计文档对应实现共经历 19 轮性能优化（含被否决方案与踩坑记录），完整过程与证据见交付包 `01_过程与证据/过程报告_带证据.md`；实现代码与测试位于个人仓分支（见任务系统提交链接）。
