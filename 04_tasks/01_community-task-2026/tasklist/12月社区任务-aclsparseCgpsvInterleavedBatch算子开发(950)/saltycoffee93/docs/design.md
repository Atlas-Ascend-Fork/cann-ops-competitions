# aclsparseCgpsvInterleavedBatch 算子设计文档

> 数据来源：任务书 §条款号、spec/contract.yaml、spec/aclsparseCgpsvInterleavedBatch_950-深挖要点.md、results/perf_baseline_cgpsvInterleavedBatch.json（实测）。工程为「设计说明随代码 PR 交付」，无单独设计文档 MR。

# 需求背景（required）

## 需求来源

- 任务：aclsparseCgpsvInterleavedBatch 算子开发（950）（2026 年 12 月社区任务）。
- 合入目标仓：https://gitcode.com/cann/ops-sparse，按仓库目录约定新增 gpsvInterleavedBatch 算子实现、公共接口、构建配置、UT/ST 及文档（任务书 §5）。
- 合入目录（仓内先例 cgtsv2：复数变体独立族目录）：
  - 算子实现 `sparse/cgpsv_interleaved_batch/`（README.md / README_en.md / arch35/ 四件套）
  - 公共接口 `include/cann_ops_sparse.h`（追加，不动既有声明）
  - 测试 `test/cgpsv_interleaved_batch/`（CMakeLists.txt + arch35/ 测试与 CSV + param/golden 头）
  - 文档 `docs/zh/api_list.md`、`docs/en/api_list.md`、仓根 `README.md`
- 验收流程：任务书 §3–§4（ATK 精度 + 性能/内存 + task_submission 交付件）。

## 背景介绍

### 算子功能定位

批量求解 `batchCount` 个独立的 complex64 五对角线性方程组，QR 分解（Givens 旋转，algo=0）：

`A^(b) · x^(b) = rhs^(b)`，`b = 0..batchCount-1`，解原地覆盖 RHS。

对标 cuSPARSE `cusparseCgpsvInterleavedBatch` 与 `cusparseCgpsvInterleavedBatch_bufferSizeExt`（CUDA Toolkit 12.6.3）。

### 业界对标

| 对标接口 | 语义 | 差异点 |
|---|---|---|
| cusparseCgpsvInterleavedBatch_bufferSizeExt | 查询工作区字节数 | 本实现同步写回查询结果（近亲 aclsparseSgpsvInterleavedBatch 同款语义，README.md:141） |
| cusparseCgpsvInterleavedBatch | 交错批量五对角 QR 求解 | 系数指针沿用可写声明（对标 ABI，任务书 §2.3）；求解只更新 RHS，系数逐位不变；无 cusparse 的 trans 选项（仅 algo=0） |

### 工程形态

- 工程模式：Host C API（Legacy 直传扁平参数）+ Ascend C Kernel 直调（`<<<>>>`），与仓内近亲一致。
- 代码落位：`sparse/cgpsv_interleaved_batch/arch35/`（仅 950；仓内先例 `sparse/cgtsv2` 独立族目录）。
- 仓内近亲与复用：
  - **主近亲** `sparse/gpsv_interleaved_batch/arch35/`（FP32 同算子同布局）：host 校验/发射/错误码/workspace 全套模板，kernel 算法骨架。
  - **备选近亲** `sparse/cgtsv2/arch35/`：复数原语（Smith 除法 Divide、缩放模 Magnitude、IsZero、DivideComponent，cgtsv2_kernel.cpp:25-92/380-389）、复数测试模板（分量式精度比较 + ABI 断言 + 哨兵缓冲）。
  - 共享层：`sparse/common/aclsparse_host_utils.h`（GetAivCoreCount）、`aclsparse_handle_internal.h`（aclsparseGetStream）。

### 接口规格

```c
aclsparseStatus_t aclsparseCgpsvInterleavedBatch_bufferSizeExt(
    aclsparseHandle_t handle, int algo, int m,
    const aclsparseComplex64* ds, const aclsparseComplex64* dl,
    const aclsparseComplex64* d, const aclsparseComplex64* du,
    const aclsparseComplex64* dw, const aclsparseComplex64* x,
    int batchCount, size_t* pBufferSizeInBytes);

aclsparseStatus_t aclsparseCgpsvInterleavedBatch(
    aclsparseHandle_t handle, int algo, int m,
    aclsparseComplex64* ds, aclsparseComplex64* dl,
    aclsparseComplex64* d, aclsparseComplex64* du,
    aclsparseComplex64* dw, aclsparseComplex64* x,
    int batchCount, void* pBuffer);
```

公共头修正说明（include/cann_ops_sparse.h，追加内容）：
1. `typedef aclsparseComplex aclsparseComplex64;`——复用既有 `{float x; float y;}`（x=实部、y=虚部）struct，不引入第二份 complex64 定义（cgtsv2 评审口径）；与任务书 §2.2 的 `{float real; float imag;}` 表示二进制等价：8 字节、成员偏移 0/4。
2. 布局断言：C++ 守卫的 `static_assert(sizeof(aclsparseComplex64)==8)` 与成员偏移 0/4（C 兼容由 `_Static_assert`（C11）守卫），测试 TU 再加 ABI 断言（cgtsv2_test.cpp:37-41 先例）。
3. 两个接口声明（注释风格对齐 :2172-2234 的 Sgpsv 区块）。

参数规格表（官方栏目）：

| 参数 | 参数含义 | 数据类型 | 支持数据类型 | 约束（含非法值行为） | 形状 |
|---|---|---|---|---|---|
| handle | 库上下文句柄，携带 stream | aclsparseHandle_t | — | 有效且设备一致；nullptr → HANDLE_IS_NULLPTR，不启动 kernel | 标量 |
| algo | 算法选择 | int | 0（QR/Givens） | 1/2 → NOT_SUPPORTED；<0 或 >2 → INVALID_VALUE（任务书 §2.4） | 标量 |
| m | 系统阶数 | int | — | 1≤m≤INT_MAX 且计算无溢出；<1 → INVALID_VALUE | 标量 |
| ds | 下第二对角线（列偏移 −2） | aclsparseComplex64* | complex64 | [m,bc] 交错；行 0/1 越界分量置零；nullptr → INVALID_VALUE；求解逐位不变 | m×batchCount |
| dl | 下对角线（−1） | aclsparseComplex64* | complex64 | 行 0 越界分量置零；nullptr → INVALID_VALUE；求解逐位不变 | m×batchCount |
| d | 主对角线（0） | aclsparseComplex64* | complex64 | nullptr → INVALID_VALUE；求解逐位不变 | m×batchCount |
| du | 上对角线（+1） | aclsparseComplex64* | complex64 | 行 m−1 越界分量置零；nullptr → INVALID_VALUE；求解逐位不变 | m×batchCount |
| dw | 上第二对角线（+2） | aclsparseComplex64* | complex64 | 行 m−2/m−1 越界分量置零；nullptr → INVALID_VALUE；求解逐位不变 | m×batchCount |
| x | 右端项/解 | aclsparseComplex64* | complex64 | 输入 RHS，输出原地解；nullptr → INVALID_VALUE | m×batchCount |
| batchCount | 批次数 | int | — | 1≤bc≤INT_MAX 且总元素数无溢出；<1 → INVALID_VALUE | 标量 |
| pBufferSizeInBytes | 工作区字节数输出 | size_t* | — | 可写；nullptr → INVALID_VALUE（仅查询接口） | 标量 |
| pBuffer | 设备工作区 | void* | 字节缓冲 | ≥查询值；m>1 时须 128B 对齐且非空，否则 INVALID_VALUE；与输入输出不重叠；字节量溢出上限（1 TiB 口径）→ INVALID_VALUE | 5·ceil(m·bc/16)·16·8 B |

### 数学公式

输入五对角矩阵（每批次 b）：`A[i][i-2]=ds[i]`，`A[i][i-1]=dl[i]`，`A[i][i]=d[i]`，`A[i][i+1]=du[i]`，`A[i][i+2]=dw[i]`；越界列为 0。交错布局：`数组元素 (i,b) = 基址[i*batchCount+b]`。

QR（Givens）求解两步（与 CPU golden 公式同一形态，complex128）：

1. 前向消元（i = 2..m−1，每行两步）：
   - 旋转 (i−2, i) 消 `ds[i]`：构造酉旋转 G₁，使 `R[i,·] ← G₁·R[i−2,·] 组合`，`ds[i] ← 0`；
   - 旋转 (i−1, i) 消 `dl[i]`：同上 G₂。
   旋转参数 `hyp = sqrt(|pivot|² + |target|²)`（复数模的缩放平方和），`cs/sn` 为复数（酉旋转）。
2. 回代（i = m−1..0）：

```
x[i] = (b'[i] − du'[i]·x[i+1] − dw'[i]·x[i+2] − d4'[i]·x[i+3] − d5'[i]·x[i+4]) / d'[i]
```

其中 R 的 5 条上行对角线 `d'/du'/dw'/d4'/d5'`（Givens fill-in 产生第 4/5 条）存工作区，`b'` 为变换后的 RHS（存 x 原地）。m=1 直除；m=2 单次旋转后回代。

# 需求分析（required）

## 需求描述

在昇腾 950（arch35/DAV_3510）上以 Ascend C SIMT AIV-only kernel 实现 complex64 批量五对角 QR 求解：支持 1≤m、1≤bc 全范围（溢出拒绝），精度满足混合容差（分量 atol=rtol=2^-13、通过率 ≥0.99、最大误差 ≤ max(1e-2, 32·ULP)），性能逐例满足 GPU kernel 中位数 / NPU ≥ 0.3（203 条），内存额外峰值 ≤ max(16 MiB, 1.5×GPU)。

## 需求拆解

| # | 必须回答 | 本算子结论 |
|---|---|---|
| 1 | 数学定义与可白嫖的代数量 | 五对角 QR：消元与回代均为逐行复数 Givens/除法，无矩阵级可复用代数（非 GEMM 族）；Smith 复数除法与缩放模直接复用 cgtsv2 原语 |
| 2 | 接口原型 | 两个 C 函数（§接口规格）；系数指针可写声明（对标 ABI），实现只读 |
| 3 | 参数规格 | 12 参数逐项见参数规格表；错误行为分四类（非法参数/不支持/资源不足/运行错误，任务书 §2.4） |
| 4 | 支持数据类型 | 仅 complex64（双 FP32 分量；不支持混合 dtype，任务书 §2.4） |
| 5 | 目标芯片与 arch 映射 | 950PR/950DT → arch35（DAV_3510）；A2/A3 不支持（同近亲 Sgpsv） |
| 6 | 精度要求 | 任务书 §3.2：混合容差标准；实/虚分量 atol=rtol=2^-13；逐点通过比例 ≥0.99；最大有限误差 ≤ max(1e-2, 32·ULP(g_low))；ATK 200 固定 + 800 随机；特殊值/奇异单列诊断 |
| 7 | 性能预期 | 任务书 §3.3：203 条逐例 GPU/NPU ≥ 0.3（kernel 中位、30 样本/10 预热）；S1 基线实测（近亲 FP32）203/203、均值 1.341、最差 1.057 → 复杂化允许 3.5× |
| 8 | 代码架构选型 + 可行性 | **SIMT AIV-only 单 kernel**（近亲与同判据兄弟 cgtsv2 同款；串行链求解类形状）；已排除：Cube（并行度= batchCount，无矩阵乘形状）、多 kernel 拆分（行间串行依赖，拆分只加发射与同步）、AIV 向量化 DataCopy 流水（近亲全 GM 标量访问已达标，基线 vec 全占用） |
| 9 | 评测来源 | ATK（固定+随机）；性能 GPU 标杆 = 任务包 203 条 cuSPARSE 实测 CSV；NPU = msprof 序位归因（collect_perf.py）+ 任务包 collect_npu.py 交叉 |

# 详细设计（required）

## 算子分析

### 数学公式

见 §需求背景·数学公式。数值策略：Givens 旋转的 `hyp` 用缩放平方和防溢出（4 分量先按最大分量缩放，参照近亲指数钳制 [1,253] 与 cgtsv2 Magnitude）；除法用 Smith 复数除法（避免 |b|² 溢出）；零分量路径（pivot=target=0）→ 恒等旋转（复数零 = 两分量同零）；奇异系统不设守卫，IEEE 除零产生 Inf/NaN 作为奇异信号（近亲契约，README.md:85）。

### 支持数据类型

| dtype | 精度前缀 | 状态 |
|---|---|---|
| complex64（aclsparseComplex64 = aclsparseComplex{x,y}） | C | 本任务实现 |
| float / double / complex128 | S/D/Z | 不支持（任务书只验收 complex64） |

### 支持形状

| 接口 | 形状约束 | 退化 |
|---|---|---|
| 求解/查询 | m≥1、bc≥1；元素量 m·bc 与工作区字节无溢出 | m=1：无工作区（查询返回 0，pBuffer 可 nullptr），直除；m=2：单次旋转；bc=1：单批次 |

## 算子实现

### 实现方案

#### 总体架构与数据流

单 kernel 单路径（无变体分派、无 tilingKey 分支）：

| 组件 | 触发条件 | 职责 |
|---|---|---|
| aclsparseCgpsvInterleavedBatch_bufferSizeExt | 查询调用 | 参数校验 + 工作区字节计算（同步写回，不发射 kernel） |
| aclsparseCgpsvInterleavedBatch | 求解调用 | 全量校验 → 取 AIV 核数 → 组 tiling → 发射 1 个 kernel → Peek 错误 |
| cgpsv_interleaved_batch_kernel | m≥1 全部 | 每线程一个批次：前向 Givens（GM 直读，R 因子写工作区）→ 回代（读工作区，解写回 x） |

数据流（无显式 UB 搬运，GM 标量直读直写，与近亲一致）：

```
GM: ds/dl/d/du/dw/x(只读输入) ──标量载入──▶ 寄存器（RowState×2）
                                            │ 前向 Givens（复数）
GM: workspace 5 段平面 ◀──标量写出──────────┘ (d'/du'/dw'/d4'/d5')
GM: x(原地) ◀──回代解写出── 寄存器（滑窗 x[i+1..i+4]）
```

#### host 侧设计

- **分核策略**：`numBlocks = min(ceil(batchCount/32), GetAivCoreCount())`，`kCgpsvBatchPerBlock = 32`（一个 warp 一个 block；复杂版 RowState 12 float ×2 状态，维持 32 线程并实测寄存器压力，kernel.h 近亲警告 kGpsvBatchPerBlock>32 须重验）。
- **数据分块和内存优化策略**：无分块（每线程一线性批次链）；工作区 5 段等长平面，段长 `ceil(m·bc/16)·16` 个复数元素（128B 对齐），偏移 `wsGm + k·wsStride`（k=0..4）；总字节 `5·段长·8`，上限 1 TiB（溢出 → INVALID_VALUE）。
- **tilingKey 规划策略**：无 tilingKey（单路径）；TilingData 仅 `m / batchCount / wsStride` 三个标量（int64 wsStride）。
- **数据检测**（校验顺序与异常码，逐条对齐任务书 §2.4 与近亲 host:55-98）：
  1. handle null → HANDLE_IS_NULLPTR（两接口）
  2. 查询接口：pBufferSizeInBytes null → INVALID_VALUE
  3. algo：1/2 → NOT_SUPPORTED；<0/>2 → INVALID_VALUE
  4. m<1 / bc<1 → INVALID_VALUE
  5. 求解接口：六指针任一 null → INVALID_VALUE
  6. m>1：pBuffer null 或非 128B 倍数 → INVALID_VALUE
  7. 工作区字节溢出（>1 TiB 口径）→ INVALID_VALUE
  8. GetAivCoreCount 失败/为 0 → INTERNAL_ERROR
  9. 发射前 `aclrtGetLastError(ACL_RT_THREAD_LEVEL)` 清线程旧错，发射后 Peek 非 SUCCESS → EXECUTION_FAILED
- **流语义**：异步（aclsparseGetStream 取流，`<<<>>>` 直调发射）；接口内无设备全局同步；调用方经流同步观察异步错误。

#### kernel 侧设计

SIMT AIV-only，`extern "C" __global__ __aicore__` + `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`，`__launch_bounds__(32)`，`asc_vf_call<F>(dim3{numBlocks})`，`__simt_callee__` 内联数值函数：

```
线程映射：myBatch = blockIdx.x*32 + threadIdx.x（grid-stride：步长 numBlocks*32）
每线程（一个批次 b）：
  m==1：x[0,b] = x[0,b] / d[0,b]（Smith 除法；除零→Inf/NaN 奇异信号）
  m==2：单次 Givens(行0,行1) → 3 段工作区 + 原地 b' → 回代
  m≥3：
    行1特例（ds[1]==0 约束）→ 仅 Step2 旋转
    for i = 2..m-1：
      Step1：Givens(r_p2.d, ds_i) 消 ds[i] —— 组合行 (i-2,i) 的 5 列系数与 b，
             写工作区 5 段（下标 (i-2)·bc+b）并推进行状态 r_p2/r_p1
      Step2：Givens(r_p1.d, dl_i) 消 dl[i] —— 同上
    末两行展开写工作区
  回代：尾部 4 行展开；主循环 i=m-5..0：x[i,b] = (b'[i] - Σ_{k=1..4} Rdiag_k[i]·x[i+k,b]) / d'[i]
```

- 复数原语（照搬 cgtsv2 arch35，`__simt_callee__`）：`Complex{float real;float imag}` 内部结构（与 aclsparseComplex 同字节序）、Read/WriteComplex、IsZero、SubProduct（fmaf 链 + Inf·0 守卫）、DivideComponent（0 分母保 IEEE 分类）、Smith `Divide`、缩放 `Magnitude`。
- 复数 Givens：`hyp = sqrt(|pivot|²+|target|²)`（最大分量缩放后求和）；`scale≤0 → 恒等旋转 (1,0)`；酉旋转参数归一化内嵌除法。
- 同步：无跨核同步（批次间独立）、无块内 barrier（warp 天然同步）；无 UB 队列。
- 工作区无需 memset：前向只写有效区间，回代只读子集（近亲 host:153-157 论证沿用）。

流程图：

```
┌ 查询 bufferSizeExt ┐   ┌──────────────求解──────────────────┐
│ 校验→段长计算→字节  │   │ 校验→核数→tiling→清错→发射 kernel  │
└────────同步写回────┘   │  ┌─ kernel（每线程一批次）────────┐ │
                          │  │ 载入行系数 → 前向Givens×(m-1) │ │
                          │  │   ├ R 因子 → workspace 5 段   │ │
                          │  │   └ b' → x 原地               │ │
                          │  │ 回代 i=m-1..0 → x 原地        │ │
                          │  └───────────────────────────────┘ │
                          │ Peek 错误 → 状态码                  │
                          └────────────────────────────────────┘
```

#### 性能优化要点（基线实测，S1）

| 项 | 数据 | 结论 |
|---|---|---|
| 近亲 FP32 基线（同 203 例，msprof 序位归因，四自检全过） | 203/203 单例达标；平均倍率 1.341；最差 1.057（P-001 m4096/b32：NPU 2934µs vs GPU 3118µs）；P-002 1.526；P-003 1.090 | 复杂化允许 3.5×（最差用例）；预期 1.2~2×（依赖访存次数不变、算术×4、字节×2，串行链延迟主导：716ns/行 vs GPU 761ns/行） |
| 单 kernel 单路径 | 无额外发射（多一次发射约 2.9µs，12 手册第 5 节） | 不拆 kernel |
| 每行两步旋转的串行链 | 依赖 GM 载入（次数复杂化不变） | S2 探针裁决；若 <基线 1/5 再按 12 手册第 5 节改搬运结构（行预取/驻留 warp 加倍） |
| 未采用的路线 | Cube（无矩阵形状）、多 kernel 拆分（行间依赖 + 发射成本）、向量 DataCopy 流水（基线 vec 流水已全程占用，无 MTE 瓶颈） | 见需求拆解 #8 |

## 支持硬件

| 支持的芯片版本 | 涉及 |
|---|---|
| Atlas A2 系列（arch22/DAV_2201） | ☐ 不涉及（同近亲 Sgpsv：不支持） |
| Atlas A3 系列（arch22/DAV_2201） | ☐ 不涉及 |
| **Ascend 950PR / 950DT 系列（arch35/DAV_3510）** | **☑ 本任务目标** |

## 算子约束限制

- 仅 algo=0（QR）；转置、非交错布局、分组独立尺寸、广播、多 RHS/每组均不支持并明确拒绝（任务书 §2.1）。
- 仅 complex64；不支持混合 dtype（§2.4）。
- 端点越界分量（ds 行0/1、dl 行0、du 行 m−1、dw 行 m−2/m−1）必须置零（调用方责任，§2.1）。
- 数组间不允许不支持的重叠别名；pBuffer 与输入输出不重叠（§2.4）。
- 接口内无设备全局同步；同一 handle 绑定 stream 异步执行；并发 stream 隔离由调用方 buffer 独立保证。
- 裸指针 API 无法发现任意越界指针；容量由上层封装保证（§2.3 原文）。
- 奇异/病态输入无守卫：Inf/NaN 为奇异信号，该批次精度不可预期（近亲契约，README.md:85；特殊值按 §3.2 独立专项验收）。

# 可维可测分析（required）

## 精度标准/性能标准

| 验收标准 | 描述（不涉及说明原因） | 标准来源 |
|---|---|---|
| 精度标准 | complex64 实/虚分量分别混合容差：atol=rtol=2^-13，逐点 `abs(actual-golden)≤atol+rtol·abs(golden)` 比例 ≥0.99；各分量最大有限绝对误差 ≤ max(1e-2, 32·ULP(g_low))；特殊值/奇异按独立专项（NaN 不通过、Inf 分类/符号错误失败、同号无穷通过）；系数数组逐位不变；记录 complex128 残差 | 任务书 §3.2；混合容差标准（opbase mixed_tolerance_standard） |
| 精度参考 | 独立 CPU golden：complex128 五对角 QR（不得复用被测实现）；ATK 固定 200 + 随机 800 = 1000 例 | 任务书 §3.2/§3.5 |
| 性能标准 | 203 条逐例 GPU solve kernel 中位数 / NPU solve kernel 中位数 ≥ 0.3；≥30 次调用取中位、≥10 预热；kernel 主口径（Event 参考）；生成/传输/分配/RHS 恢复在计时区间外 | 任务书 §3.3；标杆 = 任务包 cuSPARSE（CUDA 12.6.3）实测 CSV |
| 内存标准 | 输入就绪基线/全过程峰值/额外峰值（含框架内外实际分配）；额外峰值 ≤ max(16 MiB, 1.5×同口径 GPU)；>500 MiB 时走峰值 1.5× 或 workspace ≤ min(112 MiB, 实查 L2) 路线 | 任务书 §3.4 |

## 测试概览

- **仓内 gtest**（test/cgpsv_interleaved_batch/）：CSV 驱动 L0（边界/直除/单旋转/对角占优/已知解/恒等）+ L1（中大 m/高 bc/非对角占优/病态/纯对角）精度用例（golden = complex128 QR）；异常路径 TEST_F（m=0/bc=0/algo/六指针/handle/pBuffer 对齐与空/溢出）；ABI 断言（sizeof/偏移/standard_layout）；系数只读与哨兵校验（GuardedDeviceBuffer，cgtsv2 先例）。
- **官方 ATK**：固定 200 + 随机 800（accuracy.yaml，独立种子；均匀[-5,5]/正态各 50%）；ACC-001/002/003 三个代表场景；特殊值（signed_zero/nan_rhs/inf_rhs/singular）与非法参数（algo）分类统计；入口 `atk/generate_cases.sh` + `run_accuracy_atk.sh --pair cpu_npu`。
- **性能**：NPU 侧 msprof 序位归因（collect_perf.py，warmup=10+iters=30）+ 任务包 `performance/collect_npu.py` 交叉校验；GPU 标杆直接读冻结清单 `official_performance.json`（203 条，逐例指纹 SHA256）。
- **内存**：任务包 perf.py 的 ProcessMemorySampler + native 追踪；workspace 路线举证（公式 + 最大验收规模 5.2 MiB ≪ L2 112 MiB + 片上使用记录）。
- 复现入口：交付件 `task_submission/1 自验证步骤说明.md`（环境、命令、提交号、指纹）。

## 兼容性分析

- 新增算子，无既有接口行为变更。
- 公共头 `include/cann_ops_sparse.h` 为**纯追加**（Complex64 别名 + 布局断言 + 两声明），不动任何既有声明/类型/状态码；既有 TU 的 ABI 与编译不受影响（头文件向后兼容）。
- `aclsparseComplex64` 与 `aclsparseComplex`/`aclsparseComplex_t` 为同一 C 类型（typedef 别名），调用方可直接赋值/传指针，兼容 cgtsv2 既有用法；测试声明一律引公共头（§2.3，禁止私有测试头伪造）。
- 不引入 backend/unsupported 分派层（近亲 Sgpsv 同款「仅 arch35」形态：非 950 构建符号缺失，README 标注不支持）。
- 仓库构建：sparse/ 层 GLOB 自动收集新族目录（sparse/CMakeLists.txt:27-54）；test 层经 `ops_sparse_add_gtest_tests(cgpsv_interleaved_batch ${OPS_SPARSE})` 一行注册，`build.sh --ops=cgpsv_interleaved_batch` 可用。
