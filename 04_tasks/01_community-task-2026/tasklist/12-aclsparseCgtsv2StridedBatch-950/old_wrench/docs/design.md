# aclsparseCgtsv2StridedBatch 算子设计文档

# 需求背景（required）

## 需求来源
- 任务：12月社区任务-aclsparseCgtsv2StridedBatch算子开发（950）（任务书 `aclsparseCgtsv2StridedBatch_950_task_doc.md`）。
- 合入目标仓与目录：[ops-sparse](https://gitcode.com/cann/ops-sparse)，`sparse/gtsv2_strided_batch/`（实现）+ `include/cann_ops_sparse.h`（公共声明）+ `test_cases/`（ATK 精度/性能工程）。
- 验收流程：ATK 官方精度两套（固定 200 + 随机 800，complex128 CPU Golden）+ 独立 203 例性能（同接口 GPU 基线）+ 内存判据；950PR 正式验收（任务书 §3.1）。

## 背景介绍

### 算子功能定位
- 一句话：按固定元素跨度 `batchStride` 存放的 `batchCount` 组 complex64 三对角系统 `A×X=B` 批量求解，解原地覆盖 RHS；无选主元（对标循环消元 CR / 并行循环消元 PCR）。
- 数学公式（每 batch 独立，i 为行号，b 为批号）：

  ```
  [ d[0]  du[0]                 ] [x[0]]   [b[0]]
  [ dl[1] d[1]  du[1]           ] [x[1]]   [b[1]]
  [       dl[i] d[i]  du[i]     ] [ .. ] = [ .. ]
  [            dl[m-1] d[m-1]   ] [x[m-1]] [b[m-1]]

  GM 寻址（固定跨度布局）：offset(i, b) = i + b*batchStride，batchStride >= m
  ```

- 端点约束：每系统 `dl[i*batchStride]=0`、`du[i*batchStride+m-1]=0`；`batchStride>m` 时填充区保持原值（只写有效 m 个元素）。

### 业界对标
- cuSPARSE `cusparseCgtsv2StridedBatch` / `..._bufferSizeExt`（CUDA Toolkit 12.6.3）：无选主元，内部循环消元（CR）/并行循环消元（PCR）。
- 语义差异点：错误经 aclsparseStatus_t 上报；workspace 查询返回 host 字节数、128 字节对齐；dl/d/du 只读（对标可写声明在本工程收窄为只读，系数逐位不变）。

### 工程形态
- 工程模式：公共 sparse C API（host 校验 + workspace 查询 + Ascend C kernel，统一 handle/stream 体系）。
- 代码落位：`sparse/gtsv2_strided_batch/arch35/` 套件（host / kernel / kernel.h / tiling_data.h）。
- 仓内近亲（已合入、直接复用结构）：`sparse/gtsv2_strided_batch` 实数版（同布局、同 CR/PCR 骨架，host 校验/分块/回代来源）；`aclsparseCgtsvInterleavedBatch`（complex64 交错批——**aclsparseComplex64 类型、复数 Smith 除法/递推、64 位打包访存、2 深预取环先例**）。

### 接口规格
- 公共头 `include/cann_ops_sparse.h` 新增两声明（任务书 §2.3 逐字签名；复用既有 aclsparseComplex64 / 状态码 / handle）：

```c
aclsparseStatus_t aclsparseCgtsv2StridedBatch_bufferSizeExt(
    aclsparseHandle_t handle, int m,
    const aclsparseComplex64* dl, const aclsparseComplex64* d,
    const aclsparseComplex64* du, const aclsparseComplex64* x,
    int batchCount, int batchStride, size_t* bufferSizeInBytes);

aclsparseStatus_t aclsparseCgtsv2StridedBatch(
    aclsparseHandle_t handle, int m,
    const aclsparseComplex64* dl, const aclsparseComplex64* d,
    const aclsparseComplex64* du, aclsparseComplex64* x,
    int batchCount, int batchStride, void* workspace);
```

- 参数规格固定表（官方栏目，任务书 §2.4）：

| 参数 | 参数含义 | 数据类型 | 支持数据类型 | 约束 | 形状 |
|---|---|---|---|---|---|
| handle | 库上下文 | aclsparseHandle_t | — | 有效；绑定 stream 异步执行 | 标量 |
| m | 系统阶数 | int | — | ≥3，尺寸乘法无溢出 | 标量 |
| dl/d/du | 下/主/上对角线 | aclsparseComplex64* | complex64 | 只读；逐元素不变；端点零 | [(batchCount-1)*batchStride+m] |
| x | RHS（入）/解（出） | aclsparseComplex64* | complex64 | 原位覆盖；只写有效 m 位，填充区不变 | [(batchCount-1)*batchStride+m] |
| batchCount | 系统数 | int | — | >0 | 标量 |
| batchStride | 系统起始偏移 | int | — | ≥m（complex64 元素计） | 标量 |
| bufferSizeInBytes | workspace 查询输出 | host size_t* | — | 有效 host 地址 | 标量 |
| workspace | 求解临时区 | void* | — | 查询所得容量、128 字节对齐 | — |

### 数学公式
- 与精度 Golden（CPU complex128 独立三对角求解 + complex128 残差复核）同构：CR 前消后回代 / PCR 折半迭代均为三对角消元递推；复数除法用 Smith 缩放快路径。

# 需求分析（required）

## 需求描述
- 用 Ascend C（AIV 向量核）实现 complex64 固定跨度批量三对角无选主元求解，host 侧参数校验 + workspace 查询 + chunk 调度；精度 2^-13 混合容差（ATK 200+800 全过），性能 203 例 kernel 中位倍率 ≥0.3，NPU 额外内存峰值 ≤ max(16 MiB, 1.5×GPU)。

## 需求拆解（必须回答表）

| # | 必须回答 | 本算子结论 |
|---|---|---|
| 1 | 数学定义与可白嫖的代数量 | 三对角消元递推（CR/PCR 无选主元）；复数除法/递推原语整体复用 cgtsv_interleaved_batch；跨度布局与实数版 gtsv2_strided_batch 同构，仅数值通道换 complex64 |
| 2 | 接口原型 | 上节两声明；公共头纯新增 |
| 3 | 参数规格 | m≥3、batchCount>0、batchStride≥m；非法/溢出/空指针/未对齐 workspace 明确报错；系数与填充区不变 |
| 4 | 支持数据类型 | complex64（双 FP32 存储） |
| 5 | 目标芯片与 arch 映射 | Ascend 950PR/950DT → arch35（AIV 向量核） |
| 6 | 精度要求 | 实虚分量各 `abs(actual-golden) ≤ 2^-13 + 2^-13·|golden|` 比例 ≥0.99，最大有限绝对误差 ≤ max(1e-2, 32ULP)；NaN/Inf 分类逐点；奇异/不稳定输入单列，任务书 §3.2 |
| 7 | 性能预期 | 203 例 solve kernel 中位倍率 ≥0.3 逐例（GPU 基线同接口；P-001 86.3µs / P-002 38.9µs / P-003 28.4µs，§3.3） |
| 8 | 代码架构选型 + 可行性 | SIMT 每批一线程 grid-stride + CR 前消回代单 kernel；大批短系统走 PCR 折半（tiling 分支）；已排除：选主元路径（对标无选主元，§2.1）、host CPU 回退（明令禁止） |
| 9 | 评测来源 | ATK（精度两套）、msprof op_summary（203 例，warmup≥10、采样≥30 中位）、设备内存查询（内存） |

# 详细设计（required）

## 算子分析

### 数学公式
- CR（循环消元）：前扫消下对角 `w = dl[i]/d'[i-1]; d'[i] = d[i] - w·du[i-1]; b'[i] = b[i] - w·b'[i-1]`，回代 `x[i] = (b'[i] - du[i]·x[i+1])/d'[i]`；每批独立。
- PCR（并行循环消元）：折半归并系数与 RHS，log2(m) 轮，适合大批短系统按多批并行摊平串行深度。

### 支持数据类型
- complex64（real/imag 双 FP32）；GM 访问成员级 float 读写 + 64 位打包（uint64 单条搬运）。

### 支持形状
- `m≥3`、`batchCount≥1`、`batchStride≥m`；缓冲最小容量 `(batchCount-1)*batchStride+m`（元素），乘法与字节计算防溢出。
- 边界：m=3、batchCount=1、batchStride=m（无填充）与 batchStride>m（填充区保护）均入固定用例；不支持广播、多 RHS/每组、交错布局（明确拒绝）。

## 算子实现

### 实现方案

#### 总体架构与数据流
- 单变体 SIMT kernel（`gtsv2_strided_batch_kernel`），CR/PCR 由 tiling 按规模选择（长系统走 CR 逐批消元；大批短系统走 PCR 折半减串行深度），分支进 tiling key。
- 数据流：GM（dl/d/du/x 固定跨度）→ 寄存器（2 深预取环 + 行状态）→ workspace（chunk 内 d'/b' 暂存，L2 驻留）→ GM（x 原位写）。
- 发射几何：每线程一批，numBlocks=min(batchCount, AIV 核数)，grid-stride 兜底；CR 深度 O(m) 与长系统匹配，PCR 轮次 O(log m) 与短系统匹配。

#### host 侧设计
- **分核策略**：满核原则按 batchCount 均分；batchCount 小而 m 大时按 PCR 折半并行度调度多核。
- **数据分块和内存优化策略**：chunkBatch = min(batchCount, cap) 控 workspace ≤96 MiB（<112 MiB 上界、<L2），多 chunk 串行复用；workspace 仅存 d'/b'（m*chunkBatch 段 ×2），64 位打包搬运。
- **tilingkey 规划策略**：算法分支（CR/PCR）× 是否有填充（batchStride>m）编入 tiling key；跨度值进 tiling data。
- **数据检测**：handle/m/batchCount/batchStride/指针（INVALID_VALUE）→ 元素数与字节乘法溢出拒绝 → workspace 非空、128 字节对齐、容量不足 EXECUTION_FAILED；别名/非法 dtype/device/shape 拒绝；无设备全局同步；失败不静默。

#### kernel 侧设计
- CR 分支：前扫 2 深预取环（发起 i+2 行加载）+ Smith 快除法（1 次依赖除法，平方模长守卫）+ 增量索引；回代向下增量索引。
- PCR 分支：log2 轮折半，每轮整批系数/ RHS 归并（打打包访存），末轮直接回代。
- Workspace 布局表：

| 段 | 规模（complex64 × m*chunkBatch） | 用途 |
|---|---|---|
| wsD | 1 段 | 前扫 d′ 暂存（CR）/ 折半中间系数（PCR） |
| wsB | 1 段 | 旋转后 RHS 暂存 |

#### 性能优化要点（终态）
- 复用三对角先例实测有效项：2 深预取环（大 m 约 −13%）、复数除法快路径（约 −10%）、64 位打包访存、增量索引（约 −6~−21%）；stride 布局按批基址预计算消乘法寻址。
- 未采用路线：批间交织（寄存器溢出）、workspace 常驻 HBM（L2 命中更优）。实测数字由开发会话 S5 按 `results/perf_*.json` 回填，未实测前不预填。

## 支持硬件

| 支持的芯片版本 | 涉及 |
|---|---|
| Atlas A2 系列（ascend910b） | ✗（本任务不涉及） |
| Ascend 950PR / 950DT（arch35） | ✓（950PR 正式验收，任务书 §3.1） |

## 算子约束限制
- 无选主元：不承诺任意非奇异系统数值稳定；奇异/敏感矩阵单列报告（§2.1/§7）。
- 系数 dl/d/du 只读逐位不变；x 原位覆盖；填充区/保护区不变；重复调用前恢复相同 RHS。
- workspace 按查询字节数 + 128 字节对齐；同 handle stream 异步执行，无跨调用状态。

# 可维可测分析（required）

## 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
|---|---|---|
| 精度标准 | 2^-13 混合容差：atol=rtol=1.220703125e-4，pass_ratio≥0.99，max_err≤max(1e-2, 32×ULP)；complex64 real/imag 独立比对；NaN 位置/Inf 分类逐点；系数与填充区逐位不变 | 任务书 §3.2；opbase mixed_tolerance_standard |
| 精度流程 | ATK 固定 200 + 随机 800（seed/分布/SHA256 审计），CPU complex128 独立求解 Golden + complex128 残差复核 | 任务书 §3.2/§3.5 |
| 性能标准 | 逐例 solve kernel 中位倍率 ≥0.30（同接口 GPU 基线）；Event 同流参考 | 任务书 §3.3 |
| 内存标准 | NPU 额外峰值 ≤max(16 MiB, 1.5×GPU)；>500 MiB 时 1.5×GPU 或 workspace ≤112 MiB 且 ≤L2 路线；含 RHS 备份与内部临时 | 任务书 §3.4 |

## 测试概览
- 用例：ATK 固定 200（ACC-001 m=257/8 批 stride=272、ACC-002 m=4096/32 批长幂次、ACC-003 m=63/17 批 stride=80 填充保护）+ 随机 800；m=3/batchCount=1/stride 边界、端点零、原位更新、重复调用恢复、stream 异步单列专项。
- 性能口径：msprof op_summary，每次调用 solve kernel 全部求和、warmup ≥10 + 正式采样 ≥30 取中位；RHS 复位/生成/传输在计时外。
- 复现入口：task_submission/1 自验证步骤说明（ATK/msprof/内存逐条命令）。

## 兼容性分析
- 公共头纯新增两个声明（aclsparseComplex64 与枚举/状态码已存在）；不改既有声明，无 ABI 波及面。
- 与实数版 gtsv2_strided_batch、交错批 cgtsv_interleaved_batch 并存，布局语义（固定跨度 vs 交错）互不影响；stride 单位（complex64 元素）在接口文档明示。
- stream 异步语义与公共体系一致；重复调用安全（无跨调用可变状态），原地覆盖语义与 cuSPARSE 对齐。
