# aclsparseCgpsvInterleavedBatch 算子设计文档

# 需求背景（required）

## 需求来源
- 任务：12月社区任务-aclsparseCgpsvInterleavedBatch算子开发（950）（任务书 `aclsparseCgpsvInterleavedBatch_950_task_doc.md`）。
- 合入目标仓与目录：[ops-sparse](https://gitcode.com/cann/ops-sparse)，`sparse/gpsv_interleaved_batch/arch35/`（实现）+ `include/cann_ops_sparse.h`（公共声明）+ `test_cases/`（ATK 精度/性能工程）。
- 验收流程：ATK 官方精度两套（固定 200 + 随机 800，complex128 QR CPU Golden）+ 独立 203 例性能（同 algo GPU 基线）+ 内存判据；950PR 正式验收（任务书 §3.1）。

## 背景介绍

### 算子功能定位
- 一句话：求解 `batchCount` 个独立的 complex64 五对角线性方程组 `A^(b) x^(b) = rhs^(b)`，算法固定 QR（`algo=0`），解原地覆盖 RHS。
- 数学公式（每 batch 独立，i 为行号，b 为批号）：

  ```
  [ d[0]   du[0]  dw[0]                         ] [x[0]]   [rhs[0]]
  [ dl[1]  d[1]   du[1]  dw[1]                  ] [x[1]]   [rhs[1]]
  [ ds[2]  dl[2]  d[2]   du[2]  dw[2]           ] [ .. ] = [ ..   ]
  [          ...   dl[i]  d[i]  du[i]  dw[i]    ]
  [                     ds[m-2] dl[m-1] d[m-1]  ] [x[m-1]] [rhs[m-1]]

  GM 寻址（物理交错布局）：offset(i, b) = i*batchCount + b
  ```

- 端点约束：行 i 的分量所对应列 `i+offset` 超出 `[0,m)` 时该分量必须置零（`ds[0]=ds[1]=dw[m-1]=dw[m-2]=0` 等五条对角各按自身偏移处理）。

### 业界对标
- cuSPARSE `cusparseCgpsvInterleavedBatch` / `..._bufferSizeExt`（CUDA Toolkit 12.6.3），算法固定 QR（algo=0）。
- 语义差异点：错误经 aclsparseStatus_t 上报；workspace 查询返回 host `size_t`；系数指针沿对标可写声明但求解后必须逐位不变（系数不变式，任务书 §2.1）。

### 工程形态
- 工程模式：Host C API（aclsparseCgpsvInterleavedBatch + bufferSizeExt 查询）+ Ascend C kernel（AIV 向量核）。
- 代码落位：`sparse/gpsv_interleaved_batch/arch35/` 五件套（host / kernel / kernel.h / tiling_data.h）。
- 仓内近亲（已合入、直接复用结构）：`aclsparseSgpsvInterleavedBatch`（FP32 实数版，同 QR 算法与交错布局，host 校验/分块/自变体骨架来源）；`aclsparseCgtsvInterleavedBatch`（complex64 三对角交错批——**aclsparseComplex64 公共类型、复数 Smith 除法/QR Givens 旋转、64 位打包访存、2 深预取环均为已验证先例**）。

### 接口规格
- 公共头 `include/cann_ops_sparse.h` 新增两声明（任务书 §2.3 逐字签名；复用既有 aclsparseComplex64 / 状态码 / handle 体系）：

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

- 参数规格固定表（官方栏目，任务书 §2.4）：

| 参数 | 参数含义 | 数据类型 | 支持数据类型 | 约束 | 形状 |
|---|---|---|---|---|---|
| handle | 库句柄 | aclsparseHandle_t | — | 已初始化；无效返回错误且不启动 kernel | 标量 |
| algo | 算法选择 | int | 0（QR） | 非 0 明确拒绝，不静默替换 | 标量 |
| m | 每批方程阶数 | int | — | `1<=m`；尺寸乘法与字节计算无溢出 | 标量 |
| ds/dl/d/du/dw | 五条对角线（−2/−1/0/+1/+2） | aclsparseComplex64* | complex64 | 交错布局；端点分量置零；求解前后逐位不变 | [m*batchCount] |
| x | RHS（入）/解（出） | aclsparseComplex64* | complex64 | 原地覆盖；与系数缓冲不重叠别名 | [m*batchCount] |
| batchCount | 批数 | int | — | `1<=batchCount`；总元素数无溢出 | 标量 |
| pBufferSizeInBytes | 工作区查询输出 | host size_t* | — | 可写；返回所需字节数 | 标量 |
| pBuffer | 工作区 | void* | — | ≥查询值、128 字节对齐、不与输入输出重叠 | — |

### 数学公式
- 与精度 Golden（CPU complex128 QR）同构：设备端 QR 解与 complex128 高精度解在混合容差内一致（对角占优输入）；五对角带宽 2，Givens 旋转逐列消 ds/dl 两下对角，R 带宽 5，回代带宽 2。

# 需求分析（required）

## 需求描述
- 用 Ascend C（AIV 向量核）实现 complex64 五对角交错批 QR 求解，host 侧含参数校验（仅 algo=0）、workspace 查询与分块调度；精度 2^-13 混合容差（ATK 200+800 全过），性能 203 例 kernel 中位倍率 ≥0.3，内存 NPU 额外峰值 ≤ max(16 MiB, 1.5×GPU)。

## 需求拆解（必须回答表）

| # | 必须回答 | 本算子结论 |
|---|---|---|
| 1 | 数学定义与可白嫖的代数量 | 五对角 QR：列向 Givens 旋转逐列消两下对角；复数除法/模长整体复用 cgtsv_interleaved_batch 的快路径与 hypot 缩放；实数版 gpsv 的 QR 消元顺序与回代骨架复用 |
| 2 | 接口原型 | 上节两声明；公共头复用 aclsparseComplex64 与状态码，纯新增 |
| 3 | 参数规格 | 非法 algo（≠0）/m/batchCount<1/空指针/未对齐 workspace/尺寸溢出明确报错；系数逐位不变；RHS 原地 |
| 4 | 支持数据类型 | complex64（双 FP32 存储） |
| 5 | 目标芯片与 arch 映射 | Ascend 950PR/950DT → arch35（AIV 向量核） |
| 6 | 精度要求 | 实虚分量各 `atol=rtol=2^-13`、pass_ratio≥0.99、最大有限绝对误差 ≤ max(1e-2, 32ULP)；NaN 位置/Inf 分类逐点；特殊值与奇异输入单列诊断，任务书 §3.2 |
| 7 | 性能预期 | 203 例 solve kernel 中位倍率 ≥0.3 逐例（GPU 基线同 algo=0，§3.3；P-001 3118µs / P-002 12612µs / P-003 819µs） |
| 8 | 代码架构选型 + 可行性 | SIMT 每批一线程 grid-stride + 单 kernel QR 分支；串行链用预取环/快除法/打包访存破解（复用三对角先例）；已排除：展开稠密求解（存储/计算爆炸）、多算法分支（任务书仅收 algo=0）、host CPU 回退（明令禁止） |
| 9 | 评测来源 | ATK（精度两套）、msprof op_summary（性能 203 例，warmup≥10、采样≥30 中位）、设备内存查询（内存） |

# 详细设计（required）

## 算子分析

### 数学公式
- QR 逐批独立：对列 i 构造 Givens 旋转消去 `ds[i+2]`、`dl[i+1]`（次序：先以 d 对 ds、再以半消元后的主元对 dl），`cosine=|a|/norm`、`sine=conj(lower)·α/norm`（复数）；R 与填充带宽 5 的上带存储进 workspace；回代两遍（先消 dw 列再消 du 列）。
- Smith 复数除法快路径：分情况缩放（‖b‖² 有限非次正规时 `a·conj(b)/normSq`），开方/缩放用 hypot 语义，减少中间溢出（任务书 §2.1 点名）。

### 支持数据类型
- complex64（real/imag 双 FP32）；GM 访问成员级 float 读写 + 64 位打包（uint64 单条搬运，小端低 32 位 real）。

### 支持形状
- `m>=1`、`batchCount>=1`、`m*batchCount` 总元素数与 workspace 字节数无 I32/size_t 溢出；`m=1` 单行快路径（端点分量全零，`x=rhs/d`）；`m=3`、`batchCount=1` 边界入固定用例。
- 不支持：非交错布局、转置、分组独立尺寸、广播、多 RHS/每组（明确拒绝）。

## 算子实现

### 实现方案

#### 总体架构与数据流
- 单变体 SIMT kernel（`gpsv_interleaved_batch_kernel`），algo 编译期常量 0；tiling data 携带 m / batchCount / chunkBatch / batchOffset。
- 数据流：GM（ds/dl/d/du/dw/x 物理交错）→ 寄存器（2 深预取环 + 行状态窗）→ workspace（R 上带 + 填充，chunk 局部编号，L2 驻留）→ GM（x 原位写）。
- 发射几何：blockDim=向量核每核线程数，numBlocks=min(ceil(batchCount/每核批数), AIV 核数)，grid-stride 兜底；chunk 分块控 workspace。

#### host 侧设计
- **分核策略**：grid-stride，每线程一个 batch；核数上限运行时 AIV 核数。
- **数据分块和内存优化策略**：chunkBatch = min(batchCount, cap)，cap 使 workspace ≤96 MiB（<112 MiB 任务书上界、<L2 192 MiB 双约束），多 chunk 串行复用同一工作区；workspace 按 chunk 局部批号索引，消全局乘法寻址。
- **tilingkey �规划策略**：无多分支变体（algo=0 唯一），tiling data 直接带参。
- **数据检测**：handle/algo/m/batchCount/五系数与 x 指针（INVALID_VALUE）→ 尺寸与字节溢出 → pBuffer 非空与 128 字节对齐、容量不足 EXECUTION_FAILED；别名重叠拒绝；失败路径 clear-then-peek 不静默；接口内不加设备全局同步。

#### kernel 侧设计
- Init/Process 两阶段：CopyIn（五对角 + RHS 行窗）→ Compute（Givens 消元，平方模长选旋转、共享除数取倒数乘）→ CopyOut（x 原位，64 位打包）。
- Workspace 布局表（每 chunk）：

| 段 | 规模（complex64 × m*chunkBatch） | 用途 |
|---|---|---|
| wsR | 5 段（带宽 5 上带含填充） | R 因子行带 |
| wsB | 1 段 | 旋转后的 RHS |

- 流程（消元为例）：
  ```
  预读 row0/row1 五对角输入（64 位打包）
  for i = 0..m-1:
      取环寄存器值；环推移 + 发起 row i+2 预取
      两次 Givens（消 ds、dl）：cos/sin 用平方模长与倒数乘
      更新主元行（d/du/dw 与 rhs），写 R 带与 wsB
  回代：x[m-1]=wsB/d … 两级带状回代，x 原位写 GM
  ```

#### 性能优化要点（终态）
- 复用三对角先例的实测有效项：2 深预取环（大 m 例约 −13%）、复数除法快路径（约 −10%）、64 位打包访存、增量索引（约 −6~−21%）；五对角额外带宽 5 上带的 L2 驻留与单次写回。
- 未采用路线：多批交织（寄存器压力翻倍）、workspace 走 HBM 常驻（带存储超出 L2 时退化）。实测数字由开发会话 S5 按 `results/perf_*.json` 回填，未实测前不预填。

## 支持硬件

| 支持的芯片版本 | 涉及 |
|---|---|
| Atlas A2 系列（ascend910b） | ✗（本任务不涉及） |
| Ascend 950PR / 950DT（arch35） | ✓（950PR 正式验收，任务书 §3.1） |

## 算子约束限制
- 仅 `algo=0`（QR）；仅 complex64；仅交错布局（offset = i*batchCount + b），与 StridedBatch 形态不同。
- 系数五数组求解前后逐位不变；RHS 原地覆盖；重复调用前须还原 RHS（结果不依赖上次解）。
- workspace 必须按查询字节数 + 128 字节对齐；同 handle stream 异步执行，无跨调用状态。

# 可维可测分析（required）

## 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
|---|---|---|
| 精度标准 | 2^-13 混合容差：atol=rtol=1.220703125e-4，pass_ratio≥0.99，max_err≤max(1e-2, 32×ULP)；complex64 real/imag 独立比对；NaN 位置/Inf 分类逐点；系数逐位不变 | 任务书 §3.2；opbase mixed_tolerance_standard |
| 精度流程 | ATK 固定 200 + 随机 800（seed/分布审计），CPU complex128 QR Golden（不复用被测算法）；每 RHS 记录 complex128 残差与后向误差 | 任务书 §3.2/§3.5 |
| 性能标准 | 逐例 solve kernel 中位倍率 ≥0.30（同 algo GPU 基线）；Event 同流参考 | 任务书 §3.3 |
| 内存标准 | workspace ≤112 MiB 且 ≤L2（或 >500 MiB 时 1.5×GPU 路线）；NPU 额外峰值 ≤max(16 MiB, 1.5×GPU)；含 RHS 备份与内部临时 | 任务书 §3.4 |

## 测试概览
- 用例：ATK 固定 200（ACC-001 小规模非对称 / ACC-002 m=1023 长系统 16 批 / ACC-003 m=257 高批量尺度差异）+ 随机 800；`m=3/batchCount=1` 边界、尺寸与 workspace 溢出拒绝、错误 algo、未对齐 workspace、stream 并发隔离单列。
- 性能口径：msprof op_summary，每调用内 solve kernel 全部求和、warmup ≥10 + 正式采样 ≥30 取中位；RHS 恢复/生成/传输在计时区间外。
- 复现入口：task_submission/1 自验证步骤说明（ATK/msprof/内存逐条命令）。

## 兼容性分析
- 公共头纯新增两个声明（aclsparseComplex64、方向/状态码/枚举均已存在）；不改既有声明，无 ABI 波及面。
- 与实数版 `aclsparseSgpsvInterleavedBatch`（FP32）并存不冲突；QR 与其他数值路径不混标（§7）。
- stream 异步语义与公共体系一致；重复调用安全（无跨调用可变状态），原地覆盖语义与 cuSPARSE 对齐。
