# aclsparseCgtsvInterleavedBatch 算子设计文档

# 需求背景（required）

## 需求来源
- 任务：12月社区任务-aclsparseCgtsvInterleavedBatch算子开发（950）（cann-competitions 任务书 `aclsparseCgtsvInterleavedBatch_950_task_doc.md`）。
- 合入目标仓与目录：[ops-sparse](https://gitcode.com/cann/ops-sparse)，`sparse/cgtsv_interleaved_batch/arch35/`（实现）+ `include/cann_ops_sparse.h`（公共声明）+ `test/cgtsv_interleaved_batch/`（测试）。
- 验收流程：ATK 官方精度两套（固定 200 + 随机 800，complex128 CPU Golden）+ 独立 203 例性能（同 algo GPU 基线）+ 内存判据；950PR 正式验收（任务书 §3.1）。

## 背景介绍

### 算子功能定位
- 一句话：求解 `batchCount` 个独立的 complex64 三对角线性方程组，RHS 原位覆盖为解，`algo` 选择三种消元算法之一。
- 数学公式（每 batch 独立，i 为行号，b 为 batch 号）：

  ```
  [ d[0]  du[0]                    ] [x[0]]   [b[0]]
  [ dl[1] d[1]  du[1]              ] [x[1]]   [b[1]]
  [       dl[2] d[2]  ...          ] [ .. ] = [ .. ]
  [              ...   d[m-2] du[m-2]      ] [x[m-2]]   [b[m-2]]
  [             dl[m-1] d[m-1]     ] [x[m-1]] [b[m-1]]

  GM 寻址（物理交错布局）：offset(i, b) = i*batchCount + b
  ```

### 业界对标
- cuSPARSE `cusparseZgtsvInterleachedBatch`（algo 语义同源：0=无主元、1=部分选主元 LU、2=QR/旋转）。
- LAPACK `zgtsv`（LU 部分选主元）与 `gtsv2`（交错批形态）。
- 语义差异点：对标接口把 dl/d/du 声明为可写指针，但求解后必须逐元素不变（系数不变式，任务书 §2.1）；错误路径按 ACLSparse 返回码上报而非 LAPACK info。

### 工程形态
- 工程模式：Host C API（aclsparseCgtsvInterleavedBatch + bufferSizeExt 查询）+ SIMT Kernel（`asc_vf_call` 向量函数）。
- 代码落位：`sparse/cgtsv_interleaved_batch/arch35/` 五件套（host/kernel/kernel.h/tiling_data.h/complex_math.h）。
- 仓内近亲：`sparse/gtsv_interleaved_batch`（FP32 实数版，Thomas 结构与 grid-stride 骨架来源）；`sparse/cgtsv2`（复数 Smith 除法、选主元换行双 fill-in、__gm__ struct 成员级访问先例）。

### 接口规格
- 公共头 `include/cann_ops_sparse.h` 新增类型与两声明（任务书 §5 明确要求，已登记 contract 红线例外）：

  ```c
  typedef struct { float real; float imag; } aclsparseComplex64;

  aclsparseStatus_t aclsparseCgtsvInterleavedBatch_bufferSizeExt(
      aclsparseHandle_t handle, int algo, int m,
      aclsparseComplex64 *dl, aclsparseComplex64 *d, aclsparseComplex64 *du,
      aclsparseComplex64 *x, int batchCount, size_t *pBufferSizeInBytes);

  aclsparseStatus_t aclsparseCgtsvInterleavedBatch(
      aclsparseHandle_t handle, int algo, int m,
      aclsparseComplex64 *dl, aclsparseComplex64 *d, aclsparseComplex64 *du,
      aclsparseComplex64 *x, int batchCount, void *pBuffer);
  ```

- 参数规格固定表（官方栏目）：

| 参数 | 参数含义 | 数据类型 | 支持数据类型 | 约束 | 形状 |
|---|---|---|---|---|---|
| handle | 库句柄 | aclsparseHandle_t | — | 已初始化；NULL 返回 NOT_INITIALIZED | 标量 |
| algo | 算法选择 | int | 0/1/2 | 非 0/1/2 返回 INVALID_VALUE，不得静默替换 | 标量 |
| m | 每批方程数 | int | — | m≤0 返回 INVALID_VALUE；m=1 走单行快路径 | 标量 |
| dl | 下对角线 | aclsparseComplex64* | complex64 | 求解后逐元素不变；du[m-1] 不读 | 长度 m*batchCount |
| d | 主对角线 | aclsparseComplex64* | complex64 | 求解后逐元素不变 | 长度 m*batchCount |
| du | 上对角线 | aclsparseComplex64* | complex64 | 求解后逐元素不变 | 长度 m*batchCount |
| x | RHS（入）/解（出） | aclsparseComplex64* | complex64 | 原位覆盖；空指针 INVALID_VALUE | 长度 m*batchCount |
| batchCount | 批数 | int | — | ≤0 返回 INVALID_VALUE | 标量 |
| pBuffer | 工作区 | void* | — | ≥查询字节数，128 字节对齐；不足 EXECUTION_FAILED | bufferSizeExt 返回值 |

- 几何上限：m*batchCount ≤ INT32_MAX（int32 寻址域，溢出返回 INVALID_VALUE，任务书 §3.5 尺寸溢出专项）。

### 数学公式
- 与精度判定 Golden（任务包 `banded.py` complex128 QR）同构：三算法输出都必须与 QR 解在容差内一致（对角占优输入）。

# 需求分析（required）

## 需求描述
- 用 Ascend C SIMT（AIV 向量核）实现 complex64 交错批三对角求解三算法，host 侧含参数校验、workspace 查询与分块调度，精度 2^-13 混合容差（ATK 200+800 全过），性能 kernel 倍率 ≥0.3（203 例逐例），workspace ≤112MiB 且 ≤L2，NPU 额外峰值 ≤ max(16MiB, 1.5×GPU)。

## 需求拆解（必须回答表）

| # | 必须回答 | 本算子结论 |
|---|---|---|
| 1 | 数学定义与可白嫖的代数量 | 三对角消元递推；Thomas 前扫回代、LU 选主元换行双 fill-in、QR 列向 Givens；Smith 复数除法与 hypot 缩放模长可整体复用 cgtsv2 |
| 2 | 接口原型 | 见上节；公共头新增 aclsparseComplex64 + 两声明（任务书 §5） |
| 3 | 参数规格 | 非法 algo/m/batchCount/空指针返回对应错误码；dl/d/du 系数不变（§2.1） |
| 4 | 支持数据类型 | complex64（双 FP32 存储） |
| 5 | 目标芯片与 arch 映射 | Ascend 950PR/950DT → arch35（AIV 向量核，SIMT） |
| 6 | 精度要求 | 2^-13 混合容差（atol=rtol=1.2207e-4，pass_ratio≥0.99，max_err≤max(1e-2,32ULP)），任务书 §3.2 |
| 7 | 性能预期 | 203 例 kernel 中位数倍率 ≥0.3 逐例 + 均值 ≥0.3（§3.3）；实测 203/203，均值 0.569 |
| 8 | 代码架构选型 + 可行性 | SIMT 每批一线程 grid-stride + 单 kernel 三算法分支；串行链性能用预取环/快除法/打包访存/增量索引破解（见详细设计）；已排除：K 路交织（寄存器溢出慢 5-6×）、Cube 通道（无矩阵结构可乘） |
| 9 | 评测来源 | ATK 26.11.11（精度两套）、msprof op_summary（性能 203 例）、torch.npu.mem_get_info（内存） |

# 详细设计（required）

## 算子分析

### 数学公式
- 三算法逐 batch 独立求解（ algo 不得静默替换，任务书 §2.3）：
  - **algo=0 Thomas**：前扫 `w=dl[i]/d'[i-1]; d'[i]=d[i]-w*du[i-1]; b'[i]=b[i]-w*b'[i-1]`，回代 `x[i]=(b'[i]-du[i]*x[i+1])/d'[i]`。
  - **algo=1 部分选主元 LU**：`|pivot|≥|dl|` 平局不换；换行时行 i-1 与 i 互换并产生第二上对角 fill-in（带宽 2 的 U）；回代带宽 2。
  - **algo=2 QR**：列向 Givens 旋转逐列消下对角，cosine=|a|/norm（实数）、sine=α·conj(lower)/norm（复数）；R 带宽 3，回代带宽 2；与 CPU Golden 逐行同构。

### 支持数据类型
- complex64（real/imag 双 FP32）。GM 访问用成员级 float 读写 + 64 位打包（uint64 单条搬运，小端低 32 位 real）。

### 支持形状
- m ≥ 1、batchCount ≥ 1、m*batchCount ≤ INT32_MAX；m=1 单行快路径 `x=b/d`；du[m-1] 不读（用户约束）。
- 奇异输入无守卫：IEEE-754 除零产生 Inf/NaN 作为信号（§3.2 单列诊断口径）。

## 算子实现

### 实现方案

#### 总体架构与数据流
- 单变体 SIMT kernel（`cgtsv_interleaved_batch_kernel`），algo 在 kernel 内 switch 分派到三个求解函数；无需 TilingKey 多分支。
- 数据流：GM（dl/d/du/x 物理交错）→ 寄存器（2 深预取环 + 行状态）→ workspace（chunk 局部编号，L2 驻留）→ GM（x 原位写）。
- 发射几何：blockDim=64（kCgtsvBatchPerBlock），numBlocks = min(ceil(n/64), AIV 核数)，grid-stride 兜底；chunk 分块控 workspace。

#### host 侧设计
- **分核策略**：grid-stride，每线程一个 batch；核数上限 AIV 核数（运行时 GetAivCoreCount）。
- **数据分块与内存优化**：chunkBatch = min(batchCount, cap)，cap 使 workspace ≤96MiB（<112MiB 任务书上界，<192MiB L2）；workspace 按 chunk 局部编号（wsIdx = row*chunkBatch + local），多 chunk 串行复用同一工作区。
- **TilingKey**：无（单变体，tiling 只带 m/batchCount/algo/batchOffset/chunkBatch）。
- **数据检测**（§2.4 顺序）：handle/algo/m/batchCount/指针（INVALID_VALUE）→ 尺寸溢出（INVALID_VALUE）→ workspace 查询与 128 字节对齐（用户侧责任，host 校验 pBuffer 非空）；下发失败 clear-then-launch-then-peek 不静默（对齐 ops-solver #361/#366 口径）。

#### kernel 侧设计
- 三求解函数（Thomas/LU/QR）+ m=1 快路径；前扫 2 深预取环（循环体内发起 row i+2 加载）；LU 平方选主元（|a|≥|b| ⟺ |a|²≥|b|²）；QR 旋转共享除数取倒数乘。
- Workspace 布局表：

| algo | 段布局（m*chunkBatch 个 complex64 × N 段） | 用途 |
|---|---|---|
| 0 | ws（1 段） | d' 前扫暂存 |
| 1 | wsD \| wsDu \| wsDu2（3 段） | U 三对角 + 换行 fill-in |
| 2 | wsR \| wsRu \| wsRu2（3 段） | R 带状存储 |

- 流程（前扫为例）：
  ```
  预读 row1/row2 输入（64 位打包加载）
  for i = 1..m-1:
      取环寄存器值（row i 输入）
      环推移 + 发起 row i+2 预取（增量索引）
      选主元/除法（快路径：‖b‖² 有限非次正规时 a·conj(b)/normSq）
      SubProduct 递推 → 写 ws/x（64 位打包存储）
  回代（增量索引向下）
  ```

#### 性能优化要点（终态）
- 优化项→效果（msprof 定版，204 例 TC_PF 口径，S5 冲刺实测）：

| 优化项 | 效果 |
|---|---|
| 增量索引（消逐行乘加寻址） | m=31 例 -21%、m=63/b=64 -12%、m=257/b=17 -6% |
| 复数除法快路径（1 次依赖除法） | m=511/b=8 -11%、m=127/b=17 -9% |
| 64 位打包访存（Thomas/LU，GM 侧） | 访存指令 16→8 每行（小 m 例指令受限侧收益） |
| 2 深预取环 | 大 m 例 -13%（m=4096 5861→5072us） |
| 平方选主元 + QR 倒数乘 | 省 2 次模长（sqrt+div）；QR 除法数 14→8 |
| **合计** | 20 个 0.24-0.30 不达标例全过线；均值 0.482→0.569，203/203 |

- 未采用路线（实测否决）：K=4 交织（寄存器溢出慢 5-6×）、宽守卫快除法（慢 10-14%）、QR 64 位打包（WS 走 L2，慢 +18%）、部分空块拆核（b=17 慢 +39%）。

## 支持硬件

| 支持的芯片版本 | 涉及 |
|---|---|
| Atlas A2 系列（ascend910b） | ✗（本任务不涉及） |
| Ascend 950PR / 950DT（arch35） | ✓（950PR 正式验收，任务书 §3.1） |

## 算子约束限制
- 仅 complex64；交错布局（offset = row*batchCount + batch），与 StridedBatch 不同（§7）。
- Thomas 无主元，不承诺任意矩阵稳定（§7）；LU/QR 性能基线须匹配算法值（§7）。
- workspace 必须按查询字节数 + 128 字节对齐；algo 不得静默替换。
- stream 异步语义：与 handle 的 stream 一致下发；重复调用安全（无跨调用状态）。

# 可维可测分析（required）

## 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
|---|---|---|
| 精度标准 | 2^-13 混合容差：atol=rtol=1.220703125e-4，pass_ratio≥0.99，max_err≤max(1e-2, 32×ULP)；complex64 real/imag 独立比对；NaN mask/Inf 符号逐点相等 | 任务书 §3.2；opbase mixed_tolerance_standard |
| 精度流程 | ATK 固定 200 + 随机 800（seed/分布审计），CPU complex128 QR Golden；实测 1000/1000 | 任务书 §3.2/§4；results/acc_*.json |
| 性能标准 | 逐例 kernel 中位数倍率 ≥0.30 且均值 ≥0.30（同 algo GPU 基线）；实测 203/203，均值 0.569 | 任务书 §3.3；results/perf_*.json |
| 内存标准 | workspace ≤112MiB 且 ≤L2；NPU 额外峰值 ≤max(16MiB, 1.5×GPU)；实测最大 8MiB | 任务书 §3.4；results/mem_*.json |

## 测试概览
- 用例分类：仓内 CSV 236 例（L0 功能边界 / L1 常规 / L2 特殊值 / L3 非法枚举；33 精度 + 21 负向 + 203 TC_PF 性能参数化）；ATK 固定 200（ordinary 160/special 32/invalid 8）+ 随机 800。
- 性能口径：msprof op_summary kernel 序位归因（每例 warmup 10 + 采样 30，aclrtMemcpy 复位不混入 kernel 口径）。
- 复现入口：交付件 03 `1 自验证步骤说明.md`（ATK/msprof/mem_measure 逐条命令）。

## 兼容性分析
- 新增公共类型 `aclsparseComplex64`（real/imag 成员名与仓内 `aclsparseComplex{x,y}` 并存但互不影响）与两个新声明；不改既有声明，无波及面（任务书 §5 明确要求新增，contract include_exception_list 已登记）。
- 多次调用 / stream 并发：kernel 无跨调用可变状态；RHS 原位更新语义与 cuSPARSE 对齐。
- 唯一公共文件改动：include/cann_ops_sparse.h 纯新增（提交 diff 可核）。
