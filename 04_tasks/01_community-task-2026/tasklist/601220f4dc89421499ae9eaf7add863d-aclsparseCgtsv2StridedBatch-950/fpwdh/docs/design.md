# aclsparseCgtsv2StridedBatch 算子设计文档（Ascend 950 / arch35）

## 1 需求背景（required）

### 1.1 需求来源

- 任务名：12月社区任务-aclsparseCgtsv2StridedBatch算子开发(950)
- 任务包：`601220f4dc89421499ae9eaf7add863d.zip`；任务书：`aclsparseCgtsv2StridedBatch_950_task_doc.md`
- 目标代码仓：[cann/ops-sparse](https://gitcode.com/cann/ops-sparse)，实现目录 `sparse/gtsv2_strided_batch/arch35/`（C 前缀入口），测试目录 `test/gtsv2_strided_batch/`；贡献指南：[CONTRIBUTING.md](https://gitcode.com/cann/ops-sparse/blob/master/CONTRIBUTING.md)
- 验收指标原文摘录（任务书 §3）：
  - 精度：「每个分量满足 `abs(actual-golden) <= 2^-13 + 2^-13*abs(golden)` 的比例须达到 0.99，且最大有限绝对误差不超过 `max(1e-2,32*ULP(g_low))`」；用例为「ATK 固定 200 条用例和验收现场 ATK 生成的随机 800 条用例」，内嵌 ACC-001/002/003 三场景；golden 为「独立 complex128 三对角求解和 complex128 残差复核」。
  - 性能：「每个性能 case 主要验收要求为 GPU Kernel 中位耗时 / NPU Kernel 中位耗时 >=0.3，逐例验收」；「至少预热10次、采样30次」；冻结清单 203 例（`test_cases/official_performance.json`）；「Kernel 是性能主指标，CUDA Event仅作参考」。
  - 内存：「NPU 额外峰值须不超过 `max(16 MiB, 1.5 × 相同测量范围 GPU 额外峰值)`」；I/O 超 500 MiB（524,288,000 B）时另须满足峰值比例路线或工作区路线（工作区 ≤ min(112 MiB, 设备 L2 查询值)）。
  - 环境：950PR 正式验收、950DT 须正常运行；L2 参考 112 MiB（117,440,512 B），报告附 `ACL_DEV_ATTR_L2_CACHE_SIZE` 查询原始字节数；ATK 从 [AscendTest/ATK](https://gitcode.com/AscendTest/ATK) 发布仓安装最新 wheel。

### 1.2 背景介绍

批量三对角求解 `A^(i)·X^(i) = B^(i)`（i = 0..batchCount-1），三条对角线 dl/d/du 与右端项 x 均按固定元素跨度 batchStride 顺序存放；x 原位覆盖为解。对标 cuSPARSE（CUDA Toolkit 12.6.3）`cusparseCgtsv2StridedBatch_bufferSizeExt` 与 `cusparseCgtsv2StridedBatch`，无选主元，对标算法为循环消元（CR）/并行循环消元（PCR）。固定跨度布局服务网格线扫描、隐式时间推进与科学机器学习物理求解模块的批处理缓冲复用（任务书 §1.1）。

### 1.3 同族实现现状分析（仓内源码 1:1 对齐）

| 仓内已有实现 | 路径（master） | 算法/精度 | 本任务可复用点 | 缺口 |
| --- | --- | --- | --- | --- |
| aclsparseSgtsv2StridedBatch | `sparse/gtsv2_strided_batch/arch35/gtsv2_strided_batch_{host.cpp,kernel.cpp,kernel.h,tiling_data.h}` | 紧凑化 CR，SIMD 向量（Div/Mul/Sub），FP32；纯 UB 路径 m≤2048 + 外层 GM 分块 CR | CR 逐层归约/回代结构、紧凑化布局、save 区组织、host 校验与 workspace 契约、分核循环 | 仅 S 前缀；README 多精度表 C=不支持；batchStride 要求 mod8 且 ≥alignedM（本任务须放宽，见 §2.3） |
| aclsparseCgtsv2 | `sparse/cgtsv2/arch35/cgtsv2_{host.cpp,kernel.cpp,kernel.h}`、`cgtsv2_workspace.h`；arch22 同族 | complex64，SIMT 标量复数递推（含 IEEE 语义复除原语 Divide/SubProduct） | 复数除法的 IEEE 特殊值语义（实/虚轴除数分支、非有限传播）、complex64 布局 static_assert、workspace 对齐校验 | 非批量、行串行结构不满足本任务性能门禁 |
| aclsparseSgtsv2Nopivot | `sparse/gtsv2_nopivot/arch35/` | FP32 Thomas 无选主元，列并行 | 无选主元契约措辞、错误码顺序（HANDLE_IS_NULLPTR/INVALID_VALUE/INTERNAL_ERROR/EXECUTION_FAILED） | 仅 FP32、Thomas 行串行 |
| 公共复数类型 | `include/cann_ops_sparse.h`（L215 注释：Cgtsv2 复用既有 public complex64 类型） | `aclsparseComplex_t { float real; float imag; }`，8B | 类型布局与 ABI | 任务书命名 `aclsparseComplex64` 尚未定义（本任务以 typedef 别名补齐，只增不改） |

结论：本任务 = 「S 版 StridedBatch 的紧凑 CR SIMD 结构」×「Cgtsv2 的 complex64 语义与复除原语」×「无选主元契约」的组合补齐，属仓内同族达标先例的忠实移植 + 复数化扩展，不从零发明算法。

## 2 需求分析（required）

### 2.1 需求描述

使用 Ascend C 在昇腾 950（arch35）实现 complex64 批量三对角求解的 ops-sparse 公共 C 接口（任务书 §2.3 两个函数原型逐字采用），含 host 参数校验、workspace 查询、kernel 调度、公共头与导出符号、UT/ST 与说明文档；精度/性能/内存按 §1.1 摘录门禁验收。

### 2.2 需求拆解与设计落点

| 编号 | 需求（任务书条款） | 设计落点 |
| --- | --- | --- |
| R01 | complex64 双 FP32 存储、读写及所用复除原语；最小 Kernel、独立 Golden、运行日志 | §3.1 dtype 表、§3.2.2 复除原语、§4.1 |
| R02 | m≥3、batchCount>0、batchStride≥m（complex64 元素计）；第 i 系统起点 base+i*batchStride | §3.2.1 校验顺序 2–4、§3.1 布局 |
| R03 | 每系统 dl[0]=0、du[m-1]=0；正式输入有限、非奇异、数值稳定 | §3.4 约束（调用方保证）+ §3.2.2 guard 中性值 |
| R04 | 不交换主元；对标 CR/PCR；奇异/不稳定输入单独报告 | §3.2.2 紧凑 CR（无主元比较）、§4.1 诊断族单列 |
| R05 | x 原位覆盖；stride>m 只写有效 m 元素、填充区保持；dl/d/du 逐元素不变；重复运行前恢复相同 RHS | §3.2.2 CopyOut 掩码回写、§4.4 保护校验 |
| R06 | stream 绑定、异步、溢出、别名、非法 dtype/设备/shape、空指针、workspace 不足、资源失败 | §3.2.1 校验顺序与错误码表、§4.4 负向矩阵 |
| R07 | workspace 按查询分配、128B 对齐；查询保持输入不变 | §3.2.1 workspace 公式与契约 |
| R08 | ATK 固定 200 + 随机 800 + ACC 三场景；混合容差复数分量判定；系数/填充区核验 | §4.1 |
| R09 | 203 例逐例 GPU/NPU Kernel 中位比 ≥0.3；10 预热 30 采样；Event 仅参考 | §4.2 |
| R10 | 额外峰值 ≤max(16MiB, 1.5×GPU 额外峰值)；>500MiB 走峰值比例或工作区路线 | §3.2.1 slotCap 设计、§4.3 |
| R11 | UT/ST、调用文档、复现说明、原始日志与哈希 | §4.4、§4.5 |
| R12 | 950PR 与 950DT 正常运行；950PR 正式验收 | §3.3 |

### 2.3 任务书歧义与口径冻结表

声明：以下口径为本文设计采用口径，**不声称已获得任务方解释**；与测试包事实冲突时以测试包可执行事实为准并回改本表。

| # | 差异 | 依据与采用口径 |
| --- | --- | --- |
| 1 | batchStride 对齐：上游 S 版要求 `stride mod 8 == 0 且 ≥ alignedM`；任务书仅 `stride ≥ m`；ATK 用例 stride = m + {0,1,7,16}（含非 8 倍数） | 采用任务书：接受任意 `stride ≥ m`。kernel 以 DataCopyPad 处理非 32B 对齐 GM 起点 + guard 元素防跨批读越界；不向调用方附加 mod8 约束 |
| 2 | m 上界：任务书未给 | 沿用 S 版 int32 stride 契约天花板 m ≤ 2^30，超出返回 NOT_SUPPORTED；验收规模（含 m=65536 内存示例）在界内 |
| 3 | batchCount=0：任务书 batchCount>0；S 版 =0 早退 SUCCESS | 本算子 =0 早退 SUCCESS、查询写 0（与 S 版兼容）；验收与负向用例按任务书 >0 口径，=0 不作非法 |
| 4 | ATK spec 含 algo 字段；任务书接口无 algo 参数 | 接口逐字采用任务书 §2.3（无 algo）；适配层忽略 spec.algo |
| 5 | 任务书公共类型名 aclsparseComplex64；仓内既有 aclsparseComplex_t | 公共头**只增** `typedef aclsparseComplex_t aclsparseComplex64;` 与两函数声明；布局 static_assert（8B、偏移 0/4）不变 |
| 6 | workspace 必要性：纯 UB 路径是否需要 pBuffer | 查询返回 0 时 pBuffer 可为 nullptr（S 版契约）；查询 >0 时必须非空、128B 对齐、容量 ≥ 查询值（裸指针容量不可自动校验，见 §3.4） |
| 7 | 奇异/非有限输入判定 | 与测试包 banded.py 一致：nan_rhs/inf_rhs/singular 族 batch0 为 diagnostic_only（分类证据单列），其余 batch 仍与 CPU Golden 比较；signed_zero 族为良定义用例逐点核对 |
| 8 | 性能计时口径 | Kernel 为主：单次调用汇总其全部求解 device kernel，≥30 次正式调用取中位；Event 同步采集仅参考；数据生成/传输/查询/分配/RHS 复位在计时外 |

### 2.4 外部组件依赖与内部适配模块

| 类别 | 项 | 口径 |
| --- | --- | --- |
| 外部依赖 | CANN runtime（aclrtMalloc/Memcpy/Stream/launch）、Ascend C 编译器（bisheng，arch35 SIMD） | 已适配，版本随验收环境记录 |
| 外部依赖 | ATK wheel（AscendTest/ATK 最新发布）、NumPy/PyTorch/torch_npu（验收适配层与采集脚本） | 仅测试/验收链路依赖，算子库本体不依赖 |
| 外部依赖 | GPU 侧 CUDA 12.6.3 cuSPARSE（标杆采集） | 仅标杆侧，NPU 交付不依赖 |
| 内部适配 | ops-sparse 公共 handle/stream（aclsparseCreate/SetStream）、公共复数类型 aclsparseComplex_t | 复用既有，不新建上下文 |
| 内部适配 | `sparse/CMakeLists.txt` 自动收集 + `cmake/test.cmake` 的 ops_sparse_add_gtest_tests（arch35） | 复用既有注册封装，根 CMake 零特判 |
| 内部适配 | 验收适配层（DECEMBER_NPU_ADAPTER 模块，execute/prepare 契约） | 新增于私仓/测试目录，不入公共 PR 主体 |
| 不新增 | 无新增第三方库、无新增外部服务 | — |

## 3 详细设计（required）

### 3.1 算子分析

#### 数学公式

三对角系统逐层紧凑循环消元（CR，无选主元）。设第 k 层活跃方程下标集合为 S_k（S_0 = 全部 m 行，逐层取奇数位紧凑化），对 i ∈ S_k 的归约（复数运算）：

```
aL = dl[i] / d[i-1]          aR = du[i] / d[i+1]
d'[i]  = d[i]  - aL*du[i-1] - aR*dl[i+1]
x'[i]  = x[i]  - aL*x[i-1]  - aR*x[i+1]
dl'[i] = -aL*dl[i-1]         du'[i] = -aR*du[i+1]
```

边界（i-1 或 i+1 越出有效区）以 guard 中性值代入（d_guard=1、dl_guard=du_guard=0、x_guard=0），使边界归约退化为恒等。归约至活跃数 ≤ 基阈值后直接求解 `x = x'/d'`，再逐层反向回代展开：

```
x[i] = ( x'[i] - du'[i]*x[i+1] - dl'[i]*x[i-1] ) / d'[i]
```

回代所需各层系数存于 save 区（UB 或 GM workspace）。总层数 L = ⌈log₂(m_pad)⌉，m_pad = 2^⌈log₂(m)⌉。

#### 支持数据类型

| 项 | 口径 |
| --- | --- |
| 存储 dtype | complex64 = 两个 float32（real 偏移 0、imag 偏移 4，共 8B），公共头 static_assert 验证 |
| 计算 dtype | float32 分量 SoA（UB 内实部/虚部分离为独立 float 向量），SIMD 向量 Mul/Add/Sub/Div |
| 高精度提升 | arch35 AIV 禁 float64；若精度画像需要补偿，采用 float-float（Dekker two-prod + Knuth two-sum）纯 fp32 模拟（预留开关，默认关闭） |
| 特殊值 | plain fp32 分量 IEEE 语义自然传播（0×Inf=NaN、Inf−Inf=NaN 等），不做扩展归一化改写，保证诊断族分类可复现 |

#### 支持形状与布局

strided batch 一维物理布局（complex64 元素计）：

```
dl/d/du/x 各自: [ batch0 有效 m | padding stride-m | batch1 有效 m | padding ... ]
第 i 系统起点 = base + i*batchStride；缓冲最小容量 = (batchCount-1)*batchStride + m 元素
padding 哨兵（验收构造为 19.25-7.5i）必须逐字节保持；系数数组只读
```

支持 m≥3 任意整数（幂次/非幂次）、batchCount≥1、stride≥m（含 stride=m 与 stride>m、含非 8 倍数 stride）。不支持广播（本算子无广播语义）；不支持非 strided 布局（interleaved 布局属 cgtsv_interleaved_batch 另任务）。

### 3.2 算子实现

#### 3.2.1 host 侧设计

**校验顺序（单列；多种非法参数同时存在时以此顺序为准）**：

1. handle == nullptr → `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`
2. m < 3 → `ACL_SPARSE_STATUS_INVALID_VALUE`；m > 2^30 → `ACL_SPARSE_STATUS_NOT_SUPPORTED`
3. batchCount < 0 → `ACL_SPARSE_STATUS_INVALID_VALUE`
4. batchStride < m → `ACL_SPARSE_STATUS_INVALID_VALUE`
5. dl/d/du/x 任一 nullptr → `ACL_SPARSE_STATUS_INVALID_VALUE`
6. 查询接口 bufferSizeInBytes == nullptr → `ACL_SPARSE_STATUS_INVALID_VALUE`
7. 容量溢出检查：以 int64 计算 `(batchCount-1)*batchStride + m` 及 ×8 字节数，越出 size_t/int32 表达 → `ACL_SPARSE_STATUS_INVALID_VALUE`
8. batchCount == 0 → 早退 `ACL_SPARSE_STATUS_SUCCESS`（查询写 0，不下发 kernel）
9. workspace 契约：查询值 >0 时 pBuffer == nullptr 或地址 mod 128 ≠ 0 → `ACL_SPARSE_STATUS_INVALID_VALUE`；容量 ≥ 查询值由调用方保证（裸指针不携带容量，**不声称可自动校验**，§4.4 以适配层/内存检查器证明拒绝路径）
10. 平台资源（AIV 核数/UB/L2）查询失败 → `ACL_SPARSE_STATUS_INTERNAL_ERROR`；kernel 下发失败 → `ACL_SPARSE_STATUS_EXECUTION_FAILED`

查询接口与执行接口共用 1–7 校验；查询接口不校验 pBuffer（不接收），且**不修改任何输入**。

**tiling 与分核**：

- m_pad = 2^⌈log₂(m)⌉；alignedM = ceil(m_pad/8)*8（UB 内 DataCopy 32B 对齐窗口）。
- batch-group 宽度 G：由 UB 预算反推 `G = clamp(floor(UB_avail / W_sys(m_pad)), 1, 32)`，W_sys 为单系统 CR 工作集（§3.2.3）；G 个 batch 的同层数组在 UB 内连续拼接，向量 lanes 跨 G 段，段内邻居偏移统一、段边界 guard 隔离。
- groups = ceil(batchCount/G)；blockNum = min(AIV 核数（平台查询）, groups)；每核以 grid-stride 循环处理自己的 group 序列（余数 group 前置分配，核间均衡）。
- tilingkey：0 = 纯 UB 路径（W_sys(m_pad)×G ≤ UB 预算且 m_pad ≤ M_UB）；1 = 外层 GM 分块 CR 路径。M_UB 初值 2048（与上游 S 版一致的安全阈），m_pad ≤ 4096 的扩阈为拟实施项（§3.2.4）。

**workspace 公式（GM 路径，complex64）**：

```
S_A = align8(m_pad) + 8;  S_B = align8(m_pad/2) + 8        （complex64 元素计）
perSlot = 4*(S_A + S_B)*8 + 4*(m_pad - 2048)*8             （字节；两层活区 + 逐层 save 区）
W_cap   = min(16 MiB, L2 查询值)                            （内存门禁反推的上界）
slots   = min(batchCount, floor(W_cap / perSlot))
bufferSize = align128(slots * perSlot)
```

- 纯 UB 路径 bufferSize = 0。
- slots < batchCount 时 kernel 以 slot 轮转波次处理全部 batch（波间无数据依赖，RHS 原位语义不受影响）；**workspace 上界与 batchCount、m 无关地受 W_cap 约束**，满足 §4.3 额外峰值门禁与工作区路线。
- 查询与执行使用同一公式与同一 slot 划分；每 slot 按 batch 隔离私有，杜绝多核共享写竞争（同族历史静默错误教训）。
- 数值示例（设计估算，非实测）：m=4096（m_pad=4096）perSlot = 4*(4104+2056)*8 + 4*2048*8 = 262,656 B；W_cap=16 MiB 时 slots=64。m=65536 时 perSlot ≈ 4.2 MiB，slots=3。

**tiling 数据结构**（`cgtsv2_strided_batch_tiling_data.h` 新增，字段全 int32/uint32 值初始化）：m、mPad、alignedM、batchCount、batchStride、G、groups、blockNum、numLayers、outerLevels、useGmWorkspace、slots、perSlotBytes、saveBufSize。

#### 3.2.2 kernel 侧设计

流程：Init → CopyIn → CR 正向归约（L 层）→ 基层求解 → 反向回代（L 层）→ CopyOut。

```mermaid
flowchart TD
  A[Init: 读 tiling, 分配 UB buffer / GM slot 指针] --> B[CopyIn: 逐 batch DataCopyPad GM→UB<br/>非对齐 stride 安全, blockLen≤16384B 分块<br/>deinterleave → real/imag SoA, 填 guard 中性值]
  B --> C{useGmWorkspace?}
  C -- 0 纯UB --> D[UB 内 CR 正向 L 层<br/>向量 lanes 跨 G 段紧凑化]
  C -- 1 GM路径 --> E[外层 K=L-11 层: GM slot 内按 tile 归约<br/>活区乒乓 + save 区落 GM]
  E --> F[归约至 2048 搬入 UB, 内层 11 层 CR]
  D --> G[基层求解 x = x'/d']
  F --> G
  G --> H[反向回代逐层展开<br/>GM 路径逆序读 save 区]
  H --> I[CopyOut: interleave 回写仅有效 m 位置<br/>padding/保护区零写; 系数数组零写]
```

- **CopyIn**：每 batch 起点 base+i*stride（8B 对齐、未必 32B 对齐）用 DataCopyPad 搬入（GM 非对齐安全），单次 blockLen ≤ 16384B 分块；UB 内 deinterleave 为 SoA；越界窗口以 guard 中性值填充（不读相邻 batch 有效数据入计算路径）。
- **复除原语**：CR 所需 `u/v` 以倒数乘实现：`recip(v) = conj(v) / (|v|²)`（向量 Mul/Add/Div），再 `u*recip(v)`；对非有限输入保持 plain IEEE 分量运算的传播语义（不引入 Smith 分支改写在向量主路径；标量校验/诊断路径可复用 cgtsv2 的 IEEE 分支复除作对照）。除零（奇异）自然产生 Inf/NaN，不做主元保护（R04）。
- **紧凑化与段隔离**：奇数位归约结果紧凑到前半连续区（上游 S 版同构）；G 段拼接布局下邻居索引 = 段基 + 段内偏移，段边界 guard 保证批间无串扰。
- **CopyOut**：仅回写每 batch 前 m 个有效元素（interleave），stride>m 的填充区与缓冲保护区**零写**；dl/d/du 全程只读。回写用 DataCopyPad 掩码/分段 m 长度，避免整 stride 回写覆盖 padding。
- **stream/异步**：kernel 下发绑定 handle 当前 stream；host 不做隐式同步；验收适配层在读取前同步（契约 §4.4）。
- **确定性**：固定归约次序、无选主元、无跨核原子累加；同输入复跑 bitwise 一致（UT 断言）。
- **GM 外层 CR**：外层每层以 tile（≤UB  staging 容量）流式读活区、写下一层活区与 save 区；slot 私有；内层 11 层与纯 UB 路径同构；回代逆序读 save。外层 tile 尺寸由 UB staging 预算反推，不硬编码。

#### 3.2.3 UB 预算表（设计估算，真机以 GetCoreMemSize(UB) 复核）

arch35 每 AIV 软件可用 UB = 248 KB（CANN 平台配置口径；白皮书标称 512 KB/AI Core 为双 bank 总量，不作预算依据）；SIMD 主路径不占用 SIMT dcache 预留。预算公式：

```
W_sys(m_pad) = 4*(m_pad + m_pad/2)*8          （活区 + 半层紧凑区, 4 数组 complex64）
             + 4*(m_pad/2)*8                  （归约临时 k/t, 复用后计一半）
             + 4*(m_pad)*8                    （save 区几何和 ≈ 全层系数）
             + staging + guard + offset       （tile staging 4*tile*8*BUFFER_NUM + 常量）
W_ub(m,G) = G * W_sys(m_pad) + 公共 staging
约束: W_ub ≤ GetCoreMemSize(UB) - reserve（reserve 含 guard/offset/对齐余量）
```

| 场景 | m_pad | G | W_ub 估算 | 路径 |
| --- | --- | --- | --- | --- |
| 大批短系统 P-003 | 128 | 32 | ≈ 32*(4*192*8 + 4*64*8 + 4*128*8) + staging ≈ 128 KiB + staging | 纯 UB |
| 代表 ACC-001 | 512 | 8 | ≈ 8*(4*768*8 + 4*256*8 + 4*512*8) + staging ≈ 128 KiB + staging | 纯 UB |
| 大系统 P-001 | 4096 | 1 | ≈ 4*6144*8 + 4*2048*8 + 4*4096*8 + staging ≈ 224 KiB + staging | 纯 UB（扩阈拟实施）/ 否则 GM |
| 内存示例 m=65536 | 65536 | 1 | 超 UB | GM 外层 CR + slotCap |

staging tile 取 ≤ 8 KiB/数组（BUFFER_NUM=1）时上述场景均留 ≥ 24 KiB 余量；**若真机 InitBuffer 失败或 GetCoreMemSize 返回更小值，自动降 G 或降 M_UB 至 2048（回退开关，§4.7）**。

#### 3.2.4 路径状态表（诚实声明）

| 路径 | 状态 | 说明 |
| --- | --- | --- |
| 纯 UB 紧凑 CR（m_pad ≤ 2048，G=1） | 已有代码移植、待 NPU 验证 | 上游 S 版 kernel 结构复数化（SoA + 复除），数学次序不变 |
| batch-group G>1 段拼接 | 拟实施 | 新增段隔离 guard 与跨段 lanes；不代表当前代码已有该分支 |
| 纯 UB 扩阈 m_pad ≤ 4096 | 拟实施、待 UB 预算真机验证 | 依赖 §3.2.3 缓冲复用布局；失败回退 GM 路径 |
| 外层 GM 分块 CR + slotCap 波次 | 已有代码移植 + 修改、待 NPU 验证 | S 版外层 CR 复数化；slotCap/波次为新增 |
| float-float 精度补偿开关 | 拟实施（默认关闭） | 仅当 CPU/真机精度画像显示 fp32 CR 不达标时启用 |

流程图下声明：**拟实施路径不代表当前代码已有该分支**；合入前以真机证据更新本表。

### 3.3 支持硬件

| 支持的芯片版本 | 涉及勾选 | 说明 |
| --- | --- | --- |
| Ascend 950PR（arch35/dav-3510） | √ | 正式验收平台 |
| Ascend 950DT（arch35 共架构） | √ | 须正常运行；L2 容量差异以设备查询为准 |
| Atlas A2/A3（arch22） | × | 本 kernel 为 arch35 SIMD/NDDMA 专用；任务书仅要求 950；arch22 复数同族由 cgtsv2 既有实现覆盖 |

### 3.4 算子约束限制

- 无选主元：仅对对角占优或良态三对角系统数值稳定；奇异/近奇异输入产生 Inf/NaN，单独诊断报告，不做主元保护。
- 调用方保证每系统 dl[0]=0、du[m-1]=0（device 内存 host 不可校验）；违反产生 Inf/NaN。
- m ≥ 3 且 m ≤ 2^30；batchCount ≥ 0（=0 早退）；batchStride ≥ m（complex64 元素计，**无 mod8 附加约束**）。
- dl/d/du 只读；x 原位覆盖且仅写有效 m 位置；填充区/保护区保持。
- workspace：查询 >0 时非空、128B 对齐、容量 ≥ 查询值；**裸指针不携带容量信息，容量不足不可由库自动校验**（契约 + 适配层/内存检查器举证）。
- 缓冲最小容量 (batchCount-1)*batchStride+m 元素由调用方保证；库做元素数/字节数乘法溢出检查。
- 不支持广播、不支持 interleaved 布局、不支持 FP64/FP16（C 前缀仅 complex64）。

## 4 可维可测分析

### 4.1 精度标准与验证方法

- 判定（任务书 §3.2 + [混合容差标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) §2.1–2.3）：实/虚分量分别 `|actual−golden| ≤ 2^-13 + 2^-13·|golden|`，matched_ratio ≥ 0.99（全部元素为分母），且最大有限绝对误差 ≤ max(1e-2, 32·ULP(g_low))；g_low 为最大误差点 golden 按 RNE 收窄到 float32，ULP 朝 +Inf 相邻间距；actual 为 Inf 而 golden 有限时先收窄 golden 再比；同号 Inf 计通过；NaN 常规用例不判通过。
- Golden：独立 complex128  banded QR（Givens 旋转，测试包 banded.py `_qr_solve`）+ complex128 残差复核；**不复用被测实现或设备输出构造 Golden**。
- 流程：ATK 发布仓最新 wheel（`python -m pip show atk` 记录版本/wheel 名/标签）；`atk case` 生成（固定 200 已随包；随机 800 独立种子现场生成，`--seed` 可复现）；`atk task --pair cpu_npu` 运行；同一混合文件内普通/ACC/特殊值/非法分类统计；逐例审计 seed、采样参数、比较器、实际后端。
- 采样：原始 complex64 因子均匀 [-5,5] 与正态（μ∈[-5,5]、σ∈[0.1,2]）各 50%；测试包确定性映射构造严格对角占优（|d| ≥ 2 >  off-diag 模和 ≤ 0.5）、已知解 RHS；映射后分布记录在案。
- ACC 三场景（任务书表）：ACC-001 m=257/batch=8/stride=272（非幂次+填充+误差残差+系数不变）；ACC-002 m=4096/batch=32/stride=4096（长批+批间无串扰+原位+重复调用）；ACC-003 m=63/batch=17/stride=80（非幂次+边界保护+填充不变）。
- 特殊值：signed_zero 良定义逐点核对（含 −0.0 位置）；nan_rhs/inf_rhs/singular 族 batch0 诊断单列（NaN/Inf 位置、Inf 符号、系数/保护区不变证据），其余 batch 正常比对；**官方报告先做敏感性判别**（改输出放大仍报通过则不采信，另以独立 Golden 对拍为准——同族历史教训）。
- 精度画像前置：写 kernel 前先以 CPU fp32 分量 CR 复刻 vs complex128 QR 在 ATK 分布上跑 ≥300 例画像，失败率决定是否需要 float-float 补偿开关。

### 4.2 性能标准与验证方法

- 门禁：203 例逐例 `GPU Kernel 中位 / NPU Kernel 中位 ≥ 0.3`；Kernel = 单次调用全部求解 device kernel 耗时之和；≥10 预热、≥30 正式采样取中位；Event 同步采集仅参考（只有 Event 的报告不满足验收）。
- 基线：随包冻结 `gpu_performance_Cgtsv2StridedBatch.csv`（CUDA 12.6.3 cuSPARSE，cusparseCgtsv2StridedBatch 本体，不得借算法/批布局）；NPU 与 GPU 读同一 `official_performance.json` 清单、逐例核对输入指纹。
- 计时范围：数据生成/传输/workspace 查询分配/RHS 复位在计时外；起止 Event 位于被测 handle stream；NPU kernel 口径以 msprof/ATK device_perf 的 Task Duration 归集（与验收 harness 同口径），事件/墙钟仅作复核（含 host 下发空档，不作判据）。
- 采集：`performance/collect_npu.py`（--output 目录含 json/csv/原始 trace/逐例内存明细）；`compare_gpu_npu.py` 逐例判定；保存全部 Event 样本、kernel 明细、原始 profiler trace、版本与输入摘要；最差 case 单列（最小 ratio + shape + 归因）。
- 设计期可行性估算（非实测）：P-001 m=4096/batch=256 → 纯 UB 扩阈成立时 groups=256/G=1、blockNum≈AIV 核数，每核 ≈ 256/blockNum 个系统串行 CR；P-003 m=127/batch=4096 → G=32 时 groups=128，每核 ≈ 128/blockNum 个 group；目标每系统成本上界 = GPU 中位 × 0.3 / 每核串行数，原型真机首轮即对照该上界判结构可达性（同族历史教训：先算 c_target 再写优化）。

### 4.3 内存标准与验证方法

- 全规模记录：输入准备完成时 HBM 基线、运行期总峰值、相对基线额外峰值；统计含框架内外实际分配（库内部/底层运行库/分配器以外），RHS 备份计入；共用内存只计一次；不同时间点峰值不得相加。
- 门禁：NPU 额外峰值 ≤ max(16 MiB, 1.5×同口径 GPU 额外峰值)。本设计 workspace 上界 W_cap = min(16 MiB, L2 查询值)（§3.2.1），纯 UB 路径 workspace=0 → 额外峰值主要由 workspace 与 RHS 备份构成，设计即满足门禁。
- >500 MiB 专项（I/O = 4 缓冲 × ((batchCount-1)*stride+m) × 8B，x 原位只计一次；内存套件 m=4096/batch=4096/stride=4096 → 512 MiB）：选**工作区路线**——workspace ≤ min(112 MiB, 设备 L2 查询值)；提交工作区公式、全部验收规模查询结果与上界、库/运行时临时分配记录、片上实际使用证据（L2 hint/访问记录或 slot 容量 ≤ L2 的论证 + 真机 trace）。
- 测量：独立进程记录准备前/准备及预热后/执行峰值；GPU 侧同 Torch 封装口径（NVML 采样进程内存）；`--memory-only` 跑专项；报告附 `ACL_DEV_ATTR_L2_CACHE_SIZE` 原始字节数与设备型号。
- 未实测项一律标「未验证」，不填估算基线。

### 4.4 测试范围与 UT/ST

- 仓内 gtest（arch35，`test/gtsv2_strided_batch/` 注册 CMakeLists）：功能（ACC 三场景 + m=3/31/63/127/257/511/1024/2048/4096 × batch 1/2/17/32 × stride=m/m+1/m+7/m+16）、系数只读逐字节、padding 哨兵逐字节、x 原位、重复调用恢复 RHS、确定性 bitwise、stream 绑定与异步（下发后立即返回、同步后读）、workspace 查询=执行一致、128B 对齐拒绝、slot 波次正确性（slots<batchCount）、G 段隔离（批间无串扰）。
- 负向合同矩阵（错误码顺序 §3.2.1）：空 handle、m=2/m=0/m 负、m>2^30、batchCount 负、stride<m、各 nullptr、查询输出 nullptr、溢出尺寸（int64 越界）、workspace 非对齐/不足（适配层举证）、资源失败注入。非法用例独立统计，不计普通精度通过率。
- ATK 适配层契约（测试包 acceptance_common）：`execute(name, spec, data, device_id)` 返回 (解 (m,batch) complex64, guard int64[1]=1)，内部验证输入/保护区；`prepare(...)` 返回 harness.Operation（phases/reset/io_bytes/metadata/close），绑定当前流；非法用例返回拒绝证据。模块经 `DECEMBER_NPU_ADAPTER` 注入 PYTHONPATH。
- 边界运算溢出、别名（x 与系数同址等非法别名按契约拒绝或文档声明）、错误 dtype/device/shape 经适配层拒绝路径举证。
- 复现：一键脚本跑 UT + ATK 两套 + 性能/内存采集；原始 stdout/stderr/exit、SHA256SUMS、环境版本（芯片/驱动/固件/CANN/编译器/OS/Python/PyTorch/torch_npu/ATK/ops-sparse commit）随报告归档。

### 4.5 兼容性分析

- 公共头 `include/cann_ops_sparse.h` **只增不改**：typedef aclsparseComplex64 + 两函数声明（含 doxygen 注释与错误码表）；既有符号（S 版 StridedBatch、Cgtsv2、Nopivot 等）逐 token 不变。
- ABI：complex64 布局 8B/偏移 0/4 static_assert；extern "C" 导出符号与仓内既有 Legacy API 风格一致；根 CMake 零单算子特判（sparse/CMakeLists 自动收集）。
- S 版行为不变（本任务不改 S 版任何文件）；新接口不影响图模式（Legacy C API 不入图）；view/inplace 语义仅 x 原位（文档声明）。
- 多架构并存：仅 arch35 目录新增入口；arch22 不放置同名入口（避免符号冲突）。

### 4.6 特性交叉分析（回归矩阵）

| 交叉维度 | 组合 | 回归点 |
| --- | --- | --- |
| stride 对齐 × m 幂次 | stride=m（非 8 倍 m）/m+1/m+7/m+16 × m 幂次/非幂次 | DataCopyPad 非对齐 + guard 不串批 |
| batch 规模 × G | batch=1/17/4096 × G=1/8/32 | 段隔离、余数 group 均衡、波次 |
| workspace 路径 × m | 纯 UB（m≤2048/扩阈 4096）× GM（m> M_UB）× slots<batch | 查询=执行、slot 私有、save 区逆序 |
| 特殊值 × 路径 | signed_zero/nan_rhs/inf_rhs/singular × 纯 UB/GM | 分类一致、诊断单列、其余 batch 比对 |
| 重复调用 × 原位 | 同 RHS 复跑 × stride>m | bitwise 确定、padding 保持 |

### 4.7 风险与回退

| 风险 | 触发信号 | 回退/开关 |
| --- | --- | --- |
| UB 预算超（扩阈 4096 或 G 过大） | InitBuffer 失败 / GetCoreMemSize 小于估算 | 降 G → 降 M_UB 至 2048 → GM 路径（tilingkey 自动） |
| fp32 CR 精度边缘案（抵消元素超 32ULP 硬限） | CPU 画像/真机 matched_ratio≥0.99 但 max_abs_error 超限 | 启用 float-float 补偿开关重跑；仍超限按任务书「不适合本算法的输入单独报告」逐条书面说明 |
| 最差 case 性能不达标（小 m 大批固定开销） | 逐例 ratio<0.3 | G 上调/波次合并/外层 tile 调优；先分机器与代码（构建指纹 md5 对照）再改实现 |
| GM workspace L2 命中不足 | trace 显示 HBM 流量超预算 | slotCap 下调（W_cap 取更小值）或波次内聚批 |
| 官方 ATK 汇总对 NPU 输出不敏感 | 敏感性判别（放大输出仍报通过） | 不采信汇总；独立 Golden 对拍脚本出精度结论（同族历史 E-11 教训） |
| 多核共享 slot 静默错误 | 多线程 shim 对抗验证失败 | slot 按并发块私有化（设计已含），对抗验证入 UT |

## 5 流程图与差异表

### 5.1 标杆与现状实现流程

**标杆（cuSPARSE cusparseCgtsv2StridedBatch，CUDA 12.6.3）**：每个三对角系统映射到一个 CUDA block，block 内以 CR/PCR 逐层归约/回代（shared memory 承载活区），batch 间 block 级并行；无选主元；bufferSizeExt 查询外部 workspace（本任务以实测查询值为准，设计不预设其值）。流程：`launch grid(batchCount) → 每 block 载入 dl/d/du/x → CR/PCR log2(m) 层 → 回代 → 写回 x 有效区`。

**仓内现状（Sgtsv2StridedBatch arch35，FP32，本设计移植母本）**：

```mermaid
flowchart TD
  A[host: handle/m/stride mod8/指针校验] --> B[tiling: m≤2048 纯UB / 否则 GM 外层 CR]
  B --> C[每核分 batch 区间, 逐 batch 串行]
  C --> D[DataCopy 4 数组 alignedM → UB]
  D --> E[CR 正向 L 层 SIMD Div/Mul/Sub 紧凑化]
  E --> F[基层求解 + 反向回代]
  F --> G[DataCopy 整 alignedM 回写 x]
```

### 5.2 本设计流程（complex64）

见 §3.2.2 mermaid（CopyIn deinterleave SoA → 跨 G 段 CR → 掩码回写）。

### 5.3 差异表

| 项 | 现状 S 版 | 本设计 C 版 | 差异原因 |
| --- | --- | --- | --- |
| 数据表示 | FP32 单分量 | complex64 SoA 双 fp32 分量 + 复除原语 | 任务书 dtype 为 complex64；arch35 AIV 禁 float64，故分量 fp32 + 复除 |
| batchStride 约束 | mod8 且 ≥alignedM | 任意 ≥m（DataCopyPad + guard） | 任务书与 ATK 用例含非 8 倍 stride（m+1/m+7），S 版约束会误拒合法输入 |
| 批并行 | 每核 batch 区间串行 | batch-group G 段拼接跨段 lanes + slot 波次 | 小 m 大批（P-003）单 batch 向量利用率不足；内存门禁要求 workspace 与 batchCount 解耦 |
| workspace | 每 batch 隔离 ≈40×m_pad B（FP32） | 每 slot ≈80×m_pad B（complex64）× slots ≤ min(16MiB, L2) | 元素字节翻倍；任务书额外峰值门禁 max(16MiB, 1.5×GPU) 要求总量上界 |
| 回写 | 整 alignedM 回写 | 仅有效 m 掩码回写（padding 保持） | 任务书填充区逐字节保持硬约束；S 版整窗回写会覆盖 padding |
| 特殊值 | 未单列 | 诊断族单列 + plain IEEE 传播 | 任务书奇异/非有限单独报告；扩展归一化会改写 0×Inf 的 NaN 位置 |
| 公共类型 | float | typedef aclsparseComplex64（只增） | 任务书命名要求；公共头只增不改 ABI |

## 6 参考资料

- 任务书：aclsparseCgtsv2StridedBatch_950_task_doc.md（任务包 601220f4dc89421499ae9eaf7add863d）
- [混合容差标准 §1/§2.1–2.3](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)
- [ops-sparse](https://gitcode.com/cann/ops-sparse) · [CONTRIBUTING](https://gitcode.com/cann/ops-sparse/blob/master/CONTRIBUTING.md)
- [ATK 发布仓](https://gitcode.com/AscendTest/ATK)（最新 wheel 安装，pip show atk 记录）
- [社区任务流程及注意事项 #39](https://gitcode.com/org/cann/discussions/39)
- 配套验收工程：test_cases/README.md、acceptance_common/README.md、banded.py、accuracy.yaml、official_performance.json、gpu_performance_Cgtsv2StridedBatch.csv
- 平台事实：昇腾 950 每核存储层次与 UB 双口径（248 KB/AIV 软件可用）、950 微架构（双发射 SIMD/NDDMA）——ascend-kg 概念卡（白皮书 SHA256 ece3405e… 引证层）