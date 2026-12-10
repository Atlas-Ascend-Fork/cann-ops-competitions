# aclsparseCgtsvInterleavedBatch 算子设计文档

> 任务：12月社区任务-aclsparseCgtsvInterleavedBatch算子开发（950）
> GitCode 账号：admin0510
> 目标仓：cann/ops-sparse（公共 ACLSparse 接口、Ascend 950 实现、测试与接口文档）

# 需求背景（required）

## 需求来源

昇腾社区 CANN 12月社区任务「aclsparseCgtsvInterleavedBatch算子开发（950）」（任务截止 2026/12/22）。任务书要求在昇腾 950PR/950DT 平台使用 Ascend C 实现 complex64 批量三对角线性方程组求解，对标 cuSPARSE 的 `cusparseCgtsvInterleavedBatch_bufferSizeExt` 与 `cusparseCgtsvInterleavedBatch`，按 ops-sparse 公共 ABI 交付：公共头文件与导出、host 校验、workspace 查询、kernel 调度、UT/ST 与文档，最终以 PR 合入 ops-sparse。

## 背景介绍

三对角线性方程组求解是计算流体力学隐式时间推进、样条插值、紧致差分格式等数值计算中的基础运算，实际应用中常需同时求解大量独立的小规模三对角系统（如多条网格线、多组参数扫描）。cuSPARSE 为此提供 InterleavedBatch 布局的批量接口：所有系统的同一行元素在内存中连续存放，并支持 Thomas 算法、带部分选主元的 LU 分解、QR 分解三种求解算法。昇腾 950 平台目前尚无对应的 ACLSparse 实现，本任务为新建算子。

交错（interleaved）布局的关键特征是：同一 row 的 batchCount 个元素内存连续，递推的串行依赖仅存在于单个系统内部、系统之间完全独立。这一特征使「批并行 + 行内向量化」成为自然的并行映射：向量 lane 对应不同 batch 系统，访存天然合并，lane 间无依赖可全速流水。

# 需求分析（required）

## 需求描述

实现以下两个接口（`aclsparseComplex64` 为两个 float（real, imag），大小 8 字节，偏移 0/4，公共头统一定义并静态断言布局）：

```cpp
aclsparseStatus_t aclsparseCgtsvInterleavedBatch_bufferSizeExt(
    aclsparseHandle_t handle, int algo, int m,
    const aclsparseComplex64* dl, const aclsparseComplex64* d,
    const aclsparseComplex64* du, const aclsparseComplex64* x,
    int batchCount, size_t* bufferSizeInBytes);

aclsparseStatus_t aclsparseCgtsvInterleavedBatch(
    aclsparseHandle_t handle, int algo, int m,
    aclsparseComplex64* dl, aclsparseComplex64* d,
    aclsparseComplex64* du, aclsparseComplex64* x,
    int batchCount, void* workspace);
```

数学定义：每组（batch）求解 A·X = B，其中 A 为 m 阶三对角矩阵，由次对角线 dl、主对角线 d、上对角线 du 表示。参数 x 调用前存放右端项 B，求解后在原地址存放解 X（原位更新）。数据按交错布局存放：二维行主序 [m, batchCount]，元素 offset(row, batch) = row*batchCount + batch；dl[batch] = 0、du[(m-1)*batchCount+batch] = 0，物理数组均为 m*batchCount 个 complex64。

支持三种求解算法（algo 选择）：

- algo=0：Thomas 算法（无主元逐行消元）；
- algo=1：带部分选主元的 LU 分解；
- algo=2：QR 分解（Givens 旋转）。

约束与验收要点（任务书摘录）：

- 系数 dl/d/du 求解后须逐元素不变（接口 ABI 为可写指针，但实现不得改写输入系数，消元中间量放 workspace）。
- workspace 查询与执行须使用同一 (algo, m, batchCount)，执行 workspace 须 128 字节对齐；覆盖查询大小、对齐与不足情形。
- 非法 algo 明确拒绝；不得以其他 algo 静默替换后仍报告原 algo 通过。
- 尺寸乘积溢出、空指针、设备、shape/dtype、别名与资源不足须在地址访问前拒绝。
- 精度：ATK 固定 200 条 + 现场随机 800 条；复数按实/虚分量分别用 FLOAT32 混合容差 `abs(actual-golden) <= 2^-13 + 2^-13*abs(golden)`，通过元素比例 ≥ 0.99，最大有限绝对误差 ≤ `max(1e-2, 32*ULP(g_low))`；CPU Golden 为独立 complex128 求解 + 残差复核。
- 性能：203 条固定清单逐例判定 NPU Kernel 中位数满足 GPU/NPU ≥ 0.3（GPU 基线为同 algo cuSPARSE 实测，CSV 随任务书提供）；预热 ≥10 次、正式 ≥30 次取中位数。
- 内存：NPU 额外峰值 ≤ max(16 MiB, 1.5×GPU 额外峰值)；本设计选工作区路线：最大验收规模 workspace ≤ 112 MiB（950PR L2 容量），按 algo 分别给出查询结果与上界公式。

## 需求拆解

1. 公共头与导出：`aclsparseComplex64` 布局定义与静态断言、两个接口声明与符号导出。
2. host 侧：参数校验（handle/stream、algo、m、batchCount、空指针、溢出、别名、workspace 容量与对齐）与 workspace 查询（与执行共用同一计算函数）。
3. kernel 侧：三种 algo 的求解 kernel（批并行向量化主路径、PCR 补充路径、小 m 标量路径），结果原位写回 x，dl/d/du 只读使用，kernel 在 handle 绑定 stream 上异步启动、不做隐式同步。
4. 精度自验：独立 complex128 Golden + 残差复核，ATK 固定 200 条与随机 800 条全量跑通。
5. 性能与内存：203 例逐例采集 Kernel 中位数与 workspace 上界证据，环境版本全记录。
6. 工程交付：UT/ST、接口/布局说明、复现方式、运行日志与哈希，PR 合入 ops-sparse。

# 详细设计（required）

## 算子分析

### 数学公式

每个 batch 系统求解三对角方程组（i = 0..m-1，dl_0 = du_{m-1} = 0）：

```
dl_i * x_{i-1} + d_i * x_i + du_i * x_{i+1} = b_i
```

- Thomas（algo=0）：前向消元 c'_i = du_i / (d_i − dl_i·c'_{i−1})，y_i = (b_i − dl_i·y_{i−1}) / (d_i − dl_i·c'_{i−1})；回代 x_i = y_i − c'_i·x_{i+1}。
- 部分选主元 LU（algo=1）：每步主元候选只有当前行主元与下一行次对角元两项，选模大者交换；交换引入一条额外上对角填充 du2，消元与回代结构与 Thomas 相同，区别在每步的比较-交换与 du2 参与回代。
- QR（algo=2）：逐行施加 Givens 旋转消去次对角元，旋转作用于相邻两行并产生一条额外上对角填充；同步对右端项施加旋转，最后回代。旋转参数用 hypot 形式计算，避免开方溢出。

复数除法统一使用 Smith 算法（按 |Re| 与 |Im| 大小分情况缩放），避免中间溢出。

### 支持数据类型

complex64（双 float32 存储：real、imag 各 4 字节），输入输出同类型。

### 支持形状

交错布局二维 [m, batchCount]：m ≥ 1、batchCount > 0；物理数组长度均为 m*batchCount 个 complex64，寻址 offset(row, batch) = row*batchCount + batch。与 StridedBatch 布局完全不同，不得混用。

## 算子实现

### 实现方案

#### 3.2.1 host侧设计：

参数校验（地址访问前完成）：handle 与 stream 有效性、algo ∈ {0,1,2}（非法明确拒绝、不静默替换）、m ≥ 1、batchCount > 0、dl/d/du/x 非空、m*batchCount 以 64 位中间量做溢出检查、指针别名检查、workspace 容量与 128 字节对齐检查。

workspace 查询：按 (algo, m, batchCount) 返回所需字节数（元素为 complex64，8 字节），向上对齐到 128 字节；查询与执行共用同一计算函数，保证口径一致；workspace 不足时返回资源不足错误码、不启动 kernel。各 algo 公式：

- algo=0：c' 与 y 各 m*batchCount → 16·m·batchCount 字节；
- algo=1：c'、y、du2 各一份 + 置换标记（每行每批 1 字节，向上对齐）→ 约 25·m·batchCount 字节；
- algo=2：R 对角、两条上对角线与变换后右端项 → 约 32·m·batchCount 字节。

最大验收规模下三者均远低于 112 MiB 上限，验收报告中按全部验收规模给出上界表。

tiling 策略：

- 分核策略：以 batch 维为并行轴。核数 coreNum 由平台信息（AI Core 数）与 batchCount 共同决定：batchCount 足够大时满核，batch 区间均分、余数分配到前几个核；核内以向量寄存器宽度（complex64 交错存储、实/虚 deinterleave 载入）为一个 tile，同一 tile 内不同 lane 对应不同 batch 系统，沿 row 方向顺序推进递推。
- 数据分块：kernel 按 row 流式读取系数，寄存器内滚动保留当前行与（LU/QR 时）下一行系数，避免重复读 HBM；中间量（c'、y、du2、置换标记）按交错布局写 workspace，与输入同布局保持合并访存，回代阶段逆序读取；单核 tile 大小由 UB 容量（GetCoreMemSize）与 double buffer 配置计算，尾块按实际 batch 数处理。
- 补充路径：batchCount 较小（如 ≤ 64）且 m 较大时，单靠批并行不足以占满核数，对 Thomas 与 QR 启用并行循环约化（Parallel Cyclic Reduction, PCR）：log2(m) 步约化、步内行间并行，数值上与串行版本代数等价，等价性以 ATK 用例单独验证。m ≤ 8 时走标量小核路径，避免向量尾部开销。

TilingData 字段：m、batchCount、algo、coreNum、tileBatch（单核单 tile 的 batch 数）、workspace 内各中间量偏移、PCR 启用标志与步数、尾块 batch 数。

tilingkey 规划策略：tilingkey = algo × 路径组合，host 侧按 (algo, m, batchCount) 选定：

| tilingkey | algo | 路径 |
| --- | --- | --- |
| 0 | 0 Thomas | 批并行串行递推 |
| 1 | 1 LU 部分选主元 | 批并行串行递推 |
| 2 | 2 QR | 批并行串行递推 |
| 3 | 0 Thomas | PCR |
| 4 | 2 QR | PCR |
| 5 | 0/1/2 | 小 m 标量路径 |

#### 3.2.2 kernel侧设计：

kernel 分 Init 与 Process 两阶段，Process 包括数据搬入（CopyIn）、计算（Compute）、搬出（CopyOut）：

1. Init：绑定 dl/d/du/x 与 workspace 的 GlobalTensor，按 TilingData 计算本核负责的 batch 区间与 tile 划分，分配 UB 缓冲。
2. CopyIn：按 row 流式搬入系数与右端项，complex64 交错存储经 deinterleave 分离实/虚分量进入向量寄存器；同一 row 的 batch 元素内存连续，搬入天然合并。
3. Compute：沿 row 顺序执行消元步——Thomas 计算 c' 与 y；LU 每步比较当前主元与下一行次对角元模长、必要时交换并更新 du2 与置换标记；QR 计算 Givens 旋转并作用于相邻两行与右端项。复数乘加使用 FP32 累加并保持与 CPU Golden 相同的消元代数顺序；中间量写 workspace（不写回 dl/d/du）。前向阶段将 y 写入 workspace 而非直接改 x。
4. CopyOut：逆序回代（LU/QR 含 du2 项），结果写回 x 原地址，满足验收「从原 RHS 缓冲地址读回解」且系数逐元素不变可核对。

特殊值处理：NaN/Inf 输入按任务书分类——语义明确的用例核对 NaN/Inf 位置与 Inf 符号；奇异矩阵与 algo=0 不适用输入单独诊断记录，不计入普通精度通过率、不伪装通过。

#### 3.2.3 CPU参考实现：

独立 complex128 三对角求解（三种 algo 各一份，不复用待测实现代码）+ AX−B 残差复核，作为精度 Golden；已知解构造用例（先定 X 再算 B=AX）用于核对交错寻址与批次隔离。

## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Ascend 950PR | √ |
| Ascend 950DT | √ |

开发与自验环境：hidevlab WebIDE 申请 950PR 算力（开源仓 100 小时免费时长）。

## 算子约束限制

- 仅支持 complex64 数据类型与交错布局 [m, batchCount]；m ≥ 1、batchCount > 0。
- algo 仅支持 0（Thomas）、1（LU 部分选主元）、2（QR），非法值明确拒绝，不静默替换算法。
- dl/d/du 在接口 ABI 上为可写指针，但实现只读使用、求解后逐元素不变。
- workspace 须由 bufferSizeExt 查询后按同一 (algo, m, batchCount) 传入，128 字节对齐；不足或未对齐返回错误、不启动 kernel。
- Thomas 算法无主元，不承诺任意矩阵数值稳定；奇异/不适用输入按任务书单独记录。
- 不支持 StridedBatch 布局与广播。

# 可维可测分析

## 精度标准/性能标准

| 验收标准 | 描述(不涉及说明原因) | 标准来源 |
| --- | --- | --- |
| 精度标准 | ATK 固定 200 条 + 随机 800 条；复数实/虚分量 FLOAT32 混合容差 `abs(actual-golden) <= 2^-13 + 2^-13*abs(golden)`，通过元素比例 ≥ 0.99，最大有限绝对误差 ≤ `max(1e-2, 32*ULP(g_low))`；系数逐元素不变 | 任务书 |
| 性能标准 | 203 条固定清单逐例判定：NPU Kernel 中位数满足 GPU/NPU ≥ 0.3（同 algo cuSPARSE 基线）；预热 ≥10 次、正式 ≥30 次取中位数 | 任务书 |
| 内存标准 | 工作区路线：最大验收规模 workspace ≤ 112 MiB 且不超实际 L2 容量；按 algo 提交查询结果、公式与全部验收规模上界 | 任务书 |

精度测试用例设计：

- ACC-001：m=257、batchCount=32，三种 algo，严格对角占优，已知解构造——核对交错寻址、复数误差、残差、系数不变。
- ACC-002：m=2048、batchCount=64，algo=1/2——长向量、批间无串扰。
- ACC-003：m=63、batchCount=17，三种 algo + 选主元/接近奇异行为约定用例——非幂次、非法枚举、输入保护。
- 边界：m=1/2/3、batchCount=1、批大小变化、均匀/正态各 50% 采样、特殊值分类统计。

功能与异常测试：非法 algo、空指针、m/batchCount 非法、尺寸乘积溢出、workspace 不足/未对齐、重复调用、stream 异步语义、x 原位覆盖与批次隔离。UT 覆盖 host 校验与 workspace 查询公式；ST 覆盖三种 algo 端到端。

性能与内存测试：203 条官方性能清单逐例采集（代表基线：P-001 m=1024/batch=128/LU 439.56µs；P-002 m=4093/batch=64/QR 2539.15µs；P-003 m=127/batch=4096/Thomas 89.25µs），Kernel 中位数为主口径、Event 为参考；保存 trace、输入指纹与环境版本。内存记录 950PR 的 L2 查询原始字节数（ACL_DEV_ATTR_L2_CACHE_SIZE）与设备型号、驱动、固件、CANN、编译器、操作系统、Python、PyTorch、torch_npu、ATK 版本及 ops-sparse 代码提交号；未执行的设备验证明确标注，不填写估算基线。

## 兼容性分析

新算子新增 ACLSparse 接口，不修改既有接口的 ABI 与语义；`aclsparseComplex64` 布局由公共头统一定义并静态断言，与 ops-sparse 既有复数接口保持一致。workspace 查询与执行共用同一计算函数，调用方按查询结果分配的缓冲区在后续版本中保持可用。交错布局与 StridedBatch 布局严格区分、独立接口，不存在旧调用方的行为变更。

