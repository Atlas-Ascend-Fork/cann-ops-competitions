# 需求背景（required）

## 需求来源

本设计文档对应 2026 年 12 月 CANN 社区任务「aclsparseCgpsvInterleavedBatch 算子开发（950）」。

- 任务中心：<https://www.hiascend.com/activities/task-center/details/73a6ef6e26434862897adab87b298746>
- 任务书：`aclsparseCgpsvInterleavedBatch_950_task_doc.md`（随任务下发）
- 合入仓：`cann/ops-sparse`，<https://gitcode.com/cann/ops-sparse>
- 硬件：昇腾 950PR / 950DT；功能、性能、精度、内存均在 950PR 正式验收
- 软件基线：CANN `9.2.0-beta.2`、PyTorch `2.10.0`、torch_npu `2.10.0.post6`；GPU 对标 cuSPARSE（CUDA Toolkit 12.6.3）
- 验收工具：官方 ATK，<https://gitcode.com/AscendTest/ATK>

## 背景介绍

### 算子来源与对标接口

在昇腾 950 平台使用 Ascend C 实现 complex64 多组五对角线性方程求解，每组 `A^(b) x^(b) = rhs^(b)`，五条对角线 `ds/dl/d/du/dw` 分别表示距主对角线 −2、−1、0、+1、+2；`x` 调用前为 RHS，求解后原地为解。交错布局 `offset(i,b)=i*batchCount+b`。对标：

```text
cusparseCgpsvInterleavedBatch_bufferSizeExt
cusparseCgpsvInterleavedBatch
```

算法固定为 `algo=0`（QR，酉 Givens 旋转）；其它 algo 明确拒绝。

### 现状分析

| 组件 | 现状 | 本任务需要补齐的能力 |
| --- | --- | --- |
| `cann/ops-sparse` | `sparse/gpsv_interleaved_batch/arch35/` 已有 FP32 `aclsparseSgpsvInterleavedBatch`（QR/Givens、algo=0），交错布局、端点约束、128B workspace 与 950 支持已就绪；`sparse/cgtsv2/arch35/` 提供 complex64 数值基础 | 新增 complex64 `aclsparseCgpsvInterleavedBatch` 及 `_bufferSizeExt`；复用既有 QR 流程与交错寻址；补齐复数 Givens、Smith 除法、5 条 R 对角 workspace、公共声明/导出、UT/ST、文档 |
| 公共复数 ABI | 已有 `aclsparseComplex`（x/y，8 字节，偏移 0/4） | 按任务书定义 `aclsparseComplex64`（real/imag，8 字节，偏移 0/4，布局断言），与既有类型零拷贝互操作 |
| 测试与构建 | `test/` 按算子分目录，`build.sh` 统一构建 | 新增 complex64 UT/ST、ATK 固定/随机、性能/内存采集 |

### 功能分析

- 五个系数数组和 `x` 均为 `m*batchCount` 个 complex64；逻辑 `[m,batchCount]`，元素 `(i,b)` 位于 `i*batchCount+b`。
- `m>=1`、`batchCount>=1`；端点零：`ds[0..1][*]=0`、`dl[0][*]=0`、`du[m-1][*]=0`、`dw[m-2..m-1][*]=0`。
- 系数数组求解前后逐位不变；`x` 原位覆盖；每 batch 独立无串扰。
- `workspace` 查询与执行使用同一 `algo/m/batchCount`；128B 对齐；查询大小、对齐、不足均覆盖。
- 不支持转置、非交错布局、分组独立尺寸、广播、多 RHS；非法配置明确拒绝；不得在接口内添加设备全局同步。

# 需求分析（required）

## 需求描述

在 `cann/ops-sparse` 新增 complex64 公共接口 `aclsparseCgpsvInterleavedBatch_bufferSizeExt` 与 `aclsparseCgpsvInterleavedBatch`，以 QR（Givens 旋转）实现交错批量五对角求解，交付 Ascend C kernel、workspace 查询、错误码、UT/ST、ATK 验收与文档。

## 需求拆解

1. **公共 ABI**：`aclsparseComplex64` 布局断言；两个函数声明/导出；系数指针按对标 ABI 为可写但实现只读；`algo=0` 唯一合法值。
2. **QR 求解**：五对角 → 上三角带 R（主对角 + 4 条上对角，fill-in 由两次消元产生）；酉 Givens 旋转参数用缩放 `hypot` 计算；Smith 复数除法；回代按 5 对角带。
3. **交错布局与批隔离**：`i*batchCount+b`；端点零；RHS 原位；系数不变。
4. **Host/workspace**：校验、workspace 公式 `5*W*8`、128B 对齐、查询/执行一致、异步与错误传播。
5. **精度/性能/内存**：ATK 固定 200 + 随机 800；每例 `GPU Kernel 中位 / NPU Kernel 中位 >= 0.3`；额外 HBM 峰值门槛与 >500 MiB I/O 路线。
6. **交付与合入**：ops-sparse 代码/测试/文档 PR 与验收材料。

## 外部接口设计与调用方式

两个 public C 接口见“详细设计-接口设计”。调用方式为公共 C 接口直调（ACLNN 风格），handle 绑定设备与 stream；查询同步返回字节数，求解异步入队。

## 内部接口模块

Host 校验/workspace 规划、Device QR kernel、复数工具（Smith 除法、hypot/开方）、UT/ST 与 ATK 工程；模块间以 handle/stream、状态码和 workspace 约定交互。

## 算子模型设计（Ascend C 算子原型）

本任务为 ops-sparse 公共 C ABI 算子，不注册 Ascend C 自定义算子原型与算子信息库；算子原型即两个 C 函数声明，参数顺序与 cuSPARSE `CgpsvInterleavedBatch` 对齐（仅替换公共复数类型、handle 与状态码）。

# 详细设计（required）

## 算子分析

### 数学公式

对每个 batch `b`：

$$
A^{(b)}_{i,i-2}=\text{ds}[i,b],\quad
A^{(b)}_{i,i-1}=\text{dl}[i,b],\quad
A^{(b)}_{i,i}=\text{d}[i,b],\quad
A^{(b)}_{i,i+1}=\text{du}[i,b],\quad
A^{(b)}_{i,i+2}=\text{dw}[i,b]
$$

**QR（Givens）**：对 `i=2..m-1`：

1. 用第 `i-2` 行与第 `i` 行构造酉 Givens 旋转，消除 `ds[i]`；
2. 用第 `i-1` 行与第 `i` 行构造酉 Givens 旋转，消除 `dl[i]`。

酉 Givens 形式（`c` 为实数、`s` 为复数，`c^2+|s|^2=1`）：

$$
G=\begin{bmatrix}c & s\\ -\bar{s} & c\end{bmatrix},\qquad
r=\text{hypot}(|a|,|b|)\ \text{（缩放计算）}
$$

旋转同时作用于 R 与 RHS。两次消元产生 fill-in，使上三角带 R 包含 5 条对角线：主对角 `d'`、上 1 `du'`、上 2 `dw'`、上 3 `d4'`、上 4 `d5'`。回代：

$$
x[i]=\frac{b'[i]-\sum_{k=1}^{\min(4,m-1-i)} R[i,i+k]\,x[i+k]}{R[i,i]}
$$

**Smith 除法**：所有复数除法按分情况缩放：

$$
|a|\ge|b|:\ t=b/a,\ \text{den}=a+bt,\ q=\left(\frac{c+dt}{\text{den}},\frac{d-ct}{\text{den}}\right)
$$
$$
|a|<|b|:\ t=a/b,\ \text{den}=at+b,\ q=\left(\frac{ct+d}{\text{den}},\frac{dt-c}{\text{den}}\right)
$$

`hypot`/开方采用缩放，避免中间平方溢出。

### 支持数据类型

- 仅 `complex64`（`aclsparseComplex64`，8 字节，偏移 0/4）；不支持混合 dtype。
- 所有尺寸/字节计算用 64 位中间量并拒绝溢出。
- 普通有限值输入要求矩阵非奇异且适合 QR；特殊值/奇异单列诊断，不计入普通通过率。

### 支持形状与布局

- `m>=1`、`batchCount>=1`；逻辑 `[m,batchCount]`，物理 `i*batchCount+b`。
- 端点零：`ds[0..1][*]=0`、`dl[0][*]=0`、`du[m-1][*]=0`、`dw[m-2..m-1][*]=0`。
- 支持 `m=3` 最小非平凡边界、`batchCount=1`、非 2 幂长度、批大小变化；系数不变、RHS 原位、无批间串扰。

## 接口设计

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

约定：

- 求解接口的五个系数指针按对标 ABI 为可写声明，但实现**不得修改**；不得改为 `const` 以隐藏 ABI 差异。
- `algo` 仅 0（QR）；`algo=1/2` 返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`，`algo<0||algo>2` 返回 `ACL_SPARSE_STATUS_INVALID_VALUE`。
- `workspace` 128B 对齐、容量不小于查询值；`m=1` 返回 0、`pBuffer` 可为空。
- 查询忽略设备指针，仅校验 host 标量与输出指针。

### 公共复数 ABI

在公共头统一定义并按任务书提供布局断言：

```cpp
typedef struct aclsparseComplex64 {
    union {
        struct { float real; float imag; };
        struct { float x;    float y;    };
    };
} aclsparseComplex64;
static_assert(sizeof(aclsparseComplex64) == 8, "complex64 must be 8 bytes");
static_assert(offsetof(aclsparseComplex64, real) == 0, "real offset 0");
static_assert(offsetof(aclsparseComplex64, imag) == 4, "imag offset 4");
```

与既有 `aclsparseComplex` 二进制一致，可零拷贝互操作；若目标分支不允许匿名 struct，则退化为 `{float real, imag;}` 并用 `memcpy` 适配。

## 算子实现

### 总体架构

```mermaid
flowchart LR
    A[调用方] --> B[bufferSizeExt：5*W*8 字节]
    B --> C[分配 128B 对齐 workspace]
    A --> D[aclsparseCgpsvInterleavedBatch]
    D --> E[Host 校验 / algo=0 / tilingKey]
    E --> F[Kernel：逐行两次酉 Givens 消元]
    F --> G[R 的 5 条上对角 + 变换后 RHS 写入 workspace]
    G --> H[5 对角带回代]
    H --> I[x 原位写回]
```

### Host 侧设计

1. **校验**：handle 非空且设备一致；`m>=1`、`batchCount>=1`；`m*batchCount` 与字节计算无溢出；指针非空；workspace 128B 对齐且容量足够；不允许重叠别名。
2. **algo**：仅 0；其它值按上述错误码拒绝，绝不替代为 StridedBatch/稠密求解。
3. **workspace 公式**：`W = alignUp(m*batchCount, 64)` 元素；`5*W*8` 字节（R 的主对角 + 4 条上对角），向上取整到 128B；`m=1` 返回 0。最大验收规模 `m*batchCount` 约 1.05M 时约 40 MiB，低于 112 MiB L2 门槛。
4. **分核与 tiling**：按 batch chunk 分核（`max(1, min(64, ceil(batchCount/AIV)))`），每核顺序推进行；每行对 chunk 内 batch 做向量化复数旋转。**tilingKey**：按 `m` 边界（1/2/3/4/一般）与对齐情况生成模板。
5. **异步与生命周期**：kernel 入队绑定 stream，不添加全局同步；workspace 生命周期由调用方保证。

### Kernel 侧设计

1. **数据访问**：固定行 `i` 的 5 条对角与 RHS 在 chunk 内连续（步长 8B），一次搬入 UB 向量化；系数只读；R 的 5 条对角写入 workspace；RHS 只在行变换时更新。
2. **前向消元**：对 `i=2..m-1`：
   - 用 `(i-2,i)` 构造酉 Givens 消除 `ds[i]`，同步更新受影响的 R 行与 RHS；
   - 用 `(i-1,i)` 构造酉 Givens 消除 `dl[i]`，同样更新；
   - 旋转参数用缩放 `hypot`，复数乘法/除法用 Smith 路径；
   - 相位约定固定并由 CPU Golden 校准（只影响中间 R 的相位，不改变解）。
3. **回代**：从 `m-1` 到 0，按 5 对角带公式累加 `d'[i]`、`du'[i]`、`dw'[i]`、`d4'[i]`、`d5'[i]` 与已求解分量，再做 Smith 除法；边界行按有效上对角数量截断。
4. **小阶边界**：`m=1/2/3/4` 模板避免越界；`m=1` 退化为 `x=x/d`；端点零不参与。
5. **特殊值**：NaN/Inf 按 IEEE 传播；奇异/近奇异不额外加保护（与对标语义一致），报告中分类记录。

### 与标杆实现的对比

| 维度 | 现有 SgpsvInterleavedBatch（FP32） | cuSPARSE CgpsvInterleavedBatch | 本设计 | 差异与原因 |
| --- | --- | --- | --- | --- |
| 类型 | FP32 | complex64 | complex64 | 新增复数 Givens 与 Smith 除法 |
| 算法 | QR/Givens（algo=0） | QR（algo=0） | QR（algo=0） | 固定算法，拒绝其它值 |
| 布局 | `i*batchCount+b` | 相同 | 相同 | 复用既有交错寻址 |
| R 存储 | 5 条上对角（FP32） | 5 条上对角 | 5 条上对角（complex64，8B） | workspace 由 4B/元素变为 8B/元素 |
| 系数保护 | 只读 | 可写声明但不应修改 | 可写声明、实现只读 | 满足 ABI 与“系数不变”验收 |

参考源码：`sparse/gpsv_interleaved_batch/arch35/`（FP32 QR）、`sparse/cgtsv2/arch35/`（complex64 数值基础）、`include/cann_ops_sparse.h`（Sgpsv ABI/错误码）。本任务实现拟落在 `sparse/gpsv_interleaved_batch/arch35/` 的 complex64 分支。

## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Ascend 950PR / 950DT（arch35） | √ |

## 算子约束限制

- 仅 `complex64`、仅交错布局、仅 `algo=0`；不支持转置/非交错/分组独立尺寸/广播/多 RHS。
- `m>=1`、`batchCount>=1`；端点零由调用方保证；尺寸/字节计算不得溢出。
- 系数指针可写声明但实现不变；`x` 原位覆盖；workspace 128B 对齐、容量足够。
- 非法 algo/配置明确拒绝；奇异/病态单列诊断。

# 可维可测分析

## 精度标准/性能标准/内存标准

| 验收标准 | 要求 | 标准来源 |
| --- | --- | --- |
| 精度 | ATK 固定 200 + 随机 800；complex64 实/虚分量分别按 FP32 混合容差 `atol=rtol=2^-13`、匹配率 ≥0.99、最大有限绝对误差 `max(1e-2, 32*ULP)`；CPU Golden 用 complex128 QR；系数逐位不变；NaN/Inf/奇异单列；记录残差 | 任务书 3.2 节；混合容差标准 |
| 性能 | 203 条冻结用例；每例 `GPU solve Kernel 中位 / NPU solve Kernel 中位 >= 0.3`；同 `cusparseCgpsvInterleavedBatch`、`algo=0` 基线；预热 ≥10、采样 ≥30；Event 参考 | 任务书 3.3 节；cuSPARSE 12.6.3 |
| 内存 | 额外峰值 `<= max(16 MiB, 1.5 × GPU 对照)`；>500 MiB I/O 走峰值比 ≤1.5 或 workspace ≤112 MiB/≤L2 路线；提交 `5*W*8` 公式与上界 | 任务书 3.4 节 |
| 设备执行 | 求解全部 kernel 在 NPU；ATK 直接调用公共接口；输入指纹/SHA256 记录 | 任务书 3.1/3.5 节 |

> 设计阶段仅冻结口径；实测数据在验收交付件中提交；不预填未实测的 NPU 数值。

## 测试设计

1. **ATK**：`test_cases/accuracy_fixed_200.json` + `test_cases/accuracy.yaml`（随机 800，独立种子）；覆盖五对角分布、m/batchCount、交错布局、特殊值；逐例保存 seed、构造方式、尺寸、比较器、后端。
2. **ACC 场景**：
   - ACC-001 小规模非对称五对角：`m=7,batchCount=3`，五条对角含非零实虚分量且满足端点零；已知解构造 RHS；核对交错地址、端点、解、系数只读。
   - ACC-002 长系统多组交错：`m=1023,batchCount=16`，严格对角占优、每组系数不同；已知解生成 RHS 后按收窄 RHS 重算 complex128 QR Golden；检查非 2 幂长度、组间无串扰。
   - ACC-003 高批量与尺度差异：`m=257,batchCount=64`，混合小/大尺度邻对角、非均匀已知解；核对 QR 残差、逐组误差、重复调用一致。
3. **专项**：`m=3`、`batchCount=1` 边界；尺寸/workspace 溢出拒绝；错误 algo；空指针；对齐/未对齐/不足 workspace；设备/handle 错误；异步失败传播；同/不同 stream 并发隔离；每次调用前还原 RHS，结果不依赖上次原位解；系数逐位不变。
4. **性能/内存**：203 例同 case 清单采集，Kernel 明细与调用关联；内存记录 baseline/peak/extra 与分配追踪。

## 兼容性分析

- 新增 complex64 接口与既有 FP32 `aclsparseSgpsvInterleavedBatch` 并存，不修改既有 ABI；公共头增量声明回归既有调用者。
- 复用既有交错寻址、端点约束、128B workspace 与错误码；complex64 分支与 FP32 隔离，避免回归。
- 本任务不新增 ops-math 算子原型/算子信息库条目；调用框架为公共 C 接口直调。

## 风险与应对

| 风险 | 影响 | 应对 |
| --- | --- | --- |
| 复数 Givens 相位/缩放错误 | 精度失败 | 相位固定 + complex128 Golden 校准；hypot 缩放；Smith 除法 |
| fill-in 对角数量/边界处理错误 | 回代越界或错误 | 固定 R 为 5 条上对角；小阶模板；UT 覆盖 m=1..5 |
| batchCount 小并行度低 | 性能不达标 | batch chunk 自适应；小 batch 一核一批；逐例 profiler 调优 |
| workspace 超门槛 | 内存验收失败 | `5*W*8` 上界核算 <112 MiB；实测分配追踪 |
| 奇异/病态输入 | 结果不可预期 | 普通用例用良态数据；特殊/奇异单列诊断 |

## 交付件与合入计划

| 交付项 | 内容 |
| --- | --- |
| ops-sparse | complex64 公共声明/导出、host/kernel/workspace、UT/ST、文档 |
| 验收材料 | ATK 200+800、complex128 QR Golden、残差/系数保护、203 性能清单、内存证据 |
| PR 计划 | 设计文档 PR（本文件）→ 开发/自验 → 代码 PR 合入 `cann/ops-sparse` |

## 附录：修订记录

| 日期 | 版本 | 说明 |
| --- | --- | --- |
| 2026-12-09 | v1.0.0 | 初版：五对角 QR、交错布局、workspace 与验收口径 |