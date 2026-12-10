# 需求背景（required）

## 需求来源

本设计文档对应 2026 年 12 月 CANN 社区任务「aclsparseCgtsvInterleavedBatch 算子开发（950）」。

- 任务中心：<https://www.hiascend.com/activities/task-center/details/b5a36659572745859a4bcdd5fd080a77>
- 任务书：`aclsparseCgtsvInterleavedBatch_950_task_doc.md`（随任务下发）
- 合入仓：`cann/ops-sparse`，<https://gitcode.com/cann/ops-sparse>
- 硬件：昇腾 950PR / 950DT；功能、性能、精度、内存均在 950PR 正式验收
- 软件基线：CANN `9.2.0-beta.2`、PyTorch `2.10.0`、torch_npu `2.10.0.post6`；GPU 对标 cuSPARSE（CUDA Toolkit 12.6.3）
- 验收工具：官方 ATK，<https://gitcode.com/AscendTest/ATK>

## 背景介绍

### 算子来源与对标接口

在昇腾 950 平台使用 Ascend C 实现 complex64 批量三对角线性方程组求解，每组求解 `A^(b) x^(b) = rhs^(b)`，系数矩阵由三条对角线 `dl/d/du` 表示；`x` 调用前存放右端项，求解后原地址存放解。各系统按“同一方程位置的 batch 元素连续”交错存放（`offset(i,b)=i*batchCount+b`）。对标：

```text
cusparseCgtsvInterleavedBatch_bufferSizeExt
cusparseCgtsvInterleavedBatch
```

本任务支持三种算法（由 `algo` 选择）：

| algo | 算法 | 说明 |
| --- | --- | --- |
| 0 | Thomas | 无主元逐行消元 + 回代；仅对良态/对角占优矩阵稳定 |
| 1 | 部分选主元 LU | 消元时在可行范围内选择主元，允许行交换 |
| 2 | QR | 通过酉 Givens 旋转做正交分解后回代 |

### 现状分析

| 组件 | 现状 | 本任务需要补齐的能力 |
| --- | --- | --- |
| `cann/ops-sparse` | `sparse/gtsv_interleaved_batch/arch35/` 已有 FP32 `aclsparseSgtsvInterleavedBatch`（仅 Thomas，algo=0），数据布局与 950 支持已就绪；`sparse/gtsv2/arch35/`、`sparse/cgtsv2/arch35/` 已有三对角求解与 complex64 数值基础 | 新增 complex64 版本 `aclsparseCgtsvInterleavedBatch` 及 `_bufferSizeExt`；扩展 algo=0/1/2；复用既有交错寻址与 128B workspace 约定；新增公共声明/导出、UT/ST、文档 |
| 公共复数 ABI | `include/cann_ops_sparse.h` 已有 `aclsparseComplex`（x/y，8 字节，偏移 0/4），Cgtsv2 等已在用 | 按任务书定义 `aclsparseComplex64`（real/imag，8 字节，偏移 0/4，布局断言），与既有类型二进制兼容、零拷贝互操作 |
| 测试与构建 | `test/` 按算子分目录，`build.sh` 统一构建 | 新增 complex64 UT/ST、ATK 固定/随机套件、性能与内存采集 |

### 功能分析

- 数组长度均为 `m*batchCount` 个 complex64；逻辑 shape `[m,batchCount]`，元素 `(i,b)` 位于 `i*batchCount+b`，**不是**按系统连续存储。
- 边界：`m>=1`、`batchCount>0`；`dl[0][b]=0`、`du[m-1][b]=0`（物理数组仍含 `m*batchCount` 个元素）。
- 求解从 `x` 原地址读回，`dl/d/du` 调用前后逐元素不变。
- `workspace` 查询与执行使用同一 `algo/m/batchCount`；执行地址 128 字节对齐；查询大小、对齐、不足均需覆盖。
- 非法 `algo` 明确拒绝，不得静默替换算法；algo=0 的奇异/病态/不适用输入单列诊断。
- 异步跟随 handle 绑定 stream，不添加设备全局同步；尺寸乘积/字节计算溢出、空指针、设备/shape/dtype/别名/资源不足均检查。

# 需求分析（required）

## 需求描述

在 `cann/ops-sparse` 新增 complex64 公共接口 `aclsparseCgtsvInterleavedBatch_bufferSizeExt` 与 `aclsparseCgtsvInterleavedBatch`，实现交错批量三对角求解的三种算法（Thomas、部分选主元 LU、QR），交付 Ascend C kernel、workspace 查询、错误码、UT/ST、ATK 验收与文档。

## 需求拆解

1. **公共 ABI**：`aclsparseComplex64` 布局断言；两个函数声明/导出；`bufferSizeExt` 的系数指针为 `const`、求解接口为可写指针但实现保证系数不变；algo 映射与错误语义。
2. **三种算法**：Thomas 前向消元/回代；部分选主元 LU（行交换、RHS 同步置换）；QR（酉 Givens 旋转、fill-in 处理、回代）；复数除法统一采用 Smith 缩放算法，开方/hypot 采用缩放避免中间溢出。
3. **交错布局与批隔离**：`i*batchCount+b` 寻址；端点零约束；每 batch 独立，互不串扰；RHS 原位覆盖。
4. **Host 与 workspace**：校验、algo 分派、按 algo 计算 workspace、128B 对齐、查询/执行一致性、异步与错误传播。
5. **精度/性能/内存**：ATK 固定 200 + 随机 800；每例 `GPU Kernel 中位 / NPU Kernel 中位 >= 0.3`；额外 HBM 峰值门槛与 >500 MiB I/O 路线；按 algo 分别记录。
6. **交付与合入**：ops-sparse 代码/测试/文档 PR，`task_submission/1~4` 材料。

## 外部接口设计与调用方式

两个 public C 接口见“详细设计-接口设计”。调用方式为公共 C 接口直调（ACLNN 风格），handle 绑定设备与 stream；查询同步返回字节数，求解异步入队。

## 内部接口模块

Host 校验/algo 分派/workspace 规划、Device 求解 kernel（按 algo 模板）、公共复数 ABI/工具函数（Smith 除法、hypot/开方）、UT/ST 与 ATK 工程；模块间以 handle/stream、状态码和 workspace 约定交互。

## 算子模型设计（Ascend C 算子原型）

本任务为 ops-sparse 公共 C ABI 算子，不注册 Ascend C 自定义算子原型与算子信息库；算子原型即两个 C 函数声明，参数顺序与 cuSPARSE `CgtsvInterleavedBatch` 对齐（仅替换公共复数类型、handle 与状态码）。

# 详细设计（required）

## 算子分析

### 数学公式

对每个 batch `b`：

$$
A^{(b)} x^{(b)} = \text{rhs}^{(b)},\qquad
A^{(b)}_{i,i-1}=\text{dl}[i,b],\quad
A^{(b)}_{i,i}=\text{d}[i,b],\quad
A^{(b)}_{i,i+1}=\text{du}[i,b]
$$

**Thomas（algo=0）**：令 `d'[0]=d[0]`，对 `i=1..m-1`：

$$
w_i=\frac{\text{dl}[i]}{d'[i-1]},\quad
d'[i]=\text{d}[i]-w_i\,\text{du}[i-1],\quad
\text{rhs}[i]-=w_i\,\text{rhs}[i-1]
$$

回代：

$$
x[m-1]=\frac{\text{rhs}[m-1]}{d'[m-1]},\qquad
x[i]=\frac{\text{rhs}[i]-\text{du}[i]\,x[i+1]}{d'[i]}
$$

`d'`（及可选的 `w`/`c'`）存于 workspace，`dl/d/du` 保持只读。

**部分选主元 LU（algo=1）**：对三对角带状矩阵做行交换的带状高斯消元。第 `i` 步在 `{i, i+1}` 中按模选择主元，交换行（连同 RHS），消元得到 `L`（下带宽 1）与 `U`（主对角 + 3 条上对角，行交换导致上带宽扩展）；随后前代/回代。主元索引与 `U` 存于 workspace。

**QR（algo=2）**：用酉 Givens 旋转逐行消除 `dl`：

$$
G_{i-1,i}=\begin{bmatrix}c & s\\ -\bar{s} & c\end{bmatrix},\quad c\in\mathbb{R},\ s\in\mathbb{C},\quad c^2+|s|^2=1
$$

选择 `r = hypot(|a|,|b|)`（缩放实现），使旋转后下对角为零；对 `R` 与 RHS 同步变换。三对角 QR 的 fill-in 使 `R` 具有主对角 + 2 条上对角（共 3 条），回代按 3 对角带求解。相位约定在实现中固定，由 CPU Golden 校准；酉旋转的相位不影响最终解。

**复数除法（Smith）**：对所有除法使用分情况缩放：

$$
\text{if } |a|\ge|b|:\ t=b/a,\ \text{den}=a+b t,\ q=\left(\frac{c+d t}{\text{den}},\frac{d-c t}{\text{den}}\right)
$$
$$
\text{else}:\ t=a/b,\ \text{den}=a t+b,\ q=\left(\frac{c t+d}{\text{den}},\frac{d t-c}{\text{den}}\right)
$$

避免 `a^2+b^2` 中间溢出；开方/`hypot` 同样采用缩放。

### 支持数据类型

- 仅 `complex64`（`aclsparseComplex64`，双 FP32 分量，8 字节，偏移 0/4）；不支持混合 dtype。
- 索引/尺寸为 host `int`/`size_t`；所有 `m*batchCount` 与字节计算用 64 位中间量并拒绝溢出。
- 普通有限值输入要求矩阵非奇异且适合所选算法；特殊值/奇异/病态输入单列诊断。

### 支持形状与布局

- `m>=1`、`batchCount>=1`；逻辑 `[m,batchCount]`，物理 offset `i*batchCount+b`。
- 端点零：`dl[0][*]=0`、`du[m-1][*]=0`。
- 支持 `m=1/2/3` 小阶边界；`batchCount=1` 与批大小变化；非方阵不适用（系统均为方阵）。
- 系数数组求解前后逐位不变；`x` 原位更新；数组间不允许不支持的重叠别名。

## 接口设计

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

约定：

- 求解接口的 `dl/d/du` 按对标 ABI 声明为可写指针，但实现**不得修改**其内容；不得改为 `const` 以隐藏 ABI 差异。
- `algo`：0 Thomas、1 部分选主元 LU、2 QR；`algo<0 || algo>2` 返回 `ACL_SPARSE_STATUS_INVALID_VALUE`；未来未实现枚举返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`。
- `workspace` 至少为查询值且 128B 对齐；查询与执行必须使用同一 `algo/m/batchCount`；`m=1` 时返回 0、`workspace` 可为空。
- 查询忽略设备指针（可为 NULL），只校验 host 标量与输出指针。
- 错误码：空 handle、非法参数、未对齐/不足 workspace、kernel 入队失败分别返回明确状态。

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

与既有 `aclsparseComplex` 二进制布局一致，可零拷贝互操作；若目标分支不允许匿名 struct，则退化为 `{float real, imag;}` 并用 `memcpy` 适配。

## 算子实现

### 总体架构

```mermaid
flowchart LR
    A[调用方] --> B[bufferSizeExt：按 algo 计算 workspace]
    B --> C[分配 128B 对齐 workspace]
    A --> D[aclsparseCgtsvInterleavedBatch]
    D --> E[Host 校验 / algo 分派 / tilingKey]
    E --> F0[Kernel algo=0：Thomas 前向+回代]
    E --> F1[Kernel algo=1：部分选主元 LU]
    E --> F2[Kernel algo=2：QR Givens + 回代]
    F0 --> G[RHS 原位写回]
    F1 --> G
    F2 --> G
```

### Host 侧设计

1. **校验**：handle 非空且设备一致；`m>=1`、`batchCount>=1`；`m*batchCount` 与字节计算无溢出；`bufferSizeInBytes`/`workspace` 非空（m>1）；128B 对齐；数组指针非空；不允许重叠别名。
2. **algo 分派**：0/1/2 分别选择不同 tilingKey/kernel；非法值拒绝，绝不静默替换；查询与执行使用同一 algo。
3. **workspace 公式**（`W = alignUp(m*batchCount, 64)`，单位元素）：
   - algo 0：`2*W*8` 字节（`d'` 与 `w/c'`），向上取整到 128B；`m=1` 返回 0。
   - algo 1：`5*W*8 + 4*W` 字节（`U` 的 4 条对角 + 乘子 + 主元索引），向上取整到 128B。
   - algo 2：`3*W*8` 字节（`R` 的 3 条对角），向上取整到 128B。
   - 上限核算：最大验收规模 `m*batchCount` 约 1.05M 元素时，algo 1 约 44 MiB，低于 112 MiB L2 门槛；运行时按实际规模查询并记录。
4. **分核与 tiling**：按 batch 切块，每核处理一个 batch chunk（chunk 大小 `max(1, min(64, ceil(batchCount/AIV)))`），使 `batchCount` 较大时满核、较小时仍能分散到多核；行方向顺序推进（算法本身顺序依赖），每行对 chunk 内 batch 做向量化复数运算。**tilingKey 规划**：按 algo（0/1/2）+ `m` 边界（1/2/3/一般）+ 是否满足 128B 对齐生成，kernel 侧模板分派。
5. **异步与生命周期**：kernel 入队 handle 绑定 stream；不添加全局同步；workspace 由调用方管理，kernel 生命周期内有效；错误通过状态码/流同步传播。

### Kernel 侧设计

1. **数据访问**：对固定行 `i`，`dl/d/du/x` 的 chunk 内 batch 元素连续（步长 8 字节），一次搬入 UB 后向量化处理；系数只读，结果直接写回 `x` 原位；中间因子写入 workspace。
2. **algo=0 Thomas**：`d'`、`w` 写入 workspace；每行：`w=dl/d'prev`（Smith 除法），`d'=d-w*du_prev`，`x-=w*x_prev`；回代 `x[i]=(x[i]-du[i]*x[i+1])/d'[i]`。端点零不参与。
3. **algo=1 部分选主元 LU**：逐行维护 `U` 的 4 条上对角；第 `i` 步在 `{i,i+1}` 选择模最大主元，交换行（含 RHS 与已生成因子），用 Smith 除法消元；主元索引存 workspace；前代/回代按带状结构完成。奇异/近奇异按 IEEE 传播，单列诊断。
4. **algo=2 QR**：逐行对 `(i-1,i)` 构造酉 Givens，`r=hypot(|a|,|b|)` 缩放计算，`c=|a|/r`、`s` 按固定相位约定（实现时由 CPU Golden 校准）；同步旋转 `R` 的三条上对角与 RHS；fill-in 只保留 3 条上对角；回代。
5. **小阶边界**：`m=1/2/3` 走专用模板，避免越界取 `dl/du`；`m=1` 退化为 `x=x/d`。
6. **特殊值**：NaN/Inf 按 IEEE 运算传播；Smith 除法在 0/Inf/NaN 组合下按冻结规则处理；不额外加奇异保护（与对标语义一致），但在报告中分类记录。

### 与标杆实现的对比

| 维度 | 现有 SgtsvInterleavedBatch（FP32） | cuSPARSE CgtsvInterleavedBatch | 本设计 | 差异与原因 |
| --- | --- | --- | --- | --- |
| 类型 | FP32 | complex64 | complex64 | 新增复数运算与 Smith 除法 |
| algo | 仅 Thomas | 0/1/2 | 0/1/2 | 按任务书扩展三种算法，禁止静默替换 |
| 布局 | `i*batchCount+b` | 相同 | 相同 | 复用既有交错寻址 |
| 系数保护 | 只读 | 可写声明但不应修改 | 可写声明、实现只读 | 满足 ABI 与“系数不变”验收 |
| workspace | Thomas 专用 | 按 algo 查询 | 按 algo 三套公式 | 查询/执行一致、128B 对齐 |

参考源码：`sparse/gtsv_interleaved_batch/arch35/`（FP32 Thomas）、`sparse/cgtsv2/arch35/`（complex64 数值基础）、`include/cann_ops_sparse.h`（Sgtsv ABI 与错误码约定）。本任务实现拟落在 `sparse/gtsv_interleaved_batch/arch35/` 的 complex64 分支。

## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Ascend 950PR / 950DT（arch35） | √ |

## 算子约束限制

- 仅 `complex64`、仅交错布局；不支持转置、StridedBatch、分组独立尺寸、广播、多 RHS。
- `m>=1`、`batchCount>=1`；端点零由调用方保证；`m*batchCount` 与字节计算不得溢出。
- 求解接口的 `dl/d/du` 为可写声明但实现不得修改；`x` 原位覆盖。
- `workspace` 128B 对齐、容量不小于查询值；`m=1` 返回 0。
- 非法 algo 明确拒绝；Thomas 不承诺任意矩阵稳定，奇异/病态单列诊断。

# 可维可测分析

## 精度标准/性能标准/内存标准

| 验收标准 | 要求 | 标准来源 |
| --- | --- | --- |
| 精度 | ATK 固定 200 + 随机 800；complex64 实/虚分量分别按 FP32 混合容差 `atol=rtol=2^-13`、匹配率 ≥0.99、最大有限绝对误差 `max(1e-2, 32*ULP)`；CPU Golden 用 complex128 求解并复核残差；系数逐元素不变；NaN/Inf/奇异单列 | 任务书 3.2 节；混合容差标准 |
| 性能 | 203 条冻结用例；每例 `GPU solve Kernel 中位 / NPU solve Kernel 中位 >= 0.3`；同 algo GPU 基线，不得用 StridedBatch/其它 algo 代替；预热 ≥10、采样 ≥30；Event 参考 | 任务书 3.3 节；cuSPARSE 12.6.3 |
| 内存 | 额外峰值 `<= max(16 MiB, 1.5 × GPU 对照)`；>500 MiB I/O 按峰值比 ≤1.5 或 workspace ≤112 MiB/≤L2 路线；按 algo 分别提交 workspace 公式与证据 | 任务书 3.4 节 |
| 设备执行 | 求解全部 kernel 在 NPU；ATK 直接调用公共接口；输入指纹与 SHA256 记录 | 任务书 3.1/3.5 节 |

> 设计阶段仅冻结口径；实测数据在 `task_submission/1~4` 中提交。任务书给出的 GPU 数值仅作为冻结基线，不在设计文档中预填 NPU 实测值。

## 测试设计

1. **ATK**：`test_cases/accuracy_fixed_200.json` + `test_cases/accuracy.yaml`（随机 800，独立种子）；固定/随机均覆盖三种 algo、m/batchCount、交错布局、特殊值；逐例保存 seed、采样参数、algo、比较器、后端。
2. **ACC 场景**：
   - ACC-001 交错稳定短系统：`m=257,batchCount=32`，algo=0/1/2，严格对角占优，已知解构造 RHS，核对交错寻址、复数误差、残差、系数不变。
   - ACC-002 长系统多批：`m=2048,batchCount=64`，algo=1/2，条件数受控，检查长向量、批间无串扰。
   - ACC-003 非幂次边界：`m=63,batchCount=17`，algo=0/1/2，稳定数据；另设选主元/接近奇异行为约定用例，检查非幂次、非法枚举、输入保护。
3. **专项**：端点零、`m=1/2/3`、`batchCount=1`、非法 algo、workspace 查询/128B 对齐/不足、尺寸溢出、空指针、设备/shape/dtype、别名、stream 异步、重复调用、RHS 每次还原后结果一致、系数逐位不变、批隔离。
4. **性能/内存**：203 例同 algo 采集，Kernel 明细关联单次调用；内存按 algo 记录 baseline/peak/extra 与分配追踪。

## 兼容性分析

- 新增 complex64 接口与既有 FP32 `aclsparseSgtsvInterleavedBatch` 并存，不修改既有 ABI；公共头增量声明回归既有调用者编译。
- 复用既有交错寻址、128B workspace、错误码体系；complex64 分支与 FP32 分支隔离，避免回归。
- 本任务不新增 ops-math 算子原型/算子信息库条目；调用框架为公共 C 接口直调。

## 风险与应对

| 风险 | 影响 | 应对 |
| --- | --- | --- |
| 复数除法中间溢出 | 精度/特殊值失败 | 全路径 Smith 缩放；hypot/开方缩放；特殊值专项 |
| 部分选主元行交换扩展上带宽 | 实现错误/越界 | 固定 U 为 4 条上对角；UT 覆盖交换链 |
| QR 相位约定不一致 | Golden 对比偏差 | 相位固定并由 complex128 Golden 校准；只比较解，不比较中间 R |
| batchCount 小导致并行度低 | 性能不达标 | batch chunk 自适应（8/16/32/64），小 batch 时一核一批；逐例 profiler 调优 |
| Thomas 病态输入 | 结果不可预期 | 任务书允许单列诊断；普通用例用对角占优数据；不伪造通过率 |

## 交付件与合入计划

| 交付项 | 内容 |
| --- | --- |
| ops-sparse | complex64 公共声明/导出、host/kernel/workspace、UT/ST、文档 |
| 验收材料 | ATK 200+800、complex128 Golden、残差/系数保护、203 性能清单、内存证据 |
| PR 计划 | 设计文档 PR（本文件）→ 开发/自验 → 代码 PR 合入 `cann/ops-sparse` |

## 附录：修订记录

| 日期 | 版本 | 说明 |
| --- | --- | --- |
| 2026-12-09 | v1.0.0 | 初版：三种 algo、交错布局、workspace 与验收口径 |