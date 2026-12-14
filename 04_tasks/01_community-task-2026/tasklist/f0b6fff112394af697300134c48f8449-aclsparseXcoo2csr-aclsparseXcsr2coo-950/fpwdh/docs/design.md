# 需求背景（required）

## 需求来源

本设计文档对应 2026 年 12 月 CANN 社区任务「aclsparseXcoo2csr 与 aclsparseXcsr2coo 算子 Torch 适配（950）」。

- 任务中心：<https://www.hiascend.com/activities/task-center/details/f0b6fff112394af697300134c48f8449>
- 任务书：`aclsparse_coo_csr_torch_950_task_doc.md`（随任务下发）
- 合入仓：`cann/ops-sparse`，<https://gitcode.com/cann/ops-sparse>（底层转换、Torch 适配、测试、文档）
- 硬件：昇腾 950PR / 950DT；功能、性能、精度、内存均在 950PR 正式验收
- 软件基线：CANN `9.2.0-beta.2`、PyTorch `2.10.0`、torch_npu `2.10.0.post6`
- 验收工具：官方 ATK，<https://gitcode.com/AscendTest/ATK>

## 背景介绍

### 算子来源与对标接口

本任务完成 COO 行索引压缩为 CSR 行指针、CSR 行指针展开为 COO 坐标的设备侧转换，分别对标 `cusparseXcoo2csr` 与 `cusparseXcsr2coo`，并适配 Torch：

```text
aten::_convert_indices_from_coo_to_csr(
    Tensor self, int size, *, bool out_int32=False) -> Tensor
aten::_convert_indices_from_coo_to_csr.out(
    Tensor self, int size, *, bool out_int32=False, Tensor(a!) out) -> Tensor(a!)

aten::_convert_indices_from_csr_to_coo(
    Tensor crow_indices, Tensor col_indices, *, bool out_int32=False, bool transpose=False) -> Tensor
aten::_convert_indices_from_csr_to_coo.out(
    Tensor crow_indices, Tensor col_indices, *, bool out_int32=False, bool transpose=False,
    Tensor(a!) out) -> Tensor(a!)
```

设备侧复用现有 C 接口（int32 索引）：

```cpp
aclsparseStatus_t aclsparseXcoo2csr(
    aclsparseHandle_t handle, const int* cooRowInd,
    int nnz, int m, int* csrRowPtr, aclsparseIndexBase_t idxBase);

aclsparseStatus_t aclsparseXcsr2coo(
    aclsparseHandle_t handle, const int32_t* csrRowPtr,
    int64_t nnz, int64_t m, int32_t* cooRowInd, aclsparseIndexBase_t idxBase);
```

### 现有实现与源码路径分析

| 组件 | 现状 | 本任务需要补齐的能力 |
| --- | --- | --- |
| `cann/ops-sparse` | `sparse/coo2csr/arch35/`、`sparse/csr2coo/arch35/` 已有 int32 内核与 host（`*_host.cpp`/`*_kernel.cpp`/tiling data）；公共头已声明 `aclsparseXcoo2csr`、`aclsparseXcsr2coo`；AI Core 路径可用，但 Torch 侧存在 CPU 回退（任务书观测） | 在既有目录扩展 int64 输入/输出与双轴输出能力；接通当前 stream；Torch 适配注册到 `PrivateUse1`；补齐 out/default 两入口与性能优化 |
| Torch 适配位置 | 任务书要求在 ops-sparse 内完成 Torch Extension/注册（与 `torch_extension/`、`torch_npu/` 现有工程模式一致） | 两个 ATen 转换的 NPU 实现、meta/out 推导、int32/int64 双位宽、batch 合法分发与既有语义回归 |
| 模型集成 | 图邻接常以 int64 COO 构建，SpMM 反向 `Aᵀ @ G` 需要转置 CSR；固定拓扑下重复准备开销明显 | 复用转置结构或等效设备路径；结构变化失效、仅值更新复用；首次/稳态分别报告 |

### 功能语义分析

**COO→CSR**：输入 `self[nnz]` 为按行非递减排列的零基 COO 行索引，`size=m` 为逻辑行数；零维整数输入按单项行索引处理。输出：

```text
count[r] = 输入 self 中等于 r 的元素数量
crow_indices[0] = 0
crow_indices[r+1] = crow_indices[r] + count[r]
crow_indices[m] = nnz
```

重复行号完整计数；空行产生相等相邻偏移；`nnz=0` 写满 `m+1` 个零；`m=0` 仅允许空输入，输出长度 1。COO 排序与同坐标 values 求和由上游 `coalesce()` 完成，行指针压缩保持存储项数与行分布；高层转换保持列索引与 values 对应。

**CSR→COO**：对零基 `crow_indices[m+1]` 与 `col_indices[nnz]`，当 `crow_indices[i] <= p < crow_indices[i+1]` 时 `r[p]=i`；默认输出 `stack([r, col_indices])` 形状 `[2,nnz]`；`transpose=True` 输出 `stack([col_indices, r])`；保留存储顺序与重数，空行不产生坐标，`nnz=0` 仍检查完整元数据。

**批输入**：固定 PyTorch 版本接受的批输入输出形状为 `[batch_rank+2, col_indices.numel()]`，其中 `batch_rank = col_indices.dim()-1`，各 batch 坐标轴在前，最后两轴为稀疏坐标轴；`transpose` 交换最后两轴。声明范围外的合法批输入沿用原有分发。

**位宽**：两个方向的默认/out 重载均接受 int32 或 int64 索引；输出位宽由 `out_int32` 决定（`True` → int32，省略/False → int64）。调用现有 int32 内核前校验尺寸、容量、字节运算与可窄化范围；必要时在设备侧完成窄化/扩宽。请求 int32 输出但结果不可表示时明确报错；超出既有内核合法范围且请求 int64 输出的合法 Torch 调用按冻结版本兼容行为处理并单列回归。

# 需求分析（required）

## 需求描述

在 `cann/ops-sparse` 完成 `aclsparseXcoo2csr` / `aclsparseXcsr2coo` 的底层扩展与 Torch 适配：两个 ATen 接口的默认与 `out` 入口均注册到 `PrivateUse1`，支持 int32/int64 输入、两种输出位宽、`transpose`、非连续输入/输出、合法批输入；`out` 返回调用方原对象并遵循 resize/dtype/device/stride/别名契约；实现转置结构复用优化并完成精度/性能/内存验收。

## 需求拆解

1. **底层转换**：int32 内核复用与当前 stream 接通；int64 输入/输出扩展；COO→CSR 直方图+前缀和；CSR→COO 完整双轴输出与 `transpose`；范围检查与溢出拒绝。
2. **Torch 注册**：两个 ATen 接口 default/out 共 4 个入口注册；meta/尺寸/dtype 推导；`out` resize 与别名；batch 合法分发回退；已有同名后端归属统一。
3. **异步与生命周期**：当前设备/当前流、跨流事件、临时缓冲生命周期、并发隔离；正式验收覆盖非默认流与多流。
4. **SpMM 反向结构复用**：固定拓扑复用转置 CSR；仅 values 更新时复用结构；结构变化重建；缓存容量/失效/释放/并发安全；首次与稳态成本分别报告。
5. **性能**：两方向各 203 条冻结用例，int32 正式门槛 `GPU Kernel 中位 / NPU Kernel 中位 >= 0.3`；int64 专项按同卡纯设备路径对照；优化前后对比（临时缓冲/启动次数/峰值内存/完整 COO→CSR→SpMM 准备链路）。
6. **精度**：整数结构/位宽/轴序/元数据逐项精确；SpMM 前向与 `Aᵀ @ G` 按 FP32 `2^-13`、BF16 `2^-7` 混合容差；模型集成 80 步训练回归。

### 外部接口设计与调用方式

ATen 四个入口与两个 C 接口见“接口与注册设计”。调用方式为：公共 C 接口直调（ops-sparse）+ PyTorch ATen（PrivateUse1，default/out）；声明范围外批输入回退原分发。

### 内部接口模块

Host 校验/位宽策略/范围检查、COO→CSR kernel、CSR→COO 双轴 kernel、Torch 适配/注册、SpMM 转置结构缓存；模块间以张量元数据、当前流与状态码交互。

### 算子模型设计（Ascend C 算子原型）

本任务为 ops-sparse 公共 C ABI 算子与 ATen 转换适配，不注册 Ascend C 自定义算子原型与算子信息库；算子模型为两方向索引转换函数及四条 ATen schema。


# 详细设计（required）

## 算子分析

### 数学公式

**COO→CSR**：

$$
\text{count}[r]=\sum_{p=0}^{nnz-1}\left[\text{self}[p]=r\right],\quad
\text{crow}[0]=0,\quad
\text{crow}[r+1]=\text{crow}[r]+\text{count}[r],\quad
\text{crow}[m]=nnz
$$

**CSR→COO**：

$$
r[p]=i \iff \text{crow}[i]\le p<\text{crow}[i+1],\quad
\text{out}=\begin{cases}
\left[r;\ \text{col\_indices}\right], & \text{transpose}=\text{False}\\
\left[\text{col\_indices};\ r\right], & \text{transpose}=\text{True}
\end{cases}
$$

**SpMM 反向（模型集成专项）**：

$$
\frac{\partial L}{\partial X} = A^{\mathsf T} G,\qquad A\in\mathbb{R}^{n\times n}\text{ 固定稀疏结构}
$$

固定拓扑下复用 `Aᵀ` 的转置 CSR（或等效设备预处理），仅 values 变化时更新数值，结构变化时重建。

### 支持数据类型与形状

| 数据 | 类型 | 说明 |
| --- | --- | --- |
| COO 行索引 | int32 / int64 | 一维 `[nnz]` 或零维单项；非递减、零基（设备验收固定零基） |
| `size` | int64 属性 | 非负；容量/字节运算不溢出 |
| CSR 行指针 | int32 / int64 | `[m+1]`，首值 0、非递减、末值 nnz |
| 列索引 | int32 / int64 | `[nnz]`，与偏移匹配 |
| 输出 | int32（`out_int32=True`）/ int64 | COO→CSR `[size+1]`；CSR→COO `[2,nnz]`（或批形状） |
| `transpose` | bool | 仅 CSR→COO |
| 批维 | 任意合法 batch shape | 输出 `[batch_rank+2, nnz]`；超出声明范围回退原分发 |

## 接口与注册设计

### ATen 注册

- 在 ops-sparse 的 Torch 适配层注册 `aten::_convert_indices_from_coo_to_csr`、`.out`、`aten::_convert_indices_from_csr_to_coo`、`.out` 的 `PrivateUse1` 实现；默认入口可结构化转到 out 入口。
- `out`：返回调用方原对象，遵循 resize、dtype（由 `out_int32` 与 out 实际 dtype 共同校验）、device、stride 与别名契约；不允许与输入重叠。
- meta：根据输入 shape/dtype 与 `size` 推导输出 shape/dtype/stride，支持 `torch.compile` 跟踪。
- 已有同名后端注册统一归属，记录适配的 PyTorch 版本；不重复注册。

### 底层 C 接口扩展

保留既有 `aclsparseXcoo2csr`（int32）、`aclsparseXcsr2coo`（int32 数组、int64 尺寸）签名；新增内部 `xcoo2csr64` / `xcsr2coo64` 内核入口（不改变公开 C ABI，除非评审要求公开 64 位版本）：

```cpp
// 内部扩展（示例）
aclsparseStatus_t aclsparseXcoo2csr_64(
    aclsparseHandle_t handle, const int64_t* cooRowInd,
    int64_t nnz, int64_t m, int64_t* csrRowPtr, aclsparseIndexBase_t idxBase);

aclsparseStatus_t aclsparseXcsr2coo_64(
    aclsparseHandle_t handle, const int64_t* csrRowPtr,
    int64_t nnz, int64_t m, int64_t* cooRowInd, aclsparseIndexBase_t idxBase);
```

若公共 ABI 需要扩展，按“声明、实现、导出、文档、兼容性测试”同步更新，已有调用者保持兼容。

### 位宽策略

| 输入 | 请求输出 | 路径 |
| --- | --- | --- |
| int32 | int32 | 复用既有 int32 内核（零拷贝） |
| int32 | int64 | 设备侧扩宽输出（内核模板或直接 64 位写） |
| int64 | int64 | 64 位内核；`size/nnz` 在合法范围时与 int32 路径结果一致 |
| int64 | int32 | 先做值域检查（所有行指针/展开值 ≤ `INT32_MAX`），不可表示则报错；可表示时窄化输出 |
| 超 int32 内核范围 | int64 | 走 64 位内核；若冻结版本要求回退，则按兼容行为单列回归 |

所有窄化/扩宽在设备侧完成，避免 D2H/H2D 往返；Host 仅做标量范围预检与元数据校验。

## 算子实现

### 总体架构

```mermaid
flowchart LR
    A[torch._convert_indices_* 默认/out] --> B[ATen Dispatcher（PrivateUse1）]
    B --> C[ops-sparse Torch 适配层：dtype/stream/out/meta]
    C --> D{方向}
    D -->|coo→csr| E[直方图 + 前缀和内核]
    D -->|csr→coo| F[区间展开 + 双轴写出内核]
    E --> G[输出 int32/int64]
    F --> G
    C --> H[SpMM 反向：转置结构缓存]
    H --> I[复用/重建 + AᵀG 设备路径]
```

### Kernel 侧设计

**1. COO→CSR**

- **直方图**：按 `self` 元素读行号。小块 `m`（可驻留 UB/共享内存）时每核维护私有直方图，核间归并；大 `m` 时按行段分核，将输入行号分桶到对应核，或使用设备侧全局计数 + 原子加（整数精确）。
- **前缀和**：对 `count[0..m-1]` 做块内 + 跨核前缀和，得到 `crow[1..m]`；`crow[0]=0`（或 base）。
- **写出**：按输入 dtype/输出 dtype 模板化，直接写 int32 或 int64 行指针；`m=0` 时写单个 0；`nnz=0` 写 `m+1` 个 0。
- **零维输入**：按单项行索引处理（`nnz=1`），与冻结规则一致。

**2. CSR→COO**

- **区间展开**：以行为单位并核，每行 `i` 将其区间 `[crow[i], crow[i+1])` 填为 `i`；长行按块内并行填充。区间长度由相邻偏移相减得到，天然处理空行（长度 0）。
- **双轴输出**：单 kernel 同时写两轴：默认轴 0 写展开行号、轴 1 拷贝 `col_indices`；`transpose=True` 时交换。输出按 out stride 写，支持非连续 `out`；批输入按 batch 维网格步进，避免多次启动。
- **值保真**：列索引原样拷贝（不排序、不去重、不合并）；显式零与 values 位模式在高层保持（本接口只处理索引，values 由框架侧保持）。
- **int64**：64 位偏移读取、64 位展开值写入；int32 输出前做设备侧可表示性检查（`crow` 末值 ≤ INT32_MAX 且所有值可表示），否则返回明确错误。

### Host 与 Torch 适配层设计

1. **参数校验**：dtype（int32/int64）、device、维度（COO→CSR 为一维或零维；CSR→COO 主路径 `crow [m+1]`、`col [nnz]`）、`size>=0`、`crow` 首值/单调性/末值与 nnz 一致性（设备侧校验，错误状态回读）、输入输出不重叠、`out` 容量与 dtype。
2. **batch 分发**：`col_indices.dim()-1 > 0` 时按声明范围走批路径；超出声明范围的合法批输入调用原有分发（不改变语义），并在测试中回归。
3. **out/resize**：`out` 尺寸不匹配时按框架规则 resize；非连续 out 按 stride 写入；`out` dtype 必须与 `out_int32` 一致。
4. **stream 与临时缓冲**：绑定当前设备/当前流；直方图/前缀和临时缓冲经 workspace 或框架 allocator，生命周期覆盖 kernel；跨流事件与并发隔离在 UT/ST 验证。
5. **注册与回退**：Dispatcher 表与 profiler 证明正式入口可达且无 CPU 计算回退；原型同步路径仅用于定位，不进入正式注册。

### SpMM 反向结构复用

- 在图稀疏邻接（COO/CSR）与 `torch.sparse.mm` 反向路径上，缓存 `Aᵀ` 的转置 CSR 结构：键为 `(device, shape, dtype, 结构指纹)`；结构指纹由 `crow/col` 指针 + 版本计数 + 尺寸构成。
- **仅 values 更新**（结构不变、版本变化）：复用转置结构，仅更新数值；**结构变化**：失效重建；张量释放/地址复用：通过存储弱引用与版本计数识别，避免误用旧结构。
- 多 stream：缓存条目按 stream 记录事件依赖；跨流复用插入等待事件；并发调用互斥或分桶。
- 报告首次准备、常驻缓存与稳态执行成本；缓存容量上限与淘汰策略单列。

### 与标杆实现的对比

| 维度 | PyTorch 2.10 CUDA / cuSPARSE | 本设计 | 差异与原因 |
| --- | --- | --- | --- |
| COO→CSR | ATen 结构化实现，CUDA 走设备扫描/直方图 | 直方图 + 前缀和；int32/int64 模板 | 复用现有 int32 内核，扩展 64 位与当前流 |
| CSR→COO | 区间展开/索引映射 | 逐行区间填充 + 单 kernel 双轴写出 | 融合双轴写、减少启动与临时缓冲，支持 transpose/批维 |
| 位宽 | 默认 int64 输出，可选 int32 | 相同，另加设备侧可表示性检查 | 避免截断；不可表示时明确拒绝 |
| 反向 SpMM | 每次重建转置结构 | 固定拓扑复用转置 CSR，结构变化失效 | 减少重复准备；任务书要求的优化项 |
| 能力边界 | 完整 ATen 语义 | 声明范围内 int32/int64 + 两方向；范围外批输入回退原分发 | 保持既有语义与兼容性 |

参考源码：PyTorch `v2.10.0` 的 `aten/src/ATen/native/native_functions.yaml`、`aten/src/ATen/native/TensorConversions.cpp`、`aten/src/ATen/native/sparse/SparseCsrTensorMath.cpp`；本任务实现拟落在 `sparse/coo2csr/arch35/`、`sparse/csr2coo/arch35/`，Torch 适配位于 ops-sparse 的 Torch Extension/注册位置。


## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Ascend 950PR / 950DT（arch35） | √ |

## 算子约束限制

- 设备验收固定零基；`base=1` 的 C 接口能力保留并按既有行为回归。
- CSR 行指针必须合法（首值、非递减、末值 = nnz）；损坏偏移/越界/别名明确报错。
- COO→CSR 输入行号必须非递减且在 `[0,size)`；不合法输入按冻结规则拒绝。
- `out_int32=True` 但结果不可表示时拒绝；超 64 位/容量溢出拒绝。
- `out` 不允许与输入重叠；`index` 不参与求导。

# 可维可测分析

## 精度标准/性能标准/内存标准

| 验收标准 | 要求 | 标准来源 |
| --- | --- | --- |
| 精度 | 两方向全部整数输出、shape、dtype、device、顺序、重数与 `out` 对象身份逐项完全一致；空输入核对全部行指针或 `[2,0]` 元数据；输入/保护区不变；SpMM 前向与 `Aᵀ@G`：FP32 `atol=rtol=2^-13`、BF16 `2^-7`，匹配率 ≥0.99，最大有限误差 `max(1e-2/1e-1, 32*ULP)` | 任务书 3.2 节；混合容差标准 |
| 性能 | 两方向各 203 条冻结用例；int32 正式门槛 `GPU Kernel 中位 / NPU Kernel 中位 >= 0.3`；≥30 次采样中位、预热 ≥10；报告 Event 与 Host 同步端到端；默认入口与预分配 out 分别计时 | 任务书 3.3 节；GPU ATen 2.10.0 `cu126` / cuSPARSE 12.6.3 |
| int64 专项 | 同卡纯设备路径对照，报告端到端 Kernel 中位、Event、Kernel 数与位宽转换开销；正式 GPU 比率门槛只适用于 int32 冻结清单 | 任务书 3.3 节 |
| 内存 | 额外峰值 `<= max(16 MiB, 1.5 × 对照)`；int64 按 8 字节/元素核算；转置缓存常驻字节单列；>500 MiB I/O 按任务书路线举证 | 任务书 3.4 节 |
| 模型集成 | 原脚本 int64 邻接回归；`512×512` 图、`512×32` 特征前向与 `Aᵀ@G`；FP32/BF16 AMP 80 步训练，梯度有限、参数更新 | 任务书 3.5 节 |

> 设计阶段仅冻结口径；实测数据在 `task_submission/2.1~4.2` 中提交。任务书给出的历史诊断（FP32 928.26→512.86 µs、BF16 739.08→341.01 µs）仅作为优化方向参考，不作为本设计实测结论。

## 测试设计

1. **ATK 套件**：两方向各原生 + Torch 两套，固定 200 + 随机 800；覆盖 int32/int64 输入、默认/out 重载、两种输出位宽、零维 COO、两种 `transpose`、连续/非连续输入、合法非连续输出、空行/全空/单元素/长行/长尾/幂次边界；批输入按既有分发回归；覆盖 `int64` 索引 `2^32` 请求 int32 的拒绝。
2. **代表场景**：
   - COO→CSR：ACC-001 `size=512,nnz=2560`（2048 边 + 512 自环），int64 输入默认输出；ACC-002 `size=257`，连续空行、集中非零、非连续行号视图；ACC-003 int32 `size=0,1,4096` 的空索引/零维单项/容量边界。
   - CSR→COO：ACC-001 int64 邻接 `m=n=512,nnz=2556,H=32`，FP32 values，实际 `torch.sparse.mm` 入口（含反向 `Aᵀ@G` 与固定拓扑复用）；ACC-002 `m=7,nnz=6` 首/中/尾空行、两种 transpose；ACC-003 int32 偏移/列号接近 `INT32_MAX`、空输入、批回归、显式 `out_int32=True`。
3. **专项**：`out` 对象身份、非连续 out、输入保护、重复调用一致、范围拒绝、多 stream/跨流事件、缓存失效/values 更新/释放后重建、异常释放。
4. **设备路由**：Dispatcher 表 + profiler，证明 default/out 可达、声明范围内 int32/int64 与输出位宽均无 CPU 计算回退；记录 D2H/H2D 与全局同步证据。

## 兼容性分析

- 保留既有 C ABI；新增 64 位内部入口/公共扩展时同步声明、导出、文档与兼容性测试，既有调用者零改动。
- Torch 注册统一归属，已有同名后端不重复注册；声明范围外批输入回退原分发，语义回归。
- 构建沿用 ops-sparse 现有 `build.sh` 与 950 架构目录；`torch_extension` 打包/加载方式不变。

- 本任务在 ops-sparse 公共 C ABI 层实现，不新增 ops-math 算子原型/算子信息库条目；调用框架为公共 C 接口直调 + PyTorch Extension（ops-sparse）。

## 风险与应对

| 风险 | 影响 | 应对 |
| --- | --- | --- |
| int64 输入范围检查不全 | 结果错误/越界 | Host 标量预检 + 设备侧校验；`2^32` 拒绝用例固化 |
| 批输入分发破坏既有语义 | 回归失败 | 声明范围外回退原分发；保留回归套件 |
| `out` 非连续/别名冲突 | 元数据或结果错误 | 按 stride 写；Host 别名校验；UT 覆盖 |
| 转置缓存误用旧结构 | 数值错误 | 结构指纹 + 版本计数 + 存储弱引用；结构变化强制重建 |
| 多 stream 缓存竞争 | 数据竞争 | 事件依赖 + 分桶/互斥；并发测试 |
| 优化后性能仍不达标 | 验收失败 | 单/双轴融合、减少启动与临时缓冲；逐例 profiler 定位 |

## 交付件与合入计划

| 交付项 | 内容 |
| --- | --- |
| ops-sparse | 底层转换扩展、Torch 适配/注册、SpMM 反向结构复用、测试（`test/coo2csr`、`test/csr2coo`）、文档 |
| 验收材料 | 两方向 ATK 固定/随机工程、独立 Golden、性能/内存采集与报告、模型集成日志 |
| PR 计划 | 设计文档 PR（本文件）→ 开发/自验 → 代码 PR 合入 `cann/ops-sparse` |

## 附录：修订记录

| 日期 | 版本 | 说明 |
| --- | --- | --- |
| 2026-12-09 | v1.0.0 | 初版：两方向语义、注册、位宽、缓存复用与验收口径 |