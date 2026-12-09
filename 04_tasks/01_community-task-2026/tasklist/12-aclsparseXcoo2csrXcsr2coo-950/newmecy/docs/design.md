# 需求背景（required）

## 需求来源

在图神经网络（GNN）、大规模稀疏图计算以及科学计算等前沿场景中，稀疏矩阵通常以坐标格式（COO, Coordinate）构建边列表，而在实际执行按行聚合、稀疏矩阵乘稠密矩阵（SpMM）以及稀疏矩阵向量乘（SpMV）时，又必须转换为压缩稀疏行格式（CSR, Compressed Sparse Row）以实现高效的连续内存访问与行区间并行划分；反之，在坐标访问、矩阵转置与框架布局转换等场景中，则需要将 CSR 行指针重新展开为 COO 坐标。

目前在昇腾 950（Ascend 950PR / 950DT）平台上，图邻接矩阵准备与 SpMM 一阶反向传播（$A^T @ G$）过程中，`aten::_convert_indices_from_coo_to_csr` 与 `aten::_convert_indices_from_csr_to_coo` 存在 CPU 回退现象，且缺乏统一的异步设备侧集成、双轴坐标融合输出与固定拓扑转置结构复用机制，导致频繁产生主机-设备（D2H/H2D）往返以及重复准备开销。为此，昇腾开源社区发起 `aclsparseXcoo2csr 与 aclsparseXcsr2coo 算子开发（950）` 任务，旨在基于 `ops-sparse` 公共接口、Ascend C 内核与 PyTorch `PrivateUse1` 扩展，实现全链路设备侧高性能索引转换与 SpMM 反向结构复用。

## 背景介绍

### aclsparseXcoo2csr 与 aclsparseXcsr2coo 类算子实现现状分析

1. **底层 C 接口与框架集成现状**：
   - `ops-sparse` 仓中已有基础 `int32` 单轴转换接口 `aclsparseXcoo2csr` 与 `aclsparseXcsr2coo`，但在昇腾 950 平台上尚未全面接通 PyTorch 2.10 ATen 入口（默认及 `.out` 重载）。
   - 在已有兼容性回归环境中（CANN `9.2.0-beta.2` + PyTorch `2.10.0` + `torch_npu 2.10.0.post6`），两个 ATen 索引转换接口存在回退至 CPU 执行的问题。
2. **位宽与双轴输出能力缺口**：
   - PyTorch 图神经网络与稀疏张量默认广泛使用 `int64` 索引，而底层高性能 C 内核主要面向 `int32` 设计，缺少设备侧范围校验、安全窄化（`int64 -> int32`）与扩宽（`int32 -> int64`）路径。
   - 现有 `aclsparseXcsr2coo` C 接口仅展开压缩行轴，ATen 适配需要同时生成展开轴与原列索引轴（`[2, nnz]`，并支持 `transpose` 交换最后两轴），若采用多次拷贝与临时缓冲会产生额外 Launch 开销与峰值内存。
3. **SpMM 反向重复转换开销**：
   - 固定拓扑图训练中，`torch.sparse.mm(A, dense)` 的一阶反向 $A^T @ G$ 每次迭代均可能重复触发转置与索引转换准备，亟需引入拓扑结构校验与转置结构缓存复用路径。

### aclsparseXcoo2csr 与 aclsparseXcsr2coo 类算子功能分析

1. **COO → CSR 转换（`aclsparseXcoo2csr` / `aten::_convert_indices_from_coo_to_csr`）**：
   - 接收按行非递减排列的一维（或零维单项）零基 COO 行索引 `cooRowInd[nnz]` 与逻辑行数 `m`（即 `size`），统计每行元素个数并计算前缀和，输出长度为 `m + 1` 的 CSR 行指针 `csrRowPtr`。
2. **CSR → COO 转换（`aclsparseXcsr2coo` / `aten::_convert_indices_from_csr_to_coo`）**：
   - 接收零基 CSR 行指针 `crow_indices[m + 1]` 与列索引 `col_indices[nnz]`，展开行区间生成行坐标 `r[nnz]`，并在 ATen 适配层依据 `transpose` 属性输出 `[2, nnz]`（或批输入 `[batch_rank + 2, col_indices.numel()]`）的双轴坐标张量。
3. **双向位宽与异步执行**：
   - 完整支持 `int32` 与 `int64` 索引输入，依据 `out_int32` 决定输出位宽（`True` 输出 `int32`，省略或 `False` 输出 `int64`），并在当前设备与执行流（Stream）上异步完成计算与写回。

---

# 需求分析（required）

## 需求描述

本任务需要完成以下四个维度的开发与交付：
1. **底层 C 接口与 Ascend C 内核复用及优化**：
   - 保持 `aclsparseXcoo2csr` 与 `aclsparseXcsr2coo` 的公共 ABI 兼容与 `idxBase`（0/1）语义，接通当前流异步执行；
   - 优化 `int32` 转换路径，减少临时内存分配与 Kernel 启动次数，支持融合双轴输出写入。
2. **PyTorch ATen 适配（`PrivateUse1`）**：
   - 注册并接通 `aten::_convert_indices_from_coo_to_csr`、`aten::_convert_indices_from_coo_to_csr.out`、`aten::_convert_indices_from_csr_to_coo`、`aten::_convert_indices_from_csr_to_coo.out`；
   - 支持 `int32` / `int64` 输入与 `out_int32=True/False` 输出，支持非连续输入视图、合法非连续 `out`、零维单项输入及批输入分发，所有合法范围内的计算与位宽转换均在 NPU 设备侧执行，无 CPU 回退。
3. **SpMM 反向结构复用**：
   - 针对固定拓扑的 `torch.sparse.mm(A, dense)` 反向 `A.T @ grad_output`，提供转置结构缓存或等效设备路径，在设备、形状、位宽及稀疏结构不变时直接复用，仅更新 `values` 时使用新值，结构变化时自动重建。
4. **全量验证与交付**：
   - 通过官方 ATK 工具生成与运行固定 200 条 + 随机 800 条精度用例（原生与 Torch 双套件）、203 条冻结性能用例以及峰值内存与多流并发验证，输出完整自验证报告与日志。

## 需求拆解

- **核心接口定义**：
  - Torch Schema：
    - `aten::_convert_indices_from_coo_to_csr(Tensor self, int size, *, bool out_int32=False) -> Tensor`
    - `aten::_convert_indices_from_coo_to_csr.out(Tensor self, int size, *, bool out_int32=False, Tensor(a!) out) -> Tensor(a!)`
    - `aten::_convert_indices_from_csr_to_coo(Tensor crow_indices, Tensor col_indices, *, bool out_int32=False, bool transpose=False) -> Tensor`
    - `aten::_convert_indices_from_csr_to_coo.out(Tensor crow_indices, Tensor col_indices, *, bool out_int32=False, bool transpose=False, Tensor(a!) out) -> Tensor(a!)`
  - 原生 C API：
    - `aclsparseStatus_t aclsparseXcoo2csr(aclsparseHandle_t handle, const int* cooRowInd, int nnz, int m, int* csrRowPtr, aclsparseIndexBase_t idxBase);`
    - `aclsparseStatus_t aclsparseXcsr2coo(aclsparseHandle_t handle, const int32_t* csrRowPtr, int64_t nnz, int64_t m, int32_t* cooRowInd, aclsparseIndexBase_t idxBase);`
- **边界与异常约束**：
  - 空输入（`nnz == 0`）：COO→CSR 写满 `m + 1` 个零（或 `idxBase`）；`m == 0` 仅允许 `nnz == 0`，输出长度为 1；CSR→COO 输出 `[2, 0]`，输入与保护区不变。
  - 位宽溢出保护：任何需窄化为 `int32` 的值超出 `[INT32_MIN, INT32_MAX]`（如 `int64` 索引 $\ge 2^{31}$）时严禁静默截断，必须明确报错拒绝。
  - `out` 重载契约：返回调用方原 `out` 对象，严格校验 `dtype`、NPU 设备一致性、合法 `stride`/`resize` 及别名重叠。

---

# 详细设计（required）

## 算子分析

### 数学公式

1. **COO → CSR**：
   设输入为按行非递减排列的行索引序列 $R = [r_0, r_1, \dots, r_{\text{nnz}-1}]$，逻辑行数为 $m$，基址为 $b \in \{0, 1\}$：
   $$\text{count}[i] = \sum_{p=0}^{\text{nnz}-1} \mathbb{I}(r_p - b = i), \quad i \in [0, m-1]$$
   $$\text{csrRowPtr}[0] = b, \quad \text{csrRowPtr}[i+1] = \text{csrRowPtr}[i] + \text{count}[i], \quad \text{csrRowPtr}[m] = \text{nnz} + b$$
   重复行号完整计数，空行满足 $\text{csrRowPtr}[i+1] = \text{csrRowPtr}[i]$。

2. **CSR → COO**：
   设输入为零基行指针 $\text{crow}[0 \dots m]$ 与列索引 $\text{col}[0 \dots \text{nnz}-1]$：
   $$\forall i \in [0, m-1], \forall p \in [\text{crow}[i], \text{crow}[i+1]), \quad r[p] = i + b$$
   ATen 适配层（$b=0$）构造双轴输出 $O$：
   - 当 `transpose == False`：$O[0, :] = r[:], \quad O[1, :] = \text{col}[:]$；
   - 当 `transpose == True`：$O[0, :] = \text{col}[:], \quad O[1, :] = r[:]$。

### 支持数据类型

| 算子/入口 | 输入索引类型 | 输出索引类型 | 内部标量/计算类型 |
| :--- | :--- | :--- | :--- |
| `aclsparseXcoo2csr` | `int32_t` (`const int*`) | `int32_t` (`int*`) | `int32_t` |
| `aclsparseXcsr2coo` | `int32_t` (`const int32_t*`) | `int32_t` (`int32_t*`) | `int64_t` (`nnz`, `m`) / `int32_t` |
| ATen `coo_to_csr` | `int32` / `int64` | `int32` (`out_int32=True`) / `int64` (`out_int32=False`) | 设备侧 `int32` / `int64` Cast 与校验 |
| ATen `csr_to_coo` | `int32` / `int64` | `int32` (`out_int32=True`) / `int64` (`out_int32=False`) | 设备侧 `int32` / `int64` Cast 与双轴融合 |

### 支持形状

- **COO → CSR**：
  - `self`：一维 `[nnz]`（允许合法非连续视图）或零维标量 `[]`（视作单项）；
  - `size`（$m$）：非负整数标量，$m \ge 0$；输出形状为 `[size + 1]`。
- **CSR → COO**：
  - `crow_indices`：一维 `[m + 1]`（或批输入 `[..., m + 1]`）；
  - `col_indices`：一维 `[nnz]`（或批输入 `[..., nnz]`）；
  - 输出形状：一维主路径为 `[2, nnz]`；批输入路径为 `[batch_rank + 2, col_indices.numel()]`，`transpose` 交换最后两个稀疏坐标轴。

---

## 算子实现

### 实现方案

整体架构分为 **Ascend C Kernel 层**、**ops-sparse Host/Tiling 层**、**PyTorch PrivateUse1 适配层** 与 **SpMM 反向转置缓存层** 四部分，全部计算与位宽转换均在 NPU AI Vector Core（AIV）上异步完成。

#### 3.2.1 host侧设计：

##### tiling策略：
- **COO → CSR**：根据 `nnz` 与 `m` 的规模动态选择策略。当 `nnz == 0` 时直接走零值填充快速路径；当 `nnz > 0` 时，按 AIV 核数对 `nnz` 进行均匀分段，先在各核局部统计或二分查找行边界（利用 `cooRowInd` 非递减有序特性，直接定位每个行号 $r$ 的起始与结束位置 $\text{lower\_bound} / \text{upper\_bound}$，避免高开销全局原子直方图冲突）。
- **CSR → COO**：按 `m`（行数）或 `nnz`（非零元数）进行负载均衡切分。当行数较多且每行较短时按行切分；当存在超长行（长尾分布）时，采用基于 `crow_indices` 的 Merge-Path / 二分搜索按 `nnz` 均分，确保每个核处理的输出元素数基本一致。

##### 任务均分：
- 获取昇腾 950 物理 AIV 核心数 $N_{\text{core}}$，计算有效使用核数 $\text{usedCore} = \min(N_{\text{core}}, \lceil \text{totalWork} / \text{minTile} \rceil)$。
- 每个核分配连续的全局索引区间 $[\text{startIdx}, \text{endIdx})$，多余的余数任务均匀分配给前 $\text{totalWork} \bmod \text{usedCore}$ 个核。

##### 批量搬运：
- 利用 Ascend C `DataCopy` / `DataCopyPad` 接口实现 32 字节对齐的连续向量化搬运；
- 对于非连续输入视图（如 `stride != 1`），在 ATen 适配层或 Kernel 内通过带步长搬运/Gather 策略直接读取，避免额外调用整张量的 `.contiguous()` 产生冗余显存峰值。

##### 1. 分核策略：
- 全部采用纯 Vector（`KERNEL_TYPE_AIV_ONLY`）分核，规避 Cube 单元启动开销。
- 小规模用例（如 `nnz <= 2048`）收缩 `blockDim` 至单核或少量核，降低多核调度与同步延迟；大规模用例（如 `nnz = 8388608`）打满全部 AIV 核心以饱和 HBM 带宽。

##### 2. 数据分块和内存优化策略：
- **片上 UB 空间规划**：单核 Unified Buffer 按双缓冲（Ping-Pong）模式划分输入缓存、输出缓存与临时索引缓存，单次搬运块大小对齐 32B/256B 边界。
- **零额外全局工作区（Zero/Minimal Workspace）**：COO→CSR 基于有序二分查找行边界直接写入 `csrRowPtr`，无需全局直方图 Workspace；CSR→COO 直接将展开的行索引与列索引写入目标输出，L2 缓存与 HBM 额外峰值严格控制在 `max(16 MiB, 1.5 × 对照额外峰值)` 以内。

##### 3. tilingkey规划策略：
通过 `tilingKey` 编码区分执行路径，消除 Kernel 内部冗余分支：
- `Bit 0~1`：方向与模式（`0`: COO2CSR，`1`: CSR2COO_SINGLE，`2`: CSR2COO_DUAL_FUSED）；
- `Bit 2`：`transpose` 标志（`0`: False，`1`: True）；
- `Bit 3~4`：输入/输出位宽组合（`int32->int32`, `int64->int32`, `int32->int64`, `int64->int64`）；
- `Bit 5`：非连续步长标志（`0`: 连续，`1`: 非连续）。

##### 数据检测：
- **Host 侧前置校验**：
  - 校验 `handle`、`m >= 0`、`nnz >= 0`、指针非空（非空边界下）、`idxBase` 合法性；
  - Torch 入口校验 `dtype`（仅 `int32`/`int64`）、`device` 一致性、`out` 张量形状/步长/别名合法性；
  - 若 `nnz > INT32_MAX` 或 `m > INT32_MAX` 且请求 `int32` 输出，直接抛出异常拒绝执行。
- **Device 侧范围与结构校验**：
  - 对 `int64` 输入窄化至 `int32` 前，在 AIV 上并行检查元素是否落在 `[0, INT32_MAX]` 合法区间，并将越界状态标志写入轻量状态位；
  - 校验 `crow_indices[0] == 0`、`crow_indices[m] == nnz` 及非递减单调性，发现损坏偏移时按契约报错。

#### 3.2.2 kernel侧设计：

1. **COO → CSR 核心流水**：
   - 利用输入 `cooRowInd` 非递减有序的特性，每个核负责行区间 $[r_{\text{start}}, r_{\text{end}})$；
   - 对边界行号在 `cooRowInd` 上执行向量化二分查找，直接得到每行对应的起始偏移并加上 `idxBase`，通过 `DataCopy` 写回 `csrRowPtr`；
   - 若为 `int64` 输入/输出，在寄存器与 UB 中直接使用昇腾 950 支持的 AIV `int64` 加法与 `int32 <-> int64` `Cast` 指令完成位宽转换，无需额外 Kernel Launch。

2. **CSR → COO 双轴融合流水**：
   - 核内读取负责区间的 `crow_indices`，展开生成行号序列 `r`；
   - 在融合路径（`CSR2COO_DUAL_FUSED`）中，同步读取对应区间的 `col_indices`，根据 `transpose` 标志将 `(r, col)` 或 `(col, r)` 直接写入输出 `[2, nnz]` 的对应行偏移位置，将原本需要两次独立操作（展开行轴 + 拼接列轴）合并为单次 Kernel 执行，显著减少 Launch 开销与中间显存占用。

3. **SpMM 反向转置结构复用设计**：
   - 维护轻量级转置结构缓存表，以稀疏张量的 `(device, shape, dtype, crow_ptr/nnz_version)` 作为拓扑指纹；
   - 在 `torch.sparse.mm(A, dense)` 反向计算 $A^T @ G$ 时，若拓扑指纹命中且版本号未变，直接复用已缓存的转置 CSR 结构并绑定当前最新的 `values`；若边结构变化或张量释放，则自动失效并重建，支持多 Stream 并发安全。

---

## 支持硬件

- **目标硬件平台**：昇腾 950 系列 NPU（`Ascend 950PR`、`Ascend 950DT`）；
- **硬件规格特征**：L2 Cache 容量 112 MiB（117,440,512 字节），AI Vector Core 支持 `int64` 标量/向量加法及 `int32` 与 `int64` 双向 `Cast` 指令；
- **软件环境**：CANN `9.2.0-beta.2` 及以上版本、PyTorch `2.10.0`、`torch_npu 2.10.0.post6`、`ops-sparse` 公共库。

---

## 算子约束限制

1. `cooRowInd` 必须为按行非递减排列的有序行索引，且所有有效行号须满足 $0 \le r_p - b < m$。
2. `crow_indices` 必须满足首元素为 0（或 `idxBase`）、单调非递减、末元素等于 `nnz`。
3. 任何需要窄化为 `int32` 的索引或尺寸若超出 `int32` 表示范围（如 `int64` 索引 $\ge 2^{31}$），算子将明确报错拒绝，禁止静默截断。
4. 原生裸 C 接口（`aclsparseXcoo2csr` / `aclsparseXcsr2coo`）的输出缓冲区容量由调用方保证；ATen `.out` 接口遵循 PyTorch 的 `resize`、设备一致性与非重叠别名约束。

---

# 可维可测分析

## 精度标准/性能标准

### 1. 精度验证标准

- **整数索引转换精度**：
  - 使用官方 ATK 工具执行固定 200 条 + 随机 800 条用例（覆盖原生 C 与 Torch 套件）。
  - 要求两个方向的全部整数输出、`shape`、`dtype`、`device`、元素顺序、重数以及 `.out` 返回对象身份与独立 CPU Golden **逐项完全一致**（100% 精确匹配，任一不符即判失败）。
  - 覆盖空输入（`nnz=0`, `m=0`）、零维单项、非连续输入/输出、`transpose=True/False`、`int64` 边界及越界拒绝专项。
- **SpMM 前向与一阶反向（$A^T @ G$）数值精度**：
  - 对标 CPU `float64` 独立 Golden，采用混合容差标准（`abs(actual - golden) <= atol + rtol * abs(golden)`，元素匹配率 $\ge 0.99$）：
    - **FP32**：`atol = rtol = 2^-13`，最大有限绝对误差 $\le \max(10^{-2}, 32 \cdot \text{ULP}(g_{\text{low}}))$；
    - **BF16**：`atol = rtol = 2^-7`，最大有限绝对误差 $\le \max(10^{-1}, 32 \cdot \text{ULP}(g_{\text{low}}))$。

### 2. 性能验证标准

- **GPU 标杆比对（`int32` 冻结 203 条用例）**：
  - 对标 CUDA 12.6.3 `cuSPARSE` 与 PyTorch 2.10.0 `cu126` ATen，至少 10 次预热后取 30 次以上正式采样中位数，满足：
    $$\frac{\text{GPU Kernel 总耗时中位数}}{\text{NPU Kernel 总耗时中位数}} \ge 0.3$$
- **同机优化对照与 SpMM 反向复用**：
  - 在 950PR 上对比融合优化路径与未融合路径，验证 Kernel 启动次数与临时缓冲减少；
  - 验证固定拓扑下 `A.T @ grad_output` 稳态 60 次中位耗时优于未缓存路径。
- **峰值内存约束**：
  - 额外峰值 HBM 占用不超过 `max(16 MiB, 1.5 × 对照额外峰值)`；
  - 当输入输出物理存储超过 500 MiB 时，NPU 实际峰值不超过 GPU 的 1.5 倍（或工作区不超过 112 MiB L2 容量），并通过 100 轮创建/执行/释放验证零内存泄漏。

## 兼容性分析

1. **接口与 ABI 兼容**：
   - 保持 `aclsparseXcoo2csr` 与 `aclsparseXcsr2coo` 既有公共 C ABI、参数类型及 `idxBase`（0/1）语义完全兼容，不影响已有调用方。
2. **框架与版本兼容**：
   - 完整适配 PyTorch `2.10.0` ATen schema 与 `PrivateUse1` 分发机制，正确处理 `out` 重载的元数据校验与异步流（非默认流、跨流事件与多流并发）语义。
   - 对超出已有内核合法范围且请求 `int64` 输出的合法 Torch 调用，保持与冻结版本一致的兼容行为并单列回归。
