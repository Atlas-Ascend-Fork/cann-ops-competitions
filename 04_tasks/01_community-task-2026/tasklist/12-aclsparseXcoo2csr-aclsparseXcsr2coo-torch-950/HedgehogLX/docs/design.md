# aclsparseXcoo2csr 与 aclsparseXcsr2coo 算子开发与 Torch 适配（950）设计文档

> **贡献者**：`HedgehogLX`  
> **目标硬件**：Ascend 950PR / Ascend 950DT（`arch35` / `dav-3510`，正式验收硬件 `950PR`）  
> **目标代码仓**：`https://gitcode.com/cann/ops-sparse`  
> **核心目录**：`sparse/coo2csr/arch35/`、`sparse/coo2csr/torch_extension/`、`sparse/csr2coo/arch35/`、`sparse/csr2coo/torch_extension/`、`sparse/spmm/torch_extension/`、`test/coo2csr/`、`test/csr2coo/`

---

# 1. 需求背景（required）

## 1.1 需求来源

图神经网络（GNN）与大规模稀疏科学计算通常以 COO 边列表构建图邻接关系，再转换为 CSR 行指针以执行按行聚合和稀疏矩阵乘法（SpMM）；而在坐标访问、矩阵转置（如 SpMM 一阶反向 `Aᵀ @ grad_output`）以及框架稀疏布局转换中，又频繁需要执行 CSR 行指针到 COO 双轴坐标的展开。

在昇腾 950 平台上，PyTorch 2.10（`torch_npu`）对 `aten::_convert_indices_from_coo_to_csr` 与 `aten::_convert_indices_from_csr_to_coo` 及其 `.out` 重载尚未接通 NPU 设备侧实现，导致默认回退至 CPU 执行，引入显著的主机往返（D2H/H2D）与同步瓶颈；同时，现有 `ops-sparse` 中的底层 `int32` 实现仍存在多 Kernel 启动、原子写争用、Workspace 受限与长尾分布负载不均等问题，且 SpMM 一阶反向在固定图拓扑下每步重复执行转置结构准备。

## 1.2 现状分析与核心痛点

结合 `cann/ops-sparse` 现有 `arch35` 实现与 `torch_extension` 架构分析，当前存在以下关键瓶颈：

1. **`coo2csr` 现有实现瓶颈（`sparse/coo2csr/arch35/`）**：
   - 采用 `aclrtMemsetAsync(workspace)` + `CountRows`（GM 原子加 `asc_atomic_add`）+ 3 阶段前缀和（`Local -> Blocks -> Correct`），单次调用涉及 4～5 次设备任务下发。
   - 依赖 `m * 4B + aivCoreNum * 4B` 的 handle workspace；当行数 `m = 1,048,576` 时仅行计数数组即达 4 MiB，叠加 `blockTotals` 超过 handle 默认 4 MiB workspace 上限，触发 `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`。
   - 仅支持连续 `int32` 单一形态，不支持 strided 视图及 `int64` 索引直通。
2. **`csr2coo` 现有实现瓶颈（`sparse/csr2coo/arch35/`）**：
   - 现有 SIMT 路径按行数 `m` 均分核间任务，面对幂律图/长尾分布（例如少量超级节点包含数十万非零边，而其余行近乎为空）时，单个线程串行回写超长行，引发严重负载不均（P-002 类场景退化剧烈）。
   - 原生接口仅输出单轴行坐标 `cooRowInd`，无法在单次 Kernel 内融合写入 `[2, nnz]` 双轴坐标及 `transpose` 交换与非连续 stride 输出。
3. **Torch ATen 接口缺失与 `int64` 图索引回退**：
   - 尚未在 `PrivateUse1` 注册 `aten::_convert_indices_from_coo_to_csr`、`.out` 与 `aten::_convert_indices_from_csr_to_coo`、`.out`。
   - 原生图模型默认使用 `int64` 邻接索引，需在保证无静默截断的前提下实现 `int32` / `int64` 索引输入及 `out_int32=True/False`/省略的全设备侧路径。
4. **SpMM 一阶反向重复转置准备**：
   - `sparse/spmm/torch_extension/spmm_backward.py` 当前对 `mat2.requires_grad` 每步执行 `sparse.mH` → `to_sparse_csr()`，反复触发 CSC→COO→Sort→CSR 链路，带来高额稳态反向开销。

---

# 2. 需求分析（required）

## 2.1 需求描述与功能矩阵

本任务面向昇腾 950（950PR/950DT）完成以下端到端能力交付：

| 工作项 | 交付能力与验收要求 |
|---|---|
| 原生 C 接口优化与兼容 | 保持 `aclsparseXcoo2csr`、`aclsparseXcsr2coo` 公共签名、返回码及 `base 0/1` 语义 100% 兼容，重构为 0-Workspace 单 Kernel 通用高性能实现，接入当前 stream 异步执行 |
| Torch ATen 设备路径 | 在 `PrivateUse1` 注册两方向 `default` 与 `out` 共 4 个 ATen 重载，全面支持 `int32`/`int64` 索引输入与 `out_int32=True/False`/省略输出位宽，覆盖非连续输入/输出视图、零维单项输入、空行/全空边界与 `out` 别名/resize/dtype/device 契约 |
| 设备侧范围校验与兼容边界 | 在任何需窄化到 `int32` 的路径上严禁静默截断，在设备侧完成无截断值域及结构校验并精确报错；合法批维输入（`dim > 1`）按 PyTorch 2.10 原有分发语义回归；超 `int32` 合法 `int64` 输出调用保持版本兼容并单列回归 |
| 融合双轴与性能路径 | CSR→COO 单 Kernel 融合生成 `[2, nnz]` 双轴坐标，支持 `transpose=False/True`、任意合法输入/输出 stride 与位宽转换，消除临时缓冲与多次 Kernel 启动 |
| SpMM 反向转置结构复用 | 在 `sparse/spmm/torch_extension/` 实现固定拓扑的设备侧转置 CSR 结构复用，支持 `int32`/`int64` 索引与 `FP32`/`BF16` 数值、仅更新 `values` 复用拓扑、结构变更自动失效重建、张量释放/地址复用检测及多 stream 并发安全 |

## 2.2 数学语义与边界定义

### COO → CSR
- 输入：按行非递减排序的一维 COO 行索引 `self[nnz]`（允许零维整数标量输入按单项处理），逻辑行数 `size = m >= 0`。
- 输出：`crow_indices[m + 1]`，满足：
  $$\text{count}[r] = \left|\{k \in [0, \text{nnz}) : \text{self}[k] = r\}\right|, \quad \text{crow\_indices}[0] = 0, \quad \text{crow\_indices}[r + 1] = \text{crow\_indices}[r] + \text{count}[r], \quad \text{crow\_indices}[m] = \text{nnz}$$
- 原生 C 接口支持 `idxBase ∈ {0, 1}`，输出偏移整体加 `idxBase`；Torch 接口固定零基。
- 边界：`nnz = 0` 时写满 `m + 1` 个 `idxBase`；`m = 0` 仅允许 `nnz = 0`，输出长度 `1`（值为 `idxBase`）；重复行号完整计数，连续空行产生相等相邻偏移。

### CSR → COO
- 输入：零基压缩行指针 `crow_indices[m + 1]` 与列索引 `col_indices[nnz]`（原生 C 接口仅输入 `crow_indices[m + 1]` 并支持 `idxBase ∈ {0, 1}`）。
- 展开语义：对每个 $p \in [0, \text{nnz})$，唯一确定行号 $i \in [0, m)$ 使得 $\text{crow\_indices}[i] \le p < \text{crow\_indices}[i + 1]$，令 $r[p] = i$。
- Torch 输出：`transpose=False` 输出 `stack([r, col_indices])`，`transpose=True` 输出 `stack([col_indices, r])`，形状 `[2, nnz]`；保留存储项顺序与重数，空行不产生坐标；`nnz = 0` 仍检查完整元数据并返回形状 `[2, 0]`。
- 批输入：当 `crow_indices.dim() > 1`（`batch_rank = col_indices.dim() - 1 > 0`），按 PyTorch 2.10 原有批分发契约返回形状 `[batch_rank + 2, col_indices.numel()]`，且 `transpose` 交换最后两个稀疏坐标轴。

## 2.3 接口定义

### ATen Schema（复用 PyTorch 2.10 已有定义，禁止重复 `DEF`）
```text
aten::_convert_indices_from_coo_to_csr(Tensor self, int size, *, bool out_int32=False) -> Tensor
aten::_convert_indices_from_coo_to_csr.out(Tensor self, int size, *, bool out_int32=False, Tensor(a!) out) -> Tensor(a!)
aten::_convert_indices_from_csr_to_coo(Tensor crow_indices, Tensor col_indices, *, bool out_int32=False, bool transpose=False) -> Tensor
aten::_convert_indices_from_csr_to_coo.out(Tensor crow_indices, Tensor col_indices, *, bool out_int32=False, bool transpose=False, Tensor(a!) out) -> Tensor(a!)
```

### 原生 C 接口与内部扩展 ABI
- 保持原有公开接口签名与符号完全不变：
  - `aclsparseStatus_t aclsparseXcoo2csr(aclsparseHandle_t handle, const int* cooRowInd, int nnz, int m, int* csrRowPtr, aclsparseIndexBase_t idxBase);`
  - `aclsparseStatus_t aclsparseXcsr2coo(aclsparseHandle_t handle, const int32_t* csrRowPtr, int64_t nnz, int64_t m, int32_t* cooRowInd, aclsparseIndexBase_t idxBase);`
- 扩展多类型/步长/双轴融合设备接口（放置于 `libops_sparse.so` 导出符号并同步更新头文件与文档），供 Torch Extension C++ Wrapper 直接在当前 `aclrtStream` 下发单 Kernel，彻底消除冗余的 `contiguous()`、`cast` 和 `stack` 启动：
  - `aclsparseCoo2CsrExt(...)`：支持 `int32`/`int64` 输入输出位宽组合、任意输入/输出元素步长 `inStride`/`outStride`、可选设备侧越界/溢出状态标志写回；
  - `aclsparseCsr2CooDualExt(...)`：单 Kernel 融合展开行索引与搬运列索引到目标双轴张量，支持 `int32`/`int64` 输入输出组合、`transpose`、输入 `crowStride`/`colStride` 与输出 `outRowStride`/`outColStride`、可选设备侧越界/单调性/溢出状态标志写回。

---

# 3. 详细设计（required）

## 3.1 总体架构与文件布局

严格遵循 `ops-sparse/torch_extension/cann_ops_sparse/docs/torch_extension_guidelines.md`：

```text
ops-sparse/
├── include/
│   └── cann_ops_sparse.h                        # 保持原 API 兼容；声明扩展接口（如需公开）
├── sparse/
│   ├── coo2csr/
│   │   ├── arch35/
│   │   │   ├── coo2csr_tiling_data.h            # 零 workspace 单 Kernel Tiling 结构
│   │   │   ├── coo2csr_kernel.h                 # 原生 int32 + 扩展模板 kernel_do 声明
│   │   │   ├── coo2csr_kernel.cpp               # Ascend C SIMT 有序二分+自适应扫描单 Kernel
│   │   │   └── coo2csr_host.cpp                 # Host 参数校验、自适应分核与 launch
│   │   └── torch_extension/
│   │       ├── __init__.py                      # 导入触发 PrivateUse1 注册
│   │       ├── coo2csr.py                       # Coo2CsrOpBuilder + ATen default/out 注册
│   │       └── csrc/coo2csr.cpp                 # ATen 校验、DeviceGuard、异步 launch、设备错误检查
│   ├── csr2coo/
│   │   ├── arch35/
│   │   │   ├── csr2coo_tiling_data.h            # NNZ-Balanced 分块 Tiling 结构
│   │   │   ├── csr2coo_kernel.h                 # 单轴原生 + 融合双轴扩展 kernel_do 声明
│   │   │   ├── csr2coo_kernel.cpp               # Ascend C SIMT NNZ-Balanced Upper-Bound 单 Kernel
│   │   │   └── csr2coo_host.cpp                 # Host 校验、自适应分核与 launch
│   │   └── torch_extension/
│   │       ├── __init__.py                      # 导入触发 PrivateUse1 注册
│   │       ├── csr2coo.py                       # Csr2CooOpBuilder + ATen default/out 注册
│   │       └── csrc/csr2coo.cpp                 # ATen 校验、DeviceGuard、异步 launch、批维回退
│   └── spmm/
│       └── torch_extension/
│           ├── spmm_backward.py                 # 接入固定拓扑转置 CSR 缓存与值更新复用
│           └── transpose_cache.py               # 设备侧转置结构缓存、版本/弱引用校验、LRU与并发管理
├── torch_extension/
│   └── cann_ops_sparse/docs/zh/
│       ├── api_list.md                          # 同步更新支持列表
│       ├── coo2csr.md                           # COO->CSR Torch API 文档
│       └── csr2coo.md                           # CSR->COO Torch API 文档
└── test/
    ├── coo2csr/                                 # 原生 GTest + Torch 契约/精度/性能/泛化测试
    └── csr2coo/                                 # 原生 GTest + Torch 契约/精度/SpMM反向/泛化测试
```

## 3.2 `coo2csr` 底层算法与 Kernel 设计（零 Workspace 单 Kernel）

### 3.2.1 算法原理：Sorted Lower-Bound + Adaptive Run-Scan
充分利用 COO 行索引按行非递减排列的数学性质，摒弃原有的 `memset + atomic_add histogram + 3-pass prefix sum` 方案：
- 令逻辑目标行索引 `target(r) = r + idxBase`，对于任意 $r \in [0, m]$，CSR 行指针满足：
  $$\text{csrRowPtr}[0] = \text{idxBase}, \quad \text{csrRowPtr}[m] = \text{nnz} + \text{idxBase}$$
  $$\text{csrRowPtr}[r] = \text{idxBase} + \min\left\{k \in [0, \text{nnz}] : k = \text{nnz} \text{ 或 } \text{cooRowInd}[k \cdot \text{inStride}] \ge r + \text{idxBase}\right\}$$
- **全核均衡行切分（通用公式，无 shape 特化）**：
  - 总需写入输出项数为 $R = m + 1$。
  - 获取硬件 AIV 核数 `aivCoreNum = GetAivCoreCount()`，根据 $R$ 自适应确定启动 `numBlocks` 与每核线程数 `threadsPerBlock`（对齐到 warp 大小 32，小规模如 $R \le 1024$ 时仅启动 1 个 Block，避免空核调度延迟；中大规模占满全部 `aivCoreNum` 核并行）。
  - 记总活跃线程数 $T = \text{numBlocks} \times \text{threadsPerBlock}$，第 `gid` 个线程负责连续行段 $[r_0, r_1)$：
    $$q = \lfloor R / T \rfloor, \quad \text{rem} = R \bmod T, \quad r_0 = \text{gid} \cdot q + \min(\text{gid}, \text{rem}), \quad r_1 = r_0 + q + \mathbb{I}(\text{gid} < \text{rem})$$
- **线程内自适应策略**：
  1. **单行快速路径（$r_1 - r_0 = 1$）**：单次无分支二分查找 `lower_bound(0, nnz, r_0 + idxBase)` 直接写出 `csrRowPtr[r_0 * outStride]`，复杂度 $O(\log \text{nnz})$，高位树节点高度命中 L2 Cache。
  2. **多行自适应扫描路径（$r_1 - r_0 > 1$）**：
     - 先用 2 次二分查找定位该线程对应输入的紧致区间 `[pos, posEnd]`，其中 `pos = lower_bound(0, nnz, r_0 + idxBase)`，`posEnd = lower_bound(pos, nnz, (r_1 - 1) + idxBase)`。
     - 若局部密度较低（`posEnd - pos <= kScanRatio * (r_1 - r_0)`，例如 `kScanRatio = 8`）：直接单调前扫 `pos` 填满 $[r_0, r_1)$，每个输入元素至多读取 1 次，充分发挥连续内存带宽；
     - 若遇到极度长尾的稠密超级行（`posEnd - pos > kScanRatio * (r_1 - r_0)`）：逐行在收缩区间 `[pos, posEnd]` 上做二分查找推进 `pos`，保证对任意长尾/全同行的最坏复杂度严格为 $O((r_1 - r_0)\log(\text{posEnd}-\text{pos}))$，绝不发生单线程线性扫描数百万元素。
- **边界与鲁棒性**：
  - `nnz == 0`：单 Kernel 将 `csrRowPtr[0..m]` 全写为 `idxBase`（满足 `perf.py` 存在 Compute Kernel 要求，且避免 `memory_only` 判定）。
  - 若存在需要校验的 `int64` 窄化/越界检查路径，在设备侧同步检查 `cooRowInd` 首尾与扫描元素是否越出 `[0, m)` 或 `[0, INT32_MAX]`（以及非递减性），发现非法值时原子置位设备错误标志而不截断写入。
- **Workspace 需求**：**严格 0 字节**，彻底消除原实现对 4 MiB handle workspace 的依赖与溢出缺陷。

## 3.3 `csr2coo` 底层算法与 Kernel 设计（NNZ-Balanced 融合双轴单 Kernel）

### 3.3.1 算法原理：NNZ-Balanced Upper-Bound 分块 + 双轴融合写入
彻底解决现有按行切分在长尾分布下的负载倾斜问题，并在单次 Kernel 启动内完成行展开、列搬运、转置与类型/步长转换：
- **按 NNZ 完美均衡切分**：
  - 根据 `nnz` 自适应计算 `numBlocks`（不超过 `aivCoreNum`）与 `threadsPerBlock`（对齐 warp=32，小规模缩减核数与线程数，大中规模满核执行）。
  - 将非零元素下标 $[0, \text{nnz})$ 均分为 $T$ 个连续区间 $[p_0, p_1)$，每个线程处理几乎完全相同的元素个数（差值至多为 1），**天然免疫长尾行、单行百万非零元、全空行等极端稀疏分布**。
- **线程内行定位与空行快速跨越**：
  - 仅对区间起点 $p_0$ 在 `crow[0..m]` 上执行 1 次 `upper_bound` 二分查找，找到唯一满足 `crow[r] - idxBase <= p_0 < crow[r + 1] - idxBase` 的起始行号 $r$（自动跳过前导及中间任意数量的空行）。
  - 迭代 $p \in [p_0, p_1)$：
    - 读取并缓存当前行上界 `rowEnd = crow[r + 1] - idxBase`；当 $p < \text{rowEnd}$ 时直接写出当前行号 `r + idxBase`（零额外 GM 读取 `crow`）；
    - 当 $p \ge \text{rowEnd}$ 时，先短步探测最多 $K_{\text{step}} = 8$ 行；若仍处于连续空行段（例如数万连续空行），立刻切换 `upper_bound(r, m, p)` 对数跳跃到下一个非空行，确保任意空行分布下均无退化。
- **单 Kernel 模板实例化与融合双轴输出**：
  - 模板参数 `<typename InT, typename OutT, bool DualAxis, bool Transpose>`：
    - `DualAxis = false`：直接服务原生 C API `aclsparseXcsr2coo`（支持 `idxBase = 0/1`，写单轴 `cooRowInd[p]`）；
    - `DualAxis = true`：服务 Torch `_convert_indices_from_csr_to_coo` 及 `.out`，在同一次循环中同步读取 `colVal = col[p * colStride]`，按 `Transpose` 决定轴序写出：
      - `Transpose == false`：`out[0 * outRowStride + p * outColStride] = r`，`out[1 * outRowStride + p * outColStride] = colVal`；
      - `Transpose == true`：`out[0 * outRowStride + p * outColStride] = colVal`，`out[1 * outRowStride + p * outColStride] = r`。
    - 支持任意合法输入 `crow`/`col` stride 与输出 `out` stride（含非连续输出），支持 `(int32/int64) -> (int32/int64)` 全部 4 种位宽组合，**全程 1 个 Kernel、0 字节 Workspace、零临时缓冲拷贝**。

## 3.4 Torch Extension 适配与异步资源管理

### 3.4.1 Dispatcher 注册与路由边界
- 在 `sparse/coo2csr/torch_extension/coo2csr.py` 中使用 `@torch.library.impl` 注册：
  - `aten::_convert_indices_from_coo_to_csr`（`PrivateUse1`）
  - `aten::_convert_indices_from_coo_to_csr.out`（`PrivateUse1`）
- 在 `sparse/csr2coo/torch_extension/csr2coo.py` 中使用 `@torch.library.impl` 注册：
  - `aten::_convert_indices_from_csr_to_coo`（`PrivateUse1`）
  - `aten::_convert_indices_from_csr_to_coo.out`（`PrivateUse1`）
- **零维与批维语义**：
  - COO→CSR：支持 1-D `[nnz]` 与 PyTorch 2.10 合法 0-D `[]` 输入（按单项 `nnz=1` 处理）；其他维度按 ATen 契约报错。
  - CSR→COO：主路径处理 1-D `crow_indices[m+1]` 与 1-D `col_indices[nnz]`；当输入为合法批维（`crow.dim() > 1` 且 `crow.dim() == col.dim()`，batch 形状一致）时，设备侧复用同一融合逻辑按 batch 展平生成 `[batch_rank + 2, col.numel()]` 并正确写入各 batch 坐标轴及最后两稀疏坐标轴（支持 `transpose`），保持纯 NPU 执行与 PyTorch 2.10 语义一致。
- **输入/输出与别名契约**：
  - 校验输入 `dtype ∈ {int32, int64}`、设备一致且为 NPU；
  - `out` 重载严格校验 `out.dtype == (int32 if out_int32 else int64)`、`out.device == input.device`，报错信息包含 `"out"`、`"dtype"`、期望类型与实际类型；
  - 校验 `out` 与输入存储重叠/不允许的别名（若发生别名或重叠报错拒绝或按冻结版本契约处理）；对形状不匹配的 `out` 按 ATen 规则 `resize_` 并返回调用方原 `out` 对象；
  - `size` 或 `nnz` 溢出 `int32` 且请求 `out_int32=True` 时，在 Host 侧前置 `TORCH_CHECK` 明确报错；对于合法 `int64` 输出且超出 `int32` 范围的超大调用，设备侧 64-bit 路径或兼容路径安全执行并单列回归。
- **设备侧无截断值域校验（`int64` 窄化保护）**：
  - 针对 `int64` 输入且需转为 `int32` 输出或调用 `int32` 底层路径时，在设备侧完成全部元素范围校验（拒绝 `< 0` 或 `> INT32_MAX` 或 COO 行号 `>= size` 等越界值，严禁截断回绕后继续执行），并配合错误状态检查机制在不引入大数组 D2H/H2D 拷贝、且满足 profiler 零主机结构数据拷贝门禁的前提下，对非法输入抛出包含明确越界/溢出描述的 `RuntimeError`。
- **异步流与生命周期**：
  - 复用 `common/aclsparse_common.h` 的 `OptionalDeviceGuard`、`AclSparseContext`（绑定 `c10_npu::getCurrentNPUStream` 与按 `(device, stream)` 缓存的 handle）以及 `RecordTensors(...)` 跨流引用保护；
  - 在启动原生 ACLSparse Kernel 前调用 `getCurrentNPUStream(dev).stream(true)` 刷新 torch_npu 异步队列，确保与上游算子（如 `coalesce`、非默认流创建输入）严格保序且正常执行路径无主动同步。

## 3.5 SpMM 固定拓扑一阶反向转置结构复用设计

在 `sparse/spmm/torch_extension/` 中为 `torch.sparse.mm(A, dense)` 的稠密输入一阶反向 `grad_dense = Aᵀ @ grad_output` 构建设备侧转置结构复用机制：

1. **原链路剖析**：
   - `spmm_backward.py` 在 `mat2.requires_grad` 时，原实现执行 `sparse = _as_csr(mat1)` → `torch.mm(sparse.mH, gradient)`，其中 `sparse.mH` 生成 CSC，进入 `dispatch.py` 后调用 `csc.to_sparse_csr()`，每次迭代重复执行完整 CSC→COO→Sort→CSR 拓扑转置。
2. **复用缓存设计（`TransposeCsrCache`）**：
   - **首次准备（Cold Path，纯 NPU 执行）**：
     - 对输入稀疏矩阵 `A`（支持 CSR/COO/CSC 及 `int32`/`int64` 索引，要求 `m, n, nnz` 在合法范围），在 NPU 设备侧通过 `csr2coo` 展开行坐标，按 `(col, row)` 进行稳定排序获得置换索引 `perm` 与排序后的列/行坐标，再通过设备侧 `coo2csr` 构造转置矩阵的 CSR 行指针 `crow_T[n+1]` 与列索引 `col_T[nnz]`（以 `int32` 紧凑格式存储以直接匹配 SpMM 内核，消除每步窄化与 `at::equal` 同步校验开销）。
     - 构造缓存条目：`TransposeEntry(crow_T, col_T, perm, cached_values_T, metadata, weakrefs, versions)`。
   - **稳态命中（Warm Path）**：
     - 复用前严格核对：**device、逻辑 shape `(m, n)`、稀疏 layout、索引 dtype、`crow`/`col`（或 COO `indices`）的 `TensorImpl` 弱引用存活、底层 `data_ptr`/`storage_offset`/`stride` 与 `_version` 版本号、是否共轭**。
     - 若拓扑与 `values` 均未变化（`values` 的 `TensorImpl` + `_version` 匹配且非共轭变更）：直接复用完整的 `A_T_csr`，0 次索引转换、0 次重排、0 次 D2H；
     - 若仅 `values` 更新而拓扑不变：利用缓存的 `perm` 执行单次设备侧重排 `values_T = values.index_select(0, perm)`（复数共轭时施加 `.conj()`），直接组装 `A_T_csr`；
     - 若拓扑变更、旧张量释放后地址被复用（`weakref` 已失效或 `_version` 递增）或缓存被清空：自动淘汰失效条目并重新构建转置结构。
   - **内存边界、并发安全与自动回收**：
     - 使用 `weakref.finalize` 绑定源拓扑张量，源张量销毁即自动释放对应缓存条目，防止显存泄漏与地址复用误命中；
     - 配备全局线程锁与有界 LRU（条目数及常驻字节上限可控），跨流复用时对缓存张量执行 `record_stream(current_stream)` 保障多 stream 并发安全，异常路径不留脏条目；
     - 提供 `transpose_cache_stats()` / `clear_transpose_cache()` 诊断接口，便于验收报告精确拆分首次准备耗时、常驻缓存字节数与稳态执行成本。

---

# 4. 支持硬件与内存设计

## 4.1 支持硬件列表

| 支持的芯片版本 | 架构标识 | 支持状态 |
|---|---|---|
| Ascend 950PR | `arch35`（`dav-3510`） | √（正式功能、精度、性能、内存验收） |
| Ascend 950DT | `arch35`（`dav-3510`） | √（架构二进制及接口完全兼容） |

- 950PR 参考 L2 Cache 容量为 112 MiB（`117,440,512` 字节），验收阶段通过 `ACL_DEV_ATTR_L2_CACHE_SIZE` 实测并记录原始字节数。

## 4.2 内存与 Workspace 分析

1. **COO→CSR 工作区公式**：
   $$W_{\text{coo2csr}}(m, \text{nnz}, \text{stride}) = 0 \text{ bytes}$$
   - 无中间行计数数组、无块前缀和缓冲、无 strided 输入连续化拷贝，最大验收规模（如 $m = 10^6, \text{nnz} = 1.34 \times 10^8$，物理 I/O > 500 MiB）额外 HBM 峰值趋近于 0（远低于 `16 MiB` 下限及 `112 MiB` L2 上限）。
2. **CSR→COO 工作区公式**：
   $$W_{\text{csr2coo}}(m, \text{nnz}, \text{transpose}, \text{stride}) = 0 \text{ bytes}$$
   - 融合单 Kernel 直接从输入 `crow`/`col`（含任意合法 stride）写至目标 `[2, nnz]` 输出（含 `transpose` 与非连续 stride），无临时单轴缓冲、无中间连续副本。
3. **`int64` 专项与 SpMM 转置缓存内存核算**：
   - `int64` 场景单 Kernel 直通读写 8 字节索引，无需先分配整数组 `int32` 窄化临时缓冲；
   - SpMM 转置缓存常驻字节公式（针对单个固定拓扑矩阵）：
     $$B_{\text{cache}}(n, \text{nnz}, s_{\text{val}}) = 4(n + 1) + 4\cdot\text{nnz} + 8\cdot\text{nnz} + s_{\text{val}}\cdot\text{nnz}$$
     （分别为 `crow_T[int32]`、`col_T[int32]`、`perm[int64]` 与可选 `values_T`；支持按 LRU 上限与弱引用及时回收）。

---

# 5. 可维可测分析与验收计划

## 5.1 精度验收标准

| 验收维度 | 覆盖范围与验收工具 | 判定标准 |
|---|---|---|
| 原生 C 接口精度 | `coo2csr` / `csr2coo` 各固定 200 + 随机 800（官方 ATK `case` & `task`）+ 仓内 GTest | 与独立 CPU Golden 逐元素 100% 比特精确一致（含 `base 0/1`、空行、全空、极端长尾） |
| Torch ATen 精度 | `coo2csr` / `csr2coo` Torch 套件各固定 200 + 随机 800（官方 ATK `--surface torch --pair cpu_npu`） | `int32`/`int64` 输入、`out_int32=True/False`/省略、`default`/`out`、0-D、非连续、批维回归、元数据与整数输出 100% 精确一致；`narrowing_overflow` 与非法 `out` dtype 稳定抛出预期异常；profiler 确认全路径 NPU Kernel 执行且无结构数据 D2H/H2D |
| SpMM 前向与反向精度 | CSR→COO Torch 套件集成项（FP32/BF16 × int32/int64，`torch.sparse.mm` + `torch.autograd.grad`）+ 80 步 FP32/BF16 AMP 训练 | 与独立 CPU float64 Golden 按 CANN 混合容差标准判定：匹配率 $\ge 0.99$；FP32 `atol=rtol=2^-13`、`max_err <= max(1e-2, 32*ULP)`；BF16 `atol=rtol=2^-7`、`max_err <= max(1e-1, 32*ULP)`；NaN/Inf/±0 传递一致 |

## 5.2 性能与内存验收标准

1. **官方 203 条冻结性能清单**（`coo2csr` 与 `csr2coo` 各 203 例，`int32` 输入/输出，`warmup >= 10, repeat >= 30`）：
   - 逐例满足 `GPU Kernel 总耗时中位数 / NPU Kernel 总耗时中位数 >= 0.3`，且确保每例 `kernel_trace_status == "kernel"`；
   - 同口径报告优化前后（原多 Kernel/按行实现 vs 新单 Kernel 零 Workspace 融合实现）Kernel 耗时、Kernel 数量、Event 耗时与峰值内存对比。
2. **SpMM 固定拓扑反向稳态基准**：
   - 覆盖 `int64` 原模型邻接索引与 `int32` 回归，分别报告首次准备耗时、缓存常驻字节、60 次同步稳态中位耗时/Kernel/Event，验证显著优于未优化路径；
   - 验证 `values` 更新、拓扑变化失效重建、100+ 轮创建/复用/释放回收、地址复用与多 stream 并发安全。
3. **内存峰值与大规模验证**：
   - 全量规模满足额外峰值 $\le \max(16\text{ MiB}, 1.5 \times \text{对照额外峰值})$；
   - 执行 `--memory-only`（> 500 MiB 物理 I/O）专项，采集 Torch allocator 与 native 分配追踪，提供 950PR `ACL_DEV_ATTR_L2_CACHE_SIZE` 实测证据及 0-Workspace 证明。

## 5.3 强泛化性回归测试（样例之外）

除官方套件外，构造独立泛化性测试集，全面防止针对固定 shape/种子的特化：
- 任意非对齐/质数行数与非零数（如 `m = 13, 997, 131071, 500009`，`nnz = 1, 17, 100003, 5000003`）；
- 极端分布：单行集中 100% 非零元、全空首尾段+单点非零元、99% 空行超稀疏、每行高重数重复坐标；
- 多组独立随机种子、非对齐 stride（步长 3/5/7 及转置视图）、非默认流与多 stream 并发执行；
- 超 `int32` 的合法 `int64` 调用兼容回归测试与负向边界测试（负 `size`、错 dtype、错设备、非法别名、损坏偏移、越界 `int64`）。

## 5.4 兼容性与交付计划

- **兼容性**：完全向后兼容 `aclsparseXcoo2csr` / `aclsparseXcsr2coo` 既有 C API 与行为，兼容 PyTorch 2.10 + `torch_npu` 2.10 + CANN 9.2.x；不污染 `torch_npu.sparse` 命名空间，导入包不触发 JIT 编译。
- **交付节奏**：
  1. 设计文档评审合入（`cann/cann-ops-competitions`）；
  2. 完成 950PR 底层 `coo2csr`/`csr2coo` Ascend C 内核重构与原生 GTest/ATK 全量验证；
  3. 完成 `torch_extension` 适配、`spmm_backward` 转置复用、API 文档与全量精度/性能/内存/泛化自验；
  4. 远端 Clean-Room 全新拉仓复测并输出完整 `task_submission` 报告包与代码 PR（`cann/ops-sparse`）。
