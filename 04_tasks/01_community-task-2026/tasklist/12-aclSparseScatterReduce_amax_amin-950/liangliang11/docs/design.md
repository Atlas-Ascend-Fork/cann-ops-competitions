# 需求背景（required）

## 需求来源

本需求源于 2026 年 12 月 CANN 开源社区算子开发任务：`aclSparseScatterReduce_amax` 与 `aclSparseScatterReduce_amin` 算子开发（昇腾 950 平台），旨在基于昇腾 Ascend 950PR / 950DT 硬件平台，在 `cann/ops-sparse` 仓库中实现面向稀疏索引极值归约的高性能 Ascend C 设备接口，并完成 PyTorch 2.10 `PrivateUse1` 后端分发与一阶自动微分适配。

## 背景介绍

### 算子概述与应用场景

`torch.scatter_reduce`（当 `reduce="amax"` 或 `reduce="amin"` 时）用于按照 `index` 张量指定的目标坐标，将 `src` 中的候选元素沿指定维度 `dim` 归约到输出张量的对应分组中，并支持 `include_self=True/False` 决定是否将初值 `self` 纳入极值竞争。该算子广泛应用于：

- **图神经网络（GNN）**：消息传递阶段的邻居特征极大值/极小值聚合（如 Max/Min Pooling over irregular neighborhoods）。
- **三维点云与体素处理**：按体素或局部邻域索引提取区域代表性响应，存在大量重复索引与空分组等不均衡分布。
- **分段统计与稀疏特征选择**：按组提取上下界极值，并通过并列极值的梯度均分机制支持端到端训练。

### 接口与参数概述

设备侧需在 `ops-sparse` 中真实导出 `aclSparseScatterReduce_amax` 与 `aclSparseScatterReduce_amin` 两个 C ABI 接口（配套 `getWorkspaceSize` 查询与统一 Tensor 描述符 `aclsparseTensorDescr_t`），Torch 侧注册原生 `aten::scatter_reduce.two`、`aten::scatter_reduce.two_out` 与 `aten::scatter_reduce_.two` 的 `PrivateUse1` 实现，并对齐 PyTorch 2.10 原生语义与一阶反向规则。

| 参数名 | 输入/输出/属性 | 描述 | 数据类型 / 排布 | 维度 shape 与约束 |
| --- | --- | --- | --- | --- |
| `handle` | 输入 | 上下文、device 与执行流 | `aclsparseHandle_t` | 有效非空上下文句柄 |
| `self` | 输入（原地时兼输出） | 初值及未命中分组保留值 | 与 `src`/`output` 一致；strided 视图 | 0D 标量或 1D～高维，与 `index` 同秩 |
| `dim` | 属性 | 归约轴 | `int64_t` | `[-ndim, ndim - 1]` 合法正负轴；0D 时仅允许 `0` 或 `-1` |
| `index` | 输入 | 源元素映射到目标轴的坐标 | `int64`（必选）及原生合法整型；strided | 与 `self` 同秩；各轴满足 `index.size(d) ≤ src.size(d)`，且 `d ≠ dim` 时 `index.size(d) ≤ self.size(d)`；元素值处于 `[0, self.size(dim))` |
| `src` | 输入 | 候选极值张量 | 与 `self` 一致；strided | 覆盖 `index` 有效区域 |
| `include_self` | 属性 | 命中位置是否纳入 `self` 初值参与归约 | `bool` | `true` / `false` |
| `output` | 输出 | 归约结果（`out=` 或原地可与 `self` 别名） | 与 `self` 一致；strided | `output.shape == self.shape` |
| `grad_output` | 反向输入 | 上游梯度 | 对应浮点梯度 dtype；strided | `self.shape` |
| `grad_self` / `grad_src` | 反向输出 | 输入梯度（`index` 不求导） | 对应浮点梯度 dtype；strided | 分别与 `self.shape`、`src.shape` 一致 |

---

# 需求分析（required）

## 需求描述

在昇腾 950 平台（`arch35` / `dav-3510`）上使用 C++ 与 Ascend C 实现 `aclSparseScatterReduce_amax` 与 `aclSparseScatterReduce_amin`，对标 PyTorch 2.10.0 原生 `torch.scatter_reduce(..., reduce="amax"|"amin")` 的完整功能、数值边界、异常处理、一阶自动微分及异步流生命周期管理，并满足社区精度、性能（`GPU Kernel / NPU Kernel ≥ 0.3`）与设备内存约束。

## 需求拆解

1. **双设备导出接口与统一 Tensor 描述符**：
   - 导出 `aclSparseScatterReduce_amax`、`aclSparseScatterReduce_amin`（以及配套 `_getWorkspaceSize` 查询接口）至 `libops_sparse.so`。
   - 引入统一非透明描述类型 `aclsparseTensorDescr_t` / `aclsparseConstTensorDescr_t`（携带 `data`、`ndim`、`shape`、`strides`、`dtype`、`deviceId`、`storageOffset`），支持任意合法非连续 strided 视图零拷贝传递。
2. **完整支持范围与契约对齐（基于 PyTorch 2.10.0）**：
   - **数据类型**：必选覆盖 `float32`、`bfloat16`，同步完整支持 `float16`、`float64`、`int8`、`uint8`、`int16`、`int32`、`int64`、`bool`（复数类型按 PyTorch 2.10 原生契约拒绝）。
   - **索引位宽**：`int64` 必选，兼容 `int32`；非整数类型（如 `float32`）拒绝。
   - **维度与布局**：覆盖 0D 标量、1D～多维（含 3D 及以上高维）、正负 `dim`、空张量（`numel == 0`）、空分组（部分 `q` 未被任何 `index` 命中）、重复索引、长尾倾斜索引分布及合法非连续 strided 视图。
   - **三类入口语义**：函数式（返回独立输出）、`out=`（就地写入 `out`，支持 resize/stride/内存重叠与别名检查，启用求导且输入 `requires_grad=True` 时按框架规则拒绝）、原地 `scatter_reduce_`（原地改写 `self` 并校验叶子张量/版本计数）。
   - **特殊值与边界**：NaN 传播胜出（不比较 NaN 内部载荷）；`+Inf` / `-Inf` 比较与符号检查；`+0.0` 与 `-0.0` 在极值比较中保留正确的 IEEE-754 符号位（`amax(+0.0, -0.0) = +0.0`，`amin(+0.0, -0.0) = -0.0`，仅 `-0.0` 集合归约保留 `-0.0`）；4 类非法参数（越界 `dim`、非法 `index` dtype、`self`/`src` dtype 不匹配、`index` 秩不匹配）抛出符合规范的错误。
3. **PyTorch `PrivateUse1` 分发与一阶反向**：
   - 注册 `aten::scatter_reduce.two`、`aten::scatter_reduce.two_out`、`aten::scatter_reduce_.two` 至 `PrivateUse1`，将 `reduce="amax"` 路由至 `aclSparseScatterReduce_amax`、`reduce="amin"` 路由至 `aclSparseScatterReduce_amin`。
   - 支持浮点输入在 `src.shape == index.shape` 时的 `grad_self`、`grad_src` 独立与联合求导；严格对齐 PyTorch 2.10 并列极值梯度分母规则（如 `self=[2], src=[2,2], index=[0,0], include_self=False, grad_output=[1]` 时 `grad_self=[0], grad_src=[1/3, 1/3]`），并通过 `torch_npu.profiler` 验证前后向全部 NPU 执行且无 CPU/Host 拷贝回退。
4. **验收指标**：
   - 精度：原生接口与 Torch 接口分别通过 200 条固定 + 800 条随机官方 ATK 用例。
   - 性能：203 条冻结性能用例逐例满足 `GPU Kernel 中位数 / NPU Kernel 中位数 ≥ 0.3`。
   - 内存：额外峰值 HBM 不超过 `max(16 MiB, 1.5 × GPU 额外峰值)`，主路径实现 **0 字节额外 Workspace**（满足 ≤ 112 MiB L2 容量与超过 500 MiB 大规模内存门禁）。

---

# 详细设计（required）

## 算子分析

### 数学公式

设输出张量 `output` 与 `self` 形状相同（记为 `S_self`）。对于 `index` 中每个有效逻辑坐标 `p = (p_0, ..., p_{d-1})`（`0 ≤ p_k < index.size(k)`），其沿归约轴 `dim`（归一化后为 `axis`）映射到输出张量的唯一位置 `q = (q_0, ..., q_{d-1})`：

```text
q_k = index[p]    (当 k == axis)
q_k = p_k         (当 k != axis)
```

设映射至输出位置 `q` 的所有源坐标集合为 `S(q) = { p | map(p) == q }`，`R` 表示极值操作（`amax` 取最大、`amin` 取最小），则前向输出满足：

```text
若 S(q) 为空：
    output[q] = self[q]
若 S(q) 非空 且 include_self == False：
    output[q] = R( src[p] for p in S(q) )
若 S(q) 非空 且 include_self == True：
    output[q] = R( self[q], src[p] for p in S(q) )
```

一阶反向阶段（`grad_output` 形状同 `self`，记 `hit(q) = (|S(q)| > 0)`）：

```text
self_mask[q] = (self[q] == output[q])
src_mask[p]  = (src[p] == output[q])        其中 q = map(p)
count[q]     = int(self_mask[q]) + sum_{p in S(q)} int(src_mask[p])
grad_self[q] = grad_output[q] / max(count[q], 1) * int(self_mask[q]) * (1 if (include_self or not hit(q)) else 0)
grad_src[p]  = grad_output[q] / max(count[q], 1) * int(src_mask[p])
```

该公式与 PyTorch 2.10 `FunctionsManual.cpp` 完全一致：即使 `include_self=False`，只要 `self[q] == output[q]`，初值位置仍计入并列极值分母 `count[q]`，随后在命中位置将 `grad_self[q]` 置零。

### 支持数据类型与规格

| 类别 | 支持明细 | 说明 |
| --- | --- | --- |
| 值数据类型（前向） | `float32`、`bfloat16`、`float16`、`float64`、`int8`、`uint8`、`int16`、`int32`、`int64`、`bool` | `float32`/`bfloat16` 为重点必测类型，其余对齐 PyTorch 2.10 原生契约 |
| 值数据类型（一阶反向） | `float32`、`bfloat16`、`float16`、`float64` | 需 `src.shape == index.shape` |
| 索引数据类型 | `int64`、`int32` | `int64` 为主路径；非整型（如浮点）返回参数错误 |
| 维度支持 | 0D 标量及 1D～16D | 包含正负 `dim`、空张量及非连续 strided 视图 |

### C ABI 公共接口设计

在 `include/cann_ops_sparse.h` 中声明统一张量描述符及两个导出算子入口：

```c
struct aclsparseTensorDescr;
typedef struct aclsparseTensorDescr *aclsparseTensorDescr_t;
typedef struct aclsparseTensorDescr const *aclsparseConstTensorDescr_t;

aclsparseStatus_t aclsparseCreateTensorDescr(
    aclsparseTensorDescr_t *descr,
    int32_t ndim,
    const int64_t *shape,
    const int64_t *strides,
    aclDataType dtype,
    int32_t deviceId,
    int64_t storageOffset,
    void *data);

aclsparseStatus_t aclsparseDestroyTensorDescr(aclsparseTensorDescr_t descr);

aclsparseStatus_t aclSparseScatterReduce_amax_getWorkspaceSize(
    aclsparseHandle_t handle,
    aclsparseConstTensorDescr_t self,
    int64_t dim,
    aclsparseConstTensorDescr_t index,
    aclsparseConstTensorDescr_t src,
    bool includeSelf,
    aclsparseTensorDescr_t output,
    size_t *workspaceSize);

aclsparseStatus_t aclSparseScatterReduce_amin_getWorkspaceSize(
    aclsparseHandle_t handle,
    aclsparseConstTensorDescr_t self,
    int64_t dim,
    aclsparseConstTensorDescr_t index,
    aclsparseConstTensorDescr_t src,
    bool includeSelf,
    aclsparseTensorDescr_t output,
    size_t *workspaceSize);

aclsparseStatus_t aclSparseScatterReduce_amax(
    aclsparseHandle_t handle,
    aclsparseConstTensorDescr_t self,
    int64_t dim,
    aclsparseConstTensorDescr_t index,
    aclsparseConstTensorDescr_t src,
    bool includeSelf,
    aclsparseTensorDescr_t output);

aclsparseStatus_t aclSparseScatterReduce_amin(
    aclsparseHandle_t handle,
    aclsparseConstTensorDescr_t self,
    int64_t dim,
    aclsparseConstTensorDescr_t index,
    aclsparseConstTensorDescr_t src,
    bool includeSelf,
    aclsparseTensorDescr_t output);
```

## 算子实现

### 实现方案

整体架构采用 **Host 侧统一校验与维折叠 + Device 侧 Ascend 950 SIMT 无 Workspace 原地/独立原子归约** 方案：

- 主路径 Workspace 需求为 **0 字节**，消除临时缓冲分配对 HBM 峰值与 L2 容量（112 MiB）的压力，直接满足大规模内存验收约束。
- 两个归约模式（`amax` / `amin`）共享同一套描述符校验、Tiling 切分、数据拷贝、命中复位与原子极值归约核函数模板，通过模板参数 `ReduceMode` 编译期特化消除分支开销。

#### 3.2.1 host侧设计

1. **参数校验链**：
   - 校验 `handle` 非空及内部签名有效、`stream` 非空；校验四个 `aclsparseTensorDescr` 指针及内部签名有效。
   - 校验 `dtype` 一致性（`self.dtype == src.dtype == output.dtype`）及支持白名单；校验 `index.dtype` 为 `ACL_INT64` 或 `ACL_INT32`。
   - 校验设备一致性及秩约束：`self.ndim == index.ndim == src.ndim == output.ndim`（且 `ndim ≤ 16`），归一化 `axis = (dim < 0) ? (dim + effNdim) : dim` 并校验范围。
   - 校验形状约束：`output.shape == self.shape`；对全部轴 `d` 满足 `index.shape[d] ≤ src.shape[d]`，且对 `d ≠ axis` 满足 `index.shape[d] ≤ self.shape[d]`；若 `index.numel > 0`，要求 `self.shape[axis] > 0`。
   - 校验非原地模式下的指针安全：检测非同一基底的原地请求外不允许非法只读输入与输出指针重叠。
2. **边界快速处理与维折叠**：
   - 若 `self.numel == 0`，直接返回 `ACL_SPARSE_STATUS_SUCCESS`（不启动冗余 Kernel）。
   - 对非空张量检测是否满足“连续尾维折叠快路径”条件：即 `self`/`src`/`index`/`output` 均连续，且 `index.shape` 与 `src.shape` 在非归约轴上分别与 `self.shape` 一致或满足规则切片。此时将多维问题折叠为三维 `(outer, axis_len, inner)`（当 `inner == 1` 或任意 `inner ≥ 1` 均可线性寻址，极大降低核内坐标取模开销）。
   - 对非连续 strided 视图或 `index` 部分切片场景，走通用多维坐标展开路径，保留原始 `shape` 与元素步长 `strides` 零拷贝访存。
3. **分核策略与 Tiling 规划**：
   - 动态调用 `GetAivCoreCount()` 获取当前设备 AIV 核数，禁止硬编码核数。
   - Tiling 结构体 `ScatterReduceTilingData` 禁止使用核数定长数组，仅存放全局几何描述、步长信息及单核均分/grid-stride 调度参数；通过 `kernel_do` 以 `const` 引用传参、`__global__` 核函数以值传递方式下发，全程异步不调用 `aclrtSynchronizeStream`。
   - **TilingKey / 路由策略**：依据 `(isContiguousFastPath, includeSelf, reduceMode, dtype, indexType)` 选择对应编译期特化核函数：
     - 阶段 0（仅非原地且 `output != self` 时）：启动并行拷贝核 `CopySelfToOutput` 将 `self` 拷贝至 `output`（连续同构时直接向量化/线程合并拷贝，strided 时按真实步长拷贝）。
     - 阶段 1（仅 `includeSelf == false` 且 `indexNumel > 0` 时）：启动 `ResetHitPositions` 核，对所有由 `index` 映射到的目标位置 `output[q]` 幂等置为对应 dtype 单位元 `IDENTITY`（`amax` 为 `-Inf` 或整型最小值/`false`，`amin` 为 `+Inf` 或整型最大值/`true`），未命中位置自然保持 `self[q]`。
     - 阶段 2（`indexNumel > 0`）：启动 `ScatterReduceCompute` 核，对 `index` 全域执行线程级并行归约更新。

#### 3.2.2 kernel侧设计

在 `sparse/scatter_reduce/arch35/scatter_reduce_kernel.cpp` 中基于 `simt_api/asc_simt.h` 与 `simt_api/device_atomic_functions.h` 实现 AIV-only（`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`）SIMT 核函数：

1. **三阶段协同逻辑（零 Workspace 保证并发正确性）**：
   - **Stage 0 (`CopySelfToOutput`)**：将 `self` 元素并行复制到 `output`。采用 grid-stride 循环，保证不同线程写入互不重叠的 `output` 地址。
   - **Stage 1 (`ResetHitPositions`)**：`include_self=false` 时遍历 `index` 中每个元素 `i ∈ [0, indexNumel)`，定位输出字节地址 `dst`：
     - 对于 4B/8B 对齐类型（`float32`、`int32`、`float64`、`int64`）：先读取当前值判断是否已等于 `IDENTITY` 位模式，若不同则直接赋值为 `IDENTITY`（同写相同常量幂等，无需额外互斥）。
     - 对于 1B/2B 类型（`bfloat16`、`float16`、`int16`、`int8`、`uint8`、`bool`）：计算其所在 4 字节对齐基地址与字内字节/半字掩码，先读取 32-bit 字判断目标槽位是否已为 `IDENTITY`，若否，则通过 32-bit `asc_atomic_cas` 更新目标槽位同时保持同字内相邻元素不变，彻底消除相邻像素写撕裂。
   - **Stage 2 (`ScatterReduceCompute`)**：遍历 `index` 元素 `i ∈ [0, indexNumel)`，读取候选值 `cand = src[srcOffset]`，定位目标输出地址与当前值 `cur`：
     - **Early-Exit 冲突抑制**：在进入原子循环前先以普通全局读检验 `ShouldUpdate(cand, cur)`。对于高频长尾重复索引（`long_tail`）或大面积同值（`ties`）场景，若 `cur` 已是 `NaN`，或 `cand` 不优于 `cur`（例如 `amax` 下 `cand ≤ cur`），线程直接跳过原子写，将大量 GM 原子争用转化为只读带宽过滤。
     - **精确 `asc_atomic_cas` 归约循环**：
       - **32-bit（`float32`、`int32`）与 64-bit（`float64`、`int64`）**：读取旧位模式 `oldBits`，计算 `ShouldUpdate(cand, oldVal)`；若需更新则通过 `asc_atomic_cas` 尝试将 `candBits` 写入目标地址，CAS 失败则用返回的新旧值重判，直到成功或不再满足更新条件退出。
       - **16-bit（`bfloat16`、`float16`、`int16`）与 8-bit（`int8`、`uint8`、`bool`）**：按 4 字节对齐地址执行 32-bit word 级 `asc_atomic_cas`：仅替换目标 16-bit / 8-bit 槽位对应的位域，保留同一 32-bit word 内其余位不变；若同时在读写的邻近槽位被其他线程修改导致 CAS 失败，仅需用最新读到的 32-bit word 重新提取当前槽位并重判即可，保证多元素并写零撕裂。
2. **IEEE-754 浮点特殊值与符号零对齐**：
   - 将 `float16` / `bfloat16` 转换为 `float32`（`float64` 直接使用双精度）进行逻辑比较，同时在写入时保留候选值原始位模式（避免隐式重编码丢失 `-0.0` 符号位）。
   - **NaN 传播规则**：若 `cand` 为 NaN 而 `cur` 非 NaN，强制 `ShouldUpdate = true`（确保 NaN 必胜）；若 `cur` 已为 NaN，强制 `ShouldUpdate = false`（直接跳过原子操作并保留已有 NaN）。
   - **有符号零（`+0.0` / `-0.0`）规则**：当比较两数均为零（`(cand == 0) && (cur == 0)`）时，提取符号位：`amax` 下仅当 `cur` 为 `-0.0` 且 `cand` 为 `+0.0` 时更新；`amin` 下仅当 `cur` 为 `+0.0` 且 `cand` 为 `-0.0` 时更新。由此保证全 `-0.0` 归约保持 `-0.0`，混有 `+0.0` 与 `-0.0` 时严格对齐 PyTorch 2.10 结果。
3. **Torch 后端分发与一阶反向设计**：
   - 在 `sparse/scatter_reduce/torch_extension/` 中使用 `torch.library.Library("aten", "IMPL")` 将 `aten::scatter_reduce.two`、`aten::scatter_reduce.two_out` 和 `aten::scatter_reduce_.two` 注册至 `PrivateUse1`。
   - 当 `reduce == "amax"` 或 `"amin"` 时，通过 C++ pybind11 wrapper 校验维度、dtype、越界与内存重叠（精确匹配 PyTorch 报错语义），通过 `AclSparseContext` 绑定当前 NPU stream 与 device 并将输入/输出 tensor 记录至流生命周期（`RecordTensors`），随后下发至 `aclSparseScatterReduce_amax` / `aclSparseScatterReduce_amin`；若处于启用梯度记录且输入 `requires_grad` 时调用 `out=` 入口，显式抛出 `RuntimeError` 拒绝。
   - **一阶反向**：复用 PyTorch 2.10 `Autograd`（`scatter_reduce_backward`），保证在 `PrivateUse1` 上全部比较、计数、`scatter_add`、`gather`、除法与掩码操作均在 NPU 设备端执行（通过 `torch_npu.profiler` 验证无 CPU/Host 拷贝回退）。若后续实测发现某条反向路径存在吞吐瓶颈或未预期回退，将补充专用 SIMT 融合反向核函数并注册至 `AutogradPrivateUse1`。

---

## 支持硬件

| 支持的芯片版本 | 架构目录 | 涉及勾选 | 说明 |
| --- | --- | --- | --- |
| Ascend 950PR | `arch35`（`dav-3510`） | √ | 正式功能、精度、性能及内存验收平台（L2 容量 112 MiB） |
| Ascend 950DT | `arch35`（`dav-3510`） | √ | 正常运行验证 |

---

## 算子约束限制

1. `self`、`index`、`src` 与 `output` 必须位于同一 NPU 设备且具有相同的逻辑维数（`ndim ≤ 16`），`self`、`src` 与 `output` 须具有相同的 `dtype`。
2. 对任意维度 `d`，必须满足 `index.size(d) ≤ src.size(d)`；对任意 `d ≠ dim`，必须满足 `index.size(d) ≤ self.size(d)`。
3. `index` 必须为整数类型（`int64` / `int32`），有效索引元素必须位于 `[0, self.size(dim))`；Host 侧对非法维度、非法 `dtype`、秩不匹配以及 `out=` 在求导开启时的非法调用返回对应错误状态/异常。
4. `out=` 与非原地接口不允许 `output` 与只读输入（`self`/`src`/`index`）存在内存重叠；原地 `scatter_reduce_` 不允许直接改写需要保存用于反向传播的叶子张量。
5. 由于归约过程中 `NaN` 不做载荷位序比较，且极值结果与输入数据值本身无关执行顺序，若存在多个不同比特编码的 `NaN` 竞争，最终保留的 NaN 载荷以首个通过 CAS 写入的线程为准（精度验收仅校验 NaN 位置掩码，不比较 NaN 载荷）。

---

# 可维可测分析

## 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度标准（常规数值） | 与独立 CPU Golden 逐点比对；`float16`：`atol=rtol=2^-10`，最大误差 `≤ max(1e-1, 32*ULP)`；`float32`：`atol=rtol=2^-13`，最大误差 `≤ max(1e-2, 32*ULP)`；`bfloat16`：`atol=rtol=2^-7`，最大误差 `≤ max(1e-1, 32*ULP)`；`float64`：`atol=rtol=2^-24`，最大误差 `≤ max(1e-10, 32*ULP)`；各浮点类型元素匹配率 `≥ 0.99`；整型与 `bool` 逐元素完全一致 | [混合容差标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) 与任务书 §3.2 |
| 精度标准（特殊值与反向） | 单独校验 NaN 掩码、Inf 掩码与符号、`-0.0` 符号；一阶反向校验 `grad_self`、`grad_src` 联合与独立求导，并列极值锚点 `self=[2], src=[2,2], index=[0,0], include_self=False` 严格输出 `grad_self=[0], grad_src=[1/3, 1/3]` | 任务书 §2.1 / §3.2 |
| ATK 验收套件 | 原生接口与 Torch 接口分别验证 200 条固定用例与 800 条随机用例（含 ACC-001/002/003 代表场景、特殊值及非法参数） | 官方 [ATK](https://gitcode.com/AscendTest/ATK) 与任务书 `test_cases` |
| 性能标准 | 203 条冻结性能用例（含 P-001/002/003，10 次预热 + ≥ 30 次采样取中位数）逐例满足前后向 `GPU Kernel 总耗时中位数 / NPU Kernel 总耗时中位数 ≥ 0.3` | 任务书 §3.3 与 GPU 标杆 CSV |
| 内存与流证据 | 额外峰值内存 `≤ max(16 MiB, 1.5 × 对照额外峰值)`；主路径 0 字节 Workspace（≤ 112 MiB L2 容量）；`torch_npu.profiler` 验证前后向均无 Host 拷贝回退 | 任务书 §3.1 / §3.4 |

## 兼容性分析

本算子为 `cann/ops-sparse` 新增的 C ABI 接口与配套 `PrivateUse1` Torch 分发注册：
- C ABI 接口 `aclSparseScatterReduce_amax` / `aclSparseScatterReduce_amin` 与现有 `aclsparseScatter`（向量单写）及稀疏矩阵接口命名、描述符签名正交，不破坏任何既有符号与 ABI。
- Torch 侧通过 `torch.library.Library("aten", "IMPL")` 注册 `PrivateUse1` 分发分支，仅接管 `reduce="amax"` 与 `reduce="amin"`（公共注册合入时统一收敛注册归属，兼容其余 `reduce` 模式）。
