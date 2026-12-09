# aclSparseScatterReduce_sum 与 aclSparseScatterReduce_mean 算子设计文档（Ascend 950PR）

| 项目 | 内容 |
| --- | --- |
| 任务名称 | 12月社区任务-aclSparseScatterReduce_sum和aclSparseScatterReduce_mean算子开发（950） |
| 目标代码仓 | [cann/ops-sparse](https://gitcode.com/cann/ops-sparse)（设备接口与内核）、[Ascend/op-plugin](https://gitcode.com/Ascend/op-plugin)（PyTorch 后端分发与注册）、[cann/ops-nn](https://gitcode.com/cann/ops-nn)（按需：若抽离通用融合 ACLNN 算子） |
| 设备接口实现目录 | `ops-sparse`: `include/cann_ops_sparse.h`、`sparse/scatter_reduce/`（含 `arch35/` 与独立加载用 `torch_extension/`） |
| Torch 适配目录 | `op-plugin`: `op_plugin/ops/opapi/ScatterReduceKernelNpuOpApi.cpp`、`op_plugin/config/op_plugin_functions.yaml`（既有声明复用） |
| 测试与验收目录 | `ops-sparse`: `test/scatter_reduce/`；任务配套验收工程：`test_cases/`（ATK 原生/Torch 精度 + 203 条冻结性能 + >500 MiB 内存专项） |
| 适配硬件 | Ascend 950PR（`arch35` / `dav-3510`，正式验收设备；参考 L2 容量 112 MiB = `117,440,512` 字节），兼容 Ascend 950DT |
| 参考软件栈 | CANN 9.2.0-beta.2、`torch_npu 2.10.0.post6`、PyTorch 2.10.0、官方 ATK（随包固定集 manifest 为 `26.11.11`，验收时从发布仓安装最新正式 wheel） |
| 设计文档提交路径 | `04_tasks/01_community-task-2026/tasklist/12-aclSparseScatterReduce_sum_mean-950/qq_45622250/docs/design.md` |
| 文档状态 | 设计评审阶段；本文不宣称代码、精度、性能或内存已完成实机验收 |

# 需求背景（required）

## 需求来源

本算子来自“12月社区任务-aclSparseScatterReduce_sum和aclSparseScatterReduce_mean算子开发（950）”。任务要求面向昇腾 950 平台（以 Ascend 950PR 为正式验收设备，同时兼容 Ascend 950DT）在 [cann/ops-sparse](https://gitcode.com/cann/ops-sparse) 开发并导出设备算子 `aclSparseScatterReduce_sum` 与 `aclSparseScatterReduce_mean`，在 [Ascend/op-plugin](https://gitcode.com/Ascend/op-plugin) 适配 PyTorch 2.10 原生 `scatter_reduce` 的三类入口（函数式、`out=`、原地）及一阶反向（`grad_self`、`grad_src`），并牵头统一五种归约模式（`sum`、`mean`、`amax`、`amin`、`prod`）的 `ops-sparse` 公共设备接口 ABI、`op-plugin` 分发归属与三类 Torch 入口约定，实现前后向全流程在 NPU 设备上执行、无 CPU 计算回退。

## 背景介绍

### 算子定位与生态价值

`scatter_reduce` 是图神经网络（GNN）邻居消息聚合、稀疏特征融合以及 SegmentModel 分段特征汇总中的高频核心算子：

- **分段求和（`reduce="sum"`）**：按逐元素索引将 `src` 中映射到同一输出槽位的所有特征累加到目标张量；
- **分段均值（`reduce="mean"`）**：在分段求和基础上按有效命中次数归一化（`include_self=True` 时分母含 `self` 计为 `count(q) + 1`，`include_self=False` 时为 `count(q)`），使不同节点度数的聚合特征尺度可控；
- **空分组保留语义**：无论 `include_self` 取 `True` 还是 `False`，未被任何 `index` 命中的输出位置（`count(q) == 0`）均原样保留 `self[q]`；
- **端到端训练支撑**：直接打通 PyTorch 2.10 原生 `torch.scatter_reduce` / `Tensor.scatter_reduce` / `Tensor.scatter_reduce_` 与 Autograd 一阶反向，在 NPU 上完成前向归约以及 `grad_self`、`grad_src` 计算，消除当前 950 平台回退 CPU 带来的主机往返、设备同步和额外中间张量开销；
- **公共架构牵头职责**：12 月 `scatter_reduce` 系列包含三个并行任务（`sum/mean`、`amax/amin`、`prod`）。本任务负责确立五种归约模式共享的 `ops-sparse` C ABI、ND 步长张量描述符、错误码、handle/stream/workspace 约定以及 `op-plugin` 的共享分发框架，保证后续模式平滑接入且互不冲突。

### 仓内现状（基于 ops-sparse 与 op-plugin master 核实）

| 仓库 / 文件 | 当前现状 | 对本任务的意义 |
| --- | --- | --- |
| `ops-sparse`: `include/cann_ops_sparse.h` | 已定义 `aclsparseHandle_t`、`aclsparseStatus_t`（含 `SUCCESS`、`NOT_INITIALIZED`、`ALLOC_FAILED`、`INVALID_VALUE`、`ARCH_MISMATCH`、`EXECUTION_FAILED`、`INTERNAL_ERROR`、`NOT_SUPPORTED`、`INSUFFICIENT_RESOURCES`、`HANDLE_IS_NULLPTR`）、`aclsparseCreate`/`aclsparseSetStream`/`aclsparseSetWorkspace` 与 1D/2D 不透明描述符（`DnVec`/`DnMat`/`SpVec`/`SpMat`）；**尚无**通用 ND 步长张量描述符及 `aclSparseScatterReduce_*` 声明 | 须在 `include/cann_ops_sparse.h` 新增通用 ND 步长张量描述符 `aclsparseTensorDescr_t`、统一 workspace 查询接口及 `aclSparseScatterReduce_sum` / `aclSparseScatterReduce_mean` 公开 C 原型 |
| `ops-sparse`: `sparse/common/aclsparse_handle_internal.h` | `struct aclsparseContext` 含魔数签名校验 `kAclSparseHandleSignature`、`stream`、`stream_epoch`、库管默认 workspace（初始 4 MiB，`aclsparseEnsureDefaultWorkspace` 按需扩容）与用户 workspace（`aclsparseSetWorkspace` 注入时不重分配） | 直接复用 handle 的 stream、签名守卫与 workspace 管理机制，兼顾零参数负担调用与用户可控 workspace 契约 |
| `ops-sparse`: `sparse/CMakeLists.txt` | 自动递归收集 `sparse/*.cpp`，按 `SOC_ARCH_DIRS`（`ascend950 -> arch35`）收集架构源码；通过 `OP_LIST` 按 `/<op>/` 目录名过滤（始终保留 `/common/`），并排除 `/torch_extension/` 供 PyTorch JIT 独立编译 | 新建 `sparse/scatter_reduce/arch35/` 与 `sparse/scatter_reduce/` 公共校验/描述符文件即可自动纳入 `libops_sparse.so` 与单算子构建 |
| `ops-sparse`: `sparse/scatter/arch35/` 与 `torch_extension/` | 已有 1D `aclsparseScatter`（`__simt_vf__` 512 线程 grid-stride）及 `torch_extension/csrc/scatter.cpp`（复用公共 `AclSparseContext` 管理 `(device, stream)` 句柄缓存，经 `@impl(..., "PrivateUse1")` 注册） | 可复用 `arch35` Ascend C SIMT/Vector 工程骨架与独立可加载 `PrivateUse1` 扩展范式（用于在 `op-plugin` 公共框架合入前独立运行验收工程） |
| `op-plugin`: `op_plugin/config/op_plugin_functions.yaml`（L4609-4615） | 已登记 `scatter_reduce.two`、`scatter_reduce_.two`、`scatter_reduce.two_out` 三项，均标注 `op_api: all_version` | 无需修改 ATen 签名，直接复用既有 `PrivateUse1` 分发登记 |
| `op-plugin`: `op_plugin/ops/opapi/ScatterReduceKernelNpuOpApi.cpp` | 仅在 `include_self && (reduce == "sum" \|\| reduce == "add") && is_lt_soc_version_950() && dtype == float32` 时调 `aclnnScatterReduce`；**在 Ascend 950 上所有入口、所有模式和所有 dtype 均直接走 `scatter_reduce_*_cpu_fallback`** | 保留 `< 950` 既有路径，为 Ascend 950 接入 `aclSparseScatterReduce_sum` / `aclSparseScatterReduce_mean` 分发并消除 CPU 回退，同时预留 `amax`/`amin`/`prod` 同构分支 |
| `ops-nn`: `index/` | 已有 `scatter_add`、`scatter_reduce_common`、`gather_elements` 等目录 | 本任务首选在 `ops-sparse` 交付独立高性能 Ascend C 融合内核，避免跨仓强耦合；若验收中发现通用反向或依赖算子存在缺口，按任务书 §5 决定是否向 `ops-nn` 补充通用融合算子并声明版本依赖 |

### 参考实现与工程骨架

| 参考来源 | 用途 |
| --- | --- |
| `ops-sparse`: `sparse/scatter/arch35/scatter_host.cpp`、`scatter_kernel.cpp`、`scatter_tiling_data.h` | `arch35` Ascend C SIMT 核启动、按值传递 TilingData、Host 参数校验与日志规范 |
| `ops-sparse`: `sparse/scatter/torch_extension/` 与 `torch_extension/cann_ops_sparse/` | `AclSparseContext` 按 `(device, stream)` 缓存 handle、PyTorch 异步流对接与 `PrivateUse1` 独立注册机制 |
| `op-plugin`: `op_plugin/ops/opapi/ScatterReduceKernelNpuOpApi.cpp`、`ScatterAddKernelNpuOpApi.cpp` | `scatter_reduce` 三入口分派、`out=` / 原地别名与存储校验规范 |
| PyTorch 2.10 `native_functions.yaml`（L7675-L7687）、`derivatives.yaml`、`FunctionsManual.cpp` | 三类 ATen 入口契约、一阶反向公式、整数 `mean` `div_floor_integer` 规则及 `out=` 自动求导拒绝契约 |
| 随包验收工程 `test_cases/acceptance_common/`（`scatter.py`、`harness.py`、`perf.py`、`evaluate.py`、`atk/accuracy_compare.py`） | 精准对齐 9 种 dtype、0D~4D 形状、非连续步长视图、`partial index`、特殊值、非法报错正则、零 H2D/D2H 路由核验及 203 条性能与 >500 MiB 内存口径 |

### 口径裁决

1. **统一五模式公共设备 C ABI**：在 `ops-sparse/include/cann_ops_sparse.h` 定义通用 ND 步长张量描述符 `aclsparseTensorDescr_t`、`aclsparseConstTensorDescr_t` 与公共 workspace 查询接口；本任务导出精确命名的 C 符号 `aclSparseScatterReduce_sum` 与 `aclSparseScatterReduce_mean`（与 `scatter.py` 中 `symbol = "aclSparseScatterReduce_" + reduce` 逐字符一致）。同批 `amax`/`amin`/`prod` 任务沿用完全相同的 7 参数签名与描述符 ABI。
2. **严格逐元素独立索引（严禁假设列共享索引）**：`index` 与 `src`、`self` 维数一致，允许每个非归约坐标 `(d != dim)` 持有完全独立的索引值（对应 `ACC-002`、`P-002`），严禁只取首列索引走 `index_add` 捷径。
3. **精确空分组与 `include_self` 语义**：
   - `count(q) == 0` 时恒有 `output[q] = self[q]`，无论 `include_self` 为 `True` 还是 `False`；
   - `count(q) > 0` 且 `include_self == False` 时完全排除 `self[q]`（即使 `self[q]` 含 `NaN`/`Inf` 也不得污染 `output[q]`）；
   - `count(q) > 0` 且 `include_self == True` 时将 `self[q]` 纳入求和与 `mean` 分母（分母为 `count(q) + 1`）。
4. **累加精度与整数 `mean` 舍入契约**：
   - `float32`、`bfloat16`、`float16` 统一在 **FP32 精度域**完成累加与均值除法，最终按最近值舍入取偶（RNE）写回目标 dtype；`float64` 在 **FP64 精度域**计算；
   - 整数类型（`uint8`、`int8`、`int16`、`int32`、`int64`）求和与均值严格对齐固定 PyTorch 2.10 CPU 参考（`mean` 对齐 PyTorch `c10::div_floor_integer` / `scatter.py` `np.floor(total / denom)` 向负无穷取整，溢出与回绕按冻结接口行为逐元素一致）。
5. **零 H2D/D2H 的设备路由与越界索引保护**：
   - `harness.py::verified_torch_call` 核验 Torch NPU 路由时明确禁止在正常前向/反向调用中出现任何 `H2D`/`D2H` `memcpy`；
   - 因此结构性/元数据非法参数（`dim` 越界、`index` 非 `int64`、`src` 与 `self` dtype 不匹配、`index` 维数或形状超界、设备不一致、非法输出重叠/别名）在 **Host 侧 O(1) 同步拦截**，返回标准错误码及匹配框架的报错信息；
   - 设备侧索引越界（`index[p] < 0` 或 `index[p] >= self.size(dim)`）在 **Kernel 内写前守卫**（阻止越界写破坏显存并触发设备侧错误/Trap），正常合法输入路径**零 D2H 同步、零 H2D/D2H 拷贝**。
6. **一阶反向全 NPU 执行与内存/延迟协同**：
   - 严格遵循 PyTorch 2.10 Autograd 契约（`src.shape == index.shape` 且浮点输入支持一阶反向，覆盖同时求导、仅 `self` 求导、仅 `src` 求导；`out=` 在启用梯度且输入 `requires_grad=True` 时抛出框架 autograd 异常；`sum + include_self=True` 下 `grad_self` 可直接复用 `grad_output`）；
   - 核验全部反向算子在 950PR 上无 CPU 回退，并为 `mean` 反向及 `sum (include_self=False)` 反向设计**融合 NPU 反向内核**，同时消除 `ones_like(src)` 大临时张量分配与多小算子发射延迟，兼顾性能（`GPU/NPU >= 0.3`）与内存（额外峰值 ≤ `max(16 MiB, 1.5 × GPU)`）。
7. **非连续 strided 与 partial index 原生支持**：
   - 支持任意合法非连续 strided 视图（包括 `storage[..., ::2]` 步长非 1 且填充区含非零哨兵值的输入与输出），不强制对大张量做盲目 `contiguous()` 拷贝以免违反内存峰值与 `out=`/原地写回契约；
   - 支持 `index.size(d) <= src.size(d)` 且对 `d != dim` 有 `index.size(d) <= self.size(d)` 的部分索引切片（有效区域外的 `self` 位置保持原值）。
8. **Torch `"add"` 别名兼容**：`op-plugin` 既有 `REDUCE_TYPE_MAP` 将 `"add"` 映射为与 `"sum"` 等价；在 950 分发中保持 `"sum"`（及既有 `"add"` 兼容）路由至 `aclSparseScatterReduce_sum`，`"mean"` 路由至 `aclSparseScatterReduce_mean`，非法 `reduce` 字符串按冻结 PyTorch 契约抛出错误。

### 设计阶段范围

本 PR 仅提交算子设计文档 `docs/design.md`，不包含 `ops-sparse` / `op-plugin` / `ops-nn` 实现代码、测试代码与实机验收报告。代码开发、官方 ATK 精度验证、203 条性能采集及 >500 MiB 内存追踪在设计评审通过并获取 Ascend 950PR 环境后另行提交。文中引用的全部 GPU 耗时与额外内存数据均直接来自随包公开基线文件 `test_cases/performance/gpu_performance_Reduce_sum_mean.csv`，仅作为性能/内存目标参考，**不是** NPU 实测结果。

# 需求分析（required）

## 需求描述

### 1. `ops-sparse` 公共 C 设备接口（统一五模式 ABI）

在 `ops-sparse/include/cann_ops_sparse.h` 新增通用 ND 步长张量描述符、公共 workspace 查询接口，并声明导出以下两个具名设备符号（与任务书 §2.3 逻辑参数顺序一致）：

```c
// 统一 ND 步长张量不透明描述符（五种归约模式共用）
struct aclsparseTensorDescr;
typedef struct aclsparseTensorDescr*       aclsparseTensorDescr_t;
typedef struct aclsparseTensorDescr const* aclsparseConstTensorDescr_t;

aclsparseStatus_t aclsparseCreateTensorDescr(
    aclsparseTensorDescr_t* descr,
    int32_t ndim,
    const int64_t* dims,
    const int64_t* strides,   // 元素步长；传 nullptr 表示 C-contiguous
    aclDataType dataType,
    int32_t deviceId,
    void* values);

aclsparseStatus_t aclsparseDestroyTensorDescr(aclsparseTensorDescr_t descr);
aclsparseStatus_t aclsparseTensorSetValues(aclsparseTensorDescr_t descr, void* values);

// 五种归约模式公共枚举（用于 workspace 查询及内部公共调度）
typedef enum aclsparseScatterReduceOp_t {
    ACL_SPARSE_SCATTER_REDUCE_SUM  = 0,
    ACL_SPARSE_SCATTER_REDUCE_MEAN = 1,
    ACL_SPARSE_SCATTER_REDUCE_AMAX = 2,
    ACL_SPARSE_SCATTER_REDUCE_AMIN = 3,
    ACL_SPARSE_SCATTER_REDUCE_PROD = 4
} aclsparseScatterReduceOp_t;

// 统一 workspace 大小查询接口（无需分配即返回最小必需字节数）
aclsparseStatus_t aclSparseScatterReduceGetWorkspaceSize(
    aclsparseHandle_t handle,
    aclsparseScatterReduceOp_t reduceOp,
    aclsparseConstTensorDescr_t self,
    int64_t dim,
    aclsparseConstTensorDescr_t index,
    aclsparseConstTensorDescr_t src,
    bool include_self,
    aclsparseConstTensorDescr_t output,
    size_t* workspaceSize);

// 本任务须声明并导出的两个具名设备执行符号
aclsparseStatus_t aclSparseScatterReduce_sum(
    aclsparseHandle_t handle,
    aclsparseConstTensorDescr_t self,
    int64_t dim,
    aclsparseConstTensorDescr_t index,
    aclsparseConstTensorDescr_t src,
    bool include_self,
    aclsparseTensorDescr_t output);

aclsparseStatus_t aclSparseScatterReduce_mean(
    aclsparseHandle_t handle,
    aclsparseConstTensorDescr_t self,
    int64_t dim,
    aclsparseConstTensorDescr_t index,
    aclsparseConstTensorDescr_t src,
    bool include_self,
    aclsparseTensorDescr_t output);
```

> 说明：执行接口固定保持 7 个逻辑参数，与任务书 §2.3 完全一致；内部工作区通过 `handle` 既有 `aclsparseEnsureDefaultWorkspace` / `aclsparseSetWorkspace` 管理。同批 `amax`/`amin`/`prod` 任务只需在同一头文件追加 `aclSparseScatterReduce_amax`、`aclSparseScatterReduce_amin`、`aclSparseScatterReduce_prod` 即可复用同一套描述符、状态码、stream 与 workspace 约定。

### 2. PyTorch 原生接口与 ATen 分发

通过 `op-plugin` 注册并路由以下三类 ATen 入口，覆盖 `torch.scatter_reduce`、`Tensor.scatter_reduce`、`torch.scatter_reduce(..., out=out)` 和 `Tensor.scatter_reduce_`：

```text
aten::scatter_reduce.two(
    Tensor self, int dim, Tensor index, Tensor src, str reduce,
    *, bool include_self=True) -> Tensor

aten::scatter_reduce.two_out(
    Tensor self, int dim, Tensor index, Tensor src, str reduce,
    *, bool include_self=True, Tensor(a!) out) -> Tensor(a!)

aten::scatter_reduce_.two(
    Tensor(a!) self, int dim, Tensor index, Tensor src, str reduce,
    *, bool include_self=True) -> Tensor(a!)
```

## 需求拆解

| 编号 | 需求项 | 详细要求 |
| --- | --- | --- |
| FR1 | 统一设备 ABI 与符号导出 | 在 `ops-sparse/include/cann_ops_sparse.h` 确立五模式共享的 ND 描述符、状态码、handle/stream/workspace 契约，并真实导出 `aclSparseScatterReduce_sum` 与 `aclSparseScatterReduce_mean` |
| FR2 | 前向数学语义 | 严格按逐元素索引映射实现 `sum` 与 `mean`、两种 `include_self`、空分组保留 `self` 原值、空 `index` 恒等保留 `self` |
| FR3 | 完整数据类型与精度域 | 按冻结 PyTorch 2.10 契约支持全部 9 种合法 dtype：`float32`、`bfloat16`、`float16`（FP32 累加）、`float64`（FP64 累加）、`uint8`/`int8`/`int16`/`int32`/`int64`（整数精确语义与 `mean` 向负无穷取整） |
| FR4 | 维数、轴与非连续布局 | 支持 0D 标量、1D~ND 合法高维、空张量、正负 `dim`、`partial index`（`index.size(d) <= src.size(d)`，非归约轴 `index.size(d) <= self.size(d)`）及任意合法 strided 非连续视图 |
| FR5 | 三类 Torch 入口与后端路由 | 在 Ascend 950 上将 `scatter_reduce.two`、`scatter_reduce.two_out`、`scatter_reduce_.two` 的 `sum`/`mean` 分支全部路由至设备侧实现，`_dispatch_dump_table` 与 profiler 证明无 CPU 回退、无额外 H2D/D2H |
| FR6 | 独立可加载交付 | 在 `op-plugin` 公共框架尚未合入目标分支前，随任务交付独立可加载的 `PrivateUse1` 注册扩展与 `DECEMBER_NPU_ADAPTER` 原生适配器，验收工程可直接独立运行 |
| FR7 | 一阶反向全设备执行 | 支持 `src.shape == index.shape` 且合法浮点输入的 `grad_self` 与 `grad_src`（联合求导、仅 `self`、仅 `src`），函数式及合法原地入口均验收；`out=` 在启用梯度且输入需梯度时按框架契约报错；原地入口遵循视图、版本计数、保存张量与叶张量限制 |
| FR8 | 参数校验与异常语义 | 校验 `handle`、空指针、越界 `dim`、非法 `index` dtype（非 int64）、`self`/`src`/`output` dtype 或设备不匹配、rank/shape 超界、非法输出重叠/别名及越界/负索引，返回准确状态码与框架异常 |
| FR9 | 确定性模式 | 支持 PyTorch 确定性模式契约：UB 私有化路径天然逐位确定性，大轴原子路径在确定性模式下切至确定性归约分支或严格遵循 PyTorch 2.10 确定性契约 |
| FR10 | 精度与模型训练验收 | 原生与 Torch 各通过 200 固定 + 800 现场随机 ATK 用例（含 `ACC-001/002/003`、特殊值、非法参数、前反向与独立求导），并完成 Segment 聚合 FP32 / BF16 AMP 80 步端到端训练验证 |
| FR11 | 性能验收 | 203 条冻结性能用例（含 `P-001/002/003`）在 950PR 上逐例、逐阶段（前向及适用反向）满足 `GPU Kernel 中位数 / NPU Kernel 中位数 >= 0.3`（warmup ≥ 10、采样 ≥ 30），全部阶段 `kernel_trace_status == "kernel"`，且提供融合内核与 NPU 小算子组合对比 |
| FR12 | 内存与 L2 容量验收 | 全规模额外 HBM 峰值 `<= max(16 MiB, 1.5 × GPU 额外峰值)`；物理 I/O > 500 MiB（`524,288,000` 字节）专项满足总峰值 `<= 1.5 × GPU` 或工作区路线 `workspace <= min(112 MiB, ACL_DEV_ATTR_L2_CACHE_SIZE)` 并附片上执行证据与资源回收检查 |

## 公开接口与跨仓改动范围

| 目标仓 | 规划文件 / 改动范围 | 说明 |
| --- | --- | --- |
| `cann/ops-sparse` | `include/cann_ops_sparse.h`（修改） | 新增 `aclsparseTensorDescr_t` 生命周期 API、`aclsparseScatterReduceOp_t`、`aclSparseScatterReduceGetWorkspaceSize` 及 `aclSparseScatterReduce_sum` / `aclSparseScatterReduce_mean` |
| `cann/ops-sparse` | `sparse/scatter_reduce/`（新增） | 公共描述符校验、Host 路由与 Tiling、`arch35/` Ascend C 前向与可选专用反向内核、`README.md` |
| `cann/ops-sparse` | `sparse/scatter_reduce/torch_extension/`（新增） | 独立可加载的 `PrivateUse1` 注册扩展与 `DECEMBER_NPU_ADAPTER` Python/C++ 适配模块 |
| `cann/ops-sparse` | `test/scatter_reduce/`（新增） | C++ GTest 单元测试（覆盖 C ABI 参数校验、多 stream、workspace 上限、核心功能与性能冒烟） |
| `Ascend/op-plugin` | `op_plugin/ops/opapi/ScatterReduceKernelNpuOpApi.cpp`（修改） | 保留 `< 950` 旧路径；为 Ascend 950 接入 `aclSparseScatterReduce_sum` / `aclSparseScatterReduce_mean` 路由并预留 `amax`/`amin`/`prod` 分发槽位；同步补充 UT 与文档 |
| `cann/ops-nn` | **默认不改动**（按需预留） | 优先由 `ops-sparse` 独立交付专用 Ascend C 内核；仅当评审明确要求将底层融合算子沉淀为通用 `aclnn` 算子时，再按任务书 §5 提交至 `ops-nn` 并注明仓间版本依赖 |

**明确不修改边界**：不改动 `ops-sparse` 既有 `scatter`/`gather`/`spmv`/`spmm` 等算子符号及 `aclsparseContext` 既有字段偏移；不破坏 `op-plugin` 在 Atlas A2/A3（`is_lt_soc_version_950()`）上的既有 `aclnnScatterReduce` 路径；不与同批 `amax`/`amin`/`prod` 任务产生编译或运行期双向依赖。

## 任务书核心约束逐项核对

| 约束项 | 本设计结论 | 落地位置 |
| --- | --- | --- |
| 统一五模式公共 ABI | 五模式共享 `aclsparseTensorDescr_t`、`aclsparseHandle_t`、`aclsparseStatus_t`、`aclSparseScatterReduceGetWorkspaceSize` 与一致 7 参数执行签名；具体归约由符号名区分 | `include/cann_ops_sparse.h` |
| 逐元素独立索引 | 按 `(outer, src_axis, inner)` 逐元素读取 `index[o, k, i]`，绝不假设不同特征列共享索引 | `scatter_reduce_slice_kernel.cpp` / `scatter_reduce_atomic_kernel.cpp` |
| 空分组与 `include_self=False` | 维护命中计数 `count(q)`；`count(q)==0` 必保留 `self[q]`；`count(q)>0 && !include_self` 完全忽略 `self[q]`（含 `NaN`/`Inf` 隔离） | Kernel Epilogue 逻辑 |
| 非连续 strided 视图 | 描述符直接携带每维元素步长 `strides[d]`，Kernel 通过多维步长解码直接读写非连续 `self`/`src`/`index`/`output`，不破坏步长间哨兵填充 | `StridedCoordMapper` + Kernel 读写层 |
| `partial index`（`index.size <= src.size`） | 仅遍历 `index.shape` 覆盖区域；`d != dim` 上超出 `index.size(d)` 的 `self` 区域原样拷贝至 `output`（inplace 不动） | Host 区域拆分 + Kernel 外围直拷 |
| 0D 标量与空张量 | `index.numel()==0` 快速拷贝/no-op（0 workspace）；0D 标量走专用单元素快速路径并校验 `index==0` | `DegenerateQuick` 路径 |
| 原地、视图与 `out=` 别名 | `inplace` 返回原 `self` 且遵守 PyTorch 版本计数/叶张量检查；`out=` 返回原 `out`、支持合法 strided、拒绝内部重叠及不允许的输入输出别名；`out=` 在启用梯度且输入需梯度时遵循 PyTorch 报错 | `ScatterReduceKernelNpuOpApi.cpp` + Host 别名检查 |
| 负索引与非法参数报错 | 结构/元数据错误在 Host 同步报错（错误文本匹配 `scatter.py::_expected_rejection` 正则）；设备侧越界/负索引在 Kernel 写前拦截并触发设备错误，正常路径零 H2D/D2H | `ValidateScatterReduceParams` + Kernel 写前守卫 |
| 异步执行与多 stream 并发 | 全部 kernel 提交至 `handle->stream`（Torch 侧绑定当前 NPU stream），零静态全局 mutable 缓冲，支持多 stream 隔离与临时张量异步生命周期 | `AclSparseContext` + `LaunchScatterReduceKernel` |
| 内存峰值与 112 MiB L2 上限 | Path 1 零 workspace（覆盖全 203 性能用例）；Path 2 workspace 仅与 `self.numel()` 成正比（永不分配 `src`-sized 计数张量），>500 MiB 内存专项工作区仅 `16~32 MiB <= 112 MiB` | `ComputeScatterReduceWorkspace` |

# 详细设计（required）

## 算子分析

### 数学公式与前反向语义

#### 1. 前向归约规则

设规范化归约轴 `d = dim < 0 ? dim + rank : dim`（0D 标量仅允许 `dim ∈ {0, -1}`）。对 `index` 中每个有效多维坐标 `p = (p_0, ..., p_d, ..., p_{r-1})`（满足 `0 <= p_i < index.size(i)`），其目标输出坐标为：

```text
q(p) = (p_0, ..., p_{d-1}, index[p], p_{d+1}, ..., p_{r-1})
```

令 `S(q) = { p | q(p) = q }`，`count(q) = |S(q)|`。输出张量 `result`（形状与 `self` 相同）逐元素定义为：

```text
当 count(q) == 0:
    result[q] = self[q]

当 count(q) > 0:
    total(q) = sum_{p in S(q)} cast_acc(src[p]) + (include_self ? cast_acc(self[q]) : 0)
    sum:  result[q] = cast_out( total(q) )
    mean:
        浮点 dtype: result[q] = cast_out( total(q) / (count(q) + int(include_self)) )
        整数 dtype: result[q] = cast_int( div_floor_integer(total(q), count(q) + int(include_self)) )
```

其中整数向负无穷除法 `div_floor_integer(a, b)`（`b > 0`）定义为：

```text
q = a / b  (C++ 向零截断)
r = a % b
div_floor_integer(a, b) = (r != 0 && a < 0) ? (q - 1) : q
```

这与 PyTorch 2.10 `c10::div_floor_integer` 及随包 Golden `scatter.py`（`np.floor(result)`）完全一致（例如 `(-3) / 2 = -2` 而非 `-1`）。

#### 2. 一阶反向数学公式

一阶反向适用范围为：`src.shape == index.shape`，`self` / `src` 为冻结 PyTorch 2.10 允许求导的浮点类型（`float32`、`bfloat16`、`float16`、`float64`），入口为函数式或合法原地调用；`index` 不求导。记上游梯度为 `g = grad_output`（形状等于 `self.shape`），命中计数为 `count(q) = |S(q)|`：

| 模式 | `include_self` | `grad_self[q]`（`count(q) == 0`） | `grad_self[q]`（`count(q) > 0`） | `grad_src[p]`（映射至 `q = q(p)`） |
| --- | --- | --- | --- | --- |
| `sum` | `True` | `g[q]` | `g[q]`（整张量恒等于 `g`） | `g[q]` |
| `sum` | `False` | `g[q]` | `0` | `g[q]` |
| `mean` | `True` | `g[q]` | `g[q] / (count(q) + 1)` | `g[q] / (count(q) + 1)` |
| `mean` | `False` | `g[q]` | `0` | `g[q] / count(q)` |

关键性质观察：
- `sum` 且 `include_self == True` 时，`grad_self` 恒等于上游梯度 `grad_output`，无需启动任何设备 kernel（与 `scatter.py` L425-431 契约一致）；
- `mean` 反向中，若记统一分母 `denom(q) = max(1, count(q) + int(include_self))`，则 `scaled_g[q] = g[q] / denom(q)` 可**同时服务** `grad_self`（`include_self=True` 时直接为 `scaled_g`）与 `grad_src`（`gather(scaled_g, dim, index)`），避免两次重复除法和 `src`-sized 中间计数张量。

### 逻辑 3D 规范化与任意非连续步长寻址

任意 `r` 维（`r >= 1`）张量按规范化轴 `d` 均可无损映射为三段逻辑维度：

```text
outer_dims = index.shape[0 .. d-1],       outer = prod(outer_dims)
axis_src   = index.size(d),               axis_self = self.size(d)
inner_dims = index.shape[d+1 .. r-1],     inner = prod(inner_dims)
num_slices = outer * inner
```

**核心解耦性质**：对于任意固定的非归约坐标 `(o, i)`（对应唯一的一个切片 `s ∈ [0, num_slices)`），该切片内的归约仅读写 `self` 的 `axis_self` 个槽位，与其他 `num_slices - 1` 个切片**完全数据独立、零写冲突**！

**非连续步长与维度合并优化**：
- Host 在构建 Tiling 时执行 **逻辑维度折叠（Dimension Coalescing）**：分别在 `outer` 段与 `inner` 段内，将所有在 `self`、`src`、`index`、`output` 四张量上同时满足 `stride[k-1] == stride[k] * shape[k]` 的相邻维度合并为单维，将大多数 3D/4D 连续张量直接压平为标准 3D `(outer, axis, inner)`，消除多余取模除法；
- 对未完全折叠的真实非连续高维视图（如 `storage[..., ::2]`），保留紧凑维数 `effOuterDims` / `effInnerDims`（上限 `MAX_NDIM = 8`）及预计算 `FastDivMod` 魔数（乘加移位替代硬件整数除法），在 Kernel 内 O(effDims) 精准计算四张量的物理元素偏移；
- 对 `partial index`（某些 `k != d` 满足 `index.size(k) < self.size(k)`），仅 `index` 覆盖的切片参与归约，非覆盖区域的 `self` 元素在 out-of-place 时通过轻量拷贝写入 `output`（inplace 跳过）。

### 支持数据类型、累加域与特殊值语义

| 输入/输出 dtype | `aclDataType` | 元素字节 | 累加精度域 | 原子实现（Path 2） | 舍入与特殊值规则 |
| --- | --- | --- | --- | --- | --- |
| `float32` | `ACL_FLOAT` | 4 B | `float32` | 原生 FP32 `atomicAdd` | RNE；保留 NaN / ±Inf / -0.0 语义 |
| `bfloat16` | `ACL_BF16` | 2 B | **`float32`**（升精度） | FP32 workspace `atomicAdd` | FP32 累加与除法后 RNE 转 BF16；按 FP32 域避免 BF16 7-bit 尾数累积漂移 |
| `float16` | `ACL_FLOAT16` | 2 B | **`float32`**（升精度） | FP32 workspace `atomicAdd` | FP32 累加与除法后 RNE 转 FP16；防止 65504 中间溢出 |
| `float64` | `ACL_DOUBLE` | 8 B | `float64` | 64-bit CAS `atomicAdd` | IEEE-754 FP64 计算与 RNE |
| `int64` | `ACL_INT64` | 8 B | `int64`（回绕语义） | 64-bit `atomicAdd` / CAS | 逐元素精确一致；`mean` 使用 `div_floor_integer` |
| `int32` | `ACL_INT32` | 4 B | `int32` / `int64` | 32-bit `atomicAdd` | 逐元素精确一致；`mean` 使用 `div_floor_integer` |
| `int16` | `ACL_INT16` | 2 B | `int64`（防均值中间溢出再按契约截断） | Path 1 UB / Path 2 int32 槽位 | 核对冻结 PyTorch 2.10 CPU 溢出与 `div_floor_integer` 行为 |
| `int8` | `ACL_INT8` | 1 B | `int64`（防均值中间溢出再按契约截断） | Path 1 UB / Path 2 int32 槽位 | 同上 |
| `uint8` | `ACL_UINT8` | 1 B | `uint64`（防均值中间溢出再按契约截断） | Path 1 UB / Path 2 uint32 槽位 | 无符号除法（与 floor 等价），核对冻结 PyTorch 2.10 CPU 溢出行为 |

> **关键细节（整数溢出核对）**：对小位宽整数（`uint8`/`int8`/`int16`），PyTorch 2.10 CPU `scatter_reduce` 在 `sum` 时按目标位宽回绕、在 `mean` 时可能受累加位宽影响；开发初期须先运行冻结 PyTorch 2.10 CPU 参考脚本，逐一确认 `sum`/`mean` 在大分组下的精确溢出行为并与 `scatter.py` Golden 对齐。

**特殊值处理规则**：
1. **单组含 `NaN`**：FP32/FP64 累加自然传播 `NaN`，仅影响命中该槽位的结果，不污染相邻槽位；
2. **同号 `Inf`**：`(+Inf) + (+Inf) = +Inf`，`(+Inf) / count = +Inf`（保持正负号）；
3. **异号 `Inf`**：`(+Inf) + (-Inf) = NaN`；
4. **`signed_zero`（`-0.0`）**：空分组未命中时直接拷贝 `self[q]` 保留位级符号；`include_self=False` 且命中位置初值清零从 `+0.0` 开始累加（若全为 `-0.0` 按 IEEE-754 规则处理）；
5. **`include_self=False` 初值非有限隔离**：当 `self[q]` 为 `NaN` 或 `±Inf` 且 `count(q) > 0`、`include_self == False` 时，计算路径**绝不读取或参与运算** `self[q]`（杜绝 `0 * NaN = NaN` 或 `0 * Inf = NaN` 乘零掩码陷阱！）。

### 形状、布局与边界语义

| 场景 | 行为规范 |
| --- | --- |
| 空 `index`（`index.numel() == 0`，如 `src_shape[dim] == 0`） | 输出恒等于 `self`；inplace 零启动返回，out-of-place 仅做 strided 拷贝，零 workspace |
| 空 `self`（`self.numel() == 0` 且 `index.numel() == 0`） | 合法 no-op，直接返回空输出 |
| 0D 标量（`self.dim() == 0, src.dim() == 0, index.dim() == 0`） | 仅允许 `dim ∈ {0, -1}` 且 `index == 0`（否则报错）；`sum`: `include_self ? self + src : src`，`mean`: `include_self ? (self + src) / 2 : src` |
| `partial index`（`index.size(d) < src.size(d)` 或 `d != dim` 时 `index.size(d) < self.size(d)`） | 仅读取 `src` 的 `[0..index.size(k))` 有效子块；超出 `index` 非归约维范围的 `self` 位置保持原值；反向入口按契约要求 `src.shape == index.shape` |
| 非连续视图（如 `storage[..., ::2]`） | 按 `strides` 精准读写目标元素，绝不改写非目标步长空洞中的哨兵数据（`19`） |
| 热点长尾索引（`long_tail`，如 50% 索引落入 bin 0） | Path 1 在片上 UB 内单核独占累加完全无原子争用；Path 2 通过 Warp 级同索引预合并消除热点原子串行化 |
| 原地别名与 `out=` 别名 | `output` 与 `self` 完全相同地址与步长时为合法原地；`out=` 若存在内部存储重叠（如 broadcast/expand 零步长输出）或与 `src`/`index` 存储重叠，在 Host 侧显式拒绝 |

## 统一公共 C ABI 与多模式扩展设计（ops-sparse）

为落实任务书 §1 与 §2.2“统一五种归约模式的 `ops-sparse` 公共设备接口约定”要求，设计以下分层 ABI 规范：

1. **不透明张量描述符（与既有 `aclsparseDnVecDescr_t` 风格一致）**：
   - `aclsparseTensorDescr` 内部存储 `uint32_t signature`、`int32_t ndim`、`int64_t dims[8]`、`int64_t strides[8]`、`aclDataType dataType`、`int32_t deviceId`、`void* values` 及 `bool isContiguous`；
   - 支持 `ndim ∈ [0, 8]`（0D 标量传 `ndim=0, dims=nullptr, strides=nullptr`），覆盖 PyTorch 常规高维需求，且可扩展至更高维（`ndim > 8` 动态存储）；
   - `aclsparseTensorSetValues` 允许调用方在迭代或复用场景零开销更新数据指针，无需反复创建/销毁描述符。
2. **统一状态码映射（复用 `aclsparseStatus_t`）**：
   - `handle == nullptr` 或签名失效 -> `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` / `ACL_SPARSE_STATUS_NOT_INITIALIZED`；
   - 描述符为空、`dim` 越界、`index` 非 `ACL_INT64`、dtype 不一致、rank/shape 违约、设备不一致、非法输出重叠 -> `ACL_SPARSE_STATUS_INVALID_VALUE`；
   - 不支持的 dtype 或架构不匹配 -> `ACL_SPARSE_STATUS_NOT_SUPPORTED` / `ACL_SPARSE_STATUS_ARCH_MISMATCH`；
   - 工作区分配失败或超出用户 `aclsparseSetWorkspace` 容量 -> `ACL_SPARSE_STATUS_ALLOC_FAILED` / `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`；
   - Kernel 发射或设备执行异常 -> `ACL_SPARSE_STATUS_EXECUTION_FAILED`。
3. **五模式共享框架与独立符号导出**：
   - 公开符号严格按模式具名导出：`aclSparseScatterReduce_sum`、`aclSparseScatterReduce_mean`（后续同批任务并行导出 `aclSparseScatterReduce_amax`、`aclSparseScatterReduce_amin`、`aclSparseScatterReduce_prod`）；
   - 内部公共层 `sparse/scatter_reduce/scatter_reduce_common.h/.cpp` 提供共享的描述符校验、维度折叠、别名检查与 handle workspace 调度，避免三份任务重复造轮子。

## 算子实现

### 文件与工程改动

| 仓库 | 文件路径 | 改动类型 | 职责说明 |
| --- | --- | --- | --- |
| `ops-sparse` | `include/cann_ops_sparse.h` | 修改 | 新增 `aclsparseTensorDescr_t` 声明、`aclsparseScatterReduceOp_t`、`aclSparseScatterReduceGetWorkspaceSize`、`aclSparseScatterReduce_sum`、`aclSparseScatterReduce_mean` |
| `ops-sparse` | `sparse/scatter_reduce/scatter_reduce_descr.cpp` | 新增 | `aclsparseTensorDescr_t` 创建、销毁、校验、contiguous 判定与内存重叠检查 |
| `ops-sparse` | `sparse/scatter_reduce/scatter_reduce_common.h` | 新增 | 公共参数校验、3D 维度折叠、`FastDivMod` 计算与五模式共享调度协议 |
| `ops-sparse` | `sparse/scatter_reduce/arch35/scatter_reduce_tiling_data.h` | 新增 | Host/Kernel 共享按值 Tiling 结构、硬件 UB/L2 分块常量与路径枚举 |
| `ops-sparse` | `sparse/scatter_reduce/arch35/scatter_reduce_host.cpp` | 新增 | `aclSparseScatterReduce_sum` / `_mean` 与 `GetWorkspaceSize` 入口、路径路由、workspace 计算与 kernel 发射 |
| `ops-sparse` | `sparse/scatter_reduce/arch35/scatter_reduce_kernel.h` | 新增 | 各路径 kernel launcher（`*_do`）声明 |
| `ops-sparse` | `sparse/scatter_reduce/arch35/scatter_reduce_slice_kernel.cpp` | 新增 | Path 0（空/0D 标量）与 Path 1（UB 私有化单发射融合 `SliceLocal`：连续向量化 + 通用步长两套模板，覆盖全部 9 dtype） |
| `ops-sparse` | `sparse/scatter_reduce/arch35/scatter_reduce_atomic_kernel.cpp` | 新增 | Path 2（大 `self_axis` L2 驻留两阶段 `GlobalAtomic-L2`：Init + Warp 预合并原子累加 + Epilogue，含确定性模式分支） |
| `ops-sparse` | `sparse/scatter_reduce/arch35/scatter_reduce_bwd_kernel.cpp` | 新增 | 专用一阶反向融合内核（`mean` 反向融合计数/除/gather/mask 及 `sum(include_self=False)` 融合掩码+gather） |
| `ops-sparse` | `sparse/scatter_reduce/torch_extension/` | 新增 | 独立可加载 `PrivateUse1` 注册扩展（`scatter_reduce.py` + `csrc/scatter_reduce.cpp`）及原生验收适配器 `december_scatter_adapter.py` |
| `ops-sparse` | `sparse/scatter_reduce/README.md` | 新增 | 接口文档、约束说明、构建与调用示例 |
| `ops-sparse` | `test/scatter_reduce/` | 新增 | `CMakeLists.txt` 与 C++ GTest（C ABI 契约、多 stream、workspace 上限、功能/性能冒烟） |
| `op-plugin` | `op_plugin/ops/opapi/ScatterReduceKernelNpuOpApi.cpp` | 修改 | 保留 `< 950` 路径；Ascend 950 路由 `sum`/`mean` 至 `aclSparseScatterReduce_sum`/`_mean`，预留 `amax`/`amin`/`prod` 分支；接入三入口别名/`out=`/原地契约 |
| `op-plugin` | `test/test_base_ops/test_scatter_reduce.py` | 修改/新增 | 补充 Ascend 950 `sum`/`mean` 三入口、9 dtype、非连续视图、特殊值与一阶反向 UT |

### Host（参数校验、路径分派、Workspace 规划与 Tiling）设计

#### 1. 参数校验顺序（O(1) 同步完成，零 D2H）

```text
1.  handle == nullptr 或 signature != kAclSparseHandleSignature      -> HANDLE_IS_NULLPTR / NOT_INITIALIZED
2.  self / index / src / output 任一描述符为空或签名失效              -> INVALID_VALUE
3.  设备一致性：self / index / src / output 的 deviceId 须一致        -> INVALID_VALUE
4.  dtype 校验：
    - index.dataType != ACL_INT64                                    -> INVALID_VALUE (Torch: "index dtype must be int64")
    - self.dataType 不在支持集 {FP32, BF16, FP16, FP64, U8, I8, I16, I32, I64} -> NOT_SUPPORTED
    - src.dataType != self.dataType 或 output.dataType != self.dataType -> INVALID_VALUE (Torch: "self.dtype and src.dtype must match")
5.  rank 校验：index.ndim == self.ndim == src.ndim == output.ndim    -> INVALID_VALUE (Torch: "index must have same number of dimensions")
6.  dim 校验与归一化：
    - ndim == 0：要求 dim ∈ {0, -1}，归一化 d = 0；否则               -> INVALID_VALUE (Torch: "dimension out of range")
    - ndim > 0 ：要求 dim ∈ [-ndim, ndim-1]，归一化 d = dim < 0 ? dim + ndim : dim；否则 -> INVALID_VALUE
7.  shape 校验：
    - output.dims[k] == self.dims[k]（全维）                          -> INVALID_VALUE
    - index.dims[k] <= src.dims[k]（全维）                            -> INVALID_VALUE
    - 对所有 k != d：index.dims[k] <= self.dims[k]                    -> INVALID_VALUE
    - 当 index.numel() > 0 且 ndim > 0 时，要求 self.dims[d] > 0      -> INVALID_VALUE
8.  数据指针与重叠/别名校验：
    - 非空张量 values == nullptr                                      -> INVALID_VALUE
    - output 存在内部存储重叠（如零步长/反向重叠步长）                 -> INVALID_VALUE
    - output 与 src 或 index 物理存储区间重叠                         -> INVALID_VALUE
    - output 与 self：仅允许完全不重叠，或完全同地址同 shape 同 stride（合法原地）；部分重叠 -> INVALID_VALUE
9.  空张量 / 0D 快速路由：
    - index.numel() == 0：若 output == self 直接返回 SUCCESS；否则发起单次 strided copy 返回
    - ndim == 0：进入 0D 标量单元素快速路径（零 workspace）
```

> 在 Torch 适配层，步骤 4~8 的错误消息严格对齐 PyTorch 2.10 原生报错文案，确保 100% 匹配随包 `scatter.py::_expected_rejection` 对 `dim`、`index_dtype`、`src_dtype`、`index_rank` 的正则校验。

#### 2. 四路径分派策略

令 `outer = prod(index.dims[0..d-1])`、`axis_src = index.dims[d]`、`axis_self = self.dims[d]`、`inner = prod(index.dims[d+1..r-1])`、`num_slices = outer * inner`、`accBytes = (fp64/int64 ? 8 : 4)`。记单切片 UB 驻留所需表大小 `sliceTableBytes = axis_self * (accBytes + needCount * 4)`（其中 `needCount = (isMean || !include_self) ? 1 : 0`）。

| 路径 | 触发条件 | 发射 Kernel 数 | Workspace 占用 | 原子竞争 | 确定性 | 典型覆盖用例 |
| --- | --- | --- | --- | --- | --- | --- |
| **Path 0：`DegenerateQuick`** | `index.numel() == 0` 或 `ndim == 0` | 0（inplace 空）或 1（AIV） | **0 B** | 无 | 确定性 | 空张量、0D 标量 |
| **Path 1A：`SliceLocal-Contig`** | `sliceTableBytes <= UB_SLICE_LIMIT`（保守 `64 KB`）且 `num_slices >= 1`（或 `axis_src` 较小）且归约内/外布局可折叠为连续 3D（`inner == 1` 或内维连续） | **1（单发射融合 AIV）** | **0 B** | **无** | **天然确定性** | **全部 203 条性能用例**（`P-001` 32 bins、`P-002` 4096 bins、`P-003` 257 bins、`perf-000..199` 8~512 bins） |
| **Path 1B：`SliceLocal-Strided`** | `sliceTableBytes <= UB_SLICE_LIMIT` 且含真实非连续步长视图或高维未折叠布局 | **1（单发射融合 AIV）** | **0 B** | **无** | **天然确定性** | `ACC-002/003`、`P-001` 及全部 50 条固定 strided 精度用例与 51 条 strided 性能用例 |
| **Path 2：`GlobalAtomic-L2`** | `sliceTableBytes > UB_SLICE_LIMIT`（如 `axis_self > 8192`），或极少切片配超大 `axis_src` 需跨核并行归约 | 2~3（Init → SIMT Atomic → Epilogue） | 仅与 `self.numel()` 成正比（按 dtype 与计数需求为 `4/8/12 B/元素`，上界 `<= 12 * self.numel()` B） | Warp 预合并降争用 | 确定性模式切确定性归约 | >500 MiB 内存专项（`src=[4194304, 16]`, `self=[262144, 16]`, `axis_self=262144`） |

> **关键设计收益**：
> - `P-001`（`axis_self=32`）、`perf-049/105/137/161`（`axis_self=512`）、`P-002`（`axis_self=4096, sum, include_self=True` -> `needCount=0`, `sliceTableBytes = 4096 * 4 B = 16 KB`）、`P-003`（`axis_self=257, mean` -> `sliceTableBytes = 257 * 8 B = 2.06 KB`）**全部落入 Path 1 单发射 UB 私有化路径**：单次发射、零 workspace、零 GM 原子、免疫 50% `long_tail` 冲突！
> - 若 `P-002`（`num_slices = 64`、`axis_src = 65536`）实测单核处理 `65536` 元素偏慢（当 `num_slices` 与 AIV 核数相当或偏少时），Path 1 内置 **K-Split 备选开关**：将 `axis_src` 切分为 `splitK` 段（每核仍用片上 `16 KB` UB 局部累加），最后仅做 `splitK` 次无争用合并写回，额外 workspace 仅 `splitK * self_numel * 4 B`（`splitK=4` 时 `4 MiB`），在实机调优中按 `msprof` 数据择优定参。

#### 3. Workspace 计算公式、上界与 112 MiB L2 证明

```text
记 N_self = self.numel()，accElemBytes = (dtype ∈ {FP64, I64} ? 8 : 4)。
needCount = (reduce == MEAN || !include_self) ? 1 : 0
needAcc   = !(dtype == FP32 && include_self && output != self && output.isContiguous)

Path 0 / Path 1 (SliceLocal):
    workspaceBytes = 0

Path 2 (GlobalAtomic-L2):
    accBytes   = needAcc   ? AlignUp256(N_self * accElemBytes) : 0
    countBytes = needCount ? AlignUp256(N_self * 4)            : 0
    workspaceBytes = accBytes + countBytes
```

> **`acc_buf` / `count_buf` 初始化与 Epilogue 约定**（保证空组保留 `self`，且 `sum + include_self=True` 在 `needCount=0` 时仍正确）：
> - `FP32 + include_self=True + out-of-place 连续输出`：跳过 `acc_buf`，Stage A 将 `self` 直接拷入 `output` 作为初始累加器（`mean` 在 Stage C 就地对 `output` 除以 `count + 1`）；
> - 其余 `include_self=True` 配置（含 FP64/BF16/FP16、原地或非连续输出）：Stage A 将 `self`（升精度）预置入 `acc_buf`，Stage C 直接写回；`sum` 无需 `count_buf`，空组由预置的 `self` 自然保留；
> - `include_self=False`：`acc_buf` 清零，`count_buf` 统计命中次数，Stage C 对空组写回 `self`、对命中组写回 `acc`（`mean` 再除以 `count`）。
>
> 上述约定下，Path 2 workspace 上界为 `12 B/元素`（FP64/I64 的 `8 B acc + 4 B count`），其余配置不超过 `8 B/元素`。

**典型与最大验收规模 Workspace 与 L2 容量对照**：

| 规模场景 | `src_shape` | `self_shape` | dtype / mode | 物理 I/O 总量 | 命中路径 | 所需 Workspace | 与 112 MiB L2 关系 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `P-001` | `[1024, 32]` | `[32, 32]` | FP32 / `mean` | 0.90 MiB | Path 1B | **0 B** | 0%（全片上 UB） |
| `P-002` | `[65536, 64]` | `[4096, 64]` | BF16 / `sum` | 50.00 MiB | Path 1A | **0 B**（K-Split=4 时 4 MiB） | 0% ~ 3.6% |
| `P-003` | `[2048, 4095]` | `[2048, 257]` | FP32 / `mean` | 136.00 MiB | Path 1A | **0 B** | 0%（全片上 UB） |
| **>500 MiB 内存专项（`scatter.py` memory suite）** | `[4194304, 16]` | `[262144, 16]` | FP32 / `sum` (`inc=True`, func) | **1088 MiB** | Path 2 | **0 B**（直写 `output`） | **0%** |
| **>500 MiB 内存专项（`mean` / `inc=False` / inplace FP32）** | `[4194304, 16]` | `[262144, 16]` | FP32 / `mean` | **1088 MiB** | Path 2 | **`16 MiB` (`count`) + `16 MiB` (`acc`) = `32 MiB`**（`inc=True` 且 out-of-place 仅 `16 MiB`） | **14.3% ~ 28.6% ≪ 112 MiB** |
| **>500 MiB 内存专项（假设 BF16 `mean` 变体）** | `[4194304, 16]` | `[262144, 16]` | BF16 / `mean` | >500 MiB | Path 2 | **`32 MiB`**（FP32 acc `16 MiB` + uint32 count `16 MiB`） | **28.6% ≪ 112 MiB** |

> 所有乘法与加法在 Host 侧均通过 64 位溢出保护计算；当用户经 `aclsparseSetWorkspace` 注入的显存小于 `workspaceBytes` 时返回 `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`，绝不悄悄重分配。在稳态调用中复用 handle 内置 grow-only workspace，单次调用零 `aclrtMalloc`/`aclrtFree`。

#### 4. 按值下发 Tiling 数据结构

全部 Tiling 结构体通过值传递直接进入 Kernel 参数，无独立 tiling GM、无 H2D 拷贝：

```cpp
constexpr uint32_t kScatterReduceMaxDims = 8u;

struct FastDivModU64 {
    uint64_t divisor;
    uint64_t magic;
    uint32_t shift;
};

struct ScatterReduceTilingData {
    // 逻辑 3D 核心规模
    uint64_t outerSize;         // prod(index.dims[0..dim-1])
    uint64_t axisSrcSize;       // index.dims[dim]
    uint64_t axisSelfSize;      // self.dims[dim]
    uint64_t innerSize;         // prod(index.dims[dim+1..ndim-1])
    uint64_t totalIndexNumel;   // outerSize * axisSrcSize * innerSize
    uint64_t totalSelfNumel;    // self.numel()

    // 折叠后连续 3D 步长（Path 1A / Path 2 连续快路径使用）
    int64_t selfOuterStride;
    int64_t selfAxisStride;
    int64_t selfInnerStride;
    int64_t srcOuterStride;
    int64_t srcAxisStride;
    int64_t srcInnerStride;
    int64_t idxOuterStride;
    int64_t idxAxisStride;
    int64_t idxInnerStride;
    int64_t outOuterStride;
    int64_t outAxisStride;
    int64_t outInnerStride;

    // 通用高维非连续描述（Path 1B / Path 2 非连续路径使用）
    uint32_t ndim;
    uint32_t reduceDim;
    uint64_t indexDims[kScatterReduceMaxDims];
    uint64_t selfDims[kScatterReduceMaxDims];
    int64_t  selfStrides[kScatterReduceMaxDims];
    int64_t  srcStrides[kScatterReduceMaxDims];
    int64_t  idxStrides[kScatterReduceMaxDims];
    int64_t  outStrides[kScatterReduceMaxDims];

    // 调度与语义编码
    uint32_t usedCoreNum;
    uint32_t threadsPerBlock;   // SIMT blockDim.x (128 / 256 / 512)
    uint32_t innerTileCols;     // Path 1A 列向量化宽度 (1 / 8 / 16)
    uint8_t  reduceOp;          // 0 = SUM, 1 = MEAN (预留 2=AMAX, 3=AMIN, 4=PROD)
    uint8_t  includeSelf;       // 0 / 1
    uint8_t  dtypeCode;         // 0=FP32, 1=BF16, 2=FP16, 3=FP64, 4=U8, 5=I8, 6=I16, 7=I32, 8=I64
    uint8_t  pathId;            // 0=Degenerate, 1=SliceLocalContig, 2=SliceLocalStrided, 3=GlobalAtomicL2
    uint8_t  isInplace;         // 1 = output 与 self 同地址同布局
    uint8_t  isPartialIndex;    // 1 = 存在非归约轴 index.size(k) < self.size(k)
    uint8_t  deterministic;     // 1 = 确定性模式
    uint8_t  isStrided;         // 1 = 至少一个张量非连续
};
```

### Kernel 设计（Ascend 950PR / dav-3510）

#### 总体执行管线

```text
aclSparseScatterReduce_sum / aclSparseScatterReduce_mean (Host)
 ├─ O(1) 参数与别名/重叠校验（零 D2H）
 ├─ [index.numel() == 0] ──> inplace 直接返回 / out-of-place 单次 StridedCopy (0 ws)
 ├─ [ndim == 0] ───────────> Path 0: 0D 标量单元素 Kernel (0 ws, 校验 index == 0)
 ├─ [sliceTableBytes <= 64 KB] ──> Path 1: 单发射 UB 私有化融合 Kernel (AIV-only, 0 ws, 0 GM 原子)
 │    ├─ Path 1A (连续 3D / 内维连续):
 │    │    ├─ inner == 1 (如 P-003 dim=-1): 核间按行均分; UB 驻留 acc[axisSelf] + count[axisSelf]
 │    │    └─ inner > 1  (如 P-001/P-002 dim=0): 核间按列块(T_inner=8/16)均分; 合并 GM 读 + UB 驻留累加
 │    └─ Path 1B (非连续视图 / 高维): 核间按 slice 均分; 多维步长精确寻址 + UB 驻留累加
 │    └─ 同核融合 Epilogue: 空组保留 self / include_self / mean 除法(整数 floor) / RNE 写回
 └─ [sliceTableBytes > 64 KB] ───> Path 2: L2 驻留大轴两阶段管线 (workspace <= 12 * N_self B)
      ├─ Stage A (AIV Vector): 融合初始化 acc_buf 与 count_buf
      ├─ Stage B (AIV SIMT): grid-stride + Warp 热索引预合并 + 越界写前守卫 + GM 原子累加
      └─ Stage C (AIV Vector): count==0 保留 self / include_self / mean 除法 / RNE 写回任意 strided output
```

#### Path 1：单发射 UB 私有化融合 Kernel（`scatter_reduce_slice_kernel.cpp`）

本路径为 203 条性能用例的主力执行路径，采用 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`，在单次 kernel 发射内完成全部归约与写回：

1. **模式 A：行内归约（`inner == 1`，如 `P-003` `[2048, 4095] -> [2048, 257], dim=1`）**
   - **核间切分**：将 `outer` 行均匀分派至 `usedCores = min(outer, aivCoreNum)` 个 AIV 核，每核独占连续行段 `[rowStart, rowEnd)`，零跨核通信；
   - **片上 UB 布局**：
     - `accUb[axisSelf]`（FP32/FP64/int64，257 bins 仅占 `1.03 KB`）与 `countUb[axisSelf]`（uint32，`1.03 KB`）常驻 UB，每行开始用向量 `Duplicate` O(1) 清零；
     - 开辟双缓冲输入槽 `srcBuf0/1[TILE_K]` + `idxBuf0/1[TILE_K]`（`TILE_K = 1024`：`src` 4 KB × 2 + `index` 8 KB × 2 = `24 KB`），通过显式 `MTE2_V` / `V_MTE2` 事件流水搬入当前行的 `src` 与 `index`；
   - **归约与越界守卫**：按 `TILE_K` 步进遍历 `k ∈ [0, axisSrc)`，在 UB 内将 `bf16`/`fp16` 经向量 `Cast` 批量提升为 FP32，随后标量循环校验 `0 <= idx < axisSelf`（越界立即触发设备错误保护、不越界写 UB/GM）并累加 `accUb[idx] += val`、`countUb[idx] += 1`；
   - **同核融合 Epilogue**：整行扫描完成后，用向量指令直接对 UB 内长度为 `axisSelf` 的数组执行：
     - 搬入 `selfRow[axisSelf]`（仅当 `includeSelf == 1` 或存在 `count == 0` 槽位；`includeSelf == 0` 时对 `count > 0` 位置先用 `Select` 掩码屏蔽 `selfRow` 再参与运算，彻底隔离 `self` 中的 `NaN`/`Inf`）；
     - `mean` 时计算 `denom = max(1, count + includeSelf)` 并执行向量 `Div`（整数走标量/向量精确 `div_floor_integer`）；
     - RNE `Cast` 回目标 dtype，通过 `DataCopyPad` 一次合并写出整行 `output`。

2. **模式 B：列向分段聚合（`inner > 1` 且内维连续，如 `P-001` `[1024, 32] -> [32, 32]`、`P-002` `[65536, 64] -> [4096, 64]`、`perf-049..161` `[8192, 32] -> [512, 32]`）**
   - **为什么必须按列块向量化（`T_inner`）**：若每个线程独立按列读 `src[k, c]`，在 `dim=0` 下单列跨行步长为 `inner`（32/64 元素），单元素散读 GM 带宽利用率极低；改为每个 AIV 核一次处理 `T_inner`（如 `8` 或 `16`，满足 `T_inner * axisSelf * (accBytes + needCount * 4) <= 128 KB`）个相邻特征列后：
     - 每次沿 `k` 连续搬入 `TILE_K × T_inner` 的 2D 子块（例如 `TILE_K = 128, T_inner = 8`：`src` 仅 `4 KB`、`index` 仅 `8 KB`），GM 访问变为 **连续 32B/64B 突发读**，带宽利用率大幅提升；
     - 在 UB 中维护 `accUb[T_inner][axisSelf]` 与 `countUb[T_inner][axisSelf]`（例如 `P-001` 32 bins × 8 列仅 `2 KB`；`perf-049` 512 bins × 4 列仅 `16 KB`；`P-002` 4096 bins × 1 列仅 `16 KB`），写回同样按列块连续写出；
     - 仍严格按逐元素 `index[k, c]` 寻址每一列，100% 兼容每列不同索引（`ACC-002`、`P-002`）。

3. **模式 C：非连续步长与高维通用切片（`Path 1B`）**
   - 核间按 `num_slices = outer * inner` 均分；每切片先由多维步长表计算基准基址 `baseSelf/baseSrc/baseIdx/baseOut`，沿归约轴仅递增恒定步长 `selfAxisStride`/`srcAxisStride`/`idxAxisStride`/`outAxisStride`，在 UB 驻留 `accUb[axisSelf]` 与 `countUb[axisSelf]` 完成归约，并逐元素按 `outAxisStride` 写回，**绝不触碰步长空洞**（保护 `storage[..., ::2]` 哨兵）。

4. **片上 UB 内存预算（Ascend 950PR 单 AIV 核，保守控制 ≤ 192 KB）**

| Path 1 配置 | `accUb` + `countUb` | 双缓冲 `src` + `index` 输入 | `self` / `out` 临时缓冲 | 总 UB 占用 |
| --- | --- | --- | --- | --- |
| 行内 `P-003`（`axisSelf=257`, FP32 `mean`） | `2056 B`（`~2.01 KiB`） | `2 × (4 + 8) KiB = 24 KiB` | `4 KiB` | **~30 KiB** |
| 列向连续（`axisSelf=32, T_inner=8`, FP32 `mean`） | `2 KiB` | `2 × (4 + 8) KiB = 24 KiB` | `4 KiB` | **~30 KiB** |
| 非连续 `P-001`（`axisSelf=32, Path 1B`, FP32 `mean`） | `256 B` / 切片 | `2 × (4 + 8) KiB = 24 KiB` | `2 KiB` | **~26 KiB** |
| 列向 `perf-049`（`axisSelf=512, T_inner=4`, BF16 `mean`） | `16 KiB` | `2 × (2 + 8) KiB = 20 KiB` | `16 KiB` | **~52 KiB** |
| 列向 `P-002`（`axisSelf=4096, T_inner=1`, BF16 `sum, inc=True`） | `16 KiB`（无 `countUb`） | `2 × (2 + 8) KiB = 20 KiB` | `16 KiB` | **~52 KiB** |
| Path 1 上限（`axisSelf=8192`, FP32 `mean`） | `64 KiB` | `2 × (4 + 8) KiB = 24 KiB` | `32 KiB` | **~120 KiB ≤ 192 KiB** |

#### Path 2：大轴 L2 驻留两阶段 Kernel（`scatter_reduce_atomic_kernel.cpp`）

当 `sliceTableBytes > 64 KB`（如 >500 MiB 内存专项 `src=[4194304, 16]`, `self=[262144, 16]`，`axisSelf = 262,144`）时触发 Path 2：

1. **Stage A（融合初始化，AIV Vector）**：
   - 若为 `FP32 + include_self=True` 且 out-of-place 连续输出：跳过 `acc_buf` 分配，将 `self` 直接拷入 `output` 作为初始累加器；否则 `include_self=True` 时将 `self`（升精度）预置入 `acc_buf`，`include_self=False` 时将 `acc_buf` 清零。仅当 `needCount=1` 时分配并将 `count_buf`（`uint32_t`）清零。
2. **Stage B（SIMT 热索引预合并原子累加，AIV SIMT）**：
   - 核模型：`__simt_vf__`（`blockDim.x = 256` 或 `512`，按 `totalIndexNumel` 做 grid-stride 循环，满核启动全部 AIV 核）；
   - **越界写前守卫**：读取 `idx = index[p]` 后立即判定 `if (idx < 0 || idx >= axisSelfSize)`，越界时立即终止当前写入并触发设备错误（不破坏任何 HBM 地址）；
   - **Warp/Subgroup 热索引预合并**：在相邻线程映射到同一线性目标槽位 `q`（`long_tail` 分布中高频出现，如 50% 线程均指向 `idx == 0`）时，利用同线程束归约将重复槽位的 `val` 与 `count` 先在寄存器合并，再仅由 leader 线程发起 1 次 `atomicAdd(&acc[q], mergedVal)` 与 `atomicAdd(&count[q], mergedCnt)`，成倍降低 L2 原子队列冲突；
   - **分类型原子原语**：
     - `FP32` / `BF16` / `FP16`：先提升至 `float`，对 `float* acc_buf` 执行硬件 FP32 `atomicAdd`；
     - `FP64` / `INT64`：对 64 位槽位执行 CAS（`atomicCAS`）原子加；
     - `INT32`：32 位整型 `atomicAdd`；
     - `INT16` / `INT8` / `UINT8`：在 `int32`/`uint32` 累加槽执行 32 位 `atomicAdd`（既避免 8/16 位 CAS 伪共享，又为 `mean` 保留中间精度并在 Epilogue 按冻结 PyTorch 契约规整）。
   - **L2 片上驻留局部性**：对最大内存专项 `self=[262144, 16]`，`acc_buf`（16 MiB）与 `count_buf`（16 MiB）合计 `32 MiB`，仅占 Ascend 950PR `112 MiB` L2 缓存的 **28.6%**，原子读写热点高度驻留于 L2 片上缓存，避免高频 HBM 往返。
3. **Stage C（向量化 Epilogue，AIV Vector）**：
   - 按 `totalSelfNumel` 均分至全部 AIV 核，向量化读入累计器（`acc_buf`，或 Stage A 中作为累计器的连续 `output`）与 `count`（仅 `needCount=1` 时）：
     - `include_self == 1` 且 `reduce == SUM`：累计器已在 Stage A 预置 `self`，直接 RNE 写回 `output[q]`（无需读取/重复加入 `self`，无需 `count`；空组由预置的 `self` 自然保留）；
     - `include_self == 1` 且 `reduce == MEAN`：累计器已含 `self`，计算 `acc[q] / (count[q] + 1)`（整数用 `div_floor_integer`）后 RNE 写回 `output[q]`（`count == 0` 时除以 1，结果即 `self`）；
     - `include_self == 0`：`count[q] == 0` 时直接写出 `self[q]`（inplace 跳过）；`count[q] > 0` 时 `reduce == MEAN` 计算 `acc[q] / count[q]`（整数用 `div_floor_integer`）后写回，`reduce == SUM` 直接写回 `acc[q]`；
     - `output` 支持任意 strided 写回。
4. **确定性模式处理（`deterministic == 1`）**：
   - Path 1 全程无原子、按固定 `k = 0..axisSrc-1` 顺序累加，天然满足逐位确定性；
   - Path 2 在 `deterministic == 1` 时，对整型直接走原子（整数加法满足交换律与结合律，结果唯一确定），对浮点类型在核实 PyTorch 2.10 `use_deterministic_algorithms(True)` 对 `scatter_reduce` 的公开契约（是否要求确定性结果或按框架契约报错）后对应执行：若要求确定性设备结果，则按 `(q, p)` 分块排序后确定性归约或按切片串行归约，确保重复运行结果逐位一致。

#### 越界索引检测与零 H2D/D2H 兼容设计

| 校验类型 | 触发阶段 | 是否产生 H2D/D2H | 行为说明 |
| --- | --- | --- | --- |
| 结构/元数据错误（`dim`、`index_dtype`、`src_dtype`、`index_rank`、`shape`、设备、重叠） | Host 入口同步校验 | **无** | 在 Kernel 发射前直接返回 `ACL_SPARSE_STATUS_INVALID_VALUE` 或抛出 PyTorch `RuntimeError`/`IndexError` |
| 索引值越界（`index[p] < 0` 或 `index[p] >= self.size(dim)`） | Kernel 内写前守卫 | **无（正常路径零 H2D/D2H）** | 写前拦截防止非法写越界，通过 Ascend C 设备断言 / 错误状态上报；合法输入路径零 D2H 拷贝与零同步，完全满足 `harness.py::verified_torch_call` 约束 |

### PyTorch 后端适配与一阶反向设计（op-plugin + Autograd）

#### 1. `op-plugin` 三入口统一分发设计

改造 `Ascend/op-plugin/op_plugin/ops/opapi/ScatterReduceKernelNpuOpApi.cpp`：

```cpp
// 统一分发逻辑示意（保留 < 950 既有路径，950 路由至 ops-sparse）
if (!op_plugin::utils::is_lt_soc_version_950()) {
    // 1. 校验 reduce 字符串 ∈ {"sum", "add", "mean", "amax", "amin", "prod"}
    //    ("sum"/"add" -> aclSparseScatterReduce_sum, "mean" -> aclSparseScatterReduce_mean,
    //     预留 "amax"/"amin"/"prod" 分发槽位对接同批任务)
    // 2. Host 侧按 PyTorch 2.10 契约完成 dim/dtype/rank/shape/device/overlap/alias 校验
    // 3. 获取当前流 c10_npu::getCurrentNPUStream() 绑定线程/流级 aclsparseHandle_t
    // 4. 封装 self/index/src/output 为 aclsparseTensorDescr_t（直传真实 strides，零冗余 contiguous 拷贝）
    // 5. 异步调用 aclSparseScatterReduce_sum / aclSparseScatterReduce_mean
    // 6. 返回 result / out / self 原对象
}
```

三类入口关键契约核对：
- **`aten::scatter_reduce.two`（函数式）**：创建与 `self` 同 shape、dtype、device 的新输出张量（保留合法布局），调用设备符号，严禁修改 `self`/`src`/`index`；
- **`aten::scatter_reduce.two_out`（`out=`）**：核验 `out` dtype/device 与 `self` 一致、无内部存储重叠、不与 `src`/`index` 存储重叠；若 `out.sizes() != self.sizes()` 按 PyTorch 2.10 `out=` resize 规则调整；支持非连续 `out`（如 `storage[..., ::2]`）直接按步长写回并返回原 `out` 对象身份（`result is out`）；启用梯度记录且输入需梯度时由 PyTorch Autograd 拦截并抛 `RuntimeError`；
- **`aten::scatter_reduce_.two`（原地）**：原位更新 `self` 并返回 `self` 原对象身份（`result is self`）；遵循 PyTorch 视图检查、叶张量 `requires_grad` 原地限制及 `version_counter` 递增语义。

#### 2. 独立可加载注册方案与原生适配器

- **独立 Torch 扩展**（`ops-sparse/sparse/scatter_reduce/torch_extension/`）：当 `op-plugin` 公共 PR 尚未合入目标环境时，参考 `sparse/scatter/torch_extension/`，使用 `TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)` / `@impl(..., "PrivateUse1")` 注册 `scatter_reduce.two`、`scatter_reduce.two_out`、`scatter_reduce_.two`，加载后即可使 `torch._C._dispatch_has_kernel_for_dispatch_key(..., "PrivateUse1")` 返回 `True` 并完整通过官方 ATK Torch 套件；待 `op-plugin` 主干合入后直接复用主干注册；
- **原生 NPU 适配器**（`DECEMBER_NPU_ADAPTER`）：按 `test_cases/acceptance_common/README.md` 契约实现 `execute(name, spec, data, device_id)` 与 `prepare(name, spec, data, device_id)`，通过 C++/pybind11 直接调用 `libops_sparse.so` 导出的 `aclSparseScatterReduce_sum` / `aclSparseScatterReduce_mean`，绑定当前 NPU stream 并返回 `harness.Operation`（含 `phases`、`reset`、`io_bytes`、`metadata`、`close`）。

#### 3. 句柄、当前流与多 Stream 并发

复用 `ops-sparse` 公共 `AclSparseContext`（按 `(device_id, aclrtStream)` 键缓存 `aclsparseHandle_t`）：
- 每次调用从 `c10_npu::getCurrentNPUStream(device_id).stream()` 取得当前执行流，经 `aclsparseSetStream(handle, stream)` 绑定；
- 不同 NPU stream 拥有独立 `aclsparseHandle_t` 与独立 workspace，互不干扰，严格满足多 stream 并发隔离测试；
- 所有临时张量经 PyTorch NPU CachingAllocator 或 handle stream 保序回收，兼容异步提交生命周期，绝不在正常路径中插队调用 `aclrtSynchronizeStream`。

#### 4. 一阶反向（Autograd）全设备路径与融合优化设计

PyTorch 2.10 默认通过 `derivatives.yaml` / `FunctionsManual.cpp` 为 `scatter_reduce.two` 与 `scatter_reduce_.two` 自动生成反向图：
- **`sum` 反向**：`grad_src = grad_output.gather(dim, index)`；`grad_self = grad_output`（`include_self=True`，零 kernel 直传）或 `grad_output.scatter(dim, index, 0)`（`include_self=False`）；
- **`mean` 反向**：构造 `count = scatter_add(ones_or_zeros_like(self), dim, index, ones_like(src)).clamp_(1)`，`scaled_grad = grad_output / count`，`grad_src = scaled_grad.gather(dim, index)`，`grad_self = include_self ? scaled_grad : grad_output.scatter(dim, index, 0)`。

**实机风险识别与两级应对策略**：

1. **Level 1（默认复用 PyTorch Autograd + 逐算子 NPU 路由核验）**：
   - 在 950PR 上首先逐一验证 `gather`、`scatter.value`、`scatter_add_`、`div`、`clamp_`、`ones_like`/`zeros_like` 在全浮点 dtype（FP32/BF16/FP16/FP64）及非连续 strided 布局下是否全部在 NPU 执行（无 CPU 回退、无 H2D/D2H）。
2. **Level 2（专用融合 NPU 反向内核——解决性能与内存双重瓶颈）**：
   - **痛点量化**：默认 PyTorch `mean` 反向每次调用会分配 `ones_like(src)`（在 `P-003` 中高达 `33.5 MiB`、在 1088 MiB 内存专项中高达 **`256 MiB`**！），并连续发射 5~7 个小 kernel（在小形状 `perf-002` GPU 仅 `3.648 us`、`P-001` GPU 仅 `26.3365 us` 时 launch 开销极大）；同时 `float64` 或非连续 `scatter_add_` 在部分版本可能存在设备支持缺口；
   - **融合方案**：在 `ops-sparse` 提供内部融合反向内核 `scatter_reduce_bwd_kernel.cpp`，通过 `AutogradPrivateUse1`（仅拦截 `reduce ∈ {"sum", "mean"}` 且在 Ascend 950 上生效，严格保持 PyTorch 2.10 的 `version_counter`、原地 saved-tensor 检查、`needs_input_grad` 掩码、`sum + include_self=True` `grad_self` 恒等直传以及 `out=` autograd 报错契约）实现：
     - **`mean` 融合反向**：
       - 当 `axisSelf * 4 B <= 64 KB`（涵盖全部 203 条性能用例，包括 `P-001` 与 `P-003`）：**单发射 UB 私有化反向 Kernel**！每核独占切片，先在 UB 统计 `countUb[axisSelf]`（零 `ones_like(src)`、零 GM workspace！），原地计算 `scaled_g[b] = grad_output[b] / max(1, countUb[b] + include_self)`，在同一次 kernel 内同时写出 `grad_self`（若需要；`include_self=False` 且 `countUb[b] > 0` 写 `0`）并按 `index` 写出 `grad_src`（若需要）；
       - 当 `axisSelf * 4 B > 64 KB`（如 >500 MiB 内存专项）：仅分配 `self`-sized `uint32_t count_buf`（`16 MiB`），Stage 1 SIMT 原子计数（无 `ones_like(src)`，省去 `256 MiB` 峰值内存！），Stage 2 融合计算 `grad_self` 与 `grad_src`；
     - **`sum` 融合反向**：
       - `include_self == True`：若仅求 `grad_self` 直接返回 `grad_output`（零 kernel）；求 `grad_src` 时发射单次高效 SIMT `gather`（支持任意 strided 与 FP32/BF16/FP16/FP64）；
       - `include_self == False`：单发射融合 Kernel 同时产出 `grad_src`（gather）与 `grad_self`（按命中置零，未命中保留 `grad_output`），消除多次发射间隙以冲击 `3.648 us`（`0.3×` 上限 `12.16 us`）等超小形状预算。

### 资源与调度

| 维度 | 设计方案 |
| --- | --- |
| 核资源模型 | 全路径均为 AIV-only（Ascend 950PR 向量/SIMT 核，不占用 AIC Cube）；小形状按有效切片数动态收敛核数避免空核空转，大形状满核利用全部 AIV 核 |
| 核间同步 | Path 1 核间切片完全隔离，**零原子、零 `SyncAll`**；Path 2 通过同 stream 硬件保序衔接 Init / Atomic / Epilogue 三阶段，核间无软件屏障 |
| Workspace 管理 | Path 0/1 零 workspace；Path 2 复用 handle grow-only workspace（或用户 `aclsparseSetWorkspace`），稳态零 `aclrtMalloc`；workspace 严格仅随 `self.numel()` 增长，永不分配 `src`-sized 缓冲 |
| 多 Stream 并发 | `AclSparseContext` 按 `(device_id, aclrtStream)` 独立管理 handle 与 workspace；无静态全局中间缓冲，多 stream 并发安全隔离 |
| 异步提交 | 全部计算 kernel 异步提交至当前流，正常前反向调用零同步、零 H2D/D2H |

### 支持硬件

| 芯片版本 | 架构目录 | 编译目标 | 支持状态 |
| --- | --- | --- | --- |
| Ascend 950PR | `arch35`（`dav-3510`） | `--soc=ascend950` | 正式开发与功能/精度/性能/内存验收设备（L2 参考 112 MiB，验收时调用 `ACL_DEV_ATTR_L2_CACHE_SIZE` 实测记录） |
| Ascend 950DT | `arch35`（`dav-3510`） | 同 `arch35` 二进制 | 架构兼容、可正常运行 |
| Atlas A2 / A3（`arch22`） | — | 不改动 | 保持 `op-plugin` 既有 `is_lt_soc_version_950()` 行为不变 |

### 算子约束限制

| 约束项 | 限制说明与处理策略 |
| --- | --- |
| 支持归约模式 | 本任务实现 `sum`（含 Torch `"add"` 兼容）与 `mean`；同批 `amax`/`amin`/`prod` 共享公共 ABI 与分发骨架但不由本任务实现 |
| 支持数据类型 | `self`/`src`/`output` 须同 dtype 且 ∈ `{float32, bfloat16, float16, float64, uint8, int8, int16, int32, int64}`；`index` 须为 `int64` |
| 设备与布局 | `self`/`index`/`src`/`output` 须位于同一 NPU 设备；支持 0D 标量、1D~8D（更高维自动兼容）及合法非连续 strided 视图；拒绝输出内部存储重叠及非法输入输出部分重叠 |
| 反向范围 | 一阶反向仅支持 `src.shape == index.shape` 且浮点类型，入口为函数式或合法原地；`out=` 在启用梯度且输入需梯度时抛出框架异常；`index` 不求导 |
| 浮点非结合性 | Path 2 原子累加下重复索引的浮点累加顺序与 CPU 不同，不保证逐位一致，按任务书 §3.2 混合容差标准验收；开启确定性模式时走确定性路径或遵循 PyTorch 2.10 确定性契约 |
| 工作区容量 | Path 2 用户自定义 workspace 小于 `aclSparseScatterReduceGetWorkspaceSize` 查询值时返回 `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES` |

# 可维可测分析

## 精度标准与验证

### 1. 验收口径与容差标准

依据任务书 §3.2、混合容差标准及随包插件 `test_cases/acceptance_common/atk/accuracy_compare.py`：

- **CPU Golden**：独立 CPU 参考实现（`scatter.py::reference`），逐元素索引独立分组；`float32`/`bfloat16`/`float16`/`float64` 在 `float64` 域独立计算前向和反向梯度；整数类型采用独立整数参考并按冻结 PyTorch 2.10 规则（`mean` 向负无穷取整）逐元素精确一致；
- **逐元素条件**：`abs(actual - golden) <= atol + rtol * abs(golden)`；`g_low` 为最大有限绝对误差位置 Golden 按 RNE 舍入到输出 dtype 的值，`ULP` 取该 dtype 朝 `+Inf` 方向相邻可表示值间距（端点取相邻有限值间距；参考值舍入为无穷时以同号最大有限值计算 ULP）；
- **整例判定**：逐例同时校验完整输出、`shape`、`dtype`、`device`、对象身份（`out=` / 原地）、只读输入未篡改（含 strided 空洞哨兵）以及适用的 4 份反向梯度（联合 `grad_self`、`grad_src` 及独立 `grad_self_only`、`grad_src_only`），任一项失败即整例失败。

| 输出 dtype | 混合容差（`atol = rtol`） | 常规套件匹配率 | 最大有限绝对误差上限 | 特殊值套件规则 |
| --- | --- | --- | --- | --- |
| `float16` | `2^-10` | ≥ 0.99 | `<= max(1e-1, 32 * ULP(g_low))` | NaN 位置精确一致、Inf 位置与正负号精确一致、全部有限位置 100% 满足混合容差 |
| `bfloat16` | `2^-7` | ≥ 0.99 | `<= max(1e-1, 32 * ULP(g_low))` | 同上 |
| `float32` | `2^-13` | ≥ 0.99 | `<= max(1e-2, 32 * ULP(g_low))` | 同上 |
| `float64`（任务补充） | `2^-24` | ≥ 0.99 | `<= max(1e-10, 32 * ULP(g_low))` | 同上 |
| `uint8`/`int8`/`int16`/`int32`/`int64` | 精确一致 | 1.00（逐位相等） | 0 | 不适用 |

### 2. 用例套件规模与覆盖统计（对照随包固定集核实）

原生接口与 Torch 接口各验收 **200 条固定用例 + 800 条现场随机用例**（总计 **2000 条**官方 ATK 用例）：

| 维度 | `accuracy_fixed_200.json`（原生） | `torch_accuracy_fixed_200.json`（Torch） | 随机 800 条（`accuracy.yaml` / `torch_accuracy.yaml`） |
| --- | --- | --- | --- |
| ATK 版本 / 种子 | `26.11.11` / `seed=1342` | `26.11.11` / `seed=101342` | 验收现场安装最新 ATK，使用独立随机种子 |
| 类别分布 | 常规 189 / 特殊值 4 / 非法参数 7 | 常规 189 / 特殊值 4 / 非法参数 7 | 同构覆盖常规、特殊值（`nan`/`posinf`/`neginf`/`signed_zero`）、非法参数（`dim`/`index_dtype`/`src_dtype`/`index_rank`） |
| 模式与 `include_self` | `sum` 100 / `mean` 100；`True` 100 / `False` 100 | `sum` 100 / `mean` 100；`True` 100 / `False` 100 | 均匀覆盖 4 种组合 |
| dtype 覆盖 | 全 9 种（FP32/BF16 各 27，其余各 20~21） | 全 9 种（FP32/BF16 各 27，其余各 20~21） | 全 9 种 dtype |
| 维数与布局 | 0D(30) / 1D(32) / 2D(76) / 3D(32) / 4D(30)；strided 50、负 `dim` 47、空 `src` 6、`partial index` 4 | 同左；另含 60 条浮点前向+一阶反向用例（含联合与独立求导）及 `out=` 求导拒绝检查 | 全覆盖 |
| 三类代表场景 | `ACC-001`（`[1024,32]->[32,32], dim=0`）、`ACC-002`（`[513,17]->[41,17], dim=0/-2`，每列独立索引）、`ACC-003`（`[37,129]->[37,23], dim=1/-1`，行内非连续视图）均含 `sum`/`mean` × FP32/BF16 变体 | 同左（含前后向梯度验收） | 均纳入 |

### 3. 端到端模型训练与补充专项验证

- **Segment 聚合 80 步训练验证**：构造基于原生 `scatter_reduce` 的 Segment 聚合模型，在 950PR 上分别执行 FP32 与 BF16 AMP 的 80 步训练，独立比对前向输出、输入梯度（`grad_self`/`grad_src`）与参数更新，留存 loss 曲线、有限梯度和参数变化日志；
- **专项补充自验**：负索引/越界索引报错专项、确定性模式专项、多 stream 并发隔离专项、重复创建/前后向/释放资源回收专项、非法重叠输出及原地叶张量/版本计数专项。

## 性能标准与验证

### 1. 验收口径

- **用例集**：冻结 203 条性能用例于 `test_cases/official_performance.json`（含 200 条扩展用例 + `P-001/P-002/P-003`；共 203 个前向阶段 + 138 个适用反向阶段 = **341 个待评阶段**；覆盖 `sum` 101 / `mean` 102、FP32 102 / BF16 101、三类入口及连续/非连续布局）；
- **采样方法**：预热至少 10 次，正式采样至少 30 次；一次调用关联的全部设备计算 Kernel 耗时先求和再取中位数（µs）；原地调用每轮在计时外恢复相同 `self`；反向测试图构建置于反向计时外；
- **正式判据**：每例前向及适用反向分别满足 **`GPU Kernel 中位数 / NPU Kernel 中位数 >= 0.3`**（即 `NPU Kernel <= GPU Kernel / 0.3`），且全部阶段 `kernel_trace_status == "kernel"`（无 `memory_only`、`missing_activity`、`trace_error`，无 CPU 回退）；
- **参考与对比**：单列 NPU/CUDA Event 中位数与倍率、正反向合计耗时及 Host 端到端耗时作参考；额外报告本融合内核方案与等价 NPU 小算子组合在前后向 Kernel 数、耗时与临时分配上的对比数据。

### 2. 代表性性能锚点与目标预算（引自 `gpu_performance_Reduce_sum_mean.csv`，非实测数据）

| case_index / ID | 阶段 | 模式 / dtype / `inc` | 入口 / 布局 / 索引分布 | 规模（`src -> self`, `dim`） | GPU Kernel / Event（µs） | NPU Kernel 达标上限（`GPU / 0.3`，µs） | GPU 额外分配（B） | 关键优化抓手 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `90` (`perf-090`) | 前向 | `sum` / FP32 / `True` | `functional` / 连续 / `ties` | `[128,32] -> [8,32]`, `0` | 4.3520 / 47.3600 | **≤ 14.5067** | 0 | Path 1A 单发射 UB 私有化（零 ws、零原子、压低 launch 耗时） |
| `2` (`perf-002`) | 反向 | `sum` / FP32 / `True` | `functional` / 连续 / `ties` | `[128,32] -> [8,32]`, `0` | 3.6480 / 932.3200 | **≤ 12.1600** | 0 | `grad_self` 恒等直传零发射 + 单次 SIMT `gather` |
| `0` (`perf-000`) | 前向 | `sum` / FP32 / `False` | `functional` / `strided` / `uniform` | `[128,32] -> [8,32]`, `0` | 10.4960 / 47.7280 | **≤ 34.9867** | 0 | Path 1B 非连续直算（零 `contiguous()` 拷贝） |
| `0` (`perf-000`) | 反向 | `sum` / FP32 / `False` | `functional` / `strided` / `uniform` | `[128,32] -> [8,32]`, `0` | 8.8485 / 931.8080 | **≤ 29.4950** | 0 | 单发射融合 `sum` 反向（同时产出 `grad_src` 与掩码 `grad_self`） |
| `105` (`perf-105`) | 前向 | `mean` / BF16 / `False` | `functional` / 连续 / `long_tail` | `[8192,32] -> [512,32]`, `0` | 114.2735 / 160.2880 | **≤ 380.9117** | 1,081,344 | Path 1A `T_inner=4` 列块 UB 私有化，彻底免疫 50% 长尾冲突 |
| `161` (`perf-161`) | 反向 | `mean` / BF16 / `False` | `inplace` / 连续 / `long_tail` | `[8192,32] -> [512,32]`, `0` | 58.9945 / 1774.6880 | **≤ 196.6483** | 1,114,112 | 单发射 UB 融合 `mean` 反向，零 `ones_like(src)` |
| `200` (`P-001`) | 前向 | `mean` / FP32 / `False` | `functional` / `strided` / `uniform` | `[1024,32] -> [32,32]`, `0` | 23.5845 / 129.0720 | **≤ 78.6150** | 266,240 | Path 1B 32 bins 常驻 UB 单发射融合 |
| `200` (`P-001`) | 反向 | `mean` / FP32 / `False` | `functional` / `strided` / `uniform` | `[1024,32] -> [32,32]`, `0` | 26.3365 / 1550.7520 | **≤ 87.7883** | 266,240 | 单发射 UB 融合 `mean` 反向，替代 6 个零散算子 |
| `201` (`P-002`) | 前向 | `sum` / BF16 / `True` | `functional` / 连续 / `long_tail` | `[65536,64] -> [4096,64]`, `0` | 246.0045 / 292.8800 | **≤ 820.0150** | 0 | Path 1A 64 切片 `16 KB` UB 私有化（可配 K-Split 提并发） |
| `201` (`P-002`) | 反向 | `sum` / BF16 / `True` | `functional` / 连续 / `long_tail` | `[65536,64] -> [4096,64]`, `0` | 22.4325 / 990.3840 | **≤ 74.7750** | 0 | `grad_self` 零拷贝直传 + 高吞吐向量化 `gather` |
| `202` (`P-003`) | 前向 | `mean` / FP32 / `False` | `functional` / 连续 / `ties` | `[2048,4095] -> [2048,257]`, `1` | 271.6855 / 335.0080 | **≤ 905.6183** | 69,214,208 | Path 1A 2048 行满核并行 + 每行 `2 KB` UB 驻留 + 0 B 额外分配（较 GPU 省 66 MiB） |
| `202` (`P-003`) | 反向 | `mean` / FP32 / `False` | `functional` / 连续 / `ties` | `[2048,4095] -> [2048,257]`, `1` | 287.3810 / 1630.1920 | **≤ 957.9367** | 69,214,208 | 单发射行内 UB 融合 `mean` 反向，零 `ones_like(src)`，较 GPU 省 66 MiB |

## 内存标准与验证

1. **全规模额外峰值门槛**：以输入与预分配输出就绪时为基线，调用范围内实际 HBM 峰值（覆盖 PyTorch NPU 分配器、ACLNN/Runtime 与库外原生分配）减去基线所得额外峰值满足 `extra_peak <= max(16 MiB, 1.5 × 对照额外峰值)`；Path 1 零 workspace 方案使全部 203 条性能用例额外峰值接近 **0 B**。
2. **物理 I/O > 500 MiB（`524,288,000` 字节）专项验收**：
   - 随包内存专项（`scatter.py` memory suite：`src=[4194304, 16]`、`self=[262144, 16]`、`dim=0`、FP32、前向+反向）物理 I/O 总量为 **1088 MiB**；
   - **同时满足两项路线**：
     - **工作区片上路线**：如前文公式证明，本设计前向及融合反向均**不分配 `src`-sized 缓冲**，workspace 上界仅为 `32 MiB`（`16 MiB` `acc_buf` + `16 MiB` `count_buf`，纯 `sum` 甚至 `0 B`），严格满足 `workspace <= min(112 MiB, ACL_DEV_ATTR_L2_CACHE_SIZE)`；验收时附上 `aclrtGetDeviceAttr(..., ACL_DEV_ATTR_L2_CACHE_SIZE)` 原始字节数与 `msprof` L2 命中/片上访问证据；
     - **真实总峰值对比路线**：同步开启框架分配器追踪与 native 分配追踪，核验 NPU 真实总峰值 `<= 1.5 × GPU 总峰值`。
3. **资源回收检查**：在反复创建、前反向执行、释放循环后核对 HBM 占用回归基线，无内存泄漏。

## 测试工程与自验步骤

### 1. `ops-sparse` 仓内 C++ 单元测试（`test/scatter_reduce/`）

新增 GTest 目标 `scatter_reduce_test`，覆盖：
- 公共 C ABI 签名、空指针/魔数签名、`dim` 越界、非 `ACL_INT64` 索引、dtype/rank/shape 违约、重叠输出、用户小 workspace 返回 `INSUFFICIENT_RESOURCES`；
- 全 9 种 dtype、0D~4D、正负 `dim`、非连续步长、`partial index` 与双 stream 并发隔离；
- 独立 C++ 冒烟计时（核验无 Python 开销下的纯设备延迟）。

### 2. 配套官方验收工程自验命令（代码验收阶段在 Ascend 950PR 执行）

```bash
# 0. 构建 ops-sparse 算子库、C++ 单测及独立可加载 Torch 扩展 / 原生适配器
bash build.sh --ops=scatter_reduce --soc=ascend950
python3 -m pip show atk   # 记录已安装的最新正式 ATK 版本与 wheel 信息

# 1. 原生设备接口官方 ATK 精度（固定 200 + 现场随机 800）
export DECEMBER_NPU_ADAPTER=december_scatter_adapter
export DECEMBER_NPU_TRACE_DIR=./traces_native
cd test_cases
bash atk/generate_cases.sh --suite random
bash atk/run_accuracy_atk.sh --suite fixed --pair cpu_npu --device 0
bash atk/run_accuracy_atk.sh --suite random --pair cpu_npu --device 0

# 2. PyTorch 原生入口官方 ATK 功能、精度与一阶反向（固定 200 + 现场随机 800）
#    同时核验 aten::scatter_reduce.two / two_out / _.two 的 _dispatch_dump_table、
#    PrivateUse1 注册与 profiler 零 H2D/D2H 证据
export DECEMBER_NPU_TRACE_DIR=./traces_torch
bash atk/generate_cases.sh --surface torch --suite random
bash atk/run_accuracy_atk.sh --surface torch --suite fixed --pair cpu_npu --device 0
bash atk/run_accuracy_atk.sh --surface torch --suite random --pair cpu_npu --device 0

# 3. 203 条冻结性能用例采集与 GPU/NPU Kernel 对比
python3 performance/collect_npu.py --device 0 --output npu_result
python3 performance/compare_gpu_npu.py \
    --gpu gpu_baseline/gpu_performance.json \
    --npu npu_result/npu_performance.json \
    --output comparison

# 4. >500 MiB 内存专项与 L2 容量查询
python3 performance/collect_npu.py --device 0 --memory-only --output npu_memory
# 同步执行 native 分配追踪、ACL_DEV_ATTR_L2_CACHE_SIZE 查询与 80 步 Segment 模型 FP32/BF16 AMP 训练脚本
```

## 兼容性分析

| 维度 | 结论 |
| --- | --- |
| `ops-sparse` 公共 C ABI | 仅在 `include/cann_ops_sparse.h` 增量追加 `aclsparseTensorDescr_t` 及 `aclSparseScatterReduce_*` 符号，不改变既有结构体/枚举/函数签名，完全向后兼容 |
| 同批五模式协同 | `amax`/`amin`/`prod` 任务可直接复用 `aclsparseTensorDescr_t`、`aclsparseScatterReduceOp_t`、`aclSparseScatterReduceGetWorkspaceSize` 与 `op-plugin` 分发结构，互不阻塞、无交叉回归风险 |
| `op-plugin` 多芯片兼容 | `is_lt_soc_version_950()` 分支原样保留，Atlas A2/A3 既有行为零变更；仅在 Ascend 950 启用新设备路径 |
| 多版本框架演进 | 独立可加载 `PrivateUse1` 扩展与 `op-plugin` 主干修改共享同一 C++ 分发核心，目标分支合入公共注册后可直接收敛，避免双份维护 |

## 已知限制与规避

| 风险 / 限制 | 潜在影响 | 规避与应对策略 |
| --- | --- | --- |
| 超小形状（如 `perf-090` 4.35 us / `perf-002` 反向 3.65 us）发射开销 | 若 Host 封装、描述符创建或多次 kernel 发射开销偏大，可能压缩 `0.3×` 余量 | Host 按值下发 Tiling（零 H2D）、Path 1 单发射融合、反向融合核合并 `gather+mask`、`sum+include_self=True` `grad_self` 零发射直传 |
| `P-002`（64 列 × 65536 行，50% 长尾冲突）核利用与带宽平衡 | 若单核逐列扫描 65536 元素并发度不足，或跨行步长导致读效率下降 | Path 1A 默认按列块合并读；同时预留 `K-Split`（如 `splitK=4` 将 64 切片扩至 256 任务，仅增 4 MiB 临时缓冲）在 950PR 实机择优 |
| PyTorch 默认 `mean` 反向分配 `ones_like(src)` 与多小算子 | 既拖慢 `P-001/P-003` 反向，又在 1088 MiB 内存专项引入 `256 MiB` 额外 HBM 峰值 | 设计 `AutogradPrivateUse1` 融合 `mean` 反向内核，零 `ones_like(src)` 分配，使内存与延迟同步达标 |
| 非默认 stream 与异步生命周期 | 临时张量过早释放或不同 stream 共用 handle workspace 导致数据竞争 | `AclSparseContext` 按 `(device, stream)` 隔离 handle 与 workspace，严禁跨流共享同一 workspace |
| 整数小位宽（`uint8`/`int8`/`int16`）溢出细节 | 累加位宽差异可能导致极端值与 PyTorch 2.10 CPU 参考不一致 | 实机首步运行冻结 PyTorch 2.10 CPU 契约探针脚本，逐 dtype 锁定精确回绕与 `div_floor_integer` 行为 |
| 越界索引检测与零 H2D/D2H 约束冲突 | 若通过 Host 同步读回 `index.min()/max()` 检测越界，会触发 `verified_torch_call` 失败 | 采用 Kernel 内写前守卫 + 设备错误上报，保证正常有效调用全程零 H2D/D2H |

## 交付物对照（任务书 §4）

| 交付项 | 本设计对应安排 |
| --- | --- |
| 算子设计文档 | 本 PR 提交至 `cann/cann-ops-competitions`（仅 1 个新增文件 `docs/design.md`） |
| Torch 后端实现 | `op-plugin` 公共分发与注册（`ScatterReduceKernelNpuOpApi.cpp`）+ 独立可加载 `PrivateUse1` 扩展，覆盖函数式、`out=` 与原地三入口 |
| 设备计算 | `ops-sparse` 声明并真实导出 `aclSparseScatterReduce_sum`、`aclSparseScatterReduce_mean`，统一五模式 C ABI、Ascend 950PR 内核与构建文档 |
| 一阶反向 | PyTorch Autograd 接入与融合 NPU 反向内核，覆盖 `grad_self`/`grad_src` 联合与独立求导及设备路由证据 |
| 测试与 Golden | 官方 ATK 原生 & Torch 固定 200 + 现场随机 800（含 `ACC-001/002/003`、特殊值、非法参数）、独立前后向 Golden 与 80 步 Segment 模型训练 |
| 性能与内存材料 | 203 条冻结性能用例、GPU/NPU 原始 kernel trace、Event 参考、融合 vs 小算子组合对比、native 分配追踪与 `ACL_DEV_ATTR_L2_CACHE_SIZE` / workspace 证据 |
| `task_submission/` 交付包 | 代码验收阶段完整交付 `1 自验证步骤说明.md`、`2.1/2.2 精度自验证报告与日志`、`3.1/3.2 性能自验证报告与日志`、`4.1/4.2 内存自验证报告与日志` |

## AI 辅助披露

本文档撰写过程中使用了 AI 编程助手辅助梳理任务书、`cann/ops-sparse` 与 `Ascend/op-plugin` 开源仓现状、随包 `test_cases/` 验收工程源码及 Ascend 950PR（`arch35`）硬件设计，提交者已逐节核对；文中涉及的公共头文件现状、目录与 CMake 规则、固定用例统计及 GPU 基线数据均以相关仓库当前 `master` 源码及随包文件核实为准。

## 修订记录

| 版本 | 日期 | 说明 |
| --- | --- | --- |
| v1.0 | 2026-12-09 | 初稿：完成需求背景、需求分析、五模式统一 C ABI、Ascend 950PR 四路径前向与融合一阶反向详细设计、112 MiB L2 工作区证明及可维可测方案 |
| v1.1 | 2026-12-09 | 修正 Path 2 workspace 上界（`8 → 12 B/元素`）、`needAcc` 与 Stage A/C 的 `include_self` 初始化/Epilogue 约定，消除 `needCount=0` 与空组语义的内部不一致；补充 strided 精度/性能用例数量表述 |

---

*参考：PyTorch 2.10 `scatter_reduce` 文档与 `native_functions.yaml` / `derivatives.yaml` / `FunctionsManual.cpp`、`cann/ops-sparse` `include/cann_ops_sparse.h` / `sparse/scatter/arch35/` / `sparse/common/aclsparse_handle_internal.h`、`Ascend/op-plugin` `ScatterReduceKernelNpuOpApi.cpp` / `op_plugin_functions.yaml`，以及任务书 `aclSparseScatterReduce_sum_mean_950_task_doc.md` 与随包 `test_cases/` 验收工程。*
