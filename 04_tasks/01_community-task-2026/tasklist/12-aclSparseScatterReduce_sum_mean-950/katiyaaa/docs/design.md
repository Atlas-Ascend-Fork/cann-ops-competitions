# aclSparseScatterReduce_sum 与 aclSparseScatterReduce_mean 算子设计文档（Ascend 950）

团队及开发者：katiyaaa。设计日期：2026-12-09。

> **设计阶段说明**：本文档面向 CANN 社区任务《`aclSparseScatterReduce_sum` 与 `aclSparseScatterReduce_mean` 算子开发（950）》编写，用于提交至竞赛仓设计评审，不包含未经昇腾 950 实机编译和运行验证的测试通过结论。文中引用的 950PR 参考 L2 容量、GPU 标杆耗时与用例清单均源自任务书及随包冻结基线。

# 需求背景（required）

## 需求来源

本设计文档对应 2026 年 12 月 CANN 社区任务「`aclSparseScatterReduce_sum` 与 `aclSparseScatterReduce_mean` 算子开发（950）」，任务页面为 [昇腾社区任务详情](https://www.hiascend.com/activities/task-center/details/bc51d102d5464735995aab2945ff0625) ，依据随包任务书 `aclSparseScatterReduce_sum_mean_950_task_doc.md` 及验收工程 `test_cases/` 编制。

任务目标如下：

1. 在稀疏算子库 [cann/ops-sparse](https://gitcode.com/cann/ops-sparse) 中面向昇腾 950 平台（Ascend 950PR / 950DT，`arch35` / `dav-3510`）声明、导出并实现 `aclSparseScatterReduce_sum` 与 `aclSparseScatterReduce_mean` 两个设备算子符号，并与其余 `ScatterReduce` 模式（`prod`、`amax`、`amin`）统一 `ops-sparse` 公共张量描述符、错误码、handle/stream 与 workspace ABI 约定；
2. 在 PyTorch 适配仓 [Ascend/op-plugin](https://gitcode.com/Ascend/op-plugin) 中适配原生 `torch.scatter_reduce` / `Tensor.scatter_reduce` / `Tensor.scatter_reduce_` 的 Ascend 950 NPU 后端分发（覆盖 `aten::scatter_reduce.two`、`aten::scatter_reduce.two_out`、`aten::scatter_reduce_.two`），在公共框架尚未合入前随任务交付独立可加载的 `PrivateUse1` 注册模块；
3. 支持 `include_self=True/False`、合法浮点及整型数据类型、任意合法 rank 与非连续 `strided` 视图、确定性模式以及适用浮点输入的一阶反向（`grad_self`、`grad_src`），保证任务范围内前向与反向全流程在 NPU 上执行且无 CPU 计算回退；
4. 若实现中新增通用融合设备算子，按规范将通用 ACLNN 接口与 Ascend C 实现提交至 [cann/ops-nn](https://gitcode.com/cann/ops-nn) 并注明仓间依赖。

## 背景介绍

### 算子应用场景与价值

按索引分组归约（`scatter_reduce`）是图神经网络（GNN）邻居消息聚合、稀疏特征融合以及 SegmentModel 分组池化中的高频核心原语：

- **分段求和（`sum`）**：将源张量 `src` 按 `index` 映射到输出轴 `dim` 的目标分组并累加，适用于邻居消息聚合与稀疏特征求和融合；
- **分段均值（`mean`）**：在求和基础上按各目标位置命中元素个数归一化，使不同度数节点的特征尺度保持稳定；
- **端到端训练支撑**：打通原生 Torch 三类入口及一阶反向（`grad_self`、`grad_src`）的 NPU 全路径执行后，现有基于 `torch.scatter_reduce` 的模型无需改写调用方式即可直接在昇腾 950 上训练，消除主机往返、CPU 回退和中间张量冗余拷贝开销。

### 目标代码仓现状与基线分析

基于 `cann/ops-sparse`、`Ascend/op-plugin` 及 PyTorch `v2.10.0` 当前公开代码基线核查，现状与差距如下：

1. **Torch 适配现状（`Ascend/op-plugin`）**：
   - 配置文件 `op_plugin/config/op_plugin_functions.yaml` 已声明 `scatter_reduce.two`、`scatter_reduce_.two`、`scatter_reduce.two_out` 为 `op_api: all_version`；
   - 实现文件 [ScatterReduceKernelNpuOpApi.cpp](https://gitcode.com/Ascend/op-plugin/blob/master/op_plugin/ops/opapi/ScatterReduceKernelNpuOpApi.cpp) 当前仅在 `include_self && (reduce == "sum" || reduce == "add") && is_lt_soc_version_950() && self.scalar_type() == at::kFloat` 条件下调用 `aclnnScatterReduce` / `aclnnInplaceScatterReduce`；
   - **核心缺口**：在 Ascend 950 上（`!is_lt_soc_version_950()`），以及所有 `reduce == "mean"`、`include_self == False`、`bfloat16` 及其他合法 dtype 场景下，函数式、`out=` 与原地入口当前全部直接进入 `scatter_reduce_cpu_fallback` 回退到 CPU 计算。
2. **原生设备算子仓现状（`cann/ops-sparse`）**：
   - `include/cann_ops_sparse.h` 与 `sparse/common/` 已提供完善的 `aclsparseHandle_t`（`aclsparseCreate`、`aclsparseSetStream`、`aclsparseSetWorkspace`、`aclsparseGetWorkspace`、`aclsparseDestroy`）、`aclsparseStatus_t`、`aclsparseEnsureDefaultWorkspace`（默认 `4 MiB` 按需增长）以及硬件查询辅助（`GetAivCoreCount()`、`GetUbSize()`、`CeilDiv`、`CHECK_ACL`）；
   - `sparse/scatter/arch35/` 仅实现了 1D 稀疏向量到稠密向量的覆盖写接口 `aclsparseScatter`（对标 `cusparseScatter`），采用 `simt_api/asc_simt.h` 的 `__simt_vf__` 网格跨步模型，**不支持**多维 `strided` 张量、`dim` 轴归约、`sum`/`mean` 累加与计数除法、`include_self=False` 语义及一阶反向；
   - `sparse/CMakeLists.txt` 按 `SOC_ARCH_DIRS` 自动扫描 `arch35/*.cpp`（排除 `/torch_extension/`）并支持 `OP_LIST` 过滤；`torch_extension/` 与 `torch_npu/`（`ops_sparse_torch`）提供了独立的 PyTorch/torch_npu 扩展编译打包机制。
3. **PyTorch 2.10 Autograd 反向依赖核查**：
   - PyTorch `v2.10.0` 在 [derivatives.yaml](https://github.com/pytorch/pytorch/blob/v2.10.0/tools/autograd/derivatives.yaml) 中将 `scatter_reduce.two` 的反向绑定至 [FunctionsManual.cpp](https://github.com/pytorch/pytorch/blob/v2.10.0/torch/csrc/autograd/FunctionsManual.cpp) 的 `scatter_reduce_backward`，内部对 `sum`/`mean` 调用 `gather`、`scatter`、`scatter_add`、`ones_like`、`zeros_like`、`masked_fill_` 与 `div`；
   - 核查发现潜在双风险：第一，默认 `scatter_reduce_backward` 中 `mean` 的计数张量 `N` 与 `grad` 同类型，当 `dtype == bfloat16` 且单组命中数超过 `256`（如长尾用例）时 `bfloat16` 整数计数丢失精度；第二，`mean` 默认反向会串行发射 7 个以上 ACLNN 小算子，在微秒级用例上易受调度开销拖累或触发部分依赖算子的边界回退。

# 需求分析（required）

## 需求描述

在 `cann/ops-sparse` 与 `Ascend/op-plugin`（含独立可加载 `PrivateUse1` 注册包）中完成 `aclSparseScatterReduce_sum` 与 `aclSparseScatterReduce_mean` 的昇腾 950 算子开发与框架对接，满足以下核心要求：

1. **统一设备 ABI 与符号导出**：按 5 模式统一规范在 `include/cann_ops_sparse.h` 定义公共多维 `strided` 张量描述符、状态码、handle/stream 与 workspace 查询/管理约定，正式声明并导出 `aclSparseScatterReduce_sum` 与 `aclSparseScatterReduce_mean`；
2. **原生 Torch 三类入口打通**：覆盖 `aten::scatter_reduce.two`（函数式）、`aten::scatter_reduce.two_out`（`out=`）和 `aten::scatter_reduce_.two`（原地），通过 PyTorch Dispatcher `PrivateUse1` 分发到达对应设备符号，保留 `< 950` 既有路径零回归；
3. **完整前向与一阶反向语义**：覆盖 `include_self ∈ {True, False}`、全部冻结合法 dtype（含 `float32`、`bfloat16`、`float16`、`float64`、`uint8`、`int8`、`int16`、`int32`、`int64`）、`0-D` 标量、空 `index`、`index.shape <= src.shape` 部分索引、正负 `dim`、非连续 `strided` 输入输出、特殊值传播（`NaN`/`±Inf`/`-0.0`）以及确定性模式；支持合法浮点输入的一阶反向 `grad_self` 与 `grad_src` 且前后向均在 NPU 执行；
4. **精度、性能与内存达标**：在 950PR 上通过官方 ATK 原生及 Torch 双入口精度验收（Fixed-200 + Random-800 + `ACC-001~003`）、203 例冻结性能基线验收（前向及适用反向每例 `GPU Kernel / NPU Kernel >= 0.3`）、内存验收（满足 HBM 峰值倍率约束及/或 `<= min(112 MiB, L2)` 片上工作区约束）以及 SegmentModel FP32/BF16 AMP 80 步训练验收。

## 需求拆解

| 维度 | 拆解项目 | 具体设计目标与应对策略 |
| --- | --- | --- |
| 统一 ABI 设计 | 5 模式共享描述符与接口 | 在 `include/cann_ops_sparse.h` 新增不透明 ND `strided` 描述符 `aclsparseTensorDescr_t` 及 workspace 查询接口，统一 `sum/mean/prod/amax/amin` ABI 约定，`sum` 与 `mean` 分别导出独立符号 |
| 前向数学与数据类型 | 9 种 dtype + 升精度累加 | `float32`/`float16`/`bfloat16` 统一在 FP32 累加与求均值，末端单次 RNE 写回；`float64` 保持 FP64 语义；5 种整数类型在 `sum` 下保持原生补码截断语义，在 `mean` 下采用与 PyTorch 2.10 `div_(count, "floor")` 一致的向下取整除法 |
| 几何与布局泛化 | `0-D` / 空张量 / 部分索引 / `strided` | 支持 0~8 维张量、正负 `dim`、空 `index` 快速保留 `self`、部分索引 `index.shape <= src.shape` 只写索引覆盖区、任意合法非连续步长与非零偏移视图（不读写步长间隙） |
| 越界与异常契约 | Host 校验 + Device 边界防护 | Host 按 PyTorch 契约拦截非法 `dim`/rank/shape/dtype/设备/内部重叠/别名/workspace 不足；Kernel 在任何散布写前强制校验 `0 <= index[p] < self.size(dim)`，配合设备错误字与可选版本化边界缓存保证越界确定报错且不破坏异步流 |
| 高性能架构（`arch35`） | 5 路自适应核函数分派 | 按几何与维度特征分派 `0-D`/空路径、行内 UB 驻留零原子路径（`P-003`）、ND SIMT Warp 合并减原子路径（`P-001`/`P-002` 长尾优化）、确定性排序分段归约路径、大尺寸有界分块路径 |
| Torch 接入与反向 | `op-plugin` + 独立注册 + 精确反向 | `op-plugin` 通过动态加载 `libops_sparse.so` 路由 950 `sum`/`mean` 并禁止 CPU 回退；同步交付 `ops-sparse` 独立 `PrivateUse1` 注册；核验并补齐反向 `int32` 计数与融合核函数以消除 BF16 大计数误差及 7-kernel 调度瓶颈 |
| 内存与 L2 约束 | 双重达标路径设计 | 控制工作区计算公式显式有界（`P-001`~`P-003` 均 `<= 4.1 MiB`，`MEM-001` 最大 `<= 32 MiB`，超限场景分块上限 `<= 64 MiB < 112 MiB` L2）；复用输出、不持久化大临时张量，控制 HBM 额外峰值与总峰值倍率 |

# 详细设计（required）

## 算子分析

### 数学公式

设输入张量为 `self`（形状 $S_{\text{self}}$ ）、`src`（形状 $S_{\text{src}}$ ）与 `index`（`int64`，形状 $S_{\text{idx}}$ ），归约输出轴为规范化后的 $\text{dim} \in [0, \max(1, R) - 1]$（其中 $R = \text{ndims}$ ，对于 $R = 0$ 标量视作 $1$ 维长度 $1$ 且 $\text{dim} = 0$ ）。

#### 1. 前向计算规则

对于 `index` 有效域内的每个多维坐标 $p = (p_0, \dots, p_{R-1})$ （满足 $0 \le p_d < S_{\text{idx}}[d]$ ），目标输出坐标 $q = (q_0, \dots, q_{R-1})$ 定义为：

$$
q_d = \begin{cases}
\text{index}[p], & d = \text{dim} \\
p_d, & d \neq \text{dim}
\end{cases}
$$

令 $S(q) = \{ p \mid p \text{ 映射到 } q \}$ ，命中计数为 $\text{count}(q) = |S(q)|$ 。前向输出 `result[q]` 按如下规则定义：

- 当 $\text{count}(q) = 0$ （空分组及 `index` 未覆盖的切片区域）：

$$
\text{result}[q] = \text{self}[q]
$$

- 当 $\text{count}(q) > 0$ ：令 $T(q) = \sum_{p \in S(q)} \text{src}[p] + \mathbb{I}(\text{include\_self}) \cdot \text{self}[q]$ ，其中 $\mathbb{I}(\text{include\_self}) \in \{0, 1\}$ ：

$$
\text{result}[q] = \begin{cases}
T(q), & \text{reduce} = \text{"sum"} \\
\dfrac{T(q)}{\text{count}(q) + \mathbb{I}(\text{include\_self})}, & \text{reduce} = \text{"mean"} \text{（浮点输入）} \\
\left\lfloor \dfrac{T(q)}{\text{count}(q) + \mathbb{I}(\text{include\_self})} \right\rfloor, & \text{reduce} = \text{"mean"} \text{（整型输入）}
\end{cases}
$$

当 $\text{include\_self} = \text{False}$ 且 $\text{count}(q) > 0$ 时，`self[q]` 完全不参与计算（即使 `self[q]` 为 `NaN` 或 `±Inf` 也不污染 `result[q]`）；而当 $\text{count}(q) = 0$ 时，无论 `include_self` 取何值均按位保留 `self[q]` 原值。

#### 2. 一阶反向计算规则

仅对 `src.shape == index.shape` 且合法浮点输入启用一阶反向，`index` 不求导。令上游梯度为 `grad_output`（形状等于 $S_{\text{self}}$ ），对有限值输入定义有效分母 $D(q) = \text{count}(q) + \mathbb{I}(\text{include\_self})$ （当 $\text{count}(q) > 0$ 时 $D(q) \ge 1$ ）：

- **源梯度 `grad_src[p]`**：

$$
\text{grad\_src}[p] = \begin{cases}
\text{grad\_output}[q], & \text{reduce} = \text{"sum"} \\
\dfrac{\text{grad\_output}[q]}{\text{count}(q) + \mathbb{I}(\text{include\_self})}, & \text{reduce} = \text{"mean"}
\end{cases}
$$

- **初值梯度 `grad_self[q]`**：

$$
\text{grad\_self}[q] = \begin{cases}
\text{grad\_output}[q], & \text{count}(q) = 0 \text{ 或 } (\text{reduce} = \text{"sum"} \land \text{include\_self}) \\
0, & \text{count}(q) > 0 \land \neg\text{include\_self} \\
\dfrac{\text{grad\_output}[q]}{\text{count}(q) + 1}, & \text{count}(q) > 0 \land \text{include\_self} \land \text{reduce} = \text{"mean"}
\end{cases}
$$

对于非有限输入（如 `grad_output` 或特殊值场景），反向行为遵循 PyTorch 2.10 Autograd 定义的 IEEE-754 传播规则。

### 统一设备接口与 Torch 接口定义

#### 1. `ops-sparse` 公共 C ABI 设计（`include/cann_ops_sparse.h`）

为与同系列 `prod`、`amax`、`amin` 保持统一二进制与类型约定，本设计在 `include/cann_ops_sparse.h` 中引入通用多维 `strided` 张量描述符与 `ScatterReduce` 公共类型：

```cpp
// 前向声明：通用多维 strided 张量不透明描述符
struct aclsparseTensorDescr;
typedef struct aclsparseTensorDescr *aclsparseTensorDescr_t;
typedef const struct aclsparseTensorDescr *aclsparseConstTensorDescr_t;

// 统一归约模式枚举（供 workspace 查询与共享校验使用）
typedef enum aclsparseScatterReduceOp_t {
    ACL_SPARSE_SCATTER_REDUCE_SUM  = 0,
    ACL_SPARSE_SCATTER_REDUCE_MEAN = 1,
    ACL_SPARSE_SCATTER_REDUCE_PROD = 2,
    ACL_SPARSE_SCATTER_REDUCE_AMAX = 3,
    ACL_SPARSE_SCATTER_REDUCE_AMIN = 4
} aclsparseScatterReduceOp_t;

// 描述符生命周期管理
aclsparseStatus_t aclsparseCreateTensorDescr(
    aclsparseTensorDescr_t *descr,
    void *dataPtr,
    int32_t ndims,
    const int64_t *dims,
    const int64_t *strides,
    aclDataType dataType,
    int32_t deviceId);

aclsparseStatus_t aclsparseGetTensorDescr(
    aclsparseConstTensorDescr_t descr,
    void **dataPtr,
    int32_t *ndims,
    int64_t *dims,
    int64_t *strides,
    aclDataType *dataType,
    int32_t *deviceId);

aclsparseStatus_t aclsparseDestroyTensorDescr(aclsparseTensorDescr_t descr);

// 统一 workspace 大小查询接口（覆盖普通与确定性模式）
aclsparseStatus_t aclSparseScatterReduceGetWorkspaceSize(
    aclsparseHandle_t handle,
    aclsparseScatterReduceOp_t op,
    aclsparseConstTensorDescr_t self,
    int64_t dim,
    aclsparseConstTensorDescr_t index,
    aclsparseConstTensorDescr_t src,
    bool include_self,
    aclsparseConstTensorDescr_t output,
    size_t *workspaceSize);

// 本任务正式声明与导出的两个设备执行入口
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

- **Workspace 所有权与生命周期约定**：
  - `aclSparseScatterReduce_sum` / `aclSparseScatterReduce_mean` 采用任务书第 2.3 节规定的 7 参数逻辑顺序；
  - 调用方可通过 `aclSparseScatterReduceGetWorkspaceSize` 查询所需字节数，并通过仓内既有公共接口 `aclsparseSetWorkspace(handle, workspace, workspaceSize)` 绑定外部设备工作区（PyTorch 适配层借此将临时缓冲纳入 `c10_npu::NPUCachingAllocator` 与当前 stream 生命周期，避免永久扩充 `handle->default_workspace` 导致常驻 HBM 升高）；
  - 当调用方未显式绑定用户工作区时，由库内既有 `aclsparseEnsureDefaultWorkspace(handle, requiredBytes)` 自动分配或扩容默认工作区；当用户绑定了容量不足的工作区时，严格返回 `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`。
- **一阶反向内部/配套接口（按需导出至 `ops-sparse`）**：为消除 PyTorch 默认 `FunctionsManual.cpp` 在 BF16 大计数下的精度失真及多算子调度开销，在 `ops-sparse` 规划配套反向设备接口 `aclSparseScatterReduce_sum_backward` 与 `aclSparseScatterReduce_mean_backward`（接收 `handle`、`grad_output`、`dim`、`index`、`src_shape`、`include_self`、`need_grad_self`、`need_grad_src`、`grad_self`、`grad_src`）。

#### 2. PyTorch 与 ATen 接口定义

Torch 入口严格遵循 PyTorch 2.10 ATen 声明，不重复定义已有 schema：

```text
aten::scatter_reduce.two(
    Tensor self, int dim, Tensor index, Tensor src, str reduce,
    *, bool include_self=True) -> Tensor

aten::scatter_reduce_.two(
    Tensor(a!) self, int dim, Tensor index, Tensor src, str reduce,
    *, bool include_self=True) -> Tensor(a!)

aten::scatter_reduce.two_out(
    Tensor self, int dim, Tensor index, Tensor src, str reduce,
    *, bool include_self=True, Tensor(a!) out) -> Tensor(a!)
```

#### 3. 全量参数与契约表

| 参数名 | 输入 / 输出 / 属性 | 类型 | 支持 dtype | 数据排布与维度约束 | 值域与异常行为 |
| --- | --- | --- | --- | --- | --- |
| `handle` | 设备侧输入 | `aclsparseHandle_t` | 不涉及 | Host 不透明句柄，绑定设备与 `aclrtStream` | 为空返回 `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`；非法签名返回 `INVALID_VALUE` |
| `self` / `input` | 输入（原地入口为输入输出） | Tensor / `aclsparseConstTensorDescr_t` | `float32`、`bfloat16`、`float16`、`float64`、`uint8`、`int8`、`int16`、`int32`、`int64` | `strided` ND（0~8 维），支持非连续视图，位于目标 NPU | 非法 dtype、跨设备或非法布局按契约报错 |
| `dim` | 属性 | `int64_t` | `int64` 标量 | 标量 | 非标量取值 `[-R, R-1]`；0 维标量允许 `0` 或 `-1`；越界抛 `IndexError` / `INVALID_VALUE` |
| `index` | 输入 | Tensor / `aclsparseConstTensorDescr_t` | `int64`（Torch 空索引沿用 PyTorch 检查规则） | `strided` ND，与 `self` 同维数，逐轴 `<= src`，非归约轴 `<= self` | 值域 `[0, self.size(dim))`；非法 dtype/rank/shape 或负/越界索引报错 |
| `src` | 输入 | Tensor / `aclsparseConstTensorDescr_t` | 与 `self` 相同 | `strided` ND，与 `self` 同维数 | dtype、设备或 shape 不匹配时报错 |
| `reduce` | Torch 属性 | `str` | 字符串 | 标量 | `"sum"`（含 `"add"` 兼容别名按 PyTorch 2.10 契约）、`"mean"`，其余合法模式交由统一路由器分派，非法串报错 |
| `include_self` | 属性 | `bool` | `bool` | 标量 | `True` / `False` |
| `output` / `out` | 独立输出或调用方提供输出 | Tensor / `aclsparseTensorDescr_t` | 与 `self` 相同 | `strided` ND，形状等于 `self.shape`（`out=` 支持非连续合法视图） | 不允许内部内存重叠、不允许与 `index`/`src` 重叠或与非同一 `self` 部分重叠；`out=` 启用 autograd 且输入需梯度时按框架契约报错 |
| `grad_output` | 反向输入 | Tensor | 与 `self` 相同浮点 dtype | `strided` ND，形状等于 `self.shape` | 非法元数据按 Autograd 契约报错 |
| `grad_self`、`grad_src` | 反向输出 | Tensor | 与 `self`/`src` 相同浮点 dtype | `strided` ND，形状分别等于 `self.shape`、`src.shape` | 按一阶反向公式精确计算（仅 `src.shape == index.shape`） |

### 支持数据类型、形状与布局

1. **全量支持 9 种数据类型**：
   - **浮点类型（4 种）**：`float32`、`bfloat16`（FP32 累加 + 末端单次 RNE）、`float16`（FP32 累加 + 末端单次 RNE）、`float64`（FP64 累加与除法）；其中四类均支持合法前向及适用一阶反向；
   - **整型类型（5 种）**：`uint8`、`int8`、`int16`、`int32`、`int64`；`sum` 保留原生整型累加溢出行为，`mean` 采用向 $-\infty$ 取整的 floor 除法（等价 PyTorch 2.10 `out.div_(count, "floor")`）。
2. **形状、维数与非连续布局覆盖**：
   - 支持 `0-D` 标量（`src=[]`, `self=[]`, `index=[]`）、空张量（`index.numel() == 0` 且 `self.numel() > 0` 或同空）、1D~4D 及一般高维 ND 张量；
   - 支持 `index.shape < src.shape` 的合法子区域索引（如 `src=[5, 37], index=[5, 36], self=[5, 13]`），未纳入 `index.shape` 的 `src` 元素不读取、不参与累加；
   - 支持任意非连续 `strided` 视图（如随包套件使用的步长切片 `storage[..., ::2]`），严格按真实物理偏移读取与写出，绝不覆盖填充区哨兵元素。

### 访存特征与性能/内存瓶颈分析

结合任务书第 3.3、3.4 节与随包冻结性能文件 `test_cases/official_performance.json`、`test_cases/performance/gpu_performance_Reduce_sum_mean.csv` 分析关键瓶颈：

| 代表用例 | 规模与属性 | GPU Kernel / Event（µs） | 核心性能与内存瓶颈分析 |
| --- | --- | --- | --- |
| `P-001` | `mean`, FP32, `src/index=[1024,32]`, `self=[32,32]`, `dim=0`, `include_self=False`, `strided` | 前向：`23.5845` / `129.0720`；反向：`26.3365` / `1550.7520` | 规模小（32K 元素）、GPU 前反向均仅 ~25 µs（0.3x 门槛要求 NPU Kernel `<= 78.6 µs`）。瓶颈为 **多次 Kernel 下发与描述符创建开销**；必须使用单次 Launch 融合内核及无 D2H 同步路径，并核查 `strided` 视图不触发额外连续化拷贝 |
| `P-002` | `sum`, BF16, `src/index=[65536,64]`, `self=[4096,64]`, `dim=0`, `include_self=True`, `long_tail` | 前向：`246.0045` / `292.8800`；反向：`22.4325` / `990.3840` | `long_tail` 分布使大量样本集中映射至第 0 行（高达数万次碰撞），若直接执行全局 `atomicAdd` 将产生严重锁争用；且 BF16 需要 FP32 累加缓冲（1 MiB）。反向为纯 `gather`（0.3x 门槛 `<= 74.8 µs`），必须保证 `grad_src` 单核群高速 `gather` 无冗余 launch |
| `P-003` | `mean`, FP32, `src/index=[2048,4095]`, `self=[2048,257]`, `dim=1`, `include_self=False` | 前向：`271.6855` / `335.0080`；反向：`287.3810` / `1630.1920` | 大规模行内归约且 `257`/`4095` 为非幂次长度。`dim=1` 各行完全独立且单行输出仅 `257` 个元素（`257 × 8 B ≈ 2 KiB`），适合 **每行私有 UB 累加 + 计数**，可彻底消除全局原子竞争与 GM 工作区读写 |
| `MEM-001` | `sum`, FP32, `src/index=[4194304,16]`, `self=[262144,16]`, `dim=0`, `include_self=False`, `strided` | 物理总 I/O：`1,140,850,688 B`（`1,088.00 MiB > 500 MiB`） | 输入输出总存储超 1 GiB，需严控临时空间：不可为 `src` 全量排序分配数倍 `src` 的巨型临时数组，工作区必须严格控制在 `<= min(112 MiB, 设备查询 L2)` 内且满足 `<= 1.5x` 对照 HBM 峰值 |

## 算子实现

### 总体架构与流程图

```mermaid
flowchart TD
    A["Torch 入口 (torch.scatter_reduce / Tensor.scatter_reduce / scatter_reduce_)"] --> B["op-plugin 或独立 PrivateUse1 注册层"]
    B --> B1{"reduce 模式与 SoC?"}
    B1 -- "< 950 历史路径" --> B2["保留既有 aclnnScatterReduce / 回退契约"]
    B1 -- "950: sum / mean" --> C["校验属性与别名 -> 绑定当前 NPU Stream & Caching Workspace"]
    C --> D["调用 ops-sparse: aclSparseScatterReduce_sum / _mean"]
    D --> E["Host 参数校验、几何压缩与 5 路 Tiling 分派"]
    E --> E0["Mode 0: 空 index / 0-D 标量快路径"]
    E --> E1["Mode 1: 行内 UB 驻留零原子路径 (如 P-003)"]
    E --> E2["Mode 2: ND SIMT Warp 合并 + 单次 Launch SyncAll 路径 (如 P-001/P-002)"]
    E --> E3["Mode 3: 确定性坐标排序分段归约路径"]
    E --> E4["Mode 4: 超 L2 有界分块路径"]
    A -. "训练一阶反向" .-> F["Autograd / 融合设备反向 (int32 计数 + FP32 除法 + 掩码)"]
```

### Host 侧设计

#### 1. 确定性参数校验顺序

Host 侧在 `sparse/scatter_reduce/arch35/scatter_reduce_host.cpp` 中完成以下顺序校验，确保所有非法请求在发射 Kernel 前明确拦截：

1. **句柄与描述符基础校验**：检查 `handle` 非空及内部魔数 `kAclSparseHandleSignature`，确认绑定了有效的 `aclrtStream`；检查 `self`、`index`、`src`、`output` 描述符非空且签名有效，参数指针 `dataPtr`（在对应张量 `numel > 0` 时）非空；
2. **设备一致性校验**：确认 `self`、`index`、`src`、`output` 处于同一 NPU 设备，且与当前上下文设备一致；
3. **维度与 `dim` 校验**：
   - 计算等效规范化维数 $R_{\text{eff}} = \max(1, \text{ndims})$ ；校验 `dim` 落在 $[-R_{\text{eff}}, R_{\text{eff}} - 1]$ ，越界返回 `ACL_SPARSE_STATUS_INVALID_VALUE`（Torch 层映射为 `IndexError`）；
   - 令 `wrapped_dim = (dim < 0) ? (dim + R_eff) : dim`。
4. **数据类型校验**：
   - 校验 `self.dataType` 属于支持集合的 9 种类型之一；
   - 校验 `src.dataType == self.dataType` 与 `output.dataType == self.dataType`；
   - 当 `index.numel() > 0` 时校验 `index.dataType == ACL_INT64`（若 Torch 层传入 `int32` 合法索引可按 PyTorch 契约在适配层显式扩展或支持）；当 `index.numel() == 0` 时，遵循 PyTorch `scatter_gather_dtype_check` 规则跳过对空 `index` 的类型拦截，仅保留 `self`/`src`/`output` 类型与形状检查。
5. **形状与别名重叠校验**：
   - 校验 `output.dims == self.dims`；
   - 若 `index.numel() > 0`：校验 `self.ndims == index.ndims == src.ndims`，且对所有轴 $d$ 满足 `index.dims[d] <= src.dims[d]`，对所有轴 $d \neq \text{wrapped\_dim}$ 满足 `index.dims[d] <= self.dims[d]`；
   - 校验 `output` 内部无重叠（步长非退化自重叠，即所有非 1 维度的跨度在排序后不重叠）；校验 `output` 物理地址区间与 `index`、`src` 无交叠；当 `output.dataPtr != self.dataPtr` 时校验 `output` 与 `self` 无部分重叠（或完全同址原地调用 `self == output` 须保证步长一致）。
6. **Workspace 容量校验**：
   - 根据下文 `Workspace 计算公式` 推导所需最小 `requiredBytes`（含 `128 B` 对齐的设备越界错误状态区 `errFlag`）；
   - 检查绑定在 `handle` 上的活跃工作区容量 `aclsparseGetEffectiveWorkspaceSize(handle)`（或按需扩容默认工作区）；若用户显式设置了工作区且容量不足，立即返回 `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`。

#### 2. 几何压缩与 5 路自适应分派策略

为支持任意 ND 张量（$0 \le R \le 8$ ）并避免标量展开导致的高维地址除法开销，Host 侧在 `ScatterReduceTilingData` 中执行以下几何规整：

- **轴剥离与连续内维合并**：
  - 将 `index.dims` 中长度为 `1` 且不等于 `wrapped_dim` 的退化轴折叠；
  - 将满足紧邻且步长乘积相等（即连续）的非归约相邻维度合并，提取是否存在**连续末尾维 `innerContigSize`**（例如 `[N, D]` 且 `dim=0` 时 `innerContigSize = D`），供 Kernel 在 SIMT 线程内执行向量化读取或按列组映射减少索引读取次数；
  - 保留通用 64 位 `dims[]` 与 `strides[]` 数组以精确覆盖任意非连续 `strided` 布局。
- **5 路核心路径选择（`ScatterReduceMode`）**：

| 模式编号 | 路径名称 | 触发条件 | 分核与并发策略 | 典型适用场景 |
| --- | --- | --- | --- | --- |
| `0` | `EMPTY_OR_SCALAR` | `index.numel() == 0` 或 `ndims == 0` | 单 Block；空索引当 `self == output` 直接返回成功，否则启动 `strided` 复制；标量单线程完成 bounds 检查与归约 | 30 条 0-D 标量用例、6 条空张量用例 |
| `1` | `UB_SLICE_LOCAL` | `ndims >= 1`，非确定性或行内确定性，且单归约轴输出切片 `K_out = self.dims[dim]` 满足 UB 预算（`K_out * 8 B <= 64 KiB` 且各输出切片内部互不冲突），同时 `M_outer >= aivCores / 2` 或 `dim == ndims - 1` | 沿非归约轴 `M_outer` 均分给 `min(aivCores, M_outer)` 个 AIV 核；每核内部并行处理切片，归约与计数全程驻留片上 UB | `P-003`（`[2048,4095]->[2048,257]`, `dim=1`）、`ACC-003`、`dim=-1` 行内归约 |
| `2` | `ND_SIMT_WARP_COALESCE` | 常规普通模式且不满足模式 `0`/`1`（例如 `dim=0`、大 `K_out`、通用 ND 非连续），且所需工作区 `<= L2_CAP`（如 `64 MiB`） | 查询 `GetAivCoreCount()`（昇腾 950 为 56 AIV），按 `numBlocks = min(aivCores, CeilDiv(N_idx, 512))` 发射单次融合内核（Init → `SyncAll` → Warp 合并散布 → `SyncAll` → Finalize 写回） | `P-001`、`P-002`、`ACC-001`、`ACC-002`、`MEM-001` |
| `3` | `DETERMINISTIC_SEGMENTED` | 开启确定性模式（`deterministic=True`）且不走模式 `0`/`1` 的多核写入路径 | 按 `(out_coord, src_coord)` 进行设备侧基数排序或按输出切片区间分段，在固定升序 `src_coord` 下串行/树形归约写回 | 确定性验收契约 |
| `4` | `BOUNDED_WORKSPACE_CHUNKED` | `N_out` 极大导致全量 `accum + count` 超过 `L2_CAP`（`64 MiB`） | 将输出索引空间沿 `dim` 切分为若干 `chunk_q`，使每块临时空间严格 `<= 64 MiB`，逐块复用同一片工作区完成计数、归约与写出 | 超大规模扩展张量（保证永不突破 112 MiB L2 上界） |

#### 3. Workspace 精确计算公式与典型规模预算

设输出总元素数为 $N_{\text{out}} = \prod_d S_{\text{self}}[d]$ ，状态区固定对齐尺寸 $B_{\text{err}} = 128\text{ B}$ ：

- **模式 0 / 模式 1（`EMPTY_OR_SCALAR` / `UB_SLICE_LOCAL`）**：

$$
\text{Workspace}_{\text{mode0/1}} = B_{\text{err}} = 128\text{ B}
$$

- **模式 2（`ND_SIMT_WARP_COALESCE`）**：
  - 累加缓冲区 `accumBytes`：当 `reduce == "sum"` 且 `dtype == float32` 且 `output` 为连续布局且非 `include_self=False` 覆盖冲突时可直接复用输出区；其余情形（如 `bfloat16`/`float16`/`float64`、`mean` 或 `strided` 视图写隔离）分配 `N_out * accumElemSize`（FP32/整型 `sum` 为 `4 B`，`float64`/`int64` `mean` 为 `8 B`）；
  - 计数/命中缓冲区 `countBytes`：当 `reduce == "mean"` 时分配 `N_out * 4 B`（`uint32_t` 精确计数）；当 `reduce == "sum"` 时为精确区分 `count(q) == 0`（按位保留 `self[q]` 含 `-0.0`/`NaN`）与 `count(q) > 0`（尤其 `include_self=False` 排除初值或低比特升精度写回），分配紧致 1-bit 原子命中掩码 `CeilDiv(N_out, 32) * 4 B`；
  - 对齐后总计：

$$
\text{Workspace}_{\text{mode2}} = \min\!\Big(W_{\text{cap}},\; \text{AlignUp}_{128}(\text{accumBytes}) + \text{AlignUp}_{128}(\text{countBytes}) + B_{\text{err}}\Big)
$$

其中 $W_{\text{cap}} = 64\text{ MiB} = 67,108,864\text{ B} < 112\text{ MiB}$（`117,440,512 B`）。下表给出任务典型规模的显式工作区需求：

| 典型用例 | 形状与属性 | 选定模式 | 显式 Workspace 需求 | 占 950PR `112 MiB` L2 比例 |
| --- | --- | --- | --- | --- |
| `P-001` | `mean`, FP32, `self=[32,32]`, `strided` | Mode 2 | `4,096 + 4,096 + 128 = 8,320 B`（`8.13 KiB`） | `0.007%` |
| `P-002` | `sum`, BF16, `self=[4096,64]`, `include_self=True` | Mode 2 | `1,048,576 + 32,768 + 128 = 1,081,472 B`（`1.03 MiB`） | `0.92%` |
| `P-003` | `mean`, FP32, `self=[2048,257]`, `dim=1` | Mode 1（UB 驻留） | `128 B`（若回退 Mode 2 则 `4.02 MiB`） | `0.0001%` |
| `MEM-001` | `sum`, FP32, `self=[262144,16]`, `include_self=False`, `strided` | Mode 2 | `16,777,216 (accum) + 524,288 (1-bit hit mask) + 128 = 17,301,632 B`（`16.50 MiB`） | `14.73%` |
| 任意超大规模 | `N_out > 8M` 触发分块上限 | Mode 4 | 严格封顶 `<= 64.00 MiB` | `<= 57.14%` |

#### 4. 异步流与错误检查约定

Host 侧通过 `handle` 绑定的 `aclrtStream` 异步提交所有核函数，遵守仓内 `clear-then-launch-then-peek` 模式（发射前 `aclrtGetLastError`，发射后 `aclrtPeekAtLastError`），**不在热路径调用 `aclrtSynchronizeStream`**，保证 Torch 异步执行队列与非默认流并发测试正确运行。

### Kernel 侧设计（Ascend 950 `arch35` / DAV-3510）

核函数目录位于 `sparse/scatter_reduce/arch35/`，声明任务类型 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`，不占用 Cube 资源，采用以下精细实现策略：

#### 1. 64 位非连续 `strided` 地址计算与安全写边界

对任意多维逻辑线性索引 $0 \le i < N$ ，Kernel 在 `uint64_t` / `int64_t` 寄存器中执行坐标逆展开与 `strides` 点积：

```cpp
// 将 index 线性位置转换为真实字节偏移，支持零步长广播读与非连续切片写
__aicore__ inline int64_t ComputeStridedOffset(
    uint64_t linearIdx,
    int32_t ndims,
    const int64_t *dims,
    const int64_t *strides)
{
    int64_t offset = 0;
    uint64_t rem = linearIdx;
    for (int32_t d = ndims - 1; d >= 0; --d) {
        const uint64_t dimSize = static_cast<uint64_t>(dims[d]);
        const uint64_t coord = rem % dimSize;
        rem /= dimSize;
        offset += static_cast<int64_t>(coord) * strides[d];
    }
    return offset;
}
```

- **绝对写安全**：非连续 `output`（如 `storage[..., ::2]`）严格逐元素定位并写入有效位置，**严禁**使用宽指令覆盖未分配或填充间隙元素（避免污染外部张量或测试哨兵值 `19`）；
- **常见 2D 快速路径特化**：当 `ndims == 2` 时直接用单次 `div/mod` 计算 `(row, col)`；当末尾维 `strides[1] == 1` 时内层循环退化为纯线性偏移 `base + col`。

#### 2. 越界索引防护（Fail-Safe Guard + 错误状态字）

针对负索引或 `index[p] >= self.dims[dim]` 非法输入：

- Kernel 在任何全局内存写入或 `atomicAdd` 执行**之前**，必须执行 `if (idxVal < 0 || idxVal >= selfDimSize)` 检查；
- 一旦命中越界索引，该线程立即跳过所有目标写入（保护设备内存绝不踩踏），并通过 `asc_atomic_cas` 无锁记录首个越界标志与错误下标到 `errFlag`；
- 后续 Finalize 阶段若检测到 `errFlag != 0` 可跳过无效写回或由 Host 在调试/校验同步点读取 `errFlag` 返回 `ACL_SPARSE_STATUS_INVALID_VALUE`（Torch 层同步由版本化 `ValidatedIndexBoundsCache` 或错误校验路径抛出 `IndexError` / `RuntimeError`）。

#### 3. Mode 1：`UB_SLICE_LOCAL` 行内/低维 UB 驻留核函数（`P-003` / `ACC-003` 专项）

当 `dim` 轴单切片长度 $K_{\text{out}}$ 与 `dtype` 满足 UB 预算时（如 `P-003` 中 $K_{\text{out}} = 257$ ，占 `2 KiB`）：

1. 按非归约切片 $b \in [0, M_{\text{outer}})$ 在各 AIV 核间静态均分任务；
2. 每个切片在片上 UB 分配私有零冲突累加数组 `ubAccum[K_out]` 与计数数组 `ubCount[K_out]`（32B 对齐），初始化为 `0`；
3. 沿当前切片归约轴 $k \in [0, K_{\text{in}})$ 批量载入 `index` 与 `src`（若连续则使用 `DataCopyPad` 配合双缓冲流水，若非连续则按 `stride_dim` 载入）；
4. 检查 `0 <= q < K_out` 后在 UB 内累加 `ubAccum[q] += ToCalcType(src[k])`（`bfloat16`/`float16` 升 FP32）并 `ubCount[q] += 1`；若单切片并行度足够（如 `K_in = 4095`），可将切片内部 512 线程划分为若干子组先在寄存器/私有分片累加再在 UB 内合并，既保持完全确定性又充分释放 AIV 矢量与 SIMT 并发吞吐；
5. 读取 `self[b, 0..K_out)`，对 `ubCount[q] == 0` 位置直接保留 `self[b, q]` 原值；对 `ubCount[q] > 0` 位置按 `include_self` 与 `sum`/`mean`（含整型 floor 除法）计算结果，通过单一 `CAST_RINT` 舍入回目标 dtype 并写入 `output[b, 0..K_out)`。

#### 4. Mode 2：`ND_SIMT_WARP_COALESCE` 单次 Launch 融合内核（`P-001` / `P-002` 长尾优化）

针对 `dim = 0` 或任意全局碰撞归约场景，在 `numBlocks <= aivCores` 下将初始化、Warp 合并散布与规约写回合并在**同一次 Kernel Launch** 中（使用 `AscendC::SyncAll()` 分隔阶段，避免多次 Launch 延迟拖累 `P-001`）：

1. **Phase 1 — 状态初始化**：
   - 将 `accumBuf[0..N_out)`（或 FP32 直写 `output`）、`countBuf` / `hitMask` 与 `errFlag` 并行清零；
2. **`AscendC::SyncAll()`**；
3. **Phase 2 — Warp 级重复索引合并 + 硬件原子累加**：
   - 使用 `__simt_vf__` 512 线程/Block，以网格跨步读取有效 `index[p]` 与 `src[p]`；
   - **长尾热点（`long_tail`）消解策略**：针对同一 Warp（32 线程）内处理的连续元素（特别是 `dim = 0` 下多行命中同一 `q_dim` 如 `index[::2] = 0`），通过 `asc_ballot` / `asc_shfl` 检测当前 Warp 内与当前 lane 具有相同目标输出地址 `q` 的同伴线程掩码 `peerMask`：
     - 仅在 `peerMask` 内按 butterfly/tree reduction 将同地址的 `val` 与 `cnt = 1` 规约到领头 lane（`__ffs(peerMask) - 1`）；
     - 仅由领头 lane 执行一次 `asc_atomic_add(&accumBuf[q], sumVal)` 与 `asc_atomic_add(&countBuf[q], sumCnt)`（若 `include_self=False` + `sum` 则原子置位 `hitMask` 对应 bit）；
     - 在 50% 以上索引碰撞的 `long_tail` 负载中，全局原子请求量直接削减至 `1/16 ~ 1/32`！
   - **特殊值与 `float64` 处理**：
     - 对 `float32`/`float16`/`bfloat16`，`accumBuf` 统一采用 FP32 `asc_atomic_add`；对整型 `sum` 采用 `uint32_t` / `uint64_t` 原生补码原子加（规避有符号溢出 UB）；
     - 对 `float64` 与高并发整型 `int64` `mean`，使用基于 64 位 `asc_atomic_cas` 的无锁循环原子累加，保证无 32 位截断并精确传递 `NaN`/`±Inf`；
4. **`AscendC::SyncAll()`**；
5. **Phase 3 — 终态合成与 IEEE RNE 写回**：
   - 并行遍历 `q ∈ [0, N_out)`：
     - 若 `count == 0`（或 `hitMask` 未置位）：若 `output != self`，将 `self[q]` 按位拷贝至 `output[q]`；若为原地操作则保持原位不动（零写穿）；
     - 若 `count > 0`：计算 `total = accum[q] + (include_self ? promote(self[q]) : 0)`；若为 `mean`，浮点使用高精度除法 `total / (count + include_self)`，有符号整型使用向 $-\infty$ 取整的 floor 除法（`q = num / den; if ((num ^ den) < 0 && num % den != 0) q -= 1;`）；
     - 将结果通过 IEEE RNE（`bfloat16`/`float16` 使用 `CAST_RINT`）精确转换并写入 `output` 真实偏移位置。

#### 5. Mode 3：确定性模式实现（`DETERMINISTIC_SEGMENTED`）

当用户通过 `torch.use_deterministic_algorithms(True)` 开启确定性执行时：

- 对于 `Mode 0` 和 `Mode 1`（`dim = R - 1` 等切片内串行/固定树形合并路径），各核心互不交叉且切片内按固定索引序扫描，**天然满足逐位确定性**；
- 对于跨核竞争路径（如 `dim = 0`），Host 侧分派至基于设备基数排序的分段归约：先在工作区生成 `(out_q, p)` 键值对（并同步完成越界检查），按 `out_q` 稳定排序（保留 `p` 升序），随后各核按固定顺序对每个 `out_q` 分段执行前缀规约。保证任意并发度下多次运行结果逐位完全一致，不产生随机原子加序漂移。

### Torch 后端接入与一阶反向设计

#### 1. `op-plugin` 与独立注册双通道交付

1. **`Ascend/op-plugin` 适配改造（`op_plugin/ops/opapi/ScatterReduceKernelNpuOpApi.cpp`）**：
   - 保持 `< 950` 版本芯片原有 `aclnnScatterReduce` 与兼容行为完全不变；
   - 在 `!op_plugin::utils::is_lt_soc_version_950()`（即 Ascend 950）分支下：
     - 根据 `reduce`（`"sum"`/`"add"`/`"mean"`）解析归约模式，校验全部 ATen 前置约束（`scatter_gather_dtype_check`、`scatter_shape_check`、`assert_no_internal_overlap`、`assert_no_overlap`、`maybe_wrap_dim`）；
     - 构造 `aclsparseTensorDescr_t` 封装 `self`、`index`、`src`、`output` 的真实 `data_ptr`、`sizes()`、`strides()`（非连续视图直接透传，不强制克隆！）；
     - 通过 `dlopen("libops_sparse.so", RTLD_LAZY)` + `dlsym`（参照 `op_plugin/utils/op_api_common.h` 的 `GET_OP_API_FUNC_FROM_FEATURE_LIB` 机制，配合 `std::call_once` 线程安全加载）解析并调用 `aclSparseScatterReduce_sum` / `aclSparseScatterReduce_mean` 与 `aclSparseScatterReduceGetWorkspaceSize`；
     - 通过 `at_npu::native::OpPreparation::unsafe_empty_workspace(workspaceSize, stream)` 在 PyTorch 缓存分配器上申请当次临时空间并绑定 `aclsparseSetWorkspace`，在当前 `c10_npu::getCurrentNPUStream().stream(false)` 异步下发；
     - **严禁 CPU 回退**：对于 `sum` / `mean` 在 950 上任何缺失符号或异常均明确抛出 `TORCH_CHECK` 报错，绝不静默调用 `scatter_reduce_cpu_fallback`。
   - **关于 `out=` 调整与原地别名语义**：
     - `scatter_reduce.two`：按 `self.sizes()` 与 `self.options()` 创建输出 `result`（保持标准布局），返回新对象；
     - `scatter_reduce.two_out`：校验 `out` 合法性及与 `index`/`src` 无重叠；若 `out` 形状与 `self` 不符且符合 PyTorch `structured` resize 语义则调用 `resize_`，并直接返回调用方提供的 `out` 对象（保证 `result is out`）；若 `out` 与 `self` 同一存储别名（`out.is_same(self)`），合法支持；若为部分重叠则拒绝报错；
     - `scatter_reduce_.two`：原位更新 `self` 并返回 `self` 引用（保证 `result is self`），严格交由 PyTorch Dispatcher 触发版次计数递增、叶张量求导限制报错及视图写回语义。
2. **独立可加载 `PrivateUse1` 注册包（`ops-sparse/sparse/scatter_reduce/torch_extension/`）**：
   - 在 `op-plugin` 尚未合入公共镜像前，随本任务交付 `ops-sparse` 独立扩展包，使用 `TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)` 注册 `scatter_reduce.two`、`scatter_reduce.two_out`、`scatter_reduce_.two`（复用既有 ATen schema，禁止重复定义 schema）；
   - 对于同批其余 `reduce`（`prod`/`amax`/`amin`），在调度入口保留已有或透传槽位，确保后续合入时零冲突复用。

#### 2. 一阶反向（`grad_self`、`grad_src`）设备实现与风险闭环

PyTorch 2.10 默认通过 `derivatives.yaml` 调用 `FunctionsManual.cpp` 的 `scatter_reduce_backward`。为满足任务书「前反向全在 NPU 执行、无 CPU 回退、精确校验 `grad_self` / `grad_src`、达到 0.3x 反向性能与 BF16 升精度要求」，采取以下双保险方案：

1. **前置依赖核查与补齐**：实机检查当前 `torch_npu` / `op-plugin` 在 950 上 `gather`、`scatter_add`、`scatter.value`、`masked_fill_`、`div` 对 `float32`、`bfloat16`、`float16`、`float64`、`strided` 视图、`0-D` 标量与空张量的 NPU 执行路径及 profiler 事件，补齐任何触发 CPU 回退的分支；
2. **解决 BF16 大计数误差与多核调度瓶颈（专有融合反向核）**：
   - **问题根因**：默认 `FunctionsManual.cpp` 中 `N = ones_like(grad).scatter_add(...)` 使用与 `grad` 相同的 `bfloat16` 存储计数。当某分组命中次数 $> 256$ （例如 `P-002` 或长尾分布）时，`bfloat16` 无法精确表示奇数计数值，且默认 `mean` 反向需串行发射 7 个以上 ACLNN Kernel；
   - **设计方案**：在 `ops-sparse` 提供专用反向设备实现 `aclSparseScatterReduce_sum_backward` 与 `aclSparseScatterReduce_mean_backward`（通过 `AutogradPrivateUse1` `torch::autograd::Function` 在开启梯度且为 `sum`/`mean` 时接入，未开启梯度或 `out=` 时零开销直通 `PrivateUse1` 并保留 `out=` 开启梯度的原生 `RuntimeError` 检查以及原地叶张量/版本号检查）：
     - **`sum` 反向**：`grad_src` 直接通过单次 NPU `strided` `gather` 核函数完成（无须将非连续 `grad_output` 预拷贝）；`grad_self` 当 `include_self=True` 时直接复用/传递上游 `grad_output`（零额外 Kernel，对齐 PyTorch 与验收插件 `backward_self` 语义），当 `include_self=False` 时单次融合 Kernel 完成 `grad_output` 复制并将命中位置置零；
     - **`mean` 反向**：单次融合 Launch（或计数 + 联合分发两阶段）内部使用 **`int32`/`uint32` 精确计数缓冲** 统计 `count(q)`，在 **FP32 升精度域** 完成 `grad_output[q] / (count(q) + int(include_self))` 计算并按 `needs_input_grad` 掩码分别写回 `grad_self`（命中且 `include_self=False` 时置 `0`；未命中时保留 `grad_output`）与 `grad_src`（仅 1~2 次 Kernel，彻底消除 BF16 计数精度丢失并确保 `P-001`/`P-003` 反向轻松满足 `>= 0.3x` GPU 门槛）。

### 工程目录与跨仓集成规划

| 仓库 | 规划变更文件 / 目录 | 职责说明 |
| --- | --- | --- |
| `cann/ops-sparse` | `include/cann_ops_sparse.h` | 定义统一 `aclsparseTensorDescr_t`、`aclsparseScatterReduceOp_t`、`aclSparseScatterReduceGetWorkspaceSize`、`aclSparseScatterReduce_sum`、`aclSparseScatterReduce_mean` |
| `cann/ops-sparse` | `sparse/common/aclsparse_tensor_descr.{h,cpp}` | 通用 ND `strided` 描述符内部结构与校验（供 5 个归约模式共用） |
| `cann/ops-sparse` | `sparse/scatter_reduce/arch35/` | Host 校验分派、5 路 Ascend C 前反向 Kernel 实现与 Tiling 数据结构 |
| `cann/ops-sparse` | `sparse/scatter_reduce/torch_extension/` | 独立 `PrivateUse1` 注册包（`scatter_reduce.py`、`csrc/scatter_reduce.cpp`），支持无框架改动下的独立验收 |
| `cann/ops-sparse` | `test/scatter_reduce/` 与 `docs/zh/api_list.md` | C++ GTest（ABI、边界、特殊值、多流异步）、双语文档与 ATK/验收对接脚本 |
| `Ascend/op-plugin` | `op_plugin/ops/opapi/ScatterReduceKernelNpuOpApi.cpp` | 新增 Ascend 950 `sum`/`mean` 到 `ops-sparse` 的 `dlopen`/`dlsym` 路由（含反向接入及无回退保护） |
| `cann/ops-nn` | （仅当新增通用融合原语时） | 本设计优先在 `ops-sparse` `arch35` 独立闭环实现全部前反向 Ascend C Kernel，默认无需改动 `ops-nn`；若后续按社区统一规划沉淀通用融合原语再提交对应 ACLNN 接口与仓间依赖 |

## 支持硬件

| 支持的芯片版本 | 支持情况 | 说明 |
| --- | --- | --- |
| Ascend 950PR（`arch35` / `dav-3510`） | √ | 正式功能、精度、性能、内存及模型训练唯一主验收目标平台 |
| Ascend 950DT（`arch35` / `dav-3510`） | √（代码同源兼容，待 DT 实机验证） | 与 950PR 共用 `arch35` Host/Kernel 代码并通过动态核数/L2 查询适配；不将 950PR 实测直接等同于 950DT 实机证据 |
| Atlas A2 / A3 系列（`arch22`） | × | 非本任务交付目标（`op-plugin` 保留既有 `< 950` 分支兼容性） |
| Ascend 310P / 历史训练系列 | × | 非本任务目标硬件系列 |

## 算子约束限制

1. **索引数据类型与范围**：原生设备接口 `index` 仅支持 `ACL_INT64`（`int64`）；PyTorch 层遵循 PyTorch 2.10 `scatter_gather_dtype_check` 契约，在 `index.numel() > 0` 时拒绝非整数索引；所有有效索引元素必须满足 $0 \le \text{index}[p] < \text{self.size}(\text{dim})$ 。
2. **输入与输出形状限制**：非标量张量须满足 `index.dim() == src.dim() == self.dim()`、逐轴 `index.size(d) <= src.size(d)` 且对所有 $d \neq \text{dim}$ 满足 `index.size(d) <= self.size(d)`；`output` 必须与 `self` 形状及数据类型一致。
3. **内存重叠限制**：`output` 不允许内部步长自重叠，不允许与 `index` 或 `src` 物理地址重叠；非原地模式下 `output` 不允许与 `self` 发生部分物理地址重叠。
4. **反向求导限制**：仅浮点类型（`float32`、`bfloat16`、`float16`、`float64`）且满足 `src.shape == index.shape` 时支持一阶反向；`index` 不可求导；`out=` 入口在开启梯度记录且输入 `requires_grad=True` 时按 PyTorch 契约抛出异常。
5. **工作区与资源边界**：单次调用工作区上界通过分块策略控制在 `64 MiB` 以内（严格低于 950PR 参考 L2 容量 `112 MiB` = `117,440,512 B` 及实机 `ACL_DEV_ATTR_L2_CACHE_SIZE` 查询值）。

# 可维可测分析（required）

## 精度标准 / 性能标准 / 内存标准

### 1. 精度验收标准（950PR vs 独立 CPU `float64` / 整型 Golden）

依据任务书第 3.2 节与 [CANN 混合容差标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) （含随包校验插件 `test_cases/acceptance_common/atk/accuracy_compare.py`）：

| 数据类型 / 场景 | 混合容差（`atol = rtol`） | 通过率要求 | 最大有限绝对误差上限 | 特殊值与附加判定规则 |
| --- | --- | --- | --- | --- |
| `float16` | `2^-10` | `>= 0.99` | `<= max(1e-1, 32 * ULP(g_low))` | 出现非预期 `NaN` 判失败；同号 `Inf` 计通过 |
| `bfloat16` | `2^-7` | `>= 0.99` | `<= max(1e-1, 32 * ULP(g_low))` | 使用 FP32 累加与 FP64 独立反向 Golden |
| `float32` | `2^-13` | `>= 0.99` | `<= max(1e-2, 32 * ULP(g_low))` | 逐元素 `abs(actual - golden) <= atol + rtol * abs(golden)` |
| `float64`（任务补充） | `2^-24` | `>= 0.99` | `<= max(1e-10, 32 * ULP(g_low))` | 独立 FP64 CPU Golden 逐点核对 |
| 5 种整型（`uint8`~`int64`） | 精确一致 | `1.00` | `0` | `mean` 对齐 PyTorch 2.10 `div_(count, "floor")` |
| 特殊值专项套件 | 同对应 dtype 容差 | 全部有限元素 `1.00` 通过 | 同对应 dtype | 检查 `NaN` 掩码、`Inf` 掩码及正负号（不比 `NaN` 编码），覆盖 `include_self=False` 排除命中位置非有限 `self` 与未命中位置保留 |

- **双入口规模**：原生接口（`test_cases/accuracy_fixed_200.json` + `test_cases/accuracy.yaml` 生成 800 条）与 Torch 接口（`test_cases/torch_accuracy_fixed_200.json` + `test_cases/torch_accuracy.yaml` 生成 800 条）各自独立完成 200 固定 + 800 随机共 1,000 条验收（含 `ACC-001`、`ACC-002`、`ACC-003` 的 `sum`/`mean` × `FP32`/`BF16` 变体），以及全部适用用例的 `grad_self`、`grad_src` 联合与独立求导对比。

### 2. 性能验收标准（203 条冻结用例，`GPU / NPU >= 0.3`）

使用 `test_cases/official_performance.json` 与 `test_cases/performance/gpu_performance_Reduce_sum_mean.csv`（PyTorch 2.10 `cu126` 标杆），在 950PR 上通过 `test_cases/performance/collect_npu.py` 采集（`warmup >= 10`、`repeat >= 30`，默认 50 次采样取中位数），前向（203 条）与适用一阶反向（138 条）分别逐例满足：

$$
\frac{\text{GPU 对应范围 Kernel 总耗时中位数}}{\text{NPU 对应范围 Kernel 总耗时中位数}} \ge 0.3
$$

同时独立采集 `NPU Event` 耗时作为参考，并提交 `torch_npu.profiler` 原始 trace 证明全流程无 CPU 计算回退及无预期外 H2D/D2H 拷贝。

### 3. 内存验收标准（双分支择一/共同取证）

1. **HBM 峰值对比（涵盖 `MEM-001`：`1,140,850,688 B`）**：
   - 所有规模实测 NPU 额外峰值 `<= max(16 MiB, 1.5 × GPU 额外峰值)`（统一张量存活期、以输入与预分配输出就绪为基线、去重别名并计入 native 分配轨迹）；
   - 当物理 I/O 严格超过 `500 MiB`（`524,288,000 B`）时（`--memory-only` 专项），NPU 真实总峰值 `<= 1.5 × GPU 真实总峰值`。
2. **片上 L2 / 工作区上界路线**：
   - 通过 `ACL_DEV_ATTR_L2_CACHE_SIZE` 实测并记录验收设备实际字节数（参考 950PR 为 `112 MiB` = `117,440,512 B`），证明最大验收规模总工作区严格 `<= min(112 MiB, 查询 L2 容量)` 且与片上访问范围一致。

## 测试覆盖与自验计划

1. **C++ 底层契约与异常单测（`ops-sparse` `test/scatter_reduce/`）**：
   - 覆盖 9 种 dtype、0~4D 形状、正负 `dim`、`include_self` 双取值、非连续 `strided` 填充哨兵保护、部分 `index`、`0-D` 标量与空 `index`；
   - 覆盖 14+ 类负向与异常契约：空 `handle`/非法签名、非法 `dim`、错 dtype、`self != src` dtype、shape/rank 越界、非法重叠别名、外部 workspace 不足返回 `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`、负/越界索引报错且不踩踏内存、非默认流多流隔离与重复调用资源回收；
   - 测试入口显式支持读取设备参数并在分配张量前设置 `aclrtSetDevice` / `torch.npu.set_device`。
2. **官方 ATK 原生与 Torch 双套件验收**：
   - 严格采用最新已发布 [ATK 官方安装包](https://gitcode.com/AscendTest/ATK) 分别执行原生与 Torch 的 `accuracy_fixed_200.json`（200 条）与现场生成的随机 800 条（共 2,000 条），同步提取 `npu_route` profiler 与 `_dispatch_dump_table` 证据，确认 `aten::scatter_reduce.two`、`two_out`、`scatter_reduce_.two` 全量路由至 `PrivateUse1` 且零 CPU 回退。
3. **性能、内存与端到端模型自验**：
   - 执行 `collect_npu.py` 采集 203 条冻结性能用例前向及 138 条反向 Kernel/Event 与 `compare_gpu_npu.py` 逐例对标，验证全量比值 `>= 0.3`；
   - 执行 `collect_npu.py --memory-only` 配合 native 分配追踪完成 `MEM-001` 峰值与释放回收验证，并记录 `ACL_DEV_ATTR_L2_CACHE_SIZE`；
   - 执行 SegmentModel FP32 与 BF16 AMP 80 步训练，保存 loss 曲线、有限梯度与参数更新独立对标证据。

## 兼容性分析

- **对 `cann/ops-sparse` 既有算子兼容**：仅新增 `aclsparseTensorDescr_t`、`aclSparseScatterReduce_*` 符号及 `sparse/scatter_reduce/` 目录，不修改现有 `aclsparseScatter`（`sparse/scatter/`）、`aclsparseGather`、`SpMV`、`SpGEMM` 等任何已有 C API 签名与实现，保证既有功能零回归；
- **对 `Ascend/op-plugin` 既有版本兼容**：仅在 Ascend 950 且 `reduce` 为 `"sum"`/`"add"`/`"mean"` 时接入新设备路由，保留 `< 950` 芯片原有 `aclnnScatterReduce` 分支与同族算子（`prod`/`amax`/`amin`）注册接口不被破坏；
- **对多模式合并的兼容性**：统一描述符与 `aclSparseScatterReduceGetWorkspaceSize` 接口签名天然兼容同批 `prod`、`amax`、`amin` 算子合入。

## 风险与降级预案

| 风险点 | 潜在影响 | 缓解与降级措施 |
| --- | --- | --- |
| PyTorch 默认 `FunctionsManual.cpp` 在 `bfloat16` `mean` 反向中以 BF16 存储计数 `N` | 当分组命中数 $> 256$ 时整数计数丢失精度，导致 `grad_self`/`grad_src` 精度不达标，且 7+ 小算子串行下发导致微秒级性能不达标 | 在 `ops-sparse` 实现基于 `int32` 精确计数与 FP32 除法的融合反向核，并通过 `AutogradPrivateUse1` / 反向接口接入，同时核查补齐 `aclnnGather`/`aclnnScatterAdd`/`aclnnScatterValue` 在 950 上的边界路径 |
| `P-002` 类 `long_tail` 高并发单点碰撞 | 大量线程原子写同一输出行造成性能退化至 `< 0.3x` GPU | 在 Mode 2 SIMT 核内启用 Warp 级 `asc_ballot` / `asc_shfl` 相同目标地址预规约，将同 Warp 碰撞合并为单次原子写；若 `dim=0` 且 `M_outer` 足够小也可切换私有分片规约 |
| 每次调用执行同步索引越界检查导致微秒级用例退化 | `P-001` 前向耗时超过 GPU `23.58 us` 的 `0.3x` 门槛（`78.6 us`） | Kernel 内在写前强制执行零开销范围守卫 + 状态字记录；Torch 层对重复不变的 `index` 采用带 `version_counter` 校验的边界缓存（`inference_mode` 自动绕过缓存逐次同步校验），兼顾越界确定报错与热路径异步零 D2H 同步 |
| `strided` 非连续输出写入损坏相邻填充数据 | 破坏调用方视图外内存或测试哨兵值 | 所有 `strided` 路径禁止跨步块覆盖写，按真实步长逐元素精准写回 |

## 参考资料

- [社区任务详情与任务书入口](https://www.hiascend.com/activities/task-center/details/bc51d102d5464735995aab2945ff0625)
- [PyTorch 2.10 scatter_reduce 文档](https://docs.pytorch.org/docs/2.10/generated/torch.Tensor.scatter_reduce_.html)
- [PyTorch v2.10.0 native_functions.yaml](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/native_functions.yaml)
- [PyTorch v2.10.0 derivatives.yaml](https://github.com/pytorch/pytorch/blob/v2.10.0/tools/autograd/derivatives.yaml)
- [PyTorch v2.10.0 FunctionsManual.cpp](https://github.com/pytorch/pytorch/blob/v2.10.0/torch/csrc/autograd/FunctionsManual.cpp)
- [Ascend op-plugin ScatterReduceKernelNpuOpApi.cpp](https://gitcode.com/Ascend/op-plugin/blob/master/op_plugin/ops/opapi/ScatterReduceKernelNpuOpApi.cpp)
- [CANN 算子混合容差标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)
- [官方 ATK 发布仓](https://gitcode.com/AscendTest/ATK)
- [ops-sparse 贡献指南](https://gitcode.com/cann/ops-sparse/blob/master/CONTRIBUTING.md)
- [op-plugin 贡献指南](https://gitcode.com/Ascend/op-plugin/blob/master/CONTRIBUTING.md)
- [ops-nn 贡献指南](https://gitcode.com/cann/ops-nn/blob/master/CONTRIBUTING.md)
- [Ascend C 开发者文档](https://www.hiascend.com/document)
