# aclSparseScatterReduce_prod（Ascend 950）算子设计文档

| 文档项 | 内容 |
| --- | --- |
| 版本 / 日期 | v1.0 / 2026-12-09 |
| 任务名称 | 12月社区任务-aclSparseScatterReduce_prod算子开发（950） |
| 提交账号 | `Delicate02`（昇腾社区昵称：`delicat`） |
| 提交路径 | `04_tasks/01_community-task-2026/tasklist/12-aclSparseScatterReduce_prod-950/Delicate02/docs/design.md` |
| 目标工程 | [cann/ops-sparse](https://gitcode.com/cann/ops-sparse)（`sparse/scatter_reduce_prod/arch35/`、`include/cann_ops_sparse.h`、`test/scatter_reduce_prod/`）与 [Ascend/op-plugin](https://gitcode.com/Ascend/op-plugin) / 独立可加载 Torch 适配扩展 |
| 目标硬件 / 软件栈 | Ascend 950PR / 950DT（`arch35` / `dav-3510`），实测环境 `Ascend950PR_9579`（28 AIC / 56 AIV，单核 UB 253,952 B，ACL 查询 L2 容量 `134,217,728 B = 128 MiB`，任务验收参考 L2 上限 `112 MiB = 117,440,512 B`）；CANN 9.1.0 / 9.2.0-beta.2，PyTorch 2.10.0，`torch_npu`，ATK 26.11.11 |
| 参考源码基线 | `cann/ops-sparse` `cf568b6`（`sparse/scatter/arch35/`、`sparse/common/`、`torch_extension/`）；`Ascend/op-plugin` `op_plugin_functions.yaml`（L4609–L4616） |
| 文档状态 | 详细设计方案；文中阈值、性能/内存目标均为验收判据，分流阈值与分块参数为候选设计，待实机调优核准 |

---

# 需求背景（required）

## 需求来源

依据 2026 年 12 月 CANN 社区任务书《aclSparseScatterReduce_prod 算子开发（950）》，面向昇腾 950 平台（`arch35` / `dav-3510`），基于 `cann/ops-sparse` 公共 C ABI 与 Ascend C 设备编程模型，开发按索引分组的乘积归约算子 `aclSparseScatterReduce_prod` 及其一阶反向，并完成 PyTorch 2.10 原生 `torch.scatter_reduce` / `Tensor.scatter_reduce` / `Tensor.scatter_reduce_`（`reduce="prod"`）的 NPU 后端注册与 Autograd 适配。

分组乘积归约广泛应用于图神经网络（GNN）乘法消息聚合、门控机制、概率因子/可靠度组合等稀疏聚合场景。重复索引将同组因子相乘汇总，`include_self` 控制是否将输出目标初始状态作为参与因子，而包含单零与多零因子的精确一阶反向对模型训练梯度稳定性至关重要。

## 背景介绍

### 仓内现状与基线分析

在基线提交 `cann/ops-sparse` (`cf568b6`) 与 `Ascend/op-plugin` 中：

1. **`ops-sparse` 现有架构与可复用基座**：
   - `include/cann_ops_sparse.h` 已有通用句柄 `aclsparseHandle_t`（携带绑定 `aclrtStream` 与可复用 workspace）、状态码 `aclsparseStatus_t` 及 1D/2D 稀疏/稠密描述符，但尚未定义面向 ND strided 张量的统一描述符与 `aclSparseScatterReduce_prod` 导出符号。
   - `sparse/scatter/arch35/` 提供了在 `dav-3510` 上通过 Ascend C 混合编译模型（`__global__ __aicore__` + `__simt_vf__` + `asc_vf_call`）实现稀疏散布的工程骨架，`sparse/common/aclsparse_host_utils.h` 提供动态硬件查询 `GetAivCoreCount()` / `GetUbSize()`。
   - `torch_extension/cann_ops_sparse/` 提供了 `AclSparseContext`（按 `(device_index, stream)` 缓存 handle、调用 `c10_npu::NPUCachingAllocator::recordStream` 保障异步生命周期）与 `AclSparseWorkspace`（通过 PyTorch 缓存分配器分配并跟踪 workspace）。
2. **PyTorch / `torch_npu` 现状**：
   - 实测 PyTorch 2.10.0 + `torch_npu` 环境中，`aten::scatter_reduce.two_out` 与 `aten::scatter_reduce_.two` 尚未注册 `PrivateUse1` 后端内核（`torch._C._dispatch_has_kernel_for_dispatch_key(..., "PrivateUse1") == False`），调用 `torch.scatter_reduce(..., reduce="prod")` 会触发 CPU fallback。
   - PyTorch 默认 CPU/CUDA 反向实现存在对 `out / in` 除法或全局原子自旋锁（`atomicCAS`）的依赖：当存在长尾重复索引（如代表用例 P-002 中 50% 索引集中到 bucket 0）时，全局原子竞争导致 GPU 耗时高达 423 ms（前向）/ 847 ms（反向）；且本任务明确规定有限输入 NPU 反向禁止使用 `out / in`，必须使用「前缀乘积 × 后缀乘积」计算排除当前因子的其余因子乘积。

### 算子功能分析

对 `index` 中每个有效坐标 $p$，输出坐标 $q$ 除归约轴 `dim` 外与 $p$ 相同，$q_{\text{dim}} = \text{index}[p]$。令 $S(q) = \{p \mid q(p) = q\}$ 为映射到 $q$ 的所有源位置集合，前向语义如下：

```text
若 S(q) 为空：
    output[q] = self[q]
若 S(q) 非空且 include_self == false：
    output[q] = prod_{p in S(q)} src[p]
若 S(q) 非空且 include_self == true：
    output[q] = self[q] * prod_{p in S(q)} src[p]
```

对于未落入 `index.shape` 覆盖范围的 `self` 位置（当非归约轴 `index.size(d) < self.size(d)` 时），`output` 保留 `self` 原值。

---

# 需求分析（required）

## 需求描述

在昇腾 950（`dav-3510`）上交付 `aclSparseScatterReduce_prod` 公共 C 接口、Ascend C 设备实现（含无除法前缀×后缀一阶反向）以及 PyTorch 原生 `scatter_reduce(reduce="prod")` 的 `PrivateUse1` + `AutogradPrivateUse1` 后端适配：

- 支持全部 PyTorch 2.10 CPU 参考合法 dtype：浮点 `float32`、`bfloat16`（必验）、`float16`、`float64`，以及整数 `uint8`、`int8`、`int16`、`int32`、`int64`（前向验收）；
- 支持 0D 标量边界、1D、2D、3D、4D 及一般高维 ND，支持正负 `dim`、连续及任意合法非连续 strided 视图（如跨步切片 `storage[..., ::2]`），支持 `index.size(d) <= src.size(d)` 与非归约轴 `index.size(d) <= self.size(d)`，支持空 `index`；
- 覆盖函数式 `torch.scatter_reduce` / `Tensor.scatter_reduce`、`out=` 入口及原地 `Tensor.scatter_reduce_`，覆盖两种 `include_self`，满足视图、别名、重叠、叶子张量、版本计数及 `out=` 求导拒绝契约；
- 浮点合法入口支持 `grad_self`、`grad_src` 联合求导及单输入独立求导，全链路在 NPU 执行（无 CPU fallback，无额外 H2D/D2H 回传），有限输入反向严格采用前缀×后缀排除乘积，禁止 `out / in`；
- 满足 ATK 固定 200 + 随机 800（原生与 Torch 两套接口各 1000 条）100% 精度通过、203 条冻结性能用例前反向逐例 `GPU Kernel / NPU Kernel >= 0.3`、以及全规模 HBM 额外峰值与 `> 500 MiB`（`MEM-001`）内存/工作区（`<= min(112 MiB, 设备 L2 容量)`）门禁。

## 需求拆解

| 编号 | 需求模块 | 核心交付内容 |
| --- | --- | --- |
| R1 | 统一 C ABI 与描述符 | 在 `include/cann_ops_sparse.h` 冻结 `aclsparseTensorDescr_t`（携带 `data/shape/strides/dtype/deviceId`）及 `aclSparseScatterReduce_prod`、`*_bufferSize`、`*_withWorkspace`、`*_backward*` 公开声明与导出符号 |
| R2 | Host 校验与参数语义 | 严格按 PyTorch 2.10 契约校验句柄、流、设备一致性、维数、正负 `dim`、0D 边界、`index` 类型（`int64`）、`self/src/output` dtype 一致性、尺寸关系、内部重叠与非声明别名 |
| R3 | Ascend C 前向多路径内核 | 面向 `dav-3510` 56 AIV / 248 KiB UB / 128 MiB L2 设计 4 路径：Path 0（0D/空输入）、Path 1（UB 常驻单 Pass，零 workspace）、Path 2（L2 驻留 Split-K 无锁分块归约）、Path 3（Large-M GM 流式归约） |
| R4 | 无除法一阶反向内核 | 基于同架构 4 路径实现精确前缀×后缀排除乘积反向，零 `out / in` 除法、零原子自旋竞争；自动识别仅求 `grad_self`（单扫快路径）、仅求 `grad_src` 及联合求导 |
| R5 | Torch / op-plugin 适配 | C++ `TORCH_LIBRARY_IMPL` 注册 `PrivateUse1`（`scatter_reduce.two`、`two_out`、`_.two`）与 `AutogradPrivateUse1`（`reduce="prod"` 定制 C++ `Function`，其余 `reduce` 无损透传），支持非默认流与多流并发 |
| R6 | 内存与工作区严控 | 复用 `grad_src`/`grad_self` 输出缓冲区存放 FP32/FP64 局部前缀，控制全场景 workspace `<= 48 MiB << 112 MiB`；`MEM-001`（I/O > 500 MiB）额外工作区仅 `0~4 MiB` |
| R7 | 自验与交付 | 完成 GTest 单元测试、ATK 原生/Torch 1000+1000 精度验证、203 条性能对比、`MEM-001` 内存与 L2 证据、`task_submission/` 7 件套及算子/测试 README |

---

# 详细设计（required）

## 算子分析

### 数学公式

#### 前向公式

将张量按归约轴 `dim`（规范化后 `axis = (ndim == 0) ? 0 : (dim < 0 ? dim + ndim : dim)`）拆分为互相独立的切片坐标 $s \in \prod_{d \ne \text{axis}} [0, \text{self.size}(d))$。每个受 `index` 覆盖的切片 $s$ 对应一个独立的 1D 分组乘积问题：源序列长度为 $K = \text{index.size}(\text{axis})$，目标桶数为 $M = \text{self.size}(\text{axis})$，映射索引 $g_k = \text{index}[s, k] \in [0, M)$，源因子 $v_k = \text{src}[s, k]$，初值 $x_m = \text{self}[s, m]$。

```text
对每个桶 m in [0, M):
    S(s, m) = { k in [0, K) | g_k == m }
    若 S(s, m) 为空:
        y[s, m] = x_m
    若 S(s, m) 非空且 include_self == false:
        y[s, m] = prod_{k in S(s, m)} v_k
    若 S(s, m) 非空且 include_self == true:
        y[s, m] = x_m * prod_{k in S(s, m)} v_k
```

#### 一阶反向公式（前缀 × 后缀排除乘积，禁用 `out / in`）

当 `src.shape == index.shape` 且输入为浮点类型时，令上游梯度 $u_m = \text{grad\_output}[s, m]$。对切片 $s$ 中每个位置 $k \in [0, K)$（设 $m = g_k$），定义同组严格位于 $k$ 之前的前缀乘积与严格位于 $k$ 之后的后缀乘积：

$$P_{\text{excl}}(k) = \left(\text{include\_self} \,?\; x_m : 1\right) \cdot \prod_{\substack{j < k \\ g_j = m}} v_j, \qquad Q_{\text{excl}}(k) = \prod_{\substack{j > k \\ g_j = m}} v_j$$

以及同组全部 `src` 因子的乘积 $T_{\text{src}}(m) = \prod_{g_j = m} v_j$（空组取 1）。则精确一阶梯度为：

$$\text{grad\_src}[s, k] = u_m \cdot \left(P_{\text{excl}}(k) \cdot Q_{\text{excl}}(k)\right)$$

$$\text{grad\_self}[s, m] = \begin{cases} u_m, & S(s, m) = \varnothing \\ 0, & S(s, m) \ne \varnothing \;\land\; \neg \text{include\_self} \\ u_m \cdot T_{\text{src}}(m), & S(s, m) \ne \varnothing \;\land\; \text{include\_self} \end{cases}$$

数学性质验证：
- **零因子自动精确处理**：无论组内含 0 个零、1 个零（位于 `src` 或位于 `self`）还是 $\ge 2$ 个零，上述乘积天然给出精确导数且不引入任何除法或 `0/0` NaN；
- **符号零与非有限值**：前向与反向均执行真实 IEEE-754 乘法，保留 `-0.0` 符号位与 `0 * Inf = NaN`、`NaN` 传播语义；`include_self=false` 时 `self[s, m]` 不参与任何乘法，非有限 `self` 被命中后不污染输出及 `grad_src`，未命中空组保留 `self` 及上游梯度 `u_m`。

### 支持数据类型与精度累积策略

| 输入/输出 dtype | `aclDataType` | 前向支持 | 一阶反向支持 | 设备内部累加类型 `AccT` | 精度标准 |
| --- | --- | --- | --- | --- | --- |
| `float32`（必验） | `ACL_FLOAT` | 是 | 是 | `float`（FP32） | `atol=rtol=2^-13`, 匹配率 $\ge 0.99$, `max_abs <= max(1e-2, 32*ULP)` |
| `bfloat16`（必验） | `ACL_BF16` | 是 | 是 | `float`（FP32，最终 RNE 舍入回 BF16） | `atol=rtol=2^-7`, 匹配率 $\ge 0.99$, `max_abs <= max(1e-1, 32*ULP)` |
| `float16` | `ACL_FLOAT16` | 是 | 是 | `float`（FP32，最终 RNE 舍入回 FP16） | `atol=rtol=2^-10`, 匹配率 $\ge 0.99$, `max_abs <= max(1e-1, 32*ULP)` |
| `float64` | `ACL_DOUBLE` | 是 | 是 | `double`（FP64） | `atol=rtol=2^-24`, 匹配率 $\ge 0.99$, `max_abs <= max(1e-10, 32*ULP)` |
| `uint8` / `int8` / `int16` / `int32` / `int64` | `ACL_UINT8`..`ACL_INT64` | 是 | 不支持（按 PyTorch 契约） | 同宽无符号整数（低位截断与二补码溢出完全等价） | 逐元素完全匹配（EXACT） |
| `index` | `ACL_INT64` | 索引 | 不求导 | `int64_t` | 合法范围 `[0, self.size(dim))` |

> **关键精度设计**：`bfloat16` 与 `float16` 全程在 FP32 精度下完成连乘与前缀×后缀累积，仅在最终写回目标张量时做一次 RNE 舍入，彻底消除长链连乘（如 P-002 中 $K=65536$ 长尾桶连乘 32,768 项）的逐次舍入漂移。

### 接口定义与参数契约

#### 1. `ops-sparse` 统一公共 C ABI（`include/cann_ops_sparse.h`）

复用既有 `aclsparseHandle_t`（通过 `aclsparseCreate` / `aclsparseSetStream` / `aclsparseSetWorkspace` 管理流与工作区），新增跨 5 个 ScatterReduce 算子共用的 ND Strided 张量描述符与 `prod` 公共导出符号：

```c
// 统一 ND Strided 张量描述符（五个 ScatterReduce 归约接口共用）
struct aclsparseTensorDescr;
typedef struct aclsparseTensorDescr* aclsparseTensorDescr_t;
typedef struct aclsparseTensorDescr const* aclsparseConstTensorDescr_t;

aclsparseStatus_t aclsparseCreateTensorDescr(
    aclsparseTensorDescr_t* descr,
    int32_t ndim,
    const int64_t* shape,
    const int64_t* strides,
    aclDataType dataType,
    int32_t deviceId,
    void* data);

aclsparseStatus_t aclsparseCreateConstTensorDescr(
    aclsparseConstTensorDescr_t* descr,
    int32_t ndim,
    const int64_t* shape,
    const int64_t* strides,
    aclDataType dataType,
    int32_t deviceId,
    const void* data);

aclsparseStatus_t aclsparseDestroyTensorDescr(aclsparseConstTensorDescr_t descr);

aclsparseStatus_t aclsparseGetTensorDescr(
    aclsparseConstTensorDescr_t descr,
    int32_t* ndim,
    int64_t* shape,
    int64_t* strides,
    aclDataType* dataType,
    int32_t* deviceId,
    void** data);

// 前向工作区查询、显式 workspace 执行及 7 参标准入口
aclsparseStatus_t aclSparseScatterReduce_prod_bufferSize(
    aclsparseHandle_t handle,
    aclsparseConstTensorDescr_t self,
    int64_t dim,
    aclsparseConstTensorDescr_t index,
    aclsparseConstTensorDescr_t src,
    bool include_self,
    aclsparseConstTensorDescr_t output,
    size_t* workspaceSize);

aclsparseStatus_t aclSparseScatterReduce_prod_withWorkspace(
    aclsparseHandle_t handle,
    aclsparseConstTensorDescr_t self,
    int64_t dim,
    aclsparseConstTensorDescr_t index,
    aclsparseConstTensorDescr_t src,
    bool include_self,
    aclsparseTensorDescr_t output,
    void* workspace,
    size_t workspaceSize);

aclsparseStatus_t aclSparseScatterReduce_prod(
    aclsparseHandle_t handle,
    aclsparseConstTensorDescr_t self,
    int64_t dim,
    aclsparseConstTensorDescr_t index,
    aclsparseConstTensorDescr_t src,
    bool include_self,
    aclsparseTensorDescr_t output);

// 一阶反向工作区查询与执行（前缀×后缀排除乘积，无 out/in 除法）
aclsparseStatus_t aclSparseScatterReduce_prod_backward_bufferSize(
    aclsparseHandle_t handle,
    aclsparseConstTensorDescr_t gradOutput,
    aclsparseConstTensorDescr_t self,
    int64_t dim,
    aclsparseConstTensorDescr_t index,
    aclsparseConstTensorDescr_t src,
    bool include_self,
    bool needGradSelf,
    bool needGradSrc,
    size_t* workspaceSize);

aclsparseStatus_t aclSparseScatterReduce_prod_backward(
    aclsparseHandle_t handle,
    aclsparseConstTensorDescr_t gradOutput,
    aclsparseConstTensorDescr_t self,
    int64_t dim,
    aclsparseConstTensorDescr_t index,
    aclsparseConstTensorDescr_t src,
    bool include_self,
    aclsparseTensorDescr_t gradSelf,
    aclsparseTensorDescr_t gradSrc,
    void* workspace,
    size_t workspaceSize);
```

- **合法原地语义**：允许 `output` 与 `self` 指向完全相同的设备地址、shape 与 strides（`output == self`），所有计算路径在写回前完成对 `self` 的读取或借由隔离工作区避免读写冒险；禁止 `output` 与 `src`/`index` 存在内存重叠，禁止 `output` 存在内部步长重叠。
- **7 参入口工作区策略**：当所需 workspace 为 0 时直接零分配执行；当所需 workspace > 0 时，若用户已通过 `aclsparseSetWorkspace` 指定工作区则校验容量（不足返回 `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`），否则使用句柄默认工作区 `aclsparseEnsureDefaultWorkspace`。Torch 封装层统一先调用 `*_bufferSize` 再通过 `AclSparseWorkspace`（PyTorch `NPUCachingAllocator`）分配并传入 `*_withWorkspace` / `*_backward`，确保所有设备分配与流生命周期完全受框架追踪。

#### 2. PyTorch / ATen 接口与注册

在 C++ 扩展中通过 `TORCH_LIBRARY_IMPL` 完整注册：

- **`PrivateUse1` 分发键**：注册 `aten::scatter_reduce.two`、`aten::scatter_reduce.two_out`、`aten::scatter_reduce_.two`。当 `reduce == "prod"` 时路由至 `aclSparseScatterReduce_prod_withWorkspace`；其他 `reduce` 值按框架校验报错或留待同族任务合入统一分发。
- **`AutogradPrivateUse1` 分发键**：注册 `aten::scatter_reduce.two` 与 `aten::scatter_reduce_.two`。当 `reduce == "prod"` 且开启梯度记录、输入存在 `requires_grad=True` 时，进入定制 C++ `torch::autograd::Function`（函数式与原地两个节点），其 `backward` 直接调用 `aclSparseScatterReduce_prod_backward`；`reduce != "prod"` 时移除 `AutogradPrivateUse1` 并重分发至 `AutogradOther` 保持原框架行为无损；`out=` 入口保持 PyTorch 原生 Autograd 拒绝契约（启用梯度且任一输入 `requires_grad=True` 时抛 `RuntimeError`）。
- **原地 Autograd 与保存成本**：`ScatterReduceProdInplaceFunction` 调用 `ctx->mark_dirty({self})`（自动校验叶子张量禁止原地求导、递增版本计数器并原样返回 `self`）；仅当 `include_self == true` 且需要反向时在 NPU 上保存 `self.clone()`（将复制计入前向接口成本），`include_self == false` 时无需保存 `self` 内容。

#### 3. 参数说明与校验顺序

Host 侧按固定顺序执行校验（对齐 PyTorch 2.10 CPU 异常类型与错误消息正则）：

| 序号 | 检查项 | 合法范围 | 失败返回值（C ABI / Torch） |
| --- | --- | --- | --- |
| 1 | `handle` 与 `stream` | 非空有效签名 handle，已绑定有效 stream | `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` / `INVALID_VALUE` |
| 2 | 描述符非空与有效签名 | `self`、`index`、`src`、`output` 非空 | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 3 | 设备一致性 | 四者同属当前 NPU 设备（`deviceId` 一致） | `ACL_SPARSE_STATUS_INVALID_VALUE` / `RuntimeError` |
| 4 | `reduce` 字符串（Torch） | `"prod"`（其余非法值报错） | `RuntimeError` |
| 5 | 维数一致与 `dim` 范围 | `self.ndim == src.ndim == index.ndim <= 8`；`dim in [-max(1,ndim), max(1,ndim)-1]` | `ACL_SPARSE_STATUS_INVALID_VALUE` / `IndexError`（`Dimension out of range`） |
| 6 | 数据类型 | `index` 为 `ACL_INT64`；`self`/`src`/`output` dtype 相同且属支持表；反向仅浮点 | `ACL_SPARSE_STATUS_INVALID_VALUE` / `NOT_SUPPORTED` / `RuntimeError` |
| 7 | 形状与尺寸关系 | `output.shape == self.shape`（Torch `out=` 按基线 resize）；`ndim > 0` 时 `index.size(d) <= src.size(d)` 且对 `d != axis` 有 `index.size(d) <= self.size(d)`；反向要求 `src.shape == index.shape` | `ACL_SPARSE_STATUS_INVALID_VALUE` / `RuntimeError` |
| 8 | 步长、重叠与空指针 | 非空张量数据指针非空；`output` 无内部重叠；允许 `output == self`，禁止 `output` 与 `src`/`index` 重叠 | `ACL_SPARSE_STATUS_INVALID_VALUE` / `RuntimeError` |

> **设备端越界防护与零回传约束**：热路径禁止在主机同步读取 `index.min()/max()`（避免引入额外 D2H 拷贝触发 profiler 路由校验失败）；设备核内对每个索引执行 `0 <= idx < M` 范围保护防止 HBM 越界写。

---

## 算子实现

### 实现方案与分层多路径架构

面向 Ascend 950PR（`dav-3510`，**56 个 AIV 核**、单核 **248 KiB UB**（扣除 40 KiB SIMT DCache 后可用 ~200 KiB `__local_mem__`）、**128 MiB L2 Cache**），核心挑战在于同时兼顾四类差异极大的物理形态：

1. **短切片低延迟形态**（如 200 条扩展用例 `[128/513, 32] -> [8/32, 32]`、P-001 `[1024, 32] -> [64, 32]`）：GPU 前向低至 50 µs、反向低至 140 µs，必须将核函数下发次数压至 **1 次**并把所有桶状态留在 UB 片上内存；
2. **高并发多切片形态**（如 P-003 `[8, 256, 4095] -> [8, 256, 257]`，`dim=2`，`num_slices=2048`）：切片数远超 AIV 核数（2048 / 56 ≈ 37 切片/核），每切片桶状态仅 1.3 KiB，单核可并发驻留全部 37 切片于 UB，单次发射无原子无分块完成；
3. **少切片长链强冲突长尾形态**（如 P-002 `[65536, 64] -> [4096, 64]`，`dim=0`，`long_tail` 50% 索引落入 bucket 0）：采用 **Split-K 无锁分块扫描**，将 $K$ 拆分为 $C$ 个连续块分布到全部 AIV 核并行，同 warp 内线程沿列合并访存，彻底消灭原子竞争；
4. **超大桶大内存形态**（如 `MEM-001` `[4,194,304, 16] -> [262,144, 16]`，I/O 1,088 MiB > 500 MiB）：桶数 $M = 262,144$ 超出单核 UB 容量，采用 **GM 流式单扫 + 输出缓冲原位复用**，使额外工作区压至 `0~4 MiB`，远低于 `112 MiB` 上限与 `1.5× GPU` 峰值门槛。

#### 3.2.1 Host 侧与 Tiling 设计

Host 侧在 `sparse/scatter_reduce_prod/arch35/scatter_reduce_prod_host.cpp` 中完成参数校验、维数压缩、路径选择与工作区计算：

1. **张量视图规范化（零拷贝支持任意 Strided ND）**：
   - 将 `self`、`src`、`index`、`output`（及反向 `gradOutput`、`gradSelf`、`gradSrc`）的原始 `ndim`、各维 `shape[d]` 与元素步长 `stride[d]` 提取到定长 POD 结构体 `ScatterReduceView`（支持最多 8 维，其中归约轴 `axis` 的尺寸 `M = self.size(axis)`、`K = index.size(axis)` 与步长 `dimStride` 独立抽出，其余 $R-1$ 个切片维展平编码为 `sliceDims[]` 及对应各张量的 `sliceStrides[]`）。
   - 若相邻切片维在所有参与张量上均连续且 `index.size(d) == self.size(d) == src.size(d)`，自动合并以减少核内坐标解码除法次数；对 `sliceDims` 预计算快速除数参数，配合 SIMT 整数运算消除昂贵的 64 位除法开销。
   - **不进行任何隐藏连续副本拷贝**：即使输入/输出为非连续视图（如 `storage[..., ::2]`），核函数直接按步长寻址，零额外 HBM 分配。
2. **动态硬件查询与多路径分流策略**：
   - 通过 `GetAivCoreCount()`（950PR 返回 56）和 `GetUbSize()`（950PR 返回 253,952 B，预留 40 KiB SIMT DCache 及对齐余量后有效 UB 预算 `ubBudget = min(ubSize - 49152, 196608)`）动态规划，不硬编码核数常量。
   - 令 `selfSlices = prod_{d != axis} self.size(d)`、`idxSlices = prod_{d != axis} index.size(d)`、`bucketBytes = M * (sizeof(AccT) + (needHit ? 1 : 0))`（按 16B 对齐）：

| 路径 | 物理触发条件（候选设计，随实测精调） | 核函数发射数（前向 / 反向） | 额外 Workspace 公式 | 覆盖典型场景 |
| --- | --- | --- | --- | --- |
| **Path 0: Degenerate / 0D** | `ndim == 0` 或 `K == 0` 或 `self.numel() == 0` | 1 / 1（in-place 空 index 为 0） | `0 B` | 0D 标量、空 `index`、空张量 |
| **Path 1: UB-Direct (`C = 1`)** | `bucketBytes <= ubBudget` 且（`idxSlices >= aivCores` 或 `K <= K_split_thresh`） | **1 / 1** | FP32/FP64/Int: **`0 B`**；FP16/BF16 反向需 `grad_src` 且 `K*idxSlices*4 <= 32 MiB`: `4 * K * idxSlices` | 0..199 扩展用例、P-001、P-003、全量精度用例 |
| **Path 2: Split-K (`C > 1`)** | `bucketBytes <= ubBudget`（或 L2 驻留）且 `idxSlices < aivCores` 且 `K > K_split_thresh` 且 `2 * idxSlices * M * (sizeof(AccT)+1) <= 32 MiB` | **2 / 3**（仅 `grad_self` 时 2） | `C * idxSlices * M * (sizeof(AccT) + 1)`（反向再加 `chunk_suff` 同等或复用）+ 可选 FP32 `local_prefix`（仅 BF16/FP16 反向），严格约束 `<= 48 MiB << 112 MiB` | P-002（`[65536,64]->[4096,64]` `long_tail`）、大 $K$ 扩展用例（`K=2048/8192`） |
| **Path 3: GM-Streaming (Large-M)** | 其余 `M` 超出单核 UB 容量场景（如 `M > 16384`） | 2~3 / 2~3 | 前向：`include_self=true` 且非低精度为 **`0 B`**，`include_self=false` 仅 `self.numel()` B（`hit` 掩码，4 MiB @ MEM-001）；反向：复用 `grad_src` 存 `prefix_excl`、复用 `grad_self` 依次存 `pref`/`suff`，仅 `0~4 MiB`（若 `!needGradSelf` 则加 `self.numel()*sizeof(AccT)` = 16 MiB） | `MEM-001`（`[4194304,16]->[262144,16]`）、超大 $M$ 泛化场景 |

3. **工作区上界证明（满足 §3.4 路线 2 约束）**：
   - 对 Path 2，Host 动态计算分块数 $C = \min\left(C_{\max}, \left\lfloor \frac{W_{\text{cap}}}{\text{idxSlices} \cdot M \cdot B_{\text{slot}}} \right\rfloor\right)$，其中 $W_{\text{cap}} = 32\text{ MiB}$；当计算得 $C < 2$ 时自动退化为 Path 1 或 Path 3。
   - 因此在任意输入规模（包含 `MEM-001` I/O = 1,088 MiB）下，算子总工作区严格满足：
     $$\text{Workspace} \le 48\text{ MiB} < 112\text{ MiB} = \min\left(112\text{ MiB},\; \text{L2}_{\text{950PR}} = 128\text{ MiB}\right)$$

#### 3.2.2 Kernel 侧设计（Ascend C `dav-3510` 混合 SIMD/SIMT）

核函数放置于 `sparse/scatter_reduce_prod/arch35/scatter_reduce_prod_kernel.cpp`（前向）与 `scatter_reduce_prod_bwd_kernel.cpp`（反向），使用 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)` 与 `__simt_vf__` + `asc_vf_call`（编译遵循仓内根 `CMakeLists.txt` 混合模式，不加 `--enable-simt`）：

1. **UB 分配与 SIMT `__local_mem__` 访问**：
   - 在 `__global__ __aicore__` 入口使用 `TPipe` + `TBuf<TPosition::VECCALC>` 分配片上 UB 缓冲区，将 `.GetPhyAddr()` 作为 `__ubuf__` / `__local_mem__` 指针传入 `__simt_vf__`；每个并发执行的活跃线程独占 UB 中 `bucketBytes` 连续槽位，完全无共享写冲突、无需锁或原子指令。
   - 每个 AIV 核同时活跃线程数 `activeThreads = min(kMaxThreads, ubBudget / bucketBytes)`（按 32 线程 warp 对齐）；当 `idxSlices` 较大（如 P-003，每核 37 切片）时一轮即可全部并发驻留 UB。
2. **Path 1 前向 / 反向单 Kernel 执行流**：
   - **前向**：每个线程认领一个切片 $s$：
     - 若 $s$ 落在 `index` 覆盖域外（`s_d >= index.size(d)`）：若 `output != self`，直接搬运 `self[s, 0..M-1]` 至 `output[s, 0..M-1]`；
     - 若 $s$ 落在覆盖域内：在 UB 中初始化 `acc[m] = include_self ? self[s,m] : 1` 与 `hit[m] = 0`；循环 $k = 0 \dots K-1$ 读取 `idx = index[s,k]`、`v = src[s,k]`，在保护条件 `0 <= idx < M` 下执行 `acc[idx] *= v; hit[idx] = 1`；循环结束后将 `hit[m] ? acc[m] : self[s,m]` 写回 `output[s,m]`（完整支持 `output == self` 原地安全覆写）。
   - **反向（单 Kernel，零除法）**：
     - **仅 `grad_self` 快路径**：只需计算各桶 `src` 乘积 `total_src[m]` 与 `hit[m]`，写回 `grad_self[s,m] = !hit[m] ? go[m] : (include_self ? go[m] * total_src[m] : 0)`，无需 `prefix_excl` 写读；
     - **联合求导 / 仅 `grad_src` 路径**：
       1. 前向扫描 $k = 0 \dots K-1$：UB 中维护 `pref[m]`（初值 `include_self ? self[s,m] : 1`）与 `hit[m]`；每步将当前 `pref[idx]` 写入 `prefixBuf[s,k]`（FP32/FP64 直接原位写入 `grad_src[s,k]`），再更新 `pref[idx] *= src[s,k]`；
       2. 重置同一块 UB 数组作为 `suff[m] = 1`；
       3. 反向扫描 $k = K-1 \dots 0$：读回 `p = prefixBuf[s,k]`（刚写入，高度命中 L2 Cache），计算 `grad_src[s,k] = go[idx] * (p * suff[idx])`，再更新 `suff[idx] *= src[s,k]`；
       4. 写回 `grad_self[s,m]`（若 `needGradSelf`）：利用扫描结束后 `suff[m]` 恰好等于 $\prod_{g_j=m} v_j$ 的恒等性质，直接输出 `!hit[m] ? go[m] : (include_self ? go[m] * suff[m] : 0)`！
3. **Path 2（Split-K）无锁 3-Stage 流水**：
   - 将 $K$ 均分为 $C$ 个块 $[k_c, k_{c+1})$，在 `dim == 0` 等相邻切片步长小场景下，同一 warp 的连续线程处理同一块 $c$ 的连续切片 $s$，实现对 `index[k, s]` 和 `src[k, s]` 的 **100% 合并访存**；
   - **前向**：Stage 1 各块独立归约输出 `chunk_prod[c,s,m]`、`chunk_hit[c,s,m]`；Stage 2 按 `(s, m)` 满核并行合并 $C$ 个块并结合 `self[s,m]` 写回 `output[s,m]`（原位安全）；
   - **反向**：Stage 1 各块独立前向扫描写 `local_prefix[k]` 及 `chunk_total[c,s,m]`/`chunk_hit[c,s,m]`；Stage 2 按 `(s, m)` 满核并行扫描 $c=0 \dots C-1$ 得块间前缀 `chunk_pref[c,s,m]` 与块间后缀 `chunk_suff[c,s,m]`，并当场写回 `grad_self[s,m]`；Stage 3 各块独立反向扫描，每步计算 `grad_src[k] = go[m] * (chunk_pref[c,s,m] * local_prefix[k] * local_suff[m])`。
4. **Path 3（Large-M GM-Streaming）**：
   - 桶数组位于 HBM/L2（而非 UB），利用 `output` / `grad_self` / `grad_src` 已有输出缓冲复用，以每切片一线程（沿切片维合并访存）执行线性流式前向/反向扫描，确保 128 MiB L2 缓存高效命中与极低额外 HBM 峰值。

### 工程代码改动规划

```text
cann/ops-sparse/
├── include/cann_ops_sparse.h                         # 新增 aclsparseTensorDescr_t 与 aclSparseScatterReduce_prod* 声明
├── sparse/common/aclsparse_descr_internal.h          # 新增 aclsparseTensorDescr 内部结构
├── sparse/common/aclsparse_descr.cpp                 # 新增统一张量描述符创建/销毁/查询实现
├── sparse/scatter_reduce_prod/
│   ├── README.md                                     # 算子文档（语义、ABI、支持矩阵、约束）
│   ├── arch35/
│   │   ├── scatter_reduce_prod.h                     # 内部辅助与常量
│   │   ├── scatter_reduce_prod_tiling_data.h         # Host/Kernel 共用 View 与 TilingData
│   │   ├── scatter_reduce_prod_host.cpp              # 参数校验、多路径分流、工作区查询与发射
│   │   ├── scatter_reduce_prod_kernel.h              # Kernel 发射接口声明
│   │   ├── scatter_reduce_prod_kernel.cpp            # Ascend C 前向多路径 SIMT Kernel
│   │   └── scatter_reduce_prod_bwd_kernel.cpp        # Ascend C 前缀×后缀反向 SIMT Kernel
│   └── torch_extension/
│       ├── csrc/scatter_reduce_prod.cpp              # C++ PrivateUse1 + AutogradPrivateUse1 注册与原生桥接
│       ├── scatter_reduce_prod.py                    # 独立可加载注册入口与 OpBuilder
│       └── native_adapter.py                         # 验收工程 DECEMBER_NPU_ADAPTER 适配模块
└── test/scatter_reduce_prod/
    ├── CMakeLists.txt                                # GTest 目标注册
    ├── README.md                                     # 构建与测试复现说明
    └── arch35/scatter_reduce_prod_test.cpp           # 全 dtype/ND/边界/特殊值/零因子反向/多流 GTest
```

并同步在 `Ascend/op-plugin` 对应适配目录准备 `op_plugin/ops/opapi/ScatterReduceKernelNpuOpApi.cpp` 级联适配方案（合入阶段按主干注册归属复用公共分发）。

## 支持硬件

| 支持的芯片版本 | 涉及勾选 | 编译架构 / 目标 |
| --- | --- | --- |
| Ascend 950PR | √ | `arch35` / `dav-3510`（功能、精度、性能、内存正式验收平台） |
| Ascend 950DT | √ | `arch35` / `dav-3510`（二进制/源码兼容运行） |

## 算子约束限制

1. `self`、`src`、`output`（及反向 `grad_output`、`grad_self`、`grad_src`）必须具有相同 `dtype` 且位于同一 NPU 设备；`index` 必须为 `int64` 且位于同一 NPU 设备。
2. 维数满足 `self.ndim == src.ndim == index.ndim <= 8`；`ndim == 0` 时仅允许 `dim in {-1, 0}`；`ndim > 0` 时 `index.size(d) <= src.size(d)`，对 `d != axis` 有 `index.size(d) <= self.size(d)`，且有效索引满足 `0 <= index[p] < self.size(axis)`。
3. 整数类型（`uint8`/`int8`/`int16`/`int32`/`int64`）支持前向，不参与自动微分；一阶反向支持浮点类型（`float32`/`bfloat16`/`float16`/`float64`）且要求 `src.shape == index.shape`，`out=` 入口在开启梯度且输入需要梯度时按 PyTorch 契约报错。
4. 常规模式并行分块改变同组内乘法结合顺序，结果满足生态算子混合容差标准；确定性模式（`torch.use_deterministic_algorithms(True)`）因本方案不依赖原子指令，Path 1/2/3 在固定输入与分块下天然具备逐次运行确定性（可按 PyTorch 2.10/torch_npu 契约验证）。

---

# 可维可测分析

## 精度标准与验收方案

| 验收维度 | 覆盖范围与测试工具 | 验收判据 | 标准来源 |
| --- | --- | --- | --- |
| 原生接口精度 | 官方 ATK 26.11.11：`accuracy_fixed_200.json`（固定 200）+ `accuracy.yaml` 现场随机 800（共 1000 条），`--pair cpu_npu` | 与独立 CPU FP64 Golden 比对；FP32 `2^-13`/cap `1e-2`、BF16 `2^-7`/cap `1e-1`、FP16 `2^-10`/cap `1e-1`、FP64 `2^-24`/cap `1e-10`，匹配率 $\ge 0.99$ 且最大有限误差 $\le \max(\text{cap}, 32\cdot\text{ULP})$；整数 EXACT；特殊值检查 NaN/Inf 位置、Inf 符号、`-0.0` 符号位；非法用例匹配预期异常 | 任务书 §3.2、混合容差标准 |
| Torch 接口前反向精度 | 官方 ATK 26.11.11：`torch_accuracy_fixed_200.json`（200）+ `torch_accuracy.yaml`（随机 800），`--surface torch --pair cpu_npu` | 同上精度判据，同时验收前向输出、`grad_self`、`grad_src`（联合求导 + 仅 `self` + 仅 `src`）、`out=` 求导拒绝、非原地输入只读保护、Dispatcher 表及 `torch_npu.profiler` 无 CPU 回退与无主机拷贝证据 | 任务书 §3.2、§3.5 |
| 专项回归 | ACC-001（分组门控乘积）、ACC-002（无零/单零/多零/`self=0` 零因子梯度）、ACC-003（三维非连续与特殊值）、非有限输入反向分类、非默认流与多流并发、原地叶子/视图错误契约 | 100% 通过并保留完整日志与证据 | 任务书 §2.1、§3.2、§3.5 |

## 性能标准与验收方案

- **用例集**：203 条冻结用例 `test_cases/official_performance.json`（含 200 条扩展 + P-001 / P-002 / P-003 代表用例），对标 `test_cases/performance/gpu_performance_Reduce_prod.csv`（PyTorch 2.10.0 `cu126` 原生 CUDA）。
- **采集口径**：通过配套 `performance/collect_npu.py`（预热 $\ge 10$ 次，有效采样 $\ge 30$ 次取中位数，单次调用内全部设备计算 kernel 求和），通过 `performance/compare_gpu_npu.py` 逐例比对输入 SHA256 与阶段完整性。
- **正式判据**：全部 203 条用例前向及 138 条可求导用例反向（共 341 阶段）均满足 `GPU Kernel 中位数 / NPU Kernel 中位数 >= 0.3`，且 `kernel_trace_status == "kernel"`；Event 耗时与前后向合计耗时单列参考。

## 内存标准与验收方案

- **全规模额外峰值**：在 `collect_npu.py` 独立内存子进程及 native 分配追踪下，以输入就绪为基线，要求 NPU 额外峰值 $\le \max(16\text{ MiB}, 1.5 \times \text{GPU 额外峰值})$。
- **超 500 MiB 专项（`MEM-001`）**：`src=[4194304, 16]`、`self=[262144, 16]`（物理 I/O = 1,088 MiB），同步提交两条路线实测证据：
  1. NPU 实际 HBM 总峰值 $\le 1.5 \times \text{GPU 峰值}$（含 PyTorch allocator 与 native 分配追踪）；
  2. 工作区路线：记录 `aclrtGetDeviceInfo(0, ACL_DEV_ATTR_L2_CACHE_SIZE, &val)` 原始查询值（实测 `134,217,728 B = 128 MiB`），验证算子工作区 $\le \min(112\text{ MiB}, 128\text{ MiB}) = 112\text{ MiB}$（本设计 `MEM-001` 工作区仅 `0~4 MiB`），并附片上执行证据与工作区上界公式。

## 兼容性分析

- **新算子兼容**：`aclSparseScatterReduce_prod` 为 `cann/ops-sparse` 新增公共接口，不修改现有算子符号与行为；新增的 `aclsparseTensorDescr_t` 采用独立结构体与魔数校验，对既有 `SpMat`/`DnVec`/`DnMat` 零影响。
- **Torch 注册兼容**：`PrivateUse1` 与 `AutogradPrivateUse1` 仅拦截 `reduce == "prod"`，其余归约类型无损透传原框架路径，确保后续与 `sum`/`mean`/`amax`/`amin` 同族任务合入 `op-plugin` 时平滑共处。
