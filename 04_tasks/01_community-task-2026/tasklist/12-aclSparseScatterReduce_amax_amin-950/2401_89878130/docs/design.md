# aclSparseScatterReduce_amax 与 aclSparseScatterReduce_amin 算子设计文档（Ascend 950）

| 文档项 | 内容 |
| --- | --- |
| 社区任务 | 12月社区任务-aclSparseScatterReduce_amax/aclSparseScatterReduce_amin算子开发（950） |
| 提交用户 | 2401_89878130 |
| 版本 / 日期 | v1.0 / 2026-12-09 |
| 需求依据 | 《aclSparseScatterReduce_amax 与 aclSparseScatterReduce_amin 算子开发（950）任务书》（SHA256 `2a5852bb49354cd55aaf84a7c22325d40cbf47a8b9e26d84ac76f4e8403ba4cb`）及随附 `test_cases/` |
| 目标工程 | [cann/ops-sparse](https://gitcode.com/cann/ops-sparse)（实现目录 `sparse/scatter_reduce/arch35/`、Torch 适配 `sparse/scatter_reduce/torch_extension/`、测试目录 `test/scatter_reduce/`）与 [Ascend/op-plugin](https://gitcode.com/Ascend/op-plugin) 注册对接 |
| 目标平台 | Ascend 950PR（主验收，实测设备 `Ascend950PR_9579`、`ACL_DEV_ATTR_L2_CACHE_SIZE = 134,217,728 B`）与 Ascend 950DT（兼容运行） |
| 公开导出接口 | `aclSparseScatterReduce_amax`、`aclSparseScatterReduce_amin`（配套统一 Tensor 描述符声明于 `include/cann_ops_sparse.h`），以及 ATen `PrivateUse1` 后端注册（`aten::scatter_reduce.two`、`aten::scatter_reduce.two_out`、`aten::scatter_reduce_.two`） |
| 源码分析基线 | `ops-sparse` `cf568b67061cc9d323d3438be697500448d76159` |
| 文档状态 | 设计评审稿；源码基线、Ascend KG 知识节点、950PR 头文件/设备属性及随包测试材料均已核实，以下方案与验证计划尚待实现与实机验收 |

# 需求背景（required）

## 需求来源

依据社区任务书《aclSparseScatterReduce_amax 与 aclSparseScatterReduce_amin 算子开发（950）任务书》，在昇腾 950（`arch35`，DAV-3510）平台上基于 `cann/ops-sparse` 开源工程，使用 C++、Ascend C 与 `torch_extension` / ATen 适配机制实现并导出 `aclSparseScatterReduce_amax` 与 `aclSparseScatterReduce_amin` 两个设备接口，完整对标 PyTorch 2.10 原生 `torch.scatter_reduce(..., reduce="amax"|"amin")`，覆盖函数式、`out=`、原地 `scatter_reduce_` 三类入口及浮点训练一阶反向，全部前向与反向计算均在 NPU 上执行且无 CPU 回退。

本文严格按照社区模板 [design_template.md](https://gitcode.com/cann/cann-competitions/blob/master/04_tasks/01_community-task-2026/resources/design_template.md) 编写，设计评审 PR 仅提交本文件至：

```text
04_tasks/01_community-task-2026/tasklist/12-aclSparseScatterReduce_amax_amin-950/2401_89878130/docs/design.md
```

## 背景介绍

### 算子功能与应用场景

分组最大值（`amax`）与分组最小值（`amin`）归约是图神经网络（GNN）邻居极值特征聚合、三维点云按体素/局部邻域提取代表特征、稀疏分段数据上下界统计等核心场景的基础原语。真实图结构与点云分布具有显著的不均衡特性（空分组、少量高频热点节点收到大量重复索引、多维非连续张量视图、并列极值），要求算子在保持精确数值与反向梯度分配语义的同时，在高冲突热点场景下具备低延迟与低内存峰值。

### 现有仓内实现与平台现状分析

在固定源码基线 `ops-sparse` `cf568b67061cc9d323d3438be697500448d76159`、Ascend KG（`scatter_min_950` / `AtomicExch` / `repo-knowledge`）及 950PR 实机环境（`Ascend950PR_9579`，CANN 9.1.0，PyTorch 2.10.0 + `torch_npu 2.10.0.post4`）中已核实的事实如下：

| 检查位置 | 已核实事实 | 本任务设计决策 |
| --- | --- | --- |
| `ops-sparse/include/cann_ops_sparse.h` | 已提供 `aclsparseHandle_t`、`aclsparseStatus_t`、`aclsparseDnVecDescr_t` / `aclsparseSpVecDescr_t` 等，尚无 N 维 Strided 通用 Tensor 描述符及 `aclSparseScatterReduce_amax/amin` 声明 | 在 `include/cann_ops_sparse.h` 新增不透明通用 `aclSparseTensorDescr_t` / `aclSparseConstTensorDescr_t`（含 `data/ndim/shape/stride/dtype/storageOffset/deviceId`）及 `aclSparseScatterReduce_amax`、`aclSparseScatterReduce_amin` 导出声明 |
| `ops-sparse/sparse/scatter/arch35/` | 已有基于 Ascend 950 SIMT 混合编译模型（`__simt_vf__` + `asc_vf_call`，`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`）的 1-D `aclsparseScatter` 参考骨架 | 沿用 `ops-sparse` 仓内已验证的 `arch35` SIMT 编译、Host 校验、`clear-then-launch-then-peek` 异步下发与独立 `*_kernel.h` 规范，避免引入不兼容的纯 SIMT 编译开关 |
| `ops-sparse/torch_extension/cann_ops_sparse/` | 已提供公共 `AclSparseContext`（`DeviceGuard`、`getCurrentNPUStream`、按 `(device, stream)` 缓存 handle、`RecordTensors`、`AclSparseWorkspace`）与 `OpBuilder` JIT 机制 | 在 `sparse/scatter_reduce/torch_extension/` 复用 `aclsparse_common.h` 与 `OpBuilder`，提供独立可加载的 `PrivateUse1` ATen 注册，覆盖 `two` / `two_out` / `_.two` 三个 schema |
| `torch_npu` 2.10 分发表实测 | `aten::scatter_reduce.two`、`two_out`、`_.two` 均未注册 `PrivateUse1` 内核，调用时触发 `npu_cpu_fallback` 回退到 CPU；`AutogradPrivateUse1` 已由 PyTorch 注册；反向依赖的 `scatter_add_`、`gather.out`、`eq.Tensor`、`div.Tensor` 已注册 `PrivateUse1` | 显式注册三个前向 ATen schema 至 `PrivateUse1` 消除前向 CPU 回退；对一阶反向实测校验无 CPU 回退并对比原生 Autograd 与专用 NPU 融合反向内核的性能/内存开销，择优保障 203 例性能与内存全面达标 |
| CANN 9.1.0 SIMT 原子原语头文件 | `simt_api/cpp/kernel_simt_atomic_intf.h` 与 `device_atomic_functions.h` 在 `__NPU_ARCH__ == 3510` 下提供 `__ubuf__` 与 `__gm__` 上的 `AscendC::Simt::AtomicCas`/`AtomicMax`/`AtomicMin`/`AtomicAdd`/`AtomicExch`（支持 32-bit/64-bit） | 片上 UB 与 GM 均使用官方 SIMT 原子原语；对 `fp32/fp64` 用 32/64-bit CAS 实现 IEEE NaN 传播与 `-0.0 < +0.0` 全序比较；对 `bf16/fp16/int16/int8/uint8/bool` 用 32-bit 字对齐掩码 CAS（与 KG `scatter_min_950` 验证模式一致）；对 `int32/int64` 使用原生 `AtomicMax`/`AtomicMin` + 早退预读 |
| 实机 950PR 设备属性 | `aclrtGetDeviceInfo` 实测 `Ascend950PR_9579`：`AICORE_CORE_NUM = 28`，`VECTOR_CORE_NUM = 56`，`UBUF_PER_VECTOR_CORE = 221,184 B`（216 KiB），`L2_CACHE_SIZE = 134,217,728 B`（128 MiB），`TOTAL_GLOBAL_MEM_SIZE = 132,238,016,512 B` | 运行时动态调用 `GetAivCoreCount()` 与 `GetUbSize()` 计算分核与 UB 预算（严禁硬编码核数）；片上 UB 私有化路径可稳定覆盖 `self_dim <= 4096`（全 203 条性能用例）乃至更大维度，且前向常规工作区为 0 B（远低于 `min(112 MiB, L2)` 上界） |

# 需求分析（required）

## 需求描述

在昇腾 950PR / 950DT 上完成 `aclSparseScatterReduce_amax` 与 `aclSparseScatterReduce_amin` 设备接口、Ascend C SIMT 核函数、Torch ATen 适配及浮点训练一阶反向的全链路交付：

1. **真实导出双设备接口**：在 `libops_sparse.so` 中真实导出 `aclSparseScatterReduce_amax` 与 `aclSparseScatterReduce_amin`，使用统一 Tensor 描述符、公共 ABI、标准 `aclsparseStatus_t` 错误码，严格绑定 `handle` 关联的 device 与 stream，异步非阻塞下发。
2. **原生 Torch 注册与三入口语义**：注册 `aten::scatter_reduce.two`（函数式）、`aten::scatter_reduce.two_out`（`out=`）、`aten::scatter_reduce_.two`（原地），将 `reduce="amax"` / `"amin"` 分别路由至对应设备接口，完整遵守 `out=` 的 resize/stride/重叠检查与 autograd 拒绝契约、原地版本计数与叶子限制、以及确定性模式语义。
3. **完整支持范围（冻结 PyTorch 2.10 CPU 契约）**：覆盖 `float32`、`bfloat16`、`float16`、`float64`、`int8`、`uint8`、`int16`、`int32`、`int64`、`bool` 共 10 种合法 value dtype 与 `int64`/`int32` 两种合法 index dtype；显式拒绝 `complex64`/`complex128` 及非法 index dtype；支持 0-D 标量至高维（≥ 4D）、正负 `dim`、空张量/空索引/空分组、重复索引与热点长尾、`index.size(d) <= src.size(d)` 切片寻址及任意合法非连续 strided 视图。
4. **浮点一阶反向与并列极值锚点**：支持 `src.shape == index.shape` 下浮点输入的 `grad_self`、`grad_src` 独立/联合求导，严格对齐 PyTorch `v2.10.0` `FunctionsManual.cpp:6754-6772`，确保 `self=[2]`、`src=[2,2]`、`index=[0,0]`、`include_self=False`、上游梯度为 `1` 时产出 `grad_self=[0]`、`grad_src=[1/3, 1/3]`。
5. **精度、性能与内存验收达标**：通过官方 ATK 原生与 Torch 双套件各 200 固定 + 800 随机用例；203 条冻结性能用例逐例满足 `GPU Kernel 中位数 / NPU Kernel 中位数 >= 0.3`；所有规模满足 HBM 额外峰值 `<= max(16 MiB, 1.5 * GPU 额外峰值)`，且 >500 MiB 专项满足总峰值 `<= 1.5 * GPU` 与工作区 `<= min(112 MiB, L2)` 双重约束。

## 需求拆解

| 编号 | 需求项 | 设计落点 | 验收方式 |
| --- | --- | --- | --- |
| R01 | 真实导出 `aclSparseScatterReduce_amax` 与 `aclSparseScatterReduce_amin` 及统一 Tensor 描述符 ABI | `include/cann_ops_sparse.h`、`sparse/common/aclsparse_descr.*`、`sparse/scatter_reduce/arch35/` | 符号表检查、原生 C++/Python 适配器直接调用 |
| R02 | 完整覆盖 PyTorch 2.10 10 种合法 value dtype、2 种 index dtype 与不支持组合精确报错 | Host 分层参数校验 + 模板化 SIMT 内核 | 冻结支持情况表回归、非法用例断言 |
| R03 | 完整支持 `include_self=True/False`、正负轴、0-D 标量、空输入、高维非连续视图及 `index.size(d) <= src.size(d)` | 通用 N-D 坐标映射 + 轴折叠 + 零工作区 `ResetHit` / UB 位图 | ATK 原生/Torch 固定 200 + 随机 800 用例 |
| R04 | 精确处理 `NaN`、`+Inf`/`-Inf`、`-0.0/+0.0` 及确定性执行 | IEEE NaN 传播 + 有符号零全序比较 CAS（结果与线程调度顺序无关） | 特殊值分类统计与可重复性验证 |
| R05 | 注册 `aten::scatter_reduce.two` / `two_out` / `_.two` 至 `PrivateUse1`，消除前向 CPU 回退 | `sparse/scatter_reduce/torch_extension/`（`scatter_reduce.py` + `csrc/scatter_reduce.cpp`） | `_dispatch_dump_table`、`torch_npu.profiler` 无 H2D/D2H 回退证据 |
| R06 | 函数式、`out=` 与原地契约（返回对象身份、只读保护、重叠校验、版本计数、`out=` 梯度拒绝） | Torch C++ wrapper 校验与原地别名处理 | ACC-001/002/003 及 `scatter.py` 元数据与保护区校验 |
| R07 | 浮点训练一阶反向（仅 `self`、仅 `src`、联合求导）与并列极值锚点 `grad_src=[1/3, 1/3]` | 核验 PyTorch Autograd NPU 路径并配套专用 NPU 融合反向内核 | `case_index=24..31` 专项、全量 ATK Torch 套件、profiler 证据 |
| R08 | 203 条性能用例前向与反向逐例满足 `GPU Kernel / NPU Kernel >= 0.3` | UB 私有化单核单发射快路径 + 早退预读 + 融合反向内核 | `collect_npu.py` + `compare_gpu_npu.py`（warmup ≥ 10，repeat ≥ 30 中位数） |
| R09 | 全规模 HBM 额外峰值达标与 >500 MiB 内存专项 | 前向 0 B 常规工作区（仅重叠别名暂存）；反向消除冗余中间张量 | `collect_npu.py --memory-only` + native 分配追踪 + `ACL_DEV_ATTR_L2_CACHE_SIZE` 实测 |
| R10 | 异步多流隔离与资源无泄漏 | 绑定 `handle->stream`、`RecordTensors`、禁止 Host 隐式同步 | 非默认流、多流并发与循环创建释放验证 |

# 详细设计（required）

## 算子分析

### 数学公式与语义

设 `self` 形状为 $(D_0, \dots, D_{r-1})$，`index` 形状为 $(I_0, \dots, I_{r-1})$，`src` 形状为 $(S_0, \dots, S_{r-1})$，归约轴 `dim` 归一化为 $k = \text{dim} \bmod r$（0-D 标量时 $r = 0$，有效位置仅有唯一标量位）。要求对所有轴 $d$ 有 $I_d \le S_d$，对所有 $d \ne k$ 有 $I_d \le D_d$，且对任意合法坐标 $p \in \prod_{d=0}^{r-1} [0, I_d)$ 有 $0 \le \text{index}[p] < D_k$。

定义位置映射 $q(p)$ 满足 $q(p)_k = \text{index}[p]$ 且对所有 $d \ne k$ 有 $q(p)_d = p_d$，目标位置 $q$ 的命中源集合为 $S(q) = \{p \mid q(p) = q\}$。令二元归约 $R \in \{\max, \min\}$，输出满足：

$$
\text{output}[q] =
\begin{cases}
\text{self}[q], & S(q) = \emptyset \\
\displaystyle R_{p \in S(q)}(\text{src}[p]), & S(q) \neq \emptyset \land \text{include\_self} = \text{False} \\
\displaystyle R\bigl(\text{self}[q],\, R_{p \in S(q)}(\text{src}[p])\bigr), & S(q) \neq \emptyset \land \text{include\_self} = \text{True}
\end{cases}
$$

### 一阶反向数学公式（对齐 PyTorch 2.10.0）

当 `src.shape == index.shape` 且张量为浮点类型时，设前向结果为 $Y = \text{output}$，上游梯度为 $G = \text{grad\_output}$，严格按 PyTorch `v2.10.0` `FunctionsManual.cpp:6754-6772` 定义：

1. 构造相等掩码：$M_{\text{self}}[q] = \mathbb{I}(\text{self}[q] == Y[q])$，$M_{\text{src}}[p] = \mathbb{I}(\text{src}[p] == Y[q(p)])$。
2. 构造并列极值计数分母（**即使 `include_self=False`，与极值相等的 `self[q]` 仍计入分母**）：
   $$
   C[q] = M_{\text{self}}[q] + \sum_{p \in S(q)} M_{\text{src}}[p]
   $$
3. 分摊上游梯度并生成输入梯度（未需求导的输入跳过对应计算与分配）：
   $$
   \text{distributed}[q] = \frac{G[q]}{C[q]}
   $$
   $$
   \text{grad\_src}[p] = M_{\text{src}}[p] \cdot \text{distributed}[q(p)]
   $$
   $$
   \text{grad\_self}[q] =
   \begin{cases}
   0, & \neg \text{include\_self} \land S(q) \neq \emptyset \\
   M_{\text{self}}[q] \cdot \text{distributed}[q], & \text{otherwise}
   \end{cases}
   $$

核对并列极值锚点：`self=[2]`、`src=[2,2]`、`index=[0,0]`、`include_self=False`、$G=[1]$：前向 $Y=[2]$，$M_{\text{self}}=[1]$，$M_{\text{src}}=[1,1]$，故 $C[0] = 1 + 2 = 3$，$\text{distributed}[0] = 1/3$，$\text{grad\_src} = [1/3, 1/3]$，因 `include_self=False` 且 $S(0) \neq \emptyset$，将 $\text{grad\_self}[0]$ 置 $0$，与任务书冻结要求完全一致。

### 特殊值与确定性规则

在 `amax` / `amin` 比较算子中定义带 NaN 传播与符号零全序的确定性比较规则（对齐 `np.maximum` / `np.minimum` 与 PyTorch 2.10 CPU 行为）：

- **NaN 传播**：若当前值或候选值任一为 NaN，结果必为 NaN（一旦槽位成为 NaN，不再被任何有限值或 Inf 覆盖）；不比较 NaN 内部 payload 与符号位。
- **Inf 规则**：`+Inf` 为非 NaN 最大值，`-Inf` 为非 NaN 最小值，完整保留 Inf 位置与符号。
- **有符号零规则**：当两数数值均为 0 时，定义 `-0.0 < +0.0`，故 `amax(-0.0, +0.0) = +0.0`、`amin(-0.0, +0.0) = -0.0`。
- **确定性保证**：在上述全序 + NaN 吸收元规则下，二元运算 $R$ 严格满足交换律与结合律，因此无论多核/多线程归约顺序如何，前向结果严格按位确定，天然兼容 `torch.use_deterministic_algorithms(True)`。

### 冻结 PyTorch 2.10 支持情况表

基于 PyTorch `2.10.0` CPU 实测结果冻结以下支持矩阵，设备实现与 Torch 适配逐项保持一致：

| 维度 | 支持范围 | 不支持项及错误行为 |
| --- | --- | --- |
| Value dtype | `float32`、`bfloat16`、`float16`、`float64`、`int8`、`uint8`、`int16`、`int32`、`int64`、`bool` | `complex64`、`complex128` 及其他未支持类型返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED` / `NotImplementedError`（或 `RuntimeError`） |
| Index dtype | `int64`、`int32` | `int16`、`int8`、`uint8`、浮点、bool 等拒绝（错误信息含 `index` 与 `dtype`） |
| 维度 / 标量 | 0-D 标量至高维 N-D（支持 ≥ 4D，最大维数受设备元数据与框架上限约束，默认支持至 16-D） | `dim` 越界拒绝（`dimension out of range`）；`self/index/src` 维数不一致拒绝 |
| 布局与形状 | 连续、合法非连续 strided 视图（含保护区 padding）；空 `index` / 空 `self`；`index.size(d) <= src.size(d)` 与 `d != dim` 时 `index.size(d) <= self.size(d)` | 形状违反约束、dtype 不一致、跨设备、非法重叠别名显式拒绝 |
| 入口与反向 | 函数式、`out=`、原地 `scatter_reduce_`；浮点合法输入且 `src.shape == index.shape` 支持一阶反向 | `out=` 在启用梯度且输入 `requires_grad=True` 时抛出含 `autograd` / `requires_grad` 的 `RuntimeError`；叶子张量原地修改遵循 PyTorch 规则 |
| 确定性模式 | `torch.use_deterministic_algorithms(True)` 下直接支持（结果与线程调度无关） | 无拒绝需求 |

## 算子实现

### 公开 C 接口与统一 Tensor 描述符设计

在 `include/cann_ops_sparse.h` 中新增通用 Strided Tensor 描述符及两个真实导出的设备接口（沿用 `ops-sparse` 不透明描述符 + 魔数签名校验风格）：

```c
// 通用 N 维 Strided Tensor 描述符（不透明结构体）
struct aclSparseTensorDescr;
typedef struct aclSparseTensorDescr* aclSparseTensorDescr_t;
typedef struct aclSparseTensorDescr const* aclSparseConstTensorDescr_t;

aclsparseStatus_t aclSparseCreateTensorDescr(
    aclSparseTensorDescr_t* descr,
    int32_t ndim,
    const int64_t* shape,
    const int64_t* stride,
    aclDataType dataType,
    void* data,
    int64_t storageOffset,
    int32_t deviceId);

aclsparseStatus_t aclSparseCreateConstTensorDescr(
    aclSparseConstTensorDescr_t* descr,
    int32_t ndim,
    const int64_t* shape,
    const int64_t* stride,
    aclDataType dataType,
    const void* data,
    int64_t storageOffset,
    int32_t deviceId);

aclsparseStatus_t aclSparseDestroyTensorDescr(aclSparseConstTensorDescr_t descr);

// 正式导出的两个设备归约接口
aclsparseStatus_t aclSparseScatterReduce_amax(
    aclsparseHandle_t handle,
    aclSparseConstTensorDescr_t self,
    int64_t dim,
    aclSparseConstTensorDescr_t index,
    aclSparseConstTensorDescr_t src,
    bool include_self,
    aclSparseTensorDescr_t output);

aclsparseStatus_t aclSparseScatterReduce_amin(
    aclsparseHandle_t handle,
    aclSparseConstTensorDescr_t self,
    int64_t dim,
    aclSparseConstTensorDescr_t index,
    aclSparseConstTensorDescr_t src,
    bool include_self,
    aclSparseTensorDescr_t output);

// 配套 workspace 查询与可选外置工作区扩展入口（常规无重叠路径返回 0 B）
aclsparseStatus_t aclSparseScatterReduce_getWorkspaceSize(
    aclsparseHandle_t handle,
    aclSparseConstTensorDescr_t self,
    int64_t dim,
    aclSparseConstTensorDescr_t index,
    aclSparseConstTensorDescr_t src,
    bool include_self,
    aclSparseConstTensorDescr_t output,
    size_t* workspaceSize);
```

同时预留内部/扩展一阶反向设备入口 `aclSparseScatterReduceBackward_amax` 与 `aclSparseScatterReduceBackward_amin`，用于在性能或内存剖析显示原生组合反向存在瓶颈时以单核融合方式提供一阶反向加速。

### 参数说明与异常校验顺序

Host 侧入口按严格确定顺序逐层校验，所有非法输入均在发射任何设备核函数之前短路返回：

| 顺序 | 校验项 | 失败返回状态码 / 异常 |
| --- | --- | --- |
| 1 | `handle` 非空且签名合法（`kAclSparseHandleSignature`），`handle->stream` 非空 | `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` / `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 2 | `self`、`index`、`src`、`output` 描述符非空且签名等于 `kTensorDescrSignature` | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 3 | 四者 `deviceId` 一致且为合法 NPU 设备 | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 4 | `self.dtype` 属于 10 种合法 value dtype；`src.dtype == self.dtype` 且 `output.dtype == self.dtype` | 不支持 dtype 返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`；dtype 不匹配返回 `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 5 | `index.dtype` 为 `ACL_INT64` 或 `ACL_INT32` | `ACL_SPARSE_STATUS_INVALID_VALUE`（或 `NOT_SUPPORTED`） |
| 6 | 维数一致：`self.ndim == index.ndim == src.ndim == output.ndim`，且 `0 <= ndim <= kMaxTensorRank` | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 7 | `dim` 范围合法：0-D 时允许 `dim in {0, -1}`；N-D 时要求 `-ndim <= dim < ndim` | `ACL_SPARSE_STATUS_INVALID_VALUE`（Torch 层报 `IndexError: Dimension out of range`） |
| 8 | 形状约束：`output.shape == self.shape`；各轴非负；$\forall d, I_d \le S_d$；$\forall d \ne k, I_d \le D_d$；非空时数据指针非空 | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 9 | 内存重叠/别名校验：拒绝 `output` 内部自重叠；允许 `output` 与 `self` 完全相同布局的原地别名，拒绝 `output` 与 `self` 的非完整部分重叠；若 `output` 与 `src` 或 `index` 存在存储重叠则走安全临时缓冲或拒绝非法重叠 | `ACL_SPARSE_STATUS_INVALID_VALUE`（Torch 层 `at::assert_no_internal_overlap` / `assert_no_overlap`） |
| 10 | 索引范围与空张量处理：`self.numel() == 0` 直接返回成功；`index.numel() == 0` 仅在非原地时执行 `self -> output` 拷贝；非空索引在设备执行前或按契约检查 `0 <= index[p] < self.size(dim)`（Torch 层提供版本缓存/设备检查保障越界明确报错） | 越界报错 / 正常短路返回 `ACL_SPARSE_STATUS_SUCCESS` |

### 工程目录规划

遵循 `ops-sparse` 仓目录结构与 `torch_extension_guidelines.md`：

```text
ops-sparse/
├── include/
│   └── cann_ops_sparse.h                        # TensorDescr 与 aclSparseScatterReduce_{amax,amin} 声明
├── sparse/common/
│   ├── aclsparse_descr_internal.h               # aclSparseTensorDescr 内部结构与签名
│   └── aclsparse_descr.cpp                      # Create/Destroy TensorDescr 实现
├── sparse/scatter_reduce/
│   ├── README.md / README_en.md                 # 算子文档（含产品支持表与约束）
│   ├── arch35/
│   │   ├── scatter_reduce.h                     # 内部辅助与枚举定义
│   │   ├── scatter_reduce_tiling_data.h         # 固定大小 POD TilingData（无变长/按核数组）
│   │   ├── scatter_reduce_host.cpp              # 参数校验、轴折叠、物理路径分派与异步 launch
│   │   ├── scatter_reduce_kernel.h              # kernel_do 声明（GM_ADDR + extern "C"）
│   │   └── scatter_reduce_kernel.cpp            # Ascend 950 SIMT 多路径前向与融合反向核函数
│   └── torch_extension/
│       ├── __init__.py                          # 自动发现入口
│       ├── scatter_reduce.py                    # PrivateUse1 ATen 注册（two / two_out / _.two）
│       └── csrc/
│           └── scatter_reduce.cpp               # at::Tensor <-> aclSparseTensorDescr 桥接与反向接入
└── test/scatter_reduce/
    ├── CMakeLists.txt
    └── ...                                      # 原生适配器、C++ UT 与 ATK 验收对接
```

### 实现方案

#### 3.2.1 Host 侧设计

##### 1. 维度归一化与轴折叠

对于任意 $r$ 维（含非连续 strided 视图）张量，沿归约轴 $k$ 将坐标空间拆分为「外部维组」「归约轴 $k$」「内部维组」：
- 当归约轴两侧的所有轴在 `self`/`src`/`index`/`output` 上均满足单步长可合并条件（例如所有 2-D、3-D 连续及尾维带步长 `layout="strided"` 视图，含全部 203 条性能用例与 3 个代表场景）时，直接折叠为规则的 3-D 视图 `(outer, dim_size, inner)` 及其 3 组步长，完全消除高维整除取模开销；
- 当存在跨多轴的非连续步长、转置或 $r > 3$ 且无法折叠为 3-D 时，进入通用 N-D 步长解码分支（使用定长小元数据结构体传递各维 shape/stride，维度上限 `kMaxRank = 16`，完全遵守 R4 规则，不按核数定义数组）。

##### 2. 动态硬件查询与分核策略

严格遵循仓规 R2，运行时通过 `GetAivCoreCount()`（950PR 实测 56 核）与 `GetUbSize()`（950PR 实测 221,184 B）动态决定核心数与 UB 预算，禁止写死核数常量。

基于输入物理特征（绝不按 case ID 特判）自动选择三条执行路径：

| 路径 | 物理触发条件 | 发射次数 | HBM Workspace | 适用场景与收益 |
| --- | --- | --- | --- | --- |
| **Path 0：退化/标量快路** | `self.numel() == 0`、`index.numel() == 0` 或 `ndim == 0` | 0 或 1 | 0 B | 空张量免发射或单次 strided copy；0-D 标量单线程完成 |
| **Path 1：UB 私有化单核单发射快路径（主力性能路径）** | 可折叠为 3-D（`outer, dim, inner`）、无 `output` 与 `src/index` 别名，且单 slice 所需片上缓冲 `self_dim * slotBytes + ceil(self_dim/32)*4 <= ubBudget`（在 216 KiB UB 下覆盖 `self_dim <= 32768` 的全部 FP32/BF16/FP16/INT32 规模，完整覆盖全部 203 条性能用例） | **1 次** | **0 B** | 将 `self_dim` 归约槽与 `hit` 位图常驻片上 UB；**彻底消除 GM 原子争用**，攻克 `P-002`（`long_tail` 32K 线程竞争单点）、`P-001`、`P-003` 与所有小中规模用例 |
| **Path 2：通用零工作区 GM 原子路径** | 超大 `self_dim`（超出 UB 容量，如 `MEM-001` `self_dim=262144`）或无法折叠的任意高维非连续视图 | 1–3 次（inplace+`include_self=True` 仅 1 次；非原地含 1 次 strided copy；`include_self=False` 含 1 次幂等 `ResetHit`） | **0 B**（仅 `output` 与 `src`/`index` 存在重叠时暂存 `src`） | 覆盖全部 10 种 dtype、0-D~16-D 任意步长与超大规模；通过早退预读消除热点 CAS 争用 |

##### 3. TilingData 规划与异步发射

`ScatterReduceTilingData` 为固定大小 POD 结构体，包含 `pathMode`、`reduceMode`（0=amax, 1=amin）、`dtypeCode`、`idxDtypeCode`、`includeSelf`、`numBlocks`、`threadsPerBlock`、`outerSize`、`innerSize`、`selfDim`、`srcDim`、`idxDim`、`rank`、各张量步长与存储偏移量及总元素数，按 `const ScatterReduceTilingData &` 传入 `*_kernel_do`，Kernel 侧按值接收，绝不通过 `aclrtMalloc` + `aclrtMemcpy(H2D)` 传 Tiling；发射前后严格遵循 `clear-then-launch-then-peek`（`aclrtGetLastError` → launch → `aclrtPeekAtLastError`），禁止在 Host 侧调用 `aclrtSynchronizeStream`。

#### 3.2.2 Kernel 侧设计

全部计算核函数采用 Ascend 950 AIV-Only + SIMT 混合编程模型（`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)` + `__simt_vf__` + `asc_vf_call`），按 `blockDim = 512`（小任务自适应缩减为 128/256）组织 SIMT 线程块。

##### 1. 精确 IEEE 浮点比较与原子更新原语

在 `__simt_vf__` 设备辅助函数中实现统一、无分支误判的确定性归约更新：

- **FP32 精确归约（UB / GM 通用）**：
  - 将 `float` 按位重解释为 `uint32_t`，比较器 `IsBetterFloat<isMax>(cand, cur)` 严格实现：
    1. 若 `cur` 已是 NaN → 返回 `false`（直接跳过原子操作，保持 NaN）；
    2. 若 `cand` 是 NaN → 返回 `true`（用 NaN 覆盖）；
    3. 常规比较：`isMax ? (cand > cur) : (cand < cur)`；
    4. 若 `cand == cur` 且均为 0：按符号位判定 `isMax ? (!sign(cand) && sign(cur)) : (sign(cand) && !sign(cur))`。
  - **早退预读（Early-Reject Before CAS）**：先普通加载 `oldBits = *addr`；若 `!IsBetterFloat(cand, old)` 直接 `return`，彻底避免在 `long_tail`、`ties`、`zeros` 场景产生无效总线原子锁竞争；仅当需要更新时进入 `AscendC::Simt::AtomicCas(addr, oldBits, newBits)` 重试循环直至成功或发现更新后的 `oldBits` 不再需要更新。
- **FP64 精确归约**：同构使用 64-bit `uint64_t` + `AscendC::Simt::AtomicCas(__gm__ uint64_t*, ...)` 与早退预读。
- **BF16 / FP16 / INT16 / INT8 / UINT8 / BOOL 子字归约**：
  - 在 **Path 1（UB 私有化）** 中，BF16/FP16 在 UB 中以 32-bit 槽位（`uint32_t` 存 FP32 或直接 32-bit 槽）执行无伪共享的快速 UB 原子归约，写回 GM 时再按原始 16-bit 精度无损写回（因 `amax/amin` 只从输入集合中选原值，BF16/FP16 转 FP32 比较再转回原 dtype 完全按位无损，且消除了 16-bit 同字相邻元素 CAS 伪冲突！）。
  - 在 **Path 2（GM 原子）** 中，按 4 字节对齐地址 `alignedAddr = addr & ~3` 定位所属 32-bit word 与字节/半字偏移，先读 32-bit word 解包目标子字并执行早退预读，仅当确需更新时使用 `AscendC::Simt::AtomicCas(__gm__ uint32_t*, oldWord, newWord)` 原子替换对应位段（与 Ascend KG `scatter_min_950.md` R-002/R-003 验证模式完全一致）。
- **INT32 / INT64 整数归约**：先早退预读比较，仅当候选值更优时调用原生 `AscendC::Simt::AtomicMax` / `AtomicMin`（支持 `__ubuf__` 与 `__gm__`）。

##### 2. Path 1：UB 私有化单核单发射核函数

将所有独立切片 `sliceIdx in [0, outerSize * innerSize)` 均匀分配给 `numBlocks = min(aivCoreNum, numSlices)` 个 AIV 核心（每个核心网格步进处理 `sliceIdx = blockIdx, blockIdx + gridDim, ...`）：

1. **UB 布局**：通过 `TPipe` / `TBuf<TPosition::VECCALC>` 分配局部 UB 缓冲（遵守 R3，`TPipe` 为核函数栈局部变量，不作为成员变量），切分为 `ubVal[selfDim]`（32-bit 槽位）与 `ubHit[ceil(selfDim / 32)]`（仅 `include_self == False` 时使用）。
2. **阶段 A（片上初始化）**：
   - `include_self == True`：512 个 SIMT 线程并行从 GM 搬入 `self` 当前切片至 `ubVal[0..selfDim-1]`；
   - `include_self == False`：512 个 SIMT 线程并行将 `ubVal` 置为归约单位元（`amax` 为 `-Inf`/最小值，`amin` 为 `+Inf`/最大值），并将 `ubHit` 清零；
   - 执行 `AscendC::Simt::ThreadBarrier()`（块内同步）。
3. **阶段 B（片上无锁争用归约）**：
   - 512 个 SIMT 线程网格步进扫描 `i in [0, idxDim)`，读取 `dstIdx = index[o, i, c]` 与 `val = src[o, i, c]`；
   - 对有效 `0 <= dstIdx < selfDim`：若 `include_self == False`，原子置位 `ubHit[dstIdx >> 5] |= (1U << (dstIdx & 31))`（可先读位若已置 1 则跳过原子 OR，消除热点写入！）；随后在 `ubVal[dstIdx]` 上执行带早退预读的 UB 原子更新；
   - 执行块内同步。
4. **阶段 C（单次写回 GM）**：
   - `include_self == True`：512 线程将 `ubVal[0..selfDim-1]` 直接写回 `output[o, :, c]`；
   - `include_self == False`：512 线程检查 `ubHit` 位，命中位置写 `ubVal[j]`，未命中位置若非原地则写 `self[o, j, c]`，原地模式未命中位置不写（零冗余写流量）。

##### 3. Path 2：通用零 Workspace GM 原子核函数

当 `self_dim` 超过 UB 预算或张量为无法折叠的高维 strided 视图时执行：
1. **StridedCopyKernel**（仅当 `output` 非原地别名 `self`）：按 `self.numel()` 网格步进将 `self` 按各自步长拷贝至 `output`；
2. **ResetHitKernel**（仅当 `!include_self && index.numel() > 0`）：按 `index.numel()` 网格步进将所有命中槽位 `output[q(p)]` 写为归约单位元（幂等无锁，未命中槽位保持 `self` 原值，**0 B 额外工作区**）；
3. **ScatterReduceGmKernel**（`index.numel() > 0`）：按 `index.numel()` 网格步进读取 `index[p]` 与 `src[p]`，对 `output[q(p)]` 执行早退预读 + 精确 GM 原子归约。

#### 3.2.3 Torch 适配与一阶反向设计

1. **ATen 注册与分发**：
   - 在 `sparse/scatter_reduce/torch_extension/scatter_reduce.py` 中通过 `torch.library.impl` 注册 `aten::scatter_reduce.two`、`aten::scatter_reduce.two_out`、`aten::scatter_reduce_.two` 至 `PrivateUse1`；同时提供 `AutogradPrivateUse1` 接入能力（按实测决定复用 PyTorch 原生 Autograd 反向或启用专用 NPU 融合反向内核）。
   - 对于 `reduce == "amax"` 路由至 `aclSparseScatterReduce_amax`，`reduce == "amin"` 路由至 `aclSparseScatterReduce_amin`；其他 `reduce`（如 `sum`/`prod`/`mean`）在独立运行模式下按框架语义透传或报错，待合入主仓公共注册框架时按目标分支统一分发。
   - C++ wrapper（`csrc/scatter_reduce.cpp`）复用 `cann_ops_sparse::RunAclSparse`、`AclSparseContext`（`OptionalDeviceGuard`、`getCurrentNPUStream`、按 `(device, stream)` 缓存 handle、`RecordTensors`），对 `out=` 入口严格执行 `resize_`（遵循非重叠与 stride 契约）、别名校验以及启用梯度且输入 `requires_grad=True` 时的 `RuntimeError` 拒绝。
2. **一阶反向策略与专用融合反向核设计**：
   - 第一阶段接入前向 `PrivateUse1` 后，立即在 950PR 上用 `torch_npu.profiler` 验证 PyTorch 2.10 原生 Autograd `scatter_reduce_backward` 的完整设备路径（验证无 CPU 回退及精度通过 `case_index=24..31`）。
   - 同时设计专用 **NPU 融合反向内核（`aclSparseScatterReduceBackward_{amax,amin}`）**，在实测发现原生多小核反向（10+ kernel 启动与多份中间张量分配）无法满足 203 例 `GPU/NPU >= 0.3`（最低 GPU 反向仅 `27.39 us`）或 >500 MiB 内存额外峰值要求时启用：
     - **UB 私有化单核反向路径（覆盖全部 203 条性能用例）**：每 AIV 核处理切片 `(o, c)`，在 UB 中维护 `ubCount[selfDim]`（初值 `int(self[j] == out[j])`）与 `ubHit` 位图，512 线程第一遍遍历 `src`/`index` 累加 `ubCount[idx] += (src[i] == out[idx])` 并记录 `ubHit`，同步后直接计算 `distributed[j] = grad_out[j] / ubCount[j]` 写出 `grad_self`（若 `needs_self_grad`，且 `!include_self && hit` 时清零），再单遍遍历 `src`/`index` 写出 `grad_src`（若 `needs_src_grad`）。**1 次 kernel 启动、0 B 额外 HBM 工作区、严格复现 PyTorch 2.10 `FunctionsManual.cpp:6754-6772` 计数与清零公式**。
     - **大 `self_dim` 通用反向路径（如 `MEM-001`）**：仅需 `self_dim * inner * 4 B` 计数组（对 `MEM-001` `self=[262144, 16]` 仅 `16 MiB`，远小于 112 MiB 上界）+ 极小 hit 位图（`512 KiB`），避免构造全尺寸 `src` 大小的中间掩码张量，显著降低 HBM 峰值。

## 支持硬件

| 支持的芯片版本 | 涉及勾选 | 说明 |
| --- | --- | --- |
| Ascend 950PR（DAV-3510，`arch35`） | √ | 正式功能、精度、性能与内存主验收平台（实测 `Ascend950PR_9579`，`L2 = 134,217,728 B`） |
| Ascend 950DT（DAV-3510，`arch35`） | √ | 同架构兼容运行 |

## 算子约束限制

1. 正式导出接口名称固定为 `aclSparseScatterReduce_amax` 与 `aclSparseScatterReduce_amin`，仅面向 Ascend 950（`arch35`）构建与执行。
2. Value dtype 支持 PyTorch 2.10 冻结集合（`float32`、`bfloat16`、`float16`、`float64`、`int8`、`uint8`、`int16`、`int32`、`int64`、`bool`），拒绝复数类型；`index` 支持 `int64` 与 `int32`。
3. 所有输入输出张量须位于同一 NPU 设备；`self`、`index`、`src`、`output` 维数相同，`output.shape == self.shape`，`index.size(d) <= src.size(d)` 且对 `d != dim` 有 `index.size(d) <= self.size(d)`，`index` 值位于 `[0, self.size(dim))`。
4. 一阶反向仅适用于合法浮点输入且 `src.shape == index.shape`；`out=` 入口仅用于前向，启用梯度且输入需要梯度时按 PyTorch 规则拒绝。
5. `output` 存在内部自重叠或与 `self` 发生非完整部分重叠时明确拒绝；原地操作严格遵守 PyTorch 叶子张量与版本计数约束。

# 可维可测分析

## 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度标准 | 在 950PR 上通过官方 ATK（`atk case` / `atk task`）运行原生与 Torch 两套独立套件（各 200 固定 + 800 随机，含 ACC-001/002/003、并列极值锚点 `case_index=24..31`、特殊值与非法参数），与独立 CPU Golden 比对。整数/bool 逐元素完全一致；浮点采用混合容差（FP16 `2^-10`/cap `1e-1`、BF16 `2^-7`/cap `1e-1`、FP32 `2^-13`/cap `1e-2`、FP64 `2^-24`/cap `1e-10`），满足 `matched_ratio >= 0.99` 与 `max_abs <= max(cap, 32*ULP(g_low))`；特殊值逐点校验 NaN 掩码、Inf 掩码与符号。前向及独立/联合两输入梯度全部通过。 | 任务书 §3.2、§3.5 与 `mixed_tolerance_standard.md` |
| 性能标准 | 在 950PR 上执行 203 条冻结性能清单（`test_cases/official_performance.json`，含 P-001/P-002/P-003），预热 ≥ 10 次、正式采样 ≥ 30 次取中位数，单次调用内全部设备 Kernel 耗时求和后与 `gpu_performance_Reduce_amax_amin.csv` 逐例比对，前向与合法一阶反向均满足 `GPU Kernel 中位数 / NPU Kernel 中位数 >= 0.3`；Event 耗时与原始 trace 一并留档。 | 任务书 §3.3 |
| 内存标准 | 全规模实测 HBM 额外峰值 `<= max(16 MiB, 1.5 * GPU 额外峰值)`；物理 I/O > 500 MiB 专项（`MEM-001`：`src=[4194304, 16]`、`self=[262144, 16]`、`float32` 前反向）同时满足总峰值 `<= 1.5 * GPU` 与工作区 `<= min(112 MiB, ACL_DEV_ATTR_L2_CACHE_SIZE)`；本设计前向常规工作区为 0 B，融合反向超大维度工作区 ≤ 16.5 MiB（远低于 112 MiB 上界），提交分配追踪与 L2 原始字节数实测证据。 | 任务书 §3.4 |
| 代码与工程规范 | 遵守 `ops-sparse` 编码规范（R1–R10、异步 kernel、独立 `*_kernel.h`、OAT 圈复杂度 ≤ 20、函数深度 ≤ 5、NBNC ≤ 50、零除零风险、标准 License Header）与 `torch_extension_guidelines.md`。 | `ops-sparse/CONTRIBUTING.md`、`agent/skills/repo-coding-rules` |

## 兼容性分析

1. **与 `ops-sparse` 既有接口兼容**：新增 `aclSparseTensorDescr_t`、`aclSparseScatterReduce_amax` 与 `aclSparseScatterReduce_amin` 均采用独立符号与新描述符签名 `kTensorDescrSignature`，不修改 `ops-sparse` 既有 `aclsparseScatter`（SpVec→DnVec）或任何已有算子 ABI。
2. **与 `torch_npu` / `op-plugin` 兼容**：独立验收阶段通过 `ops-sparse/sparse/scatter_reduce/torch_extension/` 提供即装即用的 `PrivateUse1` 注册；上游合入时无缝对齐目标分支的公共 `scatter_reduce` 注册框架，复用注册归属并回归全模式（`sum`/`prod`/`mean`/`amax`/`amin`）。
3. **跨硬件与版本兼容**：动态查询核数与 UB/L2 容量，兼容 Ascend 950PR 与 950DT；验收报告完整记录驱动、固件、CANN、PyTorch、torch_npu、ops-sparse 及官方 ATK 版本与提交号。
