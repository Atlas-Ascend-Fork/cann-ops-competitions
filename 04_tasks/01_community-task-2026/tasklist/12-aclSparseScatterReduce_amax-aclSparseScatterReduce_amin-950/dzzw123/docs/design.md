# aclSparseScatterReduce_amax 与 aclSparseScatterReduce_amin 算子设计文档

> 任务：12 月 CANN 社区任务 —— aclSparseScatterReduce_amax 与 aclSparseScatterReduce_amin 算子开发（950）
> 目标平台：Ascend 950PR（arch35 / dav-3510），950DT 兼容运行
> 软件基线：CANN 9.2.0-beta.2、PyTorch 2.10.0、torch_npu 2.10.0.post6、op-plugin、ops-sparse、ATK 26.9.8
> 文档状态：设计评审稿（P2 预研项结论回填位置以「待实测」标注）

---

# 一、需求背景

## 1.1 需求来源

12 月 CANN 社区任务：在 Ascend 950 平台使用 C++、Ascend C 与 ops-sparse 工程，实现对 PyTorch 原生 `torch.scatter_reduce` 中 `reduce="amax"` 与 `reduce="amin"` 两种归约的设备侧支持，并以两个真实导出的 aclSparse 设备接口承载：

```text
aclSparseScatterReduce_amax(handle, self, dim, index, src, include_self, output)
aclSparseScatterReduce_amin(handle, self, dim, index, src, include_self, output)
```

同时交付函数式、`out=`、原地三条 Torch 调用路径，以及浮点训练所需的一阶反向。性能与内存的对照标杆为同版本 PyTorch CUDA 原生接口的实测值。验收输入的前向与反向计算全部在 NPU 执行。

## 1.2 背景介绍

### 1.2.1 标杆来源、TBE 源码与算子信息库核查

本任务是**向 ops-sparse 新增两个公共设备接口，并为 PyTorch 原生 `scatter_reduce` 增加 NPU 后端**，不是把既有 TBE 算子迁移为 Ascend C。因此若干常规审核项结论为"不适用"，而不是材料缺失：

| 审核对象 | 核查结论 | 依据及替代参考 |
| --- | --- | --- |
| 原 TBE 算子源码路径（含文件名） | 不适用：ops-sparse 与 CANN 均无 `aclSparseScatterReduce_amax/_amin` 的 TBE 实现，本任务不重写 TBE 算子 | 语义标杆为 PyTorch 2.10.0 `torch.scatter_reduce` 公开契约与 `scatter_reduce_backward` 源码 |
| 算子信息库路径（含文件名） | 不适用：本任务不注册 ACLNN 算子，不写入算子信息库；接口为 `aclSparse*` 公共 C API | 接口声明位于 `ops-sparse/include/cann_ops_sparse.h` |
| 可复用工程实现 | 适用 | ops-sparse 索引类算子的 Host/ABI、`arch35` 目录与构建自动收集；op-plugin 的 `PrivateUse1` 注册框架 |
| 性能与内存标杆 | 适用，已冻结 | PyTorch 2.10.0 `cu126` 原生接口实测，203 条 Kernel/Event 与内存采集见 `test_cases/performance/gpu_performance_Reduce_amax_amin.csv` |
| 精度 Golden | 适用，由官方 ATK 提供 | `test_cases/accuracy_fixed_200.json`（native）、`torch_accuracy_fixed_200.json`（torch），独立 CPU Golden |

本文不虚构 TBE 实现路径、ACLNN 原型或算子信息库文件；语义、错误行为与数值规则一律以固定版本 PyTorch 与官方 ATK 为准。

### 1.2.2 PyTorch scatter_reduce 现状分析

#### 1.2.2.1 参数与语义

```text
aten::scatter_reduce.two(Tensor self, int dim, Tensor index, Tensor src,
    str reduce, *, bool include_self=True) -> Tensor
aten::scatter_reduce.two_out(Tensor self, int dim, Tensor index, Tensor src,
    str reduce, *, bool include_self=True, Tensor(a!) out) -> Tensor(a!)
aten::scatter_reduce_.two(Tensor(a!) self, int dim, Tensor index, Tensor src,
    str reduce, *, bool include_self=True) -> Tensor(a!)
```

对 `index` 的每个有效位置 `p`，其目标位置 `q` 在 `dim` 轴上取 `index[p]`，其余轴坐标与 `p` 相同。记 `S(q)` 为映射到 `q` 的源位置集合，`R` 为最大值或最小值归约：

```text
S(q) 为空:                                    output[q] = self[q]
S(q) 非空 且 include_self = False:            output[q] = R(src[p] for p in S(q))
S(q) 非空 且 include_self = True:             output[q] = R(self[q], src[p] for p in S(q))
```

`include_self=False` 时，被 `S(q)` 命中的位置**完全排除** `self[q]`；未被命中的位置保留 `self[q]`。这一区分是本算子与 `sum`/`prod` 的关键差异：`sum` 可用零元初始化掩盖，而 `max/min` 的"是否纳入初值"必须由命中掩码显式决定。

#### 1.2.2.2 参数支持情况（固定 PyTorch 2.10 CPU 契约）

| 参数 | 角色 | 数据类型 | 约束 | 形状 |
| --- | --- | --- | --- | --- |
| `self` / `input` | 输入，原地时输入输出 | 浮点与整数（见 §3.2 支持表） | 与 `src`、`output` 同 dtype、同 device | 冻结原生合法维数；覆盖标量与高维 |
| `index` | 输入 | int64 必须；int32 按支持表 | 与 `self` 同维；值域 `[0, self.size(dim))` | `index.size(d) <= src.size(d)` |
| `src` | 输入 | 与 `self` 一致 | 逐元素寻址 | `index.size(d) <= src.size(d)` |
| `dim` | 属性 | int64 | 合法正负轴 | 标量 |
| `reduce` | 属性 | str | `amax` / `amin` | 标量 |
| `include_self` | 属性 | bool | True / False | 标量 |
| `output` / `out` | 输出 | 与 `self` 一致 | 可写缓冲；`out=` 需遵循 resize/stride/重叠/别名契约 | `self.shape` |
| `grad_output` | 反向输入 | 对应浮点梯度 dtype | 常规有限值 + 特殊值专项 | `self.shape` |
| `grad_self`、`grad_src` | 反向输出 | 对应输入 dtype | 冻结一阶反向公式 | 对应输入 shape |

#### 1.2.2.3 一阶反向公式（v2.10.0）

反向由 Autograd 依 `derivatives.yaml` 注册的公式完成，等价实现为：

```text
self_mask   = (self == out)
src_mask    = (src == out.gather(index, dim))
count       = self_mask + scatter_add(zeros(self.shape), index, src_mask)
distributed = grad_output / count
grad_self   = self_mask * distributed
grad_src    = src_mask  * gather(distributed, index)
if (!include_self) grad_self[hit] = 0
```

两处必须按框架语义保留、不得"优化"：

1. `self_mask` **无条件**计入分母；`include_self=False` 时该初值只影响分母，随后 `grad_self` 被清零。这会产生"梯度不守恒"的既定行为。
2. 分母为零的位置在数学上不可达：`q` 未被命中时 `self_mask=1`；被命中时至少有一个 `src_mask=1`。NaN 输入会使两侧比较均为假，此时梯度为 NaN，属既定传播结果。

锚点校验（任务书 §2.1）：`self=[2]`、`src=[2,2]`、`index=[0,0]`、`include_self=False`、`grad_output=1` → `self_mask=1`、`src_mask=[1,1]`、`count=3`、`distributed=1/3`、`grad_self` 先为 `1/3` 后被清零为 `0`、`grad_src=[1/3,1/3]`，三项之和 `2/3 < 1`。

#### 1.2.2.4 标杆实现流程

```mermaid
flowchart TD
    A[torch.scatter_reduce / Tensor.scatter_reduce_ / out=] --> B[Dispatcher: PrivateUse1]
    B --> C{reduce}
    C -- amax --> D[aclSparseScatterReduce_amax]
    C -- amin --> E[aclSparseScatterReduce_amin]
    D --> F[Host 校验 / tiling / workspace]
    E --> F
    F --> G[arch35 Ascend C Kernel]
    G --> H[输出张量]
    H --> I[Autograd 依 derivatives.yaml 计算 grad_self / grad_src]
```

## 1.3 算子功能分析

计算公式（逐 `index` 有效位置）：

```text
q = address(self, dim <- index[p])              # 其余轴坐标同 p
out[q] = R( {self[q] if include_self or S(q) empty} ∪ {src[p] : p in S(q)} )
```

输入：`self`、`dim`、`index`、`src`、`include_self`（以及 Torch 侧的 `reduce` 与 `out`）。
输出：`output`；反向时额外输出 `grad_self`、`grad_src`。
支持数据类型：FP32、BF16 为必做；FP16、FP64、int8/int16/int32/int64/uint8 纳入合法组合；bool、complex 按固定原生契约处理（见 §3.2 支持表）。
支持广播：**不涉及**。`scatter_reduce` 是逐元素寻址语义，不是广播语义；只有 `index`/`src` 的形状上界约束，无广播展开。

---

# 二、需求分析

## 2.1 外部组件依赖

| 组件 | 适配状态 | 用途 |
| --- | --- | --- |
| CANN 9.2.0-beta.2 Ascend C / ACL runtime | 已适配 | 编译 arch35 Kernel、管理 Device 内存、在 stream 上启动 |
| Ascend 950PR（arch35 / dav-3510） | 已适配 | 功能、精度、性能、内存正式验收平台 |
| Ascend 950DT | 需运行验证 | 任务书要求可正常运行，不作为正式验收数据来源 |
| PyTorch 2.10.0 / torch_npu 2.10.0.post6 / op-plugin | 已适配 | Autograd 公式、Dispatcher、PrivateUse1 注册框架 |
| 官方 ATK 26.9.8 | 已适配 | 用例生成（`atk case`）与执行（`atk task`），固定 200 + 随机 800 |
| PyTorch 2.10.0 cu126（GPU 侧） | 仅标杆采集 | 性能/内存对照，不参与 NPU 运行时 |

不新增 CATLASS、GEMM、TBE、ACLNN 或其他生产第三方依赖；不引入私有 ACL stream。

## 2.2 内部适配模块

| 模块 | 仓内位置 | 适配内容 |
| --- | --- | --- |
| 公共 C API 声明 | `ops-sparse/include/cann_ops_sparse.h` | 两个接口、Tensor 描述类型、状态码、workspace 查询 |
| Host 侧实现 | `ops-sparse/sparse/scatter_reduce/arch35/scatter_reduce_host.cpp` | 参数校验、维度规范化、连续性处理、tiling、workspace 规划、stream launch |
| Kernel 实现 | `ops-sparse/sparse/scatter_reduce/arch35/scatter_reduce_kernel.cpp` | 三阶段归约、原子与扫描两条后端、dtype 全谱特化 |
| 内部头文件 | `ops-sparse/sparse/scatter_reduce/arch35/scatter_reduce.h` | Tiling ABI、位键变换、地址映射内联函数 |
| 算子说明 | `ops-sparse/sparse/scatter_reduce/README.md` | 语义、接口、参数约束、支持范围表 |
| Torch 适配 | `op-plugin`（PrivateUse1 注册） | 三 schema 注册、reduce 分发、别名与版本计数、错误语义 |
| 测试工程 | `ops-sparse/test/scatter_reduce/arch35/` + `CMakeLists.txt` | CSV/GTest 参数化、NPU wrapper、独立 CPU Golden |
| 验收适配器 | 验收包内 Python 模块（测试件，不随库发布） | ATK `execute` / `prepare` 协议，直调真实设备接口 |

## 2.3 需求模块设计

### 2.3.1 设备接口原型

```cpp
typedef struct aclsparseTensorDesc {
    void*    data;            // Device 指针
    int64_t  dims[8];         // 逻辑形状
    int64_t  strides[8];      // 元素步长（非字节）
    int64_t  storage_offset;  // 元素偏移
    int64_t  rank;
    int32_t  dtype;           // aclsparseDataType
    int32_t  device_id;
} aclsparseTensorDesc;

aclsparseStatus_t aclSparseScatterReduce_amaxGetWorkspaceSize(
    const aclsparseTensorDesc* self, int64_t dim, const aclsparseTensorDesc* index,
    const aclsparseTensorDesc* src, bool include_self, uint64_t* workspace_size);

aclsparseStatus_t aclSparseScatterReduce_aminGetWorkspaceSize(/* 同上 */);

aclsparseStatus_t aclSparseScatterReduce_amax(
    aclsparseHandle_t handle, const aclsparseTensorDesc* self, int64_t dim,
    const aclsparseTensorDesc* index, const aclsparseTensorDesc* src,
    bool include_self, aclsparseTensorDesc* output, void* workspace, uint64_t workspace_size);

aclsparseStatus_t aclSparseScatterReduce_amin(/* 同上 */);
```

`handle` 绑定 device 与 stream；接口不创建、不销毁、不同步私有 stream。`output` 由调用方提供；原地模式按合法别名与 `self` 指向同一存储。描述类型的最终字段命名与状态码取值以 ops-sparse 公共适配为准（预研项 S6 / 讨论帖 Q2）。符号名固定为 `aclSparseScatterReduce_amax`、`aclSparseScatterReduce_amin`，大小写与后缀不得变更。

### 2.3.2 Torch 适配原型

在 `PrivateUse1` 上直接注册三个 ATen schema（不使用 CompositeImplicitAutograd 兜底，验收会检查 `_dispatch_has_kernel_for_dispatch_key(schema,"PrivateUse1")`）：

```text
scatter_reduce.two      -> 前向函数式，返回新张量
scatter_reduce.two_out  -> 写入调用方 out，返回 out 本体
scatter_reduce_.two     -> 原地改写 self，返回 self
```

分发规则：`reduce=="amax"` → `aclSparseScatterReduce_amax`；`reduce=="amin"` → `aclSparseScatterReduce_amin`；其他 `reduce` 值保持目标分支既有行为（若目标分支尚未注册 `scatter_reduce`，则对非 amax/amin 显式按框架错误拒绝，不伪造实现）。

### 2.3.3 设计原则与非目标

| 原则 | 设计约束 |
| --- | --- |
| 单一语义来源 | 语义、NaN/±0/并列极值规则以固定 PyTorch 与官方 ATK Golden 为准，不自创规则、不私改阈值 |
| 真设备执行 | 前向与反向全部在 NPU 执行；适配器不得用 numpy/CPU 计算结果，验收期以 profiler 与 trace 证明 |
| 无隐式同步 | 只向 `handle` 绑定 stream 入队；Host 不调用 `aclrtSynchronizeStream` |
| 只做 amax/amin | 不实现也不改写其他 `reduce` 的数值行为，避免与同仓其他任务冲突 |
| 反向复用框架 | 一阶反向复用 Autograd 公式，不新增专用反向 Kernel；依赖算子缺失时补最小 device 实现，并在 profiler 中证明仍在 NPU |
| 证据驱动优化 | 原子/扫描后端选择、tile 大小、核数由 P2 预研与 profiling 决定，不按 case 名称或 seed 分派 |

不在本次范围内：arch22/arch20 Kernel 移植、`sum`/`mean`/`prod` 的设备实现、复数与布尔归约的数值实现、全仓框架重构、改变既有 `scatter` 系列算子行为。

---

# 三、需求详细设计

## 3.1 调用方式

两条链路，共用同一设备接口：

```mermaid
flowchart LR
    subgraph T["Torch 链路（验收主链路）"]
      A1[torch.scatter_reduce / out= / scatter_reduce_] --> A2[Dispatcher PrivateUse1]
      A2 --> A3[op-plugin 适配层]
    end
    subgraph D["设备直调链路（native surface）"]
      B1[调用方持有 handle + 描述符] --> B2[aclSparseScatterReduce_amax/_amin]
    end
    A3 --> C[Host 校验 / tiling / workspace]
    B2 --> C
    C --> E[arch35 Ascend C Kernel]
    E --> F[output]
    F --> G[Autograd: grad_self / grad_src]
```

Torch 链路由调用线程的当前 device 与当前 stream 决定执行位置；设备直调链路以 `handle` 绑定的 stream 为准。调用方在读回结果前自行同步对应 stream。可编译调用示例随 `test/scatter_reduce/arch35/` 交付。

## 3.2 需求总体设计

### 算子数据模型

#### 数学公式

```text
q(p) = sum_d coord_d(p) * stride_self[d]
coord_d(p) = (d == dim) ? index[p] : p_d          d = 0..rank-1
out[q] = R( A(q) ∪ B(q) )
A(q) = { self[q] }                     if include_self == True
     = { }                             if include_self == False and S(q) != { }
     = { self[q] }                     if S(q) == { }（无论 include_self）
B(q) = { src[p] : q(p) = q }
```

该定义与官方 ATK 的 CPU Golden 完全一致（`test_cases/acceptance_common/scatter.py` 中 `_coordinates()` + `bincount` + `ufunc.at`）。当 `index` 末维小于 `src` 末维时，仅 `p ∈ index` 的有效区域参与寻址；`src` 的多余区域不读。

#### 支持数据类型

| dtype | 设备实现 | 比较/累加方式 | 说明 |
| --- | --- | --- | --- |
| float32 | 是（性能路径） | 直接比较，原子 max/min | 冻结 203 条性能用例的两种 dtype 之一 |
| bfloat16 | 是（性能路径） | 升 FP32 累加，写回原值 | bf16 ⊂ fp32，选择后回写无损 |
| float16 | 是 | 升 FP32 累加，写回原值 | 无损 |
| float64 | 是 | IEEE754 位单调键 → int64 比较 | 规避 fp64 向量极值支持不确定；输出拷贝原始位，无舍入 |
| int8/16/32/64 | 是 | 符号位取反后按无符号比较（单调映射） | 逐元素完全一致要求 |
| uint8 | 是 | 无符号比较 | 同上 |
| bool | 按原生契约 | 若原生接受 amax/amin 则按 0/1 比较，否则以同语义错误拒绝 | 固定 200 条不含 bool 用例 |
| complex | 拒绝 | — | 原生 `amax/amin` 不支持复数，适配层以同语义错误拒绝 |

「位单调键」定义（对位宽 `W ∈ {16, 32, 64}` 通用，`b` 为原始位模式，`S = 2^(W-1)`）：

```text
key(x) = 0                    if (b & (S - 1)) == 0     # ±0 归一，视为相等
       = ~b                   if sign bit set          # 负数取反（补码域单调）
       = b | S                if sign bit clear        # 正数置位（落在负数之后）
NaN    -> 该方向上的必胜键（amax 取最大键，amin 取最小键）
```

fp16/bf16 先无损升为 FP32 再用同一规则（`W=32`）；fp64 用 `W=64` 的 int64 比较。归一 ±0 使 `+0.0` 与 `-0.0` 视为同值，符合"允许结果集合核验"的口径（§5.1 报告所选规则）。

#### 支持形状与布局

| 项目 | 支持范围 |
| --- | --- |
| 维数 | rank 0（标量）～8；冻结用例覆盖 0/1/2/3/4，固定集实测分布 28/36/72/36/28 |
| `dim` | `[-rank, rank-1]`；标量按固定规则仅接受 0 与 -1 |
| `index` 形状 | 与 `self` 同维，`index.size(d) <= src.size(d)` 且 `d!=dim` 时 `<= self.size(d)` |
| 索引值域 | `[0, self.size(dim))`，越界拒绝 |
| 布局 | strided，含合法非连续视图（末维 stride=2）；输出可为非连续 |
| 空输入 | 空 `index`、`src` 零元素、`self` 零元素均合法，需校验全部元数据 |
| 广播 | 不涉及 |

### 3.2.1 Host 侧设计

Host 只读取 Tensor 元数据，不做数据相关计算，不读回 Device 内容。

#### 3.2.1.1 参数校验顺序与错误文案

验收用例会对 4 类非法输入做正则匹配（`scatter.py::_expected_rejection`），因此错误文案是契约的一部分：

| 顺序 | 条件 | 返回 | 文案（须命中正则） |
| --- | --- | --- | --- |
| 1 | `handle`/描述符为空、device 不一致 | `ACLSPARSE_STATUS_INVALID_VALUE` | `handle is null or device mismatch` |
| 2 | `rank` 不等 | `ACLSPARSE_STATUS_INVALID_VALUE` | `index must have the same number of dimensions as self` |
| 2b | `rank > 8` | `ACLSPARSE_STATUS_INVALID_VALUE` | `rank must not exceed 8`（原生用例不覆盖，仅资源上限保护） |
| 3 | `dim` 越界 | `ACLSPARSE_STATUS_INVALID_VALUE` | `dim must be in the range of [-rank, rank-1]` |
| 4 | `index` dtype 非 int32/int64 | `ACLSPARSE_STATUS_INVALID_VALUE` | `index dtype must be int32 or int64` |
| 5 | `self/src/output` dtype 不一致 | `ACLSPARSE_STATUS_INVALID_VALUE` | `self.dtype must equal src.dtype` |
| 6 | `index.size(d) > src.size(d)`，或 `d!=dim` 时 `index.size(d) > self.size(d)` | `ACLSPARSE_STATUS_INVALID_VALUE` | `index shape must not exceed src or self shape` |
| 7 | `output.shape != self.shape`（非 resize 场景） | `ACLSPARSE_STATUS_INVALID_VALUE` | `output shape must equal self shape` |
| 8 | `output` 与 `index`/`src` 存储重叠（`self` 别名除外） | `ACLSPARSE_STATUS_INVALID_VALUE` | `output must not overlap index or src` |
| 9 | `numel(index) == 0` | `ACLSPARSE_STATUS_SUCCESS` | 只执行 `out ← self` 的拷贝 Kernel，不启动归约阶段；`self` 为空的零元素场景同理 |
| 10 | 其他合法输入 | `ACLSPARSE_STATUS_SUCCESS` | 计算 tiling 与 workspace，异步 launch |

`include_self` 为 bool 属性，无非法取值；`reduce` 在 Torch 侧分发，设备接口每个符号固定一种归约。

索引值域**不做逐元素回读**：`index[p] ∈ [0, self.size(dim))` 是调用方契约，越界行为未定义（与原生实现一致），不允许为了诊断在测量路径上引入 D2H 同步。若后续需要诊断模式，用设备侧布尔归约把"是否存在越界"折成一个标量再回读，默认关闭。

#### 3.2.1.2 维度规范化与索引位宽

```text
dim_norm = dim < 0 ? dim + rank : dim
若 index.dtype == int32：Host 侧在设备上 cast 为 int64（不读回 Host），后续统一按 int64 计算
```

索引与地址乘法一律在 `int64` 中进行，禁止先 `int32` 相乘再提升：`q` 的上界为 `numel(self)`，4 维中等规模即可能超过 `2^31`。

#### 3.2.1.3 连续性处理

| 情形 | 处理 |
| --- | --- |
| `index`、`src`、`self`、`output` 均连续 | 零拷贝，Kernel 直接按一维下标访问 |
| 仅末维 stride ≠ 1 且非负 | Kernel 用 stride 向量寻址，零拷贝 |
| 其他非连续 | 设备内 `contiguous` 拷贝到临时缓冲（计入计时与内存），Kernel 结束前拷回 `output` |
| `output` 非连续且启用原子路径 | 必须在连续临时缓冲上原子累加，末尾一次拷回；不可对非连续地址做原子写 |

非连续化产生的 Kernel 数在性能报告中单列，避免把拷贝开销混入归约耗时。

#### 3.2.1.4 tilingKey 与后端分派

| tilingKey 维度 | 取值 | 作用 |
| --- | --- | --- |
| 归约方向 | `AMAX` / `AMIN` | 决定 identity、必胜键方向、比较方向 |
| 归约后端 | `ATOMIC` / `SWEEP` | §3.2.2 两条实现路径 |
| dtype 类 | `F32` / `F32ACC`（fp16/bf16）/ `I64KEY`（fp64）/ `INT` | Kernel 模板特化，消除运行时分支 |
| include_self | `0` / `1` | 是否执行命中位置 identity 初始化阶段 |

分派只依赖输入 dtype、规模与布局，不读取 case 名称、seed 或性能基线值。

#### 3.2.1.5 workspace 规划

```text
W_atomic(dtype) = (dtype == F32) ? 0 : 4 * numel(self)        # 仅 FP32 累加缓冲
W_atomic 另需：0                                                 # 原子直接作用于连续 output
W_sweep        = 0                                               # 累加器驻留 UB
W_contig       = Σ (numel(t) * sizeof(t)) for 需连续化的张量       # 按需
W_total        = W_atomic + W_contig + tiling 常量（< 4 KiB）
```

上界核算：203 条用例中 `numel(self)` 最大为 `4096×64 = 262144`，`W_atomic ≤ 1 MiB`；内存专项最大 `numel(self) = 262144×16 = 4,194,304`，但该例 dtype 为 FP32，`W_atomic = 0`。两条路径均远低于 112 MiB 上限，具体数值在性能/内存报告中按例列出。

#### 3.2.1.6 stream、异步与资源

- 从 `handle`（Torch 链路取 `c10_npu::getCurrentNPUStream(device)`）取 stream，仅入队，不同步。
- 临时缓冲由当前 stream 的 caching allocator 分配，使用后按框架记录流语义释放；跨流依赖由调用方或框架补齐。
- 并发隔离：不使用全局可变状态；tiling 与 workspace 大小按调用计算，可重入。

### 3.2.2 Kernel 侧设计

#### 3.2.2.1 总体流程

单次 launch 内完成全部阶段，跨核依赖用 `SyncAll` 约束：

```mermaid
flowchart TD
    A[Host 写入 TilingData] --> B[Phase 0: out 分区拷贝 self]
    B --> C{include_self}
    C -- False --> D[SyncAll]
    D --> E[Phase 1: 命中位置写 identity]
    E --> F[SyncAll]
    C -- True --> F
    F --> G{归约后端}
    G -- ATOMIC --> H[Phase 2: p 分区原子 max/min]
    G -- SWEEP --> I[Phase 2: q 区间分核 + UB 段累加]
    H --> J{存在 FP32 累加缓冲?}
    I --> J
    J -- 是 --> K[Phase 3: FP32 → out 批量转换写回]
    J -- 否 --> L[结束]
    K --> L
```

阶段设计要点：

1. **Phase 0** 按 `q` 区间分核，纯拷贝，无写冲突。
2. **Phase 1** 仅 `include_self=False` 执行：按 `p` 分核，向 `out[q]` 写 identity（amax→`-inf`/最小键，amin→`+inf`/最大键）。同一 `q` 被多个 `p` 写入是幂等的，无需原子；必须与 Phase 0 之间有 `SyncAll`，否则可能覆盖尚未完成的 `self` 拷贝。
3. **Phase 2** 按 `p` 分核。`ATOMIC` 后端对 `out[q]` 做原子 max/min；`SWEEP` 后端对 `q` 分核、扫描全部 `p` 并只累加落入本核 `q` 区间的项。
4. **Phase 3** 仅在存在 FP32 累加缓冲时执行，与 Phase 2 之间需 `SyncAll`。

同步约束：所有核必须执行**相同次数**的 `SyncAll`。尾块处理、提前退出的核不得跳过同步点，否则出现跨核挂死；这是阶段化设计必须遵守的强约束，也是 P3 首轮自测的必查项（对照历史任务中因核间同步不一致导致的死锁）。

阶段数与 dtype、入口的对应关系：

| dtype / 入口 | 阶段数 | `SyncAll` 次数 |
| --- | --- | --- |
| FP32 + `include_self=True` | 2 | 1 |
| FP32 + `include_self=False` | 3 | 2 |
| FP16/BF16（需 FP32 缓冲） | 3–4 | 2–3 |
| 空 `index` | 1（纯拷贝） | 0 |

#### 3.2.2.2 ATOMIC 后端

- 适用于 FP32（直接作用于 `output`，workspace 为 0）与 BF16/FP16（FP32 缓冲 + 末尾转换）。
- 原子归约对有限值满足交换律/结合律/幂等，结果与 `p` 的处理顺序无关；相等值不需要"谁先到"，因为写回的是同一数值。
- BF16/FP16 的累加缓冲用 FP32，是因为选择语义只在**比较**上需要精度：候选值从低精度无损升为 FP32，选择后原值无损降回，输出与输入位级一致，不引入 `32×ULP` 级误差。
- 原子可用性与吞吐是预研项 S1 的验证目标；若 `dav-3510` 不提供所需原子或吞吐不达预算，`ATOMIC` 后端整体降级为 `SWEEP`，Host 分派随之切换。
- 若原生 FP32 原子 max/min 的 NaN 处理与 Golden 不一致（例如硬件按 IEEE `fmax` 语义丢弃 NaN），改用 **int32 键原子**变体：原子作用于 `key(x)`，末尾统一解键写回。此时 FP32 也需 `4×numel(self)` workspace，NaN 由必胜键保证传播，代价是一次额外读写。

#### 3.2.2.3 SWEEP 后端（无原子、确定性）

```text
for qTile in q 区间分片:                       # 每核固定一段 [q0, q1)
    acc = UB 内段累加器(qTile)                  # 初值 identity 或 self，按 include_self 与命中判定
    for p in 0 .. numel(index)-1 step PT:
        q = q(p)
        if q0 <= q < q1: acc[q - q0] = R(acc[q - q0], src[p])
    写回 out[qTile]
```

正确性不依赖原子；代价是总访问量约为 `ceil(M / UB段容量) × numel(index)`。用于原子不可用、或 dtype 无原子支持（int、fp64）的场景。fp64 走 `I64KEY` 特化后，SWEEP 全程只做 int64 比较与 UB 内选值。

`SWEEP` 的命中判定与 `include_self` 的组合需要额外一次局部掩码：当 `include_self=False` 且 `q` 段内某位置一次也没被命中时，结果必须回落到 `self[q]`。实现上在段累加器旁维护一位命中标记，写回阶段按标记选择 `acc` 或 `self`，避免再做一次全局扫描。

#### 3.2.2.4 分核与 UB 规划

| 阶段 | 分核依据 | 均衡策略 |
| --- | --- | --- |
| Phase 0 / Phase 3 | `q` 连续区间 | 按 `numel(self)` 均分，余数给前若干核 |
| Phase 1 | `p` 连续区间 | 按 `numel(index)` 均分 |
| Phase 2（ATOMIC） | `p` 连续区间 | 按 `numel(index)` 均分；`index` 尾块单独处理 |
| Phase 2（SWEEP） | `q` 区间 | 先按核数均分 `q`，再按 UB 容量二次分片 |

UB 使用：SWEEP 段累加器 `UBseg = min(q_seg, floor((UB - 预留) / elem_bytes))`；ATOMIC 路径只需 `src`/`index` 的 tile 缓冲与双缓冲，按 `GetCoreMemSize` 实测容量计算，不硬编码。

标量（rank=0）统一按 rank=1、`dim=0` 处理：`numel(self)=numel(src)=1`，`index` 为标量，走 Phase 0 + Phase 2 的最小路径，不引入额外特例分支；这样 `dim` 的合法取值（0 与 -1）在规范化后都是 0。

#### 3.2.2.5 特殊值处理

| 场景 | 规则 | 实现 |
| --- | --- | --- |
| NaN 出现在组内 | 结果为 NaN（原生传播） | 位键把 NaN 映射为该方向的必胜键，组内任一 NaN 必然胜出，无需额外掩码 |
| NaN 在 `self` 且 `include_self=False` 且被命中 | 不影响结果 | Phase 1 已把该位置置为 identity，`self` 不参与 |
| NaN 在 `self` 且未被命中 | 输出 NaN | Phase 0 拷贝即保留 |
| Inf | 按数值序参与比较 | 位键天然有序（`+inf` 键大于任何有限值） |
| `+0.0` / `-0.0` | 视为同值，允许结果集合核验，报告所选规则 | 位键归一 ±0；报告中单列该规则与判定口径 |
| 整数边界 | 逐元素完全一致 | 符号位取反后按无符号比较，避免符号位翻转问题 |

#### 3.2.2.6 Ascend C 实现流程（单核视角）

```mermaid
flowchart LR
    A[读 TilingData] --> B[计算本核 q/p 区间]
    B --> C[CopyIn: 搬入 index/src tile]
    C --> D[Compute: 地址映射 + 位键变换]
    D --> E[Compute: 比较 / 原子 / 段累加]
    E --> F[SyncAll 跨核同步]
    F --> G[CopyOut: 写回 out 或转换缓冲]
```

MTE2→V→MTE3 之间用事件约束依赖；跨阶段用 `SyncAll`。Kernel 内不做 `printf`，不做 Host 同步，不使用全局状态。

### 3.2.3 Torch 适配层设计

| 关注点 | 设计 |
| --- | --- |
| 注册位置 | `op-plugin` 的 `PrivateUse1` 实现单元，直接注册三个 schema，保证 `two_out`/`_.two` 也有直注册 Kernel |
| 分发 | 入口读 `reduce` 字符串；`amax`/`amin` 走本任务；其他值下沉到目标分支既有实现 |
| 函数式 | 分配连续输出（`self` 形状、同 dtype/device），调用设备接口，返回新张量 |
| `out=` | 校验/执行 resize、stride、重叠与别名规则；返回 `out` 本体；启用梯度记录且输入需梯度时按框架规则报错 |
| 原地 | `output` 与 `self` 同存储，返回 `self`；版本计数由框架 `ADInplaceOrView` 维护，适配层不重复 bump |
| 异步 | 不做同步、不读回 Device 数据做分支；临时缓冲按当前 stream 记录生命周期 |
| 错误 | 参数类错误在 Host 侧抛出，文案与 §3.2.1.1 一致，保证 native 与 torch 两条链路报错语义统一 |
| 反向 | 不新增 Kernel，复用 Autograd 公式；见 §3.2.4 |

`out=` 的三种 requires_grad 组合（仅 `self`、仅 `src`、两者）都会被验收探测，必须在三种组合下都产生拒绝而非静默接受。

### 3.2.4 一阶反向设计

复用 PyTorch Autograd 的 `scatter_reduce_backward` 公式（v2.10.0 `FunctionsManual.cpp` L6754–6772），不写专用反向 Kernel。适配层只需保证前向输出在语义上正确，Autograd 节点即按 §1.2.2.3 的公式构造计算图。

反向的 NPU 依赖与验证重点：

| 依赖 | 作用 | 验证方式 |
| --- | --- | --- |
| `eq`（比较） | 构造 `self_mask`、`src_mask` | profiler 中出现 device 比较 Kernel |
| `gather` | 把 `out` 按 `index` 取到源位置；把 `distributed` 取回 | trace 中无 H2D/D2H |
| `scatter_add` | 汇总每个 `q` 的 `src_mask` 计数 | 同上 |
| `div` / `mul` | 梯度分配 | 同上 |
| `masked_fill` / `index_put` | `include_self=False` 时清零 `grad_self` | 同上 |
| `zeros` / `empty` | 计数与梯度缓冲 | 计入内存峰值 |

必须专项覆盖的三种情形：

1. **并列极值**：多个源取得相同极值时，梯度按 `count` 均分（锚点见 §1.2.2.3）。
2. **被排除的 self**：`include_self=False` 且 `self[q]` 恰好等于结果时，`self` 仍计入分母、随后清零。
3. **未命中位置**：`grad_self = grad_output`，`grad_src` 不受影响。

若预研项 S4 发现某个依赖在目标版本 NPU 上缺失，补最小 device 实现并保持同一公式，不得用 CPU 兜底；若无法避免兜底，该用例按失败处理并如实记录，不修改 Golden。

### 3.2.5 与标杆实现的差异及原因

| 维度 | PyTorch CUDA 标杆 | 本设计 | 差异原因与约束 |
| --- | --- | --- | --- |
| 执行单元 | CUDA Kernel（TensorIterator + scatter 归约） | arch35 Ascend C Kernel，含跨核 `SyncAll` | 适配昇腾多核与 UB 层次；语义不变 |
| `include_self` | 通过初始化与掩码处理 | Phase 1 幂等写 identity + 跨核同步 | `max/min` 无法"撤销"初值，必须显式排除 |
| 累加精度 | FP32/FP64 原生累加 | BF16/FP16 升 FP32 选择后无损回写 | 选择语义只需比较精度，回写不引入舍入 |
| FP64 | 原生 double 比较 | IEEE754 位单调键 → int64 比较 | 规避 fp64 向量极值支持不确定；位键对全序精确 |
| ±0 | CUDA 规则（实现相关） | 位键归一为同值，允许结果集合核验 | 任务书允许"固定规则或允许结果集合"，本设计选后者并报告 |
| 反向 | 框架公式 + CUDA 算子 | 同一公式 + NPU 算子 | 不重写数学，保证与标杆逐项一致 |
| 性能目标 | 实测中位 Kernel 耗时 | `GPU/NPU ≥ 0.3` 逐例判定 | 以任务书冻结门槛为准，不另设目标 |

## 3.3 支持硬件

| 支持的芯片版本 | 涉及勾选 | 说明 |
| --- | --- | --- |
| Ascend 950PR（arch35 / dav-3510） | √ | 正式目标平台，CANN 9.2.0-beta.2；功能/精度/性能/内存全部在此验收 |
| Ascend 950DT（arch35） | √（运行验证） | 任务书要求可正常运行；不作为正式验收数据来源 |
| Atlas A2/A3（arch22） | × | 需独立 Kernel 适配，不在本次实现范围 |
| Ascend 310P（arch20） | × | 需独立 Kernel 适配，不在本次实现范围 |

L2 容量按 `ACL_DEV_ATTR_L2_CACHE_SIZE` 实测记录（参考值 117,440,512 字节），原始字节数写入验收报告。

## 3.4 算子约束限制

1. 仅实现 `reduce="amax"` 与 `reduce="amin"`；其他 reduce 值不在本任务范围，且不得改变其既有行为。
2. `index` 仅接受 int32/int64；int32 在设备内扩展为 int64。其他位宽按 §3.2.1.1 报错。
3. `self`、`src`、`output` 必须同 dtype、同 device；`index` 与 `self` 必须同维数。
4. `dim` 支持合法正负轴；rank 0 仅接受 0 与 -1。
5. 维数支持至 8；超过 8 维按资源上限显式拒绝，不静默降级。
6. 非连续输入按 §3.2.1.3 处理，`out=` 非连续时经连续临时缓冲中转。
7. bool 与 complex 按固定原生契约处理：complex 必拒；bool 以实测原生结论为准，结论写入支持范围表。
8. 不实现专用反向 Kernel；反向依赖框架公式与既有 NPU 算子。
9. 不创建私有 stream、不在 Host 侧同步、不读回 Device 数据做控制流。
10. 性能门槛只对冻结的 203 条用例生效；非性能 dtype 的正确性路径允许使用 `SWEEP` 后端。
11. `index` 越界属调用方契约破坏，行为未定义（与原生实现一致），不承诺返回错误；越界检测仅作为可选诊断模式，默认关闭。

---

# 四、特性交叉分析

| 交叉特性 | 组合 | 设计处理与验证重点 |
| --- | --- | --- |
| `include_self` × 空分组 | False × 末组恒空（`index` 上界取 `size-1`） | 空组必须回落到 `self[q]`；Phase 1 的命中标记与写回选择需逐组验证 |
| 重复索引 × 长尾 | 单组收到大量重复索引 | 原子路径顺序无关；SWEEP 路径段累加器按 `p` 顺序归约，两者结果一致 |
| 并列极值 × 反向 | 多源同值 × `grad_src` 均分 | 以 `count` 为分母的均分；锚点 `grad_src=[1/3,1/3]` |
| 特殊值 × 位键 | NaN/Inf/±0 × 各 dtype | NaN 必胜键、±0 归一、Inf 按序；特殊值用例单列统计，不消耗 1% 容差 |
| 三类入口 × 别名 | 函数式 / `out=` / 原地 | `out=` 返回本体、原地返回 `self`；函数式不得改写 `self`；只读输入位级不变 |
| 非连续 × 原子 | strided 输入 × 原子写 | 原子只能作用于连续缓冲，非连续输出必须中转 |
| 空输入 × 元数据 | 空 `index` / 零元素 `self` | 仍校验 shape/dtype/device 与 `out` 元数据；梯度关系按框架规则处理 |
| 多 stream × workspace | 并发调用 | 无全局状态；临时缓冲按流分配与释放，独立调用互不覆盖 |
| 性能 × dtype | 203 条仅 FP32/BF16 | 性能分派不改变正确性分派；两种后端在同一 dtype 上结果必须一致 |

---

# 五、可维可测分析

## 5.1 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 功能正确性 | 前向与两组梯度逐例与独立 CPU Golden 比对；整数逐元素完全一致，浮点按下方容差表 | 任务书 §3.2 |
| 混合容差（前向与反向） | 见下表；匹配率与最大有限绝对误差同时满足 | 任务书 §3.2、生态混合容差标准 |
| FP64 补充规则 | `atol=rtol=2^-24`，匹配率 ≥0.99，最大有限误差 ≤ `max(1e-10, 32×ULP(g_low))` | 任务书 §3.2 补充条款 |
| 特殊值 | NaN 位置、Inf 位置与符号、±0 规则单列判定；NaN payload 不比较 | 任务书 §2.1、§3.2 |
| 性能 | 逐例 `GPU_kernel_median / NPU_kernel_median ≥ 0.3`；≥10 次预热、≥30 次采样；一次调用内多 Kernel 求和 | 任务书 §3.3 |
| 内存 | 额外峰值 ≤ `max(16 MiB, 1.5×GPU 额外峰值)`；>500 MiB 专项二选一 | 任务书 §3.4 |
| 路由与设备执行 | 三 schema 的 `PrivateUse1` 直注册；trace 内 ≥1 个 device Kernel、零 H2D/D2H | 任务书 §2.2、验收工程 `harness.py` |

| 输出 dtype | `atol = rtol` | 元素匹配率 | 最大有限绝对误差 |
| --- | --- | --- | --- |
| float16 | `2^-10` | ≥0.99 | `<= max(1e-1, 32×ULP(g_low))` |
| float32 | `2^-13` | ≥0.99 | `<= max(1e-2, 32×ULP(g_low))` |
| bfloat16 | `2^-7` | ≥0.99 | `<= max(1e-1, 32×ULP(g_low))` |
| float64（任务补充） | `2^-24` | ≥0.99 | `<= max(1e-10, 32×ULP(g_low))` |
| 整数 / bool | 精确相等 | 1.0 | 0 |

### 精度判定伪代码

```text
d = abs(double(o) - double(g))
element_match = d <= atol + rtol * abs(double(g))
ULP(g) = spacing of dtype at g toward +Inf（端点取相邻有限值间距）
element_cap_ok = d <= max(cap, 32 * ULP(g))       # cap: fp32 1e-2 / bf16 1e-1 / fp16 1e-1
case_pass = (matched_count / total >= 0.99) AND every element_cap_ok
case_pass &= special_value_checks()               # NaN/Inf/±0 单列，不吃容差
case_pass &= (grad_self_pass AND grad_src_pass)   # 任一组梯度失败即整例失败
```

### 性能预算（由冻结 GPU 标线反算）

| 统计口径 | 数值 |
| --- | --- |
| 用例总数 | 203 条前向 + 137 条反向（`out=` 用例无反向） |
| GPU Kernel 中位（前向） | 47.84 µs |
| 最紧预算（`GPU/0.3`） | **61.7 µs**（case 142，128×32，io≈50 KB） |
| 最宽预算 | 3481.0 µs（case 201 前向）/ 1070.2 µs（case 201 反向） |

小 shape 预算直接约束实现形态：**单次调用的 device Kernel 数必须受控**（目标 ≤4 个，含连续化中转），跨阶段同步用 Kernel 内 `SyncAll` 而不是多次 launch。这是选择"单 launch 多阶段（≤4 阶段、≤3 次 `SyncAll`）"而非"多 Kernel 流水"的直接原因。

### 内存口径

```text
baseline = 接口执行前、输入与预分配输出就绪时的实际在用内存
extra    = 调用范围内实际峰值 − baseline
门槛      = extra_npu <= max(16 MiB, 1.5 × extra_gpu)
>500 MiB 专项（src=[4194304,16] FP32）：按路线①「NPU 峰值 ≤ 1.5×GPU」提交完整分配追踪
workspace 上界：FP32 路径 0；FP16/BF16 路径 4×numel(self) ≤ 1 MiB（203 条范围内）
```

反向由框架公式构造，会产生 `self_mask`、`src_mask`、`count`、`distributed` 等中间张量。这些分配必须计入峰值，不能只统计 workspace；若超出 1.5× 门槛，先排查中间张量的生命周期与复用，不通过缩小验收规模规避。

### 覆盖要求

| 维度 | 覆盖内容 |
| --- | --- |
| 固定用例 | native 200 条（ordinary 191 / special 3 / invalid 6）、torch 200 条，逐条执行 |
| 随机用例 | 两 surface 各 800 条，独立种子，生成与运行均走官方 ATK |
| reduce × 入口 | amax/amin × 函数式/`out=`/原地，共 6 种组合全覆盖 |
| dtype | FP32 34、BF16 35、FP16 21、FP64 20、int8/16/32/64 与 uint8 各 18 |
| 维数 | rank 0/1/2/3/4；`dim` 含 0/1/2/-1/-2 |
| 布局 | contiguous 与末维 stride=2 的非连续视图；输出非连续 |
| 反向 | 仅 `self`、仅 `src`、两者同时；并列极值锚点 `case_index 24..31` |
| 非法参数 | dim 越界、index dtype、src dtype 不一致、index rank 不匹配，四类各 1–2 条 |
| 设备证据 | 三 schema 直注册表、profiler trace、无 Host 拷贝 |

### 测试工程与数据流

测试链路保持 Golden 与待测实现的独立性：

```text
官方 ATK  python -m atk case
  -> 采样原始 factor、序列化 spec（dtype/shape/stride/dim/reduce/include_self/entry/seed）
      -> 插件 materialize：按冻结规则构造 index 与数值，计算独立 CPU Golden
          -> native surface：DECEMBER_NPU_ADAPTER 模块 -> ctypes/pybind -> libopapi -> arch35 Kernel
          -> torch surface：torch.scatter_reduce -> Dispatcher PrivateUse1 -> 同一设备接口
      <- python -m atk task：逐例比对、特殊值分类统计、profiler 路由证据
```

| 环节 | 约束 |
| --- | --- |
| 设备访问 | 适配器 `execute()` / `prepare()` 必须直调真实设备接口；禁止用 numpy/CPU 计算结果 |
| `prepare()` | 返回 `harness.Operation`，提供 `phases`（forward/backward）、`reset(phase)`、`io_bytes`、`metadata`、`close` |
| 错误语义 | 非法用例返回的异常文案须命中 §3.2.1.1 的四类正则，native 与 torch 两条链路一致 |
| 路由证据 | `dispatch_dump_table` + `_dispatch_has_kernel_for_dispatch_key(...,"PrivateUse1")`；trace 内 ≥1 device Kernel 且零 H2D/D2H |
| Golden 独立 | CPU Golden 不调用待测 Kernel、不复用 Kernel 的位键/地址映射 helper |
| 输入溯源 | 逐例记录输入 SHA256、resolver 版本、比较器版本，保证可复现 |

### 结果记录

| 记录 | 必备字段 |
| --- | --- |
| run_manifest | run_id、源码 commit/diff、ATK 版本与 wheel、SoC、CANN/torch/torch_npu/op-plugin 版本、设备号、命令 |
| accuracy | case_id、seed、spec、输入 SHA256、前向与两组梯度统计、最差点、特殊值分类、最终状态 |
| performance | case、warmup、samples、Kernel 中位、Event 中位、GPU 标线、比率、判定 |
| memory | baseline、peak、extra、workspace 实测、分配追踪路径 |
| failure | 阶段、退出码、timeout/crash、原始日志、复现输入 |

运行状态区分 PASS / FAIL / ERROR / TIMEOUT / SKIPPED / NO_REF；缺失、跳过、超时不得汇总为 ALL PASS。

## 5.2 兼容性分析

1. 新增公共 C API，不改变 ops-sparse 既有算子的接口与行为。
2. Torch 侧只接管 `reduce ∈ {amax, amin}`；其他 reduce 保持目标分支既有实现，不替换、不改写。
3. 若目标分支已存在 `scatter_reduce` 的 `PrivateUse1` 注册，采用"在其分发入口增加 amax/amin 分支"的方式接入，避免重复注册导致符号冲突；合入时以目标分支已落地的公共框架为准。
4. 不修改 PyTorch/torch_npu 的 Autograd 公式与精度阈值；反向行为与固定版本保持一致。
5. 不引入仅供 950 使用的私有平行接口；`arch22`/`arch20` 不提供伪实现，也不声明支持。

## 5.3 实现与验证状态

当前为设计评审阶段，尚无合入代码。以下结论需在 P2 预研阶段实测回填，回填后本节更新为"已验证/已调整"：

| 编号 | 待实测项 | 判定标准 | 不通过时的退路 |
| --- | --- | --- | --- |
| S1 | `dav-3510` 原子 max/min（FP32/int32/int64）可用性与吞吐 | 4.2M 元素原子归约 < 1000 µs | 后端整体切 `SWEEP`，并加 q 分段减少重复扫描 |
| S2 | FP64 向量极值支持现状 | 原生可用则直接比较，否则位键 | 位键 int64 比较（本设计默认路径） |
| S3 | 目标分支 `scatter_reduce` 的 `PrivateUse1` 注册现状 | 明确"扩展 / 新增"接入方式 | 新增独立注册并在设计中说明归属 |
| S4 | 反向依赖算子（eq/gather/scatter_add/div/mask）NPU 覆盖 | 全部有 device Kernel | 补最小 device 实现，保持同一公式 |
| S5 | bool 与 complex 的原生接受情况 | 与 PyTorch 2.10 CPU 逐项一致 | 按原生结论写入支持表，不扩张范围 |
| S6 | 空 Kernel 基线时延与公共描述符类型 | 单 Kernel ≤ 8 µs；描述符与公共适配一致 | 合并阶段、对齐公共类型 |

已验证的环境事实（来自任务书与验收工程，非本实现结论）：冻结 GPU 标线 203 条、固定用例 dtype/维数/入口分布、ATK 26.9.8 与固定集 SHA256、L2 参考容量 117,440,512 字节。
