# aclSparseScatterReduce_prod 算子设计文档（Ascend 950）

- **对应任务**：[12月社区任务-aclSparseScatterReduce_prod算子开发（950）](https://www.hiascend.com/activities/task-center/details/4f286c31bbd0478f975b05c776a65773)
- **讨论帖**：[cann/ops-sparse#36](https://atomgit.com/cann/ops-sparse/discussions/36)
- **目标仓库**：`cann/ops-sparse`（`arch35` / `DAV_3510`）与 `Ascend/op-plugin`
- **参考基线**：`cann/ops-sparse` @ `fb989c6`（2026-12-09），软件基线 CANN `9.2.0-beta.2`、PyTorch `2.10.0`、`torch_npu 2.10.0.post6`
- **说明**：本文档用于设计方案评审，不含未经实机执行的数据；所有实测项均在 950PR/950DT 开发与验收阶段采集并绑定真实提交号与 SHA256。

---

## 1. 需求背景

### 1.1 需求来源

`torch.scatter_reduce(reduce="prod")` 是图神经网络（GNN）门控聚合、概率/可靠度因子乘积归约及不规则分组特征融合的核心基础算子。在当前 Ascend 950（`DAV_3510`）配套 PyTorch `2.10.0` / `torch_npu 2.10.0.post6` 环境中：

1. `op-plugin` 尚未提供 `aten::scatter_reduce.two`、`aten::scatter_reduce.two_out`、`aten::scatter_reduce_.two` 的 `PrivateUse1` NPU 后端绑定，调用时整算子回退至 CPU 执行，产生显著的 D2H/H2D 同步拷贝开销。
2. 已有 CANN 内置按轴散射算子仅覆盖部分归约模式，不满足 `scatter_reduce(reduce="prod")` 所需的两种 `include_self` 语义、全合法 dtype/非连续视图支持，以及**严禁使用 `out / in`** 的零因子精确一阶反向要求。
3. 在 `cann/ops-sparse` 中，现有 `aclsparseScatter` 为稀疏向量覆盖写入，无法表达多维 strided 张量的逐元素索引乘积归约。

### 1.2 应用价值与设计目标

本任务在昇腾 950 平台交付 `aclSparseScatterReduce_prod` 公共设备接口、Ascend C 设备实现（前向归约与无除法一阶反向）以及 PyTorch 原生 `scatter_reduce(reduce="prod")` 的三入口 NPU 后端适配：

- 打通原生 C ABI 与 PyTorch 三入口（函数式、`out=`、原地）及浮点一阶反向（`grad_self`、`grad_src`），消除 CPU 回退。
- 与 `sum` / `mean` / `amax` / `amin` 共用统一 `ops-sparse` ND 描述符、状态码、handle/stream 与 workspace 契约，不破坏公共库与已有算子的兼容性。
- 在 950PR 上通过官方 ATK 原生与 Torch 两套精度门禁（各固定 200 + 随机 800）、203 条冻结性能用例（前反向逐例 `GPU Kernel / NPU Kernel >= 0.3`）及真实 HBM 内存门禁（含 >500 MiB 大规模专项）。

---

## 2. 需求分析

### 2.1 需求描述

给定同一 NPU 设备上的输入张量 `self`、`src`、索引张量 `index`、归约轴 `dim` 与布尔属性 `include_self`：

1. 在 `ops-sparse` 中声明并真实导出 `aclSparseScatterReduce_prod`（及配套 workspace 查询、统一 ND 张量描述符与无除法反向设备入口），不使基础 `libops_sparse` 强制依赖 `libtorch` / `torch_npu`。
2. 在 `op-plugin`（或可独立加载的验收 C++ 注册目标）注册 `PrivateUse1` / `AutogradPrivateUse1` 后端，将 `torch.scatter_reduce`、`Tensor.scatter_reduce`、`Tensor.scatter_reduce_` 中 `reduce="prod"` 的前向与一阶反向路由至本算子，同时保持与其他 `reduce` 模式共存。
3. 覆盖 PyTorch 2.10 CPU 冻结参考契约下的全部合法 dtype（必验 `float32` / `bfloat16`，兼容覆盖 `float16` / `float64` / `uint8` / `int8` / `int16` / `int32` / `int64`）、任意合法维数（含 0D 标量、1D–4D 及更高维、空张量）、正负 `dim`、非连续 strided 视图及 `index.size(d) <= src.size(d)` / `index.size(d) <= self.size(d)`（`d != dim`）的合法子区域输入。

### 2.2 需求拆解

| 编号 | 拆解子项 | 关键交付与验收约束 |
|---|---|---|
| R1 | 统一公共 C ABI 与工程归属 | 复用 `aclsparseHandle_t` / `aclsparseStatus_t` / stream / workspace；定义 5 模式共享不透明 ND 张量描述符；基础库与 Torch 适配解耦 |
| R2 | 前向乘积归约 Kernel（Ascend 950） | 正确处理 `include_self=True/False`、未命中保留 `self`（不乘 `self`）、非连续 stride、子区域 `index`、特殊值（`0×Inf` / `NaN` / `±Inf` / `±0`）与高重复热点 |
| R3 | 无除法一阶反向 Kernel（Ascend 950） | 支持 `src.shape == index.shape` 的浮点输入；采用**前缀积 × 后缀积**计算排除当前因子的其余因子乘积，**严禁 `out / in`**；精确覆盖无零、单零、多零、`self==0`、未命中与空 `index` |
| R4 | Torch 三入口与 Autograd 集成 | 注册 `aten::scatter_reduce.two` / `two_out` / `_.two`；满足 `out=` 对象身份与 `requires_grad` 报错、原地版本计数/叶张量/别名约束、仅 `self` / 仅 `src` / 联合求导全 NPU 执行 |
| R5 | 精度、性能与内存门禁 | 独立 CPU FP64 Golden；FP32 `2^-13` / BF16 `2^-7` / FP16 `2^-10` / FP64 `2^-24`；203 例前反向 Kernel `>= 0.3x` GPU；HBM 额外峰值与 >500 MiB 路线（含纤维分块 `<= 112 MiB` L2） |

---

## 3. 详细设计

### 3.1 算子数学定义与边界语义

#### 3.1.1 前向公式

设归约轴规范化后为 `d = dim < 0 ? dim + rank : dim`（0D 标量允许 `dim ∈ {0, -1}`）。对 `index` 的每个有效坐标 `p`，定义目标坐标 `q` 满足：

```text
q[k] = index[p]    if k == d
q[k] = p[k]        if k != d
```

令 `S(q) = { p in valid_domain(index) | map(p) = q }`，`count(q) = |S(q)|`，则输出为：

```text
count(q) == 0:
    result[q] = self[q]

count(q) > 0 and include_self == False:
    result[q] = prod_{p in S(q)} src[p]

count(q) > 0 and include_self == True:
    result[q] = self[q] * prod_{p in S(q)} src[p]
```

关键语义约束：

- **禁止用 `self * 0` 或 `self` 初值再除法来排除 `self`**：当 `include_self=False` 且 `count(q) > 0` 时，即使 `self[q]` 为 `0`、`NaN` 或 `±Inf`，也不得参与乘积计算；当 `count(q) == 0` 时，必须逐位保留 `self[q]`（包含 `-0.0`、`NaN`、`±Inf`）。
- **子区域裁剪**：只归约 `index` 覆盖的 `src` 前缀切片 `src[0:index.size(0), ..., 0:index.size(r-1)]`；`src` 超出 `index` 的尾部与 `self` 未命中位置均不得被误读或误改。
- **空 `index`（`numel(index) == 0`）**：结果恒等于 `self`，但仍须完整执行参数校验、`out=` 元数据与对象身份校验及合法反向恒等梯度（`grad_self = grad_output`、`grad_src = zeros_like(src)`）。

#### 3.1.2 无除法一阶反向公式（前缀积 × 后缀积）

一阶反向支持 `src.shape == index.shape` 且 PyTorch 2.10 允许求导的浮点输入（`index` 不求导）。令上游梯度为 `g = grad_output[q]`，对输出位置 `q` 的命中集合按确定顺序排列为 `p_0, p_1, ..., p_{k-1}`（`k = count(q)`），对应源值 `v_t = src[p_t]`，初值 `s = self[q]`。

定义不含自身因子的组内前缀积与后缀积：

```text
prefix[0] = 1,          prefix[t] = prod_{i = 0}^{t - 1} v_i      (1 <= t <= k - 1)
suffix[k - 1] = 1,      suffix[t] = prod_{i = t + 1}^{k - 1} v_i  (0 <= t <= k - 2)
prod_all_src = prefix[k - 1] * v_{k - 1}                          (k >= 1)
```

则各输入梯度严格按下式计算（全程**无任何除法**）：

```text
# 1. grad_self[q]
if k == 0:
    grad_self[q] = g
elif include_self == False:
    grad_self[q] = 0                    # 直接赋 +0，禁止 g * 0 防止 Inf*0=NaN
else:  # k > 0 and include_self == True
    grad_self[q] = g * prod_all_src

# 2. grad_src[p_t]  (0 <= t < k)
excl_src[t] = prefix[t] * suffix[t]
if include_self == False:
    grad_src[p_t] = g * excl_src[t]
else:  # include_self == True
    grad_src[p_t] = g * (s * excl_src[t])
```

各零因子与特殊值分支的自动闭合验证：

| 场景 | `include_self=False` 结果 | `include_self=True` 结果 | 说明 |
|---|---|---|---|
| 无零因子 | `grad_self=0`, `grad_src[p_t]=g*∏_{i≠t}v_i` | `grad_self=g*∏v_i`, `grad_src[p_t]=g*s*∏_{i≠t}v_i` | 无除法放大误差，符号天然精确 |
| 仅 1 个 `src[p_z]==0`（`s≠0`） | `grad_src[p_z]=g*∏_{i≠z}v_i`，其余为 `0` | `grad_self=0`, `grad_src[p_z]=g*s*∏_{i≠z}v_i`，其余为 `0` | `prefix[z]` 与 `suffix[z]` 均不含 `v_z` |
| 仅 `self[q]==0`（`src` 无零） | `grad_self=0`, `grad_src` 正常 | `grad_self=g*∏v_i`, 所有 `grad_src[p_t]=0` | `s=0` 仅乘入 `grad_src`，不污染 `grad_self` |
| 参与因子含 `>=2` 个零 | `grad_self=0`, 所有 `grad_src=0` | `grad_self=0`, 所有 `grad_src=0` | 对任意 `t`，`prefix[t]` 或 `suffix[t]` 必含零 |
| 含 `0*Inf` / `NaN` / `±Inf` | 严格遵循 IEEE 754 乘法传播规则 | 同左 | 特殊值传播与 PyTorch 2.10 CPU 逐项核对 |

#### 3.1.3 支持数据类型与精度计算域

与任务书及官方验收脚本 `scatter.py` 对齐，完整支持以下 9 种 dtype：

| 数据类型 | 前向支持 | 一阶反向支持 | 内部计算域 | 降精度舍入模式 |
|---|---|---|---|---|
| `float32`（必验） | 支持 | 支持 | `float32` | — |
| `bfloat16`（必验） | 支持 | 支持 | `float32`（单次落地） | `CAST_RINT`（RNE，禁止 `CAST_ROUND`） |
| `float16` | 支持 | 支持 | `float32`（单次落地） | `CAST_RINT` / `CAST_NONE`（对齐 RNE） |
| `float64` | 支持 | 支持 | `float64` | — |
| `uint8` / `int8` / `int16` / `int32` / `int64` | 支持 | 不求导（按框架拒绝） | 对应整型（按模回绕语义对齐 PyTorch CPU） | — |

> **关键精度依据**：在 Ascend 950PR 上，半精度（`bfloat16` / `float16`）的累积型乘法归约若每步截回 16 位会产生严重舍入漂移与上溢（FP16 最大仅 65504）；同时 SIMT 内直接 `static_cast<float>(bfloat16_t)` 在 950PR 上存在被折叠回 bf16 的风险。因此统一采用 **SIMD MTE + `AscendC::Cast(..., CAST_NONE)` 升精度到 `float32` 计算域，全部乘积完成后以 `AscendC::Cast(..., CAST_RINT)`（round-to-nearest-even）单次写回**。

#### 3.1.4 支持形状、布局与参数约束

- 维数：支持 0D 标量与 1D–8D 常规张量（超 8D 可通过相邻连续轴合并或动态元数据数组支持）。
- 形状约束：`self.dim() == src.dim() == index.dim()`；对任意轴 `k` 有 `index.size(k) <= src.size(k)`；对 `k != d` 有 `index.size(k) <= self.size(k)`；反向额外要求 `src.shape == index.shape`。
- 索引约束：`index.dtype == int64`，所有有效元素满足 `0 <= index[p] < self.size(d)`（越界与负索引必须报错；越界检测采用设备侧原子错误标志位在合法检查时机上报，**禁止逐次回拷全量索引到 CPU**）。
- 布局与别名：支持非连续 strided 输入与输出（如验收套件中的 `storage[..., ::2]` 保护区哨兵视图，严禁破坏逻辑视图外的保护区字节）；支持合法原地精确别名（`output == self`），拒绝非法的输入输出部分内存重叠与内部自重叠输出。

---

### 3.2 公共接口与跨仓架构设计

#### 3.2.1 仓库职责与构建解耦

为严格遵循 `ops-sparse` 仓基线（`sparse/CMakeLists.txt` 与 `torch_npu/CMakeLists.txt`），避免基础算子库引入 `libtorch` 强依赖，按三层解耦交付：

| 目标仓库 / 构建目标 | 职责与交付路径 |
|---|---|
| `cann/ops-sparse`（`libops_sparse.so`） | 新增 `sparse/scatter_reduce/` 目录与 `arch35/` 实现；在 `include/cann_ops_sparse.h` 声明并导出 5 模式共享 ND 张量描述符、`aclSparseScatterReduce_prod_bufferSize`、`aclSparseScatterReduce_prod` 及无除法反向接口 `aclSparseScatterReduceBackward_prod_bufferSize` / `aclSparseScatterReduceBackward_prod`；零 `libtorch` 依赖 |
| `cann/ops-sparse`（可选 `libops_sparse_torch.so` / `torch_extension`） | 验收期独立可加载的 Torch C++ 桥接与 `PrivateUse1` / `AutogradPrivateUse1` 注册模块，供验收工程直接加载验证，不与基础库重复导出相同 C 符号 |
| `Ascend/op-plugin` | 在既有 `op_plugin/ops/opapi/ScatterReduceKernelNpuOpApi.cpp` 及注册配置中接入 `reduce="prod"` 的三入口与无除法反向分发，合入时复用目标分支公共分发归属并回归其他已合入模式 |

#### 3.2.2 统一 C ABI 与不透明 ND 描述符设计

复用 `include/cann_ops_sparse.h` 已有 `aclsparseHandle_t`、`aclsparseStatus_t`、`aclDataType`、`aclsparseSetStream`、`aclsparseGetStream`、`aclsparseSetWorkspace`、`aclsparseGetWorkspace`；与 `sum`/`mean`/`amax`/`amin` 共用一套不透明 ND 描述符 `aclsparseNdTensorDescr_t`（参考仓内 `docs/zh/develop/scatter_reduce_sum_mean_design.md` 提案并落地具体签名）：

```cpp
// 5 模式共享不透明 ND 张量描述符（仅持有元信息拷贝与借用的设备地址）
struct aclsparseNdTensorDescr;
typedef struct aclsparseNdTensorDescr* aclsparseNdTensorDescr_t;
typedef struct aclsparseNdTensorDescr const* aclsparseConstNdTensorDescr_t;

aclsparseStatus_t aclsparseCreateNdTensorDescr(
    aclsparseNdTensorDescr_t* descr,
    int32_t ndim,
    const int64_t* shape,
    const int64_t* stride,         // 元素单位步长，nullptr 表示行主序连续
    aclDataType dtype,
    void* dataPtr,
    size_t storageBytes,           // 设备存储总字节数（用于寻址越界与别名检查）
    int64_t storageOffsetElems);   // 逻辑起点元素偏移

aclsparseStatus_t aclsparseCreateConstNdTensorDescr(
    aclsparseConstNdTensorDescr_t* descr,
    int32_t ndim,
    const int64_t* shape,
    const int64_t* stride,
    aclDataType dtype,
    const void* dataPtr,
    size_t storageBytes,
    int64_t storageOffsetElems);

aclsparseStatus_t aclsparseDestroyNdTensorDescr(aclsparseConstNdTensorDescr_t descr);

// 前向 workspace 查询与执行（参数顺序严格对齐任务书逻辑契约）
aclsparseStatus_t aclSparseScatterReduce_prod_bufferSize(
    aclsparseHandle_t handle,
    aclsparseConstNdTensorDescr_t self,
    int64_t dim,
    aclsparseConstNdTensorDescr_t index,
    aclsparseConstNdTensorDescr_t src,
    bool include_self,
    aclsparseConstNdTensorDescr_t output,
    size_t* workspaceSizeInBytes);

aclsparseStatus_t aclSparseScatterReduce_prod(
    aclsparseHandle_t handle,
    aclsparseConstNdTensorDescr_t self,
    int64_t dim,
    aclsparseConstNdTensorDescr_t index,
    aclsparseConstNdTensorDescr_t src,
    bool include_self,
    aclsparseNdTensorDescr_t output);

// 无除法一阶反向 workspace 查询与执行（供 Torch Autograd 及原生反向测试调用）
aclsparseStatus_t aclSparseScatterReduceBackward_prod_bufferSize(
    aclsparseHandle_t handle,
    aclsparseConstNdTensorDescr_t self,
    int64_t dim,
    aclsparseConstNdTensorDescr_t index,
    aclsparseConstNdTensorDescr_t src,
    aclsparseConstNdTensorDescr_t grad_output,
    bool include_self,
    bool need_grad_self,
    bool need_grad_src,
    size_t* workspaceSizeInBytes);

aclsparseStatus_t aclSparseScatterReduceBackward_prod(
    aclsparseHandle_t handle,
    aclsparseConstNdTensorDescr_t self,
    int64_t dim,
    aclsparseConstNdTensorDescr_t index,
    aclsparseConstNdTensorDescr_t src,
    aclsparseConstNdTensorDescr_t grad_output,
    bool include_self,
    aclsparseNdTensorDescr_t grad_self,   // nullptr 表示跳过计算
    aclsparseNdTensorDescr_t grad_src);   // nullptr 表示跳过计算
```

Workspace 生命周期约定：

- 遵循 `aclsparse_handle_internal.h` 既有机制：当用户调用 `aclsparseSetWorkspace` 提供自定义缓冲区时，仅校验容量（不足直接返回 `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`，绝不静默替换）；未设置用户缓冲区时，通过 `aclsparseEnsureDefaultWorkspace` 按需扩容，且所有内部子缓冲按 **128 字节** 对齐切分。
- 描述符在创建时深拷贝 `shape`/`stride` 数组，不借用调用方栈内存；销毁描述符不释放调用方设备显存。

#### 3.2.3 错误码映射与异常消息契约

统一复用 `aclsparseStatus_t`，严禁引入第二套错误码：

| 校验场景 | `ops-sparse` 返回状态码 | Torch 适配层异常类型与关键字（对齐 `scatter.py` 契约） |
|---|---|---|
| `handle == nullptr` 或签名失效 | `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` | `RuntimeError` |
| `dim` 越界（`dim < -rank || dim >= rank`） | `ACL_SPARSE_STATUS_INVALID_VALUE` | `IndexError`（包含 `Dimension out of range`） |
| `index.dtype != int64` | `ACL_SPARSE_STATUS_INVALID_VALUE` | `RuntimeError`（包含 `index dtype must be int64`） |
| `self.dtype != src.dtype` 或 `output.dtype != self.dtype` | `ACL_SPARSE_STATUS_INVALID_VALUE` | `RuntimeError`（包含 `self.dtype and src.dtype must match`） |
| `index.dim() != self.dim()` 或 `src.dim() != self.dim()` | `ACL_SPARSE_STATUS_INVALID_VALUE` | `RuntimeError`（包含 `index must have the same number of dimensions`） |
| 形状越界 / 步长溢出 / 非法部分别名重叠 / 空必需指针 | `ACL_SPARSE_STATUS_INVALID_VALUE` | `RuntimeError` |
| 不支持的 dtype 或反向非法输入 | `ACL_SPARSE_STATUS_NOT_SUPPORTED` | `RuntimeError` |
| 用户 workspace 容量不足 | `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES` | `RuntimeError` |
| 显存分配失败 / 设备内核发射失败 | `ACL_SPARSE_STATUS_ALLOC_FAILED` / `EXECUTION_FAILED` | `RuntimeError` |
| `out=` 入口且启用梯度、任一输入 `requires_grad=True` | —（Torch 侧拦截） | `RuntimeError`（包含 `automatic differentiation / requires_grad`） |

---

### 3.3 核心架构与算法设计（Ascend 950 / `DAV_3510`）

#### 3.3.1 第一性原理：冲突严格局限于单条纤维

对于按轴 `dim` 的 `scatter_reduce`，任意源位置 `p` 的目标位置 `q` 仅替换第 `d` 维坐标为 `index[p]`，其余 `rank - 1` 维坐标原样保持。因此两个源元素发生写冲突，**当且仅当它们位于同一条纤维（固定全部非 `d` 维坐标，沿 `d` 维变化）且 `index` 相同**。

记 `outer = ∏_{k < d} index.size(k)`，`inner = ∏_{k > d} index.size(k)`，纤维总数 `numFibers = outer * inner`，纤维长度 `sIdx = index.size(d)`，输出轴长 `sVar = self.size(d)`。

由于写地址由运行期 `index` 决定，纯 SIMD UB-tile 范式无法对随机目标做连续向量搬运；反过来，全量拷贝、dtype 转换与连续初始化是规则流式操作。因此在昇腾 950（`DAV_3510`）上采用 **SIMD + SIMT 混合分工范式**：

- **规则流式阶段（整块拷贝、BF16/FP16 ↔ FP32 转换、归零/置 1 初始化）**：全部走 **SIMD（MTE2/MTE3 + `AscendC::Cast` / `Duplicate`）**，跑满 HBM 带宽，避免 SIMT 标量转换劣化。
- **不规则索引散射与分组归约阶段**：走 **SIMT（`__simt_vf__` / `asc_vf_call` / `asc_atomic_*`，核函数显式标注 `__vector__`）**，按场景动态选路。

#### 3.3.2 前向四路径选路决策树

针对不同纤维并行度、冲突热点密度、布局连续性与确定性开关，Host 侧在 `Tiling` 阶段确定前向执行路径（`tilingKey`）：

```text
输入 (self, index, src, dim, include_self, output, deterministic)
  ├─ [分支 0] numel(index) == 0
  │     └─ 空索引快路径：若 output != self，SIMD/Strided 拷贝 self -> output，直接返回
  ├─ [分支 1] 非连续 stride 或 非 dim 维形状不相等 (!extentsMatch)
  │     └─ Path D（通用逐维 stride 路径，优先级最高，绝不与快路混淆）
  │        - 对连续可化简轴先做维度折叠（Coalesce），再按逐维 stride 解码物理偏移
  │        - 支持原地精确别名保护（需要时先写临时缓冲再拷贝回 output）
  ├─ [分支 2] deterministic == True 或 极端热点冲突候选（如 sIdx >= 8 * sVar 且 numFibers < coreNum * 32）
  │     └─ Path C（目标分组 CSR 确定性归约路径）
  │        - 纤维内按目标桶统计 count -> 偏移前缀和 -> 顺序收集 -> 组内双层并行乘积
  │        - 零 CAS 争用活锁，100% 逐位确定性，P-002 类长尾热点高效并行
  ├─ [分支 3] numFibers >= coreNum * 64（纤维数足以铺满 950 AIV 核，!starved）
  │     └─ Path A（纤维独占 SIMT 路径 ★ 高纤维首选，如 P-003 含 2048 纤维）
  │        - 每线程独占一条纤维，沿 d 维顺序遍历 j = 0..sIdx-1
  │        - 零原子操作、零 CAS 争用、天然确定性、几乎零 workspace（include_self=False 仅需位图/命中标记）
  └─ [分支 4] 其余低纤维场景（starved，如 P-001 32 纤维 / P-002 64 纤维的均匀或中低冲突输入）
        └─ Path B（元素级并行 SIMT + CAS 原子乘路径）
           - 并行宽度从 numFibers 扩大至 numel(index)，铺满 coreNum × 1024 线程
           - FP32/INT32/INT64 直接使用 32/64 位 asc_atomic_cas 循环实现原子乘
           - BF16/FP16 叠加 SIMD FP32 累加器（SIMD Cast in -> SIMT FP32 CAS -> SIMD Cast out RINT）
           - UINT8/INT8/INT16（无 8/16 位硬件标量 CAS）：升至 32 位无符号累加器执行 32 位 CAS 模乘后截断低 8/16 位
             （二补码截断等价于模 2^w 乘法，与 PyTorch CPU 整型回绕语义逐位一致），或回落 Path A/C
```

> **针对 `include_self=False` 的无污染处理**：
>
> 1. **Path A（纤维独占）**：该纤维内对每个命中目标使用 1-bit 位图记录首次命中：首次命中直接写入 `acc[q] = promote(src[p])`（BF16/FP16 升 FP32），后续命中执行 `acc[q] *= promote(src[p])`；全部扫描结束后，命中位置以 `CAST_RINT`（BF16）写回，未命中位置保留初始 `self[q]`。彻底避开乘以 `1.0` 后的 `-0.0` 符号歧义与 `self[q]` 为 `NaN/Inf` 的污染。
> 2. **Path B（元素级并行 CAS）**：阶段 1 用 SIMD 将 `acc[0..O-1]` 置 `1.0f`、将位图 `hit_bits[ceil(O/32)]` 清零；阶段 2 元素级 SIMT 对 `acc[dst]` 做 `asc_atomic_cas` 原子乘并 `asc_atomic_or` 置位 `hit_bits`（原子 OR 吞吐高且幂等）；阶段 3 用 SIMD（或 Strided 写回）按 `hit_bits` 融合 `output[q] = hit(q) ? cast(acc[q]) : self[q]`，未命中位置零改动地保留原 `self[q]`（完整保留 `-0.0`/`NaN`/`±Inf`）。
> 3. **Path C（目标分组 CSR）**：天然按组 `q` 得知 `count(q)`，`count(q)==0` 直接搬运 `self[q]`，`count(q)>0` 仅对组内 `src` 连乘（`include_self=True` 时再乘 `self[q]`），天然杜绝任何初值污染。

#### 3.3.3 反向无除法架构：纤维分块目标分组 CSR + 双层热点并行前缀后缀积

为同时满足 **(a) 严禁 `out / in` 除法**、**(b) `long_tail` 单组高达 `32,768+` 热点不串行卡死（如 P-002）** 与 **(c) 67M 元素 >500 MiB 内存专项可控在 112 MiB L2 以内**，设计**纤维分块（Fiber-Tiled）目标分组 CSR + 双层前缀后缀积**管线：

```text
外层循环：按纤维波次 tile 切分 [f_begin, f_end)，每波次 F_tile 条纤维
          保证单波次 workspace <= W_budget（默认 <= min(96 MiB, L2 * 0.85)）
  │
  ├─ Step 1（计数 + 索引范围校验，SIMT 元素级并行）
  │    - 扫描当前波次 F_tile * sIdx 个 index，校验 0 <= ix < sVar（越界置设备错误标志）
  │    - asc_atomic_add(&counts[local_q], 1) 统计每输出位置命中数 k = count(q)
  │
  ├─ Step 2（组偏移前缀和，SIMD/分层扫描）
  │    - 对 counts[0 .. F_tile*sVar - 1] 做独占前缀和，得 offsets[0 .. F_tile*sVar]
  │    - 同步记录最大组大小 max_k（或将 k > K_SMALL 的热点组索引写入 hot_groups 队列）
  │    - 复制 offsets -> write_cursor（用于 Step 3 分桶）
  │
  ├─ Step 3（源位置分桶，SIMT 元素级并行）
  │    - 对波次内每个元素 (local_f, j)，pos = asc_atomic_add(&write_cursor[local_q], 1)
  │    - 写入 grouped_j[pos] = (uint32_t)j（若 sIdx > UINT32_MAX 则存 uint64_t）
  │    - 确定性模式或需要保序时，改为纤维内顺序分桶或组内按 j 排序
  │
  └─ Step 4（双层并行无除法前缀 × 后缀积，写回 grad_self 与 grad_src）
       ├─ Tier 1：普通组（0 <= k <= K_SMALL，默认 K_SMALL = 512）
       │    - 每 SIMT 线程负责 1 个输出位置 local_q：
       │      * k == 0：若需 grad_self，直接 grad_self[q] = grad_output[q]
       │      * k > 0 ：
       │        1) 前向扫描 t = 0..k-1：在 FP32/FP64 缓冲 prefix_buf[base + t] 写入运行前缀积 pre，
       │           并更新 pre *= load_acc(src[grouped_j[base + t]])
       │        2) 若需 grad_self：
       │           include_self ? grad_self[q] = cast(g * pre) : grad_self[q] = 0
       │        3) 若需 grad_src：反向扫描 t = k-1..0，维护运行后缀积 suf = 1（FP32/FP64）：
       │           excl = prefix_buf[base + t] * suf
       │           val  = include_self ? (g * (s * excl)) : (g * excl)
       │           写回 grad_src[grouped_j[base + t]] = cast(val)
       │           suf *= load_acc(src[grouped_j[base + t]])
       │
       └─ Tier 2：热点大组（k > K_SMALL，如 P-002 中单组 k = 32,768）
            - 将组 [base, base + k) 拆分为 M = ceil(k / B) 个连续块（B = 256）
            - Sub-pass 4a（块内局部前缀与块总积）：M 个 SIMT 线程并行扫描各自 B 元素，
              写局部前缀至 prefix_buf[base + t]，写块总积至 chunk_prod[m]
            - Sub-pass 4b（块级前缀积与后缀积）：1 个线程/warp 对长度为 M 的 chunk_prod
              计算 chunk_pre[m] 与 chunk_suf[m]，并得整组乘积 prod_all_src（写 grad_self[q]）
            - Sub-pass 4c（块内反向后缀积与写回）：M 个 SIMT 线程并行从块尾逆扫，
              初始 suf = chunk_suf[m]，每元素 excl = (chunk_pre[m] * local_pre[t]) * suf，
              乘以 g（及 include_self 时的 s）后写回 grad_src
```

**热点复杂度收益分析（以官方代表用例 P-002 为例）**：

- P-002：`src/index = [65536, 64]`，`self = [4096, 64]`，`dim = 0`，`BF16`，`pattern = long_tail`（每列 50% 即 32,768 个元素汇聚至 `index = 0`）。
- 若仅采用每输出单线程，最长串行链为 `32,768` 次依赖乘法；采用 Tier 2 分块（`B = 256`，`M = 128`）后，64 列共 `64 × 128 = 8,192` 个并行块，单线程最长串行链降至 `256 + 128 + 256 = 640` 次乘法（**串行深度缩减约 51×**）。
- 对应官方 GPU 标杆：P-002 前向 `423,075.79 µs`、反向 `847,263.17 µs`；本双层并行方案在 950PR 上拥有充裕的性能余量。

> **退化单纤维极大输入兜底**：当某极端输入 `numFibers == 1` 且单纤维 `sIdx` 本身超出目标 workspace 上限时（`W_per_fiber > W_budget`），Host 侧在 `sVar` 维引入二级目标范围分桶（将输出范围 `[0, sVar)` 切分为 `R_buckets` 段，每段仅收集落入本段的源元素），保证任意合法 shape 均无 OOM 风险。

---

### 3.4 Host 侧设计（参数校验、多核切分、UB 与 Workspace 规划）

#### 3.4.1 Host 参数校验顺序

严格按以下顺序完成前置校验（所有计算使用 64 位无符号/溢出保护运算，避免乘加溢出）：

1. 校验 `handle != nullptr` 且内部 `signature == kAclSparseHandleSignature`；通过 `aclrtGetDevice` 核对设备一致性。
2. 校验 `self` / `index` / `src` / `output`（或 `grad_output`）描述符非空、有效存储指针非空（`numel > 0` 时）及 `storageBytes` 足以覆盖 `storageOffset + max_strided_span`。
3. 校验 `ndim` 一致、`dim` 合法并规范化 `d`；校验 `index.dtype == ACL_INT64`、`self.dtype == src.dtype == output.dtype` 且位于支持矩阵内。
4. 校验逐轴形状约束：`index.size(k) <= src.size(k)`、`k != d` 时 `index.size(k) <= self.size(k)`；反向额外校验 `src.shape == index.shape`。
5. 校验内存别名：禁止 `output` 内部自重叠；禁止 `output` 与 `src` / `index` 物理重叠；`output` 与 `self` 仅允许精确原地别名（起始地址、shape、stride 完全一致），部分重叠一律返回 `ACL_SPARSE_STATUS_INVALID_VALUE`。
6. 动态查询硬件能力：通过 `PlatformAscendCManager::GetInstance()` 获取当前 950 SKU 的实际 `coreNumAiv = GetCoreNumAiv()` 与 `ubSize = GetCoreMemSize(UB)`（严禁硬编码固定核数或沿用 910B 的 192 KiB 常量）。

#### 3.4.2 多核切分与 TilingData 规划

- **动态核数与均衡划分**：对任意总任务量 `T`（纤维数 `numFibers`、元素数 `numel(index)` 或输出数 `numel(self)`），按 `blockDim = min(coreNumAiv, CeilDiv(T, grain))` 切分，采用 `base = T / blockDim`、`rem = T % blockDim` 的大核/小核均衡分配（前 `rem` 个核各多 1 份任务），杜绝尾核负载倾斜。
- **SIMT 线程配置**：在能铺满 `coreNumAiv` 的前提下选取最大合法线程档位（`256 / 512 / 1024`，通过编译期常量 `LAUNCH_BOUND` 模板特化派发），铺不满时下调每 block 线程数以将延迟受限的随机访存分散到更多 AIV 核。
- **核心 `TilingData` 字段**：

| 字段 | 类型 | 含义 |
|---|---|---|
| `tilingKey` | `uint32_t` | 编码 `(path, dtype, include_self, is_backward, need_grad_self, need_grad_src, is_strided)` |
| `coreNum` / `threadsPerBlock` | `uint32_t` | 实际发射 AIV 核数与 SIMT 每块线程数 |
| `outer` / `inner` / `sIdx` / `sVar` | `int64_t` | 规范化三段尺寸（快路径使用，`outer==1` 省一次整数除法） |
| `ndim` / `dim` | `int32_t` | 实际维数与规范化归约轴 |
| `idxShape[8]` / `selfShape[8]` | `int64_t[8]` | 通用路径逐维尺寸 |
| `selfStride[8]` / `srcStride[8]` / `idxStride[8]` / `outStride[8]` | `int64_t[8]` | 元素单位步长（通用非连续路径使用） |
| `fiberTile` / `hotspotThresh` / `chunkSize` | `int64_t` | 纤维分块波次大小 `F_tile`、热点阈值 `K_SMALL`（默认 512）与块大小 `B`（默认 256） |
| `wsOffsets[6]` | `uint64_t[6]` | Workspace 各子区 128B 对齐偏移（`acc` / `hit` / `counts` / `offsets` / `grouped_j` / `prefix_buf` / `err_flag`） |

#### 3.4.3 UB 切分与 Buffer 规划（SIMD 流式阶段）

在昇腾 950（`DAV_3510`，单核 UB 容量由 `GetCoreMemSize(UB)` 动态获取，标称 248 KiB，预留系统/TPipe/标量元数据 `H = 16 KiB` 后按可用空间核算），SIMD 辅助核（`Cast` 升/降精度、连续拷贝、`hit_bits` 条件融合写回）采用双缓冲（`BUFFER_NUM = 2`）与复用策略：

| 辅助核阶段 | UB Buffer 清单 | 复用策略 | 单核 tile 估算（`TILE = 8192` 元素） |
|---|---|---|---|
| `BF16/FP16 -> FP32` 升精度 | `inQueue` (`2 × 2B × TILE = 32 KiB`) + `outQueue` (`2 × 4B × TILE = 64 KiB`) | 无重叠（`Cast` 严禁 src/dst 别名） | `96 KiB + H <= 248 KiB`（可扩至 `TILE = 16384`，总 `192 KiB + H`，利用率约 84%） |
| `FP32 -> BF16/FP16` 降精度 + `hit_bits` 融合 | `accIn` (`2 × 4B × TILE`) + `selfIn` (`2 × 2B × TILE`) + `bitIn` (`2 × TILE/8`) + `selMask` (`TILE/8`) + `outQ` (`2 × 2B × TILE`) | `accIn` Cast 完成后复用其空间给条件选择临时量 | `TILE = 8192` 约 `130 KiB + H <= 248 KiB`（支持双缓冲满载） |

关键同步纪律（针对 950PR 实测已知陷阱）：

- `SetFlag<HardEvent::X>(eventID)` / `WaitFlag<HardEvent::X>(eventID)` 必须携带按管道类型隔离的显式 `eventID`。
- 凡涉及 **Vector 写 UB → Scalar 读 UB** 或 **Scalar 写 UB → Vector 读 UB**（特别是 `Cast` 出/入两侧），必须使用 `PipeBarrier<PIPE_ALL>()`（`PIPE_V_S` 不等待标量管道）。
- 禁止用 GM 标量 `SetValue` 作为主输出路径；SIMD 阶段所有输出必须通过 `LocalTensor` + `DataCopy` / `DataCopyPad` 写回 GM。
- 多阶段协作（如 SIMD `Cast` → SIMT 散射 → SIMD 融合写回）通过同一 `aclrtStream` 顺序发射保证跨核全局内存可见性，避免跨核不可靠的 dcache 陈旧读。

#### 3.4.4 Workspace 计算公式与 >500 MiB 内存路线规划

记 `A128(x) = ceil(x / 128) * 128`，`O = numel(self)`，`I = numel(index)`，`B_acc = (dtype == FP64 ? 8 : 4)`，`F_tile` 为单波次纤维数：

1. **前向 Workspace 上界**：
   - Path A（纤维独占，FP32/FP64/整型）：`include_self=True` 时 `W_fwd = A128(4)`（仅设备错误标志位，**128 B**）；`include_self=False` 时 `W_fwd = A128(ceil(O / 8)) + A128(4)`（1-bit 命中位图）。
   - Path A/B（BF16/FP16 升 FP32 累加）：`W_fwd = A128(4 * O) + (include_self ? 0 : A128(ceil(O / 8))) + A128(4)`。
   - 合法原地精确别名且需保护并发读时，增加 `A128(O * sizeof(T))`。
   - **67M 官方内存专项**（`src=[4194304, 16]`, `self=[262144, 16]`, FP32, `O = 4,194,304`, `I = 67,108,864`，物理 I/O 总量 `1,088 MiB > 500 MiB`）：
     - 前向 `W_fwd`（`include_self=True`）= **`128 B`**；（`include_self=False`）= **`512 KiB`**（远低于 `112 MiB` L2）。
2. **反向 Workspace 上界（纤维分块 CSR）**：
   - 单波次 `F_tile` 条纤维（每纤维输出 `sVar`、源元素 `sIdx`）：
     ```text
     W_bwd(F_tile) = A128(F_tile * (sVar + 1) * 4)        # counts / offsets
                   + A128(F_tile * sVar * 4)              # write_cursor
                   + A128(F_tile * sIdx * 4)              # grouped_j (sIdx <= 2^32-1)
                   + A128(F_tile * sIdx * B_acc)          # prefix_buf (FP32/FP64)
                   + A128(3 * ceil(F_tile * sIdx / 256) * B_acc)  # Tier-2 chunk_prod/pre/suf
                   + A128(4)                              # err_flag
     ```
   - **67M 官方内存专项代入核算**（`numFibers = 16`, `sIdx = 4,194,304`, `sVar = 262,144`, `B_acc = 4`）：
     - 单纤维需求：`1.0 + 1.0 + 16.0 + 16.0 + 0.19 ≈ 34.2 MiB`。
     - 取 `F_tile = 2`（共 8 波次）：`W_bwd(2) ≈ 68.4 MiB <= min(112 MiB, ACL_DEV_ATTR_L2_CACHE_SIZE)`；即使取 `F_tile = 3` 也仅 `~102.6 MiB < 112 MiB`。
   - 同时保留对任务书第 3.4 节两条内存验收路线的完整支持：常规规模核算 `NPU 额外峰值 <= max(16 MiB, 1.5 × GPU 额外峰值)`，>500 MiB 规模同步记录全进程真实峰值（路线 1）与片上工作区上界及 `ACL_DEV_ATTR_L2_CACHE_SIZE` 实测值（路线 2）。

---

### 3.5 Torch 三入口适配与 Autograd 集成设计

#### 3.5.1 ATen 分发与 `AutogradPrivateUse1` 拦截策略

PyTorch 2.10 原生 `scatter_reduce` 涉及三个 ATen schema：

- `aten::scatter_reduce.two(Tensor self, int dim, Tensor index, Tensor src, str reduce, *, bool include_self=True) -> Tensor`
- `aten::scatter_reduce.two_out(Tensor self, int dim, Tensor index, Tensor src, str reduce, *, bool include_self=True, Tensor(a!) out) -> Tensor(a!)`
- `aten::scatter_reduce_.two(Tensor(a!) self, int dim, Tensor index, Tensor src, str reduce, *, bool include_self=True) -> Tensor(a!)`

为严格遵守任务书“**禁止使用 `out / in` 计算反向梯度**”且不破坏其他 `reduce` 模式的 Autograd 行为，采用双键分层注册：

1. **`PrivateUse1` 键注册（前向物理执行）**：
   - 注册 `aten::scatter_reduce.two`、`aten::scatter_reduce.two_out`、`aten::scatter_reduce_.two` 至 `PrivateUse1`（满足 `scatter.py` 中 `_dispatch_has_kernel_for_dispatch_key(..., "PrivateUse1")` 强制核验）。
   - `reduce == "prod"` 路由至 `aclSparseScatterReduce_prod`；其他 `reduce` 模式在合入 `op-plugin` 时路由至目标分支既有分发，在独立验收模块中若检测到已有 `PrivateUse1` kernel 则拒绝覆盖并按需透传。
2. **`AutogradPrivateUse1` 键注册（无除法反向接管）**：
   - 对 `aten::scatter_reduce.two` 与 `aten::scatter_reduce_.two` 在 `AutogradPrivateUse1` 拦截 `reduce == "prod"`：
     - **非 `prod` 模式**：使用 `at::AutoDispatchBelowAutograd` 或 redispatch 交回框架默认 `Autograd` 实现，零侵入。
     - **`prod` 函数式入口**：当 `GradMode::is_enabled()` 且任一浮点输入 `requires_grad()` 时，构造自定义 `torch::autograd::Node`（`ScatterReduceProdBackward`），保存 `self`（仅当 `include_self=True` 或需要 shape/dtype）、`index`、`src`、归一化 `dim`、`include_self`；反向 `apply()` 按 `task_should_compute_output(0/1)` 分别传 `grad_self` / `grad_src`（支持仅 `self`、仅 `src`、联合求导）调用 `aclSparseScatterReduceBackward_prod`。
     - **`prod` 原地入口（`scatter_reduce_.two`）**：严格执行 PyTorch 原地求导前置检查（`check_inplace` 拒绝需要梯度的叶子张量与冲突视图），保存修改前的 `self` 副本（仅在反向需要时保存并计入接口成本），执行原地前向后递增版本计数器（`bump_version()`）并挂载 `ScatterReduceProdBackward`。
     - **`out=` 入口（`scatter_reduce.two_out`）**：在 `GradMode::is_enabled()` 且 `self.requires_grad() || src.requires_grad() || out.requires_grad()` 时直接抛出符合 PyTorch 契约的 `RuntimeError`（包含 `automatic differentiation / requires_grad`）。

#### 3.5.2 异步执行与流生命周期管理

- 通过 `c10_npu::getCurrentNPUStream(device_index).stream()` 获取调用线程当前流，绑定到每线程/每设备缓存的 `aclsparseHandle_t`（不同流严格串行或独立 handle 隔离，绝不篡改全局默认流）。
- 不得在算子接口内插入 `aclrtSynchronizeDevice()` 或 `.cpu()` / `.item()` 隐式主机同步。
- 若使用临时 Tensor，交由 `c10_npu` CachingAllocator 管理并在跨流使用时记录 `recordStream`，确保在非默认流与双流并发下无提前复用和显存泄漏。
- 输出张量对函数式入口一律返回连续张量（规避部分 CANN 版本在 `.cpu()` 时因非连续视图触发缺失 `StridedSlice` 二进制的已知平台陷阱）；对 `out=` 与原地入口则严格按调用方给定 `stride` 写回，并保持返回对象与调用方 `out`/`self` 身份一致。

---

### 3.6 支持硬件

| 支持的芯片版本 | 架构目录 | 涉及勾选 | 验收定位 |
|---|---|---|---|
| Ascend 950PR | `arch35`（`DAV_3510`） | √ | 正式功能、精度、性能、内存验收平台（参考 L2 `112 MiB`） |
| Ascend 950DT | `arch35`（`DAV_3510`） | √ | 兼容性与正常运行验证平台 |

---

### 3.7 算子约束限制

1. 仅支持 `self`、`src`、`index`、`output` 位于同一 NPU 设备，且 `self.dtype == src.dtype == output.dtype`；不支持跨设备混合或混合输入 dtype。
2. `index` 仅支持 `int64`，有效元素值域为 `[0, self.size(dim))`；不支持负数索引自动回绕。
3. 一阶反向仅覆盖 PyTorch 2.10 冻结允许求导的浮点类型且满足 `src.shape == index.shape`；整数类型仅支持前向；`index` 不求导；`out=` 入口不支持开启梯度记录且输入需要求导的场景。
4. 并行浮点乘积结合顺序可能引入末位舍入差异，普通模式按任务混合容差标准验收；开启确定性模式时走目标分组确定性路径（Path C）以保证逐位可复现。
5. 本算子面向昇腾 950（`DAV_3510`）SIMT/SIMD 混合架构设计，不承诺在无 SIMT 能力的早期架构（如 `arch22` / 910B）直接复用 SIMT 内核。

---

## 4. 可维可测分析

### 4.1 精度标准与验证方案

以 950PR 执行结果为待测值，独立 CPU `float64`（整型采用独立精确整数参考）按排除当前因子乘积构造 Golden，严格运行官方 ATK 流程（同一最新版 ATK wheel，执行 `python -m atk case` 与 `python -m atk task`）：

| 验收维度 | 套件与规模 | 判定标准 |
|---|---|---|
| 原生接口精度 | `accuracy_fixed_200.json`（固定 200）+ `accuracy.yaml`（随机 800） | 通过 `DECEMBER_NPU_ADAPTER` 真实调用 `aclSparseScatterReduce_prod` |
| Torch 接口精度 | `torch_accuracy_fixed_200.json`（固定 200）+ `torch_accuracy.yaml`（随机 800） | 覆盖三入口、仅 `self` / 仅 `src` / 联合一阶反向、`out=` 求导拒绝与 profiler 路由取证 |
| FP32 常规数值 | 前向与两个梯度独立判定 | `atol=rtol=2^-13`，元素匹配率 `>= 0.99`，最大有限绝对误差 `<= max(1e-2, 32*ULP(g_low))` |
| BF16 常规数值 | 前向与两个梯度独立判定 | `atol=rtol=2^-7`，元素匹配率 `>= 0.99`，最大有限绝对误差 `<= max(1e-1, 32*ULP(g_low))` |
| FP16 常规数值 | 兼容支持时 | `atol=rtol=2^-10`，元素匹配率 `>= 0.99`，最大有限绝对误差 `<= max(1e-1, 32*ULP(g_low))` |
| FP64 常规数值（任务补充） | 兼容支持时 | `atol=rtol=2^-24`，元素匹配率 `>= 0.99`，最大有限绝对误差 `<= max(1e-10, 32*ULP(g_low))` |
| 整数类型（5 种） | 前向逐元素 | 逐元素精确一致，核对边界与整数回绕行为 |
| 特殊值与异常专项 | 纳入同 JSON，报告单独统计 | 逐点核对 `NaN` 位置、`±Inf` 位置与符号、`-0.0`、未命中非有限 `self`、`include_self=False` 排除非有限 `self`、4 类非法参数错误语义 |
| 代表场景（3 个 ACC） | ACC-001 `[1024,32]->[64,32]`；ACC-002 `[513,17]->[41,17]`（无零/单零/多零/`self==0`）；ACC-003 `[5,37,129]->[5,37,23]`（3D 非连续与特殊值） | 各含 FP32/BF16 变体，全量核对只读输入与保护区逐位不变 |

### 4.2 性能标准与预算分析

冻结清单 `test_cases/official_performance.json` 共 203 例（102 例 FP32 + 101 例 BF16；73 函数式 / 65 `out=` / 65 原地；138 例含反向，合计 341 项前反向评估），预热 `>= 10` 次、正式采样 `>= 30` 次，逐例要求 `GPU Kernel 中位耗时 / NPU Kernel 中位耗时 >= 0.3`（Event 仅参考）。

已从任务随附官方 GPU 标杆 CSV（`gpu_performance_Reduce_prod.csv`，PyTorch `2.10.0 cu126`）统计全量门禁分布：

- **全量 341 项 GPU Kernel 分布**：最小 `50.39 µs`（对应 NPU 预算 `<= 168.0 µs`），P10 `75.03 µs`（NPU `<= 250.1 µs`），中位数 `165.80 µs`（NPU `<= 552.7 µs`），无低于 `50 µs` 的极短微秒用例。
- **三个代表场景标杆**：

| 用例 | 规模与属性 | GPU Kernel / Event（µs） | NPU Kernel 0.3x 达标上限（µs） | 拟命中路径 |
|---|---|---|---|---|
| P-001 | FP32, `[1024,32]->[64,32]`, `dim=0`, `include_self=False` | 前向 `86.69 / 185.02`；反向 `222.72 / 2474.89` | 前向 `<= 288.97`；反向 `<= 742.41` | Path B/D（前向）+ Tier-1 CSR（反向） |
| P-002 | BF16, `[65536,64]->[4096,64]`, `dim=0`, `include_self=True`, `long_tail` | 前向 `423075.79 / 423393.31`；反向 `847263.17 / 848458.65` | 前向 `<= 1,410,252`；反向 `<= 2,824,210` | Path C + Tier-2 热点分块扫描 |
| P-003 | FP32, `[8,256,4095]->[8,256,257]`, `dim=2`, `include_self=False` | 前向 `507.10 / 568.75`；反向 `1482.68 / 2488.32` | 前向 `<= 1,690.33`；反向 `<= 4,942.28` | Path A 纤维独占（2048 纤维）+ Tier-1 CSR |

### 4.3 内存标准与回收验证

- 全规模记录输入就绪基线、调用期间全过程真实峰值与额外峰值（覆盖 Torch `allocated`/`reserved`、ACLNN/Runtime 与 Native 分配，按物理存储去重），满足 `NPU 额外峰值 <= max(16 MiB, 1.5 × GPU 额外峰值)`。
- 物理 I/O > 500 MiB 专项（`--memory-only`，`[4194304, 16] -> [262144, 16]` FP32，总 I/O `1,088 MiB`）同步采集两路线证据：优先满足片上工作区路线 `workspace <= min(112 MiB, ACL_DEV_ATTR_L2_CACHE_SIZE)`（纤维分块 `F_tile = 2` 时前向 `<= 512 KiB`、反向 `~68.4 MiB`），同时记录与 GPU 的真实总峰值对比（`<= 1.5x`）。
- 执行 `>= 100` 轮反复创建、前向、反向、释放及双流并发压力测试，确认无显存泄漏和异常释放问题。

### 4.4 兼容性分析

- **公共头与已有算子兼容**：`aclSparseScatterReduce_prod` 为新增符号，复用已有 `aclsparseHandle_t` / `aclsparseStatus_t` / `aclsparseSetStream` / `aclsparseSetWorkspace`，不修改任何存量结构体布局或导出函数签名；与同系列 `sum`/`mean`/`amax`/`amin` 共用不透明 ND 描述符，便于后续五模式统一收敛。
- **PyTorch / `op-plugin` 兼容**：仅对 `reduce == "prod"` 启用自定义无除法反向；其他 `reduce` 模式完整透传至已有分发实现；合入 `op-plugin` 时统一维护单点注册归属并回归全模式。

### 4.5 实施与验证里程碑

| 阶段 | 核心产出 | 完成判据 |
|---|---|---|
| M1 设计评审 | 本文档提交至 `cann/cann-ops-competitions` 并闭环评审意见 | 设计文档 PR 合入 |
| M2 底座与核函数 | 私仓实现 `ops-sparse` 公共 ABI、SIMD 辅助核、四路径前向与双层无除法反向核、C++ UT | `build.sh --ops=scatter_reduce --soc=ascend950pr --run` 全绿 |
| M3 Torch 适配 | `PrivateUse1` / `AutogradPrivateUse1` 三入口注册与 `DECEMBER_NPU_ADAPTER` | `_dispatch_dump_table` 与 NPU profiler 确认前反向零 CPU 回退 |
| M4 全量验收 | 950PR 运行原生+Torch 两套 ATK 200+800、203 条性能、>500 MiB 内存追踪及 950DT 回归 | 输出 7 项 `task_submission/` 交付件与完整 SHA256/日志 |
| M5 社区合入 | 验收通过后 2 个工作日内向 `cann/ops-sparse` 与 `Ascend/op-plugin` 提交需求 Issue 与代码 PR | CI 门禁与 Committer 检视合入 |

---

## 5. 参考资料

- [ops-sparse 仓库与贡献指南](https://gitcode.com/cann/ops-sparse/blob/master/CONTRIBUTING.md)
- [op-plugin 仓库与贡献指南](https://gitcode.com/Ascend/op-plugin/blob/master/CONTRIBUTING.md)
- [生态算子混合容差标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)
- [官方 ATK 发布仓](https://gitcode.com/AscendTest/ATK)
- [PyTorch 2.10 `Tensor.scatter_reduce_` 文档](https://docs.pytorch.org/docs/2.10/generated/torch.Tensor.scatter_reduce_.html)
- [PyTorch 2.10 `native_functions.yaml` 与 `FunctionsManual.cpp`](https://github.com/pytorch/pytorch/blob/v2.10.0/torch/csrc/autograd/FunctionsManual.cpp)
- [昇腾 Ascend C 开发文档](https://www.hiascend.com/document)
