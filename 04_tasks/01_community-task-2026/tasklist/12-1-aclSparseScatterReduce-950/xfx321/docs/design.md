# aclSparseScatterReduce_amax / aclSparseScatterReduce_amin（Ascend 950）算子设计文档

# 需求背景（required）

## 需求来源

本月社区任务「aclSparseScatterReduce_amax 与 aclSparseScatterReduce_amin 算子开发（950）」任务书，要求使用 C++、Ascend C 与 ops-sparse 工程对标 PyTorch 原生 `torch.scatter_reduce`，在昇腾 950PR / 950DT 上交付两个真实导出的 aclSparse 设备接口、函数式 / `out=` / 原地三类 Torch 入口、`include_self` 两种取值以及浮点训练必需的一阶反向。配套验收工程 `test_cases/`（ATK 固定 200 条 + 随机 800 条、203 条冻结性能清单、内存专项）随任务书提供。

## 背景介绍

### 算子功能

`scatter_reduce` 按 `index` 把 `src` 的元素搬到 `self` 的目标轴坐标上，并对命中同一位置的多个源元素做归约。本任务固定两种归约：`reduce="amax"`（最大值）由 `aclSparseScatterReduce_amax` 实现，`reduce="amin"`（最小值）由 `aclSparseScatterReduce_amin` 实现。两种模式共享索引计算、比较、掩码与梯度计数逻辑，差异仅在比较方向。

```text
S(q) 为空:                output[q] = self[q]
S(q) 非空且 include_self=False: output[q] = R(src[p] for p in S(q))
S(q) 非空且 include_self=True:  output[q] = R(self[q], src[p] for p in S(q))
```

其中 `q` 为输出元素在 `dim` 轴上取 `index[p]`、其余轴与源位置 `p` 相同的逻辑坐标，`R` 为 max 或 min。归约结果只依赖命中集合，与到达顺序无关，因此重复索引（含长尾、单组大量重复）在数值上天然确定。

### 应用价值

分组极值是图神经网络邻居极值聚合（max/min pooling）、点云按体素或局部邻域提取特征、分段数据上下界统计的核心算子。极值保留每组各通道最具代表性的响应，重复索引与空分组对应真实图与点云中的不均衡连接；并列极值的梯度分配直接影响训练更新，因此原生 Torch 适配必须同时打通前向与一阶反向，模型才能沿用既有前向表达与自动微分流程。

### 与 ops-sparse 现有能力的关系

- `sparse/scatter/arch22|arch35`（`aclsparseScatter`）只做 `Y[idx[i]] = X.val[i]` 的 last-write-wins 写入，无归约、无反向，不能承载本任务语义。
- 仓库已有可复用的公共设施：`aclsparseContext`（stream + handle 级 workspace）、`aclsparse_descr_internal.h`（描述符签名校验）、参数校验链与错误码风格、`sparse/common` 下的 host 工具宏与日志、CMake 对 `sparse/**/*.cpp` 的全目录 GLOB（新增算子目录无需改构建脚本）。
- 现有稠密描述符 `aclsparseDnMatDescr` 只有 `rows/cols/ld` 二维语义，无法表达本任务要求的任意维数与合法非连续 stride，因此本设计新增统一 N 维 Tensor 描述符（见「公开接口原型」）。

# 需求分析（required）

## 需求描述

在昇腾 950（arch35）上以 Ascend C 实现 `aclSparseScatterReduce_amax` / `aclSparseScatterReduce_amin` 两个设备接口：输入 `self`、`index`、`src` 与属性 `dim`、`include_self`，输出 `output`（可与 `self` 合法别名以支持原地）。同时交付 Torch 适配：把 `aten::scatter_reduce.two`、`aten::scatter_reduce.two_out`、`aten::scatter_reduce_.two` 在 `PrivateUse1` 上的 `reduce="amax"/"amin"` 分支路由到两个设备接口，并复用 PyTorch Autograd 提供 `grad_self`、`grad_src`。

## 需求拆解

1. **两个真实导出接口**：固定名称 `aclSparseScatterReduce_amax` / `aclSparseScatterReduce_amin`，统一描述类型、公共 ABI、错误码与当前流约定，头文件、导出清单、调用示例齐备。
2. **统一 Tensor 描述**：携带 data、ndim、shape、stride、dtype、device、存储偏移，支持标量（0 维）、1~4 维及更高维、合法非连续视图，输出与输入同 dtype/device。
3. **完整前向语义**：两种 `include_self`；空 `index`、空分组、重复索引、单组海量重复；`out=` 写入调用方缓冲；原地 `output == self`。
4. **一阶反向**：`src.shape == index.shape` 时按冻结 PyTorch 版本的计数、比较、`gather`、掩码与除法口径计算 `grad_self`、`grad_src`，`index` 不求导；并列极值、`self` 等于结果、被排除的 `self` 三个边界必须逐点一致。
5. **dtype 矩阵**：FP32、BF16 为主验收类型；FP16、FP64、int8/16/32/64、uint8 纳入合法集合并按混合容差验收；bool 按冻结版本实测的支持情况纳入支持表；complex 保留原生「不支持」错误语义。
6. **精度**：前向对整数与 bool 逐元素 bit-exact；浮点按混合容差；NaN/Inf/±0 按固定规则单列统计；反向按 `grad_self` / `grad_src` 分别判定，任一不达标整例失败。
7. **性能**：203 条冻结性能用例逐例满足 `GPU Kernel 中位数 / NPU Kernel 中位数 >= 0.3`，前向与合法反向分别判定，同一次调用关联的全部 kernel 求和后取至少 30 次采样中位数。
8. **内存**：额外峰值不超过 `max(16 MiB, 1.5 × GPU 对照额外峰值)`；输入输出物理存储超过 500 MiB 的专项按「真实峰值 ≤ 1.5×GPU」或「workspace ≤ min(112 MiB, L2 实测容量)」择一交付证据。
9. **可验收性**：ATK 固定 200 条、随机 800 条入口；独立 CPU Golden；Dispatcher 与 profiler 证据证明三个 ATen 入口与两个设备接口可达且无 CPU 计算回退。

# 详细设计（required）

## 算子分析

### 数学公式

设 `self`、`index`、`src` 维数相同（记 `n = self.dim()`），`d = dim`（规范化后 `0 <= d < n`），`strideO` 为 `output` 的 stride（元素为单位），则第 `p` 个有效源位置（`p` 遍历 `index` 的全部元素）的输出线性偏移为

```text
q(p) = index[p] * strideO[d] + Σ_{k != d} coord_k(p) * strideO[k]
```

输出按分组极值定义为

```text
output[q] = self[q]                                  , S(q) = ∅
output[q] = R{ src[p] : q(p) = q }                    , S(q) ≠ ∅, include_self = False
output[q] = R( self[q], { src[p] : q(p) = q } )       , S(q) ≠ ∅, include_self = True
R = max（amax）或 min（amin）
```

前向的浮点比较语义与冻结 PyTorch 版本对齐（本地 `torch 2.14.1+cpu` 实测，2.10.0 在验收环境复测）：

| 语义 | 规则 | 实测 |
|---|---|---|
| NaN | 双向传播：任一操作数为 NaN 则结果 NaN | `amax(1, NaN)=NaN`、`amin(1, NaN)=NaN` |
| ±0 平手 | `std::max` / `std::min` 语义，平手保留累加器（先前）操作数的符号 | `amax(+0,-0)=+0`、`amax(-0,+0)=-0`、`amin(+0,-0)=+0` |
| 有序比较 | `amax: a < b ? b : a`，`amin: b < a ? b : a` | 与上式一致 |
| 空 index | 输出逐元素等于 `self`，metadata 全量校验 | 返回 `self` 的拷贝 |
| 标量输入 | 0 维按单元素轴处理（`dim=0` 合法） | `scatter_reduce(tensor(2.),0,tensor(0),tensor(3.))` 成功 |
| 越界索引 | 设备侧断言错误 | `RuntimeError: index 5 is out of bounds for dimension 0 with size 3` |
| complex | 原生拒绝 | `NotImplementedError ... not implemented for 'ComplexFloat'` |
| `out=` + `requires_grad` | 框架拒绝 | `RuntimeError: functions with out=... don't support automatic differentiation` |

### 一阶反向公式

设 `g = grad_output`，`o = output`（前向结果），`M_self[q] = (self[q] == o[q])`，`M_src[p] = (src[p] == o[q(p)])`，`C[q] = Σ_{p: q(p)=q} M_src[p]`，则冻结版本口径为

```text
D[q]          = M_self[q] + C[q]                 // self 与结果相等也计入分母
distributed   = g[q] / D[q]                      // D >= 1，无除零
grad_self[q]  = M_self[q] * distributed[q]       ，且当命中且 include_self=False 时清零
grad_src[p]   = M_src[p] * distributed[q(p)]
```

该口径已实测确认：`self=[2]`、`src=[2,2]`、`index=[0,0]`、`include_self=False`、上游梯度 1 时 `grad_self=[0]`、`grad_src=[1/3,1/3]`（`D = 1 + 2 = 3`）；`src` 三个 2 时 `grad_src` 各 1/4（`D = 4`）。三项梯度之和小于上游梯度，这是冻结版本的既定分配，验收须保留。反向实现必须逐位复刻「分母计入被排除的 self、随后用掩码清零」的顺序，不能先清零再计数。

### 公开接口原型

现有二维 `aclsparseDnMatDescr` 无法表达本任务的任意维数与 stride，新增统一 Tensor 描述符（增量加入 `include/cann_ops_sparse.h`），并复用既有 handle/stream/workspace 设施：

```cpp
typedef struct aclsparseDnTensorDescr* aclsparseDnTensorDescr_t;
typedef struct aclsparseDnTensorDescr const* aclsparseConstDnTensorDescr_t;

// 统一 N 维稠密 Tensor 描述：data + ndim + shape[] + stride[] + dtype + device
aclsparseStatus_t aclsparseCreateDnTensor(
    aclsparseDnTensorDescr_t* tensorDescr, int64_t ndim,
    const int64_t* shape, const int64_t* stride,
    void* data, aclDataType valueType, int deviceId);
aclsparseStatus_t aclsparseCreateConstDnTensor(
    aclsparseConstDnTensorDescr_t* tensorDescr, int64_t ndim,
    const int64_t* shape, const int64_t* stride,
    const void* data, aclDataType valueType, int deviceId);
aclsparseStatus_t aclsparseDnTensorGet(aclsparseDnTensorDescr_t t, int64_t* ndim,
                                       int64_t* shape, int64_t* stride,
                                       void** data, aclDataType* valueType);
aclsparseStatus_t aclsparseDnTensorDestroy(aclsparseDnTensorDescr_t tensorDescr);

// 本任务的两个真实导出接口（名称、大小写与任务书一致）
aclsparseStatus_t aclSparseScatterReduce_amax(
    aclsparseHandle_t handle, aclsparseConstDnTensorDescr_t self, int64_t dim,
    aclsparseConstDnTensorDescr_t index, aclsparseConstDnTensorDescr_t src,
    bool include_self, aclsparseDnTensorDescr_t output);
aclsparseStatus_t aclSparseScatterReduce_amin(/* 同上 */);

// workspace 查询（前向 / 反向分别返回；反向仅在需要梯度时申请）
aclsparseStatus_t aclSparseScatterReduceGetBufferSize(
    aclsparseHandle_t handle, aclsparseConstDnTensorDescr_t self, int64_t dim,
    aclsparseConstDnTensorDescr_t index, aclsparseConstDnTensorDescr_t src,
    bool include_self, aclsparseDnTensorDescr_t output, size_t* bufferSize);

// 反向入口（供 Torch Autograd 节点调用，index 不产生梯度）
aclsparseStatus_t aclSparseScatterReduceBackward_amax(
    aclsparseHandle_t handle, aclsparseConstDnTensorDescr_t self, int64_t dim,
    aclsparseConstDnTensorDescr_t index, aclsparseConstDnTensorDescr_t src,
    aclsparseConstDnTensorDescr_t output, aclsparseConstDnTensorDescr_t gradOutput,
    bool include_self, aclsparseDnTensorDescr_t gradSelf, aclsparseDnTensorDescr_t gradSrc);
```

约定：

- 设备接口采用异步语义，执行绑定 `handle` 绑定的当前 stream（`aclsparseGetStream`），同步由调用方负责；workspace 优先取 `aclsparseGetEffectiveWorkspace`（用户可用 `aclsparseSetWorkspace` 显式提供），未提供时按查询结果走 handle 级默认 workspace。
- 反向入口的 `output` 为前向结果（原地模式下即 `self` 本身），用于重建 `M_self`，避免依赖额外中间量。
- 状态码沿用 `aclsparseStatus_t`：句柄空 → `HANDLE_IS_NULLPTR`；参数/形状/dtype/别名非法 → `INVALID_VALUE`；dtype 组合原生不支持（complex）→ `NOT_SUPPORTED`；workspace 不足 → `INSUFFICIENT_RESOURCES`；设备断言失败 → `EXECUTION_FAILED`。

### 支持的数据类型与形状

| 类别 | dtype | 前向 | 反向 | 比较实现路径 |
|---|---|---|---|---|
| 浮点（主验收） | FP32 | √ | √ | 原生 32 位 max/min + NaN 掩码修正 |
| 浮点（主验收） | BF16 | √ | √ | 升 FP32 比较（无损），结果回落 BF16 |
| 浮点 | FP16 | √ | √ | 升 FP32 比较（无损），结果回落 FP16 |
| 浮点 | FP64 | √ | √ | 位序单调映射后按 64 位整数比较（见「比较语义实现」） |
| 整数 | int8/int16/int32 | √ | √ | 升 int32 比较 |
| 整数 | int64 | √ | √ | 高低 32 位字典序比较 |
| 无符号 | uint8 | √ | √ | 升 int32 比较（值域无损） |
| 布尔 | bool | √（0/1 路径） | √ | 按 int8 0/1 比较，结果回落 bool |
| 复数 | complex64/128 | × | × | 原生 `NotImplementedError`，适配层同语义拒绝 |

- `index`：int64 为验收固定位宽（ATK 全量用例均为 int64）；int32 在冻结版本实测可接受，设备接口保留 int32 快速路径，其他位宽与浮点一律拒绝。
- 维数：0（标量，按 `[1]` 规范化）到 4 维为验收覆盖范围；设备实现按 `MAX_TENSOR_DIM = 8` 支持更高维，超出返回 `INVALID_VALUE`。
- shape 约束（host 校验，与原生一致）：三者维数相同；对所有 `k` 有 `index.size(k) <= src.size(k)`；对 `k != dim` 有 `index.size(k) <= self.size(k)`；`src` 沿 `dim` 轴的尺寸决定有效区，`index` 只遍历其自身 shape，因此 `src` 可以大于 `index`。

### 参数与属性

| 参数 | 输入／输出／属性 | 描述 | 数据类型 | 排布 | 异常行为 |
|---|---|---|---|---|---|
| `handle` | 输入 | 上下文、device 与 stream | `aclsparseHandle_t` | — | 空 → `HANDLE_IS_NULLPTR` |
| `self` | 输入（原地时兼输出） | 初值与空分组保留值 | DnTensor，10 dtype 白名单 | 合法 strided | 空/签名错/dtype 不在集合/device 不一致 → `INVALID_VALUE` |
| `dim` | 属性 | 归约轴，支持负轴 | int64 | — | 越界 → `INVALID_VALUE`（Torch 层映射为 `RuntimeError: dimension out of range`） |
| `index` | 输入 | 每个源元素的目标轴坐标 | int64（int32 快路径） | 合法 strided | 位宽/维数/越界（设备断言）拒绝 |
| `src` | 输入 | 候选极值 | 与 self 一致 | 合法 strided | dtype 不一致 / 维数不同 → `INVALID_VALUE` |
| `include_self` | 属性 | 命中位置是否纳入初值 | bool | — | — |
| `output` / `out` | 输出 | 归约结果 | 与 self 一致 | 合法 strided | shape ≠ self.shape、dtype/device 不一致、与 `index`/`src` 重叠 → `INVALID_VALUE` |
| `grad_output` | 反向输入 | 上游梯度 | 与 self 一致 | 合法 strided | shape/dtype/device 错误拒绝 |
| `grad_self`、`grad_src` | 反向输出 | 两个输入梯度 | 与对应输入一致 | 合法 strided | 同上 |

### 校验顺序（host）

固定为：`handle == nullptr` → 描述符签名/空指针 → dtype 白名单与三方一致 → `dim` 规范化与范围 → 维数与 shape 规则 → `index`/`src`/`output` 指针非空（元素数为 0 时允许空指针并早退）→ 输出与 `index`/`src` 的别名重叠检查（`output == self` 合法，其余重叠拒绝）→ 规模上界（`self.numel()`、`nnz` ≤ `INT32_MAX`，设备偏移按 32 位算术）；越界索引由设备断言报告，不在 host 侧做 D2H 校验。

## 算子实现

### 总体方案

核心矛盾是「同一输出位置可能被多个源元素命中」，必须在设备侧完成冲突归约。方案采用**按目标偏移排序 + 分段归约**：

```text
前向：copy self→output（别名时跳过）
      K1 计算键值：(q(p), p)，q 为 32 位输出线性偏移
      K2 按 q 升序的稳定基数排序（携 p 一起置换）
      K3 分段归约：每段对应一个输出位置，段内取 max/min，写 output[q]
反向：B1 由排序结果构造 M_src、C[q]，写 grad_src
      B2 按输出并行计算分母与 distributed，写 grad_self（含 include_self 清零）
```

选择排序而非原子操作的原因：

1. **确定性**：稳定排序使段内顺序恒为 `p` 升序，与 CPU Golden 的 `ufunc.at` 累加顺序一致；NaN 传播与 ±0 平手结果因此可复现，不存在原子竞争的顺序不定性。
2. **反向复用**：反向需要的 `C[q]`、`M_src[p]` 与 `grad_src[p]` 天然按段得到，`grad_self` 可用同一份分组计数重建，避免再次扫描全量 `src`。
3. **可移植**：不依赖具体 SoC 是否提供 64 位 / 浮点 GM 原子 max，也不依赖原子返回值（Ascend 的 `DataCopy` 原子模式不返回旧值，无法完成「配位写入」）。
4. **规模可控**：全部 203 条性能用例 `nnz <= 4194304`（`65536×64`），排序 workspace 约 52 MiB，满足 112 MiB 上限。

对超过 workspace 预算的极大规模（内存专项 `src = [4194304,16]`，`nnz = 67,108,864`）提供 **Plan R（区间重扫）**：按输出偏移把 `output` 划分给各核，每核重扫全量 `nnz` 只处理落在自己区间的元素。workspace 为 0，时间成本 `O(nnz × cores)`；该规模不在性能清单内，仅内存专项使用，从而在「不超额外内存」与「可用性」之间取得平衡。两套 Plan 输出语义与确定性完全一致，由 tiling 选择。

### Host 侧设计

1. **描述符解析与规范化**：从 `DnTensorDescr` 取 `ndim/shape/stride/data/dtype`；`ndim==0` 时按 `shape=[1], stride=[1]` 规范化；负 `dim` 加 `ndim`；预计算遍历三元组
   - `outer = Π_{k<dim} index.size(k)`，`inner = Π_{k>dim} index.size(k)`，
   - output 偏移增量 `oStepOut[k] = strideO[k]`（`k>dim`）与 `outerStepOut[k] = size_k(size(k)) * strideO[k]`（`k<dim`），
   - src 侧同构地由 `src` 的 stride 与 `index` 的 shape 生成。全部用 int64 计算并在入口处做 32 位可表示性检查。
2. **dtype 分发**：`dtype → (compare family, element bytes, align elems)` 表驱动；`family ∈ {FP32, FP16, BF16, FP64, INT32, INT64, BOOL}`，同一 family 共用一套模板实例，`kernel_do` 按 family 分发，避免 10 份 kernel 膨胀。对齐元素数：int8/bool 32、fp16/bf16 16、fp32/int32 8、int64/fp64 4。
3. **tiling**：`ScatterReduceTilingData`（值传递下发，0 额外 device 内存）包含
   `nnz, outer, inner, dim, sizes/stride 摘要, include_self, plan, blockNum, tileInner, coreNnzOffset[64], coreNnzCount[64], coreOutOffset[64], coreOutCount[64], histBins, radixBits`。
   核数取 `ACL_DEV_ATTR_VECTOR_CORE_NUM` 动态查询并 clamp 到 `SR_MAX_CORE_NUM = 64`；`tileInner` 取不小于「每核元素数」的 2 的幂，上与 `SR_TILE_MAX = 8192` 及 dtype 对齐元素数对齐。
4. **workspace 规划**：见「内存与 workspace」；`Plan R` 时为 0。
5. **下发**：`aclSparseScatterReduce*` 只做校验 + tiling + 一次 `scatter_reduce_kernel_do` 调用（Plan S 内部用 `SyncAll` 串起 4 趟 radix，避免多 launch 开销），stream 取自 handle；`GetBufferSize` 为纯查询，无阶段副作用。

### Kernel 侧设计

单 launch 内核，按 `blockIdx` 做核间划分，核内 `TQue` 双缓冲（`BUFFER_NUM = 2`）重叠 MTE2 与 VEC/MTE3。

**K1 键值计算**：以 `index` 的 `(outer × inner)` 网格遍历，内层用第三层循环 + 累加器实现免除法地址递推（`p` 的线性化只做加/减，不做 div/mod）；每个元素读 `index[p]`（int64）与 `src` 无关，写出 `key[q] = q`、`payload[p] = p`。同一遍内做越界检查：`index[p] < 0 || index[p] >= self.size(dim)` 时调用 `Trap()`，错误语义与 PyTorch 设备断言一致。
**K2 稳定基数排序**：8 bit × 4 趟 LSD，256 bin 直方图，键 `q < INT32_MAX` 保证 4 趟覆盖；`payload` 与 `key` 同步置换，稳定排序保证同 `q` 内 `p` 升序；每趟前后 `SyncAll()` 做全核屏障，直方图与前缀和在片上完成（每核 2 KB）。
**K3 分段归约**：每核取 `[coreNnzOffset, +coreNnzCount)` 的排序结果；段起点通过向左扫描到首个不同 `q` 的相邻元素确定（O(段长) 且不重复归约）；段内按 `payload` 取 `src[p]`（gather，地址由 stride 表算出），向量化两两归约并套用 NaN 掩码；`include_self=True` 时再与 `self[q]` 合并。`output` 在 K0 已复制 `self`，因此空分组无需额外处理。
**B1 掩码与 grad_src**：`grad_src` 先整段清零（覆盖 `src` 有效区，含大于 `index` 的区域）；对每个段读 `output[q]`，统计 `C[q] = Σ (src[p] == output[q])` 写入稠密计数缓冲，并把 `M_src[p] * distributed[q]` 通过 `payload` 散射写回 `grad_src`（每个 `p` 恰好属于一个段，无写冲突，天然确定）。
**B2 grad_self**：按 `output` 元素并行：`M_self = (self[q] == output[q])`，`hit = (count[q] > 0)`，`D = M_self + C[q]`，`grad_self = M_self ? grad[q]/D : 0`，并在 `hit && !include_self` 时清零。

**tiling key**：`TK = plan(2) | dim 位置(2: 尾轴/非尾轴) | compare family(3) | include_self(1)`。`dim == 末轴` 时 K1/K3 的内层读写在 `src` 与 `output` 上都连续，走 `DataCopyPad` 快路径；否则走带步长的 `Gather`/`Scatter` 路径。尾块用标量路径收尾（`DataCopy` 以 32 B 为粒度会截断尾部，必须显式标量补齐），`LocalTensor` 一律按值传递并在使用后 `FreeTensor`，避免跨 launch 死锁。

### 比较语义实现

| family | 实现 |
|---|---|
| FP32 | `Max`/`Min` 向量指令；`isnan(a)∨isnan(b)` 时改写为规范 qNaN（`0x7FC00000`）；平手保留累加器符号即指令语义 |
| BF16/FP16 | `Cast` 到 FP32 → 同上 → `Cast` 回原 dtype（升位无损，比较结果精确） |
| INT32 / BOOL / uint8 / int8 / int16 | `Cast` 到 int32 → `Max`/`Min` → 回写原 dtype |
| INT64 | 拆高低 32 位，先比高位，再比低位（`Compare + Select`），有符号语义由高位比较保证 |
| FP64 | 免 FP64 运算：把 IEEE-754 double 位型做单调映射（符号位为 1 时按位取反，否则置符号位）得到 uint64 有序键，再按 INT64 的字典序比较，最后反映射回 double；NaN 位置单独掩码传播 |

「键值化比较」还带来一个附带收益：FP64 在无 FP64 算力单元的情况下也能与前向语义严格一致（比较本身只依赖位型，不做任何舍入）。

### Tiling 与分核策略

| 常量 | 值 | 说明 |
|---|---|---|
| `SR_MAX_CORE_NUM` | 64 | tiling 定长数组容量，与 `SCATTER_MAX_CORE_NUM` 对齐 |
| `SR_TILE_MAX` | 8192 | 单核单趟元素上限（按 UB 与双缓冲推导） |
| `SR_RADIX_BITS` | 8 | 4 趟覆盖 32 位；直方图 256 bin × 2 KB |
| `SR_PLAN_S_MAX_NNZ` | 5242880 | Plan S 上限：按最坏口径 `20 B/nnz`（`N_out <= nnz`）计 ≤ 100 MiB |
| `SR_STAGE_BYTES` | 32768 | `self→output` 复制与段内宽化的片上暂存 |
| `SR_ALIGN_ELEMS` | 8 | 32 B / 4 B，`DataCopyPad` 左 padding 对齐口径 |

分核：`blockNum = min(ceil(nnz / SR_TILE_MAX), queryCores, SR_MAX_CORE_NUM)`，剩余均分到前 `remainder` 个核；输出侧（K0、B2）按 `output.numel()` 均分，两套 `coreOffset/coreCount` 同时下发，避免核间二次同步。

### 确定性与乱序安全

- 前向：`max/min` 满足结合律与交换律，稳定排序固定了段内次序，重复索引不影响结果位型。
- 反向：`grad_src[p]` 由唯一段写入；`grad_self[q]` 只依赖 `C[q]` 与 `M_self[q]`，与调度顺序无关。
- 原地：`output == self` 时 K0 跳过复制，K3 对每个 `q` 先读 `self[q]` 再写 `output[q]`，`q` 之间无依赖，故原地安全；`output` 与 `index`/`src` 重叠在 host 侧拒绝。
- 多流：全部中间量在本次调用的 workspace 内，handle 级 workspace 与 stream 绑定；并发调用由调用方为每个 stream 提供独立 workspace（`aclsparseSetWorkspace`），文档与示例给出该约束。

### 异常处理

| 场景 | host 返回 / 设备行为 |
|---|---|
| 空 handle | `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` |
| 空描述符、签名不匹配、`dim` 越界、`index` 位宽不支持、shape 规则违反、dtype 不一致、`output` 与 `index`/`src` 重叠 | `INVALID_VALUE` |
| complex dtype | `NOT_SUPPORTED`（Torch 层转 `NotImplementedError`，与原生气泡一致） |
| 规模超 32 位可表示范围 | `INVALID_VALUE` |
| workspace 不足 | `INSUFFICIENT_RESOURCES` |
| 索引越界 | 设备 `Trap()`，kernel 失败上报 `EXECUTION_FAILED`（与 PyTorch 设备断言同性质） |
| 空 `index` / `nnz == 0` | 早退 `SUCCESS`：`output = self`，不写 `src`/`index`，仍校验全部 metadata |

### 性能预算与优化方案

判定口径：`GPU Kernel 中位数 / NPU Kernel 中位数 >= 0.3`，即 NPU 中位数上限为 GPU 的 3.33 倍。

| 用例 | 规模 / 属性 | GPU 前向 (µs) | NPU 前向上限 (µs) | 前向估算 (µs) | GPU 反向 (µs) | NPU 反向上限 (µs) | 反向估算 (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|
| P-001 | amax FP32 `[1024,32]`, self `[37,32]`, dim=0 | 56.03 | 186.8 | ~30 | 42.15 | 140.5 | ~35 |
| P-002 | amin BF16 `[65536,64]`, self `[4096,64]`, dim=0, 原地 | 1044.31 | 3481.0 | ~180 | 321.06 | 1070.2 | ~120 |
| P-003 | amax FP32 `[16,4095,64]`, self `[16,257,64]`, dim=1 | 238.55 | 795.2 | ~170 | — | — | — |

估算口径：HBM 有效带宽按 2.3 TB/s；P-002/P-003 的 `nnz = 4.19 M`，radix 4 趟流量 `64 B/元素 ≈ 268 MB`，K1/K3 各约 `16 B/元素 ≈ 67 MB`，K0 约 2 MB，总计约 `400 MB → ~175 µs`；P-001 只有 32768 元素，以 kernel 数为主（K0+K1+radix+K3 共 4 个 launch，约 4×5 µs + 10 µs 工作量）。扩展集 200 条规模为 `{128, 513, 2048, 8192} × 32`，最大 `nnz = 262144`，时间由 launch 与固定开销主导，预算余量同样在 5 倍以上。

优化手段（按收益排序）：单 launch + `SyncAll` 合并 radix 各趟；K1 的地址递推免除法；`dim` 末轴快路径走连续 `DataCopyPad`；段内归约按 8192 元素批处理维持双缓冲；BF16/FP16 升 FP32 比较后立即回落，只驻留 4 B/元素。

### 内存与 workspace

`Plan S` 的 workspace 公式（`nnz` 为 `index.numel()`，`N_out` 为 `output.numel()`）：

```text
W = 12 * nnz            // key 双缓冲 8 B + payload 单侧 4 B（另一侧为持久 perm）
  + 8  * N_out          // 每个输出位置的 count / equal-count（int32）
  + 2^8 * 4 * 2         // 两趟直方图（片上为主，全局兜底）
  + 32 * coreNum        // 对齐与核级标量
  向上对齐到 32 B
```

- 最大性能用例 `nnz = 4,194,304`、`N_out = 262,144` → `W ≈ 48.0 + 2.0 MiB ≈ 50.0 MiB`，低于 112 MiB（117,440,512 B）上限；`GetBufferSize` 返回值同时受设备 `ACL_DEV_ATTR_L2_CACHE_SIZE` 实测值约束，报告记录原始字节数。
- 反向的 `perm`（int32，`4 B/nnz`）由 Autograd 节点作为 saved tensor 持有，生命周期与输入一致；不额外计入 handle workspace，但计入额外峰值（`nnz = 4.19 M → 16.8 MiB`）。
- 内存专项（`nnz = 67,108,864`）：走 `Plan R`，workspace 为 0，避免 800 MB 级临时分配；此时按任务书路线 1 交付「NPU 真实峰值 ≤ 1.5×GPU 真实峰值」的分配追踪，报告 baseline / peak / extra 三段数据。
- 全部中间量在调用结束即可复用，无跨调用缓存；重复创建、执行、反向、释放与多 stream 并发后的资源回收在内存日志中留证。

### 支持硬件

| 芯片 | 用途 |
|---|---|
| Ascend 950PR | 功能、精度、性能、内存正式验收 |
| Ascend 950DT | 兼容性运行 |
| Atlas A2/A3 | 不在本任务范围（`arch22` 保持现状，新算子仅落 `arch35`） |

### 算子约束限制

1. `index` 位宽固定 int64（int32 为兼容快路径）；`index` 为整数类型，不参与求导。
2. 反向仅在 `src.shape == index.shape` 且 dtype 为浮点时提供，与任务书一致；`out=` 入口在启用梯度且输入需要梯度时由 Torch 层拒绝。
3. workspace 上限：`Plan S` 要求 `nnz <= 5,242,880`；超出自动退化为 `Plan R`（时间换空间），无功能差异。
4. 单个 Tensor 维数上限 `MAX_TENSOR_DIM = 8`；元素总数不超过 `INT32_MAX`。
5. `output` 只允许与 `self` 别名（原地），与 `index`/`src` 的任何重叠均拒绝。
6. 不支持 complex：与冻结 PyTorch 版本的 `NotImplementedError` 一致。

### 代码落点与构建接入

| 位置 | 内容 |
|---|---|
| `include/cann_ops_sparse.h` | 增量声明：`aclsparseDnTensorDescr_t`、`aclsparseCreateDnTensor` / `aclsparseCreateConstDnTensor` / `aclsparseDnTensorGet` / `aclsparseDnTensorDestroy`、`aclSparseScatterReduce_amax` / `_amin`、`aclSparseScatterReduceGetBufferSize`、`aclSparseScatterReduceBackward_amax` / `_amin` |
| `sparse/scatter_reduce/arch35/scatter_reduce.h` | tiling 结构、常量、描述符内部视图与校验结构 |
| `sparse/scatter_reduce/arch35/scatter_reduce_host.cpp` | 校验链、shape/stride 推导、tiling、workspace 规划、launch |
| `sparse/scatter_reduce/arch35/scatter_reduce_kernel.h` | `scatter_reduce_kernel_do` 声明（host/kernel 共用，`GM_ADDR` 兜底定义） |
| `sparse/scatter_reduce/arch35/scatter_reduce_kernel.cpp` | K0–K3 / B1–B2 kernel、`SyncAll` 编排、`kernel_do` 按 family 分发 |
| `sparse/scatter_reduce/arch35/scatter_reduce_sort.h` | 设备侧稳定基数排序与直方图/前缀和工具（仅本算子内联使用） |
| `sparse/scatter_reduce/torch_extension/{__init__.py, scatter_reduce.py, csrc/scatter_reduce_npu.cpp}` | Torch 三层适配与注册（见下） |
| `test/scatter_reduce/arch35/` | 设备接口 UT、边界与错误码用例 |
| `test/scatter_reduce/torch_npu/` | 三层入口、别名、版本计数、反向用例 |

构建：`sparse/CMakeLists.txt` 对 `sparse/**/*.cpp` 全目录 GLOB 并按 `SOC_ARCH_DIRS` 选取 `arch35`，新增目录自动进入 `libops_sparse`，无需改构建脚本；`torch_extension/csrc` 由 PyTorch JIT 单独编译，同样自动收集。导出符号在 `include` 声明后由库默认可见性导出，符号清单在 PR 中给出 `nm -D` 结果。

### Torch 适配与注册

1. **设备侧适配**（`csrc/scatter_reduce_npu.cpp`）：把 ATen Tensor 的 `sizes()`、`strides()`、`storage_offset()`、`data_ptr()` 组装为 `DnTensorDescr`，按 `reduce` 选择 `_amax` / `_amin` 入口，输出用 `at::empty_like(self)`（`out=` 直接用调用方 Tensor），workspace 通过 `c10_npu` 的 stream 绑定与 `aclsparseSetWorkspace` 提供，临时缓冲由 `at::empty` 分配以纳入框架内存统计。
2. **分发注册**：公共框架已合入时随 op-plugin 的 `scatter_reduce` 分支落地；独立交付时用 `torch.library.Library("aten", "IMPL", "PrivateUse1")` 注册 `scatter_reduce.two`、`scatter_reduce.two_out`、`scatter_reduce_.two` 三个 schema，保证 `_dispatch_has_kernel_for_dispatch_key(schema, "PrivateUse1")` 为真。
3. **Autograd**：用自定义 `torch.autograd.Function`（`forward` 调设备接口并保存 `perm`/`self`/`src`/`index`/`output`，`backward` 调 `aclSparseScatterReduceBackward_*`），`output` 需梯度时返回 `(grad_self, grad_src, None)`；`out=` 入口检测 `requires_grad` 并抛任务书要求的 `RuntimeError`。
4. **验收适配器**（`DECEMBER_NPU_ADAPTER` 指向的模块）：`execute()` 返回前向输出（Torch 反向用例返回 `output, grad_self, grad_src, grad_self_only, grad_src_only` 五个张量），`prepare()` 返回 `harness.Operation`（`forward` / `backward` 两个 phase、`reset` 恢复输入、`io_bytes`、`metadata`、`close`）；非法用例抛出带固定关键字的 `RuntimeError`（`dimension out of range`、`index dtype`、`self.dtype must equal src.dtype`、`same number of dimensions`），与 `_expected_rejection` 的正则一一对应。

# 测试设计

## 精度测试

**官方 ATK 套件**（native / torch 各一套，固定 200 + 随机 800 条，随机使用独立种子）：

| 分组 | 内容 | 固定集实际条数 |
|---|---|---:|
| 普通-功能 | 三类入口 × 两种 `include_self` × 两种 reduce | 191（含 8 条并列极值锚点） |
| 特殊值 | NaN / +Inf / -Inf / 有符号零，`src` 或 `self` 首尾注入 | 3 |
| 非法参数 | `dim` 越界、`index` dtype、`src` dtype、`index` 维数 | 6 |
| dtype | fp16/bf16/fp32/fp64、int8/16/32/64、uint8 | 9 类，见下 |
| 维数 | 0 / 1 / 2 / 3 / 4 维 | 28 / 36 / 72 / 36 / 28 |
| 入口 | functional / out / inplace | 74 / 63 / 63 |
| 反向 | 仅 self、仅 src、两者同时（`torch.autograd.grad`） | 72 |

固定集 dtype 分布（与随机集同分布族）：bf16 35、fp32 34、fp16 21、fp64 20、int8/int16/int32/int64/uint8 各 18。`bool` 未进入 ATK 固定集，按「支持情况表」单独用白盒用例覆盖；`complex` 以拒绝用例覆盖。

**并列极值锚点**（固定集 `case_index = 24..31`）：`src=[2]`、`self=[1]`、`index=[0,0]` 等价的 `equal_self_tie` 模式，覆盖 amax/amin × include_self 两种 × FP32/BF16，`grad_output` 全 1。验收 `include_self=False` 时 `grad_self=0`、两个 `grad_src` 各 `1/3`，并复算 `1/3 + 1/3 + 0 = 2/3 < 1` 的分配结果。

**Golden**：`scatter.py::reference` 用 fp64 NumPy 按逻辑坐标建组，`np.maximum/np.minimum` 依 `p` 升序累加，整型与 bool 逐元素完全一致；浮点按混合容差（FP32 `atol=rtol=2^-13`、BF16 `2^-7`、FP16 `2^-10`，均要求匹配率 ≥0.99、最大有限误差 ≤ `max(1e-2/1e-1, 32·ULP)`；FP64 补充 `2^-24` 且最大误差 ≤ `max(1e-10, 32·ULP)`）；NaN 只比分类位置与 Inf 符号，非有限值单独统计。

**白盒不变式**（超出 ATK 的标准比对，作为实现自检与问题定位依据）：

1. **键值一致**：K1 输出的 `q(p)` 与离线 CPU 计算的坐标完全一致（含非连续视图与负轴）。
2. **稳定排序**：同 `q` 的 `payload` 严格升序，排序前后多重集合不变。
3. **段完备**：段数 = 命中分组数，`Σ 段长 = nnz`，任意相邻段 `q` 不相等。
4. **空组不动**：`S(q)=∅` 的位置 `output[q] == self[q]` 且全程未被写。
5. **分母恒正**：`D[q] = M_self + C[q] >= 1`，不存在除零；`include_self=False` 且命中时 `grad_self[q]` 严格为 0。
6. **梯度守恒**：每个命中组内 `Σ grad_src + grad_self = g`（`include_self=False`）或 `= g`（`include_self=True`），并列平手时分母增大导致总和小于 `g`，与公式一致。

**内存与别名专项**：`out=` 返回调用方 Tensor、原地返回 `self`、函数式不得改写 `self`、`src`/`index` 只读；空 `index` 仍校验 `self` 与 `out` 的全部 metadata；非默认 stream 与并发调用各跑一轮并在 profiler 中确认异步临时量生命周期正确。

## 性能测试

- 清单：`test_cases/official_performance.json` 203 条（200 条扩展 + P-001/P-002/P-003），逐条固定 reduce、dtype、shape、stride、入口与 `include_self`。
- 采样：预热 ≥10 次、正式 ≥30 次，Kernel 按调用归集后求和取中位数；Event 参考值单列；输入恢复与数据传输置于计时外，接口内部复制、比较、计数与连续化纳入范围。
- 判定：逐例逐 phase（前向 / 合法反向）`GPU / NPU >= 0.3`；P-002 的原地入口每次恢复同一 `self` 并在计时外完成。
- 证据：`collect_gpu.py` / `collect_npu.py` 产出 JSON、CSV、原始 trace 与逐例内存明细；`compare_gpu_npu.py` 复核输入指纹（SHA256）与计时范围。

## 内存测试

- 逐规模记录 baseline（输入就绪）、peak、extra，判定 `extra <= max(16 MiB, 1.5×GPU extra)`。
- 超过 500 MiB（524,288,000 B）的专项：`src=[4194304,16]` 走 `Plan R`（workspace=0），按路线 1 提交 NPU 真实峰值 ≤1.5×GPU 的完整分配追踪；同时给出 `Plan S` 的 workspace 公式与 `Plan S` 上限规模的实测值，证明常规规模满足 112 MiB 上限。
- 设备 L2 容量用 `ACL_DEV_ATTR_L2_CACHE_SIZE` 查询并记录原始字节数（参考值 117,440,512 B）。

# 可维可测分析

## 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
|---|---|---|
| 精度（浮点） | 混合容差：FP32 `2^-13`、BF16 `2^-7`、FP16 `2^-10`，匹配率 ≥0.99；FP64 补充 `2^-24` | 任务书 3.2 与 `mixed_tolerance_standard.md` |
| 精度（整型/bool） | 逐元素完全一致 | 任务书 3.2 |
| 特殊值 | NaN 分类、Inf 分类与符号、±0 选定规则单列统计 | 任务书 3.2 |
| 反向 | `grad_self`、`grad_src` 分别比对，任一不达标整例失败 | 任务书 3.2 |
| 性能 | 逐例 `GPU Kernel 中位数 / NPU Kernel 中位数 >= 0.3` | 任务书 3.3 |
| 内存 | `extra <= max(16 MiB, 1.5×GPU extra)`；>500 MiB 专项二选一 | 任务书 3.4 |

## 兼容性分析

- 新算子，不改变 `aclsparseScatter`、`aclsparseSpMV` 等既有接口与 header 语义；`include/cann_ops_sparse.h` 只做增量声明。
- 新增的 `DnTensorDescr` 与现有 `DnMatDescr` 并存，不复用其字段，避免 ABI 冲突。
- Torch 侧优先复用公共框架已合入的注册；若合入时与目标分支注册重合，按任务书要求复用目标分支注册，仅保留本任务的两个 `reduce` 分支。
- 版本基线：CANN `9.2.0-beta.2`、PyTorch `2.10.0`、torch_npu `2.10.0.post6`、op-plugin 与 ops-sparse 按交付提交号；`reduce` 别名的接受范围（如 `"max"`/`"min"`）以冻结版本 `_reduce_interpret` 实测为准，2.14 实测接受别名，2.10 复测后固化到适配层并写入自验证说明。
