# aclSparseScatterReduce_amax / aclSparseScatterReduce_amin（Ascend 950）算子设计文档

| 项 | 内容 |
|---|---|
| 任务依据 | 《12月社区任务-aclSparseScatterReduce_amax和aclSparseScatterReduce_amin算子开发（950）》 |
| 目标仓库 | <https://gitcode.com/cann/ops-sparse>；Torch 注册侧 <https://gitcode.com/Ascend/op-plugin> |
| 目标目录 | `sparse/scatter_reduce/arch35/`、`include/cann_ops_sparse.h`、`torch_extension/cann_ops_sparse/ops/scatter_reduce/`、`test/scatter_reduce/`（均计划新增） |
| 目标硬件 | Ascend 950PR / 950DT（DAV_3510，arch35） |
| 语义标杆 | PyTorch `2.10.0` 的 `scatter_reduce` 三入口，`reduce="amax"|"amin"`；反向冻结到 `FunctionsManual.cpp` v2.10.0 |

---

# 一、需求背景
## 1.1 需求来源
在昇腾 950 用 C++/Ascend C 与 ops-sparse 工程对标 `torch.scatter_reduce` 的两种极值归约：`reduce="amax"` → `aclSparseScatterReduce_amax`，`reduce="amin"` → `aclSparseScatterReduce_amin`。需交付两个真实导出的 aclSparse 设备接口、原生 ATen 后端注册（函数式 / `out=` / 原地）以及浮点训练的一阶反向，前向与反向计算全部在 NPU 执行，无 CPU 回退。

## 1.2 算子语义
对 `index` 的每个有效位置 `p`，输出位置 `q` 在 `dim` 轴上的坐标为 `index[p]`，其余轴坐标与 `p` 相同。记 `S(q)` 为映射到 `q` 的源位置集合，`R` 为 `amax` 或 `amin`：

```text
S(q) 为空:                        output[q] = self[q]
S(q) 非空, include_self = False:  output[q] = R(src[p] for p in S(q))
S(q) 非空, include_self = True:   output[q] = R(self[q], src[p] for p in S(q))
```

`self/index/src` 维数相同；对所有轴 `d` 有 `index.size(d) <= src.size(d)`，对 `d != dim` 有 `index.size(d) <= self.size(d)`，索引位于 `[0, self.size(dim))`。

## 1.3 仓内现状
仓内没有 `scatter_reduce` 与极值归约；`sum/mean/prod` 由并行任务在同一 ABI、同一注册表内交付，本任务只实现并导出 `amax`/`amin` 分支。

| 参考 | 路径 | 可复用 | 不可复用 |
|---|---|---|---|
| 稠密按索引散射 | `sparse/scatter/arch35/`（`scatter_host.cpp`、`scatter_kernel.cpp`、`scatter_tiling_data.h`） | SIMT 分层（`__simt_vf__` + `asc_vf_call`）、`threadsPerBlock`/`numBlocks` 分核、host 校验与 launch、`aclrtPeekAtLastError` 归因 | 只做逐元素写，无分组归约与 workspace |
| 稠密按索引收集 | `sparse/gather/arch35/` | `grid-stride` 循环、`kernel_do` 模板分发、int32/int64 索引处理 | 仅 1-D，无 stride 视图与归约 |
| SIMT 原子 | `sparse/nnz/arch35/nnz_kernel.cpp`、`sparse/spmv/arch35/spmv_kernel.cpp`（`asc_atomic_add`/`asc_atomic_exch`） | 直方图整数原子加、诊断标志字 | 计数语义不同 |
| Torch 适配 | `torch_extension/cann_ops_sparse/op_builder/builder.py`、`ops/matmul/{registration,dispatch,autograd}.py`、`sparse/gather/torch_extension/gather.py`、`sparse/common/aclsparse_handle_internal.h` | 单一 `torch.library.Library("aten","IMPL")` guard、按请求字段路由、JIT `OpBuilder`、`register_fake`、`AclSparseHandleCache` | 矩阵乘/单算子语义，与归约无关 |

## 1.4 环境基线
功能、性能、精度、内存均在 950PR 正式验收，950DT 做兼容回归。L2 按任务书参考值 112 MiB（117,440,512 B），验收时以 `ACL_DEV_ATTR_L2_CACHE_SIZE` 实测原始字节为准，工作区上界取 `min(112 MiB, 实测 L2)`。驱动、固件、CANN、编译器、Python、PyTorch、torch_npu、op-plugin、ATK 版本在测试工程阶段冻结并写入报告，**当前均待实测**，本设计不填估算值。

---

# 二、接口与数据布局
## 2.1 设备接口
两个名称按任务书原样导出，参数序列固定为 `(handle, self, dim, index, src, include_self, output)`：

```c
/* include/cann_ops_sparse.h（计划新增；与 sum/mean、prod 文档同一份五模式共用定义） */
#define ACL_SPARSE_MAX_TENSOR_DIM 8
typedef struct aclsparseDnTensorDescr {
    void*       data;                                /* DEVICE 地址，调用方所有 */
    int64_t     ndim;                                /* 1..ACL_SPARSE_MAX_TENSOR_DIM */
    int64_t     size[ACL_SPARSE_MAX_TENSOR_DIM];     /* 逻辑形状 */
    int64_t     stride[ACL_SPARSE_MAX_TENSOR_DIM];   /* 元素步长（非字节） */
    aclDataType dtype;
    int32_t     deviceId;
} aclsparseDnTensorDescr;

typedef enum aclsparseScatterReduceMode_t {
    ACL_SPARSE_SCATTER_REDUCE_SUM  = 0,
    ACL_SPARSE_SCATTER_REDUCE_MEAN = 1,
    ACL_SPARSE_SCATTER_REDUCE_PROD = 2,
    ACL_SPARSE_SCATTER_REDUCE_AMAX = 3,
    ACL_SPARSE_SCATTER_REDUCE_AMIN = 4
} aclsparseScatterReduceMode_t;

/* 五模式共用 workspace 查询，本任务实现 amax/amin 分支 */
aclsparseStatus_t aclSparseScatterReduceGetWorkspaceSize(
    aclsparseHandle_t handle, aclsparseScatterReduceMode_t mode,
    const aclsparseDnTensorDescr* self, int64_t dim,
    const aclsparseDnTensorDescr* index, const aclsparseDnTensorDescr* src,
    int32_t include_self, size_t* workspaceSizeInBytes);

aclsparseStatus_t aclSparseScatterReduce_amax(
    aclsparseHandle_t handle, const aclsparseDnTensorDescr* self, int64_t dim,
    const aclsparseDnTensorDescr* index, const aclsparseDnTensorDescr* src,
    int32_t include_self, aclsparseDnTensorDescr* output);

aclsparseStatus_t aclSparseScatterReduce_amin(
    aclsparseHandle_t handle, const aclsparseDnTensorDescr* self, int64_t dim,
    const aclsparseDnTensorDescr* index, const aclsparseDnTensorDescr* src,
    int32_t include_self, aclsparseDnTensorDescr* output);
```

- 描述符为 POD、按指针传入，调用返回即可销毁（库不缓存指针），Torch 适配层在栈上构造，避免每调用 create/destroy 开销；负 stride 视图在 Torch 侧先 `contiguous()` 归一。
- 若目标分支已落地同款五模式统一描述（`sum/mean` 或 `prod` 任务），直接复用其类型、枚举与 `GetWorkspaceSize`，**不定义第二套**。
- 命名大小写以任务书为准（`aclSparse...`，大写 `S`）；仓内既有导出为 `aclsparse...`。合入若要求统一小写，则以强符号别名双导出并同步头文件与文档，参数序列与语义不变。

## 2.2 Torch 入口（3 个 ATen schema，原样）
```text
aten::scatter_reduce.two(Tensor self, int dim, Tensor index, Tensor src,
    str reduce, *, bool include_self=True) -> Tensor
aten::scatter_reduce.two_out(Tensor self, int dim, Tensor index, Tensor src,
    str reduce, *, bool include_self=True, Tensor(a!) out) -> Tensor(a!)
aten::scatter_reduce_.two(Tensor(a!) self, int dim, Tensor index, Tensor src,
    str reduce, *, bool include_self=True) -> Tensor(a!)
```

对应 `torch.scatter_reduce(...)`、`torch.scatter_reduce(..., out=out)`、`Tensor.scatter_reduce(...)`、`Tensor.scatter_reduce_(...)` 四条调用面。`reduce` 仅有 `amax`/`amin` 时路由到本任务两个设备入口；`sum`/`mean`/`prod` 属同表其它 owner，本任务不注册、不抢占。

## 2.3 数据布局
设 `m = self.size(dim)`、`n = index.size(dim)`，非 `dim` 轴展开为 `L` 个外层切片：

```text
L = numel(index) / n           源侧外层坐标数
m = self.size(dim)             每组输出长度
n = index.size(dim) = src.size(dim)
N = L * n = numel(index)       源位置总数
p -> (s, t), q -> (s, index[p]);  s = 外层切片号（非 dim 轴行主序展开）
```

外层坐标在 `index/src` 与 `self/output` 间逐轴同坐标映射；`self` 外层大于 `index` 时多出的切片全是空分组，输出保持 `self`。地址用四张步长表（self/src/index/output）逐轴累加，天然支持非连续视图；非 `dim` 轴可折叠时走 `(L,n,m)` 三地址快路，tiling key 区分快路/一般路。设备实现维数上限 `kMaxRank = 12`（折叠后通常为 3），超限 host 返回 `NOT_SUPPORTED` 并按支持表记录；标量（rank 0）按 `m=1, L=1` 处理，合法性以冻结支持表为准（待实测）。

## 2.4 约束与错误语义

| 参数 | 约束 |
|---|---|
| `handle` / `dim` / workspace | 句柄非空有效、stream 取调用线程当前流；`dim` 为合法正负轴（rank 0 仅 0/-1）；workspace 用查询值、512B 对齐、需要时非空 |
| `self` / `src` / `output` | 同 dtype、同 device、strided；`output.shape == self.shape` |
| `index` | **int64**（与 PyTorch 2.10 一致），取值 `[0, m)` |
| `include_self` | `True`/`False` 均支持 |

| 场景 | 返回 |
|---|---|
| `handle == NULL` | `HANDLE_IS_NULLPTR` |
| 描述符 NULL、rank 不一致、`dim` 越界、shape 约束不满足、workspace 为空/不足/未对齐 | `INVALID_VALUE` |
| dtype 不一致、dtype 不在支持表、`index.dtype != int64`、complex | `NOT_SUPPORTED`（complex 与原生 `maximum/minimum` 未实现一致） |
| `output` 与 `self` 非声明别名，或与 `index/src` 重叠 | `INVALID_VALUE` |
| 索引越界（设备侧） | 默认按原生设备断言语义异步失败（诊断字 + `EXECUTION_FAILED`）；`ACLSPARSE_SCATTER_REDUCE_STRICT=1` 时同步返回 `INVALID_VALUE` |
| `index` 为空 / 非空但全为空分组 | `SUCCESS`：输出逐元素等于 `self`，元数据仍全量校验 |
| 未编译 arch35 / workspace 超上界且无回退 | `NOT_SUPPORTED` / `INSUFFICIENT_RESOURCES` |

---

# 三、总体设计
## 3.1 分层
```text
include/cann_ops_sparse.h                    统一 Tensor 描述 + 五模式 ABI + 两处导出
sparse/scatter_reduce/arch35/
  scatter_reduce_tiling_data.h               TilingData、维度步长表、常量
  scatter_reduce_kernel.{h,cpp}              kernel_do 声明 + SIMT 前向（直方图→前缀→落桶→分段极值）
  scatter_reduce_backward_kernel.cpp         一阶反向：计数 → grad_self → grad_src
  scatter_reduce_host.cpp / scatter_reduce.h  Validate、WorkspaceSize、Launch、错误映射
sparse/scatter_reduce/README.md              接口/语义/平局与特殊值规则/workspace 公式
torch_extension/cann_ops_sparse/ops/scatter_reduce/
  {__init__,dispatch,registration,autograd}.py / csrc/scatter_reduce.cpp（JIT 源，取当前流）
test/scatter_reduce/arch35/                  GTest + golden + CSV（对齐 gather/scatter 形态）
```

`sparse/CMakeLists.txt` 按 `SOC_ARCH_DIRS` 自动收集 `arch35` 源文件；`torch_extension/csrc` 由 `OpBuilder` 单独 JIT 编译，不进 `libops_sparse`。

## 3.2 Host 流程
1. `Validate`：handle → 描述符 → rank/dim 归一 → dtype/device/别名 → shape 约束 → `m/n/L/N` 及乘法溢出。
2. `GetWorkspaceSize`：按 §六 公式返回，与执行共用同一函数。
3. `Launch`：`aclsparseGetStream(handle)` 取流；`numBlocks = min(ceil(N/threadsPerBlock), GetAivCoreCount())` 再按 workspace 上限收缩；`aclrtGetLastError(ACL_RT_THREAD_LEVEL)` 清陈旧错误 → `scatter_reduce_kernel_do` → `aclrtPeekAtLastError` 只归因本次下发。
4. 不下发 host↔device 同步；反向多次 launch 同流按序，依赖由流顺序保证。

## 3.3 Torch 适配与分发
- 单一注册表：`ops/scatter_reduce/registration.py` 用一个 `torch.library.Library("aten", "IMPL")`（生命周期覆盖全部 kernel），在 `PrivateUse1` 注册三个 schema，形态对齐 `ops/matmul/registration.py::register_aten`。
- 分发：`reduce` 字符串进请求对象，本任务命中 `amax`/`amin`；其它取值转交同表 owner，缺失时抛原生文案 `Expected 'reduce' to be one of ...`。
- 流与资源：`csrc/scatter_reduce.cpp` 用 `AclSparseHandleCache::Acquire(device_index, getCurrentNPUStream())` 绑定当前流，保证非默认流与多流并发隔离；临时缓冲走 torch NPU caching allocator，随输出/梯度生命周期释放。
- 别名与原地：`two_out` 按原生做 resize/stride/重叠与别名检查；`scatter_reduce_` 更新并返回原 `self`、版本计数由框架维护；`out=` 在启用梯度记录且输入需要梯度时按原生报错。
- 反向：优先复用 PyTorch 2.10 生成的 Autograd 与 `scatter_reduce_backward` 组合公式，补齐其在 PrivateUse1 的依赖（`scatter_add`/`gather` 的 dim 版、比较、除法、掩码）；若 profiler 证明组合路径达不到 ≥0.3，则注册 `ops_sparse::scatter_reduce_backward_amax/_amin` 融合 kernel（公式逐条等价，见 §4.6），由 `torch.autograd.Function` + `once_differentiable` 承接。

---

# 四、算法设计
## 4.1 极值全序（可实现规则）
归约状态为 `(value, argp)`，`argp` 为该组取得该值的最小逻辑源序号。比较定义为严格全序：

```text
Better(acc, v, amax):
    if IsNaN(v) and not IsNaN(acc):  return true          # NaN 恒胜，进入即锁定
    if IsNaN(acc):                   return false
    if v > acc:  return true                              # amax；amin 用 v < acc
    if v < acc:  return false
    # 数值相等（含 +0/-0）：固定符号规则，与顺序无关
    if 两者为零: return amax ? (acc 为 -0 且 v 非 -0) : (acc 非 -0 且 v 为 -0)
    return p_v < p_acc                                    # 同值同符号取较小逻辑位置
```

- **NaN**：任一侧为 NaN 即结果为 NaN（与 `torch.maximum/minimum` 传播一致）；多个 NaN 只保证“是 NaN”，不比较 payload 与符号。
- **有符号零**：组内同时存在 `+0` 与 `-0` 时 `amax→+0`、`amin→-0`；只有一种零符号则保留。该规则顺序无关、可复现；与 CPU Golden“先出现者获胜”仅在零符号上可能不同，验收按任务书允许结果集合核验并写明所选规则。
- 该全序满足结合律与交换律：任意并行分解、任意归并顺序得到同一结果（含 `argp`），确定性不依赖桶内顺序。

## 4.2 前向
对每个外层切片 `s`：

1. 直方图：`t = 0..n-1`，`hist[index[s,t]] += 1`（整数原子加，与顺序无关）；越界写诊断字。
2. 前缀和：`offset[q]`，组长度 `len(q) = offset[q+1] - offset[q]`。
3. 落桶：`t` 用 `cursor[q]` 原子取位，写 `order[offset[q] + slot] = t`。
4. 分段归约：每个 `q` 扫描本段按 §4.1 合并；`len(q)==0` 取 `self[q]`；`include_self=True` 时 `self[q]` 作为初始 `acc`（“self 先入”），`False` 时以“无候选”起步。
5. 写回：按 `output` 步长表写 `out[q]`。

极值来自输入本身，前向只做“选择 + 拷贝”，浮点结果与所选输入**位相等**（FP16/BF16 经 FP32 中转精确无损）；整数/bool 走原生整型比较，不经浮点。

## 4.3 长尾分组
`len(q)` 可能远大于均值（任务书“少数分组收到大量重复索引”）。`len(q) > kGroupSerialLimit = 1024` 时段内按 `kChunk = 256` 切块并行，块内按 §4.1 得局部 `(value, argp)`，块间按同一全序、按槽位序固定归并，结果仍确定。

## 4.4 空分组与空输入
空分组 `out[q] = self[q]`，与 `include_self` 无关（后者只决定命中位置是否纳入 `self`）；`N==0` 时整张输出等于 `self`，走拷贝路径；`self` 外层大于 `index` 时多出的外层切片全部按空分组处理。

## 4.5 特殊值总表

| 情形 | 前向结果 | 说明 |
|---|---|---|
| 组内有 NaN（含 `include_self=True` 的 `self`） | NaN | NaN 传播，payload 不比较 |
| 组内全 `+Inf` / `-Inf` | `amax=+Inf` / `amin=-Inf` | 数值比较 |
| `+0` 与 `-0` 并列 / 仅 `-0`（amax） | `amax=+0`、`amin=-0` / 保留 `-0` | §4.1 固定规则，不强行改符号 |
| 空分组且 `self` 为 NaN | NaN | 原样保留 |
| 整数 `include_self=False` | 组非空取真实极值，组空取 `self` | 不用浮点 `±Inf` 哨兵，避免整数域无 `Inf` 的歧义 |

## 4.6 一阶反向
与 v2.10.0 `FunctionsManual.cpp::scatter_reduce_backward` 的 `amax/amin` 分支逐条对齐：

```text
value[p]          = result[index[p]]
self_is_result[q] = (self[q] == result[q])              # NaN 为 false
src_is_result[p]  = (src[p]  == value[p])               # NaN 为 false
N[q]              = self_is_result[q] + Σ_{p: index[p]==q} src_is_result[p]
g[q]              = grad[q] / N[q]
grad_self[q]      = self_is_result[q] * g[q]
grad_src[p]       = src_is_result[p]  * g[index[p]]
if not include_self: grad_self[index[p]] = 0
```

必须保留的语义（不得“优化掉”）：

- **平局分散**：多源同时取得极值时按 `N` 均分；极值唯一时全额给该位置（唯一规则）。
- **`self` 计入分母**：`N` 始终含 `self_is_result`，即使 `include_self=False`（随后 `grad_self` 清零）。任务书专项 `self=[2]`、`src=[2,2]`、`index=[0,0]`、`include_self=False`、上游梯度 1 → `N=3`，`grad_self=[0]`、`grad_src=[1/3,1/3]`，三项之和 `2/3 < 1`；该不守恒是冻结版本的既定行为，验收保留。
- **`include_self=False`**：所有被 `index` 命中的位置清零（无论有无 src 命中、`self` 是否等于结果）；未命中位置保持 `grad`（空分组 `N=1`）。
- **`include_self=True` 且 `self==result`**：`self` 与命中 src 均分，`N = 1 + 命中数`。
- **NaN 传播**：结果 NaN 时两个掩码全 false，`N` 可能为 0，`g = ±Inf`，掩码相乘得 `0*Inf = NaN`；因此**禁止用分支短路掩码**（不能写成“掩码为真才算除法”），必须以浮点乘保留位级传播，该位置单列诊断，CPU/NPU 同为 NaN 记一致。
- 精度：FP16/BF16 内部用 FP32 完成除法与乘加再 RNE 转回，FP64 全程 FP64，差异由 §七 容差覆盖；`index` 不求导，只返回 `grad_self`、`grad_src`。

---

# 五、并行与性能设计
## 5.1 并行映射

| 维度 | 映射 | 说明 |
|---|---|---|
| 切片 | 设备侧全局 `workIndex` 原子取号，block 循环领取 | 与核数无关，负载自动均衡 |
| 直方图 / 落桶 | 线程 = 源位置 `t`，grid-stride | `threadsPerBlock=512`（`N` 小取 128，对齐 scatter/gather 经验值） |
| 段内归约 | 线程 = 输出 `q`，长尾组按 §4.3 | `m` 通常 ≤ 4096，单 block 可覆盖 |
| 反向 | 线程 = `q` 初始化 + 线程 = `p` 原子加计数；再按 `q`/`p` 两趟逐元素 | 整数原子加结果确定，除法与掩码在寄存器完成 |

反向为 3 次同流 launch（计数 → `grad_self` → `grad_src`+清零），每次只读写 O(N)+O(Lm)，无 host 同步。

## 5.2 访存
前向：`index` 读 2 遍（直方图、落桶）、`src` 读 1 遍（段内归约）、`self` 读 1 遍、`output` 写 1 遍、`order` 写读各 1 遍。段内读地址由 `order` 间接给出，属不连续访问，是主要带宽损失点；优化方向为“落桶时把 `src` 值一并搬入 value 缓冲”（多 4B/元素写、省一次随机读），**待实测**后决定是否采纳。连续快路下同一 `t` 跨 `m` 的步长为 `n` 个元素，分块友好；一般 strided 路每元素多 2~3 条整数指令。

## 5.3 代表用例与门槛
门槛 = `GPU Kernel 中位数 / 0.3`，前向与反向分别判定：

| 用例 | 配置 | GPU Kernel 前向/反向（µs） | NPU 前向门槛 | NPU 反向门槛 | 风险 |
|---|---|---:|---:|---:|---|
| P-001(200) | amax, FP32, `src/index=[1024,32]`, `self=[37,32]`, `dim=0`, `include_self=False`, 函数式 | 56.0335 / 42.1450 | ≤ 186.8 µs | ≤ 140.5 µs | **高**：`N=32768`，launch 与阶段开销占比大 |
| P-002(201) | amin, BF16, `src/index=[65536,64]`, `self=[4096,64]`, `dim=0`, `include_self=True`, 原地 | 1044.3075 / 321.0640 | ≤ 3481.0 µs | ≤ 1070.2 µs | 中：长尾分组（`L=64`，单切片 `n=65536`） |
| P-003(202) | amax, FP32, `src/index=[16,4095,64]`, `self=[16,257,64]`, `dim=1`, `include_self=False`, 预分配 `out` | 238.5490 / — | ≤ 795.2 µs | 不适用 | 中：`L=1024`、`m=257`、`n=4095` |

GPU 数值取自任务书实测中位值，**NPU 侧全部待实测**。P-001 若不足：合并前向阶段为 2 个 kernel、把“直方图+落桶”做成单趟，减少一次 `index` 读与一次 launch；不做无证据微调。原地用例每次恢复相同 `self` 且置于计时外；另报前反向合计、kernel 数、Event 原始样本与倍率（参考项）。

---

# 六、Workspace 与内存
## 6.1 公式
```text
per_slice = align64(4*n) + align64(4*(m+1)) + 64        # order + hist/offset + 状态字
nf        = min(numBlocks, floor(WS_CAP / per_slice))    # block 私有槽位，>= 1
Wf        = align512(nf * per_slice) + 64
Wb        = align512(L*m*4) + 64                         # counts(int32) + 诊断字
W         = max(Wf, Wb),   WS_CAP = 12 MiB
```

`order` 为 int32（`n > INT32_MAX` 时用 int64，`per_slice` 翻倍）；`hist/offset/counts` 为 int32（要求 `m <= INT32_MAX`）。反向只需 `counts`，**不保存前向的 `order/offset`**，避免 `4N` 常驻到反向。估算：P-002 单切片约 `256 KiB + 16 KiB ≈ 272 KiB`，核数 ≤ 40 时 `Wf ≤ 10.9 MiB`；P-001 单切片约 4.2 KiB。

## 6.2 内存验收
额外峰值 = 调用范围实际峰值 − 基线（`self/src/index/output` 与约定预分配输出就绪时的在用内存），判据 `extra <= max(16 MiB, 1.5 × GPU 对照 extra)`。输入输出实际存储 > 500 MiB 时按任务书两条路线之一取证：优先路线 1（NPU 真实峰值 ≤ 1.5× GPU）；选路线 2 时提交 `W` 公式、最大验收规模、分配上界，并证明 `W <= min(112 MiB, 实测 L2)` 及工作区在片上的实际使用范围。提交 Torch allocated/reserved、库内部与框架外 native 分配的完整追踪；别名存储去重（原地用例 `self` 与 `output` 同一存储只计一次）。

## 6.3 超大单切片回退
`L` 很小而 `n` 极大（典型为 `L=1` 的一维输入）时无法开 `4n` 桶表，切“原子极值”tiling key：`keys[q]`（有序键 uint32/uint64）+ `hits[q]`(int32) + `nanFlag[q]`(uint8)，`W ≈ 9m` 字节；`amax` 用 `asc_atomic_max` 取最大、`amin` 取反序键，NaN 由 `nanFlag` 事后覆写，结果仍确定。`asc_atomic_max`（uint32/uint64）在 arch35 的可用性**待实测**；不可用时该规模返回 `NOT_SUPPORTED` 或退化为“输出分块多遍扫描”（`passes = ceil(m/m_b)`），列入性能风险。

---

# 七、精度设计
## 7.1 前向判定
950PR 实测 vs 独立 CPU Golden（按 `index` 逻辑坐标建组、按同一规则取极值）。浮点：结果为“所选输入值”的拷贝，要求**逐元素位相等**；`+0/-0` 并列按 §4.1 的允许集合（amax `{+0}`、amin `{-0}`）核验并记录规则。整数/bool：逐元素完全一致；shape、dtype、元素顺序、空输入的全量元数据一致。NaN/Inf 单列：NaN 位置集合一致、Inf 位置与符号一致，不比较 NaN 编码与符号。

## 7.2 反向判定
同一输入构造独立 CPU 高精度 Golden，分别比较 `grad_self`、`grad_src`，任一不达标即整例失败；同时核对“仅 self 求导 / 仅 src 求导 / 同时求导”的梯度数量、shape、dtype、device。逐点条件 `abs(actual-golden) <= atol + rtol*abs(golden)`：

| 输出 dtype | 混合容差 | 元素匹配率 | 最大有限绝对误差 |
|---|---|---|---|
| float16（接口支持时） | `atol=rtol=2^-10` | ≥ 0.99 | `<= max(1e-1, 32*ULP(g_low))` |
| float32 | `atol=rtol=2^-13` | ≥ 0.99 | `<= max(1e-2, 32*ULP(g_low))` |
| bfloat16 | `atol=rtol=2^-7` | ≥ 0.99 | `<= max(1e-1, 32*ULP(g_low))` |
| float64（支持时，本任务补充） | `atol=rtol=2^-24` | ≥ 0.99 | `<= max(1e-10, 32*ULP(g_low))` |

`g_low` 为最大有限绝对误差位置的 Golden 按 RNE 转输出 dtype 后的值；ULP 取该 dtype 朝 `+Inf` 的相邻可表示值间距，范围端点取相邻有限值间距。同号无穷计通过；待测无穷而参考有限时先把参考 RNE 舍入再比较；最大绝对误差只统计两侧均有限的位置。特殊值梯度按 §4.6 的 `0*Inf` 规则单列诊断并记录规则或允许集合。

## 7.3 支持 dtype
必覆盖 FP32、BF16；同时验证 FP16、FP64、int8/16/32/64、uint8、bool 的原生支持情况并保留不支持组合的错误语义（complex 原生不支持，返回 `NOT_SUPPORTED`）。结论以冻结 PyTorch 2.10 CPU 行为为准，按模式（三入口 × 两种 `include_self`）列表提交。

---

# 八、测试与验收
## 8.1 精度（ATK 官方流程）

| 套件 | 文件 | 规模 |
|---|---|---|
| 原生固定 / 随机 | `test_cases/accuracy_fixed_200.json` / `accuracy.yaml` | 200 / 800（独立种子） |
| Torch 固定 / 随机 | `test_cases/torch_accuracy_fixed_200.json` / `torch_accuracy.yaml` | 200 / 800（独立种子） |

覆盖 `amax`/`amin`、两种 `include_self`、三类入口、合法 dtype 与维度、前向与合法一阶反向；代表场景与特殊值在同一套件内、按专用规则在同一报告统计。逐例保存 ID、seed、实际分布参数、dtype、shape、stride、dim、reduce、include_self、入口、类别、输入 SHA256、比较器版本。分布：均匀 `[-5,5]` 与正态各 50%（均值 ∈ `[-5,5]`、标准差 ∈ `[0.1,2]`，记录实际值）；并列极值与特殊值由受控映射生成并保存变更位置；shape 覆盖空、1、幂、幂减一、非幂、多维、非连续；索引覆盖逐元素差异、单组、全分散、重复、长尾、空分组。

## 8.2 ACC 代表场景（任务书原样）

| 用例 | 输入与属性 | 验收重点 |
|---|---|---|
| ACC-001 | `src/index=[1024,32]`、`self=[37,32]`、`dim=0`，每列独立索引，保留空分组 | amax/amin、FP32/BF16、两种 `include_self`，逐列寻址与完整输出 |
| ACC-002 | `src/index=[513,17]`、`self=[41,17]`，单极值、多个相同极值、`self` 等于结果、`self` 被排除 | `grad_self`/`grad_src`、计数、掩码、原生反向边界 |
| ACC-003 | `src/index=[7,19,33]`、`self=[7,11,33]`、`dim=1/-2`，合法非连续视图 + 特殊值变体 | 三类入口、负轴、NaN/Inf/正负零、合法原地梯度与保护区 |

三场景各生成 amax/amin × FP32/BF16 变体并计入固定与随机总数；其它 dtype、标量、更高维由扩展用例覆盖；空 `index` 仍校验 `self` 与 `out` 全量元数据及梯度关系。

## 8.3 性能
`test_cases/official_performance.json` 冻结 203 条（200 扩展 + P-001/P-002/P-003），每条固定一种 reduce、dtype、shape、stride、入口、`include_self`。协议：预热 ≥10 次、正式采样 ≥30 次取中位数；一次调用关联的全部 kernel 先求和再取中位数；两端同接口、同冻结输入（SHA256 一致）；前向与合法反向分别满足 `GPU/NPU >= 0.3`；输入恢复、传输、核验在计时外；`msprof`/profiler 证明设备执行且无 CPU 回退。另报前反向合计与 Event 参考。

## 8.4 工程与错误专项
非法 dtype/device、索引越界、shape 不匹配、非法 dim、重叠输出、非法原地修改、workspace 不足单列；Dispatcher 表 + profiler 证明两个设备接口与三个 ATen 入口可达，验证当前流、非默认流、异步临时生命周期与并发隔离；`torch.use_deterministic_algorithms(True)` 下主路径完全可重复，提交重复运行证据或明确拒绝的证据；`out=` 在启用梯度且输入需要梯度时核对原生报错。

---

# 九、交付与合入
- 代码：`sparse/scatter_reduce/`（host/tiling/前向/反向）、`include/cann_ops_sparse.h`（统一描述 + 五模式 ABI + 两处导出）、`torch_extension/cann_ops_sparse/ops/scatter_reduce/`、`test/scatter_reduce/`、`sparse/CMakeLists.txt` 增量；PR 到 `cann/ops-sparse`。Torch 注册按目标分支归属提交到 `Ascend/op-plugin` 或仓内 `torch_extension`，**不重复注册**。
- 验收：`task_submission/` 按任务书 §4 —— 自验证步骤说明、精度报告 xlsx/log、性能报告 xlsx/log、内存报告 xlsx/log，含版本、命令、支持表、profiler 复现步骤与原始 trace。
- 文档：本设计 + `README.md`（接口、布局、平局/特殊值规则、workspace 公式、错误语义）。
- 未在 950 实机采集的数据一律标“待实测”，不填估算基线；合入后回归所有已合入 `reduce` 模式。

---

# 十、风险与待验证

| 风险 | 处置 |
|---|---|
| 段内间接读（`order` 驱动）带宽损失 | 先实测 P-001/P-002，再决定是否“落桶同时搬入 value” |
| P-001 186.8 µs 受 launch/阶段开销主导 | 合并阶段、小 `N` 走小线程块；M3 首探 |
| `asc_atomic_max`（uint32/uint64）在 arch35 可用性 | 待实测；不可用时大 `n` 单切片多遍扫描或 `NOT_SUPPORTED` |
| `Wf` 超出 `max(16 MiB, 1.5×GPU extra)` | block 私有槽位收缩并发（`WS_CAP`）并降 `numBlocks`，逐规模实测峰值 |
| 反向组合路径达不到 0.3 | 切专用融合反向 kernel（同一公式），profiler 证明比较/计数/分散/收集/除法全在 NPU |
| ±0 规则与 CPU Golden“先出现者”不一致 | 采用 §4.1 固定规则并按允许集合核验；差异仅限零符号，不改数值 |
| NaN 反向 `0*Inf` 位级传播；导出名大小写差异 | 禁止短路掩码、CPU/NPU 同为 NaN 记一致；导出名以任务书为准，合入若要求统一则加别名双导出 |
| 统一描述符与 `sum/mean` 任务冲突；原地版本计数/`out=` 拒绝边界 | 复用目标分支描述与 `GetWorkspaceSize`，只补各自 kernel；原地以 `ctx.mark_dirty` + 原生规则为准逐项 UT |
| 950PR 环境未就绪 | 按任务书 §8 申请 hidevlab 950PR；环境、L2 原始字节、版本号实测后回填 |
