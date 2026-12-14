# 需求背景（required）

## 需求来源

本设计文档对应 2026 年 12 月 CANN 社区任务「aclSparseScatterReduce_prod 算子开发（950）」。

- 任务中心：<https://www.hiascend.com/activities/task-center/details/4f286c31bbd0478f975b05c776a65773>
- 任务书：`aclSparseScatterReduce_prod_950_task_doc.md`（随任务下发）
- 设备实现与测试合入仓：`cann/ops-sparse`，<https://gitcode.com/cann/ops-sparse>
- Torch 适配合入仓：`Ascend/op-plugin`，<https://gitcode.com/Ascend/op-plugin>
- 硬件：昇腾 950PR / 950DT；功能、性能、精度、内存均在 950PR 正式验收
- 软件基线：CANN `9.2.0-beta.2`、PyTorch `2.10.0`、torch_npu `2.10.0.post6`
- 验收工具：官方 ATK，<https://gitcode.com/AscendTest/ATK>

## 背景介绍

### 算子来源与对标接口

本任务实现 `aclSparseScatterReduce_prod`，对标 PyTorch 原生 `torch.scatter_reduce(reduce="prod")` 的函数式、`out=` 与原地入口，并支持合法浮点输入的一阶反向：

```python
torch.scatter_reduce(input, dim, index, src, reduce="prod", include_self=include_self)
input.scatter_reduce(dim, index, src, reduce="prod", include_self=include_self)
torch.scatter_reduce(input, dim, index, src, reduce="prod", include_self=include_self, out=out)
input.scatter_reduce_(dim, index, src, reduce="prod", include_self=include_self)
```

```text
aten::scatter_reduce.two(Tensor self, int dim, Tensor index, Tensor src,
    str reduce, *, bool include_self=True) -> Tensor
aten::scatter_reduce.two_out(Tensor self, int dim, Tensor index, Tensor src,
    str reduce, *, bool include_self=True, Tensor(a!) out) -> Tensor(a!)
aten::scatter_reduce_.two(Tensor(a!) self, int dim, Tensor index, Tensor src,
    str reduce, *, bool include_self=True) -> Tensor(a!)
```

PyTorch 侧语义以 `v2.10.0` 为准；反向实现须遵循任务书要求：**禁止使用 `out / in` 计算梯度**，必须由“组内当前因子之前的乘积 × 之后的乘积”得到其余因子的乘积（参考 `torch/csrc/autograd/FunctionsManual.cpp`）。

### 算子现状分析

| 组件 | 现状 | 本任务需要补齐的能力 |
| --- | --- | --- |
| `cann/ops-sparse` | 已有 `sparse/scatter`、`sparse/coo2csr`、`sparse/csr2coo` 等算子；无 `scatter_reduce` 设备接口，公共头无 `aclSparseScatterReduce_prod` 声明 | 新增 `aclSparseScatterReduce_prod` 真实导出符号；分组乘积、计数、零因子处理、前反向 kernel；UT/ST、ATK 工程与文档 |
| `Ascend/op-plugin` | 已有 `ScatterReduceKernelNpuOpApi.cpp` 适配文件（任务书参考链接），`prod` NPU 分支缺失 | 注册 `prod` 路由，三入口打通；原地/`out` 契约与版本计数；零因子反向设备路径 |
| PyTorch 2.10.0 | `prod` 的前向、零因子梯度语义与 Autograd 注册冻结 | 逐 dtype/入口补齐；非有限因子与溢出/下溢传播按冻结基线核对 |

### 算子功能分析

对 `index` 每个有效位置 `p`，输出位置 `q` 的 `dim` 轴坐标为 `index[p]`，其余轴坐标与 `p` 相同；`S(q)` 为映射到 `q` 的源位置集合：

```text
S(q) 为空:
    result[q] = self[q]
S(q) 非空，include_self=False:
    result[q] = product(src[p] for p in S(q))
S(q) 非空，include_self=True:
    result[q] = self[q] * product(src[p] for p in S(q))
```

输入约束（固定 PyTorch v2.10.0 公开接口契约）：

| 参数 | 含义 | 数据类型 | 约束 |
| --- | --- | --- | --- |
| `self` / `input` | 初值与空分组保留值；原地为输入输出 | FP32、BF16 必验；其余按冻结兼容情况表 | strided ND，合法非连续；`output == self` 合法别名 |
| `dim` | 归约轴 | int64 属性 | 合法正负轴；零维按基线处理 |
| `index` | 每个源元素的归约目标 | int64 | 与输入同维；`index.size(d) <= src.size(d)`，非归约轴 `index.size(d) <= self.size(d)`；取值 `[0, self.size(dim))` |
| `src` | 参与乘积的源因子 | 与 `self` 相同 | strided ND，覆盖 `index` 有效区域 |
| `reduce` | 固定为 `"prod"` | str | 非法值按框架规则拒绝 |
| `include_self` | 命中位置是否包含初值 | bool | `True` / `False` |
| `output` / `out` | 独立输出或合法原地输出 | 与 `self` 相同 | `self.shape`；容量/别名/重叠按契约 |
| `grad_output` | 反向输入 | 浮点梯度契约 | `self.shape` |
| `grad_self`、`grad_src` | 反向独立输出 | 对应输入梯度 dtype | 对应 shape；满足一阶反向与特殊值契约 |

重点覆盖：正负因子、单位因子、重复索引、空分组、元素数量分布很不均衡的分组、单零/多零/`self` 为零、Inf/NaN/有符号零、溢出与下溢、零维边界、非连续布局与合法一阶反向。

# 需求分析（required）

## 需求描述

在 `cann/ops-sparse` 新增 `aclSparseScatterReduce_prod` 设备接口，完成按索引分组的乘积归约；在 `Ascend/op-plugin` 注册 `reduce="prod"` 的 ATen NPU 后端，覆盖函数式、`out=`、原地三类入口；浮点合法输入支持 `grad_self`、`grad_src` 一阶反向，反向不使用 `out/in`，全部相关计算在 NPU 执行。

## 需求拆解

1. **公共 ABI 与设备接口**：统一张量描述、handle/stream、workspace 查询与状态码；`aclSparseScatterReduce_prod` 独立声明/导出；与 amax/amin、sum/mean 任务共用 ABI 约定。
2. **前向实现**：分组乘积、`include_self`、空分组、重复索引、零因子与特殊值、非连续布局、`out=`/原地别名；并行乘积次序对末位误差的影响按精度要求验收。
3. **Torch 适配**：`PrivateUse1` 三入口；`reduce="prod"` 路由；`out` resize/别名；原地版本计数/叶子/视图/保存张量限制；确定性模式按冻结契约。
4. **一阶反向**：按任务书“前缀乘积 × 后缀乘积”实现排除当前因子的乘积；单零/多零/`self` 零/`include_self=False` 命中清零/未命中保留上游梯度；禁止 `out/in`。
5. **精度/性能/内存**：ATK 固定 200 + 随机 800；203 条性能清单（含 P-002 大批量重复索引）；额外 HBM 峰值门槛；特殊值与溢出/下溢专项。
6. **交付与合入**：ops-sparse + op-plugin 代码 PR、ATK/性能/内存材料与文档。

### 外部接口设计与调用方式

设备接口与 ATen 三入口见“详细设计-接口设计”。调用方式为：公共 C 接口直调（ops-sparse）+ PyTorch Dispatcher（op-plugin，PrivateUse1）；`reduce="prod"` 映射到 prod 设备入口。

### 内部接口模块

Host 校验/维度规范化/tiling/workspace、Device 前向 kernel、专用反向 kernel、Torch 适配层；模块间以统一张量描述符、handle/stream 与状态码交互。

### 算子模型设计（Ascend C 算子原型）

本任务为 ops-sparse 公共 C ABI 算子，不注册 Ascend C 自定义算子原型与算子信息库；算子原型即 `aclSparseScatterReduce_prod` 的 C 声明及三条 ATen schema。


# 详细设计（required）

## 算子分析

### 数学公式

设切片 `s`，`M = self.size(dim)`，`K = src.size(dim)`，`S_s(r) = {k | idx_s[k]=r}`：

$$
\text{out}_s(r) =
\begin{cases}
\text{self}_s[r], & S_s(r)=\varnothing \\
\prod_{k\in S_s(r)} \text{src}_s[k], & S_s(r)\ne\varnothing,\ \text{include\_self}=\text{False} \\
\text{self}_s[r]\cdot \prod_{k\in S_s(r)} \text{src}_s[k], & S_s(r)\ne\varnothing,\ \text{include\_self}=\text{True}
\end{cases}
$$

正向不变量：`out_s(r) = self_s(r) * Π_{k∈S_s(r)} src_s(k)`（`include_self=False` 时把 `self` 视为 1）。

**反向（任务书强制口径）**：对每个命中组，令参与因子序列为

$$
F_s(r) = \left[\text{include\_self}\ ?\ \text{self}_s[r]\right] \Vert \left(\text{src}_s[k]\right)_{k\in S_s(r)}
$$

按源位置升序排列；对参与因子 `f_i`，其余因子乘积为

$$
P_{\setminus i} = \left(\prod_{j<i} f_j\right)\cdot\left(\prod_{j>i} f_j\right)
$$

则：

$$
\text{grad\_src}_s[k] = \text{grad\_out}_s[r] \cdot P_{\setminus i(k)},\qquad
\text{grad\_self}_s[r] = \text{grad\_out}_s[r] \cdot \prod_{k\in S_s(r)}\text{src}_s[k]
$$

其中 `grad_self` 仅在 `include_self=True` 且命中时取上式，否则命中位置为 0；未命中位置 `grad_self = grad_out`，`grad_src` 按空输入契约。

该定义自动覆盖零因子情形：

- 无零：每个因子梯度为其余因子乘积；
- 单零：零位置的前缀×后缀不含零，得到其余因子乘积；非零位置乘积含零，为 0；
- 多零：任意位置的前缀×后缀至少含一个其它零，全为 0；
- `self` 为零：`grad_self` 为 `src` 全乘积；每个 `src` 梯度含 `self=0` 因子，为 0（若另有零则仍为 0）。

### 支持数据类型

| 类别 | 类型 | 交付要求 |
| --- | --- | --- |
| 必验浮点 | `float32`、`bfloat16` | 前向与合法一阶反向；BF16/FP16 以 FP32 累积乘积后按目标 dtype 写回 |
| 需核验原生支持情况 | `float16`、`float64`、整数及其它基线合法 dtype | 逐项对照 PyTorch v2.10.0 CPU 支持情况表；整数仅验收前向；不支持组合保留错误语义 |
| 索引 | `int64` | 越界/非法 dtype/shape/device 拒绝 |

### 支持形状与布局

- 一维、二维及更高维，合法零维边界；`dim` 支持正负轴。
- `index.size(d) <= src.size(d)`，非归约轴 `index.size(d) <= self.size(d)`；索引 `[0, self.size(dim))`。
- 支持连续与合法非连续输入输出；`out=` 支持合法非连续输出。
- 空 `index` 与未命中位置保留 `self`；空分组保留 `self`。

## 接口设计

### 设备接口（C ABI）

与 amax/amin、sum/mean 任务共用描述类型与 ABI；新增：

```cpp
aclsparseStatus_t aclSparseScatterReduce_prodGetWorkspaceSize(
    aclsparseHandle_t handle,
    const aclsparseScatterReduceTensorDesc* self,
    int64_t dim,
    const aclsparseScatterReduceTensorDesc* index,
    const aclsparseScatterReduceTensorDesc* src,
    bool includeSelf,
    aclsparseScatterReduceTensorDesc* output,
    size_t* workspaceSizeInBytes);

aclsparseStatus_t aclSparseScatterReduce_prod(
    aclsparseHandle_t handle,
    const aclsparseScatterReduceTensorDesc* self,
    int64_t dim,
    const aclsparseScatterReduceTensorDesc* index,
    const aclsparseScatterReduceTensorDesc* src,
    bool includeSelf,
    aclsparseScatterReduceTensorDesc* output,
    void* workspace,
    size_t workspaceSizeInBytes);
```

约定同前：handle 绑定设备/stream；output 可写，原地为合法别名；workspace 按查询值分配；状态码覆盖非法参数/越界/不匹配/容量不足/资源不足；符号真实导出并附头文件、导出清单、调用示例。

### Torch / ATen 接口

固定 `reduce="prod"`；三条 ATen 入口经 Dispatcher 到达 NPU 分支；`out` 返回调用方对象并遵循 resize/dtype/device/stride/别名契约。

## 算子实现

### 总体架构

```mermaid
flowchart LR
    A[torch.scatter_reduce(reduce=prod) / Tensor 方法 / 原地] --> B[ATen Dispatcher（PrivateUse1）]
    B --> C[op-plugin ScatterReduce NPU 适配层]
    C --> D[aclSparseScatterReduce_prod]
    D --> E[Host 校验 / 维度规范化 / tiling / workspace]
    E --> F[Ascend C Kernel：初始化 → 分组 → 前缀乘积/后缀乘积 → 回写]
    C --> G[Autograd：scatter_reduce_backward(prod)]
    G --> H[NPU 专用反向 kernel：前缀×后缀，禁止 out/in]
```

### Host 侧设计

1. **参数校验**：描述符/dtype/device/dim/index 位宽/shape/值域/output 容量与别名/`out=` 重叠；`out=` 需要梯度时由 Autograd 拒绝；workspace 容量。
2. **维度规范化**：`dim` 移至最内逻辑轴，非归约轴展平为切片；stride 生成切片基址；非连续输入按需连续化（计入接口成本）。
3. **分核与 tiling**：
   - 切片数 ≥ AIV 时按切片分核；否则单切片按 `K` 分段，段内先做乘积，段间再做乘积合并（乘法结合律；浮点末位差异按精度标准验收）。
   - **分组路径（默认）**：直方图 + 前缀和 + 稳定计数排序，形成组内连续序列。
   - **长组**：组内按 UB 分块，块内/块间乘积树；对超长组（P-002 级）采用并行前缀扫描（Blelloch）降低串行深度。
   - **数值缩放**：普通用例按任务书控制因子幅度；实现中对每组可选“按最大绝对值归一 + 指数计数”，缓解长链乘积上溢/下溢，最终按指数还原并保留符号与零计数。
   - **tilingKey 规划**：按 dtype、路径（分组/原子/快速）、include_self、入口（函数式/out/原地）组合生成 tilingKey，kernel 侧按模板实例分派，避免运行时分支。
4. **workspace（有界分块）**：桶计数（`4 × min(M, 2^16)`）+ 每核容量块（`AIV × 128 KiB（按实际核数调整，总额 ≤ 12 MiB）`，暂存 `(slot, value, srcPos)`）+ 前缀/后缀部分积 scratch（≤1 MiB），默认上界 ≤16 MiB；极端长尾/超长组按桶容量多趟扫描，部分积（含零计数与符号）在输出/梯度上合并，峰值不随 K 线性增长，满足“额外峰值 ≤ max(16 MiB, 1.5 × GPU 对照)”。
5. **异步/生命周期**：kernel 入队当前流；临时缓冲覆盖执行；非默认流/跨流事件/并发隔离在 UT/ST 验证。

### Kernel 侧设计

1. **初始化**：按 stride 将 `self` 切片写入输出；空组/未命中保留。
2. **分组**：直方图计数 → 前缀和 → 稳定计数排序，得到每组的 `(src 值, 源位置)`。
3. **前向乘积**：
   - 组内并行树形乘积（32-lane warp 协作 + 块间合并）；`include_self=True` 时将 `self` 作为首个因子。
   - 结果按输出 stride 回写；BF16/FP16 升 FP32 计算，RNE 写回。
   - 特殊值：`0 * Inf = NaN`、`Inf` 符号、`NaN` 传播按冻结基线；有符号零按 CPU Golden 规则核验。
4. **反向 kernel（核心）**：
   - 对每组构造参与因子序列（`include_self` 时 `self` 在首），计算**前缀乘积** `pre[i]=Π_{j<i} f_j` 与**后缀乘积** `suf[i]=Π_{j>i} f_j`，`P_{\setminus i}=pre[i]*suf[i]`。
   - `grad_src` 按源位置写回；`grad_self` 单独由 `Π src` 得到（命中且 `include_self=True`），命中且 `include_self=False` 为 0，未命中为 `grad_out`。
   - 零因子无需特判：前缀/后缀天然得到上述单零/多零语义；若采用缩放路径，零计数与符号单独维护，缩放不改变零的判定。
   - 超长组：并行前缀扫描 + 后缀扫描，块间偏移用“块乘积”传递；保证 `O(K)` 总工作量、`O(log L)` 深度。
   - 明确禁止 `out/in`：反向 kernel 不读取前向输出作为除数，避免零因子与精度问题；以 UT 断言（输入含零时反向仍正确）固化。
5. **原地/`out=` 保护**：原地模式前向在初始化阶段缓存命中位置初值（`include_self` 需要），反向需要的 `self/src` 由 Autograd 保存；`out=` 别名按 Host 校验。

### 反向设计（与 Autograd 对接）

- 优先复用 PyTorch `scatter_reduce_backward` 的框架逻辑；若其 `prod` 反向依赖不满足“禁止 out/in”或存在 CPU 回退，则在 ops-sparse 提供专用反向 kernel，并通过 op-plugin 将 `prod` 反向注册到该 kernel。
- 验收覆盖：仅对 `self` 求导、仅对 `src` 求导、同时求导；`FP32/BF16`、两种 `include_self`、输出梯度数量/shape/dtype/device；空 `index` 时 `grad_self=grad_out`、`grad_src` 空契约。
- 特殊值：零与 Inf 相乘、同组多零、被排除的非有限 `self`、空组非有限初值、乘积溢出/下溢，按冻结基线单列。

### Torch 适配层设计

- op-plugin 新增 `prod` 分支；`out` 处理 resize/别名；原地返回并更新原 `self`，版本计数由 `ADInplaceOrView` 维护；叶子/视图/保存张量限制按框架规则。
- 确定性：普通模式允许并行乘积末位差异；`torch.use_deterministic_algorithms(True)` 时走固定顺序路径（组内固定树形/扫描顺序），保证可复现或按契约明确拒绝。
- 设备/流：当前设备与当前流；临时张量经框架 allocator。

### 与标杆实现的对比

| 维度 | PyTorch 2.10 CUDA 参考 | 本设计 | 差异与原因 |
| --- | --- | --- | --- |
| 前向乘积 | 逐元素 scatter 乘积（组内顺序由调度决定） | 分组 + 组内树形乘积/并行扫描 | 降低长组串行深度；末位差异按混合容差验收 |
| 反向 | `scatter_reduce_backward(prod)` 的零因子处理 | 强制“前缀乘积 × 后缀乘积”，禁止 `out/in` | 任务书明确要求；避免除零/抵消误差，单零/多零语义天然正确 |
| 数值范围 | 普通用例受控幅度 | 受控幅度 + 可选归一/指数缩放 | 缓解长链乘积上溢/下溢；特殊值单独判定 |
| 能力边界 | 覆盖多 reduce 模式 | 本任务仅 prod；其余模式由兄弟任务交付 | 按任务书范围拆分 |

参考源码：PyTorch `v2.10.0` 的 `native_functions.yaml`、`tools/autograd/derivatives.yaml`、`torch/csrc/autograd/FunctionsManual.cpp`；op-plugin 参考 `ScatterReduceKernelNpuOpApi.cpp`。设备实现拟落在 `sparse/scatter_reduce/arch35/`。


## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Ascend 950PR / 950DT（arch35） | √ |

## 算子约束限制

- `index` 必须为 int64 且在值域内；越界/非法 dtype/shape/device 拒绝。
- `self`、`src`、`output` dtype 一致；输出 shape 为 `self.shape`。
- 原地入口仅允许合法别名；不允许与输入/workspace 重叠。
- 整数输入仅前向；`out=` 不参与反向；`index` 不求导。
- 普通用例因子幅度按任务书控制，保证乘积/梯度在可验收数值范围；特殊值与溢出/下溢单独判定。

# 可维可测分析

## 精度标准/性能标准/内存标准

| 验收标准 | 要求 | 标准来源 |
| --- | --- | --- |
| 精度 | 原生与 Torch 各 200 固定 + 800 随机；FP32 `atol=rtol=2^-13`、BF16 `2^-7`、FP16 `2^-10`，匹配率 ≥0.99，最大有限绝对误差 `max(1e-2/1e-1, 32*ULP)`；整数逐元素一致；零因子/特殊值单列；任一梯度失败即整例失败 | 任务书 3.2 节；混合容差标准 |
| 性能 | 203 条冻结用例（含 P-002 大批量重复索引）；前向与合法反向逐例 `GPU Kernel 中位 / NPU Kernel 中位 >= 0.3`；≥30 次采样中位、预热 ≥10；报告 Event 与前后向合计 | 任务书 3.3 节；GPU 标杆 PyTorch 2.10.0 `cu126` |
| 内存 | 额外峰值 `<= max(16 MiB, 1.5 × GPU 对照)`；>500 MiB I/O 按“峰值比 ≤1.5”或“workspace ≤112 MiB 且 ≤L2”路线举证 | 任务书 3.4 节 |
| 设备执行 | 前反向全部相关 kernel 在 NPU；Dispatcher + profiler；零因子反向专项 | 任务书 2.2/3.2/3.5 节 |

> 设计阶段仅冻结口径；实测数据在 `task_submission/2.1~4.2` 中提交。

## 测试设计

1. **ATK 套件**：原生 `accuracy_fixed_200.json` + `accuracy.yaml`；Torch `torch_accuracy_fixed_200.json` + `torch_accuracy.yaml`；覆盖两种 `include_self`、三类入口、合法 dtype/维数、前向与合法反向；逐例保存 ID/seed/参数/SHA256。
2. **代表场景**：
   - ACC-001 分组门控乘积：`src/index=[1024,32]`、`self=[64,32]`、`dim=0`，因子幅度靠近 1 且含负号，两种 `include_self`。
   - ACC-002 零因子梯度：`src/index=[513,17]`、`self=[41,17]`，各组分别无零/单零/多零/`self=0`，`dim=0/-2`。
   - ACC-003 多维与非连续边界：`src/index=[5,37,129]`、`self=[5,37,23]`、`dim=2/-1`，非连续输入输出，特别值（Inf/NaN/±0）变体。
3. **专项**：单零/多零/`self` 零反向、`include_self=False` 命中清零与未命中保留、空 `index` 恒等、版本计数、确定性开关、溢出/下溢、非法参数、多流并发。
4. **设备路由**：Dispatcher 表 + profiler，覆盖默认/非默认流与异步临时生命周期。

## 兼容性分析

- 新增 `aclSparseScatterReduce_prod` 与 `sparse/scatter_reduce/arch35/`，不修改既有 ABI；公共头增量声明回归既有调用者。
- op-plugin 仅新增 `prod` 分支，已有 reduce 模式回归不受影响。
- 与目标分支已落地注册/公共框架对齐，重合时复用目标分支注册。

- 本任务在 ops-sparse 公共 C ABI 层实现，不新增 ops-math 算子原型/算子信息库条目；调用框架为公共 C 接口直调 + PyTorch（op-plugin）。

## 风险与应对

| 风险 | 影响 | 应对 |
| --- | --- | --- |
| 长链乘积上溢/下溢 | 精度失败 | 任务书受控幅度 + 归一/指数缩放路径；特殊值单列 |
| 零因子反向语义错误 | 整例失败 | 前缀×后缀 + 零计数/符号维护；UT 覆盖单零/多零/`self` 零 |
| 长组反向串行慢 | 性能不达标 | 并行前缀/后缀扫描，块间乘积传递，O(log L) 深度 |
| 并行乘积顺序导致末位差异 | 精度超差 | 固定顺序/确定性路径；按混合容差与升精度 Golden 验收 |
| `out=`/原地别名冲突 | 结果错误 | Host 校验 + 保存必要初值；`out=` 不参与反向 |

## 交付件与合入计划

| 交付项 | 内容 |
| --- | --- |
| ops-sparse | 公共声明/导出、host/kernel/tiling、前向与专用反向 kernel、UT/ST、文档 |
| op-plugin | `prod` 注册与三入口、别名/版本计数、回归测试 |
| 验收材料 | ATK 入口/Golden/比较器、性能/内存采集与报告、零因子专项日志 |
| PR 计划 | 设计文档 PR（本文件）→ 开发/自验 → 代码 PR（ops-sparse + op-plugin） |

## 附录：修订记录

| 日期 | 版本 | 说明 |
| --- | --- | --- |
| 2026-12-09 | v1.0.0 | 初版：需求、接口、前缀/后缀反向、测试与验收口径 |