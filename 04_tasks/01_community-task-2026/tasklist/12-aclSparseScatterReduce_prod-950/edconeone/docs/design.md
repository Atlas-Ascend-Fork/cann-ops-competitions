# aclSparseScatterReduce_prod 算子设计文档（Ascend 950）

- **任务名称**：12 月社区任务 — `aclSparseScatterReduce_prod` 算子开发（950）
- **贡献者**：`edconeone`
- **目标硬件**：Ascend 950PR（正式功能/精度/性能/内存验收）与 Ascend 950DT（`arch35` / DAV-3510）
- **目标代码仓**：
  - 公共接口与 Ascend C 设备实现：`https://gitcode.com/cann/ops-sparse`（`include/cann_ops_sparse.h`、`sparse/scatter_reduce/`）
  - Torch 后端注册与适配：`https://gitcode.com/Ascend/op-plugin`（`op_plugin/ops/opapi/ScatterReduceKernelNpuOpApi.cpp` 及独立可加载注册扩展）

---

## 1. 需求概述与现有基线分析

### 1.1 任务目标

面向昇腾 950 平台，基于 C++、Ascend C（`arch35` SIMT/Vector）与 `ops-sparse` 公共 C ABI 实现分组乘积归约算子 `aclSparseScatterReduce_prod`，并接入 PyTorch 2.10 原生 `scatter_reduce(reduce="prod")` 后端。覆盖：

- **三类 Torch 入口**：函数式 `aten::scatter_reduce.two`、`out=` 入口 `aten::scatter_reduce.two_out`、原地入口 `aten::scatter_reduce_.two`；
- **两种 `include_self` 模式**：`include_self=True` 与 `include_self=False`；
- **完整数据类型与布局**：必验 `float32`、`bfloat16`，同时支持 `float16`、`float64` 及整数类型 `uint8`/`int8`/`int16`/`int32`/`int64`；支持 0D/1D/2D/3D/高维、正负 `dim`、空张量、连续及任意合法非连续 strided 视图；
- **完整一阶反向（NPU 全程执行、零 CPU 回退）**：覆盖仅对 `self` 求导、仅对 `src` 求导及联合求导；有限输入严格采用**分组前缀-后缀排除乘积（prefix-suffix product）**计算其余因子之积，**禁止使用 `out / in` 除法**，精确处理无零、单零、多零、`self` 为零及未命中位置梯度。

### 1.2 现有基线现状调研

经对 `cann/ops-sparse`、`Ascend/op-plugin` 及 Ascend 950PR 实机环境核查：

1. **`cann/ops-sparse`**：当前已有 1D 稀疏向量写回算子 `aclsparseScatter`（`sparse/scatter/arch35/`），采用 `arch35` SIMT（`__simt_vf__ __aicore__` + `asc_vf_call`）实现，但尚无多维 strided 稠密张量分组归约接口 `aclSparseScatterReduce_prod` 及统一 strided 张量描述符。
2. **`Ascend/op-plugin`**：当前 `ScatterReduceKernelNpuOpApi.cpp` 仅在 `< 950` 且 `include_self=True && (sum|add) && fp32` 时走 `aclnnScatterReduce`，**在 Ascend 950PR 上 `reduce="prod"` 全量回退至 CPU（`self.cpu()/index.cpu()/src.cpu()`）**，导致严重的 D2H/H2D 拷贝与性能劣化。
3. **实机硬件探查（Ascend 950PR）**：
   - 通过 `aclrtGetDeviceInfo(dev, ACL_DEV_ATTR_L2_CACHE_SIZE, &val)` 实测查询到本机 L2 Cache 容量为 `134,217,728` 字节（128 MiB）；按任务书 §3.4 规定，片上工作区上限取 `min(112 MiB, 设备查询 L2) = 112 MiB (117,440,512 字节)`。

---

## 2. 数学定义、接口契约与支持矩阵

### 2.1 前向与一阶反向数学语义

对 `index` 中每个合法坐标 $p \in \prod_{d=0}^{k-1}[0, I_d)$，定义其映射目标坐标 $q$ 满足：$q_d = p_d\;(d \neq \text{dim})$ 且 $q_{\text{dim}} = \text{index}[p]$。令 $S(q) = \{p \mid \text{map}(p) = q\}$ 为映射到位置 $q$ 的全部源位置集合：

- **前向**：
  - $S(q) = \emptyset \implies \text{output}[q] = \text{self}[q]$（逐比特保留，含 `-0.0`、`NaN`、`±Inf`）；
  - $S(q) \neq \emptyset,\;\text{include\_self}=\text{False} \implies \text{output}[q] = \prod_{p \in S(q)} \text{src}[p]$；
  - $S(q) \neq \emptyset,\;\text{include\_self}=\text{True} \implies \text{output}[q] = \text{self}[q] \cdot \prod_{p \in S(q)} \text{src}[p]$。
- **一阶反向**（要求 `src.shape == index.shape`，`index` 不求导）：
  对任意目标桶 $q$，构造该桶有序参与因子序列 $F(q) = [f_0, f_1, \dots, f_{M-1}]$（当 `include_self=True` 时 $f_0 = \text{self}[q]$，其余为 $\text{src}[p]$；当 `include_self=False` 时仅含 $\text{src}[p]$）：
  - 定义前缀积 $P_i = \prod_{j < i} f_j$（$P_0 = 1$）与后缀积 $Q_i = \prod_{j > i} f_j$（$Q_{M-1} = 1$）；
  - 每个参与因子的排除乘积为 $E_i = P_i \cdot Q_i$，其梯度为 $\nabla f_i = \text{grad\_output}[q] \cdot E_i$；
  - 当 `include_self=False` 时：若 $S(q) \neq \emptyset$ 则 $\text{grad\_self}[q] = 0$，若 $S(q) = \emptyset$ 则 $\text{grad\_self}[q] = \text{grad\_output}[q]$；
  - 空 `index` 时：$\text{grad\_self} = \text{grad\_output}$，$\text{grad\_src}$ 为与 `src` 同形的零张量。
  - **天然零因子精确性**：
    - 0 个零：$E_i = \prod_{j \neq i} f_j$，符号与幅值精确；
    - 1 个零（位于 $z$）：$P_z, Q_z$ 均不含零，故 $E_z = \prod_{j \neq z} f_j$，其余 $i \neq z$ 必含 $f_z=0$ 故 $E_i = 0$；
    - $\ge 2$ 个零：对所有 $i$，前缀或后缀必含至少一个零，故所有 $E_i = 0$。
  - 全程不执行任何 `out / in` 除法，彻底消除 `0 / 0 = NaN` 或下溢除零异常。

### 2.2 `ops-sparse` 统一 C ABI 设计

在 `include/cann_ops_sparse.h` 中扩展统一 strided 多维张量描述符（供五类 `aclSparseScatterReduce_*` 共用）与乘积归约接口：

```c
// 统一多维 strided 张量描述符（不透明句柄，供全部 ScatterReduce 接口复用）
typedef struct aclsparseStridedTensorDescr* aclsparseStridedTensorDescr_t;
typedef struct aclsparseStridedTensorDescr const* aclsparseConstStridedTensorDescr_t;

aclsparseStatus_t aclsparseCreateStridedTensor(
    aclsparseStridedTensorDescr_t* descr,
    int32_t ndim,
    const int64_t* shape,
    const int64_t* strides,      // 元素步长
    aclDataType valueType,
    void* values);

aclsparseStatus_t aclsparseDestroyStridedTensor(
    aclsparseConstStridedTensorDescr_t descr);

// 前向工作区查询与执行（正式导出符号 aclSparseScatterReduce_prod）
aclsparseStatus_t aclSparseScatterReduce_prod_bufferSize(
    aclsparseHandle_t handle,
    aclsparseConstStridedTensorDescr_t self,
    int64_t dim,
    aclsparseConstStridedTensorDescr_t index,
    aclsparseConstStridedTensorDescr_t src,
    bool include_self,
    aclsparseStridedTensorDescr_t output,
    size_t* workspaceSizeInBytes);

aclsparseStatus_t aclSparseScatterReduce_prod(
    aclsparseHandle_t handle,
    aclsparseConstStridedTensorDescr_t self,
    int64_t dim,
    aclsparseConstStridedTensorDescr_t index,
    aclsparseConstStridedTensorDescr_t src,
    bool include_self,
    aclsparseStridedTensorDescr_t output,
    void* workspace,
    size_t workspaceSizeInBytes);

// 一阶反向工作区查询与执行（前缀-后缀排除乘积，无除法）
aclsparseStatus_t aclSparseScatterReduce_prod_backward_bufferSize(
    aclsparseHandle_t handle,
    aclsparseConstStridedTensorDescr_t grad_output,
    aclsparseConstStridedTensorDescr_t self,
    int64_t dim,
    aclsparseConstStridedTensorDescr_t index,
    aclsparseConstStridedTensorDescr_t src,
    bool include_self,
    bool need_grad_self,
    bool need_grad_src,
    size_t* workspaceSizeInBytes);

aclsparseStatus_t aclSparseScatterReduce_prod_backward(
    aclsparseHandle_t handle,
    aclsparseConstStridedTensorDescr_t grad_output,
    aclsparseConstStridedTensorDescr_t self,
    int64_t dim,
    aclsparseConstStridedTensorDescr_t index,
    aclsparseConstStridedTensorDescr_t src,
    bool include_self,
    aclsparseStridedTensorDescr_t grad_self,   // 可为 nullptr（当无需 grad_self）
    aclsparseStridedTensorDescr_t grad_src,    // 可为 nullptr（当无需 grad_src）
    void* workspace,
    size_t workspaceSizeInBytes);
```

- **ABI 兼容与原地契约**：允许 `output` 与 `self` 指向同一设备存储与步长（`output == self` 原地模式），同时拒绝 `output` 与 `src` 或 `index` 的非法重叠；允许 `workspace == nullptr` 当且仅当查询到的 `workspaceSizeInBytes == 0`（如空张量或片上小切片路径），否则使用调用方传入的异步工作区或内部安全检查返回错误码。
- **执行流与设备绑定**：复用 `aclsparseHandle_t` 携带的 `aclrtStream`（支持 `aclsparseSetStream` 绑定当前 PyTorch NPU stream，兼容非默认流、跨流事件与多流并发，不引入额外全局同步）。

### 2.3 数据类型、维度与入口兼容矩阵（设计目标）

| 维度 / 属性 | 支持范围 | 备注 |
| --- | --- | --- |
| 必验浮点类型 | `float32`、`bfloat16` | 前向 + 完整一阶反向（FP32 中间高精度累加） |
| 扩展浮点类型 | `float16`、`float64` | 前向 + 完整一阶反向（FP16 升 FP32 累加；FP64 原生双精度计算） |
| 整数类型 | `uint8`、`int8`、`int16`、`int32`、`int64` | 前向按 PyTorch 2.10 整数环绕语义逐元素精确匹配 |
| 索引类型 | `int64` | 其他索引 dtype 按契约报错 |
| 维数与 `dim` | 0D、1D、2D、3D、4D 及最高 8D；支持负轴 `[-ndim, ndim-1]` | 0D 支持 `dim ∈ {0, -1}`；越界按契约报错 |
| 布局与尺寸 | 连续及任意合法 strided 视图；`index.size(d) <= src.size(d)`，非归约轴 `index.size(d) <= self.size(d)` | 反向要求 `src.shape == index.shape` |
| Torch 入口 | `aten::scatter_reduce.two`、`aten::scatter_reduce.two_out`、`aten::scatter_reduce_.two` | `out=` 启用梯度且输入需梯度时抛出 `RuntimeError`；原地遵守叶子/视图/版本计数契约 |

---

## 3. 核心算法与 Ascend C（arch35）设备实现设计

### 3.1 切片独立性分解与非连续寻址

沿归约轴 `dim` 将任意 $k$ 维张量分解为：
- 归约轴长度：$L_{\text{src}} = I[\text{dim}]$，$L_{\text{self}} = S[\text{dim}]$；
- 切片维度数：$B = \prod_{d \neq \text{dim}} I[d]$ 个相互独立的 1D 切片。

每个切片 $s \in [0, B)$ 内的元素只会归约到同一切片 $s$ 内的 $L_{\text{self}}$ 个桶，不同切片间**完全无数据依赖**。在 Kernel 中通过定长元数据结构 `StridedMeta`（`ndim`、`shape[8]`、`stride[8]`、已归一化的 `dim` 及预处理快速除数）直接计算任意 strided 偏移，无需为非连续输入/输出分配全量连续临时拷贝。

### 3.2 面向任意分布的两级通用并行架构（零特化）

传统的原子 CAS 累乘在长尾/热点桶场景（如数万个元素同时映射到同一索引，如 P-002）下会产生严重串行争用（GPU 耗时高达 423 ms / 847 ms）。本方案采用**完全通用的桶驱动（Bucket-CSR）+ 双粒度并行归约与前缀-后缀扫描算法**，严格按硬件片上容量与动态桶大小自适应调度，绝不对特定 shape、case 或随机种子做特化分支：

```mermaid
flowchart TD
    A["Host 校验与切片元数据构建"] --> B{"空 index 或 0D 边界?"}
    B -- "是" --> C["单 Kernel 快速路径: 直接拷贝或标量乘积"]
    B -- "否" --> D{"单切片是否适配片上共享内存? (L_self 与 L_src 均较小)"}
    D -- "是 (Tier 1)" --> E["片上单 Kernel 路径: Block 内直方图 + 扫描 + 归约/前缀后缀 (0 全局工作区)"]
    D -- "否 (Tier 2)" --> F["工作区受限分片调度 (Workspace <= 64 MiB < 112 MiB L2)"]
    F --> G["Stage 1: 桶计数直方图 (bucket_count)"]
    G --> H["Stage 2: 分层并行前缀和 (bucket_offset)"]
    H --> I["Stage 3: 桶成员收集 (CSR group_members)"]
    I --> J{"Stage 4: 动态桶长双粒度分发"}
    J -- "轻/中桶 (m_g <= T_heavy)" --> K["1 Thread / Bucket: 寄存器/单次扫描完成前向乘积或反向前缀-后缀积"]
    J -- "重桶/长尾桶 (m_g > T_heavy)" --> L["1 Block (256 Threads) / Bucket: 块内并行树归约 + 块内前缀/后缀双扫描"]
```

1. **Tier 1（片上单 Kernel 切片路径）**：
   - 当切片归约长度与输出桶数满足片上共享内存容量约束时，单个 SIMT ThreadBlock 处理一个或多个完整切片：在片上共享内存内完成直方图计数、桶偏移扫描与前向乘积 / 反向前缀-后缀计算，**单次 Kernel Launch、零全局 Workspace 占用**，最小化小规模用例的调度开销。
2. **Tier 2（有界工作区分片 CSR-Bucket 路径）**：
   - **空间上界保证**：按静态可证公式将切片（或超大 1D 场景下的 $L_{\text{src}}$ 维度）划分为满足总工作区 $\le W_{\max}$（默认 $64\text{ MiB}$，严格低于 $\min(112\text{ MiB}, \text{L2})$）的波次执行：
     $$W_{\text{wave}} = B_{\text{wave}} \cdot \big(2 \cdot L_{\text{self}} \cdot 4\text{B} + L_{\text{src}} \cdot 4\text{B} + \mathbb{I}_{\text{bwd}} \cdot L_{\text{src}} \cdot S_{\text{acc}}\big) + W_{\text{scan}}$$
     其中 `bucket_count`、`bucket_offset`、`bucket_cursor` 各 4B/桶，`group_members` 4B/元素，反向时辅助 `prefix_buf` 为 $S_{\text{acc}}$（FP32 为 4B、FP64 为 8B）。当单切片 $L_{\text{src}}$ 极大（如极端 1D 用例）时，进一步沿 $L_{\text{src}}$ 分块执行两趟块间前缀-后缀聚合，确保任意规模下工作区严格 $\le 64\text{ MiB}$。
   - **长尾抗争用双粒度计算**：
     - **轻/中桶（$m_g \le T_{\text{heavy}}$，$T_{\text{heavy}} = 256$）**：每线程负责一个桶。前向顺序累乘；反向正向遍历写入 `prefix_buf`，逆向遍历维护运行后缀 `suffix` 并直接写出 `grad_src[p] = g_out * prefix_buf[pos] * suffix`，末尾得出 `grad_self`。
     - **重桶/长尾桶（$m_g > T_{\text{heavy}}$）**：每个重桶分配一个完整 ThreadBlock（256 线程），将 $m_g$ 个成员均分为 256 段。
       - **前向**：各线程独立计算段内乘积，随后在共享内存内完成 256 路并行树规约。
       - **反向**：(a) 各线程对本段正向扫描写入段内独占前缀至 `prefix_buf` 并得出段总积 $T_t$；(b) 共享内存内对 $T_{0..255}$ 执行并行块级前缀积与后缀积扫描，得到 `blk_pref[t]` 与 `blk_suff[t]`；(c) 各线程对本段逆向扫描维护 `local_suff`，写出 `grad_src[p] = g_out * blk_pref[t] * prefix_buf[pos] * local_suff * blk_suff[t]`；同时由全部段总积直接得出 `grad_self`。
   - **时间复杂度**：对任意极端长尾分布（如 32,768 个元素汇聚至单个桶），耗时从串行 $O(m_g)$ 降至并行 $O(m_g / 256 + \log 256)$，彻底消除热点瓶颈。

### 3.3 特殊值与数值精度保障

- **低精度累加策略**：`bfloat16` 与 `float16` 在内核中先转换至 `float32` 执行所有乘积与前缀-后缀扫描，写回前再按 RNE 舍入回目标类型；`float32` 采用 `float32`（必要时可验证混合容差余量）；`float64` 全程双精度；整数类型使用原生定宽整型乘法。
- **未命中与原地安全**：
  - 未命中切片（当 $I[d] < S[d], d \neq \text{dim}$）以及桶内 $m_g = 0$ 的位置，当 `output != self` 时逐比特复制 `self[q]`，当 `output == self` 时保持原位不动，严格保留 `-0.0`、`NaN` 与 `±Inf`。
  - 当 `output == self` 原地执行且 `include_self=True` 时，在读取 `self[q]` 参与乘积后再覆写 `output[q]`，无读写竞争；当反向需要原始 `self` 值且入口为原地调用时，在 Torch Autograd 层保存 `self` 副本（其拷贝与内存成本纳入接口计时与内存统计）。

---

## 4. Torch 后端接入与工程目录规划

### 4.1 Dispatcher 与 Autograd 路由设计

1. **`PrivateUse1` 前向注册**（`aten::scatter_reduce.two`、`aten::scatter_reduce.two_out`、`aten::scatter_reduce_.two`）：
   - 当 `reduce == "prod"` 时，完成与 PyTorch 2.10 一致的参数校验（`dim` 范围、`index.dtype == int64`、`self.dtype == src.dtype`、维度与尺寸关系、同设备、别名与重叠检测），从当前 NPU stream 获取/绑定 `aclsparseHandle_t`，经 `c10::CachingAllocator`（即 `at::empty`）申请有界工作区（完整纳入框架内存追踪与流生命周期管理），调用 `libops_sparse.so` 导出的 `aclSparseScatterReduce_prod`。
   - 非 `"prod"` 分支保持向原有后端/回退实现透传，不破坏其他归约模式。
2. **`AutogradPrivateUse1` 一阶反向注册**：
   - 对 `aten::scatter_reduce.two` 与 `aten::scatter_reduce_.two` 在 `reduce == "prod"` 且启用自动微分时接入自定义 `torch::autograd::Function`：
     - 前向通过 `AutoDispatchBelowAutograd` 真实分发至上述 `PrivateUse1` 实现（原地调用严格校验叶子张量与视图约束并执行 `mark_dirty` 更新版本计数，必要时保存旧 `self` 副本）；
     - `out=` 入口在 `GradMode::is_enabled()` 且任一输入 `requires_grad()` 时按 PyTorch 契约抛出 `RuntimeError`；
     - 反向检查 `task_input_requires_grad`（支持仅 `self`、仅 `src`、联合求导），直接调用 `aclSparseScatterReduce_prod_backward` 在 NPU 侧一步生成 `grad_self` 与/或 `grad_src`，保证前反向**零 CPU 计算回退、零 D2H/H2D 拷贝**。
3. **独立可加载与 `op-plugin` 合入衔接**：
   - 在 `Ascend/op-plugin` 对应源码 `op_plugin/ops/opapi/ScatterReduceKernelNpuOpApi.cpp` 提供正式合入补丁；
   - 同时在验收工程中交付可独立编译加载的 PyTorch C++ 扩展（注册至 `aten` `PrivateUse1` 与 `AutogradPrivateUse1`）以及 Native Python 适配器模块（供 `DECEMBER_NPU_ADAPTER` 加载调用 `libops_sparse.so` 的 `aclSparseScatterReduce_prod` 导出符号），确保独立验收环境开箱即用。

### 4.2 代码与文件组织

- **`ops-sparse` 仓新增/修改**：
  - `include/cann_ops_sparse.h`：新增 `aclsparseStridedTensorDescr_t` 与 `aclSparseScatterReduce_prod[_bufferSize|_backward|_backward_bufferSize]` 声明；
  - `sparse/scatter_reduce/arch35/`：
    - `scatter_reduce_prod.h` / `scatter_reduce_prod_host.cpp`（参数校验、tiling、分片调度与工作区管理）
    - `scatter_reduce_prod_tiling.h`（Host/Device 共享 tiling 与 `StridedMeta` 结构）
    - `scatter_reduce_prod_kernel.h` / `scatter_reduce_prod_kernel.cpp`（Tier 1 片上单 Kernel 与 Tier 2 分片 CSR-Bucket + 轻重双粒度前反向 SIMT Kernel）
  - `sparse/scatter_reduce/README.md` 与单元测试。
- **`op-plugin` 仓修改**：
  - `op_plugin/ops/opapi/ScatterReduceKernelNpuOpApi.cpp`：新增 `reduce == "prod"` 的 NPU 原生路由与 Autograd 设备反向对接；
  - `test/test_base_ops/test_scatter_reduce.py`：补充 `prod` 模式前反向、零因子、特殊值与非连续回归用例。

---

## 5. 验证计划与风险控制

### 5.1 精度、功能与泛化性验证计划

1. **官方 ATK 精度套件（Native + Torch 双入口）**：
   - 安装发布仓最新 ATK wheel 并固定版本；
   - 分别跑通 Native 固定 200 条（`accuracy_fixed_200.json`）+ 现场随机 800 条（`accuracy.yaml`）与 Torch 固定 200 条（`torch_accuracy_fixed_200.json`）+ 现场随机 800 条（`torch_accuracy.yaml`），全部 `--pair cpu_npu`，核验常规类、特殊值类与非法参数类 100% 通过；
   - 验证三个代表场景（ACC-001/002/003）、单零/多零/`self` 为零梯度、独立求导（仅 `self` / 仅 `src` / 联合）、`out=` 求导拒绝、原地版本计数与非默认 stream/多流并发。
2. **样例外泛化回归测试**：
   - 额外构造非对齐高维 shape（1D/2D/3D/4D/5D）、超大单桶热点、全冲突、全空桶、非连续转置/切片视图、多组新随机种子及极端溢出/下溢专项，确保零特化、强泛化。

### 5.2 性能与内存验证计划

1. **203 条冻结性能用例**：
   - 在 Ascend 950PR 上运行 `performance/collect_npu.py`（预热 $\ge 10$ 次、采样 $\ge 30$ 次，默认 50 次）并与官方 `gpu_performance_Reduce_prod.csv` 逐例比对，确保全部前向与反向阶段满足 `GPU Kernel 中位数 / NPU Kernel 中位数 >= 0.3` 且留足安全余量，且每条用例无 `memory_only`/`missing_activity`/`trace_error`。
2. **HBM 峰值与 L2 工作区双重达标**：
   - 全量用例验证 NPU 额外峰值 $\le \max(16\text{ MiB}, 1.5 \times \text{GPU 额外峰值})$；
   - 对 $> 500\text{ MiB}$ 专项（`--memory-only`，`[4194304, 16] -> [262144, 16]`，约 1 GiB 物理 I/O），同步提交完整分配追踪、工作区上界公式（$\le 64\text{ MiB} < \min(112\text{ MiB}, 128\text{ MiB})$）与 `ACL_DEV_ATTR_L2_CACHE_SIZE` 实测证据。

### 5.3 风险与应对

| 风险项 | 影响 | 应对措施 |
| --- | --- | --- |
| 极端长尾分布（单桶数万重复索引） | 原子累乘严重串行超时 | 采用桶长动态分发，超过阈值自动启用 256 线程块级并行树归约与双扫描 |
| 超大规模（$>500\text{ MiB}$）工作区超限 | 超出 112 MiB L2 门槛或 HBM 1.5× 上限 | 切片波次化 + 超大 1D 分块两趟前缀-后缀，工作区硬上限锁在 64 MiB 内 |
| 原地反向与版本计数 / 视图约束 | Autograd 校验报错或覆写原始因子 | 遵循 `torch::autograd::Function` `mark_dirty` 契约，原地且需要 `self` 参与梯度计算时保存前置副本 |
| Profiler 路由误判 CPU 回退 | `verified_torch_call` 检测到 D2H/H2D 报错 | 参数校验全程基于 Host Tensor 元数据完成，数据计算与索引检查全部留在 NPU 设备执行，零隐式 `.cpu()` |

---

## 6. 交付计划

1. **阶段 1**：提交本设计文档 PR 并完成 CLA 与 CI 双绿评审。
2. **阶段 2**：在 `ops-sparse` 实现 `aclSparseScatterReduce_prod` 前反向 Host/Tiling/Kernel（`arch35`）并打通 `libops_sparse.so` 编译与 C++ 单元自测。
3. **阶段 3**：实现 `op-plugin` / 独立可加载 Torch NPU 后端注册与 Native Adapter，跑通官方 ATK（200 固定 + 800 随机 × Native/Torch）100% 精度达标。
4. **阶段 4**：完成 203 条冻结性能对比、500 MiB+ 内存/工作区实测、样例外泛化回归与异机/Clean-Room 全新拉仓复测，整理交付报告与 `task_submission` 验收包。
