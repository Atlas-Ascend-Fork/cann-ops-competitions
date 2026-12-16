# rbf_envelope 算子设计文档

# 需求背景（required）

## 需求来源

2026 年 12 月昇腾社区任务：在昇腾 NPU 上实现纯向量化融合算子
`rbf_envelope()`，以 PyTorch 层的功能、精度、性能为验收基准。
交付目标仓为 [cann/ops-gnn](https://gitcode.com/cann/ops-gnn)。

## 背景介绍

### 径向基展开与平滑截断包络

AI4Science 分子动力学势能预测（SchNet、DimeNet/DimeNet++、PaiNN、MACE）
中，原子对距离需要编码为边特征：SchNet 使用 Bessel 基展开
（`freq_k = (k+1)·π/c`），DimeNet 使用 Gaussian 中心网格
（`μ_k ∈ [0, c]`），二者均配套余弦平滑截断，使边特征在 `d → c` 处平滑
衰减到 0、`d ≥ c` 处严格为 0。

当前 PyG 中的实现为多个独立算子的组合（广播乘、`sin`/`exp`、除法、
`clamp`、掩码乘），共 5~7 次 kernel 启动与多份 `E×K` 中间张量；本任务
将其融合为单个 Ascend C 向量化算子，一次读写完成全部计算。

### 接口定义

```python
def rbf_envelope(
    dist: Tensor,             # (E,) 边欧氏距离，非负
    centers_or_freq: Tensor,  # (K,) Bessel 频率或 Gaussian 中心
    cutoff: float,            # 截断半径 c > 0
    mode: str = "bessel",     # 'bessel' | 'gaussian'
    gamma: float = 1.0,       # Gaussian 宽度系数
) -> Tensor:                  # (E, K)，dtype/device 与 dist 一致
```

# 需求分析（required）

## 需求描述

以 CPU 参考实现为真值，在 NPU 上实现带平滑余弦截断包络的径向基特征：

- **bessel**：`out[e,k] = sqrt(2/c) · sin(freq_k·d_e) / (d_e + 1e-8) · u(d_e/c)`
- **gaussian**：`out[e,k] = exp(-gamma·(d_e - μ_k)²) · u(d_e/c)`
- 包络：`u(x) = 0.5·(cos(πx)+1)·1[x < 1]`，`x = d_e/c`；`d ≥ c` 的分量
  逐位严格为 0（不得为 eps 级小数）。

## 需求拆解

1. 支持 `float32` / `float16` / `bfloat16` 三种输入 dtype，三角函数与
   指数在 fp32 中计算、末端单次舍入；
2. 同时适配 Atlas A2/A3（arch22，dav-2201）与 Ascend 950（arch35，
   dav-3510），CANN 9.1.0+；
3. 支持空输入（`E=0` / `K=0`）、非 32B 对齐尾块、非连续张量与
   dist/centers 混合 dtype；
4. 精度：fp32 rtol 1e-4 / atol 1e-5，fp16 1e-3 / 1e-3，bf16 5e-3 / 5e-3；
5. 性能：A2/A3 上全部 8 个测试点 × 3 dtype ≥ 0.15 倍 RTX 5880 Ada 标杆
   （950 上 ≥ 0.35 倍）。

# 详细设计（required）

## 算子分析

### 数学公式

见「需求描述」；补充边界语义：

- `d = 0`：bessel 分母 `d + 1e-8` 保证输出有限（`sin(0)/1e-8 = 0`）；
- `d = c`：包络为 0（左极限），输出为 0；
- `d > c`：输出逐位为 0。

计算量：每元素一次三角/指数 + 数次乘加，无归约；访存量读
`E·D + K·4`、写 `E·K·D`，`K ≥ 16` 时输出带宽主导，属典型
elementwise-外积型算子。

### 逐位对齐要点

CPU 参考的每一步在设备上有对应的同舍入操作：`x = d/c` 用向量 `Div`
（IEEE 除法，`c/c` 精确为 1）；`cos(πx)` 与参考的 `math.pi * x` 同为
fp32 乘法；gaussian 差值方向 `μ + (-d)` 与参考的 `d - μ` 按 IEEE 互为
精确相反数，平方后逐位一致。

## 算子实现

### 总体结构

`csrc/npu/rbf_envelope/`：`op_host/`（校验、tiling、下发）+
`op_kernel/{arch22,arch35,common}`。**两架构共享一套设备内核**
（`common/rbf_envelope_kernel.h`，参照 ops-gnn `scatter_softmax` 家族
模式）：内核只使用 `DataCopyPad`、基础向量算术（`Div/Min/Mul/Muls/
Adds/Cast`）、`adv_api` 的 `Sin`/`Cos` 与基础 `Exp`，这些原语在
dav-2201 与 dav-3510 上语义一致；两个架构编译单元仅包含该头并各自加
架构守卫。

### 设备侧流水（每个 AIV block 独占一段连续行区间）

```
for 行块 r0（步长 T）:
    载入 dist[r0:r0+T) → 加宽 fp32 (d)
    d2 = Min(d, c)                      # 参数域截断，见下
    env = 0.5·(cos(π·(d2/c)) + 1)       # T 元素，Cos 用 sharedTmpBuffer
    scale = env·sqrt(2/c)/(d2+eps)      # bessel；gaussian 为 env
    V→S 同步（行标量可读）
    for 列块 k0（步长 Kc）:
        载入 cf[k0:k0+Kc) → fp32
        arg[i,:] = Muls(cf, d2_i) / Adds(cf, -d2_i)   # 逐行建参
        base = Sin(arg) / Exp(Mul(arg,arg)·(-γ))      # 整瓦片
        outF[i,:] = Muls(base[i,:], scale_i)          # 逐行施加尺度
        Cast(D, RINT) → 存储
```

### 关键设计决策

1. **恒等 Cast 是无效操作**：`Cast<float, float>` 不搬数据，fp32 输入
   的加宽必须用真实向量拷贝（`Adds(0.0f)`）；centers 在 Host 统一为
   fp32 下发（同 dtype 的 fp16/bf16 原生下发、内核内 Cast，省去每次
   调用的 host 转换）；
2. **32B 行跨度补齐**：向量指令要求 32B 对齐基址，行跨度补齐到
   8/16 元素倍数，补齐 lane 置零计算、存储时丢弃；
3. **截断零的精确实现**：`d2 = min(d, c)` 使 `x ≤ 1` 且在 `d ≥ c` 处
   恒为 1；分级 π 归约下 `cos(π) = -1` 逐位精确，env（及行尺度）在
   截断处坍缩为精确 0。Bessel 基函数是 `sin`，恒有限，`0 × 有限值`
   即逐位 0，保持无分支乘法；Gaussian 的 `gamma` 只要求有限，负 gamma
   下截断行基函数 `exp` 会上溢为 `+Inf`，`Inf × 0 = NaN`，故该分支按
   `scale == 0` 逐行改为显式 `Duplicate(0)` 置零，保证 `d ≥ c` 严格
   为零；截断同时保证 `sin`/`exp` 参数始终在 API 值域内；
4. **双路存储**：瓦片无填充且覆盖整行（`K` 为 8 的倍数）时单次连续
   DMA；否则逐行字节精确搬运（UB→GM 跨步单位是 32B 块且非对齐
   blockLen 触发 device error，无法表达任意 K 的行距）；
5. **逐行标量载体**：外积结构由每行 2 次标量读 + 2 条向量指令承载，
   比 d 广播成 `T×K` 再整块相乘少一半流量；行向量（env/scale）为
   瓦片级计算，摊销后逐行开销仅 ~2 条指令；
6. **Sin/Cos tmp 缓冲 48 KB**：实现内部按 `stackSize`（fp32 下
   `tmpFloats/3`）分轮、每轮一次向量管线排空，过小缓冲会把排空次数
   放大一个数量级（8 KB 时 8192 元素瓦片需 13 轮，48 KB 需 2 轮）；
7. **Tiling**：`tileElems = (ubAvail - tmp - 行预留) / (12 + 2·D)`
   （arg/base/outF 三块 fp32 + 双缓冲输出队列），列方向另计
   `12 + 2·D` 字节/列（fp32 cf 块 + fp32 cf 队列 + 源 dtype cf 队列，
   两条 cf 队列在 Init 中无条件分配，预算须覆盖全部列缓冲），行方向
   另计 `28 + 2·D` 字节/行；`K ≤ tileElems` 时单列块、`T = 预算/K`
   （上限 512）；`K` 超预算时列分块、`T = 1`，任意 `(E, K)` 适配单核 UB；
8. **平台查询静态缓存**：AIV 核数与 UB 容量进程级缓存，避免小形状
   上每次调用的可测 host 开销。

### Host 流程

Python 层（签名与任务书逐字一致）+ C++ 层双重校验（1-D、三种浮点、
同 NPU 设备、`cutoff > 0`、mode/gamma 合法）→ 空输入短路返回
`(E, K)` 空张量 → 非连续输入 `.contiguous()` → centers 归一为 fp32 →
行均分到 `min(E, AIV 核数)` 个 block → 当前 stream 异步下发。

## 支持硬件

| 硬件 | 架构 | 状态 |
|------|------|------|
| Atlas A2 / A3（910B 系列） | arch22（dav-2201） | 实测通过（Atlas A2, CANN 9.2.2） |
| Ascend 950PR / 950DT | arch35（dav-3510） | 编译通过（共享内核）；运行期可用 CANN 模拟器执行 arch35 用例 |

## 算子约束限制

1. 所有输入张量须在同一 NPU 设备；
2. `dist` 非负、`cutoff > 0`、`mode ∈ {bessel, gaussian}`、`gamma` 有限，
   违反时抛 `ValueError`/`TypeError`/`RuntimeError`；
3. `dist`/`centers` dtype 须为三种浮点之一（可互不相同，输出随 `dist`）；
4. bessel 模式下 `freq_k·d` 建议在 `[-65504, 65504]`（`Sin` API 值域）；
   合法输入域（`d ∈ [0, 1.1c]`、`freq ≤ Kπ/c`）天然满足；
5. 不支持 autograd。

# 可维可测分析

## 精度标准/性能标准

精度（对 CPU 参考，混合容差）：

| dtype | rtol | atol |
|-------|------|------|
| float32 | 1e-4 | 1e-5 |
| float16 | 1e-3 | 1e-3 |
| bfloat16 | 5e-3 | 5e-3 |

截断分量（`d ≥ cutoff`）逐位为零，单独断言。

实测（Atlas A2, CANN 9.2.2, PyTorch 2.7.1 + torch_npu 2.7.1.post11）：
`test/rbf_envelope` 64/64 通过；fp16/bf16 逐位一致，fp32 最大偏差
2.4e-7（≈2 ulp）。

性能（任务书 8 测试点 × 3 dtype，对 RTX 5880 Ada 标杆逐 dtype 比对，
A2/A3 阈值 0.15×）：**24/24 达标**，最低比值 0.17（200K×16 bessel
bf16），最高 2.71（1M×64 gaussian fp32）；大规模点普遍达到或超过标杆
量级（如 1M×64 gaussian fp16 为标杆 1.44 倍）。

## 兼容性分析

- 算子落在 ops-gnn 统一构建体系内（CMake GLOB 自动纳入，双架构
  kernel .so + `_pybind` 注册），不引入新依赖；
- 接口遵循任务书逐字签名；空输入/非连续/混合 dtype 行为与 CPU 参考
  一致；`E=0`/`K=0` 不下发内核；
- 测试按 `test/<op>/<arch>` 组织，`conftest.py` 按芯片型号自动分派，
  arch35 复用 arch22 用例（算子契约与架构无关）；
- 后续若 `Sin`/`Cos` adv_api 语义演进，共享内核单点维护。
