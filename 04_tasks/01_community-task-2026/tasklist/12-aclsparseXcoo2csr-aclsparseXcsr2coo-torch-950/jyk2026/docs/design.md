# aclsparseXcoo2csr / aclsparseXcsr2coo 算子设计文档（950）

# 需求背景（required）

## 需求来源

- 任务名称/批次：12 月社区任务「aclsparseXcoo2csr 与 aclsparseXcsr2coo 算子开发（950）」。
- 合入目标仓：[cann/ops-sparse](https://gitcode.com/cann/ops-sparse)（设计文档 MR 提交至 [cann/cann-ops-competitions](https://gitcode.com/cann/cann-ops-competitions) 对应任务目录；底层落 `sparse/coo2csr/`、`sparse/csr2coo/` 的 950 架构目录，测试落 `test/coo2csr/`、`test/csr2coo/`）。
- 验收流程：官方 ATK（`atk case` / `atk task`），两方向各原生 + Torch 双套件（固定 200 + 随机 800）、各 203 条冻结性能清单、内存三口径报告，全部在 950PR 正式验收。
- 版本基线：950PR + CANN `9.2.0-beta.2` + PyTorch `2.10.0` + torch_npu `2.10.0.post6`；int32 性能/内存 GPU 标杆 PyTorch 2.10.0 `cu126`，裸 C 对标 CUDA Toolkit 12.6.3 cuSPARSE。

## 背景介绍

### 算子功能定位

COO↔CSR 索引双向转换的设备侧实现与 Torch 接口适配：

| 方向 | 对标 | 交付能力 |
| --- | --- | --- |
| COO→CSR | `cusparseXcoo2csr` | 排序行索引压缩为完整行指针 `crow_indices[m+1]`（直方图 + 前缀和） |
| CSR→COO | `cusparseXcsr2coo` | 行指针展开为坐标；ATen 双轴输出 `stack([r,col])` 或 `stack([col,r])` |

Torch schema（冻结 PyTorch 2.10）：`aten::_convert_indices_from_coo_to_csr(.out)`、`aten::_convert_indices_from_csr_to_coo(.out)`；输入索引 int32/int64，输出位宽由 `out_int32` 决定（True→int32，省略/False→int64）。应用价值：GNN 邻接准备、SpMM 一阶反向 `Aᵀ @ G` 固定拓扑转置结构复用。

### 业界对标

- COO→CSR：`count[r]` 直方图 + 前缀和；重复行号完整计数、空行产生相等相邻偏移、`nnz=0` 写满 `m+1` 个零、`m=0` 输出长度 1；coalesce 语义在上游完成，压缩保持存储项数与行分布。
- CSR→COO：`crow[i]<=p<crow[i+1] ⇒ r[p]=i`；默认 `stack([r,col_indices])` 形状 `[2,nnz]`，`transpose=True` 交换两轴；保留存储项顺序与重数，空行不产生坐标。
- 环境已知事实：该环境两个 ATen 转换此前走 CPU 回退；int32 C 接口小规模正确性已直接验证；profiler 已确认 int64 加法与 int32↔int64 Cast 可在 AI Vector Core 执行——本任务消除 CPU 回退并接通 int64 设备适配。

### 工程形态

- 工程模式：ops-sparse 公共 C 接口（复用既有 `aclsparseXcoo2csr`/`aclsparseXcsr2coo`，base 0/1）+ Ascend C 内核 + Torch Extension（`PrivateUse1` 注册；默认入口经结构化注册调用 `out` 入口）。
- 代码落位（计划）：`sparse/coo2csr/arch35/`、`sparse/csr2coo/arch35/`；Torch 适配入对应扩展与公共注册位置。

### 接口规格

```cpp
aclsparseStatus_t aclsparseXcoo2csr(
    aclsparseHandle_t handle, const int* cooRowInd,
    int nnz, int m, int* csrRowPtr, aclsparseIndexBase_t idxBase);

aclsparseStatus_t aclsparseXcsr2coo(
    aclsparseHandle_t handle, const int32_t* csrRowPtr,
    int64_t nnz, int64_t m, int32_t* cooRowInd,
    aclsparseIndexBase_t idxBase);
```

| 参数 | 参数含义 | 数据类型 | 支持数据类型 | 约束 | 形状 | 非法值行为 |
| --- | --- | --- | --- | --- | --- | --- |
| self（COO→CSR） | 排序 COO 行号 | Tensor | int32/int64 | 行号 `[0,size)`；零维按单项行索引 | `[nnz]` 或 `[]` | 非整数/非法维度/顺序按冻结版本校验 |
| size | 逻辑行数 | int 属性 | int64 | 非负，容量/字节不溢出 | scalar | 负数/超域报错 |
| crow_indices（CSR→COO） | 压缩行偏移 | Tensor | int32/int64 | 首值 0、非递减、末值 nnz | `[m+1]`（批路径见下） | 损坏偏移报错 |
| col_indices | 列坐标 | Tensor | int32/int64 | 高层稀疏 Tensor 合法坐标 | `[nnz]` | 与偏移不匹配报错 |
| out_int32 | 输出位宽 | bool 属性 | bool | True→int32 | scalar | int32 不可表示时拒绝 |
| transpose | 输出轴顺序 | bool 属性 | bool | False/True | scalar | 非法属性框架报错 |
| 返回值/out | 完整行指针或双轴坐标 | Tensor | out_int32 决定 | out 遵循 resize/dtype/device/stride/别名契约 | `[size+1]` / `[2,nnz]` | 元数据或整数结果不符判失败 |

批输入（冻结版本接受）：输出形状 `[batch_rank+2, col_indices.numel()]`，`batch_rank=col_indices.dim()-1`，各 batch 坐标轴在前，末两轴为稀疏坐标轴；`transpose` 交换最后两轴。声明范围外的合法批输入沿用原有分发。

### 数学公式

```text
COO→CSR:  crow[0]=0; crow[r+1] = crow[r] + |{p : self[p]==r}|;  crow[m]=nnz
CSR→COO:  r[p] = i  where  crow[i] <= p < crow[i+1]
          默认输出 stack([r, col_indices]); transpose: stack([col_indices, r])
```

# 需求分析（required）

## 需求描述

以 Ascend C 在 950（arch35）接通 int32 底层转换内核并补齐双轴输出、int64 设备适配与框架异步集成：两方向、两种索引输入、两种输出位宽全部设备执行（无 CPU 回退）；整数输出逐项精确验收；int32 冻结清单性能逐例 `GPU/NPU Kernel 中位 >= 0.3`；固定拓扑 `Aᵀ @ G` 稳态中位耗时优于未优化路径；内存额外峰值 ≤ `max(16 MiB, 1.5 × GPU 对照)` 或 workspace ≤ L2 112 MiB。

## 需求拆解

| # | 必须回答 | 本算子结论 |
| --- | --- | --- |
| 1 | 数学定义 | 直方图+前缀和（COO→CSR）/ 区间展开（CSR→COO），纯整数转换 |
| 2 | 接口原型 | 两方向 ×（默认 / out）四个 ATen 重载 + 两个既有 C 接口复用 |
| 3 | 参数规格 | 任务书 §2.4 表；零维/批维分发、base 0/1、transpose |
| 4 | 支持数据类型 | 输入 int32/int64 独立验收；输出位宽由 out_int32 决定；int64→int32 窄化前校验可表示范围 |
| 5 | 目标芯片与 arch 映射 | 950PR/950DT（arch35），L2 标称 112 MiB |
| 6 | 精度要求 | 整数输出/shape/dtype/device/顺序/重数/out 对象身份逐项全等；SpMM 集成数值按混合容差（FP32 2^-13、BF16 2^-7） |
| 7 | 性能预期 | int32 清单 203×2 条逐例 `GPU/NPU >= 0.3`；int64 专项以同卡分步设备实现为对照 |
| 8 | 代码架构选型 + 可行性 | 复用 int32 内核 + 设备侧窄化/扩宽 Cast（AI Vector Core 已确认可执行）+ 双轴融合写入；反向复用转置结构（结构固定时） |
| 9 | 评测来源 | 官方 ATK + 独立 CPU 整数 Golden + PyTorch cu126 / cuSPARSE 12.6.3 标杆实测 |

# 详细设计（required）

## 算子分析

### 数学公式

见上文；补充位宽语义：请求 int32 输出但结果超出 int32 可表示范围 → 明确报错（禁止截断续跑）；请求 int64 输出按 schema 设备侧写回或扩宽。

### 支持数据类型

| 类别 | 范围 |
| --- | --- |
| 索引输入 | int32、int64（分别验收） |
| 索引输出 | int32（out_int32=True）、int64（默认） |
| SpMM 集成 | FP32/BF16 values（float64 CPU Golden 对照） |

### 支持形状

- 一维压缩索引主路径：`self[nnz]`、`crow_indices[m+1]`、`col_indices[nnz]`；零维合法 COO 输入按单项行索引。
- 批路径：`[batch_rank+2, nnz]` 输出，batch 坐标轴在前。
- 尺寸覆盖 0、1、幂、幂减一、非幂，常规行数至 `2^20`；空输入核对全部行指针或 `[2,0]` 元数据。

## 算子实现

### 实现方案

#### 总体架构与数据流

```text
Torch 适配层（Dispatcher, PrivateUse1）
  aten::_convert_indices_from_coo_to_csr(.out) / _from_csr_to_coo(.out)
    → 索引位宽/范围校验 → out_int32 位宽决策 → 当前设备与流
        ↓
C API / Host（Validate）
  复用 aclsparseXcoo2csr / aclsparseXcsr2coo（base 0/1）
  int64 输入先设备侧窄化到 int32（可表示范围校验）；int64 输出设备侧扩宽
        ↓
Device Kernel（Ascend C, arch35）
  COO→CSR:  排序行号直方图 → 前缀和 → crow_indices
  CSR→COO:  区间展开 r[p]=i → 双轴融合写入（r 轴 + col 轴, transpose 交换）
```

#### host 侧设计

**分核策略**：

- COO→CSR：两遍法——第一遍按输入段并行直方图（每核 UB 计数器），第二遍前缀和（核间分层归并）+ 按段散写偏移。
- CSR→COO：按行区间均分，每行段展开写 r 轴；col 轴直接按输入顺序复制（融合在同一 kernel 双写，免二次启动）。

**数据分块和内存优化策略**：

- 复用 int32 内核：int64 输入先校验 `[0, size)`/偏移可表示，再设备侧 Cast 到 int32（AI Vector Core 已确认 Cast 可执行）；int64 输出由 int32 结果设备侧扩宽写回，避免 HBM 上的中间全量拷贝。
- 融合双轴输出：CSR→COO 单 kernel 同时产 r 轴与 col 轴（transpose 仅写序不同），消除临时缓冲与重复启动。
- 非连续输入按 stride 分段读取；`out` 非连续按目标 stride 写回。

**tilingkey 规划策略**：

| tilingKey | 条件 | 行为 |
| --- | --- | --- |
| IDX_I32 / IDX_I64 | 输入位宽 | 直读 / 先窄化 |
| OUT_I32 / OUT_I64 | 输出位宽 | 直写 / 扩宽写回 |
| DUAL_AXIS | CSR→COO | 双轴融合写入（transpose 变体） |
| STRIDED | 非连续视图 | 按 stride 分段 |

**数据检测**：dtype（整数白名单）与 device → 维度与 size 非负 → 偏移损坏（首值/非递减/末值）→ 窄化可表示范围 → out 容量/别名/重叠 → 资源不足与分配失败。

#### kernel 侧设计

1. **COO→CSR**：CopyIn 行号 tile → 核内直方图（UB 计数器数组）→ 写回部分直方图 → 前缀和 kernel 归并 → `crow_indices[m+1]` 完整写出（含空行相等偏移、全零情形）。
2. **CSR→COO**：CopyIn crow tile → 每行区间 `crow[i]..crow[i+1]` 展开 `r[p]=i` → 与 col_indices 融合双写（transpose 决定轴序）→ 保留输入顺序与重数。
3. 反向结构复用：稀疏结构（设备、形状、位宽、稀疏模式）指纹匹配时复用转置准备结果；values 更新不失效、结构变化重建；缓存生命周期与失效由 Torch 封装管理。

```mermaid
flowchart TD
    A[Torch 入口: 位宽/范围校验] --> B{方向}
    B -->|coo2csr| C[核内直方图]
    C --> D[前缀和归并]
    D --> E[crow_indices 完整写出]
    B -->|csr2coo| F[区间展开 r[p]=i]
    F --> G[双轴融合写: r + col (transpose 轴序)]
    E & G --> H{int64 输出?}
    H -->|是| I[设备侧扩宽写回]
    H -->|否| J[异步返回]
    I --> J
```

#### 性能优化要点（终态）

| 优化项 | 预期效果 |
| --- | --- |
| 双轴融合写入 | CSR→COO 免二次启动与临时轴缓冲（P-002 transpose 场景 GPU 1427 µs 量级重点优化） |
| 设备侧窄化/扩宽替代 CPU 中转 | 消除 CPU 回退与 D2H/H2D 往返 |
| 直方图驻 UB + 分层前缀和 | COO→CSR 大 nnz（P-003：8.4M）逼近带宽受限 |
| 转置结构复用 | 固定拓扑 SpMM 反向免重复准备（任务书诊断：复用后 FP32 928.26→512.86 µs、BF16 739.08→341.01 µs，60 次采样中位） |

未实测数字（上表为设计目标，未在本机实测；诊断数值来自任务书记录的 NPU 未优化/预构造对照）；优化前后同口径实测在开发阶段补齐。

## 支持硬件

| 支持的芯片版本 | 涉及 |
| --- | :---: |
| Ascend 950PR / 950DT（arch35/DAV_3510） | √ |
| Atlas A2/A3 | 本任务不交付 |

## 算子约束限制

1. 整数转换输出、位宽、轴顺序与元数据逐项精确验收；输入与保护区二进制不变。
2. CSR→COO 单轴 C 接口与双轴 ATen 输出分别核对；C 接口 buffer 容量由调用方保证。
3. int64→int32 窄化前必须校验可表示范围，越界明确拒绝（如 `2^32` 边界用例）。
4. 固定拓扑复用须核对设备/形状/位宽/稀疏结构；values 更新不失效、结构变化重建。
5. 正式验收覆盖非默认流、跨流事件、并发与重复调用；同步原型仅用于功能定位。
6. workspace 走 L2 路线时不超过设备查询的 L2 容量（标称 112 MiB）。

# 可维可测分析

## 精度标准/性能标准

### 精度验收标准

- 两方向原生 + Torch 四套件（各固定 200 + 随机 800，ATK 生成运行）：全部整数输出、shape、dtype、device、顺序、重数与 out 对象身份逐项完全一致；空输入核对完整元数据。
- ACC 覆盖：COO→CSR 图集成（512 行 2560 项）、连续空行与非连续视图、int32 边界与零维单项；CSR→COO int64 邻接 SpMM 前向及 `Aᵀ @ G` 反向（`m=n=512,nnz=2556`）、首/中/尾空行两种 transpose、接近 `INT32_MAX` 合法列坐标与批回归。
- SpMM 数值（FP32/BF16，float64 CPU Golden）：FP32 `atol=rtol=2^-13`、BF16 `atol=rtol=2^-7`，匹配率 ≥0.99，最大误差 ≤ `max(1e-2/1e-1, 32*ULP(g_low))`；显式零与 values 位模式原样传递，NaN/Inf/±0 专项统计。

依据：[混合容差标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)。

### 性能验收标准

- 两方向各 203 条 int32 冻结清单（`out_int32=True` 冻结）；逐例 `GPU_kernel_median / NPU_kernel_median >= 0.3`，≥30 次采样、≥10 预热；Event 与 host 端到端单列参考。
- 代表用例：COO→CSR P-001~P-003（GPU 1.41/3.74/69.55 µs）；CSR→COO P-001~P-003（GPU 2.66/1427.29/93.12 µs）。
- 优化证据：同 950PR 对比「已有内核 + 完整双轴回写」与交付优化路径（同接口同契约），报告转换耗时、Kernel 数、峰值内存与完整 COO→CSR→SpMM 准备链路；固定拓扑反向记录首次准备、稳态 60 次中位、结构/values 更新、多 stream 与释放后重建，交付路径稳态优于未优化路径。
- int64 合法范围以同卡分步设备实现为对照，记录端到端 Kernel 中位、Event、Kernel 数与位宽转换开销。

### 内存验收标准

- 额外峰值 ≤ `max(16 MiB, 1.5 × GPU 对照额外峰值)`；int32 用例物理存储 >500 MiB 时满足峰值 ≤ GPU×1.5 或 workspace ≤ 112 MiB（L2）路线之一（COO→CSR 最小 I/O `4*nnz+4*(m+1)` 字节；CSR→COO `4*(m+1)+4*nnz+8*nnz` 字节）。
- 转置结构缓存常驻字节与生命周期单列；int64 专项按实际位宽核算并单列窄化/扩宽缓冲；≥100 轮创建-准备-执行-失效-释放回收验证。

## 兼容性分析

1. 复用既有 C 接口与 base 0/1 行为，公共 ABI 扩展保持已有调用者兼容；声明、导出、文档、wheel 与原生库同源版本。
2. 声明范围外的合法批输入沿用原有分发并回归原有语义；已有同名后端注册统一归属并记录适配的 PyTorch 版本。
3. 兼容回归绑定 950PR + CANN 9.2.0-beta.2 + PyTorch/torch_npu 2.10.0 组合；交付实现绑定新提交重新验收（环境原有 CPU 回退作为消除目标基线）。

## 测试与验收方案

| 项 | 内容 |
| --- | --- |
| 功能/精度 | 四套件 ATK 固定 200 + 随机 800；整数逐项全等；SpMM 数值混合容差 |
| 反向 | `torch.sparse.mm` + `torch.autograd.grad`（int32/int64 × FP32/BF16）；固定拓扑复用专项 |
| 性能 | 两方向各 203 条 int32 清单；优化前后同口径对比；int64 对照测量 |
| 内存 | baseline/peak/extra；workspace 公式与转置缓存单列；回收验证 |
| 集成 | `512×512` 图 + `512×32` 特征前向与反向；FP32/BF16 AMP 80 步训练回归 |
| 交付件 | `task_submission/` 自验证说明、精度/性能/内存报告与日志 + 接口文档 |
