# aclsparseXcoo2csr 与 aclsparseXcsr2coo 算子设计文档

# 需求背景（required）

## 需求来源
- 任务：12月社区任务-aclsparseXcoo2csr 与 aclsparseXcsr2coo 算子开发（950）（任务书 `aclsparse_coo_csr_torch_950_task_doc.md`）。
- 合入目标仓与目录：[ops-sparse](https://gitcode.com/cann/ops-sparse)，`sparse/coo2csr/`、`sparse/csr2coo/` 的 950 架构目录（实现）+ Torch 适配扩展与公共注册 + `test/coo2csr/`、`test/csr2coo/`（测试）。
- 验收流程：ATK 原生与 Torch 各两套精度（每方向固定 200 + 随机 800，整数精确比较 + SpMM 集成混合容差）+ 每方向 203 例性能（int32 冻结清单，双基线：PyTorch 2.10.0 cu126 ATen 与 cuSPARSE 12.6.3 裸 C）+ 内存判据；950PR 正式验收（任务书 §3.1，兼容回归 CANN 9.2.0-beta.2 / PyTorch 2.10.0 / torch_npu 2.10.0.post6）。

## 背景介绍

### 算子功能定位
- 一句话：COO 行索引压缩为 CSR 行指针（COO→CSR）与 CSR 行指针展开为 COO 坐标（CSR→COO）的设备侧整数转换，分别对标 `cusparseXcoo2csr` / `cusparseXcsr2coo`；并适配 Torch 接口（`aten::_convert_indices_from_coo_to_csr` / `..._from_csr_to_coo` 的默认与 `out` 重载，`int32`/`int64` 索引输入，`out_int32` 决定输出位宽），为图邻接准备与 SpMM 一阶反向接通 NPU 路径。
- 核心语义（任务书 §2.1）：

  ```
  COO→CSR：输入 self[nnz] 为零基按行非递减行号，size=m
      count[r] = #{p: self[p]==r}
      crow_indices[0]=0; crow_indices[r+1]=crow_indices[r]+count[r]; crow_indices[m]=nnz
  CSR→COO：crow_indices[i]<=p<crow_indices[i+1] ⇒ r[p]=i
      默认输出 stack([r, col_indices]) 形状 [2,nnz]；transpose=True 输出 stack([col_indices, r])
  ```

- 空行产生相等相邻偏移；`nnz=0` 写满 `m+1` 个零（或 `[2,0]` 元数据）；保留存储项顺序与重数；重复行号完整计数（coalesce 由上游完成，本转换保持存储项数与行分布）。

### 业界对标
- cuSPARSE（CUDA Toolkit 12.6.3）`cusparseXcoo2csr` / `cusparseXcsr2coo`（int32 索引数组、base 0/1）；PyTorch 2.10.0 `cu126` ATen 索引转换（Torch 基线，int32 输入显式 `out_int32=True`）。
- 语义差异点：Torch 路径固定零基；输出位宽由 `out_int32` 决定（True→int32，省略/False→int64）；CSR→COO 的 C 接口只展开压缩轴（`int64_t nnz/m` 尺寸标量），ATen 适配补齐另一坐标轴成双轴 `[2,nnz]` 输出。

### 工程形态
- 工程模式：ops-sparse 公共 C 接口 + Ascend C 内核 + Torch Extension（NPU 实现注册到 `PrivateUse1`，结构化注册使默认入口调用 `out` 入口）。
- 代码落位：`sparse/coo2csr/`、`sparse/csr2coo/`（host/kernel/tiling 套件）+ Torch 适配扩展与公共注册。
- 仓内近亲（已合入、直接复用）：`aclsparseXcoo2csr` / `aclsparseXcsr2coo` 的 **int32 单轴 C 接口内核**（行为与 base 0/1 保持不变，接通当前 stream）；计数直方图 + 前缀和为 CSR 构造通用原语。

### 接口规格
- 公共 C 接口（复用现有声明，保持实现与导出符号一致）：

```cpp
aclsparseStatus_t aclsparseXcoo2csr(
    aclsparseHandle_t handle, const int* cooRowInd,
    int nnz, int m, int* csrRowPtr, aclsparseIndexBase_t idxBase);

aclsparseStatus_t aclsparseXcsr2coo(
    aclsparseHandle_t handle, const int32_t* csrRowPtr,
    int64_t nnz, int64_t m, int32_t* cooRowInd, aclsparseIndexBase_t idxBase);
```

- Torch schema（与固定 PyTorch 版本一致）：

```text
aten::_convert_indices_from_coo_to_csr(Tensor self, int size, *, bool out_int32=False) -> Tensor
aten::_convert_indices_from_coo_to_csr.out(Tensor self, int size, *, bool out_int32=False, Tensor(a!) out) -> Tensor(a!)
aten::_convert_indices_from_csr_to_coo(Tensor crow_indices, Tensor col_indices, *, bool out_int32=False, bool transpose=False) -> Tensor
aten::_convert_indices_from_csr_to_coo.out(Tensor crow_indices, Tensor col_indices, *, bool out_int32=False, bool transpose=False, Tensor(a!) out) -> Tensor(a!)
```

- 参数规格固定表（官方栏目，任务书 §2.4）：

| 参数 | 参数含义 | 数据类型 | 支持数据类型 | 约束 | 形状 |
|---|---|---|---|---|---|
| COO→CSR self | 排序后 COO 行号 | Tensor | int32/int64 | 行号 `[0,size)`、按行非递减；零维合法按单项处理 | `[nnz]` 或 `[]` |
| size | 逻辑行数 | int（int64 属性） | — | 非负；容量与字节运算不溢出 | 标量 |
| crow_indices | 压缩行偏移 | Tensor | int32/int64 | 首值 0、非递减、末值 nnz；损坏偏移报错 | `[m+1]` |
| col_indices | 原列坐标 | Tensor | int32/int64 | 高层稀疏 Tensor 契约保证合法性 | `[nnz]` |
| out_int32 | 输出位宽 | bool | — | True→int32（不可表示时明确拒绝）；False/省略→int64 | 标量 |
| transpose | CSR→COO 轴顺序 | bool | False/True | 交换最后两个稀疏坐标轴 | 标量 |
| 返回值 | 行指针 / 双轴坐标 | Tensor | 由 out_int32 决定 | 逐元素精确；out 对象身份一致 | `[size+1]` / `[2,nnz]` |
| out | 可写输出 | Tensor | 与 out_int32 一致 | resize/dtype/device/stride/别名契约 | 同返回值 |

- 批输入：声明范围外的合法批输入（`[batch_rank+2, col_indices.numel()]`）沿用原有分发并回归原有语义。

### 数学公式
- 纯整数转换：直方图计数 + 前缀和（COO→CSR）、区间展开（CSR→COO）；SpMM 集成的数值 Golden 为 float64 `A.T @ grad_output` 混合容差。

# 需求分析（required）

## 需求描述
- 接通已有 int32 单轴内核，补齐 int64 输入适配（校验后设备侧窄化/扩宽）、CSR→COO 双轴输出（含 transpose）与框架异步集成，减少临时缓冲与重复启动；整数输出逐项精确验收，SpMM 集成 FP32 `2^-13` / BF16 `2^-7` 混合容差；每方向 203 例 int32 性能倍率 ≥0.3，NPU 额外内存峰值 ≤ max(16 MiB, 1.5×GPU)。

## 需求拆解（必须回答表）

| # | 必须回答 | 本算子结论 |
|---|---|---|
| 1 | 数学定义与可白嫖的代数量 | 计数直方图 + 前缀和（COO→CSR）与区间展开（CSR→COO）均为整数原语；int32 内核整体复用，新增双轴写回与位宽转换 |
| 2 | 接口原型 | 两个 C 接口复用 + 四个 ATen 注册（默认/out × 两方向）；NPU 注册到 PrivateUse1 |
| 3 | 参数规格 | 非整数/非法维度/损坏偏移/越界按冻结契约校验；int32 不可表示明确拒绝（禁止截断续跑）；out 别名/重叠契约 |
| 4 | 支持数据类型 | 索引 int32/int64（输入），输出位宽由 out_int32 决定；SpMM 集成 values FP32/BF16 |
| 5 | 目标芯片与 arch 映射 | Ascend 950PR/950DT → arch35（AIV 向量核；int64 加法与 int32↔int64 Cast 已确认可在 AI Vector Core 执行） |
| 6 | 精度要求 | 整数结构输出逐元素精确（shape/dtype/顺序/重数/out 身份）；SpMM 前向与 `Aᵀ@G` 反向 FP32 2^-13 / BF16 2^-7 混合容差（匹配率 ≥0.99）（§3.2） |
| 7 | 性能预期 | 每方向 203 例完整 ATen 转换 kernel 中位倍率 ≥0.3（int32 冻结清单；双基线）；固定拓扑 `Aᵀ@G` 稳态中位耗时须优于同环境未优化路径（§3.3） |
| 8 | 代码架构选型 + 可行性 | 复用 int32 内核 + 设备侧窄化/扩宽 + 双轴融合写回（减少临时与多次启动）；固定拓扑转置结构复用给 SpMM 反向；已排除：host 侧转换（结构校验在设备侧完成、禁止 CPU 回退）、截断后继续（int32 越界必须报错） |
| 9 | 评测来源 | ATK（原生 + Torch 各两套）、msprof op_summary（每方向 203 例）、分配追踪（内存）+ profiler 设备路由证明 |

# 详细设计（required）

## 算子分析

### 数学公式
- COO→CSR：整数直方图 count[r] + 排他前缀和得 crow_indices（m+1 项）。
- CSR→COO：对每个 p∈[0,nnz) 用 crow 区间二分/扫描得 r[p]，双轴输出 stack([r, col_indices])（transpose 交换）。

### 支持数据类型
- 索引 int32/int64 输入；输出位宽独立验收；int64→int32 窄化前在设备侧校验可表示范围，超范围明确报错；int32→int64 扩宽设备侧写回。

### 支持形状
- COO→CSR：`[nnz]` 一维主路径 + 零维单项；`m=0` 仅空输入（输出长度 1）、`nnz=0` 写 m+1 个零。
- CSR→COO：`[m+1]`/`[nnz]` 主路径 + 合法批输入（沿用原分发）；空行不产生坐标；`nnz=0` 仍核对 `[2,0]` 元数据。
- 非连续输入输出视图直接支持；合法 out 预分配与 resize 契约。

## 算子实现

### 实现方案

#### 总体架构与数据流
- COO→CSR：int64 输入先设备侧范围校验 + 窄化为 int32 → 复用 int32 计数/前缀和内核 → 按 out_int32 写回（int64 输出设备侧扩宽）。融合路径把窄化、计数、前缀和、写回合并减少启动次数与临时分配。
- CSR→COO：复用 int32 展开内核生成 r[p] → 双轴融合写回（r 与 col_indices 同步写入 [2,nnz]，transpose 仅交换写回顺序/目标行）→ 位宽转换按需。
- 数据流：GM(索引) → UB（直方图/区间窗口）→ 前缀和（单核串行段 + 多核分块两级）→ GM(输出)。
- SpMM 反向集成：固定拓扑复用转置准备结构（缓存键 = 设备/形状/位宽/稀疏结构），仅 values 更新不重建；结构变化时失效重建。

#### host 侧设计
- **分核策略**：直方图按 nnz 满核分块 + 原子/分桶合并；前缀和按 m 分块两级扫描（块内前缀 + 块间偏移）；展开按 nnz 满核。
- **数据分块和内存优化策略**：窄化/扩宽缓冲与输出写回融合，消除中间 int64→int32 临时；转置结构缓存常驻字节单列并纳入完整调用峰值。
- **tilingkey 规划策略**：输入位宽 × 输出位宽 × transpose（CSR→COO）× 是否非连续编入 tiling key。
- **数据检测**：尺寸/容量/字节运算溢出校验先于内核；损坏偏移（首值非 0/非递减/末值≠nnz）、坐标越界、非法 dtype/device、out 别名重叠按契约报错；int32 不可表示明确拒绝；错误状态回读契约按实际说明。

#### kernel 侧设计
- 计数内核（分块直方图 + 合并）→ 前缀和内核（两级扫描）→ 写回/展开内核（双轴融合）；均异步提交当前流。
- Workspace 布局表：

| 段 | 规模 | 用途 |
|---|---|---|
| cnt | m×int32 | 行计数直方图（COO→CSR） |
| narrow | nnz×int32 | int64→int32 窄化暂存（按需） |

- 流程（COO→CSR）：
  ```
  校验（尺寸/容量/范围，设备侧）
  计数：分块直方图 → cnt[m]
  前缀和：两级扫描 → crow_indices[m+1]
  写回：按 out_int32 输出（int64 扩宽融合）
  ```

#### 性能优化要点（终态）
- 优化重点 = 减少临时缓冲、多次启动与重复准备：窄化+计数+前缀和+写回融合、双轴单次写回、固定拓扑转置缓存（实测参考：复用预构造转置 CSR 后 FP32 同步中位 928.26→512.86µs、BF16 739.08→341.01µs——诊断数值，正式以新提交重采）。
- 实测数字由开发会话 S5 按 `results/perf_*.json` 回填（含首次准备/稳态 60 次中位、完整 COO→CSR→SpMM 链路），未实测前不预填。

## 支持硬件

| 支持的芯片版本 | 涉及 |
|---|---|
| Atlas A2 系列（ascend910b） | ✗（本任务不涉及） |
| Ascend 950PR / 950DT（arch35） | ✓（950PR 正式验收，任务书 §3.1） |

## 算子约束限制
- Torch 路径固定零基；声明范围外批输入沿用原分发；CSR→COO C 接口无逻辑列数（列界由高层契约保证）。
- int32 范围校验先于执行，禁止截断后继续；重复调用结果逐元素一致（确定性）。
- 转置结构缓存：复用前核对设备/形状/位宽/稀疏结构；结构变化重建、values 更新不重建；多 stream 并发与释放后重建逐项验证。

# 可维可测分析（required）

## 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
|---|---|---|
| 精度标准 | 两方向全部整数输出逐元素精确（shape/dtype/device/顺序/重数/out 对象身份）；空输入核对完整元数据；输入与保护区不变；SpMM 集成 FP32 2^-13 / BF16 2^-7 混合容差（匹配率 ≥0.99，max_err≤max(1e-2/1e-1, 32ULP)） | 任务书 §3.2；opbase mixed_tolerance_standard |
| 精度流程 | 每方向原生 + Torch 各固定 200 + 随机 800（ATK，seed/SHA256 审计）；CPU Golden 直方图前缀和 / 区间展开独立构造 | 任务书 §3.2/§3.5 |
| 性能标准 | 每方向 203 例完整 ATen 转换 kernel 中位倍率 ≥0.3（int32 冻结清单；Torch 基线 PyTorch cu126、裸 C 基线 cusparseX*）；固定拓扑 `Aᵀ@G` 稳态优于未优化路径 | 任务书 §3.3 |
| 内存标准 | NPU 额外峰值 ≤max(16 MiB, 1.5×对照)；>500 MiB 时 1.5×GPU 或 int32 工作区 ≤112 MiB 且 ≤L2 路线；窄化/扩宽/校验缓冲与转置缓存常驻字节单列 | 任务书 §3.4 |

## 测试概览
- 用例：每方向原生 + Torch 各 ATK 200+800；ACC 覆盖图规模 int64 主路径、连续空行/非连续视图、零维与 int32 容量边界、双轴/transpose、接近 INT32_MAX 合法坐标、批回归；SpMM 集成（torch.sparse.mm + autograd 稠密梯度 `Aᵀ@G`）FP32/BF16 × int32/int64。
- 专项：Dispatcher + profiler 证明 default/out 入口可达且声明范围内无 CPU 回退；int64 为 2^32 时 int32 路径拒绝；首次准备/稳态/缓存容量分列；模型 FP32/BF16 AMP 80 步训练回归。
- 复现入口：task_submission/1 自验证步骤说明（ATK/profiler/内存逐条命令）。

## 兼容性分析
- 公共 ABI 扩展按实现需要设计，已有调用者行为兼容（int32 单轴 C 接口签名与语义不变）；wheel 与原生库绑定同一源码版本。
- 已有同名后端注册统一归属并记录适配的 PyTorch 版本；环境原观察到两 ATen 转换 CPU 回退，交付后绑定新提交重新验收设备路由。
- 异步提交当前流、跨流事件、临时缓冲生命周期、重复调用与异常释放走公共适配，逐项有测试证据。
