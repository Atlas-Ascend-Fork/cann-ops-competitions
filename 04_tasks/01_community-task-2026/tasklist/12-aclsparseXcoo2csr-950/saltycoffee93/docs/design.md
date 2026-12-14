# aclsparseXcoo2csr / aclsparseXcsr2coo 算子设计文档

# 需求背景（required）

## 需求来源

12 月社区任务「aclsparseXcoo2csr / aclsparseXcsr2coo 算子开发（950）」。底层实现合入 [ops-sparse](https://gitcode.com/cann/ops-sparse) 的 `sparse/coo2csr/`、`sparse/csr2coo/` 950（arch35）目录，Torch 适配入对应扩展与公共注册位置，测试入 `test/coo2csr/`、`test/csr2coo/`；设计文档提交至 cann-ops-competitions tasklist。

## 背景介绍

### 算子功能定位

| 接口 | 对标 cuSPARSE | 作用 |
| --- | --- | --- |
| `aclsparseXcoo2csr(handle, cooRowInd, nnz, m, csrRowPtr, idxBase)` | `cusparseXcoo2csr` | 已排序零基 COO 行索引 → CSR 行指针（纯索引结构转换，值不变） |
| `aclsparseXcsr2coo(handle, csrRowPtr, nnz, m, cooRowInd, idxBase)` | `cusparseXcsr2coo` | CSR 行指针 → COO 行索引（含 transpose 双轴输出场景） |

### 业界对标

CUDA Toolkit 12.6.3 cuSPARSE 同名接口。Torch 层对标 PyTorch 2.10.0（冻结）：`aten::_convert_indices_from_coo_to_csr` / `_from_csr_to_coo`（含 `.out` 与 `out_int32` 位宽开关）；CSR→COO 默认输出 `[2,nnz]`，`transpose` 交换轴；Torch 路径固定零基，注册到 PrivateUse1。

### 工程形态

ops-sparse Host C API + Ascend C kernel，950（arch35）SIMT 路径。仓内近亲（均为已合入实现，本任务为能力扩展）：

- `sparse/coo2csr/arch35/`（`coo2csr_host.cpp` / `coo2csr_kernel.cpp` / `coo2csr_tiling_data.h`）：已有 `aclsparseXcoo2csr`（int32），五条执行路径——memset 快路径、nnz=0 填充、单 block 融合 kernel（m≤1024 且 nnz≤1024）、K1 CountRows + 三阶段并行前缀和（m>1024）、K1 + 单核前缀和。workspace `(m+aivCoreNum)*4B`，默认 handle workspace 4 MiB，超过 1M 行须 `aclsparseSetWorkspace`。
- `sparse/csr2coo/arch35/`：已有 `aclsparseXcsr2coo`，纯 UB 内计算无 GM workspace；异常行 kernel 内跳过；nnz/m 上限 INT32_MAX。
- 同族参考：`sparse/csrsort/`、`sparse/coosort/`、`sparse/csr2csc_ex2/`。

### 接口规格

```cpp
aclsparseStatus_t aclsparseXcoo2csr(aclsparseHandle_t handle,
    const int* cooRowInd, int nnz, int m, int* csrRowPtr,
    aclsparseIndexBase_t idxBase);

aclsparseStatus_t aclsparseXcsr2coo(aclsparseHandle_t handle,
    const int32_t* csrRowPtr, int64_t nnz, int64_t m, int32_t* cooRowInd,
    aclsparseIndexBase_t idxBase);
```

Torch schema（§2.3）：`_convert_indices_from_coo_to_csr(Tensor self, int size, *, bool out_int32=False)` 及 `.out`；`_convert_indices_from_csr_to_coo(Tensor crow_indices, Tensor col_indices, *, bool out_int32=False, bool transpose=False)` 及 `.out`。输出位宽由 `out_int32` 决定（True→int32，否则 int64）。

约束（§2.1/§2.4）：coo2csr 输入为已排序 COO 行索引，`crow[0]=base、crow[m]=nnz+base`；csr2coo 的 `nnz/m` 为 int64 尺寸标量（数组仍 int32），越界禁止截断；base 0/1 由 `idxBase` 统一解释。

### 数学公式

- coo2csr：`csrRowPtr[j] = #{i < j 的行首偏移}`，即对 COO 行索引做 counting；`csrRowPtr[0]=idxBase`，`csrRowPtr[m]=nnz+idxBase`。
- csr2coo：`cooRowInd[k] = j + idxBase`，其中 `j` 为满足 `csrRowPtr[j] ≤ k < csrRowPtr[j+1]` 的行号；transpose 模式同时输出列轴 `cooColInd[k] = k` 的对应展开。

# 需求分析（required）

## 需求描述

以 Ascend C 在 950（arch35）扩展两个索引转换算子：新增 int64 输入/输出位宽路径、双轴输出与 transpose、Torch 侧 `out_int32` 适配与 PrivateUse1 注册；整数输出精确一致，203 条性能用例达到 GPU Kernel 中位比 ≥0.3。

## 需求拆解

| # | 必须回答 | 本算子结论 |
| --- | --- | --- |
| 1 | 数学定义 | 纯索引结构转换（counting / 逐元素展开），无浮点运算 |
| 2 | 接口原型 | 两签名见上；Torch 四 schema（含 .out） |
| 3 | 参数规格 | 排序输入约定、int64 尺寸标量 + int32 数组、base 0/1、越界禁止截断（§2.1） |
| 4 | 支持数据类型 | 索引 int32（既有）+ int64（新增输入窄化/输出扩宽路径）；尺寸标量 int64 |
| 5 | 目标芯片 | 950PR / ascend950，arch35 |
| 6 | 精度要求 | 整数输出逐项**完全一致**（shape/dtype/device/顺序/重数/out 对象身份）；仅 SpMM 前向/反向梯度用混合容差（FP32 2^-13、BF16 2^-7，匹配率 ≥0.99）（§3.2） |
| 7 | 性能预期 | 每方向 203 条冻结用例（int32、out_int32=True），`GPU Kernel 总中位 / NPU Kernel 总中位 ≥ 0.3`，预热 ≥10、采样 ≥30（§3.3） |
| 8 | 代码架构选型 | 复用 coo2csr 五路径与 csr2coo UB 计算骨架；新增 int64 位宽、双轴同时写出、transpose、ATen 注册；已核对两目录源码确认扩展点 |
| 9 | 评测来源 | ATK 固定 200 + 随机 800（每方向原生 + Torch 各一套）；性能 `official_performance.json` 203 条 |

# 详细设计（required）

## 算子分析

### 支持数据类型

输入/输出索引 int32 与 int64（`out_int32=False` 时输出 int64）；`nnz/m` 尺寸标量 int64；SpMM 关联梯度为 FP32/BF16。

### 支持形状

| 参数 | 约束 | 退化 |
| --- | --- | --- |
| coo2csr | nnz≥0，m≥1；输入已排序 | nnz=0 → 全零填充路径；m≤1024 且 nnz≤1024 走单 block 融合 |
| csr2coo | `nnz≤INT32_MAX`、`m≤INT32_MAX`（数组 int32）；尺寸标量 int64 | 异常行 kernel 内跳过；transpose 输出 [2,nnz] |

## 算子实现

### 实现方案

#### 总体架构与数据流

- **coo2csr**：沿用五路径分派，新增 int64 路径——输入 int64 时在 UB 内窄化为 int32 计数（计数域仍按 int64 防溢出），CountRows + 三阶段并行前缀和结构不变；输出 int64 时前缀和结果扩宽写出。workspace `(m+aivCoreNum)*4B` 上调为按位宽取大者。
- **csr2coo**：纯 UB 逐元素展开（行号由 csrRowPtr 前缀和的 BinarySearch / 计数偏移得到），新增：① int64 输入行指针的窄化读取；② 双轴同时写出（行轴 + 列轴 `cooColInd[k]=k+base`）；③ transpose 模式交换两轴语义。

数据流：GM(索引数组) → UB → counting/展开 → GM(输出)；csr2coo 无 GM workspace。

#### host 侧设计

- **分核策略**：coo2csr 按 m 切满核（前缀和三阶段），计数阶段按 nnz 切；csr2coo 按 nnz 切满核。
- **数据分块与内存**：int64 元素 8 B 对齐；workspace 仅 coo2csr 使用，布局随位宽档位变化。
- **tilingkey 规划**：输入位宽 × 输出位宽 × 规模档（融合/并行前缀和）× transpose。
- **数据检测**：handle → nnz/m 负值 → 指针空 → idxBase 枚举 → int64 尺寸与 int32 数组域的容量校验（越界拒绝，不截断）→ 输出对象身份/重叠（Torch out= 场景 `assert_no_overlap`）。

#### kernel 侧设计

- 输出位宽转换在 UB 内完成（窄化前校验值域，扩宽零扩展），避免二次 kernel。
- transpose/双轴输出为每元素两次写，单 kernel 完成，不引入中间 GM 平面。
- 逐元素转换与 counting 均确定性（无原子、无归约次序问题），跨 run 逐位一致。

#### 性能优化要点（终态）

- 复用既有五路径自适应分派，小规模走融合 kernel 避免启动开销。
- 性能口径：每方向 203 条冻结用例（int32、out_int32=True），逐例 GPU/NPU Kernel 总中位比 ≥0.3（代表基线：COO→CSR P-003 2^20 行/nnz=8M GPU 69.55µs；CSR→COO P-002 m=65535/nnz=1M/transpose=True GPU 1427.29µs，为当前短板，设计上以双轴单 kernel + UB 展开直写应对）。另有 int64 专项以同卡纯设备路径为对照。本机 NPU 冒烟未通过（PREWARM: INVALID），上板数字**未在本机实测**，以官方验收环境为准。
- 内存：NPU 额外峰值 ≤ max(16 MiB, 1.5×对照)；I/O>500 MiB 二选一（≤1.5×GPU 或 workspace ≤112 MiB=L2 容量）。最小 I/O：COO→CSR `4·nnz+4·(m+1)` B；CSR→COO `4·(m+1)+4·nnz+8·nnz` B。

## 支持硬件

| 支持的芯片版本 | 涉及 |
| --- | --- |
| Atlas 950PR（ascend950，arch35） | ✅ 本任务目标 |
| Atlas A2/A3（arch22） | ❌ 不涉及 |

## 算子约束限制

- coo2csr 不校验输入排序性（按 cuSPARSE 惯例由调用方保证）；不排序、不去重。
- csr2coo 的 nnz/m 超出 int32 数组域时明确报错，不截断。
- Torch 路径固定零基；`out_int32` 决定输出位宽，输入位宽不受其影响。

# 可维可测分析（required）

## 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度标准 | 整数输出逐项完全一致（shape/dtype/device/顺序/重数/out 对象身份）；SpMM 梯度混合容差 FP32 2^-13 / BF16 2^-7、匹配率 ≥0.99、max err ≤ max(1e-2, 32·ULP) | 任务书 §3.2 |
| 性能标准 | 每方向 203 条冻结用例，GPU/NPU Kernel 总中位比 ≥0.3；预热 ≥10、采样 ≥30 | 任务书 §3.3 |
| 内存标准 | 额外峰值 ≤ max(16 MiB, 1.5×对照)；>500 MiB 二选一路线 | 任务书 §3.4 |

## 测试概览

- 精度：每方向 ATK 固定 200 + 随机 800（原生 + Torch 各一套）；覆盖 nnz=0、m=1、单 block 边界（1024）、>1M 行 workspace 扩展、int64 大规模、base 0/1、transpose、out_int32 两档、out= 对象身份与重叠拒绝、异常行跳过。
- 性能：203 条固定清单 + int64 专项 + SpMM 反向固定拓扑稳态 60 次中位数。
- 复现入口：交付件 `task_submission/1 自验证步骤说明.md`。

## 兼容性分析

`aclsparseXcoo2csr`/`aclsparseXcsr2coo` 为既有接口的能力扩展（新增位宽/双轴/transpose 路径），签名不变、既有 int32 单轴行为不变；Torch 侧新增 PrivateUse1 注册，不影响其他后端。无公共头修改，无跨 arch/产品线波及。
