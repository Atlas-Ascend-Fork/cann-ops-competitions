# 需求背景（required）

## 需求来源

社区任务为 CANN 训练营创智学院 `aclsparseCcsrgeam2` 算子开发（950）。[任务书与任务入口](https://www.hiascend.com/activities/task-center/details/71d97095db5a4d0faacbd8057a259eb9)

## 背景介绍

在昇腾 Ascend 950 系列平台的 `ops-sparse` 算子库中补齐 `complex64` 类型 CSR 稀疏矩阵加权求和功能。接口遵循稀疏计算“工作区查询 → 输出结构统计（NNZ）→ 数值计算（Compute）”三阶段流程，支持结构复用与完整输入校验，并提供 NPU 与 GPU 同口径的自定义 Torch 测试封装以完成精度、性能与内存验收。

# 需求分析（required）

## 需求描述

新增并完善公共复数类型 `aclsparseComplex64` 及三个公共 C 接口：

- `aclsparseCcsrgeam2_bufferSizeExt`：查询完整临时工作区字节数（Host 侧 `size_t` 输出）。
- `aclsparseXcsrgeam2Nnz`：复用已有公共结构统计入口，在 handle 绑定 stream 上计算有序并集行指针 `csrRowPtrC` 及无基数总非零元数 `nnzC`，并保持已有 FP32 接口功能兼容。
- `aclsparseCcsrgeam2`：依据 `csrRowPtrC` 计算同形非转置稀疏矩阵线性组合 `C = alpha * A + beta * B`，写出严格升序的 `csrColIndC` 与复数值 `csrValC`。

## 需求拆解

1. **ABI 与接口语义**：在公共头文件中唯一定义 8 字节布局的 `aclsparseComplex64 { float real; float imag; }`（成员偏移 0/4）；支持 A/B/C 三个 descriptor 独立的 base 0/1 全部 8 种组合；支持 handle 的 Host 与 Device 两种标量指针模式；严格绑定 handle stream，禁止静默 CPU 回退与默认 stream 依赖。
2. **结构与数值语义**：`structure(C) = structure(A) ∪ structure(B)`，每行列索引严格递增无重复；显式零、零标量（`alpha = 0`、`beta = 0` 或均为 0）及数值相消结果均保留输出坐标；固定结构后更新 `alpha`/`beta` 或 `valA`/`valB` 时支持复用 `csrRowPtrC`；正确处理空维度、双空与单空操作数。
3. **参数与 CSR 合法性校验**：对非法 handle/descriptor、负尺寸、I32 溢出、空必需指针、指针模式/设备不匹配、非法别名、工作区不足及非法 CSR（行指针首末项不符、非单调、列号越界/乱序/重复、计算阶段 `rowC` 与并集结构不符）返回明确状态码，并在数值阶段保证非法输入不破坏输出缓冲。
4. **多形态稀疏场景与低内存开销**：覆盖不同规模与稀疏分布的通用 CSR 矩阵输入，满足任务书性能门槛与工作区内存约束。
5. **官方 ATK 自验与双端封装**：提供不依赖稠密化的自定义 Torch 封装，按任务书要求完成官方 ATK 26.9.24 精度、性能、内存及专项错误处理自验。

# 详细设计（required）

## 算子分析

### 数学公式

对于同形状 `(m, n)` 的通用非转置 CSR 矩阵 $A, B$ 与复标量 $\alpha = a_r + i a_i$、$\beta = b_r + i b_i$：

$$
C = \alpha A + \beta B, \qquad \mathrm{structure}(C) = \mathrm{structure}(A) \cup \mathrm{structure}(B)
$$

对第 $r$ 行（$0 \le r < m$），设扣除各自索引基数 `baseA`/`baseB` 后的有序唯一列集合为 $S_A(r)$、$S_B(r)$，则输出列集合为有序并集 $S_C(r) = S_A(r) \cup S_B(r)$，写回列索引加上 `baseC`：

$$
\mathrm{rowPtrC}[0] = \mathrm{baseC}, \qquad \mathrm{rowPtrC}[r+1] = \mathrm{rowPtrC}[r] + |S_C(r)|, \qquad \mathrm{nnzC} = \mathrm{rowPtrC}[m] - \mathrm{baseC}
$$

复数乘法按标准 4 次 FP32 乘积展开：

$$
(x + iy)(u + iw) = (x u - y w) + i(x w + y u)
$$

$$
C_{r,j} = \begin{cases}
\alpha A_{r,j} + \beta B_{r,j}, & j \in S_A(r) \cap S_B(r) \\
\alpha A_{r,j}, & j \in S_A(r) \setminus S_B(r) \\
\beta B_{r,j}, & j \in S_B(r) \setminus S_A(r)
\end{cases}
$$

物理缺失侧不参与乘法运算；存在侧即使系数为 0 仍按 IEEE-754 执行复乘以保留 NaN/Inf 传播行为。

### 支持数据类型

| 参数 | 类型 / 约束 |
| --- | --- |
| `csrValA`、`csrValB`、`csrValC` | `aclsparseComplex64`（2×FP32，交错存储 `{real, imag}`，共 8 字节），设备端连续内存 |
| `alpha`、`beta` | `aclsparseComplex64` 指针；Host 模式指向主机内存，Device 模式指向设备内存 |
| `csrRowPtrA`、`csrRowPtrB`、`csrRowPtrC` | `int32_t`，长度 `m + 1`，首项为各自 `base`，末项为 `nnz + base`，单调不减，设备端连续内存 |
| `csrColIndA`、`csrColIndB`、`csrColIndC` | `int32_t`，每行严格升序、无重复、值域 `[base, n - 1 + base]`，设备端连续内存 |
| `descrA`、`descrB`、`descrC` | `ACL_SPARSE_MATRIX_TYPE_GENERAL`，各自支持 `ACL_SPARSE_INDEX_BASE_ZERO` 或 `ACL_SPARSE_INDEX_BASE_ONE`（8 种组合） |
| `nnzTotalDevHostPtr` | `int32_t` 指针；Host/Device 位置与 handle pointer mode 一致 |
| `pBufferSizeInBytes` / `pBuffer` | Host 侧 `size_t*` 查询结果 / 设备端连续工作区字节缓冲 |

### 支持形状

- 矩阵维度：`m >= 0, n >= 0`，支持空维度（`m == 0` 或 `n == 0`）、双空与单空操作数及任意空行/长尾行分布。
- 索引与计数上限：满足 `max(nnzA, nnzB) <= int64(m) * n`，且 `nnzA + baseA`、`nnzB + baseB`、`nnzC + baseC` 与 `n - 1 + base` 均在 `INT32_MAX` 可表示范围内；最大验收边界覆盖 `m, n <= 1,048,576`、`nnzA, nnzB <= 33,554,432`、`nnzC <= 67,108,864`、最长单行 `1,048,576`。

## 算子实现

### 实现方案

#### 3.2.1 host侧设计

Host 侧实现归入 `sparse/csrgeam2/arch35/`，公共类型与声明定义在 `include/cann_ops_sparse.h`。

1. **接口与存储校验**：统一校验 handle、stream、descriptor（仅允许 GENERAL 及 base 0/1）、维度与 `nnz` 非负及 I32 上界、必需指针非空与对齐、Host/Device 指针空间属性及输入输出缓冲区非法别名。
2. **工作区查询**：`aclsparseCcsrgeam2_bufferSizeExt` 按输入行数返回线性规模的临时工作区字节数，用于 NNZ 阶段中间结果、无基数 `nnzC` 回写以及校验状态汇总，满足任务书显式工作区与设备内存约束。
3. **标量与异步流管理**：Host 模式下由 Host 读取 `alpha`/`beta` 并随 tiling 参数下发；Device 模式下传递设备标量指针由核函数读取。全部计算与拷贝均严格提交至 `handle->stream`。

##### 分核策略

Host 动态获取当前设备可用 AI Core 核数，按矩阵行数划分各核负责的行区间并生成 tiling 参数下发执行。

##### 数据分块和内存优化策略

- 按设备片上存储容量约束组织局部数据读写，复用已查询的显式工作区，不引入额外的隐式大缓冲分配。
- 在确认输入合法前不向输出缓冲提交写入，确保非法 CSR 场景下输出数据不被污染。

##### 分派策略

- **NNZ 阶段（`aclsparseXcsrgeam2Nnz`）**：空维度或双空输入直接写出 `rowC[0..m] = baseC` 与 `nnzC = 0`；非空输入执行行级并集计数与前缀和生成完整 `rowC` 与 `nnzC`，检测到非法 CSR 时返回错误码。
- **Compute 阶段（`aclsparseCcsrgeam2`）**：在完成输入与 `rowC` 合法性校验后，按三阶段契约执行复数稀疏加权求和并写出严格升序的 `colC` 与 `valC`。

#### 3.2.2 kernel侧设计

Kernel 基于 Ascend C（`arch35`）实现，按接口阶段完成结构统计与数值计算：

1. **结构统计与前缀和（NNZ 阶段）**：
   - 校验输入行指针与列索引合法性，统计每行 `A ∪ B` 的去重有序并集长度；
   - 执行前缀和写出全局 `csrRowPtrC` 与无基数 `nnzC`，发现非法输入时向 Host 返回校验失败状态。
2. **数值计算（Compute 阶段）**：
   - 依据 `csrRowPtrC` 对每行输入列索引与复数值执行有序归并，按公式计算 `C = alpha * A + beta * B` 并写回 `csrColIndC` 与 `csrValC`；
   - 写回前校验输入 CSR 合法性及 `csrRowPtrC` 与并集长度的一致性，异常时中止写入并返回状态码。

## 支持硬件

| 支持的芯片版本 | 实测环境 |
| --- | --- |
| Ascend 950PR（`arch35` / `dav-3510`） | CANN 9.2.2，PyTorch 2.10.0 + torch_npu，ATK 26.9.24 |

## 算子约束限制

- 仅支持同形状 `(m, n)`、非转置通用 CSR 矩阵（`ACL_SPARSE_MATRIX_TYPE_GENERAL`），不支持转置、共轭转置、对称/三角矩阵类型、广播及自动微分。
- `aclsparseCcsrgeam2` 仅处理 `aclsparseComplex64` 数值与 `int32_t` 行指针/列索引；输出及工作区缓冲区不得与输入数组非法别名。
- 输入 CSR 须满足行指针单调不减、首末项匹配 `base`/`nnz + base`、每行列索引严格升序且位于 `[base, n - 1 + base]`；非法输入返回 `ACL_SPARSE_STATUS_INVALID_VALUE` 且不污染输出。
- `aclsparseXcsrgeam2Nnz` 要求提供有效的 `nnzTotalDevHostPtr`，且指针位置与 handle pointer mode 一致。

# 可维可测分析

## 精度标准/性能标准

- **精度标准**：使用官方 ATK 26.9.24 执行固定 200 例与随机 800 例（含代表性案例及特殊值），并配套 90,240 条声明矩阵覆盖审计。以提升至 `complex128` 的独立 CPU 稀疏实现作为参考，四输出 `(nnzC, rowC, colC, valC)` 联合验收：
  - 结构输出 `nnzC`、`rowC`、`colC` 逐元素完全一致，显式零与零系数坐标完整保留；
  - `valC` 的实、虚分量分别按混合容差 `atol = rtol = 2^-13` 验收：有限元素命中率 `>= 99%`，最大有限绝对误差 `<= max(1e-2, 32 * ULP(g_low))`；
  - 特殊值用例（NaN / +Inf / -Inf 及混合）单列核验 NaN/Inf 掩码、Inf 符号及有限分量逐点容差；
  - 专项单测覆盖非法 handle/descriptor、负尺寸、I32 溢出、非法 CSR 与原地篡改写保护、指针模式/设备错误、别名、工作区不足、stream 隔离、同结构更新 values 复用及输入只读性，同时回归既有 FP32 `aclsparseScsrgeam2` 用例。
- **性能标准**：采用冻结 203 例性能套件，在空闲 Ascend 950PR 真机经官方 ATK `--trace-run` 配合 `msprof` 采集（预热 10 次、采样 50 次），逐例归因全部设备 Kernel 耗时取中位数，并独立采集 Event 参考。要求全部 203 例的 `nnz` 与 `compute` 两个阶段均分别满足 `GPU Kernel / NPU Kernel >= 0.30`。
- **内存标准**：按任务书双分支门槛之一验收并提交原生分配追踪与设备 L2 容量证据：官方大规模用例（物理 I/O `> 500,000,000` B）下 NPU 峰值 `<= 1.5x` GPU 峰值，或证明方案固有总工作区覆盖全部 13 种结构及最大验收边界且不超过实测 950 设备 L2 容量。

> 说明：本设计文档对应社区设计评审阶段。最终完整真机精度、性能、内存与专项自验证报告将随 `ops-sparse` 代码 PR 一并提交。

## 兼容性分析

- 目标硬件为 Ascend 950PR（`arch35`），复用 `ops-sparse` 公共 handle、descriptor、stream、状态码与 CMake 构建体系，不破坏既有算子 ABI。
- 复用公共结构统计入口 `aclsparseXcsrgeam2Nnz`，所有改动均保持对已有 FP32 `aclsparseScsrgeam2` 接口的完全兼容并通过上游 GTest 回归。
- 自定义 Torch 测试封装统一对接 NPU `libops_sparse.so` 与 GPU `cuSPARSE` 三阶段接口，确保两端输入、误差、计时及内存统计口径一致。
