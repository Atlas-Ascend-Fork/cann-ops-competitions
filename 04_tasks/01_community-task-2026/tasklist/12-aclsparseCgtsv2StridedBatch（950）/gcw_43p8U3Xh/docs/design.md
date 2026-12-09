# aclsparseCgtsv2StridedBatch 算子设计文档

## 需求背景（required）

### 需求来源

CANN 社区任务，任务书《aclsparseCgtsv2StridedBatch 算子开发（950）任务书》。目标代码仓为昇腾算子开源仓 `ops-sparse`（https://gitcode.com/cann/ops-sparse ）。

本任务要求在昇腾 950 平台上使用 Ascend C 实现 complex64 批量三对角线性方程组求解算子 `aclsparseCgtsv2StridedBatch`，包含工作区查询与求解能力，完成设计、开发、测试全流程。对标 cuSPARSE 的 `cusparseCgtsv2StridedBatch_bufferSizeExt` 与 `cusparseCgtsv2StridedBatch` 接口。

### 背景介绍

批量三对角线性方程组求解在科学计算、隐式时间推进、网格线扫描等场景中极为常见。`aclsparseCgtsv2StridedBatch` 求解形如 \(A_i X_i = B_i\) 的多个独立三对角系统，其中系统按固定元素跨度（`batchStride`）在内存中连续存放。

该算子以 complex64（实部/虚部各 FP32）进行数学运算。求解过程采用循环消元（CR）与并行循环消元（PCR）算法，不对主元进行交换（与 cuSPARSE 对标接口行为一致）。输入矩阵的下、主、上对角线（`dl`, `d`, `du`）为只读，求解结果原位覆盖右端项（RHS）`x`。该布局允许直接复用物理离散系数，支持带填充的批次布局，避免批处理前的昂贵重排。

## 需求分析（required）

### 需求描述

在昇腾 950PR / 950DT 上使用 Ascend C 实现 `aclsparseCgtsv2StridedBatch`，提供参数校验、workspace 查询与下发求解的完整闭环。支持 `m>=3`、`batchCount>0`、`batchStride>=m`；保持输入系数只读、填充区不变，结果原位写回右端项。精度和性能需满足独立 CPU 高精度参考与 GPU Kernel 耗时要求。

### 需求拆解

| 编号 | 需求 | 验收方式 |
| --- | --- | --- |
| R1 | 提供完整的 `bufferSizeInBytes` 查询与求解接口，具备公共头与导出符号 | 代码审查；接口签名比对 |
| R2 | 实现 CR 与 PCR 三对角求解算法，无选主元，复数双 FP32 运算 | 功能用例；CPU complex128 Golden 比对 |
| R3 | 正确处理 `batchStride > m` 的填充区保护；不修改只读系数 `dl/d/du` | 哨兵值检查；填充区/系数不变核对 |
| R4 | 右端项 `x` 原位更新，输入长度 `(batchCount-1)*batchStride+m` | 地址校验；RHS 原位输出比对 |
| R5 | 支持绑定 stream 异步执行；正确处理边界溢出、非法 shape、空指针、workspace 不足及对齐要求 | 负向用例；错误码断言 |
| R6 | 精度满足 COMPLEX64 按 FLOAT32 分量判定标准：`rtol=atol=2^-13`、`matched_ratio≥0.99`、`max_abs_error≤max(1e-2, 32*ULP)` | 自测报告；ATK 200+800 用例 |
| R7 | 性能：单 case GPU Kernel 耗时 / NPU Kernel 耗时 ≥ 0.3（中位数，≥30次采样） | msprof op 采集；性能报告 |
| R8 | 内存：额外峰值 ≤ `max(16 MiB, 1.5*GPU)`；大输入支持 L2 驻留或比例路线证明 | 内存报告；workspace 计算/实测 |

## 详细设计（required）

### 算子分析

#### 数学公式

系统 \(A_i \times X_i = B_i\)，其中 \(A_i\) 为三对角矩阵：
- 下对角线 \(dl\)（首元素要求为 0）
- 主对角线 \(d\)
- 上对角线 \(du\)（末元素要求为 0）

右端项 \(x\) 在调用前存放 \(B_i\)，调用后在原地址存放解 \(X_i\)。

#### 接口定义

```cpp
aclsparseStatus_t aclsparseCgtsv2StridedBatch_bufferSizeExt(
    aclsparseHandle_t handle, int m,
    const aclsparseComplex64* dl, const aclsparseComplex64* d,
    const aclsparseComplex64* du, const aclsparseComplex64* x,
    int batchCount, int batchStride, size_t* bufferSizeInBytes);

aclsparseStatus_t aclsparseCgtsv2StridedBatch(
    aclsparseHandle_t handle, int m,
    const aclsparseComplex64* dl, const aclsparseComplex64* d,
    const aclsparseComplex64* du, aclsparseComplex64* x,
    int batchCount, int batchStride, void* workspace);
```

- `aclsparseComplex64` 为 8 字节结构体，`real` 与 `imag` 各占 4 字节。
- `batchStride` 以 complex64 元素计。
- workspace 地址须按 128 字节对齐。

#### 数据类型与形状

- 主路径：COMPLEX64（双 float32）。
- 维度：`m >= 3`，`batchCount > 0`，`batchStride >= m`。
- 数组跨度：第 `i` 个系统起始于 `base + i * batchStride`。
- 缓冲区最小元素数：`(batchCount-1) * batchStride + m`。

#### 算法语义

1. **CR/PCR 求解**：求解过程中**不交换主元**。由于不选主元，对于奇异或对微小误差敏感的矩阵，可能产生未定义结果或精度发散，此类输入单独记录。
2. **只读约束**：`dl/d/du` 严禁修改；`batchStride > m` 时的填充区必须保持原值。
3. **原位语义**：解 \(X\) 直接覆盖输入的 RHS 内存，仅写入各系统的有效 `m` 个元素。

### 算子实现

#### Host 侧设计

1. **参数校验**：
   - `handle` 判空；`bufferSizeInBytes` 判空；`workspace` 判空及 128B 对齐校验。
   - `m < 3`、`batchCount <= 0`、`batchStride < m` 拒绝。
   - 乘加计算使用 `int64_t` 防溢出（`(batchCount-1) * batchStride + m`）。
   - 非法 `dtype`、设备、shape 等返回对应错误码。
2. **Workspace 策略**：
   - `bufferSizeExt` 接口在 Host 侧计算所需临时空间。由于采用无选主元消元，可能不需要大量额外空间，但需根据算法分块策略评估。设计上尽量将中间变量保留在 L2/UB，控制工作区大小，以满足大输入时的 L2 驻留要求。
3. **Kernel 调度**：
   - 将 `m`、`batchCount`、`batchStride` 及基地址偏移下发。确保下发在 handle 绑定的 stream 上异步执行。

#### Kernel 侧设计

1. **批量映射**：将 `batchCount` 作为并行维度（block 或核），每核处理一个或多个独立三对角系统。
2. **三对角求解**：
   - 每核加载独立系统的 `dl/d/du/x` 到片上（UB/L1）。
   - 并行化循环消元（PCR）：
     - 初始阶段利用相邻行进行消元（形如 \(d_i' = d_i - \frac{du_{i-1} dl_i}{d_{i-1}}\)）。
     - 利用 Ascend C 的向量化指令对整批数据并行操作，或者针对大 `m` 使用级联消元。
     - 确保复数除法 \(1/d\) 使用高效的高精度实现（双 FP32 模拟）。
3. **填充区与只读保护**：
   - 写回阶段采用掩码（Mask）机制，严格仅写回有效 `m` 个元素，绝不覆盖 `batchStride - m` 的填充区。
   - 严禁对 `dl/du` 所在内存执行任何写操作。
4. **同步与异步**：计算完成后在绑定的 stream 上直接映射。

### 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Ascend 950PR（主验收） | √ |
| Ascend 950DT（要求运行） | √ |

### 算子约束限制

- 仅支持 COMPLEX64。
- `m >= 3`，`batchCount > 0`，`batchStride >= m`。
- `dl` 首元素、`du` 末元素建议为 0。
- 不做选主元，不支持奇异/严重病态矩阵的稳定求解。
- `dl/d/du` 只读，`x` 原位覆盖，有效范围外填充区不写。
- 裸指针行为无法自动校验容量越界，由调用方保证传入内存长度。

## 可维可测分析

### 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度标准 | CPU complex128 独立计算参考。实/虚部按 FLOAT32 判定：`|actual-golden| <= 2^-13 + 2^-13*|golden|`，matched_ratio≥0.99，max_abs_error ≤ `max(1e-2, 32*ULP)`。填充区/系数需逐元素保持不变。特殊值需分类统计。 | 任务书 §3.2 |
| 性能标准 | 203 条固定用例。NPU 侧使用 msprof op 采集 Kernel 耗时（warmup≥10，采样≥30，取中位数）。要求单 case：`GPU Kernel 中位耗时 / NPU Kernel 中位耗时 >= 0.3`。Event 仅作参考。 | 任务书 §3.3 |
| 内存标准 | 额外峰值 ≤ `max(16 MiB, 1.5 * GPU额外峰值)`。若输入输出物理总量 > 500 MiB，额外峰值 ≤ GPU 1.5倍；或证明工作区 ≤ 112 MiB 且不超出设备 L2 容量。 | 任务书 §3.4 |

自验要求：
- 采用 ATK 框架生成和运行测试。包含 200 条固定用例与 800 条随机用例（含 ACC 场景）。
- 覆盖 `m=3`，`batchCount=1`，幂次/非幂次，紧凑与带填充的 `batchStride`；包含流/异步执行、资源不足、空指针等负向用例。
- 必须记录实际设备的 L2 大小（`ACL_DEV_ATTR_L2_CACHE_SIZE`）。

### 兼容性分析

- 本算子为 `ops-sparse` 仓的新增公共接口。
- 命名与 ABI 遵循 `ops-sparse` 公共规范，提供 `.h` 头文件导出与 C 接口实现。
- 采用统一的自定义 Torch 封装调用对标，确保对标测试（GPU cusparse vs NPU）的计时范围和内存统计范围一致，不污染框架环境。
- 严格与 cuSPARSE 的无主元语义、只读语义及原位写回对齐，不做私自的退化或跳过。

## 交付件

1. 本设计文档。
2. 代码：Ascend C Kernel 源码，Host 侧参数校验、workspace 查询，UT/ST 测试工程及说明文档。
3. ATK 验证材料：固定 200 例、随机 800 例生成日志、审计信息及比对报告；203 例性能采集数据。
4. 验收报告：包含精度、性能（Kernel 维度中位数）、内存峰值证明材料，以及实际 L2 容量的原始查询记录。