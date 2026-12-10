# aclsparseXcoo2csr / aclsparseXcsr2coo（Ascend 950PR）算子设计文档

| 项目 | 内容 |
| --- | --- |
| 算子名称 | `aclsparseXcoo2csr` / `aclsparseXcsr2coo`（含 Torch ATen 适配 `_convert_indices_from_coo_to_csr` / `_convert_indices_from_csr_to_coo`） |
| 文档版本 | V1.0 |
| 提交者 | `harrynospot` |
| 单位 | 个人开发者 |
| 目标硬件 | Ascend 950PR（正式验收）/ 950DT（运行兼容） |
| 软件版本 | CANN 9.2.2（本环境）；兼容回归 CANN 9.2.0-beta.2、PyTorch 2.10.0、torch_npu 2.10.0.post6 |
| 数据类型 | 索引 `int32` / `int64`；输出位宽由 `out_int32` 决定（`int32` / `int64`） |
| 开发方式 | ops-sparse 公共 C 接口 + Ascend C Kernel（SIMT/SIMD）+ Torch Extension（`torch.library` 注册 `PrivateUse1`） |
| 代码规划目录 | `sparse/coo2csr/arch35/`、`sparse/csr2coo/arch35/`、`sparse/{coo2csr,csr2coo}/torch_extension/`、`test/{coo2csr,csr2coo}/` |
| 文档状态 | 设计完成；设备侧内核复用与 Torch 适配实现中，真机数据见自测报告 |

# 1 需求背景（required）

## 1.1 需求来源

本任务来源于 12 月社区任务“aclsparseXcoo2csr 与 aclsparseXcsr2coo 算子开发（950）”。要求在昇腾 950 平台使用 C++、Ascend C 和 `ops-sparse` 公共接口，完成两类稀疏格式的**行索引转换**：

- COO 行索引压缩为 CSR 行指针（COO→CSR），对标 `cusparseXcoo2csr`；
- CSR 行指针展开为 COO 坐标（CSR→COO），对标 `cusparseXcsr2coo`。

同时必须适配 Torch 接口，为两个方向接通 ATen 默认入口与 `out` 入口，并覆盖 `int32`/`int64` 索引输入和两种输出位宽。

## 1.2 背景介绍

图神经网络常以 COO 边列表构建邻接关系，再用 CSR 行指针执行按行聚合与稀疏矩阵乘法（SpMM）。

- **COO**（Coordinate）：用（行、列）坐标逐项表示非零元素，适合增量构图与 `coalesce()`；
- **CSR**（Compressed Sparse Row）：用行指针 `crow_indices[m+1]` 划分每行的非零元素区间，适合按行聚合、SpMM。

两类格式之间的索引转换是图邻接准备与 SpMM 一阶反向（`Aᵀ @ G`）的基础环节。接通 Torch 默认与 `out` 入口，可支持现有 `int64` 图索引，避免邻接转换产生主机往返（D2H/H2D）。

## 1.3 现状与问题

仓内 `sparse/coo2csr/arch35/` 与 `sparse/csr2coo/arch35/` **已有面向 950 的 int32 单轴转换内核**，`aclsparse*` C 接口签名与任务书一致，是本任务的内核“底座”。但对照任务书，仍存在以下缺口：

1. **Torch 设备路径完全缺失**：`torch_extension/cann_ops_sparse/ops/` 目前只有 `matmul`，全仓无 `coo2csr/csr2coo/convert_indices` 的 ATen 绑定；默认入口在固定 PyTorch 版本下存在 CPU 回退。
2. **CSR→COO 只有单轴输出**：现有 `csr2coo_kernel_do` 只写展开轴 `cooRowInd`，尚无 `[2,nnz]` 双轴输出与 `transpose` 能力。
3. **仅有 int32 索引**：`coo2csr` host 路径为纯 int32；缺 `int64` 输入的范围校验与设备侧窄化/扩宽桥接。
4. **缺双输出位宽**：`out_int32=True/False` 的输出 dtype 选择尚未实现。
5. **性能路径与结构复用**：COO→CSR 已有融合 kernel；CSR→COO 双轴写入尚未融合；固定拓扑 `Aᵀ@G` 的转置结构复用尚未实现。

设计需在保持已有 C 接口与 base 0/1 行为完全兼容的前提下，补齐上述能力。

# 2 需求分析（required）

## 2.1 需求描述

设一维 COO 行索引 `self[nnz]`（按行非递减、零基），`size=m` 为逻辑行数。

**COO→CSR** 输出 `crow_indices[m+1]`：

```text
count[r]      = 输入 self 中等于 r 的元素数量        (0 <= r < m)
crow_indices[0] = 0
crow_indices[r+1] = crow_indices[r] + count[r]
crow_indices[m] = nnz
```

**CSR→COO** 对 `crow_indices[m+1]` 与 `col_indices[nnz]`，当 `crow_indices[i] <= p < crow_indices[i+1]` 时令 `r[p] = i`；默认输出 `stack([r, col_indices])`，形状 `[2, nnz]`；`transpose=True` 输出 `stack([col_indices, r])`。

两个方向的 Torch 入口均接收 `int32`/`int64` 索引；输出位宽由 `out_int32` 决定（`True`→`int32`，省略或 `False`→`int64`）。

## 2.2 接口定义

**Torch schema（与固定 PyTorch 2.10.0 一致）：**

```text
aten::_convert_indices_from_coo_to_csr(
    Tensor self, int size, *, bool out_int32=False) -> Tensor

aten::_convert_indices_from_coo_to_csr.out(
    Tensor self, int size, *, bool out_int32=False, Tensor(a!) out) -> Tensor(a!)

aten::_convert_indices_from_csr_to_coo(
    Tensor crow_indices, Tensor col_indices, *,
    bool out_int32=False, bool transpose=False) -> Tensor

aten::_convert_indices_from_csr_to_coo.out(
    Tensor crow_indices, Tensor col_indices, *,
    bool out_int32=False, bool transpose=False, Tensor(a!) out) -> Tensor(a!)
```

**ops-sparse 公共 C 接口（复用现有声明，签名不改）：**

```cpp
aclsparseStatus_t aclsparseXcoo2csr(
    aclsparseHandle_t handle, const int* cooRowInd,
    int nnz, int m, int* csrRowPtr,
    aclsparseIndexBase_t idxBase);

aclsparseStatus_t aclsparseXcsr2coo(
    aclsparseHandle_t handle, const int32_t* csrRowPtr,
    int64_t nnz, int64_t m, int32_t* cooRowInd,
    aclsparseIndexBase_t idxBase);
```

为在设备侧一次调用完成 CSR→COO 双轴输出，设计**新增一个公共 ABI 扩展**（保持既有调用者兼容，纯新增、不改旧签名）：

```cpp
// 双轴输出：out 为行主序 [2, nnz]（transpose=0 时 out[0]=r, out[1]=col；
// transpose=1 时 out[0]=col, out[1]=r）。colInd 为 int32 原列坐标。
aclsparseStatus_t aclsparseXcsr2cooEx(
    aclsparseHandle_t handle,
    const int32_t* csrRowPtr, const int32_t* colInd,
    int64_t nnz, int64_t m, int32_t* cooOut,
    int32_t transpose, aclsparseIndexBase_t idxBase);
```

## 2.3 参数说明

| 参数名 | 输入／输出／属性 | 描述 | 数据类型 | 数据排布格式 | 维度 | 值域范围 | 异常行为 |
|---|---|---|---|---|---|---|---|
| COO→CSR `self` | 输入 | 排序后的 COO 行号 | Tensor | strided ND，允许非连续视图 | `[nnz]` 或单项 `[]` | 行号在 `[0,size)` | 非整数、非法维度、越界按固定版本规则校验 |
| `size` | 属性 | COO→CSR 逻辑行数 | int64 | Host 标量 | scalar | 非负，容量/字节不溢出 | 负数、超声明域或分配失败报错 |
| CSR→COO `crow_indices` | 输入 | 压缩行偏移 | Tensor | strided ND | 主路径 `[m+1]` | 首值0、非递减、末值nnz | 损坏偏移/非法维度/设备报错 |
| CSR→COO `col_indices` | 输入 | 原列坐标 | Tensor | strided ND，允许非连续 | `[nnz]` | 高层稀疏 Tensor 合法坐标 | 与偏移不匹配或不可表示报错 |
| `out_int32` | 属性 | 输出位宽 | bool | Host 标量 | scalar | `True`=int32，省略/`False`=int64 | 请求 int32 但不可表示时拒绝 |
| `transpose` | 属性 | CSR→COO 输出轴顺序 | bool | Host 标量 | scalar | False/True | 非法属性由框架报错 |
| COO→CSR 返回值 | 独立输出 | 完整 CSR 行指针 | 由 `out_int32` 决定 | strided ND | `[size+1]` | 首0、末nnz | 元数据或整数不符判失败 |
| CSR→COO 返回值 | 独立输出 | 完整 COO 两轴坐标 | 由 `out_int32` 决定 | strided ND | 主路径 `[2,nnz]` | 保序保重数 | 轴、位宽、顺序不符判失败 |
| `out` | 输入输出 | 可写输出并返回同一对象 | 与 `out_int32` 一致 | 依冻结版本 | 同返回值 | 当前 NPU device | dtype/设备/重叠/别名报错 |
| `handle/stream` | 内部输入 | 库上下文与框架当前流 | 公共类型 | 当前设备 | scalar | 与 Tensor device 一致 | 无效上下文/执行失败映射为异常 |

## 2.4 需求拆解

1. 复用 int32 单轴 C 内核，保持 base 0/1 与当前 stream 行为，作为全部路径的底座。
2. CSR→COO 在同一接口调用内**融合双轴输出**（展开轴 + 原索引轴），正确处理 `transpose`、非连续输入/输出、合法 `out`。
3. 两方向 Torch 层接收 `int32`/`int64` 索引：范围校验后复用 int32 内核，设备侧完成窄化（int64→int32 计算前）或扩宽（int32 结果→int64 回写）。
4. 输出位宽由 `out_int32` 决定，`out_int32=True` 且结果不可表示时明确报错（如索引为 `2^32`）。
5. 默认入口经 PyTorch 结构化注册路由到 `out` 入口；`out` 返回调用方原对象，遵循 resize/dtype/device/stride/别名契约。
6. 使用框架异步提交，绑定调用方当前 stream，生命周期覆盖内核执行，记录跨流依赖。
7. 性能：减少临时分配与多次启动；固定拓扑 `Aᵀ@G` 复用转置准备结构。

## 2.5 边界语义

**参数校验顺序（C 接口）：**

1. 检查 `handle`；空返回 `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`（coo2csr）/ `NOT_INITIALIZED`（csr2coo，沿用现有内核语义）。
2. 检查 `nnz`、`m`；负数返回 `ACL_SPARSE_STATUS_INVALID_VALUE`。
3. `nnz > 0 && m == 0` 视为非法（COO→CSR）；`m == 0 && nnz != 0` 非法（CSR→COO）。
4. 检查 `idxBase ∈ {0,1}`；否则 `INVALID_VALUE`。
5. 需要时检查指针非空（`nnz>0` 时输入非空，`m>0` 时行指针非空，输出非空）。
6. `nnz==0`：COO→CSR 写满 `m+1` 个 `idxBase`（零基即全零）；CSR→COO 直接成功且仍检查完整输出元数据。

**范围与溢出：** 尺寸、容量、字节运算使用 64 位整数防溢出；`nnz + idxBase <= INT32_MAX`；任何需转换到 int32 的值超范围时**禁止截断**，请求 int32 输出不可表示时明确报错。

**空/边界：** 空行产生相等相邻偏移；`m=0` 仅允许空输入（输出长度 1）；CSR→COO 空行不产生坐标、保留存储项顺序与重数；`nnz=0` 输出 `[2,0]` 元数据仍检查。

# 3 详细设计（required）

## 3.1 算子分析

### 3.1.1 数学公式

**COO→CSR（直方图 + 前缀和）**

输入行号序列 `a[0..nnz-1]`（取值 `0..m-1`，非递减）。定义每行计数与行指针：

```text
count[r] = Σ_{k=0}^{nnz-1} [ a[k] == r ]        (指示函数，等于 r 记 1，否则 0)
crow[0]  = 0
crow[r+1]= crow[r] + count[r]                    (r = 0..m-1)
```

`crow` 是 `count` 的**排他前缀和**（exclusive prefix sum）。它把“第 r 行在数组里的起始位置”编码为 `crow[r]`，行 r 占据区间 `[crow[r], crow[r+1])`。重复行号被完整计数；空行 `count[r]=0` 使 `crow[r+1]=crow[r]`。行索引非递减保证同一行落在连续区间，也是 RLE（游程编码）计数能成立的前提。

**CSR→COO（区间展开）**

给定行指针 `crow[0..m]` 与列索引 `col[0..nnz-1]`，构造行坐标序列 `r[0..nnz-1]`：

```text
对每个 p ∈ [0, nnz):
    r[p] = i   当且仅当  crow[i] <= p < crow[i+1]
```

即把 `[crow[i], crow[i+1])` 这一整段区间填成常量 `i`（一次 Duplicate/填充），等价于“按行区间的分段常量函数”。输出：

```text
transpose=False: out = [ r ; col ]        (形状 [2, nnz]，第 0 行 r，第 1 行 col)
transpose=True : out = [ col ; r ]        (交换两轴)
```

两轴均逐项精确（整数），不存在浮点误差；顺序与重数原样保留。

### 3.1.2 数据类型与存储

- 索引标量类型：C 内核数组为 `int32_t`；`nnz`、`m` 为 `int64_t` 尺寸标量（CSR→COO），`int`（COO→CSR）。
- Torch 层允许 `int32`/`int64` 输入；输出位宽由 `out_int32` 决定。
- 存储布局：输入的 `self`（COO 行号）与 `crow/col` 为普通 strided 一维张量，允许非连续；CSR→COO 双轴输出 `[2,nnz]` 行主序，每轴 `nnz` 个 int32/int64。

### 3.1.3 索引基值与物理映射

设逻辑行号为 `row`，`idxBase∈{0,1}`：

```text
crow_indices[0] = idxBase
crow_indices[r+1] = crow_indices[r] + count[r]     (count 与 base 无关)
r[p] = i + idxBase                                  (写回 COO 行坐标时加 base)
```

内核中 `rowStart = crowPtr[row] - idxBase`，`rowEnd = crowPtr[row+1] - idxBase`，将 base 0/1 统一为 0 基物理区间，避免分支扩散。

## 3.2 总体方案

```text
Torch: aten::_convert_indices_from_coo_to_csr[.out] / _convert_indices_from_csr_to_coo[.out]
        |
        v  (torch.library 注册到 PrivateUse1，default 经结构化路由调 out)
   Torch 适配层 (C++ wrapper / Python)
        |-- 校验尺寸/容量/字节/窄化可表示范围
        |-- int64 -> int32 设备侧窄化；int32 结果 -> int64 设备侧扩宽
        |-- 输出位宽按 out_int32 分配；out 遵循 resize/dtype/stride/别名契约
        v  (绑定当前 stream，AclSparseContext handle 缓存)
   ops-sparse 公共 C 接口
        |-- aclsparseXcoo2csr        (int32, base 0/1)
        |-- aclsparseXcsr2coo        (int32 单轴)
        |-- aclsparseXcsr2cooEx      (int32 双轴融合, 新增)
        v
   Ascend C Kernel (arch35, 950)
        |-- COO→CSR: Count(RLE+atomic) + PrefixSum / Fused
        |-- CSR→COO: SIMT 逐行展开 + SIMD UB 分块；双轴融合写
        v
   设备执行 (AIV Core)
```

## 3.3 Host 侧设计

### 3.3.1 参数校验

沿用仓库既有 `Validate{Op}Params`（`ValidateCoo2CsrParams` / `ValidateInputs`）按 2.5 节顺序返回明确状态码。新增双轴接口 `aclsparseXcsr2cooEx` 复用同一校验并额外校验 `transpose∈{0,1}`、`cooOut` 非空、`colInd` 在 `nnz>0` 时非空。

Torch 适配层在调用 C 接口前追加：
- `nnz/m` 的字节运算不溢出（64 位）；
- 输入为 `int64` 时，先校验元素可表示范围：若某索引超 `int32` 且请求 int32 输出 → 明确报错；否则设备侧窄化为 int32 临时张量供内核使用；
- 请求 `int64` 输出时，内核产出 int32 结果后设备侧扩宽写回 `out`。

### 3.3.2 Tiling 数据

COO→CSR 沿用仓库既有结构（`Coo2CsrCountTilingData` / `PrefixSumTilingData` / `PrefixSumLocalTilingData` / `PrefixSumBlocksTilingData` / `PrefixSumCorrectTilingData` / `FusedTilingData`）。CSR→COO 沿用 `csr2coo::Csr2CooTilingData`，为双轴路径新增字段：

```cpp
struct Csr2CooTilingData {
    int64_t  m{0};
    int64_t  nnz{0};
    int32_t  idxBase{0};
    int64_t  blockSize{0};
    uint32_t remainder{0};
    uint32_t cooChunkSize{0};
    uint32_t rowPtrBytes{0};
    uint32_t useSimt{0};
    uint32_t simtRowsPerBlock{0};
    // ---- 双轴输出扩展 ----
    uint32_t dualAxis{0};   // 1=双轴输出（aclsparseXcsr2cooEx）
    uint32_t transpose{0};  // 0=out[0]=r,out[1]=col；1=out[0]=col,out[1]=r
};
```

Host 侧 tiling 计算（路径选择、分核、UB 预算）保持纯确定性函数，便于单测（见 4.4 的 tiling 单测）。

### 3.3.3 分核策略

- **COO→CSR**：`numBlocks = min(ceil(nnz/ThreadsPerBlock), AivCoreNum)`；`m > ParallelPrefixSumThreshold(1024)` 走多核三段式前缀和，否则单核或融合；`nnz` 小于单 block 线程数走融合 kernel。
- **CSR→COO**：按矩阵特征选择路径——`m > 1 且 nnz/m <= 128` 走 SIMT（逐行、线程并行，隐藏标量访存延迟）；否则走 SIMD（大行/ultrarow，UB 分块 Duplicate + DataCopyPad）。SIMD 路径按余数分配法分核（前 `remainder` 核多处理 1 行），并由 UB 预算约束最大每核行数。
- 分核数均动态取自 `GetAivCoreCount()`，禁止硬编码。

### 3.3.4 Stream 与错误处理

内核使用 `handle->stream`（框架当前流）启动；接口正常返回仅表示成功下发，不主动 `aclrtSynchronizeStream`。内核启动前 `aclrtGetLastError` 清陈旧错误，下发后 `aclrtPeekAtLastError` 只归因本次。执行失败映射为 `ACL_SPARSE_STATUS_EXECUTION_FAILED`；异常统一 `try/catch` 兜底为 `INTERNAL_ERROR`。

## 3.4 Kernel 侧设计

### 3.4.1 COO→CSR

- **CountRows（Kernel 1）**：SIMT，按连续 chunk 划分，`Coo2CsrRleCount` 对每段做游程编码，行变化时 `asc_atomic_add(&rowCount[curRow], count)`；含 `[0,m)` 值域越界保护。
- **PrefixSum（Kernel 2）**：单核 `Coo2CsrExclusivePrefixSum` 串行排他前缀和（`int64_t` runningSum 防溢出）；或多核三段式（A：各 block 局部前缀和 + warp shuffle scan；B：`blockTotals` 排他前缀和；C：偏移修正）。
- **Fused**：单 block 内 RLE 计数 + `asc_syncthreads()` + warp shuffle 前缀和，适用于 `nnz <= ThreadsPerBlock` 的小规模。

### 3.4.2 CSR→COO 双轴融合

在既有单轴展开基础上扩展：对每行 `row`，物理区间 `[rowStart,rowEnd)`（已减 base），将常量 `rowVal = row + idxBase` 写入展开轴对应位置；同时把 `col[ p ]` 原样复制到另一轴。`transpose` 仅决定两轴的行偏移（轴步长 `nnz`）：

```text
rowAxisBase = (transpose==0) ? cooOut + 0*nnz : cooOut + 1*nnz
colAxisBase = (transpose==0) ? cooOut + 1*nnz : cooOut + 0*nnz
对 row ∈ [firstRow,lastRow):
    [rowStart,rowEnd) := row + idxBase     // 写入 rowAxisBase
对 p ∈ [0,nnz):  colAxisBase[p] := col[p]   // 原索引轴复制
```

列轴复制是连续搬运（`DataCopy`/`DataCopyPad` 或 `aclrtMemcpyAsync` D2D），可与行轴展开在同一接口调用内融合下发，减少一次外部往返；`transpose` 通过基址偏移切换，零额外分支。空行 `rowStart==rowEnd` 不产生写。

### 3.4.3 尾块与对齐

- 完整块使用对齐 `DataCopy`；不足一块的尾部用带字节长度的 `DataCopyPad`。
- 对齐偏移只访问请求范围，不向前取整 GM 地址。
- 局部缓冲按 32 Byte 对齐；`int64` 输出按 8 字节元素对齐。
- `nnz=0` 只写 `[2,0]` 元数据（无元素写入）。

## 3.5 文件结构设计

计划在 `ops-sparse` 中新增或修改：

```text
include/cann_ops_sparse.h                          # 新增 aclsparseXcsr2cooEx 声明（纯新增）
sparse/coo2csr/arch35/
    coo2csr_host.cpp                               # 复用 Validate + Launch（基本不改语义）
    coo2csr_kernel.cpp / coo2csr_kernel.h / coo2csr_tiling_data.h
    coo2csr_tiling.h                               # 抽出纯 tiling 选择函数（新增，供单测）
sparse/csr2coo/arch35/
    csr2coo_host.cpp                               # 新增 LaunchDualAxis + aclsparseXcsr2cooEx
    csr2coo_kernel.cpp / csr2coo_kernel.h / csr2coo_tiling_data.h  # 新增双轴字段与写路径
    csr2coo_tiling.h                               # 抽出纯 tiling 选择函数（新增，供单测）
sparse/coo2csr/torch_extension/                    # 新增：csrc/convert_coo2csr.cpp + __init__.py
sparse/csr2coo/torch_extension/                    # 新增：csrc/convert_csr2coo.cpp + __init__.py
torch_extension/cann_ops_sparse/ops/convert_indices/  # 新增：registration/dispatch + façade
test/coo2csr/  test/csr2coo/                       # 扩展用例 + tiling 单测
```

公共头文件已有 `aclsparseXcoo2csr` / `aclsparseXcsr2coo` 声明时只核对签名，不重复定义；新增 `aclsparseXcsr2cooEx` 走公共 ABI 扩展流程（声明、导出、文档、兼容性测试同步）。

## 3.6 兼容性与资源分析

- 接口签名与其他产品线共用，不引入 950PR 私有 API；新增双轴接口为纯新增，旧调用者零感知。
- 数据类型 int32/int64 索引，Torch 层显式做范围校验后退化到 int32 内核，禁止隐式截断。
- COO→CSR 复用仓库 workspace（handle 级别）；CSR→COO 单轴/双轴主路径无需额外 workspace（UB 内分块），双轴列复制为 D2D 搬运。
- 工作区上界：`m*4 + AivCoreNum*4` 字节（COO→CSR 前缀和）；最大验收规模下核算应 ≤ 112 MiB（且 ≤ 设备 L2）。
- `out` 原地语义：返回调用方原对象；非完全重叠按标准输入/输出语义处理。

# 4 可维可测分析

## 4.1 精度标准

索引结构为**整数**，按整数转换接口验收：

| 指标 | 要求 |
| --- | --- |
| 整数输出 | 逐元素完全一致（shape/dtype/device/顺序/重数） |
| 匹配比例 | 1.0（任一元素不符即整例失败） |
| `out` 对象身份 | 必须返回调用方传入对象 |
| 浮点集成（SpMM 前向/反向） | FP32 `atol=rtol=2^-13`；BF16 `atol=rtol=2^-7`，逐元素 `abs(act-gold)<=atol+rtol*abs(gold)`，匹配率≥0.99 |

## 4.2 功能与异常测试

| 类别 | 重点内容 |
| --- | --- |
| 基础用例 | 小规模 COO/CSR、base 0/1 |
| 尺寸扫描 | 0、1、幂及幂±1、非幂、常规行数至 `2^20` |
| 边界语义 | 空行、全空、单元素、长行、长尾分布、`nnz=0` 元数据 |
| 位宽 | `int32`/`int64` 输入 × `out_int32` True/False |
| 重载 | default 与 `out=` 两入口一致性、`out` 身份 |
| 轴顺序 | CSR→COO `transpose` False/True |
| 布局 | 连续/非连续输入、合法非连续输出 |
| 反向/集成 | `torch.sparse.mm` + `autograd.grad` 的 `Aᵀ@G` |
| 负向用例 | 空指针、负 `nnz/m`、非法 idxBase、`2^32` 请求 int32 拒绝、损坏偏移 |

每方向固定 200 + 现场随机 800（原生/Torch 各一套），经官方 ATK `atk case`/`atk task` 流程。

## 4.3 性能标准

按方向逐例满足 `GPU Kernel 总耗时中位数 / NPU Kernel 总耗时中位数 >= 0.3`；≥30 次采样，预热 ≥10 次。代表用例：COO→CSR P-003 `size=1048576,nnz=8388608`；CSR→COO P-002 `m=65535,nnz=1048576`。Event 与 host 同步端到端时间单独报告。优化顺序：先正确、再减少临时分配与多次启动、最后融合双轴写入。

## 4.4 测试执行与证据

1. 记录硬件型号（950PR）、L2 容量原始字节（`ACL_DEV_ATTR_L2_CACHE_SIZE`=117,440,512）、驱动/固件、CANN、编译器、Python、PyTorch、torch_npu、ops-sparse、ATK 版本及提交号。
2. **tiling 单测**：将 tiling 选择逻辑抽为纯函数（`coo2csr_tiling.h` / `csr2coo_tiling.h`），对边界（m/nnz=0、阈值 128、并行阈值 1024、分核余数、UB 预算）做单元测试，断言 `numBlocks/blockSize/remainder/useSimt/cooChunkSize` 正确。
3. 每类用例数量、通过数、失败数；整数逐项比对日志。
4. 性能用例预热/采样次数、Kernel 耗时中位与 Event 参考。
5. 编译日志、测试日志、设备 profiler 证据。

本文档只描述设计与验证计划，不将尚未执行的测试标记为通过；代码完成后补充真实自测结果（见 `handoff/` 与自测报告）。

# 5 风险与应对

| 风险 | 影响 | 应对措施 |
| --- | --- | --- |
| Torch dispatch key 选错（`PrivateUse1` vs `SparsePrivateUse1`） | 入口不可达或 CPU 回退 | 按固定 PyTorch 版本实测确认；profiler 证明无回退 |
| `out` 语义/别名不符 | 按对象身份判失败 | `out` 返回原对象，遵循 resize/dtype/stride 契约 |
| int64 窄化截断 | 结果错误 | 计算前做范围校验，超范围拒绝；禁止截断后继续 |
| 双轴顺序/重数错 | 整数精确比对失败 | 单元用例覆盖 transpose、空行、非连续、`nnz=0` |
| 性能门槛 ≥0.3 | 性能不达标 | 复用融合 kernel；CSR→COO 融合双轴写、减少 launch |
| 架构写错（RegBase/SIMT 仅 arch35） | 编不过 | 本任务固定 arch35/`--soc=ascend950`，不引 arch22 模板 |
| host 同步破坏异步 | 性能失真/语义错 | 正常路径只下发，读取前由调用者同步 |

# 6 结论

本设计在仓内已有 950 arch35 int32 单轴转换内核之上，保持 C 接口与 base 0/1 完全兼容，补齐 Torch ATen 四入口、`int64`/双输出位宽桥接、CSR→COO 双轴融合输出与结构复用。Host 侧负责参数校验、范围检查与确定性 tiling；Kernel 侧复用/扩展 SIMT+SIMD 混合实现；Torch 层经 `torch.library` 注册到 `PrivateUse1` 并绑定当前流。方案与 `ops-sparse` 现有 arch35 工程模式一致，可同时满足接口兼容性、功能正确性与性能要求。

# 7 参考资料

1. aclsparseXcoo2csr / aclsparseXcsr2coo（950）算子开发任务书。
2. `cann/ops-sparse`：<https://gitcode.com/cann/ops-sparse>。
3. PyTorch 2.10 ATen 接口声明：<https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/native_functions.yaml>。
4. PyTorch COO/CSR 转换调用链：`aten/src/ATen/native/TensorConversions.cpp`。
5. PyTorch 索引转换输出元数据：`aten/src/ATen/native/sparse/SparseCsrTensorMath.cpp`。
6. 混合容差标准：<https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md>。
7. Ascend C 开发文档：<https://www.hiascend.com/document/>。
