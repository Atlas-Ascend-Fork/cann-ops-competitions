# aclsparseSpGEAM / aclsparseSpGEAM_nnz（Ascend 950 · arch35）算子设计文档

- **社区任务**：CANN训练营创智学院 - `aclsparseSpGEAM` / `aclsparseSpGEAM_nnz` 算子开发（950）
- **开发者账号**：`qq_41774238`
- **目标开源仓与路径**：`https://gitcode.com/cann/ops-sparse`（`include/cann_ops_sparse.h`、`sparse/spgeam/`、`sparse/spgeam/arch35/`、`sparse/spgeam/torch_extension/`、`test/spgeam/`、`test/spgeam/arch35/`、`docs/zh/api_list.md`、`README.md`、`CMakeLists.txt`，基线提交 `6ca310f`）
- **适配硬件**：Ascend 950PR（`Ascend950PR_9579` / `arch35` / `dav-3510`，已完成全量实测验收）、Ascend 950DT（共用 `arch35` 源码架构，待 950DT 实机单独验收）

---

# 需求背景（required）

## 需求来源

面向图计算、科学计算（偏微分方程离散装配、二维 Kronecker 网格求和、XXZ 自旋链哈密顿量叠加）及 PyTorch 稀疏线性计算场景，响应 CANN 社区任务需求，在 `cann/ops-sparse` 中面向 Ascend 950（`arch35` / `dav-3510`）新增 CSR 稀疏矩阵通用线性组合 Generic API（`aclsparseSpGEAM_bufferSize`、`aclsparseSpGEAM_nnz`、`aclsparseSpGEAM` 及其描述符生命周期接口），并配套交付 PyTorch `SparseCsrPrivateUse1` ATen 分发（`aten::add.Tensor` / `aten::add.out`）与 FP32 一阶 Autograd 反向传播能力。

## 背景介绍

### aclsparseSpGEAM / aclsparseSpGEAM_nnz 算子实现目标

本算子属于 `cann/ops-sparse` 原生 Ascend C 稀疏算子（不涉及历史 TBE 算子库），语义与接口参数严格对标 NVIDIA cuSPARSE Generic SpGEAM（CUDA Toolkit 13.3+：`cusparseSpGEAM_bufferSize`、`cusparseSpGEAM_nnz`、`cusparseSpGEAM`），实现“工作区查询 → 结构分析（`nnz`）→ 异步数值归并（`compute`）”三阶段执行流，同时通过 `OpBuilder` + `torch.library` 原生接入 PyTorch `SparseCsrPrivateUse1` 与 `AutogradPrivateUse1` 分发键。

实际交付文件布局：
- 公共接口声明：`include/cann_ops_sparse.h`（复用既有 `aclsparseHandle_t`、`aclsparseSpMatDescr_t`、`aclsparseConstSpMatDescr_t`、`aclsparseCsrSetPointers`、`aclsparseSpMatGetSize` 等基础设施）
- 公共协议与规划：`sparse/spgeam/spgeam_common.h`、`sparse/spgeam/README.md`
- Ascend 950 Host/Kernel：`sparse/spgeam/arch35/spgeam_host.cpp`、`sparse/spgeam/arch35/spgeam_kernel.cpp`、`sparse/spgeam/arch35/spgeam_kernel.h`
- PyTorch 扩展与 Autograd：`sparse/spgeam/torch_extension/{__init__.py,spgeam.py,README.md,csrc/spgeam.cpp}`
- 构建、文档与测试：`CMakeLists.txt`、`README.md`、`docs/zh/api_list.md`、`test/spgeam/{CMakeLists.txt,arch35/spgeam_test.cpp,arch35/spgeam_perf.cpp}`

### 现状与对标接口分析

| 参数 | 参数含义 | C 类型 | 本期支持契约 | 约束与非法处理 | 形状 |
| --- | --- | --- | --- | --- | --- |
| `handle` | 携带 stream 的稀疏库上下文 | `aclsparseHandle_t` | 已创建且有效，绑定目标 stream | `nullptr` 返回 `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`；非法签名返回 `INVALID_VALUE` | 标量 |
| `opA` / `opB` | 矩阵操作属性 | `aclsparseOperation_t` | 仅 `ACL_SPARSE_OP_NON_TRANSPOSE` | `TRANSPOSE` / `CONJUGATE_TRANSPOSE` 返回 `NOT_SUPPORTED`；其他枚举值返回 `INVALID_VALUE` | 标量 |
| `alpha` / `beta` | Host 只读系数指针 | `const void*` | `ACL_FLOAT` / `ACL_COMPLEX64`（同 `computeType`） | 仅支持 `POINTER_MODE_HOST` 及 Host 地址；Device 指针或 `POINTER_MODE_DEVICE` 返回 `NOT_SUPPORTED`；空指针返回 `INVALID_VALUE` | `[1]` |
| `matA` / `matB` | 输入 CSR 描述符（只读） | `aclsparseConstSpMatDescr_t` | values: `FLOAT32`/`COMPLEX64`；index: 六数组统一 `32I` 或 `64I` | 同 `[m, n]`、`CSR`、单 batch/unit stride、每行列索引严格递增无重复；非 CSR 返回 `MATRIX_TYPE_NOT_SUPPORTED` | `[m, n]`；`rowOffsets[m+1]`、`col/val[nnz]` |
| `matC` | 输出 CSR 描述符（独立输出） | `aclsparseSpMatDescr_t` | 与 A/B 类型、索引宽度、基数完全一致 | 禁止与 A/B 内存别名；`_nnz` 写 `rowOffsets` 与 `nnzC`；`aclsparseSpGEAM` 写 `colIndices`/`values` | `[m, n]`；`rowOffsets[m+1]`、`col/val[nnzC]` |
| `computeType` | 计算与数值类型 | `aclDataType` | `ACL_FLOAT`、`ACL_COMPLEX64` | 不支持混合精度；其他类型返回 `NOT_SUPPORTED` | 标量 |
| `indexBase` | CSR 描述符索引基数 | `aclsparseIndexBase_t` | `ZERO`（0）或 `ONE`（1） | 三者不一致返回 `NOT_SUPPORTED`；非法枚举返回 `INVALID_VALUE` | 标量 |
| `alg` | 算法选择 | `aclsparseSpGEAMAlg_t` | `ALG_DEFAULT (0)` 路由到 `ALG1 (1)` | 其他枚举返回 `NOT_SUPPORTED` | 标量 |
| `spgeamDescr` | 三阶段状态描述符 | `aclsparseSpGEAMDescr_t` | Host 轻量状态（0 B Device 隐藏内存） | 配对创建/销毁；阶段跳序或契约 key 变化返回 `INVALID_VALUE` | 标量 |
| `bufferSize` | 查询 workspace 字节数 | `size_t*`（Host） | 非空，含 128B 对齐余量，全乘加溢出校验 | 空指针返回 `INVALID_VALUE` | 标量 |
| `externalBuffer` | 设备工作区 | `void*`（Device） | 由调用方保证至少 `bufferSize` 字节，内部按 128B 对齐使用 | 与 A/B/C 重叠或地址非法返回 `INVALID_VALUE` | `[bufferSize]` |

### 算子功能分析

- **C API 线性组合与零系数剪枝**：$C = \alpha A + \beta B$（按精确标量零判定，复数实虚部均 `0.0f`）。仅当两侧均非零时输出结构为 $S_A(r) \cup S_B(r)$；一侧为零时完全跳过零侧列/值读取（免疫零侧 `NaN`/`Inf`）；两侧均零或 `m=0`/`n=0`/`nnz=0` 时输出 `rowOffsetsC[0..m] = indexBase` 且 `nnzC = 0`。保留显式零与数值相消坐标。
- **ATen `gamma == 0` 结构转换**：`torch.add(A, B, alpha=gamma)` 语义要求无论 $\gamma$ 是否为零均保留 $A \cup B$ 结构并集；扩展在 $\gamma = 0$ 时以全零只读代理 `valBEff` 配合 `effAlpha=1, effBeta=1` 完整执行三个 C API。
- **不支持范围**：非 CSR、转置、`FLOAT64`/`COMPLEX128`/`FP16`/`BF16`、混合精度、混合 32/64 位索引、广播、用户直接原地 `add_` 与高阶导数不在本期合同范围内（其中 `aten::add_.Tensor` 仅内部用于 Autograd `AccumulateGrad` 多路梯度累加）。

---

# 需求分析（required）

## 需求描述

基于 `cann/ops-sparse` C++ Generic API 模式与 Ascend C（`arch35` / `dav-3510` SIMT+MTE 混合管线），实现 `aclsparseSpGEAM_createDescr`、`aclsparseSpGEAM_destroyDescr`、`aclsparseSpGEAM_bufferSize`、`aclsparseSpGEAM_nnz`、`aclsparseSpGEAM`，并交付基于 `OpBuilder` + `torch.library` 的 PyTorch ATen 扩展与 FP32 一阶反向，通过官方 ATK、609 项性能倍率（`>= 0.3x GPU`）、L2 Workspace 内存门禁及 100 轮防泄漏验收。

## 需求拆解

1. **三阶段 C API 与安全状态机**：完成参数/别名/对齐/溢出/阶段迁移与 `SpGeamContractKey` 签名一致性校验，`spgeamDescr` 保持 `0 B` Device 隐藏占用。
2. **多粒度并行与极端负载覆盖**：融合微秒级单核/单 Warp 小矩阵、64B/行 hint+bitmask 无分支 UB 主力流、`COOP_TINY_ROWS` 与 `NORMAL_ROWS` 超长行协同 `Merge-Path`（覆盖 `float32`/`complex64` × `int32`/`int64` × `base 0/1` × `DEFAULT/ALG1`、空矩阵、`long_row` 至 $2^{20}$、特殊值）。
3. **严格确定性与 IEEE-754 数值**：输出列严格递增无重复；固定输入多轮逐位一致；通过 `-ffp-contract=off -fno-fast-math` 保证 FP32/C64 非 FMA 精度与特殊值规则。
4. **低工作区 L2 内存预算**：固有工作区 `useNnzPlan` 上限 `32 MiB`（实测 609 项最大仅 `1,178,752 B`），远低于 Ascend 950PR `128 MiB`（`134,217,728 B`）L2 Cache。
5. **ATen 注册与 FP32 一阶 Autograd**：原生注册 `SparseCsrPrivateUse1` + `AutogradPrivateUse1`（`with_keyset=True`），零 monkeypatch、零 SpGEAM CPU 回退；支持 CSR/values 双叶子与 dense/CSR 双上游梯度 `G`、`retain_graph`、`AccumulateGrad`、`no_grad` 推理放行、`out=` 与 `complex64` 开启梯度拒收。

---

# 详细设计（required）

## 算子分析

### 数学公式

- **C API 前向**：$C = \alpha A + \beta B \in \mathbb{K}^{m \times n}$（$\mathbb{K} \in \{\mathbb{R}_{\text{FP32}}, \mathbb{C}_{\text{C64}}\}$），第 $r$ 行输出集合：
  $$S_C(r) = \begin{cases} S_A(r) \cup S_B(r), & \alpha \neq 0 \land \beta \neq 0 \\ S_A(r), & \alpha \neq 0 \land \beta = 0 \\ S_B(r), & \alpha = 0 \land \beta \neq 0 \\ \emptyset, & \alpha = 0 \land \beta = 0 \end{cases}$$
  复数乘法显式展开：$(a_r + i a_i)(v_r + i v_i) = (a_r v_r - a_i v_i) + i(a_r v_i + a_i v_r)$。
- **ATen 前向与 FP32 一阶反向**：$C = A + \gamma B$（结构恒为 $S_A(r) \cup S_B(r)$）；对上游梯度 $G$：
  $$\frac{\partial L}{\partial A} = G, \qquad \frac{\partial L}{\partial B} = \gamma G$$
  `values` 叶子由 PyTorch `SparseCsrTensorBackward0` 根据输入稀疏坐标提取对应位置梯度（缺失坐标为 `0`）。

### 支持数据类型与形状

- 数值与 `computeType`：`ACL_FLOAT`（`float32`）、`ACL_COMPLEX64`（`complex64`，8B `SpGeamComplex64{r, i}`）。
- 索引：六数组统一 `ACL_SPARSE_INDEX_32I`（`int32`）或 `ACL_SPARSE_INDEX_64I`（`int64`），`rowOffsets` 逻辑长度 `m + 1 >= 1`，基数统一 `0` 或 `1`；所有索引与偏移计算统一基于 `TIdx` 或 `int64_t`/`uint64_t`，无 `INT64 -> INT32` 截断。
- 形状：任意 `m >= 0, n >= 0` 动态输入（实测覆盖至 $2^{20}$、奇偶素数/非对齐尺寸及单行 `long_row`），无隐式广播。

---

## 算子实现

### 实现方案

#### 3.2.0 整体执行流程

```mermaid
flowchart TD
    subgraph CAPI["Generic C API 三阶段路径 (spgeam_host.cpp + spgeam_kernel.cpp)"]
        H0["createDescr -> aclsparseSpGEAM_bufferSize"] --> H1["ValidateCommonAndBuildKey + PlanSpGeamExecution (128B对齐 & 溢出检查)"]
        H1 --> H2["调用方分配 externalBuffer 与 matC.rowOffsets[m+1]"]
        H2 --> H3["aclsparseSpGEAM_nnz (校验阶段/契约Key/设备地址/别名)"]
        H3 --> H4{"SpGeamExecRegime 路由"}
        H4 -->|"EMPTY_FILL_BASE"| K_Z["SpGeamFillBaseSimt: 全填 indexBase, nnzOut=0"]
        H4 -->|"SINGLE_SIDE"| K_S["SpGeamSingleSideNnzSimt: 仅读活跃侧 rowOffsets"]
        H4 -->|"WARP_TINY"| K_W["SpGeamWarpTinyNnzSimt: 1 Block / 32 Threads 无 SyncAll"]
        H4 -->|"COOP_TINY_ROWS"| K_C["CoopTinyNnzPhase1/2: 少行超宽 Merge-Path"]
        H4 -->|"NORMAL_UB (主力)"| K_UB["RunUbNnz: 216KB UB 批量 + 64B/row hint+bitmask 写入 wsPlanDataOff"]
        H4 -->|"NORMAL_ROWS"| K_NR["NormalNnzPhase1/2: 1 thread/row + heavy row Merge-Path"]
        K_Z --> H5["Stream 同步 + D2H 16B SpGeamDeviceResult 回填 matC->nnz"]
        K_S --> H5
        K_W --> H5
        K_C --> H5
        K_UB --> H5
        K_NR --> H5
        H5 --> H6["aclsparseSpMatGetSize -> 分配绑定 matC.colIndices/values -> aclsparseSpGEAM (异步)"]
        H6 --> H7{"Compute Kernel 消费路径"}
        H7 -->|"NORMAL_UB (hint+bitmask)"| C_UB["RunUbCompute: PreScaleUbValuesFloat(Muls) + SpGeamUbComputeMaskSimt(无分支位掩码) / Wide(Hint分割)"]
        H7 -->|"其他 Regime"| C_OT["SingleSide / WarpTiny / CoopTiny / NormalFast&Heavy 写出 col/val"]
    end

    subgraph ATEN["PyTorch ATen 分发与 Autograd (spgeam.py + csrc/spgeam.cpp)"]
        T0["torch.add(A, B, alpha=gamma) / out= / add_"] --> T1["AutogradPrivateUse1 & SparseCsrPrivateUse1 原生分发"]
        T1 --> T2{"gamma == 0?"}
        T2 -- "否" --> T3["ExecuteSpGeamArrays(alpha=1, beta=gamma) 调全3个C API"]
        T2 -- "是" --> T4["valBEff = valB * 0 + (alpha=1, beta=1) 保留 A∪B 并集"]
        T3 --> T5["返回独立 CSR Tensor C; _SpGeamAddFunction 仅存 508B 元状态"]
        T4 --> T5
        T5 --> T6["Backward: CSR(csr_clone_detached/csr_scale) 或 Dense(clone/mul)"]
    end
```

#### 3.2.1 Host 侧设计（`spgeam_common.h` + `arch35/spgeam_host.cpp`）

1. **安全状态机与契约校验**：
   - 描述符仅保留 Host 端元数据（`signature = 0x53504745`、`SpGeamStage ∈ {CREATED, BUFFER_QUERIED, NNZ_DONE, COMPUTED}`、`SpGeamContractKey`、`SpGeamWorkspaceLayout`、`boundRowPtrC`、`recordedNnzC`），通过 `g_descrRegistry` 检查防悬空/重复释放，`descriptor_device_bytes = 0`。
   - `ValidateCommonAndBuildKey` 按固定顺序校验空指针、CSR 格式、操作类型、`alg`、`computeType`、六数组索引一致、基数一致、维度溢出、`POINTER_MODE_HOST` 与 Host 标量位置（`aclrtPointerGetAttributes` 识别 Device 指针拒绝为 `NOT_SUPPORTED`）及输入设备 span 合法性（`aclrtMemGetAddressRange`）。
   - `ValidateExternalBuffer` 与 `aclsparseSpGEAM_nnz` / `aclsparseSpGEAM` 校验别名重叠、128B 内部对齐偏移与 Stage/Key 一致性。
   - **同步语义**：`_bufferSize` 纯 Host；`_nnz` 发射后内部 `aclrtSynchronizeStream(stream)` 并 D2H 16B `SpGeamDeviceResult` 更新 `matC->nnz`（空模式跳过 D2H）；`aclsparseSpGEAM` 完全异步发射。

2. **确定性 6 级执行规划（`PlanSpGeamExecution`）**：
   - 先将 `BOTH_ACTIVE` 中单侧 `nnz == 0` 自动折叠为 `ONLY_A` / `ONLY_B` / `BOTH_ZERO`，随后严格依据 `(m, n, nnzA, nnzB, effectiveMode, availCores)` 分配线程块与工作区：

| `SpGeamExecRegime` | 精确触发条件（`spgeam_common.h`） | `numBlocks` / `threadsPerCore` | 工作区与核心机制 |
|---|---|---|---|
| `EMPTY_FILL_BASE` (0) | `m == 0 \|\| n == 0 \|\| effMode == BOTH_ZERO \|\| singleNnz == 0` | `1..maxCores` / `32` or `256` | `totalQueryBytes = 0`，`SpGeamFillBaseSimt` |
| `SINGLE_SIDE` (1) | `effMode ∈ {ONLY_A, ONLY_B}` 且 `singleNnz > 0` | `work <= 256`→`(1,32)`；`<= 4096`→`(1,256)`；其余 `ceil(work/1024)` | 仅 `16B SpGeamDeviceResult` (+对齐余量)，只读活跃侧 |
| `COOP_TINY_ROWS` (2) | `BOTH_ACTIVE` 且 `m <= 8 && totalIn > 4096` | `totalIn <= 8192`→`1`，否则 `ceil(totalIn/1024)` / `256` | 跨核 `Merge-Path` 对角切分，消除极少行超长尾倾斜 |
| `WARP_TINY` (3) | `BOTH_ACTIVE` 且 `m <= 32 && totalIn <= 32` | `1` / `32`（单 Warp） | 单 Warp 寄存器洗牌前缀和，零 `SyncAll` 与极低发射延迟 |
| `NORMAL_UB` (5) | `BOTH_ACTIVE` 且 `(totalIn >= m * 6 \|\| m <= 500000)` | `(m<=32 && totalIn<=4096) \|\| (m<=128 && totalIn<=1024)`→`1`，否则 `ceil(m/8)` / `256`（UB 内 SIMT 用 `512` 线程） | **主力融合路径**：`kUbPoolBytes = 221184U` (`216 KiB` 动态 UB)，`m <= 500000` 分配 `64 B/row` hint+bitmask 区（`wsPlanDataOff`，最大 `~30.5 MiB`） |
| `NORMAL_ROWS` (4) | `BOTH_ACTIVE` 且 `m > 500000 && totalIn < m * 6` | `1` 或 `ceil(m/16)` / `32..256` | 超大规模极稀疏回退路径：`1 thread/row` + ballot 重行 `Merge-Path` |

3. **L2 Cache 工作区预算与防溢出**：
   - 全部区域偏移经 `AppendAlignedRegion` 做无符号乘法/加法溢出检查与 `AlignUp128` 对齐；`totalQueryBytes = alignedBytes + 128U`。
   - 最大工作区出现在开启 hint 的 `NORMAL_UB` 边界（`16 * m * 4 B`，`m <= 500000` 上限 `< 32 MiB`）。在官方 609 项性能/内存清单中，最大 `workspace_allocation_bytes` 仅为 **`1,178,752 B`（1.12 MiB）**（`P-003`，`m=16384`），仅为 Ascend 950PR 实测 L2 Cache 容量 `134,217,728 B`（`128 MiB`）的 **`0.878%`**，且 `descriptor_device_bytes = 0 B`、`other_native_device_bytes = 0 B`。

#### 3.2.2 Kernel 侧设计（`arch35/spgeam_kernel.cpp`）

1. **`NORMAL_UB` Hint + 无分支 Bitmask 双阶段协同**：
   - **NNZ 阶段（`RunUbNnz` + `SpGeamUbNnzHintBatchSimt`）**：按 216 KiB 动态 UB 容量（`CalcUbNnzLayout` 二分自适应 batch 行数，优先 64 行对齐，单行超 UB 上限自动降级 `SpGeamSingleRowNnzFallbackSimt`）通过 `CopyGmToUbBytes` 将 `rowOffsetsA/B` 与 `colIndicesA/B` 批量搬入 UB；由 8-lane 子组协同完成每行去重并输出 `wsPlanDataOff`（每行 `16 × uint32_t = 64 B`，分成 8 对 `(h, m)` 槽位）：
     - 若局部段总长 `lLenA + lLenB <= 128`：槽位编码精确起始坐标 `(i, j, outPos)` 及 16-bit 双源推进位掩码 `mA[15:0] | mB[31:16]`；
     - 若更宽行：编码 8 个 `Merge-Path` 对角分割起点 `(iStart, outPos)`供 Compute 复用。
   - **Compute 阶段（`RunUbCompute`）**：
     - 对 `float32` 先通过 Vector 引擎调用 `PreScaleUbValuesFloat`（`AscendC::Muls` + `PipeBarrier<PIPE_ALL>`）在 UB 内对 `valA`/`valB` 做向量预缩放，将复杂缩放移出 SIMT 归并循环；
     - 短行进入 `SpGeamUbComputeMaskSimt`：完全消除比较分支与条件跳转，仅执行单循环位掩码消费：
       ```cpp
       while ((mA | mB) != 0U) {
           const uint32_t tA = mA & 1U;
           const uint32_t tB = mB & 1U;
           colCOut[outPos] = (tA != 0U) ? colA[i] : colB[j];
           ...
           i += tA; j += tB; ++outPos; mA >>= 1U; mB >>= 1U;
       }
       ```
     - 宽行由 `SpGeamUbComputeHintWideSimt` 读取 hint 中的对角边界并按 `A <= B` 契约直接输出，最后 `CopyUbToGmBytes` 连续 MTE3 刷出。
2. **多 Regime 全覆盖与数值严格性**：`COOP_TINY_ROWS` 与 `NORMAL_ROWS` heavy row 使用 `MergePathPartition` / `MergePathCountSegment` / `MergePathEmitSegment` 对角二分避免长尾核心闲置；`arch35` 源码启用 `-ffp-contract=off -fno-fast-math` 保证 IEEE-754 非融合乘加语义。

#### 3.2.3 PyTorch ATen 扩展与 FP32 一阶 Autograd（`sparse/spgeam/torch_extension/`）

1. **构建与无 `ninja` 离线回退（`spgeam.py`）**：
   - `SpGeamOpBuilder` 支持自动探测 `OPS_SPARSE_LIB_DIR` / `LD_LIBRARY_PATH` / `/root/work/ops-sparse/build_out/lib64` 中的 `libops_sparse.so`；当环境缺少 `ninja` 时自动使用基于源与动态库 SHA256 `.stamp` 的 `g++` 直接编译回退并注入 `-Wl,-rpath`。
2. **原生分发注册（零 monkeypatch，零 SpGEAM CPU 回退）**：
   - `register_aten_spgeam()` 在 `aten` 库幂等注册：
     - `SparseCsrPrivateUse1`：`add.out` (`_spgeam_add_out_impl`)、`add.Tensor` (`_spgeam_add_impl`)、`add_.Tensor` (`_spgeam_add_inplace_impl`，专为 Autograd `AccumulateGrad` 对 CSR 叶子多次累加梯度服务，避免 `torch_npu` 默认回退到触发别名检查的 `add.out(self, other, out=self)`）；
     - `AutogradPrivateUse1`（`with_keyset=True`）：`add.Tensor` (`_autograd_add_tensor`) 与 `add.out` (`_autograd_add_out`)，非稀疏输入立即 `redispatch` 回 `AutogradOther`。
   - `get_dispatch_counters()` 读取 `csrc/spgeam.cpp` 中原子计数器（`g_cnt_buffer_size`, `g_cnt_nnz`, `g_cnt_compute`），确保每路 `torch.add` 真实调用全部 3 个 C API。
3. **语义与 Autograd 状态**：
   - `ExecuteSpGeamArrays` 在 `gamma == 0` 时创建 `valBEff = valB.mul(0.0).contiguous()`，调用 `(alpha=1, beta=1)` 的三阶段 C API 完整保留 $A \cup B$ 结构并集；
   - `_SpGeamAddFunction.forward` 仅在 `ctx` 中保存 `(need_a, need_b, gamma)`（**`508 B` 非输出状态，`saved_ctx_dense_bytes = 0`**），不缓存输入values或稠密副本；
   - `backward`：CSR 上游调用 `csr_clone_detached(G)` 与 `csr_scale(G, ctx.gamma)`（纯设备端操作），Dense 上游直接返回 `G.clone()` / `G.mul(ctx.gamma)`（`values` 叶子由 PyTorch 内置 `SparseCsrTensorBackward0` 按 CSR 坐标抽取）；
   - 开启梯度下对 `complex64` `requires_grad=True` 报错 `SPGEAM_ATEN_INVALID_PARAMETER: complex64 autograd is not supported; forward-only`；对 `out=` 含 `requires_grad=True` 或底层 storage 重叠均明确拒绝；`torch.no_grad()` 下允许带 `requires_grad=True` 的输入正常推理执行 `functional` 与 `out=`。

## 支持硬件

| 芯片版本 | 架构目录 | 状态 | 说明 |
| --- | --- | :---: | --- |
| Ascend 950PR (`Ascend950PR_9579`) | `arch35` / `dav-3510` | **已完整实测通过** | C++ UT、C API 200+800、ATen 4×(200/800)+契约、609 项 msprof 性能与 L2 内存、ATen 训练与 100 轮回收全通过 |
| Ascend 950DT | `arch35` / `dav-3510` | **待 950DT 实机独立验收** | 共用 `arch35` 源码（`PlanSpGeamExecution` 动态查询 `GetAivCoreCount()`），待获取 950DT 环境后按相同流水复跑签出 |
| Atlas A2 / A3 | `arch22` | 不涉及 | 本期任务书仅交付 Ascend 950 平台 |

## 算子约束限制

1. 仅支持 `ACL_SPARSE_FORMAT_CSR` 与 `ACL_SPARSE_OP_NON_TRANSPOSE`；输入每行列索引须严格递增无重复。
2. 仅支持 `ACL_FLOAT` / `ACL_COMPLEX64`（与 `computeType` 一致）及统一 `INT32` / `INT64` 索引；不支持混合精度/混合索引。
3. C API 标量 `alpha` / `beta` 仅支持 Host 内存地址；矩阵与 `externalBuffer` 位于 Device；`matC` 禁止与 `matA`/`matB`/`externalBuffer` 别名。
4. ATen 仅支持同 NPU、同 shape、base=0 CSR 张量，`complex64` 不支持反向，`out=` 不支持 autograd 或存储别名，不支持广播与高阶导数。

---

# 可维可测分析

## 精度标准/性能标准

| 验收维度 | 验收标准 | Ascend 950PR 实测结论 |
| --- | --- | --- |
| **结构精度（C API & ATen）** | `nnzC`、`rowOffsets`、`colIndices` 与 CPU float64/complex128 Golden 100% 逐元素一致 | **PASS**（C++ UT 6/6 + ATK 200+800 + ATen fwd 200+800 + bwd 200+800 全零差） |
| **数值精度（混合容差）** | 常规有限值 `atol=rtol=2^-13`，匹配比例 $\ge 0.99$ 且 $\max |\Delta| \le \max(10^{-2}, 32 \cdot \text{ULP}(g_{\text{low}}))$；特殊值逐点 `NaN/±Inf` 与有限混合容差 | **PASS**：C API fixed 200（有限 `184/184` + 特殊 `16/16`）& acceptance 800（有限 `776/776` + 特殊 `24/24`）**100.0% 通过（failed=0）** |
| **C API 性能（609 组）** | 203 例 × 3 范围（`nnz/compute/combined`），预热 $\ge 10$、采样 $\ge 30$，**逐例** `GPU Kernel 中位数 / NPU Kernel 中位数 >= 0.3` | **609/609 PASS**（`FAIL=0`，全 609 项最低倍率 **`0.3264`** [`P-003 compute`]，中位倍率 `0.6603`，最高倍率 `9.5133` [`E-185 nnz`]） |
| **内存与 L2 Gate（609 组）** | 固有工作区 + 描述符隐式设备内存 + 其他 native 暂存 $\le$ 目标 950 硬件实测 L2 Cache 容量；100 轮无泄漏 | **609/609 PASS**（`l2_branch=609/609`，最大实测工作区 `1,178,752 B` $\le$ 950PR L2 `134,217,728 B`，`descriptor_device=0 B`，C++/ATen 100 轮零泄漏） |

## 实测环境与全量验证结果（Ascend 950PR）

> **待补齐声明**：以下所有实测数值均采集自 **Ascend 950PR（`Ascend950PR_9579`）**；**Ascend 950DT 独立验收将在获取 950DT 硬件后单独执行并补充，本文档不以 950PR 数据代替 950DT。**

### 1. 实测软硬件环境清单

| 类别 | Ascend 950PR 实测环境明细 |
| --- | --- |
| **NPU 型号与内存** | `Ascend950PR`（`Ascend950PR_9579`，`arch35` / `dav-3510`），HBM `132,238,016,512 B`（`npu-smi`: `131072 MB`），L2 Cache `134,217,728 B`（`128 MiB`） |
| **CANN / 驱动** | CANN `9.2.2`（`timestamp=20261118_170919286`，Toolkit `msprof prof_version=2.0`），Driver `25.7.rc1.10`（`Innerversion=V100R001C10SPC110B220`） |
| **编译器 / 构建工具** | `g++ (GCC) 12.3.1 (openEuler 12.3.1-110.oe2403sp4)`、`ccec` (`clang version 15.0.5`)、`cmake 3.31.12` |
| **Python / Torch 栈** | Python `3.11.6`，`torch 2.10.0+cpu`，`torch_npu 2.10.0.post7`，`numpy 1.26.4`，`PyYAML 6.0.4`，`openpyxl` |
| **代码与测试基线** | `ops-sparse` 基线 `6ca310f`（wheel `cann_ops_sparse-0.1.0-py3-none-any.whl`），官方 ATK，测试工程提交 `ea0b350d38ee` |
| **GPU 对比基线** | 随任务包 `gpu_performance_SpGeam.csv`（cuSPARSE Generic SpGEAM 203×3=609 项 NCU/Event 基线） |

### 2. 功能与精度验证汇总

| 测试套件 | 用例规模 / 配置 | 实测结果 | 证据摘要 |
| --- | --- | --- | --- |
| **C++ UT/ST (`spgeam_test`)** | 6 组 GTest（句柄/描述符/非法枚举/全类型与基数/空矩阵与零侧 NaN 隔离/长行 Merge-Path/逐位确定性与别名/100 轮泄漏） | **6/6 PASS**（kernel suite `76 ms`，总耗时 `7881 ms`） | `[ PASSED ] 6 tests`（见 `2.2 精度自验证日志.log`） |
| **C API 官方 ATK（published）** | `accuracy_fixed_200.json`（含 `OSS-001/002/003` ×2 + 16 特殊值） | **200/200 PASS**（`failed=0`；`summarize_accuracy.py`: 有限 `184/184` + 特殊 `16/16`） | `accuracy_fixed_200_reports_2026-12-03-21-19-21.json` |
| **C API 官方 ATK（acceptance）** | `all_accuracy.json`（独立种子 800 条，含代表性 6 条 + 24 特殊值） | **800/800 PASS**（`failed=0`；`summarize_accuracy.py`: 有限 `776/776` + 特殊 `24/24`） | `all_accuracy_reports_2026-12-03-21-22-16.json` |
| **ATen 官方 ATK 前向** | `aten_forward`（200 条）+ `aten_forward_acceptance`（800 条） | **200/200 PASS** + **800/800 PASS**（`failed=0`） | 官方 `.xlsx` 与 `atk.log` |
| **ATen 官方 ATK FP32 反向** | `aten_backward`（200 条）+ `aten_backward_acceptance`（800 条） | **200/200 PASS** + **800/800 PASS**（`failed=0`） | 覆盖 A/B 单独与联合求导、CSR/values 叶子、CSR/dense G、显式零 |
| **ATen 契约专项 (`check_aten_contract.py`)** | `SparseCsrPrivateUse1` 分发、原子 C API 计数、累加/`retain_graph`、`out=`/`complex64` 拒收、`no_grad` | **全项 PASS** | 真实原子计数每调严格 `(+1,+1,+1)`，无 CPU fallback（`aten_contract.json`） |

### 3. C API 性能与 L2 内存实测汇总（609 组 `msprof` + `evaluate.py`）

全量 203 用例 × 3 范围原始 `msprof` 含精确对齐的 **`41,209` 条设备 Kernel 记录**（`24,766` 条 `spgeam_nnz_kernel` + `16,443` 条 `spgeam_compute_kernel`），规范化为 `24,360` 条测量行；`evaluate.py` 核验 **609/609 PASS**（`MIN_RATIO = 0.3264 >= 0.300`）。主性能用例详情（时间单位 `μs`）：

| 用例 (`m×n`, width) | 范围 | GPU Kernel | NPU Kernel (`msprof`) | 倍率 (`GPU/NPU`) | GPU Event | NPU Event | Device IO (B) | NPU Workspace (B) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `P-001` (`4096×4096`, w=16) | `nnz` | 5.696 | **12.307** | **0.4628** | 41.664 | 58.623 | 1,654,796 | 392,320 |
| `P-001` (`4096×4096`, w=16) | `compute` | 2.624 | **6.275** | **0.4182** | 15.152 | 25.369 | 1,654,796 | 392,320 |
| `P-001` (`4096×4096`, w=16) | `combined` | 8.192 | **18.612** | **0.4401** | 53.824 | 71.452 | 1,654,796 | 392,320 |
| `P-002` (`8192×8192`, w=32) | `nnz` | 6.656 | **14.499** | **0.4591** | 53.632 | 63.010 | 6,455,308 | 654,464 |
| `P-002` (`8192×8192`, w=32) | `compute` | 4.192 | **9.054** | **0.4630** | 18.256 | 28.321 | 6,455,308 | 654,464 |
| `P-002` (`8192×8192`, w=32) | `combined` | 10.848 | **23.713** | **0.4575** | 65.792 | 75.515 | 6,455,308 | 654,464 |
| `P-003` (`16384×16384`, w=64) | `nnz` | 9.984 | **24.482** | **0.4078** | 53.584 | 68.974 | 25,493,516 | **1,178,752** |
| `P-003` (`16384×16384`, w=64) | `compute` | 9.057 | **27.745** | **0.3264** | 21.616 | 35.405 | 25,493,516 | **1,178,752** |
| `P-003` (`16384×16384`, w=64) | `combined` | 19.025 | **52.203** | **0.3644** | 69.952 | 90.912 | 25,493,516 | **1,178,752** |

### 4. ATen 前向 / FP32 反向 / 训练性能、内存与 100 轮回收（`aten_perf_mem_report.json`）

按 `warmup=10`, `repeat=30` 采集 `P-001..P-003` ATen 前向、FP32 反向与完整训练步实测：

- **ATen 前向（`torch.no_grad()`，含 3 个 C API 与 CSR tensor 构造）**：
  - `P-001` (`float32`): Kernel `18.569 μs` (`12.572 + 5.901`)，Event `110.604 μs`，Host `153.486 μs`；`complex64`: Kernel `18.633 μs`，Event `100.922 μs`，Host `139.024 μs`。
  - `P-002` (`float32`): Kernel `23.760 μs` (`14.687 + 9.041`)，Event `101.640 μs`，Host `140.711 μs`；`complex64`: Kernel `27.168 μs`，Event `106.817 μs`，Host `146.635 μs`。
  - `P-003` (`float32`): Kernel `51.680 μs` (`24.120 + 27.510`)，Event `116.303 μs`，Host `156.269 μs`；`complex64`: Kernel `74.480 μs`，Event `138.382 μs`，Host `174.447 μs`。
- **FP32 训练（前向保存仅 `508 B` 非输出状态，`saved_ctx_dense_bytes = 0 B`）**：
  - `P-001 (csr, csr)`: `fwd_event=116.151 μs`，`bwd_event=164.185 μs`（Kernel `2.238 μs`，`aclnnMuls_MulAiCore_Mul`），`step_event=303.246 μs`（Kernel `20.916 μs`：3 kernels/step），`step_peak_alloc=20.43 MB`。
  - `P-001 (csr, dense)`: `fwd_event=124.295 μs`，`bwd_event=346.753 μs`，`step_event=473.225 μs`，声明式稠密上游 IO `67.11 MB`。
  - `P-002 (csr, csr)` / `P-003 (csr, csr)`: `step_event=311.696 / 323.011 μs`，`step_peak_alloc=30.90 / 72.29 MB`。
  - `P-001 (values, csr / dense)`：前向由本扩展执行且 `saved_state=508 B`；PyTorch 内置 `SparseCsrTensorBackward0` 在将 CSR 梯度回传至 `values` 叶子时内部调用 `aten::_convert_indices_from_csr_to_coo.out` / `_coo_to_csr.out`（触发 `VariableFallbackKernel` 并带来 `~507–639 MB` 瞬时峰值），属框架内建节点行为而非 SpGEAM 前向分配（详情见 `3.1 / 4.1 自验证报告`）。
- **100 轮多路径恢复验证（覆盖正常反向、`retain_graph=True` 重复反传累加释放、`out=` 梯度拒收、`complex64` 梯度拒收）**：
  - 2 轮全路径预热后运行 100 轮：`alloc_before = alloc_after = 3,804,160 B`（`delta_alloc_bytes = 0`），`reserved_before = reserved_after = 29,360,128 B`（`delta_reserved_bytes = 0`），`pass = true`。

## 兼容性分析

- `include/cann_ops_sparse.h` 仅以增量形式追加 `aclsparseSpGEAMAlg_t`、`aclsparseSpGEAMDescr_t` 及 5 个 Generic 接口声明，复用既有 `aclsparseHandle_t`、`aclsparseSpMatDescr_t` 等基础设施，不改变既有接口 ABI。
- PyTorch 扩展仅在 `SparseCsrPrivateUse1` 与 `AutogradPrivateUse1`（稀疏分支）挂载 `add`，所有 `strided` 稠密张量通过 `redispatch` 透传 `AutogradOther`，不破坏既有稠密或其余稀疏算子行为。
