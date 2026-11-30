# 设计文档头信息

| 项目 | 内容 |
| --- | --- |
| 任务名称 | 202611社区任务-gemm类3个算子开发（A2/A3） |
| 提交团队 | Eason_Cat |
| 任务讨论 | [ops-blas discussions #92](https://gitcode.com/cann/ops-blas/discussions/92) |
| 适配硬件 | Atlas A2/A3，`arch22` / DAV_2201；首要验证 `ascend910b3` |
| CANN 版本 | 9.1.0 |
| 相关代码仓 | `cann/ops-blas` |
| 代码目标目录 | `blas/gemm/arch22/`（新增/补齐 `sgemm_*` / `cgemm_*` / `hgemm_*` 分派与实现） |
| 测试目标目录 | `test/gemm/sgemm/arch22/`、`test/gemm/cgemm/arch22/`、`test/gemm/hgemm/arch22/` |
| 文档状态 | 设计文档提交（按检视补全） |

# 需求背景（required）

## 需求来源

2026 年 11 月 CANN 社区任务「gemm类3个算子开发（A2/A3）」。在 `ops-blas` 为 Atlas A2/A3 补齐 Level-3 GEMM 三接口：

1. `aclblasSgemm`（FP32）
2. `aclblasCgemm`（COMPLEX64）
3. `aclblasHgemm`（FP16）

语义裁决顺序：

1. cuBLAS `cublasSgemm` / `cublasCgemm` / `cublasHgemm`；
2. Netlib / CBLAS 对应接口；
3. 仓内 arch35 既有实现（仅作语义与 Host 校验参考）；
4. 仓内 arch22 已有 Matmul/GEMM 兄弟算子的 Ascend C 直调写法（可落地骨架）。

## 背景介绍

### 算子语义

统一公式：

```text
C := alpha * op(A) * op(B) + beta * C
```

其中 `op ∈ {N, T, C}`（实数接口无共轭转置时 `C` 退化为 `T` 语义或按任务书枚举约束）。列主序；`alpha`/`beta` 为 Host 标量指针；`A`/`B`/`C` 为 Device 矩阵。

### 现状分析

| 路径 | 状态 |
| --- | --- |
| 公共声明 | `include/cann_ops_blas.h` 已有或按任务书补齐 |
| arch35 | 可能已有；若含 SIMT/Te **不可照搬到 arch22** |
| arch22 | 需补齐三 dtype 的直调路径与 ST |

**关键约束**：A2/A3 禁止 SIMT / Te；Host 校验与 quick-return 对齐 cuBLAS；精度 ACC、性能 PF 按任务书（kernel ≥0.8×GPU 若要求）。

# 需求分析（required）

## 需求描述

在 `blas/gemm/arch22/` 用 Ascend C kernel 直调实现上述三个 GEMM 接口；handle 绑定 stream 异步下发；不新增私有平行 ABI；三算子共用 tiling/分派框架，按 dtype 特化 kernel。

## 需求拆解

1. **功能**：覆盖 `transa/transb` 合法枚举、任意合法 `m/n/k/lda/ldb/ldc`、`alpha/beta` Host 标量、`m/n/k=0` quick-return。
2. **精度**：CSV + GTest；golden 走 CBLAS/OpenBLAS；复数按实虚分别比对。
3. **性能**：任务书 PF 子集；`msprof op` kernel-only 对照 GPU baseline。
4. **工程**：与仓内 `build.sh --ops=... --soc=...` / ST 框架一致；三算子可独立编译跑测。
5. **负面**：非法枚举/空指针/负维度返回对应状态码。

## 非功能需求

- 确定性：同输入多次结果一致。
- 可维可测：日志可定位 tiling 路径；ST 用例可按 CSV 过滤。
- 资源：UB/L1/L0 预算在 arch22 合法范围内，动态核数。

# 算子分析（required）

## 计算特征

- Level-3，算力密度高，适合 Cube/Matmul 主路径。
- FP16（Hgemm）需注意累加精度与任务书 dtype 约定。
- Cgemm 为复数：可走实虚拆分 + 两次/四次实 GEMM 组合，或专用复数 Matmul（以仓内可复用 API 为准），**不得**用未声明的 3m/4m 路径冒充验收除非任务书允许。

## 数据流

1. Host 解引用 alpha/beta，填充 TilingData；
2. Kernel 按 tile 从 GM 搬 A/B/C 到 L1/UB；
3. Cube/Vector 完成 `op(A)*op(B)` 与 `beta*C` 融合；
4. 写回 C。

## 关键边界

- 小 `k` / 小 `m,n`：可能走 Vector 回退或小核路径。
- 转置/共轭：在 GM→L1 搬运或 Matmul API 的 layout/transpose 标志中消化。
- 非连续：本接口以 lda/ldb/ldc 描述，不额外支持任意 view。

# Host / Tiling 设计（required）

## Host

1. 校验顺序对齐 cuBLAS：handle → 维度非负 → 枚举 → 指针 → quick-return（`m/n/k==0` 或 alpha/beta 特殊组合按任务书）。
2. 查询可用 AIV/AICore 数，写入 `useCoreNum`。
3. 按 dtype 选择 kernel entry；同一套 tiling 字段，dtype 特化块大小。

## TilingData（草案）

```cpp
struct Gemm3TilingData {
    uint32_t m, n, k;
    uint32_t transa, transb;
    uint32_t lda, ldb, ldc;
    float alphaReal, alphaImag; // H/S 仅用 real；C 用 real/imag
    float betaReal, betaImag;
    uint32_t dtype;             // 0:S 1:C 2:H
    uint32_t useCoreNum;
    uint32_t blockM, blockN, blockK;
    uint32_t mBlocks, nBlocks;
};
```

## 多核切分

优先按 `m×n` 输出块二维切分；尾块单独处理。`k` 方向在核内循环累加。核数动态，避免写死。

# Kernel 设计（required）

## 主路径

1. `TPipe` 本地初始化；双缓冲搬入 A/B tile。
2. 调用仓内可用 Matmul/Cube API 完成 `op(A)*op(B)`。
3. 与 `beta*C` 融合写回（`beta==0` 可跳过读 C；`beta==1` 可走累加）。
4. FP16：按任务书决定累加 dtype（FP16/FP32 累加）。
5. COMPLEX64：实虚平面分离或复数 API；共轭转置时对虚部取反。

## 禁止项

- 禁止 arch35 SIMT/`__simt_callee__` 原样迁移。
- 禁止 host 侧大循环逐元素算完整 GEMM。

## 与现有实现关系

复用 arch22 已有 GEMM/Matmul 工具函数与 tiling 经验；三算子共享 host 模板，kernel 按 dtype 实例化。

# 硬件与约束（required）

| 项 | 约束 |
| --- | --- |
| SoC | Atlas A2/A3（arch22） |
| 编程模型 | Ascend C 直调，handle+stream |
| 内存 | UB/L1 预算按块大小自适应；禁止超 UB |
| 指针模式 | alpha/beta：Host；矩阵：Device |
| 确定性 | 同输入多次 bit-stable（在任务书允许误差内） |

# 可维可测（required）

## 测试分层

| 级别 | 内容 |
| --- | --- |
| L0/L1 | 小尺寸、单位转置、alpha/beta 边界 |
| ACC | 任务书精度全集（建议 ≥1000） |
| PF | 性能子集对照 GPU baseline |
| 负向 | 非法枚举、空指针、负维度 |

## Golden / 工具

- Golden：CBLAS `sgemm`/`cgemm`；Hgemm 按任务书（可 FP32 提升再收窄）。
- 跑测：`bash build.sh --ops=<op> --soc=ascend910b3 --run`。
- 性能：`msprof op`，warmup/有效采样按任务书。

## 可观测性

Host 失败返回明确状态码；可选 debug 打印 tiling 摘要（默认关闭）。ST 失败打印 case_name 与最大误差。

# 风险

1. Cgemm 共轭转置与实虚拆分易错。  
2. Hgemm 累加精度与 GPU 基线不一致。  
3. 三算子并行开发时 tiling 参数互相污染——用 dtype 字段严格分流。
