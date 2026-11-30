# 设计文档头信息

| 项目 | 内容 |
| --- | --- |
| 任务名称 | 202611社区任务-aclblasChemv算子开发（A2/A3） |
| 提交团队 | Eason_Cat |
| 任务讨论 | 社区任务 aclblasChemv（A2/A3）（以官方讨论帖/任务书为准） |
| 适配硬件 | Atlas A2/A3，`arch22` / DAV_2201；首要验证 `ascend910b3` |
| CANN 版本 | 9.1.0 |
| 相关代码仓 | `cann/ops-blas` |
| 代码目标目录 | `blas/hemv/arch22/`（新增 `chemv_*`，与实数 `ssymv`/`chemv` 族并存） |
| 测试目标目录 | `test/hemv/chemv/arch22/` |
| 文档状态 | 设计文档提交（按检视补全需求分析等） |

# 需求背景（required）

## 需求来源

2026 年 11 月 CANN 社区任务「aclblasChemv算子开发（A2/A3）」。在 `ops-blas` 为 Atlas A2/A3 补齐单精度复数 Hermitian **满阵（带 lda）** 矩阵-向量乘 `aclblasChemv`。

语义裁决顺序：

1. cuBLAS `cublasChemv`；
2. Netlib / CBLAS `cblas_chemv`；
3. 仓内 arch35 既有 `chemv`（若存在，仅参考 Host/语义；含 SIMT 则不可搬）；
4. 仓内 arch22 实数对称 `ssymv` / packed `chpmv`（A2 可落地 Ascend C 写法）。

## 背景介绍

### 算子语义

```text
y := alpha * A * x + beta * y
```

`A` 为阶 `n` 的 Hermitian 矩阵，以列主序满阵存储，leading dimension `lda ≥ n`；仅引用 `uplo` 指定三角，对角虚部按 Hermitian 视为 0。`alpha`/`beta` 为 Host `aclblasComplex*`；`A`/`x`/`y` 为 Device。

接口形态（与 BLAS 惯例一致，以仓内声明为准）：

```cpp
aclblasStatus_t aclblasChemv(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n,
    const aclblasComplex* alpha, const aclblasComplex* A, int lda,
    const aclblasComplex* x, int incx,
    const aclblasComplex* beta, aclblasComplex* y, int incy);
```

### 现状分析

| 路径 | 状态 |
| --- | --- |
| 公共声明 | 以 `cann_ops_blas.h` 为准 |
| arch35 | 若已实现且含 SIMT → **禁止**原样拷到 arch22 |
| arch22 | 需新增；可对照 `ssymv`/`chpmv` 的 TPipe + DataCopy 模式 |

与 `chpmv` 差异：Chemv 是 **满阵 + lda**，不是 packed；索引为 `A[i + j*lda]`（按 uplo 取三角并共轭补全）。

# 需求分析（required）

## 需求描述

在 `blas/hemv/arch22/` 用 Ascend C kernel 直调实现 `aclblasChemv`；handle 绑定 stream；不新增私有平行接口；禁止 SIMT/Te。

## 需求拆解

1. **功能**：`UPPER`/`LOWER`；任意非零 `incx/incy`（含负步长）；`lda ≥ max(1,n)`；`n=0` quick-return；`alpha/beta` 特殊组合 no-op / 仅缩放 y（对齐 cuBLAS）。
2. **精度**：任务 CSV；golden = CBLAS `chemv`；对角虚部不参与。
3. **性能**：PF 子集；`msprof op` kernel-only；门槛按任务书（常 ≥0.8×GPU）。
4. **异常**：空 handle / 非法 uplo / 零步长 / 空指针 / 非法 lda 返回对应状态码。
5. **工程**：`build.sh --ops=chemv --soc=ascend910b3 --run`；ST 仅含本算子交付文件。

## 非功能需求

- 确定性与可复现 ST。
- 动态核数，禁止写死 coreNum。
- UB 预算随 `n` 自适应，避免超限。

## 验收映射

| 需求 | 验证 |
| --- | --- |
| 语义正确 | ACC 全量 vs CBLAS |
| 步长/三角 | 专项 CSV |
| 性能 | PF + msprof |
| 负面 | ED 用例期望错误码 |

# 算子分析（required）

## 计算特征

- Level-2：`O(n²)` 复乘加；访存带宽敏感。
- Hermitian：读三角 + 共轭对称补全，对角只用实部。
- 步长：`inc≠1` 时 x/y 需 pack/scatter，避免核内标量 GM 乱跳成为主路径瓶颈。

## 数据流

1. 可选：把 x（及需要时的 y）按逻辑序 pack 进 UB；
2. 按行/列 tile 搬 A 的三角块；
3. 累加 `y_i`；
4. 再乘 beta/alpha 融合并 scatter 回 y。

## 与 Chpmv/Ssymv 对比

| 算子 | 存储 | 索引 |
| --- | --- | --- |
| Chemv | 满阵 lda | `j*lda + i` |
| Chpmv | packed | `i + j*(j+1)/2` 类闭式 |
| Ssymv | 满阵实数 | 无共轭 |

# Host / Tiling 设计（required）

## Host

校验顺序建议对齐 cuBLAS/Chemv 族：handle → `n<0` → uplo → lda → incx/incy → 指针 → `n==0` QR → alpha/beta 特殊 QR。非法 uplo → `INVALID_ENUM`。

查询 AICore/AIV 数；填充 TilingData；按 unit-stride / 非 unit 选择 kernel 或 pack 模式。

## TilingData（草案）

```cpp
struct ChemvTilingData {
    uint32_t n;
    uint32_t uplo;      // UPPER/LOWER
    uint32_t lda;
    float alphaReal, alphaImag;
    float betaReal, betaImag;
    int32_t incx, incy;
    int64_t xStart, yStart; // 负步长物理起点
    uint32_t useCoreNum;
    uint32_t rowTile;
    uint32_t packMode;  // 0: unit 1: gather
};
```

## 多核切分

按输出向量行区间 `[rowStart, rowEnd)` 切分；每核负责若干行与 A 的对应三角访问。尾行归最后一个核。动态 `useCoreNum = min(avail, ceil(n/rowTile))`。

# Kernel 设计（required）

## 主路径（unit stride）

1. `TPipe` 本地；双缓冲搬 x 全向量或分段；
2. 按行 tile 搬 A 列段；
3. 复数乘加：`acc += Aij * x_j`，对称位置用 `conj(Aji)`；
4. `y = alpha * acc + beta * y`；
5. DataCopy 写回。

## 非 unit stride

先 pack x 到 UB 连续缓冲；计算后 scatter 到 y 物理地址；负步长用 `xStart/yStart`。

## 禁止项

- 禁止 arch35 SIMT 逐元素 GM 写。
- 禁止 Host 嵌套循环算完整 Chemv 冒充 device 实现。

# 硬件与约束（required）

| 项 | 约束 |
| --- | --- |
| SoC | Atlas A2/A3（arch22） |
| 模型 | Ascend C 直调 |
| 标量指针 | alpha/beta 仅 Host |
| 步长 | 拒绝 0 与 `INT_MIN` |
| UB | rowTile 按 UB 反推，保证 2 缓冲可驻留 |

# 可维可测（required）

## 测试分层

| 级别 | 内容 |
| --- | --- |
| L0 | n 小、UPPER/LOWER、alpha/beta 边界 |
| INC | ±1/±2/±3 与抽样大步长 |
| ACC | 任务书精度全集 |
| PF | 性能子集 + GPU baseline |
| ED | 非法参数负向 |

## Golden / 工具

- Golden：`cblas_chemv`；
- `bash build.sh --ops=chemv --soc=ascend910b3 --run`；
- 性能：`msprof op`，字段对齐任务书。

## 可观测性

失败返回码可区分；ST 打印 case_name、uplo、n、inc、最大误差。

# 风险

1. 共轭对称补全与对角实部口径写错。  
2. 大 `lda` 导致搬移浪费——tile 按列连续优先。  
3. 与 Chpmv 行为不一致引发同族分裂——共享校验单测表。
