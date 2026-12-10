# aclblasCtrttp 算子设计文档（arch22 / Atlas A2·A3）

## 1 需求背景

### 1.1 需求来源

CANN 社区任务——`aclblasCtrttp 算子开发（A2/A3）`，要求在 `ops-blas` 开源仓补齐
`aclblasCtrttp` 的 arch22（Atlas A2/A3，910B3）实现与测试，验收通过后合入。

### 1.2 背景介绍

`Ctrttp` 是 BLAS/LAPACK 的格式转换例程（LAPACK `ctrttp`，cuBLAS `cublasCtrttp`）：
把带前导维度的列主序常规三角矩阵 A（`lda × n`）中 `uplo` 指定的一半三角，压缩成
列主序、无间隙的一维数组 AP（长度 `n(n+1)/2`）。

仓内现状：

| 位置 | 内容 | 状态 |
| --- | --- | --- |
| `blas/trttp/arch35/` | `aclblasStrttp`（实数）、`aclblasCtrttp`（复数） | 已有，950PR |
| `blas/trttp/arch22/` | `aclblasStrttp`（实数） | 已有，A2/A3 |
| `blas/trttp/arch22/` | `aclblasCtrttp`（复数） | **本任务补齐** |

公开声明 `include/cann_ops_blas.h` 中 `aclblasCtrttp` 已存在，本任务不新增、不修改声明。

## 2 需求分析

### 2.1 算子功能

```
AP_out[ j*(j+1)/2 + i ]     = A[i][j]   (uplo = UPPER, 0 <= i <= j <= n-1)
AP_out[ i + j*(2n-j-1)/2 ]  = A[i][j]   (uplo = LOWER, 0 <= j <= i <= n-1)
```

要求：

- 只读 A 的 `uplo` 三角；另一三角与 `lda` padding 行不访问、不改写；
- AP 的 `n(n+1)/2` 个元素全部写入，无空洞、不越界；
- 不做共轭、不做转置、不做数值运算，逐位搬运；
- `n = 0` 为合法 no-op；
- 相同输入多次执行结果逐位一致。

### 2.2 接口与规格

```cpp
aclblasStatus_t aclblasCtrttp(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n,
    const aclblasComplex* A, int lda, aclblasComplex* AP);
```

| 参数 | 方向 | 类型 | 约束 |
| --- | --- | --- | --- |
| handle | 输入 | aclblasHandle_t | 非空，携带 stream |
| uplo | 属性 | aclblasFillMode_t | ACLBLAS_UPPER / ACLBLAS_LOWER |
| n | 属性 | int | `n >= 0`，`n = 0` 为 no-op |
| A | 输入 | const aclblasComplex* | `lda × n` 列主序，只读 |
| lda | 属性 | int | `n > 0` 时 `lda >= max(1, n)` |
| AP | 输出 | aclblasComplex* | 长度 `n(n+1)/2`，独立输出 |

`aclblasComplex` 为实部/虚部各 float32 的交织结构，8 字节、4 字节自然对齐。

## 3 方案设计

### 3.1 总体思路

`complex64` 元素按 **两条 float32 通道** 处理：把 A / AP 都看成 float32 数组，
每个复数元素对应 2 个 lane。这样搬运完全走基础的 `DataCopyPad`，不引入任何
复数运算或类型转换，天然满足"逐位一致"。

### 3.2 列内连续性是关键

对列 j：

- UPPER：A 中 `A(0..j, j)` 是连续的一段，起始元素 `j*lda`，长度 `j+1`；
- LOWER：A 中 `A(j..n-1, j)` 是连续的一段，起始元素 `j*lda + j`，长度 `n-j`。

AP 侧同理，列 j 的 packed 起始偏移：

- UPPER：`j(j+1)/2`
- LOWER：`j*(2n-j+1)/2`，即 `j*n - j(j-1)/2`

所以"一列 = 一次 GM→UB→GM 的连续搬运"，不需要逐元素 scatter/gather。

### 3.3 多核切分

按列 **round-robin** 分配给各核：`col = blockIdx, blockIdx + useCoreNum, ...`。

不用连续区间的原因：UPPER 的列长随 j 线性增长、LOWER 线性缩短，连续切分会让
首核只拿短列、末核只拿长列，负载差接近 2 倍；轮转切分下每核拿到的长短列相间，
字节数和 DMA 次数都接近均衡。

核数取 `min(AIV 核数, n)`，`n = 0` 不启动 kernel。

### 3.4 数据搬运

- 单次搬运上限 `28672` 个 float32 lane（112 KiB），与仓内 `strttp` 的上限一致；
- 列长不一定是 32 字节整数倍，统一用 `DataCopyPad` + `DataCopyPadExtParams`
  做右侧补零，搬运字节数按实际长度给，避免越界写；
- 一列内若超过上限则分段搬运，段间用 `MTE2_MTE3` / `MTE3_MTE2` 事件同步。

### 3.5 Tiling

```cpp
struct CtrttpTilingData {
    uint32_t n;
    uint32_t lda;
    uint32_t uplo;       // 0 = LOWER, 1 = UPPER
    uint32_t useCoreNum;
};
```

`uplo` 在 host 侧编码成 0/1 传给 kernel，避免在 device 侧比较枚举值。

### 3.6 参数校验与错误码

严格按任务书 §2.5 的顺序：`handle` → `uplo` → `n 非负` → `n = 0` quick return →
`lda` 与 `n` 的关系 → `A/AP` 指针。

| 情况 | 返回 |
| --- | --- |
| handle 为空 | `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| uplo 非法 | `ACLBLAS_STATUS_INVALID_ENUM` |
| n < 0 | `ACLBLAS_STATUS_INVALID_VALUE` |
| n = 0 | `ACLBLAS_STATUS_SUCCESS`（豁免 lda 与 A/AP 校验） |
| lda < max(1, n) | `ACLBLAS_STATUS_INVALID_VALUE` |
| A/AP 为空（n > 0） | `ACLBLAS_STATUS_INVALID_VALUE` |

### 3.7 与 arch35 实现的有意差异

| 项 | arch35（950PR） | arch22（本实现） | 依据 |
| --- | --- | --- | --- |
| 非法 uplo 的错误码 | `INVALID_VALUE`（与 cuBLAS 一致） | `INVALID_ENUM` | 任务书 §2.3 规定的 arch22 约定 |
| `n = 0` 且 `lda = 0` | 返回 `INVALID_VALUE` | 返回 `SUCCESS` | 任务书 §2.5：`n = 0` 豁免 lda 校验 |

两处差异已写入 `blas/trttp/README.md` 的约束说明。

## 4 测试设计

- 用例：任务包提供的 `ctrttp_test.csv`，1200 条（1000 精度 + 200 性能）；
- 精度：bit-exact，AP 的 `n(n+1)/2` 个元素逐位比对；AP 尾部 64 个保护元素校验越界写；
  A 的全物理区域（含另一三角与 padding 行）调用前后逐位比对；
- 性能：`[PERF]` 行输出每例的 avg_us，与 GPU 基线按 `(uplo, n, lda)` 对齐后算比值。

测试工程位于 `test/trttp/ctrttp/arch22/`，复用 `test/trttp/ctrttp/ctrttp_golden.h`
的 LAPACK 参考实现；`ctrttp_param.h` 增加了对任务包 CSV 方言
（`a_fill` / `nullA` / `nullAP` 列、`RANDOM_GAUSS_*` 填数 token）的兼容。

## 5 实测结果

环境：Atlas 800T A2（910B3，64 GiB HBM），CANN 9.1.0，aarch64。

- 精度：1000/1000 PASSED（bit-exact），日志 `04_accuracy_910b3.log`；
- 性能（`msprof --ai-core=on` 全系统采集的 kernel `Task Duration`）：
  - 200/200 用例达到 GPU 基线 0.8 倍以上；
  - ratio 最低 0.85、中位 1.36、最高 3.08；
  - 最紧的一档是 512 ≤ n < 2048（46 条，中位 0.94、最低 0.85），其余三档均在 1.1 以上。

分档结果见 `03_self_test_summary.md`，逐例数据见 `07_perf_ratios_910b3.csv`。

## 6 风险与说明

1. **采集工具**：任务书规定 `msprof op`，但本实例的 `msprof op` 因容器内逻辑设备号（0）
   与物理设备号（7）不一致而无法启动采集通道（官方 issue msopprof#217 已确认，后续
   CANN 包修复）。实测改用全系统 `msprof --ai-core=on`，其 `op_summary.csv` 的
   `Task Duration(us)` 与 `msprof op` 的 `OpBasicInfo.csv` 属同一 kernel 级指标。
2. **中等规模余量最小**：512 ≤ n < 2048 一档中位 0.94、最低 0.85，仍有约 6%～17% 余量，
   是本实现后续优化的首要方向（可考虑把多列合并成一次连续搬运）。
3. 参考：910B4（32 GiB、带宽约为 910B3 一半）上同一实现的 kernel 耗时约为 B3 的 1.6 倍。
