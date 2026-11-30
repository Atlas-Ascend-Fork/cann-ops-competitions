# aclblasChpr2（A2/A3 · arch22）设计说明

| 项目 | 内容 |
| --- | --- |
| 算子 | `aclblasChpr2` |
| 作者 | jessicaruan |
| 硬件 | Atlas A2/A3 · arch22（真机验证：910B4 · CANN 9.1.0） |
| 合入仓 | https://gitcode.com/cann/ops-blas |
| 代码目录 | `blas/spr2/arch22/chpr2_*` |
| 测试目录 | `test/spr2/chpr2/arch22/` |

# 1 需求背景（required）

## 1.1 需求来源

11 月社区任务：在 A2/A3 上实现复数 Hermitian 压缩秩-2 更新 `aclblasChpr2`，语义对齐 cuBLAS `cublasChpr2` / Netlib `chpr2`，工程形态为句柄绑定 Stream 的 Ascend C 直调。

## 1.2 背景介绍

```text
AP := alpha * x * y^H + conj(alpha) * y * x^H + AP
```

`AP` 为上/下三角压缩存储；对角虚部输出强制为 0。本任务在 **已有 master arch22 骨架** 上补齐特殊值语义、性能采集与交验材料，而不是从零重写分核。

## 1.3 现状

| 参考 | 用法 |
| --- | --- |
| master `blas/spr2/arch22/chpr2_*` | Host 校验、tiling、SIMD 列更新主路径（保留） |
| arch35 `chpr2_*` | 数学语义对照 |
| 本设计增量 | `0*inf` 恢复乘、软件 golden、200 `TC_PF_*` + msprof |

# 2 需求分析（required）

## 2.1 需求描述

- 数据类型：COMPLEX64  
- `uplo`：`ACLBLAS_UPPER` / `ACLBLAS_LOWER`  
- 步长：任意非零 `incx/incy`（含负步长）  
- `n==0` / `alpha==0`：合法 no-op（按仓内 README 校验顺序）  
- **本实现 `alpha` 为 Host-only**（与当前产品 README 一致；未扩展 Device alpha）

## 2.2 接口

```cpp
aclblasStatus_t aclblasChpr2(
    aclblasHandle_t handle,
    aclblasFillMode_t uplo,
    int n,
    const aclblasComplex* alpha,
    const aclblasComplex* x, int incx,
    const aclblasComplex* y, int incy,
    aclblasComplex* AP);
```

# 3 详细设计（required）

## 3.1 方案

沿用 arch22 现有 AIV SIMD 列更新：zigzag 分核、tile 搬运、interleaved 复数乘加、对角虚部置 0。增量：

1. **复数标量乘恢复**：`alpha` 实部或虚部为 0 时跳过对应乘项，避免 `0*inf→NaN`，与 CBLAS 恢复语义对齐。  
2. **软件 golden**：测试侧不再依赖 OpenBLAS `cblas_chpr2` 作为特殊值金标（其在 `0*inf` 上产生 NaN），改为与 kernel 同语义的恢复乘参考实现。  
3. **EXTREME 填充**：`~1e10` 量级下 NPU 与标量参考可差数个单位；验证改用宽松绝对/相对门，避免 MIXED 的 `1e-2` ULP 硬门误杀。  
4. **性能**：CSV 增加 200 条 `TC_PF_*`；GTest 事件口径快速回归；正式口径为经典 `msprof` 的 `Task Duration(us)`。

## 3.2 工程落点

- Kernel/Host：`blas/spr2/arch22/chpr2_{kernel,host,tiling_data}.*`  
- Golden：`test/spr2/chpr2/chpr2_golden.h`  
- 测试：`test/spr2/chpr2/arch22/chpr2_test.{cpp,csv}`  
- **未改** Host 校验顺序 / `INVALID_ENUM` 契约（避免盲跟未合入 PR 改写 README）

# 4 验证结果（required）

| 项 | 结果 |
| --- | --- |
| 环境 | HiDevLab · 910B4 · CANN 9.1.0 |
| 精度 | `chpr2_test --gtest_filter='-*TC_PF*'` → **1003/1003 PASSED** |
| 性能 | 经典 `msprof`；`op_summary` 含 **3000** 条 `chpr2_arch22_kernel` 记录（200 用例 × warmup/采样） |
| PF_1001（n=512） | Task Duration 稳态约 **12.6–13.1 µs**（首发冷启动约 36.7 µs） |

# 5 风险

- HiDevLab 上 `msprof op` 通道可能失败，改用经典 `msprof` 导出 `op_summary`。  
- 官方任务书若强制 Device alpha 或与 master 不同的 n=0 校验顺序，需另开契约对齐补丁（当前按仓内 README）。  
