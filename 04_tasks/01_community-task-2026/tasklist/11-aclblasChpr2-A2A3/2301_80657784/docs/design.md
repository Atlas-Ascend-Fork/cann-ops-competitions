# aclblasChpr2 设计说明：Arch22 packed Hermitian rank-2 update

> 任务：2026 年 11 月社区任务 aclblasChpr2（Atlas A2/A3）
> 目标：`ops-blas/blas/spr2/arch22/` 与对应的 Arch22 测试入口
> 软件基线：CANN 9.1.0；正式性能机型：Atlas 800T A2（910B3）

# 需求背景（required）

## 需求来源

本设计依据当前任务书《aclblasChpr2_AtlasA2_A3_task_doc.md》及配套 `test_cases`。上游实现仓为 <https://gitcode.com/cann/ops-blas>，设计文档归档目录为 `04_tasks/01_community-task-2026/tasklist/11-aclblasChpr2-A2A3/2301_80657784/docs/`。

## 任务边界

`aclblasChpr2` 在单精度复数 Hermitian 矩阵上执行秩-2 更新。工作对象是 `n(n+1)/2` 个 packed 复数；矩阵另一半由 Hermitian 对称性隐含，不生成稠密临时矩阵。改动范围限定在 Arch22 实现、其测试和必要说明；复用 `include/cann_ops_blas.h` 中现有接口，Arch35 行为与实现保持独立。

# 需求分析（required）

## 调用契约

```cpp
aclblasStatus_t aclblasChpr2(
    aclblasHandle_t handle,
    aclblasFillMode_t uplo,
    int n,
    const aclblasComplex* alpha,
    const aclblasComplex* x,
    int incx,
    const aclblasComplex* y,
    int incy,
    aclblasComplex* AP);
```

接口计算：

```text
AP ← AP + α·x·yᴴ + conj(α)·y·xᴴ
```

`alpha` 是复数标量，实部与虚部为 FLOAT32；x、y 和 AP 为 COMPLEX64 Device 缓冲区。任务书要求 `alpha` 可指向 Host 或 Device 内存。AP 按列主序 packed 形式原地读写，只修改 `uplo` 指定的一侧；对角线输出虚部必须为零。接口使用 handle 所绑定的 stream，不应为普通算子调用隐式同步。

| 输入契约 | 处理方式 |
|---|---|
| `handle == nullptr` | 返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| `n < 0` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| `alpha == nullptr` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| `uplo` 非 UPPER/LOWER | 返回 `ACLBLAS_STATUS_INVALID_ENUM` |
| `incx` 或 `incy` 为 0 或 `INT_MIN` | 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| `n == 0` | 结构参数检查完成后返回 SUCCESS，不访问 x/y/AP，不发射 kernel |
| `n > 0` 且 x/y/AP 任一为空 | 返回 `ACLBLAS_STATUS_INVALID_VALUE`，即使 alpha 为零也如此 |

调用方保证向量和 packed 区域的实际分配长度有效，并避免 AP 与 x/y 的有害重叠。向量的逻辑跨度由 incx/incy 描述；除这些 BLAS 步长外不接受视图、广播或额外维度语义。

## 需维持的数学与存储不变量

对于 UPPER，只遍历 `i ≤ j`，元素 `(i,j)` 位于 `i + j(j+1)/2`；对于 LOWER，只遍历 `i ≥ j`，偏移为 `i + j(2n-j-1)/2`。这两种布局都使每个被选三角元素恰有一个写入者。

对角位置由公式累加实部并强制写入虚部 0，旧对角虚部不进入运算。正步长按逻辑下标递增读取；负步长按 BLAS 反向访问顺序定位物理元素。索引和字节跨度计算采用 64 位中间值，并在 Host 侧拒绝无法用 `size_t` 表示的缓冲长度。

# 详细设计（required）

## 主机入口：验证、标量分类、发射

将 Host 控制流分成三个有序阶段，确保空维度和零 alpha 不遮蔽结构错误：

1. **结构检查**：依次处理 handle、n、alpha 空指针、uplo、incx/incy。
2. **空维度退出**：`n==0` 时返回成功。该分支不读取 alpha 内容，也不查询 x/y/AP 地址。
3. **数据地址与调度**：`n>0` 时校验 x/y/AP 和缓冲长度，再用 `aclrtPointerGetAttributes` 判定 alpha 位置。Host alpha 可在此读取；Host 零值不启动 kernel。Device alpha 不作 Host 解引用，而把其地址及位置标志传给 Kernel。

Host alpha 为零时，仅在所有 required tensor 指针检查通过后返回成功。Device alpha 的值只能在 Device 上安全取得：kernel 先搬入这个 8 字节标量并检查零值，零值时立即退出，不能继续搬运 x、y 或 AP。这样保留异步执行，也满足“零 alpha 不读写矩阵数据”的效果；任务书规定的空指针错误仍由 Host 阶段优先返回。

Host 生成的 tiling 至少包含 n、uplo、有效列分核数、incx/incy、alpha 来源标志，以及 Host alpha 情况下的实虚部。Device alpha 地址作为单独的 kernel 输入参数传递。kernel launch 返回错误时向 API 返回 `ACLBLAS_STATUS_EXECUTION_FAILED`。

## 设备侧：以列为所有权单位

每个 AIV block 取得一组列，再沿行方向分段处理列的有效三角范围。列号按轮次作蛇形映射，以减少三角形前后半段长度不均造成的负载偏斜。逻辑 block 数为 `min(n, aivCoreNum)`；当这个值很小时，启动数可补到不超过 8 个可用核，补出的 block 在入口无工作即退出。

每个行片最多 1024 个元素。对一列 j，先取得 `x(j)`、`y(j)`，组合列系数：

```text
tx = α·conj(y(j))
ty = conj(α·x(j))
AP(i,j) += x(i)·tx + y(i)·ty
```

对交错存储的复数分量执行向量乘加。当前行片覆盖 j 时直接复用片内标量；不覆盖时只额外读取该列所需的 x(j)、y(j)。完成当前 packed 区间后原位写回，片上缓冲区在行片之间复用。

## 向量搬运路径按跨度选择

输入向量的主要额外成本来自 stride。实现按跨度分流，避免所有情况都退化成逐元素访存：

| 情况 | 读取方法与考虑 |
|---|---|
| 单位正步长 | 一次连续搬运，保留原有实虚交错顺序 |
| 中等正步长 | 以有限窗口为单位连续读入，再抽取有效元素；限制每窗搬运量，控制 DMA 次数与读放大 |
| 大正步长 | 使用多维 `DataCopyPad` 读取 8 字节复数块，UB 侧按 32 字节槽位对齐后再压紧 |
| 负步长 | 优先搬运覆盖当前逻辑片的地址窗口；窗口超出暂存上限时改为逐元素 DMA，随后批量整理 |

行片整理采用向量 `Gather` 建立复数交错的实虚分量视图，减少标量 `GetValue/SetValue` 次数。每次搬运只覆盖所需窗口，尾片按实际长度处理。窗口大小和步长分界作为实现常量集中定义，便于后续基于 910B3 实测调整。

## 标量 Device 路径的同步边界

Device alpha 的读取放在 kernel 当前 stream 上，使用一小段 UB 暂存后再进入运算。Host 不执行阻塞式 Device-to-Host 标量拷贝，也不通过读取 alpha 引入 stream synchronize。Host alpha 则在 tiling 里按值传递，二者共享同一套列更新代码。

该分流是任务书新增能力的关键实现点：当前 `chpr2_host.cpp` 在 Host 侧直接解引用 alpha，尚未分类 Device 指针；tiling 和 kernel 也需要增加 Device 标量入口。实现时以仓内 Arch22 `aclrtPointerGetAttributes` / kernel 读取标量模式为参考，但不改变公开函数签名。

## 支持硬件

| 目标产品 | 执行架构 | 验收覆盖 |
|---|---|---|
| Atlas A2 | arch22 | 正式性能测试指定 910B3；任务要求的性能判定只使用该机型基线 |
| Atlas A3 | arch22 | 与 A2 共用实现；按任务书自验证要求覆盖一种产品即可 |
| Ascend 950PR/950DT | arch35 | 本次范围外，继续由独立 arch35 实现负责 |

# 可维可测分析

## 正确性用例与断言

| 风险面 | 输入覆盖 | 关键断言 |
|---|---|---|
| packed 地址映射 | UPPER/LOWER、奇数和边界 n | 只改指定三角；无重复或漏写 |
| 向量寻址 | 正步长、负步长、跨步幅度变化 | 逻辑向量对应结果与 CBLAS golden 一致 |
| 复数语义 | 一般 alpha、纯实、纯虚、零值 | 共轭项方向正确，零值不改 AP |
| Hermitian 对角线 | 输入对角虚部非零 | 输出对角虚部为 0，虚部不参与累加 |
| API 防错 | 空 handle、负 n、非法 uplo、零步长、INT_MIN、空指针 | 返回码和任务书检查顺序一致 |
| alpha 地址类型 | Host 与 Device 两种位置，分别测非零和零值 | 两条路径数值等价；Device 零值不触碰 x/y/AP |

精度测试使用任务书提供的 1000 条数据用例及负向 API 用例。Gold 由 CPU Netlib `cblas_chpr2` 生成；实部、虚部分开对比。COMPLEX64 分量按 FLOAT32 标准，`atol=rtol=2^-13`，matched ratio 至少 0.99，另检查 max absolute error 上限 `1e-2`（或标准规定的 32 ULP 判据）。测试驱动需能显式选择 Host/Device alpha；如原 CSV 没有该字段，通过独立 fixture 增加位置覆盖，不将其漏进“随机输入”描述。

## 性能测量定义

正式数值来自 `msprof op` 的 kernel `Task Duration(us)`，在同一用例上 warmup 5 次，再对 10 次有效样本取算术平均。对照 `gpu_baseline.csv` 同一参数的 GPU kernel-only 毫秒数；每例要求 `gpu_ms / npu_ms ≥ 0.8`。GTest 的 `aclrtEvent` 计时含 Host 下发成本，只作快速趋势参考。

性能数据必须记录 SOC、CANN、源码 commit、CSV 与基线版本、采样数及逐例比值。A2/A3 即使共用 Arch22 实现，也不能跨 SOC 混用基线。正式性能用 Atlas 800T A2（910B3）采集，环境需使用 CANN 9.1.0。

## 尚待实现和验证的项目

1. 补齐 alpha 指针类型识别及 Device alpha kernel 读取/零值分支，并为两类指针位置增加测试。
2. 用 CANN 9.1.0 在 A2/A3 任一款型完成全量精度验证。
3. 用 910B3 完成 200 条性能集的 msprof 正式采集，并逐例检查 0.8 门槛。
4. 交付前确认自验证记录对应最终受测 commit；未在目标环境复跑的历史结果不计为本设计的验收结论。

# 兼容性分析

- 公开函数声明、参数顺序与 `aclblasComplex` 类型保持不变，A2/A3 继续使用 Arch22 路径。
- packed 布局严格依 `uplo` 解释；AP 保持原地更新，不增加输出张量或 workspace。
- alpha 的 Host/Device 位置在实现内部自动识别，对调用方不增加 pointer-mode 设置接口。
- Arch35 路径与其返回码、调度和性能策略不纳入此变更。

# 参考资料

1. 社区任务书及测试包：`11月社区任务-aclblasChpr2算子开发（A2A3）`。
2. `ops-blas` Arch22 同族实现：`blas/spr2/arch22/`、`blas/syr/arch22/`。
3. cuBLAS `cublasChpr2`：<https://docs.nvidia.com/cuda/cublas/index.html>。
4. Netlib `chpr2.f`：<https://www.netlib.org/blas/chpr2.f>。
5. CANN 混合容差精度标准：<https://gitcode.com/cann/opbase/blob/28a1ce52ae856353589841226a0002af73314a6b/docs/zh/ops_precision_standard/mixed_tolerance_standard.md>。
