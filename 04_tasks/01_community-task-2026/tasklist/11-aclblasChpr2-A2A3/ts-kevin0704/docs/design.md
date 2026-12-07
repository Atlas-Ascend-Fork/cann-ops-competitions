# aclblasChpr2 算子设计文档（Atlas A2/A3）

> 任务：2026 年 11 月社区任务 aclblasChpr2（Atlas A2/A3）
> 目标：在昇腾 NPU 上，基于 ops-blas 仓工程，使用 Ascend C 实现单精度复数 Hermitian 压缩存储秩-2 更新算子 `aclblasChpr2`，对标 cuBLAS `cublasChpr2`。
> 实现目录：`blas/spr2/arch22/`；测试目录：`test/spr2/chpr2/arch22/`。

# 需求背景（required）

## 需求来源

[aclblasChpr2 算子开发任务书（Atlas A2/A3）](https://www.hiascend.com/activities/task-center/details/7a1275ee6b654459957fc27c8dde32b0?menu=tasks)。基于 ops-blas 开源仓（<https://gitcode.com/cann/ops-blas>），使用句柄式 BLAS 接口工程模式，通过 handle 绑定 stream 直调 NPU kernel。计算语义参考 Netlib [`chpr2.f`](https://www.netlib.org/blas/chpr2.f)，对标接口为 cuBLAS `cublasChpr2`。

## 背景介绍

`aclblasChpr2` 对 Hermitian 矩阵执行复数秩-2 更新。矩阵以压缩（packed）格式按列主序逐列无间隙打包，仅存储 `uplo` 指定的一半三角，共 `n(n+1)/2` 个复数元素，无前导维度参数；未被存储的另一半由 Hermitian 共轭对称性 `A = A^H` 隐含引用。算子接口声明已存在于 `include/cann_ops_blas.h`（约 L515），与 `cublasChpr2` 逐参数对应，本任务无需新增声明。仓内 `blas/spr2/arch35/` 已有 `aclblasChpr2` 实现，可作为参考；本任务补齐 arch22（A2/A3）版本实现与测试。

# 需求分析（required）

## 需求描述

使用 Ascend C 语言实现 `aclblasChpr2`，支持 COMPLEX64（实部/虚部各 FLOAT32）、上下三角 packed 存储、任意非零正负步长（incx/incy）、Host/Device 两种位置的 alpha 指针，并严格按任务书规定顺序完成参数校验与 quick return。

## 需求拆解

- 计算 `AP = alpha * x * y^H + conj(alpha) * y * x^H + AP`，两项贡献互为共轭转置，结果天然 Hermitian；对角元素虚部计算后强制置 0。
- 按任务书 §2.4/§2.5 的校验顺序逐参数校验并返回对应状态码：handle 判空 → `n < 0` → alpha 指针判空 → `uplo` → `incx`/`incy`（含 `INT_MIN`）→ `n = 0` quick return → x/y/AP 指针判空 → `alpha = (0,0)` quick return。`n = 0` 不豁免结构参数校验，仅豁免 tensor 指针校验与 kernel 启动。
- 支持任意非零 `incx`/`incy`（含负步长，负步长按反向遍历语义访问 x、y）。
- 精度满足生态算子开源精度标准（COMPLEX64 分量按 FLOAT32 阈值），性能达到 GPU kernel 基线 0.8 倍以上。

# 详细设计（required）

## 算子分析

### 数学公式

```text
AP(i,j) ← AP(i,j) + α · x[i] · conj(y[j]) + conj(α) · y[i] · conj(x[j])
```

仅 `uplo` 指定的一侧三角被读写，对角元素 `AP(j,j)` 只累加实部，输出虚部强制置 0。

### 接口定义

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

| 参数 | 输入/输出/属性 | 数据类型 | 说明 |
| --- | --- | --- | --- |
| handle | 输入 | - | ops-blas 上下文句柄，携带 stream；nullptr 返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| uplo | 属性 | int | `ACLBLAS_UPPER` / `ACLBLAS_LOWER`；非法返回 `ACLBLAS_STATUS_INVALID_ENUM` |
| n | 属性 | int | 方阵阶数，n ≥ 0；n < 0 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| alpha | 输入 | COMPLEX64 | 复数标量乘数，Host 或 Device 指针；nullptr 返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| x | 输入 | COMPLEX64 | 逻辑长度 n 的向量，物理元素数至少 `1+(n-1)·abs(incx)`；n>0 时 nullptr 返回 `INVALID_VALUE` |
| incx | 属性 | int | x 步长，任意非零 int（`INT_MIN` 除外）；0 或 `INT_MIN` 返回 `INVALID_VALUE` |
| y | 输入 | COMPLEX64 | 逻辑长度 n 的向量，物理元素数至少 `1+(n-1)·abs(incy)` |
| incy | 属性 | int | y 步长，任意非零 int（`INT_MIN` 除外） |
| AP | 输出(原地) | COMPLEX64 | Hermitian 压缩矩阵，长度 `n(n+1)/2`，原地覆写 |

### 压缩存储格式

以零为起点的 packed 下标：

- 上三角 `0 ≤ i ≤ j < n`：`p = i + j*(j+1)/2`；
- 下三角 `0 ≤ j ≤ i < n`：`p = i + j*(2*n-j-1)/2`，对角 `A(j,j)` 位于 `p = j + j*(2*n-j-1)/2`。

正步长按逻辑下标递增访问，负步长按 BLAS 反向访问顺序定位物理元素：正步长的向量物理下标为 `k*inc`，负步长为 `(n-1-k)*abs(inc)`。

## 算子实现

### Host 侧设计

Host 入口按任务书规定顺序分阶段执行，确保空维度与零 alpha 不遮蔽结构错误：

| 顺序 | 条件或操作 | 结果 |
| --- | --- | --- |
| 1 | handle 为空 | `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| 2 | `n < 0` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 3 | alpha 为空 | `ACLBLAS_STATUS_INVALID_VALUE` |
| 4 | uplo 非 UPPER/LOWER | `ACLBLAS_STATUS_INVALID_ENUM` |
| 5 | incx 或 incy 为 0 或 `INT_MIN` | `ACLBLAS_STATUS_INVALID_VALUE` |
| 6 | `n == 0` | `SUCCESS`，不访问 x/y/AP，不发射 kernel |
| 7 | n>0 且 x/y/AP 任一为空 | `ACLBLAS_STATUS_INVALID_VALUE` |
| 8 | 向量或 AP 字节跨度溢出 | `ACLBLAS_STATUS_INVALID_VALUE` |
| 9 | 读取 Host/Device alpha | 失败时返回对应错误状态 |
| 10 | `alpha == (0,0)` | `SUCCESS`，AP 不变 |
| 11 | 填充 tiling 并发射 kernel | 发射失败返回 `EXECUTION_FAILED` |

- 步长转换为 int64 后取绝对值，用 uint64 计算跨度并检查 size_t 范围，防止溢出。
- **alpha 位置判定**：通过 `aclrtPointerGetAttributes` 区分 Host / Device 指针。Host alpha 在 Host 侧直接读取，其值放入 tiling；Host 零值在通过全部指针检查后直接返回 SUCCESS，不启动 kernel。
- **Device alpha**：不在 Host 侧解引用，也不做阻塞式 Device-to-Host 拷贝或 stream synchronize；而是把 alpha 的 Device 地址及位置标志传给 kernel，由 kernel 先搬入该 8 字节标量并检查零值，零值时立即退出、不触碰 x/y/AP。这样既保留异步执行，又满足“零 alpha 不读写矩阵数据”的效果。
- **tiling**：至少包含 n、uplo、有效列分核数、incx/incy、alpha 来源标志，以及 Host alpha 情况下的实虚部；Device alpha 地址作为独立 kernel 输入参数传递。
- **核数规划**：逻辑 block 数为 `min(n, aivCoreNum)`；n 较小时可补足到不超过 8 个可用核，补出的 block 在入口无工作即退出。接口不申请全局工作空间。

### Kernel 侧设计

- **列所有权**：每个 AIV block 取得一组列，再沿行方向分段处理列的有效三角范围；列号按轮次作蛇形映射（偶数组顺序、奇数组倒序），以平衡三角前后半段长度不均造成的负载偏斜。
- **行片划分**：每个行片最多 1024 个复数。对一列 j，先取得 `x(j)`、`y(j)`，组合列系数 `tx = α·conj(y(j))`、`ty = conj(α)·x(j)`，再执行 `AP(i,j) += x(i)·tx + y(i)·ty`；当前行片覆盖 j 时直接复用片内标量，否则仅额外读取该列所需 x(j)/y(j)。完成当前 packed 区间后原位写回，片上缓冲区在行片间复用。
- **对角处理**：对角元素仅更新实部，虚部强制置零后写回。
- **复数乘法**：使用 `(ac-bd) + (ad+bc)i` 展开，对交错存储的实虚分量执行向量乘加。

### 向量搬运路径按跨度选择

输入向量的主要额外成本来自 stride，按跨度分流避免退化为逐元素访存：

| 情况 | 读取方法与考虑 |
| --- | --- |
| 单位正步长 | 一次连续搬运，保留实虚交错顺序 |
| 中等正步长 | 以有限窗口为单位连续读入，再抽取有效元素，控制 DMA 次数与读放大 |
| 大正步长 | 使用 `DataCopyPad` 读取 8 字节复数块，UB 侧按 32 字节槽位对齐后压紧 |
| 负步长 | 优先搬运覆盖当前逻辑片的地址窗口；窗口超出暂存上限时改为逐元素 DMA，随后批量整理 |

行片整理采用向量 `Gather` 建立复数交错的实虚分量视图，减少标量 `GetValue/SetValue` 次数。窗口大小与步长分界作为实现常量集中定义，便于基于 910B3 实测调整。

### 支持硬件与约束

| 目标产品 | 执行架构 | 验收覆盖 |
| --- | --- | --- |
| Atlas A2（含 910B3） | arch22 | 正式性能测试指定 Atlas 800T A2（910B3） |
| Atlas A3 | arch22 | 与 A2 共用实现，自验证覆盖一种款型即可 |
| Ascend 950PR/950DT | arch35 | 本次范围外，由独立 arch35 实现负责 |

调用方保证 Device 缓冲区有效、AP 与 x/y 无有害重叠，读取 Device 结果前需同步 stream。不支持广播及步长语义以外的非连续布局。

# 可维可测分析

## 精度标准

| 项目 | 判定方式 |
| --- | --- |
| 常规精度 | `chpr2_test.csv` 1000 条，以 Netlib BLAS 3.10.0 `cblas_chpr2`（`CblasColMajor`）为 golden，实虚部分别比较；rtol=atol=2^-13，matched ratio ≥ 0.99，单元素绝对误差上限 max(1e-2, 32 ULP) |
| GPU 专项精度 | `chpr2_special_test.csv` 6 条（`TC_SP_000`~`TC_SP_005`），逐分量匹配官方 GPU cuBLAS 冻结 packed 输出；cblas 与 GPU 不一致时以 GPU 为准 |
| 性能 | `msprof op` 采集 kernel `Task Duration(us)`，warmup 5 次后取 10 次有效均值，要求 NPU 均值 ≤ GPU kernel 基线 / 0.8 |

## 测试覆盖

| 风险面 | 输入覆盖 | 关键断言 |
| --- | --- | --- |
| packed 地址映射 | UPPER/LOWER、奇数与边界 n | 只改指定三角，无重复或漏写 |
| 向量寻址 | 正步长、负步长、跨步幅度变化 | 逻辑向量结果与 cblas golden 一致 |
| 复数语义 | 一般 alpha、纯实、纯虚、零值 | 共轭项方向正确，零值不改 AP |
| Hermitian 对角线 | 输入对角虚部非零 | 输出对角虚部为 0，虚部不参与累加 |
| API 防错 | 空 handle、负 n、非法 uplo、零步长、INT_MIN、空指针、n=0 叠加非法结构参数 | 返回码与任务书检查顺序一致 |
| alpha 地址类型 | Host 与 Device 两种位置，非零与零值 | 两条路径数值等价；Device 零值不触碰 x/y/AP |

数据分布遵循任务书 §3.5：x/y/AP 均匀分布 [-5,5] 占 50%、正态分布 N(0,1) 占 50%，实部/虚部独立采样；alpha 以特殊值 (0,0)/(1,0)/(0,1) 为主另含随机值；n 覆盖 0 至 4096 的代表性档位；incx/incy 覆盖 ±1/±2/±3 及抽样大步长 {7,8,16,31,64,127}。

## 测试方法

构建与运行方法见测试工程 README。正式性能使用 `msprof op` 采集单算子 kernel task duration，warmup 5 次后连续执行 10 次取算术平均作为 Avg time；返回 SUCCESS 方计入有效样本，异常样本不计入并须在自测报告中说明。性能数据需记录 SOC、CANN、源码 commit、CSV 与基线版本、采样数及逐例比值；A2/A3 即使共用 arch22 实现也不能跨 SOC 混用基线。

# 兼容性分析

- 公开函数声明、参数顺序与 `aclblasComplex` 类型保持不变，A2/A3 继续使用 arch22 路径；不新增私有平行 API。
- packed 布局严格依 `uplo` 解释，AP 保持原地更新，不增加输出张量或 workspace。
- alpha 的 Host/Device 位置在实现内部自动识别，对调用方不增加 pointer-mode 设置接口。
- 复用仓内公共接口、tiling 与标量读取函数；arch35 路径及其返回码、调度和性能策略不纳入此变更。

# 参考资料

1. 社区任务书及测试包：`aclblasChpr2_AtlasA2_A3_task_doc.md`。
2. ops-blas 开源仓：<https://gitcode.com/cann/ops-blas>。
3. cuBLAS `cublasChpr2`：<https://docs.nvidia.com/cuda/cublas/index.html>。
4. Netlib `chpr2.f`：<https://www.netlib.org/blas/chpr2.f>。
5. 生态算子开源精度标准：<https://gitcode.com/cann/opbase/blob/28a1ce52ae856353589841226a0002af73314a6b/docs/zh/ops_precision_standard/mixed_tolerance_standard.md>。
