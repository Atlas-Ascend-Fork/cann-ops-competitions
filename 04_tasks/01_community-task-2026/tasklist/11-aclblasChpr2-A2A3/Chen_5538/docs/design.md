# 需求背景（required）

## 需求来源

[aclblasChpr2 算子开发（Atlas A2/A3）](https://www.hiascend.com/activities/task-center/details/7a1275ee6b654459957fc27c8dde32b0?menu=tasks)。基于 ops-blas `b0193c1ac9ed0d5d94c265f9519ff4eb90665492` 的 arch22 实现，补齐参数校验、Device 标量、赛题测试和事件同步封装。计算语义参考 [Netlib CHPR2](https://www.netlib.org/blas/chpr2.f)。

任务书版本：[官方刷新包](https://www.hiascend.com/p/resource/202612/8e58fe39258248e497fada10251975ff.zip)，SHA-256 前缀 `0016e140`。以下验证要求按该版本维护。

## 背景介绍

CHPR2 对 Hermitian 矩阵执行复数秩-2 更新。矩阵按列保存上三角或下三角，共 `n(n+1)/2` 个复数，AP 原地更新。

# 需求分析（required）

## 需求描述

使用 Ascend C 维护 `aclblasChpr2` 接口，支持 COMPLEX64、上下三角 packed 存储、Host/Device α 和非零正负步长。

## 需求拆解

- 按任务书顺序校验参数，`n=0` 仍须检查结构参数。
- `n=0` 或 `alpha=0` 时 AP 不变，其余路径将对角虚部置零。
- 通过新版 1,000 条常规精度与 6 条 GPU golden 专项用例，200 条性能用例达到 GPU 基线的 0.8 倍以上。

# 详细设计（required）

## 算子分析

计算公式为

`AP(i,j) ← AP(i,j) + α·x[i]·conj(y[j]) + conj(α)·y[i]·conj(x[j])`

| 对象 | 类型与形状 |
| --- | --- |
| alpha | COMPLEX64 标量，Host 或 Device 指针 |
| x、y | COMPLEX64 Device 向量，逻辑长度 n，物理长度至少 `1+(n-1)·abs(inc)`（n>0） |
| AP | COMPLEX64 Device 向量，长度 `n(n+1)/2` |
| n、incx、incy | int32，n≥0，步长非零且非 INT_MIN |

COMPLEX64 的实部、虚部均为 FLOAT32。以零为起点的 packed 下标为

- 上三角 `0≤i≤j<n`，`p=i+j*(j+1)/2`。
- 下三角 `0≤j≤i<n`，`p=i+j*(2*n-j-1)/2`。
- 正步长的向量物理下标为 `k*inc`，负步长为 `(n-1-k)*abs(inc)`。

## 算子实现

### 接口

复用 `include/cann_ops_blas.h` 的声明。实现位于 `blas/spr2/arch22/`，测试位于 `test/spr2/chpr2/arch22/`。

```cpp
aclblasStatus_t aclblasChpr2(
    aclblasHandle_t handle, aclblasFillMode_t uplo, const int n,
    const aclblasComplex* alpha,
    const aclblasComplex* x, const int incx,
    const aclblasComplex* y, const int incy,
    aclblasComplex* ap);
```

### Host 侧

按顺序检查，遇到非法参数立即返回。

| 顺序 | 条件或操作 | 结果 |
| --- | --- | --- |
| 1 | handle 为空 | HANDLE_IS_NULLPTR |
| 2 | n<0 | INVALID_VALUE |
| 3 | alpha 为空 | INVALID_VALUE |
| 4 | uplo 非法 | INVALID_ENUM |
| 5 | incx 或 incy 为 0、INT_MIN | INVALID_VALUE |
| 6 | n=0 | SUCCESS，不访问 x/y/AP |
| 7 | x、y、AP 任一为空 | INVALID_VALUE |
| 8 | 向量或 AP 的字节跨度溢出 | INVALID_VALUE |
| 9 | 读取 Host/Device α | 失败时返回共享函数的错误状态 |
| 10 | alpha=0 | SUCCESS，AP 不变 |
| 11 | 填充 tiling，发射 Kernel | 发射失败返回 EXECUTION_FAILED |

表中状态码统一带 `ACLBLAS_STATUS_` 前缀。步长转换为 int64 后取绝对值，用 uint64 计算跨度并检查 size_t 范围。

`ReadScalarFromHostOrDevice` 直接读取 Host α。Device α 在绑定 stream 上异步拷贝到 Host，再同步该 stream。Kernel 随后在同一 stream 上异步执行。

使用核数为 `min(AIV 核数, n)`。tiling 保存 n、uplo、核数、α 和步长。接口不申请全局工作空间。

### Kernel 侧

n≤8 使用小规模专用路径，每核直接更新一列，不建立向量索引表。n=1 仅计算对角实部。其余规模按布局选择独立核函数：正单位步长且 n≤2,048 时整段载入 x/y；其中 2B<n≤512 时每批更新两列，合并搬运和同步。其他情况每个行块最多处理 1,024 个复数。B 为使用核数。索引表按实际行数构建，UB 缓冲按路径静态分配。令核号为 b、分组序号为 q、使用核数为 B，列号按以下方式分配，以平衡长短列工作量。

```text
j = q*B + b          q 为偶数
j = q*B + (B-1-b)    q 为奇数
```

各核独占不同列，跳过超出 n 的列。跨行块时按蛇形分配的奇偶组批量缓存本核列元素，负步长反向索引；每核最多缓存 128 列，占 8 KB UB。超出缓存或 DMA 步长范围时复用逐列读取路径。每列处理流程为

1. 复用行块内 x、y 的 UB 数据，读取列元素并计算 `t1=α·conj(y[j])`、`t2=conj(α)·conj(x[j])`。
2. 读取存储三角与行块的交集，以 Muls、Axpy、Add 更新复数分量。
3. 对角元素仅更新实部，虚部置零，再写回 AP。

单位步长直接连续搬运。非单位步长使用 Gather 完成正反向压紧：窗口不超过 4,096 个复数时整块搬运；步长绝对值≤16 时分块连续搬运；更大步长用多块 DMA，每个复数填充到 32 字节 UB 块后压紧。DMA 步长超出 uint32 范围时保留逐元素读取。完整分块行数保持 4 的倍数，保证 UB 地址对齐。

复数乘法使用 `(ac-bd)+(ad+bc)i`。常规用例与 Netlib BLAS 3.10.0 比较；Inf/NaN 专项用例与官方 GPU cuBLAS 冻结输出逐分量比较，cblas 与 GPU 不一致时以 GPU 为准。事件同步采用 `Chpr2WaitEvent<HardEvent EVT>` 封装 FetchEventID、SetFlag、WaitFlag，保留原有同步点。

### 支持硬件与约束

| 硬件 | 验证情况 |
| --- | --- |
| Atlas A2 910B3 | 新版精度 1,000/1,000、GPU 专项 6/6、接口 3/3、性能 200/200 通过 |
| 其他 Atlas A2、Atlas A3 | 共用 arch22 路径，待实机验证 |

调用方保证 Device 缓冲区有效，AP 与输入向量无有害重叠。读取 Device 结果前需同步 stream。不支持广播及步长语义以外的布局。

# 可维可测分析

## 验收标准

| 项目 | 判定方式 |
| --- | --- |
| 常规精度 | 新版 `chpr2_test.csv` 中 1,000 条，以 Netlib BLAS 3.10.0 `cblas_chpr2` 为参考，实虚部分别比较；rtol=atol=2^-13，匹配率≥0.99，单元素绝对误差上限 max(1e-2, 32 ULP) |
| GPU 专项精度 | `chpr2_special_test.csv` 中 6 条，逐分量全部匹配官方 packed complex64 输出；NaN 只匹配 NaN，Inf 只匹配同号 Inf，有限值误差≤2^-13+10×2^-13×abs(golden) |
| 性能 | `msprof op` 采集 `Task Duration(us)`，预热 5 次后取 10 次有效均值，要求 NPU 均值≤GPU 基线/0.8 |
| 内存 | 任务书未设置独立内存性能要求 |

常规精度测试覆盖上下三角、矩阵规模、正负步长、零/特殊 α 和非法参数。6 条 Inf/NaN 用例单独执行，覆盖 n=31、32、33、64、127。另有 Host 手算、空句柄优先级和 Device α 测试。脚本核对官方 CSV、执行名单和 XML，要求无失败、跳过或缺失。

专项测试通过 `CHPR2_GPU_GOLDEN_DIR` 读取官方 `.bin`，通过 `CHPR2_OUTPUT_DIR` 保存 NPU 实际输出 CSV。`run_special.py` 核对 CSV 与 manifest 参数、golden 大小及 SHA-256，执行 6 条 GTest，再调用官方 `compare_gpu_golden.py` 复核全部实虚分量。缺少输出、重复下标、校验不符或任一分量失败均判失败。

### 测试方法

构建与运行方法见代码包 README。每例连续下发 15 次，工具跳过前 5 次，只采后 10 次。缺失、NA 或采样数不符均标记采集失败。

```bash
export CHPR2_MSPROF=1
msprof op --output=prof_case --aic-metrics=BasicInfo \
  --kernel-name=chpr2_arch22_kernel --warm-up=0 \
  --launch-skip-before-match=5 --launch-count=10 \
  ./build-chpr2/test/spr2/chpr2/chpr2_test --gtest_filter='*CsvDriven/TC_PF_1001'
```

设置 `CHPR2_EVENT_PERF=1` 可补充事件计时，每例预热 5 次，再连续计时 10 次。Event 使用作用域对象自动释放。该计时含下发开销，仅用于趋势观察。

本次 HiDevLab 环境使用 msopprof 26.1.0 的可见设备编号适配，适配仅调整采集进程的设备选择，源码和原始 CSV 随自验证材料保存。

## 验证结果

实测版本 `k3a80c44e-s0016e140`，环境为 910B3 / CANN 9.1.0 / Netlib BLAS 3.10.0。本轮沿用优化后的算子实现，更新新版用例及 GPU 专项验证。

| 对象 | 结果 |
| --- | --- |
| 常规精度 | 1,000/1,000 通过，无失败、跳过或缺失 |
| GPU 专项 | 6/6 通过，全部 24,642 个实虚分量匹配官方 cuBLAS golden |
| 独立接口 | 3/3 通过 |
| 200 条事件计时 | 全部执行通过，仅作补充记录 |
| 200 条 kernel 性能 | 全部达标，共 2,000 个有效样本，等权平均时延 77.963 us |

逐例结果、10 次采样、原始 profiler CSV、NPU 专项输出及官方比对日志均已保留。事件计时仅作补充，正式性能结论使用 kernel 耗时。

## 兼容性分析

复用既有 arch22 实现、公共接口、tiling 和标量读取函数。修改范围为 arch22 Host、Kernel 访存与小规模路径、同步辅助封装和对应测试，公共签名及状态码定义保持一致。
