# aclsparseCgtsvInterleavedBatch 算子设计文档（Ascend 950，arch35）

> 依据《aclsparseCgtsvInterleavedBatch_950_task_doc.md》（12 月社区任务）编写，按官方设计模板组织。
> 目标代码仓：https://gitcode.com/cann/ops-sparse （master 分支）。公共声明更新 `include/cann_ops_sparse.h`；实现落于 `sparse/cgtsv_interleaved_batch/arch35/`；测试落于 `test/cgtsv_interleaved_batch/`。
> 对标接口：cuSPARSE `cusparseCgtsvInterleavedBatch_bufferSizeExt` / `cusparseCgtsvInterleavedBatch`。

---

# 需求背景（required）

## 需求来源

CANN 社区 12 月任务「12月社区任务-aclsparseCgtsvInterleavedBatch算子开发(950)」。使用 Ascend C 在昇腾 950 上实现 complex64 批量三对角线性方程组求解 A × X = B：系数矩阵由三条对角线 dl/d/du 表示，各系统按“同一方程位置的 batch 元素连续”交错存放，右端项在 x 的原地址原位更新为解。支持三种算法：algo=0 Thomas（无主元）、algo=1 部分选主元 LU、algo=2 QR。提供工作区查询与求解两个公共接口。

验收口径（任务书第 3 节）：精度用 ATK 固定 200 条加现场随机 800 条，CPU Golden 为独立 complex128 求解；性能用 203 条固定清单，逐例 GPU Kernel 中位数 / NPU Kernel 中位数 >= 0.3；内存要求 NPU 额外峰值不超过 `max(16 MiB, 1.5 × GPU 额外峰值)`。

## 背景介绍

### aclsparseCgtsvInterleavedBatch 算子实现优化

本算子是 ops-sparse 新增的 complex64 交错批量三对角求解接口，使用 Ascend C（arch35 SIMT 模型）实现，对标 cuSPARSE 的 `cusparseCgtsvInterleavedBatch_bufferSizeExt` 与 `cusparseCgtsvInterleavedBatch`。

| 项目 | 路径 |
| --- | --- |
| 公共接口声明、公共复数类型 | `include/cann_ops_sparse.h` |
| Host 实现 | `sparse/cgtsv_interleaved_batch/arch35/cgtsv_interleaved_batch_host.cpp` |
| Kernel 实现 | `sparse/cgtsv_interleaved_batch/arch35/cgtsv_interleaved_batch_kernel.cpp`、`_kernel.h`、`_tiling_data.h` |
| 算子文档 | `sparse/cgtsv_interleaved_batch/README.md`（含英文版） |
| 测试 | `test/cgtsv_interleaved_batch/`（`CMakeLists.txt`、golden、`arch35/cgtsv_interleaved_batch_test.cpp`、CSV） |
| 接口清单 | `docs/zh/api_list.md`、`docs/en/api_list.md` |

### 现有实现分析

ops-sparse master（基线提交 `cf568b6`）已有的同族能力：

| 接口 | 位置 | 数据类型 | 算法 | 说明 |
| --- | --- | --- | --- | --- |
| aclsparseSgtsvInterleavedBatch / _bufferSizeExt | sparse/gtsv_interleaved_batch/arch35 | FP32 | 仅 algo=0 | SIMT，一线程一系统；algo=1/2 返回 NOT_SUPPORTED |
| aclsparseSgpsvInterleavedBatch / _bufferSizeExt | sparse/gpsv_interleaved_batch/arch35 | FP32 | - | 五对角交错批量求解 |
| aclsparseCgtsv2 / _bufferSizeExt | sparse/cgtsv2 | complex64 | 带主元 | 多右端项，非交错批量 |

公共头当前的复数类型为 `aclsparseComplex`（成员 x/y）及其别名 `aclsparseComplex_t`，尚无任务书要求的 `aclsparseComplex64`（成员 real/imag）。缺口即本任务：complex64 交错批量求解，并补齐 algo=1、algo=2 两条算法路径。

本设计复用 FP32 版 `aclsparseSgtsvInterleavedBatch` 的工程框架（Validate + Launch 拆分、SIMT 一线程一系统、grid-stride 批映射、128 字节工作区对齐、下发失败查错），在其上扩展 complex64 运算与两种带主元/正交的算法。

### aclsparseCgtsvInterleavedBatch 算子功能分析

| 参数 | 参数含义 | 数据类型 | 存放 | 约束 |
| --- | --- | --- | --- | --- |
| handle | 库上下文及绑定 stream | aclsparseHandle_t | Host | 有效 |
| algo | 求解策略 | int | Host | 0 Thomas，1 部分选主元 LU，2 QR |
| m | 系统阶数 | int | Host | >= 1 |
| dl | 下对角线 | aclsparseComplex64* | Device | m*batchCount 个元素；dl[batch]=0；求解后不变 |
| d | 主对角线 | aclsparseComplex64* | Device | m*batchCount 个元素；求解后不变 |
| du | 上对角线 | aclsparseComplex64* | Device | m*batchCount 个元素；du[(m-1)*batchCount+batch]=0；求解后不变 |
| x | 右端项 B（输入）、解 X（输出） | aclsparseComplex64* | Device | m*batchCount 个元素；原位更新 |
| batchCount | 系统数 | int | Host | >= 1 |
| bufferSizeInBytes | 工作区字节数（输出） | size_t* | Host | 非空 |
| workspace | 临时工作区 | void* | Device | 不小于查询字节数，128 字节对齐 |

计算公式：对每个 batch k，求解 A^(k) × X^(k) = B^(k)，A^(k) 为 m × m 三对角复矩阵。

输入：dl、d、du、x（右端项 B）。输出：x（解 X）。

交错寻址：`offset(row, batch) = row * batchCount + batch`，逻辑形状 [m, batchCount]，行主序。

# 需求分析（required）

## 需求描述

在 ops-sparse 中新增公共接口 `aclsparseCgtsvInterleavedBatch_bufferSizeExt` 与 `aclsparseCgtsvInterleavedBatch`，使用 Ascend C 实现 complex64 批量三对角方程组求解，支持 Thomas、部分选主元 LU、QR 三种算法，交错布局，x 原位更新，系数输入保持不变，工作区查询与执行使用同一 algo/m/batchCount 且 128 字节对齐。公共复数类型为 `aclsparseComplex64`（两个 float 成员 real/imag，8 字节）。精度满足任务书混合容差标准，性能逐例不低于 0.3 倍 cuSPARSE，并交付 UT/ST、接口文档与验收适配。

## 需求拆解

1. 公共头：新增 `aclsparseComplex64` 类型（含布局 static_assert）与两个接口声明。
2. Host 侧：参数校验、尺寸乘积溢出检查、按 algo 的工作区大小查询、kernel 下发与下发失败查错，保持 stream 异步语义。
3. Kernel 侧：单次下发完成三种算法；交错寻址；Smith 复数除法；QR 用 hypot；Thomas 条件选择与递推。
4. 契约：非法 algo 明确拒绝、不静默替换；dl/d/du 求解后逐元素不变；x 原位覆盖；批间隔离。
5. 工作区：查询与执行同一 algo/m/batchCount；128 字节对齐；按 algo 分别给出公式与上界。
6. 精度：实部、虚部分别满足混合容差，比例 >= 0.99，最大误差受限。
7. 性能：203 条清单逐例 GPU Kernel / NPU Kernel >= 0.3。
8. 内存：NPU 额外峰值不超过 `max(16 MiB, 1.5 × GPU 额外峰值)`。
9. 工程：UT/ST、算子 README、api_list、PyTorch 验收适配模块（`DECEMBER_NPU_ADAPTER`）。

# 详细设计（required）

## 算子分析

### 数学公式

对每个 batch k（k = 0 … batchCount-1），求解 A^(k) × X^(k) = B^(k)：

- `A(i,i-1) = dl[i*batchCount+k]`，`A(i,i) = d[i*batchCount+k]`，`A(i,i+1) = du[i*batchCount+k]`，`B(i) = x[i*batchCount+k]`。

下文记 a_i、b_i、c_i、r_i 分别为 dl_i、d_i、du_i、x_i（省略 batch 下标），复数运算在 float32 分量上完成。

（1）algo=0 Thomas（无主元，w 形式）

- 前向：`d'_0 = b_0`，`r'_0 = r_0`；i = 1 … m-1：`w_i = a_i / d'_(i-1)`，`d'_i = b_i - w_i*c_(i-1)`，`r'_i = r_i - w_i*r'_(i-1)`。
- 回代：`X_(m-1) = r'_(m-1) / d'_(m-1)`；i = m-2 … 1：`X_i = (r'_i - c_i*X_(i+1)) / d'_i`；`X_0 = (r'_0 - c_0*X_1) / b_0`。

（2）algo=1 部分选主元 LU（增广矩阵逐行消元，右端项同步更新）

- i = 1 … m-1：比较 `abs(A(i,i-1))` 与当前主元 `abs(A(i-1,i-1))`，模较大者所在行置于第 i-1 行（行交换，上三角带宽增至 2）；`w_i = A(i,i-1) / pivot`；第 i 行减去 w_i 倍第 i-1 行。
- 回代：`X_i = (r'_i - U(i,i+1)*X_(i+1) - U(i,i+2)*X_(i+2)) / U(i,i)`。

（3）algo=2 QR（Givens 旋转消去下对角，与 CPU Golden 同一旋转约定）

- i = 1 … m-1：对第 i-1、i 行作用旋转 `[cos, sin; -conj(sin), cos]`，其中 `norm = hypot(abs(A(i-1,i-1)), abs(A(i,i-1)))`，`cos = abs(A(i-1,i-1))/norm`，`sin = (A(i-1,i-1)/abs(A(i-1,i-1)))*conj(A(i,i-1))/norm`；消去 A(i,i-1)，R 的上三角带宽为 2。
- 回代同（2）。

### 支持数据类型

complex64（实部、虚部均为 float32，公共类型 `aclsparseComplex64`，8 字节）。计算全程使用 float32 分量运算。

### 支持形状

m >= 1，batchCount >= 1；dl/d/du/x 均为 m*batchCount 个元素的一维交错数组（逻辑形状 [m, batchCount]，行主序）。m*batchCount 须在 int32 可表示范围内，否则按尺寸乘积溢出拒绝。

## 算子实现

### 实现方案

总体流程：`bufferSizeExt` 查询工作区，调用方按 128 字节对齐分配，`aclsparseCgtsvInterleavedBatch` 校验后单次 kernel 下发完成“分解 + 右端项更新 + 回代”。一次接口调用只对应一个设备 kernel，中间不落回 Host、不做 Host 与 Device 之间的拷贝，行间依赖全部保持在 kernel 内部。

#### 3.2.1 host侧设计：

结构沿用 FP32 版的 Validate + Launch 拆分，接口入口只校验 handle 并委托。

（1）参数校验与错误码

| 条件 | 返回码 |
| --- | --- |
| handle 为空 | ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR |
| algo 不属于 {0,1,2}（明确拒绝，不以其他算法替代） | ACL_SPARSE_STATUS_INVALID_VALUE |
| m < 1 或 batchCount < 1 | ACL_SPARSE_STATUS_INVALID_VALUE |
| m*batchCount 超出 int32 范围（尺寸乘积溢出，在地址访问前拒绝） | ACL_SPARSE_STATUS_INVALID_VALUE |
| bufferSizeInBytes 为空 | ACL_SPARSE_STATUS_INVALID_VALUE |
| 求解接口 dl/d/du/x 为空指针 | ACL_SPARSE_STATUS_INVALID_VALUE |
| m > 1 且 workspace 为空，或 workspace 未 128 字节对齐 | ACL_SPARSE_STATUS_INVALID_VALUE |
| 获取核数失败 | ACL_SPARSE_STATUS_INTERNAL_ERROR |
| kernel 下发失败（aclrtPeekAtLastError 捕获） | ACL_SPARSE_STATUS_EXECUTION_FAILED |

设备、shape/dtype、别名（dl/d/du/x 不得重叠）由 PyTorch 验收适配层检查；裸 C 接口的 workspace 容量无法由指针推断，按约束处理，并在 UT 中以尾部 canary 验证实现不越界。

（2）工作区查询（结果向上取整到 128 字节，m=1 时为 0）

| algo | 工作区内容 | 字节数 |
| --- | --- | --- |
| 0 Thomas | d'（1 个 complex64 数组；r' 直接写入 x） | 8*m*batchCount |
| 1 LU | U(i,i)、U(i,i+1)、U(i,i+2)（3 个数组；r' 写入 x） | 24*m*batchCount |
| 2 QR | R(i,i)、R(i,i+1)、R(i,i+2)（3 个数组；r' 写入 x） | 24*m*batchCount |

203 条性能用例的最大规模（m=4096，batchCount=64）下，algo=1/2 的工作区为 6,291,456 字节（6 MiB），远小于 112 MiB 的 L2 容量。

（3）tiling 策略

- 分核策略：SIMT 模型，一线程一系统，每 block 64 线程；`numBlocks = min(ceil(batchCount/64), AIV 核数)`，kernel 内以 grid-stride 遍历全部 batch，优先用满核。相邻线程访问相邻地址，自然合并访存。
- 核心数量通过 `GetAivCoreCount()` 获取；本算子为 SIMT 寄存器驻留型，不使用 UB 分块。
- TilingData 只含 m、batchCount；线程级状态（d'、U/R 当前行、右端项）全部驻留寄存器，跨行依赖不经过 GM 往返。

（4）tilingkey 规划策略

- 以 algo 作为 tiling key（0/1/2）：Host 按 algo 选择 kernel 入口，热循环内不出现按步分支；非法 algo 已在 Host 侧拒绝，不会静默替换为其他算法。

（5）异步与错误处理

- 使用 handle 绑定的 stream 下发，Host 侧不同步、不读回；下发前清除 last error，下发后 Peek，失败返回 EXECUTION_FAILED。

#### 3.2.2 kernel侧设计：

调用链：kernel_do → kernel<<<numBlocks, nullptr, stream>>> → Launcher::Init / Process → asc_vf_call 进入 SIMT 计算函数。

（1）Init 阶段：保存 GM 指针（dl/d/du/x/workspace）与 m、batchCount、gridStride；线程按 `myBatch = blockIdx.x*64 + threadIdx.x` 映射到系统，越界线程直接返回。

（2）Process 阶段（每个线程对一个系统顺序完成）：

- 寻址：`idx = row*batchCount + myBatch`，用 int64 递增/递减索引，循环内不做乘法。
- 复数表示与运算：`aclsparseComplex64` 以两个 float 分量放入寄存器；加减乘内联展开；除法统一用 Smith 复数除法（分情况缩放，减少中间计算溢出）：

```text
// (a + b*i) / (c + d*i)
if abs(c) >= abs(d): t = d / c; den = c + d*t; re = (a + b*t) / den; im = (b - a*t) / den
else:                t = c / d; den = c*t + d; re = (a*t + b) / den; im = (b*t - a) / den
```

- Thomas 条件选择与递推：以 `m == 1` 为首分支（`X_0 = B_0 / d_0`，不访问工作区），其余进入前向与回代两条依赖链。

```text
// algo=0
pd = d[0]; pb = x[0]
for i = 1..m-1:
    w = SmithDiv(dl[i], pd);  pd = d[i] - w*du[i-1];  pb = x[i] - w*pb
    wsD[i] = pd;  x[i] = pb
xn = SmithDiv(pb, pd);  x[m-1] = xn
for i = m-2..1:  xn = SmithDiv(x[i] - du[i]*xn, wsD[i]);  x[i] = xn
x[0] = SmithDiv(x[0] - du[0]*xn, d[0])
```

- 部分选主元 LU：主元比较用模方（re^2+im^2），免开方；行交换只交换寄存器内的四元组，不回写输入。

```text
// algo=1
(piv, u1, u2, bp) = (d[0], du[0], 0, x[0])
for i = 1..m-1:
    (a, b, c, r) = (dl[i], d[i], du[i], x[i])
    if abs2(a) > abs2(piv): swap(piv, a); swap(u1, b); swap(u2, c); swap(bp, r)
    w = SmithDiv(a, piv);  b = b - w*u1;  c = c - w*u2;  r = r - w*bp
    storeU(i-1, piv, u1, u2)
    x[i] = r;  (piv, u1, u2, bp) = (b, c, 0, r)
storeU(m-1, piv, 0, 0);  xn = SmithDiv(bp, piv);  x[m-1] = xn
for i = m-2..0:  xn = SmithDiv(x[i] - U1[i]*xn - U2[i]*x[i+2], U0[i]);  x[i] = xn
```

- QR：每步一次 hypot 求范数；cos 为实数、sin 为复数；`norm = 0` 时取 `cos = 1, sin = 0`，`A(i-1,i-1) = 0` 时取 `cos = 0, sin = conj(a)/norm`。

```text
// algo=2
(r0, r1, r2, br) = (d[0], du[0], 0, x[0])
for i = 1..m-1:
    (a, b, c, r) = (dl[i], d[i], du[i], x[i])
    norm = hypot(abs(r0), abs(a));  cos = abs(r0)/norm;  sin = r0*conj(a)/(abs(r0)*norm)
    storeR(i-1, r0*cos + a*sin, r1*cos + b*sin, r2*cos + c*sin)
    nr0 = -conj(sin)*r1 + b*cos;  nr1 = -conj(sin)*r2 + c*cos
    br = -conj(sin)*br + r*cos;  x[i] = br
    (r0, r1, r2) = (nr0, nr1, 0)
storeR(m-1, r0, 0, 0);  x[m-1] = SmithDiv(br, r0)
for i = m-2..0:  xn = SmithDiv(x[i] - R1[i]*xn - R2[i]*x[i+2], R0[i]);  x[i] = xn
```

- 回代边界：LU/QR 的第二上对角在末行为 0，`i+2 >= m` 时不读取越界地址。

（3）契约与特殊值

- 输入保护：kernel 对 dl/d/du 只读；分解中间量只写寄存器或工作区，右端项更新只写 x。
- 奇异/非有限输入：不设主元保护，按 IEEE-754 除零、NaN/Inf 自然传播；诊断用例（NaN/Inf 右端项、奇异批）只记录分类，不纳入普通精度通过率。各系统由独立线程处理，异常批不影响同批其他系统。
- 确定性：单线程内运算顺序固定，同一输入两次调用结果逐位一致。

## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Ascend 950PR（A5，DAV_3510，arch35） | √（正式验收） |
| Ascend 950DT（A5，DAV_3510，arch35） | √（功能适配，分别记录） |
| Atlas A2/A3（arch22） | ×（本任务不涉及） |

## 算子约束限制

- 仅支持 complex64；交错布局 `offset(row,batch) = row*batchCount+batch`，与 StridedBatch 不同，验收直接传入交错数据，不转置、不重排。
- `dl[batch]=0`、`du[(m-1)*batchCount+batch]=0` 由调用方保证。
- algo 仅取 0/1/2；algo=0 无主元，不承诺任意矩阵稳定，奇异或对微小误差敏感的输入单独记录。
- 求解接口 dl/d/du 为可写指针签名（对标 cuSPARSE ABI），实现不修改其内容。
- workspace 不小于查询字节数且 128 字节对齐；容量不足无法由接口检测，属调用方契约。
- 原生 C 接口不校验指针所在设备与张量元数据，由调用方或 PyTorch 适配层保证。

# 可维可测分析

## 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度标准 | 实部、虚部分别判定：`abs(actual-golden) <= 2^-13 + 2^-13*abs(golden)` 的比例 >= 0.99，最大有限绝对误差不超过 `max(1e-2, 32*ULP(g_low))`；Golden 为独立 CPU complex128 求解；系数输入逐元素不变。ATK 固定 200 条（ordinary 160、special 32、invalid 8）加随机 800 条 | 任务书 §3.2、混合容差标准 |
| 性能标准 | 203 条固定清单，逐例 GPU Kernel 中位数 / NPU Kernel 中位数 >= 0.3；预热 >= 10 次、采样 >= 30 次；Event 仅作参考 | 任务书 §3.3 |
| 内存标准 | NPU 额外峰值不超过 `max(16 MiB, 1.5 × GPU 额外峰值)`；I/O 超过 500 MiB 的专项（m=4096，batchCount=4096，algo=0）按路线 1 举证 | 任务书 §3.4 |

精度分析：验收矩阵为严格对角占优，Thomas 在该类矩阵上稳定；三种算法全程 float32 分量运算，误差随 m 累积，相对 2^-13 的容差有余量（以实测为准）。

性能反算（任务书代表用例，I/O 字节 = 32*m*batchCount）：

| 用例 | m / batchCount / algo | GPU Kernel（µs） | 每行步耗时（µs） | 隐含带宽 | NPU 上限（µs，GPU/0.3） |
| --- | --- | ---: | ---: | ---: | ---: |
| P-001 | 1024 / 128 / 1 | 439.5590 | 0.43 | 9.5 GB/s | 1465.2 |
| P-002 | 4093 / 64 / 2 | 2539.1475 | 0.62 | 3.3 GB/s | 8463.8 |
| P-003 | 127 / 4096 / 0 | 89.2495 | 0.70 | 186.5 GB/s | 297.5 |

GPU 标杆隐含带宽远低于 HBM 峰值，属于串行延迟受限型；优化方向是压缩每行步的依赖链延迟（寄存器驻留、单 kernel、免开方主元比较），而非提高带宽利用率。

测试方案：

- ST（GTest + CSV，`ops_sparse_add_gtest_tests` 注册）：功能矩阵 m ∈ {1,2,3,16,63,257,2048} × batchCount ∈ {1,2,17,64} × algo ∈ {0,1,2}；专项覆盖交错 offset、非法 algo（-1、3）、m/batchCount 边界、尺寸溢出、空指针、空工作区与非 128 字节对齐、工作区不足（尾部 canary）、系数不变、RHS 原位覆盖、重复调用与多 stream。
- Golden：独立 CPU complex128 带状求解（Givens 旋转 QR）加残差复核，不复用设备实现。
- 验收工程：`atk case` / `atk task` 运行固定 200 与随机 800；`collect_gpu.py` / `collect_npu.py` / `compare_gpu_npu.py` 采集并比较 203 条性能与内存；PyTorch 适配模块（`DECEMBER_NPU_ADAPTER`）封装两个 C 接口，调用路径内不做 Host 与 Device 之间的拷贝。
- ACC-001/002/003 三条代表用例在验收工程中分别绑定 algo=0/1/2。

## 兼容性分析

新增接口与新增类型，不修改任何既有接口的行为与签名。

- 公共头新增 `aclsparseComplex64`（成员 real/imag，static_assert 大小 8 字节、偏移 0/4），与既有 `aclsparseComplex`（成员 x/y）二进制布局一致，互不影响；既有 `aclsparseComplex_t` 及 aclsparseCgtsv2 等接口保持不变。
- FP32 版 `aclsparseSgtsvInterleavedBatch`（algo=1/2 返回 NOT_SUPPORTED）目录与行为不变；complex64 版独立放在 `sparse/cgtsv_interleaved_batch/`。
- 接口签名严格按任务书：求解接口 dl/d/du 保持非 const 指针（对标 cuSPARSE ABI）。
- 仅在 arch35（950PR/950DT）提供实现，A2/A3 不涉及。
- 代码合入 ops-sparse master，按 CONTRIBUTING 流程提交 PR：`sparse/<op>/` 不放 CMakeLists，源文件自动收集；`test/<op>/CMakeLists.txt` 必须提供。
