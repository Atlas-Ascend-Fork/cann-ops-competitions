# aclsparseCgpsvInterleavedBatch 算子设计文档（Ascend 950，arch35）

> 依据《aclsparseCgpsvInterleavedBatch_950_task_doc.md》（12 月社区任务）编写，按官方设计模板组织。
> 目标代码仓：https://gitcode.com/cann/ops-sparse （master 分支）。公共声明更新 `include/cann_ops_sparse.h`；实现落于 `sparse/cgpsv_interleaved_batch/arch35/`；测试落于 `test/cgpsv_interleaved_batch/`。
> 对标接口：cuSPARSE `cusparseCgpsvInterleavedBatch_bufferSizeExt` / `cusparseCgpsvInterleavedBatch`。

---

# 需求背景（required）

## 需求来源

CANN 社区 12 月任务「12月社区任务-aclsparseCgpsvInterleavedBatch算子开发(950)」。在昇腾 950 上使用 Ascend C 实现 complex64 多组五对角线性方程求解 `A^(b) x^(b) = rhs^(b)`，提供工作区查询及求解接口，算法固定为 QR（algo=0，正交分解）。系数矩阵由五条对角线 ds/dl/d/du/dw 表示，各系统按“同一方程位置的 batch 元素连续”交错存放，求解结果原地覆盖 RHS。

验收口径（任务书第 3 节）：精度用 ATK 固定 200 条加现场随机 800 条，CPU Golden 为独立 complex128 QR 求解；性能用 203 条固定清单，逐例 GPU Kernel 中位数 / NPU Kernel 中位数 >= 0.3；内存要求 NPU 额外峰值不超过 `max(16 MiB, 1.5 × GPU 额外峰值)`。

## 背景介绍

### aclsparseCgpsvInterleavedBatch 算子实现优化

本算子是 ops-sparse 新增的 complex64 交错批量五对角求解接口，使用 Ascend C（arch35 SIMT 模型）实现，对标 cuSPARSE 的 `cusparseCgpsvInterleavedBatch_bufferSizeExt` 与 `cusparseCgpsvInterleavedBatch`。

| 项目 | 路径 |
| --- | --- |
| 公共接口声明、公共复数类型 | `include/cann_ops_sparse.h` |
| Host 实现 | `sparse/cgpsv_interleaved_batch/arch35/cgpsv_interleaved_batch_host.cpp` |
| Kernel 实现 | `sparse/cgpsv_interleaved_batch/arch35/cgpsv_interleaved_batch_kernel.cpp`、`_kernel.h`、`_tiling_data.h` |
| 算子文档 | `sparse/cgpsv_interleaved_batch/README.md`（含英文版） |
| 测试 | `test/cgpsv_interleaved_batch/`（`CMakeLists.txt`、golden、`arch35/cgpsv_interleaved_batch_test.cpp`、CSV） |
| 接口清单 | `docs/zh/api_list.md`、`docs/en/api_list.md` |

### 现有实现分析

ops-sparse master（基线提交 `cf568b6`）已有的同族能力：

| 接口 | 位置 | 数据类型 | 算法 | 说明 |
| --- | --- | --- | --- | --- |
| aclsparseSgpsvInterleavedBatch / _bufferSizeExt | sparse/gpsv_interleaved_batch/arch35 | FP32 | 仅 algo=0（QR） | SIMT，一线程一系统，Givens 旋转 |
| aclsparseSgtsvInterleavedBatch / _bufferSizeExt | sparse/gtsv_interleaved_batch/arch35 | FP32 | 仅 algo=0 | 三对角交错批量 |
| aclsparseCgtsv2 / _bufferSizeExt | sparse/cgtsv2 | complex64 | 带主元 | 三对角，多右端项，非交错批量 |

公共头当前的复数类型为 `aclsparseComplex`（成员 x/y）及其别名 `aclsparseComplex_t`，尚无任务书要求的 `aclsparseComplex64`（成员 real/imag）。缺口即本任务：complex64 五对角交错批量 QR 求解。

本设计复用 FP32 版 `aclsparseSgpsvInterleavedBatch` 的工程框架（Validate + Launch 拆分、SIMT 一线程一系统、grid-stride 批映射、按行两步 Givens 旋转、128 字节工作区对齐、下发失败查错），在其上扩展 complex64 运算。

### aclsparseCgpsvInterleavedBatch 算子功能分析

| 参数 | 参数含义 | 数据类型 | 存放 | 约束 |
| --- | --- | --- | --- | --- |
| handle | 库句柄及绑定 stream | aclsparseHandle_t | Host | 有效 |
| algo | 求解策略 | int | Host | 仅 0（QR） |
| m | 系统阶数 | int | Host | >= 1 |
| ds | 下第 2 对角线（-2） | aclsparseComplex64* | Device | m*batchCount 个元素；越界分量为 0；求解后不变 |
| dl | 下对角线（-1） | aclsparseComplex64* | Device | m*batchCount 个元素；越界分量为 0；求解后不变 |
| d | 主对角线（0） | aclsparseComplex64* | Device | m*batchCount 个元素；求解后不变 |
| du | 上对角线（+1） | aclsparseComplex64* | Device | m*batchCount 个元素；越界分量为 0；求解后不变 |
| dw | 上第 2 对角线（+2） | aclsparseComplex64* | Device | m*batchCount 个元素；越界分量为 0；求解后不变 |
| x | 右端项 B（输入）、解 X（输出） | aclsparseComplex64* | Device | m*batchCount 个元素；原位更新 |
| batchCount | 系统数 | int | Host | >= 1 |
| pBufferSizeInBytes | 工作区字节数（输出） | size_t* | Host | 可写 |
| pBuffer | 临时工作区 | void* | Device | 不小于查询字节数，128 字节对齐 |

计算公式：对每个 batch b，求解 A^(b) × X^(b) = B^(b)，A^(b) 为 m × m 五对角复矩阵。

输入：ds、dl、d、du、dw、x（右端项 B）。输出：x（解 X）。

交错寻址：`offset(row, batch) = row * batchCount + batch`，逻辑形状 [m, batchCount]，行主序。

# 需求分析（required）

## 需求描述

在 ops-sparse 中新增公共接口 `aclsparseCgpsvInterleavedBatch_bufferSizeExt` 与 `aclsparseCgpsvInterleavedBatch`，使用 Ascend C 实现 complex64 批量五对角方程组 QR 求解（仅 algo=0），交错布局，x 原位更新，五个系数数组逐位不变，工作区查询与执行一致且 128 字节对齐。公共复数类型为 `aclsparseComplex64`（两个 float 成员 real/imag，8 字节）。精度满足任务书混合容差标准，性能逐例不低于 0.3 倍 cuSPARSE，并交付 UT/ST、接口文档与验收适配。

## 需求拆解

1. 公共头：新增 `aclsparseComplex64` 类型（含布局 static_assert）与两个接口声明。
2. Host 侧：参数校验、尺寸与工作区字节溢出检查、工作区大小查询、kernel 下发与下发失败查错，保持 stream 异步语义。
3. Kernel 侧：单次下发完成 QR 求解；交错寻址；Smith 复数除法；hypot 求范数。
4. 契约：仅 algo=0，其他算法值明确拒绝；系数数组求解后逐位不变；x 原位覆盖；批间隔离。
5. 工作区：查询与执行同一 algo/m/batchCount；128 字节对齐；给出公式与上界。
6. 精度：实部、虚部分别满足混合容差，比例 >= 0.99，最大误差受限。
7. 性能：203 条清单逐例 GPU Kernel / NPU Kernel >= 0.3。
8. 内存：NPU 额外峰值不超过 `max(16 MiB, 1.5 × GPU 额外峰值)`。
9. 工程：UT/ST、算子 README、api_list、PyTorch 验收适配模块（`DECEMBER_NPU_ADAPTER`）。

# 详细设计（required）

## 算子分析

### 数学公式

对每个 batch b，求解 A^(b) × X^(b) = B^(b)，五条对角线 `ds(-2)`、`dl(-1)`、`d(0)`、`du(+1)`、`dw(+2)`，元素位于 `diag[i*batchCount+b]`。

QR 分解（Givens 旋转，与 CPU Golden 同一旋转约定）：

- 对列 i，依次消去 `A(i+1,i)`（距离 1）与 `A(i+2,i)`（距离 2）。作用在第 u、v 行上的旋转为 `[cos, sin; -conj(sin), cos]`，其中 `norm = hypot(abs(a), abs(v0))`，`cos = abs(a)/norm`，`sin = (a/abs(a))*conj(v0)/norm`，a 为第 u 行对角元，v0 为待消去元素。
- 按行等价展开：对第 i 行，先对第 i-2、i 行旋转消去 `A(i,i-2)`（i >= 2），再对第 i-1、i 行旋转消去 `A(i,i-1)`（i >= 1）。
- 填充使 R 的上三角带宽为 4：`R(i,i)`、`R(i,i+1)`、`R(i,i+2)`、`R(i,i+3)`、`R(i,i+4)`。
- 回代：`X_i = (B'_i - R(i,i+1)*X_(i+1) - R(i,i+2)*X_(i+2) - R(i,i+3)*X_(i+3) - R(i,i+4)*X_(i+4)) / R(i,i)`。

### 支持数据类型

complex64（实部、虚部均为 float32，公共类型 `aclsparseComplex64`，8 字节）。计算全程使用 float32 分量运算。

### 支持形状

m >= 1，batchCount >= 1；ds/dl/d/du/dw/x 均为 m*batchCount 个元素的一维交错数组（逻辑形状 [m, batchCount]，行主序）。m*batchCount 及工作区字节数均须无溢出，否则拒绝。

## 算子实现

### 实现方案

总体流程：`bufferSizeExt` 查询工作区，调用方按 128 字节对齐分配，`aclsparseCgpsvInterleavedBatch` 校验后单次 kernel 下发完成“QR 分解 + 右端项更新 + 回代”。一次接口调用只对应一个设备 kernel，中间不落回 Host、不做 Host 与 Device 之间的拷贝，行间依赖全部保持在 kernel 内部。

#### 3.2.1 host侧设计：

结构沿用 FP32 版的 Validate + Launch 拆分，接口入口只校验 handle 并委托。

（1）参数校验与错误码

| 条件 | 返回码 |
| --- | --- |
| handle 为空 | ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR |
| algo 不在 {0,1,2} 范围（明确拒绝） | ACL_SPARSE_STATUS_INVALID_VALUE |
| algo 为 1 或 2（本任务仅支持 QR，明确拒绝，不替代） | ACL_SPARSE_STATUS_NOT_SUPPORTED |
| m < 1 或 batchCount < 1 | ACL_SPARSE_STATUS_INVALID_VALUE |
| m*batchCount 或工作区字节数溢出（在地址访问前拒绝） | ACL_SPARSE_STATUS_INVALID_VALUE |
| pBufferSizeInBytes 为空 | ACL_SPARSE_STATUS_INVALID_VALUE |
| 求解接口 ds/dl/d/du/dw/x 为空指针 | ACL_SPARSE_STATUS_INVALID_VALUE |
| m > 1 且 pBuffer 为空，或 pBuffer 未 128 字节对齐 | ACL_SPARSE_STATUS_INVALID_VALUE |
| 获取核数失败 | ACL_SPARSE_STATUS_INTERNAL_ERROR |
| kernel 下发失败（aclrtPeekAtLastError 捕获） | ACL_SPARSE_STATUS_EXECUTION_FAILED |

设备、shape/dtype、别名（各数组不得重叠）由 PyTorch 验收适配层检查；裸 C 接口的 pBuffer 容量无法由指针推断，按约束处理，并在 UT 中以尾部 canary 验证实现不越界。

（2）工作区查询（结果向上取整到 128 字节，m=1 时为 0）

| algo | 工作区内容 | 字节数 |
| --- | --- | --- |
| 0 QR | R(i,i)、R(i,i+1)、R(i,i+2)、R(i,i+3)、R(i,i+4)（5 个 complex64 数组；B' 直接写入 x） | 40*m*batchCount |

代表用例规模下：m=1024、batchCount=256 与 m=4096、batchCount=64 时为 10,485,760 字节（10 MiB），远小于 112 MiB 的 L2 容量。

（3）tiling 策略

- 分核策略：SIMT 模型，一线程一系统，每 block 64 线程；`numBlocks = min(ceil(batchCount/64), AIV 核数)`，kernel 内以 grid-stride 遍历全部 batch，优先用满核。相邻线程访问相邻地址，自然合并访存。
- 核心数量通过 `GetAivCoreCount()` 获取；本算子为 SIMT 寄存器驻留型，不使用 UB 分块。
- TilingData 只含 m、batchCount；线程级状态（相邻两行的 R 元素、右端项）全部驻留寄存器。

（4）tilingkey 规划策略

- 仅 algo=0 一条路径，不设 tiling 分支；非法或未支持的 algo 已在 Host 侧拒绝，不会静默替换为其他算法。

（5）异步与错误处理

- 使用 handle 绑定的 stream 下发，Host 侧不同步、不读回、不添加设备全局同步；下发前清除 last error，下发后 Peek，失败返回 EXECUTION_FAILED。

#### 3.2.2 kernel侧设计：

调用链：kernel_do → kernel<<<numBlocks, nullptr, stream>>> → Launcher::Init / Process → asc_vf_call 进入 SIMT 计算函数。

（1）Init 阶段：保存 GM 指针（ds/dl/d/du/dw/x/pBuffer）与 m、batchCount、gridStride；线程按 `myBatch = blockIdx.x*64 + threadIdx.x` 映射到系统，越界线程直接返回。

（2）Process 阶段（每个线程对一个系统顺序完成）：

- 寻址：`idx = row*batchCount + myBatch`，用 int64 递增/递减索引，循环内不做乘法。
- 复数表示与运算：`aclsparseComplex64` 以两个 float 分量放入寄存器；加减乘内联展开；除法统一用 Smith 复数除法（分情况缩放，减少中间计算溢出）：

```text
// (a + b*i) / (c + d*i)
if abs(c) >= abs(d): t = d / c; den = c + d*t; re = (a + b*t) / den; im = (b - a*t) / den
else:                t = c / d; den = c*t + d; re = (a*t + b) / den; im = (b*t - a) / den
```

- 条件选择：以 `m == 1` 为首分支（`X_0 = B_0 / d_0`，不访问工作区）；`m == 2` 只需一次旋转；其余进入按行两步旋转与回代。

```text
// algo=0，按行消元；rot(u, v) 表示对第 u、v 行作用 Givens 旋转并消去 v 的首元素
row0 = (d[0], du[0], dw[0]); row1 = (dl[1], d[1], du[1], dw[1])
rot(row0, row1); storeR(0, row0)
for i = 2..m-1:
    rowi = (ds[i], dl[i], d[i], du[i], dw[i])
    rot(prev2, rowi); storeR(i-2, prev2)    // 消去 A(i,i-2)，行 i-2 定型
    rot(prev1, rowi); storeR(i-1, prev1)    // 消去 A(i,i-1)，行 i-1 定型
    (prev2, prev1) = (prev1, rowi)
storeR(m-2, prev2); storeR(m-1, prev1)
for i = m-1..0:
    x[i] = SmithDiv(x[i] - R1[i]*x[i+1] - R2[i]*x[i+2] - R3[i]*x[i+3] - R4[i]*x[i+4], R0[i])
```

- 旋转细节：每步一次 hypot 求范数；cos 为实数、sin 为复数；`norm = 0` 时取 `cos = 1, sin = 0`，`a = 0` 时取 `cos = 0, sin = conj(v0)/norm`。
- 回代边界：`i+k >= m` 的上对角项为 0，不读取越界地址。

（3）契约与特殊值

- 输入保护：kernel 对 ds/dl/d/du/dw 只读；分解中间量只写寄存器或工作区，右端项更新只写 x。
- 奇异/非有限输入：不设保护，按 IEEE-754 除零、NaN/Inf 自然传播；诊断用例只记录分类，不纳入普通精度通过率。各系统由独立线程处理，异常批不影响同批其他系统。
- 确定性：单线程内运算顺序固定，同一输入两次调用结果逐位一致。

## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Ascend 950PR（A5，DAV_3510，arch35） | √（正式验收） |
| Ascend 950DT（A5，DAV_3510，arch35） | √（功能适配，分别记录） |
| Atlas A2/A3（arch22） | ×（本任务不涉及） |

## 算子约束限制

- 仅支持 complex64；交错布局 `offset(row,batch) = row*batchCount+batch`，不转置、不重排。
- 对角分量对应列 `i+offset` 超出 [0,m) 时置零，由调用方保证。
- 仅支持 algo=0（QR）；转置、非交错布局、分组独立尺寸、广播、多 RHS 不在范围，均明确拒绝。
- 求解接口系数指针为可写签名（对标 cuSPARSE ABI），实现不修改其内容。
- pBuffer 不小于查询字节数、128 字节对齐、与输入输出不重叠；容量不足无法由接口检测，属调用方契约。
- 原生 C 接口不校验指针所在设备与张量元数据，由调用方或 PyTorch 适配层保证。

# 可维可测分析

## 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度标准 | 实部、虚部分别判定：`abs(actual-golden) <= 2^-13 + 2^-13*abs(golden)` 的比例 >= 0.99，最大有限绝对误差不超过 `max(1e-2, 32*ULP(g_low))`；Golden 为独立 CPU complex128 QR 求解；五个系数数组逐位不变。ATK 固定 200 条加随机 800 条 | 任务书 §3.2、混合容差标准 |
| 性能标准 | 203 条固定清单，逐例 GPU Kernel 中位数 / NPU Kernel 中位数 >= 0.3；预热 >= 10 次、采样 >= 30 次；Event 仅作参考 | 任务书 §3.3 |
| 内存标准 | NPU 额外峰值不超过 `max(16 MiB, 1.5 × GPU 额外峰值)`；I/O 超过 500 MiB 的专项（m=4096，batchCount=4096）按路线 1 举证 | 任务书 §3.4 |

精度分析：QR 为正交变换，不放大误差；全程 float32 分量运算，误差随 m 累积，相对 2^-13 的容差有余量（以实测为准）。

性能反算（任务书代表用例，I/O 字节 = 48*m*batchCount）：

| 用例 | m / batchCount | GPU Kernel（µs） | 每行步耗时（µs） | 隐含带宽 | NPU 上限（µs，GPU/0.3） |
| --- | --- | ---: | ---: | ---: | ---: |
| P-001 | 4096 / 32 | 3118.0585 | 0.76 | 2.0 GB/s | 10393.5 |
| P-002 | 16384 / 8 | 12612.1560 | 0.77 | 0.5 GB/s | 42040.5 |
| P-003 | 1024 / 256 | 818.5750 | 0.80 | 15.4 GB/s | 2728.6 |

GPU 标杆隐含带宽远低于 HBM 峰值，属于串行延迟受限型；优化方向是压缩每行步的依赖链延迟（寄存器驻留、单 kernel），而非提高带宽利用率。

测试方案：

- ST（GTest + CSV，`ops_sparse_add_gtest_tests` 注册）：功能矩阵 m ∈ {1,2,3,7,63,257,1023} × batchCount ∈ {1,3,16,64}；专项覆盖交错 offset、端点置零、非法 algo（-1、1、2、3）、m/batchCount 边界、尺寸与工作区溢出、空指针、空工作区与非 128 字节对齐、工作区不足（尾部 canary）、系数不变、RHS 原位覆盖、重复调用与多 stream。
- Golden：独立 CPU complex128 五对角 QR 求解加残差复核，不复用设备实现。
- 验收工程：`atk case` / `atk task` 运行固定 200 与随机 800；`collect_gpu.py` / `collect_npu.py` / `compare_gpu_npu.py` 采集并比较 203 条性能与内存；PyTorch 适配模块（`DECEMBER_NPU_ADAPTER`）封装两个 C 接口，调用路径内不做 Host 与 Device 之间的拷贝。
- ACC-001/002/003 三条代表用例分别为 (m=7, batchCount=3)、(m=1023, batchCount=16)、(m=257, batchCount=64)。

## 兼容性分析

新增接口与新增类型，不修改任何既有接口的行为与签名。

- 公共头新增 `aclsparseComplex64`（成员 real/imag，static_assert 大小 8 字节、偏移 0/4），与既有 `aclsparseComplex`（成员 x/y）二进制布局一致，互不影响；若同批次任务已合入该类型则直接复用。
- FP32 版 `aclsparseSgpsvInterleavedBatch` 目录与行为不变；complex64 版独立放在 `sparse/cgpsv_interleaved_batch/`。
- 接口签名严格按任务书：求解接口系数指针保持非 const（对标 cuSPARSE ABI）。
- 仅在 arch35（950PR/950DT）提供实现，A2/A3 不涉及。
- 代码合入 ops-sparse master，按 CONTRIBUTING 流程提交 PR：`sparse/<op>/` 不放 CMakeLists，源文件自动收集；`test/<op>/CMakeLists.txt` 必须提供。
