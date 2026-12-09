# aclsparseCgtsv2StridedBatch 算子设计文档（Ascend 950，arch35）

> 依据《aclsparseCgtsv2StridedBatch_950_task_doc.md》（2026-12 发布）编写，按官方设计模板组织。
> 交付目标仓：https://gitcode.com/cann/ops-sparse （实现 `sparse/cgtsv2_strided_batch/arch35/`，
> 测试 `test/cgtsv2_strided_batch/arch35/`）。

---

# 1. 需求背景（required）

## 1.1 需求来源

CANN 生态 12 月社区任务「aclsparseCgtsv2StridedBatch 算子开发（950）」。在 ops-sparse 仓为
Ascend 950PR / 950DT（DAV-3510，`arch35`）实现 **complex64 批量三对角方程组求解**，
对标 cuSPARSE（CUDA Toolkit 12.6.3）：

| 对标接口 | 语义 |
| --- | --- |
| `cusparseCgtsv2StridedBatch_bufferSizeExt` | 查询 workspace 字节数 |
| `cusparseCgtsv2StridedBatch` | 求解 `batchCount` 个独立三对角系统，解原位覆盖右端项 |

```text
对第 i 个系统（0 <= i < batchCount）：
    A^(i) · x^(i) = b^(i),   A^(i) 为 m×m 复三对角矩阵
    A^(i)[j][j-1] = dl^(i)[j],  A^(i)[j][j] = d^(i)[j],  A^(i)[j][j+1] = du^(i)[j]
    边界契约：dl^(i)[0] = 0，du^(i)[m-1] = 0（算法不引用这两项）

数组按「元素跨度」而不是字节跨度组织：
    arr^(i)[j] := arr_base[i * batchStride + j],  j ∈ [0, m)
    x 缓冲区输入 b^(i)，输出覆盖 x 的前 m 个元素（原位）；batchStride > m 的填充区保持不变
    dl/d/du 为只读输入，逐元素不变
```

| 材料 | 用途 |
| --- | --- |
| 任务书 `aclsparseCgtsv2StridedBatch_950_task_doc.md` | 接口签名（§2.3）、参数/校验语义（§2.4）、精度/性能/内存门槛（§3.2–§3.4）、交付件（§4–§5） |
| `test_cases/accuracy_fixed_200.json`（200 例）、`accuracy.yaml`（随机 800 例）、`suite.json` | 官方精度用例与 ATK 生成/运行入口 |
| `test_cases/official_performance.json`（203 例）+ `performance/gpu_performance_Cgtsv2StridedBatch.csv` | 冻结性能清单与 cuSPARSE GPU Kernel/Event 基线 |
| `test_cases/acceptance_common/`、`test_cases/atk/` | CPU complex128 Golden、ATK 适配、GPU/NPU 采集与对比脚本 |
| ops-sparse master | 工程框架、同族 `gtsv2_strided_batch` 与 `cgtsv2` 先例 |

## 1.2 背景介绍

### 目标仓库现状分析

| 对象 | 现状 | 对本任务的意义 |
| --- | --- | --- |
| `include/cann_ops_sparse.h` | 仅有 `typedef struct aclsparseComplex { float x; float y; } aclsparseComplex;` 与别名 `typedef aclsparseComplex aclsparseComplex_t;`；**全仓检索 `aclsparseComplex64` 为零命中**；`aclsparseCgtsv2StridedBatch` 未声明 | 需新增一条类型别名 + 两条 C ABI 声明；不得另立私有平行 API |
| `sparse/gtsv2_strided_batch/arch35/` | FP32 版 strided batch，CR 算法（纯 UB 路径 m≤2048 + 外层 GM 分块路径），`Gtsv2StridedBatchTilingData` 与 kernel 直调发射 | 算法骨架、tiling 传递、`GetUbSize/GetAivCoreCount` 用法可复用；**但其契约要求 `batchStride % 8 == 0 且 ≥ align8(m_pad)`，本任务不能沿用** |
| `sparse/cgtsv2/arch22|cgtsv2/arch35` | complex64 单系统、多 RHS、部分主元 + PCR；`arch22/cgtsv2_complex_math.h` 提供 Smith 复除、float-pair 高精度原语 | 复数运算与精度/ATK 经验可复用；无「多系统 × stride」维度 |
| `sparse/common/aclsparse_host_utils.h` | `GetUbSize()`、`GetAivCoreCount()`、`CeilDiv` | Host 侧容量查询与分核计算直接沿用 |
| `test/gtsv2_strided_batch/`、`test/cgtsv2/` | CSV 驱动 GTest + golden 头 + `ops_sparse_add_gtest_tests` 注册 | 新建测试工程时按同结构搭建 |

### 功能缺口与本任务差异点

**complex64 × strided batch 组合在仓内完全缺失**：FP32 版没有复数语义，Cgtsv2 没有批量系统维度。
相对两个先例的差异即主要工作量：

1. **复数与批量正交叠加**：Cgtsv2 的多 RHS 共用一个 A，本任务每个 batch 有独立的三对角系数与 RHS，
   需要按 batch 维切分并行、按 m 维向量化；
2. **stride 契约更宽**：接口只要求 `batchStride >= m`（元素计）。冻结 203 例中 **130 例的 batch 起始
   地址不是 32B 对齐**（`batchStride % 4 != 0` 时 `8*stride % 32 != 0`），**127 例的 `m*8` 不是 32B 整数倍**，
   因此不能使用常规 `DataCopy`，必须走 950 的 `DataCopyPad` 字节级 offset 通路
   （GM→UB 源地址 1 字节对齐、UB→GM 目的地址无对齐约束，见 `cankao/9.3.0` `DataCopyPad_GMToUB.md`
   / `DataCopyPad_UBToGM.md`）；
3. **原位写回与填充区保护强耦合**：只写各系统前 m 个元素，禁止写对齐扩展窗口（否则相邻 batch 的
   尾部/解会被覆盖）；
4. **workspace 规模硬约束**：需按「在途系统数」而不是 `batchCount` 缩放，才能同时满足
   ≤ 112 MiB（117,440,512 B）与 ≤ 设备实测 L2；
5. **精度口径为分量独立双判据**：实部/虚部分别按 `rtol=atol=2⁻¹³` 统计比例，并单独约束最大有限绝对误差。

# 2. 需求分析（required）

## 2.1 需求描述

输入参数空间：`m ∈ [3, 2^20]`（上界由 workspace 槽位公式导出，见 §3.2.1）×
`batchCount ≥ 1`（203 例覆盖 1/2/3/8/17/32/64/128/256/4096）×
`batchStride ≥ m`（覆盖 `=m`、`=m+1`、`=m+7`、`=m+16/17/65` 与对齐/非对齐两类）×
complex64 系数（严格对角占优族，均匀 `[-5,5]` 与正态 `N(μ∈[-5,5], σ∈[0.1,2])` 各半）。
精度按生态混合容差标准 FLOAT32 档：实部、虚部**独立**判定，
`abs(actual-golden) <= 2^-13 + 2^-13*abs(golden)` 的元素比例 ≥ 0.99，
且最大有限绝对误差 ≤ `max(1e-2, 32*ULP(g_low))`，同号无穷计为通过；
golden 为独立 CPU complex128 三对角求解 + complex128 残差复核（不复用被测实现）。
性能口径：`msprof op` / ATK 采集 task duration，≥10 次预热、≥30 次采样取中位数，
逐例 `GPU Kernel 中位 / NPU Kernel 中位 >= 0.3`；CUDA Event 仅作参考。
内存口径：NPU 额外峰值 ≤ `max(16 MiB, 1.5 × GPU 同口径额外峰值)`；workspace ≤ 112 MiB 且 ≤ 实测 L2。

## 2.2 需求拆解

| # | 需求 | 来源 | 设计对应 |
| --- | --- | --- | --- |
| R01 | 公共复数类型：8 字节、`{real, imag}` 偏移 0/4、编译期断言 | §2.3 | 类型与 ABI 章节（§3.1.2） |
| R02 | batchStride 以 complex64 元素计；第 i 系统起点 `base+i*batchStride`；最小容量 `(batchCount-1)*batchStride+m` | §2.1/§2.4 | stride 语义与溢出守卫（§3.1.3、§3.2.1） |
| R03 | 无选主元求解，CR 归约 + 回代；奇异/不稳定不承诺 | §2.1 | 算法选择与边界处理（§3.2.2） |
| R04 | x 原位覆盖、只写 m 个元素、填充区不变；dl/d/du 只读 | §2.1/§7 | 原位写回与 padding 保护（§3.2.2） |
| R05 | workspace 查询、128B 对齐、≤112 MiB 且 ≤L2 实测值 | §2.3/§3.4 | workspace 公式（§3.2.1） |
| R06 | 校验链与错误码：handle / m / batchCount / stride / 指针 / 乘法溢出 / workspace | §2.4/§3.5 | Host 校验链（§3.2.1） |
| R07 | 绑定 handle stream、异步执行、下发失败与资源错误独立记录 | §2.1/§2.2 | 调度与错误映射（§3.2.1、§3.2.3） |
| R08 | 精度：分量独立、比例 0.99、最大绝对误差、Inf/NaN 分类 | §3.2 | 测试工程与比较器（§4.1、§4.2） |
| R09 | 性能：`GPU Kernel / NPU Kernel >= 0.3`，逐例验收 | §3.3 | 性能反算与预算（§3.2.5） |
| R10 | 内存：额外峰值门槛、>500 MiB 专项、workspace 证据 | §3.4 | 内存设计与实测清单（§3.2.1、§4.2） |
| R11 | 测试：ATK 200 固定 + 800 随机、内嵌 ACC-001~003、UT/ST | §3.2/§3.5 | 测试方案（§4.2） |
| R12 | 工程交付：公共声明、CMake 注册、README、日志与哈希 | §4/§5 | 文件布局与交付清单（§3.2.0、§4.2） |

# 3. 详细设计（required）

## 3.1 算子分析

### 3.1.1 数学公式

0 基下标。第 i 个系统求解 `A x = b`，`A` 由 `dl/d/du` 隐式给出。采用**循环消元（CR）**：
第 k 层步长 `h = 2^(k-1)`，对「距 h 的邻行为本层活跃行」的行做消元（`i/h` 为奇数），
其余行原样保留并在紧凑化中前移：

```text
第 k 层（h = 2^(k-1)），对 i 满足 floor(i/h) 为奇数：
    alpha_i = -l_i / d_{i-h}            (i-h < 0 时 alpha_i = 0)
    beta_i  = -u_i / d_{i+h}            (i+h >= n_k 时 beta_i = 0)
    d_i' = d_i + alpha_i * u_{i-h} + beta_i * l_{i+h}
    b_i' = b_i + alpha_i * b_{i-h} + beta_i * b_{i+h}
    l_i' = alpha_i * l_{i-h}
    u_i' = beta_i  * u_{i+h}
    （偶数行 d_i'=d_i，b_i'=b_i，l_i'=l_i，u_i'=u_i，仅做紧凑化搬移）
紧凑化：第 k 层活跃行数 n_{k+1} = ceil(n_k / 2)，按行号顺序写入前半区
终止：n_k <= 2（最深层 1~2 行直接前代/相除）
```

```text
回代（自最深层向上，x_{i±h} 此时已解出）：
    x_i = (b_i - l_i * x_{i-h} - u_i * x_{i+h}) / d_i
    （越界的 x_{i-h} / x_{i+h} 取 0）
最深层：x = b / d（1~2 行）
```

复数除法采用**归一化（Smith 型）无分支形式**，避免中间量溢出/下溢：

```text
对 q = a / d，记 d = (p, r)，s = max(|p|, |r|)，p' = p/s，r' = r/s：
    den = s * (p'^2 + r'^2)                    # = |d|^2 / s，恒有界
    Re(q) = (Re(a)*p' + Im(a)*r') / den
    Im(q) = (Im(a)*p' - Re(a)*r') / den
    s = 0 时 den = 0，结果按 IEEE 语义产生 Inf/NaN（不额外报错）
```

### 3.1.2 支持数据类型

**COMPLEX64**（interleaved，实/虚各 1 个 float，8 字节，按 float 对齐）。

**类型名核实结论（不虚构）**：当前 `include/cann_ops_sparse.h` 中**不存在** `aclsparseComplex64`，
实际定义是成员名为 `x`/`y` 的结构体及其别名：

```text
typedef struct aclsparseComplex { float x; float y; } aclsparseComplex;   // x = 实部, y = 虚部
typedef aclsparseComplex aclsparseComplex_t;                             // 现有公共 ABI 名
```

任务书正文使用的 `aclsparseComplex64`（成员 `real`/`imag`）在本仓尚无定义。处理方式：
在公共头新增一条**纯别名** `typedef aclsparseComplex aclsparseComplex64;`（不新增结构体、不改布局、
不改变既有符号），新接口按任务书签名使用 `aclsparseComplex64`，实现侧与 `aclsparseComplex_t`
二进制等价（`reinterpret_cast` 均不需要）。同时补编译期断言（按实际成员名 `x`/`y`）：
`sizeof(aclsparseComplex64)==8`、`offsetof(x)==0`、`offsetof(y)==4`、`alignof<=alignof(float)`；
任务书中的 `real/imag` 视为对 `x/y` 的语义命名，**不新造成员**。
测试用例单独验证上述布局与 C/C++ 双向可调用性。

### 3.1.3 支持形状与 stride 语义

`m ≥ 3`、`batchCount ≥ 1`、`batchStride ≥ m`，均为运行时整数（非动态 shape）。
每个缓冲区最小容量 `(batchCount-1)*batchStride + m` 个 complex64，需按 int64/size_t 做
元素数与字节数（×8）乘法溢出检查，并对 `batchStride*8` 按 `DataCopyExtParams` 的
`srcStride ≤ 2^40-1`（字节）与 `blockLen ≤ 2^21-1`（字节）分别守卫。
`batchStride > m` 时填充区不读不写；`dl[0]`、`du[m-1]` 在算法上永不被引用（边界 alpha/beta 取 0）。

## 3.2 算子实现

### 3.2.0 文件布局（对齐仓内族组织）

```text
sparse/cgtsv2_strided_batch/
├── cgtsv2_strided_batch_api.cpp              # 公共 ABI 入口：handle/stream、状态码映射、后端转发
├── cgtsv2_strided_batch_backend.h            # Host↔arch35 的调度接口（非 arch35 返回 NOT_SUPPORTED）
├── cgtsv2_strided_batch_workspace.h          # workspace 公式（Host/Kernel 共用常量与对齐）
├── cgtsv2_strided_batch_tiling_data.h        # TilingData 结构（Host 单一来源计算后下发）
└── arch35/
    ├── cgtsv2_strided_batch_host.cpp         # 校验链 / 容量查询 / 分核 / kernel 直调发射
    ├── cgtsv2_strided_batch_kernel.h         # Kernel 类声明（AIV CR 引擎）
    └── cgtsv2_strided_batch_kernel.cpp       # Kernel 实现：装载/复数 CR/回代/写回
test/cgtsv2_strided_batch/
├── CMakeLists.txt                            # ops_sparse_add_gtest_tests(cgtsv2_strided_batch ...)
├── cgtsv2_strided_batch_golden.h             # 独立 std::complex<double> CR 参考实现 + 残差复核
├── cgtsv2_strided_batch_param.h              # 用例参数与 CSV 解析
└── arch35/
    ├── cgtsv2_strided_batch_test.cpp         # CSV 驱动 GTest（精度 / 负向 / 性能）
    └── cgtsv2_strided_batch_test.csv         # 官方 203 例 + 边界与负向用例
include/cann_ops_sparse.h                     # 新增 aclsparseComplex64 别名 + 两条声明
```

### 3.2.1 Host 侧设计

1. **校验链**（按任务书 §2.4 顺序，全部在 Host 完成，不读设备数据）：
   `handle` 判空 → `m < 3` / `m > 2^20` → `batchCount < 0` → `batchCount == 0` 直接 SUCCESS
   （bufferSize = 0，不下发 kernel）→ `batchStride < m` → 溢出守卫
   `(batchCount-1)*batchStride + m`（int64）与 `×8`（size_t）→ 四个数据指针判空
   （`batchCount > 0` 时）→ `bufferSizeInBytes` / `workspace` 指针与 128B 对齐检查
   （`m > kInnerM` 时 workspace 必须非空且对齐）。
2. **workspace 公式**（唯一来源，查询与执行共用；`mPad = 2^ceil(log2 m)`，`kInnerM = 1024`）：

   ```text
   m <= kInnerM:                      W = 0                       # 纯 UB 路径，pBuffer 可为 nullptr
   m >  kInnerM:
       slot  = alignUp(4*mPad*8 + 4*(mPad - kInnerM)*8, 128)       # 字节；8 = sizeof(complex64)
                                                                   # 4 路系数 + 4 路回代历史
       Kcap  = min(AivCoreCount, floor(Wmax / slot))               # 在途系统槽位数
       W     = 128 + min(batchCount, Kcap) * slot                  # 128B 头 + 槽位
       Wmax  = min(112 MiB = 117,440,512 B, ACL_DEV_ATTR_L2_CACHE_SIZE 实测值)
       slot > Wmax  ->  ACL_SPARSE_STATUS_NOT_SUPPORTED（m > 2^20 时触发）
   ```

   与 cuSPARSE 的关系：`cusparseCgtsv2StridedBatch_bufferSizeExt` 的 workspace 随
   `batchCount × m` 线性增长（cuSPARSE 按其对齐后的系统规模分配）；本设计改为按**在途系统数**
   `min(batchCount, Kcap)` 缩放，因此大批量场景显著小于对标实现，且**在任何规模下都不超过 112 MiB**。
   代表规模（理论值，非实测）：

   | m / batchCount / stride | slot (B) | Kcap 上界 | W 上界 (B) | 占 112 MiB |
   | --- | ---: | ---: | ---: | ---: |
   | 127 / 4096 / 144（P-003） | — | — | 0 | 0% |
   | 3071 / 128 / 3136（P-002） | 229,376 | min(核数, 511) | ≤ 29,360,256 | ≤ 25.0% |
   | 4096 / 256 / 4096（P-001） | 229,376 | min(核数, 511) | ≤ 58,720,384 | ≤ 50.0% |
   | 65536 / 1024 / 65552（内存专项） | 4,161,536 | 28 | ≤ 116,523,136 | ≤ 99.2% |
   | 1048576 / 1024 / 1048592（m 上界） | 67,076,096 | 1 | ≤ 67,076,224 | ≤ 57.1% |

   表中「Kcap 上界」= `floor(Wmax/slot)`，实际 `Kcap` 还需与 `GetAivCoreCount()` 取小（核数为 `{待实测}`），
   故右侧为 W 的上界；实际分配按查询返回值。

3. **分核与调度**：`K = min(AivCoreCount, batchCount)`（`batchCount` 小于核数时不空转其余核）；
   `batchCount >= K` 时一核负责 `ceil(batchCount/K)` 个系统（连号分配，保持 L2 局部性）；
   下发为**单 kernel**（无 prepare/finish 附加 kernel），减少小规模用例的固定开销。
   `TilingData` 携带 `m / batchCount / batchStride / mPad / kInnerM / numLayers / slotBytes /
   perCoreBase / remainder / useWorkspace`，全部由 Host 计算，Kernel 不重复推导。
4. **stream 与错误码**：`aclsparseGetStream(handle)` 取流并原样使用；handle 空 →
   `HANDLE_IS_NULLPTR`，参数/指针/溢出/对齐 → `INVALID_VALUE`，`m > 2^20` →
   `NOT_SUPPORTED`，平台查询（UB/核数/L2）失败 → `INTERNAL_ERROR`，kernel 下发失败 →
   `EXECUTION_FAILED`。`SUCCESS` 仅表示 Host 侧校验与下发成功（异步）。

### 3.2.2 Kernel 侧设计（复数 CR 引擎，本任务技术主体）

**算法选择：CR（循环消元），不做 PCR。** 理由：无选主元的三对角系统在 `m` 维上 CR 深度为
`O(log m)`（m ≤ 2^20 时 ≤ 20 层），单层内部是纯元素并行的向量 pass，无需跨核同步；
PCR 相对 CR 的额外并行度在本任务用不上——**主并行维是 batch**（203 例中 batchCount 中位数 8、
最小 1、最大 4096），每个 batch 由一个 AIV 独立完成既避免了核间同步，又保证 `dl/d/du/x` 只在
本核 UB 与 GM 槽位内流转。当 `batchCount < AivCoreCount` 且 `m >= 2048`（如 203 例中
m=4096/bc=8、m=4096/bc=32）时，才按 `m` 维切成 `s = min(AivCoreCount/batchCount, m/512)` 段，
以 PCR 形式并行归约、段间 halo 经 GM 槽位交换，作为次级路径。

按「系统（batch）× 层（level）」两级组织：

- **装载**：第 i 个系统的 `dl/d/du/x` 用 `DataCopyPad` 从 `base + i*batchStride` 读入 UB，
  `blockLen = m*8` 字节，`srcStride` 按字节给出 `(batchStride-m)*8`（单块时置 0）。
  950 的 GM→UB 源地址只需 1 字节对齐，因此 `batchStride` 无需 4 元素对齐；
  `m*8 > 2^21-1`（m > 262143）时按 2^21-1 字节上限切块多次搬运。
- **复数布局**：UB 内每路复数拆成 `re[]`/`im[]` 两个 float 平面（Gather 索引 `8j`/`8j+4` 一次完成），
  后续乘加/除法全部是平坦 float 向量 pass，指令条数与 batch 数解耦；
  `kInnerM = 1024` 复数元素的单路 = 8 KB。
- **复数运算**：`alpha/beta` 用 §3.1.1 的归一化 Smith 形式（每元素 1 次倒数 + 6 mul + 4 add，
  无分支、无溢出放大）；`d' = d + alpha*u + beta*l`、`b' = b + alpha*b + beta*b` 各 2 次复乘加；
  `l' = alpha*l`、`u' = beta*u` 各 1 次复乘。每层 4 路输入 + 4 路输出，双 bank ping-pong。
- **紧凑化**：第 k 层输出写前半区（`n_{k+1}=ceil(n_k/2)` 个元素，按 4 元素 = 32B 对齐补齐），
  UB 内直接完成；`m > kInnerM` 时外层层在 GM 槽位内做同样的紧凑化，
  每层读写均为连续地址（槽位起始 128B 对齐），L2 命中率高。
- **回代**：先解最深层 1~2 行，再逐层反向，用保存的 `(l,u,d,b)` 历史（`save` 区，
  每路约 `mPad` 个元素）恢复被消去行；回代完成后只对**有效 m 个元素**做 interleave 与写回。
- **原位写回与 padding 保护**：写回仅一次 `DataCopyPad`，`blockLen = m*8`，
  目的地址 `x + (i*batchStride + 0)*8`（UB→GM 目的地址无对齐约束）。
  **禁止**为对齐而写「扩展窗口」，否则 `batchStride > m` 的填充区会被改写、
  且相邻 batch 的解可能被并发覆盖；`batchStride = m` 与 `> m` 两条用例都必须在 CSV 中显式覆盖。
- **管线纪律**：`DataCopyPad`(MTE2)→V 用事件 id 0/1 按 ping-pong 奇偶配对，Set/Wait 严格相邻；
  跨层复用同一 bank 前插 `PipeBarrier`；写回（MTE3）与下一次装载（MTE2）复用不同 bank。
- **小规模快速路径**：`m <= kInnerM` 且 `batchCount <= 8` 时，单核顺序处理，
  不访问 workspace、不做 GM 中转，压固定开销（对应最紧的 13.76 µs 判据，见 §3.2.5）。

**UB 预算（`kInnerM = 1024`，950 标称 256 KB / 默认可用 248 KB）**

| 缓冲 | 元素数 | 单元素 (B) | 路数 | 小计 (KB) | 说明 |
| --- | ---: | ---: | ---: | ---: | --- |
| 系数双 bank（a/b/c/d × 2） | 1024 | 8 | 8 | 64.0 | 每层读写 ping-pong |
| 复数临时（alpha/beta/积/和/归一化） | 1024 | 8 | 6 | 48.0 | 复除与乘加的中间量 |
| 回代历史 save（4 路 × 1028 元素） | 1028 | 8 | 4 | 32.1 | 层内紧凑化结果 |
| Gather/Scatter 偏移表 | 1024 | 8 | 2 | 16.0 | re/im 拆分、interleave |
| 对齐/屏障余量 | — | — | — | 8.0 | 32B 补齐与事件开销 |
| **合计** | | | | **168.1** | 占 248 KB 的 67.8% |

即每个 UB 可容纳 `248 KB / 8 B = 31,744` 个 complex64；CR 的工作集需要约 20 路数组，
故取 `kInnerM = 1024`（20 × 8 KB ≈ 160 KB）留出 30% 以上余量；`kInnerM = 2048` 会达到约 322 KB，
不可行，这也是外层 GM 分块路径存在的原因。每条对角线（`dl/d/du`）与右端项 `x` 单路均为
1024 元素 = 8 KB，且**四路均双缓冲**（每路 2 份、共 64 KB），使「装载第 k+1 层」与
「计算第 k 层」可跨 bank 重叠。

### 3.2.3 调用与执行流程

```mermaid
flowchart TD
    A[aclsparseCgtsv2StridedBatch_bufferSizeExt] --> A1[handle/m/batchCount/stride/溢出校验]
    A1 --> A2{m <= 1024 ?}
    A2 -- 是 --> A3[bufferSize = 0]
    A2 -- 否 --> A4[算 slot / Kcap / W<br/>Wmax = min 112MiB, L2]
    A4 --> A5{W <= Wmax ?}
    A5 -- 否 --> A6[NOT_SUPPORTED]
    A5 -- 是 --> A7[bufferSize = W]

    B[aclsparseCgtsv2StridedBatch] --> B1[同一校验链 + workspace 对齐检查]
    B1 --> B2{batchCount == 0 ?}
    B2 -- 是 --> B3[SUCCESS 无 kernel]
    B2 -- 否 --> B4[GetAivCoreCount / GetUbSize<br/>TilingData 组装]
    B4 --> B5[kernel<<<K, stream>>>]
    B5 --> B6[AIV: 计算本核 batch 区间]
    B6 --> B7{每 batch: m <= 1024 ?}
    B7 -- 是 --> B8[DataCopyPad 装载 -> UB 内 CR -> 回代]
    B7 -- 否 --> B9[外层 GM 槽位逐层紧凑化<br/>-> 末段 1024 搬入 UB -> CR -> 反向展开]
    B8 --> B10[interleave + 仅写回 m 个元素]
    B9 --> B10
    B10 --> B11{本核 batch 处理完 ?}
    B11 -- 否 --> B6
    B11 -- 是 --> B12[kernel 结束（异步，stream 完成点由调用方同步）]
```

### 3.2.4 关键技术点与风险

| 风险 | 缓解 |
| --- | --- |
| 小规模判据极紧：203 例最紧 `GPU Kernel = 4.128 µs` → 上限 **13.76 µs**，固定开销占比高 | 单 kernel 下发、无附加 kernel；`m<=1024` 零 workspace；`batchCount<=8` 走单核快速路径；Host 侧不做任何同步读 |
| 130/203 例 batch 起始地址非 32B 对齐、127/203 例 `m*8` 非 32B 整数倍 | 全程 `DataCopyPad`（GM→UB 源 1B 对齐、UB→GM 目的无对齐要求），`blockLen=m*8` 字节；不做对齐窗口读改写 |
| 写回扩展窗口会破坏相邻 batch / 填充区 | 写回块严格为 `[base, base+m)`；CSV 内含 `batchStride=m`、`=m+1`、`=m+7` 及填充区哨兵用例 |
| 复数除溢出（大模长）/下溢（小模长） | Smith 归一化（`s=max(|p|,|r|)`），`den = s*(p'^2+r'^2)` 恒有界；`s=0` 走 IEEE Inf/NaN 语义 |
| CR 无选主元，非对角占优/奇异输入不保证 | 与 cuSPARSE 行为一致地**不承诺**；验收输入为严格对角占优；奇异/病态单独诊断并单列记录 |
| 大 m（2^20）层数 20、GM 往返流量大 | 每层只读写紧凑区（元素数减半），槽位 128B 对齐、层内连续访存；L2 命中降低 HBM 往返 |
| workspace 可能超过 L2/112 MiB | `Kcap` 反算 + `NOT_SUPPORTED` 兜底；`Wmax` 取 112 MiB 与 `ACL_DEV_ATTR_L2_CACHE_SIZE` 实测值的较小者 |
| `batchCount < 核数` 时核空转 | `K=min(AivCoreCount,batchCount)`；`m>=2048` 时按 m 维 PCR 拆分补足并行度 |
| `(batchCount-1)*batchStride+m` 溢出 int32/int64 | int64 计算 + size_t 上限检查 + `blockLen/srcStride` 上限守卫，三段独立拒绝 |

### 3.2.5 性能设计反算（R09）

判据 = `GPU Kernel 中位 / NPU Kernel 中位 >= 0.3`，即 NPU 上限 = `GPU Kernel / 0.3`。
203 例分布：GPU Kernel `min 4.128 / p50 6.784 / max 86.29 µs`，对应 NPU 上限
`min 13.76 / p50 22.61 / max 287.63 µs`。三个代表场景（任务书 §3.3，**理论反算**）：

| 用例 | m / batchCount / stride | GPU Kernel (µs) | NPU 上限 (µs) | 理论 I/O (B) | 所需有效带宽 (GB/s) | CR 复元素访问量 | 所需向量吞吐 (TFLOP/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| P-001 | 4096 / 256 / 4096 | 86.290 | **287.63** | 33,554,432 | 116.7 | 16.8 M | 1.17 |
| P-002 | 3071 / 128 / 3136 | 38.913 | **129.71** | 12,845,056 | 99.0 | 8.4 M | 1.29 |
| P-003 | 127 / 4096 / 144 | 28.449 | **94.83** | 18,874,368 | 199.0 | 8.4 M | 1.77 |

反算口径：I/O 字节取基线 CSV 的 `io_bytes`（4 个缓冲 × 8 B/元素）；
CR 复元素访问量按前向 8 路 + 回代 8 路 × `mPad` × `batchCount` 估算；
吞吐按每次复数访问约 20 次 float 运算折算。三个场景所需的**有效**带宽仅 99~199 GB/s、
所需向量吞吐 1.2~1.8 TFLOP/s，均属中等量级；设备 HBM 带宽与向量算力峰值为 `{待实测}`，
待上板后按 `msprof op` 数据确认余量。除代表场景外，最紧的 5 例为
`m=31 / batchCount=1~2`（上限 13.76~13.87 µs），其瓶颈是**固定开销**而非带宽或算力，
因此 §3.2.2 的小规模快速路径与单 kernel 下发改写是达标前提之一。
采集口径：`msprof op` / ATK，task duration，≥10 次预热、≥30 次采样取中位数；
CUDA Event 与本项口径独立记录、仅参考。上表为**理论反算**，203 例 NPU Kernel 实测中位数
与逐例倍率待上板后填入 `{待实测}`。

### 3.2.6 UB 与调度预算

`K <= GetAivCoreCount()`（`{待实测}`，按运行期查询值确定）；每核独立处理连号 batch 区间，
`m <= kInnerM` 时不使用 workspace；`m > kInnerM` 时每核占用 **1 个 GM 槽位**（`slot` 字节）
并在本核负责的多个 batch 之间复用，GM 仅作外层层紧凑化与跨段交换，不做 RHS 备份
（RHS 原位语义不引入副本，避免额外峰值）。UB 布局见 §3.2.2，合计约 168 KB / 248 KB。

## 3.3 支持硬件

Ascend 950PR 与 Ascend 950DT（DAV-3510，`arch35`，SIMD AIV 编程模型）。
功能、精度、性能、内存在 **950PR** 上正式验收（任务书 §3.1）；950DT 需可运行。
环境中 CANN 为 9.0.0（`/home/developer/Ascend/cann-9.0.0`），驱动 `25.7.rc1.10`，
实际验机型号与版本在验收报告中逐项记录。

## 3.4 算子约束限制

- `3 <= m <= 2^20`（上界由 workspace 槽位 ≤112 MiB 导出，超出返回 `NOT_SUPPORTED`）；
- `batchCount >= 0`（`0` 为合法空操作）；`batchStride >= m`（元素计，无需 4 元素/8 元素对齐）；
- 每个缓冲容量 ≥ `(batchCount-1)*batchStride+m` 元素，容量由调用方保证（裸指针 ABI 不可见）；
- complex64 专用；`x` 原位读写，`batchStride > m` 时只写前 m 个元素，填充区不变；
- `dl/d/du` 只读；`dl[0]=0`、`du[m-1]=0` 由调用方保证（算法不引用，违反不报错）；
- 算法不做选主元，对奇异/数值不稳定系统不承诺结果；非有限输入按 IEEE 语义传播，不额外报错；
- 异步执行，依赖 handle 绑定的 stream；`SUCCESS` 不表示设备完成。

# 4. 可维可测分析

## 4.1 精度标准 / 性能标准

- **精度**：实部、虚部**独立**判定；每个分量满足 `abs(actual-golden) <= 2^-13 + 2^-13*abs(golden)`
  的元素比例 ≥ 0.99；最大有限绝对误差 ≤ `max(1e-2, 32*ULP(g_low))`
  （`g_low` 为最大有限误差位置的 Golden 值，RNE 收窄到 float32，ULP 取朝 `+Inf` 的相邻间距）；
  同号无穷计为通过；常规用例 NaN 不判通过，Inf 分类与符号必须一致；
  golden 为独立 CPU complex128 求解 + complex128 残差复核，不复用被测实现；
  系数与填充区逐元素核验不变，`x` 有效位置同时检查误差与残差。
- **性能**：`msprof op` / ATK 采集 task duration，≥10 次预热、≥30 次采样取中位数；
  逐例 `GPU Kernel 中位 / NPU Kernel 中位 >= 0.3`；Event 仅参考，不替代 Kernel 判据。
- **内存**：额外峰值 ≤ `max(16 MiB, 1.5 × GPU 同口径额外峰值)`；I/O > 500 MiB 时走
  「同口径峰值≤1.5×」或「workspace ≤112 MiB 且 ≤L2」路线，并提交查询值、实际分配与片上使用证据。
  GPU 同口径额外峰值与 950PR 实测 L2 原始字节数为 `{待实测}`。

## 4.2 测试方案

1. **用例**：官方 ATK 固定 200 条（`accuracy_fixed_200.json`，含 ACC-001~003）+
   现场随机 800 条（`accuracy.yaml`，独立种子）；ATK 生成与运行分别执行 `atk case` / `atk task`，
   审计每例 seed、采样参数、比较器与后端；缺失实测的项目标注未验证。
2. **ACC 场景内嵌**：ACC-001 `m=257/bc=8/stride=272`（非幂次、填充区、残差）、
   ACC-002 `m=4096/bc=32/stride=4096`（长批、批间无串扰、重复调用）、
   ACC-003 `m=63/bc=17/stride=80`（尾保护值、非幂次）。
3. **工程**：`test/cgtsv2_strided_batch/arch35/cgtsv2_strided_batch_test.cpp` CSV 驱动 GTest，
   `CMakeLists.txt` 用 `ops_sparse_add_gtest_tests(cgtsv2_strided_batch ${OPS_SPARSE})` 注册；
   golden 为独立的 `std::complex<double>` CR 实现 + 残差复核。
4. **UT（Host，无需设备）**：`handle=nullptr`、`m=2/3`、`m>2^20`、`batchCount=-1/0`、
   `batchStride<m`、四个数据指针空、`bufferSizeInBytes=nullptr`、workspace 空/未对齐、
   `(batchCount-1)*batchStride+m` 与 `×8` 溢出、`m<=1024` 时 bufferSize=0 且 pBuffer 可为空。
5. **ST（设备，精度 + 语义）**：`m=3`、`batchCount=1`、`batchStride=m`、`=m+1`、`=m+7`、
   幂次/非幂次 m、系数逐字节只读、填充区哨兵不变、`x` 原位、恢复 RHS 后重复调用一致、
   奇异与非有限输入的诊断分类（不计入普通精度通过率）。
6. **性能回归**：`official_performance.json` 203 例逐条采集，输出 GPU/NPU Kernel 中位数、
   倍率与余量表，附原始 `msprof` trace 与 Event 参考数据。
7. **内存回归**：逐例记录准备完成基线、峰值、额外峰值；`m=65536/batchCount=1024/stride=65552`
   专项按 workspace 路线举证（查询值 116,523,136 B 的理论值与实际分配逐项核对）
   并附 `ACL_DEV_ATTR_L2_CACHE_SIZE` 原始字节数 `{待实测}`。
8. **README**：构建（`bash build.sh --ops=cgtsv2_strided_batch --soc=ascend950`）、
   gtest filter、ATK 命令、GPU/NPU 采集与对比命令、golden 构建说明。

## 4.3 兼容性分析

- 公共头只新增 1 条类型别名与 2 条声明，`aclsparseComplex`/`aclsparseComplex_t` 的既有签名与
  符号不变，`aclsparseSgtsv2StridedBatch`、`aclsparseCgtsv2` 的行为与 ABIs 不受影响；
- 新算子目录与 `gtsv2_strided_batch`、`cgtsv2` 平级共存，`sparse/CMakeLists.txt` 按 SOC 自动收集
  `arch35/`，非 950 架构由 `cgtsv2_strided_batch_backend.h` 返回 `NOT_SUPPORTED`；
- 不引入仓外依赖；CPU Golden 随测试工程提供；测试目录独立，不改动既有测试注册。

# 5. 参考链接

1. 任务书：`aclsparseCgtsv2StridedBatch_950_task_doc.md`（2026-12）
2. cuSPARSE `cusparseCgtsv2StridedBatch` / `..._bufferSizeExt`：
   https://docs.nvidia.com/cuda/cusparse/index.html
3. 生态算子开源精度标准（混合容差）：
   https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md
4. 目标仓 ops-sparse：https://gitcode.com/cann/ops-sparse
5. 同族实现参考：`sparse/gtsv2_strided_batch/arch35/`（FP32 CR strided batch）、
   `sparse/cgtsv2/arch22/cgtsv2_complex_math.h`（Smith 复除 / float-pair）
6. `DataCopyPad` 对齐语义（Ascend 950PR&950DT）：`cankao/9.3.0/docs/zh/api/SIMD-API/basic_api/
   memory_vector_compute/data_move/DataCopyPad_GMToUB.md`、`DataCopyPad_UBToGM.md`
7. Ascend 950 UB 容量（256 KB 标称，默认可用 248 KB）：`cankao/9.3.0/docs/en/api/SIMD-API/
   basic_api/memory_vector_compute/Vector_logical_arch/Vector_logical_arch.md`
