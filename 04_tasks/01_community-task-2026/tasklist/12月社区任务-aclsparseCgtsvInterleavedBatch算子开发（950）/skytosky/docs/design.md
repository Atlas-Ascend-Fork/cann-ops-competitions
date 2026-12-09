# aclsparseCgtsvInterleavedBatch（Ascend 950）算子设计文档

| 版本 | 日期 | 修改人 | 修改内容 |
|---|---|---|---|
| v1.0 | 2026-12-09 | skytosky | 按《12月社区任务-aclsparseCgtsvInterleavedBatch算子开发（950）》任务书完成首版架构设计，并回填 950PR 实机环境基线 |

目标仓库：<https://gitcode.com/cann/ops-sparse>
目标目录：`sparse/cgtsv_interleaved_batch/arch35/`、`include/cann_ops_sparse.h`、`test/cgtsv_interleaved_batch/arch35/`
目标硬件：Ascend 950PR / 950DT（DAV_3510，arch35）
语义标杆：`cusparseCgtsvInterleavedBatch_bufferSizeExt`、`cusparseCgtsvInterleavedBatch`

---

# 一、需求背景

## 1.1 需求来源

任务广场任务 `b5a36659572745859a4bcdd5fd080a77`：在 `ops-sparse` 中补齐 complex64 批量三对角线性方程组求解能力，支持 Thomas、部分选主元 LU、QR 三种算法（`algo=0/1/2`），交错布局，RHS 原地覆盖，workspace 查询与 128B 对齐，handle stream 异步执行。交付 Ascend C 内核 + ops-sparse 公共 C 接口 + UT/ST + ATK 精度/性能/内存证据。

## 1.2 算子语义

对每个 batch `b` 求解 `A^(b) x^(b) = rhs^(b)`：

```text
A[i,i-1] = dl[i*bc+b]   (i > 0, dl[0*bc+b] = 0)
A[i,i]   = d [i*bc+b]
A[i,i+1] = du[i*bc+b]   (i < m-1, du[(m-1)*bc+b] = 0)
x[i*bc+b] = rhs[i*bc+b]  ->  求解后为解 X
```

- 交错布局：`offset(row,batch)=row*batchCount+batch`；四个数组物理长度均为 `m*batchCount`。
- `dl/d/du` 接口 ABI 为可写指针，但实现只读；调用前后逐元素逐位不变。
- `x` 原地覆盖；每个系统独立，批间不串扰。
- `m>=1`、`batchCount>=1`；`m=1` 退化为复数除法。

## 1.3 仓内现状

| 参考 | 路径 | 可复用 | 不可复用 |
|---|---|---|---|
| 实数交错 Thomas | `sparse/gtsv_interleaved_batch/arch35/` | SIMT 1 thread/system、64 thread/block、grid-stride、`asc_vf_call`、交错寻址、host 校验/workspace/launch、GTest CSV | 仅 float32；algo 1/2 未实现 |
| 复数三对角带主元 | `sparse/cgtsv2/arch35/` | Smith 除法、`fmaf` 残差、WideComplex、部分选主元逻辑、workspace 骨架 | 单系统多 RHS、列主序、非交错 |
| 复数三对角无主元 | `sparse/cgtsv2_nopivot/`（本地工作副本） | complex Thomas、IEEE 除法、workspace 公式、ATK 经验 | 单系统；未上板验证 |
| 实数五对角 QR | `sparse/gpsv_interleaved_batch/arch35/` | Givens QR 数值实现、交错调度 | float32；五对角 |
| 验收 Golden | `taskbook/test_cases/acceptance_common/banded.py` | complex128 banded QR 独立参考、严格对角占优构造 | 仅参考 |

## 1.4 开发与验收环境基线

- 目标设备：`Ascend950PR`（`npu-smi` 实测，`Chip Name=Ascend950PR`、`Chip Version=V100`）。
- 软件环境：Ubuntu 22.04.5 x86_64，驱动 `25.7.rc1.10`，固件 `9.0.0.110.220`，CANN Toolkit `9.2.2`。
- 实机 L2：通过 `aclrtGetDeviceInfo(0, ACL_DEV_ATTR_L2_CACHE_SIZE, ...)` 查询返回 `134217728` 字节（128 MiB）。
- 工作区验收上界仍按任务书取 `min(112 MiB, 实测 L2) = 112 MiB`；本设计最大工作区约 11.9 MiB，不依赖该差异。
- PyTorch、torch_npu 与 ATK 在 M2 测试工程阶段安装并冻结版本；当前不把未安装项写成已验证。

---

# 二、接口与数据布局

## 2.1 公共接口

```c
aclsparseStatus_t aclsparseCgtsvInterleavedBatch_bufferSizeExt(
    aclsparseHandle_t handle, int algo, int m,
    const aclsparseComplex64* dl, const aclsparseComplex64* d,
    const aclsparseComplex64* du, const aclsparseComplex64* x,
    int batchCount, size_t* bufferSizeInBytes);

aclsparseStatus_t aclsparseCgtsvInterleavedBatch(
    aclsparseHandle_t handle, int algo, int m,
    aclsparseComplex64* dl, aclsparseComplex64* d,
    aclsparseComplex64* du, aclsparseComplex64* x,
    int batchCount, void* workspace);
```

## 2.2 复数类型

- 公共头统一定义 `aclsparseComplex64`，`typedef aclsparseComplex`，内部为 `{float x; float y;}`，`x=real`、`y=imag`，`sizeof==8`、`offsetof(x)==0`、`offsetof(y)==4`、`alignof==alignof(float)`，已加静态断言。
- 不新增第二份同布局结构；任务书 `real/imag` 与仓内 `x/y` 建立字段映射。若评审要求公开字段名必须是 `real/imag`，一次性改字段并同步全部使用点，布局不变。

## 2.3 参数与约束

| 参数 | 语义 | 约束 |
|---|---|---|
| `handle` | 库上下文及绑定 stream | 非空、有效 |
| `algo` | 求解策略 | `0` Thomas、`1` 部分选主元 LU、`2` QR；其它拒绝 |
| `m` | 系统阶数 | `>=1` |
| `batchCount` | 系统数 | `>=1` |
| `dl/d/du` | 交错三条对角线 | complex64，`m*batchCount`，实现只读 |
| `x` | RHS 与解 | complex64，`m*batchCount`，原地覆盖 |
| `bufferSizeInBytes` | workspace 查询输出 | 非空 host 指针 |
| `workspace` | 临时工作区 | 查询容量、128B 对齐 |

## 2.4 错误语义

| 场景 | 返回 |
|---|---|
| `handle==NULL` | `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` |
| `algo ∉ {0,1,2}`、`m<1`、`batchCount<1` | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 数据/查询输出指针为空 | `INVALID_VALUE` |
| `workspace` 非 128B 对齐，或 `m>1` 时为空 | `INVALID_VALUE` |
| `m*batchCount` 或字节乘法溢出 | `INVALID_VALUE` |
| 未编译 arch35 | `ACL_SPARSE_STATUS_NOT_SUPPORTED` |
| 奇异/非有限 | 不崩溃；IEEE 传播或算法定义行为；诊断单列 |

---

# 三、总体设计

## 3.1 分层

```text
include/cann_ops_sparse.h                      公共声明与导出
sparse/cgtsv_interleaved_batch/
  README.md                                    接口/布局/算法/workspace 说明
  arch35/cgtsv_interleaved_batch_tiling_data.h tiling 结构（m/batchCount/algo）
  arch35/cgtsv_interleaved_batch_kernel.h      kernel_do 声明、block 常量
  arch35/cgtsv_interleaved_batch_kernel.cpp    SIMT VF：algo0/1/2
  arch35/cgtsv_interleaved_batch_host.cpp      Validate / bufferSizeExt / Launch
test/cgtsv_interleaved_batch/                  GTest + CSV + npu wrapper（镜像实数版）
```

`CMakeLists.txt` 增加 arch35 源文件与 `-ffp-contract=off -fno-fast-math`（复数除法和 Givens 依赖显式舍入）。

## 3.2 Host

1. `Validate`：handle、algo、m、batchCount、空指针、对齐、`m*batchCount` 与字节溢出；`m>1` 必须有 workspace。
2. `aclsparseGetStream(handle)` 取当前流。
3. `bufferSizeExt` 与执行共用同一 workspace 公式（按 algo）。
4. `Launch`：`numBlocks = min(ceil(batchCount/kBatchPerBlock), GetAivCoreCount())`，`kBatchPerBlock=64`；`<<<numBlocks, nullptr, stream>>>`；`aclrtPeekAtLastError` 捕获 enqueue 错误并返回 `EXECUTION_FAILED`。
5. 不下发 host↔device 同步；异步语义由 handle stream 保证。

## 3.3 Kernel

- `KERNEL_TYPE_AIV_ONLY`；`asc_vf_call<Compute>`；algo0 采用 64 线程/block、每线程 2 系统，algo1/2 采用小 batch 4 线程、通用 64 线程/block。
- `gridStride` 按实际 block 数与每线程系统数计算；packed 路径从相邻两个 batch 起步，按 stride 处理。
- `switch(algo)` 选择 `SolveThomas / SolvePartialPivotLU / SolveGivensQR`，每个分支独立作用域。

## 3.4 算法选择原则

- `algo` 只由调用方决定；kernel 内不得用其它算法替代。
- 不稳定/奇异输入按所选算法的 IEEE 行为传播，诊断单列，不计入普通精度通过率。
- 同批其它系统继续求解。

---

# 四、算法设计

## 4.1 complex 基础运算

复用 `cgtsv2` 的数值语义，独立实现于本算子头内（避免跨目录依赖）：

- `Divide(a,b)`：`b.imag==0` / `b.real==0` 快路；否则 Smith 除法，按 `|b.real|>=|b.imag|` 分情况缩放，避免 `b.real²+b.imag²` 溢出/下溢。
- `DivideComponent`：分母为 0 时保留 IEEE 分类与零符号（0/NaN→NaN，非零→±Inf）。
- `SubProduct(v,f,o)`：结构零因子不引入无关 Inf/NaN，`fmaf` 计算实虚部。
- `Hypot`：复数模 `sqrt(ar²+ai²)` 用缩放实现，避免平方溢出；QR 的 `norm=hypot(|a|,|lower|)` 复用。
- 全部 kernel 编译关闭 fast-math 与 FMA 收缩，保证舍入可复现。

## 4.2 algo0：Thomas（无主元）

主路径为 `float4` packed 双系统，两个独立系统的实部/虚部分别打包，前向读取当前行输入后递推：

```
inv[0] = 1/d[0]
for i=1..m-1:
    w = dl[i] * inv[i-1]
    d'[i] = d[i] - w*du[i-1]
    x[i]  = b[i] - w*x[i-1]
    inv[i] = 1/d'[i]
for i=m-1..0:
    x[i] = (x[i] - du[i]*x[i+1]) * inv[i]   # x[m]=0
```

- `inv` 写 workspace（1 数组）；`b'` 写 `x` 原位；`du` 只读；回代改为乘法。
- `m=1`：`x[0]=x[0]/d[0]`，workspace=0。
- 小 batch 或特殊值回退单系统安全 Thomas；零主元不做替换，IEEE 传播 Inf/NaN。
- PCR、标量双系统交织、系统扫描快路与 warp 寄存器 PCR 均经实测退化或失败后废弃，不进入交付路径。

## 4.3 algo1：部分选主元 LU

LAPACK `xgtsv` 型（`i=0..m-2`，记 `sub=dl[i+1]`）：

```
if |d[i]| >= |sub|:
    fact = sub / d[i]
    d[i+1] -= fact*du[i]
    x[i+1] -= fact*x[i]
else:
    fact = d[i] / sub
    d[i]   = sub
    temp   = d[i+1]
    d[i+1] = du[i] - fact*temp
    du[i]  = temp
    tx     = x[i]
    x[i]   = x[i+1]
    x[i+1] = tx - fact*x[i+1]
```

- 滚动寄存器保存当前/下一行，模平方比较主元；workspace 只保存逆主元和变换上对角（2 数组），输入只读。
- 回代 `x[i]=(x[i]-du'[i]*x[i+1])*invPivot[i]`。
- `algo=1` 不承诺奇异/接近奇异矩阵稳定；零主元按 IEEE 传播。
- 行交换会改写 `du[i]` 与 `d[i+1]`，因此必须保存变换后的上对角，不能只读输入。

## 4.4 algo2：Givens QR

按 `banded.py::_qr_solve` 的 complex128 参考实现逐列消元（三对角 `w=1`）：

```text
for column c=0..m-2:
    a = R[c,c] (diag), lower = A[c+1,c] (sub)
    norm = hypot(|a|, |lower|)
    alpha = (|a|==0) ? 1 : a/|a|
    cosine = |a|/norm        (norm==0 -> 1)
    sine   = alpha*conj(lower)/norm   (norm==0 -> 0)
    for j=c..min(m-1,c+2):
        upper = R[c,j]; below = R[c+1,j]
        R[c,j]   =  cosine*upper + sine*below
        R[c+1,j] = -conj(sine)*upper + cosine*below
    b[c],b[c+1] 同旋转
回代 x[i] = (b[i] - R[i,i+1]*x[i+1] - R[i,i+2]*x[i+2]) / R[i,i]
```

- 前向把 R 三条带（`diag/super1/super2`）写 workspace（3 数组），RHS 写 `x`。
- `norm==0` 视为退化，保持 `c=1,s=0` 避免 NaN；奇异诊断单列。
- 与 `banded.py` 的旋转方向、共轭符号逐位对拍（m=3/7/63 小例）。

## 4.5 边界与特殊值

- `m=1/2/3` 走同一公式，不单开路径；`m=1` 三种 algo 均为 `x=b/d`，workspace=0。
- 有符号零、NaN、Inf：按 IEEE 与算法定义传播；不静默改写；特殊值单独统计。
- 奇异：`algo=0/1/2` 均不保证稳定；同批正常系统仍与 Golden 比较。

---

# 五、并行与性能设计

## 5.1 映射

| 形态 | 线程映射 | 备注 |
|---|---|---|
| algo0 主路径 | 1 thread = 2 个相邻系统，`float4` 打包实部/虚部；block=64；grid-stride | packed 减少指令数 |
| algo1/2 | 1 thread = 1 system；block=64（小 batch 4）；grid-stride | 与实数版一致 |
| `batchCount<64` | 1 block，部分线程 inactive | `numBlocks=1` |
| 大 batch | grid-stride 多轮 | 单线程顺序处理多个系统 |
| `m≈4096` | 单线程串行 4096 步 | 依赖链在寄存器 |

`numBlocks = min(ceil(batchCount/64), GetAivCoreCount())`。

## 5.2 代表性能用例分析

| 用例 | 规模/algo | GPU Kernel | NPU 门槛 | 风险 |
|---|---|---:|---:|---|
| P-001 | 1024/128/algo1 | 439.559µs | ≤1465µs | 低 |
| P-002 | 4093/64/algo2 | 2539.1475µs | ≤8464µs | 低（长串行但门槛宽） |
| P-003 | 127/4096/algo0 | 89.2495µs | ≤297.5µs | **高，M3 首探** |

P-003 的 4096 个系统在 AIV 核数上限下 grid-stride 分摊；若实测不足，优先提高单核并行（按 batch 分块/寄存器复用），不做无证据微调。

## 5.3 访存

- 交错布局使同一 row 的相邻 batch 连续，线程内跨行访问步长 `batchCount*8B`。
- 长系统数据量：P-002 `4093*64*8*4 ≈ 8.4MB`；GM 带宽不构成瓶颈，串行依赖链是主因。
- 不做系数预转置/重排（任务书禁止调用前重排，内核也不应引入一次全量复制）。

---

# 六、Workspace 与内存

```text
E = m * batchCount
algo=0: W = align128(1 * E * 8)   # 逆对角 inv
algo=1: W = align128(2 * E * 8)   # 逆主元 invPivot / 变换上对角 upper'
algo=2: W = align128(3 * E * 8)   # R diag/super1/super2
m==1 : W = 0
```

- 官方验收域 `E_max = 520,192` → `W_max ≈ 11.9 MiB`，满足工作区路线 2（≤112 MiB = 117,440,512 B 且 ≤ 实测 L2）。
- 查询与执行同一公式；128B 对齐；kernel 不申请隐藏临时缓冲。
- 内存报告：输入基线、总峰值、额外峰值（≤ `max(16 MiB, 1.5×GPU)`）；逐 algo 提交 workspace 公式与上界；L2 用 `ACL_DEV_ATTR_L2_CACHE_SIZE` 原始字节。

---

# 七、精度设计

- 待测 950PR 输出 vs 独立 CPU complex128 Golden；实/虚分量分别判定。
- `abs(actual-golden) <= 2^-13 + 2^-13*abs(golden)` 比例 ≥0.99；最大有限绝对误差 ≤ `max(1e-2, 32*ULP(g_low))`；`g_low` 为最大误差位置 Golden 按 RNE 收窄到 float32。
- 系数 `dl/d/du` 与保护区域逐位不变；RHS 原地址读回。
- 特殊值：NaN/Inf 位置与 Inf 符号、有符号零、奇异分类单独统计，不混入普通通过率。
- 残差 `AX-B` 记录到报告（`banded.py::residual`）。

---

# 八、测试与验收

| 层 | 内容 |
|---|---|
| UT/ST | `test/cgtsv_interleaved_batch/arch35/`：三 algo、交错 offset、系数不变、RHS 原位、workspace 对齐/不足、m/batch 边界、非法枚举、溢出、空指针、重复调用、异步 |
| ATK 精度 | 固定 200 + 随机 800；`--pair cpu_npu`；普通/ACC/特殊值同套件 |
| 性能 | `official_performance.json` 203 条；`collect_npu.py` + `compare_gpu_npu.py`；Kernel 逐例 ≥0.3 |
| 内存 | 逐 algo workspace、峰值/额外峰值、L2 原始证据；>500MiB 专项按任务书路线 |
| 适配 | `DECEMBER_NPU_ADAPTER` 模块实现 `execute/prepare`，绑定当前流与资源释放 |

---

# 九、交付与合入

- 代码：`sparse/cgtsv_interleaved_batch/` + `include/cann_ops_sparse.h` + `test/` + `CMakeLists.txt`，PR 到 `cann/ops-sparse`。
- 验收：`task_submission/` 按任务书 §4（算子、精度、性能、内存、工程、日志哈希）。
- 文档：本设计 + `README.md`（接口、布局、三 algo 行为、workspace 公式、错误语义）。
- 未在真实 950 采集的数据一律标 `NOT_RUN/未验证`，不填估算基线。

---

# 十、风险与待验证

| 风险 | 处置 |
|---|---|
| 950PR 环境未就绪（token） | 报名同时恢复 `hiscend/499150`；备选 hidevlab 950PR |
| P-003 297.5µs 门槛 | M3 首探；不足则结构级优化 |
| QR 共轭/旋转方向 | 以 `banded.py::_qr_solve` 为规范，小例逐位对拍 |
| LU 行交换公式 | 以 LAPACK `xgtsv` 为准，穷举主元交替 |
| `real/imag` 字段名 | 已登记映射；必要时统一改名 |
| L2 任务书参考值 112 MiB 与本机实测 128 MiB 不一致 | 已实测本机为 134217728 B；工作区上界仍取任务书 112 MiB，11.9 MiB 远低于两者 |
| 13 天窗口 | M1 冻结设计，M2/M3 并行，M4 一次全量 |
