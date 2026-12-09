# aclsparseCgpsvInterleavedBatch 算子设计文档（Ascend 950PR / arch35）

# 需求背景（required）

## 任务来源

本设计对应 2026 年 12 月 CANN 社区任务「aclsparseCgpsvInterleavedBatch 算子开发（950）」（任务 ID：`73a6ef6e26434862897adab87b298746`），目标代码仓为 [cann/ops-sparse](https://gitcode.com/cann/ops-sparse)，验收硬件为昇腾 950PR（`arch35`）。

## 对标接口与问题定义

本任务对标 cuSPARSE `cusparseCgpsvInterleavedBatch_bufferSizeExt` 与 `cusparseCgpsvInterleavedBatch`（CUDA Toolkit 12.6.3），在 `arch35` 平台上以 Ascend C 实现 complex64 交错批量五对角线性方程组 QR 求解。第 $b$ 个系统为：

$$A^{(b)} x^{(b)} = rhs^{(b)}, \quad b = 0,\dots,batchCount-1$$

$A^{(b)} \in \mathbb{C}^{m \times m}$ 为五对角矩阵，五条对角线按距主对角线偏移 −2/−1/0/+1/+2 依次为 `ds/dl/d/du/dw`。第 $i$ 行方程：

$$ds_i x_{i-2} + dl_i x_{i-1} + d_i x_i + du_i x_{i+1} + dw_i x_{i+2} = rhs_i$$

**交错布局**是本算子的核心数据约束：逻辑 shape `[m, batchCount]`，元素 $(i, b)$ 的物理下标为 `i * batchCount + b`（同网格位置跨样本连续存放），五条对角线数组与 RHS `x` 均按此布局；`x` 输入右端项、求解后原地保存解。端点越界分量（列 `i+offset` 超出 `[0, m)`）按约束置零。算法固定 `algo=0`（QR），求解仅更新 `x`，五个系数数组逐位不变。

## 仓内实现现状与判例分析

核查 `cann/ops-sparse` `master`（基准提交 `cf568b6`），与本任务直接相关的仓内事实如下：

1. **实数单精度同族判例已合入**：`aclsparseSgpsvInterleavedBatch`（float 版，arch35）已在仓内，源码位于 `sparse/gpsv_interleaved_batch/arch35/`：
   - `gpsv_interleaved_batch_host.cpp`：参数校验、`kWorkspaceAlignment = 128u` 对齐 workspace 计算（`ComputeWorkspaceBytes`，含 `1<<40` 上界溢出保护）、`aclsparseGetStream` 取流 + `aclrtGetLastError`/`aclrtPeekAtLastError`（`ACL_RT_THREAD_LEVEL`）下发前后错误归因；
   - `gpsv_interleaved_batch_kernel.cpp`：`kernel_do -> __global__ -> Launcher::Process() -> asc_vf_call<GpsvSimtCompute>` 的 SIMT 分层，`kGpsvBatchPerBlock = 32`，grid-stride 循环每线程独立求解若干 batch；
   - `gpsv_interleaved_batch_tiling_data.h`：`{ int32_t m; int32_t batchCount; int64_t wsStride; }`；
   - 测试：`test/gpsv_interleaved_batch/`（host golden/参数头 + arch35 NPU wrapper 与用例，含零旋转专项）。
2. **公共头复数类型体系**：`include/cann_ops_sparse.h` 已有 `aclsparseComplex { float x; float y; }`（L205–208，二进制兼容 `float2`）与别名 `aclsparseComplex_t`（L217）；实数五对角接口声明位于 L2211/L2231。仓内尚无 `aclsparseComplex64` 命名类型与复数版 gpsv 接口。
3. **复数扩展先例**：`aclsparseCgtsv2` 系列已在公共头声明（L2141/L2168），复数三对角求解走的是公共复数类型体系 + 独立 host/kernel 文件的路径，为"复数版求解器 = 复用公共类型/状态码 + 新增接口声明"提供了仓内先例。

本任务 = 在上述实数判例的工程骨架上做 complex64 数值扩展与接口新增，不改动实数版任何行为。

# 需求分析（required）

## 功能需求

1. 新增并导出 `aclsparseCgpsvInterleavedBatch_bufferSizeExt`（workspace 查询）与 `aclsparseCgpsvInterleavedBatch`（求解）两个 C 接口，签名与任务书逐字一致；
2. 仅支持 `algo = 0`（QR）；`m >= 1`、`batchCount >= 1`；交错布局 `i*batchCount+b`；RHS 原地覆盖；系数数组只读逐位不变；
3. workspace 查询返回主机字节数；求解按查询结果分配，`pBuffer` 须 128 字节对齐；同一 handle 绑定 stream 上异步执行，接口内无设备全局同步。

## 约束与错误语义

- 转置、非交错布局、分组独立尺寸、广播、多 RHS、混合 dtype 一律不支持，接口层明确拒绝；
- `algo` 非 0 返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`；`m < 1`、`batchCount < 1`、空指针、`pBuffer` 未对齐返回 `ACL_SPARSE_STATUS_INVALID_VALUE`；handle 为空返回 `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`；
- 所有尺寸乘法与 workspace 字节计算用 64 位无符号运算并设显式上界，溢出返回 `INVALID_VALUE`；
- 裸指针 API 无法获知调用者缓冲区物理容量：容量合法性由调用方按查询值保证，本实现只做**可推导范围**的校验（见详细设计），并在接口文档如实声明，不声称底层必能发现任意越界指针；
- 数组间不支持的重叠别名（如 `x` 与任一系数数组、`pBuffer` 与数据数组区间交叠）做可推导校验并拒绝；残余的任意部分重叠由上层封装按契约排除。

## 复数 ABI 决策

任务书要求公共复数 ABI 使用 `aclsparseComplex64`，定义为 `{float real; float imag;}`、8 字节、字段偏移 0/4，并要求"如公共头已存在统一类型应复用"。仓内现状是存在**布局相同但命名与字段名不同**的 `aclsparseComplex{x, y}`。本设计采取：

- 在公共头 `include/cann_ops_sparse.h` 新增**一等公共类型** `aclsparseComplex64`：

```c
typedef struct aclsparseComplex64 {
    float real;   /* offset 0 */
    float imag;   /* offset 4 */
} aclsparseComplex64;
```

- 附静态布局断言：`sizeof(aclsparseComplex64) == 8`、`offsetof(real) == 0`、`offsetof(imag) == 4`，并断言其与既有 `aclsparseComplex` 二进制布局一致（同 8 字节 `{float, float}` 紧凑布局，无指针重解释风险）；
- 两个新接口签名按任务书使用 `aclsparseComplex64*`，状态码、handle、日志体系全部复用仓内公共定义，不在私有头伪造声明。

该决策同时满足任务书的类型命名契约与"复用公共类型体系"的要求，与 cgtsv2 复数先例的方向一致且更进一步（显式布局断言）。

## 验收指标映射

| 维度 | 任务书判据 | 本设计落点 |
| --- | --- | --- |
| 精度 | ATK 固定 200 + 随机 800；CPU complex128 QR Golden；实/虚分量 `atol=rtol=2^-13`、matched≥0.99、最大有限误差 ≤ `max(1e-2, 32*ULP(g_low))`；系数逐位不变 | 独立 golden 程序 + 全量 ATK 用例，见可维可测分析 |
| 性能 | 203 例逐例 `GPU solve Kernel 中位数 / NPU solve Kernel 中位数 >= 0.3`（≥10 次预热、≥30 次采样） | msprof 归集 solve kernel，见可维可测分析 |
| 内存 | NPU 额外峰值 ≤ `max(16 MiB, 1.5×GPU 额外峰值)`；工作区路线 ≤ 112 MiB（117,440,512 字节，`ACL_DEV_ATTR_L2_CACHE_SIZE` 实测） | workspace 全程驻留 L2，公式见详细设计 |

# 详细设计（required）

## 总体架构

```
bufferSizeExt:  host 参数/溢出校验 -> 纯主机算式返回字节数（不解引用任何 device 指针）
solve:          host 校验 -> workspace 复核 -> 取绑定 stream -> SIMT kernel 异步下发 -> 入队错误捕获
kernel:         每线程独立求解 1 个 batch 的复数 QR/Givens 前向消元 + 带状回代（grid-stride）
```

查询接口不解引用系数指针（host 侧纯算术，不产生设备访问、不破坏异步语义）；求解接口仅按查询值复核 `pBuffer` 容量口径（对齐 + 非空 + 可推导区间不重叠），容量充分性由调用方保证。

## 接口设计

```c
aclsparseStatus_t aclsparseCgpsvInterleavedBatch_bufferSizeExt(
    aclsparseHandle_t handle, int algo, int m,
    const aclsparseComplex64* ds, const aclsparseComplex64* dl,
    const aclsparseComplex64* d, const aclsparseComplex64* du,
    const aclsparseComplex64* dw, const aclsparseComplex64* x,
    int batchCount, size_t* pBufferSizeInBytes);

aclsparseStatus_t aclsparseCgpsvInterleavedBatch(
    aclsparseHandle_t handle, int algo, int m,
    aclsparseComplex64* ds, aclsparseComplex64* dl,
    aclsparseComplex64* d, aclsparseComplex64* du,
    aclsparseComplex64* dw, aclsparseComplex64* x,
    int batchCount, void* pBuffer);
```

| 参数 | 校验 | 非法行为 |
| --- | --- | --- |
| handle | 非空且设备一致 | `HANDLE_IS_NULLPTR` / `INVALID_VALUE`，不启动 kernel |
| algo | 仅 0 | 非 0 → `NOT_SUPPORTED` |
| m / batchCount | `>= 1` 且乘法不溢出 | `INVALID_VALUE` |
| ds..dw | 求解接口非空；查询接口不解引用 | `INVALID_VALUE` |
| x | 求解接口非空 | `INVALID_VALUE` |
| pBufferSizeInBytes | 非空 | `INVALID_VALUE` |
| pBuffer | `m >= 2` 时非空且 `% 128 == 0`，与 6 个数据数组区间不重叠 | `INVALID_VALUE` |

## 交错布局与访存设计

- 寻址统一走 `idx(i, b) = (int64_t)i * batchCount + b`，kernel 内以 `int64_t` 计算防 32 位回绕；
- 同一 warp 内相邻线程处理相邻 batch：线程 `t` 访问 `i * batchCount + (b0 + t)` 连续 8 字节 `float2` 形态元素，天然合并访存（`kGpsvBatchPerBlock = 32` 与 warp 宽度对齐，沿袭实数版）；
- 每线程维护 3 行滑动窗口（当前 R 行 + 待消元下两行），每行 5 个带系数 + 1 个右端 = 6 个复数常驻寄存器，消元过程不回读全局内存的中间行。

## QR/Givens 数值算法

### 复数酉 Givens 旋转（防中间溢出的幂次缩放）

对主元 $a$、待消元 $b$，先取 $\sigma = \max(|a_r|,|a_i|,|b_r|,|b_i|)$，用 FP32 指数域构造 2 的幂次缩放因子（乘除 2 的幂无舍入误差）得 $a_s, b_s$，再计算 $h = \sqrt{|a_s|^2 + |b_s|^2}$、相位 $u = a_s / |a_s|$：

$$c = \frac{|a_s|}{h}, \qquad s = \frac{u \cdot \overline{b_s}}{h}, \qquad r = u \cdot h \cdot 2^{-k}$$

满足 $G^H G = I$、$G\begin{pmatrix}a\\b\end{pmatrix} = \begin{pmatrix}r\\0\end{pmatrix}$。同行两元素更新为 $p' = c p + s q$，$q' = -\overline{s} p + c q$。$a_s = 0$ 时退化为 $c=0, s=1, r=b$（换行）。缩放只在指数域平移，不引入额外舍入。

### Smith 复数除法

回代除法 $z = p / q$（$p=p_r+ip_i,\ q=q_r+iq_i$）按分模分情况缩放，避免 $q_r^2 + q_i^2$ 中间溢出：

- $|q_r| \ge |q_i|$：$t = q_i/q_r$，$den = q_r + q_i t$，$z_r = (p_r + p_i t)/den$，$z_i = (p_i - p_r t)/den$；
- 否则：$t = q_r/q_i$，$den = q_i + q_r t$，$z_r = (p_r t + p_i)/den$，$z_i = (p_i t - p_r)/den$。

`m == 1` 与全部回代除法走 Smith 路径；分母为 0 或非有限值时保留 IEEE-754 Inf/NaN 自然传播，不人为截断、不静默换算法。

### 五对角 QR 前向消元与带状回代

五对角（下带宽 2、上带宽 2）经 Givens QR 后上带宽变为 4，R 因子占 5 条对角线：`d'`（0）、`du'`（+1）、`dw'`（+2）、`d4'`（+3 填充）、`d5'`（+4 填充）。`ds/dl` 在前向即时消耗，不落 workspace。

- **前向**（列 $j = 0 \dots m-3$）：先用旋转 $(R_j, row_{j+1})$ 消去 $row_{j+1}$ 的列 $j$ 元素，再用旋转 $(R_j, row_{j+2})$ 消去 $row_{j+2}$ 的列 $j$ 元素；此后 $R_j$ 行 5 条带系数定稿写入 workspace，右端 $b'_j$ 原地写入 `x[j]`；
- **回代**（$i = m-1 \dots 0$，上带宽 4，解窗口在寄存器滑动）：
  $$x_i = \frac{b'_i - du'_i x_{i+1} - dw'_i x_{i+2} - d4'_i x_{i+3} - d5'_i x_{i+4}}{d'_i}$$
  分母调用 Smith 复数除法；
- **规模分支**（沿袭实数版三分支结构）：`m == 1` 直接 Smith 除法出解；`m == 2` 单次旋转 + 两步回代（寄存器闭合，不产生 workspace 流量）；`m >= 3` 走一般滑窗流程；
- **端点防御**：kernel 对 $i + offset \notin [0, m)$ 的贡献按索引边界掩零，与输入约束（调用方置零）双保险，ACC-001 端点用例可核。

### workspace 大小公式与溢出保护

- `m <= 1`：0 字节（无 R 因子落盘）；
- `m >= 2`：每段复数按 16 元素（128 字节）对齐，$\mathrm{segAligned} = \lceil m \cdot batchCount / 16 \rceil \times 16$，5 段（`wsD/wsDU/wsDW/wsD4/wsD5`）总字节数：

$$\mathrm{wsBytes} = 5 \times \mathrm{segAligned} \times 8 = 40 \times \mathrm{segAligned} \ \text{bytes}$$

- 段内偏移以 `int64_t wsStride = segAligned` 计算，段间偏移恒为 128 字节倍数；
- 溢出保护：`(uint64)m * (uint64)batchCount` 及 `40 * segAligned` 均设显式上界（对齐仓内实数版 `1<<40` 口径），超界返回 `INVALID_VALUE`；
- 规模核对：官方 203 例性能套件最大规模 `m=4096, batchCount=64`（262,144 元素）对应 workspace `10.00 MiB`，最大 `m=16384`（×8）对应 `5.00 MiB`，最大 `batchCount=256`（×1024）对应 `10.00 MiB`——全部验收规模 workspace 上界 10 MiB，为 950PR L2 容量（112 MiB）的 9%，前向写入的 R 因子全程驻留 L2 供回代高速复用，且无需前向 memset（回代只读前向已写区间）。

### Host 流程与异步语义

1. 校验序列：handle → algo → m/batchCount/溢出 → 指针非空（求解接口）→ pBuffer 对齐与区间重叠 → 错误即返，不启动 kernel；
2. `aclsparseGetStream(handle, &stream)` 取绑定流，kernel 异步下发；下发前 `aclrtGetLastError(ACL_RT_THREAD_LEVEL)` 清残留使错误归因本次调用，下发后 `aclrtPeekAtLastError` 捕获入队错误（非法启动配置等）；异步执行期错误由后续同步点按 ACL 语义暴露——接口内无设备全局同步，多 stream 并发时各调用使用各自 `pBuffer` 即天然隔离（共用 `pBuffer` 的跨流并发属调用方违约，文档声明）。

## 算子工程落点

沿用实数版目录结构与构建配置：

- `include/cann_ops_sparse.h`：新增 `aclsparseComplex64` 公共类型（含布局断言）与两个接口声明；
- `sparse/gpsv_interleaved_batch/arch35/`：新增 `cgpsv_interleaved_batch_host.cpp`（复数校验/查询/下发）、`cgpsv_interleaved_batch_kernel.cpp/.h`（复数 SIMT 核，`asc_vf_call<CgpsvSimtCompute>`）；编译按精度需要关闭浮点收缩（`-ffp-contract=off`），保证缩放与 Smith 除法的数值口径；
- `sparse/gpsv_interleaved_batch/`：`CMakeLists.txt` 注册新源文件，README 补复数接口说明；
- `test/gpsv_interleaved_batch/`：复数 UT/ST（详见可维可测分析）。

## 支持硬件

| 芯片版本 | 说明 |
| --- | --- |
| Ascend 950PR（arch35） | 功能/精度/性能/内存正式验收平台 |
| Ascend 950DT（arch35） | 同 arch 代码兼容运行 |

# 可维可测分析（required）

## 精度验收方案

- **Golden**：独立 CPU 程序将 complex64 系数与 RHS 升为 complex128，显式构造五对角稠密矩阵做 complex128 QR 求解，不复用被测实现；ACC-002 类用例按收窄后 RHS 重算 Golden；
- **判据**：实/虚分量分别 `atol = rtol = 2^-13`，逐点 `abs(actual-golden) <= atol + rtol*abs(golden)` 比例 ≥ 0.99；各分量最大有限绝对误差 ≤ `max(1e-2, 32*ULP(g_low))`；复数任一分量失败即整例失败；NaN 不通过，Inf 分类/符号错误失败；
- **用例**：官方 ATK 固定 200 例（`accuracy_fixed_200.json`）+ 现场生成 800 例（`accuracy.yaml`），含 ACC-001（`m=7,bc=3` 交错地址/端点/系数只读核对）、ACC-002（`m=1023,bc=16` 非 2 幂长系统组间隔离）、ACC-003（`m=257,bc=64` 高批量尺度差异与重复调用）三类代表场景与特殊值专项；另验 `m=3, batchCount=1` 边界、错误 algo、空指针、对齐/未对齐 workspace、workspace 不足、异步失败传播、同/异 stream 并发隔离；
- **证据**：每例记录 seed、构造方式、比较器与后端；原始五系数数组逐位不变核对；每 RHS 记录 complex128 残差 `||A*x-rhs0||∞` 与归一化后向误差；每次调用前还原 RHS，验证结果不依赖上次原地解。

## 性能验收方案

- 203 例清单 `official_performance.json` GPU/NPU 同源直读，逐例核对输入指纹；每次调用归并全部 solve device kernel，≥10 次预热、≥30 次取中位数；Kernel 为主口径，CUDA Event 端到端仅参考；
- GPU 基线为同接口 `cusparseCgpsvInterleavedBatch algo=0` 实测（任务书随包 CSV），两端同冻结输入、同布局、生成/传输/workspace 分配在计时区间外；
- 代表用例达标线（由任务书 GPU 中位数 ÷ 0.3 推得，NPU 实测【待上机回填】）：P-001（4096×32）≤ 10,393.5 µs；P-002（16384×8）≤ 42,040.5 µs；P-003（1024×256）≤ 2,728.6 µs。

## 内存验收方案

- 采用**工作区验收路线**：提交 workspace 公式 `40 × segAligned` 字节、最大验收规模 10.00 MiB、全部验收规模上界 10.00 MiB，均低于 950PR 经 `ACL_DEV_ATTR_L2_CACHE_SIZE` 实测 L2 容量（任务书口径 112 MiB = 117,440,512 字节）；附实现与内存访问记录证明工作区片上实际使用范围；
- 同步记录输入就绪基线、全过程真实峰值、额外峰值（peak−baseline），NPU 额外峰值不超过 `max(16 MiB, 1.5×GPU 额外峰值)`；输入输出超 500 MiB 规模时按路线 1 复核峰值比；
- 统计覆盖框架分配器之外的真实分配与 RHS 备份，不只用 torch 分配器口径，不按未知 L2 容量推定。

## 兼容性分析

- 新增接口与类型均为**纯增量**：不改动 `aclsparseSgpsvInterleavedBatch`、`aclsparseCgtsv2` 等既有签名、ABI 与行为；`aclsparseComplex64` 与既有 `aclsparseComplex` 布局断言绑定，互不影响；
- 开发完成后回归实数版 `gpsv_interleaved_batch` 全部 UT/ST，保证零退化；
- 状态码、日志、handle/stream 体系全部复用仓内公共设施，接口文档同步补充到 `docs/`。

> 说明：本文档为开发前设计文档，所有 950PR 实测精度、性能与内存数据在上机完成全量自验证后回填至交付报告，文档内不预编任何实测数字。
