# aclsparseCgpsvInterleavedBatch 算子详细设计文档（Ascend 950）

| 元数据项 | 内容 |
| --- | --- |
| 社区任务名称 | 12月社区任务-aclsparseCgpsvInterleavedBatch算子开发（950） |
| 任务编号 | `73a6ef6e26434862897adab87b298746` |
| 贡献者目录 | `m0_64481238` |
| 目标合入仓库 | `cann/ops-sparse`（复用并扩展已有 `sparse/gpsv_interleaved_batch/arch35/` 目录） |
| 适配芯片架构 | Ascend 950（`DAV_3510` / `arch35`，支持 950PR 与 950DT；正式验收平台为 950PR） |
| 对标标杆接口 | CUDA Toolkit 12.6.3 cuSPARSE `cusparseCgpsvInterleavedBatch_bufferSizeExt` / `cusparseCgpsvInterleavedBatch`（`algo=0`） |
| 公共复数 ABI | `aclsparseComplex64`（`{float real; float imag;}`，8 字节，成员偏移 0 / 4） |
| 设计文档目标路径 | `04_tasks/01_community-task-2026/tasklist/73a6ef6e26434862897adab87b298746-aclsparseCgpsvInterleavedBatch-950/m0_64481238/docs/design.md` |
| 核心求解方案 | Warp 合并访存交错布局复数 Givens-QR 五对角求解器（`DAV_3510` SIMT） |
| 当前文档状态 | 详细设计评审阶段；NPU 实机精度、203 例性能与 HBM 内存采集均待编码实现后在 950PR/950DT 上板验证 |

---

## 一、需求背景（required）

### 1.1 应用场景与现有能力缺口

高阶有限差分格式（如四阶中心差分、紧致差分）与四阶偏微分方程（如双调和方程、欧拉-伯努利梁振动方程及频域复阻尼波动方程）的隐式时间离散，都会在每个空间网格线或物理通道上产生大量相互独立的五对角复数线性方程组 $A^{(b)} x^{(b)} = y_0^{(b)}$。在多物理场并行仿真、科学机器学习（SciML）物理信息层以及频域波场反演中，这些窄带系统的批量规模可达数十至数千组，且数据常以交错布局（Interleaved Layout）排布，使得同一网格行在不同样本上的元素在显存中连续存放。

直接将五对角系统展开为稠密矩阵进行分解会导致存储与算力开销从 $O(m \cdot \text{batchCount})$ 膨胀至 $O(m^2 \cdot \text{batchCount})$ 与 $O(m^3 \cdot \text{batchCount})$，在大阶数（如 $m = 16384$）下完全不可行。另一方面，复数非对称五对角矩阵通常不满足厄米正定或无主元 LU 稳定性条件，引入正交 QR 分解（`algo=0`）可在不执行行置换的前提下兼顾数值稳定性与规整访存。

目前 `cann/ops-sparse` 仓中已在 `sparse/gpsv_interleaved_batch/arch35/` 提供了单精度实数 `aclsparseSgpsvInterleavedBatch` 的 950 架构实现，但尚未补齐单精度复数 `complex64` 版本 `aclsparseCgpsvInterleavedBatch` 及其工作区查询接口 `aclsparseCgpsvInterleavedBatch_bufferSizeExt`，也缺乏跨接口统一的 `aclsparseComplex64` 公共 ABI 定义与布局断言。本方案在复用既有 `arch35` 目录与工程骨架的基础上，完整设计复数五对角交错批求解器的主机侧接口、设备侧 SIMT QR 内核、工作区契约与验收验证方案。

### 1.2 Ascend 950（`DAV_3510`）微架构契合度与技术路线

Ascend 950（`DAV_3510` / `arch35`）的 VectorCore（AIV）引入了成熟的 **SIMT 线程执行模型**（硬件按 32 线程构成 Warp，每 AIV 配备 4 个 Warp Scheduler，支持 `__gm__` 直访与片上 DCache 缓冲），其 256 KB 物理 UB 扣除 8 KB 系统预留后可供用户灵活配置动静态内存与 32 KB～128 KB SIMT Data Cache。

交错布局 `[m, batchCount]` 与 `DAV_3510` SIMT 执行模型具有天然的硬件亲和性：
1. **100% 合并 Warp 事务**：将 1 个 SIMT 线程绑定至 1 个批次索引 $b$，使同一 Warp 内的 32 个相邻通道（Lane 0～31）在读取任意一条对角线 `ds/dl/d/du/dw` 或右端项 `x` 的第 $i$ 行时，精准命中地址连续的 $32 \times 8\text{ B} = 256\text{ B}$（恰好对应 2 条 128B 缓存行），彻底消除跨步访存放大；
2. **零跨线程同步与逐位确定性**：不同批次 $b$ 在数学上完全解耦，单线程独立完成所属方程的列向 Givens 消元与回代，全过程无需核间 `SyncAll`、无需核内原子写，天然保证相同输入下跨次重复执行的逐比特（bit-exact）确定性；
3. **小批量多核扩散与大批量合并访存兼顾**：面对小批量长链场景（如 `P-002: m=16384, batchCount=8`）与高批量场景（如 `P-003: m=1024, batchCount=256`），通过 Host 侧动态核数分发避免所有批次挤占单核，充分发挥 950PR 多 AIV 算力与 L2 缓存广播优势。

---

## 二、需求分析（required）

### 2.1 数学定义与功能语义红线

算子对 `batchCount` 组相互独立的 $m$ 阶复数五对角线性方程组执行基于 QR 分解的原地求解：

$$
A^{(b)} x^{(b)} = y_0^{(b)}, \qquad b \in \{0, 1, \dots, \text{batchCount} - 1\}
$$

对于每一批次 $b$，五条 `complex64` 对角向量分别对应矩阵 $A^{(b)} \in \mathbb{C}^{m \times m}$ 的固定偏移带：
- `ds`：偏移 $-2$，对应 $A^{(b)}_{i, i-2}$（$2 \le i < m$）；
- `dl`：偏移 $-1$，对应 $A^{(b)}_{i, i-1}$（$1 \le i < m$）；
- `d`：偏移 $0$，对应主对角线 $A^{(b)}_{i, i}$（$0 \le i < m$）；
- `du`：偏移 $+1$，对应 $A^{(b)}_{i, i+1}$（$0 \le i < m - 1$）；
- `dw`：偏移 $+2$，对应 $A^{(b)}_{i, i+2}$（$0 \le i < m - 2$）。

所有输入数组（`ds`、`dl`、`d`、`du`、`dw`）与右端项/解数组（`x`）均采用统一交错存储规则，逻辑维度 `[m, batchCount]`，任意元素 $(i, b)$ 映射至一维设备内存偏移：

$$
\text{offset}(i, b) = i \cdot \text{batchCount} + b, \qquad 0 \le i < m,\; 0 \le b < \text{batchCount}
$$

任务书划定的七项核心功能约束必须无条件遵守：
1. **维度合法域**：严格支持 $1 \le m \le \text{INT\_MAX}$ 且 $1 \le \text{batchCount} \le \text{INT\_MAX}$（含 $m = 1, 2, 3$ 及 $\text{batchCount} = 1$ 小阶边界）；任何尺寸乘法及字节数计算均须完成无符号 64 位防溢出检查；
2. **端点置零契约**：对任意批次 $b$ 与有效行 $i \in [0, m)$，只要对应列号 $i + \text{offset} \notin [0, m)$，该对角分量必须为零（即 $m \ge 1$ 时 `ds[0,b]=dl[0,b]=du[m-1,b]=dw[m-1,b]=0`，$m \ge 2$ 时另有 `ds[1,b]=dw[m-2,b]=0`）；
3. **严格限定算法与功能边界**：仅支持 `algo = 0`（QR 正交分解）；其余 `algo` 取值、矩阵转置、非交错连续拼接布局、按组独立阶数、隐式广播以及单组多 RHS 均不在范围内，须明确返回拒绝状态码；严禁混用选主元 LU 或其他非 QR 求解路径；
4. **原地覆盖与只读保护**：调用前 `x` 存放初始右端项，求解完成后解向量直接写回原 `x` 缓冲地址（核验同址与批次隔离）；五条输入系数数组 `ds`、`dl`、`d`、`du`、`dw` 在求解前后必须保持**逐位不变**；
5. **纯异步流执行**：所有设备任务提交至 `handle` 绑定的 stream 异步执行，接口内部禁止插入设备全局同步调用；
6. **禁止非法重叠别名**：输入系数数组、`x` 与工作区 `pBuffer` 之间不允许不支持的内存重叠；
7. **裸指针能力边界声明**：底层 C 裸指针无法获知调用方实际申请的缓冲区字节容量，缓冲区容量合法性由上层封装保证，底层校验不宣称能拦截任意越界指针。

### 2.2 公共复数 ABI 与对外 C 函数原型

公共复数类型 `aclsparseComplex64` 与两段式 C 接口声明统一纳入 `ops-sparse` 公共头文件（优先复用库内已有公共类型、句柄 `aclsparseHandle_t` 与状态码 `aclsparseStatus_t`，严禁在私有测试头中伪造重复声明）：

```c
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float real;  /* 字节偏移 0 */
    float imag;  /* 字节偏移 4 */
} aclsparseComplex64;  /* 总大小 8 字节，与双 FP32 交错布局二进制等价 */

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

#ifdef __cplusplus
}
#endif
```

ABI 一致性通过编译期静态断言强制锁定，并在公共库导出符号表与兼容性单元测试中双向验证：

```cpp
static_assert(sizeof(aclsparseComplex64) == 8, "aclsparseComplex64 size must be 8 bytes");
static_assert(offsetof(aclsparseComplex64, real) == 0, "real offset must be 0");
static_assert(offsetof(aclsparseComplex64, imag) == 4, "imag offset must be 4");
static_assert(alignof(aclsparseComplex64) >= alignof(float), "alignment mismatch");
```

注：求解函数 `aclsparseCgpsvInterleavedBatch` 中 `ds/dl/d/du/dw` 沿用 cuSPARSE 对标原型的非 `const` 可写指针声明，但 Ascend 950 实际执行保证绝不改写任何系数缓冲内容。

### 2.3 参数检查契约一览

| 参数名 | 类型与数据布局 | 合法范围与约束 | 异常拦截与错误行为 |
| --- | --- | --- | --- |
| `handle` | `aclsparseHandle_t` | 有效初始化句柄，关联设备与当前上下文一致 | 无效或设备不一致时立即返回句柄/设备错误码，不启动 Kernel |
| `algo` | `int32` | 仅允许 `0`（QR 分解） | 非 `0` 值返回不支持配置错误码，与非法参数分开校验 |
| `m` | `int32` | $1 \le m \le \text{INT\_MAX}$，且尺寸乘法无溢出 | $m < 1$ 返回非法参数错误码；乘积溢出返回溢出/资源错误码 |
| `ds, dl, d, du, dw` | Device `aclsparseComplex64*`，逻辑 `[m, batchCount]` | 非空、交错排布、满足端点零约束、求解前后逐位不变 | 空指针或与 `x`/`pBuffer` 发生非法区间重叠在 Host 拦截 |
| `x` | Device `aclsparseComplex64*`，至少 `m * batchCount` 元素 | 非空、输入 RHS / 原地输出解，逻辑 `[m, batchCount]` | 空指针或与系数/`pBuffer` 地址重叠立即拒绝 |
| `batchCount` | `int32` | $1 \le \text{batchCount} \le \text{INT\_MAX}$，总元素无溢出 | $\text{batchCount} < 1$ 或总字节数溢出时拒绝执行 |
| `pBufferSizeInBytes` | Host `size_t*` | 非空可写主机指针，输出所需工作区字节数 | 空指针返回非法参数错误；溢出时不得写入误导值并返回错误 |
| `pBuffer` | Device `void*` | 容量 $\ge$ 查询值、**128 字节对齐**、不与输入输出重叠 | 所需字节 $> 0$ 时空指针、未按 128B 对齐或重叠别名立即报错 |

### 2.4 验收指标全貌

#### 1. 软硬件基线与工具链
- **功能/精度/性能/内存正式验收平台**：昇腾 **950PR**（同时验证 950DT 正常运行）；参考 950PR 设备 L2 Cache 为 **112 MiB（117,440,512 字节）**，验收报告须附带实际芯片型号及通过 `ACL_DEV_ATTR_L2_CACHE_SIZE` 查询得到的原始字节值。
- **GPU 对标基线**：CUDA Toolkit **12.6.3** 对应 cuSPARSE 库的 `cusparseCgpsvInterleavedBatch`（`algo=0`）。
- **官方 ATK 版本**：从 [ATK 发布仓](https://gitcode.com/AscendTest/ATK) 安装最新已发布 wheel（配套固定集清单记录参考版本为 `26.11.11`、`seed=1240`），用例生成（`atk case`）与运行（`atk task`）使用同一版本，并以 `python -m pip show atk` 记录实际安装信息。

#### 2. 精度验收指标
- **唯一精度标杆**：独立 CPU 参考实现——将相同 `complex64` 系数与 RHS 提升至 `complex128`，独立构造五对角系统并执行 `complex128` QR 求解（不得复用被测 NPU 算法）。
- **测试套件构成**：固定 200 例（`test_cases/accuracy_fixed_200.json`）+ 现场随机 800 例（`test_cases/accuracy.yaml` 独立种子生成），均包含 3 个 ACC 代表场景与特殊值用例；原始采样遵循 50% 均匀分布 `[-5, 5]` + 50% 正态分布（均值 `[-5, 5]`、标准差 `[0.1, 2]`），再经确定性映射构造稳定且满足端点置零的方程组。
- **双分量混合容差判据**：对复数解的实部与虚部分别按 `mixed_tolerance_standard.md` §2.1～2.3 验收：
  - 容差参数：`atol = rtol = 2^-13`；
  - 通过比例：满足 $|a - g| \le \text{atol} + \text{rtol} \cdot |g|$ 的元素占比 $\ge 0.99$（全元素作分母，同号无穷计通过，NaN 不通过）；
  - 最大有限绝对误差：$\le \max(10^{-2},\; 32 \cdot \operatorname{ULP}(g_{\text{low}}))$（仅统计双端有限位置，$g_{\text{low}}$ 为最大误差处 Golden 按 RNE 收窄至 FP32 后的值，ULP 取向 $+\infty$ 方向间距，溢出至无穷时以同号最大有限值计算）；
  - 实、虚任一分量失败或结构/保护区异常均判整例失败；同时逐组输出 `complex128` 残差 $\|A x - \text{rhs}_0\|_\infty$ 与归一化后向误差。
- **代表场景与专项覆盖**：
  - `ACC-001`（小规模非对称五对角）：`m=7, batchCount=3`，五条对角全非零复数并守端点零，验证交错地址、端点与只读系数；
  - `ACC-002`（长系统多组交错）：`m=1023, batchCount=16`，复数严格对角占优、每组系数独立，按收窄后 RHS 重算 `complex128` QR Golden，验证非 2 幂阶数与批次无串扰；
  - `ACC-003`（高批量与尺度差异）：`m=257, batchCount=64`，对角主导并混含大/小尺度邻对角，核验残差、逐组误差及可重复性；
  - 特殊值（`signed_zero`、`nan_rhs`、`inf_rhs`、`singular`）单列诊断统计，同一批次中其余良定系统继续与 CPU Golden 比对。

#### 3. 性能验收指标（203 条冻结清单）
基于冻结文件 `test_cases/official_performance.json`（覆盖 $m \in [31, 16384]$、$\text{batchCount} \in [1, 256]$，共 203 例）及官方附件 `test_cases/performance/gpu_performance_cgpsvInterLeavedBatch.csv`，每例至少预热 10 次、正式采集至少 30 次，归并单次 `solve` 调用内全部设备 Kernel 耗时后取中位数，**逐例**满足：

$$
\frac{\text{GPU solve Kernel 中位数}}{\text{NPU solve Kernel 中位数}} \ge 0.3
$$

下表汇总末 3 条代表例的 GPU 标杆基线（引用自官方任务书及冻结 CSV，NPU 实测值待上板填报）：

| 代表例 | `case_index` | `m / batchCount` | 典型规模特征 | GPU Kernel 中位数（$\mu\text{s}$） | GPU Event 参考（$\mu\text{s}$） | 0.3x NPU Kernel 红线（$\mu\text{s}$） |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| `P-001` | 200 | `4096 / 32` | 中长五对角系统、适中批量 | 3118.0585 | 3133.7919 | $\le 10393.5283$ |
| `P-002` | 201 | `16384 / 8` | 长系统、小批量 | 12612.1560 | 12630.8002 | $\le 42040.5200$ |
| `P-003` | 202 | `1024 / 256` | 中等系统、高批量 | 818.5750 | 833.6640 | $\le 2728.5833$ |

#### 4. 内存验收指标
- 全规模记录输入就绪基线 HBM、运行总峰值与额外峰值（$\text{peak} - \text{baseline}$），统合框架与原生运行库实际分配（共享内存只计一次），要求额外峰值 $\le \max(16\text{ MiB},\; 1.5 \times \text{GPU 同口径额外峰值})$（$1\text{ MiB} = 1,048,576\text{ B}$）。
- 当物理输入输出总量 $> 500\text{ MiB}$（$524,288,000\text{ B}$，逻辑 I/O 为 $6 \cdot m \cdot \text{batchCount} \cdot 8\text{ B}$，如 `--memory-only` 专项 $m=4096, \text{batchCount}=4096$ 对应 $805,306,368\text{ B} = 768\text{ MiB}$）时，须满足以下两条路线之一：
  1. **总峰值比例路线**：NPU 真实峰值内存 $\le 1.5 \times \text{GPU 真实峰值内存}$；
  2. **工作区片上路线**：最大验收规模工作区 $\le \min(112\text{ MiB},\; \text{设备查询 L2 容量})$ 并提交片上使用证据。

---

## 三、详细设计（required）

### 3.1 总体分层架构与数据流

本方案面向 `DAV_3510` SIMT 微架构设计 **Warp 合并交错复数 Givens-QR 五对角求解器**，将计算解耦为“Host 契约与分核路由层”、“设备端 AIV 入口分发层”以及“SIMT 单线程逐批次 QR 求解核”三层结构：

```mermaid
flowchart LR
    API["公共 C 接口 aclsparseCgpsvInterleavedBatch"] --> CHK["Host 校验: handle / algo=0 / m>=1 / batch>=1 / 溢出 / 128B对齐 / 重叠"]
    CHK --> ROUTE["Host Tiling: 平台核数查询 / 小批量扩散或合并分核 / 32或64位索引判定"]
    ROUTE --> LAUNCH["异步入队至 handle 绑定 Stream"]
    LAUNCH --> KERNEL["AIV 入口 Kernel: 解析 TilingData 与 5段工作区指针"]
    KERNEL --> FAST{"m 阶数分发"}
    FAST -- "m == 1" --> M1["一阶快速路径: Smith 复数标量除法"]
    FAST -- "m == 2" --> M2["二阶快速路径: 单次复数 Givens + 2x2 回代"]
    FAST -- "m >= 3" --> QR["一般路径: 前向双 Givens 消元写 R0..R4"]
    QR --> BSUB["反向五带回代: 4槽滑窗 + Smith 复数除法"]
    M1 --> OUT["原地更新交错输出 x, 五系数保持逐位只读"]
    M2 --> OUT
    BSUB --> OUT
```

关键设计决策解析：
1. **为何选用“一线程一批次”映射**：对于交错排布 `[m, batchCount]`，沿行 $i$ 的 QR 消元具有强串行递归依赖，而沿批次 $b$ 的所有子系统完全独立。一线程负责一个批次时，Warp 内 32 线程天然对齐到连续 32 个复数地址（256B），读取 `ds/dl/d/du/dw/x` 与写入工作区 `r0..r4` 均为满带宽合并事务，避免任何跨线程 Shuffle 或共享内存转置开销。
2. **为何选择 5 平面工作区而非修改输入缓冲**：由于接口强约束 `ds/dl/d/du/dw` 必须逐位只读，且带状 QR 分解会引入两条额外的上三角填充带（偏移 `+3` 的 `r3` 与偏移 `+4` 的 `r4`），本方案在 128B 对齐的 `pBuffer` 中划出 5 个等大交错平面存储上三角因子 `r0, r1, r2, r3, r4`，而在前向消元过程中将当前活跃行的中间修改态保留在线程私有寄存器内，完全省去对旧对角线的冗余回写。

### 3.2 异步调用生命周期与流同步时序

`aclsparseCgpsvInterleavedBatch_bufferSizeExt` 与 `aclsparseCgpsvInterleavedBatch` 严格遵循两段式异步执行契约，调用链中不触发任何阻塞型设备同步：

```mermaid
sequenceDiagram
    participant App as "调用方 / 验收适配层"
    participant Host as "Host API 与 Tiling 层"
    participant RT as "ACL Runtime 异步流"
    participant AIV as "Ascend 950 AIV SIMT Kernel"

    App->>Host: "bufferSizeExt(handle, algo, m, ptrs..., batchCount, &wsBytes)"
    Host->>Host: "校验 handle/algo=0/维度与 uint64 溢出，计算 5 段 128B 对齐字节数"
    Host-->>App: "返回 ACLSPARSE_STATUS_SUCCESS 与 wsBytes"

    App->>RT: "按 wsBytes 申请 128B 对齐设备工作区 pBuffer"
    App->>Host: "aclsparseCgpsvInterleavedBatch(handle, algo, m, ptrs..., batchCount, pBuffer)"
    Host->>Host: "校验非空/128B对齐/区间无重叠，构造 TilingData 与 blockDim"
    Host->>RT: "将 Kernel 异步发射到 handle 绑定 Stream（无设备同步）"
    Host-->>App: "立即返回状态码，控制权交还调用方"

    RT->>AIV: "在目标 Stream 上按序调度 AIV SIMT VF 执行"
    AIV->>AIV: "每线程完成所属批次前向双 Givens 消元与五带回代，原地写回 x"
    App->>RT: "由调用方在需要读回或计时边界处显式同步 Stream"
```

并发与流复用约束说明：
- **同 Stream 顺序复用**：同一 stream 上连续调用多个 `aclsparseCgpsvInterleavedBatch` 可安全复用同一块满足容量下限的 `pBuffer`，硬件流保序机制确保前一次求解结束后才启动下一次。
- **跨 Stream 并发隔离**：不同并发 stream 同时执行时，调用方必须为各 stream 分配互不重叠的 `pBuffer` 与 `x` 缓冲区；允许只读共享相同的系数数组 `ds/dl/d/du/dw`。
- **重复调用状态无关性**：算子不缓存任何跨调用中间态；测试在每次调用前将初始 `rhs0` 还原至 `x`，即可获得逐位一致的求解输出。

### 3.3 核心数值算法与精度稳定性设计

#### 1. 防溢出复数模长与酉复数 Givens 旋转

设在第 $i$ 列消元中，主元位置为 $a = a_r + \mathrm{i} a_i$，待消元子对角元素为 $g = g_r + \mathrm{i} g_i$（对应 $i+1$ 行的 `dl` 或 $i+2$ 行的 `ds`）。为防止直接计算 $|a|^2 + |g|^2$ 在大指数（$> 2^{63}$）处上溢至 `Inf` 或在极小指数（$< 2^{-63}$）处下溢为 `0`，采用最大分量预缩放 `ScaledComplexHypot`：

$$
s_{\max} = \max(|a_r|, |a_i|, |g_r|, |g_i|)
$$

当 $s_{\max} = 0$ 时直接令 $c = 1,\; s = 0 + 0\mathrm{i}$（恒等变换）；否则令归一化分量 $(\hat{a}_r, \hat{a}_i, \hat{g}_r, \hat{g}_i) = (a_r, a_i, g_r, g_i) / s_{\max}$，并计算：

$$
\rho = s_{\max} \cdot \sqrt{\hat{a}_r^2 + \hat{a}_i^2 + \hat{g}_r^2 + \hat{g}_i^2}, \qquad |a| = s_{\max} \cdot \sqrt{\hat{a}_r^2 + \hat{a}_i^2}
$$

随后构造与 LAPACK `clartg` 及独立 `complex128` Golden 同口径的 $2 \times 2$ 酉复数 Givens 矩阵 $G$：

$$
G = \begin{pmatrix} c & s \\ -\bar{s} & c \end{pmatrix}, \qquad c = \frac{|a|}{\rho} \in [0, 1], \qquad \alpha = \begin{cases} \dfrac{a}{|a|}, & |a| > 0 \\ 1 + 0\mathrm{i}, & |a| = 0 \end{cases}, \qquad s = \alpha \cdot \frac{\bar{g}}{\rho}
$$

可以验证 $G^H G = I_2$，且对任意两行元素对 $(u, v)$ 施加旋转：

$$
\begin{cases}
u' = c \cdot u + s \cdot v \\
v' = -\bar{s} \cdot u + c \cdot v
\end{cases}
$$

精确满足主元列 $c \cdot a + s \cdot g = \alpha \cdot \rho$、待消元位 $-\bar{s} \cdot a + c \cdot g = 0$。当 $g = 0$ 时自动退化为 $c = 1, s = 0$，无需额外相位扰动，最大限度保留浮点有效位。

#### 2. 五对角带状 QR 消元填充（Fill-In）追踪

原始五对角矩阵的下带宽 $w_L = 2$、上带宽 $w_U = 2$。按列 $i = 0, 1, \dots, m-1$ 顺序施加两次 Givens 旋转：
- **第一次旋转 $G_1$（作用于行 $i$ 与行 $i+1$，当 $i+1 < m$）**：消去 $(i+1, i)$，将行 $i+1$ 位于列 $i+3$ 的 `dw[i+1]` 引入行 $i$，产生第一条填充上对角元素 `r3`（偏移 $+3$）；此时行 $i+1$ 在列 $i$ 归零，剩余有效列为 $i+1, i+2, i+3$。
- **第二次旋转 $G_2$（作用于行 $i$ 与行 $i+2$，当 $i+2 < m$）**：消去 $(i+2, i)$，将行 $i+2$ 位于列 $i+4$ 的 `dw[i+2]` 引入行 $i$，产生第二条填充上对角元素 `r4`（偏移 $+4$）；此时行 $i$ 全部 5 个上三角元素 `(r0, r1, r2, r3, r4)` 及变换后的右端项 $y'_i$ 均已最终定型，随后一次性写出至工作区与 `x[i, b]`。

由于每步仅有“当前行 $i$”与“次行 $i+1$”携带来自前两列消元的中间结果，而“行 $i+2$”总是首次从只读输入 `ds/dl/d/du/dw` 载入，整个前向扫描无需任何临时数组回写下对角线，所有活跃行在迭代结束时直接通过寄存器移位递推至下一步：
- 新活跃行 $a \leftarrow (b'_1, b'_2, b'_3, 0),\; y_a \leftarrow y'_b$；
- 新次活跃行 $b \leftarrow (c'_1, c'_2, c'_3, c'_4),\; y_b \leftarrow y'_c$。

#### 3. Smith 缩放复数除法与五带反向回代

反向回代沿行号 $i = m - 1$ 递减至 $0$，利用线程内 4 个复数滑动寄存器 $(x_{+1}, x_{+2}, x_{+3}, x_{+4})$ 维护最近 4 步已解出的 $x_{i+1}, \dots, x_{i+4}$（越界位初值为 $0$），无需重新从 GM 读取已写回的解：

$$
t_i = y'_i - r_1[i] x_{+1} - r_2[i] x_{+2} - r_3[i] x_{+3} - r_4[i] x_{+4}, \qquad x_i = \operatorname{SmithComplexDiv}(t_i,\; r_0[i])
$$

其中 $\operatorname{SmithComplexDiv}(u + \mathrm{i}v,\; p + \mathrm{i}q)$ 严格实现分情况缩放复数除法，避免分母 $p^2 + q^2$ 溢出或下溢：
- 若 $|p| \ge |q|$：令 $k = q / p$，$\text{den} = p + q \cdot k$，得 $\text{Re} = (u + v \cdot k) / \text{den}$，$\text{Im} = (v - u \cdot k) / \text{den}$；
- 若 $|q| > |p|$：令 $k = p / q$，$\text{den} = q + p \cdot k$，得 $\text{Re} = (u \cdot k + v) / \text{den}$，$\text{Im} = (v \cdot k - u) / \text{den}$。

特殊阶数与边界处理：
- $m = 1$：无下对角需要消元，直接计算 $x[0, b] = \operatorname{SmithComplexDiv}(x[0, b], d[0, b])$，零工作区读写；
- $m = 2$：仅需 1 次复数 Givens 旋转消去 `dl[1, b]`，在寄存器内直接完成 $2 \times 2$ 上三角回代写回 `x[1, b]` 与 `x[0, b]`，同样无需访问 GM 工作区。

### 3.4 Ascend 950（`DAV_3510`）Tiling、资源规划与确定性保证

#### 1. 平台参数动态获取与分核策略

Host 侧严禁硬编码核数或 UB 容量，统一通过 `PlatformAscendC` 在运行时读取目标 950PR/950DT 设备的真实硬件规格：
- `aivCoreNum = ascendcPlatform.GetCoreNumAiv()`（如 950PR PCIe 为 56 核、Server 为 64 核）；
- `ubSize` 经 `GetCoreMemSize(CoreMemType::UB, ubSize)` 获取（`DAV_3510` 用户可用 248 KB，物理 256 KB 扣除 8 KB 系统预留）。

针对本算子批处理维度横跨 $\text{batchCount} \in [1, 256+]$ 甚至 $4096$ 的特点，采用**双区间分核映射**以同时优化 `P-002`（小批量长链）与 `P-003`（高批量）性能：

| 批量区间 | 典型代表例 | `blockDim` 计算 | 单核线程启动策略 | 性能机理 |
| --- | --- | --- | --- | --- |
| 小批量区（$\text{batchCount} \le \text{aivCoreNum}$） | `P-002 (16384×8)`、`P-001 (4096×32)` | `blockDim = batchCount` | `LAUNCH_BOUND(512)`，每核仅 1 活跃线程处理 1 批次 | 规避全部批次挤占单核导致 55 核闲置；8 核并行求解 `P-002` 显著缩短 16384 步串行关键路径，且 64B～256B 行数据由 L2 高效多核广播 |
| 中高批量区（$\text{batchCount} > \text{aivCoreNum}$） | `P-003 (1024×256)`、大规模内存例 `4096×4096` | `blockDim = min(CeilDiv(batchCount, 32), aivCoreNum)` | `LAUNCH_BOUND(512)`，`Dim3(threadNum)` 按 Warp(32) 对齐，全局 Grid-Stride 步进 | 按 32 线程整 Warp 切分批次，确保相邻 Lane 100% 合并读写 256B 连续行数据，同时均衡摊平全部 AIV 核负载 |

#### 2. 寄存器预算、DCache 配置与索引位宽自适应

- **寄存器配额与 `LAUNCH_BOUND(512)`**：`DAV_3510` 上 `LAUNCH_BOUND(1024)` 仅分配 32 个寄存器/线程，而复数五对角滑窗前向消元需常驻约 44～54 个 FP32 寄存器（活跃行 $a$ 占 10 个、次行 $b$ 占 10 个、载入行 $c$ 占 12 个、Givens 系数与索引指针约 16 个）。选用 `LAUNCH_BOUND(512)` 提供 **64 寄存器/线程**，彻底杜绝栈溢出（Register Spill）引发的片外访存退化。
- **DCache 与动态 UB 配置**：纯 SIMT 求解不申请共享 UB 队列，Host 侧按 `SetDynUBufSize(ubSize - DCACHE_SIZE)` 将 SIMT Data Cache 配置为硬件上限 **128 KB**，最大化缓存复用五条输入对角线及相邻迭代的局部热点。
- **32/64 位索引位宽自适应**：Host Tiling 判定表达式 `static_cast<uint64_t>(m) * static_cast<uint64_t>(batchCount) > INT32_MAX`，结果编入 `tilingKey`：常规规模走 `ADDR_T = uint32_t` 模板分支以减少地址寄存器压力与指令数；超大总元素数自动路由至 `ADDR_T = uint64_t` 分支并在乘法前显式转宽，避免 32 位下标截断。
- **逐位确定性保障**：每条方程的消元顺序与浮点运算结合次序完全固定，不依赖多核完成先后，无任何原子竞争或非确定性归约，满足相同初始 RHS 重复调用逐位一致。

### 3.5 工作区精确公式、溢出检查与内存验收论证

#### 1. 128 字节对齐工作区分段公式

`aclsparseCgpsvInterleavedBatch_bufferSizeExt` 仅在 `algo == 0` 且参数合法时执行。定义向上 128 字节对齐辅助函数：

$$
\operatorname{Align128}(n) = \left\lceil \frac{n}{128} \right\rceil \times 128
$$

对于任意合法规模 $(m, \text{batchCount})$，先执行无符号 64 位乘法溢出校验：
1. 若 $\text{batchCount} > \lfloor \text{SIZE\_MAX} / m \rfloor$，报溢出错误；记 $N = \text{uint64}(m) \times \text{uint64}(\text{batchCount})$；
2. 若 $N > \lfloor (\text{SIZE\_MAX} - 127) / 8 \rfloor$，报溢出错误；记单平面原始字节数 $S_{\text{raw}} = N \times 8$；
3. 记 128B 对齐后单平面步长 $S_{\text{plane}} = \operatorname{Align128}(S_{\text{raw}})$；
4. 若 $m \le 2$（寄存器直解快速路径），工作区仅保留最小对齐占位 128 字节（或 0 字节按公共库契约统一，本设计返回 `128` 字节以确保非空 128B 对齐校验路径统一）；若 $m \ge 3$，需检查 $S_{\text{plane}} \le \lfloor \text{SIZE\_MAX} / 5 \rfloor$，总工作区精确公式为：

$$
\text{WorkspaceBytes}(m, \text{batchCount}, \text{algo}=0) =
\begin{cases}
128, & m \in \{1, 2\} \\
5 \times \operatorname{Align128}(m \cdot \text{batchCount} \cdot 8), & m \ge 3
\end{cases}
$$

工作区内部按 5 个连续 128B 对齐分段依次排布：
- `[0, S_plane)`：主上三角带 `r0`（偏移 $0$）；
- `[S_plane, 2*S_plane)`：第一上副带 `r1`（偏移 $+1$）；
- `[2*S_plane, 3*S_plane)`：第二上副带 `r2`（偏移 $+2$）；
- `[3*S_plane, 4*S_plane)`：第一填充带 `r3`（偏移 $+3$）；
- `[4*S_plane, 5*S_plane)`：第二填充带 `r4`（偏移 $+4$）。

Host 查询函数与 Kernel 内地址偏移完全共享同一套头内联分段计算函数，确保零偏差。设备端与 Host 侧均不发起任何额外临时 HBM 分配，求解阶段内部隐藏临时内存恒为 **0 B**。

#### 2. 典型规模工作区上界与路线一内存验收分析

| 验收场景 | `m / batchCount` | 物理 I/O（$6 m b \cdot 8\text{ B}$） | 本设计工作区（$5 \cdot \text{Align128}(m b \cdot 8)$） | 相对参考 L2（112 MiB） | 内存路线分析 |
| --- | --- | ---: | ---: | --- | --- |
| `P-001` | `4096 / 32` | 6.00 MiB | 5.00 MiB | 远小于 L2（4.5%） | 全片上 L2 命中，额外峰值 0 B |
| `P-002` | `16384 / 8` | 6.00 MiB | 5.00 MiB | 远小于 L2（4.5%） | 全片上 L2 命中，额外峰值 0 B |
| `P-003`（203 例最大） | `1024 / 256` | 12.00 MiB | 10.00 MiB | 远小于 L2（8.9%） | 全片上 L2 命中，额外峰值 0 B |
| 大内存专项（`--memory-only`） | `4096 / 4096` | 768.00 MiB（$> 500\text{ MiB}$） | 640.00 MiB | 超出 112 MiB | 走**路线 1（总峰值比例路线）** |

针对 $> 500\text{ MiB}$（$524,288,000\text{ B}$）专项规模 $m=4096, \text{batchCount}=4096$，本设计显式采用**路线 1（总峰值实际内存 $\le 1.5\times$ GPU 峰值）**完成内存验收：
- 由官方冻结 GPU 采集 CSV 推演可知，cuSPARSE `cusparseCgpsvInterleavedBatch` 的工作区规模约为 $7 \cdot m \cdot \text{batchCount} \cdot 8 + 512\text{ B}$（`P-001` 为 7.00 MiB、`P-003` 为 14.00 MiB），在 $4096 \times 4096$ 规模下 GPU 工作区预计达 896 MiB，计入 768 MiB 物理输入输出与 128 MiB 封装 RHS 备份后 GPU 峰值约 1792 MiB；
- 本设计因滑窗消元省去下对角与中间副本存储，工作区严格仅为 5 平面（640 MiB），同等测量口径下 NPU 预计总峰值约 $768 + 128 + 640 = 1536\text{ MiB}$，约为 GPU 峰值的 **0.86 倍**，留有大幅余量满足 $\le 1.5\times$ 红线；且因求解阶段零额外临时分配，额外峰值严格满足 $\le \max(16\text{ MiB},\; 1.5 \times \text{GPU 额外峰值})$。最终结论以上板真实 HBM 监控（覆盖框架外原生分配）实测数据为准。

### 3.6 异常场景、端点约束与错误码策略

严格区分四类异常语义并返回 `ops-sparse` 公共体系对应的独立状态码，不混淆误报：

| 异常类别 | 触发条件示例 | 检测位置 | 返回语义与副作用保证 |
| --- | --- | --- | --- |
| 句柄/设备错误 | `handle == nullptr`、绑定流设备与当前上下文不一致 | Host 入口首检 | 返回句柄/设备无效状态码，零 Kernel 发射 |
| 不支持配置 | `algo != 0`（如 `-1, 1, 2`） | Host 参数检查 | 返回不支持配置状态码（与 `m<1` 区分验证） |
| 非法参数 | `m < 1`、`batchCount < 1`、任一数据或输出指针为空、`pBuffer` 未 128B 对齐、指针地址区间非法重叠 | Host 参数检查 | 返回非法参数状态码，不触碰任何输入与 `x` 内存 |
| 溢出/资源不足 | `m * batchCount * 8` 或 `5 * planeBytes` 发生 `size_t` 溢出、显存不足或流发射失败 | Host 溢出校验 / Runtime 返回 | 明确返回溢出/分配失败/运行错误码，不伪造成功 |
| 特殊数值与奇异系统 | `nan_rhs`、`inf_rhs`、`singular`、`signed_zero`、非零端点违规 | 设备求解 / 适配层专项校验 | 合法调用完成异步执行；奇异或非有限批次仅影响本批次，保障同批其余良定系统结果精确、五系数逐位不变 |

地址重叠检测说明：Host 侧在确认 $m \cdot \text{batchCount} \cdot 8$ 无溢出后，可对已知逻辑区间 `[ptr, ptr + dataBytes)` 与 `[pBuffer, pBuffer + wsBytes)` 执行区间相交判定，拦截 `x` 与系数数组重叠、`pBuffer` 与任意输入输出重叠的非法调用；但不伪称可检测调用方越界分配尺寸。

### 3.7 工程目录结构与核心代码骨架

遵循 `cann/ops-sparse` 既有 `sparse/gpsv_interleaved_batch/arch35/` 组织规范，在复用原有 FP32 `aclsparseSgpsvInterleavedBatch` 框架的基础上增量扩展 `complex64` 实现：

```text
ops-sparse/
├── include/
│   └── cann_ops_sparse.h                              # 新增 aclsparseComplex64 结构体与 Cgpsv 两接口声明
├── sparse/
│   └── gpsv_interleaved_batch/
│       ├── CMakeLists.txt                             # 注册 complex64 Host/Kernel 构建目标与导出符号
│       └── arch35/
│           ├── gpsv_interleaved_batch_common.h        # 共享工作区分段公式、溢出校验、128B对齐工具
│           ├── gpsv_interleaved_batch_tiling.h        # TilingData 结构与 tilingKey 位编码（含 ADDR_T）
│           ├── gpsv_interleaved_batch_host.cpp        # 扩展 aclsparseCgpsvInterleavedBatch(_bufferSizeExt)
│           ├── gpsv_interleaved_batch_complex_math.h  # __simt_callee__ 复数 Smith 除法 / ScaledHypot / Givens
│           └── gpsv_interleaved_batch_complex_kernel.cpp # DAV_3510 SIMT VF 实现（m=1/m=2/m>=3 路径）
├── docs/
│   └── aclsparseCgpsvInterleavedBatch.md              # 公共接口与工作区契约文档
└── test/
    └── gpsv_interleaved_batch/
        ├── ut_cgpsv_interleaved_batch.cpp             # ABI断言、参数/溢出/对齐/algo负向、小阶边界 UT
        ├── st_cgpsv_interleaved_batch.cpp             # 设备端功能、并发流与重复调用确定性 ST
        └── npu_adapter_cgpsv.py                       # 对接官方 ATK 与 collect_npu.py 的 NPU 原生适配模块
```

核心 Ascend C SIMT 内核关键骨架（设计示意）：

```cpp
struct Complex64 {
    float r;
    float i;
};

__simt_callee__ __aicore__ inline Complex64 SmithComplexDiv(Complex64 num, Complex64 den) {
    float ar = den.r >= 0.0f ? den.r : -den.r;
    float ai = den.i >= 0.0f ? den.i : -den.i;
    Complex64 out;
    if (ar >= ai) {
        float ratio = den.i / den.r;
        float denom = den.r + den.i * ratio;
        out.r = (num.r + num.i * ratio) / denom;
        out.i = (num.i - num.r * ratio) / denom;
    } else {
        float ratio = den.r / den.i;
        float denom = den.i + den.r * ratio;
        out.r = (num.r * ratio + num.i) / denom;
        out.i = (num.i * ratio - num.r) / denom;
    }
    return out;
}

__simt_callee__ __aicore__ inline void ComputeComplexGivens(
    Complex64 a, Complex64 b, float& cosVal, Complex64& sinVal) {
    float ar = a.r >= 0.0f ? a.r : -a.r;
    float ai = a.i >= 0.0f ? a.i : -a.i;
    float br = b.r >= 0.0f ? b.r : -b.r;
    float bi = b.i >= 0.0f ? b.i : -b.i;
    float scale = ar > ai ? ar : ai;
    float bmax = br > bi ? br : bi;
    if (bmax > scale) { scale = bmax; }
    if (scale == 0.0f || bmax == 0.0f) {
        cosVal = 1.0f;
        sinVal = {0.0f, 0.0f};
        return;
    }
    float invScale = 1.0f / scale;
    float har = a.r * invScale;
    float hai = a.i * invScale;
    float hbr = b.r * invScale;
    float hbi = b.i * invScale;
    float normA = sqrtf(har * har + hai * hai);
    float rho = sqrtf(har * har + hai * hai + hbr * hbr + hbi * hbi);
    cosVal = normA / rho;
    Complex64 alpha = (normA > 0.0f) ? Complex64{har / normA, hai / normA} : Complex64{1.0f, 0.0f};
    float invRho = 1.0f / rho;
    /* s = alpha * conj(b_scaled) / rho */
    float cbR = hbr * invRho;
    float cbI = -hbi * invRho;
    sinVal.r = alpha.r * cbR - alpha.i * cbI;
    sinVal.i = alpha.r * cbI + alpha.i * cbR;
}

template <typename ADDR_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void CgpsvQrSimtKernel(
    int32_t m, int32_t batchCount, ADDR_T planeElems,
    __gm__ const Complex64* ds, __gm__ const Complex64* dl,
    __gm__ const Complex64* d,  __gm__ const Complex64* du,
    __gm__ const Complex64* dw, __gm__ Complex64* x,
    __gm__ Complex64* rBase) {
    ADDR_T tid = static_cast<ADDR_T>(AscendC::Simt::GetBlockIdx()) *
                 static_cast<ADDR_T>(AscendC::Simt::GetThreadNum()) +
                 static_cast<ADDR_T>(AscendC::Simt::GetThreadIdx());
    ADDR_T stride = static_cast<ADDR_T>(AscendC::Simt::GetBlockNum()) *
                    static_cast<ADDR_T>(AscendC::Simt::GetThreadNum());
    ADDR_T bc = static_cast<ADDR_T>(batchCount);

    __gm__ Complex64* r0 = rBase;
    __gm__ Complex64* r1 = rBase + planeElems;
    __gm__ Complex64* r2 = rBase + planeElems * 2;
    __gm__ Complex64* r3 = rBase + planeElems * 3;
    __gm__ Complex64* r4 = rBase + planeElems * 4;

    for (ADDR_T b = tid; b < bc; b += stride) {
        /* 初始化活跃行 a(row 0) 与 b(row 1) 于私有寄存器 */
        Complex64 a0 = d[b], a1 = du[b], a2 = dw[b], a3 = {0.0f, 0.0f}, ya = x[b];
        Complex64 b0 = dl[bc + b], b1 = d[bc + b], b2 = du[bc + b], b3 = dw[bc + b], yb = x[bc + b];

        /* 前向双 Givens QR 消元，仅写出定型后的 R 行至工作区 */
        for (int32_t i = 0; i < m; ++i) {
            ADDR_T rowOff = static_cast<ADDR_T>(i) * bc + b;
            Complex64 a4 = {0.0f, 0.0f};
            if (i + 1 < m) {
                float c1; Complex64 s1;
                ComputeComplexGivens(a0, b0, c1, s1);
                /* 施加 G1 至 (a0..a3, ya) 与 (b0..b3, yb)，消去 b0 */
                ApplyGivens4(c1, s1, a0, a1, a2, a3, ya, b0, b1, b2, b3, yb);
            }
            Complex64 c1v = {0.0f, 0.0f}, c2v = {0.0f, 0.0f}, c3v = {0.0f, 0.0f}, c4v = {0.0f, 0.0f}, yc = {0.0f, 0.0f};
            if (i + 2 < m) {
                ADDR_T row2Off = static_cast<ADDR_T>(i + 2) * bc + b;
                Complex64 c0v = ds[row2Off];
                c1v = dl[row2Off]; c2v = d[row2Off]; c3v = du[row2Off]; c4v = dw[row2Off]; yc = x[row2Off];
                float c2; Complex64 s2;
                ComputeComplexGivens(a0, c0v, c2, s2);
                /* 施加 G2 至 (a0..a4, ya) 与 (c0..c4, yc)，消去 c0v 并填充 a4 */
                ApplyGivens5(c2, s2, a0, a1, a2, a3, a4, ya, c0v, c1v, c2v, c3v, c4v, yc);
            }
            r0[rowOff] = a0; r1[rowOff] = a1; r2[rowOff] = a2; r3[rowOff] = a3; r4[rowOff] = a4;
            x[rowOff] = ya;
            /* 寄存器滑窗推进至下一列，零额外 GM 写操作 */
            a0 = b1; a1 = b2; a2 = b3; a3 = {0.0f, 0.0f}; ya = yb;
            b0 = c1v; b1 = c2v; b2 = c3v; b3 = c4v; yb = yc;
        }

        /* 反向五带回代：寄存器保留最近 4 个解向量，不重读 x */
        Complex64 x1 = {0.0f, 0.0f}, x2 = {0.0f, 0.0f}, x3 = {0.0f, 0.0f}, x4 = {0.0f, 0.0f};
        for (int32_t i = m - 1; i >= 0; --i) {
            ADDR_T rowOff = static_cast<ADDR_T>(i) * bc + b;
            Complex64 rhs = x[rowOff];
            rhs = CSubMul(rhs, r1[rowOff], x1);
            rhs = CSubMul(rhs, r2[rowOff], x2);
            rhs = CSubMul(rhs, r3[rowOff], x3);
            rhs = CSubMul(rhs, r4[rowOff], x4);
            Complex64 sol = SmithComplexDiv(rhs, r0[rowOff]);
            x[rowOff] = sol;
            x4 = x3; x3 = x2; x2 = x1; x1 = sol;
        }
    }
}
```

---

## 四、可维可测分析

### 4.1 单元测试（UT）与接口契约校验规划

1. **ABI 与符号导出 UT**：核验公共头文件 `aclsparseComplex64` 的 `sizeof == 8`、`offsetof(real) == 0`、`offsetof(imag) == 4`；通过动态库符号表检查 `aclsparseCgpsvInterleavedBatch_bufferSizeExt` 与 `aclsparseCgpsvInterleavedBatch` 导出一致性。
2. **参数与负向错误码分层 UT**：
   - `handle == nullptr` / 设备不匹配；
   - `algo = -1, 1, 2`（验证独立返回不支持配置错误）；
   - `m = 0, -5`、`batchCount = 0, -1`；
   - 尺寸乘法溢出（如 `m = INT_MAX, batchCount = INT_MAX`）；
   - 空数据指针、`pBufferSizeInBytes == nullptr`、`pBuffer == nullptr`；
   - `pBuffer` 未按 128B 对齐（如 `+4B`, `+64B`, `+127B` 偏移）；
   - 输入输出与工作区非法地址重叠；
   - 资源不足场景的错误返回无泄漏。
3. **数值基元微测（Minimal Kernel + Golden）**：在 950PR 上先以最小测试 Kernel 单独验证 `complex64` 双 FP32 读写、`SmithComplexDiv`（极端量级 $10^{\pm 35}$）、`ScaledComplexHypot` 及 `m = 1, 2, 3, batchCount = 1` 边界，比对独立 CPU Golden 并留存运行日志。

### 4.2 系统测试（ST）与官方 ATK 验证矩阵

严格遵循任务书验收流程，所有功能、精度、性能与内存正式测试均在 950PR 上执行（同时在 950DT 完成功能兼容性回归）：

| 验证维度 | 测试套件与执行入口 | 覆盖重点与通过判据 | 当前状态 |
| --- | --- | --- | --- |
| 官方 ATK 固定精度 | `accuracy_fixed_200.json`（`bash atk/run_accuracy_atk.sh --suite fixed --pair cpu_npu`） | 200 例含 `ACC-001/002/003` 与特殊值；实/虚双分量 `atol=rtol=2^-13` 占比 $\ge 0.99$，最大有限误差 $\le \max(10^{-2}, 32\cdot\text{ULP}(g_{\text{low}}))$；五系数逐位不变 | 待上板实测 |
| 官方 ATK 随机精度 | `accuracy.yaml`（`bash atk/generate_cases.sh --suite random` + `--suite random --pair cpu_npu`） | 独立种子现算 800 例（50% 均匀 + 50% 正态原始采样映射），逐例输出 `complex128` 残差与后向误差，特殊值单列诊断且良定批次继续比对 | 待上板实测 |
| 异步与并发 ST | 自定义双流/同流设备测试 | 验证原地覆盖地址一致性、同流复用与双流隔离、每次调用前恢复 RHS 的逐位确定性、零设备全局同步 | 待上板实测 |
| 203 例性能对标 | `official_performance.json`（`collect_npu.py` + `compare_gpu_npu.py`） | $\ge 10$ 次预热 + $\ge 30$ 次采样，逐例核对 SHA256 与指纹，`kernel_trace_status == kernel`，全部 203 例满足 `GPU Kernel / NPU Kernel >= 0.3` | 待上板实测 |
| 全规模与大内存专项 | `collect_npu.py` + `--memory-only`（`4096×4096`, 768 MiB I/O） | 采集含原生分配的基线/总峰值/额外峰值；验证额外峰值 $\le \max(16\text{ MiB}, 1.5\times\text{GPU})$ 且大例总峰值 $\le 1.5\times\text{GPU}$；记录 `ACL_DEV_ATTR_L2_CACHE_SIZE` | 待上板实测 |

### 4.3 潜在风险识别与缓解措施

| 风险项 | 影响面 | 根因分析 | 缓解预案 |
| --- | --- | --- | --- |
| `P-002 (16384×8)` 长链串行延迟过高 | 性能红线（需 $\le 42.04\text{ ms}$） | $m = 16384$ 存在深度串行循环，若 8 个批次落在单核且存在栈溢出将导致单步时延飙升 | 启用小批量多核扩散（8 核并行），并以 `LAUNCH_BOUND(512)` 配合编译后寄存器统计确保零栈溢出；必要时展开循环并优化复数 FMA 排布 |
| 极小/极大复数尺度引发中间溢出或 NaN | `ACC-003` 与特殊值诊断 | 朴素复数模长平方与除法在 $|z| > 10^{19}$ 或 $< 10^{-19}$ 溢出或下溢 | 强制使用 `ScaledComplexHypot` 与 `SmithComplexDiv`，在 `normA == 0` 及 `b == 0` 处显式短路处理 |
| 性能采集中出现 `memory_only` 或 `missing_activity` | 比较器判 `not_evaluated` | NPU 适配层在计时窗口内误含拷贝/清零或未打全 profiler 探针 | `prepare()` 阶段完成数据就绪与工作区分配，`reset()` 置于计时窗外，计时窗内仅发射纯 `aclsparseCgpsvInterleavedBatch` 调用 |
| 原生分配器外内存遗漏统计 | 内存验收口径不完整 | 仅读 `torch_npu` 缓存分配器无法反映 ACL 原生工作区或驱动分配 | 联合采集 `torch_npu` 分配指标与 `aclrtGetMemInfo` / `npu-smi` 进程 HBM 轨迹，保留原始日志逐项核对 |

### 4.4 交付件自检清单（设计阶段待实机闭环）

- [ ] `ops-sparse` 算子源码、公共头 `aclsparseComplex64` 与符号导出、构建配置、UT/ST 及接口文档；
- [ ] `task_submission/1 自验证步骤说明.md`（记录软硬件版本、ops-sparse 提交号、ATK wheel 版本与 SHA256、复现命令）；
- [ ] `task_submission/2.1 精度自验证报告.xlsx` 与 `task_submission/2.2 精度自验证日志.log`（950PR 固定 200 + 随机 800 例、残差/后向误差、特殊值分类、系数只读证据）；
- [ ] `task_submission/3.1 性能自验证报告.xlsx` 与 `task_submission/3.2 性能自验证日志.log`（203 例 Kernel 主口径与 Event 参考口径、原始 trace 与输入指纹）；
- [ ] `task_submission/4.1 内存自验证报告.xlsx` 与 `task_submission/4.2 内存自验证日志.log`（基线/总峰值/额外峰值、路线 1 证据与 `ACL_DEV_ATTR_L2_CACHE_SIZE` 实测值）。
