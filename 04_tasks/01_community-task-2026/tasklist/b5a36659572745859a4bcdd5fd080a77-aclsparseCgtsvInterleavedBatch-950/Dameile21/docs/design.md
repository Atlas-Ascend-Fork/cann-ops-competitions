# aclsparseCgtsvInterleavedBatch 算子设计文档（Ascend 950）

> 任务链接：https://www.hiascend.com/activities/task-center/details/b5a36659572745859a4bcdd5fd080a77  
> TaskId：`b5a36659572745859a4bcdd5fd080a77`  
> 目标代码仓：`https://gitcode.com/cann/ops-sparse`  
> 目标硬件：Ascend 950PR / 950DT（`dav-3510` / `arch35`，正式验收平台：Ascend 950PR）  
> 提交账号：`Dameile21`（Dario）

---

## 1. 需求背景

### 1.1 需求来源
本任务为 2026 年 12 月 CANN 社区任务「`aclsparseCgtsvInterleavedBatch` 算子开发（950）」，面向昇腾 950 平台在 `ops-sparse` 仓中提供 `complex64` 精度的批量三对角线性方程组交错布局求解算子，对标 CUDA 12.6.3 cuSPARSE 的 `cusparseCgtsvInterleavedBatch_bufferSizeExt` 与 `cusparseCgtsvInterleavedBatch` 接口。

### 1.2 背景介绍与应用价值
在隐式网格时间推进（ADI）、批量一维边值问题、信号滤波及物理启发科学计算（SciML）中，常需同时求解大量独立三对角线性系统：
$$A^{(k)} X^{(k)} = B^{(k)}, \quad k = 0, 1, \dots, \text{batchCount} - 1$$
其中每个 $A^{(k)} \in \mathbb{C}^{m \times m}$ 为三对角复矩阵，由下对角线 `dl`、主对角线 `d` 与上对角线 `du` 描述。交错存储布局（Row-Major Interleaved，形状 `[m, batchCount]`，偏移 $\text{offset}(r, b) = r \cdot \text{batchCount} + b$）将同一方程行在所有 batch 上的元素连续排列，天然契合 SIMT warp 合并访存，避免了格式重排与转置开销。

---

## 2. 需求分析

### 2.1 接口定义与 ABI 契约
在公共头文件 `include/cann_ops_sparse.h` 中定义标准布局复数类型 `aclsparseComplex64` 并做编译期静态断言校验（`sizeof == 8`、`offsetof(real) == 0`、`offsetof(imag) == 4`、`alignof == alignof(float)`）：

```cpp
typedef struct aclsparseComplex64 {
    float real;
    float imag;
} aclsparseComplex64;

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

关键 ABI 与行为约束：
1. **严格保留非 `const` 指针签名与系数不变性**：`aclsparseCgtsvInterleavedBatch` 的 `dl/d/du` 签名保持非 `const` 以严格对齐 cuSPARSE ABI，但核函数仅以只读方式访问，调用前后 `dl/d/du` 按字节完全不变；解 $X$ 原地覆写 `x`。
2. **数据布局**：行主序交错 `[m, batchCount]`，$\text{offset}(\text{row}, \text{batch}) = \text{row} \times \text{batchCount} + \text{batch}$；每个系统满足 $dl[0, b] = 0$、$du[m-1, b] = 0$，物理数组长度均为 $m \times \text{batchCount}$ 个 `aclsparseComplex64`（每元素 8 字节）。
3. **完整实现三种算法，严禁静默回退**：
   - `algo = 0`：Thomas 无主元三对角求解（采用 Smith 复数除法避免中间平方溢出/下溢）；
   - `algo = 1`：带部分选主元 LU 分解求解（采用溢出安全的缩放模长比较）；
   - `algo = 2`：基于复数 Givens 旋转的 QR 正交分解求解（采用精确 2 的幂次缩放 `hypot`/开方保护）；
   - 非法 `algo`（`algo < 0 || algo > 2`）明确返回 `ACL_SPARSE_STATUS_INVALID_VALUE`。
4. **工作区与对齐约束**：
   - 工作区地址必须满足 **128 字节对齐**；查询返回的 `bufferSizeInBytes` 向上对齐至 128 字节；
   - **三层内存体系（片上 UB 主路径 + 有界 GM 回退）**：
     - 当 `m = 1` 或片上 UB SRAM（192 KiB/核）可承载全部中间因子平面（`algo=0` 时 $m \le 12288$，`algo=1/2` 时 $m \le 8192$）时，`bufferSizeInBytes = 0`，`solve` 允许 `workspace == nullptr`（若传入非空指针仍须满足 128B 对齐）；
     - 当超长矩阵超出单核 UB 容量时自动进入有界 GM 回退路径（上限 $64\text{ MiB} < 112\text{ MiB}$ 950PR 参考 L2），此时 `workspace` 不可为 `nullptr` 且必须满足 128B 对齐与可表示地址跨度。
5. **异步流与健壮性校验**：绑定 `handle` 关联的 `aclrtStream` 保持异步执行；校验 `handle`、尺寸范围（`m >= 1`、`batchCount >= 1`）、整数乘积与地址跨度溢出、空指针、可变缓冲区别名重叠（`x` 与 `dl/d/du` 重叠、`workspace` 与 `dl/d/du/x` 重叠）及下发错误检查。

### 2.2 参数说明表

| 参数 | 方向 | 位置 | 类型 | 约束 |
| --- | --- | --- | --- | --- |
| `handle` | IN | Host | `aclsparseHandle_t` | 非空有效句柄，含有效 `stream` |
| `algo` | IN | Host | `int` | `0`（Thomas）、`1`（部分选主元 LU）、`2`（QR） |
| `m` | IN | Host | `int` | `m >= 1` |
| `dl`/`d`/`du` | IN | Device | `aclsparseComplex64*` | `[m, batchCount]` 交错布局；调用后逐字节不变 |
| `x` | IN/OUT | Device | `aclsparseComplex64*` | `[m, batchCount]` 交错布局；输入为 $B$，原地覆写为 $X$ |
| `batchCount` | IN | Host | `int` | `batchCount >= 1` |
| `bufferSizeInBytes` | OUT | Host | `size_t*` | 非空有效指针（`bufferSizeExt`） |
| `workspace` | IN | Device | `void*` | 128B 对齐，容量 $\ge$ 查询字节数 |

---

## 3. 详细设计

### 3.1 数学公式与三种算法设计

#### 3.1.1 复数基础运算与数值保护
为避免编译器快数学重排破坏 Smith 缩放与 Givens 归一化，Kernel 翻译单元显式启用 `-ffp-contract=off -fno-fast-math`，所有乘加均通过显式 `fmaf` 与非融合乘减精确表达（特别规避 `bisheng/ccec` 9.2.2 dav-3510 后端在第三操作数取负时的 `fmaf(x, y, -z)` 代码生成缺陷）：
- **全无分支 Smith 复数除法** $z = a / b$（$a = a_r + i a_i, b = b_r + i b_i$）：
  - 以谓词选择替代 `|b_r| >= |b_i|` 控制流分支，彻底消除 SIMT Warp 内分支发散：
    - 令 $\text{ge} = (|b_r| \ge |b_i|)$，$\text{big} = \text{ge} ? b_r : b_i$，$\text{small} = \text{ge} ? b_i : b_r$；
    - 若 $\text{big} = 0$ 则保留 IEEE-754 除零语义（Inf/NaN）；否则 $r = \text{small} / \text{big} \in [-1, 1]$，$\text{denom} = \text{fmaf}(\text{small}, r, \text{big})$；
    - 对任意分子 $n = (n_r, n_i)$，令 $p = \text{ge} ? n_r : n_i, q = \text{ge} ? n_i : n_r, s = \text{ge} ? +1 : -1$，则
      $$\text{num}_r = p + q \cdot r, \quad \text{num}_i = s \cdot (q - p \cdot r)$$
      常规量级 $|\text{denom}| \in [10^{-30}, 10^{30}]$ 共享单次倒数 `inv = 1.0f / denom` 乘法，极端量级退回直接除法 `/ denom`；
  - 提供单分子 `CDivSmith`、双分子 `CDivSmith2`（Thomas 共享分母）与三分子 `CDivSmith3`（LU 共享主元分母），彻底避免 $|b| > 1.8\times 10^{19}$ 上溢与 $|b| < 10^{-19}$ 下溢。
- **全无分支溢出安全复数模长比较** $|a| \ge |b|$（用于 `algo=1` 选主元）：
  - 令 $s = \max(|a_r|, |a_i|, |b_r|, |b_i|)$；常规量级 $s \in [10^{-30}, 10^{30}]$ 用 `invS = 1.0f / s` 统一缩放后比较 $(a_r \cdot \text{invS})^2 + (a_i \cdot \text{invS})^2 \ge (b_r \cdot \text{invS})^2 + (b_i \cdot \text{invS})^2$，极端量级直接 `/ s`，零或非有限值比较 `sa >= sb`，全程零溢出、零开方、零 Warp 发散。
- **精确 2 的幂次缩放复数 Givens 旋转**（用于 `algo=2` QR）：
  - 给定主元 $a$ 与待消元项 $b$，取 $s = \max(|a_r|, |a_i|, |b_r|, |b_i|)$；若 $s = 0$，取恒等旋转 $g_1 = 1, g_2 = 0, r = 0$；
  - 否则提取 $s$ 的 FP32 指数并钳位至 $[1, 253]$，构造精确 2 的幂次缩放因子 `scaleUp` 与 `scaleDown`（尾数零舍入误差），将 $(a, b)$ 缩放到 $[1, 2)$ 量级：
    $$\|(\tilde{a}, \tilde{b})\|_2 = \sqrt{\tilde{a}_r^2 + \tilde{a}_i^2 + \tilde{b}_r^2 + \tilde{b}_i^2} \in [1, 4)$$
    $$r = \text{scaleDown} \cdot \|(\tilde{a}, \tilde{b})\|_2 \in \mathbb{R}_{\ge 0}, \quad g_1 = \frac{\overline{\tilde{a}}}{\|(\tilde{a}, \tilde{b})\|_2}, \quad g_2 = \frac{\overline{\tilde{b}}}{\|(\tilde{a}, \tilde{b})\|_2}$$
  - 酉矩阵 $G = \begin{pmatrix} g_1 & g_2 \\ -\overline{g_2} & \overline{g_1} \end{pmatrix}$ 满足 $G^H G = I$ 且 $G \begin{pmatrix} a \\ b \end{pmatrix} = \begin{pmatrix} r \\ 0 \end{pmatrix}$。
  - **归一化双平面无除法回代优势**：前向旋转阶段同步将 $(R_{i,i+1}, R_{i,i+2}, y_i)$ 按纯实数主对角元 $r$ 归一化（常规量级乘 `invR = scaleUp * invNorm`，极端量级除 `r`），消除对角线存储平面（从 3 平面降至 2 平面），且回代全程零除法。

#### 3.1.2 `algo = 0`：Thomas 无主元求解
- $m = 1$：$x[0] = b[0] / d[0]$（无分支 Smith 复数除法），零工作区。
- $m \ge 2$（寄存器驻留递推 + 片上 UB / 单平面 GM 因子 `c'`）：
  - **前向消元**：行 $0$ 及行 $i = 1, \dots, m - 2$ 调用 `CDivSmith2` 复用同一次 Smith 分母因子，同时求得归一化超对角 $c'_i = du[i] / d'_i$ 与归一化右端项 $y'_i = (b[i] - dl[i] y'_{i-1}) / d'_i$；行 $m - 1$ 直接在寄存器解出 $x_{m-1}$。
  - **后向回代**（$i = m - 2, \dots, 0$）：$x_i = y'_i - c'_i \cdot x_{i+1}$，**全程零除法、零读取 `d`/`du`**。

#### 3.1.3 `algo = 1`：全无分支部分选主元 LU 分解求解
- $m = 1$：无分支 Smith 复数除法，零工作区。
- $m \ge 2$（归一化双因子平面 `u1Norm`/`u2Norm`，回代零除法）：
  - **全无分支前向选主元消元**：寄存器维护当前主元行 $(p_d, p_u, p_{\text{rhs}})$。对 $i = 0, \dots, m - 2$，令 $\text{noSwap} = \text{CMagnitudeGE}(p_d, dl_{i+1})$，通过无分支 `CSelect` 统一选出主元行 $(\text{piv}, u_1, u_2, \text{rhs}_P)$ 与待消元行 $(\text{elim}, e_1, \text{rhs}_E)$：
    - 一次调用 `CDivSmith3(u1, u2, rhsP, piv)` 即可求得归一化行 $(u_{1,\text{norm}}, u_{2,\text{norm}}, y_{\text{norm}})$ 并存入片上 UB（或 GM 回退双平面），无需额外存储对角元平面；
    - 利用代数恒等式 $\text{elim} \cdot (u / \text{piv}) = (\text{elim}/\text{piv}) \cdot u$ 统一更新下一主元行：
      $$p_d \leftarrow e_1 - \text{elim} \cdot u_{1,\text{norm}}, \quad p_u \leftarrow \text{noSwap} ? du_{i+1} : (-\text{elim} \cdot u_{2,\text{norm}}), \quad p_{\text{rhs}} \leftarrow \text{rhs}_E - \text{elim} \cdot y_{\text{norm}}$$
    - **关键收益**：彻底消除换/不换行带来的 SIMT Warp 分支发散，且规避乘子与主元归一化重复除法，同时对非奇异零主对角矩阵（如 $d_0=0, dl_1 \ne 0$）正确换行求解。
  - **无除法后向回代**：行 $m-1$ 求 $x_{m-1} = p_{\text{rhs}} / p_d$；行 $m-2 \dots 0$ 按 $x_i = y_{\text{norm}}[i] - u_{1,\text{norm}}[i] x_{i+1} - u_{2,\text{norm}}[i] x_{i+2}$ 回代，**全程零复数除法**。

#### 3.1.4 `algo = 2`：复数 Givens QR 正交分解求解
- $m = 1$：无分支 Smith 复数除法，零工作区。
- $m \ge 2$（归一化双因子平面 `r1Norm`/`r2Norm`，回代零除法）：
  - **前向 Givens 旋转**：对 $i = 0, \dots, m - 2$ 计算酉旋转 $(r, \text{invR}, g_1, g_2) = \text{CGivensUnitary}(r_d, dl_{i+1})$，固化并按实数 $r$ 归一化上三角行 $R_{1,\text{norm}}[i], R_{2,\text{norm}}[i], y_{\text{norm}}[i]$，并更新下一活动行 $(r_d, r_{u1}, r_{\text{rhs}})$。
  - **无除法后向回代**：行 $m-1$ 用 `CDivSmith(rRhs, rD)` 求 $x_{m-1}$；行 $m-2 \dots 0$ 直接按 $x_i = y_{\text{norm}}[i] - R_{1,\text{norm}}[i] x_{i+1} - R_{2,\text{norm}}[i] x_{i+2}$ 无除法回代。

---

### 3.2 Host 侧设计（校验、L2 有界工作区与分核策略）

#### 3.2.1 统一参数校验顺序
1. `handle == nullptr` $\rightarrow$ `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`；
2. `bufferSizeInBytes == nullptr`（仅 `bufferSizeExt`）$\rightarrow$ `ACL_SPARSE_STATUS_INVALID_VALUE`；
3. `algo < 0 || algo > 2` $\rightarrow$ `ACL_SPARSE_STATUS_INVALID_VALUE`；
4. `m < 1 || batchCount < 1` $\rightarrow$ `ACL_SPARSE_STATUS_INVALID_VALUE`；
5. `aclsparseGetStream(handle, &stream)` 校验有效句柄与流；
6. 整数乘积溢出检查：`m * batchCount * sizeof(aclsparseComplex64)` 与地址跨度 `<= PTRDIFF_MAX`；
7. 指针空值、地址跨度与别名重叠检查（`solve` 中检查 `dl/d/du/x` 非空、`x` 不与 `dl/d/du` 地址区间重叠、`workspace` 128B 对齐且当 `wsBytes > 0` 时非空且不与 `dl/d/du/x` 重叠）；
8. 核函数下发采用 `aclrtGetLastError` 清除旧粘滞错误 + 核函数下发 + `aclrtPeekAtLastError` 立即捕获入队错误，保持严格异步语义。

#### 3.2.2 三层内存架构：片上 UB 主路径（零 HBM 工作区）与 ≤64 MiB 有界 GM 回退
Ascend 950PR（`dav-3510`）每个 AIV 核配备 `253,952 B`（248 KiB）片上 UB SRAM；扣除 32 KiB SIMT DCache 与系统保留余量后，每核可用 `192 KiB`（`kUbComplexElems = 24,576` 个 `complex64`）。本设计构建了三级自适应执行路径（单核最高 128 线程，56 AIV 核最高 7,168 并发槽位）：

1. **Mode 2 — 全 UB 4 路展开无依赖并行预加载主路径（`bufferSizeInBytes = 0`）**：
   - 触发条件：单槽位需 `4*m + wPlanes*(m-1)` 个 `complex64`（`algo=0` 时 `wPlanes=1`，`algo=1/2` 时 `wPlanes=2`，`ubX` 原位承载右端项与解），且单波次可在 56 个 AIV 核的 192 KiB UB 内完整装下全部输入与因子平面（覆盖 `case 40`、`P-001`、`m=4096, bc<=32` 等全部中小批量与高吞吐单波次场景）；
   - **关键收益**：先以 4 路展开的无数据依赖循环把 `dl/d/du/x` 并行预加载进 1 周期片上 UB SRAM，让硬件 MSHR 充分隐藏 HBM/L2 冷缺失延迟，再全程在片上 UB 完成前向消元与后向回代，最后连续写回 `x`。实测使 `case 40` 从 `51.56 us` 降至 `26.63 us`（2x 加速），`P-001` 从 `1200 us` 降至 `690.25 us`（1.74x 加速），`case 39` 达到 `1.52x` GPU 性能。
2. **Mode 1 — 片上 UB 工作区主路径（`bufferSizeInBytes = 0`）**：
   - 触发条件：`m = 1` 或单槽位中间因子+右端项平面（`algo=0` 需 `2*(m-1)` 个 `complex64`，即 $m \le 12288$；`algo=1/2` 需 `3*(m-1)` 个 `complex64`，即 $m \le 8192$）装入单核 192 KiB UB SRAM，且 `batchCount` 超出 Mode 2 单波次容量（如 `P-002` `m=4093, bc=64`、`P-003` `m=127, bc=4096`、`MEM-001` `m=4096, bc=4096`）；
   - **缓存行/满 Warp 对齐打包**：优先按 32 线程满 Warp / 8 元素（64B 缓存行）打包单核，消除跨核伪共享，且 HBM 额外工作区严格为 **`0 B`**。
3. **Mode 0 — L2 友好有界 GM 回退路径（超长系统 $m > 12288$ / $m > 8192$）**：
   - 设定工作区预算上限 $B_{\text{ws}} = 64\text{ MiB} = 67{,}108{,}864\text{ B} < \min(112\text{ MiB}, 128\text{ MiB L2})$；
   - 每槽位单行字节数 $b_{\text{row}}(\text{algo})$：`algo=0` 为 `8 B`（1 平面 `wsC`），`algo=1/2` 为 `16 B`（归一化 2 平面 `wsU1/U2` 或 `wsR1/R2`）；
   - $\text{budgetSlots} = \max(1, \lfloor B_{\text{ws}} / ((m-1)\cdot b_{\text{row}}(\text{algo})) \rfloor)$，各平面向上 128B 对齐，grid-stride 复用槽位，保证任意超长规模（含 `m=16384` 与 `m=65536`）工作区严格 $\le 64\text{ MiB} < 112\text{ MiB}$。

在全部 203 例性能用例与 `MEM-001`（$m=4096, \text{batchCount}=4096$，物理 I/O $= 512\text{ MiB} > 500\text{ MiB}$）下，三种算法均命中片上 UB 路径，工作区为 **`0 B`**、求解额外 HBM 增量为 **`0 B`**，同时满足 500 MiB 总峰值路线与 L2 工作区路线（`0 B <= min(112 MiB, 128 MiB)`）双重验收门槛。

---

### 3.3 Kernel 侧设计（Ascend 950PR `dav-3510` SIMT）

1. **9 个独立 `__global__` 入口（3 种算法 × `{ub_preload, ub, gm}`）**：
   - `cgtsv_interleaved_batch_{thomas,lu,qr}_ub_preload_kernel`（Mode 2 全 UB 4 路并行预加载）
   - `cgtsv_interleaved_batch_{thomas,lu,qr}_ub_kernel`（Mode 1 片上 UB 工作区）
   - `cgtsv_interleaved_batch_{thomas,lu,qr}_gm_kernel`（Mode 0 有界 GM 回退）
   独立编译实测每个 VF 指令段 `.text` 体积仅 `2.8 KB ~ 4.4 KB`（远低于 16 KB L1 I-Cache 阈值，零 I-Cache 缺失）并杜绝任何算法混用。
2. **64 位打包访存与 8B 对齐 `__simt_vf__` 传参规范**：
   - 使用 `uint64_t` `PackC`/`UnpackC` 保证每次 `complex64` 的 `__gm__` / `__ubuf__` 读写均发射单条 64-bit 访存指令（避免拆分为两次 32-bit 访存）；
   - 严格遵循 `dav-3510` `mssanitizer` 规范：不向 `__simt_vf__` 传结构体，全部标量参数打包为 `uint64_t`（`mAndBatch`、`slotMeta`），参数总数 $\le 8$，零只读入参段越界写。
3. **Ascend 950PR 实测验收结论摘要**：
   - **GTest UT/ST**：7/7 全部通过（覆盖 3 算法代表用例、零对角换行防回退、$10^{\pm 25}$ 极端缩放、参数/对齐/别名/溢出校验、`512 MiB` 工作区上界、非默认流异步与确定性、`m=16384` 超长 GM 回退）；
   - **官方 ATK 26.11.11 精度**：Fixed-200 **`200/200 PASS`**（ordinary 160 / special 32 / invalid 8），Random-800 **`800/800 PASS`**（ordinary 640 / special 128 / invalid 32）；
   - **全量 203 例性能（`warmup=10, repeat=50`）**：**`203/203 PASS`**（100% 达标，0 条 `trace_error`），最低 `GPU/NPU = 0.3665x`（远高于 `0.30x` 门槛），中位数 `0.7007x`，几何平均 `0.6817x`，最高 `1.5597x`（27 例超越 GPU；`P-001` `0.6368x`、`P-002` `0.5138x`、`P-003` `0.6875x`）；
   - **内存与安全检查**：实测 `ACL_DEV_ATTR_L2_CACHE_SIZE = 134,217,728 B (128.00 MiB)`，`MEM-001` 工作区 `0 B`、求解额外 HBM 增量 `0 B`；`msprof op` 实测确认片上 UB 读写带宽（`case 40` `13.54 / 12.00 GB/s`）；`mssanitizer`（`memcheck --leak-check=yes --padding=64` 与 `racecheck`）覆盖全部 9 个 kernel 均报告 `No error detected`。

---

## 4. 支持硬件与约束

| 支持芯片型号 | 架构 | 支持情况 |
| --- | --- | --- |
| Ascend 950PR | `dav-3510` (`arch35`) | 支持（正式功能、精度、性能、内存验收平台） |
| Ascend 950DT | `dav-3510` (`arch35`) | 支持 |
| Atlas A2 / A3 | `dav-2201` (`arch22`) | 不支持（返回 `ACL_SPARSE_STATUS_ARCH_MISMATCH`） |

---

## 5. 可维可测与验收方案

### 5.1 精度验证
- 使用官方 ATK 26.11.11 执行 `accuracy_fixed_200.json`（固定 200 例）与 `accuracy.yaml` 现场生成的随机 800 例（均内嵌 `ACC-001/002/003` 代表场景、signed_zero / nan_rhs / inf_rhs / singular 特殊值及非法 `algo` 用例）；
- 唯一精度参考为独立 CPU `complex128` 求解与残差复核；实部与虚部分别按混合容差标准（通过率 $\ge 0.99$ 且最大有限绝对误差 $\le \max(10^{-2}, 32 \cdot \text{ULP}(g_{\text{low}}))$）验收；逐例验证 `dl/d/du` 逐字节不变及 `x` 原位覆写。

### 5.2 性能验证
- 读取冻结的 203 条 `official_performance.json`（含 `P-001/P-002/P-003`），预热 $\ge 10$ 次、正式采样 $\ge 30$ 次（默认 50 次）取中位数；
- 以同 `algo` 设备 Kernel 中位耗时作为主指标（逐例要求 $\text{GPU Kernel} / \text{NPU Kernel} \ge 0.3$），Event 耗时作为参考指标，同步保留原始 Chrome trace 与 `msprof` 交叉核验数据。

### 5.3 内存与工程健壮性验证
- 实测记录设备 `ACL_DEV_ATTR_L2_CACHE_SIZE` 原始字节数（本机 950PR 实测 `134,217,728 B = 128 MiB`，与参考值 `112 MiB` 取较小值 `112 MiB` 作为上限）；
- 运行 `--memory-only`（`MEM-001`：$m=4096, \text{batchCount}=4096$，物理 I/O $512\text{ MiB} > 500\text{ MiB}$）验证 HBM 峰值与工作区上界；
- 在 `ops-sparse` 仓内补充完整 GTest UT/ST（覆盖三算法精度、零对角换行、系数保护、128B 对齐、别名重叠、尺寸溢出、异步流与重复调用），并执行 `mssanitizer --tool=memcheck` 与 `--tool=racecheck` 零报错验证。
