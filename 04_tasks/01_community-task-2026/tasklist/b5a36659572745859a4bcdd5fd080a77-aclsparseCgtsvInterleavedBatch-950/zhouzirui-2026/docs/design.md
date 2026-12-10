# 需求背景

## 需求来源

2026 年 12 月社区任务《aclsparseCgtsvInterleavedBatch 算子开发（950）》。目标是在 ops-sparse 上增加 complex64 三对角交错批求解的公共 C API、Ascend C 实现和可复核的单测、系统测试及验收记录。GPU 对照为 CUDA Toolkit 12.6.3 的 `cusparseCgtsvInterleavedBatch`。 [昇腾任务页](https://www.hiascend.com/activities/task-center/details/b5a36659572745859a4bcdd5fd080a77) · [cuSPARSE 接口](https://docs.nvidia.com/cuda/archive/12.6.3/cusparse/index.html#cusparse-t-gtsvinterleavedbatch)

## 背景介绍

在核对的 ops-sparse 主仓快照 `cf568b67061cc9d323d3438be697500448d76159` 中，FP32 交错入口已有 `arch35` 的 SIMT host 和 kernel，支持 Thomas。complex64 的两个公共入口及其三种数值路径需增加。代码沿用该算子的 `sparse/gtsv_interleaved_batch/arch35/`、`test/gtsv_interleaved_batch/` 和公共头接入方式。 [公共头](https://gitcode.com/cann/ops-sparse/blob/cf568b67061cc9d323d3438be697500448d76159/include/cann_ops_sparse.h) · [现有 kernel](https://gitcode.com/cann/ops-sparse/blob/cf568b67061cc9d323d3438be697500448d76159/sparse/gtsv_interleaved_batch/arch35/gtsv_interleaved_batch_kernel.cpp)

# 需求分析

## 需求描述

求解 `batchCount` 个独立、等阶的复数三对角系统 `A_b*x_b=r_b`。对于系统 `b` 的第 `i` 行，`A_b[i,i-1]=dl(i,b)`、`A_b[i,i]=d(i,b)`、`A_b[i,i+1]=du(i,b)`，越界项取零。调用前 `x` 存 RHS，调用后同址存解，三条系数在字节级保持。

## 需求拆解

| 来源 | 设计约束 | 对应验证 |
|---|---|---|
| 任务书 §2.1、§2.3–2.4 | complex64 双 FP32、物理按行交错、原地 RHS、128 字节 workspace、绑定流执行 | 公共 ABI 编译、双 FP32 最小 kernel、布局和保护区、查询与 solve 一致性、流依赖测试 |
| 任务书 §2.1 | `algo=0` Thomas 无主元，1 部分选主元 LU，2 QR；非法枚举返回错误 | 对角占优三算法、强制换主元、QR 旋转、首零主元诊断、非法枚举无下发 |
| 任务书 §3.1–3.2 | 昇腾950 正式精度，独立 complex128 Golden、固定 200／现场随机 800 | ATK 原始报告、逐例比较、逐批残差及特殊值分类 |
| 任务书 §3.3–3.5 | 203 例逐例 Kernel 倍率、真实 HBM 峰值、兼容抽查 | 成对 profiler 样本、物理分配事件、L2 查询、兼容功能测试 |

# 详细设计

## 接口与公共 ABI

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

在 `cann_ops_sparse.h` 统一定义 `typedef struct aclsparseComplex64 { float real; float imag; } aclsparseComplex64;` 并声明这两个 C 链接符号。旧 `aclsparseComplex_t` 的 `x/y` 字段和聚合初始化保持兼容。C11 `_Static_assert`、C++ `static_assert` 验证 `sizeof=8`、`offsetof(real)=0`、`offsetof(imag)=4`、`alignof=alignof(float)`，另检查标准布局和平凡可复制、与旧类型的字节布局一致。两种结构有各自的对象类型，使用各自的访问器。旧类型测试桥如需转换，在标量测试构造处按字段赋值。正常设备调用将原生 complex64 张量地址通过 C 边界传给 kernel，GM 访问器按元素位置从原缓冲读取两个 FP32 槽位，保留输入对象表示；写回仅作用于 `x`。Torch 适配通过 dtype/元素宽度与字节布局测试确认该路径，入口不转置、不复制整批系数。

测试通过真实公共头从 C 和 C++ 调用，并用动态符号表核对 solve/query 名称和 C 链接。既有 FP32 交错消费者及使用旧复数类型的测试继续编译和运行。新类型在公共头只有一处定义，两个接口和测试引用同一声明。

## 交错布局与边界

`B=batchCount`，每条数组有 `N=m*B` 个 complex64，索引为 `p(i,b)=i*batchCount+b`，字节偏移为 `8*p(i,b)`。以 `m=3,B=2` 为例，每条对角或 RHS 各自采用下表顺序。

| 行 | 系统 0 | 系统 1 | 端点约束 |
|---|---:|---:|---|
| 0 | 0 | 1 | 本行 `dl=0` |
| 1 | 2 | 3 | 三条对角均有效 |
| 2 | 4 | 5 | 本行 `du=0` |

单系统相邻行跨 `B` 个元素。小阶按相同规则截断，`m=1` 时 `dl/du` 都是零，`x_0=r_0/d_0`，三种合法算法共享此退化路径。需要保护区的测试在每个独立缓冲区的有效区间两侧设置哨兵。

## Host、适配层与 Kernel 职责

| 层 | 校验和行为 | 输出与同步 |
|---|---|---|
| 公共 C query | 校验句柄、`algo`、正 int32 的 `m/B` 与 host 输出指针；用同一 `ComputeLayout` 检查元素数、字节数、对齐和段倍数。设备数据指针只作为签名参数，查询可传空。 | 成功写 workspace 字节数；无 kernel，无 Device 读回。 |
| 公共 C solve | 复用布局校验。检查句柄和流、数据地址非空和自然对齐、workspace 对齐及地址加法溢出。按契约长度构造半开区间并拒绝不允许的重叠。设备归属、张量布局和可用容量由适配层依据元数据核对。 | 在 handle 绑定流下发，参数失败时无 kernel。 |
| Torch／测试适配 | 用 shape、stride、dtype、device、实际分配容量核对 `[m,B]` 交错和至少查询容量；设备内存工具补查低层裸指针专项。对故意错误端点使用只读端点探针，在调用方流取得校验结果，失败终止本次请求。 | 端点是设备数据。常规入口按合法输入契约使用结构零及列范围裁剪；Host 无全量扫描。探针需要等待对应流上的结果，属于显式参数专项；性能使用两端相同已校验冻结输入。任何属于实际 solve 的设备步骤都归入 solve kernel 样本。 |
| Ascend C kernel | 使用已校验地址，按批次装入系数，按所选分支计算，写 workspace 和 `x`。遇到单系统数值失效只处理当前系统。 | 单线程拥有每批全部可写元素。同流按序执行。跨流复用可写区须使用事件依赖，否则为不同流分配独立 RHS 与 workspace。 |

空句柄返回 `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`。非法枚举、维度、参数地址、对齐或计算溢出返回 `ACL_SPARSE_STATUS_INVALID_VALUE`。调用 `aclsparseGetStream` 取流，若取流失败返回 `ACL_SPARSE_STATUS_INTERNAL_ERROR`。清除线程级残留错误后下发 kernel，并以 `aclrtPeekAtLastError` 检查本次下发，失败返回 `ACL_SPARSE_STATUS_EXECUTION_FAILED`。成功返回表示请求已下发，执行期错误由调用方同步相应流观测。

`ComputeLayout` 先验证 `m,B` 为正，再检查 `m*B`、`8*N`、工作列段长对齐及 `k*S` 是否超出 `size_t`。用 `len<=UINTPTR_MAX-base` 校验地址区间末端。Kernel 确认行列有效后使用 64 位索引计算偏移。最大可执行规模还取决于设备分配和当前可用内存。

## 数值原语与异常

**Smith 除法。** 对分子 `a+i*b`、非零分母 `c+i*d`，先比 `abs(c),abs(d)`。前者大或相等时 `t=d/c, q=c+d*t`，结果实虚分别为 `(a+b*t)/q`、`(b-a*t)/q`。否则 `t=c/d, q=d+c*t`，分别为 `(a*t+b)/q`、`(b*t-a)/q`。零分母在计算前识别。

各分量为零或绝对值在 `[2^-30,2^30]` 时，使用共轭乘积和模平方倒数。非零乘积的绝对值至少为 `2^-60`，分母平方和至多为 `2^61`，倒数也在 FP32 正规范围。其余输入使用 Baudin–Smith 缩放。分子最大分量达到 FP32 最大有限值的一半时减半。分母最大分量达到 `2^124` 时乘 `2^-4`，使 Smith 分母绝对值低于 `2^125`，其倒数仍为正规数。分子或分母的最大分量不超过 `2^-101` 时乘 `2^49`。最终以分母与分子的缩放因子之比恢复商。零主元在调用除法前处理。 [SLADIV 参考实现](https://github.com/Reference-LAPACK/lapack/blob/v3.12.1/SRC/sladiv.f)

**复数 Givens。** 旋转矩阵为 `G=[c,s;-conj(s),c]`，其中 `c` 为非负实数、`s` 为复数。作用于 `[f,g]` 得到 `[r,0]`。`g=0` 时取 `c=1,s=0,r=f`，包括两者为零。`f=0,g!=0` 时取 `c=0,s=conj(phase(g)),r=abs(g)`。其余情况分别除以各自的最大分量绝对值 `F,G`，取得归一化模 `nf,ng` 和相位。令 `M=max(F,G)`、`a=nf*(F/M)`、`b=ng*(G/M)`、`h=sqrt(a*a+b*b)`。取 `c=a/h`、`s=phase(f)*conj(phase(g))*(b/h)`、`r=(phase(f)*h)*M`。平方和在缩放后计算，较小一侧的相位在应用公共尺度前得到。两行更新使用成对旧值，计算 `c*y+s*z` 和 `-conj(s)*y+c*z`，同时作用于 RHS。 [CLARTG 旋转契约](https://www.netlib.org/lapack/explore-html/dd/d4c/clartg_8f90_source.html)

**每系统数值失效。** 精确零主元触发该系统的双分量 quiet NaN 写回。其余系统由各自线程独立求解。设备专项覆盖 Thomas 首主元为零而 LU、QR 可解的同矩阵。预定义 NaN/Inf 用例逐点核对类别，未定义传播单列诊断，同批有效系统继续严格比较。普通有限用例的精度和异常照常判定。

## Thomas（algo=0）

固定一个批次，以下 `y[i]` 是原址 `x[i,b]`，`D[i]` 是工作区修正后的主对角。初始 `D[0]=d[0]`，`y[0]=r[0]`。从第 1 行开始用 `l=dl[i]/D[i-1]` 消去上一列，得到 `D[i]=d[i]-l*du[i-1]`、`y[i]=r[i]-l*y[i-1]`。上对角仍为原 `du`。

```text
D[0] = d[0]
for i = 1 .. m-1:
    l = div(dl[i], D[i-1])
    D[i] = d[i] - l*du[i-1]
    y[i] = y[i] - l*y[i-1]
y[m-1] = div(y[m-1], D[m-1])
for i = m-2 .. 0 descending:
    y[i] = div(y[i] - du[i]*y[i+1], D[i])
```

前扫至第 `i` 行后，前 `i+1` 行已与原系统通过合法行变换等价，且第 `i` 行旧 RHS 只被读取一次。倒序中 `y[i+1]` 已是解。此路径每行常数算术、全批 `O(m*B)`，对零主元无换行能力。

## 部分选主元 LU（algo=1）

U 具有主对角 `D`、第一上带 `U` 和第二上带 `V`。第 `k` 列开始前，前 `k` 行已固定，列 `k` 中仅行 `k,k+1` 可能有主元。比较活动主元与原 `dl[k+1]` 的复数模，模相同保留当前行。设寄存器中的活动值为 `a,u,yk`，下一行从输入加载 `l=dl[k+1], d1=d[k+1], u1=du[k+1], y1=y[k+1]`。

| 路径 | 第 k 行新 U | 第 k+1 行的递推状态 | RHS 新值 |
|---|---|---|---|
| `abs(a)>=abs(l)` | `D[k]=a,U[k]=u,V[k]=0` | `f=l/a, D[k+1]=d1-f*u, U[k+1]=u1` | `yk, y1-f*yk` |
| `abs(a)<abs(l)` | `D[k]=l,U[k]=d1,V[k]=u1` | `f=a/l, D[k+1]=u-f*d1,U[k+1]=-f*u1` | `y1, yk-f*y1` |

```text
a,u,yk = d[0],du[0],y[0]
firstSwap = m
for k = 0 .. m-2:
    l,d1,u1,y1 = dl[k+1],d[k+1],du[k+1],y[k+1]
    if mag(a) >= mag(l):
        f = div(l,a)
        D[k],y[k] = a,yk
        if firstSwap < m: U[k],V[k] = u,0
        a,u,yk = d1-f*u,u1,y1-f*yk
    else:
        firstSwap = min(firstSwap,k)
        f = div(a,l)
        D[k], U[k], V[k] = l, d1, u1
        y[k] = y1
        a,u,yk = u-f*d1,-f*u1,yk-f*y1
y[m-1] = div(yk,a)
for k = m-2 .. 0 descending:
    t = y[k]
    t -= (U[k] if k >= firstSwap else du[k])*y[k+1]
    if k >= firstSwap and k+2 < m: t -= V[k]*y[k+2]
    y[k] = div(t,D[k])
```

换行把旧下一行的 `u1` 提到列 `k+2`，因此须保留 `V`。下一步受影响的行仍只有主对角和第一上对角，后续原下对角保持有效。最后一次前扫的 `u1=du[m-1]=0`，回代守卫阻止读取越界列。交换与消元作用于相同两条 RHS，倒序求解 U。

## 带状 Givens QR（algo=2）

前扫只保留活动行的主元、上对角和 RHS，其余下一行系数直接从输入加载。工作区保存已固定行的 `D,U,V` 三段。下对角在对应列消元时读一次。

```text
a,u,yk = d[0],du[0],y[0]
for k = 0 .. m-2:
    l,d1,u1,y1 = dl[k+1],d[k+1],du[k+1],y[k+1]
    if l == 0:
        D[k],U[k],V[k],y[k] = a,u,0,yk
        a,u,yk = d1,u1,y1
    else:
        c,s,r = givens(a,l)
        U[k], nextPivot = rotate(c,s,u,d1)
        y[k], nextRhs = rotate(c,s,yk,y1)
        D[k],V[k] = r,s*u1
        a,u,yk = nextPivot,c*u1,nextRhs
D[m-1],y[m-1] = a,yk
for k = m-1 .. 0 descending:
    t = y[k]
    if k+1 < m: t -= U[k]*y[k+1]
    if k+2 < m: t -= V[k]*y[k+2]
    y[k] = div(t,D[k])
```

第 `k` 列开始前，更早各列的下三角已消去，旋转保持这些零。列 `k+2` 的两个旧值为 `0,u1`，旋转后固定行出现 `s*u1`，下一活动行保留 `c*u1`。最终 R 的三条段足以逆序回代；末行只读主对角。

## 昇腾950 分核、访存与流

使用 arch35 SIMT。Thomas 和 QR 的逻辑线程宽度 `L` 初始为 64，LU 根据每核批量从 4、8、16、32、64 中选择宽度。设可用 AIV 核数为 `AIV`，工作列数为下一节的 `T`。当 `T=B` 时，启动 `G=min(AIV,ceil(B/L))` 个块；当 `T<B` 时，令 `L=min(L,T)`、`G=min(AIV,floor(T/L))`。线程号 `w=uint64(blockIdx.x)*L+threadIdx.x`，依次处理 `b=w+n*G*L<B`。有效线程使用各自工作列 `w`，完成回代后才复用。输入地址以 `B` 为行跨度，工作区地址以 `T` 为行跨度。

线程持有活动行和下一行的带状系数、RHS 与临时标量。定型行写入调用方 GM 工作区，kernel 无动态设备分配或共享 UB 申请。一个系统的前扫和回代在同一线程中顺序执行。私有数值原语和布局定义分别位于算子目录的 `cgtsv_interleaved_simt.h` 与 `cgtsv_interleaved_workspace.h`。

## Workspace 公式和生命周期

令段数 `k={1,3,3}[algo]`、`T=min(B,max(1,floor(32 MiB/(8*m*k))))`，每段长度 `S=align_up(8*m*T,128)`。段号 `s` 中第 `i` 行工作列 `w` 的字节偏移为 `s*S+8*(i*T+w)`。对 `m=1` 查询返回 0，允许 `nullptr`，直接复数除法不访问工作区。对 `m>1` 工作区至少 `k*S` 字节，地址按 128 字节对齐。计算上界按实际取整，单列超过目标容量时仍保留一列。

| 算法 | 段号与内容 | 初始写入与最后读取 |
|---|---|---|
| Thomas `S` | 0 为逐行修正主对角 `D` | 写 `D[0]` 后逐行写 `D[i]`。前扫仅读已写的上一行，回代最后读各行 `D`，全无初始化扫描。 |
| LU `3*S` | 0 为 `D`，1 为 `U`，2 为 `V` | 前扫写主对角至倒数第二行，最后主元直接供首次回代。首次换行开始才写上两段。较早行回代直接读原 `du`，较晚行读本次已写入的带槽。 |
| QR `3*S` | 0 为 `D`，1 为 `U`，2 为 `V` | 每次消元写已定型行的三段，末行只写主对角。列范围判断保证回代只读本轮定型的有效带槽。 |

段末 padding 保留。每批次完成前扫和回代才把工作列交给同线程的下一批次。写入顺序和回代守卫排除旧工作列的未初始化读。调用方保留工作区到流完成，同流可有序复用。

## 支持硬件与约束

面向昇腾950的 `arch35` 构建。设备验收和兼容抽查采用任务书 §3.1 指定款型，按各次运行记录实际 SOC、CANN、驱动、固件与编译器。支持单 RHS、相同阶数、显式交错、正 int32 的 `m/B` 与 complex64。其它布局、分组阶数及多 RHS 由具备元数据的适配层拦截。

# 可维可测分析

## 独立 Golden 与判定

对实际进入设备的 complex64 系数和原始 RHS 做深拷贝及 complex128 提升。已知解构造的 RHS 先收窄至 complex64，再用相同收窄输入重算参考解。CPU Golden 使用任务验收工程的独立 complex128 带状 Givens QR，NumPy 跨批向量化，为三种设备算法提供同一参考解。宽度参数为 1，使用四个逻辑带、变换 RHS 和解，体量约 `96*m*B` 字节，临时数组、输入副本和残差另计，时间和空间阶数为 `O(m*B)`。小阶选主元专项另用 CPU complex128 稠密 QR 核对。

每批以原始系数和 RHS 算 `r=||A*x-rhs0||∞` 与 `r/(||A||∞*||x||∞+||rhs0||∞)`；零分母且零残差记 0，其余异常归类。残差提供诊断。实部和虚部独立作以下裁决，任一分量失败即整例失败。

1. 全部被评价元素为分母，使用 `abs(actual-g)<=2^-13+2^-13*abs(g)`，至少 0.99。普通集 NaN 失败；无穷分类和符号不匹配失败。同号无穷计通过；actual 为无穷而参考有限时，先用 RNE 将参考收窄至 FP32 再判断其无穷符号。
2. 在两边均有限的位置取最大绝对误差。锚点取该位置 Golden 按 RNE 得到的 FP32。若该收窄值为无穷，用同号 FP32 最大有限值。以向 `+Inf` 的相邻 FP32 求 ULP，端点相邻值为无穷时改用相邻有限值。逐分量要求最大误差 `<=max(1e-2,32*ULP)`。无有效有限对时记录该项不适用，分类规则仍执行。
3. 特殊用例依照预定义逐点核对 NaN/Inf 位置、Inf 符号和所有有限位置容差。未定义的系统单列诊断，同批有效系统继续比较。系数位模式、RHS 地址、写保护和批次隔离为独立结构检查。 [混合容差标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)

## ATK 构造与覆盖

固定原件 200 条的三个 ACC 标记实际只覆盖 `ACC-001/0`、`ACC-002/1`、`ACC-003/2`。保留原件和其 ATK 26.11.11／生成种子 1223 的清单。正式用例在归档外的验收工作副本扩展官方 `december_acceptance` 因子插件，在保持每套总量与单套件内特殊值的前提下，预留索引 0–7 作为下表覆盖；新增组合替换普通槽位，保留特殊槽和分布计数。

| ACC | `m×B` | 两套中需要的算法 | 充分性 |
|---|---|---|---|
| 001 | 257×32 | 0、1、2 | 不同系统的复系数，逐行增加主对角模超过邻对角模之和，已知解和直接交错。 |
| 002 | 2048×64 | 1、2 | 各批乘有限二进制幅值并取不同相位，保持严格对角占优，覆盖长行和各批幅相差异。 |
| 003 | 63×17 | 0、1、2 | 非幂次普通精度；另保留已知可解但促使交换主元、病态诊断和非法枚举。 |

前 3 个槽位保留上述原始组合，后 5 个依次为 001/1、001/2、002/2、003/0、003/1。普通原始复数采样保持均匀和正态各 50%，实虚均匀 `[-5,5]`，正态均值范围 `[-5,5]`、标准差 `[0.1,2]`；结构零和条件控制为可复现的采样后映射。记录每例 seed、分布、case id、输入指纹、算法和分类。最终审计固定 200 条、现场独立随机 800 条，逐套检查八个 ACC/算法组合与特殊值，另覆盖 `m=1,2,3` 和单批。交付件只使用 `atk case` 原始生成的 JSON，附生成配置和审计结果；历史固定原件单独留存。若验收要求原件哈希也必须作为正式套件不变，原样另跑复核并在评审确认 ACC 覆盖口径前将固定集门槛记为未满足。

验收开始时从发布仓选最新已发布 wheel，用 `python -m pip show atk` 保存版本、来源和 wheel SHA256；若与原件 26.11.11 不同，在同一最新版本环境重新生成待验的固定和随机套件，再由该版本执行，保留历史原件的生成版本。补齐插件后的工作副本命令如下。 [ATK 发布仓](https://gitcode.com/AscendTest/ATK)

```bash
python -m pip show atk
bash atk/generate_cases.sh --suite fixed --seed 1223 --output evidence/fixed/accuracy_fixed_200.json
bash atk/generate_cases.sh --suite random --output evidence/random/accuracy_random_800.json
bash atk/run_accuracy_atk.sh --suite fixed --case-file evidence/fixed/accuracy_fixed_200.json --pair cpu_npu --device 0 --output evidence/fixed/run
bash atk/run_accuracy_atk.sh --suite random --case-file evidence/random/accuracy_random_800.json --pair cpu_npu --device 0 --output evidence/random/run
```

## 性能取证

两端加载同一 `official_performance.json` 共 203 例及其 SHA256，生成后核对同一物理交错输入和 RHS 初值指纹、同算法和绑定流。CUDA Toolkit 12.6.3 上解析实际 cuSPARSE 版本及对应 solve/query 符号。每例预热至少 10 次，正式至少 30 次。每次用 `backend/case_id/sample/stream` 标记 host solve 调用，通过 CUDA profiler 关联 ID 或 NPU profiler launch/task 对应到该调用的完整 kernel 列表。先求该调用全部 solve kernel 耗时之和，再对有效调用取中位数。缺任一 solve kernel 或不足 30 次为证据不足。逐例判定 `GPU median / NPU median >=0.3`，Event 同流记录供参考。输入构造、传输、query/分配和 RHS 重置在计时区间外，求解所需的初始化及所调用设备 kernel 在 solve 区间内。保留逐次样本和原始 trace。代表场景包括第 200 例 `1024×128/1`、201 例 `4093×64/2`、202 例 `127×4096/0`。

## HBM 取证与资源上界

物理 I/O 为 `32*N` 字节，包含原位 RHS 一份。203 例逐例查询的最大工作区请求如下。实际 HBM 包括分配器对齐及库和运行时用量。

| 算法 | 用例数 | 最大 workspace |
|---|---:|---:|
| 0 | 68 | 4,161,536 B |
| 1 | 68 | 3,145,728 B |
| 2 | 67 | 6,291,456 B |

203 例最大物理 I/O 为 16,646,144 B。另以 `4096×4096` 的 512 MiB I/O 分别验证三种算法，请求工作区为 33,554,432、33,521,664 和 33,521,664 字节，双方封装额外保留一份对应的 RHS 备份并计入实际占用。

以输入就绪为基线，到末次求解完成计窗口总峰值，额外峰值为两者之差。NPU 按驱动 HBM 的 APP、RUNTIME、TSDRV 同时点数据与 HAL 生命周期核对，含 Torch 分配池和直接设备分配。GPU 按 WDDM 的逐进程设备本地显存事件计算峰值，并保留 CUDA 分配追踪。输入和原地输出的同一缓冲只计一次。所有规模逐例检查 `extra_NPU<=max(16 MiB,1.5*extra_GPU)`。超 500 MiB 采用实际总峰值路线，要求 `peak_NPU<=1.5*peak_GPU`。L2 容量单独按 `ACL_DEV_ATTR_L2_CACHE_SIZE` 留档。

## 验证清单与兼容性

| 检查项 | 用例、证据和当前状态 |
|---|---|
| 布局、算法及参数 | 950 仓内用例和 C 接口专项覆盖三种算法、零工作区、指针和对齐、维度、重叠与原地写回。小阶专项验证 LU 换行、QR 零首主元和 Thomas 零主元状态。 |
| 公共 ABI 与流 | 真实公共头 C11 布局、两个公共符号、旧 FP32 入口和重复调用通过验证。调用方同步边界按绑定流执行。 |
| 昇腾 950 自验证 | 仓内测试 33 项通过，ATK 固定 200、随机 800 全部通过，203 例配对性能达到门槛。按上述驱动 HBM 和 GPU 进程显存范围复算，206 个窗口达到内存门槛。近奇异 QR 诊断有普通混合容差偏差，独立保留原输出和残差。 |
