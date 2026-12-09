# aclsparseCgtsvInterleavedBatch（950）算子开发方案

| 项目 | 内容 |
| --- | --- |
| 承接人 | CyndiZ（账户映射：cy） |
| 文档版本 | R1，2026-12-09（Asia/Shanghai），设计稿 |
| 本轮交付 | 开发方案、完整设计 CheckList 对照、独立设计分支 commit / push |
| 实现目标仓 | `cann/ops-sparse`；账户 fork：`CyndiZ/ops-sparse` |
| 目标硬件 | Ascend 950PR、950DT（DAV-3510）；正式功能/精度/性能/内存验收在 950PR |
| 设计基线 | 官方 competitions master：`e044b1bce790e4cf7b3037f82a487058fe732a71` |
| 代码参考基线 | 官方 ops-sparse master：`cf568b67061cc9d323d3438be697500448d76159`，2026-12-09 只读核对 |
| 状态边界 | 本文描述拟实现方案。尚未开发、编译或运行本任务 NPU/GPU 验证；公式计算不是实测结果 |

本文按任务书和设计模板组织。附件中的开发、测试、申请算力、PR 和 `/compile` 等要求作为后续任务约束记录，不视作本轮用户额外授权。本轮用户明确要求生成方案并 commit、push；设计 PR、CLA、构建和评审分别记录，不以推送代替。

<a id="s1"></a>
## 一、需求背景

### 1.1 需求来源

来源为用户提供的《aclsparseCgtsvInterleavedBatch 算子开发（950）任务书》及同目录 `test_cases/`。目标是为 ops-sparse 增加 complex64 交错批量三对角求解公共 C 接口，适用于隐式网格更新、一维边值问题及科学机器学习物理求解。

输入每列表示一个独立系统，求解 `A_b X_b = B_b`。令 `B=batchCount`，物理地址为 `offset(i,b)=i*B+b`。输入 RHS 位于参数 `x`，输出解必须覆盖同一地址；三条系数 `dl/d/du` 保持不变。

有效资料和 SHA256 见附录 A。验收数值以本任务书为准，不套用其他任务的性能倍率或历史通过结果。

### 1.2 背景介绍

#### 1.2.1 实现优化来源及文件路径

本任务是 ACLSparse 公共 C 接口扩展，并非已有 TBE 算子的 Ascend C 迁移。已核查代码参考基线的公共头、`sparse/` 和现有 InterleavedBatch 目录：未发现本任务 `aclsparseCgtsvInterleavedBatch` 实现、TBE Python 文件、OPP 算子信息库条目或 ACLNN 两阶段入口。因此不编造 TBE 源码路径、信息库文件名、dtype 或流程图。Checklist 第 5–8、11–13、17、19、23 行中的 TBE/ACLNN 对齐要求，按此工程模式说明适用性，并提供实际参考实现分析。

| 参考文件（相对 ops-sparse 根目录） | 已核实内容及使用边界 |
| --- | --- |
| `include/cann_ops_sparse.h` | 公共 C ABI、状态码、handle；已有 `aclsparseComplex{x,y}` / `aclsparseComplex_t`，尚无任务指定的 `aclsparseComplex64{real,imag}` |
| `sparse/gtsv_interleaved_batch/arch35/gtsv_interleaved_batch_host.cpp` | FLOAT32 S 接口参数校验、128B 工作区、绑定 stream、AIV 数获取；只实现 algo=0，algo=1/2 返回不支持 |
| `sparse/gtsv_interleaved_batch/arch35/gtsv_interleaved_batch_kernel.cpp` | 线程独立处理 batch、行维 Thomas 递推、RHS 原位写回、grid-stride |
| `sparse/gtsv_interleaved_batch/arch35/gtsv_interleaved_batch_kernel.h`、`gtsv_interleaved_batch_tiling_data.h` | Host/Kernel 启动签名和 tiling 结构参考 |
| `sparse/common/aclsparse_handle_internal.h`、`aclsparse_auxiliary.cpp`、`aclsparse_host_utils.h` | 句柄、stream、设备能力和公共辅助函数；既有句柄分配也须纳入内存测量 |
| `test/gtsv_interleaved_batch/arch35/gtsv_interleaved_batch_test.cpp`、`gtsv_interleaved_batch_npu_wrapper.h` | 原生接口测试组织方式；S 版本通过记录不代表本任务通过 |
| `CMakeLists.txt`、`sparse/CMakeLists.txt`、`test/CMakeLists.txt` | 动态库构建、架构目录和测试接入；需核查新公共符号实际导出 |

以上源码可在[官方参考提交](https://gitcode.com/cann/ops-sparse/tree/cf568b67061cc9d323d3438be697500448d76159)查阅。CUDA 对标以 [cuSPARSE 12.6.3 InterleavedBatch](https://docs.nvidia.com/cuda/archive/12.6.3/cusparse/legacy-api/preconditioners-reference.html#cusparse-t-gtsvinterleavedbatch) 的接口和算法枚举为依据；本任务的系数保护、小阶范围及具体容差仍由任务书约束。

#### 1.2.2 现状分析

##### 1.2.2.1 参考实现支持的数据类型和数据格式

现有 S 接口为 FLOAT32、行主序交错 `[m,B]`、`m>=1`、`B>=1`，实现 Thomas。目标 C 接口为 complex64，每元素两个 FP32，三种算法齐备。两者均不涉及广播、稀疏 CSR 描述符或格式推断。TBE dtype/format 信息库对齐不适用，目标类型和布局直接与任务书公共 ABI 对齐。

##### 1.2.2.2 参考实现逻辑

S 版本执行接口校验 handle、algo、尺寸、指针和 workspace，对 algo=1/2 明确拒绝；获取 handle stream 后按设备 AIV 能力启动 AIV 入口，入口经 `asc_vf_call` 调用 SIMT VF。每线程按 grid-stride 遍历系统，m=1 做标量除法，m>1 前向生成消元主对角线 `D'` 与变换 RHS，`D'` 写 workspace，RHS 写 x；随后逆序回代到 x。它没有本任务的复数算术、LU/QR 和完整验收适配，不能只改类型便认为完成。

##### 1.2.2.3 参考实现流程图（非 TBE）

```mermaid
flowchart TD
  A[现有 S 执行接口] --> V{参数有效且 algo 为 0}
  V -- 否 --> E[返回参数错误或不支持]
  V -- 是 --> S[获取 handle stream 和 AIV 数]
  S --> K[AIV 入口调用 SIMT VF]
  K --> B[线程按 grid-stride 选择系统]
  B --> M{m 等于 1}
  M -- 是 --> X[标量除法写回 x]
  M -- 否 --> F[Thomas 前向 D 写 workspace 和 RHS 写 x]
  F --> R[逆序回代写原 x]
  X --> N{本线程还有系统}
  R --> N
  N -- 是 --> B
  N -- 否 --> D[设备计算结束]
```

<a id="s2"></a>
## 二、需求分析

### 2.1 外部组件依赖

| 组件 | 用途与版本策略 |
| --- | --- |
| CANN、Ascend C 编译器、ACL runtime | 950PR/DT 构建与异步执行；任务未锁定 CANN 版本，实施时锁定兼容版本和安装包哈希 |
| asc-devkit | 950 SIMT API、调用层级、数学函数及内存约束参考；本次本地资料 SHA `e4c72b11ad06dda7b14916e8b5c0b2a13c2be57a`，需与部署工具链复核 |
| 官方 ATK | 验收启动时从发布仓安装最新已发布 wheel；生成和运行使用同一版本，记录 wheel、tag、`pip show atk` |
| Python 3.10、NumPy、PyTorch、torch_npu | 附件验收工程、CPU complex128 Golden 和同一 Torch 封装；锁定实际兼容版本 |
| CUDA Toolkit 12.6.3 对应 cuSPARSE | GPU 同 algo 的 Kernel/Event/内存基线；记录实际加载库、驱动和设备 |
| profiler、设备内存工具/native 分配追踪 | 单次调用 Kernel 归集、框架外分配、保护区及峰值证据；记录工具版本 |

运行库不依赖 ATK、Torch 或 GPU 库。测试依赖独立于算子部署依赖。设备和版本当前均未为本任务实测确认。

### 2.2 内部适配模块

新增 C 接口及 complex64 类型；复用公共 handle、GetStream、日志、错误码、平台查询和架构构建入口。新增算子私有复数数学、tiling、三算法 Kernel、Torch adapter、测试及接口文档。优先在 `sparse/gtsv_interleaved_batch/arch35/` 中新增 `cgtsv_interleaved_batch_*` 文件，公共头仍为 `include/cann_ops_sparse.h`；保留 S 接口的签名和分派。测试归入 `test/gtsv_interleaved_batch/` 的 C 专项，避免更改既有 S 用例口径。

### 2.3 需求模块设计

#### 2.3.1 Ascend C 算子原型与 ABI

公共头采用 C 可包含的结构体，C++ 编译增加标准布局、大小与成员偏移断言。不能以成员为 x/y 的旧类型别名冒充 real/imag；旧类型和已有接口保持 ABI 兼容。

```cpp
typedef struct aclsparseComplex64 {
    float real;
    float imag;
} aclsparseComplex64;
// sizeof(aclsparseComplex64) == 8
// offsetof(real) == 0; offsetof(imag) == 4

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

执行接口的 dl/d/du 必须保留可写指针签名；Kernel 内只读访问，验收逐元素及位模式核对不变。x 的输入输出指针必须相同。布局是两个 FP32 交错实虚分量，不假定某个向量 API 原生支持 complex64，运算显式拆成 FP32。

| 参数/行为 | 契约 |
| --- | --- |
| m / batchCount | `m>=1`，`B>0`；不限定幂次，m=1/2/3 都支持 |
| dl/d/du/x | 各有 `m*B` 个 complex64，连续 `[m,B]`，不接受广播或 StridedBatch |
| 边界系数 | 对每个 b，`dl[b]=0`，`du[(m-1)*B+b]=0` |
| algo | 0 Thomas 无主元；1 部分选主元 LU；2 QR；其他值拒绝 |
| workspace | 查询/执行共用相同计划函数和同一设备能力；非零需求时地址非空、128B 对齐、容量至少查询值 |
| alias | x、workspace 与系数有效区间不得交叠；初版要求四输入缓冲区彼此不交叠，验证已知区间并记录拒绝证据 |
| stream | 使用 handle 绑定流；查询不启动计算，solve 不同步，调用方负责生命周期和最终同步 |

#### 2.3.2 约束与能力差异

无对应 TBE 可比功能集合；本任务要求不缩减。Thomas 不承诺任意病态或零主元矩阵稳定，不能在失败时暗换 LU/QR。LU/QR 也不承诺奇异系统有唯一解。非有限值和奇异输入单列语义/诊断；不得将未经定义的输出计为普通精度通过。

裸指针接口没有 dtype、shape、容量和 workspace 字节数参数。Host 能检查声明尺寸、乘法/加法溢出、空指针、对齐、可计算区间重叠及可获取的设备属性；实际容量、shape/dtype/stride/device 和不足空间，由 Torch 适配层、已验证的分配元数据或设备内存工具检查。不新增破坏 ABI 的参数，也不声称仅凭裸指针能够完整识别容量不足。

<a id="s3"></a>
## 三、需求详细设计

### 3.1 使能方式

采用 ops-sparse 公共 C 接口，非 ACLNN executor / GetWorkspaceSize 模式。调用顺序：创建 handle → 绑定调用方 stream → `bufferSizeExt` → 分配对齐 workspace → solve → 调用方在需要输出时同步 → 释放资源。支持 C/C++ 和 Torch extension，动态库使用 `extern "C"` 导出两个新符号，以 C 编译头文件冒烟和 `nm/readelf` 核验。

Torch adapter 接入附件 `DECEMBER_NPU_ADAPTER`：`execute(name,spec,data,device_id)` 调用真实 NPU 并在测试需要读回时同步；`prepare(...)` 返回 `harness.Operation`，统一输入、workspace、stream、solve phase、reset、环境和释放回调。同步发生在测试封装读取结果的位置，不加入异步 C solve 内。不得 CPU fallback 后报 NPU 通过。

### 3.2 需求总体设计

#### 3.2.1 Host 侧设计

##### 3.2.1.1 校验和分核策略

1. 按固定顺序检查 handle、输出查询地址、algo、m/B、输入指针、目标设备、尺寸和地址区间；所有字节数先做 checked multiplication，再对齐，地址加法也须防溢出。offset 使用 64 位，不在 `int` 中先乘再转换。
2. 查询和执行共同调用纯计划函数 `MakePlan(algo,m,B,deviceCaps)`，输出 workspace、S、C、T 和 key。查询不读取设备数值、不额外分配设备内存。执行重新计算相同计划，不缓存可被其他 stream 覆写的全局可变 tiling。
3. 取得实际 AIV 核数 P；P=0或平台能力查询失败时返回设备/内部错误，不生成计划。初版线程块 T=64（后续仅在验证后选择 32/64/128）；活跃系统槽数 S 按下节计算，启动 `C=ceil(S/T)`，保证 `1<=C<=P`。线程 `q=blockIdx.x*T+threadIdx.x`；q>=S 退出，否则遍历 `b=q,q+S,q+2S,...<B`。`P*T`、向上取整、`b+=S`及索引中间运算均使用64位或checked arithmetic，避免合法大B导致循环递增溢出。
4. 每线程完整解一个系统再复用自己的 slot；只在 batch 维分核，行维严格按算法顺序。尾块由 q/b 边界判断，非幂次 m 无需 padding 或越界载入。不同系统、slot、x 区间不重叠，无核间 barrier、atomic 或共享临时状态。
5. 从 handle 获取 stream 并按 `<<<>>>` 启动入口，沿既有 enqueue 错误检查返回状态。资源/设备适配错误与数值诊断分开记录；不为检测奇异性强行同步。异步设备错误由调用方同步观察。

##### 3.2.1.2 数据分块、工作区与 LocalMemory

定义 `A128(z)=128*ceil(z/128)`，`K(0)=1`、`K(1)=K(2)=3`。每个活跃系统保存 m 行消元历史；初版工作区目标预算 Q=8 MiB=8,388,608 B。预算是设计选择，不是任务书阈值。

```text
S_budget = max(1, floor((Q - 128*K) / (8*m*K)))
S = min(B, P*T, S_budget)
C = ceil(S/T)
planeBytes = A128(8*m*S)
W(algo,m,B) = K * planeBytes
plane_j = workspace + j*planeBytes
history_offset(row,slot) = row*S + slot
input_offset(row,batch) = row*B + batch
```

每平面对齐浪费小于128B，预减 `128*K` 留足上取整余量。S_budget 的分母和总 W 均做 checked arithmetic。对于一条历史就超过 Q 的极长系统，取 S=1 并返回实际 W；Q 不是人为的 m 上限。若申请失败按资源不足报告。当前附件已知规模满足预算，未来更大验收规模必须重新代入，不把8MiB宣称为任意 int 范围 m 的统一上界。初版 m=1 仍按公式查询正大小，执行可不读写历史，统一 workspace 合同；后续若优化为0需同步文档与边界用例。

| algo | GM 工作区内容 | 不需存储的内容 |
| --- | --- | --- |
| 0 | D' 一条 complex64 平面 | 原 du 可直接读取；变换 RHS 在 x；无需另存系数副本 |
| 1 | D、U1、U2 三条 complex64 平面 | 行交换立即用于 RHS，不存完整 L 或 pivot 历史 |
| 2 | R 的 D、U1、U2 三条 complex64 平面 | 旋转立即用于 RHS，不显式构造 Q 或保存全部旋转 |

当前203性能清单按更保守的 S=B 公式上界为：algo0 4,161,536 B（case202），algo1 3,145,728 B（case200），algo2 6,291,456 B（case119）。槽复用实际查询不会超过该上界。内存专项 `m=B=4096` 的 I/O 为536,870,912 B=512MiB；预算给出 algo0 S_budget=255、W<=8,355,840 B，algo1/2 S_budget=85、W<=8,355,840 B，实际还受 P*T 限制。以上均为公式计算，非设备查询或峰值证据。

LocalMemory 采用常数寄存器状态，禁止 `complex tmp[m]` 之类线程栈数组。初版显式静态/动态 UB 均为0；950 文档给出 UB=256KiB、预留8KiB，`DataCache=min(128KiB,256KiB-U_static-U_dynamic-8KiB)`，且不得小于32KiB，因此此布局 Data Cache 为128KiB，而不是256KiB。寄存器、调用栈和编译器 spill 的实际用量必须读取编译报告并纳入分配追踪，不能仅由源码推断没有临时内存。

工作区在 GM，不宣称驻留 UB/L2。相邻活跃线程读取同一 row 的相邻系统，适应交错布局；同一线程对自身 x/历史的前后依赖按 SIMT 内存语义执行。初版不使用共享 UB 和 VF 间传递；以后新增 SIMD 搬运或混合 VF 时，须补齐流水同步、cache 一致性和新预算证明。

##### 3.2.1.3 tilingKey 规划策略

本接口没有 ACLNN 自动生成 tilingKey，使用内部显式 dispatch key，不能对外改变 algo。拟定 `key=algo*16+shapeClass`：shapeClass=0 为 m=1，1 为 m=2，2 为 m>=3。合法 key 为0/1/2、16/17/18、32/33/34；非法 algo 或 key 在 launch 前拒绝。m=1 仅数学退化求解除法，仍记录用户 algo；m=2 的 LU/QR 继续执行各自选主元/旋转路径。

tiling 传值字段拟包含：m、B、algo、key、S、T、C（32位）、planeBytes/W（64位）。若后续新增线程宽度变体，增加明确版本及分派条件，更新查询与执行共用逻辑，不以性能结果偷偷换算法。

#### 3.2.2 Kernel 侧设计

##### 3.2.2.1 Kernel 实现与数值策略

**公共复数算术。** 加减乘显式使用两个 FP32；复除 `(a+ib)/(c+id)` 使用 Smith 分支：若 `|c|>=|d|`，令 `r=d/c`、`den=c+d*r`，结果为 `((a+b*r)/den,(b-a*r)/den)`；否则 `r=c/d`、`den=d+c*r`，结果为 `((a*r+b)/den,(b*r-a)/den)`。零分母先分类。Smith 降低直接平方溢出风险，但不保证全部极值安全；极大/极小数采用二进制幂缩放并验证，禁止以简单 `c*c+d*d` 替代。第一版保持精确除法/开方、禁用 fast-math，不任意开启 FTZ；编译参数与 subnormal 行为单列。

**algo=0 Thomas。** 初值 `D'_0=d_0,y_0=b_0`。对 i=1..m-1：`t=dl_i/D'_(i-1)`，`D'_i=d_i-t*du_(i-1)`，`y_i=b_i-t*y_(i-1)`；历史 D' 写 slot 平面，y 写 x。末行 `x_(m-1)=y_(m-1)/D'_(m-1)`，逆序 `x_i=(y_i-du_i*x_(i+1))/D'_i`。不选主元、不改 algo；零主元/病态条件按专项约定诊断。

**algo=1 部分选主元 LU。** 当前活动行寄存器 `(p,u,rhs)`，下一原始行 `(a=dl[i+1],q=d[i+1],v=du[i+1],nextRhs)`。比较缩放后的复数模 `|p|` 与 `|a|`，平局保留当前主元。相邻行交换产生第二超对角线 U2，不能省略。算法结构参考 [LAPACK CGTSV](https://netlib.org/lapack/explore-html/d3/dc4/cgtsv_8f_source.html)，本实现自行按交错布局和系数只读约束设计，不照搬其覆写系数合同。

| 分支 | 保存本行 `(D,U1,U2,y)` | 下一活动行 `(p,u,rhs)` |
| --- | --- | --- |
| `abs(p)>=abs(a)`，p非零；`t=a/p` | `(p,u,0,rhs)` | `(q-t*u,v,nextRhs-t*rhs)` |
| `abs(p)<abs(a)`，a非零；`t=p/a` | `(a,q,v,nextRhs)` | `(u-t*q,-t*v,rhs-t*nextRhs)` |

两个候选主元都为零进入奇异专项，不假造有效解。数值语义未定义时仅该系统不作有效解承诺，其他系统继续求解；诊断由测试层在异步完成后记录，不要求device同步返回数值错误。每次更新使用旧寄存器值，先完成两个 RHS 的读取再写，避免交换覆盖。最后一行保存 D/y，U1/U2=0。

**algo=2 QR。** 对同样相邻活动行做复 Givens 旋转 `G=[[c,s],[-conj(s),c]]`，c为实数，满足 `c²+|s|²=1`。常规有限非零情形 `rho=hypot(|p|,|a|)`、`alpha=p/|p|`、`c=|p|/rho`、`s=alpha*conj(a)/rho`、`r=alpha*rho`；a=0时取c=1、s=0，p=0且a非零时取c=0、s=conj(a)/|a|、r=|a|。两者全零单独诊断。极值先缩放，参考 [LAPACK CLARTG 的安全缩放思路](https://netlib.org/lapack/explore-html/dd/d4c/clartg_8f90_source.html)。

保存 `(D,U1,U2,y)=(r,c*u+s*q,s*v,c*rhs+s*nextRhs)`；下一活动行变为 `(-conj(s)*u+c*q,c*v,-conj(s)*rhs+c*nextRhs)`。最后一行单独保存。不构造稠密矩阵或显式Q，保持 O(mB) 时间与 O(mS) 工作区。

**LU/QR 回代。** `x_i=(y_i-U1_i*x_(i+1)-U2_i*x_(i+2))/D_i`，矩阵外项不访问；m=2没有有效U2项，m=1直接复除。每 slot 所属线程回代结束后才处理下个 `b+=S`，无需全局屏障。

**最小 Kernel 门禁。** 在同一950PR独立验证 complex64 两分量读写、Smith两分支及缩放、Thomas条件/递推、复乘共轭、QR hypot/开方和零分支；每项保存 CPU Golden、编译参数、日志与输出。`hypotf` 文档提示全 subnormal 输入有 NaN 风险，必须缩放到安全范围后调用或使用已验证的缩放 sqrt 组合。未过门禁不能进入完整验收。

##### 3.2.2.2 Ascend C 实现流程图

```mermaid
flowchart TD
  A[查询或执行公共 C 接口] --> V{元数据校验通过}
  V -- 否 --> E[返回明确错误且不启动 Kernel]
  V -- 是 --> P[共用 MakePlan 计算 key S C W]
  P --> Q{查询接口}
  Q -- 是 --> W[写回真实 workspace 公式字节数]
  Q -- 否 --> L[检查 workspace 与绑定 stream 并异步 launch]
  L --> F[AIV 入口调用 SIMT VF]
  F --> B[线程 q 选择 b 和独占 slot]
  B --> M{m 等于 1}
  M -- 是 --> D[复数标量求解]
  M -- 否 --> K{algo}
  K -- 0 --> T[Thomas 前向 保存 D 和 RHS]
  K -- 1 --> U[LU 选主元 保存 D U1 U2 和 RHS]
  K -- 2 --> R[复 Givens QR 保存 R 和旋转 RHS]
  T --> X[对应回代 原 x 地址写解]
  U --> X
  R --> X
  X --> N{b 加 S 后仍有效}
  D --> N
  N -- 是 --> B
  N -- 否 --> Z[线程完成 调用方按需同步]
```

##### 3.2.2.3 与参考流程的差异及原因

TBE流程差异不适用，因为无对应 TBE 基线。与已核实 S 版本相比：新增双FP32复数算术；algo=1/2由拒绝改为真实LU/QR；保存U2避免填充项丢失；将整批历史变为可复用slot控制内存；共用计划函数防止查询/执行不一致；补足容量验证分层、系数保护和特殊值分类。保持原交错布局与原位RHS语义，不将 StridedBatch、PCR/CR 或CPU替代路径作为所声明 algo。

### 3.3 支持硬件和 API 证据

950PR、950DT 均需可构建和正常运行；正式四类验收只使用950PR。硬件调度查询实际P，编译目标 `dav-3510`。采用 AIV入口→`asc_vf_call`→`__simt_vf__` 的混合翻译单元；当前官方 ops-sparse `CMakeLists.txt` 明确该模式不加 `--enable-simt`，纯SIMT独立翻译单元才启用该选项。构建时核对实际命令，避免把纯SIMT选项强加到含 `kernel_operator.h` 的混合入口。

| API/约束 | 本次查阅路径（相对 asc-devkit） | 实施门禁 |
| --- | --- | --- |
| 线程/网格/UB模型 | `docs/zh/api/SIMT-API/SIMD_SIMT_hybrid_programming_intro/programming_model.md` | 核数、thread宽度、缓存、寄存器和栈预算 |
| VF调用/launch bounds | 同目录 `extended_syntax/kernel_function_config.md`；`include/simt_api/common_functions.h` | Host仅通过Kernel启动；VF调用层级合法 |
| FP32 sqrtf/hypotf | `docs/zh/api/SIMT-API/math_functions/float_math_functions/sqrtf.md`、`hypotf.md` | PR/DT支持、fast-math及subnormal限制 |
| 数学声明/实现/测试 | `include/simt_api/math_functions.h`、`impl/simt_api/math_functions_impl.h`、`tests/api/simt_api/common_simt/math_functions_debug.cpp` | 实际工具链版本对应重载及边界行为 |

旧9.1.0-beta.1本地约束索引用于初筛；涉及950名称/能力差异时以部署版本当前文档、声明、实现、样例四者核对，不从产品支持列表推导每条API都支持complex64。初版不使用Cube或GM→L0等路径，不依赖910B的Membase设计。

### 3.4 算子约束限制

仅complex64、单RHS/每系统、连续交错布局、algo0/1/2，暂不增加complex128、广播、任意stride、转置求解或多RHS接口。m/B合法且资源可满足时支持非幂次规模；checked arithmetic失败拒绝访问。系数边界零与有限稳定输入由验收适配层构造并检查，C接口不为扫描数据加入隐式同步。共享workspace并发调用、并发覆写同一x、stream切换后错误复用缓冲均属于调用方违反资源生命周期约束，应在接口说明与专项中覆盖。

<a id="s4"></a>
## 四、特性交叉分析

| 交叉特性 | 风险与设计处理 | 证据 |
| --- | --- | --- |
| 算法与数值稳定性 | Thomas零主元不能暗换算法；LU测试真实交换；QR测试共轭和缩放 | algo/路径记录、独立Golden、残差、奇异分类 |
| 原位输出与系数保护 | x前向/回代会改写；alias可能破坏系数 | 原地址核对、dl/d/du逐元素及位模式、保护区 |
| slot复用与批次隔离 | 非满块/多轮复用造成串扰 | 每系统独立相位/幅值、尾块、m=1/2/3和B=1 |
| stream与并发 | 全局workspace/tiling复用有竞态 | 非默认流、双流独立workspace、多handle、事件依赖 |
| 内存与性能 | 限制S减少并行度，增大S提高临时内存 | 三algo逐例Kernel和真实峰值同时核验 |
| 编译与精度 | fast-math/FTZ/低精度除法可能改变特殊值 | 固定编译选项，subnormal/极值最小Kernel |
| 公共ABI与旧算子 | 新类型、导出/头文件覆盖、架构分派冲突 | C/C++头文件、符号检查、现有S代表回归 |
| ATK与适配器 | 工具输出不等于实际NPU执行 | 实际backend、loaded library SHA、JSON哈希、调用trace |

<a id="s5"></a>
## 五、可维可测分析

### 5.1 精度标准、性能标准和内存标准

#### 5.1.1 精度标准与比较器

使用独立CPU complex128三对角求解为唯一精度Golden，不能复用待测Kernel或设备输出。附件CPU带状QR可作起点，但须审计独立性，并用已知解和小矩阵独立求解交叉验证CPU参考；NPU不能调用其代码。记录 `AX-B` 绝对残差及归一化残差 `||AX-B||inf/(||A||inf*||X||inf+||B||inf)`，零分母单列；任务未给残差独立阈值，不能自行替换正式解误差判据。

实部、虚部分别判定，任一失败即整例失败：

- 每分量满足 `abs(actual-golden)<=2^-13+2^-13*abs(golden)` 的比例至少0.99，分母为全部元素。
- 最大有限绝对误差不超过 `max(1e-2,32*ULP(g_low))`；g_low为最大误差位置Golden，先RNE收窄到float32，ULP取向+Inf相邻float32间距；舍入为Inf时使用同号最大有限值，表示端点用相邻有限值间距。
- 同号Inf计通过。actual为Inf且CPU值有限时先按输出类型舍入CPU值再比较；最大绝对误差仅统计两边有限的位置。普通NaN不判通过，Inf分类和符号一致。
- 特殊值另统计NaN位置、Inf位置/符号，有限位置逐点满足混合容差；NaN编码和符号不比较。未定义的非有限/奇异/不稳定输出单列诊断，同批定义明确的系统仍比较。
- 每例还必须验证原x地址、dl/d/du不变、batch隔离、保护区与真实后端。不能只用99%元素误差掩盖越界或修改系数。

标准来源为任务书§3.2及其引用的[混合容差标准](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)。本次未通过网页工具取得该外链正文，因此具体判据严格以用户提供任务书原文为准。

#### 5.1.2 用例矩阵、完整性与附件缺口

正式固定200、现场独立随机800，每套一个JSON，普通、ACC、特殊值在套内共存。ATK原始采样均匀/正态各50%；实虚均匀范围[-5,5]，正态mean∈[-5,5]、std∈[0.1,2]，逐例记录。稳定矩阵、边界零、已知解均由已采样输入确定性映射，保存原seed、采样参数、构造规则版本和输入指纹。先修正生成配置再由 `atk case` 输出，不能手工修改固定JSON冒充ATK产物。

| 场景 | 每套固定/随机均须覆盖 | 检查内容 |
| --- | --- | --- |
| ACC-001 | m257、B32、algo0/1/2 | 独立复数系数、严格对角占优、已知解、保护与残差 |
| ACC-002 | m2048、B64、algo1/2 | 长系统、相位/幅值不同、条件数受控、批间隔离 |
| ACC-003 | m63、B17、algo0/1/2 | 非幂次、另设选主元和近奇异行为约定 |
| 小阶/批次边界 | m1/2/3、B1及变化、全部合法algo | U2边界、尾线程、slot复用 |
| 专项 | 非法algo、m/B、空指针、溢出、alias、容量/对齐、device、shape/dtype | C层与适配层职责分开；资源不足/适配错误/数值错误分别报告 |
| 调用行为 | 非默认stream、异步、重复调用、独立双流、多handle | RHS复位、stream绑定、生命周期、系数不变 |

附件静态审计结果及补齐要求（均非设备测试结论）：

| 编号 | 当前材料事实 | 开发阶段补齐方式 |
| --- | --- | --- |
| GAP-01 | `acceptance_common/banded.py`的REPRESENTATIVE仅给ACC三场景各1个algo，未覆盖3/2/3组合 | 在两套200/800总量内预留8个组合，并检查实际JSON；保留原始附件，生成新版本和变更记录 |
| GAP-02 | 尺寸池及固定200没有m=2 | 固定/随机计划加入m=2与全部algo，仍保持总量和分布比例 |
| GAP-03 | ordinary均对角占优，缺真实选主元、近奇异场景 | 单设适用性/行为用例；验收真实交换路径，不以普通稳定场景代替 |
| GAP-04 | 固定invalid仅非法algo | 补空间不足/对齐/别名/溢出/空指针/device/shape/dtype/异步专项，记录与正式套件的关联 |
| GAP-05 | memory计划只有m4096/B4096/algo0 | 增加相同规模algo1/2和各算法workspace上界、真实峰值证据 |
| GAP-06 | GPU CSV全部203行 `actual_native_inclusive_peak_proven=False`，进程峰值字段为空 | 不能作为完整内存通过证据；补native/运行时追踪或完整工作区路线 |
| GAP-07 | 固定集manifest的ATK是历史26.11.11 | 验收时核对最新发布版；旧集留档，生成与运行版本保持一致 |

原固定200静态统计：ordinary160、special32、invalid8；special含signed_zero/nan_rhs/inf_rhs/singular各8；algo0/1/2为67/67/66；均匀/正态各100。附件性能203的algo计数为68/68/67，JSON与CSV的case/index/spec匹配。上述覆盖缺口必须关闭后才宣称用例完整。

UT仅增加一个代表性正常C接口用例验证工程接入，完整边界和验收矩阵放ST/ATK专项；静态Host规则和复杂数值函数可通过独立测试驱动验证，不用一个UT冒烟代表200+800验收。

#### 5.1.3 性能标准与优化顺序

203条固定性能清单逐例验收：`ratio_i=median(GPU单次solve全部计算Kernel耗时之和)/median(NPU单次solve全部计算Kernel耗时之和)>=0.3`，单位µs。每例预热至少10次，正式至少30次。Kernel先按单次调用归集求和再取中位数，不能只取最快Kernel或将各Kernel中位数相加；缺失trace、错误algo和不匹配输入不可判通过。

GPU/NPU使用相同Torch封装、物理交错布局、algo、seed/spec及输入指纹，GPU调用对应 `cusparseCgtsvInterleavedBatch`。输入生成、传输、查询/分配、RHS复位全部放计时外；复位操作与solve的流顺序必须正确。Event绑定同一handle stream，仅参考，保存所有原始样本、trace、Kernel清单和异步条件。初始化Kernel若属于solve调用也必须计入，性能采集与内存插桩分开运行。

| 代表例 | m / B / algo | 附件GPU Kernel / Event（µs） | NPU Kernel上限（GPU/0.3，设计复算） |
| --- | --- | --- | --- |
| P-001 / 200 | 1024 / 128 / 1 | 439.5590 / 467.1040 | 1465.196667 |
| P-002 / 201 | 4093 / 64 / 2 | 2539.1475 / 2554.3040 | 8463.825000 |
| P-003 / 202 | 127 / 4096 / 0 | 89.2495 / 103.6320 | 297.498333 |

主要风险是小batch长递推的低并行度、Smith除法延迟、LU分支发散、QR开方与历史访问。先完成三个真实算法与全功能预筛，再单变量测试T宽度、S预算、寄存器复用、索引递增和数据访问；每轮保持algo及验收合同。不得以PCR替代Thomas或省略QR旋转获取虚假低耗时。优化停止条件为203逐例达标且精度/内存/回归同时通过；若设备资源或预算耗尽仍有失败，保留失败与下一步，不放宽阈值。

#### 5.1.4 内存标准及路线选择

所有规模记录输入准备完成时的HBM基线、运行总峰值、额外峰值，覆盖框架内外实际分配并按真实存储去重。`extra_NPU<=max(16MiB,1.5*extra_GPU)` 是每个规模都必须满足的条件。I/O物理量 `32*m*B` B，x原位只计一次；严格大于524,288,000 B还须满足附加路线。

主选总峰值路线：在相同Torch封装、同algo、相同统计范围下，验证 `peak_NPU<=1.5*peak_GPU`，结合native分配追踪、运行时/底层库记录和设备采样。8MiB槽预算用于控制额外开销，但handle默认内存、编译器spill、运行时及allocator保留空间都不能忽略，不保证仅靠公式即可通过。GPU库内临时内存也按实际值测量，不能复制其他algo基线。

备选工作区路线：最大验收规模的W不超过 `min(117,440,512 B,实际查询L2字节数)`，并按三个algo提交所有精度/性能/内存规模公式、真实查询结果、库/运行时分配和实际片上使用范围证据。通过 `ACL_DEV_ATTR_L2_CACHE_SIZE` 保存原始字节数。W小于L2只是容量条件，不能证明驻留；若无法取得片上证据，不宣布此路线通过，继续主路线。选择工作区路线也不能豁免全规模额外峰值要求。

附带203性能清单最大I/O为16,646,144 B，不能代替>500MiB专项。m4096/B4096的512MiB专项分别执行algo0/1/2；峰值须来自同一时间范围，不把不同阶段瞬时值相加。证据不足即标未验证。

### 5.2 兼容性分析

新增C类型和两个公共符号，保留既有S接口、旧complex类型及其他算子ABI；公共头C/C++兼容，标准布局静态断言。构建归入arch35，不声称支持A2/A3；非目标架构按公共库约定返回不支持或不构建该实现。950PR完成正式验收，950DT单列构建及代表功能/stream/ABI回归，未上机不得写兼容性已验证。

同时核对现有S接口代表用例和共享handle/stream路径。编译器/CANN升级、算法路径、工作区公式、类型布局或adapter改变均使受影响精度、性能、内存证据失效，必须按源码和产物哈希重验。

### 5.3 实施阶段、复现入口与交付

| 阶段 | 工作与出口条件 |
| --- | --- |
| D0 设计 | 方案覆盖全部23条CheckList；独立分支提交推送；PR/CLA/构建真实状态另列 |
| D1 ABI与能力 | 锁定官方代码基线和工具链；类型/导出/Host计划/adapter；同一950PR最小Kernel门禁 |
| D2 三算法 | Thomas→LU→QR分别开发；小阶、交换、U2、极值、系数保护和slot独占通过 |
| D3 验收工程 | 关闭GAP-01..07，冻结ATK版本与200/800/203清单及输入指纹 |
| D4 设备验证 | PR正式200+800精度、203性能、全规模内存及512MiB三algo专项；DT兼容回归 |
| D5 交付评审 | 同一台账生成报告、日志和哈希索引；源码/产物一致；处理验收方反馈 |

本次未申请算力或消耗任务书100小时免费资源。后续执行按阶段记录实际设备时长；开发调试与独占性能窗口分开，不在并发负载下判性能通过。

下列为附件现有复现入口，均在任务目录的 `test_cases/` 中执行；本次未运行：

```bash
python -m pip show atk
bash atk/generate_cases.sh --suite random
bash atk/run_accuracy_atk.sh --suite fixed --pair cpu_npu --device 0
bash atk/run_accuracy_atk.sh --suite random --pair cpu_npu --device 0
python3 performance/collect_gpu.py --device 0 --output gpu_baseline
python3 performance/collect_npu.py --device 0 --output npu_result
python3 performance/compare_gpu_npu.py --gpu gpu_baseline/gpu_performance.json --npu npu_result/npu_performance.json --output comparison
```

固定集重生成须先完成覆盖修正，使用附件fixed生成入口和同版ATK，原JSON只读留档。`--memory-only`现有计划只覆盖algo0，需先实现三algo调度再运行，不能假设原命令已覆盖。

每例台账保存Case ID、来源/seed/spec、JSON SHA、输入指纹、实际algo/后端、源码commit、动态库SHA、命令/退出码、Golden、误差/残差、保护检查、Kernel原始样本、Event、内存与日志位置。NPU记录芯片、L2、驱动、固件、CANN、编译器、OS、Python、Torch、torch_npu、ATK；GPU记录型号、驱动、CUDA/cuSPARSE、allocator、stream、工具版本。

最终交付含算子代码/公共头/导出/三算法/工作区；ATK200+800与独立Golden/残差；203性能与同algoGPU基线；三algo内存证据；UT/ST、接口说明和复现日志。工作区默认自验七件的文件名按实施时官方模板与交付手册核对；任务书明确要求的用例/日志/源码作为相应交付包内容保留，不自行编造七个文件名或遗漏任务附件要求。本轮仅交付设计文档，不提前创建空白“已验收”报告。

<a id="checklist"></a>
## 附录 A：设计 CheckList 逐项对照与来源版本

逐项对应用户指定 `asctool/docs/official/设计文档CheckList.md` 的全部23条（行号2–24），保留不适用项和流程待办。表中“已覆盖”仅表示设计内容完整，绝不表示实现或验收通过。

| CheckList行号 | 审核要求 | 本文定位/处理 | 当前状态 |
| --- | --- | --- | --- |
| 2 | PR而非issue、正确任务目录、CLA、构建及/compile | 附录B：正确账户任务分支和目录；PR/CLA/构建单独列出 | 目录/计划已覆盖；PR与外部状态待完成 |
| 3 | PR标题格式 | 附录B给出完整标题 | 已覆盖，尚未创建PR |
| 4 | 1.1需求来源 | §1.1及本附录资料哈希 | 已覆盖 |
| 5 | TBE源码和信息库路径/文件名、结合接口校验 | §1.2.1列实际C接口源码文件；无对应TBE/OPP/ACLNN | 不适用原因及替代参考已覆盖 |
| 6 | TBE dtype和format与信息库一致 | §1.2.2.1、§2.3.1按任务ABI对齐complex64/交错布局 | TBE不适用；目标已覆盖 |
| 7 | TBE实现逻辑详述 | §1.2.2.2分析实际S参考源码 | TBE不适用；真实参考已覆盖 |
| 8 | TBE实现流程图 | §1.2.2.3提供真实S参考流程图并明示非TBE | TBE不适用；替代图已覆盖 |
| 9 | 外部组件依赖 | §2.1版本策略/实际验证边界 | 已覆盖 |
| 10 | 内部适配模块 | §2.2公共头/构建/handle/测试 | 已覆盖 |
| 11 | AscendC原型与任务要求对齐 | §2.3.1两个准确公共签名及结构布局 | 已覆盖 |
| 12 | 相比TBE缺失的功能/相关约束 | §2.3.2无TBE基线，任务三algo不缩减 | 已覆盖适用性和限制 |
| 13 | 框架使能，通常ACLNN | §3.1实际ACLSparse C ABI及Torch接入 | ACLNN不适用；实际框架已覆盖 |
| 14 | Host分核 | §3.2.1.1 q/slot/batch映射与尾块 | 已覆盖 |
| 15 | 分块/LocalMemory详细描述及公式 | §3.2.1.2 S/C/W/平面对齐/UB/cache/寄存器 | 已覆盖 |
| 16 | tilingKey条件 | §3.2.1.3明确9个key和非法分支 | 已覆盖 |
| 17 | Kernel实现并与参考逻辑对应 | §3.2.2.1完整Thomas/LU/QR递推及数值策略 | 已覆盖；TBE对应不适用 |
| 18 | AscendC流程图 | §3.2.2.2覆盖查询、校验、三algo和回代 | 已覆盖 |
| 19 | 两流程差异及原因 | §3.2.2.3明确参考S差异，TBE不存在 | 已覆盖适用性与差异 |
| 20 | 支持硬件 | §3.3 PR/DT、正式950PR | 已覆盖；设备未验证 |
| 21 | 算子约束 | §3.4和§2.3.2 | 已覆盖 |
| 22 | 特性交叉分析 | 第四章交叉特性矩阵 | 已覆盖 |
| 23 | 精度/性能标准 | §5.1完整任务阈值、200+800/203/内存；无TBE基线 | 已覆盖；设备未验证 |
| 24 | 兼容性分析 | §5.2 ABI/架构/共享模块/版本回归 | 已覆盖；设备未验证 |

| 来源 | SHA256 / 版本 |
| --- | --- |
| `aclsparseCgtsvInterleavedBatch_950_task_doc.md` | `68496e4a69d04fea57b9fa8d041338664fbb362731827aa3f4970335692f0d85` |
| `test_cases/accuracy_fixed_200.json`（原附件） | `7a74f191987c5e8f392126a1756b6087e90139e1e20d9736356ae0b30b9a5147` |
| `test_cases/official_performance.json` | `710c46b80b42e32f2909994274cc8aff0ac644ed406340db66b3eaf711da9e31` |
| `test_cases/performance/gpu_performance_CgtsvInterleavedBatch.csv` | `78177614a6df5501d25df616fe39e0e430b6fcc41f8008b7594cd1ed01fa6dba` |
| 用户指定 `设计文档CheckList.md` | `e36651e3c496e19ce8b279c6412c7b673c0ef5503e1fbf4796a20fb8e90502cf` |
| 官方 `resources/design_template.md`（设计基线） | `a6ed8b29fbe1850499e1f5bb08db951cd6d75cac00dddda692c86b54b97114d5` |

<a id="submission"></a>
## 附录 B：提交位置和流程状态

Git作者配置、fork owner、SSH认证分别核对为CyndiZ；SSH返回 `Welcome to GitCode, CyndiZ`。2026-12-09核验 `cann/cann-competitions` 与 `cann/cann-ops-competitions` 的master均为 `e044b1bce790e4cf7b3037f82a487058fe732a71`。官方社区README允许贡献者创建任务目录；当前基线无本任务目录且附件未给数字任务ID，采用用户提供的完整任务名，不编造编号。

- 设计仓：`git@gitcode.com:CyndiZ/cann-ops-competitions.git`。
- 设计分支：`codex/aclsparse-cgtsv-interleaved-batch-950-design`，从上述官方master独立建立。
- 提交路径：`04_tasks/01_community-task-2026/tasklist/12月社区任务-aclsparseCgtsvInterleavedBatch算子开发(950)/CyndiZ/docs/design.md`。
- 本地编辑源：用户任务目录的 `开发方案.md`；仓内副本按字节同步，提交SHA/推送SHA记录于同目录 `TASK.md`。
- 后续PR目标：`cann/cann-competitions` 的master，提交前再次核实平台实际目标；PR标题：`【社区任务】aclsparseCgtsvInterleavedBatch算子设计文档`。
- 设计PR未创建，CLA未核验，本任务构建/`/compile`未执行，评审未发生。以上不是内容遗漏，而是独立的外部流程状态，本轮不虚报完成。
- 代码仓为 `CyndiZ/ops-sparse`，建议后续从重新核对的官方master创建 `codex/aclsparse-cgtsv-interleaved-batch-950-dev`；本轮未创建代码分支，不从其他任务开发分支继承无关提交。

设计内容变更须同步两份文件、更新要求版本和哈希；实际实现、正式验收和社区合入另行记录，不能以本设计commit/push表示已完成算子开发。
