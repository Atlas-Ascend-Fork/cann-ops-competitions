# aclsparseCgtsvInterleavedBatch 算子设计（昇腾 950）

团队：AIAFC。[12 月社区任务详情](https://www.hiascend.com/activities/task-center/details/b5a36659572745859a4bcdd5fd080a77) · [任务书与验收工程](https://www.hiascend.com/p/resource/202612/5526ea1009444c72b7d2039ed385f531.zip) · [实现目标仓 ops-sparse](https://gitcode.com/cann/ops-sparse)

## 1. 需求背景

独立的一维边值问题可以批量求解：同一批中的系统阶数相同，各自的系数和右端项不同。输入已按行交错；例如两个系统的第 0、1 行在内存中依次为 `(0,0), (0,1), (1,0), (1,1)`。沿 batch 读取连续地址即可并行推进同一行，无须为每个系统整理一份连续矩阵。

本设计对标 cuSPARSE 的 `cusparseCgtsvInterleavedBatch_bufferSizeExt` 和 `cusparseCgtsvInterleavedBatch`。三种算法的数值条件不同，调用者指定的算法同时决定计算、工作区查询和对标对象。以下均为设计与验证计划，设备性能、工作区峰值及精度尚未实测。

## 2. 需求分析与接口

每个系统求解 `dl[i] X[i-1] + d[i] X[i] + du[i] X[i+1] = B[i]`。四个数组均为连续的 `[m,batchCount]`，元素地址偏移为 `i*batchCount+b`。约定每个系统首行 `dl`、末行 `du` 为零；实现不读矩阵边界之外的元素。`m>=1`、`batchCount>0`，不支持空维、广播或以 StridedBatch 替代。公共类型 `aclsparseComplex64` 为两个依次存放的 `float real, imag`；公共头编译期校验大小 8、偏移 0/4。

```cpp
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

求解入口按公共 ABI 接受可写的三个系数指针，kernel 仅从中读取。`x` 入参指向 B，返回的 X 必须位于原地址。Host 共用一套参数检查与分块计算：核对有效 handle、设备、指针、合法 algo，先检查正维度，再用足够宽的无符号类型检查元素数、字节数、区间端点和对齐计算是否溢出；在启动前拒绝不允许的重叠及未按 128 B 对齐的工作区。查询向有效 host 指针写回所需字节数，不启动求解。裸指针签名不含 shape、dtype、stride 或分配长度：Torch 适配层校验这些元数据、设备与可用容量，不对视图做隐式转置/复制；直接 C 调用以分配记录或设备内存工具核对容量不足情形。区分无效参数、资源不足和适配错误。

## 3. 详细设计

### 3.1 三个独立的设备计算路径

下表按一个系统描述。各系统使用各自的主元、旋转系数和状态；不跨系统规约。`m=1` 时三种分解都退化为一次复除，无相邻行访问；`m=2` 时不访问第二上对角线。

| algo | 前向计算 | 回代与临时数据 |
| --- | --- | --- |
| 0：Thomas，无选主元 | 令 `q[-1]=y[-1]=0`。逐行计算 `p=d[i]-dl[i]*q[i-1]`、`y[i]=(B[i]-dl[i]*y[i-1])/p`，有下一行时保存 `q[i]=du[i]/p`。 | `y` 写入原 RHS；从 `X[m-1]=y[m-1]` 开始反向更新 `X[i]=y[i]-q[i]*X[i+1]`。只保存一条归一化上对角，不改变三条输入系数。 |
| 1：相邻行部分选主元 LU | 在活动列比较当前主元与下一行下对角元的模，较大者作主元（相等保持原顺序）。按系统掩码交换两条活动行及对应 RHS，再消去下对角；交换可能产生第二条上对角，必须保存。将消元同步作用于 RHS，无需另存完整置换矩阵。 | 留下上三角带 `U0,U1,U2`，从尾到头算 `(y[i]-U1[i]*X[i+1]-U2[i]*X[i+2])/U0[i]`，越界的项省略。以必须交换才有非零主元的系统检验交换与填充。 |
| 2：复 Givens QR | 逐列构造 `G=[[c,s],[-conj(s),c]]`，使 `G·(f,g)ᵀ=(r,0)ᵀ`。`g=0` 取恒等；`f=0,g≠0` 可取 `c=0,s=conj(g)/abs(g)`；其余取 `h=hypot(abs(f),abs(g))`、`c=abs(f)/h`、`s=(f/abs(f))*conj(g)/h`，范数和比值分步缩放。每次只旋转两行活动带和对应 RHS，得到 `R` 与 `QᴴB`。 | 保存 `R0,R1,R2` 并做两上带回代；不显式形成稠密 Q。带非零虚部的输入用于发现共轭或旋转方向错误。 |

复乘加拆成 FP32 实虚分量。复除采用 Smith 法：分母 `u+iv` 按 `|u|>=|v|` 或相反分支，分别使用 `v/u` 或 `u/v`；对极端有限幅值配合共同的二进制尺度，避免直接求 `u²+v²`。QR 的复模按较大分量缩放后开方，LU 比较亦避免直接平方溢出。奇异、非有限或无主元递推失效时不改派算法；数值语义未定义的系统独立诊断，不让其污染同批有定义的系统。同步返回的 Host 状态仅表示参数检查及任务下发状态。

### 3.2 核间分工、异步执行与工作区

拟用 Ascend C Vector 核，每个核拥有一段互不重叠的 batch 列，列内递推顺序与所选算法一致。设 `N=m*batchCount`，物理 I/O 占用为 `32N` B，若每输入读一次、解写一次则流量约 `40N` B（不含回代临时读写）。以 Thomas 的内部行为例，仅三次复乘减约 24 次实数运算，另有两次前向复除；总计算量线性，没有稠密矩阵乘的跨行复用。优先比较批量宽度、带状临时量的搬运以及复除在递推链上的延迟，而不展开成稠密 Cube 求解。

Host 读取实际 AIV 核数与 UB 容量；批列切成等宽 tile，余 tile 分给前若干核。尾行/尾列只搬有效字节，写回不能覆盖相邻核的系统。tile 中每个 lane 代表独立系统；短系统候选在 UB 内保留回代带，长系统候选把已完成的行写入工作区。UB 预算包括各活动行、复数临时量、掩码和搬运缓冲（若双缓冲则计双份）。小 batch、长递推可能只有少数活跃核：以相同算法实测单系统/小批串行与批列向量化的完整调用，按实测决定分块。当前未选定核数、tile 宽或路由阈值。

工作区计算与执行复用同一计划。例如用 `L` 表示所有**同时活跃**的批列槽位数，`L<=batchCount`；每个核独占自己的槽位并在完成回代后处理下一批列。带数组按 `m*L` 个 complex64 分配，若每条都对齐，则一条为 `S=align_up(8*m*L,128)` B。按上述外存候选，Thomas 为 `S`，LU/QR 分别为 `3S`（第二上带按整带保守预留）；RHS 直接使用 `x`。UB 常驻候选不分配外存带。查询返回最终路径实际需要的容量，包括确实存在的对齐与附加参数；这些式子是候选设计，并非实测查询值。专项若预算紧，先缩小同时活跃列宽，评估减少工作区后的吞吐影响。

所有 kernel 均提交至 handle 绑定的同一 stream。调用内按该流顺序发布依赖阶段，不同步整卡、不读取设备端数值决定 Host 分支。调用者在流完成前保持输入、`x` 与工作区有效；同流后续调用可按序复用，不同流在重叠执行时需独立可写区或显式事件排序。测试在同一非默认流按“填充 RHS → 求解 → 消费解”排队，检查原地址、系数快照、保护区及重复调用。

## 4. 可维可测分析

| 项目 | 验证方法与判据 |
| --- | --- |
| 功能、ABI | 在 950PR 以最小 kernel、独立 Golden 与日志核验双 FP32 读写、Smith 两支、Thomas 条件选择/递推及 QR 的开方或 `hypot`。UT/ST 覆盖 `m=1,2,3`、单批、交错寻址、非幂次尾块、三种合法/非法 algo、批次隔离、系数逐元素不变与 RHS 原址写回。检查空指针、别名、溢出、设备/类型不符、工作区查询/不足/对齐及 stream。 |
| 精度 | 在验收端安装最新发布 ATK wheel，同版本执行 `atk case`、`atk task`：固定 200 例，现场独立种子随机 800 例。每套在同一 JSON 内含普通、ACC、特殊值；ACC-001 `(257,32;0/1/2)`、ACC-002 `(2048,64;1/2)`、ACC-003 `(63,17;0/1/2)`。保留 seed、采样后构造规则、分布、algo、后端；遵循任务书 §3.2 的 50% 均匀/50% 正态实虚分量采样。用独立 CPU complex128 三对角求解作唯一精度参考，同时用原 A、B 计算 `AX-B` 残差。 |
| 分量比较 | 实、虚各以全部元素为分母，满足 `abs(a-g)<=2^-13*(1+abs(g))` 的比例须 ≥0.99，最大有限绝对误差须 ≤`max(1e-2,32*ULP(g_low))`。按任务书取最大有限误差位置的 Golden 经 RNE 收窄后的 float32 向正无穷取 ULP，端点按相邻有限间距。普通例 NaN 不通过，Inf 按分类、符号及参考收窄规则判定；预定义特殊例逐点核对 NaN/Inf 位置、Inf 符号与有限位置。未定义的奇异/不稳定系统单列，仍比较同批有定义的系统。 |
| 性能 | `official_performance.json` 的 203 例逐例使用相同 Torch 封装、物理交错输入指纹及 algo；GPU 调用 CUDA Toolkit 12.6.3 对应的 cuSPARSE。预热至少 10 次，正式至少 30 次。排除输入生成/传输、工作区查询/分配和 RHS 复位；一次求解的**所有 device kernel 时间先求和**，再取重复中位数。正式要求为每例 `GPU Kernel 中位数 / NPU Kernel 中位数 >= 0.3`。开发参考目标约 0.309（约 3% 余量），不改变判据。同流 Event 单列供参考。保留两端同算法的样本及 trace，覆盖末三例 LU `(1024,128)`、QR `(4093,64)`、Thomas `(127,4096)`。 |
| 内存 | 每个规模在输入就绪时记录 HBM 基线，再观测真实总峰值；额外峰值为两者之差。去重共享存储，计入框架外、库与运行时分配，不能相加不同时刻的峰值。每例 NPU 额外峰值 ≤`max(16 MiB,1.5×同口径 GPU 额外峰值)`。`--memory-only` 的 `4096×4096` 四数组共 512 MiB，超过 500 MiB，另需满足其一：同 Torch 封装下 NPU 总峰值 ≤GPU 总峰值的 1.5 倍；或最大工作区 ≤`min(117440512 B,实际 L2 字节数)` 并举证实际片上使用范围。仅在有相应证据时选用该路线。按 algo 记录查询、真实分配、公式及各规模上界，保存分配追踪和 `ACL_DEV_ATTR_L2_CACHE_SIZE` 原始查询。 |

记录设备型号、驱动/固件、CANN、编译器、OS、Python、PyTorch/torch_npu、ATK wheel 与发布标签、ops-sparse commit、用例 JSON SHA256 和输入指纹。GPU 侧另记 CUDA/cuSPARSE、分配器配置与 stream。设备结果按 algo 和判据报告，未测项标记未验证。

## 5. 兼容性分析

实现拟在 ops-sparse 公共头、符号导出、Host 调度、Ascend C kernel、UT/ST 与接口文档中接入，沿用库的 handle、状态类型与绑定 stream，不修改其他稀疏求解接口。目标支持 950PR 和 950DT；正式功能、精度、性能及内存验收在 950PR，950DT 单独检查能否正常运行。设计阶段尚无真机结果。
