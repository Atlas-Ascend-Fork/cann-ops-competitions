# aclsparseCgtsv2StridedBatch 设计文档

## 需求背景

隐式时间推进和网格线扫描需要同时求解多组复数三对角系统。每个系统有各自的系数和一个右端项。调用方按固定跨度排布各组数据，希望沿用原缓冲区接收解。现有 ops-sparse 的 Cgtsv2 针对一个矩阵和多个右端项，采用带选主元的求解。Sgtsv2StridedBatch 提供实数批求解。此次补充独立矩阵、固定元素跨度的 complex64 无选主元接口。需求取自 2026 年 12 月发布的[昇腾任务书](https://www.hiascend.com/activities/task-center/details/14040d489b0648cf80cf68f31e156a87)，设计依据为快照 `20261209T022332.790843Z-73f760`。

## 需求分析

公共头 `include/cann_ops_sparse.h` 新增 C 可见的 `aclsparseComplex64`，成员依次为 float real、imag，编译期检查大小 8 字节、偏移 0 和 4。保留已有复数类型及既有函数的二进制布局。两个 C 导出均返回 `aclsparseStatus_t`。

```c
aclsparseStatus_t aclsparseCgtsv2StridedBatch_bufferSizeExt(
    aclsparseHandle_t handle, int m, const aclsparseComplex64 *dl,
    const aclsparseComplex64 *d, const aclsparseComplex64 *du,
    const aclsparseComplex64 *x, int batchCount, int batchStride,
    size_t *bufferSizeInBytes);

aclsparseStatus_t aclsparseCgtsv2StridedBatch(
    aclsparseHandle_t handle, int m, const aclsparseComplex64 *dl,
    const aclsparseComplex64 *d, const aclsparseComplex64 *du,
    aclsparseComplex64 *x, int batchCount, int batchStride, void *workspace);
```

系统 i 在每个数组中的首元素偏移为 i × batchStride。要求 m ≥ 3、batchCount > 0、batchStride ≥ m；首个下对角和末个上对角元素为零。每个缓冲区最小元素数为 (batchCount − 1) × batchStride + m。查询只写 host 字节数。执行从 x 读取右端项，在同一地址写回 m 个解，保留三组系数、跨度内填充和尾部保护区。

## 详细设计

### 算子分析

第 j 行方程为 lⱼXⱼ₋₁ + bⱼXⱼ + uⱼXⱼ₊₁ = rⱼ。批内系统独立。短系统拟以一个线程组协作做并行循环消元（PCR）。第 k 轮邻距 h = 2ᵏ，左消元系数 α = −lⱼ/bⱼ₋ₕ，右消元系数 β = −uⱼ/bⱼ₊ₕ。新行的三系数和右端项分别为 αlⱼ₋ₕ、bⱼ + αuⱼ₋ₕ + βlⱼ₊ₕ、βuⱼ₊ₕ、rⱼ + αrⱼ₋ₕ + βrⱼ₊ₕ。越界邻居整项跳过。邻距达到 m 时逐行作复除即可得到解。单系统工作量 O(m log m)，存在 log₂ m 向上取整轮数据依赖。

长系统采用分段消元。每段保留两端行，对内部三对角子块 T 同时求解原右端项及两端耦合列，内部解写作 y − v X左 − w X右。代回段端点得到仍按原行序排列的约化三对角系统，求解端点后并行恢复各段内部。末段单行时只保留一个端点。稳定有限输入是无选主元算法的适用域。出现零主元、非有限值或异常残差时单列诊断，保留同批其余系统的检验结果。

### Host 与 Tiling

参数检查和工作区规划由查询与执行共享。先以宽整数验证元素数、字节数、指针区间末端及各段大小的乘加和对齐，再形成 launch 参数。检查 handle、必需指针、可写区与系数区的交叠、workspace 对齐与可见的重叠；适配层依据存储对象额外检查 dtype、设备、连续物理跨度、shape 和可用字节数。裸指针接口依赖调用方按查询结果提供容量。获取 handle 当前绑定的 stream，在同一流依序提交各阶段，保留异步执行语义。运行时失败映射到库状态码。

按实际可用核数、片上预算和系统长度选取每组负责的行数、系统数、分段长度 L 及每波并发系统数 S。短系统装入片上后直接完成 PCR。长系统仅在全局工作区存分段接口数据，回代阶段按需从只读系数和该段原 RHS 重建局部消元因子。第一遍保留原 RHS，最后一遍重建完本段后写回。若多个 kernel 分别负责凝聚、约化、回代，按同一 stream 的提交顺序建立全局阶段边界。

长路径的查询按实际布局逐项计数。每段至多两个端点，端点含下、主、上对角及右端项。若约化采用两套轮换数组，每波预留至多 2 × 2 × 4 × 8 × ceil(m/L) × S 字节，逐数组按 128 B 对齐，并另计实际使用的控制区。相同槽位由后续批复用。通过限制 S 控制临时区；在行数特别大时可分层约化，查询计入各层同时存活区域。对段长与波宽的选择须同时满足片上缓冲预算、工作区上界和逐例性能要求。

### Kernel、硬件与约束

目标为昇腾 950PR、950DT 的 arch35。complex64 使用相邻两个 FP32 分量，复乘按实虚部展开；复除根据分母较大分量选择缩放方向，避免直接计算分母模平方。最小 kernel 独立验证该原语、读写和内存布局。短系统每轮先读取旧系数与邻行，再写入另一套片上数组，轮末线程组同步。多系统分配互不重叠的原位输出。长系统按段搬运、复用局部缓冲，最后一段使用实际有效行数。非对齐跨度、非幂次及只有最小物理容量的最后一组均使用有界读写。尾部不得以整块回写覆盖后续系统。launch 前按实际目标查询片上资源，扣除线程组共享数据、搬运及同步需要的空间，再确定分块。

## 可维可测分析

- **功能与 ABI。** 通过 C/C++ 调用测试公共声明及导出符号，并在 950PR 保存复数原语最小 kernel、独立 Golden 和日志。测试最小 m/批数、两种 stride 边界、端点、未对齐系统首地址、非默认流和异步顺序。每次重跑先复位 RHS。按位检查三系数、填充和哨兵，记录 x 的调用前后地址。错误参数、非期望别名、溢出、分配失败、workspace 不足或错位在独立用例中检查错误码及缓冲区状态。950DT 单独验证适配和正常运行。
- **精度。** 使用验收现场最新发布的 ATK wheel，通过同版本 atk case/task 运行固定 200 条及独立种子随机 800 条。记录 JSON 哈希、seed、均匀/正态采样及调整后分布、设备后端和报告。覆盖 ACC-001 至 ACC-003，以独立 CPU complex128 带状 QR 求解和 complex128 残差复核各有效行。实部和虚部分别要求至少 99% 元素满足绝对误差 ≤ 2⁻¹³(1 + |golden|)，各自最大有限绝对误差 ≤ max(0.01, 32 ULP(g_low))。g_low 为该误差位置的 Golden 按 RNE 转为 FP32；使用朝正无穷的相邻值间距，在端点使用相邻有限数。依任务书分别核验明确语义的 NaN 位置、Inf 位置与符号、有限位置容差。奇异和未定义的非有限系统在同一报告分栏记录。
- **性能。** GPU cuSPARSE（CUDA Toolkit 12.6.3）及 950PR 使用同一 Torch 适配契约和 203 条冻结清单。按 case ID、输入指纹与阶段对应，至少预热 10 次、正式采样 30 次。查询、分配、传输及 RHS 复位在计时外。对每次求解的全部 device kernel 求和后取中位数，逐例要求 GPU/NPU ≥ 0.3。同流 Event 单列，并保留两端逐次样本、原始 trace、版本和设备负载。专项检查长幂次、长非幂次和大批短系统。
- **内存。** 逐例记录输入就绪基线、总峰值、额外峰值及分配来源，覆盖 Torch、库与底层运行时，RHS 备份计入实际同时存活量。额外峰值上限为 max(16 MiB, 1.5 × 对应 GPU 额外峰值)。物理 I/O 超过 500 MiB 时优先采用同口径总峰值路线，要求 NPU ≤ 1.5 × GPU；若以工作区路线举证，提供全规模查询值、访问轨迹、片上使用范围和设备查询原始 L2 字节数，上限取该查询值与 117440512 B 的较小值。
- **复现。** 测试随代码提供原生 UT/ST 和 Torch execute/prepare 适配，保存复数 Golden、逐例输出、残差、版本及指纹。独立检出后从空数据目录执行生成、部署、采集及报告解析，并校验原始结果和证据文件哈希。
