# 需求背景

## 需求来源

- 任务为 2026 年 12 月社区任务「aclsparseXcoo2csr/aclsparseXcsr2coo 算子开发（950）」。任务包包含任务书、ATK 输入定义、冻结性能清单和 GPU 标杆。[昇腾任务广场](https://www.hiascend.com/activities/task-center/details/f0b6fff112394af697300134c48f8449) · [任务讨论](https://atomgit.com/cann/ops-sparse/discussions/33)
- 设计提交目录使用 12 月任务前缀 `12-`，贡献者为 `PzeYui`。实现目标为 `cann/ops-sparse`，本次调研基线为 `cf568b67061cc9d323d3438be697500448d76159`。[ops-sparse 基线](https://gitcode.com/cann/ops-sparse/commit/cf568b67061cc9d323d3438be697500448d76159)

## 背景介绍

图邻接矩阵常从 COO 边列表开始，合并重复坐标后转换为 CSR 以执行 SpMM。压缩需要填全空行的偏移，展开需要保留每个存储项的顺序与列坐标。固定拓扑训练反复计算稠密输入梯度，复用转置索引及排列可以省去多轮布局转换，并在 values 改变时使用本轮数值。

| 基线位置 | 现有行为 | 本任务工作 |
| --- | --- | --- |
| `sparse/coo2csr/arch35/coo2csr_host.cpp`、`coo2csr_kernel.cpp` | `aclsparseXcoo2csr` 使用小规模融合、行计数、串行或并行前缀和路径。非空调用准备 handle workspace | 保留原生接口与 base 0/1，复用 int32 计数和扫描内核，增加排序行号的直接压缩路径 |
| `sparse/csr2coo/arch35/csr2coo_host.cpp`、`csr2coo_kernel.cpp` | `aclsparseXcsr2coo` 选择 Vector/SIMT 路径，只写展开轴，工作区为零 | 复用按行展开和分块机制，增加同时写展开轴与原列轴的路径 |
| `torch_extension/cann_ops_sparse/common/aclsparse_common.h` | `AclSparseContext` 选择设备和当前 NPU 流，复用按设备和流缓存的 handle，提供 `RecordTensors` | 接入流、有依赖的张量及临时工作区生命周期 |
| `torch_extension/cann_ops_sparse/ops/matmul/`、`sparse/spmm/torch_extension/spmm_backward.py` | 公共路由承接稀疏矩阵乘及一阶反向，稀疏左操作数的稠密梯度目前从 `_as_csr(request.mat1.detach())` 进入 `torch.mm(sparse.mH, gradient)` | 在同一路由处理固定拓扑反向复用，保留现有一般场景 |
| PyTorch 2.10.0 `native_functions.yaml`、`SparseCsrTensorMath.cpp`、`TensorConversions.cpp` | 两个默认入口通过 structured schema 关联 `out`。上游声明提供 CPU/CUDA。稀疏张量布局转换调用这两个 ATen 入口 | 由单一扩展提供 `PrivateUse1` 注册。用固定版本核对原有批维与输出行为 |

[PyTorch 2.10.0 ATen 声明](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/native_functions.yaml) · [布局转换调用链](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/TensorConversions.cpp)

# 需求分析

## 需求描述

在 Ascend 950PR 和 950DT 上实现 COO 行号压缩和 CSR 双轴展开的 Torch NPU 路径。兼容两个原生 C 接口的签名、基址和行为。Torch 支持 `int32`、`int64` 输入、两种独立输出位宽、默认与 `out` 入口，在合法范围内随当前流异步执行。

## 需求拆解

| 任务书依据 | 要求 | 设计与验证 |
| --- | --- | --- |
| §2.1、§2.3、§2.4 | 重复坐标、空行、空输入、标量、两轴次序、位宽、非连续视图及 `out` 契约 | 共用 Host 校验和类型化设备路径，ATK 四套及元数据专项 |
| §2.1、§2.2 | 保持原生 ABI，检查窄化范围，维持流依赖与内存安全 | C 接口 base 0/1 回归、Dispatcher 表、跨流事件和设备报错专项 |
| §3.1、§3.2 | 950PR 正式自验、950DT 运行回归、ATK 精度与实际 SpMM 前后向 | 版本与二进制绑定，CPU 独立 Golden，检查索引、values 位模式、SpMM 前后向和训练 |
| §3.3 | 两方向各 203 条冻结性能用例，优化前后对比和转置复用 | 完整 ATen Kernel 计时、Event、启动数及同卡对照 |
| §3.4、§3.5 | 实测峰值、物理存储、释放及 NPU 路由 | 记录框架内外的内存分配，验证 strided 保护区、并发、释放后重建及 profiler |

# 详细设计

## 算子分析

设 `m` 为压缩轴长度，`nnz` 为存储项数。COO→CSR 的零基输出 `crow[i]` 等于排序行号中小于 `i` 的元素数量，亦即 `lower_bound(row, i)`。其长度为 `m+1`，首值为 0，尾值为 `nnz`，空行相邻偏移相等。原生一基路径对输入和输出应用同一基址。Torch 的零维输入按一个行号处理，全空输入填充全部偏移，`m=0` 只接收空输入。

CSR→COO 对每个 `p ∈ [crow[r], crow[r+1])` 写出 `[r, col[p]]`，在 `transpose=True` 时把列坐标写到前轴。结果按原存储次序排列，输出形状为 `[2, nnz]`，空输入保留 `[2, 0]`。合法批输入返回 `[batch_rank+2, col_indices.numel()]`，前部为批坐标。主优化面向一维输入，批输入调用固定版本兼容实现并单列回归。索引转换保持存储项数，COO 高层 `coalesce()` 负责排序、合并重复坐标及 values 累加。

| Torch 入口 | 参数 | 结果 |
| --- | --- | --- |
| `aten::_convert_indices_from_coo_to_csr` 及 `.out` | `self`、`size`、`out_int32=False` | `crow[size+1]` |
| `aten::_convert_indices_from_csr_to_coo` 及 `.out` | `crow_indices`、`col_indices`、`out_int32=False`、`transpose=False` | 两坐标轴及适用的批坐标 |

两个接口的输入索引均为 `int32` 或 `int64`。`out_int32=True` 指定 `int32`，默认和显式 `False` 指定 `int64`。`.out` 执行固定版本的合法 resize，返回原 `out` 对象，保留形状已匹配的合法非连续步长。

## 算子实现

### Host 分派及异步契约

1. 基于输入设备安装 DeviceGuard，初始化当前流的 `AclSparseContext`。Host 检查 rank、布局、整数 dtype、同设备、输出可写性、输入输出重叠和内部重叠。输入输出别名检查覆盖调整尺寸前后的实际存储关系。用检查过的宽整数运算计算 `m+1`、`2*nnz`、batch 乘积、步长、地址跨度、字节数及 workspace 分区。
2. 两个默认入口分配符合 schema 的 NPU 输出，然后进入同一执行函数。两个 `.out` 入口在校验和 resize 后调用该函数。使用现有 Torch Extension 的加载与注册入口，在支持的 950 平台注册相应 `PrivateUse1` 后端。安装前比对固定 torch_npu 的 Dispatcher 表，已有同键实现时统一注册归属。批维和超范围分派须明确调用固定版本的兼容入口，避免重新进入本注册。
3. 设备侧对排序行号或压缩偏移执行结构校验。COO 逐项检查 `0 <= row < m` 及相邻顺序。CSR 检查首尾偏移和相邻非递减，偏移保持在 `[0, nnz]`。保留列号值，在需要写入 int32 时检查列号可表示性。每次转换在窄化前用原始位宽比较数值，`2^32` 会被拒绝。CSR→COO ATen 参数没有逻辑列数，列界由高层稀疏契约保证。
4. Host 可判定的错误立即抛出。设备输入按分块校验，非法分块不执行越界访存。跨 kernel 的方案先按当前流确认校验产物，再以状态保护后续读取和写回。优先验证当前 CANN/torch_npu 能否在同步边界返回可识别且可继续执行后续用例的运行错误。若设备报错会污染上下文，需先确认同流最小状态回读的代价与可用范围。正式用例将核对 `RuntimeError` 的错误类别、随后合法调用、跨流和全局同步行为。失败调用的 `out` 内容按所选错误机制明确记录。
5. 原生单轴 C 接口继续使用现有参数校验、handle stream 和 base 0/1。对需验证或融合的 Torch 分支，复用 Arch35 内部计算逻辑并显式传入步长、位宽和输出轴，避免为双轴输出扩展公共 ABI。若跨库边界需要导出新符号，另行提交公共声明、可见性和兼容性测试。所有参与异步操作的输入、输出和临时 Tensor 都记录实际执行流，异常路径也覆盖已经入队的操作。按流缓存 handle 时锁住 Host 提交区间，临时 workspace 的视图和资源归属到单次调用。跨流生产数据使用事件明确依赖，分配器流记录负责生命周期。

尺寸、偏移或逻辑行号越出现有 int32 内核范围时，合法且要求 int64 输出的调用进入固定版本兼容路径。对输出 int32 确实无法表示的调用报错，仍可表示但超内核支持域的行为按固定版本契约回归。CSR 的 int64 列号在 int64 输出分支直接原位宽搬运，展开行轴可独立复用 int32 运算。

### COO→CSR 分块与设备计算

- 空输入使用当前流填满输出。小规模或行数相对较少的路径按输出行块分核，直接计算每个边界的 lower bound，首尾边界走常量。重复行号和长空行自然而然得到相同边界。排序和范围检查与固定大小的输入块配对，边界比较包括相邻块首尾。
- 常规大规模路径复用现有 RLE 行计数及分段前缀和。AIV 按输入 nnz 范围读相邻行号，连续重复段合并计数，前缀和按输出行范围分核并做块间偏移修正。以实际 kernel 边界建立核间顺序，禁止在缺少全核同步时读取他核未完成的 GM 结果。对稀疏短行比较在每个输出块仅做首尾二分、块内顺序处理变化点的方案，减少逐行搜索和不规则读。
- 连续输入使用对齐批量搬运，非连续输入按实际 stride 取数，合法输出可直接按 stride 写。非连续视图使用可证明边界安全的标量或 gather/scatter 路径，尾块仅访问有效元素。优先将验证与必需的输入读取合并。需要进入旧 int32 连续内核时，先在设备端校验并生成窄化或连续缓冲，再执行转换和必要写回。

### CSR→COO 分块与设备计算

- 小规模和短行路径复用按行分块，读取本块 `crow[r..r+1]` 后为每个元素同时生成展开轴及原列轴。针对高度偏斜的长行，性能路径以 nnz 区间分核，通过 `upper_bound(crow, p)-1` 找到首个有效行，在区间内顺序推进。每个核只写自身 nnz 区间，空行从相同偏移自然跳过。需要按偏移定位的分支先验证偏移单调和边界。
- 将 `transpose` 化为两输出轴的基地址选择。扩宽行号和列号复制融合在写回，写入前对需窄化列号检查原值。保持一份双轴输出；连续块可在 UB 内批量生成与搬运，非连续输入输出走带 stride 的分支。读取偏移、填充展开轴和搬运列值共用分块，避免额外 `stack`、复制或交换轴调用。
- Tiling 参数包括 AIV 数、行或 nnz 粒度、输入输出数据宽度、实际 stride 与各缓冲对齐。搬运按实际 UB 容量预留固定量和队列，只有容量允许时启用双缓冲。对输出保护区、32 字节对齐尾部和非连续步长均回归。选择阈值以 950PR 实测调整。

### 工作区与性能取舍

| 路径 | 设备临时字节设计 | 说明 |
| --- | --- | --- |
| COO→CSR 原生非空 | `4*(m + AIV数)`，实际分配按 allocator 对齐 | 现有行计数和块和，原生空输入另走填充 |
| COO→CSR Torch 直接压缩 | 除有界校验状态外无整张量 GM 临时 | 常量长度输出边界独立写，stride 只改变寻址。旧内核通路另计必要的 `4*nnz` 输入暂存及 `4*(m+1)` 输出暂存 |
| CSR→COO 原生及 Torch 融合 | 原生为 0，Torch 除有界校验状态外无整张量 GM 临时 | `transpose` 调整输出轴，stride 调整地址。分步对照计入所分配的行偏移 `4*(m+1)` 与展开轴 `4*nnz` 等暂存 |

用 `B` 个校验块时，状态方案的有效数据预算为 `4*(B+1)` 字节，一块一个状态加归并结果。运行时对齐、真正使用的同步资源、框架及库分配纳入实测。直接路径减少 HBM 临时缓冲。GM 临时的片上驻留由实际访问记录验证。大于 500 MiB 的正式用例选择同 API 的 GPU 总峰值方式作为主方案。

### SpMM 反向结构复用

复用位置为现有 SpMM 公共路由选择的 sparse-left、dense-right 一阶反向。对二维、合法且索引可跟踪的 COO/CSR 图，首次在 NPU 建立转置 CSR 的 `crow_t`、`col_t` 和从原存储项读取的排列 `perm_t`。转置结构按目标行排序，具有相同目标坐标的项维持原顺序。非 coalesced COO 先走既有 coalesce 语义；只有结构与值到存储项映射均可验证时才跨调用复用，否则沿用现有路径。稳态每次按当前 values 和排列提交 device gather，使用已有 SpMM 路径计算 `Aᵀ @ G` 并保留原梯度缩放。结构复用不持有旧 values，支持更新值后的调用。

缓存以可校验的弱引用附带索引对象身份、版本、设备、形状、位宽、布局、步长及 coalesced 状态。重复使用前核对元数据和版本，无法可靠检测变更的索引走既有路径。地址复用时对象身份不同，不能命中旧结构。用有限容量缓存控制常驻开销，删除或淘汰时由流记录延后缓冲实际回收。不同流的消费在设备端等待准备完成事件，发布已初始化的条目并合并同键并发准备，异常构建移除未就绪条目。按 `w*(n+1+nnz) + wp*nnz` 计算结构有效字节，`n` 为转置后的行数，`w` 和 `wp` 分别为结构索引和排列的实际元素字节数。额外 SpMM 预处理缓冲、头部、对齐和当前轮 values gather 单独统计。

## 支持硬件

| 硬件 | 验证范围 |
| --- | --- |
| Ascend 950PR（Arch35） | 正式功能、精度、性能、内存、流与模型集成 |
| Ascend 950DT（Arch35） | 构建及设备运行兼容回归 |

兼容环境包含 CANN `9.2.0-beta.2`、PyTorch `2.10.0`、torch_npu `2.10.0.post6`。启动正式验收时从发布仓安装最新发布 ATK wheel，生成与运行共用该版本。记录实际 SoC、OS/架构、驱动固件、编译器、Python、工具版本、已加载共享库及 ops-sparse commit。用 `ACL_DEV_ATTR_L2_CACHE_SIZE` 保存 950PR 的查询原值，与任务书参考的 117,440,512 字节核对。[ATK 发布仓](https://gitcode.com/AscendTest/ATK)

## 算子约束限制

主设备路径是零基、已排序一维 COO 或合法一维压缩偏移。逻辑列界由高层稀疏接口确定。默认与 `out` 均通过 ATen，独立验证批维及超范围兼容分派。原生 C 调用者提供有效的裸指针容量，继续使用声明中的尺寸类型及基址约定。UB 预算和 AIV 数以各 SoC 设备查询为准。

# 可维可测分析

## 精度标准与执行

按两个方向分别运行 native 与 Torch，共四套，每套固定 200 条和验收现场生成 800 条。任务包的四个固定 JSON 各有 200 条，两个冻结性能清单和对应 GPU CSV 各有 203 条。下列入口在 `test_cases/coo2csr` 和 `test_cases/csr2coo` 各执行一次。

```bash
for surface in native torch; do
    bash atk/generate_cases.sh --surface "$surface" --suite random
    bash atk/run_accuracy_atk.sh --surface "$surface" --suite fixed --pair cpu_npu --device 0
    bash atk/run_accuracy_atk.sh --surface "$surface" --suite random --pair cpu_npu --device 0
done
```

- 独立 CPU Golden 对 COO 用整数直方图累积，对 CSR 按偏移展开和堆叠列号。输出逐元素精确比对，检查 shape、dtype、device、顺序、重数、`out` 对象身份及保护区。专项覆盖 base 0/1、空行、空输入、零维、两轴次序、非连续输入输出、批维、坏偏移、错误 dtype/device、重叠、`INT32_MAX` 和 `2^32`。
- 验证原始 `torch.sparse.mm` 和 `torch.autograd.grad`，包括 `m=n=512, nnz=2556, H=32`，FP32/BF16 与 int32/int64 组合。基于同一量化输入计算 CPU float64 Golden，比较前向和稠密输入梯度。逐元素混合容差的匹配率至少 99%。FP32 的 `atol=rtol=2^-13`、最大有限误差上限为 `max(1e-2, 32*ULP)`。BF16 的对应值为 `2^-7` 和 `max(1e-1, 32*ULP)`。按任务书处理参考值舍入、无穷、NaN 与边界 ULP。索引及纯搬运数据按位检查，显式零和正负零独立覆盖。模型回归核对 FP32/BF16 AMP 80 步训练、梯度有限和参数更新。
- 对每个方向验证默认与 `out` 的 Dispatcher 表、当前及非默认流、跨流事件、并发、复用及确定性。保存 profiler 观察到的 kernel 和搬运，确认主路径无 CPU 计算回退及结构数据往返。保留用例 ID、seed、执行属性、官方输入校验记录、原始输出和不通过详情。

## 性能与内存标准

| 项目 | 验收口径 |
| --- | --- |
| int32 正式性能 | 每个方向 203 例，逐例要求 `GPU Kernel 中位值 / NPU Kernel 中位值 >= 0.3`。每次先累计完整接口关联的设备 kernel，再取至少 30 个有效样本的中位数，至少预热 10 次。Event 和 Host 同步端到端分别报告 |
| 同卡优化 | 对照旧 int32 kernel 加完整两轴写回的设备实现，测量每次调用的 Kernel 数、额外内存和完整 COO→CSR→SpMM 准备。int64 比较同卡拆分路径，单列位宽转换开销 |
| 反向稳态 | 同一 950PR 对照未优化路径，单列首次结构准备和常驻容量，比较稳态 60 次同步调用的中位耗时，覆盖结构变化、仅更新 values、并发和释放后重建 |
| 额外 HBM | 两端以输入和约定预分配输出已就绪为基线，目标不超过 `max(16 MiB, 1.5 × 对照额外峰值)`。跟踪 PyTorch allocator 和原生分配，别名存储去重 |
| 总峰值 | 物理 I/O 超过 500 MiB 的各 int32 专项按相同 API、shape、外部布局和存活期比较，NPU 峰值不超过 GPU 的 1.5 倍。执行至少 100 轮创建、准备、执行、失效及释放回归 |

正式 Torch 标杆使用 PyTorch 2.10.0 cu126，裸 C 标杆使用 CUDA Toolkit 12.6.3 cuSPARSE。必要的连续化、回写、验证和暂存均纳入接口计时范围，输入生成、传输和结果核验在范围外。用官方 `performance/collect_gpu.py`、`collect_npu.py` 及 `compare_gpu_npu.py` 输出逐用例结果、Kernel trace、Event 和输入标识。每个方向的冻结清单有 102 条默认入口和 101 条预分配 `out` 入口。按任务书分别报告两个入口的结果，并记录补充测量与冻结清单的对应关系。随包 GPU CSV 含分配器数据，其原生覆盖字段为 false 的行需补采全分配追踪后用于峰值判定。

## 兼容性与待验证项

保持既有原生签名、符号和测试路径。Torch 注册、C++ 封装及 SpMM 适配遵循 ops-sparse 现有构建体系。分别在 `test/coo2csr/`、`test/csr2coo/` 增加必要回归，交付时将 wheel、原生库、测试记录和复现命令绑定同一实现 commit。

优先验证固定 torch_npu 版本的结构校验错误如何安全传播、批维和超范围调用的非递归兼容入口，以及跨调用刷新索引版本与同流 workspace 生命周期。设计阈值是验收目标，路径切换点、计时、峰值和可用的错误传播机制以真机验证结果填写。
