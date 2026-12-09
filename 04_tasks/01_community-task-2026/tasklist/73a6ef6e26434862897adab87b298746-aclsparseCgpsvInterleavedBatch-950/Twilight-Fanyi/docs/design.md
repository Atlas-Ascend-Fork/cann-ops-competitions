# aclsparseCgpsvInterleavedBatch 算子设计文档

## 需求背景（required）

### 需求来源

- **任务名称**：12 月社区任务 — `aclsparseCgpsvInterleavedBatch` 算子开发（950）
- **任务发布入口**：[昇腾社区任务详情（73a6ef6e26434862897adab87b298746）](https://www.hiascend.com/activities/task-center/details/73a6ef6e26434862897adab87b298746)
- **任务讨论区**：[ops-sparse 社区任务讨论 #31](https://atomgit.com/cann/ops-sparse/discussions/31)
- **目标实现仓库**：[cann/ops-sparse](https://gitcode.com/cann/ops-sparse)（`master` 分支）
- **设计文档提交流程仓库**：[cann/cann-ops-competitions](https://gitcode.com/cann/cann-ops-competitions)（`04_tasks/01_community-task-2026/tasklist/`）

### 背景介绍

在数值模拟、一维高阶有限差分/紧凑差分格式、电磁与声波频域仿真以及科学机器学习（SciML）中的物理隐式求解层里，常需要对大量同阶但系数各异的复数五对角线性方程组进行批量求解：

$$
A^{(b)} x^{(b)} = \mathrm{rhs}^{(b)}, \quad b \in \{0, 1, \dots, \mathrm{batchCount}-1\}, \quad A^{(b)} \in \mathbb{C}^{m \times m}
$$

其中每个系数矩阵 $A^{(b)}$ 仅在距主对角线偏移 $-2, -1, 0, +1, +2$ 的五条对角线上存在非零元素，且跨批次采用**交错存储布局（Interleaved Layout）**，即逻辑形状为 `[m, batchCount]`，元素 `(i, b)` 位于线性偏移 `i * batchCount + b`。交错存储使得同一行（同一物理网格点）跨批次数据在内存中连续排布，天然契合 SIMT 线程束合并访存；采用基于 Givens 旋转的带状 QR 分解（`algo = 0`）可在不展开为稠密矩阵、不破坏稀疏带状存储的前提下，稳定求解一般复数五对角系统（含非对角占优系统）。

#### 仓库现状与集成起点

基于对 `cann/ops-sparse` 仓库当前 `master` 分支的调研：

1. **同族实数算子参考基础**：仓库 `sparse/gpsv_interleaved_batch/` 目录中存在面向昇腾 950（`arch35`）的 FP32 版本 `aclsparseSgpsvInterleavedBatch` 及 `aclsparseSgpsvInterleavedBatch_bufferSizeExt`，采用 `KERNEL_TYPE_AIV_ONLY` 与 950 SIMT 编程模型（`__simt_vf__`、`asc_vf_call`、每线程独立处理单个批次、跨批次网格步长循环），并在 `include/cann_ops_sparse.h` 中公开声明，在 `sparse/CMakeLists.txt` 中随 `arch35` 目录自动参与昇腾 950 构建。
2. **复数算子类型与多架构工程范式**：仓库 `include/cann_ops_sparse.h` 中存在复数结构体 `aclsparseComplex { float x; float y; }`（8 字节、偏移 0/4）及其别名 `typedef aclsparseComplex aclsparseComplex_t;`；仓库 `sparse/cgtsv2/` 提供了跨架构目录分层（顶层 API 校验 + `arch35/` 950 实现 + 非目标架构 `unsupported` 兜底）以及基于有限活跃槽位（Slot）的网格步长工作区复用范式。
3. **本任务增量目标**：当前仓库尚未提供 `complex64` 版本的交错批量五对角求解接口 `aclsparseCgpsvInterleavedBatch` 与 `aclsparseCgpsvInterleavedBatch_bufferSizeExt`。本设计拟在不破坏既有 `aclsparseSgpsvInterleavedBatch` 接口与行为的前提下，于昇腾 950（`DAV_3510` / `arch35`）平台补充完整的 `complex64` 交错批量五对角 QR 求解能力、公共 ABI、参数与错误校验、有界 L2 友好工作区策略、UT/ST、配套验收适配及文档。

---

## 需求分析（required）

### 需求描述

本任务拟在昇腾 950 平台使用 Ascend C 实现 `complex64` 多组五对角线性方程组的 QR 批求解算子，功能与接口形态对标 CUDA Toolkit 12.6.3 cuSPARSE 的 `cusparseCgpsvInterleavedBatch_bufferSizeExt` 与 `cusparseCgpsvInterleavedBatch`（固定 `algo = 0`）：

1. **双接口对外能力**：提供工作区字节查询接口 `aclsparseCgpsvInterleavedBatch_bufferSizeExt` 与原地求解接口 `aclsparseCgpsvInterleavedBatch`。
2. **数据布局与原地写回**：五条复数对角线 `ds`（$-2$）、`dl`（$-1$）、`d`（$0$）、`du`（$+1$）、`dw`（$+2$）及右端项 `x` 均按逻辑形状 `[m, batchCount]` 交错排布（索引 `i * batchCount + b`）；求解后解向量原地覆盖 `x`，五个系数数组求解前后必须逐位不变。
3. **数值稳定性**：Kernel 侧须采用带防溢出/防下溢缩放的复数 Givens 旋转（`hypot`/开方）与 Smith 复数除法，确保普通非奇异复数五对角系统满足 `float32` 实虚分量混合容差标准，且在特殊值或奇异输入下维持批次间隔离与可诊断的 IEEE-754 传播语义。
4. **异步与内存约束**：支持绑定在 `handle` 关联 `stream` 上的异步执行，算子接口内不得插入设备全局同步；满足任务书规定的 HBM 额外峰值上限及 `I/O > 500 MiB` 大规模场景的内存验收路线。
5. **跨 SKU 运行与正式验收**：交付实现应支持在昇腾 950PR 与 950DT 上正常运行，并在昇腾 950PR（参考设备 `ACL_DEV_ATTR_L2_CACHE_SIZE = 112 MiB = 117,440,512 B`）上完成全部功能、精度、性能与内存正式验收。

### 接口与参数分析

#### 公共复数 ABI 与 C 接口原型

任务书要求的公共接口原型如下：

```c
// 任务书要求复数 ABI 为 8 字节 {float real; float imag;}（偏移 0 / 4），
// 且要求与公共头既有类型体系一致（见“待确认事项 Q01”关于与 aclsparseComplex 复用的讨论）
aclsparseStatus_t aclsparseCgpsvInterleavedBatch_bufferSizeExt(
    aclsparseHandle_t handle,
    int algo,
    int m,
    const aclsparseComplex64* ds,
    const aclsparseComplex64* dl,
    const aclsparseComplex64* d,
    const aclsparseComplex64* du,
    const aclsparseComplex64* dw,
    const aclsparseComplex64* x,
    int batchCount,
    size_t* pBufferSizeInBytes);

aclsparseStatus_t aclsparseCgpsvInterleavedBatch(
    aclsparseHandle_t handle,
    int algo,
    int m,
    aclsparseComplex64* ds,
    aclsparseComplex64* dl,
    aclsparseComplex64* d,
    aclsparseComplex64* du,
    aclsparseComplex64* dw,
    aclsparseComplex64* x,
    int batchCount,
    void* pBuffer);
```

说明：
- `aclsparseCgpsvInterleavedBatch` 沿用 cuSPARSE 对应接口的可写系数指针声明，但昇腾 950 实现严格只读 `ds, dl, d, du, dw`，仅原地写回 `x`。
- 编译期及单元测试中拟补充 `static_assert` / GTest 布局断言，显式验证 `sizeof(aclsparseComplex64) == 8`、`alignof(aclsparseComplex64) == 4` 及实部/虚部字段偏移为 `0` 和 `4`。

#### 参数规格与错误行为约定

| 参数 | 位置与类型 | 合法范围与布局约束 | 异常与错误行为 |
|---|---|---|---|
| `handle` | Host，`aclsparseHandle_t` | 非空、内部签名有效且绑定设备与当前执行上下文一致 | 空指针返回 `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`；无效句柄/设备不一致返回 `ACL_SPARSE_STATUS_NOT_INITIALIZED` 或 `ACL_SPARSE_STATUS_INVALID_VALUE`，不启动 Kernel |
| `algo` | Host，`int`（`int32`） | 仅支持 `0`（QR/Givens） | 负值或超出枚举范围返回 `ACL_SPARSE_STATUS_INVALID_VALUE`；非零已知算法值（如 `1/2`）返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`（见 Q02） |
| `m` | Host，`int`（`int32`） | `1 <= m <= INT_MAX`，且 `m * batchCount * 8` 与 workspace 字节计算无溢出 | `m < 1` 或尺寸/字节溢出返回 `ACL_SPARSE_STATUS_INVALID_VALUE` |
| `ds, dl, d, du, dw` | Device，`aclsparseComplex64*` | 各至少 `m * batchCount` 个交错元素；满足端点零前提（`ds[0..1,*]=0`、`dl[0,*]=0`、`du[m-1,*]=0`、`dw[m-2..m-1,*]=0`） | 求解接口传入空指针、地址跨度回绕或与 `x`/`pBuffer` 重叠时返回 `ACL_SPARSE_STATUS_INVALID_VALUE`；求解前后逐位不变 |
| `x` | Device，`aclsparseComplex64*` | 至少 `m * batchCount` 个交错元素；输入为 RHS，输出原地覆盖为解 `X`，逻辑 shape `[m, batchCount]` | 求解接口传入空指针、地址跨度回绕或与系数/`pBuffer` 重叠时返回 `ACL_SPARSE_STATUS_INVALID_VALUE` |
| `batchCount` | Host，`int`（`int32`） | `1 <= batchCount <= INT_MAX`，且总元素数与字节数无溢出 | `batchCount < 1` 或尺寸溢出返回 `ACL_SPARSE_STATUS_INVALID_VALUE` |
| `pBufferSizeInBytes` | Host，`size_t*` | 仅 `_bufferSizeExt` 使用，必须非空可写 | 空指针返回 `ACL_SPARSE_STATUS_INVALID_VALUE`；成功时写入所需 workspace 字节数 |
| `pBuffer` | Device，`void*` | 仅求解接口使用；`m > 1` 时须非空、128 字节对齐、容量不小于查询值且与输入输出不重叠；`m == 1` 时需求为 0 字节 | `m > 1` 时空指针、非 128 字节对齐、地址跨度回绕或与 `ds..x` 重叠均返回 `ACL_SPARSE_STATUS_INVALID_VALUE` |

#### 状态码分类契约

| 错误类别 | 预期返回状态码 | 典型触发场景 |
|---|---|---|
| 成功 | `ACL_SPARSE_STATUS_SUCCESS` | 参数校验通过，查询成功或 Kernel 成功入队 |
| 空句柄 | `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` | `handle == nullptr` |
| 句柄未初始化/设备异常 | `ACL_SPARSE_STATUS_NOT_INITIALIZED` | 句柄内部签名无效、stream/device 上下文异常 |
| 非法参数 | `ACL_SPARSE_STATUS_INVALID_VALUE` | `m < 1`、`batchCount < 1`、`algo < 0`、数据/输出空指针、`pBuffer` 未 128B 对齐、尺寸或 workspace 溢出、写缓冲区非法重叠 |
| 不支持配置 | `ACL_SPARSE_STATUS_NOT_SUPPORTED` | `algo != 0`（已知非 QR 算法值）或非昇腾 950 架构构建的兜底调用 |
| 资源不足 | `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES` / `ACL_SPARSE_STATUS_ALLOC_FAILED` | 超大工作区无法由调用方或底层分配、或硬件资源不足（调用方侧分配失败由调用方按封装语义映射；底层若触发资源受限则返回对应错误码） |
| 运行/下发错误 | `ACL_SPARSE_STATUS_EXECUTION_FAILED` / `ACL_SPARSE_STATUS_INTERNAL_ERROR` | `GetAivCoreCount()` 失败、Kernel 入队后 `aclrtPeekAtLastError` 非 `ACL_SUCCESS` |

### 支持范围与非支持边界

- **明确支持**：
  - 数据类型：仅 `complex64`（双 `float32` 实虚分量，不支持混合 dtype）。
  - 布局：仅交错布局 `[m, batchCount]`，索引 `i * batchCount + b`。
  - 算法：仅 `algo = 0`（无选主元带状 QR / Givens 旋转）。
  - 规模：`m >= 1`、`batchCount >= 1`（在无溢出与设备内存可承载范围内），显式覆盖小阶边界 `m = 1, 2, 3` 与 `batchCount = 1`。
  - 执行模式：同一 `handle` 绑定 `stream` 异步执行；多 `stream` 并发（各 `stream` 使用独立输入、输出与工作区缓冲区）隔离执行。
- **明确拒绝或不在范围**：
  - `algo != 0`（如 LU、SPIKE 或其他非法算法编号）。
  - 矩阵转置/共轭转置、非交错（按整矩阵连续拼接）布局、分组独立尺寸（variable-size batch）、广播系数以及单组多 RHS（NRHS > 1）。
  - 写缓冲区与只读输入或工作区之间的非法重叠别名。
  - 裸指针底层对越界容量的事后检测（容量合法性须由调用方/上层封装保证，底层仅检查空指针、对齐、溢出、地址跨度回绕及重叠）。

### 需求拆解与覆盖矩阵

| 需求编号 | 任务书来源 | 需求摘要 | 拟对应设计/实现模块 | 覆盖状态 |
|---|---|---|---|---|
| REQ-01 | §2.1, §2.2 | `complex64` 公共 ABI（8B，偏移 0/4）及布局断言 | `include/cann_ops_sparse.h` + 编译期/UT 断言 | 待确认（Q01） |
| REQ-02 | §2.3, §2.4 | `_bufferSizeExt` 与求解双 C 接口导出及参数/状态码分立校验 | `sparse/gpsv_interleaved_batch/` 顶层 API + 符号导出 | 计划覆盖（含 Q02/Q03） |
| REQ-03 | §2.1, §7 | 交错索引 `i * batchCount + b`、端点零约束、原地覆盖 `x`、系数逐位只读 | Host 校验 + SIMT Kernel 访存与原地写回 | 计划覆盖 |
| REQ-04 | §2.1, §3.2 | 复数 Givens 旋转（防溢出 `hypot`/缩放）与 Smith 复数除法、非奇异普通精度与特殊值诊断 | `arch35/` SIMT Kernel 复数数值子程序 | 计划覆盖 |
| REQ-05 | §2.1, §2.3 | 尺寸/字节溢出防护、128B 对齐、无内部全局同步、异步错误传播、多 Stream 并发隔离 | Host 校验 + clear-then-launch-then-peek + 无全局同步设计 | 计划覆盖 |
| REQ-06 | §3.1, §5 | 昇腾 950PR/950DT 运行支持、950PR 正式验收、`ops-sparse` 仓库工程与构建集成 | `arch35/` SIMT 实现 + `unsupported` 兜底 + `CMakeLists.txt` + 文档 | 计划覆盖（含 Q04） |
| REQ-07 | §3.2, §3.5 | ATK 200 固定 + 800 随机用例、独立 CPU `complex128` QR Golden、`ACC-001~003`、特殊值与残差 | `test/gpsv_interleaved_batch/` + Python NPU 适配层 + ATK 验收流程 | 计划覆盖 |
| REQ-08 | §3.3 | 203 条冻结性能用例（含 `P-001~003`）逐例 `GPU Kernel / NPU Kernel >= 0.3` | 950 SIMT 合并访存 + 寄存器双行滑窗 + L2 驻留工作区 | 计划覆盖 |
| REQ-09 | §3.4 | 额外峰值 `<= max(16 MiB, 1.5x GPU)`；`I/O > 500 MiB` 满足路线 1（总峰 `<= 1.5x GPU`）或路线 2（工作区 `<= min(112 MiB, L2)`） | Slot-Indexed L2 有界工作区公式（双路线同时满足） | 计划覆盖 |
| REQ-10 | §4 | 源码、UT/ST、设计说明及 `task_submission/` 全套 1~4.2 交付件 | 工程实现阶段与自验归档阶段按清单交付 | 计划覆盖 |

### 交付件与验收证据规划

待本设计评审通过后，后续实现与验收阶段拟向目标仓库与提交包产出以下内容：

1. **算子实现与工程文件（`cann/ops-sparse`）**：公共头声明与复数 ABI、Host 参数校验与工作区规划、昇腾 950（`arch35`）Ascend C SIMT Kernel、非 950 架构兜底、CMake 构建配置、C++ UT/ST、中英文接口文档及 `api_list.md` 更新。
2. **配套测试与验收适配**：对接任务书附件 `test_cases/` 中的 `acceptance_common/`（通过 `DECEMBER_NPU_ADAPTER` 接入），运行 ATK 固定 200 例与随机 800 例、203 条冻结性能用例及 `> 500 MiB` 专项内存计划。
3. **正式自验证材料（`task_submission/`）**：`1 自验证步骤说明.md`、`2.1 精度自验证报告.xlsx`、`2.2 精度自验证日志.log`、`3.1 性能自验证报告.xlsx`、`3.2 性能自验证日志.log`、`4.1 内存自验证报告.xlsx`、`4.2 内存自验证日志.log`，均基于 950PR 真实上机执行结果生成。

### 待确认事项与契约冲突

在分析任务书、附件脚本与 `cann/ops-sparse`、`cann/cann-ops-competitions` 现网仓库时，发现以下 5 处契约差异或待评审拍板点，现显式列出以供维护者确认：

| 编号 | 冲突/待确认项 | 任务书与现网仓库的差异 | 本设计建议方案 | 若采用替代方案的影响 |
|---|---|---|---|---|
| Q01 | 公共复数类型 `aclsparseComplex64` 字段命名与 `aclsparseComplex` 复用 | 任务书 §2.2 指定 `aclsparseComplex64` 为 `{float real; float imag;}`，同时 §2.3 要求“如公共头已存在统一类型，应复用并补充兼容测试”；而 `include/cann_ops_sparse.h` 现存 `struct aclsparseComplex { float x; float y; }`（与 `aclsparseComplex_t` 别名），二进制布局完全等价（8B、偏移 0/4），但成员名为 `.x/.y` | **推荐方案 A**：在公共头中复用 `aclsparseComplex` 并新增 `typedef aclsparseComplex aclsparseComplex64;`（与 `aclsparseCgtsv2` 复用策略一致，避免引入第二个不兼容指针类型）；若验收测试代码直接访问 `.real`/`.imag`，可评估**备选方案 B**：在 `aclsparseComplex` 内部使用 C11/C++ 匿名联合体同时暴露 `{x, y}` 与 `{real, imag}`（ABI 仍为 8B 偏移 0/4） | 若新建独立 `struct aclsparseComplex64 { float real; float imag; }`，将在 C++ 中导致 `aclsparseComplex*` 与 `aclsparseComplex64*` 指针类型不兼容，违背 §2.3“复用公共头既有统一类型”原则 |
| Q02 | `algo != 0` 的细分错误状态码 | 现有 FP32 `aclsparseSgpsvInterleavedBatch` 对 `algo < 0 \|\| algo > 2` 返回 `INVALID_VALUE`，对 `algo == 1 \|\| algo == 2` 返回 `NOT_SUPPORTED`；任务书 `banded.py` 测试 `algo = -1` 期望 `INVALID_VALUE`，任务书 §2.4 要求区分“非法参数”与“不支持配置” | 沿用现有 `gpsv_interleaved_batch` 约定：`algo < 0 \|\| algo > 2` 返回 `ACL_SPARSE_STATUS_INVALID_VALUE`；`algo == 1 \|\| algo == 2` 返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED` | 若所有非零 `algo` 统一返回 `NOT_SUPPORTED`，将与 `banded.py` 中 `algo = -1` 期望 `INVALID_VALUE` 冲突 |
| Q03 | `_bufferSizeExt` 对数据指针为空的宽容度与设备一致性校验 | 既有 `aclsparseSgpsvInterleavedBatch_bufferSizeExt` 允许 `ds..x` 为 `nullptr`（与 cuSPARSE 习惯一致）；而 `aclsparseCgtsv2_bufferSizeExt` 在 `n > 0` 时校验数据指针非空 | `_bufferSizeExt` 允许 `ds..x` 为 `nullptr`（便于调用方在分配设备数组前预查工作区），但强制校验 `handle` 有效性与 `pBufferSizeInBytes != nullptr`、`algo/m/batchCount` 合法性及尺寸/工作区无溢出；求解接口则严格校验 `ds..x` 全部非空 | 若 `_bufferSizeExt` 拒绝空数据指针，会增加先查空间后分配场景的调用门槛，需与上层 Python 适配层保持一致 |
| Q04 | 非昇腾 950（如 `arch22`）编译目标下的符号可见性 | 既有 `aclsparseSgpsvInterleavedBatch` 仅置于 `arch35/` 下，非 950 构建不编译该符号；而 `sparse/cgtsv2/` 通过顶层 API + `cgtsv2_unsupported.cpp` 在非支持架构返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED` | 拟采用 `cgtsv2` 分层模式：顶层编译公共 API 入口，950 构建链接 `arch35/` 实现，非 950 构建链接 `unsupported` 兜底返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`，保证全平台符号完整性 | 若仅置于 `arch35/`，在非 950 平台上链接公开头文件声明的符号会产生未定义符号错误 |
| Q05 | 设计文档合入目录命名与 PR 标题前缀 | `cann-ops-competitions` 现网 `tasklist/` 尚无本任务预建编号目录，近期稀疏 950 任务普遍采用 `{32位任务ID}-{算子名}-950/<GitCode账号>/docs/design.md`；另昇腾活动页 PR 标题示例含 `【CANN社区任务】`，而参考 PR `!1839` 使用 `【社区任务】` | 拟采用现网一致路径 `04_tasks/01_community-task-2026/tasklist/73a6ef6e26434862897adab87b298746-aclsparseCgpsvInterleavedBatch-950/<Contributor>/docs/design.md`，PR 标题优先对齐参考 PR `!1839` 格式（提交前可按维护者偏好微调前缀） | 若目录名与维护者后续创建的统一编号目录不一致，仅需在 PR 阶段移动路径，不影响文档技术内容 |

---

## 详细设计（required）

### 算子分析

#### 数学定义与交错索引

对每个独立批次 $b \in \{0, 1, \dots, B-1\}$（$B = \mathrm{batchCount}$），五对角矩阵 $A^{(b)} \in \mathbb{C}^{m \times m}$ 的元素定义为：

$$
A^{(b)}_{i, j} =
\begin{cases}
ds[i \cdot B + b], & j = i - 2 \text{ 且 } i \ge 2 \\
dl[i \cdot B + b], & j = i - 1 \text{ 且 } i \ge 1 \\
d[i \cdot B + b],  & j = i \\
du[i \cdot B + b], & j = i + 1 \text{ 且 } i \le m - 2 \\
dw[i \cdot B + b], & j = i + 2 \text{ 且 } i \le m - 3 \\
0, & \text{其他位置}
\end{cases}
$$

其中输入必须满足任务书 §2.1 的端点零前置条件：对所有 $b \in [0, B)$，凡满足 $i + \mathrm{offset} \notin [0, m)$ 的分量均置零，即：
- $ds[0, b] = ds[1, b] = 0$（当对应行存在时）；
- $dl[0, b] = 0$；
- $du[m - 1, b] = 0$；
- $dw[m - 2, b] = dw[m - 1, b] = 0$（当对应行存在时）。

数组采用行主序交错排布，第 $i$ 行第 $b$ 批元素的线性下标统一为：

$$
\mathrm{idx}(i, b) = \mathrm{int64}(i) \times \mathrm{int64}(B) + \mathrm{int64}(b)
$$

#### 复数带状 QR 分解与 Givens 旋转推导

对单个批次的五对角系统 $A x = \mathrm{rhs}$，逐行 $i = 1, \dots, m - 1$ 左乘一系列 $2 \times 2$ 复酉 Givens 旋转矩阵，依次消去次次对角元 $A_{i, i-2}$（当 $i \ge 2$）与次对角元 $A_{i, i-1}$（当 $i \ge 1$），从而将原系统等价变换为带状上三角方程组：

$$
Q^H A = R, \quad Q^H \mathrm{rhs} = b', \quad R x = b'
$$

由于下带宽 $w_L = 2$、上带宽 $w_U = 2$，将行 $i-2$ 与行 $i$（或行 $i-1$ 与行 $i$）做线性组合时，行 $i$ 原本非零列可达 $i+2$，映射到行 $i-2$ 后产生第 3、第 4 条超对角填充元（Fill-in），最终 $R$ 矩阵的上带宽为 $w_U + w_L = 4$，包含 5 条非零对角线：
- 主对角线 $d'[i] = R_{i, i}$；
- 第 1 超对角线 $du'[i] = R_{i, i+1}$（$i \le m-2$）；
- 第 2 超对角线 $dw'[i] = R_{i, i+2}$（$i \le m-3$）；
- 第 3 填充超对角线 $d_4'[i] = R_{i, i+3}$（$i \le m-4$）；
- 第 4 填充超对角线 $d_5'[i] = R_{i, i+4}$（$i \le m-5$）。

##### 数值稳健复数 Givens 旋转（`clartg` 形式 + 2 的幂次缩放）

本设计拟采用实余弦 $c \in [0, 1]$、复正弦 $s \in \mathbb{C}$ 的 LAPACK `clartg` 酉变换形式：

$$
G = \begin{pmatrix} c & s \\ -\bar{s} & c \end{pmatrix}, \quad c \in \mathbb{R},\; s \in \mathbb{C},\; c^2 + |s|^2 = 1,\; G G^H = I
$$

相比 $G_{11}, G_{12}$ 均为复数的全复数矩阵形式，实数 $c$ 使每次二维列向量旋转 $(u, v) \mapsto (c u + s v,\; -\bar{s} u + c v)$ 仅需 2 次实乘复 + 2 次复乘复（共 12 次浮点乘、8 次浮点加），较全复数形式（16 乘 12 加）减少约 **25% 浮点运算量**，同时保持与独立参考实现 `clartg` 一致的数学构造。

给定主元 $a = a_r + \mathrm{i} a_i$ 与待消去元 $f = f_r + \mathrm{i} f_i$，防溢出/下溢计算步骤如下：

1. 计算四分量最大幅值 $\sigma = \max(|a_r|, |a_i|, |f_r|, |f_i|)$。
2. **零范数恒等分支**：若 $\sigma = 0$，置 $c = 1$、$s = 0$、$r = 0$（恒等旋转，保留符号零且避免 $0/0$ 产生 `NaN`）。
3. **非有限值传播分支**：若 $\sigma$ 为 `NaN` 或 `+Inf`，不强行截断指数，直接按 IEEE-754 复数算术传播 `NaN/Inf`，保障特殊值诊断用例语义可预测。
4. **2 的幂次无舍入缩放**：从 $\sigma$ 的 IEEE-754 FP32 指数位提取偏置指数 $e \in [1, 253]$，构造精确 2 的幂次缩放因子 $S_{\mathrm{up}} = 2^{254 - e}$ 与 $S_{\mathrm{down}} = 2^{e - 127}$（位操作直接构造，**无任何尾数舍入误差**）。将四分量缩放至 $[1, 4)$ 量级：
   $$
   \tilde{a} = a \cdot S_{\mathrm{up}}, \quad \tilde{f} = f \cdot S_{\mathrm{up}}, \quad
   |\tilde{a}| = \sqrt{\tilde{a}_r^2 + \tilde{a}_i^2}, \quad
   \tilde{\rho} = \sqrt{|\tilde{a}|^2 + \tilde{f}_r^2 + \tilde{f}_i^2}
   $$
   此时平方和恒落在 $[1, 64)$ 安全区间，彻底杜绝 $10^{38}$ 级上溢与 $10^{-38}$ 级非规格化数下溢。
5. **生成旋转参数**：
   - 若 $|\tilde{a}| = 0$：置 $c = 0$，$s = \overline{\tilde{f}} / \tilde{\rho}$，旋转后主元 $r = (S_{\mathrm{down}} \cdot \tilde{\rho}) + 0\mathrm{i}$；
   - 若 $|\tilde{a}| > 0$：单位相位 $\alpha = \tilde{a} / |\tilde{a}|$，$c = |\tilde{a}| / \tilde{\rho}$，$s = \alpha \cdot \overline{\tilde{f}} / \tilde{\rho}$，旋转后主元 $r = \alpha \cdot (S_{\mathrm{down}} \cdot \tilde{\rho})$。

易于验证：$c a + s f = r$ 且 $-\bar{s} a + c f = 0$。

##### 前向 QR 消元递推（双行寄存器窗口 `r_p2` / `r_p1`）

当 $m \ge 3$ 时，寄存器维护当前尚未最终定型的两行状态 $r_{p2}$（对应行 $i-2$）与 $r_{p1}$（对应行 $i-1$），每行含 6 个 `complex64` 字段 $(d, du, dw, d_4, d_5, b)$：
- **行 1 初始化**：因 $ds[1] = 0$，仅对行 0 与行 1 执行一次 Givens 旋转消去 $dl[1]$，得到初始 $r_{p2}$（行 0，产生 $d_4 = s \cdot dw_1$）与 $r_{p1}$（行 1）。
- **主循环 $i = 2, \dots, m - 1$**：加载第 $i$ 行的 $(ds_i, dl_i, d_i, du_i, dw_i, b_i)$：
  - **Step 1（消去 $ds_i$，旋转行 $i-2$ 与行 $i$）**：生成 $G_1(r_{p2}.d, ds_i) \to (r_1, c_1, s_1)$，更新行 $i-2$ 的 $(d', du', dw', d_4', d_5', b')$ 并**立即定型写回**工作区槽位第 $i-2$ 行与原地向量 $x[i-2]$；同时更新当前行 $i$ 的 $(dl_i, d_i, du_i, dw_i, b_i)$：
    $$
    \begin{aligned}
    (du', dl_i') &= G_1 (r_{p2}.du,\; dl_i), & (dw', d_i') &= G_1 (r_{p2}.dw,\; d_i), \\
    (d_4', du_i') &= G_1 (r_{p2}.d_4,\; du_i), & (d_5', dw_i') &= G_1 (r_{p2}.d_5,\; dw_i), \\
    (b'_{i-2}, b_i') &= G_1 (r_{p2}.b,\; b_i) & &
    \end{aligned}
    $$
  - **Step 2（消去更新后的 $dl_i'$，旋转行 $i-1$ 与行 $i$）**：生成 $G_2(r_{p1}.d, dl_i') \to (r_2, c_2, s_2)$，将行 $i-1$ 旋转结果滑入新 $r_{p2}$，行 $i$ 旋转结果滑入新 $r_{p1}$（全程在寄存器中完成，零工作区读写）：
    $$
    \begin{aligned}
    r_{p2}^{\text{new}}.d &= r_2, & (r_{p2}^{\text{new}}.du, r_{p1}^{\text{new}}.d) &= G_2 (r_{p1}.du, d_i'), \\
    (r_{p2}^{\text{new}}.dw, r_{p1}^{\text{new}}.du) &= G_2 (r_{p1}.dw, du_i'), & (r_{p2}^{\text{new}}.d_4, r_{p1}^{\text{new}}.dw) &= G_2 (r_{p1}.d_4, dw_i'), \\
    (r_{p2}^{\text{new}}.d_5, r_{p1}^{\text{new}}.d_4) &= G_2 (r_{p1}.d_5, 0), & r_{p1}^{\text{new}}.d_5 &= 0, \\
    (r_{p2}^{\text{new}}.b, r_{p1}^{\text{new}}.b) &= G_2 (r_{p1}.b, b_i') & &
    \end{aligned}
    $$
- **尾部落盘**：循环结束后将 $r_{p2}$（行 $m-2$）与 $r_{p1}$（行 $m-1$）的 $(d', du', dw')$ 写入工作区，将 $b'$ 原地写入 $x[m-2]$ 与 $x[m-1]$。

#### 带状上三角回代与 Smith 复数除法

前向消元完成后，自底向上 $i = m - 1, m - 2, \dots, 0$ 原地求解 $R x = b'$，利用 4 元寄存器移位窗口 $(x_{i+1}, x_{i+2}, x_{i+3}, x_{i+4})$ 避免重复回读已解出的 $x$：

$$
x_i = \frac{b'_i - du'_i x_{i+1} - dw'_i x_{i+2} - d_{4,i}' x_{i+3} - d_{5,i}' x_{i+4}}{d'_i}
$$

其中越界超对角项（如 $i = m-1$ 无超对角项、$i = m-2$ 仅含 $du'$、$i = m-3$ 含 $du', dw'$、$i = m-4$ 含 $du', dw', d_4'$）在进入主循环前以特化边界代码展开处理，既消除分支又确保回代阶段永远不会读取 $d_4'[m-3..m-1]$ 与 $d_5'[m-4..m-1]$。

除法 $z = u / v$（$u = u_r + \mathrm{i} u_i,\; v = v_r + \mathrm{i} v_i$）严格采用 **Smith 复数除法**（分情况缩放，避免分母 $v_r^2 + v_i^2$ 溢出或下溢）：
- 当 $|v_r| \ge |v_i|$（且 $v$ 有限非零）：令 $t = v_i / v_r$，$q = v_r + v_i \cdot t$，则
  $$
  z_r = \frac{u_r + u_i \cdot t}{q}, \quad z_i = \frac{u_i - u_r \cdot t}{q}
  $$
- 当 $|v_i| > |v_r|$：令 $t = v_r / v_i$，$q = v_i + v_r \cdot t$，则
  $$
  z_r = \frac{u_r \cdot t + u_i}{q}, \quad z_i = \frac{u_i \cdot t - u_r}{q}
  $$
- 当 $v = 0$（奇异矩阵）或 $u, v$ 含 `NaN/Inf` 时：不插入人为奇异截断或正则化保护，允许 IEEE-754 除法按标准语义产生 `Inf/NaN`，且因各批次完全独立，单个奇异或非有限批次绝不污染同次调用中的其他正常批次。

#### 支持数据类型、形状与内存布局

| 项目 | 规格说明 |
|---|---|
| 数据类型 | `complex64`（2 × IEEE-754 `float32`，8 字节/元素，实部偏移 0、虚部偏移 4） |
| 逻辑形状 | `ds, dl, d, du, dw, x` 均为 `[m, batchCount]`，交错步长 `stride_row = batchCount`、`stride_batch = 1` |
| 维度范围 | `1 <= m <= INT_MAX`、`1 <= batchCount <= INT_MAX`，且总字节数与工作区字节数不溢出 |
| 物理对齐 | `pBuffer` 当 `m > 1` 时强制 128 字节对齐；工作区内部 5 个对角分段起始地址均按 128 字节（16 个 `complex64`）对齐 |

---

### 算子实现

#### 整体架构与工程目录规划

遵循 `cann/ops-sparse` 仓库的架构目录自动发现与隔离规范（`sparse/CMakeLists.txt` 过滤 `ARCH_SPECIFIC_DIRS` 并按 `SOC_ARCH_DIRS` 重新收录 `arch35`），本设计拟扩展 `sparse/gpsv_interleaved_batch/` 目录，采用与 `sparse/cgtsv2/` 一致的“顶层公共校验 + 架构特化后端 + 非支持架构兜底”分层结构，并与既有 FP32 `aclsparseSgpsvInterleavedBatch` 无缝共存：

```text
ops-sparse/
├── include/
│   └── cann_ops_sparse.h                                 # 声明 aclsparseComplex64 复数类型别名/定义及双 C 接口
├── sparse/
│   └── gpsv_interleaved_batch/
│       ├── cgpsv_interleaved_batch_api.cpp               # 架构无关 C 入口、参数/句柄/溢出/对齐/重叠校验
│       ├── cgpsv_interleaved_batch_backend.h             # 内部后端分发接口声明
│       ├── cgpsv_interleaved_batch_workspace.h           # 确定性 Slot-Indexed L2 有界工作区公式与 CheckedMultiply
│       ├── cgpsv_interleaved_batch_unsupported.cpp       # 非 arch35 架构兜底（返回 NOT_SUPPORTED）
│       ├── README.md / README_en.md                      # 补充 complex64 接口、工作区公式与约束文档
│       └── arch35/
│           ├── cgpsv_interleaved_batch_host.cpp          # 950PR/950DT Host 分核、L2/AIV 查询与 Kernel 异步下发
│           ├── cgpsv_interleaved_batch_tiling_data.h     # Host/Kernel 共享 Tiling 结构体
│           ├── cgpsv_interleaved_batch_kernel.h          # kernel_do 声明与 kThreadsPerBlock 常量
│           ├── cgpsv_interleaved_batch_kernel.cpp        # Ascend 950 SIMT Kernel（复数 Givens QR + Smith 除法）
│           └── (保留既有 FP32 gpsv_interleaved_batch_*.{h,cpp} 原样不变)
├── CMakeLists.txt                                        # 视需要配置 OPS_SPARSE_CGPSV_ARCH35 宏及数值编译标志
├── docs/zh/api_list.md & docs/en/api_list.md             # 登记新公开接口
└── test/gpsv_interleaved_batch/                          # 新增 complex64 ABI、UT/ST、错误码、并发及 NPU 适配测试
```

编译选项评估：参考 `CMakeLists.txt` 对 `cgtsv2/arch35/cgtsv2_kernel.cpp` 的数值精度保护做法，拟对 `cgpsv_interleaved_batch_kernel.cpp` 启用 `-fno-fast-math`（并结合 950PR 实测评估 `-ffp-contract=off` 对精度与性能的影响），防止激进浮点重排破坏 Smith 除法与缩放 Givens 的精度和 `NaN/Inf` 语义。

#### Host 侧执行与校验流程

```mermaid
flowchart TD
    Entry["API 入口: _bufferSizeExt 或 aclsparseCgpsvInterleavedBatch"] --> CheckHandle{"handle != nullptr?"}
    CheckHandle -- "否" --> ErrNullHandle["返回 ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR"]
    CheckHandle -- "是" --> CheckSigDev{"句柄签名有效且绑定设备与当前上下文一致?"}
    CheckSigDev -- "否" --> ErrInit["返回 ACL_SPARSE_STATUS_NOT_INITIALIZED"]
    CheckSigDev -- "是" --> CheckAlgo{"algo 合法性检查"}
    CheckAlgo -- "algo < 0 或 algo > 2" --> ErrInvalid["返回 ACL_SPARSE_STATUS_INVALID_VALUE"]
    CheckAlgo -- "algo == 1 或 2" --> ErrNotSup["返回 ACL_SPARSE_STATUS_NOT_SUPPORTED"]
    CheckAlgo -- "algo == 0" --> CheckDim{"m >= 1 且 batchCount >= 1 且 m*batchCount*8 无溢出?"}
    CheckDim -- "否" --> ErrInvalid
    CheckDim -- "是" --> CalcWs["计算 Slot-Indexed L2 有界工作区 wsSlots 与 wsBytes"]
    CalcWs --> CheckWsOvf{"wsBytes 计算无溢出?"}
    CheckWsOvf -- "否" --> ErrInvalid
    CheckWsOvf -- "是" --> IsQuery{"当前为 _bufferSizeExt?"}
    IsQuery -- "是" --> CheckOutPtr{"pBufferSizeInBytes != nullptr?"}
    CheckOutPtr -- "否" --> ErrInvalid
    CheckOutPtr -- "是" --> RetQuery["写入 *pBufferSizeInBytes = wsBytes 并返回 SUCCESS"]
    IsQuery -- "否" --> CheckPtrs{"ds..dw 与 x 均非空, 地址跨度合法, 且 x 不与系数重叠?"}
    CheckPtrs -- "否" --> ErrInvalid
    CheckPtrs -- "是" --> CheckM1{"m > 1?"}
    CheckM1 -- "否 (m == 1)" --> CalcGrid["计算 numBlocks 与 activeSlots (workspace = nullptr)"]
    CheckM1 -- "是" --> CheckBuf{"pBuffer 非空, 128B 对齐, 跨度合法且不与输入/输出重叠?"}
    CheckBuf -- "否" --> ErrInvalid
    CheckBuf -- "是" --> CalcGrid
    CalcGrid --> GetRes{"获取 stream 与 AIV 核数成功?"}
    GetRes -- "否" --> ErrInt["返回 ACL_SPARSE_STATUS_INTERNAL_ERROR"]
    GetRes -- "是" --> ClearErr["调用 aclrtGetLastError 清理线程旧错误"]
    ClearErr --> Launch["异步下发 cgpsv_interleaved_batch_kernel (numBlocks, stream)"]
    Launch --> PeekErr{"aclrtPeekAtLastError == ACL_SUCCESS?"}
    PeekErr -- "否" --> ErrExec["返回 ACL_SPARSE_STATUS_EXECUTION_FAILED"]
    PeekErr -- "是" --> RetOk["返回 ACL_SPARSE_STATUS_SUCCESS (异步不等待)"]
```

#### Host 侧详细设计

##### 1. 句柄与设备一致性校验

- **空指针与签名保护**：`handle == nullptr` 返回 `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR`；随后通过 `aclsparseGetStream(handle, &stream)`（复用内部 `kAclSparseHandleSignature` 校验逻辑）验证句柄合法性，防止悬空或伪造指针解引用。
- **设备一致性校验**：在 `aclsparseContext` 创建时记录创建期设备号或于校验路径通过 `aclrtGetDevice(&curDev)` 与句柄关联设备进行比对（若 `handle` 结构体未保存设备号，拟在保持 ABI 兼容的内部结构 `aclsparseContext` 中补充 `int32_t device_id`，于 `aclsparseCreate` 记录并在算子入口核验与当前线程设备一致），不一致时直接返回错误且不启动 Kernel。

##### 2. 溢出、地址跨度与重叠别名校验

- **受检乘法（`CheckedMultiply`）**：对 `totalElems = m * batchCount`、`arrayBytes = totalElems * sizeof(aclsparseComplex64)`、`rawSeg = m * wsSlots`、`segElems = AlignUp(rawSeg, 16)` 及 `wsBytes = 5 * segElems * 8` 全部执行无符号溢出检测（`a > SIZE_MAX / b` 或 `__builtin_mul_overflow`），并要求 `arrayBytes <= PTRDIFF_MAX`、`wsBytes <= kMaxWorkspaceBytes`（拟设 `1 TiB` 且 `<= PTRDIFF_MAX`）。
- **地址跨度与重叠检测**：校验每个设备指针的区间 `[base, base + bytes)` 不发生 `uintptr_t` 地址空间回绕；校验原地可写输出 `x` 不与任何只读系数数组 `{ds, dl, d, du, dw}` 区间重叠；当 `m > 1` 时校验 `pBuffer` 满足 `reinterpret_cast<uintptr_t>(pBuffer) % 128 == 0` 且区间 `[pBuffer, pBuffer + wsBytes)` 不与 `{ds, dl, d, du, dw, x}` 任何数组重叠。
- **裸指针边界声明**：底层 C API 仅接收设备裸指针，无法获知调用方实际申请的显存长度；当调用方传入合法对齐但容量小于 `m * batchCount * 8` 或小于查询 `wsBytes` 的缓冲区时，底层不可能在所有场景下拦截越界访问，容量正确性须由上层封装或调用方保证。

##### 3. Slot-Indexed L2 有界工作区公式与最大合法规模

由于所有 `batchCount` 组五对角系统完全独立，每个 SIMT 线程在任意时刻仅处理单个批次 `myBatch`，并在完成该批次前向 QR 与回代后立即切入下一网格步长批次 `myBatch + activeSlots`，因此**工作区只需为同时活跃的并发槽位（`wsSlots`）分配，而非为全部 `batchCount` 同时保留 $R$ 因子**。

设计工作区确定性计算公式如下（`algo = 0`）：

1. **常量定义**：
   - `kThreadsPerBlock = 32`（单个 Ascend 950 SIMT Warp 宽度）；
   - `kAlignBytes = 128`、`kAlignElems = 128 / 8 = 16`（每个分段按 16 个 `complex64` 对齐至 128 字节）；
   - `kMaxActiveSlots = 2304`（覆盖 950PR 56/64 AIV 及 950DT 最高 72 AIV 满核并发，即 $72 \times 32 = 2304$ 槽位）；
   - `kL2WorkspaceBudget = 96 MiB = 100,663,296 B`（严格低于 950PR 参考设备 112 MiB L2 容量，同时为输入系数与 `x` 预留 16 MiB 片上 L2 缓存空间）。
2. **当 $m = 1$**：
   $$
   \mathrm{wsBytes}(1, B, 0) = 0
   $$
   无需任何工作区，直接原地执行 Smith 复数除法。
3. **当 $m \ge 2$**：单槽位需保存 5 条复数上三角对角线（$d', du', dw', d_4', d_5'$），每行每槽位占 $5 \times 8 = 40\text{ B}$。根据预算计算预算槽位上限 $\mathrm{slotCap}(m)$：
   $$
   \mathrm{slotCap}(m) =
   \begin{cases}
   \left\lfloor \dfrac{k_{\text{L2WorkspaceBudget}}}{40 \cdot m \cdot 32} \right\rfloor \times 32, & 40 \cdot m \cdot 32 \le k_{\text{L2WorkspaceBudget}} \; (m \le 78\,643) \\[8pt]
   \left\lfloor \dfrac{k_{\text{L2WorkspaceBudget}}}{40 \cdot m} \right\rfloor, & 78\,643 < m \le 2\,516\,582 \\[6pt]
   1, & m > 2\,516\,582
   \end{cases}
   $$
   取工作区槽位数：
   $$
   \mathrm{wsSlots}(m, B) = \min\big(B,\; k_{\text{MaxActiveSlots}},\; \mathrm{slotCap}(m)\big)
   $$
   单条对角线分段对齐元素数与总工作区字节数为：
   $$
   \mathrm{segElems} = \left\lceil \frac{m \cdot \mathrm{wsSlots}}{16} \right\rceil \times 16, \qquad
   \mathrm{wsBytes}(m, B, 0) = 5 \times \mathrm{segElems} \times 8 = 40 \cdot \mathrm{segElems}
   $$

下表给出典型规模与极端规模下的工作区与数据量对照：

| 场景类别 | $(m, \mathrm{batchCount})$ | 物理 I/O（$6mB \times 8\text{B}$） | `wsSlots` | 计划 NPU `wsBytes` | GPU 参考额外峰值（$64\text{B/elem}$） | 内存路线结论 |
|---|---|---:|---:|---:|---:|---|
| 边界小阶 | $(1, 64)$ | 3.00 KiB | 0 | 0 B | — | 零工作区 |
| `ACC-002` | $(1023, 16)$ | 0.75 MiB | 16 | 0.62 MiB | — | 全并发，L2 驻留 |
| `P-001` | $(4096, 32)$ | 6.00 MiB | 32 | 5.00 MiB | 8.00 MiB | 全并发，L2 驻留 |
| `P-002` | $(16384, 8)$ | 6.00 MiB | 8 | 5.00 MiB | 8.00 MiB | 全并发，L2 驻留 |
| `P-003` | $(1024, 256)$ | 12.00 MiB | 256 | 10.00 MiB | 16.00 MiB | 全并发，L2 驻留 |
| 203 性能集最大 | $(4096, 64)$ | 12.00 MiB | 64 | 10.00 MiB | 16.00 MiB | 203 例全部零限流、全并发 |
| 内存专项 `MEM-001` | $(4096, 4096)$ | **768.00 MiB** | **608** | **95.00 MiB** | 约 1024.00 MiB（按 64 B/elem 推算，以实测为准） | **同时满足路线 1（总峰显著低于 1.5× GPU）与路线 2（95 MiB ≤ 112 MiB L2）** |
| 超大批量极端 | $(16384, 1024)$ | 768.00 MiB | 128 | 80.00 MiB | 约 1024.00 MiB（推算） | 同时满足路线 1 与路线 2 |
| 超长单系统 | $(1048576, 1)$ | 48.00 MiB | 1 | 40.00 MiB | 约 64.00 MiB（推算） | 单槽 L2 驻留 |
| 超出 L2 单系统 | $(3000000, 1)$ | 137.33 MiB | 1 | 114.44 MiB | 约 183.11 MiB（推算） | 自动回落 HBM，满足路线 1 |

- **最大合法规模与资源不足行为**：
  - 在 `int32` 参数与 64 位受检算术约束下，逻辑上允许任意满足 `m * batchCount * 8 <= PTRDIFF_MAX` 且 `wsBytes <= kMaxWorkspaceBytes` 的 `(m, batchCount)`；其中对于全部 `m <= 2,516,582` 的任意 `batchCount`，工作区严格有界于 **`<= 96 MiB`**（不随 `batchCount` 增长）。
  - 实际可执行的物理最大规模受设备可用 HBM 容量限制（6 组 I/O 缓冲区 + 工作区 + 调用方 RHS 备份）；当调用方分配工作区或设备显存失败时，应返回 `ACL_SPARSE_STATUS_ALLOC_FAILED` / `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES`，禁止静默截断或继续发射 Kernel。

##### 4. 分核策略、Tiling 结构、零 `memset` 证明与并发约束

- **动态核数与 L2 核验**：发射期通过 `GetAivCoreCount()` 获取当前芯片真实 AIV 核数（不硬编码 56/64/72），并查询 `ACL_DEV_ATTR_L2_CACHE_SIZE` 确认设备 L2 字节数；若某异常 SKU 的 L2 低于 `kL2WorkspaceBudget`，则在发射期进一步收窄运行时并发槽位 `runtimeSlots <= wsSlots` 以确保片上局部性，且绝不越出已分配的 `wsBytes`。
- **分核与活跃槽位计算**：
  - 当 $m = 1$：`numBlocks = min(CeilDiv(batchCount, kThreadsPerBlock), aivCoreNum)`，`activeSlots = min(batchCount, numBlocks * kThreadsPerBlock)`；
  - 当 $m \ge 2$：`numBlocks = min(CeilDiv(wsSlots, kThreadsPerBlock), aivCoreNum)`，`activeSlots = min(wsSlots, numBlocks * kThreadsPerBlock)`。
  - 每个 AIV Block 发射 `kThreadsPerBlock = 32` 个 SIMT 线程，总活跃线程数 `activeSlots` 满足 `activeSlots <= wsSlots`，因此工作区下标 `i * activeSlots + slot` 严格落在 `[0, m * wsSlots) <= [0, segElems)` 之内，且每个 Warp 内 `slot` 连续，访存天然合并。
- **Tiling 结构体（`CgpsvInterleavedBatchTilingData`）**：
  ```cpp
  struct CgpsvInterleavedBatchTilingData {
      int32_t m;            // 方程阶数 (>= 1)
      int32_t batchCount;   // 总批次数 (>= 1)
      int32_t activeSlots;  // 本次发射总活跃槽位数 (= min(wsSlots, numBlocks * 32))
      int32_t reserved;     // 8 字节对齐填充
      int64_t wsStride;     // 单个 R 对角线分段步长（单位：complex64 元素数 = segElems）
  };
  ```
- **零 `memset` 正确性说明**：无需在发射前对 `pBuffer` 执行 `aclrtMemsetAsync`。原因为：
  - $m = 2$ 时仅写入 `wsD/wsDU/wsDW` 第 `0, 1` 行，回代仅读取 `wsD[0..1]` 与 `wsDU[0]`；
  - $m \ge 3$ 时前向主循环对所有 $i \in [2, m-1]$ 必向 `wsD/wsDU/wsDW/wsD4/wsD5` 的第 `i-2` 行（即 $0 \dots m-3$）写入有效值，尾部写入第 `m-2, m-1` 行的 `wsD/wsDU/wsDW`；而回代阶段对 `wsD4` 仅访问行 $0 \dots m-4$、对 `wsD5` 仅访问行 $0 \dots m-5$，所有被读位置 100% 在读前被同一线程同批次覆盖写过。
- **异步错误传播与并发 Stream 约束**：
  - 沿用 `ops-sparse` 经评审确认的 **clear-then-launch-then-peek** 范式：Kernel 发射前调用 `(void)aclrtGetLastError(ACL_RT_THREAD_LEVEL)` 清除线程历史粘滞错误，异步发射后立即通过 `aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL)` 捕获入队期错误并映射为 `ACL_SPARSE_STATUS_EXECUTION_FAILED`，不调用任何 `aclrtSynchronizeDevice` 或 `aclrtSynchronizeStream`。
  - **并发 Stream 约束**：算子内部无全局可变静态状态，支持同进程多 `stream` 并发调用，前提是各并发调用使用**互不重叠的 `x` 与 `pBuffer`**（只读系数数组在无写竞争时允许共享）；同一 `stream` 内的连续调用由硬件流序保序，若调用方希望重复执行同一输入，须在调用前于该 `stream` 上还原 `x` 的原始 RHS 内容。

---

#### Kernel 侧设计（Ascend 950 `DAV_3510` SIMT）

##### 1. 架构选型依据：为何选用 950 SIMT 而非 SIMD Vector

在昇腾 950（`DAV_3510` / `arch35`）架构上，AIV 核同时具备传统 SIMD Vector 引擎与新增的 SIMT 标量线程阵列（每 AIV 含 4 个 Warp 调度器、32 线程/Warp、128 KB Register File 及最大 128 KB SIMT DCache）。针对交错批量五对角 QR 求解，本设计选定 **纯 AIV SIMT（`KERNEL_TYPE_AIV_ONLY` + `__simt_vf__` + `asc_vf_call`）** 方案，原因如下：

1. **交错布局与 Warp 合并访存天然对齐**：每个线程负责 1 个批次 `myBatch`，Warp 内 32 个相邻线程同时访问同一行 `i` 的连续 32 个 `complex64` 元素（`32 × 8 B = 256 B`），无论读取输入 `ds..dw`、原地读写 `x`，还是读写槽位工作区 `ws[i * activeSlots + slot]`，均可触发高效的合并缓存行事务，彻底避免跨行步长访存碎片。
2. **行间严格串行依赖与复数分支控制**：沿行维度 $i = 0 \to m - 1$ 的 Givens 旋转存在强循环携带依赖，且复数 `clartg` 缩放与 Smith 除法包含条件分支（零范数、$|v_r| \ge |v_i|$ 分支、指数提取）；SIMT 单线程以原生标量指令与每线程独立寄存器执行，较 SIMD Vector 拼接掩码/向量搬运控制开销更低且代码更简洁。
3. **128 KB Register File 实现双行滑窗零溢出**：在 `__launch_bounds__(32)` 下，每线程最多可分配 127 个 32 位寄存器；本算子核心循环状态（双行 `RowState r_p2, r_p1` 计 24 个 FP32 寄存器 + 当前行 6 个复数计 12 个寄存器 + Givens 临时量约 12 个寄存器 + 指针与索引约 20 个寄存器，合计约 **68~80 个 32 位寄存器**）完全常驻寄存器，无栈溢出（Local Spill）。
4. **128 KB SIMT DCache + 96 MiB L2 有界工作区**：每批次前向写出的工作区在立即进入的回代阶段以逆序（LIFO）重读，天然具有极高时间局部性；对于所有 $m \le 2.5 \times 10^6$ 场景，活跃工作区严格落在 950PR 的 112 MiB L2 之内，中小 $m$（如 `m <= 512`）甚至可大量命中 128 KB 片上 SIMT DCache，大幅降低 HBM 读写流量。
5. **零核间同步**：各批次彼此独立，不同 AIV 核与不同 Warp 间零通信、零原子操作、零跨核同步开销。

##### 2. SIMT Kernel 执行与数据流

```mermaid
flowchart TD
    KEntry["__global__ cgpsv_interleaved_batch_kernel (KERNEL_TYPE_AIV_ONLY)"] --> KInit["Launcher::Init 解析 GM 指针与 TilingData"]
    KInit --> VFCall["asc_vf_call 启动 CgpsvSimtCompute (dim3 = 32 线程/Block)"]
    VFCall --> SlotId["计算 slot = blockIdx.x * 32 + threadIdx.x"]
    SlotId --> SlotGuard{"slot < activeSlots?"}
    SlotGuard -- "否" --> KExit["线程退出"]
    SlotGuard -- "是" --> SetupWs["按 wsStride 切分 wsD, wsDU, wsDW, wsD4, wsD5 基址"]
    SetupWs --> GridLoop["网格步长循环: myBatch = slot; myBatch < batchCount; myBatch += activeSlots"]
    GridLoop --> BranchM{"判定阶数 m"}
    BranchM -- "m == 1" --> PathM1["读取 d[myBatch], x[myBatch]; 执行 Smith 复数除法并原地写回 x"]
    BranchM -- "m == 2" --> PathM2["读取行 0/1; 执行 1 次复数 Givens 消去 dl[1]; 执行 2 行 Smith 回代并写回 x"]
    BranchM -- "m >= 3" --> Row1["加载行 0/1; 单次复数 Givens 消去 dl[1]; 初始化寄存器双行窗口 r_p2, r_p1"]
    Row1 --> FwdLoop["前向循环 i = 2 .. m-1"]
    FwdLoop --> Step1["Step 1: 复数 Givens(r_p2.d, ds_i) 消去 ds_i; 定型写入 ws*[i-2, slot] 与 x[i-2, myBatch]"]
    Step1 --> Step2["Step 2: 复数 Givens(r_p1.d, dl_i) 消去 dl_i; 寄存器滑窗更新 r_p2, r_p1"]
    Step2 --> FwdNext{"i + 1 < m?"}
    FwdNext -- "是" --> FwdLoop
    FwdNext -- "否" --> FlushTail["落盘最终两行 m-2, m-1 至 wsD/wsDU/wsDW 与 x"]
    FlushTail --> BackSub["逆序回代 i = m-1 .. 0: 4 元移位寄存器 + Smith 复数除法原地写回 x"]
    PathM1 --> NextBatch["myBatch += activeSlots"]
    PathM2 --> NextBatch
    BackSub --> NextBatch
    NextBatch --> LoopCond{"myBatch < batchCount?"}
    LoopCond -- "是" --> BranchM
    LoopCond -- "否" --> KExit
```

##### 3. 核心数值子算法流程（缩放复数 Givens 与 Smith 复数除法）

```mermaid
flowchart LR
    subgraph Givens["Scale-Safe Complex Givens (clartg)"]
        GIn["输入复数 pivot a, target f"] --> GScale["计算 sigma = max(|a.re|, |a.im|, |f.re|, |f.im|)"]
        GScale --> GZero{"sigma == 0?"}
        GZero -- "是" --> GId["恒等旋转: c = 1, s = (0,0), r = (0,0)"]
        GZero -- "否" --> GFin{"isfinite(sigma)?"}
        GFin -- "否" --> GInfNan["按 IEEE-754 传播 NaN/Inf 旋转量"]
        GFin -- "是" --> GExp["提取 FP32 指数 e; 位构造 2 的幂次 scaleUp / scaleDown"]
        GExp --> GNorm["缩放后计算 |a_s| 与 rho_s = hypot(|a_s|, |f_s|)"]
        GNorm --> GAz{"|a_s| == 0?"}
        GAz -- "是" --> GC0["c = 0, s = conj(f_s)/rho_s, r = (scaleDown*rho_s, 0)"]
        GAz -- "否" --> GGen["alpha = a_s/|a_s|, c = |a_s|/rho_s, s = alpha*conj(f_s)/rho_s, r = alpha*(scaleDown*rho_s)"]
    end
    subgraph Smith["Smith 复数除法 u / v"]
        SIn["输入复数 u, v"] --> SBranch{"|v.re| >= |v.im|?"}
        SBranch -- "是" --> SGe["t = v.im / v.re; q = v.re + v.im * t; z = ((u.re + u.im*t)/q, (u.im - u.re*t)/q)"]
        SBranch -- "否" --> SLt["t = v.re / v.im; q = v.im + v.re * t; z = ((u.re*t + u.im)/q, (u.im*t - u.re)/q)"]
    end
```

##### 4. 关键实现与优化细节

1. **特化边界路径**：
   - `m == 1`：单次加载 `d[myBatch]` 与 `x[myBatch]`，直接执行 Smith 复数除法写回 `x`，完全跳过工作区指针计算。
   - `m == 2`：寄存器完成单次复数 Givens 旋转后，无需经过全局工作区即可在寄存器内直接完成 2 行回代并原地写回 `x[0], x[1]`（尽管 `m == 2` 仍遵守契约检查 `pBuffer` 对齐与非空，但 Kernel 寄存器直算进一步减少 GM 访存）。
   - `m >= 3`：采用双行滑窗结构体 `ComplexRowState { C64 d, du, dw, d4, d5, b; }`，使 Step 2 的全部读写保留在寄存器内，仅在 Step 1 定型行 `i-2` 时写一次工作区与 `x`。
2. **工作区索引与步长**：
   - 工作区 5 个分段按 `wsStride = segElems` 依次排布：`wsD = ws`，`wsDU = ws + wsStride`，`wsDW = ws + 2*wsStride`，`wsD4 = ws + 3*wsStride`，`wsD5 = ws + 4*wsStride`。
   - 单个分段内第 `row` 行、第 `slot` 槽位地址为 `row * activeSlots + slot`（均采用 `int64_t` 运算防乘法溢出）。当 `activeSlots` 为 32 的倍数时，每行自然按 256 字节对齐，Warp 访存零跨行裂变。
3. **特殊值、只读保护与批次隔离**：
   - 只读系数指针 `ds, dl, d, du, dw` 在设备侧均以 `__gm__ const float2 *`（或 `const aclsparseComplex64 *`）声明，Kernel 中绝不对系数指针产生任何写操作，从编译期与访存路径双重保障五个系数数组逐位不变。
   - `signed_zero`、`nan_rhs`、`inf_rhs` 与 `singular` 用例通过无奇异钳制、按批次完全独立的线程逻辑执行，确保坏批次产生的 `Inf/NaN` 不会跨越 `myBatch` 边界传播至同调用中其他健康批次。
4. **后续调优预留**：
   - 默认每 Block 发射 `kThreadsPerBlock = 32` 线程以最小化寄存器压力；实现阶段在 950PR 上机采集 Profiler 数据后，若观测到小批量或中等批量下 Warp 级访存延迟隐藏不足，可在不改动工作区上界与接口契约的前提下，评估将 `kThreadsPerBlock` 调优至 `64` 或 `128`（确认寄存器零 Spill）及优化 `complex64` 的 `float2` 64 位向量化单指令加载/存储（`ld.global.v2.f32` / `st.global.v2.f32`）。

---

#### 复杂度、访存量与内存双路线分析

1. **计算复杂度**：每行执行 2 次复数 Givens 旋转（Step 1 含 5 对复数更新、Step 2 含 4 对复数更新）及回代阶段 4 次复数乘加 + 1 次 Smith 复数除法，总计每行每批次约 **240~280 次 FP32 算术运算**，时间复杂度 $O(m \cdot \mathrm{batchCount})$，空间复杂度 $O(m \cdot \mathrm{wsSlots})$。
2. **访存量与带宽估算**：
   - HBM 必经输入输出读写：读 5 条系数（$40\text{ B/elem}$）+ 读原始 RHS（$8\text{ B/elem}$）+ 写最终解（$8\text{ B/elem}$），逻辑必经 I/O 为 $56\text{ B/elem}$（若含前向写回 $b'$ 再回代读回，则 `x` 额外访问 1 次读写，约 $72\text{ B/elem}$）。
   - 工作区读写（前向写 5 条 $R$ 对角线 $40\text{ B/elem}$ + 回代读 5 条 $R$ 对角线 $40\text{ B/elem}$ = $80\text{ B/elem}$）：由于 `wsBytes <= 96 MiB < 112 MiB`（950PR L2 容量），该 $80\text{ B/elem}$ 流量在 $m \le 2.5 \times 10^6$ 时可高度驻留片上 L2，极大减轻 HBM 带宽压力。
3. **性能达标分析**：
   - 分析任务书附件 `gpu_performance_cgpsvInterLeavedBatch.csv` 中的 203 条 GPU 基准耗时可见，GPU 耗时随 $m$ 呈近似线性增长（`P-001 (4096, 32)` 为 `3118.06 µs`，约 `0.76 µs/行`；`P-002 (16384, 8)` 为 `12612.16 µs`，约 `0.77 µs/行`；`P-003 (1024, 256)` 为 `818.58 µs`，约 `0.80 µs/行`），说明对标 cuSPARSE 同样采用按批次并行的行间串行 QR 执行模式。
   - 任务书要求逐例 `GPU Kernel / NPU Kernel >= 0.3`（等价于 NPU 每行耗时不超过约 `2.5 µs`）。昇腾 950PR AIV 频率约 1.65 GHz，每行约 260 次 FP32 标量运算叠加 L2 命中访存在单线程流水下预期具备充足裕度达成 `>= 0.3×` 门槛（具体性能数值须以 950PR 上机采集为准）。
4. **内存双路线同时满足分析**：
   - 对于常规 203 条性能用例：最大 `wsBytes = 10.00 MiB`，低于 `max(16 MiB, 1.5 × GPU extra)` 下限 `16 MiB`。
   - 对于 `I/O > 500 MiB` 内存专项规模 `MEM-001 (m = 4096, batchCount = 4096)`（物理 I/O `768.00 MiB`）：
     - **路线 1 验证预测**：按附件 203 例中 GPU 标杆额外分配规律（`64 B/elem`）推算，该规模下 GPU 额外分配约为 `1024 MiB`、总峰值约为 `1792 MiB`（正式验收以 GPU `--memory-only` 实际采集为准）；本设计工作区仅 `95.00 MiB`（即使计入评测封装所需的单份 RHS 备份 `128 MiB`，额外峰值约 `223 MiB`，总峰值约 `991 MiB`，具备充足裕度满足 `<= 1.5×` 约束）。
     - **路线 2 验证预测**：本设计工作区上界为 `95.00 MiB <= 112 MiB`（`117,440,512 B`），且不大于 `ACL_DEV_ATTR_L2_CACHE_SIZE` 实查值；配合后续在 950PR 上记录的 L2 命中与无额外内部 HBM 分配追踪日志，可同时提供路线 2 证据。

---

### 支持硬件

| 硬件系列 | 芯片型号 | 架构代号（`NpuArch`） | 目录/编译分支 | 角色与支持方式 |
|---|---|---|---|---|
| Atlas A5 推理 | Ascend 950PR | `DAV_3510` | `arch35`（`dav-c310`） | 正常运行与**正式验收平台**（参考设备 L2 = 112 MiB = `117,440,512 B`，运行时动态查询 AIV 核数与 `ACL_DEV_ATTR_L2_CACHE_SIZE`） |
| Atlas A5 训练/推理 | Ascend 950DT | `DAV_3510` | `arch35`（`dav-c310`） | 正常运行支持（动态适配 56/64/72 AIV 核数与设备 L2 容量，无需重新硬编码） |
| 其他非 950 架构 | 如 Ascend 910B 等 | `DAV_2201` 等 | `unsupported` 兜底 | 非本任务支持硬件，调用明确返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`（见 Q04） |

---

### 算子约束限制

1. **算法与数据类型限制**：仅支持 `algo = 0`（无选主元带状 QR）和 `complex64`；不支持其他算法、实数/双精度/混合精度、转置、非交错布局、变长批次及多 RHS。
2. **输入端点零前提**：调用方须保证越界对角分量（`ds[0..1,*]`、`dl[0,*]`、`du[m-1,*]`、`dw[m-2..m-1,*]`）置零；若未置零，端点处残留值可能被忽略或引起非预期结果（验收测试显式验证合法端点输入）。
3. **良态矩阵与奇异语义**：普通精度验收仅适用于非奇异、适于 QR 求解的复数五对角矩阵；奇异、近奇异或含 `NaN/Inf` 输入不应用奇异保护阈值强行替换，结果遵循 IEEE-754 传播语义且按专项诊断记录。
4. **内存对齐与重叠限制**：当 `m > 1` 时，`pBuffer` 必须 128 字节对齐且容量不小于 `_bufferSizeExt` 查询值；`x` 与系数数组及 `pBuffer` 间不得存在重叠别名。
5. **裸指针容量边界**：C 底层接口无法检测调用方实际分配的设备缓冲区长度是否小于 `m * batchCount * 8` 或查询工作区大小，缓冲区容量与生命周期由上层封装保证。
6. **异步与原地覆写约束**：算子在 `handle` 绑定 `stream` 上异步执行且不执行设备全局同步；调用方在 Kernel 执行完成前不得释放输入、输出或 `pBuffer`，且重复基准测试时必须在每次求解前还原原始 RHS。

---

## 可维可测分析

### 验收标准汇总

| 验收维度 | 正式验收口径与判定标准 |
|---|---|
| 软硬件环境 | 950PR 与 950DT 均可正常运行；功能、精度、性能、内存全部在 **950PR** 上正式验收，记录芯片型号、驱动、固件、CANN、编译器、OS、Python、PyTorch、`torch_npu`、ATK 版本与 wheel 信息、`ops-sparse` commit 及 `ACL_DEV_ATTR_L2_CACHE_SIZE` 原始字节数 |
| 精度标准 | 独立 CPU `complex128` QR Golden 为唯一参考；对 `complex64` 实部与虚部分别按 `float32` 混合容差验收：`atol = rtol = 2^-13`，逐点通过率 `>= 0.99`，最大有限绝对误差 `<= max(1e-2, 32 * ULP(g_low))`；实/虚任一分量失败则整例失败；原始五条系数数组逐位不变；附加记录 `complex128` 残差 $\lVert A x - \mathrm{rhs}_0 \rVert_\infty$ 与归一化后向误差；特殊值与奇异用例按专项规则单独统计 |
| 性能标准 | 203 条冻结性能用例（`test_cases/official_performance.json`，GPU/NPU 校验同一文件与输入 SHA256），逐例满足 `GPU solve Kernel 中位数 / NPU solve Kernel 中位数 >= 0.3`；至少 10 次预热 + 至少 30 次有效采样取中位数；Kernel 为主验收口径，Event 为参考口径；数据生成/传输、workspace 查询与分配、RHS 重置均排除在计时范围外 |
| 内存标准 | 全规模记录输入就绪基线、总峰值与额外峰值（覆盖框架与原生分配，不单靠 Torch 分配器）；额外峰值 `<= max(16 MiB, 1.5 × GPU 额外峰值)`；当物理 I/O `> 500 MiB`（`524,288,000 B`）时满足路线 1（NPU 总峰 `<= 1.5 × GPU 总峰`）或路线 2（工作区 `<= min(112 MiB, 实查 L2)` 且附片上使用证据） |

### 正式代表用例与测试规模规划

#### 1. 精度代表场景（`ACC-001` ~ `ACC-003`）与 ATK 套件构成

官方 ATK 精度套件包含固定 200 例（`test_cases/accuracy_fixed_200.json`，种子 `1240`：160 例常规对角占优 + 32 例特殊值含 `8 signed_zero`、`8 nan_rhs`、`8 inf_rhs`、`8 singular` + 8 例非法参数 `algo = -1`）与现场随机生成 800 例（`test_cases/accuracy.yaml`，均匀与正态分布各 50%，实虚部均匀采样 `[-5, 5]`、正态均值 `[-5, 5]` / 标准差 `[0.1, 2]`），规模覆盖 `m ∈ {1, 3, 7, 16, 31, 63, 127, 128, 257, 1023}` 与 `batchCount ∈ {1, 2, 3, 8, 16, 17, 32, 64}`：

| 用例编号 | 规模 `(m, batchCount)` | 构造特征与验收重点 |
|---|---|---|
| `ACC-001` | `(7, 3)` | 小规模非对称五对角，五条对角均含非零实虚分量且满足端点零约束；核对交错地址、端点处理、解精度与系数只读 |
| `ACC-002` | `(1023, 16)` | 长系统多组交错、复数严格对角占优、每组系数不同；按收窄后 RHS 重算 `complex128` QR Golden，核对非 2 幂阶数与批间无串扰 |
| `ACC-003` | `(257, 64)` | 高批量与混合大小尺度复数邻对角，非均匀已知解；核对 QR 残差、逐组误差及还原 RHS 后重复调用一致性 |

#### 2. 性能代表用例（`P-001` ~ `P-003`）与 203 例分布

203 条冻结性能用例覆盖 55 组 `(m, batchCount)` 组合（`m ∈ {31, 63, 127, 257, 511, 1024, 2048, 4096, 16384}`，`batchCount ∈ {1, 2, 3, 8, 17, 32, 64, 256}`），末尾 3 条为代表用例（基准耗时引自任务书及附件 GPU 标杆 CSV）：

| 用例编号 | `case_index` | `(m, batchCount)` | 典型场景 | GPU 标杆 Kernel / Event 中位数（µs） | NPU 0.3× 达标上限（µs） |
|---|---:|---|---|---:|---:|
| `P-001` | 200 | `(4096, 32)` | 中长五对角系统、适中批量 | `3118.0585` / `3133.7919` | `<= 10393.53` |
| `P-002` | 201 | `(16384, 8)` | 长系统、小批量 | `12612.1560` / `12630.8002` | `<= 42040.52` |
| `P-003` | 202 | `(1024, 256)` | 中等系统、高批量 | `818.5750` / `833.6640` | `<= 2728.58` |

#### 3. 内存专项大规模用例（`> 500 MiB`）

任务书 `acceptance_common/banded.py` 定义的 `--memory-only` 专项用例 `MEM-001` 为 `(m = 4096, batchCount = 4096)`，物理输入输出总量为 $6 \times 4096 \times 4096 \times 8\text{ B} = 805{,}306{,}368\text{ B} = 768.00\text{ MiB} > 500\text{ MiB}$。

### 精度测试设计

1. **最小 Kernel 冒烟与复数算术单元测试（C++ GTest）**：
   - 验证 `aclsparseComplex64` 的 `sizeof == 8`、`alignof == 4` 及实虚偏移 `0 / 4`；
   - 验证双 FP32 交错读写、尺度跨 $10^{-35} \sim 10^{35}$ 的防溢出复数 Givens 旋转与 Smith 复数除法精度；
   - 验证 `m = 1, 2, 3`、`batchCount = 1` 边界，核对原 RHS 缓冲地址读回解与系数只读（逐位 memcmp）。
2. **异常路径与并发健壮性测试（C++ GTest）**：
   - 覆盖空 `handle`、伪造签名句柄、设备不匹配句柄、`algo = -1 / 1 / 2 / 99`、`m <= 0`、`batchCount <= 0`、溢出尺寸（如 `m = 100000, batchCount = 100000` 触发校验边界）、空数据指针、`pBuffer` 为空或未按 128B 对齐（如 `+4B/+64B` 偏移）、`x`/`pBuffer` 与系数重叠别名、异步错误传播；
   - 覆盖同 `stream` 连续多次求解（每次调用前显式还原相同 RHS，校验结果不依赖历史解）与多 `stream` 并发隔离（独立缓冲区并发执行，核对各 `stream` 结果与单 `stream` 逐位一致）。
3. **官方 ATK 全量精度流程（200 固定 + 800 随机）**：
   - 使用发布仓同一版本 ATK wheel 依次执行 `atk case` 与 `atk task`，接入 `DECEMBER_NPU_ADAPTER` 桥接 `libops_sparse.so`；
   - 逐例比对 950PR 输出与独立 CPU `complex128` QR Golden，输出混合容差通过率、最大有限绝对误差、`complex128` 残差、归一化后向误差、系数只读校验、保护区未篡改检查及特殊值（`signed_zero`、`nan_rhs`、`inf_rhs`、`singular`）专项诊断明细。

### 性能测试设计

1. **冻结清单与指纹一致性**：通过 `test_cases/acceptance_common/perf.py --backend npu` 读取 `test_cases/official_performance.json`，逐例核对 `case_file_sha256` 与 `input_sha256` 与 GPU 标杆完全一致。
2. **计时隔离与采样配置**：采用 `--warmup 10 --repeat 50`（满足 `>= 10` 预热与 `>= 30` 采样）；每次采样前于计时范围外还原 RHS 并同步，仅在 `record_function` 与 `Event` 窗口内执行单次 `aclsparseCgpsvInterleavedBatch` 求解调用；导出原始 Chrome Trace 与 Kernel 明细。
3. **自动化对比判定**：调用 `evaluate.py` 对齐 GPU 与 NPU 两端 203 条 `solve` 阶段 `kernel_median_us`，确认 203/203 全部处于 `kernel` 有效状态且逐例倍率 `>= 0.3`，同时保留 Event 倍率作为参考并归档原始 Profiler 文件。

### 内存测试设计

1. **全量与大规模采集**：在 203 条性能用例采集独立子进程内存快照的基础上，额外执行 `--memory-only` 运行 `MEM-001 (4096, 4096)`（`768 MiB > 500 MiB`）。
2. **原生分配覆盖**：除 `torch.npu` 分配器统计外，补充设备级原生内存查询/分配跟踪（`aclrtGetMemInfo` 或 CANN 内存/分配器追踪工具），精确记录“输入就绪基线”、“全过程真实峰值”与“额外峰值”，避免仅依赖框架分配器遗漏原生工作区或驱动分配。
3. **L2 实查与双路线证据**：调用 `aclrtGetDeviceAttr(..., ACL_DEV_ATTR_L2_CACHE_SIZE, ...)` 记录实际 950PR 设备 L2 原始字节数，连同 `wsBytes <= 95.00 MiB <= L2` 的理论推导、零内部隐式 `aclrtMalloc` 代码证据及 Profiler L2 缓存访问统计一并归档至 `4.1/4.2` 内存自验证交付件。

### 兼容性分析

1. **公共头文件与 ABI 兼容性**：遵循 `cann_ops_sparse.h` 既有 C 导出约定（`extern "C"`）与 `aclsparseComplex` 8 字节布局，通过 Q01 确认的复用策略确保与 `aclsparseCgtsv2` 等既有复数算子类型体系兼容，不在私有测试头中伪造接口声明。
2. **与现有算子共存性**：保留 `sparse/gpsv_interleaved_batch/arch35/` 中全部 FP32 `aclsparseSgpsvInterleavedBatch` 源码与测试逻辑不变，新增 `cgpsv_*` 独立编译单元与测试套件，避免引入回归风险。
3. **跨平台与跨 SKU 兼容性**：通过顶层 API + `arch35/` + `unsupported` 兜底结构，确保非 950 构建可正常编译链接并在运行时安全返回 `ACL_SPARSE_STATUS_NOT_SUPPORTED`；在 950PR 与 950DT 间通过运行时核数与 L2 查询自适应调度，无需针对子型号重新编译。
