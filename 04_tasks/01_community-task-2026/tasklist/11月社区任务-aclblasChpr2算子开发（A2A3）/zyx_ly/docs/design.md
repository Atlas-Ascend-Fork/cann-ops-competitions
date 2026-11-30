# aclblasChpr2（Atlas A2/A3 arch22）算子设计

## 需求背景

### 需求来源

本设计对应 CANN 社区任务“11月社区任务-aclblasChpr2算子开发（A2A3）”，依据任务书 `aclblasChpr2_AtlasA2_A3_task_doc.md`。目标是在 `cann/ops-blas` 中补齐 Atlas A2/A3（arch22）上的复数 Hermitian packed rank-2 更新实现。开发分支基于 ops-blas `master`，基线 commit 为 `dac88a5db29e0c5d5ee1271ccb0c05fb52fa083c`。

复用 `include/cann_ops_blas.h` 已有的公共接口声明，不新增私有 API。实现位于 `blas/spr2/arch22/`，测试位于 `test/spr2/chpr2/arch22/`。接口行为和验收边界以本任务书为准，Netlib BLAS 3.10.0 `cblas_chpr2(CblasColMajor)` 用作精度参考。

### 背景介绍

`aclblasChpr2` 对列主序 Hermitian 矩阵执行原地秩-2 更新。矩阵只保存指定的上三角或下三角，适合 BLAS Level-2 的 packed 存储场景；未存储的另一半由 Hermitian 共轭对称性隐含表示。

## 需求分析

### 需求描述

在 Atlas A2/A3 的 arch22 上使用 Ascend C 实现 `aclblasChpr2`，支持 complex64、`ACLBLAS_UPPER`/`ACLBLAS_LOWER`、正负非零向量步长、Host/Device alpha，以及 handle 绑定的 stream。对角虚部不参与正常更新且输出为零。`n=0` 在结构参数通过后直接成功返回，不读取张量指针、不启动 kernel；`alpha=0` 在张量指针检查后保持 AP 不变。

接口签名：

```cpp
aclblasStatus_t aclblasChpr2(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n,
    const aclblasComplex* alpha,
    const aclblasComplex* x, int incx,
    const aclblasComplex* y, int incy,
    aclblasComplex* AP);
```

计算为：

```text
AP := AP + alpha * x * y^H + conj(alpha) * y * x^H
```

`x`、`y` 的逻辑长度为 `n`，步长以复数元素计；`AP` 为长度 `n*(n+1)/2` 的列主序压缩三角数组。接口不支持广播或 AP 任意步长视图。调用者需保证 AP 与 x/y 的访问区域不发生有害重叠。

### 需求拆解

1. 按任务书 §2.5 顺序校验 handle、n、alpha 指针、uplo、incx/incy；结构参数合法后才处理 `n=0` quick return。
2. `n>0` 时校验 x/y/AP 指针；alpha 为 Host 指针时直接读取，为 Device 指针时按 handle stream 读回 Host 后判零。
3. 对非零 alpha 的正常路径更新指定 packed 三角；支持正负步长并在对角位置清零虚部。
4. kernel 在 handle 绑定的 stream 上异步执行；非法参数按 ops-blas 状态码返回。
5. 以任务书 §3.2 的实部、虚部分量精度规则和 §3.3 的 kernel-to-kernel 性能门槛验收。

## 详细设计

### 算子分析

#### 数学公式与 packed 索引

令复数 `alpha = ar + i*ai`，`x`、`y` 为复数向量。只更新选定三角区域中的 `A(i,j)`。上三角列 `j` 的 packed 基址为 `j*(j+1)/2`；下三角列 `j` 的 packed 基址为 `j*(2*n-j+1)/2`，列内再按对应存储行偏移访问。矩阵下标和 byte span 在 Host 侧以 64 位中间值计算，避免整数乘法溢出。

`inc > 0` 时逻辑元素 `k` 位于物理元素 `k*inc`；`inc < 0` 时从反向物理端开始，即 `(n-1-k)*abs(inc)`。`inc=0` 和 `INT_MIN` 非法。正常更新对角线只保留实部并写入 `0.0f` 虚部。

#### 数据类型和形状

- 数据类型：`aclblasComplex`，complex64（两个 float32 分量）。
- AP：列主序 packed 上三角或下三角，逻辑长度 `n*(n+1)/2`。
- x/y：长度 `n` 的逻辑向量；物理步长由 `incx`、`incy` 给出，可正可负。
- 额外 workspace：无独立 Device workspace；kernel 使用每个 AIV 的 UB 暂存和索引表。

### 算子实现

#### Host 侧

入口先检查空 handle，再依次检查 `n<0`、alpha 指针、uplo、incx/incy（非零且不为 `INT_MIN`）。uplo 非法返回 `ACLBLAS_STATUS_INVALID_ENUM`，其它对应非法值按任务书返回 `ACLBLAS_STATUS_INVALID_VALUE`。上述结构检查通过后，`n=0` 返回成功，不读取 alpha 的值或 x/y/AP，也不启动 kernel。

`n>0` 时先检查 x/y/AP 非空，再从 Host 或 Device 读取 alpha。alpha 为零时直接成功返回并保持 AP 不变。正常 launch 路径再检查 x/y/AP 的元素字节长度是否可由 `size_t` 表示，随后构造 tiling，并在 `handle->stream` 上异步启动 kernel。Device alpha 使用同一 stream 读回 Host 后才进行 quick-return 判定；该路径会产生额外的标量传输和同步开销。

Host 按 `min(n, AIV核数)` 设置 block 数，tiling 传递 n、uplo、block 数、alpha 的实虚部和两个步长。kernel launch 错误映射为 `ACLBLAS_STATUS_EXECUTION_FAILED`。

#### Ascend C kernel 侧

kernel 在 AIV 上执行，按列块和行方向 tile 处理 packed 三角区域。列以 zigzag 轮转方式分配给 block，使递增的列长度在相邻轮次反向分摊；每个 tile 载入对应 x/y 向量段至 UB，执行复数更新，再读改写 AP 中连续的列段。索引和 packed 基址采用 64 位计算；对角元素单独遵守 Hermitian 实部语义。

向量 tile 大小和 UB 临时区固定在 arch22 实现中。步长为 1 时直接读取连续数据；其它步长先判断连续窗口是否覆盖当前 tile。对正步长且窗口跨度过大的 tile，在 descriptor 满足当前 arch22 字段范围时使用多块 `DataCopyPad`，再用 `Gather` 将按 32 字节 slot 对齐的 UB 数据收紧为复数分量序列；不满足 descriptor 条件或为负步长时走通用搬运路径。这样避免对每个宽正步长元素分别发起 DMA，同时保留任意合法步长的通用语义。

多块搬运描述符的字段限制和 overload 以本次实机工具链 CANN 9.2.0 的 Ascend C 头文件为准；未据此推断 CANN 9.1.0 的兼容性。性能计时仅统计 msprof 的 `Task Duration(us)`，不把 Host 标量读回或端到端调用时间混入 kernel 基线比较。

## 支持硬件

| 系列 | 架构 | 支持情况 |
| --- | --- | --- |
| Atlas A2 | arch22 | 设计目标；本轮实测 Atlas 800T A2 / Ascend910B3 / NPU 0 |
| Atlas A3 | arch22 | 设计目标；本轮未实测 |

任务书指定 CANN 9.1.0；服务器无可用 9.1.0 镜像或安装包。本轮在 CANN 9.2.0 上编译与实测，因此 9.1.0 兼容性未验证。

## 算子约束限制

- AP 为列主序 packed 三角数组，不支持广播或 AP 任意 stride。
- `incx`、`incy` 必须非零且不得为 `INT_MIN`；负步长按反向遍历语义访问。
- `n=0` 的结构参数仍需校验；通过后不访问向量/矩阵数据且不启动 kernel。
- `alpha=0` 需先通过 x/y/AP 非空校验，之后保持 AP 原样。
- 只更新指定三角区域；正常更新时对角虚部写零。
- Device alpha 通过 handle stream 读回后进行 Host 侧判零；适合保持接口语义，但有额外同步成本。
- 调用方负责保证 AP 与 x/y 不重叠且指针实际分配长度满足接口要求。

## 可维可测分析

### 精度标准与实际结果

参考为 Netlib BLAS 3.10.0 `cblas_chpr2(CblasColMajor)`。实部与虚部分别按任务书 §3.2 的 FLOAT32 混合容差检查，匹配比例不低于 0.99，并检查最大绝对误差门限。

服务器 CANN 9.2.0 / Atlas 800T A2（910B3）上，任务 CSV 的 1,000 条精度/边界用例全部通过；独立验收器还执行 32 条补充边界记录，结果 1,232/1,232 PASS。GTest 为 1,235/1,235 PASS，失败和跳过均为 0。实部和虚部最大绝对误差均为 `6.103515625e-05`，最小匹配比例均为 `1.0`。这些结果不表示已经在 CANN 9.1.0 或 A3 上验证。

社区 ATK 自验包及冻结二进制 inputs/golden 未找到。当前自验包按原始任务 CSV 重建；输入按 CSV seed/fill 规则在运行时生成，golden 由留存的 Netlib CBLAS 在运行时计算。因此该包明确标为回退自验包，而非 `repo-task-case-gen` 官方产物；`test_cases` 原文件保留，并在输入来源记录中列明哈希及 README/CSV 差异。报告没有伪称收集到 NPU 执行截图。

### 性能标准与实际结果

正式性能判据为 NPU kernel 平均耗时不大于对应 GPU kernel-only `gpu_ms` 的 1.25 倍。设备为 Atlas 800T A2 / 910B3，使用 msprof `Task Duration(us)`；每例预热 5 次，随后采集 10 个有效样本并取算术平均。200/200 例均取得完整样本，198/200 达标，达标率 99%，总体平均 NPU/GPU kernel 耗时倍率为 `0.5820848012`。

未达标项：`TC_PF_1005` 为 30.892 us，对比阈值 25.9879 us（1.4859 倍）；`TC_PF_1006` 为 106.724 us，对比阈值 68.9795 us（1.9340 倍）。对宽正步长向量加载应用多块 `DataCopyPad + Gather` 后，TC_PF_1006 从 418.626 us 降至 106.724 us，仍未达标；TC_PF_1005 从 31.094 us 降至 30.892 us，收益较小且仍未达标。未以 `aclrtEvent` 结果替代正式计时。

### 内存与复测

任务书 §3.4 说明本任务不涉及内存测试，因此内存自验证报告标记为 N/A，没有报告未测量的数值。完整复测命令、逐例精度/性能数据、日志、hash 清单及 profiler 样本位于本次社区自验交付包。服务器任务根目录为 `/work/chpr2-task/results/aclblas-chpr2/2026-11-28_023531`；本机归档目录为 `D:\Codex\aclblasChpr2-community-materials-20261128`。

## 兼容性分析

公共 `aclblasChpr2` 声明及既有 arch35 实现保持不变；arch22 通过 ops-blas 现有 BLAS handle、stream、状态码和 kernel 直调模式接入。输入输出 ABI 复用 `aclblasComplex`。本轮差异限于 arch22 实现和 SPR2 README。CANN 9.1.0 与 Atlas A3 的构建/运行兼容性目前没有实测结论。

## 参考资料

1. 本社区任务书：`aclblasChpr2_AtlasA2_A3_task_doc.md`。
2. Netlib BLAS 3.10.0 `cblas_chpr2(CblasColMajor)` 与 CHPR2 参考实现。
3. ops-blas `blas/spr2/arch35/` 与已有 arch22 直调工程。
4. 本轮安装工具链 CANN 9.2.0 的 Ascend C 头文件及 Atlas 800T A2 实机验证。
