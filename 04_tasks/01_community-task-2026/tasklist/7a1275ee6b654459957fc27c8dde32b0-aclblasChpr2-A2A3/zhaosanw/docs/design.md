# aclblasChpr2（Atlas A2/A3）设计文档

# 需求背景（required）

## 需求来源

实现任务书 `aclblasChpr2_AtlasA2_A3_task_doc.md` 指定的 arch22 版本。设计章节依据 [社区任务设计模板](https://gitcode.com/cann/cann-competitions/blob/master/04_tasks/01_community-task-2026/resources/design_template.md) 组织。

## 背景介绍

Hermitian packed 秩 2 更新只保存一个三角，复数交叉项要求共轭，对角虚部须处理为零。算子复用 ops-blas 公共接口、句柄和 stream，不增加平行 API。

# 需求分析（required）

## 需求描述

支持 complex64 的上/下三角 packed AP，非零正负步长，Host/Device alpha，合法 quick return，以及规定优先级的参数错误。
精度用 CBLAS Netlib chpr2 生成 CPU golden。CANN 9.1.0 下自测一种 A2/A3 款型，性能逐条对照给定 GPU kernel 基线。

## 需求拆解

1. Host 保证参数检查顺序、指针位置处理与 stream 顺序。
2. Kernel 映射 packed 三角列并保证各核写入区域互不重叠。
3. 单位步长、通用步长、n=1 独立入口减少不必要的路径开销。
4. 普通有限输入采用 SIMD，特殊浮点输入保留复乘语义。
5. 精度 CSV 1000 条和性能 CSV 200 条均来自任务附件，补充四条接口测试。

# 详细设计（required）

## 算子分析

### 数学公式与布局

`A(i,j) += alpha*x(i)*conj(y(j)) + conj(alpha)*y(i)*conj(x(j))`。
UPPER 列首为 `j*(j+1)/2`，LOWER 列首为 `j*(2*n-j+1)/2`。
UPPER 行区间 `[0,j]`，LOWER 行区间 `[j,n)`，对角对应列内下标 j 或 0。

### 支持数据类型与形状

alpha、x、y、AP 均为 complex64。n 为 int，n≥0；向量逻辑长度 n，存储跨度 `1+(n-1)*abs(inc)`，AP 长度 `n*(n+1)/2`。跨度计算使用 64 位整数并检查字节数是否溢出 size_t。

## 算子实现

### 公共接口与参数约束

复用 `include/cann_ops_blas.h` 已有声明，不增加私有接口：

```cpp
aclblasStatus_t aclblasChpr2(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n,
    const aclblasComplex* alpha, const aclblasComplex* x, int incx,
    const aclblasComplex* y, int incy, aclblasComplex* AP);
```

`alpha` 支持 Host/Device 指针；`x`、`y`、`AP` 为 Device buffer。`AP` 原地更新，可写区域与 x/y 的可读区域不得重叠。
负步长从物理缓冲的偏移 `(n-1)*abs(inc)` 开始，逻辑下标 k 访问起点加 `k*inc`。

### 3.2.1 Host 侧设计

校验顺序为 handle 判空 → n<0 → alpha 判空 → uplo → incx/incy → n=0 返回 → x/y/AP 判空 → 存储跨度字节数溢出检查 → 读取 alpha → alpha=0 返回 → 启动 kernel。
空 handle 返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`，非法 uplo 返回 `ACLBLAS_STATUS_INVALID_ENUM`，其余参数非法返回 `ACLBLAS_STATUS_INVALID_VALUE`。
n=0 在 tensor 指针检查前返回，但必须通过 handle、n、alpha、uplo、stride 的结构校验。n=0 或 alpha=0 的合法 quick return 不启动 kernel，也不修改 AP，包含原有对角虚部。
读取 Device alpha 时复用公共标量工具，在 handle stream 上做 D2H 拷贝并同步，保证先前同 stream 写入可见。零 alpha 在 tensor 指针检查后返回。
有效输入使用 `min(n, GetAivCoreCount())` 个 block，传入 n、uplo、numBlocks、alpha 及 int64 strides。
不新增外部 workspace。API 的 kernel 在 handle stream 上启动，返回前不等待 kernel 完成。

### 3.2.2 Kernel 侧设计

| 入口 | 条件 | 处理 |
| --- | --- | --- |
| chpr2_arch22_kernel_single | n=1 | 96 字节显式局部缓冲处理唯一对角元素 |
| chpr2_arch22_kernel | incx=incy=1 且 n>1 | 编译期单位步长路径 |
| chpr2_arch22_kernel_strided | 其他有效非零步长 | 窗口 Gather、跨步 DMA 或标量装载 |

输入按最多 1024 行划分 tile。每核先构建交错复数的拆分、重排、移位索引，再加载并复用 x/y tile。
列分配按 ordinal 奇偶折返，列编号只由 block、ordinal、numBlocks 决定。每列仅由一个 block 写入，无需原子操作和核间全局同步。
每个列段从 GM 装入 AP，在 UB 计算两项更新，再显式处理对角实部和零虚部后写回。
普通有限值采用向量乘标量、Axpy、Add 和 Gather，未对齐的行起点先扩展至对齐区间，再用 Gather 截取有效输出。
输入 tile 通过减自身与归约检测非有限数；对应列段必要时走标量复乘恢复，处理 Inf/NaN 和溢出乘积。

单位步长且 n<1024 时，索引表的复数分量长度按 `ceil(2*n/64)*64` 初始化，行索引长度按 `ceil(n/64)*64` 初始化。n=248 时前者从 2112 降到 512。
本优化作用于整个 sub-tile 单位步长范围，未针对用例 ID 或随机种子分支。

### 缓冲与同步

显式 TBuf 分配：单位步长约 88,832 字节，通用步长约 121,600 字节，n=1 为 96 字节；这些是代码分配量，未作为硬件峰值实测内存指标。
MTE2→V/S、V/S→MTE3 以及复用缓冲前的 MTE3→MTE2 依赖均通过事件同步。列内 SIMD 操作按数据依赖插入向量屏障。

## 支持硬件

| 产品 | 适配与验证 |
| --- | --- |
| Atlas A2 / dav-2201 | 目标适配，本次未进行 A2 实机自测 |
| Atlas A3 / ascend910_9382 | 本次精度与性能实机自测通过 |

## 算子约束限制

不接受零步长或 INT_MIN。调用方需提供足够的 Device buffer，并在 Host 读取异步结果前同步 stream。Device alpha 的读取会同步 handle stream。
不支持广播或批处理参数。本次大 n 的实测范围至 4096，跨度上限之外的内存可用性由调用方保证。
arch35 实现及公共 API 声明保持原样。公共标量读取工具沿用仓内已有实现。

# 可维可测分析

## 精度标准/性能标准

| 验收项 | 标准 | 本次结果 |
| --- | --- | --- |
| 精度 | 实部/虚部分别 atol=rtol=2^-13，匹配率≥0.99，逐元素绝对限制 max(1e-2,32 ULP) | 1000 CSV + 4 附加测试全部通过 |
| 性能 | GPU kernel / NPU kernel 平均耗时≥0.8，warmup 5，采样 10 | 200/200 通过，2000 次原始采样 |
| 内存 | 任务书 §3.4 不涉及 | 不适用 |

最接近门限的 TC_PF_1090：NPU 均值 11.946239 µs，门限 12.392250 µs，余量约 3.60%。结果仅说明该次已归档采集，不将一次测量推断为任何负载环境下的保证。

## 兼容性分析

编译 SDK、A3 ops、关键应用运行库均为 CANN 9.1.0；Netlib BLAS 包为 3.10.0-2ubuntu1。Driver 为 26.2.rc1。
当前容器中的 CANN 9.1.0 原采集器出现设备 ID 映射问题，实际计时使用 CANN 9.2.2 安装目录下的独立 msopprof 后端。应用关键运行库逐例通过 loader trace 验证为 9.1.0，采集工具可执行文件记录 SHA256。

证据归档 SHA256：`b000b81ee0e8c1dce8385705c60b43cd01da59eab23ab8843ca2a4e9f3246045`。
1004 条精度 XML/日志、2000 次 kernel CSV、200 条运行库记录和源码/二进制指纹已在本地独立核验。

## 冻结补充自验证据

已生成独立的 `chpr2-blas-freeze-v1` 自定义 BLAS 冻结补充包，保存真实复数输入与 Netlib CBLAS golden。
精度 CSV 1000 条、性能输入 200 条共 1200 条单次精度重放通过，其中 1078 条实际更新用例分别保留实部、虚部比对记录。
对同一冻结输入完成 200 条性能采集，2000 个原始 kernel Task Duration(us) 样本重新计算全部通过；200 次性能应用和 1 次精度重放的 loader trace 均确认为 CANN 9.1.0。

冻结输入清单 SHA256：`58d47e75182b11a60c674d60e165fbbd0928b0e4d66387588f420c77b500828d`。
进展证据 ZIP：`chpr2_frozen_evidence_20261130_123321.zip`，25,567,449 字节。
进展证据 ZIP SHA256：`89d032ccd9fb82a4b3b7af7181728e7d9c76d471d6d5389996873cd62d0465cc`。
以上 ZIP 内证据已在本地独立复核。该轮 TC_PF_1090 的均值为 11.8882377 µs，门限为 12.39225 µs，余量约 4.07%；它与前文原二进制归档的测量分别记录。

全量冻结数据共 6000 个数据文件，16,836,570,992 字节，已在自测服务器生成。
进展 ZIP 含完整清单及两轮各 10 条真实冻结样本，未包含约 15.68 GiB 全量输入/golden。本地独立核对的是 ZIP 内字节、清单、重放日志和原始采样；全量数据的逐字节校验记录来自服务器收集步骤。

原版 repo-task-case-gen 没有该句柄式 BLAS C 接口的后端；本补充包并非原版工具产物，也未声明兼容原版 repo-task-atk-accept。
自定义格式保持 `UNCONFIRMED_CUSTOM_SUPPLEMENT`，任务方仍需确认其符合性及全量数据交付渠道。正式验收另行按任务书提交报告、代码 commit 及完整交付材料。
