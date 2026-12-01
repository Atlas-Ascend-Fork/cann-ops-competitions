# aclblasCdgmm 算子设计文档

| 项目 | 内容 |
| --- | --- |
| 算子名 / 接口名 | aclblasCdgmm / aclblasCdgmm |
| 所属社区任务 | 11月社区任务-aclblasCdgmm算子开发（950） |
| 适配硬件 | Ascend 950PR（arch35 / DAV_3510） |
| CANN 版本 | CANN 9.1.0 |
| 工程模式 | ops-blas 仓 BLAS Kernel 直调（无 TBE Python 源码、无算子信息库、无 ACLNN 两段接口） |
| 实现落位 | `blas/dgmm/arch35/cdgmm_host.cpp`、`cdgmm_kernel.cpp`、`cdgmm_kernel.h`、`cdgmm_tiling_data.h` |
| 测试落位 | `test/dgmm/cdgmm/arch35/cdgmm_test.cpp`、`cdgmm_npu_wrapper.h`、`cdgmm_golden.h`、`cdgmm_test.csv` |
| 开发者 / 团队 | yingtguo |
| 文档状态 | 待评审 |

> 说明：本设计文档在 AI 辅助下编写，任务事实取自同一任务下已合入的设计文档（见“六、参考资料”）。本文为设计阶段文档，尚未上板实测，不含作者实测数据。

# 一、需求背景

## 1.1 需求来源

本任务来自 2026 年 11 月社区任务“11月社区任务-aclblasCdgmm算子开发（950）”（别名目录 `CANN训练营华南师范-aclblasCdgmm算子开发（950）`），交付到 ops-blas 仓，为 Ascend 950PR 补齐 COMPLEX64 对角矩阵缩放接口 aclblasCdgmm。交付物为 arch35 目录下的 host 与 kernel 源码、配套 tiling 数据结构、GTest 用例与 CSV 用例集，并同步更新产品能力表与 API 列表文档。

## 1.2 背景介绍

### 1.2.1 算子功能与算子分析

aclblasCdgmm 对列主序复数矩阵做对角缩放：LEFT 模式用长度 m 的向量 x 逐行缩放，RIGHT 模式用长度 n 的向量 x 逐列缩放。对逻辑位置 (i,j)，令 k=i、L=m（LEFT）或 k=j、L=n（RIGHT），索引映射与复数乘法为：

```text
idx(k) = k*incx                        incx > 0
       = (L-1-k)*abs(int64(incx))      incx < 0
a = A[i+j*lda]; z = x[idx(k)]
C.real = a.real*z.real - a.imag*z.imag
C.imag = a.real*z.imag + a.imag*z.real
```

输入 A、x 与输出 C 均为 COMPLEX64（实虚两路 FLOAT32 交错，8 Byte/元素），A、C 按列主序前导维 lda、ldc 访问，incx 为任意非零有符号步长。计算量为每元素 4 乘 2 加减，合计 6mn FLOPs；A 读与 C 写合计 16mn Byte，x 额外 8L Byte（完美复用）至 8mn Byte（无复用）。理想算术强度约 6mn/(16mn+8L)，属访存受限型算子，设计重点是列内连续搬运与 x 复用。

### 1.2.2 标杆算子支持的数据类型和数据格式

| 参数 | 类型与位置 | 格式与约束 |
| --- | --- | --- |
| handle | Host 句柄 | 携带有效 stream |
| mode | `aclblasSideMode_t` | `ACLBLAS_SIDE_LEFT` 或 `ACLBLAS_SIDE_RIGHT` |
| m、n | Host int | 行数、列数，均非负 |
| A | Device `const aclblasComplex*` | COMPLEX64，列主序 `A[i+j*lda]` |
| x | Device `const aclblasComplex*` | COMPLEX64，LEFT 逻辑长 m，RIGHT 逻辑长 n |
| C | Device `aclblasComplex*` | COMPLEX64，列主序 `C[i+j*ldc]` |
| lda、ldc | Host int | 均不小于 `max(1,m)`，以复数元素计 |
| incx | Host int | 任意非零有符号步长，负值自尾部反向访问 |

### 1.2.3 标杆算子实现描述

随包 CPU golden（`test_cases/cdgmm_golden.h`）为独立列主序参考，非 CBLAS 接口：先按固定顺序校验 handle 与属性，m 或 n 为 0 时成功返回且不写 C；否则检查指针与原地前导维，再按列枚举有效行，按 mode 与 incx 符号换算 x 地址，用 FLOAT64 求中间乘积后收窄为 FLOAT32 写入 C，padding 保持原值。无共轭、转置与 |x|=1 约束。

### 1.2.4 标杆算子实现流程图

```text
开始
  → 校验 handle、mode、m、n、incx、lda/ldc
  → m==0 或 n==0 ? 是 → 成功返回（不写 C）
  → 否 → 校验 A/x/C 非空；A==C 时要求 lda==ldc
  → 按列遍历 j，列内遍历有效行 i
      → 由 mode 取 k，按 incx 符号算 idx(k)
      → FLOAT64 计算复数乘，收窄写 C[i+j*ldc]
  → 全部元素完成 → 返回 SUCCESS
```

### 1.2.5 现状分析

ops-blas 已有公共声明与复数类型（`include/cann_ops_blas.h`、`include/cann_ops_blas_common.h`），arch35 实数同族 sdgmm 已具备列访问与工程接入骨架，但复数版本缺失。arch22 的 cdgmm 属另一产品线，为行主序、仅 LEFT 契约，本设计不复用其算法、校验顺序与 golden。本任务新增 arch35 复数实现与独立测试，公共签名保持不变。

# 二、需求分析

## 2.1 需求描述

在 Ascend 950PR 上实现 aclblasCdgmm，支持 LEFT/RIGHT 双模式、正负 incx、独立 lda/ldc、A==C 原地执行，精度与性能达到任务门槛，且不破坏既有 arch22 契约。

## 2.2 需求拆解

| 编号 | 需求 | 设计对应章节 |
| --- | --- | --- |
| R1 | 接口签名与参数校验顺序、返回码 | 2.5.1、2.5.2 |
| R2 | LEFT/RIGHT 双模式与有符号 incx 索引 | 3.2.1.3、3.2.2.1 |
| R3 | 分核与 UB 分块，padding 不被改写 | 3.2.1.1、3.2.1.2 |
| R4 | 原地执行与地址溢出保护 | 3.2.1.1、3.4 |
| R5 | 精度与性能验收 | 5.1 |
| R6 | 用例集与兼容性 | 5.2、5.3 |

## 2.3 外部组件依赖

| 组件 | 用途 |
| --- | --- |
| CANN 9.1.0 与 Ascend 950PR 编译目标 | 编译与运行 |
| ACL Runtime（context/stream/handle） | 调用框架 |
| ops-blas 现有 CMake、GTest、CSV 框架 | 测试接入 |
| msprof op | kernel 耗时采集 |
| 任务包 CPU golden 与 GPU 基线 | 精度与性能比对 |

## 2.4 内部适配模块

| 模块 | 适配内容 |
| --- | --- |
| handle/stream 管理 | 复用现有句柄与流绑定 |
| 平台查询 | 复用核数、UB 容量查询接口 |
| kernel launcher | 复用同族启动封装，传入 tiling |
| 测试注册 | `test/dgmm/cdgmm/CMakeLists.txt` 注册 `cdgmm_test`，仅链接本地 golden |
| 文档 | 更新 `blas/dgmm/README.md` 与 `docs/zh/api_list.md` |

## 2.5 需求模块设计

### 2.5.1 Ascend C 算子原型（接口定义）

```cpp
aclblasStatus_t aclblasCdgmm(
    aclblasHandle_t handle, aclblasSideMode_t mode, int m, int n,
    const aclblasComplex* A, int lda, const aclblasComplex* x, int incx,
    aclblasComplex* C, int ldc);
```

| 参数 | 方向 | 说明 |
| --- | --- | --- |
| handle | 入 | BLAS 句柄，空则返回 `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| mode | 入 | LEFT/RIGHT，非法返回 `ACLBLAS_STATUS_INVALID_VALUE` |
| m、n | 入 | 矩阵维度，非负 |
| A | 入 | 列主序 COMPLEX64 输入 |
| lda | 入 | A 前导维，≥ max(1,m) |
| x | 入 | 对角向量，长度由 mode 决定 |
| incx | 入 | 非零有符号步长 |
| C | 出 | 列主序 COMPLEX64 输出 |
| ldc | 入 | C 前导维，≥ max(1,m) |
| 返回值 | — | 成功 `ACLBLAS_STATUS_SUCCESS`，其余见 2.5.2 |

### 2.5.2 与标杆算子相比的约束与差异

- 校验顺序固定为：handle 非空 → mode 合法 → m 非负 → n 非负 → incx 非零 → lda、ldc ≥ max(1,m) → m=0 或 n=0 快返 → A/x/C 非空 → A==C 时要求 lda==ldc。非法 mode 返回 INVALID_VALUE 而非 INVALID_ENUM。
- 空矩阵仍需校验 mode、incx 与前导维，通过后才允许空数据指针。
- incx 先转 int64 再取绝对值，INT32_MIN 不被误拒；不额外限制元素跨度上限。
- 尺寸与字节跨度用带溢出检查的宽整数计算，无法表示的地址范围在访问前报错。
- 设备侧按 FLOAT32 计算，golden 为 FLOAT64 中间量，按混合容差判定。

# 三、需求详细设计

## 3.1 调用方式

建立 ACL context、stream 与 BLAS handle 并绑定 stream，准备列主序 A、x 与预填哨兵的 C，调用接口后同步 stream 再读取结果；SUCCESS 不替代同步后的运行错误检查。原地用例令 C=A 且 ldc=lda。

```cpp
aclblasHandle_t h; aclblasCreateHandle(&h); aclblasSetStream(h, stream);
aclblasStatus_t st = aclblasCdgmm(h, ACLBLAS_SIDE_LEFT, m, n,
                                  dA, lda, dx, incx, dC, ldc);
aclrtSynchronizeStream(stream);
```

## 3.2 需求总体设计

以输出物理块唯一所有权分核，RIGHT 在列内复用一个系数，LEFT 缓存 x 窗口跨列复用；无归约、无原子操作，保证确定性。正常路径不申请 GM workspace。

### 3.2.1 Host 侧设计（Tiling）

#### 3.2.1.1 分核策略

查询可用 AIV 核数 Pmax，按有效工作量 mn 选核数：`P = min(Pmax, max(1, ceil(mn / G)))`，G 为单核最小工作量，实现阶段标定；小输入退化为单核。C 基址 32 Byte 对齐时，按有效元素秩生成候选切点：

```text
r_b = floor(b * mn / P),  b = 1..P-1
j = r_b / m,  i = r_b % m,  q = j*ldc + i
q' = floor(q / 4) * 4        // 向下对齐到 4 个复数（32 Byte）
边界 = {0, q'_1..q'_{P-1}, ldc*n}，去重排序
```

每核只处理自身物理区间与各列 `[j*ldc, j*ldc+m)` 的交集，相邻核内部边界均 32 Byte 对齐，避免 padding 较小时跨列共享写回块；窄长矩阵自然在列内分段。过小区间合并，核数不超过 Pmax。非对齐基址先走单核精确搬运，A==C 时同一核先读完整复数再覆盖。

#### 3.2.1.2 数据分块和内存优化策略

设 T 为单次处理复数个数，W 为驻留 x 窗口长度，U 为可用 UB，H 为对齐与临时开销，各项按 32 Byte 对齐：

| 存活对象 | Byte 预算 |
| --- | --- |
| A 双输入槽 + C 双输出槽 | 32T |
| A 实虚平面 + 结果实虚平面 + 乘积临时平面 | 32T |
| 交错 x 与 x 实虚平面 | 16W |
| 合计 | 64T + 16W + H ≤ U |

RIGHT 仅需少量系数，取 W 为小常数；LEFT 优先 W=m，容量不足时退化为 W=T。例 T=1024、W=1024 时约 80 KiB；W=8192 时约 192 KiB，仅在 UB 余量足够时采用，不写死平台容量。跨步 x 若按每记录 32 Byte 暂存需追加预算或缩减 W。列内整块连续搬入，尾段按 `8*count` Byte 用 DataCopyPad，禁止读写 padding；负步长按非负物理地址读取后恢复逻辑次序；双缓冲仅在一个分片含多个 tile 时开启。

#### 3.2.1.3 tilingKey 规划策略

| 条件 | tilingKey | kernel 分支 |
| --- | --- | --- |
| LEFT，incx=1 | 0 | 连续 x 窗口复用 |
| LEFT，其他非零 incx | 1 | 按有符号步长收集 x 窗口 |
| RIGHT，任意非零 incx | 2 | 每列读系数并广播 |

核数、单/双槽、原地标志、基址回退由 tiling 字段表达，不扩张 key；空矩阵不启动 kernel。

### 3.2.2 Kernel 侧设计

#### 3.2.2.1 Kernel 侧实现描述

1. 由输出物理区间换算当前列与有效行段，用独立 lda、ldc 定位 A/C。
2. CopyIn 有效 A 段，解交织实虚部；按 `cr=ar*xr-ai*xi`、`ci=ar*xi+ai*xr` 计算，两路结果完成前保留原始 A 实虚部。
3. 常规值路径使用显式 FLOAT32 乘加；随包 golden 为 FLOAT64 中间量，需单独覆盖大幅值、相消、subnormal 与中间溢出。
4. 极值精度路径作为专项：对有限数按位级指数分类，归一化各项乘积，对齐到共同指数后用补偿乘加保留相消残差，再缩放回 FLOAT32；以通过全部极值 golden 用例为启用条件。非有限值按原公式处理，不用 x=0/1 快捷路径消除 0*Inf 行为。
5. 输出重交织后精确写有效 C 行段，padding 保持原值；多核无归约与跨核自旋，同 tiling 下执行顺序固定。

#### 3.2.2.2 Ascend C 实现流程图

```text
Kernel 入口（A/x/C + tiling）
  → 解析 tiling：mode、m、n、lda/ldc、incx、区间、tileM
  → 计算本核列范围与有效行段
  → 按 tilingKey 选择：LEFT 窗口 / LEFT 跨步收集 / RIGHT 列系数
  → CopyIn 有效 A 段（DataCopyPad 尾段）
  → 解交织实虚部 → 复数乘（必要时精度分流）
  → 重交织 → CopyOut 有效 C 行段
  → 本核区间未完成 ? 回到取下一 tile
  → 等待搬出完成 → 结束
```

#### 3.2.2.3 与标杆算子流程图的差异点和原因

- CPU 逐元素 FLOAT64 计算改为 tile 级 FLOAT32 Vector 计算，误差由混合容差与极值专项约束。
- 串行遍历改为按输出物理区间并行，公式与数据不变。
- LEFT/RIGHT 分别做窗口复用与列系数复用，减少重复搬运。
- 尾段精确写回替代整列覆盖，保护前导维 padding。
- 校验顺序按本任务重写，不复用 arch22 或实数同族的返回码语义。

## 3.3 支持硬件

| 芯片版本 | 涉及勾选 |
| --- | --- |
| Ascend 950PR（arch35 / DAV_3510） | 是 |
| 其他产品线（含 arch22 行主序 cdgmm） | 否，不在本任务范围 |

核数与 UB 容量从平台查询，不将 950DT 或 A2/A3 视为已验证产品。

## 3.4 算子约束限制

- 仅支持 COMPLEX64 与列主序前导维，不解释任意 Tensor stride。
- C==A 仅在 lda==ldc 时支持；C 与 x 不共用存储，其他部分重叠未定义。
- 无广播、转置、共轭与批量接口。
- 调用方保证物理缓冲足够，且异步执行期间 A/x/C 生命周期有效。
- 非法参数统一返回 `ACLBLAS_STATUS_INVALID_VALUE`（空 handle 除外）。

# 四、特性交叉分析

| 交叉项 | 风险与措施 |
| --- | --- |
| mode × x 长度 | LEFT 取 m、RIGHT 取 n，矩形用例检出混用 |
| 负步长 × 地址类型 | int64 取绝对值，宽类型算元素与字节偏移 |
| 原地 × 分核 | 输出物理块独占，先读完整复数再写 |
| 空矩阵 × 校验 | mode/incx/lda/ldc 先于快返，空指针检查在其后 |
| padding × DMA | 精确段长，不按整列物理长度覆盖 |
| FLOAT64 golden × FLOAT32 | 常规与极值分别验证，不放宽门槛掩盖相消 |
| 同符号跨产品线 | 公共 API 不变，文档标明各自布局与约束 |
| 与调用框架 | 复用 handle/stream，不改变既有异步语义 |

# 五、可维可测分析

## 5.1 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 元素容差 | 实虚部分别按 FLOAT32 混合容差 rtol=atol=2^-13，有限元素匹配率 ≥ 0.99 | 任务包 |
| 最大误差 | 满足 1e-2 或 32×ULP 限制 | 任务包 |
| 非有限值 | 同 NaN、同号 Inf 视为一致；有限/非有限不一致或异号 Inf 失败 | 任务包 |
| 写入完整性 | 逻辑 C 全部写入，padding 保持原值，A/x 只读 | 任务包 |
| 性能 | 每个 PF 的 `r_i=GPU_ms*1000/NPU_avg_us ≥ 0.4`，200 个 PF 倍率算术平均 ≥ 0.5 | 任务包 GPU 基线 |
| 计时方式 | warmup 5 次后 msprof op 采集 ≥10 次 task duration 取均值 | 任务包 |

## 5.2 测试方案

CSV 用例共 1200 条：1000 条非 PF、200 条 PF（LEFT/RIGHT 各 100，参数组合唯一），其中 17 条为 INVALID_VALUE 用例。补充手工 GTest：空 handle；空矩阵与非法 mode/步长/前导维组合；A==C 两种前导维；正负步长与 INT32_MIN 地址模型；padding 与非 32 Byte 基址；大矩形与分核边界；有限极值相消、Inf/NaN、subnormal；重复执行确定性。非法参数用 dummy 缓冲避免巨大预分配。执行方式为 GTest 批量跑通后，对 200 条 PF 逐条采集 msprof 样本，核对无缺失、无失败、无 NO_REF。

## 5.3 兼容性分析

公共签名保持不变，新增 arch35 实现与独立 golden，不改变 arch22 既有契约；测试仅链接本地 golden，避免同名函数冲突。实现与精度报告可独立复现，不依赖其他社区任务文档或提交。

## 5.4 风险与遗留项

- 极值精度路径的 FMA 残差与指数缩放在 950PR/CANN 9.1.0 上的行为需实现阶段确认，未通过前不启用。
- 单核最小工作量 G 与双缓冲阈值需标定，本文不给出实测值。
- 非对齐输出基址暂走单核，多核扩展列为后续优化项。
- 性能门槛依赖任务包 GPU 基线，基线环境差异需在报告中记录。

# 六、参考资料

- `04_tasks/01_community-task-2026/tasklist/11月社区任务-aclblasCdgmm算子开发（950）/Xztxzt/docs/design.md`（所属任务目录：11月社区任务-aclblasCdgmm算子开发（950），团队：Xztxzt；仓库采用 MIT License）
