# aclblasCtpttr 算子设计文档（Atlas A2/A3 · arch22）

# 需求背景（required）

## 需求来源

CANN 社区任务 2026 · 港科广训练营任务《aclblasCtpttr算子开发（A2A3）》（任务书：`aclblasCtpttr_AtlasA2_A3_task_doc.md`）。
在昇腾 NPU（Atlas A2/A3 系列）上，使用 Ascend C 编程语言并基于 ops-blas 开源仓工程，开发单精度复数（complex64）三角矩阵压缩格式展开算子 `aclblasCtpttr`（packed → full），对标 cuBLAS `cublasCtpttr`，完成设计、开发、测试全流程，验收通过后合入 [ops-blas](https://gitcode.com/cann/ops-blas)。

## 背景介绍

### aclblasCtpttr 算子定位

`aclblasCtpttr` 是 LAPACK 格式转换例程 `ctpttr` 的句柄式 BLAS 接口（cuBLAS 对应 `cublasCtpttr`）：把列主序压缩存储（packed）的复数三角矩阵 AP（长度 n(n+1)/2）展开为带前导维度 lda 的常规列主序矩阵 A（lda×n）。算子为**纯下标搬运**：不做共轭、不做转置、不做任何浮点运算，输入输出逐位一致。

### 现状分析

| 项 | 现状 |
| --- | --- |
| 公开声明 | `include/cann_ops_blas.h` 中 `aclblasCtpttr` 声明已存在（位于 `aclblasStpttr` 之后），本任务不修改 |
| arch35（Ascend 950PR） | `blas/tpttr/arch35/` 已有复数版 `ctpttr_host.cpp / ctpttr_kernel.cpp / ctpttr_kernel.h / ctpttr_tiling_data.h` 完整实现，可参考（仅限下标映射与词粒度搬运思路，不得复制依赖 tensor_api 的器件相关代码） |
| arch22（A2/A3） | `blas/tpttr/arch22/` 仅实数版 `stpttr_*`；**复数版 `ctpttr_*` 实现与测试缺失——本任务交付物** |
| 测试 | `test/tpttr/ctpttr/CMakeLists.txt` 已注册 `ctpttr_test`，arch22 目录需新建测试工程 |

# 需求分析（required）

## 需求描述

使用 Ascend C 基础 API，在 ops-blas 仓 `blas/tpttr/arch22/` 补齐 `aclblasCtpttr` 实现与 `test/tpttr/ctpttr/arch22/` 测试，功能与 `cublasCtpttr` 逐参数对齐，精度判据为逐位一致，性能判据为单 case NPU kernel 平均耗时 ≤ GPU（A100/cuBLAS 12.8 kernel-only）标杆的 1.25 倍。

## 需求拆解

1. 功能：packed→full 逐位搬运，`uplo` 三角全覆盖、非目标三角与 lda padding 行保持调用前原值；n=0 合法 no-op。
2. 语义：参数校验顺序与返回码按任务书 §2.4/§2.5（含两处与 cuBLAS 及仓内 arch35 实现的有意差异，见 §3.2.1）。
3. 性能：200 条性能子集逐 case 过 0.8 线（`ratio = gpu_ms / npu_ms ≥ 0.8`），其中大中尺寸需 ~0.8–0.9 TB/s 有效带宽，小尺寸受 kernel 固定开销约束。
4. 测试：1000 条精度 + 200 条性能 CSV 用例全绿；哨兵校验、`[PERF]` 打印契约、负向用例补齐。
5. 交付：设计文档（本文）、测试用例包、自测报告、task_submission、ops-blas PR。

# 详细设计（required）

## 算子分析

### 数学公式

设 A 为 lda×n 列主序矩阵（元素 `A[i][j]` 位于 `A[i + j*lda]`），AP 为长度 n(n+1)/2 的列主序压缩向量：

```text
UPPER（0 ≤ i ≤ j ≤ n-1）:  A_out[i][j] = AP[ j*(j+1)/2 + i ]
LOWER（0 ≤ j ≤ i ≤ n-1）:  A_out[i][j] = AP[ i + j*(2n-j-1)/2 ]
其余位置（另一三角与 i ≥ n 的 padding 行）:  A_out[i][j] = A_in[i][j]（保持调用前原值）
```

压缩规则：UPPER 第 j 列存 A(0..j, j)，长度 j+1，起始偏移 j(j+1)/2；LOWER 第 j 列存 A(j..n-1, j)，长度 n−j，起始偏移 j(2n−j+1)/2。两式均单调递增且无空隙，AP 在列序下连续。

**结构性关键结论**：同一列在 AP 与 A 中均为连续段，因此整个算子等价于 n 段"连续→连续"字节拷贝，无 gather/scatter、无转置，不需要 Cube，只需 MTE2/MTE3 搬运通路。

### 支持数据类型

仅 COMPLEX64。`aclblasComplex` 以仓内 `include/cann_ops_blas_common.h` 为准：

```c
typedef struct aclblasComplex { float real; float imag; } aclblasComplex;
```

实/虚各 float32、交织存储、占 8 字节、4 字节自然对齐。格式仅 ND（列主序）。

### 支持形状与语义约束

| 参数 | 约束 |
| --- | --- |
| n | n ≥ 0；n=0 合法 no-op（不启 kernel、不引用 AP/A） |
| lda | lda ≥ max(1, n) |
| AP | 长度 n(n+1)/2，连续，只读 |
| A | 物理 lda×n，原地覆写式输出：仅 `uplo` 三角被写，另一三角与 padding 行不被读也不被写 |
| 其他 | 不支持任意非连续布局 / broadcast / NZ / 视图；AP 与 A 存储不重叠（调用方保证） |

## 算子实现

### 实现方案

#### 3.2.1 host 侧设计

**工程模式**：ops-blas 句柄式 BLAS 接口，host 校验 + tiling + launch，通过 handle 绑定 stream 直调 NPU kernel（参照 `blas/tpttr/arch22/stpttr_*` 的 launch 形态）。

**校验顺序与返回码**（严格按任务书 §2.4/§2.5）：

```text
handle 判空 → uplo 枚举 → n ≥ 0 → n==0 quick return → lda ≥ max(1,n) → AP/A 判空
```

| 非法输入 | 返回码 | 备注 |
| --- | --- | --- |
| handle == nullptr | `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` | |
| uplo 非 UPPER/LOWER | `ACLBLAS_STATUS_INVALID_ENUM` | **有意差异**：cuBLAS 与仓内 arch35 实现返回 INVALID_VALUE；本算子按 arch22 约定返回 INVALID_ENUM，README 记录 |
| n < 0 | `ACLBLAS_STATUS_INVALID_VALUE` | |
| (n=0, lda=0) | `ACLBLAS_STATUS_SUCCESS` | **有意差异**：n==0 早返回先于 lda 校验并豁免指针校验（任务书 §2.5 注）；arch35 实现（lda 先于 n==0）返回 INVALID_VALUE，README 记录 |
| lda < max(1,n) | `ACLBLAS_STATUS_INVALID_VALUE` | |
| AP / A 为 nullptr（n>0 时） | `ACLBLAS_STATUS_INVALID_VALUE` | |

**Tiling 策略：全 n 列区间均衡 + GM 指针传参。** 每 block 负责一段**连续列区间** `[b·colsPerBlock, min((b+1)·colsPerBlock, n))`，列内从元素 0 开始按 chunk 搬运：

```text
useCoreNum = clamp(min(coreCount, n), 1, CTPTTR_MAX_BLOCKS=128)   // 最优块数即 min(coreCount, n)
colsPerBlock = ceil(n / useCoreNum)
block b 段描述：{ startCol = b*colsPerBlock, startOffsetInCol = 0, elemCount = CtpttrColStart(endCol) - CtpttrColStart(startCol) }
```

- 列均衡的可行性前提：tiling 经 **GM 设备地址**传入 kernel（`const __gm__ CtpttrTilingData*`），kernel 入口不再按值接收 ~1.5KB 结构体。实测按值接收的逐块复制成本约 0.64 µs/块，块数多时线性累加、足以抵消列均衡收益；GM 指针传参后该成本清零（探针实测 45 块仅 4.06 µs）。
- 均衡性：UPPER 列长 1..n 递增，按列/round-robin 切分在 n ≤ 核数时严重失衡；列区间均衡使每块处理相同列数，负载方差来自列长线性项，对纯搬运（延迟绑定）而言每块"固定开销 + 列数"均衡，块间差异最小。
- host 预计算全部列偏移（int64 逆三角数，无空隙公式），device 端无除法、无 sqrt，每块 Process 开头一次性缓存所需 tiling 标量（≤8 次 GM 读），循环内零 GM tiling 访问。
- 空尾块（colsPerBlock·useCoreNum > n 时 startCol ≥ n）按空块语义清零 elemCount=0，device 端守卫跳过。

```cpp
struct CtpttrTilingData {
    uint32_t n, lda, upper, useCoreNum;              // upper: 0=LOWER, 1=UPPER
    uint32_t startCol[128], startOffsetInCol[128], elemCount[128];   // 每 block 段描述
};
// useCoreNum = clamp(min(coreCount, n), 1, 128)；colsPerBlock = ceil(n/useCoreNum)
```

**启动与设备 tiling 缓冲生命周期**（仓内 cdgmm/cgemv/sasum 规范）：`aclrtMalloc(sizeof(CtpttrTilingData))` → 同步 `aclrtMemcpy(H2D)` → `ctpttr_kernel_do(AP, A, tilingDev, useCoreNum, stream)` → `aclrtSynchronizeStream(handle->stream)` → `aclrtFree`；**全部错误路径释放已分配资源**。因 kernel 执行期实时读取 GM tiling，同步后释放是零竞态的保证（禁止 launch 后立即 free 的 scopy 式反例）。代价是接口从 launch 即返变为 stream 同步后返回——公开签名/校验/错误码/精度语义不变，仓内同型先例 cdgmm/cgemv/sasum。

#### 3.2.2 kernel 侧设计

**词粒度搬运，位模式保真**：complex64 一律按 `uint32_t` 词对处理（`WORDS_PER_COMPLEX = 2`），搬运路径上无任何 float 指令，NaN/Inf payload 与 ±0 符号位原样到达——与逐位一致判据匹配。

**数据通路（CopyIn/CopyOut）**：

```cpp
// CopyIn：按 32B 块右 padding（以 arch22 stpttr 的写法为准）
DataCopyPad(ub, apGM[srcBase+done], {1, chunkWords*4, 0,0,0}, {true, 0, padWords, 0});
// CopyOut：blockLen 为精确字节数，UB 尾部 padding 绝不回写 → 非目标三角一个字节不碰
DataCopyPad(aGM[dstBase+done], ub, {1, chunkWords*4, 0,0,0});
```

**偏移公式**（与任务书逐位一致）：

```text
UPPER: colLen = j+1,   packedBase = j(j+1)/2,      dstBase = j*lda
LOWER: colLen = n−j,   packedBase = j(2n−j+1)/2,   dstBase = j*lda + j
```

**数据通路与同步（终稿实现，已在 Atlas A3/910C + CANN 9.2.1 自验全绿）**：TBuf **双缓冲流水**（2 × 32 KiB tile + 2 组 HardEvent 软件流水）——MTE2 提前一 chunk 发射（读 tile A 时下一 chunk 已读入 tile B），MTE2/MTE3 时间重叠；`WaitFlag` 仅用于缓冲复用（MTE3 排空后 MTE2 才可覆盖同 parity tile）。同步范式与 arch22 `stpttr` 同构（`SetFlag/WaitFlag<HardEvent::MTE2_MTE3 / MTE3_MTE2>`，各一个独立 eventID），规避了 `TQueBind` 队列在 dav-2201 小 tensor 场景的 MTE 对齐异常（实测 507035）。串行首版 → 双缓冲流水在调优子集取得 1.66×；在此基础上 GM 指针传参 + 全列均衡后再累计至 **8.15×**（vs 原始串行基线）。

```cpp
// device 侧同步骨架（双缓冲软件流水）
ReadRun(0, chunk0); SetFlag<MTE2_MTE3>(eidM2M3);
for (iter = 0; ; ++iter) {
    if (iter >= 1) WaitFlag<MTE3_MTE2>(eidM3M2);   // 上一 chunk 写出完成（同 parity tile 可复用）
    WaitFlag<MTE2_MTE3>(eidM2M3);                 // 本 chunk 读入完成
    WriteRun(iter & 1); SetFlag<MTE3_MTE2>(eidM3M2);
    if (--remain == 0) break;
    ReadRun((iter+1) & 1, next); SetFlag<MTE2_MTE3>(eidM2M3);
}
WaitFlag<MTE3_MTE2>(eidM3M2);                     // 末 chunk 写出完成
```

**小 n 与空块语义**：useCoreNum = min(coreCount, n) 使 n 小（含 n=1）时块数即列数、无空块；空尾块 elemCount=0 由 device 守卫跳过（不取事件、不搬运）。所有块共用同一套代码路径，无快慢分支。

kernel 标记 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`；无 workspace、无跨核通信、无原子操作，确定性天然满足。

### 文件布局

```text
blas/tpttr/arch22/           ctpttr_host.cpp / ctpttr_kernel.cpp / ctpttr_kernel.h / ctpttr_tiling_data.h
blas/tpttr/README.md         新增 aclblasCtpttr 章节
test/tpttr/ctpttr/arch22/    ctpttr_test.cpp / ctpttr_param.h / ctpttr_golden.h / ctpttr_npu_wrapper.h + CSV
test/frame/fill.h            补 RANDOM_GAUSS_0_1 token（营地 CSV 引用，当前缺失）
```

## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Atlas 800I/T A2（910B2/B3/B4，arch22） | √ |
| Atlas 800I/T A3（910C，ascend910_93，arch22） | √ |

- 编译：A2 `bash build.sh --ops=tpttr --soc=ascend910b3`；A3 `--soc=Ascend910_9382`（soc 字符串大小写敏感，须为精确子型号）。
- 软件：**CANN 9.1.0（任务书验收版本）与 9.2.1 双版本实测通过**——9.1.0（容器内并存安装 `/usr/local/Ascend/cann-9.1.0`）构建 exit 0、40 条验收子集 40/40、**200 条性能全量 200/200 达标（均值口径）**；9.2.1 为完整自验证环境（1000 精度 + 200 性能全绿，与 9.1.0 逐 case 均值差 median 1.7%）。arch22 实现只使用 Ascend C 基础 API（GlobalTensor/TBuf/DataCopyPad/SetFlag/WaitFlag），不依赖 arch35 的 tensor_api 通路。
- 性能测试设备（任务书规定）：Atlas 800T A2 (910B3)；自验证已在 Atlas A3 910C（HPC4，Ascend910_9382）完成，200/200 达标（任务书允许"自验证只需覆盖一种款型"）。

## 算子约束限制

- 仅支持 COMPLEX64 一种 dtype；仅 ND 列主序；不做共轭、不做转置、不做数值运算。
- 非目标三角与 lda padding 行必须保持调用前原值（测试以哨兵逐位校验）。
- AP 与 A 存储不得重叠；n=0 时不得启动 kernel。
- 与 `aclblasStpttr` 不得混用符号；不新增公开声明、不定义私有平行 API。

# 可维可测分析

## 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
| --- | --- | --- |
| 精度标准 | 逐位一致：`uplo` 三角逐元素实/虚各 4 字节 memcmp 全等（matched_ratio=1.0 且 max_abs_error=0）；非目标三角 + lda padding 行哨兵逐位不变；AP 后 64 个保护元素不变；Inf/NaN 按位模式判定，不把 +0/−0 视为等价 | 任务书 §3.2 |
| 性能标准 | 单 case：`msprof op` kernel Task Duration（warmup 5 次不计 + 10 次有效样本均值）≤ GPU 标杆 × 1.25（ratio ≥ 0.8）。标杆 = `gpu_baseline.csv`（A100-SXM4-80GB / cuBLAS 12.8 kernel-only，200 条冻结） | 任务书 §3.3 + 用例包 |

性能设计目标与终稿实测（msprof kernel Task Duration，warmup 5 不计、后 10 次有效样本**算术平均**（README/任务书 §3.3 口径），910C/Ascend910_9382 + CANN 9.2.1）：

| 用例 | GPU 基线 | NPU 预算(=GPU/0.8) | 终稿实测(均值) | 有效带宽 |
| --- | --- | --- | --- | --- |
| n=1 UPPER | 4.24 µs | 5.30 µs | 3.29 µs | 地板用例，kernel 固定开销 |
| n=1473 UPPER | 15.53 µs | 19.41 µs | 11.17 µs | ~1.56 TB/s |
| n=4494 UPPER | 188.4 µs | 235.5 µs | 73.18 µs | ~1.11 TB/s |
| n=8191 UPPER | 556.7 µs | 695.9 µs | 527.8 µs | ~1.02 TB/s |
| n=8191 LOWER | 529.1 µs | 661.4 µs | 493.4 µs | ~1.09 TB/s |

**终稿在冻结性能全集 200/200 全部 ≤ 目标（0 FAIL）**；集成后对比原始串行基线 geomean **6.685×**（四轮迭代累计 8.15×）。910C HBM 公开带宽区间 1.2–1.6 TB/s，大 n 实测 ~1.0–1.1 TB/s 已贴近带宽墙，中段 n=1473 因列均衡 + 双缓冲实现 1.57 TB/s 有效带宽。

## 兼容性分析

- 新算子（声明已存在），仅补齐 arch22 实现与测试，不修改 `include/cann_ops_blas.h`，无 ABI 变更。
- 与 arch35 既有实现的两处语义差异（非法 uplo 返回码、n=0 与 lda 的校验先后）属任务书规定的 arch22 口径，在 `blas/tpttr/README.md` 明确记录，不影响其他产品线。
- 符号层面与 `aclblasStpttr` 完全独立，编译期由文件名/符号前缀区分。

## 测试方案（自验）

1. **工程**：CSV 驱动 C++ GTest（`ctpttr_test.cpp` 参数化用例 + `TEST_F` 负向）；golden 由 CPU 按 §2.1 公式生成，口径为"先快照 A 旧值 → 只覆盖 uplo 三角"。
2. **用例规模**：1200 条 = 精度 1000（TC_L0 4 + TC_PW 972 + TC_ED 24）+ 性能 200（TC_PF）；n 覆盖 1…8192 阶梯与 2 的幂锚点、负向 n=−1；lda 覆盖紧凑/填充/非法；fill 覆盖 8 个 token（含需自行实现的 `RANDOM_GAUSS_0_1`）。
3. **性能契约**：TC_PF 用例打印 `[PERF] case=<case_name> ... avg_us=<数值>`（warmup 5 + aclrtEvent 夹 10 次均值），供 `verify_performance.py` 交叉验证；正式判据按 `msprof op` 采集，按 kernel 名过滤后每 case 15 次分组取均值。
4. **补齐负向**（CSV 无法表达）：handle=nullptr、非法 uplo 枚举、(n=0, lda=0)、AP/A 相邻重叠只要求不崩。
5. **验证入口**：`python3 verify_accuracy.py --repo=... --soc=Ascend910_9382` 与 `verify_performance.py`；自验结果：精度 1000/1000 + 验收子集 40/40 + 性能 200/200 全 PASS（详见自测报告与 `task_submission/`）。

## 参考资料

- 任务书：《aclblasCtpttr算子开发（A2A3）》及 `test_cases/README.md`、`gpu_baseline.csv`
- 仓内参考：`blas/tpttr/arch35/ctpttr_*`（复数实现）、`blas/tpttr/arch22/stpttr_*`（arch22 惯例）、`test/tpttr/ctpttr/arch35/`
- LAPACK `ctpttr`：[netlib.org/lapack](https://netlib.org/lapack/)；cuBLAS `cublasCtpttr`：[docs.nvidia.com](https://docs.nvidia.com/cuda/cublas/index.html#cublas-t-tpttr)
- Ascend C 算子开发文档：https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/opdevg/Ascendcopdevg/atlas_ascendc_map_10_0002.html
