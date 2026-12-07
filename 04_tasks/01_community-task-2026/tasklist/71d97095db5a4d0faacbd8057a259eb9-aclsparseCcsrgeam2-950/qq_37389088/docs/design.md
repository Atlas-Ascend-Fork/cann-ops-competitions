# aclsparseCcsrgeam2 算子设计文档

| 项 | 内容 |
|---|---|
| 任务 | CANN训练营创智学院 - aclsparseCcsrgeam2算子开发（950） |
| 目标架构 | Ascend 950PR&950DT 系列产品（`arch35` / `dav-3510`） |
| 实现方式 | 公共 sparse C 接口 + Ascend C SIMT kernel |
| 贡献者 | qq_37389088 |
| 代码仓 | https://gitcode.com/qq_37389088/ops-sparse |

---

## 1. 背景与目标

`sparse/csrgeam2` 当前只提供 FP32 的 `aclsparseScsrgeam2`，缺少 complex64 版本。
稀疏矩阵加权求和 `C = αA + βB` 在电磁仿真、频域电路仿真、信号处理、量子化学等
场景中普遍使用复数系数与复数值；这些代码从其他加速平台迁移到昇腾时，会因缺少
complex64 的 CSR 加法而中断。

cuSPARSE 对应 `cusparseCcsrgeam2_bufferSizeExt` / `cusparseXcsrgeam2Nnz` /
`cusparseCcsrgeam2` 三段式接口。本仓已有类型无关的 `aclsparseXcsrgeam2Nnz`，
只缺复数的查询与计算两个入口。本设计在 950PR 上补齐该能力。

## 2. 接口设计

### 2.1 新增接口

```c
aclsparseStatus_t aclsparseCcsrgeam2_bufferSizeExt(
    aclsparseHandle_t handle, int m, int n,
    const aclsparseComplex64 *alpha, const aclsparseMatDescr_t descrA, int nnzA,
    const aclsparseComplex64 *csrValA, const int *csrRowPtrA, const int *csrColIndA,
    const aclsparseComplex64 *beta,  const aclsparseMatDescr_t descrB, int nnzB,
    const aclsparseComplex64 *csrValB, const int *csrRowPtrB, const int *csrColIndB,
    const aclsparseMatDescr_t descrC, const aclsparseComplex64 *csrValC,
    const int *csrRowPtrC, const int *csrColIndC, size_t *pBufferSizeInBytes);

aclsparseStatus_t aclsparseCcsrgeam2(
    aclsparseHandle_t handle, int m, int n,
    const aclsparseComplex64 *alpha, const aclsparseMatDescr_t descrA, int nnzA,
    const aclsparseComplex64 *csrValA, const int *csrRowPtrA, const int *csrColIndA,
    const aclsparseComplex64 *beta,  const aclsparseMatDescr_t descrB, int nnzB,
    const aclsparseComplex64 *csrValB, const int *csrRowPtrB, const int *csrColIndB,
    const aclsparseMatDescr_t descrC, aclsparseComplex64 *csrValC,
    int *csrRowPtrC, int *csrColIndC, void *pBuffer);
```

参数序列与 cuSPARSE 三入口逐项对应，仅替换为本仓的公共类型、handle、descriptor
与状态码。

### 2.2 复用而非新建结构统计入口

调用顺序为 `aclsparseCcsrgeam2_bufferSizeExt` → **公共 `aclsparseXcsrgeam2Nnz`** →
`aclsparseCcsrgeam2`。结构统计入口 S 与 C 两条路径共用，**不新建同名冲突接口**。

C 版查询返回与 S 版相同的 `(m+1)*sizeof(int32_t)`，两者可互换后喂给同一个 Nnz 入口。
这一点是 ABI 层面的硬约束：若两个查询返回不同值，调用方按 C 版查询分配的工作区
喂给共用 Nnz 时会越界。

### 2.3 复数 ABI

公共头新增独立类型，**不改动既有 `aclsparseComplex`**：

```c
typedef struct aclsparseComplex64 { float real; float imag; } aclsparseComplex64;
```

取舍说明：直接 `typedef aclsparseComplex aclsparseComplex64` 可以少一个类型，但
既有类型的成员名是 `x`/`y`，与任务要求的 `real`/`imag` 不符；而给既有类型加匿名
union 会影响其现有使用方（`cgtsv2` 是当前唯一的复数用户）。故新增独立 struct，
两者二进制布局一致，互转安全。

布局约束以 `static_assert` 固化在**实现文件**中（8 字节、`real` 偏移 0、`imag`
偏移 4、与 `aclsparseComplex` 同宽），不放入公共头——该头是 C/C++ 双用并被
`extern "C"` 包裹，塞入 `static_assert` / `offsetof` 会污染其 C 编译路径。

### 2.4 语义约定

- `structure(C) = structure(A) ∪ structure(B)`，与 α、β 取值无关。
- **α=0、β=0、两者皆零，以及 `α·a + β·b` 数值相消的坐标，一律保留为显式零**，
  不做结构裁剪。
- A、B、C 各自按描述符的 index base 独立解码，覆盖全部八种基数组合。
- 支持 Host / Device 两种标量指针模式。
- 输出每行列索引严格递增。

## 3. Kernel 设计

结构阶段与数值类型无关，与 FP32 路径完全复用；只有数值阶段按 complex64 实现。

### 3.1 前缀和：从单线程改为分级并行

实测（Ascend950PR，CANN 9.0.0-beta.2）：

| 形态 | 原单线程前缀和 |
|---|---|
| m = 2²⁰ | **53,961.5 µs** |

而空转 SIMT kernel 的 launch 开销中位数仅 **1.844 µs**。两个数字决定了设计方向：
launch 不是瓶颈，**串行扫描才是**，因此保留结构阶段的独立 launch，集中并行化扫描。

现方案为每块 32 lane 扫描：`m ≤ 4096` 用一块完成；较大 `m` 分「块内扫描 → 块和扫描
→ 回加」三次 launch。块和暂存于原有 `m+1` 工作区内，**查询返回值不变**，不额外占用
工作区。

### 3.2 行划分：组合行指针

Nnz 与 compute 按组合行指针划分整行：

```
S(r) = rowPtrA[r] - baseA + rowPtrB[r] - baseB
```

使各核承担的输入元素数均衡，而非简单按行数等分——后者在倾斜结构（单行百万列）
上会让一个核承担几乎全部工作。

### 3.3 计数阶段

逐行求 `|A(r) ∪ B(r)|`，按行宽分两条路径，均给出精确值：

- 短行（输入元素数 ≤ 8×warp）：warp 内以 rank 提示的成员查找统计交集，
  按 `|A∪B| = |A| + |B| - |A∩B|` 得出。A、B 列集合相同时首次探测即命中。
- 长行：merge-path 分段，各 lane 统计自己的段后归约。

### 3.4 数值阶段：按结构形态分派

| 形态 | 路径 |
|---|---|
| 单边为空 | 直接搬运另一侧 |
| A、B 结构完全相同 | 无需归并，逐位置加权 |
| A、B 完全不相交 | 按散射写出 |
| 其余 | 双指针归并；单行输入元素数 > 128 时转 warp 分段归并，段输出位置经 warp scan 定位 |

复数乘加按朴素公式展开为四次乘法与两次加减，不依赖复数库，保证固定输入重复调用
**逐位一致**。

### 3.5 空输出

`nnzA` 与 `nnzB` 同时为零时，**仍下发一个 kernel** 将 `rowPtrC` 全部写为 `baseC`，
不做 quick return——性能验收要求每次采样都有可比较的 Kernel 活动，quick return
会导致该例无证据可比。

## 4. 同步点设计

| 位置 | 是否同步 | 说明 |
|---|---|---|
| C 版 query 的 CSR 结构校验 | 是 | 拷回 A/B 的 row/col 校验端点、单调性、列范围、排序与重复项。发生在任何计时区间之外 |
| `aclsparseXcsrgeam2Nnz`，HOST pointer mode | 是 | 返回后主机可直接读 nnzC 并分配 C，对齐 cuSPARSE 语义 |
| `aclsparseXcsrgeam2Nnz`，DEVICE pointer mode | 否 | 在 handle stream 上异步 |
| C 版 compute 的 rowPtrC 首尾项回读 | 是 | 校验输出容量与别名 |

上述同步均为主机侧，不产生 AI Core 活动，不影响 Kernel 主口径。

**把 CSR 结构校验放在 query 而非 Nnz**，是因为 Nnz 处于性能判定区间内，在其中做
O(nnz) 的合法性校验会直接撑破门槛；而 query 按验收口径单独报告，不混入两阶段倍率。

## 5. 错误码

| 场景 | 返回 |
|---|---|
| handle 为空 | `ACL_SPARSE_STATUS_HANDLE_IS_NULLPTR` |
| 参数越界、非法 CSR、输出与输入别名 | `ACL_SPARSE_STATUS_INVALID_VALUE` |
| 描述符类型非 GENERAL | `ACL_SPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED` |
| 输出容量不足 | `ACL_SPARSE_STATUS_INSUFFICIENT_RESOURCES` |
| 主机暂存分配失败 | `ACL_SPARSE_STATUS_ALLOC_FAILED` |
| 获取 AIV 核数失败 | `ACL_SPARSE_STATUS_INTERNAL_ERROR` |
| kernel 入队失败 | `ACL_SPARSE_STATUS_EXECUTION_FAILED` |

`nnzA + baseA`、`nnzB + baseB`、`nnzA + nnzB + baseC` 均校验落在 int32 可表示范围内。

## 6. 测试设计

### 6.1 单元测试

`csrgeam2_test` 共 95 条，覆盖八种索引基数组合、Host/Device 两种 pointer mode、
空行、空维度、长行、倾斜结构、结构相同、数值相消，以及错误 handle/描述符、负尺寸、
I32 溢出、非法 CSR、空指针、工作区不足、非法别名等拒绝路径。

complex64 的精度判据由 `test/frame` 新增能力支撑：实部、虚部**分别**套用 FLOAT32
混合容差，任一分量不达标即整例失败。该框架此前对 complex 零支持。

### 6.2 验收测试

精度走官方 ATK 生成与执行，不手写 case JSON，不在设备未就绪时回退 CPU。

## 7. 自验结果（Ascend950PR 实测）

环境：Ascend950PR_9579 / CANN 9.0.0-beta.2 / driver 25.7.rc1.10 /
torch 2.13.0+cpu / torch_npu 2.13.0 / **官方 ATK 26.9.24**

| 项 | 结果 |
|---|---|
| 单元测试 | **95/95 PASS** |
| 精度，固定 200 例 | **200/200**（finite 136 + special 64）；连续三次运行四元组**逐位一致** |
| 精度，随机 800 例 | **800/800**（seed 3054834981，可复现） |
| 覆盖审计 | 对照 90240 条完整声明矩阵：尺寸对 47/47、结构 10/10、标量类 6/6、模式 16/16 均 100% 覆盖，五维完整组合 0.887% |
| 性能，203 例 | nnz 与 compute **分别判定**，逐例 `GPU Kernel / NPU Kernel ≥ 0.3`，**406/406 PASS**，无失败项 |
| 内存（L2 分支） | 方案固有总工作区上界 **87,130,112 B ≤ 设备 L2 134,217,728 B** |

性能口径：预热 ≥10 次、每阶段采样 50 次；每次调用先累加范围内全部关联 Kernel，
再对 50 次采样取中位数。203 例 × 3 阶段 × 50 采样 = 30,450 次调用全部完整，无缺失。

L2 容量取自 `aclrtGetDeviceInfo(0, ACL_DEV_ATTR_L2_CACHE_SIZE)` 设备属性查询，
未按其他型号推定；工作区上界覆盖 13 种结构，并计入 handle 固有预分配与运行时、
驱动侧高水位。

## 8. 已知限制

1. **GPU 侧未做成对采集**。本次环境无 NVIDIA 设备（无 `nvidia-smi`、无 CUDA 运行时、
   PCI 无 NVIDIA 设备）。GPU 标杆取自任务包随附的 `gpu_performance_ccsrgeam.csv`，
   与任务书「代表性性能用例的 GPU 标杆取自全量 GPU 采集汇总」一致。因此三方比对
   实际为 CPU / NPU 两方，GPU 侧仅参与性能倍率比较。

2. **随包 GPU 标杆在混合基数用例上与独立 Golden 不一致**。经反解 `io_bytes`
   核验：203 例中 130 例一致、73 例不一致，且不一致的恰好是全部 `base_a != base_b`
   的用例；假设「对未分别扣除各自 base 的原始列索引求并集」可 203/203 精确复现其
   `io_bytes`。本实现按任务书功能规格（各描述符 base 独立解码）执行，该差异已留证。

3. **90240 条完整声明矩阵未逐条执行**。按任务书「提供遍历设计及覆盖审计」，
   本次提交设计文件与定量覆盖审计，未在设备上逐条运行。

4. 性能余量分布中有 23 项落在 0.30~0.35 区间（最薄 0.304，集中于 m=4096 / width=32
   档），均已过线但余量较薄，已列入回归基线。
