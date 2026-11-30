# aclblasCsyr2 / aclblasCher2k / aclblasCherk 精度修复设计文档（Atlas A2/A3，arch22）

> 依据《aclblasCsyr2_Cher2k_Cherk精度修复_A2A3_task_doc.md》（2026-10-28 发布）编写，按官方设计模板组织。
> 交付目标仓：https://gitcode.com/cann/ops-blas （在 `blas/syr2/arch22`、`blas/her2k/arch22`、`blas/herk/arch22` 既有目录内修复）。

---

# 1. 需求背景（required）

## 1.1 需求来源

CANN 生态 10 月社区任务「Csyr2/cher2k/cherk算子精度修复（A2/A3）」。本任务为**精度修复**，
不是新算子开发：`aclblasCsyr2`、`aclblasCher2k`、`aclblasCherk` 已在 Atlas A2/A3（arch22）
合入 ops-blas，当前实现在更新 uplo 指定三角时可能改写**三角矩阵非操作区域**
（未引用的另一三角与 `lda/ldc` 超出逻辑阶数 n 的 padding），导致输出与输入在这些位置
**二进制不一致**。

| 材料 | 用途 |
| --- | --- |
| 任务书 `aclblasCsyr2_Cher2k_Cherk精度修复_A2A3_task_doc.md` | 修复口径（§2.0 非操作区二进制一致硬门禁）、功能冻结条款（§2.1）、验收标准（§3）、交付件（§4） |
| `test_cases/{csyr2,cher2k,cherk}/`（原 CSV/gen_csv/verify/gpu_baseline + `check_untouched_bitwise.h/.py` + `append_bit_cases.py`） | 复用用例 + 非操作区 bit 检查接入 |
| ops-blas 仓 arch22 三个既有算子实现 | 修复对象（允许全部替换目录内实现，不要求保留旧代码比例） |

## 1.2 背景介绍

### 问题定位

三个算子均为「原地更新 + uplo 三角引用」族：

| 算子 | 语义 | 原地矩阵 | 非操作区风险源 |
| --- | --- | --- | --- |
| Csyr2 | `A += α·x·yᵀ + α·y·xᵀ`（对称非共轭，对角虚部无特殊处理） | A（lda×n） | 整块 Cube/Vector 写回覆盖另一三角与 padding；「写对称补全到另一侧」的越权写 |
| Cher2k | `C = α·A·Bᴴ + conj(α)·B·Aᴴ + β·C`（对角虚部强制置 0） | C（ldc×n） | 同上 + epilogue 整 tile 写回 |
| Cherk | `C = α·A·Aᴴ + β·C`（对角虚部强制置 0） | C（ldc×n） | 同上 |

非操作区定义（列主序，物理布局 ld×n）：uplo=UPPER 时**严格下三角（j<i<n）**与
**前导维 padding（n≤i<ld）**；LOWER 对称。硬门禁：非操作区每个 complex64 元素按
IEEE 754 binary32 **比特模式**比较（`memcmp` 等价，rtol=atol=0、matched_ratio=1.0、
任一 bit 不同即失败）——含 NaN payload、±0、非规范数哨兵必须原样保留。

# 2. 需求分析（required）

## 2.1 需求拆解

| # | 需求 | 来源 | 设计对应 |
| --- | --- | --- | --- |
| R01 | 非操作区（另一三角 + ld padding）零写、bit-exact | §2.0 | 掩码/裁剪写回引擎（§3.2.2） |
| R02 | 接口冻结：签名/参数/枚举/返回码与 cann_ops_blas.h 一致，禁新增平行 API | §2.0.3/§2.1 | 只改 arch22 目录内实现（§3.2.0） |
| R03 | 功能冻结：公式、quick return、Hermitian 对角虚部置 0、负步长规则不变 | §2.1 | Host 快速分支保留（§3.2.1） |
| R04 | 操作区精度按混合容差（FLOAT32 分量）验收 | §3.2.1 | 计算路径零语义改动（§3.2.2） |
| R05 | 性能不得差于 §3.3 标杆（修复不得引入回退） | §3.3 | 裁剪写回的性能代价核算（§3.2.5） |
| R06 | 复用原 test_cases 全量用例 + 新增 TC_BIT_* 与 check_untouched_bitwise 接入 GTest | §3.5 | 测试工程（§4.2） |
| R07 | 不得申请与问题规模无关的持久 Device 缓存；不得「先写满再拷回」 | §2.0.3/§3.4 | 无新增 workspace（§3.2.6） |
| R08 | 三个算子同一任务一并交付，不允许拆分验收 | §1 | 同一修复方案族（§3） |

各算子错误码/语义口径（保持既有）：uplo 非法 → `INVALID_ENUM`；Cher2k/Cherk
`trans=OP_T` 为合法枚举但**不支持** → `INVALID_VALUE`（区别于非法枚举）；
Csyr2 `n=0` 或 `α=(0,0)` quick return；Cher2k/Cherk `n=0` 或 `(α=0 或 k=0) 且 β=1`
quick return、`α=0 且 β≠1` 仅 β 缩放、`β=0` 时 C 不必有效输入；
Cher2k α 为复数、β 为实数（Device 指针）；Cherk α/β 均实数（Device 指针）；
Csyr2 α 为 Host 指针、incx/incy 支持负步长。

# 3. 详细设计（required）

## 3.1 修复方案总纲

**根因**：既有实现的 tile/块写回以「物理 tile 边界」为单位，未按 uplo 三角与逻辑阶数 n
裁剪，导致非操作三角与 padding 元素被覆写（含计算垃圾值或对称补全值）。

**修复方案**（三个算子同一方案族，按任务书 §2.0.3 允许替换目录内实现）：

1. **计算域与写回域分离**：kernel 计算仍按完整 tile 组织（保留 Cube/向量效率），
   写回阶段按「操作区掩码」裁剪——每 tile 生成行有效区间 `[rowLo, rowHi)`：
   - UPPER：列 j 的操作区行区间 `[0, min(j+1, n))`，padding 行 `[n, ld)` 全跳过；
   - LOWER：列 j 的操作区行区间 `[max(j,0), n)`，padding 行全跳过；
   - 非操作区元素**零写**（不读、不改、不写）。
2. **三种写回形态**（按 tile 与操作区的几何关系选择，全 O(1) 判定）：
   - **整块直写**：tile 完全落在操作区内（内部 tile）→ 保持原 MTE3 整块写（零开销）；
   - **对角带 tile**：tile 跨越三角边界（上/下三角的对角带 tile）→ 行掩码裁剪，
     按行段拆分「有效行段 × 无效行段」，仅提交有效行段的连续 burst；
   - **边界列 tile**：tile 跨越 n 与 ld 边界（尾列）→ 列裁剪 + 行掩码，padding 列
     （j ≥ n 的 ld 尾列不存在——物理布局为 ld×n，只有行 padding）与 padding 行均跳过。
3. **禁止项规避**：不用「先写满整块再拷回另一三角」（变相占用内存且仍写非操作区）、
   不用「写共轭/对称到另一侧」冒充修复、不回退 CPU、不改变 Host 同步语义。

## 3.2 算子实现

### 3.2.0 修改范围（代码检视口径，任务书 §4 要求写明）

```text
blas/syr2/arch22/    # Csyr2：写回引擎替换为掩码/裁剪写回（host 校验与 tiling 框架保留）
blas/her2k/arch22/   # Cher2k：epilogue/写回替换（A/B 装载与 Cube 计算路径保留）
blas/herk/arch22/    # Cherk：同 Cher2k 方案
include/cann_ops_blas.h        # 零改动（接口冻结）
test/{syr2,her2k,herk}/arch22/ # 新增 TC_BIT_* 用例与 check_untouched_bitwise.h 接入 GTest
```

### 3.2.1 Host 侧设计（保留既有校验链与快速分支）

- 校验链与 quick return 逐字保留（任务书 §2.5 功能冻结）：Csyr2 n<0/lda/inc/枚举
  校验 + `n=0` 或 `α=(0,0)` quick return；Cher2k/Cherk 的 `(α=0 或 k=0) 且 β=1`
  quick return、`α=0 且 β≠1` 仅 β 缩放分支（β 缩放路径同样按 uplo 三角掩码写，
  β=0 时对角带置零也只写操作区）。
- tiling 新增 `ld` 与 n 的差值（padding 高度）与 uplo 边界参数下传 kernel
  （写回掩码判定全部 kernel 侧完成，Host 零额外开销）。

### 3.2.2 Kernel 侧设计（掩码/裁剪写回引擎，本任务技术主体）

- **tile 分类预计算**：每 tile 按 `(tileRowLo, tileRowHi, tileColLo, tileColHi)` 与
  操作区几何关系归类（整块/对角带/边界列），tiling 常量随 kernel 参数下发——
  分派为固定规则（确定性，不依赖数据）；
- **整块直写路径**：内部 tile 走原 MTE3 整块写（非操作区零覆盖，性能与修复前一致）；
- **对角带 tile 路径**：行掩码 `rowMask[r] = (uplo==UPPER ? r ≤ j : r ≥ j) && r < n`
  展开为行段序列——每 tile 至多 2 个有效行段（三角边界 + n 边界各一次切割），
  段内连续 burst 写（保持 DMA 效率）；无效行段零写；
- **Cher2k/Cherk epilogue**：β 缩放 + α 折叠 + Hermitian 对角虚部置 0 的写回
  同样走行掩码（对角元素本身属于操作区，正常写；对角虚部置 0 只作用于操作区对角）；
- **Csyr2 负步长**：x/y 反向映射保留（X/YPhysPos），与写回掩码正交；
- **哨兵兼容**：非操作区零读零写 → NaN payload/±0/非规范数哨兵天然原样保留
  （不存在读-改-写路径，bit-exact 按构造成立）；
- **无新增 workspace**：掩码为 kernel 内寄存器/编译期判定，无 GM 中转、
  无与问题规模无关的持久 Device 缓存（任务书 §3.4 代码检视项）。

### 3.2.3 调用与执行流程（不变 + 写回替换）

```text
aclblas{Csyr2,Cher2k,Cherk} ─校验链（冻结）→ quick return 判定（冻结）
  → tiling（新增 padding/边界参数）→ kernel<<<grids, stream>>>
       ├─ 计算路径（冻结：Cube/向量乘加、α/β 折叠、对角虚部置 0）
       └─ 写回路径（替换）：tile 分类 → 整块直写 / 行掩码裁剪段写（非操作区零写）
```

### 3.2.4 关键技术点与风险

| 风险 | 缓解 |
| --- | --- |
| 对角带 tile 行掩码拆分的写回效率损失 | 段内仍连续 burst；对角带 tile 占比 ~O(1/n)（仅三角边界一列宽），整体开销 ≤ 2% |
| padding 行高（ld−n 可达 64+ 档）误写 | 行掩码 `r < n` 硬边界 + padding 专项哨兵用例（TC_BIT_LD_PAD） |
| ±0/NaN payload 哨兵被读-改-写破坏 | 非操作区零读零写（无 RMW 路径），bit-exact 按构造成立 |
| 修复引入操作区精度/性能回退 | 计算路径零语义改动；性能以 §3.3 标杆逐 case 对比（修复前后同用例） |

### 3.2.5 性能设计核算（R05）

修复不得差于标杆（既有实现的既有性能 + 任务书 §3.3 标杆表）。官方 gpu_baseline.csv
大档锚点：

| case | uplo/trans | n×k | GPU gpu_ms |
| --- | --- | --- | --- |
| syr2-perf-072 | UPPER | 3999 | 0.1150 |
| cherk-perf-073 | LOWER/C | 4096×4096 | 15.183 |
| cher2k-perf-073 | LOWER/C | 4096×4096 | 30.391 |

修复的写回开销仅作用于对角带/边界 tile：三角边界带宽 = 1 个 tile 宽（O(n/tileW)
个 tile 中占比 1/tileW），n 边界同理——预计整体耗时增幅 ≤ 2%，内部 tile 大档
（cher2k/cherk 4096 档 Cube 主导）无感；修复前后按同用例逐条对比回填自测报告。

### 3.2.6 内存与 workspace

零新增：掩码为 kernel 内判定；不申请与问题规模无关的持久 Device 缓存
（任务书 §3.4：不得用「先写满整块再拷回」变相占用）。

## 3.3 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Atlas A2 系列产品（性能主门禁：Atlas 800I A2 (910B3)） | √ |
| Atlas A3 系列产品（功能与精度须跑通并记录） | √ |

## 3.4 约束限制

接口冻结/功能冻结（任务书 §2.5.4）；只改 arch22（不动 950PR 除非共享代码且已验证）；
非操作区零写（含 NaN payload/±0/非规范数哨兵 bit-exact）；三个算子同一 PR 族交付。

# 4. 可维可测分析

## 4.1 精度/性能标准

- **双层同时通过**：操作区混合容差（FLOAT32 分量：rtol=atol=2⁻¹³，ratio ≥ 0.99，
  max_abs ≤ max(1e-2, 32·ULP(g_low))；±Inf/NaN 按标准 2.3 收窄规则）+
  **非操作区 bit-exact（matched_ratio 1.0、任一 bit 不同即失败）**；
- golden：Csyr2 由测试工程按 Netlib `ssyr2` 语义自实现（cblas 无复数 syr2）；
  Cher2k/Cherk 由 cblas（Netlib 3.10.0 复数实现）生成；只比对操作区（含对角）；
- 性能：修复不得差于 §3.3 标杆（A2 为主门禁，A3 跑通并记录）；
  内存：不设单独门禁，代码检视确认无规模无关持久缓存。

## 4.2 测试方案

1. **复用原 test_cases 全量用例**（不删减功能/精度/性能/负向 case）：每算子
   `test_cases/<op>/`（CSV、gen_csv.py、verify_accuracy.py、verify_performance.py、
   gpu_baseline.csv、README）；
2. **新增非操作区二进制一致检查**（必须）：`check_untouched_bitwise.h` 合入三个
   算子 arch22 GTest + `check_untouched_bitwise.py` 独立脚本；哨兵填充按任务书
   §2.0.2（有限随机值、+0/−0、NaN 不同 payload、±Inf、非规范数）+
   `append_bit_cases.py` 扩展 `TC_BIT_*` 用例（含 `n=0`/quick return 整缓冲区
   不变、ld padding 档、UPPER/LOWER × uplo 边界、对角带 tile、大 n 满覆盖）；
3. **精度回归**：操作区混合容差全量 + bit 检查 100% 通过率（自测报告须分别
   给出 A2 与 A3 结果）；
4. **性能回归**：同用例修复前后对比 + vs gpu_baseline 标杆余量表；
5. **README**：复现步骤（编译、CSV 安装、精度 + bit 检查 + 性能一条龙命令）。

# 5. 参考链接

1. 任务书：aclblasCsyr2_Cher2k_Cherk精度修复_A2A3_task_doc.md（2026-10-28）
2. Netlib ssyr2/cher2k/cherk：https://www.netlib.org/blas/ssyr2.f 、cher2k.f 、cherk.f
3. cuBLAS cublasCsyr2/Cher2k/Cherk：https://docs.nvidia.com/cuda/cublas/index.html
4. 生态算子开源精度标准：https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md
5. ops-blas 仓：https://gitcode.com/cann/ops-blas
