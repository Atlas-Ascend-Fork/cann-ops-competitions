# BitPlaneTransform

2026 年 10–11 月 CANN 算子天梯赛（October）`BitPlaneTransform` 赛题**第 2 名**获奖参赛工程。获奖团队：`plum`（GitCode / CANNJudge 账号：`big_super_plum`）。

## 来源与评测记录

- 赛题链接：[CANNJudge - BitPlaneTransform](https://cannjudge.cn/public/ladder_october/bit_plane_transform)
- 评测链接：[CANNJudge #1620916 (`6b0b733185ad43bbe00b6c84`)](https://cannjudge.cn/public/ladder_october/bit_plane_transform/submission/6b0b733185ad43bbe00b6c84)
- 目标平台：`Ascend 910B`（`vector`，难度系数 `2`）
- 成绩结果：`15/15` 个测试点全部通过（`15/15 Pass`，全点 `precision_ratio = 1.0`），CANNJudge 终榜得分 **`85.80`**，排名第 2 名（提交时间 `2026-11-29 00:34:57 UTC`）。
- 15 个测试点耗时（μs）：
  - C1–C5：`3.45 / 3.44 / 3.44 / 3.95 / 4.91`
  - C6–C10：`5.19 / 5.85 / 4.84 / 8.46 / 21.54`
  - C11–C15：`15.85 / 58.35 / 54.22 / 5.92 / 15.91`（15 点累计 `215.31 μs`）
- 源码一致性：除本说明文档 `README.md` 补充了赛事记录与技术方案外，工程内其余 **37 个原始文件**（含 `op_host/`、`op_kernel/`、`build.sh`、`CMakeLists.txt`、`examples/`、`samples/` 及 `tests/ut/`）与线上获奖提交 `#1620916` 完全一致（统一采用 LF 换行）。

## 核心优化方案

1. **8B 单字紧凑 Tiling 描述符与 348 路模板特化 `TilingKey`（`schMode 0..347`）**：
   - `BitPlaneTransformArgs` 将 `n`、`groupsPerCore`、`tilePV` 打包进单个 64 位对齐标量字（`8 B`），Kernel 入口直接标量读取（免除 UB DMA 加载 Tiling 的延迟）；针对单行矩阵（`338..347`）以及 6 档规整均匀网格（`32..91`），所有地址、重复次数与边界在编译期固化，彻底省去 Tiling 访存。
   - Host 侧 `op_host/bit_plane_transform_tiling.cpp` 综合字节规模、双核簇唤醒代价与 UB 驻留收益自适应选择活跃 AIV 核数与 tile 宽度（`tilePV`，以 2 KiB 为单位），精准覆盖 $C \in \{1, 4, 8, 16, 32\}$ 与 `transpose` / `inverse` 全部 10 种组合。
2. **多层次极小与常驻 UB 一次性（OneShot）位变换引擎**：
   - **极小规模快路径**：`C=1, N≤32` 走 64 位 `Transpose8x8U64` 标量路径；单行与少行（`1..4` 行）走基于向量谓词打包的 `ExpandShortRows` / `RunFewRowsInverse` / `RunCompareMicro` 路径；小规模规整网格启用 `SquarePairsExact` 与 `QuadHalfExact`（利用 `half(1024 + x)` / `+0x4000` 精确无舍入比较直出位掩码）。
   - **OneShot 与宽 Bank-Split OneShot 引擎（`schMode 2..11, 22..31, 142..337`）**：单核可整片驻留 UB 的中大规模张量采用 `PreloadVaOneShot` 预载 `VA` 寄存器执行 `vnchwconv` 通道重排，配合零 Bank 冲突 `StockhamStageFwd` / `StockhamStageInv` 与 16 位剩余环 `DeltaStage` 位交换一次性完成转换；对 `C ≥ 4` 的中等张量进一步提供跨 64 KiB UB 子库的宽 OneShot（`WideOneShotSlice`，最高 `29×2 KiB`）与 `QuartetOneShot` 引擎，用单次大搬运替代多轮流式传输。
3. **大规模全双工流式引擎与 `C=16` 矩形 Quartet 反转置**：
   - 针对百万行级大规模张量，实现多档流式双缓冲与全双工重叠路径（`RunDoubleBuffer` / `RunChannelDuplex` / `RunWideDuplex`），其中 `C=32`（32B 天然行对齐）与大规模 `C ∈ {4, 8, 16}` 正向转置走连续大块 `RunLongWide` / `RunLongFwd` 路径（`15×2 KiB` 宽 tile，通道解包后即提前触发下一 tile `RefillPlaneInput`）。
   - 针对 `C=16` 大规模反转置设计 `RunQuartetInverse` 引擎：将 8 个连续组的同通道四元组交织打包为虚拟 32 通道块，在 UB 内对输入/输出按组插入 2 个 / 1 个 32B 块打破 Bank 组冲突，并在最终 `vnchwconv` b16 散射阶段通过静态地址列表直接还原真实行列顺序，避免额外 UB 通道转置。
4. **裸 UB 零开销寻址与严格尾组边界安全**：
   - 采用 `UbArena`（190 KiB UB 安全上限，零 `TPipe` 固定开销）与底层 CCE 原语；正向转置通过 `ZeroUbTail` / `ZeroUbTailVec` 对不足 32 行的尾组显式清零无效 lane（不依赖输出缓冲区初值）；反转置严格按有效行数 `n` 输出并忽略输入无效填充位；32B 对齐区间走全速 `copy_gm_to_ubuf` / `copy_ubuf_to_gm`，非对齐尾块使用 `align_b8` 精确搬运，零 workspace，确保全规格 $N \in [1, 2^{20}]$ 逐位精确。

## 工程结构

- `op_host/`：算子原型注册（`bit_plane_transform_def.cpp`）、InferShape（`bit_plane_transform_infershape.cpp`）与核数/分块/模板键自适应 Tiling 实现（`bit_plane_transform_tiling.cpp`）。
- `op_kernel/`：Ascend C Device 侧多引擎高性能 Kernel 实现（`bit_plane_transform.h`、`bit_plane_transform.cpp`）、紧凑 Tiling 描述符（`bit_plane_transform_tiling_data.h`）与 348 路 `ASCENDC_TPL` 模板键定义（`bit_plane_transform_tiling_key.h`）。
- `build.sh`、`CMakeLists.txt`：自定义算子包构建脚本与 CMake 配置。
- `examples/`、`samples/`、`tests/ut/`：ACLNN 调用验证示例、NumPy 精确参考实现及单元测试框架。

## 构建与运行说明

加载 CANN 9.0.0（或 9.1.0）环境并确保安装 `numpy` 后，可按如下命令构建与验证：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash build.sh -j4                  # 构建自定义算子 RUN 包
DEVICE_ID=0 bash build.sh -j4 -e   # 构建、安装并在 NPU 上运行示例比对输出
```

如需运行本地 UT（需提供本地 GoogleTest 与 `nlohmann/json` 头文件路径）：

```bash
NLOHMANN_JSON_INCLUDE_DIR=/path/to/json/include GTEST_SOURCE_DIR=/path/to/googletest bash build.sh -j4 -u
```
