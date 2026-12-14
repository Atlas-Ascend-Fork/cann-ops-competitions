# Trace

2026 年 10-11 月 CANN 算子天梯赛（October）获奖参赛工程。参赛账号 / GitCode 提交账号：`seeleawa`。

## 来源与评测记录

- 评测链接：[CANNJudge #1649947](https://cannjudge.cn/public/ladder_october/trace/submission/6b0cffbb85ad43bbe0675cac)
- 成绩结果：15/15 个测试点全部通过，`valid=true`，CANNJudge 榜单得分 `47.13`（提交时间 `2026-11-30 12:46:51 CST`）。
- 15 个测试点耗时（µs）：`1.25 / 1.34 / 1.45 / 1.44 / 1.47 / 2.12 / 2.17 / 2.74 / 2.78 / 3.58 / 4.16 / 4.16 / 4.99 / 5.08 / 6.74`。
- 源码一致性：工程内 11 个核心源码文件（含 `CMakeLists.txt`、`build.sh`、`op_host/` 与 `op_kernel/`）直接取自线上计榜评测 `#1649947`，逐文件 SHA-256 100% 一致，未做额外修改（省略未改动的平台模板 `examples/` 与 `tests/ut/`）。

## 核心优化思路

- **极小规模 AIC 专用快路径**：针对对角线长度 `length == 1`（`Copy`）与 `length == 2`（`Tiny`）场景启用 `ASCENDC_TPL_AIC_ONLY` 路径，降低极小形状的核启动与标量开销。
- **多场景编译期 TilingKey 特化分发**：在 `AIV_ONLY` 路径下，针对 2 的幂几何规模提供 `ShortPower`、`MediumPower`、`LargePower` 编译期常量特化，并对通用尺寸分发至 `Serial`、`Prefetch`、`ParallelRows`、`ParallelResidues` 路径。
- **跨步访存与多核分段归约**：沿步长 `stride = N + 1` 仅收集主对角线元素避免整矩阵搬运，全流程采用 FP32 累加保证精度红线，大规模场景结合多核并行分段归约与核间汇总。

## 工程结构

- `op_host/`：算子原型注册、InferShape 与多场景 Tiling 策略。
- `op_kernel/`：Ascend C 算子 Device 侧多路径实现（`trace.cpp`、`trace.h`）、Tiling 数据结构与 TilingKey 定义。
- `build.sh`、`CMakeLists.txt`：工程构建脚本与配置。
