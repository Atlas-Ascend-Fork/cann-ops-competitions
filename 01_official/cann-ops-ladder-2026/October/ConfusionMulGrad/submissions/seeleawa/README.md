# ConfusionMulGrad

2026 年 10-11 月 CANN 算子天梯赛（October）获奖参赛工程。参赛账号 / GitCode 提交账号：`seeleawa`。

## 来源与评测记录

- 评测链接：[CANNJudge #1653088](https://cannjudge.cn/public/ladder_october/confusionmulgrad/submission/6b0d288585ad43bbe0e8dc8e)
- 成绩结果：最终排名第 2 名（榜单得分 `93.39`，15/15 个测试点全部通过，`valid=true`，提交时间 `2026-11-30 15:40:53 CST`）。
- 15 个测试点耗时（µs）：`1.51 / 1.72 / 1.71 / 2.09 / 2.51 / 4.44 / 23.22 / 75.11 / 139.62 / 147.60 / 1452.92 / 734.77 / 65.13 / 1590.23 / 1437.02`。
- 源码一致性：工程内 14 个核心源码文件（含 `CMakeLists.txt`、`build.sh`、`op_host/` 与 `op_kernel/`）与线上计榜评测 `#1653088` 逐文件 SHA-256 100% 一致，未做额外修改（省略未改动的平台模板 `examples/` 与 `tests/ut/`）。

## 核心优化思路

- **共享操作数片上复用**：`input1` 单次搬入 UB 同时复用于 `output0 = input0 * input1` 与 `p = input1 * input2` 两路计算，所有归约累加保持 FLOAT32 精度。
- **多场景编译期 TilingKey 分发**：按 `axis`（行归约 `[1]`、列归约 `[0]`、全归约 `[0,1]`）、dtype（float16/float32）、对齐属性与规模分发至短行单核模板特化（`CMG_SHORT_FLOAT_KEY`）、对齐叶片行归约（`CMG_LEAF_KEY`）、非对齐双核预取行归约（`CMG_FAST_RAGGED_ROWS_FP16`）、流水线列归约（`CMG_COLUMN_KEY` / `CMG_FAST_COLS_FP32`）及大尺寸流式路径。
- **访存与核间协同优化**：小规模场景压缩标量开销与启动核数，大规模场景启用双缓冲流式搬运、L2 `CACHE_MODE_DISABLE` 提示与多核部分和归约汇总。

## 工程结构

- `op_host/`：算子原型注册、InferShape、属性定义与多场景 Tiling 策略。
- `op_kernel/`：Ascend C 融合算子 Device 侧多路径实现（`confusion_mul_grad.cpp`、`confusion_mul_grad.h`、`confusion_mul_grad_fast_rows.h`、`confusion_mul_grad_stream_rows.h`）、Tiling 数据结构与 TilingKey 定义。
- `build.sh`、`CMakeLists.txt`：工程构建脚本与配置。
