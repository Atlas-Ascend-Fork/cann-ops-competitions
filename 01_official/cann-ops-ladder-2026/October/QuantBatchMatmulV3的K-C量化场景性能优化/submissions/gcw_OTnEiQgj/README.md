# QuantBatchMatmulV3的K-C量化场景性能优化

2026 年 10–11 月 CANN 算子天梯赛（October）参赛工程。GitCode 提交账号：`gcw_OTnEiQgj`（CANNJudge 昵称：`gcw_OTnEiQgj`）。

## 来源与评测记录

- 赛题说明：[题目说明](../../README.md)
- 评测链接：[CANNJudge #1654527](https://cannjudge.cn/public/ladder_october/cube2/submission/6b0d3a9785ad43bbe0248ccf)
- 成绩结果：15/15 个测试点全部通过（`valid=true`，封榜榜单第 3 名，封榜得分 `88.22`，15 题设备侧总耗时 `407.60 us`，提交时间 `2026-11-30 16:57:59 CST`）。
- 15 个测试点耗时（us）：`17.56 / 17.35 / 8.93 / 32.43 / 20.67 / 21.73 / 25.32 / 26.04 / 28.04 / 32.82 / 32.06 / 28.50 / 30.28 / 44.45 / 41.42`。
- 源码一致性：工程内 34 个原始文件（含 `CMakeLists.txt`、`build.sh`、`op_host/`、`op_kernel/`、`examples/` 与 `tests/ut/`）均直接导出自线上最高分评测 `#1654527`，逐文件 SHA-256 100% 一致，未做额外修改，且 `op_host/` 与 `op_kernel/` 源码保持零注释清理状态。

## 实现概述

面向小 `M`/`N`、大 `K` 的 `QuantBatchMatmulV3` K-C（per-token / per-channel）量化场景的高性能 Ascend C 算子实现：

- **8 路径编译期调度（`schMode 0..7`）**：在 `MIX_AIC_1_2` 架构下，根据 `M`/`N`/`K` 维度特征与对齐条件动态选择 `Split-K L1B Stationary`（含直读与 Repack 变体）、`Split-K Tiny-M NN`、`Pure-M Swap Narrow-N`、`Hybrid M=1`、`Split-K Stream Repack`、`Small N<=16 Fast` 及通用回退路径。
- **核间 Split-K 与融合反量化**：通过核间 Split-K 切分充分打满 AIC/AIV 计算与搬运带宽，结合片上缓存驻留、多槽位双缓冲流水及 AIV 侧 `scale` / `pertokenScale` 链式归约融合输出。

## 工程结构

- `op_host/`：算子原型注册（`quant_batch_mat_mul_v3_def.cpp`）、InferShape（`quant_batch_mat_mul_v3_infershape.cpp`）与面向小 `M`/`N` 大 `K` 场景的动态 Tiling 策略（`quant_batch_mat_mul_v3_tiling.cpp`）。
- `op_kernel/`：Ascend C Device 侧多路径 Split-K 矩阵乘与融合反量化 Kernel 实现（`quant_batch_mat_mul_v3.cpp`、`quant_batch_mat_mul_v3.h`）、TilingData 与 TilingKey 定义。
- `build.sh`、`CMakeLists.txt`：自定义算子包构建脚本与 CMake 配置。
- `examples/`、`tests/ut/`：ACLNN 调用示例与赛题模板自带单元测试。

## 构建与运行

在已配置 CANN 环境的昇腾设备上构建与运行示例：

```bash
bash build.sh
cd examples && bash run.sh
```
