# QuantBatchMatmulV3的K-C量化场景末维上限约束消除

2026 年 10–11 月 CANN 算子天梯赛（October）参赛工程。GitCode 提交账号：`gcw_OTnEiQgj`（CANNJudge 昵称：`gcw_OTnEiQgj`）。

## 来源与评测记录

- 赛题说明：[题目说明](../../README.md)
- 评测链接：[CANNJudge #1652679](https://cannjudge.cn/public/ladder_october/cube1/submission/6b0d22fb85ad43bbe0d77c28)
- 成绩结果：15/15 个测试点全部通过（`valid=true`，封榜榜单第 2 名，封榜得分 `88.77`，15 题设备侧总耗时 `820.93 us`，提交时间 `2026-11-30 15:17:15 CST`）。
- 15 个测试点耗时（us）：`28.54 / 26.26 / 33.22 / 40.17 / 43.15 / 28.84 / 39.85 / 36.66 / 54.13 / 32.65 / 35.46 / 87.42 / 98.48 / 116.59 / 119.51`。
- 源码一致性：工程内 36 个原始文件（含 `CMakeLists.txt`、`build.sh`、`op_host/`、`op_kernel/`、`examples/` 与 `tests/ut/`）均直接导出自线上最高分评测 `#1652679`，逐文件 SHA-256 100% 一致，未做额外修改，且 `op_host/` 与 `op_kernel/` 源码保持零注释清理状态。

## 实现概述

消除 `QuantBatchMatmulV3` 在 K-C 量化场景下输入末维 `65535` 上限约束，支持超长维度（`M` / `N` / `K` > `65535`）与 `transposeX1` / `transposeX2` 全部四种组合：

- **多维切分与全转置组合模板分发（`schMode` × `txCode`）**：在 `MIX_AIC_1_2` 架构下按超大维度方向（`BigK` / `BigM` / `BigN`）及对齐状态分发至 `BigK Aligned Split-K`、`BigK M=1 Hybrid`、`BigK N=1 Swap`、`BigK Repack`、`BigM Resident-B Stream`、`BigN Resident-A Stream`、`Stream Repack Direct-NZ` 以及通用回退路径。
- **单核 128B 槽位调度与 CV 流式协同**：采用每核独立 128 字节 `CoreTilingSlot` 预计算分块参数，结合 L1 多槽位驻留、环形缓冲区流水与 AIV 侧 `scale` / `pertokenScale` 融合反量化，兼顾超长末维通用性与高吞吐。

## 工程结构

- `op_host/`：算子原型注册（`quant_batch_mat_mul_v3_def.cpp`）、InferShape（`quant_batch_mat_mul_v3_infershape.cpp`）与支持超 65535 末维及全转置组合的动态 Tiling 策略（`quant_batch_mat_mul_v3_tiling.cpp`）。
- `op_kernel/`：Ascend C Device 侧大维度 Split-K 与流式 CV 协同 Kernel 实现（`quant_batch_mat_mul_v3.cpp`、`quant_batch_mat_mul_v3.h`、`qbm_bigk.h`、`qbm_stream_cv.h`）、TilingData 与 TilingKey 定义。
- `build.sh`、`CMakeLists.txt`：自定义算子包构建脚本与 CMake 配置。
- `examples/`、`tests/ut/`：ACLNN 调用示例与赛题模板自带单元测试。

## 构建与运行

在已配置 CANN 环境的昇腾设备上构建与运行示例：

```bash
bash build.sh
cd examples && bash run.sh
```
