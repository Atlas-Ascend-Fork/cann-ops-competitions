# QuantMatmulSigmoidMulQuant

2026 年 10–11 月 CANN 算子天梯赛（October）参赛工程。GitCode 提交账号：`gcw_OTnEiQgj`（CANNJudge 昵称：`gcw_OTnEiQgj`）。

## 来源与评测记录

- 评测链接：[CANNJudge #1649145](https://cannjudge.cn/public/ladder_october/quantmatmulsigmoidmulquant/submission/6b0cf3df85ad43bbe0443f16)
- 成绩结果：15/15 个测试点全部通过（`valid=true`，封榜榜单第 2 名，封榜得分 `90.00`，15 题设备侧总耗时 `242.39 us`，提交时间 `2026-11-30 11:56:15 CST`）。
- 15 个测试点耗时（us）：`1.52 / 1.54 / 1.94 / 6.05 / 5.26 / 9.80 / 9.04 / 19.77 / 15.81 / 26.28 / 24.44 / 59.56 / 20.00 / 22.32 / 19.06`。
- 源码一致性：工程内 38 个原始文件（含 `CMakeLists.txt`、`build.sh`、`op_host/`、`op_kernel/`、`examples/` 与 `tests/ut/`）均直接导出自线上最高分评测 `#1649145`，逐文件 SHA-256 100% 一致，未做额外修改，且 `op_host/` 与 `op_kernel/` 源码保持零注释清理状态。

## 实现概述

面向 `INT8 x INT8 -> 反量化 FP16 -> Sigmoid -> 逐元素乘 -> Per-Row 动态量化 INT8` 融合算子的 Ascend C 高性能实现：

- **多调度路径编译期分发**：通过 `schMode`（`0..9`）在编译期区分极小形状 `AIV_ONLY` 路径、紧凑 `MIX_AIC_1_2` 直算路径、面向四种转置组合（`NN` / `TN` / `NT` / `TT`）的面板驻留/双波配对/Deep-K Split-K/长 M 流式流水路径，以及通用分块回退路径。
- **紧凑 24B TilingData 与片上融合流水**：使用紧凑 24 字节 Tiling 结构降低核启动参数读取开销；在 CV 协同框架下将矩阵乘输出直接经片上缓冲区送入 `Sigmoid + Mul + Per-Row Dynamic Quant` 融合后处理，避免中间 FP16 结果写回 Global Memory。

## 工程结构

- `op_host/`：算子原型注册（`quant_matmul_sigmoid_mul_quant_def.cpp`）、InferShape（`quant_matmul_sigmoid_mul_quant_infershape.cpp`）与多模式动态 Tiling 实现（`quant_matmul_sigmoid_mul_quant_tiling.cpp`）。
- `op_kernel/`：Ascend C Device 侧多调度路径融合 Kernel（`quant_matmul_sigmoid_mul_quant.cpp`、`quant_matmul_sigmoid_mul_quant.h`、`qmsmq_prime.h`、`qmsmq_res2m.h`、`qmsmq_small_med.h`、`qmsmq_tall_stream.h`）、TilingData 与 TilingKey 定义。
- `build.sh`、`CMakeLists.txt`：自定义算子包构建脚本与 CMake 配置。
- `examples/`、`tests/ut/`：ACLNN 调用示例与赛题模板自带单元测试。

## 构建与运行

在已配置 CANN 环境的昇腾设备上构建与运行示例：

```bash
bash build.sh
cd examples && bash run.sh
```
