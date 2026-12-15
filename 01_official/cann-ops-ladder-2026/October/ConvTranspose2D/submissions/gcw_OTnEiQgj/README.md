# ConvTranspose2D

2026 年 10–11 月 CANN 算子天梯赛（October）参赛工程。GitCode 提交账号：`gcw_OTnEiQgj`（CANNJudge 昵称：`gcw_OTnEiQgj`）。

## 来源与评测记录

- 赛题说明：[题目说明](../../README.md)
- 评测链接：[CANNJudge #1593294](https://cannjudge.cn/public/ladder_october/convtranspose2d/submission/6b09e88185ad43bbe0d140b2)
- 成绩结果：15/15 个测试点全部通过（`valid=true`，与榜单最高分同为 `70.04` 分，15 题设备侧总耗时 `378.97 us`，提交时间 `2026-11-28 04:30:57 CST`）。
- 15 个测试点耗时（us）：`2.02 / 3.20 / 3.46 / 3.14 / 10.03 / 7.93 / 22.29 / 12.34 / 34.80 / 17.94 / 33.83 / 20.80 / 91.79 / 61.35 / 54.05`。
- 源码一致性：工程内 44 个原始文件（含 `CMakeLists.txt`、`build.sh`、`op_host/`、`op_kernel/`、`examples/` 与 `tests/ut/`）均直接导出自线上评测 `#1593294`，逐文件 SHA-256 100% 一致，未做额外修改，且 `op_host/` 与 `op_kernel/` 源码保持零注释清理状态。

## 实现概述

面向二维转置卷积（`groups = 1`，支持 `float16` / `float32`、可选偏置及通用 `stride` / `padding` / `output_padding` / `dilation`）的 Ascend C 多路径实现：

- **多引擎分族调度**：Host 依据输入/输出通道数、卷积核尺寸、步长与数据类型在编译期 TilingKey（`family` × `layout`）中分发至小形状向量引擎（`CT2D_VECTOR_SMALL`）、通用向量引擎（`CT2D_VECTOR_GENERAL`）、多相 Cube 引擎（`CT2D_POLYPHASE` / `CT2D_POLY_PINNED` / `CT2D_DIRECT_ND`）、空间环形流水引擎（`CT2D_SPATIAL_RING`）、权重流式引擎（`CT2D_STREAM_WEIGHTS`）以及 `stride=1` 双通路引擎（`CT2D_S1_DUAL`）。
- **多相分解与片上驻留**：对适用 Cube 加速的转置卷积按输出相位拆分为无写冲突的子格点矩阵乘，结合权重片上驻留、按行条带分块与 AIV 侧后处理/偏置叠加，减少原子累加与重复搬运开销。

## 工程结构

- `op_host/`：算子原型注册（`conv_transpose2_d_def.cpp`）、InferShape（`conv_transpose2_d_infershape.cpp`）与多引擎动态 Tiling 实现（`conv_transpose2_d_tiling.cpp`）。
- `op_kernel/`：Ascend C Device 侧入口与各引擎 Kernel 实现（`conv_transpose2_d.cpp`、`conv_transpose2_d.h`、`ct2d_*.h`）、TilingData 与 TilingKey 定义。
- `build.sh`、`CMakeLists.txt`：自定义算子包构建脚本与 CMake 配置。
- `examples/`、`tests/ut/`：ACLNN 调用示例与赛题模板自带单元测试。

## 构建与运行

在已配置 CANN 环境的昇腾设备上构建与运行示例：

```bash
bash build.sh
cd examples && bash run.sh
```
