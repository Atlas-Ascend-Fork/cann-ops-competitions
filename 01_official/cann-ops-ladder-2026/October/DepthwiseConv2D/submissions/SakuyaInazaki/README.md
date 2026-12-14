# DepthwiseConv2D

2026 年 10-11 月 CANN 算子天梯赛（October）获奖参赛工程。参赛昵称：`Sakimi26`；GitCode 提交账号：`SakuyaInazaki`。

## 来源与评测记录

- 评测链接：[CANNJudge #1618677](https://cannjudge.cn/public/ladder_october/depthwiseconv2d/submission/6b0b362d85ad43bbe088854a)
- 成绩结果：15/15 个测试点全部通过（封榜得分 `55.81`，15 题设备侧总耗时 `264.87 us`）。
- 源码一致性：工程内 44 个原始文件（含 `op_host/`、`op_kernel/`、构建脚本、示例及平台测试文件）与该次线上评测版本逐文件 SHA-256 100% 一致，未做额外修改。

## 实现概述

针对 Ascend 910B 架构设计的通用泛化 DepthwiseConv2D Ascend C 算子实现，全程保持 FP32 累加精度，覆盖以下多路径动态调度架构：

- **AIC + AIV 并发异构路径**：面向 `FP16` 大尺寸 `3x3 s=1` 的无 Img2Col Spatial Toeplitz 异构引擎（`MIX_AIC_1_2`、`schMode 80/81`），以及面向 `FP16` 大核场景的 16 通道 `LoadData3Dv2` 对角 `L0B` Cube 引擎（`schMode 92/93`）。
- **轻量小图与 1x1 专用路径**：`TINY_K3S1_SINGLE`、`TINY_S2D1` 与 `K1` 高并行分块路径，小通道场景通过空间 `hSplits` 充分打满多核并行度。
- **通道向量化与空间流水路径**：`CHANNEL_VEC`（`GuardS1`/`GuardS2`）、`S1_1D`、`S2_CONTIG` 与 `K3S1_CONTIG`（`18U`/`19U`/`3U`）以及通用 `SPATIAL_GEN` 兜底路径，支持 `float16`/`float32`、任意 `stride`/`pad`/`dilation` 与动态 shape。

## 工程结构

- `op_host/`：算子原型注册、InferShape、动态多路径 Tiling 规划。
- `op_kernel/`：Ascend C Device 侧多路径 Kernel 实现（`depthwise_conv2_d_cube_aic.h`、`depthwise_conv2_d_cube_img2col16.h`、`depthwise_conv2_d_cvec.h`、`depthwise_conv2_d_k3s1.h`、`depthwise_conv2_d_s1_1d.h`、`depthwise_conv2_d_s2.h`、`depthwise_conv2_d_tiny.h`、`depthwise_conv2_d_k1.h`、`depthwise_conv2_d_dav.h` 等）、Tiling 数据结构与 TilingKey 定义。
- `build.sh`、`CMakeLists.txt`：工程构建脚本与 CMake 配置。
- `examples/`、`tests/ut/`：ACLNN 调用示例与平台随工程提供的单元测试。

## 构建与运行

加载 Ascend CANN 开发环境脚本后，在本目录执行：

```bash
bash build.sh -j8
```

完成安装后可运行调用示例或单元测试：

```bash
cd examples && bash run.sh
```
