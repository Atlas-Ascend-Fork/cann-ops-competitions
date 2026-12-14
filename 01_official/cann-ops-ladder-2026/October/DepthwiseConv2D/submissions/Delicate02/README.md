# DepthwiseConv2D

2026 年 10-11 月 CANN 算子天梯赛（October）获奖参赛工程。参赛昵称：`小步舞曲`；GitCode 提交账号：`Delicate02`。

## 来源与评测记录

- 评测链接：[CANNJudge #1654472](https://cannjudge.cn/public/ladder_october/depthwiseconv2d/submission/6b0d3a0485ad43bbe022a80a)
- 成绩结果：15/15 个测试点全部通过（`valid=true`，榜单封榜得分 `87.37`，15 题设备侧总耗时 `207.10 us`）。
- 源码一致性：工程内 38 个原始文件（含 `op_host/`、`op_kernel/`、构建脚本、示例及平台测试文件）与该次线上获奖评测版本逐文件 SHA-256 100% 一致，未做额外修改。

## 实现概述

针对 Ascend 910B 架构深度优化的 DepthwiseConv2D Ascend C 算子实现，覆盖小核高并行分块、通用 8-bank HBM 循环相位错峰、MTE2/Vector/Cube 流水重叠与动态 shape 泛化路径。

## 工程结构

- `op_host/`：算子原型注册、InferShape、多场景动态 Tiling 规划（含 `dw_plan.h`）。
- `op_kernel/`：Ascend C Device 侧多路径 Kernel 实现（`dw_compute_impl.h`、`dw_cube_impl.h`、`dw_device_impl.h` 等）、Tiling 数据结构与 TilingKey 定义。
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
