# QuantBatchMatmulV3的K-C量化场景性能优化

2026 年 10-11 月 CANN 算子天梯赛（October）获奖参赛工程。参赛昵称：`小步舞曲`；GitCode 提交账号：`Delicate02`。

## 来源与评测记录

- 评测链接：[CANNJudge #1652505](https://cannjudge.cn/public/ladder_october/cube2/submission/6b0d201d85ad43bbe0ceef4f)
- 成绩结果：15/15 个测试点全部通过（`valid=true`，榜单封榜得分 `89.12`，15 题设备侧总耗时 `404.85 us`）。
- 源码一致性：工程内 42 个原始文件（含 `op_host/`、`op_kernel/`、构建脚本、示例及平台测试文件）与该次线上获奖评测版本逐文件 SHA-256 100% 一致，未做额外修改。

## 实现概述

面向小 M/N、大 K 的 QuantBatchMatmulV3 K-C 量化场景的高性能 Ascend C 算子实现，结合核间 Split-K/Split-N 并行划分、片上驻留与双缓冲流水、以及 scale/pertokenScale 链式融合后处理。

## 工程结构

- `op_host/`：算子原型注册、InferShape 与面向小 M/N、大 K 场景的动态 Tiling 策略。
- `op_kernel/`：Ascend C Device 侧多路径 Split-K/直读/驻留 GEMV 矩阵乘与融合量化 Kernel 实现、Tiling 数据结构与 TilingKey 定义。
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
