# QuantBatchMatmulV3的K-C量化场景末维上限约束消除

2026 年 10-11 月 CANN 算子天梯赛（October）获奖参赛工程。参赛昵称：`小步舞曲`；GitCode 提交账号：`Delicate02`。

## 来源与评测记录

- 评测链接：[CANNJudge #1653756](https://cannjudge.cn/public/ladder_october/cube1/submission/6b0d316f85ad43bbe005e627)
- 成绩结果：15/15 个测试点全部通过（`valid=true`，榜单封榜得分 `79.57`，15 题设备侧总耗时 `851.08 us`）。
- 源码一致性：工程内 54 个原始文件（含 `op_host/`、`op_kernel/`、构建脚本、示例及平台测试文件）与该次线上获奖评测版本逐文件 SHA-256 100% 一致，未做额外修改。

## 实现概述

消除 QuantBatchMatmulV3 在 K-C 量化场景下输入末维 65535 上限约束，完整支持二维 ND 输入与 transposeX1/transposeX2 四种组合，通过通用大维度切分归约、多槽位 L1/L2 流水、非对称宽载与 K-half 错峰轮转实现高性能计算。

## 工程结构

- `op_host/`：算子原型注册、InferShape 与覆盖全 transpose 组合及超 65535 维度的动态 Tiling 策略。
- `op_kernel/`：Ascend C Device 侧多路径大维度矩阵乘与链式量化 Kernel 实现、Tiling 数据结构与 TilingKey 定义。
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
