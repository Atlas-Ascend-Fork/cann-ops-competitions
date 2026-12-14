# MhcSinkhornGrad

2026 年 10–11 月 CANN 算子天梯赛（October）获奖参赛工程。GitCode 提交账号：`lqx123123`（CANNJudge 昵称：`judgeuser`），在官方[获奖名单](https://competition.gitcode.com/competition/2057085957316272129/winner-list)中获得第 1 名。

## 来源与评测记录

- 赛题说明：[题目说明](../../README.md)
- 评测链接：[CANNJudge #1654008](https://cannjudge.cn/public/ladder_october/mhcsinkhorngrad/submission/6b0d34be85ad43bbe010c37c)
- 成绩结果：官方最终获奖第 1 名（封榜榜单第 2 名，封榜得分 `90.17`，15/15 个测试点全部通过，`valid=true`，提交时间 `2026-11-30 16:33:02 CST`）。
- 15 个测试点耗时（us）：`1.30 / 2.75 / 1.98 / 3.26 / 3.71 / 10.13 / 13.83 / 13.76 / 31.29 / 37.73 / 57.68 / 69.94 / 99.64 / 140.78 / 222.91`（总计 `710.69` us）。
- 源码一致性：工程内 45 个原始文件（含 `CMakeLists.txt`、`build.sh`、`op_host/`、`op_kernel/`、`examples/` 与 `tests/ut/`）均直接导出自线上计榜评测 `#1654008`，逐文件 SHA-256 100% 一致，未做额外修改。

## 核心技术方案

- **按矩阵阶数 `n` 分桶的 `AIV_ONLY` 编译期模板调度**：通过 `mhc_sinkhorn_grad_tiling_key.h` 提供面向 `n=4`、`n=6`、`n=8` 及不同批大小 `T` / 迭代轮数 `numIters` 的专用 Kernel 模板，控制单模板指令体积以充分命中片上 L1 I-Cache。
- **模块化分桶 Host Tiling 与动态核数切分**：将 `n=4`、`n=6`、`n=8` 的核间负载均衡与片上分块参数拆分为独立模块（`tiling_n4.h`、`tiling_n6.h`、`tiling_n8.h`），根据平台 AIV 核数自动适配并压缩 Tiling 元数据。
- **片上梯度驻留与向量化迭代反传**：针对小批与大批场景分别采用原生向量路径、SoA 布局变换及快速内联路径（`msg_n4*.h`、`msg_n6*.h`、`msg_n8*.h`），使反向迭代中的梯度全程驻留 UB 并满足 FP32 精度要求。

## 工程结构与运行说明

- `op_host/`：算子原型注册（`mhc_sinkhorn_grad_def.cpp`）、InferShape（`mhc_sinkhorn_grad_infershape.cpp`）与按 `n` 分桶的动态 Tiling 实现（`mhc_sinkhorn_grad_tiling.cpp`、`tiling_*.h`）。
- `op_kernel/`：Ascend C Device 侧多模式 Kernel 实现（`mhc_sinkhorn_grad.cpp`、`mhc_sinkhorn_grad.h`、`msg_*.h`）、TilingData 与 TilingKey 定义。
- `build.sh`、`CMakeLists.txt`：自定义算子包构建脚本与 CMake 配置。
- `examples/`、`tests/ut/`：ACLNN 调用验证示例与赛题模板自带单元测试。

在已配置 CANN 环境的昇腾设备上构建与运行示例：

```bash
bash build.sh
bash build/custom_opp_*.run
cd examples && bash run.sh
```
