# ConfusionMulGrad

2026 年 10–11 月 CANN 算子天梯赛（October）获奖参赛工程。GitCode 提交账号：`lqx123123`（CANNJudge 昵称：`judgeuser`），在官方[获奖名单](https://competition.gitcode.com/competition/2057085957316272129/winner-list)中获得第 1 名。

## 来源与评测记录

- 赛题说明：[题目说明](../../README.md)
- 评测链接：[CANNJudge #1640686](https://cannjudge.cn/public/ladder_october/confusionmulgrad/submission/6b0c5c3d85ad43bbe0c75fc3)
- 成绩结果：官方最终获奖第 1 名（封榜榜单第 1 名，封榜得分 `95.33`，15/15 个测试点全部通过，`valid=true`，提交时间 `2026-11-30 01:09:17 CST`）。
- 15 个测试点耗时（us）：`1.31 / 1.69 / 1.79 / 2.24 / 2.68 / 4.14 / 22.96 / 74.34 / 140.42 / 144.96 / 1428.82 / 718.48 / 63.98 / 1598.98 / 1428.28`（总计 `5635.07` us）。
- 源码一致性：工程内 43 个原始文件（含 `CMakeLists.txt`、`build.sh`、`op_host/`、`op_kernel/`、`examples/` 与 `tests/ut/`）均直接导出自线上计榜评测 `#1640686`，逐文件 SHA-256 100% 一致，未做额外修改。

## 核心技术方案

- **共享操作数片上复用**：`input1` 单次搬入片上 UB 同时复用于 `output0 = input0 * input1` 与 `p = input1 * input2` 两路乘法，减少 Global Memory 往返读取，所有归约累加严格保持 FLOAT32 精度。
- **9 路径编译期 TilingKey 调度（7 个 `AIV_ONLY` + 2 个 `MIX_AIV_1_0`）**：按归约轴 `axis`（`[1]` 行归约、`[0]` 列归约、`[0,1]` 全归约）、dtype（`float16` / `float32`）与张量规模在 Host 侧动态分发至小形状单核、多核单块行归约、多核批处理行归约、流式长行归约、列切分无同步列归约、行切分跨核汇总列归约及多核全归约路径。
- **紧凑 TilingData 与访存流水优化**：Host 侧按物理 AIV 核数动态拓扑切分并将 TilingData 压缩在 24 字节以内；大尺寸场景启用双缓冲流式搬运与多核协同归约，提升整体带宽利用率。

## 工程结构与运行说明

- `op_host/`：算子原型注册（`confusion_mul_grad_def.cpp`）、InferShape（`confusion_mul_grad_infershape.cpp`）与模块化多路径 Host Tiling（`confusion_mul_grad_tiling.cpp`、`cmg_host_*.h`）。
- `op_kernel/`：Ascend C 融合算子 Device 侧多调度模式 Kernel 实现（`confusion_mul_grad.cpp`、`confusion_mul_grad.h`、`cmg_row*.h`、`cmg_col.h`、`cmg_all.h`、`confusion_mul_grad_common.h`）、TilingData 与 TilingKey 定义。
- `build.sh`、`CMakeLists.txt`：自定义算子包构建脚本与 CMake 配置。
- `examples/`、`tests/ut/`：ACLNN 调用验证示例与赛题模板自带单元测试。

在已配置 CANN 环境的昇腾设备上构建与运行示例：

```bash
bash build.sh
bash build/custom_opp_*.run
cd examples && bash run.sh
```
