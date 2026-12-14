# FlashAttention

2026 年 10–11 月 CANN 算子天梯赛（October）获奖参赛工程。GitCode 提交账号：`lqx123123`（CANNJudge 昵称：`judgeuser`），在官方[获奖名单](https://competition.gitcode.com/competition/2057085957316272129/winner-list)中获得第 1 名。

## 来源与评测记录

- 赛题说明：[题目说明](../../README.md)
- 评测链接：[CANNJudge #1619364](https://cannjudge.cn/public/ladder_october/flashattention/submission/6b0b45b985ad43bbe0aac7f0)
- 成绩结果：官方最终获奖第 1 名（封榜榜单第 5 名，封榜得分 `73.25`，15/15 个测试点全部通过，`valid=true`，提交时间 `2026-11-29 05:20:57 CST`）。
- 15 个测试点耗时（us）：`1.94 / 2.18 / 4.61 / 6.98 / 13.48 / 13.61 / 22.93 / 70.19 / 20.60 / 37.31 / 48.21 / 114.93 / 131.89 / 117.21 / 181.83`（总计 `787.90` us）。
- 源码一致性：工程内 36 个原始文件（含 `CMakeLists.txt`、`build.sh`、`op_host/`、`op_kernel/`、`examples/` 与 `tests/ut/`）均直接导出自线上计榜评测 `#1619364`，逐文件 SHA-256 100% 一致，未做额外修改。

## 核心技术方案

- **9 路径混合计算模板调度（`AIV_ONLY` / `MIX_AIC_1_1` / `MIX_AIC_1_2`）**：根据数据类型（`float16` / `bfloat16` / `float32`）、序列长度 `S`、头维度 `D`、掩码类型及任务总量，在编译期 TilingKey 中选择极小形状纯 AIV 路径、单次 `S<=64` 1:1 CV 融合路径、小 `S` FP32 1:1 路径、Full-S 1:2 CV 路径或长序列 Head-Resident / Split-S2 CV 路径。
- **紧凑首缓存行 Tiling 读取与 I-Cache 预热控制**：对微小核跳过冗余 `ICachePreLoad` 并在首 32 字节读取后立即完成空闲核早退；对较大 CV 核按需启用 `ICachePreLoad(2)`，降低小形状场景启动与取指开销。
- **Online Softmax 分块融合计算**：长序列场景按块计算注意力分数并在线维护逐行最大值与归一化因子，避免完整注意力矩阵回写 Global Memory，同时支持加性掩码与因果掩码。

## 工程结构与运行说明

- `op_host/`：算子原型注册（`flash_attention_def.cpp`）、InferShape（`flash_attention_infershape.cpp`）与多模式 CV / AIV 调度 Tiling 实现（`flash_attention_tiling.cpp`）。
- `op_kernel/`：Ascend C Device 侧多调度路径 Kernel 实现（`flash_attention.cpp`、`flash_attention.h`、`flash_attention_full_s.h`、`flash_attention_full_s_aiv.h`）、TilingData 与 TilingKey 定义。
- `build.sh`、`CMakeLists.txt`：自定义算子包构建脚本与 CMake 配置。
- `examples/`、`tests/ut/`：ACLNN 调用验证示例与赛题模板自带单元测试。

在已配置 CANN 环境的昇腾设备上构建与运行示例：

```bash
bash build.sh
bash build/custom_opp_*.run
cd examples && bash run.sh
```
