# FlashAttention

2026 年 CANN 算子天梯赛 10–11 月赛，北枝 的队伍（GitCode 账号 `will09`，CANNJudge 账号 `北枝`）获[第三名](https://competition.gitcode.com/competition/2057085957316272129/winner-list)。

[题目说明](../../README.md) · [CANNJudge 提交 #1557822](https://cannjudge.cn/public/ladder_october/flashattention/submission/6b07f8f285ad43bbe0adf48e)，15 个测试用例全部通过。

## 实现

算子对形状为 [B, H, S, D] 的 Q、K、V 计算缩放点积注意力，支持加性掩码和因果掩码。Host 根据数据类型、序列长度、头维度和掩码选择分块方式。长序列按块计算注意力分数，更新每行的最大值与归一化因子，并累加 V 的加权结果。

`op_host/` 包含算子注册、输出形状推导和分块逻辑，`op_kernel/` 包含 Ascend C 内核及分块参数定义。

## 构建与运行

在已加载 CANN 环境变量的 Linux 环境中，进入本目录执行以下命令。构建脚本默认面向 Ascend 910B，生成的算子包位于 `build/`。

```bash
bash build.sh
```

`tests/ut/` 和 `examples/` 分别提供赛题模板的单元测试和 ACLNN 示例。运行示例需要可用的 NPU。

```bash
bash build.sh -u
bash build.sh -e
```
