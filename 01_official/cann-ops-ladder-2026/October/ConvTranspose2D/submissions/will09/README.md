# ConvTranspose2D

2026 年 CANN 算子天梯赛 10–11 月赛，北枝 的队伍（GitCode 账号 `will09`，CANNJudge 账号 `北枝`）获[第一名](https://competition.gitcode.com/competition/2057085957316272129/winner-list)。

[题目说明](../../README.md) · [CANNJudge 提交 #1643166](https://cannjudge.cn/public/ladder_october/convtranspose2d/submission/6b0c79d885ad43bbe0156526)，15 个测试用例全部通过。

## 实现

算子接收输入 x、卷积核 w 和可选偏置 b，按 stride、padding、output_padding 和 dilation 计算二维转置卷积。Host 根据通道数、卷积核尺寸和步长选择分块方式。对适合 Cube 计算的输入，按输出位置的相位拆分卷积，分别调度各相位的计算和结果写回。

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
