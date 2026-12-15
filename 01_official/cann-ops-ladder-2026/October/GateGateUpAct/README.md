# GateGateUpAct

[CANN 算子天梯赛 2026 年 10–11 月赛 · 赛题 3048](https://cannjudge.cn/public/ladder_october/gategateupact) 在 Mate 80 Pro 的 Kirin9030 NPU 上评测，难度系数为 2。

## 计算定义

GateGateUpAct 将前馈网络中的两路门控激活与投影缩放融合到一次内核调用中。第一路计算 SiLU，第二路用指数和 sigmoid 近似 GELU。两路结果相加后与 `up` 逐元素相乘。

```python
import torch


def gate_gate_up_act(gate1, gate2, up):
    t1 = torch.sigmoid(gate1) * gate1
    magnitude = torch.abs(gate2)
    t2 = torch.exp((gate2 - magnitude) * 0.851) * torch.sigmoid(magnitude * 1.702) * gate2
    return (t1 + t2) * up
```

## 输入与输出

| 名称 | 方向 | 数据类型 | 格式 | 含义 |
| --- | --- | --- | --- | --- |
| `gate1` | 输入 | float16 | ND | 第一路门控值 |
| `gate2` | 输入 | float16 | ND | 第二路门控值 |
| `up` | 输入 | float16 | ND | 投影值 |
| `res` | 输出 | float16 | ND | 两路门控激活之和乘以投影值 |

四个张量的形状相同，支持 1 至 4 维，每维长度为 1 至 65,536，总元素数至多为 2³¹ − 1。输入取值范围为 `[-10, 10)`，均为有限值。算子没有额外属性。

Host 负责校验输入、推导输出形状、划分数据块和配置启动参数。Device 在单个 Kernel 内完成全部元素的计算与写回，覆盖末维对齐和非对齐的情形。题面要求 FP16 结果的绝对误差与相对误差均小于 `1e-3`。

## 示例

按上面的 PyTorch 表达式计算一组 FP16 输入，可得到以下结果。

```python
gate1 = torch.tensor([0, 1, -1, 2, -2, 0.5], dtype=torch.float16)
gate2 = torch.tensor([0, 1, -1, 0.5, -2, 3], dtype=torch.float16)
up = torch.tensor([1, 1, 2, 4, -1, 2], dtype=torch.float16)
print(gate_gate_up_act(gate1, gate2, up).tolist())
# [0.0, 1.576171875, -0.8466796875, 8.4453125, 0.302734375, 6.5859375]
```
