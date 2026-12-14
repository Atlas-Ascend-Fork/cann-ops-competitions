# FlashAttention算子

**难度系数：5**

## 一、赛题背景

FlashAttention是自注意力计算的核心算子，将注意力打分矩阵按块（tile）在线计算，避免实例化完整的 $O(S^2)$ 注意力矩阵，显著降低显存占用并提升访存效率，广泛应用于大语言模型、长序列建模等场景。本题要求基于PyTorch中`torch.nn.functional.scaled_dot_product_attention`的核心业务逻辑，采用Ascend C编程语言进行算子原生开发，在昇腾NPU硬件上实现一款高性能的FlashAttention算子。

## 二、算子功能描述

实现的FlashAttention算子需完成以下核心计算：

1. **缩放点积**: 对查询 $Q$ 与键 $K$ 的转置做矩阵乘，得到形状为 $B \times N \times S \times S$ 的注意力打分，并乘以缩放因子 `softmax_scale`。
2. **掩码处理**: 若 `is_causal` 为真，屏蔽上三角（未来位置）；若提供 `attn_mask`，则将其加性叠加到打分上。
3. **稳定Softmax**: 在最后一维（key 维）做数值稳定 softmax，得到注意力概率。
4. **加权求和**: 用注意力概率对值 $V$ 做加权求和，得到 $B \times N \times S \times D$ 输出。

算子的核心难点在于：在线 softmax 的数值稳定性、大 head_dim 下矩阵乘的 tiling 切分、因果掩码与加性掩码的高效处理，以及多核并行时的负载均衡。

## 三、核心定义与约束

### 3.1 参考算子

PyTorch原生算子：`torch.nn.functional.scaled_dot_product_attention`

等价python实现：
```python
import torch


def flash_attention_ref(q, k, v, attn_mask=None, softmax_scale=None, is_causal=False):
    # q, k, v: (B, N, S, D)
    B, N, S, D = q.shape
    if softmax_scale is None:
        softmax_scale = 1.0 / (D ** 0.5)
    scores = torch.matmul(q, k.transpose(-1, -2)) * softmax_scale
    if is_causal:
        causal = torch.triu(torch.ones(S, S, dtype=torch.bool, device=q.device), diagonal=1)
        scores = scores.masked_fill(causal, float("-inf"))
    if attn_mask is not None:
        scores = scores + attn_mask
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v)
    return out.contiguous()
```

### 3.2 数学公式

设 $Q, K, V \in \mathbb{R}^{B \times N \times S \times D}$，缩放因子 $\alpha$（`softmax_scale`），加性掩码 $M$（可选）：

$$
S_{attn} = \alpha \cdot Q K^{\top} + M
$$

$$
P = \mathrm{softmax}(S_{attn})
$$

$$
O = P V
$$

其中 softmax 沿最后一维（key 维）计算。

### 3.3 输入输出与属性总览

| 类型 | 参数名 | 类型 | 维度形状 | 支持数据类型 | 数据格式 | 备注 |
|------|--------|------|----------|--------------|----------|------|
| 输入 | q | required | (B, N, S, D) | float16, float32 | ND | 查询张量 |
| 输入 | k | required | (B, N, S, D) | float16, float32 | ND | 键张量 |
| 输入 | v | required | (B, N, S, D) | float16, float32 | ND | 值张量 |
| 输入 | attn_mask | optional | (B, 1, S, S) | float16, float32 | ND | 加性掩码，非正值，越负越接近屏蔽 |
| 属性 | softmax_scale | float | - | - | - | 缩放因子，≤0 表示使用默认值 $1/\sqrt{D}$ |
| 属性 | is_causal | bool | - | - | - | 是否应用因果掩码 |
| 输出 | out | required | (B, N, S, D) | float16, float32 | ND | 注意力输出，dtype 与 q 一致 |

### 3.4 关键输入约束

- **数据类型**: float16, float32

- **维度场景**: 4维 (B, N, S, D)

- **维度取值范围(均为正整数)**:
  - batch：B ∈ [1, 16]
  - head 数：N ∈ [1, 32]
  - 序列长度：S ∈ [1, 4096]
  - head dim：D ∈ {16, 32, 64, 72, 128, 256}

- **其他约束**:
  - q、k、v 的 (B, N, S) 三维必须一致
  - q、k、v 的 dtype 必须一致，输出 dtype 与 q 一致
  - attn_mask 为可选输入，形状 (B, 1, S, S)，仅部分用例提供
  - softmax_scale ≤ 0 时取默认值 $1/\sqrt{D}$

### 3.5 核心属性说明

- **softmax_scale**（float，默认0.0）: 注意力打分的缩放因子；取值 ≤ 0 时使用默认值 $1/\sqrt{D}$
- **is_causal**（bool，默认False）: 是否应用因果掩码，为真时屏蔽位置 $j > i$ 的打分

### 3.6 输出严格要求

- 输出 `out` 形状为 (B, N, S, D)，dtype 与输入 q 一致
- 输出不得包含 NaN 或 Inf
- 输出内存布局为连续的 ND

### 3.7 特殊值处理规则

- **因果掩码**: 位置 $j > i$ 的打分置为大负值，softmax 后对应概率为 0
- **加性掩码**: `attn_mask` 为非正加性项，数值越负表示越接近屏蔽；提供时直接与打分相加
- **全屏蔽行**: 若某一行所有位置均被屏蔽，softmax 结果退化为均匀分布（通过减去行最大值保证数值稳定，不得产生 NaN）

## 四、规则要求

1. **数据类型**: 支持 float16、float32 输入，内部计算建议以 float32 进行以保证精度。
2. **掩码支持**: 必须支持 `is_causal` 因果掩码与可选 `attn_mask` 加性掩码，且两者可同时生效。
3. **数值稳定**: softmax 必须采用减去行最大值的稳定实现，全屏蔽行不得输出 NaN/Inf。
4. **精度一致**: 输出结果需与 PyTorch 参考实现逐元素比对通过。
5. **性能要求**: 建议采用分块（tiling）与在线 softmax 方案，避免实例化完整 $S \times S$ 矩阵。
6. **接口一致**: 输入输出 shape、dtype、属性语义须与本题定义完全一致。

## 五、精度判断规则

精度要求：计算结果需满足以下精度误差要求：

- float32：相对误差 < 1e-4，绝对误差 < 1e-4（双万分之一精度）
- float16、bfloat16：相对误差 < 1e-3，绝对误差 < 1e-3（双千分之一精度）
- int32：要求计算结果完全准确，无误差

本题输出与 q 同 dtype（float16/float32），内部在线 softmax 全部以 FLOAT32 计算、最终单次 cast 输出；输出不得包含 NaN 或 Inf（含全屏蔽行场景）。

## 六、示例说明

**示例1**: 小规模因果注意力，`q/k/v` 形状 (1, 2, 8, 16)，float16，`is_causal=True`，`softmax_scale` 取默认值。用于验证最小规模下因果掩码与默认缩放的正确性。

**示例2**: 中等规模带掩码注意力，`q/k/v` 形状 (4, 8, 128, 64)，float32，`attn_mask` 形状 (4, 1, 128, 128)，`is_causal=False`，`softmax_scale=0.125`。用于验证加性掩码路径。

**示例3**: 真实场景长序列注意力，`q/k/v` 形状 (8, 8, 512, 128)，float16，`is_causal=True`，`softmax_scale` 取默认值 $1/\sqrt{128}$。对应常见大模型 head_dim=128 的配置，用于验证大规模 tiling 与性能。
