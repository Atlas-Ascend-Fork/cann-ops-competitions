# ConvTranspose2D算子

**难度系数：5**

## 一、赛题背景

转置卷积（Transposed Convolution，又称反卷积 Deconvolution、分数步长卷积 Fractionally-Strided Convolution）是卷积神经网络中实现**上采样**的核心算子，广泛用于图像分割（如 FCN、U-Net）、生成对抗网络（GAN 的生成器）、目标检测（特征金字塔上采样）等场景。

与标准卷积"滑窗求和 → 缩小尺寸"的方向相反，转置卷积通过在学习到的权重上"散布"输入像素，将一个低分辨率特征图放大到高分辨率。它是标准卷积在反向传播意义下的"转置"操作，但**本身仍是一个可学习的前向算子**（`torch.nn.ConvTranspose2d`）。

本题聚焦于二维转置卷积部分（ConvTranspose2D，`groups = 1`），要求基于 PyTorch 中 `torch.nn.ConvTranspose2d` 的核心业务逻辑，采用 Ascend C 编程语言进行算子原生开发，在昇腾 NPU 硬件上实现一款高性能的 ConvTranspose2D 算子。

## 二、算子功能描述

实现的 ConvTranspose2D 算子需完成以下核心计算：

1. **输出尺寸扩展**：由输入尺寸 $H_{in}$/$W_{in}$ 与 `stride`、`padding`、`output_padding`、`dilation` 联合决定放大后的输出尺寸 $H_{out}$/$W_{out}$（通常 $H_{out} > H_{in}$）。
2. **转置卷积散布**：对每个输入像素，按步长 `stride` 将其与卷积核权重相乘的结果"散布"（scatter-add）到输出的相应位置；多个输入像素可能累加到同一输出位置，形成跨输入元素的重叠累加。
3. **偏置叠加**：将 per-output-channel 偏置 `b` 加到对应输出通道的所有元素上。

算子的核心难点在于：转置卷积的**散布累加**范式与 Cube 单元的原生矩阵乘方向相反（输出侧存在多输入贡献的原子累加），难以直接映射为单次 GEMM；`stride > 1` 时输入元素间需要"插零"（等效分数步长），输出相邻位置的数据依赖关系交错；此外 `output_padding` 引入不对称的输出边界，需合理的 Tiling 分块与多核流水设计。

## 三、核心定义与约束

### 3.1 参考算子

PyTorch 原生算子：`torch.nn.ConvTranspose2d`（`groups = 1`）

等价 torch 实现：

```python
import torch
import torch.nn.functional as F


def conv_transpose2d(x, w, b=None, stride=1, padding=0, output_padding=0, dilation=1):
    # x: (N, C_in, H_in, W_in), w: (C_in, C_out, kH, kW), b: (C_out,)
    # 转置卷积 = 插零上采样 + 步长 1 滑窗加权求和 + 按 padding 裁剪 + 叠偏置
    return F.conv_transpose2d(
        x.float(), w.float(),
        None if b is None else b.float(),
        stride=stride, padding=padding,
        output_padding=output_padding, dilation=dilation,
    ).to(x.dtype)
```

### 3.2 数学公式

#### 3.2.1 输出尺寸计算

转置卷积输出尺寸由输入尺寸 $H_{in}$/$W_{in}$、卷积核尺寸 $k_H$/$k_W$、步长 $\mathit{stride}$、填充量 $\mathit{padding}$、输出填充量 $\mathit{output\_padding}$ 和膨胀率 $\mathit{dilation}$ 共同决定：

$$H_{out} = (H_{in} - 1) \cdot \mathit{stride} - 2 \cdot \mathit{padding} + \mathit{dilation} \cdot (k_H - 1) + \mathit{output\_padding} + 1$$

$$W_{out} = (W_{in} - 1) \cdot \mathit{stride} - 2 \cdot \mathit{padding} + \mathit{dilation} \cdot (k_W - 1) + \mathit{output\_padding} + 1$$

公式含义：$(H_{in} - 1) \cdot \mathit{stride}$ 表示把 $H_{in}$ 个输入元素按 $\mathit{stride}$ 步长摊开后的跨度；减去 $2 \cdot \mathit{padding}$ 表示在输出两侧裁剪掉对应量的边界；加上 $\mathit{dilation} \cdot (k_H - 1)$ 为卷积核（膨胀后）覆盖的额外跨度；$\mathit{output\_padding}$ 仅在输出末端额外追加零填充行/列（不改变有效计算，只增大输出尺寸）；最后的 $+1$ 为端点闭合修正。

#### 3.2.2 转置卷积计算（分数步长形式）

转置卷积可等价视作一个**分数步长卷积**：先在输入元素之间插入 $\mathit{stride} - 1$ 个零（插零上采样），再以步长 1 与卷积核做滑窗加权求和，最后按 `padding` 裁剪。其逐元素计算可写为聚合（gather）形式：

$$y_{n,co,oh,ow} = b_{co} + \sum_{kh=0}^{k_H-1} \sum_{kw=0}^{k_W-1} \sum_{ci=0}^{C_{in}-1} x_{n,ci,ih,iw} \cdot w_{ci,co,kh,kw}$$

其中采样位置 $(ih, iw)$ 由输出位置 $(oh, ow)$、卷积核偏移 $(kh, kw)$、步长、填充量与膨胀率联合反解得到：

$$ih = \frac{oh + \mathit{padding} - kh \cdot \mathit{dilation}}{\mathit{stride}}$$

$$iw = \frac{ow + \mathit{padding} - kw \cdot \mathit{dilation}}{\mathit{stride}}$$

**仅当 $ih$、$iw$ 均为整数且满足 $0 \le ih < H_{in}$、$0 \le iw < W_{in}$ 时，该 $kh,kw,ci$ 项才计入求和**，否则贡献为 0。

**公式逐项说明**：

| 符号 | 含义 |
|------|------|
| $y_{n,co,oh,ow}$ | 输出张量在 batch $n$、输出通道 $co$、空间位置 $(oh, ow)$ 处的值 |
| $b_{co}$ | 输出通道 $co$ 的偏置（若未提供则视为 0） |
| $kh, kw$ | 卷积核在 H、W 方向的索引，分别取 $0, 1, \dots, k_H-1$ 与 $0, 1, \dots, k_W-1$ |
| $ci, co$ | 输入通道索引 $ci$ 与输出通道索引 $co$，分别取 $0, \dots, C_{in}-1$ 与 $0, \dots, C_{out}-1$ |
| $x_{n,ci,ih,iw}$ | 输入在通道 $ci$ 上、空间位置 $(ih, iw)$ 处的值 |
| $w_{ci,co,kh,kw}$ | 权重在输入通道 $ci$、输出通道 $co$、空间偏移 $(kh, kw)$ 处的值 |
| $ih, iw$ | 反解出的输入采样位置，须为整数且落在有效范围内 |

**计算过程解读**：

1. **反解采样位置**：对输出位置 $(oh, ow)$ 与卷积核偏移 $(kh, kw)$，反解其在输入中的对应位置 $(ih, iw)$。由于输出元素间间隔为 $\mathit{stride}$（插零），$ih$ 只有在 $(oh + \mathit{padding} - kh \cdot \mathit{dilation})$ 能被 $\mathit{stride}$ 整除时才对应一个真实输入元素，否则对应"插入的零"，该项不贡献。

2. **跨通道加权**：转置卷积与深度卷积相反，输出通道 $co$ 接收来自**所有输入通道** $ci$ 的贡献，权重 $w$ 的第 0、1 维分别为 $C_{in}$、$C_{out}$，即完整的跨通道矩阵乘。

3. **重叠累加**：同一输出位置 $(oh, ow)$ 可能被多个不同的 $(ci, kh, kw, ih, iw)$ 组合命中——这是转置卷积与标准卷积的本质区别，标准卷积是"多读一写"的滑窗归约，转置卷积是"多写一"的散布累加。

4. **叠加偏置**：所有贡献项累加完成后，将 per-output-channel 偏置 $b_{co}$ 加到输出上。

#### 3.2.3 散布（scatter）等价形式

上述聚合形式等价于从输入侧出发的散布形式：每个输入元素 $x_{n,ci,ih,iw}$ 对输出位置

$$oh = ih \cdot \mathit{stride} - \mathit{padding} + kh \cdot \mathit{dilation}, \qquad ow = iw \cdot \mathit{stride} - \mathit{padding} + kw \cdot \mathit{dilation}$$

贡献 $x_{n,ci,ih,iw} \cdot w_{ci,co,kh,kw}$，仅当 $(oh, ow)$ 落在 $[0, H_{out}) \times [0, W_{out})$ 内时有效。该形式更直观地刻画了"插零 → 卷积"的上采样过程，也是并行实现时最常采用的分块视角。

### 3.3 输入输出与属性总览

| 类型 | 参数名 | 类型 | 维度形状 | 支持数据类型 | 数据格式 | 备注 |
|------|--------|------|----------|--------------|----------|------|
| INPUT(必选) | x | tensor | (N, C_in, H_in, W_in) | float16, float32 | ND | 输入张量 |
| INPUT(必选) | w | tensor | (C_in, C_out, kH, kW) | float16, float32 | ND | 转置卷积权重，与 x 同 dtype |
| INPUT(可选) | b | tensor | (C_out,) | float32 | ND | per-output-channel 偏置，默认全零 |
| OUTPUT(输出) | y | tensor | (N, C_out, H_out, W_out) | float16, float32 | ND | 转置卷积输出，与 x 同 dtype |

### 3.4 关键输入约束

- **数据类型**: x、w 支持 float16 / float32 且必须一致；b 固定为 float32。
- **维度场景**: 4 维 (N, C, H, W)。
- **维度取值范围(均为正整数)**:
  - N（batch）：N ∈ [1, 4096]
  - C_in / C_out（通道）：C_in, C_out ∈ [1, 4096]
  - H_in / W_in（空间维度）：H_in, W_in ∈ [1, 1024]
  - kH / kW（卷积核尺寸）：kH, kW ∈ [1, 15]
- **其他约束**: 不支持空 Tensor；w 的第 0 维必须与 C_in 一致，第 1 维必须与 C_out 一致；b 的维度必须与 C_out 一致（当提供时）；`output_padding` 必须满足 `output_padding < stride` 或 `output_padding < dilation`（与 PyTorch 一致，防止输出尺寸在多组参数间退化出歧义）。

### 3.5 核心属性说明

| 属性名 | 类型 | 必选/可选 | 默认值 | 说明 |
|--------|------|-----------|--------|------|
| stride | int | 可选 | 1 | 输入元素在输出上的滑动步长（上采样倍率，H、W 方向相同） |
| padding | int | 可选 | 0 | 输出侧裁剪量（H、W 方向相同） |
| output_padding | int | 可选 | 0 | 输出末端额外零填充量（仅影响输出尺寸，H、W 方向相同） |
| dilation | int | 可选 | 1 | 卷积核膨胀率（H、W 方向相同） |

### 3.6 输出严格要求

- **形状约束**: y 的 shape 为 (N, C_out, H_out, W_out)，其中 H_out、W_out 由 3.2 公式确定。
- **类型约束**: y 与 x 同 dtype（float16/float32）。
- **数值等价**: 输出结果应与参考实现（上述 torch 参考实现）的计算结果在精度允许范围内一致。

### 3.7 特殊值处理规则

- **output_padding 区域**: 额外填充的输出行/列不接收任何输入贡献，其值仅来自偏置（无偏置时为 0）。
- **无效采样位置**: 反解出的 $ih$/$iw$ 非整数或越界时，该卷积核位置不贡献到输出。
- **偏置为空**: 当未提供偏置 b 时，输出仅含转置卷积加权求和结果，不加偏置。
- **dilation > 1**: 膨胀卷积核在空间上稀疏采样，等效卷积核尺寸为 `dilation * (k - 1) + 1`。

## 四、规则要求

1. **数值一致性规则**: 给定相同输入，算子多次执行结果应完全一致（确定性算子，不含随机性）。

2. **精度要求**: 计算结果与更高精度参考实现相比需满足第五节的精度判断规则。

3. **性能要求**: 在保证数值正确性的前提下，充分利用 NPU 硬件特性：
   - 合理设计散布累加的数据搬运与 Tiling 分块策略，避免对同一输出位置的原子写冲突或重复搬运
   - 支持向量化计算，合理利用 Cube（im2col + GEMM 转置方向）或 Vector（直接散布卷积）计算单元
   - 优化内存访问模式，减少 GM 与 UB 之间的数据搬运
   - 合理利用多核并行，沿 batch 和/或输出通道维分配任务，妥善处理重叠累加
   - 鼓励使用 Double Buffer / Ping-Pong 机制实现计算与搬运流水重叠
   - 代码质量：正确使用 AscendC API；Tiling 策略合理（多核负载均衡、UB 内存不溢出）；代码可读性与注释完整性

## 五、精度判断规则

精度要求：计算结果需满足以下精度误差要求：

- float32：相对误差 < 1e-4，绝对误差 < 1e-4（双万分之一精度）
- float16、bfloat16：相对误差 < 1e-3，绝对误差 < 1e-3（双千分之一精度）
- int32：要求计算结果完全准确，无误差

本题输出与输入同 dtype（float16/float32），全部中间计算在 FLOAT32 中完成后单次 cast 输出，满足上述双万分之一/双千分之一误差要求。

## 六、示例说明

**示例1**: 小规模示例

- 输入 x: shape=(1, 4, 8, 8), dtype=float32
- 权重 w: shape=(4, 4, 3, 3), dtype=float32
- 偏置 b: shape=(4,), dtype=float32
- 属性: stride=1, padding=0, output_padding=0, dilation=1
- 计算过程: stride=1、padding=0 时输出尺寸放大为 (8-1)+3 = 10，4 通道跨通道加权
- 输出: y shape=(1, 4, 10, 10)

**示例2**: 中等规模示例

- 输入 x: shape=(2, 32, 32, 32), dtype=float32
- 权重 w: shape=(32, 32, 3, 3), dtype=float32
- 偏置 b: shape=(32,), dtype=float32
- 属性: stride=2, padding=1, output_padding=1, dilation=1
- 计算过程: stride=2 实现 2 倍上采样，输出尺寸为 32×2 = 64
- 输出: y shape=(2, 32, 64, 64)

**示例3**: 真实场景示例

- 输入 x: shape=(1, 64, 64, 64), dtype=float32（语义分割解码器上采样层）
- 权重 w: shape=(64, 32, 5, 5), dtype=float32
- 偏置 b: shape=(32,), dtype=float32
- 属性: stride=2, padding=2, output_padding=1, dilation=1
- 计算过程: 5×5 卷积核、2 倍上采样，输出尺寸放大为 128×128，总计算量约 1×64×64×64×32×5×5 ≈ 2.1 亿 MACs
- 输出: y shape=(1, 32, 128, 128)
