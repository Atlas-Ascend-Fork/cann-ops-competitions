# QuantMatmulSigmoidMulQuant（QMM-Sigmoid-Mul-Quant）算子

**难度系数：3**

## 一、赛题背景

在量化推理和大模型 FFN/门控路径中，INT8 矩阵乘的结果通常需要经过一个轻量
非线性门控，再重新量化为 INT8 供后续算子消费。若将反量化、`sigmoid`、逐元素
乘法、动态量化拆成多个 Kernel，会产生额外的 GM 中间结果读写和 Kernel Launch。

本题要求使用 Ascend C 在 Atlas A2、Atlas A3 训练/推理系列产品上实现一个融合
算子 `QuantMatmulSigmoidMulQuant`。题目只覆盖二维 ND 矩阵和 T-T（per-tensor -
per-tensor）量化，不要求实现 A5 的 MX 量化路径。

## 二、算子功能描述

算子完成下面的固定流水线：

1. 读取两个 INT8 矩阵 `x1`、`x2`，用 INT32 沿 K 轴累加完成矩阵乘；
2. 将矩阵乘结果乘以 `x1Scale[0] * x2Scale[0]`，得到 FP16 中间矩阵；
3. 对完整的 `M*N` 个元素执行 `sigmoid`；
4. 将 sigmoid 结果与原 FP16 矩阵逐元素相乘（即 `sigmoid(x) * x`）；
5. 在整个输出矩阵上求一个动态 per-tensor scale，将 FP16 结果量化为 INT8，
   同时输出该 FLOAT32 scale。

`bias` 参数保留以对齐量化矩阵乘接口，但本题固定为 `null`，不参与任何计算。
`transposeX1`、`transposeX2` 只描述输入的物理存储布局，不改变 T-T scale 的
含义，也不要求参赛者先生成独立的转置副本。

## 三、核心定义与约束

### 3.1 参考接口

```python
def impl(
    x1, x2, x1Scale, x2Scale, bias=None,
    transposeX1=False, transposeX2=False,
):
    ...
    return y, yScale
```

golden 实现见同目录下的 `QuantMatmulSigmoidMulQuant.py`。其中 `bias` 必须为
`None`；JSON 用例用空数组表示这个 null 可选输入。

参考计算（省略输入校验）如下，`a`、`b` 表示按 transpose 属性建立的逻辑矩阵：

```python
import torch


def quant_matmul_sigmoid_mul_quant(a, b, x1Scale, x2Scale):
    acc = torch.matmul(a.to(torch.int32), b.to(torch.int32))     # INT32 精确累加
    merged = x1Scale.float().reshape(-1)[0] * x2Scale.float().reshape(-1)[0]
    h = (acc.float() * merged).to(torch.float16)                 # FP16 舍入点 1

    z = h.float()                                                # 稳定 sigmoid（FP32）
    pos = z >= 0
    sig = torch.empty_like(z)
    sig[pos] = 1.0 / (1.0 + torch.exp(-z[pos]))
    exp_z = torch.exp(z[~pos])
    sig[~pos] = exp_z / (1.0 + exp_z)
    g = sig.to(torch.float16)                                    # FP16 舍入点 2

    u = (g.float() * z).to(torch.float16)                        # FP16 舍入点 3

    amax = u.float().abs().amax()
    scale = amax / 127.0 if amax > 0 else torch.tensor(1.0)
    y = torch.clamp(torch.round(u.float() / scale), -128, 127).to(torch.int8)
    return y, scale.reshape(1)
```

### 3.2 逻辑形状

设 `A`、`B` 是由物理输入按照属性建立的逻辑矩阵：

| 属性 | 物理输入形状 | 逻辑矩阵 |
| --- | --- | --- |
| `transposeX1=False` | `x1.shape=(M,K)` | `A=x1` |
| `transposeX1=True` | `x1.shape=(K,M)` | `A=x1.T` |
| `transposeX2=False` | `x2.shape=(K,N)` | `B=x2` |
| `transposeX2=True` | `x2.shape=(N,K)` | `B=x2.T` |

必须满足 `A.shape=(M,K)`、`B.shape=(K,N)`，最终输出形状为 `(M,N)`。

### 3.3 数学公式

`x1Scale`、`x2Scale` 都是 shape `(1,)` 的 FLOAT32 标量，记为 `s1`、`s2`。
T-T 表示整个矩阵共享一个标量，不表示转置，也不表示按行、按列或按 K 分组。

**阶段一：INT8 矩阵乘（INT32 累加）**

$$
P_{m,n}=\sum_{k=0}^{K-1} A_{m,k}B_{k,n},
\qquad P\in\mathbb{Z}^{M\times N}.
$$

**阶段二：T-T 反量化并落到 FP16**

先按 FLOAT32 语义计算 `s = s1 * s2`，再执行：

$$
H=\operatorname{fp16}(\operatorname{fp32}(P)\times s).
$$

**阶段三：sigmoid 门控**

为了固定硬件中的舍入位置，先把 `H` 转为 FLOAT32 计算 sigmoid，再将 sigmoid
结果落回 FP16：

$$
G=\operatorname{fp16}\left(\frac{1}{1+\exp(-\operatorname{fp32}(H))}\right).
$$

**阶段四：逐元素乘法**

两个 FP16 操作数转为 FLOAT32 相乘，结果再落回 FP16：

$$
U=\operatorname{fp16}(\operatorname{fp32}(G)\times\operatorname{fp32}(H)).
$$

因此本题的激活等价于 SiLU，但必须保留上面两个 FP16 舍入点，不能直接用一次
高精度 `x * sigmoid(x)` 替代。

**阶段五：整个矩阵的动态 per-tensor 量化**

令：

$$
a=\max_{m,n}|\operatorname{fp32}(U_{m,n})|.
$$

当 `a>0` 时：

$$
yScale=[a/127],\qquad
y_{m,n}=\operatorname{clip}\left(\operatorname{rint}(U_{m,n}/yScale[0]),-128,127\right).
$$

当 `a==0`（包括 FLOAT32 下溢为零的情况）时，约定 `yScale=[1.0]`，`y` 全为
零。`rint` 使用 round-to-nearest-even，且顺序固定为 **先舍入、后 clip**。

### 3.4 输入、输出与属性

| 名称 | 方向 | dtype | shape | 说明 |
| --- | --- | --- | --- | --- |
| `x1` | 输入 | INT8 | `(M,K)` 或 `(K,M)` | 由 `transposeX1` 决定物理布局 |
| `x2` | 输入 | INT8 | `(K,N)` 或 `(N,K)` | 由 `transposeX2` 决定物理布局 |
| `x1Scale` | 输入 | FLOAT32 | `(1,)` | x1 的 T（per-tensor）反量化标量 |
| `x2Scale` | 输入 | FLOAT32 | `(1,)` | x2 的 T（per-tensor）反量化标量 |
| `bias` | 可选输入 | null | - | 本题必须为空，不支持 bias |
| `y` | 输出 | INT8 | `(M,N)` | 全矩阵共享 `yScale` 的量化结果 |
| `yScale` | 输出 | FLOAT32 | `(1,)` | 整个 `M*N` 的动态量化 scale |

属性：

| 名称 | dtype | 默认值 | 说明 |
| --- | --- | --- | --- |
| `transposeX1` | BOOL | `false` | 为 true 时 x1 物理存储为 `(K,M)` |
| `transposeX2` | BOOL | `false` | 为 true 时 x2 物理存储为 `(N,K)` |

### 3.5 关键输入约束

- 只支持二维、连续、ND Tensor；不支持 batch、broadcast、空 Tensor 或 NZ 格式。
- `1 <= M,N,K <= 8192`，M/N/K 不要求 16/32 对齐，尾块必须正确处理。
- `x1`、`x2` 支持完整 INT8 值域 `[-128,127]`；矩阵乘必须具有 INT32 精确
  累加语义。题目上限下单点积不会溢出 INT32。
- `x1Scale`、`x2Scale` 必须是连续 FLOAT32、shape `(1,)`、有限且非负；允许任一
  scale 为零。
- `bias` 只能为 `None`；不得偷偷把 bias 当作零向量以外的输入。
- 合法用例保证 FP16 中间结果有限；实现不得产生 NaN 或 Inf。
- 输出 `yScale` 只有一个元素，严禁按行、按列、按 token 或按分组输出多个 scale。

## 四、规则要求与性能方向

1. **计算顺序固定**：INT32 MatMul → FLOAT32 合并 T-T scale → FP16 → sigmoid →
   mul → 全矩阵动态 quant；不得改变舍入位置或把量化提前到激活之前。
2. **量化范围固定**：输入 scale 是反量化乘子；输出使用对称 INT8，零点固定为 0，
   `yScale=max(abs(U))/127`。
3. **融合要求**：建议在同一算子内完成 Cube INT8 MatMul、标量反量化、Vector
   sigmoid/mul、全局 abs-max 归约和 INT8 写回，减少中间矩阵的 GM 往返。
4. **并行与搬运**：针对小矩阵、对齐矩阵、质数尾块以及 M/N/K 上限选择合适的
   tiling；合理使用 Cube、Vector、MTE、Double Buffer/Ping-Pong 和多核归约。
5. **跨平台**：同一题面需在 Atlas A2、Atlas A3 训练/推理系列产品上通过正确性
   测试，平台特定的 tiling 优化允许采用编译期或运行期分支。
6. **性能基线**：以非融合的 QuantMatMul + sigmoid + mul + 全矩阵 quant 四段实现
   总耗时作为基线，融合实现的正确性优先，性能按赛事评测配置计分。

## 五、精度判断规则

精度要求：计算结果需满足以下精度误差要求：

- float32（`yScale` 输出）：相对误差 < 1e-4，绝对误差 < 1e-4（双万分之一精度）
- int8（`y` 输出）：要求计算结果完全准确，无误差（整型输出按"完全准确"口径逐元素整数值一致）

Golden 先按 INT32 精确点积和 FLOAT32 标量合并，再按题面规定的 FP16 舍入点生成
`U`，最后执行 FLOAT32 的全矩阵 abs-max、RNE 和 clip；实现需复现同一舍入位置
（INT8 的舍入输入唯一确定，正常实现可逐元素一致）。`y` 不能出现越过 INT8 饱和
范围的值；`yScale` 必须为有限、非负 FLOAT32，且 shape 固定为 `(1,)`。

## 六、数值示例

### 示例 1：单位合并缩放

取 `M=1,K=2,N=2`：

```text
x1 = [[1, 2]]
x2 = [[1, 0], [0, 1]]
x1Scale = [0.5], x2Scale = [2.0]
```

INT32 点积为 `[[1,2]]`，合并 scale 为 `1`，FP16 矩阵乘结果为 `H=[[1,2]]`。
经过 FP16 sigmoid 和 FP16 mul 后：

```text
G ≈ [[0.731, 0.881]]
U ≈ [[0.731, 1.762]]
yScale = 1.762 / 127 ≈ 0.0138718
y = [[53, 127]]
```

### 示例 2：零 scale

当 `x1Scale=[0]` 或 `x2Scale=[0]` 时，`H`、`G`、`U` 全为零，输出为：

```text
y = zeros((M, N), dtype=int8)
yScale = [1.0]
```

### 示例 3：负值与饱和

`U` 允许为负数。量化始终使用全矩阵的绝对值最大值，先执行 RNE，再按
`[-128,127]` clip；不能因为 sigmoid 位于 `[0,1]` 就把负的 `U` 截断为零。

## 七、测试用例覆盖范围

- JSON 与 CSV 共 15 个 NPU 用例，覆盖四种 transpose 组合；
- 覆盖 M/N/K 对齐、奇数/质数尾块，以及 `M=8192`、`N=8192`、`K=8192` 上限；
- 覆盖单位合并 scale、非单位 scale、零 scale、正负 INT8 输入和不同输出范围；
- 所有用例的 `bias` 均为 null，`x1Scale`/`x2Scale` 均为单元素 FLOAT32；
- 输出始终是 `(M,N)` INT8 与单元素 FLOAT32 `yScale`，量化归约范围始终为整个矩阵。

配套文件：

- `QuantMatmulSigmoidMulQuant.py`：PyTorch golden（含 1 个快速自检 case）；
- `QuantMatmulSigmoidMulQuant.json`：算子描述及 15 个 NPU case；
- `QuantMatmulSigmoidMulQuant_testcases.csv`：形状、dtype、属性和性能规模摘要。
