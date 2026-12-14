# MhcSinkhornGrad算子

**难度系数：3**

## 一、赛题背景

mHC（Manifold-constrained Hyper-Connections，流形约束超连接）是大语言模型残差流管理的一种架构，其通过对残差连接矩阵做约束变换来稳定深层训练。mHC 架构中的 MhcSinkhorn 算子对残差混合矩阵 $\mathbf{H}'_{\text{res}}$ 执行 Sinkhorn 迭代归一化：先做一次 softmax，再交替执行按行、按列的归一化，最终得到近似双随机的矩阵 $\mathbf{H}_{\text{res}}$（所有元素 ≥ 0、每行之和为 1 且每列之和为 1），从而具备范数保持与凸组合的几何性质。

训练时需要将 $\mathbf{H}_{\text{res}}$ 的梯度回传到 $\mathbf{H}'_{\text{res}}$。前向已保存每次归一化的中间量（归一化结果 `normOut` 与归约和 `sumOut`），反向算子 MhcSinkhornGrad 依据这些中间量**沿迭代逆序**执行"归一化反向"链：每一步先做投影减法（减去沿归约方向的点积）再除以归约和，最后一步退化为 softmax 反向。梯度在迭代间串行传递，且每步都包含一次行或列方向的归约，是典型的迭代型反向算子。

本题要求基于 MhcSinkhorn 迭代归一化反向传播的核心业务逻辑，采用 Ascend C 编程语言进行算子原生开发，在昇腾 NPU 硬件上实现一款高性能的 MhcSinkhornGrad 算子。核心挑战在于：迭代间梯度的串行依赖下如何让梯度驻留片上内存避免每轮落 GM、`normOut` 大中间张量（2×numIters×T×n×n）的分块搬运与复用、交替行列归约的向量化，以及 T 维多核切分下的负载均衡。

## 二、算子功能描述

实现的 MhcSinkhornGrad 算子需完成以下核心计算（记 `numIters = normOut.shape[0] / 2`，`grad_curr` 初始为 `gradOutput`）：

1. **迭代反传（前 numIters-1 轮，i 从 numIters-1 递减到 1）**:
   - 列归一反向（下标 `2i+1`）: 计算 `dot = Σ_dim=-2(grad_curr ⊙ normOut[2i+1])`，更新 `grad_curr ← (grad_curr − dot) / sumOut[2i+1]`（按列广播）；
   - 行归一反向（下标 `2i`）: 计算 `dot = Σ_dim=-1(grad_curr ⊙ normOut[2i])`，更新 `grad_curr ← (grad_curr − dot) / sumOut[2i]`（按行广播）。
2. **末轮反传**:
   - 列归一反向（下标 `1`）: `dot = Σ_dim=-2(grad_curr ⊙ normOut[1])`，`grad_curr ← (grad_curr − dot) / sumOut[1]`；
   - softmax 反向（下标 `0`）: `dot = Σ_dim=-1(grad_curr ⊙ normOut[0])`，`gradInput ← (grad_curr − dot) ⊙ normOut[0]`（无除法）。

> **前置说明**: `normOut` / `sumOut` 为前向 MhcSinkhorn 保存的中间量，本题输入直接使用，算子内部不重算前向；其布局、生成规则与评测数据生成协议见 3.1 节。`sumOut[0]` 为前向布局保留位，不参与任何计算。

算子的核心难点在于：2×numIters 步迭代反传的串行依赖与梯度驻留、大 `normOut` 中间张量的分块搬运（单核 UB 无法整存），以及交替行列归约方向下的向量化与多核汇总。

## 三、核心定义与约束

### 3.1 参考算子

无 PyTorch 同名原生算子（本算子为 CANN ops-transformer `MhcSinkhornBackward` 的赛题化简版：去掉 n 按 8 对齐的布局填充，采用自然嵌套布局）。前向中间量的生成规则与反向 golden 实现如下：

```python
import torch


def _softmax(x, axis=-1):
    x_max = x.max(dim=axis, keepdim=True).values
    e = torch.exp(x - x_max)
    return e / e.sum(dim=axis, keepdim=True)


def mhc_sinkhorn_forward(x, eps=1e-6, num_iters=20):
    """前向（评测数据生成协议：由随机 x 生成一致的 normOut/sumOut；本题输入直接给定为该布局）"""
    shape = x.shape
    T = 1
    for d in shape[:-2]:
        T *= int(d)
    n = int(shape[-1])
    x3 = x.float().reshape(T, n, n)

    norm = torch.zeros((2 * num_iters, T, n, n))
    sums = torch.ones((2 * num_iters, T, n))                  # sums[0] 保留位
    norm[0] = _softmax(x3, axis=-1) + eps                     # 初始化：softmax + eps
    sums[1] = norm[0].sum(dim=-2) + eps                       # 按列和（沿 dim=-2）
    norm[1] = norm[0] / sums[1][:, None, :]
    for i in range(1, num_iters):                             # 交替行、列归一
        sums[2*i] = norm[2*i-1].sum(dim=-1) + eps             # 按行和（沿 dim=-1）
        norm[2*i] = norm[2*i-1] / sums[2*i][:, :, None]
        sums[2*i+1] = norm[2*i].sum(dim=-2) + eps             # 按列和
        norm[2*i+1] = norm[2*i] / sums[2*i+1][:, None, :]
    return norm[2*num_iters - 1].reshape(shape), norm, sums


def impl(gradOutput, normOut, sumOut):
    """MhcSinkhornGrad golden 实现（本题交付语义）"""
    shape = gradOutput.shape
    T = 1
    for d in shape[:-2]:
        T *= int(d)
    n = int(shape[-1])
    num_iters = int(normOut.shape[0]) // 2
    g = gradOutput.float().reshape(T, n, n).clone()
    norm = normOut.float().reshape(2 * num_iters, T, n, n)
    sums = sumOut.float().reshape(2 * num_iters, T, n)

    for i in range(num_iters - 1, 0, -1):          # 逆序迭代反传
        dot = (g * norm[2*i+1]).sum(dim=-2, keepdim=True)     # 列归一反向
        g = (g - dot) / sums[2*i+1][:, None, :]
        dot = (g * norm[2*i]).sum(dim=-1, keepdim=True)       # 行归一反向
        g = (g - dot) / sums[2*i][:, :, None]

    dot = (g * norm[1]).sum(dim=-2, keepdim=True)             # 末轮列归一反向
    g = (g - dot) / sums[1][:, None, :]
    dot = (g * norm[0]).sum(dim=-1, keepdim=True)             # 末轮 softmax 反向
    grad_input = (g - dot) * norm[0]
    return grad_input.reshape(shape)
```

> **评测数据生成协议**: 评测用例按固定种子随机生成前向输入 `x`（取值 [-2, 2]）与上游梯度 `gradOutput`（取值 [-1, 1]），经上述前向（eps = 1e-6）计算得到 `normOut` / `sumOut` 后作为算子输入。因此二者**满足前向递推关系**（如 `normOut[1] = normOut[0] / sumOut[1]` 按列广播），并非独立随机采样；JSON 用例中 normOut / sumOut 的 range 字段仅为生成值的取值包络（normOut ∈ (0, 1]，sumOut ∈ (0, n]），不表示独立采样范围。

### 3.2 数学公式

记迭代次数 $K$（由 `normOut.shape[0] = 2K` 确定），中间量 $\mathbf{N}_k$ = `normOut[k]`（每样本 $n \times n$ 矩阵）、$\mathbf{s}_k$ = `sumOut[k]`（每样本长度 $n$ 向量），上游梯度 $G$，$\Sigma_{\mathrm{col}}(\cdot) = \sum_{\dim=-2,\mathrm{keepdim}}(\cdot)$（按列求和，沿行方向归约）、$\Sigma_{\mathrm{row}}(\cdot) = \sum_{\dim=-1,\mathrm{keepdim}}(\cdot)$（按行求和，沿列方向归约）。

**前 numIters−1 轮（$i = K-1, K-2, \ldots, 1$）**：

$$
\mathbf{g} \leftarrow \frac{\mathbf{g} - \Sigma_{\mathrm{col}}\left(\mathbf{g} \odot \mathbf{N}_{2i+1}\right)}{\mathbf{s}_{2i+1}},
\qquad
\mathbf{g} \leftarrow \frac{\mathbf{g} - \Sigma_{\mathrm{row}}\left(\mathbf{g} \odot \mathbf{N}_{2i}\right)}{\mathbf{s}_{2i}}
$$

其中 $\mathbf{s}_{2i+1}$ 沿列方向广播（每列一个除数）、$\mathbf{s}_{2i}$ 沿行方向广播（每行一个除数）。

**末轮**：

$$
\mathbf{g} \leftarrow \frac{\mathbf{g} - \Sigma_{\mathrm{col}}\left(\mathbf{g} \odot \mathbf{N}_{1}\right)}{\mathbf{s}_{1}},
\qquad
\mathbf{gradInput} = \left(\mathbf{g} - \Sigma_{\mathrm{row}}\left(\mathbf{g} \odot \mathbf{N}_{0}\right)\right) \odot \mathbf{N}_{0}
$$

末步对应前向初始化 `softmax(dim=-1) + eps` 的反向：乘 $\mathbf{N}_0$ 而非除法。

### 3.3 输入输出与属性总览

| 类型 | 参数名 | 类型 | 维度形状 | 支持数据类型 | 数据格式 | 备注 |
|------|--------|------|----------|--------------|----------|------|
| INPUT(必选) | gradOutput | tensor | (B,S,n,n) 或 (T,n,n) | float32 | ND | 上游梯度，T = B×S |
| INPUT(必选) | normOut | tensor | (2*numIters, T, n, n) | float32 | ND | 前向保存的归一化中间量 |
| INPUT(必选) | sumOut | tensor | (2*numIters, T, n) | float32 | ND | 前向保存的归约和（按 3.1 协议生成），sumOut[0] 为保留位 |
| OUTPUT(输出) | gradInput | tensor | 与 gradOutput 一致 | float32 | ND | 输入 H'_res 的梯度 |

### 3.4 关键输入约束

- **数据类型**: 所有输入输出固定为 float32（与前向流水一致，内部不做降精度）。
- **维度场景**: gradOutput 支持 3 维 (T,n,n) 或 4 维 (B,S,n,n)；normOut/sumOut 始终按合并批 T = B×S 组织。
- **维度取值范围(均为正整数)**:
  - B（batch）: B ∈ [1, 4096]
  - S（序列长度）: S ∈ [1, 8192]
  - T = B×S（合并矩阵数）: T ∈ [1, 32768]（B 与 S 须同时满足 B×S ≤ 32768，二者的单独上限仅在另一维取小值时可达）
  - n（矩阵维度）: n ∈ {4, 6, 8}
  - numIters（迭代次数）: numIters ∈ [1, 100]
- **形状关联约束**:
  - normOut.shape = (2×numIters, T, n, n)，元素总数 = 2×numIters×T×n²；
  - sumOut.shape = (2×numIters, T, n)；
  - gradOutput 与 gradInput 的最后两维均为 (n, n)。
- **其他约束**: 不支持空 Tensor；仅支持连续 ND Tensor；normOut / sumOut / gradOutput 的元素总数需在硬件可处理范围内。

### 3.5 核心属性说明

无属性。迭代次数由输入形状推导：`numIters = normOut.shape[0] / 2`（实现时须校验整除）。

### 3.6 输出严格要求

- **形状约束**: gradInput 与 gradOutput 完全同 shape。
- **类型约束**: gradInput 固定为 float32。
- **数值等价**: 输出结果应与参考实现（3.1 节 `impl`）的计算结果在精度允许范围内一致。
- **迭代顺序约束**: 反传次序固定为"i 从 numIters−1 递减到 1、每轮先列（2i+1）后行（2i）、末轮列归一（下标 1）+ softmax 反向（下标 0）"，不得改变。

### 3.7 特殊值处理规则

- **sumOut[0] 保留位**: 前向布局中 sumOut[0] 未定义（前向填 1.0），反向不读取，取值不影响输出。
- **numIters=1 边界**: 通用迭代循环整体跳过，仅执行末轮（下标 1 列归一反向 + 下标 0 softmax 反向）。
- **防除零**: 合法输入下 sumOut[k]（k ≥ 1）为前向"归约和 + eps"的结果，恒大于 0，反向除法无除零风险；实现无需额外加 eps。
- **Inf/NaN**: 输入含 Inf/NaN 时按浮点乘加规则自然传播，不做特殊清洗。
- **确定性**: 相同输入多次执行结果完全一致（迭代结构固定，无数据依赖的循环控制）。

## 四、规则要求

1. **迭代语义规则**: 反传次序、归约方向（列反向沿 dim=-2、行反向沿 dim=-1）、除数广播方向（奇数下标按列、偶数下标按行）、末轮 softmax 反向的乘法形式，须与 3.1 节参考实现逐项对应。

2. **数值一致性规则**: 给定相同输入，算子多次执行结果应完全一致（确定性算子，不含随机性；多核归约的累加顺序须固定）。

3. **精度要求**: 计算结果与更高精度参考实现相比需满足第五节的精度判断规则；全部计算采用 FP32 流水，不得降精度。

4. **性能要求**: 在保证数值正确性的前提下，充分利用 NPU 硬件特性：
   - 迭代间梯度 grad_curr 须驻留片上内存（UB），避免每轮迭代落 GM 往返
   - normOut 大中间张量按 (T 分块 × 迭代) 设计搬运与复用策略，降低 GM 重复读取
   - 支持向量化计算，行/列交替归约与逐元素乘加充分利用 Vector 计算单元
   - 合理利用多核并行，沿 T 维（矩阵数）分配任务并保持负载均衡
   - 鼓励使用 Double Buffer / Ping-Pong 机制实现计算与搬运流水重叠
   - 代码质量：正确使用 AscendC API；Tiling 策略合理（多核负载均衡、UB 内存不溢出）；代码可读性与注释完整性

## 五、精度判断规则

精度要求：计算结果需满足以下精度误差要求：

- float32：相对误差 < 1e-4，绝对误差 < 1e-4（双万分之一精度）
- float16、bfloat16：相对误差 < 1e-3，绝对误差 < 1e-3（双千分之一精度）
- int32：要求计算结果完全准确，无误差

> 本题输入输出均为 float32；注意 2×numIters 步迭代反传存在误差累积，numIters 较大（如 100）时实现应保证逐步误差不放大。

## 六、示例说明

**示例1**: 单迭代边界（T=1, n=4, numIters=1, eps=1e-6）

- 输入 x（前向原始输入，仅供理解，非算子输入）:

```
[[-1.6948  1.1197 -0.2464  0.8939]
 [ 1.9120  0.1540  0.0045 -1.7118]
 [-0.9262 -0.0005  0.7169  1.2150]
 [-0.4762 -1.7363 -0.8474  1.6384]]
```

- 前向中间量: `normOut[0]` = softmax(x, dim=-1) + eps（每行和为 1+4eps），`sumOut[1]` = [0.9261, 0.7756, 0.5987, 1.6997]（normOut[0] 按列和 + eps），`normOut[1]` = normOut[0] / sumOut[1]（每列和 ≈ 1，即前向输出）
- 输入 gradOutput:

```
[[-0.5732 -0.0958  0.8624 -0.9502]
 [ 0.2011  0.9003 -0.5394  0.0970]
 [ 0.8183 -0.7337  0.0468  0.5008]
 [ 0.3380 -0.0645 -0.5903 -0.0185]]
```

- 计算过程: numIters=1 跳过通用循环 → 末轮列归一反向（dot = Σ_dim=-2(g⊙normOut[1])，g = (g−dot)/sumOut[1]）→ softmax 反向（dot = Σ_dim=-1(g⊙normOut[0])，gradInput = (g−dot)⊙normOut[0]）
- 输出 gradInput:

```
[[-0.0224  0.0102  0.1771 -0.1649]
 [-0.0460  0.1531 -0.1084  0.0014]
 [ 0.0321 -0.1412 -0.0172  0.1263]
 [ 0.0145  0.0004 -0.0676  0.0527]]
```

**示例2**: 典型配置（4D 布局，B=4, S=64, n=8, numIters=20）

- 输入 gradOutput: shape=[4, 64, 8, 8]（T = 256）
- 输入 normOut: shape=[40, 256, 8, 8]（2×numIters=40），sumOut: shape=[40, 256, 8]
- 计算过程: i 从 19 递减到 1 共 19 轮列/行交替反传，再执行末轮两步，共 40 步
- 输出 gradInput: shape=[4, 64, 8, 8]，float32

**示例3**: 迭代上限（3D 布局，T=1024, n=8, numIters=100）

- 输入 gradOutput: shape=[1024, 8, 8]；normOut: shape=[200, 1024, 8, 8]（约 13.1M 元素）；sumOut: shape=[200, 1024, 8]
- 计算过程: 198 步通用迭代反传 + 2 步末轮，误差沿 200 步迭代累积，验证 FP32 流水的数值稳定性
- 输出 gradInput: shape=[1024, 8, 8]，float32
- 核心瓶颈: 梯度驻留 UB 的 200 步串行迭代与 normOut 分块搬运
