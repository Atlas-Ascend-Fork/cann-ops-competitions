# MultiAddRmsNormDynamicQuant 算子

**难度系数：2**

## 一、赛题背景

在大模型量化推理（如 DeepSeek 系列）中，注意力/FFN 输出通常先与残差相加、再做
RMSNorm，随后立刻做对称动态量化生成 INT8 供后续量化 MatMul 消费。若将多路
Add、RMSNorm、DynamicQuant 拆成多个 Kernel，中间结果要在 Global Memory 中
反复读写，带宽和 Launch 开销都成为瓶颈。官方算子库针对该场景提供了融合算子
`MultiAddRmsNormDynamicQuant`，将 RmsNorm 前的 n 个 Add（n 支持 0 到 4，加上
残差共 1~5 路）、RmsNorm 归一化和归一化输出后的双路 DynamicQuant 融合起来。

本题要求基于该算子的核心业务逻辑，采用 Ascend C 编程语言进行算子原生开发，
在昇腾系列产品上实现一款高性能的 `MultiAddRmsNormDynamicQuant`
融合算子。

## 二、算子功能描述

实现的 `MultiAddRmsNormDynamicQuant` 算子需完成以下核心计算：

1. **多路相加**：将 add 列表首项 `x1a` 与残差 `x2` 先相加，再依次累加可选的
   `x1b`、`x1c`、`x1d`、`x1e`（共 1~5 路输入，缺省项跳过），得到和矩阵 `x`；
2. **逐行 RMSNorm**：沿最后一维 H 计算 `rstd = 1/sqrt(mean(x^2) + epsilon)`，
   归一化中间量为 `z = x * rstd * gamma`；
3. **和与归一化输出**：将 `x` 与 `z` 分别 cast 回输入 dtype 输出（即输出
   `x` 与 `y`）；
4. **双路动态量化**：用两个逐通道 smooth 权重分别对 `z` 缩放得到
   `q1 = z * smoothScale1`、`q2 = z * smoothScale2`，对每一路逐行求
   `scale_j = rowmax(|q_j|) / 127`，并量化为 INT8：`y_j = clip(rint(q_j /
   scale_j), -128, 127)`，同时输出逐行 FLOAT32 scale。

算子的核心难点在于：多路大张量搬入与 6 路输出（2 路 INT8、2 路半精度、2 路
逐行 scale）的写回带宽压力，行内三个归约（`mean(x^2)` 与两个 `rowmax(|·|)`）
的归约效率，以及多路 add 与双路量化的流水编排。

## 三、核心定义与约束

### 3.1 参考算子


参数说明：

- `x1a`：必选输入，`(B, H)`，add 列表首项；
- `x1b`~`x1e`：可选输入，`(B, H)`，追加 add 项（对应官方 TensorList x1 的
  第 2~5 个元素），未输入时传 `None`、不参与累加；
- `x2`：必选输入，`(B, H)`，残差项，与 add 列表首项先相加；
- `gamma`：必选输入，`(H,)`，RMSNorm 权重；
- `smoothScale1`/`smoothScale2`：必选输入，`(H,)`，两路量化的平滑权重（本
  题固定输入；真实算子中两者可选，且不允许只输入 smoothScale2）；
- `epsilon`：可选属性，FLOAT，默认 `1e-6`，防除 0 的小常数；
- 返回值 `(y1, y2, x, y, scale1, scale2)`：`y1`/`y2` 为 `(B, H)` 的 INT8 量
  化结果；`x`/`y` 为 `(B, H)`、dtype 与输入一致；`scale1`/`scale2` 为 `(B,)`
  的 FLOAT32 逐行量化 scale。

等价 torch 实现（省略输入校验）：

```python
import torch


def impl(x1a, x1b, x1c, x1d, x1e, x2, gamma, smoothScale1, smoothScale2,
         epsilon=1e-6):
    adds = [a for a in (x1b, x1c, x1d, x1e) if a is not None]
    x32 = x1a.float() + x2.float()
    for a in adds:
        x32 = x32 + a.float()

    var = (x32 * x32).mean(dim=-1, keepdim=True)
    rstd = 1.0 / torch.sqrt(var + epsilon)
    z = x32 * rstd * gamma.float()

    x_out = x32.to(x1a.dtype)
    y_out = z.to(x1a.dtype)

    def quant(smooth):
        q = z * smooth.float()
        scale = q.abs().amax(dim=-1, keepdim=True) / 127.0
        y_q = torch.clamp(torch.round(q / scale), -128, 127).to(torch.int8)
        return y_q, scale[:, 0]

    y1, scale1 = quant(smoothScale1)
    y2, scale2 = quant(smoothScale2)
    return y1, y2, x_out, y_out, scale1, scale2
```

### 3.2 数学公式

记输入 dtype 为 `T ∈ {float16, bfloat16}`，`x1a`~`x1e`、`x2 ∈ T^{B×H}`，
`gamma`、`smoothScale1`、`smoothScale2 ∈ T^{H}`，所有中间计算使用 FLOAT32：

$$
x = (\operatorname{fp32}(x1a) + \operatorname{fp32}(x2)) + \operatorname{fp32}(x1b) + \operatorname{fp32}(x1c) + \operatorname{fp32}(x1d) + \operatorname{fp32}(x1e)
$$

缺省输入项跳过。逐行归一化：

$$
rstd = \frac{1}{\sqrt{\frac{1}{H}\sum_{h=1}^{H} x_{b,h}^2 + \epsilon}}, \qquad
z_{b,h} = x_{b,h} \cdot rstd \cdot \operatorname{fp32}(gamma_h)
$$

两路动态量化（`j ∈ {1, 2}`，逐行求 scale）：

$$
q_{j,b,h} = z_{b,h} \cdot \operatorname{fp32}(smoothScale_{j,h})
$$

$$
scale_{j,b} = \frac{\max_h |q_{j,b,h}|}{127}, \qquad
y_{j,b,h} = \operatorname{clip}\left(\operatorname{rint}\left(\frac{q_{j,b,h}}{scale_{j,b}}\right), -128, 127\right)
$$

输出：`x = cast(x, T)`，`y = cast(z, T)`，`y1`、`y2` 为 INT8，
`scale1`、`scale2` 为 FLOAT32 且 shape 为 `(B,)`。
`rint` 使用 round-to-nearest-even（半个单位舍入到偶数）。

### 3.3 输入输出与属性总览

| 类型 | 参数名 | 类型 | 维度形状 | 支持数据类型 | 数据格式 | 备注 |
|------|--------|------|----------|--------------|----------|------|
| 输入 | x1a | required | (B, H) | float16, bfloat16 | ND | add 列表首项 |
| 输入 | x1b~x1e | optional | (B, H) | float16, bfloat16 | ND | 追加 add 项，未输入时传 None、不参与累加 |
| 输入 | x2 | required | (B, H) | float16, bfloat16 | ND | 残差项，与 add 首项先相加 |
| 输入 | gamma | required | (H,) | float16, bfloat16 | ND | RMSNorm 权重 |
| 输入 | smoothScale1 | required | (H,) | float16, bfloat16 | ND | 第一路量化平滑权重（本题固定输入） |
| 输入 | smoothScale2 | required | (H,) | float16, bfloat16 | ND | 第二路量化平滑权重（本题固定输入） |
| 属性 | epsilon | optional | - | float | - | 默认 1e-6，防止除 0 的小常数，加在 mean(x^2) 之后 |
| 输出 | y1 | required | (B, H) | int8 | ND | 第一路量化输出 |
| 输出 | y2 | required | (B, H) | int8 | ND | 第二路量化输出 |
| 输出 | x | required | (B, H) | float16, bfloat16 | ND | 多路相加的和，dtype 与输入一致 |
| 输出 | y | required | (B, H) | float16, bfloat16 | ND | 归一化结果，dtype 与输入一致 |
| 输出 | scale1 | required | (B,) | float32 | ND | 第一路逐行量化 scale |
| 输出 | scale2 | required | (B,) | float32 | ND | 第二路逐行量化 scale |

### 3.4 关键输入约束

- **数据类型**：所有浮点输入统一为 `float16` 或 `bfloat16`（同一用例内所有
  浮点输入 dtype 一致）；`y1`/`y2` 输出为 `int8`，`scale1`/`scale2` 输出为
  `float32`。
- **维度场景**：本题固定二维 ND `(B, H)`；`gamma`、`smoothScale1`、
  `smoothScale2` 固定一维 `(H,)`。
- **维度取值范围(均为正整数)**:
  - 行数：`B ∈ [1, 8192]`
  - 归约轴（末维）：`H ∈ [1, 16384]`
- **其他约束**:
  - `x1a`、`x1b`~`x1e`、`x2` 的 shape 必须完全相同，add 列表总长度（含 `x2`）
    为 1~5；
  - `gamma`、`smoothScale1`、`smoothScale2` 的 shape 必须相同且等于 `(H,)`；
  - 不支持三维及以上、NZ 格式、broadcast 或空 Tensor；
  - 题目用例保证每行 `x` 非全零、`gamma` 与 smooth 权重逐元素为正，因此
    `scale1`/`scale2` 恒为正。

### 3.5 核心属性说明

- **epsilon**（FLOAT，默认 1e-6）: 防止除 0 错误的小常数；参与计算的次序固定
  为 `rsqrt(mean(x^2) + epsilon)`，不得提前合并或省略。

### 3.6 输出严格要求

- 6 个输出必须全部写回：`y1`、`y2`（INT8）、`x`、`y`（与输入同 dtype）、
  `scale1`、`scale2`（FLOAT32，逐行 `(B,)`）；
- `x`/`y` 是 cast 回低精度的结果，量化输入 `q_j` 使用的是 FLOAT32 的 `z`，
  而不是 cast 后的 `y`（禁止"先 cast 再乘 smooth"）；
- `scale1`/`scale2` 为逐行 scale，shape 固定 `(B,)`，严禁按张量或按列归约；
- 量化必须先 `rint`（round-to-nearest-even）后 `clip`，顺序不得颠倒；
- 输出不得包含 NaN 或 Inf，`scale1`/`scale2` 恒为正；
- 输出内存布局为连续的 ND。

### 3.7 特殊值处理规则

- **epsilon**：始终加在 `mean(x^2)` 之后再开方，用 FLOAT32 计算；
- **cast 舍入**：`x`、`y` 的 cast 与 `y1`、`y2` 的 `rint` 均按
  round-to-nearest-even 处理；
- **量化饱和**：`y_j` 先 `rint` 再 `clip` 到 `[-128, 127]`；在本题输入约束下
  `|y_j| ≤ 127` 恒成立，第一路 rowmax 元素量化后必为 `±127`；
- **缺省 add 项**：`x1b`~`x1e` 未输入时跳过该项，不视为零张量参与浮点累加。

## 四、规则要求

1. **计算顺序固定**：多路 add 全程 FLOAT32 累加（先 `x1a + x2`，再依次累加
   缺省后的追加项）→ 逐行 `rstd` → `z = x·rstd·gamma` → 输出 cast → 双路
   `q_j = z·smoothScale_j` → 逐行 scale → INT8 量化。不得改变舍入位置，不得
   用半精度完成行内归约。
2. **归约精度红线**：`mean(x^2)`、`rowmax(|q_j|)`、`rstd` 及 `z` 的计算必须
   在 FLOAT32 中完成；禁止将归约轴数据 cast 到 FLOAT16 后累加。
3. **融合要求**：应在同一 Kernel 内完成多路 add、RMSNorm 与双路量化，避免
   中间矩阵（尤其是 `(B, H)` 规模的 `x`/`z`）往返 Global Memory。
4. **多路输入处理**：add 列表长度 1~5 动态可变，tiling 需支持任意合法长度；
   5 路用例不得退化为分多个 Kernel 搬运。
5. **并行与搬运**：按行并行选择核间切分策略；针对 H 全载、H 切分归约、质数
   尾块与大 B 场景设计合适的 tiling；合理使用 Double Buffer 与向量指令提高
   带宽利用率。
6. **跨平台**：同一题面需在 Ascend 950 系列产品上通过正确性测试；平台特定的
   tiling 优化允许采用编译期或运行期分支。
7. **接口一致**：输入输出 shape、dtype、属性语义须与本题定义完全一致。

## 五、精度判断规则

以更高精度的参考实现结果作为 golden（标杆）进行逐元素比较；本题参考实现的
全部中间计算（多路累加、归一化、量化）均在 FLOAT32 中完成。

**精度要求**：

- `scale1`/`scale2`（float32 输出）：相对误差 < 1e-4 且绝对误差 < 1e-4
  （双万分之一精度）；
- `x`/`y`（float16/bfloat16 输出）：相对误差 < 1e-3 且绝对误差 < 1e-3
  （双千分之一精度）；
- `y1`/`y2`（INT8 输出）：允许 1 LSB 的绝对误差——`.5` 边界的舍入方向属于
  实现自由度，逐位相等会要求复现浮点运算次序而产生大面积误判；
- 输出不得包含 NaN 或 Inf，`scale1`/`scale2` 恒为正。

## 六、示例说明

**示例 1**：单位基准（`B=1, H=2, n=1`）

```text
x1a = [[3, 4]], x2 = [[1, 0]], gamma = [1, 2]
smoothScale1 = [0.5, 0.5], smoothScale2 = [1, 1], epsilon = 1e-6
```

多路相加 `x = [[4, 4]]`，`mean(x^2) = 16`，`rstd ≈ 0.25`，`z ≈ [[1, 2]]`，
输出 `x ≈ [[4, 4]]`、`y ≈ [[1, 2]]`。第一路 `q1 = [[0.5, 1]]`，
`scale1 = 1/127`，`q1/scale1 = [63.5, 127]`，`rint` 后（63.5 舍入到偶数 64）：

```text
y1 = [[64, 127]], scale1 ≈ [0.0078740]
y2 = [[64, 127]], scale2 ≈ [0.0157480]
```

用于验证多路相加、逐行归一化与 `.5` 舍入边界下双路量化的基础数值正确性。

**示例 2**：多路相加顺序

`x1a + x2` 先相加，随后依次累加 `x1b`、`x1c`…。例如 `x1a=[[1, 2]]`、
`x2=[[10, 20]]`、`x1b=[[100, 200]]` 时 `x = [[111, 222]]`，而非
`(x1a + x1b) + x2` 的其他浮点次序。FLOAT32 累加次序固定，不因缺省项改变。
用于验证缺省 add 项与累加次序约束的处理。

**示例 3**：真实场景规模

DeepSeek 类模型的 hidden size 为 7168：`B=4096, H=7168, n=2`（一路残差加一
路分支）时，单路输入约 56MB（bfloat16），6 路输出合计约 200MB，是典型的
带宽瓶颈场景；`H=16384` 达到归约轴上限，需要考察 H 切分归约的 tiling 设计。
用于验证大规模搬运与 H 切分归约下的 tiling 与性能。

## 七、测试用例覆盖范围

- 共 15 个测试用例，数据量从 64 元素到 33.6M 元素对数分布；
- add 列表长度覆盖 n=1~5 全部取值；epsilon 覆盖 1e-6（默认）、1e-5、1e-8；
- float16 与 bfloat16 各约一半，H 覆盖 2 的幂与质数（113/257/503/1021/2053），
  并包含退化边界 `H=1`；
- 嵌入经典模型 shape `(B=4096, H=7168)`（DeepSeek hidden），压测用例覆盖
  `B=8192` 行数上限与 `H=16384` 归约轴上限；
- 所有用例固定输入双路 smooth 权重，6 个输出全部有效并参与精度比对。
