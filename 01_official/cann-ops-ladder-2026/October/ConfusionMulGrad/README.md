# ConfusionMulGrad 算子

**难度系数：2**

## 一、赛题背景

在大模型反向传播图中，梯度计算常常出现"两个乘法共享同一操作数"的模式：一路
逐元素乘的结果要传给下游，另一路乘完立刻沿指定轴求和（如 `dW = Σ(dy⊙x)` 的
权重梯度）。若拆成 Mul、Mul、ReduceSum 三个 Kernel，共享操作数要被重复读取，
逐元素乘的中间结果还要往返 Global Memory。昇腾历史算子库为此提供了融合算子
`ConfusionMulGrad`（TBE 注册名 `confusion_mul_grad`，曾在 BERT-base/large 的
hidden size 768/1024 反向图中作为 UB 融合算子使用），一次 Kernel 完成双路乘
法与归约。

本题要求基于该算子的核心业务逻辑，采用 Ascend C 编程语言进行算子原生开发，
在昇腾 NPU 硬件上实现一款高性能的 `ConfusionMulGrad` 融合算子。

## 二、算子功能描述

实现的 `ConfusionMulGrad` 算子需完成以下核心计算（三个输入共享同一形状）：

1. **逐元素乘输出**：计算 `output0 = input0 ⊙ input1`，结果与输入同形状；
2. **共享操作数复用**：`input1` 同时作为归约乘法的左操作数，无需二次搬运；
3. **乘后归约输出**：计算 `input1 ⊙ input2`，并沿属性 `axis` 求和，得到
   `output1 = ReduceSum(input1 ⊙ input2, axis, keep_dims)`。

算子的核心难点在于：`(M, N)` 规模的三路输入搬运与逐元素乘结果写回的带宽压
力；行内归约（axis=[1]）与跨行归约（axis=[0]）两种方向的归约效率；以及归约
累加的 FLOAT32 精度红线。

## 三、核心定义与约束

### 3.1 参考算子

参数说明：

- `input0`：必选输入，`(M, N)`，float16 或 float32，逐元素乘的左操作数；
- `input1`：必选输入，`(M, N)`，与 `input0` 同 shape 同 dtype，共享操作数，
  同时参与两路乘法；
- `input2`：必选输入，`(M, N)`，与 `input0` 同 shape 同 dtype，归约乘的右操
  作数；
- `axis`：必选属性，list_int，归约轴，取值限于 `[1]`、`[0]`、`[0,1]`；
- `keep_dims`：可选属性，BOOL，默认 `false`，归约后是否保留长度为 1 的维度；
- 返回值 `(output0, output1)`：`output0` 为 `(M, N)` 的逐元素乘结果；
  `output1` 为归约结果，形状由 `axis`/`keep_dims` 决定，dtype 均与输入一致。

等价 torch 实现（省略输入校验）：

```python
import torch


def impl(input0, input1, input2, axis, keep_dims=False):
    a, b, c = input0.float(), input1.float(), input2.float()
    dims = sorted({(int(v) + 2) % 2 for v in axis})

    output0 = (a * b).to(input0.dtype)                       # 逐元素乘

    prod = b * c
    output1 = prod.sum(dim=dims, keepdim=keep_dims).to(input0.dtype)
    return output0, output1
```

### 3.2 数学公式

记输入 dtype 为 `T ∈ {float16, float32}`，`input0`、`input1`、`input2 ∈ T^{M×N}`，所有中间计算使用 FLOAT32：

$$
output0_{m,n} = \operatorname{fp32}(input0_{m,n}) \times \operatorname{fp32}(input1_{m,n})
$$

$$
p_{m,n} = \operatorname{fp32}(input1_{m,n}) \times \operatorname{fp32}(input2_{m,n})
$$

$$
output1 = \operatorname{ReduceSum}(p,\ axis,\ keep\_dims)
$$

其中 ReduceSum 沿 `axis` 指定的轴求和，`keep_dims` 决定是否保留长度为 1 的
归约维度；归约累加必须以 FLOAT32 完成，最终 cast 回输入 dtype `T`。

### 3.3 输入输出与属性总览

| 类型 | 参数名 | 类型 | 维度形状 | 支持数据类型 | 数据格式 | 备注 |
|------|--------|------|----------|--------------|----------|------|
| 输入 | input0 | required | (M, N) | float16, float32 | ND | 逐元素乘的左操作数 |
| 输入 | input1 | required | (M, N) | float16, float32 | ND | 共享操作数，同时参与两路乘法 |
| 输入 | input2 | required | (M, N) | float16, float32 | ND | 归约乘的右操作数 |
| 属性 | axis | required | - | list_int | - | 归约轴，取值限于 [1]、[0]、[0,1] |
| 属性 | keep_dims | optional | - | bool | - | 默认 false，归约后是否保留长度为 1 的维度 |
| 输出 | output0 | required | (M, N) | float16, float32 | ND | input0 ⊙ input1，dtype 与输入一致 |
| 输出 | output1 | required | 由 axis/keep_dims 决定 | float16, float32 | ND | ReduceSum(input1 ⊙ input2)，dtype 与输入一致 |

### 3.4 关键输入约束

- **数据类型**：三个输入统一为 `float16` 或 `float32`（同一用例内一致）；
  两个输出 dtype 与输入一致。
- **维度场景**：本题固定二维 ND `(M, N)`，三个输入同 shape；不支持三维及以
  上、NZ 格式、broadcast 或空 Tensor。
- **维度取值范围(均为正整数)**:
  - 行数：`M ∈ [1, 65536]`
  - 列数：`N ∈ [1, 65536]`
- **其他约束**:
  - 单用例元素数 `M × N ≤ 2^27`（防止极端组合，用例最大约 1.34 亿元素）；
  - `axis` 为非空且不重复的 list_int，元素归一化后取值于 `{0, 1}`（负轴按
    2D 语义归一化：`[-1]` 等价 `[1]`，`[-2]` 等价 `[0]`）；历史算子的
    `axis=()`（全归约）在二维下等价于 `[0,1]`；
  - float16 用例的归约规模经过控制，保证 `output1` 不溢出 float16（大规模
    全归约采用 float32 用例），实现不得产生 NaN 或 Inf。

### 3.5 核心属性说明

- **axis**（list_int，必选）: 归约轴集合。`[1]` 为行内归约（输出形状
  `(M,)`），`[0]` 为跨行归约（输出形状 `(N,)`），`[0,1]` 为全归约（输出为
  0 维标量）。
- **keep_dims**（BOOL，默认 false）: 为 true 时归约维度保留为长度 1，如
  `[1]` + keep_dims 输出 `(M, 1)`，`[0,1]` + keep_dims 输出 `(1, 1)`。

### 3.6 输出严格要求

- 两个输出必须全部写回：`output0` 形状恒为 `(M, N)`；`output1` 形状严格按
  `axis`/`keep_dims` 推导，不得私自 squeeze 或 expand；
- 两路乘法共享 `input1` 的语义必须保持：`output1` 的归约对象是
  `input1 ⊙ input2`，不是 `input0 ⊙ input1` 或 `input0 ⊙ input2`；
- 归约累加必须在 FLOAT32 中完成，禁止将归约轴数据 cast 到 FLOAT16 后累加；
- 输出不得包含 NaN 或 Inf（合法用例保证），输出内存布局为连续的 ND。

### 3.7 特殊值处理规则

- **精度红线**：`output0` 的乘法与 `p = input1 ⊙ input2` 的乘法均在 FLOAT32
  中完成后，再按需 cast 回输入 dtype；cast 采用 round-to-nearest-even；
- **全归约**：`axis=[0,1]` 且 `keep_dims=false` 时 `output1` 为 0 维标量；
  `keep_dims=true` 时为 `(1, 1)`；
- **float16 溢出防护**：合法用例保证 `output1` 不溢出；若实现采用分块归约，
  分块部分和也必须保持 FLOAT32。

## 四、规则要求

1. **计算顺序固定**：先完成 `output0 = input0 ⊙ input1` 与
   `p = input1 ⊙ input2` 的 FLOAT32 乘法，再对 `p` 沿 `axis` 归约；不得改变
   归约对象或把归约拆成多次低精度累加。
2. **归约精度红线**：所有归约部分和与最终累加均在 FLOAT32 中完成；float16
   输入必须先升精度再计算。
3. **共享操作数复用**：`input1` 只搬入一次，两路乘法复用同一份片上数据；
   禁止为两路乘法分别搬运 `input1`。
4. **融合要求**：应在同一 Kernel 内完成双路乘法与归约，逐元素乘结果与归约
   结果一次性写回，减少中间矩阵的 GM 往返。
5. **并行与搬运**：axis=[1] 时按行切分做行内归约；axis=[0] 时需设计跨核归
   约（多核部分和 + 汇总，或 AtomicAdd 等手段）；针对 2 的幂、质数尾块与
   M/N 上限选择合适的 tiling，合理使用 Double Buffer 与向量指令。
6. **跨平台**：同一题面需在同一系列昇腾产品上通过正确性测试；平台特定的
   tiling 优化允许采用编译期或运行期分支。
7. **接口一致**：输入输出 shape、dtype、属性语义须与本题定义完全一致。

## 五、精度判断规则

以更高精度的参考实现结果作为 golden（标杆）进行逐元素比较；本题参考实现的
全部中间计算（两路乘法与归约累加）均在 FLOAT32 中完成。

**精度要求**：

- float32 输出：相对误差 < 1e-4 且绝对误差 < 1e-4（双万分之一精度）；
- float16 输出：相对误差 < 1e-3 且绝对误差 < 1e-3（双千分之一精度）；
- 输出不得包含 NaN 或 Inf；float16 输出允许 cast 边界的 1 ulp 波动（处于
  上述双千分之一容差内）。

## 六、示例说明

**示例 1**：基础数值（`M=2, N=2, axis=[1]`）

```text
input0 = [[1, 2], [3, 4]], input1 = [[5, 6], [7, 8]], input2 = [[-1, 1], [-1, 1]]
```

`output0 = [[5, 12], [21, 32]]`；`p = input1 ⊙ input2 = [[-5, 6], [-7, 8]]`，
沿 axis=1 求和：

```text
output1 = [1, 1]
```

改 `axis=[0]` 时 `output1 = [-12, 14]`；改 `axis=[0,1]` 时 `output1 = 2`；
`axis=[1]` 且 `keep_dims=true` 时 `output1 = [[1], [1]]`。
用于验证双路乘法与三种归约轴、keep_dims 组合的基础数值正确性。

**示例 2**：共享操作数

三路输入中 `input1` 同时出现在两路乘法中。上例中 `input1` 的元素 `5,6,7,8`
既参与 `output0`（与 `input0` 相乘）又参与 `p`（与 `input2` 相乘）。实现时
`input1` 搬入一次、片上复用，是本题性能的关键之一。
用于验证共享操作数复用语义与搬运优化意识。

**示例 3**：真实场景规模

BERT-large 的 hidden size 为 1024：`M=16384, N=4099, axis=[1]` 的规模达到
67M 元素，三路输入加一路逐元素乘写回约 537MB（float16）；维度上限提高到
65536 后，`M=65536`（case 13）考察超多行的核间切分，`N=65536`（case 14，
float32）考察长归约轴与带宽压测，`65535×2048`（case 15）以约 1.34 亿元素做
极限压测；`axis=[0]` 的列归约用例（如 `M=8191, N=2053`）要求跨核部分和汇
总，是多核归约设计的典型考察点。用于验证大规模 tiling 与跨核归约下的性能。

## 七、测试用例覆盖范围

- 共 15 个测试用例，数据量从 192 元素到约 1.34 亿元素对数分布；
- `axis` 覆盖 `[1]`（行内归约）、`[0]`（跨行归约）、`[0,1]`（全归约）；
  `keep_dims` 覆盖 true/false，含全归约 0 维标量（空 shape）与 `(1, 1)`；
- 对齐与不对齐均衡分布（对齐 8 个、不对齐 7 个）；维度集中选用 2 的幂与
  质数/奇数（64/113/127/503/1032/2048/2053/3072/4099 等），128~1024 区间
  的维度仅保留 2 个用例；
- 行列上限提高至 65536：`M=65536`（case 13）、`N=65536`（case 14，float32
  带宽压测）、`65535×2048`（case 15，约 1.34 亿元素极限压测）；
- float16 与 float32 各约一半；fp16 用例的归约规模经过控制保证不溢出，
  大规模全归约采用 float32（case 11）；
- 三个输入同 shape 同 dtype，值域均为 `[-10.0, 10.0)`，两个输出均参与精度
  比对。
