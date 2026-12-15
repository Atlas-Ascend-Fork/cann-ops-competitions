# Gf2Poly算子

## 一、赛题背景

二元有限域多项式环 $\mathrm{GF}(2)[x]$ 上的**无进位乘法（Carry-less Multiplication）**与**多项式模约简（Polynomial Modular Reduction）**是现代密码学与编码理论的核心基础运算，广泛应用于 AES-GCM（GHASH，$\mathrm{GF}(2^{128})$）、磁盘加密 XTS-AES、CRC 校验、椭圆曲线二元域密码以及后量子密码等高性能安全计算场景。

由于通用 AI 加速器缺乏专用的标量 `CLMUL` / `PMULL` 硬件指令，本题要求采用 Ascend C 编程语言在昇腾 NPU（Ascend 910B）Vector 计算单元上原生开发一款高性能、全泛化的批量二元域多项式算子 `Gf2Poly`。

## 二、算子功能描述

给定小端序（Little-Endian）`uint8` 字节编码的批量二元域多项式输入及首一（Monic）模多项式 $P(x)$（次数为 $m \in \{8, 32, 64, 128, 256\}$，字节宽度 $w = m / 8$），支持三种计算模式（由属性 `mode` 指定）：

1. **`mul`（无进位乘法）**：对每行长度 $w$ 字节的多项式 $A_i(x)$ 与 $B_i(x)$ 执行 $\mathrm{GF}(2)[x]$ 多项式乘法，输出长度 $2w$ 字节的乘积 $Z_i(x) = A_i(x) \otimes B_i(x)$。
2. **`reduce`（多项式模约简）**：对每行长度 $2w$ 字节的待约简多项式 $T_i(x)$ 执行 $\mathrm{GF}(2)[x]$ 多项式长除取余，输出长度 $w$ 字节的余式 $Y_i(x) = T_i(x) \bmod P(x)$。
3. **`mul_reduce`（融合乘模，默认）**：融合计算无进位乘法与模约简，输出长度 $w$ 字节的 $Y_i(x) = (A_i(x) \otimes B_i(x)) \bmod P(x)$。

## 三、核心定义与约束

### 3.1 参考算子

等价 NumPy 参考实现（源自赛题工程 `samples/reference.py`）：

```python
import numpy as np

MAX_N = 1 << 20

def carryless(a, b):
    """Polynomial product over GF(2), with arbitrary precision integers."""
    z = 0
    while b:
        if b & 1:
            z ^= a
        a <<= 1
        b >>= 1
    return z

def reduce_poly(z, p):
    """Polynomial long division, NOT integer modulo."""
    if z < 0 or p <= 0:
        raise ValueError("require z >= 0 and p > 0")
    while z.bit_length() >= p.bit_length():
        z ^= p << (z.bit_length() - p.bit_length())
    return z

def gf2_poly(a, b, t, mod_poly, m, mode="mul_reduce"):
    """Return full carryless product or polynomial remainder; all inputs mandatory."""
    w = m // 8
    n = a.shape[0]
    ow = 2 * w if mode == "mul" else w
    p = int.from_bytes(mod_poly.tobytes(), "little")
    y = np.empty((n, ow), dtype=np.uint8)
    for i in range(n):
        if mode == "reduce":
            z = int.from_bytes(t[i].tobytes(), "little")
        else:
            u = int.from_bytes(a[i].tobytes(), "little")
            v = int.from_bytes(b[i].tobytes(), "little")
            z = carryless(u, v)
        if mode != "mul":
            z = reduce_poly(z, p)
        y[i] = np.frombuffer(z.to_bytes(ow, "little"), dtype=np.uint8)
    return y
```

### 3.2 数学公式

设小端字节序列 $u_0, u_1, \dots, u_{k-1} \in \{0, \dots, 255\}$ 表示 $\mathrm{GF}(2)[x]$ 上的多项式：

$$U(x) = \sum_{byte=0}^{k-1} \sum_{bit=0}^{7} \left(\frac{u_{byte}}{2^{bit}} \bmod 2\right) x^{8 \cdot byte + bit}$$

无进位乘法（系数模 2 卷积，无整数进位传播）：

$$Z_i(x) = A_i(x) \otimes B_i(x) = \sum_{r=0}^{2m-2} \left(\bigoplus_{p+q=r} a_{i,p} \cdot b_{i,q}\right) x^r$$

多项式模约简（针对次数为 $m$ 的首一多项式 $P(x) = x^m + \sum_{k=0}^{m-1} p_k x^k$）：

$$Y_i(x) = Z_i(x) \bmod P(x), \quad \deg(Y_i) < m$$

### 3.3 输入输出与属性总览

| 参数类别 | 参数名 | 类型 | 维度形状 | 支持数据类型 | 数据格式 | 备注 |
|------|--------|------|----------|--------------|----------|------|
| INPUT（必选） | a | tensor | `(N, w)` | `uint8` | ND | 乘数多项式批次，$w = m / 8$ |
| INPUT（必选） | b | tensor | `(N, w)` | `uint8` | ND | 被乘数多项式批次，$w = m / 8$ |
| INPUT（必选） | t | tensor | `(N, 2w)` | `uint8` | ND | 待约简双倍宽多项式批次（`reduce` 模式读取） |
| INPUT（必选） | mod_poly | tensor | `(w + 1,)` | `uint8` | ND | 小端编码的首一 $m$ 次模多项式，`mod_poly[w] == 1` |
| OUTPUT（必选） | y | tensor | `(N, 2w)` 或 `(N, w)` | `uint8` | ND | `mode="mul"` 时为 `(N, 2w)`，其余模式为 `(N, w)` |

### 3.4 关键输入约束

- **数据类型**：所有输入与输出张量均为连续存储的 `uint8`（`FORMAT_ND`）。
- **批次规模**：$N \in [1, 2^{20}]$（即 $1 \le N \le 1048576$），需支持任意奇偶、素数及非对齐批次行数。
- **模多项式约束**：`mod_poly` 形状固定为 `(w + 1,)`，最高字节 `mod_poly[w] == 1`（代表 $x^m$ 项系数为 1，低 $w$ 字节可为任意系数，不局限于稀疏三项式或五项式）。

### 3.5 核心属性说明

- **`m`**（int，必选）：多项式位宽，支持取值 $\{8, 32, 64, 128, 256\}$，对应字节宽度 $w = m / 8 \in \{1, 4, 8, 16, 32\}$。
- **`mode`**（string，可选，默认 `"mul_reduce"`）：运算模式，支持 `"mul"`、`"reduce"`、`"mul_reduce"`。

### 3.6 输出严格要求

- **形状约束**：当 `mode == "mul"` 时输出形状为 `(N, 2w)`；当 `mode` 为 `"reduce"` 或 `"mul_reduce"` 时输出形状为 `(N, w)`。
- **数值等价**：整数/位域运算要求输出每一个字节、每一个比特与参考实现 **100% 精确一致**（零容差）。

## 四、规则要求

1. **确定性与泛化性**：给定相同输入，算子多次执行结果必须完全一致；必须支持合法范围内的任意批次 $N$ 与任意首一模多项式 `mod_poly`，严禁针对特定测试点尺寸或特定模多项式硬编码。
2. **性能要求**：充分利用昇腾 910B Vector 单元特性、片上 UB 存储层次与多核并行能力，优化无进位乘法与任意稠密/稀疏模多项式约简的计算吞吐、指令缓存体积与访存流水重叠。

## 五、精度判断规则

- **精度要求**：`uint8` 逐字节精确匹配（`rtol = 0, atol = 0`），不允许任何比特误差。

## 六、示例说明

以工程自带 `samples/case.json` 为例（AES 有限域 $\mathrm{GF}(2^8)$，`m = 8`，`mode = "mul_reduce"`，$N = 1$）：

- 输入 `a`: `[[87]]`（即 `0x57`）
- 输入 `b`: `[[131]]`（即 `0x83`）
- 输入 `t`: `[[121, 43]]`（`mul_reduce` 模式下不使用 `t` 数值，仅校验形状 `(1, 2)`）
- 输入 `mod_poly`: `[27, 1]`（即 $x^8 + x^4 + x^3 + x + 1$，小端表示为 `0x011B`）
- 输出 `y`: `[[193]]`（即 `(0x57 clmul 0x83) mod 0x11B = 0xC1`）
