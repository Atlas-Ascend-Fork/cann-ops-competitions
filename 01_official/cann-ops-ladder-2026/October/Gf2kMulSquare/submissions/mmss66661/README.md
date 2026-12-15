# Gf2kMulSquare

奇怪的mmss 的队伍在 [2026 年 10–11 月 CANN 算子天梯赛](https://gitcode.com/cann-competition/2026JuneCANNOperatorLadderCompetitiion/blob/main/RANKING.md)中获得本题第三名。队长为 `mmss66661`，队员为 `2504_93740759`。

本工程来自 [CANNJudge 提交 #1612148](https://cannjudge.cn/public/ladder_october/gf2k_mul_square/submission/6b0ae85b85ad43bbe0aa56a9)。全部 15 个测试点通过，每个测试点的精度比均为 1。归档时补充本说明，统一文本换行和行尾空白，保留原工程的计算逻辑。

## 功能与接口

本算子对 GF(2⁸) 和 GF(2¹²⁸) 上的域元素逐行执行乘法或平方。输入 `a`、`b` 和输出 `c` 均为连续的 `uint8` 张量，形状为 `[N, k/8]`。行数范围为 1 至 1,048,576。

| 属性 | 取值 | 说明 |
| --- | --- | --- |
| `k` | 8、128 | 选择域元素位宽和对应的固定约减多项式 |
| `operation` | `mul`（默认）、`square` | 分别计算两输入之积或 `a` 的平方，再进行模约减 |

每行按小端字节序编码。平方模式仍需传入形状、类型合法的 `b`，其数值不影响结果。位序、模多项式及边界示例见[赛题说明](../../README.md)。

## 实现要点

- Host 按位宽、运算类型、行数和统一缓冲区（UB）容量规划核数与分块大小。小批量减少启动开销，长批量按对齐条件选择搬运方式。
- 8 位乘法与平方分别使用向量计算路径。完整块与尾块分开处理，尾块按有效元素数写回。
- 128 位乘法拆分宽位操作数并合并无进位子乘积。平方采用专用计算路径，按固定多项式约减到 16 字节。

## 构建与验证

在已安装 CANN 9.0.0 的 Linux 环境中，从本目录运行以下命令。请先将环境脚本路径替换为本机安装路径，并确保 Python 3 可导入 NumPy。

```bash
source /path/to/cann/set_env.sh
bash build.sh -j4
DEVICE_ID=0 bash build.sh -j4 -e
```

第一条构建命令生成算子包。`-e` 会构建并在指定 NPU 上运行 ACLNN 示例，使用 [NumPy 参考实现](samples/reference.py) 逐字节比较输出。首个示例在 8 位域中计算 `0x57` 与 `0x83` 的乘积并约减，预期结果为 `0xC1`。

只生成示例输入和参考输出时，可在没有 NPU 的环境运行以下命令。

```bash
python3 samples/sample.py generate --directory /tmp/gf2k_mul_square-sample
```

本地单元测试需准备 CANN CPU 调测库、GoogleTest 源码和含 `nlohmann/json.hpp` 的目录。

```bash
NLOHMANN_JSON_INCLUDE_DIR=/path/to/json/include \
GTEST_SOURCE_DIR=/path/to/googletest bash build.sh -j4 -u
```
