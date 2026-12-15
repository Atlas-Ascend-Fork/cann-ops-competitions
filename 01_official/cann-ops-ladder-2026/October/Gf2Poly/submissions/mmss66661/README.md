# Gf2Poly

奇怪的mmss 的队伍在 [2026 年 10–11 月 CANN 算子天梯赛](https://gitcode.com/cann-competition/2026JuneCANNOperatorLadderCompetitiion/blob/main/RANKING.md)中获得本题第三名。队长为 `mmss66661`，队员为 `2504_93740759`。

本工程来自 [CANNJudge 提交 #1640599](https://cannjudge.cn/public/ladder_october/gf2_poly/submission/6b0c5b2d85ad43bbe0c41dee)。全部 20 个测试点通过，每个测试点的精度比均为 1。归档时补充本说明，统一文本换行和行尾空白，保留原工程的计算逻辑。

## 功能与接口

本算子对二元多项式逐行计算无进位乘积、模约减或两者的融合结果。支持的位宽 `m` 为 8、32、64、128 和 256。设 `w = m / 8`，输入和输出均按小端字节序存放。

| 模式 | 计算 | 输出形状 |
| --- | --- | --- |
| `mul` | 保留 `a` 与 `b` 的完整无进位乘积 | `[N, 2w]` |
| `reduce` | 对 `t` 按 `mod_poly` 取余 | `[N, w]` |
| `mul_reduce`（默认） | 将 `a` 与 `b` 的乘积按 `mod_poly` 取余 | `[N, w]` |

四个输入均为必选的连续 `uint8` 张量。形状分别为 `a, b: [N, w]`、`t: [N, 2w]` 和 `mod_poly: [w+1]`。批内共用一个首一模多项式，最高字节为 1。行数范围为 1 至 1,048,576。

## 实现要点

- Host 根据模式、位宽、行数、可用核数及统一缓冲区（UB）容量选择分块。分核时考虑写回对齐和尾块的有效行数。
- Kernel 对窄位宽和宽位宽分别处理。`gf2_poly_wide_mul.h` 负责宽位乘积的分解与合并，`gf2_poly_wide_reduce.h` 根据本次输入的模多项式执行约减。
- 融合模式在核内衔接乘法与约减，直接写回余式。完整乘积模式保留高半部，便于后续运算复用。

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
python3 samples/sample.py generate --directory /tmp/gf2_poly-sample
```

本地单元测试需准备 CANN CPU 调测库、GoogleTest 源码和含 `nlohmann/json.hpp` 的目录。

```bash
NLOHMANN_JSON_INCLUDE_DIR=/path/to/json/include \
GTEST_SOURCE_DIR=/path/to/googletest bash build.sh -j4 -u
```
