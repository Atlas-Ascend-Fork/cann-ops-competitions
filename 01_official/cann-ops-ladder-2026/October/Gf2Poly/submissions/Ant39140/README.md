# Gf2Poly

2026 年 10–11 月 CANN 算子天梯赛（October）`Gf2Poly` 赛题**第 1 名**获奖参赛工程。获奖团队：`Ant39140 的队伍`（GitCode / CANNJudge 账号：`Ant39140`）。

## 来源与评测记录

- 获奖榜单：[2026 CANN 算子天梯赛（10–11 月赛）获奖名单](https://gitcode.com/cann-competition/2026JuneCANNOperatorLadderCompetitiion/blob/main/RANKING.md)（`Gf2Poly` 第 1 名）
- 赛题链接：[CANNJudge - Gf2Poly](https://cannjudge.cn/public/ladder_october/gf2poly)
- 评测链接：[CANNJudge #1654179 (`6b0d36b985ad43bbe0174ece`)](https://cannjudge.cn/public/ladder_october/gf2poly/submission/6b0d36b985ad43bbe0174ece)
- 成绩结果：20/20 个测试点（15 个公开点 + 5 个隐藏点）全部通过（`20/20 Pass`），最终封榜得分 **`90.07 / 100.00`**，排名第 1 名。
- 源码一致性：除本说明文档 `README.md` 补充了赛事记录与技术方案外，工程内其余 **37 个原始文件**（含 `op_host/`、`op_kernel/`、`build.sh`、`CMakeLists.txt`、`examples/`、`samples/` 及 `tests/ut/`）与线上获奖提交 `#1654179` 逐文件 SHA-256 100% 一致。

## 核心优化方案

1. **全位宽分层无进位乘法与通用首一多项式约简**：
   - 针对 $m \in \{8, 32, 64, 128, 256\}$ 与三种运算模式（`mul`、`reduce`、`mul_reduce`）设计分层向量化算法：利用 4-bit Nibble 向量预展开、分层 Karatsuba 分治减少子乘积次数，并支持任意稀疏/稠密首一模多项式 $P(x)$ 的 $\mathrm{GF}(2)[x]$ Barrett / 预计算商表向量化折半约简（绝不局限于特定三项式/五项式）。
2. **`16 KiB` 4-Way L1 I-Cache 感知的 31 路专业化 `TilingKey` 与裸 UB 零开销寻址**：
   - 将不同位宽、模式与批次量级拆分为职责单一的专业化 `TilingKey`，采用轻量类型化 `__ubuf__` 指针直接寻址与 `<cce_aicore_intrinsics.h>` 原语替代重量级 `TPipe`/`LocalTensor` 队列封装，将核心延迟敏感路径的单 Kernel `.text` 体积压缩在 `4 KiB`（单路 1-Way）以内，彻底消除双冷场景下的核内指令组冲突驱逐。
   - Host 侧 `TilingFunc` 实现静态原子 `PlatFormInfos` 缓存、极小批次单核零查询短路，以及基于双冷 Core Group（`2 AIVs`）唤醒斜率标定的按流量偶数限核策略。
3. **UB 三子库（`3 x 64 KiB`）奇偶错位布局与无屏障 Vector Wave 编排**：
   - 将常驻查表/掩码放置在 `SB2`（预留顶部栈安全区），计算数据流在 `SB0` 与 `SB1` 间跨库乒乓，并通过双奇偶掩码副本与单源 `vshl(..., 0U)` 拷贝消除 `256 B` 同奇偶读端口 Bank 冲突。
   - 手工将无数据依赖的底层 Vector 原语编排为无屏障 Wave，消除高层包装器自动注入的冗余 `BAR.V` 流水气泡；使用 `vreducev2` 单指令奇偶拆分及循环外一次性预载 `VA` 寄存器配合 `HardEvent::S_V` + `vld_va_reg` 安全完成 AoS ↔ SoA 硬件转置。
4. **32B 块 DMA 主干与 `align_b8` 尾部剥离**：
   - 核间按 `coreAlign` 对齐切分避免跨核 Cache Line 写冲突；主循环采用满速 `32 B` 块粒度 `copy_gm_to_ubuf` / `copy_ubuf_to_gm` 双缓冲流水重叠，仅对非 32B 对齐尾块或非对齐指针退化调用 `align_b8`，兼顾任意奇素数 $N$ 的精确边界安全与峰值访存带宽。

## 工程结构

- `op_host/`：算子原型注册（`gf2_poly_def.cpp`）、InferShape（`gf2_poly_infershape.cpp`）与双冷感知多路径 Tiling 实现（`gf2_poly_tiling.cpp`）。
- `op_kernel/`：Ascend C Device 侧高性能 Kernel 实现（`gf2_poly.h`、`gf2_poly.cpp`）、Tiling 数据结构（`gf2_poly_tiling_data.h`）与 31 路 `ASCENDC_TPL` 模板键定义（`gf2_poly_tiling_key.h`）。
- `build.sh`、`CMakeLists.txt`：自定义算子包构建脚本与 CMake 配置。
- `examples/`、`samples/`、`tests/ut/`：ACLNN 调用验证示例、NumPy 精确参考实现及单元测试框架。

## 构建与运行说明

加载 CANN 9.0.0（或 9.1.0）环境并确保安装 `numpy` 后，可按如下命令构建与验证：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash build.sh -j4                  # 构建自定义算子 RUN 包
DEVICE_ID=0 bash build.sh -j4 -e   # 构建、安装并在 NPU 上运行示例比对输出
```

如需运行本地 UT（需提供本地 GoogleTest 与 `nlohmann/json` 头文件路径）：

```bash
NLOHMANN_JSON_INCLUDE_DIR=/path/to/json/include GTEST_SOURCE_DIR=/path/to/googletest bash build.sh -j4 -u
```
