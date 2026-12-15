# Gf2kMulSquare

2026 年 10–11 月 CANN 算子天梯赛（October）`Gf2kMulSquare` 赛题**第 2 名**获奖参赛工程。获奖团队：`plum`（GitCode / CANNJudge 账号：`big_super_plum`）。

## 来源与评测记录

- 赛题链接：[CANNJudge - Gf2kMulSquare](https://cannjudge.cn/public/ladder_october/gf2k_mul_square)
- 评测链接：[CANNJudge #1652693 (`6b0d234685ad43bbe0d86b18`)](https://cannjudge.cn/public/ladder_october/gf2k_mul_square/submission/6b0d234685ad43bbe0d86b18)
- 目标平台：`Ascend 910B`（`vector`，难度系数 `3`）
- 成绩结果：`15/15` 个测试点全部通过（`15/15 Pass`，全点 `precision_ratio = 1.0`），CANNJudge 终榜得分 **`85.51`**，排名第 2 名（提交时间 `2026-11-30 07:18:30 UTC`）。
- 15 个测试点耗时（μs）：
  - C1–C5：`3.38 / 4.60 / 3.97 / 4.05 / 3.93`
  - C6–C10：`9.65 / 5.79 / 5.50 / 16.23 / 5.36`
  - C11–C15：`8.72 / 128.33 / 463.50 / 9.85 / 60.54`（15 点累计 `733.40 μs`）
- 源码一致性：除本说明文档 `README.md` 补充了赛事记录与技术方案外，工程内其余 **37 个原始文件**（含 `op_host/`、`op_kernel/`、`build.sh`、`CMakeLists.txt`、`examples/`、`samples/` 及 `tests/ut/`）与线上获奖提交 `#1652693` 完全一致（统一采用 LF 换行）。

## 核心优化方案

1. **覆盖 $\mathrm{GF}(2^8)$ / $\mathrm{GF}(2^{128})$ × 乘法 / 平方全组合的多引擎分层计算体系**：
   - **极小规模标量与 SWAR64 快路径（`schMode` 0 / 9 / 10 / 11 / 12 / 14 / 128–129）**：$\mathrm{GF}(2^8)$ 采用单字节 16 进制位展开无进位乘（`SpreadByteRadix16`）与 64 位 SWAR（`Mul8Swar64` / `Sq8Swar64`）；$\mathrm{GF}(2^{128})$ 采用 4-bit 无分支多项式乘与 `Dilate64` + `Reduce128Scalar` 精确约减。
   - **$\mathrm{GF}(2^8)$ 平方与乘法向量引擎（Engine 1 / 2 / 8）**：`k=8` 平方采用 `uint16` 5 掩码并行 XOR 9-BAR 双缓冲流水（`K8SquareComputeTile` / `RunK8Square`）；`k=8` 中小规模乘法采用 3-Slice 稀释 `int16` 14-BAR 0%-RR 单块引擎（`K8MulDilatedCompute`）；大规模乘法采用 SWAR8 + 打包 `3×Sb4FastZeroRR` + 因子化约减的 16 KiB 双缓冲引擎（`Mul8SB8Tile`）。
   - **$\mathrm{GF}(2^{128})$ 平方专用引擎（Engine 3 / `schMode` 3 / 13 / 18 / 20 / 22 / 32–63）**：利用 $\mathrm{GF}(2)$ 平方的线性扩张特性，通过 `vnchwconv` 配合寄存器打包 `VA` 地址表转置为列布局，经 4-slot Morton 展开与 $x^{128} + x^7 + x^2 + x + 1$ 线性折叠完成约减，支持单 tile 与多 tile 双缓冲。
   - **$\mathrm{GF}(2^{128})$ 多级规模自适应乘法引擎（Engine 4 / 5 / 6 / 7）**：按每核行数精细路由至 4 个专用向量引擎：`B=64` 走 4-bit 间隔 `int32` `vmul` 27-leaf Karatsuba（Engine 7，`RunK128MulK27B64Tile`）；`B=256` 走一次性 243-leaf SWAR 16×16 + `Sb4Fast7Scr0RR`（Engine 4，`RunK128MulB256OneShot`）；`B=512` 走零 `MOVEMASK` XOR SWAR 16×16 + `3×Mul64`（Engine 6，`RunK128MulSmall<512>`）；超大规模走零溢出 `9×Mul32(3×Mul16(9×Sb4FastZeroRR))` 2048 行 M2-First 位切片重叠 DMA 引擎（Engine 5，`RunK128Mul2048`），并通过 32B 粒度尾部分片实现全核负载均衡。
2. **零 GM Tiling 读取的 130 路模板特化 `TilingKey`（`schMode 0..129`）**：
   - 在 `op_host/gf2k_mul_square_tiling.cpp` 与 `op_kernel/gf2k_mul_square_tiling_key.h` 中，将单字节快路径（`14`）、均匀整块分片（`15..18, 23`）、静态内块+动态尾块（`19..22`）、小规模精确尾长（`24..63, 128..129`）以及规整 128 Kirow Slab 与边界裁剪编码进模板键（`64..127`），核心计算核直接依据编译期常量与 `GetBlockIdx()` / `GetBlockNum()` 启动首次 DMA，消除额外 GM Tiling 读取开销。
3. **裸 UB 零 Bank 冲突编排与 32B / `align_b8` 自适应 DMA**：
   - 采用 `UbArena`（保留 192 KiB UB 顶部 8 KiB 安全区，零 `TPipe` 固定开销）与底层 CCE 原语（`vand` / `vor` / `vshl` / `vshr` / `vmul` / `vnchwconv` / `vld_va_reg`），通过双奇偶掩码副本（`RawInitDualMask16` / `RawAndMask0RREven`）消除同奇偶读端口 Bank 冲突；`LoadBytesRaw` / `StoreBytesRaw` 在 32B 对齐时走全速 `copy_gm_to_ubuf` / `copy_ubuf_to_gm`，非对齐尾块自动回退至 `align_b8` 精确搬运，零 workspace，完整覆盖任意合法 $N \in [1, 2^{20}]$。

## 工程结构

- `op_host/`：算子原型注册（`gf2k_mul_square_def.cpp`）、InferShape（`gf2k_mul_square_infershape.cpp`）与多路径规模自适应 Tiling 实现（`gf2k_mul_square_tiling.cpp`）。
- `op_kernel/`：Ascend C Device 侧多引擎高性能 Kernel 实现（`gf2k_mul_square.h`、`gf2k_mul_square.cpp`）、Tiling 数据结构（`gf2k_mul_square_tiling_data.h`）与 130 路 `ASCENDC_TPL` 模板键定义（`gf2k_mul_square_tiling_key.h`）。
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
