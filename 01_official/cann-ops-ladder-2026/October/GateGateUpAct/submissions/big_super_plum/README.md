# GateGateUpAct

2026 年 10–11 月 CANN 算子天梯赛（October）第 2 名获奖参赛工程。参赛账号 / GitCode 提交账号：`big_super_plum`（获奖团队：`plum`）。

## 来源与评测记录

- 赛题链接：[CANNJudge - GateGateUpAct](https://cannjudge.cn/public/ladder_october/gategateupact)
- 评测链接：[CANNJudge #1654332 (`6b0d387a85ad43bbe01d4c12`)](https://cannjudge.cn/submission/6b0d387a85ad43bbe01d4c12)
- 目标平台：`Kirin 9030`（麒麟算子工程 / `vector`，难度系数 `2`）
- 成绩结果：`14/14` 个测试点全部通过（`14/14 Pass`，全点 `precision_ratio = 1.0`），CANNJudge 终榜得分 **`80.22`**，排名第 2 名（提交时间 `2026-11-30 08:48:58 UTC`）。
- 14 个测试点耗时：
  - C1–C8（μs）：`10 / 10 / 29 / 32 / 85 / 167 / 312 / 692`
  - C9–C14（ms）：`1.561 / 1.869 / 3.504 / 4.913 / 7.254 / 11.992`（14 点累计 `32.430 ms`）
- 源码一致性：工程内全部 50 个原始代码与构建文件直接提取自线上计榜评测 `#1654332`，逐文件 SHA-256 100% 一致，未做额外修改。

## 核心优化思路

- **4 路规模自适应 `TilingKey` 分发与极简 Host 调度**：在 `op_host/gate_gate_up_act.cpp` 中针对单物理 AI Core 配置 `SetBlockDim(1)` 与零 workspace，仅下发 `uint32_t size` Tiling 字段，并以 `ringElements = 3 × 6144 = 18432` 为基准按元素规模选择 `0..3` 四个编译期特化 `TilingKey`（`≤ 4096`、`≤ 73728`、`< 589824`、`≥ 589824`），由编译器裁剪无关 VF 与 DMA 代码路径。
- **零 `TPipe` / 零 `TBuf` 裸 UB 寻址与 MicroAPI/Reg 寄存器级 SIMD 流水**：在 `op_kernel/gate_gate_up_act.cpp` 中通过 `MakeLocalTensor` 直接基于 `TBuffAddr` 管理片上 UB 切片，采用 `AscendC::MicroAPI`（兼容 Kirin DDK 6.1.1）/ `AscendC::Reg` 向量寄存器原语执行 128-lane FP16 向量运算，配合显式 `HardEvent`（`MTE2_V`、`V_MTE3`、`MTE3_V`、`V_MTE2`、`MTE3_MTE2`）构建多槽环形流水线；非 32B 对齐尾块自动经 `CopyGmInMaybePad` / `CopyUbOutMaybePad` 调用 `DataCopyPad` 精确搬运。
- **分档激活计算引擎（直算 → 混合 SFU+寄存器查表 → 端侧自校准双根因式查表）**：
  - 小规模（Key 0，`N ≤ 4096`）：走 `ComputeTileFp16` 直接计算路径（4 槽自适应分块，单 tile 走低延迟直通路径），采用 `exp(-1.702|gate2|)` 等价表达结合 `Relu` / `Mins` / `MulAddDst` 避免负端 FP16 指数上溢。
  - 中规模（Key 1 / Key 2，`4096 < N < 589824`）：端侧 `BuildSigmoidLut` 以 `|x| + 123` 低 7 位分段（在 `|x| = 5` 跨越 FP16 指数边界，曲率区步长 `1/16`、尾部步长 `1/8`）生成仅占 2 个 FP16 寄存器的分段线性系数表；`ComputeHybridTile` 让 `gate1` 走 SFU（`Exp` + `Div`）、`gate2` 走寄存器内 `Reg::Gather` + `MulAddDst`，避免主循环 UB gather。
  - 大规模（Key 3，`N ≥ 589824`）：端侧 `BuildRootLut` 完全在 Device 侧以 FP32 分别对 `beta = 1.0` 与 `beta = 1.702` 在 128 个区间内校准因式分解线性近似 $s(x) = A_i (x - R_i)$（每区间 7 采样点搜索最优 FP16 `(root, slope)` 对，并在饱和区显式对齐）；`ComputeRootTile` 将两路激活均转为纯 `Adds` + 寄存器 `Reg::Gather` + `Sub` / `Mul` / `MulAddDst`，主循环彻底消除 `Exp` 与 `Div` 指令瓶颈。
- **输出与 `up` 分支 UB 原地复用（Aliasing）**：在 Key 2 与 Key 3 中将输出槽 `res` 复用已消费的 `up` 输入缓冲区，配合回填前 `HardEvent::MTE3_MTE2` 同步，在 120 KiB UB 预算内实现 3 槽 × 6144 元素的宽分块高吞吐流水。

## 工程结构

- `op_host/`：算子原型注册、InferShape / InferDataType 与 4 路 `TilingKey` 分发逻辑（`gate_gate_up_act.cpp`、`gate_gate_up_act_tiling.h`、`CMakeLists.txt`）。
- `op_kernel/`：Ascend C Device 侧 `GateGateUpActKernel` 与 4 路激活计算实现（`gate_gate_up_act.cpp`、`CMakeLists.txt`）。
- `framework/onnx_plugin/`：ONNX 算子插件定义（`gate_gate_up_act_plugin.cc`）。
- `cmake/`、`scripts/`、`CMakeLists.txt`、`CMakePresets.json`、`build.sh`、`build_devices.sh`：麒麟算子工程构建与脚本配置。

## 构建说明

在配置好 CANN Mobile Station / Kirin 算子工具链的 Linux 环境下执行：

```bash
bash build.sh
```
