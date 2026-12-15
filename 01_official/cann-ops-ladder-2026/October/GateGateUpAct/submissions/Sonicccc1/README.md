# GateGateUpAct

2026 年 10-11 月 CANN 算子天梯赛（October）第 1 名获奖参赛工程。参赛账号 / GitCode 提交账号：`Sonicccc1`（获奖团队：`Sonic 的队伍`）。

## 来源与评测记录

- 评测链接：[CANNJudge #1629657](https://cannjudge.cn/submission/6b0bd60285ad43bbe027ee4e)
- 目标平台：`Kirin 9030`（麒麟算子工程 / `vector`）
- 成绩结果：`14/14` 个测试点全部通过（全点输出误差 `0.00%`），CANNJudge 终榜得分 `83.61`，官方终审排名第 1 名（提交时间 `2026/11/28 23:36:34 PST`）。
- 14 个测试点耗时：
  - C1–C8（μs）：`9.00 / 8.00 / 29.00 / 33.00 / 82.00 / 169.00 / 315.00 / 655.00`
  - C9–C14（ms）：`1.29 / 1.88 / 3.94 / 4.99 / 10.6 / 9.90`
- 源码一致性：工程内全部 50 个原始代码与构建文件直接提取自线上计榜评测 `#1629657` 的官方下载包（`GateGateUpAct_submission_1629657.zip`），逐文件 SHA-256 100% 一致，未做额外修改。

## 核心优化思路

- **Host 侧预计算通用 Tiling（零标量除法）**：在 `op_host/gate_gate_up_act.cpp` 中动态查询硬件 UB 预算并按 `32768 / 16384 / 8192 / 4096` 自适应选择分块长度，预计算 `totalLength / tileLen / numTiles / tailLen` 并下发给单核（`SetBlockDim(1)` 消除单核架构多块启动开销），保证全形状泛化且无 shape 硬编码。
- **零 `TPipe` / 零 `TBuf` 裸 DMA 流水线**：在 `op_kernel/gate_gate_up_act.cpp` 中直接基于 `0` 基址 `__ubuf__` 与底层 `copy_gm_to_ubuf` / `copy_ubuf_to_gm` 实现数据搬运，彻底消除 `TPipe` 构造/析构及 `PipeBarrier` 固定开销；非 32B 对齐尾块通过零 `TPipe` 的 `AscendC::TBuffAddr` + `AscendC::DataCopyPad` 安全回写。
- **4-Slot 四缓冲紧凑流水（`EVENT_ID2..5`）**：通过 `RunMulti` 单点调用 `ComputeTile4x` 与 `StoreRaw` 保持极小指令缓存占用，利用 4 槽循环缓冲充分掩盖 MTE2 加载、Vector 计算与 MTE3 写回延迟；极小张量走 `RunSmall` + `ComputeSmall1x` 低延迟快路径。
- **硬件倒数与 FMA 融合计算**：在 `ComputeTile4x` 中使用向量倒数指令 `vrec` 结合 `MulAddDst` 融合乘加计算门控激活，在保持全测试点 `0.00%` 精度误差的前提下显著降低向量流水延迟。

## 工程结构

- `op_host/`：算子原型注册、InferShape 与动态 UB 自适应 Tiling 策略（`gate_gate_up_act.cpp`、`gate_gate_up_act_tiling.h`、`CMakeLists.txt`）。
- `op_kernel/`：Ascend C Device 侧 `KernelGateGateUpAct` 实现（`gate_gate_up_act.cpp`、`CMakeLists.txt`）。
- `framework/onnx_plugin/`：ONNX 算子插件定义（`gate_gate_up_act_plugin.cc`）。
- `cmake/`、`scripts/`、`CMakeLists.txt`、`CMakePresets.json`、`build.sh`、`build_devices.sh`：麒麟算子工程构建与脚本配置。

## 构建说明

在配置好 CANN Mobile Station / Kirin 算子工具链的 Linux 环境下执行：

```bash
bash build.sh
```
