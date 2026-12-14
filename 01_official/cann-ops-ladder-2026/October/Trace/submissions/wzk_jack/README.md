# Trace

2026 年 10 月 CANN 算子天梯赛（October）获奖参赛工程（第 1 名）。GitCode 提交账号：`wzk_jack`（CANNJudge 参赛昵称：`Jackkkk`）。

## 来源与评测记录

- 赛题链接：[CANNJudge - Trace](https://cannjudge.cn/public/ladder_october/trace)
- 评测链接：[CANNJudge 提交记录 `6b0cf05a85ad43bbe0398eb1`](https://cannjudge.cn/public/ladder_october/trace/submission/6b0cf05a85ad43bbe0398eb1)
- 成绩结果：最终排名第 1 名，15/15 个测试点全部通过，总耗时 `37.66 μs`：
  - P1–P5：`1.03 / 1.08 / 1.24 / 1.17 / 1.34 μs`
  - P6–P10：`1.31 / 1.40 / 2.09 / 2.00 / 2.60 μs`
  - P11–P15：`3.55 / 3.66 / 4.48 / 4.50 / 6.21 μs`
- 源码一致性：工程内源码与上述线上评测版本一致，不含 `build/` 等编译产物。

## 工程结构

- `op_host/`：算子原型注册（`trace_def.cpp`）、InferShape（`trace_infershape.cpp`）与多场景 Tiling 分派（`trace_tiling.cpp`）。
- `op_kernel/`：Ascend C Device 侧多路径实现（`trace.cpp`、`trace.h`）、紧凑 8B Tiling 数据结构（`trace_tiling_data.h`）与 `ASCENDC_TPL` 核型分派定义（`trace_tiling_key.h`）。
- `build.sh`、`CMakeLists.txt`：工程构建脚本与配置。

## 核心优化简介

1. **按场景静态选核（AIC / AIV）**：FP16 整包编译为纯 `AiCore`（`RT_DEV_BINARY_MAGIC_ELF_AICUBE`），短/中规模路径使用 `4-AIC` 派发与弱同步 Cube（`ND2NZ + LoadData + Mmad(unitFlag=3) + Fixpipe(unitFlag=3)` + 硬件原子清零与 `SetAtomicAdd`），大幅压低小中规模核启动与流水开销。
2. **零 Workspace + 紧凑 8B Tiling**：输出端配置 `InitValue(0)` 与 `SetNeedAtomic(true)`，Device 侧跳过无用系统 Workspace 初始化并启用 128B 代码对齐。
3. **大规模 FP32 多核双缓冲向量归约**：采用多 AIV 核分段并行、32B 对齐 `DataCopy` 跨步搬运、双缓冲流水重叠、`GatherMask` 压缩与 `vcadd` 归约后原子写回。

## 构建方式

```bash
source /usr/local/Ascend/cann-9.0.0/set_env.sh
bash build.sh
```
