# MultiAddRmsNormDynamicQuant

2026 年 10-11 月 CANN 算子天梯赛（October）获奖参赛工程（第 1 名）。CANNJudge 参赛昵称：`rainswift123`；GitCode 提交账号：`zree`。

## 来源与评测记录

- 赛题链接：[CANNJudge - MultiAddRmsNormDynamicQuant](https://cannjudge.cn/public/ladder_october/multiaddrmsnormdynamicquant)
- 榜单记录：[CANNJudge 计榜提交 `#1654055`](https://cannjudge.cn/public/ladder_october/multiaddrmsnormdynamicquant/submission/6b0d352f85ad43bbe0125328)（最终排名第 1 名，榜单得分 `96.23`，15/15 个测试点全部通过）
- 归档说明：基于参赛提交包 `#1654291` 整理归档，并完成多平台泛化边界、次正规数精度回退及 Host/Kernel 单元测试复核与修复验证。

## 核心技术方案

- **10 种编译期 `TilingKey`（`Key 0`–`Key 9`）特化调度**：按行宽 `H`、行数 `B` 与可选输入掩码动态分派极小维度 `H = 1` 标量路径、短行单向量路径、片上驻留纯向量与混合归约路径，以及大维度单通道打包与多通道流式分块归约路径，并保留通用回退路径兼容多硬件配置。
- **1 至 5 路残差 FP32 累加、RMSNorm 与双路动态量化单核融合**：在 192 KiB 片上 UB 内按固定次序融合 `x1a + x2` 及可选 `x1b`–`x1e` 的 FP32 累加、`mean(x^2) + epsilon` 归约与高精度 `rsqrt` 归一化；直接基于 FP32 归一化结果计算双路 `smoothScale1`、`smoothScale2` 平滑缩放与逐行 `rowmax(|q|) / 127.0`，按 `rint`（round-to-nearest-even）后 `[-128, 127]` 饱和截断输出双路 `int8` 结果，并对 `bfloat16` 次正规数缩放因子提供精确回退保护。
- **泛化输入校验与非对齐尾块安全搬运**：支持 `float16` 与 `bfloat16` 输入，覆盖 `B` 从 `1` 到 `8192`、`H` 从 `1`（含质数尾块）到 `16384` 的多核无状态切分、UB 容量上限保护与非 32B 对齐安全访存。

## 工程结构

- `op_host/`：算子原型注册（`multi_add_rms_norm_dynamic_quant_def.cpp`）、InferShape 与多路径 Tiling 策略（`multi_add_rms_norm_dynamic_quant_tiling.cpp`）。
- `op_kernel/`：Ascend C 融合算子 Device 侧多路径实现（`multi_add_rms_norm_dynamic_quant.cpp`、`multi_add_rms_norm_dynamic_quant.h`）、Tiling 数据结构与 TilingKey 定义。
- `build.sh`、`CMakeLists.txt`：自定义算子工程构建脚本与 CMake 配置。
- `examples/`、`tests/ut/`：ACLNN 调用示例与 Host/Kernel 单元测试。

## 构建与运行

在已配置 Ascend CANN 开发环境的 Linux 设备上执行：

```bash
bash build.sh
```

安装算子包后可运行调用示例或单元测试：

```bash
cd examples && bash run.sh
```
