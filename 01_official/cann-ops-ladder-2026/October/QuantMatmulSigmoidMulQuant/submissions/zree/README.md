# QuantMatmulSigmoidMulQuant

2026 年 10-11 月 CANN 算子天梯赛（October）获奖参赛工程（第 1 名）。CANNJudge 参赛昵称：`rainswift123`；GitCode 提交账号：`zree`。

## 来源与评测记录

- 赛题链接：[CANNJudge - QuantMatmulSigmoidMulQuant](https://cannjudge.cn/public/ladder_october/quantmatmulsigmoidmulquant)
- 榜单记录：[CANNJudge 计榜提交 `#1652565`](https://cannjudge.cn/public/ladder_october/quantmatmulsigmoidmulquant/submission/6b0d20eb85ad43bbe0d16be4)（最终排名第 1 名，榜单得分 `92.11`，15/15 个测试点全部通过）
- 归档说明：基于参赛提交包 `#1654446` 整理归档，并完成多平台泛化分块、跨核同步缓存一致性及 Host/Kernel 单元测试复核与修复验证。

## 核心技术方案

- **15 种编译期 `TilingKey`（`Key 0`–`Key 14`）全场景协同调度**：按矩阵规模与转置布局自动分派极小矩阵与窄向量快路径、多块片上驻留路径、单块高速融合流水、全 K 溢出混合路径、通用环形槽位跨核流水及大 K 维 `Split-K` 归约路径，同时支持 Atlas A2（`ascend910b`）与 Atlas A3（`ascend910_93`）。
- **AIC/AIV 跨核融合流水与严格三处 FP16 舍入语义**：Cube 核完成 INT8 矩阵乘（INT32 精确累加）后，Vector 核严格遵循赛题规范依次保留反量化输出 `H`、FP32 数值稳定 Sigmoid 输出 `G` 及门控乘积 `U` 的三处 FP16 舍入点，完成全矩阵多核 `absmax` 归约与 RNE 对称 INT8 量化（全零或零缩放场景安全输出 `yScale = 1.0`），并通过 DCache 旁路写与 DDR 内存屏障保证 `yScale` 写回一致性。
- **全转置布局与任意奇数/质数尾块泛化**：完整覆盖 `transposeX1`、`transposeX2` 四种物理存储布局及 `1 <= M, N, K <= 8192` 非对齐尾块安全搬运，Host 侧严格校验数据类型、1D `(1,)` 标量缩放形状与可选空 `bias` 约束。

## 工程结构

- `op_host/`：算子原型注册（`quant_matmul_sigmoid_mul_quant_def.cpp`）、InferShape/InferDataType 与 Cube/Vector 协同 Tiling 策略（`quant_matmul_sigmoid_mul_quant_tiling.cpp`）。
- `op_kernel/`：Ascend C Device 侧 AIC/AIV 融合 Kernel 实现（`quant_matmul_sigmoid_mul_quant.cpp`、`quant_matmul_sigmoid_mul_quant.h`）、Tiling 数据结构与 TilingKey 定义。
- `build.sh`、`CMakeLists.txt`：自定义算子工程构建脚本（支持 `--soc` 指定目标芯片）与 CMake 配置。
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
