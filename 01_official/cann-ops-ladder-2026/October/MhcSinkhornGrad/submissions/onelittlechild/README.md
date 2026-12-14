# MhcSinkhornGrad

2026 年 10-11 月 CANN 算子天梯赛（October）获奖参赛工程。GitCode 提交账号：`onelittlechild`。

## 来源与评测记录

- 评测链接：[CANNJudge #1521828](https://cannjudge.cn/public/ladder_october/mhcsinkhorngrad/submission/6b05ae3f85ad43bbe036ec65)
- 成绩结果：15/15 个测试点全部通过（`15/15 Pass`），最终榜单排名第 7 名（封榜得分 `61.82`）。
- 源码一致性：工程内 34 个原始文件（含 `op_host/`、`op_kernel/`、构建脚本、示例及平台测试文件）与该次线上获奖评测版本逐文件 SHA-256 完全一致，未做额外修改。

## 核心技术方案

- **多场景编译期 TilingKey 调度（8 种专用路径）**：按矩阵阶数 `n`、批大小 `T` 与迭代轮数 `numIters` 在 Host 侧选择最优 Kernel 模板，单模板代码段严格控制在双 AIV 核独立 16 KB L1 I-Cache 容量以内。
- **象限置换 `[36, mPad]` / `[16, mPad]` 256B 对齐 SoA 布局**：利用 VA 寄存器与 `scatter_vnchwconv_b32` 单阶段完成 AoS-to-SoA 展开与写回打包，消除行归约中的逐步 `Brcb` 广播开销，并严格保持参考实现的浮点归约累加次序。
- **`qLo = 0` 精简 Dekker 补偿除法与自适应溢出保护**：针对大迭代轮数（如 `numIters = 100` 共 200 步串行反传）和高动态范围输入，在 FP32 Vector 流水上通过高低位拆分残差补偿抑制逐步舍入误差放大，满足双万分之一（`1e-4`）精度要求。
- **小形状 Zero-TPipe 2D Strided MTE2 预取与批量倒数预计算**：对中小规模场景绕过 `TPipe` 初始化开销，使用二维跨步 DMA 一次性预取多步 `normOut` / `sumOut` 至 UB，并通过批量 `vdiv` 预计算 `1 / sumOut` 将迭代内除法转化为乘法。
- **梯度全程驻留 UB 与双缓冲流水重叠**：`grad_curr` 全程驻留片上 UB 零 GM 往返；大规模场景采用 `EVENT_ID0/1` Ping-Pong 双缓冲使 `MTE2` 搬运与 `Vector` 计算充分重叠，并将核心张量按 UB A/B Bank 交错排布以消除读写端口冲突。

## 工程结构与运行说明

- `op_host/`：算子原型定义（`mhc_sinkhorn_grad_def.cpp`）、InferShape 与多路径 Tiling 实现（`mhc_sinkhorn_grad_tiling.cpp`）。
- `op_kernel/`：Ascend C Device 侧多调度模式 Kernel 实现（`mhc_sinkhorn_grad.h`、`mhc_sinkhorn_grad.cpp`）、Tiling 数据结构与 TilingKey 定义。
- `build.sh`、`CMakeLists.txt`：自定义算子包构建脚本与 CMake 配置。
- `examples/`、`tests/ut/`：ACLNN 调用验证示例与平台随工程提供的单元测试。

在已配置 CANN 环境的昇腾设备上构建与运行示例：

```bash
bash build.sh
bash build/custom_opp_*.run
cd examples && bash run.sh
```
