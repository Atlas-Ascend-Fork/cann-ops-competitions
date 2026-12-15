# GateGateUpAct · Kirin9030

**hw_yyds 的队伍** 在 2026 年 CANN 算子天梯赛 10–11 月赛中获得 GateGateUpAct 第三名。队长为 `hw_yyds`，队员为 `awaw_a`。[官方获奖名单](https://competition.gitcode.com/competition/2057085957316272129/winner-list)

本目录归档队员 `awaw_a` 的计榜工程。该提交在 Mate 80 Pro 上通过了 14 个测试点。[赛题说明](../../README.md) · [CANNJudge 提交记录 1214654](https://cannjudge.cn/public/ladder_october/gategateupact/submission/6aef5c296bd0f9be375eef6a)

## 分块与计算

Host 校验三个输入的形状和数据类型，使用 64 位整数检查元素数上限，并将总长度、按 32 字节对齐的长度及分块长度传给单个 Vector 核。Kernel 根据输入元素数选择下列路径。

| 元素数 | 执行方式 |
| --- | --- |
| 1–2,560 | 一次搬入三个输入，在第一路输入的片上缓冲区内写出结果。 |
| 2,561–5,376 | 首块处理 1,280 个元素，计算期间预取第二块。 |
| 5,377–30,592 | 双缓冲流水，首块处理 2,304 个元素，后续每块最多处理 4,608 个元素。 |
| 30,593 及以上 | 每块最多处理 3,456 个元素，通过 L1 和 UB 三级轮转缓冲预取后续输入。 |

短、中等长度输入直接计算两路激活。长输入在每次 Kernel 启动时，利用 FP16 的有限取值范围在 UB 中生成第二路门控的函数表，分摊指数和除法的开销。第一路激活仍在寄存器中计算。尾块按有效字节数搬运，并用向量掩码限制写入范围。

## 构建

工程沿用赛题的 DDK 模板。请在 Linux 上准备配套的 DDK 6.1.1.0、Kirin9030 平台插件、CMake、C++ 编译器及 Python 3，并加载工具链环境。请确认 `DDK_PATH` 指向 DDK 根目录，`HIAI_VERSION` 指向含有 `lib64/` 的 OMG 版本目录。

在本目录选择与用途对应的命令。每个脚本启动时都会清理本目录下的 `build_out/`，请先保存需要保留的产物。

```bash
# 构建并安装自定义算子
bash build.sh

# 需要设备侧编译产物时，单独运行此入口
bash build_devices.sh
```

默认计算单元由 `CMakePresets.json` 指定为 `kirin9030`。算子注册与分块逻辑在 [Host 源码](op_host/gate_gate_up_act.cpp) 中，分块字段见 [Tiling 定义](op_host/gate_gate_up_act_tiling.h)，融合计算和数据搬运见 [Kernel 源码](op_kernel/gate_gate_up_act.cpp)。

## 验证范围

本地使用 CANN 9.2.0 mobile-station 的 Kirin9030 模拟器，以赛题 PyTorch 表达式为参考。原验证集的 35 组用例覆盖 5,005,558 个输出元素，全部逐位一致，另有 12 项 Host 校验通过。

额外随机测试中，一组形状为 `[1024, 4096]` 的输入出现过 1 个超过相对误差阈值的元素。该位置的 `gate1` 为 `-0.00732421875`，sigmoid 的 FP32 参考值处在两个 FP16 值的舍入中点。这里保留计榜时的实现，便于按原始提交复核。
