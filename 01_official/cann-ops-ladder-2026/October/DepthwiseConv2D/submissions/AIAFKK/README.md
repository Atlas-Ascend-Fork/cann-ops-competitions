# DepthwiseConv2D

AIAFKK 的队伍在 2026 年 10–11 月 CANN 算子天梯赛 DepthwiseConv2D 赛题中获得第二名。参赛账号和 GitCode 账号均为 [AIAFKK](https://gitcode.com/AIAFKK)。本期工程按仓库的 October 目录归档。

- [官方获奖公示](https://gitcode.com/cann-competition/2026JuneCANNOperatorLadderCompetitiion/blob/main/RANKING.md)
- [赛题说明](../../README.md)
- [CANNJudge 提交 1646389](https://cannjudge.cn/public/ladder_october/depthwiseconv2d/submission/6b0ccd5185ad43bbe0d6450b)

## 输入与计算

输入为 NCHW 格式的特征图，每个通道独立使用一个形状为 `[1, kH, kW]` 的滤波器。特征图和权重使用相同的 FP16 或 FP32 类型，可选偏置为每通道一个 FP32 值。输出空间大小由步长、对称零填充和膨胀率决定。卷积不混合不同通道的数据。

## 实现

1. [形状推导](op_host/depthwise_conv2_d_shape.h)在宽整数域内计算有效感受野，检查输出尺寸和元素数。[Host 分块](op_host/depthwise_conv2_d_tiling.cpp)读取平台核数和片上容量，计算分块并选择模板键。
2. [分块协议](op_kernel/depthwise_conv2_d_tiling_data.h)使用 64 字节头部。小图可附带采样偏移表，多个通道复用同一组空间位置。常规字段无法容纳的几何参数由通用布局分段编码。
3. [设备入口](op_kernel/depthwise_conv2_d.cpp)按模板键选计算路径，布局编号只在对应的计算路径内生效。逐点卷积按平面缩放，小图按通道合批，跨步卷积拆分采样相位。适合矩阵计算的输入将每通道的卷积权重排列成带状 Toeplitz 矩阵，按行组复用。
4. [通用向量内核](op_kernel/depthwise_conv2_d.h)处理其他布局。[坐标工具](op_kernel/depthwise_conv2_d_coordinates.h)按输出位置裁剪有效采样区间，避免在行尾跨界读取。

## 构建与运行

面向 Linux aarch64、Ascend 910B 和 CANN 9.0.0，使用支持 C++17 的编译器及 CMake 3.16 或更高版本。加载本机 CANN 环境，确认 `ASCEND_HOME_PATH` 指向安装目录后，在本目录执行以下命令。

```bash
bash build.sh -j8
```

构建脚本生成 `build/custom_opp_*.run`。运行示例前，在目标 CANN 环境中安装生成的算子包，确认 `opp/vendors/depthwise_conv2_d_custom/op_api` 下的头文件与动态库可见。以下示例在设备 0 上运行一个带偏置的 FP32 卷积。

```bash
bash examples/run.sh
```

单元测试需要 CANN 的 tikicpulib、GoogleTest 1.14、Python 3、NumPy 和 ml_dtypes。构建脚本会尝试下载并编译 GoogleTest。测试使用模板中的全一输入和权重，输入形状为 `[1, 4, 8, 8]`，卷积核为 `3 × 3`，步长、填充、膨胀率和偏置均为 1。每个输出平面的角点、非角边缘和内部元素应分别为 5、7、10。

```bash
bash build.sh -u
```

## 版本与验证范围

参赛原包通过 CANNJudge 的全部 15 个检查点，页面各点显示耗时之和为 239.00 μs。本目录以该提交为基础，整理格式和注释，为布局、掩码及分派阈值命名，更新示例与模板单测以匹配实际接口。原评测成绩仅对应参赛原包。

在模拟平台参数的 CPU 回放中，对照原包的 240 条历史输入和 1 条模板输入，分派键、启动核数、工作区大小和分块数据均一致。整理版尚未在 CANN 环境重新编译或进行设备实测。
