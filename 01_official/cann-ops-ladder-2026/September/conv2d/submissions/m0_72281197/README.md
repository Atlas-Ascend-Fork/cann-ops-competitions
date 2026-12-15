# Conv2D（September）— m0_72281197

## 基本信息

- 赛事：2026 CANN 算子天梯赛，September。
- 算子：Conv2D（二维卷积）。
- 团队：m0_72281197。
- 提交账号：[m0_72281197](https://gitcode.com/m0_72281197)。
- 目标目录：`01_official/cann-ops-ladder-2026/September/conv2d/submissions/m0_72281197/`。

## 工程说明

本目录提交 Conv2D 的 Ascend C 算子工程，保留 `code/` 中源码、脚本与测试的目录层级。

| 目录或文件 | 用途 |
| --- | --- |
| `code/op_host/` | 算子注册（def）、形状推导（infershape）与 tiling |
| `code/op_kernel/` | Ascend C kernel、tiling 数据与调度模式定义 |
| `code/build.sh` | 编译、打包、安装及测试入口 |
| `code/examples/` | ACLNN 调用示例 |
| `code/tests/ut/` | Host tiling 测试、Kernel 测试及精度比对脚本 |

## 环境要求

- Linux，已安装匹配的昇腾驱动、固件和 CANN 开发环境。
- 默认构建目标为 `ascend910b`；CANN 需支持 `find_package(ASC REQUIRED)` 和 `npu_op_package`，另需 C++17、CMake 3.16 或更高版本。
- 设备示例需要可用的昇腾 NPU；本仓库验证环境无 NPU，示例仅完成编译。
- 先加载实际安装路径中的 CANN 环境脚本，确认 `ASCEND_HOME_PATH` 与本机一致。

## 构建与运行

从本 README 所在目录构建：

```bash
cd code
bash build.sh -j8
```

脚本执行 `all binary package install` 目标。完成构建并配置运行环境后，从 `code/` 运行示例（需要 NPU）：

```bash
cd examples
bash run.sh
```

单元测试入口（从本 README 所在目录执行）：

```bash
cd code
bash build.sh -u
```

## 本次验证范围

- 已用 CANN 9.0.0 成功执行 `bash build.sh -j8`，生成 `custom_opp_ubuntu_aarch64.run` 运行包。
- `examples` 已针对安装后的 `conv2_d_custom` 算子包完成编译（无 NPU，未执行设备运行）。
- Host tiling UT（`tests/ut/op_host`）编译并运行通过。
- Kernel UT（`tests/ut/op_kernel`）在 CPU 仿真下运行通过，`conv2_d_data` 精度比对 MERE/MARE 为 0。
- 未执行 CANNJudge 在线评测与性能回归，不声明具体榜单名次或性能提升。

## AI 协助说明

本次提交目录整理、构建脚本/示例/UT 补齐、编译与测试验证由 AI 编码助手协助完成；算子 Host 与 Kernel 核心源码保持原有内容。
