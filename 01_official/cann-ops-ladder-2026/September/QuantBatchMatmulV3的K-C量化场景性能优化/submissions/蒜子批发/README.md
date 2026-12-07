# QuantBatchMatmulV3的K-C量化场景性能优化（September）— 蒜子批发

## 基本信息

- 赛事：2026 CANN 算子天梯赛，September。
- 团队：蒜子批发。
- 提交账号及联系入口：[m0_67762624](https://gitcode.com/m0_67762624)。
- 目标目录：`01_official/cann-ops-ladder-2026/September/QuantBatchMatmulV3的K-C量化场景性能优化/submissions/蒜子批发/`。

## 工程说明

本目录提交团队提供的 Ascend C 算子工程，保留 `code/` 中源码和脚本的内容与目录层级。工程包括 Host 侧注册、形状推导和 tiling，Device 侧 kernel，构建脚本、ACLNN 示例和已有 UT 文件。逐文件 SHA256 见 `SOURCE_SHA256SUMS`。

| 目录或文件 | 用途 |
| --- | --- |
| `code/op_host/` | 注册、形状推导和 tiling |
| `code/op_kernel/` | Ascend C kernel 与 tiling 数据定义 |
| `code/build.sh` | 编译、打包、安装及测试入口 |
| `code/examples/` | ACLNN 调用示例 |
| `code/tests/ut/` | 已有 Host/Kernel 测试及数据脚本 |

## 环境要求

- Linux，已安装匹配的昇腾驱动、固件和 CANN 开发环境。
- 默认构建目标为 `ascend910b`；CANN 需支持 `find_package(ASC REQUIRED)` 和 `npu_op_package`，另需 C++17、CMake 3.16 或更高版本。
- 设备示例需要可用的昇腾 NPU；Python 测试数据脚本的依赖以文件中的 import 为准。
- 先加载实际安装路径中的 CANN 环境脚本，确认 `ASCEND_HOME_PATH` 与本机一致。本次归档未确认具体 CANN 小版本。

## 构建与运行

从本 README 所在目录构建：

```bash
cd code
bash build.sh -j8
```

脚本执行 `all binary package install` 目标。完成构建并配置运行环境后，从 `code/` 运行示例：

```bash
cd examples
bash run.sh
```

已有单元测试入口（从本 README 所在目录执行）：

```bash
cd code
bash build.sh -u
```

## 本次验证范围

- 本目录的 34 个原始源码和脚本文件复制后已逐文件校验一致。
- 3 个 Shell 脚本通过 `bash -n`；2 个 Python 文件通过 AST 语法检查。
- 本次未执行 CANN 编译、Host/Kernel UT、ACLNN 设备示例、CANNJudge 或性能回归，不将语法检查等同于这些测试通过。
- 保留原有测试文件，其中模板或待适配内容需以目标 CANN 环境中的实际编译和执行结果为准。
- 未附原平台提交编号和性能记录，因此不声明具体榜单名次或性能提升。

## AI 协助说明

此次目录核对、工程归档、SHA256 校验、语法检查和说明文档整理由 OpenAI Codex（GPT-6）协助完成；原始源码和脚本内容保持不变。
