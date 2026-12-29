# GeluV2 提交说明：wangcai-jarvis

本目录是 TeamName `wangcai-jarvis` 的 GeluV2 正式参赛提交目录，采用 CANN OPP/custom-op 打包流程，并使用 Ascend C 实现核心 kernel。

## 构建方式

在 A3/910C 验证机器上执行：

```bash
cd 01_official/operator-challenge/submissions/GeluV2/wangcai-jarvis
ASCEND_HOME_PATH=/usr/local/Ascend/cann-8.5.0 ./build.sh
```

`build.sh` 会在构建前打印实际解析到的工具路径：

- `cmake`
- `msprof`
- `ccec`
- `ASCEND_HOME_PATH`

脚本会完成 OPP 包配置、host 侧库构建、`ascend910_93` Ascend C kernel 二进制构建，并生成：

```text
build_out/custom_opp_openEuler_aarch64.run
```

当前正式验证工具链为：

```text
/usr/local/Ascend/cann-8.5.0
```

脚本会在 `set_env.sh` 后过滤冲突的 Ascend 路径，并显式前置所选 CANN 的 `PATH`、`PYTHONPATH` 和 `LD_LIBRARY_PATH`。如果需要强制使用机器当前 `latest` 工具链，可执行：

```bash
ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest ./build.sh
```

## 算子语义

- 算子类型：`GeluV2`
- 输入：`x`，格式 `ND`
- 输出：`y`，shape 和 dtype 与 `x` 一致
- 支持 dtype：FP32、FP16、BF16
- 固定语义：FP32、FP16、BF16 及所有 shape 均使用与 CANN 8.5.0
  `aclnnGelu` V1 对齐的 tanh/logistic 公式；长度分支只改变 core、tile、
  pipeline depth 和搬运策略，不切换数学公式

正式 OPP kernel 使用运行时 dtype 分发，支持 0-8D、empty、非连续
input/output，并通过 `aclnnGeluV2GetWorkspaceSize/aclnnGeluV2` 两段式接口调用。

## 已验证产物

远端构建已生成：

```text
build_out/custom_opp_openEuler_aarch64.run
build_out/op_host/libcust_opapi.so
build_out/op_host/libcust_opmaster_rt2.0.so
build_out/op_kernel/ascendc_kernels/binary/ascend910_93/gelu_v2/*.o
build_out/op_kernel/ascendc_kernels/binary/ascend910_93/gelu_v2/*.json
```

当前包已在远端 A3/910C 环境完成独立安装和 ACLNN 验证。历史性能与精度
实验见 `VALIDATION_REPORT.md`，当前有效结论如下：

- small/tiny shape 已使用 1024/4096 tile 收敛 kernel 内部开销；
- FP16 从 4M 元素起使用 8192 tile，BF16 从 1M 元素起使用 7168 tile；
- 4M 与 67M 低精度场景已有 formal ACLNN official-vs-custom 三轮 sweep 证据；
- CANN 8.5.0 clean build 成功，Round 7 baseline 包 SHA-256 为
  `39ae639a3607e57c2557034b958b4afa8b36adb543be1ed2587b4af64b83b1d3`；
- ACLNN 契约矩阵 `231/231` 通过，覆盖 FP32/FP16/BF16、0-8D、empty、
  非连续 input/output、custom-first/official-first、确定性和 200M 输入；
- official/custom 各 100 次 bitwise 确定性检查均为运行失败 0、
  mismatch 0，最低有效位翻转负向自测通过；
- 双门精度一次性 `174/174` 通过；FP32、FP16、BF16 的执行状态、
  official gate 和 tanh gate 均为 `58/58`，无恢复执行；
- Round 6 三轮性能筛查共 216 次配对执行且失败 0，中位数领先数为 FP32
  `5/24`、FP16 `12/24`、BF16 `9/24`；三轮全胜分别为 `0/24`、
  `7/24`、`6/24`，尚未达到 11 轮正式口径或 72/72
  全 shape 稳定领先硬目标；
- 连续 input/output ACLNN 直通快路仅接受 dense 且 storage/view shape
  一致的 Tensor；dense prefix、offset 及其他 view 走
  `Contiguous -> WangcaiGeluV2 -> ViewCopy`，上述路径已通过构建、
  契约、guard 和精度回归；
- 固定 full-tile、Newton reciprocal 和 tile=9600 候选均未通过筛选并已回退；
  正式源码不保留这些实验参数。
