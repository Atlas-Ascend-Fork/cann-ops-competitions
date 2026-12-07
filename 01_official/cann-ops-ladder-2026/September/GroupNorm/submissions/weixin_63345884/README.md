# GroupNorm

2026 年 9 月 CANN 算子天梯赛。参赛账号 墨月，GitCode 账号 weixin_63345884。

## 评测记录

CANNJudge 评测 [524626](https://cannjudge.cn/public/ladder_september/groupnorm/submission/6abcac89694b590c3c2befd4)，15/15 个测试点通过。此工程取自该账号在九月赛场的最后一次提交。

## 工程结构

Host 侧的算子注册、形状推导和切分逻辑位于 `op_host/`，Device 侧实现位于 `op_kernel/`。工程根目录提供 `build.sh` 和 CMake 配置，`examples/` 包含调用示例，`tests/ut/` 包含平台随工程提供的测试。
