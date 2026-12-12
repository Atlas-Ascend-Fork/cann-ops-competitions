# GroupNormSiluQuant

2026 年 10-11 月 CANN 算子天梯赛（October）获奖参赛工程。参赛账号 / GitCode 提交账号：`fantasydeaddream`。

## 来源与评测记录

- 评测链接：[CANNJudge #1654469](https://cannjudge.cn/public/ladder_october/groupnormsiluquant/submission/6b0d3a0085ad43bbe0229863)
- 成绩结果：最终排名第 2 名（榜单得分 85.16，15/15 个测试点全部通过，逐用例平均耗时较官方 Baseline 提升 8.16%）。
- 源码一致性：工程内 34 个原始文件（含 `op_host/`、`op_kernel/`、构建脚本、示例及平台测试文件）与该次线上评测版本逐文件 SHA-256 完全一致，未做额外修改。

## 工程结构

- `op_host/`：算子原型注册、InferShape 与多场景 Tiling 策略。
- `op_kernel/`：Ascend C 融合算子 Device 侧多路径实现、Tiling 数据结构与 TilingKey 定义。
- `build.sh`、`CMakeLists.txt`：工程构建脚本与配置。
- `examples/`、`tests/ut/`：ACLNN 调用示例与平台随工程提供的单元测试。
