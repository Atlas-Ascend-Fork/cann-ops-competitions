# 【天梯赛8月】ChunkScaledDotKkt — Lesem

- 团队：Lesem
- GitCode：<https://gitcode.com/Lesem>
- 月份：2026 年 8 月
- 算子：chunk_scaled_dot_kkt
- 基线：作者指定的 `best_chunk_scaled_dot_kkt_real`
- 源码来源：<https://github.com/Ryan12210801/chunk-scaled-dot-kkt-ascendc>

## 交付内容与源码身份

`code/op_host` 和 `code/op_kernel` 从最佳基线逐字节复制，全部 SHA256 见 [SOURCE_MANIFEST.json](SOURCE_MANIFEST.json)。核心为 K128/K256 direct-MMAD、按 `(chunk,kvHead)` 复用 Gram 的 MIX AIC:AIV=1:2 流水，保留双槽 workspace 的 READY/FREE 生产消费同步。每次调用完整计算。

构建入口和增强 ACLNN/CPU-golden runner 取自作者已有开源发布工程。构建范围收紧到 Ascend 910B；旧 UT 模板与最终 Tiling ABI 不匹配，未作为可通过的 UT 提交。出处与调度策略借鉴边界见 [NOTICE](NOTICE.md)。

## 功能与约束

输入为 `k:BF16[1,T,Hg,K]`、`beta:BF16[1,H,T]`、`g_cumsum:FP32[1,H,T]`、`chunk_offsets:INT32[NT+1]`，输出 `A:FP32[1,H,T,64]`。`K` 为 128/256，`Hg` 整除 `H`，chunk_size 固定 64，offsets 从 0 到 T 严格递增，每段长度不超过 64。支持变长序列边界及不满尾块，padding 列置 0。

严格遵循题目 3.1 参考实现：每个 chunk 的 `A[i,j] = beta[i]*dot(k[i],k[j])*exp(g[i]-g[j])`，仅在 `g[i]-g[j]<0` 时保留。无额外位置下三角掩码，无 `1/sqrt(K)`。题面文字及 Triton 附录与 3.1 NumPy golden 存在差异，本实现以题目指定的 3.1 golden 为准。

## 构建与运行

原发布工程目标环境为 Linux/aarch64、CANN 9.0.0、Ascend 910B。加载对应 CANN 环境后，从 `code/` 目录运行：

```bash
bash build.sh -j8
bash examples/run.sh --list
bash scripts/run_kkt.sh correctness
```

逐元素精度判定为绝对误差不超过 `1e-6` 或相对误差不超过 `1e-5`。性能采集命令及历史优化方法见 `docs/`。`--no-check` 不构成精度证据。

## 验证状态

本次整理完成源码身份校验、脚本语法检查和提交范围检查。当前 macOS 工作机缺少 Linux CANN/NPU 环境，本次未重新编译或上板，也未访问或重新提交 CANNJudge。没有将历史 profiling、局部最优或开源文档中的审核状态表述为本提交的逐 case 验证结果。

本目录提交竞赛实现；`ops-transformer` 图模式接入另行提交，接入改动不混入本基线。
