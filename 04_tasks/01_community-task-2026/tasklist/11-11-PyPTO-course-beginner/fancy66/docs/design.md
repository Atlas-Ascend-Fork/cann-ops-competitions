# 面向 0 基础人群的 PyPTO 算子开发课程设计文档（PyPTO Zero-to-AI 方案）

## 需求背景（required）

### 需求来源

本设计文档对应 CANN 2026 年 11 月社区任务——**开发一套面向 0 基础人群的 PyPTO 算子开发课程**：

- **任务书依据**：《开发一套面向0基础人群的PyPTO算子开发课程.md》（知识点范围、章节结构、实操与验收标准以此为准）。
- **课程上库目标**：`cann/cann-learning-hub` 仓库 `contrib/tutorials/pypto_zero_to_ai/`，同步登记于 `contrib/tutorials/README.md`。
- **课程上库规范**：严格遵循 `cann-learning-hub/docs/course_submission_criteria.md`（三级目录规范、命名规范、HTML 左对齐表格、H2–H4 标题层级、章节概述+教学节+章节综合实践三段式、21 项 PR 准入 Checklist）。
- **设计文档提交路径**：`04_tasks/01_community-task-2026/tasklist/11-11-PyPTO-course-beginner/fancy66/docs/design.md`。
- **PyPTO 官方参考**：`https://pypto.gitcode.com/index.html`（PyPTO Tensor 编程模型与 `@pypto.frontend.jit`）。

### 课程定位与受众分析

- **目标人群**：无 AI 背景的高校学生、软件开发工程师、软件测试工程师及其他行业转行者，仅需具备基础 Python 语法（变量、函数、列表、循环），不要求底层硬件或高等数学背景。
- **设计理念**：以**「数学直觉 → 图示理解 → PyPTO 算子真机实现 → PyTorch 黄金基准对拍 → 解耦课后实践」**为主线，将深度学习核心算法与昇腾 NPU 算子编程融为一体。学习者不仅能看懂 MLP、CNN、RNN、Transformer 等主流架构，更能亲手在昇腾 Atlas A2/A3 上用 PyPTO 编写并验证全套核心算子，最终组装出端到端 2 层 Mini-GPT。

---

## 需求分析（required）

### 能力分层递进设计

对齐 `course_submission_criteria.md` 第 2 节能力分层规范，全课程划分为初、中、高三个能力阶段：

| 能力阶段 | 覆盖章节 | 核心能力目标 | 考核方式 |
| :--- | :--- | :--- | :--- |
| **初级（入门基础）** | 第 1–2 章 | 理解张量维度、降维、点积、矩阵乘、导数梯度、链式法则、损失函数及神经网络完整训练闭环；掌握 PyPTO Vector/Cube 基础算子编写与对拍。 | 客观题（选择/填空）+ 单算子补全编程题 |
| **中级（经典网络）** | 第 3–4 章 | 掌握 CNN（局部连接/权重共享/填充步幅/多通道/池化及 AlexNet、VGG、ResNet、DenseNet）与 RNN（序列模型/文本预处理/语言模型/梯度消失爆炸/GRU/LSTM/深度与双向 RNN/Seq2Seq），能组合多算子实现经典模块。 | 客观题 + 多知识点组合与 Tiling 设计题 |
| **高级（大模型与工程）** | 第 5–6 章 | 掌握 Attention（SDPA/因果掩码/MHA）与 Transformer 全组件；具备混合精度调试、算子融合、NPU 耗时基准测试与端到端 Mini-GPT 算子集成能力。 | 客观题 + 融合算子与端到端精度/性能工程题 |

### 任务书知识点覆盖矩阵

任务书 §3.2 全部知识点 100% 映射落地如下：

| 任务书知识点要求 | 承载 PyPTO 算子与实操内容 | 对应章节 |
| :--- | :--- | :--- |
| 标量、向量、矩阵、张量基本运算 | `affine_vec_kernel`、`broadcast_bias_kernel`、`squared_diff_kernel` | 01.02 |
| 降维、点积、矩阵乘法 | `row_stats_kernel`、`batch_dot_kernel`、`matmul_cube_kernel`、`linear_gemm_kernel` | 01.03 |
| 导数、偏导数、梯度、链式法则 | `sigmoid_affine_fwd_bwd_kernel`、`tanh_grad_kernel`（与 PyTorch Autograd 对拍） | 01.04 |
| 概率、Softmax、损失函数（MSE/交叉熵） | `stable_softmax_kernel`、`cross_entropy_per_sample_kernel`、`row_mse_kernel` | 01.05 |
| 线性回归、数据处理、前向/反向传播 | `linreg_fwd_kernel`、`linreg_bwd_kernel`、`sgd_step_kernel`、`sgd_momentum_kernel`（完整 25 Epoch 训练收敛） | 02.02 |
| 激活函数性质选型、MLP、超参数影响 | `gelu_tanh_kernel`、`two_layer_mlp_kernel`、`silu_kernel`（ReLU/Sigmoid/Tanh/GELU 对照） | 02.03 |
| 欠拟合/过拟合、权重衰减、Dropout | `weight_decay_sgd_kernel`、`inverted_dropout_kernel`、`l2_penalty_kernel` | 02.04 |
| 数值稳定性与参数初始化（Xavier/Kaiming） | `linear_relu_layer_kernel`（10 层网络不同方差初始化传播对比实验） | 02.05 |
| 局部连接、权重共享、卷积层、填充与步幅 | `im2col_conv_gemm_kernel`、`conv_stride2_kernel`（Im2Col + Cube GEMM 二维卷积） | 03.02 |
| 多输入/多输出通道、1×1 卷积、池化层 | `conv1x1_kernel`、`pool2x2_kernel`（MaxPool & AvgPool）、`gap_kernel` | 03.03 |
| 现代 CNN：AlexNet、VGG | `conv_relu_gemm_kernel` + `maxpool2x2_16c_kernel` 组装标准 VGG Block | 03.04 |
| 现代 CNN：BatchNorm、ResNet、DenseNet | `bn_relu_residual_kernel`、`densenet_concat_kernel`、`proj_residual_kernel`、`hard_bottleneck_res_kernel` | 03.05–03.06 |
| 序列模型、文本预处理、语言模型 | 极简词元化/词表构建 + `lm_head_softmax_kernel`、`log_softmax_kernel` 与困惑度 PPL 计算 | 04.02 |
| RNN 实现、梯度消失/爆炸与梯度裁剪 | `rnn_cell_kernel`（多步展开）、`grad_clip_row_kernel`、`value_clip_kernel` | 04.03 |
| 门控循环单元 GRU 与 LSTM | `gru_gate_kernel`、`lstm_cell_state_kernel`、`lstm_hidden_state_kernel`、`lstm_linear_proj_kernel` | 04.04 |
| 深度 RNN、双向 RNN、Encoder-Decoder & Seq2Seq | `rnn_step_kernel` + `birnn_concat_proj_kernel` 端到端双向编码器与自回归解码器 | 04.05 |
| 注意力机制、SDPA 与因果掩码 | `masked_sdpa_kernel`、`bidir_sdpa_kernel` | 05.02 |
| 多头注意力（MHA） | `multi_head_attention_kernel`、`qkv_split_heads_kernel` | 05.03 |
| 位置编码、LayerNorm/RMSNorm、残差、FFN/SwiGLU | 正弦位置编码、`layernorm_kernel`、`rmsnorm_kernel`、`swiglu_ffn_kernel`、`add_rmsnorm_kernel` | 05.04 |
| Transformer 完整架构与大语言模型 | `rmsnorm_3d_kernel` + `block_mha_residual_kernel` + `block_ffn_residual_kernel` 完整 Decoder Block | 05.05 |
| 工程进阶：Tiling、混合精度、融合与 Mini-GPT | `mm_fp16_acc_fp32_kernel`、`mixed_precision_rmsnorm_kernel`、`fused_bias_silu_add_kernel`、2 层 Mini-GPT 自回归生成 | 06.02–06.04 |

---

## 详细设计（required）

### 课程总体大纲（6 章 35 节交互式 Notebook）

每大章平均 5.83 节（均 ≥5 节），严格遵循「首节章节概述 (`0n.01_chapter_intro.ipynb`) → 中间教学小节（概述+正文+解耦练习）→ 末节章节综合实践 (`0n.0x_chapter_test.ipynb`，含客观题 + 简单/中等/困难三档编程题)」结构：

1. **第 1 章 `01_math_basics`（6 节）**：`01.01_chapter_intro`、`01.02_tensors_and_basic_ops`、`01.03_reduction_dot_matmul`、`01.04_calculus_and_gradients`、`01.05_probability_and_loss`、`01.06_chapter_test`。
2. **第 2 章 `02_linear_and_mlp`（6 节）**：`02.01_chapter_intro`、`02.02_linear_regression_and_data`、`02.03_activations_and_mlp`、`02.04_generalization_and_regularization`、`02.05_stability_and_initialization`、`02.06_chapter_test`。
3. **第 3 章 `03_cnn`（6 节）**：`03.01_chapter_intro`、`03.02_conv_principles_padding_stride`、`03.03_multi_channel_and_pooling`、`03.04_classic_cnn_alexnet_vgg`、`03.05_modern_cnn_resnet_densenet`、`03.06_chapter_test`。
4. **第 4 章 `04_rnn_and_seq2seq`（6 节）**：`04.01_chapter_intro`、`04.02_sequence_text_and_lm`、`04.03_rnn_and_gradient_issues`、`04.04_gru_and_lstm`、`04.05_deep_birnn_and_seq2seq`、`04.06_chapter_test`。
5. **第 5 章 `05_attention_and_transformer`（6 节）**：`05.01_chapter_intro`、`05.02_attention_and_sdpa`、`05.03_multi_head_attention`、`05.04_pos_encoding_norm_ffn`、`05.05_transformer_and_llm`、`05.06_chapter_test`。
6. **第 6 章 `06_pypto_engineering_capstone`（5 节）**：`06.01_chapter_intro`、`06.02_tiling_and_precision_debug`、`06.03_operator_fusion_and_perf`、`06.04_mini_gpt_end_to_end`、`06.05_chapter_test`。

### 工程目录结构

```text
contrib/tutorials/pypto_zero_to_ai/
├── README.md                          # 主 README（简介/人群/能力分层/软硬件表/CANNLab配置/章节导航）
├── 01_math_basics/
│   ├── README.md                      # 章节导航 README
│   ├── 01.01_chapter_intro.ipynb      # 章节概述
│   ├── 01.02_... ~ 01.05_...ipynb     # 中间教学节（概述 + 教程 + 解耦练习）
│   ├── 01.06_chapter_test.ipynb       # 章节综合实践（客观题 + 简单/中等/困难三档编程题）
│   ├── answer/                        # 独立可运行 .py 参考实现 & 客观题 .txt 答案
│   ├── images/                        # 本章高清原理/架构图（全课程共 10 幅）
│   └── src/                           # 实践题写入目录（支持 %%writefile + %run 原位执行）
├── 02_linear_and_mlp/                 # 结构同上
├── 03_cnn/                            # 结构同上
├── 04_rnn_and_seq2seq/                # 结构同上
├── 05_attention_and_transformer/      # 结构同上
└── 06_pypto_engineering_capstone/     # 结构同上
```

### PyPTO 0.3.0 实测编程约定与避坑设计

基于在 Atlas A2（Ascend 910B4）+ CANN 9.2.1 + PyPTO 0.3.0 实机摸底与社区讨论帖 `#71` 经验总结，课程代码遵循以下工程规范以保证“开箱即用、零报错”：

1. **入口核函数约定**：所有核函数统一使用 `@pypto.frontend.jit(runtime_options={"run_mode": RUN_MODE})`，显式配置 `set_vec_tile_shapes` / `set_cube_tile_shapes`，通过 `out[:] = ...` 写回预分配输出张量，避免不支持的 `return` 语句。
2. **二元算子标量位置约束**：PyPTO 0.3.0 中 `sub/add/div` 要求第一参数为 `pypto.Tensor`，标量放在第二参数（例如 `1.0 - x` 写作 `pypto.add(pypto.neg(x), 1.0)`，`1.0 / x` 写作 `pypto.reciprocal(x)`）。
3. **单卡 NPU 实践题解耦执行**：课后实践题采用 `%%writefile src/ex_xx_yy_*.py` 写入独立脚本 + `%run src/ex_xx_yy_*.py` 执行，既实现正文与练习完全解耦、免切目录，又避免单卡 NPU 下 `!python3` 拉起子进程触发 `F71008 MAP_REG_ADDR_FAILED` 占卡冲突。
4. **数值稳定与双输出安全**：交叉熵采用 LogSoftmax 稳定形式避免 `log(0 + eps)` 截断误差；涉及下游复用的多输出核函数避免对同一中间张量提前移动赋值，确保精度达到 `1e-5`~`1e-3` 级别。
5. **CodeCheck 零告警规范**：所有 Notebook 与 `answer/*.py` 均通过 `ruff check` 零告警校验，杜绝未使用导入（显式引用 `torch_npu.npu.is_available()`）与外层变量遮蔽核函数参数问题。

---

## 可维可测分析（required）

### 验证体系与实测结果

课程已完成三道验收关的全量自检与真机实测：

1. **硬件与软件实测环境**：
   - 硬件：Atlas A2（Ascend 910B4，32GB HBM）
   - 软件：CANN `9.2.1` | PyPTO `0.3.0` | Python `3.12.16` | `torch 2.10.0+cpu` + `torch_npu 2.10.0.post7`
2. **真机全量执行结果**：
   - 全部 **35 / 35 本 `.ipynb`**：逐 cell 从上到下顺序执行通过（含 `%%writefile`、`%run` 实践脚本与 PyTorch 黄金基准 `torch.testing.assert_close` 精度对拍），失败 `0`。
   - 全部 **25 / 25 份 `answer/*.py`**：独立运行通过，失败 `0`（另含 10 份客观题答案 `.txt`）。
   - 端到端 2 层 Mini-GPT 自回归生成结果与 PyTorch 参考模型 100% 逐 Token 一致。
3. **PR 准入 Checklist 与静态体检**：
   - 21 项准入检查自动化脚本输出 **0 Errors / 0 Warnings**；
   - HTML `<table>` 左对齐渲染规范（无原始 Markdown 反引号与未转义尖括号）、H2–H4 标题层级、相对配图路径与链接有效性 100% 通过；
   - 全部 35 本 Notebook 的 code cell 输出与 `execution_count` 均已清空；
   - 全量 Python 代码 `ruff check` **All checks passed!**。

### 风险与应对

| 潜在风险 | 应对措施 |
| :--- | :--- |
| 不同 CANN 版本（9.1.0 / 9.2.1）间动态 Shape 编译差异 | 课程核心算子采用实测稳定的静态 Shape + 显式 Tiling 范式，并在主 README 明确标注实测 CANN/PyPTO/Python 版本信息 |
| 单卡 NPU 在线体验环境中子进程占卡报错 (`F71008`) | 课后实践统一使用 `%run` 在当前内核 NPU 上下文内运行，同时在独立 `answer/*.py` 中保留完整可独立运行入口 |
| 零基础学习者面对复杂概念难以理解 | 全课程配备 10 幅原创高清结构/流程图，避免公式堆砌，首次出现的新概念、API 与参数均在当节解释清楚 |
