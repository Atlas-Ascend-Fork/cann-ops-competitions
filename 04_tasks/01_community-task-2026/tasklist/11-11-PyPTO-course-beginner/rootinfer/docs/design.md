# 【社区任务】面向 0 基础人群的 PyPTO 算子开发课程设计文档

> **任务名称**：11月社区任务-开发一套面向 0 基础人群的 PyPTO 算子开发课程  
> **GitCode 贡献者**：`rootinfer`  
> **目标合入仓库**：`https://gitcode.com/cann/cann-learning-hub/tree/master/contrib/tutorials/pypto_zero_to_llm`  
> **目标软硬件环境**：Atlas A2 / Atlas A3 训练与推理系列产品 · CANN 9.1.0+（内置 PyPTO Tensor 模式）· Python 3.11+ · CANNLab 在线体验环境  
> **参考规范**：官方任务书 + `cann/cann-learning-hub/docs/course_submission_criteria.md`（21 项准入标准全覆盖）+ `https://gitcode.com/cann/pypto` & `https://pypto.gitcode.com`

---

## 1. 课程定位、受众与核心设计思路

### 1.1 课程定位与目标受众
- **定位**：一套面向**零 AI 基础**开发者的全链路实战入门课程，载体为可直接在 **CANNLab** 与 `cann-learning-hub` 在线体验环境一键运行的 **Jupyter Notebook（`.ipynb`）**。
- **目标受众**：高校学生、软件开发工程师、软件测试工程师及跨行业转行开发者。仅要求具备基础 Python 语法能力（变量、函数、循环），**不默认具备深度学习或底层算子开发经验**。
- **核心教学目标**：
  1. **看懂 AI 与神经网络**：从零理解标量/向量/矩阵/张量、概率、导数/梯度/链式法则、损失函数、前向与反向传播，掌握 MLP、CNN（AlexNet/VGG/ResNet/DenseNet）、RNN（RNN/GRU/LSTM/Seq2Seq）与大语言模型核心架构 Transformer；
  2. **习惯用 PyPTO 写算子**：课程中所有核心数学与神经网络算子均基于 **PyPTO Tensor 模式（MPMD，`@pypto.jit` / `@pypto.frontend.jit`）** 实现，使学习者在学习 AI 原理的同时自然养成用 PyPTO 编写、切分与验证算子的工程习惯；
  3. **全流程可复现**：学习者无需手动切换文件夹，所有环境检查、代码写入（`%%writefile`）、运行与精度对拍（`torch.testing.assert_close` / `pypto.verify`）均在 Notebook code cell 内闭环完成。

### 1.2 关键技术边界声明（严格对齐 Atlas A2 / A3 官方真值）
- **100% 锁定 PyPTO Tensor 模式（MPMD）**：依据官方 `cann/pypto` 文档，**PyPTO Tensor 模式**全面支持 **Atlas A2 (910B) / Atlas A3 / Ascend 950**；而 **PyPTO Pro 模式（SPMD，`@pypto_pro.language.jit()`）仅支持 Ascend 950 系列，不支持 A2/A3**。因此本课程全部可执行 Notebook、随堂代码与考核实践严格使用 PyPTO Tensor API；PyPTO Pro 仅在第 5 章末节作为硬件演进前瞻概念对比，绝不混入 A2/A3 实操代码。
- **CANN 9.1.0+ 开箱即用**：CANN 9.1.0 起包内已直接集成 PyPTO，学习者在 CANNLab 预装镜像中无需从源码编译；同时在首章明确标注驱动门槛（Ascend HDK ≥ 25.5.1）、`source /usr/local/Ascend/ascend-toolkit/set_env.sh` 与 `export TILE_FWK_DEVICE_ID=0`。
- **SIM 仿真 → A2/A3 真机平滑过渡**：第 1 章先通过 `pypto.RunMode.SIM`（CPU 仿真）让零基础学习者 5 分钟跑通首个 Vector Add 算子建立成就感，再丝滑切换至 `pypto.RunMode.NPU` 真机验证；并明确提示**动态 Shape（`pypto.DYNAMIC`）不支持 `RunMode.SIM`**，必须在 A2/A3 NPU 上执行。

### 1.3 差异化教学亮点（面向 0 基础的趣味性与工程深度）
1. **“少公式、多图解”原则**：严禁堆砌晦涩数学推导，每章 `images/` 目录配备 **3–5 张原创高清架构/数据流/Tile 切分 SVG→PNG 图解**（如 `Tensor Graph → Tile Graph → Block Graph → Execute Graph` 四级 IR 管线图、im2col 卷积展开图、LSTM 三门控数据流图、Multi-Head Attention 拆解图）。
2. **“排雷驱动”互动实验室**：将官方源码中真实高频的 **7 大新手踩坑点**（① 先 `import torch` 再 `import pypto` 防 `cxxabi` 冲突；② Kernel 禁用 `return`，须用 `out[:]`/`out.move`/`pypto.assemble`；③ `set_vec_tile_shapes` 维度阶数须与张量 rank 一致；④ 动态 Shape 不可用 `RunMode.SIM`；⑤ `pypto.loop` 禁用 `break`/`continue`；⑥ 忘记 `TILE_FWK_DEVICE_ID` 或 HDK 过低；⑦ FP16 `exp` 溢出需升精度 FP32）设计为“故意触发报错 → 读懂日志 → 修复通关”微实验。
3. **教学代码与练习代码严格解耦**：每个实操小节提供独立输入、清晰任务说明、`%%writefile` 待补全代码区与 `answer/` 独立参考实现（通过 `cat` 展示），确保学习者动手真写而非复制粘贴。

---

## 2. 能力分层递进与考核体系（对齐 `course_submission_criteria.md` §2）

| 能力层级 | 对应章节范围 | 核心能力目标 | 典型 PyPTO 算子成果 | 考核方式 |
| --- | --- | --- | --- | --- |
| **初级（入门筑基）** | **第 1–2 章**（数学基础与 PyPTO 入门、线性神经网络与 MLP） | 理解向量/矩阵/张量、概率、梯度与链式法则、损失函数、前向/反向传播、过拟合与正则化；掌握 `@pypto.jit`、`RunMode.SIM/NPU`、`set_vec_tile_shapes`、`set_cube_tile_shapes`、精度验证 | Vector Add、Dot、ReduceSum、Matmul、Linear+Bias、ReLU/Sigmoid/GELU/SiLU、MSE/CrossEntropy Loss、Dropout、SGD 更新算子 | 每节客观题/代码填空 + 章节实践（客观题 + 简/中/难 3 道编程题） |
| **中级（经典网络实战）** | **第 3–4 章**（CNN 卷积神经网络、RNN 循环神经网络与 Seq2Seq） | 理解局部连接、权重共享、多通道卷积与池化、残差连接；理解序列建模、梯度消失/爆炸、GRU/LSTM 门控与 Encoder-Decoder；掌握 `pypto.DYNAMIC` 动态 Shape、`pypto.loop`/`view`/`assemble` 与多函数组合 | im2col+Matmul 卷积算子、MaxPool/AvgPool、ResNet Residual Block、RNNCell、GRU/LSTM 门控融合算子、变长序列动态掩码算子 | 章节实践（客观题 + 3 道分级编程题：单算子补全 / 自定义 Tiling / 融合算子或精度调试） |
| **高级（大模型架构与调优）** | **第 5 章**（注意力机制与大模型 Transformer） | 完整理解 Scaled Dot-Product Attention、Multi-Head Attention、位置编码、RMSNorm/LayerNorm、SwiGLU FFN 与 Decoder-Only LLM 结构；掌握 FP32 升精度防溢出、可视化计算图/泳道图（`output/`）分析与 Tile 调优 | 手写数值稳定 Softmax（FP32 升精度）、手写 RMSNorm、Scaled Dot-Product Attention、Multi-Head Attention、迷你 Transformer Block 端到端前向推理 | 综合大作业（手写融合 Transformer 子模块 + Tile 参数性能对比调优报告） |

---

## 3. 课程完整目录结构规范（对齐 `course_submission_criteria.md` §3.1）

所有目录与文件名严格遵循**纯英文、数字、下划线与点号（零中文）**规范，共计 **5 大章 × 6 小节 = 30 个 Jupyter Notebook**（满足“至少 5 大章、每大章平均 5 小节以上”硬性要求），每章均配置 `README.md`、`answer/`、`images/`、`src/`：

```text
contrib/tutorials/pypto_zero_to_llm/
├── README.md                                  # 主入口（含 §3.2 必备五项：简介/人群/支持硬件/CANNLab镜像模板与Python内核/分章节目录）
├── 01_math_foundations/
│   ├── README.md                              # 本章导航与各小节跳转链接
│   ├── 01.01_chapter_intro.ipynb              # 章节概述（前置要求、章节目标、小节索引）
│   ├── 01.02_pypto_setup_and_hello_world.ipynb# CANN 9.1.0 / CANNLab 环境检查、SIM->NPU Hello World、7大排雷微实验
│   ├── 01.03_tensors_and_linear_algebra.ipynb # 标量/向量/矩阵/张量、降维、点积、矩阵乘（Vector & Cube PyPTO实现）
│   ├── 01.04_probability_and_distributions.ipynb # 概率基础、期望方差、Softmax 概率化与采样直觉（PyPTO实现）
│   ├── 01.05_calculus_gradients_and_chain_rule.ipynb # 导数、偏导数、梯度、链式法则与数值梯度校验（PyPTO实现）
│   ├── 01.06_chapter_test.ipynb               # 章节实践（客观题 + 简/中/难 3 道编程实践题）
│   ├── answer/                                # 01.02 ~ 01.06 全部客观题答案与编程题参考实现
│   ├── images/                                # 原创配图（PyPTO四级IR图、Vector/Cube架构图、链式法则计算图等）
│   └── src/                                   # 公共辅助脚本与解耦实践工程模板
├── 02_linear_nn_and_mlp/
│   ├── README.md
│   ├── 02.01_chapter_intro.ipynb
│   ├── 02.02_linear_regression_and_data_pipeline.ipynb # 线性回归、数据处理、MSE损失、手写PyPTO前向/反向与SGD
│   ├── 02.03_softmax_classification_and_mlp.ipynb      # 多分类交叉熵、MLP架构、激活函数（ReLU/Sigmoid/GELU/SiLU）性质与选用
│   ├── 02.04_fitting_and_hyperparameters.ipynb         # 欠拟合与过拟合、层数与隐藏单元数超参数实验
│   ├── 02.05_stability_init_and_regularization.ipynb   # 数值稳定性、Xavier/Kaiming初始化、权重衰减（L2）与Dropout（PyPTO实现）
│   ├── 02.06_chapter_test.ipynb               # 章节实践（客观题 + 简/中/难 3 道编程题：激活补全 / Linear+GELU Tiling / 融合Loss+反传）
│   ├── answer/
│   ├── images/
│   └── src/
├── 03_cnn_architectures/
│   ├── README.md
│   ├── 03.01_chapter_intro.ipynb
│   ├── 03.02_convolution_padding_and_stride.ipynb      # 局部连接、权重共享、二维卷积、填充与步幅（PyPTO im2col+matmul实现）
│   ├── 03.03_multi_channels_and_pooling.ipynb          # 多输入/多输出通道、1x1卷积、汇聚层（MaxPool/AvgPool PyPTO实现）
│   ├── 03.04_classic_cnn_alexnet_and_vgg.ipynb         # AlexNet 与 VGG 块化设计思想与 PyPTO 端到端构建
│   ├── 03.05_modern_cnn_resnet_and_densenet.ipynb      # 残差连接（ResNet）与稠密连接（DenseNet）的 PyPTO 模块实现
│   ├── 03.06_chapter_test.ipynb               # 章节实践（客观题 + 简/中/难 3 道编程题：AvgPool补全 / 多通道Conv Tiling / Conv+ReLU+ResAdd融合）
│   ├── answer/
│   ├── images/
│   └── src/
├── 04_rnn_and_seq2seq/
│   ├── README.md
│   ├── 04.01_chapter_intro.ipynb
│   ├── 04.02_sequence_text_and_language_model.ipynb    # 序列模型概念、文本预处理（词元化/词表）、语言模型与困惑度
│   ├── 04.03_rnn_and_gradient_challenges.ipynb         # RNN简洁实现（PyPTO动态Shape+loop/view/assemble）、长期依赖梯度消失与爆炸实验
│   ├── 04.04_gated_units_gru_and_lstm.ipynb            # 门控机制：GRU 与 LSTM 门控算子 PyPTO 实现与精度对拍
│   ├── 04.05_deep_birnn_and_seq2seq.ipynb              # 深度RNN、双向RNN、编码器-解码器架构与 Seq2Seq 翻译小实验
│   ├── 04.06_chapter_test.ipynb               # 章节实践（客观题 + 简/中/难 3 道编程题：动态裁剪 / GRU更新门Tiling / 融合LSTM Cell）
│   ├── answer/
│   ├── images/
│   └── src/
└── 05_attention_and_transformer/
    ├── README.md
    ├── 05.01_chapter_intro.ipynb
    ├── 05.02_attention_and_stable_softmax.ipynb        # 注意力机制直觉、Q/K/V、手写数值稳定FP32升精度Softmax与SDPA（PyPTO实现）
    ├── 05.03_multi_head_and_positional_encoding.ipynb  # 多头注意力（MHA）、正弦/旋转位置编码（RoPE直觉）PyPTO实现
    ├── 05.04_norm_ffn_and_transformer_block.ipynb      # LayerNorm/RMSNorm、FFN/SwiGLU、残差连接与完整 Transformer Block（PyPTO实现）
    ├── 05.05_llm_architecture_profiling_and_outlook.ipynb # Encoder-Decoder vs Decoder-Only LLM、output/计算图与泳道图调优、950 PyPTO Pro架构前瞻
    ├── 05.06_chapter_test.ipynb               # 章节实践（客观题 + 简/中/难 3 道编程题：RMSNorm补全 / 动态序列Mask Tiling / 融合Attention调优）
    ├── answer/
    ├── images/
    └── src/
```

---

## 4. 逐章知识点与 PyPTO 算子映射明细

### 第 1 章：`01_math_foundations`（数学基础与 PyPTO 极速上手）
- **必覆盖官方知识点**：标量/向量/矩阵/张量基本运算、降维（`sum`/`amax`）、点积、矩阵乘法、概率基本概念、导数/偏导数/梯度与链式法则。
- **核心 PyPTO API 教学**：
  - 导入顺序铁律（`import torch` 先于 `import pypto`）；
  - `@pypto.jit(runtime_options={"run_mode": pypto.RunMode.SIM | pypto.RunMode.NPU})`；
  - `pypto.Tensor[...]`、`pypto.DT_FP32/DT_FP16/DT_BF16`；
  - `pypto.set_vec_tile_shapes(...)`、`pypto.set_cube_tile_shapes(...)`；
  - 输出写回（`out[:] = ...`、`out.move(...)`）与精度对拍（`torch.testing.assert_close`、`pypto.verify`）。
- **核心配图（`images/`）**：PyPTO 四级 IR 编译管线图、AI Core Vector/Cube 直观类比图、标量到 3D 张量切片示意图、链式法则前向/反向数据流图。

### 第 2 章：`02_linear_nn_and_mlp`（线性神经网络与多层感知机）
- **必覆盖官方知识点**：线性回归 → 多层感知机（MLP）、定义神经网络架构、数据处理（Mini-Batch 切分与归一化）、损失函数（MSE、Softmax 交叉熵）、前向传播与反向传播、欠拟合与过拟合、数值稳定性与参数初始化、不同激活函数（ReLU/Sigmoid/Tanh/GELU/SiLU）性质与选用场景、层数与隐藏单元数超参数影响、权重衰减（L2）与暂退法（Dropout）。
- **PyPTO 算子实现清单**：`linear_forward_kernel`（Cube `pypto.matmul` + Broadcast Bias）、`relu/sigmoid/gelu/silu_kernel`（`pypto.erfc`/`exp`/`div`）、`mse_loss_kernel`、`dropout_kernel`（掩码乘与缩放）、`sgd_weight_decay_step_kernel`。
- **实验闭环**：在合成非线性分类/回归数据集上，用纯 PyPTO 算子拼装 2–3 层 MLP 完成训练与超参数/过拟合可视化对比。

### 第 3 章：`03_cnn_architectures`（卷积神经网络）
- **必覆盖官方知识点**：局部连接、权重共享、池化理论、二维卷积层、填充（Padding）与步幅（Stride）、多输入/多输出通道、汇聚层（MaxPool/AvgPool）、多通道使用、现代 CNN（AlexNet、VGG、ResNet 残差块、DenseNet 稠密连接块）。
- **PyPTO 算子实现清单**：`im2col` 展开 + `pypto.matmul` 构建通用 2D 多通道卷积（直观展示卷积如何高效映射到昇腾 Cube 单元！）、`max_pool2d_kernel` / `avg_pool2d_kernel`、`residual_add_relu_kernel`、`channel_concat` 验证。
- **实验闭环**：以小型图像张量（低计算量、CANNLab 几秒出结果）端到端对比 VGG Block、ResNet Residual Block 与 DenseNet Dense Block 的参数量、感受野与 PyPTO 前向输出精度。

### 第 4 章：`04_rnn_and_seq2seq`（循环神经网络与序列建模）
- **必覆盖官方知识点**：序列模型基本概念、文本预处理（分词/词表映射/滑窗采样）、语言模型、RNN 简洁实现、长期依赖下的梯度消失与梯度爆炸、GRU（重置门/更新门）、LSTM（遗忘门/输入门/输出门/细胞状态）、深度 RNN、双向 RNN、编码器—解码器架构与 Seq2Seq。
- **PyPTO 算子实现清单**：引入 **动态 Shape 与控制流**（`pypto.DYNAMIC` + `pypto.loop` + `pypto.view` + `pypto.assemble`，并明确标注动态 Shape 须在 A2/A3 `RunMode.NPU` 执行、循环内禁用 `break`/`continue`），实现 `rnn_cell_kernel`、`gru_cell_kernel`、`lstm_cell_kernel` 及反向时间步拼接逻辑。
- **实验闭环**：用可视化梯度范数曲线演示普通 RNN 随序列拉长出现的梯度衰减，再用 PyPTO 实现的 GRU/LSTM 与迷你 Seq2Seq 字符反转任务验证长期依赖缓解效果。

### 第 5 章：`05_attention_and_transformer`（注意力机制与大模型 Transformer）
- **必覆盖官方知识点**：注意力机制核心思想、Scaled Dot-Product Attention、Multi-Head Attention、Embedding 与位置编码、LayerNorm / RMSNorm、前馈网络 FFN / SwiGLU、残差连接、Transformer 完整结构（Encoder-Decoder 与现代 Decoder-Only LLM）。
- **PyPTO 算子实现清单**：
  - 手写数值稳定 Softmax（`cast(FP32) → amax → sub → exp → sum → div(..., PrecisionType.INTRINSIC) → cast`）并与内置 `pypto.softmax` 对拍；
  - 手写 `rms_norm_kernel` 并与内置 `pypto.rms_norm` 对拍；
  - 组合多 JIT 函数实现 `scaled_dot_product_attention`、`multi_head_attention`、`swiglu_ffn` 与完整迷你 Transformer Block；
  - 解读 `output/` 生成的计算图与泳道图（PyPTO Toolkit），实操调整 `set_vec_tile_shapes` / `set_cube_tile_shapes` 观察耗时变化；
  - 末节附 **Ascend 950 PyPTO Pro (SPMD) 架构前瞻**（纯概念对照表，严禁在 A2/A3 实操）。

---

## 5. Notebook 规范、环境验证与 21 项 PR 自检保障

1. **统一格式规范（Check 10–16 & 20）**：
   - 每个 Notebook 严格使用 2–4 级标题，所有表格采用 `<table style="text-align:left">` HTML 格式，图片居左对齐并存放于同章 `images/` 相对路径引用；
   - 每个中间小节固定三段式：`小节概述 → 教程内容（前置概念→用法→可运行示例）→ 课后练习/实践（%%writefile + cat answer/...）`；
   - 提交 `cann-learning-hub` PR 前运行统一脚本自动化检查：目录命名无中文、无死链、HTML 表格规范、**清空全部 code cell 输出（Check 20）**、无敏感信息与内部环境引用。
2. **外部 CANNLab 环境开箱验证（Check 17–19）**：
   - 通过官方 hidevlab / CANNLab 申请外部开发者可复现的 Atlas A2/A3（CANN 9.1.0+）云开发环境，逐一从上到下无报错运行全部 30 个 Notebook；
   - 在课程主 `README.md` 精确填写实测的 **NPU 镜像模板名称** 与 **`which python` 实测 Python 内核版本**，并附官方 CANNLab 体验指南链接；
   - 同步核验 `<0.5B` 算子/模型实验可在 `cann-learning-hub` 在线体验 notebook 直接运行。
3. **合规与 AI 辅助声明**：
   - 课程全部文本、代码、算子与配图均为 100% 原创公开技术内容，不引用任何私有内部仓库、未公开硬件性能表或受限数据；遵循《人工智能生成合成内容标识办法》（GB 45438-2025）做诚实标注。
