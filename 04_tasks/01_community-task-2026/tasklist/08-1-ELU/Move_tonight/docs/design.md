# ELU 算子设计文档

> 任务来源：8 月社区任务 —— ELU 算子开发（Ascend C C API / Vector-Core）。
> 交付目标仓：`https://gitcode.com/cann/asc-devkit`；
> 交付目录：`examples/02_simd_c_api/03_c_api/02_reg_vector_compute/elu/`。
> 适配硬件：Ascend 950；CANN 版本：9.0.0 ~ 9.1.0。本文按社区任务设计模板组织。

# 1. 需求背景（required）

## 1.1 需求来源

任务要求基于 Ascend C C API（寄存器级 Vector Compute）实现 ELU
（Exponential Linear Unit）样例，全程仅使用 Vector Core，禁止调用 Cube
单元；作为 `asc-devkit` 的 SIMD C API 样例交付，并附带测试报告与易用性
Issue。本任务不注册 GE/aclnn 算子，无 op_host/op_kernel/op_api 三段式，
以独立可编译、可运行的样例形式交付。

## 1.2 参考实现

| 对象 | 路径 / 链接 |
| --- | --- |
| SIMD C API Add 样例 | `asc-devkit/examples/02_simd_c_api/00_introduction/01_add/c_api_async_add` |
| 寄存器级 Abs 与校验脚本 | `asc-devkit/examples/01_simd_cpp_api/03_basic_api/02_reg_vector_compute/abs` |
| 官方 ELU 语义 | `ops-nn/activation/elu/README.md`、CANN 算子 API 文档 `elu` |
| 精度标准 | `opbase/docs/zh/ops_precision_standard/experimental_standard.md` |

## 1.3 现状与差距

`asc-devkit` 现有 SIMD C API 样例覆盖 Add、Abs 等基础逐元素算子，尚无
包含指数运算与双分支选择的 ELU 样例。ELU 的计算链路较长（乘法 → 指数 →
减法 → 乘法 → 选择），适合作为寄存器级流水编排与掩码尾块处理的示范。

# 2. 需求分析（required）

## 2.1 数学定义

```text
ELU(x) = scale * x                                      , x > 0
         alpha * scale * (exp(x * inputScale) - 1)      , x <= 0
```

| 参数 | 类型 | 语义 |
| --- | --- | --- |
| alpha | float 标量 | 负值区饱和幅值系数 |
| scale | float 标量 | 整体缩放系数 |
| input_scale | float 标量 | 指数输入缩放系数 |
| x / dst | float 或 float16 | 输入 / 输出，ND，元素数任意 |

## 2.2 需求拆解

| 编号 | 需求 | 说明 |
| --- | --- | --- |
| R01 | 支持 float、float16 | 两种 dtype 独立编译路径 |
| R02 | 正负分支 + Select 融合 | 正值线性、负值指数 |
| R03 | 纯 Vector Core | 禁止 Cube、禁止 Host 串行计算 |
| R04 | 泛化 Shape | 1、32、1024、2048 及任意长度 |
| R05 | 尾块与掩码 | 非整 repeat 长度不越界、不丢元素 |
| R06 | 精度达标 | opbase 生态精度标准 |
| R07 | 可复现 | README + 编译脚本 + 精度校验脚本 |

## 2.3 约束与边界

- 输入取值范围按任务书测试计划覆盖 `[-100, 100]`。
- 所有计算在 Device 侧批量完成，Host 仅做参数与内存准备。
- UB 分配需覆盖输入、输出与临时寄存器溢出空间，禁止越界。
- `float16` 使用 16 位掩码，`float` 使用 32 位掩码。
- 不要求性能指标，但需保证流水编排合理、无明显串行瓶颈。

# 3. 详细设计（required）

## 3.1 样例结构

```text
elu/
├── CMakeLists.txt
├── elu_custom.asc              # Device kernel（C API）
├── main.cpp                    # Host 侧参数/内存/Launch
├── scripts/
│   ├── gen_data.py             # 生成输入与 CPU golden
│   └── verify.py               # 精度校验
└── README.md                   # 编译、运行、测试说明
```

## 3.2 Kernel 设计

### 3.2.1 总体流程

```text
GM(x) --asc_copy_gm2ub_align--> UB(x_local)
      --asc_loadalign--> Vector Register
      --mask + 分支计算 + select--> Register(y)
      --asc_storealign--> UB(y_local)
      --asc_copy_ub2gm_align--> GM(dst)
```

流水同步：MTE2→V 使用 `notify/wait`，V→MTE3 使用 `notify/wait`；
每个 tile 内计算与下一 tile 搬入可重叠。

### 3.2.2 计算步骤

1. 依据 `data_len` 生成有效掩码：
   `vmask = asc_update_mask_b32(data_len)`（float）或
   `asc_update_mask_b16(data_len)`（float16）；
2. `pos = asc_mul_scalar(x, scale, vmask)`；
3. `tmp = asc_mul_scalar(x, input_scale, vmask)`；
4. `tmp = asc_exp(tmp, vmask)`；
5. `tmp = asc_add_scalar(tmp, -1.0, vmask)`；
6. `tmp = asc_mul_scalar(tmp, alpha, vmask)`；
7. `neg = asc_mul_scalar(tmp, scale, vmask)`；
8. `cmp = asc_gt_scalar(x, 0.0, vmask)`；
9. `y = asc_select(pos, neg, cmp, vmask)`；
10. `asc_storealign(y_local, y, vmask)`。

所有标量参数在 kernel 入口以值传递，避免 Host 逐元素参与。

### 3.2.3 尾块处理

- 每次处理一个 repeat 长度的数据，最后一个 tile 使用 `data_len` 生成
  有效掩码；
- 加载、计算、存储均受掩码约束，尾部无效 lane 不写回；
- GM 搬运按 32B 对齐长度计算，尾块使用对齐搬运 + 掩码保护。

## 3.3 Host 设计

1. 解析 `n`、`alpha`、`scale`、`input_scale`、dtype；
2. 分配并初始化 Device 输入/输出；
3. 按 UB 容量计算 `blockDim` 与每 block 处理元素数；
4. Launch `elu_custom<<<numBlocks, 0, stream>>>(...)`；
5. 同步并拷回结果，调用 `scripts/verify.py` 与 golden 比对。

Host 侧不执行任何逐元素 `for` 循环计算。

## 3.4 精度设计

- float：按 opbase FLOAT32 档阈值比较；
- float16：按 FP16 档阈值比较，允许 Cast 误差；
- Golden 由 NumPy 按分段公式生成，`x <= 0` 分支使用 `expm1` 减少
  小值相减误差；
- 测试覆盖 `x = 0`、极小负值、较大负值、正值与 `[-100, 100]` 均匀采样。

## 3.5 测试计划

| 项 | 内容 |
| --- | --- |
| dtype | float、float16 |
| Shape | 1、32、1024、2048，另补非整 repeat 长度 |
| 数据范围 | `[-100, 100]`，含 0 与边界附近值 |
| alpha/scale/input_scale | 默认 1.0 及非 1 组合 |
| 精度 | opbase 生态算子精度标准 |
| 内存 | 无越界、无未初始化读 |

## 3.6 易用性反馈

开发过程中记录 C API 文档歧义、接口行为、编译/调试体验等问题，按
`asc-devkit` Issue 规范提交，并在交付说明中附链接。

# 4. 交付件

1. `asc-devkit` 样例代码（`elu/` 目录）与 README；
2. 精度测试脚本、测试数据与结果；
3. 自测报告（用例、精度对比、运行截图）；
4. 易用性 Issue 链接（如有）；
5. 本设计文档。

# 5. 风险与规避

| 风险 | 规避 |
| --- | --- |
| 指数溢出 | 测试覆盖 `x=-100`，按 IEEE 输出 0 附近值 |
| 正负分支 select 掩码错误 | 0 归入负值分支，专项用例 |
| float16 掩码长度不匹配 | 按 dtype 选择 b16/b32 掩码 |
| 尾块越界 | 掩码 + 对齐搬运双重保护 |
| Host 串行计算 | 所有计算在 kernel 内完成，Code Review 检查 |

# 6. 验收标准

| 项 | 标准 |
| --- | --- |
| 功能 | float/float16、正负分支、零边界正确 |
| 精度 | opbase 生态算子精度标准 |
| 泛化 | 任务书 Shape 与非整 repeat 长度全部通过 |
| 约束 | 纯 Vector Core、无 Host 串行计算、无越界 |
| 文档 | 设计、README、测试报告完整可复现 |
