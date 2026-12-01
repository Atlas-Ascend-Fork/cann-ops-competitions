# KaiserWindow 算子设计文档（SiP 仓，Atlas A2/A3 + Ascend 950）

> 依据《KaiserWindow_task_doc(A2A3A5).md》（2026-10-28 发布）编写，按官方设计模板组织。
> 交付目标仓：https://gitcode.com/cann/sip （kernel 直调接口 `asdKaiserWindow` + Torch 封装 `torch_sip.asd_kaiser_window`，同仓交付）。

---

# 1. 需求背景（required）

## 1.1 需求来源

CANN 生态 10 月社区任务「torch_npu 支持 kaiser_window 接口（A2/A3/950）」。torch.kaiser_window 是
PyTorch 的凯泽窗生成接口，输出由 `window_length / periodic / beta` 唯一确定；昇腾软件栈当前没有该
算子的原生实现。本任务在昇腾 NPU 上基于 Ascend C 开发 KaiserWindow 算子，取值与边界行为与
`torch.kaiser_window`（PyTorch 2.7.1）完全一致：

```text
N     = window_length - 1 (periodic=False，对称窗)  |  window_length (periodic=True)
alpha = N / 2
r[i]  = (i - alpha) / alpha          t[i] = sqrt(|1 - r[i]^2|)
out[i] = I0(beta · t[i]) / I0(beta)   i = 0..window_length-1     （I0：第一类零阶修正贝塞尔函数）
window_length = 0 → 空张量；window_length = 1 → [1.0]（与 periodic、beta 无关）
```

| 材料 | 用途 |
| --- | --- |
| 任务书 `KaiserWindow_task_doc(A2A3A5).md` | 接口口径（§2.3）、边界行为表（§2.1）、约束（§2.5）、精度/性能分档判据（§3.2/§3.3）、交付位置（§5） |
| `test_cases/`（readme、性能 case 表、golden 口径） | 官方用例、A100/H100 标杆、精度 golden（CPU `torch.kaiser_window` float64） |
| SiP 仓（https://gitcode.com/cann/sip ）与 `sip_pta/README.md` | 工程框架（Operation/Kernel 注册约定）与 PTA 封装方式 |
| aten `Math.h` `calc_i0` | I0 的分段 Chebyshev 参考实现（系数与分段阈值照搬） |

## 1.2 背景介绍

### SiP 仓现状与缺口

| 对象 | 现状 | 对本任务的意义 |
| --- | --- | --- |
| `include/base_api.h` / `core/base/` | SiP kernel 入口约定（extern "C"、`AspbStatus` 返回码、aclTensor 承载、stream + workspace 调用约定参数） | 新增 `asdKaiserWindow` / `asdKaiserWindowGetWorkspaceSize` 声明与入口实现 |
| `ops/base/<op>/`（Operation + Kernel 注册、tiling、op_kernel） | 既有 base 算子的工程模板（InferShapeImpl / GetBestKernel / CanSupport / GetTilingSize / InitImpl） | KaiserWindow 按 `ops/base/kaiser_window/` 同构落位 |
| `configs/op_list.yaml` | SoC 支持表（ascend910b / ascend950） | 注册 `KaiserWindowOperation` / `KaiserWindowKernel`，A2/A3 与 A5 均 true |
| `sip_pta/`（TORCH_LIBRARY 封装） | PyTorch 扩展封装方式（NPUGuard → at::empty → aclTensor → EXEC_FUNC） | 新增 `torch_sip.asd_kaiser_window`，Python 签名与 torch.kaiser_window 一致 |
| 全仓 `kaiser_window` | 无命中 | 本任务新增 |

# 2. 需求分析（required）

## 2.1 接口定义（任务书 §2.3）

```c
extern "C" {
AsdSip::AspbStatus asdKaiserWindowGetWorkspaceSize(size_t *workspaceSize);   // 恒返回 0
AsdSip::AspbStatus asdKaiserWindow(aclTensor *outTensor, int64_t windowLength,
                                   bool periodic, double beta,
                                   void *stream, void *workspace);
}
```

- `AspbStatus`：成功 `ACL_SUCCESS`；失败 `ACL_ERROR_INVALID_PARAM` /
  `ACL_ERROR_UNSUPPORTED_DATA_TYPE` 等（SiP 仓统一返回码）；
- `outTensor`：1 维连续张量，shape[0] = windowLength，dtype ∈ {FLOAT16, BFLOAT16, FLOAT32}
  （Torch 侧 dtype 缺省按 float32），SiP 侧只写不读；
- Torch 侧：`torch_sip.asd_kaiser_window(window_length, periodic=True, beta=12.0, *, dtype=None,
  layout=torch.strided, device=None, requires_grad=False)`，参数面与 torch.kaiser_window 一致；
  `window_length < 0`、dtype 不在支持范围、device 非 npu 时 `TORCH_CHECK` 报错。

## 2.2 边界行为表（须与参考实现逐条一致，任务书 §2.1）

| 场景 | 参考（torch CPU）行为 | 本算子设计 |
| --- | --- | --- |
| window_length = 0 | 空张量 | GetWorkspaceSize 正常返回 0；不启动计算 kernel |
| window_length = 1 | `[1.0]`，与 periodic、beta 无关（含 NaN、±inf） | Host 短路：1 元素填充 1.0，不按公式计算 |
| window_length = 2, periodic=False | `[1/I0(β), 1/I0(β)]` | 公式路径 |
| window_length = 2, periodic=True | `[1/I0(β), 1.0]` | 公式路径 |
| window_length = 3, periodic=False | `[1/I0(β), 1.0, 1/I0(β)]` | 公式路径 |
| beta = 0 | 全 1 | Host 短路：填充 1.0（核内不得出现 0/0） |
| beta < 0 | 结果与 \|beta\| 相同 | Host 取 \|beta\|（i0e 为偶函数） |
| beta = NaN / ±inf | window_length ≥ 2 时全 NaN | Host 短路：填充 NaN |

## 2.3 需求拆解

| # | 需求 | 来源 | 设计对应 |
| --- | --- | --- | --- |
| R01 | `out[i] = I0(β·t[i])/I0(β)`，与 torch.kaiser_window 逐值一致 | §2.1 | i0e 数值形式 + calc_i0 Chebyshev（§3.1.1/§3.2.2） |
| R02 | 边界行为表逐条一致（短路、钳制、beta 契约） | §2.1 | Host 短路分派 + 端点钳制（§3.2.1/§3.2.2） |
| R03 | SiP 接口约定（AspbStatus + aclTensor + stream + workspace，workspace=0） | §2.3/§3.4 | 入口与 workspace 设计（§3.2.0/§3.2.1） |
| R04 | Torch 封装签名与 torch.kaiser_window 一致 | §2.3 | sip_pta 封装（§3.2.3） |
| R05 | A2/A3（ascend910b, arch22 AIV）与 A5（ascend950, RegBase/MicroAPI）分路径 | §2.2 | 双路径 kernel（§3.2.2） |
| R06 | 精度：golden float64 收窄后逐元素；matched_ratio ≥ 0.99；动态 ULP 锚点 | §3.2 | 测试工程（§4.2） |
| R07 | 性能：A2/A3 ratio = T_A100/T_NPU ≥ 0.8；A5 ratio = T_H100/T_NPU ≥ 0.4 | §3.3 | 性能反算（§3.2.5） |
| R08 | 确定性：同参数两次执行逐位一致；内存：workspace == 0、无中间 GM 张量 | §2.5/§3.4 | 固定分核与求值顺序（§3.2.4） |

# 3. 详细设计（required）

## 3.1 算子分析

### 3.1.1 数学公式与数值形式

```text
i0e(x) = exp(-|x|) · I0(x)                      （指数缩放的 I0，避免大 x 溢出）
out[i] = i0e(β·t[i]) / i0e(β) · exp(β·(t[i] − 1))   （i0e(β) 为 tile 内标量常量，只算一次）
r[i]   = (2i − N) / N                           （分子在整型域精确计算后转 float32 再除，避免抵消）
t[i]   = sqrt(|1 − r[i]²|)                      （端点钳制：先取绝对值再开方，端点不出现 NaN）
```

I0 的求值照搬 aten `Math.h` 的 `calc_i0`：分段 Chebyshev 展开（系数表与分段阈值常量化）。
本算子**无张量输入**——纯计算 + 写出，访存仅为 out 的写出。

### 3.1.2 支持数据类型

out：FLOAT16 / BFLOAT16 / FLOAT32（Torch 侧缺省 float32）。计算在 FP32 完成
（i0e/Exp/Sqrt 均为向量 FP32），按输出 dtype IEEE round-to-nearest-even 收窄。
golden 为 CPU `torch.kaiser_window(dtype=torch.float64)` 收窄到输出 dtype。

## 3.2 算子实现

### 3.2.0 文件布局（任务书 §2.2）

```text
core/base/kaiser_window.cpp                          # 新增：aclTensor 入口（校验/OpDesc/RunAsdOpsV2 下发）
include/base_api.h                                   # 修改：声明 asdKaiserWindow / asdKaiserWindowGetWorkspaceSize
ops/base/kaiser_window/CMakeLists.txt                # 新增：add_operation / add_kernel
ops/base/kaiser_window/kaiser_window_operation.cpp   # 新增：Operation 注册（InferShapeImpl / GetBestKernel）
ops/base/kaiser_window/kaiser_window/kaiser_window_kernel.cpp   # 新增：Kernel 注册（CanSupport / GetTilingSize / InitImpl）
ops/base/kaiser_window/kaiser_window/tiling/         # 新增：tiling_data.h / kaiser_window_tiling.h/.cpp
ops/base/kaiser_window/kaiser_window/op_kernel/      # 新增：kaiser_window.cpp/.h（Ascend C kernel：arch22 + arch35）
ops/include/params/kaiser_window.h                   # 新增：OpParam::KaiserWindow
ops/base/CMakeLists.txt                              # 修改：add_subdirectory(kaiser_window)
configs/op_list.yaml                                 # 修改：ascend910b: true、ascend950: true
sip_pta/csrc/base/kaiser_window.cpp                  # 新增：TORCH_LIBRARY_FRAGMENT(torch_sip) 注册 asd_kaiser_window
sip_pta/torch_sip/__init__.py                        # 修改：Python 签名封装
sip_pta/test/base/kaiser_window.py                   # 新增：单算子自测脚本（与 CPU 参考比对）
```

### 3.2.1 Host/SiP 入口侧设计

1. **校验**（`core/base/kaiser_window.cpp`）：outTensor 非空且 1 维、连续、
   shape[0] == windowLength、dtype ∈ 支持集；违例返回对应 `AspbStatus` 错误码
   （`ACL_ERROR_INVALID_PARAM` / `ACL_ERROR_UNSUPPORTED_DATA_TYPE`）；
2. **短路分派**（任务书 §2.1 边界表）：
   - windowLength = 0 → SUCCESS，不启动 kernel；
   - windowLength = 1 → 1 元素填充 1.0（与 beta 无关）；
   - beta = NaN / ±inf（且 windowLength ≥ 2）→ 全 NaN 填充；beta = 0 → 全 1 填充；
   - beta < 0 → 取 |beta| 进入公式路径；
3. **workspace**：`asdKaiserWindowGetWorkspaceSize` 恒返回 0；执行接口的 workspace
   参数按调用约定保留（传 nullptr 合法）；
4. **tiling**：按 windowLength 与 SoC 核数均分元素（K ≤ 核数，每核一段连续区间，
   尾核吃余数）；periodic/beta(N 取定)/dtype 随 tiling 下发。

### 3.2.2 Kernel 侧设计（双路径，本任务技术主体）

- **A2/A3（ascend910b，arch22 AIV 向量路径）**：每核处理连续元素段——
  向量 pass 序列：索引 → `(2i−N)` 整型精确 → `/N` → `r²` → `1−r²` → Abs → Sqrt → `t`；
  `x = β·t` → `i0e(x)`（calc_i0 分段 Chebyshev：按 x 落入分段选系数组，
  Horner/Estrin 向量 FMA 求值）→ `exp(β·(t−1))` → 乘 tile 内标量 `1/i0e(β)`
  → 按输出 dtype 收窄 → MTE3 连续写出；
- **A5（ascend950，RegBase/MicroAPI，arch35）**：与 A2/A3 分开组织代码
  （任务书 §2.2 要求），同一数学序列用 MicroAPI 向量寄存器实现；
- **端点钳制**：`sqrt(|1−r²|)` 的 Abs 在 Sqrt 之前，端点 r² 略大于 1 时不产生 NaN；
- **无输入装载**：kernel 不读 GM（无 MTE2 输入流），仅 MTE3 写出——无需 double buffer，
  向量 pass 之间以 V 管线依赖屏障衔接；
- **常数单次求值**：`i0e(β)` 在每核段首算一次（标量），全段复用；
- **确定性**：分核区间固定（仅依赖 windowLength 与核数）、向量求值顺序固定
  （同一 Chebyshev 系数序、同一 Horner 序）→ 同参数两次执行逐位一致。

### 3.2.3 Torch 封装（sip_pta）

- C++（`sip_pta/csrc/base/kaiser_window.cpp`）：`TORCH_LIBRARY_FRAGMENT(torch_sip)` 注册
  `asd_kaiser_window`，`TORCH_LIBRARY_IMPL(torch_sip, PrivateUse1)` 绑定 NPU 实现：
  NPUGuard 绑定设备 → 按 dtype/device `at::empty` 建 out（连续）→
  `CreateAclTensorFromAtTensor` → `EXEC_FUNC` 调 `AsdSip::asdKaiserWindow`；
  `TORCH_CHECK`：window_length ≥ 0、dtype ∈ {float16, bfloat16, float32}、device 为 npu；
- Python（`torch_sip/__init__.py`）：签名与 torch.kaiser_window 一致
  （periodic=True、beta=12.0、dtype=None → float32、layout/requires_grad 透传）；
- 自测脚本 `sip_pta/test/base/kaiser_window.py`：与 CPU 参考逐 dtype/长度/periodic/beta 比对。

### 3.2.4 关键技术点与风险

| 风险 | 缓解 |
| --- | --- |
| I0 求值与 aten `calc_i0` 不一致（系数/分段阈值抄错） | 系数表常量化并逐项核对 aten `Math.h`；FP32 求值误差远低于收窄后容差 |
| 端点 NaN（r² 浮点略大于 1） | `sqrt(\|1−r²\|)` Abs 先于 Sqrt；端点专项用例 |
| 大 β 下 I0(β) 溢出 | i0e 指数缩放形式（任务书 §2.1 第 5 条），`i0e(β)` 与 `i0e(βt)` 同缩放 |
| 小长度 case（L=4/4096）为发射开销主导 | 轻量填充 kernel 处理短路 case；公式路径压 init 链（≤ 8us 目标） |
| arch22 与 arch35 双路径一致性 | 同一数学序列两份实现共享系数表与测试脚本；分档各自对拍 golden |

### 3.2.5 性能设计反算（R07）

判据（分档）：A2/A3 `ratio = T_A100 / T_NPU ≥ 0.8`；A5 `ratio = T_H100 / T_NPU ≥ 0.4`；
计时口径 = 单次接口调用 Device 平均耗时（不含 Host 构造 out 与比对）。性能 case 表：

| 序号 | dtype | windowLength | periodic | beta | 规模档 |
| --- | --- | --- | --- | --- | --- |
| 1 | FLOAT32 | 4 | False | 78.076 | small |
| 2 | FLOAT32 | 4096 | False | 10.109 | small |
| 6 | FLOAT16 | 65536 | True | 30.301 | medium |
| 9 | FLOAT32 | 4194304 | True | 51.462 | large |
| 10 | FLOAT16 | 4194304 | False | 35.361 | large |

本算子无输入读，流量 = out 写出（large FLOAT32 16.8MB@1.44TB/s ≈ 12us 底线）；
计算量 ~30 FLOP/元素（Chebyshev + Exp + Sqrt）× 4.19M ≈ 126 MFLOP，40 AIV 核
向量 FMA 下 < 10us——large 档预算 ~25us；small/medium 档以固定开销 ≤ 8us 为目标
（GPU 小档为发射主导，A100 同样受限）。采集口径：Device 平均单次耗时（warmup 后采样）；
spike 以 L=4 与 L=4194304 双锚点校准后回填自测报告。

### 3.2.6 内存

`asdKaiserWindowGetWorkspaceSize` 返回 0；运行期无中间 GM 张量；占用 = out 张量
（windowLength × sizeof(dtype)）。

## 3.3 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Atlas A2 系列产品（ascend910b，arch22） | √ |
| Atlas A3 系列产品（ascend910b，arch22） | √ |
| Ascend 950（A5，ascend950，RegBase/MicroAPI） | √ |

CANN 9.2.0（与 SiP 仓版本配套）；torch 2.7.1 + torch_npu 2.7.1；torch_sip 由
sip_pta 构建（`bash build.sh --install`）。

## 3.4 算子约束限制

out 为 1 维连续独立输出（不复用输入、不返回视图、不与其他张量重叠）；不支持广播
（shape 由 windowLength 唯一确定）；windowLength 为 host 标量（非动态 shape）；
windowLength = 0 合法（空张量）；0 维 Tensor 不合法；确定性计算要求
（同参数两次执行逐位一致）；workspace 为 0。

# 4. 可维可测分析

## 4.1 精度/性能标准

- 精度：`|actual − golden| ≤ atol + rtol×|golden|`，matched_ratio ≥ 0.99，
  `max_abs_error_limit = max(兜底值, 32×ULP(g_low))`（g_low 为最大误差点 golden 收窄值）；
  ±inf/NaN 按 §3.2 规则；golden = CPU `torch.kaiser_window(dtype=torch.float64)` 收窄；
  按 dtype 档（FLOAT16 2⁻¹⁰ / BFLOAT16 2⁻⁷ / FLOAT32 2⁻¹³）；
- 性能：§3.3 case 表逐条分档判据（A2/A3 ≥ 0.8×A100；A5 ≥ 0.4×H100）；
- 内存：workspaceSize == 0 且无中间 GM 张量；
- 确定性：同参数复跑逐位一致。

## 4.2 测试方案

1. **用例**：边界表全部场景（L=0/1/2/3、beta=0/<0/NaN/±inf）、dtype × 长度
   （small/medium/large 至 4194304）× periodic × beta 扫描、非对齐长度
   （2047/4095 等）、性能 case 表 10 条；负向：window_length < 0、非法 dtype、
   device 非 npu（Torch 侧 TORCH_CHECK）、0 维/非连续/shape 不符（SiP 入口错误码）；
2. **工程**：`sip_pta/test/base/kaiser_window.py` 与 CPU 参考比对可直接运行；
   SiP 侧 Operation/Kernel 注册按仓内单测框架接入；`configs/op_list.yaml` 两 SoC 注册；
3. **精度回归**：三 dtype × 全长度档对拍 golden（动态 ULP 锚点）；
4. **性能回归**：10 条 case Device 平均耗时 vs 标杆分档余量表；
5. **README**：sip_pta 构建安装与运行说明（对齐 `sip_pta/README.md`）。

## 4.3 兼容性分析

- kernel 与 Torch 封装同仓（SiP）交付，sip_pta 与 asdsip 库同源构建；
- 新增 Operation/Kernel 不影响既有 base 算子；`op_list.yaml` 仅追加条目；
- 不引入仓外依赖（golden 由 torch CPU 生成，随 torch 2.7.1）。

# 5. 参考链接

1. 任务书：KaiserWindow_task_doc(A2A3A5).md（2026-10-28）
2. SiP 仓：https://gitcode.com/cann/sip （sip_pta/README.md 封装方式）
3. PyTorch torch.kaiser_window：https://pytorch.org/docs/stable/generated/torch.kaiser_window.html
4. PyTorch aten `Math.h` 的 `calc_i0`（源码路径 aten/src/ATen/native/Math.h，随 PyTorch 2.7.1 发布包）
