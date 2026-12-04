# aclblasCsyrkEx（Atlas 950PR / arch35）算子设计文档

## 1. 概述与语义定义

`aclblasCsyrkEx` 对标 cuBLAS `cublasCsyrkEx`，在 Atlas 950PR（`dav-3510` / `arch35`）上实现列主序单精度复数对称矩阵秩-$k$ 更新（扩展数据类型接口）：

$$C \leftarrow \alpha \cdot \mathrm{op}(A)\,\mathrm{op}(A)^{T} + \beta \cdot C$$

- **接口签名**（声明于 `include/cann_ops_blas.h`）：
  ```cpp
  aclblasStatus_t aclblasCsyrkEx(
      aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans,
      int n, int k,
      const aclblasComplex* alpha, const void* A, aclDataType Atype, int lda,
      const aclblasComplex* beta, aclblasComplex* C, aclDataType Ctype, int ldc);
  ```
- **数据类型组合**：
  - `(ACL_COMPLEX64, ACL_COMPLEX64)`：`A` 与 `C` 均为 8 字节交错单精度复数 `aclblasComplex`；
  - `(ACL_INT8, ACL_COMPLEX64)`：`A` 为 2 字节交错 complex-int8 结构体 `aclblasComplex8i { int8_t real; int8_t imag; }`（对应 `CUDA_C_8I`），在计算前无损升精度至 FP32/HF32 参与乘加，`C` 保持 `ACL_COMPLEX64`；
  - 其他组合返回 `ACLBLAS_STATUS_NOT_SUPPORTED`。
- **对称语义**：`trans = ACLBLAS_OP_C` 与 `ACLBLAS_OP_T` 等价（不共轭）；仅读写 `uplo` 指定的上/下三角，未引用三角与前导维 padding 区保持逐字节不变；对角元素 `C(i, i)` 的虚部作为有效数据保留、不置零。
- **标量与校验顺序**：`alpha`、`beta` 同时支持 Host 与 Device 指针（不允许混用）。入口严格按 `handle -> n/k >= 0 -> uplo/trans -> lda/ldc -> alpha/beta 非空 -> Atype/Ctype -> n == 0 提前返回 -> C/A 非空` 顺序校验，`n = 0` 不豁免结构参数校验；`k = 0` 或 `alpha = (0,0)` 时不引用 `A`，`beta = (1,0)` 直接返回，否则仅对目标三角做 `C = beta * C`。

---

## 2. 架构与多路径调度设计

针对 Ascend 950PR（`arch35`，28 AIC + 56 AIV，支持 SIMT、MicroAPI SIMD 与 `MIX_AIC_1_2` 片上融合）的硬件特性，`csyrk_ex_host.cpp` 按规模、数据类型与标量配置选择五条执行路径：

```mermaid
flowchart TD
    A["aclblasCsyrkEx 入口校验"] --> B{"n == 0?"}
    B -- 是 --> R0["返回 SUCCESS"]
    B -- 否 --> C{"k == 0 或 alpha == (0,0)?"}
    C -- "是 & beta==(1,0)" --> R1["Quick Return"]
    C -- "是 & beta!=(1,0)" --> P0["SIMT Beta-Scale (csyrk_ex_beta_scale_kernel)"]
    C -- 否 --> D{"complex64 & alpha=(1,0), beta=0 & 128<=n<=256, k<=128 & 紧凑?"}
    D -- 是 --> P1["56核 Pack + MIX_AIC_1_2 片上 3M 融合 (csyrk_ex_onchip_kernel)"]
    D -- 否 --> E{"(n<=64 & k<=128) 或 (n<=32 & k<=256)?"}
    E -- 是 --> P2["紧凑三角 Warp 并行直算 SIMT (csyrk_ex_direct_kernel)"]
    E -- 否 --> F{"Atype == ACL_INT8?"}
    F -- 是 --> P3["INT8 SIMT 解交织 -> 单通精确 HF32 4M Cube -> MicroAPI SIMD Combine"]
    F -- 否 --> P4["融合解交织+HF32残差 -> 补偿 HF32x3 / FP32 4M Cube -> MicroAPI SIMD Combine"]
```

### 2.1 退化路径：`csyrk_ex_beta_scale_kernel`
当 `k == 0` 或 `alpha == (0,0)` 且 `beta != (1,0)` 时，不申请任何 workspace、不触碰指针 `A`，直接用单次 SIMT kernel 将目标三角的线性索引二分映射到 `(row, col)` 完成原地缩放；`beta == (0,0)` 时直接写 `0.0f` 避免读取 `C` 中可能存在的 `NaN/Inf`。

### 2.2 小矩阵紧凑三角直算：`csyrk_ex_direct_kernel`
针对 `(n <= 64 && k <= 128)` 或 `(n <= 32 && k <= 256)`：
- **消除空 warp**：将 $n \times n$ 按 `rowLanes`（`trans=N && n>=32` 取 4，其余取 1）划分为 $G = \lceil n / \text{rowLanes} \rceil$ 块，仅对 $G(G+1)/2 \times \text{rowLanes}$ 个有效三角 warp 排程，避免常规矩形遍历浪费一半算力；
- **Warp 级 K 维并行**：每个 warp 的 32 个 lane 按 `kLanes = 32 / rowLanes` 切分 $K$ 维，循环结束后通过 `asc_shfl_down` 完成片内规约；
- **64-bit 向量访存**：`ACL_COMPLEX64` 路径采用 `float __attribute__((ext_vector_type(2)))` 单指令加载/写回复数对，使 `n=32, k=32` 降至 **4.12 µs**、`n=64, k=64` 降至 **6.27 µs**。

### 2.3 中小矩阵片上 3M 融合：`csyrk_ex_onchip_kernel`（`MIX_AIC_1_2`）
针对 `128 <= n <= 256`、`k <= 128` 且 `alpha=(1,0), beta=(0,0)` 的紧凑 `ACL_COMPLEX64` 场景：
- 传统 3-kernel 路径（deinterleave + 4M Cube + combine）在 `n=128, k=128` 时需 13.8 µs，受限于 GM 中间缓冲写回与 4 象限计算；
- 改用对称 3M 分解 $P_0 = R R^T,\; P_1 = I I^T,\; P_2 = (R+I)(R+I)^T$，在 `KERNEL_TYPE_MIX_AIC_1_2` 内核中由 AIC 计算 $64 \times 64$ 三角 tile 并直通 AIV UB，AIV 通过 MicroAPI 向量指令在片上完成 $\text{Re}=P_0-P_1,\;\text{Im}=P_2-P_0-P_1$ 合成（保留对角虚部）并直接写回 `C`；`k > 16` 时先由 56 个 AIV 核并行执行 `csyrk_ex_pack_onchip_kernel`（2.57 µs），总耗时压至 **10.18 µs**（`0.4395×` GPU 标杆）。

### 2.4 `ACL_INT8` 单通精确 HF32 4M Cube 路径
`int8_t` 取值范围 $[-128, 127]$ 仅占 8 bit 有效精度，可被昇腾 950PR 的 HF32（10-bit 尾数，精确表示范围 $\pm 2048$）**零舍入误差**完整表达，HF32 残差恒为 0。因此：
1. `csyrk_ex_deinterleave_int8_kernel`（SIMT）直接按列读取交错 2 字节 `(int8 real, int8 imag)` 转为 FP32 `Ar/Ai` 并零填充 32B 对齐尾部；
2. Cube 阶段启用单通 HF32（`hf32=1, arLow=aiLow=nullptr`），相比 `complex64` 的 HF32x3 补偿路径减少 **2/3 的 mmad 与全部残差读写**；
3. 实测 `512×512`（`TC_PF_1006`）和 `1024×1024`（`TC_PF_1007`）分别达到 GPU 标杆的 **1.54×** 级别，精度与 FP64 参考误差为 0。

### 2.5 大矩阵 `ACL_COMPLEX64` 融合解交织 + HF32x3 + MicroAPI SIMD Combine
- **融合解交织与残差计算**（`csyrk_ex_deinterleave_hf32_kernel`）：一次读取 `A` 同时写出 `Ar, Ai, ArLow, AiLow`（并零填充非对齐尾部，规避大 `nRows=4095` 时的 UB 双缓冲重叠问题），省去独立 `hf32resid` kernel 的整矩阵二次读写（典型节省 15~42 µs）；
- **MicroAPI SIMD 快速合成**（`csyrk_ex_combine_simd_kernel`）：`alpha=(1,0), beta=(0,0)` 且 `k <= 2048` 时，按列以 `CHUNK=4096` 在 UB 内用 `MicroAPI` 一次完成 `Q0-Q1`、`Q2+Q3` 与 `Interleave` 写回，将 `TC_PF_1148`（`n=3666, k=148`）combine 耗时从 246 µs 降至 137.8 µs；
- **大 $K$ 对角线精度保护**：当 `k > 2048`（如 `k=4095/4096`）时自动开启 `useDirectDiag=1`，按项计算 $a_r^2 - a_i^2$ 消除 $Q_0 - Q_1$ 的大数相减误差，保证全部 1000 条精度用例 `outside_cap == 0`。

---

## 3. 代码目录与文件清单

| 文件路径 | 职责 |
| --- | --- |
| `include/cann_ops_blas.h` | 新增 `aclblasCsyrkEx` 公共接口声明 |
| `blas/CMakeLists.txt` | 配置 `--ops=csyrk_ex` 单算子编译依赖 |
| `blas/syrk/arch35/csyrk_ex_kernel.h` | `aclblasComplex8i` 定义与 AIV kernel 声明 |
| `blas/syrk/arch35/csyrk_ex_kernel.cpp` | INT8/FP32/HF32 融合解交织、紧凑三角直算、Beta-Scale、MicroAPI SIMD Combine、Onchip Pack |
| `blas/syrk/arch35/csyrk_ex_onchip.h` | 对称 3M `MIX_AIC_1_2` 片上融合内核（复用 `cgemm_fused`） |
| `blas/syrk/arch35/csyrk_ex_host.cpp` | 参数校验、Host/Device 标量解析与五路径 Tiling/Dispatch |
| `blas/syrk/README.md` | 补充 `aclblasCsyrkEx` 接口说明与 950PR 支持列表 |
| `test/syrk/csyrk_ex/CMakeLists.txt` | 注册 `csyrk_ex_test` GTest 目标 |
| `test/syrk/csyrk_ex/arch35/csyrk_ex_test.cpp` | 1000 精度 + 200 性能 + 空句柄/Device 标量/`n=0` 单测 |
| `test/syrk/csyrk_ex/arch35/csyrk_ex_test.csv` | 1200 条官方测试驱动用例 |

---

## 4. 自验证结果（Atlas 950PR / CANN 9.2.1）

| 验证项 | 方法与口径 | 实测结果 | 结论 |
| --- | --- | --- | --- |
| 精度验证 | `csyrk_ex_test --gtest_filter="-*TC_PF*"`，对比 `cblas_zsyrk`/`cblas_csyrk`（实/虚部分别校验 `matched_ratio >= 0.99` 且 `outside_cap == 0`，未引用三角与 padding 逐字节比对） | **1002 / 1002 PASS**（1000 CSV + 2 单测，0 FAIL） | **PASS** |
| 性能验证 | 官方 `msprof` 采集全部 200 条 `TC_PF` 用例 kernel-only `Task Duration(us)`（warmup 5 + 采样 10 取均值），与 `gpu_baseline.csv` 对比 | **200 / 200 单用例达标（≥ 0.4×）**，平均加速比 **0.6605**（≥ 0.5），最高 **1.545×**（`TC_PF_1007` INT8） | **PASS** |
| 内存检测 | `mssanitizer --tool memcheck` 覆盖全部 5 条执行路径（Direct / Onchip / INT8-HF32 / HF32x3 / Beta-Scale） | **10 / 10 PASS**，全部 kernel 报告 `No error detected` | **PASS** |
