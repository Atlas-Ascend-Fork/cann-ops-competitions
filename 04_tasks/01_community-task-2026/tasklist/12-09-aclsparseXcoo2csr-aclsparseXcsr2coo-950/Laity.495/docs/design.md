需求背景（required）
需求来源
正式任务：aclsparseXcoo2csr / aclsparseXcsr2coo 算子 Torch 适配（950）。依据社区任务书《aclsparseXcoo2csr 与 aclsparseXcsr2coo 算子开发（950）》与随附 ATK 用例、GPU 性能标杆（cuSPARSE / CUDA ATen）。设计章节遵循社区 design_template.md。

背景介绍
COO 用行列坐标表示非零元，CSR 用行指针划分各行非零元。图神经网络常以 COO 边列表构建邻接，再生成为 CSR 行指针做按行聚合/SpMM；CSR→COO 用于坐标访问、转置与框架布局转换。

现状（ops-sparse）：master 已包含 950 int32 原生转换（aclsparseXcoo2csr / aclsparseXcsr2coo）与 SpMM，尚缺两项 ATen 转换的 NPU（PrivateUse1）注册。PyTorch 图邻接索引默认为 int64，因此必须在设备上完成范围校验、窄化、转换与结果扩宽，避免主机往返。

对标：cuSPARSE cusparseXcoo2csr / cusparseXcsr2coo；Torch 侧 aten::_convert_indices_from_coo_to_csr / _convert_indices_from_csr_to_coo。

需求分析（required）
需求描述
保持原生 base 0/1 公共 ABI 不变；Torch 路径固定零基。两个方向均覆盖「默认 / out」两个重载，接收 int32/int64 索引，输出位宽由 out_int32 决定（True→int32，省略/False→int64）。支持非连续输入/输出、零维单项 COO、批输入、CSR→COO 双轴与 transpose。固定拓扑训练复用 SpMM 反向的转置结构，values 更新时使用新值。

需求拆解
接通已有 int32 单轴内核到框架当前 stream，保持 base 0/1 公共行为。
Torch 设备路径：int32/int64 输入、两个重载、两种输出位宽；窄化前在设备侧校验范围，越界拒绝、不静默截断；在设备侧完成窄化/扩宽。
转换性能路径：减少临时分配与多次启动，融合双轴写入，给出同口径实测。
CSR→COO 双轴输出：同时生成展开轴与原索引轴，正确处理 transpose、非连续输入与合法 out。
反向结构复用：固定拓扑的 Aᵀ@G 复用转置准备结果；结构变化重建、values 更新用新值、多 stream 并发安全。
详细设计（required）
算子分析
数学公式
COO→CSR（输入行号 self[nnz]，逻辑行数 m）：

count[r] = #{p : self[p] == r}
crow[0] = 0 ; crow[r+1] = crow[r] + count[r] ; crow[m] = nnz
CSR→COO（crow[m+1]、col[nnz]）：当 crow[i] <= p < crow[i+1] 时令 r[p]=i；默认输出 stack([r, col])（形状 [2,nnz]），transpose=True 输出 stack([col, r])。保持存储顺序与重数，不修改 values。

支持数据类型
索引 int32 / int64；输出由 out_int32 决定。窄化前在设备侧检查 int32 可表示范围，溢出禁止截断（拒绝）。SpMM 浮点验收 FP32 / BF16，独立量化输入升 float64 构造 CPU Golden。

支持形状
COO 输入为标量或一维 [nnz]，输出 [size+1]。CSR→COO 主路径为两个一维输入；批路径按 PyTorch 2.10 元数据输出 [batch_rank+2, col_indices.numel()]（batch_rank = col.dim()-1），最后两轴为稀疏坐标轴，transpose 交换之。空输入仍校验完整输出元数据。

算子实现
实现方案
分层：ATen 层负责张量编排与契约；设备桥接层负责「在当前 stream 把 int32 内核结果写进指定缓冲」；内核层复用 ops-sparse 既有 int32 实现。

3.2.1 host 侧设计：
校验：dtype（int32/int64）、device、size>=0、nnz/m 及字节运算不溢出（≤INT32_MAX）；out 的 resize/dtype/device/stride/别名契约。
default→out 结构化：功能入口分配正确 dtype/shape 的 out 后调用 out 实现，保证两入口一致、out 返回原对象。
int64→int32：在设备侧断言可表示范围后再窄化；请求 int64 输出时按 schema 在设备侧写回/扩宽。
提交：绑定调用方当前 stream（getCurrentNPUStream）；handle 每线程复用，避免反复创建。
1. 分核策略：
复用已有 int32 内核的 AIV 分核（动态查询核数，不硬编码）。融合双轴/校验路径按输出写入与校验工作量选择实际核数。

2. 数据分块和内存优化策略：
int32+连续 out 走快路径内核直写 out，省中间 buffer 与一次 copy kernel；CSR→COO 免 stack 中间张量，展开行号与原列坐标直接写 out 两行；int64/非连续 out 仅做一次设备侧 copy_（扩宽/跨 stride）。双轴写入按 stride 直接落盘。

3. tilingkey 规划策略：
按「方向 × 输入位宽 × 输出位宽 × transpose」分发。对 m/nnz 超过 INT32_MAX、或列坐标超 int32 但请求 int64 输出的合法调用，保持其值（不无条件截断），必要时单列回归。

3.2.2 kernel 侧设计：
保留原生 base 0/1 行为；Torch 路径零基、融合双轴写回。
COO→CSR 在已排序行号上计数+前缀和；CSR→COO 按区间展开行号并与原列坐标组轴。
范围、单调性、首尾一致性、窄化检查尽量在设备执行；状态同步回读只用于拒绝判定，不承担结构计算。
结构数据不做 D2H/H2D；正式要求转换期间 ≥1 设备 kernel 且 0 host 拷贝。
SpMM 设备预处理（反向 Aᵀ@G 结构复用）
固定拓扑下缓存 Aᵀ 的 CSR 结构（crow_t, col_t）与值排列 perm（Aᵀ.values = A.values[perm]）：转置+排序只在首次/结构变化时做一次，稳态仅 values[perm] gather。复用前按「稀疏 owner 对象身份 + 结构 _version」判定，结构变化重建、仅 values 更新复用结构；缓存张量只读、可跨 stream，以 stats/cached_bytes 记录首次准备、稳态与常驻字节。

支持硬件
支持的芯片版本	涉及勾选
Ascend 950PR	√（功能/精度/性能/内存正式验收）
Ascend 950DT	√（兼容运行）
参考环境（任务书 pinned）：CANN 9.2.0-beta.2、PyTorch 2.10.0、torch_npu 2.10.0.post6、Python 3.10；L2 容量以 ACL_DEV_ATTR_L2_CACHE_SIZE 实测（参考 112 MiB=117,440,512 字节）。

算子约束限制
原生 ABI 不变；CSR→COO C 接口 nnz/m 为 int64 尺寸标量、索引数组为 int32；buffer 容量由调用方保证。
int32 内核存在合法范围；超出范围且请求 int64 输出的合法 Torch 调用按冻结版本兼容行为处理并单列回归。请求 int32 输出但不可表示时明确报错。
COO→CSR 的 nnz 与 size、CSR 的 m/nnz 需在 int32 与字节运算范围内。
开发/仿真环境版本可能与 pinned 验收版本不同（如 CANN 9.0.0 仿真），正式结论以 pinned 真机测量为准。
可维可测分析
精度标准/性能标准
验收标准	描述	标准来源
精度（整数）	索引/坐标/位宽/shape/device/顺序/重数/out 身份逐项精确（torch.equal）	任务书 3.2
精度（SpMM 浮点）	FP32 atol=rtol=2^-13、BF16 2^-7，逐元素 abs(a-g)<=atol+rtol*abs(g)，匹配率≥0.99，另有最大有限误差上限	任务书 3.2 / 混合容差标准
用例规模	两方向×(原生/Torch) 各固定 200 + 随机 800，官方 ATK 生成与运行	任务书 3.2
性能	203 例/方向，逐例 GPU Kernel 中位 / NPU Kernel 中位 ≥0.3（预热≥10、采样≥30）	任务书 3.3
内存	额外峰值 ≤ max(16MiB, 1.5×对照)；I/O>500MiB 时 NPU 峰值≤GPU×1.5；workspace≤min(112MiB,L2)	任务书 3.4
兼容性分析
不改变原生接口；新增 NPU(PrivateUse1) 注册。批语义、输出身份、非连续 out、非法参数与超范围请求单列回归。记录固定 PyTorch/CANN/torch_npu 版本与提交号；wheel 与原生库绑定同一源码版本；缺少平台/版本结果明确标注未执行。

