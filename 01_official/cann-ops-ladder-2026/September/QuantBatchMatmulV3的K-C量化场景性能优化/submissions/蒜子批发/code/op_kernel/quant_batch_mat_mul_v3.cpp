/*!
 * \file quant_batch_mat_mul_v3.cpp
 * \brief QuantBatchMatMulV3 算子 kernel 入口
 */

#include "quant_batch_mat_mul_v3.h"

// Host logging headers are intentionally kept out of this AI Core compilation unit.

template <const auto& MM_CFG>
__aicore__ inline void RunQuantBatchMatMulV3(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR pertokenScale,
                                              GM_ADDR out, GM_ADDR workspace,
                                              QuantBatchMatMulV3TilingData& tilingData)
{
    AscendC::TPipe pipe;
    NsQuantBatchMatMulV3::QuantBatchMatMulV3<MM_CFG> op;
    REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), op.mm, &tilingData.matmulTiling);
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tilingData, &pipe);
    op.Process();
    pipe.Destroy();
}

__aicore__ inline void RunQuantBatchMatMulV3DirectStreamK(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR pertokenScale, GM_ADDR out,
    GM_ADDR workspace, QuantBatchMatMulV3TilingData& tilingData)
{
    AscendC::TPipe pipe;
    NsQuantBatchMatMulV3::QuantBatchMatMulV3<CFG_NORM> op;
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tilingData, &pipe);
    op.ProcessDirectStreamK();
    pipe.Destroy();
}

template <bool TALL_OUTPUT, bool TWO_AIV = false, bool MEDIUM_TALL = false,
          bool MEDIUM_WIDE = false, bool LARGE_TALL = false>
__aicore__ inline void RunQuantBatchMatMulV3AsymmetricStreamK(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR pertokenScale, GM_ADDR out,
    GM_ADDR workspace, QuantBatchMatMulV3TilingData& tilingData)
{
    AscendC::TPipe pipe;
    NsQuantBatchMatMulV3::QuantBatchMatMulV3AsymmetricStreamK<
        TALL_OUTPUT, TWO_AIV, MEDIUM_TALL, MEDIUM_WIDE, LARGE_TALL> op;
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    op.Init(x1, x2, scale, pertokenScale, out, userWorkspace,
            &tilingData, &pipe);
    op.Process();
    pipe.Destroy();
}

template <const auto& MM_CFG>
__aicore__ inline void RunQuantBatchMatMulV3NarrowTranspose(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR pertokenScale, GM_ADDR out, GM_ADDR workspace,
    QuantBatchMatMulV3TilingData& tilingData)
{
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    AscendC::TPipe pipe;
    NsQuantBatchMatMulV3::QuantBatchMatMulV3NarrowTranspose<MM_CFG> op;
    op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tilingData, &pipe);
    op.Process();
    pipe.Destroy();
}

template <const auto& MM_CFG>
__aicore__ inline void RunQuantBatchMatMulV3ScalarColumnTranspose(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR pertokenScale, GM_ADDR out, GM_ADDR workspace,
    QuantBatchMatMulV3TilingData& tilingData)
{
    AscendC::TPipe pipe;
    NsQuantBatchMatMulV3::QuantBatchMatMulV3ScalarColumnTranspose<MM_CFG> op;
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tilingData, &pipe);
    op.Process();
    pipe.Destroy();
}

template <uint32_t schMode>
__global__ __aicore__ void quant_batch_mat_mul_v3(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR pertokenScale,
                                                  GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
    REGISTER_TILING_DEFAULT(QuantBatchMatMulV3TilingData);
    GET_TILING_DATA_WITH_STRUCT(QuantBatchMatMulV3TilingData, tilingData, tiling);
    if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_2) {
        RunQuantBatchMatMulV3ScalarColumnTranspose<CFG_NORM>(
            x1, x2, scale, pertokenScale, out, workspace, tilingData);
    } else if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_3) {
        RunQuantBatchMatMulV3DirectStreamK(
            x1, x2, scale, pertokenScale, out, workspace, tilingData);
    } else if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_4) {
        RunQuantBatchMatMulV3ScalarColumnTranspose<CFG_MDL>(
            x1, x2, scale, pertokenScale, out, workspace, tilingData);
    } else if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_5) {
        RunQuantBatchMatMulV3NarrowTranspose<CFG_MDL>(
            x1, x2, scale, pertokenScale, out, workspace, tilingData);
    } else if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_6) {
        RunQuantBatchMatMulV3AsymmetricStreamK<false>(
            x1, x2, scale, pertokenScale, out, workspace, tilingData);
    } else if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_7) {
        RunQuantBatchMatMulV3AsymmetricStreamK<true>(
            x1, x2, scale, pertokenScale, out, workspace, tilingData);
    } else if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_8) {
        KERNEL_TASK_TYPE(QUANTBATCHMATMULV3_TPL_SCH_MODE_8,
                         KERNEL_TYPE_MIX_AIC_1_2);
        RunQuantBatchMatMulV3AsymmetricStreamK<true, true>(
            x1, x2, scale, pertokenScale, out, workspace, tilingData);
    } else if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_9) {
        KERNEL_TASK_TYPE(QUANTBATCHMATMULV3_TPL_SCH_MODE_9,
                         KERNEL_TYPE_MIX_AIC_1_2);
        RunQuantBatchMatMulV3AsymmetricStreamK<false, true>(
            x1, x2, scale, pertokenScale, out, workspace, tilingData);
    } else if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_10) {
        RunQuantBatchMatMulV3AsymmetricStreamK<true, false, true>(
            x1, x2, scale, pertokenScale, out, workspace, tilingData);
    } else if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_11) {
        RunQuantBatchMatMulV3AsymmetricStreamK<false, false, false, true>(
            x1, x2, scale, pertokenScale, out, workspace, tilingData);
    } else if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_13) {
        RunQuantBatchMatMulV3AsymmetricStreamK<true, false, false, false, true>(
            x1, x2, scale, pertokenScale, out, workspace, tilingData);
    } else if constexpr (schMode == QUANTBATCHMATMULV3_TPL_SCH_MODE_1) {
        RunQuantBatchMatMulV3<CFG_MDL>(x1, x2, scale, pertokenScale, out, workspace, tilingData);
    } else {
        RunQuantBatchMatMulV3<CFG_NORM>(x1, x2, scale, pertokenScale, out, workspace, tilingData);
    }
}
