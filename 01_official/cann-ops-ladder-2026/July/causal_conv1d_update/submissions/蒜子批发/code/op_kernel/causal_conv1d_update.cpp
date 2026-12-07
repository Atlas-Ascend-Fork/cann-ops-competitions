/*!
 * \file causal_conv1d_update.cpp
 * \brief CausalConv1dUpdate 算子 kernel 入口
 */

#include "causal_conv1d_update.h"

enum class CausalConv1dUpdateTilingKey : uint32_t
{
    GENERIC_BF16 = 0,
    GENERIC_FLOAT = 1,
    LARGE_REPEAT_TILE_BF16 = 2,
    SINGLE_REPEAT_FEATURE_BF16 = 3,
    PACKED_ALIGNED_VARLEN_BF16 = 4,
    PAIRED_FEATURE_NOACT_BF16 = 5,
    QUAD_PLANE_SILU_BF16 = 6,
    PACKED_TWO_ROWS_VARLEN_BF16 = 7,
};

__aicore__ inline void DispatchSingleRepeatFeature(
    GM_ADDR x, GM_ADDR convState, GM_ADDR weight, GM_ADDR bias,
    GM_ADDR queryStartLoc, GM_ADDR numAcceptedTokens,
    GM_ADDR convStateIndices, GM_ADDR output,
    const CausalConv1dUpdateTilingData* tilingData)
{
    if (tilingData->width == 2) {
        NsCausalConv1dUpdate::
            CausalConv1dUpdateSingleRepeatFeature<2> op;
        op.Init(x, convState, weight, bias, queryStartLoc,
            numAcceptedTokens, convStateIndices, output,
            tilingData);
        op.Process();
    } else if (tilingData->width == 3) {
        NsCausalConv1dUpdate::
            CausalConv1dUpdateSingleRepeatFeature<3> op;
        op.Init(x, convState, weight, bias, queryStartLoc,
            numAcceptedTokens, convStateIndices, output,
            tilingData);
        op.Process();
    } else {
        NsCausalConv1dUpdate::
            CausalConv1dUpdateSingleRepeatFeature<4> op;
        op.Init(x, convState, weight, bias, queryStartLoc,
            numAcceptedTokens, convStateIndices, output,
            tilingData);
        op.Process();
    }
}

template <int64_t DIM>
__aicore__ inline void DispatchPackedAlignedVarLen(
    GM_ADDR x, GM_ADDR convState, GM_ADDR weight, GM_ADDR bias,
    GM_ADDR queryStartLoc, GM_ADDR numAcceptedTokens,
    GM_ADDR convStateIndices, GM_ADDR output,
    const CausalConv1dUpdateTilingData* tilingData)
{
    if (tilingData->width == 2) {
        if (tilingData->useActivation != 0) {
            NsCausalConv1dUpdate::
                CausalConv1dUpdatePackedAlignedVarLen<
                    DIM, 2, true> op;
            op.Init(x, convState, weight, bias, queryStartLoc,
                numAcceptedTokens, convStateIndices, output,
                tilingData);
            op.Process();
        } else {
            NsCausalConv1dUpdate::
                CausalConv1dUpdatePackedAlignedVarLen<
                    DIM, 2, false> op;
            op.Init(x, convState, weight, bias, queryStartLoc,
                numAcceptedTokens, convStateIndices, output,
                tilingData);
            op.Process();
        }
    } else if (tilingData->width == 3) {
        if (tilingData->useActivation != 0) {
            NsCausalConv1dUpdate::
                CausalConv1dUpdatePackedAlignedVarLen<
                    DIM, 3, true> op;
            op.Init(x, convState, weight, bias, queryStartLoc,
                numAcceptedTokens, convStateIndices, output,
                tilingData);
            op.Process();
        } else {
            NsCausalConv1dUpdate::
                CausalConv1dUpdatePackedAlignedVarLen<
                    DIM, 3, false> op;
            op.Init(x, convState, weight, bias, queryStartLoc,
                numAcceptedTokens, convStateIndices, output,
                tilingData);
            op.Process();
        }
    } else {
        if (tilingData->useActivation != 0) {
            NsCausalConv1dUpdate::
                CausalConv1dUpdatePackedAlignedVarLen<
                    DIM, 4, true> op;
            op.Init(x, convState, weight, bias, queryStartLoc,
                numAcceptedTokens, convStateIndices, output,
                tilingData);
            op.Process();
        } else {
            NsCausalConv1dUpdate::
                CausalConv1dUpdatePackedAlignedVarLen<
                    DIM, 4, false> op;
            op.Init(x, convState, weight, bias, queryStartLoc,
                numAcceptedTokens, convStateIndices, output,
                tilingData);
            op.Process();
        }
    }
}

template <uint32_t schMode>
__global__ __aicore__ void causal_conv1d_update(GM_ADDR x, GM_ADDR conv_state, GM_ADDR weight, GM_ADDR bias, GM_ADDR query_start_loc, GM_ADDR num_accepted_tokens, GM_ADDR conv_state_indices, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(CausalConv1dUpdateTilingData);
    GET_TILING_DATA_WITH_STRUCT(CausalConv1dUpdateTilingData, tilingData, tiling);
    if constexpr (schMode == static_cast<uint32_t>(CausalConv1dUpdateTilingKey::GENERIC_BF16)) {
        NsCausalConv1dUpdate::CausalConv1dUpdate<bfloat16_t, 0> op;
        op.Init(x, conv_state, weight, bias, query_start_loc, num_accepted_tokens, conv_state_indices, output, &tilingData);
        op.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(CausalConv1dUpdateTilingKey::GENERIC_FLOAT)) {
        NsCausalConv1dUpdate::CausalConv1dUpdate<float, 1> op;
        op.Init(x, conv_state, weight, bias, query_start_loc, num_accepted_tokens, conv_state_indices, output, &tilingData);
        op.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(CausalConv1dUpdateTilingKey::LARGE_REPEAT_TILE_BF16)) {
        NsCausalConv1dUpdate::CausalConv1dUpdate<bfloat16_t, 2> op;
        op.Init(x, conv_state, weight, bias, query_start_loc, num_accepted_tokens, conv_state_indices, output, &tilingData);
        op.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(CausalConv1dUpdateTilingKey::SINGLE_REPEAT_FEATURE_BF16)) {
        DispatchSingleRepeatFeature(
            x, conv_state, weight, bias,
            query_start_loc, num_accepted_tokens,
            conv_state_indices, output,
            &tilingData);
    } else if constexpr (schMode == static_cast<uint32_t>(CausalConv1dUpdateTilingKey::PACKED_ALIGNED_VARLEN_BF16)) {
        DispatchPackedAlignedVarLen<
            NsCausalConv1dUpdate::DMA_FEATURE_ALIGNMENT>(
            x, conv_state, weight, bias, query_start_loc,
            num_accepted_tokens, conv_state_indices, output,
            &tilingData);
    } else if constexpr (schMode == static_cast<uint32_t>(CausalConv1dUpdateTilingKey::PAIRED_FEATURE_NOACT_BF16)) {
        NsCausalConv1dUpdate::CausalConv1dUpdatePairedFeatureNoAct op;
        op.Init(x, conv_state, weight, bias, query_start_loc,
            num_accepted_tokens, conv_state_indices, output,
            &tilingData);
        op.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(CausalConv1dUpdateTilingKey::QUAD_PLANE_SILU_BF16)) {
        NsCausalConv1dUpdate::CausalConv1dUpdateQuadPlaneSilu op;
        op.Init(x, conv_state, weight, bias, query_start_loc,
            num_accepted_tokens, conv_state_indices, output,
            &tilingData);
        op.Process();
    } else if constexpr (schMode == static_cast<uint32_t>(CausalConv1dUpdateTilingKey::PACKED_TWO_ROWS_VARLEN_BF16)) {
        DispatchPackedAlignedVarLen<
            2 * NsCausalConv1dUpdate::DMA_FEATURE_ALIGNMENT>(
            x, conv_state, weight, bias, query_start_loc,
            num_accepted_tokens, conv_state_indices, output,
            &tilingData);
    }
}
