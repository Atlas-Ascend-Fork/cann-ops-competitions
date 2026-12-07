/*!
 * \file group_norm.cpp
 * \brief GroupNorm kernel entry.
 */

#include "group_norm.h"

template <uint32_t schMode>
__global__ __aicore__ void group_norm(
    GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_2 || \
    TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_7 || \
    TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_8
    REGISTER_TILING_DEFAULT(GroupNormTinyTilingData);
    GET_TILING_DATA_WITH_STRUCT(GroupNormTinyTilingData, tilingData, tiling);
#elif TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_9
    REGISTER_TILING_DEFAULT(GroupNormStaticShiftedTilingData);
    GET_TILING_DATA_WITH_STRUCT(GroupNormStaticShiftedTilingData, tilingData, tiling);
#elif TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_10
    REGISTER_TILING_DEFAULT(GroupNormStaticRawTilingData);
    GET_TILING_DATA_WITH_STRUCT(GroupNormStaticRawTilingData, tilingData, tiling);
#elif TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_11
    REGISTER_TILING_DEFAULT(GroupNormStaticPairTilingData);
    GET_TILING_DATA_WITH_STRUCT(GroupNormStaticPairTilingData, tilingData, tiling);
#else
    REGISTER_TILING_DEFAULT(GroupNormTilingData);
    GET_TILING_DATA_WITH_STRUCT(GroupNormTilingData, tilingData, tiling);
#endif
#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_2
    if constexpr (schMode == GROUPNORM_TPL_SCH_MODE_2) {
        AscendC::InitSocState();
        NsGroupNorm::TinyStaticGroupNorm<DTYPE_X> op;
        op.Init(x, gamma, beta, y, &tilingData);
        op.Process();
    }
#elif TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_7 || \
    TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_8
    if constexpr (schMode == GROUPNORM_TPL_SCH_MODE_7 ||
                  schMode == GROUPNORM_TPL_SCH_MODE_8) {
        AscendC::InitSocState();
        NsGroupNorm::StaticResidentGroupNorm<DTYPE_X,
            schMode == GROUPNORM_TPL_SCH_MODE_8> op;
        op.Init(x, gamma, beta, y, &tilingData);
        op.Process();
    }
#else
#if GROUPNORM_TPL_IS_STATIC_STORAGE_MODE
    AscendC::InitSocState();
#endif
    NsGroupNorm::GroupNorm<DTYPE_X> op;
    op.Init(x, gamma, beta, y, &tilingData);
#if GROUPNORM_TPL_IS_BOUND_MODE
    if constexpr (schMode == GROUPNORM_TPL_SCH_MODE_1 ||
                  schMode == GROUPNORM_TPL_SCH_MODE_4 ||
                  schMode == GROUPNORM_TPL_SCH_MODE_5 ||
                  schMode == GROUPNORM_TPL_SCH_MODE_6 ||
                  schMode == GROUPNORM_TPL_SCH_MODE_12) {
        op.ProcessLowAFirstTile();
#if TILING_KEY_VAR == GROUPNORM_TPL_SCH_MODE_12
        op.FinishStatic();
#endif
        return;
    }
#endif
#if GROUPNORM_TPL_IS_TWOBYTE_STREAM_MODE
    if constexpr (schMode == GROUPNORM_TPL_SCH_MODE_3 ||
                  schMode == GROUPNORM_TPL_SCH_MODE_9 ||
                  schMode == GROUPNORM_TPL_SCH_MODE_10) {
        op.ProcessTwoByteShiftedMoments();
#if GROUPNORM_TPL_IS_STATIC_STREAM_MODE
        op.FinishStatic();
#endif
        return;
    }
#endif
    op.Process();
#if GROUPNORM_TPL_IS_STATIC_STORAGE_MODE
    op.FinishStatic();
#endif
#endif
}
