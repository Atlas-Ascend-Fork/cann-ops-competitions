/*!
 * \file top_k.cpp
 * \brief TopK 算子 kernel 入口
 */

#include "top_k.h"

enum class TopKTilingKey : uint32_t
{
    TILING_KEY_TOPK_MODE_0 = 0,
    TILING_KEY_TOPK_MODE_1 = 1,
    TILING_KEY_TOPK_MODE_2 = 2,
    TILING_KEY_TOPK_MODE_3 = 3,
    TILING_KEY_TOPK_MODE_4 = 4,
    TILING_KEY_TOPK_MODE_5 = 5,
    TILING_KEY_TOPK_MODE_6 = 6,
    TILING_KEY_TOPK_MODE_7 = 7,
    TILING_KEY_TOPK_MODE_8 = 8,
    TILING_KEY_TOPK_MODE_9 = 9,
    TILING_KEY_TOPK_MODE_10 = 10,
    TILING_KEY_TOPK_MODE_11 = 11,
};

template <uint32_t schMode>
__global__ __aicore__ void top_k(GM_ADDR x, GM_ADDR k, GM_ADDR values, GM_ADDR indices, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(TopKOpParaData);
    if constexpr (schMode == static_cast<uint32_t>(TopKTilingKey::TILING_KEY_TOPK_MODE_7)) {
        GET_TILING_DATA_WITH_STRUCT(TopKCompactAxisTilingData, compactTiling, tiling);
        NsTopK::TopKFloat128Capacity op;
        op.Init(x, values, indices, tiling, compactTiling.geometry);
        op.ProcessUpperLowKTier();
        return;
    }
    if constexpr (schMode == static_cast<uint32_t>(TopKTilingKey::TILING_KEY_TOPK_MODE_9)) {
        GET_TILING_DATA_WITH_STRUCT(TopKCompactAxisTilingData, compactTiling, tiling);
        NsTopK::TopKHalfSmallRowsCapacity op;
        op.Init(x, values, indices, compactTiling.geometry);
        op.ProcessUpperAxisTier();
        return;
    }
    if constexpr (schMode == static_cast<uint32_t>(TopKTilingKey::TILING_KEY_TOPK_MODE_4)) {
        GET_TILING_DATA_WITH_STRUCT(TopKCompactTilingData, compactTiling, tiling);
        NsTopK::TopKFloatSmallRowsCapacity op;
        op.Init(x, values, indices, compactTiling.geometry);
        op.Process();
        return;
    }
    if constexpr (schMode == static_cast<uint32_t>(TopKTilingKey::TILING_KEY_TOPK_MODE_8)) {
        GET_TILING_DATA_WITH_STRUCT(TopKCompactTilingData, compactTiling, tiling);
        NsTopK::TopKHalfSmallRowsCapacity op;
        op.Init(x, values, indices, compactTiling.geometry);
        op.Process();
        return;
    }
    if constexpr (schMode == static_cast<uint32_t>(TopKTilingKey::TILING_KEY_TOPK_MODE_10)) {
        GET_TILING_DATA_WITH_STRUCT(TopKCompactAxisTilingData, compactTiling, tiling);
        NsTopK::TopKFloat128Capacity op;
        op.Init(x, values, indices, tiling, compactTiling.geometry);
        op.Process();
        return;
    }
    if constexpr (schMode == static_cast<uint32_t>(TopKTilingKey::TILING_KEY_TOPK_MODE_11)) {
        GET_TILING_DATA_WITH_STRUCT(TopKCompactAxisTilingData, compactTiling, tiling);
        NsTopK::TopKFloatCapacity1184 op;
        op.Init(x, values, indices, compactTiling.geometry);
        op.Process();
        return;
    }
    if constexpr (schMode == static_cast<uint32_t>(TopKTilingKey::TILING_KEY_TOPK_MODE_3)) {
        GET_TILING_DATA_WITH_STRUCT(TopKCompactTilingData, compactTiling, tiling);
        NsTopK::TopK<int64_t, true> op;
        op.InitInt64TopOneCapacity(
            x, values, indices, compactTiling.geometry);
        op.ProcessInt64TopOneCapacity();
        return;
    }
    if constexpr (schMode == static_cast<uint32_t>(TopKTilingKey::TILING_KEY_TOPK_MODE_6)) {
        GET_TILING_DATA_WITH_STRUCT(TopKCompactTilingData, compactTiling, tiling);
        NsTopK::TopK<int64_t, false, true> op;
        op.InitInt64DenseCapacity(
            x, values, indices, compactTiling.geometry);
        op.ProcessInt64DenseCapacity();
        return;
    }
    GET_TILING_DATA_WITH_STRUCT(TopKTilingData, tilingData, tiling);
    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    if constexpr (schMode == static_cast<uint32_t>(TopKTilingKey::TILING_KEY_TOPK_MODE_0)) {
        NsTopK::TopK<uint16_t> op;
        op.Init(x, k, values, indices, userWorkspace, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(TopKTilingKey::TILING_KEY_TOPK_MODE_1)) {
        NsTopK::TopK<float> op;
        op.Init(x, k, values, indices, userWorkspace, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(TopKTilingKey::TILING_KEY_TOPK_MODE_2)) {
        NsTopK::TopK<int64_t> op;
        op.Init(x, k, values, indices, userWorkspace, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(TopKTilingKey::TILING_KEY_TOPK_MODE_5)) {
        // A single capacity-specialized binary covers every contiguous,
        // sorted FP16 row that fits the 4096-element UB bucket.
        NsTopK::TopK<uint16_t, false, false, 4096U, 4096U> op;
        op.Init(x, k, values, indices, userWorkspace, &tilingData);
        op.Process();
    }
}
