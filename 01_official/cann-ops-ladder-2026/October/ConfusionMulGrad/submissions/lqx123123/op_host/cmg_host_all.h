#ifndef CMG_HOST_ALL_H
#define CMG_HOST_ALL_H

#include "cmg_host_common.h"

namespace optiling {

static inline ge::graphStatus ComputeTilingAll(gert::TilingContext* context,
                                               ConfusionMulGradTilingData* tiling,
                                               size_t* currentWorkspace,
                                               const CmgHostShapeCtx& sc)
{
    constexpr uint64_t UB_SMALL_IN_BYTES = 32ULL * 1024ULL;
    const uint64_t smallAllThresh = UB_SMALL_IN_BYTES / static_cast<uint64_t>(sc.elemSize);
    const uint32_t smallTile = static_cast<uint32_t>(smallAllThresh);
    const uint32_t smallBlkDim = (sc.activeCoreLim >= 8U) ? 8U : 1U;
    if (sc.totalElems <= smallAllThresh) {
        const uint32_t out0Workers = (sc.isFp16 && sc.totalElems > 2048ULL) ? smallBlkDim : 1U;
        tiling->param0 = static_cast<uint32_t>(sc.totalElems);
        tiling->param1 = smallTile;
        tiling->meta = PackCmgMeta(out0Workers, sc.baseFlags, 0U);
        context->SetBlockDim(smallBlkDim);
        context->SetTilingKey(GET_TPL_TILING_KEY(CMG_TPL_ALL_SMALL));
        return ge::GRAPH_SUCCESS;
    }

    const bool usePageSplit = (sc.totalElems >= 65536ULL);
    const uint32_t splitUnitElems = usePageSplit ? (sc.alignElems * 128U) : sc.alignElems;
    const uint64_t totalChunks = CeilDivU64(sc.totalElems, static_cast<uint64_t>(splitUnitElems));
    const uint32_t minElemsPerCore = sc.isFp16 ? 4096U : 2048U;
    const uint32_t coreCap = (sc.workingSetBytes < 8ULL * 1024ULL * 1024ULL)
        ? std::min<uint32_t>(sc.activeCoreLim, 16U)
        : ((!sc.isFp16 && sc.workingSetBytes >= 384ULL * 1024ULL * 1024ULL)
               ? std::min<uint32_t>(sc.activeCoreLim, 32U)
               : sc.activeCoreLim);
    uint32_t usedCores = static_cast<uint32_t>(std::min<uint64_t>(
        static_cast<uint64_t>(coreCap),
        std::max<uint64_t>(1ULL, sc.totalElems / static_cast<uint64_t>(minElemsPerCore))));
    if (usedCores > totalChunks) {
        usedCores = static_cast<uint32_t>(totalChunks);
    }
    if (!sc.isFp16 && usePageSplit) {
        const uint64_t streamTiles = CeilDivU64(sc.totalElems, 8192ULL);
        if (usedCores > streamTiles) {
            usedCores = static_cast<uint32_t>(streamTiles);
        }
    }
    if (usedCores == 0U) {
        usedCores = 1U;
    }

    const uint64_t maxElemsPerCore =
        CeilDivU64(totalChunks, static_cast<uint64_t>(usedCores)) * static_cast<uint64_t>(splitUnitElems);
    const uint32_t bigStreamTile = sc.isFp16
        ? ((maxElemsPerCore <= 32768ULL) ? 8192U : 11520U)
        : 8192U;

    const uint32_t flags = sc.baseFlags | (usePageSplit ? 64U : 0U);
    currentWorkspace[0] = static_cast<size_t>(usedCores) * 32U;
    tiling->param0 = static_cast<uint32_t>(totalChunks / static_cast<uint64_t>(usedCores));
    tiling->param1 = static_cast<uint32_t>(totalChunks % static_cast<uint64_t>(usedCores));
    tiling->param2 = usedCores;
    tiling->meta = PackCmgMeta(usedCores, flags, bigStreamTile);
    context->SetBlockDim(usedCores);
    context->SetTilingKey(GET_TPL_TILING_KEY(CMG_TPL_ALL_MULTI));
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

#endif
