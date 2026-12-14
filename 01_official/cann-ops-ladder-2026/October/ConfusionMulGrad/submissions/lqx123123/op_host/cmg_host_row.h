#ifndef CMG_HOST_ROW_H
#define CMG_HOST_ROW_H

#include "cmg_host_common.h"

namespace optiling {

static inline ge::graphStatus EmitRowSmall1C(gert::TilingContext* context,
                                             ConfusionMulGradTilingData* tiling,
                                             const CmgHostShapeCtx& sc)
{
    const bool useBatch64 = sc.isFp16 && (sc.N <= 512U);
    uint32_t smPitch = 0U;
    if (sc.isFp16) {
        smPitch = useBatch64 ? CeilAlignU32(sc.N, 64U) : CeilAlignU32(sc.N, 16U);
    } else if (sc.N <= 64U) {
        smPitch = CeilAlignU32(sc.N, 8U);
    } else if (sc.N <= 128U) {
        smPitch = CeilAlignU32(sc.N, 64U);
    } else {
        smPitch = CeilAlignU32(sc.N, 8U);
    }
    const uint32_t smCap = sc.isFp16 ? 8192U : 4096U;
    uint32_t smRows = smCap / smPitch;
    if (smRows == 0U) smRows = 1U;
    if (smRows > 128U) smRows = 128U;
    if (smRows > sc.M) smRows = sc.M;
    const uint32_t smBlkDim = (sc.activeCoreLim >= 8U) ? 8U : 1U;
    const bool direct1D = (sc.N == smPitch);
    const bool fastRowF32 = (!sc.isFp16) && direct1D && (sc.M <= smRows) && (sc.N <= 64U);
    const bool fastRowF16Mod1 = sc.isFp16 && (sc.M <= smRows) && (!direct1D) && useBatch64 &&
                                ((sc.N & 7U) == 1U) && (sc.N >= 65U) && (sc.N <= 120U) && (sc.M <= 32U) &&
                                (sc.totalElems <= 4032ULL) &&
                                (static_cast<uint64_t>(sc.M) * static_cast<uint64_t>(smPitch) <= 4096ULL);
    const uint32_t flags = sc.baseFlags | (useBatch64 ? 2U : 0U) | ((smBlkDim == 8U) ? 16U : 0U) |
                           (fastRowF32 ? 32U : 0U) | (fastRowF16Mod1 ? 64U : 0U);
    tiling->param0 = smPitch;
    tiling->param1 = smRows;
    tiling->param2 = static_cast<uint32_t>(sc.totalElems);
    tiling->meta = PackCmgMeta(1U, flags, 0U);
    context->SetBlockDim(smBlkDim);
    context->SetTilingKey(GET_TPL_TILING_KEY(CMG_TPL_ROW_SMALL));
    return ge::GRAPH_SUCCESS;
}

static inline ge::graphStatus ComputeTilingRow(gert::TilingContext* context,
                                               ConfusionMulGradTilingData* tiling,
                                               size_t* currentWorkspace,
                                               const CmgHostShapeCtx& sc)
{
    const uint32_t bigStreamTile = sc.isFp16 ? 5120U : 6144U;
    const uint32_t rowLongTile = sc.isFp16 ? 5120U : (((sc.N & 255U) == 0U) ? 8192U : 7424U);
    constexpr uint32_t ROW_SINGLE_TILE_MAX = 4352U;
    constexpr uint32_t UB_B32_HALF_CAP = 16384U;
    const uint32_t rowMultiTileCap = sc.isFp16 ? 8192U : 6144U;
    constexpr uint32_t ROW_SINGLE_CORE_CAP_F32 = 8192U;
    constexpr uint64_t SMALL_ROW_IN_BYTES = 16ULL * 1024ULL;
    const uint64_t smallRowThresh = SMALL_ROW_IN_BYTES / static_cast<uint64_t>(sc.elemSize);

    if (sc.N <= ROW_SINGLE_TILE_MAX &&
        (sc.totalElems <= smallRowThresh || sc.M == 1U || sc.activeCoreLim == 1U)) {
        return EmitRowSmall1C(context, tiling, sc);
    }

    const bool canMiniGather = sc.isFp16 && !sc.row32Aligned && (sc.M >= 32U) &&
                               (sc.N <= 480U) && (sc.activeCoreLim > 1U);

    const bool routeToSliding1D = (sc.N > ROW_SINGLE_TILE_MAX) ||
                                  (!sc.isFp16 && sc.N >= 2048U &&
                                   sc.M >= sc.alignElems * 2U &&
                                   (sc.workingSetBytes > 64ULL * 1024ULL * 1024ULL)) ||
                                  (sc.isFp16 && sc.N > 512U && !sc.row32Aligned &&
                                   sc.M >= sc.alignElems * 2U &&
                                   (sc.workingSetBytes > 64ULL * 1024ULL * 1024ULL));

    if (!routeToSliding1D) {
        const bool useBatch64 = sc.isFp16 && (sc.N <= 512U);
        const bool useMiniGather = canMiniGather;
        const uint32_t minElems = useMiniGather ? 1024U : 2048U;
        const uint32_t maxUseful = static_cast<uint32_t>(std::max<uint64_t>(1ULL, sc.totalElems / minElems));
        const uint32_t rowCoreCap = sc.activeCoreLim;
        uint32_t usedCores = std::min<uint32_t>(std::min<uint32_t>(rowCoreCap, sc.M), maxUseful);
        if (usedCores <= 1U) {
            return EmitRowSmall1C(context, tiling, sc);
        }

        uint32_t rowPitch = 0U;
        uint32_t rowsPerTile = 1U;
        uint32_t flags = sc.baseFlags;
        bool useSingleTileMc = false;
        bool useRowLongB32 = false;

        if (useMiniGather) {
            const uint32_t chunks = CeilDivU32(sc.M, sc.alignElems);
            usedCores = std::min<uint32_t>(usedCores, chunks);
            const uint32_t maxChunkRows = CeilDivU32(chunks, usedCores) * sc.alignElems;
            const bool useDirect = (sc.N <= 256U) && (maxChunkRows <= 64U);
            if (useDirect) {
                rowPitch = CeilAlignU32(sc.N, 64U);
            } else {
                uint32_t maxRowEntries = sc.N;
                if (sc.N >= 16U) {
                    maxRowEntries = 0U;
                    for (uint32_t rem = 0U; rem < 8U; ++rem) {
                        const uint32_t h = (8U - rem) & 7U;
                        const uint32_t t = (rem + sc.N) & 7U;
                        const uint32_t e = (sc.N + 7U * (h + t)) >> 3U;
                        if (e > maxRowEntries) maxRowEntries = e;
                    }
                }
                rowPitch = (maxRowEntries <= 64U) ? CeilAlignU32(maxRowEntries, 8U)
                                                  : CeilAlignU32(maxRowEntries, 64U);
            }
            const bool useStride14Free = ((sc.N & 7U) == 1U) && (sc.N >= 65U) && (sc.N <= 120U) && (sc.M >= 64U);
            if (useStride14Free) {
                rowsPerTile = std::min<uint32_t>(7232U / sc.N, 64U);
                rowsPerTile &= ~15U;
                if (rowsPerTile == 0U) rowsPerTile = 16U;
            } else {
                rowsPerTile = std::min<uint32_t>(3840U / sc.N, 4096U / rowPitch);
                if (rowsPerTile > 240U) rowsPerTile = 240U;
                if (rowsPerTile >= 16U) {
                    rowsPerTile &= ~15U;
                } else {
                    rowsPerTile &= ~7U;
                }
                if (rowsPerTile == 0U) rowsPerTile = 8U;
            }
            flags |= 2U | 4U | 8U | (useDirect ? 32U : 0U);
            tiling->param0 = chunks / usedCores;
            tiling->param1 = chunks % usedCores;
        } else {
            const uint32_t chunks = CeilDivU32(sc.M, sc.alignElems);
            const uint32_t unalignedMinRows = sc.M / usedCores;
            const uint32_t unalignedMaxRows = CeilDivU32(sc.M, usedCores);
            const uint32_t alignedUsed0 = std::min<uint32_t>(usedCores, chunks);
            const uint32_t alignedMaxChunks = CeilDivU32(chunks, alignedUsed0);
            const uint32_t alignedMaxRows = alignedMaxChunks * sc.alignElems;

            bool useAlignedSplit = false;
            if (sc.M >= sc.alignElems * 2U) {
                if ((sc.isFp16 && (!sc.row32Aligned || sc.workingSetBytes <= 8ULL * 1024ULL * 1024ULL)) ||
                    (sc.workingSetBytes <= 1024ULL * 1024ULL) ||
                    (unalignedMinRows < sc.alignElems)) {
                    useAlignedSplit = true;
                } else {
                    useAlignedSplit = (alignedMaxRows <= unalignedMaxRows + 1U);
                }
            }

            uint32_t maxRowsPerCore = 0U;
            if (useAlignedSplit) {
                if (sc.workingSetBytes <= 8ULL * 1024ULL * 1024ULL) {
                    usedCores = CeilDivU32(chunks, alignedMaxChunks);
                } else {
                    usedCores = alignedUsed0;
                }
                flags |= 4U;
                tiling->param0 = chunks / usedCores;
                tiling->param1 = chunks % usedCores;
                maxRowsPerCore = alignedMaxRows;
            } else {
                tiling->param0 = sc.M / usedCores;
                tiling->param1 = sc.M % usedCores;
                maxRowsPerCore = unalignedMaxRows;
            }
            constexpr uint32_t MAX_REP_STRIDE_ELEMS_F32 = 255U * 8U; // uint8_t repeatStride * 32B block
            rowPitch = sc.isFp16 ? (useBatch64 ? CeilAlignU32(sc.N, 64U) : CeilAlignU32(sc.N, 16U))
                                 : CeilAlignU32(sc.N, 8U);
            if (!sc.isFp16 && rowPitch <= MAX_REP_STRIDE_ELEMS_F32 && maxRowsPerCore <= 64U &&
                (static_cast<uint64_t>(maxRowsPerCore) * static_cast<uint64_t>(rowPitch) <= ROW_SINGLE_CORE_CAP_F32)) {
                rowsPerTile = maxRowsPerCore;
                useSingleTileMc = true;
            } else if (sc.isFp16 && sc.row32Aligned && ((sc.N & 511U) == 0U) && sc.N <= 2048U &&
                       (sc.workingSetBytes > 64ULL * 1024ULL * 1024ULL) && (alignedUsed0 >= 2U)) {
                rowsPerTile = std::max<uint32_t>(1U, UB_B32_HALF_CAP / rowPitch);
                // Cap >=384 MiB (4x 96 MiB L2) cold-HBM streams at 32 AIVs (4x8 clusters) for 2-Stack HBM stability.
                usedCores = (sc.workingSetBytes >= 384ULL * 1024ULL * 1024ULL)
                    ? std::min<uint32_t>(alignedUsed0, 32U)
                    : alignedUsed0;
                flags |= 4U | 64U;
                tiling->param0 = chunks / usedCores;
                tiling->param1 = chunks % usedCores;
                useRowLongB32 = true;
            } else {
                const uint32_t multiTileMaxBatch = sc.isFp16 ? 248U : 64U;
                rowsPerTile = rowMultiTileCap / rowPitch;
                if (rowsPerTile == 0U) rowsPerTile = 1U;
                if (rowsPerTile > multiTileMaxBatch) rowsPerTile = multiTileMaxBatch;
                if (rowsPerTile >= maxRowsPerCore) {
                    rowsPerTile = maxRowsPerCore;
                    if (useBatch64) {
                        flags |= 2U;
                    }
                    if (sc.isFp16 || rowPitch <= MAX_REP_STRIDE_ELEMS_F32) {
                        useSingleTileMc = true;
                    }
                } else if (useBatch64) {
                    if (rowsPerTile >= 8U) rowsPerTile &= ~7U;
                    flags |= 2U;
                }
            }
        }

        tiling->param2 = rowPitch;
        uint32_t metaP3 = rowsPerTile;
        uint32_t launchDim = usedCores;
        // For FP16 aligned short-row single-tile workloads (<=1 MiB working set) with 9..16 8-row chunks,
        // use 16-core exact 8-row partitioning (16B/core aligned within 32B sectors, zero straddle) paired
        // with kernel-entry blk==0 DataCachePreload(output1) and 512B-strided tiling to avoid cold-HBM stall.
        if (useSingleTileMc && sc.isFp16 && sc.row32Aligned && useBatch64 &&
            (sc.workingSetBytes <= 1024ULL * 1024ULL) && (sc.activeCoreLim >= 16U) && (sc.M >= 65U)) {
            const uint32_t c8 = CeilDivU32(sc.M, 8U);
            const uint32_t uc8 = (c8 <= 16U) ? ((c8 <= 8U) ? 8U : 16U) : 0U;
            if (uc8 == 16U && (static_cast<uint64_t>(8U) * static_cast<uint64_t>(rowPitch) <= 8192ULL)) {
                usedCores = 16U;
                launchDim = 16U;
                const uint32_t lastRem = sc.M - (c8 - 1U) * 8U;
                const bool fastSingleMcF16 = (sc.N == rowPitch) && (sc.N >= 128U) && (sc.N <= 512U) &&
                                             (((8U * sc.N) & 127U) == 0U) &&
                                             (lastRem >= 2U) && (((lastRem * sc.N) & 127U) == 0U);
                flags = (flags & ~4U) | 32U | (fastSingleMcF16 ? 128U : 0U);
                tiling->param0 = 8U;
                tiling->param1 = 0U;
                metaP3 = 8U;
            }
        }
        tiling->meta = PackCmgMeta(usedCores, flags, metaP3);
        context->SetBlockDim(launchDim);
        if (useSingleTileMc) {
            context->SetTilingKey(GET_TPL_TILING_KEY(CMG_TPL_ROW_SINGLE_MC));
        } else if (useRowLongB32) {
            context->SetTilingKey(GET_TPL_TILING_KEY(CMG_TPL_ROW_LONG));
        } else {
            context->SetTilingKey(GET_TPL_TILING_KEY(CMG_TPL_ROW_MULTI));
        }
        return ge::GRAPH_SUCCESS;
    }

    if (!sc.isFp16 || sc.M >= sc.activeCoreLim || sc.M >= sc.alignElems * 2U || sc.activeCoreLim == 1U) {
        const bool keepAlignedChunks = !sc.row32Aligned && (sc.M >= sc.alignElems * 2U) &&
                                       (sc.isFp16 || (sc.workingSetBytes <= 8ULL * 1024ULL * 1024ULL));
        if (keepAlignedChunks) {
            const uint32_t chunks = CeilDivU32(sc.M, sc.alignElems);
            const uint32_t usedCores = std::min<uint32_t>(sc.activeCoreLim, chunks);
            tiling->param0 = chunks / usedCores;
            tiling->param1 = chunks % usedCores;
            tiling->param2 = 1U;
            tiling->meta = PackCmgMeta(usedCores, sc.baseFlags | 4U, rowLongTile);
            context->SetBlockDim(usedCores);
        } else {
            constexpr uint64_t STREAM_32C_MIN_BYTES = 384ULL * 1024ULL * 1024ULL;
            // Cap >=384 MiB (4x 96 MiB L2) cold-HBM streams at 32 AIVs (4x8 clusters) to avoid 2-Stack HBM stream thrashing.
            const uint32_t longCoreCap = (!sc.isFp16 && sc.workingSetBytes >= STREAM_32C_MIN_BYTES)
                ? std::min<uint32_t>(sc.activeCoreLim, 32U)
                : sc.activeCoreLim;
            const uint32_t usedCores = std::min<uint32_t>(longCoreCap, sc.M);
            // Global 32 KiB (8192f = 2x4096 ATen Level-1 SB) lockstep tile-cyclic stream across all 32 cores:
            // eliminates linear-contiguous HBM channel skew & 36-vs-35 row tail skew (<0.35% tile skew, bitDiff == 0).
            const uint32_t tilesPerRow = sc.N >> 13U;
            const uint32_t sbPerRow = sc.N >> 12U;
            const uint64_t totalTiles64 = static_cast<uint64_t>(sc.M) * static_cast<uint64_t>(tilesPerRow);
            const bool useBalancedRowSb =
                (!sc.isFp16) && ((sc.N & 8191U) == 0U) && (sc.N >= 16384U) && (sbPerRow <= 16U) &&
                (usedCores > 1U) && ((usedCores & 7U) == 0U) && ((usedCores % tilesPerRow) == 0U) &&
                (totalTiles64 >= static_cast<uint64_t>(usedCores) * 4ULL) && (totalTiles64 <= 262144ULL) &&
                (sc.workingSetBytes >= 256ULL * 1024ULL * 1024ULL);
            if (useBalancedRowSb) {
                const uint32_t totalTiles = static_cast<uint32_t>(totalTiles64);
                const uint32_t maxCoreTiles = CeilDivU32(totalTiles, usedCores);
                const uint32_t coreWsStrideFloats = CeilAlignU32(maxCoreTiles * 32U, 128U);
                currentWorkspace[0] = static_cast<size_t>(usedCores) * static_cast<size_t>(coreWsStrideFloats) * sizeof(float);
                tiling->param0 = tilesPerRow;
                tiling->param1 = coreWsStrideFloats;
                tiling->param2 = totalTiles;
                tiling->meta = PackCmgMeta(usedCores, sc.baseFlags | 32U, 8192U);
                context->SetBlockDim(usedCores);
                context->SetTilingKey(GET_TPL_TILING_KEY(CMG_TPL_ALL_MULTI));
                return ge::GRAPH_SUCCESS;
            }
            const uint32_t cyclicSuperRows = (sc.workingSetBytes >= STREAM_32C_MIN_BYTES) ? 128U : sc.alignElems;
            const uint32_t fullRounds = sc.M / (usedCores * cyclicSuperRows);
            const bool useGlobalCyclic = !sc.isFp16 && ((sc.N & 255U) == 0U) && (sc.N <= 8192U) &&
                                         (usedCores > 1U) &&
                                         (sc.workingSetBytes > 64ULL * 1024ULL * 1024ULL) &&
                                         (fullRounds >= 2U) && (fullRounds <= 0x00FFFFFFU);
            if (useGlobalCyclic) {
                tiling->param0 = (fullRounds << 8U) | cyclicSuperRows;
                tiling->param1 = sc.M - fullRounds * usedCores * cyclicSuperRows;
                tiling->param2 = 1U;
                tiling->meta = PackCmgMeta(usedCores, sc.baseFlags | 64U, rowLongTile);
                context->SetBlockDim(usedCores);
            } else {
                const uint32_t launchDim = (usedCores == 1U && sc.activeCoreLim >= 8U) ? 8U : usedCores;
                tiling->param0 = sc.M / usedCores;
                tiling->param1 = sc.M % usedCores;
                tiling->param2 = 1U;
                tiling->meta = PackCmgMeta(usedCores, sc.baseFlags, rowLongTile);
                context->SetBlockDim(launchDim);
            }
        }
        context->SetTilingKey(GET_TPL_TILING_KEY(CMG_TPL_ROW_LONG));
        return ge::GRAPH_SUCCESS;
    }

    uint32_t G = sc.activeCoreLim / sc.M;
    const uint32_t colChunks = CeilDivU32(sc.N, sc.alignElems);
    if (G > colChunks) G = colChunks;
    if (G <= 1U) {
        tiling->param0 = 1U;
        tiling->param1 = 0U;
        tiling->param2 = 1U;
        tiling->meta = PackCmgMeta(sc.M, sc.baseFlags, rowLongTile);
        context->SetBlockDim(sc.M);
        context->SetTilingKey(GET_TPL_TILING_KEY(CMG_TPL_ROW_LONG));
        return ge::GRAPH_SUCCESS;
    }
    const uint32_t usedCores = sc.M * G;
    currentWorkspace[0] = static_cast<size_t>(usedCores) * 32U;
    tiling->param0 = colChunks / G;
    tiling->param1 = colChunks % G;
    tiling->param2 = G;
    tiling->meta = PackCmgMeta(usedCores, sc.baseFlags | 16U, bigStreamTile);
    context->SetBlockDim(usedCores);
    context->SetTilingKey(GET_TPL_TILING_KEY(CMG_TPL_ALL_MULTI));
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

#endif
