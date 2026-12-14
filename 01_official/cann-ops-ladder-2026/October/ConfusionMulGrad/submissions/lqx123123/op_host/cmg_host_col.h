#ifndef CMG_HOST_COL_H
#define CMG_HOST_COL_H

#include "cmg_host_common.h"

namespace optiling {

static inline uint32_t CmgColGcdU32(uint32_t a, uint32_t b)
{
    while (b != 0U) {
        const uint32_t r = a % b;
        a = b;
        b = r;
    }
    return a;
}

static inline ge::graphStatus ComputeTilingCol(gert::TilingContext* context,
                                               ConfusionMulGradTilingData* tiling,
                                               size_t* currentWorkspace,
                                               const CmgHostShapeCtx& sc)
{
    const bool preferSmall1C =
        (sc.activeCoreLim == 1U) ||
        (sc.totalElems <= 4096ULL) ||
        (sc.row32Aligned && sc.N <= 512U && sc.M >= 2U && sc.totalElems <= 8192ULL) ||
        (sc.isFp16 && sc.row32Aligned && sc.N <= 1024U && sc.M >= 2U && sc.totalElems <= 16384ULL);

    if (preferSmall1C) {
        const uint32_t colTile = std::min<uint32_t>(sc.N, 4096U);
        const uint32_t rowPitch = CeilAlignU32(colTile, sc.alignElems);
        const uint32_t smallCap = sc.isFp16 ? 10240U : 8192U;
        uint32_t rowsPerTile = smallCap / rowPitch;
        if (rowsPerTile == 0U) rowsPerTile = 1U;
        if (rowsPerTile > 1024U) rowsPerTile = 1024U;
        if (rowsPerTile > sc.M) rowsPerTile = sc.M;
        const uint32_t smBlkDim = (sc.activeCoreLim >= 8U) ? 8U : 1U;
        const bool fastColF32 = (!sc.isFp16) && (rowsPerTile >= sc.M) && (colTile >= sc.N) &&
                                (sc.M <= 512U) && ((sc.N & 63U) == 0U) && (sc.totalElems <= 8192ULL);
        const uint32_t smFlags = sc.baseFlags | ((smBlkDim == 8U) ? 16U : 0U) | (fastColF32 ? 32U : 0U);
        tiling->param0 = colTile;
        tiling->param1 = fastColF32 ? static_cast<uint32_t>(sc.totalElems) : rowPitch;
        tiling->param2 = rowsPerTile;
        tiling->meta = PackCmgMeta(1U, smFlags, 0U);
        context->SetBlockDim(smBlkDim);
        context->SetTilingKey(GET_TPL_TILING_KEY(CMG_TPL_COL_SMALL));
        return ge::GRAPH_SUCCESS;
    }

    // Cap >=256 MiB FP32 COL cold-HBM streams at 32 AIVs; let <256 MiB streams use full activeCoreLim (40 AIVs on 910B4)
    const uint32_t colLgCap = (!sc.isFp16 && sc.workingSetBytes >= 256ULL * 1024ULL * 1024ULL)
        ? std::min<uint32_t>(sc.activeCoreLim, 32U)
        : sc.activeCoreLim;
    const uint32_t colCoreLim = (sc.workingSetBytes <= 2ULL * 1024ULL * 1024ULL)
        ? std::min<uint32_t>(sc.activeCoreLim, 12U)
        : colLgCap;

    // UB accumulator capacities and 32B-aligned 1D super-block limits derived from 192 KiB UB budget
    constexpr uint32_t FP32_COL_SAFE_PLAIN_ROWS    = 512U;
    constexpr uint32_t UB_COL_ACC_FULL_CAP         = 4160U;
    constexpr uint32_t UB_COL_F32_ACC2_CAP         = 2112U;
    constexpr uint32_t UB_COL_F32_ACC2_PITCH_MAX   = UB_COL_F32_ACC2_CAP / 2U;
    constexpr uint32_t UB_COL_F32_SPLIT5_CAP       = 4160U; // 4-row 16.5 KiB 128B-aligned 3-stage triple-buffer + exact pair TwoSum!
    constexpr uint32_t UB_COL_NARROW_PITCH_MAX     = UB_COL_ACC_FULL_CAP / 2U;
    constexpr uint32_t UB_COL_F16_MID_ACC2_CAP     = 5120U;
    constexpr uint32_t UB_COL_F16_MID_PITCH_MAX    = UB_COL_F16_MID_ACC2_CAP / 2U;
    // Max 8-row FP32 super-accumulator elements fitting alongside 6x21,248B double-buffered 1D slots in 192 KiB UB
    constexpr uint32_t UB_COL_F16_ACC8_MID_ELEMS   = 16608U;
    if (sc.totalElems > 8192ULL && sc.N <= UB_COL_ACC_FULL_CAP && sc.M >= 8U) {
        const uint32_t minElems = sc.isFp16 ? 8192U : 4096U;
        const uint32_t maxUseful = static_cast<uint32_t>(std::max<uint64_t>(1ULL, sc.totalElems / minElems));

        if (sc.isFp16 && (!sc.row32Aligned) && sc.N >= 16U) {
            const uint32_t gmPeriodRows = 16U / CmgColGcdU32(sc.N, 16U);
            const uint32_t accRows = (gmPeriodRows == 16U) ? 8U : gmPeriodRows;
            if (sc.M >= gmPeriodRows * 2U) {
                const uint32_t superUnits = CeilDivU32(sc.M, gmPeriodRows);
                const uint32_t usedCores = std::min<uint32_t>(
                    std::min<uint32_t>(colCoreLim, superUnits), maxUseful);
                if (usedCores >= 2U) {
                    const uint32_t accElems = accRows * sc.N;
                    const uint32_t subCap = (accElems <= UB_COL_F16_ACC8_MID_ELEMS) ? 10496U : 4864U;
                    const uint32_t singleSlotBytes = CeilAlignU32(sc.N * 4U, 32U);
                    currentWorkspace[0] = static_cast<size_t>(usedCores) * static_cast<size_t>(singleSlotBytes);

                    const uint32_t colFlags = sc.baseFlags | 4U | 128U;
                    tiling->param0 = superUnits / usedCores;
                    tiling->param1 = superUnits % usedCores;
                    tiling->param2 = singleSlotBytes >> 2U;
                    tiling->meta = PackCmgMeta(usedCores, colFlags, subCap);
                    context->SetBlockDim(usedCores);
                    context->SetTilingKey(GET_TPL_TILING_KEY(CMG_TPL_COL_ROWSPLIT));
                    return ge::GRAPH_SUCCESS;
                }
            }
        }

        const uint32_t maxRowCores = sc.M / 2U;
        uint32_t usedCores = std::min<uint32_t>(colCoreLim, maxRowCores);
        usedCores = std::min<uint32_t>(usedCores, maxUseful);

        if (usedCores >= 2U) {
            const uint32_t rowPitch = CeilAlignU32(sc.N, sc.alignElems);
            const bool evenRowSplit =
                sc.row32Aligned && (((sc.N * sc.elemSize) & 63U) == 32U) && (sc.M >= usedCores * 4U);
            const uint32_t rowUnits = evenRowSplit ? CeilDivU32(sc.M, 2U) : sc.M;
            const uint32_t maxMyRows = evenRowSplit
                ? std::min<uint32_t>(sc.M, CeilDivU32(rowUnits, usedCores) * 2U)
                : CeilDivU32(sc.M, usedCores);

            const bool canSingleBigTileF32 =
                (!sc.isFp16) && sc.row32Aligned && (sc.M <= FP32_COL_SAFE_PLAIN_ROWS) && (maxMyRows <= 248U) &&
                (static_cast<uint64_t>(maxMyRows) * static_cast<uint64_t>(rowPitch) <= 14336ULL);
            const uint32_t fp16TileCap = (rowPitch <= UB_COL_NARROW_PITCH_MAX)
                ? 12480U
                : ((rowPitch <= UB_COL_F16_MID_PITCH_MAX) ? 10368U : 8320U);
            // 8-row 5-slot Law-3 UB budget: 5*(8*rowPitch*4) + 256B guard + 5*4352B TwoSum <= 187,424 B -> max 32B-aligned rowPitch = 1032f;
            // M <= 8192 bounds 8-row plain-fold cadence before TwoSum.
            const bool useRow8Slot5F32 =
                (!sc.isFp16) && sc.row32Aligned && (sc.M > FP32_COL_SAFE_PLAIN_ROWS) &&
                (sc.M <= 8192U) && (rowPitch <= 1032U) && (maxMyRows >= 8U);
            const uint32_t f32TileCap = useRow8Slot5F32
                ? 8256U
                : ((rowPitch <= UB_COL_F32_ACC2_PITCH_MAX) ? UB_COL_F32_SPLIT5_CAP : 6208U);
            const uint32_t tileCap = canSingleBigTileF32
                ? 14336U
                : (sc.isFp16 ? fp16TileCap : f32TileCap);
            if (rowPitch <= tileCap) {
                uint32_t rowsPerTile = useRow8Slot5F32 ? 8U : (tileCap / rowPitch);
                if (rowsPerTile == 0U) rowsPerTile = 1U;
                const bool preferEvenTileRows =
                    evenRowSplit ||
                    (sc.isFp16 && rowPitch <= UB_COL_F16_MID_PITCH_MAX) ||
                    ((!sc.isFp16) && (rowPitch <= UB_COL_F32_ACC2_PITCH_MAX));
                if (preferEvenTileRows && rowsPerTile > 2U && ((rowsPerTile & 1U) != 0U)) {
                    rowsPerTile -= 1U;
                }
                if (rowsPerTile > 248U) rowsPerTile = 248U;
                if (rowsPerTile > maxMyRows) rowsPerTile = maxMyRows;

                const bool twoSumSlot = (!sc.isFp16) && (sc.M > FP32_COL_SAFE_PLAIN_ROWS);
                // 512B L2-line-aligned workspace + 8-core 512B zero-RFO Phase-2 + CrossCoreSetFlag<0, PIPE_MTE3>
                const bool useFastP2 = twoSumSlot && (sc.N >= 256U) && (rowPitch <= UB_COL_F32_ACC2_PITCH_MAX);
                const uint32_t singleSlotBytes = useFastP2
                    ? CeilAlignU32(sc.N * 4U, 512U)
                    : CeilAlignU32(sc.N * 4U, 32U);
                const uint32_t slotBytes = twoSumSlot ? (singleSlotBytes * 2U) : singleSlotBytes;
                currentWorkspace[0] = static_cast<size_t>(usedCores) * static_cast<size_t>(slotBytes);

                const uint32_t colFlags =
                    sc.baseFlags | (evenRowSplit ? 2U : 0U) | (twoSumSlot ? 32U : 0U) |
                    (useFastP2 ? (64U | 128U) : 0U);
                tiling->param0 = rowUnits / usedCores;
                tiling->param1 = rowUnits % usedCores;
                tiling->param2 = singleSlotBytes >> 2U;
                tiling->meta = PackCmgMeta(usedCores, colFlags, rowsPerTile);
                context->SetBlockDim(usedCores);
                context->SetTilingKey(GET_TPL_TILING_KEY(CMG_TPL_COL_ROWSPLIT));
                return ge::GRAPH_SUCCESS;
            }
        }
    }

    const uint32_t colChunks = CeilDivU32(sc.N, sc.alignElems);
    const uint32_t minChunksPerCore = (sc.workingSetBytes <= 256ULL * 1024ULL && colChunks >= 4U) ? 2U : 1U;
    uint32_t usedCores = std::min<uint32_t>(colCoreLim, CeilDivU32(colChunks, minChunksPerCore));
    if (usedCores == 0U) usedCores = 1U;
    const uint32_t maxColTile = 2048U;
    const uint32_t maxMyCols = CeilDivU32(colChunks, usedCores) * sc.alignElems;
    const uint32_t colTile = std::min<uint32_t>(
        maxColTile, CeilAlignU32(std::min<uint32_t>(sc.N, maxMyCols), sc.alignElems));
    const uint32_t splitTileCap = sc.isFp16 ? 10240U : 6208U;
    uint32_t rowsPerTile = splitTileCap / std::max<uint32_t>(colTile, sc.alignElems);
    if (rowsPerTile == 0U) rowsPerTile = 1U;
    const uint32_t maxSplitRows = sc.row32Aligned ? 768U : 248U;
    if (rowsPerTile > maxSplitRows) rowsPerTile = maxSplitRows;
    if (rowsPerTile > sc.M) rowsPerTile = sc.M;

    tiling->param0 = colChunks / usedCores;
    tiling->param1 = colChunks % usedCores;
    tiling->param2 = colTile;
    tiling->meta = PackCmgMeta(usedCores, sc.baseFlags, rowsPerTile);
    context->SetBlockDim(usedCores);
    context->SetTilingKey(GET_TPL_TILING_KEY(CMG_TPL_COL_COLSPLIT));
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

#endif
