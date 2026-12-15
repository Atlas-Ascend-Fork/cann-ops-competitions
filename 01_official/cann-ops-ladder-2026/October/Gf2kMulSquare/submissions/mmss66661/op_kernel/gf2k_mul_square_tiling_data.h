#ifndef GF2K_MUL_SQUARE_TILING_DATA_H
#define GF2K_MUL_SQUARE_TILING_DATA_H

#include <cstdint>

// Align work to full vector tiles once the per-block workload amortizes it.
constexpr uint32_t kDenseSquareVectorRows = 64U;
constexpr uint32_t kDenseSquareAlignMinRowsPerBlock = 16U * kDenseSquareVectorRows;
constexpr uint32_t kDenseSquareStreamingTileRows = 25U * kDenseSquareVectorRows;
constexpr uint32_t kDenseSquareIoGapBytes = 256U;
constexpr uint32_t kDenseSquareSingleTileMode = 103U;
constexpr uint32_t kDenseSquareFullTileMode = 104U;
constexpr uint32_t kDenseSquareCompactTilingMode = 108U;
constexpr uint32_t kDenseSquarePairedTileMode = 109U;
constexpr uint32_t kDenseSquareFullTileRows = 16U * kDenseSquareVectorRows;
constexpr uint32_t kDenseSquareCompactVectorAlignment = 1U << 7U;

constexpr uint32_t kLeafBankOffsetWords = 64U;
constexpr uint32_t kLeafInputPadWords = 3U * kLeafBankOffsetWords;
constexpr uint32_t kLeafWorkPadWords = 3U * kLeafBankOffsetWords;
constexpr uint32_t kXorWorkPadWords = kLeafBankOffsetWords;
constexpr uint32_t kUpperGroupPadWords = 64U;
constexpr uint32_t kCompactMultiplyPadWords =
    kLeafInputPadWords + kLeafWorkPadWords + kXorWorkPadWords + kUpperGroupPadWords;
// The bank padding shares the original alignment and compiler budget.
constexpr uint32_t kMultiplyScratchReserveBytes = 4096U;
constexpr uint32_t kCompactMultiplyRowBytes = (27U + 2U * 15U) * sizeof(uint32_t);
constexpr uint32_t kCompactMultiplyFixedBytes =
    (6U * 64U + 256U + kCompactMultiplyPadWords) * sizeof(uint32_t);
constexpr uint32_t kCompactMultiplyThresholdRows = 8192U;

// Short GF(2^128) squares fit in a single compact transpose tile.
constexpr uint32_t kCompactSquareRows = 32U;
constexpr uint32_t kShortSquareVectorMode = 107U;

// Short byte inputs fit in one native scalar word and use one core.
constexpr uint32_t kScalarByteRows = sizeof(uint64_t);
constexpr uint32_t kScalarByteFirstMode = 81U;
constexpr uint32_t kScalarByteModeEnd = kScalarByteFirstMode + 2U * kScalarByteRows;
constexpr uint32_t kDirectByteMultiplyMinRows = kScalarByteRows + 1U;
constexpr uint32_t kDirectByteMultiplyRowBytes = 11U;
constexpr uint32_t kDirectByteMultiplyMaskBytes = 4U * 64U * sizeof(uint32_t);

// The aligned routes assign one complete tile to each active core.
constexpr uint32_t kAlignedByteMultiplyTileRows = 4U * 256U;
// The aligned multiply separates independently read regions by a vector block.
constexpr uint32_t kByteVectorBytes = 256U;
constexpr uint32_t kByteMultiplySingleRowBytes = 6U;
// Start using the compact arena when the block is large enough to benefit
// from eliminating a second transfer and vector setup.
constexpr uint32_t kByteMultiplySingleMinRows = 64U * kByteVectorBytes;
constexpr uint32_t kByteMultiplySingleMaxRows = 127U * kByteVectorBytes;
template <uint32_t Rows>
constexpr uint32_t kAlignedByteMultiplyArenaBytes =
    27U * Rows + 4U * kByteVectorBytes + kDirectByteMultiplyMaskBytes;
constexpr uint32_t kAlignedByteMediumTileRows = 4U * kAlignedByteMultiplyTileRows;
constexpr uint32_t kAlignedByteMediumMode = 102U;
constexpr uint32_t kNarrowByteMultiplyRows = kAlignedByteMultiplyTileRows / 2U;
constexpr uint32_t kNarrowByteMultiplyMode = 114U;
constexpr uint32_t kAlignedByteSquareTileRows = 4U * 1024U;
constexpr uint32_t kWideByteSquareTileRows = 48U * 256U;
template <uint32_t Stride>
constexpr uint32_t kPairedByteSquareArenaBytes = 5U * Stride + 6U * kByteVectorBytes;
// Full DMA tiles separate the work planes by one vector repeat.
constexpr uint32_t kByteSquareUniformRows = 32U * 1024U;
constexpr uint32_t kByteSquareUniformStride = kByteSquareUniformRows + kByteVectorBytes;
constexpr uint32_t kByteSquareUniformArenaBytes =
    5U * kByteSquareUniformStride + 6U * kByteVectorBytes;
constexpr uint32_t kByteSquareUniformMode = 100U;

constexpr uint32_t kByteSquareRegionRows = 256U * 1024U;
constexpr uint32_t kByteSquareRegionCores = 7U;
constexpr uint32_t kByteSquareRegionExtraBlocks = 4U;
constexpr uint32_t kByteSquareRegionRepeats = kByteSquareRegionRows / kByteVectorBytes;
constexpr uint32_t kByteSquareBaseRepeats = kByteSquareRegionRepeats / kByteSquareRegionCores;
constexpr uint32_t kByteSquareExtraRepeats = kByteSquareRegionRepeats % kByteSquareRegionCores;
constexpr uint32_t kByteSquareRegionRowsPerCore =
    (kByteSquareBaseRepeats + (kByteSquareExtraRepeats != 0U ? 1U : 0U)) * kByteVectorBytes;
// Keep room for the XOR scratch gap and stagger adjacent UB planes.
constexpr uint32_t kByteSquareRegionStride =
    ((kByteSquareRegionRowsPerCore / kByteVectorBytes + 1U) | 1U) * kByteVectorBytes;
constexpr uint32_t kByteSquareRegionArenaBytes =
    kPairedByteSquareArenaBytes<kByteSquareRegionStride>;
constexpr uint32_t kByteSquareRegionMode = 97U;
constexpr uint32_t kByteSquareBalancedRegionMode = 110U;
constexpr uint32_t kByteSquareBankedRegionMode = 112U;
constexpr uint32_t kByteSquareBankedRegionStride = kByteSquareUniformStride;
constexpr uint32_t kByteSquareBankedRegionArenaBytes =
    5U * kByteSquareBankedRegionStride + 10U * kByteVectorBytes;

// Use a larger tile when the per-launch dispatch cost warrants fewer blocks.
constexpr uint32_t kWideSingleTileRows = 3U * kDenseSquareVectorRows;
constexpr uint32_t kWideShortTileRows = 2U * kDenseSquareVectorRows;
constexpr uint32_t kWideSingleTileBatch = 9U;
constexpr uint32_t kWideSingleTileWorkSlots = 16U * kWideSingleTileBatch;
constexpr uint32_t kWideSingleTileIoSlots = 12U;
constexpr uint32_t kWideSingleTileValueSlots = 27U;
constexpr uint32_t kWideSingleTileWorkPadWords = 8U * kLeafBankOffsetWords;
constexpr uint32_t kWideSingleTileReductionWords = 128U;
template <uint32_t Rows>
constexpr uint32_t kWideSingleTileArenaBytes =
    (kWideSingleTileIoSlots + kWideSingleTileWorkSlots + kWideSingleTileValueSlots) *
    Rows * sizeof(uint32_t) +
    (kWideSingleTileWorkPadWords + kWideSingleTileReductionWords) * sizeof(uint32_t);
constexpr uint32_t kWideSingleTileMode = 98U;
constexpr uint32_t kWideSingleTailMode = 99U;
constexpr uint32_t kWideShortTileMode = 111U;

// A large byte multiply can stream two tiles while their DMA and reduction overlap.
constexpr uint32_t kByteMulStreamFirstRows = 61U * kByteVectorBytes;
constexpr uint32_t kByteMulStreamCoreRows = 2U * kByteMulStreamFirstRows - kByteVectorBytes;
constexpr uint32_t kByteMulStreamMode = 101U;

// Both tiles use even repeats so the two selection planes can share a bank offset.
constexpr uint32_t kBytePhasedFirstRows = 68U * kByteVectorBytes;
constexpr uint32_t kBytePhasedSecondRows = 60U * kByteVectorBytes;
constexpr uint32_t kBytePhasedSpanRows = kBytePhasedFirstRows + kBytePhasedSecondRows;
constexpr uint32_t kByteRawBroadcastMaskBytes = 4U * 32U;
template <uint32_t FirstRows, uint32_t SecondRows>
constexpr uint32_t kBytePhasedWorkEnd =
    (10U * FirstRows > 5U * FirstRows + 6U * SecondRows ? 10U * FirstRows : 5U * FirstRows + 6U * SecondRows) +
    kByteVectorBytes;
template <uint32_t FirstRows, uint32_t SecondRows>
constexpr uint32_t kBytePhasedArenaBytes = kBytePhasedWorkEnd<FirstRows, SecondRows> + kByteRawBroadcastMaskBytes;
constexpr uint32_t kBytePhasedMode = 105U;
constexpr uint32_t kByteParallelFirstRows = 56U * kByteVectorBytes;
constexpr uint32_t kByteParallelSecondRows = 48U * kByteVectorBytes;
constexpr uint32_t kByteParallelSpanRows = kByteParallelFirstRows + kByteParallelSecondRows;
constexpr uint32_t kByteParallelMode = 113U;
constexpr uint32_t kBytePhasedFullSpanMode = 115U;
constexpr uint32_t kByteFoldFirstRows = 66U * kByteVectorBytes;
constexpr uint32_t kByteFoldSecondRows = 60U * kByteVectorBytes;
constexpr uint32_t kByteFoldSpanRows = kByteFoldFirstRows + kByteFoldSecondRows;
constexpr uint32_t kByteFoldMode = 116U;
constexpr uint32_t kByteCompactTailFoldMode = 117U;

constexpr uint32_t kShortMultiplyStartupNs = 109U;
constexpr uint32_t kShortMultiplyGroupNs = 272U;

// Give the earlier blocks the extra row groups. The slowest block is
// either the last block overall or the last block with an extra group.
constexpr uint32_t SmallMultiplyFinish(uint32_t blocks, uint32_t base, uint32_t extra)
{
    return extra == 0U || (blocks - extra) * kShortMultiplyStartupNs >= kShortMultiplyGroupNs
        ? (blocks - 1U) * kShortMultiplyStartupNs + base * kShortMultiplyGroupNs
        : (extra - 1U) * kShortMultiplyStartupNs + (base + 1U) * kShortMultiplyGroupNs;
}

constexpr uint32_t SmallMultiplyBlocks(uint32_t groups, uint32_t limit,
    uint32_t trial = 2U, uint32_t chosen = 1U)
{
    return trial > limit ? chosen : SmallMultiplyBlocks(groups, limit, trial + 1U,
        SmallMultiplyFinish(trial, groups / trial, groups % trial) <
        SmallMultiplyFinish(chosen, groups / chosen, groups % chosen) ? trial : chosen);
}

constexpr uint32_t kShortMultiplyIoBytes = 3U * 64U * 16U;
constexpr uint32_t kShortMultiplyLeafPlaneWords = 128U;
constexpr uint32_t kShortMultiplyLeafWords = 17U * kShortMultiplyLeafPlaneWords;
constexpr uint32_t kShortMultiplyArenaBytes = kShortMultiplyIoBytes + kShortMultiplyLeafWords * sizeof(uint32_t);
constexpr uint32_t kShortMultiplyFallbackMode = 106U;

// Fixed short-path span counts, from four rows per block down to one.
struct WeightedShortPlan {
    uint32_t four;
    uint32_t three;
    uint32_t two;
    uint32_t one;

    constexpr uint32_t Blocks() const { return four + three + two + one; }
};

constexpr uint32_t kShortBlockLaunchCycles = 2U;
constexpr uint32_t kShortRowCycles[] = {0U, 26U, 33U, 40U, 46U};

constexpr uint32_t WeightedShortBlockLimit(uint32_t rows)
{
    return (rows * 2U + 6U) / 7U;
}

constexpr uint32_t ShortMin(uint32_t a, uint32_t b)
{
    return a < b ? a : b;
}

// Slots are nested. A block that can process four rows by this deadline
// can also process any smaller group in the same interval.
constexpr uint32_t ShortSlots(uint32_t deadline, uint32_t cost, uint32_t limit)
{
    return deadline >= cost ? ShortMin(limit, 1U + (deadline - cost) / kShortBlockLaunchCycles) : 0U;
}

constexpr WeightedShortPlan ShortPlaceOnes(uint32_t remaining, uint32_t oneSlots,
    uint32_t four, uint32_t three, uint32_t two)
{
    return {four, three, two, ShortMin(remaining - two * 2U, oneSlots - four - three - two)};
}

constexpr WeightedShortPlan ShortPlaceTwos(uint32_t remaining, uint32_t twoSlots,
    uint32_t oneSlots, uint32_t four, uint32_t three)
{
    return ShortPlaceOnes(remaining, oneSlots, four, three,
        ShortMin(remaining / 2U, twoSlots - four - three));
}

constexpr WeightedShortPlan ShortPlaceThrees(uint32_t remaining, uint32_t twoSlots,
    uint32_t oneSlots, uint32_t four, uint32_t three)
{
    return ShortPlaceTwos(remaining - three * 3U, twoSlots, oneSlots, four, three);
}

constexpr WeightedShortPlan ShortPlaceFours(uint32_t rows, uint32_t threeSlots,
    uint32_t twoSlots, uint32_t oneSlots, uint32_t four)
{
    return ShortPlaceThrees(rows - four * 4U, twoSlots, oneSlots,
        four, ShortMin((rows - four * 4U) / 3U, threeSlots - four));
}

constexpr WeightedShortPlan ShortPlanAtDeadline(uint32_t rows, uint32_t deadline, uint32_t limit)
{
    return ShortPlaceFours(rows, ShortSlots(deadline, kShortRowCycles[3], limit),
        ShortSlots(deadline, kShortRowCycles[2], limit), ShortSlots(deadline, kShortRowCycles[1], limit),
        ShortMin(rows / 4U, ShortSlots(deadline, kShortRowCycles[4], limit)));
}

constexpr uint32_t ShortPlanRows(WeightedShortPlan plan)
{
    return plan.four * 4U + plan.three * 3U + plan.two * 2U + plan.one;
}

constexpr uint32_t ShortDeadline(uint32_t rows, uint32_t limit, uint32_t first, uint32_t last)
{
    return first == last ? first : ShortPlanRows(ShortPlanAtDeadline(rows, (first + last) / 2U, limit)) >= rows
        ? ShortDeadline(rows, limit, first, (first + last) / 2U)
        : ShortDeadline(rows, limit, (first + last) / 2U + 1U, last);
}

constexpr WeightedShortPlan ChooseWeightedShortPlan(uint32_t rows, uint32_t limit)
{
    return ShortPlanAtDeadline(rows, ShortDeadline(rows, limit, kShortRowCycles[1],
        kShortRowCycles[4] + limit * kShortBlockLaunchCycles), limit);
}

constexpr WeightedShortPlan ChooseWeightedShortPlan(uint32_t rows)
{
    return ChooseWeightedShortPlan(rows, WeightedShortBlockLimit(rows));
}

template <uint32_t Rows>
struct WeightedShortPlanFor {
    static constexpr WeightedShortPlan value = ChooseWeightedShortPlan(Rows);
};

struct alignas(8) DenseSquareCompactTilingData {
    uint32_t rows;
    uint16_t baseRows;
    uint8_t extraBlocks;
    // The low seven bits count vector groups in a tile. The top bit selects the partition alignment.
    uint8_t tileAndAlignment;
};
static_assert(sizeof(DenseSquareCompactTilingData) == sizeof(uint64_t));

struct Gf2kMulSquareTilingData {
    // The three values the kernel needs come first so that they are the first
    // three 32 bit words of the struct: the kernel reads them with scalar
    // loads, which is cheaper than the bulk GM copy of the whole block
    // (a 40 byte DMA plus two barriers) that GET_TILING_DATA_WITH_STRUCT does.
    uint32_t rowCount = 0;
    uint32_t blockCount = 0;
    uint32_t ubFactor = 0;
    uint32_t fieldBits = 0;
    uint32_t square = 0;
    int64_t totalNum = 0;
    int64_t blockFactor = 0;
};

#endif
