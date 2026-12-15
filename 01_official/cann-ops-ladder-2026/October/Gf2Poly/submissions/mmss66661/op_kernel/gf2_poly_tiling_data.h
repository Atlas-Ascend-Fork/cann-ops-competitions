#ifndef GF2POLY_TILING_DATA_H
#define GF2POLY_TILING_DATA_H

#include <cstdint>

struct Gf2PolyTilingData {
    int64_t totalNum = 0;     // Total rows.
    int64_t blockFactor = 1;  // Rows in each indivisible output alignment group.
    uint32_t ubFactor = 0;    // UB tile rows, or base block rows for the single-tile product key.
    uint32_t schedule = 0;    // Kernel schedule, or number of larger blocks for the single-tile product key.
};
static_assert(sizeof(Gf2PolyTilingData) == 24U);

namespace NsGf2Poly {
#ifdef GF2POLY_DEVICE
#define GF2POLY_INLINE __aicore__ constexpr
#else
#define GF2POLY_INLINE constexpr
#endif
constexpr uint32_t kMulReduce = 0;
constexpr uint32_t kMul = 1;
constexpr uint32_t kReduce = 2;
enum Schedule : uint32_t {
    kScalarSchedule,
    kByteMulSchedule,
    kByteStreamSchedule,
    kWideReduceSchedule,
    kWideMulSchedule,
    kCompactMulSchedule,
    kSingleTileMul128Schedule,
    kInPlaceProduct64Schedule,
};
constexpr uint32_t kMinWideRows = 2048U;
constexpr uint32_t kMinByteStreamRows = 32768U;
constexpr uint32_t kByteReduceRowsPerBlock = 4096U;
constexpr uint32_t kSingleTileProduct64Key = 0U;
constexpr uint32_t kShortMul256Key = 16U;
constexpr uint32_t kShortMul256Rows = 2U;
constexpr uint32_t kShortByteMulReduceKey = 17U;
constexpr uint32_t kShortByteRows = 32U;
constexpr uint32_t kShortByteArenaBytes = 4U * 32U;
constexpr uint32_t kSingleTileMul8Key = 18U;
constexpr uint32_t kSingleTileMul8Rows = 1024U;
constexpr uint32_t kSingleTileMul8ArenaBytes = 28U * kSingleTileMul8Rows + 3U * 256U;
constexpr uint32_t kPaddedReduce128Key = 19U;
constexpr uint32_t kHornerReduce256Key = 20U;
constexpr uint32_t kInPlaceMul256Key = 21U;
constexpr uint32_t kInPlaceCompactFold64Key = 22U;
constexpr uint32_t kInPlaceStreamFold64Key = 23U;
constexpr uint32_t kShortReduce64Key = 24U;
constexpr uint32_t kShortReduce256Key = 26U;
constexpr uint32_t kShortReduceInputBytes = 4U * 32U;
constexpr uint32_t kRangeReduce128Key = 27U;
constexpr uint32_t kLargeFused64Key = 28U;
constexpr uint32_t kInPlaceFold128Key = 29U;
constexpr uint32_t kInPlaceFused32Key = 30U;
constexpr uint32_t kInPlaceMul32Key = 31U;
constexpr uint32_t kBatchedFused256Key = 32U;
constexpr uint32_t kTwoTileSparseReduce64Key = 33U;
constexpr uint32_t kFullInPlaceProduct128Key = 34U;
constexpr uint32_t kAlignedBankedProduct64Key = 35U;
constexpr uint32_t kBankedFold256Key = 36U;
constexpr uint32_t kBankedMul256Key = 37U;
constexpr uint32_t kBatchedChildFold128Key = 38U;
constexpr uint32_t kFullCompactFold64Key = 39U;
constexpr uint32_t kFourRowReduce128Key = 40U;
constexpr uint32_t kHalfwordByteReduceKey = 41U;
constexpr uint32_t kPackedShortMul256Key = 42U;
constexpr uint32_t kPairedOutputFold256Key = 43U;
constexpr uint32_t kSharedChildShortMul256Key = 44U;
constexpr uint32_t kPackedHalfwordByteReduceKey = 45U;
constexpr uint32_t kBankedFused32Key = 46U;
constexpr uint32_t kWideBankedFused32Key = 47U;
constexpr uint32_t kSustainedByteProductKey = 48U;
constexpr uint32_t kSingleByteMulReduceKey = 49U;
constexpr uint32_t kSingleTailReduce128Key = 50U;
constexpr uint32_t kPrefetchedHornerReduce256Key = 51U;
constexpr uint32_t kGroupedStreamFold64Key = 52U;
constexpr uint32_t kFiveBlockFold64Key = 53U;
constexpr uint32_t kRegionalHornerReduce256Key = 54U;
constexpr uint32_t kCrtMul256Key = 55U;
constexpr uint32_t kBroadcastBasisReduce32Key = 56U;
constexpr uint32_t kInitializedHalfwordByteReduceKey = 57U;
constexpr uint32_t kInitializedPackedHalfwordByteReduceKey = 58U;
constexpr uint32_t kPlannedByteProductKey = 59U;
constexpr uint32_t kSharedOutputByteProductKey = 60U;
constexpr uint32_t kKeyMajorFold64Key = 61U;
constexpr uint32_t kSingleByteMulReduceArenaBytes = 3U * 32U;
constexpr uint32_t kInPlaceProductRows64 = 16U * 64U;
constexpr uint32_t kSingleTileProductRows64 = kInPlaceProductRows64 + 5U * kInPlaceProductRows64 / 8U;
constexpr uint32_t kProduct64OutputGroupRows = 32U / (2U * 8U);
constexpr uint32_t kInPlaceFoldRows64 = 16U * 64U;
constexpr uint32_t kWideInPlaceFoldRows64 = 17U * 64U;
constexpr uint32_t kInPlaceFoldRows128 = 13U * 64U;
constexpr uint32_t kBatchedFoldRows128 = 12U * 64U;
constexpr uint32_t kShortFoldTailRows128 = 2U * 64U;
constexpr uint32_t kInPlaceFusedRows32 = 10U * 128U;
constexpr uint32_t kWideInPlaceFusedRows32 = 21U * 64U;
constexpr uint32_t kInPlaceMulRows32 = 21U * 64U;
constexpr uint32_t kInPlaceMulRows256 = 4U * 64U;
constexpr uint32_t kReusedChildRows256 = 5U * 64U;
constexpr uint32_t kInPlaceMulSmallTail256 = kInPlaceMulRows256 / 2U;
constexpr uint32_t kInPlaceMulLargeTail256 = 3U * kInPlaceMulRows256 / 4U;
constexpr uint32_t kHornerReduce256Rows = 208U;
constexpr uint32_t kHornerReduce256RegionRows = (32U * 1024U) / 32U;
constexpr uint32_t kHornerReduce256RegionTiles =
    (kHornerReduce256RegionRows + kHornerReduce256Rows - 1U) / kHornerReduce256Rows;
constexpr uint32_t kHornerReduce256RegionTail =
    kHornerReduce256RegionRows - (kHornerReduce256RegionTiles - 1U) * kHornerReduce256Rows;
static_assert(kHornerReduce256RegionTail > 128U);
constexpr uint32_t kReduce128PaddingWords = 8U;
constexpr uint32_t kReductionSlices = 4U;
constexpr uint32_t kByteVectorTile = 10240U;
constexpr uint32_t kByteHalfwordTile = 62U * 256U;
constexpr uint32_t kByteHalfwordBankBytes = 256U;
constexpr uint32_t kByteFeedbackIndexBase = 2048U;
constexpr uint32_t kByteMulTile = 6016U;
constexpr uint32_t kSharedOutputByteProductTile = 53U * 128U;
constexpr uint32_t kSustainedByteProductGroupRows = 128U;
constexpr uint32_t kByteMulBankBytes = 256U;
constexpr uint32_t kByteMulBankPadding = 8U * kByteMulBankBytes;
constexpr uint32_t kSharedOutputByteProductArenaBytes =
    28U * kSharedOutputByteProductTile + kByteMulBankPadding + 3U * kByteMulBankBytes;
constexpr uint32_t kCompactReduce256Rows = 104U;
constexpr uint32_t kCompactMulRows = 128U;
constexpr uint32_t kCompactFusedRows64 = 256U;
constexpr uint32_t kCompactMul64Batch = 9U;
constexpr uint32_t kSingleTileMul128Rows = 448U;
constexpr uint32_t kSingleTileMul128Batch = 7U;
constexpr uint32_t kLargeSingleTileMul128Rows = 512U;
constexpr uint32_t kLargeSingleTileMul128Batch = 6U;

constexpr uint32_t kShortReduceBytes = kShortReduceInputBytes + 32U;
constexpr uint32_t kShortByteSeedBytes = 16U * (16U + 32U);
constexpr uint32_t kShortByteLookupBytes = 256U * 16U;
constexpr uint32_t kShortByteLookupScratchOffset = kShortByteLookupBytes + 8U * 32U;

GF2POLY_INLINE uint32_t ShortReduceBytes(uint32_t width)
{
    // Two seed sets, the byte lookup, and its vector intersection scratch.
    return kShortReduceBytes + (width == 16U ?
        kShortByteSeedBytes + kShortByteLookupScratchOffset + kShortByteLookupBytes : 0U);
}
constexpr uint32_t kSpillSliceWords = 256U;
constexpr uint32_t kFused32BasisStride = 8U;
constexpr uint32_t kNarrowWindowBits = 10U;
constexpr uint32_t kNarrowWindowMinTiles = 8U;
constexpr uint32_t kNarrowWindowEntries = 1U << kNarrowWindowBits;
constexpr uint32_t kNarrowTopBits = 31U - 2U * kNarrowWindowBits;
constexpr uint32_t kNarrowWindowWords = 2U * kNarrowWindowEntries + (1U << kNarrowTopBits);
constexpr uint32_t kFusedWindowBits = 11U;

GF2POLY_INLINE uint32_t FusedWindowWords(uint32_t width, uint32_t bits = kFusedWindowBits)
{
    return (width / sizeof(uint32_t)) * ((1U << bits) +
        (width == 16U ? (1U << (8U * width % bits)) : 0U)) + 64U;
}

GF2POLY_INLINE uint32_t WideMulMaskWords(uint32_t width, bool fused)
{
    return width == 16U && fused ? 8U : 64U;
}

GF2POLY_INLINE uint32_t PositionalEntryWords(uint32_t width)
{
    return width == 4U ? 8U : width <= 16U ? width * (width / 4U) : 64U;
}

GF2POLY_INLINE uint32_t WideMulRows(uint32_t width, bool fused)
{
    // The transposition moves 64 rows per block, so a tile is a whole
    // number of those blocks.
    return width == 4U ? (fused ? 1216U : 1344U) : width == 8U ? 960U :
        width == 16U ? (fused ? 320U : 256U) : 192U;
}

GF2POLY_INLINE bool UsesSingleTileMul128(uint32_t width, bool fused, uint32_t batch)
{
    return width == 16U && !fused && (batch == kSingleTileMul128Batch || batch == kLargeSingleTileMul128Batch);
}

// Operand and output lanes of the wide multiply arena. The 32 bit fused
// path pipelines its transfers and therefore keeps a second operand pair
// and two output slots.
GF2POLY_INLINE uint32_t WideMulLanes(uint32_t width, bool fused, uint32_t batch)
{
    return width == 4U && fused ? 7U :
        width == 32U || (!fused && width <= 8U) || UsesSingleTileMul128(width, fused, batch) ? 2U :
        (width == 8U || width == 16U) && fused ? 3U : 4U;
}

GF2POLY_INLINE uint32_t WideMulLeaves(uint32_t width)
{
    return width == 4U ? 3U : width == 8U ? 9U : width == 16U ? 27U : 81U;
}

GF2POLY_INLINE uint32_t WideMulBatch(uint32_t width)
{
    return width <= 8U ? 3U : width == 16U ? 9U : 17U;
}

GF2POLY_INLINE uint32_t WideMulIntermediate(uint32_t width)
{
    return 2U * WideMulLeaves(width) / 3U;
}

GF2POLY_INLINE uint32_t WideMulScratch(uint32_t width, bool fused, uint32_t batch = 0U)
{
    return (width <= 8U ? (width == 4U || (fused && batch != kCompactMul64Batch) ? 9U : 10U) :
        (width == 32U || fused || UsesSingleTileMul128(width, fused, batch) ? 9U : 12U)) *
        (batch == 0U ? WideMulBatch(width) : batch) - WideMulIntermediate(width);
}

GF2POLY_INLINE uint32_t WideMulBytes(uint32_t width, bool fused, uint32_t rows = 0U, uint32_t batch = 0U)
{
    return (rows == 0U ? WideMulRows(width, fused) : rows) *
        (WideMulLanes(width, fused, batch) * width + 4U *
        (1U + WideMulLeaves(width) + WideMulIntermediate(width) + WideMulScratch(width, fused, batch))) +
        6U * WideMulMaskWords(width, fused) * sizeof(uint32_t) +
        (fused ? (width == 8U || width == 16U ? FusedWindowWords(width) * sizeof(uint32_t) :
                  width == 4U ? (256U * PositionalEntryWords(width) + 8U * kFused32BasisStride) * 4U :
                  2U * kSpillSliceWords * sizeof(uint32_t)) : 0U);
}

template <uint32_t Rows, uint32_t Width = 16U, bool WideCompact = false>
struct InPlaceFoldLayout {
    static_assert(Width == 4U || Width == 8U || Width == 16U, "Unsupported in-place product width");
    static constexpr uint32_t Words = Width / sizeof(uint32_t);
    static constexpr uint32_t BankWords = 64U;
    static constexpr bool Compact64 = Width == 8U && (WideCompact || Rows <= kCompactMulRows);
    static constexpr uint32_t Batch = Compact64 ? kCompactMul64Batch : 3U;
    static constexpr uint32_t Leaves = WideMulLeaves(Width);
    static constexpr uint32_t LeafCount = Batch * Rows;
    static constexpr uint32_t IoWords = 4U * LeafCount + 3U * BankWords;
    static constexpr uint32_t LeafWords = Leaves * Rows + (Width >= 8U && Batch == 3U ? BankWords : 0U);
    static constexpr uint32_t MaskWords = LeafCount + BankWords;
    static constexpr uint32_t WorkWords = 5U * LeafCount + 4U * BankWords;
    static constexpr uint32_t TableWords = Width == 8U ?
        (!Compact64 ? 256U * PositionalEntryWords(Width) + 8U * BankWords : FusedWindowWords(Width)) :
        Width == 16U ? 2U * kSpillSliceWords : kNarrowWindowWords + BankWords;
    static constexpr uint32_t ProductBytes = (IoWords + LeafWords + MaskWords + WorkWords) * sizeof(uint32_t);
    static constexpr uint32_t Bytes = ProductBytes + TableWords * sizeof(uint32_t);
};

struct FiveBlockFold64Layout {
    static constexpr uint32_t MainRows = 1344U;
    static constexpr uint32_t TailRows = 1216U;
    static constexpr uint32_t MainBlocks = 4U;
    static constexpr uint32_t BankWords = 64U;
    static constexpr uint32_t IoWords = 8U * MainRows + 3U * BankWords;
    static constexpr uint32_t LeafWords = 9U * MainRows + BankWords;
    static constexpr uint32_t MaskWords = 2U * MainRows + BankWords;
    static constexpr uint32_t WorkWords = 10U * MainRows + 4U * BankWords;
    static constexpr uint32_t Windows = 7U;
    static constexpr uint32_t WindowBits = 9U;
    static constexpr uint32_t TableEntries = 1U << WindowBits;
    static constexpr uint32_t TableColumns = 16U;
    static constexpr uint32_t TableWords = TableColumns * TableEntries;
    static constexpr uint32_t ExtraWords = 1024U;
    static constexpr uint32_t Bytes =
        (IoWords + LeafWords + MaskWords + WorkWords + TableWords + ExtraWords) * sizeof(uint32_t);
    static_assert(Bytes == 195072U);
};

struct SingleTileProduct64Layout {
    using Fold = InPlaceFoldLayout<kSingleTileProductRows64, 8U>;
    static constexpr uint32_t Batch = 2U;
    static constexpr uint32_t Count = Batch * kSingleTileProductRows64;
    static constexpr uint32_t BankWords = Fold::BankWords;
    static constexpr uint32_t IoWords = 4U * Count + 3U * BankWords;
    static constexpr uint32_t LeafWords = Fold::LeafWords;
    static constexpr uint32_t MaskWords = Count + BankWords;
    static constexpr uint32_t WorkWords = 5U * Count + 4U * BankWords;
    static constexpr uint32_t Bytes = (IoWords + LeafWords + MaskWords + WorkWords) * sizeof(uint32_t);
};

template <uint32_t Rows>
struct InPlaceProduct128Layout {
    using Fold = InPlaceFoldLayout<Rows>;
    static constexpr uint32_t Batch = 6U;
    static constexpr uint32_t Count = Batch * Rows;
    static constexpr uint32_t BankWords = Fold::BankWords;
    static constexpr uint32_t IoWords = 4U * Count + 3U * BankWords;
    static constexpr uint32_t LeafWords = Fold::LeafWords;
    static constexpr uint32_t MaskWords = Count + BankWords;
    static constexpr uint32_t WorkWords = 5U * Count + 4U * BankWords;
    static constexpr uint32_t SpareWords = Count + BankWords;
    static constexpr uint32_t Bytes = (IoWords + LeafWords + MaskWords + WorkWords + SpareWords) * sizeof(uint32_t);
};

template <uint32_t Rows>
struct InPlaceMulLayout256 {
    using Half = InPlaceFoldLayout<Rows>;
    static constexpr uint32_t BankWords = Half::BankWords;
    static constexpr uint32_t Batch = 9U;
    static constexpr uint32_t LeafCount = Batch * Rows;
    static constexpr uint32_t IoWords = 4U * LeafCount + 3U * BankWords;
    static constexpr bool ReuseChildPlanes = Rows == kReusedChildRows256;
    static constexpr uint32_t ChildWords = LeafCount + 2U * BankWords;
    static constexpr uint32_t LeafWords = ReuseChildPlanes
        ? Half::LeafWords + 3U * ChildWords : 3U * Half::LeafWords;
    static constexpr uint32_t MaskWords = LeafCount + BankWords;
    static constexpr uint32_t WorkWords = 5U * LeafCount + 4U * BankWords;
    static constexpr uint32_t Bytes = (IoWords + LeafWords + MaskWords + WorkWords) * sizeof(uint32_t);
    static constexpr uint32_t BufferedProductBytes = Bytes + 2U * 32U * Rows;
    static constexpr uint32_t FoldedBytes = Bytes + 2U * kSpillSliceWords * sizeof(uint32_t);
    static constexpr uint32_t BufferedFoldedBytes = FoldedBytes + 32U * Rows;
};

template <uint32_t Rows>
struct InPlaceCrtLayout256 {
    static constexpr uint32_t Words = 8U;
    static constexpr uint32_t Batch = 7U;
    static constexpr uint32_t Leaves = 63U;
    static constexpr uint32_t BatchWords = Batch * Rows;
    static constexpr uint32_t BankWords = 64U;
    static constexpr uint32_t IoWords = 3U * Words * Rows;
    static constexpr uint32_t MaskWords = BatchWords + BankWords;
    static constexpr uint32_t WorkWords = 5U * BatchWords + 4U * BankWords;
    static constexpr uint32_t SpareWords = BatchWords + BankWords;
    static constexpr uint32_t StoragePlanes = 93U;
    static constexpr uint32_t LinearScratchPlanes = 11U;
    static constexpr uint32_t LinearWords = StoragePlanes * Rows + LinearScratchPlanes * (Rows + BankWords);
    static constexpr uint32_t LeafWords = Leaves * Rows + WorkWords + SpareWords;
    static constexpr uint32_t SlotWords = LinearWords > LeafWords ? LinearWords : LeafWords;
    static constexpr uint32_t FoldedBytes =
        (IoWords + SlotWords + MaskWords + 2U * kSpillSliceWords) * sizeof(uint32_t);
    static constexpr uint32_t ProductBytes = (4U * Words * Rows + SlotWords + MaskWords) * sizeof(uint32_t);
};

#ifdef GF2POLY_DEVICE
__aicore__
#endif
inline uint32_t InPlaceMulPaddedRows256(uint32_t rows)
{
    const uint32_t tail = rows % kInPlaceMulRows256;
    if (tail == 0U) {
        return rows;
    }
    const uint32_t paddedTail = tail <= kInPlaceMulSmallTail256 ? kInPlaceMulSmallTail256 :
        tail <= kInPlaceMulLargeTail256 ? kInPlaceMulLargeTail256 : kInPlaceMulRows256;
    return rows - tail + paddedTail;
}

#ifdef GF2POLY_DEVICE
__aicore__
#endif
inline bool UseReusedChildFold256(uint32_t blockRows)
{
    constexpr uint32_t Rows = kReusedChildRows256;
    const uint32_t paddedRows = (blockRows + Rows - 1U) / Rows * Rows;
    return blockRows >= 4U * Rows && paddedRows <= InPlaceMulPaddedRows256(blockRows);
}

template <uint32_t Rows = kInPlaceFoldRows128>
GF2POLY_INLINE bool UseInPlaceFoldTile128(uint32_t blockRows)
{
    // Bound the padded work and require enough tiles to amortize setup.
    return blockRows >= 4U * Rows &&
        (Rows - blockRows % Rows) % Rows <= blockRows / 16U;
}

GF2POLY_INLINE uint32_t WideReduceRows(uint32_t width)
{
    return width == 32U ? 384U : width == 16U ? 576U : width == 8U ? 1664U : 1024U;
}

GF2POLY_INLINE uint32_t WideReduceBytes(uint32_t width)
{
    return width == 32U ? 10U * 384U * width + (8U * 16U * 64U + 8U * 4U * 64U) * 4U :
        13U * WideReduceRows(width) * width +
        (256U * PositionalEntryWords(width) + 8U * 64U) * 4U;
}

GF2POLY_INLINE uint32_t PaddedReduce128Bytes()
{
    return WideReduceBytes(16U) + 256U * kReduce128PaddingWords * sizeof(uint32_t);
}

GF2POLY_INLINE uint32_t VectorBytes(uint32_t rows, uint32_t schedule)
{
    return schedule == kByteStreamSchedule ? 12U * rows :
        schedule == kByteMulSchedule ? 24U * rows + kByteMulBankPadding + 3U * 256U : 0U;
}

GF2POLY_INLINE uint32_t Align32(uint32_t bytes) { return (bytes + 31U) & ~31U; }

GF2POLY_INLINE uint32_t OutputWidth(uint32_t width, uint32_t mode)
{
    return mode == kMul ? 2U * width : width;
}

GF2POLY_INLINE uint32_t InputBytes(uint32_t rows, uint32_t width, uint32_t mode)
{
    // A tile contains at least one row, so this also fits the modulus DMA.
    return mode == kReduce ? Align32(rows * 2U * width) : 2U * Align32(rows * width);
}

GF2POLY_INLINE uint32_t TableBytes(uint32_t width, uint32_t mode)
{
    return mode == kMul ? 0U : 256U * (width == 1U ? 4U : kReductionSlices * width);
}

// Workspace for the vectorised build of the 8 bit feedback table.
GF2POLY_INLINE uint32_t TableBuildBytes(uint32_t width, uint32_t mode)
{
    return width == 1U && mode != kMul ? 1024U : 0U;
}

GF2POLY_INLINE uint32_t ArenaBytes(uint32_t rows, uint32_t width, uint32_t mode,
                                           uint32_t schedule = kScalarSchedule)
{
    return (VectorBytes(rows, schedule) != 0U ? 2U : 1U) *
        (InputBytes(rows, width, mode) + Align32(rows * OutputWidth(width, mode))) +
        TableBytes(width, mode) + TableBuildBytes(width, mode) + VectorBytes(rows, schedule);
}

GF2POLY_INLINE uint32_t ByteFeedbackOffset(uint32_t rows)
{
    return 6U * rows + kByteHalfwordBankBytes;
}

GF2POLY_INLINE uint32_t ByteHalfwordScratchBytes(uint32_t rows)
{
    return ByteFeedbackOffset(rows) + kByteFeedbackIndexBase + 256U * sizeof(uint16_t);
}

GF2POLY_INLINE uint32_t ByteHalfwordArenaBytes(uint32_t rows)
{
    return 2U * (InputBytes(rows, 1U, kReduce) + Align32(rows)) +
        TableBytes(1U, kReduce) + TableBuildBytes(1U, kReduce) + ByteHalfwordScratchBytes(rows);
}
#undef GF2POLY_INLINE
} // namespace NsGf2Poly
#endif
