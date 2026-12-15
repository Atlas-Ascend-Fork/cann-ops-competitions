#include <algorithm>
#include <cstring>
#include "register/op_def_registry.h"
#include "op_common/op_host/util/platform_util.h"
#include "platform/soc_spec.h"
#include "../op_kernel/gf2_poly_tiling_data.h"
#include "../op_kernel/gf2_poly_tiling_key.h"

namespace NsGf2Poly {
bool ReadAttributes(const gert::RuntimeAttrs* attrs, uint32_t& width, uint32_t& mode)
{
    const auto* m = attrs == nullptr ? nullptr : attrs->GetAttrPointer<int64_t>(0);
    if (m == nullptr || (*m != 8 && *m != 32 && *m != 64 && *m != 128 && *m != 256)) {
        return false;
    }
    width = static_cast<uint32_t>(*m / 8);
    mode = kMulReduce;
    const auto* name = attrs->GetAttrNum() > 1 ? attrs->GetAttrPointer<char>(1) : nullptr;
    if (name == nullptr || std::strcmp(name, "mul_reduce") == 0) {
        return true;
    }
    if (std::strcmp(name, "mul") == 0) {
        mode = kMul;
        return true;
    }
    if (std::strcmp(name, "reduce") == 0) {
        mode = kReduce;
        return true;
    }
    return false;
}
} // namespace NsGf2Poly

namespace optiling {
namespace {
using namespace NsGf2Poly;

uint32_t DivUp(uint32_t value, uint32_t divisor)
{
    return (value + divisor - 1U) / divisor;
}

uint32_t PaddedFoldRows64(uint32_t rows, uint32_t tile, uint32_t minTail)
{
    const uint32_t tail = rows % tile;
    if (tail == 0U) {
        return rows;
    }
    const uint32_t halfTile = DivUp(tile / 2U, 64U) * 64U;
    const uint32_t tailTile = tail <= minTail ? minTail : tail <= halfTile ? halfTile : tile;
    return rows - tail + tailTile;
}

bool UseWiderFoldTile64(uint32_t rows)
{
    // Take the wider layout when it saves a full computation step without
    // increasing the number of rows visited by the vector instructions.
    return DivUp(rows, kWideInPlaceFoldRows64) < DivUp(rows, kInPlaceFoldRows64) &&
        PaddedFoldRows64(rows, kWideInPlaceFoldRows64, 4U * 64U) <=
        PaddedFoldRows64(rows, kInPlaceFoldRows64, 0U);
}

bool UseWiderFoldTile32(uint32_t rows)
{
    constexpr uint32_t Main = kInPlaceFusedRows32;
    constexpr uint32_t Wide = kWideInPlaceFusedRows32;
    // Preserve the long-table threshold and compare work including the short last tile.
    return rows >= kNarrowWindowMinTiles * Wide && DivUp(rows, Wide) < DivUp(rows, Main) &&
        PaddedFoldRows64(rows, Wide, 0U) <= PaddedFoldRows64(rows, Main, 0U);
}

uint32_t SelectBlocks(uint32_t rows, uint32_t group, uint32_t cores, uint32_t width,
                      uint32_t mode, uint64_t ubBytes, bool byteMulVector, bool byteVector, bool wideReduce)
{
    const uint32_t groups = DivUp(rows, group);
    const uint32_t smallShare = DivUp(cores, 2U);
    const uint32_t largeShare = DivUp(7U * cores, 8U);
    if (byteMulVector) {
        const uint32_t tiles = DivUp(rows, kSingleTileMul8Rows);
        if (tiles <= std::max(1U, cores / 2U) && kSingleTileMul8ArenaBytes <= ubBytes) {
            return tiles;
        }
        if (rows / cores >= 2U * kByteMulTile) {
            return std::min(DivUp(4U * cores, 5U), groups);
        }
        // Share smaller streams across fewer blocks to limit dispatch latency.
        return std::min(std::min(cores, groups), DivUp(3U * cores, 4U));
    }
    if (width == 1U && byteVector && mode == kReduce) {
        if (rows / cores >= 2U * kByteVectorTile) {
            // Sustained byte lookup streams can amortize launch and table setup across fewer blocks.
            return std::min(DivUp(3U * cores, 5U), groups);
        }
        if (rows / cores >= kByteVectorTile) {
            return std::min(cores, groups);
        }
        // Short streams can fit in fewer blocks and pay less dispatch overhead.
        const uint32_t share = rows >= 524288U ? largeShare : smallShare;
        return rows >= 524288U ? share :
            std::min(cores, std::max(share,
                DivUp(groups, DivUp(kByteReduceRowsPerBlock, group))));
    }
    if (wideReduce) {
        const bool fitsHorner = width >= 32U && rows <= cores * kHornerReduce256Rows;
        const uint32_t targetRows = fitsHorner ? kHornerReduce256Rows : WideReduceRows(width);
        const uint32_t tiles = DivUp(groups, targetRows / group);
        return std::min(std::min(cores, groups), std::max(smallShare, tiles));
    }
    if (width == 16U && mode == kMul && rows >= kMinWideRows &&
        groups > 384U * cores && groups <= kSingleTileMul128Rows * cores &&
        WideMulBytes(width, false) <= ubBytes &&
        WideMulBytes(width, false, kSingleTileMul128Rows, kSingleTileMul128Batch) <= ubBytes) {
        // Keep one vector tile per core and avoid launching cores for unused capacity.
        return DivUp(groups, kSingleTileMul128Rows);
    }
    if (width == 32U && mode == kMul && rows <= 2U * cores &&
        ArenaBytes(kShortMul256Rows, width, mode) <= ubBytes) {
        // Tiny latency-bound products prefer a partial core share over one
        // row per block.
        return std::min(std::min(cores, rows), std::max(DivUp(rows, 2U), smallShare));
    }
    if (width == 8U && mode == kMulReduce && rows >= kMinWideRows &&
        WideMulBytes(width, true, kCompactMulRows, kCompactMul64Batch) <= ubBytes) {
        if (InPlaceFoldLayout<kCompactFusedRows64, 8U, true>::Bytes <= ubBytes &&
            rows <= cores * kCompactFusedRows64) {
            return std::min(cores, DivUp(groups, DivUp(kCompactFusedRows64, group)));
        }
        return std::min(cores, DivUp(groups, DivUp(kCompactMulRows, group)));
    }
    return std::min(cores, groups);
}
} // namespace

static ge::graphStatus Gf2PolyTilingFunc(gert::TilingContext* context)
{
    using namespace NsGf2Poly;
    uint32_t width;
    uint32_t mode;
    if (!ReadAttributes(context->GetAttrs(), width, mode)) {
        return ge::GRAPH_FAILED;
    }

    const auto* input = context->GetInputShape(0);
    if (input == nullptr || input->GetStorageShape().GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    const int64_t rows = input->GetStorageShape().GetDim(0);
    if (rows < 1 || rows > (1 << 20)) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t widths[] = {width, width, 2U * width, width + 1U};
    for (uint32_t i = 0; i < 4; ++i) {
        const auto* desc = context->GetInputDesc(i);
        const auto* shape = context->GetInputShape(i);
        if (desc == nullptr || desc->GetDataType() != ge::DT_UINT8 || shape == nullptr) {
            return ge::GRAPH_FAILED;
        }
        const auto& dims = shape->GetStorageShape();
        const bool valid = i < 3
            ? dims.GetDimNum() == 2 && dims.GetDim(0) == rows && dims.GetDim(1) == widths[i]
            : dims.GetDimNum() == 1 && dims.GetDim(0) == widths[i];
        if (!valid) {
            return ge::GRAPH_FAILED;
        }
    }

    auto* info = context->GetPlatformInfo();
    auto* tiling = context->GetTilingData<Gf2PolyTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (info == nullptr || tiling == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(info);
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    const uint32_t cores = platform.GetCoreNumAiv();
    if (cores == 0) {
        return ge::GRAPH_FAILED;
    }

    const uint32_t rowCount = static_cast<uint32_t>(rows);
    if (width == 1U && mode == kMulReduce && rowCount <= 1U && ubBytes >= kSingleByteMulReduceArenaBytes) {
        auto* rawTiling = context->GetRawTilingData();
        if (rawTiling == nullptr) {
            return ge::GRAPH_FAILED;
        }
        rawTiling->SetDataSize(0U);
        workspace[0] = 0U;
        context->SetTilingKey(GET_TPL_TILING_KEY(kSingleByteMulReduceKey));
        context->SetBlockDim(1U);
        return ge::GRAPH_SUCCESS;
    }
    const bool byteMulVector = width == 1U && mode == kMul && rowCount >= kMinWideRows &&
        ArenaBytes(kByteMulTile, width, mode, kByteMulSchedule) <= ubBytes;
    // Sustained byte products can align each core span to full vector repeats.
    const bool alignByteProduct = byteMulVector && rowCount / cores >= 2U * kByteMulTile;
    const bool byteVector = width == 1U && rowCount >= kMinByteStreamRows &&
        ArenaBytes(kByteVectorTile, width, mode, kByteStreamSchedule) <= ubBytes;
    const bool wideReduce = mode == kReduce && width >= 4U && rowCount >= kMinWideRows &&
        WideReduceBytes(width) <= ubBytes;
    uint32_t group = alignByteProduct ? kSustainedByteProductGroupRows : std::max(1U, 32U / OutputWidth(width, mode));
    uint32_t sharedReduceBlocks = 0U;
    if (mode == kMulReduce && width == 16U && rowCount / cores >= 8U * kBatchedFoldRows128 &&
        InPlaceFoldLayout<kBatchedFoldRows128>::Bytes <= ubBytes &&
        WideMulBytes(width, true) <= ubBytes) {
        // Each core starts at a writeback-aligned boundary. A partial core
        // uses at most one short tail when the full tiles are aligned.
        group = kShortFoldTailRows128;
    }
    if (wideReduce && width == 8U) {
        constexpr uint32_t span = 2U * 4096U;
        constexpr uint32_t slack = WideReduceRows(8U) / 2U;
        const uint32_t share = DivUp(4U * cores, 5U);
        // Use fewer blocks when their spans can fill two planned reduction tiles.
        if (rowCount > share * (span - slack) && rowCount <= share * span) {
            sharedReduceBlocks = share;
        } else {
            constexpr uint32_t pageRows = 4096U / 8U;
            constexpr uint32_t spanLimit = 4U * WideReduceRows(8U);
            const uint32_t alignedSpan = DivUp(DivUp(rowCount, pageRows), cores) * pageRows;
            // Page-align the output per core when the longest span stays within four standard tiles.
            if (rowCount / cores >= spanLimit - pageRows && alignedSpan <= spanLimit) {
                group = pageRows;
            }
        }
    }
    if (width == 8U && mode == kMul && rowCount >= kMinWideRows &&
        SingleTileProduct64Layout::Bytes <= ubBytes) {
        constexpr uint32_t tileGroup = kSingleTileProductRows64 / 4U;
        const uint32_t tileGroups = DivUp(rowCount, tileGroup);
        const uint32_t minSpan = (tileGroups / cores) * tileGroup;
        const uint32_t maxSpan = DivUp(tileGroups, cores) * tileGroup;
        const uint32_t tailPadding = tileGroups * tileGroup - rowCount;
        // Fill whole tiles on more cores while every core still fits the single-tile route.
        if (minSpan > kInPlaceProductRows64 + tailPadding && maxSpan <= kSingleTileProductRows64) {
            group = tileGroup;
        }
    }
    const uint32_t groups = DivUp(rowCount, group);
    uint32_t blocks = sharedReduceBlocks ? sharedReduceBlocks :
        SelectBlocks(rowCount, group, cores, width, mode, ubBytes, byteMulVector, byteVector, wideReduce);
    const uint32_t maxRows = std::min(rowCount, DivUp(groups, blocks) * group);
    constexpr uint32_t SustainedByteRows = 512U * 1024U;
    const bool halfwordStream = mode == kReduce && byteVector && rowCount >= SustainedByteRows &&
        rowCount / blocks >= 2U * kByteVectorTile &&
        DivUp(maxRows, kByteHalfwordTile) < DivUp(maxRows, kByteVectorTile) &&
        ByteHalfwordArenaBytes(kByteHalfwordTile) <= ubBytes;
    uint32_t schedule = kScalarSchedule;
    uint32_t tile = std::min(512U, maxRows);
    if (byteMulVector) {
        schedule = kByteMulSchedule;
        tile = kByteMulTile;
    } else if (byteVector) {
        schedule = kByteStreamSchedule;
        tile = halfwordStream ? kByteHalfwordTile : kByteVectorTile;
    }
    while (!halfwordStream && ArenaBytes(tile, width, mode, schedule) > ubBytes && tile > group) {
        tile = std::max(group, (tile / (2U * group)) * group);
    }
    if (!halfwordStream && ArenaBytes(tile, width, mode, schedule) > ubBytes) {
        return ge::GRAPH_FAILED;
    }

    const bool fused = mode == kMulReduce;
    const bool wideMul = mode != kReduce && width >= 4U && rowCount >= kMinWideRows &&
        WideMulBytes(width, fused) <= ubBytes &&
        (!fused || width != 32U || ArenaBytes(512U, width, mode) <= ubBytes);
    const uint32_t compactBatch = width == 8U && fused ? kCompactMul64Batch : WideMulBatch(width);
    const bool compactMul = mode != kReduce && width >= 4U && width <= 8U &&
        rowCount >= kMinWideRows && maxRows <= kCompactMulRows &&
        WideMulBytes(width, fused, kCompactMulRows, compactBatch) <= ubBytes;
    const bool largeTile = maxRows > kSingleTileMul128Rows;
    const bool singleTileMul128 = wideMul && mode == kMul && width == 16U &&
        maxRows > 384U && maxRows <= kLargeSingleTileMul128Rows &&
        WideMulBytes(width, false, largeTile ? kLargeSingleTileMul128Rows : kSingleTileMul128Rows,
                     largeTile ? kLargeSingleTileMul128Batch : kSingleTileMul128Batch) <= ubBytes;

    tiling->totalNum = rowCount;
    tiling->blockFactor = group;
    tiling->ubFactor = tile;
    tiling->schedule = wideReduce ? kWideReduceSchedule : compactMul ? kCompactMulSchedule :
        singleTileMul128 ? kSingleTileMul128Schedule : wideMul ? kWideMulSchedule : schedule;
    workspace[0] = 0;
    const uint32_t widthIndex = width == 1U ? 0U : static_cast<uint32_t>(__builtin_ctz(width)) - 1U;
    uint32_t schMode = 1U + 3U * widthIndex + mode;
    if (halfwordStream) {
        const uint32_t minRows = (groups / blocks) * group - (groups * group - rowCount);
        schMode = minRows > 2U * kByteHalfwordTile
            ? kInitializedPackedHalfwordByteReduceKey : kInitializedHalfwordByteReduceKey;
    } else if (mode == kReduce && width >= 8U && !wideReduce && ShortReduceBytes(width) <= ubBytes &&
        maxRows <= kShortReduceInputBytes / (2U * width)) {
        // Keep one aligned output span per block and bound its input staging.
        const uint32_t span = kShortReduceInputBytes / (2U * width);
        blocks = DivUp(rowCount, span);
        tiling->ubFactor = span;
        if (width == 16U && rowCount >= span && rowCount % span == 1U) {
            // The block index locates the input. Only the last block is partial.
            auto* rawTiling = context->GetRawTilingData();
            if (rawTiling == nullptr) {
                return ge::GRAPH_FAILED;
            }
            rawTiling->SetDataSize(0U);
            schMode = kSingleTailReduce128Key;
        } else {
            schMode = width == 16U && rowCount >= span ?
                kFourRowReduce128Key : kShortReduce64Key + widthIndex - 2U;
        }
    } else if (width == 32U && mode == kMul && maxRows <= kShortMul256Rows &&
        ubBytes >= ArenaBytes(kShortMul256Rows, width, mode)) {
        schMode = rowCount > blocks ? kSharedChildShortMul256Key : kPackedShortMul256Key;
        tiling->ubFactor = kShortMul256Rows;
    } else if (width == 32U && mode == kMul && wideMul && maxRows >= 4U * kInPlaceMulRows256 &&
               InPlaceMulLayout256<kInPlaceMulRows256>::BufferedProductBytes <= ubBytes &&
               InPlaceMulPaddedRows256(maxRows) <= DivUp(maxRows, WideMulRows(width, false)) *
                   WideMulRows(width, false)) {
        constexpr uint32_t crtRows = kReusedChildRows256;
        const bool fitsCrt = InPlaceCrtLayout256<crtRows>::ProductBytes <= ubBytes && maxRows >= 4U * crtRows;
        schMode = fitsCrt ? kCrtMul256Key : kBankedMul256Key;
    } else if (width == 1U && fused && rowCount <= kShortByteRows && ubBytes >= kShortByteArenaBytes) {
        schMode = kShortByteMulReduceKey;
    } else if (byteMulVector && maxRows <= kSingleTileMul8Rows &&
               ubBytes >= kSingleTileMul8ArenaBytes) {
        schMode = kSingleTileMul8Key;
        tiling->ubFactor = kSingleTileMul8Rows;
    } else if (alignByteProduct) {
        // Use the larger tile when it removes a complete pipeline iteration.
        const bool fewerTiles = DivUp(maxRows, kSharedOutputByteProductTile) < DivUp(maxRows, kByteMulTile);
        schMode = fewerTiles && kSharedOutputByteProductArenaBytes <= ubBytes ?
            kSharedOutputByteProductKey : kPlannedByteProductKey;
        tiling->ubFactor = (groups / blocks) * group;
        tiling->schedule = groups % blocks;
    } else if (wideReduce && width == 4U && maxRows > WideReduceRows(width) / 2U &&
               maxRows <= WideReduceRows(width)) {
        schMode = kBroadcastBasisReduce32Key;
    } else if (wideReduce && width == 16U && maxRows > WideReduceRows(16U) &&
               PaddedReduce128Bytes() <= ubBytes) {
        schMode = kPaddedReduce128Key;
    } else if (wideReduce && width == 32U && maxRows > 128U && maxRows <= kHornerReduce256Rows) {
        const uint32_t minRows = (groups / blocks) * group - (groups * group - rowCount);
        schMode = minRows > 128U ? kPrefetchedHornerReduce256Key : kHornerReduce256Key;
        tiling->ubFactor = kHornerReduce256Rows;
        if (minRows > 128U && rowCount % kHornerReduce256RegionRows == 0U &&
            rowCount / kHornerReduce256RegionRows * kHornerReduce256RegionTiles == blocks) {
            auto* rawTiling = context->GetRawTilingData();
            if (rawTiling == nullptr) {
                return ge::GRAPH_FAILED;
            }
            // Tiles within each output region have fixed row offsets and retain the selected core count.
            rawTiling->SetDataSize(0U);
            schMode = kRegionalHornerReduce256Key;
        }
    } else if (mode == kReduce && width == 16U && rowCount >= 32768U && rowCount < 131072U &&
               wideReduce && PaddedReduce128Bytes() <= ubBytes) {
        schMode = kRangeReduce128Key;
    } else if (fused && width == 8U && rowCount >= kMinWideRows && maxRows <= kCompactFusedRows64 &&
               InPlaceFoldLayout<kCompactFusedRows64, 8U, true>::Bytes <= ubBytes) {
        // The dedicated entry assigns one complete tile to every active core.
        schMode = rowCount == blocks * kCompactFusedRows64 ? kFullCompactFold64Key : kInPlaceCompactFold64Key;
    } else if (fused && width == 8U && wideMul && maxRows >= 4U * kInPlaceFoldRows64 &&
               InPlaceFoldLayout<kInPlaceFoldRows64, 8U>::Bytes <= ubBytes) {
        schMode = rowCount >= 131072U ? kGroupedStreamFold64Key : kInPlaceStreamFold64Key;
        const uint32_t regularRows = (groups / blocks) * group;
        const uint32_t tailRows = regularRows - (groups * group - rowCount);
        const bool wider = InPlaceFoldLayout<kWideInPlaceFoldRows64, 8U>::Bytes <= ubBytes &&
            UseWiderFoldTile64(maxRows) && UseWiderFoldTile64(regularRows) && UseWiderFoldTile64(tailRows);
        tiling->ubFactor = wider ? kWideInPlaceFoldRows64 : kInPlaceFoldRows64;
    } else if (mode == kMulReduce && width == 8U && rowCount >= 131072U && wideMul) {
        schMode = kLargeFused64Key;
    } else if (fused && width == 32U && wideMul && maxRows >= 4U * kInPlaceMulRows256) {
        const uint32_t regularRows = (groups / blocks) * group;
        const uint32_t tailRows = regularRows - (groups * group - rowCount);
        const bool reusable = InPlaceMulLayout256<kReusedChildRows256>::FoldedBytes <= ubBytes &&
            UseReusedChildFold256(maxRows) && UseReusedChildFold256(regularRows) && UseReusedChildFold256(tailRows);
        schMode = reusable ? kPairedOutputFold256Key : kBankedFold256Key;
    } else if (mode == kMul && width == 16U && wideMul && rowCount > 384U * cores &&
               rowCount % kLargeSingleTileMul128Rows == 0U &&
               rowCount / kLargeSingleTileMul128Rows <= DivUp(4U * cores, 5U) &&
               InPlaceProduct128Layout<kLargeSingleTileMul128Rows>::Bytes <= ubBytes) {
        // Complete tiles can compute their row offsets without reading a tiling plan.
        schMode = kFullInPlaceProduct128Key;
        blocks = rowCount / kLargeSingleTileMul128Rows;
        tiling->ubFactor = kLargeSingleTileMul128Rows;
        tiling->schedule = 0U;
    } else if (sharedReduceBlocks != 0U) {
        schMode = kTwoTileSparseReduce64Key;
    } else if (fused && width == 16U && wideMul && UseInPlaceFoldTile128<kBatchedFoldRows128>(maxRows) &&
               InPlaceFoldLayout<kBatchedFoldRows128>::Bytes <= ubBytes) {
        schMode = kBatchedChildFold128Key;
    } else if (fused && width == 4U && wideMul && maxRows >= 2U * kInPlaceFusedRows32 &&
               InPlaceFoldLayout<kInPlaceFusedRows32, 4U>::Bytes <= ubBytes) {
        const uint32_t regularRows = (groups / blocks) * group;
        const uint32_t tailRows = regularRows - (groups * group - rowCount);
        const bool wider = InPlaceFoldLayout<kWideInPlaceFusedRows32, 4U>::Bytes <= ubBytes &&
            UseWiderFoldTile32(maxRows) && UseWiderFoldTile32(regularRows) && UseWiderFoldTile32(tailRows);
        schMode = wider ? kWideBankedFused32Key : kBankedFused32Key;
    } else if (mode == kMul && width == 4U && wideMul && maxRows >= 2U * kInPlaceMulRows32 &&
               InPlaceFoldLayout<kInPlaceMulRows32, 4U>::ProductBytes <= ubBytes) {
        schMode = kInPlaceMul32Key;
    }
    if (width == 8U && mode == kMul && wideMul && maxRows >= WideMulRows(width, false) &&
        InPlaceFoldLayout<kInPlaceProductRows64, 8U>::ProductBytes <= ubBytes) {
        const uint32_t regularRows = (groups / blocks) * group;
        const uint32_t tailRows = regularRows - (groups * group - rowCount);
        // Merge two tiles only when every core needs the second tile.
        const bool fitsSingleTile = tailRows > kInPlaceProductRows64 && maxRows <= kSingleTileProductRows64 &&
            SingleTileProduct64Layout::Bytes <= ubBytes;
        if (fitsSingleTile) {
            constexpr uint32_t tileGroup = kSingleTileProductRows64 / 4U;
            static_assert(tileGroup % kProduct64OutputGroupRows == 0U);
            const bool banked = group == tileGroup;
            // The coarse grouping proves every block fits. Balance the work at output DMA alignment.
            const uint32_t outputGroup = banked ? kProduct64OutputGroupRows : group;
            const uint32_t outputGroups = DivUp(rowCount, outputGroup);
            schMode = banked ? kAlignedBankedProduct64Key : kSingleTileProduct64Key;
            tiling->blockFactor = outputGroup;
            tiling->ubFactor = (outputGroups / blocks) * outputGroup;
            tiling->schedule = outputGroups % blocks;
        } else {
            tiling->ubFactor = kInPlaceProductRows64;
            tiling->schedule = kInPlaceProduct64Schedule;
        }
    }
    if (mode == kMulReduce && width == 8U && schMode == kGroupedStreamFold64Key &&
        tiling->ubFactor == kInPlaceFoldRows64 && blocks == 40U && group == 4U &&
        ubBytes >= FiveBlockFold64Layout::Bytes && platform.GetCurNpuArch() == NpuArch::DAV_2201) {
        constexpr uint32_t BaseMainRows = 6U * kInPlaceFoldRows64;
        constexpr uint32_t BaseRows = BaseMainRows + kInPlaceFoldRows64 / 2U;
        constexpr uint32_t CandidateRows =
            FiveBlockFold64Layout::MainBlocks * FiveBlockFold64Layout::MainRows + FiveBlockFold64Layout::TailRows;
        const uint32_t minRows = (groups / blocks) * group - (groups * group - rowCount);
        if (minRows > BaseMainRows && maxRows <= std::min(BaseRows, CandidateRows)) {
            schMode = kKeyMajorFold64Key;
        }
    }
    context->SetTilingKey(GET_TPL_TILING_KEY(schMode));
    context->SetBlockDim(blocks);
    return ge::GRAPH_SUCCESS;
}

struct Gf2PolyCompileInfo {};
static ge::graphStatus TilingParseForGf2Poly(gert::TilingParseContext*)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Gf2Poly).Tiling(Gf2PolyTilingFunc).TilingParse<Gf2PolyCompileInfo>(TilingParseForGf2Poly);
} // namespace optiling
