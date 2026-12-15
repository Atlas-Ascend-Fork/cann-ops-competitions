#include <algorithm>
#include <cstdint>
#include <cstring>
#include "register/op_def_registry.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/gf2k_mul_square_tiling_data.h"
#include "../op_kernel/gf2k_mul_square_tiling_key.h"

namespace optiling {

constexpr uint32_t kSquareRowBytes = 164U;
// Two input regions, one output region, and 17 words of vector scratch per row.
constexpr uint32_t kDenseSquareRowBytes = 3U * 16U + 17U * sizeof(uint32_t);
constexpr uint32_t kSingleDenseSquareRowBytes = kDenseSquareRowBytes - 16U;
constexpr uint32_t kDenseSquareFixedBytes = 1664U + 3U * kDenseSquareIoGapBytes;
constexpr uint32_t kDenseSquareMaxTileRows = 1984U;
constexpr uint32_t kWideMultiplyRowBytes = 204U + 64U * 9U;

static uint64_t BufferBytes(
    uint32_t tileRows, uint32_t fieldBits, bool square, bool compactMultiply, bool denseSquare)
{
    if (fieldBits == 8U) {
        return static_cast<uint64_t>(tileRows) * 11U;
    }
    if (square) {
        const uint32_t maskWords = denseSquare ? 384U :
            std::max(12U * tileRows % 256U, tileRows < 384U ? 384U - tileRows : 0U);
        return static_cast<uint64_t>(tileRows) * (denseSquare ? kDenseSquareRowBytes : kSquareRowBytes) +
            maskWords * sizeof(uint32_t) + 128U + (denseSquare ? 3U * kDenseSquareIoGapBytes : 0U);
    }
    return static_cast<uint64_t>(tileRows) *
        (compactMultiply ? kCompactMultiplyRowBytes : kWideMultiplyRowBytes) +
        (compactMultiply ? kCompactMultiplyFixedBytes : 0U);
}

static ge::graphStatus Gf2kMulSquareTilingFunc(gert::TilingContext* context)
{
    const auto* input = context->GetInputShape(0);
    const auto* other = context->GetInputShape(1);
    const auto* attributes = context->GetAttrs();
    if (input == nullptr || other == nullptr || attributes == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* field = attributes->GetAttrPointer<int64_t>(0);
    const auto* operation = attributes->GetAttrPointer<char>(1);
    if (field == nullptr || (*field != 8 && *field != 128)) {
        return ge::GRAPH_FAILED;
    }
    const bool square = operation != nullptr && std::strcmp(operation, "square") == 0;
    if (operation != nullptr && !square && std::strcmp(operation, "mul") != 0) {
        return ge::GRAPH_FAILED;
    }
    for (uint32_t index = 0; index < 2U; ++index) {
        const auto* description = context->GetInputDesc(index);
        if (description == nullptr || description->GetDataType() != ge::DT_UINT8) {
            return ge::GRAPH_FAILED;
        }
    }
    const auto& shape = input->GetStorageShape();
    const auto& otherShape = other->GetStorageShape();
    if (shape.GetDimNum() != 2U || otherShape.GetDimNum() != 2U ||
        shape.GetDim(0) < 1 || shape.GetDim(0) > (1LL << 20) ||
        shape.GetDim(1) != *field / 8 ||
        shape.GetDim(0) != otherShape.GetDim(0) ||
        shape.GetDim(1) != otherShape.GetDim(1)) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t rows = static_cast<uint32_t>(shape.GetDim(0));
    const uint32_t fieldBits = static_cast<uint32_t>(*field);
    if (fieldBits == 8U && rows <= kScalarByteRows) {
        auto* workspace = context->GetWorkspaceSizes(1U);
        auto* tiling = context->GetRawTilingData();
        if (tiling == nullptr || workspace == nullptr) {
            return ge::GRAPH_FAILED;
        }
        tiling->SetDataSize(0U);
        workspace[0] = 0U;
        const uint32_t mode = kScalarByteFirstMode + 2U * (rows - 1U) + static_cast<uint32_t>(square);
        context->SetBlockDim(1U);
        context->SetTilingKey(GET_TPL_TILING_KEY(mode));
        return ge::GRAPH_SUCCESS;
    }
    auto* platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    const uint32_t cores = platform.GetCoreNumAiv();
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    if (cores == 0U || ubBytes <= 8192U) {
        return ge::GRAPH_FAILED;
    }
    if (fieldBits == 128U && !square && rows <= kDenseSquareVectorRows) {
        const auto groups = rows;
        const uint32_t preferred = ChooseWeightedShortPlan(static_cast<uint32_t>(rows)).Blocks();
        auto* workspace = context->GetWorkspaceSizes(1U);
        if (workspace == nullptr) {
            return ge::GRAPH_FAILED;
        }
        workspace[0] = 0U;
        if (preferred <= cores && ubBytes >= kShortMultiplyArenaBytes) {
            auto* tiling = context->GetRawTilingData();
            if (tiling == nullptr) {
                return ge::GRAPH_FAILED;
            }
            tiling->SetDataSize(0U);
            context->SetBlockDim(preferred);
            context->SetTilingKey(GET_TPL_TILING_KEY(static_cast<uint64_t>(rows) + 7U));
        } else {
            auto* tiling = context->GetTilingData<Gf2kMulSquareTilingData>();
            if (tiling == nullptr) {
                return ge::GRAPH_FAILED;
            }
            *tiling = {};
            tiling->rowCount = rows;
            context->SetBlockDim(SmallMultiplyBlocks(groups, cores));
            context->SetTilingKey(GET_TPL_TILING_KEY(kShortMultiplyFallbackMode));
        }
        return ge::GRAPH_SUCCESS;
    }
    const uint32_t preferredWideBlocks = (rows + kWideSingleTileRows - 1U) / kWideSingleTileRows;
    const bool usePreferredWideTile = preferredWideBlocks >= (cores + 1U) / 2U &&
        preferredWideBlocks <= cores && kWideSingleTileArenaBytes<kWideSingleTileRows> + 8192U <= ubBytes;
    const uint32_t wideShortBlocks = rows / kWideShortTileRows;
    // Favor fewer dispatches when the larger single tile fits the UB and the grid.
    const bool useWideShortTile = !usePreferredWideTile && rows % kWideShortTileRows == 0U &&
        wideShortBlocks >= (cores + 1U) / 2U && wideShortBlocks <= cores &&
        kWideSingleTileArenaBytes<kWideShortTileRows> + 8192U <= ubBytes;
    if (fieldBits == 128U && !square && (usePreferredWideTile || useWideShortTile)) {
        auto* workspace = context->GetWorkspaceSizes(1U);
        if (workspace == nullptr) {
            return ge::GRAPH_FAILED;
        }
        const bool tail = !useWideShortTile && rows % kWideSingleTileRows != 0U;
        if (tail) {
            auto* tiling = context->GetTilingData<Gf2kMulSquareTilingData>();
            if (tiling == nullptr) {
                return ge::GRAPH_FAILED;
            }
            *tiling = {};
            tiling->rowCount = rows;
        } else {
            auto* tiling = context->GetRawTilingData();
            if (tiling == nullptr) {
                return ge::GRAPH_FAILED;
            }
            tiling->SetDataSize(0U);
        }
        workspace[0] = 0U;
        context->SetBlockDim(useWideShortTile ? wideShortBlocks : preferredWideBlocks);
        const uint32_t mode = useWideShortTile ? kWideShortTileMode :
            (tail ? kWideSingleTailMode : kWideSingleTileMode);
        context->SetTilingKey(GET_TPL_TILING_KEY(mode));
        return ge::GRAPH_SUCCESS;
    }
    const uint32_t uniformBlocks = rows / kByteSquareUniformRows;
    const uint32_t regionalBlocks = rows / kByteSquareRegionRows * kByteSquareRegionCores;
    const uint32_t minBlocks = (cores + 1U) / 2U;
    const bool gf8Square = fieldBits == 8U && square;
    const bool completeRegions = gf8Square && rows % kByteSquareRegionRows == 0U &&
        kByteSquareRegionArenaBytes + 4096U <= ubBytes;
    const uint32_t balancedBlocks = regionalBlocks + kByteSquareRegionExtraBlocks;
    const bool useBalancedRegion = completeRegions && balancedBlocks >= minBlocks &&
        balancedBlocks <= std::min(cores, 4U * kByteSquareRegionCores + kByteSquareRegionExtraBlocks);
    const bool useRegion = !useBalancedRegion && completeRegions &&
        regionalBlocks >= minBlocks && regionalBlocks <= cores;
    const bool useUniform = gf8Square && rows % kByteSquareUniformRows == 0U &&
        uniformBlocks >= minBlocks && uniformBlocks <= cores &&
        kByteSquareUniformArenaBytes + 8192U <= ubBytes;
    if (useRegion || useBalancedRegion || useUniform) {
        uint32_t tileRows = kByteSquareUniformRows;
        uint32_t blocks = uniformBlocks;
        uint32_t mode = kByteSquareUniformMode;
        if (useRegion) {
            tileRows = kByteSquareRegionRowsPerCore;
            blocks = regionalBlocks;
            mode = kByteSquareRegionMode;
        } else if (useBalancedRegion) {
            const uint32_t repeats = rows / kByteVectorBytes;
            blocks = balancedBlocks;
            tileRows = (repeats + blocks - 1U) / blocks * kByteVectorBytes;
            // Banked masks can use the same grid when each balanced span fits the compact arena.
            const bool useBankedRegion = tileRows <= kByteSquareUniformRows &&
                kByteSquareBankedRegionArenaBytes + 4096U <= ubBytes;
            mode = useBankedRegion ? kByteSquareBankedRegionMode : kByteSquareBalancedRegionMode;
        }
        auto* tiling = context->GetTilingData<Gf2kMulSquareTilingData>();
        auto* workspace = context->GetWorkspaceSizes(1U);
        if (tiling == nullptr || workspace == nullptr) {
            return ge::GRAPH_FAILED;
        }
        tiling->rowCount = rows;
        tiling->blockCount = blocks;
        tiling->ubFactor = tileRows;
        tiling->fieldBits = fieldBits;
        tiling->square = 1U;
        tiling->totalNum = rows;
        tiling->blockFactor = tileRows;
        workspace[0] = 0U;
        context->SetBlockDim(blocks);
        context->SetTilingKey(GET_TPL_TILING_KEY(mode));
        return ge::GRAPH_SUCCESS;
    }
    // A single full vector tile per core uses aligned copies in both directions.
    uint32_t alignedRows = square ? kAlignedByteSquareTileRows : kAlignedByteMultiplyTileRows;
    uint32_t alignedMode = square ? 75U : 78U;
    // Prefer wide single tiles when several cores can own useful work.
    // A short final tile can use the same entry if its copy is block-aligned.
    const uint32_t wideBlocks = (rows + kWideByteSquareTileRows - 1U) / kWideByteSquareTileRows;
    if (square && fieldBits == 8U && rows % 32U == 0U &&
        wideBlocks >= std::min(cores, 8U) && wideBlocks <= std::min(cores, 24U) &&
        (5U * (kWideByteSquareTileRows + kByteVectorBytes) + 10U * kByteVectorBytes) <= ubBytes) {
        alignedRows = kWideByteSquareTileRows;
        alignedMode = rows % kWideByteSquareTileRows == 0U ? 76U : 77U;
    }
    const uint32_t narrowBlocks = rows / kNarrowByteMultiplyRows;
    if (fieldBits == 8U && !square && rows % kNarrowByteMultiplyRows == 0U &&
        narrowBlocks >= 4U && narrowBlocks <= std::min(8U, cores)) {
        alignedRows = kNarrowByteMultiplyRows;
        alignedMode = kNarrowByteMultiplyMode;
    }
    const uint32_t mediumBlocks = rows / kAlignedByteMediumTileRows;
    if (fieldBits == 8U && !square && rows % kAlignedByteMediumTileRows == 0U &&
        mediumBlocks >= 8U && mediumBlocks <= std::min(20U, cores) &&
        kAlignedByteMultiplyArenaBytes<kAlignedByteMediumTileRows> <= ubBytes) {
        alignedRows = kAlignedByteMediumTileRows;
        alignedMode = kAlignedByteMediumMode;
    }
    const uint32_t alignedBlocks = (rows + alignedRows - 1U) / alignedRows;
    const uint32_t squareArena = alignedMode == 75U
        ? kPairedByteSquareArenaBytes<kAlignedByteSquareTileRows + kByteVectorBytes>
        : (5U * (kWideByteSquareTileRows + kByteVectorBytes) + 10U * kByteVectorBytes);
    const uint32_t multiplyArena = alignedMode == kAlignedByteMediumMode
        ? kAlignedByteMultiplyArenaBytes<kAlignedByteMediumTileRows>
        : (alignedMode == kNarrowByteMultiplyMode
            ? kAlignedByteMultiplyArenaBytes<kNarrowByteMultiplyRows>
            : kAlignedByteMultiplyArenaBytes<kAlignedByteMultiplyTileRows>);
    const uint32_t alignedArena = square ? squareArena : multiplyArena;
    // Cap the aligned dispatch so larger workloads can reuse each core's buffers.
    const uint32_t maxAlignedBlocks = square ? 24U : (alignedMode == kAlignedByteMediumMode ? 20U : 8U);
    if (fieldBits == 8U && (alignedMode == 77U || rows % alignedRows == 0U) &&
        alignedBlocks <= std::min(cores, maxAlignedBlocks) && alignedArena <= ubBytes) {
        auto* workspace = context->GetWorkspaceSizes(1);
        if (workspace == nullptr) {
            return ge::GRAPH_FAILED;
        }
        if (square) {
            auto* tiling = context->GetTilingData<Gf2kMulSquareTilingData>();
            if (tiling == nullptr) {
                return ge::GRAPH_FAILED;
            }
            tiling->rowCount = rows;
            tiling->blockCount = alignedBlocks;
            tiling->ubFactor = alignedRows;
            tiling->fieldBits = fieldBits;
            tiling->square = square;
            tiling->totalNum = rows;
            tiling->blockFactor = alignedRows;
        } else {
            auto* raw = context->GetRawTilingData();
            if (raw == nullptr) {
                return ge::GRAPH_FAILED;
            }
            raw->SetDataSize(0U);
        }
        workspace[0] = 0U;
        context->SetBlockDim(alignedBlocks);
        context->SetTilingKey(GET_TPL_TILING_KEY(alignedMode));
        return ge::GRAPH_SUCCESS;
    }
    const bool compactMultiply = fieldBits == 128U && !square && rows > kCompactMultiplyThresholdRows;
    const uint32_t rowAlignment = 256U / fieldBits;
    const uint32_t groups = (rows + rowAlignment - 1U) / rowAlignment;
    const uint32_t minimumTile = fieldBits == 8U ? 256U : 64U;
    const bool small = fieldBits == 128U && rows <= minimumTile;
    const bool compactSquare = small && square && rows <= kCompactSquareRows;
    // Below half a transpose tile, a few scalar batches avoid the full tile's
    // vector setup. Above it, one AIV avoids the startup of more scalar blocks.
    const bool vectorShortSquare = compactSquare && rows > kCompactSquareRows / 2U;
    uint32_t blocks = 1U;
    if (small) {
        if (compactSquare && !vectorShortSquare) {
            blocks = std::min(cores, (groups + 1U) / 2U);
        }
    } else {
        // Block count, chosen from the platform measurements (see
        // evidence/optimization_findings.md 12.6): the platform charges a fixed
        // dispatch cost per block on top of the device time, so the optimum is the
        // one that minimises device_time + dispatch * blocks.  The device time
        // falls with more blocks (less work and fewer tiles per block) until the
        // per block setup starts to dominate.
        if (fieldBits == 128U) {
            if (square) {
                const uint32_t rowsPerBlock = (256U * 1024U) / (fieldBits / 8U);
                const uint32_t memoryGroups = (rows + rowsPerBlock - 1U) / rowsPerBlock;
                const uint32_t activeFloor = std::min(24U, 12U + 6U * memoryGroups);
                const uint32_t pairedFloor = memoryGroups == 4U ? 22U : activeFloor;
                blocks = std::min(cores, std::max(pairedFloor, memoryGroups));
            } else {
                blocks = std::min(cores, std::max(24U, (rows + 4095U) / 4096U));
            }
        } else {
            if (square) {
                const uint32_t blockLimit = std::min(24U,
                    20U + 4U * (rows / (512U * 1024U)));
                blocks = std::min(cores, std::max(4U,
                    std::min(blockLimit, (rows + 4095U) / 4096U)));
            } else {
                const uint32_t rowsPerBlock = 13U * minimumTile;
                blocks = std::min(cores, std::max(4U, std::min(33U,
                    (rows + rowsPerBlock - 1U) / rowsPerBlock)));
            }
        }
        blocks = std::min(blocks, groups);
    }
    const bool directByteMultiply = fieldBits == 8U && !square &&
        rows >= kDirectByteMultiplyMinRows;
    constexpr uint64_t directByteReserve = 3072U;
    uint32_t directCapacity = 0U;
    if (directByteMultiply) {
        const uint64_t overhead = directByteReserve + kDirectByteMultiplyMaskBytes;
        if (ubBytes < overhead + kDirectByteMultiplyRowBytes * minimumTile) {
            return ge::GRAPH_FAILED;
        }
        directCapacity = static_cast<uint32_t>(std::min<uint64_t>(32512U,
            (ubBytes - overhead) / kDirectByteMultiplyRowBytes / minimumTile * minimumTile));
    }
    const uint32_t blockAlignment = fieldBits == 128U && square &&
        rows / blocks >= kDenseSquareAlignMinRowsPerBlock ? kDenseSquareVectorRows : rowAlignment;
    const uint32_t alignedGroups = (rows + blockAlignment - 1U) / blockAlignment;
    uint32_t coreRows = ((alignedGroups + blocks - 1U) / blocks) * blockAlignment;
    // The dense square arena goes with the
    // dense kernel layout, which the kernel selects for every GF(2^128)
    // square.  Both sides therefore always agree on the layout, and the
    // smaller arena leaves room for a taller tile.
    const bool denseSquare = fieldBits == 128U && square;
    const uint32_t squareRowBytes = denseSquare ? kDenseSquareRowBytes : kSquareRowBytes;
    const uint64_t bytesPerRow = fieldBits == 8U ? 11U :
        (square ? squareRowBytes : (compactMultiply ? kCompactMultiplyRowBytes : kWideMultiplyRowBytes));
    const uint64_t ubReserve = compactMultiply ? kMultiplyScratchReserveBytes - kCompactMultiplyPadWords * sizeof(uint32_t) : 8192U;
    const uint64_t fixedBytes = compactMultiply ? kCompactMultiplyFixedBytes :
        (fieldBits == 128U && square ? (denseSquare ? kDenseSquareFixedBytes : 1408U) : 0U);
    if (ubBytes <= ubReserve + fixedBytes) {
        return ge::GRAPH_FAILED;
    }
    uint32_t capacity = static_cast<uint32_t>(std::min<uint64_t>(
        (ubBytes - ubReserve - fixedBytes) / bytesPerRow / minimumTile * minimumTile,
        fieldBits == 8U ? 32768U : (denseSquare ? kDenseSquareMaxTileRows : 2048U)));
    if (directByteMultiply) {
        const uint64_t available = ubBytes - directByteReserve - kDirectByteMultiplyMaskBytes;
        const auto singleCapacity = static_cast<uint32_t>(std::min<uint64_t>(
            kByteMultiplySingleMaxRows,
            (available - 2U * kByteVectorBytes) / kByteMultiplySingleRowBytes / minimumTile * minimumTile));
        // Once a whole block fits the compact arena, a single transfer avoids
        // a second vector tile and a second store to global memory.
        if (coreRows >= kByteMultiplySingleMinRows && coreRows <= singleCapacity) {
            directCapacity = singleCapacity;
        }
        capacity = directCapacity;
    }
    if (fieldBits == 128U && square && capacity > 64U && capacity % 128U == 0U) {
        capacity -= 64U;
    }
    if (fieldBits == 8U && !directByteMultiply && capacity > 256U && capacity % 512U == 0U) {
        capacity -= 256U;
    }
    while (!directByteMultiply && capacity > minimumTile &&
           BufferBytes(capacity, fieldBits, square, compactMultiply, denseSquare) + ubReserve > ubBytes) {
        capacity -= minimumTile;
    }
    if (capacity < minimumTile) {
        return ge::GRAPH_FAILED;
    }
    if (fieldBits == 128U && !square) {
        capacity = std::min(capacity, 1792U);
    }
    bool singleDenseSquare = false;
    // Two tiles per core overlap the first writeback with the second tile's
    // calculation and avoid the extra launch cost of a larger grid.
    const bool canPairSquareTiles = denseSquare && blockAlignment == kDenseSquareVectorRows &&
        alignedGroups / blocks > capacity / kDenseSquareVectorRows && coreRows <= 2U * capacity &&
        blocks <= 256U;
    if (denseSquare && !small && coreRows > capacity && !canPairSquareTiles) {
        // A single input arena can hold the full range if it fits one tile per AIV.
        const uint32_t singleCapacity = static_cast<uint32_t>(std::min<uint64_t>(kDenseSquareMaxTileRows,
            (ubBytes - ubReserve - fixedBytes) / kSingleDenseSquareRowBytes /
                kDenseSquareVectorRows * kDenseSquareVectorRows));
        if (singleCapacity != 0U) {
            const uint32_t singleBlocks = std::max(blocks, (rows + singleCapacity - 1U) / singleCapacity);
            if (singleBlocks <= cores) {
                const uint32_t alignment = rows / singleBlocks >= kDenseSquareAlignMinRowsPerBlock
                    ? kDenseSquareVectorRows : rowAlignment;
                const uint32_t singleGroups = (rows + alignment - 1U) / alignment;
                const uint32_t singleCoreRows = ((singleGroups + singleBlocks - 1U) / singleBlocks) * alignment;
                if (singleCoreRows <= singleCapacity && singleBlocks <= singleGroups) {
                    singleDenseSquare = true;
                    blocks = singleBlocks;
                    coreRows = singleCoreRows;
                    capacity = singleCapacity;
                }
            }
        }
    }
    const uint32_t tiles = (coreRows + capacity - 1U) / capacity;
    // A fixed repeat layout pays for itself on long streams of full tiles.
    const bool streamingSquare = denseSquare && !singleDenseSquare && capacity >= kDenseSquareStreamingTileRows &&
        coreRows >= 4U * kDenseSquareStreamingTileRows;
    uint32_t tileRows =
        (coreRows + tiles * minimumTile - 1U) / (tiles * minimumTile) * minimumTile;
    if (streamingSquare) {
        tileRows = kDenseSquareStreamingTileRows;
    }
    if (fieldBits == 128U && square && tileRows % 128U == 0U && tileRows < capacity) {
        tileRows += 64U;
    }
    if (fieldBits == 8U && tileRows % 512U == 0U && tileRows < capacity) {
        tileRows += 256U;
    }
    const uint64_t tileBytes = singleDenseSquare
        ? static_cast<uint64_t>(tileRows) * kSingleDenseSquareRowBytes + kDenseSquareFixedBytes
        : BufferBytes(tileRows, fieldBits, square, compactMultiply, denseSquare);
    if (directByteMultiply ? tileRows > directCapacity : tileBytes + ubReserve > ubBytes) {
        return ge::GRAPH_FAILED;
    }
    if (small) {
        tileRows = square ? (compactSquare ? kCompactSquareRows : minimumTile) : coreRows;
    }
    auto* tiling = context->GetTilingData<Gf2kMulSquareTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (tiling == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (denseSquare && !singleDenseSquare && tiles == 2U &&
        blockAlignment == kDenseSquareVectorRows && alignedGroups / blocks > tileRows / kDenseSquareVectorRows &&
        blocks <= 256U) {
        // Every AIV owns two vector tiles. Encode the balanced partition so
        // the device can derive its span without dividing by the block count.
        auto* rawTiling = context->GetRawTilingData();
        auto* plan = context->GetTilingData<uint64_t>();
        if (rawTiling == nullptr || plan == nullptr) {
            return ge::GRAPH_FAILED;
        }
        *plan = static_cast<uint64_t>(rows) |
            (static_cast<uint64_t>(alignedGroups / blocks) << 32U) |
            (static_cast<uint64_t>(alignedGroups % blocks) << 48U) |
            (static_cast<uint64_t>(tileRows / kDenseSquareVectorRows) << 56U);
        rawTiling->SetDataSize(sizeof(*plan));
        workspace[0] = 0U;
        context->SetBlockDim(blocks);
        context->SetTilingKey(GET_TPL_TILING_KEY(kDenseSquarePairedTileMode));
        return ge::GRAPH_SUCCESS;
    }
    tiling->totalNum = static_cast<int64_t>(rows) * (fieldBits / 8U);
    tiling->blockFactor = coreRows;
    tiling->ubFactor = tileRows;
    tiling->rowCount = rows;
    tiling->blockCount = blocks;
    tiling->fieldBits = fieldBits;
    tiling->square = square ? 1U : 0U;
    workspace[0] = 0U;
    context->SetBlockDim(blocks);
    if (fieldBits == 8U) {
        uint32_t mode = square ? 74U : GF2KMULSQUARE_TPL_SCH_MODE_6;
        if (directByteMultiply && tiles >= 2U) {
            const uint32_t streamBlocks = (rows + kByteMulStreamCoreRows - 1U) / kByteMulStreamCoreRows;
            const uint64_t streamArena = kDirectByteMultiplyRowBytes * kByteMulStreamFirstRows +
                kDirectByteMultiplyMaskBytes + directByteReserve;
            if (streamArena <= ubBytes && streamBlocks >= blocks &&
                streamBlocks <= std::min(cores, blocks + 2U)) {
                tiling->blockCount = streamBlocks;
                tiling->blockFactor = kByteMulStreamCoreRows;
                tiling->ubFactor = kByteMulStreamFirstRows;
                context->SetBlockDim(streamBlocks);
                mode = kByteMulStreamMode;
            }
        }
        const uint32_t phasedBlocks = static_cast<uint32_t>(
            (uint64_t{rows} + kBytePhasedSpanRows - 1U) / kBytePhasedSpanRows);
        const bool phasedGrid = directByteMultiply && phasedBlocks <= blocks && phasedBlocks + 2U >= blocks;
        const bool fitsPhased = phasedGrid && tiles >= 2U && kBytePhasedSecondRows <= directCapacity &&
            kBytePhasedArenaBytes<kBytePhasedFirstRows, kBytePhasedSecondRows> + directByteReserve <= ubBytes;
        const uint32_t foldBlocks = (rows + kByteFoldSpanRows - 1U) / kByteFoldSpanRows;
        // The folded grid has its own workspace and competes with single-tile plans.
        const bool fitsFold = phasedGrid && foldBlocks > phasedBlocks &&
            foldBlocks <= std::min(cores, phasedBlocks + 2U) &&
            kByteFoldSecondRows <= directCapacity &&
            kBytePhasedArenaBytes<kByteFoldFirstRows, kByteFoldSecondRows> + directByteReserve <= ubBytes;
        if (fitsPhased || fitsFold) {
            const uint32_t parallelBlocks = (rows + kByteParallelSpanRows - 1U) / kByteParallelSpanRows;
            const bool useParallel = fitsPhased && parallelBlocks > phasedBlocks &&
                parallelBlocks <= std::min(cores, phasedBlocks + 2U) &&
                kBytePhasedArenaBytes<kByteParallelFirstRows, kByteParallelSecondRows> + directByteReserve <= ubBytes;
            const bool useFold = fitsFold && !useParallel;
            tiling->blockCount = useParallel ? parallelBlocks : phasedBlocks;
            tiling->blockFactor = useParallel ? kByteParallelSpanRows : kBytePhasedSpanRows;
            tiling->ubFactor = useParallel ? kByteParallelSecondRows : kBytePhasedSecondRows;
            if (useFold) {
                tiling->blockCount = foldBlocks;
                tiling->blockFactor = kByteFoldSpanRows;
                tiling->ubFactor = kByteFoldSecondRows;
            }
            context->SetBlockDim(tiling->blockCount);
            mode = useParallel ? kByteParallelMode : kBytePhasedMode;
            if (mode == kBytePhasedMode && rows % kBytePhasedSpanRows == 0U) {
                mode = kBytePhasedFullSpanMode;
            }
            if (useFold) {
                const uint32_t remainder = rows % kByteFoldSpanRows;
                const uint32_t rounded = (remainder + kByteVectorBytes - 1U) / kByteVectorBytes * kByteVectorBytes;
                const uint64_t compactArena = kByteMultiplySingleRowBytes * rounded +
                    2U * kByteVectorBytes + kByteRawBroadcastMaskBytes + directByteReserve;
                const bool fitsCompactTail = remainder >= kByteMultiplySingleMinRows &&
                    rounded <= kByteMultiplySingleMaxRows && compactArena <= ubBytes;
                mode = fitsCompactTail ? kByteCompactTailFoldMode : kByteFoldMode;
            }
            if (useParallel || useFold) {
                // Only the tail block reads rowCount. Full blocks derive their spans from the block index.
                auto* raw = context->GetRawTilingData();
                if (raw == nullptr) {
                    return ge::GRAPH_FAILED;
                }
                raw->SetDataSize(sizeof(tiling->rowCount));
            }
        }
        context->SetTilingKey(GET_TPL_TILING_KEY(mode));
    } else {
        if (small) {
            uint32_t mode = GF2KMULSQUARE_TPL_SCH_MODE_7;
            if (compactSquare) {
                mode = vectorShortSquare ? kShortSquareVectorMode : 79U;
            }
            context->SetTilingKey(GET_TPL_TILING_KEY(mode));
        } else if (singleDenseSquare) {
            context->SetTilingKey(GET_TPL_TILING_KEY(kDenseSquareSingleTileMode));
        } else if (denseSquare && coreRows <= tileRows && blocks <= 256U) {
            // All work assigned to each AIV fits one tile. Prefer complete vector
            // groups when the same grid and UB capacity can hold them.
            auto* rawTiling = context->GetRawTilingData();
            if (rawTiling == nullptr) {
                return ge::GRAPH_FAILED;
            }
            auto* compact = context->GetTilingData<DenseSquareCompactTilingData>();
            if (compact == nullptr) {
                return ge::GRAPH_FAILED;
            }
            const uint32_t vectorGroups = (rows + kDenseSquareVectorRows - 1U) / kDenseSquareVectorRows;
            const bool useVectorGroups = vectorGroups >= blocks &&
                (vectorGroups + blocks - 1U) / blocks * kDenseSquareVectorRows <= tileRows;
            const uint32_t alignment = useVectorGroups ? kDenseSquareVectorRows : blockAlignment;
            const uint32_t groups = (rows + alignment - 1U) / alignment;
            const auto baseRows = static_cast<uint16_t>((groups / blocks) * alignment);
            const auto extraBlocks = static_cast<uint8_t>(groups % blocks);
            const auto tileAndAlignment = static_cast<uint8_t>(
                tileRows / kDenseSquareVectorRows |
                (alignment == kDenseSquareVectorRows ? kDenseSquareCompactVectorAlignment : 0U));
            *compact = {rows, baseRows, extraBlocks, tileAndAlignment};
            rawTiling->SetDataSize(sizeof(*compact));
            context->SetTilingKey(GET_TPL_TILING_KEY(kDenseSquareCompactTilingMode));
        } else {
            context->SetTilingKey(square ? GET_TPL_TILING_KEY(streamingSquare ? 3U : 73U)
                                        : GET_TPL_TILING_KEY(compactMultiply ? 80U : GF2KMULSQUARE_TPL_SCH_MODE_2));
        }
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForGf2kMulSquare(
    [[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct Gf2kMulSquareCompileInfo {};

IMPL_OP_OPTILING(Gf2kMulSquare)
    .Tiling(Gf2kMulSquareTilingFunc)
    .TilingParse<Gf2kMulSquareCompileInfo>(TilingParseForGf2kMulSquare);

}
