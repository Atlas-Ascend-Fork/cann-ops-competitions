#ifndef CONV_TRANSPOSE2D_DATA_H
#define CONV_TRANSPOSE2D_DATA_H
#include <cstdint>

constexpr uint32_t kCubeSpatial = 128;
constexpr uint32_t kShiftTiny = 0x100;
constexpr uint32_t kShortRows = 0x101;
constexpr uint32_t kStride2F32 = 0x102;
constexpr uint32_t kStride1F16 = 0x103;
constexpr uint32_t kRowBand = 0x104;
constexpr uint32_t kLocalHorizontal = 0x106;
constexpr uint32_t kCompactBandPhases = 0x108;
constexpr uint32_t kChannelBlockStrideTwo = 0x109;
constexpr uint32_t kResidentSplitStream = 0x10b;
constexpr uint32_t kResidentSplitSlots = 8;
constexpr uint32_t kPhaseUbBytes = 160 * 1024;
constexpr uint32_t kTinyChannelLimit = 16;
constexpr uint32_t kCompactRowLanes = 32 / sizeof(float);
constexpr uint32_t kCompactRowChannels = 4;
constexpr uint32_t kCompactRowWeights = 144;
constexpr uint32_t kCompactBandRows = 5;

struct ConvTranspose2DPlan {
    int64_t batches, inChannels, outChannels, height, width, kh, kw;
    int64_t oh, ow, stride, pad, dilation, phases, tiles, tasks;
    uint32_t hasBias, smallRows, xLeft, cubeCores;
    uint16_t mTile, nTile, kTile, c1Chunk;
    uint16_t rowTile, numChunks, chunkSpan;
    uint8_t balancedRowTiles[2];
    uint32_t alignedPhase;
    uint32_t combinedFw;
    uint32_t packedPlane;
};

struct alignas(8) ConvTranspose2DTilingData {
    uint32_t tasks, packedPlane;
    uint16_t batches, inChannels, outChannels, height, width, kh, kw;
    uint16_t oh, ow, stride, dilation, phases, tiles;
    uint16_t smallRows, xLeft, cubeCores, mTile, nTile, kTile, c1Chunk;
    uint16_t rowTile, numChunks, chunkSpan, alignedPhase, combinedFw;
    int16_t pad;
    uint8_t hasBias, balancedRowTiles[2], reserved;
};
static_assert(sizeof(ConvTranspose2DTilingData) == 64, "expected one tiling cache line");
constexpr uint32_t kHalfShiftPositions = 64;
constexpr uint32_t kHalfShiftInputOffsets = 8 * kHalfShiftPositions;
constexpr uint32_t kHalfShiftRightOffsets = 2 * kHalfShiftPositions;
constexpr uint32_t kHalfShiftWeightOffsets = 8 * 9;
constexpr uint32_t kHalfShiftOutputOffsets = 4 * kHalfShiftPositions;

struct CompactHalfTilingData {
    ConvTranspose2DTilingData plan;
    uint32_t offsets[kHalfShiftInputOffsets + kHalfShiftRightOffsets + kHalfShiftWeightOffsets + kHalfShiftOutputOffsets];
};
static_assert(sizeof(CompactHalfTilingData) <= 4096, "compact shift offsets must fit tiling storage");
#endif
