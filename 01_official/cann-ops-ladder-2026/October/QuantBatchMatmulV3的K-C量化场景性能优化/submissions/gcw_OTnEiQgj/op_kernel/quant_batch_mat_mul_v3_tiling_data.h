#ifndef QUANT_BATCH_MAT_MUL_V3_TILING_DATA_H
#define QUANT_BATCH_MAT_MUL_V3_TILING_DATA_H

#include <cstdint>

namespace NsQuantBatchMatMulV3 {

constexpr uint32_t TileM = 32;
constexpr uint32_t TileN = 64;
constexpr uint32_t TileK = 512;
constexpr uint32_t MaxN = 256;

struct CoreTilingSlot {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t m16;
    uint32_t n16;
    uint32_t n32;
    uint32_t mParts;
    uint32_t nParts;
    uint32_t kParts;
    uint32_t kUnit;
    uint32_t baseK;
    uint32_t slabK;
    uint32_t nL1Slots;
    uint32_t preDepth;
    uint32_t rowStride;
    uint32_t slotStride;
    uint32_t usedAic;
    uint32_t outputRowGrain;
    uint32_t channelScaleCount;
    uint32_t tokenScaleCount;
    uint32_t x2PadBaseBytes;
    uint32_t x2PadSlotBytes;
    uint32_t useAtomic;

    uint32_t nTiles;
    uint32_t tilesPerTask;
    uint32_t taskCount;
    uint32_t cubeCores;
    uint32_t mStrip;
    uint32_t pad[4];
};

struct QuantBatchMatMulV3TilingData {

    CoreTilingSlot slots[64];
};

}

#endif
