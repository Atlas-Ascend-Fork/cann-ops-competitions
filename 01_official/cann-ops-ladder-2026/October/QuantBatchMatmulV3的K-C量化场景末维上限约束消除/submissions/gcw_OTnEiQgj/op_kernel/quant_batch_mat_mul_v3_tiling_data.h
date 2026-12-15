#ifndef _QUANTBATCHMATMULV3_TILING_DATA_H_
#define _QUANTBATCHMATMULV3_TILING_DATA_H_

#include <cstdint>

namespace NsQuantBatchMatMulV3 {

constexpr uint32_t FallbackTileM = 32U;
constexpr uint32_t FallbackTileN = 64U;
constexpr uint32_t FallbackTileK = 512U;
constexpr uint32_t MaxSmallDim = 256U;
constexpr uint32_t MaxAicSlots = 24U;
constexpr uint32_t MaxAivSlots = 48U;

struct CoreTilingSlot {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t m16;
    uint32_t n16;
    uint32_t n32;
    uint32_t txFlags;
    uint32_t mParts;
    uint32_t nParts;
    uint32_t kParts;
    uint32_t kUnit;
    uint32_t baseK;
    uint32_t slabK;
    uint32_t tileM;
    uint32_t tileN;
    uint32_t nL1Slots;
    uint32_t preDepth;
    uint32_t rowStride;
    uint32_t slotStride;
    uint32_t aicRingStride;
    uint32_t usedAic;
    uint32_t outputRowGrain;
    uint32_t channelScaleCount;
    uint32_t tokenScaleCount;
    uint32_t x2PadBaseBytes;
    uint32_t x2PadSlotBytes;
    uint32_t useAtomic;
    uint32_t subMode;
    uint32_t nTiles;
    uint32_t tilesPerTask;
    uint32_t taskCount;
    uint32_t ringSlots;
};

static_assert(sizeof(CoreTilingSlot) == 128U, "CoreTilingSlot must be exactly 128B");

struct QuantBatchMatMulV3TilingData {

    CoreTilingSlot slots[MaxAicSlots + MaxAivSlots];
};

}

#endif
