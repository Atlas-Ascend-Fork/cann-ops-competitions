#ifndef CMG_TILING_DATA_H
#define CMG_TILING_DATA_H

#include <cstdint>
#include <cstddef>

enum class CmgReduction : uint32_t { Identity, Rows, Columns, All };

constexpr uint32_t ShortRowWidth = 512;
constexpr uint32_t ShortHalfRowGroup = 8;

struct ConfusionMulGradTilingData {
    uint32_t rows;
    uint32_t cols;
    uint64_t fastPack;
    uint32_t workers;
    uint32_t tileElements;
    uint32_t partialPitch;
    CmgReduction reduction;
    uint32_t columnWidth;
    uint32_t rowsPerTile;
    uint32_t cachedOutputRows;
    uint32_t bypassInputCache;
};

static_assert(offsetof(ConfusionMulGradTilingData, fastPack) == 8);

#endif
