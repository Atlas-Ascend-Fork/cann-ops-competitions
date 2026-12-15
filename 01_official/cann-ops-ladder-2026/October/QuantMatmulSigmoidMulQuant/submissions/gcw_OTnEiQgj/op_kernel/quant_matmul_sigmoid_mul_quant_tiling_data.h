#ifndef _QUANTMATMULSIGMOIDMULQUANT_TILING_DATA_H_
#define _QUANTMATMULSIGMOIDMULQUANT_TILING_DATA_H_

#include <cstdint>

enum class QmsPanel : uint32_t {
    Direct = 0,
    RowMajorSlabs = 1,
    TransposedSlabs = 2,
    PairedRows = 3,
    Stationary = 4,
    Stream = 5,
    SplitK = 6,
    General = 7
};

static constexpr uint32_t QMS_MAX_CORES = 24U;

struct alignas(8) QuantMatmulSigmoidMulQuantTilingData {
    uint32_t m = 0;
    uint32_t k = 0;
    uint32_t n = 0;

    uint32_t aux0 = 0;

    uint32_t aux1 = 0;

    uint32_t aux2 = 0;
};

static_assert(sizeof(QuantMatmulSigmoidMulQuantTilingData) == 24, "TilingData must be 24 bytes");

#endif
