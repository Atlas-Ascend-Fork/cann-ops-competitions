#ifndef MULTI_ADD_RMS_NORM_DYNAMIC_QUANT_TILING_DATA_H
#define MULTI_ADD_RMS_NORM_DYNAMIC_QUANT_TILING_DATA_H
#include <cstdint>
struct MultiAddRmsNormDynamicQuantTilingData {
    uint32_t rows = 0U;          // @0
    uint32_t hidden = 0U;        // @4
    uint32_t rowsPerCore = 0U;   // @8
    uint32_t tileLength = 0U;    // @12
    float invHidden = 0.0f;      // @16
    union {
        uint32_t meta = 0U;      // @20: [7:0] usedCores, [11:8] optMask, [12] cacheW, [13] cacheR, [23:16] batchRows, [31:24] l2BytesMB
        struct {
            uint32_t usedCores    : 8;
            uint32_t optionalMask : 4;
            uint32_t cacheWeights : 1;
            uint32_t cacheRow     : 1;
            uint32_t reservedBits : 2;
            uint32_t batchRows    : 8;
            uint32_t l2BytesMB    : 8;
        };
    };
    float epsilon = 1.0e-6f;     // @24
    float hiddenFloat = 1.0f;    // @28
};
#endif
