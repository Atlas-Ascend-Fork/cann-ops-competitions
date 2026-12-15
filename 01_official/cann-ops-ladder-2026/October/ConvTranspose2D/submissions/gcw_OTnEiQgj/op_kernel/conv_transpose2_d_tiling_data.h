#ifndef _CONVTRANSPOSE2D_TILING_DATA_H_
#define _CONVTRANSPOSE2D_TILING_DATA_H_

#include <cstdint>

struct ConvTranspose2DTilingData {
    uint32_t N = 1;
    uint32_t C_in = 1;
    uint32_t H_in = 1;
    uint32_t W_in = 1;
    uint32_t C_out = 1;
    uint32_t kH = 1;
    uint32_t kW = 1;
    uint32_t H_out = 1;
    uint32_t W_out = 1;
    uint32_t stride = 1;
    uint32_t padding = 0;
    uint32_t output_padding = 0;
    uint32_t dilation = 1;
    uint32_t hasBias = 0;
    uint32_t isFp16 = 0;
    uint32_t activeCores = 1;
    uint32_t evenCoreOnly = 0;
    uint32_t coChunk = 1;
    uint32_t numCoBlocks = 1;
    uint32_t usedAic = 1;
    uint32_t numCoGroups = 1;
    uint32_t numHStrips = 1;
    uint32_t maxCoSub = 1;
    uint32_t ihStep = 1;
    uint32_t bK = 16;
    uint32_t wsWBytes = 0;
    uint32_t wsXBytes = 0;
    uint32_t wsOutSlotFloats = 0;
    uint32_t aux0 = 0;
    uint32_t aux1 = 0;
    uint32_t aux2 = 0;
    uint32_t aux3 = 0;
};

#endif
