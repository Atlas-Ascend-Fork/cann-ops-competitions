/*!
 * \file batch_norm3_d_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _BATCHNORM3D_TILING_DATA_H_
#define _BATCHNORM3D_TILING_DATA_H_

#include <cstdint>

struct BatchNorm3DTilingData {
    // N, C and D*H*W fit uint32_t under the validated public shape bounds.
    // Keep the hot fields in the first 32B of the tiling buffer.
    uint32_t batch = 0;
    uint32_t channels = 0;
    uint32_t spatial = 0;
    uint32_t blockDim = 0;
    float epsilon = 0.0F;
    float invReductionElements = 0.0F;
    uint64_t totalElements = 0;
    uint64_t reductionElements = 0;
    uint32_t tileElements = 0;
    uint32_t scheduleMode = 0;
};
#endif
