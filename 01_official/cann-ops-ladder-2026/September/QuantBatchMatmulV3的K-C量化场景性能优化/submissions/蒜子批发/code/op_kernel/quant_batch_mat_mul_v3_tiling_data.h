/*!
 * \file quant_batch_mat_mul_v3_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _QUANTBATCHMATMULV3_TILING_DATA_H_
#define _QUANTBATCHMATMULV3_TILING_DATA_H_

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

#pragma pack(push, 8)
struct alignas(8) QuantBatchMatMulV3TilingData {
    // Keep the first three fields for compatibility with the original scaffold.
    int64_t totalNum = 0;
    int64_t blockFactor = 0;
    int64_t ubFactor = 0;

    uint32_t m = 0;
    uint32_t n = 0;
    uint32_t k = 0;
    uint32_t tileM = 0;
    uint32_t tileN = 0;
    uint32_t tileCountM = 0;
    uint32_t tileCountN = 0;
    uint32_t tileCount = 0;
    uint32_t usedCoreNum = 0;
    uint32_t scaleIsScalar = 0;
    uint32_t vectorM = 0;
    uint32_t streamKMode = 0;
    uint32_t kSplitAlign = 256;
    uint32_t useDirectStreamK = 0;
    uint32_t atomicGroupCount = 1;
    uint64_t workspacePerCore = 0;

    TCubeTiling matmulTiling;
};
#pragma pack(pop)
#endif
