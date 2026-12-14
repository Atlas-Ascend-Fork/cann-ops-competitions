/*!
 * \file quant_batch_mat_mul_v3_tiling_data.h
 * \brief Tiling data for QuantBatchMatMulV3.
 */

#ifndef _QUANTBATCHMATMULV3_TILING_DATA_H_
#define _QUANTBATCHMATMULV3_TILING_DATA_H_

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

struct alignas(8) QbmFastHeader {
    uint32_t m = 0;
    uint32_t n = 0;
    uint32_t k = 0;
    uint32_t scaleLen = 0;
    uint32_t usedCoreNum = 0;
    uint32_t singleCoreM = 0;
    uint32_t singleCoreN = 0;
    uint32_t singleCoreK = 0;
    uint32_t rawSplitKBase = 0;
    uint32_t rawSplitKExtra = 0;
    uint32_t rawSplitKFullWorkers = 0;
    uint32_t rawSplitKGrain = 0;
    uint32_t fastFlags = 0;
    uint32_t fastAux = 0;
};

static_assert(sizeof(QbmFastHeader) == 56, "QbmFastHeader must fit in one 64B cache line at +0x48");

struct alignas(8) QuantBatchMatMulV3TilingData {
    QbmFastHeader fast;
    int64_t totalNum = 0;
    int64_t blockFactor = 0;
    int64_t ubFactor = 0;
    int64_t m = 0;
    int64_t n = 0;
    int64_t k = 0;
    int64_t x1Dim0 = 0;
    int64_t x1Dim1 = 0;
    int64_t x2Dim0 = 0;
    int64_t x2Dim1 = 0;
    int64_t scaleLen = 0;
    int64_t transposeX1 = 0;
    int64_t transposeX2 = 0;
    int64_t nTileNum = 0;
    int64_t colTile = 0;
    uint64_t workspacePerCore = 0;
    TCubeTiling matmulTiling;
    // Zero selects the original uniform split. Nonzero fields describe
    // complete L1 K grains, with a separate final partial-grain worker.
    uint32_t rawSplitKBase = 0;
    uint32_t rawSplitKExtra = 0;
    uint32_t rawSplitKFullWorkers = 0;
    uint32_t rawSplitKGrain = 0;
};

static_assert(sizeof(QuantBatchMatMulV3TilingData) % 8 == 0,
    "QuantBatchMatMulV3TilingData must be 8-byte aligned");

#endif
