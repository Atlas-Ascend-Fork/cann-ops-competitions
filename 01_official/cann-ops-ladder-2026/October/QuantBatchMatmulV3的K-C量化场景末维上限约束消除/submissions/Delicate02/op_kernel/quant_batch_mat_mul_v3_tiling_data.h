/*!
 * \file quant_batch_mat_mul_v3_tiling_data.h
 * \brief Tiling data for QuantBatchMatMulV3.
 */

#ifndef _QUANTBATCHMATMULV3_TILING_DATA_H_
#define _QUANTBATCHMATMULV3_TILING_DATA_H_

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

struct alignas(8) QuantBatchMatMulV3TilingData {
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
	union {
		int64_t colTile = 0;
		uint64_t inputL2BypassOffset;
	};
	uint64_t workspacePerCore = 0;
	TCubeTiling matmulTiling;
};

static_assert(sizeof(QuantBatchMatMulV3TilingData) % 8 == 0,
	"QuantBatchMatMulV3TilingData must be 8-byte aligned");

#endif
