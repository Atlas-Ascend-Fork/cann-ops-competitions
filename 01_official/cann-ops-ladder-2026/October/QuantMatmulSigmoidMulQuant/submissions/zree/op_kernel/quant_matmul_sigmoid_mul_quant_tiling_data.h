#ifndef QUANT_MATMUL_SIGMOID_MUL_QUANT_TILING_DATA_H
#define QUANT_MATMUL_SIGMOID_MUL_QUANT_TILING_DATA_H
#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

// Bound the scalar fallback by total exact INT32 multiply-accumulate terms.
constexpr uint32_t QUANT_MATMUL_TINY_MACS = 512;
// One output lane per exact INT32 dot product, with a short INT8 K block.
constexpr uint32_t QUANT_MATMUL_VECTOR_DOT_ELEMENTS = 512;
constexpr uint32_t QUANT_MATMUL_VECTOR_DOT_K = 32;
constexpr uint32_t QUANT_MATMUL_VECTOR_DOT_BASE_UB = 19 * QUANT_MATMUL_TINY_MACS + 8192;
// CANN 9 arch2201 basic_api/impl/utils/kernel_utils_constants.h:127-130 reserves
// the top 8 KiB at TMP_UB_OFFSET; Select uses it for its temporary buffer.
constexpr uint32_t QUANT_MATMUL_API_UB_RESERVE = 8192;
// Global max gather needs up to 40 workers * 32 floats * 4B = 5120B; mask <= 512B.
constexpr uint32_t QUANT_MATMUL_REDUCE_BYTES = 6144;
constexpr uint32_t QUANT_MATMUL_RING_SLOTS = 4;
constexpr uint32_t QUANT_MATMUL_VEC_TILE_SMALL = 1024;
constexpr uint32_t QUANT_MATMUL_VEC_TILE = 2048;
constexpr uint32_t QUANT_MATMUL_VEC_TILE_MID = 3072;
constexpr uint32_t QUANT_MATMUL_VEC_TILE_LARGE = 4096;
constexpr uint32_t QUANT_MATMUL_VEC_TILE_SPILL = 8192;
// 3 x 256B bank-group stagger padding between bufI_, bufF_, bufG_, bufU_.
constexpr uint32_t QUANT_MATMUL_UB_STAGGER = 768;
// Fixed 1024-half (2 KiB) max accumulator aliased inside bufReduce_ during Pass 1.
constexpr uint32_t QUANT_MATMUL_MAX_HALFS = 1024;

struct SmallTilingHdr {
    uint32_t m, n, k, transposeX1, transposeX2;
    uint32_t uPitch, slotElements, partitionMode;
};

struct QuantMatmulSigmoidMulQuantTilingData {
    SmallTilingHdr small;
    uint32_t m, n, k, transposeX1, transposeX2;
    uint32_t cores, tileM, tileN;
    uint64_t elements, activationOffset, maximaOffset;
    uint32_t slotStride, slotElements, uPitch, splitK;
    uint32_t vectorTile, localHalfElements, vectorWorkers;
    uint32_t partitionMode, stripM, kChunk;
};
static_assert(sizeof(QuantMatmulSigmoidMulQuantTilingData) == 128, "TilingData must be 128B (4x32B)");
#endif
