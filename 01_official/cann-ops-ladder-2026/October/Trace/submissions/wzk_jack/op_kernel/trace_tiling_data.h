/*!
 * \file trace_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _TRACE_TILING_DATA_H_
#define _TRACE_TILING_DATA_H_

#include <cstdint>

// Runtime configuration for the original computation classes.
// The packed kernel entry decodes real input values into this same layout.
struct TraceTilingData {
    int64_t totalNum = 0;       // min(M, N)
    int64_t blockFactor = 1;    // diagonal elements per core
    int64_t diagonalStride = 0; // N + 1, in input elements
};
// FP32 bounded-prefix key uses packed as a 64-bit selection mask.
// Other keys use the following Host-to-Device ABI: all supported input dimensions are at most 16384,
// so L, blockFactor and N+1 each fit in 16 bits. No input shape is fixed.
// Bits 0..15: L; 16..31: blockFactor; 32..47: N+1; 48..63: reserved zero.
struct TracePackedTilingData {
    uint64_t packed = 0;
};
static_assert(sizeof(TracePackedTilingData) == 8, "Packed tiling ABI must be 8 bytes");
#endif
