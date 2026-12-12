/*!
 * \file group_norm_silu_quant_tiling_data.h
 * \brief 56-byte host/device tiling ABI (opParaSize=64 -> 100% single 64B cache line!) for GroupNormSiluQuant v5.
 */
#ifndef GROUPNORMSILUQUANT_TILING_DATA_H
#define GROUPNORMSILUQUANT_TILING_DATA_H

#include <stdint.h>

constexpr uint16_t GNSQ_FLAG_SILU      = 1U << 0;
constexpr uint16_t GNSQ_FLAG_PER_CH_SC = 1U << 1;
constexpr uint16_t GNSQ_FLAG_POW2_M    = 1U << 2;
constexpr uint16_t GNSQ_FLAG_S_EQ_1    = 1U << 3;
constexpr uint16_t GNSQ_FLAG_FP32      = 1U << 4;
constexpr uint16_t GNSQ_FLAG_SMALL_S   = 1U << 5; // S % 8 == 0 && S < 64
constexpr uint16_t GNSQ_FLAG_ALIGNED_M = 1U << 6; // M % 64 == 0
constexpr uint16_t GNSQ_FLAG_PAD2D     = 1U << 7; // Key 4 fast 2D-pad resident path
constexpr uint16_t GNSQ_FLAG_POW2_G    = 1U << 8; // G is power of 2 -> 1-cycle bitmask modulo

struct GroupNormSiluQuantTilingData {
    uint64_t groupElements = 0;    // [0x00] M = Cpg * S
    uint64_t spatial = 0;          // [0x08] S = prod(dims[2..])
    uint64_t groupCount = 0;       // [0x10] NG = N * G
    uint64_t baseUnits = 0;        // [0x18] base units/core
    uint32_t groupsPerBatch = 0;   // [0x20] G
    uint32_t channelsPerGroup = 0; // [0x24] Cpg = C / G
    uint16_t usedCores = 1;        // [0x28] Active blockDim (<= 65535)
    uint16_t remUnits = 0;         // [0x2A] remainder units (< usedCores)
    uint16_t groupGran = 1;        // [0x2C] groupGran (<= 64)
    uint16_t tileElems = 64;       // [0x2E] Streaming tile OR padded S_al (<= 8192)
    uint16_t flags = 0;            // [0x30] GNSQ_FLAG_*
    uint16_t ubSize256 = 768;      // [0x32] Platform UB bytes >> 8 (exact to 256B, up to 16MB)
    float    epsilon = 1.0e-5f;    // [0x34] eps
};
static_assert(sizeof(GroupNormSiluQuantTilingData) == 56U, "TilingData must be 56B so opParaSize==64B (1 cache line)");
#endif
