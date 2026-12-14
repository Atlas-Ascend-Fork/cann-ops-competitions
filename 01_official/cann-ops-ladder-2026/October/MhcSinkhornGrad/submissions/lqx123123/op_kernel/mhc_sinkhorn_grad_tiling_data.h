/*!
 * \file mhc_sinkhorn_grad_tiling_data.h
 * \brief Compact 24B tiling struct (fits in single 32B cache line with 8B tilingKey)
 */

#ifndef _MHCSINKHORNGRAD_TILING_DATA_H_
#define _MHCSINKHORNGRAD_TILING_DATA_H_

#include <cstdint>

struct MhcSinkhornGradTilingData {
    uint32_t tDim = 0U;         // Flattened batch count T (product of leading dimensions)
    uint32_t numIters = 0U;     // Sinkhorn iteration pairs K (normShape.dim(0) / 2)
    uint32_t coreBase = 0U;     // Samples per former core
    uint32_t formerNum = 0U;    // Number of former cores
    uint32_t meta = 1U;         // [0..7]: usedCores, [8..15]: nDim, [16..31]: tileSamples
    uint32_t tailBase = 0U;     // Samples per non-former active core (last core clamped to tDim)
    uint32_t pad0[122];         // Pad slot 0 to 512B (128 x uint32_t = 1 private 910B L2 cache line!)
    uint32_t replicas[63][128]; // Slots 1..63 at 512B stride (total 32 KiB: 1 private L2 line per AIV!)
};

inline uint32_t PackMsgMeta(uint32_t usedCores, uint32_t nDim, uint32_t tileSamples)
{
    return (usedCores & 0xFFU) | ((nDim & 0xFFU) << 8U) | ((tileSamples & 0xFFFFU) << 16U);
}

#endif
