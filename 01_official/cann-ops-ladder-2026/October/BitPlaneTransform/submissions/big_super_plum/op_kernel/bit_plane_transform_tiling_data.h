/*!
 * \file bit_plane_transform_tiling_data.h
 * \brief BitPlaneTransform tiling data struct
 */

#ifndef _BITPLANETRANSFORM_TILING_DATA_H_
#define _BITPLANETRANSFORM_TILING_DATA_H_

#include <cstdint>

struct BitPlaneTransformTilingData {
    uint32_t n = 0U;             // valid row count (1 .. 1<<20)
    uint32_t totalGroups = 0U;   // G = ceil(n / 32) (1 .. 32768)
    uint32_t groupsPerCore = 0U; // groups assigned to each core
    uint32_t packed = 0U;        // bits[7:0]=tilePV, bits[15:8]=c, bit[16]=isInverse
};
static_assert(sizeof(BitPlaneTransformTilingData) == 16U, "TilingData must be 16B");

struct BitPlaneTransformArgs {
    uint64_t descriptor;
};
static_assert(sizeof(BitPlaneTransformArgs) == 8U, "compact tiling descriptor");

// The 910B transpose permutation works at any whole 2-KiB extent. Avoid
// paying for an extra unit where using an even pitch is not bank-limited.
#if defined(__CCE_AICORE__)
__aicore__
#endif
static inline constexpr uint32_t BptOneShotPV(uint32_t c, bool inv, uint32_t pv)
{
    return (pv==2U || (pv==4U && (inv || c<=4U)) ||
        (pv==6U && (inv || c!=32U)) || (inv && (pv==10U || pv==14U || c==16U))) ? pv : (pv|1U);
}

static inline constexpr uint32_t PackBptInfo(uint32_t tilePV, uint32_t c, uint32_t isInverse)
{
    return (tilePV & 0xFFU) | ((c & 0xFFU) << 8U) | ((isInverse & 1U) << 16U);
}

#endif
