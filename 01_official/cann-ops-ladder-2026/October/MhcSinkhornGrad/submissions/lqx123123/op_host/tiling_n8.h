#ifndef MSG_TILING_N8_H
#define MSG_TILING_N8_H

#include <algorithm>
#include <cstdint>
#include "../op_kernel/mhc_sinkhorn_grad_tiling_key.h"
#include "tiling_common.h"

namespace optiling {

// N=8 hardware alignment & UB capacities:
//   - Single matrix normOut (256B) and sumOut (32B) are naturally 32B-aligned (grain = 1)
//   - Tiny 1..2-matrix-per-AIV micro-kernel (_7): single 8-AIV subcluster (T <= 16) & numIters <= 2
//     (avoids dual-subcluster +16.6% dispatch tax on 910B4 while keeping <1 KiB cold I-Cache)
//   - Standard AoS UB tile: 64 matrices; Zero-Conflict Rotation-2 Arena AoS UB tile: 96 matrices (192 KiB UB)
constexpr uint32_t MSG_N8_GRAIN            = 1U;
constexpr uint32_t MSG_N8_TINY_MAX_CORES   = 8U;
constexpr uint32_t MSG_N8_TINY_MAX_PER_AIV = 2U;
constexpr uint32_t MSG_N8_TINY_MAX_ITERS   = 2U;
constexpr uint32_t MSG_N8_STD_CAP          = 64U;
constexpr uint32_t MSG_N8_LARGE_CAP        = 96U;

inline void ChooseMsgTilingN8(uint32_t T, uint32_t numIters, uint32_t coreLim,
                              uint64_t& tKey, uint32_t& usedCores, uint32_t& coreBase,
                              uint32_t& formerNum, uint32_t& tailBase, uint32_t& tileC,
                              uint32_t& launchDim)
{
    const uint32_t tinyCoreCap = std::min<uint32_t>(MSG_N8_TINY_MAX_CORES, coreLim);
    if ((T <= tinyCoreCap * MSG_N8_TINY_MAX_PER_AIV) && (numIters <= MSG_N8_TINY_MAX_ITERS)) {
        usedCores = 1U;
        coreBase = T;
        formerNum = 1U;
        tailBase = 0U;
        launchDim = std::min<uint32_t>(coreLim, MSG_MIN_LAUNCH_DIM);
        tileC = T;
        tKey = GET_TPL_TILING_KEY(MSG_TPL_N8_TINY);
        return;
    }

    const uint64_t touchedBytes = EstimateMsgTouchedBytes(T, numIters, 8U);
    const uint32_t maxTargetCores = SelectMaxActiveCores(touchedBytes, coreLim);

    // Local no-shrink partition for _11 (MSG_TPL_N8_ROT2D): keeps all 40 AIVs active (e.g. 16x7 + 24x6 on T=256)
    // with forward blk so early-starting cores take 7 mats and late-starting tail cores take 6 mats (hides B4 L1I staircase!).
    // Leaves tiling_common.h (#06 WR) untouched! UB raw-norm staging [100608..182528) holds 81920B / 2048B / 2 = 20 iter pairs.
    constexpr uint32_t MSG_N8_ROT2D_MAX_ITERS = 81920U / 2048U / 2U;
    const uint32_t rotCores = std::max<uint32_t>(1U, std::min<uint32_t>(T, maxTargetCores));
    const uint32_t rotCoreBase = (T + rotCores - 1U) / rotCores;
    const bool okRot2d = (numIters > MSG_N8_TINY_MAX_ITERS) &&
                         (rotCoreBase <= MSG_N8_TINY_MAX_CORES) && (numIters <= MSG_N8_ROT2D_MAX_ITERS) &&
                         ((static_cast<uint64_t>(T) * 8ULL) <= 65535ULL);
    if (okRot2d) {
        const uint32_t q = T / rotCores;
        const uint32_t r = T % rotCores;
        usedCores = rotCores;
        coreBase  = (r > 0U) ? (q + 1U) : q;
        formerNum = (r > 0U) ? r : rotCores;
        tailBase  = q;
        const uint32_t alignedCores = (usedCores + 7U) & ~7U;
        launchDim = std::min<uint32_t>(coreLim, std::max<uint32_t>(MSG_MIN_LAUNCH_DIM, alignedCores));
        tKey = GET_TPL_TILING_KEY(MSG_TPL_N8_ROT2D);
        tileC = coreBase;
        return;
    }

    PartitionSamplesByGrain(T, MSG_N8_GRAIN, maxTargetCores, coreLim,
                            usedCores, coreBase, formerNum, tailBase, launchDim);

    if ((numIters > MSG_N8_TINY_MAX_ITERS) &&
        (coreBase > MSG_N8_TINY_MAX_CORES) && (coreBase <= MSG_N8_STD_CAP)) {
        tKey = GET_TPL_TILING_KEY(MSG_TPL_N8_FAST);
        tileC = coreBase;
        return;
    }

    tKey = GET_TPL_TILING_KEY(MSG_TPL_N8);
    if (coreBase <= MSG_N8_STD_CAP) {
        tileC = coreBase;
    } else {
        const uint32_t nTiles = (coreBase + MSG_N8_LARGE_CAP - 1U) / MSG_N8_LARGE_CAP;
        tileC = std::min<uint32_t>((coreBase + nTiles - 1U) / nTiles, MSG_N8_LARGE_CAP);
    }
}

} // namespace optiling

#endif // MSG_TILING_N8_H
