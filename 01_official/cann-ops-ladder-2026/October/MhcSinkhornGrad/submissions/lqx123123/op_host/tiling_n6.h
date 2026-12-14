#ifndef MSG_TILING_N6_H
#define MSG_TILING_N6_H

#include <algorithm>
#include <cstdint>
#include "../op_kernel/mhc_sinkhorn_grad_tiling_key.h"
#include "tiling_common.h"

namespace optiling {

// N=6 hardware alignment & UB capacities:
//   - Single-cluster 1-matrix-per-AIV micro-kernel (_6): <= 32 KiB touched, T <= single 8-AIV subcluster,
//     and numIters <= 4 (<= 8 IEEE-754 divisions); DataCopyPad loads [6, 6] directly into 1 256B [6, 8] reg
//   - Half-Vnchw 8-matrix 5-rep SoA8 direct-div micro-kernel (_9): coreBase <= 8 (fits in half a 16-row
//     vnchwconv tile -> 5 vector reps instead of 9, zero wasted half), numIters <= 4 (<= 7 IEEE-754 divs),
//     and 32B-aligned 2D bulk DMA stride fitting in uint16_t
//   - Minimal 32B DMA alignment quantum for N=6 float32: lcm(32B, 6*4B) / 24B = 4 samples
//   - Small Padded-Row / SoA16 UB tile (_3): 16 matrices
//   - Large Dual-Scratch SoA [6, 6, P] UB tile (_4): 128 matrices (P in {32, 64, 128}, <= 184,576 B UB)
constexpr uint32_t MSG_N6_TINY_MAX_ITERS     = 4U;
constexpr uint32_t MSG_N6_DMA_GRAIN          = 4U;
constexpr uint32_t MSG_N6_EXTRA_CAP          = 8U;
constexpr uint32_t MSG_N6_SMALL_CAP          = 16U;
constexpr uint32_t MSG_N6_LARGE_CAP          = 128U;
// Precision safety bound for no-CLAMP_SPLIT _10 (2 * 20 = 40 half-steps, aligned with msg_n6.h:1780/2298)
constexpr uint32_t MSG_N6_NO_CLAMP_MAX_ITERS = 20U;

inline void ChooseMsgTilingN6(uint32_t T, uint32_t numIters, uint32_t coreLim,
                              uint64_t& tKey, uint32_t& usedCores, uint32_t& coreBase,
                              uint32_t& formerNum, uint32_t& tailBase, uint32_t& tileC,
                              uint32_t& launchDim)
{
    const uint64_t touchedBytes = EstimateMsgTouchedBytes(T, numIters, 6U);
    const uint32_t singleClusterCap = std::min<uint32_t>(MSG_MIN_LAUNCH_DIM, coreLim);
    if ((touchedBytes <= MSG_SINGLE_CLUSTER_BYTES) && (T <= singleClusterCap) &&
        (numIters <= MSG_N6_TINY_MAX_ITERS)) {
        usedCores = T;
        coreBase = 1U;
        formerNum = T;
        tailBase = 0U;
        launchDim = singleClusterCap;
        tileC = 1U;
        tKey = GET_TPL_TILING_KEY(MSG_TPL_N6_TINY);
        return;
    }

    const uint32_t maxTargetCores = SelectMaxActiveCores(touchedBytes, coreLim);
    PartitionSamplesByGrain(T, MSG_N6_DMA_GRAIN, maxTargetCores, coreLim,
                            usedCores, coreBase, formerNum, tailBase, launchDim);

    const bool canExtraSoa8 = (coreBase <= MSG_N6_EXTRA_CAP) && (numIters <= MSG_N6_TINY_MAX_ITERS) &&
                              ((T & 3U) == 0U) && ((coreBase & 3U) == 0U) && ((tailBase & 3U) == 0U) &&
                              ((((T - tailBase) >> 2U) * 18U) <= 65535U);
    if (canExtraSoa8) {
        tKey = GET_TPL_TILING_KEY(MSG_TPL_N6_EXTRA);
        tileC = coreBase;
        return;
    }

    const bool useSmall = (coreBase <= MSG_N6_SMALL_CAP);
    if (useSmall) {
        tKey = GET_TPL_TILING_KEY(MSG_TPL_N6_SMALL);
        tileC = coreBase;
        return;
    }
    const bool useP64Inline = (coreBase > 32U) && (coreBase <= 64U) && (numIters <= MSG_N6_NO_CLAMP_MAX_ITERS);
    tKey = useP64Inline ? GET_TPL_TILING_KEY(MSG_TPL_N6_P64) : GET_TPL_TILING_KEY(MSG_TPL_N6_LARGE);
    tileC = std::min<uint32_t>(coreBase, MSG_N6_LARGE_CAP);
}

} // namespace optiling

#endif // MSG_TILING_N6_H
