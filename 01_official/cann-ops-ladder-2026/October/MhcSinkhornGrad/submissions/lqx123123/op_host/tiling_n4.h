#ifndef MSG_TILING_N4_H
#define MSG_TILING_N4_H

#include <algorithm>
#include <cstdint>
#include "../op_kernel/mhc_sinkhorn_grad_tiling_key.h"
#include "tiling_common.h"

namespace optiling {

// N=4 hardware alignment & UB capacities:
//   - 2 matrices * 4 floats = 32B aligned sumOut DMA for non-align_b32 kernels (grain = 2)
//   - Tiny direct-scalar micro-kernel (_5): 1 matrix = 16 FP32 scalar regs, 1 iteration (zero div loop)
//   - Fast P=8 kernel (_12): uses copy_gm_to_ubuf_align_b32 -> grain = 1 (no-shrink across active cores),
//     UB raw-norm staging [8704..14592) holds (14592 - 8704) / 512 / 2 = 5 full Sinkhorn iter pairs
//   - Small native kernel UB tile: 16 matrices
//   - Large SoA kernel UB tile: 304 matrices (192 KiB UB capacity)
constexpr uint32_t MSG_N4_GRAIN          = 2U;
constexpr uint32_t MSG_N4_TINY_CAP       = 1U;
constexpr uint32_t MSG_N4_TINY_MAX_ITERS = 1U;
constexpr uint32_t MSG_N4_FAST_MAX_ITERS = (14592U - 8704U) / 512U / 2U;
constexpr uint32_t MSG_N4_SMALL_CAP      = 16U;
constexpr uint32_t MSG_N4_LARGE_CAP      = 304U;

inline void ChooseMsgTilingN4(uint32_t T, uint32_t numIters, uint32_t coreLim,
                              uint64_t& tKey, uint32_t& usedCores, uint32_t& coreBase,
                              uint32_t& formerNum, uint32_t& tailBase, uint32_t& tileC,
                              uint32_t& launchDim)
{
    // Single-core single-iteration direct-scalar micro-kernel (_5): 1 matrix (16 FP32 regs) & numIters == 1
    if ((T <= MSG_N4_TINY_CAP) && (numIters == MSG_N4_TINY_MAX_ITERS)) {
        usedCores = 1U;
        coreBase = T;
        formerNum = 1U;
        tailBase = 0U;
        launchDim = std::min<uint32_t>(MSG_MIN_LAUNCH_DIM, coreLim);
        tileC = T;
        tKey = GET_TPL_TILING_KEY(MSG_TPL_N4_TINY);
        return;
    }

    const uint64_t touchedBytes = EstimateMsgTouchedBytes(T, numIters, 4U);
    const uint32_t maxTargetCores = SelectMaxActiveCores(touchedBytes, coreLim);

    // Local 512B L2-line-aligned (8 matrices * 64B = 512B) partition for Fast P=8 (_12):
    // Eliminates MTE3 512B write false sharing while keeping full P=8 lane utilization (leaves tiling_common.h untouched!)
    constexpr uint32_t kFastP8L2LineMats = 8U;
    const uint32_t fastL2Units = (T + kFastP8L2LineMats - 1U) / kFastP8L2LineMats;
    const bool useFastP8 = (fastL2Units <= maxTargetCores) && (numIters <= MSG_N4_FAST_MAX_ITERS) &&
                           ((static_cast<uint64_t>(T) * 16ULL) <= 65535ULL);
    if (useFastP8) {
        const uint32_t fullLines = T / kFastP8L2LineMats;
        const uint32_t remMats   = T % kFastP8L2LineMats;
        usedCores = fastL2Units;
        if (fullLines == 0U) {
            coreBase  = remMats;
            formerNum = 1U;
            tailBase  = 0U;
        } else {
            coreBase  = kFastP8L2LineMats;
            formerNum = fullLines;
            tailBase  = remMats;
        }
        const uint32_t alignedCores = (usedCores + 7U) & ~7U;
        launchDim = std::min<uint32_t>(coreLim, std::max<uint32_t>(MSG_MIN_LAUNCH_DIM, alignedCores));
        tKey = GET_TPL_TILING_KEY(MSG_TPL_N4_FAST);
        tileC = coreBase;
        return;
    }

    PartitionSamplesByGrain(T, MSG_N4_GRAIN, maxTargetCores, coreLim,
                            usedCores, coreBase, formerNum, tailBase, launchDim);

    const bool useSmall = (coreBase <= MSG_N4_SMALL_CAP);
    const uint32_t maxTileSamples = useSmall ? MSG_N4_SMALL_CAP : MSG_N4_LARGE_CAP;
    tKey = useSmall ? GET_TPL_TILING_KEY(MSG_TPL_N4_SMALL) : GET_TPL_TILING_KEY(MSG_TPL_N4_LARGE);
    tileC = std::min<uint32_t>(coreBase, maxTileSamples);
}

} // namespace optiling

#endif // MSG_TILING_N4_H
