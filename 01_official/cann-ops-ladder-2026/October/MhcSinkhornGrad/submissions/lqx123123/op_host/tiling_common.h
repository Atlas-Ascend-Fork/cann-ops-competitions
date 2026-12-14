/*!
 * \file tiling_common.h
 * \brief Unified hardware-law multi-core partitioning for MhcSinkhornGrad
 */

#ifndef MSG_TILING_COMMON_H
#define MSG_TILING_COMMON_H

#include <algorithm>
#include <cstdint>

namespace optiling {

// L2 subcluster & multi-descriptor dispatch thresholds (in physical touched GM bytes):
//   <= 32 KiB: single 8-AIV L2 subcluster (amortizes per-cluster launch overhead)
//   <= 256 KiB: dual 8-AIV L2 subclusters (avoids >=32-AIV multi-descriptor dispatch tax on short kernels)
//   > 256 KiB: full chip AIV parallelism
constexpr uint64_t MSG_SINGLE_CLUSTER_BYTES = 32ULL * 1024ULL;
constexpr uint64_t MSG_DUAL_CLUSTER_BYTES   = 256ULL * 1024ULL;
constexpr uint32_t MSG_MIN_LAUNCH_DIM       = 8U;

inline uint64_t EstimateMsgTouchedBytes(uint32_t T, uint32_t numIters, uint32_t nDim)
{
    const uint64_t n2 = static_cast<uint64_t>(nDim) * static_cast<uint64_t>(nDim);
    const uint64_t steps = 2ULL * static_cast<uint64_t>(numIters);
    const uint64_t totalFloats = static_cast<uint64_t>(T) * (2ULL * n2 + steps * (n2 + static_cast<uint64_t>(nDim)));
    return totalFloats * sizeof(float);
}

inline uint32_t SelectMaxActiveCores(uint64_t touchedBytes, uint32_t coreLim)
{
    if (touchedBytes <= MSG_SINGLE_CLUSTER_BYTES) {
        return std::min<uint32_t>(coreLim, 8U);
    }
    if (touchedBytes <= MSG_DUAL_CLUSTER_BYTES) {
        return std::min<uint32_t>(coreLim, 16U);
    }
    return coreLim;
}

inline void PartitionSamplesByGrain(uint32_t T, uint32_t grain, uint32_t maxTargetCores, uint32_t coreLim,
                                    uint32_t& usedCores, uint32_t& coreBase, uint32_t& formerNum,
                                    uint32_t& tailBase, uint32_t& launchDim)
{
    if (T <= grain) {
        usedCores = 1U;
        coreBase = T;
        formerNum = 1U;
        tailBase = 0U;
        launchDim = std::min<uint32_t>(MSG_MIN_LAUNCH_DIM, coreLim);
        return;
    }

    const uint32_t totalUnits = (T + grain - 1U) / grain;
    const uint32_t targetCap = std::max<uint32_t>(1U, std::min<uint32_t>(totalUnits, maxTargetCores));
    const uint32_t maxUnitsPerCore = (totalUnits + targetCap - 1U) / targetCap;
    usedCores = std::max<uint32_t>(1U, std::min<uint32_t>(targetCap, (totalUnits + maxUnitsPerCore - 1U) / maxUnitsPerCore));

    const uint32_t q = totalUnits / usedCores;
    const uint32_t r = totalUnits % usedCores;
    coreBase = (r > 0U) ? ((q + 1U) * grain) : (q * grain);
    formerNum = (r > 0U) ? r : usedCores;
    tailBase = q * grain;
    const uint32_t alignedCores = (usedCores + 7U) & ~7U;
    launchDim = std::min<uint32_t>(coreLim, std::max<uint32_t>(MSG_MIN_LAUNCH_DIM, alignedCores));
}

} // namespace optiling

#endif // MSG_TILING_COMMON_H
