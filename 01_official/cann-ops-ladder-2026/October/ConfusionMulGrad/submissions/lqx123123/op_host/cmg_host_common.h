#ifndef CMG_HOST_COMMON_H
#define CMG_HOST_COMMON_H

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include "register/op_def_registry.h"
#include "../op_kernel/confusion_mul_grad_tiling_data.h"
#include "../op_kernel/confusion_mul_grad_tiling_key.h"

namespace optiling {

static inline uint32_t CeilDivU32(uint32_t a, uint32_t b)
{
    return (a + b - 1U) / b;
}

static inline uint64_t CeilDivU64(uint64_t a, uint64_t b)
{
    return (a + b - 1ULL) / b;
}

static inline uint32_t CeilAlignU32(uint32_t a, uint32_t b)
{
    return CeilDivU32(a, b) * b;
}

struct CmgHostShapeCtx {
    uint32_t M;
    uint32_t N;
    uint64_t totalElems;
    uint64_t workingSetBytes;
    uint32_t elemSize;
    uint32_t alignElems;
    uint32_t coreLim;
    uint32_t activeCoreLim;
    uint32_t baseFlags;
    bool isFp16;
    bool row32Aligned;
};

} // namespace optiling

#endif
