#include "quant_batch_mat_mul_v3.h"

using NsQuantBatchMatMulV3::QuantBatchMatMulV3TilingData;

template <uint32_t schMode>
__global__ __aicore__ void quant_batch_mat_mul_v3(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale,
                                                 GM_ADDR pertokenScale, GM_ADDR out,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(QuantBatchMatMulV3TilingData);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GM_ADDR partials = workspace;
    if constexpr (schMode == 1U) {
        NsQuantBatchMatMulV3::RunSplitKL1BStatRepackX2(x1, x2, scale, pertokenScale, out, partials, tiling);
    } else if constexpr (schMode == 2U) {
        NsQuantBatchMatMulV3::RunSplitKTinyMNN(x1, x2, scale, pertokenScale, out, partials, tiling);
    } else if constexpr (schMode == 3U) {
        NsQuantBatchMatMulV3::RunPureMSwapNarrowN(x1, x2, scale, pertokenScale, out, partials, tiling);
    } else if constexpr (schMode == 4U) {
        NsQuantBatchMatMulV3::RunHybridM1(x1, x2, scale, pertokenScale, out, partials, tiling);
    } else if constexpr (schMode == 5U) {
        NsQuantBatchMatMulV3::RunSplitKStreamRepackX2(x1, x2, scale, pertokenScale, out, partials, tiling);
    } else if constexpr (schMode == 6U) {
        NsQuantBatchMatMulV3::RunSplitKL1BStationary(x1, x2, scale, pertokenScale, out, partials, tiling);
    } else if constexpr (schMode == 7U) {
        NsQuantBatchMatMulV3::RunSmallN16Fast(x1, x2, scale, pertokenScale, out, partials, tiling);
    } else {
        GET_TILING_DATA_WITH_STRUCT(NsQuantBatchMatMulV3::CoreTilingSlot, data, tiling);
        NsQuantBatchMatMulV3::RunGeneralFallback(x1, x2, scale, pertokenScale, out, partials, data);
    }
}

namespace matmul {
__aicore__ inline void clearWorkspace(GM_ADDR) {}
}

#if (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0)) && \
    !defined(ASCENDC_DUMP) && !defined(ASCENDC_TIME_STAMP_ON)
namespace AscendC {
__aicore__ inline void IgnoreSysWorkspace(GM_ADDR) {}
__aicore__ inline GM_ADDR RawUserWorkspace(GM_ADDR ws) { return ws; }
}
#undef SetSysWorkspaceForce
#define SetSysWorkspaceForce IgnoreSysWorkspace
#undef GetUserWorkspace
#define GetUserWorkspace RawUserWorkspace
#endif
