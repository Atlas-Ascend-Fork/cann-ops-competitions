#include "quant_batch_mat_mul_v3.h"

using NsQuantBatchMatMulV3::QuantBatchMatMulV3TilingData;

template <uint32_t schMode, uint32_t txCode>
__global__ __aicore__ void quant_batch_mat_mul_v3(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale,
                                                  GM_ADDR pertokenScale, GM_ADDR out,
                                                  GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(QuantBatchMatMulV3TilingData);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    constexpr bool TX1 = (txCode & 1U) != 0U;
    constexpr bool TX2 = (txCode & 2U) != 0U;
    GM_ADDR partials = workspace;

    if constexpr (schMode == QBM_SCH_BIGK_ALIGNED) {
        NsQuantBatchMatMulV3::RunBigKAlignedSplitK<TX1, TX2>(x1, x2, scale, pertokenScale, out, partials, tiling);
    } else if constexpr (schMode == QBM_SCH_BIGK_M1) {
        NsQuantBatchMatMulV3::RunHybridM1(x1, x2, scale, pertokenScale, out, partials, tiling);
    } else if constexpr (schMode == QBM_SCH_BIGK_N1) {
        NsQuantBatchMatMulV3::RunSwapN1(x1, x2, scale, pertokenScale, out, partials, tiling);
    } else if constexpr (schMode == QBM_SCH_BIGK_REPACK) {
        NsQuantBatchMatMulV3::RunBigKRepackX2<TX1>(x1, x2, scale, pertokenScale, out, partials, tiling);
    } else if constexpr (schMode == QBM_SCH_BIGM_STREAM) {
        NsQuantBatchMatMulV3::RunBigMResidentB<TX1, TX2>(x1, x2, scale, pertokenScale, out, partials, tiling);
    } else if constexpr (schMode == QBM_SCH_BIGN_STREAM) {
        NsQuantBatchMatMulV3::RunBigNResidentA<TX1, TX2>(x1, x2, scale, pertokenScale, out, partials, tiling);
    } else if constexpr (schMode == QBM_SCH_STREAM_REPACK) {
        NsQuantBatchMatMulV3::RunStreamRepackDirectNz<TX1, TX2>(x1, x2, scale, pertokenScale, out, partials, tiling);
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
