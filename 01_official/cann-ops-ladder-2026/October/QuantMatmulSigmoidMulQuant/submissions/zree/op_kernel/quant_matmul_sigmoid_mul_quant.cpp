#include "quant_matmul_sigmoid_mul_quant.h"
#include "quant_matmul_sigmoid_mul_quant_tiling_key.h"
KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
KERNEL_TASK_TYPE(0, KERNEL_TYPE_AIC_ONLY);
KERNEL_TASK_TYPE(1, KERNEL_TYPE_MIX_AIC_1_2);
KERNEL_TASK_TYPE(2, KERNEL_TYPE_MIX_AIC_1_2);
KERNEL_TASK_TYPE(3, KERNEL_TYPE_AIV_ONLY);
KERNEL_TASK_TYPE(4, KERNEL_TYPE_AIV_ONLY);
KERNEL_TASK_TYPE(5, KERNEL_TYPE_AIV_ONLY);
KERNEL_TASK_TYPE(6, KERNEL_TYPE_AIV_ONLY);
KERNEL_TASK_TYPE(7, KERNEL_TYPE_MIX_AIC_1_2);
KERNEL_TASK_TYPE(8, KERNEL_TYPE_MIX_AIC_1_2);
KERNEL_TASK_TYPE(9, KERNEL_TYPE_MIX_AIC_1_2);
KERNEL_TASK_TYPE(10, KERNEL_TYPE_MIX_AIC_1_2);
KERNEL_TASK_TYPE(11, KERNEL_TYPE_MIX_AIC_1_2);
KERNEL_TASK_TYPE(12, KERNEL_TYPE_MIX_AIC_1_2);
KERNEL_TASK_TYPE(13, KERNEL_TYPE_MIX_AIC_1_2);
KERNEL_TASK_TYPE(14, KERNEL_TYPE_MIX_AIC_1_2);
template <uint32_t schMode>
__global__ __aicore__ void quant_matmul_sigmoid_mul_quant(GM_ADDR x1, GM_ADDR x2,
    GM_ADDR x1Scale, GM_ADDR x2Scale, GM_ADDR bias, GM_ADDR y, GM_ADDR yScale,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(QuantMatmulSigmoidMulQuantTilingData);
    if constexpr (schMode == QUANTMATMULSIGMOIDMULQUANT_TPL_SCH_MODE_0) {
        NsQuantMatmulSigmoidMulQuant::RunTiny1x1(x1, x2, x1Scale, x2Scale, y, yScale, tiling);
    } else if constexpr (schMode == QUANTMATMULSIGMOIDMULQUANT_TPL_SCH_MODE_3) {
        QMM_ICACHE_PRELOAD(2);
        NsQuantMatmulSigmoidMulQuant::RunTinySmall64(x1, x2, x1Scale, x2Scale, y, yScale, tiling);
    } else if constexpr (schMode == QUANTMATMULSIGMOIDMULQUANT_TPL_SCH_MODE_4) {
        QMM_ICACHE_PRELOAD(2);
        NsQuantMatmulSigmoidMulQuant::RunVectorDotNT(x1, x2, x1Scale, x2Scale, y, yScale, tiling);
    } else if constexpr (schMode == QUANTMATMULSIGMOIDMULQUANT_TPL_SCH_MODE_6) {
        QMM_ICACHE_PRELOAD(4);
        NsQuantMatmulSigmoidMulQuant::RunSmallDotTB(x1, x2, x1Scale, x2Scale, y, yScale, tiling);
    } else if constexpr (schMode == QUANTMATMULSIGMOIDMULQUANT_TPL_SCH_MODE_1) {
        if ASCEND_IS_AIC { QMM_ICACHE_PRELOAD(2); } else { QMM_ICACHE_PRELOAD(4); }
        NsQuantMatmulSigmoidMulQuant::RunSmallCube1x1(x1, x2, x1Scale, x2Scale, y, yScale,
            workspace, tiling);
    } else if constexpr (schMode == QUANTMATMULSIGMOIDMULQUANT_TPL_SCH_MODE_7) {
        if ASCEND_IS_AIC { QMM_ICACHE_PRELOAD(4); } else { QMM_ICACHE_PRELOAD(6); }
        NsQuantMatmulSigmoidMulQuant::RunFastSingleTile(x1, x2, x1Scale, x2Scale, y, yScale,
            AscendC::GetUserWorkspace(workspace), tiling);
    } else if constexpr (schMode == QUANTMATMULSIGMOIDMULQUANT_TPL_SCH_MODE_11) {
        if ASCEND_IS_AIC { QMM_ICACHE_PRELOAD(3); } else { QMM_ICACHE_PRELOAD(3); }
        NsQuantMatmulSigmoidMulQuant::RunFastSingleTileNQ(x1, x2, x1Scale, x2Scale, y, yScale,
            AscendC::GetUserWorkspace(workspace), tiling);
    } else if constexpr (schMode == QUANTMATMULSIGMOIDMULQUANT_TPL_SCH_MODE_12) {
        if ASCEND_IS_AIC { QMM_ICACHE_PRELOAD(5); } else { QMM_ICACHE_PRELOAD(7); }
        NsQuantMatmulSigmoidMulQuant::RunAlignedBalancedResident(x1, x2, x1Scale, x2Scale, y, yScale,
            AscendC::GetUserWorkspace(workspace), tiling);
    } else if constexpr (schMode == QUANTMATMULSIGMOIDMULQUANT_TPL_SCH_MODE_2) {
        if ASCEND_IS_AIC { QMM_ICACHE_PRELOAD(4); } else { QMM_ICACHE_PRELOAD(7); }
        NsQuantMatmulSigmoidMulQuant::RunMultiTileResident(x1, x2, x1Scale, x2Scale, y, yScale,
            AscendC::GetUserWorkspace(workspace), tiling);
    } else if constexpr (schMode == QUANTMATMULSIGMOIDMULQUANT_TPL_SCH_MODE_8) {
        if ASCEND_IS_AIC { QMM_ICACHE_PRELOAD(4); } else { QMM_ICACHE_PRELOAD(8); }
        NsQuantMatmulSigmoidMulQuant::RunFullKSpillHybrid(x1, x2, x1Scale, x2Scale, y, yScale,
            AscendC::GetUserWorkspace(workspace), tiling);
    } else if constexpr (schMode == QUANTMATMULSIGMOIDMULQUANT_TPL_SCH_MODE_13) {
        if ASCEND_IS_AIC { QMM_ICACHE_PRELOAD(2); } else { QMM_ICACHE_PRELOAD(5); }
        NsQuantMatmulSigmoidMulQuant::RunFastSingleTileMQ(x1, x2, x1Scale, x2Scale, y, yScale,
            AscendC::GetUserWorkspace(workspace), tiling);
    } else if constexpr (schMode == QUANTMATMULSIGMOIDMULQUANT_TPL_SCH_MODE_14) {
        if ASCEND_IS_AIC { QMM_ICACHE_PRELOAD(3); } else { QMM_ICACHE_PRELOAD(4); }
        NsQuantMatmulSigmoidMulQuant::RunAlignedBalancedBulkA(x1, x2, x1Scale, x2Scale, y, yScale,
            AscendC::GetUserWorkspace(workspace), tiling);
    } else if constexpr (schMode == QUANTMATMULSIGMOIDMULQUANT_TPL_SCH_MODE_10) {
        if ASCEND_IS_AIC { QMM_ICACHE_PRELOAD(3); } else { QMM_ICACHE_PRELOAD(4); }
        NsQuantMatmulSigmoidMulQuant::RunFastSplitK(x1, x2, x1Scale, x2Scale, y, yScale,
            AscendC::GetUserWorkspace(workspace), tiling);
    } else {
        GET_TILING_DATA_WITH_STRUCT(QuantMatmulSigmoidMulQuantTilingData, t, tiling);
        if constexpr (schMode == QUANTMATMULSIGMOIDMULQUANT_TPL_SCH_MODE_5) {
            NsQuantMatmulSigmoidMulQuant::RunVectorFallback(x1, x2, x1Scale, x2Scale, y, yScale, &t);
        } else {
            NsQuantMatmulSigmoidMulQuant::QuantMatmulSigmoidMulQuant op;
            op.Init(x1, x2, x1Scale, x2Scale, y, yScale, AscendC::GetUserWorkspace(workspace), &t);
            op.Process<true, 2, 1, 2>();
        }
    }
}

#if (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0)) && \
    !defined(ASCENDC_DUMP) && !defined(ASCENDC_TIME_STAMP_ON) && (!defined(ASCENDC_OOM) || ASCENDC_OOM == 0)
namespace matmul {
__aicore__ inline void QmmSkipSysWs(GM_ADDR) {}
}
namespace AscendC {
__aicore__ inline void QmmSkipSysWs(GM_ADDR) {}
__aicore__ inline GM_ADDR QmmPassWs(GM_ADDR ws) { return ws; }
}
#if defined(TILING_KEY_VAR) && ((TILING_KEY_VAR == 0) || (TILING_KEY_VAR == 1) || (TILING_KEY_VAR == 3) || (TILING_KEY_VAR == 4) || (TILING_KEY_VAR == 6))
#ifdef clearWorkspace
#undef clearWorkspace
#endif
#define clearWorkspace QmmSkipSysWs
#undef SetSysWorkspaceForce
#define SetSysWorkspaceForce QmmSkipSysWs
#undef GetUserWorkspace
#define GetUserWorkspace QmmPassWs
#endif
#endif
