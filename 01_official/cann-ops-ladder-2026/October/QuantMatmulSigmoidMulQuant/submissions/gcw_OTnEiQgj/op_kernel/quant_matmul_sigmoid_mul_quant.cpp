#include "quant_matmul_sigmoid_mul_quant.h"
#include "qmsmq_prime.h"
#include "qmsmq_small_med.h"
#include "qmsmq_res2m.h"
#include "qmsmq_tall_stream.h"

template <uint32_t schMode>
__global__ __aicore__ __attribute__((aligned(64))) void quant_matmul_sigmoid_mul_quant(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR x1Scale, GM_ADDR x2Scale, GM_ADDR bias,
    GM_ADDR y, GM_ADDR yScale, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)bias;
    REGISTER_TILING_DEFAULT(QuantMatmulSigmoidMulQuantTilingData);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(0, KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(1, KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(2, KERNEL_TYPE_AIV_ONLY);
    if constexpr (schMode == 0U) {
        NsQuantMatmulSigmoidMulQuant::RunTinyAivOnly<false, false>(x1, x2, x1Scale, x2Scale, y, yScale, tiling);
        return;
    } else if constexpr (schMode == 1U) {
        NsQuantMatmulSigmoidMulQuant::RunTinyAivOnly<true, false>(x1, x2, x1Scale, x2Scale, y, yScale, tiling);
        return;
    } else if constexpr (schMode == 2U) {
        NsQuantMatmulSigmoidMulQuant::RunTinyAivOnly<false, true>(x1, x2, x1Scale, x2Scale, y, yScale, tiling);
        return;
    } else if constexpr (schMode == 3U) {
        const NsQuantMatmulSigmoidMulQuant::QmsArgs panel = NsQuantMatmulSigmoidMulQuant::LoadQmsArgs(tiling);
        NsQuantMatmulSigmoidMulQuant::RunLargeTallStreamNN(x1, x2, x1Scale, x2Scale, y, yScale, workspace, panel);
        return;
    } else if constexpr (schMode == 8U) {
        NsQuantMatmulSigmoidMulQuant::RunDirectSmallCubeFast(x1, x2, x1Scale, x2Scale, y, yScale, workspace, tiling);
        return;
    } else if constexpr (schMode == 9U) {
        const NsQuantMatmulSigmoidMulQuant::QmsArgs args = NsQuantMatmulSigmoidMulQuant::LoadQmsArgs(tiling);
        NsQuantMatmulSigmoidMulQuant::RunGeneralTiledFallbackRuntime(x1, x2, x1Scale, x2Scale, y, yScale, workspace, args);
        return;
    }
    const NsQuantMatmulSigmoidMulQuant::QmsArgs panel = NsQuantMatmulSigmoidMulQuant::LoadQmsArgs(tiling);
    using namespace NsQuantMatmulSigmoidMulQuant;
    if constexpr (schMode >= 4U && schMode < 8U) {
        constexpr bool transposeA = (schMode & 1U) != 0U;
        constexpr bool transposeB = (schMode & 2U) != 0U;
        if constexpr (!transposeA && !transposeB) {
            if (panel.panel == QmsPanel::RowMajorSlabs) { RunRowMajorPanels(x1, x2, x1Scale, x2Scale, y, yScale, workspace, panel); return; }
        }
        if constexpr (transposeA && transposeB) {
            if (panel.panel == QmsPanel::TransposedSlabs) { RunAlignedGridTT(x1, x2, x1Scale, x2Scale, y, yScale, workspace, panel); return; }
        }
        if constexpr (!transposeA && transposeB) {
            if (panel.panel == QmsPanel::PairedRows) { RunDirect2WaveNT(x1, x2, x1Scale, x2Scale, y, yScale, workspace, panel); return; }
            if (panel.panel == QmsPanel::SplitK) { RunDeepKSplitNT(x1, x2, x1Scale, x2Scale, y, yScale, workspace, panel); return; }
        } else {
            if (panel.panel == QmsPanel::Stationary) {
                RunResidentPanels<transposeA, transposeB>(x1, x2, x1Scale, x2Scale, y, yScale, workspace, panel);
                return;
            }
        }
        RunDirectSmallMed<transposeA, transposeB>(x1, x2, x1Scale, x2Scale, y, yScale, workspace, panel);
    }
}

#if (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0)) && \
    !defined(ASCENDC_DUMP) && !defined(ASCENDC_TIME_STAMP_ON) && (!defined(ASCENDC_OOM) || ASCENDC_OOM == 0)
namespace matmul {
__aicore__ inline void IgnoreSysWorkspace(GM_ADDR) {}
}
namespace AscendC {
__aicore__ inline void IgnoreSysWorkspace(GM_ADDR) {}
__aicore__ inline GM_ADDR RawUserWorkspace(GM_ADDR ws) { return ws; }
}
#ifdef clearWorkspace
#undef clearWorkspace
#endif
#define clearWorkspace IgnoreSysWorkspace
#if defined(TILING_KEY_VAR) && ((TILING_KEY_VAR < 3) || (TILING_KEY_VAR == 8))
#undef SetSysWorkspaceForce
#define SetSysWorkspaceForce IgnoreSysWorkspace
#undef GetUserWorkspace
#define GetUserWorkspace RawUserWorkspace
#endif
#endif
