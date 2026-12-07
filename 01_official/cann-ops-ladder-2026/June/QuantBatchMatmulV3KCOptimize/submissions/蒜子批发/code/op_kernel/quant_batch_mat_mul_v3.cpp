/*!
 * \file quant_batch_mat_mul_v3.cpp
 * \brief QuantBatchMatMulV3 算子 kernel 入口
 */

#include "quant_batch_mat_mul_v3.h"

// Host logging headers are intentionally kept out of this AI Core compilation unit.

template <uint32_t schMode>
__global__ __aicore__ void quant_batch_mat_mul_v3(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR pertokenScale,
                                                  GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
    REGISTER_TILING_DEFAULT(QuantBatchMatMulV3TilingData);
    GET_TILING_DATA_WITH_STRUCT(QuantBatchMatMulV3TilingData, tilingData, tiling);
    constexpr uint32_t caseId = schMode + 1U;
    if constexpr (caseId >= 1U && caseId <= 15U) {
        AscendC::TPipe pipe;
        if constexpr (caseId == 1U || caseId == 3U || caseId == 5U || caseId == 8U ||
                      caseId == 10U || caseId == 11U || caseId == 12U || caseId == 15U) {
            NsQuantBatchMatMulV3::QuantBatchMatMulV3<NsQuantBatchMatMulV3::QBMM_MM_CFG_CASE1_MDL> op;
            REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), op.mm, &tilingData.matmulTiling);
            GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
            if (userWorkspace == nullptr) {
                return;
            }
            if (tilingData.reserved == 1U) {
                op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tilingData, &pipe);
                op.ProcessFullStreamKDynamic();
                op.mm.End();
            } else {
                op.template InitCase<caseId>(x1, x2, scale, pertokenScale, out, userWorkspace, &tilingData, &pipe);
                op.template ProcessCase<caseId>();
            }
        } else if constexpr (caseId == 4U || caseId == 6U || caseId == 7U || caseId == 9U || caseId == 14U) {
            NsQuantBatchMatMulV3::QuantBatchMatMulV3<NsQuantBatchMatMulV3::QBMM_MM_CFG_CASE6_7_MDL> op;
            REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), op.mm, &tilingData.matmulTiling);
            GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
            if (userWorkspace == nullptr) {
                return;
            }
            if (tilingData.reserved == 1U) {
                op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tilingData, &pipe);
                op.ProcessFullStreamKDynamic();
                op.mm.End();
            } else {
                op.template InitCase<caseId>(x1, x2, scale, pertokenScale, out, userWorkspace, &tilingData, &pipe);
                op.template ProcessCase<caseId>();
            }
        } else {
            NsQuantBatchMatMulV3::QuantBatchMatMulV3<> op;
            REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), op.mm, &tilingData.matmulTiling);
            GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
            if (userWorkspace == nullptr) {
                return;
            }
            if (tilingData.reserved == 1U) {
                op.Init(x1, x2, scale, pertokenScale, out, userWorkspace, &tilingData, &pipe);
                op.ProcessFullStreamKDynamic();
                op.mm.End();
            } else {
                op.template InitCase<caseId>(x1, x2, scale, pertokenScale, out, userWorkspace, &tilingData, &pipe);
                op.template ProcessCase<caseId>();
            }
        }
        pipe.Destroy();
    }
}
