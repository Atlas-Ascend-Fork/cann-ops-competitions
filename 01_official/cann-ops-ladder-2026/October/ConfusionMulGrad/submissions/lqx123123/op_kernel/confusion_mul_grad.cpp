/*!
 * \file confusion_mul_grad.cpp
 * \brief ConfusionMulGrad kernel entry (7 AIV_ONLY + 2 MIX_AIV_1_0 via DTYPE_INPUT0)
 */

#include "confusion_mul_grad.h"

#ifndef DTYPE_INPUT0
#define DTYPE_INPUT0 float
#endif

template <uint32_t schMode>
__attribute__((aligned(128)))
__global__ __aicore__ void confusion_mul_grad(GM_ADDR input0, GM_ADDR input1, GM_ADDR input2,
                                              GM_ADDR output0, GM_ADDR output1,
                                              GM_ADDR workspace, GM_ADDR tiling)
{
    using DataT = DTYPE_INPUT0;
    if constexpr (schMode == CMG_TPL_ROW_SMALL) {
        if (AscendC::GetBlockIdx() != 0) {
            return;
        }
    }
    if constexpr (schMode == CMG_TPL_COL_SMALL || schMode == CMG_TPL_ALL_SMALL) {
        if ((static_cast<uint32_t>(AscendC::GetBlockIdx()) & 1U) != 0U) {
            return;
        }
    }

    if constexpr (schMode == CMG_TPL_ROW_SINGLE_MC) {
        if (AscendC::GetBlockIdx() == 0) {
            AscendC::GlobalTensor<uint64_t> gmOut1Pre;
            gmOut1Pre.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(output1));
            AscendC::DataCachePreload(gmOut1Pre, static_cast<int64_t>(0));
        }
    }

    REGISTER_TILING_DEFAULT(ConfusionMulGradTilingBuf);
    if constexpr (schMode == CMG_TPL_ROW_SMALL) {
        (void)workspace;
        NsConfusionMulGrad::RunRowSmall1C<DataT>(input0, input1, input2, output0, output1, tiling);
        return;
    } else if constexpr (schMode == CMG_TPL_COL_SMALL) {
        (void)workspace;
        NsConfusionMulGrad::RunColSmall1C<DataT>(input0, input1, input2, output0, output1, tiling);
        return;
    } else if constexpr (schMode == CMG_TPL_ALL_SMALL) {
        (void)workspace;
        NsConfusionMulGrad::RunAllSmall1C<DataT>(input0, input1, input2, output0, output1, tiling);
        return;
    } else if constexpr (schMode == CMG_TPL_ROW_SINGLE_MC) {
        (void)workspace;
        NsConfusionMulGrad::RunRowSingleTileMC<DataT>(input0, input1, input2, output0, output1, tiling);
        return;
    } else {
        GET_TILING_DATA_PTR_WITH_STRUCT(ConfusionMulGradTilingBuf, tilingBufPtr, tiling);
        const __gm__ ConfusionMulGradTilingData* slotPtr =
            &tilingBufPtr->slots[static_cast<uint32_t>(AscendC::GetBlockIdx()) & 15U].data;
        ConfusionMulGradTilingData tilingData;
        tilingData.mDim = slotPtr->mDim;
        tilingData.nDim = slotPtr->nDim;
        tilingData.meta = slotPtr->meta;
        tilingData.param0 = slotPtr->param0;
        tilingData.param1 = slotPtr->param1;
        tilingData.param2 = slotPtr->param2;

        if constexpr (schMode == CMG_TPL_ROW_MULTI) {
            (void)workspace;
            NsConfusionMulGrad::RunRowMulti<DataT>(input0, input1, input2, output0, output1, tilingData);
            return;
        }
        if constexpr (schMode == CMG_TPL_ROW_LONG) {
            (void)workspace;
            NsConfusionMulGrad::RunRowLongStream<DataT>(input0, input1, input2, output0, output1, tilingData);
            return;
        }
        if constexpr (schMode == CMG_TPL_COL_ROWSPLIT) {
            NsConfusionMulGrad::RunColRowSplit<DataT>(input0, input1, input2, output0, output1, workspace, tilingData);
            return;
        }
        if constexpr (schMode == CMG_TPL_COL_COLSPLIT) {
            (void)workspace;
            NsConfusionMulGrad::RunColColSplit<DataT>(input0, input1, input2, output0, output1, tilingData);
            return;
        }
        if constexpr (schMode == CMG_TPL_ALL_MULTI) {
            NsConfusionMulGrad::RunAllMulti<DataT>(input0, input1, input2, output0, output1, workspace, tilingData);
            return;
        }
    }
}

#if (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0)) && \
    !defined(__CCE_KT_TEST__) && !defined(ASCENDC_DUMP) && !defined(ASCENDC_TIME_STAMP_ON)
namespace AscendC {
__aicore__ inline void IgnoreSysWorkspace(GM_ADDR) {}
__aicore__ inline GM_ADDR RawUserWorkspace(GM_ADDR ws) { return ws; }
} // namespace AscendC
#undef SetSysWorkspaceForce
#define SetSysWorkspaceForce IgnoreSysWorkspace
#undef GetUserWorkspace
#define GetUserWorkspace RawUserWorkspace
#endif
