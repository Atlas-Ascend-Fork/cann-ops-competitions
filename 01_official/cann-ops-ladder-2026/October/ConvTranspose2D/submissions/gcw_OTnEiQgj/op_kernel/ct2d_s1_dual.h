#ifndef CT2D_S1_DUAL_H
#define CT2D_S1_DUAL_H

#include "ct2d_polyphase_mix.h"

namespace NsConvTranspose2D {

constexpr uint16_t S1D_FLAG_W_V2C = 10U;
constexpr uint16_t S1D_FLAG_I16_V2C = 6U;
constexpr uint16_t S1D_FLAG_W_C2C = 7U;
constexpr uint16_t S1D_FLAG_Y_C2V = 8U;
constexpr uint16_t S1D_FLAG_Y_V2C = 9U;

static __aicore__ inline void ComputeS1DualSlice(
    uint32_t N, uint32_t H_out, uint32_t usedAic, uint32_t aicIdx,
    uint32_t& nIdx, uint32_t& oh0, uint32_t& segRows)
{
    const uint32_t wPerB = usedAic / N;
    nIdx = aicIdx / wPerB;
    const uint32_t wInB = aicIdx - nIdx * wPerB;
    GetBalancedSlice(H_out, wPerB, wInB, oh0, segRows);
}

static __aicore__ inline bool IsContigFlushTwoTile(
    const ConvTranspose2DTilingData& td, uint32_t segRows, uint32_t tileRowsMax)
{
    return ((td.numHStrips & 0x4000U) != 0U) &&
           (segRows > tileRowsMax) &&
           ((((segRows - tileRowsMax) * td.W_out + 15U) & ~15U) <= 640U);
}

static __aicore__ __attribute__((noinline, aligned(128))) void RunS1DualAic(
    GM_ADDR x, GM_ADDR b, GM_ADDR workspace, const ConvTranspose2DTilingData& td)
{
    const uint32_t aicIdx = static_cast<uint32_t>(GetBlockIdx());
    if (aicIdx >= td.usedAic) {
        return;
    }

    const uint32_t C_in = td.C_in;
    const uint32_t H_in = td.H_in;
    const uint32_t W_in = td.W_in;
    const uint32_t C1_in = C_in >> 4U;
    const uint32_t bN = td.maxCoSub;
    const uint32_t bK = td.bK;
    const bool localW = (td.numHStrips & 0x2000U) != 0U;
    const uint32_t wSlotElems = td.aux0;
    const uint32_t tileRowsMax = td.ihStep;
    const uint32_t K2 = td.kH * td.kW;
    const uint32_t kTotal = K2 * C_in;
    const uint32_t totalWElemsAligned = (kTotal * bN + 255U) & ~255U;
    const uint32_t l1I16Base = (totalWElemsAligned * 2U + 511U) & ~511U;
    const uint32_t l1ABase = l1I16Base + 512U;

    const int32_t padTGlobal = static_cast<int32_t>((td.kH - 1U) * td.dilation) - static_cast<int32_t>(td.padding);
    const int32_t padLInt = static_cast<int32_t>((td.kW - 1U) * td.dilation) - static_cast<int32_t>(td.padding);
    const uint8_t padL = static_cast<uint8_t>(padLInt);
    const uint8_t padR = static_cast<uint8_t>(
        static_cast<int32_t>(td.W_out) + static_cast<int32_t>((td.kW - 1U) * td.dilation) -
        static_cast<int32_t>(W_in) - padLInt);

    uint32_t nIdx = 0U, oh0 = 0U, segRows = 0U;
    ComputeS1DualSlice(td.N, td.H_out, td.usedAic, aicIdx, nIdx, oh0, segRows);
    const bool cfTwoTile = IsContigFlushTwoTile(td, segRows, tileRowsMax);
    const uint32_t numTiles = cfTwoTile ? 2U : ((segRows > 0U) ? ((segRows + tileRowsMax - 1U) / tileRowsMax) : 0U);
    const uint32_t maxTileRowsAic = (cfTwoTile && (segRows - tileRowsMax) > tileRowsMax) ? (segRows - tileRowsMax) : tileRowsMax;
    const uint32_t maxTileBM = ((maxTileRowsAic * td.W_out) + 15U) & ~15U;

    GlobalTensor<half> gmX, gmWsW, gmWsOut;
    gmX.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x));
    gmWsW.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(workspace));
    gmWsOut.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(workspace + td.wsWBytes));

    uint32_t loadIh0 = 0U, loadH = 1U;
    uint32_t rawPValid = 16U, rawPPad = 16U, xSlotBytes = 512U;
    if (segRows > 0U) {
        int32_t ihMin = static_cast<int32_t>(oh0) - padTGlobal;
        int32_t ihMax = static_cast<int32_t>(oh0 + segRows - 1U) + static_cast<int32_t>(td.padding);
        if (ihMin < 0) ihMin = 0;
        if (ihMax >= static_cast<int32_t>(H_in)) ihMax = static_cast<int32_t>(H_in) - 1;
        if (ihMax < ihMin) {
            loadIh0 = 0U;
            loadH = 1U;
        } else {
            loadIh0 = static_cast<uint32_t>(ihMin);
            loadH = static_cast<uint32_t>(ihMax - ihMin + 1);
        }
        rawPValid = loadH * W_in;
        rawPPad = (rawPValid + 15U) & ~15U;
        xSlotBytes = ((C_in * rawPPad * 2U) + 511U) & ~511U;
        LocalTensor<half> l1Raw(TPosition::A1, l1ABase + xSlotBytes, C_in * rawPPad);
        LoadRawChunkF16(l1Raw, gmX, C_in, H_in, W_in, nIdx, 0U, C1_in, loadIh0, loadH, EVENT_ID6);
    }

    const bool useBiasBt = (td.hasBias != 0U) && (bN > 0U);
    LocalTensor<float> c2Bias(TPosition::C2, 0U, 256U);
    if (segRows > 0U && useBiasBt) {
        GlobalTensor<float> gmB;
        gmB.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
        LocalTensor<float> l1BiasTmp(TPosition::C1, 0U, 256U);
        DataCopy(l1BiasTmp, gmB, bN);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
        DataCopy(c2Bias, l1BiasTmp, bN);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID7);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID7);
    }

    LocalTensor<half> l1BPinned(TPosition::B1, 0U, totalWElemsAligned);
    LocalTensor<half> l1A(TPosition::A1, l1ABase, C_in * rawPValid);
    LocalTensor<half> l1I16(TPosition::B1, l1I16Base, 256U);
    const uint64_t wBase = localW ? (static_cast<uint64_t>(aicIdx) * wSlotElems) : 0ULL;
    const uint64_t myI16Off = localW
        ? (wBase + totalWElemsAligned)
        : (totalWElemsAligned + static_cast<uint64_t>(aicIdx) * 256ULL);
    CrossCoreWaitFlag<0x2>(S1D_FLAG_I16_V2C);
    if (segRows > 0U) {
        DataCopy(l1I16, gmWsW[myI16Off], 256U);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
        LocalTensor<half> l1Raw(TPosition::A1, l1ABase + xSlotBytes, C_in * rawPPad);
        CubeTransposeNd2NzTo5HD(l1A, l1Raw, l1I16, C1_in, rawPPad, rawPValid);
    }
    CrossCoreWaitFlag<0x2>(S1D_FLAG_W_V2C);
    if (!localW) {
        CrossCoreSetFlag<0x0, PIPE_MTE3>(S1D_FLAG_W_C2C);
        CrossCoreWaitFlag<0x0>(S1D_FLAG_W_C2C);
    }
    if (segRows == 0U) {
        return;
    }
    DataCopy(l1BPinned, gmWsW[wBase], totalWElemsAligned);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);

    const uint32_t nFraC0 = bN >> 4U;
    const bool useDualL0C = (numTiles >= 2U) && (maxTileBM * bN <= 16384U);
    const bool streamFix = !useDualL0C;

    LocalTensor<half> l0A[2] = {
        LocalTensor<half>(TPosition::A2, 0U, 16384U),
        LocalTensor<half>(TPosition::A2, 32768U, 16384U)
    };
    LocalTensor<half> l0B[2] = {
        LocalTensor<half>(TPosition::B2, 0U, 16384U),
        LocalTensor<half>(TPosition::B2, 32768U, 16384U)
    };
    LocalTensor<float> l0C[2] = {
        LocalTensor<float>(TPosition::CO1, 0U, useDualL0C ? 16384U : 32768U),
        LocalTensor<float>(TPosition::CO1, 65536U, 16384U)
    };
    const event_t evL0[2] = {EVENT_ID0, EVENT_ID1};
    const event_t evFix[2] = {EVENT_ID4, EVENT_ID5};

    LoadData3DParamsV2<half> ldA;
    ldA.padList[0] = padL;
    ldA.padList[1] = padR;
    ldA.padList[3] = 255U;
    ldA.l1H = static_cast<uint16_t>(loadH);
    ldA.l1W = static_cast<uint16_t>(W_in);
    ldA.channelSize = static_cast<uint16_t>(C_in);
    ldA.strideW = 1U;
    ldA.strideH = 1U;
    ldA.filterW = static_cast<uint8_t>(td.kW);
    ldA.filterH = static_cast<uint8_t>(td.kH);
    ldA.dilationFilterW = static_cast<uint8_t>(td.dilation);
    ldA.dilationFilterH = static_cast<uint8_t>(td.dilation);
    ldA.enTranspose = false;
    ldA.enSmallK = false;
    ldA.padValue = static_cast<half>(0);

    uint32_t cStep = 0U;
    uint32_t tileIdx = 0U;
    uint32_t remRows = segRows;
    uint32_t curOh = oh0;

#pragma clang loop unroll(disable)
    while (remRows > 0U) {
        const uint32_t curRows = (cfTwoTile && tileIdx == 1U) ? remRows : ((remRows < tileRowsMax) ? remRows : tileRowsMax);
        const uint32_t bM = ((curRows * td.W_out) + 15U) & ~15U;
        const uint32_t wsSlot = tileIdx & 1U;
        if (tileIdx >= 2U) {
            CrossCoreWaitFlag<0x2>(S1D_FLAG_Y_V2C);
        }
        const uint64_t dstOff = static_cast<uint64_t>(aicIdx * 2U + wsSlot) * td.wsOutSlotFloats;

        const int32_t rawOff = static_cast<int32_t>(curOh) - padTGlobal - static_cast<int32_t>(loadIh0);
        ldA.padList[2] = (rawOff <= 0) ? static_cast<uint8_t>(-rawOff) : 0U;
        ldA.mStartPt = static_cast<uint16_t>((rawOff > 0) ? (static_cast<uint32_t>(rawOff) * td.W_out) : 0U);
        ldA.mExtension = static_cast<uint16_t>(bM);

        const uint32_t cSlot = useDualL0C ? (tileIdx & 1U) : 0U;
        uint32_t curBK = bK;
        if (bM * kTotal <= 16384U && kTotal * bN <= 16384U && ((kTotal >> 4U) * nFraC0 <= 255U)) {
            curBK = kTotal;
        } else if (curBK == 16U && bM * 48U <= 16384U && 48U * bN <= 16384U && (kTotal % 48U) == 0U && (3U * nFraC0 <= 255U)) {
            curBK = 48U;
        } else if (curBK == 16U && bM * 32U <= 16384U && 32U * bN <= 16384U && (2U * nFraC0 <= 255U)) {
            curBK = 32U;
        }
#pragma clang loop unroll(disable)
        for (uint32_t kOff = 0U; kOff < kTotal; kOff += curBK) {
            const uint32_t l0Slot = cStep & 1U;
            const uint32_t curK = (kTotal - kOff < curBK) ? (kTotal - kOff) : curBK;
            const bool isFirstK = (kOff == 0U);
            const bool isLastK = (kOff + curBK >= kTotal);
            if (cStep >= 2U) {
                WaitFlag<HardEvent::M_MTE1>(evL0[l0Slot]);
            }
            ldA.kStartPt = static_cast<uint16_t>(kOff);
            ldA.kExtension = static_cast<uint16_t>(curK);
            if (isFirstK) {
                LoadData(l0A[l0Slot], l1A, ldA);
            } else {
                LoadData<half, LOAD3D_NO_RESET>(l0A[l0Slot], l1A, ldA);
            }
            const uint8_t rep2d = static_cast<uint8_t>((curK >> 4U) * nFraC0);
            LoadData(l0B[l0Slot], l1BPinned[kOff * bN], LoadData2DParams{0U, rep2d, 1U, 0U, 0U, false, 0U});
            SetFlag<HardEvent::MTE1_M>(evL0[l0Slot]);
            WaitFlag<HardEvent::MTE1_M>(evL0[l0Slot]);

            if (isFirstK) {
                const uint32_t waitTileThresh = useDualL0C ? 2U : 1U;
                if (tileIdx >= waitTileThresh) {
                    WaitFlag<HardEvent::FIX_M>(evFix[cSlot]);
                }
            } else if (UsesShortAccumulator(bM, bN)) {
                PipeBarrier<PIPE_M>();
            }
            const uint8_t uFlagM = streamFix ? (isLastK ? 3U : 2U) : 0U;
            if (isFirstK && useBiasBt) {
                MmadParams mm{static_cast<uint16_t>(bM), static_cast<uint16_t>(bN), static_cast<uint16_t>(curK), uFlagM, false, false};
                Mmad(l0C[cSlot], l0A[l0Slot], l0B[l0Slot], c2Bias, mm);
            } else {
                MmadParams mm{static_cast<uint16_t>(bM), static_cast<uint16_t>(bN), static_cast<uint16_t>(curK), uFlagM, false, isFirstK};
                Mmad(l0C[cSlot], l0A[l0Slot], l0B[l0Slot], mm);
            }
            SetFlag<HardEvent::M_MTE1>(evL0[l0Slot]);
            ++cStep;
        }

        if (!streamFix) {
            SetFlag<HardEvent::M_FIX>(evFix[cSlot]);
            WaitFlag<HardEvent::M_FIX>(evFix[cSlot]);
        }
        FixpipeParamsV220 fx;
        fx.nSize = static_cast<uint16_t>(bN);
        fx.mSize = static_cast<uint16_t>(bM);
        fx.srcStride = static_cast<uint16_t>(bM);
        fx.dstStride = bM;
        fx.quantPre = QuantMode_t::F322F16;
        fx.reluEn = false;
        fx.ndNum = 1U;
        fx.unitFlag = streamFix ? 3U : 0U;
        Fixpipe<half, float, CFG_NZ>(gmWsOut[dstOff], l0C[cSlot], fx);
        SetFlag<HardEvent::FIX_M>(evFix[cSlot]);
        CrossCoreSetFlag<0x2, PIPE_FIX>(S1D_FLAG_Y_C2V);

        curOh += curRows;
        remRows -= curRows;
        ++tileIdx;
    }

    const uint32_t remL0 = (cStep < 2U) ? cStep : 2U;
#pragma clang loop unroll(disable)
    for (uint32_t i = 0U; i < remL0; ++i) {
        WaitFlag<HardEvent::M_MTE1>(evL0[(cStep - 1U - i) & 1U]);
    }
    const uint32_t remFx = useDualL0C ? ((tileIdx < 2U) ? tileIdx : 2U) : ((tileIdx > 0U) ? 1U : 0U);
#pragma clang loop unroll(disable)
    for (uint32_t i = 0U; i < remFx; ++i) {
        const uint32_t fs = useDualL0C ? ((tileIdx - 1U - i) & 1U) : 0U;
        WaitFlag<HardEvent::FIX_M>(evFix[fs]);
    }
    if (numTiles > 2U) {
#pragma clang loop unroll(disable)
        for (uint32_t i = 0U; i < 2U; ++i) {
            CrossCoreWaitFlag<0x2>(S1D_FLAG_Y_V2C);
        }
    }
}

static __aicore__ __attribute__((noinline)) void PackS1WContigC1(
    const GlobalTensor<half>& gmW, GlobalTensor<half>& gmWsW,
    uint64_t dstWBase, const ConvTranspose2DTilingData& td,
    const HwSplitGeom& g, uint32_t c1)
{
    const uint32_t K2 = td.kH * td.kW;
    const uint32_t C_out = td.C_out;
    const uint32_t rowElems = C_out * K2;
    const uint32_t chunkElems = 16U * rowElems;
    const uint64_t srcOff = static_cast<uint64_t>(c1) * chunkElems;

    LocalTensor<half> ubIn(TPosition::VECCALC, 0U, 28672U);
    LocalTensor<half> ubTr(TPosition::VECCALC, 57344U, 28672U);
    LocalTensor<half> ubOut(TPosition::VECCALC, 114688U, 28672U);

    DataCopy(ubIn, gmW[srcOff], chunkElems);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    __ubuf__ half* inPtr = reinterpret_cast<__ubuf__ half*>(ubIn.GetPhyAddr());
    __ubuf__ half* trPtr = reinterpret_cast<__ubuf__ half*>(ubTr.GetPhyAddr());
    __ubuf__ half* outPtr = reinterpret_cast<__ubuf__ half*>(ubOut.GetPhyAddr());
    TransC0xPToPxC0<half>(trPtr, inPtr, rowElems);
    PipeBarrier<PIPE_V>();

    const HwPhaseDesc& pd = g.phases[0U];
    const uint16_t srcTapGap = static_cast<uint16_t>(K2 - 1U);
    if ASCEND_IS_AIV {
#pragma clang loop unroll(disable)
        for (uint32_t t = 0U; t < K2; ++t) {
            const uint32_t kIdx = static_cast<uint32_t>(pd.tapKIdx[t]);
            copy_ubuf_to_ubuf(
                reinterpret_cast<__ubuf__ uint16_t*>(outPtr + t * C_out * 16U),
                reinterpret_cast<__ubuf__ uint16_t*>(trPtr + kIdx * 16U),
                0, static_cast<uint16_t>(C_out), 1U, srcTapGap, 0U);
        }
    }
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

    DataCopy(gmWsW[dstWBase + static_cast<uint64_t>(c1) * chunkElems], ubOut, chunkElems);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
}

static __aicore__ __attribute__((noinline)) void PackS1WBlock16x16(
    const GlobalTensor<half>& gmW, GlobalTensor<half>& gmWsW,
    const ConvTranspose2DTilingData& td, const HwSplitGeom& g,
    uint32_t c1, uint32_t n1)
{
    const uint32_t K2 = td.kH * td.kW;
    const uint32_t C_out = td.C_out;
    const uint32_t blockElems = 16U * K2;
    const uint32_t alignedCols = (blockElems + 15U) & ~15U;
    const uint64_t srcOff =
        (static_cast<uint64_t>(c1 << 4U) * C_out + static_cast<uint64_t>(n1 << 4U)) * K2;
    LocalTensor<half> ubIn(TPosition::VECCALC, 0U, 8192U);
    LocalTensor<half> ubTr(TPosition::VECCALC, 16384U, 8192U);
    LocalTensor<half> ubOut(TPosition::VECCALC, 32768U, 8192U);
    const uint32_t srcGapElems = (C_out - 16U) * K2;
    if (((blockElems & 15U) == 0U) && ((srcGapElems & 15U) == 0U)) {
        DataCopy(ubIn, gmW[srcOff],
                 DataCopyParams{16U, static_cast<uint16_t>(blockElems >> 4U),
                                static_cast<uint16_t>(srcGapElems >> 4U),
                                static_cast<uint16_t>((alignedCols - blockElems) >> 4U)});
    } else {
        DataCopyPad(ubIn, gmW[srcOff],
                    DataCopyExtParams{16U, blockElems * 2U, srcGapElems * 2U, 0U, 0U},
                    DataCopyPadExtParams<half>{false, 0U, 0U, static_cast<half>(0)});
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    __ubuf__ half* inPtr = reinterpret_cast<__ubuf__ half*>(ubIn.GetPhyAddr());
    __ubuf__ half* trPtr = reinterpret_cast<__ubuf__ half*>(ubTr.GetPhyAddr());
    __ubuf__ half* outPtr = reinterpret_cast<__ubuf__ half*>(ubOut.GetPhyAddr());
    TransC0xPToPxC0<half>(trPtr, inPtr, alignedCols);
    PipeBarrier<PIPE_V>();
    const HwPhaseDesc& pd = g.phases[0U];
    const uint16_t srcTapGap = static_cast<uint16_t>(K2 - 1U);
    if ASCEND_IS_AIV {
#pragma clang loop unroll(disable)
        for (uint32_t t = 0U; t < K2; ++t) {
            const uint32_t kIdx = static_cast<uint32_t>(pd.tapKIdx[t]);
            copy_ubuf_to_ubuf(
                reinterpret_cast<__ubuf__ uint16_t*>(outPtr + t * 256U),
                reinterpret_cast<__ubuf__ uint16_t*>(trPtr + kIdx * 16U),
                0, 16U, 1U, srcTapGap, 0U);
        }
    }
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    const uint64_t dstOff = static_cast<uint64_t>(c1 * K2 * C_out + (n1 << 4U)) * 16ULL;
    DataCopy(gmWsW[dstOff], ubOut,
             DataCopyParams{static_cast<uint16_t>(K2), 16U, 0U, static_cast<uint16_t>(C_out - 16U)});
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
}

static __aicore__ __attribute__((noinline, aligned(128))) void RunS1DualAiv(
    GM_ADDR w, GM_ADDR y, GM_ADDR workspace, const ConvTranspose2DTilingData& td)
{
    const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t totalAiv = td.usedAic * 2U;
    if (aivIdx >= totalAiv) {
        return;
    }

    const uint32_t aicIdx = aivIdx >> 1U;
    const uint32_t subIdx = aivIdx & 1U;
    const uint32_t C1_in = td.C_in >> 4U;
    const uint32_t N1 = td.C_out >> 4U;
    const bool localW = (td.numHStrips & 0x2000U) != 0U;
    const uint32_t wSlotElems = td.aux0;
    const uint32_t tileRowsMax = td.ihStep;
    const uint32_t nSplitsW = (td.coChunk > 0U) ? td.coChunk : 1U;
    const uint32_t nsShift = (nSplitsW == 4U) ? 2U : ((nSplitsW == 2U) ? 1U : 0U);
    const uint32_t K2 = td.kH * td.kW;
    const uint32_t rowElemsC1 = td.C_out * K2;
    const bool canContigC1 = (16U * rowElemsC1 <= 28672U) && ((rowElemsC1 & 15U) == 0U);

    GlobalTensor<half> gmW, gmWsW, gmWsOut, gmY;
    gmW.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(w));
    gmY.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y));
    gmWsW.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(workspace));
    gmWsOut.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(workspace + td.wsWBytes));

    const bool fastLocalW1 = localW && (C1_in == 1U) && (nSplitsW == 1U) && canContigC1;
    if (fastLocalW1) {
        const uint32_t chunkElems = 16U * rowElemsC1;
        const uint32_t totalWElemsAligned = (chunkElems + 255U) & ~255U;
        const uint64_t wBase = static_cast<uint64_t>(aicIdx) * wSlotElems;
        if (subIdx == 1U) {
            WriteIdentity16HalfAiv(gmWsW, wBase + totalWElemsAligned);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(S1D_FLAG_I16_V2C);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(S1D_FLAG_W_V2C);
        } else {
            CrossCoreSetFlag<0x2, PIPE_MTE3>(S1D_FLAG_I16_V2C);
            const bool disjointWUb = (chunkElems <= 4096U);
            const uint32_t wInOff = disjointWUb ? 147456U : 0U;
            const uint32_t wTrOff = disjointWUb ? 155648U : 57344U;
            const uint32_t wOutOff = disjointWUb ? 163840U : 114688U;
            const uint32_t wCap = disjointWUb ? 4096U : 28672U;
            LocalTensor<half> ubWIn(TPosition::VECCALC, wInOff, wCap);
            DataCopy(ubWIn, gmW, chunkElems);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            LocalTensor<half> ubWTr(TPosition::VECCALC, wTrOff, wCap);
            LocalTensor<half> ubWOut(TPosition::VECCALC, wOutOff, wCap);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            __ubuf__ half* inPtr = reinterpret_cast<__ubuf__ half*>(ubWIn.GetPhyAddr());
            __ubuf__ half* trPtr = reinterpret_cast<__ubuf__ half*>(ubWTr.GetPhyAddr());
            __ubuf__ half* outPtr = reinterpret_cast<__ubuf__ half*>(ubWOut.GetPhyAddr());
            TransC0xPToPxC0<half>(trPtr, inPtr, rowElemsC1);
            PipeBarrier<PIPE_V>();
            const uint16_t srcTapGap = static_cast<uint16_t>(K2 - 1U);
            const uint32_t tapOutStride = td.C_out * 16U;
            if ASCEND_IS_AIV {
#pragma clang loop unroll(disable)
                for (uint32_t t = 0U; t < K2; ++t) {
                    const uint32_t kIdx = K2 - 1U - t;
                    copy_ubuf_to_ubuf(
                        reinterpret_cast<__ubuf__ uint16_t*>(outPtr + t * tapOutStride),
                        reinterpret_cast<__ubuf__ uint16_t*>(trPtr + kIdx * 16U),
                        0, static_cast<uint16_t>(td.C_out), 1U, srcTapGap, 0U);
                }
            }
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(gmWsW[wBase], ubWOut, chunkElems);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(S1D_FLAG_W_V2C);
            if (!disjointWUb) {
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
    } else {
        HwSplitGeom g;
        BuildHwSplitGeom<1U>(td, g);
        if (localW) {
            const uint64_t wBase = static_cast<uint64_t>(aicIdx) * wSlotElems;
            if (subIdx == 1U) {
                WriteIdentity16HalfAiv(gmWsW, wBase + g.totalWElemsAligned);
            }
            CrossCoreSetFlag<0x2, PIPE_MTE3>(S1D_FLAG_I16_V2C);
            if (C1_in * nSplitsW == 1U) {
                if (subIdx == 0U) {
                    if (canContigC1) {
                        PackS1WContigC1(gmW, gmWsW, wBase, td, g, 0U);
                    } else {
                        GlobalTensor<half> gmWsWLocal;
                        gmWsWLocal.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(workspace) + wBase);
                        HwStage1PackWWave<half, false>(gmW, gmWsWLocal, td, g, 0U, C1_in, nSplitsW, nsShift, 0U, 1U, true, 0U, 0U);
                    }
                }
            } else {
                GlobalTensor<half> gmWsWLocal;
                gmWsWLocal.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(workspace) + wBase);
                HwStage1PackWWave<half, false>(gmW, gmWsWLocal, td, g, 0U, C1_in, nSplitsW, nsShift, subIdx, 2U, true, 0U, 0U);
            }
            CrossCoreSetFlag<0x2, PIPE_MTE3>(S1D_FLAG_W_V2C);
        } else {
            if (subIdx == 1U) {
                WriteIdentity16HalfAiv(gmWsW, g.totalWElemsAligned + static_cast<uint64_t>(aicIdx) * 256ULL);
            }
            CrossCoreSetFlag<0x2, PIPE_MTE3>(S1D_FLAG_I16_V2C);
            const uint32_t wRank = (subIdx == 0U) ? aicIdx : (td.usedAic + aicIdx);
            const uint32_t wUnits = C1_in * N1;
            if (wUnits <= totalAiv && (wUnits > C1_in || !canContigC1) && (((16U * K2) & 15U) == 0U)) {
                if (wRank < wUnits) {
                    const uint32_t c1 = wRank / N1;
                    const uint32_t n1 = wRank - c1 * N1;
                    PackS1WBlock16x16(gmW, gmWsW, td, g, c1, n1);
                }
            } else if (canContigC1) {
#pragma clang loop unroll(disable)
                for (uint32_t c1 = wRank; c1 < C1_in; c1 += totalAiv) {
                    PackS1WContigC1(gmW, gmWsW, 0ULL, td, g, c1);
                }
            } else {
                const uint32_t wu2 = C1_in << nsShift;
                const uint32_t wWorkers = (wu2 < totalAiv) ? wu2 : totalAiv;
                if (wRank < wWorkers) {
                    HwStage1PackWWave<half, false>(gmW, gmWsW, td, g, 0U, C1_in, nSplitsW, nsShift, wRank, wWorkers, false, 0U, 0U);
                }
            }
            CrossCoreSetFlag<0x2, PIPE_MTE3>(S1D_FLAG_W_V2C);
        }
    }

    uint32_t nIdx = 0U, oh0 = 0U, segRows = 0U;
    ComputeS1DualSlice(td.N, td.H_out, td.usedAic, aicIdx, nIdx, oh0, segRows);
    const bool cfTwoTile = IsContigFlushTwoTile(td, segRows, tileRowsMax);
    const uint32_t numTiles = cfTwoTile ? 2U : ((segRows > 0U) ? ((segRows + tileRowsMax - 1U) / tileRowsMax) : 0U);
    if (segRows == 0U) {
        return;
    }

    const uint32_t planeElems = td.H_out * td.W_out;
    LocalTensor<half> ubIn[2] = {
        LocalTensor<half>(TPosition::VECCALC, 0U, 8192U),
        LocalTensor<half>(TPosition::VECCALC, 16384U, 8192U)
    };
    LocalTensor<half> ubOut[2] = {
        LocalTensor<half>(TPosition::VECCALC, 33024U, 8192U),
        LocalTensor<half>(TPosition::VECCALC, 49408U, 8192U)
    };
    const event_t evIn[2] = {EVENT_ID0, EVENT_ID1};
    const event_t evOut[2] = {EVENT_ID2, EVENT_ID3};

    uint32_t inCnt = 0U;
    uint32_t outCnt = 0U;
    uint32_t tileIdx = 0U;
    uint32_t remRows = segRows;
    uint32_t curOh = oh0;

    if (N1 == 1U && ((td.numHStrips & 0x4000U) != 0U)) {
        const uint32_t padRowStride = (planeElems + 15U) & ~15U;
        const uint32_t rowU16 = padRowStride >> 4U;
        const uint32_t rem = planeElems & 15U;
        const uint16_t tailMask = static_cast<uint16_t>((rem == 0U) ? 0xFFFFU : ((1U << rem) - 1U));
        const uint32_t numTilesCf = cfTwoTile ? 2U : numTiles;

        LocalTensor<half> ubInCf[2] = {
            LocalTensor<half>(TPosition::VECCALC, 0U, 13056U),
            LocalTensor<half>(TPosition::VECCALC, 26112U, 13056U)
        };
        LocalTensor<half> ubTrCf(TPosition::VECCALC, 52224U, 13056U);
        LocalTensor<half> ubPadCf(TPosition::VECCALC, 78336U, 14336U);
        LocalTensor<half> ubFlatCf(TPosition::VECCALC, 107008U, 14336U);
        LocalTensor<uint16_t> ubMaskCf(TPosition::VECCALC, 135680U, 1024U);

        __ubuf__ uint16_t* maskPtr = reinterpret_cast<__ubuf__ uint16_t*>(ubMaskCf.GetPhyAddr());
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
        Duplicate<uint16_t>(ubMaskCf, static_cast<uint16_t>(0xFFFFU), static_cast<int32_t>(8U * rowU16));
#else
        if ASCEND_IS_AIV {
            set_mask_norm();
            set_vector_mask(~0ULL, ~0ULL);
            vector_dup(
                reinterpret_cast<__ubuf__ int32_t*>(maskPtr), -1,
                static_cast<uint8_t>(((8U * rowU16 * 2U) + 255U) >> 8U), 1U, 1U, 8U, 0U);
        }
#endif
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID4);
        WaitFlag<HardEvent::V_S>(EVENT_ID4);
#pragma clang loop unroll(full)
        for (uint32_t c = 0U; c < 8U; ++c) {
            maskPtr[c * rowU16 + (rowU16 - 1U)] = tailMask;
        }
        SetFlag<HardEvent::S_V>(EVENT_ID4);
        WaitFlag<HardEvent::S_V>(EVENT_ID4);

        __ubuf__ half* trPtr = reinterpret_cast<__ubuf__ half*>(ubTrCf.GetPhyAddr());
        __ubuf__ half* padPtr = reinterpret_cast<__ubuf__ half*>(ubPadCf.GetPhyAddr());
        uint32_t tilePixOff = 0U;
#pragma clang loop unroll(disable)
        while (remRows > 0U) {
            const uint32_t curRows = (cfTwoTile && tileIdx == 1U) ? remRows : ((remRows < tileRowsMax) ? remRows : tileRowsMax);
            const uint32_t curPix = curRows * td.W_out;
            const uint32_t bM = (curPix + 15U) & ~15U;
            const uint32_t wsSlot = tileIdx & 1U;
            const uint64_t slotBase = static_cast<uint64_t>(aicIdx * 2U + wsSlot) * td.wsOutSlotFloats;

            CrossCoreWaitFlag<0x2>(S1D_FLAG_Y_C2V);
            const uint32_t iSlot = inCnt & 1U;
            if (inCnt >= 2U) {
                WaitFlag<HardEvent::V_MTE2>(evIn[iSlot]);
            }
            DataCopy(ubInCf[iSlot], gmWsOut[slotBase], bM * 16U);
            if (numTilesCf > 2U) {
                CrossCoreSetFlag<0x2, PIPE_MTE2>(S1D_FLAG_Y_V2C);
            }
            SetFlag<HardEvent::MTE2_V>(evIn[iSlot]);
            ++inCnt;

            WaitFlag<HardEvent::MTE2_V>(evIn[iSlot]);
            if ((tilePixOff & 15U) == 0U && (tilePixOff + bM <= padRowStride)) {
                uint64_t dstList[16];
                uint64_t srcList[16];
                __ubuf__ half* inPtr = reinterpret_cast<__ubuf__ half*>(ubInCf[iSlot].GetPhyAddr());
                const uint32_t myBaseCh = subIdx * 8U;
#pragma clang loop unroll(full)
                for (uint32_t i = 0U; i < 16U; ++i) {
                    srcList[i] = reinterpret_cast<uint64_t>(inPtr + i * 16U);
                    if (i >= myBaseCh && i < myBaseCh + 8U) {
                        dstList[i] = reinterpret_cast<uint64_t>(padPtr + (i - myBaseCh) * padRowStride + tilePixOff);
                    } else {
                        const uint32_t dCh = (i < myBaseCh) ? i : (i - 8U);
                        dstList[i] = reinterpret_cast<uint64_t>(trPtr + dCh * bM);
                    }
                }
                const uint8_t rep = static_cast<uint8_t>(bM >> 4U);
                const uint16_t dstRS = (rep == 1U) ? 0U : 1U;
                const uint16_t srcRS = (rep == 1U) ? 0U : 16U;
                TransDataTo5HD<half>(dstList, srcList, TransDataTo5HDParams(false, false, rep, dstRS, srcRS));
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE2>(evIn[iSlot]);
            } else {
                TransPx16To16xPF16(trPtr, reinterpret_cast<__ubuf__ half*>(ubInCf[iSlot].GetPhyAddr()), bM);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE2>(evIn[iSlot]);
                if ASCEND_IS_AIV {
                    copy_ubuf_to_ubuf(
                        reinterpret_cast<__ubuf__ uint16_t*>(padPtr + tilePixOff),
                        reinterpret_cast<__ubuf__ uint16_t*>(trPtr + (subIdx * 8U) * bM),
                        0, 8U, static_cast<uint16_t>(bM >> 4U), 0U,
                        static_cast<uint16_t>((padRowStride - bM) >> 4U));
                }
                PipeBarrier<PIPE_V>();
            }

            tilePixOff += curPix;
            curOh += curRows;
            remRows -= curRows;
            ++tileIdx;
        }

#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
        uint64_t rsvdCnt = 0ULL;
        GatherMask(ubFlatCf, ubPadCf, ubMaskCf, true, 8U * padRowStride, GatherMaskParams(1U, 1U, 8U, 0U), rsvdCnt);
#else
        if ASCEND_IS_AIV {
            set_mask_count();
            set_vector_mask(0ULL, static_cast<uint64_t>(8U * padRowStride));
            vreducev2(
                reinterpret_cast<__ubuf__ uint16_t*>(ubFlatCf.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint16_t*>(ubPadCf.GetPhyAddr()),
                maskPtr,
                1U, 1U, 0U, 8U, 0U);
            set_mask_norm();
            set_vector_mask(~0ULL, ~0ULL);
        }
#endif
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        const uint64_t yOffCf = (static_cast<uint64_t>(nIdx) * 16ULL + static_cast<uint64_t>(subIdx * 8U)) * planeElems;
        DataCopy(gmY[yOffCf], ubFlatCf, 8U * planeElems);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    } else if (N1 == 1U) {
        const uint32_t rowSubIdx = localW ? (1U - subIdx) : subIdx;
#pragma clang loop unroll(disable)
        while (remRows > 0U) {
            const uint32_t curRows = (remRows < tileRowsMax) ? remRows : tileRowsMax;
            const uint32_t curPix = curRows * td.W_out;
            const uint32_t bM = (curPix + 15U) & ~15U;
            const uint32_t wsSlot = tileIdx & 1U;
            const uint64_t slotBase = static_cast<uint64_t>(aicIdx * 2U + wsSlot) * td.wsOutSlotFloats;

            if (bM <= 512U) {
                CrossCoreWaitFlag<0x2>(S1D_FLAG_Y_C2V);
                const uint32_t iSlot = inCnt & 1U;
                if (inCnt >= 2U) {
                    WaitFlag<HardEvent::V_MTE2>(evIn[iSlot]);
                }
                DataCopy(ubIn[iSlot], gmWsOut[slotBase], bM * 16U);
                if (numTiles > 2U) {
                    CrossCoreSetFlag<0x2, PIPE_MTE2>(S1D_FLAG_Y_V2C);
                }
                SetFlag<HardEvent::MTE2_V>(evIn[iSlot]);
                ++inCnt;

                WaitFlag<HardEvent::MTE2_V>(evIn[iSlot]);
                const uint32_t oSlot = outCnt & 1U;
                if (outCnt >= 2U) {
                    WaitFlag<HardEvent::MTE3_V>(evOut[oSlot]);
                }
                TransPx16To16xPF16(
                    reinterpret_cast<__ubuf__ half*>(ubOut[oSlot].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ half*>(ubIn[iSlot].GetPhyAddr()),
                    bM);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE2>(evIn[iSlot]);
                SetFlag<HardEvent::V_MTE3>(evOut[oSlot]);
                WaitFlag<HardEvent::V_MTE3>(evOut[oSlot]);

                const uint32_t outBytes = curPix * 2U;
                const uint32_t srcGapBlks = ((bM * 2U) - ((outBytes + 31U) & ~31U)) >> 5U;
                const uint32_t dstGapBytes = (planeElems - curPix) * 2U;
                const uint32_t chOff = subIdx * 8U;
                const uint64_t yOff0 =
                    (static_cast<uint64_t>(nIdx) * td.C_out + static_cast<uint64_t>(chOff)) * planeElems +
                    static_cast<uint64_t>(curOh) * td.W_out;
                if (((outBytes & 31U) == 0U) && ((dstGapBytes & 31U) == 0U) &&
                    (((yOff0 * 2ULL) & 31ULL) == 0ULL) && ((dstGapBytes >> 5U) <= 65535U)) {
                    DataCopy(gmY[yOff0], ubOut[oSlot][chOff * bM],
                             DataCopyParams{8U, static_cast<uint16_t>(outBytes >> 5U),
                                            static_cast<uint16_t>(srcGapBlks), static_cast<uint16_t>(dstGapBytes >> 5U)});
                } else {
                    DataCopyPad(gmY[yOff0], ubOut[oSlot][chOff * bM],
                                DataCopyExtParams{8U, outBytes, srcGapBlks, dstGapBytes, 0U});
                }
                SetFlag<HardEvent::MTE3_V>(evOut[oSlot]);
                ++outCnt;
            } else {
                uint32_t myR0 = 0U, myRows = 0U;
                GetBalancedSlice(curRows, 2U, rowSubIdx, myR0, myRows);
                CrossCoreWaitFlag<0x2>(S1D_FLAG_Y_C2V);

                if (myRows > 0U) {
                    const uint32_t myPix = myRows * td.W_out;
                    const uint32_t myP = (myPix + 15U) & ~15U;
                    const uint32_t iSlot = inCnt & 1U;
                    if (inCnt >= 2U) {
                        WaitFlag<HardEvent::V_MTE2>(evIn[iSlot]);
                    }
                    DataCopy(ubIn[iSlot], gmWsOut[slotBase + static_cast<uint64_t>(myR0 * td.W_out) * 16U], myPix * 16U);
                    if (numTiles > 2U) {
                        CrossCoreSetFlag<0x2, PIPE_MTE2>(S1D_FLAG_Y_V2C);
                    }
                    SetFlag<HardEvent::MTE2_V>(evIn[iSlot]);
                    ++inCnt;

                    WaitFlag<HardEvent::MTE2_V>(evIn[iSlot]);
                    const uint32_t oSlot = outCnt & 1U;
                    if (outCnt >= 2U) {
                        WaitFlag<HardEvent::MTE3_V>(evOut[oSlot]);
                    }
                    TransPx16To16xPF16(
                        reinterpret_cast<__ubuf__ half*>(ubOut[oSlot].GetPhyAddr()),
                        reinterpret_cast<__ubuf__ half*>(ubIn[iSlot].GetPhyAddr()),
                        myP);
                    PipeBarrier<PIPE_V>();
                    SetFlag<HardEvent::V_MTE2>(evIn[iSlot]);
                    SetFlag<HardEvent::V_MTE3>(evOut[oSlot]);
                    WaitFlag<HardEvent::V_MTE3>(evOut[oSlot]);

                    const uint32_t outBytes = myPix * 2U;
                    const uint32_t srcGapBlks = ((myP * 2U) - ((outBytes + 31U) & ~31U)) >> 5U;
                    const uint32_t dstGapBytes = (planeElems - myPix) * 2U;
                    const uint64_t yOff0 =
                        static_cast<uint64_t>(nIdx) * td.C_out * planeElems +
                        static_cast<uint64_t>(curOh + myR0) * td.W_out;
                    if (((outBytes & 31U) == 0U) && ((dstGapBytes & 31U) == 0U) &&
                        (((yOff0 * 2ULL) & 31ULL) == 0ULL) && ((dstGapBytes >> 5U) <= 65535U)) {
                        DataCopy(gmY[yOff0], ubOut[oSlot],
                                 DataCopyParams{16U, static_cast<uint16_t>(outBytes >> 5U),
                                                static_cast<uint16_t>(srcGapBlks), static_cast<uint16_t>(dstGapBytes >> 5U)});
                    } else {
                        DataCopyPad(gmY[yOff0], ubOut[oSlot],
                                    DataCopyExtParams{16U, outBytes, srcGapBlks, dstGapBytes, 0U});
                    }
                    SetFlag<HardEvent::MTE3_V>(evOut[oSlot]);
                    ++outCnt;
                } else if (numTiles > 2U) {
                    CrossCoreSetFlag<0x2, PIPE_MTE2>(S1D_FLAG_Y_V2C);
                }
            }

            curOh += curRows;
            remRows -= curRows;
            ++tileIdx;
        }
    } else {
        uint32_t myG0 = 0U, myGCnt = 0U;
        GetBalancedSlice(N1, 2U, subIdx, myG0, myGCnt);
#pragma clang loop unroll(disable)
        while (remRows > 0U) {
            const uint32_t curRows = (remRows < tileRowsMax) ? remRows : tileRowsMax;
            const uint32_t curPix = curRows * td.W_out;
            const uint32_t bM = (curPix + 15U) & ~15U;
            const uint32_t grpElems = bM * 16U;
            const uint32_t wsSlot = tileIdx & 1U;
            const uint64_t slotBase = static_cast<uint64_t>(aicIdx * 2U + wsSlot) * td.wsOutSlotFloats;
            const uint32_t outBytes = curPix * 2U;
            const uint32_t srcGapBlks = ((bM * 2U) - ((outBytes + 31U) & ~31U)) >> 5U;
            const uint32_t dstGapBytes = (planeElems - curPix) * 2U;
            const bool alignedY = ((outBytes & 31U) == 0U) && ((dstGapBytes & 31U) == 0U) &&
                                  ((dstGapBytes >> 5U) <= 65535U);

            CrossCoreWaitFlag<0x2>(S1D_FLAG_Y_C2V);
            if (myGCnt == 0U) {
                if (numTiles > 2U) {
                    CrossCoreSetFlag<0x2, PIPE_MTE2>(S1D_FLAG_Y_V2C);
                }
            } else {
#pragma clang loop unroll(disable)
                for (uint32_t li = 0U; li < myGCnt; ++li) {
                    const uint32_t prefLim = (li == 0U) ? ((myGCnt > 1U) ? 2U : 1U) : ((li + 1U < myGCnt) ? 1U : 0U);
#pragma clang loop unroll(disable)
                    for (uint32_t pf = 0U; pf < prefLim; ++pf) {
                        const uint32_t ldLi = (li == 0U) ? pf : (li + 1U);
                        const uint32_t ldSlot = inCnt & 1U;
                        if (inCnt >= 2U) {
                            WaitFlag<HardEvent::V_MTE2>(evIn[ldSlot]);
                        }
                        DataCopy(ubIn[ldSlot], gmWsOut[slotBase + static_cast<uint64_t>(myG0 + ldLi) * grpElems], grpElems);
                        if (numTiles > 2U && ldLi + 1U == myGCnt) {
                            CrossCoreSetFlag<0x2, PIPE_MTE2>(S1D_FLAG_Y_V2C);
                        }
                        SetFlag<HardEvent::MTE2_V>(evIn[ldSlot]);
                        ++inCnt;
                    }

                    const uint32_t curSlot = (inCnt - ((li + 1U < myGCnt) ? 2U : 1U)) & 1U;
                    WaitFlag<HardEvent::MTE2_V>(evIn[curSlot]);
                    const uint32_t oSlot = outCnt & 1U;
                    if (outCnt >= 2U) {
                        WaitFlag<HardEvent::MTE3_V>(evOut[oSlot]);
                    }
                    TransPx16To16xPF16(
                        reinterpret_cast<__ubuf__ half*>(ubOut[oSlot].GetPhyAddr()),
                        reinterpret_cast<__ubuf__ half*>(ubIn[curSlot].GetPhyAddr()),
                        bM);
                    PipeBarrier<PIPE_V>();
                    SetFlag<HardEvent::V_MTE2>(evIn[curSlot]);
                    SetFlag<HardEvent::V_MTE3>(evOut[oSlot]);
                    WaitFlag<HardEvent::V_MTE3>(evOut[oSlot]);

                    const uint64_t yOff0 =
                        (static_cast<uint64_t>(nIdx) * td.C_out + static_cast<uint64_t>((myG0 + li) << 4U)) * planeElems +
                        static_cast<uint64_t>(curOh) * td.W_out;
                    if (alignedY && (((yOff0 * 2ULL) & 31ULL) == 0ULL)) {
                        DataCopy(gmY[yOff0], ubOut[oSlot],
                                 DataCopyParams{16U, static_cast<uint16_t>(outBytes >> 5U),
                                                static_cast<uint16_t>(srcGapBlks), static_cast<uint16_t>(dstGapBytes >> 5U)});
                    } else {
                        DataCopyPad(gmY[yOff0], ubOut[oSlot],
                                    DataCopyExtParams{16U, outBytes, srcGapBlks, dstGapBytes, 0U});
                    }
                    SetFlag<HardEvent::MTE3_V>(evOut[oSlot]);
                    ++outCnt;
                }
            }

            curOh += curRows;
            remRows -= curRows;
            ++tileIdx;
        }
    }

    const uint32_t remIn = (inCnt < 2U) ? inCnt : 2U;
#pragma clang loop unroll(disable)
    for (uint32_t s = 0U; s < remIn; ++s) {
        WaitFlag<HardEvent::V_MTE2>(evIn[(inCnt - 1U - s) & 1U]);
    }
    const uint32_t remOut = (outCnt < 2U) ? outCnt : 2U;
#pragma clang loop unroll(disable)
    for (uint32_t s = 0U; s < remOut; ++s) {
        WaitFlag<HardEvent::MTE3_V>(evOut[(outCnt - 1U - s) & 1U]);
    }
}

__aicore__ inline void RunS1DualConvTranspose2D(
    GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR workspace,
    const ConvTranspose2DTilingData& td)
{
    if ASCEND_IS_AIC {
        RunS1DualAic(x, b, workspace, td);
    }
    if ASCEND_IS_AIV {
        RunS1DualAiv(w, y, workspace, td);
    }
}

}

#endif
