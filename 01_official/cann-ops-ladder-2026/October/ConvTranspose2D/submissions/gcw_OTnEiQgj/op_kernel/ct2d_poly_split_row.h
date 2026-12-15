#ifndef CT2D_POLY_SPLIT_ROW_H
#define CT2D_POLY_SPLIT_ROW_H

#include "ct2d_polyphase_mix.h"

namespace NsConvTranspose2D {

__aicore__ inline void WaitStage1WaveSplitRowAic()
{
    CrossCoreWaitFlag<0x2>(10);
    CrossCoreSetFlag<0x0, PIPE_MTE3>(15);
    CrossCoreWaitFlag<0x0>(15);
}

__aicore__ inline uint32_t MapSplitRowGrp16(
    uint32_t sbCur, uint32_t loc16, uint32_t halfG16, uint32_t qtrG16, uint32_t subIdx)
{
    if (sbCur <= 1U) {
        return subIdx * halfG16 + loc16;
    }
    if (sbCur == 2U) {
        const uint32_t q = (loc16 >= qtrG16) ? 1U : 0U;
        return 2U * halfG16 + (q * 2U + subIdx) * qtrG16 + (loc16 - q * qtrG16);
    }
    const uint32_t q = (sbCur == 4U) ? 1U : 0U;
    return 2U * halfG16 + (q * 2U + subIdx) * qtrG16 + loc16;
}

struct SplitRowPhasePlan {
    uint32_t bigPar;
    uint32_t smlPar;
    uint32_t pBig0;
    uint32_t pBig1;
    uint32_t pSml0;
    uint32_t pSml1;
};

__aicore__ inline void BuildSplitRowPhasePlan(const HwSplitGeom& g, SplitRowPhasePlan& pp)
{
    const uint32_t bigEvn = (g.phases[1U].fHW >= g.phases[0U].fHW) ? 1U : 0U;
    const uint32_t smlEvn = 1U - bigEvn;
    const uint32_t bigOdd = (g.phases[3U].fHW >= g.phases[2U].fHW) ? 3U : 2U;
    const uint32_t smlOdd = 5U - bigOdd;
    pp.bigPar = (g.phases[bigOdd].fHW >= g.phases[bigEvn].fHW) ? 1U : 0U;
    pp.smlPar = 1U - pp.bigPar;
    pp.pBig0 = (pp.bigPar == 1U) ? bigOdd : bigEvn;
    pp.pBig1 = (pp.bigPar == 1U) ? smlOdd : smlEvn;
    pp.pSml0 = (pp.smlPar == 0U) ? bigEvn : bigOdd;
    pp.pSml1 = (pp.smlPar == 0U) ? smlEvn : smlOdd;
}

struct SplitRowWavePlan {
    uint32_t pinC1;
    uint32_t tailC1;
    uint32_t numMw;
    uint32_t numSeg;
    uint32_t l1ABytesAvail;
    uint32_t initLoadCnt;
    uint32_t waitEv7Mask;
    uint32_t waitWaveMask;
    uint32_t waitEv6Mask;
    uint32_t setEv6Mask;
    uint32_t mwBase[4];
    uint32_t mwCnt[4];
    uint32_t segBase[8];
    uint32_t segCnt[8];
    uint32_t segL1C1[8];
    uint32_t loadBase[8];
    uint32_t loadCnt[8];
    uint32_t loadDstC1[8];
};

static __aicore__ __attribute__((noinline)) void BuildSplitRowGeomGeneralCold(
    const ConvTranspose2DTilingData& td, HwSplitGeom& g)
{
    BuildHwSplitGeom<2U>(td, g);
}

static __aicore__ __attribute__((noinline)) void CopyWInUnalignedCold(
    const LocalTensor<float>& dstUb, const GlobalTensor<float>& gmW, uint64_t srcOff,
    uint32_t validSubCo, uint32_t subCoKElems, uint32_t cokElems, uint32_t K2)
{
    const uint32_t validBytes = validSubCo * K2 * 4U;
    const uint32_t padSubBytes = ((subCoKElems + 7U) & ~7U) * 4U;
    const uint8_t rPad = static_cast<uint8_t>((padSubBytes - validBytes) >> 2U);
    DataCopyPad(
        dstUb, gmW[srcOff],
        DataCopyExtParams{8U, validBytes, (cokElems * 4U) - validBytes, 0U, 0U},
        DataCopyPadExtParams<float>{false, 0U, rPad, 0.0f});
}

__aicore__ inline void InitSplitRowGeomAndPlans(
    const ConvTranspose2DTilingData& td, HwSplitGeom& g, SplitRowPhasePlan& pp, SplitRowWavePlan& wp)
{
    if (td.kH == 3U && td.kW == 3U && td.padding == 1U && td.dilation == 1U) {
        g.uStride = 2U;
        g.bN = td.maxCoSub;
        g.numPhases = 4U;
        g.qH = (td.H_out + 1U) >> 1U;
        g.qW = (td.W_out + 1U) >> 1U;
        const uint8_t pR0 = static_cast<uint8_t>(static_cast<int32_t>(g.qW) - static_cast<int32_t>(td.W_in));
        const uint8_t pR1 = static_cast<uint8_t>(static_cast<int32_t>(g.qW) + 1 - static_cast<int32_t>(td.W_in));
        const uint32_t cBN = td.C_in * g.bN;
        constexpr uint32_t kSpec[4] = {0x00010101U, 0x01020201U, 0x03020102U, 0x05040202U};
        constexpr uint32_t kTaps[4] = {0x00000004U, 0x00000305U, 0x00000107U, 0x00020608U};
#pragma clang loop unroll(disable)
        for (uint32_t p = 0U; p < 4U; ++p) {
            const uint32_t sp = kSpec[p];
            const uint32_t tp = kTaps[p];
            const uint32_t fHW = (sp >> 16U) & 0xFFU;
            HwPhaseDesc& pd = g.phases[p];
            pd.fH = static_cast<uint8_t>(sp & 0xFFU);
            pd.fW = static_cast<uint8_t>((sp >> 8U) & 0xFFU);
            pd.fHW = static_cast<uint8_t>(fHW);
            pd.dilH = 1U;
            pd.dilW = 1U;
            pd.padL = 0U;
            pd.padR = ((p & 1U) != 0U) ? pR1 : pR0;
            pd.padTGlobal = 0;
            pd.kTotal = static_cast<uint16_t>(td.C_in * fHW);
            pd.wPhaseElems = cBN * fHW;
            pd.wPhaseOff = cBN * (sp >> 24U);
            pd.tapKIdx[0U] = static_cast<uint8_t>(tp & 0xFFU);
            pd.tapKIdx[1U] = static_cast<uint8_t>((tp >> 8U) & 0xFFU);
            pd.tapKIdx[2U] = static_cast<uint8_t>((tp >> 16U) & 0xFFU);
            pd.tapKIdx[3U] = static_cast<uint8_t>((tp >> 24U) & 0xFFU);
        }
        g.totalWElemsPerCg = cBN * 9U;
        g.totalWElemsAligned = (cBN * 9U + 255U) & ~255U;
    } else {
        BuildSplitRowGeomGeneralCold(td, g);
    }
    BuildSplitRowPhasePlan(g, pp);

    const uint32_t C1_in = td.C_in >> 3U;
    const uint32_t c1AlignK = (td.bK >> 3U) > 0U ? (td.bK >> 3U) : 1U;
    const uint32_t maxL1H = ComputeMaxTileL1H(td, g);
    const uint32_t maxPerC1Bytes = maxL1H * td.W_in * 32U;
    const bool use448KB = (td.bK * (g.bN >> 1U) * 2U <= 4096U);
    wp.l1ABytesAvail = use448KB ? 458752U : td.aux1;
    const uint32_t totalCapC1 = ((wp.l1ABytesAvail / maxPerC1Bytes) / c1AlignK) * c1AlignK;
    const uint32_t rawTail = (C1_in > totalCapC1) ? (C1_in - totalCapC1) : c1AlignK;
    wp.tailC1 = ((rawTail + c1AlignK - 1U) / c1AlignK) * c1AlignK;
    wp.pinC1 = C1_in - 2U * wp.tailC1;

#pragma clang loop unroll(disable)
    for (uint32_t i = 0U; i < 8U; ++i) {
        wp.loadBase[i] = 0U;
        wp.loadCnt[i] = 0U;
        wp.loadDstC1[i] = 0U;
    }

    const uint32_t t1Base = wp.pinC1 + wp.tailC1;
    if (wp.pinC1 >= 9U * c1AlignK) {
        const uint32_t cA = c1AlignK;
        const uint32_t lastPinCnt = 2U * cA;
        const uint32_t headPin = wp.pinC1 - lastPinCnt;
        const uint32_t w2Base = 4U * cA;
        const uint32_t w2Cnt = headPin - w2Base;
        const uint32_t s2a = ((w2Cnt >> 1U) / cA) * cA;
        const uint32_t s2b = w2Cnt - s2a;

        wp.mwBase[0] = 0U;      wp.mwCnt[0] = cA;
        wp.mwBase[1] = cA;      wp.mwCnt[1] = 3U * cA;
        wp.mwBase[2] = w2Base;  wp.mwCnt[2] = w2Cnt;
        wp.mwBase[3] = headPin; wp.mwCnt[3] = lastPinCnt + 2U * wp.tailC1;
        wp.numMw = 4U;
        wp.initLoadCnt = cA;

        const uint32_t bList[8] = {0U, cA, 2U * cA, w2Base, w2Base + s2a, wp.pinC1, headPin, t1Base};
        const uint32_t cList[8] = {cA, cA, 2U * cA, s2a, s2b, wp.tailC1, lastPinCnt, wp.tailC1};
        const uint32_t lList[8] = {0U, cA, 2U * cA, w2Base, w2Base + s2a, wp.pinC1, headPin, wp.pinC1};
#pragma clang loop unroll(disable)
        for (uint32_t i = 0U; i < 8U; ++i) {
            wp.segBase[i] = bList[i];
            wp.segCnt[i] = cList[i];
            wp.segL1C1[i] = lList[i];
        }
#pragma clang loop unroll(disable)
        for (uint32_t i = 0U; i < 4U; ++i) {
            wp.loadBase[i] = bList[i + 1U];
            wp.loadCnt[i] = cList[i + 1U];
            wp.loadDstC1[i] = bList[i + 1U];
        }
        wp.loadBase[4] = headPin; wp.loadCnt[4] = lastPinCnt + wp.tailC1; wp.loadDstC1[4] = headPin;
        wp.loadBase[6] = t1Base;  wp.loadCnt[6] = wp.tailC1;              wp.loadDstC1[6] = wp.pinC1;
        wp.numSeg = 8U;
        wp.waitEv7Mask = 0xBFU;
        wp.waitWaveMask = 0x15U;
        wp.setEv6Mask = 0x20U;
        wp.waitEv6Mask = 0x40U;
    } else if (wp.pinC1 >= 3U * c1AlignK) {
        const uint32_t lastPinCnt = c1AlignK;
        const uint32_t headPin = wp.pinC1 - lastPinCnt;
        const uint32_t w0Cnt = c1AlignK;
        const uint32_t w1Cnt = headPin - w0Cnt;

        wp.mwBase[0] = 0U;      wp.mwCnt[0] = w0Cnt;
        wp.mwBase[1] = w0Cnt;   wp.mwCnt[1] = w1Cnt;
        wp.mwBase[2] = headPin; wp.mwCnt[2] = lastPinCnt + 2U * wp.tailC1;
        wp.numMw = 3U;
        wp.initLoadCnt = w0Cnt;

        wp.segBase[0] = 0U;       wp.segCnt[0] = w0Cnt;      wp.segL1C1[0] = 0U;
        wp.loadBase[0] = w0Cnt;   wp.loadCnt[0] = w1Cnt;     wp.loadDstC1[0] = w0Cnt;
        wp.segBase[1] = w0Cnt;    wp.segCnt[1] = w1Cnt;      wp.segL1C1[1] = w0Cnt;
        wp.loadBase[1] = headPin; wp.loadCnt[1] = lastPinCnt + wp.tailC1; wp.loadDstC1[1] = headPin;
        wp.segBase[2] = wp.pinC1; wp.segCnt[2] = wp.tailC1;  wp.segL1C1[2] = wp.pinC1;
        wp.segBase[3] = headPin;  wp.segCnt[3] = lastPinCnt; wp.segL1C1[3] = headPin;
        wp.loadBase[3] = t1Base;  wp.loadCnt[3] = wp.tailC1; wp.loadDstC1[3] = wp.pinC1;
        wp.segBase[4] = t1Base;   wp.segCnt[4] = wp.tailC1;  wp.segL1C1[4] = wp.pinC1;
        wp.numSeg = 5U;
        wp.waitEv7Mask = 0x17U;
        wp.waitWaveMask = 0x03U;
        wp.setEv6Mask = 0x04U;
        wp.waitEv6Mask = 0x08U;
    } else {
        wp.mwBase[0] = 0U;     wp.mwCnt[0] = wp.pinC1 + wp.tailC1;
        wp.mwBase[1] = t1Base; wp.mwCnt[1] = wp.tailC1;
        wp.numMw = 2U;
        wp.initLoadCnt = wp.pinC1 + wp.tailC1;

        wp.segBase[0] = wp.pinC1; wp.segCnt[0] = wp.tailC1; wp.segL1C1[0] = wp.pinC1;
        wp.segBase[1] = 0U;       wp.segCnt[1] = wp.pinC1;  wp.segL1C1[1] = 0U;
        wp.loadBase[1] = t1Base;  wp.loadCnt[1] = wp.tailC1; wp.loadDstC1[1] = wp.pinC1;
        wp.segBase[2] = t1Base;   wp.segCnt[2] = wp.tailC1; wp.segL1C1[2] = wp.pinC1;
        wp.numSeg = 3U;
        wp.waitEv7Mask = 0x05U;
        wp.waitWaveMask = 0x02U;
        wp.setEv6Mask = 0x01U;
        wp.waitEv6Mask = 0x02U;
    }
}

struct SplitRowAicState {
    uint32_t cStep = 0U;
    uint32_t wStep = 0U;
    uint32_t prefetchedNextW = 0U;
    uint32_t l0cCounter = 0U;
    uint32_t tileCounter = 0U;
    bool ev6Pending = false;
    bool ev7Pending = false;
    bool evFix0Pending = false;
    bool evFix1Pending = false;
    bool evFix2Pending = false;
    bool fix0UsesUpperHalf = false;
    bool fix0UsesLastQuarter = false;
    bool fix1UsesLastQuarter = false;
};

static __aicore__ __attribute__((noinline)) void HwStage1PackWSplitRowWave(
    const GlobalTensor<float>& gmW, GlobalTensor<float>& gmWsW,
    const ConvTranspose2DTilingData& td, const HwSplitGeom& g,
    uint32_t c1Begin, uint32_t c1Count, uint32_t nhIdx,
    uint32_t splitLastPIdx, uint32_t aivWorkerIdx, uint32_t totalWWorkers)
{
    constexpr uint32_t C0 = 8U;
    constexpr uint32_t C0_SHIFT = 3U;

    const uint32_t C1_in = td.C_in >> C0_SHIFT;
    const uint32_t K2 = td.kH * td.kW;
    const uint32_t bN = g.bN;
    const uint32_t halfBN = bN >> 1U;
    const uint32_t qtrBN = bN >> 2U;
    const uint32_t subBN = halfBN;
    const uint32_t totalUnits = td.numCoGroups * c1Count;

    uint32_t u0 = 0U, uCnt = 0U;
    GetBalancedSlice(totalUnits, totalWWorkers, aivWorkerIdx, u0, uCnt);
    if (uCnt == 0U) {
        return;
    }

    const uint32_t cokElems = td.C_out * K2;
    const uint32_t subCoKElems = subBN * K2;
    const uint32_t tapSubElems = subBN * C0;
    const uint32_t srcGapElems = cokElems - subCoKElems;
    const uint32_t srcGapBytes = srcGapElems * 4U;
    const bool alignedW = ((subCoKElems & 7U) == 0U) && ((srcGapElems & 7U) == 0U) && ((srcGapBytes >> 5U) <= 65535U);
    const uint32_t transColsAligned = (subCoKElems + 15U) & ~15U;
    const uint16_t srcTapGapBlks = static_cast<uint16_t>(K2 - 1U);
    const uint32_t nhCoOff = nhIdx * halfBN;

    LocalTensor<float> ubWIn[2] = {
        LocalTensor<float>(TPosition::VECCALC, 0U, 9216U),
        LocalTensor<float>(TPosition::VECCALC, 36864U, 9216U)
    };
    LocalTensor<float> ubWTrans(TPosition::VECCALC, 73728U, 18432U);
    LocalTensor<float> ubWOut[2] = {
        LocalTensor<float>(TPosition::VECCALC, 147456U, 6144U),
        LocalTensor<float>(TPosition::VECCALC, 172032U, 6144U)
    };
    __ubuf__ float* wTransPtr = reinterpret_cast<__ubuf__ float*>(ubWTrans.GetPhyAddr());

    const event_t evWIn[2] = {EVENT_ID4, EVENT_ID5};
    const event_t evWOut[2] = {EVENT_ID6, EVENT_ID7};
    uint32_t wOutCounter = 0U;

    uint32_t curCg = u0 / c1Count;
    uint32_t curC1Loc = u0 - curCg * c1Count;
    uint32_t ldCg = curCg;
    uint32_t ldC1Loc = curC1Loc;

#pragma clang loop unroll(disable)
    for (uint32_t step = 0U; step < uCnt; ++step) {
        const uint32_t slot = step & 1U;
        const uint32_t prefLim = (step == 0U) ? ((uCnt > 1U) ? 2U : 1U) : ((step + 1U < uCnt) ? 1U : 0U);
#pragma clang loop unroll(disable)
        for (uint32_t pf = 0U; pf < prefLim; ++pf) {
            const uint32_t ldStep = (step == 0U) ? pf : (step + 1U);
            const uint32_t ldSlot = ldStep & 1U;
            if (ldStep >= 2U) {
                WaitFlag<HardEvent::V_MTE2>(evWIn[ldSlot]);
            }
            const uint32_t c1 = c1Begin + ldC1Loc;
            const uint32_t co0 = ldCg * bN + nhCoOff;
            const uint32_t validSubCo = (co0 < td.C_out) ? ((td.C_out - co0 < subBN) ? (td.C_out - co0) : subBN) : 0U;
            const uint64_t srcOff = static_cast<uint64_t>(c1 * C0) * cokElems + static_cast<uint64_t>(co0) * K2;
            if (validSubCo == subBN && alignedW) {
                DataCopy(
                    ubWIn[ldSlot], gmW[srcOff],
                    DataCopyParams{
                        static_cast<uint16_t>(C0),
                        static_cast<uint16_t>(subCoKElems >> C0_SHIFT),
                        static_cast<uint16_t>(srcGapBytes >> 5U),
                        0U});
            } else if (validSubCo > 0U) {
                CopyWInUnalignedCold(ubWIn[ldSlot], gmW, srcOff, validSubCo, subCoKElems, cokElems, K2);
            }
            SetFlag<HardEvent::MTE2_V>(evWIn[ldSlot]);
            ++ldC1Loc;
            if (ldC1Loc >= c1Count) {
                ldC1Loc = 0U;
                ++ldCg;
            }
        }

        const uint32_t cg = curCg;
        const uint32_t c1 = c1Begin + curC1Loc;
        ++curC1Loc;
        if (curC1Loc >= c1Count) {
            curC1Loc = 0U;
            ++curCg;
        }

        WaitFlag<HardEvent::MTE2_V>(evWIn[slot]);
        TransC0xPToPxC0<float>(wTransPtr, reinterpret_cast<__ubuf__ float*>(ubWIn[slot].GetPhyAddr()), transColsAligned);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(evWIn[slot]);

        const uint64_t cgWsBase = static_cast<uint64_t>(cg) * g.totalWElemsAligned;
        const bool fuseW = (K2 * tapSubElems <= 6144U);
        if (fuseW) {
            const uint32_t outSlot = wOutCounter & 1U;
            if (wOutCounter >= 2U) {
                WaitFlag<HardEvent::MTE3_V>(evWOut[outSlot]);
            }
            __ubuf__ float* wOutPtr = reinterpret_cast<__ubuf__ float*>(ubWOut[outSlot].GetPhyAddr());
            if ASCEND_IS_AIV {
                uint32_t locOff = 0U;
#pragma clang loop unroll(disable)
                for (uint32_t pIdx = 0U; pIdx < 4U; ++pIdx) {
                    const HwPhaseDesc& pd = g.phases[pIdx];
                    const uint32_t fHW = static_cast<uint32_t>(pd.fHW);
#pragma clang loop unroll(disable)
                    for (uint32_t t = 0U; t < fHW; ++t) {
                        const uint32_t kIdx = static_cast<uint32_t>(pd.tapKIdx[t]);
                        copy_ubuf_to_ubuf(
                            reinterpret_cast<__ubuf__ uint16_t*>(wOutPtr + locOff),
                            reinterpret_cast<__ubuf__ uint16_t*>(wTransPtr + kIdx * C0),
                            0,
                            static_cast<uint16_t>(subBN),
                            1U,
                            srcTapGapBlks,
                            0U);
                        locOff += tapSubElems;
                    }
                }
            }
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(evWOut[outSlot]);
            WaitFlag<HardEvent::V_MTE3>(evWOut[outSlot]);
        }
        uint32_t locOff = 0U;
#pragma clang loop unroll(disable)
        for (uint32_t pIdx = 0U; pIdx < 4U; ++pIdx) {
            const HwPhaseDesc& pd = g.phases[pIdx];
            const uint32_t fHW = static_cast<uint32_t>(pd.fHW);
            const uint32_t phElems = fHW * tapSubElems;
            const uint32_t outSlot = wOutCounter & 1U;
            const uint32_t ubOff = fuseW ? locOff : 0U;
            if (!fuseW) {
                if (wOutCounter >= 2U) {
                    WaitFlag<HardEvent::MTE3_V>(evWOut[outSlot]);
                }
                __ubuf__ float* wOutPtr = reinterpret_cast<__ubuf__ float*>(ubWOut[outSlot].GetPhyAddr());
                if ASCEND_IS_AIV {
#pragma clang loop unroll(disable)
                    for (uint32_t t = 0U; t < fHW; ++t) {
                        const uint32_t kIdx = static_cast<uint32_t>(pd.tapKIdx[t]);
                        copy_ubuf_to_ubuf(
                            reinterpret_cast<__ubuf__ uint16_t*>(wOutPtr + t * tapSubElems),
                            reinterpret_cast<__ubuf__ uint16_t*>(wTransPtr + kIdx * C0),
                            0,
                            static_cast<uint16_t>(subBN),
                            1U,
                            srcTapGapBlks,
                            0U);
                    }
                }
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(evWOut[outSlot]);
                WaitFlag<HardEvent::V_MTE3>(evWOut[outSlot]);
            }

            const bool splitQtrHi = (nhIdx != 0U) && (pIdx == splitLastPIdx);
            const uint64_t halfSpan = static_cast<uint64_t>(C1_in * fHW * halfBN) * C0;
            const uint64_t dstBase = cgWsBase + pd.wPhaseOff + nhIdx * halfSpan;
            if (!splitQtrHi) {
                DataCopy(
                    gmWsW[dstBase + static_cast<uint64_t>(c1 * fHW * halfBN) * C0],
                    ubWOut[outSlot][ubOff],
                    phElems);
            } else {
                const uint64_t dstQ0 = dstBase + static_cast<uint64_t>(c1 * fHW * qtrBN) * C0;
                const uint64_t qtrSpan = static_cast<uint64_t>(C1_in * fHW * qtrBN) * C0;
#pragma clang loop unroll(disable)
                for (uint32_t q = 0U; q < 2U; ++q) {
                    DataCopy(
                        gmWsW[dstQ0 + q * qtrSpan],
                        ubWOut[outSlot][ubOff + q * qtrBN * C0],
                        DataCopyParams{
                            static_cast<uint16_t>(fHW),
                            static_cast<uint16_t>(qtrBN),
                            static_cast<uint16_t>(qtrBN),
                            0U});
                }
            }
            if (!fuseW) {
                SetFlag<HardEvent::MTE3_V>(evWOut[outSlot]);
                ++wOutCounter;
            }
            locOff += phElems;
        }
        if (fuseW) {
            SetFlag<HardEvent::MTE3_V>(evWOut[wOutCounter & 1U]);
            ++wOutCounter;
        }
    }

#pragma clang loop unroll(disable)
    for (uint32_t s = 0U; s < ((uCnt < 2U) ? uCnt : 2U); ++s) {
        WaitFlag<HardEvent::V_MTE2>(evWIn[(uCnt - 1U - s) & 1U]);
    }
#pragma clang loop unroll(disable)
    for (uint32_t s = 0U; s < ((wOutCounter < 2U) ? wOutCounter : 2U); ++s) {
        WaitFlag<HardEvent::MTE3_V>(evWOut[(wOutCounter - 1U - s) & 1U]);
    }
}

__aicore__ inline void RunHwWinGemmStreamWF32(
    const LocalTensor<float>& l1A, const GlobalTensor<float>& gmWsW, const GlobalTensor<float>& gmWsX,
    const GlobalTensor<float>& gmWsOut, const LocalTensor<float>& c2Bias, bool useBiasBt,
    const ConvTranspose2DTilingData& td, const HwSplitGeom& g,
    uint32_t pIdx, uint32_t curBN, uint64_t curWPhaseOff, uint32_t c1Base, uint32_t curC1,
    bool initL0C, bool flushFixpipe, uint32_t cSlot, bool touchesHiL0C,
    uint32_t nextPIdx, uint32_t nextBN, uint64_t nextWPhaseOff, uint32_t nextC1Base, uint32_t nextCurC1,
    uint32_t cgIdx, uint32_t qh0, uint32_t qw0, uint32_t bM, uint32_t l1Ih0, uint32_t l1H,
    uint64_t wsOutPhaseOff, HwWinAsyncCtrl ac, uint32_t loadDstElemOff, SplitRowAicState& st)
{
    constexpr uint32_t C0 = 8U;
    constexpr uint32_t C0_SHIFT = 3U;
    constexpr uint32_t L0_ELEMS = 8192U;
    constexpr uint32_t L1W_STREAM_BASE = 458752U;
    constexpr uint32_t L1W_STREAM_SLOT_BYTES = 16384U;

    const uint32_t C1_in = td.C_in >> C0_SHIFT;
    const HwPhaseDesc& pd = g.phases[pIdx];
    const uint32_t baseK = td.bK;
    const uint32_t baseKShift = (baseK == 32U) ? 5U : 4U;
    const bool use448KB = (baseK * (g.bN >> 1U) * 2U <= 4096U);
    const uint32_t baseSlotShift = (!use448KB && td.aux1 > 0U && td.aux1 <= 393216U) ? 1U : 0U;
    const uint32_t l1WBase = baseSlotShift ? 393216U : L1W_STREAM_BASE;
    const uint32_t l1WSlotBytes = L1W_STREAM_SLOT_BYTES << baseSlotShift;
    const uint32_t l1WSlotElems = l1WSlotBytes >> 2U;
    const uint32_t stepShift = (baseK * curBN * 2U <= l1WSlotElems) ? 1U : 0U;
    const uint32_t grpK = baseK << stepShift;
    const uint32_t grpKShift = baseKShift + stepShift;
    const uint32_t bKShift = baseKShift;
    const uint32_t bK = baseK;
    const uint32_t fHW = static_cast<uint32_t>(pd.fHW);
    const uint32_t kGlobalBase = c1Base * fHW * C0;
    const uint32_t kTotal = curC1 * fHW * C0;
    const uint32_t kSteps = (kTotal + bK - 1U) >> bKShift;
    const uint32_t nFraC0 = curBN >> 4U;

    if (ac.waitWave1) {
        const uint32_t needSteps = (ac.loadC1Cnt * 7U + 4U) >> 4U;
        const uint32_t minTail = (kSteps >= 8U) ? 4U : ((kSteps >= 4U) ? 3U : 1U);
        const uint32_t tailSteps = (needSteps < minTail) ? minTail : needSteps;
        const uint32_t minHead = (kSteps >= 2U) ? 1U : 0U;
        const uint32_t rawIssue = (kSteps > tailSteps) ? (kSteps - tailSteps) : 0U;
        ac.mIssue0 = (rawIssue < minHead) ? minHead : rawIssue;
    } else {
        ac.mIssue0 = 0U;
    }

    const int32_t rawOff = static_cast<int32_t>(qh0) - static_cast<int32_t>(pd.padTGlobal) - static_cast<int32_t>(l1Ih0);
    const uint8_t padTop = (rawOff <= 0) ? static_cast<uint8_t>(-rawOff) : 0U;
    const uint16_t mStartPt = static_cast<uint16_t>(((rawOff > 0) ? (static_cast<uint32_t>(rawOff) * g.qW) : 0U) + qw0);

    LocalTensor<float> l0A[2] = {
        LocalTensor<float>(TPosition::A2, 0U, L0_ELEMS),
        LocalTensor<float>(TPosition::A2, 32768U, L0_ELEMS)
    };
    LocalTensor<float> l0B[2] = {
        LocalTensor<float>(TPosition::B2, 0U, L0_ELEMS),
        LocalTensor<float>(TPosition::B2, 32768U, L0_ELEMS)
    };
    const uint32_t l0cByteOff = (cSlot == 2U) ? 98304U : (cSlot * 65536U);
    const uint32_t l0cCapElems = (cSlot == 2U) ? 8192U : ((cSlot == 1U || !touchesHiL0C) ? 16384U : 32768U);
    LocalTensor<float> l0C(TPosition::CO1, l0cByteOff, l0cCapElems);

    const event_t evL0[2] = {EVENT_ID0, EVENT_ID1};
    const event_t evW4[4] = {EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3};
    const event_t evFixM = (cSlot == 0U) ? EVENT_ID4 : ((cSlot == 1U) ? EVENT_ID5 : EVENT_ID6);

    LoadData3DParamsV2<float> ldA;
    ldA.padList[0] = pd.padL;
    ldA.padList[1] = pd.padR;
    ldA.padList[2] = padTop;
    ldA.padList[3] = 255U;
    ldA.l1H = static_cast<uint16_t>(l1H);
    ldA.l1W = static_cast<uint16_t>(td.W_in);
    ldA.channelSize = static_cast<uint16_t>(curC1 * C0);
    ldA.mExtension = static_cast<uint16_t>(bM);
    ldA.mStartPt = mStartPt;
    ldA.strideW = 1U;
    ldA.strideH = 1U;
    ldA.filterW = pd.fW;
    ldA.filterH = pd.fH;
    ldA.dilationFilterW = pd.dilW;
    ldA.dilationFilterH = pd.dilH;
    ldA.enTranspose = false;
    ldA.enSmallK = false;
    ldA.padValue = 0.0f;

    const uint32_t gSteps = (kTotal + grpK - 1U) >> grpKShift;
    const uint64_t cgWsBase =
        static_cast<uint64_t>(cgIdx) * g.totalWElemsAligned + curWPhaseOff + static_cast<uint64_t>(kGlobalBase) * curBN;
    const uint32_t preG = (gSteps < 4U) ? gSteps : 4U;
    for (uint32_t gIdx = st.prefetchedNextW; gIdx < preG; ++gIdx) {
        const uint32_t wSlot = st.wStep & 3U;
        if (st.wStep >= 4U) {
            WaitFlag<HardEvent::MTE1_MTE2>(evW4[wSlot]);
        }
        const uint32_t kOff = gIdx << grpKShift;
        const uint32_t curKG = (kTotal - kOff < grpK) ? (kTotal - kOff) : grpK;
        LocalTensor<float> l1B(TPosition::B1, l1WBase + wSlot * l1WSlotBytes, l1WSlotElems);
        DataCopy(l1B, gmWsW[cgWsBase + static_cast<uint64_t>(kOff) * curBN], curKG * curBN);
        SetFlag<HardEvent::MTE2_MTE1>(evW4[wSlot]);
        ++st.wStep;
    }
    const uint32_t startConsG = st.wStep - preG;
    st.prefetchedNextW = 0U;

    const bool hasNextWin = (nextPIdx < 4U) && (nextCurC1 > 0U);
    const uint32_t nextGroupShift = hasNextWin ? ((baseK * nextBN * 2U <= l1WSlotElems) ? 1U : 0U) : 0U;
    const uint32_t nextGrpK = baseK << nextGroupShift;
    const uint32_t nextGrpKShift = baseKShift + nextGroupShift;
    const uint32_t nextFHW = hasNextWin ? static_cast<uint32_t>(g.phases[nextPIdx].fHW) : 0U;
    const uint32_t nextKTotal = hasNextWin ? (nextCurC1 * nextFHW * C0) : 0U;
    const uint32_t nextGSteps = hasNextWin ? ((nextKTotal + nextGrpK - 1U) >> nextGrpKShift) : 0U;
    const uint32_t nextPreLim = (nextGSteps < 4U) ? nextGSteps : 4U;
    const uint64_t nextCgWsBase = hasNextWin
        ? (static_cast<uint64_t>(cgIdx) * g.totalWElemsAligned +
           nextWPhaseOff +
           static_cast<uint64_t>(nextC1Base * nextFHW * C0) * nextBN)
        : 0ULL;

    uint32_t dripLoaded = 0U;
    uint32_t dripChunk = ac.loadC1Cnt;
    if (ac.loadL1A && (kSteps > ac.mIssue0)) {
        const uint32_t availM = kSteps - ac.mIssue0;
        dripChunk = 6U;
#pragma clang loop unroll(disable)
        while (dripChunk * availM < ac.loadC1Cnt) {
            ++dripChunk;
        }
    }

#pragma clang loop unroll(disable)
    for (uint32_t m = 0U; m < kSteps; ++m) {
        const uint32_t gIdx = m >> stepShift;
        const uint32_t subM = m & stepShift;
        const bool isLastInG = (subM == stepShift) || (m + 1U == kSteps);
        const uint32_t wSlot = (startConsG + gIdx) & 3U;
        const uint32_t l0Slot = st.cStep & 1U;
        const uint32_t kOff = m << bKShift;
        const uint32_t curK = (kTotal - kOff < bK) ? (kTotal - kOff) : bK;

        if (subM == 0U) {
            WaitFlag<HardEvent::MTE2_MTE1>(evW4[wSlot]);
        }
        if (st.cStep >= 2U) {
            WaitFlag<HardEvent::M_MTE1>(evL0[l0Slot]);
        }

        ldA.kStartPt = static_cast<uint16_t>(kOff);
        ldA.kExtension = static_cast<uint16_t>(curK);
        if (m == 0U) {
            LoadData(l0A[l0Slot], l1A, ldA);
        } else {
            LoadData<float, LOAD3D_NO_RESET>(l0A[l0Slot], l1A, ldA);
        }

        LocalTensor<float> l1B(TPosition::B1, l1WBase + wSlot * l1WSlotBytes, l1WSlotElems);
        const uint8_t rep2d = static_cast<uint8_t>((curK >> C0_SHIFT) * nFraC0);
        LoadData(l0B[l0Slot], l1B[subM * bK * curBN], LoadData2DParams{0U, rep2d, 1U, 0U, 0U, false, 0U});

        SetFlag<HardEvent::MTE1_M>(evL0[l0Slot]);
        if (isLastInG) {
            SetFlag<HardEvent::MTE1_MTE2>(evW4[wSlot]);
        }

        WaitFlag<HardEvent::MTE1_M>(evL0[l0Slot]);
        if (initL0C && m == 0U) {
            const uint32_t elems = bM * curBN;
            if (st.evFix0Pending && (cSlot == 0U || (cSlot == 1U && st.fix0UsesUpperHalf) ||
                                     (cSlot == 2U && st.fix0UsesLastQuarter))) {
                WaitFlag<HardEvent::FIX_M>(EVENT_ID4);
                st.evFix0Pending = false;
            }
            if (st.evFix1Pending && (cSlot == 1U || touchesHiL0C ||
                                     (cSlot == 2U && st.fix1UsesLastQuarter))) {
                WaitFlag<HardEvent::FIX_M>(EVENT_ID5);
                st.evFix1Pending = false;
            }
            const bool usesLastQuarter = cSlot == 2U || (cSlot == 1U ? elems > 8192U : elems > 24576U);
            if (st.evFix2Pending && usesLastQuarter) {
                WaitFlag<HardEvent::FIX_M>(EVENT_ID6);
                st.evFix2Pending = false;
            }
        } else if (UsesShortAccumulator(bM, curBN)) {
            PipeBarrier<PIPE_M>();
        }

        const bool firstSubM = initL0C && (m == 0U);
        if (firstSubM && useBiasBt) {
            MmadParams mm{static_cast<uint16_t>(bM), static_cast<uint16_t>(curBN), static_cast<uint16_t>(curK), 0U, false, false};
            Mmad(l0C, l0A[l0Slot], l0B[l0Slot], c2Bias, mm);
        } else {
            MmadParams mm{static_cast<uint16_t>(bM), static_cast<uint16_t>(curBN), static_cast<uint16_t>(curK), 0U, false, firstSubM};
            Mmad(l0C, l0A[l0Slot], l0B[l0Slot], mm);
        }
        SetFlag<HardEvent::M_MTE1>(evL0[l0Slot]);
        ++st.cStep;

        if (isLastInG && gIdx + preG < gSteps) {
            const uint32_t nextWSlot = st.wStep & 3U;
            if (st.wStep >= 4U) {
                WaitFlag<HardEvent::MTE1_MTE2>(evW4[nextWSlot]);
            }
            const uint32_t nkOff = (gIdx + preG) << grpKShift;
            const uint32_t ncurKG = (kTotal - nkOff < grpK) ? (kTotal - nkOff) : grpK;
            LocalTensor<float> nl1B(TPosition::B1, l1WBase + nextWSlot * l1WSlotBytes, l1WSlotElems);
            DataCopy(nl1B, gmWsW[cgWsBase + static_cast<uint64_t>(nkOff) * curBN], ncurKG * curBN);
            SetFlag<HardEvent::MTE2_MTE1>(evW4[nextWSlot]);
            ++st.wStep;
        }

        if ((ac.waitWave1 || ac.loadL1A) && m == ac.mIssue0) {
            if (ac.waitWave1) {
                WaitStage1WaveSplitRowAic();
            }
            if (ac.waitEv6BeforeL1A && st.ev6Pending) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
                st.ev6Pending = false;
            }
            if (ac.waitEv7BeforeL1A && st.ev7Pending) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
                st.ev7Pending = false;
            }
        }
        if (ac.loadL1A && m >= ac.mIssue0 && dripLoaded < ac.loadC1Cnt) {
            LocalTensor<float> nl1A(TPosition::A1, ac.dstL1ABase, ac.dstL1ACapElems);
            const uint32_t remC1 = ac.loadC1Cnt - dripLoaded;
            const uint32_t curDrip = (remC1 < dripChunk) ? remC1 : dripChunk;
            const uint32_t elemOff = loadDstElemOff + dripLoaded * ac.loadL1H * td.W_in * C0;
            CopyL1ASubWindow<float>(
                nl1A, gmWsX, C1_in, td.H_in, td.W_in,
                ac.loadN, ac.loadC1Base + dripLoaded, curDrip, ac.loadIh0, ac.loadL1H, elemOff);
            dripLoaded += curDrip;
            if (dripLoaded >= ac.loadC1Cnt) {
                SetFlag<HardEvent::MTE2_MTE1>(ac.setEvAfterL1A);
            }
        }

        if (isLastInG && !(gIdx + preG < gSteps) && (!ac.waitWave1 || m >= ac.mIssue0) && st.prefetchedNextW < nextPreLim) {
            const uint32_t nextWSlot = st.wStep & 3U;
            if (st.wStep >= 4U) {
                WaitFlag<HardEvent::MTE1_MTE2>(evW4[nextWSlot]);
            }
            const uint32_t nkOff = st.prefetchedNextW << nextGrpKShift;
            const uint32_t ncurKG = (nextKTotal - nkOff < nextGrpK) ? (nextKTotal - nkOff) : nextGrpK;
            LocalTensor<float> nl1B(TPosition::B1, l1WBase + nextWSlot * l1WSlotBytes, l1WSlotElems);
            DataCopy(nl1B, gmWsW[nextCgWsBase + static_cast<uint64_t>(nkOff) * nextBN], ncurKG * nextBN);
            SetFlag<HardEvent::MTE2_MTE1>(evW4[nextWSlot]);
            ++st.wStep;
            ++st.prefetchedNextW;
        }
    }

    if (flushFixpipe) {
        SetFlag<HardEvent::M_FIX>(evFixM);
        WaitFlag<HardEvent::M_FIX>(evFixM);
        DataCopyCO12DstParams co2gm(
            static_cast<uint16_t>(curBN),
            static_cast<uint16_t>(bM),
            2U * bM, bM,
            QuantMode_t::NoQuant, 0U, false, false);
        DataCopy(gmWsOut[wsOutPhaseOff], l0C, co2gm);
        SetFlag<HardEvent::FIX_M>(evFixM);
        if (cSlot == 0U) {
            st.evFix0Pending = true;
            st.fix0UsesUpperHalf = touchesHiL0C;
            st.fix0UsesLastQuarter = bM * curBN > 24576U;
        } else if (cSlot == 1U) {
            st.evFix1Pending = true;
            st.fix1UsesLastQuarter = bM * curBN > 8192U;
        } else {
            st.evFix2Pending = true;
        }
    }
}

__aicore__ inline void DecodeSplitRowStep(
    uint32_t step, const SplitRowPhasePlan& pp, const HwSplitGeom& g, uint32_t C1_in,
    uint32_t subBN, uint32_t qtrBN,
    uint32_t& pIdx, uint32_t& curBN, uint32_t& coOff, uint64_t& curWOff)
{
    uint32_t nh = 0U;
    uint32_t q = 0U;
    bool isQtr = false;
    if (step == 0U) { pIdx = pp.pBig0; nh = 0U; }
    else if (step == 1U) { pIdx = pp.pBig1; nh = 0U; }
    else if (step == 2U) { pIdx = pp.pSml0; nh = 0U; }
    else if (step == 3U) { pIdx = pp.pSml1; nh = 0U; }
    else if (step == 4U) { pIdx = pp.pBig0; nh = 1U; }
    else if (step == 5U) { pIdx = pp.pBig1; nh = 1U; }
    else if (step == 6U) { pIdx = pp.pSml0; nh = 1U; }
    else if (step == 7U) { pIdx = pp.pSml1; nh = 1U; isQtr = true; q = 0U; }
    else { pIdx = pp.pSml1; nh = 1U; isQtr = true; q = 1U; }

    curBN = isQtr ? qtrBN : subBN;
    coOff = nh * subBN + (isQtr ? (q * qtrBN) : 0U);
    const uint32_t fHW = static_cast<uint32_t>(g.phases[pIdx].fHW);
    const uint64_t halfSpan = static_cast<uint64_t>(C1_in) * fHW * 8U * subBN;
    const uint64_t qtrSpan = static_cast<uint64_t>(C1_in) * fHW * 8U * qtrBN;
    curWOff = g.phases[pIdx].wPhaseOff + nh * halfSpan + (isQtr ? (q * qtrSpan) : 0ULL);
}

__aicore__ inline void RunPolySplitRowAic(
    GM_ADDR b, GM_ADDR workspace, const ConvTranspose2DTilingData& td)
{
    const uint32_t aicIdx = static_cast<uint32_t>(GetBlockIdx());
    if (aicIdx >= td.usedAic) {
        return;
    }
    SetHF32Mode(false);
    SetHF32TransMode(false);

    HwSplitGeom g;
    SplitRowPhasePlan pp;
    SplitRowWavePlan wp;
    InitSplitRowGeomAndPlans(td, g, pp, wp);

    GlobalTensor<float> gmWsW, gmWsX, gmWsOut;
    gmWsW.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));
    gmWsX.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + td.wsWBytes));
    gmWsOut.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + td.wsWBytes + td.wsXBytes));

    uint32_t cgIdx = 0U, workerInCg = 0U;
    SplitCgAndWorker(aicIdx, td.numCoGroups, cgIdx, workerInCg);
    const uint32_t workersPerCg = td.numHStrips & 0xFFU;
    const uint32_t bN = g.bN;
    const uint32_t subBN = bN >> 1U;
    const uint32_t qtrBN = bN >> 2U;
    const uint32_t coGrp0 = cgIdx * bN;
    const uint32_t C1_in = td.C_in >> 3U;

    const uint32_t l1ACapElems = wp.l1ABytesAvail >> 2U;
    const uint32_t halfQW = g.qW >> 1U;
    const uint32_t ihStepClean = td.ihStep & 0x7FFFU;

    HalfRowTileIter hrIt;
    hrIt.Init(td.N, g.qH, workersPerCg, workerInCg, ihStepClean);
    uint32_t curN = 0U, curQh0 = 0U, curQw0 = 0U, curQh = 0U, curHr0 = 0U, curHrCnt = 0U;
    bool hasCur = hrIt.Next(halfQW, curN, curHr0, curHrCnt, curQh0, curQw0, curQh);
    uint32_t curIh0 = 0U, curL1H = 1U;
    if (hasCur) {
        ComputeTileIhWindow(td, g, curQh0, curQh, curIh0, curL1H);
    }

    SplitRowAicState st;

    const uint32_t validLo = (coGrp0 < td.C_out) ? ((td.C_out - coGrp0 < subBN) ? (td.C_out - coGrp0) : subBN) : 0U;
    const uint32_t validHi = (coGrp0 + subBN < td.C_out) ? ((td.C_out - (coGrp0 + subBN) < subBN) ? (td.C_out - (coGrp0 + subBN)) : subBN) : 0U;
    const uint32_t validHiQ1 = (coGrp0 + subBN + qtrBN < td.C_out)
        ? ((td.C_out - (coGrp0 + subBN + qtrBN) < qtrBN) ? (td.C_out - (coGrp0 + subBN + qtrBN)) : qtrBN)
        : 0U;
    const uint32_t validFull = validLo + validHi;
    const bool useBiasFull = (td.hasBias != 0U) && (validFull > 0U);
    const bool useBiasLo = (td.hasBias != 0U) && (validLo > 0U);
    const bool useBiasHi = (td.hasBias != 0U) && (validHi > 0U);
    const bool useBiasHiQ1 = (td.hasBias != 0U) && (validHiQ1 > 0U);
    LocalTensor<float> c2BiasLo(TPosition::C2, 0U, 64U);
    LocalTensor<float> c2BiasHi0(TPosition::C2, 256U, 64U);
    LocalTensor<float> c2BiasHi1(TPosition::C2, 512U, 64U);
    if (hasCur && useBiasFull) {
        GlobalTensor<float> gmB;
        gmB.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
        LocalTensor<float> l1BiasTmp(TPosition::C1, 0U, 256U);
        DataCopy(l1BiasTmp, gmB[coGrp0], validFull);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
        if (useBiasLo) {
            DataCopy(c2BiasLo, l1BiasTmp, validLo);
        }
        if (useBiasHi) {
            DataCopy(c2BiasHi0, l1BiasTmp[subBN], validHi);
        }
        if (useBiasHiQ1) {
            DataCopy(c2BiasHi1, l1BiasTmp[subBN + qtrBN], validHiQ1);
        }
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID7);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID7);
    }

    WaitStage1WaveSplitRowAic();
    if (!hasCur) {
#pragma clang loop unroll(disable)
        for (uint32_t w = 0U; w < wp.numMw; ++w) {
            WaitStage1WaveSplitRowAic();
        }
        return;
    }

    LocalTensor<float> l1ABuf(TPosition::A1, 0U, l1ACapElems);

    CopyL1ASubWindow<float>(l1ABuf, gmWsX, C1_in, td.H_in, td.W_in, curN, 0U, wp.initLoadCnt, curIh0, curL1H, 0U);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);

    while (hasCur) {
        const uint32_t tileIdx = st.tileCounter;
        uint32_t nextN = 0U, nextQh0 = 0U, nextQw0 = 0U, nextCurQh = 0U, nextHr0 = 0U, nextHrCnt = 0U;
        const bool hasNext = hrIt.Next(halfQW, nextN, nextHr0, nextHrCnt, nextQh0, nextQw0, nextCurQh);
        uint32_t nextIh0 = 0U, nextL1H = 1U;
        if (hasNext) {
            ComputeTileIhWindow(td, g, nextQh0, nextCurQh, nextIh0, nextL1H);
        }

        const uint32_t bM = curHrCnt * halfQW;
        const uint32_t l1Ih0 = curIh0;
        const uint32_t l1H = curL1H;
        const uint32_t perC1Elems = l1H * td.W_in * 8U;
        const uint32_t tailSlotBytes = (wp.pinC1 * perC1Elems) << 2U;
        const uint32_t tailCapElems = wp.tailC1 * perC1Elems;
        const uint32_t wsSlot = tileIdx & 1U;
        if (tileIdx >= 2U) {
            CrossCoreWaitFlag<0x2>(9);
        }
        const uint64_t slotBase = static_cast<uint64_t>(aicIdx * 2U + wsSlot) * td.wsOutSlotFloats;
        const bool pairFitsDualL0C = (bM * subBN <= 16384U);

        if (tileIdx > 0U) {
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
        }

#pragma clang loop unroll(disable)
        for (uint32_t step = 0U; step < 9U; ++step) {
            const bool isLastStep = (step == 8U);
            uint32_t pIdx = 0U, curBN = subBN, coOff = 0U;
            uint64_t curWOff = 0ULL;
            DecodeSplitRowStep(step, pp, g, C1_in, subBN, qtrBN, pIdx, curBN, coOff, curWOff);

            const uint64_t phaseOff = slotBase + static_cast<uint64_t>(pIdx) * bN * bM + static_cast<uint64_t>(coOff) * bM;
            const LocalTensor<float>& curBias = (coOff == 0U) ? c2BiasLo : ((coOff == subBN) ? c2BiasHi0 : c2BiasHi1);
            const bool curUseBias = (coOff == 0U) ? useBiasLo : ((coOff == subBN) ? useBiasHi : useBiasHiQ1);
            const bool useThirdL0C = isLastStep && pairFitsDualL0C && (bM * curBN <= 8192U);
            const uint32_t cSlot = useThirdL0C ? 2U : (pairFitsDualL0C ? (st.l0cCounter & 1U) : 0U);
            const bool touchesHiL0C = (cSlot == 0U) && (bM * curBN > 16384U);
            if (!useThirdL0C) {
                ++st.l0cCounter;
            }

            uint32_t nextStepPIdx = ~0U, nextStepBN = subBN, dummyCoOff = 0U;
            uint64_t nextStepWOff = 0ULL;
            if (!isLastStep) {
                DecodeSplitRowStep(step + 1U, pp, g, C1_in, subBN, qtrBN, nextStepPIdx, nextStepBN, dummyCoOff, nextStepWOff);
            } else if (hasNext) {
                DecodeSplitRowStep(0U, pp, g, C1_in, subBN, qtrBN, nextStepPIdx, nextStepBN, dummyCoOff, nextStepWOff);
            }

            if (tileIdx == 0U && step == 0U) {
#pragma clang loop unroll(disable)
                for (uint32_t ai = 0U; ai < wp.numSeg; ++ai) {
                    const uint32_t aiBit = 1U << ai;
                    if ((wp.waitEv7Mask & aiBit) != 0U) {
                        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
                    }
                    const bool isLastAi = (ai + 1U == wp.numSeg);
                    const uint32_t segBase = wp.segBase[ai];
                    const uint32_t segCnt = wp.segCnt[ai];
                    const uint32_t curL1C1 = wp.segL1C1[ai];
                    LocalTensor<float> curL1A(TPosition::A1, (curL1C1 * perC1Elems) << 2U, l1ACapElems - curL1C1 * perC1Elems);

                    HwWinAsyncCtrl ac;
                    uint32_t loadElemOff = 0U;
                    uint32_t nextP = pIdx;
                    uint32_t nextBN = curBN;
                    uint64_t nextWOff = curWOff;
                    uint32_t nextBase = 0U;
                    uint32_t nextCnt = 0U;

                    if (!isLastAi) {
                        nextBase = wp.segBase[ai + 1U];
                        nextCnt = wp.segCnt[ai + 1U];
                        const uint32_t ldCnt = wp.loadCnt[ai];
                        if (ldCnt > 0U) {
                            ac.waitWave1 = ((wp.waitWaveMask & aiBit) != 0U);
                            ac.loadL1A = true;
                            ac.waitEv6BeforeL1A = ((wp.waitEv6Mask & aiBit) != 0U);
                            ac.setEvAfterL1A = EVENT_ID7;
                            ac.dstL1ABase = 0U;
                            ac.dstL1ACapElems = l1ACapElems;
                            ac.loadN = curN;
                            ac.loadC1Base = wp.loadBase[ai];
                            ac.loadC1Cnt = ldCnt;
                            ac.loadIh0 = l1Ih0;
                            ac.loadL1H = l1H;
                            loadElemOff = wp.loadDstC1[ai] * perC1Elems;
                        }
                    } else {
                        nextP = nextStepPIdx;
                        nextBN = nextStepBN;
                        nextWOff = nextStepWOff;
                        nextBase = (wp.tailC1 == 0U) ? 0U : (wp.pinC1 + wp.tailC1);
                        nextCnt = (wp.tailC1 == 0U) ? C1_in : wp.tailC1;
                    }

                    RunHwWinGemmStreamWF32(
                        curL1A, gmWsW, gmWsX, gmWsOut, curBias, curUseBias, td, g,
                        pIdx, curBN, curWOff, segBase, segCnt, (ai == 0U), isLastAi, cSlot, touchesHiL0C,
                        nextP, nextBN, nextWOff, nextBase, nextCnt,
                        cgIdx, curQh0, curQw0, bM, l1Ih0, l1H, phaseOff, ac, loadElemOff, st);

                    if ((wp.setEv6Mask & aiBit) != 0U) {
                        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
                        st.ev6Pending = true;
                    }
                }
            } else {
                const bool fullPin = (wp.tailC1 == 0U);
                LocalTensor<float> pinL1A(TPosition::A1, 0U, wp.pinC1 * perC1Elems);
                LocalTensor<float> tailL1A(TPosition::A1, tailSlotBytes, fullPin ? 8U : tailCapElems);
                const bool revOrder = ((step & 1U) != 0U);
                const uint32_t firstBase = revOrder ? (wp.pinC1 + wp.tailC1) : wp.pinC1;
                const uint32_t lastBase  = revOrder ? wp.pinC1 : (wp.pinC1 + wp.tailC1);
                const uint32_t subLim = fullPin ? 1U : 3U;

#pragma clang loop unroll(disable)
                for (uint32_t sub = 0U; sub < subLim; ++sub) {
                    bool usePin = false;
                    uint32_t subBase = 0U;
                    uint32_t subCnt = 0U;
                    bool initL0C = false;
                    bool flushFix = false;
                    uint32_t nextP = ~0U;
                    uint32_t nextBN = curBN;
                    uint64_t nextWOff = curWOff;
                    uint32_t nextBase = 0U;
                    uint32_t nextCnt = 0U;
                    HwWinAsyncCtrl ac;

                    if (fullPin) {
                        usePin = true;
                        subBase = 0U;
                        subCnt = C1_in;
                        initL0C = true;
                        flushFix = true;
                        nextP = nextStepPIdx;
                        nextBN = nextStepBN;
                        nextWOff = nextStepWOff;
                        nextBase = 0U;
                        nextCnt = C1_in;
                        ac.waitWave1 = (tileIdx == 0U) && (step == 3U);
                    } else if (sub == 0U) {
                        usePin = false;
                        subBase = firstBase;
                        subCnt = wp.tailC1;
                        initL0C = true;
                        flushFix = false;
                        nextP = pIdx;
                        nextBase = 0U;
                        nextCnt = wp.pinC1;
                    } else if (sub == 1U) {
                        usePin = true;
                        subBase = 0U;
                        subCnt = wp.pinC1;
                        initL0C = false;
                        flushFix = false;
                        nextP = pIdx;
                        nextBase = lastBase;
                        nextCnt = wp.tailC1;
                        ac.waitWave1 = (tileIdx == 0U) && (step == 3U);
                        ac.loadL1A = true;
                        ac.waitEv6BeforeL1A = true;
                        ac.setEvAfterL1A = EVENT_ID6;
                        ac.dstL1ABase = tailSlotBytes;
                        ac.dstL1ACapElems = tailCapElems;
                        ac.loadN = curN;
                        ac.loadC1Base = lastBase;
                        ac.loadC1Cnt = wp.tailC1;
                        ac.loadIh0 = l1Ih0;
                        ac.loadL1H = l1H;
                    } else {
                        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
                        usePin = false;
                        subBase = lastBase;
                        subCnt = wp.tailC1;
                        initL0C = false;
                        flushFix = true;
                        nextP = nextStepPIdx;
                        nextBN = nextStepBN;
                        nextWOff = nextStepWOff;
                        nextBase = !isLastStep ? lastBase : wp.pinC1;
                        nextCnt  = wp.tailC1;
                    }

                    const LocalTensor<float>& useL1A = usePin ? pinL1A : tailL1A;
                    RunHwWinGemmStreamWF32(
                        useL1A, gmWsW, gmWsX, gmWsOut, curBias, curUseBias, td, g,
                        pIdx, curBN, curWOff, subBase, subCnt, initL0C, flushFix, cSlot, touchesHiL0C,
                        nextP, nextBN, nextWOff, nextBase, nextCnt,
                        cgIdx, curQh0, curQw0, bM, l1Ih0, l1H, phaseOff, ac, 0U, st);

                    if (!fullPin && sub == 0U) {
                        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
                        st.ev6Pending = true;
                    } else if (!fullPin && sub == 1U && isLastStep) {
                        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
                        st.ev7Pending = true;
                    } else if ((sub + 1U == subLim) && isLastStep) {
                        if (hasNext) {
                            if (st.ev7Pending) {
                                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
                                st.ev7Pending = false;
                            }
                            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
                            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
                            st.ev6Pending = false;
                            CopyL1ASubWindow<float>(
                                l1ABuf, gmWsX, C1_in, td.H_in, td.W_in, nextN, 0U, wp.pinC1 + wp.tailC1, nextIh0, nextL1H, 0U);
                            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
                        } else {
                            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
                            st.ev6Pending = true;
                        }
                    }
                }
            }

            if (step == 1U || step == 3U || step == 5U || step >= 6U) {
                CrossCoreSetFlag<0x2, PIPE_FIX>(8);
            }
        }

        ++st.tileCounter;
        hasCur = hasNext;
        curN = nextN;
        curQh0 = nextQh0;
        curQw0 = nextQw0;
        curQh = nextCurQh;
        curHr0 = nextHr0;
        curHrCnt = nextHrCnt;
        curIh0 = nextIh0;
        curL1H = nextL1H;
    }

    if (st.ev6Pending) {
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
        st.ev6Pending = false;
    }
    if (st.ev7Pending) {
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
        st.ev7Pending = false;
    }
    const event_t evW4[4] = {EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3};
    const uint32_t remW = (st.wStep < 4U) ? st.wStep : 4U;
    for (uint32_t i = 0U; i < remW; ++i) {
        WaitFlag<HardEvent::MTE1_MTE2>(evW4[(st.wStep - 1U - i) & 3U]);
    }
    const event_t evL0[2] = {EVENT_ID0, EVENT_ID1};
    const uint32_t remL0 = (st.cStep < 2U) ? st.cStep : 2U;
    for (uint32_t i = 0U; i < remL0; ++i) {
        WaitFlag<HardEvent::M_MTE1>(evL0[(st.cStep - 1U - i) & 1U]);
    }
    if (st.evFix0Pending) {
        WaitFlag<HardEvent::FIX_M>(EVENT_ID4);
    }
    if (st.evFix1Pending) {
        WaitFlag<HardEvent::FIX_M>(EVENT_ID5);
    }
    if (st.evFix2Pending) {
        WaitFlag<HardEvent::FIX_M>(EVENT_ID6);
    }
    const uint32_t remWs = (st.tileCounter < 2U) ? st.tileCounter : 2U;
    for (uint32_t i = 0U; i < remWs; ++i) {
        CrossCoreWaitFlag<0x2>(9);
    }
}

static __aicore__ __attribute__((noinline)) void RunPolySplitRowS3_64B(
    GM_ADDR y, GM_ADDR workspace,
    const ConvTranspose2DTilingData& td, const HwSplitGeom& g, const SplitRowPhasePlan& pp,
    uint32_t aicIdx, uint32_t subIdx)
{
    if ASCEND_IS_AIV {
        GlobalTensor<float> gmWsOut, gmY;
        gmWsOut.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + td.wsWBytes + td.wsXBytes));
        gmY.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));

        const uint32_t bN = g.bN;
        uint32_t cgIdx = 0U, workerInCg = 0U;
        SplitCgAndWorker(aicIdx, td.numCoGroups, cgIdx, workerInCg);
        const uint32_t workersPerCg = td.numHStrips & 0xFFU;
        const uint32_t coGrp0 = cgIdx * bN;
        const uint32_t planeElems = td.H_out * td.W_out;
        const uint32_t ihStepClean = td.ihStep & 0x7FFFU;

        LocalTensor<float> ubP16[2] = {
            LocalTensor<float>(TPosition::VECCALC, 0U, 7168U),
            LocalTensor<float>(TPosition::VECCALC, 28672U, 7168U)
        };
        LocalTensor<float> ubEven16(TPosition::VECCALC, 57344U, 14336U);
        LocalTensor<float> ubScratch16(TPosition::VECCALC, 114688U, 3584U);
        LocalTensor<float> ubOut16A(TPosition::VECCALC, 129024U, 7168U);
        LocalTensor<float> ubOut16B(TPosition::VECCALC, 157696U, 7168U);

        __ubuf__ float* allEvenF32Ptr = reinterpret_cast<__ubuf__ float*>(ubEven16.GetPhyAddr());
        __ubuf__ float* rowScratchPtr = reinterpret_cast<__ubuf__ float*>(ubScratch16.GetPhyAddr());

        const uint32_t numGrp16 = bN >> 4U;
        const uint32_t halfG16 = numGrp16 >> 2U;
        const uint32_t qtrG16 = halfG16 >> 1U;

        AivOutPipeState ost;
        uint32_t pChunkCounter = 0U;
        const event_t evP[2] = {EVENT_ID0, EVENT_ID1};

        HalfRowTileIter hrIt;
        hrIt.Init(td.N, g.qH, workersPerCg, workerInCg, ihStepClean);

        while (true) {
            uint32_t nIdx = 0U, hr0 = 0U, hrCnt = 0U, qh0 = 0U, dummyQw0 = 0U, curQh = 0U;
            if (!hrIt.Next(g.qW >> 1U, nIdx, hr0, hrCnt, qh0, dummyQw0, curQh)) break;

            const uint32_t bM = hrCnt * (g.qW >> 1U);
            const uint32_t ohStart = qh0 * 2U;
            const uint32_t ohLim = ((qh0 + curQh) * 2U < td.H_out) ? ((qh0 + curQh) * 2U) : td.H_out;
            const uint32_t flushRows = ohLim - ohStart;

            const uint32_t wsSlot = ost.tileCounter & 1U;
            const uint64_t slotBase = static_cast<uint64_t>(aicIdx * 2U + wsSlot) * td.wsOutSlotFloats;
            ++ost.tileCounter;

            if (halfG16 == 0U || flushRows == 0U) {
#pragma clang loop unroll(disable)
                for (uint32_t k = 0U; k < 6U; ++k) {
                    CrossCoreWaitFlag<0x2>(8);
                }
                CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
            } else {
                const uint32_t planeElems16 = bM << 4U;
                const uint32_t evenBlockStride = (2U * bM) << 3U;
                const uint32_t s0Off = (pp.pSml0 & 1U) * planeElems16;
                const uint32_t s1Off = (pp.pSml1 & 1U) * planeElems16;
                const uint32_t rowPitch = 2U * g.qW;
                const uint32_t chStride = 2U * bM;
                const bool hasHead = (hr0 & 1U) != 0U;
                const uint32_t kMid0 = hasHead ? 1U : 0U;
                const uint32_t remHr = hrCnt - kMid0;
                const uint32_t midFullQh = remHr >> 1U;
                const bool hasTail = (remHr & 1U) != 0U;
                const uint16_t useEvenRows = static_cast<uint16_t>(midFullQh);
                const uint16_t useOddRows = static_cast<uint16_t>(midFullQh);
                const uint32_t midFlushRows = midFullQh * 2U;
                const uint32_t midOhStart = ((hr0 + kMid0) >> 1U) * 2U;
                const uint32_t midChOutElems = midFlushRows * rowPitch;
                const uint32_t halfOutCols = g.qW;
                const uint16_t halfOutBlks = static_cast<uint16_t>(halfOutCols >> 3U);
                const uint32_t midOutElems = midFlushRows * td.W_out;

#pragma clang loop unroll(disable)
                for (uint32_t sb = 0U; sb < 5U; ++sb) {
                    const bool isSave = (sb == 0U || sb == 2U);
                    const uint32_t curPar = isSave ? pp.bigPar : pp.smlPar;
                    const uint32_t sbCnt16 = (sb >= 3U) ? qtrG16 : halfG16;
                    const uint32_t saveBase16 = (sb == 4U) ? qtrG16 : 0U;
                    const bool isLastSb = (sb == 4U);
                    bool preloadedSml0 = false;

                    if (sb >= 3U) {
                        if (sb == 3U) {
                            CrossCoreWaitFlag<0x2>(8);
                        }
                        const uint32_t preLim = (sbCnt16 > 1U) ? 2U : 1U;
#pragma clang loop unroll(disable)
                        for (uint32_t pf = 0U; pf < preLim; ++pf) {
                            const uint32_t ldSlot = (pChunkCounter + pf) & 1U;
                            if (pChunkCounter + pf >= 2U) {
                                WaitFlag<HardEvent::V_MTE2>(evP[ldSlot]);
                            }
                            const uint32_t grp16 = MapSplitRowGrp16(sb, pf, halfG16, qtrG16, subIdx);
                            DataCopy(
                                ubP16[ldSlot][s0Off],
                                gmWsOut[slotBase + static_cast<uint64_t>(pp.pSml0 * numGrp16 + grp16) * planeElems16],
                                planeElems16);
                        }
                        preloadedSml0 = true;
                    }

                    CrossCoreWaitFlag<0x2>(8);

                    const uint32_t pBase = curPar << 1U;
#pragma clang loop unroll(disable)
                    for (uint32_t loc16 = 0U; loc16 < sbCnt16; ++loc16) {
                        const uint32_t prefLim = (loc16 == 0U) ? ((sbCnt16 > 1U) ? 2U : 1U) : ((loc16 + 1U < sbCnt16) ? 1U : 0U);
#pragma clang loop unroll(disable)
                        for (uint32_t pf = 0U; pf < prefLim; ++pf) {
                            const uint32_t ldLoc = (loc16 == 0U) ? pf : (loc16 + 1U);
                            const uint32_t ldSlot = pChunkCounter & 1U;
                            const uint32_t grp16 = MapSplitRowGrp16(sb, ldLoc, halfG16, qtrG16, subIdx);
                            if (preloadedSml0 && loc16 == 0U) {
                                DataCopy(
                                    ubP16[ldSlot][s1Off],
                                    gmWsOut[slotBase + static_cast<uint64_t>(pp.pSml1 * numGrp16 + grp16) * planeElems16],
                                    planeElems16);
                            } else {
                                if (pChunkCounter >= 2U) {
                                    WaitFlag<HardEvent::V_MTE2>(evP[ldSlot]);
                                }
                                DataCopy(
                                    ubP16[ldSlot][0U],
                                    gmWsOut[slotBase + static_cast<uint64_t>(pBase * numGrp16 + grp16) * planeElems16],
                                    planeElems16);
                                DataCopy(
                                    ubP16[ldSlot][planeElems16],
                                    gmWsOut[slotBase + static_cast<uint64_t>((pBase + 1U) * numGrp16 + grp16) * planeElems16],
                                    planeElems16);
                            }
                            if (isLastSb && ldLoc + 1U == sbCnt16) {
                                CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
                            }
                            SetFlag<HardEvent::MTE2_V>(evP[ldSlot]);
                            ++pChunkCounter;
                        }

                        const uint32_t curSlot = (pChunkCounter - ((loc16 + 1U < sbCnt16) ? 2U : 1U)) & 1U;
                        WaitFlag<HardEvent::MTE2_V>(evP[curSlot]);
                        __ubuf__ float* pSlotPtr = reinterpret_cast<__ubuf__ float*>(ubP16[curSlot].GetPhyAddr());
                        const uint32_t grp16 = MapSplitRowGrp16(sb, loc16, halfG16, qtrG16, subIdx);
                        const uint32_t saveSlot8Base = (saveBase16 + loc16) << 1U;

                        if (isSave) {
                            TransInterleave2Px16HalfTo8x2PF32(
                                allEvenF32Ptr + saveSlot8Base * evenBlockStride,
                                pSlotPtr, pSlotPtr + planeElems16, bM);
                            TransInterleave2Px16HalfTo8x2PF32(
                                allEvenF32Ptr + (saveSlot8Base + 1U) * evenBlockStride,
                                pSlotPtr + 8U, pSlotPtr + planeElems16 + 8U, bM);
                            PipeBarrier<PIPE_V>();
                            SetFlag<HardEvent::V_MTE2>(evP[curSlot]);
                            continue;
                        }

#pragma clang loop unroll(disable)
                        for (uint32_t h = 0U; h < 2U; ++h) {
                            const uint32_t coBase = coGrp0 + (grp16 << 4U) + (h << 3U);
                            const uint32_t validCh = (coBase + 8U <= td.C_out) ? 8U : (coBase < td.C_out ? (td.C_out - coBase) : 0U);
                            if (validCh == 0U) {
                                if (h == 1U) {
                                    SetFlag<HardEvent::V_MTE2>(evP[curSlot]);
                                }
                                continue;
                            }
                            TransInterleave2Px16HalfTo8x2PF32(
                                rowScratchPtr, pSlotPtr + (h << 3U), pSlotPtr + planeElems16 + (h << 3U), bM);
                            PipeBarrier<PIPE_V>();
                            if (h == 1U) {
                                SetFlag<HardEvent::V_MTE2>(evP[curSlot]);
                            }

                            const uint32_t outSlot = ost.outCounter & 1U;
                            const event_t evO = (outSlot == 0U) ? EVENT_ID2 : EVENT_ID3;
                            if (ost.outCounter >= 2U) {
                                WaitFlag<HardEvent::MTE3_V>(evO);
                            }
                            LocalTensor<float>& dstF = (outSlot == 0U) ? ubOut16A : ubOut16B;
                            __ubuf__ uint32_t* dstBasePtr = reinterpret_cast<__ubuf__ uint32_t*>(dstF.GetPhyAddr());
                            __ubuf__ float* mySavedF32 = allEvenF32Ptr + (saveSlot8Base + h) * evenBlockStride;
                            __ubuf__ float* evenSrc = (pp.bigPar == 0U) ? mySavedF32 : rowScratchPtr;
                            __ubuf__ float* oddSrc  = (pp.bigPar == 0U) ? rowScratchPtr : mySavedF32;
                            const uint32_t htOff0 = validCh * midChOutElems;
                            const uint32_t htOff1 = htOff0 + (hasHead ? (16U * halfOutCols) : 0U);

                            if ASCEND_IS_AIV {
                                if (midFlushRows > 0U) {
                                    JoinFloatParityRows(
                                        dstBasePtr, evenSrc, oddSrc,
                                        validCh, rowPitch, chStride, kMid0 * halfOutCols,
                                        useEvenRows, useOddRows);
                                }
                                if (hasHead || hasTail) {
                                    __ubuf__ uint16_t* d16 = reinterpret_cast<__ubuf__ uint16_t*>(dstBasePtr);
                                    const uint16_t halfSrcGap = static_cast<uint16_t>((chStride - halfOutCols) >> 3U);
#pragma clang loop unroll(disable)
                                    for (uint32_t ht = 0U; ht < 2U; ++ht) {
                                        if ((ht == 0U) ? !hasHead : !hasTail) continue;
                                        const uint32_t srcOff = (ht == 0U) ? 0U : ((hrCnt - 1U) * halfOutCols);
                                        const uint32_t ubOff = (ht == 0U) ? htOff0 : htOff1;
                                        const uint32_t dstOff16 = ubOff * 2U;
                                        copy_ubuf_to_ubuf(
                                            d16 + dstOff16, reinterpret_cast<__ubuf__ uint16_t*>(evenSrc + srcOff),
                                            0, static_cast<uint16_t>(validCh), halfOutBlks, halfSrcGap, 0U);
                                        copy_ubuf_to_ubuf(
                                            d16 + dstOff16 + 16U * halfOutCols, reinterpret_cast<__ubuf__ uint16_t*>(oddSrc + srcOff),
                                            0, static_cast<uint16_t>(validCh), halfOutBlks, halfSrcGap, 0U);
                                    }
                                }
                            }
                            PipeBarrier<PIPE_V>();
                            SetFlag<HardEvent::V_MTE3>(evO);
                            WaitFlag<HardEvent::V_MTE3>(evO);

                            const uint64_t yPlane0 = (static_cast<uint64_t>(nIdx) * td.C_out + coBase) * planeElems;
                            if (midFlushRows > 0U) {
                                const uint64_t yMidOff0 = yPlane0 + static_cast<uint64_t>(midOhStart) * td.W_out;
                                const uint32_t outBlks = (midOutElems * 4U) >> 5U;
                                const uint32_t dstGapBlks = ((planeElems - midOutElems) * 4U) >> 5U;
                                DataCopy(
                                    gmY[yMidOff0], dstF,
                                    DataCopyParams{
                                        static_cast<uint16_t>(validCh),
                                        static_cast<uint16_t>(outBlks),
                                        0U,
                                        static_cast<uint16_t>(dstGapBlks)});
                            }
                            if (hasHead || hasTail) {
                                const uint16_t halfDstGap = static_cast<uint16_t>((planeElems - halfOutCols) >> 3U);
#pragma clang loop unroll(disable)
                                for (uint32_t ht = 0U; ht < 2U; ++ht) {
                                    if ((ht == 0U) ? !hasHead : !hasTail) continue;
                                    const uint32_t qhHT = (ht == 0U) ? (hr0 >> 1U) : ((hr0 + hrCnt - 1U) >> 1U);
                                    const uint32_t colOff = (ht == 0U) ? halfOutCols : 0U;
                                    const uint32_t ubOff = (ht == 0U) ? htOff0 : htOff1;
#pragma clang loop unroll(disable)
                                    for (uint32_t eo = 0U; eo < 2U; ++eo) {
                                        DataCopy(
                                            gmY[yPlane0 + static_cast<uint64_t>(2U * qhHT + eo) * rowPitch + colOff],
                                            dstF[ubOff + eo * 8U * halfOutCols],
                                            DataCopyParams{static_cast<uint16_t>(validCh), halfOutBlks, 0U, halfDstGap});
                                    }
                                }
                            }
                            SetFlag<HardEvent::MTE3_V>(evO);
                            ++ost.outCounter;
                        }
                    }
                }
            }
        }

        if (pChunkCounter >= 1U) {
            WaitFlag<HardEvent::V_MTE2>(evP[(pChunkCounter - 1U) & 1U]);
        }
        if (pChunkCounter >= 2U) {
            WaitFlag<HardEvent::V_MTE2>(evP[(pChunkCounter - 2U) & 1U]);
        }
        if (ost.outCounter >= 1U) {
            WaitFlag<HardEvent::MTE3_V>(((ost.outCounter - 1U) & 1U) ? EVENT_ID3 : EVENT_ID2);
        }
        if (ost.outCounter >= 2U) {
            WaitFlag<HardEvent::MTE3_V>(((ost.outCounter - 2U) & 1U) ? EVENT_ID3 : EVENT_ID2);
        }
    }
}

__aicore__ inline void RunPolySplitRowAiv(
    GM_ADDR x, GM_ADDR w, GM_ADDR y, GM_ADDR workspace,
    const ConvTranspose2DTilingData& td)
{
    const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t aicIdx = aivIdx >> 1U;
    const uint32_t subIdx = aivIdx & 1U;
    const uint32_t totalAiv = td.usedAic * 2U;
    if (aicIdx >= td.usedAic) {
        return;
    }

    HwSplitGeom g;
    SplitRowPhasePlan pp;
    SplitRowWavePlan wp;
    InitSplitRowGeomAndPlans(td, g, pp, wp);

    const uint32_t splitLastPIdx = pp.pSml1;

    {
        GlobalTensor<float> gmX, gmW, gmWsW, gmWsX;
        gmW.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w));
        gmWsW.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));
        gmX.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
        gmWsX.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + td.wsWBytes));

        const uint32_t C1_in = td.C_in >> 3U;
        const uint32_t HW = td.H_in * td.W_in;
        const uint32_t pixStep0 = ((td.aux2 & 0xFFFFU) > 0U) ? (td.aux2 & 0xFFFFU) : 1024U;
        const uint32_t pixChunks0 = ((td.aux3 & 0xFFFFU) > 0U) ? (td.aux3 & 0xFFFFU) : 1U;
        const uint32_t wGroups = td.numCoGroups;
        const uint32_t maxWPool = (totalAiv * 2U) / 5U;
        uint32_t rotOff = 0U;

#pragma clang loop unroll(disable)
        for (uint32_t mw = 0U; mw <= wp.numMw; ++mw) {
            const bool isNh1 = (mw == wp.numMw);
            const uint32_t c1Begin = isNh1 ? 0U : wp.mwBase[mw];
            const uint32_t c1Count = isNh1 ? C1_in : wp.mwCnt[mw];
            const uint32_t wTotalUnits = wGroups * c1Count;
            const bool disjWX = !isNh1 && (maxWPool > 0U) && (totalAiv >= 16U);
            const uint32_t relIdx = (aivIdx >= rotOff) ? (aivIdx - rotOff) : (aivIdx + totalAiv - rotOff);
            const uint32_t wPool = (wTotalUnits < maxWPool) ? wTotalUnits : maxWPool;

            if (!disjWX || relIdx < wPool) {
                HwStage1PackWSplitRowWave(
                    gmW, gmWsW, td, g, c1Begin, c1Count, isNh1 ? 1U : 0U,
                    splitLastPIdx, relIdx, disjWX ? wPool : totalAiv);
            }

            if (!isNh1 && (!disjWX || relIdx >= wPool)) {
                const uint32_t xWorkerCnt = disjWX ? (totalAiv - wPool) : totalAiv;
                const uint32_t xWorker = disjWX ? (relIdx - wPool) : (totalAiv - 1U - relIdx);
                const uint32_t planes = td.N * c1Count;
                uint32_t pStep = pixStep0;
                uint32_t pChunks = pixChunks0;
                if (planes * 4U <= xWorkerCnt && HW >= 1024U && pStep > 256U) {
                    pStep = 256U;
                    pChunks = (HW + 255U) >> 8U;
                }
                HwStage1PackXWave<float>(
                    gmX, gmWsX, td, 0U, td.N, C1_in, c1Begin, c1Count,
                    0U, HW, pStep, pChunks, xWorker, xWorkerCnt);
            }

            CrossCoreSetFlag<0x2, PIPE_MTE3>(10);
            rotOff += maxWPool;
            if (rotOff >= totalAiv) {
                rotOff -= totalAiv;
            }
        }
    }

    RunPolySplitRowS3_64B(y, workspace, td, g, pp, aicIdx, subIdx);
}

__aicore__ inline void RunPolyphaseSplitRowConvTranspose2D(
    GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR workspace,
    const ConvTranspose2DTilingData& td)
{
    if ASCEND_IS_AIC {
        RunPolySplitRowAic(b, workspace, td);
    }
    if ASCEND_IS_AIV {
        RunPolySplitRowAiv(x, w, y, workspace, td);
    }
}

}

#endif
