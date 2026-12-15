#ifndef CT2D_POLY_STREAM_WEIGHTS_H
#define CT2D_POLY_STREAM_WEIGHTS_H

#include "ct2d_polyphase_mix.h"

namespace NsConvTranspose2D {

__aicore__ inline void WaitStage1WaveStreamWeightAic()
{
    CrossCoreWaitFlag<0x2>(10);
    CrossCoreSetFlag<0x0, PIPE_MTE3>(14);
    CrossCoreWaitFlag<0x0>(14);
}

struct StreamWeightWavePlan {
    uint32_t numWaves;
    uint32_t c1Beg[3];
    uint32_t c1Cnt[3];
};

struct StreamWeightAicState {
    uint32_t cStep = 0U;
    uint32_t wStep = 0U;
    uint32_t prefetchedNextW = 0U;
    uint32_t tileCounter = 0U;
    bool ev6Pending = false;
    bool evFix0Pending = false;
    bool evFix1Pending = false;
};

struct StreamWeightSegAsyncCtrl {
    bool waitWave1 = false;
    bool loadL1A = false;
    uint32_t mIssue0 = 0U;
    uint32_t loadN = 0U;
    uint32_t loadC1Base = 0U;
    uint32_t loadC1Cnt = 0U;
    uint32_t loadIh0 = 0U;
    uint32_t loadL1H = 1U;
    uint32_t loadDstElemOff = 0U;
};

static __aicore__ __attribute__((noinline)) void CopyStreamWeightWInUnalignedCold(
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

__aicore__ inline void InitStreamWeightGeomAndPlans(
    const ConvTranspose2DTilingData& td, HwSplitGeom& g, StreamWeightWavePlan& wp)
{
    g.uStride = 2U;
    g.bN = td.maxCoSub;
    g.numPhases = 4U;
    g.qH = (td.H_out + 1U) >> 1U;
    g.qW = (td.W_out + 1U) >> 1U;
    const uint8_t pR0 = static_cast<uint8_t>(static_cast<int32_t>(g.qW) - static_cast<int32_t>(td.W_in));
    const uint8_t pR1 = static_cast<uint8_t>(static_cast<int32_t>(g.qW) + 1 - static_cast<int32_t>(td.W_in));
    const uint32_t phaseElems = td.C_in * g.bN * 4U;
    const uint16_t kTot = static_cast<uint16_t>(td.C_in * 4U);

    g.phases[0].fH = 2U; g.phases[0].fW = 2U; g.phases[0].fHW = 4U; g.phases[0].dilH = 1U; g.phases[0].dilW = 1U;
    g.phases[0].padL = 1U; g.phases[0].padR = pR0; g.phases[0].padTGlobal = 1; g.phases[0].kTotal = kTot;
    g.phases[0].wPhaseElems = phaseElems; g.phases[0].wPhaseOff = 0U;

    g.phases[1].fH = 2U; g.phases[1].fW = 2U; g.phases[1].fHW = 4U; g.phases[1].dilH = 1U; g.phases[1].dilW = 1U;
    g.phases[1].padL = 0U; g.phases[1].padR = pR1; g.phases[1].padTGlobal = 1; g.phases[1].kTotal = kTot;
    g.phases[1].wPhaseElems = phaseElems; g.phases[1].wPhaseOff = phaseElems;

    g.phases[2].fH = 2U; g.phases[2].fW = 2U; g.phases[2].fHW = 4U; g.phases[2].dilH = 1U; g.phases[2].dilW = 1U;
    g.phases[2].padL = 1U; g.phases[2].padR = pR0; g.phases[2].padTGlobal = 0; g.phases[2].kTotal = kTot;
    g.phases[2].wPhaseElems = phaseElems; g.phases[2].wPhaseOff = 2U * phaseElems;

    g.phases[3].fH = 2U; g.phases[3].fW = 2U; g.phases[3].fHW = 4U; g.phases[3].dilH = 1U; g.phases[3].dilW = 1U;
    g.phases[3].padL = 0U; g.phases[3].padR = pR1; g.phases[3].padTGlobal = 0; g.phases[3].kTotal = kTot;
    g.phases[3].wPhaseElems = phaseElems; g.phases[3].wPhaseOff = 3U * phaseElems;

    g.totalWElemsPerCg = phaseElems * 4U;
    g.totalWElemsAligned = (phaseElems * 4U + 255U) & ~255U;

    const uint32_t C1_in = td.C_in >> 3U;
    if (C1_in >= 16U) {
        const uint32_t w0 = 4U;
        const uint32_t w2 = (C1_in >> 1U) & ~3U;
        const uint32_t w1 = C1_in - w0 - w2;
        wp.numWaves = 3U;
        wp.c1Beg[0] = 0U;      wp.c1Cnt[0] = w0;
        wp.c1Beg[1] = w0;      wp.c1Cnt[1] = w1;
        wp.c1Beg[2] = w0 + w1; wp.c1Cnt[2] = w2;
    } else if (C1_in >= 2U) {
        wp.numWaves = 2U;
        wp.c1Beg[0] = 0U;  wp.c1Cnt[0] = 1U;
        wp.c1Beg[1] = 1U;  wp.c1Cnt[1] = C1_in - 1U;
        wp.c1Beg[2] = 0U;  wp.c1Cnt[2] = 0U;
    } else {
        wp.numWaves = 1U;
        wp.c1Beg[0] = 0U;  wp.c1Cnt[0] = C1_in;
        wp.c1Beg[1] = 0U;  wp.c1Cnt[1] = 0U;
        wp.c1Beg[2] = 0U;  wp.c1Cnt[2] = 0U;
    }
}

__aicore__ inline void PackHorizontalWeightStripes(
    const LocalTensor<float>& dst, const LocalTensor<float>& src, uint32_t channels)
{
    if ASCEND_IS_AIV {
        const uint64_t in = reinterpret_cast<uint64_t>(src.GetPhyAddr());
        const uint64_t out = reinterpret_cast<uint64_t>(dst.GetPhyAddr());
        uint64_t srcRows[16], dstRows[16];
#pragma clang loop unroll(full)
        for (uint32_t lane = 0U; lane < 16U; ++lane) {
            srcRows[lane] = in + (lane & 7U) * channels * 64U + (lane >> 3U) * 32U;
            const uint32_t tap = (lane >> 1U) + (lane & 1U) * 8U;
            const uint32_t rev = 15U - tap;
            const uint32_t ky = rev >> 2U, kx = rev & 3U;
            const uint32_t stripe = (ky & 1U) * 8U + (ky >> 1U) * 4U + (kx >> 1U) * 2U + (kx & 1U);
            dstRows[lane] = out + stripe * channels * 32U;
        }
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
        TransDataTo5HD<float>(dstRows, srcRows,
            TransDataTo5HDParams(false, false, static_cast<uint8_t>(channels), 1U, 2U));
#else
        set_va_reg_sb(VA0, dstRows);
        set_va_reg_sb(VA1, dstRows + 8);
        set_va_reg_sb(VA2, srcRows);
        set_va_reg_sb(VA3, srcRows + 8);
        scatter_vnchwconv_b32(VA0, VA2, static_cast<uint8_t>(channels), 1U, 2U);
#endif
    }
}

static __aicore__ __attribute__((noinline)) void HwStage1PackWStreamWeightWave(
    const GlobalTensor<float>& gmW, GlobalTensor<float>& gmWsW,
    const ConvTranspose2DTilingData& td, const HwSplitGeom& g,
    uint32_t c1Begin, uint32_t c1Count,
    uint32_t aivWorkerIdx, uint32_t totalWWorkers)
{
    constexpr uint32_t C0 = 8U;
    constexpr uint32_t C0_SHIFT = 3U;
    constexpr uint32_t K2 = 16U;

    const uint32_t bN = g.bN;
    const uint32_t nsShift = ((bN >= 64U) && ((bN & 31U) == 0U)) ? 1U : 0U;
    const uint32_t nSplitsW = 1U << nsShift;
    const uint32_t subBN = bN >> nsShift;
    const uint32_t unitC1 = c1Count << nsShift;
    const uint32_t totalUnits = td.numCoGroups * unitC1;

    uint32_t u0 = 0U, uCnt = 0U;
    GetBalancedSlice(totalUnits, totalWWorkers, aivWorkerIdx, u0, uCnt);
    if (uCnt == 0U) {
        return;
    }

    const uint32_t cokElems = td.C_out * K2;
    const uint32_t subCoKElems = subBN * K2;
    const uint32_t tapElems = subBN * C0;
    const uint32_t srcGapElems = cokElems - subCoKElems;
    const uint32_t srcGapBytes = srcGapElems * 4U;
    const bool alignedW = ((subCoKElems & 7U) == 0U) && ((srcGapElems & 7U) == 0U) && ((srcGapBytes >> 5U) <= 65535U);

    LocalTensor<float> ubWIn[2] = {
        LocalTensor<float>(TPosition::VECCALC, 0U, 8192U),
        LocalTensor<float>(TPosition::VECCALC, 32768U, 8192U)
    };
    LocalTensor<float> ubWOut[2] = {
        LocalTensor<float>(TPosition::VECCALC, 98304U, 8192U),
        LocalTensor<float>(TPosition::VECCALC, 131072U, 8192U)
    };

    const event_t evWIn[2] = {EVENT_ID4, EVENT_ID5};
    const event_t evWOut[2] = {EVENT_ID6, EVENT_ID7};

    uint32_t curCg = u0 / unitC1;
    uint32_t curRem = u0 - curCg * unitC1;
    uint32_t ldCg = curCg;
    uint32_t ldRem = curRem;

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
            const uint32_t c1 = c1Begin + (ldRem >> nsShift);
            const uint32_t sIdx = ldRem & (nSplitsW - 1U);
            const uint32_t co0 = ldCg * bN + sIdx * subBN;
            const uint32_t validCo = (co0 < td.C_out) ? ((td.C_out - co0 < subBN) ? (td.C_out - co0) : subBN) : 0U;
            const uint64_t srcOff = static_cast<uint64_t>(c1 * C0) * cokElems + static_cast<uint64_t>(co0) * K2;
            if (validCo == subBN && alignedW) {
                DataCopy(
                    ubWIn[ldSlot], gmW[srcOff],
                    DataCopyParams{
                        static_cast<uint16_t>(C0),
                        static_cast<uint16_t>(subCoKElems >> C0_SHIFT),
                        static_cast<uint16_t>(srcGapBytes >> 5U),
                        0U});
            } else if (validCo > 0U) {
                CopyStreamWeightWInUnalignedCold(ubWIn[ldSlot], gmW, srcOff, validCo, subCoKElems, cokElems, K2);
            }
            SetFlag<HardEvent::MTE2_V>(evWIn[ldSlot]);
            if (++ldRem >= unitC1) {
                ldRem = 0U;
                ++ldCg;
            }
        }

        const uint32_t cg = curCg;
        const uint32_t c1 = c1Begin + (curRem >> nsShift);
        const uint32_t sIdx = curRem & (nSplitsW - 1U);
        if (++curRem >= unitC1) {
            curRem = 0U;
            ++curCg;
        }

        WaitFlag<HardEvent::MTE2_V>(evWIn[slot]);
        if (step >= 2U) {
            WaitFlag<HardEvent::MTE3_V>(evWOut[slot]);
        }
        PackHorizontalWeightStripes(ubWOut[slot], ubWIn[slot], subBN);
        SetFlag<HardEvent::V_MTE2>(evWIn[slot]);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(evWOut[slot]);
        WaitFlag<HardEvent::V_MTE3>(evWOut[slot]);

        const uint64_t cgWsBase = static_cast<uint64_t>(cg) * g.totalWElemsAligned;
        const uint32_t phElems = 8U * tapElems;
        uint32_t ubOff = 0U;
#pragma clang loop unroll(disable)
        for (uint32_t pIdx = 0U; pIdx < 4U; pIdx += 2U) {
            const HwPhaseDesc& pd = g.phases[pIdx];
            const uint64_t dstBase = cgWsBase + pd.wPhaseOff + static_cast<uint64_t>(c1 * 8U * bN) * C0;
            if (nSplitsW == 1U) {
                DataCopy(gmWsW[dstBase], ubWOut[slot][ubOff], phElems);
            } else {
                DataCopy(
                    gmWsW[dstBase + static_cast<uint64_t>(sIdx * subBN) * C0],
                    ubWOut[slot][ubOff],
                    DataCopyParams{
                        8U,
                        static_cast<uint16_t>(subBN),
                        0U,
                        static_cast<uint16_t>(bN - subBN)});
            }
            ubOff += phElems;
        }
        SetFlag<HardEvent::MTE3_V>(evWOut[slot]);
    }

#pragma clang loop unroll(disable)
    for (uint32_t s = 0U; s < ((uCnt < 2U) ? uCnt : 2U); ++s) {
        WaitFlag<HardEvent::V_MTE2>(evWIn[(uCnt - 1U - s) & 1U]);
        WaitFlag<HardEvent::MTE3_V>(evWOut[(uCnt - 1U - s) & 1U]);
    }
}

__aicore__ inline void RunPolyStreamWeightGemmSeg(
    const LocalTensor<float>& curL1A, const LocalTensor<float>& fullL1ABuf,
    const GlobalTensor<float>& gmWsW, const GlobalTensor<float>& gmWsX,
    const GlobalTensor<float>& gmWsOut, const LocalTensor<float>& c2Bias, bool useBiasBt,
    const ConvTranspose2DTilingData& td, const HwSplitGeom& g,
    uint32_t pIdx, uint32_t curBN, uint64_t curWPhaseOff, uint32_t c1Base, uint32_t curC1,
    bool initL0C, bool flushFixpipe, uint32_t cSlot,
    uint32_t nextPIdx, uint32_t nextBN, uint64_t nextWPhaseOff, uint32_t nextC1Base, uint32_t nextCurC1,
    uint32_t cgIdx, uint32_t qh0, uint32_t bM, uint32_t l1Ih0, uint32_t l1H,
    uint64_t wsOutPhaseOff, StreamWeightSegAsyncCtrl ac, StreamWeightAicState& st)
{
    constexpr uint32_t C0 = 8U;
    constexpr uint32_t C0_SHIFT = 3U;
    constexpr uint32_t L0_ELEMS = 8192U;
    constexpr uint32_t L1W_BASE = 393216U;
    constexpr uint32_t L1W_SLOT_BYTES = 32768U;
    constexpr uint32_t L1W_SLOT_ELEMS = 8192U;

    const uint32_t C1_in = td.C_in >> C0_SHIFT;
    const HwPhaseDesc& pd = g.phases[pIdx];
    const uint32_t bN = curBN;
    const uint32_t baseK = td.bK;
    const uint32_t baseKShift = (baseK == 32U) ? 5U : 4U;
    const uint32_t groupShift =
        (baseK * bN * 4U <= L1W_SLOT_ELEMS) ? 2U : ((baseK * bN * 2U <= L1W_SLOT_ELEMS) ? 1U : 0U);
    const uint32_t grpK = baseK << groupShift;
    const uint32_t grpKShift = baseKShift + groupShift;
    uint32_t stepShift = groupShift;
    while (stepShift > 0U) {
        const uint32_t tryBK = grpK >> (stepShift - 1U);
        if (bM * tryBK <= L0_ELEMS && bN * tryBK <= L0_ELEMS) {
            --stepShift;
        } else {
            break;
        }
    }
    const uint32_t subMask = (1U << stepShift) - 1U;
    const uint32_t bKShift = grpKShift - stepShift;
    const uint32_t bK = 1U << bKShift;
    const uint32_t fHW = 4U;
    const uint32_t kGlobalBase = c1Base * fHW * C0;
    const uint32_t kTotal = curC1 * fHW * C0;
    const uint32_t kSteps = (kTotal + bK - 1U) >> bKShift;
    const uint32_t nFraC0 = bN >> 4U;

    if (ac.waitWave1) {
        const uint32_t needSteps = (kSteps >= 8U) ? 4U : ((kSteps >= 4U) ? 2U : 1U);
        ac.mIssue0 = (kSteps > needSteps) ? (kSteps - needSteps) : 0U;
    } else {
        ac.mIssue0 = 0U;
    }

    const int32_t rawOff = static_cast<int32_t>(qh0) - static_cast<int32_t>(pd.padTGlobal) - static_cast<int32_t>(l1Ih0);
    const uint8_t padTop = (rawOff <= 0) ? static_cast<uint8_t>(-rawOff) : 0U;
    const uint16_t mStartPt = static_cast<uint16_t>((rawOff > 0) ? (static_cast<uint32_t>(rawOff) * (g.qW + 1U)) : 0U);

    LocalTensor<float> l0A[2] = {
        LocalTensor<float>(TPosition::A2, 0U, L0_ELEMS),
        LocalTensor<float>(TPosition::A2, 32768U, L0_ELEMS)
    };
    LocalTensor<float> l0B[2] = {
        LocalTensor<float>(TPosition::B2, 0U, L0_ELEMS),
        LocalTensor<float>(TPosition::B2, 32768U, L0_ELEMS)
    };
    LocalTensor<float> l0C(TPosition::CO1, cSlot * 65536U, 16384U);

    const event_t evL0[2] = {EVENT_ID0, EVENT_ID1};
    const event_t evW4[4] = {EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3};
    const event_t evFixM = (cSlot == 0U) ? EVENT_ID4 : EVENT_ID5;

    LoadData3DParamsV2<float> ldA;
    ldA.padList[0] = pd.padL;
    ldA.padList[1] = static_cast<uint8_t>(pd.padR + 1U);
    ldA.padList[2] = padTop;
    ldA.padList[3] = 255U;
    ldA.l1H = static_cast<uint16_t>(l1H);
    ldA.l1W = static_cast<uint16_t>(td.W_in);
    ldA.channelSize = static_cast<uint16_t>(curC1 * C0);
    ldA.mExtension = static_cast<uint16_t>(bM);
    ldA.mStartPt = mStartPt;
    ldA.strideW = 1U;
    ldA.strideH = 1U;
    ldA.filterW = 2U;
    ldA.filterH = 2U;
    ldA.dilationFilterW = 1U;
    ldA.dilationFilterH = 1U;
    ldA.enTranspose = false;
    ldA.enSmallK = false;
    ldA.padValue = 0.0f;

    const uint32_t gSteps = (kTotal + grpK - 1U) >> grpKShift;
    const uint64_t cgWsBase =
        static_cast<uint64_t>(cgIdx) * g.totalWElemsAligned + curWPhaseOff + static_cast<uint64_t>(kGlobalBase) * bN;
    const uint32_t preG = (gSteps < 4U) ? gSteps : 4U;
#pragma clang loop unroll(disable)
    for (uint32_t gIdx = st.prefetchedNextW; gIdx < preG; ++gIdx) {
        const uint32_t wSlot = st.wStep & 3U;
        if (st.wStep >= 4U) {
            WaitFlag<HardEvent::MTE1_MTE2>(evW4[wSlot]);
        }
        const uint32_t kOff = gIdx << grpKShift;
        const uint32_t curKG = (kTotal - kOff < grpK) ? (kTotal - kOff) : grpK;
        LocalTensor<float> l1B(TPosition::B1, L1W_BASE + wSlot * L1W_SLOT_BYTES, L1W_SLOT_ELEMS);
        DataCopy(l1B, gmWsW[cgWsBase + static_cast<uint64_t>(kOff) * bN], curKG * bN);
        SetFlag<HardEvent::MTE2_MTE1>(evW4[wSlot]);
        ++st.wStep;
    }
    const uint32_t startConsG = st.wStep - preG;
    st.prefetchedNextW = 0U;

    const bool hasNextWin = (nextPIdx < 4U) && (nextCurC1 > 0U);
    const uint32_t nextGroupShift = hasNextWin
        ? ((baseK * nextBN * 4U <= L1W_SLOT_ELEMS) ? 2U : ((baseK * nextBN * 2U <= L1W_SLOT_ELEMS) ? 1U : 0U))
        : 0U;
    const uint32_t nextGrpK = baseK << nextGroupShift;
    const uint32_t nextGrpKShift = baseKShift + nextGroupShift;
    const uint32_t nextKTotal = hasNextWin ? (nextCurC1 * fHW * C0) : 0U;
    const uint32_t nextGSteps = hasNextWin ? ((nextKTotal + nextGrpK - 1U) >> nextGrpKShift) : 0U;
    const uint32_t nextPreLim = (nextGSteps < 4U) ? nextGSteps : 4U;
    const uint64_t nextCgWsBase = hasNextWin
        ? (static_cast<uint64_t>(cgIdx) * g.totalWElemsAligned +
           nextWPhaseOff +
           static_cast<uint64_t>(nextC1Base * fHW * C0) * nextBN)
        : 0ULL;

    uint32_t dripLoaded = 0U;
    uint32_t dripChunk = ac.loadC1Cnt;
    if (ac.loadL1A && (kSteps > ac.mIssue0)) {
        const uint32_t availM = kSteps - ac.mIssue0;
        dripChunk = 4U;
#pragma clang loop unroll(disable)
        while (dripChunk * availM < ac.loadC1Cnt) {
            ++dripChunk;
        }
    }

#pragma clang loop unroll(disable)
    for (uint32_t m = 0U; m < kSteps; ++m) {
        const uint32_t gIdx = m >> stepShift;
        const uint32_t subM = m & subMask;
        const bool isLastInG = (subM == subMask) || (m + 1U == kSteps);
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
            LoadData(l0A[l0Slot], curL1A, ldA);
        } else {
            LoadData<float, LOAD3D_NO_RESET>(l0A[l0Slot], curL1A, ldA);
        }

        LocalTensor<float> l1B(TPosition::B1, L1W_BASE + wSlot * L1W_SLOT_BYTES, L1W_SLOT_ELEMS);
        const uint8_t rep2d = static_cast<uint8_t>((curK >> C0_SHIFT) * nFraC0);
        LoadData(l0B[l0Slot], l1B[subM * bK * bN], LoadData2DParams{0U, rep2d, 1U, 0U, 0U, false, 0U});

        SetFlag<HardEvent::MTE1_M>(evL0[l0Slot]);
        if (isLastInG) {
            SetFlag<HardEvent::MTE1_MTE2>(evW4[wSlot]);
        }

        WaitFlag<HardEvent::MTE1_M>(evL0[l0Slot]);
        if (initL0C && m == 0U) {
            if (cSlot == 0U && st.evFix0Pending) {
                WaitFlag<HardEvent::FIX_M>(EVENT_ID4);
                st.evFix0Pending = false;
            } else if (cSlot == 1U && st.evFix1Pending) {
                WaitFlag<HardEvent::FIX_M>(EVENT_ID5);
                st.evFix1Pending = false;
            }
        } else if (UsesShortAccumulator(bM, bN)) {
            PipeBarrier<PIPE_M>();
        }

        const bool firstSubM = initL0C && (m == 0U);
        const uint8_t uFlagM = flushFixpipe ? ((m + 1U == kSteps) ? 3U : 2U) : 0U;
        if (firstSubM && useBiasBt) {
            MmadParams mm{static_cast<uint16_t>(bM), static_cast<uint16_t>(bN), static_cast<uint16_t>(curK), uFlagM, false, false};
            Mmad(l0C, l0A[l0Slot], l0B[l0Slot], c2Bias, mm);
        } else {
            MmadParams mm{static_cast<uint16_t>(bM), static_cast<uint16_t>(bN), static_cast<uint16_t>(curK), uFlagM, false, firstSubM};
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
            LocalTensor<float> nl1B(TPosition::B1, L1W_BASE + nextWSlot * L1W_SLOT_BYTES, L1W_SLOT_ELEMS);
            DataCopy(nl1B, gmWsW[cgWsBase + static_cast<uint64_t>(nkOff) * bN], ncurKG * bN);
            SetFlag<HardEvent::MTE2_MTE1>(evW4[nextWSlot]);
            ++st.wStep;
        }

        if (ac.waitWave1 && m == ac.mIssue0) {
            WaitStage1WaveStreamWeightAic();
        }
        if (ac.loadL1A && m >= ac.mIssue0 && dripLoaded < ac.loadC1Cnt) {
            LocalTensor<float> nl1A = fullL1ABuf;
            const uint32_t remC1 = ac.loadC1Cnt - dripLoaded;
            const uint32_t curDrip = (remC1 < dripChunk) ? remC1 : dripChunk;
            const uint32_t elemOff = ac.loadDstElemOff + dripLoaded * ac.loadL1H * td.W_in * C0;
            CopyL1ASubWindow<float>(
                nl1A, gmWsX, C1_in, td.H_in, td.W_in,
                ac.loadN, ac.loadC1Base + dripLoaded, curDrip, ac.loadIh0, ac.loadL1H, elemOff);
            dripLoaded += curDrip;
            if (dripLoaded >= ac.loadC1Cnt) {
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
            }
        }

        if (isLastInG && !(gIdx + preG < gSteps) && (!ac.waitWave1 || m >= ac.mIssue0) && st.prefetchedNextW < nextPreLim) {
            const uint32_t nextWSlot = st.wStep & 3U;
            if (st.wStep >= 4U) {
                WaitFlag<HardEvent::MTE1_MTE2>(evW4[nextWSlot]);
            }
            const uint32_t nkOff = st.prefetchedNextW << nextGrpKShift;
            const uint32_t ncurKG = (nextKTotal - nkOff < nextGrpK) ? (nextKTotal - nkOff) : nextGrpK;
            LocalTensor<float> nl1B(TPosition::B1, L1W_BASE + nextWSlot * L1W_SLOT_BYTES, L1W_SLOT_ELEMS);
            DataCopy(nl1B, gmWsW[nextCgWsBase + static_cast<uint64_t>(nkOff) * nextBN], ncurKG * nextBN);
            SetFlag<HardEvent::MTE2_MTE1>(evW4[nextWSlot]);
            ++st.wStep;
            ++st.prefetchedNextW;
        }
    }

    if (flushFixpipe) {
        DataCopyCO12DstParams co2gm(
            static_cast<uint16_t>(bN),
            static_cast<uint16_t>(bM),
            2U * bM, bM,
            QuantMode_t::NoQuant, 0U, false, false);
        co2gm.unitFlag = 3U;
        DataCopy(gmWsOut[wsOutPhaseOff], l0C, co2gm);
        SetFlag<HardEvent::FIX_M>(evFixM);
        if (cSlot == 0U) {
            st.evFix0Pending = true;
        } else {
            st.evFix1Pending = true;
        }
    }
}

__aicore__ inline void RunPolyStreamWeightAic(
    GM_ADDR b, GM_ADDR workspace, const ConvTranspose2DTilingData& td)
{
    const uint32_t aicIdx = static_cast<uint32_t>(GetBlockIdx());
    if (aicIdx >= td.usedAic) {
        return;
    }
    SetHF32Mode(false);
    SetHF32TransMode(false);

    HwSplitGeom g;
    StreamWeightWavePlan wp;
    InitStreamWeightGeomAndPlans(td, g, wp);

    GlobalTensor<float> gmWsW, gmWsX, gmWsOut;
    gmWsW.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));
    gmWsX.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + td.wsWBytes));
    gmWsOut.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + td.wsWBytes + td.wsXBytes));

    uint32_t cgIdx = 0U, workerInCg = 0U;
    SplitCgAndWorker(aicIdx, td.numCoGroups, cgIdx, workerInCg);
    const uint32_t workersPerCg = td.numHStrips & 0xFFU;
    const uint32_t bN = g.bN;
    const uint32_t coGrp0 = cgIdx * bN;
    const uint32_t C1_in = td.C_in >> 3U;
    const uint32_t ihStepClean = td.ihStep & 0x7FFFU;

    WorkerTileIter tileIt;
    uint32_t wRow0 = 0U, wRowCnt = 0U;
    ComputeWorkerRowSlice(td.N, g.qH, workersPerCg, workerInCg, wRow0, wRowCnt);
    tileIt.Init(wRow0, wRowCnt);

    uint32_t curN = 0U, curQh0 = 0U, curQh = 0U;
    bool hasCur = tileIt.Next(g.qH, ihStepClean, curN, curQh0, curQh);
    uint32_t curIh0 = 0U, curL1H = 1U;
    if (hasCur) {
        ComputeTileIhWindow(td, g, curQh0, curQh, curIh0, curL1H);
    }

    const uint32_t validCo = (coGrp0 < td.C_out) ? ((td.C_out - coGrp0 < bN) ? (td.C_out - coGrp0) : bN) : 0U;
    const bool useBias = (td.hasBias != 0U) && (validCo > 0U);
    LocalTensor<float> c2Bias(TPosition::C2, 0U, 256U);
    if (hasCur && useBias) {
        GlobalTensor<float> gmB;
        gmB.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
        LocalTensor<float> l1BiasTmp(TPosition::C1, 0U, 256U);
        DataCopy(l1BiasTmp, gmB[coGrp0], validCo);
        DataCopy(l1BiasTmp[bN], gmB[coGrp0], validCo);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
        DataCopy(c2Bias, l1BiasTmp, validCo * 2U);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID7);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID7);
    }

    WaitStage1WaveStreamWeightAic();
    if (!hasCur) {
#pragma clang loop unroll(disable)
        for (uint32_t w = 1U; w < wp.numWaves; ++w) {
            WaitStage1WaveStreamWeightAic();
        }
        return;
    }

    constexpr uint32_t L1A_CAP_ELEMS = 98304U;
    LocalTensor<float> l1ABuf(TPosition::A1, 0U, L1A_CAP_ELEMS);
    CopyL1ASubWindow<float>(l1ABuf, gmWsX, C1_in, td.H_in, td.W_in, curN, 0U, wp.c1Cnt[0U], curIh0, curL1H, 0U);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);

    StreamWeightAicState st;

    while (hasCur) {
        const uint32_t tileIdx = st.tileCounter;
        uint32_t nextN = 0U, nextQh0 = 0U, nextQh = 0U;
        const bool hasNext = tileIt.Next(g.qH, ihStepClean, nextN, nextQh0, nextQh);
        uint32_t nextIh0 = 0U, nextL1H = 1U;
        if (hasNext) {
            ComputeTileIhWindow(td, g, nextQh0, nextQh, nextIh0, nextL1H);
        }

        const uint32_t bM = ((curQh * (g.qW + 1U)) + 15U) & ~15U;
        const uint32_t perC1Elems = curL1H * td.W_in * 8U;
        const uint32_t wsSlot = tileIdx & 1U;
        if (tileIdx >= 2U) {
            CrossCoreWaitFlag<0x2>(9);
        }
        const uint64_t slotBase = static_cast<uint64_t>(aicIdx * 2U + wsSlot) * td.wsOutSlotFloats;

        if (tileIdx > 0U) {
            if (st.ev6Pending) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
                st.ev6Pending = false;
            }
            CopyL1ASubWindow<float>(l1ABuf, gmWsX, C1_in, td.H_in, td.W_in, curN, 0U, C1_in, curIh0, curL1H, 0U);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
        }

#pragma clang loop unroll(disable)
        for (uint32_t ord = 0U; ord < 2U; ++ord) {
            const uint32_t pIdx = ord * 2U;
            const bool isLastOrd = (ord == 1U);
            const uint32_t curBN = bN * 2U;
            const uint64_t curWOff = g.phases[pIdx].wPhaseOff;
            const uint64_t phaseOff = slotBase + static_cast<uint64_t>(pIdx) * bN * bM;

            const uint32_t nextOrdPIdx = !isLastOrd ? 2U : (hasNext ? 0U : ~0U);
            const uint64_t nextOrdWOff = (!isLastOrd || hasNext) ? g.phases[nextOrdPIdx].wPhaseOff : 0ULL;
            const uint32_t nextOrdC1Cnt = (!isLastOrd || hasNext) ? C1_in : 0U;

            if (tileIdx == 0U && ord == 0U && wp.numWaves > 1U) {
#pragma clang loop unroll(disable)
                for (uint32_t ai = 0U; ai < wp.numWaves; ++ai) {
                    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
                    const bool isLastAi = (ai + 1U == wp.numWaves);
                    const uint32_t segBase = wp.c1Beg[ai];
                    const uint32_t segCnt = wp.c1Cnt[ai];
                    LocalTensor<float> curL1A(
                        TPosition::A1, (segBase * perC1Elems) << 2U, L1A_CAP_ELEMS - segBase * perC1Elems);

                    StreamWeightSegAsyncCtrl ac;
                    uint32_t nextP = pIdx;
                    uint64_t nextWOff = curWOff;
                    uint32_t nextBase = 0U;
                    uint32_t nextCnt = 0U;
                    if (!isLastAi) {
                        nextBase = wp.c1Beg[ai + 1U];
                        nextCnt = wp.c1Cnt[ai + 1U];
                        ac.waitWave1 = true;
                        ac.loadL1A = true;
                        ac.loadN = curN;
                        ac.loadC1Base = nextBase;
                        ac.loadC1Cnt = nextCnt;
                        ac.loadIh0 = curIh0;
                        ac.loadL1H = curL1H;
                        ac.loadDstElemOff = nextBase * perC1Elems;
                    } else {
                        nextP = nextOrdPIdx;
                        nextWOff = nextOrdWOff;
                        nextBase = 0U;
                        nextCnt = C1_in;
                    }

                    RunPolyStreamWeightGemmSeg(
                        curL1A, l1ABuf, gmWsW, gmWsX, gmWsOut, c2Bias, useBias, td, g,
                        pIdx, curBN, curWOff, segBase, segCnt, (ai == 0U), isLastAi, ord,
                        nextP, curBN, nextWOff, nextBase, nextCnt,
                        cgIdx, curQh0, bM, curIh0, curL1H, phaseOff, ac, st);
                }
            } else {
                if (tileIdx == 0U && ord == 0U) {
                    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
                }
                StreamWeightSegAsyncCtrl ac;
                RunPolyStreamWeightGemmSeg(
                    l1ABuf, l1ABuf, gmWsW, gmWsX, gmWsOut, c2Bias, useBias, td, g,
                    pIdx, curBN, curWOff, 0U, C1_in, true, true, ord,
                    nextOrdPIdx, curBN, nextOrdWOff, 0U, nextOrdC1Cnt,
                    cgIdx, curQh0, bM, curIh0, curL1H, phaseOff, ac, st);
            }

            if (isLastOrd) {
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
                st.ev6Pending = true;
            }
            CrossCoreSetFlag<0x2, PIPE_FIX>(8);
        }

        ++st.tileCounter;
        hasCur = hasNext;
        curN = nextN;
        curQh0 = nextQh0;
        curQh = nextQh;
        curIh0 = nextIh0;
        curL1H = nextL1H;
    }

    if (st.ev6Pending) {
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
        st.ev6Pending = false;
    }
    const event_t evW4[4] = {EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3};
    const uint32_t remW = (st.wStep < 4U) ? st.wStep : 4U;
#pragma clang loop unroll(disable)
    for (uint32_t i = 0U; i < remW; ++i) {
        WaitFlag<HardEvent::MTE1_MTE2>(evW4[(st.wStep - 1U - i) & 3U]);
    }
    const event_t evL0[2] = {EVENT_ID0, EVENT_ID1};
    const uint32_t remL0 = (st.cStep < 2U) ? st.cStep : 2U;
#pragma clang loop unroll(disable)
    for (uint32_t i = 0U; i < remL0; ++i) {
        WaitFlag<HardEvent::M_MTE1>(evL0[(st.cStep - 1U - i) & 1U]);
    }
    if (st.evFix0Pending) {
        WaitFlag<HardEvent::FIX_M>(EVENT_ID4);
    }
    if (st.evFix1Pending) {
        WaitFlag<HardEvent::FIX_M>(EVENT_ID5);
    }
    const uint32_t remWs = (st.tileCounter < 2U) ? st.tileCounter : 2U;
#pragma clang loop unroll(disable)
    for (uint32_t i = 0U; i < remWs; ++i) {
        CrossCoreWaitFlag<0x2>(9);
    }
}

__aicore__ inline void LoadStreamWeightOutputPhase(
    const LocalTensor<float>& dst, const GlobalTensor<float>& workspace, uint64_t slotBase,
    uint32_t phase, uint32_t numGrp, uint32_t group, uint32_t rows, uint32_t width)
{
    const uint32_t wsM = (rows * (width + 1U) + 15U) & ~15U;
    const uint64_t offset = slotBase + static_cast<uint64_t>(phase * numGrp + group) * wsM * 16U;
    DataCopy(dst, workspace[offset + (phase & 1U) * 16U],
             DataCopyParams{static_cast<uint16_t>(rows), static_cast<uint16_t>(width * 2U), 2U, 0U});
}

__aicore__ inline void RunPolyStreamWeightAiv(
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
    StreamWeightWavePlan wp;
    InitStreamWeightGeomAndPlans(td, g, wp);

    {
        GlobalTensor<float> gmX, gmW, gmWsW, gmWsX;
        gmW.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w));
        gmWsW.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));
        gmX.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
        gmWsX.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + td.wsWBytes));

        const uint32_t C1_in = td.C_in >> 3U;
        const uint32_t HW = td.H_in * td.W_in;
        const uint64_t wWork = static_cast<uint64_t>(td.C_out) * 128ULL;
        const uint64_t xWork = static_cast<uint64_t>(td.N) * static_cast<uint64_t>(HW) * 4ULL;
        uint32_t maxWPool = static_cast<uint32_t>((static_cast<uint64_t>(totalAiv) * wWork + ((wWork + xWork) >> 1U)) / (wWork + xWork));
        if (maxWPool < 4U) {
            maxWPool = 4U;
        }
        const uint32_t minXPool = (totalAiv >= 24U) ? 8U : 12U;
        if (totalAiv >= 16U && maxWPool > totalAiv - minXPool) {
            maxWPool = totalAiv - minXPool;
        }
        uint32_t rotOff = 0U;

        const uint32_t nsShiftW = ((g.bN >= 64U) && ((g.bN & 31U) == 0U)) ? 1U : 0U;
#pragma clang loop unroll(disable)
        for (uint32_t mw = 0U; mw < wp.numWaves; ++mw) {
            const uint32_t c1Begin = wp.c1Beg[mw];
            const uint32_t c1Count = wp.c1Cnt[mw];
            const uint32_t wTotalUnits = td.numCoGroups * (c1Count << nsShiftW);
            const bool disjWX = (maxWPool > 0U) && (totalAiv >= 16U);
            const uint32_t wPool = (wTotalUnits < maxWPool) ? wTotalUnits : maxWPool;
            const uint32_t relIdx = (aivIdx >= rotOff) ? (aivIdx - rotOff) : (aivIdx + totalAiv - rotOff);

            if (!disjWX || relIdx < wPool) {
                HwStage1PackWStreamWeightWave(
                    gmW, gmWsW, td, g, c1Begin, c1Count,
                    relIdx, disjWX ? wPool : totalAiv);
            }

            if (!disjWX || relIdx >= wPool) {
                const uint32_t xWorkerCnt = disjWX ? (totalAiv - wPool) : totalAiv;
                const uint32_t xWorker = disjWX ? (relIdx - wPool) : (totalAiv - 1U - relIdx);
                const uint32_t planes = td.N * c1Count;
                uint32_t pStep = (HW <= 1024U && ((HW & 15U) == 0U)) ? HW : 1024U;
                if (planes * 2U <= xWorkerCnt && HW >= 256U) {
                    const uint32_t cPerP = xWorkerCnt / planes;
                    const uint32_t sTry = (((HW + cPerP - 1U) / cPerP) + 15U) & ~15U;
                    pStep = (sTry < 64U) ? 64U : ((sTry > 1024U) ? 1024U : sTry);
                }
                const uint32_t pChunks = (HW + pStep - 1U) / pStep;
                HwStage1PackXWave<float>(
                    gmX, gmWsX, td, 0U, td.N, C1_in, c1Begin, c1Count,
                    0U, HW, pStep, pChunks, xWorker, xWorkerCnt);
            }

            CrossCoreSetFlag<0x2, PIPE_MTE3>(10);
            rotOff += wPool;
            if (rotOff >= totalAiv) {
                rotOff -= totalAiv;
            }
        }
    }

    GlobalTensor<float> gmWsOut, gmY;
    gmWsOut.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + td.wsWBytes + td.wsXBytes));
    gmY.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));

    uint32_t cgIdx = 0U, workerInCg = 0U;
    SplitCgAndWorker(aicIdx, td.numCoGroups, cgIdx, workerInCg);
    const uint32_t workersPerCg = td.numHStrips & 0xFFU;
    const uint32_t bN = g.bN;
    const uint32_t coGrp0 = cgIdx * bN;
    const uint32_t numGrp = bN >> 4U;
    uint32_t myGrpStart = 0U, myGrpCnt = 0U;
    GetBalancedSlice(numGrp, 2U, subIdx, myGrpStart, myGrpCnt);
    const uint32_t planeElems = td.H_out * td.W_out;
    const uint32_t ihStepClean = td.ihStep & 0x7FFFU;
    const uint32_t rowPitch = 2U * g.qW;

    LocalTensor<float> ubP2[2] = {
        LocalTensor<float>(TPosition::VECCALC, 0U, (numGrp <= 2U) ? 7168U : 6144U),
        LocalTensor<float>(TPosition::VECCALC, 24576U, 6144U)
    };
    LocalTensor<float> ubAllEvenFast(TPosition::VECCALC, 49152U, 12288U);
    LocalTensor<float> ubRowScratchFast(TPosition::VECCALC, 98304U, 4096U);
    LocalTensor<float> ubOutFastA(TPosition::VECCALC, 114688U, 8192U);
    LocalTensor<float> ubOutFastB(TPosition::VECCALC, 147456U, 8192U);

    __ubuf__ float* allEvenPtr = reinterpret_cast<__ubuf__ float*>(ubAllEvenFast.GetPhyAddr());
    __ubuf__ float* rowScratchPtr = reinterpret_cast<__ubuf__ float*>(ubRowScratchFast.GetPhyAddr());

    AivOutPipeState ost;
    const event_t evP[2] = {EVENT_ID0, EVENT_ID1};

    uint32_t wRow0 = 0U, wRowCnt = 0U;
    ComputeWorkerRowSlice(td.N, g.qH, workersPerCg, workerInCg, wRow0, wRowCnt);
    WorkerTileIter tileIt;
    tileIt.Init(wRow0, wRowCnt);

    uint32_t nIdx = 0U, qh0 = 0U, curQh = 0U;
    bool hasCur = tileIt.Next(g.qH, ihStepClean, nIdx, qh0, curQh);

    while (hasCur) {
        uint32_t nextN = 0U, nextQh0 = 0U, nextQh = 0U;
        const bool hasNext = tileIt.Next(g.qH, ihStepClean, nextN, nextQh0, nextQh);

        const uint32_t bM = ((curQh * g.qW) + 15U) & ~15U;
        const uint32_t ohStart = qh0 * 2U;
        const uint32_t ohLim = ((qh0 + curQh) * 2U < td.H_out) ? ((qh0 + curQh) * 2U) : td.H_out;
        const uint32_t flushRows = ohLim - ohStart;
        const uint16_t evenRows = static_cast<uint16_t>((flushRows + 1U) >> 1U);
        const uint16_t oddRows = static_cast<uint16_t>(flushRows >> 1U);

        const uint32_t wsSlot = ost.tileCounter & 1U;
        const uint64_t slotBase = static_cast<uint64_t>(aicIdx * 2U + wsSlot) * td.wsOutSlotFloats;
        ++ost.tileCounter;

        if (myGrpCnt == 0U || flushRows == 0U) {
            CrossCoreWaitFlag<0x2>(8);
            CrossCoreWaitFlag<0x2>(8);
            CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
        } else {
            const uint32_t planeElemsP = bM << 4U;
            const uint32_t evenBlockStride = (2U * bM) << 3U;
            const uint32_t chStride = 2U * bM;
            const uint32_t outElems = flushRows * rowPitch;

            CrossCoreWaitFlag<0x2>(8);
#pragma clang loop unroll(disable)
            for (uint32_t li = 0U; li < myGrpCnt; ++li) {
                const uint32_t prefLim = (li == 0U) ? ((myGrpCnt > 1U) ? 2U : 1U) : ((li + 1U < myGrpCnt) ? 1U : 0U);
#pragma clang loop unroll(disable)
                for (uint32_t pf = 0U; pf < prefLim; ++pf) {
                    const uint32_t ldLi = (li == 0U) ? pf : (li + 1U);
                    const uint32_t grp = myGrpStart + ldLi;
                    LoadStreamWeightOutputPhase(ubP2[ldLi], gmWsOut, slotBase, 0U, numGrp, grp, curQh, g.qW);
                    LoadStreamWeightOutputPhase(ubP2[ldLi][planeElemsP], gmWsOut, slotBase, 1U, numGrp, grp, curQh, g.qW);
                    SetFlag<HardEvent::MTE2_V>(evP[ldLi & 1U]);
                }
                WaitFlag<HardEvent::MTE2_V>(evP[li & 1U]);
                __ubuf__ float* pPtr = reinterpret_cast<__ubuf__ float*>(ubP2[li].GetPhyAddr());
                TransInterleave2Px16HalfTo8x2PF32(allEvenPtr + (2U * li) * evenBlockStride, pPtr, pPtr + planeElemsP, bM);
                TransInterleave2Px16HalfTo8x2PF32(allEvenPtr + (2U * li + 1U) * evenBlockStride, pPtr + 8U, pPtr + planeElemsP + 8U, bM);
            }
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

            CrossCoreWaitFlag<0x2>(8);
#pragma clang loop unroll(disable)
            for (uint32_t li = 0U; li < myGrpCnt; ++li) {
                if (li == 0U) {
                    const uint32_t grp0 = myGrpStart;
                    LoadStreamWeightOutputPhase(ubP2[0], gmWsOut, slotBase, 2U, numGrp, grp0, curQh, g.qW);
                    LoadStreamWeightOutputPhase(ubP2[0][planeElemsP], gmWsOut, slotBase, 3U, numGrp, grp0, curQh, g.qW);
                    if (myGrpCnt == 1U) {
                        CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
                    }
                    SetFlag<HardEvent::MTE2_V>(evP[0]);
                }
                if (li + 1U < myGrpCnt) {
                    const uint32_t ldLi = li + 1U;
                    const uint32_t grp = myGrpStart + ldLi;
                    LoadStreamWeightOutputPhase(ubP2[ldLi], gmWsOut, slotBase, 2U, numGrp, grp, curQh, g.qW);
                    LoadStreamWeightOutputPhase(ubP2[ldLi][planeElemsP], gmWsOut, slotBase, 3U, numGrp, grp, curQh, g.qW);
                    if (ldLi + 1U == myGrpCnt) {
                        CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
                    }
                    SetFlag<HardEvent::MTE2_V>(evP[ldLi & 1U]);
                }

                WaitFlag<HardEvent::MTE2_V>(evP[li & 1U]);
                __ubuf__ float* pPtr = reinterpret_cast<__ubuf__ float*>(ubP2[li].GetPhyAddr());
#pragma clang loop unroll(disable)
                for (uint32_t hh = 0U; hh < 2U; ++hh) {
                    const uint32_t coBase = coGrp0 + ((myGrpStart + li) << 4U) + (hh << 3U);
                    const uint32_t validCh = (coBase + 8U <= td.C_out) ? 8U : (coBase < td.C_out ? (td.C_out - coBase) : 0U);
                    if (validCh == 0U) {
                        continue;
                    }

                    TransInterleave2Px16HalfTo8x2PF32(rowScratchPtr, pPtr + (hh << 3U), pPtr + planeElemsP + (hh << 3U), bM);
                    PipeBarrier<PIPE_V>();

                    const uint32_t outSlot = ost.outCounter & 1U;
                    const event_t evO = (outSlot == 0U) ? EVENT_ID2 : EVENT_ID3;
                    if (ost.outCounter >= 2U) {
                        WaitFlag<HardEvent::MTE3_V>(evO);
                    }
                    LocalTensor<float>& dstF = (outSlot == 0U) ? ubOutFastA : ubOutFastB;
                    __ubuf__ uint32_t* dstBasePtr = reinterpret_cast<__ubuf__ uint32_t*>(dstF.GetPhyAddr());
                    __ubuf__ float* evenSrc = allEvenPtr + (li * 2U + hh) * evenBlockStride;

                    if ASCEND_IS_AIV {
                        JoinFloatParityRows(
                            dstBasePtr, evenSrc, rowScratchPtr,
                            validCh, rowPitch, chStride, 0U, evenRows, oddRows);
                    }
                    PipeBarrier<PIPE_V>();
                    SetFlag<HardEvent::V_MTE3>(evO);
                    WaitFlag<HardEvent::V_MTE3>(evO);

                    const uint64_t yOff0 =
                        (static_cast<uint64_t>(nIdx) * td.C_out + coBase) * planeElems + static_cast<uint64_t>(ohStart) * rowPitch;
                    DataCopy(
                        gmY[yOff0], dstF,
                        DataCopyParams{
                            static_cast<uint16_t>(validCh),
                            static_cast<uint16_t>(outElems >> 3U),
                            0U,
                            static_cast<uint16_t>((planeElems - outElems) >> 3U)});
                    SetFlag<HardEvent::MTE3_V>(evO);
                    ++ost.outCounter;
                }
            }
            if (hasNext) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }
        }

        hasCur = hasNext;
        nIdx = nextN;
        qh0 = nextQh0;
        curQh = nextQh;
    }

#pragma clang loop unroll(disable)
    for (uint32_t s = 0U; s < ((ost.outCounter < 2U) ? ost.outCounter : 2U); ++s) {
        WaitFlag<HardEvent::MTE3_V>(((ost.outCounter - 1U - s) & 1U) ? EVENT_ID3 : EVENT_ID2);
    }
}

__aicore__ inline void RunPolyphaseStreamWeightConvTranspose2D(
    GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR workspace,
    const ConvTranspose2DTilingData& td)
{
    if ASCEND_IS_AIC {
        RunPolyStreamWeightAic(b, workspace, td);
    }
    if ASCEND_IS_AIV {
        RunPolyStreamWeightAiv(x, w, y, workspace, td);
    }
}

}

#endif
