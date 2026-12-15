#ifndef CT2D_POLY_PINNED_H
#define CT2D_POLY_PINNED_H

#include "ct2d_polyphase_mix.h"

namespace NsConvTranspose2D {

__aicore__ inline void WaitStage1WavePinnedAic()
{
    CrossCoreWaitFlag<0x2>(10);
    CrossCoreSetFlag<0x0, PIPE_MTE3>(14);
    CrossCoreWaitFlag<0x0>(14);
}

struct PinnedPhasePlan {
    uint32_t bigPar;
    uint32_t smlPar;
    uint32_t pOrd[4];
};

struct PinnedWavePlan {
    bool splitTile0;
    uint32_t t0W0;
    uint32_t t0W1;
};

struct PinnedAicState {
    uint32_t cStep = 0U;
    uint32_t tileCounter = 0U;
    bool ev6Pending = false;
    bool ev7Pending = false;
    bool evFix0Pending = false;
    bool evFix1Pending = false;
};

struct PinnedTileIter {
    bool halfRow = false;
    HalfRowTileIter hrIt;
    WorkerTileIter fullIt;

    __aicore__ inline void Init(
        bool useHalfRow, uint32_t N, uint32_t qH, uint32_t workersPerCg, uint32_t workerInCg, uint32_t stepClean)
    {
        halfRow = useHalfRow;
        if (useHalfRow) {
            hrIt.Init(N, qH, workersPerCg, workerInCg, stepClean);
        } else {
            uint32_t wRow0 = 0U, wRowCnt = 0U;
            ComputeWorkerRowSlice(N, qH, workersPerCg, workerInCg, wRow0, wRowCnt);
            fullIt.Init(wRow0, wRowCnt);
        }
    }

    __aicore__ inline bool Next(
        uint32_t qH, uint32_t qW, uint32_t stepClean,
        uint32_t& nIdx, uint32_t& hr0, uint32_t& hrCnt, uint32_t& qh0, uint32_t& qw0, uint32_t& curQh, uint32_t& bM)
    {
        if (halfRow) {
            const uint32_t halfQW = qW >> 1U;
            if (!hrIt.Next(halfQW, nIdx, hr0, hrCnt, qh0, qw0, curQh)) {
                return false;
            }
            bM = hrCnt * halfQW;
            return true;
        }
        hr0 = 0U;
        hrCnt = 0U;
        qw0 = 0U;
        if (!fullIt.Next(qH, stepClean, nIdx, qh0, curQh)) {
            return false;
        }
        bM = ((curQh * qW) + 15U) & ~15U;
        return true;
    }
};

static __aicore__ __attribute__((noinline)) void BuildPinnedGeomGeneralCold(
    const ConvTranspose2DTilingData& td, HwSplitGeom& g)
{
    BuildHwSplitGeom<2U>(td, g);
}

static __aicore__ __attribute__((noinline)) void CopyPinnedWInUnalignedCold(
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

__aicore__ inline void CopyStaggeredL1BSlice(
    const LocalTensor<float>& l1BPinned, const GlobalTensor<float>& gmWsW,
    uint64_t cgWBase, uint32_t dstOff, uint32_t elems, uint32_t workerInCg)
{
    if (elems == 0U) {
        return;
    }
    if ((workerInCg & 1U) != 0U && elems >= 512U) {
        const uint32_t halfElems = (elems >> 1U) & ~255U;
        if (halfElems > 0U && halfElems < elems) {
            DataCopy(l1BPinned[dstOff + halfElems], gmWsW[cgWBase + dstOff + halfElems], elems - halfElems);
            DataCopy(l1BPinned[dstOff], gmWsW[cgWBase + dstOff], halfElems);
            return;
        }
    }
    DataCopy(l1BPinned[dstOff], gmWsW[cgWBase + dstOff], elems);
}

__aicore__ inline void InitPinnedGeomAndPlans(
    const ConvTranspose2DTilingData& td, HwSplitGeom& g, PinnedPhasePlan& pp, PinnedWavePlan& wp)
{
    if (td.kH == 5U && td.kW == 5U && td.padding == 2U && td.dilation == 1U) {
        g.uStride = 2U;
        g.bN = td.maxCoSub;
        g.numPhases = 4U;
        g.qH = (td.H_out + 1U) >> 1U;
        g.qW = (td.W_out + 1U) >> 1U;
        const uint8_t pR = static_cast<uint8_t>(static_cast<int32_t>(g.qW) + 1 - static_cast<int32_t>(td.W_in));
        const uint32_t cBN = td.C_in * g.bN;

        g.phases[0].fH = 3U; g.phases[0].fW = 3U; g.phases[0].fHW = 9U; g.phases[0].dilH = 1U; g.phases[0].dilW = 1U;
        g.phases[0].padL = 1U; g.phases[0].padR = pR; g.phases[0].padTGlobal = 1;
        g.phases[0].kTotal = static_cast<uint16_t>(td.C_in * 9U);
        g.phases[0].wPhaseElems = cBN * 9U; g.phases[0].wPhaseOff = 0U;
        g.phases[0].tapKIdx[0] = 24U; g.phases[0].tapKIdx[1] = 22U; g.phases[0].tapKIdx[2] = 20U;
        g.phases[0].tapKIdx[3] = 14U; g.phases[0].tapKIdx[4] = 12U; g.phases[0].tapKIdx[5] = 10U;
        g.phases[0].tapKIdx[6] = 4U;  g.phases[0].tapKIdx[7] = 2U;  g.phases[0].tapKIdx[8] = 0U;

        g.phases[1].fH = 3U; g.phases[1].fW = 2U; g.phases[1].fHW = 6U; g.phases[1].dilH = 1U; g.phases[1].dilW = 1U;
        g.phases[1].padL = 0U; g.phases[1].padR = pR; g.phases[1].padTGlobal = 1;
        g.phases[1].kTotal = static_cast<uint16_t>(td.C_in * 6U);
        g.phases[1].wPhaseElems = cBN * 6U; g.phases[1].wPhaseOff = cBN * 9U;
        g.phases[1].tapKIdx[0] = 23U; g.phases[1].tapKIdx[1] = 21U;
        g.phases[1].tapKIdx[2] = 13U; g.phases[1].tapKIdx[3] = 11U;
        g.phases[1].tapKIdx[4] = 3U;  g.phases[1].tapKIdx[5] = 1U;

        g.phases[2].fH = 2U; g.phases[2].fW = 3U; g.phases[2].fHW = 6U; g.phases[2].dilH = 1U; g.phases[2].dilW = 1U;
        g.phases[2].padL = 1U; g.phases[2].padR = pR; g.phases[2].padTGlobal = 0;
        g.phases[2].kTotal = static_cast<uint16_t>(td.C_in * 6U);
        g.phases[2].wPhaseElems = cBN * 6U; g.phases[2].wPhaseOff = cBN * 15U;
        g.phases[2].tapKIdx[0] = 19U; g.phases[2].tapKIdx[1] = 17U; g.phases[2].tapKIdx[2] = 15U;
        g.phases[2].tapKIdx[3] = 9U;  g.phases[2].tapKIdx[4] = 7U;  g.phases[2].tapKIdx[5] = 5U;

        g.phases[3].fH = 2U; g.phases[3].fW = 2U; g.phases[3].fHW = 4U; g.phases[3].dilH = 1U; g.phases[3].dilW = 1U;
        g.phases[3].padL = 0U; g.phases[3].padR = pR; g.phases[3].padTGlobal = 0;
        g.phases[3].kTotal = static_cast<uint16_t>(td.C_in * 4U);
        g.phases[3].wPhaseElems = cBN * 4U; g.phases[3].wPhaseOff = cBN * 21U;
        g.phases[3].tapKIdx[0] = 18U; g.phases[3].tapKIdx[1] = 16U;
        g.phases[3].tapKIdx[2] = 8U;  g.phases[3].tapKIdx[3] = 6U;

        g.totalWElemsPerCg = cBN * 25U;
        g.totalWElemsAligned = (cBN * 25U + 255U) & ~255U;
        pp.bigPar = 0U;
        pp.smlPar = 1U;
        pp.pOrd[0] = 0U; pp.pOrd[1] = 1U; pp.pOrd[2] = 2U; pp.pOrd[3] = 3U;
    } else {
        BuildPinnedGeomGeneralCold(td, g);
        const uint32_t sumEvn = static_cast<uint32_t>(g.phases[0U].fHW) + static_cast<uint32_t>(g.phases[1U].fHW);
        const uint32_t sumOdd = static_cast<uint32_t>(g.phases[2U].fHW) + static_cast<uint32_t>(g.phases[3U].fHW);
        pp.bigPar = (sumOdd > sumEvn) ? 1U : 0U;
        pp.smlPar = 1U - pp.bigPar;
        const uint32_t b0 = pp.bigPar << 1U;
        const uint32_t b1 = b0 + 1U;
        pp.pOrd[0U] = (g.phases[b1].fHW > g.phases[b0].fHW) ? b1 : b0;
        pp.pOrd[1U] = (b0 + b1) - pp.pOrd[0U];
        const uint32_t s0 = pp.smlPar << 1U;
        const uint32_t s1 = s0 + 1U;
        pp.pOrd[2U] = (g.phases[s1].fHW > g.phases[s0].fHW) ? s1 : s0;
        pp.pOrd[3U] = (s0 + s1) - pp.pOrd[2U];
    }

    const uint32_t C1_in = td.C_in >> 3U;
    const uint32_t fHW0 = static_cast<uint32_t>(g.phases[pp.pOrd[0U]].fHW);
    const uint32_t cAShift = ((fHW0 & 3U) == 0U) ? 0U : (((fHW0 & 1U) == 0U) ? 1U : 2U);
    const uint32_t cA = 1U << cAShift;
    if (C1_in >= (2U << cAShift)) {
        uint32_t w0 = (C1_in >> 1U) & ~(cA - 1U);
        if (w0 < cA) {
            w0 = cA;
        }
        if (w0 > 4U && cA <= 4U) {
            w0 = 4U;
        }
        wp.splitTile0 = true;
        wp.t0W0 = w0;
        wp.t0W1 = C1_in - w0;
    } else {
        wp.splitTile0 = false;
        wp.t0W0 = C1_in;
        wp.t0W1 = 0U;
    }
}

static __aicore__ __attribute__((noinline)) void HwStage1PackWPinnedWave(
    const GlobalTensor<float>& gmW, GlobalTensor<float>& gmWsW,
    const ConvTranspose2DTilingData& td, const HwSplitGeom& g,
    uint32_t c1Count, uint32_t aivWorkerIdx, uint32_t totalWWorkers)
{
    constexpr uint32_t C0 = 8U;
    constexpr uint32_t C0_SHIFT = 3U;

    const uint32_t K2 = td.kH * td.kW;
    const uint32_t bN = g.bN;
    const uint32_t totalUnits = td.numCoGroups * c1Count;

    uint32_t u0 = 0U, uCnt = 0U;
    GetBalancedSlice(totalUnits, totalWWorkers, aivWorkerIdx, u0, uCnt);
    if (uCnt == 0U) {
        return;
    }

    const uint32_t cokElems = td.C_out * K2;
    const uint32_t subCoKElems = bN * K2;
    const uint32_t tapElems = bN * C0;
    const uint32_t srcGapElems = cokElems - subCoKElems;
    const uint32_t srcGapBytes = srcGapElems * 4U;
    const bool alignedW = ((subCoKElems & 7U) == 0U) && ((srcGapElems & 7U) == 0U) && ((srcGapBytes >> 5U) <= 65535U);
    const uint32_t transColsAligned = (subCoKElems + 15U) & ~15U;
    const uint16_t srcTapGapBlks = static_cast<uint16_t>(K2 - 1U);

    LocalTensor<float> ubWIn[2] = {
        LocalTensor<float>(TPosition::VECCALC, 0U, 8192U),
        LocalTensor<float>(TPosition::VECCALC, 32768U, 8192U)
    };
    LocalTensor<float> ubWTrans(TPosition::VECCALC, 65536U, 8192U);
    LocalTensor<float> ubWOut[2] = {
        LocalTensor<float>(TPosition::VECCALC, 98304U, 8192U),
        LocalTensor<float>(TPosition::VECCALC, 131072U, 8192U)
    };
    __ubuf__ float* wTransPtr = reinterpret_cast<__ubuf__ float*>(ubWTrans.GetPhyAddr());

    const event_t evWIn[2] = {EVENT_ID4, EVENT_ID5};
    const event_t evWOut[2] = {EVENT_ID6, EVENT_ID7};

    uint32_t curCg = u0 / c1Count;
    uint32_t curC1 = u0 - curCg * c1Count;
    uint32_t ldCg = curCg;
    uint32_t ldC1 = curC1;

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
            const uint32_t co0 = ldCg * bN;
            const uint32_t validCo = (co0 < td.C_out) ? ((td.C_out - co0 < bN) ? (td.C_out - co0) : bN) : 0U;
            const uint64_t srcOff = static_cast<uint64_t>(ldC1 * C0) * cokElems + static_cast<uint64_t>(co0) * K2;
            if (validCo == bN && alignedW) {
                DataCopy(
                    ubWIn[ldSlot], gmW[srcOff],
                    DataCopyParams{
                        static_cast<uint16_t>(C0),
                        static_cast<uint16_t>(subCoKElems >> C0_SHIFT),
                        static_cast<uint16_t>(srcGapBytes >> 5U),
                        static_cast<uint16_t>((transColsAligned - subCoKElems) >> C0_SHIFT)});
            } else if (validCo > 0U) {
                CopyPinnedWInUnalignedCold(ubWIn[ldSlot], gmW, srcOff, validCo, subCoKElems, cokElems, K2);
            }
            SetFlag<HardEvent::MTE2_V>(evWIn[ldSlot]);
            if (++ldC1 >= c1Count) {
                ldC1 = 0U;
                ++ldCg;
            }
        }

        const uint32_t cg = curCg;
        const uint32_t c1 = curC1;
        if (++curC1 >= c1Count) {
            curC1 = 0U;
            ++curCg;
        }

        WaitFlag<HardEvent::MTE2_V>(evWIn[slot]);
        TransC0xPToPxC0<float>(wTransPtr, reinterpret_cast<__ubuf__ float*>(ubWIn[slot].GetPhyAddr()), transColsAligned);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(evWIn[slot]);

        if (step >= 2U) {
            WaitFlag<HardEvent::MTE3_V>(evWOut[slot]);
        }
        __ubuf__ float* wOutPtr = reinterpret_cast<__ubuf__ float*>(ubWOut[slot].GetPhyAddr());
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
                        static_cast<uint16_t>(bN),
                        1U,
                        srcTapGapBlks,
                        0U);
                    locOff += tapElems;
                }
            }
        }
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(evWOut[slot]);
        WaitFlag<HardEvent::V_MTE3>(evWOut[slot]);

        const uint64_t cgWsBase = static_cast<uint64_t>(cg) * g.totalWElemsAligned;
        uint32_t ubOff = 0U;
#pragma clang loop unroll(disable)
        for (uint32_t pIdx = 0U; pIdx < 4U; ++pIdx) {
            const HwPhaseDesc& pd = g.phases[pIdx];
            const uint32_t fHW = static_cast<uint32_t>(pd.fHW);
            const uint32_t phElems = fHW * tapElems;
            const uint64_t dstBase = cgWsBase + pd.wPhaseOff + static_cast<uint64_t>(c1 * fHW * bN) * C0;
            DataCopy(gmWsW[dstBase], ubWOut[slot][ubOff], phElems);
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

__aicore__ inline void RunPolyPinnedGemmSeg(
    const LocalTensor<float>& curL1A, const LocalTensor<float>& fullSlotL1A,
    const LocalTensor<float>& l1BPinned,
    const GlobalTensor<float>& gmWsW, const GlobalTensor<float>& gmWsX,
    const GlobalTensor<float>& gmWsOut, const LocalTensor<float>& c2Bias, bool useBiasBt,
    const ConvTranspose2DTilingData& td, const HwSplitGeom& g,
    uint32_t pIdx, uint32_t c1Base, uint32_t curC1,
    bool initL0C, bool flushFixpipe, bool streamFix, uint32_t cSlot,
    uint32_t asyncMode, uint32_t curN, uint32_t cgIdx, uint32_t workerInCg,
    uint32_t qh0, uint32_t qw0, uint32_t bM, uint32_t l1Ih0, uint32_t l1H,
    uint64_t wsOutPhaseOff, PinnedAicState& st)
{
    constexpr uint32_t C0 = 8U;
    constexpr uint32_t C0_SHIFT = 3U;
    constexpr uint32_t L0_ELEMS = 8192U;

    const uint32_t C1_in = td.C_in >> C0_SHIFT;
    const HwPhaseDesc& pd = g.phases[pIdx];
    const uint32_t bN = g.bN;
    const uint32_t bK = td.bK;
    const uint32_t bKShift = (bK == 64U) ? 6U : ((bK == 32U) ? 5U : 4U);
    const uint32_t fHW = static_cast<uint32_t>(pd.fHW);
    const uint32_t kGlobalBase = c1Base * fHW * C0;
    const uint32_t kTotal = curC1 * fHW * C0;
    const uint32_t kSteps = (kTotal + bK - 1U) >> bKShift;
    const uint32_t nFraC0 = bN >> 4U;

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
    LocalTensor<float> l0C(TPosition::CO1, cSlot * 65536U, 16384U);

    const event_t evL0[2] = {EVENT_ID0, EVENT_ID1};
    const event_t evFixM = (cSlot == 0U) ? EVENT_ID4 : EVENT_ID5;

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

#pragma clang loop unroll(disable)
    for (uint32_t m = 0U; m < kSteps; ++m) {
        if (asyncMode == 1U && m == 0U) {
            const uint32_t hiC1 = C1_in - curC1;
            const uint64_t cgWBase = static_cast<uint64_t>(cgIdx) * g.totalWElemsAligned;
            const uint32_t w0Elems = curC1 * fHW * bN * C0;
            const uint32_t w1Elems = hiC1 * fHW * bN * C0;
            CopyStaggeredL1BSlice(l1BPinned, gmWsW, cgWBase, pd.wPhaseOff + w0Elems, w1Elems, workerInCg);
            LocalTensor<float> nl1A = fullSlotL1A;
            CopyL1ASubWindow<float>(
                nl1A, gmWsX, C1_in, td.H_in, td.W_in,
                curN, curC1, hiC1, l1Ih0, l1H, curC1 * l1H * td.W_in * C0);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
        } else if (asyncMode == 2U && m == 0U) {
            const uint64_t cgWBase = static_cast<uint64_t>(cgIdx) * g.totalWElemsAligned;
            if (pd.wPhaseOff > 0U) {
                CopyStaggeredL1BSlice(l1BPinned, gmWsW, cgWBase, 0U, pd.wPhaseOff, workerInCg);
            }
            const uint32_t p0End = pd.wPhaseOff + pd.wPhaseElems;
            if (p0End < g.totalWElemsAligned) {
                CopyStaggeredL1BSlice(l1BPinned, gmWsW, cgWBase, p0End, g.totalWElemsAligned - p0End, workerInCg);
            }
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
        }

        const uint32_t l0Slot = st.cStep & 1U;
        const uint32_t kOff = m << bKShift;
        const uint32_t curK = (kTotal - kOff < bK) ? (kTotal - kOff) : bK;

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

        const uint8_t rep2d = static_cast<uint8_t>((curK >> C0_SHIFT) * nFraC0);
        LoadData(
            l0B[l0Slot],
            l1BPinned[pd.wPhaseOff + (kGlobalBase + kOff) * bN],
            LoadData2DParams{0U, rep2d, 1U, 0U, 0U, false, 0U});

        SetFlag<HardEvent::MTE1_M>(evL0[l0Slot]);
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
        const bool useStreamM = flushFixpipe && streamFix;
        const uint8_t uFlagM = useStreamM ? ((m + 1U == kSteps) ? 3U : 2U) : 0U;
        if (firstSubM && useBiasBt) {
            MmadParams mm{static_cast<uint16_t>(bM), static_cast<uint16_t>(bN), static_cast<uint16_t>(curK), uFlagM, false, false};
            Mmad(l0C, l0A[l0Slot], l0B[l0Slot], c2Bias, mm);
        } else {
            MmadParams mm{static_cast<uint16_t>(bM), static_cast<uint16_t>(bN), static_cast<uint16_t>(curK), uFlagM, false, firstSubM};
            Mmad(l0C, l0A[l0Slot], l0B[l0Slot], mm);
        }
        SetFlag<HardEvent::M_MTE1>(evL0[l0Slot]);
        ++st.cStep;
    }

    if (flushFixpipe) {
        if (!streamFix) {
            SetFlag<HardEvent::M_FIX>(evFixM);
            WaitFlag<HardEvent::M_FIX>(evFixM);
        }
        const bool splitCh = ((bN & 31U) != 0U) || (bM > 256U);
        DataCopyCO12DstParams co2gm(
            static_cast<uint16_t>(bN),
            static_cast<uint16_t>(bM),
            splitCh ? bM : (2U * bM), bM,
            QuantMode_t::NoQuant, 0U, splitCh, false);
        if (streamFix) {
            co2gm.unitFlag = 3U;
        }
        DataCopy(gmWsOut[wsOutPhaseOff], l0C, co2gm);
        SetFlag<HardEvent::FIX_M>(evFixM);
        if (cSlot == 0U) {
            st.evFix0Pending = true;
        } else {
            st.evFix1Pending = true;
        }
    }
}

static __aicore__ __attribute__((noinline, aligned(128))) void RunPolyPinnedAic(
    GM_ADDR b, GM_ADDR workspace, const ConvTranspose2DTilingData& td)
{
    const uint32_t aicIdx = static_cast<uint32_t>(GetBlockIdx());
    if (aicIdx >= td.usedAic) {
        return;
    }
    SetHF32Mode(false);
    SetHF32TransMode(false);

    HwSplitGeom g;
    PinnedPhasePlan pp;
    PinnedWavePlan wp;
    InitPinnedGeomAndPlans(td, g, pp, wp);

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
    const bool halfRowMode = (td.ihStep & 0x8000U) != 0U;
    const uint32_t stepClean = td.ihStep & 0x7FFFU;
    const uint32_t l1ABase0 = td.aux0 & 0x1FFFFFFFU;
    const uint32_t l1ATotalBytes = td.aux1;
    const uint32_t l1ADoubleSlotBytes = l1ATotalBytes >> 1U;
    const uint32_t l1ADoubleSlotElems = l1ADoubleSlotBytes >> 2U;

    PinnedTileIter tileIt;
    tileIt.Init(halfRowMode, td.N, g.qH, workersPerCg, workerInCg, stepClean);

    uint32_t curN = 0U, curHr0 = 0U, curHrCnt = 0U, curQh0 = 0U, curQw0 = 0U, curQh = 0U, curBM = 0U;
    bool hasCur = tileIt.Next(g.qH, g.qW, stepClean, curN, curHr0, curHrCnt, curQh0, curQw0, curQh, curBM);
    uint32_t curIh0 = 0U, curL1H = 1U;
    if (hasCur) {
        ComputeTileIhWindow(td, g, curQh0, curQh, curIh0, curL1H);
    }

    const uint32_t validCo = (coGrp0 < td.C_out) ? ((td.C_out - coGrp0 < bN) ? (td.C_out - coGrp0) : bN) : 0U;
    const bool useBias = (td.hasBias != 0U) && (validCo > 0U);
    LocalTensor<float> c2Bias(TPosition::C2, 0U, 128U);
    if (hasCur && useBias) {
        GlobalTensor<float> gmB;
        gmB.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
        LocalTensor<float> l1BiasTmp(TPosition::C1, 0U, 128U);
        DataCopy(l1BiasTmp, gmB[coGrp0], validCo);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
        DataCopy(c2Bias, l1BiasTmp, validCo);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID7);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID7);
    }

    WaitStage1WavePinnedAic();
    if (!hasCur) {
        return;
    }

    LocalTensor<float> l1BPinned(TPosition::B1, 0U, 327680U >> 2U);
    LocalTensor<float> l1ASlot0(TPosition::A1, l1ABase0, l1ADoubleSlotElems);
    LocalTensor<float> l1ASlot1(TPosition::A1, l1ABase0 + l1ADoubleSlotBytes, l1ADoubleSlotElems);
    LocalTensor<float> l1AFull(TPosition::A1, l1ABase0, l1ATotalBytes >> 2U);

    const uint64_t cgWBase = static_cast<uint64_t>(cgIdx) * g.totalWElemsAligned;
    const HwPhaseDesc& pdFirst = g.phases[pp.pOrd[0U]];
    const bool canDoubleSlotX = (C1_in * curL1H * td.W_in * 8U <= l1ADoubleSlotElems);
    if (wp.splitTile0) {
        const uint32_t w0 = wp.t0W0;
        const uint32_t w0P0Elems = w0 * static_cast<uint32_t>(pdFirst.fHW) * bN * 8U;
        CopyStaggeredL1BSlice(l1BPinned, gmWsW, cgWBase, pdFirst.wPhaseOff, w0P0Elems, workerInCg);
        CopyL1ASubWindow<float>(l1AFull, gmWsX, C1_in, td.H_in, td.W_in, curN, 0U, w0, curIh0, curL1H, 0U);
    } else {
        CopyStaggeredL1BSlice(l1BPinned, gmWsW, cgWBase, 0U, g.totalWElemsAligned, workerInCg);
        CopyL1ASubWindow<float>(l1AFull, gmWsX, C1_in, td.H_in, td.W_in, curN, 0U, C1_in, curIh0, curL1H, 0U);
    }
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);

    PinnedAicState st;

    while (hasCur) {
        const uint32_t tileIdx = st.tileCounter;
        uint32_t nextN = 0U, nextHr0 = 0U, nextHrCnt = 0U, nextQh0 = 0U, nextQw0 = 0U, nextQh = 0U, nextBM = 0U;
        const bool hasNext = tileIt.Next(
            g.qH, g.qW, stepClean, nextN, nextHr0, nextHrCnt, nextQh0, nextQw0, nextQh, nextBM);
        uint32_t nextIh0 = 0U, nextL1H = 1U;
        if (hasNext) {
            ComputeTileIhWindow(td, g, nextQh0, nextQh, nextIh0, nextL1H);
        }

        const uint32_t wsSlot = tileIdx & 1U;
        if (tileIdx >= 2U) {
            CrossCoreWaitFlag<0x2>(9);
        }
        const uint64_t slotBase = static_cast<uint64_t>(aicIdx * 2U + wsSlot) * td.wsOutSlotFloats;
        const uint32_t perC1Elems = curL1H * td.W_in * 8U;

        const bool useSlot1Cur = (tileIdx > 0U) && canDoubleSlotX && ((tileIdx & 1U) != 0U);
        LocalTensor<float>& curSlotBuf = (tileIdx == 0U || !canDoubleSlotX) ? l1AFull : (useSlot1Cur ? l1ASlot1 : l1ASlot0);

        if (tileIdx > 0U) {
            if (!canDoubleSlotX) {
                if (st.ev6Pending) {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
                    st.ev6Pending = false;
                }
                CopyL1ASubWindow<float>(l1AFull, gmWsX, C1_in, td.H_in, td.W_in, curN, 0U, C1_in, curIh0, curL1H, 0U);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
            } else {
                WaitFlag<HardEvent::MTE2_MTE1>(useSlot1Cur ? EVENT_ID7 : EVENT_ID6);
            }
        }

        const bool preloadNextSlot = hasNext && canDoubleSlotX && (C1_in * nextL1H * td.W_in * 8U <= l1ADoubleSlotElems);
        if (preloadNextSlot && (tileIdx > 0U || !wp.splitTile0)) {
            const bool nextIsSlot1 = ((tileIdx + 1U) & 1U) != 0U;
            if (nextIsSlot1 && st.ev7Pending) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
                st.ev7Pending = false;
            } else if (!nextIsSlot1 && st.ev6Pending) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
                st.ev6Pending = false;
            }
            LocalTensor<float>& nextBuf = nextIsSlot1 ? l1ASlot1 : l1ASlot0;
            CopyL1ASubWindow<float>(nextBuf, gmWsX, C1_in, td.H_in, td.W_in, nextN, 0U, C1_in, nextIh0, nextL1H, 0U);
            SetFlag<HardEvent::MTE2_MTE1>(nextIsSlot1 ? EVENT_ID7 : EVENT_ID6);
        }

#pragma clang loop unroll(disable)
        for (uint32_t ord = 0U; ord < 4U; ++ord) {
            const uint32_t pIdx = pp.pOrd[ord];
            const bool isLastOrd = (ord == 3U);
            const uint32_t cSlot = ord & 1U;
            const uint64_t phaseOff = slotBase + static_cast<uint64_t>(pIdx) * bN * curBM;

            if (tileIdx == 0U && ord == 0U && wp.splitTile0) {
                const uint32_t w0 = wp.t0W0;
                const uint32_t w1 = wp.t0W1;
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
                RunPolyPinnedGemmSeg(
                    l1AFull, l1AFull, l1BPinned, gmWsW, gmWsX, gmWsOut, c2Bias, useBias, td, g,
                    pIdx, 0U, w0, true, false, false, cSlot,
                    1U, curN, cgIdx, workerInCg,
                    curQh0, curQw0, curBM, curIh0, curL1H, phaseOff, st);

                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                LocalTensor<float> hiL1A(
                    TPosition::A1, l1ABase0 + ((w0 * perC1Elems) << 2U), (l1ATotalBytes >> 2U) - w0 * perC1Elems);
                RunPolyPinnedGemmSeg(
                    hiL1A, l1AFull, l1BPinned, gmWsW, gmWsX, gmWsOut, c2Bias, useBias, td, g,
                    pIdx, w0, w1, false, true, false, cSlot,
                    2U, curN, cgIdx, workerInCg,
                    curQh0, curQw0, curBM, curIh0, curL1H, phaseOff, st);
            } else {
                if (tileIdx == 0U && ord == 0U) {
                    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
                }
                if (tileIdx == 0U && ord == 1U && wp.splitTile0) {
                    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                    if (preloadNextSlot) {
                        CopyL1ASubWindow<float>(l1ASlot1, gmWsX, C1_in, td.H_in, td.W_in, nextN, 0U, C1_in, nextIh0, nextL1H, 0U);
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
                    }
                }
                RunPolyPinnedGemmSeg(
                    curSlotBuf, curSlotBuf, l1BPinned, gmWsW, gmWsX, gmWsOut, c2Bias, useBias, td, g,
                    pIdx, 0U, C1_in, true, true, isLastOrd, cSlot,
                    0U, curN, cgIdx, workerInCg,
                    curQh0, curQw0, curBM, curIh0, curL1H, phaseOff, st);
            }

            if (isLastOrd) {
                if (useSlot1Cur) {
                    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
                    st.ev7Pending = true;
                } else {
                    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
                    st.ev6Pending = true;
                }
            }
            if (ord >= 1U) {
                CrossCoreSetFlag<0x2, PIPE_FIX>(8);
            }
        }

        ++st.tileCounter;
        hasCur = hasNext;
        curN = nextN;
        curHr0 = nextHr0;
        curHrCnt = nextHrCnt;
        curQh0 = nextQh0;
        curQw0 = nextQw0;
        curQh = nextQh;
        curBM = nextBM;
        curIh0 = nextIh0;
        curL1H = nextL1H;
    }

    if (st.ev6Pending) {
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
    }
    if (st.ev7Pending) {
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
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

static __aicore__ __attribute__((noinline, aligned(128))) void RunPolyPinnedAiv(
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
    PinnedPhasePlan pp;
    PinnedWavePlan wp;
    InitPinnedGeomAndPlans(td, g, pp, wp);

    {
        GlobalTensor<float> gmX, gmW, gmWsW, gmWsX;
        gmW.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w));
        gmWsW.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));
        gmX.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
        gmWsX.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + td.wsWBytes));

        const uint32_t C1_in = td.C_in >> 3U;
        const uint32_t HW = td.H_in * td.W_in;
        const uint32_t maxWPool = td.usedAic;
        const uint32_t wTotalUnits = td.numCoGroups * C1_in;
        const bool disjWX = (maxWPool > 0U) && (totalAiv >= 16U);
        const uint32_t wPool = (wTotalUnits < maxWPool) ? wTotalUnits : maxWPool;

        bool doW = !disjWX;
        bool doX = !disjWX;
        uint32_t wWorker = aivIdx;
        uint32_t xWorker = totalAiv - 1U - aivIdx;
        if (disjWX) {
            const uint32_t firstWTile = td.usedAic - wPool;
            if (subIdx == 0U && aicIdx >= firstWTile) {
                doW = true;
                wWorker = aicIdx - firstWTile;
            } else {
                doX = true;
                xWorker = (aicIdx < firstWTile) ? (aicIdx * 2U + subIdx) : (firstWTile + aicIdx);
            }
        }

        if (doW) {
            HwStage1PackWPinnedWave(gmW, gmWsW, td, g, C1_in, wWorker, disjWX ? wPool : totalAiv);
        }

        if (doX) {
            const uint32_t xWorkerCnt = disjWX ? (totalAiv - wPool) : totalAiv;
            const uint32_t planes = td.N * C1_in;
            uint32_t pStep = (HW <= 1024U && ((HW & 15U) == 0U)) ? HW : 1024U;
            if (planes > 0U && xWorkerCnt >= planes * 2U && HW >= 512U) {
                const uint32_t cPerP = xWorkerCnt / planes;
                const uint32_t sTry = (((HW + cPerP - 1U) / cPerP) + 15U) & ~15U;
                if (sTry >= 64U && sTry <= 1024U) {
                    pStep = sTry;
                }
            }
            const uint32_t pChunks = (HW + pStep - 1U) / pStep;
            HwStage1PackXWave<float>(
                gmX, gmWsX, td, 0U, td.N, C1_in, 0U, C1_in,
                0U, HW, pStep, pChunks, xWorker, xWorkerCnt);
        }

        CrossCoreSetFlag<0x2, PIPE_MTE3>(10);
    }

    GlobalTensor<float> gmWsOut, gmY;
    gmWsOut.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + td.wsWBytes + td.wsXBytes));
    gmY.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));

    uint32_t cgIdx = 0U, workerInCg = 0U;
    SplitCgAndWorker(aicIdx, td.numCoGroups, cgIdx, workerInCg);
    const uint32_t workersPerCg = td.numHStrips & 0xFFU;
    const uint32_t bN = g.bN;
    const uint32_t coGrp0 = cgIdx * bN;
    const uint32_t planeElems = td.H_out * td.W_out;
    const bool halfRowMode = (td.ihStep & 0x8000U) != 0U;
    const uint32_t stepClean = td.ihStep & 0x7FFFU;
    const uint32_t rowPitch = 2U * g.qW;
    const uint16_t rowBlks = static_cast<uint16_t>(rowPitch >> 3U);
    const uint32_t halfCols = g.qW;
    const uint16_t halfBlks = static_cast<uint16_t>(halfCols >> 3U);

    LocalTensor<float> ubP2[2] = {
        LocalTensor<float>(TPosition::VECCALC, 0U, 8192U),
        LocalTensor<float>(TPosition::VECCALC, 16384U, 4096U)
    };
    LocalTensor<float> ubAllBig(TPosition::VECCALC, 32768U, 8192U);
    LocalTensor<float> ubRowScratch(TPosition::VECCALC, 65536U, 8192U);
    LocalTensor<float> ubOutA(TPosition::VECCALC, 98304U, 12288U);
    LocalTensor<float> ubOutB(TPosition::VECCALC, 147456U, 12288U);

    __ubuf__ float* allBigPtr = reinterpret_cast<__ubuf__ float*>(ubAllBig.GetPhyAddr());
    __ubuf__ float* rowScratchPtr = reinterpret_cast<__ubuf__ float*>(ubRowScratch.GetPhyAddr());

    AivOutPipeState ost;
    const event_t evP[2] = {EVENT_ID0, EVENT_ID1};

    PinnedTileIter tileIt;
    tileIt.Init(halfRowMode, td.N, g.qH, workersPerCg, workerInCg, stepClean);

    uint32_t nIdx = 0U, hr0 = 0U, hrCnt = 0U, qh0 = 0U, qw0 = 0U, curQh = 0U, bM = 0U;
    bool hasCur = tileIt.Next(g.qH, g.qW, stepClean, nIdx, hr0, hrCnt, qh0, qw0, curQh, bM);

    while (hasCur) {
        uint32_t nextN = 0U, nextHr0 = 0U, nextHrCnt = 0U, nextQh0 = 0U, nextQw0 = 0U, nextQh = 0U, nextBM = 0U;
        const bool hasNext = tileIt.Next(
            g.qH, g.qW, stepClean, nextN, nextHr0, nextHrCnt, nextQh0, nextQw0, nextQh, nextBM);

        const uint32_t ohStart = qh0 * 2U;
        const uint32_t ohLim = ((qh0 + curQh) * 2U < td.H_out) ? ((qh0 + curQh) * 2U) : td.H_out;
        const uint32_t flushRows = ohLim - ohStart;

        const bool splitCh = ((bN & 31U) != 0U) || (bM > 256U);
        const uint32_t chGrpShift = splitCh ? 3U : 4U;
        const uint32_t numGrp = bN >> chGrpShift;
        uint32_t myGrpStart = 0U, myGrpCnt = 0U;
        GetBalancedSlice(numGrp, 2U, subIdx, myGrpStart, myGrpCnt);

        const uint32_t wsSlot = ost.tileCounter & 1U;
        const uint64_t slotBase = static_cast<uint64_t>(aicIdx * 2U + wsSlot) * td.wsOutSlotFloats;
        ++ost.tileCounter;

        if (myGrpCnt == 0U || flushRows == 0U) {
            CrossCoreWaitFlag<0x2>(8);
            CrossCoreWaitFlag<0x2>(8);
            CrossCoreWaitFlag<0x2>(8);
            CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
        } else {
            const uint32_t planeElemsP = bM << chGrpShift;
            const uint32_t grpBlockStride = (2U * bM) << chGrpShift;
            const uint32_t chStride = 2U * bM;
            const uint32_t bigBase = pp.bigPar << 1U;

            CrossCoreWaitFlag<0x2>(8);
#pragma clang loop unroll(disable)
            for (uint32_t li = 0U; li < myGrpCnt; ++li) {
                const uint32_t prefLim = (li == 0U) ? ((myGrpCnt > 1U) ? 2U : 1U) : 0U;
#pragma clang loop unroll(disable)
                for (uint32_t pf = 0U; pf < prefLim; ++pf) {
                    const uint32_t grp = myGrpStart + pf;
                    DataCopy(ubP2[pf][0U],          gmWsOut[slotBase + static_cast<uint64_t>(bigBase * numGrp + grp) * planeElemsP], planeElemsP);
                    DataCopy(ubP2[pf][planeElemsP], gmWsOut[slotBase + static_cast<uint64_t>((bigBase + 1U) * numGrp + grp) * planeElemsP], planeElemsP);
                    SetFlag<HardEvent::MTE2_V>(evP[pf]);
                }
                WaitFlag<HardEvent::MTE2_V>(evP[li]);
                __ubuf__ float* pPtr = reinterpret_cast<__ubuf__ float*>(ubP2[li].GetPhyAddr());
                __ubuf__ float* bigDst = allBigPtr + li * grpBlockStride;
                if (splitCh) {
                    TransInterleave2Px8To8x2PF32(bigDst, pPtr, pPtr + planeElemsP, bM);
                } else {
                    TransInterleave2Px16HalfTo8x2PF32(bigDst, pPtr, pPtr + planeElemsP, bM);
                    TransInterleave2Px16HalfTo8x2PF32(bigDst + 8U * chStride, pPtr + 8U, pPtr + planeElemsP + 8U, bM);
                }
            }
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

            const uint32_t s0Off = (pp.pOrd[2U] & 1U) * planeElemsP;
            const uint32_t s1Off = (pp.pOrd[3U] & 1U) * planeElemsP;
            CrossCoreWaitFlag<0x2>(8);
#pragma clang loop unroll(disable)
            for (uint32_t ldLi = 0U; ldLi < myGrpCnt; ++ldLi) {
                const uint32_t grp = myGrpStart + ldLi;
                DataCopy(
                    ubP2[ldLi][s0Off],
                    gmWsOut[slotBase + static_cast<uint64_t>(pp.pOrd[2U] * numGrp + grp) * planeElemsP],
                    planeElemsP);
            }

            CrossCoreWaitFlag<0x2>(8);
#pragma clang loop unroll(disable)
            for (uint32_t li = 0U; li < myGrpCnt; ++li) {
                const uint32_t prefLim = (li == 0U) ? ((myGrpCnt > 1U) ? 2U : 1U) : 0U;
#pragma clang loop unroll(disable)
                for (uint32_t pf = 0U; pf < prefLim; ++pf) {
                    const uint32_t grp = myGrpStart + pf;
                    DataCopy(
                        ubP2[pf][s1Off],
                        gmWsOut[slotBase + static_cast<uint64_t>(pp.pOrd[3U] * numGrp + grp) * planeElemsP],
                        planeElemsP);
                    if (pf + 1U == myGrpCnt) {
                        CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
                    }
                    SetFlag<HardEvent::MTE2_V>(evP[pf]);
                }

                WaitFlag<HardEvent::MTE2_V>(evP[li]);
                __ubuf__ float* pPtr = reinterpret_cast<__ubuf__ float*>(ubP2[li].GetPhyAddr());
                if (splitCh) {
                    TransInterleave2Px8To8x2PF32(rowScratchPtr, pPtr, pPtr + planeElemsP, bM);
                } else {
                    TransInterleave2Px16HalfTo8x2PF32(rowScratchPtr, pPtr, pPtr + planeElemsP, bM);
                    TransInterleave2Px16HalfTo8x2PF32(rowScratchPtr + 8U * chStride, pPtr + 8U, pPtr + planeElemsP + 8U, bM);
                }
                PipeBarrier<PIPE_V>();

                const uint32_t numSub8 = splitCh ? 1U : 2U;
#pragma clang loop unroll(disable)
                for (uint32_t sub8 = 0U; sub8 < numSub8; ++sub8) {
                    const uint32_t coBase = coGrp0 + ((myGrpStart + li) << chGrpShift) + (sub8 << 3U);
                    const uint32_t validCh = (coBase + 8U <= td.C_out) ? 8U : (coBase < td.C_out ? (td.C_out - coBase) : 0U);
                    if (validCh == 0U) {
                        continue;
                    }

                    const uint32_t outSlot = ost.outCounter & 1U;
                    const event_t evO = (outSlot == 0U) ? EVENT_ID2 : EVENT_ID3;
                    if (ost.outCounter >= 2U) {
                        WaitFlag<HardEvent::MTE3_V>(evO);
                    }
                    LocalTensor<float>& dstF = (outSlot == 0U) ? ubOutA : ubOutB;
                    __ubuf__ float* outPtr = reinterpret_cast<__ubuf__ float*>(dstF.GetPhyAddr());
                    __ubuf__ uint32_t* dstBase32 = reinterpret_cast<__ubuf__ uint32_t*>(outPtr);
                    __ubuf__ uint16_t* dstBase16 = reinterpret_cast<__ubuf__ uint16_t*>(outPtr);
                    __ubuf__ float* myBigPtr = allBigPtr + li * grpBlockStride + sub8 * 8U * chStride;
                    __ubuf__ float* mySmlPtr = rowScratchPtr + sub8 * 8U * chStride;
                    __ubuf__ float* evenSrc = (pp.bigPar == 0U) ? myBigPtr : mySmlPtr;
                    __ubuf__ float* oddSrc  = (pp.bigPar == 0U) ? mySmlPtr : myBigPtr;
                    __ubuf__ uint16_t* evenBase16 = reinterpret_cast<__ubuf__ uint16_t*>(evenSrc);
                    __ubuf__ uint16_t* oddBase16  = reinterpret_cast<__ubuf__ uint16_t*>(oddSrc);
                    const uint64_t yPlane0 = (static_cast<uint64_t>(nIdx) * td.C_out + coBase) * planeElems;

                    if (!halfRowMode) {
                        const uint16_t evenRows = static_cast<uint16_t>((flushRows + 1U) >> 1U);
                        const uint16_t oddRows = static_cast<uint16_t>(flushRows >> 1U);
                        const uint32_t mainElems = flushRows * rowPitch;
                        if ASCEND_IS_AIV {
                            JoinFloatParityRows(
                                dstBase32, evenSrc, oddSrc,
                                validCh, rowPitch, chStride, 0U, evenRows, oddRows);
                        }
                        PipeBarrier<PIPE_V>();
                        SetFlag<HardEvent::V_MTE3>(evO);
                        WaitFlag<HardEvent::V_MTE3>(evO);

                        DataCopy(
                            gmY[yPlane0 + static_cast<uint64_t>(ohStart) * rowPitch],
                            dstF,
                            DataCopyParams{
                                static_cast<uint16_t>(validCh),
                                static_cast<uint16_t>(mainElems >> 3U),
                                0U,
                                static_cast<uint16_t>((planeElems - mainElems) >> 3U)});
                    } else {
                        const bool hasHead = (hr0 & 1U) != 0U;
                        const uint32_t kMid0 = hasHead ? 1U : 0U;
                        const uint32_t remHr = hrCnt - kMid0;
                        const uint32_t midFullQh = remHr >> 1U;
                        const bool hasTail = (remHr & 1U) != 0U;
                        const uint32_t midOhStart = ((hr0 + kMid0) >> 1U) * 2U;
                        const uint32_t headOff = hasHead ? halfCols : 0U;
                        const uint32_t midElems = midFullQh * 2U * rowPitch;
                        const uint32_t tailOff = headOff + midElems;
                        const uint32_t mainElems = tailOff + (hasTail ? halfCols : 0U);
                        const uint16_t halfSrcGap = static_cast<uint16_t>((chStride - halfCols) >> 3U);
                        const uint16_t mainDstGap = static_cast<uint16_t>((mainElems - halfCols) >> 3U);

                        if ASCEND_IS_AIV {
                            if (hasHead) {
                                copy_ubuf_to_ubuf(
                                    dstBase16 + 8192U * 2U,
                                    evenBase16,
                                    0, static_cast<uint16_t>(validCh), halfBlks, halfSrcGap, 0U);
                                copy_ubuf_to_ubuf(
                                    dstBase16,
                                    oddBase16,
                                    0, static_cast<uint16_t>(validCh), halfBlks, halfSrcGap, mainDstGap);
                            }
                            if (midFullQh > 0U) {
                                const uint16_t midRows16 = static_cast<uint16_t>(midFullQh);
#pragma clang loop unroll(disable)
                                for (uint32_t c = 0U; c < validCh; ++c) {
                                    __ubuf__ uint32_t* dstPtr = dstBase32 + c * mainElems + headOff;
                                    copy_ubuf_to_ubuf(
                                        dstPtr,
                                        reinterpret_cast<__ubuf__ uint32_t*>(evenSrc + c * chStride + kMid0 * halfCols),
                                        0, midRows16, rowBlks, 0U, rowBlks);
                                    copy_ubuf_to_ubuf(
                                        dstPtr + rowPitch,
                                        reinterpret_cast<__ubuf__ uint32_t*>(oddSrc + c * chStride + kMid0 * halfCols),
                                        0, midRows16, rowBlks, 0U, rowBlks);
                                }
                            }
                            if (hasTail) {
                                const uint32_t tailSrcOff16 = (hrCnt - 1U) * halfCols * 2U;
                                copy_ubuf_to_ubuf(
                                    dstBase16 + tailOff * 2U,
                                    evenBase16 + tailSrcOff16,
                                    0, static_cast<uint16_t>(validCh), halfBlks, halfSrcGap, mainDstGap);
                                copy_ubuf_to_ubuf(
                                    dstBase16 + 10240U * 2U,
                                    oddBase16 + tailSrcOff16,
                                    0, static_cast<uint16_t>(validCh), halfBlks, halfSrcGap, 0U);
                            }
                        }
                        PipeBarrier<PIPE_V>();
                        SetFlag<HardEvent::V_MTE3>(evO);
                        WaitFlag<HardEvent::V_MTE3>(evO);

                        const uint16_t halfDstGap = static_cast<uint16_t>((planeElems - halfCols) >> 3U);
                        if (hasHead) {
                            const uint32_t qhHead = hr0 >> 1U;
                            DataCopy(
                                gmY[yPlane0 + static_cast<uint64_t>(2U * qhHead) * rowPitch + halfCols],
                                dstF[8192U],
                                DataCopyParams{static_cast<uint16_t>(validCh), halfBlks, 0U, halfDstGap});
                        }
                        if (mainElems > 0U) {
                            const uint64_t mainGlobalOff = static_cast<uint64_t>(midOhStart) * rowPitch - headOff;
                            DataCopy(
                                gmY[yPlane0 + mainGlobalOff],
                                dstF,
                                DataCopyParams{
                                    static_cast<uint16_t>(validCh),
                                    static_cast<uint16_t>(mainElems >> 3U),
                                    0U,
                                    static_cast<uint16_t>((planeElems - mainElems) >> 3U)});
                        }
                        if (hasTail) {
                            const uint32_t qhTail = (hr0 + hrCnt - 1U) >> 1U;
                            DataCopy(
                                gmY[yPlane0 + static_cast<uint64_t>(2U * qhTail + 1U) * rowPitch],
                                dstF[10240U],
                                DataCopyParams{static_cast<uint16_t>(validCh), halfBlks, 0U, halfDstGap});
                        }
                    }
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
        hr0 = nextHr0;
        hrCnt = nextHrCnt;
        qh0 = nextQh0;
        qw0 = nextQw0;
        curQh = nextQh;
        bM = nextBM;
    }

#pragma clang loop unroll(disable)
    for (uint32_t s = 0U; s < ((ost.outCounter < 2U) ? ost.outCounter : 2U); ++s) {
        WaitFlag<HardEvent::MTE3_V>(((ost.outCounter - 1U - s) & 1U) ? EVENT_ID3 : EVENT_ID2);
    }
}

__aicore__ inline void RunPolyphasePinnedConvTranspose2D(
    GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR workspace,
    const ConvTranspose2DTilingData& td)
{
    if ASCEND_IS_AIC {
        RunPolyPinnedAic(b, workspace, td);
    }
    if ASCEND_IS_AIV {
        RunPolyPinnedAiv(x, w, y, workspace, td);
    }
}

}

#endif
