#ifndef CT2D_POLY_RING_H
#define CT2D_POLY_RING_H

#include "ct2d_polyphase_mix.h"

namespace NsConvTranspose2D {

struct RingWinAsyncCtrl {
    bool waitTileX = false;
    bool loadL1A = false;
    bool releaseTileX = false;
    bool waitEv6BeforeL1A = false;
    bool waitEv7BeforeL1A = false;
    event_t setEvAfterL1A = EVENT_ID6;
    uint32_t tileXSlot = 0U;
    uint32_t srcElemOff = 0U;
    uint32_t dstL1ABase = 0U;
    uint32_t dstL1ACapElems = 0U;
    uint32_t loadC1Cnt = 0U;
    uint32_t loadL1H = 1U;
};

static __aicore__ __attribute__((noinline)) void HwStage1PackSharedWRing(
    const GlobalTensor<half>& gmW, GlobalTensor<half>& gmWsW,
    const ConvTranspose2DTilingData& td, const HwSplitGeom& g,
    uint32_t aivIdx, uint32_t totalAiv)
{
    const uint32_t C1_in = td.C_in >> 4U;
    const uint32_t baseSplitsW = (td.coChunk > 0U) ? td.coChunk : 1U;
    const uint32_t nsShift = (baseSplitsW == 4U) ? 2U : ((baseSplitsW == 2U) ? 1U : 0U);
    const bool localW = ((td.numHStrips & 0x2000U) != 0U);
    if (localW) {
        const uint32_t aicIdx = aivIdx >> 1U;
        const uint32_t subIdx = aivIdx & 1U;
        uint32_t cgIdx = 0U, dummyW = 0U;
        SplitCgAndWorker(aicIdx, td.numCoGroups, cgIdx, dummyW);
        if (C1_in <= 4U) {
            if (subIdx == 0U) {
                HwStage1PackWWave<half, false>(
                    gmW, gmWsW, td, g,
                    0U, C1_in, baseSplitsW, nsShift,
                    0U, 1U, true, cgIdx, aicIdx, 0xFU);
            }
            CrossCoreSetFlag<0x2, PIPE_MTE3>(10);
            return;
        }
        HwStage1PackWWave<half, false>(
            gmW, gmWsW, td, g,
            0U, C1_in, baseSplitsW, nsShift,
            subIdx, 2U, true, cgIdx, aicIdx, 0xFU);
        CrossCoreSetFlag<0x2, PIPE_MTE3>(10);
        return;
    }

    HwStage1PackWWave<half, true>(
        gmW, gmWsW, td, g,
        0U, C1_in, baseSplitsW, nsShift,
        aivIdx, totalAiv, false, 0U, 0U, 0xFU);
    CrossCoreSetFlag<0x2, PIPE_MTE3>(10);
}

static __aicore__ __attribute__((noinline)) void PackTileXRangeRingAiv(
    const GlobalTensor<half>& gmX, GlobalTensor<half>& gmWsX,
    const ConvTranspose2DTilingData& td, const HwSplitGeom& g,
    uint32_t aicIdx, uint32_t subIdx, uint32_t xSlot,
    uint32_t tileN, uint32_t tileQh0, uint32_t tileQh,
    bool syncPriorV, bool disj0 = false)
{
    constexpr uint32_t C0 = 16U;
    constexpr uint32_t C0_SHIFT = 4U;
    constexpr uint32_t CHUNK_PIX = 384U;

    uint32_t l1Ih0 = 0U, l1H = 1U;
    ComputeTileIhWindow(td, g, tileQh0, tileQh, l1Ih0, l1H);

    const uint32_t C1_in = td.C_in >> C0_SHIFT;
    uint32_t c1Start = 0U, c1Cnt = 0U;
    if (disj0) {
        if (subIdx == 1U) {
            c1Cnt = C1_in;
        }
    } else {
        const uint32_t xSubIdx = (C1_in == 1U) ? (1U - subIdx) : subIdx;
        GetBalancedSlice(C1_in, 2U, xSubIdx, c1Start, c1Cnt);
    }
    if (c1Cnt == 0U) {
        CrossCoreSetFlag<0x2, PIPE_MTE3>(11);
        return;
    }
    if (syncPriorV) {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID4);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
    }

    const uint32_t HW = td.H_in * td.W_in;
    const uint32_t pix0Base = l1Ih0 * td.W_in;
    const uint32_t rowPix = l1H * td.W_in;
    const uint32_t rowPixAligned16 = (rowPix + 15U) & ~15U;
    const uint16_t copyBlks = static_cast<uint16_t>(rowPix >> C0_SHIFT);
    const uint16_t srcGapBlks = static_cast<uint16_t>((HW - rowPix) >> C0_SHIFT);
    const uint16_t dstGapBlks = static_cast<uint16_t>((rowPixAligned16 - rowPix) >> C0_SHIFT);
    const uint64_t slotBase = static_cast<uint64_t>(aicIdx * 2U + xSlot) * td.aux2;

    LocalTensor<half> ubXIn[2] = {
        LocalTensor<half>(TPosition::VECCALC, 65536U, C0 * CHUNK_PIX),
        LocalTensor<half>(TPosition::VECCALC, 77824U, C0 * CHUNK_PIX)
    };
    LocalTensor<half> ubXOut[2] = {
        LocalTensor<half>(TPosition::VECCALC, 90112U, CHUNK_PIX * C0),
        LocalTensor<half>(TPosition::VECCALC, 102400U, CHUNK_PIX * C0)
    };
    const event_t evIn[2] = {EVENT_ID4, EVENT_ID5};
    const event_t evOut[2] = {EVENT_ID6, EVENT_ID7};

#pragma clang loop unroll(disable)
    for (uint32_t lc = 0U; lc < c1Cnt; ++lc) {
        const uint32_t slot = lc & 1U;
        const uint32_t prefLim = (lc == 0U) ? ((c1Cnt > 1U) ? 2U : 1U) : ((lc + 1U < c1Cnt) ? 1U : 0U);
#pragma clang loop unroll(disable)
        for (uint32_t p = 0U; p < prefLim; ++p) {
            const uint32_t ldLc = (lc == 0U) ? p : (lc + 1U);
            const uint32_t ldSlot = ldLc & 1U;
            if (ldLc >= 2U) {
                WaitFlag<HardEvent::V_MTE2>(evIn[ldSlot]);
            }
            const uint64_t srcOff = static_cast<uint64_t>((tileN * C1_in + c1Start + ldLc) << C0_SHIFT) * HW + pix0Base;
            DataCopy(ubXIn[ldSlot], gmX[srcOff], DataCopyParams{static_cast<uint16_t>(C0), copyBlks, srcGapBlks, dstGapBlks});
            SetFlag<HardEvent::MTE2_V>(evIn[ldSlot]);
        }

        WaitFlag<HardEvent::MTE2_V>(evIn[slot]);
        if (lc >= 2U) {
            WaitFlag<HardEvent::MTE3_V>(evOut[slot]);
        }
        TransC0xPToPxC0<half>(
            reinterpret_cast<__ubuf__ half*>(ubXOut[slot].GetPhyAddr()),
            reinterpret_cast<__ubuf__ half*>(ubXIn[slot].GetPhyAddr()),
            rowPixAligned16, rowPixAligned16);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(evIn[slot]);

        SetFlag<HardEvent::V_MTE3>(evOut[slot]);
        WaitFlag<HardEvent::V_MTE3>(evOut[slot]);
        DataCopy(
            gmWsX[slotBase + (static_cast<uint64_t>((c1Start + lc) * rowPix) << C0_SHIFT)],
            ubXOut[slot], rowPix << C0_SHIFT);
        SetFlag<HardEvent::MTE3_V>(evOut[slot]);
    }

    WaitFlag<HardEvent::V_MTE2>(evIn[(c1Cnt - 1U) & 1U]);
    if (c1Cnt >= 2U) {
        WaitFlag<HardEvent::V_MTE2>(evIn[(c1Cnt - 2U) & 1U]);
    }
    WaitFlag<HardEvent::MTE3_V>(evOut[(c1Cnt - 1U) & 1U]);
    if (c1Cnt >= 2U) {
        WaitFlag<HardEvent::MTE3_V>(evOut[(c1Cnt - 2U) & 1U]);
    }
    CrossCoreSetFlag<0x2, PIPE_MTE3>(11);
}

__aicore__ inline void RunPolyRingWinGemm(
    const LocalTensor<half>& l1A, const GlobalTensor<half>& gmWsX,
    const GlobalTensor<half>& gmWsOut, const LocalTensor<float>& c2Bias, bool useBiasBt,
    const ConvTranspose2DTilingData& td, const HwSplitGeom& g,
    uint32_t pIdx, uint32_t c1Base, uint32_t curC1,
    bool initL0C, bool flushFixpipe,
    uint32_t qh0, uint32_t bM, uint32_t l1Ih0, uint32_t l1H,
    uint64_t wsOutPhaseOff, RingWinAsyncCtrl ac, HwAicState& st)
{
    constexpr uint32_t C0 = 16U;
    constexpr uint32_t C0_SHIFT = 4U;
    constexpr uint32_t L0_ELEMS = 16384U;

    const HwPhaseDesc& pd = g.phases[pIdx];
    const uint32_t bN = g.bN;
    const uint32_t bK = td.bK;
    const uint32_t bKShift = (bK == 128U) ? 7U : ((bK == 64U) ? 6U : ((bK == 32U) ? 5U : 4U));
    const uint32_t fHW = static_cast<uint32_t>(pd.fHW);
    const uint32_t kGlobalBase = c1Base * fHW * C0;
    const uint32_t kTotal = curC1 * fHW * C0;
    const uint32_t kSteps = (kTotal + bK - 1U) >> bKShift;
    const uint32_t nFraC0 = bN >> 4U;
    const uint32_t mIssue0 = ac.waitTileX
        ? ((kSteps > 2U) ? (kSteps - 2U) : ((kSteps == 2U) ? 1U : 0U))
        : 0U;

    const int32_t rawOff = static_cast<int32_t>(qh0) - static_cast<int32_t>(pd.padTGlobal) - static_cast<int32_t>(l1Ih0);
    const uint8_t padTop = (rawOff <= 0) ? static_cast<uint8_t>(-rawOff) : 0U;
    const uint16_t mStartPt = static_cast<uint16_t>((rawOff > 0) ? (static_cast<uint32_t>(rawOff) * g.qW) : 0U);

    LocalTensor<half> l0A[2] = {
        LocalTensor<half>(TPosition::A2, 0U, L0_ELEMS),
        LocalTensor<half>(TPosition::A2, 32768U, L0_ELEMS)
    };
    LocalTensor<half> l0B[2] = {
        LocalTensor<half>(TPosition::B2, 0U, L0_ELEMS),
        LocalTensor<half>(TPosition::B2, 32768U, L0_ELEMS)
    };
    const uint32_t cSlot = st.useDoubleL0C ? (st.l0cCounter & 1U) : 0U;
    LocalTensor<float> l0C(TPosition::CO1, cSlot * 65536U, st.useDoubleL0C ? 16384U : 32768U);
    LocalTensor<half> l1BPinned(TPosition::B1, 0U, 163840U);

    const event_t evL0[2] = {EVENT_ID0, EVENT_ID1};
    const event_t evFixM = (cSlot == 0U) ? EVENT_ID4 : EVENT_ID5;

    LoadData3DParamsV2<half> ldA;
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
    ldA.padValue = static_cast<half>(0);

    const bool streamFix = !st.useDoubleL0C;
    const bool streamFixM = flushFixpipe && streamFix;

#pragma clang loop unroll(disable)
    for (uint32_t m = 0U; m < kSteps; ++m) {
        if ((ac.loadL1A || ac.waitTileX) && m == mIssue0) {
            if (ac.waitTileX) {
                CrossCoreWaitFlag<0x2>(11);
            }
            if (ac.waitEv6BeforeL1A && st.ev6Pending) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
                st.ev6Pending = false;
            }
            if (ac.waitEv7BeforeL1A && st.ev7Pending) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
                st.ev7Pending = false;
            }
            if (ac.loadL1A) {
                LocalTensor<half> nl1A(TPosition::A1, ac.dstL1ABase, ac.dstL1ACapElems);
                DataCopy(
                    nl1A,
                    gmWsX[static_cast<uint64_t>(ac.tileXSlot) * td.aux2 + ac.srcElemOff],
                    ac.loadC1Cnt * ac.loadL1H * td.W_in * C0);
                if (ac.releaseTileX) {
                    CrossCoreSetFlag<0x2, PIPE_MTE2>(12);
                }
                SetFlag<HardEvent::MTE2_MTE1>(ac.setEvAfterL1A);
            }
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
            LoadData(l0A[l0Slot], l1A, ldA);
        } else {
            LoadData<half, LOAD3D_NO_RESET>(l0A[l0Slot], l1A, ldA);
        }

        const uint8_t rep2d = static_cast<uint8_t>((curK >> C0_SHIFT) * nFraC0);
        LoadData(
            l0B[l0Slot],
            l1BPinned[pd.wPhaseOff + (kGlobalBase + kOff) * bN],
            LoadData2DParams{0U, rep2d, 1U, 0U, 0U, false, 0U});

        SetFlag<HardEvent::MTE1_M>(evL0[l0Slot]);
        WaitFlag<HardEvent::MTE1_M>(evL0[l0Slot]);

        if (initL0C && m == 0U) {
            const uint32_t waitThresh = st.useDoubleL0C ? 2U : 1U;
            if (st.l0cCounter >= waitThresh) {
                WaitFlag<HardEvent::FIX_M>(evFixM);
            }
        } else if (UsesShortAccumulator(bM, bN)) {
            PipeBarrier<PIPE_M>();
        }

        const bool firstSubM = initL0C && (m == 0U);
        const uint8_t uFlagM = streamFixM ? ((m + 1U == kSteps) ? 3U : 2U) : 0U;
        if (firstSubM && useBiasBt) {
            MmadParams mm{
                static_cast<uint16_t>(bM),
                static_cast<uint16_t>(bN),
                static_cast<uint16_t>(curK),
                uFlagM, false, false
            };
            Mmad(l0C, l0A[l0Slot], l0B[l0Slot], c2Bias, mm);
        } else {
            MmadParams mm{
                static_cast<uint16_t>(bM),
                static_cast<uint16_t>(bN),
                static_cast<uint16_t>(curK),
                uFlagM, false, firstSubM
            };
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
        FixpipeParamsV220 fx;
        fx.nSize = static_cast<uint16_t>(bN);
        fx.mSize = static_cast<uint16_t>(bM);
        fx.srcStride = static_cast<uint16_t>(bM);
        fx.dstStride = bM;
        fx.quantPre = QuantMode_t::F322F16;
        fx.reluEn = false;
        fx.ndNum = 1U;
        fx.unitFlag = streamFix ? 3U : 0U;
        Fixpipe<half, float, CFG_NZ>(gmWsOut[wsOutPhaseOff], l0C, fx);
        SetFlag<HardEvent::FIX_M>(evFixM);
        ++st.l0cCounter;
    }
}

__aicore__ inline void RunPolyRingAic(
    GM_ADDR b, GM_ADDR workspace, const ConvTranspose2DTilingData& td)
{
    const uint32_t aicIdx = static_cast<uint32_t>(GetBlockIdx());
    if (aicIdx >= td.usedAic) {
        return;
    }

    HwSplitGeom g;
    BuildHwSplitGeom<2U>(td, g);

    GlobalTensor<half> gmWsW, gmWsX, gmWsOut;
    gmWsW.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(workspace));
    gmWsX.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(workspace + td.wsWBytes));
    gmWsOut.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(workspace + td.wsWBytes + td.wsXBytes));

    constexpr uint32_t C0 = 16U;
    const uint32_t C1_in = td.C_in >> 4U;

    uint32_t cgIdx = 0U, workerInCg = 0U;
    SplitCgAndWorker(aicIdx, td.numCoGroups, cgIdx, workerInCg);
    const uint32_t workersPerCg = td.numHStrips & 0xFFU;
    const uint32_t twoPassMode = (td.numHStrips >> 8U) & 0xFU;
    const uint32_t bN = g.bN;
    const uint32_t ihStepClean = td.ihStep & 0x7FFFU;

    const uint32_t l1ABase0 = td.aux0 & 0x1FFFFFFFU;
    const uint32_t l1ATotalBytes = td.aux1;
    const uint32_t l1ADoubleSlotBytes = l1ATotalBytes >> 1U;
    const uint32_t l1ADoubleSlotElems = l1ADoubleSlotBytes >> 1U;

    const uint32_t c1Win = (td.numCoBlocks > 0U && td.numCoBlocks <= C1_in) ? td.numCoBlocks : C1_in;
    const uint32_t numWins = (c1Win >= C1_in) ? 1U : 2U;

    g.phaseOrder[0U] = (g.phases[1U].fHW > g.phases[0U].fHW) ? 1U : 0U;
    g.phaseOrder[1U] = 1U - g.phaseOrder[0U];
    g.phaseOrder[2U] = (g.phases[3U].fHW > g.phases[2U].fHW) ? 3U : 2U;
    g.phaseOrder[3U] = 5U - g.phaseOrder[2U];

    const uint32_t maxBM = ((ihStepClean * g.qW) + 15U) & ~15U;
    HwAicState st;
    st.useDoubleL0C = (maxBM * bN <= 16384U);

    PolyTileCursor cur;
    cur.Init(twoPassMode);
    uint32_t curN = 0U, curQh0 = 0U, curQh = 0U, curPass = 0U;
    bool hasCur = cur.Next(td, g, workersPerCg, workerInCg, ihStepClean, curN, curQh0, curQh, curPass);

    uint32_t curIh0 = 0U, curL1H = 1U;
    if (hasCur) {
        ComputeTileIhWindow(td, g, curQh0, curQh, curIh0, curL1H);
    }

    const uint32_t coGrp0 = cgIdx * bN;
    const uint32_t validBiasCols =
        (coGrp0 + bN <= td.C_out) ? bN : ((coGrp0 < td.C_out) ? (td.C_out - coGrp0) : 0U);
    const bool useBiasBt = (td.hasBias != 0U) && (validBiasCols > 0U);
    LocalTensor<float> c2Bias(TPosition::C2, 0U, 256U);
    if (hasCur && useBiasBt) {
        GlobalTensor<float> gmB;
        gmB.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b));
        LocalTensor<float> l1BiasTmp(TPosition::C1, 0U, 256U);
        DataCopy(l1BiasTmp, gmB[coGrp0], validBiasCols);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
        DataCopy(c2Bias, l1BiasTmp, validBiasCols);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID7);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID7);
    }

    const bool localW = ((td.numHStrips & 0x2000U) != 0U);
    CrossCoreWaitFlag<0x2>(10);
    if (!localW) {
        CrossCoreSetFlag<0x0, PIPE_MTE3>(14);
        CrossCoreWaitFlag<0x0>(14);
    }
    if (!hasCur) {
        return;
    }

    {
        LocalTensor<half> l1BPinned(TPosition::B1, 0U, 163840U);
        const uint64_t cgWBase = static_cast<uint64_t>(localW ? aicIdx : cgIdx) * g.totalWElemsAligned;
        if (!localW && ((workerInCg & 1U) != 0U) && g.totalWElemsAligned >= 512U) {
            const uint32_t halfW = (g.totalWElemsAligned >> 1U) & ~255U;
            DataCopy(l1BPinned[halfW], gmWsW[cgWBase + halfW], g.totalWElemsAligned - halfW);
            DataCopy(l1BPinned, gmWsW[cgWBase], halfW);
        } else {
            DataCopy(l1BPinned, gmWsW[cgWBase], g.totalWElemsAligned);
        }
    }

    LocalTensor<half> l1ASlot0(TPosition::A1, l1ABase0, l1ADoubleSlotElems);
    LocalTensor<half> l1ASlot1(TPosition::A1, l1ABase0 + l1ADoubleSlotBytes, l1ADoubleSlotElems);

    const uint32_t initC1 = (numWins == 2U) ? c1Win : C1_in;
    CrossCoreWaitFlag<0x2>(11);
    DataCopy(
        l1ASlot0,
        gmWsX[static_cast<uint64_t>(aicIdx * 2U) * td.aux2],
        initC1 * curL1H * td.W_in * C0);
    if (numWins == 1U) {
        CrossCoreSetFlag<0x2, PIPE_MTE2>(12);
    }
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);

    while (hasCur) {
        const uint32_t tileIdx = st.tileCounter;
        uint32_t nextN = 0U, nextQh0 = 0U, nextCurQh = 0U, nextPass = curPass;
        const bool hasNext = cur.Next(td, g, workersPerCg, workerInCg, ihStepClean, nextN, nextQh0, nextCurQh, nextPass);
        uint32_t nextIh0 = 0U, nextL1H = 1U;
        if (hasNext) {
            ComputeTileIhWindow(td, g, nextQh0, nextCurQh, nextIh0, nextL1H);
        }

        const uint32_t bM = ((curQh * g.qW) + 15U) & ~15U;
        const uint32_t l1Ih0 = curIh0;
        const uint32_t l1H = curL1H;

        const uint32_t wsSlot = tileIdx & 1U;
        if (tileIdx >= 2U) {
            CrossCoreWaitFlag<0x2>(9);
        }
        const uint64_t slotBase = static_cast<uint64_t>(aicIdx * 2U + wsSlot) * td.wsOutSlotFloats;

        const uint32_t curRingSlot = tileIdx & 1U;
        const uint32_t nextRingSlot = (tileIdx + 1U) & 1U;

        if (numWins == 1U) {
            WaitFlag<HardEvent::MTE2_MTE1>((curRingSlot == 0U) ? EVENT_ID6 : EVENT_ID7);
        } else {
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
        }

#pragma clang loop unroll(disable)
        for (uint32_t ord = 0U; ord < 4U; ++ord) {
            const uint32_t pIdx = g.phaseOrder[ord];
            const uint64_t phaseOff = slotBase + static_cast<uint64_t>(pIdx) * bN * bM;
            const bool isLastOrd = (ord == 3U);

            if (numWins == 1U) {
                RingWinAsyncCtrl ac;
                if (isLastOrd && hasNext) {
                    ac.waitTileX = true;
                    ac.loadL1A = true;
                    ac.releaseTileX = true;
                    ac.waitEv6BeforeL1A = (nextRingSlot == 0U);
                    ac.waitEv7BeforeL1A = (nextRingSlot == 1U);
                    ac.setEvAfterL1A = (nextRingSlot == 0U) ? EVENT_ID6 : EVENT_ID7;
                    ac.tileXSlot = aicIdx * 2U + nextRingSlot;
                    ac.srcElemOff = 0U;
                    ac.dstL1ABase = (nextRingSlot == 0U) ? l1ABase0 : (l1ABase0 + l1ADoubleSlotBytes);
                    ac.dstL1ACapElems = l1ADoubleSlotElems;
                    ac.loadC1Cnt = C1_in;
                    ac.loadL1H = nextL1H;
                }
                const LocalTensor<half>& useL1A = (curRingSlot == 0U) ? l1ASlot0 : l1ASlot1;
                RunPolyRingWinGemm(
                    useL1A, gmWsX, gmWsOut, c2Bias, useBiasBt, td, g,
                    pIdx, 0U, C1_in, true, true, curQh0, bM, l1Ih0, l1H, phaseOff, ac, st);
            } else {
                const uint32_t hiC1 = C1_in - c1Win;
#pragma clang loop unroll(disable)
                for (uint32_t sub = 0U; sub < 2U; ++sub) {
                    RingWinAsyncCtrl ac;
                    if (sub == 0U) {
                        if (ord == 0U) {
                            ac.loadL1A = true;
                            ac.releaseTileX = true;
                            ac.waitEv7BeforeL1A = (tileIdx > 0U);
                            ac.setEvAfterL1A = EVENT_ID7;
                            ac.tileXSlot = aicIdx * 2U + curRingSlot;
                            ac.srcElemOff = c1Win * l1H * td.W_in * C0;
                            ac.dstL1ABase = l1ABase0 + l1ADoubleSlotBytes;
                            ac.dstL1ACapElems = l1ADoubleSlotElems;
                            ac.loadC1Cnt = hiC1;
                            ac.loadL1H = l1H;
                        }
                        RunPolyRingWinGemm(
                            l1ASlot0, gmWsX, gmWsOut, c2Bias, useBiasBt, td, g,
                            pIdx, 0U, c1Win, true, false, curQh0, bM, l1Ih0, l1H, phaseOff, ac, st);
                        if (isLastOrd) {
                            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
                            st.ev6Pending = true;
                        }
                    } else {
                        if (ord == 0U) {
                            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
                        }
                        if (isLastOrd && hasNext) {
                            ac.waitTileX = true;
                            ac.loadL1A = true;
                            ac.releaseTileX = false;
                            ac.waitEv6BeforeL1A = true;
                            ac.setEvAfterL1A = EVENT_ID6;
                            ac.tileXSlot = aicIdx * 2U + nextRingSlot;
                            ac.srcElemOff = 0U;
                            ac.dstL1ABase = l1ABase0;
                            ac.dstL1ACapElems = l1ADoubleSlotElems;
                            ac.loadC1Cnt = c1Win;
                            ac.loadL1H = nextL1H;
                        }
                        RunPolyRingWinGemm(
                            l1ASlot1, gmWsX, gmWsOut, c2Bias, useBiasBt, td, g,
                            pIdx, c1Win, hiC1, false, true, curQh0, bM, l1Ih0, l1H, phaseOff, ac, st);
                        if (isLastOrd) {
                            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
                            st.ev7Pending = true;
                        }
                    }
                }
            }

            if (ord == 1U || ord == 3U) {
                CrossCoreSetFlag<0x2, PIPE_FIX>(8);
            }
        }

        if (numWins == 1U) {
            if (curRingSlot == 0U) {
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
                st.ev6Pending = true;
            } else {
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
                st.ev7Pending = true;
            }
        }

        ++st.tileCounter;
        hasCur = hasNext;
        curN = nextN;
        curQh0 = nextQh0;
        curQh = nextCurQh;
        curPass = nextPass;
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

    const event_t evL0[2] = {EVENT_ID0, EVENT_ID1};
    const uint32_t remL0 = (st.cStep < 2U) ? st.cStep : 2U;
    for (uint32_t i = 0U; i < remL0; ++i) {
        WaitFlag<HardEvent::M_MTE1>(evL0[(st.cStep - 1U - i) & 1U]);
    }
    if (st.useDoubleL0C) {
        if (st.l0cCounter >= 1U) {
            WaitFlag<HardEvent::FIX_M>(((st.l0cCounter - 1U) & 1U) ? EVENT_ID5 : EVENT_ID4);
        }
        if (st.l0cCounter >= 2U) {
            WaitFlag<HardEvent::FIX_M>(((st.l0cCounter - 2U) & 1U) ? EVENT_ID5 : EVENT_ID4);
        }
    } else if (st.l0cCounter >= 1U) {
        WaitFlag<HardEvent::FIX_M>(EVENT_ID4);
    }
    const uint32_t remWs = (st.tileCounter < 2U) ? st.tileCounter : 2U;
    for (uint32_t i = 0U; i < remWs; ++i) {
        CrossCoreWaitFlag<0x2>(9);
    }
}

__aicore__ inline void RunPolyRingAivEarlyS3(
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
    BuildHwSplitGeom<2U>(td, g);

    GlobalTensor<half> gmX, gmW, gmWsW, gmWsX, gmWsOut, gmY;
    gmX.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x));
    gmW.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(w));
    gmY.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y));
    gmWsW.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(workspace));
    gmWsX.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(workspace + td.wsWBytes));
    gmWsOut.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(workspace + td.wsWBytes + td.wsXBytes));

    HwStage1PackSharedWRing(gmW, gmWsW, td, g, aivIdx, totalAiv);

    constexpr uint32_t P_ELEMS = 8192U;
    constexpr uint32_t CH_GRP = 16U;
    constexpr uint32_t CH_GRP_SHIFT = 4U;

    const uint32_t C1_in = td.C_in >> 4U;

    uint32_t cgIdx = 0U, workerInCg = 0U;
    SplitCgAndWorker(aicIdx, td.numCoGroups, cgIdx, workerInCg);
    const uint32_t workersPerCg = td.numHStrips & 0xFFU;
    const uint32_t twoPassMode = (td.numHStrips >> 8U) & 0xFU;
    const uint32_t ihStepClean = td.ihStep & 0x7FFFU;

    PolyTileCursor packCur, drainCur;
    packCur.Init(twoPassMode);
    drainCur.Init(twoPassMode);
    uint32_t pkTileCnt = 0U;

    LocalTensor<half> ubP[2] = {
        LocalTensor<half>(TPosition::VECCALC, 0U, P_ELEMS),
        LocalTensor<half>(TPosition::VECCALC, 16384U, P_ELEMS)
    };
    LocalTensor<half> ubAllEven16(TPosition::VECCALC, 32768U, 40960U);
    LocalTensor<half> ubRowOdd16(TPosition::VECCALC, 114688U, 8192U);
    LocalTensor<half> ubOut16A(TPosition::VECCALC, 131072U, 16384U);
    LocalTensor<half> ubOut16B(TPosition::VECCALC, 163840U, 16384U);

    const uint32_t bN = g.bN;
    const uint32_t coGrp0 = cgIdx * bN;
    const uint32_t numGrp = bN >> CH_GRP_SHIFT;
    uint32_t myGrpStart = 0U, myGrpCnt = 0U;
    GetBalancedSlice(numGrp, 2U, subIdx, myGrpStart, myGrpCnt);
    const uint32_t planeElems = td.H_out * td.W_out;

    __ubuf__ half* allEven16Ptr = reinterpret_cast<__ubuf__ half*>(ubAllEven16.GetPhyAddr());
    __ubuf__ half* rowOdd16Ptr  = reinterpret_cast<__ubuf__ half*>(ubRowOdd16.GetPhyAddr());

    AivOutPipeState ost;
    uint32_t pChunkCounter = 0U;
    const event_t evP[2] = {EVENT_ID0, EVENT_ID1};

    while (true) {
        uint32_t nIdx = 0U, qh0 = 0U, curQh = 0U, dummyPass = 0U;
        if (!drainCur.Next(td, g, workersPerCg, workerInCg, ihStepClean, nIdx, qh0, curQh, dummyPass)) {
            break;
        }
        const uint32_t pkLim = (ost.tileCounter == 0U) ? 2U : 1U;
#pragma clang loop unroll(disable)
        for (uint32_t pk = 0U; pk < pkLim; ++pk) {
            uint32_t pN = 0U, pQh0 = 0U, pQh = 0U, pPass = 0U;
            if (packCur.Next(td, g, workersPerCg, workerInCg, ihStepClean, pN, pQh0, pQh, pPass)) {
                if (pkTileCnt >= 2U) {
                    CrossCoreWaitFlag<0x2>(12);
                }
                const bool localWR = ((td.numHStrips & 0x2000U) != 0U);
                const bool disj0R = localWR && (pkTileCnt == 0U) && (C1_in <= 4U);
                const bool syncPR = (pk == 0U && !(disj0R && subIdx == 1U)) ||
                                    (pkTileCnt == 1U && localWR && C1_in <= 4U && subIdx == 0U);
                PackTileXRangeRingAiv(
                    gmX, gmWsX, td, g, aicIdx, subIdx, pkTileCnt & 1U,
                    pN, pQh0, pQh, syncPR, disj0R);
                ++pkTileCnt;
            }
        }

        const uint32_t bM = ((curQh * g.qW) + 15U) & ~15U;
        const uint32_t ohStart = qh0 * 2U;
        const uint32_t ohLim = ((qh0 + curQh) * 2U < td.H_out) ? ((qh0 + curQh) * 2U) : td.H_out;
        const uint32_t flushRows = ohLim - ohStart;

        const uint32_t wsSlot = ost.tileCounter & 1U;
        const uint64_t slotBase = static_cast<uint64_t>(aicIdx * 2U + wsSlot) * td.wsOutSlotFloats;
        ++ost.tileCounter;

        if (myGrpCnt == 0U || flushRows == 0U) {
            CrossCoreWaitFlag<0x2>(8);
            CrossCoreWaitFlag<0x2>(8);
            CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
        } else {
            const uint32_t planeElemsP = bM << CH_GRP_SHIFT;
            const uint32_t chStride = 2U * bM;
            const uint32_t evenBlockStride = chStride << CH_GRP_SHIFT;

#pragma clang loop unroll(disable)
            for (uint32_t par = 0U; par < 2U; ++par) {
                CrossCoreWaitFlag<0x2>(8);
                const uint32_t pBase = par << 1U;
#pragma clang loop unroll(disable)
                for (uint32_t li = 0U; li < myGrpCnt; ++li) {
                    const uint32_t prefLim = (li == 0U) ? ((myGrpCnt > 1U) ? 2U : 1U) : ((li + 1U < myGrpCnt) ? 1U : 0U);
#pragma clang loop unroll(disable)
                    for (uint32_t pf = 0U; pf < prefLim; ++pf) {
                        const uint32_t ldLi = (li == 0U) ? pf : (li + 1U);
                        const uint32_t ldSlot = pChunkCounter & 1U;
                        if (pChunkCounter >= 2U) {
                            WaitFlag<HardEvent::V_MTE2>(evP[ldSlot]);
                        }
                        const uint32_t grp = myGrpStart + ldLi;
                        DataCopy(ubP[ldSlot][0U],          gmWsOut[slotBase + static_cast<uint64_t>(pBase * numGrp + grp) * planeElemsP], planeElemsP);
                        DataCopy(ubP[ldSlot][planeElemsP], gmWsOut[slotBase + static_cast<uint64_t>((pBase + 1U) * numGrp + grp) * planeElemsP], planeElemsP);
                        if (par == 1U && ldLi + 1U == myGrpCnt) {
                            CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
                        }
                        SetFlag<HardEvent::MTE2_V>(evP[ldSlot]);
                        ++pChunkCounter;
                    }

                    const uint32_t curSlot = (pChunkCounter - ((li + 1U < myGrpCnt) ? 2U : 1U)) & 1U;
                    WaitFlag<HardEvent::MTE2_V>(evP[curSlot]);
                    __ubuf__ half* pSlotPtr = reinterpret_cast<__ubuf__ half*>(ubP[curSlot].GetPhyAddr());

                    const uint32_t coBase = coGrp0 + ((myGrpStart + li) << CH_GRP_SHIFT);
                    const uint32_t validCh = (coBase + CH_GRP <= td.C_out) ? CH_GRP : (coBase < td.C_out ? (td.C_out - coBase) : 0U);
                    if (par == 1U && validCh == 0U) {
                        SetFlag<HardEvent::V_MTE2>(evP[curSlot]);
                        continue;
                    }

                    const uint32_t rowPitch = 2U * g.qW;
                    const uint32_t chOutElems = flushRows * rowPitch;
                    const uint16_t evenRows = static_cast<uint16_t>((flushRows + 1U) >> 1U);
                    const uint16_t oddRows = static_cast<uint16_t>(flushRows >> 1U);
                    const uint32_t outElems = flushRows * td.W_out;

                    if (par == 0U) {
                        TransInterleave2Px16To16x2PF16(allEven16Ptr + li * evenBlockStride, pSlotPtr, pSlotPtr + planeElemsP, bM, chStride);
                        PipeBarrier<PIPE_V>();
                        SetFlag<HardEvent::V_MTE2>(evP[curSlot]);
                        continue;
                    }
                    if (oddRows > 0U) {
                        TransInterleave2Px16To16x2PF16(rowOdd16Ptr, pSlotPtr, pSlotPtr + planeElemsP, bM, chStride);
                        PipeBarrier<PIPE_V>();
                    }
                    SetFlag<HardEvent::V_MTE2>(evP[curSlot]);

                    const uint32_t outSlot = ost.outCounter & 1U;
                    const event_t evO = (outSlot == 0U) ? EVENT_ID2 : EVENT_ID3;
                    if (ost.outCounter >= 2U) {
                        WaitFlag<HardEvent::MTE3_V>(evO);
                    }
                    LocalTensor<half>& dstH = (outSlot == 0U) ? ubOut16A : ubOut16B;
                    __ubuf__ uint16_t* dstBasePtr = reinterpret_cast<__ubuf__ uint16_t*>(dstH.GetPhyAddr());
                    __ubuf__ half* myEven16 = allEven16Ptr + li * evenBlockStride;
                    const uint16_t rowBlks = static_cast<uint16_t>(rowPitch >> 4U);
                    if ASCEND_IS_AIV {
                        JoinHalfParityRows(dstBasePtr, myEven16, rowOdd16Ptr, validCh,
                                           rowPitch, chStride, evenRows, oddRows);
                    }
                    PipeBarrier<PIPE_V>();
                    SetFlag<HardEvent::V_MTE3>(evO);
                    WaitFlag<HardEvent::V_MTE3>(evO);

                    const uint64_t yOff0 =
                        (static_cast<uint64_t>(nIdx) * td.C_out + coBase) * planeElems + static_cast<uint64_t>(ohStart) * td.W_out;
                    if (td.W_out == rowPitch && (((planeElems * 2U) & 31U) == 0U)) {
                        const uint32_t outBlks = (outElems * 2U) >> 5U;
                        const uint32_t dstGapBlks = ((planeElems - outElems) * 2U) >> 5U;
                        DataCopy(
                            gmY[yOff0], dstH,
                            DataCopyParams{
                                static_cast<uint16_t>(validCh),
                                static_cast<uint16_t>(outBlks),
                                0U,
                                static_cast<uint16_t>(dstGapBlks)});
                    } else {
                        const uint32_t validRowBytes = td.W_out * 2U;
                        const uint32_t srcGapBlks = rowBlks - ((validRowBytes + 31U) >> 5U);
#pragma clang loop unroll(disable)
                        for (uint32_t c = 0U; c < validCh; ++c) {
                            DataCopyPad(
                                gmY[yOff0 + static_cast<uint64_t>(c) * planeElems],
                                dstH[c * chOutElems],
                                {static_cast<uint16_t>(flushRows), validRowBytes, srcGapBlks, 0U, 0U});
                        }
                    }
                    SetFlag<HardEvent::MTE3_V>(evO);
                    ++ost.outCounter;
                }
            }
        }
    }

    const uint32_t remX = (pkTileCnt < 2U) ? pkTileCnt : 2U;
    for (uint32_t i = 0U; i < remX; ++i) {
        CrossCoreWaitFlag<0x2>(12);
    }
#pragma clang loop unroll(disable)
    for (uint32_t s = 0U; s < ((pChunkCounter < 2U) ? pChunkCounter : 2U); ++s) {
        WaitFlag<HardEvent::V_MTE2>(evP[(pChunkCounter - 1U - s) & 1U]);
    }
#pragma clang loop unroll(disable)
    for (uint32_t s = 0U; s < ((ost.outCounter < 2U) ? ost.outCounter : 2U); ++s) {
        WaitFlag<HardEvent::MTE3_V>(((ost.outCounter - 1U - s) & 1U) ? EVENT_ID3 : EVENT_ID2);
    }
}

__aicore__ inline void RunPolyRingConvTranspose2D(
    GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR workspace,
    const ConvTranspose2DTilingData& td)
{
    if ASCEND_IS_AIC {
        RunPolyRingAic(b, workspace, td);
    }
    if ASCEND_IS_AIV {
        RunPolyRingAivEarlyS3(x, w, y, workspace, td);
    }
}

}

#endif
