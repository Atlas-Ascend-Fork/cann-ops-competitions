#ifndef CT2D_POLY_ND2NZ_DW0_H
#define CT2D_POLY_ND2NZ_DW0_H

#include "ct2d_poly_nd2nz.h"

namespace NsConvTranspose2D {

constexpr uint16_t DW0_FLAG_S1_V2C = 6U;
constexpr uint16_t DW0_FLAG_S1_C2C = 7U;
constexpr uint16_t DW0_FLAG_S3_C2V = 8U;
constexpr uint16_t DW0_FLAG_S3_V2C = 9U;

__aicore__ inline void LoadDw0L1ToL0A(
    LocalTensor<float>& l0ADst,
    const LocalTensor<float>& l1ASrc,
    uint32_t C_in, uint32_t slotPix, uint32_t kStartPix,
    uint32_t bM)
{
    LoadData3DParamsV2<float> ldA;
    ldA.padList[0] = 0U;
    ldA.padList[1] = 0U;
    ldA.padList[2] = 0U;
    ldA.padList[3] = 0U;
    ldA.l1H = 1U;
    ldA.l1W = static_cast<uint16_t>(C_in);
    ldA.channelSize = static_cast<uint16_t>(slotPix);
    ldA.kExtension = static_cast<uint16_t>(bM);
    ldA.kStartPt = static_cast<uint16_t>(kStartPix);
    ldA.mStartPt = 0U;
    ldA.mExtension = static_cast<uint16_t>(C_in);
    ldA.strideW = 1U;
    ldA.strideH = 1U;
    ldA.filterW = 1U;
    ldA.filterH = 1U;
    ldA.dilationFilterW = 1U;
    ldA.dilationFilterH = 1U;
    ldA.enTranspose = true;
    ldA.enSmallK = false;
    ldA.padValue = 0.0f;
    LoadData(l0ADst, l1ASrc, ldA);
}

struct Dw0FixState {
    uint32_t bStep = 0U;
    bool evFixPending[6] = {false, false, false, false, false, false};
};

__aicore__ inline void WaitDw0FixSlot(Dw0FixState& st, uint32_t qSlot)
{
    const event_t evFix[6] = {EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3, EVENT_ID4, EVENT_ID5};
    if (st.evFixPending[qSlot]) {
        WaitFlag<HardEvent::FIX_M>(evFix[qSlot]);
        st.evFixPending[qSlot] = false;
    }
}

__aicore__ inline void FlushDw0L0C(
    const GlobalTensor<float>& gmOutF,
    const LocalTensor<float>& l0C,
    uint32_t bM, uint32_t bN, uint32_t qSlot,
    uint64_t dstByteOff, Dw0FixState& st)
{
    const event_t evFix[6] = {EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3, EVENT_ID4, EVENT_ID5};
    SetFlag<HardEvent::M_FIX>(evFix[qSlot]);
    WaitFlag<HardEvent::M_FIX>(evFix[qSlot]);
    DataCopyCO12DstParams co2gm(
        static_cast<uint16_t>(bN),
        static_cast<uint16_t>(bM),
        2U * bM, bM,
        QuantMode_t::NoQuant, 0U, false, false);
    co2gm.unitFlag = 0U;
    DataCopy(gmOutF[dstByteOff >> 2U], l0C, co2gm);
    SetFlag<HardEvent::FIX_M>(evFix[qSlot]);
    st.evFixPending[qSlot] = true;
}

__aicore__ inline void IssueDw0Mmad(
    const LocalTensor<float>& l0C,
    const LocalTensor<float>& l0A,
    const LocalTensor<float>& l0BAll,
    const LocalTensor<float>& l1BPinned,
    const LocalTensor<float>& c2Bias,
    uint32_t tapIdx, uint32_t tapElems, uint32_t curK,
    uint32_t bM, uint32_t bN, uint32_t qSlot,
    bool initL0C, bool withBias, bool pinL0B,
    Dw0FixState& st)
{
    const event_t evB[2] = {EVENT_ID2, EVENT_ID3};
    if (initL0C) {
        WaitDw0FixSlot(st, qSlot);
    } else if (UsesShortAccumulator(bM, bN)) {
        PipeBarrier<PIPE_M>();
    }

    if (pinL0B) {
        const LocalTensor<float> l0BTap = l0BAll[tapIdx * tapElems];
        if (initL0C && withBias) {
            MmadParams mm{static_cast<uint16_t>(bM), static_cast<uint16_t>(bN), static_cast<uint16_t>(curK), 0U, false, false};
            Mmad(l0C, l0A, l0BTap, c2Bias, mm);
        } else {
            MmadParams mm{static_cast<uint16_t>(bM), static_cast<uint16_t>(bN), static_cast<uint16_t>(curK), 0U, false, initL0C};
            Mmad(l0C, l0A, l0BTap, mm);
        }
    } else {
        const uint32_t bSlot = st.bStep & 1U;
        LocalTensor<float> l0B(TPosition::B2, bSlot * 32768U, 8192U);
        if (st.bStep >= 2U) {
            WaitFlag<HardEvent::M_MTE1>(evB[bSlot]);
        }
        const uint8_t rep2d = static_cast<uint8_t>((curK >> 3U) * (bN >> 4U));
        LoadData(l0B, l1BPinned[tapIdx * tapElems], LoadData2DParams{0U, rep2d, 1U, 0U, 0U, false, 0U});
        SetFlag<HardEvent::MTE1_M>(evB[bSlot]);
        WaitFlag<HardEvent::MTE1_M>(evB[bSlot]);
        if (initL0C && withBias) {
            MmadParams mm{static_cast<uint16_t>(bM), static_cast<uint16_t>(bN), static_cast<uint16_t>(curK), 0U, false, false};
            Mmad(l0C, l0A, l0B, c2Bias, mm);
        } else {
            MmadParams mm{static_cast<uint16_t>(bM), static_cast<uint16_t>(bN), static_cast<uint16_t>(curK), 0U, false, initL0C};
            Mmad(l0C, l0A, l0B, mm);
        }
        SetFlag<HardEvent::M_MTE1>(evB[bSlot]);
        ++st.bStep;
    }
}

static __aicore__ __attribute__((noinline, aligned(128))) void RunPolyNd2NzDw0Aic(
    GM_ADDR x, GM_ADDR b, GM_ADDR workspace, const ConvTranspose2DTilingData& td)
{
    const uint32_t aicIdx = static_cast<uint32_t>(GetBlockIdx());
    if (aicIdx >= td.usedAic) {
        return;
    }

    GlobalTensor<float> gmX, gmWsW, gmOutF;
    gmX.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
    gmWsW.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));
    gmOutF.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + td.wsWBytes));

    uint32_t cgIdx = 0U, workerInCg = 0U;
    SplitCgAndWorker(aicIdx, td.numCoGroups, cgIdx, workerInCg);
    const uint32_t workersPerCg = td.numHStrips & 0xFFU;
    const bool localW = ((td.numHStrips & 0x2000U) != 0U);
    const uint32_t bN = td.maxCoSub;
    const uint32_t tHMax = td.ihStep;
    const uint32_t C_in = td.C_in;
    const uint32_t H_in = td.H_in;
    const uint32_t W_in = td.W_in;
    const uint32_t tapElems = C_in * bN;
    const uint32_t totalWElemsAligned = (9U * tapElems + 255U) & ~255U;
    const uint64_t cgWBase = static_cast<uint64_t>(localW ? aicIdx : cgIdx) * totalWElemsAligned;
    const uint32_t l1ABase0 = td.aux0;
    const uint32_t slotBytes = td.aux1;
    const uint32_t slotElems = slotBytes >> 2U;
    const bool pinL0B = ((td.aux2 & 2U) != 0U);
    const uint64_t wsOutSlotBytes = static_cast<uint64_t>(td.wsOutSlotFloats) * 4ULL;

    Nd2NzHybridIter it;
    it.Init(td.N, H_in, W_in, workersPerCg, workerInCg, 1U, tHMax, false);

    Nd2NzTileDesc curD;
    bool hasCur = it.Next(curD);
    if (!hasCur) {
        CrossCoreWaitFlag<0x2>(DW0_FLAG_S1_V2C);
        if (!localW) {
            CrossCoreSetFlag<0x0, PIPE_MTE3>(DW0_FLAG_S1_C2C);
            CrossCoreWaitFlag<0x0>(DW0_FLAG_S1_C2C);
        }
        return;
    }

    LocalTensor<float> l1BPinned(TPosition::B1, 0U, l1ABase0 >> 2U);
    LocalTensor<float> l1ASlot[2] = {
        LocalTensor<float>(TPosition::A1, l1ABase0, slotElems),
        LocalTensor<float>(TPosition::A1, l1ABase0 + slotBytes, slotElems)
    };
    const event_t evX[2] = {EVENT_ID4, EVENT_ID5};
    bool xFreePending[2] = {false, false};
    bool xLoadPending[2] = {false, false};

    LoadTileXNd2Nz<float>(l1ASlot[0], gmX, curD, C_in, H_in, W_in, td.W_out, false);
    SetFlag<HardEvent::MTE2_MTE1>(evX[0]);
    xLoadPending[0] = true;

    const uint32_t coGrp0 = cgIdx * bN;
    const uint32_t validBiasCols =
        (coGrp0 + bN <= td.C_out) ? bN : ((coGrp0 < td.C_out) ? (td.C_out - coGrp0) : 0U);
    const bool useBiasBt = (td.hasBias != 0U) && (validBiasCols > 0U);
    LocalTensor<float> c2Bias(TPosition::C2, 0U, 256U);
    if (useBiasBt) {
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

    CrossCoreWaitFlag<0x2>(DW0_FLAG_S1_V2C);
    if (!localW) {
        CrossCoreSetFlag<0x0, PIPE_MTE3>(DW0_FLAG_S1_C2C);
        CrossCoreWaitFlag<0x0>(DW0_FLAG_S1_C2C);
    }

    if (pinL0B) {
        DataCopy(l1BPinned, gmWsW[cgWBase], 9U * tapElems);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    } else {
        DataCopy(l1BPinned[0U], gmWsW[cgWBase], tapElems);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        if (!localW) {
            const uint32_t rot = workerInCg & 3U;
            if (rot == 0U) {
                DataCopy(l1BPinned[tapElems], gmWsW[cgWBase + tapElems], 8U * tapElems);
            } else {
                const uint32_t splitT = 1U + (rot << 1U);
                const uint32_t hiCnt = 9U - splitT;
                DataCopy(l1BPinned[splitT * tapElems], gmWsW[cgWBase + splitT * tapElems], hiCnt * tapElems);
                DataCopy(l1BPinned[tapElems], gmWsW[cgWBase + tapElems], (rot << 1U) * tapElems);
            }
        } else {
            DataCopy(l1BPinned[tapElems], gmWsW[cgWBase + tapElems], 8U * tapElems);
        }
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
    }

    const bool useSixL0C = (tHMax * W_in * bN <= 4096U);
    const uint32_t l0cSlotBytes = useSixL0C ? 16384U : 32768U;
    const uint32_t l0cSlotFloats = useSixL0C ? 4096U : 8192U;
    LocalTensor<float> l0A[2] = {
        LocalTensor<float>(TPosition::A2, 0U, 8192U),
        LocalTensor<float>(TPosition::A2, 32768U, 8192U)
    };
    LocalTensor<float> l0BAll(TPosition::B2, 0U, 16384U);
    LocalTensor<float> l0C[6] = {
        LocalTensor<float>(TPosition::CO1, 0U * l0cSlotBytes, l0cSlotFloats),
        LocalTensor<float>(TPosition::CO1, 1U * l0cSlotBytes, l0cSlotFloats),
        LocalTensor<float>(TPosition::CO1, 2U * l0cSlotBytes, l0cSlotFloats),
        LocalTensor<float>(TPosition::CO1, 3U * l0cSlotBytes, l0cSlotFloats),
        LocalTensor<float>(TPosition::CO1, useSixL0C ? (4U * 16384U) : 0U, l0cSlotFloats),
        LocalTensor<float>(TPosition::CO1, useSixL0C ? (5U * 16384U) : 32768U, l0cSlotFloats)
    };
    const uint32_t qP3a = useSixL0C ? 4U : 0U;
    const uint32_t qP3b = useSixL0C ? 5U : 1U;

    if (pinL0B) {
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        const uint8_t repAll = static_cast<uint8_t>(9U * (C_in >> 3U) * (bN >> 4U));
        LoadData(l0BAll, l1BPinned, LoadData2DParams{0U, repAll, 1U, 0U, 0U, false, 0U});
        SetFlag<HardEvent::MTE1_M>(EVENT_ID2);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID2);
    }

    Dw0FixState st;
    uint32_t tileIdx = 0U;
    bool l0APending[2] = {false, false};

#pragma clang loop unroll(disable)
    while (hasCur) {
        Nd2NzTileDesc nextD;
        const bool hasNext = it.Next(nextD);

        const uint32_t bM = curD.curTh * W_in;
        const uint32_t slotPix = (curD.curTh + 1U) * W_in;
        const uint32_t curS = tileIdx & 1U;
        const uint32_t nextS = curS ^ 1U;

        if (hasNext) {
            if (xFreePending[nextS]) {
                WaitFlag<HardEvent::MTE1_MTE2>(evX[nextS]);
                xFreePending[nextS] = false;
            }
            LoadTileXNd2Nz<float>(l1ASlot[nextS], gmX, nextD, C_in, H_in, W_in, td.W_out, false);
            SetFlag<HardEvent::MTE2_MTE1>(evX[nextS]);
            xLoadPending[nextS] = true;
        }

        if (tileIdx >= 2U) {
            CrossCoreWaitFlag<0x2>(DW0_FLAG_S3_V2C);
        }
        const uint64_t slotByteBase = static_cast<uint64_t>(aicIdx * 2U + curS) * wsOutSlotBytes;
        const uint64_t phBytesF = static_cast<uint64_t>(bN) * static_cast<uint64_t>(bM) * 4ULL;
        const uint64_t offP0  = slotByteBase;
        const uint64_t offP1a = slotByteBase + phBytesF;
        const uint64_t offP1b = offP1a + phBytesF;
        const uint64_t offP2  = offP1b + phBytesF;
        const uint64_t offP3a = offP2 + phBytesF;
        const uint64_t offP3b = offP3a + phBytesF;

        if (xLoadPending[curS]) {
            WaitFlag<HardEvent::MTE2_MTE1>(evX[curS]);
            xLoadPending[curS] = false;
        }
        if (l0APending[0]) {
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            l0APending[0] = false;
        }
        LoadDw0L1ToL0A(l0A[0], l1ASlot[curS], C_in, slotPix, 0U, bM);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);

        if (!pinL0B && tileIdx == 0U) {
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        }
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);

        IssueDw0Mmad(l0C[0], l0A[0], l0BAll, l1BPinned, c2Bias, 0U, tapElems, C_in, bM, bN, 0U, true, useBiasBt, pinL0B, st);
        FlushDw0L0C(gmOutF, l0C[0], bM, bN, 0U, offP0, st);

        if (!pinL0B && tileIdx == 0U) {
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
        }

        IssueDw0Mmad(l0C[1], l0A[0], l0BAll, l1BPinned, c2Bias, 3U, tapElems, C_in, bM, bN, 1U, true, useBiasBt, pinL0B, st);
        FlushDw0L0C(gmOutF, l0C[1], bM, bN, 1U, offP1a, st);

        IssueDw0Mmad(l0C[2], l0A[0], l0BAll, l1BPinned, c2Bias, 6U, tapElems, C_in, bM, bN, 2U, true, false, pinL0B, st);
        FlushDw0L0C(gmOutF, l0C[2], bM, bN, 2U, offP1b, st);
        CrossCoreSetFlag<0x2, PIPE_FIX>(DW0_FLAG_S3_C2V);

        if (l0APending[1]) {
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
            l0APending[1] = false;
        }
        LoadDw0L1ToL0A(l0A[1], l1ASlot[curS], C_in, slotPix, W_in, bM);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
        SetFlag<HardEvent::MTE1_MTE2>(evX[curS]);
        xFreePending[curS] = true;

        IssueDw0Mmad(l0C[3], l0A[0], l0BAll, l1BPinned, c2Bias, 1U, tapElems, C_in, bM, bN, 3U, true, useBiasBt, pinL0B, st);
        IssueDw0Mmad(l0C[qP3a], l0A[0], l0BAll, l1BPinned, c2Bias, 4U, tapElems, C_in, bM, bN, qP3a, true, useBiasBt, pinL0B, st);
        IssueDw0Mmad(l0C[qP3b], l0A[0], l0BAll, l1BPinned, c2Bias, 7U, tapElems, C_in, bM, bN, qP3b, true, false, pinL0B, st);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        l0APending[0] = true;

        WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);

        IssueDw0Mmad(l0C[3], l0A[1], l0BAll, l1BPinned, c2Bias, 2U, tapElems, C_in, bM, bN, 3U, false, false, pinL0B, st);
        FlushDw0L0C(gmOutF, l0C[3], bM, bN, 3U, offP2, st);

        IssueDw0Mmad(l0C[qP3a], l0A[1], l0BAll, l1BPinned, c2Bias, 5U, tapElems, C_in, bM, bN, qP3a, false, false, pinL0B, st);
        FlushDw0L0C(gmOutF, l0C[qP3a], bM, bN, qP3a, offP3a, st);

        IssueDw0Mmad(l0C[qP3b], l0A[1], l0BAll, l1BPinned, c2Bias, 8U, tapElems, C_in, bM, bN, qP3b, false, false, pinL0B, st);
        FlushDw0L0C(gmOutF, l0C[qP3b], bM, bN, qP3b, offP3b, st);
        CrossCoreSetFlag<0x2, PIPE_FIX>(DW0_FLAG_S3_C2V);

        SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
        l0APending[1] = true;

        ++tileIdx;
        hasCur = hasNext;
        curD = nextD;
    }

    for (uint32_t s = 0U; s < 2U; ++s) {
        if (xFreePending[s]) {
            WaitFlag<HardEvent::MTE1_MTE2>(evX[s]);
        }
    }
    if (l0APending[0]) WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
    if (l0APending[1]) WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
    if (!pinL0B) {
        const event_t evB[2] = {EVENT_ID2, EVENT_ID3};
        const uint32_t remB = (st.bStep < 2U) ? st.bStep : 2U;
        for (uint32_t i = 0U; i < remB; ++i) {
            WaitFlag<HardEvent::M_MTE1>(evB[(st.bStep - 1U - i) & 1U]);
        }
    }
    for (uint32_t q = 0U; q < 6U; ++q) {
        WaitDw0FixSlot(st, q);
    }
    const uint32_t remWs = (tileIdx < 2U) ? tileIdx : 2U;
    for (uint32_t i = 0U; i < remWs; ++i) {
        CrossCoreWaitFlag<0x2>(DW0_FLAG_S3_V2C);
    }
}

static __aicore__ __attribute__((noinline, aligned(128))) void RunPolyNd2NzDw0Stage3Aiv(
    GM_ADDR y, GM_ADDR workspace, const ConvTranspose2DTilingData& td)
{
    const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t aicIdx = aivIdx >> 1U;
    const uint32_t subIdx = aivIdx & 1U;

    GlobalTensor<float> gmY, gmOutF;
    gmY.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
    gmOutF.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace + td.wsWBytes));

    constexpr uint32_t kP1aRel = 8192U;
    constexpr uint32_t kP1bRel = 16384U;
    constexpr uint32_t kSlotStride = 25088U;
    constexpr uint32_t kEvenOff = 50176U;
    constexpr uint32_t kEvenBytes = 49152U;
    constexpr uint32_t kOddOff = 99328U;
    constexpr uint32_t kOddBytes = 24576U;

    const uint32_t slotBaseUb[2] = {0U, kSlotStride};
    LocalTensor<float> ubEvenCache(TPosition::VECCALC, kEvenOff, kEvenBytes >> 2U);
    LocalTensor<float> ubOddScratch(TPosition::VECCALC, kOddOff, kOddBytes >> 2U);
    LocalTensor<float> ubOutA(TPosition::VECCALC, 131072U, 8192U);
    LocalTensor<float> ubOutB(TPosition::VECCALC, 163840U, 8192U);
    __ubuf__ float* evenCachePtr = reinterpret_cast<__ubuf__ float*>(ubEvenCache.GetPhyAddr());
    __ubuf__ float* oddScratchPtr = reinterpret_cast<__ubuf__ float*>(ubOddScratch.GetPhyAddr());

    uint32_t cgIdx = 0U, workerInCg = 0U;
    SplitCgAndWorker(aicIdx, td.numCoGroups, cgIdx, workerInCg);
    const uint32_t workersPerCg = td.numHStrips & 0xFFU;
    const uint32_t bN = td.maxCoSub;
    const uint32_t tHMax = td.ihStep;
    const uint32_t W_in = td.W_in;
    const uint32_t coGrp0 = cgIdx * bN;
    const uint32_t numGrp = bN >> 4U;
    uint32_t myGrpStart = 0U, myGrpCnt = 0U;
    GetBalancedSlice(numGrp, 2U, subIdx, myGrpStart, myGrpCnt);

    const uint32_t planeElems = td.H_out * td.W_out;
    const bool planeAligned32 = ((planeElems & 7U) == 0U) && ((planeElems >> 3U) <= 65535U);
    const uint64_t wsOutSlotBytes = static_cast<uint64_t>(td.wsOutSlotFloats) * 4ULL;

    Nd2NzHybridIter it;
    it.Init(td.N, td.H_in, W_in, workersPerCg, workerInCg, 1U, tHMax, false);

    uint32_t tileCounter = 0U;
    uint32_t pChunkCounter = 0U;
    uint32_t outCounter = 0U;
    const event_t evP[2] = {EVENT_ID0, EVENT_ID1};

    Nd2NzTileDesc d;
    while (it.Next(d)) {
        const uint32_t bM = d.curTh * W_in;
        const uint32_t wsSlot = tileCounter & 1U;
        const uint64_t slotByteBase = static_cast<uint64_t>(aicIdx * 2U + wsSlot) * wsOutSlotBytes;
        ++tileCounter;

        const uint32_t grpElems = bM << 4U;
        const uint64_t phBytesF = static_cast<uint64_t>(bN) * static_cast<uint64_t>(bM) * 4ULL;
        const uint64_t parBaseOff[2] = {slotByteBase, slotByteBase + 3ULL * phBytesF};

        const uint32_t chStride = 2U * bM;
        const uint32_t evenGrpStride = 16U * chStride;
        const uint32_t rowPitch = 2U * W_in;
        const uint32_t validOutCols = (rowPitch <= td.W_out) ? rowPitch : td.W_out;
        const uint32_t oy0 = 2U * d.qh0;
        const uint32_t oyEnd = ((oy0 + 2U * d.curTh) < td.H_out) ? (oy0 + 2U * d.curTh) : td.H_out;
        const uint32_t validOutRows = (oyEnd > oy0) ? (oyEnd - oy0) : 0U;
        const uint16_t useEvenRows = static_cast<uint16_t>((validOutRows + 1U) >> 1U);
        const uint16_t useOddRows = static_cast<uint16_t>(validOutRows >> 1U);
        const bool fuseFullRows =
            (d.curTh >= 2U) && (validOutRows >= 2U) && (validOutCols > 0U) &&
            (myGrpCnt * evenGrpStride * 4U <= kEvenBytes) &&
            (evenGrpStride * 4U <= kOddBytes) &&
            (16U * validOutRows * rowPitch * 4U <= 32768U);
        const bool fuseDirect32 =
            fuseFullRows && (validOutCols == rowPitch) && (td.W_out == rowPitch) && planeAligned32;

#pragma clang loop unroll(disable)
        for (uint32_t par = 0U; par < 2U; ++par) {
            CrossCoreWaitFlag<0x2>(DW0_FLAG_S3_C2V);
            const uint64_t p0BaseBytes = parBaseOff[par];
            const uint64_t p1aBaseBytes = p0BaseBytes + phBytesF;
            const uint64_t p1bBaseBytes = p1aBaseBytes + phBytesF;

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
                    const uint32_t uBase = slotBaseUb[ldSlot];
                    LocalTensor<float> ubP0(TPosition::VECCALC, uBase, 2048U);
                    LocalTensor<float> ubP1a(TPosition::VECCALC, uBase + kP1aRel, 2048U);
                    LocalTensor<float> ubP1b(TPosition::VECCALC, uBase + kP1bRel, 2176U);
                    DataCopy(ubP0, gmOutF[(p0BaseBytes >> 2U) + static_cast<uint64_t>(grp) * grpElems], grpElems);
                    DataCopy(ubP1a, gmOutF[(p1aBaseBytes >> 2U) + static_cast<uint64_t>(grp) * grpElems], grpElems);
                    DataCopy(ubP1b, gmOutF[(p1bBaseBytes >> 2U) + static_cast<uint64_t>(grp) * grpElems], grpElems);
                    if (par == 1U && ldLi + 1U == myGrpCnt) {
                        CrossCoreSetFlag<0x2, PIPE_MTE2>(DW0_FLAG_S3_V2C);
                    }
                    SetFlag<HardEvent::MTE2_V>(evP[ldSlot]);
                    ++pChunkCounter;
                }

                const uint32_t curSlot = (pChunkCounter - ((li + 1U < myGrpCnt) ? 2U : 1U)) & 1U;
                WaitFlag<HardEvent::MTE2_V>(evP[curSlot]);
                const uint32_t uBase = slotBaseUb[curSlot];
                LocalTensor<float> ubP0(TPosition::VECCALC, uBase, 2048U);
                LocalTensor<float> ubP1a(TPosition::VECCALC, uBase + kP1aRel, 2048U);
                LocalTensor<float> ubP1b(TPosition::VECCALC, uBase + kP1bRel, 2176U);

                const uint32_t grp = myGrpStart + li;
                const uint32_t coBase = coGrp0 + (grp << 4U);
                const uint16_t validCh = static_cast<uint16_t>(
                    (coBase + 16U <= td.C_out) ? 16U : ((coBase < td.C_out) ? td.C_out - coBase : 0U));

                if (validOutRows == 0U || validCh == 0U || (fuseFullRows && par == 1U && useOddRows == 0U) ||
                    (!fuseFullRows && (((par == 0U) ? useEvenRows : useOddRows) == 0U || validOutCols == 0U))) {
                    SetFlag<HardEvent::V_MTE2>(evP[curSlot]);
                    continue;
                }

                const uint32_t rowStrideF = W_in << 4U;
#pragma clang loop unroll(disable)
                for (uint32_t r = 1U; r <= d.curTh; ++r) {
                    Duplicate(ubP1b[r * rowStrideF], 0.0f, 16);
                }
                PipeBarrier<PIPE_V>();
                Add(ubP1a, ubP1a, ubP1b[16U], grpElems);
                PipeBarrier<PIPE_V>();

                __ubuf__ float* p0Ptr = reinterpret_cast<__ubuf__ float*>(ubP0.GetPhyAddr());
                __ubuf__ float* p1Ptr = reinterpret_cast<__ubuf__ float*>(ubP1a.GetPhyAddr());

                if (fuseFullRows) {
                    __ubuf__ float* interTarget = (par == 0U) ? (evenCachePtr + li * evenGrpStride) : oddScratchPtr;
                    TransInterleave2Px16HalfTo8x2PF32(interTarget, p0Ptr, p1Ptr, bM, chStride);
                    if (validCh > 8U) {
                        TransInterleave2Px16HalfTo8x2PF32(
                            interTarget + 8U * chStride, p0Ptr + 8U, p1Ptr + 8U, bM, chStride);
                    }
                    PipeBarrier<PIPE_V>();
                    SetFlag<HardEvent::V_MTE2>(evP[curSlot]);
                    if (par == 0U) {
                        continue;
                    }

                    const uint32_t outSlot = outCounter & 1U;
                    const event_t evO = outSlot ? EVENT_ID3 : EVENT_ID2;
                    if (outCounter >= 2U) {
                        WaitFlag<HardEvent::MTE3_V>(evO);
                    }
                    LocalTensor<float>& dst = outSlot ? ubOutB : ubOutA;
                    __ubuf__ float* dstTPtr = reinterpret_cast<__ubuf__ float*>(dst.GetPhyAddr());
                    __ubuf__ float* myEvenPtr = evenCachePtr + li * evenGrpStride;
                    const uint32_t chOutElems = validOutRows * rowPitch;
                    if ASCEND_IS_AIV {
                        JoinFloatParityRows(
                            reinterpret_cast<__ubuf__ uint32_t*>(dstTPtr),
                            myEvenPtr, oddScratchPtr,
                            validCh, rowPitch, chStride, 0U, useEvenRows, useOddRows);
                    }
                    PipeBarrier<PIPE_V>();
                    SetFlag<HardEvent::V_MTE3>(evO);
                    WaitFlag<HardEvent::V_MTE3>(evO);

                    if (fuseDirect32) {
                        const uint64_t yPlane0 =
                            (static_cast<uint64_t>(d.nIdx) * td.C_out + coBase) * planeElems +
                            static_cast<uint64_t>(oy0) * td.W_out;
                        const uint32_t outElems = validOutRows * td.W_out;
                        DataCopy(
                            gmY[yPlane0], dst,
                            DataCopyParams{
                                validCh,
                                static_cast<uint16_t>(outElems >> 3U),
                                0U,
                                static_cast<uint16_t>((planeElems - outElems) >> 3U)});
                    } else {
                        const uint64_t yTileBase =
                            (static_cast<uint64_t>(d.nIdx) * td.C_out + coBase) * planeElems +
                            static_cast<uint64_t>(oy0) * td.W_out;
                        const uint32_t occBlks = (validOutCols + 7U) >> 3U;
                        const DataCopyExtParams copyRowsFused{
                            static_cast<uint16_t>(validOutRows),
                            validOutCols * 4U,
                            (rowPitch >> 3U) - occBlks,
                            (td.W_out - validOutCols) * 4U,
                            0U};
                        for (uint32_t c = 0U; c < validCh; ++c) {
                            DataCopyPad(gmY[yTileBase + static_cast<uint64_t>(c) * planeElems],
                                        dst[c * chOutElems], copyRowsFused);
                        }
                    }
                    SetFlag<HardEvent::MTE3_V>(evO);
                    ++outCounter;
                    continue;
                }

                const uint16_t rows = (par == 0U) ? useEvenRows : useOddRows;
                const uint32_t outSlot = outCounter & 1U;
                const event_t evO = outSlot ? EVENT_ID3 : EVENT_ID2;
                if (outCounter >= 2U) {
                    WaitFlag<HardEvent::MTE3_V>(evO);
                }
                LocalTensor<float>& dst = outSlot ? ubOutB : ubOutA;
                __ubuf__ float* interleaved = reinterpret_cast<__ubuf__ float*>(dst.GetPhyAddr());
                TransInterleave2Px16HalfTo8x2PF32(interleaved, p0Ptr, p1Ptr, bM);
                if (validCh > 8U) {
                    TransInterleave2Px16HalfTo8x2PF32(interleaved + 8U * chStride, p0Ptr + 8U, p1Ptr + 8U, bM);
                }
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE2>(evP[curSlot]);
                SetFlag<HardEvent::V_MTE3>(evO);
                WaitFlag<HardEvent::V_MTE3>(evO);

                const uint64_t yBase =
                    (static_cast<uint64_t>(d.nIdx) * td.C_out + coBase) * planeElems +
                    static_cast<uint64_t>(oy0 + par) * td.W_out;
                const uint32_t occupiedBlocks = (validOutCols + 7U) >> 3U;
                const bool alignedY32 =
                    ((validOutCols & 7U) == 0U) && ((td.W_out & 7U) == 0U) && (((yBase * 4ULL) & 31ULL) == 0ULL);
                if (rows == 1U) {
                    if (alignedY32 && (((planeElems - validOutCols) >> 3U) <= 65535U)) {
                        DataCopy(
                            gmY[yBase], dst,
                            DataCopyParams{
                                validCh,
                                static_cast<uint16_t>(occupiedBlocks),
                                static_cast<uint16_t>((chStride >> 3U) - occupiedBlocks),
                                static_cast<uint16_t>((planeElems - validOutCols) >> 3U)});
                    } else {
                        const DataCopyExtParams copyChannels{
                            validCh, validOutCols * 4U, (chStride >> 3U) - occupiedBlocks,
                            (planeElems - validOutCols) * 4U, 0U};
                        DataCopyPad(gmY[yBase], dst, copyChannels);
                    }
                } else {
                    if (alignedY32 && (((2U * td.W_out - validOutCols) >> 3U) <= 65535U)) {
                        const DataCopyParams copyRowsAligned{
                            rows,
                            static_cast<uint16_t>(occupiedBlocks),
                            static_cast<uint16_t>((rowPitch >> 3U) - occupiedBlocks),
                            static_cast<uint16_t>((2U * td.W_out - validOutCols) >> 3U)};
                        for (uint32_t c = 0U; c < validCh; ++c) {
                            DataCopy(gmY[yBase + static_cast<uint64_t>(c) * planeElems],
                                     dst[c * chStride], copyRowsAligned);
                        }
                    } else {
                        const DataCopyExtParams copyRows{
                            rows, validOutCols * 4U, (rowPitch >> 3U) - occupiedBlocks,
                            (2U * td.W_out - validOutCols) * 4U, 0U};
                        for (uint32_t c = 0U; c < validCh; ++c) {
                            DataCopyPad(gmY[yBase + static_cast<uint64_t>(c) * planeElems],
                                        dst[c * chStride], copyRows);
                        }
                    }
                }
                SetFlag<HardEvent::MTE3_V>(evO);
                ++outCounter;
            }
        }
    }

    const uint32_t remP = (pChunkCounter < 2U) ? pChunkCounter : 2U;
    for (uint32_t s = 0U; s < remP; ++s) {
        WaitFlag<HardEvent::V_MTE2>(evP[(pChunkCounter - 1U - s) & 1U]);
    }
    const uint32_t remOut = (outCounter < 2U) ? outCounter : 2U;
    for (uint32_t s = 0U; s < remOut; ++s) {
        WaitFlag<HardEvent::MTE3_V>(((outCounter - 1U - s) & 1U) ? EVENT_ID3 : EVENT_ID2);
    }
}

static __aicore__ __attribute__((noinline, aligned(128))) void RunPolyNd2NzDw0Aiv(
    GM_ADDR w, GM_ADDR y, GM_ADDR workspace, const ConvTranspose2DTilingData& td)
{
    const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t aicIdx = aivIdx >> 1U;
    const uint32_t totalAiv = td.usedAic * 2U;
    if (aicIdx >= td.usedAic) {
        return;
    }

    GlobalTensor<float> gmW, gmWsW;
    gmW.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w));
    gmWsW.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));

    PackWDirectK3S2<float>(gmW, gmWsW, td, aivIdx, totalAiv);
    CrossCoreSetFlag<0x2, PIPE_MTE3>(DW0_FLAG_S1_V2C);

    SetFlag<HardEvent::V_MTE2>(EVENT_ID4);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);

    RunPolyNd2NzDw0Stage3Aiv(y, workspace, td);
}

__aicore__ inline void RunPolyNd2NzDw0ConvTranspose2D(
    GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR workspace,
    const ConvTranspose2DTilingData& td)
{
    if ASCEND_IS_AIC {
        RunPolyNd2NzDw0Aic(x, b, workspace, td);
    }
    if ASCEND_IS_AIV {
        RunPolyNd2NzDw0Aiv(w, y, workspace, td);
    }
}

}

#endif
