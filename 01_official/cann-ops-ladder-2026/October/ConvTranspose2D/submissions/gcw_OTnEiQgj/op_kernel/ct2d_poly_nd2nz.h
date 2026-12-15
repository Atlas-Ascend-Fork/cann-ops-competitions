#ifndef CT2D_POLY_ND2NZ_H
#define CT2D_POLY_ND2NZ_H

#include "ct2d_polyphase_mix.h"

namespace NsConvTranspose2D {

constexpr uint16_t ND2NZ_FLAG_S1_V2C = 6U;
constexpr uint16_t ND2NZ_FLAG_S1_C2C = 7U;
constexpr uint16_t ND2NZ_FLAG_S3_C2V = 8U;
constexpr uint16_t ND2NZ_FLAG_S3_V2C = 9U;

__aicore__ inline uint32_t Nd2NzTapKIdx(uint32_t t)
{
    constexpr uint32_t kMap[9] = {4U, 7U, 1U, 5U, 8U, 2U, 3U, 6U, 0U};
    return kMap[t];
}

struct Nd2NzTileDesc {
    uint32_t nIdx = 0U;
    uint32_t qh0 = 0U;
    uint32_t curTh = 1U;
    uint32_t colStart = 0U;
    uint32_t tileW = 64U;
    bool isRightEdge = true;
};

struct Nd2NzHybridIter {
    uint32_t fixedN = 0U;
    uint32_t H_in = 64U;
    uint32_t W_in = 64U;
    uint32_t halfW = 32U;
    uint32_t colBase = 0U;
    uint32_t baseTileW = 64U;
    bool baseRightEdge = true;
    bool halfRowBal = false;
    bool flatBatch = false;
    uint32_t tHMax = 2U;
    uint32_t curPos = 0U;
    uint32_t endPos = 0U;

    __aicore__ inline void Init(
        uint32_t N, uint32_t hIn, uint32_t wIn,
        uint32_t workersPerCg, uint32_t workerInCg,
        uint32_t nCols, uint32_t maxTh, bool useHalfRowBal)
    {
        H_in = hIn;
        W_in = wIn;
        halfW = wIn >> 1U;
        tHMax = maxTh;

        const uint32_t totalStrips = N * nCols;
        if (nCols == 1U && (workersPerCg % N) != 0U) {
            flatBatch = true;
            halfRowBal = false;
            fixedN = 0U;
            baseTileW = wIn;
            colBase = 0U;
            baseRightEdge = true;
            uint32_t p0 = 0U, pCnt = 0U;
            GetBalancedSlice(N * hIn, workersPerCg, workerInCg, p0, pCnt);
            curPos = p0;
            endPos = p0 + pCnt;
        } else {
            flatBatch = false;
            halfRowBal = useHalfRowBal && (nCols == 1U);
            const uint32_t wPerStrip = workersPerCg / totalStrips;
            const uint32_t stripIdx = workerInCg / wPerStrip;
            const uint32_t wInStrip = workerInCg - stripIdx * wPerStrip;
            fixedN = stripIdx / nCols;
            const uint32_t colIdx = stripIdx - fixedN * nCols;
            baseTileW = wIn / nCols;
            colBase = colIdx * baseTileW;
            baseRightEdge = (colIdx + 1U == nCols);

            uint32_t p0 = 0U, pCnt = 0U;
            if (halfRowBal) {
                GetBalancedSlice(hIn * 2U, wPerStrip, wInStrip, p0, pCnt);
            } else {
                GetBalancedSlice(hIn, wPerStrip, wInStrip, p0, pCnt);
            }
            curPos = p0;
            endPos = p0 + pCnt;
        }
    }

    __aicore__ inline bool Next(Nd2NzTileDesc& d)
    {
        if (curPos >= endPos) {
            return false;
        }
        if (flatBatch) {
            const uint32_t bn = curPos / H_in;
            const uint32_t rowInN = curPos - bn * H_in;
            const uint32_t remBatch = H_in - rowInN;
            const uint32_t remWork = endPos - curPos;
            const uint32_t rem = (remBatch < remWork) ? remBatch : remWork;
            uint32_t take = (rem < tHMax) ? rem : tHMax;
            if (tHMax >= 4U && rem == tHMax + 1U) {
                take = tHMax - 1U;
            }
            d.nIdx = bn;
            d.qh0 = rowInN;
            d.curTh = take;
            d.colStart = 0U;
            d.tileW = W_in;
            d.isRightEdge = true;
            curPos += take;
            return true;
        }
        d.nIdx = fixedN;
        if (halfRowBal) {
            if ((curPos & 1U) != 0U) {
                d.qh0 = curPos >> 1U;
                d.curTh = 1U;
                d.colStart = halfW;
                d.tileW = halfW;
                d.isRightEdge = true;
                curPos += 1U;
            } else {
                const uint32_t remHr = endPos - curPos;
                if (remHr >= 2U) {
                    const uint32_t remFull = remHr >> 1U;
                    uint32_t take = (remFull < tHMax) ? remFull : tHMax;
                    if (tHMax >= 4U && remFull == tHMax + 1U) {
                        take = tHMax - 1U;
                    }
                    d.qh0 = curPos >> 1U;
                    d.curTh = take;
                    d.colStart = 0U;
                    d.tileW = W_in;
                    d.isRightEdge = true;
                    curPos += take << 1U;
                } else {
                    d.qh0 = curPos >> 1U;
                    d.curTh = 1U;
                    d.colStart = 0U;
                    d.tileW = halfW;
                    d.isRightEdge = false;
                    curPos += 1U;
                }
            }
        } else {
            const uint32_t rem = endPos - curPos;
            uint32_t take = (rem < tHMax) ? rem : tHMax;
            if (tHMax >= 4U && rem == tHMax + 1U) {
                take = tHMax - 1U;
            }
            d.qh0 = curPos;
            d.curTh = take;
            d.colStart = colBase;
            d.tileW = baseTileW;
            d.isRightEdge = baseRightEdge;
            curPos += take;
        }
        return true;
    }
};

struct Nd2NzAicState {
    uint32_t cStep = 0U;
    uint32_t tileCounter = 0U;
    bool ev6Pending = false;
    bool ev7Pending = false;
    bool evFixPending[4] = {false, false, false, false};
};

__aicore__ inline void WaitNd2NzFixSlot(Nd2NzAicState& st, uint32_t qSlot)
{
    const event_t evFix[4] = {EVENT_ID2, EVENT_ID3, EVENT_ID4, EVENT_ID5};
    if (st.evFixPending[qSlot]) {
        WaitFlag<HardEvent::FIX_M>(evFix[qSlot]);
        st.evFixPending[qSlot] = false;
    }
}

template <typename T>
__aicore__ inline void ClearNd2NzRow(const LocalTensor<T>& row, uint32_t rowElems)
{
    constexpr uint32_t SHIFT_512B = (sizeof(T) == 2U) ? 8U : 7U;
    InitConstValue(row, InitConstValueParams<T>{static_cast<uint16_t>(rowElems >> SHIFT_512B), 16U, 0U, static_cast<T>(0)});
}

template <typename T>
__aicore__ inline void LoadSingleRowXNd2Nz(
    LocalTensor<T>& l1Dst,
    uint32_t dstElemOff,
    const GlobalTensor<T>& gmX,
    const Nd2NzTileDesc& d, uint32_t ih,
    uint32_t C_in, uint32_t H_in, uint32_t W_in,
    bool isDw1)
{
    const uint32_t rowElems = d.tileW * C_in;
    if (ih >= H_in) {
        ClearNd2NzRow<T>(l1Dst[dstElemOff], rowElems);
        return;
    }
    const uint32_t HW = H_in * W_in;
    const uint32_t dVal = (isDw1 && d.isRightEdge) ? (d.tileW - 1U) : d.tileW;
    const uint64_t srcBase =
        static_cast<uint64_t>(d.nIdx) * static_cast<uint64_t>(C_in) * static_cast<uint64_t>(HW) +
        static_cast<uint64_t>(ih) * static_cast<uint64_t>(W_in) +
        static_cast<uint64_t>(d.colStart + (isDw1 ? 1U : 0U));

    Nd2NzParams p;
    p.ndNum = 1U;
    p.nValue = static_cast<uint16_t>(C_in);
    p.dValue = static_cast<uint16_t>(dVal);
    p.srcNdMatrixStride = 0U;
    p.srcDValue = static_cast<uint16_t>(HW);
    p.dstNzC0Stride = static_cast<uint16_t>(C_in);
    p.dstNzNStride = 1U;
    p.dstNzMatrixStride = 0U;
    DataCopy(l1Dst[dstElemOff], gmX[srcBase], p);
}

template <typename T>
__aicore__ inline void LoadTileXNd2Nz(
    LocalTensor<T>& l1Slot,
    const GlobalTensor<T>& gmX,
    const Nd2NzTileDesc& d,
    uint32_t C_in, uint32_t H_in, uint32_t W_in, uint32_t W_out,
    bool isDw1)
{
    const uint32_t HW = H_in * W_in;
    const uint32_t needH = d.curTh + 1U;
    const uint32_t vH = (d.qh0 + needH <= H_in) ? needH : (H_in - d.qh0);
    const bool dropLastCol = (W_out == 2U * W_in - 1U);
    const bool dropRightCol = isDw1 && d.isRightEdge && !((d.qh0 + vH < H_in) && dropLastCol);
    const uint32_t dVal = dropRightCol ? (d.tileW - 1U) : d.tileW;
    const uint64_t srcBase =
        static_cast<uint64_t>(d.nIdx) * static_cast<uint64_t>(C_in) * static_cast<uint64_t>(HW) +
        static_cast<uint64_t>(d.qh0) * static_cast<uint64_t>(W_in) +
        static_cast<uint64_t>(d.colStart + (isDw1 ? 1U : 0U));
    const uint32_t rowElems = d.tileW * C_in;

    if (d.tileW == W_in && (!isDw1 || dropLastCol)) {
        Nd2NzParams p;
        p.ndNum = 1U;
        p.nValue = static_cast<uint16_t>(C_in);
        p.dValue = static_cast<uint16_t>(isDw1 ? (vH * W_in - 1U) : (vH * W_in));
        p.srcNdMatrixStride = 0U;
        p.srcDValue = static_cast<uint16_t>(HW);
        p.dstNzC0Stride = static_cast<uint16_t>(C_in);
        p.dstNzNStride = 1U;
        p.dstNzMatrixStride = 0U;
        DataCopy(l1Slot, gmX[srcBase], p);
    } else if (rowElems < 16384U) {
        Nd2NzParams p;
        p.ndNum = static_cast<uint16_t>(vH);
        p.nValue = static_cast<uint16_t>(C_in);
        p.dValue = static_cast<uint16_t>(dVal);
        p.srcNdMatrixStride = static_cast<uint16_t>(W_in);
        p.srcDValue = static_cast<uint16_t>(HW);
        p.dstNzC0Stride = static_cast<uint16_t>(C_in);
        p.dstNzNStride = 1U;
        p.dstNzMatrixStride = static_cast<uint16_t>(rowElems);
        DataCopy(l1Slot, gmX[srcBase], p);
    } else {
        Nd2NzParams p;
        p.ndNum = 1U;
        p.nValue = static_cast<uint16_t>(C_in);
        p.dValue = static_cast<uint16_t>(dVal);
        p.srcNdMatrixStride = 0U;
        p.srcDValue = static_cast<uint16_t>(HW);
        p.dstNzC0Stride = static_cast<uint16_t>(C_in);
        p.dstNzNStride = 1U;
        p.dstNzMatrixStride = 0U;
#pragma clang loop unroll(disable)
        for (uint32_t r = 0U; r < vH; ++r) {
            DataCopy(l1Slot[r * rowElems], gmX[srcBase + static_cast<uint64_t>(r) * W_in], p);
        }
    }

    if (vH < needH) {
        ClearNd2NzRow<T>(l1Slot[vH * rowElems], rowElems);
    }
}

template <typename T>
__aicore__ inline void RunNd2NzTapGemm(
    const LocalTensor<T>& l1A,
    const LocalTensor<T>& l1BPinned,
    const GlobalTensor<T>& gmWsOut,
    const LocalTensor<float>& c2Bias, bool useBiasBt,
    uint32_t C_in, uint32_t bN, uint32_t bK,
    uint32_t tapL1Slot, uint32_t kStartPix, uint32_t slotPix,
    uint32_t bM, uint32_t qSlot,
    bool initL0C, bool flushFixpipe,
    uint64_t wsOutPhaseOff,
    Nd2NzAicState& st)
{
    constexpr uint32_t C0_SHIFT = (sizeof(T) == 2U) ? 4U : 3U;
    constexpr uint32_t L0_ELEMS = 32768U / sizeof(T);

    const uint32_t bKShift = (bK == 128U) ? 7U : ((bK == 64U) ? 6U : ((bK == 32U) ? 5U : 4U));
    const uint32_t kSteps = (C_in + bK - 1U) >> bKShift;
    const uint32_t nFraC0 = bN >> 4U;
    const uint32_t tapBase = tapL1Slot * C_in * bN;

    LocalTensor<T> l0A[2] = {
        LocalTensor<T>(TPosition::A2, 0U, L0_ELEMS),
        LocalTensor<T>(TPosition::A2, 32768U, L0_ELEMS)
    };
    LocalTensor<T> l0B[2] = {
        LocalTensor<T>(TPosition::B2, 0U, L0_ELEMS),
        LocalTensor<T>(TPosition::B2, 32768U, L0_ELEMS)
    };
    LocalTensor<float> l0C(TPosition::CO1, qSlot * 32768U, 8192U);
    const event_t evL0[2] = {EVENT_ID0, EVENT_ID1};

    LoadData3DParamsV2<T> ldA;
    if constexpr (sizeof(T) == 4U) {
        ldA.padList[0] = 0U;
        ldA.padList[1] = 0U;
        ldA.padList[2] = 0U;
        ldA.padList[3] = 0U;
        ldA.l1H = 1U;
        ldA.l1W = static_cast<uint16_t>(C_in);
        ldA.channelSize = static_cast<uint16_t>(slotPix);
        ldA.kExtension = static_cast<uint16_t>(bM);
        ldA.kStartPt = static_cast<uint16_t>(kStartPix);
        ldA.strideW = 1U;
        ldA.strideH = 1U;
        ldA.filterW = 1U;
        ldA.filterH = 1U;
        ldA.dilationFilterW = 1U;
        ldA.dilationFilterH = 1U;
        ldA.enTranspose = true;
        ldA.enSmallK = false;
        ldA.padValue = static_cast<T>(0);
    }

#pragma clang loop unroll(disable)
    for (uint32_t m = 0U; m < kSteps; ++m) {
        const uint32_t l0Slot = st.cStep & 1U;
        const uint32_t kOff = m << bKShift;
        const uint32_t curK = (C_in - kOff < bK) ? (C_in - kOff) : bK;

        if (st.cStep >= 2U) {
            WaitFlag<HardEvent::M_MTE1>(evL0[l0Slot]);
        }

        if constexpr (sizeof(T) == 2U) {
            const uint32_t c1In = C_in >> 4U;
            const uint32_t k1Start = kOff >> 4U;
            const uint32_t k1Cnt = curK >> 4U;
            const uint32_t p1Start = kStartPix >> 4U;
            const uint8_t mFra = static_cast<uint8_t>(bM >> 4U);
            const uint16_t dstGapFra = static_cast<uint16_t>(k1Cnt - 1U);
#pragma clang loop unroll(disable)
            for (uint32_t ki = 0U; ki < k1Cnt; ++ki) {
                LoadData(
                    l0A[l0Slot][ki * 256U],
                    l1A[(p1Start * c1In + k1Start + ki) * 256U],
                    LoadData2DParams{0U, mFra, static_cast<uint16_t>(c1In), 0U, dstGapFra, true, 0U});
            }
        } else {
            ldA.mStartPt = static_cast<uint16_t>(kOff);
            ldA.mExtension = static_cast<uint16_t>(curK);
            if (m == 0U) {
                LoadData(l0A[l0Slot], l1A, ldA);
            } else {
                LoadData<T, LOAD3D_NO_RESET>(l0A[l0Slot], l1A, ldA);
            }
        }

        const uint8_t rep2d = static_cast<uint8_t>((curK >> C0_SHIFT) * nFraC0);
        LoadData(
            l0B[l0Slot],
            l1BPinned[tapBase + kOff * bN],
            LoadData2DParams{0U, rep2d, 1U, 0U, 0U, false, 0U});

        SetFlag<HardEvent::MTE1_M>(evL0[l0Slot]);
        WaitFlag<HardEvent::MTE1_M>(evL0[l0Slot]);

        if (initL0C && m == 0U) {
            WaitNd2NzFixSlot(st, qSlot);
        } else if (UsesShortAccumulator(bM, bN)) {
            PipeBarrier<PIPE_M>();
        }

        const bool firstSubM = initL0C && (m == 0U);
        if (firstSubM && useBiasBt) {
            MmadParams mm{static_cast<uint16_t>(bM), static_cast<uint16_t>(bN), static_cast<uint16_t>(curK), 0U, false, false};
            Mmad(l0C, l0A[l0Slot], l0B[l0Slot], c2Bias, mm);
        } else {
            MmadParams mm{static_cast<uint16_t>(bM), static_cast<uint16_t>(bN), static_cast<uint16_t>(curK), 0U, false, firstSubM};
            Mmad(l0C, l0A[l0Slot], l0B[l0Slot], mm);
        }

        SetFlag<HardEvent::M_MTE1>(evL0[l0Slot]);
        ++st.cStep;
    }

    if (flushFixpipe) {
        const event_t evFix[4] = {EVENT_ID2, EVENT_ID3, EVENT_ID4, EVENT_ID5};
        SetFlag<HardEvent::M_FIX>(evFix[qSlot]);
        WaitFlag<HardEvent::M_FIX>(evFix[qSlot]);
        if constexpr (sizeof(T) == 2U) {
            FixpipeParamsV220 fx;
            fx.nSize = static_cast<uint16_t>(bN);
            fx.mSize = static_cast<uint16_t>(bM);
            fx.srcStride = static_cast<uint16_t>(bM);
            fx.dstStride = bM;
            fx.quantPre = QuantMode_t::F322F16;
            fx.reluEn = false;
            fx.ndNum = 1U;
            fx.unitFlag = 0U;
            Fixpipe<half, float, CFG_NZ>(gmWsOut[wsOutPhaseOff], l0C, fx);
        } else {
            const bool splitCh = ((bN & 31U) != 0U);
            DataCopyCO12DstParams co2gm(
                static_cast<uint16_t>(bN),
                static_cast<uint16_t>(bM),
                splitCh ? bM : (2U * bM), bM,
                QuantMode_t::NoQuant, 0U, splitCh, false);
            co2gm.unitFlag = 0U;
            DataCopy(gmWsOut[wsOutPhaseOff], l0C, co2gm);
        }
        SetFlag<HardEvent::FIX_M>(evFix[qSlot]);
        st.evFixPending[qSlot] = true;
    }
}

template <typename T>
static __aicore__ __attribute__((noinline, aligned(128))) void RunPolyNd2NzAic(
    GM_ADDR x, GM_ADDR b, GM_ADDR workspace, const ConvTranspose2DTilingData& td)
{
    const uint32_t aicIdx = static_cast<uint32_t>(GetBlockIdx());
    if (aicIdx >= td.usedAic) {
        return;
    }

    GlobalTensor<T> gmX, gmWsW, gmWsOut;
    gmX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    gmWsW.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(workspace));
    gmWsOut.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(workspace + td.wsWBytes));

    uint32_t cgIdx = 0U, workerInCg = 0U;
    SplitCgAndWorker(aicIdx, td.numCoGroups, cgIdx, workerInCg);
    const uint32_t workersPerCg = td.numHStrips & 0xFFU;
    const bool localW = ((td.numHStrips & 0x2000U) != 0U);
    const uint32_t bN = td.maxCoSub;
    const uint32_t bK = td.bK;
    const uint32_t numCols = td.aux2 & 0xFFFFU;
    const bool swapTap06 = ((td.aux2 >> 16U) & 1U) != 0U;
    const bool halfRowBal = ((td.aux2 >> 17U) & 1U) != 0U;
    const uint32_t tHMax = td.ihStep;
    const uint32_t C_in = td.C_in;
    const uint32_t tapElems = C_in * bN;
    const uint32_t totalWElemsAligned = (9U * tapElems + 255U) & ~255U;
    const uint64_t cgWBase = static_cast<uint64_t>(localW ? aicIdx : cgIdx) * totalWElemsAligned;

    Nd2NzHybridIter it;
    it.Init(td.N, td.H_in, td.W_in, workersPerCg, workerInCg, numCols, tHMax, halfRowBal);

    constexpr uint32_t ELEM_SHIFT = (sizeof(T) == 2U) ? 1U : 2U;
    const uint32_t l1ABase0 = td.aux0 & 0x1FFFFFFFU;

    Nd2NzTileDesc curD;
    bool hasCur = it.Next(curD);
    if (!hasCur) {
        CrossCoreWaitFlag<0x2>(ND2NZ_FLAG_S1_V2C);
        if (!localW) {
            CrossCoreSetFlag<0x0, PIPE_MTE3>(ND2NZ_FLAG_S1_C2C);
            CrossCoreWaitFlag<0x0>(ND2NZ_FLAG_S1_C2C);
        }
        return;
    }

    const uint32_t slotBytes = td.aux1;
    const uint32_t slotElems = slotBytes >> ELEM_SHIFT;

    LocalTensor<T> l1BPinned(TPosition::B1, 0U, l1ABase0 >> ELEM_SHIFT);
    LocalTensor<T> l1ASlot[2] = {
        LocalTensor<T>(TPosition::A1, l1ABase0, slotElems),
        LocalTensor<T>(TPosition::A1, l1ABase0 + slotBytes, slotElems)
    };

    const uint32_t sTap6 = swapTap06 ? 0U : 6U;
    const uint32_t sTap7 = swapTap06 ? 6U : 7U;
    const uint32_t sTap8 = swapTap06 ? 7U : 8U;

    LoadTileXNd2Nz<T>(l1ASlot[0], gmX, curD, C_in, td.H_in, td.W_in, td.W_out, false);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);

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

    LoadTileXNd2Nz<T>(l1ASlot[1], gmX, curD, C_in, td.H_in, td.W_in, td.W_out, true);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);

    CrossCoreWaitFlag<0x2>(ND2NZ_FLAG_S1_V2C);
    if (!localW) {
        CrossCoreSetFlag<0x0, PIPE_MTE3>(ND2NZ_FLAG_S1_C2C);
        CrossCoreWaitFlag<0x0>(ND2NZ_FLAG_S1_C2C);
    }

    DataCopy(l1BPinned[0U], gmWsW[cgWBase], tapElems);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    if (!localW && ((workerInCg & 1U) != 0U)) {
        DataCopy(l1BPinned[3U * tapElems], gmWsW[cgWBase + 3U * tapElems], 3U * tapElems);
        DataCopy(l1BPinned[tapElems], gmWsW[cgWBase + tapElems], 2U * tapElems);
    } else {
        DataCopy(l1BPinned[tapElems], gmWsW[cgWBase + tapElems], 5U * tapElems);
    }
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
    if (swapTap06) {
        DataCopy(l1BPinned[6U * tapElems], gmWsW[cgWBase + 7U * tapElems], 2U * tapElems);
    } else {
        DataCopy(l1BPinned[6U * tapElems], gmWsW[cgWBase + 6U * tapElems], 3U * tapElems);
    }
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);

    Nd2NzAicState st;
    uint32_t slideParity = 0U;

    while (hasCur) {
        const uint32_t tileIdx = st.tileCounter;
        Nd2NzTileDesc nextD;
        const bool hasNext = it.Next(nextD);

        const uint32_t bM = curD.curTh * curD.tileW;
        const uint32_t slotPix = (curD.curTh + 1U) * curD.tileW;
        const uint32_t rowElems = curD.tileW * C_in;
        const uint32_t wsSlot = tileIdx & 1U;
        if (tileIdx >= 2U) {
            CrossCoreWaitFlag<0x2>(ND2NZ_FLAG_S3_V2C);
        }
        const uint64_t slotBase = static_cast<uint64_t>(aicIdx * 2U + wsSlot) * td.wsOutSlotFloats;
        const uint64_t phStride = static_cast<uint64_t>(bN) * static_cast<uint64_t>(bM);

        const uint32_t dh0Pix = (slideParity != 0U) ? curD.tileW : 0U;
        const uint32_t dh1Pix = (slideParity != 0U) ? 0U : curD.tileW;
        const bool canSlideNext = hasNext &&
            (nextD.nIdx == curD.nIdx) &&
            (curD.curTh == 1U) && (nextD.curTh == 1U) &&
            (nextD.tileW == curD.tileW) && (nextD.colStart == curD.colStart) &&
            (nextD.qh0 == curD.qh0 + 1U);
        const uint32_t nextSlideParity = canSlideNext ? (1U - slideParity) : 0U;

        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
        if (tileIdx == 0U || swapTap06) {
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        }

        RunNd2NzTapGemm<T>(
            l1ASlot[0], l1BPinned, gmWsOut, c2Bias, useBiasBt,
            C_in, bN, bK, 0U, dh0Pix, slotPix, bM, 0U,
            true, true, slotBase + 0ULL * phStride, st);

        if (swapTap06) {
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            DataCopy(l1BPinned[0U], gmWsW[cgWBase + 6U * tapElems], tapElems);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        }

        if (tileIdx == 0U) {
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
        }

        RunNd2NzTapGemm<T>(
            l1ASlot[0], l1BPinned, gmWsOut, c2Bias, useBiasBt,
            C_in, bN, bK, 1U, dh0Pix, slotPix, bM, 1U,
            true, false, 0ULL, st);
        RunNd2NzTapGemm<T>(
            l1ASlot[0], l1BPinned, gmWsOut, c2Bias, useBiasBt,
            C_in, bN, bK, 2U, dh1Pix, slotPix, bM, 1U,
            false, true, slotBase + 2ULL * phStride, st);

        RunNd2NzTapGemm<T>(
            l1ASlot[0], l1BPinned, gmWsOut, c2Bias, useBiasBt,
            C_in, bN, bK, 3U, dh0Pix, slotPix, bM, 2U,
            true, false, 0ULL, st);

        RunNd2NzTapGemm<T>(
            l1ASlot[0], l1BPinned, gmWsOut, c2Bias, useBiasBt,
            C_in, bN, bK, 4U, dh0Pix, slotPix, bM, 3U,
            true, false, 0ULL, st);
        RunNd2NzTapGemm<T>(
            l1ASlot[0], l1BPinned, gmWsOut, c2Bias, useBiasBt,
            C_in, bN, bK, 5U, dh1Pix, slotPix, bM, 3U,
            false, false, 0ULL, st);

        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
        st.ev6Pending = true;
        if (hasNext) {
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
            st.ev6Pending = false;
            if (canSlideNext) {
                LoadSingleRowXNd2Nz<T>(
                    l1ASlot[0], (dh0Pix == 0U) ? 0U : rowElems,
                    gmX, nextD, nextD.qh0 + 1U,
                    C_in, td.H_in, td.W_in, false);
            } else {
                LoadTileXNd2Nz<T>(l1ASlot[0], gmX, nextD, C_in, td.H_in, td.W_in, td.W_out, false);
            }
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
        }

        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
        if (swapTap06) {
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        }
        if (tileIdx == 0U) {
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
        }

        RunNd2NzTapGemm<T>(
            l1ASlot[1], l1BPinned, gmWsOut, c2Bias, useBiasBt,
            C_in, bN, bK, sTap6, dh0Pix, slotPix, bM, 2U,
            false, true, slotBase + 1ULL * phStride, st);
        CrossCoreSetFlag<0x2, PIPE_FIX>(ND2NZ_FLAG_S3_C2V);

        if (swapTap06 && hasNext) {
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            DataCopy(l1BPinned[0U], gmWsW[cgWBase], tapElems);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        }

        RunNd2NzTapGemm<T>(
            l1ASlot[1], l1BPinned, gmWsOut, c2Bias, useBiasBt,
            C_in, bN, bK, sTap7, dh0Pix, slotPix, bM, 3U,
            false, false, 0ULL, st);
        RunNd2NzTapGemm<T>(
            l1ASlot[1], l1BPinned, gmWsOut, c2Bias, useBiasBt,
            C_in, bN, bK, sTap8, dh1Pix, slotPix, bM, 3U,
            false, true, slotBase + 3ULL * phStride, st);
        CrossCoreSetFlag<0x2, PIPE_FIX>(ND2NZ_FLAG_S3_C2V);

        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
        st.ev7Pending = true;
        if (hasNext) {
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
            st.ev7Pending = false;
            if (canSlideNext) {
                LoadSingleRowXNd2Nz<T>(
                    l1ASlot[1], (dh0Pix == 0U) ? 0U : rowElems,
                    gmX, nextD, nextD.qh0 + 1U,
                    C_in, td.H_in, td.W_in, true);
            } else {
                LoadTileXNd2Nz<T>(l1ASlot[1], gmX, nextD, C_in, td.H_in, td.W_in, td.W_out, true);
            }
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
        }

        ++st.tileCounter;
        hasCur = hasNext;
        curD = nextD;
        slideParity = nextSlideParity;
    }

    if (st.ev6Pending) {
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
    }
    if (st.ev7Pending) {
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
    }
    const event_t evL0[2] = {EVENT_ID0, EVENT_ID1};
    const uint32_t remL0 = (st.cStep < 2U) ? st.cStep : 2U;
    for (uint32_t i = 0U; i < remL0; ++i) {
        WaitFlag<HardEvent::M_MTE1>(evL0[(st.cStep - 1U - i) & 1U]);
    }
    for (uint32_t q = 0U; q < 4U; ++q) {
        WaitNd2NzFixSlot(st, q);
    }
    const uint32_t remWs = (st.tileCounter < 2U) ? st.tileCounter : 2U;
    for (uint32_t i = 0U; i < remWs; ++i) {
        CrossCoreWaitFlag<0x2>(ND2NZ_FLAG_S3_V2C);
    }
}

template <typename T>
__aicore__ inline void PackWDirectK3S2(
    const GlobalTensor<T>& gmW,
    GlobalTensor<T>& gmWsW,
    const ConvTranspose2DTilingData& td,
    uint32_t aivIdx, uint32_t totalAiv)
{
    constexpr uint32_t C0 = 32U / sizeof(T);
    constexpr uint32_t C0_SHIFT = (sizeof(T) == 2U) ? 4U : 3U;
    const uint32_t C_in = td.C_in;
    const uint32_t C1_in = C_in >> C0_SHIFT;
    const uint32_t bN = td.maxCoSub;
    const uint32_t nSplitsW = (td.coChunk > 0U) ? td.coChunk : 1U;
    const uint32_t nsShift = (nSplitsW == 4U) ? 2U : ((nSplitsW == 2U) ? 1U : 0U);
    const uint32_t subBN = bN >> nsShift;
    const uint32_t c1SubUnits = C1_in << nsShift;
    const bool localW = ((td.numHStrips & 0x2000U) != 0U);
    const uint32_t aicIdx = aivIdx >> 1U;
    const uint32_t subIdx = aivIdx & 1U;
    const uint32_t totalWUnits = localW ? c1SubUnits : (td.numCoGroups * c1SubUnits);
    const uint32_t tapElems = C_in * bN;
    const uint32_t totalWElemsAligned = (9U * tapElems + 255U) & ~255U;

    const uint32_t workerId = localW ? subIdx : aivIdx;
    const uint32_t workerCap = localW ? 2U : totalAiv;
    const uint32_t wWorkers = (totalWUnits < workerCap) ? totalWUnits : workerCap;
    if (workerId < wWorkers) {
        uint32_t u0 = 0U, uCnt = 0U;
        GetBalancedSlice(totalWUnits, wWorkers, workerId, u0, uCnt);
        if (uCnt > 0U) {
            constexpr uint32_t W_IN_ELEMS = 40960U / sizeof(T);
            constexpr uint32_t W_OUT_ELEMS = 36864U / sizeof(T);
            LocalTensor<T> ubWIn[2] = {
                LocalTensor<T>(TPosition::VECCALC, 0U, W_IN_ELEMS),
                LocalTensor<T>(TPosition::VECCALC, 40960U, W_IN_ELEMS)
            };
            LocalTensor<T> ubWTrans(TPosition::VECCALC, 81920U, W_IN_ELEMS);
            LocalTensor<T> ubWOut[2] = {
                LocalTensor<T>(TPosition::VECCALC, 122880U, W_OUT_ELEMS),
                LocalTensor<T>(TPosition::VECCALC, 159744U, W_OUT_ELEMS)
            };
            const event_t evWIn[2] = {EVENT_ID0, EVENT_ID1};
            const event_t evWOut[2] = {EVENT_ID2, EVENT_ID3};
            __ubuf__ T* wTransPtr = reinterpret_cast<__ubuf__ T*>(ubWTrans.GetPhyAddr());
            const uint32_t tapSubElems = C0 * subBN;

            uint32_t curCg = u0 / c1SubUnits;
            uint32_t rem0 = u0 - curCg * c1SubUnits;
            uint32_t curC1 = rem0 >> nsShift;
            uint32_t curNs = rem0 & (nSplitsW - 1U);
            uint32_t prefCg = curCg, prefC1 = curC1, prefNs = curNs;
            uint32_t outCnt = 0U;

#pragma clang loop unroll(disable)
            for (uint32_t idx = 0U; idx < uCnt; ++idx) {
                const uint32_t inSlot = idx & 1U;
                const uint32_t prefLim = (idx == 0U) ? ((uCnt > 1U) ? 2U : 1U) : ((idx + 1U < uCnt) ? 1U : 0U);
#pragma clang loop unroll(disable)
                for (uint32_t p = 0U; p < prefLim; ++p) {
                    const uint32_t ldIdx = (idx == 0U) ? p : (idx + 1U);
                    const uint32_t ldSlot = ldIdx & 1U;
                    if (ldIdx >= 2U) {
                        WaitFlag<HardEvent::V_MTE2>(evWIn[ldSlot]);
                    }
                    LoadWPackCgC1SubDirect<T>(
                        gmW, ubWIn[ldSlot], td.C_out, bN, subBN, 9U,
                        prefCg, prefC1, prefNs, evWIn[ldSlot]);
                    if (++prefNs == nSplitsW) {
                        prefNs = 0U;
                        if (++prefC1 == C1_in) {
                            prefC1 = 0U;
                            ++prefCg;
                        }
                    }
                }

                const uint32_t cg = curCg, c1 = curC1, ns = curNs;
                if (++curNs == nSplitsW) {
                    curNs = 0U;
                    if (++curC1 == C1_in) {
                        curC1 = 0U;
                        ++curCg;
                    }
                }

                WaitFlag<HardEvent::MTE2_V>(evWIn[inSlot]);
                __ubuf__ T* wInPtr = reinterpret_cast<__ubuf__ T*>(ubWIn[inSlot].GetPhyAddr());
                TransC0xPToPxC0<T>(wTransPtr, wInPtr, subBN * 9U);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE2>(evWIn[inSlot]);

                const uint32_t outSlot = outCnt & 1U;
                if (outCnt >= 2U) {
                    WaitFlag<HardEvent::MTE3_V>(evWOut[outSlot]);
                }
                __ubuf__ T* wOutPtr = reinterpret_cast<__ubuf__ T*>(ubWOut[outSlot].GetPhyAddr());
                if ASCEND_IS_AIV {
#pragma clang loop unroll(disable)
                    for (uint32_t t = 0U; t < 9U; ++t) {
                        const uint32_t kIdx = Nd2NzTapKIdx(t);
                        copy_ubuf_to_ubuf(
                            reinterpret_cast<__ubuf__ uint16_t*>(wOutPtr + t * tapSubElems),
                            reinterpret_cast<__ubuf__ uint16_t*>(wTransPtr + kIdx * C0),
                            0, static_cast<uint16_t>(subBN), 1U, 8U, 0U);
                    }
                }
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(evWOut[outSlot]);
                WaitFlag<HardEvent::V_MTE3>(evWOut[outSlot]);

                const uint64_t cgWsBase = static_cast<uint64_t>(localW ? aicIdx : cg) * totalWElemsAligned;
                const uint64_t c1NsOff = static_cast<uint64_t>(c1 * bN + ns * subBN) * C0;
                const uint32_t tapGapBlks = (tapElems - tapSubElems) >> C0_SHIFT;
                if (tapGapBlks <= 65535U) {
                    DataCopy(
                        gmWsW[cgWsBase + c1NsOff],
                        ubWOut[outSlot],
                        DataCopyParams{9U, static_cast<uint16_t>(tapSubElems >> C0_SHIFT), 0U, static_cast<uint16_t>(tapGapBlks)});
                } else {
#pragma clang loop unroll(disable)
                    for (uint32_t t = 0U; t < 9U; ++t) {
                        DataCopy(
                            gmWsW[cgWsBase + static_cast<uint64_t>(t) * tapElems + c1NsOff],
                            ubWOut[outSlot][t * tapSubElems],
                            tapSubElems);
                    }
                }
                SetFlag<HardEvent::MTE3_V>(evWOut[outSlot]);
                ++outCnt;
            }

            const uint32_t remIn = (uCnt < 2U) ? uCnt : 2U;
            for (uint32_t s = 0U; s < remIn; ++s) {
                WaitFlag<HardEvent::V_MTE2>(evWIn[(uCnt - 1U - s) & 1U]);
            }
            const uint32_t remOut = (outCnt < 2U) ? outCnt : 2U;
            for (uint32_t s = 0U; s < remOut; ++s) {
                WaitFlag<HardEvent::MTE3_V>(evWOut[(outCnt - 1U - s) & 1U]);
            }
        }
    }
}

template <typename T>
static __aicore__ __attribute__((noinline, aligned(128))) void RunPolyNd2NzAiv(
    GM_ADDR w, GM_ADDR y, GM_ADDR workspace, const ConvTranspose2DTilingData& td)
{
    const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t aicIdx = aivIdx >> 1U;
    const uint32_t subIdx = aivIdx & 1U;
    const uint32_t totalAiv = td.usedAic * 2U;
    if (aicIdx >= td.usedAic) {
        return;
    }

    constexpr uint32_t ELEM_BYTES = sizeof(T);
    constexpr uint32_t C0_SHIFT = (ELEM_BYTES == 2U) ? 4U : 3U;
    constexpr uint32_t C0_MASK = (ELEM_BYTES == 2U) ? 15U : 7U;
    constexpr uint32_t P_ELEMS = 16384U / ELEM_BYTES;
    constexpr uint32_t OUT_ELEMS = 32768U / ELEM_BYTES;

    GlobalTensor<T> gmW, gmWsW, gmWsOut, gmY;
    gmW.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(w));
    gmY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));
    gmWsW.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(workspace));
    gmWsOut.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(workspace + td.wsWBytes));

    const uint32_t planeElems = td.H_out * td.W_out;

    PackWDirectK3S2<T>(gmW, gmWsW, td, aivIdx, totalAiv);
    CrossCoreSetFlag<0x2, PIPE_MTE3>(ND2NZ_FLAG_S1_V2C);

    SetFlag<HardEvent::V_MTE2>(EVENT_ID4);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);

    LocalTensor<T> ubP[2] = {
        LocalTensor<T>(TPosition::VECCALC, 0U, P_ELEMS),
        LocalTensor<T>(TPosition::VECCALC, 16384U, P_ELEMS)
    };
    LocalTensor<T> ubEvenCache(TPosition::VECCALC, 32768U, 61440U / ELEM_BYTES);
    LocalTensor<T> ubOddScratch(TPosition::VECCALC, 94208U, 20480U / ELEM_BYTES);
    LocalTensor<T> ubOutA(TPosition::VECCALC, 114688U, OUT_ELEMS);
    LocalTensor<T> ubOutB(TPosition::VECCALC, 147456U, OUT_ELEMS);

    __ubuf__ T* evenCachePtr = reinterpret_cast<__ubuf__ T*>(ubEvenCache.GetPhyAddr());
    __ubuf__ T* oddScratchPtr = reinterpret_cast<__ubuf__ T*>(ubOddScratch.GetPhyAddr());

    uint32_t cgIdx = 0U, workerInCg = 0U;
    SplitCgAndWorker(aicIdx, td.numCoGroups, cgIdx, workerInCg);
    const uint32_t workersPerCg = td.numHStrips & 0xFFU;
    const uint32_t bN = td.maxCoSub;
    const bool splitCh = (ELEM_BYTES == 4U) && ((bN & 31U) != 0U);
    const uint32_t chGrp = splitCh ? 8U : 16U;
    const uint32_t chGrpShift = splitCh ? 3U : 4U;
    const uint32_t numCols = td.aux2 & 0xFFFFU;
    const bool halfRowBal = ((td.aux2 >> 17U) & 1U) != 0U;
    const uint32_t tHMax = td.ihStep;
    const uint32_t coGrp0 = cgIdx * bN;
    const uint32_t numGrp = bN >> chGrpShift;
    uint32_t myGrpStart = 0U, myGrpCnt = 0U;
    GetBalancedSlice(numGrp, 2U, subIdx, myGrpStart, myGrpCnt);

    Nd2NzHybridIter it;
    it.Init(td.N, td.H_in, td.W_in, workersPerCg, workerInCg, numCols, tHMax, halfRowBal);

    const bool planeAligned32 = ((planeElems & C0_MASK) == 0U) && ((planeElems >> C0_SHIFT) <= 65535U);

    uint32_t tileCounter = 0U;
    uint32_t pChunkCounter = 0U;
    uint32_t outCounter = 0U;
    const event_t evP[2] = {EVENT_ID0, EVENT_ID1};

    Nd2NzTileDesc d;
    while (it.Next(d)) {
        const uint32_t bM = d.curTh * d.tileW;
        const uint32_t wsSlot = tileCounter & 1U;
        const uint64_t slotBase = static_cast<uint64_t>(aicIdx * 2U + wsSlot) * td.wsOutSlotFloats;
        ++tileCounter;

        const uint32_t planeElemsP = bM << chGrpShift;
        const uint32_t rawChStride = 2U * bM;
        const bool padChBank = (ELEM_BYTES == 2U) && (((rawChStride * ELEM_BYTES) & 511U) == 0U);
        const uint32_t padStep = (ELEM_BYTES == 2U) ? 16U : 8U;
        const uint32_t padChStride = rawChStride + padStep;
        const uint32_t padEvenGrp = chGrp * padChStride;

        const uint32_t rowPitch = 2U * d.tileW;
        const uint32_t oxBase = 2U * d.colStart;
        const uint32_t validOutCols =
            (oxBase + rowPitch <= td.W_out) ? rowPitch : ((oxBase < td.W_out) ? (td.W_out - oxBase) : 0U);
        const uint32_t oy0 = 2U * d.qh0;
        const uint32_t oyEnd = ((oy0 + 2U * d.curTh) < td.H_out) ? (oy0 + 2U * d.curTh) : td.H_out;
        const uint32_t validOutRows = (oyEnd > oy0) ? (oyEnd - oy0) : 0U;
        const uint16_t useEvenRows = static_cast<uint16_t>((validOutRows + 1U) >> 1U);
        const uint16_t useOddRows = static_cast<uint16_t>(validOutRows >> 1U);
        const bool usePadFuse = padChBank &&
            (d.curTh >= 2U) && (validOutRows >= 2U) && (validOutCols > 0U) &&
            (chGrp * validOutRows * rowPitch * ELEM_BYTES <= 32768U) &&
            (myGrpCnt * padEvenGrp * ELEM_BYTES <= 61440U) &&
            (padEvenGrp * ELEM_BYTES <= 20480U);
        const uint32_t chStride = usePadFuse ? padChStride : rawChStride;
        const uint32_t evenGrpStride = chGrp * chStride;
        const bool fuseFullRows =
            (d.curTh >= 2U) && (validOutRows >= 2U) && (validOutCols > 0U) &&
            (myGrpCnt * evenGrpStride * ELEM_BYTES <= 61440U) &&
            (evenGrpStride * ELEM_BYTES <= 20480U) &&
            (chGrp * validOutRows * rowPitch * ELEM_BYTES <= 32768U);
        const bool fuseDirect32 =
            fuseFullRows && (oxBase == 0U) && (validOutCols == rowPitch) &&
            (td.W_out == rowPitch) && planeAligned32;

#pragma clang loop unroll(disable)
        for (uint32_t par = 0U; par < 2U; ++par) {
            const uint32_t pBase = par << 1U;
            CrossCoreWaitFlag<0x2>(ND2NZ_FLAG_S3_C2V);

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
                    DataCopy(
                        ubP[ldSlot][0U],
                        gmWsOut[slotBase + static_cast<uint64_t>(pBase * numGrp + grp) * planeElemsP],
                        planeElemsP);
                    DataCopy(
                        ubP[ldSlot][planeElemsP],
                        gmWsOut[slotBase + static_cast<uint64_t>((pBase + 1U) * numGrp + grp) * planeElemsP],
                        planeElemsP);
                    if (par == 1U && ldLi + 1U == myGrpCnt) {
                        CrossCoreSetFlag<0x2, PIPE_MTE2>(ND2NZ_FLAG_S3_V2C);
                    }
                    SetFlag<HardEvent::MTE2_V>(evP[ldSlot]);
                    ++pChunkCounter;
                }

                const uint32_t curSlot = (pChunkCounter - ((li + 1U < myGrpCnt) ? 2U : 1U)) & 1U;
                WaitFlag<HardEvent::MTE2_V>(evP[curSlot]);
                __ubuf__ T* pSlotPtr = reinterpret_cast<__ubuf__ T*>(ubP[curSlot].GetPhyAddr());
                const uint32_t grp = myGrpStart + li;
                const uint32_t coBase = coGrp0 + (grp << chGrpShift);
                const uint16_t validCh = static_cast<uint16_t>(
                    (coBase + chGrp <= td.C_out) ? chGrp : ((coBase < td.C_out) ? td.C_out - coBase : 0U));

                if (fuseFullRows) {
                    if (validOutRows == 0U || validCh == 0U) {
                        SetFlag<HardEvent::V_MTE2>(evP[curSlot]);
                        continue;
                    }
                    __ubuf__ T* interTarget = (par == 0U) ? (evenCachePtr + li * evenGrpStride) : oddScratchPtr;
                    if (par == 1U && useOddRows == 0U) {
                        SetFlag<HardEvent::V_MTE2>(evP[curSlot]);
                    } else {
                        if constexpr (ELEM_BYTES == 2U) {
                            TransInterleave2Px16To16x2PF16(interTarget, pSlotPtr, pSlotPtr + planeElemsP, bM, chStride);
                        } else if (splitCh) {
                            TransInterleave2Px8To8x2PF32(interTarget, pSlotPtr, pSlotPtr + planeElemsP, bM);
                        } else {
                            TransInterleave2Px16HalfTo8x2PF32(interTarget, pSlotPtr, pSlotPtr + planeElemsP, bM, chStride);
                            if (validCh > 8U) {
                                TransInterleave2Px16HalfTo8x2PF32(
                                    interTarget + 8U * chStride, pSlotPtr + 8U, pSlotPtr + planeElemsP + 8U, bM, chStride);
                            }
                        }
                        PipeBarrier<PIPE_V>();
                        SetFlag<HardEvent::V_MTE2>(evP[curSlot]);
                    }
                    if (par == 0U) {
                        continue;
                    }

                    const uint32_t outSlot = outCounter & 1U;
                    const event_t evO = outSlot ? EVENT_ID3 : EVENT_ID2;
                    if (outCounter >= 2U) {
                        WaitFlag<HardEvent::MTE3_V>(evO);
                    }
                    LocalTensor<T>& dst = outSlot ? ubOutB : ubOutA;
                    __ubuf__ T* dstTPtr = reinterpret_cast<__ubuf__ T*>(dst.GetPhyAddr());
                    __ubuf__ T* myEvenPtr = evenCachePtr + li * evenGrpStride;
                    const uint32_t chOutElems = validOutRows * rowPitch;
                    if ASCEND_IS_AIV {
                        if constexpr (ELEM_BYTES == 4U) {
                            JoinFloatParityRows(
                                reinterpret_cast<__ubuf__ uint32_t*>(dstTPtr),
                                reinterpret_cast<__ubuf__ float*>(myEvenPtr),
                                reinterpret_cast<__ubuf__ float*>(oddScratchPtr),
                                validCh, rowPitch, chStride, 0U, useEvenRows, useOddRows);
                        } else {
                            JoinHalfParityRows(
                                reinterpret_cast<__ubuf__ uint16_t*>(dstTPtr),
                                reinterpret_cast<__ubuf__ half*>(myEvenPtr),
                                reinterpret_cast<__ubuf__ half*>(oddScratchPtr),
                                validCh, rowPitch, chStride, useEvenRows, useOddRows);
                        }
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
                                static_cast<uint16_t>(outElems >> C0_SHIFT),
                                0U,
                                static_cast<uint16_t>((planeElems - outElems) >> C0_SHIFT)});
                    } else {
                        const uint64_t yTileBase =
                            (static_cast<uint64_t>(d.nIdx) * td.C_out + coBase) * planeElems +
                            static_cast<uint64_t>(oy0) * td.W_out + oxBase;
                        const uint32_t occBlks = (validOutCols + C0_MASK) >> C0_SHIFT;
                        const DataCopyExtParams copyRowsFused{
                            static_cast<uint16_t>(validOutRows),
                            validOutCols * ELEM_BYTES,
                            (rowPitch >> C0_SHIFT) - occBlks,
                            (td.W_out - validOutCols) * ELEM_BYTES,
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
                if (rows == 0U || validOutCols == 0U || validCh == 0U) {
                    SetFlag<HardEvent::V_MTE2>(evP[curSlot]);
                    continue;
                }
                const uint32_t outSlot = outCounter & 1U;
                const event_t evO = outSlot ? EVENT_ID3 : EVENT_ID2;
                if (outCounter >= 2U) {
                    WaitFlag<HardEvent::MTE3_V>(evO);
                }
                LocalTensor<T>& dst = outSlot ? ubOutB : ubOutA;
                __ubuf__ T* interleaved = reinterpret_cast<__ubuf__ T*>(dst.GetPhyAddr());
                if constexpr (ELEM_BYTES == 2U) {
                    TransInterleave2Px16To16x2PF16(interleaved, pSlotPtr, pSlotPtr + planeElemsP, bM);
                } else if (splitCh) {
                    TransInterleave2Px8To8x2PF32(interleaved, pSlotPtr, pSlotPtr + planeElemsP, bM);
                } else {
                    TransInterleave2Px16HalfTo8x2PF32(
                        interleaved, pSlotPtr, pSlotPtr + planeElemsP, bM);
                    if (validCh > 8U) {
                        TransInterleave2Px16HalfTo8x2PF32(
                            interleaved + 8U * chStride, pSlotPtr + 8U, pSlotPtr + planeElemsP + 8U, bM);
                    }
                }
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE2>(evP[curSlot]);
                SetFlag<HardEvent::V_MTE3>(evO);
                WaitFlag<HardEvent::V_MTE3>(evO);

                const uint64_t yBase =
                    (static_cast<uint64_t>(d.nIdx) * td.C_out + coBase) * planeElems +
                    static_cast<uint64_t>(oy0 + par) * td.W_out + oxBase;
                const uint32_t occupiedBlocks = (validOutCols + C0_MASK) >> C0_SHIFT;
                const bool alignedY32 =
                    ((validOutCols & C0_MASK) == 0U) && ((td.W_out & C0_MASK) == 0U) &&
                    ((oxBase & C0_MASK) == 0U) && (((yBase * ELEM_BYTES) & 31ULL) == 0ULL);
                if (rows == 1U) {
                    if (alignedY32 && (((planeElems - validOutCols) >> C0_SHIFT) <= 65535U)) {
                        DataCopy(
                            gmY[yBase], dst,
                            DataCopyParams{
                                validCh,
                                static_cast<uint16_t>(occupiedBlocks),
                                static_cast<uint16_t>((chStride >> C0_SHIFT) - occupiedBlocks),
                                static_cast<uint16_t>((planeElems - validOutCols) >> C0_SHIFT)});
                    } else {
                        const DataCopyExtParams copyChannels{
                            validCh, validOutCols * ELEM_BYTES, (chStride >> C0_SHIFT) - occupiedBlocks,
                            (planeElems - validOutCols) * ELEM_BYTES, 0U};
                        DataCopyPad(gmY[yBase], dst, copyChannels);
                    }
                } else {
                    if (alignedY32 && (((2U * td.W_out - validOutCols) >> C0_SHIFT) <= 65535U)) {
                        const DataCopyParams copyRowsAligned{
                            rows,
                            static_cast<uint16_t>(occupiedBlocks),
                            static_cast<uint16_t>((rowPitch >> C0_SHIFT) - occupiedBlocks),
                            static_cast<uint16_t>((2U * td.W_out - validOutCols) >> C0_SHIFT)};
                        for (uint32_t c = 0U; c < validCh; ++c) {
                            DataCopy(gmY[yBase + static_cast<uint64_t>(c) * planeElems],
                                     dst[c * chStride], copyRowsAligned);
                        }
                    } else {
                        const DataCopyExtParams copyRows{
                            rows, validOutCols * ELEM_BYTES, (rowPitch >> C0_SHIFT) - occupiedBlocks,
                            (2U * td.W_out - validOutCols) * ELEM_BYTES, 0U};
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

template <typename T>
__aicore__ inline void RunPolyNd2NzConvTranspose2D(
    GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR workspace,
    const ConvTranspose2DTilingData& td)
{
    if ASCEND_IS_AIC {
        RunPolyNd2NzAic<T>(x, b, workspace, td);
    }
    if ASCEND_IS_AIV {
        RunPolyNd2NzAiv<T>(w, y, workspace, td);
    }
}

}

#endif
