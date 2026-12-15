#ifndef QMSMQ_SMALL_MED_H
#define QMSMQ_SMALL_MED_H

#include "quant_matmul_sigmoid_mul_quant.h"

namespace NsQuantMatmulSigmoidMulQuant {

template <bool TX1, bool TX2>
__aicore__ inline void RunDirectSmallMedAic(
    GM_ADDR x1Use, GM_ADDR x2Use, GM_ADDR x1Scale, GM_ADDR x2Scale, GM_ADDR pAddr,
    const QmsArgs& tdIn)
{
    const uint32_t M = tdIn.m;
    const uint32_t K = tdIn.k;
    const uint32_t N = tdIn.n;
    const uint32_t usePad = tdIn.padCube;
    const uint32_t kCube = (usePad != 0U) ? tdIn.kPad : K;
    const uint32_t mSrcStride = (usePad != 0U) ? tdIn.mPad : M;
    const uint32_t nSrcStride = (usePad != 0U) ? tdIn.nPad : N;
    const uint32_t singleM = static_cast<uint32_t>(tdIn.tileRows);
    const uint32_t singleN = static_cast<uint32_t>(tdIn.tileCols);
    const uint32_t mCnt = tdIn.mTotalCnt;
    const uint32_t nCnt = tdIn.nTotalCnt;
    const uint32_t usedAic = tdIn.usedAic;

    const uint32_t blkIdx = static_cast<uint32_t>(GetBlockIdx());
    if (blkIdx >= usedAic) {
        return;
    }
    if (usePad != 0U) {
        uint32_t s1Bits = 0U, s2Bits = 0U;
        if (ReadScaleBitsCheckZero(x1Scale, x2Scale, s1Bits, s2Bits)) {
            return;
        }
        SyncAllAivToAllAic_Aic();
    }

    GlobalTensor<int8_t> x1Gm, x2Gm;
    GlobalTensor<int32_t> pGm;
    x1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1Use));
    x2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2Use));
    pGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pAddr));

    const uint32_t mIdx = blkIdx % mCnt;
    const uint32_t nIdx = ((blkIdx / mCnt) + mIdx) % nCnt;
    const uint32_t mOff = mIdx * singleM;
    const uint32_t nOff = nIdx * singleN;
    const uint32_t curM = (mOff + singleM <= M) ? singleM : (M - mOff);
    const uint32_t curN = (nOff + singleN <= N) ? singleN : (N - nOff);

    const uint32_t curM16 = (curM + 15U) & ~15U;
    const uint32_t curM32 = (curM + 31U) & ~31U;
    const uint32_t curN16 = (curN + 15U) & ~15U;
    const uint32_t curN32 = (curN + 31U) & ~31U;
    const uint32_t k32 = (kCube + 31U) & ~31U;

    const uint32_t al1Elems = TX1 ? (k32 * curM32) : (curM16 * k32);
    const uint32_t al1Alloc = (al1Elems + 511U) & ~511U;
    const uint32_t mmN = (usePad != 0U) ? singleN : (TX2 ? curN : curN32);
    const uint32_t mmN16 = (mmN + 15U) & ~15U;
    const uint32_t padN32 = (usePad != 0U) ? singleN : curN32;
    const uint32_t bl1Elems = TX2 ? (mmN16 * k32) : (k32 * padN32);

    const uint32_t l0aElems = (TX1 ? curM32 : curM16) * k32;
    const uint32_t l0bElems = k32 * (TX2 ? mmN16 : padN32);
    const uint32_t l0cElems = curM16 * mmN16;

    LocalTensor<int32_t> l0C(TPosition::CO1, 0U, l0cElems);

    if ((usePad == 0U) && (kCube == 512U) && TX1 && (!TX2) &&
        ((curM == 64U && (curN == 128U || curN == 64U)) || (curM == 32U && curN == 64U))) {

        LocalTensor<int8_t> l0A[2] = {
            LocalTensor<int8_t>(TPosition::A2, 0U, 8192U),
            LocalTensor<int8_t>(TPosition::A2, 8192U, 8192U)
        };
        LocalTensor<int8_t> l0B[2] = {
            LocalTensor<int8_t>(TPosition::B2, 0U, 16384U),
            LocalTensor<int8_t>(TPosition::B2, 16384U, 16384U)
        };

        const uint32_t kPhase = (blkIdx + nIdx) & 3U;
        Nd2NzParams pA{1U, 128U, static_cast<uint16_t>(curM), 0U, static_cast<uint16_t>(mSrcStride), 128U, 1U, 0U};
        Nd2NzParams pB{1U, 128U, static_cast<uint16_t>(curN), 0U, static_cast<uint16_t>(nSrcStride), 128U, 1U, 0U};
        {
            const uint64_t kOff0 = static_cast<uint64_t>(kPhase) * 128ULL;
            LocalTensor<int8_t> l1A0(TPosition::A1, 0U, 8192U);
            LocalTensor<int8_t> l1B0(TPosition::B1, 8192U, 16384U);
            DataCopy(l1A0, x1Gm[kOff0 * mSrcStride + mOff], pA);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            DataCopy(l1B0, x2Gm[kOff0 * nSrcStride + nOff], pB);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
            uint32_t s1Bits = 0U, s2Bits = 0U;
            if (ReadScaleBitsCheckZero(x1Scale, x2Scale, s1Bits, s2Bits)) {
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
                return;
            }
        }
        for (uint32_t s = 1U; s < 4U; ++s) {
            const uint64_t kOff = static_cast<uint64_t>((kPhase + s) & 3U) * 128ULL;
            LocalTensor<int8_t> l1As(TPosition::A1, s * 24576U, 8192U);
            LocalTensor<int8_t> l1Bs(TPosition::B1, s * 24576U + 8192U, 16384U);
            DataCopy(l1As, x1Gm[kOff * mSrcStride + mOff], pA);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(s));
            DataCopy(l1Bs, x2Gm[kOff * nSrcStride + nOff], pB);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + s));
        }

        const uint8_t nRepB = static_cast<uint8_t>(curN >> 5U);
        const uint32_t dstStepB = (curN >> 4U) * 512U;
        LoadData2dTransposeParams pLA{0U, 4U, 1U, 0U, 3U, 0U};
        LoadData2dTransposeParams pLB{0U, nRepB, 4U, 1U, 0U, 0U};

        for (uint32_t s = 0U; s < 4U; ++s) {
            const uint32_t l0Slot = s & 1U;
            const event_t evL0 = static_cast<event_t>(l0Slot);
            LocalTensor<int8_t> l1As(TPosition::A1, s * 24576U, 8192U);
            LocalTensor<int8_t> l1Bs(TPosition::B1, s * 24576U + 8192U, 16384U);
            if (s >= 2U) {
                WaitFlag<HardEvent::M_MTE1>(evL0);
            }
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(s));
            LoadDataWithTranspose(l0A[l0Slot][0U], l1As[0U], pLA);
            if (curM == 64U) {
                LoadDataWithTranspose(l0A[l0Slot][4096U], l1As[4096U], pLA);
            }
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + s));
            #pragma unroll
            for (uint32_t kIdx = 0U; kIdx < 4U; ++kIdx) {
                LoadDataWithTranspose(l0B[l0Slot][kIdx * dstStepB], l1Bs[kIdx * 1024U], pLB);
            }
            SetFlag<HardEvent::MTE1_M>(evL0);
            WaitFlag<HardEvent::MTE1_M>(evL0);
            const uint8_t uf = (s == 3U && curM == 64U) ? 3U : 0U;
            Mmad(l0C, l0A[l0Slot], l0B[l0Slot], {static_cast<uint16_t>(curM), static_cast<uint16_t>(curN), 128U, uf, false, (s == 0U)});
            if (curM == 32U) {
                PipeBarrier<PIPE_M>();
            }
            if (s < 2U) {
                SetFlag<HardEvent::M_MTE1>(evL0);
            }
        }
        if (curM == 32U) {
            SetFlag<HardEvent::M_FIX>(EVENT_ID0);
            WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
        }
    } else {
        LocalTensor<int8_t> l1A(TPosition::A1, 0U, al1Elems);
        LocalTensor<int8_t> l1B(TPosition::B1, al1Alloc, bl1Elems);
        LocalTensor<int8_t> l0A(TPosition::A2, 0U, l0aElems);
        LocalTensor<int8_t> l0B(TPosition::B2, 0U, l0bElems);

        if constexpr (!TX1) {
            Nd2NzParams pA{1U, static_cast<uint16_t>(curM), static_cast<uint16_t>(kCube),
                0U, static_cast<uint16_t>(kCube), static_cast<uint16_t>(curM16), 1U, 0U};
            DataCopy(l1A, x1Gm[static_cast<uint64_t>(mOff) * kCube], pA);
        } else {
            const uint32_t dM = (usePad != 0U) ? curM32 : curM;
            Nd2NzParams pA{1U, static_cast<uint16_t>(kCube), static_cast<uint16_t>(dM),
                0U, static_cast<uint16_t>(mSrcStride), static_cast<uint16_t>(k32), 1U, 0U};
            DataCopy(l1A, x1Gm[mOff], pA);
        }
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

        if constexpr (!TX2) {
            const uint32_t dN = (usePad != 0U) ? padN32 : curN;
            Nd2NzParams pB{1U, static_cast<uint16_t>(kCube), static_cast<uint16_t>(dN),
                0U, static_cast<uint16_t>(nSrcStride), static_cast<uint16_t>(k32), 1U, 0U};
            DataCopy(l1B, x2Gm[nOff], pB);
        } else {
            const uint32_t nRowsB = (usePad != 0U) ? mmN16 : curN;
            Nd2NzParams pB{1U, static_cast<uint16_t>(nRowsB), static_cast<uint16_t>(kCube),
                0U, static_cast<uint16_t>(kCube), static_cast<uint16_t>(mmN16), 1U, 0U};
            DataCopy(l1B, x2Gm[static_cast<uint64_t>(nOff) * kCube], pB);
        }
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
        if (usePad == 0U) {
            uint32_t s1Bits = 0U, s2Bits = 0U;
            if (ReadScaleBitsCheckZero(x1Scale, x2Scale, s1Bits, s2Bits)) {
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                return;
            }
        }

        const uint32_t blockUseM = curM16 >> 4U;
        const uint32_t blockUseK = k32 >> 5U;
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        if constexpr (!TX1) {
            LoadData2DParams pLoadA{0U, static_cast<uint8_t>(blockUseK),
                static_cast<uint16_t>(blockUseM), 0U, 0U, false, 0U};
            for (uint32_t mi = 0U; mi < blockUseM; ++mi) {
                LoadData(l0A[mi * blockUseK * 512U], l1A[mi * 512U], pLoadA);
            }
        } else {
            const uint32_t l0aLoop = curM32 >> 5U;
            const uint32_t srcStep = k32 * 32U;
            const uint32_t dstStep = blockUseK * 1024U;
            LoadData2dTransposeParams pLoadA{0U, static_cast<uint8_t>(blockUseK),
                1U, 0U, static_cast<uint16_t>(blockUseK - 1U), 0U};
            for (uint32_t i = 0U; i < l0aLoop; ++i) {
                LoadDataWithTranspose(l0A[i * dstStep], l1A[i * srcStep], pLoadA);
            }
        }

        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
        if constexpr (!TX2) {
            const uint32_t nRepeat = padN32 >> 5U;
            const uint32_t dstKStep = (padN32 >> 4U) * 512U;
            LoadData2dTransposeParams pLoadB{0U, static_cast<uint8_t>(nRepeat),
                static_cast<uint16_t>(blockUseK), 1U, 0U, 0U};
            for (uint32_t kIdx = 0U; kIdx < blockUseK; ++kIdx) {
                LoadDataWithTranspose(l0B[kIdx * dstKStep], l1B[kIdx * 1024U], pLoadB);
            }
        } else {
            const uint32_t nFra = mmN16 >> 4U;
            LoadData2DParams pLoadB{0U, static_cast<uint8_t>(blockUseK * nFra),
                1U, 0U, 0U, false, 0U};
            LoadData(l0B, l1B, pLoadB);
        }

        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);

        const uint16_t mmK = (!TX1 && TX2) ? static_cast<uint16_t>(k32) : static_cast<uint16_t>(kCube);
        MmadParams mm{static_cast<uint16_t>(curM), static_cast<uint16_t>(mmN), mmK, 3U, false, true};
        Mmad(l0C, l0A, l0B, mm);
        if ((blockUseM * (mmN16 >> 4U)) < 10U) {
            PipeBarrier<PIPE_M>();
        }
    }

    const bool useK512Fast = (usePad == 0U) && (kCube == 512U) && TX1 && (!TX2) &&
        ((curM == 64U && (curN == 128U || curN == 64U)) || (curM == 32U && curN == 64U));
    const uint64_t pSlotStride = static_cast<uint64_t>(singleM) * singleN + 128ULL;
    const uint16_t fxN = (usePad != 0U) ? static_cast<uint16_t>(singleN) : static_cast<uint16_t>(mmN16);
    FixpipeParamsV220 fx;
    fx.nSize = fxN;
    fx.mSize = static_cast<uint16_t>(curM);
    fx.srcStride = static_cast<uint16_t>(curM16);
    fx.dstStride = singleN;
    fx.quantPre = QuantMode_t::NoQuant;
    fx.reluEn = false;
    fx.ndNum = 1U;
    fx.unitFlag = (useK512Fast && (curM != 64U)) ? 0U : 3U;
    Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
        pGm[static_cast<uint64_t>(blkIdx) * pSlotStride], l0C, fx);
    CrossCoreSetFlag<0x2, PIPE_FIX>(8);
}

__aicore__ __attribute__((noinline)) static void RunDirectSmallMedZeroAiv(
    GM_ADDR y, GM_ADDR yScale, uint32_t M, uint32_t N, uint32_t aivNum)
{
    const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
    if (aivIdx < aivNum) {
        if (aivIdx == 0U) {
            LocalTensor<float> ubScalar(TPosition::VECCALC, 16384U, 128U);
            WriteYScaleFast(yScale, 1.0f, ubScalar);
        }
        uint64_t myStart = 0ULL, myCount = 0ULL;
        ComputeAligned1DRange(static_cast<uint64_t>(M) * N, aivIdx, aivNum, myStart, myCount);
        if (myCount > 0ULL) {
            GlobalTensor<int8_t> yGm;
            yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y));
            LocalTensor<int32_t> ubZ32(TPosition::VECCALC, 0U, 1024U);
            LocalTensor<int8_t> ubI8(TPosition::VECCALC, 0U, 4096U);
            Duplicate(ubZ32, 0, 1024U);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            for (uint64_t done = 0ULL; done < myCount; done += 4096ULL) {
                const uint32_t cnt = (myCount - done > 4096ULL) ? 4096U : static_cast<uint32_t>(myCount - done);
                if (((myStart & 31ULL) == 0ULL) && ((cnt & 31U) == 0U)) {
                    DataCopy(yGm[myStart + done], ubI8, cnt);
                } else {
                    DataCopyPad(yGm[myStart + done], ubI8, {1U, cnt, 0U, 0U, 0U});
                }
            }
        }
        SetFlag<HardEvent::MTE3_S>(0);
        WaitFlag<HardEvent::MTE3_S>(0);
    }
}

template <bool TX1, bool TX2>
__aicore__ __attribute__((noinline)) static void RunDirectSmallMed(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR x1Scale, GM_ADDR x2Scale,
    GM_ADDR y, GM_ADDR yScale, GM_ADDR workspace,
    const QmsArgs& tdIn)
{
    const uint32_t M = tdIn.m;
    const uint32_t K = tdIn.k;
    const uint32_t N = tdIn.n;
    const uint32_t usePad = tdIn.padCube;
    const uint32_t singleM = static_cast<uint32_t>(tdIn.tileRows);
    const uint32_t singleN = static_cast<uint32_t>(tdIn.tileCols);
    const uint32_t mCnt = tdIn.mTotalCnt;
    const uint32_t nCnt = tdIn.nTotalCnt;
    const uint32_t usedAic = tdIn.usedAic;
    const uint32_t aivNum = usedAic * 2U;

    GM_ADDR baseWs = GetRawWorkspace(workspace);
    GM_ADDR x1Use = (usePad != 0U) ? baseWs : x1;
    GM_ADDR x2Use = (usePad != 0U) ? (baseWs + GetX2PadOffsetBytes(tdIn)) : x2;
    GM_ADDR pAddr = baseWs + GetPOffsetBytes(tdIn);
    GM_ADDR amaxAddr = baseWs + GetAmaxOffsetBytes(tdIn);

    if ASCEND_IS_AIC {
        RunDirectSmallMedAic<TX1, TX2>(x1Use, x2Use, x1Scale, x2Scale, pAddr, tdIn);
        return;
    }

    if ASCEND_IS_AIV {
        uint32_t s1Bits = 0U, s2Bits = 0U;
        if (ReadScaleBitsCheckZero(x1Scale, x2Scale, s1Bits, s2Bits)) {
            RunDirectSmallMedZeroAiv(y, yScale, M, N, aivNum);
            return;
        }
        const float mergedScale = MergedScaleFromBits(s1Bits, s2Bits);
        const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
        if (aivIdx >= aivNum) {
            return;
        }
        if (usePad != 0U) {
            if constexpr (!TX1) {
                PadMatrixToL2Aiv(x1, x1Use, M, K, tdIn.mPad, tdIn.kPad, aivIdx, aivNum);
            } else {
                PadMatrixToL2Aiv(x1, x1Use, K, M, tdIn.kPad, tdIn.mPad, aivIdx, aivNum);
            }
            PipeBarrier<PIPE_ALL>();
            if constexpr (!TX2) {
                PadMatrixToL2Aiv(x2, x2Use, K, N, tdIn.kPad, tdIn.nPad, aivIdx, aivNum);
            } else {
                PadMatrixToL2Aiv(x2, x2Use, N, K, tdIn.nPad, tdIn.kPad, aivIdx, aivNum);
            }
            SyncAllAivToAllAic_Aiv();
        }

        const uint32_t aicIdx = aivIdx >> 1U;
        const uint32_t subIdx = aivIdx & 1U;
        const uint32_t mIdx = aicIdx % mCnt;
        const uint32_t nIdx = ((aicIdx / mCnt) + mIdx) % nCnt;
        const uint32_t mOff = mIdx * singleM;
        const uint32_t nOff = nIdx * singleN;
        const uint32_t curM = (mOff + singleM <= M) ? singleM : (M - mOff);
        const uint32_t curN = (nOff + singleN <= N) ? singleN : (N - nOff);
        const uint32_t halfM = (curM + 1U) >> 1U;
        const uint32_t myRLocal = (subIdx == 0U) ? 0U : halfM;
        const uint32_t myR0 = mOff + myRLocal;
        const uint32_t myRows = (subIdx == 0U) ? halfM : (curM - halfM);
        const uint32_t totalRowElems = myRows * singleN;
        const uint32_t cnt = (totalRowElems + 127U) & ~127U;

        constexpr uint32_t CHUNK = 4096U;
        LocalTensor<int32_t> ubP(TPosition::VECCALC, 0U, CHUNK);
        LocalTensor<float> ubT1(TPosition::VECCALC, 16640U, CHUNK);
        LocalTensor<float> ubT2(TPosition::VECCALC, 33280U, CHUNK);
        LocalTensor<float> ubZ(TPosition::VECCALC, 49920U, CHUNK);
        LocalTensor<float> ubOne(TPosition::VECCALC, 66560U, CHUNK);
        LocalTensor<half> ubH(TPosition::VECCALC, 83200U, CHUNK);
        LocalTensor<half> ubResU(TPosition::VECCALC, 91648U, CHUNK);
        LocalTensor<int8_t> ubI8(TPosition::VECCALC, 100096U, CHUNK);
        LocalTensor<int32_t> ubZeroI32(TPosition::VECCALC, 100096U, 1024U);
        LocalTensor<float> ubScalar(TPosition::VECCALC, 104448U, 128U);
        LocalTensor<float> ubTmp(TPosition::VECCALC, 104960U, 128U);

        GlobalTensor<int32_t> pGm;
        GlobalTensor<float> amaxGm;
        GlobalTensor<int8_t> yGm;
        pGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pAddr));
        amaxGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(amaxAddr));
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y));

        Duplicate(ubOne, 1.0f, 8U);
        if (totalRowElems < cnt) {
            Duplicate(ubP[totalRowElems], 0, cnt - totalRowElems);
        }
        PipeBarrier<PIPE_V>();

        const uint64_t pSlotStride = static_cast<uint64_t>(singleM) * singleN + 128ULL;
        const uint64_t myPBase = static_cast<uint64_t>(aicIdx) * pSlotStride + static_cast<uint64_t>(myRLocal) * singleN;
        CrossCoreWaitFlag(8);
        DataCopy(ubP, pGm[myPBase], totalRowElems);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);

        if ((usePad == 0U) && (curN < singleN)) {
            if (singleN == 32U) {
                const uint64_t inv32 = (~0ULL << curN) & 0xFFFFFFFFULL;
                uint64_t m64[2] = {inv32 | (inv32 << 32U), 0ULL};
                Duplicate<int32_t>(ubP, 0, m64, static_cast<uint8_t>(cnt >> 6U), 1U, 8U);
            } else if (singleN == 64U) {
                uint64_t m64[2] = {(~0ULL << curN), 0ULL};
                Duplicate<int32_t>(ubP, 0, m64, static_cast<uint8_t>(cnt >> 6U), 1U, 8U);
            } else if (singleN == 128U) {
                if (curN < 64U) {
                    uint64_t mLo[2] = {(~0ULL << curN), 0ULL};
                    Duplicate<int32_t>(ubP[0U], 0, mLo, static_cast<uint8_t>(myRows), 1U, 16U);
                    uint64_t mAll[2] = {~0ULL, 0ULL};
                    Duplicate<int32_t>(ubP[64U], 0, mAll, static_cast<uint8_t>(myRows), 1U, 16U);
                } else {
                    uint64_t mHi[2] = {(~0ULL << (curN - 64U)), 0ULL};
                    Duplicate<int32_t>(ubP[64U], 0, mHi, static_cast<uint8_t>(myRows), 1U, 16U);
                }
            }
            PipeBarrier<PIPE_V>();
        }

        SetFullVecMask();
        RawCastI32ToF32NoMask(ubT1, ubP, cnt);
        RawFastBar32(cnt);
        if (cnt == 4096U) {
            ComputeTileSigmoidMulPreRawPP4096(ubT1, ubT2, ubZ, ubH, mergedScale);
            ComputeTileSigmoidMulPostRawPP4096(ubT1, ubT2, ubZ, ubOne, ubH, ubResU);
        } else {
            ComputeTileSigmoidMulPreRawPP(ubT1, ubT2, ubZ, ubH, mergedScale, cnt);
            ComputeTileSigmoidMulPostRawPP(ubT1, ubT2, ubZ, ubOne, ubH, ubResU, cnt);
        }
        RawAbsF16NoMask(ubH, ubResU, cnt);
        PipeBarrier<PIPE_V>();

        LocalTensor<half> ubTmpH = ubTmp.ReinterpretCast<half>();
        ReduceHalfTile(ubTmpH, ubH, cnt);
        const float globalMax = MergeHalfMaxOverlapCast(amaxAddr, ubTmpH, aivIdx, aivNum, ubP, ubT1, ubResU, cnt);
        SetFullVecMask();

        float yScaleVal = 1.0f, invScaleAdj = 1.0f;
        bool useMulQuant = false;
        ComputeFastQuantParams(globalMax, yScaleVal, invScaleAdj, useMulQuant);

        if (aivIdx == 0U) {
            WriteYScaleNoWait(yScale, yScaleVal, ubScalar);
        }

        if (globalMax == 0.0f) {
            Duplicate(ubZeroI32, 0, 1024U);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(0);
        } else {
            if (useMulQuant) {
                QuantizeMulFromF32Raw(ubI8, ubT1, ubZ, ubH, invScaleAdj, cnt);
            } else {
                QuantizeExactFromF32(ubI8, ubT1, ubZ, ubT2, ubH, yScaleVal, cnt);
            }
            SetFlag<HardEvent::V_MTE3>(0);
        }

        WaitFlag<HardEvent::V_MTE3>(0);
        if (((N & 31U) == 0U) && ((curN & 31U) == 0U)) {
            if (N == curN && singleN == curN) {
                DataCopy(yGm[static_cast<uint64_t>(myR0) * N], ubI8, myRows * curN);
            } else {
                DataCopy(yGm[static_cast<uint64_t>(myR0) * N + nOff], ubI8,
                    {static_cast<uint16_t>(myRows),
                     static_cast<uint16_t>(curN >> 5U),
                     static_cast<uint16_t>((singleN - curN) >> 5U),
                     static_cast<uint16_t>((N - curN) >> 5U)});
            }
        } else {
            const uint32_t srcGapBlk = (singleN - ((curN + 31U) & ~31U)) >> 5U;
            DataCopyPad(yGm[static_cast<uint64_t>(myR0) * N + nOff], ubI8,
                {static_cast<uint16_t>(myRows), curN, srcGapBlk, N - curN, 0U});
        }
        if (aivIdx == 0U) {
            FinishYScaleWait();
        }
        SetFlag<HardEvent::MTE3_S>(0);
        WaitFlag<HardEvent::MTE3_S>(0);
    }
}

__aicore__ __attribute__((noinline)) static void RunDeepKSplitNT(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR x1Scale, GM_ADDR x2Scale,
    GM_ADDR y, GM_ADDR yScale, GM_ADDR workspace,
    const QmsArgs& tdIn)
{
    const uint32_t M = tdIn.m;
    const uint32_t K = tdIn.k;
    const uint32_t N = tdIn.n;
    const uint32_t nCnt = tdIn.nTotalCnt;
    const uint32_t spatialCnt = tdIn.totalBlock;
    const uint32_t kParts = tdIn.kParts;
    const uint32_t usedAic = tdIn.usedAic;
    const uint32_t aivNum = usedAic * 2U;
    const uint64_t MN_ELEMS = uint64_t(M) * N;
    const uint64_t MN_STRIDE = MN_ELEMS + 128ULL;

    uint32_t s1Bits = 0U, s2Bits = 0U;
    if (ReadScaleBitsCheckZero(x1Scale, x2Scale, s1Bits, s2Bits)) {
        if ASCEND_IS_AIV {
            const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
            if (aivIdx < aivNum) {
                LocalTensor<float> ubScalar(TPosition::VECCALC, 16384U, 128U);
                if (aivIdx == 0U) {
                    WriteYScaleNoWait(yScale, 1.0f, ubScalar);
                }
                uint64_t myStart = 0ULL, myCount = 0ULL;
                ComputeAligned1DRange(MN_ELEMS, aivIdx, aivNum, myStart, myCount);
                GlobalTensor<int8_t> yGm;
                yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y));
                LocalTensor<int32_t> ubZ(TPosition::VECCALC, 0U, 512U);
                LocalTensor<int8_t> ubI8(TPosition::VECCALC, 0U, 2048U);
                Duplicate(ubZ, 0, 512U);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                DataCopy(yGm[myStart], ubI8, static_cast<uint32_t>(myCount));
                SetFlag<HardEvent::MTE3_S>(0);
                WaitFlag<HardEvent::MTE3_S>(0);
                if (aivIdx == 0U) {
                    FinishYScaleWait();
                }
            }
        }
        return;
    }

    GM_ADDR baseWs = GetRawWorkspace(workspace);
    GM_ADDR pAddr = baseWs;
    GM_ADDR amaxAddr = baseWs + GetAmaxOffsetBytes(tdIn);

    if ASCEND_IS_AIC {
        const uint32_t blkIdx = static_cast<uint32_t>(GetBlockIdx());
        if (blkIdx < usedAic) {
            GlobalTensor<int8_t> x1Gm, x2Gm;
            GlobalTensor<int32_t> pGm;
            x1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1));
            x2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));
            pGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pAddr));

            const QmsCoreTile tile = UnpackCoreTile(tdIn, blkIdx);
            const uint32_t kp = tile.phase;
            const uint32_t tileIdx = blkIdx - kp * spatialCnt;
            const uint32_t mOff = tile.row;
            const uint32_t curM = tile.rows;
            const uint32_t nOff = tile.col;
            constexpr uint32_t curN = 128U;
            uint32_t start128 = 0U, my128 = 0U;
            SplitFast(K >> 7U, kParts, kp, start128, my128);
            const uint32_t kStart = start128 << 7U;
            const uint32_t myK = my128 << 7U;
            const uint32_t mySlabs = myK >> 9U;
            const uint32_t tailK = myK & 511U;
            const uint32_t blockUseM = curM >> 4U;

            if (mySlabs >= 1U && tailK <= 256U) {
                const bool hasOddTail = (tailK > 0U);
                const uint32_t totalMmadSteps = (mySlabs << 1U) + (hasOddTail ? 1U : 0U);
                uint32_t sPhase = tileIdx;
                while (sPhase >= mySlabs) {
                    sPhase -= mySlabs;
                }
                constexpr uint32_t l1ASize5 = 65536U;
                constexpr uint32_t l1BSize5 = 65536U;
                constexpr uint32_t l1Stride5 = 131072U;
                constexpr uint32_t nL1Slots = 4U;

                LocalTensor<int8_t> l0A[2] = {
                    LocalTensor<int8_t>(TPosition::A2, 0U, 128U * 256U),
                    LocalTensor<int8_t>(TPosition::A2, 32768U, 128U * 256U)
                };
                LocalTensor<int8_t> l0B[2] = {
                    LocalTensor<int8_t>(TPosition::B2, 0U, 128U * 256U),
                    LocalTensor<int8_t>(TPosition::B2, 32768U, 128U * 256U)
                };
                LocalTensor<int32_t> l0C(TPosition::CO1, 0U, 128U * 128U);
                Nd2NzParams pA5{1U, static_cast<uint16_t>(curM), 512U, 0U, static_cast<uint16_t>(K), static_cast<uint16_t>(curM), 1U, 0U};
                Nd2NzParams pB5{1U, static_cast<uint16_t>(curN), 512U, 0U, static_cast<uint16_t>(K), static_cast<uint16_t>(curN), 1U, 0U};

                constexpr uint32_t PRE_DEPTH = 3U;
                const uint32_t preN = (mySlabs < PRE_DEPTH) ? mySlabs : PRE_DEPTH;
                for (uint32_t s = 0U; s < preN; ++s) {
                    const uint32_t l1Off = s * l1Stride5;
                    LocalTensor<int8_t> l1A(TPosition::A1, l1Off, l1ASize5);
                    LocalTensor<int8_t> l1B(TPosition::B1, l1Off + l1ASize5, l1BSize5);
                    uint32_t sp = s + sPhase;
                    if (sp >= mySlabs) {
                        sp -= mySlabs;
                    }
                    const uint32_t kOff = kStart + (sp << 9U);
                    DataCopy(l1A, x1Gm[static_cast<uint64_t>(mOff) * K + kOff], pA5);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(s));
                    DataCopy(l1B, x2Gm[static_cast<uint64_t>(nOff) * K + kOff], pB5);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + s));
                }

                LoadData2DParams pLA{0U, 8U, static_cast<uint16_t>(blockUseM), 0U, 0U, false, 0U};
                LoadData2DParams pLB{0U, static_cast<uint8_t>((curN >> 4U) * 8U), 1U, 0U, 0U, false, 0U};
                const uint32_t subAStride = blockUseM * 4096U;
                const uint32_t subBStride = (curN >> 4U) * 4096U;

                uint32_t subStep = 0U;
                for (uint32_t s = 0U; s < mySlabs; ++s) {
                    const uint32_t l1Slot = s % nL1Slots;
                    const uint32_t evSlot = s & 3U;
                    const uint32_t l1Off = l1Slot * l1Stride5;
                    LocalTensor<int8_t> l1A(TPosition::A1, l1Off, l1ASize5);
                    LocalTensor<int8_t> l1B(TPosition::B1, l1Off + l1ASize5, l1BSize5);

                    #pragma unroll
                    for (uint32_t sub = 0U; sub < 2U; ++sub, ++subStep) {
                        const event_t evL0 = static_cast<event_t>(sub);
                        if (subStep >= 2U) {
                            WaitFlag<HardEvent::M_MTE1>(evL0);
                        }
                        if (sub == 0U) {
                            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(evSlot));
                        }
                        for (uint32_t mi = 0U; mi < blockUseM; ++mi) {
                            LoadData(l0A[sub][mi * 4096U], l1A[sub * subAStride + mi * 512U], pLA);
                        }
                        if (sub == 0U) {
                            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + evSlot));
                        }
                        LoadData(l0B[sub], l1B[sub * subBStride], pLB);
                        SetFlag<HardEvent::MTE1_M>(evL0);
                        if (sub == 1U && ((s + nL1Slots < mySlabs) || (hasOddTail && (s + nL1Slots == mySlabs)))) {
                            SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                        }

                        if (sub == 0U) {
                            const uint32_t pf = s + PRE_DEPTH;
                            if (pf < mySlabs) {
                                const uint32_t pfL1 = pf % nL1Slots;
                                const uint32_t pfEv = pf & 3U;
                                const uint32_t pfOff = pfL1 * l1Stride5;
                                LocalTensor<int8_t> pfA(TPosition::A1, pfOff, l1ASize5);
                                LocalTensor<int8_t> pfB(TPosition::B1, pfOff + l1ASize5, l1BSize5);
                                if (pf >= nL1Slots) {
                                    WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(pfL1));
                                }
                                uint32_t spPf = pf + sPhase;
                                if (spPf >= mySlabs) {
                                    spPf -= mySlabs;
                                }
                                const uint32_t kOff = kStart + (spPf << 9U);
                                DataCopy(pfA, x1Gm[static_cast<uint64_t>(mOff) * K + kOff], pA5);
                                SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(pfEv));
                                DataCopy(pfB, x2Gm[static_cast<uint64_t>(nOff) * K + kOff], pB5);
                                SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + pfEv));
                            } else if (hasOddTail && (pf == mySlabs)) {
                                const uint32_t pfL1 = pf % nL1Slots;
                                const uint32_t pfEv = pf & 3U;
                                const uint32_t pfOff = pfL1 * l1Stride5;
                                LocalTensor<int8_t> pfA(TPosition::A1, pfOff, 32768U);
                                LocalTensor<int8_t> pfB(TPosition::B1, pfOff + 32768U, 32768U);
                                if (pf >= nL1Slots) {
                                    WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(pfL1));
                                }
                                const uint32_t kOff = kStart + (mySlabs << 9U);
                                Nd2NzParams pAT{1U, static_cast<uint16_t>(curM), static_cast<uint16_t>(tailK), 0U, static_cast<uint16_t>(K), static_cast<uint16_t>(curM), 1U, 0U};
                                Nd2NzParams pBT{1U, static_cast<uint16_t>(curN), static_cast<uint16_t>(tailK), 0U, static_cast<uint16_t>(K), static_cast<uint16_t>(curN), 1U, 0U};
                                DataCopy(pfA, x1Gm[static_cast<uint64_t>(mOff) * K + kOff], pAT);
                                SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(pfEv));
                                DataCopy(pfB, x2Gm[static_cast<uint64_t>(nOff) * K + kOff], pBT);
                                SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + pfEv));
                            }
                        }

                        WaitFlag<HardEvent::MTE1_M>(evL0);
                        const uint8_t uf = (!hasOddTail && (subStep + 1U == totalMmadSteps)) ? 3U : 0U;
                        MmadParams mm{static_cast<uint16_t>(curM), static_cast<uint16_t>(curN), 256U, uf, false, (subStep == 0U)};
                        Mmad(l0C, l0A[sub], l0B[sub], mm);
                        if (subStep + 2U < totalMmadSteps) {
                            SetFlag<HardEvent::M_MTE1>(evL0);
                        }
                    }
                }
                if (hasOddTail) {
                    const uint32_t tailC0 = tailK >> 5U;
                    const uint32_t tailL1 = mySlabs % nL1Slots;
                    const uint32_t tailEv = mySlabs & 3U;
                    const uint32_t tailOff = tailL1 * l1Stride5;
                    LocalTensor<int8_t> l1AT(TPosition::A1, tailOff, 32768U);
                    LocalTensor<int8_t> l1BT(TPosition::B1, tailOff + 32768U, 32768U);
                    if (mySlabs < PRE_DEPTH) {
                        const uint32_t kOff = kStart + (mySlabs << 9U);
                        Nd2NzParams pAT{1U, static_cast<uint16_t>(curM), static_cast<uint16_t>(tailK), 0U, static_cast<uint16_t>(K), static_cast<uint16_t>(curM), 1U, 0U};
                        Nd2NzParams pBT{1U, static_cast<uint16_t>(curN), static_cast<uint16_t>(tailK), 0U, static_cast<uint16_t>(K), static_cast<uint16_t>(curN), 1U, 0U};
                        DataCopy(l1AT, x1Gm[static_cast<uint64_t>(mOff) * K + kOff], pAT);
                        SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(tailEv));
                        DataCopy(l1BT, x2Gm[static_cast<uint64_t>(nOff) * K + kOff], pBT);
                        SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + tailEv));
                    }
                    LoadData2DParams pLAT{0U, static_cast<uint8_t>(tailC0), static_cast<uint16_t>(blockUseM), 0U, 0U, false, 0U};
                    LoadData2DParams pLBT{0U, static_cast<uint8_t>((curN >> 4U) * tailC0), 1U, 0U, 0U, false, 0U};
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(tailEv));
                    for (uint32_t mi = 0U; mi < blockUseM; ++mi) {
                        LoadData(l0A[0][mi * tailC0 * 512U], l1AT[mi * 512U], pLAT);
                    }
                    WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + tailEv));
                    LoadData(l0B[0], l1BT, pLBT);
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    MmadParams mmT{static_cast<uint16_t>(curM), static_cast<uint16_t>(curN), static_cast<uint16_t>(tailK), 3U, false, false};
                    Mmad(l0C, l0A[0], l0B[0], mmT);
                }

                FixpipeParamsV220 fx;
                fx.nSize = static_cast<uint16_t>(curN);
                fx.mSize = static_cast<uint16_t>(curM);
                fx.srcStride = static_cast<uint16_t>(curM);
                fx.dstStride = N;
                fx.quantPre = QuantMode_t::NoQuant;
                fx.reluEn = false;
                fx.ndNum = 1U;
                fx.unitFlag = 3U;
                Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                    pGm[static_cast<uint64_t>(kp) * MN_STRIDE + static_cast<uint64_t>(mOff) * N + nOff], l0C, fx);

                SyncAllAicToAllAiv_Aic();
                return;
            }

            const uint32_t mySteps = (my128 + 1U) >> 1U;
            const bool hasTail128 = (my128 & 1U) != 0U;
            uint32_t phase = tileIdx;
            while (phase >= mySteps) {
                phase -= mySteps;
            }
            const uint32_t l1ASize = (curM <= 112U) ? 28672U : 32768U;
            const uint32_t l1Stride = l1ASize + 32768U;

            LocalTensor<int8_t> l0A[2] = {
                LocalTensor<int8_t>(TPosition::A2, 0U, 128U * 256U),
                LocalTensor<int8_t>(TPosition::A2, 32768U, 128U * 256U)
            };
            LocalTensor<int8_t> l0B[2] = {
                LocalTensor<int8_t>(TPosition::B2, 0U, 128U * 256U),
                LocalTensor<int8_t>(TPosition::B2, 32768U, 128U * 256U)
            };
            LocalTensor<int32_t> l0C(TPosition::CO1, 0U, 128U * 128U);

            const uint32_t preN = (mySteps < 3U) ? mySteps : 3U;
            for (uint32_t s = 0U; s < preN; ++s) {
                const uint32_t l1Off = s * l1Stride;
                LocalTensor<int8_t> l1A(TPosition::A1, l1Off, l1ASize);
                LocalTensor<int8_t> l1B(TPosition::B1, l1Off + l1ASize, 32768U);
                uint32_t sp = s + phase;
                if (sp >= mySteps) {
                    sp -= mySteps;
                }
                const uint32_t stepK = (hasTail128 && (sp + 1U == mySteps)) ? 128U : 256U;
                const uint32_t kOff = kStart + (sp << 8U);
                Nd2NzParams pA{1U, static_cast<uint16_t>(curM), static_cast<uint16_t>(stepK), 0U, static_cast<uint16_t>(K), static_cast<uint16_t>(curM), 1U, 0U};
                Nd2NzParams pB{1U, static_cast<uint16_t>(curN), static_cast<uint16_t>(stepK), 0U, static_cast<uint16_t>(K), static_cast<uint16_t>(curN), 1U, 0U};
                DataCopy(l1A, x1Gm[static_cast<uint64_t>(mOff) * K + kOff], pA);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(s));
                DataCopy(l1B, x2Gm[static_cast<uint64_t>(nOff) * K + kOff], pB);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + s));
            }

            for (uint32_t s = 0U; s < mySteps; ++s) {
                const uint32_t l1Slot = s & 7U;
                const uint32_t evSlot = s & 3U;
                const uint32_t l0Slot = s & 1U;
                const event_t evL0 = static_cast<event_t>(l0Slot);
                const uint32_t l1Off = l1Slot * l1Stride;
                LocalTensor<int8_t> l1A(TPosition::A1, l1Off, l1ASize);
                LocalTensor<int8_t> l1B(TPosition::B1, l1Off + l1ASize, 32768U);
                uint32_t spCur = s + phase;
                if (spCur >= mySteps) {
                    spCur -= mySteps;
                }
                const uint32_t curStepK = (hasTail128 && (spCur + 1U == mySteps)) ? 128U : 256U;
                const uint32_t curC0 = curStepK >> 5U;

                if (s >= 2U) {
                    WaitFlag<HardEvent::M_MTE1>(evL0);
                }
                WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(evSlot));
                LoadData2DParams pLA{0U, static_cast<uint8_t>(curC0), static_cast<uint16_t>(blockUseM), 0U, 0U, false, 0U};
                for (uint32_t mi = 0U; mi < blockUseM; ++mi) {
                    LoadData(l0A[l0Slot][mi * curC0 * 512U], l1A[mi * 512U], pLA);
                }
                WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + evSlot));
                LoadData2DParams pLB{0U, static_cast<uint8_t>((curN >> 4U) * curC0), 1U, 0U, 0U, false, 0U};
                LoadData(l0B[l0Slot], l1B, pLB);

                SetFlag<HardEvent::MTE1_M>(evL0);
                if (s + 8U < mySteps) {
                    SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                }

                const uint32_t pf = s + 3U;
                if (pf < mySteps) {
                    const uint32_t pfL1 = pf & 7U;
                    const uint32_t pfEv = pf & 3U;
                    const uint32_t pfOff = pfL1 * l1Stride;
                    LocalTensor<int8_t> pfA(TPosition::A1, pfOff, l1ASize);
                    LocalTensor<int8_t> pfB(TPosition::B1, pfOff + l1ASize, 32768U);
                    if (pf >= 8U) {
                        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(pfL1));
                    }
                    uint32_t spPf = pf + phase;
                    if (spPf >= mySteps) {
                        spPf -= mySteps;
                    }
                    const uint32_t pfStepK = (hasTail128 && (spPf + 1U == mySteps)) ? 128U : 256U;
                    const uint32_t kOff = kStart + (spPf << 8U);
                    Nd2NzParams pA{1U, static_cast<uint16_t>(curM), static_cast<uint16_t>(pfStepK), 0U, static_cast<uint16_t>(K), static_cast<uint16_t>(curM), 1U, 0U};
                    Nd2NzParams pB{1U, static_cast<uint16_t>(curN), static_cast<uint16_t>(pfStepK), 0U, static_cast<uint16_t>(K), static_cast<uint16_t>(curN), 1U, 0U};
                    DataCopy(pfA, x1Gm[static_cast<uint64_t>(mOff) * K + kOff], pA);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(pfEv));
                    DataCopy(pfB, x2Gm[static_cast<uint64_t>(nOff) * K + kOff], pB);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + pfEv));
                }

                WaitFlag<HardEvent::MTE1_M>(evL0);
                const uint8_t uf = (s + 1U == mySteps) ? 3U : 0U;
                MmadParams mm{static_cast<uint16_t>(curM), static_cast<uint16_t>(curN), static_cast<uint16_t>(curStepK), uf, false, (s == 0U)};
                Mmad(l0C, l0A[l0Slot], l0B[l0Slot], mm);
                if (s + 2U < mySteps) {
                    SetFlag<HardEvent::M_MTE1>(evL0);
                }
            }

            FixpipeParamsV220 fx;
            fx.nSize = static_cast<uint16_t>(curN);
            fx.mSize = static_cast<uint16_t>(curM);
            fx.srcStride = static_cast<uint16_t>(curM);
            fx.dstStride = N;
            fx.quantPre = QuantMode_t::NoQuant;
            fx.reluEn = false;
            fx.ndNum = 1U;
            fx.unitFlag = 3U;
            Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                pGm[static_cast<uint64_t>(kp) * MN_STRIDE + static_cast<uint64_t>(mOff) * N + nOff], l0C, fx);

            SyncAllAicToAllAiv_Aic();
        }
        return;
    }

    if ASCEND_IS_AIV {
        const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
        if (aivIdx < aivNum) {
            const float mergedScale = MergedScaleFromBits(s1Bits, s2Bits);
            uint32_t firstUnit, units;
            SplitUnits(aivIdx, aivNum, static_cast<uint32_t>(MN_ELEMS / 128U), firstUnit, units);
            const uint32_t myStart = firstUnit * 128U, myCount = units * 128U;

            constexpr uint32_t BUF_ELEMS = 2048U;
            constexpr uint32_t STRIDE_B = 8448U;
            LocalTensor<int32_t> ubP0(TPosition::VECCALC, 0U * STRIDE_B, BUF_ELEMS);
            LocalTensor<int32_t> ubP1(TPosition::VECCALC, 1U * STRIDE_B, BUF_ELEMS);
            LocalTensor<int32_t> ubP2(TPosition::VECCALC, 2U * STRIDE_B, BUF_ELEMS);
            LocalTensor<int32_t> ubP3(TPosition::VECCALC, 3U * STRIDE_B, BUF_ELEMS);
            LocalTensor<int32_t> ubP4(TPosition::VECCALC, 9U * STRIDE_B + 12288U, BUF_ELEMS);
            LocalTensor<float> ubZ(TPosition::VECCALC, 4U * STRIDE_B, BUF_ELEMS);
            LocalTensor<float> ubT1(TPosition::VECCALC, 5U * STRIDE_B, BUF_ELEMS);
            LocalTensor<float> ubT2(TPosition::VECCALC, 6U * STRIDE_B, BUF_ELEMS);
            LocalTensor<float> ubOne(TPosition::VECCALC, 7U * STRIDE_B, 64U);
            LocalTensor<half> ubH(TPosition::VECCALC, 8U * STRIDE_B, BUF_ELEMS);
            LocalTensor<half> ubResU(TPosition::VECCALC, 8U * STRIDE_B + 4352U, BUF_ELEMS);
            LocalTensor<int8_t> ubI8(TPosition::VECCALC, 8U * STRIDE_B + 8704U, BUF_ELEMS);
            LocalTensor<int32_t> ubZ32(TPosition::VECCALC, 8U * STRIDE_B + 8704U, 512U);
            LocalTensor<float> ubScalar(TPosition::VECCALC, 8U * STRIDE_B + 11008U, 128U);
            LocalTensor<float> ubTmp(TPosition::VECCALC, 8U * STRIDE_B + 11520U, 128U);

            GlobalTensor<int32_t> pGm;
            GlobalTensor<int8_t> yGm;
            pGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pAddr));
            yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y));

            Duplicate(ubOne, 1.0f, 8U);

            SyncAllAicToAllAiv_Aiv();

            uint32_t qTmp = 0U, r0 = 0U;
            DivModSmall(aivIdx, kParts, qTmp, r0);
            const uint32_t r1 = (r0 + 1U >= kParts) ? (r0 + 1U - kParts) : (r0 + 1U);
            DataCopy(ubP0, pGm[static_cast<uint64_t>(r0) * MN_STRIDE + myStart], myCount);
            DataCopy(ubP1, pGm[static_cast<uint64_t>(r1) * MN_STRIDE + myStart], myCount);
            SetFlag<HardEvent::MTE2_V>(0);
            if (kParts >= 4U) {
                const uint32_t r2 = (r0 + 2U >= kParts) ? (r0 + 2U - kParts) : (r0 + 2U);
                const uint32_t r3 = (r0 + 3U >= kParts) ? (r0 + 3U - kParts) : (r0 + 3U);
                DataCopy(ubP2, pGm[static_cast<uint64_t>(r2) * MN_STRIDE + myStart], myCount);
                DataCopy(ubP3, pGm[static_cast<uint64_t>(r3) * MN_STRIDE + myStart], myCount);
                SetFlag<HardEvent::MTE2_V>(1);
                if (kParts == 5U) {
                    const uint32_t r4 = (r0 + 4U >= kParts) ? (r0 + 4U - kParts) : (r0 + 4U);
                    DataCopy(ubP4, pGm[static_cast<uint64_t>(r4) * MN_STRIDE + myStart], myCount);
                    SetFlag<HardEvent::MTE2_V>(2);
                }
            }

            WaitFlag<HardEvent::MTE2_V>(0);
            Add(ubP0, ubP0, ubP1, myCount);
            if (kParts >= 4U) {
                WaitFlag<HardEvent::MTE2_V>(1);
                Add(ubP2, ubP2, ubP3, myCount);
                PipeBarrier<PIPE_V>();
                Add(ubP0, ubP0, ubP2, myCount);
            }
            if (kParts == 5U) {
                WaitFlag<HardEvent::MTE2_V>(2);
                PipeBarrier<PIPE_V>();
                Add(ubP0, ubP0, ubP4, myCount);
            }
            PipeBarrier<PIPE_V>();
            SetFullVecMask();

            RawCastI32ToF32NoMask(ubT1, ubP0, myCount);
            RawFastBar32(myCount);
            ComputeTileSigmoidMulPreRaw(ubT1, ubZ, ubH, mergedScale, myCount);
            ComputeTileSigmoidMulPostRaw(ubT1, ubT2, ubZ, ubOne, ubH, ubResU, myCount);
            RawAbsF16NoMask(ubH, ubResU, myCount);
            LocalTensor<half> ubTmpH = ubTmp.ReinterpretCast<half>();
            Duplicate(ubTmpH, static_cast<half>(0.0f), 32U);
            PipeBarrier<PIPE_V>();

            const uint32_t hReps = myCount >> 7U;
            WholeReduceMax<half>(ubTmpH, ubH, 128, static_cast<int32_t>(hReps), 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            if (hReps > 1U) {
                PipeBarrier<PIPE_V>();
                uint64_t hm[2] = {(hReps >= 64U) ? ~0ULL : ((1ULL << hReps) - 1ULL), 0ULL};
                WholeReduceMax<half>(ubTmpH, ubTmpH, hm, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            }
            const float globalMax = MergeHalfMax64BOverlapCast(amaxAddr, ubTmpH, aivIdx, aivNum, ubP0, ubT1, ubResU, myCount);
            SetFullVecMask();

            float yScaleVal = 1.0f, invScaleAdj = 1.0f;
            bool useMulQuant = false;
            ComputeFastQuantParams(globalMax, yScaleVal, invScaleAdj, useMulQuant);
            if (aivIdx == 0U) {
                WriteYScaleNoWait(yScale, yScaleVal, ubScalar);
            }

            if (globalMax == 0.0f) {
                Duplicate(ubZ32, 0, 512U);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(0);
            } else {
                if (useMulQuant) {
                    QuantizeMulFromF32Raw(ubI8, ubT1, ubZ, ubH, invScaleAdj, myCount);
                } else {
                    QuantizeExactFromF32(ubI8, ubT1, ubZ, ubT2, ubH, yScaleVal, myCount);
                }
                SetFlag<HardEvent::V_MTE3>(0);
            }

            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopy(yGm[myStart], ubI8, myCount);
            if (aivIdx == 0U) {
                FinishYScaleWait();
            }
            SetFlag<HardEvent::MTE3_S>(0);
            WaitFlag<HardEvent::MTE3_S>(0);
        }
    }
}

}

#endif
