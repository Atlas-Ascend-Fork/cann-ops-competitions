#ifndef QMSMQ_RES2M_H
#define QMSMQ_RES2M_H

#include "quant_matmul_sigmoid_mul_quant.h"

namespace NsQuantMatmulSigmoidMulQuant {

namespace DetailRes2MV2 {

using namespace AscendC;

constexpr uint64_t P_SLOT_4X5 = 8320ULL;
constexpr uint64_t P_SLOT_TN  = 28800ULL;
constexpr uint64_t P_AIC_TN   = 115328ULL;
constexpr uint64_t P_SLOT_256 = 16512ULL;
constexpr uint64_t P_AIC_256  = 115712ULL;

__aicore__ inline void RunWideTtCube(
    uint32_t blkIdx, const QmsArgs& tdIn,
    const GlobalTensor<int8_t>& x1Gm, const GlobalTensor<int8_t>& x2Gm,
    const GlobalTensor<int32_t>& pRingGm)
{
    const uint32_t M = tdIn.m;
    const uint32_t K = tdIn.k;
    const uint32_t N = tdIn.n;
    const uint32_t kC0 = K >> 5U;
    const uint32_t srcStepA = K * 32U;
    const uint32_t dstStepA = kC0 * 1024U;
    const QmsCoreTile tile = UnpackCoreTile(tdIn, blkIdx);
    const uint32_t mOff = tile.row, grpNOff = tile.col;
    const uint32_t gWaves = tile.cols / 128U, wPhase = tile.phase;

    LocalTensor<int8_t> l1A(TPosition::A1, 0U, 8192U);
    LocalTensor<int8_t> l0A(TPosition::A2, 0U, 8192U);
    LocalTensor<int8_t> l0B[2] = {
        LocalTensor<int8_t>(TPosition::B2, 0U, 16384U),
        LocalTensor<int8_t>(TPosition::B2, 16384U, 16384U)
    };
    LocalTensor<int32_t> l0C[2] = {
        LocalTensor<int32_t>(TPosition::CO1, 0U, 8192U),
        LocalTensor<int32_t>(TPosition::CO1, 32768U, 8192U)
    };

    Nd2NzParams pA{1U, static_cast<uint16_t>(K), 64U, 0U,
                   static_cast<uint16_t>(M), static_cast<uint16_t>(K), 1U, 0U};
    DataCopy(l1A, x1Gm[mOff], pA);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);

    Nd2NzParams pB{1U, 128U, static_cast<uint16_t>(K), 0U,
                   static_cast<uint16_t>(K), 128U, 1U, 0U};
    for (uint32_t pf = 0U; pf < 2U; ++pf) {
        uint32_t wCol = pf + wPhase;
        if (wCol >= gWaves) {
            wCol -= gWaves;
        }
        LocalTensor<int8_t> l1B(TPosition::B1, 8192U + pf * 16384U, 16384U);
        DataCopy(l1B, x2Gm[static_cast<uint64_t>(grpNOff + wCol * 128U) * K], pB);
        SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(pf));
    }

    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
    {
        LoadData2dTransposeParams pLA{0U, static_cast<uint8_t>(kC0), 1U, 0U, static_cast<uint16_t>(kC0 - 1U), 0U};
        LoadDataWithTranspose(l0A[0U], l1A[0U], pLA);
        LoadDataWithTranspose(l0A[dstStepA], l1A[srcStepA], pLA);
    }

    LoadData2DParams pLB{0U, static_cast<uint8_t>(kC0 * 8U), 1U, 0U, 0U, false, 0U};

    for (uint32_t w = 0U; w < gWaves; ++w) {
        const uint32_t l1Slot = w & 3U;
        const uint32_t slot = w & 1U;
        const event_t evL1 = static_cast<event_t>(l1Slot);
        const event_t evS = static_cast<event_t>(slot);
        LocalTensor<int8_t> l1B(TPosition::B1, 8192U + l1Slot * 16384U, 16384U);

        WaitFlag<HardEvent::MTE2_MTE1>(evL1);
        if (w >= 2U) {
            WaitFlag<HardEvent::M_MTE1>(evS);
        }
        LoadData(l0B[slot], l1B, pLB);
        SetFlag<HardEvent::MTE1_M>(evS);
        if (w + 4U < gWaves) {
            SetFlag<HardEvent::MTE1_MTE2>(evL1);
        }

        const uint32_t pf = w + 2U;
        if (pf < gWaves) {
            const uint32_t pfSlot = pf & 3U;
            const event_t evPf = static_cast<event_t>(pfSlot);
            if (pf >= 4U) {
                WaitFlag<HardEvent::MTE1_MTE2>(evPf);
            }
            uint32_t wCol = pf + wPhase;
            if (wCol >= gWaves) {
                wCol -= gWaves;
            }
            LocalTensor<int8_t> l1BPf(TPosition::B1, 8192U + pfSlot * 16384U, 16384U);
            DataCopy(l1BPf, x2Gm[static_cast<uint64_t>(grpNOff + wCol * 128U) * K], pB);
            SetFlag<HardEvent::MTE2_MTE1>(evPf);
        }

        WaitFlag<HardEvent::MTE1_M>(evS);
        if (w >= 2U) {
            WaitFlag<HardEvent::FIX_M>(evS);
        }
        MmadParams mm{64U, 128U, static_cast<uint16_t>(K), 3U, false, true};
        Mmad(l0C[slot], l0A, l0B[slot], mm);
        if (w + 2U < gWaves) {
            SetFlag<HardEvent::M_MTE1>(evS);
        }

        FixpipeParamsV220 fx;
        fx.nSize = 128U;
        fx.mSize = 64U;
        fx.srcStride = 64U;
        fx.dstStride = 128U;
        fx.quantPre = QuantMode_t::NoQuant;
        fx.reluEn = false;
        fx.ndNum = 1U;
        fx.unitFlag = 3U;
        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
            pRingGm[(static_cast<uint64_t>(blkIdx) * 13ULL + w) * P_SLOT_4X5], l0C[slot], fx);
        if (w + 2U < gWaves) {
            SetFlag<HardEvent::FIX_M>(evS);
        }
        CrossCoreSetFlag<0x2, PIPE_FIX>(8);
    }
}

__aicore__ inline void RunWideTtVector(
    const QmsArgs& tdIn, uint32_t aivIdx, float mergedScale,
    GM_ADDR pAddr, GM_ADDR amaxAddr, GM_ADDR y, GM_ADDR yScale)
{
    const uint32_t aicIdx = aivIdx >> 1U;
    const uint32_t subIdx = aivIdx & 1U;
    const uint32_t nTotal = tdIn.n;
    const QmsCoreTile tile = UnpackCoreTile(tdIn, aicIdx);
    const uint32_t myR0 = tile.row + subIdx * 32U;
    const uint32_t grpNOff = tile.col, grpN = tile.cols;
    const uint32_t gWaves = grpN / 128U, wPhase = tile.phase;

    GlobalTensor<int32_t> pRingGm;
    GlobalTensor<int8_t> yGm;
    pRingGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pAddr));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y));

    constexpr uint32_t CHUNK = 4096U;
    constexpr uint32_t UB_RESU = 88576U;
    LocalTensor<int32_t> ubP[2] = {
        LocalTensor<int32_t>(TPosition::VECCALC, 256U, CHUNK),
        LocalTensor<int32_t>(TPosition::VECCALC, 16640U, CHUNK)
    };
    LocalTensor<float> ubT1(TPosition::VECCALC, 33280U, CHUNK);
    LocalTensor<float> ubT2(TPosition::VECCALC, 49920U, CHUNK);
    LocalTensor<float> ubZ(TPosition::VECCALC, 66304U, CHUNK >> 1U);
    LocalTensor<half> ubH(TPosition::VECCALC, 75264U, CHUNK);
    LocalTensor<half> ubAccMaxH(TPosition::VECCALC, 83712U, 2048U);
    LocalTensor<float> ubOne(TPosition::VECCALC, 87808U, 64U);
    LocalTensor<float> ubScalar(TPosition::VECCALC, 88064U, 64U);
    LocalTensor<float> ubTmp(TPosition::VECCALC, 88320U, 64U);
    LocalTensor<half> ubResU(TPosition::VECCALC, UB_RESU, 53248U);

    Duplicate(ubOne, 1.0f, 8U);
    Duplicate(ubAccMaxH, static_cast<half>(0.0f), 2048U);
    PipeBarrier<PIPE_V>();
    SetFullVecMask();

    const uint64_t subOff = (subIdx == 0U) ? 0ULL : 4096ULL;
    const uint64_t baseSlot = static_cast<uint64_t>(aicIdx) * 13ULL;

    SetFlag<HardEvent::V_MTE2>(0);
    SetFlag<HardEvent::V_MTE2>(1);

    CrossCoreWaitFlag(8);
    WaitFlag<HardEvent::V_MTE2>(0);
    DataCopy(ubP[0], pRingGm[baseSlot * P_SLOT_4X5 + subOff], CHUNK);
    SetFlag<HardEvent::MTE2_V>(0);

    for (uint32_t w = 0U; w < gWaves; ++w) {
        const uint32_t slot = w & 1U;
        const uint32_t nSlot = slot ^ 1U;

        WaitFlag<HardEvent::MTE2_V>(slot);
        RawCastI32ToF32NoMask(ubT1, ubP[slot], CHUNK);
        SetFlag<HardEvent::V_MTE2>(slot);
        RawFastBar32(CHUNK);

        ComputeTileSigmoidMulPreRawPP4096(ubT1, ubT2, ubZ, ubH, mergedScale);
        if (w + 1U < gWaves) {
            CrossCoreWaitFlag(8);
            WaitFlag<HardEvent::V_MTE2>(nSlot);
            DataCopy(ubP[nSlot], pRingGm[(baseSlot + w + 1U) * P_SLOT_4X5 + subOff], CHUNK);
            SetFlag<HardEvent::MTE2_V>(nSlot);
        }

        LocalTensor<half> dstU = ubResU[w * 4096U];
        ComputeTileSigmoidMulPostRawPP4096(ubT1, ubT2, ubZ, ubOne, ubH, dstU);
        RawAbsMaxF16Fold2048(ubAccMaxH, ubH, dstU);
    }
    PipeBarrier<PIPE_V>();

    WaitFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(1);

    LocalTensor<float> ubP2T1(TPosition::VECCALC, 53760U, 2048U);
    LocalTensor<float> ubP2Z(TPosition::VECCALC, 62208U, 2048U);
    LocalTensor<float> ubP2YS(TPosition::VECCALC, 70656U, 2048U);
    LocalTensor<half> ubP2H(TPosition::VECCALC, 79104U, 2048U);

    LocalTensor<half> ubTmpH = ubTmp.ReinterpretCast<half>();
    ReduceHalfTile(ubTmpH, ubAccMaxH, 2048U);
    const float globalMax = MergeHalfMaxOverlapCast(amaxAddr, ubTmpH, aivIdx, tdIn.usedAic * 2U, ubP[0], ubP2T1, ubResU[0U], 2048U);

    float yScaleVal = 1.0f, invScaleAdj = 1.0f;
    bool useMulQuant = false;
    ComputeFastQuantParams(globalMax, yScaleVal, invScaleAdj, useMulQuant);
    if (aivIdx == 0U) {
        WriteYScaleNoWait(yScale, yScaleVal, ubScalar);
    }

    const float effInv = -invScaleAdj;
    const float effScale = -yScaleVal;
    const uint8_t dstRep = static_cast<uint8_t>(grpN >> 5U);
    const uint16_t dstGapBlk = static_cast<uint16_t>((nTotal - grpN) >> 5U);

    LocalTensor<int8_t> ubRowI8[2] = {
        LocalTensor<int8_t>(TPosition::VECCALC, 0U, 26624U),
        LocalTensor<int8_t>(TPosition::VECCALC, 26880U, 26624U)
    };

    if (globalMax == 0.0f) {
        LocalTensor<int32_t> ubZeroI32(TPosition::VECCALC, 0U, 6656U);
        Duplicate(ubZeroI32, 0, 6656U);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        for (uint32_t rb = 0U; rb < 2U; ++rb) {
            DataCopy(yGm[static_cast<uint64_t>(myR0 + rb * 16U) * nTotal + grpNOff], ubRowI8[0],
                {16U, static_cast<uint16_t>(dstRep), 0U, dstGapBlk});
        }
        SetFlag<HardEvent::MTE3_S>(0);
        WaitFlag<HardEvent::MTE3_S>(0);
        if (aivIdx == 0U) {
            FinishYScaleWait();
        }
        return;
    }

    SetFullVecMask();
    SetFlag<HardEvent::MTE3_V>(0);
    SetFlag<HardEvent::MTE3_V>(1);
    for (uint32_t rb = 0U; rb < 2U; ++rb) {
        const uint32_t yb = rb & 1U;
        const uint32_t r0 = rb * 16U;
        WaitFlag<HardEvent::MTE3_V>(yb);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
        if (useMulQuant) {
            __ubuf__ float* t1Ptr = reinterpret_cast<__ubuf__ float*>(ubP2T1.GetPhyAddr());
            __ubuf__ float* zPtr = reinterpret_cast<__ubuf__ float*>(ubP2Z.GetPhyAddr());
            __ubuf__ half* hPtr[2] = {
                reinterpret_cast<__ubuf__ half*>(ubP2H.GetPhyAddr()),
                reinterpret_cast<__ubuf__ half*>(ubP2YS.GetPhyAddr())
            };
            uint32_t prevCol = 0U;
            for (uint32_t w = 0U; w < gWaves; ++w) {
                uint32_t wCol = w + wPhase;
                if (wCol >= gWaves) {
                    wCol -= gWaves;
                }
                if (rb > 0U || w > 0U) {
                    __ubuf__ half* uPtr = reinterpret_cast<__ubuf__ half*>(ubResU[w * 4096U + r0 * 128U].GetPhyAddr());
                    vconv_f162f32(t1Ptr, uPtr, 32U, 1U, 1U, 8U, 4U);
                }
                if (w > 0U) {
                    vconv_f162s8r(reinterpret_cast<__ubuf__ int8_t*>(ubRowI8[yb][prevCol * 128U].GetPhyAddr()),
                                  hPtr[(w - 1U) & 1U], 16U, 1U, 1U, dstRep, 8U);
                }
                vmuls(zPtr, t1Ptr, static_cast<float>(effInv), 32U, 1U, 1U, 8U, 8U);
                vconv_f322f16o(hPtr[w & 1U], zPtr, 32U, 1U, 1U, 4U, 8U);
                prevCol = wCol;
            }
            PipeBarrier<PIPE_V>();
            vconv_f162s8r(reinterpret_cast<__ubuf__ int8_t*>(ubRowI8[yb][prevCol * 128U].GetPhyAddr()),
                          hPtr[(gWaves - 1U) & 1U], 16U, 1U, 1U, dstRep, 8U);
            SetFlag<HardEvent::V_MTE3>(yb);
            WaitFlag<HardEvent::V_MTE3>(yb);
            DataCopy(yGm[static_cast<uint64_t>(myR0 + r0) * nTotal + grpNOff], ubRowI8[yb],
                {16U, static_cast<uint16_t>(dstRep), 0U, dstGapBlk});
            SetFlag<HardEvent::MTE3_V>(yb);
            continue;
        }
#endif
        for (uint32_t w = 0U; w < gWaves; ++w) {
            uint32_t wCol = w + wPhase;
            if (wCol >= gWaves) {
                wCol -= gWaves;
            }
            Cast(ubP2T1, ubResU[w * 4096U + r0 * 128U], RoundMode::CAST_NONE, 2048U);
            PipeBarrier<PIPE_V>();
            if (useMulQuant) {
                Muls(ubP2Z, ubP2T1, effInv, 2048U);
            } else {
                ComputeExactQuotient(ubP2Z, ubP2T1, ubP2YS, effScale, 2048U);
            }
            PipeBarrier<PIPE_V>();
            Cast(ubP2H, ubP2Z, RoundMode::CAST_ODD, 2048U);
            PipeBarrier<PIPE_V>();
            Cast<int8_t, half>(ubRowI8[yb][wCol * 128U], ubP2H, RoundMode::CAST_RINT,
                128ULL, 16U, {1U, 1U, dstRep, 8U});
            PipeBarrier<PIPE_V>();
        }
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(yb);
        WaitFlag<HardEvent::V_MTE3>(yb);
        DataCopy(yGm[static_cast<uint64_t>(myR0 + r0) * nTotal + grpNOff], ubRowI8[yb],
            {16U, static_cast<uint16_t>(dstRep), 0U, dstGapBlk});
        SetFlag<HardEvent::MTE3_V>(yb);
    }
    if (aivIdx == 0U) {
        FinishYScaleWait();
    }
    WaitFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(1);
}

__aicore__ inline void RunAicTallTN_V2(
    uint32_t blkIdx, const QmsArgs& tdIn,
    const GlobalTensor<int8_t>& x1Gm, const GlobalTensor<int8_t>& x2Gm,
    const GlobalTensor<int32_t>& pRingGm)
{
    const uint32_t M = tdIn.m;
    const uint32_t K = tdIn.k;
    const uint32_t N = tdIn.n;
    const uint32_t kC0 = K >> 5U;
    const uint32_t srcStepA = K * 32U;
    const uint32_t dstStepA = kC0 * 1024U;

    const QmsCoreTile tile = UnpackCoreTile(tdIn, blkIdx);
    const uint32_t mGroup = tile.phase, nHalf = tile.col / 512U;
    const uint32_t mOff = tile.row, curM = tile.rows;
    const uint32_t curM0 = (curM >= 192U) ? 96U : ((curM >> 6U) << 5U);
    const uint32_t curM1 = curM - curM0;
    const uint32_t l0aLoop0 = curM0 >> 5U;
    const uint32_t l0aLoop1 = (curM1 + 31U) >> 5U;

    LocalTensor<int8_t> l1A(TPosition::A1, 0U, 57344U);
    LocalTensor<int8_t> l0A(TPosition::A2, 0U, 57344U);
    LocalTensor<int8_t> l0A1 = l0A[l0aLoop0 * dstStepA];
    LocalTensor<int8_t> l0B[2] = {
        LocalTensor<int8_t>(TPosition::B2, 0U, 32768U),
        LocalTensor<int8_t>(TPosition::B2, 32768U, 32768U)
    };
    LocalTensor<int32_t> l0C[2] = {
        LocalTensor<int32_t>(TPosition::CO1, 0U, 16384U),
        LocalTensor<int32_t>(TPosition::CO1, 65536U, 16384U)
    };

    Nd2NzParams pA{1U, static_cast<uint16_t>(K), static_cast<uint16_t>(curM), 0U,
                   static_cast<uint16_t>(M), static_cast<uint16_t>(K), 1U, 0U};
    Nd2NzParams pB0{1U, static_cast<uint16_t>(K), 128U, 0U,
                    static_cast<uint16_t>(N), static_cast<uint16_t>(K), 1U, 0U};
    Nd2NzParams pBGrp{1U, static_cast<uint16_t>(K), 512U, 0U,
                      static_cast<uint16_t>(N), static_cast<uint16_t>(K), 1U, 0U};
    const uint32_t col0 = mGroup & 3U;
    const uint32_t waveStrideB = 128U * K;
    LocalTensor<int8_t> l1B0(TPosition::B1, 65536U, 32768U);
    LocalTensor<int8_t> l1BGrp(TPosition::B1, 98304U, 131072U);

    if (nHalf == 0U) {
        DataCopy(l1A, x1Gm[mOff], pA);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
        DataCopy(l1B0, x2Gm[((nHalf << 2U) + col0) * 128U], pB0);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    } else {
        DataCopy(l1B0, x2Gm[((nHalf << 2U) + col0) * 128U], pB0);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        DataCopy(l1A, x1Gm[mOff], pA);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
    }

    LoadData2dTransposeParams pLA{0U, static_cast<uint8_t>(kC0), 1U, 0U, static_cast<uint16_t>(kC0 - 1U), 0U};
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
    for (uint32_t i = 0U; i < l0aLoop0; ++i) {
        LoadDataWithTranspose(l0A[i * dstStepA], l1A[i * srcStepA], pLA);
    }
    DataCopy(l1BGrp, x2Gm[nHalf * 512U], pBGrp);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);

    LoadData2dTransposeParams pLB{0U, 4U, static_cast<uint16_t>(kC0), 1U, 0U, 0U};

    FixpipeParamsV220 fx0;
    fx0.nSize = 128U;
    fx0.mSize = static_cast<uint16_t>(curM0);
    fx0.srcStride = static_cast<uint16_t>(curM0);
    fx0.dstStride = 128U;
    fx0.quantPre = QuantMode_t::NoQuant;
    fx0.reluEn = false;
    fx0.ndNum = 1U;
    fx0.unitFlag = 3U;

    FixpipeParamsV220 fx1;
    fx1.nSize = 128U;
    fx1.mSize = static_cast<uint16_t>(curM1);
    fx1.srcStride = static_cast<uint16_t>(curM1);
    fx1.dstStride = 128U;
    fx1.quantPre = QuantMode_t::NoQuant;
    fx1.reluEn = false;
    fx1.ndNum = 1U;
    fx1.unitFlag = 3U;

    const uint64_t aicBase = static_cast<uint64_t>(blkIdx) * P_AIC_TN;
    const uint64_t m0Elems = static_cast<uint64_t>(curM0) * 128ULL;

    for (uint32_t w = 0U; w < 4U; ++w) {
        const uint32_t bSlot = w & 1U;
        const event_t evB = static_cast<event_t>(bSlot);
        const uint64_t wBase = aicBase + static_cast<uint64_t>(w) * P_SLOT_TN;

        if (w == 0U) {
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            for (uint32_t kIdx = 0U; kIdx < kC0; ++kIdx) {
                LoadDataWithTranspose(l0B[0][kIdx * 4096U], l1B0[kIdx * 1024U], pLB);
            }
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);

            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            MmadParams mm0{static_cast<uint16_t>(curM0), 128U, static_cast<uint16_t>(K), 3U, false, true};
            Mmad(l0C[0], l0A, l0B[0], mm0);
            Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(pRingGm[wBase], l0C[0], fx0);
            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
            CrossCoreSetFlag<0x2, PIPE_FIX>(8);

            for (uint32_t i = 0U; i < l0aLoop1; ++i) {
                LoadDataWithTranspose(l0A1[i * dstStepA], l1A[(l0aLoop0 + i) * srcStepA], pLA);
            }
            SetFlag<HardEvent::MTE1_M>(EVENT_ID2);

            WaitFlag<HardEvent::MTE1_M>(EVENT_ID2);
            MmadParams mm1{static_cast<uint16_t>(curM1), 128U, static_cast<uint16_t>(K), 3U, false, true};
            Mmad(l0C[1], l0A1, l0B[0], mm1);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
            Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(pRingGm[wBase + m0Elems], l0C[1], fx1);
            SetFlag<HardEvent::FIX_M>(EVENT_ID1);
            CrossCoreSetFlag<0x2, PIPE_FIX>(8);
        } else {
            if (w == 1U) {
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
            }
            if (w >= 2U) {
                WaitFlag<HardEvent::M_MTE1>(evB);
            }
            const uint32_t colW = (w + mGroup) & 3U;
            const uint32_t subOff = colW * waveStrideB;
            for (uint32_t kIdx = 0U; kIdx < kC0; ++kIdx) {
                LoadDataWithTranspose(l0B[bSlot][kIdx * 4096U], l1BGrp[subOff + kIdx * 1024U], pLB);
            }
            SetFlag<HardEvent::MTE1_M>(evB);

            WaitFlag<HardEvent::MTE1_M>(evB);
            WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
            MmadParams mm0{static_cast<uint16_t>(curM0), 128U, static_cast<uint16_t>(K), 3U, false, true};
            Mmad(l0C[0], l0A, l0B[bSlot], mm0);
            Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(pRingGm[wBase], l0C[0], fx0);
            if (w + 1U < 4U) {
                SetFlag<HardEvent::FIX_M>(EVENT_ID0);
            }
            CrossCoreSetFlag<0x2, PIPE_FIX>(8);

            WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
            MmadParams mm1{static_cast<uint16_t>(curM1), 128U, static_cast<uint16_t>(K), 3U, false, true};
            Mmad(l0C[1], l0A1, l0B[bSlot], mm1);
            if (w < 2U) {
                SetFlag<HardEvent::M_MTE1>(evB);
            }
            Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(pRingGm[wBase + m0Elems], l0C[1], fx1);
            if (w + 1U < 4U) {
                SetFlag<HardEvent::FIX_M>(EVENT_ID1);
            }
            CrossCoreSetFlag<0x2, PIPE_FIX>(8);
        }
    }
}

__aicore__ inline void LoadStepANN256(
    const LocalTensor<int8_t>& dstA, const GlobalTensor<int8_t>& x1Gm,
    uint32_t r0, uint32_t r1, uint32_t off0, uint32_t off1, uint32_t K)
{
    const uint16_t curM = static_cast<uint16_t>(r0 + r1);
    Nd2NzParams p0{1U, static_cast<uint16_t>(r0), static_cast<uint16_t>(K), 0U,
                   static_cast<uint16_t>(K), curM, 1U, 0U};
    DataCopy(dstA[0U], x1Gm[static_cast<uint64_t>(off0) * K], p0);
    if (r1 > 0U) {
        Nd2NzParams p1{1U, static_cast<uint16_t>(r1), static_cast<uint16_t>(K), 0U,
                       static_cast<uint16_t>(K), curM, 1U, 0U};
        DataCopy(dstA[r0 * 32U], x1Gm[static_cast<uint64_t>(off1) * K], p1);
    }
}

__aicore__ inline void RunAicVeryTallNN_256(
    uint32_t blkIdx, const QmsArgs& tdIn,
    const GlobalTensor<int8_t>& x1Gm, const GlobalTensor<int8_t>& x2Gm,
    const GlobalTensor<int32_t>& pRingGm)
{
    const uint32_t K = tdIn.k;
    const uint32_t N = tdIn.n;
    const uint32_t kC0 = K >> 5U;
    const uint32_t stepA = kC0 * 512U;
    const QmsCoreTile tile = UnpackCoreTile(tdIn, blkIdx);
    const uint32_t rowBase = tile.row;
    const uint32_t uTotal = tile.rows >> 4U;
    const uint32_t u0Total = (uTotal + 1U) >> 1U;
    const uint32_t u1Total = uTotal - u0Total;
    const uint32_t rowBase0 = rowBase;
    const uint32_t rowBase1 = rowBase + u0Total * 16U;
    const uint32_t nSteps = (u0Total + 1U) >> 1U;
    const uint32_t colBase = tile.col;

    const uint32_t base0 = u0Total / nSteps, rem0 = u0Total % nSteps;
    const uint32_t base1 = u1Total / nSteps, rem1 = u1Total % nSteps;
    uint32_t sR0[7], sR1[7], sOff0[7], sOff1[7], sM[7];
    uint32_t run0 = 0U, run1 = 0U;
    for (uint32_t s = 0U; s < nSteps; ++s) {
        const uint32_t u0 = base0 + ((s >= nSteps - rem0) ? 1U : 0U);
        const uint32_t u1 = base1 + ((s >= nSteps - rem1) ? 1U : 0U);
        const uint32_t r0 = u0 * 16U;
        const uint32_t r1 = u1 * 16U;
        sR0[s] = r0;
        sR1[s] = r1;
        sOff0[s] = rowBase0 + run0 * 16U;
        sOff1[s] = rowBase1 + run1 * 16U;
        sM[s] = r0 + r1;
        run0 += u0;
        run1 += u1;
    }

    LocalTensor<int8_t> l1A[2] = {
        LocalTensor<int8_t>(TPosition::A1, 0U, 16384U),
        LocalTensor<int8_t>(TPosition::A1, 16384U, 16384U)
    };
    LocalTensor<int8_t> l1B(TPosition::B1, 32768U, 32768U);
    LocalTensor<int8_t> l0A[2] = {
        LocalTensor<int8_t>(TPosition::A2, 0U, 16384U),
        LocalTensor<int8_t>(TPosition::A2, 16384U, 16384U)
    };
    LocalTensor<int8_t> l0B(TPosition::B2, 0U, 32768U);
    LocalTensor<int32_t> l0C[2] = {
        LocalTensor<int32_t>(TPosition::CO1, 0U, 16384U),
        LocalTensor<int32_t>(TPosition::CO1, 65536U, 16384U)
    };

    Nd2NzParams pB{1U, static_cast<uint16_t>(K), 256U, 0U,
                   static_cast<uint16_t>(N), static_cast<uint16_t>(K), 1U, 0U};
    if ((blkIdx & 1U) == 0U) {
        DataCopy(l1B, x2Gm[colBase], pB);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
        LoadStepANN256(l1A[0], x1Gm, sR0[0], sR1[0], sOff0[0], sOff1[0], K);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    } else {
        LoadStepANN256(l1A[0], x1Gm, sR0[0], sR1[0], sOff0[0], sOff1[0], K);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        DataCopy(l1B, x2Gm[colBase], pB);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
    }

    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
    LoadData2dTransposeParams pLB{0U, 8U, static_cast<uint16_t>(kC0), 1U, 0U, 0U};
    for (uint32_t kIdx = 0U; kIdx < kC0; ++kIdx) {
        LoadDataWithTranspose(l0B[kIdx * 8192U], l1B[kIdx * 1024U], pLB);
    }

    for (uint32_t s = 0U; s < nSteps; ++s) {
        const uint32_t slot = s & 1U;
        const uint32_t nextSlot = slot ^ 1U;
        const event_t evS = static_cast<event_t>(slot);
        const event_t evNext = static_cast<event_t>(nextSlot);
        const uint32_t curM = sM[s];
        const uint32_t blkM = curM >> 4U;

        WaitFlag<HardEvent::MTE2_MTE1>(evS);
        if (s >= 2U) {
            WaitFlag<HardEvent::M_MTE1>(evS);
        }
        LoadData2DParams pLA{0U, static_cast<uint8_t>(kC0), static_cast<uint16_t>(blkM), 0U, 0U, false, 0U};
        for (uint32_t mi = 0U; mi < blkM; ++mi) {
            LoadData(l0A[slot][mi * stepA], l1A[slot][mi * 512U], pLA);
        }
        SetFlag<HardEvent::MTE1_M>(evS);
        if (s + 2U < nSteps) {
            SetFlag<HardEvent::MTE1_MTE2>(evS);
        }
        if (s + 1U < nSteps) {
            if (s >= 1U) {
                WaitFlag<HardEvent::MTE1_MTE2>(evNext);
            }
            LoadStepANN256(l1A[nextSlot], x1Gm, sR0[s + 1U], sR1[s + 1U], sOff0[s + 1U], sOff1[s + 1U], K);
            SetFlag<HardEvent::MTE2_MTE1>(evNext);
        }

        WaitFlag<HardEvent::MTE1_M>(evS);
        if (s >= 2U) {
            WaitFlag<HardEvent::FIX_M>(evS);
        }
        MmadParams mm{static_cast<uint16_t>(curM), 256U, static_cast<uint16_t>(K), 3U, false, true};
        Mmad(l0C[slot], l0A[slot], l0B, mm);
        if (s + 2U < nSteps) {
            SetFlag<HardEvent::M_MTE1>(evS);
        }

        FixpipeParamsV220 fx;
        fx.nSize = 256U;
        fx.mSize = static_cast<uint16_t>(curM);
        fx.srcStride = static_cast<uint16_t>(curM);
        fx.dstStride = 256U;
        fx.quantPre = QuantMode_t::NoQuant;
        fx.reluEn = false;
        fx.ndNum = 1U;
        fx.unitFlag = 3U;
        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
            pRingGm[static_cast<uint64_t>(blkIdx) * P_AIC_256 + static_cast<uint64_t>(s) * P_SLOT_256], l0C[slot], fx);
        if (s + 2U < nSteps) {
            SetFlag<HardEvent::FIX_M>(evS);
        }
        CrossCoreSetFlag<0x2, PIPE_FIX>(8);
    }
}

__aicore__ inline void RunAivVeryTallNN_256(
    const QmsArgs& tdIn, uint32_t aivIdx, float mergedScale,
    GM_ADDR pAddr, GM_ADDR amaxAddr, GM_ADDR y, GM_ADDR yScale)
{
    const uint32_t aicIdx = aivIdx >> 1U;
    const uint32_t subIdx = aivIdx & 1U;
    const uint32_t nTotal = tdIn.n;
    const QmsCoreTile tile = UnpackCoreTile(tdIn, aicIdx);
    const uint32_t rowBase = tile.row;
    const uint32_t uTotal = tile.rows >> 4U;
    const uint32_t u0Total = (uTotal + 1U) >> 1U;
    const uint32_t u1Total = uTotal - u0Total;
    const uint32_t nSteps = (u0Total + 1U) >> 1U;
    const uint32_t colBase = tile.col;
    const uint32_t myGlobalRow0 = (subIdx == 0U) ? rowBase : (rowBase + u0Total * 16U);

    GlobalTensor<int32_t> pRingGm;
    GlobalTensor<int8_t> yGm;
    pRingGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pAddr));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y));

    constexpr uint32_t CHUNK = 4096U;
    constexpr uint32_t UB_RESU = 88576U;
    LocalTensor<int32_t> ubP[2] = {
        LocalTensor<int32_t>(TPosition::VECCALC, 256U, CHUNK),
        LocalTensor<int32_t>(TPosition::VECCALC, 16640U, CHUNK)
    };
    LocalTensor<float> ubT1(TPosition::VECCALC, 33280U, CHUNK);
    LocalTensor<float> ubT2(TPosition::VECCALC, 49920U, CHUNK);
    LocalTensor<float> ubZ(TPosition::VECCALC, 66304U, CHUNK >> 1U);
    LocalTensor<half> ubH(TPosition::VECCALC, 75264U, CHUNK);
    LocalTensor<half> ubAccMaxH(TPosition::VECCALC, 83712U, 2048U);
    LocalTensor<float> ubOne(TPosition::VECCALC, 87808U, 64U);
    LocalTensor<float> ubScalar(TPosition::VECCALC, 88064U, 64U);
    LocalTensor<float> ubTmp(TPosition::VECCALC, 88320U, 64U);
    LocalTensor<half> ubResU(TPosition::VECCALC, UB_RESU, 53248U);

    Duplicate(ubOne, 1.0f, 8U);
    Duplicate(ubAccMaxH, static_cast<half>(0.0f), 2048U);
    PipeBarrier<PIPE_V>();
    SetFullVecMask();

    const uint32_t base0 = u0Total / nSteps, rem0 = u0Total % nSteps;
    const uint32_t base1 = u1Total / nSteps, rem1 = u1Total % nSteps;
    uint32_t sUOff[7], sChunks[7];
    uint64_t sPBase[7];
    uint32_t runningU = 0U;
    for (uint32_t s = 0U; s < nSteps; ++s) {
        const uint32_t r0 = (base0 + ((s >= nSteps - rem0) ? 1U : 0U)) * 16U;
        const uint32_t r1 = (base1 + ((s >= nSteps - rem1) ? 1U : 0U)) * 16U;
        const uint32_t myRows = (subIdx == 0U) ? r0 : r1;
        const uint32_t wElems = myRows * 256U;
        sUOff[s] = runningU;
        sChunks[s] = wElems >> 12U;
        sPBase[s] = static_cast<uint64_t>(aicIdx) * P_AIC_256 + static_cast<uint64_t>(s) * P_SLOT_256 +
                    (subIdx == 0U ? 0ULL : static_cast<uint64_t>(r0 * 256U));
        runningU += wElems;
    }
    const uint32_t myTotalElems = runningU;
    const uint32_t myTotalRows = myTotalElems >> 8U;

    SetFlag<HardEvent::V_MTE2>(0);
    SetFlag<HardEvent::V_MTE2>(1);

    uint32_t curSlot = 0U;
    CrossCoreWaitFlag(8);
    if (sChunks[0] > 0U) {
        WaitFlag<HardEvent::V_MTE2>(0);
        DataCopy(ubP[0], pRingGm[sPBase[0]], 4096U);
        SetFlag<HardEvent::MTE2_V>(0);
    }

    for (uint32_t s = 0U; s < nSteps; ++s) {
        const uint32_t nCh = sChunks[s];
        const uint64_t pBase = sPBase[s];
        if (nCh == 0U) {
            if (s + 1U < nSteps) {
                CrossCoreWaitFlag(8);
                if (sChunks[s + 1U] > 0U) {
                    WaitFlag<HardEvent::V_MTE2>(curSlot);
                    DataCopy(ubP[curSlot], pRingGm[sPBase[s + 1U]], 4096U);
                    SetFlag<HardEvent::MTE2_V>(curSlot);
                }
            }
            continue;
        }

        for (uint32_t cid = 0U; cid < nCh; ++cid) {
            const uint32_t done = cid * 4096U;
            const uint32_t nextSlot = curSlot ^ 1U;

            if (cid + 1U < nCh) {
                WaitFlag<HardEvent::V_MTE2>(nextSlot);
                DataCopy(ubP[nextSlot], pRingGm[pBase + done + 4096U], 4096U);
                SetFlag<HardEvent::MTE2_V>(nextSlot);
            }

            WaitFlag<HardEvent::MTE2_V>(curSlot);
            RawCastI32ToF32NoMask(ubT1, ubP[curSlot], 4096U);
            SetFlag<HardEvent::V_MTE2>(curSlot);
            RawFastBar32(4096U);

            ComputeTileSigmoidMulPreRawPP4096(ubT1, ubT2, ubZ, ubH, mergedScale);

            if ((cid + 1U == nCh) && (s + 1U < nSteps)) {
                CrossCoreWaitFlag(8);
                if (sChunks[s + 1U] > 0U) {
                    WaitFlag<HardEvent::V_MTE2>(nextSlot);
                    DataCopy(ubP[nextSlot], pRingGm[sPBase[s + 1U]], 4096U);
                    SetFlag<HardEvent::MTE2_V>(nextSlot);
                }
            }

            LocalTensor<half> dstU = ubResU[sUOff[s] + done];
            ComputeTileSigmoidMulPostRawPP4096(ubT1, ubT2, ubZ, ubOne, ubH, dstU);
            RawAbsMaxF16Fold2048(ubAccMaxH, ubH, dstU);
            curSlot = nextSlot;
        }
    }
    PipeBarrier<PIPE_V>();

    WaitFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(1);

    LocalTensor<float> ubP2A(TPosition::VECCALC, 33024U, 4096U);
    LocalTensor<float> ubP2B(TPosition::VECCALC, 49664U, 4096U);
    LocalTensor<half> ubP2H(TPosition::VECCALC, 66304U, 4096U);
    LocalTensor<float> ubP2YS(TPosition::VECCALC, 79872U, 2048U);

    LocalTensor<half> ubTmpH = ubTmp.ReinterpretCast<half>();
    if (myTotalElems > 0U) {
        ReduceHalfTile(ubTmpH, ubAccMaxH, 2048U);
    } else {
        Duplicate(ubTmpH, static_cast<half>(0.0f), 16U);
        PipeBarrier<PIPE_V>();
    }
    const float globalMax = MergeHalfMaxOverlapCast(amaxAddr, ubTmpH, aivIdx, tdIn.usedAic * 2U, ubP[0], ubP2A, ubResU[0U], (myTotalElems > 0U) ? 4096U : 0U);

    float yScaleVal = 1.0f, invScaleAdj = 1.0f;
    bool useMulQuant = false;
    ComputeFastQuantParams(globalMax, yScaleVal, invScaleAdj, useMulQuant);
    if (aivIdx == 0U) {
        WriteYScaleNoWait(yScale, yScaleVal, ubScalar);
    }

    if (myTotalElems == 0U) {
        if (aivIdx == 0U) {
            FinishYScaleWait();
        }
        return;
    }

    if (globalMax == 0.0f) {
        LocalTensor<int32_t> ubZeroI32(TPosition::VECCALC, 0U, 13312U);
        LocalTensor<int8_t> ubZeroI8(TPosition::VECCALC, 0U, 53248U);
        Duplicate(ubZeroI32, 0, myTotalElems >> 2U);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        if (nTotal == 256U) {
            DataCopy(yGm[static_cast<uint64_t>(myGlobalRow0) * 256ULL], ubZeroI8, myTotalElems);
        } else {
            DataCopy(yGm[static_cast<uint64_t>(myGlobalRow0) * nTotal + colBase], ubZeroI8,
                {static_cast<uint16_t>(myTotalRows), 8U, 0U, static_cast<uint16_t>((nTotal - 256U) / 32U)});
        }
        SetFlag<HardEvent::MTE3_S>(0);
        WaitFlag<HardEvent::MTE3_S>(0);
        if (aivIdx == 0U) {
            FinishYScaleWait();
        }
        return;
    }

    constexpr uint32_t BATCH_ELEMS = 16384U;
    LocalTensor<int8_t> ubOutI8[2] = {
        LocalTensor<int8_t>(TPosition::VECCALC, 0U, BATCH_ELEMS),
        LocalTensor<int8_t>(TPosition::VECCALC, 16640U, BATCH_ELEMS)
    };

    SetFullVecMask();
    SetFlag<HardEvent::MTE3_V>(0);
    SetFlag<HardEvent::MTE3_V>(1);
    uint32_t yb = 0U;
    for (uint32_t bBase = 0U; bBase < myTotalElems; bBase += BATCH_ELEMS) {
        const uint32_t batchElems = (myTotalElems - bBase > BATCH_ELEMS) ? BATCH_ELEMS : (myTotalElems - bBase);
        const uint32_t batchRows = batchElems >> 8U;
        const uint32_t rLocal0 = bBase >> 8U;
        WaitFlag<HardEvent::MTE3_V>(yb);
        if (useMulQuant) {
            for (uint32_t off = 0U; off < batchElems; off += 4096U) {
                if (bBase == 0U && off == 0U) {
                    QuantizeMulFromF32Raw(ubOutI8[yb][0U], ubP2A, ubP2B, ubP2H, invScaleAdj, 4096U);
                } else {
                    QuantizeMulFromF16Raw(ubOutI8[yb][off], ubResU[bBase + off], ubP2A, ubP2B, ubP2H, invScaleAdj, 4096U);
                }
            }
        } else {
            for (uint32_t off = 0U; off < batchElems; off += 2048U) {
                if (bBase == 0U && off == 0U) {
                    QuantizeExactFromF32(ubOutI8[yb][0U], ubP2A, ubP2B, ubP2YS, ubP2H, yScaleVal, 2048U);
                } else {
                    QuantizeExactFromF16(ubOutI8[yb][off], ubResU[bBase + off], ubP2A, ubP2B, ubP2YS, ubP2H, yScaleVal, 2048U);
                }
            }
        }
        SetFlag<HardEvent::V_MTE3>(yb);
        WaitFlag<HardEvent::V_MTE3>(yb);
        if (nTotal == 256U) {
            DataCopy(yGm[static_cast<uint64_t>(myGlobalRow0) * 256ULL + bBase], ubOutI8[yb], batchElems);
        } else {
            DataCopy(yGm[static_cast<uint64_t>(myGlobalRow0 + rLocal0) * nTotal + colBase], ubOutI8[yb],
                {static_cast<uint16_t>(batchRows), 8U, 0U, static_cast<uint16_t>((nTotal - 256U) / 32U)});
        }
        SetFlag<HardEvent::MTE3_V>(yb);
        yb ^= 1U;
    }
    if (aivIdx == 0U) {
        FinishYScaleWait();
    }
    WaitFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(1);
}

__aicore__ inline void RunAivTallTN_V2(
    const QmsArgs& tdIn, uint32_t aivIdx, float mergedScale,
    GM_ADDR pAddr, GM_ADDR amaxAddr, GM_ADDR y, GM_ADDR yScale)
{
    const uint32_t aicIdx = aivIdx >> 1U;
    const uint32_t subIdx = aivIdx & 1U;
    const QmsCoreTile tile = UnpackCoreTile(tdIn, aicIdx);
    const uint32_t colBase = tile.col;
    const uint32_t nTotal = tdIn.n;

    constexpr uint32_t MAX_CHUNK = 3584U;
    constexpr uint32_t UB_RESU   = 81920U;

    GlobalTensor<int32_t> pRingGm;
    GlobalTensor<int8_t> yGm;
    pRingGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pAddr));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y));

    LocalTensor<int32_t> ubP[2] = {
        LocalTensor<int32_t>(TPosition::VECCALC, 256U, MAX_CHUNK),
        LocalTensor<int32_t>(TPosition::VECCALC, 14592U, MAX_CHUNK)
    };
    LocalTensor<float> ubT1(TPosition::VECCALC, 29184U, MAX_CHUNK);
    LocalTensor<float> ubT2(TPosition::VECCALC, 43776U, MAX_CHUNK);
    LocalTensor<float> ubZ(TPosition::VECCALC, 58112U, MAX_CHUNK >> 1U);
    LocalTensor<half> ubH(TPosition::VECCALC, 65536U, MAX_CHUNK);
    LocalTensor<half> ubAccMaxH(TPosition::VECCALC, 72960U, MAX_CHUNK);
    LocalTensor<float> ubOne(TPosition::VECCALC, 80640U, 64U);
    LocalTensor<float> ubScalar(TPosition::VECCALC, 80896U, 64U);
    LocalTensor<float> ubTmp(TPosition::VECCALC, 81152U, 64U);
    LocalTensor<half> ubResU(TPosition::VECCALC, UB_RESU, 57344U);

    Duplicate(ubOne, 1.0f, 8U);
    Duplicate(ubAccMaxH, static_cast<half>(0.0f), MAX_CHUNK);
    PipeBarrier<PIPE_V>();
    SetFullVecMask();

    const uint32_t mOff = tile.row, curM = tile.rows;
    const uint32_t curM0 = (curM >= 192U) ? 96U : ((curM >> 6U) << 5U);
    const uint32_t curM1 = curM - curM0;
    const uint32_t r0Half = curM0 >> 1U;
    const uint32_t r1Half = curM1 >> 1U;
    const uint32_t tnNHalf = colBase / 512U;
    const uint32_t subElems0 = r0Half * 128U;
    const uint32_t subElems1 = r1Half * 128U;
    const uint32_t nCh0 = (subElems0 <= 7168U) ? 2U : 4U;
    const uint32_t nCh1 = (subElems1 <= 7168U) ? 2U : 4U;
    const uint32_t cnt0 = subElems0 / nCh0;
    const uint32_t cnt1 = subElems1 / nCh1;
    const uint32_t blk1UBase = 4U * subElems0;
    const uint64_t aicBase = static_cast<uint64_t>(aicIdx) * P_AIC_TN;
    const uint64_t m0Elems = static_cast<uint64_t>(curM0) * 128ULL;

    uint32_t sUOff[8], sChunks[8], sCnt[8];
    uint64_t sPBase[8];
    for (uint32_t w = 0U; w < 4U; ++w) {
        const uint64_t wBase = aicBase + static_cast<uint64_t>(w) * P_SLOT_TN;
        sUOff[2U * w] = w * subElems0;
        sChunks[2U * w] = nCh0;
        sCnt[2U * w] = cnt0;
        sPBase[2U * w] = wBase + (subIdx == 0U ? 0ULL : static_cast<uint64_t>(subElems0));

        sUOff[2U * w + 1U] = blk1UBase + w * subElems1;
        sChunks[2U * w + 1U] = nCh1;
        sCnt[2U * w + 1U] = cnt1;
        sPBase[2U * w + 1U] = wBase + m0Elems + (subIdx == 0U ? 0ULL : static_cast<uint64_t>(subElems1));
    }

    SetFlag<HardEvent::V_MTE2>(0);
    SetFlag<HardEvent::V_MTE2>(1);

    uint32_t curSlot = 0U;
    CrossCoreWaitFlag(8);
    WaitFlag<HardEvent::V_MTE2>(0);
    DataCopy(ubP[0], pRingGm[sPBase[0]], sCnt[0]);
    SetFlag<HardEvent::MTE2_V>(0);

    for (uint32_t sw = 0U; sw < 8U; ++sw) {
        const uint64_t pSwBase = sPBase[sw];
        const uint32_t nCh = sChunks[sw];
        const uint32_t cnt = sCnt[sw];

        for (uint32_t cid = 0U; cid < nCh; ++cid) {
            const uint32_t done = cid * cnt;
            const uint32_t nextSlot = curSlot ^ 1U;

            if (cid + 1U < nCh) {
                WaitFlag<HardEvent::V_MTE2>(nextSlot);
                DataCopy(ubP[nextSlot], pRingGm[pSwBase + done + cnt], cnt);
                SetFlag<HardEvent::MTE2_V>(nextSlot);
            } else if (sw >= 1U && (sw + 1U < 8U)) {
                CrossCoreWaitFlag(8);
                WaitFlag<HardEvent::V_MTE2>(nextSlot);
                DataCopy(ubP[nextSlot], pRingGm[sPBase[sw + 1U]], sCnt[sw + 1U]);
                SetFlag<HardEvent::MTE2_V>(nextSlot);
            }

            WaitFlag<HardEvent::MTE2_V>(curSlot);
            RawCastI32ToF32NoMask(ubT1, ubP[curSlot], cnt);
            SetFlag<HardEvent::V_MTE2>(curSlot);
            RawFastBar32(cnt);

            ComputeTileSigmoidMulPreRawPP(ubT1, ubT2, ubZ, ubH, mergedScale, cnt);

            if (sw == 0U && (cid + 1U == nCh)) {
                CrossCoreWaitFlag(8);
                WaitFlag<HardEvent::V_MTE2>(nextSlot);
                DataCopy(ubP[nextSlot], pRingGm[sPBase[1U]], sCnt[1U]);
                SetFlag<HardEvent::MTE2_V>(nextSlot);
            }

            LocalTensor<half> dstU = ubResU[sUOff[sw] + done];
            ComputeTileSigmoidMulPostRawPP(ubT1, ubT2, ubZ, ubOne, ubH, dstU, cnt);
            RawAbsMaxF16NoMask(ubAccMaxH, ubH, dstU, cnt);
            curSlot = nextSlot;
        }
    }
    PipeBarrier<PIPE_V>();

    WaitFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(1);

    LocalTensor<float> ubP2T1W(TPosition::VECCALC, 29440U, MAX_CHUNK);
    LocalTensor<float> ubP2ZW(TPosition::VECCALC, 44032U, MAX_CHUNK);
    LocalTensor<half> ubP2HW(TPosition::VECCALC, 58624U, MAX_CHUNK);
    LocalTensor<half> ubP2HW2(TPosition::VECCALC, 66048U, MAX_CHUNK);
    const uint32_t nRb0 = (r0Half <= 28U) ? 1U : ((r0Half <= 56U) ? 2U : 4U);
    const uint32_t qCnt0 = (r0Half / nRb0) * 128U;

    LocalTensor<half> ubTmpH = ubTmp.ReinterpretCast<half>();
    WholeReduceMax<half>(ubTmpH, ubAccMaxH, 128, 28, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    PipeBarrier<PIPE_V>();
    uint64_t hm28[2] = {(1ULL << 28U) - 1ULL, 0ULL};
    WholeReduceMax<half>(ubTmpH, ubTmpH, hm28, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    const float globalMax = MergeHalfMaxOverlapCast(amaxAddr, ubTmpH, aivIdx, tdIn.usedAic * 2U, ubP[0], ubP2T1W, ubResU[0U], qCnt0);

    float yScaleVal = 1.0f, invScaleAdj = 1.0f;
    bool useMulQuant = false;
    ComputeFastQuantParams(globalMax, yScaleVal, invScaleAdj, useMulQuant);
    if (aivIdx == 0U) {
        WriteYScaleNoWait(yScale, yScaleVal, ubScalar);
    }

    const float effInv = -invScaleAdj;
    const float effScale = -yScaleVal;

    LocalTensor<int8_t> ubRowI8[2] = {
        LocalTensor<int8_t>(TPosition::VECCALC, 0U, 14336U),
        LocalTensor<int8_t>(TPosition::VECCALC, 14592U, 14336U)
    };
    LocalTensor<float> ubP2T1(TPosition::VECCALC, 30208U, 2048U);
    LocalTensor<float> ubP2Z(TPosition::VECCALC, 38656U, 2048U);
    LocalTensor<float> ubP2YS(TPosition::VECCALC, 47104U, 2048U);
    LocalTensor<half> ubP2H(TPosition::VECCALC, 55552U, 2048U);

    const uint32_t blkR0[2] = {mOff + subIdx * r0Half, mOff + curM0 + subIdx * r1Half};
    const uint32_t blkRows[2] = {r0Half, r1Half};
    const uint32_t blkUBase[2] = {0U, blk1UBase};
    const uint32_t blkWStride[2] = {subElems0, subElems1};

    if (globalMax == 0.0f) {
        LocalTensor<int32_t> ubZeroI32(TPosition::VECCALC, 0U, 3584U);
        Duplicate(ubZeroI32, 0, 3584U);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        for (uint32_t b = 0U; b < 2U; ++b) {
            const uint32_t bRows = blkRows[b];
            const uint32_t nRb = (bRows <= 28U) ? 1U : ((bRows <= 56U) ? 2U : 4U);
            const uint32_t stepR = bRows / nRb;
            for (uint32_t r0 = 0U; r0 < bRows; r0 += stepR) {
                DataCopy(yGm[static_cast<uint64_t>(blkR0[b] + r0) * nTotal + tnNHalf * 512U], ubRowI8[0],
                    {static_cast<uint16_t>(stepR), 16U, 0U, static_cast<uint16_t>((nTotal - 512U) / 32U)});
            }
        }
        if (aivIdx == 0U) {
            FinishYScaleWait();
        }
        SetFlag<HardEvent::MTE3_S>(0);
        WaitFlag<HardEvent::MTE3_S>(0);
        return;
    }

    SetFullVecMask();
    SetFlag<HardEvent::MTE3_V>(0);
    SetFlag<HardEvent::MTE3_V>(1);

    const uint32_t mGroup = tile.phase;
    uint32_t rbIdx = 0U;
    if (useMulQuant) {
        for (uint32_t b = 0U; b < 2U; ++b) {
            const uint32_t bRows = blkRows[b];
            const uint32_t nRb = (bRows <= 28U) ? 1U : ((bRows <= 56U) ? 2U : 4U);
            const uint32_t stepR = bRows / nRb;
            const uint32_t qCnt = stepR * 128U;
            const uint8_t rep64 = static_cast<uint8_t>(qCnt >> 6U);
            for (uint32_t rb = 0U; rb < nRb; ++rb, ++rbIdx) {
                const uint32_t yb = rbIdx & 1U;
                const uint32_t r0 = rb * stepR;
                WaitFlag<HardEvent::MTE3_V>(yb);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
                {
                    __ubuf__ float* t1Ptr = reinterpret_cast<__ubuf__ float*>(ubP2T1W.GetPhyAddr());
                    __ubuf__ float* zPtr = reinterpret_cast<__ubuf__ float*>(ubP2ZW.GetPhyAddr());
                    __ubuf__ half* hPtr[2] = {
                        reinterpret_cast<__ubuf__ half*>(ubP2HW.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ half*>(ubP2HW2.GetPhyAddr())
                    };
                    uint32_t prevCol = 0U;
                    for (uint32_t w = 0U; w < 4U; ++w) {
                        const uint32_t colLocal = (w + mGroup) & 3U;
                        if (rbIdx > 0U || w > 0U) {
                            __ubuf__ half* uPtr = reinterpret_cast<__ubuf__ half*>(
                                ubResU[blkUBase[b] + w * blkWStride[b] + r0 * 128U].GetPhyAddr());
                            vconv_f162f32(t1Ptr, uPtr, rep64, 1U, 1U, 8U, 4U);
                        }
                        if (w > 0U) {
                            RawFastBar32(qCnt);
                            vconv_f162s8r(reinterpret_cast<__ubuf__ int8_t*>(ubRowI8[yb][prevCol * 128U].GetPhyAddr()),
                                          hPtr[(w - 1U) & 1U], static_cast<uint8_t>(stepR), 1U, 1U, 16U, 8U);
                        }
                        RawFastBar32(qCnt);
                        vmuls(zPtr, t1Ptr, static_cast<float>(effInv), rep64, 1U, 1U, 8U, 8U);
                        RawFastBar32(qCnt);
                        vconv_f322f16o(hPtr[w & 1U], zPtr, rep64, 1U, 1U, 4U, 8U);
                        prevCol = colLocal;
                    }
                    RawFastBar32(qCnt);
                    vconv_f162s8r(reinterpret_cast<__ubuf__ int8_t*>(ubRowI8[yb][prevCol * 128U].GetPhyAddr()),
                                  hPtr[3U & 1U], static_cast<uint8_t>(stepR), 1U, 1U, 16U, 8U);
                }
#else
                for (uint32_t w = 0U; w < 4U; ++w) {
                    const uint32_t colLocal = (w + mGroup) & 3U;
                    Cast(ubP2T1W, ubResU[blkUBase[b] + w * blkWStride[b] + r0 * 128U], RoundMode::CAST_NONE, qCnt);
                    PipeBarrier<PIPE_V>();
                    Muls(ubP2ZW, ubP2T1W, effInv, qCnt);
                    PipeBarrier<PIPE_V>();
                    Cast(ubP2HW, ubP2ZW, RoundMode::CAST_ODD, qCnt);
                    PipeBarrier<PIPE_V>();
                    Cast<int8_t, half>(ubRowI8[yb][colLocal * 128U], ubP2HW, RoundMode::CAST_RINT,
                        128ULL, static_cast<uint8_t>(stepR), {1U, 1U, 16U, 8U});
                    PipeBarrier<PIPE_V>();
                }
#endif
                SetFlag<HardEvent::V_MTE3>(yb);
                WaitFlag<HardEvent::V_MTE3>(yb);
                DataCopy(yGm[static_cast<uint64_t>(blkR0[b] + r0) * nTotal + tnNHalf * 512U], ubRowI8[yb],
                    {static_cast<uint16_t>(stepR), 16U, 0U, static_cast<uint16_t>((nTotal - 512U) / 32U)});
                SetFlag<HardEvent::MTE3_V>(yb);
            }
        }
    } else {
        for (uint32_t b = 0U; b < 2U; ++b) {
            const uint32_t bRows = blkRows[b];
            for (uint32_t r0 = 0U; r0 < bRows; r0 += 16U, ++rbIdx) {
                const uint32_t yb = rbIdx & 1U;
                const uint32_t stepR = (bRows - r0 > 16U) ? 16U : (bRows - r0);
                const uint32_t qCnt = stepR * 128U;
                WaitFlag<HardEvent::MTE3_V>(yb);
                for (uint32_t w = 0U; w < 4U; ++w) {
                    const uint32_t colLocal = (w + mGroup) & 3U;
                    Cast(ubP2T1, ubResU[blkUBase[b] + w * blkWStride[b] + r0 * 128U], RoundMode::CAST_NONE, qCnt);
                    PipeBarrier<PIPE_V>();
                    ComputeExactQuotient(ubP2Z, ubP2T1, ubP2YS, effScale, qCnt);
                    PipeBarrier<PIPE_V>();
                    Cast(ubP2H, ubP2Z, RoundMode::CAST_ODD, qCnt);
                    PipeBarrier<PIPE_V>();
                    Cast<int8_t, half>(ubRowI8[yb][colLocal * 128U], ubP2H, RoundMode::CAST_RINT,
                        128ULL, static_cast<uint8_t>(stepR), {1U, 1U, 16U, 8U});
                    PipeBarrier<PIPE_V>();
                }
                SetFlag<HardEvent::V_MTE3>(yb);
                WaitFlag<HardEvent::V_MTE3>(yb);
                DataCopy(yGm[static_cast<uint64_t>(blkR0[b] + r0) * nTotal + tnNHalf * 512U], ubRowI8[yb],
                    {static_cast<uint16_t>(stepR), 16U, 0U, static_cast<uint16_t>((nTotal - 512U) / 32U)});
                SetFlag<HardEvent::MTE3_V>(yb);
            }
        }
    }

    if (aivIdx == 0U) {
        FinishYScaleWait();
    }
    WaitFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(1);
}

}

template <bool TA, bool TB>
__aicore__ __attribute__((noinline)) static void RunResidentPanels(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR x1Scale, GM_ADDR x2Scale,
    GM_ADDR y, GM_ADDR yScale, GM_ADDR workspace,
    const QmsArgs& tdIn)
{
    using namespace AscendC;

    uint32_t s1Bits = 0U, s2Bits = 0U;
    if (ReadScaleBitsCheckZero(x1Scale, x2Scale, s1Bits, s2Bits)) {
        if ASCEND_IS_AIV {
            const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
            if (aivIdx < (tdIn.usedAic * 2U)) {
                LocalTensor<float> ubScalar(TPosition::VECCALC, 65536U, 128U);
                if (aivIdx == 0U) {
                    WriteYScaleNoWait(yScale, 1.0f, ubScalar);
                }
                uint64_t myStart = 0ULL, myCount = 0ULL;
                ComputeAligned1DRange(static_cast<uint64_t>(tdIn.m) * tdIn.n, aivIdx, (tdIn.usedAic * 2U), myStart, myCount);
                GlobalTensor<int8_t> yGm;
                yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y));
                LocalTensor<int32_t> ubZ32(TPosition::VECCALC, 0U, 14592U);
                LocalTensor<int8_t> ubI8(TPosition::VECCALC, 0U, 58368U);
                Duplicate(ubZ32, 0, 14592U);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                for (uint64_t done = 0ULL; done < myCount; done += 32768ULL) {
                    const uint32_t cnt = (myCount - done > 32768ULL) ? 32768U : static_cast<uint32_t>(myCount - done);
                    if ((cnt & 31U) == 0U) {
                        DataCopy(yGm[myStart + done], ubI8, cnt);
                    } else {
                        DataCopyPad(yGm[myStart + done], ubI8, {1U, cnt, 0U, 0U, 0U});
                    }
                }
                if (aivIdx == 0U) {
                    FinishYScaleWait();
                }
                SetFlag<HardEvent::MTE3_S>(0);
                WaitFlag<HardEvent::MTE3_S>(0);
            }
        }
        return;
    }

    GM_ADDR pAddr = GetRawWorkspace(workspace);
    GM_ADDR amaxAddr = pAddr + GetAmaxOffsetBytes(tdIn);

    if ASCEND_IS_AIC {
        const uint32_t blkIdx = static_cast<uint32_t>(GetBlockIdx());
        if (blkIdx < tdIn.usedAic) {
            GlobalTensor<int8_t> x1Gm, x2Gm;
            GlobalTensor<int32_t> pRingGm;
            x1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1));
            x2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));
            pRingGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pAddr));
            if constexpr (TA && TB) {
                DetailRes2MV2::RunWideTtCube(blkIdx, tdIn, x1Gm, x2Gm, pRingGm);
            } else if constexpr (TA && !TB) {
                DetailRes2MV2::RunAicTallTN_V2(blkIdx, tdIn, x1Gm, x2Gm, pRingGm);
            } else {
                DetailRes2MV2::RunAicVeryTallNN_256(blkIdx, tdIn, x1Gm, x2Gm, pRingGm);
            }
        }
        return;
    }

    if ASCEND_IS_AIV {
        const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
        if (aivIdx < (tdIn.usedAic * 2U)) {
            const float mergedScale = MergedScaleFromBits(s1Bits, s2Bits);
            if constexpr (TA && TB) {
                DetailRes2MV2::RunWideTtVector(tdIn, aivIdx, mergedScale, pAddr, amaxAddr, y, yScale);
            } else if constexpr (TA && !TB) {
                DetailRes2MV2::RunAivTallTN_V2(tdIn, aivIdx, mergedScale, pAddr, amaxAddr, y, yScale);
            } else {
                DetailRes2MV2::RunAivVeryTallNN_256(tdIn, aivIdx, mergedScale, pAddr, amaxAddr, y, yScale);
            }
        }
    }
}

}
#endif
