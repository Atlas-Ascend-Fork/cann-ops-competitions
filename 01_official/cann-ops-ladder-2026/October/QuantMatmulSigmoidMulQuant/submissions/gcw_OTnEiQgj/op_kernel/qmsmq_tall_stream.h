#ifndef QMSMQ_TALL_STREAM_H
#define QMSMQ_TALL_STREAM_H

#include "quant_matmul_sigmoid_mul_quant.h"

namespace NsQuantMatmulSigmoidMulQuant {

__aicore__ __attribute__((noinline)) static void TallPreFallback(
    uint32_t t1Off, uint32_t zOff, uint32_t hOff, float mergedScale, uint32_t cnt)
{
    LocalTensor<float> ubT1(TPosition::VECCALC, t1Off, cnt);
    LocalTensor<float> ubZ(TPosition::VECCALC, zOff, cnt >> 1U);
    LocalTensor<half> ubH(TPosition::VECCALC, hOff, cnt);
    ComputeTileSigmoidMulPre(ubT1, ubZ, ubH, mergedScale, cnt);
    SetFullVecMask();
}

__aicore__ __attribute__((noinline)) static void TallPostFallback(
    uint32_t t1Off, uint32_t t2Off, uint32_t zOff, uint32_t oneOff, uint32_t hOff, uint32_t uOff, uint32_t cnt)
{
    LocalTensor<float> ubT1(TPosition::VECCALC, t1Off, cnt);
    LocalTensor<float> ubT2(TPosition::VECCALC, t2Off, cnt);
    LocalTensor<float> ubZ(TPosition::VECCALC, zOff, cnt >> 1U);
    LocalTensor<float> ubOne(TPosition::VECCALC, oneOff, 64U);
    LocalTensor<half> ubH(TPosition::VECCALC, hOff, cnt);
    LocalTensor<half> dstU(TPosition::VECCALC, uOff, cnt);
    ComputeTileSigmoidMulPost(ubT1, ubT2, ubZ, ubOne, ubH, dstU, cnt);
    SetFullVecMask();
}

__aicore__ __attribute__((noinline)) static void RunTallStreamQuantTailExact(
    uint32_t totalTailElems, float yScaleVal)
{
    constexpr uint32_t Q_CHUNK = 4096U;
    constexpr uint32_t UB_TAIL_U = 74752U;
    LocalTensor<float> ubQYS(TPosition::VECCALC, 0U, Q_CHUNK);
    LocalTensor<float> ubQT1(TPosition::VECCALC, 16640U, Q_CHUNK);
    LocalTensor<float> ubQZ(TPosition::VECCALC, 33280U, Q_CHUNK);
    LocalTensor<half> ubQH(TPosition::VECCALC, 49920U, Q_CHUNK);
    LocalTensor<half> ubTailU(TPosition::VECCALC, UB_TAIL_U, 60928U);
    LocalTensor<int8_t> ubTailI8High(TPosition::VECCALC, UB_TAIL_U, 60928U);
    for (uint32_t done = 0U; done < totalTailElems; done += Q_CHUNK) {
        const uint32_t cnt = (totalTailElems - done > Q_CHUNK) ? Q_CHUNK : (totalTailElems - done);
        QuantizeExactFromF16(ubTailI8High[done], ubTailU[done], ubQT1, ubQZ, ubQYS, ubQH, yScaleVal, cnt);
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void TallPreRawOopPP(
    LocalTensor<float>& ubT1, LocalTensor<float>& ubT2, LocalTensor<float>& ubZ, LocalTensor<half>& ubH,
    float mergedScale, uint32_t cnt, uint32_t t1Off, uint32_t zOff, uint32_t hOff)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    if (((cnt & 127U) == 0U) && (cnt <= 8192U)) {
        if ASCEND_IS_AIV {
            const uint8_t rep64 = static_cast<uint8_t>(cnt >> 6U);
            const uint8_t rep128 = static_cast<uint8_t>(cnt >> 7U);
            const uint32_t offB = cnt >> 1U;
            __ubuf__ float* t1 = reinterpret_cast<__ubuf__ float*>(ubT1.GetPhyAddr());
            __ubuf__ float* t2 = reinterpret_cast<__ubuf__ float*>(ubT2.GetPhyAddr());
            __ubuf__ half* negH = reinterpret_cast<__ubuf__ half*>(ubZ.GetPhyAddr());
            __ubuf__ half* h = reinterpret_cast<__ubuf__ half*>(ubH.GetPhyAddr());
            vmuls(t2, t1, -mergedScale, rep64, 1U, 1U, 8U, 8U);
            RawFastBar32(cnt);
            vconv_f322f16r(negH, t2, rep64, 1U, 1U, 4U, 8U);
            RawFastBar32(cnt);
            vmins(h, negH, static_cast<half>(24.0f), rep128, 1U, 1U, 8U, 8U);
            if (cnt < 3072U) {
                PipeBarrier<PIPE_V>();
            }
            vconv_f162f32(t1, h, rep64, 1U, 1U, 8U, 4U);
            RawFastBar32(cnt);
            vexp(t2, t1, rep128, 1U, 1U, 8U, 8U);
            vexp(t2 + offB, t1 + offB, rep128, 1U, 1U, 8U, 8U);
            if (cnt < 3072U) {
                PipeBarrier<PIPE_V>();
            }
            vadds(t1, t2, 1.0f, rep128, 1U, 1U, 8U, 8U);
            vadds(t1 + offB, t2 + offB, 1.0f, rep128, 1U, 1U, 8U, 8U);
            if (cnt < 3072U) {
                PipeBarrier<PIPE_V>();
            }
        }
        return;
    }
#endif
    TallPreFallback(t1Off, zOff, hOff, mergedScale, cnt);
}

__aicore__ inline void TallPostRawOne64(
    LocalTensor<float>& ubT1, LocalTensor<float>& ubT2, LocalTensor<float>& ubZ,
    LocalTensor<float>& ubOne, LocalTensor<half>& ubH, const LocalTensor<half>& dstU,
    uint32_t cnt, uint32_t t1Off, uint32_t t2Off, uint32_t zOff, uint32_t oneOff, uint32_t hOff, uint32_t uOff)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    if (((cnt & 127U) == 0U) && (cnt <= 8192U)) {
        if ASCEND_IS_AIV {
            const uint8_t rep128 = static_cast<uint8_t>(cnt >> 7U);
            __ubuf__ float* t1 = reinterpret_cast<__ubuf__ float*>(ubT1.GetPhyAddr());
            __ubuf__ float* t2 = reinterpret_cast<__ubuf__ float*>(ubT2.GetPhyAddr());
            __ubuf__ float* one = reinterpret_cast<__ubuf__ float*>(ubOne.GetPhyAddr());
            __ubuf__ half* negH = reinterpret_cast<__ubuf__ half*>(ubZ.GetPhyAddr());
            __ubuf__ half* h = reinterpret_cast<__ubuf__ half*>(ubH.GetPhyAddr());
            __ubuf__ half* u = reinterpret_cast<__ubuf__ half*>(dstU.GetPhyAddr());
            const uint32_t offB = cnt >> 1U;
            vdiv(t2, one, t1, rep128, 1U, 1U, 1U, 8U, 0U, 8U);
            vdiv(t2 + offB, one, t1 + offB, rep128, 1U, 1U, 1U, 8U, 0U, 8U);
            if (cnt < 3072U) {
                PipeBarrier<PIPE_V>();
            }
            vconv_f322f16r(h, t2, rep128, 1U, 1U, 4U, 8U);
            vconv_f322f16r(h + offB, t2 + offB, rep128, 1U, 1U, 4U, 8U);
            if (cnt < 3072U) {
                PipeBarrier<PIPE_V>();
            }
            vmul(u, h, negH, rep128, 1U, 1U, 1U, 8U, 8U, 8U);
            if (cnt < 3072U) {
                PipeBarrier<PIPE_V>();
            }
        }
        return;
    }
#endif
    TallPostFallback(t1Off, t2Off, zOff, oneOff, hOff, uOff, cnt);
}

__aicore__ inline void GetTallStreamPhase(
    uint32_t aicIdx, uint32_t fullWaves, bool useGrp4, uint32_t& gPh, uint32_t& subPh)
{
    if (useGrp4) {
        const uint32_t nGrps = fullWaves >> 2U;
        uint32_t q = 0U, r = 0U;
        DivModSmall(aicIdx, nGrps, q, r);
        gPh = r;
        subPh = q & 3U;
        return;
    }
    uint32_t colPhase = aicIdx;
    while (colPhase >= fullWaves) {
        colPhase -= fullWaves;
    }
    gPh = colPhase;
    subPh = 0U;
}

__aicore__ inline uint32_t MapTallStreamColBlk(
    uint32_t s, uint32_t fullWaves, uint32_t gPh, uint32_t subPh, bool useGrp4)
{
    if (s >= fullWaves) {
        return fullWaves;
    }
    if (useGrp4) {
        const uint32_t nGrps = fullWaves >> 2U;
        uint32_t g = (s >> 2U) + gPh;
        if (g >= nGrps) {
            g -= nGrps;
        }
        const uint32_t sub = (subPh + (s & 3U)) & 3U;
        return (g << 2U) | sub;
    }
    const uint32_t col = s + gPh;
    return col < fullWaves ? col : col - fullWaves;
}

__aicore__ __attribute__((noinline)) static void RunTallStreamAicGrp4(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR pRingAddr,
    uint32_t blkIdx, uint32_t M, uint32_t K, uint32_t N, uint32_t KPAD,
    uint32_t USED_AIC, uint32_t fullWaves, uint32_t tailN, uint32_t tailN32, uint32_t totalWaves)
{
    using namespace AscendC;
    constexpr uint64_t SLOT_ELEMS = 28800ULL;
    constexpr uint64_t AIC_RING_STRIDE = 115328ULL;

    GlobalTensor<int8_t> x1Gm, x2Gm;
    GlobalTensor<int32_t> pRingGm;
    x1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1));
    x2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));
    pRingGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pRingAddr));

    uint32_t rStart = 0U, rSize = 0U;
    SplitFast((M + 15U) >> 4U, USED_AIC, blkIdx, rStart, rSize);
    const uint32_t mOff = rStart << 4U;
    const uint32_t curM = ((rSize << 4U) < (M - mOff)) ? (rSize << 4U) : (M - mOff);
    const uint32_t curM16 = (curM + 15U) & ~15U;
    uint32_t gPh = 0U, subPh = 0U;
    GetTallStreamPhase(blkIdx, fullWaves, true, gPh, subPh);
    const uint32_t blockUseM = curM16 >> 4U;
    const uint32_t kC0 = KPAD >> 5U;
    const uint32_t dstStepA = kC0 * 512U;
    const uint32_t nGrps = fullWaves >> 2U;
    const uint32_t waveStrideB = 128U * KPAD;

    LocalTensor<int8_t> l1A(TPosition::A1, 0U, 57344U);
    LocalTensor<int8_t> l0A(TPosition::A2, 0U, 57344U);
    LocalTensor<int8_t> l1BGrp[2] = {
        LocalTensor<int8_t>(TPosition::B1, 65536U, 131072U),
        LocalTensor<int8_t>(TPosition::B1, 196608U, 131072U)
    };
    LocalTensor<int8_t> l1BSingle(TPosition::B1, 327680U, 32768U);
    LocalTensor<int8_t> l0B[2] = {
        LocalTensor<int8_t>(TPosition::B2, 0U, 32768U),
        LocalTensor<int8_t>(TPosition::B2, 32768U, 32768U)
    };
    LocalTensor<int32_t> l0C(TPosition::CO1, 0U, 28672U);

    Nd2NzParams pA{1U, static_cast<uint16_t>(curM), static_cast<uint16_t>(K), 0U,
                   static_cast<uint16_t>(K), static_cast<uint16_t>(curM16), 1U, 0U};
    DataCopy(l1A, x1Gm[static_cast<uint64_t>(mOff) * K], pA);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);

    const uint32_t col0 = (gPh << 2U) | subPh;
    {
        Nd2NzParams pB0{1U, static_cast<uint16_t>(K), 128U, 0U,
                        static_cast<uint16_t>(N), static_cast<uint16_t>(KPAD), 1U, 0U};
        DataCopy(l1BSingle, x2Gm[col0 * 128U], pB0);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
    }

    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
    LoadData2DParams pLA{0U, static_cast<uint8_t>(kC0), static_cast<uint16_t>(blockUseM), 0U, 0U, false, 0U};
    for (uint32_t mi = 0U; mi < blockUseM; ++mi) {
        LoadData(l0A[mi * dstStepA], l1A[mi * 512U], pLA);
    }

    Nd2NzParams pBGrp{1U, static_cast<uint16_t>(K), 512U, 0U,
                      static_cast<uint16_t>(N), static_cast<uint16_t>(KPAD), 1U, 0U};
    DataCopy(l1BGrp[0], x2Gm[(gPh << 2U) * 128U], pBGrp);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

    if (nGrps > 1U) {
        const uint32_t g1 = (gPh + 1U < nGrps) ? (gPh + 1U) : 0U;
        DataCopy(l1BGrp[1], x2Gm[(g1 << 2U) * 128U], pBGrp);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
    }

    for (uint32_t t = 0U; t < totalWaves; ++t) {
        const uint32_t l0Slot = t & 1U;
        const event_t evL0 = static_cast<event_t>(l0Slot);
        const uint32_t ringSlot = t & 3U;
        const uint32_t curN32 = (t < fullWaves) ? 128U : tailN32;
        const uint32_t nRepeat = curN32 >> 5U;
        const uint32_t dstKStep = (curN32 >> 4U) * 512U;

        if (t == 0U) {
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            LoadData2dTransposeParams pLB{0U, static_cast<uint8_t>(nRepeat), static_cast<uint16_t>(kC0), 1U, 0U, 0U};
            for (uint32_t kIdx = 0U; kIdx < kC0; ++kIdx) {
                LoadDataWithTranspose(l0B[0][kIdx * dstKStep], l1BSingle[kIdx * 1024U], pLB);
            }
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            if (tailN32 > 0U) {
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                if (nGrps == 1U) {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                    Nd2NzParams pBT{1U, static_cast<uint16_t>(K), static_cast<uint16_t>(tailN), 0U,
                                    static_cast<uint16_t>(N), static_cast<uint16_t>(KPAD), 1U, 0U};
                    DataCopy(l1BSingle, x2Gm[fullWaves * 128U], pBT);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                }
            }
        } else if (t < fullWaves) {
            const uint32_t grpIdx = t >> 2U;
            const uint32_t subW = t & 3U;
            const uint32_t gSlot = grpIdx & 1U;
            const event_t evG = static_cast<event_t>(gSlot);
            if ((t == 1U) || (subW == 0U)) {
                WaitFlag<HardEvent::MTE2_MTE1>(evG);
            }
            if (t >= 2U) {
                WaitFlag<HardEvent::M_MTE1>(evL0);
            }
            const uint32_t sub = (subPh + subW) & 3U;
            const uint32_t subOff = sub * waveStrideB;
            LoadData2dTransposeParams pLB{0U, static_cast<uint8_t>(nRepeat), static_cast<uint16_t>(kC0), 1U, 0U, 0U};
            for (uint32_t kIdx = 0U; kIdx < kC0; ++kIdx) {
                LoadDataWithTranspose(l0B[l0Slot][kIdx * dstKStep], l1BGrp[gSlot][subOff + kIdx * 1024U], pLB);
            }
            SetFlag<HardEvent::MTE1_M>(evL0);
            if (subW == 3U) {
                if (grpIdx + 2U < nGrps) {
                    SetFlag<HardEvent::MTE1_MTE2>(evG);
                    WaitFlag<HardEvent::MTE1_MTE2>(evG);
                    uint32_t gPf = grpIdx + 2U + gPh;
                    if (gPf >= nGrps) {
                        gPf -= nGrps;
                    }
                    DataCopy(l1BGrp[gSlot], x2Gm[(gPf << 2U) * 128U], pBGrp);
                    SetFlag<HardEvent::MTE2_MTE1>(evG);
                } else if ((grpIdx + 2U == nGrps) && (tailN32 > 0U)) {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                    Nd2NzParams pBT{1U, static_cast<uint16_t>(K), static_cast<uint16_t>(tailN), 0U,
                                    static_cast<uint16_t>(N), static_cast<uint16_t>(KPAD), 1U, 0U};
                    DataCopy(l1BSingle, x2Gm[fullWaves * 128U], pBT);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                }
            }
        } else {
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
            if (t >= 2U) {
                WaitFlag<HardEvent::M_MTE1>(evL0);
            }
            LoadData2dTransposeParams pLB{0U, static_cast<uint8_t>(nRepeat), static_cast<uint16_t>(kC0), 1U, 0U, 0U};
            for (uint32_t kIdx = 0U; kIdx < kC0; ++kIdx) {
                LoadDataWithTranspose(l0B[l0Slot][kIdx * dstKStep], l1BSingle[kIdx * 1024U], pLB);
            }
            SetFlag<HardEvent::MTE1_M>(evL0);
        }

        WaitFlag<HardEvent::MTE1_M>(evL0);
        if (t > 0U) {
            WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        }
        MmadParams mm{static_cast<uint16_t>(curM), static_cast<uint16_t>(curN32),
                      static_cast<uint16_t>(KPAD), 3U, false, true};
        Mmad(l0C, l0A, l0B[l0Slot], mm);
        if (t + 2U < totalWaves) {
            SetFlag<HardEvent::M_MTE1>(evL0);
        }

        if (t >= 4U) {
            CrossCoreWaitFlag(9);
        }

        FixpipeParamsV220 fx;
        fx.nSize = static_cast<uint16_t>(curN32);
        fx.mSize = static_cast<uint16_t>(curM);
        fx.srcStride = static_cast<uint16_t>(curM16);
        fx.dstStride = curN32;
        fx.quantPre = QuantMode_t::NoQuant;
        fx.reluEn = false;
        fx.ndNum = 1U;
        fx.unitFlag = 3U;
        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
            pRingGm[static_cast<uint64_t>(blkIdx) * AIC_RING_STRIDE + static_cast<uint64_t>(ringSlot) * SLOT_ELEMS], l0C, fx);
        if (t + 1U < totalWaves) {
            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
        }
        CrossCoreSetFlag<0x2, PIPE_FIX>(8);
    }

    const uint32_t pending = totalWaves < 4U ? totalWaves : 4U;
    for (uint32_t d = 0U; d < pending; ++d) {
        CrossCoreWaitFlag(9);
    }
}

__aicore__ __attribute__((noinline)) static void RunTallStreamAicFallback(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR pRingAddr,
    uint32_t blkIdx, uint32_t M, uint32_t K, uint32_t N, uint32_t KPAD,
    uint32_t USED_AIC, uint32_t fullWaves, uint32_t tailN, uint32_t tailN32, uint32_t totalWaves)
{
    using namespace AscendC;
    constexpr uint64_t SLOT_ELEMS = 28800ULL;
    constexpr uint64_t AIC_RING_STRIDE = 115328ULL;

    GlobalTensor<int8_t> x1Gm, x2Gm;
    GlobalTensor<int32_t> pRingGm;
    x1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1));
    x2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));
    pRingGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pRingAddr));

    uint32_t rStart = 0U, rSize = 0U;
    SplitFast((M + 15U) >> 4U, USED_AIC, blkIdx, rStart, rSize);
    const uint32_t mOff = rStart << 4U;
    const uint32_t curM = ((rSize << 4U) < (M - mOff)) ? (rSize << 4U) : (M - mOff);
    const uint32_t curM16 = (curM + 15U) & ~15U;
    uint32_t gPh = 0U, subPh = 0U;
    GetTallStreamPhase(blkIdx, fullWaves, false, gPh, subPh);
    const uint32_t blockUseM = curM16 >> 4U;
    const uint32_t kC0 = KPAD >> 5U;
    const uint32_t dstStepA = kC0 * 512U;

    LocalTensor<int8_t> l1A(TPosition::A1, 0U, 57344U);
    LocalTensor<int8_t> l0A(TPosition::A2, 0U, 57344U);
    LocalTensor<int8_t> l1B[4] = {
        LocalTensor<int8_t>(TPosition::B1, 65536U, 32768U),
        LocalTensor<int8_t>(TPosition::B1, 98304U, 32768U),
        LocalTensor<int8_t>(TPosition::B1, 131072U, 32768U),
        LocalTensor<int8_t>(TPosition::B1, 163840U, 32768U)
    };
    LocalTensor<int8_t> l0B[2] = {
        LocalTensor<int8_t>(TPosition::B2, 0U, 32768U),
        LocalTensor<int8_t>(TPosition::B2, 32768U, 32768U)
    };
    LocalTensor<int32_t> l0C(TPosition::CO1, 0U, 28672U);

    Nd2NzParams pA{1U, static_cast<uint16_t>(curM), static_cast<uint16_t>(K), 0U,
                   static_cast<uint16_t>(K), static_cast<uint16_t>(curM16), 1U, 0U};
    DataCopy(l1A, x1Gm[static_cast<uint64_t>(mOff) * K], pA);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);

    const uint32_t col0 = MapTallStreamColBlk(0U, fullWaves, gPh, subPh, false);
    {
        Nd2NzParams pB0{1U, static_cast<uint16_t>(K), 128U, 0U,
                        static_cast<uint16_t>(N), static_cast<uint16_t>(KPAD), 1U, 0U};
        DataCopy(l1B[0], x2Gm[col0 * 128U], pB0);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    }

    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
    LoadData2DParams pLA{0U, static_cast<uint8_t>(kC0), static_cast<uint16_t>(blockUseM), 0U, 0U, false, 0U};
    for (uint32_t mi = 0U; mi < blockUseM; ++mi) {
        LoadData(l0A[mi * dstStepA], l1A[mi * 512U], pLA);
    }
    {
        const uint32_t col1 = MapTallStreamColBlk(1U, fullWaves, gPh, subPh, false);
        Nd2NzParams pB1{1U, static_cast<uint16_t>(K), 128U, 0U,
                        static_cast<uint16_t>(N), static_cast<uint16_t>(KPAD), 1U, 0U};
        DataCopy(l1B[1], x2Gm[col1 * 128U], pB1);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
    }

    for (uint32_t t = 0U; t < totalWaves; ++t) {
        const uint32_t l1Slot = t & 3U;
        const uint32_t l0Slot = t & 1U;
        const event_t evL1 = static_cast<event_t>(l1Slot);
        const event_t evL0 = static_cast<event_t>(l0Slot);
        const uint32_t ringSlot = t & 3U;
        const uint32_t curN32 = (t < fullWaves) ? 128U : tailN32;
        const uint32_t nRepeat = curN32 >> 5U;
        const uint32_t dstKStep = (curN32 >> 4U) * 512U;

        WaitFlag<HardEvent::MTE2_MTE1>(evL1);
        if (t >= 2U) {
            WaitFlag<HardEvent::M_MTE1>(evL0);
        }
        LoadData2dTransposeParams pLB{0U, static_cast<uint8_t>(nRepeat), static_cast<uint16_t>(kC0), 1U, 0U, 0U};
        for (uint32_t kIdx = 0U; kIdx < kC0; ++kIdx) {
            LoadDataWithTranspose(l0B[l0Slot][kIdx * dstKStep], l1B[l1Slot][kIdx * 1024U], pLB);
        }
        SetFlag<HardEvent::MTE1_M>(evL0);
        if (t + 4U < totalWaves) {
            SetFlag<HardEvent::MTE1_MTE2>(evL1);
        }

        const uint32_t pf = t + 2U;
        if (pf < totalWaves) {
            const uint32_t pfSlot = pf & 3U;
            const event_t evPf = static_cast<event_t>(pfSlot);
            if (pf >= 4U) {
                WaitFlag<HardEvent::MTE1_MTE2>(evPf);
            }
            const uint32_t colPf = MapTallStreamColBlk(pf, fullWaves, gPh, subPh, false);
            const uint16_t pfN = static_cast<uint16_t>((pf < fullWaves) ? 128U : tailN);
            Nd2NzParams pB{1U, static_cast<uint16_t>(K), pfN, 0U,
                           static_cast<uint16_t>(N), static_cast<uint16_t>(KPAD), 1U, 0U};
            DataCopy(l1B[pfSlot], x2Gm[colPf * 128U], pB);
            SetFlag<HardEvent::MTE2_MTE1>(evPf);
        }

        WaitFlag<HardEvent::MTE1_M>(evL0);
        if (t > 0U) {
            WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        }
        MmadParams mm{static_cast<uint16_t>(curM), static_cast<uint16_t>(curN32),
                      static_cast<uint16_t>(KPAD), 3U, false, true};
        Mmad(l0C, l0A, l0B[l0Slot], mm);
        if (t + 2U < totalWaves) {
            SetFlag<HardEvent::M_MTE1>(evL0);
        }

        if (t >= 4U) {
            CrossCoreWaitFlag(9);
        }

        FixpipeParamsV220 fx;
        fx.nSize = static_cast<uint16_t>(curN32);
        fx.mSize = static_cast<uint16_t>(curM);
        fx.srcStride = static_cast<uint16_t>(curM16);
        fx.dstStride = curN32;
        fx.quantPre = QuantMode_t::NoQuant;
        fx.reluEn = false;
        fx.ndNum = 1U;
        fx.unitFlag = 3U;
        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
            pRingGm[static_cast<uint64_t>(blkIdx) * AIC_RING_STRIDE + static_cast<uint64_t>(ringSlot) * SLOT_ELEMS], l0C, fx);
        if (t + 1U < totalWaves) {
            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
        }
        CrossCoreSetFlag<0x2, PIPE_FIX>(8);
    }

    const uint32_t pending = totalWaves < 4U ? totalWaves : 4U;
    for (uint32_t d = 0U; d < pending; ++d) {
        CrossCoreWaitFlag(9);
    }
}

__aicore__ __attribute__((noinline)) static void RunTallStreamZeroOut(
    GM_ADDR y, GM_ADDR yScale, uint32_t M, uint32_t N, uint32_t aivNum, bool writeScale)
{
    using namespace AscendC;
    if ASCEND_IS_AIV {
        const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
        if (aivIdx < aivNum) {
            if (aivIdx == 0U && writeScale) {
                GlobalTensor<float> yScaleGm;
                yScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(yScale));
                LocalTensor<float> ubScalar(TPosition::VECCALC, 16384U, 128U);
                ubScalar.SetValue(0, 1.0f);
                SetFlag<HardEvent::S_MTE3>(0);
                WaitFlag<HardEvent::S_MTE3>(0);
                DataCopyPad(yScaleGm, ubScalar, {1U, static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U});
                SetFlag<HardEvent::MTE3_S>(0);
                WaitFlag<HardEvent::MTE3_S>(0);
            }
            uint64_t myStart = 0ULL, myCount = 0ULL;
            ComputeAligned1DRange(static_cast<uint64_t>(M) * N, aivIdx, aivNum, myStart, myCount);
            GlobalTensor<int8_t> yGm;
            yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y));
            LocalTensor<int32_t> ubZ32(TPosition::VECCALC, 0U, 2048U);
            LocalTensor<int8_t> ubZ8(TPosition::VECCALC, 0U, 8192U);
            Duplicate(ubZ32, 0, 2048U);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            uint64_t done = 0ULL;
            for (; done + 8192ULL <= myCount; done += 8192ULL) {
                DataCopy(yGm[myStart + done], ubZ8, 8192U);
            }
            const uint32_t rem = static_cast<uint32_t>(myCount - done);
            if (rem > 0U) {
                if ((rem & 31U) == 0U) {
                    DataCopy(yGm[myStart + done], ubZ8, rem);
                } else {
                    DataCopyPad(yGm[myStart + done], ubZ8, {1U, rem, 0U, 0U, 0U});
                }
            }
            SetFlag<HardEvent::MTE3_S>(0);
            WaitFlag<HardEvent::MTE3_S>(0);
            if (aivIdx == 0U && !writeScale) {
                FinishYScaleWait();
            }
        }
    }
}

__aicore__ __attribute__((noinline)) static void RunTallStreamPass2Exact(
    GM_ADDR uAddr, GM_ADDR y,
    uint64_t myUTileBase, uint32_t myR0, uint32_t myRows, uint32_t N,
    uint32_t fullWaves, uint32_t tailN32, uint32_t gPh, uint32_t subPh, bool useGrp4,
    uint32_t streamWaves, uint32_t uStride, float yScaleVal)
{
    using namespace AscendC;
    constexpr uint32_t R_BATCH = 16U;
    constexpr uint32_t B_ELEMS = 2048U;
    constexpr uint32_t ROW_BUF_MAX = R_BATCH * 2080U;
    constexpr uint32_t UB_TAIL_U = 74752U;
    const uint8_t dstRep = static_cast<uint8_t>(uStride >> 5U);
    const uint32_t streamWaveElems = myRows * 128U;
    const uint32_t nFullTail = fullWaves - streamWaves;
    const uint32_t nRowBatches = (myRows + R_BATCH - 1U) / R_BATCH;
    uint32_t uSlot = 0U;

    GlobalTensor<half> uTileGm;
    GlobalTensor<int8_t> yGm;
    uTileGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(uAddr));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y));

    LocalTensor<int8_t> ubRowI8[2] = {
        LocalTensor<int8_t>(TPosition::VECCALC, 0U, ROW_BUF_MAX),
        LocalTensor<int8_t>(TPosition::VECCALC, 33280U, ROW_BUF_MAX)
    };
    LocalTensor<int16_t> ubTail16(TPosition::VECCALC, UB_TAIL_U, 30464U);
    LocalTensor<half> ubU[2] = {
        LocalTensor<half>(TPosition::VECCALC, 135680U, B_ELEMS),
        LocalTensor<half>(TPosition::VECCALC, 140032U, B_ELEMS)
    };
    LocalTensor<float> ubT1(TPosition::VECCALC, 144384U, B_ELEMS);
    LocalTensor<float> ubZ(TPosition::VECCALC, 152832U, B_ELEMS);
    LocalTensor<float> ubYS(TPosition::VECCALC, 161280U, B_ELEMS);
    LocalTensor<half> ubH(TPosition::VECCALC, 169728U, B_ELEMS);

    Duplicate(ubYS, yScaleVal, B_ELEMS);
    PipeBarrier<PIPE_V>();

    for (uint32_t rb = 0U; rb < nRowBatches; ++rb) {
        const uint32_t yb = rb & 1U;
        const uint32_t r0 = rb * R_BATCH;
        const uint32_t remR = myRows - r0;
        const uint32_t bRows = (remR > R_BATCH) ? R_BATCH : remR;
        const uint32_t cnt = bRows * 128U;
        const uint64_t rbBase = myUTileBase + static_cast<uint64_t>(rb) * (2048ULL * streamWaves);

        WaitFlag<HardEvent::V_MTE2>(uSlot);
        DataCopy(ubU[uSlot], uTileGm[rbBase], cnt);
        SetFlag<HardEvent::MTE2_V>(uSlot);

        WaitFlag<HardEvent::MTE3_V>(yb);
        LocalTensor<int16_t> dstRow16 = ubRowI8[yb].ReinterpretCast<int16_t>();
        for (uint32_t tw = 0U; tw < nFullTail; ++tw) {
            const uint32_t colBlk = MapTallStreamColBlk(streamWaves + tw, fullWaves, gPh, subPh, useGrp4);
            const uint32_t src16 = (tw * streamWaveElems + r0 * 128U) >> 1U;
            const uint32_t dst16 = (colBlk * 128U) >> 1U;
            Adds<int16_t>(dstRow16[dst16], ubTail16[src16], static_cast<int16_t>(0),
                64ULL, static_cast<uint8_t>(bRows), {1U, 1U, dstRep, 4U});
        }
        if (tailN32 > 0U) {
            const uint32_t src16 = (nFullTail * streamWaveElems + r0 * tailN32) >> 1U;
            const uint32_t dst16 = (fullWaves * 128U) >> 1U;
            const uint64_t tailMask16 = static_cast<uint64_t>(tailN32 >> 1U);
            const uint8_t tailSrcRep = static_cast<uint8_t>(tailN32 >> 5U);
            Adds<int16_t>(dstRow16[dst16], ubTail16[src16], static_cast<int16_t>(0),
                tailMask16, static_cast<uint8_t>(bRows), {1U, 1U, dstRep, tailSrcRep});
        }
        PipeBarrier<PIPE_V>();

        for (uint32_t t = 0U; t < streamWaves; ++t) {
            if (t + 1U < streamWaves) {
                const uint32_t nSlot = uSlot ^ 1U;
                WaitFlag<HardEvent::V_MTE2>(nSlot);
                DataCopy(ubU[nSlot], uTileGm[rbBase + static_cast<uint64_t>(t + 1U) * cnt], cnt);
                SetFlag<HardEvent::MTE2_V>(nSlot);
            }

            WaitFlag<HardEvent::MTE2_V>(uSlot);
            Cast(ubT1, ubU[uSlot], RoundMode::CAST_NONE, cnt);
            SetFlag<HardEvent::V_MTE2>(uSlot);
            PipeBarrier<PIPE_V>();

            const float effScale = -yScaleVal;
            ComputeExactQuotient(ubZ, ubT1, ubYS, effScale, cnt);
            PipeBarrier<PIPE_V>();
            Cast(ubH, ubZ, RoundMode::CAST_ODD, cnt);
            PipeBarrier<PIPE_V>();
            const uint32_t colBlk = MapTallStreamColBlk(t, fullWaves, gPh, subPh, useGrp4);
            Cast<int8_t, half>(ubRowI8[yb][colBlk * 128U], ubH, RoundMode::CAST_RINT,
                128ULL, static_cast<uint8_t>(bRows), {1U, 1U, dstRep, 8U});
            PipeBarrier<PIPE_V>();
            uSlot ^= 1U;
        }

        SetFlag<HardEvent::V_MTE3>(yb);
        WaitFlag<HardEvent::V_MTE3>(yb);
        DataCopyPad(yGm[static_cast<uint64_t>(myR0 + r0) * N], ubRowI8[yb],
            {static_cast<uint16_t>(bRows), N, 0U, 0U, 0U});
        SetFlag<HardEvent::MTE3_V>(yb);
    }
}

__aicore__ __attribute__((noinline, aligned(64))) static void RunLargeTallStreamNN(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR x1Scale, GM_ADDR x2Scale,
    GM_ADDR y, GM_ADDR yScale, GM_ADDR workspace,
    const QmsArgs& tdIn)
{
    using namespace AscendC;

    const uint32_t M = tdIn.m;
    const uint32_t K = tdIn.k;
    const uint32_t N = tdIn.n;
    const uint32_t KPAD = tdIn.kPad;
    const uint32_t U_STRIDE = tdIn.nPad;

    const uint32_t USED_AIC = tdIn.usedAic;
    const uint32_t AIV_NUM = 2U * USED_AIC;
    const uint32_t STREAM_WAVES = tdIn.spillWaves;
    constexpr uint64_t SLOT_ELEMS = 28800ULL;
    constexpr uint64_t AIC_RING_STRIDE = 115328ULL;
    constexpr uint64_t WAVE_ELEMS_MAX = 14336ULL;

    const uint32_t fullWaves = N >> 7U;
    const uint32_t tailN = N & 127U;
    const uint32_t tailN32 = (tailN + 31U) & ~31U;
    const uint32_t totalWaves = fullWaves + (tailN32 > 0U ? 1U : 0U);

    uint32_t s1Bits = 0U, s2Bits = 0U;
    if (ReadScaleBitsCheckZero(x1Scale, x2Scale, s1Bits, s2Bits)) {
        RunTallStreamZeroOut(y, yScale, M, N, AIV_NUM, true);
        return;
    }

    GM_ADDR baseWs = GetRawWorkspace(workspace);
    GM_ADDR pRingAddr = baseWs + GetPOffsetBytes(tdIn);
    GM_ADDR uAddr = baseWs + GetUOffsetBytes(tdIn);
    GM_ADDR amaxAddr = baseWs + GetAmaxOffsetBytes(tdIn);

    const bool useGrp4 = (fullWaves >= 4U) && ((fullWaves & 3U) == 0U) && (512U * KPAD <= 131072U);

    if ASCEND_IS_AIC {
        const uint32_t blkIdx = static_cast<uint32_t>(GetBlockIdx());
        if (blkIdx >= USED_AIC) {
            return;
        }
        if (useGrp4) {
            RunTallStreamAicGrp4(x1, x2, pRingAddr, blkIdx, M, K, N, KPAD, USED_AIC, fullWaves, tailN, tailN32, totalWaves);
        } else {
            RunTallStreamAicFallback(x1, x2, pRingAddr, blkIdx, M, K, N, KPAD, USED_AIC, fullWaves, tailN, tailN32, totalWaves);
        }
        return;
    }

    if ASCEND_IS_AIV {
        const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
        if (aivIdx >= AIV_NUM) {
            return;
        }
        const float mergedScale = MergedScaleFromBits(s1Bits, s2Bits);
        const uint32_t aicIdx = aivIdx >> 1U;
        const uint32_t subIdx = aivIdx & 1U;
        uint32_t rStart = 0U, rSize = 0U;
        SplitFast((M + 15U) >> 4U, USED_AIC, aicIdx, rStart, rSize);
        const uint32_t mOff = rStart << 4U;
        const uint32_t curM = ((rSize << 4U) < (M - mOff)) ? (rSize << 4U) : (M - mOff);
        const uint32_t curM16 = (curM + 15U) & ~15U, halfM = curM16 / 2U;
        uint32_t gPh = 0U, subPh = 0U;
        GetTallStreamPhase(aicIdx, fullWaves, useGrp4, gPh, subPh);
        const uint32_t myRLocal = (subIdx == 0U) ? 0U : halfM;
        const uint32_t myR0 = mOff + myRLocal;
        const uint32_t myRows = (subIdx == 0U) ? halfM : (curM - halfM);
        const uint32_t streamWaveElems = myRows * 128U;
        const uint64_t myUTileBase = static_cast<uint64_t>(aivIdx) * (static_cast<uint64_t>(STREAM_WAVES) * WAVE_ELEMS_MAX + 256ULL);

        GlobalTensor<int32_t> pRingGm;
        GlobalTensor<half> uTileGm;
        GlobalTensor<int8_t> yGm;
        pRingGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pRingAddr));
        uTileGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(uAddr));
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y));

        constexpr uint32_t W_CHUNK = 3328U;
        constexpr uint32_t UB_SCA = 68096U;
        constexpr uint32_t UB_TMP = 68608U;
        constexpr uint32_t UB_TAIL_U = 74752U;
        LocalTensor<half> ubTailU(TPosition::VECCALC, UB_TAIL_U, 60928U);
        float globalMax = 0.0f;

        {
            constexpr uint32_t S_ROWS = 52U;
            constexpr uint32_t S_CHUNK = 6656U;
            const uint32_t nSChunks = (myRows <= S_ROWS) ? 1U : ((myRows <= 2U * S_ROWS) ? 2U : 3U);
            const uint32_t firstSRows = (myRows > S_ROWS) ? S_ROWS : myRows;

            LocalTensor<int32_t> ubSP[2] = {
                LocalTensor<int32_t>(TPosition::VECCALC, 256U, S_CHUNK),
                LocalTensor<int32_t>(TPosition::VECCALC, 27136U, S_CHUNK)
            };
            LocalTensor<float> ubST1(TPosition::VECCALC, 54016U, S_CHUNK);
            LocalTensor<float> ubST2(TPosition::VECCALC, 80896U, S_CHUNK);
            LocalTensor<float> ubSZ(TPosition::VECCALC, 107776U, S_CHUNK >> 1U);
            LocalTensor<half> ubAccS(TPosition::VECCALC, 121344U, S_CHUNK);
            LocalTensor<float> ubSOne(TPosition::VECCALC, 134656U, 64U);
            LocalTensor<half> ubWaveU[2] = {
                LocalTensor<half>(TPosition::VECCALC, 136704U, WAVE_ELEMS_MAX),
                LocalTensor<half>(TPosition::VECCALC, 166400U, WAVE_ELEMS_MAX)
            };
            LocalTensor<half> ubSHPre = ubST2.ReinterpretCast<half>();
            LocalTensor<half> ubSHPost = ubST1.ReinterpretCast<half>();

            Duplicate(ubSOne, 1.0f, 64U);
            Duplicate(ubAccS, static_cast<half>(0.0f), S_CHUNK);
            PipeBarrier<PIPE_V>();
            SetFullVecMask();

            SetFlag<HardEvent::V_MTE2>(0);
            SetFlag<HardEvent::V_MTE2>(1);
            SetFlag<HardEvent::MTE3_V>(0);
            SetFlag<HardEvent::MTE3_V>(1);
            uint32_t buf = 0U;

            {
                const uint64_t slotBase0 = static_cast<uint64_t>(aicIdx) * AIC_RING_STRIDE +
                                           static_cast<uint64_t>(myRLocal) * 128ULL;
                CrossCoreWaitFlag(8);
                WaitFlag<HardEvent::V_MTE2>(0);
                DataCopy(ubSP[0], pRingGm[slotBase0], firstSRows * 128U);
                SetFlag<HardEvent::MTE2_V>(0);
                if (nSChunks == 1U) {
                    CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
                }
            }

            for (uint32_t t = 0U; t < STREAM_WAVES; ++t) {
                const uint32_t wBuf = t & 1U;
                const uint32_t slot = t & 3U;
                const uint64_t slotBase = static_cast<uint64_t>(aicIdx) * AIC_RING_STRIDE +
                                          static_cast<uint64_t>(slot) * SLOT_ELEMS +
                                          static_cast<uint64_t>(myRLocal) * 128ULL;

                for (uint32_t cid = 0U; cid < nSChunks; ++cid) {
                    const uint32_t rOff = cid * S_ROWS;
                    const uint32_t remRows = myRows - rOff;
                    const uint32_t bRows = (remRows > S_ROWS) ? S_ROWS : remRows;
                    const uint32_t cnt = bRows * 128U;
                    const uint32_t nextSlot = buf ^ 1U;

                    if (cid + 1U < nSChunks) {
                        const uint32_t nextROff = (cid + 1U) * S_ROWS;
                        const uint32_t nextRem = myRows - nextROff;
                        const uint32_t nextRows = (nextRem > S_ROWS) ? S_ROWS : nextRem;
                        WaitFlag<HardEvent::V_MTE2>(nextSlot);
                        DataCopy(ubSP[nextSlot],
                            pRingGm[slotBase + static_cast<uint64_t>(nextROff) * 128ULL],
                            nextRows * 128U);
                        SetFlag<HardEvent::MTE2_V>(nextSlot);
                        if (cid + 2U == nSChunks) {
                            CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
                        }
                    } else if ((t >= 1U || cid > 0U) && (t + 1U < STREAM_WAVES)) {
                        const uint64_t nextBase = static_cast<uint64_t>(aicIdx) * AIC_RING_STRIDE +
                                                  static_cast<uint64_t>((t + 1U) & 3U) * SLOT_ELEMS +
                                                  static_cast<uint64_t>(myRLocal) * 128ULL;
                        CrossCoreWaitFlag(8);
                        WaitFlag<HardEvent::V_MTE2>(nextSlot);
                        DataCopy(ubSP[nextSlot], pRingGm[nextBase], firstSRows * 128U);
                        SetFlag<HardEvent::MTE2_V>(nextSlot);
                        if (nSChunks == 1U) {
                            CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
                        }
                    }

                    WaitFlag<HardEvent::MTE2_V>(buf);
                    RawCastI32ToF32NoMask(ubST1, ubSP[buf], cnt);
                    SetFlag<HardEvent::V_MTE2>(buf);
                    RawFastBar32(cnt);

                    TallPreRawOopPP(ubST1, ubST2, ubSZ, ubSHPre, mergedScale, cnt, 54016U, 107776U, 80896U);

                    if (t == 0U && cid == 0U && (nSChunks == 1U) && (t + 1U < STREAM_WAVES)) {
                        const uint64_t nextBase = static_cast<uint64_t>(aicIdx) * AIC_RING_STRIDE +
                                                  SLOT_ELEMS +
                                                  static_cast<uint64_t>(myRLocal) * 128ULL;
                        CrossCoreWaitFlag(8);
                        WaitFlag<HardEvent::V_MTE2>(nextSlot);
                        DataCopy(ubSP[nextSlot], pRingGm[nextBase], firstSRows * 128U);
                        SetFlag<HardEvent::MTE2_V>(nextSlot);
                        CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
                    }

                    if (cid == 0U) {
                        WaitFlag<HardEvent::MTE3_V>(wBuf);
                    }
                    LocalTensor<half> targetU = ubWaveU[wBuf][rOff * 128U];
                    TallPostRawOne64(ubST1, ubST2, ubSZ, ubSOne, ubSHPost, targetU, cnt,
                        54016U, 80896U, 107776U, 134656U, 54016U, (wBuf ? 166400U : 136704U) + rOff * 256U);
                    if (cid + 1U == nSChunks) {
                        SetFlag<HardEvent::V_MTE3>(wBuf);
                    }
                    RawAbsMaxF16NoMask(ubAccS, ubSHPre, targetU, cnt);
                    buf = nextSlot;
                }

                WaitFlag<HardEvent::V_MTE3>(wBuf);
                const uint16_t fullRB = static_cast<uint16_t>(myRows >> 4U);
                const uint32_t tailRows = myRows & 15U;
                if (fullRB > 0U) {
                    DataCopy(uTileGm[myUTileBase + static_cast<uint64_t>(t) * 2048ULL], ubWaveU[wBuf],
                        {fullRB, 128U, 0U, static_cast<uint16_t>((STREAM_WAVES - 1U) * 128U)});
                }
                if (tailRows > 0U) {
                    DataCopy(uTileGm[myUTileBase + static_cast<uint64_t>(fullRB) * (2048ULL * STREAM_WAVES) +
                                     static_cast<uint64_t>(t) * tailRows * 128ULL],
                        ubWaveU[wBuf][static_cast<uint32_t>(fullRB) * 2048U], tailRows * 128U);
                }
                SetFlag<HardEvent::MTE3_V>(wBuf);
            }

            WaitFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(1);
            PipeBarrier<PIPE_V>();

            LocalTensor<int32_t> ubP[2] = {
                LocalTensor<int32_t>(TPosition::VECCALC, 256U, W_CHUNK),
                LocalTensor<int32_t>(TPosition::VECCALC, 13568U, W_CHUNK)
            };
            LocalTensor<float> ubT1(TPosition::VECCALC, 27136U, W_CHUNK);
            LocalTensor<float> ubT2(TPosition::VECCALC, 40704U, W_CHUNK);
            LocalTensor<float> ubZ(TPosition::VECCALC, 54016U, W_CHUNK >> 1U);
            LocalTensor<half> ubHPre = ubT2.ReinterpretCast<half>();
            LocalTensor<half> ubHPost = ubT1.ReinterpretCast<half>();
            LocalTensor<half> ubAccMaxH(TPosition::VECCALC, 60928U, W_CHUNK);
            LocalTensor<float> ubOne(TPosition::VECCALC, 67840U, 64U);
            LocalTensor<float> ubTmp(TPosition::VECCALC, UB_TMP, 128U);

            Max(ubAccMaxH, ubAccS[0], ubAccS[3328], 3328U);
            Duplicate(ubOne, 1.0f, 64U);
            PipeBarrier<PIPE_V>();
            SetFullVecMask();

            SetFlag<HardEvent::V_MTE2>(0);
            SetFlag<HardEvent::V_MTE2>(1);
            buf = 0U;

            {
                const uint32_t curN32_0 = (STREAM_WAVES < fullWaves) ? 128U : tailN32;
                const uint32_t rpc0 = (curN32_0 == 128U) ? 26U : ((curN32_0 == 96U) ? 34U : ((curN32_0 == 64U) ? 52U : 104U));
                const uint32_t fr0 = (myRows > rpc0) ? rpc0 : myRows;
                const uint64_t sb0 = static_cast<uint64_t>(aicIdx) * AIC_RING_STRIDE +
                                     static_cast<uint64_t>(STREAM_WAVES & 3U) * SLOT_ELEMS +
                                     static_cast<uint64_t>(myRLocal) * curN32_0;
                CrossCoreWaitFlag(8);
                WaitFlag<HardEvent::V_MTE2>(0);
                DataCopy(ubP[0], pRingGm[sb0], fr0 * curN32_0);
                SetFlag<HardEvent::MTE2_V>(0);
                if (myRows <= rpc0) {
                    CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
                }
            }
            WaitFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(1);

            const uint32_t fullRowsPerChunk = W_CHUNK / 128U;
            const uint32_t tailRowsPerChunk = tailN32 ? W_CHUNK / tailN32 : fullRowsPerChunk;
            const uint32_t fullChunkCount = (myRows + fullRowsPerChunk - 1U) / fullRowsPerChunk;
            const uint32_t tailChunkCount = (myRows + tailRowsPerChunk - 1U) / tailRowsPerChunk;
            uint32_t uRunningOff = 0U;
            for (uint32_t t = STREAM_WAVES; t < totalWaves; ++t) {
                const uint32_t slot = t & 3U;
                const uint32_t curN32 = (t < fullWaves) ? 128U : tailN32;
                const uint32_t rowsPerChunk = t < fullWaves ? fullRowsPerChunk : tailRowsPerChunk;
                const uint32_t nChunks = t < fullWaves ? fullChunkCount : tailChunkCount;
                const uint32_t uBase = uRunningOff;
                uRunningOff += myRows * curN32;
                const uint64_t slotBase = static_cast<uint64_t>(aicIdx) * AIC_RING_STRIDE +
                                          static_cast<uint64_t>(slot) * SLOT_ELEMS +
                                          static_cast<uint64_t>(myRLocal) * curN32;

                for (uint32_t cid = 0U; cid < nChunks; ++cid) {
                    const uint32_t rOff = cid * rowsPerChunk;
                    const uint32_t remRows = myRows - rOff;
                    const uint16_t bRows = static_cast<uint16_t>((remRows > rowsPerChunk) ? rowsPerChunk : remRows);
                    const uint32_t cnt = static_cast<uint32_t>(bRows) * curN32;
                    const uint32_t nextSlot = buf ^ 1U;

                    if (cid + 1U < nChunks) {
                        const uint32_t nextROff = (cid + 1U) * rowsPerChunk;
                        const uint32_t nextRem = myRows - nextROff;
                        const uint32_t nextRows = (nextRem > rowsPerChunk) ? rowsPerChunk : nextRem;
                        WaitFlag<HardEvent::V_MTE2>(nextSlot);
                        DataCopy(ubP[nextSlot],
                            pRingGm[slotBase + static_cast<uint64_t>(nextROff) * curN32],
                            nextRows * curN32);
                        SetFlag<HardEvent::MTE2_V>(nextSlot);
                        if (cid + 2U == nChunks) {
                            CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
                        }
                    } else if (t + 1U < totalWaves) {
                        const uint32_t nxtN32 = ((t + 1U) < fullWaves) ? 128U : tailN32;
                        const uint32_t nxtRpc = t + 1U < fullWaves ? fullRowsPerChunk : tailRowsPerChunk;
                        const uint32_t nxtFr = (myRows > nxtRpc) ? nxtRpc : myRows;
                        const uint64_t nxtSb = static_cast<uint64_t>(aicIdx) * AIC_RING_STRIDE +
                                               static_cast<uint64_t>((t + 1U) & 3U) * SLOT_ELEMS +
                                               static_cast<uint64_t>(myRLocal) * nxtN32;
                        CrossCoreWaitFlag(8);
                        WaitFlag<HardEvent::V_MTE2>(nextSlot);
                        DataCopy(ubP[nextSlot], pRingGm[nxtSb], nxtFr * nxtN32);
                        SetFlag<HardEvent::MTE2_V>(nextSlot);
                        if (myRows <= nxtRpc) {
                            CrossCoreSetFlag<0x2, PIPE_MTE2>(9);
                        }
                    }

                    WaitFlag<HardEvent::MTE2_V>(buf);
                    RawCastI32ToF32NoMask(ubT1, ubP[buf], cnt);
                    SetFlag<HardEvent::V_MTE2>(buf);
                    RawFastBar32(cnt);

                    TallPreRawOopPP(ubT1, ubT2, ubZ, ubHPre, mergedScale, cnt, 27136U, 54016U, 40704U);

                    LocalTensor<half> targetU = ubTailU[uBase + rOff * curN32];
                    TallPostRawOne64(ubT1, ubT2, ubZ, ubOne, ubHPost, targetU, cnt,
                        27136U, 40704U, 54016U, 67840U, 27136U, UB_TAIL_U + (uBase + rOff * curN32) * 2U);
                    RawAbsMaxF16NoMask(ubAccMaxH, ubHPre, targetU, cnt);
                    buf = nextSlot;
                }
            }
            PipeBarrier<PIPE_V>();

            WaitFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(1);

            const uint32_t tailColsPad0 = U_STRIDE - STREAM_WAVES * 128U;
            const uint32_t totalTailElems0 = myRows * tailColsPad0;
            const uint32_t firstQ = (totalTailElems0 > 4096U) ? 4096U : totalTailElems0;
            const uint32_t castQ = ((firstQ & 127U) == 0U) ? firstQ : 0U;
            LocalTensor<float> ubQT1Pre(TPosition::VECCALC, 16640U, 4096U);

            LocalTensor<half> ubTmpH = ubTmp.ReinterpretCast<half>();
            WholeReduceMax<half>(ubTmpH, ubAccMaxH, 128, 26, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            PipeBarrier<PIPE_V>();
            uint64_t hm26[2] = {(1ULL << 26U) - 1ULL, 0ULL};
            WholeReduceMax<half>(ubTmpH, ubTmpH, hm26, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            globalMax = MergeHalfMaxOverlapCast(amaxAddr, ubTmpH, aivIdx, AIV_NUM, ubP[0], ubQT1Pre, ubTailU[0U], castQ);
        }

        float yScaleVal = 1.0f, invScaleAdj = 1.0f;
        bool useMulQuant = false;
        {
            LocalTensor<float> ubScalar(TPosition::VECCALC, UB_SCA, 128U);
            ComputeFastQuantParams(globalMax, yScaleVal, invScaleAdj, useMulQuant);
            if (aivIdx == 0U) {
                WriteYScaleNoWait(yScale, yScaleVal, ubScalar);
            }
        }

        if (globalMax == 0.0f) {
            RunTallStreamZeroOut(y, yScale, M, N, AIV_NUM, false);
            return;
        }

        const uint32_t tailColsPad = U_STRIDE - STREAM_WAVES * 128U;
        const uint32_t totalTailElems = myRows * tailColsPad;
        constexpr uint32_t R_BATCH = 16U;
        constexpr uint32_t B2_ELEMS = 4096U;
        bool prefetchedU0 = false;
        {
            SetFullVecMask();
            if (!useMulQuant) {
                RunTallStreamQuantTailExact(totalTailElems, yScaleVal);
            } else {
                constexpr uint32_t Q_CHUNK = 4096U;
                LocalTensor<float> ubQT1(TPosition::VECCALC, 16640U, Q_CHUNK);
                LocalTensor<float> ubQZ(TPosition::VECCALC, 33280U, Q_CHUNK);
                LocalTensor<half> ubQH(TPosition::VECCALC, 49920U, Q_CHUNK);
                LocalTensor<int8_t> ubTailI8High(TPosition::VECCALC, UB_TAIL_U, 60928U);
                LocalTensor<half> ubU2Pre0(TPosition::VECCALC, 135936U, B2_ELEMS);
                const uint32_t bRows0 = (myRows > R_BATCH) ? R_BATCH : myRows;
                for (uint32_t done = 0U; done < totalTailElems; done += Q_CHUNK) {
                    if (!prefetchedU0 && done >= 36864U) {
                        SetFlag<HardEvent::V_MTE2>(0);
                        WaitFlag<HardEvent::V_MTE2>(0);
                        DataCopy(ubU2Pre0, uTileGm[myUTileBase], bRows0 * 256U);
                        SetFlag<HardEvent::MTE2_V>(0);
                        prefetchedU0 = true;
                    }
                    const uint32_t cnt = (totalTailElems - done > Q_CHUNK) ? Q_CHUNK : (totalTailElems - done);
                    if (done == 0U && ((cnt & 127U) == 0U)) {
                        QuantizeMulFromF32Raw(ubTailI8High[0U], ubQT1, ubQZ, ubQH, invScaleAdj, cnt);
                    } else {
                        QuantizeMulFromF16Raw(ubTailI8High[done], ubTailU[done], ubQT1, ubQZ, ubQH, invScaleAdj, cnt);
                    }
                }
                PipeBarrier<PIPE_V>();
            }
        }

        {
            constexpr uint32_t ROW_BUF_MAX = R_BATCH * 2080U;
            const uint8_t dstRep = static_cast<uint8_t>(U_STRIDE >> 5U);
            const uint32_t nFullTail = fullWaves - STREAM_WAVES;

            LocalTensor<int8_t> ubRowI8[2] = {
                LocalTensor<int8_t>(TPosition::VECCALC, 0U, ROW_BUF_MAX),
                LocalTensor<int8_t>(TPosition::VECCALC, 33280U, ROW_BUF_MAX)
            };
            LocalTensor<int16_t> ubTail16(TPosition::VECCALC, UB_TAIL_U, 30464U);

            const uint32_t nRowBatches = (myRows + R_BATCH - 1U) / R_BATCH;
            if (!prefetchedU0) {
                SetFlag<HardEvent::V_MTE2>(0);
            }
            SetFlag<HardEvent::V_MTE2>(1);
            SetFlag<HardEvent::MTE3_V>(0);
            SetFlag<HardEvent::MTE3_V>(1);
            uint32_t uSlot = 0U;

            if (useMulQuant) {
                LocalTensor<half> ubU2[2] = {
                    LocalTensor<half>(TPosition::VECCALC, 135936U, B2_ELEMS),
                    LocalTensor<half>(TPosition::VECCALC, 144128U, B2_ELEMS)
                };
                LocalTensor<float> ubT1_2(TPosition::VECCALC, 152576U, B2_ELEMS);
                LocalTensor<float> ubZ_2(TPosition::VECCALC, 169216U, B2_ELEMS);
                LocalTensor<half> ubH_2(TPosition::VECCALC, 186368U, B2_ELEMS);

                if (!prefetchedU0) {
                    const uint32_t bRows0 = (myRows > R_BATCH) ? R_BATCH : myRows;
                    WaitFlag<HardEvent::V_MTE2>(0);
                    DataCopy(ubU2[0], uTileGm[myUTileBase], bRows0 * 256U);
                    SetFlag<HardEvent::MTE2_V>(0);
                }

                uint32_t colMap[16];
                for (uint32_t s = 0U; s < fullWaves; ++s) {
                    colMap[s] = MapTallStreamColBlk(s, fullWaves, gPh, subPh, useGrp4);
                }

                for (uint32_t rb = 0U; rb < nRowBatches; ++rb) {
                    const uint32_t yb = rb & 1U;
                    const uint32_t r0 = rb * R_BATCH;
                    const uint32_t remR = myRows - r0;
                    const uint32_t bRows = (remR > R_BATCH) ? R_BATCH : remR;
                    const uint32_t bCnt = bRows * 128U;
                    const uint32_t cnt2 = bCnt << 1U;
                    const uint64_t rbBase = myUTileBase + static_cast<uint64_t>(rb) * (2048ULL * STREAM_WAVES);

                    WaitFlag<HardEvent::MTE3_V>(yb);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
                    {
                        __ubuf__ int16_t* dstRow16Ptr = reinterpret_cast<__ubuf__ int16_t*>(ubRowI8[yb].GetPhyAddr());
                        __ubuf__ int16_t* srcTail16Ptr = reinterpret_cast<__ubuf__ int16_t*>(ubTail16.GetPhyAddr());
                        set_vector_mask(0ULL, ~0ULL);
                        for (uint32_t tw = 0U; tw < nFullTail; ++tw) {
                            const uint32_t src16 = (tw * streamWaveElems + r0 * 128U) >> 1U;
                            const uint32_t dst16 = colMap[STREAM_WAVES + tw] << 6U;
                            vor(dstRow16Ptr + dst16, srcTail16Ptr + src16, srcTail16Ptr + src16,
                                static_cast<uint8_t>(bRows), 1U, 1U, 1U, dstRep, 4U, 4U);
                        }
                        if (tailN32 > 0U) {
                            const uint32_t src16 = (nFullTail * streamWaveElems + r0 * tailN32) >> 1U;
                            const uint32_t dst16 = fullWaves << 6U;
                            const uint32_t tailMask16 = tailN32 >> 1U;
                            const uint8_t tailSrcRep = static_cast<uint8_t>(tailN32 >> 5U);
                            set_vector_mask(0ULL, (tailMask16 >= 64U) ? ~0ULL : ((1ULL << tailMask16) - 1ULL));
                            vor(dstRow16Ptr + dst16, srcTail16Ptr + src16, srcTail16Ptr + src16,
                                static_cast<uint8_t>(bRows), 1U, 1U, 1U, dstRep, tailSrcRep, tailSrcRep);
                        }
                        SetFullVecMask();
                    }
#else
                    LocalTensor<int16_t> dstRow16 = ubRowI8[yb].ReinterpretCast<int16_t>();
                    for (uint32_t tw = 0U; tw < nFullTail; ++tw) {
                        const uint32_t src16 = (tw * streamWaveElems + r0 * 128U) >> 1U;
                        const uint32_t dst16 = colMap[STREAM_WAVES + tw] << 6U;
                        Adds<int16_t>(dstRow16[dst16], ubTail16[src16], static_cast<int16_t>(0),
                            64ULL, static_cast<uint8_t>(bRows), {1U, 1U, dstRep, 4U});
                    }
                    if (tailN32 > 0U) {
                        const uint32_t src16 = (nFullTail * streamWaveElems + r0 * tailN32) >> 1U;
                        const uint32_t dst16 = fullWaves << 6U;
                        const uint64_t tailMask16 = static_cast<uint64_t>(tailN32 >> 1U);
                        const uint8_t tailSrcRep = static_cast<uint8_t>(tailN32 >> 5U);
                        Adds<int16_t>(dstRow16[dst16], ubTail16[src16], static_cast<int16_t>(0),
                            tailMask16, static_cast<uint8_t>(bRows), {1U, 1U, dstRep, tailSrcRep});
                    }
                    PipeBarrier<PIPE_V>();
                    SetFullVecMask();
#endif

                    for (uint32_t g = 0U; g < STREAM_WAVES / 2U; ++g) {
                        const uint32_t nSlot = uSlot ^ 1U;
                        if (g + 1U < STREAM_WAVES / 2U) {
                            WaitFlag<HardEvent::V_MTE2>(nSlot);
                            DataCopy(ubU2[nSlot], uTileGm[rbBase + static_cast<uint64_t>(g + 1U) * cnt2], cnt2);
                            SetFlag<HardEvent::MTE2_V>(nSlot);
                        } else if (rb + 1U < nRowBatches) {
                            const uint32_t nxtRem = myRows - (rb + 1U) * R_BATCH;
                            const uint32_t nxtRows = (nxtRem > R_BATCH) ? R_BATCH : nxtRem;
                            const uint64_t nxtBase = myUTileBase + static_cast<uint64_t>(rb + 1U) * (2048ULL * STREAM_WAVES);
                            WaitFlag<HardEvent::V_MTE2>(nSlot);
                            DataCopy(ubU2[nSlot], uTileGm[nxtBase], nxtRows * 256U);
                            SetFlag<HardEvent::MTE2_V>(nSlot);
                        }

                        WaitFlag<HardEvent::MTE2_V>(uSlot);
                        const float effInv = -invScaleAdj;
                        const uint32_t col0 = colMap[g << 1U];
                        const uint32_t col1 = colMap[(g << 1U) + 1U];
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
                        {
                            const uint8_t rep64 = static_cast<uint8_t>(cnt2 >> 6U);
                            __ubuf__ half* uPtr = reinterpret_cast<__ubuf__ half*>(ubU2[uSlot].GetPhyAddr());
                            __ubuf__ float* t1Ptr = reinterpret_cast<__ubuf__ float*>(ubT1_2.GetPhyAddr());
                            __ubuf__ float* zPtr = reinterpret_cast<__ubuf__ float*>(ubZ_2.GetPhyAddr());
                            __ubuf__ half* hPtr = reinterpret_cast<__ubuf__ half*>(ubH_2.GetPhyAddr());
                            vconv_f162f32(t1Ptr, uPtr, rep64, 1U, 1U, 8U, 4U);
                            SetFlag<HardEvent::V_MTE2>(uSlot);
                            RawFastBar32(cnt2);
                            vmuls(zPtr, t1Ptr, static_cast<float>(effInv), rep64, 1U, 1U, 8U, 8U);
                            RawFastBar32(cnt2);
                            vconv_f322f16o(hPtr, zPtr, rep64, 1U, 1U, 4U, 8U);
                            RawFastBar32(cnt2);
                            vconv_f162s8r(reinterpret_cast<__ubuf__ int8_t*>(ubRowI8[yb][col0 * 128U].GetPhyAddr()),
                                          hPtr, static_cast<uint8_t>(bRows), 1U, 1U, dstRep, 8U);
                            vconv_f162s8r(reinterpret_cast<__ubuf__ int8_t*>(ubRowI8[yb][col1 * 128U].GetPhyAddr()),
                                          hPtr + bCnt, static_cast<uint8_t>(bRows), 1U, 1U, dstRep, 8U);
                        }
#else
                        Cast(ubT1_2, ubU2[uSlot], RoundMode::CAST_NONE, cnt2);
                        SetFlag<HardEvent::V_MTE2>(uSlot);
                        PipeBarrier<PIPE_V>();

                        Muls(ubZ_2, ubT1_2, effInv, cnt2);
                        PipeBarrier<PIPE_V>();
                        Cast(ubH_2, ubZ_2, RoundMode::CAST_ODD, cnt2);
                        PipeBarrier<PIPE_V>();

                        Cast<int8_t, half>(ubRowI8[yb][col0 * 128U], ubH_2[0U], RoundMode::CAST_RINT,
                            128ULL, static_cast<uint8_t>(bRows), {1U, 1U, dstRep, 8U});
                        Cast<int8_t, half>(ubRowI8[yb][col1 * 128U], ubH_2[bCnt], RoundMode::CAST_RINT,
                            128ULL, static_cast<uint8_t>(bRows), {1U, 1U, dstRep, 8U});
                        PipeBarrier<PIPE_V>();
#endif
                        uSlot ^= 1U;
                    }

                    SetFlag<HardEvent::V_MTE3>(yb);
                    WaitFlag<HardEvent::V_MTE3>(yb);
                    DataCopyPad(yGm[static_cast<uint64_t>(myR0 + r0) * N], ubRowI8[yb],
                        {static_cast<uint16_t>(bRows), N, 0U, 0U, 0U});
                    SetFlag<HardEvent::MTE3_V>(yb);
                }
            } else {
                RunTallStreamPass2Exact(
                    uAddr, y,
                    myUTileBase, myR0, myRows, N,
                    fullWaves, tailN32, gPh, subPh, useGrp4,
                    STREAM_WAVES, U_STRIDE, yScaleVal);
            }
            if (aivIdx == 0U) {
                FinishYScaleWait();
            }
            WaitFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(1);
            WaitFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(1);
        }
    }
}

}

#endif
