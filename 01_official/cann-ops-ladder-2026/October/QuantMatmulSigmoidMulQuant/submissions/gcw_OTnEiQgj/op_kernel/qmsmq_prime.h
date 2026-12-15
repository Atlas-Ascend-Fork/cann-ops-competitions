#ifndef QMSMQ_PRIME_H
#define QMSMQ_PRIME_H

#include "quant_matmul_sigmoid_mul_quant.h"

namespace NsQuantMatmulSigmoidMulQuant {

__aicore__ inline void LoadNnPanel(const GlobalTensor<int8_t>& a, const GlobalTensor<int8_t>& b,
    uint32_t mOff, uint32_t nOff, uint32_t m, uint32_t m16, uint32_t n,
    uint32_t k, uint32_t matrixN, uint32_t panelK, uint32_t panel, uint32_t slot)
{
    const uint32_t off = panel * panelK;
    const uint16_t depth = static_cast<uint16_t>((k-off < panelK) ? k-off : panelK);
    const uint16_t padded = static_cast<uint16_t>((depth+31U) & ~31U);
    LocalTensor<int8_t> aL1(TPosition::A1, slot * 65536U, 32768U);
    LocalTensor<int8_t> bL1(TPosition::B1, slot * 65536U + 32768U, 32768U);
    DataCopy(aL1, a[uint64_t(mOff)*k + off], Nd2NzParams{1U, static_cast<uint16_t>(m), depth, 0U,
        static_cast<uint16_t>(k), static_cast<uint16_t>(m16), 1U, 0U});
    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(slot));
    DataCopy(bL1, b[uint64_t(off)*matrixN + nOff], Nd2NzParams{1U, depth, static_cast<uint16_t>(n), 0U,
        static_cast<uint16_t>(matrixN), padded, 1U, 0U});
    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(slot + 2U));
}

__aicore__ __attribute__((noinline)) static void Rm2ZeroAiv(
    GM_ADDR y, GM_ADDR yScale, uint32_t M, uint32_t N, uint32_t aivNum, bool writeScale)
{
    if ASCEND_IS_AIV {
        const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
        if (aivIdx < aivNum) {
            if (aivIdx == 0U && writeScale) {
                LocalTensor<float> ubScalar(TPosition::VECCALC, 16384U, 128U);
                WriteYScaleNoWait(yScale, 1.0f, ubScalar);
            }
            uint64_t myStart = 0ULL, myCount = 0ULL;
            ComputeAligned1DRange(static_cast<uint64_t>(M) * N, aivIdx, aivNum, myStart, myCount);
            GlobalTensor<int8_t> yGm;
            yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y));
            LocalTensor<int32_t> ubZ(TPosition::VECCALC, 0U, 1280U);
            LocalTensor<int8_t> ubI8(TPosition::VECCALC, 0U, 5120U);
            Duplicate(ubZ, 0, 1280U);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            for (uint64_t done = 0ULL; done < myCount; done += 4096ULL) {
                const uint32_t cnt = (myCount - done > 4096ULL) ? 4096U : static_cast<uint32_t>(myCount - done);
                DataCopyPad(yGm[myStart + done], ubI8, {1U, cnt, 0U, 0U, 0U});
            }
            SetFlag<HardEvent::MTE3_S>(0);
            WaitFlag<HardEvent::MTE3_S>(0);
            if (aivIdx == 0U) {
                FinishYScaleWait();
            }
        }
    }
}

__aicore__ __attribute__((noinline)) static void Rm2PreFallback(float mergedScale, uint32_t cnt)
{
    LocalTensor<float> ubT1(TPosition::VECCALC, 18688U, 4608U);
    LocalTensor<float> ubZ(TPosition::VECCALC, 56064U, 4608U);
    LocalTensor<half> ubH(TPosition::VECCALC, 75008U, 4608U);
    ComputeTileSigmoidMulPre(ubT1, ubZ, ubH, mergedScale, cnt);
    SetFullVecMask();
}

__aicore__ __attribute__((noinline)) static void Rm2PostFallback(uint32_t uOff, uint32_t cnt)
{
    LocalTensor<float> ubT1(TPosition::VECCALC, 18688U, 4608U);
    LocalTensor<float> ubT2(TPosition::VECCALC, 37376U, 4608U);
    LocalTensor<float> ubZ(TPosition::VECCALC, 56064U, 4608U);
    LocalTensor<float> ubOne(TPosition::VECCALC, 74752U, 64U);
    LocalTensor<half> ubH(TPosition::VECCALC, 75008U, 4608U);
    LocalTensor<half> dstU(TPosition::VECCALC, uOff, 4608U);
    ComputeTileSigmoidMulPost(ubT1, ubT2, ubZ, ubOne, ubH, dstU, cnt);
    SetFullVecMask();
}

__aicore__ __attribute__((noinline)) static void Rm2Pass2Exact(
    GM_ADDR y, uint32_t N, uint32_t nOff, uint32_t curN, bool splitFix,
    uint32_t r0_0, uint32_t r0_1, uint32_t rows0, uint32_t rows1,
    uint32_t cnt0, uint32_t cnt1, uint32_t main0, uint32_t main1,
    float yScaleVal)
{
    constexpr uint32_t BUF = 4608U;
    const uint32_t wR0[2] = {r0_0, r0_1};
    const uint32_t wRows[2] = {rows0, rows1};
    const uint32_t wCnt[2] = {cnt0, cnt1};
    const uint32_t wElemsMain[2] = {main0, main1};
    const float effScale = -yScaleVal;
    GlobalTensor<int8_t> yGm;
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y));
    LocalTensor<float> ubT1(TPosition::VECCALC, 18688U, BUF);
    LocalTensor<float> ubT2(TPosition::VECCALC, 37376U, BUF);
    LocalTensor<float> ubZ(TPosition::VECCALC, 56064U, BUF);
    LocalTensor<half> ubH(TPosition::VECCALC, 75008U, BUF);
    LocalTensor<half> ubResU[2] = {
        LocalTensor<half>(TPosition::VECCALC, 93952U, BUF),
        LocalTensor<half>(TPosition::VECCALC, 103424U, BUF)
    };
    LocalTensor<int8_t> ubI8[2] = {
        LocalTensor<int8_t>(TPosition::VECCALC, 112896U, BUF),
        LocalTensor<int8_t>(TPosition::VECCALC, 117760U, BUF)
    };
    for (uint32_t w = 0U; w < 2U; ++w) {
        if (w == 1U) {
            SetFullVecMask();
            RawCastF16ToF32NoMask(ubT1, ubResU[1], wCnt[1]);
            RawFastBar32(wCnt[1]);
        }
        if (splitFix) {
            ComputeExactQuotient(ubZ, ubT1, ubT2, effScale, wCnt[w]);
            PipeBarrier<PIPE_V>();
            Cast(ubH, ubZ, RoundMode::CAST_ODD, wCnt[w]);
            PipeBarrier<PIPE_V>();
            Cast<int8_t, half>(ubI8[w][0U], ubH[0U], RoundMode::CAST_RINT, 64ULL, static_cast<uint8_t>(wRows[w]), {1U, 1U, 3U, 4U});
            Cast<int8_t, half>(ubI8[w][64U], ubH[wElemsMain[w]], RoundMode::CAST_RINT, 16ULL, static_cast<uint8_t>(wRows[w]), {1U, 1U, 3U, 1U});
            PipeBarrier<PIPE_V>();
        } else {
            QuantizeExactFromF32(ubI8[w], ubT1, ubZ, ubT2, ubH, yScaleVal, wCnt[w]);
        }
        SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(w));
        WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(w));
        DataCopyPad(yGm[static_cast<uint64_t>(wR0[w]) * N + nOff], ubI8[w],
            {static_cast<uint16_t>(wRows[w]), curN, 0U, N - curN, 0U});
    }
    SetFlag<HardEvent::MTE3_S>(0);
    WaitFlag<HardEvent::MTE3_S>(0);
}

__aicore__ inline void Rm2PreRawPP(
    LocalTensor<float>& ubT1, LocalTensor<float>& ubT2, LocalTensor<float>& ubZ, LocalTensor<half>& ubH,
    float mergedScale, uint32_t cnt)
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
            vmuls(t1, t1, -mergedScale, rep64, 1U, 1U, 8U, 8U);
            RawFastBar32(cnt);
            vconv_f322f16r(negH, t1, rep64, 1U, 1U, 4U, 8U);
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
    Rm2PreFallback(mergedScale, cnt);
}

__aicore__ inline void Rm2PostRawPP(
    LocalTensor<float>& ubT1, LocalTensor<float>& ubT2, LocalTensor<float>& ubZ,
    LocalTensor<float>& ubOne, LocalTensor<half>& ubH, const LocalTensor<half>& dstU,
    uint32_t cnt, uint32_t uOff)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    if (((cnt & 127U) == 0U) && (cnt <= 8192U)) {
        if ASCEND_IS_AIV {
            const uint8_t rep128 = static_cast<uint8_t>(cnt >> 7U);
            const uint32_t offB = cnt >> 1U;
            __ubuf__ float* t1 = reinterpret_cast<__ubuf__ float*>(ubT1.GetPhyAddr());
            __ubuf__ float* t2 = reinterpret_cast<__ubuf__ float*>(ubT2.GetPhyAddr());
            __ubuf__ float* one = reinterpret_cast<__ubuf__ float*>(ubOne.GetPhyAddr());
            __ubuf__ half* negH = reinterpret_cast<__ubuf__ half*>(ubZ.GetPhyAddr());
            __ubuf__ half* h = reinterpret_cast<__ubuf__ half*>(ubH.GetPhyAddr());
            __ubuf__ half* u = reinterpret_cast<__ubuf__ half*>(dstU.GetPhyAddr());
            vdiv(t2, one, t1, rep128, 1U, 0U, 1U, 8U, 0U, 8U);
            vdiv(t2 + offB, one, t1 + offB, rep128, 1U, 0U, 1U, 8U, 0U, 8U);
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
    Rm2PostFallback(uOff, cnt);
}

__aicore__ __attribute__((noinline, aligned(64))) static void RunRowMajorPanels2WaveB(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR x1Scale, GM_ADDR x2Scale,
    GM_ADDR y, GM_ADDR yScale, GM_ADDR workspace,
    const QmsArgs& tdIn)
{
    const uint32_t M = tdIn.m;
    const uint32_t K = tdIn.k;
    const uint32_t N = tdIn.n;
    const uint32_t KPAD = tdIn.kPad;
    const uint32_t usedAic = tdIn.usedAic;
    const uint32_t aivNum = usedAic * 2U;
    constexpr uint64_t P_WAVE_ELEMS = 9216ULL;
    constexpr uint64_t P_AIC_ELEMS = 18432ULL;

    uint32_t s1Bits = 0U, s2Bits = 0U;
    if (ReadScaleBitsCheckZero(x1Scale, x2Scale, s1Bits, s2Bits)) {
        Rm2ZeroAiv(y, yScale, M, N, aivNum, true);
        return;
    }

    GM_ADDR baseWs = GetRawWorkspace(workspace);
    GM_ADDR pAddr = baseWs + GetPOffsetBytes(tdIn);
    GM_ADDR amaxAddr = baseWs + GetAmaxOffsetBytes(tdIn);

    if ASCEND_IS_AIC {
        const uint32_t blkIdx = static_cast<uint32_t>(GetBlockIdx());
        if (blkIdx < usedAic) {
            GlobalTensor<int8_t> x1Gm, x2Gm;
            GlobalTensor<int32_t> pSlotGm;
            x1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1));
            x2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));
            pSlotGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pAddr));

            const QmsCoreTile tile = UnpackCoreTile(tdIn, blkIdx);
            const uint32_t mOff0 = tile.row;
            const uint32_t curM = tile.rows;
            const uint32_t curM0 = 96U;
            const uint32_t curM1 = curM - 96U;
            const uint32_t mOff1 = mOff0 + 96U;
            const uint32_t curM1_16 = (curM1 + 15U) & ~15U;
            const uint32_t blockUseM1 = curM1_16 >> 4U;
            const uint32_t nOff = tile.col, curN = tile.cols;
            const uint32_t curN32 = (curN + 31U) & ~31U;
            const uint32_t nRepeat = curN32 >> 5U;
            const uint32_t dstKStep = (curN32 >> 4U) * 512U;
            const bool splitFix = (curN32 == 96U && curN <= 80U);
            const bool canUnitFlag0 = (!splitFix) && ((6U * (curN32 >> 4U)) >= 10U);
            const bool canUnitFlag1 = (!splitFix) && ((blockUseM1 * (curN32 >> 4U)) >= 10U);
            const uint32_t kTailPad = KPAD - 512U;
            const uint32_t kTailReal = K - 512U;
            const uint32_t phase = tile.phase;

            LocalTensor<int8_t> l0A[2] = {
                LocalTensor<int8_t>(TPosition::A2, 0U, 96U * 288U),
                LocalTensor<int8_t>(TPosition::A2, 27648U, 96U * 288U)
            };
            LocalTensor<int8_t> l0B[2] = {
                LocalTensor<int8_t>(TPosition::B2, 0U, 288U * 96U),
                LocalTensor<int8_t>(TPosition::B2, 28672U, 288U * 96U)
            };
            LocalTensor<int32_t> l0C[2] = {
                LocalTensor<int32_t>(TPosition::CO1, 0U, 96U * 96U),
                LocalTensor<int32_t>(TPosition::CO1, 65536U, 96U * 96U)
            };

            LocalTensor<int8_t> aPanel0(TPosition::A1, 0U, 96U * KPAD);
            LocalTensor<int8_t> aPanel1(TPosition::A1, 81920U, curM1_16 * KPAD);
            Nd2NzParams loadA0{1U, static_cast<uint16_t>(curM0), static_cast<uint16_t>(K),
                0U, static_cast<uint16_t>(K), 96U, 1U, 0U};
            DataCopy(aPanel0, x1Gm[static_cast<uint64_t>(mOff0) * K], loadA0);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

            for (uint32_t s = 0U; s < 2U; ++s) {
                const uint32_t sp = (s + phase) % 3U;
                const uint32_t kLReal = (sp == 2U) ? kTailReal : 256U;
                const uint32_t kLPad = (sp == 2U) ? kTailPad : 256U;
                const uint32_t kO = sp << 8U;
                LocalTensor<int8_t> l1B(TPosition::B1, 163840U + s * 32768U, 32768U);
                Nd2NzParams pB{1U, static_cast<uint16_t>(kLReal), static_cast<uint16_t>(curN),
                    0U, static_cast<uint16_t>(N), static_cast<uint16_t>(kLPad), 1U, 0U};
                DataCopy(l1B, x2Gm[static_cast<uint64_t>(kO) * N + nOff], pB);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(3U + s));
            }

            for (uint32_t s = 0U; s < 3U; ++s) {
                const uint32_t sp = (s + phase) % 3U;
                const uint32_t kL = (sp == 2U) ? kTailPad : 256U;
                const uint32_t kC0 = kL >> 5U;
                const uint32_t l0Slot = s & 1U;
                const event_t evL0 = static_cast<event_t>(l0Slot);
                LocalTensor<int8_t> l1B(TPosition::B1, 163840U + s * 32768U, 32768U);

                if (s >= 2U) {
                    WaitFlag<HardEvent::M_MTE1>(evL0);
                }
                if (s == 0U) {
                    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                }
                LoadData2DParams pLA{0U, static_cast<uint8_t>(kC0), 6U, 0U, 0U, false, 0U};
                for (uint32_t mi = 0U; mi < 6U; ++mi) {
                    LoadData(l0A[l0Slot][mi * kC0 * 512U], aPanel0[sp * 256U * 96U + mi * 512U], pLA);
                }
                WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(3U + s));
                LoadData2dTransposeParams pLB{0U, static_cast<uint8_t>(nRepeat), static_cast<uint16_t>(kC0), 1U, 0U, 0U};
                for (uint32_t kIdx = 0U; kIdx < kC0; ++kIdx) {
                    LoadDataWithTranspose(l0B[l0Slot][kIdx * dstKStep], l1B[kIdx * 1024U], pLB);
                }
                SetFlag<HardEvent::MTE1_M>(evL0);

                if (s == 0U) {
                    const uint32_t sp2 = (2U + phase) % 3U;
                    const uint32_t kLReal2 = (sp2 == 2U) ? kTailReal : 256U;
                    const uint32_t kLPad2 = (sp2 == 2U) ? kTailPad : 256U;
                    const uint32_t kO2 = sp2 << 8U;
                    LocalTensor<int8_t> l1B2(TPosition::B1, 163840U + 2U * 32768U, 32768U);
                    Nd2NzParams pB2{1U, static_cast<uint16_t>(kLReal2), static_cast<uint16_t>(curN),
                        0U, static_cast<uint16_t>(N), static_cast<uint16_t>(kLPad2), 1U, 0U};
                    DataCopy(l1B2, x2Gm[static_cast<uint64_t>(kO2) * N + nOff], pB2);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
                    Nd2NzParams loadA1{1U, static_cast<uint16_t>(curM1), static_cast<uint16_t>(K),
                        0U, static_cast<uint16_t>(K), static_cast<uint16_t>(curM1_16), 1U, 0U};
                    DataCopy(aPanel1, x1Gm[static_cast<uint64_t>(mOff1) * K], loadA1);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                }

                WaitFlag<HardEvent::MTE1_M>(evL0);
                const uint8_t uf = (s == 2U && canUnitFlag0) ? 3U : 0U;
                MmadParams mm{static_cast<uint16_t>(curM0), static_cast<uint16_t>(curN32),
                    static_cast<uint16_t>(kL), uf, false, (s == 0U)};
                Mmad(l0C[0], l0A[l0Slot], l0B[l0Slot], mm);
                SetFlag<HardEvent::M_MTE1>(evL0);
            }
            if (!canUnitFlag0) {
                SetFlag<HardEvent::M_FIX>(EVENT_ID0);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
            }

            const uint64_t slotBase0 = static_cast<uint64_t>(blkIdx) * P_AIC_ELEMS;
            if (splitFix) {
                FixpipeParamsV220 fx0;
                fx0.nSize = 64U;
                fx0.mSize = 96U;
                fx0.srcStride = 96U;
                fx0.dstStride = 64U;
                fx0.quantPre = QuantMode_t::NoQuant;
                fx0.reluEn = false;
                fx0.ndNum = 1U;
                fx0.unitFlag = 0U;
                Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(pSlotGm[slotBase0], l0C[0], fx0);
                FixpipeParamsV220 fx1;
                fx1.nSize = 16U;
                fx1.mSize = 96U;
                fx1.srcStride = 96U;
                fx1.dstStride = 16U;
                fx1.quantPre = QuantMode_t::NoQuant;
                fx1.reluEn = false;
                fx1.ndNum = 1U;
                fx1.unitFlag = 0U;
                Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(pSlotGm[slotBase0 + 6144ULL], l0C[0][96U * 64U], fx1);
            } else {
                FixpipeParamsV220 fx;
                fx.nSize = static_cast<uint16_t>(curN32);
                fx.mSize = 96U;
                fx.srcStride = 96U;
                fx.dstStride = curN32;
                fx.quantPre = QuantMode_t::NoQuant;
                fx.reluEn = false;
                fx.ndNum = 1U;
                fx.unitFlag = canUnitFlag0 ? 3U : 0U;
                Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(pSlotGm[slotBase0], l0C[0], fx);
            }
            CrossCoreSetFlag<0x2, PIPE_FIX>(8);

            for (uint32_t s = 0U; s < 3U; ++s) {
                const uint32_t sp = (s + phase) % 3U;
                const uint32_t kL = (sp == 2U) ? kTailPad : 256U;
                const uint32_t kC0 = kL >> 5U;
                const uint32_t l0Slot = (s + 1U) & 1U;
                const event_t evL0 = static_cast<event_t>(l0Slot);
                LocalTensor<int8_t> l1B(TPosition::B1, 163840U + s * 32768U, 32768U);

                WaitFlag<HardEvent::M_MTE1>(evL0);
                if (s == 0U) {
                    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                }
                LoadData2DParams pLA{0U, static_cast<uint8_t>(kC0), static_cast<uint16_t>(blockUseM1), 0U, 0U, false, 0U};
                for (uint32_t mi = 0U; mi < blockUseM1; ++mi) {
                    LoadData(l0A[l0Slot][mi * kC0 * 512U], aPanel1[sp * 256U * curM1_16 + mi * 512U], pLA);
                }
                LoadData2dTransposeParams pLB{0U, static_cast<uint8_t>(nRepeat), static_cast<uint16_t>(kC0), 1U, 0U, 0U};
                for (uint32_t kIdx = 0U; kIdx < kC0; ++kIdx) {
                    LoadDataWithTranspose(l0B[l0Slot][kIdx * dstKStep], l1B[kIdx * 1024U], pLB);
                }
                SetFlag<HardEvent::MTE1_M>(evL0);

                WaitFlag<HardEvent::MTE1_M>(evL0);
                const uint8_t uf = (s == 2U && canUnitFlag1) ? 3U : 0U;
                MmadParams mm{static_cast<uint16_t>(curM1), static_cast<uint16_t>(curN32),
                    static_cast<uint16_t>(kL), uf, false, (s == 0U)};
                Mmad(l0C[1], l0A[l0Slot], l0B[l0Slot], mm);
                if ((blockUseM1 * (curN32 >> 4U)) < 10U) {
                    PipeBarrier<PIPE_M>();
                }
                if (s == 0U) {
                    SetFlag<HardEvent::M_MTE1>(evL0);
                }
            }
            if (!canUnitFlag1) {
                SetFlag<HardEvent::M_FIX>(EVENT_ID1);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID1);
            }

            const uint64_t slotBase1 = slotBase0 + P_WAVE_ELEMS;
            if (splitFix) {
                FixpipeParamsV220 fx0;
                fx0.nSize = 64U;
                fx0.mSize = static_cast<uint16_t>(curM1);
                fx0.srcStride = static_cast<uint16_t>(curM1_16);
                fx0.dstStride = 64U;
                fx0.quantPre = QuantMode_t::NoQuant;
                fx0.reluEn = false;
                fx0.ndNum = 1U;
                fx0.unitFlag = 0U;
                Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(pSlotGm[slotBase1], l0C[1], fx0);
                FixpipeParamsV220 fx1;
                fx1.nSize = 16U;
                fx1.mSize = static_cast<uint16_t>(curM1);
                fx1.srcStride = static_cast<uint16_t>(curM1_16);
                fx1.dstStride = 16U;
                fx1.quantPre = QuantMode_t::NoQuant;
                fx1.reluEn = false;
                fx1.ndNum = 1U;
                fx1.unitFlag = 0U;
                Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(pSlotGm[slotBase1 + 6144ULL], l0C[1][curM1_16 * 64U], fx1);
            } else {
                FixpipeParamsV220 fx;
                fx.nSize = static_cast<uint16_t>(curN32);
                fx.mSize = static_cast<uint16_t>(curM1);
                fx.srcStride = static_cast<uint16_t>(curM1_16);
                fx.dstStride = curN32;
                fx.quantPre = QuantMode_t::NoQuant;
                fx.reluEn = false;
                fx.ndNum = 1U;
                fx.unitFlag = canUnitFlag1 ? 3U : 0U;
                Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(pSlotGm[slotBase1], l0C[1], fx);
            }
            CrossCoreSetFlag<0x2, PIPE_FIX>(8);
        }
        return;
    }

    if ASCEND_IS_AIV {
        const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
        if (aivIdx < aivNum) {
            const float mergedScale = MergedScaleFromBits(s1Bits, s2Bits);
            const uint32_t aicIdx = aivIdx >> 1U;
            const uint32_t subIdx = aivIdx & 1U;
            const QmsCoreTile tile = UnpackCoreTile(tdIn, aicIdx);
            const uint32_t mOff = tile.row, curM = tile.rows;
            const uint32_t nOff = tile.col, curN = tile.cols;
            const uint32_t curN32 = (curN + 31U) & ~31U;
            const bool splitFix = (curN32 == 96U && curN <= 80U);

            uint32_t wR0[2], wRows[2], wRLocal[2], wElemsMain[2], wElemsRem[2], wElems[2], wCnt[2];
            for (uint32_t w = 0U; w < 2U; ++w) {
                const uint32_t wmOff = w ? (mOff + 96U) : mOff;
                const uint32_t wCurM = w ? (curM - 96U) : 96U;
                const uint32_t halfM = wCurM >> 1U;
                wRLocal[w] = subIdx ? halfM : 0U;
                wR0[w] = wmOff + wRLocal[w];
                wRows[w] = subIdx ? (wCurM - halfM) : halfM;
                wElemsMain[w] = wRows[w] * 64U;
                wElemsRem[w] = wRows[w] * 16U;
                wElems[w] = splitFix ? (wElemsMain[w] + wElemsRem[w]) : (wRows[w] * curN32);
                wCnt[w] = (wElems[w] + 127U) & ~127U;
            }

            constexpr uint32_t BUF = 4608U;
            LocalTensor<int32_t> ubP(TPosition::VECCALC, 0U, BUF);
            LocalTensor<float> ubT1(TPosition::VECCALC, 18688U, BUF);
            LocalTensor<float> ubT2(TPosition::VECCALC, 37376U, BUF);
            LocalTensor<float> ubZ(TPosition::VECCALC, 56064U, BUF);
            LocalTensor<float> ubOne(TPosition::VECCALC, 74752U, 64U);
            LocalTensor<half> ubH(TPosition::VECCALC, 75008U, BUF);
            LocalTensor<half> ubAccMaxH(TPosition::VECCALC, 84480U, BUF);
            LocalTensor<half> ubResU[2] = {
                LocalTensor<half>(TPosition::VECCALC, 93952U, BUF),
                LocalTensor<half>(TPosition::VECCALC, 103424U, BUF)
            };
            LocalTensor<int8_t> ubI8[2] = {
                LocalTensor<int8_t>(TPosition::VECCALC, 112896U, BUF),
                LocalTensor<int8_t>(TPosition::VECCALC, 117760U, BUF)
            };
            LocalTensor<int32_t> ubZ32(TPosition::VECCALC, 112896U, 1152U);
            LocalTensor<float> ubScalar(TPosition::VECCALC, 122624U, 128U);
            LocalTensor<float> ubTmp(TPosition::VECCALC, 123136U, 256U);

            GlobalTensor<int32_t> pSlotGm;
            GlobalTensor<int8_t> yGm;
            pSlotGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pAddr));
            yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y));

            LocalTensor<half> ubTmpH = ubTmp.ReinterpretCast<half>();
            Duplicate(ubOne, 1.0f, 8U);
            Duplicate(ubTmpH, static_cast<half>(0.0f), 32U);
            PipeBarrier<PIPE_V>();

            const uint64_t aicBase = static_cast<uint64_t>(aicIdx) * P_AIC_ELEMS;
            for (uint32_t w = 0U; w < 2U; ++w) {
                const uint64_t slotBase = aicBase + static_cast<uint64_t>(w) * P_WAVE_ELEMS;
                CrossCoreWaitFlag(8);
                if (splitFix) {
                    DataCopy(ubP[0U], pSlotGm[slotBase + static_cast<uint64_t>(wRLocal[w]) * 64ULL], wElemsMain[w]);
                    DataCopy(ubP[wElemsMain[w]], pSlotGm[slotBase + 6144ULL + static_cast<uint64_t>(wRLocal[w]) * 16ULL], wElemsRem[w]);
                } else {
                    DataCopy(ubP, pSlotGm[slotBase + static_cast<uint64_t>(wRLocal[w]) * curN32], wElems[w]);
                }
                SetFlag<HardEvent::MTE2_V>(0);
                WaitFlag<HardEvent::MTE2_V>(0);
                if (wElems[w] < wCnt[w]) {
                    Duplicate(ubP[wElems[w]], 0, wCnt[w] - wElems[w]);
                    PipeBarrier<PIPE_V>();
                }
                SetFullVecMask();
                RawCastI32ToF32NoMask(ubT1, ubP, wCnt[w]);
                RawFastBar32(wCnt[w]);
                Rm2PreRawPP(ubT1, ubT2, ubZ, ubH, mergedScale, wCnt[w]);
                Rm2PostRawPP(ubT1, ubT2, ubZ, ubOne, ubH, ubResU[w], wCnt[w], w ? 103424U : 93952U);
                if (w == 0U) {
                    RawAbsF16NoMask(ubAccMaxH, ubResU[0], wCnt[0]);
                } else {
                    RawAbsMaxF16NoMask(ubAccMaxH, ubH, ubResU[1], wCnt[1]);
                }
                PipeBarrier<PIPE_V>();
            }

            ReduceHalfTile(ubTmpH, ubAccMaxH, wCnt[0]);
            const float globalMax = MergeHalfMaxOverlapCast(amaxAddr, ubTmpH, aivIdx, aivNum, ubP, ubT1, ubResU[0], wCnt[0]);
            SetFullVecMask();

            float yScaleVal = 1.0f, invScaleAdj = 1.0f;
            bool useMulQuant = false;
            ComputeFastQuantParams(globalMax, yScaleVal, invScaleAdj, useMulQuant);
            if (aivIdx == 0U) {
                WriteYScaleNoWait(yScale, yScaleVal, ubScalar);
            }

            if (globalMax == 0.0f) {
                Rm2ZeroAiv(y, yScale, M, N, aivNum, false);
                return;
            }
            if (!useMulQuant) {
                Rm2Pass2Exact(y, N, nOff, curN, splitFix,
                    wR0[0], wR0[1], wRows[0], wRows[1], wCnt[0], wCnt[1], wElemsMain[0], wElemsMain[1], yScaleVal);
                if (aivIdx == 0U) {
                    FinishYScaleWait();
                }
                return;
            }

            const float effInv = -invScaleAdj;
            for (uint32_t w = 0U; w < 2U; ++w) {
                if (w == 1U) {
                    SetFullVecMask();
                    RawCastF16ToF32NoMask(ubT1, ubResU[1], wCnt[1]);
                    RawFastBar32(wCnt[1]);
                }
                if (splitFix) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
                    const uint8_t rep64 = static_cast<uint8_t>(wCnt[w] >> 6U);
                    __ubuf__ float* t1Ptr = reinterpret_cast<__ubuf__ float*>(ubT1.GetPhyAddr());
                    __ubuf__ float* zPtr = reinterpret_cast<__ubuf__ float*>(ubZ.GetPhyAddr());
                    __ubuf__ half* hPtr = reinterpret_cast<__ubuf__ half*>(ubH.GetPhyAddr());
                    vmuls(zPtr, t1Ptr, static_cast<float>(effInv), rep64, 1U, 1U, 8U, 8U);
                    RawFastBar32(wCnt[w]);
                    vconv_f322f16o(hPtr, zPtr, rep64, 1U, 1U, 4U, 8U);
                    PipeBarrier<PIPE_V>();
                    set_vector_mask(0ULL, ~0ULL);
                    vconv_f162s8r(reinterpret_cast<__ubuf__ int8_t*>(ubI8[w][0U].GetPhyAddr()),
                                  hPtr, static_cast<uint8_t>(wRows[w]), 1U, 1U, 3U, 4U);
                    set_vector_mask(0ULL, 0xFFFFULL);
                    vconv_f162s8r(reinterpret_cast<__ubuf__ int8_t*>(ubI8[w][64U].GetPhyAddr()),
                                  hPtr + wElemsMain[w], static_cast<uint8_t>(wRows[w]), 1U, 1U, 3U, 1U);
                    SetFullVecMask();
#else
                    Muls(ubZ, ubT1, effInv, wCnt[w]);
                    PipeBarrier<PIPE_V>();
                    Cast(ubH, ubZ, RoundMode::CAST_ODD, wCnt[w]);
                    PipeBarrier<PIPE_V>();
                    Cast<int8_t, half>(ubI8[w][0U], ubH[0U], RoundMode::CAST_RINT, 64ULL, static_cast<uint8_t>(wRows[w]), {1U, 1U, 3U, 4U});
                    Cast<int8_t, half>(ubI8[w][64U], ubH[wElemsMain[w]], RoundMode::CAST_RINT, 16ULL, static_cast<uint8_t>(wRows[w]), {1U, 1U, 3U, 1U});
                    PipeBarrier<PIPE_V>();
#endif
                } else {
                    QuantizeMulFromF32Raw(ubI8[w], ubT1, ubZ, ubH, invScaleAdj, wCnt[w]);
                }
                SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(w));
                WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(w));
                DataCopyPad(yGm[static_cast<uint64_t>(wR0[w]) * N + nOff], ubI8[w],
                    {static_cast<uint16_t>(wRows[w]), curN, 0U, N - curN, 0U});
            }
            if (aivIdx == 0U) {
                FinishYScaleWait();
            }
            SetFlag<HardEvent::MTE3_S>(0);
            WaitFlag<HardEvent::MTE3_S>(0);
        }
    }
}

__aicore__ __attribute__((noinline, aligned(64))) static void RunRowMajorPanels(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR x1Scale, GM_ADDR x2Scale,
    GM_ADDR y, GM_ADDR yScale, GM_ADDR workspace,
    const QmsArgs& tdIn)
{
    if (tdIn.tileRows == 192U) {
        RunRowMajorPanels2WaveB(x1, x2, x1Scale, x2Scale, y, yScale, workspace, tdIn);
        return;
    }
    const uint32_t M = tdIn.m;
    const uint32_t K = tdIn.k;
    const uint32_t N = tdIn.n;
    const uint32_t MPAD = tdIn.mPad;
    const uint32_t KPAD = tdIn.kPad;
    const uint32_t NPAD = tdIn.nPad;
    const uint32_t stepM = static_cast<uint32_t>(tdIn.tileRows);
    const uint32_t stepN = static_cast<uint32_t>(tdIn.tileCols);
    const uint32_t nGrid = tdIn.nTotalCnt;
    const uint32_t usedAic = tdIn.usedAic;
    const uint32_t aivNum = usedAic * 2U;
    constexpr bool usePad = false;
    const uint32_t M_GRID = tdIn.mTotalCnt;
    constexpr uint64_t P_SLOT_ELEMS = 9216ULL;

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
                ComputeAligned1DRange(static_cast<uint64_t>(M) * N, aivIdx, aivNum, myStart, myCount);
                GlobalTensor<int8_t> yGm;
                yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y));
                LocalTensor<int32_t> ubZ(TPosition::VECCALC, 0U, 1280U);
                LocalTensor<int8_t> ubI8(TPosition::VECCALC, 0U, 5120U);
                Duplicate(ubZ, 0, 1280U);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                for (uint64_t done = 0ULL; done < myCount; done += 4096ULL) {
                    const uint32_t cnt = (myCount - done > 4096ULL) ? 4096U : static_cast<uint32_t>(myCount - done);
                    DataCopyPad(yGm[myStart + done], ubI8, {1U, cnt, 0U, 0U, 0U});
                }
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
    GM_ADDR x1PadAddr = baseWs;
    GM_ADDR x2PadAddr = baseWs + GetX2PadOffsetBytes(tdIn);
    GM_ADDR pAddr = baseWs + GetPOffsetBytes(tdIn);
    GM_ADDR amaxAddr = baseWs + GetAmaxOffsetBytes(tdIn);

    if (usePad) {
        if ASCEND_IS_AIV {
            const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
            if (aivIdx < aivNum) {
                PadMatrixToL2Aiv(x1, x1PadAddr, M, K, MPAD, KPAD, aivIdx, aivNum);
                PadMatrixToL2Aiv(x2, x2PadAddr, K, N, KPAD, NPAD, aivIdx, aivNum);
                SyncAllAivToAllAic_Aiv();
            }
        }
    }

    if ASCEND_IS_AIC {
        const uint32_t blkIdx = static_cast<uint32_t>(GetBlockIdx());
        if (blkIdx < usedAic) {
            if (usePad) {
                SyncAllAivToAllAic_Aic();
            }

            GlobalTensor<int8_t> x1Gm, x2Gm;
            GlobalTensor<int32_t> pSlotGm;
            x1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(usePad ? x1PadAddr : x1));
            x2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(usePad ? x2PadAddr : x2));
            pSlotGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pAddr));

            const uint32_t kStride = usePad ? KPAD : K;
            const uint32_t nStride = usePad ? NPAD : N;
            const QmsCoreTile tile = UnpackCoreTile(tdIn, blkIdx);
            const uint32_t mOff = tile.row, curM = tile.rows;
            const uint32_t curM16 = (curM + 15U) & ~15U;
            const uint32_t nOff = tile.col, curN = tile.cols;
            const uint32_t curN32 = (curN + 31U) & ~31U;
            const uint32_t blockUseM = curM16 >> 4U;
            const uint32_t nRepeat = curN32 >> 5U;
            const uint32_t dstKStep = (curN32 >> 4U) * 512U;
            LocalTensor<int32_t> l0C(TPosition::CO1, 0U, 96U * 96U);
            const bool splitFix = (curN32 == 96U && curN <= 80U);
            const bool canUnitFlag = (!splitFix) && ((blockUseM * (curN32 >> 4U)) >= 10U);

            if (K > 512U && KPAD <= 800U) {
                const uint32_t kTailPad = KPAD - 512U;
                const uint32_t kTailReal = usePad ? kTailPad : (K - 512U);

                LocalTensor<int8_t> l0A[2] = {
                    LocalTensor<int8_t>(TPosition::A2, 0U, 96U * 288U),
                    LocalTensor<int8_t>(TPosition::A2, 27648U, 96U * 288U)
                };
                LocalTensor<int8_t> l0B[2] = {
                    LocalTensor<int8_t>(TPosition::B2, 0U, 288U * 96U),
                    LocalTensor<int8_t>(TPosition::B2, 28672U, 288U * 96U)
                };

                LocalTensor<int8_t> aPanel(TPosition::A1, 0U, curM16 * KPAD);
                Nd2NzParams loadA{1U, static_cast<uint16_t>(curM), static_cast<uint16_t>(K),
                    0U, static_cast<uint16_t>(K), static_cast<uint16_t>(curM16), 1U, 0U};
                DataCopy(aPanel, x1Gm[static_cast<uint64_t>(mOff) * K], loadA);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                const uint32_t phase = tile.phase;

                for (uint32_t s = 0U; s < 2U; ++s) {
                    const uint32_t sp = (s + phase) % 3U;
                    const uint32_t kLReal = (sp == 2U) ? kTailReal : 256U;
                    const uint32_t kLPad = (sp == 2U) ? kTailPad : 256U;
                    const uint32_t kO = sp << 8U;
                    const uint32_t l1Base = 81920U + s * 32768U;
                    LocalTensor<int8_t> l1B(TPosition::B1, l1Base, 32768U);
                    Nd2NzParams pB{1U, static_cast<uint16_t>(kLReal), static_cast<uint16_t>(usePad ? curN32 : curN),
                        0U, static_cast<uint16_t>(nStride), static_cast<uint16_t>(kLPad), 1U, 0U};
                    DataCopy(l1B, x2Gm[static_cast<uint64_t>(kO) * nStride + nOff], pB);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(3U + s));
                }

                for (uint32_t s = 0U; s < 3U; ++s) {
                    const uint32_t sp = (s + phase) % 3U;
                    const uint32_t kL = (sp == 2U) ? kTailPad : 256U;
                    const uint32_t kC0 = kL >> 5U;
                    const uint32_t l0Slot = s & 1U;
                    const event_t evL0 = static_cast<event_t>(l0Slot);
                    const uint32_t l1Base = 81920U + s * 32768U;
                    LocalTensor<int8_t> l1B(TPosition::B1, l1Base, 32768U);

                    if (s >= 2U) {
                        WaitFlag<HardEvent::M_MTE1>(evL0);
                    }
                    if (s == 0U) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                    LoadData2DParams pLA{0U, static_cast<uint8_t>(kC0), static_cast<uint16_t>(blockUseM), 0U, 0U, false, 0U};
                    for (uint32_t mi = 0U; mi < blockUseM; ++mi) {
                        LoadData(l0A[l0Slot][mi * kC0 * 512U], aPanel[sp * 256U * curM16 + mi * 512U], pLA);
                    }
                    WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(3U + s));
                    LoadData2dTransposeParams pLB{0U, static_cast<uint8_t>(nRepeat), static_cast<uint16_t>(kC0), 1U, 0U, 0U};
                    for (uint32_t kIdx = 0U; kIdx < kC0; ++kIdx) {
                        LoadDataWithTranspose(l0B[l0Slot][kIdx * dstKStep], l1B[kIdx * 1024U], pLB);
                    }
                    SetFlag<HardEvent::MTE1_M>(evL0);

                    if (s == 0U) {
                        const uint32_t sp2 = (2U + phase) % 3U;
                        const uint32_t kLReal2 = (sp2 == 2U) ? kTailReal : 256U;
                        const uint32_t kLPad2 = (sp2 == 2U) ? kTailPad : 256U;
                        const uint32_t kO2 = sp2 << 8U;
                        LocalTensor<int8_t> l1B2(TPosition::B1, 81920U + 2U * 32768U, 32768U);
                        Nd2NzParams pB2{1U, static_cast<uint16_t>(kLReal2), static_cast<uint16_t>(usePad ? curN32 : curN),
                            0U, static_cast<uint16_t>(nStride), static_cast<uint16_t>(kLPad2), 1U, 0U};
                        DataCopy(l1B2, x2Gm[static_cast<uint64_t>(kO2) * nStride + nOff], pB2);
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
                    }

                    WaitFlag<HardEvent::MTE1_M>(evL0);
                    const uint8_t uf = (s == 2U && canUnitFlag) ? 3U : 0U;
                    MmadParams mm{static_cast<uint16_t>(curM), static_cast<uint16_t>(curN32),
                        static_cast<uint16_t>(kL), uf, false, (s == 0U)};
                    Mmad(l0C, l0A[l0Slot], l0B[l0Slot], mm);
                    if ((blockUseM * (curN32 >> 4U)) < 10U) {
                        PipeBarrier<PIPE_M>();
                    }
                    if (s == 0U) {
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                    }
                }
            } else {
                const uint32_t panelK = tdIn.singleCoreK;
                const uint32_t slabs = (K + panelK - 1U) / panelK;
                const uint32_t phase = tile.phase;
                LoadNnPanel(x1Gm, x2Gm, mOff, nOff, curM, curM16, curN, K, N, panelK, phase, 0U);
                for (uint32_t step = 0U; step < slabs; ++step) {
                    const uint32_t slot = step % 2U;
                    const uint32_t panel = (phase + step) % slabs;
                    const uint32_t rem = K - panel * panelK;
                    const uint32_t blockK = ((rem < panelK ? rem : panelK) + 31U) / 32U;
                    if (step + 1U < slabs) {
                        const uint32_t next = 1U - slot;
                        if (step) WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(next));
                        LoadNnPanel(x1Gm, x2Gm, mOff, nOff, curM, curM16, curN, K, N, panelK,
                            (panel + 1U == slabs) ? 0U : panel + 1U, next);
                    }
                    if (step >= 2U) WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(slot));
                    LocalTensor<int8_t> aL1(TPosition::A1, slot*65536U, 32768U);
                    LocalTensor<int8_t> bL1(TPosition::B1, slot*65536U + 32768U, 32768U);
                    LocalTensor<int8_t> aL0(TPosition::A2, slot*32768U, 32768U);
                    LocalTensor<int8_t> bL0(TPosition::B2, slot*32768U, 32768U);
                    WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(slot));
                    LoadData2DParams la{0U, static_cast<uint8_t>(blockK), static_cast<uint16_t>(blockUseM), 0U, 0U, false, 0U};
                    for (uint32_t mi = 0; mi < blockUseM; ++mi)
                        LoadData(aL0[mi*blockK*512U], aL1[mi*512U], la);
                    WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(slot + 2U));
                    LoadData2dTransposeParams lb{0U, static_cast<uint8_t>(nRepeat), static_cast<uint16_t>(blockK), 1U, 0U, 0U};
                    for (uint32_t ki = 0; ki < blockK; ++ki)
                        LoadDataWithTranspose(bL0[ki*dstKStep], bL1[ki*1024U], lb);
                    if (step + 2U < slabs) SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(slot));
                    SetFlag<HardEvent::MTE1_M>(static_cast<event_t>(slot));
                    WaitFlag<HardEvent::MTE1_M>(static_cast<event_t>(slot));
                    const uint8_t uf = (step + 1U == slabs && canUnitFlag) ? 3U : 0U;
                    Mmad(l0C, aL0, bL0, {static_cast<uint16_t>(curM), static_cast<uint16_t>(curN32),
                        static_cast<uint16_t>(blockK*32U), uf, false, step == 0U});
                    if (blockUseM*(curN32/16U) < 10U) PipeBarrier<PIPE_M>();
                    if (step + 2U < slabs) SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(slot));
                }
            }
            if (!canUnitFlag) {
                SetFlag<HardEvent::M_FIX>(EVENT_ID0);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
            }

            const uint64_t slotBase = static_cast<uint64_t>(blkIdx) * P_SLOT_ELEMS;
            if (splitFix) {

                FixpipeParamsV220 fx0;
                fx0.nSize = 64U;
                fx0.mSize = static_cast<uint16_t>(curM);
                fx0.srcStride = static_cast<uint16_t>(curM16);
                fx0.dstStride = 64U;
                fx0.quantPre = QuantMode_t::NoQuant;
                fx0.reluEn = false;
                fx0.ndNum = 1U;
                fx0.unitFlag = 0U;
                Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(pSlotGm[slotBase], l0C, fx0);

                FixpipeParamsV220 fx1;
                fx1.nSize = 16U;
                fx1.mSize = static_cast<uint16_t>(curM);
                fx1.srcStride = static_cast<uint16_t>(curM16);
                fx1.dstStride = 16U;
                fx1.quantPre = QuantMode_t::NoQuant;
                fx1.reluEn = false;
                fx1.ndNum = 1U;
                fx1.unitFlag = 0U;
                Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(pSlotGm[slotBase + 6144ULL], l0C[curM16 * 64U], fx1);
            } else {
                FixpipeParamsV220 fx;
                fx.nSize = static_cast<uint16_t>(curN32);
                fx.mSize = static_cast<uint16_t>(curM);
                fx.srcStride = static_cast<uint16_t>(curM16);
                fx.dstStride = curN32;
                fx.quantPre = QuantMode_t::NoQuant;
                fx.reluEn = false;
                fx.ndNum = 1U;
                fx.unitFlag = canUnitFlag ? 3U : 0U;
                Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(pSlotGm[slotBase], l0C, fx);
            }
            CrossCoreSetFlag<0x2, PIPE_FIX>(8);
        }
        return;
    }

    if ASCEND_IS_AIV {
        const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
        if (aivIdx < aivNum) {
            const float mergedScale = MergedScaleFromBits(s1Bits, s2Bits);
            const uint32_t aicIdx = aivIdx >> 1U;
            const uint32_t subIdx = aivIdx & 1U;
            const QmsCoreTile tile = UnpackCoreTile(tdIn, aicIdx);
            const uint32_t mOff = tile.row, curM = tile.rows;
            const uint32_t halfM = curM >> 1U;
            const uint32_t myRLocal = (subIdx == 0U) ? 0U : halfM;
            const uint32_t myR0 = mOff + myRLocal;
            const uint32_t myRows = (subIdx == 0U) ? halfM : (curM - halfM);
            const uint32_t nOff = tile.col, curN = tile.cols;
            const uint32_t curN32 = (curN + 31U) & ~31U;
            const bool splitFix = (curN32 == 96U && curN <= 80U);
            const uint32_t myElemsMain = myRows * 64U;
            const uint32_t myElemsRem = myRows * 16U;
            const uint32_t myElems = splitFix ? (myElemsMain + myElemsRem) : (myRows * curN32);
            const uint32_t cnt = (myElems + 127U) & ~127U;

            constexpr uint32_t BUF = 4608U;
            constexpr uint32_t STRIDE_B = 18688U;
            LocalTensor<int32_t> ubP(TPosition::VECCALC, 0U * STRIDE_B, BUF);
            LocalTensor<float> ubT1(TPosition::VECCALC, 1U * STRIDE_B, BUF);
            LocalTensor<float> ubT2(TPosition::VECCALC, 2U * STRIDE_B, BUF);
            LocalTensor<float> ubZ(TPosition::VECCALC, 3U * STRIDE_B, BUF);
            LocalTensor<float> ubOne(TPosition::VECCALC, 4U * STRIDE_B, 64U);
            LocalTensor<half> ubH(TPosition::VECCALC, 5U * STRIDE_B, BUF);
            LocalTensor<half> ubResU(TPosition::VECCALC, 5U * STRIDE_B + 9472U, BUF);
            LocalTensor<int8_t> ubI8(TPosition::VECCALC, 5U * STRIDE_B + 18944U, BUF);
            LocalTensor<int32_t> ubZ32(TPosition::VECCALC, 5U * STRIDE_B + 18944U, 1152U);
            LocalTensor<float> ubScalar(TPosition::VECCALC, 5U * STRIDE_B + 23808U, 128U);
            LocalTensor<float> ubTmp(TPosition::VECCALC, 5U * STRIDE_B + 24320U, 256U);

            GlobalTensor<int32_t> pSlotGm;
            GlobalTensor<int8_t> yGm;
            pSlotGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pAddr));
            yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y));

            Duplicate(ubOne, 1.0f, 8U);
            if (myElems < cnt) {
                Duplicate(ubP[myElems], 0, cnt - myElems);
            }
            PipeBarrier<PIPE_V>();

            const uint64_t slotBase = static_cast<uint64_t>(aicIdx) * P_SLOT_ELEMS;
            CrossCoreWaitFlag(8);
            if (splitFix) {
                DataCopy(ubP[0U], pSlotGm[slotBase + static_cast<uint64_t>(myRLocal) * 64ULL], myElemsMain);
                DataCopy(ubP[myElemsMain], pSlotGm[slotBase + 6144ULL + static_cast<uint64_t>(myRLocal) * 16ULL], myElemsRem);
            } else {
                DataCopy(ubP, pSlotGm[slotBase + static_cast<uint64_t>(myRLocal) * curN32], myElems);
            }
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);

            SetFullVecMask();
            RawCastI32ToF32NoMask(ubT1, ubP, cnt);
            RawFastBar32(cnt);
            ComputeTileSigmoidMulPreRaw(ubT1, ubZ, ubH, mergedScale, cnt);
            ComputeTileSigmoidMulPostRaw(ubT1, ubT2, ubZ, ubOne, ubH, ubResU, cnt);
            RawCastF16ToF32NoMask(ubT1, ubResU, cnt);
            RawAbsF16NoMask(ubH, ubResU, cnt);
            PipeBarrier<PIPE_V>();

            LocalTensor<half> ubTmpH = ubTmp.ReinterpretCast<half>();
            ReduceHalfTile(ubTmpH, ubH, cnt);
            const float globalMax = MergeHalfMax(amaxAddr, ubTmpH, aivIdx, aivNum, ubP);
            SetFullVecMask();

            float yScaleVal = 1.0f, invScaleAdj = 1.0f;
            bool useMulQuant = false;
            ComputeFastQuantParams(globalMax, yScaleVal, invScaleAdj, useMulQuant);
            if (aivIdx == 0U) {
                WriteYScaleNoWait(yScale, yScaleVal, ubScalar);
            }

            if (globalMax == 0.0f) {
                Duplicate(ubZ32, 0, 1152U);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(0);
            } else if (splitFix) {
                const float effInv = -invScaleAdj;
                const float effScale = -yScaleVal;
                if (useMulQuant) {
                    Muls(ubZ, ubT1, effInv, cnt);
                } else {
                    ComputeExactQuotient(ubZ, ubT1, ubT2, effScale, cnt);
                }
                PipeBarrier<PIPE_V>();
                Cast(ubH, ubZ, RoundMode::CAST_ODD, cnt);
                PipeBarrier<PIPE_V>();
                Cast<int8_t, half>(ubI8[0U], ubH[0U], RoundMode::CAST_RINT, 64ULL, static_cast<uint8_t>(myRows), {1U, 1U, 3U, 4U});
                Cast<int8_t, half>(ubI8[64U], ubH[myElemsMain], RoundMode::CAST_RINT, 16ULL, static_cast<uint8_t>(myRows), {1U, 1U, 3U, 1U});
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
            DataCopyPad(yGm[static_cast<uint64_t>(myR0) * N + nOff], ubI8,
                {static_cast<uint16_t>(myRows), curN, 0U, N - curN, 0U});
            if (aivIdx == 0U) {
                FinishYScaleWait();
            }
            SetFlag<HardEvent::MTE3_S>(0);
            WaitFlag<HardEvent::MTE3_S>(0);
        }
    }
}

__aicore__ __attribute__((noinline, aligned(64))) static void RunAlignedGridTT(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR x1Scale, GM_ADDR x2Scale,
    GM_ADDR y, GM_ADDR yScale, GM_ADDR workspace,
    const QmsArgs& tdIn)
{
    const uint32_t M = tdIn.m;
    const uint32_t K = tdIn.k;
    const uint32_t N = tdIn.n;
    const uint32_t usedAic = tdIn.usedAic;
    const uint32_t aivNum = usedAic * 2U;
    constexpr uint64_t P_SLOT_ELEMS = 16512ULL;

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
                ComputeAligned1DRange(static_cast<uint64_t>(M) * N, aivIdx, aivNum, myStart, myCount);
                GlobalTensor<int8_t> yGm;
                yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y));
                LocalTensor<int32_t> ubZ(TPosition::VECCALC, 0U, 2048U);
                LocalTensor<int8_t> ubI8(TPosition::VECCALC, 0U, 8192U);
                Duplicate(ubZ, 0, 2048U);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                for (uint64_t done = 0ULL; done < myCount; done += 8192ULL) {
                    const uint32_t cnt = (myCount - done > 8192ULL) ? 8192U : static_cast<uint32_t>(myCount - done);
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

    GM_ADDR baseWs = GetRawWorkspace(workspace);
    GM_ADDR pAddr = baseWs;
    GM_ADDR amaxAddr = baseWs + GetAmaxOffsetBytes(tdIn);

    if ASCEND_IS_AIC {
        const uint32_t blkIdx = static_cast<uint32_t>(GetBlockIdx());
        if (blkIdx < usedAic) {
            GlobalTensor<int8_t> x1Gm, x2Gm;
            GlobalTensor<int32_t> pSlotGm;
            x1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1));
            x2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));
            pSlotGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pAddr));

            const QmsCoreTile tile = UnpackCoreTile(tdIn, blkIdx);
            const uint32_t mOff = tile.row;
            const uint32_t curM = tile.rows;
            const uint32_t nOff = tile.col;
            const uint32_t nKSteps = K >> 8U;
            const uint32_t phase = tile.phase;
            const uint32_t l0aLoop = curM >> 5U;

            if (curM == 128U && nKSteps >= 2U && nKSteps <= 4U) {
                LocalTensor<int8_t> l0A[2] = {
                    LocalTensor<int8_t>(TPosition::A2, 0U, 128U * 256U),
                    LocalTensor<int8_t>(TPosition::A2, 32768U, 128U * 256U)
                };
                LocalTensor<int8_t> l0B[2] = {
                    LocalTensor<int8_t>(TPosition::B2, 0U, 64U * 256U),
                    LocalTensor<int8_t>(TPosition::B2, 16384U, 64U * 256U)
                };
                LocalTensor<int32_t> l0C[2] = {
                    LocalTensor<int32_t>(TPosition::CO1, 0U, 128U * 64U),
                    LocalTensor<int32_t>(TPosition::CO1, 65536U, 128U * 64U)
                };

                const uint32_t l1B0Base = nKSteps * 32768U;
                const uint32_t l1B1Base = l1B0Base + nKSteps * 16384U;
                Nd2NzParams pA{1U, 256U, 128U, 0U, static_cast<uint16_t>(M), 256U, 1U, 0U};
                Nd2NzParams pB64{1U, 64U, 256U, 0U, static_cast<uint16_t>(K), 64U, 1U, 0U};

                const uint32_t preN = 2U;
                for (uint32_t s = 0U; s < preN; ++s) {
                    LocalTensor<int8_t> l1A(TPosition::A1, s * 32768U, 32768U);
                    LocalTensor<int8_t> l1B0(TPosition::B1, l1B0Base + s * 16384U, 16384U);
                    uint32_t kp = s + phase;
                    if (kp >= nKSteps) {
                        kp -= nKSteps;
                    }
                    const uint32_t kOff = kp * 256U;
                    DataCopy(l1A, x1Gm[static_cast<uint64_t>(kOff) * M + mOff], pA);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(s));
                    DataCopy(l1B0, x2Gm[static_cast<uint64_t>(nOff) * K + kOff], pB64);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + s));
                }

                LoadData2dTransposeParams pLA{0U, 8U, 1U, 0U, 7U, 0U};
                LoadData2DParams pLB64{0U, 32U, 1U, 0U, 0U, false, 0U};
                const uint32_t totalSteps = nKSteps * 2U;

                for (uint32_t s = 0U; s < nKSteps; ++s) {
                    const uint32_t l0Slot = s & 1U;
                    const event_t evL0 = static_cast<event_t>(l0Slot);
                    LocalTensor<int8_t> l1A(TPosition::A1, s * 32768U, 32768U);
                    LocalTensor<int8_t> l1B0(TPosition::B1, l1B0Base + s * 16384U, 16384U);

                    if (s >= 2U) {
                        WaitFlag<HardEvent::M_MTE1>(evL0);
                    }
                    WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(s));
                    #pragma unroll
                    for (uint32_t i = 0U; i < 4U; ++i) {
                        LoadDataWithTranspose(l0A[l0Slot][i * 8192U], l1A[i * 8192U], pLA);
                    }
                    WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + s));
                    LoadData(l0B[l0Slot], l1B0, pLB64);
                    SetFlag<HardEvent::MTE1_M>(evL0);

                    const uint32_t pf = s + 2U;
                    if (pf < nKSteps) {
                        LocalTensor<int8_t> pfA(TPosition::A1, pf * 32768U, 32768U);
                        LocalTensor<int8_t> pfB0(TPosition::B1, l1B0Base + pf * 16384U, 16384U);
                        uint32_t kpPf = pf + phase;
                        if (kpPf >= nKSteps) {
                            kpPf -= nKSteps;
                        }
                        const uint32_t kOff = kpPf * 256U;
                        DataCopy(pfA, x1Gm[static_cast<uint64_t>(kOff) * M + mOff], pA);
                        SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(pf));
                        DataCopy(pfB0, x2Gm[static_cast<uint64_t>(nOff) * K + kOff], pB64);
                        SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + pf));
                    } else {
                        const uint32_t b1Idx = pf - nKSteps;
                        LocalTensor<int8_t> pfB1(TPosition::B1, l1B1Base + b1Idx * 16384U, 16384U);
                        uint32_t kpPf = b1Idx + phase;
                        if (kpPf >= nKSteps) {
                            kpPf -= nKSteps;
                        }
                        const uint32_t kOff = kpPf * 256U;
                        DataCopy(pfB1, x2Gm[static_cast<uint64_t>(nOff + 64U) * K + kOff], pB64);
                        SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + b1Idx));
                    }

                    WaitFlag<HardEvent::MTE1_M>(evL0);
                    const uint8_t uf = (s + 1U == nKSteps) ? 3U : 0U;
                    MmadParams mm{128U, 64U, 256U, uf, false, (s == 0U)};
                    Mmad(l0C[0], l0A[l0Slot], l0B[l0Slot], mm);
                    SetFlag<HardEvent::M_MTE1>(evL0);
                }

                FixpipeParamsV220 fx0;
                fx0.nSize = 64U;
                fx0.mSize = 128U;
                fx0.srcStride = 128U;
                fx0.dstStride = 64U;
                fx0.quantPre = QuantMode_t::NoQuant;
                fx0.reluEn = false;
                fx0.ndNum = 1U;
                fx0.unitFlag = 3U;
                Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                    pSlotGm[static_cast<uint64_t>(blkIdx) * P_SLOT_ELEMS], l0C[0], fx0);
                CrossCoreSetFlag<0x2, PIPE_FIX>(8);

                for (uint32_t s = 0U; s < nKSteps; ++s) {
                    const uint32_t stepIdx = nKSteps + s;
                    const uint32_t l0Slot = stepIdx & 1U;
                    const event_t evL0 = static_cast<event_t>(l0Slot);
                    LocalTensor<int8_t> l1A(TPosition::A1, s * 32768U, 32768U);
                    LocalTensor<int8_t> l1B1(TPosition::B1, l1B1Base + s * 16384U, 16384U);

                    WaitFlag<HardEvent::M_MTE1>(evL0);
                    #pragma unroll
                    for (uint32_t i = 0U; i < 4U; ++i) {
                        LoadDataWithTranspose(l0A[l0Slot][i * 8192U], l1A[i * 8192U], pLA);
                    }
                    WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + s));
                    LoadData(l0B[l0Slot], l1B1, pLB64);
                    SetFlag<HardEvent::MTE1_M>(evL0);

                    const uint32_t pf = s + 2U;
                    if (pf < nKSteps) {
                        LocalTensor<int8_t> pfB1(TPosition::B1, l1B1Base + pf * 16384U, 16384U);
                        uint32_t kpPf = pf + phase;
                        if (kpPf >= nKSteps) {
                            kpPf -= nKSteps;
                        }
                        const uint32_t kOff = kpPf * 256U;
                        DataCopy(pfB1, x2Gm[static_cast<uint64_t>(nOff + 64U) * K + kOff], pB64);
                        SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + pf));
                    }

                    WaitFlag<HardEvent::MTE1_M>(evL0);
                    const uint8_t uf = (s + 1U == nKSteps) ? 3U : 0U;
                    MmadParams mm{128U, 64U, 256U, uf, false, (s == 0U)};
                    Mmad(l0C[1], l0A[l0Slot], l0B[l0Slot], mm);
                    if (stepIdx + 2U < totalSteps) {
                        SetFlag<HardEvent::M_MTE1>(evL0);
                    }
                }

                Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(
                    pSlotGm[static_cast<uint64_t>(blkIdx) * P_SLOT_ELEMS + 8192ULL], l0C[1], fx0);
                CrossCoreSetFlag<0x2, PIPE_FIX>(8);
                return;
            }

            LocalTensor<int8_t> l0A[2] = {
                LocalTensor<int8_t>(TPosition::A2, 0U, 128U * 256U),
                LocalTensor<int8_t>(TPosition::A2, 32768U, 128U * 256U)
            };
            LocalTensor<int8_t> l0B[2] = {
                LocalTensor<int8_t>(TPosition::B2, 0U, 128U * 256U),
                LocalTensor<int8_t>(TPosition::B2, 32768U, 128U * 256U)
            };
            LocalTensor<int32_t> l0C(TPosition::CO1, 0U, 128U * 128U);

            Nd2NzParams pA{1U, 256U, static_cast<uint16_t>(curM), 0U, static_cast<uint16_t>(M), 256U, 1U, 0U};
            Nd2NzParams pB{1U, 128U, 256U, 0U, static_cast<uint16_t>(K), 128U, 1U, 0U};

            const uint32_t preN = (nKSteps < 3U) ? nKSteps : 3U;
            for (uint32_t s = 0U; s < preN; ++s) {
                const uint32_t l1Off = s * 65536U;
                LocalTensor<int8_t> l1A(TPosition::A1, l1Off, 32768U);
                LocalTensor<int8_t> l1B(TPosition::B1, l1Off + 32768U, 32768U);
                uint32_t kp = s + phase;
                if (kp >= nKSteps) {
                    kp -= nKSteps;
                }
                const uint32_t kOff = kp * 256U;
                DataCopy(l1A, x1Gm[static_cast<uint64_t>(kOff) * M + mOff], pA);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(s));
                DataCopy(l1B, x2Gm[static_cast<uint64_t>(nOff) * K + kOff], pB);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + s));
            }

            LoadData2dTransposeParams pLA{0U, 8U, 1U, 0U, 7U, 0U};
            LoadData2DParams pLB{0U, 64U, 1U, 0U, 0U, false, 0U};

            for (uint32_t s = 0U; s < nKSteps; ++s) {
                const uint32_t l1Slot = s & 3U;
                const uint32_t l0Slot = s & 1U;
                const event_t evL0 = static_cast<event_t>(l0Slot);
                const uint32_t l1Off = l1Slot * 65536U;
                LocalTensor<int8_t> l1A(TPosition::A1, l1Off, 32768U);
                LocalTensor<int8_t> l1B(TPosition::B1, l1Off + 32768U, 32768U);

                if (s >= 2U) {
                    WaitFlag<HardEvent::M_MTE1>(evL0);
                }
                WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(l1Slot));
                for (uint32_t i = 0U; i < l0aLoop; ++i) {
                    LoadDataWithTranspose(l0A[l0Slot][i * 8192U], l1A[i * 8192U], pLA);
                }
                WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + l1Slot));
                LoadData(l0B[l0Slot], l1B, pLB);
                SetFlag<HardEvent::MTE1_M>(evL0);
                if (s + 4U < nKSteps) {
                    SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1Slot));
                }

                const uint32_t pf = s + 3U;
                if (pf < nKSteps) {
                    const uint32_t pfSlot = pf & 3U;
                    const uint32_t pfOff = pfSlot * 65536U;
                    LocalTensor<int8_t> pfA(TPosition::A1, pfOff, 32768U);
                    LocalTensor<int8_t> pfB(TPosition::B1, pfOff + 32768U, 32768U);
                    if (pf >= 4U) {
                        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(pfSlot));
                    }
                    uint32_t kpPf = pf + phase;
                    if (kpPf >= nKSteps) {
                        kpPf -= nKSteps;
                    }
                    const uint32_t kOff = kpPf * 256U;
                    DataCopy(pfA, x1Gm[static_cast<uint64_t>(kOff) * M + mOff], pA);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(pfSlot));
                    DataCopy(pfB, x2Gm[static_cast<uint64_t>(nOff) * K + kOff], pB);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(4U + pfSlot));
                }

                WaitFlag<HardEvent::MTE1_M>(evL0);
                const uint8_t uf = (s + 1U == nKSteps) ? 3U : 0U;
                MmadParams mm{static_cast<uint16_t>(curM), 128U, 256U, uf, false, (s == 0U)};
                Mmad(l0C, l0A[l0Slot], l0B[l0Slot], mm);
                if (s + 2U < nKSteps) {
                    SetFlag<HardEvent::M_MTE1>(evL0);
                }
            }

            FixpipeParamsV220 fx;
            fx.nSize = 128U;
            fx.mSize = static_cast<uint16_t>(curM);
            fx.srcStride = static_cast<uint16_t>(curM);
            fx.dstStride = 128U;
            fx.quantPre = QuantMode_t::NoQuant;
            fx.reluEn = false;
            fx.ndNum = 1U;
            fx.unitFlag = 3U;
            Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(pSlotGm[static_cast<uint64_t>(blkIdx) * P_SLOT_ELEMS], l0C, fx);
            CrossCoreSetFlag<0x2, PIPE_FIX>(8);
        }
        return;
    }

    if ASCEND_IS_AIV {
        const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
        if (aivIdx < aivNum) {
            const float mergedScale = MergedScaleFromBits(s1Bits, s2Bits);
            const uint32_t aicIdx = aivIdx >> 1U;
            const uint32_t subIdx = aivIdx & 1U;
            const QmsCoreTile tile = UnpackCoreTile(tdIn, aicIdx);
            const uint32_t mOff = tile.row;
            const uint32_t nOff = tile.col;
            const uint32_t curM = static_cast<uint32_t>(tile.rows);
            const uint32_t nKSteps = K >> 8U;
            const bool splitN2Wave = (curM == 128U && nKSteps >= 2U && nKSteps <= 4U);
            const uint32_t myRows = curM >> 1U;
            const uint32_t myCnt = myRows * 128U;
            const uint32_t halfCnt = myCnt >> 1U;
            const uint32_t hReps = halfCnt >> 7U;
            const uint16_t dstGapBlk = static_cast<uint16_t>((N - 128U) >> 5U);

            constexpr uint32_t MAX_HALF = 4096U;
            constexpr uint32_t MAX_CNT = 8192U;
            LocalTensor<int32_t> ubP[2] = {
                LocalTensor<int32_t>(TPosition::VECCALC, 256U, MAX_HALF),
                LocalTensor<int32_t>(TPosition::VECCALC, 16640U, MAX_HALF)
            };
            LocalTensor<float> ubT1(TPosition::VECCALC, 33280U, MAX_HALF);
            LocalTensor<float> ubT2(TPosition::VECCALC, 49920U, MAX_HALF);
            LocalTensor<float> ubZ(TPosition::VECCALC, 66304U, MAX_HALF);
            LocalTensor<half> ubH(TPosition::VECCALC, 82944U, MAX_HALF);
            LocalTensor<half> ubAccMaxH(TPosition::VECCALC, 91392U, MAX_HALF);
            LocalTensor<half> ubResU(TPosition::VECCALC, 99840U, MAX_CNT);
            LocalTensor<int8_t> ubI8(TPosition::VECCALC, 116480U, MAX_CNT);
            LocalTensor<int32_t> ubZ32(TPosition::VECCALC, 116480U, 2048U);
            LocalTensor<float> ubOne(TPosition::VECCALC, 124928U, 64U);
            LocalTensor<float> ubScalar(TPosition::VECCALC, 125440U, 128U);
            LocalTensor<float> ubTmp(TPosition::VECCALC, 125952U, 256U);

            GlobalTensor<int32_t> pSlotGm;
            GlobalTensor<int8_t> yGm;
            pSlotGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pAddr));
            yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y));

            Duplicate(ubOne, 1.0f, 8U);
            PipeBarrier<PIPE_V>();
            SetFullVecMask();

            if (splitN2Wave) {
                const uint64_t aicBase = static_cast<uint64_t>(aicIdx) * P_SLOT_ELEMS;
                const uint64_t subOff = static_cast<uint64_t>(subIdx) * 4096ULL;
                CrossCoreWaitFlag(8);
                DataCopy(ubP[0], pSlotGm[aicBase + subOff], 4096U);
                SetFlag<HardEvent::MTE2_V>(0);

                WaitFlag<HardEvent::MTE2_V>(0);
                RawCastI32ToF32NoMask(ubT1, ubP[0], 4096U);
                ComputeTileSigmoidMulPreRawPP4096(ubT1, ubT2, ubZ, ubH, mergedScale);
                ComputeTileSigmoidMulPostRawPP4096(ubT1, ubT2, ubZ, ubOne, ubH, ubResU[0U]);
                RawAbsF16NoMask(ubAccMaxH, ubResU[0U], 4096U);

                CrossCoreWaitFlag(8);
                DataCopy(ubP[1], pSlotGm[aicBase + 8192ULL + subOff], 4096U);
                SetFlag<HardEvent::MTE2_V>(1);
                WaitFlag<HardEvent::MTE2_V>(1);
                RawCastI32ToF32NoMask(ubT1, ubP[1], 4096U);
                ComputeTileSigmoidMulPreRawPP4096(ubT1, ubT2, ubZ, ubH, mergedScale);
                ComputeTileSigmoidMulPostRawPP4096(ubT1, ubT2, ubZ, ubOne, ubH, ubResU[4096U]);
                RawAbsMaxF16NoMask(ubAccMaxH, ubH, ubResU[4096U], 4096U);
                PipeBarrier<PIPE_V>();
            } else {
                const uint64_t slotBase = static_cast<uint64_t>(aicIdx) * P_SLOT_ELEMS + static_cast<uint64_t>(subIdx) * myCnt;
                CrossCoreWaitFlag(8);
                DataCopy(ubP[0], pSlotGm[slotBase], halfCnt);
                SetFlag<HardEvent::MTE2_V>(0);
                DataCopy(ubP[1], pSlotGm[slotBase + halfCnt], halfCnt);
                SetFlag<HardEvent::MTE2_V>(1);

                WaitFlag<HardEvent::MTE2_V>(0);
                RawCastI32ToF32NoMask(ubT1, ubP[0], halfCnt);
                RawFastBar32(halfCnt);
                ComputeTileSigmoidMulPreRawPP(ubT1, ubT2, ubZ, ubH, mergedScale, halfCnt);
                ComputeTileSigmoidMulPostRawPP(ubT1, ubT2, ubZ, ubOne, ubH, ubResU[0U], halfCnt);
                RawAbsF16NoMask(ubAccMaxH, ubResU[0U], halfCnt);

                WaitFlag<HardEvent::MTE2_V>(1);
                RawCastI32ToF32NoMask(ubT1, ubP[1], halfCnt);
                RawFastBar32(halfCnt);
                ComputeTileSigmoidMulPreRawPP(ubT1, ubT2, ubZ, ubH, mergedScale, halfCnt);
                ComputeTileSigmoidMulPostRawPP(ubT1, ubT2, ubZ, ubOne, ubH, ubResU[halfCnt], halfCnt);
                RawAbsMaxF16NoMask(ubAccMaxH, ubH, ubResU[halfCnt], halfCnt);
                PipeBarrier<PIPE_V>();
            }

            LocalTensor<half> ubTmpH = ubTmp.ReinterpretCast<half>();
            WholeReduceMax<half>(ubTmpH, ubAccMaxH, 128, static_cast<int32_t>(hReps), 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            PipeBarrier<PIPE_V>();
            uint64_t hm[2] = {(hReps >= 64U) ? ~0ULL : ((1ULL << hReps) - 1ULL), 0ULL};
            WholeReduceMax<half>(ubTmpH, ubTmpH, hm, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            const float globalMax = MergeHalfMaxOverlapCast(amaxAddr, ubTmpH, aivIdx, aivNum, ubP[0], ubT1, ubResU[0U], halfCnt);
            SetFullVecMask();

            float yScaleVal = 1.0f, invScaleAdj = 1.0f;
            bool useMulQuant = false;
            ComputeFastQuantParams(globalMax, yScaleVal, invScaleAdj, useMulQuant);
            if (aivIdx == 0U) {
                WriteYScaleNoWait(yScale, yScaleVal, ubScalar);
            }

            if (globalMax == 0.0f) {
                Duplicate(ubZ32, 0, myCnt >> 2U);
                PipeBarrier<PIPE_V>();
            } else if (splitN2Wave) {
                const float effInv = -invScaleAdj;
                const float effScale = -yScaleVal;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
                if (useMulQuant) {
                    __ubuf__ float* t1Ptr = reinterpret_cast<__ubuf__ float*>(ubT1.GetPhyAddr());
                    __ubuf__ float* zPtr = reinterpret_cast<__ubuf__ float*>(ubZ.GetPhyAddr());
                    __ubuf__ half* hPtr[2] = {
                        reinterpret_cast<__ubuf__ half*>(ubH.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ half*>(ubAccMaxH.GetPhyAddr())
                    };
                    vmuls(zPtr, t1Ptr, static_cast<float>(effInv), 64U, 1U, 1U, 8U, 8U);
                    vconv_f322f16o(hPtr[0], zPtr, 64U, 1U, 1U, 4U, 8U);
                    __ubuf__ half* uPtr1 = reinterpret_cast<__ubuf__ half*>(ubResU[4096U].GetPhyAddr());
                    vconv_f162f32(t1Ptr, uPtr1, 64U, 1U, 1U, 8U, 4U);
                    vmuls(zPtr, t1Ptr, static_cast<float>(effInv), 64U, 1U, 1U, 8U, 8U);
                    vconv_f322f16o(hPtr[1], zPtr, 64U, 1U, 1U, 4U, 8U);
                    PipeBarrier<PIPE_V>();
                    set_vector_mask(0ULL, ~0ULL);
                    vconv_f162s8r(reinterpret_cast<__ubuf__ int8_t*>(ubI8[0U].GetPhyAddr()), hPtr[0], 64U, 1U, 1U, 4U, 4U);
                    vconv_f162s8r(reinterpret_cast<__ubuf__ int8_t*>(ubI8[64U].GetPhyAddr()), hPtr[1], 64U, 1U, 1U, 4U, 4U);
                    SetFullVecMask();
                } else
#endif
                {
                    for (uint32_t ch = 0U; ch < 2U; ++ch) {
                        const uint32_t off = ch * 4096U;
                        Cast(ubT1, ubResU[off], RoundMode::CAST_NONE, 4096U);
                        PipeBarrier<PIPE_V>();
                        if (useMulQuant) {
                            Muls(ubZ, ubT1, effInv, 4096U);
                        } else {
                            ComputeExactQuotient(ubZ, ubT1, ubT2, effScale, 4096U);
                        }
                        PipeBarrier<PIPE_V>();
                        Cast(ubH, ubZ, RoundMode::CAST_ODD, 4096U);
                        PipeBarrier<PIPE_V>();
                        Cast<int8_t, half>(ubI8[ch * 64U], ubH, RoundMode::CAST_RINT, 64ULL, 64U, {1U, 1U, 4U, 4U});
                        PipeBarrier<PIPE_V>();
                    }
                }
            } else {
                for (uint32_t ch = 0U; ch < 2U; ++ch) {
                    const uint32_t off = ch * halfCnt;
                    if (useMulQuant) {
                        QuantizeMulFromF16Raw(ubI8[off], ubResU[off], ubT1, ubZ, ubH, invScaleAdj, halfCnt);
                    } else {
                        QuantizeExactFromF16(ubI8[off], ubResU[off], ubT1, ubZ, ubT2, ubH, yScaleVal, halfCnt);
                    }
                }
            }
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopy(yGm[static_cast<uint64_t>(mOff + subIdx * myRows) * N + nOff], ubI8,
                {static_cast<uint16_t>(myRows), 4U, 0U, dstGapBlk});
            if (aivIdx == 0U) {
                FinishYScaleWait();
            }
            SetFlag<HardEvent::MTE3_S>(0);
            WaitFlag<HardEvent::MTE3_S>(0);
        }
    }
}

__aicore__ __attribute__((noinline)) static void NtPreFallback(
    uint32_t t1Off, uint32_t zOff, uint32_t hOff, float mergedScale, uint32_t cnt)
{
    LocalTensor<float> ubT1(TPosition::VECCALC, t1Off, cnt);
    LocalTensor<float> ubZ(TPosition::VECCALC, zOff, cnt >> 1U);
    LocalTensor<half> ubH(TPosition::VECCALC, hOff, cnt);
    ComputeTileSigmoidMulPre(ubT1, ubZ, ubH, mergedScale, cnt);
    SetFullVecMask();
}

__aicore__ __attribute__((noinline)) static void NtPostFallback(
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

__aicore__ __attribute__((noinline)) static void NtZeroAiv(
    GM_ADDR y, GM_ADDR yScale, uint32_t M, uint32_t N, uint32_t aivNum, bool writeScale)
{
    if ASCEND_IS_AIV {
        const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
        if (aivIdx < aivNum) {
            if (aivIdx == 0U && writeScale) {
                LocalTensor<float> ubScalar(TPosition::VECCALC, 16384U, 128U);
                WriteYScaleNoWait(yScale, 1.0f, ubScalar);
            }
            uint64_t myStart = 0ULL, myCount = 0ULL;
            ComputeAligned1DRange(static_cast<uint64_t>(M) * N, aivIdx, aivNum, myStart, myCount);
            GlobalTensor<int8_t> yGm;
            yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y));
            LocalTensor<int32_t> ubZ(TPosition::VECCALC, 0U, 2048U);
            LocalTensor<int8_t> ubI8(TPosition::VECCALC, 0U, 8192U);
            Duplicate(ubZ, 0, 2048U);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            for (uint64_t done = 0ULL; done < myCount; done += 8192ULL) {
                const uint32_t cnt = (myCount - done > 8192ULL) ? 8192U : static_cast<uint32_t>(myCount - done);
                DataCopyPad(yGm[myStart + done], ubI8, {1U, cnt, 0U, 0U, 0U});
            }
            SetFlag<HardEvent::MTE3_S>(0);
            WaitFlag<HardEvent::MTE3_S>(0);
            if (aivIdx == 0U) {
                FinishYScaleWait();
            }
        }
    }
}

__aicore__ __attribute__((noinline)) static void NtPass2Exact(
    GM_ADDR y, uint32_t N, uint32_t nOff, uint32_t curN, uint32_t curNRem16,
    bool hasRem, uint32_t r0_0, uint32_t r0_1, uint32_t rows0, uint32_t rows1,
    float yScaleVal)
{
    const float effScale = -yScaleVal;
    const uint32_t rowStrideI8 = hasRem ? 160U : 128U;
    const uint8_t dstRepI8 = static_cast<uint8_t>(rowStrideI8 >> 5U);
    const uint32_t srcGapBlk = (rowStrideI8 - ((curN + 31U) & ~31U)) >> 5U;
    constexpr uint32_t P2_CHUNK = 4096U;
    const uint32_t wR0[2] = {r0_0, r0_1};
    const uint32_t wRows[2] = {rows0, rows1};

    GlobalTensor<int8_t> yGm;
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y));
    LocalTensor<int8_t> ubI8[2] = {
        LocalTensor<int8_t>(TPosition::VECCALC, 0U, 10240U),
        LocalTensor<int8_t>(TPosition::VECCALC, 10496U, 10240U)
    };
    LocalTensor<float> ubP2T1(TPosition::VECCALC, 21248U, P2_CHUNK);
    LocalTensor<float> ubP2Z(TPosition::VECCALC, 37888U, P2_CHUNK);
    LocalTensor<float> ubP2YS(TPosition::VECCALC, 54528U, P2_CHUNK);
    LocalTensor<half> ubP2H(TPosition::VECCALC, 71168U, P2_CHUNK);
    LocalTensor<half> ubResUMain(TPosition::VECCALC, 93696U, 16384U);
    LocalTensor<half> ubResURem(TPosition::VECCALC, 126464U, 4096U);

    SetFlag<HardEvent::MTE3_V>(0);
    SetFlag<HardEvent::MTE3_V>(1);
    for (uint32_t w = 0U; w < 2U; ++w) {
        const uint32_t yb = w & 1U;
        const uint32_t myR0 = wR0[w];
        const uint32_t myRows = wRows[w];
        WaitFlag<HardEvent::MTE3_V>(yb);
        for (uint32_t r0 = 0U; r0 < myRows; r0 += 32U) {
            const uint32_t bRows = (myRows - r0 > 32U) ? 32U : (myRows - r0);
            const uint32_t cnt = bRows * 128U;
            Cast(ubP2T1, ubResUMain[w * 8192U + r0 * 128U], RoundMode::CAST_NONE, cnt);
            PipeBarrier<PIPE_V>();
            ComputeExactQuotient(ubP2Z, ubP2T1, ubP2YS, effScale, cnt);
            PipeBarrier<PIPE_V>();
            Cast(ubP2H, ubP2Z, RoundMode::CAST_ODD, cnt);
            PipeBarrier<PIPE_V>();
            Cast<int8_t, half>(ubI8[yb][r0 * rowStrideI8], ubP2H, RoundMode::CAST_RINT,
                128ULL, static_cast<uint8_t>(bRows), {1U, 1U, dstRepI8, 8U});
            PipeBarrier<PIPE_V>();
        }
        if (hasRem) {
            const uint32_t remElems = myRows * curNRem16;
            Cast(ubP2T1, ubResURem[w * 2048U], RoundMode::CAST_NONE, remElems);
            PipeBarrier<PIPE_V>();
            ComputeExactQuotient(ubP2Z, ubP2T1, ubP2YS, effScale, remElems);
            PipeBarrier<PIPE_V>();
            Cast(ubP2H, ubP2Z, RoundMode::CAST_ODD, remElems);
            PipeBarrier<PIPE_V>();
            Cast<int8_t, half>(ubI8[yb][128U], ubP2H, RoundMode::CAST_RINT,
                static_cast<uint64_t>(curNRem16), static_cast<uint8_t>(myRows),
                {1U, 1U, dstRepI8, static_cast<uint8_t>(curNRem16 >> 4U)});
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_MTE3>(yb);
        WaitFlag<HardEvent::V_MTE3>(yb);
        DataCopyPad(yGm[static_cast<uint64_t>(myR0) * N + nOff], ubI8[yb],
            {static_cast<uint16_t>(myRows), curN, srcGapBlk, N - curN, 0U});
        SetFlag<HardEvent::MTE3_V>(yb);
    }
    WaitFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(1);
}

__aicore__ inline void NtPreRawPP(
    LocalTensor<float>& ubT1, LocalTensor<float>& ubT2, LocalTensor<float>& ubZ, LocalTensor<half>& ubH,
    float mergedScale, uint32_t cnt)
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
            vmuls(t1, t1, -mergedScale, rep64, 1U, 1U, 8U, 8U);
            RawFastBar32(cnt);
            vconv_f322f16r(negH, t1, rep64, 1U, 1U, 4U, 8U);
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
    NtPreFallback(33280U, 66304U, 75264U, mergedScale, cnt);
}

__aicore__ inline void NtPostRawPP(
    LocalTensor<float>& ubT1, LocalTensor<float>& ubT2, LocalTensor<float>& ubZ,
    LocalTensor<float>& ubOne, LocalTensor<half>& ubH, const LocalTensor<half>& dstU,
    uint32_t cnt, uint32_t uOff)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
    if (((cnt & 127U) == 0U) && (cnt <= 8192U)) {
        if ASCEND_IS_AIV {
            const uint8_t rep128 = static_cast<uint8_t>(cnt >> 7U);
            const uint32_t offB = cnt >> 1U;
            __ubuf__ float* t1 = reinterpret_cast<__ubuf__ float*>(ubT1.GetPhyAddr());
            __ubuf__ float* t2 = reinterpret_cast<__ubuf__ float*>(ubT2.GetPhyAddr());
            __ubuf__ float* one = reinterpret_cast<__ubuf__ float*>(ubOne.GetPhyAddr());
            __ubuf__ half* negH = reinterpret_cast<__ubuf__ half*>(ubZ.GetPhyAddr());
            __ubuf__ half* h = reinterpret_cast<__ubuf__ half*>(ubH.GetPhyAddr());
            __ubuf__ half* u = reinterpret_cast<__ubuf__ half*>(dstU.GetPhyAddr());
            vdiv(t2, one, t1, rep128, 1U, 0U, 1U, 8U, 0U, 8U);
            vdiv(t2 + offB, one, t1 + offB, rep128, 1U, 0U, 1U, 8U, 0U, 8U);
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
    NtPostFallback(33280U, 49920U, 66304U, 92416U, 75264U, uOff, cnt);
}

__aicore__ __attribute__((noinline, aligned(64))) static void RunDirect2WaveNT(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR x1Scale, GM_ADDR x2Scale,
    GM_ADDR y, GM_ADDR yScale, GM_ADDR workspace,
    const QmsArgs& tdIn)
{
    const uint32_t M = tdIn.m;
    const uint32_t K = tdIn.k;
    const uint32_t N = tdIn.n;
    const uint32_t KPAD = tdIn.kPad;
    constexpr bool usePad = false;
    const uint32_t USED_AIC = tdIn.usedAic;
    const uint32_t AIV_NUM = USED_AIC * 2U;
    constexpr uint64_t P_SLOT_ELEMS = 20608ULL;
    constexpr uint64_t P_AIC_STRIDE = 41344ULL;

    uint32_t s1Bits = 0U, s2Bits = 0U;
    if (ReadScaleBitsCheckZero(x1Scale, x2Scale, s1Bits, s2Bits)) {
        NtZeroAiv(y, yScale, M, N, AIV_NUM, true);
        return;
    }

    GM_ADDR baseWs = GetRawWorkspace(workspace);
    GM_ADDR x1PadAddr = baseWs;
    GM_ADDR x2PadAddr = baseWs + GetX2PadOffsetBytes(tdIn);
    GM_ADDR pAddr = baseWs + GetPOffsetBytes(tdIn);
    GM_ADDR amaxAddr = baseWs + GetAmaxOffsetBytes(tdIn);

    if (usePad) {
        if ASCEND_IS_AIV {
            const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
            if (aivIdx < AIV_NUM) {
                PadTwoMatricesToL2Aiv(x1, x1PadAddr, M, K, KPAD, x2, x2PadAddr, N, K, KPAD, aivIdx, AIV_NUM);
                SyncAllAivToAllAic_Aiv();
            }
        }
        if ASCEND_IS_AIC {
            const uint32_t blkIdx = static_cast<uint32_t>(GetBlockIdx());
            if (blkIdx < USED_AIC) {
                SyncAllAivToAllAic_Aic();
            }
        }
    }

    if ASCEND_IS_AIC {
        const uint32_t blkIdx = static_cast<uint32_t>(GetBlockIdx());
        if (blkIdx < USED_AIC) {
            GlobalTensor<int8_t> x1Gm, x2Gm;
            GlobalTensor<int32_t> pSlotGm;
            x1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(usePad ? x1PadAddr : x1));
            x2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(usePad ? x2PadAddr : x2));
            pSlotGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pAddr));

            const uint32_t kStride = usePad ? KPAD : K;
            const QmsCoreTile tile = UnpackCoreTile(tdIn, blkIdx);
            const uint32_t mOff0 = tile.row, mOff1 = tile.nextRow, nOff = tile.col;
            const uint16_t curM1 = tile.rows, curN = tile.cols;
            const uint16_t curN16 = static_cast<uint16_t>((curN + 15U) & ~15U);
            const uint32_t nAllFra = curN16 >> 4U;
            const uint16_t curNMain = (curN > 128U) ? 128U : curN;
            const uint16_t curNMain16 = static_cast<uint16_t>((curNMain + 15U) & ~15U);
            const bool hasRem = (curN > 128U);
            const uint16_t curNRem = hasRem ? static_cast<uint16_t>(curN - 128U) : 0U;
            const uint16_t curNRem16 = static_cast<uint16_t>((curNRem + 15U) & ~15U);

            const uint16_t kLoad = static_cast<uint16_t>(usePad ? KPAD : K);
            const uint32_t kBlocks = KPAD >> 5U;
            const uint32_t nSlabs1 = (KPAD > 384U) ? 3U : 2U;
            uint32_t kBlkOff[3] = {0U, 6U, 12U};
            uint8_t kBlkCnt[3] = {6U, 0U, 0U};
            if (nSlabs1 == 2U) {
                kBlkCnt[1] = static_cast<uint8_t>(kBlocks - 6U);
            } else {
                kBlkCnt[1] = 6U;
                kBlkCnt[2] = static_cast<uint8_t>(kBlocks - 12U);
            }
            const uint32_t nMainFra = static_cast<uint32_t>(curNMain16) >> 4U;
            const uint32_t nRemFra  = static_cast<uint32_t>(curNRem16) >> 4U;

            LocalTensor<int8_t> l1A0(TPosition::A1, 0U, 69632U);
            LocalTensor<int8_t> l1BM(TPosition::B1, 69632U, 69632U);
            LocalTensor<int8_t> l1A1(TPosition::A1, 139264U, 69632U);
            LocalTensor<int8_t> l1BR(TPosition::B1, 208896U, 17408U);
            LocalTensor<int8_t> l0A[2] = {
                LocalTensor<int8_t>(TPosition::A2, 0U, 24576U),
                LocalTensor<int8_t>(TPosition::A2, 24576U, 24576U)
            };
            LocalTensor<int8_t> l0B[2] = {
                LocalTensor<int8_t>(TPosition::B2, 0U, 24576U),
                LocalTensor<int8_t>(TPosition::B2, 24576U, 24576U)
            };
            LocalTensor<int32_t> l0CM[2] = {
                LocalTensor<int32_t>(TPosition::CO1, 0U, 16384U),
                LocalTensor<int32_t>(TPosition::CO1, 65536U, 16384U)
            };
            LocalTensor<int32_t> l0CR[2] = {
                LocalTensor<int32_t>(TPosition::CO1, 0U, 4096U),
                LocalTensor<int32_t>(TPosition::CO1, 16384U, 4096U)
            };

            Nd2NzParams pA0{1U, 128U, kLoad, 0U, kLoad, 128U, 1U, 0U};
            Nd2NzParams pBM{1U, curNMain, kLoad, 0U, kLoad, curNMain16, 1U, 0U};
            if (tile.phase == 0U) {
                DataCopy(l1A0, x1Gm[static_cast<uint64_t>(mOff0) * kLoad], pA0);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                DataCopy(l1BM, x2Gm[static_cast<uint64_t>(nOff) * kLoad], pBM);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
            } else {
                DataCopy(l1BM, x2Gm[static_cast<uint64_t>(nOff) * kLoad], pBM);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                DataCopy(l1A0, x1Gm[static_cast<uint64_t>(mOff0) * kLoad], pA0);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            }

            uint32_t stepIdx = 0U;

            for (uint32_t w = 0U; w < 2U; ++w) {
                const uint16_t curM = (w == 0U) ? 128U : curM1;
                const uint16_t curM16 = static_cast<uint16_t>((curM + 15U) & ~15U);
                LocalTensor<int8_t>& l1A = (w == 0U) ? l1A0 : l1A1;

                WaitFlag<HardEvent::MTE2_MTE1>(w == 0U ? EVENT_ID0 : EVENT_ID2);
                for (uint32_t s = 0U; s < nSlabs1; ++s, ++stepIdx) {
                    const uint32_t l0Slot = stepIdx & 1U;
                    const event_t evL0 = static_cast<event_t>(l0Slot);
                    const uint8_t kFra = kBlkCnt[s];
                    const uint32_t kOffB = kBlkOff[s];
                    const uint32_t dstStepA = static_cast<uint32_t>(kFra) * 512U;

                    if (stepIdx >= 2U) {
                        WaitFlag<HardEvent::M_MTE1>(evL0);
                    }
                    LoadData2DParams pLA{0U, kFra, 8U, 0U, 0U, false, 0U};
                    #pragma unroll
                    for (uint32_t mi = 0U; mi < 8U; ++mi) {
                        LoadData(l0A[l0Slot][mi * dstStepA], l1A[kOffB * 4096U + mi * 512U], pLA);
                    }
                    if (w == 0U && s == 0U) {
                        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                        Nd2NzParams pA1{1U, curM1, kLoad, 0U, kLoad, 128U, 1U, 0U};
                        DataCopy(l1A1, x1Gm[static_cast<uint64_t>(mOff1) * kLoad], pA1);
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                        if (hasRem) {
                            Nd2NzParams pBR{1U, curNRem, kLoad, 0U, kLoad, curNRem16, 1U, 0U};
                            DataCopy(l1BR, x2Gm[static_cast<uint64_t>(nOff + 128U) * kLoad], pBR);
                            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                        }
                    }
                    LoadData2DParams pLBM{0U, static_cast<uint8_t>(kFra * nMainFra), 1U, 0U, 0U, false, 0U};
                    LoadData(l0B[l0Slot], l1BM[kOffB * nMainFra * 512U], pLBM);
                    SetFlag<HardEvent::MTE1_M>(evL0);

                    WaitFlag<HardEvent::MTE1_M>(evL0);
                    const uint8_t uf = (s + 1U == nSlabs1) ? 3U : 0U;
                    MmadParams mm{curM, curNMain16, static_cast<uint16_t>(static_cast<uint32_t>(kFra) << 5U), uf, false, (s == 0U)};
                    Mmad(l0CM[w], l0A[l0Slot], l0B[l0Slot], mm);
                    SetFlag<HardEvent::M_MTE1>(evL0);
                }

                const uint64_t slotBase = static_cast<uint64_t>(blkIdx) * P_AIC_STRIDE + static_cast<uint64_t>(w) * P_SLOT_ELEMS;
                FixpipeParamsV220 fxM;
                fxM.nSize = curNMain16;
                fxM.mSize = curM;
                fxM.srcStride = curM16;
                fxM.dstStride = 128U;
                fxM.quantPre = QuantMode_t::NoQuant;
                fxM.reluEn = false;
                fxM.ndNum = 1U;
                fxM.unitFlag = 3U;
                Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(pSlotGm[slotBase], l0CM[w], fxM);
                if (w == 0U && hasRem) {
                    SetFlag<HardEvent::FIX_M>(EVENT_ID0);
                }
                CrossCoreSetFlag<0x2, PIPE_FIX>(8);
            }

            if (hasRem) {
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                for (uint32_t w = 0U; w < 2U; ++w) {
                    const uint16_t curM = (w == 0U) ? 128U : curM1;
                    const uint16_t curM16 = static_cast<uint16_t>((curM + 15U) & ~15U);
                    LocalTensor<int8_t>& l1A = (w == 0U) ? l1A0 : l1A1;
                    for (uint32_t s = 0U; s < nSlabs1; ++s, ++stepIdx) {
                        const uint32_t l0Slot = stepIdx & 1U;
                        const event_t evL0 = static_cast<event_t>(l0Slot);
                        const uint8_t kFra = kBlkCnt[s];
                        const uint32_t kOffB = kBlkOff[s];
                        const uint32_t dstStepA = static_cast<uint32_t>(kFra) * 512U;

                        WaitFlag<HardEvent::M_MTE1>(evL0);
                        LoadData2DParams pLA{0U, kFra, 8U, 0U, 0U, false, 0U};
                        #pragma unroll
                        for (uint32_t mi = 0U; mi < 8U; ++mi) {
                            LoadData(l0A[l0Slot][mi * dstStepA], l1A[kOffB * 4096U + mi * 512U], pLA);
                        }
                        LoadData2DParams pLBR{0U, static_cast<uint8_t>(kFra * nRemFra), 1U, 0U, 0U, false, 0U};
                        LoadData(l0B[l0Slot], l1BR[kOffB * nRemFra * 512U], pLBR);
                        SetFlag<HardEvent::MTE1_M>(evL0);

                        WaitFlag<HardEvent::MTE1_M>(evL0);
                        if (w == 0U && s == 0U) {
                            WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
                        }
                        const uint8_t uf = (s + 1U == nSlabs1) ? 3U : 0U;
                        MmadParams mmR{curM, curNRem16, static_cast<uint16_t>(static_cast<uint32_t>(kFra) << 5U), uf, false, (s == 0U)};
                        Mmad(l0CR[w], l0A[l0Slot], l0B[l0Slot], mmR);
                        if ((s + 1U < nSlabs1) && ((static_cast<uint32_t>(curM16) >> 4U) * nRemFra < 10U)) {
                            PipeBarrier<PIPE_M>();
                        }
                        SetFlag<HardEvent::M_MTE1>(evL0);
                    }

                    const uint64_t slotBase = static_cast<uint64_t>(blkIdx) * P_AIC_STRIDE + static_cast<uint64_t>(w) * P_SLOT_ELEMS;
                    FixpipeParamsV220 fxR;
                    fxR.nSize = curNRem16;
                    fxR.mSize = curM;
                    fxR.srcStride = curM16;
                    fxR.dstStride = curNRem16;
                    fxR.quantPre = QuantMode_t::NoQuant;
                    fxR.reluEn = false;
                    fxR.ndNum = 1U;
                    fxR.unitFlag = 3U;
                    Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(pSlotGm[slotBase + 16384ULL], l0CR[w], fxR);
                    CrossCoreSetFlag<0x2, PIPE_FIX>(7);
                }
            }
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
        }
        return;
    }

    if ASCEND_IS_AIV {
        const uint32_t aivIdx = static_cast<uint32_t>(GetBlockIdx());
        if (aivIdx < AIV_NUM) {
            const float mergedScale = MergedScaleFromBits(s1Bits, s2Bits);
            const uint32_t aicIdx = aivIdx >> 1U;
            const uint32_t subIdx = aivIdx & 1U;
            const QmsCoreTile tile = UnpackCoreTile(tdIn, aicIdx);
            const uint32_t nOff = tile.col, curN = tile.cols;
            const uint32_t curNMain = (curN > 128U) ? 128U : curN;
            const bool hasRem = (curN > 128U);
            const uint32_t curNRem = hasRem ? (curN - 128U) : 0U;
            const uint32_t curNRem16 = (curNRem + 15U) & ~15U;

            constexpr uint32_t W_CHUNK = 4096U;
            LocalTensor<int32_t> ubP[2] = {
                LocalTensor<int32_t>(TPosition::VECCALC, 256U, W_CHUNK),
                LocalTensor<int32_t>(TPosition::VECCALC, 16640U, W_CHUNK)
            };
            LocalTensor<float> ubT1(TPosition::VECCALC, 33280U, W_CHUNK);
            LocalTensor<float> ubT2(TPosition::VECCALC, 49920U, W_CHUNK);
            LocalTensor<float> ubZ(TPosition::VECCALC, 66304U, W_CHUNK >> 1U);
            LocalTensor<half> ubH(TPosition::VECCALC, 75264U, W_CHUNK);
            LocalTensor<half> ubAccMaxH(TPosition::VECCALC, 83712U, W_CHUNK);
            LocalTensor<float> ubOne(TPosition::VECCALC, 92416U, 64U);
            LocalTensor<float> ubScalar(TPosition::VECCALC, 92672U, 128U);
            LocalTensor<float> ubTmp(TPosition::VECCALC, 93184U, 256U);
            LocalTensor<half> ubResUMain(TPosition::VECCALC, 93696U, 16384U);
            LocalTensor<half> ubResURem(TPosition::VECCALC, 126464U, 4096U);

            GlobalTensor<int32_t> pSlotGm;
            GlobalTensor<int8_t> yGm;
            pSlotGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pAddr));
            yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y));

            Duplicate(ubOne, 1.0f, 8U);
            Duplicate(ubAccMaxH, static_cast<half>(0.0f), W_CHUNK);
            PipeBarrier<PIPE_V>();
            SetFullVecMask();

            uint32_t wR0[2];
            uint32_t wRows[2];
            uint64_t wMainBase[2];
            uint64_t wRemBase[2];
            #pragma unroll
            for (uint32_t w = 0U; w < 2U; ++w) {
                const uint32_t mOff = w ? tile.nextRow : tile.row;
                const uint32_t curM = w ? tile.rows : 128U;
                const uint32_t halfM = curM >> 1U;
                const uint32_t myRLocal = (subIdx == 0U) ? 0U : halfM;
                wR0[w] = mOff + myRLocal;
                wRows[w] = (subIdx == 0U) ? halfM : (curM - halfM);
                const uint64_t slotBase = static_cast<uint64_t>(aicIdx) * P_AIC_STRIDE + static_cast<uint64_t>(w) * P_SLOT_ELEMS;
                wMainBase[w] = slotBase + static_cast<uint64_t>(myRLocal) * 128ULL;
                wRemBase[w] = slotBase + 16384ULL + static_cast<uint64_t>(myRLocal) * curNRem16;
            }

            SetFlag<HardEvent::V_MTE2>(0);
            SetFlag<HardEvent::V_MTE2>(1);

            uint32_t curSlot = 0U;
            CrossCoreWaitFlag(8);
            WaitFlag<HardEvent::V_MTE2>(0);
            DataCopy(ubP[0], pSlotGm[wMainBase[0]], 4096U);
            SetFlag<HardEvent::MTE2_V>(0);

            for (uint32_t w = 0U; w < 2U; ++w) {
                const uint32_t myRows = wRows[w];
                const uint32_t bRows1 = myRows - 32U;
                for (uint32_t cid = 0U; cid < 2U; ++cid) {
                    const uint32_t nextSlot = curSlot ^ 1U;
                    const uint32_t bRows = (cid == 0U) ? 32U : bRows1;
                    const uint32_t cnt = bRows * 128U;
                    if (cid == 0U) {
                        WaitFlag<HardEvent::V_MTE2>(nextSlot);
                        DataCopy(ubP[nextSlot], pSlotGm[wMainBase[w] + 4096ULL], bRows1 * 128U);
                        SetFlag<HardEvent::MTE2_V>(nextSlot);
                    } else if (w == 1U && hasRem) {
                        CrossCoreWaitFlag(7);
                        WaitFlag<HardEvent::V_MTE2>(nextSlot);
                        DataCopy(ubP[nextSlot], pSlotGm[wRemBase[0]], wRows[0] * curNRem16);
                        SetFlag<HardEvent::MTE2_V>(nextSlot);
                    }

                    WaitFlag<HardEvent::MTE2_V>(curSlot);
                    RawCastI32ToF32NoMask(ubT1, ubP[curSlot], cnt);
                    SetFlag<HardEvent::V_MTE2>(curSlot);
                    RawFastBar32(cnt);
                    NtPreRawPP(ubT1, ubT2, ubZ, ubH, mergedScale, cnt);

                    if (cid == 1U && w == 0U) {
                        CrossCoreWaitFlag(8);
                        WaitFlag<HardEvent::V_MTE2>(nextSlot);
                        DataCopy(ubP[nextSlot], pSlotGm[wMainBase[1]], 4096U);
                        SetFlag<HardEvent::MTE2_V>(nextSlot);
                    }

                    const uint32_t uElemOff = w * 8192U + cid * 4096U;
                    LocalTensor<half> dstU = ubResUMain[uElemOff];
                    NtPostRawPP(ubT1, ubT2, ubZ, ubOne, ubH, dstU, cnt, 93696U + uElemOff * 2U);
                    if (curNMain < 128U) {
                        Abs(ubH, dstU, cnt);
                        PipeBarrier<PIPE_V>();
                        uint64_t mLow[2] = {
                            (curNMain < 64U) ? (~0ULL << curNMain) : 0ULL,
                            (curNMain <= 64U) ? ~0ULL : (~0ULL << (curNMain - 64U))
                        };
                        Duplicate<half>(ubH, static_cast<half>(0.0f), mLow, static_cast<uint8_t>(bRows), 1, 8);
                        PipeBarrier<PIPE_V>();
                        Max(ubAccMaxH, ubAccMaxH, ubH, cnt);
                        SetFullVecMask();
                    } else {
                        RawAbsMaxF16NoMask(ubAccMaxH, ubH, dstU, cnt);
                    }
                    curSlot = nextSlot;
                }
            }
            if (hasRem) {
                for (uint32_t w = 0U; w < 2U; ++w) {
                    const uint32_t nextSlot = curSlot ^ 1U;
                    const uint32_t myRows = wRows[w];
                    const uint32_t remElems = myRows * curNRem16;
                    const uint32_t remCnt = (remElems + 63U) & ~63U;
                    if (w == 0U) {
                        CrossCoreWaitFlag(7);
                        WaitFlag<HardEvent::V_MTE2>(nextSlot);
                        DataCopy(ubP[nextSlot], pSlotGm[wRemBase[1]], wRows[1] * curNRem16);
                        SetFlag<HardEvent::MTE2_V>(nextSlot);
                    }

                    WaitFlag<HardEvent::MTE2_V>(curSlot);
                    if (remElems < remCnt) {
                        Duplicate(ubP[curSlot][remElems], 0, remCnt - remElems);
                        PipeBarrier<PIPE_V>();
                    }
                    SetFullVecMask();
                    if ((remCnt & 127U) == 0U) {
                        RawCastI32ToF32NoMask(ubT1, ubP[curSlot], remCnt);
                        SetFlag<HardEvent::V_MTE2>(curSlot);
                        RawFastBar32(remCnt);
                    } else {
                        Cast(ubT1, ubP[curSlot], RoundMode::CAST_NONE, remCnt);
                        SetFlag<HardEvent::V_MTE2>(curSlot);
                        PipeBarrier<PIPE_V>();
                    }
                    NtPreRawPP(ubT1, ubT2, ubZ, ubH, mergedScale, remCnt);

                    LocalTensor<half> dstR = ubResURem[w * 2048U];
                    NtPostRawPP(ubT1, ubT2, ubZ, ubOne, ubH, dstR, remCnt, 126464U + w * 4096U);
                    Abs(ubH, dstR, remCnt);
                    PipeBarrier<PIPE_V>();
                    if (curNRem < curNRem16) {
                        if (curNRem16 == 16U) {
                            const uint64_t m16 = (~0ULL << curNRem) & 0xFFFFULL;
                            const uint64_t m64 = m16 | (m16 << 16U) | (m16 << 32U) | (m16 << 48U);
                            uint64_t m128[2] = {m64, m64};
                            Duplicate<half>(ubH, static_cast<half>(0.0f), m128, static_cast<uint8_t>((myRows + 7U) >> 3U), 1, 8);
                        } else {
                            const uint64_t m32 = (~0ULL << curNRem) & 0xFFFFFFFFULL;
                            const uint64_t m64 = m32 | (m32 << 32U);
                            uint64_t m128[2] = {m64, m64};
                            Duplicate<half>(ubH, static_cast<half>(0.0f), m128, static_cast<uint8_t>((myRows + 3U) >> 2U), 1, 8);
                        }
                        PipeBarrier<PIPE_V>();
                    }
                    Max(ubAccMaxH, ubAccMaxH, ubH, remCnt);
                    curSlot = nextSlot;
                }
            }
            PipeBarrier<PIPE_V>();

            WaitFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(1);

            constexpr uint32_t P2_CHUNK = 4096U;
            LocalTensor<float> ubP2T1(TPosition::VECCALC, 21248U, P2_CHUNK);
            LocalTensor<float> ubP2Z(TPosition::VECCALC, 37888U, P2_CHUNK);
            LocalTensor<half> ubP2H(TPosition::VECCALC, 71168U, P2_CHUNK);

            LocalTensor<half> ubTmpH = ubTmp.ReinterpretCast<half>();
            WholeReduceMax<half>(ubTmpH, ubAccMaxH, 128, 32, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            PipeBarrier<PIPE_V>();
            uint64_t hm32[2] = {(1ULL << 32U) - 1ULL, 0ULL};
            WholeReduceMax<half>(ubTmpH, ubTmpH, hm32, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            const float globalMax = MergeHalfMaxOverlapCast(amaxAddr, ubTmpH, aivIdx, AIV_NUM, ubP[0], ubP2T1, ubResUMain[0U], 4096U);

            float yScaleVal = 1.0f, invScaleAdj = 1.0f;
            bool useMulQuant = false;
            ComputeFastQuantParams(globalMax, yScaleVal, invScaleAdj, useMulQuant);
            if (aivIdx == 0U) {
                WriteYScaleNoWait(yScale, yScaleVal, ubScalar);
            }

            if (globalMax == 0.0f) {
                NtZeroAiv(y, yScale, M, N, AIV_NUM, false);
                return;
            }
            if (!useMulQuant) {
                NtPass2Exact(y, N, nOff, curN, curNRem16, hasRem, wR0[0], wR0[1], wRows[0], wRows[1], yScaleVal);
                if (aivIdx == 0U) {
                    FinishYScaleWait();
                }
                return;
            }

            const uint32_t rowStrideI8 = hasRem ? 160U : 128U;
            const uint8_t dstRepI8 = static_cast<uint8_t>(rowStrideI8 >> 5U);
            const uint32_t srcGapBlk = (rowStrideI8 - ((curN + 31U) & ~31U)) >> 5U;

            LocalTensor<int8_t> ubI8[2] = {
                LocalTensor<int8_t>(TPosition::VECCALC, 0U, 10240U),
                LocalTensor<int8_t>(TPosition::VECCALC, 10496U, 10240U)
            };

            const float effInv = -invScaleAdj;

            SetFlag<HardEvent::MTE3_V>(0);
            SetFlag<HardEvent::MTE3_V>(1);
            for (uint32_t w = 0U; w < 2U; ++w) {
                const uint32_t yb = w & 1U;
                const uint32_t myR0 = wR0[w];
                const uint32_t myRows = wRows[w];
                WaitFlag<HardEvent::MTE3_V>(yb);

                SetFullVecMask();
                for (uint32_t r0 = 0U; r0 < myRows; r0 += 32U) {
                    const uint32_t bRows = (myRows - r0 > 32U) ? 32U : (myRows - r0);
                    const uint32_t cnt = bRows * 128U;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
                    {
                        const uint8_t rep64 = static_cast<uint8_t>(cnt >> 6U);
                        __ubuf__ half* uPtr = reinterpret_cast<__ubuf__ half*>(ubResUMain[w * 8192U + r0 * 128U].GetPhyAddr());
                        __ubuf__ float* t1Ptr = reinterpret_cast<__ubuf__ float*>(ubP2T1.GetPhyAddr());
                        __ubuf__ float* zPtr = reinterpret_cast<__ubuf__ float*>(ubP2Z.GetPhyAddr());
                        __ubuf__ half* hPtr = reinterpret_cast<__ubuf__ half*>(ubP2H.GetPhyAddr());
                        if (w > 0U || r0 > 0U) {
                            vconv_f162f32(t1Ptr, uPtr, rep64, 1U, 1U, 8U, 4U);
                            RawFastBar32(cnt);
                        }
                        vmuls(zPtr, t1Ptr, static_cast<float>(effInv), rep64, 1U, 1U, 8U, 8U);
                        RawFastBar32(cnt);
                        vconv_f322f16o(hPtr, zPtr, rep64, 1U, 1U, 4U, 8U);
                        RawFastBar32(cnt);
                        vconv_f162s8r(reinterpret_cast<__ubuf__ int8_t*>(ubI8[yb][r0 * rowStrideI8].GetPhyAddr()),
                                      hPtr, static_cast<uint8_t>(bRows), 1U, 1U, dstRepI8, 8U);
                        if (cnt < 3072U) {
                            PipeBarrier<PIPE_V>();
                        }
                    }
#else
                    if (w > 0U || r0 > 0U) {
                        Cast(ubP2T1, ubResUMain[w * 8192U + r0 * 128U], RoundMode::CAST_NONE, cnt);
                        PipeBarrier<PIPE_V>();
                    }
                    Muls(ubP2Z, ubP2T1, effInv, cnt);
                    PipeBarrier<PIPE_V>();
                    Cast(ubP2H, ubP2Z, RoundMode::CAST_ODD, cnt);
                    PipeBarrier<PIPE_V>();
                    Cast<int8_t, half>(ubI8[yb][r0 * rowStrideI8], ubP2H, RoundMode::CAST_RINT,
                        128ULL, static_cast<uint8_t>(bRows), {1U, 1U, dstRepI8, 8U});
                    PipeBarrier<PIPE_V>();
#endif
                }

                if (hasRem) {
                    const uint32_t remElems = myRows * curNRem16;
                    const uint32_t remCnt = (remElems + 63U) & ~63U;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201) && (!defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0))
                    {
                        const uint8_t rep64 = static_cast<uint8_t>(remCnt >> 6U);
                        __ubuf__ half* uPtr = reinterpret_cast<__ubuf__ half*>(ubResURem[w * 2048U].GetPhyAddr());
                        __ubuf__ float* t1Ptr = reinterpret_cast<__ubuf__ float*>(ubP2T1.GetPhyAddr());
                        __ubuf__ float* zPtr = reinterpret_cast<__ubuf__ float*>(ubP2Z.GetPhyAddr());
                        __ubuf__ half* hPtr = reinterpret_cast<__ubuf__ half*>(ubP2H.GetPhyAddr());
                        vconv_f162f32(t1Ptr, uPtr, rep64, 1U, 1U, 8U, 4U);
                        PipeBarrier<PIPE_V>();
                        vmuls(zPtr, t1Ptr, static_cast<float>(effInv), rep64, 1U, 1U, 8U, 8U);
                        PipeBarrier<PIPE_V>();
                        vconv_f322f16o(hPtr, zPtr, rep64, 1U, 1U, 4U, 8U);
                        PipeBarrier<PIPE_V>();
                        set_vector_mask(0ULL, (1ULL << curNRem16) - 1ULL);
                        vconv_f162s8r(reinterpret_cast<__ubuf__ int8_t*>(ubI8[yb][128U].GetPhyAddr()),
                                      hPtr, static_cast<uint8_t>(myRows), 1U, 1U, dstRepI8, static_cast<uint8_t>(curNRem16 >> 4U));
                        SetFullVecMask();
                    }
#else
                    Cast(ubP2T1, ubResURem[w * 2048U], RoundMode::CAST_NONE, remElems);
                    PipeBarrier<PIPE_V>();
                    Muls(ubP2Z, ubP2T1, effInv, remElems);
                    PipeBarrier<PIPE_V>();
                    Cast(ubP2H, ubP2Z, RoundMode::CAST_ODD, remElems);
                    PipeBarrier<PIPE_V>();
                    Cast<int8_t, half>(ubI8[yb][128U], ubP2H, RoundMode::CAST_RINT,
                        static_cast<uint64_t>(curNRem16), static_cast<uint8_t>(myRows),
                        {1U, 1U, dstRepI8, static_cast<uint8_t>(curNRem16 >> 4U)});
                    PipeBarrier<PIPE_V>();
#endif
                }

                SetFlag<HardEvent::V_MTE3>(yb);
                WaitFlag<HardEvent::V_MTE3>(yb);
                DataCopyPad(yGm[static_cast<uint64_t>(myR0) * N + nOff], ubI8[yb],
                    {static_cast<uint16_t>(myRows), curN, srcGapBlk, N - curN, 0U});
                SetFlag<HardEvent::MTE3_V>(yb);
            }
            if (aivIdx == 0U) {
                FinishYScaleWait();
            }
            WaitFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(1);
        }
    }
}

}
#endif
