#ifndef MSG_N6_H

#define MSG_N6_H



#include "msg_common.h"



namespace NsMhcSinkhornGrad {



__aicore__ inline constexpr uint64_t PackU32Pair(uint32_t lo, uint32_t hi)

{

    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32U);

}



__aicore__ inline void Load1DRawF32(__ubuf__ float* dst, __gm__ float* src,
                                    uint32_t count, bool aligned32B, uint32_t padBits)
{
    if (aligned32B) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(dst),
                        reinterpret_cast<__gm__ void*>(src),
                        0, 1, static_cast<uint16_t>(count >> 3U), 0, 0);
    } else {
        const uint8_t rPad = static_cast<uint8_t>((8U - (count & 7U)) & 7U);
        if (rPad > 0U) {
            set_mov_pad_val(padBits);
        }
        copy_gm_to_ubuf_align_b32(dst, src, 0, 1, count * 4U, 0, rPad, 0U, 0U);
    }
}

__aicore__ inline void Store1DRawF32(__gm__ float* dst, __ubuf__ float* src,
                                     uint32_t count, bool aligned32B)
{
    if (aligned32B) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dst),
                        reinterpret_cast<__ubuf__ void*>(src),
                        0, 1, static_cast<uint16_t>(count >> 3U), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(dst, src, 0, 1, count * 4U, 0, 0, 0U, 0U);
    }
}

__aicore__ inline void IssueLoadN6Step(LocalTensor<float>& ubRawNormSlot, LocalTensor<float>& ubRawSumSlot,
                                       const GlobalTensor<float>& gmNorm, const GlobalTensor<float>& gmSum,
                                       uint32_t stepK, uint32_t tOff, uint32_t curC, uint32_t tDim)
{
    const uint64_t baseSample = static_cast<uint64_t>(stepK) * static_cast<uint64_t>(tDim) +
                                static_cast<uint64_t>(tOff);
    const uint64_t normOff = baseSample * 36ULL;
    const uint32_t normCnt = curC * 36U;
    Load1DF32(ubRawNormSlot, gmNorm[normOff], normCnt, ((normOff & 7ULL) == 0ULL) && ((normCnt & 7U) == 0U), 0.0f);
    if (stepK > 0U) {
        const uint64_t sumOff = baseSample * 6ULL;
        const uint32_t sumCnt = curC * 6U;
        Load1DF32(ubRawSumSlot, gmSum[sumOff], sumCnt, ((sumOff & 7ULL) == 0ULL) && ((sumCnt & 7U) == 0U), 1.0f);
    }
}

__aicore__ inline void IssueLoadN6StepRaw(LocalTensor<float>& ubRawNormSlot, LocalTensor<float>& ubRawSumSlot,
                                          GM_ADDR normOut, GM_ADDR sumOut,
                                          uint32_t stepK, uint32_t tOff, uint32_t curC, uint32_t tDim)
{
    const uint64_t baseSample = static_cast<uint64_t>(stepK) * static_cast<uint64_t>(tDim) +
                                static_cast<uint64_t>(tOff);
    const uint64_t normOff = baseSample * 36ULL;
    const uint32_t normCnt = curC * 36U;
    __ubuf__ float* pNormDst = reinterpret_cast<__ubuf__ float*>(ubRawNormSlot.GetPhyAddr());
    __gm__ float*   pNormSrc = reinterpret_cast<__gm__ float*>(normOut) + normOff;
    Load1DRawF32(pNormDst, pNormSrc, normCnt, ((normOff & 7ULL) == 0ULL) && ((normCnt & 7U) == 0U), 0U);
    if (stepK > 0U) {
        const uint64_t sumOff = baseSample * 6ULL;
        const uint32_t sumCnt = curC * 6U;
        __ubuf__ float* pSumDst = reinterpret_cast<__ubuf__ float*>(ubRawSumSlot.GetPhyAddr());
        __gm__ float*   pSumSrc = reinterpret_cast<__gm__ float*>(sumOut) + sumOff;
        Load1DRawF32(pSumDst, pSumSrc, sumCnt, ((sumOff & 7ULL) == 0ULL) && ((sumCnt & 7U) == 0U), 0x3F800000U);
    }
}



__aicore__ inline void IssueDenomStage1Fast(LocalTensor<float>& ubInvS,

                                            LocalTensor<float>& ubSHi,

                                            const LocalTensor<float>& ubS,

                                            const LocalTensor<float>& ubOnes64,

                                            const LocalTensor<uint16_t>& ubMaskHiU16,

                                            uint8_t reps64)

{

    const BinaryRepeatParams rpOnesBrc{1U, 0U, 1U, 8U, 0U, 8U};

    const BinaryRepeatParams rpMask{1U, 1U, 1U, 8U, 8U, 0U};

    Div<float, false>(ubInvS, ubOnes64, ubS, 64ULL, reps64, rpOnesBrc);

    And<uint16_t, false>(ubSHi.ReinterpretCast<uint16_t>(), ubS.ReinterpretCast<uint16_t>(),

                         ubMaskHiU16, 128ULL, reps64, rpMask);

}



// Exact IEEE-754 post-epilogue non-finite / Dekker-overflow accumulator:

//   Finite float * 0.0f == +-0.0f, whereas (+-Inf | NaN) * 0.0f == qNaN.

__aicore__ inline void AccumulateNanTrapN6Small(LocalTensor<float>& ubNanAcc,

                                                const LocalTensor<float>& ubRawOut,

                                                LocalTensor<float>& ubScratch576,

                                                uint32_t rawMatCnt)

{

    const BinaryRepeatParams rpFlat{1U, 1U, 1U, 8U, 8U, 8U};

    Duplicate<float>(ubScratch576, 0.0f, 576);

    SetMaskNorm();

    set_vector_mask(~0ULL, ~0ULL);

    PipeBarrier<PIPE_V>();



    Muls(ubScratch576, ubRawOut, 0.0f, rawMatCnt);

    SetMaskNorm();

    set_vector_mask(~0ULL, ~0ULL);

    PipeBarrier<PIPE_V>();



    __ubuf__ float* sPtr = reinterpret_cast<__ubuf__ float*>(ubScratch576.GetPhyAddr());

    vcgadd(sPtr, sPtr, 9, 1, 1, 8);

    PipeBarrier<PIPE_V>();

    vcgadd(sPtr, sPtr, 2, 1, 1, 8);

    PipeBarrier<PIPE_V>();

    Add<float, false>(ubNanAcc, ubNanAcc, ubScratch576, 64ULL, 1U, rpFlat);

    PipeBarrier<PIPE_V>();

}



__aicore__ inline void AccumulateNanTrapN6Soa(LocalTensor<float>& ubNanAcc,

                                              const LocalTensor<float>& ubSoaOut,

                                              LocalTensor<float>& ubScratch,

                                              uint32_t planeP,

                                              uint8_t repsMat64)

{

    const UnaryRepeatParams rpUnaryFlat{1U, 1U, 8U, 8U};

    const BinaryRepeatParams rpFlat{1U, 1U, 1U, 8U, 8U, 8U};



    Muls<float, false>(ubScratch, ubSoaOut, 0.0f, 64ULL, repsMat64, rpUnaryFlat);

    PipeBarrier<PIPE_V>();



    __ubuf__ float* sPtr = reinterpret_cast<__ubuf__ float*>(ubScratch.GetPhyAddr());

    vcgadd(sPtr, sPtr, repsMat64, 1, 1, 8);

    PipeBarrier<PIPE_V>();



    const uint8_t stage2Reps = (planeP == 32U) ? 3U : ((planeP == 64U) ? 5U : 9U);

    vcgadd(sPtr, sPtr, stage2Reps, 1, 1, 8);

    PipeBarrier<PIPE_V>();



    Add<float, false>(ubNanAcc, ubNanAcc, ubScratch[0U], 64ULL, 1U, rpFlat);

    if (planeP > 64U) {

        PipeBarrier<PIPE_V>();

        Add<float, true>(ubNanAcc, ubNanAcc, ubScratch[64U], 8ULL, 1U, rpFlat);

        SetMaskNorm();

        set_vector_mask(~0ULL, ~0ULL);

    }

    PipeBarrier<PIPE_V>();

}



__aicore__ inline bool HasAnyNanInAcc64N6(LocalTensor<float>& ubNanAcc)

{

    __ubuf__ float* aPtr = reinterpret_cast<__ubuf__ float*>(ubNanAcc.GetPhyAddr());

    vcgadd(aPtr, aPtr, 1, 1, 1, 8);

    SetFlag<HardEvent::V_S>(EVENT_ID3);

    WaitFlag<HardEvent::V_S>(EVENT_ID3);

    LocalTensor<uint64_t> u64 = ubNanAcc.ReinterpretCast<uint64_t>();

    const uint64_t anyExpMant = (u64.GetValue(0U) | u64.GetValue(1U) | u64.GetValue(2U) | u64.GetValue(3U)) &

                                0x7FFFFFFF7FFFFFFFULL;

    SetFlag<HardEvent::S_V>(EVENT_ID3);

    WaitFlag<HardEvent::S_V>(EVENT_ID3);

    return (anyExpMant != 0ULL);

}



// Build power-of-two (8 or 16) [C, 36] -> [C, 48] and [C, 6] -> [C, 8] byte-offset tables.

// Uses EVENT_ID2 for S_V so in-flight V_S(EVENT_ID3) finite check remains undisturbed.

__aicore__ inline void BuildPadTablesPow2N6(LocalTensor<uint32_t>& ubIdx36To48,

                                            LocalTensor<uint32_t>& ubIdx6To8,

                                            uint32_t pow2C)

{

    LocalTensor<uint64_t> p36To48 = ubIdx36To48.ReinterpretCast<uint64_t>();

    LocalTensor<uint64_t> p6To8   = ubIdx6To8.ReinterpretCast<uint64_t>();

    LocalTensor<int32_t> i36To48  = ubIdx36To48.ReinterpretCast<int32_t>();

    LocalTensor<int32_t> i6To8    = ubIdx6To8.ReinterpretCast<int32_t>();



    #pragma clang loop unroll(full)

    for (uint32_t r = 0U; r < 6U; ++r) {

        p36To48.SetValue(r * 4U + 0U, PackU32Pair((r * 6U + 0U) * 4U, (r * 6U + 1U) * 4U));

        p36To48.SetValue(r * 4U + 1U, PackU32Pair((r * 6U + 2U) * 4U, (r * 6U + 3U) * 4U));

        const uint64_t tail45 = PackU32Pair((r * 6U + 4U) * 4U, (r * 6U + 5U) * 4U);

        p36To48.SetValue(r * 4U + 2U, tail45);

        p36To48.SetValue(r * 4U + 3U, tail45);

    }

    p6To8.SetValue(0U, PackU32Pair(0U, 4U));

    p6To8.SetValue(1U, PackU32Pair(8U, 12U));

    p6To8.SetValue(2U, PackU32Pair(16U, 20U));

    p6To8.SetValue(3U, PackU32Pair(16U, 20U));



    SetFlag<HardEvent::S_V>(EVENT_ID2);

    WaitFlag<HardEvent::S_V>(EVENT_ID2);



    #pragma clang loop unroll(disable)

    for (uint32_t b = 1U; b < pow2C; b <<= 1U) {

        Adds<int32_t>(i36To48[b * 48U], i36To48,

                      static_cast<int32_t>(b * 36U * 4U), static_cast<int32_t>(b * 48U));

        Adds<int32_t>(i6To8[b * 8U], i6To8,

                      static_cast<int32_t>(b * 6U * 4U), static_cast<int32_t>(b * 8U));

        PipeBarrier<PIPE_V>();

    }

    SetMaskNorm();

    set_vector_mask(~0ULL, ~0ULL);

}



__aicore__ inline void PrepVnchwRowListsN6(uint64_t (&dstList)[16],

                                           uint64_t (&srcList)[16],

                                           TransDataTo5HDParams& tp,

                                           uint8_t& rowRedReps,

                                           const LocalTensor<float>& ubP,

                                           const LocalTensor<float>& ubScratch,

                                           uint8_t repsR8)

{

    const uint32_t r8 = static_cast<uint32_t>(repsR8) * 8U;

    const uint32_t alignR16 = (r8 + 15U) & ~15U;

    const uint8_t repsV = static_cast<uint8_t>(alignR16 >> 4U);

    const uint16_t dstRS = (repsV > 1U) ? 2U : 0U;

    const uint16_t srcRS = (repsV > 1U) ? 16U : 0U;

    tp = TransDataTo5HDParams(false, false, repsV, dstRS, srcRS);

    rowRedReps = static_cast<uint8_t>((alignR16 + 63U) >> 6U);



    const uint64_t srcBase = reinterpret_cast<uint64_t>(ubP.GetPhyAddr());

    const uint64_t dstBase = reinterpret_cast<uint64_t>(ubScratch.GetPhyAddr());

    #pragma clang loop unroll(full)

    for (uint32_t n = 0U; n < 16U; ++n) {

        srcList[n] = srcBase + static_cast<uint64_t>(n) * 32ULL;

    }

    #pragma clang loop unroll(full)

    for (uint32_t c = 0U; c < 5U; ++c) {

        const uint64_t cOff = dstBase + static_cast<uint64_t>(c) * 512ULL;

        dstList[2U * c]      = cOff;

        dstList[2U * c + 1U] = cOff + 32ULL;

    }

    #pragma clang loop unroll(full)

    for (uint32_t c = 5U; c < 8U; ++c) {

        const uint64_t cOff = dstBase + static_cast<uint64_t>(c) * 512ULL + 256ULL;

        dstList[2U * c]      = cOff;

        dstList[2U * c + 1U] = cOff + 32ULL;

    }

}



// ============================================================================

// Shared UB Map for MODE 3 & Compact Safe Streaming Fallback (CMAX = 16)

//   - Disjoint 8-bank groups: EVEN {0, 16, 32} vs ODD {8, 24, 40}

//   - High-Water Mark = 97,280 B (<< 187,424 B)

// ============================================================================

constexpr uint32_t N6S_CMAX           = 16U;

constexpr uint32_t N6S_OFF_G          = 0U;       // 4096B, EVEN Bank 0  -> 4096

constexpr uint32_t N6S_OFF_ONES64     = 4096U;    // 256B,  EVEN Bank 0  -> 4352

constexpr uint32_t N6S_OFF_MASKO      = 4352U;    // 256B,  ODD  Bank 8  -> 4608

constexpr uint32_t N6S_OFF_GALT       = 5120U;    // 4096B, EVEN Bank 16 -> 9216

constexpr uint32_t N6S_OFF_MASKE      = 9216U;    // 256B,  EVEN Bank 16 -> 9472

constexpr uint32_t N6S_OFF_KEEP05     = 9472U;    // 256B,  ODD  Bank 24 -> 9728

constexpr uint32_t N6S_OFF_QHI        = 10240U;   // 4608B, EVEN Bank 32 (8*128 + 64 fl) -> 14848

constexpr uint32_t N6S_OFF_PADNORM    = 15616U;   // 4096B, ODD  Bank 8  -> 19712

constexpr uint32_t N6S_OFF_Q0         = 20736U;   // 4096B, ODD  Bank 24 -> 24832

constexpr uint32_t N6S_OFF_T1         = 25856U;   // 4096B, ODD  Bank 40 -> 29952

constexpr uint32_t N6S_OFF_T2         = 30976U;   // 4096B, ODD  Bank 8  -> 35072

constexpr uint32_t N6S_OFF_T3         = 36096U;   // 4096B, ODD  Bank 24 -> 40192

constexpr uint32_t N6S_OFF_BRC_INV    = 41216U;   // 4096B, ODD  Bank 40 -> 45312

constexpr uint32_t N6S_OFF_BRC_SHI    = 46336U;   // 4096B, ODD  Bank 8  -> 50432

constexpr uint32_t N6S_OFF_BRC_SLO    = 51456U;   // 4096B, ODD  Bank 24 -> 55552

constexpr uint32_t N6S_OFF_COL_INV    = 56576U;   // 4096B, ODD  Bank 40 -> 60672

constexpr uint32_t N6S_OFF_COL_SHI    = 61696U;   // 4096B, ODD  Bank 8  -> 65792

constexpr uint32_t N6S_OFF_COL_SLO    = 66816U;   // 4096B, ODD  Bank 24 -> 70912

constexpr uint32_t N6S_OFF_ZEROMAT    = 71680U;   // 4096B, EVEN Bank 32 -> 75776

constexpr uint32_t N6S_OFF_RAWNORM0   = 76032U;   // 3072B, ODD  Bank 8  -> 79104

constexpr uint32_t N6S_OFF_RAWNORM1   = 79104U;   // 3072B -> 82176

constexpr uint32_t N6S_OFF_PADINIT    = 82176U;   // 3072B -> 85248

constexpr uint32_t N6S_OFF_IDX36_48   = 85248U;   // 3072B -> 88320

constexpr uint32_t N6S_OFF_IDX6_8     = 88320U;   // 512B  -> 88832

constexpr uint32_t N6S_OFF_RAWSUM0    = 89088U;   // 512B,  EVEN Bank 0  -> 89600

constexpr uint32_t N6S_OFF_RAWSUM1    = 89600U;   // 512B,  EVEN Bank 16 -> 90112

constexpr uint32_t N6S_OFF_SUM8       = 90112U;   // 512B,  EVEN Bank 32 -> 90624

constexpr uint32_t N6S_OFF_DOTE1      = 90624U;   // 512B,  EVEN Bank 0  -> 91136

constexpr uint32_t N6S_OFF_DOTE2      = 91136U;   // 512B,  EVEN Bank 16 -> 91648

constexpr uint32_t N6S_OFF_DOT        = 91904U;   // 512B,  ODD  Bank 40 -> 92416

constexpr uint32_t N6S_OFF_DOTO1      = 92416U;   // 512B,  ODD  Bank 8  -> 92928

constexpr uint32_t N6S_OFF_INV0       = 92928U;   // 512B,  ODD  Bank 24 -> 93440

constexpr uint32_t N6S_OFF_INV1       = 93440U;   // 512B,  ODD  Bank 40 -> 93952

constexpr uint32_t N6S_OFF_SHI        = 93952U;   // 512B,  ODD  Bank 8  -> 94464

constexpr uint32_t N6S_OFF_SLO        = 94464U;   // 512B,  ODD  Bank 24 -> 94976

constexpr uint32_t N6S_OFF_SEL0       = 95232U;   // 1024B -> 96256 (also ubNanAcc[0..64) in MODE 3)

constexpr uint32_t N6S_OFF_SEL1       = 96256U;   // 1024B -> 97280 (<< 187424!)



// Cold (~2 KiB .text) single-buffered exact IEEE-754 fallback for non-finite / overflow tiles

static __attribute__((noinline)) __aicore__ void RunN6SafeFallback(GM_ADDR gradOutput, GM_ADDR normOut, GM_ADDR sumOut, GM_ADDR gradInput,

                                                                   uint32_t tDim, uint32_t numIters, uint32_t tStart, uint32_t tCount)

{

    InitVecCtrlFast();



    GlobalTensor<float> gmGradOut;

    GlobalTensor<float> gmNorm;

    GlobalTensor<float> gmSum;

    GlobalTensor<float> gmGradIn;

    gmGradOut.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gradOutput));

    gmNorm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(normOut));

    gmSum.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sumOut));

    gmGradIn.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gradInput));



    LocalTensor<float> ubG(TPosition::VECCALC, N6S_OFF_G, 1024U);

    LocalTensor<float> ubGAlt(TPosition::VECCALC, N6S_OFF_GALT, 1024U);

    LocalTensor<float> ubQHi(TPosition::VECCALC, N6S_OFF_QHI, 1152U);

    LocalTensor<float> ubPadNorm(TPosition::VECCALC, N6S_OFF_PADNORM, 1024U);

    LocalTensor<float> ubQ0(TPosition::VECCALC, N6S_OFF_Q0, 1024U);

    LocalTensor<float> ubT1(TPosition::VECCALC, N6S_OFF_T1, 1024U);

    LocalTensor<float> ubT2(TPosition::VECCALC, N6S_OFF_T2, 1024U);

    LocalTensor<float> ubT3(TPosition::VECCALC, N6S_OFF_T3, 1024U);

    LocalTensor<float> ubBrcInv(TPosition::VECCALC, N6S_OFF_BRC_INV, 1024U);

    LocalTensor<float> ubBrcSHi(TPosition::VECCALC, N6S_OFF_BRC_SHI, 1024U);

    LocalTensor<float> ubBrcSLo(TPosition::VECCALC, N6S_OFF_BRC_SLO, 1024U);

    LocalTensor<float> ubZeroMat(TPosition::VECCALC, N6S_OFF_ZEROMAT, 1024U);

    LocalTensor<float> ubRawNorm0(TPosition::VECCALC, N6S_OFF_RAWNORM0, 768U);

    LocalTensor<uint32_t> ubIdx36To48(TPosition::VECCALC, N6S_OFF_IDX36_48, 768U);

    LocalTensor<uint32_t> ubIdx6To8(TPosition::VECCALC, N6S_OFF_IDX6_8, 128U);

    LocalTensor<float> ubRawSum0(TPosition::VECCALC, N6S_OFF_RAWSUM0, 128U);

    LocalTensor<float> ubSum8(TPosition::VECCALC, N6S_OFF_SUM8, 128U);

    LocalTensor<float> ubDotE1(TPosition::VECCALC, N6S_OFF_DOTE1, 128U);

    LocalTensor<float> ubDotE2(TPosition::VECCALC, N6S_OFF_DOTE2, 128U);

    LocalTensor<float> ubDot(TPosition::VECCALC, N6S_OFF_DOT, 128U);

    LocalTensor<float> ubDotO1(TPosition::VECCALC, N6S_OFF_DOTO1, 128U);

    LocalTensor<float> ubInv0(TPosition::VECCALC, N6S_OFF_INV0, 128U);

    LocalTensor<float> ubSHi(TPosition::VECCALC, N6S_OFF_SHI, 128U);

    LocalTensor<float> ubSLo(TPosition::VECCALC, N6S_OFF_SLO, 128U);

    LocalTensor<float> ubOnes64(TPosition::VECCALC, N6S_OFF_ONES64, 64U);

    LocalTensor<int32_t> ubMaskEvenI32(TPosition::VECCALC, N6S_OFF_MASKE, 64U);

    LocalTensor<int32_t> ubMaskOddI32(TPosition::VECCALC, N6S_OFF_MASKO, 64U);

    LocalTensor<uint32_t> ubKeep05U32(TPosition::VECCALC, N6S_OFF_KEEP05, 64U);

    LocalTensor<uint16_t> ubMaskEvenU16 = ubMaskEvenI32.ReinterpretCast<uint16_t>();

    LocalTensor<uint16_t> ubMaskOddU16  = ubMaskOddI32.ReinterpretCast<uint16_t>();

    LocalTensor<uint8_t> ubSel0U8(TPosition::VECCALC, N6S_OFF_SEL0, 1024U);

    LocalTensor<uint8_t> ubSel1U8(TPosition::VECCALC, N6S_OFF_SEL1, 1024U);



    Duplicate<float>(ubZeroMat, 0.0f, 1024);

    Duplicate<float>(ubOnes64, 1.0f, 64);

    Duplicate<int32_t>(ubMaskEvenI32, -4096, 64);

    Duplicate<int32_t>(ubMaskOddI32, -4096, 64);

    Duplicate<int32_t>(ubKeep05U32.ReinterpretCast<int32_t>(), 0x3F3F3F3F, 64);

    set_vector_mask(~0ULL, ~0ULL);

    BuildPadTablesPow2N6(ubIdx36To48, ubIdx6To8, 16U);

    PipeBarrier<PIPE_V>();



    const BinaryRepeatParams rpColPack01{1U, 6U, 6U, 8U, 48U, 48U};

    const BinaryRepeatParams rpColPackAcc{1U, 1U, 6U, 8U, 8U, 48U};

    const BinaryRepeatParams rpColBrc6{1U, 1U, 0U, 6U, 6U, 1U};

    const BinaryRepeatParams rpFlat8{1U, 1U, 1U, 8U, 8U, 8U};

    const BinaryRepeatParams rpMask{1U, 1U, 1U, 8U, 8U, 0U};

    const BrcbRepeatParams rpRowBrc{1U, 8U};

    uint64_t maskCols05[2] = {0x3F3F3F3F3F3F3F3FULL, 0ULL};

    uint64_t maskCols67[2] = {0xC0C0C0C0C0C0C0C0ULL, 0ULL};

    const uint32_t totalSteps = 2U * numIters;



    #pragma clang loop unroll(disable)

    for (uint32_t localOff = 0U; localOff < tCount; localOff += N6S_CMAX) {

        const uint32_t curC = ((localOff + N6S_CMAX) <= tCount) ? N6S_CMAX : (tCount - localOff);

        const uint8_t repsC = static_cast<uint8_t>(curC);

        const uint8_t reps8 = static_cast<uint8_t>((curC + 7U) >> 3U);

        const uint32_t totalR = curC * 6U;

        const uint8_t repsR8 = static_cast<uint8_t>((totalR + 7U) >> 3U);

        const uint32_t padMatElems = static_cast<uint32_t>(repsR8) * 64U;



        uint64_t rowDstList[16];

        uint64_t rowSrcList[16];

        TransDataTo5HDParams rowTp;

        uint8_t rowRedReps = 1U;

        PrepVnchwRowListsN6(rowDstList, rowSrcList, rowTp, rowRedReps, ubQ0, ubQHi, repsR8);



        Duplicate<float>(ubQ0, 0.0f, 1024);

        Duplicate<float>(ubRawNorm0, 0.0f, 768);

        Duplicate<float>(ubRawSum0, 1.0f, 128);

        Duplicate<float>(ubT3, 1.0f, 1024);

        Duplicate<float>(ubBrcInv, 1.0f, 1024);

        Duplicate<float>(ubBrcSHi, 1.0f, 1024);

        Duplicate<float>(ubBrcSLo, 0.0f, 1024);

        set_vector_mask(~0ULL, ~0ULL);

        PipeBarrier<PIPE_V>();

        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);



        const uint32_t tOff = tStart + localOff;

        const uint64_t goOff = static_cast<uint64_t>(tOff) * 36ULL;

        const uint32_t rawMatCnt = curC * 36U;

        const bool isGoAln = ((goOff & 7ULL) == 0ULL) && ((rawMatCnt & 7U) == 0U);

        Load1DF32(ubRawNorm0, gmGradOut[goOff], rawMatCnt, isGoAln, 0.0f);

        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);



        Gather(ubG, ubRawNorm0, ubIdx36To48, 0U, static_cast<int32_t>(padMatElems));

        SetMaskNorm();

        set_vector_mask(~0ULL, ~0ULL);

        PipeBarrier<PIPE_V>();

        Duplicate<float>(ubG, 0.0f, maskCols67, repsR8, 1U, 8U);

        set_vector_mask(~0ULL, ~0ULL);

        PipeBarrier<PIPE_V>();



        #pragma clang loop unroll(disable)

        for (uint32_t stepIdx = 0U; stepIdx < totalSteps; ++stepIdx) {

            const uint32_t stepK = totalSteps - 1U - stepIdx;

            const bool isCol = ((stepK & 1U) != 0U);



            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);

            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

            IssueLoadN6Step(ubRawNorm0, ubRawSum0, gmNorm, gmSum, stepK, tOff, curC, tDim);

            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);



            Gather(ubPadNorm, ubRawNorm0, ubIdx36To48, 0U, static_cast<int32_t>(padMatElems));

            SetMaskNorm();

            set_vector_mask(~0ULL, ~0ULL);

            PipeBarrier<PIPE_V>();

            Duplicate<float>(ubPadNorm, 0.0f, maskCols67, repsR8, 1U, 8U);

            set_vector_mask(~0ULL, ~0ULL);

            PipeBarrier<PIPE_V>();



            Mul<float, false>(ubQ0, ubG, ubPadNorm, 64ULL, repsR8, rpFlat8);

            PipeBarrier<PIPE_V>();



            if (isCol) {

                Gather(ubSum8, ubRawSum0, ubIdx6To8, 0U, 128);

                SetMaskNorm();

                set_vector_mask(~0ULL, ~0ULL);

                Add<float, false>(ubDotE1, ubQ0, ubQ0[32U], 64ULL, reps8, rpColPack01);

                PipeBarrier<PIPE_V>();



                IssueDenomStage1Fast(ubInv0, ubSHi, ubSum8, ubOnes64, ubMaskOddU16, 2U);

                Add<float, false>(ubDotE2, ubDotE1, ubQ0[40U], 64ULL, reps8, rpColPackAcc);

                PipeBarrier<PIPE_V>();



                Sub<float, false>(ubSLo, ubSum8, ubSHi, 64ULL, 2U, rpFlat8);

                Add<float, false>(ubDotE1, ubDotE2, ubQ0[8U], 64ULL, reps8, rpColPackAcc);

                PipeBarrier<PIPE_V>();



                Add<float, false>(ubDotE2, ubDotE1, ubQ0[16U], 64ULL, reps8, rpColPackAcc);

                PipeBarrier<PIPE_V>();

                Add<float, false>(ubDot, ubDotE2, ubQ0[24U], 64ULL, reps8, rpColPackAcc);

                PipeBarrier<PIPE_V>();



                set_vector_mask(0ULL, 0xFFFFFFFFFFFFULL);

                Sub<float, false>(ubGAlt, ubG, ubDot, 48ULL, repsC, rpColBrc6);

                Add<float, false>(ubT3,     ubZeroMat, ubSum8, 48ULL, repsC, rpColBrc6);

                Add<float, false>(ubBrcInv, ubZeroMat, ubInv0, 48ULL, repsC, rpColBrc6);

                Add<float, false>(ubBrcSHi, ubZeroMat, ubSHi,  48ULL, repsC, rpColBrc6);

                Add<float, false>(ubBrcSLo, ubZeroMat, ubSLo,  48ULL, repsC, rpColBrc6);

                set_vector_mask(~0ULL, ~0ULL);

                PipeBarrier<PIPE_V>();

            } else {

                TransDataTo5HD<float>(rowDstList, rowSrcList, rowTp);

                if (stepK > 0U) {

                    IssueDenomStage1Fast(ubInv0, ubSHi, ubRawSum0, ubOnes64, ubMaskOddU16, 2U);

                }

                PipeBarrier<PIPE_V>();



                Add<float, false>(ubDot, ubQHi[512U], ubQHi[704U], 64ULL, rowRedReps, rpFlat8);

                if (stepK > 0U) {

                    Sub<float, false>(ubSLo, ubRawSum0, ubSHi, 64ULL, 2U, rpFlat8);

                }

                PipeBarrier<PIPE_V>();



                Add<float, false>(ubDotO1, ubQHi[0U], ubDot, 64ULL, rowRedReps, rpFlat8);

                PipeBarrier<PIPE_V>();

                Add<float, false>(ubDot, ubDotO1, ubQHi[128U], 64ULL, rowRedReps, rpFlat8);

                PipeBarrier<PIPE_V>();

                Add<float, false>(ubDotO1, ubDot, ubQHi[256U], 64ULL, rowRedReps, rpFlat8);

                PipeBarrier<PIPE_V>();

                Add<float, false>(ubDot, ubDotO1, ubQHi[384U], 64ULL, rowRedReps, rpFlat8);

                Duplicate<float>(ubGAlt, 0.0f, padMatElems);

                set_vector_mask(~0ULL, ~0ULL);

                PipeBarrier<PIPE_V>();



                Brcb(ubT2, ubDot, repsR8, rpRowBrc);

                if (stepK > 0U) {

                    Brcb(ubT3,     ubRawSum0, repsR8, rpRowBrc);

                    Brcb(ubBrcInv, ubInv0,    repsR8, rpRowBrc);

                    Brcb(ubBrcSHi, ubSHi,     repsR8, rpRowBrc);

                    Brcb(ubBrcSLo, ubSLo,     repsR8, rpRowBrc);

                }

                PipeBarrier<PIPE_V>();



                Sub<float, true>(ubGAlt, ubG, ubT2, maskCols05, repsR8, rpFlat8);

                set_vector_mask(~0ULL, ~0ULL);

                PipeBarrier<PIPE_V>();



                if (stepK == 0U) {

                    Mul<float, false>(ubG, ubGAlt, ubPadNorm, 64ULL, repsR8, rpFlat8);

                    PipeBarrier<PIPE_V>();

                    break;

                }

            }



            Div<float, false>(ubQ0, ubGAlt, ubT3, 64ULL, repsR8, rpFlat8);

            PipeBarrier<PIPE_V>();



            And<uint16_t, false>(ubQHi.ReinterpretCast<uint16_t>(), ubQ0.ReinterpretCast<uint16_t>(),

                                 ubMaskEvenU16, 128ULL, repsR8, rpMask);

            PipeBarrier<PIPE_V>();



            Sub<float, false>(ubG, ubQ0, ubQHi, 64ULL, repsR8, rpFlat8);

            Mul<float, false>(ubT1, ubQHi, ubBrcSHi, 64ULL, repsR8, rpFlat8);

            Mul<float, false>(ubT2, ubQHi, ubBrcSLo, 64ULL, repsR8, rpFlat8);

            PipeBarrier<PIPE_V>();



            Sub<float, false>(ubQHi, ubGAlt, ubT1, 64ULL, repsR8, rpFlat8);

            Mul<float, false>(ubT1, ubG, ubBrcSHi, 64ULL, repsR8, rpFlat8);

            PipeBarrier<PIPE_V>();



            Sub<float, false>(ubGAlt, ubQHi, ubT2, 64ULL, repsR8, rpFlat8);

            Mul<float, false>(ubT2, ubG, ubBrcSLo, 64ULL, repsR8, rpFlat8);

            PipeBarrier<PIPE_V>();



            Sub<float, false>(ubQHi, ubGAlt, ubT1, 64ULL, repsR8, rpFlat8);

            PipeBarrier<PIPE_V>();

            Sub<float, false>(ubGAlt, ubQHi, ubT2, 64ULL, repsR8, rpFlat8);

            PipeBarrier<PIPE_V>();



            Mul<float, false>(ubQHi, ubGAlt, ubBrcInv, 64ULL, repsR8, rpFlat8);

            PipeBarrier<PIPE_V>();

            Add<float, false>(ubT1, ubQ0, ubQHi, 64ULL, repsR8, rpFlat8);

            PipeBarrier<PIPE_V>();



            SelectSafeFromAbs(ubG, ubT1, ubQ0, ubT2, ubSel0U8, ubSel1U8, padMatElems);

            Duplicate<float>(ubG, 0.0f, maskCols67, repsR8, 1U, 8U);

            set_vector_mask(~0ULL, ~0ULL);

            PipeBarrier<PIPE_V>();

        }



        uint64_t rsvdCnt = 0ULL;

        GatherMask(ubRawNorm0, ubG, ubKeep05U32, false, 0U, GatherMaskParams{1U, repsR8, 8U, 0U}, rsvdCnt);

        PipeBarrier<PIPE_V>();

        SetMaskNorm();

        set_vector_mask(~0ULL, ~0ULL);

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);

        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

        Store1DF32(gmGradIn[goOff], ubRawNorm0, rawMatCnt, isGoAln);

        if (localOff + N6S_CMAX < tCount) {

            PipeBarrier<PIPE_ALL>();

        }

    }

}



// ============================================================================

// MODE 3 Hot Path: Pair-Unrolled Zero-Ternary [C, 6, 8] Engine (CMAX = 16)

//   - Streaming double-buffered MTE2 across arbitrary iteration depth K >= 1

//   - Pre-expanded Col Denominators (ubColInv/SHi/SLo) inside Row Reduce idle windows

//     (eliminates 6 rpColBrc6 calls & 8 set_vector_mask stalls per Col step!)

//   - Zero-stall post-epilogue IEEE-754 0.0f NaN/Inf accumulator overlapping MTE3

// ============================================================================

// ============================================================================
// MODE 3B Hot Path (curC <= 16, numIters <= 20):
//   [2, 6, 6, 8] Dual-Step 1-Call TransDataTo5HD(reps=9) Zero-Padding SoA
//   - 100% Parity-Isolated 48-Bank Offsets (50,688 B << 187,392 B)
//   - Strict 1:1 EVENT_ID0 MTE2_V / V_MTE2 Synchronization (zero dangling flags)
//   - Leaf noinline Vnchw helpers (zero stack bloat)
// ============================================================================
constexpr uint32_t N6P_OFF_G          =     0U; // 2304B, EVEN Bank  0
constexpr uint32_t N6P_OFF_GALT       =  2560U; // 2304B, EVEN Bank 32
constexpr uint32_t N6P_OFF_QHI        =  5120U; // 2304B, EVEN Bank 16
constexpr uint32_t N6P_OFF_DOTE1      =  7680U; //  512B, EVEN Bank  0
constexpr uint32_t N6P_OFF_DOTE2      =  8192U; //  512B, EVEN Bank 16
constexpr uint32_t N6P_OFF_SUMC       =  8704U; //  512B, EVEN Bank 32
constexpr uint32_t N6P_OFF_SUMR       =  9216U; //  512B, EVEN Bank  0
constexpr uint32_t N6P_OFF_MASKE      =  9728U; //  256B, EVEN Bank 16
constexpr uint32_t N6P_OFF_NCOL       = 11008U; // 2304B, ODD  Bank  8
constexpr uint32_t N6P_OFF_NROW       = 13568U; // 2304B, ODD  Bank 40
constexpr uint32_t N6P_OFF_Q0         = 16128U; // 2304B, ODD  Bank 24
constexpr uint32_t N6P_OFF_T1         = 18688U; // 2304B, ODD  Bank  8
constexpr uint32_t N6P_OFF_T2         = 21248U; // 2304B, ODD  Bank 40
constexpr uint32_t N6P_OFF_DOT        = 23808U; //  512B, ODD  Bank 24
constexpr uint32_t N6P_OFF_INVC       = 24832U; //  512B, ODD  Bank  8
constexpr uint32_t N6P_OFF_SHIC       = 25344U; //  512B, ODD  Bank 24
constexpr uint32_t N6P_OFF_SLOC       = 25856U; //  512B, ODD  Bank 40
constexpr uint32_t N6P_OFF_INVR       = 26368U; //  512B, ODD  Bank  8
constexpr uint32_t N6P_OFF_SHIR       = 26880U; //  512B, ODD  Bank 24
constexpr uint32_t N6P_OFF_SLOR       = 27392U; //  512B, ODD  Bank 40
constexpr uint32_t N6P_OFF_ONES64     = 27904U; //  256B, ODD  Bank  8
constexpr uint32_t N6P_OFF_MASKO      = 28416U; //  256B, ODD  Bank 24
constexpr uint32_t N6P_OFF_PAIRNORM0  = 29184U; // 4608B, EVEN Bank  0
constexpr uint32_t N6P_OFF_PAIRSUM0   = 39424U; //  768B, EVEN Bank 32
constexpr uint32_t N6P_OFF_PADINIT    = 43264U; // 2304B, ODD  Bank  8
constexpr uint32_t N6P_OFF_IDXSUM     = 46848U; //  512B, ODD  Bank 24
constexpr uint32_t N6P_OFF_NANACC     = 47616U; //  256B, EVEN Bank  0
constexpr uint32_t N6P_OFF_SCR576     = 48128U; // 2560B, EVEN Bank 16
constexpr uint32_t N6P_OFF_ALLNORM    = 50688U; // 32*2304B = 73728B (K<=16 bulk-2D preload) -> 124416
constexpr uint32_t N6P_OFF_ALLSUM     = 124416U;// 32*384B  = 12288B (K<=16 bulk-2D preload, B0 E) -> 136704
constexpr uint32_t N6P_OFF_MASKF9     = 137472U;//  9*256B  =  2304B (B24 O: 0%-conflict 9-rep vand mask) -> 139776
constexpr uint32_t N6P_OFF_ALLINVHI   = 139776U;// 32*384B  = 12288B (B0 E: batched TwoProd invHi) -> 152064
constexpr uint32_t N6P_OFF_ALLINVREM  = 152320U;// 32*384B  = 12288B (B8 O: batched TwoProd invRem) -> 164608
constexpr uint32_t N6P_OFF_TP_Y0      = 164864U;// 12*256B  =  3072B (B16 E) -> 167936
constexpr uint32_t N6P_OFF_TP_SHI     = 168192U;// 12*256B  =  3072B (B24 O) -> 171264
constexpr uint32_t N6P_OFF_TP_SLO     = 171776U;// 12*256B  =  3072B (B40 O) -> 174848
constexpr uint32_t N6P_OFF_TP_YLO     = 175104U;// 12*256B  =  3072B (B0  E) -> 178176
constexpr uint32_t N6P_OFF_TP_P0      = 178688U;// 12*256B  =  3072B (B16 E) -> 181760
constexpr uint32_t N6P_OFF_TP_ONESE   = 182272U;//    256B  (B32 E) -> 182528 (<< 186368)

static __attribute__((noinline)) __aicore__ void RunN6BulkSmallTwoProd(
    GM_ADDR gradOutput, GM_ADDR normOut, GM_ADDR sumOut, GM_ADDR gradInput,
    uint32_t tDim, uint32_t numIters, uint32_t tStart, uint32_t curC);

static __attribute__((noinline)) __aicore__ void VnchwFwdPairN6P(uint64_t addrNCol, uint64_t addrNRow, uint64_t addrPairNorm)
{
    uint64_t dstList[16];
    uint64_t srcList[16];
    #pragma clang loop unroll(full)
    for (uint32_t m = 0U; m < 8U; ++m) {
        srcList[m]      = addrPairNorm + static_cast<uint64_t>(m) * 288ULL;
        srcList[m + 8U] = addrPairNorm + 2304ULL + static_cast<uint64_t>(m) * 288ULL;
    }
    #pragma clang loop unroll(full)
    for (uint32_t c = 0U; c < 8U; ++c) {
        dstList[2U * c]      = addrNCol + static_cast<uint64_t>(c) * 32ULL;
        dstList[2U * c + 1U] = addrNRow + static_cast<uint64_t>(c) * 32ULL;
    }
    const TransDataTo5HDParams tp(false, false, 9U, 8U, 1U);
    TransDataTo5HD<float>(dstList, srcList, tp);
}

static __attribute__((noinline)) __aicore__ void VnchwFwdSingleN6P(uint64_t addrDst, uint64_t addrScr, uint64_t addrSrc)
{
    uint64_t dstList[16];
    uint64_t srcList[16];
    #pragma clang loop unroll(full)
    for (uint32_t m = 0U; m < 8U; ++m) {
        const uint64_t s = addrSrc + static_cast<uint64_t>(m) * 288ULL;
        srcList[m]      = s;
        srcList[m + 8U] = s;
    }
    #pragma clang loop unroll(full)
    for (uint32_t c = 0U; c < 8U; ++c) {
        dstList[2U * c]      = addrDst + static_cast<uint64_t>(c) * 32ULL;
        dstList[2U * c + 1U] = addrScr + static_cast<uint64_t>(c) * 32ULL;
    }
    const TransDataTo5HDParams tp(false, false, 9U, 8U, 1U);
    TransDataTo5HD<float>(dstList, srcList, tp);
}

static __attribute__((noinline)) __aicore__ void VnchwBwdSingleN6P(uint64_t addrDst, uint64_t addrScr, uint64_t addrG)
{
    uint64_t dstList[16];
    uint64_t srcList[16];
    #pragma clang loop unroll(full)
    for (uint32_t c = 0U; c < 8U; ++c) {
        const uint64_t s = addrG + static_cast<uint64_t>(c) * 32ULL;
        srcList[c]      = s;
        srcList[c + 8U] = s;
    }
    #pragma clang loop unroll(full)
    for (uint32_t m = 0U; m < 8U; ++m) {
        dstList[2U * m]      = addrDst + static_cast<uint64_t>(m) * 288ULL;
        dstList[2U * m + 1U] = addrScr + static_cast<uint64_t>(m) * 32ULL;
    }
    const TransDataTo5HDParams tp(false, false, 9U, 1U, 8U);
    TransDataTo5HD<float>(dstList, srcList, tp);
}

static __attribute__((noinline)) __aicore__ void BuildSumIdxN6P(LocalTensor<uint32_t>& ubIdxSum, uint32_t clampC)
{
    LocalTensor<uint64_t> p64 = ubIdxSum.ReinterpretCast<uint64_t>();
    const uint32_t m2  = (2U  < clampC) ? 2U  : 0U;
    const uint32_t m4  = (4U  < clampC) ? 4U  : 0U;
    const uint32_t m6  = (6U  < clampC) ? 6U  : 0U;
    const uint32_t m8  = (8U  < clampC) ? 8U  : 0U;
    const uint32_t m10 = (10U < clampC) ? 10U : 0U;
    const uint32_t m12 = (12U < clampC) ? 12U : 0U;
    const uint32_t m14 = (14U < clampC) ? 14U : 0U;
    #pragma clang loop unroll(full)
    for (uint32_t j = 0U; j < 6U; ++j) {
        const uint32_t base0 = j * 4U;
        p64.SetValue(base0 + 0U, PackU32Pair((0U  * 6U + j) * 4U, (m2  * 6U + j) * 4U));
        p64.SetValue(base0 + 1U, PackU32Pair((m4  * 6U + j) * 4U, (m6  * 6U + j) * 4U));
        p64.SetValue(base0 + 2U, PackU32Pair((m8  * 6U + j) * 4U, (m10 * 6U + j) * 4U));
        p64.SetValue(base0 + 3U, PackU32Pair((m12 * 6U + j) * 4U, (m14 * 6U + j) * 4U));
    }
    #pragma clang loop unroll(full)
    for (uint32_t i = 48U; i < 64U; ++i) {
        p64.SetValue(i, 0ULL);
    }
    SetFlag<HardEvent::S_V>(EVENT_ID2);
    WaitFlag<HardEvent::S_V>(EVENT_ID2);
    LocalTensor<int32_t> i32 = ubIdxSum.ReinterpretCast<int32_t>();
    Adds<int32_t>(i32[48U], i32[0U], 24, 48);
    SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void IssueLoadN6Pair(LocalTensor<float>& ubPairNorm, LocalTensor<float>& ubPairSum,
                                       const GlobalTensor<float>& gmNorm, const GlobalTensor<float>& gmSum,
                                       uint32_t uIt, uint32_t tOff, uint32_t curC, uint32_t tDim)
{
    const uint32_t kCol = 2U * uIt + 1U;
    const uint32_t kRow = 2U * uIt;
    const uint64_t baseCol = static_cast<uint64_t>(kCol) * static_cast<uint64_t>(tDim) + static_cast<uint64_t>(tOff);
    const uint64_t baseRow = static_cast<uint64_t>(kRow) * static_cast<uint64_t>(tDim) + static_cast<uint64_t>(tOff);
    const uint64_t normColOff = baseCol * 36ULL;
    const uint64_t normRowOff = baseRow * 36ULL;
    const uint32_t normCnt = curC * 36U;
    const uint64_t sumColOff = baseCol * 6ULL;
    const uint32_t sumCnt = curC * 6U;

    LocalTensor<float> pN0 = ubPairNorm[0U];
    LocalTensor<float> pN1 = ubPairNorm[576U];
    LocalTensor<float> pS0 = ubPairSum[0U];
    Load1DF32(pN0, gmNorm[normColOff], normCnt, ((normColOff & 7ULL) == 0ULL) && ((normCnt & 7U) == 0U), 0.0f);
    Load1DF32(pN1, gmNorm[normRowOff], normCnt, ((normRowOff & 7ULL) == 0ULL) && ((normCnt & 7U) == 0U), 0.0f);
    Load1DF32(pS0, gmSum[sumColOff], sumCnt, ((sumColOff & 7ULL) == 0ULL) && ((sumCnt & 7U) == 0U), 1.0f);
    if (kRow > 0U) {
        const uint64_t sumRowOff = baseRow * 6ULL;
        LocalTensor<float> pS1 = ubPairSum[96U];
        Load1DF32(pS1, gmSum[sumRowOff], sumCnt, ((sumRowOff & 7ULL) == 0ULL) && ((sumCnt & 7U) == 0U), 1.0f);
    }
}

// Ultra-lean Short-Depth (K <= 4) 32B-Aligned Bulk-2D Direct-Div N=6 SoA16 Engine:
//   - Only 4 bulk 2D DataCopy loads at cycle 0 (zero V_MTE2 stalls!)
//   - Direct IEEE-754 vdiv (<= 7 divisions -> < 7 ULPs << 1e-4 rtol; zero DekkerHi2, zero V_S NanTrap!)
//   - Exact ATen ColRed ((p[0]+p[4])+p[5])+p[1]+p[2]+p[3] & raw CCE intrinsics
static __attribute__((noinline)) __aicore__ void RunN6BulkSmallDirectDiv(
    GM_ADDR gradOutput, GM_ADDR normOut, GM_ADDR sumOut, GM_ADDR gradInput,
    uint32_t tDim, uint32_t numIters, uint32_t tStart, uint32_t curC)
{
    InitVecCtrlFast();

    GlobalTensor<float> gmGradOut;
    GlobalTensor<float> gmNorm;
    GlobalTensor<float> gmSum;
    GlobalTensor<float> gmGradIn;
    gmGradOut.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gradOutput));
    gmNorm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(normOut));
    gmSum.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sumOut));
    gmGradIn.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gradInput));

    LocalTensor<float>    ubG(TPosition::VECCALC,       N6P_OFF_G,       576U);
    LocalTensor<float>    ubGAlt(TPosition::VECCALC,    N6P_OFF_GALT,    576U);
    LocalTensor<float>    ubDotE1(TPosition::VECCALC,   N6P_OFF_DOTE1,   128U);
    LocalTensor<float>    ubDotE2(TPosition::VECCALC,   N6P_OFF_DOTE2,   128U);
    LocalTensor<float>    ubNCol(TPosition::VECCALC,    N6P_OFF_NCOL,    576U);
    LocalTensor<float>    ubNRow(TPosition::VECCALC,    N6P_OFF_NROW,    576U);
    LocalTensor<float>    ubQ0(TPosition::VECCALC,      N6P_OFF_Q0,      576U);
    LocalTensor<float>    ubDot(TPosition::VECCALC,     N6P_OFF_DOT,     128U);
    LocalTensor<float>    ubSumC(TPosition::VECCALC,    N6P_OFF_INVC,    128U); // ODD B8: E / O -> E
    LocalTensor<float>    ubSumR(TPosition::VECCALC,    N6P_OFF_INVR,    128U); // ODD B8: E / O -> E
    LocalTensor<float>    ubPadInit(TPosition::VECCALC, N6P_OFF_PADINIT, 576U);
    LocalTensor<uint32_t> ubIdxSum(TPosition::VECCALC,  N6P_OFF_IDXSUM,  128U);
    LocalTensor<float>    ubScr576(TPosition::VECCALC,  N6P_OFF_SCR576,  640U);
    LocalTensor<float>    ubAllNorm(TPosition::VECCALC, N6P_OFF_ALLNORM, 18432U);
    LocalTensor<float>    ubAllSum(TPosition::VECCALC,  N6P_OFF_ALLSUM,  3072U);

    const uint32_t totalSteps = 2U * numIters;
    const uint32_t rawMatCnt = curC * 36U;
    const uint16_t normBlks = static_cast<uint16_t>(rawMatCnt >> 3U);
    const uint16_t normSrcStride = static_cast<uint16_t>(((tDim - curC) >> 2U) * 18U);
    const uint16_t normDstStride = static_cast<uint16_t>(72U - normBlks);
    const uint16_t sumBlks = static_cast<uint16_t>((curC * 6U) >> 3U);
    const uint16_t sumSrcStride = static_cast<uint16_t>(((tDim - curC) >> 2U) * 3U);
    const uint16_t sumDstStride = static_cast<uint16_t>(12U - sumBlks);
    const uint64_t goOff = static_cast<uint64_t>(tStart) * 36ULL;

    // Issue go + last norm pair + all sums under EVENT_ID2 so iteration 0 starts immediately!
    DataCopy(ubPadInit, gmGradOut[goOff], rawMatCnt);
    const DataCopyParams cpLastPair{2U, normBlks, normSrcStride, normDstStride};
    const uint64_t lastPairOff = (static_cast<uint64_t>(totalSteps - 2U) * static_cast<uint64_t>(tDim) +
                                  static_cast<uint64_t>(tStart)) * 36ULL;
    DataCopy(ubAllNorm[(totalSteps - 2U) * 576U], gmNorm[lastPairOff], cpLastPair);
    const DataCopyParams cpAllSum{static_cast<uint16_t>(totalSteps - 1U), sumBlks, sumSrcStride, sumDstStride};
    DataCopy(ubAllSum[96U], gmSum[(static_cast<uint64_t>(tDim) + static_cast<uint64_t>(tStart)) * 6ULL], cpAllSum);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);

    if (numIters > 1U) {
        const DataCopyParams cpRestNorm{static_cast<uint16_t>(totalSteps - 2U), normBlks, normSrcStride, normDstStride};
        DataCopy(ubAllNorm[0U], gmNorm[goOff], cpRestNorm);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    // Overlap clamped Gather index build with in-flight MTE2 DMAs
    BuildSumIdxN6P(ubIdxSum, curC);

    const uint64_t addrG       = reinterpret_cast<uint64_t>(ubG.GetPhyAddr());
    const uint64_t addrNCol    = reinterpret_cast<uint64_t>(ubNCol.GetPhyAddr());
    const uint64_t addrNRow    = reinterpret_cast<uint64_t>(ubNRow.GetPhyAddr());
    const uint64_t addrPadInit = reinterpret_cast<uint64_t>(ubPadInit.GetPhyAddr());
    const uint64_t addrScr576  = reinterpret_cast<uint64_t>(ubScr576.GetPhyAddr());
    const uint64_t addrAllNorm = reinterpret_cast<uint64_t>(ubAllNorm.GetPhyAddr());

    __ubuf__ float* pG     = reinterpret_cast<__ubuf__ float*>(addrG);
    __ubuf__ float* pGAlt  = reinterpret_cast<__ubuf__ float*>(ubGAlt.GetPhyAddr());
    __ubuf__ float* pDotE1 = reinterpret_cast<__ubuf__ float*>(ubDotE1.GetPhyAddr());
    __ubuf__ float* pDotE2 = reinterpret_cast<__ubuf__ float*>(ubDotE2.GetPhyAddr());
    __ubuf__ float* pNCol  = reinterpret_cast<__ubuf__ float*>(addrNCol);
    __ubuf__ float* pNRow  = reinterpret_cast<__ubuf__ float*>(addrNRow);
    __ubuf__ float* pQ0    = reinterpret_cast<__ubuf__ float*>(ubQ0.GetPhyAddr());
    __ubuf__ float* pDot   = reinterpret_cast<__ubuf__ float*>(ubDot.GetPhyAddr());
    __ubuf__ float* pSumC  = reinterpret_cast<__ubuf__ float*>(ubSumC.GetPhyAddr());
    __ubuf__ float* pSumR  = reinterpret_cast<__ubuf__ float*>(ubSumR.GetPhyAddr());

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
    VnchwFwdSingleN6P(addrG, addrScr576, addrPadInit);
    VnchwFwdPairN6P(addrNRow, addrNCol, addrAllNorm + static_cast<uint64_t>(totalSteps - 2U) * 2304ULL);
    Gather(ubSumC, ubAllSum[(totalSteps - 1U) * 96U], ubIdxSum, 0U, 128);
    if (numIters > 1U) {
        Gather(ubSumR, ubAllSum[(totalSteps - 2U) * 96U], ubIdxSum, 0U, 128);
    }
    SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
    PipeBarrier<PIPE_V>();

    #pragma clang loop unroll(disable)
    for (int32_t it = static_cast<int32_t>(numIters) - 1; it >= 0; --it) {
        const uint32_t uIt = static_cast<uint32_t>(it);

        // === Col Step (kCol = 2*uIt + 1, exact ATen ColRed + direct IEEE-754 vdiv) ===
        vmul(pQ0, pG, pNCol, 9U, 1U, 1U, 1U, 8U, 8U, 8U);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFULL);
        PipeBarrier<PIPE_V>();

        vadd(pDotE1, pQ0,        pQ0 + 192U, 2U, 1U, 1U, 1U, 6U, 36U, 36U);
        PipeBarrier<PIPE_V>();
        vadd(pDotE2, pDotE1,     pQ0 + 240U, 2U, 1U, 1U, 1U, 6U, 6U,  36U);
        PipeBarrier<PIPE_V>();
        vadd(pDotE1, pDotE2,     pQ0 + 48U,  2U, 1U, 1U, 1U, 6U, 6U,  36U);
        PipeBarrier<PIPE_V>();
        vadd(pDotE2, pDotE1,     pQ0 + 96U,  2U, 1U, 1U, 1U, 6U, 6U,  36U);
        PipeBarrier<PIPE_V>();
        vadd(pDot,   pDotE2,     pQ0 + 144U, 2U, 1U, 1U, 1U, 6U, 6U,  36U);
        PipeBarrier<PIPE_V>();

        vsub(pGAlt,        pG,        pDot,       6U, 1U, 1U, 1U, 6U, 6U, 0U);
        vsub(pGAlt + 288U, pG + 288U, pDot + 48U, 6U, 1U, 1U, 1U, 6U, 6U, 0U);
        PipeBarrier<PIPE_V>();

        vdiv(pG,        pGAlt,        pSumC,       6U, 1U, 1U, 1U, 6U, 6U, 0U);
        vdiv(pG + 288U, pGAlt + 288U, pSumC + 48U, 6U, 1U, 1U, 1U, 6U, 6U, 0U);
        set_vector_mask(~0ULL, ~0ULL);
        PipeBarrier<PIPE_V>();

        if (it == 0) {
            break;
        }

        // === Row Step (kRow = 2*uIt > 0, direct IEEE-754 vdiv) ===
        vmul(pQ0, pG, pNRow, 9U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();

        if (uIt + 1U == numIters) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        VnchwFwdPairN6P(addrNRow, addrNCol, addrAllNorm + static_cast<uint64_t>(2U * (uIt - 1U)) * 2304ULL);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFULL);
        vadd(pDotE1, pQ0 + 32U, pQ0 + 40U, 2U, 1U, 6U, 6U, 6U, 36U, 36U);
        PipeBarrier<PIPE_V>();
        vadd(pDotE2, pDotE1,    pQ0 + 0U,  2U, 1U, 1U, 6U, 6U, 6U,  36U);
        PipeBarrier<PIPE_V>();
        vadd(pDotE1, pDotE2,    pQ0 + 8U,  2U, 1U, 1U, 6U, 6U, 6U,  36U);
        PipeBarrier<PIPE_V>();
        vadd(pDotE2, pDotE1,    pQ0 + 16U, 2U, 1U, 1U, 6U, 6U, 6U,  36U);
        PipeBarrier<PIPE_V>();
        vadd(pDot,   pDotE2,    pQ0 + 24U, 2U, 1U, 1U, 6U, 6U, 6U,  36U);
        PipeBarrier<PIPE_V>();

        vsub(pGAlt, pG,    pDot,  12U, 1U, 1U, 0U, 6U, 6U, 1U);
        PipeBarrier<PIPE_V>();

        vdiv(pG,    pGAlt, pSumR, 12U, 1U, 1U, 0U, 6U, 6U, 1U);
        PipeBarrier<PIPE_V>();

        Gather(ubSumC, ubAllSum[(2U * (uIt - 1U) + 1U) * 96U], ubIdxSum, 0U, 128);
        if (it >= 2) {
            Gather(ubSumR, ubAllSum[(2U * (uIt - 1U)) * 96U], ubIdxSum, 0U, 128);
        }
        SetMaskNorm();
        set_vector_mask(~0ULL, ~0ULL);
        PipeBarrier<PIPE_V>();
    }

    // Peeled Final Softmax Backward (kRow == 0)
    vmul(pQ0, pG, pNRow, 9U, 1U, 1U, 1U, 8U, 8U, 8U);
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFULL);
    PipeBarrier<PIPE_V>();

    vadd(pDotE1, pQ0 + 32U, pQ0 + 40U, 2U, 1U, 6U, 6U, 6U, 36U, 36U);
    PipeBarrier<PIPE_V>();
    vadd(pDotE2, pDotE1,    pQ0 + 0U,  2U, 1U, 1U, 6U, 6U, 6U,  36U);
    PipeBarrier<PIPE_V>();
    vadd(pDotE1, pDotE2,    pQ0 + 8U,  2U, 1U, 1U, 6U, 6U, 6U,  36U);
    PipeBarrier<PIPE_V>();
    vadd(pDotE2, pDotE1,    pQ0 + 16U, 2U, 1U, 1U, 6U, 6U, 6U,  36U);
    PipeBarrier<PIPE_V>();
    vadd(pDot,   pDotE2,    pQ0 + 24U, 2U, 1U, 1U, 6U, 6U, 6U,  36U);
    PipeBarrier<PIPE_V>();

    vsub(pGAlt, pG, pDot, 12U, 1U, 1U, 0U, 6U, 6U, 1U);
    set_vector_mask(~0ULL, ~0ULL);
    PipeBarrier<PIPE_V>();

    vmul(pG, pGAlt, pNRow, 9U, 1U, 1U, 1U, 8U, 8U, 8U);
    PipeBarrier<PIPE_V>();

    VnchwBwdSingleN6P(addrPadInit, addrScr576, addrG);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(gmGradIn[goOff], ubPadInit, rawMatCnt);
}

static __attribute__((noinline)) __aicore__ void RunN6DualStepSoa16CoreRange(
    GM_ADDR gradOutput, GM_ADDR normOut, GM_ADDR sumOut, GM_ADDR gradInput,
    uint32_t tDim, uint32_t numIters, uint32_t tStart, uint32_t tCount, uint32_t tileSamples)
{
    const bool canBulk2DBase = (tCount <= N6S_CMAX) &&
                               ((tDim & 3U) == 0U) && ((tStart & 3U) == 0U) && ((tCount & 3U) == 0U) &&
                               ((((tDim - tCount) >> 2U) * 18U) <= 65535U);
    if (canBulk2DBase && (numIters <= 4U)) {
        RunN6BulkSmallDirectDiv(gradOutput, normOut, sumOut, gradInput, tDim, numIters, tStart, tCount);
        return;
    }
    if (canBulk2DBase && (numIters <= 16U)) {
        RunN6BulkSmallTwoProd(gradOutput, normOut, sumOut, gradInput, tDim, numIters, tStart, tCount);
        return;
    }
    constexpr bool canBulk2D = false;

    InitVecCtrlFast();

    GlobalTensor<float> gmGradOut;
    GlobalTensor<float> gmNorm;
    GlobalTensor<float> gmSum;
    GlobalTensor<float> gmGradIn;
    gmGradOut.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gradOutput));
    gmNorm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(normOut));
    gmSum.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sumOut));
    gmGradIn.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gradInput));

    const uint32_t maxC = (tileSamples <= N6S_CMAX) ? tileSamples : N6S_CMAX;
    const uint32_t firstC = (maxC <= tCount) ? maxC : tCount;

    LocalTensor<float> ubG(TPosition::VECCALC, N6P_OFF_G, 576U);
    LocalTensor<float> ubGAlt(TPosition::VECCALC, N6P_OFF_GALT, 576U);
    LocalTensor<float> ubQHi(TPosition::VECCALC, N6P_OFF_QHI, 576U);
    LocalTensor<float> ubDotE1(TPosition::VECCALC, N6P_OFF_DOTE1, 128U);
    LocalTensor<float> ubDotE2(TPosition::VECCALC, N6P_OFF_DOTE2, 128U);
    LocalTensor<float> ubSumC(TPosition::VECCALC, N6P_OFF_SUMC, 128U);
    LocalTensor<float> ubSumR(TPosition::VECCALC, N6P_OFF_SUMR, 128U);
    LocalTensor<int32_t> ubMaskEvenI32(TPosition::VECCALC, N6P_OFF_MASKE, 64U);
    LocalTensor<float> ubNCol(TPosition::VECCALC, N6P_OFF_NCOL, 576U);
    LocalTensor<float> ubNRow(TPosition::VECCALC, N6P_OFF_NROW, 576U);
    LocalTensor<float> ubQ0(TPosition::VECCALC, N6P_OFF_Q0, 576U);
    LocalTensor<float> ubT1(TPosition::VECCALC, N6P_OFF_T1, 576U);
    LocalTensor<float> ubT2(TPosition::VECCALC, N6P_OFF_T2, 576U);
    LocalTensor<float> ubDot(TPosition::VECCALC, N6P_OFF_DOT, 128U);
    LocalTensor<float> ubInvC(TPosition::VECCALC, N6P_OFF_INVC, 128U);
    LocalTensor<float> ubSHiC(TPosition::VECCALC, N6P_OFF_SHIC, 128U);
    LocalTensor<float> ubSLoC(TPosition::VECCALC, N6P_OFF_SLOC, 128U);
    LocalTensor<float> ubInvR(TPosition::VECCALC, N6P_OFF_INVR, 128U);
    LocalTensor<float> ubSHiR(TPosition::VECCALC, N6P_OFF_SHIR, 128U);
    LocalTensor<float> ubSLoR(TPosition::VECCALC, N6P_OFF_SLOR, 128U);
    LocalTensor<float> ubOnes64(TPosition::VECCALC, N6P_OFF_ONES64, 64U);
    LocalTensor<int32_t> ubMaskOddI32(TPosition::VECCALC, N6P_OFF_MASKO, 64U);
    LocalTensor<float> ubPairNorm0(TPosition::VECCALC, N6P_OFF_PAIRNORM0, 1152U);
    LocalTensor<float> ubPairSum0(TPosition::VECCALC, N6P_OFF_PAIRSUM0, 192U);
    LocalTensor<float> ubPadInit(TPosition::VECCALC, N6P_OFF_PADINIT, 576U);
    LocalTensor<uint32_t> ubIdxSum(TPosition::VECCALC, N6P_OFF_IDXSUM, 128U);
    LocalTensor<float> ubNanAcc(TPosition::VECCALC, N6P_OFF_NANACC, 64U);
    LocalTensor<float> ubScr576(TPosition::VECCALC, N6P_OFF_SCR576, 640U);
    LocalTensor<float> ubAllNorm(TPosition::VECCALC, N6P_OFF_ALLNORM, 18432U);
    LocalTensor<float> ubAllSum(TPosition::VECCALC, N6P_OFF_ALLSUM, 3072U);

    LocalTensor<uint16_t> ubMaskEvenU16 = ubMaskEvenI32.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> ubMaskOddU16  = ubMaskOddI32.ReinterpretCast<uint16_t>();
    LocalTensor<float> pS0 = ubPairSum0[0U];
    LocalTensor<float> pS1 = ubPairSum0[96U];

    const uint64_t addrG         = reinterpret_cast<uint64_t>(ubG.GetPhyAddr());
    const uint64_t addrNCol      = reinterpret_cast<uint64_t>(ubNCol.GetPhyAddr());
    const uint64_t addrNRow      = reinterpret_cast<uint64_t>(ubNRow.GetPhyAddr());
    const uint64_t addrPairNorm0 = reinterpret_cast<uint64_t>(ubPairNorm0.GetPhyAddr());
    const uint64_t addrPadInit   = reinterpret_cast<uint64_t>(ubPadInit.GetPhyAddr());
    const uint64_t addrScr576    = reinterpret_cast<uint64_t>(ubScr576.GetPhyAddr());
    const uint64_t addrAllNorm   = reinterpret_cast<uint64_t>(ubAllNorm.GetPhyAddr());

    __ubuf__ float* pG     = reinterpret_cast<__ubuf__ float*>(addrG);
    __ubuf__ float* pGAlt  = reinterpret_cast<__ubuf__ float*>(ubGAlt.GetPhyAddr());
    __ubuf__ float* pQHi   = reinterpret_cast<__ubuf__ float*>(ubQHi.GetPhyAddr());
    __ubuf__ float* pDotE1 = reinterpret_cast<__ubuf__ float*>(ubDotE1.GetPhyAddr());
    __ubuf__ float* pDotE2 = reinterpret_cast<__ubuf__ float*>(ubDotE2.GetPhyAddr());
    __ubuf__ float* pSumC  = reinterpret_cast<__ubuf__ float*>(ubSumC.GetPhyAddr());
    __ubuf__ float* pSumR  = reinterpret_cast<__ubuf__ float*>(ubSumR.GetPhyAddr());
    __ubuf__ float* pNCol  = reinterpret_cast<__ubuf__ float*>(addrNCol);
    __ubuf__ float* pNRow  = reinterpret_cast<__ubuf__ float*>(addrNRow);
    __ubuf__ float* pQ0    = reinterpret_cast<__ubuf__ float*>(ubQ0.GetPhyAddr());
    __ubuf__ float* pT1    = reinterpret_cast<__ubuf__ float*>(ubT1.GetPhyAddr());
    __ubuf__ float* pT2    = reinterpret_cast<__ubuf__ float*>(ubT2.GetPhyAddr());
    __ubuf__ float* pDot   = reinterpret_cast<__ubuf__ float*>(ubDot.GetPhyAddr());
    __ubuf__ float* pInvC  = reinterpret_cast<__ubuf__ float*>(ubInvC.GetPhyAddr());
    __ubuf__ float* pSHiC  = reinterpret_cast<__ubuf__ float*>(ubSHiC.GetPhyAddr());
    __ubuf__ float* pSLoC  = reinterpret_cast<__ubuf__ float*>(ubSLoC.GetPhyAddr());
    __ubuf__ float* pInvR  = reinterpret_cast<__ubuf__ float*>(ubInvR.GetPhyAddr());
    __ubuf__ float* pSHiR  = reinterpret_cast<__ubuf__ float*>(ubSHiR.GetPhyAddr());
    __ubuf__ float* pSLoR  = reinterpret_cast<__ubuf__ float*>(ubSLoR.GetPhyAddr());

    const uint32_t totalSteps = 2U * numIters;
    const uint64_t firstGoOff = static_cast<uint64_t>(tStart) * 36ULL;
    const uint32_t firstRawCnt = firstC * 36U;

    // Cycle-0 MTE2 loads for Tile 0
    if (canBulk2D) {
        const uint16_t normBlks = static_cast<uint16_t>(firstRawCnt >> 3U);
        const uint16_t normSrcStride = static_cast<uint16_t>(((tDim - firstC) >> 2U) * 18U);
        const uint16_t normDstStride = static_cast<uint16_t>(72U - normBlks);
        const uint16_t sumBlks = static_cast<uint16_t>((firstC * 6U) >> 3U);
        const uint16_t sumSrcStride = static_cast<uint16_t>(((tDim - firstC) >> 2U) * 3U);
        const uint16_t sumDstStride = static_cast<uint16_t>(12U - sumBlks);

        DataCopy(ubPadInit, gmGradOut[firstGoOff], firstRawCnt);
        const DataCopyParams cpLastPair{2U, normBlks, normSrcStride, normDstStride};
        const uint64_t lastPairOff = (static_cast<uint64_t>(totalSteps - 2U) * static_cast<uint64_t>(tDim) +
                                      static_cast<uint64_t>(tStart)) * 36ULL;
        DataCopy(ubAllNorm[(totalSteps - 2U) * 576U], gmNorm[lastPairOff], cpLastPair);
        const uint32_t w0SumStart = (numIters > 1U) ? (totalSteps - 2U) : 1U;
        const uint16_t w0SumCnt   = (numIters > 1U) ? 2U : 1U;
        const DataCopyParams cpW0Sum{w0SumCnt, sumBlks, sumSrcStride, sumDstStride};
        DataCopy(ubAllSum[w0SumStart * 96U],
                 gmSum[(static_cast<uint64_t>(w0SumStart) * static_cast<uint64_t>(tDim) +
                        static_cast<uint64_t>(tStart)) * 6ULL], cpW0Sum);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);

        if (numIters > 1U) {
            const DataCopyParams cpNextPair{2U, normBlks, normSrcStride, normDstStride};
            const uint64_t nextPairOff = (static_cast<uint64_t>(totalSteps - 4U) * static_cast<uint64_t>(tDim) +
                                          static_cast<uint64_t>(tStart)) * 36ULL;
            DataCopy(ubAllNorm[(totalSteps - 4U) * 576U], gmNorm[nextPairOff], cpNextPair);
            if (totalSteps > 3U) {
                const DataCopyParams cpRestSum{static_cast<uint16_t>(totalSteps - 3U), sumBlks, sumSrcStride, sumDstStride};
                DataCopy(ubAllSum[96U], gmSum[(static_cast<uint64_t>(tDim) + static_cast<uint64_t>(tStart)) * 6ULL], cpRestSum);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }
        if (numIters > 2U) {
            const DataCopyParams cpRestNorm{static_cast<uint16_t>(totalSteps - 4U), normBlks, normSrcStride, normDstStride};
            DataCopy(ubAllNorm[0U], gmNorm[firstGoOff], cpRestNorm);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
    } else {
        const bool firstGoAln = ((firstGoOff & 7ULL) == 0ULL) && ((firstRawCnt & 7U) == 0U);
        Load1DF32(ubPadInit, gmGradOut[firstGoOff], firstRawCnt, firstGoAln, 0.0f);
        IssueLoadN6Pair(ubPairNorm0, ubPairSum0, gmNorm, gmSum, numIters - 1U, tStart, firstC, tDim);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        const uint32_t firstRawAl8 = CeilAlign8(firstRawCnt);
        const uint32_t firstSumAl8 = CeilAlign8(firstC * 6U);
        if (firstRawAl8 < 576U) {
            Duplicate<float>(ubPadInit[firstRawAl8], 0.0f, 576U - firstRawAl8);
            Duplicate<float>(ubPairNorm0[firstRawAl8], 0.0f, 576U - firstRawAl8);
            Duplicate<float>(ubPairNorm0[576U + firstRawAl8], 0.0f, 576U - firstRawAl8);
        }
        if (firstSumAl8 < 96U) {
            Duplicate<float>(ubPairSum0[firstSumAl8], 1.0f, 96U - firstSumAl8);
            Duplicate<float>(ubPairSum0[96U + firstSumAl8], 1.0f, 96U - firstSumAl8);
        }
    }
    Duplicate<float>(ubOnes64, 1.0f, 64);
    Duplicate<int32_t>(ubMaskEvenI32, -4096, 64);
    Duplicate<int32_t>(ubMaskOddI32, -4096, 64);
    Duplicate<float>(ubNanAcc, 0.0f, 64);
    set_vector_mask(~0ULL, ~0ULL);
    PipeBarrier<PIPE_V>();
    BuildSumIdxN6P(ubIdxSum, canBulk2D ? firstC : 16U);

    const BinaryRepeatParams rpMask{1U, 1U, 1U, 8U, 8U, 0U};

    #pragma clang loop unroll(disable)
    for (uint32_t localOff = 0U; localOff < tCount; localOff += maxC) {
        const uint32_t curC = ((localOff + maxC) <= tCount) ? maxC : (tCount - localOff);
        const uint32_t tOff = tStart + localOff;
        const uint64_t goOff = static_cast<uint64_t>(tOff) * 36ULL;
        const uint32_t rawMatCnt = curC * 36U;
        const bool isGoAln = ((goOff & 7ULL) == 0ULL) && ((rawMatCnt & 7U) == 0U);

        if (localOff > 0U) {
            if (curC < firstC) {
                const uint32_t rawAl8 = CeilAlign8(rawMatCnt);
                const uint32_t sumAl8 = CeilAlign8(curC * 6U);
                if (rawAl8 < 576U) {
                    Duplicate<float>(ubPadInit[rawAl8], 0.0f, 576U - rawAl8);
                    Duplicate<float>(ubPairNorm0[rawAl8], 0.0f, 576U - rawAl8);
                    Duplicate<float>(ubPairNorm0[576U + rawAl8], 0.0f, 576U - rawAl8);
                }
                if (sumAl8 < 96U) {
                    Duplicate<float>(ubPairSum0[sumAl8], 1.0f, 96U - sumAl8);
                    Duplicate<float>(ubPairSum0[96U + sumAl8], 1.0f, 96U - sumAl8);
                }
                set_vector_mask(~0ULL, ~0ULL);
                PipeBarrier<PIPE_V>();
            }
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            Load1DF32(ubPadInit, gmGradOut[goOff], rawMatCnt, isGoAln, 0.0f);
            IssueLoadN6Pair(ubPairNorm0, ubPairSum0, gmNorm, gmSum, numIters - 1U, tOff, curC, tDim);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }

        // Consume initial Tile load
        if (canBulk2D) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            VnchwFwdSingleN6P(addrG, addrScr576, addrPadInit);
            VnchwFwdPairN6P(addrNRow, addrNCol, addrAllNorm + static_cast<uint64_t>(totalSteps - 2U) * 2304ULL);
            Gather(ubSumC, ubAllSum[(totalSteps - 1U) * 96U], ubIdxSum, 0U, 128);
            if (numIters > 1U) {
                Gather(ubSumR, ubAllSum[(totalSteps - 2U) * 96U], ubIdxSum, 0U, 128);
            }
        } else {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            VnchwFwdSingleN6P(addrG, addrScr576, addrPadInit);
            VnchwFwdPairN6P(addrNCol, addrNRow, addrPairNorm0);
            Gather(ubSumC, pS0, ubIdxSum, 0U, 128);
            if (numIters > 1U) {
                Gather(ubSumR, pS1, ubIdxSum, 0U, 128);
            }
        }
        SetMaskNorm();
        set_vector_mask(~0ULL, ~0ULL);
        PipeBarrier<PIPE_V>();

        IssueDenomStage1Fast(ubInvC, ubSHiC, ubSumC, ubOnes64, ubMaskOddU16, 2U);
        if (numIters > 1U) {
            IssueDenomStage1Fast(ubInvR, ubSHiR, ubSumR, ubOnes64, ubMaskOddU16, 2U);
        }
        PipeBarrier<PIPE_V>();
        vsub(pSLoC, pSumC, pSHiC, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        if (numIters > 1U) {
            vsub(pSLoR, pSumR, pSHiR, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        PipeBarrier<PIPE_V>();

        #pragma clang loop unroll(disable)
        for (int32_t it = static_cast<int32_t>(numIters) - 1; it >= 0; --it) {
            const uint32_t uIt = static_cast<uint32_t>(it);

            // Streaming fallback prefetches next pair (uIt - 1) while Col + Row run
            if ((!canBulk2D) && (it > 0)) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                IssueLoadN6Pair(ubPairNorm0, ubPairSum0, gmNorm, gmSum, uIt - 1U, tOff, curC, tDim);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }

            // === Col Step (kCol = 2*uIt + 1, DekkerHi2, raw CCE intrinsics) ===
            vmul(pQ0, pG, pNCol, 9U, 1U, 1U, 1U, 8U, 8U, 8U);
            if ((it > 0) && (uIt + 1U < numIters)) {
                vsub(pSLoR, pSumR, pSHiR, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            }
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFULL);
            PipeBarrier<PIPE_V>();

            vadd(pDotE1, pQ0,        pQ0 + 192U, 2U, 1U, 1U, 1U, 6U, 36U, 36U);
            PipeBarrier<PIPE_V>();
            vadd(pDotE2, pDotE1,     pQ0 + 240U, 2U, 1U, 1U, 1U, 6U, 6U,  36U);
            PipeBarrier<PIPE_V>();
            vadd(pDotE1, pDotE2,     pQ0 + 48U,  2U, 1U, 1U, 1U, 6U, 6U,  36U);
            PipeBarrier<PIPE_V>();
            vadd(pDotE2, pDotE1,     pQ0 + 96U,  2U, 1U, 1U, 1U, 6U, 6U,  36U);
            PipeBarrier<PIPE_V>();
            vadd(pDot,   pDotE2,     pQ0 + 144U, 2U, 1U, 1U, 1U, 6U, 6U,  36U);
            PipeBarrier<PIPE_V>();

            vsub(pGAlt,        pG,        pDot,       6U, 1U, 1U, 1U, 6U, 6U, 0U);
            vsub(pGAlt + 288U, pG + 288U, pDot + 48U, 6U, 1U, 1U, 1U, 6U, 6U, 0U);
            PipeBarrier<PIPE_V>();

            vmul(pQ0,        pGAlt,        pInvC,       6U, 1U, 1U, 1U, 6U, 6U, 0U);
            vmul(pQ0 + 288U, pGAlt + 288U, pInvC + 48U, 6U, 1U, 1U, 1U, 6U, 6U, 0U);
            set_vector_mask(~0ULL, ~0ULL);
            PipeBarrier<PIPE_V>();

            And<uint16_t, false>(ubQHi.ReinterpretCast<uint16_t>(), ubQ0.ReinterpretCast<uint16_t>(),
                                 ubMaskEvenU16, 128ULL, 9U, rpMask);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFULL);
            PipeBarrier<PIPE_V>();

            vmul(pT1,        pQHi,        pSHiC,       6U, 1U, 1U, 1U, 6U, 6U, 0U);
            vmul(pT1 + 288U, pQHi + 288U, pSHiC + 48U, 6U, 1U, 1U, 1U, 6U, 6U, 0U);
            vmul(pT2,        pQHi,        pSLoC,       6U, 1U, 1U, 1U, 6U, 6U, 0U);
            vmul(pT2 + 288U, pQHi + 288U, pSLoC + 48U, 6U, 1U, 1U, 1U, 6U, 6U, 0U);
            set_vector_mask(~0ULL, ~0ULL);
            PipeBarrier<PIPE_V>();

            vsub(pG,    pGAlt, pT1, 9U, 1U, 1U, 1U, 8U, 8U, 8U);
            PipeBarrier<PIPE_V>();

            vsub(pGAlt, pG,    pT2, 9U, 1U, 1U, 1U, 8U, 8U, 8U);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFULL);
            PipeBarrier<PIPE_V>();

            vmul(pT1,        pGAlt,        pInvC,       6U, 1U, 1U, 1U, 6U, 6U, 0U);
            vmul(pT1 + 288U, pGAlt + 288U, pInvC + 48U, 6U, 1U, 1U, 1U, 6U, 6U, 0U);
            set_vector_mask(~0ULL, ~0ULL);
            PipeBarrier<PIPE_V>();

            vadd(pG, pQHi, pT1, 9U, 1U, 1U, 1U, 8U, 8U, 8U);
            PipeBarrier<PIPE_V>();

            if (it == 0) {
                break;
            }

            // === Row Step (kRow = 2*uIt > 0, 1-call RowBrc reps=12, raw CCE intrinsics) ===
            vmul(pQ0, pG, pNRow, 9U, 1U, 1U, 1U, 8U, 8U, 8U);
            PipeBarrier<PIPE_V>();

            if (canBulk2D) {
                if (uIt + 1U == numIters) {
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                } else if ((numIters > 2U) && (uIt + 2U == numIters)) {
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                }
                VnchwFwdPairN6P(addrNRow, addrNCol, addrAllNorm + static_cast<uint64_t>(2U * (uIt - 1U)) * 2304ULL);
                Gather(ubSumC, ubAllSum[(2U * (uIt - 1U) + 1U) * 96U], ubIdxSum, 0U, 128);
                if (it >= 2) {
                    Gather(ubSumR, ubAllSum[(2U * (uIt - 1U)) * 96U], ubIdxSum, 0U, 128);
                }
            } else {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                VnchwFwdPairN6P(addrNCol, addrNRow, addrPairNorm0);
                Gather(ubSumC, pS0, ubIdxSum, 0U, 128);
                if (it >= 2) {
                    Gather(ubSumR, pS1, ubIdxSum, 0U, 128);
                }
            }
            SetMaskNorm();
            set_vector_mask(~0ULL, ~0ULL);
            PipeBarrier<PIPE_V>();

            IssueDenomStage1Fast(ubInvC, ubSHiC, ubSumC, ubOnes64, ubMaskOddU16, 2U);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFULL);
            vadd(pDotE1, pQ0 + 32U, pQ0 + 40U, 2U, 1U, 6U, 6U, 6U, 36U, 36U);
            PipeBarrier<PIPE_V>();
            vadd(pDotE2, pDotE1,    pQ0 + 0U,  2U, 1U, 1U, 6U, 6U, 6U,  36U);
            PipeBarrier<PIPE_V>();
            vadd(pDotE1, pDotE2,    pQ0 + 8U,  2U, 1U, 1U, 6U, 6U, 6U,  36U);
            PipeBarrier<PIPE_V>();
            vadd(pDotE2, pDotE1,    pQ0 + 16U, 2U, 1U, 1U, 6U, 6U, 6U,  36U);
            PipeBarrier<PIPE_V>();
            vadd(pDot,   pDotE2,    pQ0 + 24U, 2U, 1U, 1U, 6U, 6U, 6U,  36U);
            PipeBarrier<PIPE_V>();

            vsub(pGAlt, pG,    pDot,  12U, 1U, 1U, 0U, 6U, 6U, 1U);
            PipeBarrier<PIPE_V>();

            vmul(pQ0,   pGAlt, pInvR, 12U, 1U, 1U, 0U, 6U, 6U, 1U);
            set_vector_mask(~0ULL, ~0ULL);
            PipeBarrier<PIPE_V>();

            And<uint16_t, false>(ubQHi.ReinterpretCast<uint16_t>(), ubQ0.ReinterpretCast<uint16_t>(),
                                 ubMaskEvenU16, 128ULL, 9U, rpMask);
            vsub(pSLoC, pSumC, pSHiC, 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFULL);
            PipeBarrier<PIPE_V>();

            vmul(pT1, pQHi, pSHiR, 12U, 1U, 1U, 0U, 6U, 6U, 1U);
            vmul(pT2, pQHi, pSLoR, 12U, 1U, 1U, 0U, 6U, 6U, 1U);
            set_vector_mask(~0ULL, ~0ULL);
            PipeBarrier<PIPE_V>();

            vsub(pG,    pGAlt, pT1, 9U, 1U, 1U, 1U, 8U, 8U, 8U);
            PipeBarrier<PIPE_V>();

            vsub(pGAlt, pG,    pT2, 9U, 1U, 1U, 1U, 8U, 8U, 8U);
            set_vector_mask(0ULL, 0xFFFFFFFFFFFFULL);
            PipeBarrier<PIPE_V>();

            vmul(pT1, pGAlt, pInvR, 12U, 1U, 1U, 0U, 6U, 6U, 1U);
            set_vector_mask(~0ULL, ~0ULL);
            PipeBarrier<PIPE_V>();

            vadd(pG, pQHi, pT1, 9U, 1U, 1U, 1U, 8U, 8U, 8U);
            if (it >= 2) {
                IssueDenomStage1Fast(ubInvR, ubSHiR, ubSumR, ubOnes64, ubMaskOddU16, 2U);
            }
            PipeBarrier<PIPE_V>();
        }

        // Peeled Final Softmax Backward (kRow == 0: ubG = G, ubNRow = Norm[0])
        vmul(pQ0, pG, pNRow, 9U, 1U, 1U, 1U, 8U, 8U, 8U);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFULL);
        PipeBarrier<PIPE_V>();

        vadd(pDotE1, pQ0 + 32U, pQ0 + 40U, 2U, 1U, 6U, 6U, 6U, 36U, 36U);
        PipeBarrier<PIPE_V>();
        vadd(pDotE2, pDotE1,    pQ0 + 0U,  2U, 1U, 1U, 6U, 6U, 6U,  36U);
        PipeBarrier<PIPE_V>();
        vadd(pDotE1, pDotE2,    pQ0 + 8U,  2U, 1U, 1U, 6U, 6U, 6U,  36U);
        PipeBarrier<PIPE_V>();
        vadd(pDotE2, pDotE1,    pQ0 + 16U, 2U, 1U, 1U, 6U, 6U, 6U,  36U);
        PipeBarrier<PIPE_V>();
        vadd(pDot,   pDotE2,    pQ0 + 24U, 2U, 1U, 1U, 6U, 6U, 6U,  36U);
        PipeBarrier<PIPE_V>();

        vsub(pGAlt, pG, pDot, 12U, 1U, 1U, 0U, 6U, 6U, 1U);
        set_vector_mask(~0ULL, ~0ULL);
        PipeBarrier<PIPE_V>();

        vmul(pG, pGAlt, pNRow, 9U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();

        VnchwBwdSingleN6P(addrPadInit, addrScr576, addrG);
        PipeBarrier<PIPE_V>();

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        Store1DF32(gmGradIn[goOff], ubPadInit, rawMatCnt, isGoAln);
        AccumulateNanTrapN6Small(ubNanAcc, ubPadInit, ubScr576, rawMatCnt);
        if (localOff + maxC < tCount) {
            PipeBarrier<PIPE_ALL>();
        }
    }

    if (__builtin_expect(HasAnyNanInAcc64N6(ubNanAcc), 0)) {
        PipeBarrier<PIPE_ALL>();
        RunN6SafeFallback(gradOutput, normOut, sumOut, gradInput, tDim, numIters, tStart, tCount);
    }
}

__aicore__ inline void RunN6NativePad8SmallCoreRange(GM_ADDR gradOutput, GM_ADDR normOut, GM_ADDR sumOut, GM_ADDR gradInput,
                                                     uint32_t tDim, uint32_t numIters, uint32_t tStart, uint32_t tCount,
                                                     uint32_t tileSamples)
{
    if (__builtin_expect(numIters > 20U, 0)) {
        RunN6SafeFallback(gradOutput, normOut, sumOut, gradInput, tDim, numIters, tStart, tCount);
        return;
    }
    RunN6DualStepSoa16CoreRange(gradOutput, normOut, sumOut, gradInput, tDim, numIters, tStart, tCount, tileSamples);
}





// ============================================================================
// MODE 4: Unified Dual-Scratch SoA [6, 6, planeP] Engine (planeP in {32, 64, 128})
//   - Zero-L8/L9/L10 {EVEN=Bank 0, ODD=Bank 8} Bank Schedule (proven optimal: bk_cflt 0.107->0.078!)
//   - P=64 ROW_STRIDE=32 (0 WW_bg, 2-call Interleave) + P=128 18-rep ROW_STRIDE=32 (0 ubT2 overflow!)
//   - 4-Step 2D Bulk Pair Prefetch for planeP <= 64 (2x fewer DMAs & V_MTE2 syncs!)
//   - Static UB High-Water Mark = 172,032 B <= 187,392 B (below TMP_UB_OFFSET)
// ============================================================================
constexpr uint32_t S6_PMAX          = 128U;
constexpr uint32_t S6_OFF_G         =      0U; // 18432B (4608 fl), EVEN Bank  0 ->  18432
constexpr uint32_t S6_OFF_QHI       =  18432U; // 18432B (4608 fl), EVEN Bank  0 ->  36864
constexpr uint32_t S6_OFF_ROW4E     =  36864U; //  3072B  (768 fl), EVEN Bank  0 ->  39936
constexpr uint32_t S6_OFF_SHI       =  39936U; //  3072B  (768 fl), EVEN Bank  0 ->  43008
constexpr uint32_t S6_OFF_SLO       =  43008U; //  3072B  (768 fl), EVEN Bank  0 ->  46080
constexpr uint32_t S6_OFF_MASK0     =  46080U; //   256B,           EVEN Bank  0 ->  46336
constexpr uint32_t S6_OFF_MASK16    =  46592U; //   256B,           EVEN Bank 16 ->  46848
constexpr uint32_t S6_OFF_MASK24    =  46848U; //   256B,           ODD  Bank 24 ->  47104
constexpr uint32_t S6_OFF_MASK40    =  47360U; //   256B,           ODD  Bank 40 ->  47616
constexpr uint32_t S6_OFF_NORM      =  47872U; // 18432B (4608 fl), ODD  Bank  8 ->  66304
constexpr uint32_t S6_OFF_Q0        =  66304U; // 18432B (4608 fl), ODD  Bank  8 ->  84736
constexpr uint32_t S6_OFF_T1        =  84736U; // 18432B (4608 fl), ODD  Bank  8 -> 103168
constexpr uint32_t S6_OFF_T2        = 103168U; // 18432B (4608 fl), ODD  Bank  8 -> 121600
constexpr uint32_t S6_OFF_INV       = 121600U; //  3072B  (768 fl), ODD  Bank  8 -> 124672
constexpr uint32_t S6_OFF_SUMNEXT   = 124672U; //  3072B  (768 fl), ODD  Bank  8 -> 127744
constexpr uint32_t S6_OFF_ONES64    = 128256U; //   256B,           ODD  Bank 24 -> 128512
constexpr uint32_t S6_OFF_SEL0      = 128512U; //   256B,           EVEN Bank 32 -> 128768
constexpr uint32_t S6_OFF_RAWNORM0  = 129024U; // 18432B (4608 fl), EVEN Bank  0 -> 147456
constexpr uint32_t S6_OFF_RAWNORM1  = 147456U; // 18432B (4608 fl), EVEN Bank  0 -> 165888
constexpr uint32_t S6_OFF_RAWSUM0   = 165888U; //  3072B  (768 fl), EVEN Bank  0 -> 168960
constexpr uint32_t S6_OFF_RAWSUM1   = 168960U; //  3072B  (768 fl), EVEN Bank  0 -> 172032
constexpr uint32_t S6_OFF_DOTALTE   = 172032U; //  3072B  (768 fl), EVEN Bank  0 -> 175104
constexpr uint32_t S6_OFF_INVALTE   = 175104U; //  3072B  (768 fl), EVEN Bank  0 -> 178176
constexpr uint32_t S6_OFF_SHIALTO   = 178432U; //  3072B  (768 fl), ODD  Bank  8 -> 181504
constexpr uint32_t S6_OFF_SLOALTO   = 181504U; //  3072B  (768 fl), ODD  Bank  8 -> 184576 (<= 187392!)

// Bulk Matrix Vnchw:
//   - P=32:  1-call  9-rep ROW_STRIDE=16 (64B contiguous [2, 36, 16], 16 distinct banks -> 0 WW_bk)
//   - P=64:  2-call  9-rep ROW_STRIDE=32 (128B contiguous [2, 36, 32], 0 WW_bg, 2-call full-width Interleave!)
//   - P=128: 2-call 18-rep ROW_STRIDE=32 (128B contiguous [4, 36, 32], 0 WW_bg, 0 ubT2 overflow, 2x fewer VA sets!)
template <uint32_t PLANE_P>
__aicore__ inline void VnchwMatBulkPermTpl(uint64_t dstBase, uint64_t srcBase)
{
    if constexpr (PLANE_P == 32U) {
        const TransDataTo5HDParams tp(false, false, 9U, 16U, 1U);
        uint64_t dstList[16];
        uint64_t srcList[16];
        #pragma clang loop unroll(full)
        for (uint32_t n = 0U; n < 8U; ++n) {
            srcList[n]      = srcBase + static_cast<uint64_t>(n) * 576ULL;
            srcList[n + 8U] = srcBase + 288ULL + static_cast<uint64_t>(n) * 576ULL;
        }
        #pragma clang loop unroll(full)
        for (uint32_t c = 0U; c < 8U; ++c) {
            const uint64_t cOff = dstBase + static_cast<uint64_t>(c) * 64ULL;
            dstList[2U * c]      = cOff;
            dstList[2U * c + 1U] = cOff + 32ULL;
        }
        TransDataTo5HD<float>(dstList, srcList, tp);
        return;
    }
    if constexpr (PLANE_P == 64U) {
        const TransDataTo5HDParams tp(false, false, 9U, 32U, 1U);
        {
            uint64_t dstList[16];
            uint64_t srcList[16];
            #pragma clang loop unroll(full)
            for (uint32_t n = 0U; n < 16U; ++n) {
                srcList[n] = srcBase + static_cast<uint64_t>(n) * 576ULL;
            }
            #pragma clang loop unroll(full)
            for (uint32_t c = 0U; c < 8U; ++c) {
                const uint64_t cOff = dstBase + static_cast<uint64_t>(c) * 128ULL;
                dstList[2U * c]      = cOff;
                dstList[2U * c + 1U] = cOff + 32ULL;
            }
            TransDataTo5HD<float>(dstList, srcList, tp);
        }
        {
            uint64_t dstList[16];
            uint64_t srcList[16];
            #pragma clang loop unroll(full)
            for (uint32_t n = 0U; n < 16U; ++n) {
                srcList[n] = srcBase + 288ULL + static_cast<uint64_t>(n) * 576ULL;
            }
            #pragma clang loop unroll(full)
            for (uint32_t c = 0U; c < 8U; ++c) {
                const uint64_t cOff = dstBase + 64ULL + static_cast<uint64_t>(c) * 128ULL;
                dstList[2U * c]      = cOff;
                dstList[2U * c + 1U] = cOff + 32ULL;
            }
            TransDataTo5HD<float>(dstList, srcList, tp);
        }
        return;
    }
    const TransDataTo5HDParams tp(false, false, 18U, 32U, 1U);
    #pragma clang loop unroll(full)
    for (uint32_t b = 0U; b < 2U; ++b) {
        const uint64_t sChunk = srcBase + static_cast<uint64_t>(b) * 9216ULL;
        const uint64_t dChunk = dstBase + static_cast<uint64_t>(b) * 64ULL;
        uint64_t dstList[16];
        uint64_t srcList[16];
        #pragma clang loop unroll(full)
        for (uint32_t n = 0U; n < 16U; ++n) {
            srcList[n] = sChunk + static_cast<uint64_t>(n) * 576ULL;
        }
        #pragma clang loop unroll(full)
        for (uint32_t c = 0U; c < 8U; ++c) {
            const uint64_t cOff = dChunk + static_cast<uint64_t>(c) * 128ULL;
            dstList[2U * c]      = cOff;
            dstList[2U * c + 1U] = cOff + 32ULL;
        }
        TransDataTo5HD<float>(dstList, srcList, tp);
    }
}

template <uint32_t PLANE_P>
__aicore__ inline void InterleaveColBulkPermToSoaTpl(__ubuf__ float* dstSoa, __ubuf__ float* ubScratch)
{
    if constexpr (PLANE_P == 32U) {
        vadds(dstSoa,        ubScratch,             0.0f, 9U, 2U, 1U, 16U, 8U);
        vadds(dstSoa + 8U,   ubScratch + 36U * 16U, 0.0f, 9U, 2U, 1U, 16U, 8U);
    } else if constexpr (PLANE_P == 64U) {
        vadds(dstSoa,        ubScratch,             0.0f, 18U, 2U, 1U, 16U, 8U);
        vadds(dstSoa + 8U,   ubScratch + 36U * 32U, 0.0f, 18U, 2U, 1U, 16U, 8U);
    } else {
        vadds(dstSoa +  0U,  ubScratch +    0U,     0.0f, 18U, 4U, 1U, 32U, 8U);
        vadds(dstSoa +  8U,  ubScratch + 1152U,     0.0f, 18U, 4U, 1U, 32U, 8U);
        vadds(dstSoa + 16U,  ubScratch + 2304U,     0.0f, 18U, 4U, 1U, 32U, 8U);
        vadds(dstSoa + 24U,  ubScratch + 3456U,     0.0f, 18U, 4U, 1U, 32U, 8U);
    }
}

template <uint32_t PLANE_P>
__aicore__ inline void DeinterleaveSoaToBulkPermTpl(__ubuf__ float* dstScratch, __ubuf__ float* srcSoa)
{
    if constexpr (PLANE_P == 32U) {
        vadds(dstScratch,             srcSoa,       0.0f, 9U, 1U, 2U, 8U, 16U);
        vadds(dstScratch + 36U * 16U, srcSoa + 8U,  0.0f, 9U, 1U, 2U, 8U, 16U);
    } else if constexpr (PLANE_P == 64U) {
        vadds(dstScratch,             srcSoa,       0.0f, 18U, 1U, 2U, 8U, 16U);
        vadds(dstScratch + 36U * 32U, srcSoa + 8U,  0.0f, 18U, 1U, 2U, 8U, 16U);
    } else {
        vadds(dstScratch +    0U,     srcSoa +  0U, 0.0f, 18U, 1U, 4U, 8U, 32U);
        vadds(dstScratch + 1152U,     srcSoa +  8U, 0.0f, 18U, 1U, 4U, 8U, 32U);
        vadds(dstScratch + 2304U,     srcSoa + 16U, 0.0f, 18U, 1U, 4U, 8U, 32U);
        vadds(dstScratch + 3456U,     srcSoa + 24U, 0.0f, 18U, 1U, 4U, 8U, 32U);
    }
}

template <uint32_t PLANE_P>
__aicore__ inline void VnchwMatBwdBulkPermTpl(uint64_t dstBase, uint64_t srcBase)
{
    if constexpr (PLANE_P == 32U) {
        const TransDataTo5HDParams tp(false, false, 9U, 1U, 16U);
        uint64_t dstList[16];
        uint64_t srcList[16];
        #pragma clang loop unroll(full)
        for (uint32_t c = 0U; c < 8U; ++c) {
            const uint64_t cOff = srcBase + static_cast<uint64_t>(c) * 64ULL;
            srcList[c]          = cOff;
            srcList[c + 8U]     = cOff + 32ULL;
            dstList[2U * c]     = dstBase + static_cast<uint64_t>(c) * 576ULL;
            dstList[2U * c + 1] = dstBase + 288ULL + static_cast<uint64_t>(c) * 576ULL;
        }
        TransDataTo5HD<float>(dstList, srcList, tp);
        return;
    }
    if constexpr (PLANE_P == 64U) {
        const TransDataTo5HDParams tp(false, false, 9U, 1U, 32U);
        {
            uint64_t dstList[16];
            uint64_t srcList[16];
            #pragma clang loop unroll(full)
            for (uint32_t c = 0U; c < 8U; ++c) {
                const uint64_t cOff = srcBase + static_cast<uint64_t>(c) * 128ULL;
                srcList[c]          = cOff;
                srcList[c + 8U]     = cOff + 32ULL;
                dstList[2U * c]     = dstBase + static_cast<uint64_t>(c) * 576ULL;
                dstList[2U * c + 1] = dstBase + static_cast<uint64_t>(c + 8U) * 576ULL;
            }
            TransDataTo5HD<float>(dstList, srcList, tp);
        }
        {
            uint64_t dstList[16];
            uint64_t srcList[16];
            #pragma clang loop unroll(full)
            for (uint32_t c = 0U; c < 8U; ++c) {
                const uint64_t cOff = srcBase + 64ULL + static_cast<uint64_t>(c) * 128ULL;
                srcList[c]          = cOff;
                srcList[c + 8U]     = cOff + 32ULL;
                dstList[2U * c]     = dstBase + 288ULL + static_cast<uint64_t>(c) * 576ULL;
                dstList[2U * c + 1] = dstBase + 288ULL + static_cast<uint64_t>(c + 8U) * 576ULL;
            }
            TransDataTo5HD<float>(dstList, srcList, tp);
        }
        return;
    }
    const TransDataTo5HDParams tp(false, false, 18U, 1U, 32U);
    #pragma clang loop unroll(full)
    for (uint32_t b = 0U; b < 2U; ++b) {
        const uint64_t dChunk = dstBase + static_cast<uint64_t>(b) * 9216ULL;
        const uint64_t sChunk = srcBase + static_cast<uint64_t>(b) * 64ULL;
        uint64_t dstList[16];
        uint64_t srcList[16];
        #pragma clang loop unroll(full)
        for (uint32_t c = 0U; c < 8U; ++c) {
            const uint64_t cOff = sChunk + static_cast<uint64_t>(c) * 128ULL;
            srcList[c]          = cOff;
            srcList[c + 8U]     = cOff + 32ULL;
            dstList[2U * c]     = dChunk + static_cast<uint64_t>(c) * 576ULL;
            dstList[2U * c + 1] = dChunk + static_cast<uint64_t>(c + 8U) * 576ULL;
        }
        TransDataTo5HD<float>(dstList, srcList, tp);
    }
}

template <uint32_t PLANE_P>
__aicore__ inline void VnchwSumDirect4WayPermTpl(uint64_t dstBase, uint64_t srcBase)
{
    if constexpr (PLANE_P == 32U) {
        const TransDataTo5HDParams tp(false, false, 1U, 0U, 0U);
        const uint64_t dumpBase = dstBase + 768ULL;
        #pragma clang loop unroll(full)
        for (uint32_t j = 0U; j < 3U; ++j) {
            uint64_t dstList[16];
            uint64_t srcList[16];
            const uint64_t sBase = srcBase + static_cast<uint64_t>(j) * 32ULL;
            #pragma clang loop unroll(full)
            for (uint32_t n = 0U; n < 8U; ++n) {
                srcList[n]      = sBase + static_cast<uint64_t>(n) * 96ULL;
                srcList[n + 8U] = sBase;
            }
            #pragma clang loop unroll(full)
            for (uint32_t c = 0U; c < 8U; ++c) {
                const uint32_t idx24 = j * 8U + c;
                const uint32_t q = idx24 / 6U;
                const uint32_t col = idx24 % 6U;
                dstList[2U * c]      = dstBase + static_cast<uint64_t>(col) * 128ULL + static_cast<uint64_t>(q) * 32ULL;
                dstList[2U * c + 1U] = dumpBase + static_cast<uint64_t>(c) * 32ULL;
            }
            TransDataTo5HD<float>(dstList, srcList, tp);
        }
        return;
    }
    constexpr uint8_t CHUNKS = static_cast<uint8_t>(PLANE_P >> 6U);
    constexpr uint16_t DST_RS = (CHUNKS > 1U) ? 8U : 0U;
    constexpr uint16_t SRC_RS = (CHUNKS > 1U) ? 48U : 0U;
    constexpr uint64_t PLANE_BYTES = static_cast<uint64_t>(PLANE_P) * 4ULL;
    const TransDataTo5HDParams tp(false, false, CHUNKS, DST_RS, SRC_RS);

    #pragma clang loop unroll(full)
    for (uint32_t j = 0U; j < 3U; ++j) {
        uint64_t dstList[16];
        uint64_t srcList[16];
        const uint64_t sBase = srcBase + static_cast<uint64_t>(j) * 32ULL;
        #pragma clang loop unroll(full)
        for (uint32_t n = 0U; n < 16U; ++n) {
            srcList[n] = sBase + static_cast<uint64_t>(n) * 96ULL;
        }
        #pragma clang loop unroll(full)
        for (uint32_t c = 0U; c < 8U; ++c) {
            const uint32_t idx24 = j * 8U + c;
            const uint32_t q = idx24 / 6U;
            const uint32_t col = idx24 % 6U;
            if constexpr (PLANE_P == 64U) {
                const uint64_t cOff = dstBase + static_cast<uint64_t>(col) * PLANE_BYTES +
                                      static_cast<uint64_t>((q >> 1U) * 128U + (q & 1U) * 32U);
                dstList[2U * c]      = cOff;
                dstList[2U * c + 1U] = cOff + 64ULL;
            } else {
                const uint64_t cOff = dstBase + static_cast<uint64_t>(col) * PLANE_BYTES + static_cast<uint64_t>(q) * 32ULL;
                dstList[2U * c]      = cOff;
                dstList[2U * c + 1U] = cOff + 128ULL;
            }
        }
        TransDataTo5HD<float>(dstList, srcList, tp);
    }
}

static __attribute__((noinline)) __aicore__ void VnchwMatBulkPermFast(uint64_t dstBase, uint64_t srcBase, uint32_t planeP)
{
    if (planeP == 32U) {
        VnchwMatBulkPermTpl<32U>(dstBase, srcBase);
    } else if (planeP == 64U) {
        VnchwMatBulkPermTpl<64U>(dstBase, srcBase);
    } else {
        VnchwMatBulkPermTpl<128U>(dstBase, srcBase);
    }
}

static __attribute__((noinline)) __aicore__ void InterleaveColBulkPermToSoaFast(__ubuf__ float* dstSoa,
                                                                                __ubuf__ float* ubScratch,
                                                                                uint32_t planeP)
{
    if (planeP == 32U) {
        InterleaveColBulkPermToSoaTpl<32U>(dstSoa, ubScratch);
    } else if (planeP == 64U) {
        InterleaveColBulkPermToSoaTpl<64U>(dstSoa, ubScratch);
    } else {
        InterleaveColBulkPermToSoaTpl<128U>(dstSoa, ubScratch);
    }
}

__aicore__ inline void DeinterleaveSoaToBulkPermFast(__ubuf__ float* dstScratch,
                                                     __ubuf__ float* srcSoa,
                                                     uint32_t planeP)
{
    if (planeP == 32U) {
        DeinterleaveSoaToBulkPermTpl<32U>(dstScratch, srcSoa);
    } else if (planeP == 64U) {
        DeinterleaveSoaToBulkPermTpl<64U>(dstScratch, srcSoa);
    } else {
        DeinterleaveSoaToBulkPermTpl<128U>(dstScratch, srcSoa);
    }
}

__aicore__ inline void VnchwMatBwdBulkPermFast(uint64_t dstBase, uint64_t srcBase, uint32_t planeP)
{
    if (planeP == 32U) {
        VnchwMatBwdBulkPermTpl<32U>(dstBase, srcBase);
    } else if (planeP == 64U) {
        VnchwMatBwdBulkPermTpl<64U>(dstBase, srcBase);
    } else {
        VnchwMatBwdBulkPermTpl<128U>(dstBase, srcBase);
    }
}

static __attribute__((noinline)) __aicore__ void VnchwSumDirect4WayPermFast(uint64_t dstBase, uint64_t srcBase, uint32_t planeP)
{
    if (planeP == 32U) {
        VnchwSumDirect4WayPermTpl<32U>(dstBase, srcBase);
    } else if (planeP == 64U) {
        VnchwSumDirect4WayPermTpl<64U>(dstBase, srcBase);
    } else {
        VnchwSumDirect4WayPermTpl<128U>(dstBase, srcBase);
    }
}

// Inline 0-branch raw __ubuf__ Col helpers (work identically for P=64 & P=128!)
__aicore__ inline void ReduceColRaw(__ubuf__ float* pDotOdd, __ubuf__ float* pDotE, __ubuf__ float* pDotEA,
                                    __ubuf__ float* pQ0, __ubuf__ float* pRow4Even,
                                    uint32_t vecElems, uint8_t vReps)
{
    // Exact ATen ColRed parentheses: ((p[0] + p[4]) + p[5]) + p[1] + p[2] + p[3]
    vadd(pDotE,   pQ0,                 pRow4Even,           vReps, 1U, 1U, 1U, 8U, 8U, 8U);
    PipeBarrier<PIPE_V>();
    vadd(pDotEA,  pDotE,               pQ0 + 5U * vecElems, vReps, 1U, 1U, 1U, 8U, 8U, 8U);
    PipeBarrier<PIPE_V>();
    vadd(pDotE,   pDotEA,              pQ0 + 1U * vecElems, vReps, 1U, 1U, 1U, 8U, 8U, 8U);
    PipeBarrier<PIPE_V>();
    vadd(pDotEA,  pDotE,               pQ0 + 2U * vecElems, vReps, 1U, 1U, 1U, 8U, 8U, 8U);
    PipeBarrier<PIPE_V>();
    vadd(pDotOdd, pDotEA,              pQ0 + 3U * vecElems, vReps, 1U, 1U, 1U, 8U, 8U, 8U);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void BrcColSubRaw(__ubuf__ float* dst, __ubuf__ float* src, __ubuf__ float* vec,
                                    uint32_t vecElems, uint8_t vReps)
{
    vsub(dst,                 src,                 vec, vReps, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(dst + 1U * vecElems, src + 1U * vecElems, vec, vReps, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(dst + 2U * vecElems, src + 2U * vecElems, vec, vReps, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(dst + 3U * vecElems, src + 3U * vecElems, vec, vReps, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(dst + 4U * vecElems, src + 4U * vecElems, vec, vReps, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(dst + 5U * vecElems, src + 5U * vecElems, vec, vReps, 1U, 1U, 1U, 8U, 8U, 8U);
}

__aicore__ inline void BrcColMulRaw(__ubuf__ float* dst, __ubuf__ float* src, __ubuf__ float* vec,
                                    uint32_t vecElems, uint8_t vReps)
{
    vmul(dst,                 src,                 vec, vReps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(dst + 1U * vecElems, src + 1U * vecElems, vec, vReps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(dst + 2U * vecElems, src + 2U * vecElems, vec, vReps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(dst + 3U * vecElems, src + 3U * vecElems, vec, vReps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(dst + 4U * vecElems, src + 4U * vecElems, vec, vReps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(dst + 5U * vecElems, src + 5U * vecElems, vec, vReps, 1U, 1U, 1U, 8U, 8U, 8U);
}

static __attribute__((noinline)) __aicore__ void ReduceRowN6Raw(__ubuf__ float* pDotOdd,
                                                                __ubuf__ float* pDotE,
                                                                __ubuf__ float* pDotEA,
                                                                __ubuf__ float* pQ0,
                                                                uint32_t planeP)
{
    if (planeP == 32U) {
        set_vector_mask(0ULL, 0x00000000FFFFFFFFULL);
        vadd(pDotE,   pQ0 + 4U * 32U, pQ0 + 5U * 32U, 6U, 1U, 1U, 1U, 4U, 24U, 24U);
        PipeBarrier<PIPE_V>();
        vadd(pDotEA,  pQ0 + 0U * 32U, pDotE,          6U, 1U, 1U, 1U, 4U, 24U, 4U);
        PipeBarrier<PIPE_V>();
        vadd(pDotE,   pDotEA,         pQ0 + 1U * 32U, 6U, 1U, 1U, 1U, 4U, 4U,  24U);
        PipeBarrier<PIPE_V>();
        vadd(pDotEA,  pDotE,          pQ0 + 2U * 32U, 6U, 1U, 1U, 1U, 4U, 4U,  24U);
        PipeBarrier<PIPE_V>();
        vadd(pDotOdd, pDotEA,         pQ0 + 3U * 32U, 6U, 1U, 1U, 1U, 4U, 4U,  24U);
        set_vector_mask(~0ULL, ~0ULL);
        PipeBarrier<PIPE_V>();
    } else if (planeP == 64U) {
        vadd(pDotE,   pQ0 + 4U * 64U, pQ0 + 5U * 64U, 6U, 1U, 1U, 1U, 8U, 48U, 48U);
        PipeBarrier<PIPE_V>();
        vadd(pDotEA,  pQ0 + 0U * 64U, pDotE,          6U, 1U, 1U, 1U, 8U, 48U, 8U);
        PipeBarrier<PIPE_V>();
        vadd(pDotE,   pDotEA,         pQ0 + 1U * 64U, 6U, 1U, 1U, 1U, 8U, 8U,  48U);
        PipeBarrier<PIPE_V>();
        vadd(pDotEA,  pDotE,          pQ0 + 2U * 64U, 6U, 1U, 1U, 1U, 8U, 8U,  48U);
        PipeBarrier<PIPE_V>();
        vadd(pDotOdd, pDotEA,         pQ0 + 3U * 64U, 6U, 1U, 1U, 1U, 8U, 8U,  48U);
        PipeBarrier<PIPE_V>();
    } else {
        vadd(pDotE,        pQ0 + 4U * 128U,       pQ0 + 5U * 128U,       6U, 1U, 1U, 1U, 16U, 96U, 96U);
        vadd(pDotE + 64U,  pQ0 + 4U * 128U + 64U, pQ0 + 5U * 128U + 64U, 6U, 1U, 1U, 1U, 16U, 96U, 96U);
        PipeBarrier<PIPE_V>();
        vadd(pDotEA,       pQ0 + 0U * 128U,       pDotE,                 6U, 1U, 1U, 1U, 16U, 96U, 16U);
        vadd(pDotEA + 64U, pQ0 + 0U * 128U + 64U, pDotE + 64U,           6U, 1U, 1U, 1U, 16U, 96U, 16U);
        PipeBarrier<PIPE_V>();
        vadd(pDotE,        pDotEA,                pQ0 + 1U * 128U,       6U, 1U, 1U, 1U, 16U, 16U, 96U);
        vadd(pDotE + 64U,  pDotEA + 64U,          pQ0 + 1U * 128U + 64U, 6U, 1U, 1U, 1U, 16U, 16U, 96U);
        PipeBarrier<PIPE_V>();
        vadd(pDotEA,       pDotE,                 pQ0 + 2U * 128U,       6U, 1U, 1U, 1U, 16U, 16U, 96U);
        vadd(pDotEA + 64U, pDotE + 64U,           pQ0 + 2U * 128U + 64U, 6U, 1U, 1U, 1U, 16U, 16U, 96U);
        PipeBarrier<PIPE_V>();
        vadd(pDotOdd,      pDotEA,                pQ0 + 3U * 128U,       6U, 1U, 1U, 1U, 16U, 16U, 96U);
        vadd(pDotOdd + 64U,pDotEA + 64U,          pQ0 + 3U * 128U + 64U, 6U, 1U, 1U, 1U, 16U, 16U, 96U);
        PipeBarrier<PIPE_V>();
    }
}

// Zero-conflict Row BrcSub/BrcMul:
//   - P=32:  duplicated [row_r, row_r] 64-float vec1 -> 6 calls x 3 full-width reps = 18 reps!
//   - P=64:  parity-split c={0,2,4} vs c={1,3,5} using (vec0, vec1) opposite-parity pair (0 RR_bg, 0 RW_bk!)
//   - P=128: P_BLK=16 preserves constant parity across all c=0..5 (0 RR_bg, 0 RW_bk!)
static __attribute__((noinline)) __aicore__ void BrcRowSubN6Raw(__ubuf__ float* dst,
                                                                __ubuf__ float* src,
                                                                __ubuf__ float* vec0,
                                                                __ubuf__ float* vec1,
                                                                uint32_t planeP)
{
    if (planeP == 32U) {
        #pragma clang loop unroll(full)
        for (uint32_t r = 0U; r < 6U; ++r) {
            vsub(dst + r * 192U, src + r * 192U, vec1 + r * 64U, 3U, 1U, 1U, 1U, 8U, 8U, 0U);
        }
    } else if (planeP == 64U) {
        #pragma clang loop unroll(full)
        for (uint32_t r = 0U; r < 6U; ++r) {
            __ubuf__ float* vEvenC = (((r & 1U) == 0U) ? vec0 : vec1) + r * 64U;
            __ubuf__ float* vOddC  = (((r & 1U) == 0U) ? vec1 : vec0) + r * 64U;
            vsub(dst + r * 384U,        src + r * 384U,        vEvenC, 3U, 1U, 1U, 1U, 16U, 16U, 0U);
            vsub(dst + r * 384U + 64U,  src + r * 384U + 64U,  vOddC,  3U, 1U, 1U, 1U, 16U, 16U, 0U);
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint32_t r = 0U; r < 6U; ++r) {
            vsub(dst + r * 768U,        src + r * 768U,        vec0 + r * 128U,        6U, 1U, 1U, 1U, 16U, 16U, 0U);
            vsub(dst + r * 768U + 64U,  src + r * 768U + 64U,  vec0 + r * 128U + 64U,  6U, 1U, 1U, 1U, 16U, 16U, 0U);
        }
    }
}

static __attribute__((noinline)) __aicore__ void BrcRowMulN6Raw(__ubuf__ float* dst,
                                                                __ubuf__ float* src,
                                                                __ubuf__ float* vec0,
                                                                __ubuf__ float* vec1,
                                                                uint32_t planeP)
{
    if (planeP == 32U) {
        #pragma clang loop unroll(full)
        for (uint32_t r = 0U; r < 6U; ++r) {
            vmul(dst + r * 192U, src + r * 192U, vec1 + r * 64U, 3U, 1U, 1U, 1U, 8U, 8U, 0U);
        }
    } else if (planeP == 64U) {
        #pragma clang loop unroll(full)
        for (uint32_t r = 0U; r < 6U; ++r) {
            __ubuf__ float* vEvenC = (((r & 1U) == 0U) ? vec0 : vec1) + r * 64U;
            __ubuf__ float* vOddC  = (((r & 1U) == 0U) ? vec1 : vec0) + r * 64U;
            vmul(dst + r * 384U,        src + r * 384U,        vEvenC, 3U, 1U, 1U, 1U, 16U, 16U, 0U);
            vmul(dst + r * 384U + 64U,  src + r * 384U + 64U,  vOddC,  3U, 1U, 1U, 1U, 16U, 16U, 0U);
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint32_t r = 0U; r < 6U; ++r) {
            vmul(dst + r * 768U,        src + r * 768U,        vec0 + r * 128U,        6U, 1U, 1U, 1U, 16U, 16U, 0U);
            vmul(dst + r * 768U + 64U,  src + r * 768U + 64U,  vec0 + r * 128U + 64U,  6U, 1U, 1U, 1U, 16U, 16U, 0U);
        }
    }
}

// 6-Phase Zero-Conflict Bitmask Split using raw CCE vand ({B0, B8} schedule: dst=B8, src=B0 -> 0 RW_bk, 0 RR_bk, 0 RR_bg!)
static __attribute__((noinline)) __aicore__ void AndMask6PhaseN6(__ubuf__ uint16_t* pDstU16,
                                                                 __ubuf__ uint16_t* pSrcU16,
                                                                 __ubuf__ uint16_t* pMask0U16,
                                                                 __ubuf__ uint16_t* pMask16U16,
                                                                 __ubuf__ uint16_t* pMask24U16,
                                                                 __ubuf__ uint16_t* pMask40U16,
                                                                 uint8_t repsPhase)
{
    vand(pDstU16 + 0U,   pSrcU16 + 0U,   pMask24U16, repsPhase, 1U, 1U, 1U, 48U, 48U, 0U);
    vand(pDstU16 + 128U, pSrcU16 + 128U, pMask0U16,  repsPhase, 1U, 1U, 1U, 48U, 48U, 0U);
    vand(pDstU16 + 256U, pSrcU16 + 256U, pMask40U16, repsPhase, 1U, 1U, 1U, 48U, 48U, 0U);
    vand(pDstU16 + 384U, pSrcU16 + 384U, pMask0U16,  repsPhase, 1U, 1U, 1U, 48U, 48U, 0U);
    vand(pDstU16 + 512U, pSrcU16 + 512U, pMask24U16, repsPhase, 1U, 1U, 1U, 48U, 48U, 0U);
    vand(pDstU16 + 640U, pSrcU16 + 640U, pMask16U16, repsPhase, 1U, 1U, 1U, 48U, 48U, 0U);
}

__aicore__ inline void RunVnchwPairedSoaN6CoreRange(GM_ADDR gradOutput, GM_ADDR normOut, GM_ADDR sumOut, GM_ADDR gradInput,
                                                    uint32_t tDim, uint32_t numIters, uint32_t tStart, uint32_t tCount,
                                                    uint32_t tileSamples)
{
    if (__builtin_expect(numIters > 20U, 0)) {
        RunN6SafeFallback(gradOutput, normOut, sumOut, gradInput, tDim, numIters, tStart, tCount);
        return;
    }

    InitVecCtrlFast();

    const uint32_t maxC = (tileSamples <= S6_PMAX) ? tileSamples : S6_PMAX;
    const uint32_t totalSteps = 2U * numIters;

    LocalTensor<float> ubG(TPosition::VECCALC, S6_OFF_G, 4608U);
    LocalTensor<float> ubQHi(TPosition::VECCALC, S6_OFF_QHI, 4608U);
    LocalTensor<float> ubRow4Even(TPosition::VECCALC, S6_OFF_ROW4E, 768U);
    LocalTensor<float> ubNorm(TPosition::VECCALC, S6_OFF_NORM, 4608U);
    LocalTensor<float> ubQ0(TPosition::VECCALC, S6_OFF_Q0, 4608U);
    LocalTensor<float> ubT1(TPosition::VECCALC, S6_OFF_T1, 4608U);
    LocalTensor<float> ubT2(TPosition::VECCALC, S6_OFF_T2, 4608U);
    LocalTensor<float> ubInvS(TPosition::VECCALC, S6_OFF_INV, 768U);
    LocalTensor<float> ubSHi(TPosition::VECCALC, S6_OFF_SHI, 768U);
    LocalTensor<float> ubSLo(TPosition::VECCALC, S6_OFF_SLO, 768U);
    LocalTensor<float> ubSumNext(TPosition::VECCALC, S6_OFF_SUMNEXT, 768U);
    LocalTensor<float> ubRawNorm0(TPosition::VECCALC, S6_OFF_RAWNORM0, 4608U);
    LocalTensor<float> ubRawNorm1(TPosition::VECCALC, S6_OFF_RAWNORM1, 4608U);
    LocalTensor<float> ubRawSum0(TPosition::VECCALC, S6_OFF_RAWSUM0, 768U);
    LocalTensor<float> ubRawSum1(TPosition::VECCALC, S6_OFF_RAWSUM1, 768U);
    LocalTensor<float> ubOnes64(TPosition::VECCALC, S6_OFF_ONES64, 64U);
    LocalTensor<int32_t> ubMask0I32(TPosition::VECCALC, S6_OFF_MASK0, 64U);
    LocalTensor<int32_t> ubMask16I32(TPosition::VECCALC, S6_OFF_MASK16, 64U);
    LocalTensor<int32_t> ubMask24I32(TPosition::VECCALC, S6_OFF_MASK24, 64U);
    LocalTensor<int32_t> ubMask40I32(TPosition::VECCALC, S6_OFF_MASK40, 64U);
    LocalTensor<float> ubNanAcc(TPosition::VECCALC, S6_OFF_SEL0, 64U);
    LocalTensor<float> ubDotAltE(TPosition::VECCALC, S6_OFF_DOTALTE, 768U);
    LocalTensor<float> ubInvAltE(TPosition::VECCALC, S6_OFF_INVALTE, 768U);
    LocalTensor<float> ubSHiAltO(TPosition::VECCALC, S6_OFF_SHIALTO, 768U);
    LocalTensor<float> ubSLoAltO(TPosition::VECCALC, S6_OFF_SLOALTO, 768U);

    __ubuf__ float* pG         = reinterpret_cast<__ubuf__ float*>(ubG.GetPhyAddr());
    __ubuf__ float* pQHi       = reinterpret_cast<__ubuf__ float*>(ubQHi.GetPhyAddr());
    __ubuf__ float* pNorm      = reinterpret_cast<__ubuf__ float*>(ubNorm.GetPhyAddr());
    __ubuf__ float* pQ0        = reinterpret_cast<__ubuf__ float*>(ubQ0.GetPhyAddr());
    __ubuf__ float* pT1        = reinterpret_cast<__ubuf__ float*>(ubT1.GetPhyAddr());
    __ubuf__ float* pT2        = reinterpret_cast<__ubuf__ float*>(ubT2.GetPhyAddr());
    __ubuf__ float* pInvS      = reinterpret_cast<__ubuf__ float*>(ubInvS.GetPhyAddr());
    __ubuf__ float* pSHi       = reinterpret_cast<__ubuf__ float*>(ubSHi.GetPhyAddr());
    __ubuf__ float* pSLo       = reinterpret_cast<__ubuf__ float*>(ubSLo.GetPhyAddr());
    __ubuf__ float* pSumNext   = reinterpret_cast<__ubuf__ float*>(ubSumNext.GetPhyAddr());
    __ubuf__ float* pOnes64    = reinterpret_cast<__ubuf__ float*>(ubOnes64.GetPhyAddr());
    __ubuf__ float* pRow4Even  = reinterpret_cast<__ubuf__ float*>(ubRow4Even.GetPhyAddr());
    __ubuf__ float* pDotAltE   = reinterpret_cast<__ubuf__ float*>(ubDotAltE.GetPhyAddr());
    __ubuf__ float* pInvAltE   = reinterpret_cast<__ubuf__ float*>(ubInvAltE.GetPhyAddr());
    __ubuf__ float* pSHiAltO   = reinterpret_cast<__ubuf__ float*>(ubSHiAltO.GetPhyAddr());
    __ubuf__ float* pSLoAltO   = reinterpret_cast<__ubuf__ float*>(ubSLoAltO.GetPhyAddr());

    __ubuf__ uint16_t* pMask0U16   = reinterpret_cast<__ubuf__ uint16_t*>(ubMask0I32.GetPhyAddr());
    __ubuf__ uint16_t* pMask16U16  = reinterpret_cast<__ubuf__ uint16_t*>(ubMask16I32.GetPhyAddr());
    __ubuf__ uint16_t* pMask24U16  = reinterpret_cast<__ubuf__ uint16_t*>(ubMask24I32.GetPhyAddr());
    __ubuf__ uint16_t* pMask40U16  = reinterpret_cast<__ubuf__ uint16_t*>(ubMask40I32.GetPhyAddr());
    __ubuf__ uint16_t* pGU16       = reinterpret_cast<__ubuf__ uint16_t*>(pG);
    __ubuf__ uint16_t* pQHiU16     = reinterpret_cast<__ubuf__ uint16_t*>(pQHi);
    __ubuf__ uint16_t* pQ0U16      = reinterpret_cast<__ubuf__ uint16_t*>(pQ0);
    __ubuf__ uint16_t* pSHiU16     = reinterpret_cast<__ubuf__ uint16_t*>(pSHi);
    __ubuf__ uint16_t* pSumNextU16 = reinterpret_cast<__ubuf__ uint16_t*>(pSumNext);

    const uint64_t addrG       = reinterpret_cast<uint64_t>(pG);
    const uint64_t addrQHi     = reinterpret_cast<uint64_t>(pQHi);
    const uint64_t addrQ0      = reinterpret_cast<uint64_t>(pQ0);
    const uint64_t addrT1      = reinterpret_cast<uint64_t>(pT1);
    const uint64_t addrNorm0   = reinterpret_cast<uint64_t>(ubRawNorm0.GetPhyAddr());
    const uint64_t addrNorm1   = reinterpret_cast<uint64_t>(ubRawNorm1.GetPhyAddr());
    const uint64_t addrSumNext = reinterpret_cast<uint64_t>(pSumNext);
    const uint64_t addrRawSum0 = reinterpret_cast<uint64_t>(ubRawSum0.GetPhyAddr());
    const uint64_t addrRawSum1 = reinterpret_cast<uint64_t>(ubRawSum1.GetPhyAddr());

    // Cycle-0 MTE2 loads for Tile 0 BEFORE Duplicate/mask init (hides Cold-HBM latency!)
    const uint32_t firstC = (maxC <= tCount) ? maxC : tCount;
    const uint64_t firstGoOff = static_cast<uint64_t>(tStart) * 36ULL;
    const uint32_t firstRawCnt = firstC * 36U;
    const bool firstGoAln = ((firstGoOff & 7ULL) == 0ULL) && ((firstRawCnt & 7U) == 0U);
    Load1DRawF32(pQ0, reinterpret_cast<__gm__ float*>(gradOutput) + firstGoOff, firstRawCnt, firstGoAln, 0U);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
    IssueLoadN6StepRaw(ubRawNorm0, ubRawSum0, normOut, sumOut, totalSteps - 1U, tStart, firstC, tDim);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    IssueLoadN6StepRaw(ubRawNorm1, ubRawSum1, normOut, sumOut, totalSteps - 2U, tStart, firstC, tDim);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

    Duplicate<float>(ubOnes64, 1.0f, 64);
    Duplicate<int32_t>(ubMask0I32, -4096, 64);
    Duplicate<int32_t>(ubMask16I32, -4096, 64);
    Duplicate<int32_t>(ubMask24I32, -4096, 64);
    Duplicate<int32_t>(ubMask40I32, -4096, 64);
    Duplicate<float>(ubNanAcc, 0.0f, 64);
    set_vector_mask(~0ULL, ~0ULL);
    PipeBarrier<PIPE_V>();

    #pragma clang loop unroll(disable)
    for (uint32_t localOff = 0U; localOff < tCount; localOff += maxC) {
        const uint32_t curC = ((localOff + maxC) <= tCount) ? maxC : (tCount - localOff);
        const uint32_t planeP = (curC <= 32U) ? 32U : ((curC <= 64U) ? 64U : 128U);
        const bool isP32 = (planeP == 32U);
        const bool isP64 = (planeP == 64U);
        const uint32_t soaMatElems = 36U * planeP;
        const uint8_t repsMat64 = static_cast<uint8_t>(soaMatElems >> 6U);
        const uint8_t repsPhase = static_cast<uint8_t>(isP32 ? 3U : (isP64 ? 6U : 12U));
        const uint32_t soaVecElems = 6U * planeP;
        const uint8_t repsVec64 = static_cast<uint8_t>(soaVecElems >> 6U);
        const uint8_t repsVec4  = static_cast<uint8_t>(4U * repsVec64);
        __ubuf__ float* pDotV1  = isP32 ? pSHiAltO : pDotAltE;
        __ubuf__ float* pInvV1  = isP32 ? pSLoAltO : pInvAltE;
        __ubuf__ float* pSHiV1  = isP32 ? pDotAltE : pSHiAltO;
        __ubuf__ float* pSLoV1  = isP32 ? pInvAltE : pSLoAltO;

        const uint32_t tOff = tStart + localOff;
        const uint64_t goOff = static_cast<uint64_t>(tOff) * 36ULL;
        const uint32_t rawMatCnt = curC * 36U;
        const bool isGoAln = ((goOff & 7ULL) == 0ULL) && ((rawMatCnt & 7U) == 0U);
        const uint32_t clrMatAl8 = CeilAlign8(rawMatCnt);
        const uint32_t clrSumAl8 = CeilAlign8(curC * 6U);

        if (localOff > 0U) {
            Load1DRawF32(pQ0, reinterpret_cast<__gm__ float*>(gradOutput) + goOff, rawMatCnt, isGoAln, 0U);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            IssueLoadN6StepRaw(ubRawNorm0, ubRawSum0, normOut, sumOut, totalSteps - 1U, tOff, curC, tDim);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            IssueLoadN6StepRaw(ubRawNorm1, ubRawSum1, normOut, sumOut, totalSteps - 2U, tOff, curC, tDim);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
        if (clrMatAl8 < soaMatElems) {
            Duplicate<float>(ubQ0[clrMatAl8], 0.0f, soaMatElems - clrMatAl8);
            set_vector_mask(~0ULL, ~0ULL);
            PipeBarrier<PIPE_V>();
        }
        VnchwMatBulkPermFast(addrQHi, addrQ0, planeP);
        PipeBarrier<PIPE_V>();
        InterleaveColBulkPermToSoaFast(pG, pQHi, planeP);
        PipeBarrier<PIPE_V>();

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (curC < planeP) {
            if (clrMatAl8 < soaMatElems) {
                Duplicate<float>(ubRawNorm0[clrMatAl8], 0.0f, soaMatElems - clrMatAl8);
            }
            if (clrSumAl8 < soaVecElems) {
                Duplicate<float>(ubRawSum0[clrSumAl8], 1.0f, soaVecElems - clrSumAl8);
            }
            set_vector_mask(~0ULL, ~0ULL);
            PipeBarrier<PIPE_V>();
        }
        VnchwMatBulkPermFast(addrQHi, addrNorm0, planeP);
        VnchwSumDirect4WayPermFast(addrSumNext, addrRawSum0, planeP);
        if (numIters > 1U) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            IssueLoadN6StepRaw(ubRawNorm0, ubRawSum0, normOut, sumOut, totalSteps - 3U, tOff, curC, tDim);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        PipeBarrier<PIPE_V>();

        InterleaveColBulkPermToSoaFast(pNorm, pQHi, planeP);
        vdiv(pInvS, pOnes64, pSumNext, repsVec64, 1U, 0U, 1U, 8U, 0U, 8U);
        vand(pSHiU16, pSumNextU16, pMask16U16, repsVec64, 1U, 1U, 1U, 8U, 8U, 0U);
        PipeBarrier<PIPE_V>();

        #pragma clang loop unroll(disable)
        for (int32_t it = static_cast<int32_t>(numIters) - 1; it >= 0; --it) {
            const uint32_t uIt = static_cast<uint32_t>(it);
            const uint32_t kRow = 2U * uIt;

            vmul(pQ0,                  pG,                  pNorm,                  repsVec4,  1U, 1U, 1U, 8U, 8U, 8U);
            vmul(pRow4Even,            pG + 4U*soaVecElems, pNorm + 4U*soaVecElems, repsVec64, 1U, 1U, 1U, 8U, 8U, 8U);
            vmul(pQ0 + 5U*soaVecElems, pG + 5U*soaVecElems, pNorm + 5U*soaVecElems, repsVec64, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(pSLo, pSumNext, pSHi, repsVec64, 1U, 1U, 1U, 8U, 8U, 8U);
            PipeBarrier<PIPE_V>();

            ReduceColRaw(pT2, pQHi, pQHi + 768U, pQ0, pRow4Even, soaVecElems, repsVec64);

            BrcColSubRaw(pQHi, pG, pT2, soaVecElems, repsVec64);
            PipeBarrier<PIPE_V>();

            BrcColMulRaw(pG, pQHi, pInvS, soaVecElems, repsVec64);
            PipeBarrier<PIPE_V>();

            AndMask6PhaseN6(pQ0U16, pGU16, pMask0U16, pMask16U16, pMask24U16, pMask40U16, repsPhase);
            PipeBarrier<PIPE_V>();

            BrcColMulRaw(pT1, pQ0, pSHi, soaVecElems, repsVec64);
            BrcColMulRaw(pT2, pQ0, pSLo, soaVecElems, repsVec64);
            PipeBarrier<PIPE_V>();

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            if ((uIt + 1U == numIters) && (curC < planeP)) {
                if (clrMatAl8 < soaMatElems) {
                    Duplicate<float>(ubRawNorm1[clrMatAl8], 0.0f, soaMatElems - clrMatAl8);
                }
                if ((kRow > 0U) && (clrSumAl8 < soaVecElems)) {
                    Duplicate<float>(ubRawSum1[clrSumAl8], 1.0f, soaVecElems - clrSumAl8);
                }
                set_vector_mask(~0ULL, ~0ULL);
                PipeBarrier<PIPE_V>();
            }
            vsub(pG, pQHi, pT1, repsMat64, 1U, 1U, 1U, 8U, 8U, 8U);
            if (kRow > 0U) {
                VnchwSumDirect4WayPermFast(addrSumNext, addrRawSum1, planeP);
            }
            PipeBarrier<PIPE_V>();

            vsub(pQHi, pG, pT2, repsMat64, 1U, 1U, 1U, 8U, 8U, 8U);
            PipeBarrier<PIPE_V>();

            BrcColMulRaw(pG, pQHi, pInvS, soaVecElems, repsVec64);
            VnchwMatBulkPermFast(addrT1, addrNorm1, planeP);
            if (it > 0) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                IssueLoadN6StepRaw(ubRawNorm1, ubRawSum1, normOut, sumOut, kRow - 2U, tOff, curC, tDim);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }
            PipeBarrier<PIPE_V>();

            if (kRow > 0U) {
                vdiv(pInvS, pOnes64, pSumNext, repsVec64, 1U, 0U, 1U, 8U, 0U, 8U);
                vand(pSHiU16, pSumNextU16, pMask16U16, repsVec64, 1U, 1U, 1U, 8U, 8U, 0U);
            }
            InterleaveColBulkPermToSoaFast(pNorm, pT1, planeP);
            vadd(pQHi, pQ0, pG, repsMat64, 1U, 1U, 1U, 8U, 8U, 8U);
            PipeBarrier<PIPE_V>();

            if (it == 0) {
                break;
            }

            vmul(pQ0, pQHi, pNorm, repsMat64, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(pSLo, pSumNext, pSHi, repsVec64, 1U, 1U, 1U, 8U, 8U, 8U);
            if (isP64) {
                vadds(pInvAltE, pInvS, 0.0f, 6U, 1U, 1U, 8U, 8U);
                vadds(pSHiAltO, pSHi,  0.0f, 6U, 1U, 1U, 8U, 8U);
            }
            PipeBarrier<PIPE_V>();

            if (isP32) {
                set_vector_mask(0ULL, 0x00000000FFFFFFFFULL);
                vadds(pInvV1,       pInvS, 0.0f, 6U, 1U, 1U, 8U, 4U);
                vadds(pInvV1 + 32U, pInvS, 0.0f, 6U, 1U, 1U, 8U, 4U);
                vadds(pSHiV1,       pSHi,  0.0f, 6U, 1U, 1U, 8U, 4U);
                vadds(pSHiV1 + 32U, pSHi,  0.0f, 6U, 1U, 1U, 8U, 4U);
                vadds(pSLoV1,       pSLo,  0.0f, 6U, 1U, 1U, 8U, 4U);
                vadds(pSLoV1 + 32U, pSLo,  0.0f, 6U, 1U, 1U, 8U, 4U);
                set_vector_mask(~0ULL, ~0ULL);
            } else if (isP64) {
                vadds(pSLoAltO, pSLo, 0.0f, 6U, 1U, 1U, 8U, 8U);
            }
            ReduceRowN6Raw(pT2, pG, pG + 768U, pQ0, planeP);
            if (isP32) {
                set_vector_mask(0ULL, 0x00000000FFFFFFFFULL);
                vadds(pDotV1,       pT2, 0.0f, 6U, 1U, 1U, 8U, 4U);
                vadds(pDotV1 + 32U, pT2, 0.0f, 6U, 1U, 1U, 8U, 4U);
                set_vector_mask(~0ULL, ~0ULL);
                PipeBarrier<PIPE_V>();
            } else if (isP64) {
                vadds(pDotAltE, pT2, 0.0f, 6U, 1U, 1U, 8U, 8U);
                PipeBarrier<PIPE_V>();
            }

            BrcRowSubN6Raw(pG, pQHi, pT2, pDotV1, planeP);
            PipeBarrier<PIPE_V>();

            BrcRowMulN6Raw(pQHi, pG, pInvS, pInvV1, planeP);
            PipeBarrier<PIPE_V>();

            AndMask6PhaseN6(pQ0U16, pQHiU16, pMask0U16, pMask16U16, pMask24U16, pMask40U16, repsPhase);
            PipeBarrier<PIPE_V>();

            BrcRowMulN6Raw(pT1, pQ0, pSHi, pSHiV1, planeP);
            BrcRowMulN6Raw(pT2, pQ0, pSLo, pSLoV1, planeP);
            PipeBarrier<PIPE_V>();

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            vsub(pQHi, pG, pT1, repsMat64, 1U, 1U, 1U, 8U, 8U, 8U);
            VnchwSumDirect4WayPermFast(addrSumNext, addrRawSum0, planeP);
            PipeBarrier<PIPE_V>();

            vsub(pG, pQHi, pT2, repsMat64, 1U, 1U, 1U, 8U, 8U, 8U);
            PipeBarrier<PIPE_V>();

            BrcRowMulN6Raw(pQHi, pG, pInvS, pInvV1, planeP);
            VnchwMatBulkPermFast(addrT1, addrNorm0, planeP);
            if (it > 1) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                IssueLoadN6StepRaw(ubRawNorm0, ubRawSum0, normOut, sumOut, kRow - 3U, tOff, curC, tDim);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }
            PipeBarrier<PIPE_V>();

            vdiv(pInvS, pOnes64, pSumNext, repsVec64, 1U, 0U, 1U, 8U, 0U, 8U);
            vand(pSHiU16, pSumNextU16, pMask16U16, repsVec64, 1U, 1U, 1U, 8U, 8U, 0U);
            InterleaveColBulkPermToSoaFast(pNorm, pT1, planeP);
            vadd(pG, pQ0, pQHi, repsMat64, 1U, 1U, 1U, 8U, 8U, 8U);
            PipeBarrier<PIPE_V>();
        }

        vmul(pQ0, pQHi, pNorm, repsMat64, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();
        ReduceRowN6Raw(pT2, pG, pG + 768U, pQ0, planeP);
        if (isP32) {
            set_vector_mask(0ULL, 0x00000000FFFFFFFFULL);
            vadds(pDotV1,       pT2, 0.0f, 6U, 1U, 1U, 8U, 4U);
            vadds(pDotV1 + 32U, pT2, 0.0f, 6U, 1U, 1U, 8U, 4U);
            set_vector_mask(~0ULL, ~0ULL);
            PipeBarrier<PIPE_V>();
        } else if (isP64) {
            vadds(pDotAltE, pT2, 0.0f, 6U, 1U, 1U, 8U, 8U);
            PipeBarrier<PIPE_V>();
        }
        BrcRowSubN6Raw(pG, pQHi, pT2, pDotV1, planeP);
        PipeBarrier<PIPE_V>();
        vmul(pQHi, pG, pNorm, repsMat64, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();

        DeinterleaveSoaToBulkPermFast(pG, pQHi, planeP);
        PipeBarrier<PIPE_V>();
        VnchwMatBwdBulkPermFast(addrNorm0, addrG, planeP);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        Store1DRawF32(reinterpret_cast<__gm__ float*>(gradInput) + goOff,
                      reinterpret_cast<__ubuf__ float*>(ubRawNorm0.GetPhyAddr()), rawMatCnt, isGoAln);
        AccumulateNanTrapN6Soa(ubNanAcc, ubQHi, ubT1, planeP, repsMat64);

        if (localOff + maxC < tCount) {
            PipeBarrier<PIPE_ALL>();
        }
    }

    if (__builtin_expect(HasAnyNanInAcc64N6(ubNanAcc), 0)) {
        PipeBarrier<PIPE_ALL>();
        RunN6SafeFallback(gradOutput, normOut, sumOut, gradInput, tDim, numIters, tStart, tCount);
    }
}

// ============================================================================
// MODE 9 (MSG_TPL_N6_EXTRA): Half-Vnchw 8-Matrix 5-Rep SoA8 Direct-Div Micro-Kernel
//   - Capacity-dispatched for curC <= 8 (32B-aligned 2D bulk DMA), numIters <= 4
//   - 5-rep packed Vnchw (overlapping 128B-aligned odd rows) + 1-instr 5-rep vsel -> [6, 6, 8] SoA8
//   - 22 vector reps/half-step (vs 43 in SoA16), 1-rep raw vgather for Sum, zero GlobalTensor/DataCopy wrappers
//   - Epilogue: 5-rep VnchwBwd -> [8, 40] + 5-rep vreducev2 pack -> [8, 36] + 1 single 36-blk copy_ubuf_to_gm!
// ============================================================================
constexpr uint32_t N6E_OFF_G       =     0U; // 1280B (320 fl), EVEN Bank  0 ->  1280
constexpr uint32_t N6E_OFF_GALT    =  1536U; // 1280B (320 fl), EVEN Bank  0 ->  2816
constexpr uint32_t N6E_OFF_DOTE1   =  3072U; //  256B  (64 fl), EVEN Bank  0 ->  3328
constexpr uint32_t N6E_OFF_DOTE2   =  3584U; //  256B  (64 fl), EVEN Bank 16 ->  3840
constexpr uint32_t N6E_OFF_TMP0    =  4096U; // 1280B (320 fl), EVEN Bank 32 ->  5376
constexpr uint32_t N6E_OFF_TMP1    =  6144U; // 1280B (320 fl), EVEN Bank  0 ->  7424
constexpr uint32_t N6E_OFF_NCOL    =  7936U; // 1280B (320 fl), ODD  Bank  8 ->  9216
constexpr uint32_t N6E_OFF_NROW    =  9472U; // 1280B (320 fl), ODD  Bank  8 -> 10752
constexpr uint32_t N6E_OFF_Q0      = 11008U; // 1280B (320 fl), ODD  Bank  8 -> 12288
constexpr uint32_t N6E_OFF_DOT     = 12544U; //  256B  (64 fl), ODD  Bank  8 -> 12800
constexpr uint32_t N6E_OFF_SUMC    = 13056U; //  256B  (64 fl), ODD  Bank 24 -> 13312
constexpr uint32_t N6E_OFF_SUMR    = 13568U; //  256B  (64 fl), ODD  Bank 40 -> 13824
constexpr uint32_t N6E_OFF_IDXSUM  = 13824U; //  256B  (64 u32),EVEN Bank  0 -> 14080
constexpr uint32_t N6E_OFF_PACKMSK = 14080U; //  256B  (64 u32),ODD  Bank  8 -> 14336
constexpr uint32_t N6E_OFF_EVENMSK = 14336U; //  256B  (64 u32),EVEN Bank 16 -> 14592
constexpr uint32_t N6E_OFF_PADINIT = 14592U; // 1280B (320 fl), ODD  Bank 24 -> 15872
constexpr uint32_t N6E_OFF_ALLNORM = 16384U; // 8*1280B = 10240B -> 26624 (K<=4 bulk-2D)
constexpr uint32_t N6E_OFF_ALLSUM  = 26624U; // 8*256B  =  2048B -> 28672 (<< 187392)

// Hoisted VA0/VA1 (TMP0/TMP1 dst) + inline raw CCE VA2/VA3 scatter_vnchwconv_b32 (eliminates noinline jump & dstList rebuilds!)
__aicore__ inline void VnchwFwdBoundVa23N6(uint64_t addrSrcA, uint64_t addrSrcB)
{
    uint64_t srcA[8] = {
        addrSrcA + 0ULL,   addrSrcA + 128ULL, addrSrcA + 288ULL, addrSrcA + 416ULL,
        addrSrcA + 576ULL, addrSrcA + 704ULL, addrSrcA + 864ULL, addrSrcA + 992ULL
    };
    set_va_reg_sb(VA2, srcA);
    if (addrSrcB == addrSrcA) {
        set_va_reg_sb(VA3, srcA);
    } else {
        uint64_t srcB[8] = {
            addrSrcB + 0ULL,   addrSrcB + 128ULL, addrSrcB + 288ULL, addrSrcB + 416ULL,
            addrSrcB + 576ULL, addrSrcB + 704ULL, addrSrcB + 864ULL, addrSrcB + 992ULL
        };
        set_va_reg_sb(VA3, srcB);
    }
    scatter_vnchwconv_b32(VA0, VA2, 5U, 8U, 1U);
}

__aicore__ inline void VnchwBwd8N6Inline(uint64_t addrOut40, uint64_t addrScr, uint64_t addrG)
{
    uint64_t dstList[16];
    uint64_t srcHalf[8];
    #pragma clang loop unroll(full)
    for (uint32_t c = 0U; c < 8U; ++c) {
        srcHalf[c] = addrG + static_cast<uint64_t>(c) * 32ULL;
    }
    #pragma clang loop unroll(full)
    for (uint32_t m = 0U; m < 8U; ++m) {
        dstList[2U * m]      = addrOut40 + static_cast<uint64_t>(m) * 160ULL;
        dstList[2U * m + 1U] = addrScr + static_cast<uint64_t>(m) * 32ULL;
    }
    set_va_reg_sb(VA0, dstList);
    set_va_reg_sb(VA1, dstList + 8);
    set_va_reg_sb(VA2, srcHalf);
    set_va_reg_sb(VA3, srcHalf);
    scatter_vnchwconv_b32(VA0, VA2, 5U, 1U, 8U);
}

// ============================================================================
// MODE 6: N = 6 Tiny Single-Core Whole-Batch (T <= 8, K <= 4) 5-Rep SoA8 Micro-Kernel (_6)
//   - Capacity-dispatched on blk 0 ONLY (blk 1..7 exit before reading tiling -> zero 8-core L1I/L2 clash!)
//   - Contiguous srcGap=0 2D bulk DMAs for ALL T<=8 matrices at once (eliminates 7-core cacheline false sharing!)
//   - 5-rep SoA8 direct-div engine (0% conflict N6E_OFF_* layout, 1 single contiguous MTE3 writeback!)
// ============================================================================
__aicore__ inline void RunN6TinySingleMatCoreRange(GM_ADDR gradOutput, GM_ADDR normOut, GM_ADDR sumOut,
                                                   GM_ADDR gradInput, uint32_t tDim, uint32_t numIters,
                                                   uint32_t tStart)
{
    (void)tStart;
    __gm__ float* gmGradOut = reinterpret_cast<__gm__ float*>(gradOutput);
    __gm__ float* gmNorm    = reinterpret_cast<__gm__ float*>(normOut);
    __gm__ float* gmSum     = reinterpret_cast<__gm__ float*>(sumOut);
    __gm__ float* gmGradIn  = reinterpret_cast<__gm__ float*>(gradInput);

    __ubuf__ float* pG       = reinterpret_cast<__ubuf__ float*>(static_cast<uint64_t>(N6E_OFF_G));
    __ubuf__ float* pGAlt    = reinterpret_cast<__ubuf__ float*>(static_cast<uint64_t>(N6E_OFF_GALT));
    __ubuf__ float* pDotE1   = reinterpret_cast<__ubuf__ float*>(static_cast<uint64_t>(N6E_OFF_DOTE1));
    __ubuf__ float* pDotE2   = reinterpret_cast<__ubuf__ float*>(static_cast<uint64_t>(N6E_OFF_DOTE2));
    __ubuf__ float* pTmp0    = reinterpret_cast<__ubuf__ float*>(static_cast<uint64_t>(N6E_OFF_TMP0));
    __ubuf__ float* pTmp1    = reinterpret_cast<__ubuf__ float*>(static_cast<uint64_t>(N6E_OFF_TMP1));
    __ubuf__ float* pNCol    = reinterpret_cast<__ubuf__ float*>(static_cast<uint64_t>(N6E_OFF_NCOL));
    __ubuf__ float* pNRow    = reinterpret_cast<__ubuf__ float*>(static_cast<uint64_t>(N6E_OFF_NROW));
    __ubuf__ float* pQ0      = reinterpret_cast<__ubuf__ float*>(static_cast<uint64_t>(N6E_OFF_Q0));
    __ubuf__ float* pDot     = reinterpret_cast<__ubuf__ float*>(static_cast<uint64_t>(N6E_OFF_DOT));
    __ubuf__ float* pSumC    = reinterpret_cast<__ubuf__ float*>(static_cast<uint64_t>(N6E_OFF_SUMC));
    __ubuf__ float* pSumR    = reinterpret_cast<__ubuf__ float*>(static_cast<uint64_t>(N6E_OFF_SUMR));
    __ubuf__ float* pPadInit = reinterpret_cast<__ubuf__ float*>(static_cast<uint64_t>(N6E_OFF_PADINIT));
    __ubuf__ float* pAllNorm = reinterpret_cast<__ubuf__ float*>(static_cast<uint64_t>(N6E_OFF_ALLNORM));
    __ubuf__ float* pAllSum  = reinterpret_cast<__ubuf__ float*>(static_cast<uint64_t>(N6E_OFF_ALLSUM));

    __ubuf__ uint32_t* pIdxSum  = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uint64_t>(N6E_OFF_IDXSUM));
    __ubuf__ uint32_t* pPackMsk = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uint64_t>(N6E_OFF_PACKMSK));
    __ubuf__ uint64_t* pEvenMsk = reinterpret_cast<__ubuf__ uint64_t*>(static_cast<uint64_t>(N6E_OFF_EVENMSK));

    const uint32_t totalSteps  = numIters << 1U;
    const uint32_t matBytes    = tDim * 144U;
    const uint32_t sumBytes    = tDim * 24U;
    const uint32_t normDstGap  = 40U - ((matBytes + 31U) >> 5U);
    const uint32_t sumDstGap   = 8U  - ((sumBytes + 31U) >> 5U);

    // Cycle-0 Wave 0 (EVENT_ID2): contiguous gradOut + last norm pair + last sum pair (srcGap=0!)
    copy_gm_to_ubuf_align_b32(pPadInit, gmGradOut, 0, 1U, matBytes, 0, 0, 0U, 0U);
    copy_gm_to_ubuf_align_b32(pAllNorm + (totalSteps - 2U) * 320U,
                              gmNorm + (totalSteps - 2U) * tDim * 36U,
                              0, 2U, matBytes, 0, 0, 0U, normDstGap);
    const uint32_t w0SumStart = (numIters > 1U) ? (totalSteps - 2U) : 1U;
    const uint16_t w0SumCnt   = (numIters > 1U) ? 2U : 1U;
    copy_gm_to_ubuf_align_b32(pAllSum + w0SumStart * 64U,
                              gmSum + w0SumStart * tDim * 6U,
                              0, w0SumCnt, sumBytes, 0, 0, 0U, sumDstGap);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);

    // Cycle-0 Wave 1 (EVENT_ID0): contiguous remaining norm + sum steps (srcGap=0!)
    if (numIters > 1U) {
        copy_gm_to_ubuf_align_b32(pAllNorm, gmNorm, 0, static_cast<uint16_t>(totalSteps - 2U),
                                  matBytes, 0, 0, 0U, normDstGap);
        if (totalSteps > 3U) {
            copy_gm_to_ubuf_align_b32(pAllSum + 64U, gmSum + tDim * 6U,
                                      0, static_cast<uint16_t>(totalSteps - 3U),
                                      sumBytes, 0, 0, 0U, sumDstGap);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    InitVecCtrlFast();

    // Overlap compact rolled table + VA0/VA1 setup behind Wave 0 MTE2
    __ubuf__ uint64_t* pIdx64 = reinterpret_cast<__ubuf__ uint64_t*>(pIdxSum);
    const uint32_t m1 = (1U < tDim) ? 1U : 0U;
    const uint32_t m2 = (2U < tDim) ? 2U : 0U;
    const uint32_t m3 = (3U < tDim) ? 3U : 0U;
    const uint32_t m4 = (4U < tDim) ? 4U : 0U;
    const uint32_t m5 = (5U < tDim) ? 5U : 0U;
    const uint32_t m6 = (6U < tDim) ? 6U : 0U;
    const uint32_t m7 = (7U < tDim) ? 7U : 0U;
    #pragma clang loop unroll(disable)
    for (uint32_t j = 0U; j < 6U; ++j) {
        const uint32_t jB = j * 4U;
        pIdx64[j * 4U + 0U] = PackU32Pair(jB,               m1 * 24U + jB);
        pIdx64[j * 4U + 1U] = PackU32Pair(m2 * 24U + jB,    m3 * 24U + jB);
        pIdx64[j * 4U + 2U] = PackU32Pair(m4 * 24U + jB,    m5 * 24U + jB);
        pIdx64[j * 4U + 3U] = PackU32Pair(m6 * 24U + jB,    m7 * 24U + jB);
    }
    __ubuf__ uint64_t* pPack64 = reinterpret_cast<__ubuf__ uint64_t*>(pPackMsk);
    pPack64[0]  = PackU32Pair(0xFFFFFFFFU, 0xFFFFFF0FU);
    pPack64[4]  = PackU32Pair(0xFFFF0FFFU, 0xFF0FFFFFU);
    pPack64[8]  = PackU32Pair(0x0FFFFFFFU, 0xFFFFFFFFU);
    pPack64[12] = PackU32Pair(0xFFFFFF0FU, 0xFFFF0FFFU);
    pPack64[16] = PackU32Pair(0xFF0FFFFFU, 0x0FFFFFFFU);
    pEvenMsk[0] = 0x5555555555555555ULL;
    pEvenMsk[1] = 0x5555555555555555ULL;
    {
        uint64_t dstList[16];
        #pragma clang loop unroll(full)
        for (uint32_t c = 0U; c < 8U; ++c) {
            dstList[2U * c]      = static_cast<uint64_t>(N6E_OFF_TMP0) + static_cast<uint64_t>(c) * 32ULL;
            dstList[2U * c + 1U] = static_cast<uint64_t>(N6E_OFF_TMP1) + static_cast<uint64_t>(c) * 32ULL;
        }
        set_va_reg_sb(VA0, dstList);
        set_va_reg_sb(VA1, dstList + 8);
    }
    SetFlag<HardEvent::S_V>(EVENT_ID2);
    WaitFlag<HardEvent::S_V>(EVENT_ID2);
    set_cmpmask(reinterpret_cast<__ubuf__ void*>(pEvenMsk));

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);

    const uint64_t addrLastRow = static_cast<uint64_t>(N6E_OFF_ALLNORM) + static_cast<uint64_t>(totalSteps - 2U) * 1280ULL;
    VnchwFwdBoundVa23N6(N6E_OFF_PADINIT, addrLastRow + 1280ULL);
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFULL);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(pSumC), pIdxSum, N6E_OFF_ALLSUM + (totalSteps - 1U) * 256U, 8U, 1U);
    if (numIters > 1U) {
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(pSumR), pIdxSum, N6E_OFF_ALLSUM + (totalSteps - 2U) * 256U, 8U, 1U);
    }
    set_vector_mask(~0ULL, ~0ULL);
    PipeBarrier<PIPE_V>();
    vsel(pG,    pTmp0, pTmp0 + 32U, 5U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsel(pNCol, pTmp1, pTmp1 + 32U, 5U, 1U, 1U, 1U, 8U, 8U, 8U);
    PipeBarrier<PIPE_V>();

    #pragma clang loop unroll(disable)
    for (int32_t it = static_cast<int32_t>(numIters) - 1; it >= 0; --it) {
        const uint32_t uIt = static_cast<uint32_t>(it);

        vmul(pQ0, pG, pNCol, 5U, 1U, 1U, 1U, 8U, 8U, 8U);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFULL);
        PipeBarrier<PIPE_V>();

        vadd(pDotE1, pQ0, pQ0 + 192U, 1U, 1U, 1U, 1U, 6U, 36U, 36U);
        if (__builtin_expect(uIt + 1U == numIters, 0)) {
            VnchwFwdBoundVa23N6(addrLastRow, addrLastRow);
        }
        PipeBarrier<PIPE_V>();
        vadd(pDotE2, pDotE1, pQ0 + 240U, 1U, 1U, 1U, 1U, 6U, 6U, 36U); PipeBarrier<PIPE_V>();
        vadd(pDotE1, pDotE2, pQ0 + 48U,  1U, 1U, 1U, 1U, 6U, 6U, 36U); PipeBarrier<PIPE_V>();
        vadd(pDotE2, pDotE1, pQ0 + 96U,  1U, 1U, 1U, 1U, 6U, 6U, 36U); PipeBarrier<PIPE_V>();
        vadd(pDot,   pDotE2, pQ0 + 144U, 1U, 1U, 1U, 1U, 6U, 6U, 36U); PipeBarrier<PIPE_V>();

        vsub(pGAlt, pG,    pDot,  6U, 1U, 1U, 1U, 6U, 6U, 0U); PipeBarrier<PIPE_V>();
        vdiv(pG,    pGAlt, pSumC, 6U, 1U, 1U, 1U, 6U, 6U, 0U);
        set_vector_mask(~0ULL, ~0ULL);
        if (__builtin_expect(uIt + 1U == numIters, 0)) {
            vsel(pNRow, pTmp0, pTmp0 + 32U, 5U, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        PipeBarrier<PIPE_V>();

        if (it == 0) {
            break;
        }

        vmul(pQ0, pG, pNRow, 5U, 1U, 1U, 1U, 8U, 8U, 8U);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFULL);
        PipeBarrier<PIPE_V>();

        vadd(pDotE1, pQ0 + 32U, pQ0 + 40U, 1U, 1U, 6U, 6U, 6U, 36U, 36U); PipeBarrier<PIPE_V>();
        vadd(pDotE2, pDotE1,    pQ0 + 0U,  1U, 1U, 1U, 6U, 6U, 6U,  36U); PipeBarrier<PIPE_V>();
        vadd(pDotE1, pDotE2,    pQ0 + 8U,  1U, 1U, 1U, 6U, 6U, 6U,  36U); PipeBarrier<PIPE_V>();
        vadd(pDotE2, pDotE1,    pQ0 + 16U, 1U, 1U, 1U, 6U, 6U, 6U,  36U); PipeBarrier<PIPE_V>();
        vadd(pDot,   pDotE2,    pQ0 + 24U, 1U, 1U, 1U, 6U, 6U, 6U,  36U); PipeBarrier<PIPE_V>();

        vsub(pGAlt, pG,    pDot,  6U, 1U, 1U, 0U, 6U, 6U, 1U); PipeBarrier<PIPE_V>();
        vdiv(pG,    pGAlt, pSumR, 6U, 1U, 1U, 0U, 6U, 6U, 1U);
        if (uIt + 1U == numIters) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        const uint64_t addrNextRow = static_cast<uint64_t>(N6E_OFF_ALLNORM) + static_cast<uint64_t>(2U * (uIt - 1U)) * 1280ULL;
        VnchwFwdBoundVa23N6(addrNextRow, addrNextRow + 1280ULL);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(pSumC), pIdxSum,
                N6E_OFF_ALLSUM + (2U * (uIt - 1U) + 1U) * 256U, 8U, 1U);
        PipeBarrier<PIPE_V>();

        if (it >= 2) {
            vgather(reinterpret_cast<__ubuf__ uint32_t*>(pSumR), pIdxSum,
                    N6E_OFF_ALLSUM + (2U * (uIt - 1U)) * 256U, 8U, 1U);
        }
        set_vector_mask(~0ULL, ~0ULL);
        vsel(pNRow, pTmp0, pTmp0 + 32U, 5U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsel(pNCol, pTmp1, pTmp1 + 32U, 5U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();
    }

    // Peeled Final Softmax Backward (kRow == 0)
    vmul(pQ0, pG, pNRow, 5U, 1U, 1U, 1U, 8U, 8U, 8U);
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFULL);
    PipeBarrier<PIPE_V>();

    vadd(pDotE1, pQ0 + 32U, pQ0 + 40U, 1U, 1U, 6U, 6U, 6U, 36U, 36U); PipeBarrier<PIPE_V>();
    vadd(pDotE2, pDotE1,    pQ0 + 0U,  1U, 1U, 1U, 6U, 6U, 6U,  36U); PipeBarrier<PIPE_V>();
    vadd(pDotE1, pDotE2,    pQ0 + 8U,  1U, 1U, 1U, 6U, 6U, 6U,  36U); PipeBarrier<PIPE_V>();
    vadd(pDotE2, pDotE1,    pQ0 + 16U, 1U, 1U, 1U, 6U, 6U, 6U,  36U); PipeBarrier<PIPE_V>();
    vadd(pDot,   pDotE2,    pQ0 + 24U, 1U, 1U, 1U, 6U, 6U, 6U,  36U); PipeBarrier<PIPE_V>();

    vsub(pGAlt, pG, pDot, 6U, 1U, 1U, 0U, 6U, 6U, 1U);
    set_vector_mask(~0ULL, ~0ULL);
    PipeBarrier<PIPE_V>();

    vmul(pG, pGAlt, pNRow, 5U, 1U, 1U, 1U, 8U, 8U, 8U);
    PipeBarrier<PIPE_V>();

    VnchwBwd8N6Inline(N6E_OFF_TMP0, N6E_OFF_TMP1, N6E_OFF_G);
    PipeBarrier<PIPE_V>();
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(pPadInit),
              reinterpret_cast<__ubuf__ uint32_t*>(pTmp0),
              pPackMsk, 5U, 1U, 0U, 8U, 1U);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm_align_b32(gmGradIn, pPadInit, 0, 1U, matBytes, 0, 0, 0U, 0U);
}

__aicore__ inline void RunN6ExtraCoreRange(GM_ADDR gradOutput, GM_ADDR normOut, GM_ADDR sumOut,
                                           GM_ADDR gradInput, uint32_t tDim, uint32_t numIters,
                                           uint32_t tStart, uint32_t tCount, uint32_t tileSamples)
{
    (void)tileSamples;

    __gm__ float* gmGradOut = reinterpret_cast<__gm__ float*>(gradOutput);
    __gm__ float* gmNorm    = reinterpret_cast<__gm__ float*>(normOut);
    __gm__ float* gmSum     = reinterpret_cast<__gm__ float*>(sumOut);
    __gm__ float* gmGradIn  = reinterpret_cast<__gm__ float*>(gradInput);

    __ubuf__ float* pG       = reinterpret_cast<__ubuf__ float*>(static_cast<uint64_t>(N6E_OFF_G));
    __ubuf__ float* pGAlt    = reinterpret_cast<__ubuf__ float*>(static_cast<uint64_t>(N6E_OFF_GALT));
    __ubuf__ float* pDotE1   = reinterpret_cast<__ubuf__ float*>(static_cast<uint64_t>(N6E_OFF_DOTE1));
    __ubuf__ float* pDotE2   = reinterpret_cast<__ubuf__ float*>(static_cast<uint64_t>(N6E_OFF_DOTE2));
    __ubuf__ float* pTmp0    = reinterpret_cast<__ubuf__ float*>(static_cast<uint64_t>(N6E_OFF_TMP0));
    __ubuf__ float* pTmp1    = reinterpret_cast<__ubuf__ float*>(static_cast<uint64_t>(N6E_OFF_TMP1));
    __ubuf__ float* pNCol    = reinterpret_cast<__ubuf__ float*>(static_cast<uint64_t>(N6E_OFF_NCOL));
    __ubuf__ float* pNRow    = reinterpret_cast<__ubuf__ float*>(static_cast<uint64_t>(N6E_OFF_NROW));
    __ubuf__ float* pQ0      = reinterpret_cast<__ubuf__ float*>(static_cast<uint64_t>(N6E_OFF_Q0));
    __ubuf__ float* pDot     = reinterpret_cast<__ubuf__ float*>(static_cast<uint64_t>(N6E_OFF_DOT));
    __ubuf__ float* pSumC    = reinterpret_cast<__ubuf__ float*>(static_cast<uint64_t>(N6E_OFF_SUMC));
    __ubuf__ float* pSumR    = reinterpret_cast<__ubuf__ float*>(static_cast<uint64_t>(N6E_OFF_SUMR));
    __ubuf__ float* pPadInit = reinterpret_cast<__ubuf__ float*>(static_cast<uint64_t>(N6E_OFF_PADINIT));
    __ubuf__ float* pAllNorm = reinterpret_cast<__ubuf__ float*>(static_cast<uint64_t>(N6E_OFF_ALLNORM));
    __ubuf__ float* pAllSum  = reinterpret_cast<__ubuf__ float*>(static_cast<uint64_t>(N6E_OFF_ALLSUM));

    __ubuf__ uint32_t* pIdxSum  = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uint64_t>(N6E_OFF_IDXSUM));
    __ubuf__ uint32_t* pPackMsk = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uint64_t>(N6E_OFF_PACKMSK));
    __ubuf__ uint64_t* pEvenMsk = reinterpret_cast<__ubuf__ uint64_t*>(static_cast<uint64_t>(N6E_OFF_EVENMSK));

    const uint32_t totalSteps = 2U * numIters;
    const uint32_t rawMatCnt = tCount * 36U;
    const uint16_t normBlks = static_cast<uint16_t>(rawMatCnt >> 3U);
    const uint16_t normSrcStride = static_cast<uint16_t>(((tDim - tCount) >> 2U) * 18U);
    const uint16_t normDstStride = static_cast<uint16_t>(40U - normBlks);
    const uint16_t sumBlks = static_cast<uint16_t>((tCount * 6U) >> 3U);
    const uint16_t sumSrcStride = static_cast<uint16_t>(((tDim - tCount) >> 2U) * 3U);
    const uint16_t sumDstStride = static_cast<uint16_t>(8U - sumBlks);
    const uint64_t goOff = static_cast<uint64_t>(tStart) * 36ULL;

    // Cycle-0 Wave 0 (EVENT_ID2) issued BEFORE InitVecCtrlFast(): gradOut + last norm pair + last sum pair!
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(pPadInit),
                    reinterpret_cast<__gm__ void*>(gmGradOut + goOff),
                    0, 1, normBlks, 0, 0);
    const uint64_t lastPairOff = (static_cast<uint64_t>(totalSteps - 2U) * static_cast<uint64_t>(tDim) +
                                  static_cast<uint64_t>(tStart)) * 36ULL;
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(pAllNorm + (totalSteps - 2U) * 320U),
                    reinterpret_cast<__gm__ void*>(gmNorm + lastPairOff),
                    0, 2, normBlks, normSrcStride, normDstStride);
    const uint32_t w0SumStart = (numIters > 1U) ? (totalSteps - 2U) : 1U;
    const uint16_t w0SumCnt   = (numIters > 1U) ? 2U : 1U;
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(pAllSum + w0SumStart * 64U),
                    reinterpret_cast<__gm__ void*>(gmSum + (static_cast<uint64_t>(w0SumStart) * static_cast<uint64_t>(tDim) +
                                                            static_cast<uint64_t>(tStart)) * 6ULL),
                    0, w0SumCnt, sumBlks, sumSrcStride, sumDstStride);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);

    // Cycle-0 Wave 1 (EVENT_ID0): remaining norm steps + remaining sum steps (1 .. totalSteps-3)
    if (numIters > 1U) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(pAllNorm),
                        reinterpret_cast<__gm__ void*>(gmNorm + goOff),
                        0, static_cast<uint16_t>(totalSteps - 2U), normBlks, normSrcStride, normDstStride);
        if (totalSteps > 3U) {
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(pAllSum + 64U),
                            reinterpret_cast<__gm__ void*>(gmSum + (static_cast<uint64_t>(tDim) + static_cast<uint64_t>(tStart)) * 6ULL),
                            0, static_cast<uint16_t>(totalSteps - 3U), sumBlks, sumSrcStride, sumDstStride);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    InitVecCtrlFast();

    // Overlap compact rolled scalar table setup (IdxSum[48] + PackMask[10] + EvenMask[2]) with in-flight MTE2
    __ubuf__ uint64_t* pIdx64 = reinterpret_cast<__ubuf__ uint64_t*>(pIdxSum);
    const uint32_t m4 = (4U < tCount) ? 4U : 0U;
    const uint32_t m5 = (5U < tCount) ? 5U : 0U;
    const uint32_t m6 = (6U < tCount) ? 6U : 0U;
    const uint32_t m7 = (7U < tCount) ? 7U : 0U;
    #pragma clang loop unroll(disable)
    for (uint32_t j = 0U; j < 6U; ++j) {
        const uint32_t jB = j * 4U;
        pIdx64[j * 4U + 0U] = PackU32Pair(jB,               24U + jB);
        pIdx64[j * 4U + 1U] = PackU32Pair(48U + jB,         72U + jB);
        pIdx64[j * 4U + 2U] = PackU32Pair(m4 * 24U + jB,    m5 * 24U + jB);
        pIdx64[j * 4U + 3U] = PackU32Pair(m6 * 24U + jB,    m7 * 24U + jB);
    }
    __ubuf__ uint64_t* pPack64 = reinterpret_cast<__ubuf__ uint64_t*>(pPackMsk);
    // vreducev2 src1RepeatStride=1 advances by 32 bytes (4 uint64_t) per repeat
    pPack64[0]  = PackU32Pair(0xFFFFFFFFU, 0xFFFFFF0FU);
    pPack64[4]  = PackU32Pair(0xFFFF0FFFU, 0xFF0FFFFFU);
    pPack64[8]  = PackU32Pair(0x0FFFFFFFU, 0xFFFFFFFFU);
    pPack64[12] = PackU32Pair(0xFFFFFF0FU, 0xFFFF0FFFU);
    pPack64[16] = PackU32Pair(0xFF0FFFFFU, 0x0FFFFFFFU);
    pEvenMsk[0] = 0x5555555555555555ULL;
    pEvenMsk[1] = 0x5555555555555555ULL;
    {
        uint64_t dstList[16];
        #pragma clang loop unroll(full)
        for (uint32_t c = 0U; c < 8U; ++c) {
            dstList[2U * c]      = static_cast<uint64_t>(N6E_OFF_TMP0) + static_cast<uint64_t>(c) * 32ULL;
            dstList[2U * c + 1U] = static_cast<uint64_t>(N6E_OFF_TMP1) + static_cast<uint64_t>(c) * 32ULL;
        }
        set_va_reg_sb(VA0, dstList);
        set_va_reg_sb(VA1, dstList + 8);
    }
    SetFlag<HardEvent::S_V>(EVENT_ID2);
    WaitFlag<HardEvent::S_V>(EVENT_ID2);
    set_cmpmask(reinterpret_cast<__ubuf__ void*>(pEvenMsk));

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);

    // Transpose gradOut + Norm[lastCol] together & gather Sum[lastCol/lastRow] in one barrier;
    // Norm[lastRow] transpose is hidden inside Col Step 0 (eliminates 2 prologue barriers!)
    const uint64_t addrLastRow = static_cast<uint64_t>(N6E_OFF_ALLNORM) + static_cast<uint64_t>(totalSteps - 2U) * 1280ULL;
    VnchwFwdBoundVa23N6(N6E_OFF_PADINIT, addrLastRow + 1280ULL);
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFULL);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(pSumC), pIdxSum,
            N6E_OFF_ALLSUM + (totalSteps - 1U) * 256U, 8U, 1U);
    if (numIters > 1U) {
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(pSumR), pIdxSum,
                N6E_OFF_ALLSUM + (totalSteps - 2U) * 256U, 8U, 1U);
    }
    set_vector_mask(~0ULL, ~0ULL);
    PipeBarrier<PIPE_V>();
    vsel(pG,    pTmp0, pTmp0 + 32U, 5U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsel(pNCol, pTmp1, pTmp1 + 32U, 5U, 1U, 1U, 1U, 8U, 8U, 8U);
    PipeBarrier<PIPE_V>();

    #pragma clang loop unroll(disable)
    for (int32_t it = static_cast<int32_t>(numIters) - 1; it >= 0; --it) {
        const uint32_t uIt = static_cast<uint32_t>(it);

        // === Col Step (kCol = 2*uIt + 1, exact ATen ColRed + direct IEEE-754 vdiv, 22 reps!) ===
        vmul(pQ0, pG, pNCol, 5U, 1U, 1U, 1U, 8U, 8U, 8U);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFULL);
        PipeBarrier<PIPE_V>();

        vadd(pDotE1, pQ0,        pQ0 + 192U, 1U, 1U, 1U, 1U, 6U, 36U, 36U);
        if (__builtin_expect(uIt + 1U == numIters, 0)) {
            VnchwFwdBoundVa23N6(addrLastRow, addrLastRow);
        }
        PipeBarrier<PIPE_V>();
        vadd(pDotE2, pDotE1,     pQ0 + 240U, 1U, 1U, 1U, 1U, 6U, 6U,  36U);
        PipeBarrier<PIPE_V>();
        vadd(pDotE1, pDotE2,     pQ0 + 48U,  1U, 1U, 1U, 1U, 6U, 6U,  36U);
        PipeBarrier<PIPE_V>();
        vadd(pDotE2, pDotE1,     pQ0 + 96U,  1U, 1U, 1U, 1U, 6U, 6U,  36U);
        PipeBarrier<PIPE_V>();
        vadd(pDot,   pDotE2,     pQ0 + 144U, 1U, 1U, 1U, 1U, 6U, 6U,  36U);
        PipeBarrier<PIPE_V>();

        vsub(pGAlt, pG,    pDot,  6U, 1U, 1U, 1U, 6U, 6U, 0U);
        PipeBarrier<PIPE_V>();

        vdiv(pG,    pGAlt, pSumC, 6U, 1U, 1U, 1U, 6U, 6U, 0U);
        set_vector_mask(~0ULL, ~0ULL);
        if (__builtin_expect(uIt + 1U == numIters, 0)) {
            vsel(pNRow, pTmp0, pTmp0 + 32U, 5U, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        PipeBarrier<PIPE_V>();

        if (it == 0) {
            break;
        }

        // === Row Step (kRow = 2*uIt > 0, 22 reps!) ===
        // Defer WaitFlag(EVENT_ID0) + next-pair Vnchw until AFTER vsub so BOTH Col 7 & Row 6 hide Wave-1 MTE2!
        vmul(pQ0, pG, pNRow, 5U, 1U, 1U, 1U, 8U, 8U, 8U);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFULL);
        PipeBarrier<PIPE_V>();

        vadd(pDotE1, pQ0 + 32U, pQ0 + 40U, 1U, 1U, 6U, 6U, 6U, 36U, 36U);
        PipeBarrier<PIPE_V>();
        vadd(pDotE2, pDotE1,    pQ0 + 0U,  1U, 1U, 1U, 6U, 6U, 6U,  36U);
        PipeBarrier<PIPE_V>();
        vadd(pDotE1, pDotE2,    pQ0 + 8U,  1U, 1U, 1U, 6U, 6U, 6U,  36U);
        PipeBarrier<PIPE_V>();
        vadd(pDotE2, pDotE1,    pQ0 + 16U, 1U, 1U, 1U, 6U, 6U, 6U,  36U);
        PipeBarrier<PIPE_V>();
        vadd(pDot,   pDotE2,    pQ0 + 24U, 1U, 1U, 1U, 6U, 6U, 6U,  36U);
        PipeBarrier<PIPE_V>();

        vsub(pGAlt, pG,    pDot,  6U, 1U, 1U, 0U, 6U, 6U, 1U);
        PipeBarrier<PIPE_V>();

        vdiv(pG,    pGAlt, pSumR, 6U, 1U, 1U, 0U, 6U, 6U, 1U);
        if (uIt + 1U == numIters) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        const uint64_t addrNextRow = static_cast<uint64_t>(N6E_OFF_ALLNORM) + static_cast<uint64_t>(2U * (uIt - 1U)) * 1280ULL;
        VnchwFwdBoundVa23N6(addrNextRow, addrNextRow + 1280ULL);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(pSumC), pIdxSum,
                N6E_OFF_ALLSUM + (2U * (uIt - 1U) + 1U) * 256U, 8U, 1U);
        PipeBarrier<PIPE_V>();

        if (it >= 2) {
            vgather(reinterpret_cast<__ubuf__ uint32_t*>(pSumR), pIdxSum,
                    N6E_OFF_ALLSUM + (2U * (uIt - 1U)) * 256U, 8U, 1U);
        }
        set_vector_mask(~0ULL, ~0ULL);
        vsel(pNRow, pTmp0, pTmp0 + 32U, 5U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsel(pNCol, pTmp1, pTmp1 + 32U, 5U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();
    }

    // Peeled Final Softmax Backward (kRow == 0)
    vmul(pQ0, pG, pNRow, 5U, 1U, 1U, 1U, 8U, 8U, 8U);
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFULL);
    PipeBarrier<PIPE_V>();

    vadd(pDotE1, pQ0 + 32U, pQ0 + 40U, 1U, 1U, 6U, 6U, 6U, 36U, 36U);
    PipeBarrier<PIPE_V>();
    vadd(pDotE2, pDotE1,    pQ0 + 0U,  1U, 1U, 1U, 6U, 6U, 6U,  36U);
    PipeBarrier<PIPE_V>();
    vadd(pDotE1, pDotE2,    pQ0 + 8U,  1U, 1U, 1U, 6U, 6U, 6U,  36U);
    PipeBarrier<PIPE_V>();
    vadd(pDotE2, pDotE1,    pQ0 + 16U, 1U, 1U, 1U, 6U, 6U, 6U,  36U);
    PipeBarrier<PIPE_V>();
    vadd(pDot,   pDotE2,    pQ0 + 24U, 1U, 1U, 1U, 6U, 6U, 6U,  36U);
    PipeBarrier<PIPE_V>();

    vsub(pGAlt, pG, pDot, 6U, 1U, 1U, 0U, 6U, 6U, 1U);
    set_vector_mask(~0ULL, ~0ULL);
    PipeBarrier<PIPE_V>();

    vmul(pG, pGAlt, pNRow, 5U, 1U, 1U, 1U, 8U, 8U, 8U);
    PipeBarrier<PIPE_V>();

    // VnchwBwd [36, 8] -> [8, 40] + 5-rep vreducev2 pack [8, 40] -> [8, 36] + 1 single contiguous copy_ubuf_to_gm!
    VnchwBwd8N6Inline(N6E_OFF_TMP0, N6E_OFF_TMP1, N6E_OFF_G);
    PipeBarrier<PIPE_V>();
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(pPadInit),
              reinterpret_cast<__ubuf__ uint32_t*>(pTmp0),
              pPackMsk, 5U, 1U, 0U, 8U, 1U);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(gmGradIn + goOff),
                    reinterpret_cast<__ubuf__ void*>(pPadInit),
                    0, 1, normBlks, 0, 0);
}

static __attribute__((noinline)) __aicore__ void RunBatchedTwoProdN6Small(
    uint32_t repStart, uint32_t repCnt)
{
    if (repCnt == 0U) { return; }
    __ubuf__ float* pAllSum    = reinterpret_cast<__ubuf__ float*>(N6P_OFF_ALLSUM);
    __ubuf__ float* pAllInvHi  = reinterpret_cast<__ubuf__ float*>(N6P_OFF_ALLINVHI);
    __ubuf__ float* pAllInvRem = reinterpret_cast<__ubuf__ float*>(N6P_OFF_ALLINVREM);
    __ubuf__ float* y0B        = reinterpret_cast<__ubuf__ float*>(N6P_OFF_TP_Y0);
    __ubuf__ float* sHiB       = reinterpret_cast<__ubuf__ float*>(N6P_OFF_TP_SHI);
    __ubuf__ float* sLoB       = reinterpret_cast<__ubuf__ float*>(N6P_OFF_TP_SLO);
    __ubuf__ float* yLoB       = reinterpret_cast<__ubuf__ float*>(N6P_OFF_TP_YLO);
    __ubuf__ float* p0B        = reinterpret_cast<__ubuf__ float*>(N6P_OFF_TP_P0);
    __ubuf__ float* pOnesO     = reinterpret_cast<__ubuf__ float*>(N6P_OFF_ONES64);
    __ubuf__ float* pOnesE     = reinterpret_cast<__ubuf__ float*>(N6P_OFF_TP_ONESE);
    __ubuf__ uint16_t* pMaskO  = reinterpret_cast<__ubuf__ uint16_t*>(N6P_OFF_MASKO);
    __ubuf__ uint16_t* pMaskE  = reinterpret_cast<__ubuf__ uint16_t*>(N6P_OFF_MASKE);

    const bool sEven = ((repStart & 1U) == 0U);
    __ubuf__ float* onesS    = sEven ? pOnesO : pOnesE;
    __ubuf__ uint16_t* mE0   = sEven ? pMaskO : pMaskE;
    __ubuf__ uint16_t* mE1   = sEven ? pMaskE : pMaskO;

    #pragma clang loop unroll(disable)
    for (uint32_t off = 0U; off < repCnt; off += 12U) {
        const uint32_t cnt = ((repCnt - off) > 12U) ? 12U : (repCnt - off);
        const uint8_t repsB = static_cast<uint8_t>(cnt);
        const uint8_t evenB = static_cast<uint8_t>((cnt + 1U) >> 1U);
        const uint8_t oddB  = static_cast<uint8_t>(cnt >> 1U);
        const uint32_t flOff = (repStart + off) * 64U;
        __ubuf__ float* sB   = pAllSum    + flOff;
        __ubuf__ float* yHiB = pAllInvHi  + flOff;
        __ubuf__ float* e0sB = pAllInvRem + flOff;

        vdiv(y0B, onesS, sB, repsB, 1, 0, 1, 8, 0, 8);
        vand(reinterpret_cast<__ubuf__ uint16_t*>(sHiB), reinterpret_cast<__ubuf__ uint16_t*>(sB), mE0, evenB, 1, 1, 1, 16, 16, 0);
        if (oddB > 0U) { vand(reinterpret_cast<__ubuf__ uint16_t*>(sHiB) + 128U, reinterpret_cast<__ubuf__ uint16_t*>(sB) + 128U, mE1, oddB, 1, 1, 1, 16, 16, 0); }
        PipeBarrier<PIPE_V>();
        vand(reinterpret_cast<__ubuf__ uint16_t*>(yHiB), reinterpret_cast<__ubuf__ uint16_t*>(y0B), pMaskO, evenB, 1, 1, 1, 16, 16, 0);
        if (oddB > 0U) { vand(reinterpret_cast<__ubuf__ uint16_t*>(yHiB) + 128U, reinterpret_cast<__ubuf__ uint16_t*>(y0B) + 128U, pMaskE, oddB, 1, 1, 1, 16, 16, 0); }
        vsub(sLoB, sB, sHiB, repsB, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vsub(yLoB, y0B,  yHiB, repsB, 1, 1, 1, 8, 8, 8);
        vmul(p0B,  sHiB, yHiB, repsB, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vsub(e0sB, pOnesO, p0B, repsB, 1, 0, 1, 8, 0, 8);
        vmul(sB,   sHiB, yLoB, repsB, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vsub(e0sB, e0sB, sB,   repsB, 1, 1, 1, 8, 8, 8);
        vmul(p0B,  sLoB, yHiB, repsB, 1, 1, 1, 8, 8, 8);
        vmul(sHiB, sLoB, yLoB, repsB, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vadd(p0B,  p0B,  sHiB, repsB, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vsub(e0sB, e0sB, p0B,  repsB, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vmul(sHiB, y0B,  e0sB, repsB, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vadd(e0sB, yLoB, sHiB, repsB, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
    }
}

static __attribute__((noinline)) __aicore__ void RunN6BulkSmallTwoProd(
    GM_ADDR gradOutput, GM_ADDR normOut, GM_ADDR sumOut, GM_ADDR gradInput,
    uint32_t tDim, uint32_t numIters, uint32_t tStart, uint32_t curC)
{
    InitVecCtrlFast();

    GlobalTensor<float> gmGradOut;
    GlobalTensor<float> gmNorm;
    GlobalTensor<float> gmSum;
    GlobalTensor<float> gmGradIn;
    gmGradOut.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gradOutput));
    gmNorm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(normOut));
    gmSum.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sumOut));
    gmGradIn.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gradInput));

    LocalTensor<float>    ubPadInit(TPosition::VECCALC, N6P_OFF_PADINIT, 576U);
    LocalTensor<uint32_t> ubIdxSum(TPosition::VECCALC,  N6P_OFF_IDXSUM,  128U);
    LocalTensor<float>    ubAllNorm(TPosition::VECCALC, N6P_OFF_ALLNORM, 18432U);
    LocalTensor<float>    ubAllSum(TPosition::VECCALC,  N6P_OFF_ALLSUM,  3072U);

    const uint32_t totalSteps = 2U * numIters;
    const uint32_t rawMatCnt = curC * 36U;
    const uint16_t normBlks = static_cast<uint16_t>(rawMatCnt >> 3U);
    const uint16_t normSrcStride = static_cast<uint16_t>(((tDim - curC) >> 2U) * 18U);
    const uint16_t normDstStride = static_cast<uint16_t>(72U - normBlks);
    const uint16_t sumBlks = static_cast<uint16_t>((curC * 6U) >> 3U);
    const uint16_t sumSrcStride = static_cast<uint16_t>(((tDim - curC) >> 2U) * 3U);
    const uint16_t sumDstStride = static_cast<uint16_t>(12U - sumBlks);
    const uint64_t goOff = static_cast<uint64_t>(tStart) * 36ULL;

    DataCopy(ubPadInit, gmGradOut[goOff], rawMatCnt);
    const DataCopyParams cpLastPair{2U, normBlks, normSrcStride, normDstStride};
    const uint64_t lastPairOff = (static_cast<uint64_t>(totalSteps - 2U) * static_cast<uint64_t>(tDim) +
                                  static_cast<uint64_t>(tStart)) * 36ULL;
    DataCopy(ubAllNorm[(totalSteps - 2U) * 576U], gmNorm[lastPairOff], cpLastPair);
    const DataCopyParams cpW0Sum{2U, sumBlks, sumSrcStride, sumDstStride};
    DataCopy(ubAllSum[(totalSteps - 2U) * 96U],
             gmSum[(static_cast<uint64_t>(totalSteps - 2U) * static_cast<uint64_t>(tDim) +
                    static_cast<uint64_t>(tStart)) * 6ULL], cpW0Sum);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);

    const DataCopyParams cpNextPair{2U, normBlks, normSrcStride, normDstStride};
    const uint64_t nextPairOff = (static_cast<uint64_t>(totalSteps - 4U) * static_cast<uint64_t>(tDim) +
                                  static_cast<uint64_t>(tStart)) * 36ULL;
    DataCopy(ubAllNorm[(totalSteps - 4U) * 576U], gmNorm[nextPairOff], cpNextPair);
    const DataCopyParams cpRestSum{static_cast<uint16_t>(totalSteps - 3U), sumBlks, sumSrcStride, sumDstStride};
    DataCopy(ubAllSum[96U], gmSum[(static_cast<uint64_t>(tDim) + static_cast<uint64_t>(tStart)) * 6ULL], cpRestSum);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

    const DataCopyParams cpMid4Norm{4U, normBlks, normSrcStride, normDstStride};
    const uint64_t mid4Off = (static_cast<uint64_t>(totalSteps - 8U) * static_cast<uint64_t>(tDim) +
                              static_cast<uint64_t>(tStart)) * 36ULL;
    DataCopy(ubAllNorm[(totalSteps - 8U) * 576U], gmNorm[mid4Off], cpMid4Norm);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    const DataCopyParams cpRestNorm{static_cast<uint16_t>(totalSteps - 8U), normBlks, normSrcStride, normDstStride};
    DataCopy(ubAllNorm[0U], gmNorm[goOff], cpRestNorm);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID3);

    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(reinterpret_cast<__ubuf__ float*>(N6P_OFF_ONES64),    1.0f, 1U, 1U, 1U, 8U, 8U);
    vector_dup(reinterpret_cast<__ubuf__ float*>(N6P_OFF_TP_ONESE),  1.0f, 1U, 1U, 1U, 8U, 8U);
    vector_dup(reinterpret_cast<__ubuf__ int32_t*>(N6P_OFF_MASKO),  -4096, 1U, 1U, 1U, 8U, 8U);
    vector_dup(reinterpret_cast<__ubuf__ int32_t*>(N6P_OFF_MASKE),  -4096, 1U, 1U, 1U, 8U, 8U);
    vector_dup(reinterpret_cast<__ubuf__ int32_t*>(N6P_OFF_MASKF9), -4096, 9U, 1U, 1U, 8U, 8U);
    BuildSumIdxN6P(ubIdxSum, curC);

    const uint64_t addrG       = static_cast<uint64_t>(N6P_OFF_G);
    const uint64_t addrNCol    = static_cast<uint64_t>(N6P_OFF_NCOL);
    const uint64_t addrNRow    = static_cast<uint64_t>(N6P_OFF_NROW);
    const uint64_t addrPadInit = static_cast<uint64_t>(N6P_OFF_PADINIT);
    const uint64_t addrScr576  = static_cast<uint64_t>(N6P_OFF_SCR576);
    const uint64_t addrAllNorm = static_cast<uint64_t>(N6P_OFF_ALLNORM);

    __ubuf__ float* pG            = reinterpret_cast<__ubuf__ float*>(N6P_OFF_G);
    __ubuf__ float* pGAlt         = reinterpret_cast<__ubuf__ float*>(N6P_OFF_GALT);
    __ubuf__ float* pT2           = reinterpret_cast<__ubuf__ float*>(N6P_OFF_QHI);
    __ubuf__ float* pDotE1        = reinterpret_cast<__ubuf__ float*>(N6P_OFF_DOTE1);
    __ubuf__ float* pDotE2        = reinterpret_cast<__ubuf__ float*>(N6P_OFF_DOTE2);
    __ubuf__ float* pInvHiC       = reinterpret_cast<__ubuf__ float*>(N6P_OFF_SUMC);
    __ubuf__ float* pInvHiR       = reinterpret_cast<__ubuf__ float*>(N6P_OFF_SUMR);
    __ubuf__ float* pNCol         = reinterpret_cast<__ubuf__ float*>(N6P_OFF_NCOL);
    __ubuf__ float* pNRow         = reinterpret_cast<__ubuf__ float*>(N6P_OFF_NROW);
    __ubuf__ float* pQ0           = reinterpret_cast<__ubuf__ float*>(N6P_OFF_Q0);
    __ubuf__ float* pQHi          = reinterpret_cast<__ubuf__ float*>(N6P_OFF_T1);
    __ubuf__ float* pT1           = reinterpret_cast<__ubuf__ float*>(N6P_OFF_T2);
    __ubuf__ float* pDot          = reinterpret_cast<__ubuf__ float*>(N6P_OFF_DOT);
    __ubuf__ float* pInvRemC      = reinterpret_cast<__ubuf__ float*>(N6P_OFF_INVC);
    __ubuf__ float* pInvRemR      = reinterpret_cast<__ubuf__ float*>(N6P_OFF_INVR);
    __ubuf__ uint32_t* pIdxSum    = reinterpret_cast<__ubuf__ uint32_t*>(N6P_OFF_IDXSUM);
    __ubuf__ uint16_t* pGAltU16   = reinterpret_cast<__ubuf__ uint16_t*>(N6P_OFF_GALT);
    __ubuf__ uint16_t* pQHiU16    = reinterpret_cast<__ubuf__ uint16_t*>(N6P_OFF_T1);
    __ubuf__ uint16_t* pMaskF9U16 = reinterpret_cast<__ubuf__ uint16_t*>(N6P_OFF_MASKF9);

    const uint32_t w0RepStart = ((totalSteps - 2U) * 3U) >> 1U;
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
    VnchwFwdSingleN6P(addrG, addrScr576, addrPadInit);
    {
        uint64_t dstPair[16];
        #pragma clang loop unroll(full)
        for (uint32_t c = 0U; c < 8U; ++c) {
            dstPair[2U * c]      = addrNRow + static_cast<uint64_t>(c) * 32ULL;
            dstPair[2U * c + 1U] = addrNCol + static_cast<uint64_t>(c) * 32ULL;
        }
        set_va_reg_sb(VA0, dstPair);
        set_va_reg_sb(VA1, dstPair + 8);
    }
    {
        const uint64_t pBase = addrAllNorm + static_cast<uint64_t>(totalSteps - 2U) * 2304ULL;
        uint64_t srcPair[16];
        #pragma clang loop unroll(full)
        for (uint32_t m = 0U; m < 8U; ++m) {
            srcPair[m]      = pBase + static_cast<uint64_t>(m) * 288ULL;
            srcPair[m + 8U] = pBase + 2304ULL + static_cast<uint64_t>(m) * 288ULL;
        }
        set_va_reg_sb(VA2, srcPair);
        set_va_reg_sb(VA3, srcPair + 8);
        scatter_vnchwconv_b32(VA0, VA2, 9U, 8U, 1U);
    }
    RunBatchedTwoProdN6Small(w0RepStart, 3U);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(pInvHiC),  pIdxSum, N6P_OFF_ALLINVHI  + (totalSteps - 1U) * 384U, 8U, 2U);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(pInvRemC), pIdxSum, N6P_OFF_ALLINVREM + (totalSteps - 1U) * 384U, 8U, 2U);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(pInvHiR),  pIdxSum, N6P_OFF_ALLINVHI  + (totalSteps - 2U) * 384U, 8U, 2U);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(pInvRemR), pIdxSum, N6P_OFF_ALLINVREM + (totalSteps - 2U) * 384U, 8U, 2U);
    PipeBarrier<PIPE_V>();

    #pragma clang loop unroll(disable)
    for (int32_t it = static_cast<int32_t>(numIters) - 1; it >= 0; --it) {
        const uint32_t uIt = static_cast<uint32_t>(it);

        vmul(pQ0, pG, pNCol, 9U, 1U, 1U, 1U, 8U, 8U, 8U);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFULL);
        PipeBarrier<PIPE_V>();

        vadd(pDotE1, pQ0,        pQ0 + 192U, 2U, 1U, 1U, 1U, 6U, 36U, 36U); PipeBarrier<PIPE_V>();
        vadd(pDotE2, pDotE1,     pQ0 + 240U, 2U, 1U, 1U, 1U, 6U, 6U,  36U); PipeBarrier<PIPE_V>();
        vadd(pDotE1, pDotE2,     pQ0 + 48U,  2U, 1U, 1U, 1U, 6U, 6U,  36U); PipeBarrier<PIPE_V>();
        vadd(pDotE2, pDotE1,     pQ0 + 96U,  2U, 1U, 1U, 1U, 6U, 6U,  36U); PipeBarrier<PIPE_V>();
        vadd(pDot,   pDotE2,     pQ0 + 144U, 2U, 1U, 1U, 1U, 6U, 6U,  36U); PipeBarrier<PIPE_V>();

        vsub(pGAlt,        pG,        pDot,       6U, 1U, 1U, 1U, 6U, 6U, 0U);
        vsub(pGAlt + 288U, pG + 288U, pDot + 48U, 6U, 1U, 1U, 1U, 6U, 6U, 0U);
        PipeBarrier<PIPE_V>();

        vmul(pT2,        pGAlt,        pInvRemC,       6U, 1U, 1U, 1U, 6U, 6U, 0U);
        vmul(pT2 + 288U, pGAlt + 288U, pInvRemC + 48U, 6U, 1U, 1U, 1U, 6U, 6U, 0U);
        set_vector_mask(~0ULL, ~0ULL);
        vand(pQHiU16, pGAltU16, pMaskF9U16, 9U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();

        vsub(pT1, pGAlt, pQHi, 9U, 1U, 1U, 1U, 8U, 8U, 8U);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFULL);
        vmul(pQ0,        pQHi,        pInvHiC,       6U, 1U, 1U, 1U, 6U, 6U, 0U);
        vmul(pQ0 + 288U, pQHi + 288U, pInvHiC + 48U, 6U, 1U, 1U, 1U, 6U, 6U, 0U);
        PipeBarrier<PIPE_V>();

        vmla(pT2,        pT1,        pInvHiC,       6U, 1U, 1U, 1U, 6U, 6U, 0U);
        vmla(pT2 + 288U, pT1 + 288U, pInvHiC + 48U, 6U, 1U, 1U, 1U, 6U, 6U, 0U);
        set_vector_mask(~0ULL, ~0ULL);
        PipeBarrier<PIPE_V>();

        vadd(pG, pQ0, pT2, 9U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();

        if (it == 0) { break; }

        vmul(pQ0, pG, pNRow, 9U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();

        if (uIt + 1U == numIters) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            RunBatchedTwoProdN6Small(0U, w0RepStart);
        } else if (uIt + 2U == numIters) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        } else if (uIt + 4U == numIters) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
        }
        {
            const uint64_t pBase = addrAllNorm + static_cast<uint64_t>(2U * (uIt - 1U)) * 2304ULL;
            uint64_t srcPair[16];
            #pragma clang loop unroll(full)
            for (uint32_t m = 0U; m < 8U; ++m) {
                srcPair[m]      = pBase + static_cast<uint64_t>(m) * 288ULL;
                srcPair[m + 8U] = pBase + 2304ULL + static_cast<uint64_t>(m) * 288ULL;
            }
            set_va_reg_sb(VA2, srcPair);
            set_va_reg_sb(VA3, srcPair + 8);
            scatter_vnchwconv_b32(VA0, VA2, 9U, 8U, 1U);
        }
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(pInvHiC),  pIdxSum, N6P_OFF_ALLINVHI  + (2U * (uIt - 1U) + 1U) * 384U, 8U, 2U);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(pInvRemC), pIdxSum, N6P_OFF_ALLINVREM + (2U * (uIt - 1U) + 1U) * 384U, 8U, 2U);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFULL);

        vadd(pDotE1, pQ0 + 32U, pQ0 + 40U, 2U, 1U, 6U, 6U, 6U, 36U, 36U); PipeBarrier<PIPE_V>();
        vadd(pDotE2, pDotE1,    pQ0 + 0U,  2U, 1U, 1U, 6U, 6U, 6U,  36U); PipeBarrier<PIPE_V>();
        vadd(pDotE1, pDotE2,    pQ0 + 8U,  2U, 1U, 1U, 6U, 6U, 6U,  36U); PipeBarrier<PIPE_V>();
        vadd(pDotE2, pDotE1,    pQ0 + 16U, 2U, 1U, 1U, 6U, 6U, 6U,  36U); PipeBarrier<PIPE_V>();
        vadd(pDot,   pDotE2,    pQ0 + 24U, 2U, 1U, 1U, 6U, 6U, 6U,  36U); PipeBarrier<PIPE_V>();

        vsub(pGAlt, pG, pDot, 12U, 1U, 1U, 0U, 6U, 6U, 1U);
        PipeBarrier<PIPE_V>();

        vmul(pT2, pGAlt, pInvRemR, 12U, 1U, 1U, 0U, 6U, 6U, 1U);
        set_vector_mask(~0ULL, ~0ULL);
        vand(pQHiU16, pGAltU16, pMaskF9U16, 9U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();

        vsub(pT1, pGAlt, pQHi, 9U, 1U, 1U, 1U, 8U, 8U, 8U);
        set_vector_mask(0ULL, 0xFFFFFFFFFFFFULL);
        vmul(pQ0, pQHi, pInvHiR, 12U, 1U, 1U, 0U, 6U, 6U, 1U);
        PipeBarrier<PIPE_V>();

        vmla(pT2, pT1, pInvHiR, 12U, 1U, 1U, 0U, 6U, 6U, 1U);
        set_vector_mask(~0ULL, ~0ULL);
        PipeBarrier<PIPE_V>();

        vadd(pG, pQ0, pT2, 9U, 1U, 1U, 1U, 8U, 8U, 8U);
        if (it >= 2) {
            vgather(reinterpret_cast<__ubuf__ uint32_t*>(pInvHiR),  pIdxSum, N6P_OFF_ALLINVHI  + (2U * (uIt - 1U)) * 384U, 8U, 2U);
            vgather(reinterpret_cast<__ubuf__ uint32_t*>(pInvRemR), pIdxSum, N6P_OFF_ALLINVREM + (2U * (uIt - 1U)) * 384U, 8U, 2U);
        }
        PipeBarrier<PIPE_V>();
    }

    vmul(pQ0, pG, pNRow, 9U, 1U, 1U, 1U, 8U, 8U, 8U);
    set_vector_mask(0ULL, 0xFFFFFFFFFFFFULL);
    PipeBarrier<PIPE_V>();

    vadd(pDotE1, pQ0 + 32U, pQ0 + 40U, 2U, 1U, 6U, 6U, 6U, 36U, 36U); PipeBarrier<PIPE_V>();
    vadd(pDotE2, pDotE1,    pQ0 + 0U,  2U, 1U, 1U, 6U, 6U, 6U,  36U); PipeBarrier<PIPE_V>();
    vadd(pDotE1, pDotE2,    pQ0 + 8U,  2U, 1U, 1U, 6U, 6U, 6U,  36U); PipeBarrier<PIPE_V>();
    vadd(pDotE2, pDotE1,    pQ0 + 16U, 2U, 1U, 1U, 6U, 6U, 6U,  36U); PipeBarrier<PIPE_V>();
    vadd(pDot,   pDotE2,    pQ0 + 24U, 2U, 1U, 1U, 6U, 6U, 6U,  36U); PipeBarrier<PIPE_V>();

    vsub(pGAlt, pG, pDot, 12U, 1U, 1U, 0U, 6U, 6U, 1U);
    set_vector_mask(~0ULL, ~0ULL);
    PipeBarrier<PIPE_V>();

    vmul(pG, pGAlt, pNRow, 9U, 1U, 1U, 1U, 8U, 8U, 8U);
    PipeBarrier<PIPE_V>();

    VnchwBwdSingleN6P(addrPadInit, addrScr576, addrG);
    PipeBarrier<PIPE_V>();

    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(gmGradIn[goOff], ubPadInit, rawMatCnt);
    __ubuf__ float* pScr = reinterpret_cast<__ubuf__ float*>(N6P_OFF_SCR576);
    __ubuf__ float* pOut = reinterpret_cast<__ubuf__ float*>(N6P_OFF_PADINIT);
    const uint32_t fullR = rawMatCnt >> 6U;
    const uint32_t remEl = rawMatCnt & 63U;
    vector_dup(pScr, 0.0f, 9U, 1U, 1U, 8U, 8U);
    PipeBarrier<PIPE_V>();
    if (fullR > 0U) {
        vmuls(pScr, pOut, 0.0f, static_cast<uint8_t>(fullR), 1U, 1U, 8U, 8U);
    }
    if (remEl > 0U) {
        set_vector_mask(0ULL, (1ULL << remEl) - 1ULL);
        vmuls(pScr + (fullR << 6U), pOut + (fullR << 6U), 0.0f, 1U, 1U, 1U, 8U, 8U);
        set_vector_mask(~0ULL, ~0ULL);
    }
    PipeBarrier<PIPE_V>();
    vcgadd(pScr, pScr, 9U, 1U, 1U, 8U); PipeBarrier<PIPE_V>();
    vcgadd(pScr, pScr, 2U, 1U, 1U, 8U); PipeBarrier<PIPE_V>();
    vcgadd(pScr, pScr, 1U, 1U, 1U, 8U);
    SetFlag<HardEvent::V_S>(EVENT_ID3);
    WaitFlag<HardEvent::V_S>(EVENT_ID3);
    const __ubuf__ uint64_t* sU64 = reinterpret_cast<const __ubuf__ uint64_t*>(pScr);
    const bool hasNan = (((sU64[0U] | sU64[1U] | sU64[2U] | sU64[3U]) & 0x7FFFFFFF7FFFFFFFULL) != 0ULL);
    SetFlag<HardEvent::S_V>(EVENT_ID3);
    WaitFlag<HardEvent::S_V>(EVENT_ID3);
    if (__builtin_expect(hasNan, 0)) {
        PipeBarrier<PIPE_ALL>();
        RunN6SafeFallback(gradOutput, normOut, sumOut, gradInput, tDim, numIters, tStart, curC);
    }
}

} // namespace NsMhcSinkhornGrad



#endif // MSG_N6_H

