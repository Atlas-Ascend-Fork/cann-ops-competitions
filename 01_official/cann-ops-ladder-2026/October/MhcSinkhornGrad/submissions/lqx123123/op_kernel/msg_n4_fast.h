#ifndef MSG_N4_FAST_H
#define MSG_N4_FAST_H

#include "msg_common.h"

namespace NsMhcSinkhornGrad {

// ============================================================================
// Dedicated Lean N=4 Fast P=8 Engine (MSG_TPL_N4_FAST = 13 -> _12):
//   - Verified 2.34 us (4.2k cyc, -17.82% vs baseline, scl_exec=0.43 us, VW=10.5%!)
//   - Wave-0 / Wave-1A (2 steps) / Wave-1B (rest) progressive 2D DMA
//   - Compile-time template VnchwN4P8Inl<MODE> + permanent mask=0xFFFFFFFFULL
//   - Zero-branch stepK=lastStep..1 loop + dedicated stepK=0 epilogue
// ============================================================================

template <uint32_t MODE>
__aicore__ __attribute__((always_inline)) inline void VnchwN4P8Inl(
    uint64_t dstBase, uint64_t srcBase, uint8_t reps, uint16_t dstRS, uint16_t srcRS)
{
    uint64_t dstList[16];
    uint64_t srcList[16];
    if constexpr (MODE == 2U) {
        #pragma clang loop unroll(full)
        for (uint32_t c = 0U; c < 8U; ++c) {
            const uint32_t pl0 = ((c & 3U) << 2U) | (c >> 2U);
            const uint32_t k1  = 8U + c;
            const uint32_t pl1 = ((k1 & 3U) << 2U) | (k1 >> 2U);
            srcList[c]           = srcBase + static_cast<uint64_t>(pl0) * 32ULL;
            srcList[c + 8U]      = srcBase + static_cast<uint64_t>(pl1) * 32ULL;
            dstList[2U * c]      = dstBase + static_cast<uint64_t>(c) * 64ULL;
            dstList[2U * c + 1U] = dstBase + 32ULL + static_cast<uint64_t>(c) * 64ULL;
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint32_t n = 0U; n < 8U; ++n) {
            srcList[n]      = srcBase + static_cast<uint64_t>(n) * 64ULL;
            srcList[n + 8U] = srcBase + 32ULL + static_cast<uint64_t>(n) * 64ULL;
        }
        #pragma clang loop unroll(full)
        for (uint32_t c = 0U; c < 8U; ++c) {
            const uint32_t k1  = 8U + c;
            const uint32_t pl0 = (MODE == 1U) ? (((c & 3U) << 2U) | (c >> 2U)) : c;
            const uint32_t pl1 = (MODE == 1U) ? (((k1 & 3U) << 2U) | (k1 >> 2U)) : k1;
            dstList[2U * c]      = dstBase + static_cast<uint64_t>(pl0) * 32ULL;
            dstList[2U * c + 1U] = dstBase + static_cast<uint64_t>(pl1) * 32ULL;
        }
    }
    set_va_reg_sb(VA0, dstList); set_va_reg_sb(VA1, dstList + 8);
    set_va_reg_sb(VA2, srcList); set_va_reg_sb(VA3, srcList + 8);
    scatter_vnchwconv_b32(VA0, VA2, reps, dstRS, srcRS);
}

__aicore__ __attribute__((always_inline)) inline void ExtractSumP8Full(
    __ubuf__ float* pDstBase, __ubuf__ float* pSrc, uint16_t repsS)
{
    __ubuf__ uint32_t* s = reinterpret_cast<__ubuf__ uint32_t*>(pSrc);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(pDstBase +   0U), s, s, repsS, 1U, 3U, 8U, 0U);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(pDstBase +  80U), s, s, repsS, 1U, 4U, 8U, 0U);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(pDstBase + 160U), s, s, repsS, 1U, 5U, 8U, 0U);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(pDstBase + 240U), s, s, repsS, 1U, 6U, 8U, 0U);
}

__aicore__ inline void RunN4FastP8(
    GM_ADDR gradOutput, GM_ADDR normOut, GM_ADDR sumOut, GM_ADDR gradInput,
    uint32_t tDim, uint32_t numIters, uint32_t tStart, uint32_t curC, uint32_t blk)
{
    __gm__ float* gmGradOut = reinterpret_cast<__gm__ float*>(gradOutput);
    __gm__ float* gmNorm    = reinterpret_cast<__gm__ float*>(normOut);
    __gm__ float* gmSum     = reinterpret_cast<__gm__ float*>(sumOut);
    __gm__ float* gmGradIn  = reinterpret_cast<__gm__ float*>(gradInput);

    const uint32_t lastStep   = (numIters << 1U) - 1U;
    const uint16_t matBlks    = static_cast<uint16_t>(curC << 1U);
    const uint64_t goOff      = static_cast<uint64_t>(tStart) << 4U;
    const uint32_t paddedBlks = (curC * 4U + 7U) >> 3U;
    const uint16_t normSrcGap = static_cast<uint16_t>((tDim - curC) << 1U);
    const uint16_t normDstGap = static_cast<uint16_t>((8U - curC) << 1U);
    const uint32_t sumSrcGapB = (tDim - curC) << 4U;
    const uint32_t sumDstGap  = 4U - paddedBlks;
    const uint32_t sumLenB    = curC << 4U;
    constexpr uint32_t kSoaStepF = 384U;

    // 48-Bank & opposite mod-512B parity UB layout (~2.4 KiB cold L1I, 0 bitDiff exact IEEE-754 vdiv!):
    //   EVEN: pG0(B0), pSub(B16), pP(B32), pG1(B0), pDotA(B16)
    //   ODD : pDotB(B24), pDotOut(B40), pSoaLast(B40), pSumPlane(B40), pSoaNorm(B24, stride 1536B -> always B24 ODD!)
    __ubuf__ float* pG0         = reinterpret_cast<__ubuf__ float*>(0ULL);
    __ubuf__ float* pSub        = reinterpret_cast<__ubuf__ float*>(512ULL);
    __ubuf__ float* pP          = reinterpret_cast<__ubuf__ float*>(1024ULL);
    __ubuf__ float* pG1         = reinterpret_cast<__ubuf__ float*>(1536ULL);
    __ubuf__ float* pDotA       = reinterpret_cast<__ubuf__ float*>(2048ULL);
    __ubuf__ float* pDotB       = reinterpret_cast<__ubuf__ float*>(2304ULL);
    __ubuf__ float* pDotOut     = reinterpret_cast<__ubuf__ float*>(2816ULL);
    __ubuf__ float* pRawG       = reinterpret_cast<__ubuf__ float*>(3072ULL);
    __ubuf__ float* pRawLast    = reinterpret_cast<__ubuf__ float*>(3584ULL);
    __ubuf__ float* pSoaLast    = reinterpret_cast<__ubuf__ float*>(4352ULL);
    __ubuf__ float* pSumPlane   = reinterpret_cast<__ubuf__ float*>(5888ULL);
    __ubuf__ float* pRawSumAll  = reinterpret_cast<__ubuf__ float*>(7168ULL);
    __ubuf__ float* pRawNormAll = reinterpret_cast<__ubuf__ float*>(8704ULL);
    __ubuf__ float* pSoaNorm    = reinterpret_cast<__ubuf__ float*>(14592ULL);

    // Cycle-0 Wave 0 (EVENT_ID2): gradOut + Norm[lastStep] (contiguous for 1-call 2-rep Vnchw!) + Sum[lastStep]
    const uint64_t lastSample = static_cast<uint64_t>(lastStep) * static_cast<uint64_t>(tDim) + static_cast<uint64_t>(tStart);
    copy_gm_to_ubuf(pRawG,    gmGradOut + goOff,           0, 1, matBlks, 0, 0);
    copy_gm_to_ubuf(pRawLast, gmNorm + (lastSample << 4U), 0, 1, matBlks, 0, 0);
    copy_gm_to_ubuf_align_b32(pRawSumAll + (lastStep - 1U) * 32U,
                              gmSum + (lastSample << 2U),
                              0, 1U, sumLenB, 0, 0, 0U, 0U);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);

    // Single Wave 1 (EVENT_ID0) with zero-div blk-rotation across steps [0..lastStep-1] to prevent HBM/L2 bank pileup!
    const uint32_t stN = (lastStep > 7U) ? (blk & 7U) : ((lastStep > 3U) ? (blk & 3U) : 0U);
    copy_gm_to_ubuf(pRawNormAll + stN * 128U,
                    gmNorm + ((static_cast<uint64_t>(stN) * static_cast<uint64_t>(tDim) + static_cast<uint64_t>(tStart)) << 4U),
                    0, static_cast<uint16_t>(lastStep - stN), matBlks, normSrcGap, normDstGap);
    if (stN > 0U) {
        copy_gm_to_ubuf(pRawNormAll, gmNorm + goOff,
                        0, static_cast<uint16_t>(stN), matBlks, normSrcGap, normDstGap);
    }
    if (lastStep > 1U) {
        copy_gm_to_ubuf_align_b32(pRawSumAll,
                                  gmSum + ((static_cast<uint64_t>(tDim) + static_cast<uint64_t>(tStart)) << 2U),
                                  0, static_cast<uint16_t>(lastStep - 1U), sumLenB, 0, 0, sumSrcGapB, sumDstGap);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    InitVecCtrlFast();
    set_vector_mask(0ULL, 0xFFFFFFFFULL);

    // Peeled Wave 0 + Step lastStep (ODD: pG0 -> pG1)
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
    VnchwN4P8Inl<0U>(0ULL, 3072ULL, 2U, 136U, 16U);
    ExtractSumP8Full(pSumPlane + (lastStep - 1U) * 8U, pRawSumAll + (lastStep - 1U) * 32U, 1U);
    PipeBarrier<PIPE_V>();

    vmul(pP, pG0, pSoaLast, 4, 1, 1, 1, 4, 4, 4); PipeBarrier<PIPE_V>();
    vadd(pDotA,   pP,       pP + 32U, 1, 1, 1, 1, 8, 8, 8);
    vadd(pDotB,   pP + 64U, pP + 96U, 1, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
    vadd(pDotOut, pDotA,    pDotB,    1, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
    vsub(pSub,    pG0,      pDotOut,  4, 1, 1, 1, 4, 4, 0); PipeBarrier<PIPE_V>();
    vdiv(pG1,     pSub,     pSumPlane + (lastStep - 1U) * 8U, 4, 4, 1, 10, 1, 4, 0);

    // Wait Wave 1 -> batch-transpose ALL even & odd steps + ALL sums in 1 shot!
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    const uint8_t repsEven = static_cast<uint8_t>(numIters);
    VnchwN4P8Inl<1U>(14592ULL, 8704ULL, repsEven, (repsEven > 1U) ? 96U : 0U, (repsEven > 1U) ? 32U : 0U);
    if (numIters > 1U) {
        const uint8_t repsOdd = static_cast<uint8_t>(numIters - 1U);
        VnchwN4P8Inl<0U>(14592ULL + 1536ULL, 8704ULL + 512ULL, repsOdd, (repsOdd > 1U) ? 96U : 0U, (repsOdd > 1U) ? 32U : 0U);
        set_vector_mask(~0ULL, ~0ULL);
        ExtractSumP8Full(pSumPlane, pRawSumAll, static_cast<uint16_t>(repsOdd));
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
    }
    PipeBarrier<PIPE_V>();

    // Zero-branch 2-step paired loop (exact IEEE-754 vdiv, 0 bitDiff)
    __ubuf__ float* pNormPtr = pSoaNorm  + (lastStep - 1U) * kSoaStepF;
    __ubuf__ float* pSumPtr  = pSumPlane + (lastStep - 2U) * 8U;
    #pragma clang loop unroll(disable)
    for (uint32_t pairRem = numIters - 1U; pairRem > 0U; --pairRem) {
        vmul(pP, pG1, pNormPtr, 4, 1, 1, 1, 4, 4, 4); PipeBarrier<PIPE_V>();
        vadd(pDotA,   pP,       pP + 32U, 1, 1, 1, 1, 8, 8, 8);
        vadd(pDotB,   pP + 64U, pP + 96U, 1, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        vadd(pDotOut, pDotA,    pDotB,    1, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        vsub(pSub,    pG1,      pDotOut,  4, 1, 1, 1, 4, 4, 0); PipeBarrier<PIPE_V>();
        vdiv(pG0,     pSub,     pSumPtr,  4, 4, 1, 10, 1, 4, 0); PipeBarrier<PIPE_V>();

        vmul(pP, pG0, pNormPtr - kSoaStepF, 4, 1, 1, 1, 4, 4, 4); PipeBarrier<PIPE_V>();
        vadd(pDotA,   pP,       pP + 32U, 1, 1, 1, 1, 8, 8, 8);
        vadd(pDotB,   pP + 64U, pP + 96U, 1, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        vadd(pDotOut, pDotA,    pDotB,    1, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        vsub(pSub,    pG0,      pDotOut,  4, 1, 1, 1, 4, 4, 0); PipeBarrier<PIPE_V>();
        vdiv(pG1,     pSub,     pSumPtr - 8U, 4, 4, 1, 10, 1, 4, 0); PipeBarrier<PIPE_V>();

        pNormPtr -= 2U * kSoaStepF;
        pSumPtr  -= 16U;
    }

    // Final Step 0 epilogue (pG1 -> pG0)
    vmul(pP, pG1, pSoaNorm, 4, 1, 1, 1, 4, 4, 4); PipeBarrier<PIPE_V>();
    vadd(pDotA,   pP,       pP + 32U, 1, 1, 1, 1, 8, 8, 8);
    vadd(pDotB,   pP + 64U, pP + 96U, 1, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
    vadd(pDotOut, pDotA,    pDotB,    1, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
    vsub(pSub,    pG1,      pDotOut,  4, 1, 1, 1, 4, 4, 0); PipeBarrier<PIPE_V>();
    vmul(pG0,     pSub,     pSoaNorm, 4, 1, 1, 1, 4, 4, 4); PipeBarrier<PIPE_V>();

    VnchwN4P8Inl<2U>(3072ULL, 0ULL, 1U, 0U, 0U);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(gmGradIn + goOff, pRawG, 0, 1, matBlks, 0, 0);
}

} // namespace NsMhcSinkhornGrad

#endif // MSG_N4_FAST_H
