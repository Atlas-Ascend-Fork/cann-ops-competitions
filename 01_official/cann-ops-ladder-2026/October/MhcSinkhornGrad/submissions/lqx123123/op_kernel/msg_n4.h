#ifndef MSG_N4_H
#define MSG_N4_H

#include "msg_common.h"

namespace NsMhcSinkhornGrad {

// Fast 1D float load without CANN TMP_UB_OFFSET isPad=true penalty (caller guarantees safe tail lanes)
__aicore__ inline void Load1DF32NoPad(
    LocalTensor<float>& dst, const GlobalTensor<float>& src, uint32_t count, bool aligned32B)
{
    if (aligned32B && ((count & 7U) == 0U)) {
        DataCopy(dst, src, count);
    } else {
        DataCopyExtParams cp{};
        cp.blockCount = 1U;
        cp.blockLen = count * 4U;
        cp.srcStride = 0U;
        cp.dstStride = 0U;
        cp.rsv = 0U;
        DataCopyPadExtParams<float> pp{};
        pp.isPad = false;
        pp.leftPadding = 0U;
        pp.rightPadding = 0U;
        pp.paddingValue = 0.0f;
        DataCopyPad(dst, src, cp, pp);
    }
}

__aicore__ inline void IssueLoadN4StepNoPad(
    LocalTensor<float>& ubNormSlot, LocalTensor<float>& ubSumSlot,
    const GlobalTensor<float>& gmNorm, const GlobalTensor<float>& gmSum,
    uint32_t stepK, uint32_t tOff, uint32_t curC, uint32_t tDim)
{
    const uint64_t baseSample = static_cast<uint64_t>(stepK) * static_cast<uint64_t>(tDim) +
                                static_cast<uint64_t>(tOff);
    DataCopy(ubNormSlot, gmNorm[baseSample * 16ULL], curC * 16U);
    if (stepK > 0U) {
        const uint64_t sumOff = baseSample * 4ULL;
        const uint32_t sumCnt = curC * 4U;
        Load1DF32NoPad(ubSumSlot, gmSum[sumOff], sumCnt, ((sumOff & 7ULL) == 0ULL) && ((sumCnt & 7U) == 0U));
    }
}

__aicore__ inline void IssueLoadN4Step(LocalTensor<float>& ubNormSlot, LocalTensor<float>& ubSumSlot,
                                       const GlobalTensor<float>& gmNorm, const GlobalTensor<float>& gmSum,
                                       uint32_t stepK, uint32_t tOff, uint32_t curC, uint32_t tDim)
{
    const uint64_t baseSample = static_cast<uint64_t>(stepK) * static_cast<uint64_t>(tDim) +
                                static_cast<uint64_t>(tOff);
    DataCopy(ubNormSlot, gmNorm[baseSample * 16ULL], curC * 16U);
    if (stepK > 0U) {
        const uint64_t sumOff = baseSample * 4ULL;
        const uint32_t sumCnt = curC * 4U;
        Load1DF32(ubSumSlot, gmSum[sumOff], sumCnt, ((sumOff & 7ULL) == 0ULL) && ((sumCnt & 7U) == 0U), 1.0f);
    }
}

__aicore__ inline void IssueDenomStage1Fast(LocalTensor<float>& ubInvS,
                                            LocalTensor<uint16_t>& ubSHiU16,
                                            const LocalTensor<float>& ubS,
                                            const LocalTensor<uint16_t>& ubSU16,
                                            const LocalTensor<float>& ubOnes64,
                                            const LocalTensor<uint16_t>& ubMaskHiU16,
                                            uint8_t reps64)
{
    const BinaryRepeatParams rpOnesBrc{1U, 0U, 1U, 8U, 0U, 8U};
    const BinaryRepeatParams rpMask{1U, 1U, 1U, 8U, 8U, 0U};
    Div<float, false>(ubInvS, ubOnes64, ubS, 64ULL, reps64, rpOnesBrc);
    And<uint16_t, false>(ubSHiU16, ubSU16, ubMaskHiU16, 128ULL, reps64, rpMask);
}

template <bool TRANSPOSED>
__aicore__ inline void VnchwMatFwdN4Pre(uint64_t dstBase, uint64_t srcBase, uint64_t planeBytes,
                                        const TransDataTo5HDParams& tp)
{
    {
        uint64_t dstList[16];
        uint64_t srcList[16];
        #pragma clang loop unroll(full)
        for (uint32_t n = 0U; n < 16U; ++n) {
            srcList[n] = srcBase + static_cast<uint64_t>(n) * 64ULL;
        }
        #pragma clang loop unroll(full)
        for (uint32_t c = 0U; c < 8U; ++c) {
            const uint32_t pl = TRANSPOSED ? (((c & 3U) << 2U) | (c >> 2U)) : c;
            const uint64_t cOff = dstBase + static_cast<uint64_t>(pl) * planeBytes;
            dstList[2U * c] = cOff;
            dstList[2U * c + 1U] = cOff + 32ULL;
        }
        TransDataTo5HD<float>(dstList, srcList, tp);
    }
    {
        uint64_t dstList[16];
        uint64_t srcList[16];
        #pragma clang loop unroll(full)
        for (uint32_t n = 0U; n < 16U; ++n) {
            srcList[n] = srcBase + 32ULL + static_cast<uint64_t>(n) * 64ULL;
        }
        #pragma clang loop unroll(full)
        for (uint32_t c = 0U; c < 8U; ++c) {
            const uint32_t k = 8U + c;
            const uint32_t pl = TRANSPOSED ? (((k & 3U) << 2U) | (k >> 2U)) : k;
            const uint64_t cOff = dstBase + static_cast<uint64_t>(pl) * planeBytes;
            dstList[2U * c] = cOff;
            dstList[2U * c + 1U] = cOff + 32ULL;
        }
        TransDataTo5HD<float>(dstList, srcList, tp);
    }
}

template <bool TRANSPOSED>
__aicore__ inline void VnchwMatBwdN4Pre(uint64_t dstBase, uint64_t srcBase, uint64_t planeBytes,
                                        const TransDataTo5HDParams& tp)
{
    {
        uint64_t dstList[16];
        uint64_t srcList[16];
        #pragma clang loop unroll(full)
        for (uint32_t c = 0U; c < 8U; ++c) {
            const uint32_t pl = TRANSPOSED ? (((c & 3U) << 2U) | (c >> 2U)) : c;
            const uint64_t cOff = srcBase + static_cast<uint64_t>(pl) * planeBytes;
            srcList[c] = cOff;
            srcList[c + 8U] = cOff + 32ULL;
            dstList[2U * c] = dstBase + static_cast<uint64_t>(c) * 64ULL;
            dstList[2U * c + 1U] = dstBase + static_cast<uint64_t>(c + 8U) * 64ULL;
        }
        TransDataTo5HD<float>(dstList, srcList, tp);
    }
    {
        uint64_t dstList[16];
        uint64_t srcList[16];
        #pragma clang loop unroll(full)
        for (uint32_t c = 0U; c < 8U; ++c) {
            const uint32_t k = 8U + c;
            const uint32_t pl = TRANSPOSED ? (((k & 3U) << 2U) | (k >> 2U)) : k;
            const uint64_t cOff = srcBase + static_cast<uint64_t>(pl) * planeBytes;
            srcList[c] = cOff;
            srcList[c + 8U] = cOff + 32ULL;
            dstList[2U * c] = dstBase + 32ULL + static_cast<uint64_t>(c) * 64ULL;
            dstList[2U * c + 1U] = dstBase + 32ULL + static_cast<uint64_t>(c + 8U) * 64ULL;
        }
        TransDataTo5HD<float>(dstList, srcList, tp);
    }
}

__aicore__ inline void ExtractSumN4GatherMask(LocalTensor<float>& ubSum,
                                              const LocalTensor<float>& curRawSum,
                                              uint32_t planeP,
                                              uint32_t activePad16)
{
    const uint16_t repsS = static_cast<uint16_t>(activePad16 >> 4U);
    uint64_t rsvdCnt = 0ULL;
    const GatherMaskParams gm{1U, repsS, 8U, 0U};
    GatherMask(ubSum[0U],          curRawSum, static_cast<uint8_t>(3U), false, 0U, gm, rsvdCnt);
    GatherMask(ubSum[planeP],      curRawSum, static_cast<uint8_t>(4U), false, 0U, gm, rsvdCnt);
    GatherMask(ubSum[2U * planeP], curRawSum, static_cast<uint8_t>(5U), false, 0U, gm, rsvdCnt);
    GatherMask(ubSum[3U * planeP], curRawSum, static_cast<uint8_t>(6U), false, 0U, gm, rsvdCnt);
    SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
}

// ============================================================================
// MODE 1: N = 4 Small-Tile Engine (coreBase <= 16)
//   - Sub-path 1A-SingleReg (tCount <= 4): Single-256B-Register SIMD Engine (0 V_S / minimal I-Cache)
//   - Sub-path 1A-SoA16 (curC <= 16, K <= 24): [4, 4, 16] Packed SoA + Batch Vnchw Norm Preload
//   - Sub-path 1B (noinline cold): Streaming Double-Buffered 4-term Dekker4 + SelectSafe
// ============================================================================
constexpr uint32_t N4S_CMAX            = 16U;
constexpr uint32_t N4S_MAX_BURST_K     = 24U;

// Streaming fallback UB offsets
constexpr uint32_t N4F_OFF_G           = 0U;      // EVEN, Bank 0
constexpr uint32_t N4F_OFF_NORM0       = 1280U;   // ODD,  Bank 40
constexpr uint32_t N4F_OFF_NORM1       = 2816U;   // ODD,  Bank 40
constexpr uint32_t N4F_OFF_Q0          = 4352U;   // ODD,  Bank 40
constexpr uint32_t N4F_OFF_QHI         = 5632U;   // EVEN, Bank 32
constexpr uint32_t N4F_OFF_QLO         = 7680U;   // EVEN, Bank 0
constexpr uint32_t N4F_OFF_T1          = 9472U;   // ODD,  Bank 8
constexpr uint32_t N4F_OFF_T2          = 11520U;  // ODD,  Bank 24
constexpr uint32_t N4F_OFF_M1          = 13312U;  // EVEN, Bank 32
constexpr uint32_t N4F_OFF_IDX_COL     = 14848U;
constexpr uint32_t N4F_OFF_IDX_ROW     = 15872U;
constexpr uint32_t N4F_OFF_SUM0        = 16896U;
constexpr uint32_t N4F_OFF_SUM1        = 17408U;
constexpr uint32_t N4F_OFF_MASKS       = 17920U;
constexpr uint32_t N4F_OFF_MASKR       = 18432U;
constexpr uint32_t N4F_OFF_ONES        = 18688U;
constexpr uint32_t N4F_OFF_SEL0        = 19200U;
constexpr uint32_t N4F_OFF_SEL1        = 20224U;
constexpr uint32_t N4F_OFF_INV_FLAT0   = 21248U;
constexpr uint32_t N4F_OFF_SHI_FLAT0   = 23296U;
constexpr uint32_t N4F_OFF_SLO_FLAT0   = 25344U;

// 16-sample Packed SoA [4, 4, 16] UB offsets (strictly EVEN/ODD parity-isolated, max = 123136B << 187424B)
constexpr uint32_t S16_OFF_G           = 0U;       // 1024B, M=0   (EVEN, Bank 0)
constexpr uint32_t S16_OFF_QHI         = 1024U;    // 1024B, M=4   (EVEN, Bank 32)
constexpr uint32_t S16_OFF_QLO         = 2048U;    // 1024B, M=8   (EVEN, Bank 16)
constexpr uint32_t S16_OFF_Q0          = 3328U;    // 1024B, M=13  (ODD,  Bank 8)
constexpr uint32_t S16_OFF_T1          = 4352U;    // 1024B, M=17  (ODD,  Bank 40)
constexpr uint32_t S16_OFF_T2          = 5376U;    // 1024B, M=21  (ODD,  Bank 24)
constexpr uint32_t S16_OFF_SUM         = 6400U;    // 256B,  M=25  (ODD,  Bank 8)
constexpr uint32_t S16_OFF_DOTA        = 6912U;    // 256B,  M=27  (ODD,  Bank 24)
constexpr uint32_t S16_OFF_DOTB        = 7424U;    // 256B,  M=29  (ODD,  Bank 40)
constexpr uint32_t S16_OFF_INV0        = 7936U;    // 256B,  M=31  (ODD,  Bank 8)
constexpr uint32_t S16_OFF_INV1        = 8448U;    // 256B,  M=33  (ODD,  Bank 24)
constexpr uint32_t S16_OFF_SHI0        = 8704U;    // 256B,  M=34  (EVEN, Bank 32)
constexpr uint32_t S16_OFF_SHI1        = 9216U;    // 256B,  M=36  (EVEN, Bank 0)
constexpr uint32_t S16_OFF_ONES        = 9728U;    // 256B,  M=38  (EVEN, Bank 16)
constexpr uint32_t S16_OFF_MASKE       = 10240U;   // 256B,  M=40  (EVEN, Bank 32)
constexpr uint32_t S16_OFF_MASKO       = 10496U;   // 256B,  M=41  (ODD,  Bank 40)
constexpr uint32_t S16_OFF_RAWG        = 10752U;   // 1024B, M=42  (EVEN) -> 11776
constexpr uint32_t S16_OFF_SEL0        = 11776U;   // 256B               -> 12032
constexpr uint32_t S16_OFF_RAWSUM_ALL  = 12288U;   // 48*256B  = 12288B  -> 24576
constexpr uint32_t S16_OFF_RAWNORM_ALL = 24576U;   // 48*1024B = 49152B  -> 73728
constexpr uint32_t S16_OFF_SOANORM_ALL = 73984U;   // M=289 (ODD!): 48*1024B = 49152B -> 123136
constexpr uint32_t S16_OFF_IDX_COL     = 123136U;  // 256B -> 123392
constexpr uint32_t S16_OFF_IDX_ROW     = 123392U;  // 256B -> 123648
constexpr uint32_t S16_OFF_MASKR       = 123648U;  // 256B -> 123904 (<< 187424!)

__aicore__ inline void BuildTablesN4SingleReg(LocalTensor<uint32_t>& ubIdxColBrc,
                                              LocalTensor<uint32_t>& ubIdxRowBrc,
                                              uint32_t initS)
{
    LocalTensor<uint64_t> idxC64 = ubIdxColBrc.ReinterpretCast<uint64_t>();
    LocalTensor<uint64_t> idxR64 = ubIdxRowBrc.ReinterpretCast<uint64_t>();
    #pragma clang loop unroll(disable)
    for (uint32_t s = 0U; s < initS; ++s) {
        const uint64_t bOff = static_cast<uint64_t>(s) * 16ULL;
        const uint64_t cPair0 = ((4ULL + bOff) << 32U) | (0ULL + bOff);
        const uint64_t cPair1 = ((12ULL + bOff) << 32U) | (8ULL + bOff);
        #pragma clang loop unroll(full)
        for (uint32_t r = 0U; r < 4U; ++r) {
            const uint64_t rVal = static_cast<uint64_t>(r) * 4ULL + bOff;
            const uint64_t rPair = (rVal << 32U) | rVal;
            idxC64.SetValue(s * 8U + r * 2U, cPair0);
            idxC64.SetValue(s * 8U + r * 2U + 1U, cPair1);
            idxR64.SetValue(s * 8U + r * 2U, rPair);
            idxR64.SetValue(s * 8U + r * 2U + 1U, rPair);
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID3);
    WaitFlag<HardEvent::S_V>(EVENT_ID3);
}

__aicore__ inline void BuildTablesN4Compact(LocalTensor<uint32_t>& ubIdxColBrc,
                                            LocalTensor<uint32_t>& ubIdxRowBrc,
                                            uint32_t maxPadC)
{
    BuildTablesN4SingleReg(ubIdxColBrc, ubIdxRowBrc, (maxPadC < 4U) ? maxPadC : 4U);
    if (maxPadC > 4U) {
        LocalTensor<int32_t> idxC = ubIdxColBrc.ReinterpretCast<int32_t>();
        LocalTensor<int32_t> idxR = ubIdxRowBrc.ReinterpretCast<int32_t>();
        const uint32_t take1 = ((maxPadC - 4U) < 4U) ? (maxPadC - 4U) : 4U;
        Adds<int32_t>(idxC[64U], idxC, 64, static_cast<int32_t>(take1 * 16U));
        Adds<int32_t>(idxR[64U], idxR, 64, static_cast<int32_t>(take1 * 16U));
        if (maxPadC > 8U) {
            PipeBarrier<PIPE_V>();
            const uint32_t take2 = maxPadC - 8U;
            Adds<int32_t>(idxC[128U], idxC, 128, static_cast<int32_t>(take2 * 16U));
            Adds<int32_t>(idxR[128U], idxR, 128, static_cast<int32_t>(take2 * 16U));
        }
    }
}

__aicore__ inline void ReduceRowN4AtenExact(LocalTensor<float>& ubDotEven,
                                            LocalTensor<float>& ubP,
                                            LocalTensor<float>& ubScratchEven,
                                            LocalTensor<float>& ubScratchOddA,
                                            LocalTensor<float>& ubScratchOddB,
                                            uint32_t padC)
{
    const uint16_t repsR = static_cast<uint16_t>(padC >> 2U);
    uint64_t rsvdCnt = 0ULL;
    const GatherMaskParams gm{1U, repsR, 8U, 0U};
    const BinaryRepeatParams rp8{1U, 1U, 1U, 8U, 8U, 8U};

    LocalTensor<float> u0 = ubScratchEven[0U];
    LocalTensor<float> u1 = ubScratchOddA[0U];
    LocalTensor<float> u2 = ubScratchEven[64U];
    LocalTensor<float> u3 = ubScratchEven[128U];
    GatherMask(u0, ubP, static_cast<uint8_t>(3U), false, 0U, gm, rsvdCnt);
    GatherMask(u1, ubP, static_cast<uint8_t>(4U), false, 0U, gm, rsvdCnt);
    GatherMask(u2, ubP, static_cast<uint8_t>(5U), false, 0U, gm, rsvdCnt);
    GatherMask(u3, ubP, static_cast<uint8_t>(6U), false, 0U, gm, rsvdCnt);
    SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
    PipeBarrier<PIPE_V>();

    Add<float, false>(ubScratchOddB, u0, u1, 64ULL, 1U, rp8);
    PipeBarrier<PIPE_V>();
    Add<float, false>(ubScratchOddA, ubScratchOddB, u2, 64ULL, 1U, rp8);
    PipeBarrier<PIPE_V>();
    Add<float, false>(ubDotEven, ubScratchOddA, u3, 64ULL, 1U, rp8);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void ReduceColN4AtenExact(LocalTensor<float>& ubDotEven,
                                            LocalTensor<float>& ubP,
                                            LocalTensor<float>& ubScratchEven,
                                            LocalTensor<float>& ubScratchOddA,
                                            LocalTensor<float>& ubScratchOddB,
                                            const LocalTensor<uint32_t>& maskR0,
                                            const LocalTensor<uint32_t>& maskR1,
                                            const LocalTensor<uint32_t>& maskR2,
                                            const LocalTensor<uint32_t>& maskR3,
                                            uint32_t padC)
{
    const uint16_t repsR = static_cast<uint16_t>(padC >> 2U);
    uint64_t rsvdCnt = 0ULL;
    const GatherMaskParams gm{1U, repsR, 8U, 0U};
    const BinaryRepeatParams rp8{1U, 1U, 1U, 8U, 8U, 8U};

    LocalTensor<float> u0 = ubScratchEven[0U];
    LocalTensor<float> u1 = ubScratchOddA[0U];
    LocalTensor<float> u2 = ubScratchEven[64U];
    LocalTensor<float> u3 = ubScratchEven[128U];
    GatherMask(u0, ubP, maskR0, false, 0U, gm, rsvdCnt);
    GatherMask(u1, ubP, maskR1, false, 0U, gm, rsvdCnt);
    GatherMask(u2, ubP, maskR2, false, 0U, gm, rsvdCnt);
    GatherMask(u3, ubP, maskR3, false, 0U, gm, rsvdCnt);
    SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
    PipeBarrier<PIPE_V>();

    Add<float, false>(ubScratchOddB, u0, u1, 64ULL, 1U, rp8);
    PipeBarrier<PIPE_V>();
    Add<float, false>(ubScratchOddA, ubScratchOddB, u2, 64ULL, 1U, rp8);
    PipeBarrier<PIPE_V>();
    Add<float, false>(ubDotEven, ubScratchOddA, u3, 64ULL, 1U, rp8);
    PipeBarrier<PIPE_V>();
}

// Cold streaming double-buffered fallback (numIters > 24, multi-tile, huge stride, or non-finite MODE 2)
static __attribute__((noinline)) __aicore__ void RunN4SmallStreamingFallback(
    GM_ADDR gradOutput, GM_ADDR normOut, GM_ADDR sumOut, GM_ADDR gradInput,
    uint32_t tDim, uint32_t numIters, uint32_t tStart, uint32_t tCount, uint32_t tileSamples)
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

    LocalTensor<float> ubG(TPosition::VECCALC, N4F_OFF_G, 320U);
    LocalTensor<float> ubNorm0(TPosition::VECCALC, N4F_OFF_NORM0, 320U);
    LocalTensor<float> ubNorm1(TPosition::VECCALC, N4F_OFF_NORM1, 320U);
    LocalTensor<float> ubQ0(TPosition::VECCALC, N4F_OFF_Q0, 320U);
    LocalTensor<float> ubQHi(TPosition::VECCALC, N4F_OFF_QHI, 320U);
    LocalTensor<float> ubQLo(TPosition::VECCALC, N4F_OFF_QLO, 384U);
    LocalTensor<float> ubT1(TPosition::VECCALC, N4F_OFF_T1, 384U);
    LocalTensor<float> ubT2(TPosition::VECCALC, N4F_OFF_T2, 384U);
    LocalTensor<float> ubM1(TPosition::VECCALC, N4F_OFF_M1, 384U);
    LocalTensor<uint32_t> ubIdxColBrc(TPosition::VECCALC, N4F_OFF_IDX_COL, 256U);
    LocalTensor<uint32_t> ubIdxRowBrc(TPosition::VECCALC, N4F_OFF_IDX_ROW, 256U);
    LocalTensor<float> ubSum0(TPosition::VECCALC, N4F_OFF_SUM0, 128U);
    LocalTensor<float> ubSum1(TPosition::VECCALC, N4F_OFF_SUM1, 128U);
    LocalTensor<float> ubOnes64(TPosition::VECCALC, N4F_OFF_ONES, 64U);
    LocalTensor<uint32_t> ubMasksU32(TPosition::VECCALC, N4F_OFF_MASKS, 128U);
    LocalTensor<uint32_t> ubMaskRU32(TPosition::VECCALC, N4F_OFF_MASKR, 64U);
    LocalTensor<uint8_t> ubSel0U8(TPosition::VECCALC, N4F_OFF_SEL0, 1024U);
    LocalTensor<uint8_t> ubSel1U8(TPosition::VECCALC, N4F_OFF_SEL1, 1024U);
    LocalTensor<float> ubInvFlat0(TPosition::VECCALC, N4F_OFF_INV_FLAT0, 320U);
    LocalTensor<float> ubSHiFlat0(TPosition::VECCALC, N4F_OFF_SHI_FLAT0, 320U);
    LocalTensor<float> ubSLoFlat0(TPosition::VECCALC, N4F_OFF_SLO_FLAT0, 320U);

    LocalTensor<int32_t> ubMasksI32 = ubMasksU32.ReinterpretCast<int32_t>();
    LocalTensor<uint16_t> ubMaskHiEvenU16 = ubMasksU32[0U].ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> ubMaskHiOddU16 = ubMasksU32[64U].ReinterpretCast<uint16_t>();
    LocalTensor<int32_t> ubMaskRI32 = ubMaskRU32.ReinterpretCast<int32_t>();
    LocalTensor<uint32_t> maskR0 = ubMaskRU32[0U];
    LocalTensor<uint32_t> maskR1 = ubMaskRU32[8U];
    LocalTensor<uint32_t> maskR2 = ubMaskRU32[16U];
    LocalTensor<uint32_t> maskR3 = ubMaskRU32[24U];

    const uint32_t maxC = (tileSamples <= N4S_CMAX) ? tileSamples : N4S_CMAX;
    const uint32_t maxPadC = CeilAlign4(maxC);
    const uint32_t maxSumAl64 = CeilAlign64(maxPadC * 4U);
    const uint32_t totalSteps = 2U * numIters;
    const BinaryRepeatParams rp8{1U, 1U, 1U, 8U, 8U, 8U};

    const uint32_t firstC = (maxC <= tCount) ? maxC : tCount;
    const uint32_t firstPadC = CeilAlign4(firstC);
    DataCopy(ubG, gmGradOut[static_cast<uint64_t>(tStart) * 16ULL], firstC * 16U);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
    IssueLoadN4Step(ubNorm0, ubSum0, gmNorm, gmSum, totalSteps - 1U, tStart, firstC, tDim);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    IssueLoadN4Step(ubNorm1, ubSum1, gmNorm, gmSum, totalSteps - 2U, tStart, firstC, tDim);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

    BuildTablesN4Compact(ubIdxColBrc, ubIdxRowBrc, maxPadC);
    Duplicate<float>(ubOnes64, 1.0f, 64);
    Duplicate<int32_t>(ubMasksI32[0U], -4096, 128);
    Duplicate<int32_t>(ubMaskRI32[0U], static_cast<int32_t>(0x000F000FU), 8);
    Duplicate<int32_t>(ubMaskRI32[8U], static_cast<int32_t>(0x00F000F0U), 8);
    Duplicate<int32_t>(ubMaskRI32[16U], static_cast<int32_t>(0x0F000F00U), 8);
    Duplicate<int32_t>(ubMaskRI32[24U], static_cast<int32_t>(0xF000F000U), 8);
    if (firstC < firstPadC) {
        const uint32_t padTailMat = (firstPadC - firstC) * 16U;
        Duplicate<float>(ubG[firstC * 16U], 0.0f, padTailMat);
        Duplicate<float>(ubNorm0[firstC * 16U], 0.0f, padTailMat);
        Duplicate<float>(ubNorm1[firstC * 16U], 0.0f, padTailMat);
    }
    const uint32_t firstSumAl8 = CeilAlign8(firstC * 4U);
    if (firstSumAl8 < maxSumAl64) {
        Duplicate<float>(ubSum0[firstSumAl8], 1.0f, maxSumAl64 - firstSumAl8);
        Duplicate<float>(ubSum1[firstSumAl8], 1.0f, maxSumAl64 - firstSumAl8);
    }
    SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
    PipeBarrier<PIPE_V>();

    #pragma clang loop unroll(disable)
    for (uint32_t localOff = 0U; localOff < tCount; localOff += maxC) {
        const uint32_t curC = ((localOff + maxC) <= tCount) ? maxC : (tCount - localOff);
        const uint32_t padC = CeilAlign4(curC);
        const uint32_t tOff = tStart + localOff;
        const uint32_t matElems = padC * 16U;
        const uint8_t repsR = static_cast<uint8_t>(padC >> 2U);

        if (localOff > 0U) {
            if (curC < padC) {
                Duplicate<float>(ubG[curC * 16U], 0.0f, (padC - curC) * 16U);
                Duplicate<float>(ubNorm0[curC * 16U], 0.0f, (padC - curC) * 16U);
                Duplicate<float>(ubNorm1[curC * 16U], 0.0f, (padC - curC) * 16U);
                Duplicate<float>(ubSum0[(curC * 4U) & ~7U], 1.0f, maxSumAl64 - ((curC * 4U) & ~7U));
                Duplicate<float>(ubSum1[(curC * 4U) & ~7U], 1.0f, maxSumAl64 - ((curC * 4U) & ~7U));
                SetMaskNorm();
                set_vector_mask(~0ULL, ~0ULL);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
            }
            DataCopy(ubG, gmGradOut[static_cast<uint64_t>(tOff) * 16ULL], curC * 16U);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            IssueLoadN4Step(ubNorm0, ubSum0, gmNorm, gmSum, totalSteps - 1U, tOff, curC, tDim);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            IssueLoadN4Step(ubNorm1, ubSum1, gmNorm, gmSum, totalSteps - 2U, tOff, curC, tDim);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);

        #pragma clang loop unroll(disable)
        for (uint32_t stepIdx = 0U; stepIdx < totalSteps; ++stepIdx) {
            const uint32_t slot = stepIdx & 1U;
            const event_t evt = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
            const uint32_t stepK = totalSteps - 1U - stepIdx;
            const bool isCol = ((stepK & 1U) != 0U);

            LocalTensor<float>& curNorm = (slot == 0U) ? ubNorm0 : ubNorm1;
            LocalTensor<float>& curSum = (slot == 0U) ? ubSum0 : ubSum1;
            LocalTensor<uint32_t>& curIdxBrc = isCol ? ubIdxColBrc : ubIdxRowBrc;

            WaitFlag<HardEvent::MTE2_V>(evt);

            if (stepK > 0U) {
                Mul(ubQ0, ubG, curNorm, 64ULL, repsR, rp8);
                Gather(ubM1, curSum, curIdxBrc, 0U, 64ULL, repsR, 8U);
                set_vector_mask(~0ULL, ~0ULL);
                if (stepIdx + 2U < totalSteps) {
                    SetFlag<HardEvent::V_MTE2>(evt);
                    WaitFlag<HardEvent::V_MTE2>(evt);
                    IssueLoadN4Step(curNorm, curSum, gmNorm, gmSum, stepK - 2U, tOff, curC, tDim);
                    SetFlag<HardEvent::MTE2_V>(evt);
                }
                PipeBarrier<PIPE_V>();

                IssueDenomStage1NoBarrier(ubInvFlat0, ubSHiFlat0, ubM1, ubOnes64, ubMaskHiOddU16, matElems);
                if (isCol) {
                    ReduceColN4AtenExact(ubQLo, ubQ0, ubQHi, ubT1, ubT2, maskR0, maskR1, maskR2, maskR3, padC);
                } else {
                    ReduceRowN4AtenExact(ubQLo, ubQ0, ubQHi, ubT1, ubT2, padC);
                }
                Sub(ubSLoFlat0, ubM1, ubSHiFlat0, 64ULL, repsR, rp8);
                Gather(ubT1, ubQLo, curIdxBrc, 0U, 64ULL, repsR, 8U);
                set_vector_mask(~0ULL, ~0ULL);
                PipeBarrier<PIPE_V>();

                Sub(ubG, ubG, ubT1, 64ULL, repsR, rp8);
                PipeBarrier<PIPE_V>();

                Div(ubQ0, ubG, ubM1, 64ULL, repsR, rp8);
                PipeBarrier<PIPE_V>();
                DekkerDivFlatDualScratch(ubG, ubInvFlat0, ubSHiFlat0, ubSLoFlat0,
                                         ubQ0, ubQHi, ubQLo, ubT1, ubT2,
                                         ubSel0U8, ubSel1U8, ubMaskHiEvenU16, repsR, matElems, true);
            } else {
                Mul(ubQ0, ubG, curNorm, 64ULL, repsR, rp8);
                PipeBarrier<PIPE_V>();
                ReduceRowN4AtenExact(ubQLo, ubQ0, ubQHi, ubT1, ubT2, padC);
                Gather(ubT1, ubQLo, ubIdxRowBrc, 0U, 64ULL, repsR, 8U);
                set_vector_mask(~0ULL, ~0ULL);
                PipeBarrier<PIPE_V>();
                Sub(ubG, ubG, ubT1, 64ULL, repsR, rp8);
                PipeBarrier<PIPE_V>();
                Mul(ubG, ubG, curNorm, 64ULL, repsR, rp8);
                PipeBarrier<PIPE_V>();
            }
        }

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(gmGradIn[static_cast<uint64_t>(tOff) * 16ULL], ubG, curC * 16U);
        if (localOff + maxC < tCount) {
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// Sub-path 1A-SoA16 (5 <= curC <= 16): [4, 4, 16] Packed SoA + MTE2-shadowed Inf check (0 extra barriers in loop!)
static __attribute__((noinline)) __aicore__ void RunN4SmallPackedSoa16(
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

    const uint32_t totalSteps = 2U * numIters;
    const uint8_t divSteps = static_cast<uint8_t>(totalSteps - 1U);
    constexpr uint32_t kRawNormStepFloats = 256U;
    constexpr uint32_t kRawSumStepFloats = 64U;

    LocalTensor<float> ubG(TPosition::VECCALC, S16_OFF_G, 256U);
    LocalTensor<float> ubQHi(TPosition::VECCALC, S16_OFF_QHI, 256U);
    LocalTensor<float> ubQLo(TPosition::VECCALC, S16_OFF_QLO, 256U);
    LocalTensor<float> ubQ0(TPosition::VECCALC, S16_OFF_Q0, 256U);
    LocalTensor<float> ubT1(TPosition::VECCALC, S16_OFF_T1, 256U);
    LocalTensor<float> ubT2(TPosition::VECCALC, S16_OFF_T2, 256U);
    LocalTensor<float> ubSum(TPosition::VECCALC, S16_OFF_SUM, 64U);
    LocalTensor<float> ubDotA(TPosition::VECCALC, S16_OFF_DOTA, 64U);
    LocalTensor<float> ubDotB(TPosition::VECCALC, S16_OFF_DOTB, 64U);
    LocalTensor<float> ubInvS0(TPosition::VECCALC, S16_OFF_INV0, 64U);
    LocalTensor<float> ubInvS1(TPosition::VECCALC, S16_OFF_INV1, 64U);
    LocalTensor<float> ubSHi0(TPosition::VECCALC, S16_OFF_SHI0, 64U);
    LocalTensor<float> ubSHi1(TPosition::VECCALC, S16_OFF_SHI1, 64U);
    LocalTensor<float> ubOnes64(TPosition::VECCALC, S16_OFF_ONES, 64U);
    LocalTensor<int32_t> ubMaskHiEvenI32(TPosition::VECCALC, S16_OFF_MASKE, 64U);
    LocalTensor<int32_t> ubMaskHiOddI32(TPosition::VECCALC, S16_OFF_MASKO, 64U);
    LocalTensor<float> ubRawG(TPosition::VECCALC, S16_OFF_RAWG, 256U);
    LocalTensor<uint8_t> ubSel0U8(TPosition::VECCALC, S16_OFF_SEL0, 32U);
    LocalTensor<float> ubRawSumAll(TPosition::VECCALC, S16_OFF_RAWSUM_ALL, totalSteps * kRawSumStepFloats);
    LocalTensor<float> ubRawNormAll(TPosition::VECCALC, S16_OFF_RAWNORM_ALL, totalSteps * kRawNormStepFloats);
    LocalTensor<float> ubSoaNormAll(TPosition::VECCALC, S16_OFF_SOANORM_ALL, totalSteps * kRawNormStepFloats);

    LocalTensor<uint16_t> ubMaskHiEvenU16 = ubMaskHiEvenI32.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> ubMaskHiOddU16  = ubMaskHiOddI32.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> ubGU16    = ubG.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> ubQHiU16  = ubQHi.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> ubQ0U16   = ubQ0.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> ubSumU16  = ubSum.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> ubSHi0U16 = ubSHi0.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> ubSHi1U16 = ubSHi1.ReinterpretCast<uint16_t>();

    DataCopy(ubRawG, gmGradOut[static_cast<uint64_t>(tStart) * 16ULL], curC * 16U);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);

    const DataCopyParams cpNorm{
        static_cast<uint16_t>(totalSteps),
        static_cast<uint16_t>(curC * 2U),
        static_cast<uint16_t>((tDim - curC) * 2U),
        static_cast<uint16_t>((16U - curC) * 2U)
    };
    DataCopy(ubRawNormAll[0U], gmNorm[static_cast<uint64_t>(tStart) * 16ULL], cpNorm);

    const uint32_t sumCnt = curC * 4U;
    const uint32_t paddedBlocks = (sumCnt + 7U) >> 3U;
    DataCopyExtParams cpSum{};
    cpSum.blockCount = static_cast<uint16_t>(divSteps);
    cpSum.blockLen = sumCnt * 4U;
    cpSum.srcStride = (tDim - curC) * 16U;
    cpSum.dstStride = 8U - paddedBlocks;
    cpSum.rsv = 0U;
    DataCopyPadExtParams<float> ppSum{};
    ppSum.isPad = false;
    ppSum.leftPadding = 0U;
    ppSum.rightPadding = 0U;
    ppSum.paddingValue = 0.0f;
    const uint64_t sumBase1 = (static_cast<uint64_t>(tDim) + static_cast<uint64_t>(tStart)) * 4ULL;
    DataCopyPad(ubRawSumAll[kRawSumStepFloats], gmSum[sumBase1], cpSum, ppSum);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    const BinaryRepeatParams rp8{1U, 1U, 1U, 8U, 8U, 8U};
    const BinaryRepeatParams rpBrc64{1U, 1U, 1U, 8U, 8U, 0U};
    const BinaryRepeatParams rpMask{1U, 1U, 1U, 8U, 8U, 0U};
    const BinaryRepeatParams rpTrans16{1U, 1U, 1U, 8U, 2U, 2U};
    const UnaryRepeatParams rpUnary8{1U, 1U, 8U, 8U};

    const uint8_t repsIter = static_cast<uint8_t>(numIters);
    const uint16_t stepStrideBlks = (repsIter > 1U) ? 64U : 0U;
    const TransDataTo5HDParams tpBatch(false, false, repsIter, stepStrideBlks, stepStrideBlks);
    const uint64_t rawNormBase = reinterpret_cast<uint64_t>(ubRawNormAll.GetPhyAddr());
    const uint64_t soaNormBase = reinterpret_cast<uint64_t>(ubSoaNormAll.GetPhyAddr());

    // Fast Direct-Div path for short iteration depth (K <= 5 -> <= 9 IEEE-754 divisions, < 9 ULPs << 1e-4 rtol):
    //   - Eliminates prologue Abs+Compares+V_S+S_V stall, DekkerHi2 10-op pipeline, and runtime isCol ternaries
    if (numIters <= 5U) {
        const TransDataTo5HDParams tp1(false, false, 1U, 0U, 0U);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
        VnchwMatFwdN4Pre<false>(reinterpret_cast<uint64_t>(ubG.GetPhyAddr()),
                                reinterpret_cast<uint64_t>(ubRawG.GetPhyAddr()), 64ULL, tp1);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        VnchwMatFwdN4Pre<true>(soaNormBase, rawNormBase, 64ULL, tpBatch);
        VnchwMatFwdN4Pre<false>(soaNormBase + 1024ULL, rawNormBase + 1024ULL, 64ULL, tpBatch);
        ExtractSumN4GatherMask(ubSum, ubRawSumAll[(totalSteps - 1U) * kRawSumStepFloats], 16U, 16U);
        PipeBarrier<PIPE_V>();

        __ubuf__ float* pG       = reinterpret_cast<__ubuf__ float*>(ubG.GetPhyAddr());
        __ubuf__ float* pQHi     = reinterpret_cast<__ubuf__ float*>(ubQHi.GetPhyAddr());
        __ubuf__ float* pQLo     = reinterpret_cast<__ubuf__ float*>(ubQLo.GetPhyAddr());
        __ubuf__ float* pQ0      = reinterpret_cast<__ubuf__ float*>(ubQ0.GetPhyAddr());
        __ubuf__ float* pDotA    = reinterpret_cast<__ubuf__ float*>(ubDotA.GetPhyAddr());
        __ubuf__ float* pDotB    = reinterpret_cast<__ubuf__ float*>(ubDotB.GetPhyAddr());
        __ubuf__ float* pSum     = reinterpret_cast<__ubuf__ float*>(ubSum.GetPhyAddr());
        __ubuf__ float* pSoaNorm = reinterpret_cast<__ubuf__ float*>(soaNormBase);

        #pragma clang loop unroll(disable)
        for (int32_t it = static_cast<int32_t>(numIters) - 1; it >= 0; --it) {
            const uint32_t uIt  = static_cast<uint32_t>(it);
            const uint32_t kCol = 2U * uIt + 1U;
            const uint32_t kRow = 2U * uIt;

            // === Col Step (ubG -> ubQHi, exact ATen ((p0+p1)+p2)+p3 + direct IEEE-754 vdiv) ===
            __ubuf__ float* pNCol = pSoaNorm + kCol * kRawNormStepFloats;
            vmul(pQ0,         pG,         pNCol,         1U, 1U, 1U, 1U, 8U, 8U, 8U);
            vmul(pQLo + 64U,  pG + 64U,   pNCol + 64U,   3U, 1U, 1U, 1U, 8U, 8U, 8U);
            PipeBarrier<PIPE_V>();

            vadd(pDotA, pQ0,   pQLo + 64U,  1U, 1U, 1U, 1U, 8U, 8U, 8U);
            PipeBarrier<PIPE_V>();
            vadd(pDotB, pDotA, pQLo + 128U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            PipeBarrier<PIPE_V>();
            vadd(pDotA, pDotB, pQLo + 192U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            PipeBarrier<PIPE_V>();

            vsub(pQLo, pG,   pDotA, 4U, 1U, 1U, 1U, 8U, 8U, 0U);
            PipeBarrier<PIPE_V>();
            vdiv(pQ0,  pQLo, pSum,  4U, 1U, 1U, 1U, 8U, 8U, 0U);
            PipeBarrier<PIPE_V>();

            if (it > 0) {
                ExtractSumN4GatherMask(ubSum, ubRawSumAll[kRow * kRawSumStepFloats], 16U, 16U);
            }
            set_vector_mask(0ULL, 0xFFFFULL);
            vadds(pQHi + 0U,  pQ0 + 0U,   0.0f, 4U, 1U, 1U, 8U, 2U);
            vadds(pQHi + 16U, pQ0 + 64U,  0.0f, 4U, 1U, 1U, 8U, 2U);
            vadds(pQHi + 32U, pQ0 + 128U, 0.0f, 4U, 1U, 1U, 8U, 2U);
            vadds(pQHi + 48U, pQ0 + 192U, 0.0f, 4U, 1U, 1U, 8U, 2U);
            set_vector_mask(~0ULL, ~0ULL);
            PipeBarrier<PIPE_V>();

            if (it == 0) {
                break;
            }

            // === Row Step (ubQHi -> ubG, exact ATen ((p0+p1)+p2)+p3 + direct IEEE-754 vdiv) ===
            __ubuf__ float* pNRow = pSoaNorm + kRow * kRawNormStepFloats;
            vmul(pQ0,         pQHi,         pNRow,         1U, 1U, 1U, 1U, 8U, 8U, 8U);
            vmul(pQLo + 64U,  pQHi + 64U,   pNRow + 64U,   3U, 1U, 1U, 1U, 8U, 8U, 8U);
            PipeBarrier<PIPE_V>();

            vadd(pDotA, pQ0,   pQLo + 64U,  1U, 1U, 1U, 1U, 8U, 8U, 8U);
            PipeBarrier<PIPE_V>();
            vadd(pDotB, pDotA, pQLo + 128U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            PipeBarrier<PIPE_V>();
            vadd(pDotA, pDotB, pQLo + 192U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            PipeBarrier<PIPE_V>();

            vsub(pQLo, pQHi, pDotA, 4U, 1U, 1U, 1U, 8U, 8U, 0U);
            PipeBarrier<PIPE_V>();
            vdiv(pQ0,  pQLo, pSum,  4U, 1U, 1U, 1U, 8U, 8U, 0U);
            PipeBarrier<PIPE_V>();

            ExtractSumN4GatherMask(ubSum, ubRawSumAll[(kRow - 1U) * kRawSumStepFloats], 16U, 16U);
            set_vector_mask(0ULL, 0xFFFFULL);
            vadds(pG + 0U,  pQ0 + 0U,   0.0f, 4U, 1U, 1U, 8U, 2U);
            vadds(pG + 16U, pQ0 + 64U,  0.0f, 4U, 1U, 1U, 8U, 2U);
            vadds(pG + 32U, pQ0 + 128U, 0.0f, 4U, 1U, 1U, 8U, 2U);
            vadds(pG + 48U, pQ0 + 192U, 0.0f, 4U, 1U, 1U, 8U, 2U);
            set_vector_mask(~0ULL, ~0ULL);
            PipeBarrier<PIPE_V>();
        }

        // Peeled Final Softmax Backward (stepK == 0)
        vmul(pQ0,         pQHi,         pSoaNorm,         1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vmul(pQLo + 64U,  pQHi + 64U,   pSoaNorm + 64U,   3U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();

        vadd(pDotA, pQ0,   pQLo + 64U,  1U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();
        vadd(pDotB, pDotA, pQLo + 128U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();
        vadd(pDotA, pDotB, pQLo + 192U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();

        vsub(pQLo, pQHi, pDotA,    4U, 1U, 1U, 1U, 8U, 8U, 0U);
        PipeBarrier<PIPE_V>();
        vmul(pQHi, pQLo, pSoaNorm, 4U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();

        VnchwMatBwdN4Pre<true>(reinterpret_cast<uint64_t>(ubRawG.GetPhyAddr()),
                               reinterpret_cast<uint64_t>(ubQHi.GetPhyAddr()), 64ULL, tp1);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(gmGradIn[static_cast<uint64_t>(tStart) * 16ULL], ubRawG, curC * 16U);
        return;
    }

    Duplicate<float>(ubOnes64, 1.0f, 64);
    Duplicate<int32_t>(ubMaskHiEvenI32, -4096, 64);
    Duplicate<int32_t>(ubMaskHiOddI32, -4096, 64);
    Duplicate<int32_t>(ubSel0U8.ReinterpretCast<int32_t>(), -1, 8);
    Duplicate<float>(ubT1, 0.0f, 256);
    SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
    PipeBarrier<PIPE_V>();

    const TransDataTo5HDParams tp1(false, false, 1U, 0U, 0U);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
    VnchwMatFwdN4Pre<false>(reinterpret_cast<uint64_t>(ubG.GetPhyAddr()),
                            reinterpret_cast<uint64_t>(ubRawG.GetPhyAddr()), 64ULL, tp1);
    Abs(ubT1, ubRawG, curC * 16U);
    SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
    PipeBarrier<PIPE_V>();
    Compares(ubSel0U8, ubT1, 1e14f, CMPMODE::LT, 256);
    SetFlag<HardEvent::V_S>(EVENT_ID3);
    WaitFlag<HardEvent::V_S>(EVENT_ID3);
    LocalTensor<uint64_t> selU64 = ubSel0U8.ReinterpretCast<uint64_t>();
    const bool clampInf = ((selU64.GetValue(0U) & selU64.GetValue(1U) &
                            selU64.GetValue(2U) & selU64.GetValue(3U)) != ~0ULL);
    SetFlag<HardEvent::S_V>(EVENT_ID3);
    WaitFlag<HardEvent::S_V>(EVENT_ID3);
    SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    VnchwMatFwdN4Pre<true>(soaNormBase, rawNormBase, 64ULL, tpBatch);
    VnchwMatFwdN4Pre<false>(soaNormBase + 1024ULL, rawNormBase + 1024ULL, 64ULL, tpBatch);
    ExtractSumN4GatherMask(ubSum, ubRawSumAll[(totalSteps - 1U) * kRawSumStepFloats], 16U, 16U);
    PipeBarrier<PIPE_V>();

    IssueDenomStage1Fast(ubInvS0, ubSHi0U16, ubSum, ubSumU16, ubOnes64, ubMaskHiEvenU16, 1U);
    PipeBarrier<PIPE_V>();

    #pragma clang loop unroll(disable)
    for (uint32_t stepIdx = 0U; stepIdx + 1U < totalSteps; ++stepIdx) {
        const uint32_t stepK = totalSteps - 1U - stepIdx;
        const bool isCol = ((stepK & 1U) != 0U);
        const uint32_t nextStepK = stepK - 1U;
        const uint32_t dSlot = stepIdx & 1U;

        LocalTensor<float> curNorm = ubSoaNormAll[stepK * kRawNormStepFloats];
        LocalTensor<float>& ubCurG = isCol ? ubG : ubQHi;
        LocalTensor<uint16_t>& ubCurGU16 = isCol ? ubGU16 : ubQHiU16;
        LocalTensor<float>& ubNextG = isCol ? ubQHi : ubG;
        LocalTensor<float>& curInvS = (dSlot == 0U) ? ubInvS0 : ubInvS1;
        LocalTensor<float>& curSHi = (dSlot == 0U) ? ubSHi0 : ubSHi1;
        LocalTensor<float>& nextInvS = (dSlot == 0U) ? ubInvS1 : ubInvS0;
        LocalTensor<uint16_t>& nextSHiU16 = (dSlot == 0U) ? ubSHi1U16 : ubSHi0U16;

        Mul<float, false>(ubQ0, ubCurG, curNorm, 64ULL, 1U, rp8);
        Mul<float, false>(ubQLo[64U], ubCurG[64U], curNorm[64U], 64ULL, 3U, rp8);
        Sub<float, false>(ubNextG[0U], ubSum, curSHi, 64ULL, 1U, rp8);
        PipeBarrier<PIPE_V>();

        Add<float, false>(ubDotA, ubQ0[0U], ubQLo[64U], 64ULL, 1U, rp8);
        PipeBarrier<PIPE_V>();
        Add<float, false>(ubDotB, ubDotA, ubQLo[128U], 64ULL, 1U, rp8);
        PipeBarrier<PIPE_V>();
        Add<float, false>(ubDotA, ubDotB, ubQLo[192U], 64ULL, 1U, rp8);
        PipeBarrier<PIPE_V>();

        Sub<float, false>(ubQLo, ubCurG, ubDotA, 64ULL, 4U, rpBrc64);
        PipeBarrier<PIPE_V>();

        Mul<float, false>(ubCurG, ubQLo, curInvS, 64ULL, 4U, rpBrc64);
        PipeBarrier<PIPE_V>();

        And<uint16_t, false>(ubQ0U16, ubCurGU16, ubMaskHiOddU16, 128ULL, 4U, rpMask);
        PipeBarrier<PIPE_V>();

        if (__builtin_expect(clampInf, 0)) {
            Mins<float, false>(ubT1, ubQ0, 0x1.0p120f, 64ULL, 4U, rpUnary8);
            PipeBarrier<PIPE_V>();
            Maxs<float, false>(ubQ0, ubT1, -0x1.0p120f, 64ULL, 4U, rpUnary8);
            PipeBarrier<PIPE_V>();
        }

        Mul<float, false>(ubT2, ubQ0, curSHi, 64ULL, 4U, rpBrc64);
        Mul<float, false>(ubT1, ubQ0, ubNextG[0U], 64ULL, 4U, rpBrc64);
        PipeBarrier<PIPE_V>();

        Sub<float, false>(ubCurG, ubQLo, ubT2, 64ULL, 4U, rp8);
        PipeBarrier<PIPE_V>();

        Sub<float, false>(ubQLo, ubCurG, ubT1, 64ULL, 4U, rp8);
        if (nextStepK > 0U) {
            ExtractSumN4GatherMask(ubSum, ubRawSumAll[nextStepK * kRawSumStepFloats], 16U, 16U);
        }
        PipeBarrier<PIPE_V>();

        if (nextStepK > 0U) {
            IssueDenomStage1Fast(nextInvS, nextSHiU16, ubSum, ubSumU16, ubOnes64, ubMaskHiEvenU16, 1U);
        }
        Mul<float, false>(ubCurG, ubQLo, curInvS, 64ULL, 4U, rpBrc64);
        PipeBarrier<PIPE_V>();

        Add<float, true>(ubNextG[0U],   ubQ0[0U],   ubCurG[0U],   16ULL, 4U, rpTrans16);
        Add<float, false>(ubNextG[16U], ubQ0[64U],  ubCurG[64U],  16ULL, 4U, rpTrans16);
        Add<float, false>(ubNextG[32U], ubQ0[128U], ubCurG[128U], 16ULL, 4U, rpTrans16);
        Add<float, false>(ubNextG[48U], ubQ0[192U], ubCurG[192U], 16ULL, 4U, rpTrans16);
        set_vector_mask(~0ULL, ~0ULL);
        PipeBarrier<PIPE_V>();
    }

    // Final softmax backward step (stepK == 0: ubQHi & ubSoaNormAll[0] already transposed!)
    LocalTensor<float> normZero = ubSoaNormAll[0U];
    Mul<float, false>(ubQ0, ubQHi, normZero, 64ULL, 1U, rp8);
    Mul<float, false>(ubQLo[64U], ubQHi[64U], normZero[64U], 64ULL, 3U, rp8);
    PipeBarrier<PIPE_V>();

    Add<float, false>(ubDotA, ubQ0[0U], ubQLo[64U], 64ULL, 1U, rp8);
    PipeBarrier<PIPE_V>();
    Add<float, false>(ubDotB, ubDotA, ubQLo[128U], 64ULL, 1U, rp8);
    PipeBarrier<PIPE_V>();
    Add<float, false>(ubDotA, ubDotB, ubQLo[192U], 64ULL, 1U, rp8);
    PipeBarrier<PIPE_V>();

    Sub<float, false>(ubQLo, ubQHi, ubDotA, 64ULL, 4U, rpBrc64);
    PipeBarrier<PIPE_V>();

    Mul<float, false>(ubQHi, ubQLo, normZero, 64ULL, 4U, rp8);
    PipeBarrier<PIPE_V>();

    VnchwMatBwdN4Pre<true>(reinterpret_cast<uint64_t>(ubRawG.GetPhyAddr()),
                           reinterpret_cast<uint64_t>(ubQHi.GetPhyAddr()), 64ULL, tp1);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(gmGradIn[static_cast<uint64_t>(tStart) * 16ULL], ubRawG, curC * 16U);
}

// Sub-path 1A-SingleReg-Dekker (tCount <= 4, 6 <= numIters <= 24): cold noinline so entry _1 stays < 1.2 KiB
static __attribute__((noinline)) __aicore__ void RunN4SmallReg4Dekker(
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

    const uint32_t totalSteps = 2U * numIters;
    const uint8_t divSteps = static_cast<uint8_t>(totalSteps - 1U);
    constexpr uint32_t kNorm4Step = 128U;  // 512B stride preserves ODD slice parity at every step
    constexpr uint32_t kRawSumStepFloats = 64U;

    LocalTensor<float> ubG(TPosition::VECCALC, S16_OFF_G, 64U);
    LocalTensor<float> ubQHi(TPosition::VECCALC, S16_OFF_QHI, 256U);
    LocalTensor<float> ubQLo(TPosition::VECCALC, S16_OFF_QLO, 64U);
    LocalTensor<float> ubQ0(TPosition::VECCALC, S16_OFF_Q0, 64U);
    LocalTensor<float> ubT1(TPosition::VECCALC, S16_OFF_T1, 64U);
    LocalTensor<float> ubT2(TPosition::VECCALC, S16_OFF_T2, 64U);
    LocalTensor<float> ubDotA(TPosition::VECCALC, S16_OFF_DOTA, 64U);
    LocalTensor<float> ubDotB(TPosition::VECCALC, S16_OFF_DOTB, 64U);
    LocalTensor<float> ubInvS0(TPosition::VECCALC, S16_OFF_INV0, 64U);
    LocalTensor<float> ubInvS1(TPosition::VECCALC, S16_OFF_INV1, 64U);
    LocalTensor<float> ubSHi0(TPosition::VECCALC, S16_OFF_SHI0, 64U);
    LocalTensor<float> ubSHi1(TPosition::VECCALC, S16_OFF_SHI1, 64U);
    LocalTensor<float> ubOnes64(TPosition::VECCALC, S16_OFF_ONES, 64U);
    LocalTensor<int32_t> ubMaskHiEvenI32(TPosition::VECCALC, S16_OFF_MASKE, 64U);
    LocalTensor<int32_t> ubMaskHiOddI32(TPosition::VECCALC, S16_OFF_MASKO, 64U);
    LocalTensor<float> ubRawG(TPosition::VECCALC, S16_OFF_RAWG, 64U);
    LocalTensor<float> ubRawSumAll(TPosition::VECCALC, S16_OFF_RAWSUM_ALL, totalSteps * kRawSumStepFloats);
    LocalTensor<float> ubSoaNormAll(TPosition::VECCALC, S16_OFF_SOANORM_ALL, totalSteps * kNorm4Step);
    LocalTensor<uint32_t> ubIdxColBrc(TPosition::VECCALC, S16_OFF_IDX_COL, 64U);
    LocalTensor<uint32_t> ubIdxRowBrc(TPosition::VECCALC, S16_OFF_IDX_ROW, 64U);
    LocalTensor<uint32_t> ubMaskRU32(TPosition::VECCALC, S16_OFF_MASKR, 32U);

    LocalTensor<uint16_t> ubMaskHiEvenU16 = ubMaskHiEvenI32.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> ubMaskHiOddU16  = ubMaskHiOddI32.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> ubRawGU16 = ubRawG.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> ubQ0U16   = ubQ0.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> ubDotAU16 = ubDotA.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> ubDotBU16 = ubDotB.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> ubSHi0U16 = ubSHi0.ReinterpretCast<uint16_t>();
    LocalTensor<uint16_t> ubSHi1U16 = ubSHi1.ReinterpretCast<uint16_t>();
    LocalTensor<int32_t> ubMaskRI32 = ubMaskRU32.ReinterpretCast<int32_t>();
    LocalTensor<uint32_t> maskR0 = ubMaskRU32[0U];
    LocalTensor<uint32_t> maskR1 = ubMaskRU32[8U];
    LocalTensor<uint32_t> maskR2 = ubMaskRU32[16U];
    LocalTensor<uint32_t> maskR3 = ubMaskRU32[24U];

    DataCopy(ubRawG, gmGradOut[static_cast<uint64_t>(tStart) * 16ULL], curC * 16U);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);

    const DataCopyParams cpNorm{
        static_cast<uint16_t>(totalSteps),
        static_cast<uint16_t>(curC * 2U),
        static_cast<uint16_t>((tDim - curC) * 2U),
        static_cast<uint16_t>((8U - curC) * 2U)
    };
    DataCopy(ubSoaNormAll[0U], gmNorm[static_cast<uint64_t>(tStart) * 16ULL], cpNorm);

    const uint32_t sumCnt = curC * 4U;
    const uint32_t paddedBlocks = (sumCnt + 7U) >> 3U;
    DataCopyExtParams cpSum{};
    cpSum.blockCount = static_cast<uint16_t>(divSteps);
    cpSum.blockLen = sumCnt * 4U;
    cpSum.srcStride = (tDim - curC) * 16U;
    cpSum.dstStride = 8U - paddedBlocks;
    cpSum.rsv = 0U;
    DataCopyPadExtParams<float> ppSum{};
    ppSum.isPad = false;
    ppSum.leftPadding = 0U;
    ppSum.rightPadding = 0U;
    ppSum.paddingValue = 0.0f;
    const uint64_t sumBase1 = (static_cast<uint64_t>(tDim) + static_cast<uint64_t>(tStart)) * 4ULL;
    DataCopyPad(ubRawSumAll[kRawSumStepFloats], gmSum[sumBase1], cpSum, ppSum);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    const BinaryRepeatParams rp8{1U, 1U, 1U, 8U, 8U, 8U};
    const BinaryRepeatParams rpMask{1U, 1U, 1U, 8U, 8U, 0U};
    const UnaryRepeatParams rpUnary8{1U, 1U, 8U, 8U};
    const uint64_t gMask = static_cast<uint64_t>(curC * 16U);

    BuildTablesN4SingleReg(ubIdxColBrc, ubIdxRowBrc, curC);
    Duplicate<float>(ubOnes64, 1.0f, 64);
    Duplicate<int32_t>(ubMaskHiEvenI32, -4096, 64);
    Duplicate<int32_t>(ubMaskHiOddI32, -4096, 64);
    Duplicate<int32_t>(ubMaskRI32[0U], static_cast<int32_t>(0x000F000FU), 8);
    Duplicate<int32_t>(ubMaskRI32[8U], static_cast<int32_t>(0x00F000F0U), 8);
    Duplicate<int32_t>(ubMaskRI32[16U], static_cast<int32_t>(0x0F000F00U), 8);
    Duplicate<int32_t>(ubMaskRI32[24U], static_cast<int32_t>(0xF000F000U), 8);
    SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
    PipeBarrier<PIPE_V>();

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    Gather(ubDotA, ubRawSumAll[(totalSteps - 1U) * kRawSumStepFloats], ubIdxColBrc, 0U, gMask, 1U, 8U);
    set_vector_mask(~0ULL, ~0ULL);
    PipeBarrier<PIPE_V>();
    IssueDenomStage1Fast(ubInvS0, ubSHi0U16, ubDotA, ubDotAU16, ubOnes64, ubMaskHiEvenU16, 1U);
    PipeBarrier<PIPE_V>();

    #pragma clang loop unroll(disable)
    for (uint32_t stepIdx = 0U; stepIdx + 1U < totalSteps; ++stepIdx) {
        const uint32_t stepK = totalSteps - 1U - stepIdx;
        const bool isCol = ((stepK & 1U) != 0U);
        const uint32_t nextStepK = stepK - 1U;
        const uint32_t dSlot = stepIdx & 1U;

        LocalTensor<float> curNorm = ubSoaNormAll[stepK * kNorm4Step];
        LocalTensor<float>& curM = (dSlot == 0U) ? ubDotA : ubDotB;
        LocalTensor<float>& nextM = (dSlot == 0U) ? ubDotB : ubDotA;
        LocalTensor<uint16_t>& nextMU16 = (dSlot == 0U) ? ubDotBU16 : ubDotAU16;
        LocalTensor<float>& curInvS = (dSlot == 0U) ? ubInvS0 : ubInvS1;
        LocalTensor<float>& curSHi = (dSlot == 0U) ? ubSHi0 : ubSHi1;
        LocalTensor<float>& nextInvS = (dSlot == 0U) ? ubInvS1 : ubInvS0;
        LocalTensor<uint16_t>& nextSHiU16 = (dSlot == 0U) ? ubSHi1U16 : ubSHi0U16;

        Mul<float, false>(ubQ0, ubRawG, curNorm, 64ULL, 1U, rp8);
        Sub<float, false>(ubG, curM, curSHi, 64ULL, 1U, rp8);
        PipeBarrier<PIPE_V>();

        if (isCol) {
            ReduceColN4AtenExact(ubQLo, ubQ0, ubQHi, ubT1, ubT2, maskR0, maskR1, maskR2, maskR3, 4U);
        } else {
            ReduceRowN4AtenExact(ubQLo, ubQ0, ubQHi, ubT1, ubT2, 4U);
        }

        Gather(ubT1, ubQLo, isCol ? ubIdxColBrc : ubIdxRowBrc, 0U, gMask, 1U, 8U);
        if (nextStepK > 0U) {
            Gather(nextM, ubRawSumAll[nextStepK * kRawSumStepFloats],
                   (!isCol) ? ubIdxColBrc : ubIdxRowBrc, 0U, gMask, 1U, 8U);
        }
        set_vector_mask(~0ULL, ~0ULL);
        PipeBarrier<PIPE_V>();

        Sub<float, false>(ubQLo, ubRawG, ubT1, 64ULL, 1U, rp8);
        if (nextStepK > 0U) {
            IssueDenomStage1Fast(nextInvS, nextSHiU16, nextM, nextMU16, ubOnes64, ubMaskHiEvenU16, 1U);
        }
        PipeBarrier<PIPE_V>();

        Mul<float, false>(ubRawG, ubQLo, curInvS, 64ULL, 1U, rp8);
        PipeBarrier<PIPE_V>();

        And<uint16_t, false>(ubQ0U16, ubRawGU16, ubMaskHiOddU16, 128ULL, 1U, rpMask);
        PipeBarrier<PIPE_V>();

        Mins<float, false>(ubT1, ubQ0, 0x1.0p120f, 64ULL, 1U, rpUnary8);
        PipeBarrier<PIPE_V>();
        Maxs<float, false>(ubQ0, ubT1, -0x1.0p120f, 64ULL, 1U, rpUnary8);
        PipeBarrier<PIPE_V>();

        Mul<float, false>(ubT2, ubQ0, curSHi, 64ULL, 1U, rp8);
        Mul<float, false>(ubT1, ubQ0, ubG, 64ULL, 1U, rp8);
        PipeBarrier<PIPE_V>();

        Sub<float, false>(ubRawG, ubQLo, ubT2, 64ULL, 1U, rp8);
        PipeBarrier<PIPE_V>();

        Sub<float, false>(ubQLo, ubRawG, ubT1, 64ULL, 1U, rp8);
        PipeBarrier<PIPE_V>();

        Mul<float, false>(ubT1, ubQLo, curInvS, 64ULL, 1U, rp8);
        PipeBarrier<PIPE_V>();

        Add<float, false>(ubRawG, ubQ0, ubT1, 64ULL, 1U, rp8);
        PipeBarrier<PIPE_V>();
    }

    LocalTensor<float> normZero = ubSoaNormAll[0U];
    Mul<float, false>(ubQ0, ubRawG, normZero, 64ULL, 1U, rp8);
    PipeBarrier<PIPE_V>();
    ReduceRowN4AtenExact(ubQLo, ubQ0, ubQHi, ubT1, ubT2, 4U);
    Gather(ubT1, ubQLo, ubIdxRowBrc, 0U, gMask, 1U, 8U);
    set_vector_mask(~0ULL, ~0ULL);
    PipeBarrier<PIPE_V>();
    Sub<float, false>(ubQLo, ubRawG, ubT1, 64ULL, 1U, rp8);
    PipeBarrier<PIPE_V>();
    Mul<float, false>(ubRawG, ubQLo, normZero, 64ULL, 1U, rp8);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(gmGradIn[static_cast<uint64_t>(tStart) * 16ULL], ubRawG, curC * 16U);
}

// Ultra-compact single-scatter P=8 Vnchw helper (1 scatter_vnchwconv_b32 per call, zero LocalTensor!):
//   mode 0 = Fwd normal, mode 1 = Fwd transposed, mode 2 = Bwd transposed
static __attribute__((noinline)) __aicore__ void VnchwN4P8Raw(uint64_t dstBase, uint64_t srcBase,
                                                              uint8_t reps, uint16_t dstRS, uint16_t srcRS,
                                                              uint32_t mode)
{
    uint64_t dstList[16];
    uint64_t srcList[16];
    if (mode == 2U) {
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
        const bool isTrans = (mode != 0U);
        #pragma clang loop unroll(full)
        for (uint32_t n = 0U; n < 8U; ++n) {
            srcList[n]      = srcBase + static_cast<uint64_t>(n) * 64ULL;
            srcList[n + 8U] = srcBase + 32ULL + static_cast<uint64_t>(n) * 64ULL;
        }
        #pragma clang loop unroll(full)
        for (uint32_t c = 0U; c < 8U; ++c) {
            const uint32_t k1  = 8U + c;
            const uint32_t pl0 = isTrans ? (((c & 3U) << 2U) | (c >> 2U)) : c;
            const uint32_t pl1 = isTrans ? (((k1 & 3U) << 2U) | (k1 >> 2U)) : k1;
            dstList[2U * c]      = dstBase + static_cast<uint64_t>(pl0) * 32ULL;
            dstList[2U * c + 1U] = dstBase + static_cast<uint64_t>(pl1) * 32ULL;
        }
    }
    set_va_reg_sb(VA0, dstList); set_va_reg_sb(VA1, dstList + 8);
    set_va_reg_sb(VA2, srcList); set_va_reg_sb(VA3, srcList + 8);
    scatter_vnchwconv_b32(VA0, VA2, reps, dstRS, srcRS);
}

__aicore__ inline void ExtractSumP8Raw(__ubuf__ float* pDstBase, __ubuf__ float* pSrc, uint16_t repsS)
{
    __ubuf__ uint32_t* s = reinterpret_cast<__ubuf__ uint32_t*>(pSrc);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(pDstBase +   0U), s, s, repsS, 1U, 3U, 8U, 0U);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(pDstBase +  80U), s, s, repsS, 1U, 4U, 8U, 0U);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(pDstBase + 160U), s, s, repsS, 1U, 5U, 8U, 0U);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(pDstBase + 240U), s, s, repsS, 1U, 6U, 8U, 0U);
}

static __attribute__((noinline)) __aicore__ void RunN4SmallColdDispatch(
    GM_ADDR gradOutput, GM_ADDR normOut, GM_ADDR sumOut, GM_ADDR gradInput,
    uint32_t tDim, uint32_t numIters, uint32_t tStart, uint32_t tCount, uint32_t tileSamples)
{
    const uint32_t maxC = (tileSamples <= N4S_CMAX) ? tileSamples : N4S_CMAX;
    const uint64_t normRowGapBlocks = static_cast<uint64_t>(tDim - tCount) * 2ULL;
    const uint64_t sumRowGapBytes = static_cast<uint64_t>(tDim - tCount) * 16ULL;
    if ((tCount > maxC) || (numIters > N4S_MAX_BURST_K) ||
        (normRowGapBlocks > 65535ULL) || (sumRowGapBytes > 65535ULL)) {
        RunN4SmallStreamingFallback(gradOutput, normOut, sumOut, gradInput,
                                    tDim, numIters, tStart, tCount, tileSamples);
        return;
    }
    if (tCount > 4U) {
        RunN4SmallPackedSoa16(gradOutput, normOut, sumOut, gradInput,
                              tDim, numIters, tStart, tCount);
    } else {
        RunN4SmallReg4Dekker(gradOutput, normOut, sumOut, gradInput,
                             tDim, numIters, tStart, tCount);
    }
}

__aicore__ inline void RunN4NativeSmallCoreRange(GM_ADDR gradOutput, GM_ADDR normOut, GM_ADDR sumOut, GM_ADDR gradInput,
                                                 uint32_t tDim, uint32_t numIters, uint32_t tStart, uint32_t tCount,
                                                 uint32_t tileSamples)
{
    const uint32_t maxC = (tileSamples <= N4S_CMAX) ? tileSamples : N4S_CMAX;
    const uint64_t normRowGapBlocks = static_cast<uint64_t>(tDim - tCount) * 2ULL;
    const uint64_t sumRowGapBytes = static_cast<uint64_t>(tDim - tCount) * 16ULL;
    if (__builtin_expect((tCount > 8U) || (numIters > 5U) || (tCount > maxC) ||
                         (normRowGapBlocks > 65535ULL) || (sumRowGapBytes > 65535ULL), 0)) {
        RunN4SmallColdDispatch(gradOutput, normOut, sumOut, gradInput,
                               tDim, numIters, tStart, tCount, tileSamples);
        return;
    }

    __gm__ float* gmGradOut = reinterpret_cast<__gm__ float*>(gradOutput);
    __gm__ float* gmNorm    = reinterpret_cast<__gm__ float*>(normOut);
    __gm__ float* gmSum     = reinterpret_cast<__gm__ float*>(sumOut);
    __gm__ float* gmGradIn  = reinterpret_cast<__gm__ float*>(gradInput);

    const uint32_t curC = tCount;
    const uint32_t totalSteps = 2U * numIters;
    const uint32_t lastStep = totalSteps - 1U;
    const uint16_t matBlks = static_cast<uint16_t>(curC * 2U);
    const uint64_t goOff = static_cast<uint64_t>(tStart) * 16ULL;
    constexpr uint32_t kSoaStepF = 384U; // 1536B = 48 banks (pins every norm step to G1: B16..31)

    // Strictly 3-group 48-bank UB layout (total 29,696 B << 187,392 B, zero discard buffer!)
    __ubuf__ float* pG0         = reinterpret_cast<__ubuf__ float*>(0ULL);     // G0: B0..15  (512B)
    __ubuf__ float* pSub        = reinterpret_cast<__ubuf__ float*>(512ULL);   // G1: B16..31 (512B)
    __ubuf__ float* pP          = reinterpret_cast<__ubuf__ float*>(1024ULL);  // G2: B32..47 (512B)
    __ubuf__ float* pG1         = reinterpret_cast<__ubuf__ float*>(1536ULL);  // G0: B0..15  (512B)
    __ubuf__ float* pDotA       = reinterpret_cast<__ubuf__ float*>(2048ULL);  // G1: B16..19 (128B)
    __ubuf__ float* pDotB       = reinterpret_cast<__ubuf__ float*>(2304ULL);  // G1: B24..27 (128B)
    __ubuf__ float* pDotOut     = reinterpret_cast<__ubuf__ float*>(2560ULL);  // G2: B32..35 (128B)
    __ubuf__ float* pRawG       = reinterpret_cast<__ubuf__ float*>(3072ULL);  // G0: B0..15  (512B)
    __ubuf__ float* pSumPlane   = reinterpret_cast<__ubuf__ float*>(5632ULL);  // G2 start: 4 * 80f (stride 10 blks)
    __ubuf__ float* pRawSumAll  = reinterpret_cast<__ubuf__ float*>(7168ULL);  // 10 * 32f (128B/step, steps 1..lastStep)
    __ubuf__ float* pRawNormAll = reinterpret_cast<__ubuf__ float*>(8704ULL);  // 10 * 128f (512B/step)
    __ubuf__ float* pSoaNorm    = reinterpret_cast<__ubuf__ float*>(14336ULL); // G1: B16..31 (10 * 1536B)

    // Cycle-0 Wave 0 (EVENT_ID2): ONLY gradOut + Norm[lastStep] + Sum[lastStep] issued BEFORE InitVecCtrlFast()!
    const uint32_t paddedBlocks = (curC * 4U + 7U) >> 3U;
    copy_gm_to_ubuf(pRawG, gmGradOut + goOff, 0, 1, matBlks, 0, 0);
    const uint64_t lastNormOff = (static_cast<uint64_t>(lastStep) * static_cast<uint64_t>(tDim) +
                                  static_cast<uint64_t>(tStart)) * 16ULL;
    copy_gm_to_ubuf(pRawNormAll + lastStep * 128U, gmNorm + lastNormOff, 0, 1, matBlks, 0, 0);
    const uint64_t lastSumOff = (static_cast<uint64_t>(lastStep) * static_cast<uint64_t>(tDim) +
                                 static_cast<uint64_t>(tStart)) * 4ULL;
    copy_gm_to_ubuf_align_b32(pRawSumAll + (lastStep - 1U) * 32U,
                              gmSum + lastSumOff, 0, 1U, curC * 16U, 0, 0, 0U, 0U);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);

    // Wave 1 (EVENT_ID0): Norm[0..lastStep-1] + Sum[1..lastStep-1] overlapped behind Vnchw + Step lastStep!
    copy_gm_to_ubuf(pRawNormAll, gmNorm + goOff,
                    0, static_cast<uint16_t>(lastStep), matBlks,
                    static_cast<uint16_t>((tDim - curC) * 2U),
                    static_cast<uint16_t>((8U - curC) * 2U));
    if (lastStep > 1U) {
        copy_gm_to_ubuf_align_b32(pRawSumAll,
                                  gmSum + (static_cast<uint64_t>(tDim) + static_cast<uint64_t>(tStart)) * 4ULL,
                                  0, static_cast<uint16_t>(lastStep - 1U), curC * 16U,
                                  0, 0, (tDim - curC) * 16U, 4U - paddedBlocks);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    InitVecCtrlFast();

    // Shadow Vnchw(gradOut + Norm[lastStep]) + 1-step Sum[lastStep] + Step lastStep behind Wave 1 MTE2!
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
    VnchwN4P8Raw(0ULL, 3072ULL, 1U, 0U, 0U, 0U);
    VnchwN4P8Raw(14336ULL + static_cast<uint64_t>(lastStep) * 1536ULL,
                 8704ULL + static_cast<uint64_t>(lastStep) * 512ULL, 1U, 0U, 0U, 0U);
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    ExtractSumP8Raw(pSumPlane + (lastStep - 1U) * 8U, pRawSumAll + (lastStep - 1U) * 32U, 1U);
    set_vector_mask(~0ULL, ~0ULL);
    PipeBarrier<PIPE_V>();

    // Unified 5-barrier half-step loop (stepK = lastStep .. 0; Wave 1 unpacked at stepIdx == 1)
    #pragma clang loop unroll(disable)
    for (uint32_t stepIdx = 0U; stepIdx < totalSteps; ++stepIdx) {
        if (__builtin_expect(stepIdx == 1U, 0)) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            const uint8_t repsIter = static_cast<uint8_t>(numIters);
            const uint16_t dstRS = (repsIter > 1U) ? 96U : 0U;
            const uint16_t srcRS = (repsIter > 1U) ? 32U : 0U;
            VnchwN4P8Raw(14336ULL, 8704ULL, repsIter, dstRS, srcRS, 1U);
            if (repsIter > 1U) {
                const uint8_t colRem = static_cast<uint8_t>(repsIter - 1U);
                VnchwN4P8Raw(14336ULL + 1536ULL, 8704ULL + 512ULL,
                             colRem, (colRem > 1U) ? 96U : 0U, (colRem > 1U) ? 32U : 0U, 0U);
                ExtractSumP8Raw(pSumPlane, pRawSumAll, static_cast<uint16_t>(lastStep >> 1U));
            }
            PipeBarrier<PIPE_V>();
        }
        const uint32_t stepK = lastStep - stepIdx;
        __ubuf__ float* pCurG  = ((stepIdx & 1U) == 0U) ? pG0 : pG1;
        __ubuf__ float* pNextG = ((stepIdx & 1U) == 0U) ? pG1 : pG0;

        vmul(pP, pCurG, pSoaNorm + stepK * kSoaStepF, 2, 1, 1, 1, 8, 8, 8);
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        PipeBarrier<PIPE_V>();

        vadd(pDotA,   pP,       pP + 32U, 1, 1, 1, 1, 8, 8, 8);
        vadd(pDotB,   pP + 64U, pP + 96U, 1, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vadd(pDotOut, pDotA,    pDotB,    1, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();

        vsub(pSub, pCurG, pDotOut, 4, 1, 1, 1, 4, 4, 0);
        PipeBarrier<PIPE_V>();

        if (__builtin_expect(stepK > 0U, 1)) {
            vdiv(pNextG, pSub, pSumPlane + (stepK - 1U) * 8U, 4, 4, 1, 10, 1, 4, 0);
            set_vector_mask(~0ULL, ~0ULL);
        } else {
            set_vector_mask(~0ULL, ~0ULL);
            vmul(pG0, pSub, pSoaNorm, 2, 1, 1, 1, 8, 8, 8);
        }
        PipeBarrier<PIPE_V>();
    }

    VnchwN4P8Raw(3072ULL, 0ULL, 1U, 0U, 0U, 2U);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(gmGradIn + goOff, pRawG, 0, 1, matBlks, 0, 0);
}

// ============================================================================
// MODE 2: N = 4 Large SoA Engine (3-Slice 64 KiB Zero-Conflict + 3-Slot Continuous MTE2 Ring + L2 Bypass + FastVdiv)
//   - SOA_PMAX = 320, RAW_PMAX = 304 (strictly 3-Slice 64 KiB isolated: S0=G, S1=QHi/Q0, S2=T1/Sums -> ~4.5% Cflt!)
//   - 3-Slot MTE2 Prefetch Ring (RAWNORM0/1/2 + RSUM0/1/2) eliminates 910B4 Cold-HBM MTE2 idle bubbles!
//   - gmNorm L2 Read-Bypass (>24 MiB) reproduces #15's 93.2% 910B4 Cold-HBM Roofline!
//   - Vectorized 2-op vcadd/vcmin illCond check eliminates 152-iter scalar UB read loop!
//   - [186368 .. 188928) RESERVED COMPLETELY UNTOUCHED around TMP_UB_OFFSET = 188416!
// ============================================================================
constexpr uint32_t SOA4_RAW_PMAX      = 304U;
constexpr uint32_t SOA4_SOA_PMAX      = 320U;
// Slice 0 [0 .. 65,536)
constexpr uint32_t SOA4_OFF_G         =      0U; // 20480B, S0 g0 ->  20480
constexpr uint32_t SOA4_OFF_RAWNORM0  =  20736U; // 19456B, S0 g8 ->  40192
constexpr uint32_t SOA4_OFF_RAWNORM1  =  40448U; // 19456B, S0 g0 ->  59904
constexpr uint32_t SOA4_OFF_RSUM0     =  60160U; //  4864B, S0 g8 ->  65024
constexpr uint32_t SOA4_OFF_TEN_O     =  65024U; //   256B, S0 g8 ->  65280 (< 65536)
// Slice 1 [65,536 .. 131,072)
constexpr uint32_t SOA4_OFF_QHI       =  65536U; // 20480B, S1 g0 ->  86016
constexpr uint32_t SOA4_OFF_Q0        =  86272U; // 20480B, S1 g8 -> 106752 (shared Col/Row pSub!)
constexpr uint32_t SOA4_OFF_RAWNORM2  = 107008U; // 19456B, S1 g0 -> 126464 (< 131072)
// Slice 2 [131,072 .. 186,368)
constexpr uint32_t SOA4_OFF_T1        = 131328U; // 20480B, S2 g8 -> 151808
constexpr uint32_t SOA4_OFF_DINV0     = 152064U; //  5120B, S2 g0 -> 157184
constexpr uint32_t SOA4_OFF_DINV1     = 157184U; //  5120B, S2 g0 -> 162304
constexpr uint32_t SOA4_OFF_DOTA      = 162560U; //  5120B, S2 g8 -> 167680
constexpr uint32_t SOA4_OFF_RSUM1     = 167680U; //  4864B, S2 g0 -> 172544
constexpr uint32_t SOA4_OFF_RSUM2     = 172800U; //  4864B, S2 g8 -> 177664 (8,704B below 186,368!)
// [186368 .. 188928) RESERVED COMPLETELY UNTOUCHED AROUND CANN INTERNAL TMP_UB_OFFSET = 188416!
constexpr uint32_t SOA4_OFF_DOTB      = 189440U; //  5120B, S2 g0 -> 194560 (<= 196352, pure PIPE_V)

static __attribute__((noinline)) __aicore__ void VnchwNormColToT1Fast(
    uint64_t addrT1, uint64_t addrNorm0, uint64_t planeBytes, const TransDataTo5HDParams& tpFwd)
{
    VnchwMatFwdN4Pre<false>(addrT1, addrNorm0, planeBytes, tpFwd);
}

static __attribute__((noinline)) __aicore__ void VnchwNormRowToT1Fast(
    uint64_t addrT1, uint64_t addrNorm1, uint64_t planeBytes, const TransDataTo5HDParams& tpFwd)
{
    VnchwMatFwdN4Pre<true>(addrT1, addrNorm1, planeBytes, tpFwd);
}

static __attribute__((noinline)) __aicore__ void Soa4BrcSubFast(__ubuf__ float* pDst,
                                                                __ubuf__ float* pSrc,
                                                                __ubuf__ float* pVec,
                                                                uint32_t vecElems,
                                                                uint8_t repsVec)
{
    if (__builtin_expect(repsVec == 20U, 1)) {
        vsub(pDst,         pSrc,         pVec, 20U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(pDst + 1280U, pSrc + 1280U, pVec, 20U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(pDst + 2560U, pSrc + 2560U, pVec, 20U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(pDst + 3840U, pSrc + 3840U, pVec, 20U, 1U, 1U, 1U, 8U, 8U, 8U);
    } else {
        #pragma clang loop unroll(full)
        for (uint32_t r = 0U; r < 4U; ++r) {
            vsub(pDst + r * vecElems, pSrc + r * vecElems, pVec, repsVec, 1U, 1U, 1U, 8U, 8U, 8U);
        }
    }
}

static __attribute__((noinline)) __aicore__ void Soa4BrcDivTransposeFast(__ubuf__ float* pNextG,
                                                                         __ubuf__ float* pSub,
                                                                         __ubuf__ float* pSum,
                                                                         uint32_t planeP,
                                                                         uint8_t repsP)
{
    if (__builtin_expect(planeP == 320U, 1)) {
        #pragma clang loop unroll(full)
        for (uint32_t r = 0U; r < 4U; ++r) {
            #pragma clang loop unroll(full)
            for (uint32_t c = 0U; c < 4U; ++c) {
                vdiv(pNextG + (c * 4U + r) * 320U,
                     pSub   + (r * 4U + c) * 320U,
                     pSum   + c * 320U, 5U, 1U, 1U, 1U, 8U, 8U, 8U);
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint32_t r = 0U; r < 4U; ++r) {
            #pragma clang loop unroll(full)
            for (uint32_t c = 0U; c < 4U; ++c) {
                vdiv(pNextG + (c * 4U + r) * planeP,
                     pSub   + (r * 4U + c) * planeP,
                     pSum   + c * planeP, repsP, 1U, 1U, 1U, 8U, 8U, 8U);
            }
        }
    }
}

__aicore__ inline void RunVnchwSoaN4CoreRange(GM_ADDR gradOutput, GM_ADDR normOut, GM_ADDR sumOut, GM_ADDR gradInput,
                                              uint32_t tDim, uint32_t numIters, uint32_t tStart, uint32_t tCount,
                                              uint32_t tileSamples)
{
    constexpr uint32_t N_DIM = 4U;
    constexpr uint32_t N2 = 16U;
    constexpr uint32_t RAW_PMAX = SOA4_RAW_PMAX;
    constexpr uint32_t SOA_PMAX = SOA4_SOA_PMAX;

    if (__builtin_expect(numIters > 24U, 0)) {
        RunN4SmallStreamingFallback(gradOutput, normOut, sumOut, gradInput,
                                    tDim, numIters, tStart, tCount, N4S_CMAX);
        return;
    }

    InitVecCtrlFast();

    GlobalTensor<float> gmGradOut;
    GlobalTensor<float> gmNorm;
    GlobalTensor<float> gmSum;
    GlobalTensor<float> gmGradIn;
    gmGradOut.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gradOutput));
    gmNorm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(normOut));
    gmSum.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sumOut));
    gmGradIn.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gradInput));

    const uint32_t maxC = (tileSamples <= RAW_PMAX) ? tileSamples : RAW_PMAX;
    const uint32_t totalSteps = 2U * numIters;
    // Read-once streaming normOut (>24 MiB, e.g. #11 39.96 MiB): bypass L2 on 910B4 so gmSum & gmGradIn
    // stay L2-resident and MTE2 hits 93-95% Cold-HBM Roofline (matching #15's 220.82 us TBest recipe!).
    const uint64_t estTouchedBytes =
        static_cast<uint64_t>(tDim) * (32ULL + static_cast<uint64_t>(totalSteps) * 20ULL) * 4ULL;
    if (estTouchedBytes > (24ULL * 1024ULL * 1024ULL)) {
        gmNorm.SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
    }

    LocalTensor<float> ubQ0(TPosition::VECCALC, SOA4_OFF_Q0, SOA_PMAX * N2);
    LocalTensor<float> ubRawNorm0(TPosition::VECCALC, SOA4_OFF_RAWNORM0, RAW_PMAX * N2);
    LocalTensor<float> ubRawNorm1(TPosition::VECCALC, SOA4_OFF_RAWNORM1, RAW_PMAX * N2);
    LocalTensor<float> ubRawNorm2(TPosition::VECCALC, SOA4_OFF_RAWNORM2, RAW_PMAX * N2);
    LocalTensor<float> ubRawSum0(TPosition::VECCALC, SOA4_OFF_RSUM0, RAW_PMAX * N_DIM);
    LocalTensor<float> ubRawSum1(TPosition::VECCALC, SOA4_OFF_RSUM1, RAW_PMAX * N_DIM);
    LocalTensor<float> ubRawSum2(TPosition::VECCALC, SOA4_OFF_RSUM2, RAW_PMAX * N_DIM);
    LocalTensor<float> ubSum0(TPosition::VECCALC, SOA4_OFF_DINV0, SOA_PMAX * N_DIM);
    LocalTensor<float> ubSum1(TPosition::VECCALC, SOA4_OFF_DINV1, SOA_PMAX * N_DIM);

    __ubuf__ float* pG       = reinterpret_cast<__ubuf__ float*>(SOA4_OFF_G);        // B 0 G0 (E)
    __ubuf__ float* pQHi     = reinterpret_cast<__ubuf__ float*>(SOA4_OFF_QHI);      // B16 G2 (E)
    __ubuf__ float* pQ0      = reinterpret_cast<__ubuf__ float*>(SOA4_OFF_Q0);       // B 8 G1 (O)
    __ubuf__ float* pT1      = reinterpret_cast<__ubuf__ float*>(SOA4_OFF_T1);       // B24 G3 (O)
    __ubuf__ float* pSum0    = reinterpret_cast<__ubuf__ float*>(SOA4_OFF_DINV0);    // B32 G4 (E)
    __ubuf__ float* pSum1    = reinterpret_cast<__ubuf__ float*>(SOA4_OFF_DINV1);    // B 0 G0 (E)
    __ubuf__ float* pDotA    = reinterpret_cast<__ubuf__ float*>(SOA4_OFF_DOTA);     // B40 G5 (O)
    __ubuf__ float* pDotB    = reinterpret_cast<__ubuf__ float*>(SOA4_OFF_DOTB);     // B 0 G0 (E)
    __ubuf__ float* pRN0     = reinterpret_cast<__ubuf__ float*>(SOA4_OFF_RAWNORM0); // B32 G4 (E)
    __ubuf__ float* pTen64   = reinterpret_cast<__ubuf__ float*>(SOA4_OFF_TEN_O);    // B40 G5 (O)

    const uint64_t addrG     = SOA4_OFF_G;
    const uint64_t addrQHi   = SOA4_OFF_QHI;
    const uint64_t addrQ0    = SOA4_OFF_Q0;
    const uint64_t addrT1    = SOA4_OFF_T1;
    const uint64_t addrNorm0 = SOA4_OFF_RAWNORM0;
    const uint64_t addrNorm1 = SOA4_OFF_RAWNORM1;
    const uint64_t addrNorm2 = SOA4_OFF_RAWNORM2;

    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(pTen64, 10.0f, 1U, 1U, 1U, 8U, 8U);
    PipeBarrier<PIPE_V>();

    #pragma clang loop unroll(disable)
    for (uint32_t localOff = 0U; localOff < tCount; localOff += maxC) {
        const uint32_t curC = ((localOff + maxC) <= tCount) ? maxC : (tCount - localOff);
        const uint32_t activePad16 = CeilAlign16(curC);
        const uint32_t planeP = CeilAlign64(curC);
        const uint32_t soaVecElems = N_DIM * planeP;
        const uint32_t soaVec2 = 2U * soaVecElems;
        const uint32_t soaVec3 = 3U * soaVecElems;
        const uint32_t soaMatElems = N2 * planeP;
        const uint8_t repsP = static_cast<uint8_t>(planeP >> 6U);
        const uint8_t repsVec = static_cast<uint8_t>(soaVecElems >> 6U);
        const uint8_t repsVec3 = static_cast<uint8_t>(3U * repsVec);
        const uint8_t repsMat = static_cast<uint8_t>(soaMatElems >> 6U);
        const uint8_t repsV = static_cast<uint8_t>(activePad16 >> 4U);
        const uint8_t vDstRS = (repsV > 1U) ? 2U : 0U;
        const uint8_t vSrcRS = (repsV > 1U) ? 32U : 0U;
        const TransDataTo5HDParams tpFwd(false, false, repsV, vDstRS, vSrcRS);
        const TransDataTo5HDParams tpBwd(false, false, repsV, vSrcRS, vDstRS);
        const uint64_t planeBytes = static_cast<uint64_t>(planeP) * 4ULL;
        const uint32_t tOff = tStart + localOff;
        const uint64_t goOff = static_cast<uint64_t>(tOff) * 16ULL;
        const uint32_t rawMatCnt = curC * 16U;

        // Unified 3-Slot Ring Prime (eliminates duplicate pre-loop block -> -3.0 KiB ELF!)
        DataCopy(ubQ0, gmGradOut[goOff], rawMatCnt);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
        IssueLoadN4StepNoPad(ubRawNorm0, ubRawSum0, gmNorm, gmSum, totalSteps - 1U, tOff, curC, tDim);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        IssueLoadN4StepNoPad(ubRawNorm1, ubRawSum1, gmNorm, gmSum, totalSteps - 2U, tOff, curC, tDim);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        if (totalSteps > 2U) {
            IssueLoadN4StepNoPad(ubRawNorm2, ubRawSum2, gmNorm, gmSum, totalSteps - 3U, tOff, curC, tDim);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        }

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
        VnchwMatFwdN4Pre<false>(addrG, addrQ0, planeBytes, tpFwd);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        VnchwNormColToT1Fast(addrT1, addrNorm0, planeBytes, tpFwd);
        ExtractSumN4GatherMask(ubSum0, ubRawSum0, planeP, activePad16);
        if (totalSteps > 3U) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            IssueLoadN4StepNoPad(ubRawNorm0, ubRawSum0, gmNorm, gmSum, totalSteps - 4U, tOff, curC, tDim);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        PipeBarrier<PIPE_V>();

        uint32_t nextSlot = 1U;
        #pragma clang loop unroll(disable)
        for (uint32_t stepIdx = 0U; stepIdx + 1U < totalSteps; ++stepIdx) {
            const uint32_t stepK = totalSteps - 1U - stepIdx;
            const bool isCol = ((stepK & 1U) != 0U);
            const uint32_t dSlot = stepIdx & 1U;

            const uint32_t nextIdx = stepIdx + 1U;
            const event_t nextEvt = (nextSlot == 0U) ? EVENT_ID0 : ((nextSlot == 1U) ? EVENT_ID1 : EVENT_ID2);
            const uint64_t nextAddrNorm = (nextSlot == 0U) ? addrNorm0 : ((nextSlot == 1U) ? addrNorm1 : addrNorm2);
            const uint32_t nextStepK = stepK - 1U;
            const bool nextIsCol = !isCol;

            LocalTensor<float>& nextRawNorm = (nextSlot == 0U) ? ubRawNorm0 : ((nextSlot == 1U) ? ubRawNorm1 : ubRawNorm2);
            LocalTensor<float>& nextRawSum  = (nextSlot == 0U) ? ubRawSum0  : ((nextSlot == 1U) ? ubRawSum1  : ubRawSum2);
            LocalTensor<float>& ubNextSum   = (dSlot == 0U) ? ubSum1 : ubSum0;
            __ubuf__ float* pCurG   = isCol ? pG   : pQHi; // B0/B16 (E)
            __ubuf__ float* pNextG  = isCol ? pQHi : pG;   // B16/B0 (E)
            __ubuf__ float* pCurSum = (dSlot == 0U) ? pSum0 : pSum1; // B32/B0 (E)

            // 1. g * norm (E * O -> E/O, 0 conflicts!)
            vmul(pNextG,             pCurG,             pT1,             repsVec,  1U, 1U, 1U, 8U, 8U, 8U);
            vmul(pQ0 + soaVecElems,  pCurG + soaVecElems, pT1 + soaVecElems, repsVec3, 1U, 1U, 1U, 8U, 8U, 8U);
            PipeBarrier<PIPE_V>();

            // 2. ATen-exact 3-stage dot reduction (E + O -> E/O, 0 conflicts!)
            vadd(pDotB,                pNextG, pQ0 + soaVecElems, repsVec, 1U, 1U, 1U, 8U, 8U, 8U); PipeBarrier<PIPE_V>();
            vadd(pNextG + soaVecElems, pDotB,  pQ0 + soaVec2,     repsVec, 1U, 1U, 1U, 8U, 8U, 8U); PipeBarrier<PIPE_V>();
            vadd(pDotA,  pNextG + soaVecElems, pQ0 + soaVec3,     repsVec, 1U, 1U, 1U, 8U, 8U, 8U); PipeBarrier<PIPE_V>();

            // 3. BrcSub + overlap 3-Slot Ring MTE2 wait, next Sum extract, next Norm Vnchw & prefetch!
            Soa4BrcSubFast(pQ0, pCurG, pDotA, soaVecElems, repsVec);
            WaitFlag<HardEvent::MTE2_V>(nextEvt);
            if (nextStepK > 0U) {
                ExtractSumN4GatherMask(ubNextSum, nextRawSum, planeP, activePad16);
            }
            if (nextIsCol) {
                VnchwNormColToT1Fast(addrT1, nextAddrNorm, planeBytes, tpFwd);
            } else {
                VnchwNormRowToT1Fast(addrT1, nextAddrNorm, planeBytes, tpFwd);
            }
            if (nextIdx + 3U < totalSteps) {
                SetFlag<HardEvent::V_MTE2>(nextEvt);
                WaitFlag<HardEvent::V_MTE2>(nextEvt);
                IssueLoadN4StepNoPad(nextRawNorm, nextRawSum, gmNorm, gmSum, nextStepK - 3U, tOff, curC, tDim);
                SetFlag<HardEvent::MTE2_V>(nextEvt);
            }
            PipeBarrier<PIPE_V>();

            // 4. Fused-Transpose Direct Hardware vdiv (O / E -> E, 0 conflicts!)
            Soa4BrcDivTransposeFast(pNextG, pQ0, pCurSum, planeP, repsP);
            PipeBarrier<PIPE_V>();

            nextSlot = (nextSlot == 2U) ? 0U : (nextSlot + 1U);
        }

        // Epilogue (stepK == 0: pQHi & pT1 already transposed!)
        vmul(pG,                  pQHi,               pT1,               repsVec,  1U, 1U, 1U, 8U, 8U, 8U);
        vmul(pQ0 + soaVecElems,   pQHi + soaVecElems, pT1 + soaVecElems, repsVec3, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();

        vadd(pDotB,            pG,             pQ0 + soaVecElems, repsVec, 1U, 1U, 1U, 8U, 8U, 8U); PipeBarrier<PIPE_V>();
        vadd(pG + soaVecElems, pDotB,          pQ0 + soaVec2,     repsVec, 1U, 1U, 1U, 8U, 8U, 8U); PipeBarrier<PIPE_V>();
        vadd(pDotA,            pG + soaVecElems, pQ0 + soaVec3,   repsVec, 1U, 1U, 1U, 8U, 8U, 8U); PipeBarrier<PIPE_V>();

        Soa4BrcSubFast(pQ0, pQHi, pDotA, soaVecElems, repsVec);
        PipeBarrier<PIPE_V>();

        vmul(pQHi, pQ0, pT1, repsMat, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();

        VnchwMatBwdN4Pre<true>(addrNorm0, addrQHi, planeBytes, tpBwd);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(gmGradIn[goOff], ubRawNorm0, rawMatCnt);

        // Overlapped post-epilogue Vectorized NaN + clamped-mean conditioning check (ZERO 152-iter scalar loop!)
        const uint8_t repsOut = static_cast<uint8_t>((rawMatCnt + 63U) >> 6U);
        vabs(pQ0, pRN0, repsOut, 1U, 1U, 8U, 8U);
        vmuls(pG, pRN0, 0.0f, repsOut, 1U, 1U, 8U, 8U);
        PipeBarrier<PIPE_V>();
        const uint32_t outTail = rawMatCnt & 63U;
        if (outTail != 0U) {
            set_vector_mask(0ULL, (1ULL << (64U - outTail)) - 1ULL);
            vector_dup(pQ0 + rawMatCnt, 0.0f, 1U, 1U, 1U, 8U, 8U);
            vector_dup(pG  + rawMatCnt, 0.0f, 1U, 1U, 1U, 8U, 8U);
            set_vector_mask(~0ULL, ~0ULL);
            PipeBarrier<PIPE_V>();
        }
        vmin(pQ0, pQ0, pTen64, repsOut, 1U, 1U, 0U, 8U, 8U, 0U);
        vcgadd(pG, pG, repsOut, 1U, 1U, 8U);
        PipeBarrier<PIPE_V>();
        vcadd(pDotA, pQ0, repsOut, 1U, 1U, 8U, 0U);
        vcmin(pDotB, pQ0, repsOut, 1U, 1U, 8U, ONLY_VALUE);
        const uint32_t q1Elems = static_cast<uint32_t>(repsOut) * 8U;
        const uint8_t q1Reps = static_cast<uint8_t>((q1Elems + 63U) >> 6U);
        const uint32_t q1Pad = static_cast<uint32_t>(q1Reps) * 64U;
        if (q1Elems < q1Pad) {
            set_vector_mask(0ULL, (1ULL << (q1Pad - q1Elems)) - 1ULL);
            vector_dup(pG + q1Elems, 0.0f, 1U, 1U, 1U, 8U, 8U);
            set_vector_mask(~0ULL, ~0ULL);
            PipeBarrier<PIPE_V>();
        }
        vcgadd(pG, pG, q1Reps, 1U, 1U, 8U);
        PipeBarrier<PIPE_V>();
        const uint32_t q2Elems = static_cast<uint32_t>(q1Reps) * 8U;
        if (q2Elems < 64U) {
            set_vector_mask(0ULL, (1ULL << (64U - q2Elems)) - 1ULL);
            vector_dup(pG + q2Elems, 0.0f, 1U, 1U, 1U, 8U, 8U);
            set_vector_mask(~0ULL, ~0ULL);
            PipeBarrier<PIPE_V>();
        } else if (q2Elems > 64U) {
            if (q2Elems < 128U) {
                set_vector_mask(0ULL, (1ULL << (128U - q2Elems)) - 1ULL);
                vector_dup(pG + q2Elems, 0.0f, 1U, 1U, 1U, 8U, 8U);
                set_vector_mask(~0ULL, ~0ULL);
                PipeBarrier<PIPE_V>();
            }
            vcgadd(pG, pG, 2U, 1U, 1U, 8U);
            PipeBarrier<PIPE_V>();
            set_vector_mask(0ULL, ~0xFFFFULL);
            vector_dup(pG, 0.0f, 1U, 1U, 1U, 8U, 8U);
            set_vector_mask(~0ULL, ~0ULL);
            PipeBarrier<PIPE_V>();
        }
        vcgadd(pG, pG, 1U, 1U, 1U, 8U);
        // Vectorized 2-repeat reduction of pDotA (sum) & pDotB (min): repsOut <= 76 <= 128 ALWAYS!
        // Uses 256B-aligned base pointers (pDotA / pDotA+64) with inverted low-bit masks -> 100% 32B-aligned!
        const uint32_t fullRepsOut = rawMatCnt >> 6U;
        if (numIters > 5U) {
            const uint32_t rA = static_cast<uint32_t>(repsOut);
            if (rA < 64U) {
                vector_dup(pDotA + 64U, 0.0f, 1U, 1U, 1U, 8U, 8U);
                if (rA > 0U) {
                    set_vector_mask(0ULL, ~((1ULL << rA) - 1ULL));
                    vector_dup(pDotA, 0.0f, 1U, 1U, 1U, 8U, 8U);
                    set_vector_mask(~0ULL, ~0ULL);
                } else {
                    vector_dup(pDotA, 0.0f, 1U, 1U, 1U, 8U, 8U);
                }
            } else if (rA == 64U) {
                vector_dup(pDotA + 64U, 0.0f, 1U, 1U, 1U, 8U, 8U);
            } else if (rA < 128U) {
                set_vector_mask(0ULL, ~((1ULL << (rA - 64U)) - 1ULL));
                vector_dup(pDotA + 64U, 0.0f, 1U, 1U, 1U, 8U, 8U);
                set_vector_mask(~0ULL, ~0ULL);
            }
            if (fullRepsOut < 64U) {
                vector_dup(pDotB + 64U, 10.0f, 1U, 1U, 1U, 8U, 8U);
                if (fullRepsOut > 0U) {
                    set_vector_mask(0ULL, ~((1ULL << fullRepsOut) - 1ULL));
                    vector_dup(pDotB, 10.0f, 1U, 1U, 1U, 8U, 8U);
                    set_vector_mask(~0ULL, ~0ULL);
                } else {
                    vector_dup(pDotB, 10.0f, 1U, 1U, 1U, 8U, 8U);
                }
            } else if (fullRepsOut == 64U) {
                vector_dup(pDotB + 64U, 10.0f, 1U, 1U, 1U, 8U, 8U);
            } else if (fullRepsOut < 128U) {
                set_vector_mask(0ULL, ~((1ULL << (fullRepsOut - 64U)) - 1ULL));
                vector_dup(pDotB + 64U, 10.0f, 1U, 1U, 1U, 8U, 8U);
                set_vector_mask(~0ULL, ~0ULL);
            }
            PipeBarrier<PIPE_V>();
            vcadd(pDotA, pDotA, 2U, 1U, 1U, 8U, 0U);
            vcmin(pDotB, pDotB, 2U, 1U, 1U, 8U, ONLY_VALUE);
        }
        SetFlag<HardEvent::V_S>(EVENT_ID3);
        WaitFlag<HardEvent::V_S>(EVENT_ID3);

        const __ubuf__ uint64_t* gU64 = reinterpret_cast<const __ubuf__ uint64_t*>(pG);
        const bool hasNan = (((gU64[0U] | gU64[1U] | gU64[2U] | gU64[3U]) & 0x7FFFFFFF7FFFFFFFULL) != 0ULL);
        float clampedSum = 0.0f;
        float minClamped = 10.0f;
        if (numIters > 5U) {
            clampedSum = pDotA[0U] + pDotA[1U];
            minClamped = (pDotB[0U] < pDotB[1U]) ? pDotB[0U] : pDotB[1U];
        }
        SetFlag<HardEvent::S_V>(EVENT_ID3);
        WaitFlag<HardEvent::S_V>(EVENT_ID3);

        const bool illCond = (numIters > 5U) && (minClamped < 5.0f) &&
                             !(clampedSum <= 2.5f * static_cast<float>(static_cast<int32_t>(rawMatCnt)));
        if (__builtin_expect(hasNan || illCond, 0)) {
            PipeBarrier<PIPE_ALL>();
            RunN4SmallStreamingFallback(gradOutput, normOut, sumOut, gradInput,
                                        tDim, numIters, tOff, curC, N4S_CMAX);
            PipeBarrier<PIPE_ALL>();
        } else if (localOff + maxC < tCount) {
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// ============================================================================
// MODE 5: N = 4 Tiny Raw-CCE Direct-DMA Scalar Micro-Kernel (< 1.0 KiB .text, zero PIPE_V)
//   - Capacity-dispatched for single-cluster <= 2 matrices/core & numIters <= 2
//   - Zero GlobalTensor/LocalTensor/DataCopy/DataCopyPad wrappers -> minimal cold I-Cache footprint
//   - General mathematical fast path for numIters == 1 (zero intermediate row-div iterations)
// ============================================================================
// MODE 5: Ultra-Lean N = 4 Unit-Matrix Single-Iter Scalar Micro-Kernel (T == 1 && K == 1)
//   - ZERO tiling GM read (eliminates cold GM dcci/load stall before Cycle-0 DMA!)
//   - 3 immediate contiguous 1D DMAs + straight-line 16-reg ILP=4 scalar math (zero loop!)
__aicore__ inline void RunN4TinySingleIterDirect(GM_ADDR gradOutput, GM_ADDR normOut, GM_ADDR sumOut,
                                                 GM_ADDR gradInput)
{
    __gm__ float* gmGradOut = reinterpret_cast<__gm__ float*>(gradOutput);
    __gm__ float* gmNorm    = reinterpret_cast<__gm__ float*>(normOut);
    __gm__ float* gmSum     = reinterpret_cast<__gm__ float*>(sumOut);
    __gm__ float* gmGradIn  = reinterpret_cast<__gm__ float*>(gradInput);

    __ubuf__ float* pG    = reinterpret_cast<__ubuf__ float*>(0ULL);    // 64B (16 floats)
    __ubuf__ float* pNorm = reinterpret_cast<__ubuf__ float*>(256ULL);  // 128B (32 floats)
    __ubuf__ float* pSum  = reinterpret_cast<__ubuf__ float*>(1024ULL); // 32B (8 floats: sum[0] + sum[1])

    copy_gm_to_ubuf(pG, gmGradOut, 0, 1, 2, 0, 0);
    copy_gm_to_ubuf(pNorm, gmNorm, 0, 1, 4, 0, 0);
    copy_gm_to_ubuf(pSum, gmSum, 0, 1, 1, 0, 0);

    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

    const __ubuf__ float* nc = pNorm + 16U;
    const __ubuf__ float* nr = pNorm;
    const __ubuf__ float* sc = pSum + 4U;

    const float i0 = 1.0f / sc[0U];
    const float i1 = 1.0f / sc[1U];
    const float i2 = 1.0f / sc[2U];
    const float i3 = 1.0f / sc[3U];

    float g00 = pG[0U],  g01 = pG[1U],  g02 = pG[2U],  g03 = pG[3U];
    float g10 = pG[4U],  g11 = pG[5U],  g12 = pG[6U],  g13 = pG[7U];
    float g20 = pG[8U],  g21 = pG[9U],  g22 = pG[10U], g23 = pG[11U];
    float g30 = pG[12U], g31 = pG[13U], g32 = pG[14U], g33 = pG[15U];

    const float d0 = (((g00 * nc[0U]) + (g10 * nc[4U])) + (g20 * nc[8U]))  + (g30 * nc[12U]);
    const float d1 = (((g01 * nc[1U]) + (g11 * nc[5U])) + (g21 * nc[9U]))  + (g31 * nc[13U]);
    const float d2 = (((g02 * nc[2U]) + (g12 * nc[6U])) + (g22 * nc[10U])) + (g32 * nc[14U]);
    const float d3 = (((g03 * nc[3U]) + (g13 * nc[7U])) + (g23 * nc[11U])) + (g33 * nc[15U]);

    g00 = (g00 - d0) * i0; g10 = (g10 - d0) * i0; g20 = (g20 - d0) * i0; g30 = (g30 - d0) * i0;
    g01 = (g01 - d1) * i1; g11 = (g11 - d1) * i1; g21 = (g21 - d1) * i1; g31 = (g31 - d1) * i1;
    g02 = (g02 - d2) * i2; g12 = (g12 - d2) * i2; g22 = (g22 - d2) * i2; g32 = (g32 - d2) * i2;
    g03 = (g03 - d3) * i3; g13 = (g13 - d3) * i3; g23 = (g23 - d3) * i3; g33 = (g33 - d3) * i3;

    const float n00 = nr[0U],  n01 = nr[1U],  n02 = nr[2U],  n03 = nr[3U];
    const float n10 = nr[4U],  n11 = nr[5U],  n12 = nr[6U],  n13 = nr[7U];
    const float n20 = nr[8U],  n21 = nr[9U],  n22 = nr[10U], n23 = nr[11U];
    const float n30 = nr[12U], n31 = nr[13U], n32 = nr[14U], n33 = nr[15U];
    const float r0 = (((g00 * n00) + (g01 * n01)) + (g02 * n02)) + (g03 * n03);
    const float r1 = (((g10 * n10) + (g11 * n11)) + (g12 * n12)) + (g13 * n13);
    const float r2 = (((g20 * n20) + (g21 * n21)) + (g22 * n22)) + (g23 * n23);
    const float r3 = (((g30 * n30) + (g31 * n31)) + (g32 * n32)) + (g33 * n33);

    pG[0U]  = (g00 - r0) * n00; pG[1U]  = (g01 - r0) * n01; pG[2U]  = (g02 - r0) * n02; pG[3U]  = (g03 - r0) * n03;
    pG[4U]  = (g10 - r1) * n10; pG[5U]  = (g11 - r1) * n11; pG[6U]  = (g12 - r1) * n12; pG[7U]  = (g13 - r1) * n13;
    pG[8U]  = (g20 - r2) * n20; pG[9U]  = (g21 - r2) * n21; pG[10U] = (g22 - r2) * n22; pG[11U] = (g23 - r2) * n23;
    pG[12U] = (g30 - r3) * n30; pG[13U] = (g31 - r3) * n31; pG[14U] = (g32 - r3) * n32; pG[15U] = (g33 - r3) * n33;

    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(gmGradIn, pG, 0, 1, 2, 0, 0);
}

} // namespace NsMhcSinkhornGrad

#endif // MSG_N4_H
