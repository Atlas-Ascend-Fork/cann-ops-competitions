#ifndef MSG_N8_H
#define MSG_N8_H

#include "msg_common.h"

namespace NsMhcSinkhornGrad {

// Numerical envelope constants derived from IEEE-754 FP32 mantissa & exponent bounds:
//   - <= 4 IEEE-754 divisions (numIters <= 2) accumulate < 4 ULPs (<< 1e-4 FP32 rtol)
//   - > 64 backward divisions (numIters > 32) can exceed the 128-bit positive FP32 exponent span
//     under small row/col sums, so dispatch directly to single-pass IEEE-754 safe division
//     instead of running fast Dekker4 first and re-running safe fallback a second time.
//   - Finite IEEE-754 float * 0.0f == +-0.0f, whereas (+-Inf | NaN) * 0.0f == NaN (exact post-epilogue trap)
constexpr uint32_t MSG_N8_DIRECT_DIV_ITERS   = 2U;
constexpr uint32_t MSG_N8_EXP_SAFE_MAX_STEPS = 64U;
constexpr float    MSG_N8_SAFE_FINITE_LIM    = 3.402e38f;

// ============================================================================
// SUB-ENGINE A: N = 8 11-Slot Zero-Conflict Out-of-Place AoS (maxC <= 64)
//   All EVEN/ODD bank groups strictly separated; [187648 .. 188928) UNTOUCHED
// ============================================================================
constexpr uint32_t N8_CMAX            = 64U;
constexpr uint32_t N8_OFF_E0          = 0U;       // 16384B, EVEN Bank 0  (grp 0)
constexpr uint32_t N8_OFF_E2          = 16384U;   // 16384B, EVEN Bank 32 (grp 0)
constexpr uint32_t N8_OFF_E4          = 32768U;   // 16640B, EVEN Bank 16 (grp 0, 65*64 floats for Vnchw)
constexpr uint32_t N8_OFF_T1          = 49408U;   // 16384B, ODD  Bank 8  (grp 8)
constexpr uint32_t N8_OFF_Q0          = 65792U;   // 16384B, ODD  Bank 40 (grp 8)
constexpr uint32_t N8_OFF_T2          = 82176U;   // 16384B, ODD  Bank 24 (grp 8)
constexpr uint32_t N8_OFF_BRCINV      = 98560U;   // 16384B, ODD  Bank 8  (grp 8)
constexpr uint32_t N8_OFF_BRCSLO      = 114944U;  // 16384B, ODD  Bank 40 (grp 8)
constexpr uint32_t N8_OFF_BRCSHI      = 131328U;  // 16384B, ODD  Bank 24 (grp 8)
constexpr uint32_t N8_OFF_NORM0       = 148224U;  // 16384B, ODD  Bank 24 (grp 8) -> 164608
constexpr uint32_t N8_OFF_NORM1       = 165120U;  // 16384B, ODD  Bank 24 (grp 8) -> 181504
constexpr uint32_t N8_OFF_SUM0        = 181504U;  // 2048B,  ODD  Bank 8  (grp 8) -> 183552
constexpr uint32_t N8_OFF_SUM1        = 183552U;  // 2048B,  ODD  Bank 24 (grp 8) -> 185600
constexpr uint32_t N8_OFF_DOT         = 185600U;  // 2048B,  ODD  Bank 40 (grp 8) -> 187648 (<= 187648)
// [187648 .. 188928) RESERVED UNTOUCHED around TMP_UB_OFFSET = 188416
constexpr uint32_t N8_OFF_MASKHI      = 188928U;  // 256B,   EVEN Bank 0  (grp 0) -> 189184
constexpr uint32_t N8_OFF_INV0        = 189184U;  // 2048B,  ODD  Bank 8  (grp 8) -> 191232
constexpr uint32_t N8_OFF_ONES64      = 191488U;  // 256B,   EVEN Bank 32 (grp 0) -> 191744
constexpr uint32_t N8_OFF_SLO         = 191744U;  // 2048B,  ODD  Bank 40 (grp 8) -> 193792
constexpr uint32_t N8_OFF_NANACC      = 193792U;  // 256B,   ODD  Bank 8  (grp 8) -> 194048
constexpr uint32_t N8_OFF_SHI         = 194304U;  // 2048B,  ODD  Bank 24 (grp 8) -> 196352 (<= 196352)

// ============================================================================
// SUB-ENGINE B: N = 8 3-Slab Zero-Conflict 96-Matrix Interleaved-Arena Hoisted-VA AoS
//   - Physical DAV_2201 3 x 64 KiB UB slabs (addr[17:16]=slab, addr[8:5]=group):
//     Slab 0 [0..64K):     E0(25088B E), Norm0(O), Norm1[0..15K](O)
//     Slab 1 [64K..128K):  Norm1[15K..24K](O), E2(E), Arena(O), DotT0(E), SHiTmp(O)
//     Slab 2 [128K..192K): Q0(O), T1(O), DotT1/Sel0/Masks/Ones, Sum0/Sum1/MaskSO
//   - Eliminates ALL 181 Slab-0/1 odd-L RW conflicts on #15 (curC=92) + raw CCE 1D DMA
//   - [186368 .. 188928) STRICTLY UNTOUCHED around TMP_UB_OFFSET = 188416
// ============================================================================
constexpr uint32_t MSG_N8_ARENA_MIN_SAMPLES = 4U;
constexpr uint32_t L8_CMAX            = 96U;
// SLAB 0 [0 .. 65536)
constexpr uint32_t L8_OFF_E0          =      0U; // 25088B (98*64f):  Slab 0 EVEN G0 ->  25088
constexpr uint32_t L8_OFF_NORM0       =  25344U; // 24576B (96*64f):  Slab 0 ODD  G8 ->  49920
constexpr uint32_t L8_OFF_NORM1       =  49920U; // 24576B (96*64f):  Slab 0->1 ODD  ->  74496 (vnchw -> T1 in Slab 2!)
// SLAB 1 [65536 .. 131072)
constexpr uint32_t L8_OFF_E2          =  74752U; // 24576B (96*64f):  Slab 1 EVEN G0 ->  99328
constexpr uint32_t L8_OFF_ARENA       =  99584U; // 24576B (96*64f):  Slab 1 ODD  G8 -> 124160
constexpr uint32_t L8_OFF_DOTT0       = 124416U; //  3072B (96*8f):   Slab 1 EVEN G0 -> 127488
constexpr uint32_t L8_OFF_SHITMP      = 127744U; //  3072B (96*8f):   Slab 1 ODD  G8 -> 130816 (<= 131072)
// SLAB 2 [131072 .. 196352), [186368 .. 188928) UNTOUCHED
// 48-Bank disjoint ODD phases: NORM0/T1 = B24, Q0 = B08, ARENA = B40 (zero L=18 dst==src1 collisions!)
constexpr uint32_t L8_OFF_NANACC      = 131072U; //   256B:           Slab 2 EVEN B16 -> 131328
constexpr uint32_t L8_OFF_ONESO       = 131328U; //   256B:           Slab 2 ODD  B24 -> 131584
constexpr uint32_t L8_OFF_MASKE       = 131584U; //   256B:           Slab 2 EVEN B32 -> 131840
constexpr uint32_t L8_OFF_MASKO       = 131840U; //   256B:           Slab 2 ODD  B40 -> 132096
constexpr uint32_t L8_OFF_Q0          = 132352U; // 24576B (96*64f):  Slab 2 ODD  B08 -> 156928
constexpr uint32_t L8_OFF_T1          = 157440U; // 24576B (96*64f):  Slab 2 ODD  B24 -> 182016
constexpr uint32_t L8_OFF_DOTT1       = 182272U; //  3072B (96*8f):   Slab 2 EVEN B32 -> 185344
constexpr uint32_t L8_OFF_SEL0U8      = 185344U; //  1024B:           Slab 2 EVEN B32 -> 186368 (<= 186368)
// [186368 .. 188928) RESERVED UNTOUCHED around TMP_UB_OFFSET = 188416
constexpr uint32_t L8_OFF_SUM0        = 188928U; //  3072B (96*8f):   Slab 2 EVEN G0 -> 192000
constexpr uint32_t L8_OFF_SUM1        = 192000U; //  3072B (96*8f):   Slab 2 EVEN G0 -> 195072
constexpr uint32_t L8_OFF_MASKSO      = 195328U; //   256B:           Slab 2 ODD  G8 -> 195584 (<= 196352)

__aicore__ inline void IssueLoadN8StepRaw(__ubuf__ float* pNormSlot, __ubuf__ float* pSumSlot,
                                          const __gm__ float* gmNorm, const __gm__ float* gmSum,
                                          uint32_t stepK, uint32_t tOff, uint32_t curC, uint32_t tDim)
{
    const uint64_t baseSample = static_cast<uint64_t>(stepK) * static_cast<uint64_t>(tDim) +
                                static_cast<uint64_t>(tOff);
    copy_gm_to_ubuf(pNormSlot, gmNorm + baseSample * 64ULL, 0, 1, static_cast<uint16_t>(curC * 8U), 0, 0);
    if (stepK > 0U) {
        copy_gm_to_ubuf(pSumSlot, gmSum + baseSample * 8ULL, 0, 1, static_cast<uint16_t>(curC), 0, 0);
    }
}

__aicore__ inline void IssueLoadN8StepL2Aware(LocalTensor<float>& ubNormSlot, __ubuf__ float* pNormSlot,
                                              __ubuf__ float* pSumSlot,
                                              const GlobalTensor<float>& gmNormBypass,
                                              const __gm__ float* gmNorm, const __gm__ float* gmSum,
                                              bool bypassL2, uint32_t stepK, uint32_t tOff,
                                              uint32_t curC, uint32_t tDim)
{
    const uint64_t baseSample = static_cast<uint64_t>(stepK) * static_cast<uint64_t>(tDim) +
                                static_cast<uint64_t>(tOff);
    if (bypassL2) {
        DataCopy(ubNormSlot, gmNormBypass[baseSample * 64ULL],
                 DataCopyParams{1U, static_cast<uint16_t>(curC * 8U), 0U, 0U});
    } else {
        copy_gm_to_ubuf(pNormSlot, gmNorm + baseSample * 64ULL, 0, 1, static_cast<uint16_t>(curC * 8U), 0, 0);
    }
    if (stepK > 0U) {
        copy_gm_to_ubuf(pSumSlot, gmSum + baseSample * 8ULL, 0, 1, static_cast<uint16_t>(curC), 0, 0);
    }
}

__aicore__ inline void IssueLoadN8Step(LocalTensor<float>& ubNormSlot, LocalTensor<float>& ubSumSlot,
                                       const GlobalTensor<float>& gmNorm, const GlobalTensor<float>& gmSum,
                                       uint32_t stepK, uint32_t tOff, uint32_t curC, uint32_t tDim)
{
    const uint64_t baseSample = static_cast<uint64_t>(stepK) * static_cast<uint64_t>(tDim) +
                                static_cast<uint64_t>(tOff);
    DataCopy(ubNormSlot, gmNorm[baseSample * 64ULL], curC * 64U);
    if (stepK > 0U) {
        DataCopy(ubSumSlot, gmSum[baseSample * 8ULL], curC * 8U);
    }
}

// Pure PIPE_V per-tile non-finite accumulator (zero V_S sync between tiles):
//   Maps all finite floats -> +-0.0f and (+-Inf | NaN) -> NaN, then folds into 64-float ubNanAcc.
__aicore__ inline void AccumulateNanTrapN8(LocalTensor<float>& ubNanAcc,
                                           const LocalTensor<float>& ubOut,
                                           LocalTensor<float> ubScratch,
                                           uint32_t curC)
{
    const UnaryRepeatParams rpUnaryFlat{1U, 1U, 8U, 8U};
    const BinaryRepeatParams rpFlat{1U, 1U, 1U, 8U, 8U, 8U};
    const uint8_t repsC = static_cast<uint8_t>(curC);

    Muls<float, false>(ubScratch, ubOut, 0.0f, 64ULL, repsC, rpUnaryFlat);
    PipeBarrier<PIPE_V>();

    vcgadd(reinterpret_cast<__ubuf__ float*>(ubScratch.GetPhyAddr()),
           reinterpret_cast<__ubuf__ float*>(ubScratch.GetPhyAddr()),
           repsC, 1, 1, 8);
    PipeBarrier<PIPE_V>();

    const uint8_t reps64 = static_cast<uint8_t>((curC * 8U + 63U) >> 6U);
    if (reps64 > 1U) {
        vcgadd(reinterpret_cast<__ubuf__ float*>(ubScratch.GetPhyAddr()),
               reinterpret_cast<__ubuf__ float*>(ubScratch.GetPhyAddr()),
               reps64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        if (reps64 > 8U) {
            Add<float, true>(ubNanAcc, ubNanAcc, ubScratch[64U],
                             static_cast<uint64_t>((reps64 - 8U) * 8U), 1U, rpFlat);
            PipeBarrier<PIPE_V>();
        }
        Add<float, true>(ubNanAcc, ubNanAcc, ubScratch[0U],
                         static_cast<uint64_t>((reps64 <= 8U ? reps64 : 8U) * 8U), 1U, rpFlat);
        set_vector_mask(~0ULL, ~0ULL);
        PipeBarrier<PIPE_V>();
    } else {
        Add<float, true>(ubNanAcc, ubNanAcc, ubScratch[0U],
                         static_cast<uint64_t>(curC * 8U), 1U, rpFlat);
        set_vector_mask(~0ULL, ~0ULL);
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline bool HasAnyNanInAcc64N8(LocalTensor<float>& ubNanAcc)
{
    vcgadd(reinterpret_cast<__ubuf__ float*>(ubNanAcc.GetPhyAddr()),
           reinterpret_cast<__ubuf__ float*>(ubNanAcc.GetPhyAddr()),
           1, 1, 1, 8);
    SetFlag<HardEvent::V_S>(EVENT_ID3);
    WaitFlag<HardEvent::V_S>(EVENT_ID3);
    LocalTensor<uint64_t> u64 = ubNanAcc.ReinterpretCast<uint64_t>();
    const uint64_t anyExpMant = (u64.GetValue(0U) | u64.GetValue(1U) | u64.GetValue(2U) | u64.GetValue(3U)) &
                                0x7FFFFFFF7FFFFFFFULL;
    SetFlag<HardEvent::S_V>(EVENT_ID3);
    WaitFlag<HardEvent::S_V>(EVENT_ID3);
    return (anyExpMant != 0ULL);
}

// Leaf helper isolated noinline so dstList[16]/srcList[16] never occupy caller GPRs across hot iteration loops.
// Returns packed 64-bit descriptor: stride64 | (hiOff64 << 16) | (reps4Stride << 32) | (repsV << 40) | (dstRS << 48) | (srcRS << 56)
static __attribute__((noinline)) __aicore__ uint64_t BindVnchwRowRegsN8(
    uint64_t srcBase, uint64_t dstBase, uint32_t curC, uint8_t reps8, uint8_t maxStrideBlocks)
{
    const uint32_t padC2 = (curC + 1U) & ~1U;
    const uint8_t repsV = static_cast<uint8_t>(padC2 >> 1U);
    const uint8_t dstRS = (repsV > 1U) ? 2U : 0U;
    const uint8_t srcRS = (repsV > 1U) ? 16U : 0U;
    const uint8_t strideBlocks = (reps8 < maxStrideBlocks) ? (reps8 | 1U) : reps8;
    const uint32_t stride64 = static_cast<uint32_t>(strideBlocks) * 64U;
    const uint32_t hiOff64 = 4U * stride64 + 64U;
    const uint8_t reps4Stride = static_cast<uint8_t>(4U * strideBlocks);

    const uint64_t mRowBytes = static_cast<uint64_t>(stride64) * 4ULL;
    uint64_t dstList[16];
    uint64_t srcList[16];
    #pragma clang loop unroll(full)
    for (uint32_t n = 0U; n < 16U; ++n) {
        srcList[n] = srcBase + static_cast<uint64_t>(n) * 32ULL;
    }
    #pragma clang loop unroll(full)
    for (uint32_t c = 0U; c < 4U; ++c) {
        const uint64_t cOff = dstBase + static_cast<uint64_t>(c) * mRowBytes;
        dstList[2U * c] = cOff;
        dstList[2U * c + 1U] = cOff + 32ULL;
    }
    #pragma clang loop unroll(full)
    for (uint32_t c = 4U; c < 8U; ++c) {
        const uint64_t cOff = dstBase + static_cast<uint64_t>(c) * mRowBytes + 256ULL;
        dstList[2U * c] = cOff;
        dstList[2U * c + 1U] = cOff + 32ULL;
    }
    SetVaReg(dstList, srcList);

    return static_cast<uint64_t>(stride64) |
           (static_cast<uint64_t>(hiOff64) << 16U) |
           (static_cast<uint64_t>(reps4Stride) << 32U) |
           (static_cast<uint64_t>(repsV) << 40U) |
           (static_cast<uint64_t>(dstRS) << 48U) |
           (static_cast<uint64_t>(srcRS) << 56U);
}

__aicore__ inline void ReduceRowN8BoundVa(LocalTensor<float>& ubDotAltOut,
                                          LocalTensor<float>& ubDotOdd,
                                          LocalTensor<float>& ubDotEven,
                                          LocalTensor<float>& ubP,
                                          LocalTensor<float>& ubScratch,
                                          uint32_t stride64,
                                          uint32_t hiOff64,
                                          uint8_t reps4Stride,
                                          uint8_t repsV,
                                          uint8_t dstRS,
                                          uint8_t srcRS,
                                          uint8_t reps8)
{
    const BinaryRepeatParams rpFlat{1U, 1U, 1U, 8U, 8U, 8U};
    scatter_vnchwconv_b32(VA0, VA2, repsV, dstRS, srcRS);
    PipeBarrier<PIPE_V>();

    Add<float, false>(ubP, ubScratch[0U], ubScratch[hiOff64], 64ULL, reps4Stride, rpFlat);
    PipeBarrier<PIPE_V>();
    Add<float, false>(ubDotEven, ubP[0U], ubP[stride64], 64ULL, reps8, rpFlat);
    PipeBarrier<PIPE_V>();
    Add<float, false>(ubDotOdd, ubDotEven, ubP[2U * stride64], 64ULL, reps8, rpFlat);
    PipeBarrier<PIPE_V>();
    Add<float, false>(ubDotAltOut, ubDotOdd, ubP[3U * stride64], 64ULL, reps8, rpFlat);
    PipeBarrier<PIPE_V>();
}

// Permanently binds all 8 hardware VA registers (VA0..VA7) ONCE per core in Large-Tile Prologue:
//   - (VA0, VA2): ubNorm1 [seq] -> ubT1 [int]  (nm_row -> nm_row^T, 2 matrices/repeat)
//   - (VA4, VA6): ubE0    [seq] -> ubE2 [int]  (self-inverse 8x8 transpose for BOTH g_col -> g_col^T and g_row^T -> g_row!)
static __attribute__((noinline)) __aicore__ void InitVaAll8RegsN8(
    uint64_t e0Base, uint64_t e2Base, uint64_t n1Base, uint64_t t1Base)
{
    uint64_t dstIntT1[16];
    uint64_t srcSeqN1[16];
    uint64_t dstIntE2[16];
    uint64_t srcSeqE0[16];
    #pragma clang loop unroll(full)
    for (uint32_t n = 0U; n < 16U; ++n) {
        const uint64_t seqOff = static_cast<uint64_t>(n) * 32ULL;
        srcSeqN1[n] = n1Base + seqOff;
        srcSeqE0[n] = e0Base + seqOff;
    }
    #pragma clang loop unroll(full)
    for (uint32_t c = 0U; c < 8U; ++c) {
        const uint64_t colOff = static_cast<uint64_t>(c) * 32ULL;
        dstIntT1[2U * c]      = t1Base + colOff;
        dstIntT1[2U * c + 1U] = t1Base + 256ULL + colOff;
        dstIntE2[2U * c]      = e2Base + colOff;
        dstIntE2[2U * c + 1U] = e2Base + 256ULL + colOff;
    }
    set_va_reg_sb(VA0, dstIntT1);
    set_va_reg_sb(VA1, dstIntT1 + 8);
    set_va_reg_sb(VA2, srcSeqN1);
    set_va_reg_sb(VA3, srcSeqN1 + 8);
    set_va_reg_sb(VA4, dstIntE2);
    set_va_reg_sb(VA5, dstIntE2 + 8);
    set_va_reg_sb(VA6, srcSeqE0);
    set_va_reg_sb(VA7, srcSeqE0 + 8);
}

// ============================================================================
// ENGINE 1: Cold Inf/NaN/Overflow Exact IEEE-754 Streaming Fallback
// ============================================================================
static __attribute__((noinline)) __aicore__ void RunN8SafeFallback(
    GM_ADDR gradOutput, GM_ADDR normOut, GM_ADDR sumOut, GM_ADDR gradInput,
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

    LocalTensor<float> ubE0(TPosition::VECCALC, N8_OFF_E0, N8_CMAX * 64U);
    LocalTensor<float> ubE2(TPosition::VECCALC, N8_OFF_E2, N8_CMAX * 64U);
    LocalTensor<float> ubE4(TPosition::VECCALC, N8_OFF_E4, (N8_CMAX + 1U) * 64U);
    LocalTensor<float> ubT1(TPosition::VECCALC, N8_OFF_T1, N8_CMAX * 64U);
    LocalTensor<float> ubQ0(TPosition::VECCALC, N8_OFF_Q0, N8_CMAX * 64U);
    LocalTensor<float> ubT2(TPosition::VECCALC, N8_OFF_T2, N8_CMAX * 64U);
    LocalTensor<float> ubBrcInv(TPosition::VECCALC, N8_OFF_BRCINV, N8_CMAX * 64U);
    LocalTensor<float> ubBrcSLo(TPosition::VECCALC, N8_OFF_BRCSLO, N8_CMAX * 64U);
    LocalTensor<float> ubBrcSHi(TPosition::VECCALC, N8_OFF_BRCSHI, N8_CMAX * 64U);
    LocalTensor<float> ubNorm0(TPosition::VECCALC, N8_OFF_NORM0, N8_CMAX * 64U);
    LocalTensor<float> ubNorm1(TPosition::VECCALC, N8_OFF_NORM1, N8_CMAX * 64U);
    LocalTensor<float> ubSum0(TPosition::VECCALC, N8_OFF_SUM0, 512U);
    LocalTensor<float> ubSum1(TPosition::VECCALC, N8_OFF_SUM1, 512U);
    LocalTensor<float> ubDot(TPosition::VECCALC, N8_OFF_DOT, 512U);
    LocalTensor<int32_t> ubMaskHiI32(TPosition::VECCALC, N8_OFF_MASKHI, 64U);
    LocalTensor<uint16_t> ubMaskHiU16 = ubMaskHiI32.ReinterpretCast<uint16_t>();
    LocalTensor<float> ubInvS0(TPosition::VECCALC, N8_OFF_INV0, 512U);
    LocalTensor<float> ubSHi(TPosition::VECCALC, N8_OFF_SHI, 512U);
    LocalTensor<float> ubSLo(TPosition::VECCALC, N8_OFF_SLO, 512U);
    LocalTensor<float> ubOnes64(TPosition::VECCALC, N8_OFF_ONES64, 64U);

    LocalTensor<float> ubInvS1   = ubDot[0U];
    LocalTensor<float> ubDotAlt  = ubT2[0U];
    LocalTensor<float> ubDotEven = ubE2[0U];
    LocalTensor<uint8_t> ubSel0U8 = ubT2[0U].ReinterpretCast<uint8_t>();

    const uint32_t totalSteps = 2U * numIters;
    const BinaryRepeatParams rpFlat{1U, 1U, 1U, 8U, 8U, 8U};
    const BinaryRepeatParams rpOnesBrc{1U, 0U, 1U, 8U, 0U, 8U};
    const BinaryRepeatParams rpMask{1U, 1U, 1U, 8U, 8U, 0U};
    const BinaryRepeatParams rpCol8To4{1U, 1U, 1U, 4U, 8U, 8U};
    const BinaryRepeatParams rpColPack01{1U, 4U, 4U, 8U, 32U, 32U};
    const BinaryRepeatParams rpColPackAcc{1U, 1U, 4U, 8U, 8U, 32U};
    const BinaryRepeatParams rpColBrc{1U, 1U, 0U, 8U, 8U, 1U};
    const UnaryRepeatParams rpUnaryFlat{1U, 1U, 8U, 8U};
    const BrcbRepeatParams rpRowBrc{1U, 8U};

    Duplicate<float>(ubOnes64, 1.0f, 64);
    Duplicate<int32_t>(ubMaskHiI32, -4096, 64);
    SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
    PipeBarrier<PIPE_V>();

    const uint64_t q0Addr = reinterpret_cast<uint64_t>(ubQ0.GetPhyAddr());
    const uint64_t e4Addr = reinterpret_cast<uint64_t>(ubE4.GetPhyAddr());

    #pragma clang loop unroll(disable)
    for (uint32_t localOff = 0U; localOff < tCount; localOff += N8_CMAX) {
        const uint32_t curC = ((localOff + N8_CMAX) <= tCount) ? N8_CMAX : (tCount - localOff);
        const uint32_t tOff = tStart + localOff;
        const uint32_t matElems = curC * 64U;
        const uint32_t matAl256 = ((curC + 3U) & ~3U) * 64U;
        const uint32_t vecElems = curC * 8U;
        const uint32_t vecAl64 = CeilAlign64(vecElems);
        const uint8_t repsC = static_cast<uint8_t>(curC);
        const uint8_t reps8 = static_cast<uint8_t>((curC + 7U) >> 3U);
        const uint8_t reps64 = static_cast<uint8_t>((vecElems + 63U) >> 6U);

        const uint64_t vDesc = BindVnchwRowRegsN8(q0Addr, e4Addr, curC, reps8, 8U);
        const uint32_t stride64    = static_cast<uint32_t>(vDesc & 0xFFFFULL);
        const uint32_t hiOff64     = static_cast<uint32_t>((vDesc >> 16U) & 0xFFFFULL);
        const uint8_t  reps4Stride = static_cast<uint8_t>((vDesc >> 32U) & 0xFFULL);
        const uint8_t  repsV       = static_cast<uint8_t>((vDesc >> 40U) & 0xFFULL);
        const uint8_t  dstRS       = static_cast<uint8_t>((vDesc >> 48U) & 0xFFULL);
        const uint8_t  srcRS       = static_cast<uint8_t>((vDesc >> 56U) & 0xFFULL);

        if (vecElems < vecAl64) {
            Duplicate<float>(ubSum0[vecElems], 1.0f, vecAl64 - vecElems);
            Duplicate<float>(ubSum1[vecElems], 1.0f, vecAl64 - vecElems);
        }
        if ((curC & 1U) != 0U) {
            Duplicate<float>(ubQ0[curC * 64U], 0.0f, 64);
        }
        if ((vecElems < vecAl64) || ((curC & 1U) != 0U)) {
            SetMaskNorm();
            set_vector_mask(~0ULL, ~0ULL);
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
        DataCopy(ubE0, gmGradOut[static_cast<uint64_t>(tOff) * 64ULL], matElems);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        IssueLoadN8Step(ubNorm0, ubSum0, gmNorm, gmSum, totalSteps - 1U, tOff, curC, tDim);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        IssueLoadN8Step(ubNorm1, ubSum1, gmNorm, gmSum, totalSteps - 2U, tOff, curC, tDim);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        bool primedColDenom = false;
        #pragma clang loop unroll(disable)
        for (int32_t it = static_cast<int32_t>(numIters) - 1; it >= 0; --it) {
            const uint32_t uIt = static_cast<uint32_t>(it);
            const uint32_t kCol = 2U * uIt + 1U;
            const uint32_t kRow = 2U * uIt;

            if (primedColDenom) {
                Mul<float, false>(ubQ0, ubE0, ubNorm0, 64ULL, repsC, rpFlat);
                if (it > 0) {
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    IssueLoadN8Step(ubNorm0, ubSum0, gmNorm, gmSum, kCol - 2U, tOff, curC, tDim);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                }
                PipeBarrier<PIPE_V>();
                Add<float, true>(ubT1, ubQ0[0U], ubQ0[32U], 32ULL, repsC, rpCol8To4);
                set_vector_mask(~0ULL, ~0ULL);
                PipeBarrier<PIPE_V>();
            } else {
                Mul<float, false>(ubQ0, ubE0, ubNorm0, 64ULL, repsC, rpFlat);
                Div<float, false>(ubInvS0, ubOnes64, ubSum0, 64ULL, reps64, rpOnesBrc);
                And<uint16_t, false>(ubSHi.ReinterpretCast<uint16_t>(), ubSum0.ReinterpretCast<uint16_t>(),
                                     ubMaskHiU16, 128ULL, reps64, rpMask);
                PipeBarrier<PIPE_V>();

                Sub<float, false>(ubSLo, ubSum0, ubSHi, 64ULL, reps64, rpFlat);
                Add<float, true>(ubT1, ubQ0[0U], ubQ0[32U], 32ULL, repsC, rpCol8To4);
                set_vector_mask(~0ULL, ~0ULL);
                if (it > 0) {
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    IssueLoadN8Step(ubNorm0, ubSum0, gmNorm, gmSum, kCol - 2U, tOff, curC, tDim);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                }
                PipeBarrier<PIPE_V>();
            }

            Add<float, false>(ubDot, ubT1[0U], ubT1[8U], 64ULL, reps8, rpColPack01);
            PipeBarrier<PIPE_V>();
            Add<float, false>(ubDotAlt, ubDot, ubT1[16U], 64ULL, reps8, rpColPackAcc);
            PipeBarrier<PIPE_V>();
            Add<float, false>(ubDot, ubDotAlt, ubT1[24U], 64ULL, reps8, rpColPackAcc);
            PipeBarrier<PIPE_V>();

            Sub<float, false>(ubE2, ubE0, ubDot, 64ULL, repsC, rpColBrc);
            PipeBarrier<PIPE_V>();
            Mul<float, false>(ubQ0, ubE2, ubInvS0, 64ULL, repsC, rpColBrc);
            PipeBarrier<PIPE_V>();

            And<uint16_t, false>(ubE4.ReinterpretCast<uint16_t>(), ubQ0.ReinterpretCast<uint16_t>(),
                                 ubMaskHiU16, 128ULL, repsC, rpMask);
            PipeBarrier<PIPE_V>();

            Sub<float, false>(ubE0, ubQ0, ubE4, 64ULL, repsC, rpFlat);
            Mul<float, false>(ubT1, ubE4, ubSHi, 64ULL, repsC, rpColBrc);
            Mul<float, false>(ubT2, ubE4, ubSLo, 64ULL, repsC, rpColBrc);
            PipeBarrier<PIPE_V>();

            Sub<float, false>(ubE4, ubE2, ubT1, 64ULL, repsC, rpFlat);
            PipeBarrier<PIPE_V>();

            Sub<float, false>(ubE2, ubE4, ubT2, 64ULL, repsC, rpFlat);
            Mul<float, false>(ubT1, ubE0, ubSHi, 64ULL, repsC, rpColBrc);
            PipeBarrier<PIPE_V>();

            Sub<float, false>(ubE4, ubE2, ubT1, 64ULL, repsC, rpFlat);
            Mul<float, false>(ubT2, ubE0, ubSLo, 64ULL, repsC, rpColBrc);
            PipeBarrier<PIPE_V>();

            Sub<float, false>(ubE2, ubE4, ubT2, 64ULL, repsC, rpFlat);
            PipeBarrier<PIPE_V>();

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            Mul<float, false>(ubE4, ubE2, ubInvS0, 64ULL, repsC, rpColBrc);
            if (it > 0) {
                Div<float, false>(ubInvS1, ubOnes64, ubSum1, 64ULL, reps64, rpOnesBrc);
                And<uint16_t, false>(ubSHi.ReinterpretCast<uint16_t>(), ubSum1.ReinterpretCast<uint16_t>(),
                                     ubMaskHiU16, 128ULL, reps64, rpMask);
            }
            PipeBarrier<PIPE_V>();

            Add<float, false>(ubT1, ubQ0, ubE4, 64ULL, repsC, rpFlat);
            if (it > 0) {
                Sub<float, false>(ubSLo, ubSum1, ubSHi, 64ULL, reps64, rpFlat);
                Brcb(ubBrcInv, ubInvS1, repsC, rpRowBrc);
                Brcb(ubBrcSHi, ubSHi, repsC, rpRowBrc);
            }
            PipeBarrier<PIPE_V>();

            Abs<float, false>(ubE2, ubT1, 64ULL, repsC, rpUnaryFlat);
            PipeBarrier<PIPE_V>();
            Compares(ubSel0U8, ubE2, MSG_N8_SAFE_FINITE_LIM, CMPMODE::LT, matAl256);
            SetMaskNorm();
            set_vector_mask(~0ULL, ~0ULL);
            PipeBarrier<PIPE_V>();

            Select(ubE0, ubSel0U8, ubT1, ubQ0, SELMODE::VSEL_TENSOR_TENSOR_MODE, matElems);
            SetMaskNorm();
            set_vector_mask(~0ULL, ~0ULL);
            PipeBarrier<PIPE_V>();
            if (it == 0) {
                break;
            }

            Mul<float, false>(ubQ0, ubE0, ubNorm1, 64ULL, repsC, rpFlat);
            Brcb(ubBrcSLo, ubSLo, repsC, rpRowBrc);
            if (kRow >= 2U) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                IssueLoadN8Step(ubNorm1, ubSum1, gmNorm, gmSum, kRow - 2U, tOff, curC, tDim);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }
            PipeBarrier<PIPE_V>();

            ReduceRowN8BoundVa(ubDotAlt, ubDot, ubDotEven, ubQ0, ubE4,
                               stride64, hiOff64, reps4Stride, repsV, dstRS, srcRS, reps8);
            Brcb(ubT1, ubDotAlt, repsC, rpRowBrc);
            PipeBarrier<PIPE_V>();

            Sub<float, false>(ubE2, ubE0, ubT1, 64ULL, repsC, rpFlat);
            PipeBarrier<PIPE_V>();
            Mul<float, false>(ubQ0, ubE2, ubBrcInv, 64ULL, repsC, rpFlat);
            PipeBarrier<PIPE_V>();

            And<uint16_t, false>(ubE4.ReinterpretCast<uint16_t>(), ubQ0.ReinterpretCast<uint16_t>(),
                                 ubMaskHiU16, 128ULL, repsC, rpMask);
            PipeBarrier<PIPE_V>();

            Sub<float, false>(ubE0, ubQ0, ubE4, 64ULL, repsC, rpFlat);
            Mul<float, false>(ubT1, ubE4, ubBrcSHi, 64ULL, repsC, rpFlat);
            Mul<float, false>(ubT2, ubE4, ubBrcSLo, 64ULL, repsC, rpFlat);
            PipeBarrier<PIPE_V>();

            Sub<float, false>(ubE4, ubE2, ubT1, 64ULL, repsC, rpFlat);
            PipeBarrier<PIPE_V>();

            Sub<float, false>(ubE2, ubE4, ubT2, 64ULL, repsC, rpFlat);
            Mul<float, false>(ubT1, ubE0, ubBrcSHi, 64ULL, repsC, rpFlat);
            PipeBarrier<PIPE_V>();

            Sub<float, false>(ubE4, ubE2, ubT1, 64ULL, repsC, rpFlat);
            Mul<float, false>(ubT2, ubE0, ubBrcSLo, 64ULL, repsC, rpFlat);
            PipeBarrier<PIPE_V>();

            Sub<float, false>(ubE2, ubE4, ubT2, 64ULL, repsC, rpFlat);
            PipeBarrier<PIPE_V>();

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Mul<float, false>(ubE4, ubE2, ubBrcInv, 64ULL, repsC, rpFlat);
            Div<float, false>(ubInvS0, ubOnes64, ubSum0, 64ULL, reps64, rpOnesBrc);
            And<uint16_t, false>(ubSHi.ReinterpretCast<uint16_t>(), ubSum0.ReinterpretCast<uint16_t>(),
                                 ubMaskHiU16, 128ULL, reps64, rpMask);
            PipeBarrier<PIPE_V>();

            Add<float, false>(ubT1, ubQ0, ubE4, 64ULL, repsC, rpFlat);
            Sub<float, false>(ubSLo, ubSum0, ubSHi, 64ULL, reps64, rpFlat);
            PipeBarrier<PIPE_V>();

            Abs<float, false>(ubE2, ubT1, 64ULL, repsC, rpUnaryFlat);
            PipeBarrier<PIPE_V>();
            Compares(ubSel0U8, ubE2, MSG_N8_SAFE_FINITE_LIM, CMPMODE::LT, matAl256);
            SetMaskNorm();
            set_vector_mask(~0ULL, ~0ULL);
            PipeBarrier<PIPE_V>();

            Select(ubE0, ubSel0U8, ubT1, ubQ0, SELMODE::VSEL_TENSOR_TENSOR_MODE, matElems);
            SetMaskNorm();
            set_vector_mask(~0ULL, ~0ULL);
            PipeBarrier<PIPE_V>();

            primedColDenom = true;
        }

        Mul<float, false>(ubQ0, ubE0, ubNorm1, 64ULL, repsC, rpFlat);
        PipeBarrier<PIPE_V>();
        ReduceRowN8BoundVa(ubDotAlt, ubDot, ubDotEven, ubQ0, ubE4,
                           stride64, hiOff64, reps4Stride, repsV, dstRS, srcRS, reps8);
        Brcb(ubT1, ubDotAlt, repsC, rpRowBrc);
        PipeBarrier<PIPE_V>();
        Sub<float, false>(ubE4, ubE0, ubT1, 64ULL, repsC, rpFlat);
        PipeBarrier<PIPE_V>();
        Mul<float, false>(ubE2, ubE4, ubNorm1, 64ULL, repsC, rpFlat);
        PipeBarrier<PIPE_V>();

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(gmGradIn[static_cast<uint64_t>(tOff) * 64ULL], ubE2, matElems);
        if (localOff + N8_CMAX < tCount) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// ============================================================================
// ENGINE 2: Short-Iteration Micro-Kernel (numIters <= 2, Cold I-Cache < 1.5 KiB)
// ============================================================================
static __attribute__((noinline)) __aicore__ void RunN8DirectDivCoreRange(
    GM_ADDR gradOutput, GM_ADDR normOut, GM_ADDR sumOut, GM_ADDR gradInput,
    uint32_t tDim, uint32_t numIters, uint32_t tStart, uint32_t countAndCap)
{
    const uint32_t tCount = countAndCap & 0xFFFFFFU;
    const uint32_t maxC   = countAndCap >> 24U;

    InitVecCtrlFast();

    GlobalTensor<float> gmGradOut;
    GlobalTensor<float> gmNorm;
    GlobalTensor<float> gmSum;
    GlobalTensor<float> gmGradIn;
    gmGradOut.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gradOutput));
    gmNorm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(normOut));
    gmSum.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sumOut));
    gmGradIn.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gradInput));

    LocalTensor<float> ubE0(TPosition::VECCALC, N8_OFF_E0, N8_CMAX * 64U);
    LocalTensor<float> ubE2(TPosition::VECCALC, N8_OFF_E2, N8_CMAX * 64U);
    LocalTensor<float> ubE4(TPosition::VECCALC, N8_OFF_E4, N8_CMAX * 64U);
    LocalTensor<float> ubT1(TPosition::VECCALC, N8_OFF_T1, N8_CMAX * 64U);
    LocalTensor<float> ubQ0(TPosition::VECCALC, N8_OFF_Q0, N8_CMAX * 64U);
    LocalTensor<float> ubDotAlt(TPosition::VECCALC, N8_OFF_T2, 512U);
    LocalTensor<float> ubBrcInv(TPosition::VECCALC, N8_OFF_BRCINV, N8_CMAX * 64U);
    LocalTensor<float> ubNorm0(TPosition::VECCALC, N8_OFF_NORM0, N8_CMAX * 64U);
    LocalTensor<float> ubNorm1(TPosition::VECCALC, N8_OFF_NORM1, N8_CMAX * 64U);
    LocalTensor<float> ubSum0(TPosition::VECCALC, N8_OFF_SUM0, 512U);
    LocalTensor<float> ubSum1(TPosition::VECCALC, N8_OFF_SUM1, 512U);
    LocalTensor<float> ubDot(TPosition::VECCALC, N8_OFF_DOT, 512U);

    const uint32_t totalSteps = 2U * numIters;
    const uint32_t firstC = (maxC <= tCount) ? maxC : tCount;

    DataCopy(ubE0, gmGradOut[static_cast<uint64_t>(tStart) * 64ULL], firstC * 64U);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
    IssueLoadN8Step(ubNorm0, ubSum0, gmNorm, gmSum, totalSteps - 1U, tStart, firstC, tDim);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    IssueLoadN8Step(ubNorm1, ubSum1, gmNorm, gmSum, totalSteps - 2U, tStart, firstC, tDim);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

    const BinaryRepeatParams rpFlat{1U, 1U, 1U, 8U, 8U, 8U};
    const BinaryRepeatParams rpCol8To4{1U, 1U, 1U, 4U, 8U, 8U};
    const BinaryRepeatParams rpColPack01{1U, 4U, 4U, 8U, 32U, 32U};
    const BinaryRepeatParams rpColBrc{1U, 1U, 0U, 8U, 8U, 1U};
    const BrcbRepeatParams rpRowBrc{1U, 8U};

    #pragma clang loop unroll(disable)
    for (uint32_t localOff = 0U; localOff < tCount; localOff += maxC) {
        const uint32_t curC = ((localOff + maxC) <= tCount) ? maxC : (tCount - localOff);
        const uint32_t tOff = tStart + localOff;
        const uint32_t matElems = curC * 64U;
        const uint8_t repsC = static_cast<uint8_t>(curC);
        const uint8_t reps8 = static_cast<uint8_t>((curC + 7U) >> 3U);

        if (localOff > 0U) {
            DataCopy(ubE0, gmGradOut[static_cast<uint64_t>(tOff) * 64ULL], matElems);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            IssueLoadN8Step(ubNorm0, ubSum0, gmNorm, gmSum, totalSteps - 1U, tOff, curC, tDim);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            IssueLoadN8Step(ubNorm1, ubSum1, gmNorm, gmSum, totalSteps - 2U, tOff, curC, tDim);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (localOff > 0U) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }

        #pragma clang loop unroll(disable)
        for (int32_t it = static_cast<int32_t>(numIters) - 1; it >= 0; --it) {
            const uint32_t uIt = static_cast<uint32_t>(it);
            const uint32_t kCol = 2U * uIt + 1U;
            const uint32_t kRow = 2U * uIt;

            Mul<float, false>(ubQ0, ubE0, ubNorm0, 64ULL, repsC, rpFlat);
            PipeBarrier<PIPE_V>();

            Add<float, true>(ubT1, ubQ0[0U], ubQ0[32U], 32ULL, repsC, rpCol8To4);
            set_vector_mask(~0ULL, ~0ULL);
            PipeBarrier<PIPE_V>();

            Add<float, false>(ubDot,    ubT1[0U],  ubT1[8U],  64ULL, reps8, rpColPack01);
            Add<float, false>(ubDotAlt, ubT1[16U], ubT1[24U], 64ULL, reps8, rpColPack01);
            PipeBarrier<PIPE_V>();

            Add<float, false>(ubDot, ubDot, ubDotAlt, 64ULL, reps8, rpFlat);
            PipeBarrier<PIPE_V>();

            Sub<float, false>(ubE2, ubE0, ubDot, 64ULL, repsC, rpColBrc);
            PipeBarrier<PIPE_V>();

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            Div<float, false>(ubE0, ubE2, ubSum0, 64ULL, repsC, rpColBrc);
            if (it > 0) {
                Brcb(ubBrcInv, ubSum1, repsC, rpRowBrc);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                IssueLoadN8Step(ubNorm0, ubSum0, gmNorm, gmSum, kCol - 2U, tOff, curC, tDim);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }
            PipeBarrier<PIPE_V>();

            if (it == 0) {
                break;
            }

            Mul<float, false>(ubQ0, ubE0, ubNorm1, 64ULL, repsC, rpFlat);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            IssueLoadN8Step(ubNorm1, ubSum1, gmNorm, gmSum, kRow - 2U, tOff, curC, tDim);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            PipeBarrier<PIPE_V>();

            vcgadd(reinterpret_cast<__ubuf__ float*>(ubDotAlt.GetPhyAddr()),
                   reinterpret_cast<__ubuf__ float*>(ubQ0.GetPhyAddr()),
                   repsC, 1, 1, 8);
            PipeBarrier<PIPE_V>();

            Brcb(ubT1, ubDotAlt, repsC, rpRowBrc);
            PipeBarrier<PIPE_V>();

            Sub<float, false>(ubE2, ubE0, ubT1, 64ULL, repsC, rpFlat);
            PipeBarrier<PIPE_V>();

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Div<float, false>(ubE0, ubE2, ubBrcInv, 64ULL, repsC, rpFlat);
            PipeBarrier<PIPE_V>();
        }

        Mul<float, false>(ubQ0, ubE0, ubNorm1, 64ULL, repsC, rpFlat);
        PipeBarrier<PIPE_V>();
        vcgadd(reinterpret_cast<__ubuf__ float*>(ubDotAlt.GetPhyAddr()),
               reinterpret_cast<__ubuf__ float*>(ubQ0.GetPhyAddr()),
               repsC, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        Brcb(ubT1, ubDotAlt, repsC, rpRowBrc);
        PipeBarrier<PIPE_V>();
        Sub<float, false>(ubE4, ubE0, ubT1, 64ULL, repsC, rpFlat);
        PipeBarrier<PIPE_V>();
        Mul<float, false>(ubE2, ubE4, ubNorm1, 64ULL, repsC, rpFlat);
        PipeBarrier<PIPE_V>();

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(gmGradIn[static_cast<uint64_t>(tOff) * 64ULL], ubE2, matElems);
        if (localOff + maxC < tCount) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            PipeBarrier<PIPE_ALL>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
        }
    }
}

// ENGINE 3 (RunN8FastCoreRange) removed: curC <= 32 & numIters > 2 dispatches to MODE 8 (L8_SuperBatch),
// and rare large-T tCount <= 4 corners dispatch cleanly to RunN8SafeFallback, saving ~4 KiB .text.

// ============================================================================
// ENGINE 4: Rotation-2 96-Matrix Interleaved-Arena Hoisted-VA0..VA7 DekkerHi3
//   - Permanently hoisted VA0..VA7 eliminates ALL loop VA reloads & ALL Brcb calls
//   - Rotation-2 banks (Arena=B8, Q0/Norm1=B24, T1/Norm0=B40) cuts +16/+24 cflt
//   - Paired Vnchw (VA4/VA6 + VA0/VA2) frees T1 for zero-conflict r3*Inv0
//   - Tail-only SelectSafe (it < 2) eliminates 98% of long-iter clamp overhead
// ============================================================================
template <bool CLAMP_SPLIT>
static __attribute__((noinline)) __aicore__ void RunLarge104FastCoreRange(
    GM_ADDR gradOutput, GM_ADDR normOut, GM_ADDR sumOut, GM_ADDR gradInput,
    uint32_t tDim, uint32_t numIters, uint32_t tStart, uint32_t countAndCap)
{
    const uint32_t tCount = countAndCap & 0xFFFFFFU;
    const uint32_t maxC   = countAndCap >> 24U;

    InitVecCtrlFast();

    const __gm__ float* gmGradOut = reinterpret_cast<const __gm__ float*>(gradOutput);
    const __gm__ float* gmNorm    = reinterpret_cast<const __gm__ float*>(normOut);
    const __gm__ float* gmSum     = reinterpret_cast<const __gm__ float*>(sumOut);
    __gm__ float*       gmGradIn  = reinterpret_cast<__gm__ float*>(gradInput);

    LocalTensor<float> ubE0(TPosition::VECCALC, L8_OFF_E0, (L8_CMAX + 2U) * 64U);
    LocalTensor<float> ubDotT1(TPosition::VECCALC, L8_OFF_DOTT1, L8_CMAX * 8U);
    LocalTensor<float> ubNanAcc(TPosition::VECCALC, L8_OFF_NANACC, 64U);
    LocalTensor<float> ubArena(TPosition::VECCALC, L8_OFF_ARENA, L8_CMAX * 64U);
    LocalTensor<float> ubE2(TPosition::VECCALC, L8_OFF_E2, L8_CMAX * 64U);
    LocalTensor<int32_t> ubMaskEvenI32(TPosition::VECCALC, L8_OFF_MASKE, 64U);
    LocalTensor<float> ubNorm1(TPosition::VECCALC, L8_OFF_NORM1, L8_CMAX * 64U);
    LocalTensor<float> ubQ0(TPosition::VECCALC, L8_OFF_Q0, L8_CMAX * 64U);
    LocalTensor<int32_t> ubMaskSOddI32(TPosition::VECCALC, L8_OFF_MASKSO, 64U);
    LocalTensor<float> ubDotT0(TPosition::VECCALC, L8_OFF_DOTT0, L8_CMAX * 8U);
    LocalTensor<uint8_t> ubSel0U8(TPosition::VECCALC, L8_OFF_SEL0U8, 1024U);
    LocalTensor<float> ubOnesOdd(TPosition::VECCALC, L8_OFF_ONESO, 64U);
    LocalTensor<float> ubNorm0(TPosition::VECCALC, L8_OFF_NORM0, L8_CMAX * 64U);
    LocalTensor<float> ubT1(TPosition::VECCALC, L8_OFF_T1, L8_CMAX * 64U);
    LocalTensor<float> ubSHiTmp(TPosition::VECCALC, L8_OFF_SHITMP, L8_CMAX * 8U);
    LocalTensor<int32_t> ubMaskOddI32(TPosition::VECCALC, L8_OFF_MASKO, 64U);
    LocalTensor<float> ubSum0(TPosition::VECCALC, L8_OFF_SUM0, L8_CMAX * 8U);
    LocalTensor<float> ubSum1(TPosition::VECCALC, L8_OFF_SUM1, L8_CMAX * 8U);

    __ubuf__ float* pE0      = reinterpret_cast<__ubuf__ float*>(ubE0.GetPhyAddr());
    __ubuf__ float* pE0S1    = pE0 + 128U;  // +512B EVEN G0 (zero-in-place ping-pong!)
    __ubuf__ float* pE2      = reinterpret_cast<__ubuf__ float*>(ubE2.GetPhyAddr());
    __ubuf__ float* pQ0      = reinterpret_cast<__ubuf__ float*>(ubQ0.GetPhyAddr());
    __ubuf__ float* pT1      = reinterpret_cast<__ubuf__ float*>(ubT1.GetPhyAddr());
    __ubuf__ float* pNorm0   = reinterpret_cast<__ubuf__ float*>(ubNorm0.GetPhyAddr());
    __ubuf__ float* pNorm1   = reinterpret_cast<__ubuf__ float*>(ubNorm1.GetPhyAddr());
    __ubuf__ float* pDotT0   = reinterpret_cast<__ubuf__ float*>(ubDotT0.GetPhyAddr());
    __ubuf__ float* pDotT1   = reinterpret_cast<__ubuf__ float*>(ubDotT1.GetPhyAddr());
    __ubuf__ float* pSHiTmp  = reinterpret_cast<__ubuf__ float*>(ubSHiTmp.GetPhyAddr());
    __ubuf__ float* pOnesOdd = reinterpret_cast<__ubuf__ float*>(ubOnesOdd.GetPhyAddr());
    __ubuf__ float* pSum0    = reinterpret_cast<__ubuf__ float*>(ubSum0.GetPhyAddr());
    __ubuf__ float* pSum1    = reinterpret_cast<__ubuf__ float*>(ubSum1.GetPhyAddr());

    const uint32_t totalSteps = 2U * numIters;
    // 910B4 96 MiB L2 safe residency window (64 MiB): overlap next-tile gradOut MTE2 with MTE3
    // only when working set is L2-resident; on cold-HBM (>64 MiB) avoid 2-Stack HBM R/W turnaround.
    const uint64_t estTouchedBytes =
        static_cast<uint64_t>(tDim) * (128ULL + static_cast<uint64_t>(totalSteps) * 72ULL) * 4ULL;
    const bool prefetchGradOut = (estTouchedBytes <= (64ULL * 1024ULL * 1024ULL));
    // Read-once 32B-aligned streaming normOut/gradOut (>=16 MiB, L2 R_hit <= 3%): bypass L2 so
    // gmSum & gmGradIn write-combining stay 100% L2-resident and MTE2 avoids L2 allocation overhead.
    const bool bypassNormL2 = (estTouchedBytes > (64ULL * 1024ULL * 1024ULL));
    GlobalTensor<float> gmNormBypass;
    GlobalTensor<float> gmGradOutBypass;
    if (bypassNormL2) {
        gmNormBypass.SetGlobalBuffer(const_cast<__gm__ float*>(gmNorm));
        gmNormBypass.SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
        gmGradOutBypass.SetGlobalBuffer(const_cast<__gm__ float*>(gmGradOut));
        gmGradOutBypass.SetL2CacheHint<CacheRwMode::READ>(CacheMode::CACHE_MODE_DISABLE);
    }
    const uint32_t maxSumAl64 = CeilAlign64(maxC * 8U);
    const uint32_t firstC = (maxC <= tCount) ? maxC : tCount;
    const uint32_t firstVecElems = firstC * 8U;

    if (bypassNormL2) {
        DataCopy(ubE2, gmGradOutBypass[static_cast<uint64_t>(tStart) * 64ULL],
                 DataCopyParams{1U, static_cast<uint16_t>(firstC * 8U), 0U, 0U});
    } else {
        copy_gm_to_ubuf(pE2, gmGradOut + static_cast<uint64_t>(tStart) * 64ULL, 0, 1, static_cast<uint16_t>(firstC * 8U), 0, 0);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
    IssueLoadN8StepL2Aware(ubNorm0, pNorm0, pSum0, gmNormBypass, gmNorm, gmSum, bypassNormL2, totalSteps - 1U, tStart, firstC, tDim);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    IssueLoadN8StepL2Aware(ubNorm1, pNorm1, pSum1, gmNormBypass, gmNorm, gmSum, bypassNormL2, totalSteps - 2U, tStart, firstC, tDim);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

    Duplicate<float>(ubOnesOdd, 1.0f, 64);
    Duplicate<int32_t>(ubMaskEvenI32, -256, 64);   // 0xFFFFFF00 -> 16-bit qHi
    Duplicate<int32_t>(ubMaskOddI32,  -256, 64);   // 0xFFFFFF00 -> 16-bit qHi
    Duplicate<int32_t>(ubMaskSOddI32, -65536, 64); // 0xFFFF0000 -> 8-bit s0/s1
    if constexpr (!CLAMP_SPLIT) {
        Duplicate<float>(ubNanAcc, 0.0f, 64);
    }
    if (firstVecElems < maxSumAl64) {
        Duplicate<float>(ubSum0[firstVecElems], 1.0f, maxSumAl64 - firstVecElems);
        Duplicate<float>(ubSum1[firstVecElems], 1.0f, maxSumAl64 - firstVecElems);
    }
    InitVaAll8RegsN8(reinterpret_cast<uint64_t>(ubE0.GetPhyAddr()),
                     reinterpret_cast<uint64_t>(ubE2.GetPhyAddr()),
                     reinterpret_cast<uint64_t>(ubNorm1.GetPhyAddr()),
                     reinterpret_cast<uint64_t>(ubT1.GetPhyAddr()));
    SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
    PipeBarrier<PIPE_V>();

    __ubuf__ float* pArena   = reinterpret_cast<__ubuf__ float*>(ubArena.GetPhyAddr());
    __ubuf__ float* pADot    = pArena;        // B8  ODD
    __ubuf__ float* pAInv0   = pArena + 8U;   // B9  ODD
    __ubuf__ float* pAS0     = pArena + 16U;  // B10 ODD
    __ubuf__ float* pAS1     = pArena + 24U;  // B11 ODD
    __ubuf__ float* pAS2     = pArena + 32U;  // B12 ODD
    __ubuf__ float* pAInv1   = pArena + 40U;  // B13 ODD

    __ubuf__ uint16_t* pE2U16       = reinterpret_cast<__ubuf__ uint16_t*>(pE2);
    __ubuf__ uint16_t* pT1U16       = reinterpret_cast<__ubuf__ uint16_t*>(pT1);
    __ubuf__ uint16_t* pQ0U16       = reinterpret_cast<__ubuf__ uint16_t*>(pQ0);
    __ubuf__ uint16_t* pSum0U16     = reinterpret_cast<__ubuf__ uint16_t*>(pSum0);
    __ubuf__ uint16_t* pSum1U16     = reinterpret_cast<__ubuf__ uint16_t*>(pSum1);
    __ubuf__ uint16_t* pDotT0U16    = reinterpret_cast<__ubuf__ uint16_t*>(pDotT0);
    __ubuf__ uint16_t* pDotT1U16    = reinterpret_cast<__ubuf__ uint16_t*>(pDotT1);
    __ubuf__ uint16_t* pSHiTmpU16   = reinterpret_cast<__ubuf__ uint16_t*>(pSHiTmp);
    __ubuf__ uint16_t* pAS0U16      = reinterpret_cast<__ubuf__ uint16_t*>(pAS0);
    __ubuf__ uint16_t* pAS1U16      = reinterpret_cast<__ubuf__ uint16_t*>(pAS1);
    __ubuf__ uint16_t* pMaskEvenU16 = reinterpret_cast<__ubuf__ uint16_t*>(ubMaskEvenI32.GetPhyAddr());
    __ubuf__ uint16_t* pMaskOddU16  = reinterpret_cast<__ubuf__ uint16_t*>(ubMaskOddI32.GetPhyAddr());
    __ubuf__ uint16_t* pMaskSOddU16 = reinterpret_cast<__ubuf__ uint16_t*>(ubMaskSOddI32.GetPhyAddr());
    const UnaryRepeatParams rpUnaryFlat{1U, 1U, 8U, 8U};

    #pragma clang loop unroll(disable)
    for (uint32_t localOff = 0U; localOff < tCount; localOff += maxC) {
        const uint32_t curC = ((localOff + maxC) <= tCount) ? maxC : (tCount - localOff);
        const uint32_t tOff = tStart + localOff;
        const uint32_t matElems = curC * 64U;
        const uint32_t matAl256 = ((curC + 3U) & ~3U) * 64U;
        const uint32_t vecElems = curC * 8U;
        const uint8_t repsC = static_cast<uint8_t>(curC);
        const uint8_t evenRepsC = static_cast<uint8_t>((curC + 1U) >> 1U);
        const uint8_t oddRepsC  = static_cast<uint8_t>(curC >> 1U);
        const uint8_t reps8 = static_cast<uint8_t>((curC + 7U) >> 3U);
        const uint8_t reps64 = static_cast<uint8_t>((vecElems + 63U) >> 6U);
        const uint8_t repsV = static_cast<uint8_t>((curC + 1U) >> 1U);
        const uint8_t rs16  = (repsV > 1U) ? 16U : 0U;
        const bool hasNextTile = ((localOff + maxC) < tCount);
        const uint32_t nextLocalOff = localOff + maxC;
        const uint32_t nextTOff = tStart + nextLocalOff;
        const uint32_t nextC = ((nextLocalOff + maxC) <= tCount) ? maxC : (tCount - nextLocalOff);

        if (localOff == 0U) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            vmul(pQ0, pE2, pNorm0, repsC, 1, 1, 1, 8, 8, 8);
            vdiv(pAInv0, pOnesOdd, pSum0, reps64, 8, 0, 1, 64, 0, 8);
            vand(pSHiTmpU16, pSum0U16, pMaskSOddU16, reps64, 1, 1, 1, 8, 8, 0);
            vand(pAS0U16,    pSum0U16, pMaskSOddU16, reps64, 8, 1, 1, 64, 8, 0);
            PipeBarrier<PIPE_V>();
            vsub(pDotT0, pSum0, pSHiTmp, reps64, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            vand(pSHiTmpU16, pDotT0U16, pMaskSOddU16, reps64, 1, 1, 1, 8, 8, 0);
            vand(pAS1U16,    pDotT0U16, pMaskSOddU16, reps64, 8, 1, 1, 64, 8, 0);
            PipeBarrier<PIPE_V>();
            vsub(pAS2, pDotT0, pSHiTmp, reps64, 8, 1, 1, 64, 8, 8);
        } else if (prefetchGradOut) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            vadds(pE2, pQ0, 0.0f, repsC, 1, 1, 8, 8);
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            vmul(pQ0, pE2, pNorm0, repsC, 1, 1, 1, 8, 8, 8);
            vdiv(pAInv0, pOnesOdd, pSum0, reps64, 8, 0, 1, 64, 0, 8);
            vand(pSHiTmpU16, pSum0U16, pMaskSOddU16, reps64, 1, 1, 1, 8, 8, 0);
            vand(pAS0U16,    pSum0U16, pMaskSOddU16, reps64, 8, 1, 1, 64, 8, 0);
            PipeBarrier<PIPE_V>();
            vsub(pDotT0, pSum0, pSHiTmp, reps64, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            vand(pSHiTmpU16, pDotT0U16, pMaskSOddU16, reps64, 1, 1, 1, 8, 8, 0);
            vand(pAS1U16,    pDotT0U16, pMaskSOddU16, reps64, 8, 1, 1, 64, 8, 0);
            PipeBarrier<PIPE_V>();
            vsub(pAS2, pDotT0, pSHiTmp, reps64, 8, 1, 1, 64, 8, 8);
        } else {
            // Cold-HBM path: keep MTE3 write 100% solo (zero 2-Stack R/W collision), then issue
            // gradOut FIRST in MTE2 FIFO (zero §33 head-of-line blocking) followed immediately by pNorm1!
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
            DataCopy(ubE2, gmGradOutBypass[static_cast<uint64_t>(tOff) * 64ULL],
                     DataCopyParams{1U, static_cast<uint16_t>(curC * 8U), 0U, 0U});
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);

            if (vecElems < maxSumAl64) {
                Duplicate<float>(ubSum1[vecElems], 1.0f, maxSumAl64 - vecElems);
                SetMaskNorm();
                set_vector_mask(~0ULL, ~0ULL);
                PipeBarrier<PIPE_V>();
            }
            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            IssueLoadN8StepL2Aware(ubNorm1, pNorm1, pSum1, gmNormBypass, gmNorm, gmSum, bypassNormL2, totalSteps - 2U, tOff, curC, tDim);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            vdiv(pAInv0, pOnesOdd, pSum0, reps64, 8, 0, 1, 64, 0, 8);
            vand(pSHiTmpU16, pSum0U16, pMaskSOddU16, reps64, 1, 1, 1, 8, 8, 0);
            vand(pAS0U16,    pSum0U16, pMaskSOddU16, reps64, 8, 1, 1, 64, 8, 0);
            PipeBarrier<PIPE_V>();
            vsub(pDotT0, pSum0, pSHiTmp, reps64, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();
            vand(pSHiTmpU16, pDotT0U16, pMaskSOddU16, reps64, 1, 1, 1, 8, 8, 0);
            vand(pAS1U16,    pDotT0U16, pMaskSOddU16, reps64, 8, 1, 1, 64, 8, 0);
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            vmul(pQ0, pE2, pNorm0, repsC, 1, 1, 1, 8, 8, 8);
            vsub(pAS2, pDotT0, pSHiTmp, reps64, 8, 1, 1, 64, 8, 8);
            PipeBarrier<PIPE_V>();
        }

        #pragma clang loop unroll(disable)
        for (int32_t it = static_cast<int32_t>(numIters) - 1; it >= 0; --it) {
            const uint32_t uIt = static_cast<uint32_t>(it);
            const uint32_t kCol = 2U * uIt + 1U;
            const uint32_t kRow = 2U * uIt;

            // === Col Half ([m, r, c]): 3-Slab Zero-Conflict DekkerHi3 (16 x (8+8+8)) ===
            if (it > 0) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                IssueLoadN8StepL2Aware(ubNorm0, pNorm0, pSum0, gmNormBypass, gmNorm, gmSum, bypassNormL2, kCol - 2U, tOff, curC, tDim);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            } else if (hasNextTile) {
                const uint32_t nextVecElems = nextC * 8U;
                if (nextVecElems < maxSumAl64) {
                    Duplicate<float>(ubSum0[nextVecElems], 1.0f, maxSumAl64 - nextVecElems);
                    SetMaskNorm();
                    set_vector_mask(~0ULL, ~0ULL);
                    PipeBarrier<PIPE_V>();
                }
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                IssueLoadN8StepL2Aware(ubNorm0, pNorm0, pSum0, gmNormBypass, gmNorm, gmSum, bypassNormL2, totalSteps - 1U, nextTOff, nextC, tDim);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }

            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            vadd(pE0, pQ0, pQ0 + 32U, repsC, 1, 1, 1, 4, 8, 8);
            set_vector_mask(~0ULL, ~0ULL);
            PipeBarrier<PIPE_V>();

            vadd(pDotT0, pE0,    pE0 + 8U,  reps8, 1, 4, 4, 8,  32, 32);
            PipeBarrier<PIPE_V>();
            vadd(pDotT1, pDotT0, pE0 + 16U, reps8, 1, 1, 4, 8,  8,  32);
            PipeBarrier<PIPE_V>();
            vadd(pADot,  pDotT1, pE0 + 24U, reps8, 8, 1, 4, 64, 8,  32);
            PipeBarrier<PIPE_V>();

            vsub(pE0S1, pE2, pADot, repsC, 1, 1, 0, 8, 8, 8);
            PipeBarrier<PIPE_V>();

            if constexpr (CLAMP_SPLIT) {
                if (__builtin_expect(it < 2, 0)) {
                    vmul(pQ0, pE0S1, pAInv0, repsC, 1, 1, 0, 8, 8, 8);
                    PipeBarrier<PIPE_V>();

                    vand(pE2U16, pQ0U16, pMaskEvenU16, evenRepsC, 1, 1, 1, 16, 16, 0);
                    if (oddRepsC > 0U) {
                        vand(pE2U16 + 128U, pQ0U16 + 128U, pMaskOddU16, oddRepsC, 1, 1, 1, 16, 16, 0);
                    }
                    PipeBarrier<PIPE_V>();

                    vmul(pT1, pE2, pAS0, repsC, 1, 1, 0, 8, 8, 8);
                    PipeBarrier<PIPE_V>();
                    vsub(pE0, pE0S1, pT1, repsC, 1, 1, 1, 8, 8, 8);
                    PipeBarrier<PIPE_V>();
                    vmul(pT1, pE2, pAS1, repsC, 1, 1, 0, 8, 8, 8);
                    PipeBarrier<PIPE_V>();
                    vsub(pE0S1, pE0, pT1, repsC, 1, 1, 1, 8, 8, 8);
                    PipeBarrier<PIPE_V>();
                    vmul(pT1, pE2, pAS2, repsC, 1, 1, 0, 8, 8, 8);
                    PipeBarrier<PIPE_V>();
                    vsub(pE0, pE0S1, pT1, repsC, 1, 1, 1, 8, 8, 8);
                    PipeBarrier<PIPE_V>();

                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                    vmul(pT1, pE0, pAInv0, repsC, 1, 1, 0, 8, 8, 8);
                    if (it > 0) {
                        vdiv(pAInv1, pOnesOdd, pSum1, reps64, 8, 0, 1, 64, 0, 8);
                        vand(pSHiTmpU16, pSum1U16, pMaskSOddU16, reps64, 1, 1, 1, 8, 8, 0);
                        vand(pAS0U16,    pSum1U16, pMaskSOddU16, reps64, 8, 1, 1, 64, 8, 0);
                    }
                    PipeBarrier<PIPE_V>();

                    vadd(pE0, pE2, pT1, repsC, 1, 1, 1, 8, 8, 8);
                    if (it > 0) {
                        vsub(pDotT1, pSum1, pSHiTmp, reps64, 1, 1, 1, 8, 8, 8);
                    }
                    PipeBarrier<PIPE_V>();

                    Abs<float, false>(ubT1, ubE0, 64ULL, repsC, rpUnaryFlat);
                    PipeBarrier<PIPE_V>();
                    Compares(ubSel0U8, ubT1, MSG_N8_SAFE_FINITE_LIM, CMPMODE::LT, matAl256);
                    SetMaskNorm();
                    set_vector_mask(~0ULL, ~0ULL);
                    PipeBarrier<PIPE_V>();
                    Select(ubE2, ubSel0U8, ubE0, ubQ0, SELMODE::VSEL_TENSOR_TENSOR_MODE, matElems);
                    SetMaskNorm();
                    set_vector_mask(~0ULL, ~0ULL);
                    PipeBarrier<PIPE_V>();
                    vadds(pE0, pE2, 0.0f, repsC, 1, 1, 8, 8);
                    PipeBarrier<PIPE_V>();
                    if (it == 0) {
                        break;
                    }
                    goto col_done_row_start;
                }
            }

            vmul(pT1, pE0S1, pAInv0, repsC, 1, 1, 0, 8, 8, 8);
            PipeBarrier<PIPE_V>();

            vand(pE2U16, pT1U16, pMaskEvenU16, evenRepsC, 1, 1, 1, 16, 16, 0);
            if (oddRepsC > 0U) {
                vand(pE2U16 + 128U, pT1U16 + 128U, pMaskOddU16, oddRepsC, 1, 1, 1, 16, 16, 0);
            }
            PipeBarrier<PIPE_V>();

            vmul(pT1, pE2, pAS0, repsC, 1, 1, 0, 8, 8, 8);
            vmul(pQ0, pE2, pAS1, repsC, 1, 1, 0, 8, 8, 8);
            PipeBarrier<PIPE_V>();

            vsub(pE0, pE0S1, pT1, repsC, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();

            vsub(pE0S1, pE0, pQ0,  repsC, 1, 1, 1, 8, 8, 8);
            vmul(pT1,   pE2, pAS2, repsC, 1, 1, 0, 8, 8, 8);
            PipeBarrier<PIPE_V>();

            vsub(pE0, pE0S1, pT1, repsC, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            vmul(pT1, pE0, pAInv0, repsC, 1, 1, 0, 8, 8, 8);
            if (it > 0) {
                vdiv(pAInv1, pOnesOdd, pSum1, reps64, 8, 0, 1, 64, 0, 8);
                vand(pSHiTmpU16, pSum1U16, pMaskSOddU16, reps64, 1, 1, 1, 8, 8, 0);
                vand(pAS0U16,    pSum1U16, pMaskSOddU16, reps64, 8, 1, 1, 64, 8, 0);
            }
            PipeBarrier<PIPE_V>();

            vadd(pE0, pE2, pT1, repsC, 1, 1, 1, 8, 8, 8);
            if (it == 0) {
                PipeBarrier<PIPE_V>();
                break;
            }
            vsub(pDotT1, pSum1, pSHiTmp, reps64, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();

        col_done_row_start:
            // === Row Half ([m, c, r]): Paired Vnchw + 3-Slab Zero-Conflict DekkerHi3 ===
            scatter_vnchwconv_b32(VA4, VA6, repsV, rs16, rs16);
            scatter_vnchwconv_b32(VA0, VA2, repsV, rs16, rs16);
            vand(pSHiTmpU16, pDotT1U16, pMaskSOddU16, reps64, 1, 1, 1, 8, 8, 0);
            vand(pAS1U16,    pDotT1U16, pMaskSOddU16, reps64, 8, 1, 1, 64, 8, 0);
            PipeBarrier<PIPE_V>();

            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            IssueLoadN8StepL2Aware(ubNorm1, pNorm1, pSum1, gmNormBypass, gmNorm, gmSum, bypassNormL2, kRow - 2U, tOff, curC, tDim);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

            vmul(pQ0, pE2, pT1, repsC, 1, 1, 1, 8, 8, 8);
            vsub(pAS2, pDotT1, pSHiTmp, reps64, 8, 1, 1, 64, 8, 8);
            PipeBarrier<PIPE_V>();

            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            vadd(pE0, pQ0, pQ0 + 32U, repsC, 1, 1, 1, 4, 8, 8);
            set_vector_mask(~0ULL, ~0ULL);
            PipeBarrier<PIPE_V>();

            vadd(pDotT0, pE0,    pE0 + 8U,  reps8, 1, 4, 4, 8,  32, 32);
            PipeBarrier<PIPE_V>();
            vadd(pDotT1, pDotT0, pE0 + 16U, reps8, 1, 1, 4, 8,  8,  32);
            PipeBarrier<PIPE_V>();
            vadd(pADot,  pDotT1, pE0 + 24U, reps8, 8, 1, 4, 64, 8,  32);
            PipeBarrier<PIPE_V>();

            vsub(pE0S1, pE2, pADot, repsC, 1, 1, 0, 8, 8, 8);
            PipeBarrier<PIPE_V>();

            if constexpr (CLAMP_SPLIT) {
                if (__builtin_expect(it < 2, 0)) {
                    vmul(pQ0, pE0S1, pAInv1, repsC, 1, 1, 0, 8, 8, 8);
                    PipeBarrier<PIPE_V>();

                    vand(pE2U16, pQ0U16, pMaskEvenU16, evenRepsC, 1, 1, 1, 16, 16, 0);
                    if (oddRepsC > 0U) {
                        vand(pE2U16 + 128U, pQ0U16 + 128U, pMaskOddU16, oddRepsC, 1, 1, 1, 16, 16, 0);
                    }
                    PipeBarrier<PIPE_V>();

                    vmul(pT1, pE2, pAS0, repsC, 1, 1, 0, 8, 8, 8);
                    PipeBarrier<PIPE_V>();
                    vsub(pE0, pE0S1, pT1, repsC, 1, 1, 1, 8, 8, 8);
                    PipeBarrier<PIPE_V>();
                    vmul(pT1, pE2, pAS1, repsC, 1, 1, 0, 8, 8, 8);
                    PipeBarrier<PIPE_V>();
                    vsub(pE0S1, pE0, pT1, repsC, 1, 1, 1, 8, 8, 8);
                    PipeBarrier<PIPE_V>();
                    vmul(pT1, pE2, pAS2, repsC, 1, 1, 0, 8, 8, 8);
                    PipeBarrier<PIPE_V>();
                    vsub(pE0, pE0S1, pT1, repsC, 1, 1, 1, 8, 8, 8);
                    PipeBarrier<PIPE_V>();

                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    vmul(pT1, pE0, pAInv1, repsC, 1, 1, 0, 8, 8, 8);
                    vdiv(pAInv0, pOnesOdd, pSum0, reps64, 8, 0, 1, 64, 0, 8);
                    vand(pSHiTmpU16, pSum0U16, pMaskSOddU16, reps64, 1, 1, 1, 8, 8, 0);
                    vand(pAS0U16,    pSum0U16, pMaskSOddU16, reps64, 8, 1, 1, 64, 8, 0);
                    PipeBarrier<PIPE_V>();

                    vadd(pE0, pE2, pT1, repsC, 1, 1, 1, 8, 8, 8);
                    vsub(pDotT0, pSum0, pSHiTmp, reps64, 1, 1, 1, 8, 8, 8);
                    PipeBarrier<PIPE_V>();

                    Abs<float, false>(ubT1, ubE0, 64ULL, repsC, rpUnaryFlat);
                    PipeBarrier<PIPE_V>();
                    Compares(ubSel0U8, ubT1, MSG_N8_SAFE_FINITE_LIM, CMPMODE::LT, matAl256);
                    SetMaskNorm();
                    set_vector_mask(~0ULL, ~0ULL);
                    PipeBarrier<PIPE_V>();
                    Select(ubE2, ubSel0U8, ubE0, ubQ0, SELMODE::VSEL_TENSOR_TENSOR_MODE, matElems);
                    SetMaskNorm();
                    set_vector_mask(~0ULL, ~0ULL);
                    PipeBarrier<PIPE_V>();
                    vadds(pE0, pE2, 0.0f, repsC, 1, 1, 8, 8);
                    PipeBarrier<PIPE_V>();
                    goto row_done_next_col;
                }
            }

            vmul(pT1, pE0S1, pAInv1, repsC, 1, 1, 0, 8, 8, 8);
            PipeBarrier<PIPE_V>();

            vand(pE2U16, pT1U16, pMaskEvenU16, evenRepsC, 1, 1, 1, 16, 16, 0);
            if (oddRepsC > 0U) {
                vand(pE2U16 + 128U, pT1U16 + 128U, pMaskOddU16, oddRepsC, 1, 1, 1, 16, 16, 0);
            }
            PipeBarrier<PIPE_V>();

            vmul(pT1, pE2, pAS0, repsC, 1, 1, 0, 8, 8, 8);
            vmul(pQ0, pE2, pAS1, repsC, 1, 1, 0, 8, 8, 8);
            PipeBarrier<PIPE_V>();

            vsub(pE0, pE0S1, pT1, repsC, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();

            vsub(pE0S1, pE0, pQ0,  repsC, 1, 1, 1, 8, 8, 8);
            vmul(pT1,   pE2, pAS2, repsC, 1, 1, 0, 8, 8, 8);
            PipeBarrier<PIPE_V>();

            vsub(pE0, pE0S1, pT1, repsC, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            vmul(pT1, pE0, pAInv1, repsC, 1, 1, 0, 8, 8, 8);
            vdiv(pAInv0, pOnesOdd, pSum0, reps64, 8, 0, 1, 64, 0, 8);
            vand(pSHiTmpU16, pSum0U16, pMaskSOddU16, reps64, 1, 1, 1, 8, 8, 0);
            vand(pAS0U16,    pSum0U16, pMaskSOddU16, reps64, 8, 1, 1, 64, 8, 0);
            PipeBarrier<PIPE_V>();

            vadd(pE0, pE2, pT1, repsC, 1, 1, 1, 8, 8, 8);
            vsub(pDotT0, pSum0, pSHiTmp, reps64, 1, 1, 1, 8, 8, 8);
            PipeBarrier<PIPE_V>();

        row_done_next_col:
            scatter_vnchwconv_b32(VA4, VA6, repsV, rs16, rs16);
            vand(pSHiTmpU16, pDotT0U16, pMaskSOddU16, reps64, 1, 1, 1, 8, 8, 0);
            vand(pAS1U16,    pDotT0U16, pMaskSOddU16, reps64, 8, 1, 1, 64, 8, 0);
            PipeBarrier<PIPE_V>();

            vmul(pQ0, pE2, pNorm0, repsC, 1, 1, 1, 8, 8, 8);
            vsub(pAS2, pDotT0, pSHiTmp, reps64, 8, 1, 1, 64, 8, 8);
            PipeBarrier<PIPE_V>();
        }

        // Epilogue (k = 0): pair VA4/VA6 (g -> g^T) and VA0/VA2 (nm_0 -> nm_0^T) together!
        scatter_vnchwconv_b32(VA4, VA6, repsV, rs16, rs16);
        scatter_vnchwconv_b32(VA0, VA2, repsV, rs16, rs16);
        PipeBarrier<PIPE_V>();
        if (hasNextTile && prefetchGradOut) {
            const uint32_t nextVecElems = nextC * 8U;
            if (nextVecElems < maxSumAl64) {
                Duplicate<float>(ubSum1[nextVecElems], 1.0f, maxSumAl64 - nextVecElems);
                SetMaskNorm();
                set_vector_mask(~0ULL, ~0ULL);
                PipeBarrier<PIPE_V>();
            }
            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            IssueLoadN8StepRaw(pNorm1, pSum1, gmNorm, gmSum, totalSteps - 2U, nextTOff, nextC, tDim);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }
        vmul(pQ0, pE2, pT1, repsC, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadd(pE0, pQ0, pQ0 + 32U, repsC, 1, 1, 1, 4, 8, 8);
        set_vector_mask(~0ULL, ~0ULL);
        PipeBarrier<PIPE_V>();
        if (hasNextTile && prefetchGradOut) {
            // pQ0 is dead for the rest of Epilogue + MTE3 + NanTrap (~1.5us overlap hides nextTile gradOut HBM RTT!)
            SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
            copy_gm_to_ubuf(pQ0, gmGradOut + static_cast<uint64_t>(nextTOff) * 64ULL,
                            0, 1, static_cast<uint16_t>(nextC * 8U), 0, 0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        }
        vadd(pDotT0, pE0,    pE0 + 8U,  reps8, 1, 4, 4, 8,  32, 32);
        PipeBarrier<PIPE_V>();
        vadd(pDotT1, pDotT0, pE0 + 16U, reps8, 1, 1, 4, 8,  8,  32);
        PipeBarrier<PIPE_V>();
        vadd(pADot,  pDotT1, pE0 + 24U, reps8, 8, 1, 4, 64, 8,  32);
        PipeBarrier<PIPE_V>();
        vsub(pE0S1, pE2, pADot, repsC, 1, 1, 0, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vmul(pE0, pE0S1, pT1, repsC, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        scatter_vnchwconv_b32(VA4, VA6, repsV, rs16, rs16);
        PipeBarrier<PIPE_V>();

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        copy_ubuf_to_gm(gmGradIn + static_cast<uint64_t>(tOff) * 64ULL, pE2, 0, 1, static_cast<uint16_t>(curC * 8U), 0, 0);
        if (hasNextTile) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }

        // Overlaps with MTE3 DMA read of ubE2 and MTE2 prefetch of nextTile gradOut/norm0/norm1!
        if constexpr (!CLAMP_SPLIT) {
            AccumulateNanTrapN8(ubNanAcc, ubE2, ubT1, curC);
        }
    }

    if constexpr (!CLAMP_SPLIT) {
        if (__builtin_expect(HasAnyNanInAcc64N8(ubNanAcc), 0)) {
            PipeBarrier<PIPE_ALL>();
            RunN8SafeFallback(gradOutput, normOut, sumOut, gradInput, tDim, numIters, tStart, tCount);
        }
    }
}

__aicore__ inline void RunN8CoreRange(GM_ADDR gradOutput, GM_ADDR normOut, GM_ADDR sumOut, GM_ADDR gradInput,
                                      uint32_t tDim, uint32_t numIters, uint32_t tStart, uint32_t tCount,
                                      uint32_t tileSamples)
{
    if (numIters <= MSG_N8_DIRECT_DIV_ITERS) {
        const uint32_t maxCSmall = (tileSamples <= N8_CMAX) ? tileSamples : N8_CMAX;
        RunN8DirectDivCoreRange(gradOutput, normOut, sumOut, gradInput, tDim, numIters, tStart,
                                (tCount & 0xFFFFFFU) | (maxCSmall << 24U));
        return;
    }
    if (tCount > MSG_N8_ARENA_MIN_SAMPLES) {
        const uint32_t maxCLarge = (tileSamples <= L8_CMAX) ? tileSamples : L8_CMAX;
        const uint32_t countAndCap = (tCount & 0xFFFFFFU) | (maxCLarge << 24U);
        if (2U * numIters <= MSG_N8_EXP_SAFE_MAX_STEPS) {
            RunLarge104FastCoreRange<false>(gradOutput, normOut, sumOut, gradInput, tDim, numIters, tStart, countAndCap);
        } else {
            RunLarge104FastCoreRange<true>(gradOutput, normOut, sumOut, gradInput, tDim, numIters, tStart, countAndCap);
        }
        return;
    }
    RunN8SafeFallback(gradOutput, normOut, sumOut, gradInput, tDim, numIters, tStart, tCount);
}

// ============================================================================
// MODE 7: N = 8 Tiny Whole-Batch (T <= 16, K <= 2) Direct-Div Micro-Kernel (_7)
//   - Zero-branch straight-line K=2 hot path (~700 B cold L1I!) + noinline K=1 cold leaf
//   - Permanent mask=~0ULL (zero set_vector_mask switches) + Wave-0/1A/1B progressive DMA
//   - Generalizes over any (tStart, curC <= 16, K in {1, 2}) for 1-core or hetero-AIC split
// ============================================================================
static __attribute__((noinline)) __aicore__ void RunN8TinyK1Cold(
    GM_ADDR gradOutput, GM_ADDR normOut, GM_ADDR sumOut, GM_ADDR gradInput,
    uint32_t tDim, uint32_t tStart, uint32_t curC)
{
    __gm__ float* gmGradOut = reinterpret_cast<__gm__ float*>(gradOutput);
    __gm__ float* gmNorm    = reinterpret_cast<__gm__ float*>(normOut);
    __gm__ float* gmSum     = reinterpret_cast<__gm__ float*>(sumOut);
    __gm__ float* gmGradIn  = reinterpret_cast<__gm__ float*>(gradInput);

    __ubuf__ float* pE0      = reinterpret_cast<__ubuf__ float*>(0ULL);
    __ubuf__ float* pE2      = reinterpret_cast<__ubuf__ float*>(5120ULL);
    __ubuf__ float* pDotE    = reinterpret_cast<__ubuf__ float*>(10240ULL);
    __ubuf__ float* pQ0      = reinterpret_cast<__ubuf__ float*>(15616ULL);
    __ubuf__ float* pT1      = reinterpret_cast<__ubuf__ float*>(20736ULL);
    __ubuf__ float* pDotO    = reinterpret_cast<__ubuf__ float*>(25856ULL);
    __ubuf__ float* pSumAll  = reinterpret_cast<__ubuf__ float*>(36096ULL);
    __ubuf__ float* pNormAll = reinterpret_cast<__ubuf__ float*>(44288ULL);

    const uint8_t  repsC     = static_cast<uint8_t>(curC);
    const uint16_t matBlocks = static_cast<uint16_t>(curC << 3U);
    const uint16_t sumBlocks = static_cast<uint16_t>(curC);
    const uint64_t goOff     = static_cast<uint64_t>(tStart) << 6U;
    const uint64_t sumOff    = static_cast<uint64_t>(tStart) << 3U;
    const uint64_t matStepF  = static_cast<uint64_t>(tDim) << 6U;
    const uint64_t sumStepF  = static_cast<uint64_t>(tDim) << 3U;

    copy_gm_to_ubuf(pE0,              gmGradOut + goOff,          0, 1, matBlocks, 0, 0);
    copy_gm_to_ubuf(pNormAll + 1152U, gmNorm + matStepF + goOff,  0, 1, matBlocks, 0, 0);
    copy_gm_to_ubuf(pSumAll  +  384U, gmSum  + sumStepF + sumOff, 0, 1, sumBlocks, 0, 0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
    copy_gm_to_ubuf(pNormAll,         gmNorm + goOff,             0, 1, matBlocks, 0, 0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    InitVecCtrlFast();
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);

    vmul(pQ0,   pE0,   pNormAll + 1152U, repsC, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
    vadd(pT1,   pQ0,   pQ0 + 32U,        repsC, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
    vadd(pDotE, pT1,   pT1 + 16U,        repsC, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
    vadd(pDotO, pDotE, pDotE + 8U,       repsC, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
    vsub(pE2,   pE0,   pDotO,            repsC, 1, 1, 0, 8, 8, 8); PipeBarrier<PIPE_V>();
    vdiv(pE0,   pE2,   pSumAll + 384U,   repsC, 1, 1, 0, 8, 8, 1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    PipeBarrier<PIPE_V>();

    vmul(pQ0, pE0, pNormAll, repsC, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
    vcgadd(pDotE, pQ0, repsC, 1, 1, 8); PipeBarrier<PIPE_V>();
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(pT1),
          reinterpret_cast<__ubuf__ uint32_t*>(pDotE), 1, 8, repsC); PipeBarrier<PIPE_V>();
    vsub(pE2, pE0, pT1,      repsC, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
    vmul(pE0, pE2, pNormAll, repsC, 1, 1, 1, 8, 8, 8);

    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(gmGradIn + goOff, pE0, 0, 1, matBlocks, 0, 0);
}

__aicore__ inline void RunN8TinySingleMat(GM_ADDR gradOutput, GM_ADDR normOut, GM_ADDR sumOut,
                                          GM_ADDR gradInput, uint32_t tDim, uint32_t numIters,
                                          uint32_t tStart, uint32_t curC)
{
    if (__builtin_expect(numIters != 2U, 0)) {
        RunN8TinyK1Cold(gradOutput, normOut, sumOut, gradInput, tDim, tStart, curC);
        return;
    }

    __gm__ float* gmGradOut = reinterpret_cast<__gm__ float*>(gradOutput);
    __gm__ float* gmNorm    = reinterpret_cast<__gm__ float*>(normOut);
    __gm__ float* gmSum     = reinterpret_cast<__gm__ float*>(sumOut);
    __gm__ float* gmGradIn  = reinterpret_cast<__gm__ float*>(gradInput);

    // 48-Bank parity-clean 16-matrix slots with 9-block 2-repeat column reduction (zero set_vector_mask!)
    __ubuf__ float* pE0      = reinterpret_cast<__ubuf__ float*>(0ULL);      // EVEN B0:  4096B
    __ubuf__ float* pE2      = reinterpret_cast<__ubuf__ float*>(5120ULL);   // EVEN B16: 4096B
    __ubuf__ float* pDotE    = reinterpret_cast<__ubuf__ float*>(10240ULL);  // EVEN B32:  512B
    __ubuf__ float* pDotO    = reinterpret_cast<__ubuf__ float*>(11008ULL);  // ODD  B8:   512B
    __ubuf__ float* pDotOut  = reinterpret_cast<__ubuf__ float*>(12544ULL);  // ODD  B8:  4096B
    __ubuf__ float* pQ0      = reinterpret_cast<__ubuf__ float*>(17152ULL);  // ODD  B8:  4096B
    __ubuf__ float* pT1      = reinterpret_cast<__ubuf__ float*>(22272ULL);  // ODD  B24: 4608B (16*9 blks)
    __ubuf__ float* pBrcS    = reinterpret_cast<__ubuf__ float*>(27904ULL);  // ODD  B8:  4096B
    __ubuf__ float* pSumAll  = reinterpret_cast<__ubuf__ float*>(33024ULL);  // ODD  B24: 4 * 1536B
    __ubuf__ float* pNormAll = reinterpret_cast<__ubuf__ float*>(41216ULL);  // ODD  B40: 4 * 4608B -> 59648

    const uint8_t  repsC      = static_cast<uint8_t>(curC);
    const uint8_t  reps2      = static_cast<uint8_t>((curC + 7U) >> 3U);
    const uint16_t matBlocks  = static_cast<uint16_t>(curC << 3U);
    const uint16_t sumBlocks  = static_cast<uint16_t>(curC);
    const uint64_t goOff      = static_cast<uint64_t>(tStart) << 6U;
    const uint64_t sumOff     = static_cast<uint64_t>(tStart) << 3U;
    const uint64_t matStepF   = static_cast<uint64_t>(tDim) << 6U;
    const uint64_t sumStepF   = static_cast<uint64_t>(tDim) << 3U;
    const uint16_t normSrcGap = static_cast<uint16_t>((tDim - curC) << 3U);
    const uint16_t normDstGap = static_cast<uint16_t>(144U - matBlocks);
    const uint64_t normOff2   = matStepF << 1U;
    const uint64_t sumOff2    = sumStepF << 1U;

    // Wave 0 (EVENT_ID2): contiguous gradOut + norm[3] + sum[3] BEFORE InitVecCtrlFast()
    copy_gm_to_ubuf(pE0,              gmGradOut + goOff,                    0, 1, matBlocks, 0, 0);
    copy_gm_to_ubuf(pNormAll + 3456U, gmNorm + normOff2 + matStepF + goOff, 0, 1, matBlocks, 0, 0);
    copy_gm_to_ubuf(pSumAll  + 1152U, gmSum  + sumOff2  + sumStepF + sumOff,0, 1, sumBlocks, 0, 0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);

    // Wave 1A (EVENT_ID0): contiguous norm[2] + sum[2] for it=1 Row
    copy_gm_to_ubuf(pNormAll + 2304U, gmNorm + normOff2 + goOff,            0, 1, matBlocks, 0, 0);
    copy_gm_to_ubuf(pSumAll  +  768U, gmSum  + sumOff2  + sumOff,           0, 1, sumBlocks, 0, 0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    // Wave 1B (EVENT_ID1): 2D DMA for norm[0..1] + sum[1]
    copy_gm_to_ubuf(pNormAll,         gmNorm + goOff,                       0, 2, matBlocks, normSrcGap, normDstGap);
    copy_gm_to_ubuf(pSumAll  +  384U, gmSum  + sumStepF + sumOff,           0, 1, sumBlocks, 0, 0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

    InitVecCtrlFast();
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);

    // Step 3 (Col, k=3) — 9-block 2-repeat col reduction, permanent mask=~0ULL!
    vmul(pQ0,     pE0,   pNormAll + 3456U, repsC, 1, 1, 1,  8,  8,  8); PipeBarrier<PIPE_V>();
    vadd(pT1,     pQ0,   pQ0 + 32U,        repsC, 1, 1, 1,  9,  8,  8); PipeBarrier<PIPE_V>();
    vadd(pDotE,   pT1,   pT1 +  8U,        reps2, 1, 9, 9,  8, 72, 72); PipeBarrier<PIPE_V>();
    vadd(pDotO,   pDotE, pT1 + 16U,        reps2, 1, 1, 9,  8,  8, 72); PipeBarrier<PIPE_V>();
    vadd(pDotOut, pDotO, pT1 + 24U,        reps2, 8, 1, 9, 64,  8, 72); PipeBarrier<PIPE_V>();
    vsub(pE2,     pE0,   pDotOut,          repsC, 1, 1, 0,  8,  8,  8); PipeBarrier<PIPE_V>();
    vdiv(pE0,     pE2,   pSumAll + 1152U,  repsC, 1, 1, 0,  8,  8,  1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(pBrcS),
          reinterpret_cast<__ubuf__ uint32_t*>(pSumAll + 768U), 1, 8, repsC);
    PipeBarrier<PIPE_V>();

    // Step 2 (Row, k=2)
    vmul(pQ0, pE0, pNormAll + 2304U, repsC, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
    vcgadd(pDotE, pQ0, repsC, 1, 1, 8); PipeBarrier<PIPE_V>();
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(pT1),
          reinterpret_cast<__ubuf__ uint32_t*>(pDotE), 1, 8, repsC); PipeBarrier<PIPE_V>();
    vsub(pE2, pE0, pT1,   repsC, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
    vdiv(pE0, pE2, pBrcS, repsC, 1, 1, 1, 8, 8, 8);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    PipeBarrier<PIPE_V>();

    // Step 1 (Col, k=1)
    vmul(pQ0,     pE0,   pNormAll + 1152U, repsC, 1, 1, 1,  8,  8,  8); PipeBarrier<PIPE_V>();
    vadd(pT1,     pQ0,   pQ0 + 32U,        repsC, 1, 1, 1,  9,  8,  8); PipeBarrier<PIPE_V>();
    vadd(pDotE,   pT1,   pT1 +  8U,        reps2, 1, 9, 9,  8, 72, 72); PipeBarrier<PIPE_V>();
    vadd(pDotO,   pDotE, pT1 + 16U,        reps2, 1, 1, 9,  8,  8, 72); PipeBarrier<PIPE_V>();
    vadd(pDotOut, pDotO, pT1 + 24U,        reps2, 8, 1, 9, 64,  8, 72); PipeBarrier<PIPE_V>();
    vsub(pE2,     pE0,   pDotOut,          repsC, 1, 1, 0,  8,  8,  8); PipeBarrier<PIPE_V>();
    vdiv(pE0,     pE2,   pSumAll + 384U,   repsC, 1, 1, 0,  8,  8,  1); PipeBarrier<PIPE_V>();

    // Step 0 (Row, k=0)
    vmul(pQ0, pE0, pNormAll, repsC, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
    vcgadd(pDotE, pQ0, repsC, 1, 1, 8); PipeBarrier<PIPE_V>();
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(pT1),
          reinterpret_cast<__ubuf__ uint32_t*>(pDotE), 1, 8, repsC); PipeBarrier<PIPE_V>();
    vsub(pE2, pE0, pT1,      repsC, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
    vmul(pE0, pE2, pNormAll, repsC, 1, 1, 1, 8, 8, 8);

    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(gmGradIn + goOff, pE0, 0, 1, matBlocks, 0, 0);
}

} // namespace NsMhcSinkhornGrad

#endif // MSG_N8_H
