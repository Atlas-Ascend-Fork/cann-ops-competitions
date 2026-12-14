#ifndef MSG_N6_P64_INLINE_H
#define MSG_N6_P64_INLINE_H

#include "msg_common.h"
#include "msg_n6.h"

namespace NsMhcSinkhornGrad {

// ============================================================================
// Wave 2C Zero-Conflict Engine (MSG_TPL_N6_P64 = 11 -> symbol _10, isolated from _4!):
//   - 2-Pair-Slot Ring (910B4 2-Stack HBM friendly, matching 6b0ce7e4's 14.23 us!)
//   - Exact 48-bank verified Slice-2 Alt buffers (B0=132096, B8=135424 -> 0% BrcRow conflict!)
//   - Hoisted VA0/1/4/5 VnchwMatP64BoundT1 (2x9 reps) + Interleave
//   - 3-Call stride=24 0.00% Bank-Conflict AndMask (0% dst/mask collision, zero stride=48 stall!)
//   - Fused vand(pSHiAltO) + vsub(pSLoAltO) + vadd(pDotAltE) (deletes 8 PipeBarriers + 24 vadds reps!)
//   - Unrolled pIdx64 + hoisted set_mov_pad_val + Overlapped NanTrap (100% Zero-WA!)
//   - Static UB High-Water Mark = 175,616 B << 186,368 B (strictly below TMP_UB_OFFSET guard!)
// ============================================================================

// Slice 0 [0 .. 65,536)
constexpr uint32_t P64_OFF_G         =      0U; //  9216B, S0 EVEN B0  G0 ->   9216
constexpr uint32_t P64_OFF_QHI       =   9728U; //  9216B, S0 EVEN B16 G2 ->  18944
constexpr uint32_t P64_OFF_IDXSUM    =  19456U; //  1536B, S0 EVEN B32 G4 ->  20992
constexpr uint32_t P64_OFF_ROW4E     =  21504U; //  1536B, S0 EVEN B0  G0 ->  23040
constexpr uint32_t P64_OFF_SHI       =  23040U; //  1536B, S0 EVEN B0  G0 ->  24576
constexpr uint32_t P64_OFF_NORM      =  27904U; //  9216B, S0 ODD  B8  G1 ->  37120
constexpr uint32_t P64_OFF_SLO       =  37376U; //  1536B, S0 EVEN B16 G2 ->  38912 (distinct from pSHi B0!)
constexpr uint32_t P64_OFF_MASKFO    =  39168U; //  9216B, S0 ODD  B24 G3 ->  48384 (+256B = B32 EVEN! 1-call stride=8 vand!)
// Slice 1 [65,536 .. 131,072)
constexpr uint32_t P64_OFF_Q0        =  66304U; //  9216B, S1 ODD  B8  G1 ->  75520
constexpr uint32_t P64_OFF_T1        =  76032U; //  9216B, S1 ODD  B24 G3 ->  85248
constexpr uint32_t P64_OFF_T2        =  85760U; //  9216B, S1 ODD  B40 G5 ->  94976
constexpr uint32_t P64_OFF_INV       =  95488U; //  1536B, S1 ODD  B8  G1 ->  97024
constexpr uint32_t P64_OFF_SUM0      =  97024U; //  3072B, S1 ODD  B8  G1 -> 100096
constexpr uint32_t P64_OFF_ONES64    = 100864U; //  1536B, S1 EVEN B32 G4 -> 102400 (6-rep opposite-parity vdiv!)
constexpr uint32_t P64_OFF_RAWSUM    = 102912U; //  4 x 1536B = 6144B -> 109056 (2 pair slots)
// Slice 2 [131,072 .. 186,368) — EXACT 48-bank offsets: 132096%1536=0 (B0), 135424%1536=256 (B8), 137472%1536=768 (B24)!
constexpr uint32_t P64_OFF_DOTALTE   = 132096U; //  1536B, S2 EVEN B0  G0 -> 133632
constexpr uint32_t P64_OFF_INVALTE   = 133632U; //  1536B, S2 EVEN B0  G0 -> 135168
constexpr uint32_t P64_OFF_SHIALTO   = 135424U; //  1536B, S2 ODD  B8  G1 -> 136960
constexpr uint32_t P64_OFF_SLOALTO   = 137472U; //  1536B, S2 ODD  B24 G3 -> 139008 (distinct from pSumRow B8!)
constexpr uint32_t P64_OFF_RAWNORM   = 139264U; //  4 x 9216B = 36864B -> 176128 (<< 186368)

static __attribute__((noinline)) __aicore__ void PadTailF32P64(uint32_t ubOff, uint32_t startEl, uint32_t totalEl, float val)
{
    if (startEl >= totalEl) {
        return;
    }
    const uint32_t cnt = totalEl - startEl;
    __ubuf__ float* p = reinterpret_cast<__ubuf__ float*>(ubOff) + startEl;
    const uint32_t fullReps = cnt >> 6U;
    const uint32_t rem = cnt & 63U;
    if (fullReps > 0U) {
        set_vector_mask(~0ULL, ~0ULL);
        vector_dup(p, val, static_cast<uint8_t>(fullReps), 1U, 1U, 8U, 8U);
    }
    if (rem > 0U) {
        set_vector_mask(0ULL, (1ULL << rem) - 1ULL);
        vector_dup(p + (fullReps << 6U), val, 1U, 1U, 1U, 8U, 8U);
        set_vector_mask(~0ULL, ~0ULL);
    }
}

__aicore__ __attribute__((always_inline)) inline void IssueLoadN6P64StepRaw(
    uint32_t ubNormOff, uint32_t ubSumOff, uint32_t stepK, bool loadSum,
    __gm__ float* gmNorm, __gm__ float* gmSum,
    uint32_t tStart, uint32_t tDim,
    uint32_t normCnt, uint32_t sumCnt,
    uint8_t normRPad, uint8_t sumRPad, bool normCntAln, bool sumCntAln)
{
    const uint64_t baseSample = static_cast<uint64_t>(stepK) * static_cast<uint64_t>(tDim) + static_cast<uint64_t>(tStart);
    const uint64_t normOff    = baseSample * 36ULL;
    __ubuf__ float* pRN       = reinterpret_cast<__ubuf__ float*>(ubNormOff);
    if (normCntAln && ((normOff & 7ULL) == 0ULL)) {
        copy_gm_to_ubuf(pRN, gmNorm + normOff, 0, 1, static_cast<uint16_t>(normCnt >> 3U), 0, 0);
    } else {
        if (normRPad > 0U) { set_mov_pad_val(0U); }
        copy_gm_to_ubuf_align_b32(pRN, gmNorm + normOff, 0, 1, normCnt << 2U, 0, normRPad, 0U, 0U);
    }
    if (loadSum) {
        const uint64_t sumOff = baseSample * 6ULL;
        __ubuf__ float* pRS   = reinterpret_cast<__ubuf__ float*>(ubSumOff);
        if (sumCntAln && ((sumOff & 7ULL) == 0ULL)) {
            copy_gm_to_ubuf(pRS, gmSum + sumOff, 0, 1, static_cast<uint16_t>(sumCnt >> 3U), 0, 0);
        } else {
            if (sumRPad > 0U) { set_mov_pad_val(0x3F800000U); }
            copy_gm_to_ubuf_align_b32(pRS, gmSum + sumOff, 0, 1, sumCnt << 2U, 0, sumRPad, 0U, 0U);
        }
    }
}

__aicore__ __attribute__((always_inline)) inline void IssueLoadN6P64PairRaw(
    uint32_t pairSlot, uint32_t iterIdx,
    __gm__ float* gmNorm, __gm__ float* gmSum,
    uint32_t tStart, uint32_t tDim,
    uint32_t normCnt, uint32_t sumCnt,
    uint8_t normRPad, uint8_t sumRPad, bool normCntAln, bool sumCntAln)
{
    const uint32_t kCol = 2U * iterIdx + 1U;
    const uint32_t kRow = 2U * iterIdx;
    const uint64_t baseCol    = static_cast<uint64_t>(kCol) * static_cast<uint64_t>(tDim) + static_cast<uint64_t>(tStart);
    const uint64_t baseRow    = baseCol - static_cast<uint64_t>(tDim);
    const uint64_t normOffCol = baseCol * 36ULL;
    const uint64_t normOffRow = baseRow * 36ULL;
    const uint64_t sumOffCol  = baseCol * 6ULL;

    __ubuf__ float* pRNCol = reinterpret_cast<__ubuf__ float*>(P64_OFF_RAWNORM + (2U * pairSlot) * 9216U);
    __ubuf__ float* pRNRow = reinterpret_cast<__ubuf__ float*>(P64_OFF_RAWNORM + (2U * pairSlot + 1U) * 9216U);
    __ubuf__ float* pRSCol = reinterpret_cast<__ubuf__ float*>(P64_OFF_RAWSUM  + (2U * pairSlot) * 1536U);

    if (normCntAln && ((normOffCol & 7ULL) == 0ULL)) {
        copy_gm_to_ubuf(pRNCol, gmNorm + normOffCol, 0, 1, static_cast<uint16_t>(normCnt >> 3U), 0, 0);
    } else {
        if (normRPad > 0U) { set_mov_pad_val(0U); }
        copy_gm_to_ubuf_align_b32(pRNCol, gmNorm + normOffCol, 0, 1, normCnt << 2U, 0, normRPad, 0U, 0U);
    }
    if (normCntAln && ((normOffRow & 7ULL) == 0ULL)) {
        copy_gm_to_ubuf(pRNRow, gmNorm + normOffRow, 0, 1, static_cast<uint16_t>(normCnt >> 3U), 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(pRNRow, gmNorm + normOffRow, 0, 1, normCnt << 2U, 0, normRPad, 0U, 0U);
    }

    if (sumCntAln && ((sumOffCol & 7ULL) == 0ULL)) {
        copy_gm_to_ubuf(pRSCol, gmSum + sumOffCol, 0, 1, static_cast<uint16_t>(sumCnt >> 3U), 0, 0);
    } else {
        if (sumRPad > 0U) { set_mov_pad_val(0x3F800000U); }
        copy_gm_to_ubuf_align_b32(pRSCol, gmSum + sumOffCol, 0, 1, sumCnt << 2U, 0, sumRPad, 0U, 0U);
    }
    if (kRow > 0U) {
        const uint64_t sumOffRow = baseRow * 6ULL;
        __ubuf__ float* pRSRow = reinterpret_cast<__ubuf__ float*>(P64_OFF_RAWSUM + (2U * pairSlot + 1U) * 1536U);
        if (sumCntAln && ((sumOffRow & 7ULL) == 0ULL)) {
            copy_gm_to_ubuf(pRSRow, gmSum + sumOffRow, 0, 1, static_cast<uint16_t>(sumCnt >> 3U), 0, 0);
        } else {
            copy_gm_to_ubuf_align_b32(pRSRow, gmSum + sumOffRow, 0, 1, sumCnt << 2U, 0, sumRPad, 0U, 0U);
        }
    }
}

static __attribute__((noinline)) __aicore__ void VnchwMatP64BoundT1(uint64_t srcBase)
{
    uint64_t srcList[16];
    #pragma clang loop unroll(full)
    for (uint32_t n = 0U; n < 16U; ++n) {
        srcList[n] = srcBase + static_cast<uint64_t>(n) * 576ULL;
    }
    set_va_reg_sb(VA2, srcList);
    set_va_reg_sb(VA3, srcList + 8);
    scatter_vnchwconv_b32(VA0, VA2, 9U, 32U, 1U);
    #pragma clang loop unroll(full)
    for (uint32_t n = 0U; n < 16U; ++n) {
        srcList[n] += 288ULL;
    }
    set_va_reg_sb(VA2, srcList);
    set_va_reg_sb(VA3, srcList + 8);
    scatter_vnchwconv_b32(VA4, VA2, 9U, 32U, 1U);
}

static __attribute__((noinline)) __aicore__ void VnchwMatBwdP64Raw(uint64_t dstBase, uint64_t srcBase)
{
    uint64_t dstList[16];
    uint64_t srcList[16];
    #pragma clang loop unroll(full)
    for (uint32_t pass = 0U; pass < 2U; ++pass) {
        const uint64_t sOff = static_cast<uint64_t>(pass) * 64ULL;
        const uint64_t dOff = static_cast<uint64_t>(pass) * 288ULL;
        #pragma clang loop unroll(full)
        for (uint32_t c = 0U; c < 8U; ++c) {
            const uint64_t cOff = srcBase + sOff + static_cast<uint64_t>(c) * 128ULL;
            srcList[c]           = cOff;
            srcList[c + 8U]      = cOff + 32ULL;
            dstList[2U * c]      = dstBase + dOff + static_cast<uint64_t>(c) * 576ULL;
            dstList[2U * c + 1U] = dstBase + dOff + static_cast<uint64_t>(c + 8U) * 576ULL;
        }
        set_va_reg_sb(VA0, dstList); set_va_reg_sb(VA1, dstList + 8);
        set_va_reg_sb(VA2, srcList); set_va_reg_sb(VA3, srcList + 8);
        scatter_vnchwconv_b32(VA0, VA2, 9U, 1U, 32U);
    }
}

__aicore__ __attribute__((always_inline)) inline void BrcColSubP64Inl(
    __ubuf__ float* dst, __ubuf__ float* src, __ubuf__ float* vec)
{
    vsub(dst + 0U * 384U, src + 0U * 384U, vec, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(dst + 1U * 384U, src + 1U * 384U, vec, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(dst + 2U * 384U, src + 2U * 384U, vec, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(dst + 3U * 384U, src + 3U * 384U, vec, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(dst + 4U * 384U, src + 4U * 384U, vec, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(dst + 5U * 384U, src + 5U * 384U, vec, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
}

__aicore__ __attribute__((always_inline)) inline void BrcColMulP64Inl(
    __ubuf__ float* dst, __ubuf__ float* src, __ubuf__ float* vec)
{
    vmul(dst + 0U * 384U, src + 0U * 384U, vec, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(dst + 1U * 384U, src + 1U * 384U, vec, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(dst + 2U * 384U, src + 2U * 384U, vec, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(dst + 3U * 384U, src + 3U * 384U, vec, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(dst + 4U * 384U, src + 4U * 384U, vec, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(dst + 5U * 384U, src + 5U * 384U, vec, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
}

__aicore__ __attribute__((always_inline)) inline void BrcRowSubP64Inl(
    __ubuf__ float* dst, __ubuf__ float* src, __ubuf__ float* vec0, __ubuf__ float* vec1)
{
    #pragma clang loop unroll(full)
    for (uint32_t r = 0U; r < 6U; ++r) {
        __ubuf__ float* vEvenC = (((r & 1U) == 0U) ? vec0 : vec1) + r * 64U;
        __ubuf__ float* vOddC  = (((r & 1U) == 0U) ? vec1 : vec0) + r * 64U;
        vsub(dst + r * 384U,       src + r * 384U,       vEvenC, 3U, 1U, 1U, 1U, 16U, 16U, 0U);
        vsub(dst + r * 384U + 64U, src + r * 384U + 64U, vOddC,  3U, 1U, 1U, 1U, 16U, 16U, 0U);
    }
}

__aicore__ __attribute__((always_inline)) inline void BrcRowMulP64Inl(
    __ubuf__ float* dst, __ubuf__ float* src, __ubuf__ float* vec0, __ubuf__ float* vec1)
{
    #pragma clang loop unroll(full)
    for (uint32_t r = 0U; r < 6U; ++r) {
        __ubuf__ float* vEvenC = (((r & 1U) == 0U) ? vec0 : vec1) + r * 64U;
        __ubuf__ float* vOddC  = (((r & 1U) == 0U) ? vec1 : vec0) + r * 64U;
        vmul(dst + r * 384U,       src + r * 384U,       vEvenC, 3U, 1U, 1U, 1U, 16U, 16U, 0U);
        vmul(dst + r * 384U + 64U, src + r * 384U + 64U, vOddC,  3U, 1U, 1U, 1U, 16U, 16U, 0U);
    }
}

static __attribute__((noinline)) __aicore__ void RunN6P64InlineCoreRange(
    GM_ADDR gradOutput, GM_ADDR normOut, GM_ADDR sumOut, GM_ADDR gradInput,
    uint32_t tDim, uint32_t numIters, uint32_t tStart, uint32_t curC)
{
    __ubuf__ float* pG        = reinterpret_cast<__ubuf__ float*>(P64_OFF_G);
    __ubuf__ float* pQHi      = reinterpret_cast<__ubuf__ float*>(P64_OFF_QHI);
    __ubuf__ float* pRow4Even = reinterpret_cast<__ubuf__ float*>(P64_OFF_ROW4E);
    __ubuf__ float* pSHi      = reinterpret_cast<__ubuf__ float*>(P64_OFF_SHI);
    __ubuf__ float* pSLo      = reinterpret_cast<__ubuf__ float*>(P64_OFF_SLO);
    __ubuf__ float* pDotAltE  = reinterpret_cast<__ubuf__ float*>(P64_OFF_DOTALTE);
    __ubuf__ float* pInvAltE  = reinterpret_cast<__ubuf__ float*>(P64_OFF_INVALTE);
    __ubuf__ float* pNorm     = reinterpret_cast<__ubuf__ float*>(P64_OFF_NORM);
    __ubuf__ float* pQ0       = reinterpret_cast<__ubuf__ float*>(P64_OFF_Q0);
    __ubuf__ float* pT1       = reinterpret_cast<__ubuf__ float*>(P64_OFF_T1);
    __ubuf__ float* pT2       = reinterpret_cast<__ubuf__ float*>(P64_OFF_T2);
    __ubuf__ float* pInvS     = reinterpret_cast<__ubuf__ float*>(P64_OFF_INV);
    __ubuf__ float* pSumCol   = reinterpret_cast<__ubuf__ float*>(P64_OFF_SUM0);
    __ubuf__ float* pSumRow   = reinterpret_cast<__ubuf__ float*>(P64_OFF_SUM0 + 1536U);
    __ubuf__ float* pSHiAltO  = reinterpret_cast<__ubuf__ float*>(P64_OFF_SHIALTO);
    __ubuf__ float* pSLoAltO  = reinterpret_cast<__ubuf__ float*>(P64_OFF_SLOALTO);
    __ubuf__ float* pOnes64   = reinterpret_cast<__ubuf__ float*>(P64_OFF_ONES64);

    __ubuf__ uint16_t* pMaskFO    = reinterpret_cast<__ubuf__ uint16_t*>(P64_OFF_MASKFO);        // B24 ODD
    __ubuf__ uint16_t* pMaskFE    = reinterpret_cast<__ubuf__ uint16_t*>(P64_OFF_MASKFO + 256U); // B32 EVEN
    __ubuf__ uint16_t* pGU16      = reinterpret_cast<__ubuf__ uint16_t*>(pG);
    __ubuf__ uint16_t* pQHiU16    = reinterpret_cast<__ubuf__ uint16_t*>(pQHi);
    __ubuf__ uint16_t* pQ0U16     = reinterpret_cast<__ubuf__ uint16_t*>(pQ0);
    __ubuf__ uint16_t* pSHiU16    = reinterpret_cast<__ubuf__ uint16_t*>(pSHi);
    __ubuf__ uint16_t* pSHiAltU16 = reinterpret_cast<__ubuf__ uint16_t*>(pSHiAltO);

    __gm__ float* gmNorm = reinterpret_cast<__gm__ float*>(normOut);
    __gm__ float* gmSum  = reinterpret_cast<__gm__ float*>(sumOut);

    const uint64_t goOff     = static_cast<uint64_t>(tStart) * 36ULL;
    const uint32_t rawMatCnt = curC * 36U;
    const uint32_t sumCnt    = curC * 6U;
    const uint8_t  normRPad  = static_cast<uint8_t>((8U - (rawMatCnt & 7U)) & 7U);
    const uint8_t  sumRPad   = static_cast<uint8_t>((8U - (sumCnt & 7U)) & 7U);
    const bool     normCntAln = (normRPad == 0U);
    const bool     sumCntAln  = (sumRPad == 0U);
    const bool     isGoAln   = ((goOff & 7ULL) == 0ULL) && normCntAln;
    const uint32_t clrMatAl8 = CeilAlign8(rawMatCnt);
    const uint32_t clrSumAl8 = CeilAlign8(sumCnt);

    // Step-level Cycle-0 Wave-0 split: gradOut (EV2) + k=2K-1 Col ONLY (EV0, 10.5 KiB!) -> starts Col Half 2x sooner!
    // k=2K-2 Row (EV3) + slot-1 pair (EV1) hide completely behind Col Half of it=K-1!
    Load1DRawF32(pQ0, reinterpret_cast<__gm__ float*>(gradOutput) + goOff, rawMatCnt, isGoAln, 0U);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
    IssueLoadN6P64StepRaw(P64_OFF_RAWNORM, P64_OFF_RAWSUM, 2U * numIters - 1U, true,
                          gmNorm, gmSum, tStart, tDim, rawMatCnt, sumCnt, normRPad, sumRPad, normCntAln, sumCntAln);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    IssueLoadN6P64StepRaw(P64_OFF_RAWNORM + 9216U, P64_OFF_RAWSUM + 1536U, 2U * numIters - 2U, (numIters > 1U),
                          gmNorm, gmSum, tStart, tDim, rawMatCnt, sumCnt, normRPad, sumRPad, normCntAln, sumCntAln);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
    if (numIters > 1U) {
        IssueLoadN6P64PairRaw(1U, numIters - 2U, gmNorm, gmSum, tStart, tDim,
                              rawMatCnt, sumCnt, normRPad, sumRPad, normCntAln, sumCntAln);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    }

    InitVecCtrlFast();
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(pOnes64, 1.0f, 6U, 1U, 1U, 8U, 8U);
    vector_dup(reinterpret_cast<__ubuf__ int32_t*>(P64_OFF_MASKFO), -4096, 36U, 1U, 1U, 8U, 8U);

    // Hoist constant dstList = P64_OFF_T1 into VA0/VA1 (even half) & VA4/VA5 (odd half) ONCE!
    {
        uint64_t dstA[16];
        uint64_t dstB[16];
        #pragma clang loop unroll(full)
        for (uint32_t c = 0U; c < 8U; ++c) {
            const uint64_t cA = static_cast<uint64_t>(P64_OFF_T1) + static_cast<uint64_t>(c) * 128ULL;
            dstA[2U * c]      = cA;
            dstA[2U * c + 1U] = cA + 32ULL;
            dstB[2U * c]      = cA + 64ULL;
            dstB[2U * c + 1U] = cA + 96ULL;
        }
        set_va_reg_sb(VA0, dstA);
        set_va_reg_sb(VA1, dstA + 8);
        set_va_reg_sb(VA4, dstB);
        set_va_reg_sb(VA5, dstB + 8);
    }

    // Build 1-shot [6, 64] vgather Sum index table (unrolled inner blk8!)
    __ubuf__ uint32_t* pIdxSum = reinterpret_cast<__ubuf__ uint32_t*>(P64_OFF_IDXSUM);
    __ubuf__ uint64_t* pIdx64  = reinterpret_cast<__ubuf__ uint64_t*>(P64_OFF_IDXSUM);
    #pragma clang loop unroll(disable)
    for (uint32_t j = 0U; j < 6U; ++j) {
        const uint32_t jOff = j * 4U;
        const uint32_t rowBase = j * 32U;
        #pragma clang loop unroll(full)
        for (uint32_t blk8 = 0U; blk8 < 8U; ++blk8) {
            const uint32_t q = ((blk8 & 4U) >> 1U) | (blk8 & 1U);
            const uint32_t nBase = (blk8 & 2U) << 2U;
            const uint32_t bOff = rowBase + blk8 * 4U;
            pIdx64[bOff + 0U] = PackU32Pair((4U * (nBase + 0U) + q) * 24U + jOff, (4U * (nBase + 1U) + q) * 24U + jOff);
            pIdx64[bOff + 1U] = PackU32Pair((4U * (nBase + 2U) + q) * 24U + jOff, (4U * (nBase + 3U) + q) * 24U + jOff);
            pIdx64[bOff + 2U] = PackU32Pair((4U * (nBase + 4U) + q) * 24U + jOff, (4U * (nBase + 5U) + q) * 24U + jOff);
            pIdx64[bOff + 3U] = PackU32Pair((4U * (nBase + 6U) + q) * 24U + jOff, (4U * (nBase + 7U) + q) * 24U + jOff);
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID5);
    WaitFlag<HardEvent::S_V>(EVENT_ID5);

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
    if (clrMatAl8 < 2304U) {
        PadTailF32P64(P64_OFF_Q0, clrMatAl8, 2304U, 0.0f);
        PipeBarrier<PIPE_V>();
    }
    VnchwMatP64BoundT1(P64_OFF_Q0);
    PipeBarrier<PIPE_V>();
    InterleaveColBulkPermToSoaTpl<64U>(pG, pT1);
    PipeBarrier<PIPE_V>();

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if (curC < 64U) {
        PadTailF32P64(P64_OFF_RAWNORM, clrMatAl8, 2304U, 0.0f);
        PadTailF32P64(P64_OFF_RAWSUM,  clrSumAl8,  384U, 1.0f);
        PipeBarrier<PIPE_V>();
    }
    VnchwMatP64BoundT1(P64_OFF_RAWNORM);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(pSumCol), pIdxSum, P64_OFF_RAWSUM, 8U, 6U);
    PipeBarrier<PIPE_V>();

    InterleaveColBulkPermToSoaTpl<64U>(pNorm, pT1);
    vdiv(pInvS, pOnes64, pSumCol, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
    vand(pSHiU16, reinterpret_cast<__ubuf__ uint16_t*>(pSumCol), pMaskFE, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
    PipeBarrier<PIPE_V>();

    uint32_t pIdx = 0U;
    #pragma clang loop unroll(disable)
    for (int32_t it = static_cast<int32_t>(numIters) - 1; it >= 0; --it) {
        const uint32_t uIt      = static_cast<uint32_t>(it);
        const uint32_t nextPIdx = pIdx ^ 1U;
        const uint64_t rnRowOff = static_cast<uint64_t>(P64_OFF_RAWNORM + (2U * pIdx + 1U) * 9216U);

        // === Col Half: Exact ATen ColRed + 6-Group Zero-Conflict DekkerHi2 (pG -> pQHi) ===
        vmul(pQ0,             pG,             pNorm,             24U, 1U, 1U, 1U, 8U, 8U, 8U);
        vmul(pRow4Even,       pG + 4U * 384U, pNorm + 4U * 384U,  6U, 1U, 1U, 1U, 8U, 8U, 8U);
        vmul(pQ0 + 5U * 384U, pG + 5U * 384U, pNorm + 5U * 384U,  6U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(pSLo, pSumCol, pSHi, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();

        vadd(pQHi,        pQ0,        pRow4Even,     6U, 1U, 1U, 1U, 8U, 8U, 8U); PipeBarrier<PIPE_V>();
        vadd(pQHi + 896U, pQHi,       pQ0 + 5U*384U, 6U, 1U, 1U, 1U, 8U, 8U, 8U); PipeBarrier<PIPE_V>();
        vadd(pQHi,        pQHi + 896U,pQ0 + 1U*384U, 6U, 1U, 1U, 1U, 8U, 8U, 8U); PipeBarrier<PIPE_V>();
        vadd(pQHi + 896U, pQHi,       pQ0 + 2U*384U, 6U, 1U, 1U, 1U, 8U, 8U, 8U); PipeBarrier<PIPE_V>();
        vadd(pT2,         pQHi + 896U,pQ0 + 3U*384U, 6U, 1U, 1U, 1U, 8U, 8U, 8U); PipeBarrier<PIPE_V>();

        BrcColSubP64Inl(pQHi, pG, pT2);
        PipeBarrier<PIPE_V>();

        BrcColMulP64Inl(pG, pQHi, pInvS);
        PipeBarrier<PIPE_V>();

        vand(pQ0U16, pGU16, pMaskFO, 36U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();

        BrcColMulP64Inl(pT1, pQ0, pSHi);
        BrcColMulP64Inl(pT2, pQ0, pSLo);
        PipeBarrier<PIPE_V>();

        vsub(pG, pQHi, pT1, 36U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();

        vsub(pQHi, pG, pT2, 36U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();

        if (__builtin_expect(uIt + 1U == numIters, 0)) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
            if (curC < 64U) {
                PadTailF32P64(P64_OFF_RAWNORM + 9216U, clrMatAl8, 2304U, 0.0f);
                if (numIters > 1U) { PadTailF32P64(P64_OFF_RAWSUM + 1536U, clrSumAl8, 384U, 1.0f); }
                PipeBarrier<PIPE_V>();
            }
            if (numIters > 1U) {
                vgather(reinterpret_cast<__ubuf__ uint32_t*>(pSumRow), pIdxSum, P64_OFF_RAWSUM + 1536U, 8U, 6U);
            }
        }
        BrcColMulP64Inl(pG, pQHi, pInvS);
        VnchwMatP64BoundT1(rnRowOff);
        if (it >= 2) {
            const event_t evCur = (pIdx == 0U) ? EVENT_ID0 : EVENT_ID1;
            SetFlag<HardEvent::V_MTE2>(evCur);
            WaitFlag<HardEvent::V_MTE2>(evCur);
            IssueLoadN6P64PairRaw(pIdx, uIt - 2U, gmNorm, gmSum, tStart, tDim,
                                  rawMatCnt, sumCnt, normRPad, sumRPad, normCntAln, sumCntAln);
            SetFlag<HardEvent::MTE2_V>(evCur);
        }
        PipeBarrier<PIPE_V>();

        if (it > 0) {
            vdiv(pInvS, pOnes64, pSumRow, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(pSHiU16,    reinterpret_cast<__ubuf__ uint16_t*>(pSumRow), pMaskFE, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(pSHiAltU16, reinterpret_cast<__ubuf__ uint16_t*>(pSumRow), pMaskFE, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        InterleaveColBulkPermToSoaTpl<64U>(pNorm, pT1);
        vadd(pQHi, pQ0, pG, 36U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();

        if (it == 0) { break; }

        // === Row Half: Zero-Conflict Exact DekkerHi2 (pQHi -> pG) ===
        // Interleave vadds(pInvAltE) between pSLo (B16 E) and pSLoAltO (B24 O) -> 0% bank collision!
        vmul(pQ0, pQHi, pNorm, 36U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(pSLo,     pSumRow, pSHi, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadds(pInvAltE, pInvS, 0.0f, 6U, 1U, 1U, 8U, 8U);
        vsub(pSLoAltO, pSumRow, pSHi, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();

        // 0.00% Conflict RowRed using repStride=48 constant-bank scratch slots inside pG (bit-exact ATen order!)
        vadd(pG + 128U, pQ0 + 4U*64U, pQ0 + 5U*64U, 6U, 1U, 1U, 1U, 48U, 48U, 48U); PipeBarrier<PIPE_V>();
        vadd(pG + 192U, pQ0 + 0U*64U, pG + 128U,    6U, 1U, 1U, 1U, 48U, 48U, 48U); PipeBarrier<PIPE_V>();
        vadd(pG + 256U, pG + 192U,    pQ0 + 1U*64U, 6U, 1U, 1U, 1U, 48U, 48U, 48U); PipeBarrier<PIPE_V>();
        vadd(pG +  64U, pG + 256U,    pQ0 + 2U*64U, 6U, 1U, 1U, 1U, 48U, 48U, 48U); PipeBarrier<PIPE_V>();
        vadd(pT2,       pG +  64U,    pQ0 + 3U*64U, 6U, 1U, 1U, 1U,  8U, 48U, 48U);
        vadd(pDotAltE,  pG +  64U,    pQ0 + 3U*64U, 6U, 1U, 1U, 1U,  8U, 48U, 48U);
        PipeBarrier<PIPE_V>();

        BrcRowSubP64Inl(pG, pQHi, pT2, pDotAltE);
        PipeBarrier<PIPE_V>();

        BrcRowMulP64Inl(pQHi, pG, pInvS, pInvAltE);
        PipeBarrier<PIPE_V>();

        vand(pQ0U16, pQHiU16, pMaskFO, 36U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();

        BrcRowMulP64Inl(pT1, pQ0, pSHi, pSHiAltO);
        BrcRowMulP64Inl(pT2, pQ0, pSLo, pSLoAltO);
        PipeBarrier<PIPE_V>();

        const event_t  evNxt        = (nextPIdx == 0U) ? EVENT_ID0 : EVENT_ID1;
        const uint32_t rnNxtColOff  = P64_OFF_RAWNORM + (2U * nextPIdx) * 9216U;
        const uint32_t rnNxtRowOff  = P64_OFF_RAWNORM + (2U * nextPIdx + 1U) * 9216U;
        const uint32_t rsNxtPairOff = P64_OFF_RAWSUM  + (2U * nextPIdx) * 1536U;
        WaitFlag<HardEvent::MTE2_V>(evNxt);
        if ((uIt + 1U == numIters) && (curC < 64U)) {
            PadTailF32P64(rnNxtColOff,  clrMatAl8, 2304U, 0.0f);
            PadTailF32P64(rnNxtRowOff,  clrMatAl8, 2304U, 0.0f);
            PadTailF32P64(rsNxtPairOff, clrSumAl8,  384U, 1.0f);
            if (it > 1) { PadTailF32P64(rsNxtPairOff + 1536U, clrSumAl8, 384U, 1.0f); }
            PipeBarrier<PIPE_V>();
        }
        vsub(pQHi, pG, pT1, 36U, 1U, 1U, 1U, 8U, 8U, 8U);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(pSumCol), pIdxSum, rsNxtPairOff, 8U, 6U);
        if (it > 1) {
            vgather(reinterpret_cast<__ubuf__ uint32_t*>(pSumRow), pIdxSum, rsNxtPairOff + 1536U, 8U, 6U);
        }
        PipeBarrier<PIPE_V>();

        vsub(pG, pQHi, pT2, 36U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();

        BrcRowMulP64Inl(pQHi, pG, pInvS, pInvAltE);
        VnchwMatP64BoundT1(rnNxtColOff);
        PipeBarrier<PIPE_V>();

        vdiv(pInvS, pOnes64, pSumCol, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(pSHiU16, reinterpret_cast<__ubuf__ uint16_t*>(pSumCol), pMaskFE, 6U, 1U, 1U, 1U, 8U, 8U, 8U);
        InterleaveColBulkPermToSoaTpl<64U>(pNorm, pT1);
        vadd(pG, pQ0, pQHi, 36U, 1U, 1U, 1U, 8U, 8U, 8U);
        PipeBarrier<PIPE_V>();
        pIdx = nextPIdx;
    }

    // Epilogue (k = 0: g_row in pQHi EVEN B16, norm0 in pNorm ODD B8!) — 0.00% conflict RowRed!
    vmul(pQ0, pQHi, pNorm, 36U, 1U, 1U, 1U, 8U, 8U, 8U); PipeBarrier<PIPE_V>();
    vadd(pG + 128U, pQ0 + 4U*64U, pQ0 + 5U*64U, 6U, 1U, 1U, 1U, 48U, 48U, 48U); PipeBarrier<PIPE_V>();
    vadd(pG + 192U, pQ0 + 0U*64U, pG + 128U,    6U, 1U, 1U, 1U, 48U, 48U, 48U); PipeBarrier<PIPE_V>();
    vadd(pG + 256U, pG + 192U,    pQ0 + 1U*64U, 6U, 1U, 1U, 1U, 48U, 48U, 48U); PipeBarrier<PIPE_V>();
    vadd(pG +  64U, pG + 256U,    pQ0 + 2U*64U, 6U, 1U, 1U, 1U, 48U, 48U, 48U); PipeBarrier<PIPE_V>();
    vadd(pT2,       pG +  64U,    pQ0 + 3U*64U, 6U, 1U, 1U, 1U,  8U, 48U, 48U);
    vadd(pDotAltE,  pG +  64U,    pQ0 + 3U*64U, 6U, 1U, 1U, 1U,  8U, 48U, 48U); PipeBarrier<PIPE_V>();
    BrcRowSubP64Inl(pG, pQHi, pT2, pDotAltE); PipeBarrier<PIPE_V>();
    vmul(pQHi, pG, pNorm, 36U, 1U, 1U, 1U, 8U, 8U, 8U); PipeBarrier<PIPE_V>();

    DeinterleaveSoaToBulkPermTpl<64U>(pG, pQHi); PipeBarrier<PIPE_V>();
    VnchwMatBwdP64Raw(P64_OFF_RAWNORM, P64_OFF_G); PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    Store1DRawF32(reinterpret_cast<__gm__ float*>(gradInput) + goOff,
                  reinterpret_cast<__ubuf__ float*>(P64_OFF_RAWNORM), rawMatCnt, isGoAln);

    // Compact 4-barrier vcgadd NaN Trap hidden behind MTE3 (halves barriers from 8->4, 100% Zero-WA on gm=5!)
    vmuls(pT1, pQHi, 0.0f, 36U, 1U, 1U, 8U, 8U); PipeBarrier<PIPE_V>();
    vcgadd(pG, pT1, 36U, 1U, 1U, 8U); PipeBarrier<PIPE_V>();
    vadd(pT1, pG, pG + 128U, 2U, 1U, 1U, 1U, 8U, 8U, 8U); PipeBarrier<PIPE_V>();
    vadd(pG,  pT1, pT1 + 64U, 1U, 1U, 1U, 1U, 8U, 8U, 8U); PipeBarrier<PIPE_V>();
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vadd(pG,  pG, pG + 256U, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    set_vector_mask(~0ULL, ~0ULL);
    PipeBarrier<PIPE_V>();
    vcgadd(pG, pG, 1U, 1U, 1U, 8U);
    SetFlag<HardEvent::V_S>(EVENT_ID3);
    WaitFlag<HardEvent::V_S>(EVENT_ID3);
    const __ubuf__ uint64_t* gU64 = reinterpret_cast<const __ubuf__ uint64_t*>(pG);
    const bool hasNan = (((gU64[0U] | gU64[1U] | gU64[2U] | gU64[3U]) & 0x7FFFFFFF7FFFFFFFULL) != 0ULL);
    SetFlag<HardEvent::S_V>(EVENT_ID3);
    WaitFlag<HardEvent::S_V>(EVENT_ID3);
    if (__builtin_expect(hasNan, 0)) {
        PipeBarrier<PIPE_ALL>();
        RunN6SafeFallback(gradOutput, normOut, sumOut, gradInput, tDim, numIters, tStart, curC);
    }
}

} // namespace NsMhcSinkhornGrad

#endif // MSG_N6_P64_INLINE_H
