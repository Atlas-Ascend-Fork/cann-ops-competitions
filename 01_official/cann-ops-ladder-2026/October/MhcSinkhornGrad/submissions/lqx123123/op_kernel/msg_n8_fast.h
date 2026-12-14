#ifndef MSG_N8_FAST_H
#define MSG_N8_FAST_H

#include "msg_common.h"
#include "msg_n8.h"

namespace NsMhcSinkhornGrad {

// ============================================================================
// Clean-Slate Wave 2A N=8 Engine (MSG_TPL_N8_FAST = 10 -> _9, isolated from _0!):
//   - Sub-Engine A (8 < curC <= 64, K > 2 -> #10/#13):
//       Proven 165.8k cyc Slab-Isolated AoS64 dekker_hi2_12 + 4-op NR + Direct __gm__ tiling
//   - Sub-Engine B (curC <= 8, 2 < K <= 20 -> #07):
//       Wave-0/1A/1B Split Rotated 2D DMA (0.3% M2W!) + 5-op Batched DekkerHi3 (16x(8+8+8),
//       bitDiff=0, 0.8% Cflt, ZERO vmla!) + Hoisted VA0..VA7 + 48-Bank Zero-Conflict Layout!
//   - [186,368 .. 188,928) STRICTLY UNTOUCHED around TMP_UB_OFFSET = 188,416
// ============================================================================

// --- Sub-Engine A (AoS64) Zero-Conflict 48-Bank UB Layout (16 KiB pMaskFull + 2 KiB pOnesO/E + reps6!) ---
constexpr uint32_t F8_CMAX       = 64U;
constexpr uint32_t F8_OFF_E0     =      0U; // B0  EVEN G0 (16896B; pE0S1=+512B -> B16 EVEN G2)
constexpr uint32_t F8_OFF_E4     =  16896U; // B0  EVEN G0 (16384B: cold it<2 q0 save)
constexpr uint32_t F8_OFF_E2     =  33280U; // B32 EVEN G4 (16384B)
constexpr uint32_t F8_OFF_MASKF  =  49664U; // B16 EVEN G2 (16384B -> 66048 <= 67840; +768B = B40 ODD!)
constexpr uint32_t F8_OFF_Q0     =  67840U; // B8  ODD  G1 (16384B)
constexpr uint32_t F8_OFF_T1     =  85248U; // B24 ODD  G3 (16384B)
constexpr uint32_t F8_OFF_ARENAO = 102656U; // B40 ODD  G5 (16896B: 66*256B for reps6=11 at curC=64)
constexpr uint32_t F8_OFF_NORM0  = 120576U; // B24 ODD  G3 (16384B)
constexpr uint32_t F8_OFF_NORM1  = 137984U; // B40 ODD  G5 (16384B -> 154368)
constexpr uint32_t F8_OFF_SUM0   = 155136U; // B0  EVEN G0 (2112B -> 157248)
constexpr uint32_t F8_OFF_SUM1   = 157696U; // B32 EVEN G4 (2112B -> 159808)
constexpr uint32_t F8_OFF_DOTT0  = 160256U; // B16 EVEN G2 (2112B -> 162368)
constexpr uint32_t F8_OFF_DOTT1  = 162816U; // B0  EVEN G0 (2112B -> 164928)
constexpr uint32_t F8_OFF_Y0     = 165120U; // B24 ODD  G3 (2112B -> 167232)
constexpr uint32_t F8_OFF_SHI    = 167680U; // B8  ODD  G1 (2112B -> 169792)
constexpr uint32_t F8_OFF_P0     = 170240U; // B40 ODD  G5 (2112B -> 172352)
constexpr uint32_t F8_OFF_E0S    = 172544U; // B16 EVEN G2 (2112B -> 174656)
constexpr uint32_t F8_OFF_CORR   = 175104U; // B0  EVEN G0 (2112B -> 177216)
constexpr uint32_t F8_OFF_ONESO  = 177920U; // B40 ODD  G5 (2048B -> 179968; distinct from Y0 B24 & S0/S1 B0/B32!)
constexpr uint32_t F8_OFF_ONESE  = 181248U; // B0  EVEN G0 (2048B -> 183296 << 186368; distinct from E0S B16 & P0 B40!)
// [186,368 .. 188,928) UNTOUCHED
constexpr uint32_t F8_OFF_NANACC = 189952U; // B32 EVEN G4 (256B)
constexpr uint32_t F8_OFF_SEL0U8 = 190464U; // B0  EVEN G0 (1024B -> 191488 << 196352)

// --- Sub-Engine B (AoS [curC<=8, 8, 8] + Wave-0/1A/1B Split Rotated 2D DMA + Batched TwoProd + 4-Bar vmla) ---
// Strictly 48-Bank (% 1536B) Conflict-Free! Max UB = 180,992B <= 186,368B (5,376B below TMP_UB_OFFSET guard).
// Verified 22.9k cyc (-5.68% vs _0), 0.3% M2W (vs 72.6% in _0!), 13.50 us --flush-all!
constexpr uint32_t R8_OFF_E0      =      0U; //  2560B, B 0 G0 (E); pA = pE0 + 128U (+512B -> B16 G2 E)
constexpr uint32_t R8_OFF_E2      =   4096U; //  2048B, B32 G4 (E)
constexpr uint32_t R8_OFF_Q0      =   6400U; //  2048B, B 8 G1 (O) [Norm^T / aHi]
constexpr uint32_t R8_OFF_T1      =   8448U; //  2048B, B24 G3 (O) [Row g*Norm / aLo]
constexpr uint32_t R8_OFF_P0M     =  10496U; //  2048B, B40 G5 (O) [p0 = aHi * invHi]
constexpr uint32_t R8_OFF_NORMROW =  14336U; //  2048B, B16 G2 (E) [Fixed staging for hoisted VA2/VA3, distinct from pE0 G0!]
constexpr uint32_t R8_OFF_AINVHI  =  17408U; //  2048B, B16 G2 (E) [distinct from INVHI G0, Q0 G1, T1 G3, E2 G4!] -> 19456
constexpr uint32_t R8_OFF_AINVREM =  20224U; //  2048B, B 8 G1 (O) [distinct from INVREM G5, A G2, E2 G4! +32B=pADot] -> 22272
constexpr uint32_t R8_OFF_DOTT0   =  22272U; //   256B, B24 G3 (O)
constexpr uint32_t R8_OFF_DOTT1   =  22528U; //   256B, B32 G4 (E)
constexpr uint32_t R8_OFF_ONESO   =  22784U; //   256B, B40 G5 (O)
constexpr uint32_t R8_OFF_ONESE   =  23040U; //   256B, B 0 G0 (E)
constexpr uint32_t R8_OFF_MASKO   =  23296U; //   256B, B 8 G1 (O)
constexpr uint32_t R8_OFF_MASKE   =  23552U; //   256B, B16 G2 (E) -> 23808 (<= 24576)
constexpr uint32_t R8_OFF_NANACC  =  23296U; //   256B, B 8 G1 (O)
constexpr uint32_t R8_OFF_INVHI   =  24576U; // 10240B, B 0 G0 (E) [40*256B precomputed invHi]
constexpr uint32_t R8_OFF_INVREM  =  35072U; // 10240B, B40 G5 (O) [40*256B precomputed invRem]
constexpr uint32_t R8_OFF_RAWSUM  =  45568U; // 10240B, B32 G4 (E) [40*256B rawSum -> P1]
constexpr uint32_t R8_OFF_TP_Y0   =  56320U; // 10240B, B32 G4 (E) [opposite to INVREM G5 O!] -> 66560
constexpr uint32_t R8_OFF_TP_SHI  =  66816U; // 10240B, B24 G3 (O) [opposite to INVHI G0 E & YLO G0 E!] -> 77056
constexpr uint32_t R8_OFF_TP_SLO  =  78080U; // 10240B, B40 G5 (O) [opposite to INVHI G0 E & YLO G0 E!] -> 88320
constexpr uint32_t R8_OFF_TP_YLO  =  89088U; // 10240B, B 0 G0 (E) [opposite to SHI G3 O & SLO G5 O!] -> 99328
constexpr uint32_t R8_OFF_TP_P0   =  11264U; // 10240B, B16 G2 (E) [opposite to INVREM G5 O & SHI G3 O!] -> 21504 (<= 21760)
constexpr uint32_t R8_OFF_RAWNORM = 100608U; // 81920B, B24 G3 (O) [stride 2048B -> G3/G5/G1 ALWAYS ODD!] -> 182528
constexpr uint32_t R8_OFF_MASKF   = 183552U; //  2048B, B24 G3 (O) [8x256B 0%-conflict mask for vand(pQ0 B8, pA B16)] -> 185600 << 186368

static __attribute__((noinline)) __aicore__ void InitVaAoS64N8(
    uint64_t e0Base, uint64_t e2Base, uint64_t n1Base, uint64_t q0Base);

static __attribute__((noinline)) __aicore__ void RunBatchedTwoProdN8(
    uint32_t startIdx, uint32_t count,
    __ubuf__ float* pRawSum, __ubuf__ float* pTpY0, __ubuf__ float* pTpSHi,
    __ubuf__ float* pTpSLo,  __ubuf__ float* pTpYLo, __ubuf__ float* pTpP0,
    __ubuf__ float* pInvHi,  __ubuf__ float* pInvRem,
    __ubuf__ float* pOnesO,  __ubuf__ float* pOnesE,
    __ubuf__ uint16_t* pMaskO, __ubuf__ uint16_t* pMaskE)
{
    if (count == 0U) { return; }
    const uint32_t off   = startIdx * 64U;
    const uint8_t  repsB = static_cast<uint8_t>(count);
    const uint8_t  evenB = static_cast<uint8_t>((count + 1U) >> 1U);
    const uint8_t  oddB  = static_cast<uint8_t>(count >> 1U);
    __ubuf__ float* sB   = pRawSum + off;
    __ubuf__ float* y0B  = pTpY0   + off;
    __ubuf__ float* sHiB = pTpSHi  + off;
    __ubuf__ float* sLoB = pTpSLo  + off;
    __ubuf__ float* yLoB = pTpYLo  + off;
    __ubuf__ float* p0B  = pTpP0   + off;
    __ubuf__ float* yHiB = pInvHi  + off;
    __ubuf__ float* e0sB = pInvRem + off;
    const bool sEven = ((startIdx & 1U) == 0U);
    __ubuf__ uint16_t* mE0 = sEven ? pMaskO : pMaskE;
    __ubuf__ uint16_t* mE1 = sEven ? pMaskE : pMaskO;
    // 100% Bipartite Zero-Conflict TwoProd: {sB, y0B, yHiB, yLoB, p0B}=EVEN, {sHiB, sLoB, e0sB}=ODD!
    vdiv(y0B, sEven ? pOnesO : pOnesE, sB, repsB, 1, 0, 1, 8, 0, 8);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(sHiB), reinterpret_cast<__ubuf__ uint16_t*>(sB), mE0, evenB, 1, 1, 1, 16, 16, 0);
    if (oddB > 0U) { vand(reinterpret_cast<__ubuf__ uint16_t*>(sHiB) + 128U, reinterpret_cast<__ubuf__ uint16_t*>(sB) + 128U, mE1, oddB, 1, 1, 1, 16, 16, 0); }
    PipeBarrier<PIPE_V>();
    vand(reinterpret_cast<__ubuf__ uint16_t*>(yHiB), reinterpret_cast<__ubuf__ uint16_t*>(y0B), mE0, evenB, 1, 1, 1, 16, 16, 0);
    if (oddB > 0U) { vand(reinterpret_cast<__ubuf__ uint16_t*>(yHiB) + 128U, reinterpret_cast<__ubuf__ uint16_t*>(y0B) + 128U, mE1, oddB, 1, 1, 1, 16, 16, 0); }
    vsub(sLoB, sB, sHiB, repsB, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
    vsub(yLoB, y0B,  yHiB, repsB, 1, 1, 1, 8, 8, 8);
    vmul(p0B,  sHiB, yHiB, repsB, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
    vsub(e0sB, sEven ? pOnesO : pOnesE, p0B, repsB, 1, 0, 1, 8, 0, 8);
    vmul(sB,   sHiB, yLoB, repsB, 1, 1, 1, 8, 8, 8); // O x E -> E (zero conflict!)
    PipeBarrier<PIPE_V>();
    vsub(e0sB, e0sB, sB,   repsB, 1, 1, 1, 8, 8, 8); // O - E -> O (zero conflict!)
    vmul(p0B,  sLoB, yHiB, repsB, 1, 1, 1, 8, 8, 8); // O x E -> E (zero conflict!)
    vmul(sHiB, sLoB, yLoB, repsB, 1, 1, 1, 8, 8, 8); // O x E -> O (zero conflict!)
    PipeBarrier<PIPE_V>();
    vadd(p0B,  p0B,  sHiB, repsB, 1, 1, 1, 8, 8, 8); // E + O -> E (zero conflict!)
    PipeBarrier<PIPE_V>();
    vsub(e0sB, e0sB, p0B,  repsB, 1, 1, 1, 8, 8, 8); // O - E -> O (zero conflict!)
    PipeBarrier<PIPE_V>();
    vmul(sHiB, y0B,  e0sB, repsB, 1, 1, 1, 8, 8, 8); // E x O -> O (zero conflict!)
    PipeBarrier<PIPE_V>();
    vadd(e0sB, yLoB, sHiB, repsB, 1, 1, 1, 8, 8, 8); // E + O -> O (zero conflict!)
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void RunN8AoSRot2D(
    GM_ADDR gradOutput, GM_ADDR normOut, GM_ADDR sumOut, GM_ADDR gradInput,
    uint32_t tDim, uint32_t numIters, uint32_t tStart, uint32_t curC, uint32_t blk)
{
    const __gm__ float* gmGradOut = reinterpret_cast<const __gm__ float*>(gradOutput);
    const __gm__ float* gmNorm    = reinterpret_cast<const __gm__ float*>(normOut);
    const __gm__ float* gmSum     = reinterpret_cast<const __gm__ float*>(sumOut);
    __gm__ float*       gmGradIn  = reinterpret_cast<__gm__ float*>(gradInput);

    __ubuf__ float* pE0       = reinterpret_cast<__ubuf__ float*>(R8_OFF_E0);
    __ubuf__ float* pA        = pE0 + 128U; // +512B -> B16 G2 (E)
    __ubuf__ float* pE2       = reinterpret_cast<__ubuf__ float*>(R8_OFF_E2);
    __ubuf__ float* pQ0       = reinterpret_cast<__ubuf__ float*>(R8_OFF_Q0);
    __ubuf__ float* pT1       = reinterpret_cast<__ubuf__ float*>(R8_OFF_T1);
    __ubuf__ float* pP0M      = reinterpret_cast<__ubuf__ float*>(R8_OFF_P0M);
    __ubuf__ float* pAInvHi   = reinterpret_cast<__ubuf__ float*>(R8_OFF_AINVHI);
    __ubuf__ float* pAInvRem  = reinterpret_cast<__ubuf__ float*>(R8_OFF_AINVREM);
    __ubuf__ float* pADot     = pAInvRem + 8U; // +32B -> B41 G5 (O)
    __ubuf__ float* pDotT0    = reinterpret_cast<__ubuf__ float*>(R8_OFF_DOTT0);
    __ubuf__ float* pDotT1    = reinterpret_cast<__ubuf__ float*>(R8_OFF_DOTT1);
    __ubuf__ float* pOnesO    = reinterpret_cast<__ubuf__ float*>(R8_OFF_ONESO);
    __ubuf__ float* pOnesE    = reinterpret_cast<__ubuf__ float*>(R8_OFF_ONESE);
    __ubuf__ uint16_t* pMaskO    = reinterpret_cast<__ubuf__ uint16_t*>(R8_OFF_MASKO);
    __ubuf__ uint16_t* pMaskE    = reinterpret_cast<__ubuf__ uint16_t*>(R8_OFF_MASKE);
    __ubuf__ uint16_t* pMaskFull = reinterpret_cast<__ubuf__ uint16_t*>(R8_OFF_MASKF);
    __ubuf__ uint16_t* pAU16     = reinterpret_cast<__ubuf__ uint16_t*>(R8_OFF_E0 + 512U);
    __ubuf__ uint16_t* pQ0U16    = reinterpret_cast<__ubuf__ uint16_t*>(R8_OFF_Q0);
    __ubuf__ float* pInvHi    = reinterpret_cast<__ubuf__ float*>(R8_OFF_INVHI);
    __ubuf__ float* pInvRem   = reinterpret_cast<__ubuf__ float*>(R8_OFF_INVREM);
    __ubuf__ float* pRawSum   = reinterpret_cast<__ubuf__ float*>(R8_OFF_RAWSUM);
    __ubuf__ float* pTpY0     = reinterpret_cast<__ubuf__ float*>(R8_OFF_TP_Y0);
    __ubuf__ float* pTpSHi    = reinterpret_cast<__ubuf__ float*>(R8_OFF_TP_SHI);
    __ubuf__ float* pTpSLo    = reinterpret_cast<__ubuf__ float*>(R8_OFF_TP_SLO);
    __ubuf__ float* pTpYLo    = reinterpret_cast<__ubuf__ float*>(R8_OFF_TP_YLO);
    __ubuf__ float* pTpP0     = reinterpret_cast<__ubuf__ float*>(R8_OFF_TP_P0);
    __ubuf__ float* pRawNorm  = reinterpret_cast<__ubuf__ float*>(R8_OFF_RAWNORM);

    const uint32_t totalSteps = 2U * numIters;
    const uint32_t lastStep   = totalSteps - 1U;
    const uint8_t  repsC      = static_cast<uint8_t>(curC);
    const uint8_t  repsV      = static_cast<uint8_t>((curC + 1U) >> 1U);
    const uint8_t  rs16       = (repsV > 1U) ? 16U : 0U;
    const bool     useStr9    = (curC <= 56U);
    const uint8_t  redBlkS    = useStr9 ? 9U : 4U;
    const uint8_t  redRepS    = useStr9 ? 72U : 32U;
    const uint16_t normBlks   = static_cast<uint16_t>(curC * 8U);
    const uint16_t sumBlks    = static_cast<uint16_t>(curC);
    const uint16_t normSrcGap = static_cast<uint16_t>((tDim - curC) * 8U);
    const uint16_t normDstGap = static_cast<uint16_t>((8U - curC) * 8U);
    const uint16_t sumSrcGap  = static_cast<uint16_t>(tDim - curC);
    const uint16_t sumDstGap  = static_cast<uint16_t>(8U - curC);

    // Cycle-0 Wave 0 DMA for gradOut + Norm[lastStep] BEFORE InitVecCtrlFast()!
    copy_gm_to_ubuf(pE2, gmGradOut + static_cast<uint64_t>(tStart) * 64ULL, 0, 1, normBlks, 0, 0);
    copy_gm_to_ubuf(pRawNorm + lastStep * 512U,
                    gmNorm + (static_cast<uint64_t>(lastStep) * static_cast<uint64_t>(tDim) + static_cast<uint64_t>(tStart)) * 64ULL,
                    0, 1, normBlks, 0, 0);

    InitVecCtrlFast();
    set_vector_mask(~0ULL, ~0ULL);
    if (curC < 8U) {
        vector_dup(pRawSum, 1.0f, static_cast<uint8_t>(totalSteps), 1U, 1U, 8U, 8U);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    }

    // Wave 0 Sum[lastStep] (EVENT_ID2)
    copy_gm_to_ubuf(pRawSum + lastStep * 64U,
                    gmSum + (static_cast<uint64_t>(lastStep) * static_cast<uint64_t>(tDim) + static_cast<uint64_t>(tStart)) * 8ULL,
                    0, 1, sumBlks, 0, 0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);

    // Wave 1A (EVENT_ID0): 6 steps [splitStep .. lastStep-1] with ZERO-DIV 4-way bitmask rotation!
    const uint32_t splitStep = (lastStep > 6U) ? (lastStep - 6U) : 0U;
    const uint32_t kA        = lastStep - splitStep;
    const uint32_t sumAStart = (splitStep > 0U) ? splitStep : 1U;
    const uint32_t kSumA     = (lastStep > sumAStart) ? (lastStep - sumAStart) : 0U;
    {
        const uint32_t stA = (kA > 3U) ? (blk & 3U) : 0U;
        copy_gm_to_ubuf(pRawNorm + (splitStep + stA) * 512U,
                        gmNorm + (static_cast<uint64_t>(splitStep + stA) * static_cast<uint64_t>(tDim) + static_cast<uint64_t>(tStart)) * 64ULL,
                        0, static_cast<uint16_t>(kA - stA), normBlks, normSrcGap, normDstGap);
        if (stA > 0U) {
            copy_gm_to_ubuf(pRawNorm + splitStep * 512U,
                            gmNorm + (static_cast<uint64_t>(splitStep) * static_cast<uint64_t>(tDim) + static_cast<uint64_t>(tStart)) * 64ULL,
                            0, static_cast<uint16_t>(stA), normBlks, normSrcGap, normDstGap);
        }
        if (kSumA > 0U) {
            copy_gm_to_ubuf(pRawSum + sumAStart * 64U,
                            gmSum + (static_cast<uint64_t>(sumAStart) * static_cast<uint64_t>(tDim) + static_cast<uint64_t>(tStart)) * 8ULL,
                            0, static_cast<uint16_t>(kSumA), sumBlks, sumSrcGap, sumDstGap);
        }
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    // Wave 1B (EVENT_ID1): Remaining steps [0 .. splitStep-1] with ZERO-DIV 8-way bitmask rotation!
    if (splitStep > 0U) {
        const uint32_t stB = (splitStep > 28U) ? ((blk & 7U) << 2U) : ((splitStep > 7U) ? (blk & 7U) : 0U);
        copy_gm_to_ubuf(pRawNorm + stB * 512U,
                        gmNorm + (static_cast<uint64_t>(stB) * static_cast<uint64_t>(tDim) + static_cast<uint64_t>(tStart)) * 64ULL,
                        0, static_cast<uint16_t>(splitStep - stB), normBlks, normSrcGap, normDstGap);
        if (stB > 0U) {
            copy_gm_to_ubuf(pRawNorm,
                            gmNorm + static_cast<uint64_t>(tStart) * 64ULL,
                            0, static_cast<uint16_t>(stB), normBlks, normSrcGap, normDstGap);
        }
        if (splitStep > 1U) {
            copy_gm_to_ubuf(pRawSum + 64U,
                            gmSum + (static_cast<uint64_t>(tDim) + static_cast<uint64_t>(tStart)) * 8ULL,
                            0, static_cast<uint16_t>(splitStep - 1U), sumBlks, sumSrcGap, sumDstGap);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    }

    // Overlap const init + local inline VA0/1/4/5/6/7 (ZERO 22 KiB cross-section jump to _9's InitVaAoS64N8!)
    vector_dup(pOnesO, 1.0f, 1U, 1U, 1U, 8U, 8U);
    vector_dup(pOnesE, 1.0f, 1U, 1U, 1U, 8U, 8U);
    vector_dup(reinterpret_cast<__ubuf__ int32_t*>(R8_OFF_MASKO), -4096, 1U, 1U, 1U, 8U, 8U);
    vector_dup(reinterpret_cast<__ubuf__ int32_t*>(R8_OFF_MASKE), -4096, 1U, 1U, 1U, 8U, 8U);
    vector_dup(reinterpret_cast<__ubuf__ int32_t*>(R8_OFF_MASKF), -4096, 8U, 1U, 1U, 8U, 8U);
    {
        uint64_t dstQ0[16], dstE2[16], srcE0[16];
        #pragma clang loop unroll(full)
        for (uint32_t n = 0U; n < 16U; ++n) {
            srcE0[n] = static_cast<uint64_t>(R8_OFF_E0) + static_cast<uint64_t>(n) * 32ULL;
        }
        #pragma clang loop unroll(full)
        for (uint32_t c = 0U; c < 8U; ++c) {
            const uint64_t cOff = static_cast<uint64_t>(c) * 32ULL;
            dstQ0[2U * c]      = static_cast<uint64_t>(R8_OFF_Q0) + cOff;
            dstQ0[2U * c + 1U] = static_cast<uint64_t>(R8_OFF_Q0) + 256ULL + cOff;
            dstE2[2U * c]      = static_cast<uint64_t>(R8_OFF_E2) + cOff;
            dstE2[2U * c + 1U] = static_cast<uint64_t>(R8_OFF_E2) + 256ULL + cOff;
        }
        set_va_reg_sb(VA0, dstQ0); set_va_reg_sb(VA1, dstQ0 + 8);
        set_va_reg_sb(VA4, dstE2); set_va_reg_sb(VA5, dstE2 + 8);
        set_va_reg_sb(VA6, srcE0); set_va_reg_sb(VA7, srcE0 + 8);
    }
    PipeBarrier<PIPE_V>();

    // Prologue: Wait Wave 0 -> first Col product (into pT1!) + 1-rep TwoProd for lastStep!
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
    vmul(pT1, pE2, pRawNorm + lastStep * 512U, repsC, 1, 1, 1, 8, 8, 8);
    RunBatchedTwoProdN8(lastStep, 1U, pRawSum, pTpY0, pTpSHi, pTpSLo, pTpYLo, pTpP0,
                        pInvHi, pInvRem, pOnesO, pOnesE, pMaskO, pMaskE);

    // Peeled Wave-0 Col Step (stepK = lastStep): eliminates stepIdx==0 branch inside hot loop!
    {
        vadd(pE0, pT1, pT1 + 32U, repsC, 1, 1, 1, 9, 8, 8); PipeBarrier<PIPE_V>();
        vadd(pDotT0, pE0, pE0 + 8U, 1, 1, 9, 9, 8, 72, 72);
        vadds(pAInvHi, pInvHi + lastStep * 64U, 0.0f, 1, 8, 1, 64, 8); PipeBarrier<PIPE_V>();
        vadd(pDotT1, pDotT0, pE0 + 16U, 1, 1, 1, 9, 8, 8, 72);
        vadds(pAInvRem, pInvRem + lastStep * 64U, 0.0f, 1, 8, 1, 64, 8); PipeBarrier<PIPE_V>();
        vadd(pADot, pDotT1, pE0 + 24U, 1, 8, 1, 9, 64, 8, 72); PipeBarrier<PIPE_V>();
        vsub(pA, pE2, pADot, repsC, 1, 1, 0, 8, 8, 8); PipeBarrier<PIPE_V>();

        vand(pQ0U16, pAU16, pMaskFull, repsC, 1, 1, 1, 8, 8, 8);
        vmul(pE2, pA, pAInvRem, repsC, 1, 1, 0, 8, 8, 8); PipeBarrier<PIPE_V>();
        vsub(pT1, pA, pQ0, repsC, 1, 1, 1, 8, 8, 8);
        vmul(pP0M, pQ0, pAInvHi, repsC, 1, 1, 0, 8, 8, 8);
        {
            const uint64_t rnBase0 = static_cast<uint64_t>(R8_OFF_RAWNORM) + static_cast<uint64_t>(lastStep - 1U) * 2048ULL;
            uint64_t srcRow[16];
            #pragma clang loop unroll(full)
            for (uint32_t n = 0U; n < 16U; ++n) { srcRow[n] = rnBase0 + static_cast<uint64_t>(n) * 32ULL; }
            set_va_reg_sb(VA2, srcRow); set_va_reg_sb(VA3, srcRow + 8);
        }
        PipeBarrier<PIPE_V>();
        vmla(pE2, pT1, pAInvHi, repsC, 1, 1, 0, 8, 8, 8); PipeBarrier<PIPE_V>();
        vadd(pE0, pP0M, pE2, repsC, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        RunBatchedTwoProdN8(sumAStart, kSumA, pRawSum, pTpY0, pTpSHi, pTpSLo, pTpYLo, pTpP0,
                            pInvHi, pInvRem, pOnesO, pOnesE, pMaskO, pMaskE);
        scatter_vnchwconv_b32(VA4, VA6, repsV, rs16, rs16);
        scatter_vnchwconv_b32(VA0, VA2, repsV, rs16, rs16); PipeBarrier<PIPE_V>();
        vmul(pT1, pE2, pQ0, repsC, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
    }

    // Zero-(stepK&1)-branch paired (Row kEven, Col kEven-1) loop: cuts 100 branches + 60 muls + halves loop overhead!
    __ubuf__ float* pInvHiPtr   = pInvHi   + (lastStep - 1U) * 64U;
    __ubuf__ float* pInvRemPtr  = pInvRem  + (lastStep - 1U) * 64U;
    __ubuf__ float* pNormColPtr = pRawNorm + (lastStep - 2U) * 512U;
    uint64_t        rnRowAddr   = static_cast<uint64_t>(R8_OFF_RAWNORM) + static_cast<uint64_t>(lastStep - 3U) * 2048ULL;

    #pragma clang loop unroll(disable)
    for (uint32_t kEven = lastStep - 1U; kEven >= 2U; kEven -= 2U) {
        // --- Half A: Row Step (kEven = 38, 36, ..., 2) ---
        vadd(pE0, pT1, pT1 + 32U, repsC, 1, 1, 1, 9, 8, 8); PipeBarrier<PIPE_V>();
        vadd(pDotT0, pE0, pE0 + 8U, 1, 1, 9, 9, 8, 72, 72);
        vadds(pAInvHi, pInvHiPtr, 0.0f, 1, 8, 1, 64, 8); PipeBarrier<PIPE_V>();
        vadd(pDotT1, pDotT0, pE0 + 16U, 1, 1, 1, 9, 8, 8, 72);
        vadds(pAInvRem, pInvRemPtr, 0.0f, 1, 8, 1, 64, 8); PipeBarrier<PIPE_V>();
        vadd(pADot, pDotT1, pE0 + 24U, 1, 8, 1, 9, 64, 8, 72); PipeBarrier<PIPE_V>();
        vsub(pA, pE2, pADot, repsC, 1, 1, 0, 8, 8, 8); PipeBarrier<PIPE_V>();

        vand(pQ0U16, pAU16, pMaskFull, repsC, 1, 1, 1, 8, 8, 8);
        vmul(pE2, pA, pAInvRem, repsC, 1, 1, 0, 8, 8, 8); PipeBarrier<PIPE_V>();
        vsub(pT1, pA, pQ0, repsC, 1, 1, 1, 8, 8, 8);
        vmul(pP0M, pQ0, pAInvHi, repsC, 1, 1, 0, 8, 8, 8); PipeBarrier<PIPE_V>();
        vmla(pE2, pT1, pAInvHi, repsC, 1, 1, 0, 8, 8, 8); PipeBarrier<PIPE_V>();
        vadd(pE0, pP0M, pE2, repsC, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();

        scatter_vnchwconv_b32(VA4, VA6, repsV, rs16, rs16); PipeBarrier<PIPE_V>();
        vmul(pT1, pE2, pNormColPtr, repsC, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();

        // --- Half B: Col Step (kOdd = kEven - 1 = 37, 35, ..., 1) ---
        vadd(pE0, pT1, pT1 + 32U, repsC, 1, 1, 1, 9, 8, 8); PipeBarrier<PIPE_V>();
        vadd(pDotT0, pE0, pE0 + 8U, 1, 1, 9, 9, 8, 72, 72);
        vadds(pAInvHi, pInvHiPtr - 64U, 0.0f, 1, 8, 1, 64, 8); PipeBarrier<PIPE_V>();
        vadd(pDotT1, pDotT0, pE0 + 16U, 1, 1, 1, 9, 8, 8, 72);
        vadds(pAInvRem, pInvRemPtr - 64U, 0.0f, 1, 8, 1, 64, 8); PipeBarrier<PIPE_V>();
        vadd(pADot, pDotT1, pE0 + 24U, 1, 8, 1, 9, 64, 8, 72); PipeBarrier<PIPE_V>();
        vsub(pA, pE2, pADot, repsC, 1, 1, 0, 8, 8, 8); PipeBarrier<PIPE_V>();

        vand(pQ0U16, pAU16, pMaskFull, repsC, 1, 1, 1, 8, 8, 8);
        vmul(pE2, pA, pAInvRem, repsC, 1, 1, 0, 8, 8, 8); PipeBarrier<PIPE_V>();
        vsub(pT1, pA, pQ0, repsC, 1, 1, 1, 8, 8, 8);
        vmul(pP0M, pQ0, pAInvHi, repsC, 1, 1, 0, 8, 8, 8);
        {
            uint64_t srcRow[16];
            #pragma clang loop unroll(full)
            for (uint32_t n = 0U; n < 16U; ++n) { srcRow[n] = rnRowAddr + static_cast<uint64_t>(n) * 32ULL; }
            set_va_reg_sb(VA2, srcRow); set_va_reg_sb(VA3, srcRow + 8);
        }
        PipeBarrier<PIPE_V>();
        vmla(pE2, pT1, pAInvHi, repsC, 1, 1, 0, 8, 8, 8); PipeBarrier<PIPE_V>();
        vadd(pE0, pP0M, pE2, repsC, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();

        if (__builtin_expect((kEven - 1U) == splitStep, 0)) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            RunBatchedTwoProdN8(1U, splitStep - 1U, pRawSum, pTpY0, pTpSHi, pTpSLo, pTpYLo, pTpP0,
                                pInvHi, pInvRem, pOnesO, pOnesE, pMaskO, pMaskE);
        }
        scatter_vnchwconv_b32(VA4, VA6, repsV, rs16, rs16);
        scatter_vnchwconv_b32(VA0, VA2, repsV, rs16, rs16); PipeBarrier<PIPE_V>();
        vmul(pT1, pE2, pQ0, repsC, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();

        pInvHiPtr   -= 128U;
        pInvRemPtr  -= 128U;
        pNormColPtr -= 1024U;
        rnRowAddr   -= 4096ULL;
    }

    // Peeled stepK = 0 epilogue (zero branch overhead inside hot loop!)
    vadd(pE0,    pT1,    pT1 + 32U, repsC, 1, 1, 1,  9,  8,  8); PipeBarrier<PIPE_V>();
    vadd(pDotT0, pE0,    pE0 +  8U, 1,     1, 9, 9,  8, 72, 72); PipeBarrier<PIPE_V>();
    vadd(pDotT1, pDotT0, pE0 + 16U, 1,     1, 1, 9,  8,  8, 72); PipeBarrier<PIPE_V>();
    vadd(pADot,  pDotT1, pE0 + 24U, 1,     8, 1, 9, 64,  8, 72); PipeBarrier<PIPE_V>();
    vsub(pA,     pE2,    pADot,     repsC, 1, 1, 0,  8,  8,  8); PipeBarrier<PIPE_V>();
    vmul(pE0,    pA,     pQ0,       repsC, 1, 1, 1,  8,  8,  8); PipeBarrier<PIPE_V>();
    scatter_vnchwconv_b32(VA4, VA6, repsV, rs16, rs16);          PipeBarrier<PIPE_V>();

    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(gmGradIn + static_cast<uint64_t>(tStart) * 64ULL, pE2, 0, 1, normBlks, 0, 0);

    // Overlapped compact raw-CCE NaN Trap hidden behind MTE3 (eliminates LocalTensor wrapper overhead!)
    vmuls(pT1, pE2, 0.0f, repsC, 1U, 1U, 8U, 8U);
    PipeBarrier<PIPE_V>();
    vcgadd(pE0, pT1, repsC, 1U, 1U, 8U);
    PipeBarrier<PIPE_V>();
    if (repsC < 8U) {
        set_vector_mask(0ULL, (1ULL << (static_cast<uint32_t>(repsC) * 8U)) - 1ULL);
    }
    vcgadd(pE0, pE0, 1U, 1U, 1U, 8U);
    if (repsC < 8U) {
        set_vector_mask(~0ULL, ~0ULL);
    }
    SetFlag<HardEvent::V_S>(EVENT_ID3);
    WaitFlag<HardEvent::V_S>(EVENT_ID3);
    const __ubuf__ uint32_t* e0U32 = reinterpret_cast<const __ubuf__ uint32_t*>(pE0);
    uint32_t nanBits = 0U;
    for (uint32_t i = 0U; i < curC; ++i) {
        nanBits |= e0U32[i];
    }
    const bool hasNan = ((nanBits & 0x7FFFFFFFU) != 0U);
    SetFlag<HardEvent::S_V>(EVENT_ID3);
    WaitFlag<HardEvent::S_V>(EVENT_ID3);
    if (__builtin_expect(hasNan, 0)) {
        PipeBarrier<PIPE_ALL>();
        RunN8SafeFallback(gradOutput, normOut, sumOut, gradInput, tDim, numIters, tStart, curC);
    }
}

static __attribute__((noinline)) __aicore__ void InitVaAoS64N8(
    uint64_t e0Base, uint64_t e2Base, uint64_t n1Base, uint64_t q0Base)
{
    uint64_t dstQ0[16], srcN1[16], dstE2[16], srcE0[16];
    #pragma clang loop unroll(full)
    for (uint32_t n = 0U; n < 16U; ++n) {
        const uint64_t sOff = static_cast<uint64_t>(n) * 32ULL;
        srcN1[n] = n1Base + sOff;
        srcE0[n] = e0Base + sOff;
    }
    #pragma clang loop unroll(full)
    for (uint32_t c = 0U; c < 8U; ++c) {
        const uint64_t cOff = static_cast<uint64_t>(c) * 32ULL;
        dstQ0[2U * c]      = q0Base + cOff;
        dstQ0[2U * c + 1U] = q0Base + 256ULL + cOff;
        dstE2[2U * c]      = e2Base + cOff;
        dstE2[2U * c + 1U] = e2Base + 256ULL + cOff;
    }
    set_va_reg_sb(VA0, dstQ0); set_va_reg_sb(VA1, dstQ0 + 8);
    set_va_reg_sb(VA2, srcN1); set_va_reg_sb(VA3, srcN1 + 8);
    set_va_reg_sb(VA4, dstE2); set_va_reg_sb(VA5, dstE2 + 8);
    set_va_reg_sb(VA6, srcE0); set_va_reg_sb(VA7, srcE0 + 8);
}

template <bool CLAMP_SPLIT>
static __attribute__((noinline)) __aicore__ void RunN8FastAoS64(
    GM_ADDR gradOutput, GM_ADDR normOut, GM_ADDR sumOut, GM_ADDR gradInput,
    uint32_t tDim, uint32_t numIters, uint32_t tStart, uint32_t tCount)
{
    const __gm__ float* gmGradOut = reinterpret_cast<const __gm__ float*>(gradOutput);
    const __gm__ float* gmNorm    = reinterpret_cast<const __gm__ float*>(normOut);
    const __gm__ float* gmSum     = reinterpret_cast<const __gm__ float*>(sumOut);
    __gm__ float*       gmGradIn  = reinterpret_cast<__gm__ float*>(gradInput);

    __ubuf__ float* pE0     = reinterpret_cast<__ubuf__ float*>(F8_OFF_E0);
    __ubuf__ float* pE0S1   = pE0 + 128U;
    __ubuf__ float* pE4     = reinterpret_cast<__ubuf__ float*>(F8_OFF_E4);
    __ubuf__ float* pE2     = reinterpret_cast<__ubuf__ float*>(F8_OFF_E2);
    __ubuf__ float* pQ0     = reinterpret_cast<__ubuf__ float*>(F8_OFF_Q0);
    __ubuf__ float* pT1     = reinterpret_cast<__ubuf__ float*>(F8_OFF_T1);
    __ubuf__ float* pArenaO = reinterpret_cast<__ubuf__ float*>(F8_OFF_ARENAO);
    __ubuf__ float* pADot   = pArenaO;
    __ubuf__ float* pAInv0  = pArenaO + 8U;  __ubuf__ float* pASH0 = pArenaO + 16U; __ubuf__ float* pASL0 = pArenaO + 24U;
    __ubuf__ float* pAInv1  = pArenaO + 32U; __ubuf__ float* pASH1 = pArenaO + 40U; __ubuf__ float* pASL1 = pArenaO + 48U;
    __ubuf__ float* pAInvB  = pArenaO + 56U;
    __ubuf__ float* pNorm0  = reinterpret_cast<__ubuf__ float*>(F8_OFF_NORM0);
    __ubuf__ float* pNorm1  = reinterpret_cast<__ubuf__ float*>(F8_OFF_NORM1);
    __ubuf__ float* pSum0   = reinterpret_cast<__ubuf__ float*>(F8_OFF_SUM0);
    __ubuf__ float* pSum1   = reinterpret_cast<__ubuf__ float*>(F8_OFF_SUM1);
    __ubuf__ float* pDotT0  = reinterpret_cast<__ubuf__ float*>(F8_OFF_DOTT0);
    __ubuf__ float* pDotT1  = reinterpret_cast<__ubuf__ float*>(F8_OFF_DOTT1);
    __ubuf__ float* pY0     = reinterpret_cast<__ubuf__ float*>(F8_OFF_Y0);
    __ubuf__ float* pSHi    = reinterpret_cast<__ubuf__ float*>(F8_OFF_SHI);
    __ubuf__ float* pP0     = reinterpret_cast<__ubuf__ float*>(F8_OFF_P0);
    __ubuf__ float* pE0S    = reinterpret_cast<__ubuf__ float*>(F8_OFF_E0S);
    __ubuf__ float* pCorr   = reinterpret_cast<__ubuf__ float*>(F8_OFF_CORR);
    __ubuf__ float* pOnesO  = reinterpret_cast<__ubuf__ float*>(F8_OFF_ONESO);
    __ubuf__ float* pOnesE  = reinterpret_cast<__ubuf__ float*>(F8_OFF_ONESE);
    __ubuf__ uint16_t* pMaskFull  = reinterpret_cast<__ubuf__ uint16_t*>(F8_OFF_MASKF);
    __ubuf__ uint16_t* pMaskFullO = reinterpret_cast<__ubuf__ uint16_t*>(F8_OFF_MASKF + 768U); // B40 ODD!
    __ubuf__ uint16_t* pE2U16     = reinterpret_cast<__ubuf__ uint16_t*>(F8_OFF_E2);
    __ubuf__ uint16_t* pQ0U16     = reinterpret_cast<__ubuf__ uint16_t*>(F8_OFF_Q0);

    const uint32_t curC       = tCount;
    const uint32_t totalSteps = 2U * numIters;
    const uint32_t matElems   = curC * 64U;
    const uint32_t matAl256   = ((curC + 3U) & ~3U) * 64U;
    const uint32_t vecElems   = curC * 8U;
    const uint32_t vecAl64    = CeilAlign64(vecElems);
    const uint8_t  repsC      = static_cast<uint8_t>(curC);
    const uint8_t  reps8      = static_cast<uint8_t>((curC + 7U) >> 3U);
    const uint8_t  reps64     = static_cast<uint8_t>((vecElems + 63U) >> 6U);
    const uint8_t  repsV      = static_cast<uint8_t>((curC + 1U) >> 1U);
    const uint8_t  rs16       = (repsV > 1U) ? 16U : 0U;
    const bool     useStr9    = (curC <= 56U);
    const uint8_t  redBlkS    = useStr9 ? 9U : 4U;
    const uint8_t  redRepS    = useStr9 ? 72U : 32U;

    // Cycle-0 gradOut DMA BEFORE InitVecCtrlFast() -> hides vector_dup prologue!
    copy_gm_to_ubuf(pE2, gmGradOut + static_cast<uint64_t>(tStart) * 64ULL, 0, 1, static_cast<uint16_t>(curC * 8U), 0, 0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);

    InitVecCtrlFast();
    if (vecElems < vecAl64) {
        const uint32_t tailCnt = vecAl64 - vecElems;
        set_vector_mask(0ULL, (1ULL << tailCnt) - 1ULL);
        vector_dup(pSum0 + vecElems, 1.0f, 1U, 1U, 1U, 8U, 8U);
        vector_dup(pSum1 + vecElems, 1.0f, 1U, 1U, 1U, 8U, 8U);
        set_vector_mask(~0ULL, ~0ULL);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    }
    IssueLoadN8StepRaw(pNorm0, pSum0, gmNorm, gmSum, totalSteps - 1U, tStart, curC, tDim);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    IssueLoadN8StepRaw(pNorm1, pSum1, gmNorm, gmSum, totalSteps - 2U, tStart, curC, tDim);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

    // 0%-conflict full-width constants (hidden completely behind Cycle-0 Norm0/1 DMA!)
    vector_dup(pOnesO, 1.0f, 8U, 1U, 1U, 8U, 8U);
    vector_dup(pOnesE, 1.0f, 8U, 1U, 1U, 8U, 8U);
    vector_dup(reinterpret_cast<__ubuf__ int32_t*>(F8_OFF_MASKF), -4096, 64U, 1U, 1U, 8U, 8U);
    if constexpr (!CLAMP_SPLIT) {
        vector_dup(reinterpret_cast<__ubuf__ float*>(F8_OFF_NANACC), 0.0f, 1U, 1U, 1U, 8U, 8U);
    }
    InitVaAoS64N8(F8_OFF_E0, F8_OFF_E2, F8_OFF_NORM1, F8_OFF_Q0);
    PipeBarrier<PIPE_V>();

    LocalTensor<float>   ubE0(TPosition::VECCALC, F8_OFF_E0, (F8_CMAX + 2U) * 64U);
    LocalTensor<float>   ubE4(TPosition::VECCALC, F8_OFF_E4, F8_CMAX * 64U);
    LocalTensor<float>   ubE2(TPosition::VECCALC, F8_OFF_E2, F8_CMAX * 64U);
    LocalTensor<float>   ubT1(TPosition::VECCALC, F8_OFF_T1, F8_CMAX * 64U);
    LocalTensor<float>   ubNanAcc(TPosition::VECCALC, F8_OFF_NANACC, 64U);
    LocalTensor<uint8_t> ubSel0U8(TPosition::VECCALC, F8_OFF_SEL0U8, 1024U);
    const UnaryRepeatParams rpUnaryFlat{1U, 1U, 8U, 8U};

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    vdiv(pY0, pOnesO, pSum0, reps64, 1, 1, 1, 8, 8, 8);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(pSHi),  reinterpret_cast<__ubuf__ uint16_t*>(pSum0), pMaskFullO, reps64, 1, 1, 1,  8, 8, 8);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(pASH0), reinterpret_cast<__ubuf__ uint16_t*>(pSum0), pMaskFullO, reps64, 8, 1, 1, 64, 8, 8);
    PipeBarrier<PIPE_V>();
    vmul(pP0,   pSum0, pY0,  reps64, 1, 1, 1,  8, 8, 8);
    vsub(pASL0, pSum0, pSHi, reps64, 8, 1, 1, 64, 8, 8);
    PipeBarrier<PIPE_V>();
    vsub(pE0S, pOnesE, pP0, reps64, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();
    vmul(pQ0,   pE2, pNorm0, repsC,  1, 1, 1, 8, 8, 8);
    vmul(pCorr, pY0, pE0S,   reps64, 1, 1, 1, 8, 8, 8);
    PipeBarrier<PIPE_V>();

    #pragma clang loop unroll(disable)
    for (int32_t it = static_cast<int32_t>(numIters) - 1; it >= 0; --it) {
        const uint32_t uIt  = static_cast<uint32_t>(it);
        const uint32_t kCol = 2U * uIt + 1U;
        const uint32_t kRow = 2U * uIt;

        if (it > 0) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            IssueLoadN8StepRaw(pNorm0, pSum0, gmNorm, gmSum, kCol - 2U, tStart, curC, tDim);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        if (!useStr9) { set_vector_mask(0ULL, 0xFFFFFFFFULL); }
        vadd(pE0, pQ0, pQ0 + 32U, repsC, 1, 1, 1, redBlkS, 8, 8);
        if (!useStr9) { set_vector_mask(~0ULL, ~0ULL); }
        PipeBarrier<PIPE_V>();

        vadd(pDotT0, pE0,    pE0 + 8U,  reps8,  1, redBlkS, redBlkS,  8, redRepS, redRepS);
        vadd(pAInv0, pY0,    pCorr,     reps64, 8, 1, 1, 64,  8,  8);
        PipeBarrier<PIPE_V>();
        vadd(pDotT1, pDotT0, pE0 + 16U, reps8,  1, 1, redBlkS,  8,  8, redRepS);
        vmuls(pAInvB, pAInv0, 1.0001709461f, reps64, 8, 8, 64, 64);
        PipeBarrier<PIPE_V>();
        vadd(pADot,  pDotT1, pE0 + 24U, reps8,  8, 1, redBlkS, 64,  8, redRepS);
        PipeBarrier<PIPE_V>();
        vsub(pE0S1,  pE2,    pADot,     repsC,  1, 1, 0,  8,  8,  8);
        PipeBarrier<PIPE_V>();

        vmul(pQ0, pE0S1, pAInvB, repsC, 1, 1, 0, 8, 8, 8);
        if constexpr (CLAMP_SPLIT) {
            if (__builtin_expect(it < 2, 0)) { vmul(pE4, pE0S1, pAInv0, repsC, 1, 1, 0, 8, 8, 8); }
        }
        PipeBarrier<PIPE_V>();
        vand(pE2U16, pQ0U16, pMaskFull, repsC, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();

        vmul(pT1, pE2, pASH0, repsC, 1, 1, 0, 8, 8, 8);
        vmul(pQ0, pE2, pASL0, repsC, 1, 1, 0, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vsub(pE0,   pE0S1, pT1, repsC, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        vsub(pE0S1, pE0,   pQ0, repsC, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();

        vmul(pT1, pE0S1, pAInv0, repsC, 1, 1, 0, 8, 8, 8);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        if (it > 0) {
            vdiv(pY0, pOnesO, pSum1, reps64, 1, 1, 1, 8, 8, 8);
            vand(reinterpret_cast<__ubuf__ uint16_t*>(pSHi),  reinterpret_cast<__ubuf__ uint16_t*>(pSum1), pMaskFullO, reps64, 1, 1, 1,  8, 8, 8);
            vand(reinterpret_cast<__ubuf__ uint16_t*>(pASH1), reinterpret_cast<__ubuf__ uint16_t*>(pSum1), pMaskFullO, reps64, 8, 1, 1, 64, 8, 8);
        }
        PipeBarrier<PIPE_V>();

        vadd(pE0, pE2, pT1, repsC, 1, 1, 1, 8, 8, 8);
        if (it > 0) {
            vmul(pP0,   pSum1, pY0,  reps64, 1, 1, 1,  8, 8, 8);
            vsub(pASL1, pSum1, pSHi, reps64, 8, 1, 1, 64, 8, 8);
        }
        PipeBarrier<PIPE_V>();

        if constexpr (CLAMP_SPLIT) {
            if (__builtin_expect(it < 2, 0)) {
                Abs<float, false>(ubT1, ubE0, 64ULL, repsC, rpUnaryFlat); PipeBarrier<PIPE_V>();
                Compares(ubSel0U8, ubT1, MSG_N8_SAFE_FINITE_LIM, CMPMODE::LT, matAl256);
                SetMaskNorm(); set_vector_mask(~0ULL, ~0ULL); PipeBarrier<PIPE_V>();
                Select(ubE2, ubSel0U8, ubE0, ubE4, SELMODE::VSEL_TENSOR_TENSOR_MODE, matElems);
                SetMaskNorm(); set_vector_mask(~0ULL, ~0ULL); PipeBarrier<PIPE_V>();
                vadds(pE0, pE2, 0.0f, repsC, 1, 1, 8, 8); PipeBarrier<PIPE_V>();
            }
        }
        if (it == 0) { break; }

        scatter_vnchwconv_b32(VA4, VA6, repsV, rs16, rs16);
        scatter_vnchwconv_b32(VA0, VA2, repsV, rs16, rs16);
        vsub(pE0S, pOnesE, pP0, reps64, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();

        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        IssueLoadN8StepRaw(pNorm1, pSum1, gmNorm, gmSum, kRow - 2U, tStart, curC, tDim);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        vmul(pT1,   pE2, pQ0,  repsC,  1, 1, 1, 8, 8, 8);
        vmul(pCorr, pY0, pE0S, reps64, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();

        if (!useStr9) { set_vector_mask(0ULL, 0xFFFFFFFFULL); }
        vadd(pE0, pT1, pT1 + 32U, repsC, 1, 1, 1, redBlkS, 8, 8);
        if (!useStr9) { set_vector_mask(~0ULL, ~0ULL); }
        PipeBarrier<PIPE_V>();

        vadd(pDotT0, pE0,    pE0 + 8U,  reps8,  1, redBlkS, redBlkS,  8, redRepS, redRepS);
        vadd(pAInv1, pY0,    pCorr,     reps64, 8, 1, 1, 64,  8,  8);
        PipeBarrier<PIPE_V>();
        vadd(pDotT1, pDotT0, pE0 + 16U, reps8,  1, 1, redBlkS,  8,  8, redRepS);
        vmuls(pAInvB, pAInv1, 1.0001709461f, reps64, 8, 8, 64, 64);
        PipeBarrier<PIPE_V>();
        vadd(pADot,  pDotT1, pE0 + 24U, reps8,  8, 1, redBlkS, 64,  8, redRepS);
        PipeBarrier<PIPE_V>();
        vsub(pE0S1,  pE2,    pADot,     repsC,  1, 1, 0,  8,  8,  8);
        PipeBarrier<PIPE_V>();

        vmul(pQ0, pE0S1, pAInvB, repsC, 1, 1, 0, 8, 8, 8);
        if constexpr (CLAMP_SPLIT) {
            if (__builtin_expect(it < 2, 0)) { vmul(pE4, pE0S1, pAInv1, repsC, 1, 1, 0, 8, 8, 8); }
        }
        PipeBarrier<PIPE_V>();
        vand(pE2U16, pQ0U16, pMaskFull, repsC, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();

        vmul(pT1, pE2, pASH1, repsC, 1, 1, 0, 8, 8, 8);
        vmul(pQ0, pE2, pASL1, repsC, 1, 1, 0, 8, 8, 8);
        PipeBarrier<PIPE_V>();
        vsub(pE0,   pE0S1, pT1, repsC, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
        vsub(pE0S1, pE0,   pQ0, repsC, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();

        vmul(pT1, pE0S1, pAInv1, repsC, 1, 1, 0, 8, 8, 8);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        vdiv(pY0, pOnesO, pSum0, reps64, 1, 1, 1, 8, 8, 8);
        vand(reinterpret_cast<__ubuf__ uint16_t*>(pSHi),  reinterpret_cast<__ubuf__ uint16_t*>(pSum0), pMaskFullO, reps64, 1, 1, 1,  8, 8, 8);
        vand(reinterpret_cast<__ubuf__ uint16_t*>(pASH0), reinterpret_cast<__ubuf__ uint16_t*>(pSum0), pMaskFullO, reps64, 8, 1, 1, 64, 8, 8);
        PipeBarrier<PIPE_V>();

        vadd(pE0,   pE2,   pT1,  repsC,  1, 1, 1,  8, 8, 8);
        vmul(pP0,   pSum0, pY0,  reps64, 1, 1, 1,  8, 8, 8);
        vsub(pASL0, pSum0, pSHi, reps64, 8, 1, 1, 64, 8, 8);
        PipeBarrier<PIPE_V>();

        if constexpr (CLAMP_SPLIT) {
            if (__builtin_expect(it < 2, 0)) {
                Abs<float, false>(ubT1, ubE0, 64ULL, repsC, rpUnaryFlat); PipeBarrier<PIPE_V>();
                Compares(ubSel0U8, ubT1, MSG_N8_SAFE_FINITE_LIM, CMPMODE::LT, matAl256);
                SetMaskNorm(); set_vector_mask(~0ULL, ~0ULL); PipeBarrier<PIPE_V>();
                Select(ubE2, ubSel0U8, ubE0, ubE4, SELMODE::VSEL_TENSOR_TENSOR_MODE, matElems);
                SetMaskNorm(); set_vector_mask(~0ULL, ~0ULL); PipeBarrier<PIPE_V>();
                vadds(pE0, pE2, 0.0f, repsC, 1, 1, 8, 8); PipeBarrier<PIPE_V>();
            }
        }

        scatter_vnchwconv_b32(VA4, VA6, repsV, rs16, rs16);
        vsub(pE0S, pOnesE, pP0, reps64, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();

        vmul(pQ0,   pE2, pNorm0, repsC,  1, 1, 1, 8, 8, 8);
        vmul(pCorr, pY0, pE0S,   reps64, 1, 1, 1, 8, 8, 8);
        PipeBarrier<PIPE_V>();
    }

    scatter_vnchwconv_b32(VA4, VA6, repsV, rs16, rs16);
    scatter_vnchwconv_b32(VA0, VA2, repsV, rs16, rs16);
    PipeBarrier<PIPE_V>();
    vmul(pT1, pE2, pQ0, repsC, 1, 1, 1, 8, 8, 8); PipeBarrier<PIPE_V>();
    if (!useStr9) { set_vector_mask(0ULL, 0xFFFFFFFFULL); }
    vadd(pE0, pT1, pT1 + 32U, repsC, 1, 1, 1, redBlkS, 8, 8);
    if (!useStr9) { set_vector_mask(~0ULL, ~0ULL); }
    PipeBarrier<PIPE_V>();
    vadd(pDotT0, pE0,    pE0 + 8U,  reps8, 1, redBlkS, redBlkS,  8, redRepS, redRepS); PipeBarrier<PIPE_V>();
    vadd(pDotT1, pDotT0, pE0 + 16U, reps8, 1, 1, redBlkS,  8,  8, redRepS); PipeBarrier<PIPE_V>();
    vadd(pADot,  pDotT1, pE0 + 24U, reps8, 8, 1, redBlkS, 64,  8, redRepS); PipeBarrier<PIPE_V>();
    vsub(pE0S1,  pE2,    pADot,     repsC, 1, 1, 0,  8,  8,  8); PipeBarrier<PIPE_V>();
    vmul(pE0,    pE0S1,  pQ0,       repsC, 1, 1, 1,  8,  8,  8); PipeBarrier<PIPE_V>();
    scatter_vnchwconv_b32(VA4, VA6, repsV, rs16, rs16); PipeBarrier<PIPE_V>();

    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(gmGradIn + static_cast<uint64_t>(tStart) * 64ULL, pE2, 0, 1, static_cast<uint16_t>(curC * 8U), 0, 0);

    if constexpr (!CLAMP_SPLIT) {
        AccumulateNanTrapN8(ubNanAcc, ubE2, ubT1, curC);
        if (__builtin_expect(HasAnyNanInAcc64N8(ubNanAcc), 0)) {
            PipeBarrier<PIPE_ALL>();
            RunN8SafeFallback(gradOutput, normOut, sumOut, gradInput, tDim, numIters, tStart, tCount);
        }
    }
}

__aicore__ inline void RunN8FastCoreRange(GM_ADDR gradOutput, GM_ADDR normOut, GM_ADDR sumOut, GM_ADDR gradInput,
                                          uint32_t tDim, uint32_t numIters, uint32_t tStart, uint32_t tCount,
                                          uint32_t blk)
{
    (void)blk;
    if (2U * numIters <= MSG_N8_EXP_SAFE_MAX_STEPS) {
        RunN8FastAoS64<false>(gradOutput, normOut, sumOut, gradInput, tDim, numIters, tStart, tCount);
    } else {
        RunN8FastAoS64<true>(gradOutput, normOut, sumOut, gradInput, tDim, numIters, tStart, tCount);
    }
}

} // namespace NsMhcSinkhornGrad

#endif // MSG_N8_FAST_H
