/*!
 * \file flash_attention_full_s.h
 * \brief Single-Pass Full-S (splitS2=0, 32 < S <= 1024) Cooperative CV Engine (DAV_2201)
 *        - Zero oWsGm, zero oAcc UB, direct Fixpipe(oGm) with F322F16 / NoQuant
 *        - Dual-L0C full D <= 256 accumulation across all S_eff in one pass
 *        - 2-slot ping-pong sWsGm/pWsGm + 2-buf 48-bank-staggered AIV Strip-Softmax
 *        - L2 CACHE_MODE_DISABLE on oGm when total working set > 64 MiB
 */

#ifndef FLASHATTENTION_FULL_S_H
#define FLASHATTENTION_FULL_S_H

#include "kernel_operator.h"
#include "flash_attention_tiling_data.h"

namespace NsFlashAttention {

using namespace AscendC;

// Single-Pass Full-S FFTS flags (avoiding reserved [11..14]):
// Supports 2-slot (s=0..1), 4-slot Pair (s=0..3), and 6-slot Triple (s=0..5) in-place workspace (sWsGm == pWsGm)
__aicore__ __attribute__((always_inline)) inline uint16_t FsFlagSReady(uint32_t s) { return static_cast<uint16_t>(s); }
__aicore__ __attribute__((always_inline)) inline uint16_t FsFlagPReady(uint32_t s) { return static_cast<uint16_t>((s < 5U) ? (6U + s) : 15U); }

// Bank-group-separated (mod 512B phase 0 vs 256) + 48-bank-staggered UB layout (170.75 KiB < 183 KiB):
// Eliminates 100% of DAV_2201 16-bank-group Read-Read collisions across sUb/mUb, chunk-pairs, tmp0/tmp1, and brcb!
namespace FsUbFp16 {
constexpr uint32_t OFF_S_UB_0        =      0U; // 34816 B (Masked w/ +256B chunk skew: 8*(2048+256)=18432..34816), bank 0, group 0
constexpr uint32_t OFF_S_UB_1        =  34816U; // 34816 B (Masked w/ +256B chunk skew, ends 69632), bank 32, group 0
constexpr uint32_t OFF_M_UB_0        =  69888U; // 32768 B (f16*16384), bank 24, group 8 (anti-phase w/ sUb0!)
constexpr uint32_t OFF_M_UB_1        = 102656U; // 32768 B (f16*16384, ends 135424 <= OFF_TMP0), bank 40, group 8 (anti-phase w/ sUb1!)
constexpr uint32_t OFF_S_UB_0_NOMASK =      0U; // 68096 B (NoMask w/ +256B chunk skew: 8*(8192+256)=67584), bank 0, group 0
constexpr uint32_t OFF_S_UB_1_NOMASK =  68096U; // 68096 B (NoMask w/ +256B chunk skew, ends 136192), bank 16, group 0
constexpr uint32_t OFF_TMP0          = 136192U; // 16384 B (f32*4096 / f16*8192), bank 32, group 0
constexpr uint32_t OFF_TMP1          = 152832U; // 16384 B (f32*4096 / f16*8192), bank 24, group 8 (anti-phase w/ tmp0!)
constexpr uint32_t OFF_BRCB_F16      = 169216U; //  2048 B (f16*1024), bank 8, group 8 (anti-phase w/ even sUb chunks!)
constexpr uint32_t OFF_BRCB_F16_G0   = 171520U; //  2048 B (f16*1024), bank 24, group 0 (anti-phase w/ odd sUb chunks!)
constexpr uint32_t OFF_DIAG_MASK     = 173568U; //  1024 B (u8*1024, 64 rows * 16B for 128-col f16)
constexpr uint32_t OFF_TAIL_MASK     = 174592U; //  1024 B (u8*1024)
constexpr uint32_t OFF_ROW_MAX       = 175616U; //   256 B (f16*128)
constexpr uint32_t OFF_ROW_SUM       = 175872U; //   256 B (f32*64)
constexpr uint32_t OFF_ROW_INV_F16   = 176128U; //   256 B (f16*128)
constexpr uint32_t OFF_ONES          = 176384U; //   256 B (f32*64)
constexpr uint32_t OFF_NEG_MASK      = 176640U; //   256 B (f16*128)
constexpr uint32_t OFF_NEG_PAD       = 176896U; //   256 B (f16*128, ends 177152 <= 187392 B!)
} // namespace FsUbFp16

namespace FsUbFp32 {
constexpr uint32_t OFF_S_UB_0        =      0U; // 34816 B (Masked w/ +256B chunk skew: 8*(1024+64)*4), bank 0, group 0
constexpr uint32_t OFF_S_UB_1        =  34816U; // 34816 B (Masked w/ +256B chunk skew, ends 69632), bank 32, group 0
constexpr uint32_t OFF_M_UB_0        =  69888U; // 32768 B (f32*8192), bank 24, group 8 (anti-phase w/ sUb0!)
constexpr uint32_t OFF_M_UB_1        = 102656U; // 32768 B (f32*8192, ends 135424 <= OFF_TMP0), bank 40, group 8
constexpr uint32_t OFF_S_UB_0_NOMASK =      0U; // 68096 B (NoMask w/ +256B chunk skew: 8*(2048+64)*4=67584), group 0
constexpr uint32_t OFF_S_UB_1_NOMASK =  68096U; // 68096 B (NoMask w/ +256B chunk skew, ends 136192 == OFF_TMP0!), group 0
constexpr uint32_t OFF_TMP0          = 136192U; // 16384 B (f32*4096), bank 32, group 0
constexpr uint32_t OFF_TMP1          = 152832U; // 16384 B (f32*4096), bank 24, group 8 (anti-phase w/ tmp0!)
constexpr uint32_t OFF_BRCB_F32      = 169216U; //  2048 B (f32*512), group 8 (anti-phase w/ even 64-col sUb!)
constexpr uint32_t OFF_BRCB_F32_G0   = 171520U; //  2048 B (f32*512), group 0 (anti-phase w/ odd 64-col sUb!)
constexpr uint32_t OFF_DIAG_MASK     = 173568U; //   512 B
constexpr uint32_t OFF_TAIL_MASK     = 174080U; //   512 B
constexpr uint32_t OFF_ROW_MAX       = 174592U; //   256 B
constexpr uint32_t OFF_ROW_SUM       = 174848U; //   256 B
constexpr uint32_t OFF_ONES          = 175104U; //   256 B
constexpr uint32_t OFF_NEG_MASK      = 175360U; //   256 B
constexpr uint32_t OFF_NEG_PAD       = 175616U; //   256 B (ends 175872 <= 187392 B!)
} // namespace FsUbFp32

template <typename T>
class FlashAttentionFullS {
public:
    static constexpr uint32_t C0_SIZE = std::is_same_v<T, half> ? 16U : 8U;
    static constexpr uint32_t ELEM_BYTES = static_cast<uint32_t>(sizeof(T));

    struct FsStep {
        uint32_t round;
        uint32_t bh;
        uint32_t qb;
        uint32_t qStart;
        uint32_t curBr;
        uint32_t curEffS;
        uint32_t curQkBc;
        bool keepRes;
        bool valid;
    };

    struct FsPairUnit {
        FsStep s0;
        FsStep s1;
        FsStep s2;
        uint32_t nextRound;
        uint32_t count;
        bool hasPair;
        bool valid;
    };

    static __aicore__ __attribute__((always_inline)) inline FsStep MakeFsStep(
        uint32_t round, uint32_t bh, uint32_t qb,
        uint32_t S, uint32_t Br, uint32_t isCausal, uint32_t hasMask) {
        FsStep st{};
        st.round = round;
        st.bh = bh;
        st.qb = qb;
        st.qStart = qb * Br;
        st.curBr = (S - st.qStart < Br) ? (S - st.qStart) : Br;
        const bool canTruncateCausal = (isCausal != 0U) && ((hasMask == 0U) || (Br < S)) &&
                                       (st.qStart + st.curBr < S);
        st.curEffS = canTruncateCausal ? (st.qStart + st.curBr) : S;
        st.curQkBc = CeilAlignU(st.curEffS, 64U);
        st.valid = true;
        return st;
    }

    static __aicore__ __attribute__((always_inline)) inline bool IsPairKvResident(
        uint32_t S, uint32_t D, uint32_t Br, uint32_t numQBlocks, uint32_t numHeads, uint32_t usedCores) {
        if constexpr (!std::is_same_v<T, half>) {
            return false;
        } else {
            const uint32_t dAlignC0 = CeilAlignU(D, 16U);
            return (dAlignC0 <= 128U) && (Br == 128U) && ((S & 127U) == 0U) &&
                   ((numQBlocks & 1U) == 0U) && (numQBlocks >= 4U) &&
                   (numHeads >= usedCores) &&
                   (S * dAlignC0 * 2U <= 196608U) &&
                   (Br * dAlignC0 * 2U <= 32768U);
        }
    }

    // O(1) zero-stack Dual-Q Pair + Balanced Single-Tail unit loader (exact bijection across AIC & AIV!)
    template <bool kIsCausal = true, bool kAllowTriple = true>
    static __aicore__ __attribute__((always_inline)) inline FsPairUnit LoadPairUnit(
        uint32_t round, uint32_t coreIdx, uint32_t usedCores,
        uint32_t totalTasks, uint32_t numQBlocks, uint32_t numHeads,
        uint32_t S, uint32_t D, uint32_t Br, uint32_t isCausal, uint32_t hasMask, uint32_t groupQ = 2U) {
        FsPairUnit pu{};
        (void)isCausal;
        constexpr uint32_t causalU = kIsCausal ? 1U : 0U;
        if constexpr (kIsCausal && std::is_same_v<T, half>) {
            if (groupQ == 2U && IsPairKvResident(S, D, Br, numQBlocks, numHeads, usedCores)) {
                // Whole-Head L1-Resident Pair Schedule (#10/#11):
                // Phase 1: consecutive adjacent pairs of the SAME head per core -> 1x K/V read + full L0B reuse + 4-slot WS!
                // Phase 2: 1-wave balanced tail (singletons if remHeads*numQBlocks<=usedCores, else bottom-pair + singletons).
                const uint32_t nPairH = numQBlocks >> 1U;
                const uint32_t fullWaves = numHeads / usedCores;
                const uint32_t fullHeads = fullWaves * usedCores;
                const uint32_t remHeads = numHeads - fullHeads;
                const uint32_t fullPairRounds = fullWaves * nPairH;
                if (round < fullPairRounds) {
                    const uint32_t w = round / nPairH;
                    const uint32_t pi = round - w * nPairH;
                    const uint32_t bh = w * usedCores + coreIdx;
                    const uint32_t qb0 = (numQBlocks - 1U) - pi;
                    pu.s0 = MakeFsStep(round, bh, qb0, S, Br, 1U, hasMask);
                    pu.s1 = MakeFsStep(round, bh, pi, S, Br, 1U, hasMask);
                    pu.s2.valid = false;
                    pu.nextRound = round + 1U;
                    pu.count = 2U;
                    pu.hasPair = true;
                    pu.valid = true;
                    return pu;
                }
                if (remHeads == 0U) {
                    pu.valid = false;
                    return pu;
                }
                const uint32_t tailR = round - fullPairRounds;
                if (remHeads * numQBlocks <= usedCores) {
                    if (tailR > 0U || coreIdx >= remHeads * numQBlocks) {
                        pu.valid = false;
                        return pu;
                    }
                    const uint32_t revQb = coreIdx / remHeads;
                    const uint32_t bh = fullHeads + (coreIdx - revQb * remHeads);
                    const uint32_t qb = (numQBlocks - 1U) - revQb;
                    pu.s0 = MakeFsStep(round, bh, qb, S, Br, 1U, hasMask);
                    pu.s1.valid = false;
                    pu.s2.valid = false;
                    pu.nextRound = round + 1U;
                    pu.count = 1U;
                    pu.hasPair = false;
                    pu.valid = true;
                    return pu;
                }
                if (remHeads * (numQBlocks - 1U) <= usedCores) {
                    const uint32_t singleTasks = remHeads * (numQBlocks - 2U);
                    const uint32_t totalTailUnits = singleTasks + remHeads;
                    if (tailR > 0U || coreIdx >= totalTailUnits) {
                        pu.valid = false;
                        return pu;
                    }
                    if (coreIdx < singleTasks) {
                        const uint32_t revQb = coreIdx / remHeads;
                        const uint32_t bh = fullHeads + (coreIdx - revQb * remHeads);
                        const uint32_t qb = (numQBlocks - 1U) - revQb;
                        pu.s0 = MakeFsStep(round, bh, qb, S, Br, 1U, hasMask);
                        pu.s1.valid = false;
                        pu.s2.valid = false;
                        pu.count = 1U;
                        pu.hasPair = false;
                    } else {
                        const uint32_t bh = fullHeads + (coreIdx - singleTasks);
                        pu.s0 = MakeFsStep(round, bh, 1U, S, Br, 1U, hasMask);
                        pu.s1 = MakeFsStep(round, bh, 0U, S, Br, 1U, hasMask);
                        pu.s2.valid = false;
                        pu.count = 2U;
                        pu.hasPair = true;
                    }
                    pu.nextRound = round + 1U;
                    pu.valid = true;
                    return pu;
                }
                const uint32_t remPairs = remHeads * nPairH;
                for (uint32_t tr = tailR; ; ++tr) {
                    const uint32_t base = tr * usedCores;
                    if (base >= remPairs) {
                        pu.valid = false;
                        return pu;
                    }
                    const uint32_t offset = ((tr & 1U) != 0U) ? (usedCores - 1U - coreIdx) : coreIdx;
                    const uint32_t u = base + offset;
                    if (u >= remPairs) {
                        continue;
                    }
                    const uint32_t pIdx = u / remHeads;
                    const uint32_t bh = fullHeads + (u - pIdx * remHeads);
                    const uint32_t qb0 = (numQBlocks - 1U) - 2U * pIdx;
                    pu.s0 = MakeFsStep(fullPairRounds + tr, bh, qb0, S, Br, 1U, hasMask);
                    pu.s1 = MakeFsStep(fullPairRounds + tr, bh, qb0 - 1U, S, Br, 1U, hasMask);
                    pu.s2.valid = false;
                    pu.nextRound = fullPairRounds + tr + 1U;
                    pu.count = 2U;
                    pu.hasPair = true;
                    pu.valid = true;
                    return pu;
                }
            }
        }
        if constexpr (kAllowTriple) {
            if ((groupQ == 3U) && (!kIsCausal || (numQBlocks == 3U))) {
                const uint32_t nGrpH = numQBlocks / 3U;
                const uint32_t totGrp = numHeads * nGrpH;
                const bool keepAllG = ((numQBlocks % 3U) == 0U) &&
                                      (CeilDivU(totGrp, usedCores) * 3U <= CeilDivU(totalTasks, usedCores));
                const uint32_t keepGrp = keepAllG ? totGrp : ((totGrp / usedCores) * usedCores);
                const uint32_t remG = totGrp - keepGrp;
                const uint32_t remQb = numQBlocks - nGrpH * 3U;
                const bool useBalTail = kIsCausal && (remG > 0U) && (2U * remG <= usedCores) && (remQb == 0U);
                const uint32_t totUnitsG = keepGrp + (useBalTail ? (2U * remG) : (3U * remG)) + numHeads * remQb;
                for (; ; ++round) {
                    const uint32_t base = round * usedCores;
                    if (base >= totUnitsG) {
                        pu.valid = false;
                        return pu;
                    }
                    const uint32_t offset = ((round & 1U) != 0U) ? (usedCores - 1U - coreIdx) : coreIdx;
                    const uint32_t u = base + offset;
                    if (u >= totUnitsG) {
                        continue;
                    }
                    pu.nextRound = round + 1U;
                    pu.valid = true;
                    if (u < keepGrp) {
                        const uint32_t bh = u / nGrpH;
                        const uint32_t gi = u - bh * nGrpH;
                        const uint32_t qb0 = 3U * gi;
                        if constexpr (kIsCausal) {
                            pu.s0 = MakeFsStep(round, bh, qb0 + 2U, S, Br, 1U, hasMask);
                            pu.s1 = MakeFsStep(round, bh, qb0 + 1U, S, Br, 1U, hasMask);
                            pu.s2 = MakeFsStep(round, bh, qb0, S, Br, 1U, hasMask);
                        } else {
                            pu.s0 = MakeFsStep(round, bh, qb0, S, Br, 0U, hasMask);
                            pu.s1 = MakeFsStep(round, bh, qb0 + 1U, S, Br, 0U, hasMask);
                            pu.s2 = MakeFsStep(round, bh, qb0 + 2U, S, Br, 0U, hasMask);
                        }
                        pu.count = 3U;
                        pu.hasPair = true;
                    } else if (useBalTail && (u < keepGrp + 2U * remG)) {
                        const uint32_t su = u - keepGrp;
                        if (su < remG) {
                            const uint32_t gUnit = keepGrp + su;
                            const uint32_t bh = gUnit / nGrpH;
                            const uint32_t gi = gUnit - bh * nGrpH;
                            const uint32_t qb0 = 3U * gi;
                            pu.s0 = MakeFsStep(round, bh, qb0 + 2U, S, Br, 1U, hasMask);
                            pu.s1.valid = false;
                            pu.s2.valid = false;
                            pu.count = 1U;
                            pu.hasPair = false;
                        } else {
                            const uint32_t gUnit = keepGrp + (su - remG);
                            const uint32_t bh = gUnit / nGrpH;
                            const uint32_t gi = gUnit - bh * nGrpH;
                            const uint32_t qb0 = 3U * gi;
                            pu.s0 = MakeFsStep(round, bh, qb0 + 1U, S, Br, 1U, hasMask);
                            pu.s1 = MakeFsStep(round, bh, qb0, S, Br, 1U, hasMask);
                            pu.s2.valid = false;
                            pu.count = 2U;
                            pu.hasPair = true;
                        }
                    } else if (!useBalTail && (u < keepGrp + 3U * remG)) {
                        const uint32_t su = u - keepGrp;
                        const uint32_t sub = su / remG;
                        const uint32_t gUnit = keepGrp + (su - sub * remG);
                        const uint32_t bh = gUnit / nGrpH;
                        const uint32_t gi = gUnit - bh * nGrpH;
                        const uint32_t qb = 3U * gi + (kIsCausal ? (2U - sub) : sub);
                        pu.s0 = MakeFsStep(round, bh, qb, S, Br, causalU, hasMask);
                        pu.s1.valid = false;
                        pu.s2.valid = false;
                        pu.count = 1U;
                        pu.hasPair = false;
                    } else {
                        const uint32_t su = u - (keepGrp + 3U * remG);
                        const uint32_t bh = su / remQb;
                        const uint32_t qi = su - bh * remQb;
                        pu.s0 = MakeFsStep(round, bh, 3U * nGrpH + qi, S, Br, causalU, hasMask);
                        pu.s1.valid = false;
                        pu.s2.valid = false;
                        pu.count = 1U;
                        pu.hasPair = false;
                    }
                    return pu;
                }
            }
        }
        const uint32_t nPairH = numQBlocks >> 1U;
        const uint32_t totPairs = numHeads * nPairH;
        const bool keepAllPairs = ((numQBlocks & 1U) == 0U) &&
                                  (!kIsCausal
                                       ? (CeilDivU(totPairs, usedCores) * 2U <= CeilDivU(totalTasks, usedCores))
                                       : (totPairs >= 6U * usedCores));
        // 910B4 96 MiB L2 causal head-group snake: keep active KV <= 18 MiB w/ <1% wave imbalance (#14: 16M KV, 0.69% imb)
        if constexpr (kIsCausal) {
            const uint64_t kvTotalBytes = 2ULL * static_cast<uint64_t>(numHeads) *
                                          static_cast<uint64_t>(S) * static_cast<uint64_t>(D) * ELEM_BYTES;
            if (keepAllPairs && (nPairH > 0U) &&
                (2U * usedCores >= nPairH) && (kvTotalBytes >= (24ULL << 20))) {
                const uint64_t kvPerHead = 2ULL * static_cast<uint64_t>(S) * static_cast<uint64_t>(D) * ELEM_BYTES;
                const uint32_t ghL2 = static_cast<uint32_t>(
                    ((18ULL << 20) >= kvPerHead) ? ((18ULL << 20) / kvPerHead) : 1ULL);
                const uint32_t ghWave = (2U * usedCores) / nPairH;
                const uint32_t ghMax = (ghL2 < ghWave) ? ghL2 : ghWave;
                const uint32_t numGroups = CeilDivU(numHeads, (ghMax > 0U) ? ghMax : 1U);
                if (numGroups > 1U) {
                    uint32_t curR = 0U;
                    uint32_t rot = 0U;
                    for (uint32_t gIdx = 0U; gIdx < numGroups; ++gIdx) {
                        const uint32_t h0 = (gIdx * numHeads) / numGroups;
                        const uint32_t h1 = ((gIdx + 1U) * numHeads) / numGroups;
                        const uint32_t cgh = h1 - h0;
                        const uint32_t gPairs = cgh * nPairH;
                        const uint32_t cLoc = (coreIdx + usedCores - rot) % usedCores;
                        if (cLoc < gPairs) {
                            if (curR == round) {
                                const uint32_t pIdx = cLoc / cgh;
                                const uint32_t bh = h0 + (cLoc - pIdx * cgh);
                                const uint32_t qb0 = (numQBlocks - 1U) - 2U * pIdx;
                                pu.s0 = MakeFsStep(round, bh, qb0, S, Br, 1U, hasMask);
                                pu.s1 = MakeFsStep(round, bh, qb0 - 1U, S, Br, 1U, hasMask);
                                pu.s2.valid = false;
                                pu.nextRound = round + 1U;
                                pu.count = 2U;
                                pu.hasPair = true;
                                pu.valid = true;
                                return pu;
                            }
                            ++curR;
                        }
                        const uint32_t j1 = 2U * usedCores - 1U - cLoc;
                        if (j1 < gPairs) {
                            if (curR == round) {
                                const uint32_t pIdx = j1 / cgh;
                                const uint32_t bh = h0 + (j1 - pIdx * cgh);
                                const uint32_t qb0 = (numQBlocks - 1U) - 2U * pIdx;
                                pu.s0 = MakeFsStep(round, bh, qb0, S, Br, 1U, hasMask);
                                pu.s1 = MakeFsStep(round, bh, qb0 - 1U, S, Br, 1U, hasMask);
                                pu.s2.valid = false;
                                pu.nextRound = round + 1U;
                                pu.count = 2U;
                                pu.hasPair = true;
                                pu.valid = true;
                                return pu;
                            }
                            ++curR;
                        }
                        const uint32_t heavyCnt = (gPairs < usedCores)
                                                ? gPairs
                                                : ((2U * usedCores - gPairs) % usedCores);
                        rot = (rot + heavyCnt) % usedCores;
                    }
                    pu.valid = false;
                    return pu;
                }
            }
        }
        const uint32_t keepPairs = keepAllPairs ? totPairs : ((totPairs / usedCores) * usedCores);
        const uint32_t remP = totPairs - keepPairs;
        const uint32_t oddS = ((numQBlocks & 1U) != 0U) ? numHeads : 0U;
        const uint32_t totUnits = keepPairs + 2U * remP + oddS;

        for (; ; ++round) {
            const uint32_t base = round * usedCores;
            if (base >= totUnits) {
                pu.valid = false;
                return pu;
            }
            const uint32_t offset = ((round & 1U) != 0U) ? (usedCores - 1U - coreIdx) : coreIdx;
            const uint32_t u = base + offset;
            if (u >= totUnits) {
                continue;
            }
            pu.nextRound = round + 1U;
            pu.valid = true;
            if (u < keepPairs) {
                uint32_t bh = 0U, qb0 = 0U, qb1 = 0U;
                if constexpr (kIsCausal) {
                    const uint32_t pIdx = u / numHeads;
                    bh = u - pIdx * numHeads;
                    qb0 = (numQBlocks - 1U) - 2U * pIdx;
                    qb1 = qb0 - 1U;
                } else {
                    bh = u / nPairH;
                    const uint32_t pIdx = u - bh * nPairH;
                    qb0 = 2U * pIdx;
                    qb1 = qb0 + 1U;
                }
                pu.s0 = MakeFsStep(round, bh, qb0, S, Br, causalU, hasMask);
                pu.s1 = MakeFsStep(round, bh, qb1, S, Br, causalU, hasMask);
                pu.s2.valid = false;
                pu.count = 2U;
                pu.hasPair = true;
            } else if (u < keepPairs + 2U * remP) {
                const uint32_t su = u - keepPairs;
                const bool isLo = (su >= remP);
                const uint32_t pIdxUnit = keepPairs + (isLo ? (su - remP) : su);
                uint32_t bh = 0U, qb = 0U;
                if constexpr (kIsCausal) {
                    const uint32_t pIdx = pIdxUnit / numHeads;
                    bh = pIdxUnit - pIdx * numHeads;
                    qb = ((numQBlocks - 1U) - 2U * pIdx) - (isLo ? 1U : 0U);
                } else {
                    bh = pIdxUnit / nPairH;
                    const uint32_t pIdx = pIdxUnit - bh * nPairH;
                    qb = 2U * pIdx + (isLo ? 1U : 0U);
                }
                pu.s0 = MakeFsStep(round, bh, qb, S, Br, causalU, hasMask);
                pu.s1.valid = false;
                pu.s2.valid = false;
                pu.count = 1U;
                pu.hasPair = false;
            } else {
                const uint32_t bh = u - (keepPairs + 2U * remP);
                const uint32_t qb = kIsCausal ? 0U : (numQBlocks - 1U);
                pu.s0 = MakeFsStep(round, bh, qb, S, Br, causalU, hasMask);
                pu.s1.valid = false;
                pu.s2.valid = false;
                pu.count = 1U;
                pu.hasPair = false;
            }
            return pu;
        }
    }

    // O(1) zero-stack Packed Multi-Q Bijection (padTensorBytes=5 Causal Wh8 & padTensorBytes=6 Non-Causal Wh6):
    // Stores up to 8 Q-block indices packed 4-bits/sub inside pu.s1.round (zero sizeof(FsPairUnit) growth!).
    static __aicore__ __attribute__((always_inline)) inline FsPairUnit MakePackedQuadUnit(
        uint32_t round, uint32_t bh, uint32_t qbPacked, uint32_t count, uint32_t S, uint32_t Br,
        uint32_t isCausal = 1U, uint32_t hasMask = 0U) {
        FsPairUnit pu{};
        pu.s0 = MakeFsStep(round, bh, qbPacked & 0xFU, S, Br, isCausal, hasMask);
        if (count > 1U) {
            pu.s1 = MakeFsStep(round, bh, (qbPacked >> 4U) & 0xFU, S, Br, isCausal, hasMask);
        } else {
            pu.s1.valid = false;
        }
        pu.s1.round = qbPacked; // pack all count <= 8 4-bit qb indices into unused s1.round!
        if (count > 2U) {
            pu.s2 = MakeFsStep(round, bh, (qbPacked >> 8U) & 0xFU, S, Br, isCausal, hasMask);
        } else {
            pu.s2.valid = false;
        }
        pu.nextRound = round + 1U;
        pu.count = count;
        pu.hasPair = (count >= 2U);
        pu.valid = true;
        return pu;
    }

    static __aicore__ __attribute__((always_inline)) inline FsStep GetQuadSubStep(
        const FsPairUnit& pu, uint32_t sub, uint32_t S, uint32_t Br,
        uint32_t isCausal = 1U, uint32_t hasMask = 0U) {
        const uint32_t qb = (pu.s1.round >> (sub * 4U)) & 0xFU;
        return MakeFsStep(pu.s0.round, pu.s0.bh, qb, S, Br, isCausal, hasMask);
    }

    static __aicore__ __attribute__((always_inline)) inline FsPairUnit LoadFp32Wh4DbUnit(
        uint32_t round, uint32_t coreIdx, uint32_t usedCores, uint32_t numHeads,
        uint32_t S, uint32_t Br, uint32_t hasMask) {
        FsPairUnit pu{};
        if (round == 0U) {
            pu.s0 = MakeFsStep(0U, coreIdx, 0U, S, Br, 0U, hasMask);
            pu.s1 = MakeFsStep(0U, coreIdx, 1U, S, Br, 0U, hasMask);
            pu.s2 = MakeFsStep(0U, coreIdx, 2U, S, Br, 0U, hasMask);
            pu.nextRound = 1U;
            pu.count = 4U;
            pu.hasPair = true;
            pu.valid = true;
            return pu;
        }
        if (round == 1U) {
            const uint32_t remTasks = (numHeads - usedCores) * 4U;
            if (coreIdx < remTasks) {
                const uint32_t bh = usedCores + (coreIdx >> 2U);
                const uint32_t qb = coreIdx & 3U;
                pu.s0 = MakeFsStep(1U, bh, qb, S, Br, 0U, hasMask);
                pu.s1.valid = false;
                pu.s2.valid = false;
                pu.nextRound = 2U;
                pu.count = 1U;
                pu.hasPair = false;
                pu.valid = true;
                return pu;
            }
        }
        pu.valid = false;
        return pu;
    }

    static __aicore__ __attribute__((always_inline)) inline FsPairUnit LoadQuadUnit(
        uint32_t round, uint32_t coreIdx, uint32_t usedCores, uint32_t numHeads, uint32_t S, uint32_t Br) {
        FsPairUnit pu{};
        const uint32_t fullW = numHeads / usedCores;
        const uint32_t rem = numHeads - fullW * usedCores;
        if (round < fullW) {
            const uint32_t bh = round * usedCores + coreIdx;
            return MakePackedQuadUnit(round, bh, 0x76543210U, 8U, S, Br);
        }
        if (rem == 0U) {
            pu.valid = false;
            return pu;
        }
        const uint32_t g = rem / 3U;
        const uint32_t role = coreIdx / g;
        const uint32_t gi = coreIdx - role * g;
        const uint32_t h0 = fullW * usedCores + 3U * gi;
        const uint32_t tr = round - fullW;
        if (role == 0U) {
            if (tr == 0U) return MakePackedQuadUnit(round, h0, 0x00000765U, 3U, S, Br);
        } else if (role == 1U) {
            if (tr == 0U) return MakePackedQuadUnit(round, h0 + 1U, 0x00000765U, 3U, S, Br);
        } else if (role == 2U) {
            if (tr == 0U) return MakePackedQuadUnit(round, h0 + 2U, 0x00007650U, 4U, S, Br);
        } else if (role == 3U) {
            if (tr == 0U) return MakePackedQuadUnit(round, h0, 0x00043210U, 5U, S, Br);
            if (tr == 1U) return MakePackedQuadUnit(round, h0 + 2U, 0x00000032U, 2U, S, Br);
        } else if (role == 4U) {
            if (tr == 0U) return MakePackedQuadUnit(round, h0 + 1U, 0x00043210U, 5U, S, Br);
            if (tr == 1U) return MakePackedQuadUnit(round, h0 + 2U, 0x00000041U, 2U, S, Br);
        }
        pu.valid = false;
        return pu;
    }

    static __aicore__ __attribute__((always_inline)) inline FsPairUnit LoadNonCausalWh6Unit(
        uint32_t round, uint32_t coreIdx, uint32_t usedCores, uint32_t numHeads,
        uint32_t S, uint32_t Br, uint32_t hasMask) {
        FsPairUnit pu{};
        const uint32_t fullW = numHeads / usedCores;
        const uint32_t rem = numHeads - fullW * usedCores;
        if (round < fullW) {
            const uint32_t bh = round * usedCores + coreIdx;
            return MakePackedQuadUnit(round, bh, 0x00543210U, 6U, S, Br, 0U, hasMask);
        }
        if (rem == 0U) {
            pu.valid = false;
            return pu;
        }
        const uint32_t g = rem / 3U;
        const uint32_t role = coreIdx / g;
        const uint32_t gi = coreIdx - role * g;
        const uint32_t h0 = fullW * usedCores + 3U * gi;
        const uint32_t tr = round - fullW;
        if (role == 0U) {
            if (tr == 0U) return MakePackedQuadUnit(round, h0, 0x00003210U, 4U, S, Br, 0U, hasMask);
        } else if (role == 1U) {
            if (tr == 0U) return MakePackedQuadUnit(round, h0 + 1U, 0x00003210U, 4U, S, Br, 0U, hasMask);
        } else if (role == 2U) {
            if (tr == 0U) return MakePackedQuadUnit(round, h0 + 2U, 0x00003210U, 4U, S, Br, 0U, hasMask);
        } else if (role == 3U) {
            if (tr == 0U) return MakePackedQuadUnit(round, h0, 0x00000054U, 2U, S, Br, 0U, hasMask);
            if (tr == 1U) return MakePackedQuadUnit(round, h0 + 2U, 0x00000004U, 1U, S, Br, 0U, hasMask);
        } else if (role == 4U) {
            if (tr == 0U) return MakePackedQuadUnit(round, h0 + 1U, 0x00000054U, 2U, S, Br, 0U, hasMask);
            if (tr == 1U) return MakePackedQuadUnit(round, h0 + 2U, 0x00000005U, 1U, S, Br, 0U, hasMask);
        }
        pu.valid = false;
        return pu;
    }

    struct AicPipeState {
        bool l0aBusy[2] = {false, false};   // M_MTE1 EV0, EV1
        bool l0bBusy[2] = {false, false};   // M_MTE1 EV5, EV6
        bool l1QBusy[2] = {false, false};   // MTE1_MTE2 EV0, EV5
        bool l1PBusy[2] = {false, false};   // MTE1_MTE2 EV3, EV4
        bool l1KVBusy[2] = {false, false};  // MTE1_MTE2 EV1, EV2
        bool l0cBusy[2] = {false, false};   // FIX_M EV0, EV1 (when !useUnitFlag)
        uint32_t lastRightFmat = 0U;
        uint32_t lastKBh = 0xFFFFFFFFU;
        uint32_t lastVBh = 0xFFFFFFFFU;
        bool kResReady = false;
        bool vResReady = false;
    };

    static __aicore__ __attribute__((always_inline)) inline bool IsKvResident(
        uint32_t S, uint32_t Br, uint32_t dAlignC0, uint32_t dAlign16,
        uint32_t isCausal, uint32_t numQBlocks, uint32_t numHeads, uint32_t usedCores) {
        const uint32_t sAlign64 = CeilAlignU(S, 64U);
        const uint32_t actualSFull = CeilAlignU(S, 16U);
        const uint32_t qTileBytes = Br * dAlignC0 * ELEM_BYTES;
        const uint32_t kvCapBytes = (qTileBytes <= 32768U) ? 196608U : 131072U;
        const bool fitL1 = (dAlign16 <= 128U) && (qTileBytes <= 65536U) &&
                           (sAlign64 * dAlignC0 * ELEM_BYTES <= kvCapBytes) &&
                           (actualSFull * dAlignC0 * ELEM_BYTES <= kvCapBytes);
        if (!fitL1) {
            return false;
        }
        if ((isCausal == 0U) || (numQBlocks == 1U)) {
            return true;
        }
        if ((Br & 127U) != 0U) {
            return false;
        }
        if ((numHeads % usedCores) == 0U) {
            return true;
        }
        return (numHeads > usedCores) && (numQBlocks >= 4U) &&
               (sAlign64 * dAlignC0 * ELEM_BYTES > 32768U);
    }

    static __aicore__ __attribute__((always_inline)) inline uint32_t GcdU(uint32_t a, uint32_t b) {
        while (b != 0U) {
            const uint32_t t = a % b;
            a = b;
            b = t;
        }
        return a;
    }

    static __aicore__ __attribute__((always_inline)) inline uint32_t ComputeGroupHeads(
        uint32_t numHeads, uint32_t numQBlocks, uint32_t usedCores) {
        uint32_t g = (2U * usedCores) / GcdU(2U * usedCores, numQBlocks);
        if (g >= usedCores) {
            g = usedCores / GcdU(usedCores, numQBlocks);
        }
        if (g > numHeads) {
            g = numHeads;
        }
        return (g > 0U) ? g : 1U;
    }

    static __aicore__ __attribute__((always_inline)) inline bool ShouldGroupCausalHeads(
        uint32_t isCausal, uint32_t numQBlocks, uint32_t numHeads, uint32_t usedCores,
        uint32_t S, uint32_t D) {
        // Group causal heads when KV alone exceeds 56 MiB (#15: 64 MiB KV -> 10 MiB active in 910B4 96 MiB L2).
        const uint64_t kvTotalBytes = 2ULL * static_cast<uint64_t>(numHeads) *
                                      static_cast<uint64_t>(S) * static_cast<uint64_t>(D) *
                                      static_cast<uint64_t>(ELEM_BYTES);
        const uint32_t groupHeads = ComputeGroupHeads(numHeads, numQBlocks, usedCores);
        return (isCausal != 0U) && (numQBlocks >= 3U) && (numHeads > groupHeads) &&
               (kvTotalBytes >= (56ULL << 20));
    }

    static __aicore__ __attribute__((always_inline)) inline void MapTask(
        uint32_t taskIdx, uint32_t numQBlocks, uint32_t numHeads, uint32_t usedCores,
        uint32_t isCausal, bool l2GroupCausal, uint32_t& bhOut, uint32_t& qbOut) {
        if (isCausal != 0U) {
            if (l2GroupCausal) {
                const uint32_t groupHeads = ComputeGroupHeads(numHeads, numQBlocks, usedCores);
                const uint32_t gTasks = groupHeads * numQBlocks;
                const uint32_t fullGroups = numHeads / groupHeads;
                const uint32_t remHeads = numHeads - fullGroups * groupHeads;
                const bool mergeTail = (remHeads > 0U) && (remHeads * numQBlocks < usedCores);
                const uint32_t totalGroups = mergeTail ? fullGroups : (fullGroups + (remHeads > 0U ? 1U : 0U));
                uint32_t gIdx = taskIdx / gTasks;
                if (gIdx >= totalGroups) {
                    gIdx = totalGroups - 1U;
                }
                const uint32_t baseHead = gIdx * groupHeads;
                const uint32_t curGHeads = (gIdx + 1U == totalGroups) ? (numHeads - baseHead) : groupHeads;
                const uint32_t inG = taskIdx - gIdx * gTasks;
                const uint32_t revQb = inG / curGHeads;
                bhOut = baseHead + (inG - revQb * curGHeads);
                qbOut = (numQBlocks - 1U) - revQb;
            } else {
                const uint32_t revQb = taskIdx / numHeads;
                bhOut = taskIdx - revQb * numHeads;
                qbOut = (numQBlocks - 1U) - revQb;
            }
        } else {
            bhOut = taskIdx / numQBlocks;
            qbOut = taskIdx - bhOut * numQBlocks;
        }
    }

    static __aicore__ __attribute__((always_inline)) inline FsStep LoadStep(
        uint32_t round, uint32_t coreIdx, uint32_t usedCores,
        uint32_t totalTasks, uint32_t numQBlocks, uint32_t numHeads,
        uint32_t S, uint32_t Br, uint32_t isCausal, uint32_t hasMask,
        bool l2GroupCausal, bool kvResident) {
        FsStep st{};
        if (kvResident && numQBlocks >= 2U) {
            if (isCausal == 0U) {
                // Contiguous task slice per core -> consecutive Q-blocks share the same bh in L1!
                const uint32_t baseCnt = totalTasks / usedCores;
                const uint32_t remCnt = totalTasks - baseCnt * usedCores;
                const uint32_t myCnt = baseCnt + ((coreIdx < remCnt) ? 1U : 0U);
                if (round >= myCnt) {
                    st.valid = false;
                    return st;
                }
                const uint32_t myStart = coreIdx * baseCnt + ((coreIdx < remCnt) ? coreIdx : remCnt);
                const uint32_t taskIdx = myStart + round;
                st.round = round;
                st.bh = taskIdx / numQBlocks;
                st.qb = taskIdx - st.bh * numQBlocks;
                st.keepRes = true;
            } else {
                // Whole-head full waves + causal LPT snake single-Q tail when numHeads % usedCores != 0 (#10: 20H + 4H split)
                const uint32_t fullWaves = numHeads / usedCores;
                const uint32_t fullHeadSteps = fullWaves * numQBlocks;
                if (round < fullHeadSteps) {
                    const uint32_t w = round / numQBlocks;
                    const uint32_t revQb = round - w * numQBlocks;
                    st.round = round;
                    st.bh = w * usedCores + coreIdx;
                    st.qb = (numQBlocks - 1U) - revQb;
                    st.keepRes = true;
                } else {
                    const uint32_t remHeads = numHeads - fullWaves * usedCores;
                    const uint32_t tailTasks = remHeads * numQBlocks;
                    for (uint32_t tr = round - fullHeadSteps; ; ++tr, ++round) {
                        const uint32_t base = tr * usedCores;
                        if (base >= tailTasks) {
                            st.valid = false;
                            return st;
                        }
                        const uint32_t offset = ((tr & 1U) != 0U) ? (usedCores - 1U - coreIdx) : coreIdx;
                        const uint32_t tIdx = base + offset;
                        if (tIdx >= tailTasks) {
                            continue;
                        }
                        const uint32_t revQb = tIdx / remHeads;
                        st.round = round;
                        st.bh = fullWaves * usedCores + (tIdx - revQb * remHeads);
                        st.qb = (numQBlocks - 1U) - revQb;
                        st.keepRes = false;
                        break;
                    }
                }
            }
            st.qStart = st.qb * Br;
            st.curBr = (S - st.qStart < Br) ? (S - st.qStart) : Br;
            const bool canTruncateCausal = (isCausal != 0U) && ((hasMask == 0U) || (Br < S)) &&
                                           (st.qStart + st.curBr < S);
            st.curEffS = canTruncateCausal ? (st.qStart + st.curBr) : S;
            st.curQkBc = CeilAlignU(st.curEffS, 64U);
            st.valid = true;
            return st;
        }
        for (; ; ++round) {
            const uint32_t base = round * usedCores;
            if (base >= totalTasks) {
                st.valid = false;
                return st;
            }
            const uint32_t offset = ((round & 1U) != 0U) ? (usedCores - 1U - coreIdx) : coreIdx;
            const uint32_t taskIdx = base + offset;
            if (taskIdx >= totalTasks) {
                continue;
            }
            st.round = round;
            MapTask(taskIdx, numQBlocks, numHeads, usedCores, isCausal, l2GroupCausal, st.bh, st.qb);
            st.qStart = st.qb * Br;
            st.curBr = (S - st.qStart < Br) ? (S - st.qStart) : Br;
            const bool canTruncateCausal = (isCausal != 0U) && ((hasMask == 0U) || (Br < S)) &&
                                           (st.qStart + st.curBr < S);
            st.curEffS = canTruncateCausal ? (st.qStart + st.curBr) : S;
            st.curQkBc = CeilAlignU(st.curEffS, 64U);
            st.valid = true;
            return st;
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void LoadNd2Nz(
        const LocalTensor<T>& dstL1, GlobalTensor<T>& srcGm,
        uint64_t gmOff, uint32_t rows, uint32_t cols,
        uint32_t srcPitch, uint32_t dstRowsStride) {
        Nd2NzParams p{};
        p.ndNum = 1U;
        p.nValue = static_cast<uint16_t>(rows);
        p.dValue = static_cast<uint16_t>(cols);
        p.srcDValue = static_cast<uint16_t>(srcPitch);
        p.dstNzC0Stride = static_cast<uint16_t>(dstRowsStride);
        p.dstNzNStride = 1U;
        DataCopy(dstL1, srcGm[gmOff], p);
    }

    static __aicore__ __attribute__((always_inline)) inline void LoadVRowsPadded(
        const LocalTensor<T>& l1V, GlobalTensor<T>& vGm,
        uint64_t headOff, uint32_t kOff, uint32_t validV,
        uint32_t vL1Rows, uint32_t dOff, uint32_t dCur, uint32_t D) {
        const uint32_t remRows = validV & 15U;
        if (remRows == 0U) {
            LoadNd2Nz(l1V, vGm, headOff + static_cast<uint64_t>(kOff) * D + dOff,
                      validV, dCur, D, vL1Rows);
        } else {
            const uint32_t alignedBase = validV & ~15U;
            if (alignedBase > 0U) {
                LoadNd2Nz(l1V, vGm, headOff + static_cast<uint64_t>(kOff) * D + dOff,
                          alignedBase, dCur, D, vL1Rows);
            }
            // Pad tail 16-row fractal with finite row 0 before overwriting valid tail rows
            LoadNd2Nz(l1V[alignedBase * C0_SIZE], vGm, headOff + dOff, 16U, dCur, D, vL1Rows);
            PipeBarrier<PIPE_MTE2>();
            LoadNd2Nz(l1V[alignedBase * C0_SIZE], vGm,
                      headOff + static_cast<uint64_t>(kOff + alignedBase) * D + dOff,
                      remRows, dCur, D, vL1Rows);
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void PrefetchQ(
        const FsStep& st, uint32_t qBuf, uint32_t Br, uint32_t D, uint64_t headStride,
        GlobalTensor<T>& qGm, LocalTensor<T>& l1Q0, LocalTensor<T>& l1Q1, AicPipeState& ps) {
        const TEventID qEv = (qBuf == 0U) ? EVENT_ID0 : EVENT_ID5;
        if (ps.l1QBusy[qBuf]) {
            WaitFlag<HardEvent::MTE1_MTE2>(qEv);
            ps.l1QBusy[qBuf] = false;
        }
        const uint64_t headOff = static_cast<uint64_t>(st.bh) * headStride;
        LoadNd2Nz((qBuf == 0U) ? l1Q0 : l1Q1, qGm,
                  headOff + static_cast<uint64_t>(st.qStart) * D, st.curBr, D, D, Br);
        SetFlag<HardEvent::MTE2_MTE1>(qEv);
    }

    static __aicore__ __attribute__((always_inline)) inline bool IsHalfMDiagStep(
        const FsStep& st, uint32_t S, uint32_t D, uint32_t Br, uint32_t isCausal, uint32_t hasMask) {
        // Half-M diagonal skip accelerates D<=128 FP32 (#13, full kSub=64);
        // For D>128 (#15), disabling halfM avoids 4x M=64,K=32 Mmad split in favor of Dual-L0C M=128,N=128,K=64!
        if constexpr (std::is_same_v<T, half>) {
            (void)st; (void)S; (void)D; (void)Br; (void)isCausal; (void)hasMask;
            return false;
        } else {
            return (isCausal != 0U) && ((hasMask == 0U) || (Br < S)) &&
                   (Br == 128U) && (st.curEffS > st.qStart + 64U);
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void GetAivStepCols(
        const FsStep& st, uint32_t S, uint32_t D, uint32_t Br, uint32_t isCausal, uint32_t hasMask, uint32_t subId,
        uint32_t& myEffS, uint32_t& myQkBc, bool& halfMDiag) {
        halfMDiag = IsHalfMDiagStep(st, S, D, Br, isCausal, hasMask);
        if (halfMDiag && subId == 0U) {
            myEffS = st.qStart + 64U;
            myQkBc = st.qStart + 64U;
        } else {
            myEffS = st.curEffS;
            myQkBc = st.curQkBc;
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void LoadResidentV(
        uint32_t bh, uint32_t S, uint32_t Br, uint32_t isCausal, uint32_t D, uint32_t dAlignC0, uint64_t headStride,
        GlobalTensor<T>& vGm, LocalTensor<T>& l1VRes, AicPipeState& ps) {
        (void)Br;
        (void)isCausal;
        constexpr uint32_t kBlk = std::is_same_v<T, half> ? 128U : 64U;
        const uint32_t actualSFull = CeilAlignU(S, 16U);
        const uint32_t numVChunks = CeilDivU(actualSFull, kBlk);
        const uint64_t headOff = static_cast<uint64_t>(bh) * headStride;
        if (ps.l1KVBusy[1]) {
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            ps.l1KVBusy[1] = false;
        }
        for (uint32_t si = 0U; si < numVChunks; ++si) {
            const uint32_t kOff = si * kBlk;
            const uint32_t kStep = (actualSFull - kOff < kBlk) ? (actualSFull - kOff) : kBlk;
            const uint32_t validV = (S - kOff < kStep) ? (S - kOff) : kStep;
            LoadVRowsPadded(l1VRes[kOff * dAlignC0], vGm, headOff, kOff, validV, kStep, 0U, D, D);
        }
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
        ps.vResReady = true;
        ps.lastVBh = bh;
    }

    template <bool kIsCausal>
    static __aicore__ __attribute__((always_inline)) inline void ComputeBmm1Step(
        const FsStep& st, uint32_t slot, uint32_t qBuf, bool qPrefetched, bool waitSFree,
        bool kvResident, bool preloadFirstV, bool useUnitFlag, uint32_t hasMask,
        uint32_t S, uint32_t Br, uint32_t D, uint32_t dAlignC0, uint64_t headStride, uint32_t sSlotElems,
        GlobalTensor<T>& qGm, GlobalTensor<T>& kGm, GlobalTensor<T>& vGm, GlobalTensor<T>& sWsGm,
        LocalTensor<T>& l1Q0, LocalTensor<T>& l1Q1, LocalTensor<T>& l1KV0, LocalTensor<T>& l1KV1,
        LocalTensor<T>& l0a0, LocalTensor<T>& l0a1,
        LocalTensor<T>& l0b0, LocalTensor<T>& l0b1,
        LocalTensor<float>& l0c0, LocalTensor<float>& l0c1,
        AicPipeState& ps) {
        const uint64_t headOff = static_cast<uint64_t>(st.bh) * headStride;
        const uint32_t qkBc = st.curQkBc;
        const uint32_t kTileMax = std::is_same_v<T, half> ? 128U : 64U;
        const TEventID qEv = (qBuf == 0U) ? EVENT_ID0 : EVENT_ID5;
        LocalTensor<T>& l1Q = (qBuf == 0U) ? l1Q0 : l1Q1;
        const bool useHalfMDiag = kIsCausal && IsHalfMDiagStep(st, S, D, Br, 1U, hasMask);

        if (!qPrefetched) {
            PrefetchQ(st, qBuf, Br, D, headStride, qGm, l1Q0, l1Q1, ps);
        }

        const uint32_t numChunks = CeilDivU(qkBc, 128U);
        const bool kCached = kvResident && (st.bh == ps.lastKBh);
        if (kvResident) {
            // Streaming-first-Q cache: issue ONLY chunk 0 upfront (zero upfront Cube/AIV stall!), stream & cache chunks 1..N-1 in loop!
            if (!kCached) {
                const uint32_t cols0 = (qkBc < 128U) ? qkBc : 128U;
                const uint32_t validK0 = (st.curEffS < cols0) ? st.curEffS : cols0;
                if (ps.l1KVBusy[0]) {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                    ps.l1KVBusy[0] = false;
                }
                LoadNd2Nz(l1KV0, kGm, headOff, validK0, D, D, cols0);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
            }
            (void)preloadFirstV;
            (void)vGm;
        } else {
            // Streaming: pre-issue chunk 0 of K into l1KV0 (split 2x64 NZ when chunk 0 is half-M diagonal!)
            const uint32_t cols0 = (qkBc < 128U) ? qkBc : 128U;
            const uint32_t validK0 = (st.curEffS < cols0) ? st.curEffS : cols0;
            if (ps.l1KVBusy[0]) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                ps.l1KVBusy[0] = false;
            }
            if (useHalfMDiag && numChunks == 1U) {
                LoadNd2Nz(l1KV0, kGm, headOff, 64U, D, D, 64U);
                LoadNd2Nz(l1KV0[64U * dAlignC0], kGm, headOff + 64ULL * D, st.curEffS - 64U, D, D, 64U);
            } else {
                LoadNd2Nz(l1KV0, kGm, headOff, validK0, D, D, cols0);
            }
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
        }

        (void)waitSFree;

        bool qWaited = false;
        uint32_t abBuf = 0U;
        for (uint32_t ci = 0U; ci < numChunks; ++ci) {
            const uint32_t kCol = ci * 128U;
            const uint32_t chunkCols = (qkBc - kCol < 128U) ? (qkBc - kCol) : 128U;
            const uint32_t kBuf = ci & 1U;
            const TEventID kvEv = (kBuf == 0U) ? EVENT_ID1 : EVENT_ID2;
            LocalTensor<float>& l0cCur = (kBuf == 0U) ? l0c0 : l0c1;
            const TEventID fixEv = (kBuf == 0U) ? EVENT_ID0 : EVENT_ID1;

            if (!kvResident) {
                // Async prefetch next K chunk into opposite L1KV slot
                if (ci + 1U < numChunks) {
                    const uint32_t nextKCol = kCol + 128U;
                    const uint32_t nextCols = (qkBc - nextKCol < 128U) ? (qkBc - nextKCol) : 128U;
                    const uint32_t nextValid = (st.curEffS > nextKCol)
                                             ? ((st.curEffS - nextKCol < nextCols) ? (st.curEffS - nextKCol) : nextCols)
                                             : 1U;
                    const uint32_t nxtBuf = kBuf ^ 1U;
                    const TEventID nxtEv = (nxtBuf == 0U) ? EVENT_ID1 : EVENT_ID2;
                    LocalTensor<T>& l1KNxt = (nxtBuf == 0U) ? l1KV0 : l1KV1;
                    if (ps.l1KVBusy[nxtBuf]) {
                        WaitFlag<HardEvent::MTE1_MTE2>(nxtEv);
                        ps.l1KVBusy[nxtBuf] = false;
                    }
                    if (useHalfMDiag && (ci + 2U == numChunks)) {
                        LoadNd2Nz(l1KNxt, kGm, headOff + static_cast<uint64_t>(nextKCol) * D, 64U, D, D, 64U);
                        LoadNd2Nz(l1KNxt[64U * dAlignC0], kGm,
                                  headOff + static_cast<uint64_t>(nextKCol + 64U) * D,
                                  st.curEffS - (nextKCol + 64U), D, D, 64U);
                    } else {
                        LoadNd2Nz(l1KNxt, kGm,
                                  headOff + static_cast<uint64_t>(nextKCol) * D,
                                  nextValid, D, D, nextCols);
                    }
                    SetFlag<HardEvent::MTE2_MTE1>(nxtEv);
                }
            } else if (!kCached && (ci + 1U < numChunks)) {
                const uint32_t nextKCol = kCol + 128U;
                const uint32_t nextCols = (qkBc - nextKCol < 128U) ? (qkBc - nextKCol) : 128U;
                const uint32_t nextValid = (st.curEffS > nextKCol)
                                         ? ((st.curEffS - nextKCol < nextCols) ? (st.curEffS - nextKCol) : nextCols)
                                         : 1U;
                const TEventID nxtEv = ((kBuf ^ 1U) == 0U) ? EVENT_ID1 : EVENT_ID2;
                LoadNd2Nz(l1KV0[nextKCol * dAlignC0], kGm,
                          headOff + static_cast<uint64_t>(nextKCol) * D,
                          nextValid, D, D, nextCols);
                SetFlag<HardEvent::MTE2_MTE1>(nxtEv);
            }

            if (!qWaited) {
                WaitFlag<HardEvent::MTE2_MTE1>(qEv);
                qWaited = true;
            }
            if (!kCached) {
                WaitFlag<HardEvent::MTE2_MTE1>(kvEv);
            }

            // Lever 5: Half-M diagonal causal skip on final chunk [qStart..qStart+128) (FP32 Cube-bound path)
            if constexpr (kIsCausal && !std::is_same_v<T, half>) {
                if (useHalfMDiag && (ci + 1U == numChunks)) {
#pragma clang loop unroll(disable)
                    for (uint32_t halfIdx = 0U; halfIdx < 2U; ++halfIdx) {
                        const uint32_t mStart = (halfIdx == 0U) ? 0U : 64U;
                        const uint32_t mCur = (halfIdx == 0U) ? 128U : 64U;
                        const uint32_t cBuf = (halfIdx == 0U) ? kBuf : (kBuf ^ 1U);
                        LocalTensor<float>& l0cHalf = (cBuf == 0U) ? l0c0 : l0c1;
                        const TEventID fixEvHalf = (cBuf == 0U) ? EVENT_ID0 : EVENT_ID1;

                        for (uint32_t dOff = 0U; dOff < dAlignC0; dOff += kTileMax) {
                            const uint32_t kStep = (dAlignC0 - dOff < kTileMax) ? (dAlignC0 - dOff) : kTileMax;
                            const uint32_t kC0 = kStep / C0_SIZE;
                            const bool isLastD = (dOff + kTileMax >= dAlignC0);
                            LocalTensor<T>& l0a = (abBuf == 0U) ? l0a0 : l0a1;
                            LocalTensor<T>& l0b = (abBuf == 0U) ? l0b0 : l0b1;
                            const TEventID aEv = (abBuf == 0U) ? EVENT_ID0 : EVENT_ID1;
                            const TEventID bEv = (abBuf == 0U) ? EVENT_ID5 : EVENT_ID6;
                            const TEventID mEv = (abBuf == 0U) ? EVENT_ID0 : EVENT_ID1;

                            if (ps.l0aBusy[abBuf]) {
                                WaitFlag<HardEvent::M_MTE1>(aEv);
                                ps.l0aBusy[abBuf] = false;
                            }
                            if (ps.l0bBusy[abBuf]) {
                                WaitFlag<HardEvent::M_MTE1>(bEv);
                                ps.l0bBusy[abBuf] = false;
                            }

                            LoadData3DParamsV2Pro ldQ;
                            ldQ.channelSize = static_cast<uint16_t>(dAlignC0);
                            ldQ.extConfig = (static_cast<uint64_t>(mStart) << 48U) |
                                            (static_cast<uint64_t>(dOff) << 32U) |
                                            (static_cast<uint64_t>(mCur) << 16U) |
                                            static_cast<uint64_t>(kStep);
                            ldQ.fMatrixCtrl = false;
                            LoadData<T>(l0a, l1Q, ldQ);

                            if (kvResident) {
                                LoadData2DParams ldK4(0U, 4U, 1U, 0U, 0U, false, 0U);
                                const uint32_t c0Base = dOff / C0_SIZE;
                                for (uint32_t c0 = 0U; c0 < kC0; ++c0) {
                                    LoadData(l0b[c0 * 64U * C0_SIZE],
                                             l1KV0[kCol * dAlignC0 + (c0Base + c0) * 128U * C0_SIZE + halfIdx * 64U * C0_SIZE],
                                             ldK4);
                                }
                            } else {
                                LoadData2DParams ldK(0U, static_cast<uint8_t>(kC0 * 4U), 1U, 0U, 0U, false, 0U);
                                LoadData(l0b, ((kBuf == 0U) ? l1KV0 : l1KV1)[halfIdx * 64U * dAlignC0 + dOff * 64U], ldK);
                            }

                            if (halfIdx == 1U && isLastD) {
                                if (!kvResident) {
                                    SetFlag<HardEvent::MTE1_MTE2>(kvEv);
                                    ps.l1KVBusy[kBuf] = true;
                                } else {
                                    if (ps.l1KVBusy[0]) {
                                        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                                    }
                                    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                                    ps.l1KVBusy[0] = true;
                                }
                                SetFlag<HardEvent::MTE1_MTE2>(qEv);
                                ps.l1QBusy[qBuf] = true;
                            }

                            SetFlag<HardEvent::MTE1_M>(mEv);
                            WaitFlag<HardEvent::MTE1_M>(mEv);

                            if (dOff == 0U && !useUnitFlag && ps.l0cBusy[cBuf]) {
                                WaitFlag<HardEvent::FIX_M>(fixEvHalf);
                                ps.l0cBusy[cBuf] = false;
                            }

                            MmadParams mp{};
                            mp.m = static_cast<uint16_t>(mCur);
                            mp.n = 64U;
                            mp.k = static_cast<uint16_t>(kStep);
                            mp.cmatrixInitVal = (dOff == 0U);
                            mp.unitFlag = useUnitFlag ? (isLastD ? 3U : 2U) : 0U;
                            Mmad(l0cHalf, l0a, l0b, mp);

                            SetFlag<HardEvent::M_MTE1>(aEv);
                            SetFlag<HardEvent::M_MTE1>(bEv);
                            ps.l0aBusy[abBuf] = true;
                            ps.l0bBusy[abBuf] = true;
                            abBuf ^= 1U;
                        }

                        if constexpr (std::is_same_v<T, half>) {
                            const uint64_t sHalfGmOff = static_cast<uint64_t>(slot) * sSlotElems +
                                                        static_cast<uint64_t>(kCol) * Br +
                                                        ((halfIdx == 0U) ? 0ULL : (128ULL * 64ULL));
                            if (useUnitFlag) {
                                DataCopyCO12DstParams fpS{};
                                fpS.nz2ndEn = true;
                                fpS.nSize = 64U;
                                fpS.mSize = static_cast<uint16_t>(mCur);
                                fpS.srcStride = static_cast<uint16_t>(mCur);
                                fpS.dstStride = 64U;
                                fpS.quantPre = QuantMode_t::F322F16;
                                fpS.unitFlag = 3U;
                                DataCopy<half, float>(sWsGm[sHalfGmOff], l0cHalf, fpS);
                            } else {
                                FixpipeParamsV220 fpS{};
                                fpS.nSize = 64U;
                                fpS.mSize = static_cast<uint16_t>(mCur);
                                fpS.srcStride = static_cast<uint16_t>(mCur);
                                fpS.dstStride = 64U;
                                fpS.quantPre = QuantMode_t::F322F16;
                                fpS.unitFlag = 0U;
                                SetFlag<HardEvent::M_FIX>(fixEvHalf);
                                WaitFlag<HardEvent::M_FIX>(fixEvHalf);
                                Fixpipe<T, float, CFG_ROW_MAJOR>(sWsGm[sHalfGmOff], l0cHalf, fpS);
                                SetFlag<HardEvent::FIX_M>(fixEvHalf);
                                ps.l0cBusy[cBuf] = true;
                            }
                        } else {
                            const uint64_t sHalfGmOff = static_cast<uint64_t>(slot) * sSlotElems +
                                                        static_cast<uint64_t>(kCol) * Br +
                                                        ((halfIdx == 0U) ? 0ULL : (128ULL * 64ULL));
                            if (useUnitFlag) {
                                DataCopyCO12DstParams fpS{};
                                fpS.nz2ndEn = true;
                                fpS.nSize = 64U;
                                fpS.mSize = static_cast<uint16_t>(mCur);
                                fpS.srcStride = static_cast<uint16_t>(mCur);
                                fpS.dstStride = 64U;
                                fpS.quantPre = QuantMode_t::NoQuant;
                                fpS.unitFlag = 3U;
                                DataCopy<float, float>(sWsGm[sHalfGmOff], l0cHalf, fpS);
                            } else {
                                FixpipeParamsV220 fpS{};
                                fpS.nSize = 64U;
                                fpS.mSize = static_cast<uint16_t>(mCur);
                                fpS.srcStride = static_cast<uint16_t>(mCur);
                                fpS.dstStride = 64U;
                                fpS.quantPre = QuantMode_t::NoQuant;
                                fpS.unitFlag = 0U;
                                SetFlag<HardEvent::M_FIX>(fixEvHalf);
                                WaitFlag<HardEvent::M_FIX>(fixEvHalf);
                                Fixpipe<T, float, CFG_ROW_MAJOR>(sWsGm[sHalfGmOff], l0cHalf, fpS);
                                SetFlag<HardEvent::FIX_M>(fixEvHalf);
                                ps.l0cBusy[cBuf] = true;
                            }
                        }
                    }
                    continue;
                }
            }

            const uint32_t nFra = chunkCols >> 4U;
            // Keep full Q resident in L0A (l0a0 for D<=kTileMax, l0a0+l0a1 for D<=2*kTileMax: #06/#08/#09/#10/#11/#12/#14!)
            const bool qFitL0a = (dAlignC0 <= 2U * kTileMax) && !useHalfMDiag;
            for (uint32_t dOff = 0U; dOff < dAlignC0; dOff += kTileMax) {
                const uint32_t kStep = (dAlignC0 - dOff < kTileMax) ? (dAlignC0 - dOff) : kTileMax;
                const uint32_t kC0 = kStep / C0_SIZE;
                const bool isLastD = (dOff + kTileMax >= dAlignC0);
                const uint32_t aBuf = qFitL0a ? ((dOff == 0U) ? 0U : 1U) : abBuf;
                LocalTensor<T>& l0a = (aBuf == 0U) ? l0a0 : l0a1;
                LocalTensor<T>& l0b = (abBuf == 0U) ? l0b0 : l0b1;
                const TEventID aEv = (aBuf == 0U) ? EVENT_ID0 : EVENT_ID1;
                const TEventID bEv = (abBuf == 0U) ? EVENT_ID5 : EVENT_ID6;
                const TEventID mEv = (abBuf == 0U) ? EVENT_ID0 : EVENT_ID1;

                if (!qFitL0a || ci == 0U) {
                    if (ps.l0aBusy[aBuf]) {
                        WaitFlag<HardEvent::M_MTE1>(aEv);
                        ps.l0aBusy[aBuf] = false;
                    }
                    LoadData3DParamsV2Pro ldQ;
                    ldQ.channelSize = static_cast<uint16_t>(dAlignC0);
                    ldQ.extConfig = (static_cast<uint64_t>(0U) << 48U) |
                                    (static_cast<uint64_t>(dOff) << 32U) |
                                    (static_cast<uint64_t>(Br) << 16U) |
                                    static_cast<uint64_t>(kStep);
                    ldQ.fMatrixCtrl = false;
                    LoadData<T>(l0a, l1Q, ldQ);
                    if (qFitL0a && isLastD) {
                        SetFlag<HardEvent::MTE1_MTE2>(qEv);
                        ps.l1QBusy[qBuf] = true;
                    }
                }
                if (ps.l0bBusy[abBuf]) {
                    WaitFlag<HardEvent::M_MTE1>(bEv);
                    ps.l0bBusy[abBuf] = false;
                }

                LoadData2DParams ldK(0U, static_cast<uint8_t>(kC0 * nFra), 1U, 0U, 0U, false, 0U);
                if (kvResident) {
                    LoadData(l0b, l1KV0[kCol * dAlignC0 + dOff * chunkCols], ldK);
                } else {
                    LoadData(l0b, ((kBuf == 0U) ? l1KV0 : l1KV1)[dOff * chunkCols], ldK);
                }

                if (isLastD) {
                    if (!kvResident) {
                        SetFlag<HardEvent::MTE1_MTE2>(kvEv);
                        ps.l1KVBusy[kBuf] = true;
                    } else if (ci + 1U == numChunks) {
                        if (ps.l1KVBusy[0]) {
                            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                        }
                        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                        ps.l1KVBusy[0] = true;
                    }
                    if (!qFitL0a && (ci + 1U == numChunks)) {
                        SetFlag<HardEvent::MTE1_MTE2>(qEv);
                        ps.l1QBusy[qBuf] = true;
                    }
                }

                SetFlag<HardEvent::MTE1_M>(mEv);
                WaitFlag<HardEvent::MTE1_M>(mEv);

                if (dOff == 0U && !useUnitFlag && ps.l0cBusy[kBuf]) {
                    WaitFlag<HardEvent::FIX_M>(fixEv);
                    ps.l0cBusy[kBuf] = false;
                }

                MmadParams mp{};
                mp.m = static_cast<uint16_t>(Br);
                mp.n = static_cast<uint16_t>(chunkCols);
                mp.k = static_cast<uint16_t>(kStep);
                mp.cmatrixInitVal = (dOff == 0U);
                mp.unitFlag = useUnitFlag ? (isLastD ? 3U : 2U) : 0U;
                Mmad(l0cCur, l0a, l0b, mp);
                if (Br * chunkCols < 2560U && dAlignC0 > kTileMax) {
                    PipeBarrier<PIPE_M>();
                }

                if (!qFitL0a || (ci + 1U == numChunks)) {
                    SetFlag<HardEvent::M_MTE1>(aEv);
                    ps.l0aBusy[aBuf] = true;
                }
                SetFlag<HardEvent::M_MTE1>(bEv);
                ps.l0bBusy[abBuf] = true;
                abBuf ^= 1U;
            }

            const uint64_t sChunkGmOff = static_cast<uint64_t>(slot) * sSlotElems +
                                         static_cast<uint64_t>(kCol) * Br;
            if constexpr (std::is_same_v<T, half>) {
                if (useUnitFlag) {
                    DataCopyCO12DstParams fpS{};
                    fpS.nz2ndEn = true;
                    fpS.nSize = static_cast<uint16_t>(chunkCols);
                    fpS.mSize = static_cast<uint16_t>(Br);
                    fpS.srcStride = static_cast<uint16_t>(Br);
                    fpS.dstStride = chunkCols;
                    fpS.quantPre = QuantMode_t::F322F16;
                    fpS.unitFlag = 3U;
                    DataCopy<half, float>(sWsGm[sChunkGmOff], l0cCur, fpS);
                } else {
                    FixpipeParamsV220 fpS{};
                    fpS.nSize = static_cast<uint16_t>(chunkCols);
                    fpS.mSize = static_cast<uint16_t>(Br);
                    fpS.srcStride = static_cast<uint16_t>(Br);
                    fpS.dstStride = chunkCols;
                    fpS.quantPre = QuantMode_t::F322F16;
                    fpS.unitFlag = 0U;
                    SetFlag<HardEvent::M_FIX>(fixEv);
                    WaitFlag<HardEvent::M_FIX>(fixEv);
                    Fixpipe<T, float, CFG_ROW_MAJOR>(sWsGm[sChunkGmOff], l0cCur, fpS);
                    SetFlag<HardEvent::FIX_M>(fixEv);
                    ps.l0cBusy[kBuf] = true;
                }
            } else {
                if (useUnitFlag) {
                    DataCopyCO12DstParams fpS{};
                    fpS.nz2ndEn = true;
                    fpS.nSize = static_cast<uint16_t>(chunkCols);
                    fpS.mSize = static_cast<uint16_t>(Br);
                    fpS.srcStride = static_cast<uint16_t>(Br);
                    fpS.dstStride = chunkCols;
                    fpS.quantPre = QuantMode_t::NoQuant;
                    fpS.unitFlag = 3U;
                    DataCopy<float, float>(sWsGm[sChunkGmOff], l0cCur, fpS);
                } else {
                    FixpipeParamsV220 fpS{};
                    fpS.nSize = static_cast<uint16_t>(chunkCols);
                    fpS.mSize = static_cast<uint16_t>(Br);
                    fpS.srcStride = static_cast<uint16_t>(Br);
                    fpS.dstStride = chunkCols;
                    fpS.quantPre = QuantMode_t::NoQuant;
                    fpS.unitFlag = 0U;
                    SetFlag<HardEvent::M_FIX>(fixEv);
                    WaitFlag<HardEvent::M_FIX>(fixEv);
                    Fixpipe<T, float, CFG_ROW_MAJOR>(sWsGm[sChunkGmOff], l0cCur, fpS);
                    SetFlag<HardEvent::FIX_M>(fixEv);
                    ps.l0cBusy[kBuf] = true;
                }
            }
        }

        if (kvResident && !kCached) {
            ps.lastKBh = st.keepRes ? st.bh : 0xFFFFFFFFU;
        }
        PipeBarrier<PIPE_FIX>();
        CrossCoreSetFlag<CC_MODE, PIPE_FIX>(FsFlagSReady(slot));
    }

    static __aicore__ __attribute__((always_inline)) inline void GetHalfMBmm2Range(
        uint32_t si, bool use128Pre, uint32_t preSteps, uint32_t baseBlk,
        uint32_t qStart, uint32_t actualS, uint32_t& kOffOut, uint32_t& kStepOut) {
        if (use128Pre) {
            if (si < preSteps) {
                kOffOut = si * 128U;
                kStepOut = 128U;
            } else if (si == preSteps) {
                kOffOut = qStart;
                kStepOut = 64U;
            } else {
                kOffOut = qStart + 64U;
                kStepOut = actualS - kOffOut;
            }
        } else {
            kOffOut = si * baseBlk;
            kStepOut = (actualS - kOffOut < baseBlk) ? (actualS - kOffOut) : baseBlk;
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void LoadHalfMPChunk(
        LocalTensor<T>& dstL1P, GlobalTensor<T>& pWsGm,
        uint64_t slotBase, uint32_t qStart, uint32_t qkBc,
        uint32_t kOff, uint32_t kStep, bool botOnly) {
        (void)qkBc;
        // Unified 128-col chunk-major layout (both FP16 & FP32!):
        // Pre-diag: contiguous [128, 128]; Diagonal Left-64: contiguous [128, 64]; Diagonal Right-64: contiguous [64, 64]
        if (kOff < qStart) {
            const uint32_t chunkBase = kOff & ~127U;
            const uint32_t subCol = kOff & 127U;
            LoadNd2Nz(dstL1P, pWsGm, slotBase + static_cast<uint64_t>(chunkBase) * 128U + subCol,
                      128U, kStep, 128U, 128U);
        } else if (!botOnly) {
            // Diagonal Left-64 stored contiguously as [128, 64]
            LoadNd2Nz(dstL1P, pWsGm, slotBase + static_cast<uint64_t>(qStart) * 128U,
                      128U, 64U, 64U, 128U);
        } else {
            // Diagonal Right-64 stored contiguously as [64, 64] (bottom half ONLY! dstRows=128 keeps FMATRIX_LEFT=128!)
            LoadNd2Nz(dstL1P, pWsGm, slotBase + static_cast<uint64_t>(qStart) * 128U + 128ULL * 64ULL,
                      64U, kStep, 64U, 128U);
        }
    }

    template <bool kIsCausal>
    static __aicore__ __attribute__((always_inline)) inline void ComputeBmm2Step(
        const FsStep& st, uint32_t slot, bool kvResident, bool useUnitFlag, uint32_t hasMask,
        uint32_t S, uint32_t Br, uint32_t D, uint32_t dAlignC0, uint32_t dAlign16,
        uint64_t headStride, uint32_t pSlotElems,
        GlobalTensor<T>& pWsGm, GlobalTensor<T>& vGm, GlobalTensor<T>& oGm,
        LocalTensor<T>& l1P0, LocalTensor<T>& l1P1,
        LocalTensor<T>& l1KV0, LocalTensor<T>& l1KV1,
        LocalTensor<T>& l0a0, LocalTensor<T>& l0a1,
        LocalTensor<T>& l0b0, LocalTensor<T>& l0b1,
        LocalTensor<float>& l0c0, LocalTensor<float>& l0c1,
        AicPipeState& ps) {
        const uint64_t headOff = static_cast<uint64_t>(st.bh) * headStride;
        const uint32_t qkBc = st.curQkBc;
        const uint32_t actualS = CeilAlignU(st.curEffS, 16U);
        const bool dualD = (dAlign16 > 128U);
        const bool useHalfMDiag = kIsCausal && IsHalfMDiagStep(st, S, D, Br, 1U, hasMask);
        uint8_t padList[4] = {0, 0, 0, 0};

        // Lever 5: Unified M-half-split BMM2 for FP32 (l0c0 = top 64 rows [64, D], l0c1 = bot 64 rows [64, D])
        // Keeps full kBlk=64 L1 DMA for BOTH D<=128 (#13) and D=256 (#15, sub-tiled kSub=32 in L0)!
        if constexpr (kIsCausal && !std::is_same_v<T, half>) {
            if (useHalfMDiag) {
                constexpr uint32_t kBlk = 64U;
                const uint32_t kSubMax = dualD ? 32U : 64U;
                const uint32_t numSteps = CeilDivU(actualS, kBlk);
                const uint32_t topEnd = st.qStart + 64U;
                const uint64_t slotBase = static_cast<uint64_t>(slot) * pSlotElems;
                const uint64_t oBase = headOff + static_cast<uint64_t>(st.qStart) * D;

                const uint32_t kStep0 = (actualS < kBlk) ? actualS : kBlk;
                const bool vCached = kvResident && (st.bh == ps.lastVBh);
                if (kvResident) {
                    if (!vCached) {
                        const uint32_t validV0 = (st.curEffS < kStep0) ? st.curEffS : kStep0;
                        if (ps.l1KVBusy[1]) {
                            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                            ps.l1KVBusy[1] = false;
                        }
                        LoadVRowsPadded(l1KV1, vGm, headOff, 0U, validV0, kStep0, 0U, D, D);
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                    }
                } else {
                    const uint32_t validV0 = (st.curEffS < kStep0) ? st.curEffS : kStep0;
                    if (ps.l1KVBusy[0]) {
                        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                        ps.l1KVBusy[0] = false;
                    }
                    LoadVRowsPadded(l1KV0, vGm, headOff, 0U, validV0, kStep0, 0U, D, D);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                }

                CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FsFlagPReady(slot));

                if (ps.l1PBusy[0]) {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                    ps.l1PBusy[0] = false;
                }
                LoadHalfMPChunk(l1P0, pWsGm, slotBase, st.qStart, qkBc, 0U, kStep0, false);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);

                if (!useUnitFlag) {
                    if (ps.l0cBusy[0]) {
                        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
                        ps.l0cBusy[0] = false;
                    }
                    if (ps.l0cBusy[1]) {
                        WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
                        ps.l0cBusy[1] = false;
                    }
                }

                uint32_t bBuf = 0U;
                for (uint32_t si = 0U; si < numSteps; ++si) {
                    const uint32_t kOff = si * kBlk;
                    const uint32_t kStep = (actualS - kOff < kBlk) ? (actualS - kOff) : kBlk;
                    const bool isLastS = (si + 1U == numSteps);
                    const bool botOnly = (kOff >= topEnd);
                    const bool isLastTopS = (!botOnly) && (kOff + kStep >= topEnd);
                    const uint32_t b = si & 1U;
                    const TEventID pEv = (b == 0U) ? EVENT_ID3 : EVENT_ID4;
                    const TEventID vEv = (b == 0U) ? EVENT_ID1 : EVENT_ID2;
                    LocalTensor<T>& l1PCur = (b == 0U) ? l1P0 : l1P1;

                    if (!isLastS) {
                        const uint32_t nxtOff = kOff + kBlk;
                        const uint32_t nxtStep = (actualS - nxtOff < kBlk) ? (actualS - nxtOff) : kBlk;
                        const uint32_t nxtValid = (st.curEffS - nxtOff < nxtStep) ? (st.curEffS - nxtOff) : nxtStep;
                        const uint32_t nb = b ^ 1U;
                        const TEventID nxtPEv = (nb == 0U) ? EVENT_ID3 : EVENT_ID4;
                        if (ps.l1PBusy[nb]) {
                            WaitFlag<HardEvent::MTE1_MTE2>(nxtPEv);
                            ps.l1PBusy[nb] = false;
                        }
                        LoadHalfMPChunk((nb == 0U) ? l1P0 : l1P1, pWsGm, slotBase, st.qStart, qkBc,
                                        nxtOff, nxtStep, nxtOff >= topEnd);
                        SetFlag<HardEvent::MTE2_MTE1>(nxtPEv);

                        if (!kvResident) {
                            const TEventID nxtVEv = (nb == 0U) ? EVENT_ID1 : EVENT_ID2;
                            if (ps.l1KVBusy[nb]) {
                                WaitFlag<HardEvent::MTE1_MTE2>(nxtVEv);
                                ps.l1KVBusy[nb] = false;
                            }
                            LoadVRowsPadded((nb == 0U) ? l1KV0 : l1KV1, vGm, headOff, nxtOff, nxtValid, nxtStep, 0U, D, D);
                            SetFlag<HardEvent::MTE2_MTE1>(nxtVEv);
                        } else if (!vCached) {
                            const TEventID nxtVEv = (nb == 0U) ? EVENT_ID1 : EVENT_ID2;
                            LoadVRowsPadded(l1KV1[nxtOff * dAlignC0], vGm, headOff, nxtOff, nxtValid, nxtStep, 0U, D, D);
                            SetFlag<HardEvent::MTE2_MTE1>(nxtVEv);
                        }
                    }

                    if (kStep != ps.lastRightFmat) {
                        if (ps.lastRightFmat != 0U) {
                            PipeBarrier<PIPE_ALL>();
                        }
                        SetFmatrix(1U, static_cast<uint16_t>(kStep), padList, FmatrixMode::FMATRIX_RIGHT);
                        ps.lastRightFmat = kStep;
                    }

                    WaitFlag<HardEvent::MTE2_MTE1>(pEv);
                    if (!vCached) {
                        WaitFlag<HardEvent::MTE2_MTE1>(vEv);
                    }

                    for (uint32_t kSubOff = 0U; kSubOff < kStep; kSubOff += kSubMax) {
                        const uint32_t kSub = (kStep - kSubOff < kSubMax) ? (kStep - kSubOff) : kSubMax;
                        const bool isLastKSub = (kSubOff + kSubMax >= kStep);
                        const bool isInitC = (si == 0U) && (kSubOff == 0U);
                        LocalTensor<T>& l0bCur = (bBuf == 0U) ? l0b0 : l0b1;
                        const TEventID bEv = (bBuf == 0U) ? EVENT_ID5 : EVENT_ID6;

                        if (ps.l0bBusy[bBuf]) {
                            WaitFlag<HardEvent::M_MTE1>(bEv);
                            ps.l0bBusy[bBuf] = false;
                        }
                        LoadData3DParamsV2Pro ldV;
                        ldV.channelSize = static_cast<uint16_t>(dAlign16);
                        ldV.extConfig = (static_cast<uint64_t>(kSubOff) << 48U) |
                                        (static_cast<uint64_t>(0U) << 32U) |
                                        (static_cast<uint64_t>(kSub) << 16U) |
                                        static_cast<uint64_t>(dAlign16);
                        ldV.fMatrixCtrl = true;
                        if (kvResident) {
                            LoadData<T>(l0bCur, l1KV1[kOff * dAlignC0], ldV);
                        } else {
                            LoadData<T>(l0bCur, (b == 0U) ? l1KV0 : l1KV1, ldV);
                        }
                        if (isLastKSub) {
                            if (!kvResident) {
                                SetFlag<HardEvent::MTE1_MTE2>(vEv);
                                ps.l1KVBusy[b] = true;
                            } else if (isLastS) {
                                if (ps.l1KVBusy[1]) {
                                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                                }
                                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                                ps.l1KVBusy[1] = true;
                            }
                        }

                        if (!botOnly) {
                            if (ps.l0aBusy[0]) {
                                WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
                                ps.l0aBusy[0] = false;
                            }
                            LoadData3DParamsV2Pro ldPT;
                            ldPT.channelSize = static_cast<uint16_t>(kStep);
                            ldPT.extConfig = (static_cast<uint64_t>(0U) << 48U) |
                                             (static_cast<uint64_t>(kSubOff) << 32U) |
                                             (static_cast<uint64_t>(64U) << 16U) |
                                             static_cast<uint64_t>(kSub);
                            ldPT.fMatrixCtrl = false;
                            LoadData<T>(l0a0, l1PCur, ldPT);
                            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);

                            MmadParams mpT{};
                            mpT.m = 64U;
                            mpT.n = static_cast<uint16_t>(dAlign16);
                            mpT.k = static_cast<uint16_t>(kSub);
                            mpT.cmatrixInitVal = isInitC;
                            mpT.unitFlag = useUnitFlag ? ((isLastTopS && isLastKSub) ? 3U : 2U) : 0U;
                            Mmad(l0c0, l0a0, l0bCur, mpT);
                            SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                            ps.l0aBusy[0] = true;

                            // Top 64 rows finished at k = qStart + 64 -> early Fixpipe(O_top) overlapped with bottom half!
                            if (isLastTopS && isLastKSub) {
                                if (useUnitFlag) {
                                    DataCopyCO12DstParams fpOT{};
                                    fpOT.nz2ndEn = true;
                                    fpOT.nSize = static_cast<uint16_t>(D);
                                    fpOT.mSize = 64U;
                                    fpOT.srcStride = 64U;
                                    fpOT.dstStride = D;
                                    fpOT.quantPre = QuantMode_t::NoQuant;
                                    fpOT.unitFlag = 3U;
                                    DataCopy<float, float>(oGm[oBase], l0c0, fpOT);
                                } else {
                                    FixpipeParamsV220 fpOT{};
                                    fpOT.nSize = static_cast<uint16_t>(D);
                                    fpOT.mSize = 64U;
                                    fpOT.srcStride = 64U;
                                    fpOT.dstStride = D;
                                    fpOT.quantPre = QuantMode_t::NoQuant;
                                    fpOT.unitFlag = 0U;
                                    SetFlag<HardEvent::M_FIX>(EVENT_ID0);
                                    WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
                                    Fixpipe<T, float, CFG_ROW_MAJOR>(oGm[oBase], l0c0, fpOT);
                                    SetFlag<HardEvent::FIX_M>(EVENT_ID0);
                                    ps.l0cBusy[0] = true;
                                }
                            }
                        }

                        if (ps.l0aBusy[1]) {
                            WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
                            ps.l0aBusy[1] = false;
                        }
                        LoadData3DParamsV2Pro ldPB;
                        ldPB.channelSize = static_cast<uint16_t>(kStep);
                        ldPB.extConfig = (static_cast<uint64_t>(botOnly ? 0U : 64U) << 48U) |
                                         (static_cast<uint64_t>(kSubOff) << 32U) |
                                         (static_cast<uint64_t>(64U) << 16U) |
                                         static_cast<uint64_t>(kSub);
                        ldPB.fMatrixCtrl = false;
                        LoadData<T>(l0a1, l1PCur, ldPB);
                        if (isLastKSub) {
                            SetFlag<HardEvent::MTE1_MTE2>(pEv);
                            ps.l1PBusy[b] = true;
                        }

                        SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
                        WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);

                        MmadParams mpB{};
                        mpB.m = 64U;
                        mpB.n = static_cast<uint16_t>(dAlign16);
                        mpB.k = static_cast<uint16_t>(kSub);
                        mpB.cmatrixInitVal = isInitC;
                        mpB.unitFlag = useUnitFlag ? ((isLastS && isLastKSub) ? 3U : 2U) : 0U;
                        Mmad(l0c1, l0a1, l0bCur, mpB);
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
                        ps.l0aBusy[1] = true;
                        SetFlag<HardEvent::M_MTE1>(bEv);
                        ps.l0bBusy[bBuf] = true;
                        bBuf ^= 1U;
                    }
                }

                if (kvResident && !vCached) {
                    ps.lastVBh = st.keepRes ? st.bh : 0xFFFFFFFFU;
                }
                // Direct Fixpipe for bottom rows [64..curBr)
                const uint32_t botRows = st.curBr - 64U;
                const uint64_t oBotBase = oBase + 64ULL * D;
                if (useUnitFlag) {
                    DataCopyCO12DstParams fpOB{};
                    fpOB.nz2ndEn = true;
                    fpOB.nSize = static_cast<uint16_t>(D);
                    fpOB.mSize = static_cast<uint16_t>(botRows);
                    fpOB.srcStride = 64U;
                    fpOB.dstStride = D;
                    fpOB.quantPre = QuantMode_t::NoQuant;
                    fpOB.unitFlag = 3U;
                    DataCopy<float, float>(oGm[oBotBase], l0c1, fpOB);
                } else {
                    FixpipeParamsV220 fpOB{};
                    fpOB.nSize = static_cast<uint16_t>(D);
                    fpOB.mSize = static_cast<uint16_t>(botRows);
                    fpOB.srcStride = 64U;
                    fpOB.dstStride = D;
                    fpOB.quantPre = QuantMode_t::NoQuant;
                    fpOB.unitFlag = 0U;
                    SetFlag<HardEvent::M_FIX>(EVENT_ID1);
                    WaitFlag<HardEvent::M_FIX>(EVENT_ID1);
                    Fixpipe<T, float, CFG_ROW_MAJOR>(oGm[oBotBase], l0c1, fpOB);
                    SetFlag<HardEvent::FIX_M>(EVENT_ID1);
                    ps.l0cBusy[1] = true;
                }
                return;
            }
        }

        constexpr uint32_t kBlk = std::is_same_v<T, half> ? 128U : 64U;
        const uint32_t numSteps = CeilDivU(actualS, kBlk);
        const uint32_t dRight = dualD ? (D - 128U) : 0U;
        const uint32_t dRightAlign = dualD ? (dAlign16 - 128U) : 0U;

        const bool vCached = kvResident && (st.bh == ps.lastVBh);
        // Pre-issue V chunk 0 BEFORE CrossCoreWaitFlag(PReady) -> overlaps V GM fetch with AIV Softmax!
        if (kvResident) {
            if (!vCached) {
                const uint32_t kStep0 = (actualS < kBlk) ? actualS : kBlk;
                const uint32_t validV0 = (st.curEffS < kStep0) ? st.curEffS : kStep0;
                if (ps.l1KVBusy[1]) {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                    ps.l1KVBusy[1] = false;
                }
                LoadVRowsPadded(l1KV1, vGm, headOff, 0U, validV0, kStep0, 0U, D, D);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
            }
        } else {
            const uint32_t kStep0 = (actualS < kBlk) ? actualS : kBlk;
            const uint32_t validV0 = (st.curEffS < kStep0) ? st.curEffS : kStep0;
            if (ps.l1KVBusy[0]) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                ps.l1KVBusy[0] = false;
            }
            LoadVRowsPadded(l1KV0, vGm, headOff, 0U, validV0, kStep0, 0U, D, D);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
        }

        // Wait until AIV finished writing normalized P[slot]
        CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FsFlagPReady(slot));

        // Issue step 0 P load into l1P0 (128-col chunk-major contiguous for both FP16 & FP32!)
        {
            const uint32_t kStep0 = (actualS < kBlk) ? actualS : kBlk;
            if (ps.l1PBusy[0]) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
                ps.l1PBusy[0] = false;
            }
            const uint32_t chunkCols0 = (qkBc < 128U) ? qkBc : 128U;
            LoadNd2Nz(l1P0, pWsGm, static_cast<uint64_t>(slot) * pSlotElems, Br, kStep0, chunkCols0, Br);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
        }

        if (!useUnitFlag) {
            if (ps.l0cBusy[0]) {
                WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
                ps.l0cBusy[0] = false;
            }
            if (dualD && ps.l0cBusy[1]) {
                WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
                ps.l0cBusy[1] = false;
            }
        }

        for (uint32_t si = 0U; si < numSteps; ++si) {
            const uint32_t kOff = si * kBlk;
            const uint32_t kStep = (actualS - kOff < kBlk) ? (actualS - kOff) : kBlk;
            const bool isLastS = (si + 1U == numSteps);
            const uint32_t b = si & 1U;
            const TEventID pEv = (b == 0U) ? EVENT_ID3 : EVENT_ID4;
            const TEventID vEv = (b == 0U) ? EVENT_ID1 : EVENT_ID2;
            LocalTensor<T>& l1PCur = (b == 0U) ? l1P0 : l1P1;

            // Async prefetch next P (& streaming V) chunk into opposite L1 slot
            if (!isLastS) {
                const uint32_t nxtOff = kOff + kBlk;
                const uint32_t nxtStep = (actualS - nxtOff < kBlk) ? (actualS - nxtOff) : kBlk;
                const uint32_t nxtValid = (st.curEffS - nxtOff < nxtStep) ? (st.curEffS - nxtOff) : nxtStep;
                const uint32_t nb = b ^ 1U;
                const TEventID nxtPEv = (nb == 0U) ? EVENT_ID3 : EVENT_ID4;
                if (ps.l1PBusy[nb]) {
                    WaitFlag<HardEvent::MTE1_MTE2>(nxtPEv);
                    ps.l1PBusy[nb] = false;
                }
                const uint32_t nxtChunkBase = nxtOff & ~127U;
                const uint32_t nxtChunkCols = (qkBc - nxtChunkBase < 128U) ? (qkBc - nxtChunkBase) : 128U;
                const uint32_t nxtSubCol = nxtOff & 127U;
                LoadNd2Nz((nb == 0U) ? l1P0 : l1P1, pWsGm,
                          static_cast<uint64_t>(slot) * pSlotElems +
                          static_cast<uint64_t>(nxtChunkBase) * Br + nxtSubCol,
                          Br, nxtStep, nxtChunkCols, Br);
                SetFlag<HardEvent::MTE2_MTE1>(nxtPEv);

                if (!kvResident) {
                    const TEventID nxtVEv = (nb == 0U) ? EVENT_ID1 : EVENT_ID2;
                    if (ps.l1KVBusy[nb]) {
                        WaitFlag<HardEvent::MTE1_MTE2>(nxtVEv);
                        ps.l1KVBusy[nb] = false;
                    }
                    LocalTensor<T>& l1VNxt = (nb == 0U) ? l1KV0 : l1KV1;
                    LoadVRowsPadded(l1VNxt, vGm, headOff, nxtOff, nxtValid, nxtStep, 0U, D, D);
                    SetFlag<HardEvent::MTE2_MTE1>(nxtVEv);
                } else if (!vCached) {
                    const TEventID nxtVEv = (nb == 0U) ? EVENT_ID1 : EVENT_ID2;
                    LoadVRowsPadded(l1KV1[nxtOff * dAlignC0], vGm, headOff, nxtOff, nxtValid, nxtStep, 0U, D, D);
                    SetFlag<HardEvent::MTE2_MTE1>(nxtVEv);
                }
            }

            if (kStep != ps.lastRightFmat) {
                if (ps.lastRightFmat != 0U) {
                    PipeBarrier<PIPE_ALL>();
                }
                SetFmatrix(1U, static_cast<uint16_t>(kStep), padList, FmatrixMode::FMATRIX_RIGHT);
                ps.lastRightFmat = kStep;
            }

            WaitFlag<HardEvent::MTE2_MTE1>(pEv);
            if (!vCached) {
                WaitFlag<HardEvent::MTE2_MTE1>(vEv);
            }

            if (!dualD) {
                LocalTensor<T>& l0a = (b == 0U) ? l0a0 : l0a1;
                LocalTensor<T>& l0b = (b == 0U) ? l0b0 : l0b1;
                const TEventID aEv = (b == 0U) ? EVENT_ID0 : EVENT_ID1;
                const TEventID bEv = (b == 0U) ? EVENT_ID5 : EVENT_ID6;
                const TEventID mEv = (b == 0U) ? EVENT_ID0 : EVENT_ID1;
                if (ps.l0aBusy[b]) {
                    WaitFlag<HardEvent::M_MTE1>(aEv);
                    ps.l0aBusy[b] = false;
                }
                if (ps.l0bBusy[b]) {
                    WaitFlag<HardEvent::M_MTE1>(bEv);
                    ps.l0bBusy[b] = false;
                }

                LoadData3DParamsV2Pro ldP;
                ldP.channelSize = static_cast<uint16_t>(kStep);
                ldP.extConfig = (static_cast<uint64_t>(0U) << 48U) |
                                (static_cast<uint64_t>(0U) << 32U) |
                                (static_cast<uint64_t>(Br) << 16U) |
                                static_cast<uint64_t>(kStep);
                ldP.fMatrixCtrl = false;
                LoadData<T>(l0a, l1PCur, ldP);

                LoadData3DParamsV2Pro ldV;
                ldV.channelSize = static_cast<uint16_t>(dAlign16);
                ldV.extConfig = (static_cast<uint64_t>(0U) << 48U) |
                                (static_cast<uint64_t>(0U) << 32U) |
                                (static_cast<uint64_t>(kStep) << 16U) |
                                static_cast<uint64_t>(dAlign16);
                ldV.fMatrixCtrl = true;
                if (kvResident) {
                    LoadData<T>(l0b, l1KV1[kOff * dAlignC0], ldV);
                } else {
                    LoadData<T>(l0b, (b == 0U) ? l1KV0 : l1KV1, ldV);
                }

                SetFlag<HardEvent::MTE1_MTE2>(pEv);
                ps.l1PBusy[b] = true;
                if (!kvResident) {
                    SetFlag<HardEvent::MTE1_MTE2>(vEv);
                    ps.l1KVBusy[b] = true;
                } else if (isLastS) {
                    if (ps.l1KVBusy[1]) {
                        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                    }
                    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                    ps.l1KVBusy[1] = true;
                }

                SetFlag<HardEvent::MTE1_M>(mEv);
                WaitFlag<HardEvent::MTE1_M>(mEv);

                MmadParams mp{};
                mp.m = static_cast<uint16_t>(Br);
                mp.n = static_cast<uint16_t>(dAlign16);
                mp.k = static_cast<uint16_t>(kStep);
                mp.cmatrixInitVal = (si == 0U);
                mp.unitFlag = useUnitFlag ? (isLastS ? 3U : 2U) : 0U;
                Mmad(l0c0, l0a, l0b, mp);
                if (Br * dAlign16 < 2560U && numSteps > 1U) {
                    PipeBarrier<PIPE_M>();
                }
                SetFlag<HardEvent::M_MTE1>(aEv);
                SetFlag<HardEvent::M_MTE1>(bEv);
                ps.l0aBusy[b] = true;
                ps.l0bBusy[b] = true;
            } else {
                // Dual-L0C full D <= 256 (streaming only): reuse l0a[b] across l0b0 (Left 128) & l0b1 (Right D-128)
                LocalTensor<T>& l0a = (b == 0U) ? l0a0 : l0a1;
                LocalTensor<T>& l1VCur = (b == 0U) ? l1KV0 : l1KV1;
                const TEventID aEv = (b == 0U) ? EVENT_ID0 : EVENT_ID1;
                if (ps.l0aBusy[b]) {
                    WaitFlag<HardEvent::M_MTE1>(aEv);
                    ps.l0aBusy[b] = false;
                }
                if (ps.l0bBusy[0]) {
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
                    ps.l0bBusy[0] = false;
                }

                LoadData3DParamsV2Pro ldP;
                ldP.channelSize = static_cast<uint16_t>(kStep);
                ldP.extConfig = (static_cast<uint64_t>(0U) << 48U) |
                                (static_cast<uint64_t>(0U) << 32U) |
                                (static_cast<uint64_t>(Br) << 16U) |
                                static_cast<uint64_t>(kStep);
                ldP.fMatrixCtrl = false;
                LoadData<T>(l0a, l1PCur, ldP);
                SetFlag<HardEvent::MTE1_MTE2>(pEv);
                ps.l1PBusy[b] = true;

                LoadData3DParamsV2Pro ldVL;
                ldVL.channelSize = 128U;
                ldVL.extConfig = (static_cast<uint64_t>(0U) << 48U) |
                                 (static_cast<uint64_t>(0U) << 32U) |
                                 (static_cast<uint64_t>(kStep) << 16U) |
                                 128ULL;
                ldVL.fMatrixCtrl = true;
                LoadData<T>(l0b0, l1VCur, ldVL);

                SetFlag<HardEvent::MTE1_M>(EVENT_ID5);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID5);

                MmadParams mpL{};
                mpL.m = static_cast<uint16_t>(Br);
                mpL.n = 128U;
                mpL.k = static_cast<uint16_t>(kStep);
                mpL.cmatrixInitVal = (si == 0U);
                mpL.unitFlag = useUnitFlag ? (isLastS ? 3U : 2U) : 0U;
                Mmad(l0c0, l0a, l0b0, mpL);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
                ps.l0bBusy[0] = true;

                // On final S-step, immediately issue Fixpipe(O_left) so it drains in parallel with Mmad(l0c1)!
                if (isLastS) {
                    const uint64_t oBaseEarly = headOff + static_cast<uint64_t>(st.qStart) * D;
                    if constexpr (std::is_same_v<T, half>) {
                        if (useUnitFlag) {
                            DataCopyCO12DstParams fpOL{};
                            fpOL.nz2ndEn = true;
                            fpOL.nSize = 128U;
                            fpOL.mSize = static_cast<uint16_t>(st.curBr);
                            fpOL.srcStride = static_cast<uint16_t>(Br);
                            fpOL.dstStride = D;
                            fpOL.quantPre = QuantMode_t::F322F16;
                            fpOL.unitFlag = 3U;
                            DataCopy<half, float>(oGm[oBaseEarly], l0c0, fpOL);
                        } else {
                            FixpipeParamsV220 fpOL{};
                            fpOL.nSize = 128U;
                            fpOL.mSize = static_cast<uint16_t>(st.curBr);
                            fpOL.srcStride = static_cast<uint16_t>(Br);
                            fpOL.dstStride = D;
                            fpOL.quantPre = QuantMode_t::F322F16;
                            fpOL.unitFlag = 0U;
                            SetFlag<HardEvent::M_FIX>(EVENT_ID0);
                            WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
                            Fixpipe<T, float, CFG_ROW_MAJOR>(oGm[oBaseEarly], l0c0, fpOL);
                            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
                            ps.l0cBusy[0] = true;
                        }
                    } else {
                        if (useUnitFlag) {
                            DataCopyCO12DstParams fpOL{};
                            fpOL.nz2ndEn = true;
                            fpOL.nSize = 128U;
                            fpOL.mSize = static_cast<uint16_t>(st.curBr);
                            fpOL.srcStride = static_cast<uint16_t>(Br);
                            fpOL.dstStride = D;
                            fpOL.quantPre = QuantMode_t::NoQuant;
                            fpOL.unitFlag = 3U;
                            DataCopy<float, float>(oGm[oBaseEarly], l0c0, fpOL);
                        } else {
                            FixpipeParamsV220 fpOL{};
                            fpOL.nSize = 128U;
                            fpOL.mSize = static_cast<uint16_t>(st.curBr);
                            fpOL.srcStride = static_cast<uint16_t>(Br);
                            fpOL.dstStride = D;
                            fpOL.quantPre = QuantMode_t::NoQuant;
                            fpOL.unitFlag = 0U;
                            SetFlag<HardEvent::M_FIX>(EVENT_ID0);
                            WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
                            Fixpipe<T, float, CFG_ROW_MAJOR>(oGm[oBaseEarly], l0c0, fpOL);
                            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
                            ps.l0cBusy[0] = true;
                        }
                    }
                }

                // Overlap LoadData(l0b1) with Mmad(l0c0)
                if (ps.l0bBusy[1]) {
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
                    ps.l0bBusy[1] = false;
                }
                LoadData3DParamsV2Pro ldVR;
                ldVR.channelSize = static_cast<uint16_t>(dRightAlign);
                ldVR.extConfig = (static_cast<uint64_t>(0U) << 48U) |
                                 (static_cast<uint64_t>(0U) << 32U) |
                                 (static_cast<uint64_t>(kStep) << 16U) |
                                 static_cast<uint64_t>(dRightAlign);
                ldVR.fMatrixCtrl = true;
                LoadData<T>(l0b1, l1VCur[kStep * 128U], ldVR);
                SetFlag<HardEvent::MTE1_MTE2>(vEv);
                ps.l1KVBusy[b] = true;

                SetFlag<HardEvent::MTE1_M>(EVENT_ID6);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID6);

                MmadParams mpR{};
                mpR.m = static_cast<uint16_t>(Br);
                mpR.n = static_cast<uint16_t>(dRightAlign);
                mpR.k = static_cast<uint16_t>(kStep);
                mpR.cmatrixInitVal = (si == 0U);
                mpR.unitFlag = useUnitFlag ? (isLastS ? 3U : 2U) : 0U;
                Mmad(l0c1, l0a, l0b1, mpR);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
                ps.l0bBusy[1] = true;
                SetFlag<HardEvent::M_MTE1>(aEv);
                ps.l0aBusy[b] = true;
            }
        }

        if (kvResident && !vCached) {
            ps.lastVBh = st.keepRes ? st.bh : 0xFFFFFFFFU;
        }
        // Direct Fixpipe straight to final oGm (dualD O_left was already issued on final S-step!)
        const uint64_t oBase = headOff + static_cast<uint64_t>(st.qStart) * D;
        if constexpr (std::is_same_v<T, half>) {
            if (useUnitFlag) {
                if (!dualD) {
                    DataCopyCO12DstParams fpO{};
                    fpO.nz2ndEn = true;
                    fpO.nSize = static_cast<uint16_t>(D);
                    fpO.mSize = static_cast<uint16_t>(st.curBr);
                    fpO.srcStride = static_cast<uint16_t>(Br);
                    fpO.dstStride = D;
                    fpO.quantPre = QuantMode_t::F322F16;
                    fpO.unitFlag = 3U;
                    DataCopy<half, float>(oGm[oBase], l0c0, fpO);
                } else {
                    DataCopyCO12DstParams fpOR{};
                    fpOR.nz2ndEn = true;
                    fpOR.nSize = static_cast<uint16_t>(dRight);
                    fpOR.mSize = static_cast<uint16_t>(st.curBr);
                    fpOR.srcStride = static_cast<uint16_t>(Br);
                    fpOR.dstStride = D;
                    fpOR.quantPre = QuantMode_t::F322F16;
                    fpOR.unitFlag = 3U;
                    DataCopy<half, float>(oGm[oBase + 128U], l0c1, fpOR);
                }
            } else if (!dualD) {
                FixpipeParamsV220 fpO{};
                fpO.nSize = static_cast<uint16_t>(D);
                fpO.mSize = static_cast<uint16_t>(st.curBr);
                fpO.srcStride = static_cast<uint16_t>(Br);
                fpO.dstStride = D;
                fpO.quantPre = QuantMode_t::F322F16;
                fpO.unitFlag = 0U;
                SetFlag<HardEvent::M_FIX>(EVENT_ID0);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
                Fixpipe<T, float, CFG_ROW_MAJOR>(oGm[oBase], l0c0, fpO);
                SetFlag<HardEvent::FIX_M>(EVENT_ID0);
                ps.l0cBusy[0] = true;
            } else {
                FixpipeParamsV220 fpOR{};
                fpOR.nSize = static_cast<uint16_t>(dRight);
                fpOR.mSize = static_cast<uint16_t>(st.curBr);
                fpOR.srcStride = static_cast<uint16_t>(Br);
                fpOR.dstStride = D;
                fpOR.quantPre = QuantMode_t::F322F16;
                fpOR.unitFlag = 0U;
                SetFlag<HardEvent::M_FIX>(EVENT_ID1);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID1);
                Fixpipe<T, float, CFG_ROW_MAJOR>(oGm[oBase + 128U], l0c1, fpOR);
                SetFlag<HardEvent::FIX_M>(EVENT_ID1);
                ps.l0cBusy[1] = true;
            }
        } else if (!dualD) {
            if (useUnitFlag) {
                DataCopyCO12DstParams fpO{};
                fpO.nz2ndEn = true;
                fpO.nSize = static_cast<uint16_t>(D);
                fpO.mSize = static_cast<uint16_t>(st.curBr);
                fpO.srcStride = static_cast<uint16_t>(Br);
                fpO.dstStride = D;
                fpO.quantPre = QuantMode_t::NoQuant;
                fpO.unitFlag = 3U;
                DataCopy<float, float>(oGm[oBase], l0c0, fpO);
            } else {
                FixpipeParamsV220 fpO{};
                fpO.nSize = static_cast<uint16_t>(D);
                fpO.mSize = static_cast<uint16_t>(st.curBr);
                fpO.srcStride = static_cast<uint16_t>(Br);
                fpO.dstStride = D;
                fpO.quantPre = QuantMode_t::NoQuant;
                fpO.unitFlag = 0U;
                SetFlag<HardEvent::M_FIX>(EVENT_ID0);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
                Fixpipe<T, float, CFG_ROW_MAJOR>(oGm[oBase], l0c0, fpO);
                SetFlag<HardEvent::FIX_M>(EVENT_ID0);
                ps.l0cBusy[0] = true;
            }
        } else {
            if (useUnitFlag) {
                DataCopyCO12DstParams fpOR{};
                fpOR.nz2ndEn = true;
                fpOR.nSize = static_cast<uint16_t>(dRight);
                fpOR.mSize = static_cast<uint16_t>(st.curBr);
                fpOR.srcStride = static_cast<uint16_t>(Br);
                fpOR.dstStride = D;
                fpOR.quantPre = QuantMode_t::NoQuant;
                fpOR.unitFlag = 3U;
                DataCopy<float, float>(oGm[oBase + 128U], l0c1, fpOR);
            } else {
                FixpipeParamsV220 fpOR{};
                fpOR.nSize = static_cast<uint16_t>(dRight);
                fpOR.mSize = static_cast<uint16_t>(st.curBr);
                fpOR.srcStride = static_cast<uint16_t>(Br);
                fpOR.dstStride = D;
                fpOR.quantPre = QuantMode_t::NoQuant;
                fpOR.unitFlag = 0U;
                SetFlag<HardEvent::M_FIX>(EVENT_ID1);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID1);
                Fixpipe<T, float, CFG_ROW_MAJOR>(oGm[oBase + 128U], l0c1, fpOR);
                SetFlag<HardEvent::FIX_M>(EVENT_ID1);
                ps.l0cBusy[1] = true;
            }
        }
    }

    template <bool kHasMask, bool kIsCausal, bool kSingleStep>
    static __aicore__ __attribute__((noinline, aligned(128))) void RunAicCore(
        GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr,
        GM_ADDR outAddr, GM_ADDR wsAddr, const FlashAttentionTilingData* td) {
        const uint32_t coreIdx = static_cast<uint32_t>(get_block_idx());
        const uint32_t usedCores = td->usedCores;
        if (coreIdx >= usedCores) {
            return;
        }

        if constexpr (!std::is_same_v<T, half>) {
            SetHF32Mode(false);
            SetHF32TransMode(false);
        }

        const uint32_t B = td->B;
        const uint32_t N = td->N;
        const uint32_t S = td->S;
        const uint32_t D = td->D;
        const uint32_t Br = td->Br;
        const uint32_t dAlignC0 = td->dAlignC0;
        const uint32_t dAlign16 = td->dAlign16;
        const uint32_t numQBlocks = td->numQBlocks;
        const uint32_t totalTasks = td->totalTasks;
        constexpr uint32_t isCausal = kIsCausal ? 1U : 0U;
        const uint32_t hasMaskRt = kSingleStep ? td->hasMask : (kHasMask ? 1U : 0U);
        const uint32_t numHeads = B * N;
        const uint64_t headStride = static_cast<uint64_t>(S) * static_cast<uint64_t>(D);
        const bool kvResident = kSingleStep ? false : IsKvResident(S, Br, dAlignC0, dAlign16, isCausal, numQBlocks, numHeads, usedCores);
        const bool l2GroupCausal = (kSingleStep || !kIsCausal || kvResident) ? false : ShouldGroupCausalHeads(isCausal, numQBlocks, numHeads, usedCores, S, D);
        const bool canDoubleQ = kSingleStep ? false : ((Br * dAlignC0 * ELEM_BYTES) <= 65536U);
        const bool useUnitFlag = ((S % Br) == 0U) && ((D & 15U) == 0U);

        FsStep cur = LoadStep(0U, coreIdx, usedCores, totalTasks, numQBlocks, numHeads,
                              S, Br, isCausal, hasMaskRt, l2GroupCausal, kvResident);
        if (!cur.valid) {
            return;
        }

        GlobalTensor<T> qGm, kGm, vGm, oGm;
        qGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qAddr));
        kGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(kAddr));
        vGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(vAddr));
        oGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(outAddr));

        if constexpr (!kSingleStep) {
            // Keep oGm (>=70 MiB) and qGm (>=84 MiB) L2 bypass verified on #13/#15 (removing either regresses +5..19 us!).
            const uint64_t ioBytes = 4ULL * static_cast<uint64_t>(numHeads) * headStride * ELEM_BYTES +
                                     (kHasMask ? (static_cast<uint64_t>(B) * S * S * ELEM_BYTES) : 0ULL);
            const uint64_t totalWsBytes = static_cast<uint64_t>(usedCores) * static_cast<uint64_t>(td->perCoreWsBytes);
            const uint64_t workBytes = ioBytes + totalWsBytes;
            if (workBytes >= (70ULL << 20)) {
                oGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            if (workBytes >= (84ULL << 20)) {
                qGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
        }

        const uint64_t wsBase = static_cast<uint64_t>(coreIdx) * td->perCoreWsBytes;
        const uint32_t sSlotBytes = td->sSlotBytes;
        const uint32_t sSlotElems = sSlotBytes / ELEM_BYTES;
        const uint32_t pSlotElems = sSlotElems;
        GlobalTensor<T> sWsGm;
        GlobalTensor<T> pWsGm;
        sWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(wsAddr + wsBase));
        pWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(wsAddr + wsBase));

        // AIC L1 (512 KiB): compact [0..64K] Q0/Q1 + [64K..128K] P0/P1 + [128K..512K] 2x192K KV0/KV1 when qTile<=32K (#10!);
        // else [0..128K] Q0/Q1 + [128K..256K] P0/P1 + [256K..512K] 2x128K KV0/KV1
        const bool compactQpL1 = (!kSingleStep) && ((Br * dAlignC0 * ELEM_BYTES) <= 32768U);
        const uint32_t qSlotBytes  = compactQpL1 ? 32768U : (canDoubleQ ? 65536U : 131072U);
        const uint32_t pBaseBytes  = compactQpL1 ? 65536U : 131072U;
        const uint32_t pSlotL1Bytes = compactQpL1 ? 32768U : 65536U;
        const uint32_t kvBaseBytes = compactQpL1 ? 131072U : 262144U;
        const uint32_t kvSlotBytes = compactQpL1 ? 196608U : 131072U;
        LocalTensor<T> l1Q0(TPosition::A1, 0U, qSlotBytes / ELEM_BYTES);
        LocalTensor<T> l1Q1(TPosition::A1, canDoubleQ ? qSlotBytes : 0U, qSlotBytes / ELEM_BYTES);
        LocalTensor<T> l1P0(TPosition::A1, pBaseBytes, pSlotL1Bytes / ELEM_BYTES);
        LocalTensor<T> l1P1(TPosition::A1, pBaseBytes + pSlotL1Bytes, pSlotL1Bytes / ELEM_BYTES);
        LocalTensor<T> l1KV0(TPosition::B1, kvBaseBytes, kvSlotBytes / ELEM_BYTES);
        LocalTensor<T> l1KV1(TPosition::B1, kvBaseBytes + kvSlotBytes, kvSlotBytes / ELEM_BYTES);

        LocalTensor<T> l0a0(TPosition::A2, 0U, 32768U / ELEM_BYTES);
        LocalTensor<T> l0a1(TPosition::A2, 32768U, 32768U / ELEM_BYTES);
        LocalTensor<T> l0b0(TPosition::B2, 0U, 32768U / ELEM_BYTES);
        LocalTensor<T> l0b1(TPosition::B2, 32768U, 32768U / ELEM_BYTES);
        LocalTensor<float> l0c0(TPosition::CO1, 0U, 16384U);
        LocalTensor<float> l0c1(TPosition::CO1, 65536U, 16384U);

        AicPipeState ps{};
        // Issue Step 0 Q DMA early so SetFmatrix overlaps 100% with first GM read!
        PrefetchQ(cur, 0U, Br, D, headStride, qGm, l1Q0, l1Q1, ps);
        uint8_t padList[4] = {0, 0, 0, 0};
        SetFmatrix(1U, static_cast<uint16_t>(Br), padList, FmatrixMode::FMATRIX_LEFT);

        if constexpr (kSingleStep) {
            ComputeBmm1Step<kIsCausal>(cur, 0U, 0U, true, false, kvResident, true, useUnitFlag, hasMaskRt,
                            S, Br, D, dAlignC0, headStride, sSlotElems,
                            qGm, kGm, vGm, sWsGm, l1Q0, l1Q1, l1KV0, l1KV1,
                            l0a0, l0a1, l0b0, l0b1, l0c0, l0c1, ps);
            ComputeBmm2Step<kIsCausal>(cur, 0U, kvResident, useUnitFlag, hasMaskRt,
                            S, Br, D, dAlignC0, dAlign16, headStride, pSlotElems,
                            pWsGm, vGm, oGm, l1P0, l1P1, l1KV0, l1KV1,
                            l0a0, l0a1, l0b0, l0b1, l0c0, l0c1, ps);
        } else {
            // Unified single-inline-site pipeline loop (keeps RunAicCore well below 16 KiB AIC I-cache!):
            // stepIdx=0: BMM1(0) [+ preload V(0)]
            // stepIdx=1..K-1: BMM1(stepIdx) + PrefetchQ(stepIdx+1) + BMM2(stepIdx-1)
            // stepIdx=K (!cur.valid): BMM2(K-1) + break
            FsStep prev{};
            bool curQPrefetched = true;
            uint32_t stepIdx = 0U;
            while (true) {
                const uint32_t curSlot = stepIdx & 1U;
                const uint32_t prevSlot = curSlot ^ 1U;
                const uint32_t curQBuf = canDoubleQ ? (stepIdx & 1U) : 0U;

                if (cur.valid) {
                    ComputeBmm1Step<kIsCausal>(cur, curSlot, curQBuf, curQPrefetched, stepIdx >= 2U, kvResident,
                                    stepIdx == 0U, useUnitFlag, hasMaskRt,
                                    S, Br, D, dAlignC0, headStride, sSlotElems,
                                    qGm, kGm, vGm, sWsGm, l1Q0, l1Q1, l1KV0, l1KV1,
                                    l0a0, l0a1, l0b0, l0b1, l0c0, l0c1, ps);
                }

                FsStep nxt{};
                curQPrefetched = false;
                if (cur.valid) {
                    nxt = LoadStep(cur.round + 1U, coreIdx, usedCores, totalTasks, numQBlocks, numHeads,
                                   S, Br, isCausal, hasMaskRt, l2GroupCausal, kvResident);
                    if ((stepIdx > 0U || canDoubleQ) && nxt.valid) {
                        const uint32_t nxtQBuf = canDoubleQ ? ((stepIdx + 1U) & 1U) : 0U;
                        PrefetchQ(nxt, nxtQBuf, Br, D, headStride, qGm, l1Q0, l1Q1, ps);
                        curQPrefetched = true;
                    }
                }

                if (stepIdx > 0U) {
                    ComputeBmm2Step<kIsCausal>(prev, prevSlot, kvResident, useUnitFlag, hasMaskRt,
                                    S, Br, D, dAlignC0, dAlign16, headStride, pSlotElems,
                                    pWsGm, vGm, oGm, l1P0, l1P1, l1KV0, l1KV1,
                                    l0a0, l0a1, l0b0, l0b1, l0c0, l0c1, ps);
                }

                if (!cur.valid) {
                    break;
                }
                prev = cur;
                cur = nxt;
                ++stepIdx;
            }
        }

        // Drain all outstanding pipe flags cleanly
        if (ps.l0aBusy[0]) WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        if (ps.l0aBusy[1]) WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
        if (ps.l0bBusy[0]) WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
        if (ps.l0bBusy[1]) WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
        if (ps.l1QBusy[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        if (ps.l1QBusy[1]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
        if (ps.l1KVBusy[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        if (ps.l1KVBusy[1]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        if (ps.l1PBusy[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        if (ps.l1PBusy[1]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
        if (ps.l0cBusy[0]) WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        if (ps.l0cBusy[1]) WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        PipeBarrier<PIPE_FIX>();
    }

    // ========================================================================
    // H4a: Dual-Q Pair K/V-Reuse AIC Engine (FP16 FullS, 4-slot sWsGm==pWsGm)
    // Pairs consecutive (qb0, qb1) of same head in 512 KiB L1:
    // - BMM1: Q0+Q1 in L1, stream K 1x/pair (reuses L0B across Q0 & Q1!)
    // - BMM2: D<=128 streams V 1x/pair; D>128 keeps P0+P1 in L1 and streams V 1x/pair across dHalf=0,1!
    // ========================================================================
    static __aicore__ __attribute__((always_inline)) inline void FixpipeSChunkFp16(
        GlobalTensor<T>& sWsGm, LocalTensor<float>& l0cSrc, uint64_t gmOff,
        uint32_t Br, uint32_t chunkCols, bool useUnitFlag, TEventID fixEv, uint32_t cBuf, AicPipeState& ps) {
        if constexpr (std::is_same_v<T, half>) {
            if (useUnitFlag) {
                DataCopyCO12DstParams fpS{};
                fpS.nz2ndEn = true;
                fpS.nSize = static_cast<uint16_t>(chunkCols);
                fpS.mSize = static_cast<uint16_t>(Br);
                fpS.srcStride = static_cast<uint16_t>(Br);
                fpS.dstStride = chunkCols;
                fpS.quantPre = QuantMode_t::F322F16;
                fpS.unitFlag = 3U;
                DataCopy<half, float>(sWsGm[gmOff], l0cSrc, fpS);
            } else {
                FixpipeParamsV220 fpS{};
                fpS.nSize = static_cast<uint16_t>(chunkCols);
                fpS.mSize = static_cast<uint16_t>(Br);
                fpS.srcStride = static_cast<uint16_t>(Br);
                fpS.dstStride = chunkCols;
                fpS.quantPre = QuantMode_t::F322F16;
                fpS.unitFlag = 0U;
                SetFlag<HardEvent::M_FIX>(fixEv);
                WaitFlag<HardEvent::M_FIX>(fixEv);
                Fixpipe<T, float, CFG_ROW_MAJOR>(sWsGm[gmOff], l0cSrc, fpS);
                SetFlag<HardEvent::FIX_M>(fixEv);
                ps.l0cBusy[cBuf] = true;
            }
        }
    }

    static __aicore__ __attribute__((always_inline)) inline void FixpipeOBlockFp16(
        GlobalTensor<T>& oGm, LocalTensor<float>& l0cSrc, uint64_t oBase,
        uint32_t curBr, uint32_t Br, uint32_t dCols, uint32_t D,
        bool useUnitFlag, TEventID fixEv, uint32_t cBuf, AicPipeState& ps) {
        if constexpr (std::is_same_v<T, half>) {
            if (useUnitFlag) {
                DataCopyCO12DstParams fpO{};
                fpO.nz2ndEn = true;
                fpO.nSize = static_cast<uint16_t>(dCols);
                fpO.mSize = static_cast<uint16_t>(curBr);
                fpO.srcStride = static_cast<uint16_t>(Br);
                fpO.dstStride = D;
                fpO.quantPre = QuantMode_t::F322F16;
                fpO.unitFlag = 3U;
                DataCopy<half, float>(oGm[oBase], l0cSrc, fpO);
            } else {
                FixpipeParamsV220 fpO{};
                fpO.nSize = static_cast<uint16_t>(dCols);
                fpO.mSize = static_cast<uint16_t>(curBr);
                fpO.srcStride = static_cast<uint16_t>(Br);
                fpO.dstStride = D;
                fpO.quantPre = QuantMode_t::F322F16;
                fpO.unitFlag = 0U;
                SetFlag<HardEvent::M_FIX>(fixEv);
                WaitFlag<HardEvent::M_FIX>(fixEv);
                Fixpipe<T, float, CFG_ROW_MAJOR>(oGm[oBase], l0cSrc, fpO);
                SetFlag<HardEvent::FIX_M>(fixEv);
                ps.l0cBusy[cBuf] = true;
            }
        }
    }

    // L1-Cached Contiguous K[0..6] BMM1 Pair/Triple/Quad for 128 < D <= 256 (#12/#14):
    // L1 [0..448K)=7x64K l1KCache, [448K..512K)=l1Q (disjoint from V[0..6] -> async nxtPu Q0 prefetch under BMM2!).
    // Keeps v15c's exact L0A-resident Q (l0a0+l0a1, 0 reloads!) and full l0b0/l0b1 ping-pong (100% MTE1/M overlap)!
    template <bool kIsCausal>
    static __aicore__ __attribute__((always_inline)) inline void ComputeBmm1PairD256Fp16(
        const FsPairUnit& pu, uint32_t slotBase, bool useUnitFlag, bool q0Prefetched, bool isQuadMode,
        uint32_t S, uint32_t Br, uint32_t D, uint32_t dAlignC0, uint64_t headStride, uint32_t sSlotElems,
        GlobalTensor<T>& qGm, GlobalTensor<T>& kGm, GlobalTensor<T>& kGmNoL2, uint32_t noL2KeyStart,
        GlobalTensor<T>& sWsGm,
        LocalTensor<T>& l0a0, LocalTensor<T>& l0a1,
        LocalTensor<T>& l0b0, LocalTensor<T>& l0b1,
        LocalTensor<float>& l0c0, LocalTensor<float>& l0c1,
        AicPipeState& ps) {
        if constexpr (std::is_same_v<T, half>) {
            const bool hasPair = pu.hasPair;
            const bool firstIsS1 = kIsCausal && hasPair && (!isQuadMode);
            const FsStep& stA = firstIsS1 ? pu.s1 : pu.s0;
            const uint32_t slotA = isQuadMode ? (kIsCausal ? 0U : slotBase) : (slotBase + (firstIsS1 ? 1U : 0U));
            const uint32_t flagA = isQuadMode ? 0U : slotA;
            const uint64_t headOff = static_cast<uint64_t>(stA.bh) * headStride;
            const uint32_t numChunksA = CeilDivU(stA.curQkBc, 128U);
            uint32_t cachedChunks = (numChunksA <= 7U) ? numChunksA : 5U;
            constexpr uint32_t K_SLOT_ELEMS = 32768U; // 64 KiB = 128*256 halfs
            LocalTensor<T> l1KBase(TPosition::B1, 0U, 7U * K_SLOT_ELEMS);
            LocalTensor<T> l1Q(TPosition::A1, 458752U, 32768U);

            // --- Pass 1: stA (loads & caches K[0..cachedChunks-1] contiguously in L1!) ---
            if (!q0Prefetched) {
                LoadNd2Nz(l1Q, qGm, headOff + static_cast<uint64_t>(stA.qStart) * D, stA.curBr, D, D, Br);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            }
            {
                const uint32_t cols0 = (stA.curQkBc < 128U) ? stA.curQkBc : 128U;
                const uint32_t validK0 = (stA.curEffS < cols0) ? stA.curEffS : cols0;
                LoadNd2Nz(l1KBase, kGm, headOff, validK0, D, D, cols0);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
            }

            uint32_t abBuf = 0U;
            bool kSlotBusy[2] = {false, false}; // tracks ping-pong slots 5 & 6 when numChunksA == 8
            bool qPrefetched = false;
            for (uint32_t ci = 0U; ci < numChunksA; ++ci) {
                const uint32_t kCol = ci * 128U;
                const uint32_t chunkCols = (stA.curQkBc - kCol < 128U) ? (stA.curQkBc - kCol) : 128U;
                const uint32_t curSlotK = (ci < cachedChunks) ? ci : (5U + ((ci - 5U) & 1U));
                const uint32_t evBuf = ci & 1U;
                const TEventID kvEv = (evBuf == 0U) ? EVENT_ID1 : EVENT_ID2;
                LocalTensor<float>& l0cCur = (evBuf == 0U) ? l0c0 : l0c1;
                const TEventID fixEv = (evBuf == 0U) ? EVENT_ID0 : EVENT_ID1;

                if (ci + 1U < numChunksA) {
                    const uint32_t nxtCi = ci + 1U;
                    const uint32_t nxtCol = nxtCi * 128U;
                    const uint32_t nxtCols = (stA.curQkBc - nxtCol < 128U) ? (stA.curQkBc - nxtCol) : 128U;
                    const uint32_t nxtValid = (stA.curEffS > nxtCol)
                                            ? ((stA.curEffS - nxtCol < nxtCols) ? (stA.curEffS - nxtCol) : nxtCols) : 1U;
                    const uint32_t nxtSlotK = (nxtCi < cachedChunks) ? nxtCi : (5U + ((nxtCi - 5U) & 1U));
                    const uint32_t nb = evBuf ^ 1U;
                    const TEventID nxtEv = (nb == 0U) ? EVENT_ID1 : EVENT_ID2;
                    if (nxtCi >= cachedChunks && kSlotBusy[(nxtCi - 5U) & 1U]) {
                        WaitFlag<HardEvent::MTE1_MTE2>(nxtEv);
                        kSlotBusy[(nxtCi - 5U) & 1U] = false;
                    }
                    GlobalTensor<T>& kSrcA = (kIsCausal && nxtCol >= noL2KeyStart) ? kGmNoL2 : kGm;
                    LoadNd2Nz(l1KBase[nxtSlotK * K_SLOT_ELEMS], kSrcA,
                              headOff + static_cast<uint64_t>(nxtCol) * D, nxtValid, D, D, nxtCols);
                    SetFlag<HardEvent::MTE2_MTE1>(nxtEv);
                } else if (pu.count > 1U && numChunksA > 1U) {
                    // MTE2 has finished all K chunks of Pass 1 and l1Q was released at ci==0:
                    // prefetch Pass 2's Q (64 KiB) hidden under final chunk Mmad + Fixpipe!
                    const FsStep& stNxt = firstIsS1 ? pu.s0 : pu.s1;
                    if (ps.l1QBusy[0]) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0); ps.l1QBusy[0] = false; }
                    LoadNd2Nz(l1Q, qGm, headOff + static_cast<uint64_t>(stNxt.qStart) * D, stNxt.curBr, D, D, Br);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                    qPrefetched = true;
                }

                if (ci == 0U) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_MTE1>(kvEv);

                const uint32_t nFra = chunkCols >> 4U;
                for (uint32_t dOff = 0U; dOff < dAlignC0; dOff += 128U) {
                    const uint32_t kStep = (dAlignC0 - dOff < 128U) ? (dAlignC0 - dOff) : 128U;
                    const uint32_t kC0 = kStep >> 4U;
                    const bool isLastD = (dOff + 128U >= dAlignC0);
                    const uint32_t aBuf = (dOff == 0U) ? 0U : 1U;
                    LocalTensor<T>& l0a = (aBuf == 0U) ? l0a0 : l0a1;
                    LocalTensor<T>& l0b = (abBuf == 0U) ? l0b0 : l0b1;
                    const TEventID aEv = (aBuf == 0U) ? EVENT_ID0 : EVENT_ID1;
                    const TEventID bEv = (abBuf == 0U) ? EVENT_ID5 : EVENT_ID6;
                    const TEventID mEv = (abBuf == 0U) ? EVENT_ID0 : EVENT_ID1;

                    if (ci == 0U) {
                        if (ps.l0aBusy[aBuf]) { WaitFlag<HardEvent::M_MTE1>(aEv); ps.l0aBusy[aBuf] = false; }
                        LoadData3DParamsV2Pro ldQ;
                        ldQ.channelSize = static_cast<uint16_t>(dAlignC0);
                        ldQ.extConfig = (static_cast<uint64_t>(dOff) << 32U) |
                                        (static_cast<uint64_t>(Br) << 16U) | static_cast<uint64_t>(kStep);
                        ldQ.fMatrixCtrl = false;
                        LoadData<T>(l0a, l1Q, ldQ);
                        if (isLastD) {
                            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                            ps.l1QBusy[0] = true;
                        }
                    }
                    if (ps.l0bBusy[abBuf]) { WaitFlag<HardEvent::M_MTE1>(bEv); ps.l0bBusy[abBuf] = false; }
                    LoadData2DParams ldK(0U, static_cast<uint8_t>(kC0 * nFra), 1U, 0U, 0U, false, 0U);
                    LoadData(l0b, l1KBase[curSlotK * K_SLOT_ELEMS + dOff * chunkCols], ldK);
                    if (isLastD && (ci >= cachedChunks)) {
                        SetFlag<HardEvent::MTE1_MTE2>(kvEv);
                        kSlotBusy[(ci - 5U) & 1U] = true;
                    }

                    SetFlag<HardEvent::MTE1_M>(mEv);
                    WaitFlag<HardEvent::MTE1_M>(mEv);
                    if (dOff == 0U && !useUnitFlag && ps.l0cBusy[evBuf]) {
                        WaitFlag<HardEvent::FIX_M>(fixEv);
                        ps.l0cBusy[evBuf] = false;
                    }
                    MmadParams mp{};
                    mp.m = static_cast<uint16_t>(Br);
                    mp.n = static_cast<uint16_t>(chunkCols);
                    mp.k = static_cast<uint16_t>(kStep);
                    mp.cmatrixInitVal = (dOff == 0U);
                    mp.unitFlag = useUnitFlag ? (isLastD ? 3U : 2U) : 0U;
                    Mmad(l0cCur, l0a, l0b, mp);
                    if (ci + 1U == numChunksA) {
                        SetFlag<HardEvent::M_MTE1>(aEv);
                        ps.l0aBusy[aBuf] = true;
                    }
                    SetFlag<HardEvent::M_MTE1>(bEv);
                    ps.l0bBusy[abBuf] = true;
                    abBuf ^= 1U;
                }
                if (pu.count > 1U && numChunksA == 1U) {
                    const FsStep& stNxt = firstIsS1 ? pu.s0 : pu.s1;
                    if (ps.l1QBusy[0]) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0); ps.l1QBusy[0] = false; }
                    LoadNd2Nz(l1Q, qGm, headOff + static_cast<uint64_t>(stNxt.qStart) * D, stNxt.curBr, D, D, Br);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                    qPrefetched = true;
                }
                FixpipeSChunkFp16(sWsGm, l0cCur, static_cast<uint64_t>(slotA) * sSlotElems + static_cast<uint64_t>(kCol) * Br,
                                  Br, chunkCols, useUnitFlag, fixEv, evBuf, ps);
            }
            if (kSlotBusy[0]) WaitFlag<HardEvent::MTE1_MTE2>((5U & 1U) == 0U ? EVENT_ID1 : EVENT_ID2);
            if (kSlotBusy[1]) WaitFlag<HardEvent::MTE1_MTE2>((6U & 1U) == 0U ? EVENT_ID1 : EVENT_ID2);
            PipeBarrier<PIPE_FIX>();
            CrossCoreSetFlag<CC_MODE, PIPE_FIX>(FsFlagSReady(flagA));

            // --- Pass 2..count: stB (reads K[0..cachedChunks-1] 100% FROM L1, progressively grows cache up to 7 chunks!) ---
            uint32_t quadChunkOff = numChunksA;
            for (uint32_t sub = 1U; sub < pu.count; ++sub) {
                const FsStep stBVal = isQuadMode
                                    ? GetQuadSubStep(pu, sub, S, Br, kIsCausal ? 1U : 0U, 0U)
                                    : ((sub == 1U) ? (firstIsS1 ? pu.s0 : pu.s1) : pu.s2);
                const FsStep& stB = stBVal;
                const uint32_t slotB = isQuadMode
                                     ? (kIsCausal ? quadChunkOff : (slotBase + sub))
                                     : (slotBase + ((sub == 1U) ? (firstIsS1 ? 0U : 1U) : 2U));
                const uint32_t flagB = isQuadMode ? ((sub < 6U) ? sub : (sub - 6U)) : slotB;
                const uint32_t numChunksB = CeilDivU(stB.curQkBc, 128U);
                if (!qPrefetched) {
                    if (ps.l1QBusy[0]) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0); ps.l1QBusy[0] = false; }
                    LoadNd2Nz(l1Q, qGm, headOff + static_cast<uint64_t>(stB.qStart) * D, stB.curBr, D, D, Br);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                }
                qPrefetched = false;

                // Track slots reused for tail uncached chunks (ci < 7 fills empty slot ci; ci == 7 reuses freed slot 0)
                bool reuseBusy[2] = {false, false};
                const uint32_t qPrefetchCi = (numChunksB <= cachedChunks || cachedChunks >= 3U) ? 1U : (numChunksB - 1U);
                for (uint32_t ci = 0U; ci < numChunksB; ++ci) {
                    const uint32_t kCol = ci * 128U;
                    const uint32_t chunkCols = (stB.curQkBc - kCol < 128U) ? (stB.curQkBc - kCol) : 128U;
                    const uint32_t evBuf = ci & 1U;
                    const bool isCached = (ci < cachedChunks);
                    const uint32_t curSlotK = isCached ? ci
                                            : ((numChunksA > 7U) ? (5U + ((ci - 5U) & 1U))
                                                                 : ((ci < 7U) ? ci : 0U));
                    const TEventID kvEv = ((curSlotK & 1U) == 0U) ? EVENT_ID1 : EVENT_ID2;
                    LocalTensor<float>& l0cCur = (evBuf == 0U) ? l0c0 : l0c1;
                    const TEventID fixEv = (evBuf == 0U) ? EVENT_ID0 : EVENT_ID1;

                    // Async prefetch ONLY uncached tail chunks (ci < 7 -> slot ci; ci == 7 -> freed slot 0!)
                    if (ci + 1U < numChunksB && (ci + 1U) >= cachedChunks) {
                        const uint32_t nxtCi = ci + 1U;
                        const uint32_t nxtCol = nxtCi * 128U;
                        const uint32_t nxtCols = (stB.curQkBc - nxtCol < 128U) ? (stB.curQkBc - nxtCol) : 128U;
                        const uint32_t nxtValid = (stB.curEffS > nxtCol)
                                                ? ((stB.curEffS - nxtCol < nxtCols) ? (stB.curEffS - nxtCol) : nxtCols) : 1U;
                        const uint32_t nxtSlotK = (numChunksA > 7U) ? (5U + ((nxtCi - 5U) & 1U))
                                                                    : ((nxtCi < 7U) ? nxtCi : 0U);
                        const uint32_t rb = nxtSlotK & 1U;
                        const TEventID nxtEv = (rb == 0U) ? EVENT_ID1 : EVENT_ID2;
                        if (reuseBusy[rb]) { WaitFlag<HardEvent::MTE1_MTE2>(nxtEv); reuseBusy[rb] = false; }
                        GlobalTensor<T>& kSrcB = (kIsCausal && nxtCol >= noL2KeyStart) ? kGmNoL2 : kGm;
                        LoadNd2Nz(l1KBase[nxtSlotK * K_SLOT_ELEMS], kSrcB,
                                  headOff + static_cast<uint64_t>(nxtCol) * D, nxtValid, D, D, nxtCols);
                        SetFlag<HardEvent::MTE2_MTE1>(nxtEv);
                    } else if (sub + 1U < pu.count && numChunksB > 1U && ci == qPrefetchCi) {
                        // MTE2 is idle at qPrefetchCi -> prefetch next sub's Q hidden under cached Mmad chunks!
                        const uint32_t nxtQStart = isQuadMode
                                                 ? (((pu.s1.round >> ((sub + 1U) * 4U)) & 0xFU) * Br)
                                                 : pu.s2.qStart;
                        const uint32_t nxtCurBr  = isQuadMode ? ((S - nxtQStart < Br) ? (S - nxtQStart) : Br) : pu.s2.curBr;
                        if (ps.l1QBusy[0]) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0); ps.l1QBusy[0] = false; }
                        LoadNd2Nz(l1Q, qGm, headOff + static_cast<uint64_t>(nxtQStart) * D, nxtCurBr, D, D, Br);
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                        qPrefetched = true;
                    }

                    if (ci == 0U) WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                    if (!isCached) WaitFlag<HardEvent::MTE2_MTE1>(kvEv);

                    const uint32_t nFra = chunkCols >> 4U;
                    for (uint32_t dOff = 0U; dOff < dAlignC0; dOff += 128U) {
                        const uint32_t kStep = (dAlignC0 - dOff < 128U) ? (dAlignC0 - dOff) : 128U;
                        const uint32_t kC0 = kStep >> 4U;
                        const bool isLastD = (dOff + 128U >= dAlignC0);
                        const uint32_t aBuf = (dOff == 0U) ? 0U : 1U;
                        LocalTensor<T>& l0a = (aBuf == 0U) ? l0a0 : l0a1;
                        LocalTensor<T>& l0b = (abBuf == 0U) ? l0b0 : l0b1;
                        const TEventID aEv = (aBuf == 0U) ? EVENT_ID0 : EVENT_ID1;
                        const TEventID bEv = (abBuf == 0U) ? EVENT_ID5 : EVENT_ID6;
                        const TEventID mEv = (abBuf == 0U) ? EVENT_ID0 : EVENT_ID1;

                        if (ci == 0U) {
                            if (ps.l0aBusy[aBuf]) { WaitFlag<HardEvent::M_MTE1>(aEv); ps.l0aBusy[aBuf] = false; }
                            LoadData3DParamsV2Pro ldQ;
                            ldQ.channelSize = static_cast<uint16_t>(dAlignC0);
                            ldQ.extConfig = (static_cast<uint64_t>(dOff) << 32U) |
                                            (static_cast<uint64_t>(Br) << 16U) | static_cast<uint64_t>(kStep);
                            ldQ.fMatrixCtrl = false;
                            LoadData<T>(l0a, l1Q, ldQ);
                            if (isLastD) {
                                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                                ps.l1QBusy[0] = true;
                            }
                        }
                        if (ps.l0bBusy[abBuf]) { WaitFlag<HardEvent::M_MTE1>(bEv); ps.l0bBusy[abBuf] = false; }
                        LoadData2DParams ldK(0U, static_cast<uint8_t>(kC0 * nFra), 1U, 0U, 0U, false, 0U);
                        LoadData(l0b, l1KBase[curSlotK * K_SLOT_ELEMS + dOff * chunkCols], ldK);
                        // Release slot 0 if ci==7 will overwrite it, or release uncached tail slot!
                        if (isLastD && ((numChunksA <= 7U && numChunksB > 7U && ci == 0U) || !isCached)) {
                            const uint32_t rb = curSlotK & 1U;
                            SetFlag<HardEvent::MTE1_MTE2>(kvEv);
                            reuseBusy[rb] = true;
                        }

                        SetFlag<HardEvent::MTE1_M>(mEv);
                        WaitFlag<HardEvent::MTE1_M>(mEv);
                        if (dOff == 0U && !useUnitFlag && ps.l0cBusy[evBuf]) {
                            WaitFlag<HardEvent::FIX_M>(fixEv);
                            ps.l0cBusy[evBuf] = false;
                        }
                        MmadParams mp{};
                        mp.m = static_cast<uint16_t>(Br);
                        mp.n = static_cast<uint16_t>(chunkCols);
                        mp.k = static_cast<uint16_t>(kStep);
                        mp.cmatrixInitVal = (dOff == 0U);
                        mp.unitFlag = useUnitFlag ? (isLastD ? 3U : 2U) : 0U;
                        Mmad(l0cCur, l0a, l0b, mp);
                        if (ci + 1U == numChunksB) {
                            SetFlag<HardEvent::M_MTE1>(aEv);
                            ps.l0aBusy[aBuf] = true;
                        }
                        SetFlag<HardEvent::M_MTE1>(bEv);
                        ps.l0bBusy[abBuf] = true;
                        abBuf ^= 1U;
                    }
                    FixpipeSChunkFp16(sWsGm, l0cCur, static_cast<uint64_t>(slotB) * sSlotElems + static_cast<uint64_t>(kCol) * Br,
                                      Br, chunkCols, useUnitFlag, fixEv, evBuf, ps);
                }
                if (reuseBusy[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                if (reuseBusy[1]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                PipeBarrier<PIPE_FIX>();
                CrossCoreSetFlag<CC_MODE, PIPE_FIX>(FsFlagSReady(flagB));
                quadChunkOff += numChunksB;
                if (numChunksA <= 7U && numChunksB > cachedChunks) {
                    cachedChunks = (numChunksB <= 7U) ? numChunksB : 7U;
                }
            }
            // Wait last l1Q release + final MTE1 on cached l1K so BMM2 can safely reuse all 512 KiB L1!
            if (ps.l1QBusy[0]) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0); ps.l1QBusy[0] = false; }
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
        }
    }

    template <bool kIsCausal, bool kDualD>
    static __aicore__ __attribute__((always_inline)) inline void ComputeBmm1PairFp16(
        const FsPairUnit& pu, uint32_t slot0, uint32_t slot1, bool useUnitFlag, bool kvResPair, bool prefetched,
        bool isQuadMode,
        uint32_t S, uint32_t Br, uint32_t D, uint32_t dAlignC0, uint64_t headStride, uint32_t sSlotElems,
        GlobalTensor<T>& qGm, GlobalTensor<T>& kGm, GlobalTensor<T>& kGmNoL2, uint32_t noL2KeyStart,
        GlobalTensor<T>& sWsGm,
        LocalTensor<T>& l1Q0, LocalTensor<T>& l1Q1, LocalTensor<T>& l1K0, LocalTensor<T>& l1K1,
        LocalTensor<T>& l0a0, LocalTensor<T>& l0a1,
        LocalTensor<T>& l0b0, LocalTensor<T>& l0b1,
        LocalTensor<float>& l0c0, LocalTensor<float>& l0c1,
        AicPipeState& ps) {
        if constexpr (std::is_same_v<T, half>) {
            if constexpr (kDualD) {
                (void)slot1; (void)kvResPair; (void)l1Q0; (void)l1Q1; (void)l1K0; (void)l1K1;
                ComputeBmm1PairD256Fp16<kIsCausal>(pu, slot0, useUnitFlag, prefetched, isQuadMode,
                                                   S, Br, D, dAlignC0, headStride, sSlotElems,
                                                   qGm, kGm, kGmNoL2, noL2KeyStart, sWsGm,
                                                   l0a0, l0a1, l0b0, l0b1, l0c0, l0c1, ps);
                return;
            } else {
            (void)isQuadMode; (void)kGmNoL2; (void)noL2KeyStart;
            const FsStep& s0 = pu.s0;
            const FsStep& s1 = pu.s1;
            const bool hasPair = pu.hasPair;
            const uint64_t headOff = static_cast<uint64_t>(s0.bh) * headStride;
            const uint32_t qkBc0 = s0.curQkBc;
            const uint32_t numChunks0 = CeilDivU(qkBc0, 128U);
            const uint32_t numChunks1 = hasPair ? CeilDivU(s1.curQkBc, 128U) : 0U;
            const bool kCached = kvResPair && (s0.bh == ps.lastKBh);
            LocalTensor<T> l1KRes(TPosition::B1, 131072U, 98304U);

            // D <= 128 (#09/#10/#11): Q0 resident in l0a0, Q1 resident in l0a1, l0b0/l0b1 ping-ponging across K chunks!
            // When kvResPair=true (#10/#11), l1KRes [128K..320K) caches full head K across consecutive pairs (0 MTE2 K on hit!).
            // When prefetched=true (#09), Q0/K0/Q1 are already in-flight into [256K..448K) behind EVENT_ID0!
            if (!prefetched) {
                LoadNd2Nz(l1Q0, qGm, headOff + static_cast<uint64_t>(s0.qStart) * D, s0.curBr, D, D, Br);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                if (!kCached) {
                    const uint32_t cols0 = (qkBc0 < 128U) ? qkBc0 : 128U;
                    const uint32_t validK0 = (s0.curEffS < cols0) ? s0.curEffS : cols0;
                    if (kvResPair && ps.l1KVBusy[0]) {
                        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                        ps.l1KVBusy[0] = false;
                    }
                    LoadNd2Nz(kvResPair ? l1KRes : l1K0, kGm, headOff, validK0, D, D, cols0);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                }
                if (hasPair) {
                    LoadNd2Nz(l1Q1, qGm, headOff + static_cast<uint64_t>(s1.qStart) * D, s1.curBr, D, D, Br);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
                }
            }

            bool q0Waited = false;
            bool q1Waited = false;
            bool s1Signaled = false;
            for (uint32_t ci = 0U; ci < numChunks0; ++ci) {
                const uint32_t kCol = ci * 128U;
                const uint32_t chunkCols = (qkBc0 - kCol < 128U) ? (qkBc0 - kCol) : 128U;
                const uint32_t kBuf = ci & 1U;
                const TEventID kvEv = (kBuf == 0U) ? EVENT_ID1 : EVENT_ID2;
                LocalTensor<T>& l1KCur = (kBuf == 0U) ? l1K0 : l1K1;
                const bool hasS1 = hasPair && (ci < numChunks1);

                if (!kCached && (ci + 1U < numChunks0)) {
                    const uint32_t nextKCol = kCol + 128U;
                    const uint32_t nextCols = (qkBc0 - nextKCol < 128U) ? (qkBc0 - nextKCol) : 128U;
                    const uint32_t nextValid = (s0.curEffS > nextKCol)
                                             ? ((s0.curEffS - nextKCol < nextCols) ? (s0.curEffS - nextKCol) : nextCols)
                                             : 1U;
                    const uint32_t nb = kBuf ^ 1U;
                    const TEventID nxtEv = (nb == 0U) ? EVENT_ID1 : EVENT_ID2;
                    if (!kvResPair) {
                        if (ps.l1KVBusy[nb]) {
                            WaitFlag<HardEvent::MTE1_MTE2>(nxtEv);
                            ps.l1KVBusy[nb] = false;
                        }
                        LoadNd2Nz((nb == 0U) ? l1K0 : l1K1, kGm,
                                  headOff + static_cast<uint64_t>(nextKCol) * D, nextValid, D, D, nextCols);
                    } else {
                        LoadNd2Nz(l1KRes[nextKCol * dAlignC0], kGm,
                                  headOff + static_cast<uint64_t>(nextKCol) * D, nextValid, D, D, nextCols);
                    }
                    SetFlag<HardEvent::MTE2_MTE1>(nxtEv);
                }

                if (!q0Waited) {
                    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                    q0Waited = true;
                }
                if (!kCached && !(prefetched && ci == 0U)) {
                    WaitFlag<HardEvent::MTE2_MTE1>(kvEv);
                }

                const uint32_t nFra = chunkCols >> 4U;
                const uint32_t kC0 = dAlignC0 >> 4U;
                if (ci == 0U) {
                    if (ps.l0aBusy[0]) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID0); ps.l0aBusy[0] = false; }
                    LoadData3DParamsV2Pro ldQ0;
                    ldQ0.channelSize = static_cast<uint16_t>(dAlignC0);
                    ldQ0.extConfig = (static_cast<uint64_t>(Br) << 16U) | static_cast<uint64_t>(dAlignC0);
                    ldQ0.fMatrixCtrl = false;
                    LoadData<T>(l0a0, l1Q0, ldQ0);
                    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                    ps.l1QBusy[0] = true;
                }
                const uint32_t bBuf = kBuf;
                const TEventID bEv = (bBuf == 0U) ? EVENT_ID5 : EVENT_ID6;
                LocalTensor<T>& l0bCur = (bBuf == 0U) ? l0b0 : l0b1;
                if (ps.l0bBusy[bBuf]) { WaitFlag<HardEvent::M_MTE1>(bEv); ps.l0bBusy[bBuf] = false; }
                LoadData2DParams ldK(0U, static_cast<uint8_t>(kC0 * nFra), 1U, 0U, 0U, false, 0U);
                if (kvResPair) {
                    LoadData(l0bCur, l1KRes[kCol * dAlignC0], ldK);
                    if (ci + 1U == numChunks0) {
                        if (ps.l1KVBusy[0]) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1); }
                        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                        ps.l1KVBusy[0] = true;
                    }
                } else {
                    LoadData(l0bCur, l1KCur, ldK);
                    SetFlag<HardEvent::MTE1_MTE2>(kvEv);
                    ps.l1KVBusy[kBuf] = true;
                }

                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                if (!useUnitFlag && ps.l0cBusy[0]) { WaitFlag<HardEvent::FIX_M>(EVENT_ID0); ps.l0cBusy[0] = false; }
                MmadParams mp0{};
                mp0.m = static_cast<uint16_t>(Br);
                mp0.n = static_cast<uint16_t>(chunkCols);
                mp0.k = static_cast<uint16_t>(dAlignC0);
                mp0.cmatrixInitVal = true;
                mp0.unitFlag = useUnitFlag ? 3U : 0U;
                Mmad(l0c0, l0a0, l0bCur, mp0);
                if (ci + 1U == numChunks0) {
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                    ps.l0aBusy[0] = true;
                }
                if (!hasS1) {
                    SetFlag<HardEvent::M_MTE1>(bEv);
                    ps.l0bBusy[bBuf] = true;
                }
                FixpipeSChunkFp16(sWsGm, l0c0, static_cast<uint64_t>(slot0) * sSlotElems + static_cast<uint64_t>(kCol) * Br,
                                  Br, chunkCols, useUnitFlag, EVENT_ID0, 0U, ps);

                if (hasS1) {
                    if (!q1Waited) {
                        if (!prefetched) {
                            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
                        }
                        q1Waited = true;
                        if (ps.l0aBusy[1]) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID1); ps.l0aBusy[1] = false; }
                        LoadData3DParamsV2Pro ldQ1;
                        ldQ1.channelSize = static_cast<uint16_t>(dAlignC0);
                        ldQ1.extConfig = (static_cast<uint64_t>(Br) << 16U) | static_cast<uint64_t>(dAlignC0);
                        ldQ1.fMatrixCtrl = false;
                        LoadData<T>(l0a1, l1Q1, ldQ1);
                        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
                        ps.l1QBusy[1] = true;
                        SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
                        WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
                    }
                    const uint32_t s1ChunkCols = (s1.curQkBc - kCol < 128U) ? (s1.curQkBc - kCol) : 128U;
                    if (!useUnitFlag && ps.l0cBusy[1]) { WaitFlag<HardEvent::FIX_M>(EVENT_ID1); ps.l0cBusy[1] = false; }
                    MmadParams mp1{};
                    mp1.m = static_cast<uint16_t>(Br);
                    mp1.n = static_cast<uint16_t>(s1ChunkCols);
                    mp1.k = static_cast<uint16_t>(dAlignC0);
                    mp1.cmatrixInitVal = true;
                    mp1.unitFlag = useUnitFlag ? 3U : 0U;
                    Mmad(l0c1, l0a1, l0bCur, mp1);
                    if (ci + 1U == numChunks1) {
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
                        ps.l0aBusy[1] = true;
                    }
                    SetFlag<HardEvent::M_MTE1>(bEv);
                    ps.l0bBusy[bBuf] = true;
                    FixpipeSChunkFp16(sWsGm, l0c1, static_cast<uint64_t>(slot1) * sSlotElems + static_cast<uint64_t>(kCol) * Br,
                                      Br, s1ChunkCols, useUnitFlag, EVENT_ID1, 1U, ps);
                }

                if constexpr (kIsCausal) {
                    if (hasS1 && (ci + 1U == numChunks1) && (numChunks1 < numChunks0)) {
                        PipeBarrier<PIPE_FIX>();
                        CrossCoreSetFlag<CC_MODE, PIPE_FIX>(FsFlagSReady(slot1));
                        s1Signaled = true;
                    }
                }
            }

            if (kvResPair && !kCached) {
                ps.lastKBh = (s0.curEffS == S) ? s0.bh : 0xFFFFFFFFU;
            }
            PipeBarrier<PIPE_FIX>();
            CrossCoreSetFlag<CC_MODE, PIPE_FIX>(FsFlagSReady(slot0));
            if (hasPair && !s1Signaled) {
                CrossCoreSetFlag<CC_MODE, PIPE_FIX>(FsFlagSReady(slot1));
            }
            if (ps.l1QBusy[0])  { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0); ps.l1QBusy[0] = false; }
            if (ps.l1QBusy[1])  { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5); ps.l1QBusy[1] = false; }
            if (!kvResPair) {
                if (ps.l1KVBusy[0]) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1); ps.l1KVBusy[0] = false; }
                if (ps.l1KVBusy[1]) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2); ps.l1KVBusy[1] = false; }
            }
            }
        }
    }

    // Phase 3A: Direct L2->L0A packed zZ P loader (FP16 16x16 fractals = 512B; zero L1 roundtrip, zero SetFmatrix!)
    static __aicore__ __attribute__((always_inline)) inline void LoadDirectPFp16(
        LocalTensor<T>& l0a, GlobalTensor<T>& pWsGm, uint64_t gmOff,
        uint32_t Br, uint32_t kStep, uint32_t chunkCols) {
        if constexpr (std::is_same_v<T, half>) {
            if (kStep == chunkCols) {
                LoadData2DParams lp(0U, static_cast<uint8_t>((Br >> 4U) * (kStep >> 4U)), 1U, 0U, 0U, false, 0U);
                LoadData(l0a, pWsGm[gmOff], lp);
            } else {
                const uint32_t mBlks = Br >> 4U;
                const uint32_t kFras = kStep >> 4U;
                LoadData2DParams lp(0U, static_cast<uint8_t>(kFras), 1U, 0U, 0U, false, 0U);
                for (uint32_t mb = 0U; mb < mBlks; ++mb) {
                    LoadData(l0a[mb * kStep * 16U],
                             pWsGm[gmOff + static_cast<uint64_t>(mb) * chunkCols * 16U], lp);
                }
            }
        }
    }

    template <bool kIsCausal, bool kDualD>
    static __aicore__ __attribute__((always_inline)) inline void ComputeBmm2PairFp16(
        const FsPairUnit& pu, const FsPairUnit& nxtPu, uint32_t slot0, uint32_t slot1, bool useUnitFlag, bool kvResPair,
        bool isQuadMode,
        uint32_t S, uint32_t Br, uint32_t D, uint32_t dAlign16, uint64_t headStride, uint32_t pSlotElems,
        GlobalTensor<T>& qGm, GlobalTensor<T>& kGm,
        GlobalTensor<T>& pWsGm, GlobalTensor<T>& vGm, GlobalTensor<T>& vGmNoL2, uint32_t noL2KeyStart,
        GlobalTensor<T>& oGm,
        LocalTensor<T>& l0a0, LocalTensor<T>& l0a1,
        LocalTensor<T>& l0b0, LocalTensor<T>& l0b1,
        LocalTensor<float>& l0c0, LocalTensor<float>& l0c1,
        AicPipeState& ps, bool& nxtPrefetchedOut) {
        if constexpr (std::is_same_v<T, half>) {
            (void)vGmNoL2; (void)noL2KeyStart;
            nxtPrefetchedOut = false;
            const FsStep& s0 = pu.s0;
            const FsStep& s1 = pu.s1;
            const bool hasPair = pu.hasPair;
            const uint64_t headOff = static_cast<uint64_t>(s0.bh) * headStride;
            const uint32_t actualS0 = CeilAlignU(s0.curEffS, 16U);
            const uint32_t actualS1 = hasPair ? CeilAlignU(s1.curEffS, 16U) : 0U;
            constexpr bool dualD = kDualD;
            uint8_t padList[4] = {0, 0, 0, 0};

            if constexpr (!dualD) {
                (void)isQuadMode;
                // D <= 128 (#09/#10/#11): Unified lean 1-loop l1P DB [0..128K) + l1V0/V1 [128K..192K) or l1VRes [320K..512K)
                // Keeps RunAicPairCore<!dualD> compact (zero code bloat!) and leaves [256K..512K) free for #09 Q0/Q1/K0 prefetch!
                constexpr uint32_t kBlk = 128U;
                const uint32_t numSteps0 = CeilDivU(actualS0, kBlk);
                const uint32_t numSteps1 = hasPair ? CeilDivU(actualS1, kBlk) : 0U;
                const bool vCached = kvResPair && (s0.bh == ps.lastVBh);
                LocalTensor<T> l1P0_0(TPosition::A1,      0U, 16384U);
                LocalTensor<T> l1P0_1(TPosition::A1,  32768U, 16384U);
                LocalTensor<T> l1P1_0(TPosition::A1,  65536U, 16384U);
                LocalTensor<T> l1P1_1(TPosition::A1,  98304U, 16384U);
                LocalTensor<T> l1V0(TPosition::B1,   131072U, 16384U);
                LocalTensor<T> l1V1(TPosition::B1,   163840U, 16384U);
                LocalTensor<T> l1VRes(TPosition::B1, 327680U, 98304U);

                const uint32_t kStep0 = (actualS0 < kBlk) ? actualS0 : kBlk;
                if (!vCached) {
                    const uint32_t validV0 = (s0.curEffS < kStep0) ? s0.curEffS : kStep0;
                    if (kvResPair && ps.l1KVBusy[1]) {
                        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                        ps.l1KVBusy[1] = false;
                    }
                    LoadVRowsPadded(kvResPair ? l1VRes : l1V0, vGm, headOff, 0U, validV0, kStep0, 0U, D, D);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                }

                const uint32_t p0Cols0 = (s0.curQkBc < 128U) ? s0.curQkBc : 128U;
                const uint32_t p1Cols0 = (hasPair && s1.curQkBc < 128U) ? s1.curQkBc : 128U;
                if constexpr (kIsCausal) {
                    if (hasPair) {
                        CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FsFlagPReady(slot1));
                        const uint32_t kStep1_0 = (actualS1 < kBlk) ? actualS1 : kBlk;
                        LoadNd2Nz(l1P1_0, pWsGm, static_cast<uint64_t>(slot1) * pSlotElems, Br, kStep1_0, p1Cols0, Br);
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
                    }
                    CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FsFlagPReady(slot0));
                    LoadNd2Nz(l1P0_0, pWsGm, static_cast<uint64_t>(slot0) * pSlotElems, Br, kStep0, p0Cols0, Br);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                } else {
                    CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FsFlagPReady(slot0));
                    LoadNd2Nz(l1P0_0, pWsGm, static_cast<uint64_t>(slot0) * pSlotElems, Br, kStep0, p0Cols0, Br);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                    if (hasPair) {
                        CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FsFlagPReady(slot1));
                        const uint32_t kStep1_0 = (actualS1 < kBlk) ? actualS1 : kBlk;
                        LoadNd2Nz(l1P1_0, pWsGm, static_cast<uint64_t>(slot1) * pSlotElems, Br, kStep1_0, p1Cols0, Br);
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
                    }
                }
                if (!useUnitFlag) {
                    if (ps.l0cBusy[0]) { WaitFlag<HardEvent::FIX_M>(EVENT_ID0); ps.l0cBusy[0] = false; }
                    if (hasPair && ps.l0cBusy[1]) { WaitFlag<HardEvent::FIX_M>(EVENT_ID1); ps.l0cBusy[1] = false; }
                }

                bool p1Busy[2] = {false, false};
                for (uint32_t si = 0U; si < numSteps0; ++si) {
                    const uint32_t kOff = si * kBlk;
                    const uint32_t kStep = (actualS0 - kOff < kBlk) ? (actualS0 - kOff) : kBlk;
                    const bool isLastS0 = (si + 1U == numSteps0);
                    const bool hasS1 = hasPair && (si < numSteps1);
                    const bool isLastS1 = hasS1 && (si + 1U == numSteps1);
                    const uint32_t b = si & 1U;
                    const TEventID vEv = (b == 0U) ? EVENT_ID1 : EVENT_ID2;
                    const TEventID p0Ev = (b == 0U) ? EVENT_ID3 : EVENT_ID4;
                    const TEventID p1Ev = (b == 0U) ? EVENT_ID5 : EVENT_ID6;
                    if (!isLastS0) {
                        const uint32_t nxtOff = kOff + kBlk;
                        const uint32_t nxtStep = (actualS0 - nxtOff < kBlk) ? (actualS0 - nxtOff) : kBlk;
                        const uint32_t nxtValid = (s0.curEffS - nxtOff < nxtStep) ? (s0.curEffS - nxtOff) : nxtStep;
                        const uint32_t nb = b ^ 1U;
                        const TEventID nxtVEv = (nb == 0U) ? EVENT_ID1 : EVENT_ID2;
                        const TEventID nxtP0Ev = (nb == 0U) ? EVENT_ID3 : EVENT_ID4;
                        if (!vCached) {
                            if (!kvResPair) {
                                if (ps.l1KVBusy[nb]) { WaitFlag<HardEvent::MTE1_MTE2>(nxtVEv); ps.l1KVBusy[nb] = false; }
                                LoadVRowsPadded((nb == 0U) ? l1V0 : l1V1, vGm, headOff, nxtOff, nxtValid, nxtStep, 0U, D, D);
                            } else {
                                LoadVRowsPadded(l1VRes[nxtOff * dAlign16], vGm, headOff, nxtOff, nxtValid, nxtStep, 0U, D, D);
                            }
                            SetFlag<HardEvent::MTE2_MTE1>(nxtVEv);
                        }
                        if (ps.l1PBusy[nb]) { WaitFlag<HardEvent::MTE1_MTE2>(nxtP0Ev); ps.l1PBusy[nb] = false; }
                        const uint32_t nxtChunkCols0 = (s0.curQkBc - nxtOff < 128U) ? (s0.curQkBc - nxtOff) : 128U;
                        LoadNd2Nz((nb == 0U) ? l1P0_0 : l1P0_1, pWsGm,
                                  static_cast<uint64_t>(slot0) * pSlotElems + static_cast<uint64_t>(nxtOff) * Br,
                                  Br, nxtStep, nxtChunkCols0, Br);
                        SetFlag<HardEvent::MTE2_MTE1>(nxtP0Ev);
                        if (hasPair && (si + 1U < numSteps1)) {
                            const TEventID nxtP1Ev = (nb == 0U) ? EVENT_ID5 : EVENT_ID6;
                            if (p1Busy[nb]) { WaitFlag<HardEvent::MTE1_MTE2>(nxtP1Ev); p1Busy[nb] = false; }
                            const uint32_t nxtStep1 = (actualS1 - nxtOff < kBlk) ? (actualS1 - nxtOff) : kBlk;
                            const uint32_t nxtChunkCols1 = (s1.curQkBc - nxtOff < 128U) ? (s1.curQkBc - nxtOff) : 128U;
                            LoadNd2Nz((nb == 0U) ? l1P1_0 : l1P1_1, pWsGm,
                                      static_cast<uint64_t>(slot1) * pSlotElems + static_cast<uint64_t>(nxtOff) * Br,
                                      Br, nxtStep1, nxtChunkCols1, Br);
                            SetFlag<HardEvent::MTE2_MTE1>(nxtP1Ev);
                        }
                    }
                    if (kStep != ps.lastRightFmat) {
                        if (ps.lastRightFmat != 0U) PipeBarrier<PIPE_ALL>();
                        SetFmatrix(1U, static_cast<uint16_t>(kStep), padList, FmatrixMode::FMATRIX_RIGHT);
                        ps.lastRightFmat = kStep;
                    }
                    if (!vCached) WaitFlag<HardEvent::MTE2_MTE1>(vEv);
                    WaitFlag<HardEvent::MTE2_MTE1>(p0Ev);

                    // Disjoint L1 [256K..448K) async prefetch of next pair's Q0/Q1/K0 while final Mmad+Fixpipe(O) executes (#09)!
                    if (!kvResPair && isLastS0 && nxtPu.valid) {
                        const uint64_t nxtHeadOff = static_cast<uint64_t>(nxtPu.s0.bh) * headStride;
                        LocalTensor<T> l1Q0N(TPosition::A1, 262144U, 32768U);
                        LocalTensor<T> l1Q1N(TPosition::A1, 327680U, 32768U);
                        LocalTensor<T> l1K0N(TPosition::B1, 393216U, 32768U);
                        LoadNd2Nz(l1Q0N, qGm, nxtHeadOff + static_cast<uint64_t>(nxtPu.s0.qStart) * D, nxtPu.s0.curBr, D, D, Br);
                        const uint32_t nCols0 = (nxtPu.s0.curQkBc < 128U) ? nxtPu.s0.curQkBc : 128U;
                        const uint32_t nValidK0 = (nxtPu.s0.curEffS < nCols0) ? nxtPu.s0.curEffS : nCols0;
                        LoadNd2Nz(l1K0N, kGm, nxtHeadOff, nValidK0, D, D, nCols0);
                        if (nxtPu.hasPair) {
                            LoadNd2Nz(l1Q1N, qGm, nxtHeadOff + static_cast<uint64_t>(nxtPu.s1.qStart) * D, nxtPu.s1.curBr, D, D, Br);
                        }
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                        nxtPrefetchedOut = true;
                    }

                    const TEventID bEv = (b == 0U) ? EVENT_ID5 : EVENT_ID6;
                    LocalTensor<T>& l0bCur = (b == 0U) ? l0b0 : l0b1;
                    if (ps.l0bBusy[b]) { WaitFlag<HardEvent::M_MTE1>(bEv); ps.l0bBusy[b] = false; }
                    LoadData3DParamsV2Pro ldV;
                    ldV.channelSize = static_cast<uint16_t>(dAlign16);
                    ldV.extConfig = (static_cast<uint64_t>(kStep) << 16U) | static_cast<uint64_t>(dAlign16);
                    ldV.fMatrixCtrl = true;
                    if (kvResPair) {
                        LoadData<T>(l0bCur, l1VRes[kOff * dAlign16], ldV);
                        if (isLastS0) {
                            if (ps.l1KVBusy[1]) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2); }
                            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                            ps.l1KVBusy[1] = true;
                        }
                    } else {
                        LoadData<T>(l0bCur, (b == 0U) ? l1V0 : l1V1, ldV);
                        SetFlag<HardEvent::MTE1_MTE2>(vEv);
                        ps.l1KVBusy[b] = true;
                    }

                    if (ps.l0aBusy[0]) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID0); ps.l0aBusy[0] = false; }
                    LoadData3DParamsV2Pro ldP0;
                    ldP0.channelSize = static_cast<uint16_t>(kStep);
                    ldP0.extConfig = (static_cast<uint64_t>(Br) << 16U) | static_cast<uint64_t>(kStep);
                    ldP0.fMatrixCtrl = false;
                    LoadData<T>(l0a0, (b == 0U) ? l1P0_0 : l1P0_1, ldP0);
                    SetFlag<HardEvent::MTE1_MTE2>(p0Ev);
                    ps.l1PBusy[b] = true;
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);

                    MmadParams mp0{};
                    mp0.m = static_cast<uint16_t>(Br);
                    mp0.n = static_cast<uint16_t>(dAlign16);
                    mp0.k = static_cast<uint16_t>(kStep);
                    mp0.cmatrixInitVal = (si == 0U);
                    mp0.unitFlag = useUnitFlag ? (isLastS0 ? 3U : 2U) : 0U;
                    Mmad(l0c0, l0a0, l0bCur, mp0);
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                    ps.l0aBusy[0] = true;
                    if (!hasS1) { SetFlag<HardEvent::M_MTE1>(bEv); ps.l0bBusy[b] = true; }
                    if (isLastS0) {
                        FixpipeOBlockFp16(oGm, l0c0, headOff + static_cast<uint64_t>(s0.qStart) * D,
                                          s0.curBr, Br, D, D, useUnitFlag, EVENT_ID0, 0U, ps);
                    }
                    if (hasS1) {
                        WaitFlag<HardEvent::MTE2_MTE1>(p1Ev);
                        if (ps.l0aBusy[1]) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID1); ps.l0aBusy[1] = false; }
                        LoadData<T>(l0a1, (b == 0U) ? l1P1_0 : l1P1_1, ldP0);
                        SetFlag<HardEvent::MTE1_MTE2>(p1Ev);
                        p1Busy[b] = true;
                        SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
                        WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);

                        MmadParams mp1{};
                        mp1.m = static_cast<uint16_t>(Br);
                        mp1.n = static_cast<uint16_t>(dAlign16);
                        mp1.k = static_cast<uint16_t>(kStep);
                        mp1.cmatrixInitVal = (si == 0U);
                        mp1.unitFlag = useUnitFlag ? (isLastS1 ? 3U : 2U) : 0U;
                        Mmad(l0c1, l0a1, l0bCur, mp1);
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
                        ps.l0aBusy[1] = true;
                        SetFlag<HardEvent::M_MTE1>(bEv);
                        ps.l0bBusy[b] = true;
                        if (isLastS1) {
                            FixpipeOBlockFp16(oGm, l0c1, headOff + static_cast<uint64_t>(s1.qStart) * D,
                                              s1.curBr, Br, D, D, useUnitFlag, EVENT_ID1, 1U, ps);
                        }
                    }
                }
                if (kvResPair && !vCached) {
                    ps.lastVBh = (s0.curEffS == S) ? s0.bh : 0xFFFFFFFFU;
                }
                if (p1Busy[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
                if (p1Busy[1]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID6);
                if (ps.l1PBusy[0]) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3); ps.l1PBusy[0] = false; }
                if (ps.l1PBusy[1]) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4); ps.l1PBusy[1] = false; }
                if (!kvResPair) {
                    if (ps.l1KVBusy[0]) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1); ps.l1KVBusy[0] = false; }
                    if (ps.l1KVBusy[1]) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2); ps.l1KVBusy[1] = false; }
                }
                return;
            } else {
                // Drain BMM1 M_MTE1 L0A flags cleanly before Direct L2->L0A P; defer M_MTE2 wait until AFTER V[0] DMA!
                if (ps.l0aBusy[0]) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID0); ps.l0aBusy[0] = false; }
                if (ps.l0aBusy[1]) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID1); ps.l0aBusy[1] = false; }
                bool l0aMte2Busy[2] = {false, false};
                // 128 < D <= 256 (#12/#14): Direct L2->L0A P frees 64 KiB l1P -> FULL 8x64 KiB = 512 KiB L1-Resident V!
                // Both #12 (6x64K=384K) & #14 (8x64K=512K) achieve 100.0% L1 V residency with ZERO eviction & ZERO LoadNd2Nz(P)!
                constexpr uint32_t kBlk = 128U;
                constexpr uint32_t V_SLOT_ELEMS = 32768U; // 64 KiB = 128*256 halfs
                const bool firstIsS1 = kIsCausal && hasPair && (!isQuadMode);
                const FsStep& stA = firstIsS1 ? s1 : s0;
                const uint32_t slotA = isQuadMode ? (kIsCausal ? 0U : slot0) : (slot0 + (firstIsS1 ? 1U : 0U));
                const uint32_t flagA = isQuadMode ? 0U : slotA;
                const uint32_t actualSA = CeilAlignU(stA.curEffS, 16U);
                const uint32_t numStepsA = CeilDivU(actualSA, kBlk);
                uint32_t cachedV = numStepsA; // S <= 1024 -> numStepsA <= 8 -> 100% fits in 8x64 KiB = 512 KiB L1!
                const uint32_t dRight = D - 128U;
                const uint32_t dRightAlign = dAlign16 - 128U;

                LocalTensor<T> l1VBase(TPosition::B1, 0U, 8U * V_SLOT_ELEMS);

                // --- Pass 1: stA (100% contiguous V load into l1VBase[0..numStepsA-1] + direct L2->L0A P!) ---
                // Continuous aSlot ping-pong across stA -> stB so stB[0] overlaps stA's final Mmad(R) + Fixpipe(O)!
                uint32_t aSlot = 0U;
                {
                    const uint32_t kStep0 = (actualSA < kBlk) ? actualSA : kBlk;
                    const uint32_t validV0 = (stA.curEffS < kStep0) ? stA.curEffS : kStep0;
                    LoadVRowsPadded(l1VBase, vGm, headOff, 0U, validV0, kStep0, 0U, D, D);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                }
                CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FsFlagPReady(flagA));
                SetFlag<HardEvent::M_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::M_MTE2>(EVENT_ID0);
                {
                    const uint32_t kStep0 = (actualSA < kBlk) ? actualSA : kBlk;
                    const uint32_t gmCols0 = (stA.curQkBc < 128U) ? stA.curQkBc : 128U;
                    LoadDirectPFp16(l0a0, pWsGm, static_cast<uint64_t>(slotA) * pSlotElems, Br, kStep0, gmCols0);
                    SetFlag<HardEvent::MTE2_M>(EVENT_ID0);
                }
                if (!useUnitFlag) {
                    if (ps.l0cBusy[0]) { WaitFlag<HardEvent::FIX_M>(EVENT_ID0); ps.l0cBusy[0] = false; }
                    if (ps.l0cBusy[1]) { WaitFlag<HardEvent::FIX_M>(EVENT_ID1); ps.l0cBusy[1] = false; }
                }

                for (uint32_t si = 0U; si < numStepsA; ++si) {
                    const uint32_t kOff = si * kBlk;
                    const uint32_t kStep = (actualSA - kOff < kBlk) ? (actualSA - kOff) : kBlk;
                    const bool isLastS = (si + 1U == numStepsA);
                    const uint32_t b = si & 1U;
                    const uint32_t ab = aSlot & 1U;
                    const TEventID vEv = (b == 0U) ? EVENT_ID1 : EVENT_ID2;
                    const TEventID aEv = (ab == 0U) ? EVENT_ID0 : EVENT_ID1;

                    if (!isLastS) {
                        const uint32_t nxtSi = si + 1U;
                        const uint32_t nxtOff = kOff + kBlk;
                        const uint32_t nxtStep = (actualSA - nxtOff < kBlk) ? (actualSA - nxtOff) : kBlk;
                        const uint32_t nxtValid = (stA.curEffS - nxtOff < nxtStep) ? (stA.curEffS - nxtOff) : nxtStep;
                        const uint32_t nb = b ^ 1U;
                        const uint32_t nab = ab ^ 1U;
                        const TEventID nxtAEv = (nab == 0U) ? EVENT_ID0 : EVENT_ID1;
                        const TEventID nxtVEv = (nb == 0U) ? EVENT_ID1 : EVENT_ID2;

                        // Issue V[si+1] immediately (no M_MTE2 dependency!) unless nab is already free;
                        // when nab is free, issue fast L2 P[si+1] first, else issue V[si+1] first so MTE2 never idles!
                        if (!l0aMte2Busy[nab]) {
                            const uint32_t nxtGmCols = (stA.curQkBc - nxtOff < 128U) ? (stA.curQkBc - nxtOff) : 128U;
                            LoadDirectPFp16((nab == 0U) ? l0a0 : l0a1, pWsGm,
                                            static_cast<uint64_t>(slotA) * pSlotElems + static_cast<uint64_t>(nxtOff) * Br,
                                            Br, nxtStep, nxtGmCols);
                            SetFlag<HardEvent::MTE2_M>(nxtAEv);
                            GlobalTensor<T>& vSrcA = (kIsCausal && nxtOff >= noL2KeyStart) ? vGmNoL2 : vGm;
                            LoadVRowsPadded(l1VBase[nxtSi * V_SLOT_ELEMS], vSrcA, headOff, nxtOff, nxtValid, nxtStep, 0U, D, D);
                            SetFlag<HardEvent::MTE2_MTE1>(nxtVEv);
                        } else {
                            GlobalTensor<T>& vSrcA = (kIsCausal && nxtOff >= noL2KeyStart) ? vGmNoL2 : vGm;
                            LoadVRowsPadded(l1VBase[nxtSi * V_SLOT_ELEMS], vSrcA, headOff, nxtOff, nxtValid, nxtStep, 0U, D, D);
                            SetFlag<HardEvent::MTE2_MTE1>(nxtVEv);
                            WaitFlag<HardEvent::M_MTE2>(nxtAEv);
                            l0aMte2Busy[nab] = false;
                            const uint32_t nxtGmCols = (stA.curQkBc - nxtOff < 128U) ? (stA.curQkBc - nxtOff) : 128U;
                            LoadDirectPFp16((nab == 0U) ? l0a0 : l0a1, pWsGm,
                                            static_cast<uint64_t>(slotA) * pSlotElems + static_cast<uint64_t>(nxtOff) * Br,
                                            Br, nxtStep, nxtGmCols);
                            SetFlag<HardEvent::MTE2_M>(nxtAEv);
                        }
                    }

                    if (kStep != ps.lastRightFmat) {
                        if (ps.lastRightFmat != 0U) PipeBarrier<PIPE_ALL>();
                        SetFmatrix(1U, static_cast<uint16_t>(kStep), padList, FmatrixMode::FMATRIX_RIGHT);
                        ps.lastRightFmat = kStep;
                    }
                    WaitFlag<HardEvent::MTE2_MTE1>(vEv);

                    if ((pu.count == 1U) && (numStepsA <= 7U) && nxtPu.valid &&
                        (si == ((numStepsA >= 2U) ? (numStepsA - 2U) : 0U))) {
                        const bool nxtFirstS1 = kIsCausal && nxtPu.hasPair && (!isQuadMode);
                        const FsStep& stNxtA = nxtFirstS1 ? nxtPu.s1 : nxtPu.s0;
                        LocalTensor<T> l1QNxt(TPosition::A1, 458752U, 32768U);
                        LoadNd2Nz(l1QNxt, qGm,
                                  static_cast<uint64_t>(stNxtA.bh) * headStride + static_cast<uint64_t>(stNxtA.qStart) * D,
                                  stNxtA.curBr, D, D, Br);
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                        nxtPrefetchedOut = true;
                    }

                    LocalTensor<T>& l0a = (ab == 0U) ? l0a0 : l0a1;
                    if (ps.l0bBusy[0]) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID5); ps.l0bBusy[0] = false; }

                    LoadData3DParamsV2Pro ldVL;
                    ldVL.channelSize = 128U;
                    ldVL.extConfig = (static_cast<uint64_t>(kStep) << 16U) | 128ULL;
                    ldVL.fMatrixCtrl = true;
                    LoadData<T>(l0b0, l1VBase[si * V_SLOT_ELEMS], ldVL);
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID5);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID5);
                    WaitFlag<HardEvent::MTE2_M>(aEv);

                    MmadParams mpL{};
                    mpL.m = static_cast<uint16_t>(Br);
                    mpL.n = 128U;
                    mpL.k = static_cast<uint16_t>(kStep);
                    mpL.cmatrixInitVal = (si == 0U);
                    mpL.unitFlag = useUnitFlag ? (isLastS ? 3U : 2U) : 0U;
                    Mmad(l0c0, l0a, l0b0, mpL);
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
                    ps.l0bBusy[0] = true;
                    if (isLastS) {
                        FixpipeOBlockFp16(oGm, l0c0, headOff + static_cast<uint64_t>(stA.qStart) * D,
                                          stA.curBr, Br, 128U, D, useUnitFlag, EVENT_ID0, 0U, ps);
                    }

                    if (ps.l0bBusy[1]) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID6); ps.l0bBusy[1] = false; }
                    LoadData3DParamsV2Pro ldVR;
                    ldVR.channelSize = static_cast<uint16_t>(dRightAlign);
                    ldVR.extConfig = (static_cast<uint64_t>(kStep) << 16U) | static_cast<uint64_t>(dRightAlign);
                    ldVR.fMatrixCtrl = true;
                    LoadData<T>(l0b1, l1VBase[si * V_SLOT_ELEMS + kStep * 128U], ldVR);
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID6);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID6);

                    MmadParams mpR{};
                    mpR.m = static_cast<uint16_t>(Br);
                    mpR.n = static_cast<uint16_t>(dRightAlign);
                    mpR.k = static_cast<uint16_t>(kStep);
                    mpR.cmatrixInitVal = (si == 0U);
                    mpR.unitFlag = useUnitFlag ? (isLastS ? 3U : 2U) : 0U;
                    Mmad(l0c1, l0a, l0b1, mpR);
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
                    ps.l0bBusy[1] = true;
                    SetFlag<HardEvent::M_MTE2>(aEv);
                    l0aMte2Busy[ab] = true;
                    ++aSlot;
                }
                FixpipeOBlockFp16(oGm, l0c1, headOff + static_cast<uint64_t>(stA.qStart) * D + 128U,
                                  stA.curBr, Br, dRight, D, useUnitFlag, EVENT_ID1, 1U, ps);

                // --- Pass 2..count: stB (reads V[0..cachedV-1] 100% FROM L1, extra V[cachedV..7] into free L1 slots!) ---
                uint32_t quadChunkOff = CeilDivU(stA.curQkBc, 128U);
                for (uint32_t sub = 1U; sub < pu.count; ++sub) {
                    const FsStep stBVal = isQuadMode
                                        ? GetQuadSubStep(pu, sub, S, Br, kIsCausal ? 1U : 0U, 0U)
                                        : ((sub == 1U) ? (firstIsS1 ? s0 : s1) : pu.s2);
                    const FsStep& stB = stBVal;
                    const uint32_t slotB = isQuadMode
                                         ? (kIsCausal ? quadChunkOff : (slot0 + sub))
                                         : (slot0 + ((sub == 1U) ? (firstIsS1 ? 0U : 1U) : 2U));
                    const uint32_t flagB = isQuadMode ? ((sub < 6U) ? sub : (sub - 6U)) : slotB;
                    const uint32_t actualSB = CeilAlignU(stB.curEffS, 16U);
                    const uint32_t numStepsB = CeilDivU(actualSB, kBlk);
                    CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FsFlagPReady(flagB));
                    {
                        const uint32_t ab0 = aSlot & 1U;
                        const TEventID aEv0 = (ab0 == 0U) ? EVENT_ID0 : EVENT_ID1;
                        const uint32_t kStep0 = (actualSB < kBlk) ? actualSB : kBlk;
                        const uint32_t gmCols0 = (stB.curQkBc < 128U) ? stB.curQkBc : 128U;
                        if (l0aMte2Busy[ab0]) { WaitFlag<HardEvent::M_MTE2>(aEv0); l0aMte2Busy[ab0] = false; }
                        LoadDirectPFp16((ab0 == 0U) ? l0a0 : l0a1, pWsGm, static_cast<uint64_t>(slotB) * pSlotElems, Br, kStep0, gmCols0);
                        SetFlag<HardEvent::MTE2_M>(aEv0);
                    }
                    if (!useUnitFlag) {
                        if (ps.l0cBusy[0]) { WaitFlag<HardEvent::FIX_M>(EVENT_ID0); ps.l0cBusy[0] = false; }
                        if (ps.l0cBusy[1]) { WaitFlag<HardEvent::FIX_M>(EVENT_ID1); ps.l0cBusy[1] = false; }
                    }

                    for (uint32_t si = 0U; si < numStepsB; ++si) {
                        const uint32_t kOff = si * kBlk;
                        const uint32_t kStep = (actualSB - kOff < kBlk) ? (actualSB - kOff) : kBlk;
                        const bool isLastS = (si + 1U == numStepsB);
                        const uint32_t b = si & 1U;
                        const uint32_t ab = aSlot & 1U;
                        const bool isCached = (si < cachedV);
                        const TEventID vEv = (b == 0U) ? EVENT_ID1 : EVENT_ID2;
                        const TEventID aEv = (ab == 0U) ? EVENT_ID0 : EVENT_ID1;

                        if (!isLastS) {
                            const uint32_t nxtSi = si + 1U;
                            const uint32_t nxtOff = kOff + kBlk;
                            const uint32_t nxtStep = (actualSB - nxtOff < kBlk) ? (actualSB - nxtOff) : kBlk;
                            const uint32_t nb = b ^ 1U;
                            const uint32_t nab = ab ^ 1U;
                            const TEventID nxtAEv = (nab == 0U) ? EVENT_ID0 : EVENT_ID1;
                            if (nxtSi >= cachedV) {
                                const uint32_t nxtValid = (stB.curEffS - nxtOff < nxtStep) ? (stB.curEffS - nxtOff) : nxtStep;
                                const TEventID nxtVEv = (nb == 0U) ? EVENT_ID1 : EVENT_ID2;
                                GlobalTensor<T>& vSrcB = (kIsCausal && nxtOff >= noL2KeyStart) ? vGmNoL2 : vGm;
                                LoadVRowsPadded(l1VBase[nxtSi * V_SLOT_ELEMS], vSrcB, headOff, nxtOff, nxtValid, nxtStep, 0U, D, D);
                                SetFlag<HardEvent::MTE2_MTE1>(nxtVEv);
                            }
                            if (l0aMte2Busy[nab]) { WaitFlag<HardEvent::M_MTE2>(nxtAEv); l0aMte2Busy[nab] = false; }
                            const uint32_t nxtGmCols = (stB.curQkBc - nxtOff < 128U) ? (stB.curQkBc - nxtOff) : 128U;
                            LoadDirectPFp16((nab == 0U) ? l0a0 : l0a1, pWsGm,
                                            static_cast<uint64_t>(slotB) * pSlotElems + static_cast<uint64_t>(nxtOff) * Br,
                                            Br, nxtStep, nxtGmCols);
                            SetFlag<HardEvent::MTE2_M>(nxtAEv);
                        }

                        if (kStep != ps.lastRightFmat) {
                            if (ps.lastRightFmat != 0U) PipeBarrier<PIPE_ALL>();
                            SetFmatrix(1U, static_cast<uint16_t>(kStep), padList, FmatrixMode::FMATRIX_RIGHT);
                            ps.lastRightFmat = kStep;
                        }
                        if (!isCached) WaitFlag<HardEvent::MTE2_MTE1>(vEv);

                        if ((sub + 1U == pu.count) && (cachedV <= 7U) && (numStepsB <= 7U) && nxtPu.valid &&
                            (si == ((numStepsB >= 2U) ? (numStepsB - 2U) : 0U))) {
                            const bool nxtFirstS1 = kIsCausal && nxtPu.hasPair && (!isQuadMode);
                            const FsStep& stNxtA = nxtFirstS1 ? nxtPu.s1 : nxtPu.s0;
                            LocalTensor<T> l1QNxt(TPosition::A1, 458752U, 32768U);
                            LoadNd2Nz(l1QNxt, qGm,
                                      static_cast<uint64_t>(stNxtA.bh) * headStride + static_cast<uint64_t>(stNxtA.qStart) * D,
                                      stNxtA.curBr, D, D, Br);
                            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                            nxtPrefetchedOut = true;
                        }

                        LocalTensor<T>& l0a = (ab == 0U) ? l0a0 : l0a1;
                        if (ps.l0bBusy[0]) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID5); ps.l0bBusy[0] = false; }

                        LoadData3DParamsV2Pro ldVL;
                        ldVL.channelSize = 128U;
                        ldVL.extConfig = (static_cast<uint64_t>(kStep) << 16U) | 128ULL;
                        ldVL.fMatrixCtrl = true;
                        LoadData<T>(l0b0, l1VBase[si * V_SLOT_ELEMS], ldVL);
                        SetFlag<HardEvent::MTE1_M>(EVENT_ID5);
                        WaitFlag<HardEvent::MTE1_M>(EVENT_ID5);
                        WaitFlag<HardEvent::MTE2_M>(aEv);

                        MmadParams mpL{};
                        mpL.m = static_cast<uint16_t>(Br);
                        mpL.n = 128U;
                        mpL.k = static_cast<uint16_t>(kStep);
                        mpL.cmatrixInitVal = (si == 0U);
                        mpL.unitFlag = useUnitFlag ? (isLastS ? 3U : 2U) : 0U;
                        Mmad(l0c0, l0a, l0b0, mpL);
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
                        ps.l0bBusy[0] = true;
                        if (isLastS) {
                            FixpipeOBlockFp16(oGm, l0c0, headOff + static_cast<uint64_t>(stB.qStart) * D,
                                              stB.curBr, Br, 128U, D, useUnitFlag, EVENT_ID0, 0U, ps);
                        }

                        if (ps.l0bBusy[1]) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID6); ps.l0bBusy[1] = false; }
                        LoadData3DParamsV2Pro ldVR;
                        ldVR.channelSize = static_cast<uint16_t>(dRightAlign);
                        ldVR.extConfig = (static_cast<uint64_t>(kStep) << 16U) | static_cast<uint64_t>(dRightAlign);
                        ldVR.fMatrixCtrl = true;
                        LoadData<T>(l0b1, l1VBase[si * V_SLOT_ELEMS + kStep * 128U], ldVR);
                        SetFlag<HardEvent::MTE1_M>(EVENT_ID6);
                        WaitFlag<HardEvent::MTE1_M>(EVENT_ID6);

                        MmadParams mpR{};
                        mpR.m = static_cast<uint16_t>(Br);
                        mpR.n = static_cast<uint16_t>(dRightAlign);
                        mpR.k = static_cast<uint16_t>(kStep);
                        mpR.cmatrixInitVal = (si == 0U);
                        mpR.unitFlag = useUnitFlag ? (isLastS ? 3U : 2U) : 0U;
                        Mmad(l0c1, l0a, l0b1, mpR);
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
                        ps.l0bBusy[1] = true;
                        SetFlag<HardEvent::M_MTE2>(aEv);
                        l0aMte2Busy[ab] = true;
                        ++aSlot;
                    }
                    FixpipeOBlockFp16(oGm, l0c1, headOff + static_cast<uint64_t>(stB.qStart) * D + 128U,
                                      stB.curBr, Br, dRight, D, useUnitFlag, EVENT_ID1, 1U, ps);
                    quadChunkOff += CeilDivU(stB.curQkBc, 128U);
                    if (numStepsB > cachedV) {
                        cachedV = numStepsB;
                    }
                }
                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
                if (nxtPu.valid && !nxtPrefetchedOut) {
                    const bool nxtFirstS1 = kIsCausal && nxtPu.hasPair && (!isQuadMode);
                    const FsStep& stNxtA = nxtFirstS1 ? nxtPu.s1 : nxtPu.s0;
                    LocalTensor<T> l1QNxt(TPosition::A1, 458752U, 32768U);
                    LoadNd2Nz(l1QNxt, qGm,
                              static_cast<uint64_t>(stNxtA.bh) * headStride + static_cast<uint64_t>(stNxtA.qStart) * D,
                              stNxtA.curBr, D, D, Br);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                    nxtPrefetchedOut = true;
                }

                // Handoff L0A ownership back from BMM2 (PIPE_MTE2) -> next BMM1 (PIPE_MTE1)!
                if (l0aMte2Busy[0]) WaitFlag<HardEvent::M_MTE2>(EVENT_ID0);
                if (l0aMte2Busy[1]) WaitFlag<HardEvent::M_MTE2>(EVENT_ID1);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
                ps.l0aBusy[0] = true;
                ps.l0aBusy[1] = true;
            }
        }
    }

    // Stage C: FP32 L1-Cached Contiguous K/V Multi-Q Engine (keeps BMM1 N=128 intact + ldK4 Lever-5 Half-M!):
    // - [448K..512K) is dedicated to l1Q0 (untouched by BMM2 [0..448K)!) so next unit's Cold-HBM Q prefetches 100% under BMM2!
    // - D <= 128 (#08/#13): BMM1 6x64K l1K [0..384K) + l1Q1 [384K..448K) + l1Q0 [448K..512K); BMM2 2x32K l1P + 12x32K l1V [64K..448K)
    // - 128 < D <= 256 (#15): BMM1 3x128K l1K [0..384K) + l1QR [384K..448K) + l1QL [448K..512K); BMM2 2x32K l1P + 6x64K l1V [64K..448K)
    template <bool kIsCausal>
    static __aicore__ __attribute__((always_inline)) inline void PrefetchPairFirstQFp32(
        const FsPairUnit& pu, uint32_t Br, uint32_t D, uint32_t dAlignC0, uint64_t headStride,
        GlobalTensor<T>& qGm, AicPipeState& ps) {
        if constexpr (!std::is_same_v<T, half>) {
            const bool swapFirstTwo = kIsCausal && (pu.count == 2U);
            const FsStep& st0 = swapFirstTwo ? pu.s1 : pu.s0;
            const uint32_t qCols0 = (dAlignC0 > 128U) ? 128U : D;
            LocalTensor<T> l1Q0(TPosition::A1, 458752U, 16384U);
            if (ps.l1QBusy[0]) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0); ps.l1QBusy[0] = false; }
            LoadNd2Nz(l1Q0, qGm, static_cast<uint64_t>(st0.bh) * headStride + static_cast<uint64_t>(st0.qStart) * D,
                      st0.curBr, qCols0, D, Br);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        }
    }

    template <bool kIsCausal, bool kDualD>
    static __aicore__ __attribute__((always_inline)) inline void ComputeBmm1PairFp32(
        const FsPairUnit& pu, uint32_t slotBase, bool q0Prefetched, bool useUnitFlag, uint32_t hasMask,
        uint32_t S, uint32_t Br, uint32_t D, uint32_t dAlignC0, uint64_t headStride, uint32_t sSlotElems,
        GlobalTensor<T>& qGm, GlobalTensor<T>& kGm, GlobalTensor<T>& kGmNoL2, uint32_t noL2KeyStart,
        GlobalTensor<T>& sWsGm,
        LocalTensor<T>& l0a0, LocalTensor<T>& l0a1,
        LocalTensor<T>& l0b0, LocalTensor<T>& l0b1,
        LocalTensor<float>& l0c0, LocalTensor<float>& l0c1,
        AicPipeState& ps) {
        if constexpr (!std::is_same_v<T, half>) {
            (void)kGmNoL2; (void)noL2KeyStart;
            constexpr uint32_t kTileMax = 64U;
            const bool swapFirstTwo = kIsCausal && (pu.count == 2U);
            const FsStep& st0 = swapFirstTwo ? pu.s1 : pu.s0;
            const uint64_t headOff = static_cast<uint64_t>(st0.bh) * headStride;
            constexpr bool dualD = kDualD;
            const uint32_t dRightQ = dualD ? (D - 128U) : 0U;
            const uint32_t dRightAlignC0 = dualD ? (dAlignC0 - 128U) : 0U;
            constexpr uint32_t kSlots = dualD ? 3U : 6U;
            constexpr uint32_t kSlotElems = dualD ? 32768U : 16384U;
            constexpr uint32_t pongBase = kSlots - 2U;
            const uint32_t numChunksA = CeilDivU(st0.curQkBc, 128U);
            const uint32_t cachedChunks = (numChunksA <= kSlots) ? numChunksA : pongBase;

            LocalTensor<T> l1KBase(TPosition::B1, 0U, kSlots * kSlotElems);       // [0..384K)
            LocalTensor<T> l1Q1(TPosition::A1, 393216U, 16384U);                  // [384K..448K): Q_odd (!dualD) or Q_right (dualD)
            LocalTensor<T> l1Q0(TPosition::A1, 458752U, 16384U);                  // [448K..512K): Q_even (!dualD) or Q_left (dualD)

            if (!q0Prefetched) {
                PrefetchPairFirstQFp32<kIsCausal>(pu, Br, D, dAlignC0, headStride, qGm, ps);
            }

            for (uint32_t sub = 0U; sub < pu.count; ++sub) {
                const FsStep stVal = (sub == 0U) ? (swapFirstTwo ? pu.s1 : pu.s0)
                                   : ((sub == 1U) ? (swapFirstTwo ? pu.s0 : pu.s1)
                                                  : ((sub == 2U) ? pu.s2 : MakeFsStep(pu.s0.round, pu.s0.bh, sub, S, Br, 0U, hasMask)));
                const FsStep& st = stVal;
                const uint32_t slot = slotBase + ((sub == 0U) ? (swapFirstTwo ? 1U : 0U)
                                                : ((sub == 1U) ? (swapFirstTwo ? 0U : 1U) : sub));
                const uint32_t qkBc = st.curQkBc;
                const uint32_t numChunks = CeilDivU(qkBc, 128U);
                const bool useHalfMDiag = kIsCausal && IsHalfMDiagStep(st, S, D, Br, 1U, hasMask);
                const uint32_t qSubBuf = sub & 1U;
                const TEventID qSubEv = (qSubBuf == 0U) ? EVENT_ID0 : EVENT_ID5;
                LocalTensor<T>& l1QSub = (qSubBuf == 0U) ? l1Q0 : l1Q1;

                if (sub == 0U) {
                    const uint32_t cols0 = (qkBc < 128U) ? qkBc : 128U;
                    const uint32_t validK0 = (st.curEffS < cols0) ? st.curEffS : cols0;
                    LoadNd2Nz(l1KBase, kGm, headOff, validK0, D, D, cols0);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                }

                if (dualD) {
                    // Issue Q_right [curBr, D-128] into l1Q1 ONLY after K chunks when ci==0, or right after K[0]
                    if (ps.l1QBusy[1]) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5); ps.l1QBusy[1] = false; }
                    LoadNd2Nz(l1Q1, qGm, headOff + static_cast<uint64_t>(st.qStart) * D + 128U, st.curBr, dRightQ, D, Br);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
                }

                bool kSlotBusy[2] = {false, false};
                bool qRightWaited = false;
                uint32_t abBuf = 0U;
                for (uint32_t ci = 0U; ci < numChunks; ++ci) {
                    const uint32_t kCol = ci * 128U;
                    const uint32_t chunkCols = (qkBc - kCol < 128U) ? (qkBc - kCol) : 128U;
                    const bool isCached = (sub > 0U) && (ci < cachedChunks);
                    const uint32_t curSlotK = (ci < cachedChunks) ? ci
                                            : ((numChunksA > kSlots) ? (pongBase + ((ci - pongBase) & 1U))
                                                                     : ((ci < kSlots) ? ci : (ci & 1U)));
                    const uint32_t eb = curSlotK & 1U;
                    const TEventID kvEv = (eb == 0U) ? EVENT_ID1 : EVENT_ID2;
                    const uint32_t cOutBuf = ci & 1U;
                    LocalTensor<float>& l0cCur = (cOutBuf == 0U) ? l0c0 : l0c1;
                    const TEventID fixEv = (cOutBuf == 0U) ? EVENT_ID0 : EVENT_ID1;
                    const bool needReleaseK = (ci >= cachedChunks) ||
                                              ((sub > 0U) && (numChunksA <= kSlots) && (numChunks > kSlots) && (ci < 2U));

                    if (ci + 1U < numChunks) {
                        const uint32_t nxtCi = ci + 1U;
                        const bool nxtCached = (sub > 0U) && (nxtCi < cachedChunks);
                        if (!nxtCached) {
                            const uint32_t nxtCol = nxtCi * 128U;
                            const uint32_t nxtCols = (qkBc - nxtCol < 128U) ? (qkBc - nxtCol) : 128U;
                            const uint32_t nxtValid = (st.curEffS > nxtCol)
                                                    ? ((st.curEffS - nxtCol < nxtCols) ? (st.curEffS - nxtCol) : nxtCols) : 1U;
                            const uint32_t nxtSlotK = (nxtCi < cachedChunks) ? nxtCi
                                                    : ((numChunksA > kSlots) ? (pongBase + ((nxtCi - pongBase) & 1U))
                                                                             : ((nxtCi < kSlots) ? nxtCi : (nxtCi & 1U)));
                            const uint32_t neb = nxtSlotK & 1U;
                            const TEventID nxtEv = (neb == 0U) ? EVENT_ID1 : EVENT_ID2;
                            if (kSlotBusy[neb]) { WaitFlag<HardEvent::MTE1_MTE2>(nxtEv); kSlotBusy[neb] = false; }
                            GlobalTensor<T>& kSrc = (kIsCausal && dualD && nxtCol >= noL2KeyStart) ? kGmNoL2 : kGm;
                            LoadNd2Nz(l1KBase[nxtSlotK * kSlotElems], kSrc,
                                      headOff + static_cast<uint64_t>(nxtCol) * D, nxtValid, D, D, nxtCols);
                            SetFlag<HardEvent::MTE2_MTE1>(nxtEv);
                        }
                    }

                    if (ci == 0U) WaitFlag<HardEvent::MTE2_MTE1>(dualD ? EVENT_ID0 : qSubEv);
                    if (!isCached) WaitFlag<HardEvent::MTE2_MTE1>(kvEv);

                    // !dualD: once the FINAL K chunk of current sub is in L1 (MTE2 now 100% idle!),
                    // prefetch next sub-pass's Q into opposite l1Q slot so it overlaps final-chunk Mmad + Fixpipe!
                    if ((!dualD) && (ci + 1U == numChunks) && (sub + 1U < pu.count)) {
                        const FsStep stNxtVal = (sub == 0U) ? (swapFirstTwo ? pu.s0 : pu.s1)
                                              : ((sub == 1U) ? pu.s2 : MakeFsStep(pu.s0.round, pu.s0.bh, sub + 1U, S, Br, 0U, hasMask));
                        const FsStep& stNxt = stNxtVal;
                        const uint32_t nxtQBuf = qSubBuf ^ 1U;
                        const TEventID nxtQEv = (nxtQBuf == 0U) ? EVENT_ID0 : EVENT_ID5;
                        if (ps.l1QBusy[nxtQBuf]) { WaitFlag<HardEvent::MTE1_MTE2>(nxtQEv); ps.l1QBusy[nxtQBuf] = false; }
                        LoadNd2Nz((nxtQBuf == 0U) ? l1Q0 : l1Q1, qGm,
                                  headOff + static_cast<uint64_t>(stNxt.qStart) * D, stNxt.curBr, D, D, Br);
                        SetFlag<HardEvent::MTE2_MTE1>(nxtQEv);
                    }

                    if constexpr (kIsCausal) {
                        if (useHalfMDiag && (ci + 1U == numChunks)) {
#pragma clang loop unroll(disable)
                            for (uint32_t halfIdx = 0U; halfIdx < 2U; ++halfIdx) {
                                const uint32_t mStart = (halfIdx == 0U) ? 0U : 64U;
                                const uint32_t mCur = (halfIdx == 0U) ? 128U : 64U;
                                const uint32_t cBuf = (halfIdx == 0U) ? cOutBuf : (cOutBuf ^ 1U);
                                LocalTensor<float>& l0cHalf = (cBuf == 0U) ? l0c0 : l0c1;
                                const TEventID fixEvHalf = (cBuf == 0U) ? EVENT_ID0 : EVENT_ID1;

                                for (uint32_t dOff = 0U; dOff < dAlignC0; dOff += kTileMax) {
                                    const uint32_t kStep = (dAlignC0 - dOff < kTileMax) ? (dAlignC0 - dOff) : kTileMax;
                                    const uint32_t kC0 = kStep / C0_SIZE;
                                    const bool isLastD = (dOff + kTileMax >= dAlignC0);
                                    if (dualD && dOff == 128U && !qRightWaited) {
                                        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
                                        qRightWaited = true;
                                    }
                                    LocalTensor<T>& l0a = (abBuf == 0U) ? l0a0 : l0a1;
                                    LocalTensor<T>& l0b = (abBuf == 0U) ? l0b0 : l0b1;
                                    const TEventID aEv = (abBuf == 0U) ? EVENT_ID0 : EVENT_ID1;
                                    const TEventID bEv = (abBuf == 0U) ? EVENT_ID5 : EVENT_ID6;
                                    const TEventID mEv = (abBuf == 0U) ? EVENT_ID0 : EVENT_ID1;

                                    if (ps.l0aBusy[abBuf]) { WaitFlag<HardEvent::M_MTE1>(aEv); ps.l0aBusy[abBuf] = false; }
                                    if (ps.l0bBusy[abBuf]) { WaitFlag<HardEvent::M_MTE1>(bEv); ps.l0bBusy[abBuf] = false; }

                                    LoadData3DParamsV2Pro ldQ;
                                    ldQ.channelSize = static_cast<uint16_t>(dualD ? ((dOff < 128U) ? 128U : dRightAlignC0) : dAlignC0);
                                    ldQ.extConfig = (static_cast<uint64_t>(mStart) << 48U) |
                                                    (static_cast<uint64_t>(dualD ? (dOff & 64U) : dOff) << 32U) |
                                                    (static_cast<uint64_t>(mCur) << 16U) |
                                                    static_cast<uint64_t>(kStep);
                                    ldQ.fMatrixCtrl = false;
                                    LoadData<T>(l0a, dualD ? ((dOff < 128U) ? l1Q0 : l1Q1) : l1QSub, ldQ);

                                    if (dualD && halfIdx == 1U && dOff == 64U) {
                                        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                                        ps.l1QBusy[0] = true;
                                        if (sub + 1U < pu.count) {
                                            const FsStep& stNxt = (sub == 0U) ? (swapFirstTwo ? pu.s0 : pu.s1) : pu.s2;
                                            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                                            ps.l1QBusy[0] = false;
                                            LoadNd2Nz(l1Q0, qGm, headOff + static_cast<uint64_t>(stNxt.qStart) * D, stNxt.curBr, 128U, D, Br);
                                            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                                        }
                                    }

                                    LoadData2DParams ldK4(0U, 4U, 1U, 0U, 0U, false, 0U);
                                    const uint32_t c0Base = dOff / C0_SIZE;
                                    for (uint32_t c0 = 0U; c0 < kC0; ++c0) {
                                        LoadData(l0b[c0 * 64U * C0_SIZE],
                                                 l1KBase[curSlotK * kSlotElems + (c0Base + c0) * 128U * C0_SIZE + halfIdx * 64U * C0_SIZE],
                                                 ldK4);
                                    }

                                    if (halfIdx == 1U && isLastD) {
                                        if (needReleaseK) {
                                            SetFlag<HardEvent::MTE1_MTE2>(kvEv);
                                            kSlotBusy[eb] = true;
                                        }
                                        if (dualD) {
                                            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
                                            ps.l1QBusy[1] = true;
                                        } else {
                                            SetFlag<HardEvent::MTE1_MTE2>(qSubEv);
                                            ps.l1QBusy[qSubBuf] = true;
                                        }
                                    }

                                    SetFlag<HardEvent::MTE1_M>(mEv);
                                    WaitFlag<HardEvent::MTE1_M>(mEv);
                                    if (dOff == 0U && !useUnitFlag && ps.l0cBusy[cBuf]) {
                                        WaitFlag<HardEvent::FIX_M>(fixEvHalf);
                                        ps.l0cBusy[cBuf] = false;
                                    }

                                    MmadParams mp{};
                                    mp.m = static_cast<uint16_t>(mCur);
                                    mp.n = 64U;
                                    mp.k = static_cast<uint16_t>(kStep);
                                    mp.cmatrixInitVal = (dOff == 0U);
                                    mp.unitFlag = useUnitFlag ? (isLastD ? 3U : 2U) : 0U;
                                    Mmad(l0cHalf, l0a, l0b, mp);

                                    SetFlag<HardEvent::M_MTE1>(aEv);
                                    SetFlag<HardEvent::M_MTE1>(bEv);
                                    ps.l0aBusy[abBuf] = true;
                                    ps.l0bBusy[abBuf] = true;
                                    abBuf ^= 1U;
                                }

                                const uint64_t sHalfGmOff = static_cast<uint64_t>(slot) * sSlotElems +
                                                            static_cast<uint64_t>(kCol) * Br +
                                                            ((halfIdx == 0U) ? 0ULL : (128ULL * 64ULL));
                                if (useUnitFlag) {
                                    DataCopyCO12DstParams fpS{};
                                    fpS.nz2ndEn = true;
                                    fpS.nSize = 64U;
                                    fpS.mSize = static_cast<uint16_t>(mCur);
                                    fpS.srcStride = static_cast<uint16_t>(mCur);
                                    fpS.dstStride = 64U;
                                    fpS.quantPre = QuantMode_t::NoQuant;
                                    fpS.unitFlag = 3U;
                                    DataCopy<float, float>(sWsGm[sHalfGmOff], l0cHalf, fpS);
                                } else {
                                    FixpipeParamsV220 fpS{};
                                    fpS.nSize = 64U;
                                    fpS.mSize = static_cast<uint16_t>(mCur);
                                    fpS.srcStride = static_cast<uint16_t>(mCur);
                                    fpS.dstStride = 64U;
                                    fpS.quantPre = QuantMode_t::NoQuant;
                                    fpS.unitFlag = 0U;
                                    SetFlag<HardEvent::M_FIX>(fixEvHalf);
                                    WaitFlag<HardEvent::M_FIX>(fixEvHalf);
                                    Fixpipe<T, float, CFG_ROW_MAJOR>(sWsGm[sHalfGmOff], l0cHalf, fpS);
                                    SetFlag<HardEvent::FIX_M>(fixEvHalf);
                                    ps.l0cBusy[cBuf] = true;
                                }
                            }
                            continue;
                        }
                    }

                    const uint32_t nFra = chunkCols >> 4U;
                    const bool qFitL0a = (!dualD) && (!useHalfMDiag);
                    for (uint32_t dOff = 0U; dOff < dAlignC0; dOff += kTileMax) {
                        const uint32_t kStep = (dAlignC0 - dOff < kTileMax) ? (dAlignC0 - dOff) : kTileMax;
                        const uint32_t kC0 = kStep / C0_SIZE;
                        const bool isLastD = (dOff + kTileMax >= dAlignC0);
                        if (dualD && dOff == 128U && !qRightWaited) {
                            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
                            qRightWaited = true;
                        }
                        const uint32_t aBuf = qFitL0a ? ((dOff == 0U) ? 0U : 1U) : abBuf;
                        LocalTensor<T>& l0a = (aBuf == 0U) ? l0a0 : l0a1;
                        LocalTensor<T>& l0b = (abBuf == 0U) ? l0b0 : l0b1;
                        const TEventID aEv = (aBuf == 0U) ? EVENT_ID0 : EVENT_ID1;
                        const TEventID bEv = (abBuf == 0U) ? EVENT_ID5 : EVENT_ID6;
                        const TEventID mEv = (abBuf == 0U) ? EVENT_ID0 : EVENT_ID1;

                        if (!qFitL0a || ci == 0U) {
                            if (ps.l0aBusy[aBuf]) { WaitFlag<HardEvent::M_MTE1>(aEv); ps.l0aBusy[aBuf] = false; }
                            LoadData3DParamsV2Pro ldQ;
                            ldQ.channelSize = static_cast<uint16_t>(dualD ? ((dOff < 128U) ? 128U : dRightAlignC0) : dAlignC0);
                            ldQ.extConfig = (static_cast<uint64_t>(dualD ? (dOff & 64U) : dOff) << 32U) |
                                            (static_cast<uint64_t>(Br) << 16U) |
                                            static_cast<uint64_t>(kStep);
                            ldQ.fMatrixCtrl = false;
                            LoadData<T>(l0a, dualD ? ((dOff < 128U) ? l1Q0 : l1Q1) : l1QSub, ldQ);
                            if (qFitL0a && isLastD) {
                                SetFlag<HardEvent::MTE1_MTE2>(qSubEv);
                                ps.l1QBusy[qSubBuf] = true;
                            }
                            if (dualD && (ci + 1U == numChunks) && dOff == 64U) {
                                SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                                ps.l1QBusy[0] = true;
                                if (sub + 1U < pu.count) {
                                    const FsStep& stNxt = (sub == 0U) ? (swapFirstTwo ? pu.s0 : pu.s1) : pu.s2;
                                    WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                                    ps.l1QBusy[0] = false;
                                    LoadNd2Nz(l1Q0, qGm, headOff + static_cast<uint64_t>(stNxt.qStart) * D, stNxt.curBr, 128U, D, Br);
                                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                                }
                            }
                        }
                        if (ps.l0bBusy[abBuf]) { WaitFlag<HardEvent::M_MTE1>(bEv); ps.l0bBusy[abBuf] = false; }
                        LoadData2DParams ldK(0U, static_cast<uint8_t>(kC0 * nFra), 1U, 0U, 0U, false, 0U);
                        LoadData(l0b, l1KBase[curSlotK * kSlotElems + dOff * chunkCols], ldK);

                        if (isLastD) {
                            if (needReleaseK) {
                                SetFlag<HardEvent::MTE1_MTE2>(kvEv);
                                kSlotBusy[eb] = true;
                            }
                            if (!qFitL0a && (ci + 1U == numChunks)) {
                                if (dualD) {
                                    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID5);
                                    ps.l1QBusy[1] = true;
                                } else {
                                    SetFlag<HardEvent::MTE1_MTE2>(qSubEv);
                                    ps.l1QBusy[qSubBuf] = true;
                                }
                            }
                        }

                        SetFlag<HardEvent::MTE1_M>(mEv);
                        WaitFlag<HardEvent::MTE1_M>(mEv);
                        if (dOff == 0U && !useUnitFlag && ps.l0cBusy[cOutBuf]) {
                            WaitFlag<HardEvent::FIX_M>(fixEv);
                            ps.l0cBusy[cOutBuf] = false;
                        }

                        MmadParams mp{};
                        mp.m = static_cast<uint16_t>(Br);
                        mp.n = static_cast<uint16_t>(chunkCols);
                        mp.k = static_cast<uint16_t>(kStep);
                        mp.cmatrixInitVal = (dOff == 0U);
                        mp.unitFlag = useUnitFlag ? (isLastD ? 3U : 2U) : 0U;
                        Mmad(l0cCur, l0a, l0b, mp);

                        if (!qFitL0a || (ci + 1U == numChunks)) {
                            SetFlag<HardEvent::M_MTE1>(aEv);
                            ps.l0aBusy[aBuf] = true;
                        }
                        SetFlag<HardEvent::M_MTE1>(bEv);
                        ps.l0bBusy[abBuf] = true;
                        abBuf ^= 1U;
                    }

                    const uint64_t sChunkGmOff = static_cast<uint64_t>(slot) * sSlotElems +
                                                 static_cast<uint64_t>(kCol) * Br;
                    if (useUnitFlag) {
                        DataCopyCO12DstParams fpS{};
                        fpS.nz2ndEn = true;
                        fpS.nSize = static_cast<uint16_t>(chunkCols);
                        fpS.mSize = static_cast<uint16_t>(Br);
                        fpS.srcStride = static_cast<uint16_t>(Br);
                        fpS.dstStride = chunkCols;
                        fpS.quantPre = QuantMode_t::NoQuant;
                        fpS.unitFlag = 3U;
                        DataCopy<float, float>(sWsGm[sChunkGmOff], l0cCur, fpS);
                    } else {
                        FixpipeParamsV220 fpS{};
                        fpS.nSize = static_cast<uint16_t>(chunkCols);
                        fpS.mSize = static_cast<uint16_t>(Br);
                        fpS.srcStride = static_cast<uint16_t>(Br);
                        fpS.dstStride = chunkCols;
                        fpS.quantPre = QuantMode_t::NoQuant;
                        fpS.unitFlag = 0U;
                        SetFlag<HardEvent::M_FIX>(fixEv);
                        WaitFlag<HardEvent::M_FIX>(fixEv);
                        Fixpipe<T, float, CFG_ROW_MAJOR>(sWsGm[sChunkGmOff], l0cCur, fpS);
                        SetFlag<HardEvent::FIX_M>(fixEv);
                        ps.l0cBusy[cOutBuf] = true;
                    }
                }

                if (kSlotBusy[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                if (kSlotBusy[1]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                PipeBarrier<PIPE_FIX>();
                CrossCoreSetFlag<CC_MODE, PIPE_FIX>(FsFlagSReady(slot));
            }

            if (ps.l1QBusy[0]) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0); ps.l1QBusy[0] = false; }
            if (ps.l1QBusy[1]) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID5); ps.l1QBusy[1] = false; }
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
        }
    }

    template <bool kIsCausal, bool kDualD>
    static __aicore__ __attribute__((always_inline)) inline void ComputeBmm2PairFp32(
        const FsPairUnit& pu, const FsPairUnit& nxtPu, uint32_t slotBase, bool useUnitFlag, uint32_t hasMask,
        uint32_t S, uint32_t Br, uint32_t D, uint32_t dAlignC0, uint32_t dAlign16, uint64_t headStride, uint32_t pSlotElems,
        GlobalTensor<T>& qGm, GlobalTensor<T>& pWsGm, GlobalTensor<T>& vGm, GlobalTensor<T>& vGmNoL2, uint32_t noL2KeyStart,
        GlobalTensor<T>& oGm,
        LocalTensor<T>& l0a0, LocalTensor<T>& l0a1,
        LocalTensor<T>& l0b0, LocalTensor<T>& l0b1,
        LocalTensor<float>& l0c0, LocalTensor<float>& l0c1,
        AicPipeState& ps, bool& nxtQ0PrefetchedOut) {
        if constexpr (!std::is_same_v<T, half>) {
            (void)vGmNoL2; (void)noL2KeyStart;
            nxtQ0PrefetchedOut = false;
            constexpr uint32_t kBlk = 64U;
            const bool swapFirstTwo = kIsCausal && (pu.count == 2U);
            const FsStep& st0 = swapFirstTwo ? pu.s1 : pu.s0;
            const uint64_t headOff = static_cast<uint64_t>(st0.bh) * headStride;
            constexpr bool dualD = kDualD;
            // For !dualD with S <= 640 (#08/#13): upgrade l1P0/l1P1 to 2x64 KiB [128,128] so EVERY pre-diag / non-causal
            // P chunk loads in 1 contiguous 64 KiB zero-stride burst! l1VBase [128K..448K) still caches all 10x32 KiB V slots!
            const bool wideP = (!dualD) && (S <= 640U);
            const uint32_t vSlots = dualD ? 6U : (wideP ? 10U : 12U);
            constexpr uint32_t vSlotElems = dualD ? 16384U : 8192U;
            const uint32_t pongBase = vSlots - 2U;
            const uint32_t actualSA = CeilAlignU(st0.curEffS, 16U);
            const uint32_t numStepsA = CeilDivU(actualSA, kBlk);
            const uint32_t cachedV = (numStepsA <= vSlots) ? numStepsA : pongBase;
            const uint32_t dRight = dualD ? (D - 128U) : 0U;
            const uint32_t dRightAlign = dualD ? (dAlign16 - 128U) : 0U;
            uint8_t padList[4] = {0, 0, 0, 0};

            LocalTensor<T> l1P0(TPosition::A1, 0U, wideP ? 16384U : 8192U);
            LocalTensor<T> l1P1(TPosition::A1, wideP ? 65536U : 32768U, wideP ? 16384U : 8192U);
            LocalTensor<T> l1VBase(TPosition::B1, wideP ? 131072U : 65536U, vSlots * vSlotElems);

            bool p0Prefetched = false;
            uint32_t p0Base = 0U;
            for (uint32_t sub = 0U; sub < pu.count; ++sub) {
                const FsStep stVal = (sub == 0U) ? (swapFirstTwo ? pu.s1 : pu.s0)
                                   : ((sub == 1U) ? (swapFirstTwo ? pu.s0 : pu.s1)
                                                  : ((sub == 2U) ? pu.s2 : MakeFsStep(pu.s0.round, pu.s0.bh, sub, S, Br, 0U, hasMask)));
                const FsStep& st = stVal;
                const uint32_t slot = slotBase + ((sub == 0U) ? (swapFirstTwo ? 1U : 0U)
                                                : ((sub == 1U) ? (swapFirstTwo ? 0U : 1U) : sub));
                const uint32_t qkBc = st.curQkBc;
                const uint32_t actualS = CeilAlignU(st.curEffS, 16U);
                const uint32_t numSteps = CeilDivU(actualS, kBlk);
                const bool useHalfMDiag = kIsCausal && IsHalfMDiagStep(st, S, D, Br, 1U, hasMask);
                const uint64_t pSlotBase = static_cast<uint64_t>(slot) * pSlotElems;
                const uint64_t oBase = headOff + static_cast<uint64_t>(st.qStart) * D;
                const uint32_t cBuf = (!useHalfMDiag && !dualD) ? (sub & 1U) : 0U;
                LocalTensor<float>& l0cSub = (cBuf == 0U) ? l0c0 : l0c1;
                const TEventID fixEvSub = (cBuf == 0U) ? EVENT_ID0 : EVENT_ID1;

                if (sub == 0U) {
                    const uint32_t kStep0 = (actualS < kBlk) ? actualS : kBlk;
                    const uint32_t validV0 = (st.curEffS < kStep0) ? st.curEffS : kStep0;
                    LoadVRowsPadded(l1VBase, vGm, headOff, 0U, validV0, kStep0, 0U, D, D);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                }

                if (!p0Prefetched) {
                    p0Base = 0U;
                    CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FsFlagPReady(slot));
                    if (ps.l1PBusy[0]) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3); ps.l1PBusy[0] = false; }
                    if (wideP) {
                        if (useHalfMDiag) {
                            const uint32_t loadCols0 = (0U < st.qStart) ? 128U : 64U;
                            LoadHalfMPChunk(l1P0, pWsGm, pSlotBase, st.qStart, qkBc, 0U, loadCols0, false);
                        } else {
                            const uint32_t loadCols0 = (actualS < 128U) ? actualS : 128U;
                            const uint32_t chunkCols0 = (qkBc < 128U) ? qkBc : 128U;
                            LoadNd2Nz(l1P0, pWsGm, pSlotBase, Br, loadCols0, chunkCols0, Br);
                        }
                    } else {
                        const uint32_t kStep0 = (actualS < kBlk) ? actualS : kBlk;
                        if (useHalfMDiag) {
                            LoadHalfMPChunk(l1P0, pWsGm, pSlotBase, st.qStart, qkBc, 0U, kStep0, false);
                        } else {
                            const uint32_t chunkCols0 = (qkBc < 128U) ? qkBc : 128U;
                            LoadNd2Nz(l1P0, pWsGm, pSlotBase, Br, kStep0, chunkCols0, Br);
                        }
                    }
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
                }
                p0Prefetched = false;

                if (!useUnitFlag && ps.l0cBusy[cBuf]) { WaitFlag<HardEvent::FIX_M>(fixEvSub); ps.l0cBusy[cBuf] = false; }
                if (!useUnitFlag && (useHalfMDiag || dualD) && ps.l0cBusy[1]) { WaitFlag<HardEvent::FIX_M>(EVENT_ID1); ps.l0cBusy[1] = false; }

                bool vSlotBusy[2] = {false, false};
                uint32_t bBuf = 0U;
                const uint32_t topEnd = st.qStart + 64U;
                const uint32_t kSubMax = dualD ? 32U : 64U;

                for (uint32_t si = 0U; si < numSteps; ++si) {
                    const uint32_t kOff = si * kBlk;
                    const uint32_t kStep = (actualS - kOff < kBlk) ? (actualS - kOff) : kBlk;
                    const bool isLastS = (si + 1U == numSteps);
                    const uint32_t b = si & 1U;
                    const bool inWidePre = wideP && (!useHalfMDiag || (kOff < st.qStart));
                    const uint32_t pBuf = wideP
                                        ? (useHalfMDiag
                                               ? ((kOff >= topEnd) ? (((si >> 1U) ^ 1U) & 1U) : ((si >> 1U) & 1U))
                                               : (((si >> 1U) ^ p0Base) & 1U))
                                        : ((b ^ p0Base) & 1U);
                    const bool isPFirst = inWidePre ? ((si & 1U) == 0U) : true;
                    const bool isPLast  = inWidePre ? (((si & 1U) == 1U) || isLastS) : true;
                    const uint32_t pSliceOff = (inWidePre && ((si & 1U) != 0U)) ? (Br * 64U) : 0U;
                    const TEventID pEv = (pBuf == 0U) ? EVENT_ID3 : EVENT_ID4;
                    LocalTensor<T>& l1PCur = (pBuf == 0U) ? l1P0 : l1P1;

                    const bool isCached = (sub > 0U) && (si < cachedV);
                    const uint32_t curSlotV = (si < cachedV) ? si
                                            : ((numStepsA > vSlots) ? (pongBase + ((si - pongBase) & 1U))
                                                                    : ((si < vSlots) ? si : (si & 1U)));
                    const uint32_t eb = curSlotV & 1U;
                    const TEventID vEv = (eb == 0U) ? EVENT_ID1 : EVENT_ID2;
                    const bool needReleaseV = (si >= cachedV) ||
                                              ((sub > 0U) && (numStepsA <= vSlots) && (numSteps > vSlots) && (si < 2U));

                    if (!isLastS) {
                        const uint32_t nxtSi = si + 1U;
                        const uint32_t nxtOff = kOff + kBlk;
                        const uint32_t nxtStep = (actualS - nxtOff < kBlk) ? (actualS - nxtOff) : kBlk;
                        if (wideP) {
                            if (isPFirst) {
                                const uint32_t nxtPOff = inWidePre ? (kOff + 128U) : (kOff + 64U);
                                if (nxtPOff < actualS) {
                                    const uint32_t nbP = pBuf ^ 1U;
                                    const TEventID nxtPEv = (nbP == 0U) ? EVENT_ID3 : EVENT_ID4;
                                    if (ps.l1PBusy[nbP]) { WaitFlag<HardEvent::MTE1_MTE2>(nxtPEv); ps.l1PBusy[nbP] = false; }
                                    if (useHalfMDiag) {
                                        const uint32_t nxtPCols = (nxtPOff < st.qStart)
                                                                ? 128U
                                                                : ((actualS - nxtPOff < 64U) ? (actualS - nxtPOff) : 64U);
                                        LoadHalfMPChunk((nbP == 0U) ? l1P0 : l1P1, pWsGm, pSlotBase, st.qStart, qkBc,
                                                        nxtPOff, nxtPCols, nxtPOff >= topEnd);
                                    } else {
                                        const uint32_t nxtPCols = (actualS - nxtPOff < 128U) ? (actualS - nxtPOff) : 128U;
                                        const uint32_t nxtChunkCols = (qkBc - nxtPOff < 128U) ? (qkBc - nxtPOff) : 128U;
                                        LoadNd2Nz((nbP == 0U) ? l1P0 : l1P1, pWsGm,
                                                  pSlotBase + static_cast<uint64_t>(nxtPOff) * Br,
                                                  Br, nxtPCols, nxtChunkCols, Br);
                                    }
                                    SetFlag<HardEvent::MTE2_MTE1>(nxtPEv);
                                }
                            }
                        } else {
                            const uint32_t nb = b ^ 1U;
                            const TEventID nxtPEv = (nb == 0U) ? EVENT_ID3 : EVENT_ID4;
                            if (ps.l1PBusy[nb]) { WaitFlag<HardEvent::MTE1_MTE2>(nxtPEv); ps.l1PBusy[nb] = false; }
                            if (useHalfMDiag) {
                                LoadHalfMPChunk((nb == 0U) ? l1P0 : l1P1, pWsGm, pSlotBase, st.qStart, qkBc,
                                                nxtOff, nxtStep, nxtOff >= topEnd);
                            } else {
                                const uint32_t nxtChunkBase = nxtOff & ~127U;
                                const uint32_t nxtChunkCols = (qkBc - nxtChunkBase < 128U) ? (qkBc - nxtChunkBase) : 128U;
                                const uint32_t nxtSubCol = nxtOff & 127U;
                                LoadNd2Nz((nb == 0U) ? l1P0 : l1P1, pWsGm,
                                          pSlotBase + static_cast<uint64_t>(nxtChunkBase) * Br + nxtSubCol,
                                          Br, nxtStep, nxtChunkCols, Br);
                            }
                            SetFlag<HardEvent::MTE2_MTE1>(nxtPEv);
                        }

                        const bool nxtCached = (sub > 0U) && (nxtSi < cachedV);
                        if (!nxtCached) {
                            const uint32_t nxtValid = (st.curEffS - nxtOff < nxtStep) ? (st.curEffS - nxtOff) : nxtStep;
                            const uint32_t nxtSlotV = (nxtSi < cachedV) ? nxtSi
                                                    : ((numStepsA > vSlots) ? (pongBase + ((nxtSi - pongBase) & 1U))
                                                                            : ((nxtSi < vSlots) ? nxtSi : (nxtSi & 1U)));
                            const uint32_t neb = nxtSlotV & 1U;
                            const TEventID nxtVEv = (neb == 0U) ? EVENT_ID1 : EVENT_ID2;
                            if (vSlotBusy[neb]) { WaitFlag<HardEvent::MTE1_MTE2>(nxtVEv); vSlotBusy[neb] = false; }
                            GlobalTensor<T>& vSrc = (kIsCausal && dualD && nxtOff >= noL2KeyStart) ? vGmNoL2 : vGm;
                            LoadVRowsPadded(l1VBase[nxtSlotV * vSlotElems], vSrc, headOff, nxtOff, nxtValid, nxtStep, 0U, D, D);
                            SetFlag<HardEvent::MTE2_MTE1>(nxtVEv);
                        }
                    }

                    if (kStep != ps.lastRightFmat) {
                        if (ps.lastRightFmat != 0U) PipeBarrier<PIPE_ALL>();
                        SetFmatrix(1U, static_cast<uint16_t>(kStep), padList, FmatrixMode::FMATRIX_RIGHT);
                        ps.lastRightFmat = kStep;
                    }

                    if (isPFirst) WaitFlag<HardEvent::MTE2_MTE1>(pEv);
                    if (!isCached) WaitFlag<HardEvent::MTE2_MTE1>(vEv);

                    // Once the FINAL P & V chunks have arrived in L1 (MTE2 now 100% idle!):
                    // - If next sub-pass exists (!dualD && !useHalfMDiag): async prefetch sub+1's P[0] into opposite l1P!
                    // - If final sub-pass: prefetch next unit's Q0 into [448K..512K) hidden under final Mmad + Fixpipe(O)!
                    if (isLastS) {
                        if ((!dualD) && (!useHalfMDiag) && (sub + 1U < pu.count)) {
                            const FsStep stNxtVal = (sub == 0U) ? (swapFirstTwo ? pu.s0 : pu.s1)
                                                  : ((sub == 1U) ? pu.s2 : MakeFsStep(pu.s0.round, pu.s0.bh, sub + 1U, S, Br, 0U, hasMask));
                            const FsStep& stNxt = stNxtVal;
                            const uint32_t nxtSlot = slotBase + ((sub == 0U) ? (swapFirstTwo ? 0U : 1U) : (sub + 1U));
                            const uint32_t nxtActualS = CeilAlignU(stNxt.curEffS, 16U);
                            const uint32_t nxtQkBc = stNxt.curQkBc;
                            const uint64_t nxtPSlotBase = static_cast<uint64_t>(nxtSlot) * pSlotElems;
                            const uint32_t nbP = pBuf ^ 1U;
                            const TEventID nxtPEv = (nbP == 0U) ? EVENT_ID3 : EVENT_ID4;
                            CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FsFlagPReady(nxtSlot));
                            if (ps.l1PBusy[nbP]) { WaitFlag<HardEvent::MTE1_MTE2>(nxtPEv); ps.l1PBusy[nbP] = false; }
                            if (wideP) {
                                const uint32_t loadCols0 = (nxtActualS < 128U) ? nxtActualS : 128U;
                                const uint32_t chunkCols0 = (nxtQkBc < 128U) ? nxtQkBc : 128U;
                                LoadNd2Nz((nbP == 0U) ? l1P0 : l1P1, pWsGm, nxtPSlotBase, Br, loadCols0, chunkCols0, Br);
                            } else {
                                const uint32_t kStep0 = (nxtActualS < kBlk) ? nxtActualS : kBlk;
                                const uint32_t chunkCols0 = (nxtQkBc < 128U) ? nxtQkBc : 128U;
                                LoadNd2Nz((nbP == 0U) ? l1P0 : l1P1, pWsGm, nxtPSlotBase, Br, kStep0, chunkCols0, Br);
                            }
                            SetFlag<HardEvent::MTE2_MTE1>(nxtPEv);
                            p0Base = nbP;
                            p0Prefetched = true;
                        } else if ((sub + 1U == pu.count) && nxtPu.valid) {
                            PrefetchPairFirstQFp32<kIsCausal>(nxtPu, Br, D, dAlignC0, headStride, qGm, ps);
                            nxtQ0PrefetchedOut = true;
                        }
                    }

                    if constexpr (kIsCausal) {
                        if (useHalfMDiag) {
                            const bool botOnly = (kOff >= topEnd);
                            const bool isLastTopS = (!botOnly) && (kOff + kStep >= topEnd);
                            for (uint32_t kSubOff = 0U; kSubOff < kStep; kSubOff += kSubMax) {
                                const uint32_t kSub = (kStep - kSubOff < kSubMax) ? (kStep - kSubOff) : kSubMax;
                                const bool isLastKSub = (kSubOff + kSubMax >= kStep);
                                const bool isInitC = (si == 0U) && (kSubOff == 0U);
                                LocalTensor<T>& l0bCur = (bBuf == 0U) ? l0b0 : l0b1;
                                const TEventID bEv = (bBuf == 0U) ? EVENT_ID5 : EVENT_ID6;

                                if (ps.l0bBusy[bBuf]) { WaitFlag<HardEvent::M_MTE1>(bEv); ps.l0bBusy[bBuf] = false; }
                                LoadData3DParamsV2Pro ldV;
                                ldV.channelSize = static_cast<uint16_t>(dAlign16);
                                ldV.extConfig = (static_cast<uint64_t>(kSubOff) << 48U) |
                                                (static_cast<uint64_t>(kSub) << 16U) |
                                                static_cast<uint64_t>(dAlign16);
                                ldV.fMatrixCtrl = true;
                                LoadData<T>(l0bCur, l1VBase[curSlotV * vSlotElems], ldV);
                                if (isLastKSub && needReleaseV) {
                                    SetFlag<HardEvent::MTE1_MTE2>(vEv);
                                    vSlotBusy[eb] = true;
                                }

                                if (!botOnly) {
                                    if (ps.l0aBusy[0]) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID0); ps.l0aBusy[0] = false; }
                                    LoadData3DParamsV2Pro ldPT;
                                    ldPT.channelSize = static_cast<uint16_t>(kStep);
                                    ldPT.extConfig = (static_cast<uint64_t>(kSubOff) << 32U) |
                                                     (static_cast<uint64_t>(64U) << 16U) |
                                                     static_cast<uint64_t>(kSub);
                                    ldPT.fMatrixCtrl = false;
                                    LoadData<T>(l0a0, l1PCur[pSliceOff], ldPT);
                                    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);

                                    MmadParams mpT{};
                                    mpT.m = 64U;
                                    mpT.n = static_cast<uint16_t>(dAlign16);
                                    mpT.k = static_cast<uint16_t>(kSub);
                                    mpT.cmatrixInitVal = isInitC;
                                    mpT.unitFlag = useUnitFlag ? ((isLastTopS && isLastKSub) ? 3U : 2U) : 0U;
                                    Mmad(l0c0, l0a0, l0bCur, mpT);
                                    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                                    ps.l0aBusy[0] = true;

                                    if (isLastTopS && isLastKSub) {
                                        if (useUnitFlag) {
                                            DataCopyCO12DstParams fpOT{};
                                            fpOT.nz2ndEn = true;
                                            fpOT.nSize = static_cast<uint16_t>(D);
                                            fpOT.mSize = 64U;
                                            fpOT.srcStride = 64U;
                                            fpOT.dstStride = D;
                                            fpOT.quantPre = QuantMode_t::NoQuant;
                                            fpOT.unitFlag = 3U;
                                            DataCopy<float, float>(oGm[oBase], l0c0, fpOT);
                                        } else {
                                            FixpipeParamsV220 fpOT{};
                                            fpOT.nSize = static_cast<uint16_t>(D);
                                            fpOT.mSize = 64U;
                                            fpOT.srcStride = 64U;
                                            fpOT.dstStride = D;
                                            fpOT.quantPre = QuantMode_t::NoQuant;
                                            fpOT.unitFlag = 0U;
                                            SetFlag<HardEvent::M_FIX>(EVENT_ID0);
                                            WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
                                            Fixpipe<T, float, CFG_ROW_MAJOR>(oGm[oBase], l0c0, fpOT);
                                            SetFlag<HardEvent::FIX_M>(EVENT_ID0);
                                            ps.l0cBusy[0] = true;
                                        }
                                    }
                                }

                                if (ps.l0aBusy[1]) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID1); ps.l0aBusy[1] = false; }
                                LoadData3DParamsV2Pro ldPB;
                                ldPB.channelSize = static_cast<uint16_t>(kStep);
                                ldPB.extConfig = (static_cast<uint64_t>(botOnly ? 0U : 64U) << 48U) |
                                                 (static_cast<uint64_t>(kSubOff) << 32U) |
                                                 (static_cast<uint64_t>(64U) << 16U) |
                                                 static_cast<uint64_t>(kSub);
                                ldPB.fMatrixCtrl = false;
                                LoadData<T>(l0a1, l1PCur[pSliceOff], ldPB);
                                if (isLastKSub && isPLast) {
                                    SetFlag<HardEvent::MTE1_MTE2>(pEv);
                                    ps.l1PBusy[pBuf] = true;
                                }
                                SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
                                WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);

                                MmadParams mpB{};
                                mpB.m = 64U;
                                mpB.n = static_cast<uint16_t>(dAlign16);
                                mpB.k = static_cast<uint16_t>(kSub);
                                mpB.cmatrixInitVal = isInitC;
                                mpB.unitFlag = useUnitFlag ? ((isLastS && isLastKSub) ? 3U : 2U) : 0U;
                                Mmad(l0c1, l0a1, l0bCur, mpB);
                                SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
                                ps.l0aBusy[1] = true;
                                SetFlag<HardEvent::M_MTE1>(bEv);
                                ps.l0bBusy[bBuf] = true;
                                bBuf ^= 1U;
                            }
                            continue;
                        }
                    }

                    if constexpr (!dualD) {
                        LocalTensor<T>& l0a = (b == 0U) ? l0a0 : l0a1;
                        LocalTensor<T>& l0b = (b == 0U) ? l0b0 : l0b1;
                        const TEventID aEv = (b == 0U) ? EVENT_ID0 : EVENT_ID1;
                        const TEventID bEv = (b == 0U) ? EVENT_ID5 : EVENT_ID6;
                        const TEventID mEv = (b == 0U) ? EVENT_ID0 : EVENT_ID1;
                        if (ps.l0aBusy[b]) { WaitFlag<HardEvent::M_MTE1>(aEv); ps.l0aBusy[b] = false; }
                        if (ps.l0bBusy[b]) { WaitFlag<HardEvent::M_MTE1>(bEv); ps.l0bBusy[b] = false; }

                        LoadData3DParamsV2Pro ldP;
                        ldP.channelSize = static_cast<uint16_t>(kStep);
                        ldP.extConfig = (static_cast<uint64_t>(Br) << 16U) | static_cast<uint64_t>(kStep);
                        ldP.fMatrixCtrl = false;
                        LoadData<T>(l0a, l1PCur[pSliceOff], ldP);
                        if (isPLast) {
                            SetFlag<HardEvent::MTE1_MTE2>(pEv);
                            ps.l1PBusy[pBuf] = true;
                        }

                        LoadData3DParamsV2Pro ldV;
                        ldV.channelSize = static_cast<uint16_t>(dAlign16);
                        ldV.extConfig = (static_cast<uint64_t>(kStep) << 16U) | static_cast<uint64_t>(dAlign16);
                        ldV.fMatrixCtrl = true;
                        LoadData<T>(l0b, l1VBase[curSlotV * vSlotElems], ldV);
                        if (needReleaseV) {
                            SetFlag<HardEvent::MTE1_MTE2>(vEv);
                            vSlotBusy[eb] = true;
                        }

                        SetFlag<HardEvent::MTE1_M>(mEv);
                        WaitFlag<HardEvent::MTE1_M>(mEv);

                        MmadParams mp{};
                        mp.m = static_cast<uint16_t>(Br);
                        mp.n = static_cast<uint16_t>(dAlign16);
                        mp.k = static_cast<uint16_t>(kStep);
                        mp.cmatrixInitVal = (si == 0U);
                        mp.unitFlag = useUnitFlag ? (isLastS ? 3U : 2U) : 0U;
                        Mmad(l0cSub, l0a, l0b, mp);
                        SetFlag<HardEvent::M_MTE1>(aEv);
                        SetFlag<HardEvent::M_MTE1>(bEv);
                        ps.l0aBusy[b] = true;
                        ps.l0bBusy[b] = true;
                    } else {
                        LocalTensor<T>& l0a = (b == 0U) ? l0a0 : l0a1;
                        const TEventID aEv = (b == 0U) ? EVENT_ID0 : EVENT_ID1;
                        if (ps.l0aBusy[b]) { WaitFlag<HardEvent::M_MTE1>(aEv); ps.l0aBusy[b] = false; }
                        if (ps.l0bBusy[0]) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID5); ps.l0bBusy[0] = false; }

                        LoadData3DParamsV2Pro ldP;
                        ldP.channelSize = static_cast<uint16_t>(kStep);
                        ldP.extConfig = (static_cast<uint64_t>(Br) << 16U) | static_cast<uint64_t>(kStep);
                        ldP.fMatrixCtrl = false;
                        LoadData<T>(l0a, l1PCur[pSliceOff], ldP);
                        if (isPLast) {
                            SetFlag<HardEvent::MTE1_MTE2>(pEv);
                            ps.l1PBusy[pBuf] = true;
                        }

                        LoadData3DParamsV2Pro ldVL;
                        ldVL.channelSize = 128U;
                        ldVL.extConfig = (static_cast<uint64_t>(kStep) << 16U) | 128ULL;
                        ldVL.fMatrixCtrl = true;
                        LoadData<T>(l0b0, l1VBase[curSlotV * vSlotElems], ldVL);
                        SetFlag<HardEvent::MTE1_M>(EVENT_ID5);
                        WaitFlag<HardEvent::MTE1_M>(EVENT_ID5);

                        MmadParams mpL{};
                        mpL.m = static_cast<uint16_t>(Br);
                        mpL.n = 128U;
                        mpL.k = static_cast<uint16_t>(kStep);
                        mpL.cmatrixInitVal = (si == 0U);
                        mpL.unitFlag = useUnitFlag ? (isLastS ? 3U : 2U) : 0U;
                        Mmad(l0c0, l0a, l0b0, mpL);
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
                        ps.l0bBusy[0] = true;

                        if (isLastS) {
                            if (useUnitFlag) {
                                DataCopyCO12DstParams fpOL{};
                                fpOL.nz2ndEn = true;
                                fpOL.nSize = 128U;
                                fpOL.mSize = static_cast<uint16_t>(st.curBr);
                                fpOL.srcStride = static_cast<uint16_t>(Br);
                                fpOL.dstStride = D;
                                fpOL.quantPre = QuantMode_t::NoQuant;
                                fpOL.unitFlag = 3U;
                                DataCopy<float, float>(oGm[oBase], l0c0, fpOL);
                            } else {
                                FixpipeParamsV220 fpOL{};
                                fpOL.nSize = 128U;
                                fpOL.mSize = static_cast<uint16_t>(st.curBr);
                                fpOL.srcStride = static_cast<uint16_t>(Br);
                                fpOL.dstStride = D;
                                fpOL.quantPre = QuantMode_t::NoQuant;
                                fpOL.unitFlag = 0U;
                                SetFlag<HardEvent::M_FIX>(EVENT_ID0);
                                WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
                                Fixpipe<T, float, CFG_ROW_MAJOR>(oGm[oBase], l0c0, fpOL);
                                SetFlag<HardEvent::FIX_M>(EVENT_ID0);
                                ps.l0cBusy[0] = true;
                            }
                        }

                        if (ps.l0bBusy[1]) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID6); ps.l0bBusy[1] = false; }
                        LoadData3DParamsV2Pro ldVR;
                        ldVR.channelSize = static_cast<uint16_t>(dRightAlign);
                        ldVR.extConfig = (static_cast<uint64_t>(kStep) << 16U) | static_cast<uint64_t>(dRightAlign);
                        ldVR.fMatrixCtrl = true;
                        LoadData<T>(l0b1, l1VBase[curSlotV * vSlotElems + kStep * 128U], ldVR);
                        if (needReleaseV) {
                            SetFlag<HardEvent::MTE1_MTE2>(vEv);
                            vSlotBusy[eb] = true;
                        }
                        SetFlag<HardEvent::MTE1_M>(EVENT_ID6);
                        WaitFlag<HardEvent::MTE1_M>(EVENT_ID6);

                        MmadParams mpR{};
                        mpR.m = static_cast<uint16_t>(Br);
                        mpR.n = static_cast<uint16_t>(dRightAlign);
                        mpR.k = static_cast<uint16_t>(kStep);
                        mpR.cmatrixInitVal = (si == 0U);
                        mpR.unitFlag = useUnitFlag ? (isLastS ? 3U : 2U) : 0U;
                        Mmad(l0c1, l0a, l0b1, mpR);
                        SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
                        ps.l0bBusy[1] = true;
                        SetFlag<HardEvent::M_MTE1>(aEv);
                        ps.l0aBusy[b] = true;
                    }
                }

                if (useHalfMDiag) {
                    const uint32_t botRows = st.curBr - 64U;
                    if (useUnitFlag) {
                        DataCopyCO12DstParams fpOB{};
                        fpOB.nz2ndEn = true;
                        fpOB.nSize = static_cast<uint16_t>(D);
                        fpOB.mSize = static_cast<uint16_t>(botRows);
                        fpOB.srcStride = 64U;
                        fpOB.dstStride = D;
                        fpOB.quantPre = QuantMode_t::NoQuant;
                        fpOB.unitFlag = 3U;
                        DataCopy<float, float>(oGm[oBase + 64ULL * D], l0c1, fpOB);
                    } else {
                        FixpipeParamsV220 fpOB{};
                        fpOB.nSize = static_cast<uint16_t>(D);
                        fpOB.mSize = static_cast<uint16_t>(botRows);
                        fpOB.srcStride = 64U;
                        fpOB.dstStride = D;
                        fpOB.quantPre = QuantMode_t::NoQuant;
                        fpOB.unitFlag = 0U;
                        SetFlag<HardEvent::M_FIX>(EVENT_ID1);
                        WaitFlag<HardEvent::M_FIX>(EVENT_ID1);
                        Fixpipe<T, float, CFG_ROW_MAJOR>(oGm[oBase + 64ULL * D], l0c1, fpOB);
                        SetFlag<HardEvent::FIX_M>(EVENT_ID1);
                        ps.l0cBusy[1] = true;
                    }
                } else if (!dualD) {
                    if (useUnitFlag) {
                        DataCopyCO12DstParams fpO{};
                        fpO.nz2ndEn = true;
                        fpO.nSize = static_cast<uint16_t>(D);
                        fpO.mSize = static_cast<uint16_t>(st.curBr);
                        fpO.srcStride = static_cast<uint16_t>(Br);
                        fpO.dstStride = D;
                        fpO.quantPre = QuantMode_t::NoQuant;
                        fpO.unitFlag = 3U;
                        DataCopy<float, float>(oGm[oBase], l0cSub, fpO);
                    } else {
                        FixpipeParamsV220 fpO{};
                        fpO.nSize = static_cast<uint16_t>(D);
                        fpO.mSize = static_cast<uint16_t>(st.curBr);
                        fpO.srcStride = static_cast<uint16_t>(Br);
                        fpO.dstStride = D;
                        fpO.quantPre = QuantMode_t::NoQuant;
                        fpO.unitFlag = 0U;
                        SetFlag<HardEvent::M_FIX>(fixEvSub);
                        WaitFlag<HardEvent::M_FIX>(fixEvSub);
                        Fixpipe<T, float, CFG_ROW_MAJOR>(oGm[oBase], l0cSub, fpO);
                        SetFlag<HardEvent::FIX_M>(fixEvSub);
                        ps.l0cBusy[cBuf] = true;
                    }
                } else {
                    if (useUnitFlag) {
                        DataCopyCO12DstParams fpOR{};
                        fpOR.nz2ndEn = true;
                        fpOR.nSize = static_cast<uint16_t>(dRight);
                        fpOR.mSize = static_cast<uint16_t>(st.curBr);
                        fpOR.srcStride = static_cast<uint16_t>(Br);
                        fpOR.dstStride = D;
                        fpOR.quantPre = QuantMode_t::NoQuant;
                        fpOR.unitFlag = 3U;
                        DataCopy<float, float>(oGm[oBase + 128U], l0c1, fpOR);
                    } else {
                        FixpipeParamsV220 fpOR{};
                        fpOR.nSize = static_cast<uint16_t>(dRight);
                        fpOR.mSize = static_cast<uint16_t>(st.curBr);
                        fpOR.srcStride = static_cast<uint16_t>(Br);
                        fpOR.dstStride = D;
                        fpOR.quantPre = QuantMode_t::NoQuant;
                        fpOR.unitFlag = 0U;
                        SetFlag<HardEvent::M_FIX>(EVENT_ID1);
                        WaitFlag<HardEvent::M_FIX>(EVENT_ID1);
                        Fixpipe<T, float, CFG_ROW_MAJOR>(oGm[oBase + 128U], l0c1, fpOR);
                        SetFlag<HardEvent::FIX_M>(EVENT_ID1);
                        ps.l0cBusy[1] = true;
                    }
                }

                if (vSlotBusy[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                if (vSlotBusy[1]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            }

            if (ps.l1PBusy[0]) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3); ps.l1PBusy[0] = false; }
            if (ps.l1PBusy[1]) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4); ps.l1PBusy[1] = false; }
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID7);
        }
    }

    template <bool kHasMask, bool kIsCausal, bool kDualD>
    static __aicore__ __attribute__((noinline, aligned(128))) void RunAicPairCore(
        GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr,
        GM_ADDR outAddr, GM_ADDR wsAddr, const FlashAttentionTilingData* td) {
        const uint32_t coreIdx = static_cast<uint32_t>(get_block_idx());
        const uint32_t usedCores = td->usedCores;
        if (coreIdx >= usedCores) {
            return;
        }
        if constexpr (!std::is_same_v<T, half>) {
            SetHF32Mode(false);
            SetHF32TransMode(false);
        }
        const uint32_t B = td->B;
        const uint32_t N = td->N;
        const uint32_t S = td->S;
        const uint32_t D = td->D;
        const uint32_t Br = td->Br;
        const uint32_t dAlignC0 = td->dAlignC0;
        const uint32_t dAlign16 = td->dAlign16;
        const uint32_t numQBlocks = td->numQBlocks;
        const uint32_t totalTasks = td->totalTasks;
        constexpr uint32_t isCausal = kIsCausal ? 1U : 0U;
        constexpr uint32_t hasMaskU = kHasMask ? 1U : 0U;
        constexpr bool kAllowTriple = std::is_same_v<T, half> ? (kDualD && !kIsCausal) : (!kDualD);
        constexpr bool kAllowQuad = std::is_same_v<T, half> && kDualD && (kIsCausal ? (!kHasMask) : true);
        constexpr bool kAllowFp32Wh4Db = (!std::is_same_v<T, half>) && (!kIsCausal) && (!kDualD);
        const bool isQuadMode = kAllowQuad && (td->padTensorBytes == 5U);
        const bool isCausalQuad = kIsCausal && isQuadMode;
        const bool isFp32Wh4Db = kAllowFp32Wh4Db && (td->padTensorBytes == 7U);
        const uint32_t numHeads = B * N;
        const uint64_t headStride = static_cast<uint64_t>(S) * static_cast<uint64_t>(D);
        const uint32_t groupQ = (isQuadMode && !kIsCausal) ? 6U
                              : (isFp32Wh4Db ? 4U : ((kAllowTriple && td->padTensorBytes == 2U) ? 3U : 2U));
        const bool useUnitFlag = ((S % Br) == 0U) && ((D & 15U) == 0U);

        FsPairUnit cur{};
        if constexpr (kAllowQuad) {
            cur = isQuadMode
                ? (kIsCausal ? LoadQuadUnit(0U, coreIdx, usedCores, numHeads, S, Br)
                             : LoadNonCausalWh6Unit(0U, coreIdx, usedCores, numHeads, S, Br, hasMaskU))
                : LoadPairUnit<kIsCausal, kAllowTriple>(0U, coreIdx, usedCores, totalTasks, numQBlocks, numHeads,
                                                        S, D, Br, isCausal, hasMaskU, groupQ);
        } else if constexpr (kAllowFp32Wh4Db) {
            cur = isFp32Wh4Db
                ? LoadFp32Wh4DbUnit(0U, coreIdx, usedCores, numHeads, S, Br, hasMaskU)
                : LoadPairUnit<kIsCausal, kAllowTriple>(0U, coreIdx, usedCores, totalTasks, numQBlocks, numHeads,
                                                        S, D, Br, isCausal, hasMaskU, groupQ);
        } else {
            cur = LoadPairUnit<kIsCausal, kAllowTriple>(0U, coreIdx, usedCores, totalTasks, numQBlocks, numHeads,
                                                        S, D, Br, isCausal, hasMaskU, groupQ);
        }
        if (!cur.valid) {
            return;
        }

        GlobalTensor<T> qGm, kGm, vGm, oGm;
        qGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qAddr));
        kGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(kAddr));
        vGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(vAddr));
        oGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(outAddr));

        // Bypass write-only oGm whenever actual IO+WS >= 70 MiB (#12/#14/#15 -> kills cold HBM Write-Allocate RFO!);
        // Keep 2-slot-equivalent workBytes >= 84 MiB for qGm so #14 keeps oGm-only bypass!
        const uint64_t ioBytes = 4ULL * static_cast<uint64_t>(numHeads) * headStride * ELEM_BYTES +
                                 (kHasMask ? (static_cast<uint64_t>(B) * S * S * ELEM_BYTES) : 0ULL);
        const uint64_t eqWsBytes = static_cast<uint64_t>(usedCores) * 2ULL * static_cast<uint64_t>(td->sSlotBytes);
        const uint64_t actualWsBytes = static_cast<uint64_t>(usedCores) * static_cast<uint64_t>(td->perCoreWsBytes);
        const uint64_t workBytes = ioBytes + eqWsBytes;
        if (ioBytes + actualWsBytes >= (70ULL << 20)) {
            oGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        GlobalTensor<T> kGmBulk, vGmBulk;
        kGmBulk.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(kAddr));
        vGmBulk.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(vAddr));
        const bool useBulkBypass = isQuadMode && (ioBytes + actualWsBytes >= (88ULL << 20));
        const uint32_t quadFullW = numHeads / usedCores;
        if (workBytes >= (84ULL << 20) || useBulkBypass) {
            qGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        if (useBulkBypass) {
            kGmBulk.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            vGmBulk.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        GlobalTensor<T> kGmNoL2, vGmNoL2;
        uint32_t noL2KeyStart = 0xFFFFFFFFU;
        if constexpr (kDualD && kIsCausal) {
            kGmNoL2.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(kAddr));
            vGmNoL2.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(vAddr));
            const uint32_t totPairsL2 = numHeads * (numQBlocks >> 1U);
            const bool keepAllPairsL2 = ((numQBlocks & 1U) == 0U) && (numQBlocks >= 4U) &&
                                        (totPairsL2 >= 6U * usedCores);
            if (keepAllPairsL2 && (ioBytes + actualWsBytes >= (70ULL << 20))) {
                kGmNoL2.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                vGmNoL2.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
                constexpr uint32_t maxL1CachedRows = std::is_same_v<T, half> ? 896U : 384U;
                noL2KeyStart = ((numQBlocks - 1U) * Br <= maxL1CachedRows)
                             ? ((numQBlocks - 2U) * Br)
                             : ((numQBlocks - 1U) * Br);
            }
        }

        const uint64_t wsBase = static_cast<uint64_t>(coreIdx) * td->perCoreWsBytes;
        const uint32_t sSlotElems = td->sSlotBytes / ELEM_BYTES;
        GlobalTensor<T> sWsGm, pWsGm;
        sWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(wsAddr + wsBase));
        pWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(wsAddr + wsBase));

        LocalTensor<T> l0a0(TPosition::A2, 0U, 32768U / ELEM_BYTES);
        LocalTensor<T> l0a1(TPosition::A2, 32768U, 32768U / ELEM_BYTES);
        LocalTensor<T> l0b0(TPosition::B2, 0U, 32768U / ELEM_BYTES);
        LocalTensor<T> l0b1(TPosition::B2, 32768U, 32768U / ELEM_BYTES);
        LocalTensor<float> l0c0(TPosition::CO1, 0U, 16384U);
        LocalTensor<float> l0c1(TPosition::CO1, 65536U, 16384U);

        const bool kvResPair = (kIsCausal && !kDualD && std::is_same_v<T, half> && groupQ == 2U)
                             ? IsPairKvResident(S, D, Br, numQBlocks, numHeads, usedCores) : false;

        AicPipeState ps{};
        bool curQ0Prefetched = false;
        if constexpr (!std::is_same_v<T, half>) {
            // Overlap Unit 0's first Cold-HBM Q fetch with SetFmatrix!
            PrefetchPairFirstQFp32<kIsCausal>(cur, Br, D, dAlignC0, headStride, qGm, ps);
            curQ0Prefetched = true;
        } else if constexpr (!kDualD) {
            if (!kvResPair) {
                const uint64_t headOff0 = static_cast<uint64_t>(cur.s0.bh) * headStride;
                LocalTensor<T> l1Q0P(TPosition::A1, 262144U, 32768U);
                LocalTensor<T> l1Q1P(TPosition::A1, 327680U, 32768U);
                LocalTensor<T> l1K0P(TPosition::B1, 393216U, 32768U);
                LoadNd2Nz(l1Q0P, qGm, headOff0 + static_cast<uint64_t>(cur.s0.qStart) * D, cur.s0.curBr, D, D, Br);
                const uint32_t c0 = (cur.s0.curQkBc < 128U) ? cur.s0.curQkBc : 128U;
                const uint32_t vk0 = (cur.s0.curEffS < c0) ? cur.s0.curEffS : c0;
                LoadNd2Nz(l1K0P, kGm, headOff0, vk0, D, D, c0);
                if (cur.hasPair) {
                    LoadNd2Nz(l1Q1P, qGm, headOff0 + static_cast<uint64_t>(cur.s1.qStart) * D, cur.s1.curBr, D, D, Br);
                }
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                curQ0Prefetched = true;
            }
        } else {
            const bool firstIsS1_0 = kIsCausal && cur.hasPair && (!isQuadMode);
            const FsStep& stA0 = firstIsS1_0 ? cur.s1 : cur.s0;
            LocalTensor<T> l1Q0P(TPosition::A1, 458752U, 32768U);
            LoadNd2Nz(l1Q0P, qGm, static_cast<uint64_t>(stA0.bh) * headStride + static_cast<uint64_t>(stA0.qStart) * D,
                      stA0.curBr, D, D, Br);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            curQ0Prefetched = true;
        }
        uint8_t padList[4] = {0, 0, 0, 0};
        SetFmatrix(1U, static_cast<uint16_t>(Br), padList, FmatrixMode::FMATRIX_LEFT);

        FsPairUnit prev{};
        uint32_t unitIdx = 0U;
        while (true) {
            const uint32_t pBuf = unitIdx & 1U;
            const uint32_t prevBuf = pBuf ^ 1U;
            const uint32_t curBaseSlot = groupQ * pBuf;
            const uint32_t prevBaseSlot = groupQ * prevBuf;
            if (cur.valid) {
                if constexpr (std::is_same_v<T, half>) {
                    const uint32_t q0Off = kvResPair ?      0U : 262144U;
                    const uint32_t q1Off = kvResPair ?  32768U : 327680U;
                    const uint32_t qElems = kvResPair ? 16384U : 32768U;
                    LocalTensor<T> l1Q0(TPosition::A1,  q0Off, qElems);
                    LocalTensor<T> l1Q1(TPosition::A1,  q1Off, qElems);
                    LocalTensor<T> l1K0(TPosition::B1, kvResPair ? 131072U : 393216U, 32768U);
                    LocalTensor<T> l1K1(TPosition::B1, kvResPair ? 196608U : 458752U, 32768U);
                    const bool curIsBulk = useBulkBypass && (cur.s0.round < quadFullW);
                    ComputeBmm1PairFp16<kIsCausal, kDualD>(cur, curBaseSlot, curBaseSlot + 1U, useUnitFlag, kvResPair, curQ0Prefetched,
                                                           isQuadMode,
                                                           S, Br, D, dAlignC0, headStride, sSlotElems,
                                                           qGm, curIsBulk ? kGmBulk : kGm, kGmNoL2, noL2KeyStart, sWsGm, l1Q0, l1Q1, l1K0, l1K1,
                                                           l0a0, l0a1, l0b0, l0b1, l0c0, l0c1, ps);
                } else {
                    ComputeBmm1PairFp32<kIsCausal, kDualD>(cur, curBaseSlot, curQ0Prefetched, useUnitFlag, hasMaskU,
                                                           S, Br, D, dAlignC0, headStride, sSlotElems,
                                                           qGm, kGm, kGmNoL2, noL2KeyStart, sWsGm,
                                                           l0a0, l0a1, l0b0, l0b1, l0c0, l0c1, ps);
                }
            }
            FsPairUnit nxt{};
            curQ0Prefetched = false;
            if (cur.valid) {
                if constexpr (kAllowQuad) {
                    nxt = isQuadMode
                        ? (kIsCausal ? LoadQuadUnit(cur.nextRound, coreIdx, usedCores, numHeads, S, Br)
                                     : LoadNonCausalWh6Unit(cur.nextRound, coreIdx, usedCores, numHeads, S, Br, hasMaskU))
                        : LoadPairUnit<kIsCausal, kAllowTriple>(cur.nextRound, coreIdx, usedCores, totalTasks, numQBlocks, numHeads,
                                                                S, D, Br, isCausal, hasMaskU, groupQ);
                } else if constexpr (kAllowFp32Wh4Db) {
                    nxt = isFp32Wh4Db
                        ? LoadFp32Wh4DbUnit(cur.nextRound, coreIdx, usedCores, numHeads, S, Br, hasMaskU)
                        : LoadPairUnit<kIsCausal, kAllowTriple>(cur.nextRound, coreIdx, usedCores, totalTasks, numQBlocks, numHeads,
                                                                S, D, Br, isCausal, hasMaskU, groupQ);
                } else {
                    nxt = LoadPairUnit<kIsCausal, kAllowTriple>(cur.nextRound, coreIdx, usedCores, totalTasks, numQBlocks, numHeads,
                                                                S, D, Br, isCausal, hasMaskU, groupQ);
                }
            }
            if (isCausalQuad || (unitIdx > 0U)) {
                const FsPairUnit& bmm2Unit = isCausalQuad ? cur : prev;
                const uint32_t bmm2BaseSlot = isCausalQuad ? 0U : prevBaseSlot;
                if constexpr (std::is_same_v<T, half>) {
                    const bool bmm2IsBulk = useBulkBypass && (bmm2Unit.s0.round < quadFullW);
                    ComputeBmm2PairFp16<kIsCausal, kDualD>(bmm2Unit, nxt, bmm2BaseSlot, bmm2BaseSlot + 1U, useUnitFlag, kvResPair,
                                                           isQuadMode,
                                                           S, Br, D, dAlign16, headStride, sSlotElems,
                                                           qGm, kGm, pWsGm, bmm2IsBulk ? vGmBulk : vGm, vGmNoL2, noL2KeyStart, oGm,
                                                           l0a0, l0a1, l0b0, l0b1, l0c0, l0c1, ps, curQ0Prefetched);
                } else {
                    ComputeBmm2PairFp32<kIsCausal, kDualD>(prev, nxt, prevBaseSlot, useUnitFlag, hasMaskU,
                                                           S, Br, D, dAlignC0, dAlign16, headStride, sSlotElems,
                                                           qGm, pWsGm, vGm, vGmNoL2, noL2KeyStart, oGm,
                                                           l0a0, l0a1, l0b0, l0b1, l0c0, l0c1, ps, curQ0Prefetched);
                }
            }
            if (isCausalQuad) {
                if (!nxt.valid) {
                    break;
                }
            } else if (!cur.valid) {
                break;
            }
            prev = cur;
            cur = nxt;
            ++unitIdx;
        }

        if (ps.l0aBusy[0]) WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        if (ps.l0aBusy[1]) WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
        if (ps.l0bBusy[0]) WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
        if (ps.l0bBusy[1]) WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
        if (ps.l1KVBusy[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        if (ps.l1KVBusy[1]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        if (ps.l0cBusy[0]) WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        if (ps.l0cBusy[1]) WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        PipeBarrier<PIPE_FIX>();
    }

    // ========================================================================
    // Stage 2: Opus 3-Slot Ring Row-Split Engine (padTensorBytes=4, N=3, slot=k%3)
    // - Exact bijection LoadRing3Step shared by AIC & AIV (short-first qb=0..numQBlocks-1
    //   for bulk whole heads -> progressive 100% L1 K & V residency + minimal prologue/epilogue!)
    // - G1(0), G1(1), G1(2) -> steady G2(k), G1(k+3) via native CrossCoreSetFlag<2> (0 Slot_free, v/g=2.0!)
    // - Continuous l0c0/l0c1 ping-pong across BMM1 chunks & BMM2 O writes (zero Fixpipe drain stalls!)
    // ========================================================================
    template <bool kIsCausal>
    static __aicore__ __attribute__((always_inline)) inline FsStep LoadRing3Step(
        uint32_t stepIdx, uint32_t coreIdx, uint32_t usedCores,
        uint32_t numQBlocks, uint32_t numHeads, uint32_t S, uint32_t Br, uint32_t hasMask) {
        FsStep st{};
        constexpr uint32_t causalU = kIsCausal ? 1U : 0U;
        const uint32_t fullWaves = numHeads / usedCores;
        const uint32_t fullHeads = fullWaves * usedCores;
        const uint32_t remHeads = numHeads - fullHeads;
        const uint32_t bulkSteps = fullWaves * numQBlocks;
        if (stepIdx < bulkSteps) {
            const uint32_t w = stepIdx / numQBlocks;
            const uint32_t qb = stepIdx - w * numQBlocks;
            const uint32_t bh = w * usedCores + coreIdx;
            return MakeFsStep(stepIdx, bh, qb, S, Br, causalU, hasMask);
        }
        if (remHeads == 0U) {
            st.valid = false;
            return st;
        }
        const uint32_t tIdx = stepIdx - bulkSteps;
        const uint32_t remTasks = remHeads * numQBlocks;
        if (remTasks <= usedCores) {
            if (tIdx > 0U || coreIdx >= remTasks) {
                st.valid = false;
                return st;
            }
            if constexpr (kIsCausal) {
                const uint32_t revQb = coreIdx / remHeads;
                const uint32_t ti = coreIdx - revQb * remHeads;
                return MakeFsStep(stepIdx, fullHeads + ti, (numQBlocks - 1U) - revQb, S, Br, 1U, hasMask);
            } else {
                const uint32_t ti = coreIdx / numQBlocks;
                const uint32_t qb = coreIdx - ti * numQBlocks;
                return MakeFsStep(stepIdx, fullHeads + ti, qb, S, Br, 0U, hasMask);
            }
        }
        if constexpr (kIsCausal) {
            if (numQBlocks >= 3U && remHeads * (numQBlocks - 1U) <= usedCores) {
                const uint32_t singleTasks = remHeads * (numQBlocks - 2U);
                if (coreIdx < singleTasks) {
                    if (tIdx > 0U) {
                        st.valid = false;
                        return st;
                    }
                    const uint32_t revQb = coreIdx / remHeads;
                    const uint32_t ti = coreIdx - revQb * remHeads;
                    return MakeFsStep(stepIdx, fullHeads + ti, (numQBlocks - 1U) - revQb, S, Br, 1U, hasMask);
                }
                if (coreIdx < singleTasks + remHeads) {
                    if (tIdx >= 2U) {
                        st.valid = false;
                        return st;
                    }
                    const uint32_t ti = coreIdx - singleTasks;
                    return MakeFsStep(stepIdx, fullHeads + ti, tIdx, S, Br, 1U, hasMask);
                }
                st.valid = false;
                return st;
            }
        }
        const uint32_t base = tIdx * usedCores;
        if (base >= remTasks) {
            st.valid = false;
            return st;
        }
        const uint32_t offset = ((tIdx & 1U) != 0U) ? (usedCores - 1U - coreIdx) : coreIdx;
        const uint32_t u = base + offset;
        if (u >= remTasks) {
            st.valid = false;
            return st;
        }
        if constexpr (kIsCausal) {
            const uint32_t revQb = u / remHeads;
            const uint32_t ti = u - revQb * remHeads;
            return MakeFsStep(stepIdx, fullHeads + ti, (numQBlocks - 1U) - revQb, S, Br, 1U, hasMask);
        } else {
            const uint32_t ti = u / numQBlocks;
            const uint32_t qb = u - ti * numQBlocks;
            return MakeFsStep(stepIdx, fullHeads + ti, qb, S, Br, 0U, hasMask);
        }
    }

    template <bool kHasMask, bool kIsCausal>
    static __aicore__ __attribute__((noinline, aligned(128))) void RunAicRing3Core(
        GM_ADDR qAddr, GM_ADDR kAddr, GM_ADDR vAddr,
        GM_ADDR outAddr, GM_ADDR wsAddr, const FlashAttentionTilingData* td) {
        const uint32_t coreIdx = static_cast<uint32_t>(get_block_idx());
        const uint32_t usedCores = td->usedCores;
        if (coreIdx >= usedCores) {
            return;
        }
        if constexpr (!std::is_same_v<T, half>) {
            SetHF32Mode(false);
            SetHF32TransMode(false);
        }
        const uint32_t B = td->B;
        const uint32_t N = td->N;
        const uint32_t S = td->S;
        const uint32_t D = td->D;
        const uint32_t Br = td->Br;
        const uint32_t dAlignC0 = td->dAlignC0;
        const uint32_t dAlign16 = td->dAlign16;
        const uint32_t numQBlocks = td->numQBlocks;
        constexpr uint32_t hasMaskU = kHasMask ? 1U : 0U;
        const uint32_t numHeads = B * N;
        const uint64_t headStride = static_cast<uint64_t>(S) * static_cast<uint64_t>(D);

        FsStep nextG1 = LoadRing3Step<kIsCausal>(0U, coreIdx, usedCores, numQBlocks, numHeads, S, Br, hasMaskU);
        if (!nextG1.valid) {
            return;
        }

        GlobalTensor<T> qGm, kGm, vGm, oGm, kGmBulk, vGmBulk;
        qGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qAddr));
        kGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(kAddr));
        vGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(vAddr));
        oGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(outAddr));
        kGmBulk.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(kAddr));
        vGmBulk.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(vAddr));

        const uint32_t fullHeads = (numHeads / usedCores) * usedCores;
        const uint64_t ioBytes = 4ULL * static_cast<uint64_t>(numHeads) * headStride * ELEM_BYTES +
                                 (kHasMask ? (static_cast<uint64_t>(B) * S * S * ELEM_BYTES) : 0ULL);
        const uint64_t actualWsBytes = static_cast<uint64_t>(usedCores) * static_cast<uint64_t>(td->perCoreWsBytes);
        // Bulk whole heads load K/V 1.0x into L1 (zero L2 reuse!); bypass bulk K/V + Q and keep O write-combined in L2!
        if (ioBytes + actualWsBytes >= (70ULL << 20)) {
            kGmBulk.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            vGmBulk.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        if (ioBytes + actualWsBytes >= (84ULL << 20)) {
            qGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }

        const uint64_t wsBase = static_cast<uint64_t>(coreIdx) * td->perCoreWsBytes;
        const uint32_t sSlotElems = td->sSlotBytes / ELEM_BYTES;
        GlobalTensor<T> sWsGm, pWsGm;
        sWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(wsAddr + wsBase));
        pWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(wsAddr + wsBase));

        // Disjoint 512 KiB L1 on BOTH FP16 & FP32:
        // - FP16: l1Q [0..32K), l1P0 [32K..64K), l1P1 [64K..96K), l1KRes [128K..320K), l1VRes [320K..512K)
        // - FP32: l1Q [0..64K), l1P0 [64K..96K), l1P1 [96K..128K), l1KRes [128K..320K), l1VRes [320K..512K)
        // Disjoint l1Q enables 100% async nextG1 Q (and head-switch K[0]) prefetch during G2 with zero inter-stage stalls!
        constexpr uint32_t kBlkV = std::is_same_v<T, half> ? 128U : 64U;
        LocalTensor<T> l1Q(TPosition::A1, 0U, 16384U);
        LocalTensor<T> l1P0(TPosition::A1, std::is_same_v<T, half> ? 32768U : 65536U, std::is_same_v<T, half> ? 16384U : 8192U);
        LocalTensor<T> l1P1(TPosition::A1, std::is_same_v<T, half> ? 65536U : 98304U, std::is_same_v<T, half> ? 16384U : 8192U);
        LocalTensor<T> l1KRes(TPosition::B1, 131072U, 196608U / ELEM_BYTES);
        LocalTensor<T> l1VRes(TPosition::B1, 327680U, 196608U / ELEM_BYTES);

        LocalTensor<T> l0a0(TPosition::A2, 0U, 32768U / ELEM_BYTES);
        LocalTensor<T> l0a1(TPosition::A2, 32768U, 32768U / ELEM_BYTES);
        LocalTensor<T> l0b0(TPosition::B2, 0U, 32768U / ELEM_BYTES);
        LocalTensor<T> l0b1(TPosition::B2, 32768U, 32768U / ELEM_BYTES);
        LocalTensor<float> l0c0(TPosition::CO1, 0U, 16384U);
        LocalTensor<float> l0c1(TPosition::CO1, 65536U, 16384U);

        uint8_t padList[4] = {0, 0, 0, 0};
        SetFmatrix(1U, static_cast<uint16_t>(Br), padList, FmatrixMode::FMATRIX_LEFT);
        SetFmatrix(1U, static_cast<uint16_t>(kBlkV), padList, FmatrixMode::FMATRIX_RIGHT);

        AicPipeState ps{};
        uint32_t cBuf = 0U;
        uint32_t kLoadedChunks = 0U;
        uint32_t vLoadedChunks = 0U;
        bool qPrefetched = false;
        bool k0Prefetched = false;
        bool kResBusy = false;

        FsStep ring[3] = {};
        uint32_t g1Idx = 0U;
        uint32_t g2Idx = 0U;
        uint32_t g1Slot = 0U;
        uint32_t g2Slot = 0U;

        const uint32_t kChunkStrideElems = 128U * dAlignC0;
        const uint32_t vChunkStrideElems = kBlkV * dAlign16;

#pragma clang loop unroll(disable)
        while (nextG1.valid || g2Idx < g1Idx) {
            // --- Stage G1(g1Idx): Single-Q BMM1 with progressive L1 K residency + l0c0/l0c1 ping-pong ---
            if (nextG1.valid && (g1Idx - g2Idx < 3U)) {
                const uint32_t s = g1Slot;
                ring[s] = nextG1;
                const FsStep& st = ring[s];
                const uint64_t headOff = static_cast<uint64_t>(st.bh) * headStride;
                const uint32_t numChunks = st.curQkBc >> 7U;
                const uint64_t sSlotBase = static_cast<uint64_t>(s) * sSlotElems;

                if (st.bh != ps.lastKBh) {
                    if (kResBusy) {
                        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                        kResBusy = false;
                    }
                    ps.lastKBh = st.bh;
                    kLoadedChunks = 0U;
                    k0Prefetched = false;
                }

                if (!qPrefetched) {
                    if (ps.l1QBusy[0]) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0); ps.l1QBusy[0] = false; }
                    LoadNd2Nz(l1Q, qGm, headOff + static_cast<uint64_t>(st.qStart) * D, Br, D, D, Br);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                }
                qPrefetched = false;

                GlobalTensor<T>& kSrc = (st.bh < fullHeads) ? kGmBulk : kGm;
                if ((0U >= kLoadedChunks) && !k0Prefetched) {
                    LoadNd2Nz(l1KRes, kSrc, headOff, 128U, D, D, 128U);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                }
                k0Prefetched = false;

                if constexpr (std::is_same_v<T, half>) {
                    const uint32_t kC0 = dAlignC0 >> 4U;
                    LoadData2DParams ldK(0U, static_cast<uint8_t>(kC0 * 8U), 1U, 0U, 0U, false, 0U);
                    for (uint32_t ci = 0U; ci < numChunks; ++ci) {
                        const uint32_t kb = ci & 1U;
                        const TEventID kEv = (kb == 0U) ? EVENT_ID1 : EVENT_ID7;
                        if ((ci + 1U < numChunks) && (ci + 1U >= kLoadedChunks)) {
                            const TEventID nkEv = (kb == 0U) ? EVENT_ID7 : EVENT_ID1;
                            LoadNd2Nz(l1KRes[(ci + 1U) * kChunkStrideElems], kSrc,
                                      headOff + static_cast<uint64_t>((ci + 1U) * 128U) * D, 128U, D, D, 128U);
                            SetFlag<HardEvent::MTE2_MTE1>(nkEv);
                        }
                        if (ci == 0U) {
                            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                            if (ps.l0aBusy[0]) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID0); ps.l0aBusy[0] = false; }
                            LoadData3DParamsV2Pro ldQ;
                            ldQ.channelSize = static_cast<uint16_t>(dAlignC0);
                            ldQ.extConfig = (static_cast<uint64_t>(Br) << 16U) | static_cast<uint64_t>(dAlignC0);
                            ldQ.fMatrixCtrl = false;
                            LoadData<T>(l0a0, l1Q, ldQ);
                            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                            ps.l1QBusy[0] = true;
                        }
                        if (ci >= kLoadedChunks) {
                            WaitFlag<HardEvent::MTE2_MTE1>(kEv);
                            kLoadedChunks = ci + 1U;
                        }
                        const TEventID bEv = (kb == 0U) ? EVENT_ID5 : EVENT_ID6;
                        LocalTensor<T>& l0bCur = (kb == 0U) ? l0b0 : l0b1;
                        if (ps.l0bBusy[kb]) { WaitFlag<HardEvent::M_MTE1>(bEv); ps.l0bBusy[kb] = false; }
                        LoadData(l0bCur, l1KRes[ci * kChunkStrideElems], ldK);
                        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);

                        LocalTensor<float>& l0cCur = (cBuf == 0U) ? l0c0 : l0c1;
                        MmadParams mp{};
                        mp.m = static_cast<uint16_t>(Br);
                        mp.n = 128U;
                        mp.k = static_cast<uint16_t>(dAlignC0);
                        mp.cmatrixInitVal = true;
                        mp.unitFlag = 3U;
                        Mmad(l0cCur, l0a0, l0bCur, mp);
                        if (ci + 1U == numChunks) {
                            SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                            ps.l0aBusy[0] = true;
                        }
                        SetFlag<HardEvent::M_MTE1>(bEv);
                        ps.l0bBusy[kb] = true;

                        DataCopyCO12DstParams fpS{};
                        fpS.nz2ndEn = true;
                        fpS.nSize = 128U;
                        fpS.mSize = static_cast<uint16_t>(Br);
                        fpS.srcStride = static_cast<uint16_t>(Br);
                        fpS.dstStride = 128U;
                        fpS.quantPre = QuantMode_t::F322F16;
                        fpS.unitFlag = 3U;
                        DataCopy<half, float>(sWsGm[sSlotBase + static_cast<uint64_t>(ci) * 16384ULL], l0cCur, fpS);
                        cBuf ^= 1U;
                    }
                } else {
                    const bool useHalfMDiag = kIsCausal && IsHalfMDiagStep(st, S, D, Br, 1U, hasMaskU);
                    const uint32_t fullChunks = useHalfMDiag ? (numChunks - 1U) : numChunks;
                    uint32_t abBuf = 0U;
                    for (uint32_t ci = 0U; ci < numChunks; ++ci) {
                        const uint32_t kb = ci & 1U;
                        const TEventID kEv = (kb == 0U) ? EVENT_ID1 : EVENT_ID7;
                        if ((ci + 1U < numChunks) && (ci + 1U >= kLoadedChunks)) {
                            const TEventID nkEv = (kb == 0U) ? EVENT_ID7 : EVENT_ID1;
                            LoadNd2Nz(l1KRes[(ci + 1U) * kChunkStrideElems], kSrc,
                                      headOff + static_cast<uint64_t>((ci + 1U) * 128U) * D, 128U, D, D, 128U);
                            SetFlag<HardEvent::MTE2_MTE1>(nkEv);
                        }
                        if (ci == 0U) {
                            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                        }
                        if (ci >= kLoadedChunks) {
                            WaitFlag<HardEvent::MTE2_MTE1>(kEv);
                            kLoadedChunks = ci + 1U;
                        }
                        const uint32_t kChunkOff = ci * kChunkStrideElems;
                        if constexpr (kIsCausal) {
                            if (useHalfMDiag && (ci + 1U == numChunks)) {
#pragma clang loop unroll(disable)
                                for (uint32_t halfIdx = 0U; halfIdx < 2U; ++halfIdx) {
                                    const uint32_t mStart = (halfIdx == 0U) ? 0U : 64U;
                                    const uint32_t mCur = (halfIdx == 0U) ? 128U : 64U;
                                    LocalTensor<float>& l0cHalf = (cBuf == 0U) ? l0c0 : l0c1;
                                    for (uint32_t dOff = 0U; dOff < dAlignC0; dOff += 64U) {
                                        const uint32_t kStep = (dAlignC0 - dOff < 64U) ? (dAlignC0 - dOff) : 64U;
                                        const uint32_t kC0 = kStep >> 3U;
                                        const bool isLastD = (dOff + 64U >= dAlignC0);
                                        const TEventID aEv = (abBuf == 0U) ? EVENT_ID0 : EVENT_ID1;
                                        const TEventID bEv = (abBuf == 0U) ? EVENT_ID5 : EVENT_ID6;
                                        LocalTensor<T>& l0a = (abBuf == 0U) ? l0a0 : l0a1;
                                        LocalTensor<T>& l0b = (abBuf == 0U) ? l0b0 : l0b1;
                                        if (ps.l0aBusy[abBuf]) { WaitFlag<HardEvent::M_MTE1>(aEv); ps.l0aBusy[abBuf] = false; }
                                        if (ps.l0bBusy[abBuf]) { WaitFlag<HardEvent::M_MTE1>(bEv); ps.l0bBusy[abBuf] = false; }

                                        LoadData3DParamsV2Pro ldQ;
                                        ldQ.channelSize = static_cast<uint16_t>(dAlignC0);
                                        ldQ.extConfig = (static_cast<uint64_t>(mStart) << 48U) |
                                                        (static_cast<uint64_t>(dOff) << 32U) |
                                                        (static_cast<uint64_t>(mCur) << 16U) |
                                                        static_cast<uint64_t>(kStep);
                                        ldQ.fMatrixCtrl = false;
                                        LoadData<T>(l0a, l1Q, ldQ);
                                        if ((halfIdx == 1U) && isLastD) {
                                            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                                            ps.l1QBusy[0] = true;
                                        }

                                        LoadData2DParams ldK4(0U, 4U, 1U, 0U, 0U, false, 0U);
                                        const uint32_t c0Base = dOff >> 3U;
                                        for (uint32_t c0 = 0U; c0 < kC0; ++c0) {
                                            LoadData(l0b[c0 * 512U],
                                                     l1KRes[kChunkOff + (c0Base + c0) * 1024U + halfIdx * 512U], ldK4);
                                        }
                                        SetFlag<HardEvent::MTE1_M>(aEv);
                                        WaitFlag<HardEvent::MTE1_M>(aEv);

                                        MmadParams mp{};
                                        mp.m = static_cast<uint16_t>(mCur);
                                        mp.n = 64U;
                                        mp.k = static_cast<uint16_t>(kStep);
                                        mp.cmatrixInitVal = (dOff == 0U);
                                        mp.unitFlag = isLastD ? 3U : 2U;
                                        Mmad(l0cHalf, l0a, l0b, mp);
                                        SetFlag<HardEvent::M_MTE1>(aEv);
                                        SetFlag<HardEvent::M_MTE1>(bEv);
                                        ps.l0aBusy[abBuf] = true;
                                        ps.l0bBusy[abBuf] = true;
                                        abBuf ^= 1U;
                                    }
                                    DataCopyCO12DstParams fpS{};
                                    fpS.nz2ndEn = true;
                                    fpS.nSize = 64U;
                                    fpS.mSize = static_cast<uint16_t>(mCur);
                                    fpS.srcStride = static_cast<uint16_t>(mCur);
                                    fpS.dstStride = 64U;
                                    fpS.quantPre = QuantMode_t::NoQuant;
                                    fpS.unitFlag = 3U;
                                    const uint64_t sHalfOff = sSlotBase + static_cast<uint64_t>(ci) * 16384ULL +
                                                              ((halfIdx == 0U) ? 0ULL : 8192ULL);
                                    DataCopy<float, float>(sWsGm[sHalfOff], l0cHalf, fpS);
                                    cBuf ^= 1U;
                                }
                                continue;
                            }
                        }
                        LocalTensor<float>& l0cCur = (cBuf == 0U) ? l0c0 : l0c1;
                        const bool isLastFullCi = (ci + 1U == fullChunks);
                        for (uint32_t dOff = 0U; dOff < dAlignC0; dOff += 64U) {
                            const uint32_t kStep = (dAlignC0 - dOff < 64U) ? (dAlignC0 - dOff) : 64U;
                            const uint32_t kC0 = kStep >> 3U;
                            const bool isLastD = (dOff + 64U >= dAlignC0);
                            const uint32_t aBuf = (dOff == 0U) ? 0U : 1U;
                            const TEventID aEv = (aBuf == 0U) ? EVENT_ID0 : EVENT_ID1;
                            const TEventID bEv = (abBuf == 0U) ? EVENT_ID5 : EVENT_ID6;
                            const TEventID mEv = (abBuf == 0U) ? EVENT_ID0 : EVENT_ID1;
                            LocalTensor<T>& l0a = (aBuf == 0U) ? l0a0 : l0a1;
                            LocalTensor<T>& l0b = (abBuf == 0U) ? l0b0 : l0b1;

                            if (ci == 0U) {
                                if (ps.l0aBusy[aBuf]) { WaitFlag<HardEvent::M_MTE1>(aEv); ps.l0aBusy[aBuf] = false; }
                                LoadData3DParamsV2Pro ldQ;
                                ldQ.channelSize = static_cast<uint16_t>(dAlignC0);
                                ldQ.extConfig = (static_cast<uint64_t>(dOff) << 32U) |
                                                (static_cast<uint64_t>(Br) << 16U) |
                                                static_cast<uint64_t>(kStep);
                                ldQ.fMatrixCtrl = false;
                                LoadData<T>(l0a, l1Q, ldQ);
                                if ((!useHalfMDiag) && isLastD) {
                                    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
                                    ps.l1QBusy[0] = true;
                                }
                            }
                            if (ps.l0bBusy[abBuf]) { WaitFlag<HardEvent::M_MTE1>(bEv); ps.l0bBusy[abBuf] = false; }
                            LoadData2DParams ldK(0U, static_cast<uint8_t>(kC0 * 8U), 1U, 0U, 0U, false, 0U);
                            LoadData(l0b, l1KRes[kChunkOff + dOff * 128U], ldK);
                            SetFlag<HardEvent::MTE1_M>(mEv);
                            WaitFlag<HardEvent::MTE1_M>(mEv);

                            MmadParams mp{};
                            mp.m = static_cast<uint16_t>(Br);
                            mp.n = 128U;
                            mp.k = static_cast<uint16_t>(kStep);
                            mp.cmatrixInitVal = (dOff == 0U);
                            mp.unitFlag = isLastD ? 3U : 2U;
                            Mmad(l0cCur, l0a, l0b, mp);
                            if (isLastFullCi) {
                                SetFlag<HardEvent::M_MTE1>(aEv);
                                ps.l0aBusy[aBuf] = true;
                            }
                            SetFlag<HardEvent::M_MTE1>(bEv);
                            ps.l0bBusy[abBuf] = true;
                            abBuf ^= 1U;
                        }
                        DataCopyCO12DstParams fpS{};
                        fpS.nz2ndEn = true;
                        fpS.nSize = 128U;
                        fpS.mSize = static_cast<uint16_t>(Br);
                        fpS.srcStride = static_cast<uint16_t>(Br);
                        fpS.dstStride = 128U;
                        fpS.quantPre = QuantMode_t::NoQuant;
                        fpS.unitFlag = 3U;
                        DataCopy<float, float>(sWsGm[sSlotBase + static_cast<uint64_t>(ci) * 16384ULL], l0cCur, fpS);
                        cBuf ^= 1U;
                    }
                }
                PipeBarrier<PIPE_FIX>();
                CrossCoreSetFlag<CC_MODE, PIPE_FIX>(FsFlagSReady(s));

                ++g1Idx;
                g1Slot = (s == 2U) ? 0U : (s + 1U);
                nextG1 = LoadRing3Step<kIsCausal>(g1Idx, coreIdx, usedCores, numQBlocks, numHeads, S, Br, hasMaskU);
                if (nextG1.valid && (nextG1.bh != st.bh)) {
                    SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
                    kResBusy = true;
                }
                if (g1Idx - g2Idx < 3U && nextG1.valid) {
                    continue;
                }
            }

            // --- Stage G2(g2Idx): Single-Q BMM2 with progressive L1 V residency + l0c0/l0c1 ping-pong ---
            if (g2Idx < g1Idx) {
                const uint32_t s = g2Slot;
                const FsStep& st = ring[s];
                const uint64_t headOff = static_cast<uint64_t>(st.bh) * headStride;
                const uint32_t actualS = st.curEffS;
                const uint32_t numSteps = std::is_same_v<T, half> ? (actualS >> 7U) : (actualS >> 6U);
                const uint32_t qPrefetchSi = (numSteps >= 2U) ? (numSteps - 2U) : 0U;
                const uint64_t pSlotBase = static_cast<uint64_t>(s) * sSlotElems;
                const uint64_t oBase = headOff + static_cast<uint64_t>(st.qStart) * D;

                if (st.bh != ps.lastVBh) {
                    if (ps.lastVBh != 0xFFFFFFFFU) {
                        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
                    }
                    ps.lastVBh = st.bh;
                    vLoadedChunks = 0U;
                }

                const bool useHalfMDiag = (!std::is_same_v<T, half>) && kIsCausal &&
                                          IsHalfMDiagStep(st, S, D, Br, 1U, hasMaskU);
                const uint32_t topEnd = st.qStart + 64U;

                GlobalTensor<T>& vSrc = (st.bh < fullHeads) ? vGmBulk : vGm;
                if (0U >= vLoadedChunks) {
                    LoadNd2Nz(l1VRes, vSrc, headOff, kBlkV, D, D, kBlkV);
                    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
                }

                CrossCoreWaitFlag<CC_MODE, PIPE_MTE2>(FsFlagPReady(s));
                if (ps.l1PBusy[0]) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3); ps.l1PBusy[0] = false; }
                if constexpr (!std::is_same_v<T, half> && kIsCausal) {
                    if (useHalfMDiag) {
                        LoadHalfMPChunk(l1P0, pWsGm, pSlotBase, st.qStart, st.curQkBc, 0U, 64U, false);
                    } else {
                        LoadNd2Nz(l1P0, pWsGm, pSlotBase, Br, 64U, 128U, Br);
                    }
                } else if constexpr (!std::is_same_v<T, half>) {
                    LoadNd2Nz(l1P0, pWsGm, pSlotBase, Br, 64U, 128U, Br);
                } else {
                    LoadNd2Nz(l1P0, pWsGm, pSlotBase, Br, 128U, 128U, Br);
                }
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);

                LocalTensor<float>& l0cCur = (cBuf == 0U) ? l0c0 : l0c1;
                for (uint32_t si = 0U; si < numSteps; ++si) {
                    const uint32_t kOff = si * kBlkV;
                    const bool isLastS = (si + 1U == numSteps);
                    const uint32_t b = si & 1U;
                    const TEventID pEv = (b == 0U) ? EVENT_ID3 : EVENT_ID4;
                    const TEventID vEv = (b == 0U) ? EVENT_ID2 : EVENT_ID6;
                    LocalTensor<T>& l1PCur = (b == 0U) ? l1P0 : l1P1;

                    if (!isLastS) {
                        const uint32_t nxtSi = si + 1U;
                        const uint32_t nxtOff = kOff + kBlkV;
                        if (nxtSi >= vLoadedChunks) {
                            const TEventID nxtVEv = (b == 0U) ? EVENT_ID6 : EVENT_ID2;
                            LoadNd2Nz(l1VRes[nxtSi * vChunkStrideElems], vSrc,
                                      headOff + static_cast<uint64_t>(nxtOff) * D, kBlkV, D, D, kBlkV);
                            SetFlag<HardEvent::MTE2_MTE1>(nxtVEv);
                        }
                        const uint32_t nb = b ^ 1U;
                        const TEventID nxtPEv = (nb == 0U) ? EVENT_ID3 : EVENT_ID4;
                        if (ps.l1PBusy[nb]) { WaitFlag<HardEvent::MTE1_MTE2>(nxtPEv); ps.l1PBusy[nb] = false; }
                        if constexpr (!std::is_same_v<T, half> && kIsCausal) {
                            if (useHalfMDiag) {
                                LoadHalfMPChunk((nb == 0U) ? l1P0 : l1P1, pWsGm, pSlotBase, st.qStart, st.curQkBc,
                                                nxtOff, 64U, nxtOff >= topEnd);
                            } else {
                                const uint32_t nxtChunkBase = nxtOff & ~127U;
                                const uint32_t nxtSubCol = nxtOff & 127U;
                                LoadNd2Nz((nb == 0U) ? l1P0 : l1P1, pWsGm,
                                          pSlotBase + static_cast<uint64_t>(nxtChunkBase) * Br + nxtSubCol,
                                          Br, 64U, 128U, Br);
                            }
                        } else if constexpr (!std::is_same_v<T, half>) {
                            const uint32_t nxtChunkBase = nxtOff & ~127U;
                            const uint32_t nxtSubCol = nxtOff & 127U;
                            LoadNd2Nz((nb == 0U) ? l1P0 : l1P1, pWsGm,
                                      pSlotBase + static_cast<uint64_t>(nxtChunkBase) * Br + nxtSubCol,
                                      Br, 64U, 128U, Br);
                        } else {
                            LoadNd2Nz((nb == 0U) ? l1P0 : l1P1, pWsGm,
                                      pSlotBase + static_cast<uint64_t>(nxtOff) * Br, Br, 128U, 128U, Br);
                        }
                        SetFlag<HardEvent::MTE2_MTE1>(nxtPEv);
                    }

                    WaitFlag<HardEvent::MTE2_MTE1>(pEv);
                    if (si >= vLoadedChunks) {
                        WaitFlag<HardEvent::MTE2_MTE1>(vEv);
                        vLoadedChunks = si + 1U;
                    }

                    // All remaining V/P of this G2 are already issued -> async prefetch nextG1's Q (and K[0] on head switch)
                    // over the last 2 BMM2 Mmad steps + Fixpipe(O) (disjoint l1Q on BOTH FP16 & FP32)!
                    if ((si == qPrefetchSi) && nextG1.valid && (nextG1.curBr == Br)) {
                        const uint64_t nHeadOff = static_cast<uint64_t>(nextG1.bh) * headStride;
                        if (ps.l1QBusy[0]) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0); ps.l1QBusy[0] = false; }
                        LoadNd2Nz(l1Q, qGm, nHeadOff + static_cast<uint64_t>(nextG1.qStart) * D, Br, D, D, Br);
                        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
                        qPrefetched = true;
                        if (nextG1.bh != ps.lastKBh) {
                            if (kResBusy) { WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1); kResBusy = false; }
                            ps.lastKBh = nextG1.bh;
                            kLoadedChunks = 0U;
                            LoadNd2Nz(l1KRes, (nextG1.bh < fullHeads) ? kGmBulk : kGm, nHeadOff, 128U, D, D, 128U);
                            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
                            k0Prefetched = true;
                        }
                    }

                    if constexpr (!std::is_same_v<T, half> && kIsCausal) {
                        if (useHalfMDiag) {
                            const bool botOnly = (kOff >= topEnd);
                            const bool isLastTopS = (!botOnly) && (kOff + kBlkV >= topEnd);
                            const TEventID bEv = (b == 0U) ? EVENT_ID5 : EVENT_ID6;
                            LocalTensor<T>& l0bCur = (b == 0U) ? l0b0 : l0b1;
                            if (ps.l0bBusy[b]) { WaitFlag<HardEvent::M_MTE1>(bEv); ps.l0bBusy[b] = false; }
                            LoadData3DParamsV2Pro ldV;
                            ldV.channelSize = static_cast<uint16_t>(dAlign16);
                            ldV.extConfig = (static_cast<uint64_t>(kBlkV) << 16U) | static_cast<uint64_t>(dAlign16);
                            ldV.fMatrixCtrl = true;
                            LoadData<T>(l0bCur, l1VRes[si * vChunkStrideElems], ldV);

                            if (!botOnly) {
                                if (ps.l0aBusy[0]) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID0); ps.l0aBusy[0] = false; }
                                LoadData3DParamsV2Pro ldPT;
                                ldPT.channelSize = static_cast<uint16_t>(kBlkV);
                                ldPT.extConfig = (64ULL << 16U) | static_cast<uint64_t>(kBlkV);
                                ldPT.fMatrixCtrl = false;
                                LoadData<T>(l0a0, l1PCur, ldPT);
                                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);

                                MmadParams mpT{};
                                mpT.m = 64U;
                                mpT.n = static_cast<uint16_t>(dAlign16);
                                mpT.k = static_cast<uint16_t>(kBlkV);
                                mpT.cmatrixInitVal = (si == 0U);
                                mpT.unitFlag = isLastTopS ? 3U : 2U;
                                Mmad(l0c0, l0a0, l0bCur, mpT);
                                SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
                                ps.l0aBusy[0] = true;
                                if (isLastTopS) {
                                    DataCopyCO12DstParams fpOT{};
                                    fpOT.nz2ndEn = true;
                                    fpOT.nSize = static_cast<uint16_t>(D);
                                    fpOT.mSize = 64U;
                                    fpOT.srcStride = 64U;
                                    fpOT.dstStride = D;
                                    fpOT.quantPre = QuantMode_t::NoQuant;
                                    fpOT.unitFlag = 3U;
                                    DataCopy<float, float>(oGm[oBase], l0c0, fpOT);
                                }
                            }

                            if (ps.l0aBusy[1]) { WaitFlag<HardEvent::M_MTE1>(EVENT_ID1); ps.l0aBusy[1] = false; }
                            LoadData3DParamsV2Pro ldPB;
                            ldPB.channelSize = static_cast<uint16_t>(kBlkV);
                            ldPB.extConfig = (static_cast<uint64_t>(botOnly ? 0U : 64U) << 48U) |
                                             (64ULL << 16U) | static_cast<uint64_t>(kBlkV);
                            ldPB.fMatrixCtrl = false;
                            LoadData<T>(l0a1, l1PCur, ldPB);
                            SetFlag<HardEvent::MTE1_MTE2>(pEv);
                            ps.l1PBusy[b] = true;
                            SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
                            WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);

                            MmadParams mpB{};
                            mpB.m = 64U;
                            mpB.n = static_cast<uint16_t>(dAlign16);
                            mpB.k = static_cast<uint16_t>(kBlkV);
                            mpB.cmatrixInitVal = (si == 0U);
                            mpB.unitFlag = isLastS ? 3U : 2U;
                            Mmad(l0c1, l0a1, l0bCur, mpB);
                            SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
                            ps.l0aBusy[1] = true;
                            SetFlag<HardEvent::M_MTE1>(bEv);
                            ps.l0bBusy[b] = true;
                            continue;
                        }
                    }

                    const TEventID aEv = (b == 0U) ? EVENT_ID0 : EVENT_ID1;
                    const TEventID bEv = (b == 0U) ? EVENT_ID5 : EVENT_ID6;
                    LocalTensor<T>& l0a = (b == 0U) ? l0a0 : l0a1;
                    LocalTensor<T>& l0b = (b == 0U) ? l0b0 : l0b1;
                    if (ps.l0aBusy[b]) { WaitFlag<HardEvent::M_MTE1>(aEv); ps.l0aBusy[b] = false; }
                    if (ps.l0bBusy[b]) { WaitFlag<HardEvent::M_MTE1>(bEv); ps.l0bBusy[b] = false; }

                    LoadData3DParamsV2Pro ldP;
                    ldP.channelSize = static_cast<uint16_t>(kBlkV);
                    ldP.extConfig = (static_cast<uint64_t>(Br) << 16U) | static_cast<uint64_t>(kBlkV);
                    ldP.fMatrixCtrl = false;
                    LoadData<T>(l0a, l1PCur, ldP);
                    SetFlag<HardEvent::MTE1_MTE2>(pEv);
                    ps.l1PBusy[b] = true;

                    LoadData3DParamsV2Pro ldV;
                    ldV.channelSize = static_cast<uint16_t>(dAlign16);
                    ldV.extConfig = (static_cast<uint64_t>(kBlkV) << 16U) | static_cast<uint64_t>(dAlign16);
                    ldV.fMatrixCtrl = true;
                    LoadData<T>(l0b, l1VRes[si * vChunkStrideElems], ldV);

                    SetFlag<HardEvent::MTE1_M>(aEv);
                    WaitFlag<HardEvent::MTE1_M>(aEv);

                    MmadParams mp{};
                    mp.m = static_cast<uint16_t>(Br);
                    mp.n = static_cast<uint16_t>(dAlign16);
                    mp.k = static_cast<uint16_t>(kBlkV);
                    mp.cmatrixInitVal = (si == 0U);
                    mp.unitFlag = isLastS ? 3U : 2U;
                    Mmad(l0cCur, l0a, l0b, mp);
                    SetFlag<HardEvent::M_MTE1>(aEv);
                    SetFlag<HardEvent::M_MTE1>(bEv);
                    ps.l0aBusy[b] = true;
                    ps.l0bBusy[b] = true;
                }

                if constexpr (!std::is_same_v<T, half> && kIsCausal) {
                    if (useHalfMDiag) {
                        DataCopyCO12DstParams fpOB{};
                        fpOB.nz2ndEn = true;
                        fpOB.nSize = static_cast<uint16_t>(D);
                        fpOB.mSize = 64U;
                        fpOB.srcStride = 64U;
                        fpOB.dstStride = D;
                        fpOB.quantPre = QuantMode_t::NoQuant;
                        fpOB.unitFlag = 3U;
                        DataCopy<float, float>(oGm[oBase + 64ULL * D], l0c1, fpOB);
                        cBuf = 0U;
                    } else {
                        DataCopyCO12DstParams fpO{};
                        fpO.nz2ndEn = true;
                        fpO.nSize = static_cast<uint16_t>(D);
                        fpO.mSize = static_cast<uint16_t>(Br);
                        fpO.srcStride = static_cast<uint16_t>(Br);
                        fpO.dstStride = D;
                        fpO.quantPre = QuantMode_t::NoQuant;
                        fpO.unitFlag = 3U;
                        DataCopy<float, float>(oGm[oBase], l0cCur, fpO);
                        cBuf ^= 1U;
                    }
                } else {
                    DataCopyCO12DstParams fpO{};
                    fpO.nz2ndEn = true;
                    fpO.nSize = static_cast<uint16_t>(D);
                    fpO.mSize = static_cast<uint16_t>(Br);
                    fpO.srcStride = static_cast<uint16_t>(Br);
                    fpO.dstStride = D;
                    fpO.quantPre = std::is_same_v<T, half> ? QuantMode_t::F322F16 : QuantMode_t::NoQuant;
                    fpO.unitFlag = 3U;
                    DataCopy<T, float>(oGm[oBase], l0cCur, fpO);
                    cBuf ^= 1U;
                }

                ++g2Idx;
                g2Slot = (s == 2U) ? 0U : (s + 1U);
            }
        }

        if (ps.l1QBusy[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        if (kResBusy) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        if (ps.l1PBusy[0]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID3);
        if (ps.l1PBusy[1]) WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID4);
        if (ps.l0aBusy[0]) WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        if (ps.l0aBusy[1]) WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
        if (ps.l0bBusy[0]) WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
        if (ps.l0bBusy[1]) WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
        PipeBarrier<PIPE_FIX>();
    }

    // ========================================================================
    // Phase 2B: 4-Q Whole-Head K-Outer/Q-Outer Causal FP32 Engine (padTensorBytes=3, D>128)
    // - Generalized zero-stack load-balanced Whole-Head + 2-slot DB Split-Head schedule:
    //   * On #15 (64 heads / 20 cores): 52 whole heads + 12 split heads -> ALL 20 cores hold 57.5 or 58.0 chunks (0.69% imb!)
    //   * Bulk: 1.0x Q/K/V, 100% hidden K1/K2/K3/V0/V1/V2/V3/next-Q0K0, compact 10-chunk WS (12.5 MiB)
    //   * Tail: 2-slot double-buffered BMM1(i)/BMM2(i-1) overlap (0.0 us AIV wait!)
    // ========================================================================
    struct Wh4Plan {
        uint32_t baseWaves;
        uint32_t extraWh;
        uint32_t myWholeHeads;
        uint32_t splitStartHead;
        uint32_t splitHeads;
        uint32_t lightCores;
        uint32_t heavyQb1;
        uint32_t myTailCount;
        bool useHalfTail;
    };

#include "flash_attention_full_s_aiv.h"
};

} // namespace NsFlashAttention

#endif
