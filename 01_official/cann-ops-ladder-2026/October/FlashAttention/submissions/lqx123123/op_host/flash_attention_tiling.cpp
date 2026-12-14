/*!
 * \file flash_attention_tiling.cpp
 * \brief FlashAttention Host Tiling Implementation (Ascend 910B / DAV_2201) - v2
 */

#include <algorithm>
#include <cmath>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/flash_attention_tiling_data.h"
#include "../op_kernel/flash_attention_tiling_key.h"

namespace optiling {

static inline uint32_t CeilDivU32(uint32_t a, uint32_t b) {
    return (a + b - 1U) / b;
}

static inline uint32_t CeilAlignU32(uint32_t a, uint32_t b) {
    return ((a + b - 1U) / b) * b;
}

struct CachedPlatformCores {
    uint32_t aicNum;
    uint32_t aivNum;
};

static CachedPlatformCores GetCachedCores(gert::TilingContext* context) {
    static const CachedPlatformCores cores = [&]() {
        fe::PlatFormInfos* pInfo = context->GetPlatformInfo();
        if (pInfo == nullptr) {
            return CachedPlatformCores{20U, 40U};
        }
        auto platform = platform_ascendc::PlatformAscendC(pInfo);
        uint32_t aic = static_cast<uint32_t>(platform.GetCoreNumAic());
        uint32_t aiv = static_cast<uint32_t>(platform.GetCoreNumAiv());
        if (aiv == 0U) aiv = 40U;
        if (aic == 0U) aic = std::max<uint32_t>(1U, aiv / 2U);
        return CachedPlatformCores{aic, aiv};
    }();
    CachedPlatformCores out = cores;
#ifdef LOCAL_CAP_AIV
    if (out.aivNum > static_cast<uint32_t>(LOCAL_CAP_AIV)) {
        out.aivNum = static_cast<uint32_t>(LOCAL_CAP_AIV);
        out.aicNum = std::min<uint32_t>(out.aicNum, std::max<uint32_t>(1U, out.aivNum / 2U));
    }
#endif
#ifdef LOCAL_CAP_AIC
    if (out.aicNum > static_cast<uint32_t>(LOCAL_CAP_AIC)) {
        out.aicNum = static_cast<uint32_t>(LOCAL_CAP_AIC);
    }
#endif
    return out;
}

static ge::graphStatus FlashAttentionTilingFunc(gert::TilingContext* context) {
    const auto* qShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, qShapePtr);
    const auto& qShape = qShapePtr->GetStorageShape();
    OP_CHECK_IF(qShape.GetDimNum() != 4, OP_LOGE(context, "Expected 4D input (B,N,S,D)"), return ge::GRAPH_FAILED);

    const uint32_t B = static_cast<uint32_t>(qShape.GetDim(0));
    const uint32_t N = static_cast<uint32_t>(qShape.GetDim(1));
    const uint32_t S = static_cast<uint32_t>(qShape.GetDim(2));
    const uint32_t D = static_cast<uint32_t>(qShape.GetDim(3));

    auto qDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, qDesc);
    const bool isFp16 = (qDesc->GetDataType() == ge::DT_FLOAT16);

    const auto* maskShapePtr = context->GetOptionalInputShape(3);
    const bool hasMask = (maskShapePtr != nullptr && maskShapePtr->GetStorageShape().GetDimNum() > 0);

    float softmaxScale = 0.0f;
    bool isCausal = false;
    const auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const float* scalePtr = attrs->GetAttrPointer<float>(0);
        if (scalePtr != nullptr) {
            softmaxScale = *scalePtr;
        }
        const bool* causalPtr = attrs->GetAttrPointer<bool>(1);
        if (causalPtr != nullptr) {
            isCausal = *causalPtr;
        }
    }
    if (softmaxScale <= 0.0f) {
        softmaxScale = 1.0f / std::sqrt(static_cast<float>(D));
    }

    const CachedPlatformCores cores = GetCachedCores(context);
    FlashAttentionTilingData* tiling = context->GetTilingData<FlashAttentionTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);

    tiling->B = B;
    tiling->N = N;
    tiling->S = S;
    tiling->D = D;
    tiling->isCausal = isCausal ? 1U : 0U;
    tiling->hasMask = hasMask ? 1U : 0U;
    tiling->scale = softmaxScale;

    // Tier-1: Pure-AIV (ASCENDC_TPL_AIV_ONLY) zero-workspace path for short sequences
    // Monotonic hardware core assignment: activeCores = min(totalHeads, aivNum)
    if ((S <= 16U || (S <= 32U && D <= 32U)) && D <= 256U) {
        const uint32_t totalHeads = B * N;
        const uint32_t dPad = CeilAlignU32(D, 8U);
        const uint32_t usedAiv = std::min<uint32_t>(totalHeads, cores.aivNum);

        tiling->Br = S;
        tiling->Bc = S;
        tiling->dAlignC0 = dPad;
        tiling->dAlign16 = CeilAlignU32(D, 16U);
        tiling->numQBlocks = 1U;
        tiling->totalTasks = totalHeads;
        tiling->usedCores = usedAiv;
        tiling->perCoreWsBytes = 0U;
        tiling->sSlotBytes = 0U;
        tiling->pSlotBytes = 0U;
        tiling->oSlotBytes = 0U;
        tiling->headMode = 0U;
        tiling->padTensorBytes = 0U;

        currentWorkspace[0] = 0U;
        const uint32_t elemBytesTiny = isFp16 ? 2U : 4U;
        const bool isFastTiny = (S >= 2U && S <= 8U) && (D == 16U || D == 32U) &&
                                (((D * elemBytesTiny) & 31U) == 0U) && (totalHeads <= usedAiv);
        if (isFastTiny) {
            // Swept optimal 8 AIV (1 sub-cluster) w/ early-exit on idle cores (beats 1/4/12/16/21 by -0.4..1.0 us)
            context->SetBlockDim(std::max<uint32_t>(usedAiv, std::min<uint32_t>(cores.aivNum, 8U)));
            context->SetTilingKey(hasMask
                ? GET_TPL_TILING_KEY(FLASHATTENTION_TPL_SCH_MODE_TINY_MASKED)
                : GET_TPL_TILING_KEY(FLASHATTENTION_TPL_SCH_MODE_TINY_NOMASK));
        } else {
            context->SetBlockDim(usedAiv);
            context->SetTilingKey(GET_TPL_TILING_KEY(FLASHATTENTION_TPL_SCH_MODE_PURE_AIV));
        }
        return ge::GRAPH_SUCCESS;
    }

    // Tier-1B: Pure-AIV (AIV_ONLY) Zigzag-Paired Causal D=64 Fast Path (32 < S <= 64, S%16==0, FP16, NoMask)
    // Eliminates the fixed +1.75 us 910B4 CV-Mix Stars launch tax while staying < 32 AIV (24 AIV on 8 heads, S=48).
    const uint32_t totalHeadsEarly = B * N;
    const uint32_t causalPairsPerHead = S >> 4U;
    if (isFp16 && isCausal && (!hasMask) && (S > 32U) && (S <= 64U) && ((S & 15U) == 0U) &&
        (D == 64U) && (totalHeadsEarly * causalPairsPerHead <= std::min<uint32_t>(cores.aivNum, 30U))) {
        const uint32_t totalPairs = totalHeadsEarly * causalPairsPerHead;
        tiling->Br = 16U;
        tiling->Bc = S;
        tiling->dAlignC0 = 64U;
        tiling->dAlign16 = 64U;
        tiling->numQBlocks = causalPairsPerHead;
        tiling->totalTasks = totalPairs;
        tiling->usedCores = totalPairs;
        tiling->perCoreWsBytes = 0U;
        tiling->sSlotBytes = 0U;
        tiling->pSlotBytes = 0U;
        tiling->oSlotBytes = 0U;
        tiling->headMode = 1U;
        tiling->padTensorBytes = 0U;
        currentWorkspace[0] = 0U;
        context->SetBlockDim(totalPairs);
        context->SetTilingKey(GET_TPL_TILING_KEY(FLASHATTENTION_TPL_SCH_MODE_PURE_AIV));
        return ge::GRAPH_SUCCESS;
    }

    // Tier-2: High-performance CV Cooperative engine (Bare Cube Mmad + Dual AIV Softmax)
    const uint32_t elemBytes = isFp16 ? 2U : 4U;
    const uint32_t c0Size = isFp16 ? 16U : 8U;
    const uint32_t dAlignC0 = CeilAlignU32(D, c0Size);
    const uint32_t dAlign16 = CeilAlignU32(D, 16U);
    const uint32_t rowBytes = D * elemBytes;
    const uint32_t totalHeads = B * N;
    const uint32_t headBcCand = CeilAlignU32(S, 64U);

    // Tier-2S: Single-Pass Full-S (splitS2=0, 32 < S <= 1024, directOut, D <= 256)
    // Eliminates oWsGm, oAcc UB, and all O_inc Fixpipe/V2 rescaling; dual-L0C accumulates full D<=256 -> direct Fixpipe(oGm).
    // Numerical guard: FP16 sWsGm loses logit resolution when softmaxScale * sqrt(D) > 2.0 (falls back to FP32-score Tier-2).
    const bool directOut = ((rowBytes & 31U) == 0U) && ((D & 15U) == 0U);
    const bool fp16LogitSafe = (!isFp16) || (softmaxScale * std::sqrt(static_cast<float>(D)) <= 2.0f);

    // Tier-2S-1:1: Dedicated MIX_AIC_1_1 (<=16 AIC : <=16 AIV < 32 AIV 910B4 Stars cliff) for FP32 Non-Causal Masked
    // small-S where 64-float-aligned full Mask (S*S*4 <= 64 KiB) fits 100% resident in UB & D<=64 fits 320 KiB disjoint L1.
    // Pairs 2 consecutive heads of the SAME batch per AIC:AIV -> 2x fewer Mask GM reads, 4x less L2 contention,
    // balanced waves once totalPairs >= 8, and +2048B workspace skew breaking power-of-2 L2 bank aliasing.
    if ((!isFp16) && hasMask && (!isCausal) && (S > 32U) && ((S & 63U) == 0U) &&
        (static_cast<uint64_t>(S) * S * 4ULL <= 65536ULL) &&
        (D >= 16U) && (D <= 64U) && directOut && ((N & 1U) == 0U) && (totalHeads >= 16U)) {
        const uint32_t totalPairs = totalHeads >> 1U;
        const uint32_t usedAic = std::min<uint32_t>(totalPairs, std::min<uint32_t>(cores.aicNum, 16U));
        const uint32_t sSlotBytes = CeilAlignU32(S * S * 4U, 512U);
        const uint32_t perCoreWsBytes = 2U * sSlotBytes + 2048U;

        tiling->Br = S;
        tiling->Bc = S;
        tiling->dAlignC0 = dAlignC0;
        tiling->dAlign16 = dAlign16;
        tiling->numQBlocks = 1U;
        tiling->totalTasks = totalPairs;
        tiling->usedCores = usedAic;
        tiling->perCoreWsBytes = perCoreWsBytes;
        tiling->sSlotBytes = sSlotBytes;
        tiling->pSlotBytes = sSlotBytes;
        tiling->oSlotBytes = 0U;
        tiling->headMode = 3U;
        tiling->padTensorBytes = 0U;

        currentWorkspace[0] = static_cast<size_t>(usedAic) * static_cast<size_t>(perCoreWsBytes);
        context->SetBlockDim(usedAic);
        context->SetTilingKey(GET_TPL_TILING_KEY(FLASHATTENTION_TPL_SCH_MODE_SMALL_FP32_1_1));
        return ge::GRAPH_SUCCESS;
    }

    if (S > 32U && S <= 1024U && dAlign16 <= 256U && directOut && fp16LogitSafe) {
        const uint32_t sAlign64 = headBcCand;
        const uint64_t qBytes = static_cast<uint64_t>(totalHeads) * static_cast<uint64_t>(S) *
                                static_cast<uint64_t>(D) * static_cast<uint64_t>(elemBytes);
        // Avoid 910B4 >=32 AIV (+5.17 us) Stars cross-cluster cliff on < 1 MiB Q small L2 workloads (#03/#04);
        // #06 (qBytes=1 MiB, 32 tasks) stays 20-AIC (2 waves beats 3-wave 12-AIC on live 910B4: 18.04 vs 18.60 us).
        const uint32_t aicCap = (qBytes < (1ULL << 20)) ? std::min<uint32_t>(cores.aicNum, 12U) : cores.aicNum;

        uint32_t Br = 64U;
        if (S <= 64U) {
            if (totalHeads * CeilDivU32(S, 16U) <= aicCap) {
                Br = 16U;
            } else if (totalHeads * CeilDivU32(S, 32U) <= aicCap) {
                Br = 32U;
            } else {
                Br = 64U;
            }
        } else if (isCausal && hasMask && S <= 128U) {
            // Keep Br=128 (>= S) so causal+all-(-inf)-mask rows evaluate full S keys without Q-block truncation
            Br = 128U;
        } else if (S >= 128U && totalHeads * CeilDivU32(S, 128U) >= aicCap) {
            // Maximize Cube M=128 reuse & halve K/V reads once tasks saturate all active AIC cores
            Br = 128U;
        } else if (S >= 128U && totalHeads * CeilDivU32(S, 64U) >= aicCap) {
            Br = 64U;
        } else {
            Br = 32U;
        }

        const uint32_t numQBlocks = CeilDivU32(S, Br);
        const uint32_t totalTasks = totalHeads * numQBlocks;
        const uint32_t usedAic = std::min<uint32_t>(totalTasks, aicCap);
        const uint32_t sSlotBytes = CeilAlignU32(Br * sAlign64 * elemBytes, 512U);
        const uint32_t pSlotBytes = sSlotBytes;
        // Dual-Q Pair K/V-reuse engine (FP16 FullS): pairs (qb0, qb1) of same head in 512 KiB L1 -> 2x fewer K & V L2 reads!
        // D<=128: streaming pair (requires >=32 KiB KV/head & totPairs >= 3*usedAic: #09/#11);
        // D>128: L1-cached contiguous K[0..6] & V[0..6] (448 KiB + 64 KiB Q/P = 512 KiB exact fit: #12/#14)!
        const uint32_t sAlign16 = CeilAlignU32(S, 16U);
        const bool fsKvRes = (dAlign16 <= 128U) &&
                             (sAlign64 * dAlignC0 * elemBytes <= 131072U) &&
                             (sAlign16 * dAlignC0 * elemBytes <= 131072U) &&
                             (!isCausal || (numQBlocks == 1U) || (((Br & 127U) == 0U) && ((totalHeads % usedAic) == 0U)));
        const uint32_t totPairs = totalHeads * (numQBlocks >> 1U);
        const bool usePairMode = (totalTasks > usedAic) && !fsKvRes &&
                                 (Br == 128U) && (numQBlocks >= 2U) &&
                                 (totalTasks >= 4U * usedAic) &&
                                 (static_cast<uint64_t>(S) * dAlignC0 * elemBytes >= 32768ULL) &&
                                 (isFp16
                                      ? ((dAlign16 <= 128U) ? (totPairs >= 3U * usedAic) : (dAlignC0 <= 256U))
                                      : (dAlignC0 <= 256U));
        // 4-Q Whole-Head K-Outer/Q-Outer Causal FP32 Engine (padTensorBytes=3, compact 10-chunk causal WS):
        // When 3*Q + 1*K = 512 KiB L1 fit (Br*dAlignC0*4 <= 128 KiB, D>128, numQBlocks==4, totalHeads>=usedAic, #15):
        // Bulk fullWaves process whole heads (1x Q/K/V loads, 4x32 KiB L0C K=64 DB); tail heads split across 16 cores!
        const bool useWholeHead4Mode =
            (!isFp16) && isCausal && (!hasMask) &&
            (Br == 128U) && (numQBlocks == 4U) && ((S % Br) == 0U) &&
            (dAlign16 > 128U) && (dAlignC0 <= 256U) &&
            (totalHeads >= usedAic);
        // 2-Q Whole-Head Fused Causal FP16 Engine (padTensorBytes=6, 2-slot 96 KiB compact causal WS):
        // When an entire 2-Q head Q+K+V+P fits 2-slot DB in 512 KiB L1 (dAlignC0<=64, Br=128, numQBlocks=2, S%128==0, #09!):
        // Fuses qb0(128x128) + qb1(128x256) into 1 CV sync/head + 3-way balanced tail (7 -> 4 CV steps/core, 0 strip loop)!
        const bool useWh2CausalFp16 = (!useWholeHead4Mode) &&
                                      isFp16 && isCausal && (!hasMask) &&
                                      (Br == 128U) && (numQBlocks == 2U) && ((S & 127U) == 0U) &&
                                      (dAlignC0 <= 64U) && (totalHeads >= usedAic);
        // Opus 3-Slot Ring Row-Split (padTensorBytes=4, 3-slot WS, 100% L1 K+V residency):
        // When an entire head's K + V + Q + P fit simultaneously in 512 KiB L1 (D<=128, S%128==0, totalHeads>=usedAic):
        // G1(0..2) -> steady G2(k), G1(k+3) on slot=k%3 via native CrossCoreSetFlag<2> (v/g=2.0, zero Slot_free, 0 pair stall,
        // halves WS on #13 from 22.5 -> 11.25 MiB so K+V+Mask+WS fits inside 910B4 96 MiB L2!).
        const uint64_t ring3KvBytes = static_cast<uint64_t>(sAlign64) * static_cast<uint64_t>(dAlignC0) * elemBytes;
        const uint64_t ring3QBytes  = static_cast<uint64_t>(Br) * static_cast<uint64_t>(dAlignC0) * elemBytes;
        const bool useRing3Mode = (!useWholeHead4Mode) && (!useWh2CausalFp16) && usePairMode &&
                                  (Br == 128U) && (dAlign16 <= 128U) && ((S & 127U) == 0U) &&
                                  (totalHeads >= usedAic) &&
                                  (isFp16 || (!isCausal) || hasMask) &&
                                  (ring3KvBytes <= 196608ULL) &&
                                  (2ULL * ring3KvBytes + 2ULL * ring3QBytes <= 524288ULL);
        // 4-Q Whole-Head + DB Singleton FP32 Non-Causal D<=128 engine (padTensorBytes=7, 5-slot WS = 25 MiB on #08):
        // K (256 KiB <= 384 KiB L1) & V (256 KiB <= 320 KiB L1) reside 100% in L1 across all 4 Q-blocks;
        // unit 0 (Wh4, slots 0..3) overlaps unit 1 (Single, slot 4) via existing FsFlagSReady/PReady(0..4) -> 0 AIV wait,
        // cutting total K+V reads 56->36 (-35.7%, -10 MiB L2) & heavy-core K+V 3->2 (-33.3%)!
        const bool useFp32Wh4DbMode = (!useWholeHead4Mode) && (!useWh2CausalFp16) && (!useRing3Mode) && usePairMode &&
                                      (!isFp16) && (!isCausal) && (Br == 128U) && (numQBlocks == 4U) &&
                                      ((S & 127U) == 0U) && (dAlignC0 <= 128U) && (sAlign64 <= 512U) &&
                                      (totalHeads >= usedAic) && (totalHeads < 2U * usedAic) &&
                                      ((totalHeads - usedAic) * 4U <= usedAic);
        // Whole-Head-6 + 3->5 Balanced Tail L1 K/V-reuse engine (padTensorBytes=5, 6 full slots = 22.5 MiB WS on #12!):
        // For FP16 Non-Causal D>128, numQBlocks==6 (S=768: 6x64 KiB K/V fits 100% in 448/512 KiB L1!), bulk full waves
        // run all 6 Q-blocks same-head (1.0x K/V!) & algebraic 5*rem==3*usedAic tail cuts straggler K/V loads 4 -> 2 (-50%)!
        bool useNonCausalWh6Mode = false;
        bool wh6HasTail = false;
        if ((!useWholeHead4Mode) && (!useWh2CausalFp16) && (!useRing3Mode) && (!useFp32Wh4DbMode) && usePairMode &&
            isFp16 && (!isCausal) && (Br == 128U) && (numQBlocks == 6U) && ((S & 127U) == 0U) &&
            (dAlignC0 > 128U) && (dAlignC0 <= 256U) && (totalHeads >= usedAic)) {
            const uint32_t remB = totalHeads % usedAic;
            useNonCausalWh6Mode = (remB == 0U) || (((remB % 3U) == 0U) && ((remB / 3U) * 5U == usedAic));
            wh6HasTail = (remB > 0U);
        }
        // 3-Q Triple L1 K/V reuse (6-slot DB, padTensorBytes=2):
        // - FP16: non-causal D>128 when sAlign64 <= 896 (fallback when Wh6 doesn't apply)
        // - FP32: D<=128 when sAlign64 <= 768 (fallback when Ring3/Fp32Wh4Db don't apply)
        const bool useTripleMode = (!useWholeHead4Mode) && (!useWh2CausalFp16) && (!useRing3Mode) &&
                                   (!useFp32Wh4DbMode) && (!useNonCausalWh6Mode) &&
                                   usePairMode && (numQBlocks >= 3U) &&
                                   (isFp16
                                        ? (!isCausal && (dAlignC0 > 128U) && (sAlign64 <= 896U))
                                        : ((dAlignC0 <= 128U) && (sAlign64 <= 768U) &&
                                           (isCausal ? (numQBlocks == 3U)
                                                     : (((numQBlocks % 3U) == 0U) ||
                                                        (totalHeads * (numQBlocks / 3U) >= 3U * usedAic)))));
        // Whole-Head-8 + 3->5 Balanced Tail L1 K/V-reuse engine (padTensorBytes=5, 36 compact 32 KiB chunks = 22.5 MiB WS):
        // For FP16 Causal NoMask D>128, numQBlocks==8 (S=1024, #14!), bulk full waves run all 8 Q-blocks same-head (1.0x K/V!)
        // and algebraic 5*rem==3*usedAic tail splits every 3 heads across 5 balanced roles (57-58 chunks, 1.0069x)!
        bool useCausalQuadMode = false;
        if ((!useWholeHead4Mode) && (!useWh2CausalFp16) && (!useRing3Mode) && (!useFp32Wh4DbMode) &&
            (!useNonCausalWh6Mode) && (!useTripleMode) && usePairMode &&
            isFp16 && isCausal && (!hasMask) && (Br == 128U) && (numQBlocks == 8U) &&
            ((S & 127U) == 0U) && (dAlignC0 > 128U) && (dAlignC0 <= 256U) && (totalHeads >= usedAic)) {
            const uint32_t remB = totalHeads % usedAic;
            useCausalQuadMode = (remB == 0U) || (((remB % 3U) == 0U) && ((remB / 3U) * 5U == usedAic));
        }
        // Unified in-place sWsGm == pWsGm:
        // - WholeHead4: 10 compact 64 KiB causal chunks (640 KiB/core = 12.5 MiB total!)
        // - Wh2CausalFp16: 2 slots of 3x32 KiB causal chunks + 2048B L2 skew (194 KiB/core = 3.8 MiB total!)
        // - CausalQuad (Wh8): 36 compact 32 KiB causal chunks (1152 KiB/core = 22.5 MiB total; 48M QKV+22.5M WS << 96M L2!)
        // - NonCausalWh6: 6 full slots (1152 KiB/core = 22.5 MiB total on #12!)
        // - Fp32Wh4Db: 5 full slots (25 MiB << 96 MiB L2 on #08)
        // - Ring3: 3-slot (halves WS on #13: 22.5 -> 11.25 MiB; #10: 15 -> 11.25 MiB; #11: 10 -> 7.5 MiB)
        // - Triple: 6-slot, Pair: 4-slot, Single/Core: 2-slot
        const uint32_t effSlotBytes = useWh2CausalFp16
                                    ? (5U * 16384U)
                                    : ((useWholeHead4Mode || useCausalQuadMode)
                                           ? CeilAlignU32(128U * 128U * elemBytes, 512U)
                                           : sSlotBytes);
        const uint32_t perCoreWsBytes = useWh2CausalFp16
                                      ? (3U * effSlotBytes + 2048U)
                                      : (useWholeHead4Mode
                                             ? (10U * effSlotBytes)
                                             : (useCausalQuadMode
                                                    ? (36U * effSlotBytes)
                                                    : (useNonCausalWh6Mode
                                                           ? (((totalHeads >= 2U * usedAic) ? 12U : (wh6HasTail ? 10U : 6U)) * sSlotBytes)
                                                           : (useFp32Wh4DbMode
                                                                  ? (5U * sSlotBytes)
                                                                  : (useRing3Mode
                                                                         ? (3U * sSlotBytes)
                                                                         : ((useTripleMode ? 6U : (usePairMode ? 4U : 2U)) * sSlotBytes))))));

        tiling->Br = Br;
        tiling->Bc = sAlign64;
        tiling->dAlignC0 = dAlignC0;
        tiling->dAlign16 = dAlign16;
        tiling->numQBlocks = numQBlocks;
        tiling->totalTasks = totalTasks;
        tiling->usedCores = usedAic;
        tiling->perCoreWsBytes = perCoreWsBytes;
        tiling->sSlotBytes = effSlotBytes;
        tiling->pSlotBytes = effSlotBytes;
        tiling->oSlotBytes = 0U;
        tiling->headMode = 3U;
        tiling->padTensorBytes = useWholeHead4Mode ? 3U
                               : (useWh2CausalFp16 ? 6U
                                                   : (useFp32Wh4DbMode ? 7U
                                                                       : ((useCausalQuadMode || useNonCausalWh6Mode) ? 5U
                                                                                                                     : (useRing3Mode ? 4U : (useTripleMode ? 2U : (usePairMode ? 1U : 0U))))));

        const bool isSingle64 = (totalTasks <= usedAic) && (S <= 64U) && ((S & 15U) == 0U) && (D <= 64U) &&
                                (Br == 64U) && (numQBlocks == 1U) && (isCausal || (S == 64U)) &&
                                ((isFp16 && !hasMask) || ((!isFp16) && hasMask && (S == 64U)));
        if (isSingle64) {
            // Single-slot + 2048B L2 bank skew (breaks exact 16/32 KiB power-of-2 aliasing across 8 cores!)
            tiling->perCoreWsBytes = sSlotBytes + 2048U;
        }
        currentWorkspace[0] = static_cast<size_t>(usedAic) * static_cast<size_t>(tiling->perCoreWsBytes);
        context->SetBlockDim(usedAic);
        if (totalTasks <= usedAic) {
            if (isSingle64) {
                context->SetTilingKey(GET_TPL_TILING_KEY(FLASHATTENTION_TPL_SCH_MODE_SINGLE64));
            } else {
                context->SetTilingKey(GET_TPL_TILING_KEY(FLASHATTENTION_TPL_SCH_MODE_FULL_S_SINGLE));
            }
        } else if (!hasMask) {
            context->SetTilingKey(GET_TPL_TILING_KEY(FLASHATTENTION_TPL_SCH_MODE_FULL_S_NOMASK));
        } else {
            context->SetTilingKey(GET_TPL_TILING_KEY(FLASHATTENTION_TPL_SCH_MODE_FULL_S_MASKED));
        }
        return ge::GRAPH_SUCCESS;
    }

    // Tier-2A: Whole-Head L1-Resident K/V Engine when an entire head's K & V fit in a 64 KiB L1 slot
    // and whole-head assignment matches or exceeds Q-block core wave occupancy.
    const bool candHeadPad = (!hasMask) && ((rowBytes & 31U) == 16U) && fp16LogitSafe;
    uint32_t hrBr = 64U;
    if (isFp16) {
        if (dAlign16 <= 128U &&
            ((!isCausal && S > 96U && CeilAlignU32(S, 128U) == headBcCand) ||
             (isCausal && ((candHeadPad && S > 128U) || S > 192U)))) {
            hrBr = 128U;
        }
    } else {
        if (!isCausal && S > 96U && headBcCand == 128U && dAlign16 <= 128U) {
            hrBr = 128U;
        }
    }
    const uint32_t hrNumQBlocks = CeilDivU32(S, hrBr);
    const uint64_t hrQBytes = static_cast<uint64_t>(totalHeads) * static_cast<uint64_t>(S) *
                              static_cast<uint64_t>(D) * static_cast<uint64_t>(elemBytes);
    // Avoid 910B4 >=32 AIV (+5.17 us) & >12 AIC (+1.5 us live-verified in 6b0b35c6) Stars steps on < 6 MiB HR workloads:
    const uint32_t hrAicCap = (4ULL * hrQBytes < (6ULL << 20)) ? std::min<uint32_t>(cores.aicNum, 12U) : cores.aicNum;
    const bool canHeadResident =
        (S > 32U) && (headBcCand <= 256U) && (dAlign16 <= 256U) &&
        (headBcCand * dAlign16 * elemBytes <= 65536U) &&
        (hrBr * dAlign16 * 4U <= 65536U) &&
        (hrBr * headBcCand * elemBytes <= 65536U) &&
        ((totalHeads >= hrAicCap) ||
         (CeilDivU32(totalHeads, hrAicCap) * hrNumQBlocks <=
          CeilDivU32(totalHeads * hrNumQBlocks, hrAicCap)));

    if (canHeadResident) {
        const uint32_t usedAic = std::min<uint32_t>(totalHeads, hrAicCap);
        const bool useHeadPad = candHeadPad;
        const bool useFp16HrS = useHeadPad && isFp16;
        const uint32_t hrFullWaves = totalHeads / usedAic;
        const uint32_t hrRemHeads = totalHeads - hrFullWaves * usedAic;
        const bool useHrFusedCausal =
            useFp16HrS && isCausal && (!hasMask) &&
            (S > 64U) && (S <= 192U) && (dAlign16 <= 128U) &&
            ((hrRemHeads == 0U) || (totalHeads <= usedAic));
        const uint32_t Br = useHrFusedCausal ? 64U : hrBr;
        const uint32_t Bc = headBcCand;
        const uint32_t numQBlocks = useHrFusedCausal ? 1U : hrNumQBlocks;
        const uint32_t sPad16 = CeilAlignU32(S, 16U);

        const uint32_t fusedElems = (S <= 128U) ? 12288U : 24576U;
        const uint32_t sSlotBytes = useHrFusedCausal
            ? CeilAlignU32(fusedElems * elemBytes, 512U)
            : CeilAlignU32(Br * Bc * (useFp16HrS ? elemBytes : 4U), 512U);
        const uint32_t pSlotBytes = useHrFusedCausal
            ? sSlotBytes
            : CeilAlignU32(Br * Bc * elemBytes, 512U);
        // FP16 headMode=2/4 uses in-place sWs==pWs and direct Fixpipe(oGm) (zero oWsGm!)
        const uint32_t oSlotBytes = useFp16HrS ? 0U : CeilAlignU32(Br * dAlign16 * elemBytes, 512U);
        const uint32_t padTensorBytes = useHeadPad ? CeilAlignU32(sPad16 * dAlign16 * elemBytes, 512U) : 0U;
        const uint32_t perCoreWsBytes = useFp16HrS
            ? (2U * (sSlotBytes + 3U * padTensorBytes))
            : (2U * (sSlotBytes + pSlotBytes + oSlotBytes + 3U * padTensorBytes));
        // Phase-2 shared tail pre-pad workspace appended after per-core slots only for headMode=2 (fused headMode=4 is 0-SyncAll!)
        const uint32_t fullWaves = hrFullWaves;
        const uint32_t remHeads = hrRemHeads;
        const size_t sharedTailWsBytes = (useFp16HrS && (!useHrFusedCausal) && fullWaves > 0U && remHeads > 0U && numQBlocks > 1U)
            ? (3ULL * static_cast<size_t>(remHeads) * static_cast<size_t>(padTensorBytes))
            : 0ULL;

        tiling->Br = Br;
        tiling->Bc = Bc;
        tiling->dAlignC0 = dAlignC0;
        tiling->dAlign16 = dAlign16;
        tiling->numQBlocks = numQBlocks;
        tiling->totalTasks = totalHeads * numQBlocks;
        tiling->usedCores = usedAic;
        tiling->perCoreWsBytes = perCoreWsBytes;
        tiling->sSlotBytes = sSlotBytes;
        tiling->pSlotBytes = pSlotBytes;
        tiling->oSlotBytes = oSlotBytes;
        tiling->headMode = useHrFusedCausal ? 4U : (useHeadPad ? 2U : 1U);
        tiling->padTensorBytes = padTensorBytes;

        currentWorkspace[0] = static_cast<size_t>(usedAic) * static_cast<size_t>(perCoreWsBytes) + sharedTailWsBytes;
        context->SetBlockDim(usedAic);
        context->SetTilingKey(GET_TPL_TILING_KEY(FLASHATTENTION_TPL_SCH_MODE_SPLIT_AND_HR));
        return ge::GRAPH_SUCCESS;
    }

    uint32_t Br = 64U;
    uint32_t Bc = 128U;
    if (S <= 32U) {
        Br = 32U;
        Bc = 32U;
    } else if (isFp16) {
        const uint32_t tasksIf128 = B * N * CeilDivU32(S, 128U);
        if (dAlign16 <= 128U && S >= 512U) {
            Br = (tasksIf128 >= cores.aicNum) ? 128U : 64U;
            Bc = 256U;
        } else if (dAlign16 <= 128U && S >= 128U) {
            Br = (tasksIf128 >= cores.aicNum) ? 128U : 64U;
            Bc = 128U;
        } else if (dAlign16 > 128U && S >= 512U && tasksIf128 >= cores.aicNum && (!isCausal || S >= 1024U)) {
            Br = 128U;
            Bc = 256U;
        } else if (dAlign16 > 128U && S >= 128U && tasksIf128 >= cores.aicNum) {
            Br = 128U;
            Bc = 128U;
        } else {
            Br = 64U;
            Bc = (S <= 64U) ? 64U : 128U;
        }
    } else {
        // FP32 path: Br=128, Bc=128 across D <= 256 (L1 D-chunked when dAlignC0 > 128) -> halves K/V HBM reads!
        const uint32_t tasksIf128 = B * N * CeilDivU32(S, 128U);
        if (S >= 128U && tasksIf128 >= cores.aicNum) {
            Br = 128U;
            Bc = 128U;
        } else {
            Br = 64U;
            Bc = (dAlign16 > 128U || S <= 64U) ? 64U : 128U;
        }
    }

    const uint32_t numQBlocks = CeilDivU32(S, Br);
    const uint32_t totalTasks = B * N * numQBlocks;
    uint32_t usedAic = std::min<uint32_t>(totalTasks, cores.aicNum);
    // Avoid 910B4 >=32 AIV (+5.17 us) Stars cross-cluster cliff on ultra-short S <= 32 CV launches!
    if (S <= 32U && usedAic > 12U) {
        usedAic = 12U;
    }

    // Precision-safe 3-slot workspace ring (WS_SLOTS = 3, preLaunch = 2):
    // - S & O_inc stay FP32 (guarantees 100% Softmax & unnormalized PV precision across wide logit ranges & masks!)
    // - P uses T (FP16 for FP16 -> halves P write/read traffic)
    // Max total workspace: 20 * 3 * 320 KiB = 18.75 MiB (100% L2-resident on 910B4 96 MiB L2)
    const uint32_t sSlotBytes = CeilAlignU32(Br * Bc * 4U, 512U);
    const uint32_t pSlotBytes = CeilAlignU32(Br * Bc * elemBytes, 512U);
    const uint32_t oSlotBytes = CeilAlignU32(Br * dAlign16 * 4U, 512U);
    const uint32_t perCoreWsBytes = 3U * (sSlotBytes + pSlotBytes + oSlotBytes);

    tiling->Br = Br;
    tiling->Bc = Bc;
    tiling->dAlignC0 = dAlignC0;
    tiling->dAlign16 = dAlign16;
    tiling->numQBlocks = numQBlocks;
    tiling->totalTasks = totalTasks;
    tiling->usedCores = usedAic;
    tiling->perCoreWsBytes = perCoreWsBytes;
    tiling->sSlotBytes = sSlotBytes;
    tiling->pSlotBytes = pSlotBytes;
    tiling->oSlotBytes = oSlotBytes;
    tiling->headMode = 0U;
    tiling->padTensorBytes = 0U;

    // Allocate exact user workspace (bypassed sysWorkspace offset in kernel)
    currentWorkspace[0] = static_cast<size_t>(usedAic) * static_cast<size_t>(perCoreWsBytes);
    context->SetBlockDim(usedAic);
    context->SetTilingKey(GET_TPL_TILING_KEY(FLASHATTENTION_TPL_SCH_MODE_SPLIT_AND_HR));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForFlashAttention([[maybe_unused]] gert::TilingParseContext* context) {
    return ge::GRAPH_SUCCESS;
}

struct FlashAttentionCompileInfo {};

IMPL_OP_OPTILING(FlashAttention).Tiling(FlashAttentionTilingFunc).TilingParse<FlashAttentionCompileInfo>(TilingParseForFlashAttention);

} // namespace optiling
