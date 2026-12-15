#include <algorithm>
#include <cstring>
#include "register/op_impl_registry.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/quant_batch_mat_mul_v3_tiling_data.h"
#include "../op_kernel/quant_batch_mat_mul_v3_tiling_key.h"

namespace optiling {

using namespace NsQuantBatchMatMulV3;

static inline uint32_t CeilDiv(uint32_t value, uint32_t divisor)
{
    return (value + divisor - 1U) / divisor;
}

static inline uint32_t AlignUp(uint32_t value, uint32_t align)
{
    return CeilDiv(value, align) * align;
}

static inline size_t AlignUpSize(size_t value, size_t align)
{
    return ((value + align - 1U) / align) * align;
}

static inline uint32_t NextPow2(uint32_t v)
{
    uint32_t p = 16U;
    while (p < v) {
        p <<= 1U;
    }
    return p;
}

static inline void ReplicateSlots(QuantBatchMatMulV3TilingData* td, uint32_t usedAic)
{
    for (uint32_t i = 1U; i < usedAic && i < MaxAicSlots; ++i) {
        std::memcpy(&td->slots[i], &td->slots[0], sizeof(CoreTilingSlot));
    }
    const uint32_t aivCount = std::min(MaxAivSlots, usedAic * 2U);
    for (uint32_t i = 0U; i < aivCount; ++i) {
        std::memcpy(&td->slots[MaxAicSlots + i], &td->slots[0], sizeof(CoreTilingSlot));
    }
}

static uint32_t ScaleCount(const gert::Shape& shape, int64_t expected)
{
    const auto rank = shape.GetDimNum();
    if (rank == 0) {
        return 1U;
    }
    if (rank > 2) {
        return 0U;
    }
    auto count = shape.GetDim(0);
    if (rank == 2) {
        const auto other = shape.GetDim(1);
        if (count != 1 && other != 1) {
            return 0U;
        }
        count = (count == 1) ? other : count;
    }
    return (count == 1 || count == expected) ? static_cast<uint32_t>(count) : 0U;
}

static uint32_t ChooseTightKUnit(uint32_t K, uint32_t kParts)
{
    if (K < 4096U) {
        return 32U;
    }
    const uint32_t candidates[5] = {512U, 256U, 128U, 64U, 32U};
    for (uint32_t u : candidates) {
        const uint32_t totalU = CeilDiv(K, u);
        const uint32_t baseU = totalU / kParts;
        const uint32_t remU = totalU % kParts;
        const uint32_t maxK = (baseU + (remU > 0U ? 1U : 0U)) * u;
        const uint32_t lastStart = ((kParts - 1U) * baseU + std::min(kParts - 1U, remU)) * u;
        const uint32_t lastK = (lastStart < K) ? (K - lastStart) : 0U;
        if (maxK - std::min(baseU * u, lastK) <= 64U) {
            return u;
        }
    }
    return 32U;
}

static uint32_t ChooseL1AKUnit(uint32_t K, uint32_t kParts)
{
    if (K < 4096U) {
        return 32U;
    }
    if ((K & 127U) == 0U) {
        const uint32_t cands[3] = {512U, 256U, 128U};
        for (uint32_t u : cands) {
            if ((K & (u - 1U)) != 0U) {
                continue;
            }
            const uint32_t maxMyK = CeilDiv(CeilDiv(K, u), kParts) * u;
            const bool exact64 = (K % (kParts * 64U) == 0U);
            const uint32_t maxTol = (u == 512U) ? ((K * 5U) / 100U)
                                                : ((u == 128U && !exact64) ? ((K * 3U) / 100U) : (K / 50U));
            if (maxMyK * kParts <= K + maxTol) {
                return u;
            }
        }
    }
    return ChooseTightKUnit(K, kParts);
}

static uint32_t ChooseBigKUnit(uint32_t K, uint32_t kParts, bool needKAlign = true)
{
    if (K < 4096U) {
        return 32U;
    }
    if (!needKAlign) {
        return 128U;
    }
    if ((K & 127U) != 0U) {
        return ChooseTightKUnit(K, kParts);
    }
    const uint32_t cands[3] = {512U, 256U, 128U};
    for (uint32_t u : cands) {
        if ((K & (u - 1U)) != 0U) continue;
        const uint32_t maxK = CeilDiv(CeilDiv(K, u), kParts) * u;
        const uint32_t tolPermille = (u == 512U) ? 45U : ((u == 256U) ? 35U : 25U);
        if (static_cast<uint64_t>(maxK) * kParts * 1000ULL <= static_cast<uint64_t>(K) * (1000ULL + tolPermille)) {
            return u;
        }
    }
    return 128U;
}

static ge::graphStatus QuantBatchMatMulV3TilingFunc(gert::TilingContext* context)
{
    const auto* lhs = context->GetInputShape(0);
    const auto* rhs = context->GetInputShape(1);
    const auto* scale = context->GetInputShape(2);
    const auto* token = context->GetInputShape(3);
    const auto* attrs = context->GetAttrs();
    auto* tilingData = context->GetTilingData<QuantBatchMatMulV3TilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    auto* platform = context->GetPlatformInfo();
    if (!lhs || !rhs || !scale || !token || !tilingData || !workspace || !platform) {
        return ge::GRAPH_FAILED;
    }

    const auto& a = lhs->GetStorageShape();
    const auto& b = rhs->GetStorageShape();
    const auto& s = scale->GetStorageShape();
    const auto& t = token->GetStorageShape();
    if (a.GetDimNum() != 2 || b.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }

    bool tx1 = false;
    bool tx2 = false;
    if (attrs != nullptr) {
        if (const bool* p0 = attrs->GetAttrPointer<bool>(0)) {
            tx1 = *p0;
        }
        if (const bool* p1 = attrs->GetAttrPointer<bool>(1)) {
            tx2 = *p1;
        }
    }
    const uint32_t txCode = (tx1 ? 1U : 0U) | (tx2 ? 2U : 0U);

    const int64_t m64 = tx1 ? a.GetDim(1) : a.GetDim(0);
    const int64_t k64A = tx1 ? a.GetDim(0) : a.GetDim(1);
    const int64_t k64B = tx2 ? b.GetDim(1) : b.GetDim(0);
    const int64_t n64 = tx2 ? b.GetDim(0) : b.GetDim(1);
    const uint32_t channelCount = ScaleCount(s, n64);
    const uint32_t tokenCount = ScaleCount(t, m64);
    if (m64 < 1 || n64 < 1 || k64A < 1 || k64A != k64B ||
        channelCount == 0U || tokenCount == 0U) {
        return ge::GRAPH_FAILED;
    }

    static uint32_t cachedAic = 0U;
    if (cachedAic == 0U) {
        const auto device = platform_ascendc::PlatformAscendC(platform);
        cachedAic = std::min(static_cast<uint32_t>(device.GetCoreNumAic()),
                             static_cast<uint32_t>(device.GetCoreNumAiv()) / 2U);
        cachedAic = std::min(cachedAic, MaxAicSlots);
    }
    if (cachedAic == 0U) {
        return ge::GRAPH_FAILED;
    }

    auto* tiling = &tilingData->slots[0];
    std::memset(tiling, 0, sizeof(CoreTilingSlot));

    const uint32_t M = static_cast<uint32_t>(m64);
    const uint32_t N = static_cast<uint32_t>(n64);
    const uint32_t K = static_cast<uint32_t>(k64A);
    const uint32_t m16 = AlignUp(M, 16U);
    const uint32_t m32 = AlignUp(M, 32U);
    const uint32_t n16 = AlignUp(N, 16U);
    const uint32_t n32 = AlignUp(N, 32U);
    const uint32_t mAlign = tx1 ? m32 : m16;
    const uint32_t nAlign = tx2 ? n16 : n32;
    const uint32_t nPow2 = N & (0U - N);
    const uint32_t rowGrain = 16U / std::min(16U, nPow2);

    tiling->m = M;
    tiling->n = N;
    tiling->k = K;
    tiling->m16 = m16;
    tiling->n16 = n16;
    tiling->n32 = n32;
    tiling->txFlags = txCode;
    tiling->mParts = 1U;
    tiling->nParts = 1U;
    tiling->kParts = 1U;
    tiling->kUnit = 128U;
    tiling->outputRowGrain = rowGrain;
    tiling->channelScaleCount = channelCount;
    tiling->tokenScaleCount = tokenCount;
    tiling->ringSlots = 3U;

    constexpr uint32_t L1Bytes = 512U * 1024U;
    constexpr uint32_t L0HalfBytes = 32U * 1024U;
    constexpr uint32_t L0FullBytes = 64U * 1024U;
    constexpr uint32_t L0CHalfCap = 16384U;
    constexpr uint32_t L0CInt32Cap = 32768U;

    if (!tx1 && !tx2 && K >= 4096U && M >= 1U && M <= 16U && N == 256U && (K & 31U) == 0U) {
        const uint32_t kParts = cachedAic;
        const uint32_t kUnit = 32U;
        const uint32_t maxMyK = CeilDiv(CeilDiv(K, kUnit), kParts) * kUnit;
        const uint32_t l1ABytes = AlignUp(16U * AlignUp(maxMyK, 32U), 512U);
        if (kParts >= 4U && kParts <= MaxAicSlots && l1ABytes <= 65536U) {
            const uint32_t slotStride = M * 256U;
            tiling->mParts = 1U;
            tiling->nParts = 0U;
            tiling->kParts = kParts;
            tiling->kUnit = kUnit;
            tiling->baseK = 256U;
            tiling->slabK = 256U;
            tiling->tileM = 0U;
            tiling->nL1Slots = 6U;
            tiling->preDepth = 6U;
            tiling->rowStride = 256U;
            tiling->slotStride = slotStride;
            tiling->usedAic = kParts;
            tiling->useAtomic = 0U;

            ReplicateSlots(tilingData, kParts);
            workspace[0] = AlignUpSize(static_cast<size_t>(kParts) * slotStride * sizeof(int32_t), 512U);
            context->SetBlockDim(kParts);
            context->SetTilingKey(GET_TPL_TILING_KEY(QBM_SCH_BIGK_M1, QBM_TX_NN));
            return ge::GRAPH_SUCCESS;
        }
    }

    if (!tx1 && !tx2 && N == 1U && K >= 4096U && M >= 16U && (M % 16U == 0U) && M <= 512U) {
        if ((M / 16U) <= cachedAic && (M / 16U) >= (cachedAic + 1U) / 2U && (K & 31U) == 0U) {
            const uint32_t usedAic = M / 16U;
            uint32_t kAic = K;
            if (K >= 16384U && (K % 2048U == 0U) && ((K - 2048U) >> 5U) <= 65535U) {
                const uint32_t candAic = static_cast<uint32_t>((((static_cast<uint64_t>(K) * 72ULL) / 100ULL) / 4096ULL) * 4096ULL);
                if (candAic >= 4096U && candAic < K && ((K - candAic) % 2048U == 0U) && (K - candAic) <= 65536U) {
                    kAic = candAic;
                }
            }
            tiling->mParts = usedAic;
            tiling->kParts = 1U;
            tiling->baseK = 1024U;
            tiling->slabK = 4096U;
            tiling->tileM = kAic;
            tiling->nL1Slots = 4U;
            tiling->preDepth = 3U;
            tiling->rowStride = 16U;
            tiling->slotStride = 128U;
            tiling->usedAic = usedAic;
            tiling->subMode = 0U;

            ReplicateSlots(tilingData, usedAic);
            workspace[0] = AlignUpSize(static_cast<size_t>(usedAic) * 128U * sizeof(int32_t), 512U);
            context->SetBlockDim(usedAic);
            context->SetTilingKey(GET_TPL_TILING_KEY(QBM_SCH_BIGK_N1, QBM_TX_NN));
            return ge::GRAPH_SUCCESS;
        }
        const uint32_t kParts = cachedAic;
        const uint32_t kUnit = ChooseBigKUnit(K, kParts, (!tx1 || tx2));
        const uint32_t maxMyK = CeilDiv(CeilDiv(K, kUnit), kParts) * kUnit;
        const uint32_t maxMyK32 = AlignUp(maxMyK, 32U);
        const uint32_t mStrip = (M >= 32U && (M % 32U == 0U)) ? 32U : 16U;
        const uint32_t l1ABytes = AlignUp(16U * maxMyK32, 512U);
        const uint32_t l1BBytes = AlignUp(mStrip * maxMyK32, 512U);
        const uint32_t slotStride = AlignUp(M, 32U);
        if (maxMyK <= 65504U && l1ABytes + 2U * l1BBytes <= L1Bytes &&
            static_cast<uint64_t>(kParts) * slotStride <= 16384ULL) {
            const uint32_t baseK = std::min(1024U, (L0HalfBytes / mStrip) & ~31U);
            tiling->kParts = kParts;
            tiling->kUnit = kUnit;
            tiling->baseK = baseK;
            tiling->slabK = maxMyK;
            tiling->tileM = mStrip;
            tiling->rowStride = M;
            tiling->slotStride = slotStride;
            tiling->usedAic = kParts;
            tiling->subMode = 1U;

            ReplicateSlots(tilingData, kParts);
            workspace[0] = AlignUpSize(static_cast<size_t>(kParts) * slotStride * sizeof(int32_t), 512U);
            context->SetBlockDim(kParts);
            context->SetTilingKey(GET_TPL_TILING_KEY(QBM_SCH_BIGK_N1, QBM_TX_NN));
            return ge::GRAPH_SUCCESS;
        }
    }

    if (!tx2 && K >= 2048U && M >= 2U && M <= MaxSmallDim && N <= MaxSmallDim &&
        (N % 32U != 0U) && (N % 4U == 0U) && (!tx1 || (M % 32U == 0U))) {
        const uint32_t maxAivRows = CeilDiv(CeilDiv(M, rowGrain), cachedAic * 2U) * rowGrain;
        if (m16 * n32 <= L0CInt32Cap && maxAivRows * n16 <= 2048U) {
            const bool wantStatL1B = (K >= 4096U && M >= 128U && N >= 48U && (N & 31U) == 16U && (K & 31U) == 0U);

            const uint32_t kParts = cachedAic;

            const uint32_t kUnit = wantStatL1B ? ChooseBigKUnit(K, kParts, !tx1) : ChooseTightKUnit(K, kParts);
            const uint32_t maxMyK = CeilDiv(CeilDiv(K, kUnit), kParts) * kUnit;
            const uint32_t rowStride = n16;
            const uint32_t slotStride = AlignUp(M * rowStride, 128U) + 128U;
            const uint32_t partialsBytes = AlignUp(kParts * slotStride * static_cast<uint32_t>(sizeof(int32_t)), 512U);

            if (wantStatL1B) {
                uint32_t statMStrip = 0U;
                uint32_t statSlabK = 0U;
                uint32_t statNK = 0U;
                const uint32_t stripUnit = tx1 ? 32U : 16U;

                for (uint32_t nk = 1U; nk <= 8U; ++nk) {
                    const uint32_t rawSK = CeilDiv(maxMyK, nk);
                    const uint32_t sKAlign = (rawSK >= 1024U) ? 256U : 32U;
                    const uint32_t sK = AlignUp(rawSK, sKAlign);
                    const uint32_t l1B = AlignUp(sK * n32, 512U);
                    if (l1B >= L1Bytes) continue;
                    const uint32_t availA = (L1Bytes - l1B) / 2U;
                    const uint32_t maxMS = (std::min(mAlign, std::min(L0CHalfCap / n32, availA / sK)) / stripUnit) * stripUnit;
                    if (maxMS >= 32U && CeilDiv(M, maxMS) <= 2U &&
                        l1B + 2U * AlignUp(maxMS * sK, 512U) <= L1Bytes) {
                        statMStrip = maxMS;
                        statSlabK = sK;
                        statNK = nk;
                        break;
                    }
                }

                if (statMStrip == 0U) {
                    for (uint32_t nk = 1U; nk <= 8U; ++nk) {
                        const uint32_t sK = AlignUp(CeilDiv(maxMyK, nk), 32U);
                        const uint32_t l1B = AlignUp(sK * n32, 512U);
                        if (l1B >= L1Bytes) continue;
                        const uint32_t availA = (L1Bytes - l1B) / 2U;
                        const uint32_t maxMS = (std::min(mAlign, std::min(L0CHalfCap / n32, availA / sK)) / stripUnit) * stripUnit;
                        if (maxMS >= 32U && CeilDiv(M, maxMS) <= 2U &&
                            l1B + 2U * AlignUp(maxMS * sK, 512U) <= L1Bytes) {
                            statMStrip = maxMS;
                            statSlabK = sK;
                            statNK = nk;
                            break;
                        }
                    }
                }

                if (statMStrip == 0U) {
                    for (uint32_t nk = 1U; nk <= 8U; ++nk) {
                        const uint32_t sK = AlignUp(CeilDiv(maxMyK, nk), 32U);
                        const uint32_t l1B = AlignUp(sK * n32, 512U);
                        if (l1B >= L1Bytes) continue;
                        const uint32_t availA = (L1Bytes - l1B) / 2U;
                        const uint32_t maxMS = (std::min(mAlign, std::min(L0CHalfCap / n32, availA / sK)) / stripUnit) * stripUnit;
                        if (maxMS >= 32U && CeilDiv(M, maxMS) <= 6U &&
                            l1B + 2U * AlignUp(maxMS * sK, 512U) <= L1Bytes) {
                            statMStrip = maxMS;
                            statSlabK = sK;
                            statNK = nk;
                            break;
                        }
                    }
                }

                if (statMStrip > 0U) {
                    const uint32_t maxDim = std::max(statMStrip, n32);
                    const uint32_t baseK = std::min(512U, (L0HalfBytes / maxDim) & ~31U);
                    const uint32_t rawSlotBytes = AlignUp(statSlabK * n32, 512U);
                    const uint32_t x2PadSlotBytes = ((rawSlotBytes & (rawSlotBytes - 1U)) == 0U)
                                                        ? (rawSlotBytes + 4096U) : rawSlotBytes;
                    const uint32_t padSlotsPerCore = (statNK == 1U) ? 1U : 2U;
                    const uint32_t pow2Stride = NextPow2(n16);
                    const uint32_t effSliceP2 = maxAivRows * pow2Stride;
                    const uint32_t bulkElemsP2 = AlignUp(effSliceP2, 8U);
                    const uint32_t bulkStrideP2 = ((bulkElemsP2 & 127U) == 0U) ? (bulkElemsP2 + 8U) : bulkElemsP2;
                    const bool canPow2 = (effSliceP2 <= 2048U) && (statMStrip * pow2Stride <= L0CHalfCap) &&
                                         (kParts * bulkStrideP2 <= 28672U);
                    const uint32_t statRowStride = canPow2 ? pow2Stride : rowStride;
                    const uint32_t statSlotStride = AlignUp(M * statRowStride, 128U) + 128U;
                    const uint32_t statPartialsBytes = AlignUp(kParts * statSlotStride * static_cast<uint32_t>(sizeof(int32_t)), 512U);

                    tiling->kParts = kParts;
                    tiling->kUnit = kUnit;
                    tiling->baseK = baseK;
                    tiling->slabK = statSlabK;
                    tiling->tileM = statMStrip;
                    tiling->nL1Slots = padSlotsPerCore;
                    tiling->preDepth = 1U;
                    tiling->rowStride = statRowStride;
                    tiling->slotStride = statSlotStride;
                    tiling->usedAic = kParts;
                    tiling->x2PadBaseBytes = statPartialsBytes;
                    tiling->x2PadSlotBytes = x2PadSlotBytes;
                    tiling->useAtomic = 0U;
                    tiling->subMode = 1U;

                    ReplicateSlots(tilingData, kParts);
                    workspace[0] = AlignUpSize(
                        static_cast<size_t>(statPartialsBytes) +
                        static_cast<size_t>(kParts) * padSlotsPerCore * x2PadSlotBytes, 512U);
                    context->SetBlockDim(kParts);
                    context->SetTilingKey(tx1 ? GET_TPL_TILING_KEY(QBM_SCH_BIGK_REPACK, QBM_TX_TN)
                                              : GET_TPL_TILING_KEY(QBM_SCH_BIGK_REPACK, QBM_TX_NN));
                    return ge::GRAPH_SUCCESS;
                }
            }

            const uint32_t maxDim = std::max(mAlign, n32);
            const uint32_t baseK = std::min(512U, (L0HalfBytes / maxDim) & ~31U);
            uint32_t slabK = baseK;
            uint32_t nSlots = 0U;
            const uint32_t skCands[5] = {768U, 512U, 384U, 256U, 128U};
            for (uint32_t cand : skCands) {
                uint32_t sk = (cand / baseK) * baseK;
                if (sk < baseK) sk = baseK;
                const uint32_t slotBytes = AlignUp(mAlign * sk, 512U) + AlignUp(n32 * sk, 512U);
                const uint32_t ns = L1Bytes / slotBytes;
                if (ns >= 2U) {
                    slabK = sk;
                    nSlots = std::min(4U, ns);
                    break;
                }
            }
            if (nSlots >= 2U) {
                const uint32_t x2PadSlotBytes = AlignUp(slabK * n32, 512U);
                const uint32_t effSlice = maxAivRows * rowStride;
                const uint32_t bulkElems = AlignUp(effSlice, 8U);
                const uint32_t bulkStride = ((bulkElems & 127U) == 0U) ? (bulkElems + 8U) : bulkElems;
                const bool preferNoAtomic = (kParts >= 8U && kParts <= 32U &&
                                             effSlice <= 2048U && kParts * bulkStride <= 28672U);
                const uint32_t pow2Stride = NextPow2(n16);
                const bool canAtom = !preferNoAtomic && (M * N > 256U) &&
                                     (maxAivRows * pow2Stride <= 2048U) && (m16 * pow2Stride <= L0CInt32Cap);
                const uint32_t atomGroups = canAtom ? ((kParts >= 8U) ? 2U : 1U) : 0U;
                const uint32_t finalRowStride = canAtom ? pow2Stride : rowStride;
                const uint32_t finalSlotStride = AlignUp(M * finalRowStride, 128U) + 128U;
                const uint32_t finalPartialsBytes = AlignUp(
                    (atomGroups > 0U ? atomGroups : kParts) * finalSlotStride * static_cast<uint32_t>(sizeof(int32_t)),
                    512U);

                tiling->kParts = kParts;
                tiling->kUnit = kUnit;
                tiling->baseK = baseK;
                tiling->slabK = slabK;
                tiling->nL1Slots = nSlots;
                tiling->preDepth = 1U;
                tiling->rowStride = finalRowStride;
                tiling->slotStride = finalSlotStride;
                tiling->usedAic = kParts;
                tiling->x2PadBaseBytes = finalPartialsBytes;
                tiling->x2PadSlotBytes = x2PadSlotBytes;
                tiling->useAtomic = atomGroups;
                tiling->subMode = 0U;

                ReplicateSlots(tilingData, kParts);
                workspace[0] = AlignUpSize(
                    static_cast<size_t>(finalPartialsBytes) +
                    static_cast<size_t>(kParts) * 2ULL * x2PadSlotBytes, 512U);
                context->SetBlockDim(kParts);
                context->SetTilingKey(tx1 ? GET_TPL_TILING_KEY(QBM_SCH_BIGK_REPACK, QBM_TX_TN)
                                          : GET_TPL_TILING_KEY(QBM_SCH_BIGK_REPACK, QBM_TX_NN));
                return ge::GRAPH_SUCCESS;
            }
        }
    }

    if (K >= 4096U && M >= 1U && M <= MaxSmallDim && N >= 16U && N <= MaxSmallDim &&
        (!tx1 || (M % 32U == 0U)) && (tx2 ? (N % 16U == 0U) : (N % 32U == 0U)) &&
        (m16 * nAlign <= L0CInt32Cap)) {
        const uint32_t kParts = cachedAic;
        const uint32_t kUnit = ChooseBigKUnit(K, kParts, (!tx1 || tx2));
        const uint32_t maxMyK = CeilDiv(CeilDiv(K, kUnit), kParts) * kUnit;
        const uint32_t maxMyK32 = AlignUp(maxMyK, 32U);
        const uint32_t maxDim = std::max(mAlign, nAlign);
        const uint32_t baseK = std::min(256U, (L0HalfBytes / maxDim) & ~31U);

        const uint32_t aivRowsLim = CeilDiv(CeilDiv(M, rowGrain), kParts * 2U) * rowGrain;
        const uint32_t pow2Stride = NextPow2(n16);
        const uint32_t effSliceP2 = aivRowsLim * pow2Stride;
        const uint32_t bulkElemsP2 = AlignUp(effSliceP2, 8U);
        const uint32_t bulkStrideP2 = ((bulkElemsP2 & 127U) == 0U) ? (bulkElemsP2 + 8U) : bulkElemsP2;
        const bool canPow2 = (effSliceP2 <= 2048U) && (m16 * pow2Stride <= L0CInt32Cap) &&
                             (kParts * bulkStrideP2 <= 28672U);
        const uint32_t rowStride = canPow2 ? pow2Stride : n16;
        const uint32_t effSlice = aivRowsLim * rowStride;
        const uint32_t bulkElems = AlignUp(effSlice, 8U);
        const uint32_t bulkStride = ((bulkElems & 127U) == 0U) ? (bulkElems + 8U) : bulkElems;
        const bool preferBulkTree = (kParts >= 8U && kParts <= 32U &&
                                     effSlice <= 2048U && kParts * bulkStride <= 28672U);
        const bool canAtomic = !preferBulkTree && (aivRowsLim * pow2Stride <= 2048U) &&
                               (m16 * pow2Stride <= L0CInt32Cap);
        const uint32_t atomGroups = canAtomic ? ((kParts >= 8U) ? 2U : 1U) : 0U;
        const uint32_t finalRowStride = canAtomic ? pow2Stride : rowStride;
        const uint32_t slotStride = AlignUp(M * finalRowStride, 128U) + 128U;

        if (baseK >= 32U && aivRowsLim * finalRowStride <= 2048U) {
            uint32_t subMode = 1U;
            uint32_t chosenSlabK = 0U;
            uint32_t chosenSlots = 0U;
            const uint32_t l1ABytes = AlignUp(mAlign * maxMyK32, 512U);
            if (maxMyK <= 65504U && l1ABytes < L1Bytes) {
                const uint32_t availB = L1Bytes - l1ABytes;
                const uint32_t maxSKCap = tx2 ? 1536U : 512U;
                const uint32_t maxMult = std::max(1U, maxSKCap / baseK);
                const uint32_t t0 = tx2 ? 2U : 3U;
                const uint32_t t1 = 2U;
                for (uint32_t targetNS : {t0, t1}) {
                    for (uint32_t mult = maxMult; mult >= 1U; --mult) {
                        const uint32_t candSK = mult * baseK;
                        const uint32_t slotB = AlignUp(nAlign * candSK, 512U);
                        const uint32_t ns = availB / slotB;
                        if (ns >= targetNS) {
                            subMode = 0U;
                            chosenSlabK = candSK;
                            chosenSlots = std::min(4U, ns);
                            break;
                        }
                    }
                    if (chosenSlots >= targetNS) break;
                }
            }
            if (chosenSlots < 2U) {
                const bool contigK = (tx1 && !tx2);
                const bool prefer512Slab = ((!tx1 || tx2) && kUnit >= 512U);
                const uint32_t skCands512[7] = {1536U, 1024U, 1280U, 512U, 768U, 384U, 256U};
                const uint32_t skCandsStd[7] = {1536U, 1280U, 1024U, 768U, 512U, 384U, 256U};
                const uint32_t* skCands = prefer512Slab ? skCands512 : skCandsStd;
                if (contigK) {
                    const uint32_t sk = std::min(512U, std::max(baseK, 512U / baseK * baseK));
                    const uint32_t slotBytes = AlignUp(mAlign * sk, 512U) + AlignUp(nAlign * sk, 512U);
                    const uint32_t ns = L1Bytes / slotBytes;
                    if (ns >= 4U) {
                        subMode = 1U;
                        chosenSlabK = sk;
                        chosenSlots = std::min(4U, ns);
                    }
                }
                if (chosenSlots < 2U) {
                    for (uint32_t idx = 0U; idx < 7U; ++idx) {
                        const uint32_t cand = skCands[idx];
                        uint32_t sk = (cand / baseK) * baseK;
                        if (sk < baseK) sk = baseK;
                        const uint32_t slotBytes = AlignUp(mAlign * sk, 512U) + AlignUp(nAlign * sk, 512U);
                        const uint32_t ns = L1Bytes / slotBytes;
                        if (ns >= 2U) {
                            subMode = 1U;
                            chosenSlabK = sk;
                            chosenSlots = std::min(4U, ns);
                            break;
                        }
                    }
                }
            }

            if (chosenSlots >= 2U) {
                tiling->kParts = kParts;
                tiling->kUnit = kUnit;
                tiling->baseK = baseK;
                tiling->slabK = chosenSlabK;
                tiling->nL1Slots = chosenSlots;
                tiling->preDepth = chosenSlots;
                tiling->rowStride = finalRowStride;
                tiling->slotStride = slotStride;
                tiling->usedAic = kParts;
                tiling->useAtomic = atomGroups;
                tiling->subMode = subMode;

                ReplicateSlots(tilingData, kParts);
                workspace[0] = AlignUpSize(
                    static_cast<size_t>(atomGroups > 0U ? atomGroups : kParts) * slotStride * sizeof(int32_t),
                    512U);
                context->SetBlockDim(kParts);
                uint64_t key = GET_TPL_TILING_KEY(QBM_SCH_BIGK_ALIGNED, QBM_TX_NN);
                if (txCode == QBM_TX_TN) key = GET_TPL_TILING_KEY(QBM_SCH_BIGK_ALIGNED, QBM_TX_TN);
                else if (txCode == QBM_TX_NT) key = GET_TPL_TILING_KEY(QBM_SCH_BIGK_ALIGNED, QBM_TX_NT);
                else if (txCode == QBM_TX_TT) key = GET_TPL_TILING_KEY(QBM_SCH_BIGK_ALIGNED, QBM_TX_TT);
                context->SetTilingKey(key);
                return ge::GRAPH_SUCCESS;
            }
        }
    }

    if (M >= 1024U && N >= 1U && N <= MaxSmallDim && K >= 32U && K <= 2048U) {
        const uint32_t K32 = AlignUp(K, 32U);
        const uint32_t x2Bytes = AlignUp(nAlign * K32, 512U);
        const bool canL0B = (nAlign * K32 <= L0FullBytes);
        const bool canL1B = (!canL0B && x2Bytes <= L1Bytes / 2U);

        if (tx1 && !canL0B && canL1B && K > 512U && K <= 1024U && (K & 63U) == 0U &&
            (M % (16U * 512U) == 0U) && cachedAic >= 16U && ((M - 512U) >> 5U) <= 65535U &&
            (128U * nAlign <= L0CHalfCap) && (L1Bytes - x2Bytes) >= 3U * AlignUp(128U * K32, 512U)) {
            const uint32_t usedAic = 16U;
            const uint32_t superM = 512U;
            const uint32_t tileM = 128U;
            const uint32_t bk = std::min(K32, (L0HalfBytes / std::max(tileM, nAlign)) & ~31U);
            const uint32_t nSlots = std::min(4U, (L1Bytes - x2Bytes) / AlignUp(tileM * K32, 512U));
            const uint32_t partGrain = 512U;
            const uint32_t rowStride = n16;
            const uint32_t slotStride = AlignUp(tileM * rowStride, 128U) + 128U;
            const uint32_t ringSlots = 8U;
            const uint32_t aicRingStride = ringSlots * slotStride;
            const uint32_t ringBytes = AlignUp(usedAic * aicRingStride * static_cast<uint32_t>(sizeof(int32_t)), 512U);

            const uint32_t l2SlotBytes = AlignUp(K * superM, 512U) + 8192U;

            tiling->kUnit = partGrain;
            tiling->tileM = tileM;
            tiling->tileN = tileM;
            tiling->baseK = bk;
            tiling->slabK = K;
            tiling->nL1Slots = nSlots;
            tiling->preDepth = superM;
            tiling->ringSlots = ringSlots;
            tiling->rowStride = rowStride;
            tiling->slotStride = slotStride;
            tiling->aicRingStride = aicRingStride;
            tiling->usedAic = usedAic;
            tiling->x2PadBaseBytes = ringBytes;
            tiling->x2PadSlotBytes = l2SlotBytes;
            tiling->subMode = 8U;

            ReplicateSlots(tilingData, usedAic);
            workspace[0] = AlignUpSize(
                static_cast<size_t>(ringBytes) + static_cast<size_t>(usedAic) * 2ULL * l2SlotBytes, 512U);
            context->SetBlockDim(usedAic);
            uint64_t key = GET_TPL_TILING_KEY(QBM_SCH_STREAM_REPACK, QBM_TX_TN);
            if (txCode == QBM_TX_TT) key = GET_TPL_TILING_KEY(QBM_SCH_STREAM_REPACK, QBM_TX_TT);
            context->SetTilingKey(key);
            return ge::GRAPH_SUCCESS;
        }

        if (canL0B || canL1B) {
            if (tx1 && canL0B && K >= 512U && (K & 255U) == 0U && N >= 32U && cachedAic >= 16U &&
                (256U * nAlign <= L0CHalfCap) && (M >= cachedAic * 1024U) &&
                (2U * AlignUp(1024U * AlignUp(K / 2U, 32U), 512U) <= L1Bytes)) {
                const uint32_t tm = 1024U;
                const uint32_t ctm = 256U;
                const uint32_t sk = K / 2U;
                const uint32_t bk = std::min(AlignUp(sk, 32U), (L0HalfBytes / ctm) & ~31U);
                const bool exact16Macro = (M % (16U * 1024U) == 0U) && (M % (cachedAic * 1024U) != 0U);
                const uint32_t partGrain = exact16Macro ? 1024U : 512U;
                const uint32_t totalUnits = CeilDiv(M, partGrain);
                const uint32_t usedAic = exact16Macro ? 16U : std::min(cachedAic, totalUnits);
                const uint32_t rowStride = n16;
                const uint32_t slotStride = AlignUp(ctm * rowStride, 128U) + 128U;
                const uint32_t ringSlots = 8U;
                const uint32_t aicRingStride = ringSlots * slotStride;
                const uint32_t ringBytes = AlignUp(usedAic * aicRingStride * static_cast<uint32_t>(sizeof(int32_t)), 512U);

                tiling->kUnit = partGrain;
                tiling->tileM = tm;
                tiling->tileN = ctm;
                tiling->baseK = bk;
                tiling->slabK = sk;
                tiling->nL1Slots = 2U;
                tiling->ringSlots = ringSlots;
                tiling->rowStride = rowStride;
                tiling->slotStride = slotStride;
                tiling->aicRingStride = aicRingStride;
                tiling->usedAic = usedAic;
                tiling->subMode = 9U;

                ReplicateSlots(tilingData, usedAic);
                workspace[0] = AlignUpSize(static_cast<size_t>(ringBytes), 512U);
                context->SetBlockDim(usedAic);
                uint64_t key = GET_TPL_TILING_KEY(QBM_SCH_BIGM_STREAM, QBM_TX_TN);
                if (txCode == QBM_TX_TT) key = GET_TPL_TILING_KEY(QBM_SCH_BIGM_STREAM, QBM_TX_TT);
                context->SetTilingKey(key);
                return ge::GRAPH_SUCCESS;
            }
            const uint32_t availL1A = canL0B ? L1Bytes : (L1Bytes - x2Bytes);
            const bool repackX2 = (!tx2 && canL0B && N == 16U && (K & 31U) == 0U && K <= 512U);
            const uint32_t maxSlots = (canL0B && !repackX2) ? 8U : 4U;
            uint32_t chosenTileM = 0U;
            uint32_t chosenCTileM = 0U;
            uint32_t chosenBaseK = 0U;
            uint32_t chosenSlabK = K;
            uint32_t chosenSlots = 0U;
            const uint32_t tmCands[6] = {1024U, 512U, 256U, 128U, 64U, 32U};

            for (uint32_t tm : tmCands) {
                const bool canDecouple = (tx1 && canL0B && tm >= 64U && (tm * nAlign > L0CHalfCap));
                const uint32_t ctm = canDecouple ? (tm / 2U) : tm;
                if (ctm * nAlign > L0CInt32Cap) continue;
                const uint32_t maxDim = canL0B ? ctm : std::max(tm, nAlign);
                const uint32_t bk = std::min(K32, std::min(512U, (L0HalfBytes / maxDim) & ~31U));
                if (bk < 32U) continue;

                const bool preferBaseKSlab = (tx1 && canL0B && canDecouple && !repackX2 &&
                                              K >= 512U && (K % bk == 0U) && tm == 512U);
                uint32_t skList[2] = {
                    preferBaseKSlab ? bk : K,
                    preferBaseKSlab ? K : ((K > 512U && tx1 && !canDecouple) ? AlignUp(CeilDiv(K, 2U), 32U) : 0U)
                };
                for (uint32_t sk : skList) {
                    if (sk == 0U) continue;
                    const uint32_t sk32 = AlignUp(sk, 32U);
                    const uint32_t l1ASlot = AlignUp(tm * sk32, 512U);
                    const uint32_t ns = availL1A / l1ASlot;
                    if (ns < 2U) continue;
                    if (!canL0B && ns < 3U && tm > 256U) continue;
                    chosenTileM = tm;
                    chosenCTileM = ctm;
                    chosenBaseK = std::min(bk, sk32);
                    chosenSlabK = sk;
                    chosenSlots = std::min(maxSlots, ns);
                    break;
                }
                if (chosenTileM > 0U) break;
            }

            if (chosenTileM > 0U) {

                const uint32_t partGrain = (chosenTileM >= 512U && M >= cachedAic * 512U * 8U) ? 512U
                                         : ((chosenTileM >= 256U && M >= cachedAic * 256U * 4U) ? 256U
                                         : ((chosenTileM >= 128U && M >= cachedAic * 128U * 4U) ? 128U : 64U));
                const uint32_t totalUnits = CeilDiv(M, partGrain);
                const bool exact16Sweet = (tx1 && cachedAic >= 16U && partGrain >= 512U &&
                                           (totalUnits % 16U == 0U) && (totalUnits % cachedAic != 0U) &&
                                           (static_cast<uint64_t>(M) * K >= 32ULL * 1024ULL * 1024ULL));
                const uint32_t usedAic = exact16Sweet ? 16U : std::min(cachedAic, totalUnits);
                const uint32_t rowStride = n16;
                const uint32_t slotStride = AlignUp(chosenCTileM * rowStride, 128U) + 128U;
                const uint32_t ringSlots = (static_cast<uint64_t>(usedAic) * 6ULL * slotStride * 4ULL <= 5ULL * 1024ULL * 1024ULL) ? 6U
                                         : ((static_cast<uint64_t>(usedAic) * 4ULL * slotStride * 4ULL <= 6ULL * 1024ULL * 1024ULL) ? 4U : 3U);
                const uint32_t aicRingStride = ringSlots * slotStride;
                const uint32_t ringBytes = AlignUp(usedAic * aicRingStride * static_cast<uint32_t>(sizeof(int32_t)), 512U);
                const uint32_t x2PadSlotBytes = repackX2 ? AlignUp(K32 * 32U, 512U) : 0U;

                tiling->kUnit = partGrain;
                tiling->tileM = chosenTileM;
                tiling->tileN = chosenCTileM;
                tiling->baseK = chosenBaseK;
                tiling->slabK = chosenSlabK;
                tiling->nL1Slots = chosenSlots;
                tiling->ringSlots = ringSlots;
                tiling->rowStride = rowStride;
                tiling->slotStride = slotStride;
                tiling->aicRingStride = aicRingStride;
                tiling->usedAic = usedAic;
                tiling->x2PadBaseBytes = repackX2 ? ringBytes : 0U;
                tiling->x2PadSlotBytes = x2PadSlotBytes;
                tiling->subMode = (canL0B ? 1U : 0U) | (repackX2 ? 4U : 0U);

                ReplicateSlots(tilingData, usedAic);
                workspace[0] = AlignUpSize(
                    static_cast<size_t>(ringBytes) + static_cast<size_t>(usedAic) * x2PadSlotBytes, 512U);
                context->SetBlockDim(usedAic);
                uint64_t key = GET_TPL_TILING_KEY(QBM_SCH_BIGM_STREAM, QBM_TX_NN);
                if (txCode == QBM_TX_TN) key = GET_TPL_TILING_KEY(QBM_SCH_BIGM_STREAM, QBM_TX_TN);
                else if (txCode == QBM_TX_NT) key = GET_TPL_TILING_KEY(QBM_SCH_BIGM_STREAM, QBM_TX_NT);
                else if (txCode == QBM_TX_TT) key = GET_TPL_TILING_KEY(QBM_SCH_BIGM_STREAM, QBM_TX_TT);
                context->SetTilingKey(key);
                return ge::GRAPH_SUCCESS;
            }
        }
    }

    if (N >= 1024U && M >= 1U && M <= MaxSmallDim && K >= 32U && K <= 2048U) {
        const uint32_t K32 = AlignUp(K, 32U);
        const uint32_t x1Bytes = AlignUp(mAlign * K32, 512U);

        const bool linearL0A = (!tx1 && m16 == 16U && mAlign * K32 <= L0FullBytes);

        const bool canL1A = (x1Bytes <= L1Bytes / 2U);
        const bool canFullKL0A = (!linearL0A && mAlign * K32 <= L0FullBytes && 32U * K32 <= L0FullBytes);

        if (!tx1 && !tx2 && !linearL0A && canL1A && K > 512U && K <= 1024U && (K & 63U) == 0U &&
            (N % (16U * 512U) == 0U) && cachedAic >= 16U && ((N - 512U) >> 5U) <= 65535U &&
            (m16 * 128U <= L0CHalfCap) && (L1Bytes - x1Bytes) >= 3U * AlignUp(128U * K32, 512U)) {
            const uint32_t usedAic = 16U;
            const uint32_t superN = 512U;
            const uint32_t tileN = 128U;
            const uint32_t bk = std::min(K32, (L0HalfBytes / std::max(mAlign, tileN)) & ~31U);
            const uint32_t nSlots = std::min(4U, (L1Bytes - x1Bytes) / AlignUp(tileN * K32, 512U));
            const uint32_t partGrain = 512U;
            const uint32_t slotStride = AlignUp(M * tileN, 128U) + 128U;
            const uint32_t ringSlots = 8U;
            const uint32_t aicRingStride = ringSlots * slotStride;
            const uint32_t ringBytes = AlignUp(usedAic * aicRingStride * static_cast<uint32_t>(sizeof(int32_t)), 512U);

            const uint32_t l2SlotBytes = AlignUp(K * superN, 512U) + 8192U;

            tiling->kUnit = partGrain;
            tiling->tileM = tileN;
            tiling->tileN = tileN;
            tiling->baseK = bk;
            tiling->slabK = K;
            tiling->nL1Slots = nSlots;
            tiling->preDepth = superN;
            tiling->ringSlots = ringSlots;
            tiling->rowStride = tileN;
            tiling->slotStride = slotStride;
            tiling->aicRingStride = aicRingStride;
            tiling->usedAic = usedAic;
            tiling->x2PadBaseBytes = ringBytes;
            tiling->x2PadSlotBytes = l2SlotBytes;
            tiling->subMode = 8U;

            ReplicateSlots(tilingData, usedAic);
            workspace[0] = AlignUpSize(
                static_cast<size_t>(ringBytes) + static_cast<size_t>(usedAic) * 2ULL * l2SlotBytes, 512U);
            context->SetBlockDim(usedAic);
            context->SetTilingKey(GET_TPL_TILING_KEY(QBM_SCH_STREAM_REPACK, QBM_TX_NN));
            return ge::GRAPH_SUCCESS;
        }

        if (linearL0A || canL1A || canFullKL0A) {
            uint32_t chosenTileN = 0U;
            uint32_t chosenCTileN = 0U;
            uint32_t chosenBaseK = 0U;
            uint32_t chosenSlabK = K;
            uint32_t chosenSlots = 0U;
            bool chosenL0A = false;
            const uint32_t tnCands[6] = {1024U, 512U, 256U, 128U, 64U, 32U};

            if (linearL0A) {

                if (!tx2 && m16 * 1024U <= L0CHalfCap && K >= 128U && (K & 63U) == 0U &&
                    (N >= cachedAic * 2048U) && (1024U * 32U <= L0HalfBytes)) {
                    const uint32_t sk = 64U;
                    const uint32_t l1BSlot = AlignUp(2048U * sk, 512U);
                    const uint32_t ns = L1Bytes / l1BSlot;
                    if (ns >= 4U) {
                        chosenTileN = 2048U;
                        chosenCTileN = 1024U;
                        chosenBaseK = 32U;
                        chosenSlabK = sk;
                        chosenSlots = 4U;
                        chosenL0A = true;
                    }
                }
                if (chosenTileN == 0U) {
                    for (uint32_t tn : tnCands) {
                        if (m16 * tn > L0CInt32Cap) continue;
                        const uint32_t bk = std::min(K32, std::min(512U, (L0HalfBytes / tn) & ~31U));
                        if (bk < 32U) continue;
                        const uint32_t l1BSlot = AlignUp(tn * K32, 512U);
                        const uint32_t ns = L1Bytes / l1BSlot;
                        if (ns < 2U) continue;
                        chosenTileN = tn;
                        chosenCTileN = tn;
                        chosenBaseK = bk;
                        chosenSlabK = K;
                        chosenSlots = std::min(4U, ns);
                        chosenL0A = true;
                        break;
                    }
                }
            }
            if (chosenTileN == 0U && canL1A) {
                const uint32_t availL1B = L1Bytes - x1Bytes;
                for (uint32_t tn : tnCands) {
                    if (m16 * tn > L0CInt32Cap) continue;
                    const uint32_t maxDim = std::max(mAlign, tn);
                    const uint32_t bk = std::min(K32, std::min(512U, (L0HalfBytes / maxDim) & ~31U));
                    if (bk < 32U) continue;
                    uint32_t skList[2] = {K, (K > 512U && !tx2) ? AlignUp(CeilDiv(K, 2U), 32U) : 0U};
                    for (uint32_t sk : skList) {
                        if (sk == 0U) continue;
                        const uint32_t sk32 = AlignUp(sk, 32U);
                        const uint32_t l1BSlot = AlignUp(tn * sk32, 512U);
                        const uint32_t ns = availL1B / l1BSlot;
                        if (ns < 2U) continue;
                        if (ns < 3U && tn > 256U) continue;
                        chosenTileN = tn;
                        chosenBaseK = std::min(bk, sk32);
                        chosenSlabK = sk;
                        chosenSlots = std::min(4U, ns);
                        chosenL0A = false;
                        break;
                    }
                    if (chosenTileN > 0U) break;
                }
            }
            if (chosenTileN == 0U && canFullKL0A) {
                for (uint32_t tn : tnCands) {
                    if (m16 * tn > L0CInt32Cap || tn * K32 > L0FullBytes) continue;
                    const uint32_t l1BSlot = AlignUp(tn * K32, 512U);
                    const uint32_t ns = L1Bytes / l1BSlot;
                    if (ns < 2U) continue;
                    chosenTileN = tn;
                    chosenBaseK = K32;
                    chosenSlabK = K;
                    chosenSlots = std::min(4U, ns);
                    chosenL0A = true;
                    break;
                }
            }

            if (chosenTileN > 0U) {
                const uint32_t ctn = (chosenCTileN > 0U) ? chosenCTileN : chosenTileN;
                const uint32_t partGrain = (chosenTileN >= 512U && N >= cachedAic * 512U * 4U) ? 512U
                                         : ((chosenTileN >= 256U && N >= cachedAic * 256U * 4U) ? 256U
                                         : ((chosenTileN >= 128U && N >= cachedAic * 128U * 4U) ? 128U : 64U));
                const uint32_t totalUnits = CeilDiv(N, partGrain);
                const uint32_t usedAic = std::min(cachedAic, totalUnits);
                const uint32_t slotStride = AlignUp(M * ctn, 128U) + 128U;
                const uint32_t ringSlots = (static_cast<uint64_t>(usedAic) * 4ULL * slotStride * 4ULL <= 6ULL * 1024ULL * 1024ULL) ? 4U : 3U;
                const uint32_t aicRingStride = ringSlots * slotStride;

                tiling->kUnit = partGrain;
                tiling->tileM = ctn;
                tiling->tileN = chosenTileN;
                tiling->baseK = chosenBaseK;
                tiling->slabK = chosenSlabK;
                tiling->nL1Slots = chosenSlots;
                tiling->ringSlots = ringSlots;
                tiling->rowStride = ctn;
                tiling->slotStride = slotStride;
                tiling->aicRingStride = aicRingStride;
                tiling->usedAic = usedAic;
                tiling->subMode = chosenL0A ? 1U : 0U;

                ReplicateSlots(tilingData, usedAic);
                workspace[0] = AlignUpSize(
                    static_cast<size_t>(usedAic) * aicRingStride * sizeof(int32_t), 512U);
                context->SetBlockDim(usedAic);
                uint64_t key = GET_TPL_TILING_KEY(QBM_SCH_BIGN_STREAM, QBM_TX_NN);
                if (txCode == QBM_TX_TN) key = GET_TPL_TILING_KEY(QBM_SCH_BIGN_STREAM, QBM_TX_TN);
                else if (txCode == QBM_TX_NT) key = GET_TPL_TILING_KEY(QBM_SCH_BIGN_STREAM, QBM_TX_NT);
                else if (txCode == QBM_TX_TT) key = GET_TPL_TILING_KEY(QBM_SCH_BIGN_STREAM, QBM_TX_TT);
                context->SetTilingKey(key);
                return ge::GRAPH_SUCCESS;
            }
        }
    }

    tiling->nTiles = CeilDiv(N, FallbackTileN);
    const uint32_t tiles = CeilDiv(M, FallbackTileM) * tiling->nTiles;
    tiling->tilesPerTask = (N % 16U == 0U) ? 1U : tiling->nTiles;
    tiling->taskCount = tiles / tiling->tilesPerTask;
    tiling->usedAic = std::min(cachedAic, tiling->taskCount);
    tiling->ringSlots = 2U;

    ReplicateSlots(tilingData, tiling->usedAic);
    workspace[0] = AlignUpSize(
        static_cast<size_t>(tiling->usedAic) * 2ULL * FallbackTileM * FallbackTileN * sizeof(int32_t), 512U);
    context->SetBlockDim(tiling->usedAic);
    context->SetTilingKey(GET_TPL_TILING_KEY(QBM_SCH_FALLBACK, QBM_TX_NN));
    return ge::GRAPH_SUCCESS;
}

struct QuantBatchMatMulV3CompileInfo {};

static ge::graphStatus TilingParseForQuantBatchMatMulV3(gert::TilingParseContext*)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(QuantBatchMatMulV3)
    .Tiling(QuantBatchMatMulV3TilingFunc, sizeof(QuantBatchMatMulV3TilingData))
    .TilingParse<QuantBatchMatMulV3CompileInfo>(TilingParseForQuantBatchMatMulV3);

}
