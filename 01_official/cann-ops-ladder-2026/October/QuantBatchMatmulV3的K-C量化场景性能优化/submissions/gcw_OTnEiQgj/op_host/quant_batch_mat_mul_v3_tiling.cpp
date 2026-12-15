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
    for (uint32_t i = 1U; i < usedAic && i < 20U; ++i) {
        std::memcpy(&td->slots[i], &td->slots[0], sizeof(CoreTilingSlot));
    }
    const uint32_t aivCount = std::min(44U, usedAic * 2U);
    for (uint32_t i = 0U; i < aivCount; ++i) {
        std::memcpy(&td->slots[20U + i], &td->slots[0], sizeof(CoreTilingSlot));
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
        count = count == 1 ? other : count;
    }
    return count == 1 || count == expected ? static_cast<uint32_t>(count) : 0U;
}

static uint32_t ChooseTightKUnit(uint32_t K, uint32_t kParts)
{
    if (K < 4096U) {
        return 32U;
    }
    const uint32_t candidates[5] = {512U, 256U, 128U, 64U, 32U};
    for (uint32_t u : candidates) {
        if ((K % (u * kParts)) == 0U) {
            return u;
        }
    }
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
    const uint32_t cands[3] = {512U, 256U, 128U};
    if ((K & 127U) == 0U) {
        for (uint32_t u : cands) {
            if ((K & (u - 1U)) != 0U) {
                continue;
            }
            const uint32_t maxMyK = CeilDiv(CeilDiv(K, u), kParts) * u;
            const uint32_t maxTol = (u == 512U) ? ((K * 5U) / 100U)
                                                : ((u == 128U) ? ((K * 3U) / 100U) : (K / 50U));
            if (maxMyK * kParts <= K + maxTol) {
                return u;
            }
        }
    } else {
        const uint32_t unalignCands[2] = {256U, 128U};
        for (uint32_t u : unalignCands) {
            const uint32_t maxMyK = CeilDiv(CeilDiv(K, u), kParts) * u;
            if (maxMyK * kParts <= K + (K * 2U) / 100U) {
                return u;
            }
        }
    }
    return ChooseTightKUnit(K, kParts);
}

static uint32_t ChooseKUnit(uint32_t K, uint32_t kParts, uint32_t M)
{
    if (K < 4096U) {
        return 32U;
    }

    if (M <= 16U) {
        const uint32_t cands[3] = {512U, 256U, 128U};
        for (uint32_t u : cands) {
            const uint32_t totalU = CeilDiv(K, u);
            const uint32_t baseU = totalU / kParts;
            const uint32_t remU = totalU % kParts;
            const uint32_t maxK = (baseU + (remU > 0U ? 1U : 0U)) * u;
            const uint32_t lastStart = ((kParts - 1U) * baseU + std::min(kParts - 1U, remU)) * u;
            const uint32_t lastK = (lastStart < K) ? (K - lastStart) : 0U;
            if (maxK - std::min(baseU * u, lastK) <= 128U) {
                return u;
            }
        }
        return 128U;
    }

    if ((K & 511U) == 0U) {
        return 512U;
    }
    if ((K & 255U) == 0U) {
        return 256U;
    }
    if ((K & 127U) == 0U) {
        return 128U;
    }

    if (M >= 160U && (K & 31U) == 0U) {
        return 32U;
    }
    return 256U;
}

static ge::graphStatus QuantBatchMatMulV3TilingFunc(gert::TilingContext* context)
{
    const auto* lhs = context->GetInputShape(0);
    const auto* rhs = context->GetInputShape(1);
    const auto* scale = context->GetInputShape(2);
    const auto* token = context->GetInputShape(3);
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
    const auto m64 = a.GetDim(0);
    const auto k64 = a.GetDim(1);
    const auto n64 = b.GetDim(1);
    const auto channelCount = ScaleCount(s, n64);
    const auto tokenCount = ScaleCount(t, m64);
    if (m64 < 1 || m64 > 256 || n64 < 1 || n64 > MaxN || k64 < 1 || k64 > 65535 ||
        b.GetDim(0) != k64 || channelCount == 0 || tokenCount == 0) {
        return ge::GRAPH_FAILED;
    }

    static uint32_t cachedAic = 0U;
    if (cachedAic == 0U) {
        const auto device = platform_ascendc::PlatformAscendC(platform);
        cachedAic = std::min(static_cast<uint32_t>(device.GetCoreNumAic()),
                             static_cast<uint32_t>(device.GetCoreNumAiv()) / 2U);
    }
    if (cachedAic == 0U) {
        return ge::GRAPH_FAILED;
    }

    auto* tiling = &tilingData->slots[0];
    std::memset(tiling, 0, sizeof(CoreTilingSlot));

    const uint32_t M = static_cast<uint32_t>(m64);
    const uint32_t N = static_cast<uint32_t>(n64);
    const uint32_t K = static_cast<uint32_t>(k64);
    const uint32_t m16 = AlignUp(M, 16U);
    const uint32_t n16 = AlignUp(N, 16U);
    const uint32_t n32 = AlignUp(N, 32U);
    const uint32_t nPow2 = N & (0U - N);
    const uint32_t rowGrain = 16U / std::min(16U, nPow2);

    tiling->m = M;
    tiling->n = N;
    tiling->k = K;
    tiling->m16 = m16;
    tiling->n16 = n16;
    tiling->n32 = n32;
    tiling->mParts = 1U;
    tiling->nParts = 1U;
    tiling->kParts = 1U;
    tiling->kUnit = 128U;
    tiling->outputRowGrain = rowGrain;
    tiling->channelScaleCount = channelCount;
    tiling->tokenScaleCount = tokenCount;
    tiling->x2PadBaseBytes = 0U;
    tiling->x2PadSlotBytes = 0U;
    tiling->useAtomic = 1U;

    constexpr uint32_t L1Bytes = 512U * 1024U;
    constexpr uint32_t L0HalfBytes = 32U * 1024U;
    constexpr uint32_t L0CHalfCap = 16384U;
    constexpr uint32_t L0CInt32Cap = 32768U;

    if (K >= 4096U && (M % 16U == 0U) && (M / 16U >= (cachedAic + 1U) / 2U) && (M / 16U <= cachedAic) &&
        (N == 1U || (N >= 4U && N <= 16U && (N % 4U == 0U) && AlignUp(K, 32U) <= 65504U))) {
        const uint32_t usedAic = M / 16U;
        if (N == 1U) {
            uint32_t kAic = K;
            if (K >= 16384U && (K % 1024U == 0U)) {
                const uint32_t candAic = (((K * 88U) / 100U) / 4096U) * 4096U;
                if (candAic >= 4096U && candAic < K && ((K - candAic) % 1024U == 0U)) {
                    kAic = candAic;
                }
            }
            tiling->mParts = usedAic;
            tiling->kParts = 1U;
            tiling->baseK = 1024U;
            tiling->slabK = 4096U;
            tiling->mStrip = kAic;
            tiling->nL1Slots = 4U;
            tiling->preDepth = 3U;
            tiling->rowStride = 16U;
            tiling->slotStride = 128U;
            tiling->usedAic = usedAic;
            tiling->useAtomic = 0U;

            ReplicateSlots(tilingData, usedAic);
            workspace[0] = static_cast<size_t>(usedAic) * tiling->slotStride * sizeof(int32_t);
        } else {
            const uint32_t K32 = AlignUp(K, 32U);
            const uint32_t partialsBytes = AlignUp(usedAic * 256U * static_cast<uint32_t>(sizeof(int32_t)), 512U);
            const uint32_t x2TBytes = AlignUp(N * K32, 512U);
            tiling->mParts = usedAic;
            tiling->kParts = 1U;
            tiling->baseK = 1024U;
            tiling->slabK = 4096U;
            tiling->mStrip = K;
            tiling->nL1Slots = 4U;
            tiling->preDepth = 3U;
            tiling->rowStride = 16U;
            tiling->slotStride = 256U;
            tiling->usedAic = usedAic;
            tiling->x2PadBaseBytes = partialsBytes;
            tiling->x2PadSlotBytes = K32;
            tiling->useAtomic = 0U;

            ReplicateSlots(tilingData, usedAic);
            workspace[0] = static_cast<size_t>(partialsBytes) + static_cast<size_t>(x2TBytes);
        }
        context->SetBlockDim(usedAic);
        context->SetTilingKey(GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_3));
        return ge::GRAPH_SUCCESS;
    }

    const uint32_t maxAivRows = CeilDiv(CeilDiv(M, rowGrain), cachedAic * 2U) * rowGrain;

    if (K >= 4096U && M >= 1U && M <= 16U && N == 256U && (K & 31U) == 0U) {
        const uint32_t kParts = cachedAic;
        const uint32_t kUnit = 32U;
        const uint32_t maxMyK = CeilDiv(CeilDiv(K, kUnit), kParts) * kUnit;
        const uint32_t l1ABytes = AlignUp(16U * AlignUp(maxMyK, 32U), 512U);
        if (kParts >= 4U && kParts <= 20U && l1ABytes <= 65536U) {
            const uint32_t slotStride = M * 256U;
            tiling->mParts = 1U;
            tiling->nParts = 0U;
            tiling->kParts = kParts;
            tiling->kUnit = kUnit;
            tiling->baseK = 256U;
            tiling->slabK = 256U;
            tiling->mStrip = 0U;
            tiling->nL1Slots = 6U;
            tiling->preDepth = 6U;
            tiling->rowStride = 256U;
            tiling->slotStride = slotStride;
            tiling->usedAic = kParts;
            tiling->useAtomic = 0U;

            ReplicateSlots(tilingData, kParts);
            workspace[0] = AlignUp(static_cast<size_t>(kParts) * slotStride * sizeof(int32_t), 512U);
            context->SetBlockDim(kParts);
            context->SetTilingKey(GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_4));
            return ge::GRAPH_SUCCESS;
        }
    }

    const bool exact16 = false;

    if (K >= 2048U && N == 16U && M >= 2U && M <= 16U && (K & 31U) == 0U) {
        const uint32_t kParts = (cachedAic >= 8U && (K % 8U == 0U) && K <= 32768U)
                                    ? 8U
                                    : ((cachedAic >= 16U && (K % 16U == 0U)) ? 16U : cachedAic);
        const uint32_t kUnit = ChooseKUnit(K, kParts, M);
        const uint32_t maxMyK = CeilDiv(CeilDiv(K, kUnit), kParts) * kUnit;
        if (maxMyK <= 4096U && (kUnit & 31U) == 0U) {
            constexpr uint32_t slabK = 2048U;
            const uint32_t padSlotsPerCore = (maxMyK <= slabK) ? 1U : 2U;
            constexpr uint32_t slotStride = 256U;
            const uint32_t x2PadSlotBytes = AlignUp(slabK * 32U, 512U) + 512U;
            const uint32_t partialsBytes = AlignUp(kParts * slotStride * static_cast<uint32_t>(sizeof(int32_t)), 512U);

            tiling->mParts = 1U;
            tiling->nParts = 0U;
            tiling->kParts = kParts;
            tiling->kUnit = kUnit;
            tiling->baseK = slabK;
            tiling->slabK = slabK;
            tiling->mStrip = padSlotsPerCore;
            tiling->nL1Slots = 2U;
            tiling->preDepth = 1U;
            tiling->rowStride = 16U;
            tiling->slotStride = slotStride;
            tiling->usedAic = kParts;
            tiling->x2PadBaseBytes = partialsBytes;
            tiling->x2PadSlotBytes = x2PadSlotBytes;
            tiling->useAtomic = 0U;

            ReplicateSlots(tilingData, kParts);
            workspace[0] = static_cast<size_t>(partialsBytes) +
                           static_cast<size_t>(kParts) * padSlotsPerCore * x2PadSlotBytes;
            context->SetBlockDim(kParts);
            context->SetTilingKey(GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_7));
            return ge::GRAPH_SUCCESS;
        }
    }

    if (K >= 2048U && (N % 32U != 0U) && (N % 4U == 0U) && M >= 2U &&
        (m16 * n32 <= L0CInt32Cap) && (maxAivRows * n16 <= 2048U)) {
        const bool isSmallSquare = (m16 <= 32U && n32 <= 32U);
        uint32_t kParts = cachedAic;
        if (isSmallSquare && cachedAic >= 16U && (K % 16U == 0U)) {
            kParts = 16U;
        }

        const bool wantStatL1B = (K >= 4096U && M >= 128U && N >= 48U && (N & 31U) == 16U && (K & 31U) == 0U);
        const uint32_t kUnit = wantStatL1B ? ChooseL1AKUnit(K, kParts) : ChooseKUnit(K, kParts, M);
        const uint32_t maxMyK = CeilDiv(CeilDiv(K, kUnit), kParts) * kUnit;
        const uint32_t rowStride = n16;
        const uint32_t slotStride = (M * N <= 256U) ? AlignUp(M * rowStride, 128U)
                                                    : (AlignUp(M * rowStride, 128U) + 128U);
        const uint32_t useAtomic = 0U;
        const uint32_t partialsBytes = AlignUp(kParts * slotStride * static_cast<uint32_t>(sizeof(int32_t)), 512U);

        uint32_t statMStrip = 0U;
        uint32_t statSlabK = maxMyK;
        uint32_t statNK = 1U;
        if (wantStatL1B) {

            const uint32_t sK2 = AlignUp(CeilDiv(maxMyK, 2U), 32U);
            const uint32_t l1B2 = AlignUp(sK2 * n32, 512U);
            if (sK2 < maxMyK && l1B2 < L1Bytes) {
                const uint32_t availA2 = (L1Bytes - l1B2) / 2U;
                uint32_t maxMS2 = std::min(m16, std::min(L0CHalfCap / std::max(n32, rowStride), availA2 / sK2)) & ~15U;
                if (maxMS2 >= 32U && CeilDiv(M, maxMS2) <= 2U) {
                    const uint32_t halfMS = AlignUp(CeilDiv(M, 2U), 16U);
                    if (CeilDiv(M, maxMS2) == 2U && halfMS >= 32U && halfMS <= maxMS2) {
                        maxMS2 = halfMS;
                    }
                    if (l1B2 + 2U * AlignUp(maxMS2 * sK2, 512U) <= L1Bytes) {
                        statMStrip = maxMS2;
                        statSlabK = sK2;
                        statNK = 2U;
                    }
                }
            }
            if (statMStrip == 0U) {
                const uint32_t l1BBytes = AlignUp(maxMyK * n32, 512U);
                if (l1BBytes < L1Bytes) {
                    const uint32_t availA = (L1Bytes - l1BBytes) / 2U;
                    const uint32_t maxMS = std::min(m16, std::min(L0CHalfCap / std::max(n32, rowStride), availA / maxMyK)) & ~15U;
                    if (maxMS >= 32U && CeilDiv(M, maxMS) <= 6U &&
                        l1BBytes + 2U * AlignUp(maxMS * maxMyK, 512U) <= L1Bytes) {
                        statMStrip = maxMS;
                        statSlabK = maxMyK;
                        statNK = 1U;
                    }
                }
            }
        }

        if (statMStrip > 0U) {
            const uint32_t maxDim = std::max(statMStrip, n32);
            const uint32_t baseK = std::min(512U, (L0HalfBytes / maxDim) & ~31U);
            const uint32_t rawSlotBytes = AlignUp(statSlabK * n32, 512U);

            const uint32_t x2PadSlotBytes = ((rawSlotBytes & (rawSlotBytes - 1U)) == 0U)
                                                ? (rawSlotBytes + 4096U)
                                                : (((rawSlotBytes & 4095U) == 0U) ? (rawSlotBytes + 512U) : rawSlotBytes);
            const uint32_t padSlotsPerCore = (statNK == 1U) ? 1U : 2U;

            tiling->mParts = 1U;
            tiling->kParts = kParts;
            tiling->kUnit = kUnit;
            tiling->baseK = baseK;
            tiling->slabK = statSlabK;
            tiling->mStrip = statMStrip;
            tiling->nL1Slots = padSlotsPerCore;
            tiling->preDepth = 1U;
            tiling->rowStride = rowStride;
            tiling->slotStride = slotStride;
            tiling->usedAic = kParts;
            tiling->x2PadBaseBytes = partialsBytes;
            tiling->x2PadSlotBytes = x2PadSlotBytes;
            tiling->useAtomic = useAtomic;

            ReplicateSlots(tilingData, kParts);
            workspace[0] = static_cast<size_t>(partialsBytes) +
                           static_cast<size_t>(kParts) * padSlotsPerCore * x2PadSlotBytes;
            context->SetBlockDim(kParts);
            context->SetTilingKey(GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_1));
            return ge::GRAPH_SUCCESS;
        }

        const uint32_t maxDim = std::max(m16, n32);
        uint32_t baseK = std::min(1024U, (L0HalfBytes / maxDim) & ~31U);
        const uint32_t sumDim = m16 + n32;

        uint32_t slabK = 512U;
        uint32_t nSlots = 2U;
        uint32_t padSlotsPerCore = 2U;
        {
            slabK = 512U;
            if ((L1Bytes / (sumDim * slabK)) < 2U) slabK = 384U;
            if ((L1Bytes / (sumDim * slabK)) < 2U) slabK = 256U;
            slabK = (slabK / baseK) * baseK;
            if (slabK < baseK) slabK = baseK;
            nSlots = std::min(4U, L1Bytes / (sumDim * slabK));
            if (nSlots < 1U) {
                slabK = baseK;
                nSlots = std::max(1U, std::min(4U, L1Bytes / (sumDim * slabK)));
            }
            padSlotsPerCore = (nSlots == 1U) ? 1U : 2U;
        }

        const uint32_t rawSlotBytes = AlignUp(slabK * n32, 512U);
        const uint32_t x2PadSlotBytes = ((rawSlotBytes & (rawSlotBytes - 1U)) == 0U)
                                            ? (rawSlotBytes + 512U) : rawSlotBytes;
        const uint32_t pow2Stride = NextPow2(n16);
        const uint32_t aivRowsLim = CeilDiv(CeilDiv(M, rowGrain), kParts * 2U) * rowGrain;
        const bool canStreamAtom = (M * N > 256U) && (aivRowsLim * pow2Stride <= 2048U) &&
                                   (m16 * pow2Stride <= L0CInt32Cap);
        const uint32_t streamAtomGroups = canStreamAtom ? ((kParts >= 8U) ? 2U : 1U) : 0U;
        const uint32_t streamRowStride = canStreamAtom ? pow2Stride : n16;
        const uint32_t streamSlotStride = canStreamAtom
                                              ? (AlignUp(M * streamRowStride, 128U) + 128U)
                                              : ((M * N <= 256U) ? AlignUp(M * streamRowStride, 128U)
                                                                 : (AlignUp(M * streamRowStride, 128U) + 128U));
        const uint32_t streamPartialsBytes = AlignUp(
            (streamAtomGroups > 0U ? streamAtomGroups : kParts) * streamSlotStride * static_cast<uint32_t>(sizeof(int32_t)),
            512U);

        tiling->mParts = 1U;
        tiling->kParts = kParts;
        tiling->kUnit = kUnit;
        tiling->baseK = baseK;
        tiling->slabK = slabK;
        tiling->mStrip = padSlotsPerCore;
        tiling->nL1Slots = nSlots;
        tiling->preDepth = 1U;
        tiling->rowStride = streamRowStride;
        tiling->slotStride = streamSlotStride;
        tiling->usedAic = kParts;
        tiling->x2PadBaseBytes = streamPartialsBytes;
        tiling->x2PadSlotBytes = x2PadSlotBytes;
        tiling->useAtomic = streamAtomGroups;

        ReplicateSlots(tilingData, kParts);
        workspace[0] = static_cast<size_t>(streamPartialsBytes) +
                       static_cast<size_t>(kParts) * padSlotsPerCore * x2PadSlotBytes;
        context->SetBlockDim(kParts);
        context->SetTilingKey(GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_5));
        return ge::GRAPH_SUCCESS;
    }

    if (K >= 4096U && N >= 32U && (N % 32U == 0U)) {
        uint32_t chosenMParts = 0U;
        uint32_t chosenNParts = 1U;
        uint32_t chosenKParts = 0U;
        uint32_t chosenKUnit = 0U;
        uint32_t chosenPassM = 0U;
        uint32_t chosenBaseK = 0U;
        uint32_t chosenSlabK = 0U;
        uint32_t chosenSlots = 0U;

        const bool prefer2x10 = ((cachedAic & 1U) == 0U && M >= 128U && N >= 64U &&
                                 (m16 * n32 > L0CInt32Cap));
        const uint32_t modeOrder[3] = {
            prefer2x10 ? 1U : 0U,
            prefer2x10 ? 0U : 1U,
            2U
        };

        for (uint32_t mi = 0U; mi < 3U; ++mi) {
            const uint32_t mode = modeOrder[mi];
            uint32_t mp = 1U;
            uint32_t passM = M;
            if (mode == 0U) {
                if (m16 * n32 > L0CInt32Cap) continue;
            } else if (mode == 1U) {
                if (!prefer2x10) continue;
                mp = 2U;
                passM = AlignUp(CeilDiv(m16, 2U), 16U);
            } else {
                if (m16 * n32 <= L0CInt32Cap || M < 128U) continue;
                passM = AlignUp(CeilDiv(m16, 2U), 16U);
            }
            const uint32_t passM16 = AlignUp(passM, 16U);
            if (passM16 * n32 > L0CInt32Cap) continue;

            const bool tryStream = (mode == 0U && M >= 64U && M < N && (passM16 + n32) <= 256U &&
                                    K >= 8192U && ((K & 255U) == 0U) && ((K & 4095U) != 0U));
            if (tryStream) {
                const uint32_t kp = cachedAic;
                const uint32_t ku = ChooseL1AKUnit(K, kp);
                const uint32_t maxMyK = CeilDiv(CeilDiv(K, ku), kp) * ku;
                const uint32_t maxDim = std::max(passM16, n32);
                const uint32_t rawBaseK = std::min(256U, (L0HalfBytes / maxDim) & ~31U);
                const uint32_t sBaseK = (rawBaseK >= 256U) ? 256U : ((rawBaseK >= 128U) ? 128U : rawBaseK);
                const uint32_t candSK = 512U;
                const uint32_t slotTot = AlignUp(passM16 * candSK, 512U) + AlignUp(n32 * candSK, 512U);
                const uint32_t ns = std::min(4U, L1Bytes / slotTot);
                if (sBaseK >= 64U && (candSK % sBaseK) == 0U && ns == 4U && maxMyK >= 1024U) {
                    chosenMParts = mp;
                    chosenNParts = 2U;
                    chosenKParts = kp;
                    chosenKUnit = ku;
                    chosenPassM = 0U;
                    chosenBaseK = sBaseK;
                    chosenSlabK = candSK;
                    chosenSlots = ns;
                    break;
                }
            }

            const uint32_t kpCands[2] = {
                (mode == 1U) ? (cachedAic / 2U) : ((mode == 0U && exact16) ? 16U : cachedAic),
                (mode == 0U && exact16) ? cachedAic : 0U
            };
            for (uint32_t ki = 0U; ki < 2U; ++ki) {
                const uint32_t kp = kpCands[ki];
                if (kp == 0U) continue;
                const bool requireDeepRing = (mode == 0U && exact16 && kp == 16U);

                const uint32_t ku = (M <= 16U && N >= 128U)
                                        ? ChooseTightKUnit(K, kp)
                                        : ChooseL1AKUnit(K, kp);
                const uint32_t maxMyK = CeilDiv(CeilDiv(K, ku), kp) * ku;
                const uint32_t maxMyK32 = AlignUp(maxMyK, 32U);
                const uint32_t maxDim = std::max(passM16, n32);
                uint32_t baseK = std::min(256U, (L0HalfBytes / maxDim) & ~31U);
                if (baseK < 32U) continue;

                const uint32_t l1ABytes = AlignUp(passM16 * maxMyK32, 512U);
                if (l1ABytes >= L1Bytes) continue;
                const uint32_t availB = L1Bytes - l1ABytes;

                uint32_t bestSK = 0U;
                uint32_t bestNS = 0U;
                if (mode == 0U && M > N && M >= 128U && N <= 64U) {
                    const uint32_t pow2BaseK = (baseK >= 256U) ? 256U : ((baseK >= 128U) ? 128U : baseK);
                    for (uint32_t candSK : {512U, 256U}) {
                        if (candSK < pow2BaseK || (candSK % pow2BaseK) != 0U) continue;
                        const uint32_t slotB = AlignUp(n32 * candSK, 512U);
                        const uint32_t ns = availB / slotB;
                        if (ns >= 2U) {
                            baseK = pow2BaseK;
                            bestSK = candSK;
                            bestNS = std::min(4U, ns);
                            break;
                        }
                    }
                }
                if (bestNS < 2U) {
                    const uint32_t maxMult = (M <= 16U && N >= 256U)
                                                 ? std::min(3U, std::max(1U, 512U / baseK))
                                                 : std::max(1U, 512U / baseK);
                    for (uint32_t targetNS : {3U, 2U}) {
                        for (uint32_t mult = maxMult; mult >= 1U; --mult) {
                            const uint32_t candSK = mult * baseK;
                            const uint32_t slotB = AlignUp(n32 * candSK, 512U);
                            const uint32_t ns = availB / slotB;
                            if (ns >= targetNS) {
                                bestSK = candSK;
                                bestNS = std::min(4U, ns);
                                break;
                            }
                        }
                        if (bestNS >= targetNS) break;
                    }
                }
                if (bestNS < 2U) {
                    uint32_t bk = baseK;
                    while (bk >= 64U) {
                        bk -= 32U;
                        const uint32_t slotB = AlignUp(n32 * bk, 512U);
                        const uint32_t ns = availB / slotB;
                        if (ns >= 2U) {
                            baseK = bk;
                            bestSK = bk;
                            bestNS = std::min(4U, ns);
                            break;
                        }
                    }
                }

                if (requireDeepRing && bestNS < 3U) {
                    continue;
                }

                if (bestNS >= 2U) {
                    chosenMParts = mp;
                    chosenNParts = 1U;
                    chosenKParts = kp;
                    chosenKUnit = ku;
                    chosenPassM = (mode == 0U) ? 0U : passM;
                    chosenBaseK = baseK;
                    chosenSlabK = bestSK;
                    chosenSlots = bestNS;
                    break;
                }
            }
            if (chosenSlots >= 2U) break;
        }

        if (chosenSlots >= 2U) {
            const uint32_t usedAic = chosenMParts * chosenKParts;
            const uint32_t preDepth = chosenSlots;
            const uint32_t pow2Stride = NextPow2(n16);
            const uint32_t aivRowsLim = CeilDiv(CeilDiv(M, rowGrain), usedAic * 2U) * rowGrain;
            const uint32_t passM16Final = (chosenPassM > 0U) ? AlignUp(chosenPassM, 16U) : m16;
            const bool canPow2 = (aivRowsLim * pow2Stride <= 2048U) && (passM16Final * pow2Stride <= L0CInt32Cap);
            const uint32_t rowStride = canPow2 ? pow2Stride : n16;
            const uint32_t effSlice = (M < usedAic * 2U && N == rowStride && (N % 16U == 0U) && M >= 8U && N >= 128U && M * 2U <= usedAic * 2U)
                                          ? (N / 2U)
                                          : (aivRowsLim * rowStride);
            const uint32_t bulkElems = AlignUp(effSlice, 8U);
            const uint32_t bulkStride = ((bulkElems & 127U) == 0U) ? (bulkElems + 8U) : bulkElems;
            const bool preferNoAtomic = (chosenKParts >= 8U && chosenKParts <= 32U &&
                                         effSlice <= 2048U && chosenKParts * bulkStride <= 28672U);
            const bool canAtomic = !preferNoAtomic && (aivRowsLim * pow2Stride <= 2048U);

            const bool useTwoGrp = (chosenMParts > 1U) ||
                                   (M >= 96U && M * pow2Stride < 32768U);
            const uint32_t atomGroups = canAtomic ? ((useTwoGrp && chosenKParts >= 8U) ? 2U : 1U) : 0U;
            const uint32_t slotStride = AlignUp(M * rowStride, 128U) + 128U;

            if (aivRowsLim * rowStride <= 2048U) {
                tiling->mParts = chosenMParts;
                tiling->nParts = chosenNParts;
                tiling->kParts = chosenKParts;
                tiling->kUnit = chosenKUnit;
                tiling->baseK = chosenBaseK;
                tiling->slabK = chosenSlabK;
                tiling->mStrip = chosenPassM;
                tiling->nL1Slots = chosenSlots;
                tiling->preDepth = preDepth;
                tiling->rowStride = rowStride;
                tiling->slotStride = slotStride;
                tiling->usedAic = usedAic;
                tiling->useAtomic = atomGroups;

                ReplicateSlots(tilingData, usedAic);
                workspace[0] = static_cast<size_t>(atomGroups > 0U ? atomGroups : chosenKParts) * slotStride * sizeof(int32_t);
                context->SetBlockDim(usedAic);
                context->SetTilingKey(GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_2));
                return ge::GRAPH_SUCCESS;
            }
        }
    }

    if (K >= 4096U && M >= 128U && N >= 64U && (N % 32U == 0U)) {
        const uint32_t kParts = cachedAic;
        const uint32_t kUnit = ChooseL1AKUnit(K, kParts);
        const uint32_t maxMyK = CeilDiv(CeilDiv(K, kUnit), kParts) * kUnit;

        const uint32_t pow2Stride = NextPow2(n16);
        const uint32_t locStripCap = (m16 * n32 >= L0CInt32Cap) ? L0CInt32Cap : L0CHalfCap;
        const uint32_t maxStripL0C = std::min(m16, (locStripCap / n32) & ~15U);
        uint32_t bestNK = 0U;
        uint32_t bestSlabK = 0U;
        uint32_t bestMStrip = 0U;
        uint32_t bestNL1Slots = 2U;

        const uint32_t alignCands[2] = {(maxMyK % 512U == 0U) ? 512U : 256U, 32U};
        for (uint32_t sAlign : alignCands) {
            for (uint32_t nk = 1U; nk <= 8U; ++nk) {
                const uint32_t sK = AlignUp(CeilDiv(maxMyK, nk), sAlign);
                if (nk > 1U && sK >= maxMyK) continue;
                const uint32_t l1B = AlignUp(sK * n32, 512U);
                if (l1B >= L1Bytes) continue;
                const uint32_t availA = (L1Bytes - l1B) / 2U;
                uint32_t candMS = std::min(maxStripL0C, (availA / sK) & ~15U);
                if (candMS < 16U) continue;
                const uint32_t nStrips = CeilDiv(M, candMS);
                if (nStrips > 5U) continue;
                if (nStrips >= 2U) {
                    const uint32_t balMS = AlignUp(CeilDiv(M, nStrips), 16U);
                    if (balMS >= 16U && balMS <= candMS) {
                        candMS = balMS;
                    }
                }
                const uint32_t l1ASlot = AlignUp(candMS * sK, 512U);
                if (l1B + 2U * l1ASlot <= L1Bytes) {
                    bestNK = nk;
                    bestSlabK = sK;
                    bestMStrip = candMS;
                    bestNL1Slots = (nk > 1U && 2U * l1B + 2U * l1ASlot <= L1Bytes) ? 4U : 2U;
                    break;
                }
            }
            if (bestNK > 0U) break;
        }

        if (bestNK > 0U) {
            const uint32_t mStrip = bestMStrip;
            const uint32_t slabK = bestSlabK;
            const uint32_t maxDim = std::max(mStrip, n32);
            const uint32_t baseK = std::min(512U, (L0HalfBytes / maxDim) & ~31U);
            const uint32_t aivRowsLim = CeilDiv(CeilDiv(M, rowGrain), kParts * 2U) * rowGrain;
            const bool canPow2 = (aivRowsLim * pow2Stride <= 2048U) && (mStrip * pow2Stride <= locStripCap);
            const uint32_t rowStride = canPow2 ? pow2Stride : n16;
            const uint32_t numStrips = CeilDiv(M, mStrip);
            const bool keepDualL0C = (numStrips == 2U && (mStrip * n32 <= L0CHalfCap) && (mStrip * rowStride <= L0CHalfCap));
            const uint32_t effSlice = aivRowsLim * rowStride;
            const uint32_t bulkElems = AlignUp(effSlice, 8U);
            const uint32_t bulkStride = ((bulkElems & 127U) == 0U) ? (bulkElems + 8U) : bulkElems;
            const bool preferNoAtomic = (keepDualL0C || bestNK == 1U) &&
                                        (kParts >= 8U && kParts <= 32U &&
                                         effSlice <= 2048U && kParts * bulkStride <= 28672U);
            const bool canAtomic = !preferNoAtomic && (aivRowsLim * pow2Stride <= 2048U) && (mStrip * pow2Stride <= locStripCap);
            const uint32_t atomGroups = canAtomic ? ((kParts >= 16U) ? 4U : ((kParts >= 8U) ? 2U : 1U)) : 0U;
            const uint32_t multiKSlots = 1U;
            const uint32_t slotStride = AlignUp(M * rowStride, 128U) + 128U;

            if (aivRowsLim * rowStride <= 2048U) {
                tiling->mParts = 1U;
                tiling->nParts = multiKSlots;
                tiling->kParts = kParts;
                tiling->kUnit = kUnit;
                tiling->baseK = baseK;
                tiling->slabK = slabK;
                tiling->mStrip = mStrip;
                tiling->nL1Slots = bestNL1Slots;
                tiling->preDepth = 1U;
                tiling->rowStride = rowStride;
                tiling->slotStride = slotStride;
                tiling->usedAic = kParts;
                tiling->useAtomic = atomGroups;

                ReplicateSlots(tilingData, kParts);
                workspace[0] = static_cast<size_t>(atomGroups > 0U ? atomGroups : (kParts * multiKSlots)) * slotStride * sizeof(int32_t);
                context->SetBlockDim(kParts);
                context->SetTilingKey(GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_6));
                return ge::GRAPH_SUCCESS;
            }
        }
    }

    tiling->nTiles = CeilDiv(N, TileN);
    const uint32_t tiles = CeilDiv(M, TileM) * tiling->nTiles;
    tiling->tilesPerTask = (N % 16U == 0U) ? 1U : tiling->nTiles;
    tiling->taskCount = tiles / tiling->tilesPerTask;
    tiling->cubeCores = std::min(cachedAic, tiling->taskCount);
    ReplicateSlots(tilingData, tiling->cubeCores);
    workspace[0] = static_cast<size_t>(tiles) * TileM * TileN * sizeof(int32_t);
    context->SetBlockDim(tiling->cubeCores);
    context->SetTilingKey(GET_TPL_TILING_KEY(QUANTBATCHMATMULV3_TPL_SCH_MODE_0));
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
