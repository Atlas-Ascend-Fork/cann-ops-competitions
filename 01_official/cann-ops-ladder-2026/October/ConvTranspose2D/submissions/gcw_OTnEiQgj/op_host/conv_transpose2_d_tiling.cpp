#include <algorithm>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/conv_transpose2_d_tiling_data.h"
#include "../op_kernel/conv_transpose2_d_tiling_key.h"

namespace optiling {

static inline uint32_t SelectCubeK(int64_t channels, bool halfInput)
{
    if (halfInput && channels >= 64) return 64U;
    return channels >= 32 ? 32U : 16U;
}

static uint32_t NarrowBufferPlan(uint32_t ci, uint32_t co, uint32_t h, uint32_t w, uint32_t rows)
{
    const auto blocks = [](uint32_t bytes) { return (bytes + 511U) >> 9U; };
    const uint32_t pitch = ((rows + 1U) * 16U + 127U) & ~127U;
    const uint32_t rawX = blocks(ci * pitch * 2U);
    const uint32_t rawW = rawX + blocks(ci * h * w * 2U + 256U);
    const uint32_t weights = ci * co * 9U;
    const uint32_t usedWeights = weights <= 512U ? weights : ci * 16U;
    const uint32_t afterW = rawW + blocks(((usedWeights + 63U) & ~63U) * 2U);
    return rawX | (rawW << 9U) | (afterW << 18U);
}

static inline uint32_t GcdU32(uint32_t a, uint32_t b)
{
    while (b != 0U) {
        const uint32_t t = a % b;
        a = b;
        b = t;
    }
    return (a == 0U) ? 1U : a;
}

static inline uint32_t MaxWorkerRowsGcd(uint32_t nBatches, uint32_t qH, uint32_t workersPerCg)
{
    const uint32_t g = GcdU32(nBatches, workersPerCg);
    const uint32_t wPerG = workersPerCg / g;
    const uint32_t rowsPerG = (nBatches / g) * qH;
    return (rowsPerG + wPerG - 1U) / wPerG;
}

static inline uint32_t ClampSpan(uint32_t qh, int32_t maxPadT, int32_t maxReach, uint32_t H_in)
{
    int32_t span = static_cast<int32_t>(qh) + maxPadT + maxReach;
    if (span < 1) span = 1;
    if (span > static_cast<int32_t>(H_in)) span = static_cast<int32_t>(H_in);
    return static_cast<uint32_t>(span);
}

static inline uint32_t ChoosePixStepHost(
    uint32_t spanPix, uint32_t waveBatchCnt, uint32_t waveC1Cnt, uint32_t targetAiv)
{
    const uint32_t minUnits = (targetAiv * 3U) >> 2U;
    uint32_t step = 1024U;
    if (((spanPix & 15U) == 0U) && (spanPix <= 1024U)) {
        step = spanPix;
    } else if (spanPix > 1024U && spanPix <= 2048U &&
               waveBatchCnt * waveC1Cnt * 2U >= minUnits &&
               waveBatchCnt * waveC1Cnt * 2U <= targetAiv) {
        step = (((spanPix + 1U) >> 1U) + 15U) & ~15U;
    }
    const uint32_t minStep = 64U;
    while (step > minStep &&
           waveBatchCnt * waveC1Cnt * ((spanPix + step - 1U) / step) < minUnits) {
        step >>= 1U;
        step &= ~15U;
        if (step < minStep) {
            step = minStep;
            break;
        }
    }
    if (spanPix > step && targetAiv > 0U) {
        const uint32_t planes = waveBatchCnt * waveC1Cnt;
        const uint32_t baseChunks = (spanPix + step - 1U) / step;
        if (((planes * baseChunks) % targetAiv) != 0U) {
            uint32_t bestMaxPix = ((planes * baseChunks + targetAiv - 1U) / targetAiv) * step;
            for (uint32_t dc = 1U; dc <= 2U; ++dc) {
                const uint32_t cTry = baseChunks + dc;
                const uint32_t sTry = (((spanPix + cTry - 1U) / cTry) + 15U) & ~15U;
                if (sTry < 512U) continue;
                const uint32_t actChunks = (spanPix + sTry - 1U) / sTry;
                const uint32_t maxPixTry = ((planes * actChunks + targetAiv - 1U) / targetAiv) * sTry;
                if (maxPixTry + 128U <= bestMaxPix) {
                    bestMaxPix = maxPixTry;
                    step = sTry;
                }
            }
        }
    }
    return step;
}

struct PinWCgEval {
    bool valid = false;
    uint32_t activeWorkersPerCg = 1U;
    uint32_t bN = 16U;
    uint32_t l1ABase0 = 0U;
    uint32_t l1ATotalBytes = 0U;
    uint32_t twoPassMode = 0U;
    uint32_t qhStep = 1U;
    uint32_t c1Win = 1U;
    uint32_t maxTileBM = 16U;
    uint32_t maxTileL1H = 1U;
    uint32_t numWins = 1U;
    bool doubleL1A = false;
    bool useDoubleL0C = false;
    uint64_t totalWElemsAligned = 0ULL;
    uint64_t wsWBytes = 0ULL;
};

static inline PinWCgEval EvaluatePinWCg(
    uint32_t cg, uint32_t aicCount, uint32_t uStride,
    uint32_t N, uint32_t C_in, uint32_t H_in, uint32_t W_in, uint32_t C_out,
    uint32_t K2, uint32_t qH, uint32_t qW, uint32_t elemBytes, uint32_t c0Elems,
    uint32_t polyBK, int32_t maxPadT, int32_t maxReach, uint32_t maxPhaseFHW,
    uint64_t wsXBytes)
{
    PinWCgEval ev;
    const uint32_t coBlocks16 = C_out / 16U;
    if (cg == 0U || (aicCount % cg) != 0U || (coBlocks16 % cg) != 0U) {
        return ev;
    }
    const uint32_t bN = C_out / cg;
    if (bN < 16U || bN > 128U) return ev;
    if (32U * bN * K2 > 40960U) return ev;
    if (32U * bN * maxPhaseFHW > 36864U) return ev;
    if ((((C_out - bN) * K2) / c0Elems) > 65535U) return ev;

    const uint64_t wElemsAligned = (static_cast<uint64_t>(K2) * static_cast<uint64_t>(C_in) * bN + 255ULL) & ~255ULL;
    const uint64_t wGrpBytes = wElemsAligned * elemBytes;
    if (wGrpBytes > 327680ULL) return ev;

    const uint32_t l1ABase0 = static_cast<uint32_t>((wGrpBytes + 511ULL) & ~511ULL);
    const uint32_t l1ATotalBytes = 524288U - l1ABase0;
    const uint32_t l1ADoubleSlotBytes = l1ATotalBytes >> 1U;
    const uint32_t minSpan = ClampSpan(1U, maxPadT, maxReach, H_in);
    const uint64_t minL1ABytes = static_cast<uint64_t>(C_in) * minSpan * W_in * elemBytes;
    if (((qW + 15U) & ~15U) > 256U || minL1ABytes > l1ATotalBytes) {
        return ev;
    }

    const uint32_t workersPerCg = aicCount / cg;
    const uint32_t totalRowsAllN = N * qH;
    const uint64_t estMac = static_cast<uint64_t>(N) * H_in * W_in * C_in * C_out * K2;
    uint32_t maxWCap = workersPerCg;
    if (cg == 1U && wGrpBytes <= 65536ULL && estMac <= 64000000ULL) {
        maxWCap = std::min<uint32_t>(workersPerCg, 8U);
        if (maxWCap >= N && (maxWCap % N) != 0U) {
            maxWCap = (maxWCap / N) * N;
        }
    } else if (cg == 1U && elemBytes == 2U && uStride == 2U && N >= 4U &&
               (workersPerCg % N) != 0U && (((workersPerCg / N) * N) * 5U >= 4U * workersPerCg)) {
        maxWCap = (workersPerCg / N) * N;
    }
    const uint32_t activeWorkersPerCg = std::min<uint32_t>(maxWCap, totalRowsAllN);
    const uint64_t wsWBytes = (static_cast<uint64_t>(cg) * wElemsAligned * elemBytes + 511ULL) & ~511ULL;

    uint32_t twoPassCand = 0U;
    if (wsWBytes + wsXBytes >= 262144ULL) {
        const bool fixesBatchStraddle =
            (uStride == 2U) && (N >= 4U) && ((activeWorkersPerCg % N) != 0U) && ((activeWorkersPerCg % (N >> 1U)) == 0U);
        if (N >= 2U && ((N & 1U) == 0U) && ((N >> 1U) * qH >= activeWorkersPerCg) &&
            (wsXBytes >= 2ULL * 1024ULL * 1024ULL || fixesBatchStraddle)) {
            twoPassCand = 1U;
        }
    }

    auto solveQhAndWin = [&](uint32_t passMode, uint32_t& outQhStep, uint32_t& outC1Win,
                             uint32_t& outMaxBM, uint32_t& outMaxL1H, uint32_t& outNumWins, bool& outDblL1A) {
        const uint32_t effN = (passMode == 1U) ? (N >> 1U) : N;
        uint32_t maxStripRows = std::min<uint32_t>(qH, MaxWorkerRowsGcd(effN, qH, activeWorkersPerCg));
        if (maxStripRows == 0U) maxStripRows = 1U;

        const uint32_t C1_in = C_in / c0Elems;
        const uint32_t c1Align = std::max<uint32_t>(1U, polyBK / c0Elems);
        uint32_t bestDblL1 = 0U;
        uint32_t bestSingle = 1U;
        const uint32_t maxBMAllow = (uStride == 1U && C1_in == 1U && (polyBK * elemBytes <= 64U) && (bN <= 32U)) ? 384U : 256U;
        for (uint32_t qh = 1U; qh <= maxStripRows; ++qh) {
            const uint32_t bMCand = ((qh * qW) + 15U) & ~15U;
            if (bMCand > maxBMAllow) break;
            const uint32_t span = ClampSpan(qh, maxPadT, maxReach, H_in);
            const uint64_t reqL1ABytes = static_cast<uint64_t>(C_in) * span * W_in * elemBytes;
            if (reqL1ABytes <= l1ATotalBytes) bestSingle = qh;
            if (reqL1ABytes <= l1ADoubleSlotBytes) bestDblL1 = qh;
        }

        uint32_t qhStep = 1U;
        uint32_t c1Win = C1_in;
        if (bestDblL1 == bestSingle || (bestDblL1 > 0U && (((bestDblL1 * qW) + 15U) & ~15U) >= 192U)) {
            qhStep = bestDblL1;
        } else {
            qhStep = bestSingle;
            const uint32_t span = ClampSpan(qhStep, maxPadT, maxReach, H_in);
            const uint64_t reqL1ABytes = static_cast<uint64_t>(C_in) * span * W_in * elemBytes;
            if (reqL1ABytes > l1ADoubleSlotBytes) {
                const uint32_t perC1Bytes = span * W_in * c0Elems * elemBytes;
                const uint32_t cw = ((l1ADoubleSlotBytes / perC1Bytes) / c1Align) * c1Align;
                if (cw >= c1Align && cw * 2U >= C1_in) {
                    c1Win = cw;
                } else if (bestDblL1 > 0U) {
                    qhStep = bestDblL1;
                }
            }
        }
        const uint32_t maxL1H = ClampSpan(qhStep, maxPadT, maxReach, H_in);
        const uint64_t remBytes = (C1_in > c1Win)
            ? (static_cast<uint64_t>(C1_in - c1Win) * maxL1H * W_in * c0Elems * elemBytes)
            : 0ULL;
        const uint32_t nWins = (c1Win >= C1_in) ? 1U : ((remBytes <= l1ADoubleSlotBytes) ? 2U : 3U);
        const uint32_t maxWinC1 = (nWins == 2U && (C1_in - c1Win) > c1Win) ? (C1_in - c1Win) : c1Win;
        const uint64_t winBytes = static_cast<uint64_t>(maxWinC1) * maxL1H * W_in * c0Elems * elemBytes;

        outQhStep = qhStep;
        outC1Win = c1Win;
        outMaxBM = ((qhStep * qW) + 15U) & ~15U;
        outMaxL1H = maxL1H;
        outNumWins = nWins;
        outDblL1A = (winBytes <= l1ADoubleSlotBytes);
    };

    uint32_t qhStep = 1U, c1Win = 1U, maxBM = 16U, maxL1H = 1U, nWins = 1U;
    bool dblL1A = false;
    solveQhAndWin(0U, qhStep, c1Win, maxBM, maxL1H, nWins, dblL1A);
    const uint32_t maxRows0 = std::min<uint32_t>(qH, MaxWorkerRowsGcd(N, qH, activeWorkersPerCg));
    const uint32_t estTiles = (maxRows0 + qhStep - 1U) / qhStep;
    const bool preferRingFp16 =
        (elemBytes == 2U) && (uStride == 2U) && (bN >= 32U) && (qhStep >= 2U) &&
        ((W_in * elemBytes) & 31U) == 0U && (maxL1H * W_in <= 384U) && (wsXBytes >= 524288ULL);
    if (preferRingFp16) {
        twoPassCand = 0U;
        if (estTiles > 0U) {
            const uint32_t tightQh = (maxRows0 + estTiles - 1U) / estTiles;
            if (tightQh >= 3U && tightQh < qhStep) {
                qhStep = tightQh;
                maxBM = ((qhStep * qW) + 15U) & ~15U;
                maxL1H = ClampSpan(qhStep, maxPadT, maxReach, H_in);
            }
        }
    } else if (twoPassCand > 0U) {
        solveQhAndWin(twoPassCand, qhStep, c1Win, maxBM, maxL1H, nWins, dblL1A);
        if (!dblL1A || nWins > 1U) {
            twoPassCand = 0U;
            solveQhAndWin(0U, qhStep, c1Win, maxBM, maxL1H, nWins, dblL1A);
        }
    }

    ev.valid = true;
    ev.activeWorkersPerCg = activeWorkersPerCg;
    ev.bN = bN;
    ev.l1ABase0 = l1ABase0;
    ev.l1ATotalBytes = l1ATotalBytes;
    ev.twoPassMode = twoPassCand;
    ev.qhStep = qhStep;
    ev.c1Win = c1Win;
    ev.maxTileBM = maxBM;
    ev.maxTileL1H = maxL1H;
    ev.numWins = nWins;
    ev.doubleL1A = dblL1A;
    ev.useDoubleL0C = (maxBM * bN <= 16384U);
    ev.totalWElemsAligned = wElemsAligned;
    ev.wsWBytes = wsWBytes;
    return ev;
}

static ge::graphStatus ConvTranspose2DTilingFunc(gert::TilingContext* context)
{
    auto* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    static thread_local const void* cachedPlatPtr = nullptr;
    static thread_local uint32_t cachedAivCount = 0U;
    static thread_local uint32_t cachedAicCount = 0U;
    if (cachedPlatPtr != platformInfo || cachedAivCount == 0U || cachedAicCount == 0U) {
        auto platform = platform_ascendc::PlatformAscendC(platformInfo);
        cachedAivCount = platform.GetCoreNumAiv();
        cachedAicCount = platform.GetCoreNumAic();
        cachedPlatPtr = platformInfo;
    }
    const uint32_t aivCount = cachedAivCount;
    const uint32_t aicCount = cachedAicCount;
    if (aivCount == 0U || aicCount == 0U) return ge::GRAPH_FAILED;

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);

    const gert::StorageShape* xShapePtr = context->GetInputShape(0);
    const gert::StorageShape* wShapePtr = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, wShapePtr);
    const gert::Shape& xShape = xShapePtr->GetStorageShape();
    const gert::Shape& wShape = wShapePtr->GetStorageShape();
    if (xShape.GetDimNum() < 4 || wShape.GetDimNum() < 4) {
        return ge::GRAPH_FAILED;
    }

    int64_t stride = 1, padding = 0, outputPadding = 0, dilation = 1;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        if (const int64_t* p = attrs->GetAttrPointer<int64_t>(0)) stride = *p;
        if (const int64_t* p = attrs->GetAttrPointer<int64_t>(1)) padding = *p;
        if (const int64_t* p = attrs->GetAttrPointer<int64_t>(2)) outputPadding = *p;
        if (const int64_t* p = attrs->GetAttrPointer<int64_t>(3)) dilation = *p;
    }

    const int64_t N = xShape.GetDim(0);
    const int64_t C_in = xShape.GetDim(1);
    const int64_t H_in = xShape.GetDim(2);
    const int64_t W_in = xShape.GetDim(3);
    const int64_t C_out = wShape.GetDim(1);
    const int64_t kH = wShape.GetDim(2);
    const int64_t kW = wShape.GetDim(3);

    const int64_t H_out = (H_in - 1) * stride - 2 * padding + dilation * (kH - 1) + outputPadding + 1;
    const int64_t W_out = (W_in - 1) * stride - 2 * padding + dilation * (kW - 1) + outputPadding + 1;
    if (N <= 0 || C_in <= 0 || H_in <= 0 || W_in <= 0 || C_out <= 0 || H_out <= 0 || W_out <= 0) {
        return ge::GRAPH_FAILED;
    }

    const gert::StorageShape* bShapePtr = context->GetOptionalInputShape(2);
    const auto* bDesc = context->GetOptionalInputDesc(2);
    const uint32_t hasBias =
        (bShapePtr != nullptr && bDesc != nullptr && bShapePtr->GetStorageShape().GetShapeSize() > 0) ? 1U : 0U;

    const auto* xDesc = context->GetInputDesc(0);
    const bool isFp16 = (xDesc != nullptr && xDesc->GetDataType() == ge::DT_FLOAT16);

    ConvTranspose2DTilingData* tiling = context->GetTilingData<ConvTranspose2DTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->N = static_cast<uint32_t>(N);
    tiling->C_in = static_cast<uint32_t>(C_in);
    tiling->H_in = static_cast<uint32_t>(H_in);
    tiling->W_in = static_cast<uint32_t>(W_in);
    tiling->C_out = static_cast<uint32_t>(C_out);
    tiling->kH = static_cast<uint32_t>(kH);
    tiling->kW = static_cast<uint32_t>(kW);
    tiling->H_out = static_cast<uint32_t>(H_out);
    tiling->W_out = static_cast<uint32_t>(W_out);
    tiling->stride = static_cast<uint32_t>(stride);
    tiling->padding = static_cast<uint32_t>(padding);
    tiling->output_padding = static_cast<uint32_t>(outputPadding);
    tiling->dilation = static_cast<uint32_t>(dilation);
    tiling->hasBias = hasBias;
    tiling->isFp16 = isFp16 ? 1U : 0U;

    const uint32_t uStride = static_cast<uint32_t>(stride);
    const uint32_t K2 = static_cast<uint32_t>(kH * kW);
    const uint64_t totalMac = static_cast<uint64_t>(N) * static_cast<uint64_t>(H_in) * static_cast<uint64_t>(W_in) *
                              static_cast<uint64_t>(C_in) * static_cast<uint64_t>(C_out) * static_cast<uint64_t>(K2);

    const uint32_t qHMax = (static_cast<uint32_t>(H_out) + uStride - 1U) / uStride;
    const uint32_t qWMax = (static_cast<uint32_t>(W_out) + uStride - 1U) / uStride;
    const uint32_t maxW = std::max<uint32_t>(static_cast<uint32_t>(W_in), qWMax);

    if (totalMac <= 2000000ULL && (kH == 3) && (kW == 3) && (dilation == 1) && (uStride <= 2U) &&
        (maxW <= 16U) && (static_cast<uint64_t>(C_in) * H_in * W_in <= 4096ULL) &&
        (static_cast<uint64_t>(C_in) * C_out * 9ULL <= 4096ULL) &&
        (static_cast<uint64_t>(H_out) * W_out <= 4096ULL) && (C_out <= 128)) {
        const uint32_t totalPlanes = static_cast<uint32_t>(N * C_out);
        const auto* wDesc = context->GetInputDesc(1);
        const bool dtypeMatch = (xDesc != nullptr) &&
            (xDesc->GetDataType() == ge::DT_FLOAT || xDesc->GetDataType() == ge::DT_FLOAT16) &&
            (wDesc == nullptr || wDesc->GetDataType() == xDesc->GetDataType()) &&
            (hasBias == 0U || bDesc == nullptr || bDesc->GetDataType() == ge::DT_FLOAT);

        if (dtypeMatch && (wShape.GetDim(0) == C_in) && (uStride == 2U) && (padding == 1) &&
            (outputPadding == 0 || outputPadding == 1) &&
            (H_in >= 2 && H_in <= 16) && (W_out <= 32) &&
            (H_out == 2 * H_in - 1 + outputPadding) && (W_out == 2 * W_in - 1 + outputPadding) &&
            (totalPlanes >= 1U) && (totalPlanes <= aivCount) && (totalPlanes <= 255U)) {
            const uint32_t qHStripMax = static_cast<uint32_t>(H_in);
            const uint32_t p1P = (qHStripMax * 16U + 63U) & ~63U;
            const uint32_t p1WayFloats = (qHStripMax <= 4U) ? 832U
                : ((qHStripMax <= 8U) ? 1344U : ((qHStripMax <= 12U) ? 1856U : 2624U));
            const uint32_t p1XStrideCi = isFp16
                ? (((qHStripMax + 1U) * 16U + 63U) & ~63U)
                : ((qHStripMax + 1U) * 16U);
            const uint32_t p1XBytes = (((static_cast<uint32_t>(C_in) * p1XStrideCi + 63U) & ~63U) + 64U) * 4U;
            const uint32_t p1RawX16Bytes = isFp16 ? (((static_cast<uint32_t>(C_in) * static_cast<uint32_t>(H_in) * static_cast<uint32_t>(W_in) + 63U) & ~63U) * 2U) : 0U;
            const uint32_t p1WTotal = static_cast<uint32_t>(C_in) * static_cast<uint32_t>(C_out) * 9U;
            const uint32_t p1WF32Elems = isFp16 ? ((p1WTotal <= 512U) ? p1WTotal : (static_cast<uint32_t>(C_in) * 16U))
                                                : (static_cast<uint32_t>(C_in) * 16U);
            const uint32_t p1WBytes = ((p1WF32Elems + 63U) & ~63U) * 4U;
            const uint32_t p1RawW16Bytes = isFp16 ? (((p1WF32Elems + 63U) & ~63U) * 2U) : 0U;
            const uint32_t p1TmpXF32Bytes = isFp16 ? (((static_cast<uint32_t>(C_in) * static_cast<uint32_t>(H_in) * static_cast<uint32_t>(W_in) + 63U) & ~63U) * 4U + 256U) : 0U;
            const uint32_t p1OutBytes = 2U * qHStripMax * 32U * 4U;
            const uint32_t p1PreAccBytes =
                ((p1XBytes + 511U) & ~511U) + ((p1RawX16Bytes + 511U) & ~511U) +
                ((p1WBytes + 511U) & ~511U) + ((p1RawW16Bytes + 511U) & ~511U) + 1024U;
            const uint32_t p1Ways = (C_in >= 4) ? 2U : 1U;
            const bool p1UbOk =
                (p1P <= 256U) &&
                (p1PreAccBytes + p1Ways * p1WayFloats * 4U + p1TmpXF32Bytes <= 157056U) &&
                (isFp16 ? (p1OutBytes <= 4096U) : (p1OutBytes <= 8192U));

            const bool canUseFullVectorRow = !isFp16 && (W_in == 16) && p1UbOk && (p1PreAccBytes <= 150784U);
            const bool canUseNarrowRow = isFp16 && (W_in >= 2) && (W_in <= 15) && (H_in >= 4) && p1UbOk;
            if (canUseFullVectorRow || canUseNarrowRow) {
                currentWorkspace[0] = 0ULL;
                const uint32_t p1EvenOnly = (totalPlanes <= 4U && totalPlanes * 2U <= aivCount) ? 1U : 0U;
                const uint64_t p1Packed =
                    (static_cast<uint64_t>(static_cast<uint32_t>(C_in)) & 0xFFFFULL) |
                    ((static_cast<uint64_t>(static_cast<uint32_t>(H_in)) & 0x1FULL) << 16U) |
                    ((static_cast<uint64_t>(static_cast<uint32_t>(W_in)) & 0x1FULL) << 21U) |
                    ((static_cast<uint64_t>(static_cast<uint32_t>(C_out)) & 0xFFULL) << 26U) |
                    ((static_cast<uint64_t>(totalPlanes) & 0xFFULL) << 34U) |
                    ((static_cast<uint64_t>(static_cast<uint32_t>(outputPadding)) & 1ULL) << 42U) |
                    ((static_cast<uint64_t>(hasBias) & 1ULL) << 43U) |
                    ((static_cast<uint64_t>(p1EvenOnly) & 1ULL) << 46U) |
                    ((static_cast<uint64_t>(aivCount >> 1U) & 0x3FULL) << 48U);
                tiling->activeCores = totalPlanes;
                tiling->evenCoreOnly = p1EvenOnly;
                tiling->numHStrips = 1U;
                tiling->coChunk = 1U;
                tiling->numCoBlocks = static_cast<uint32_t>(C_out);
                tiling->aux0 = static_cast<uint32_t>(p1Packed & 0xFFFFFFFFULL);
                tiling->aux1 = static_cast<uint32_t>(p1Packed >> 32U);
                if (isFp16) {
                    const uint32_t plan = NarrowBufferPlan(C_in, C_out, H_in, W_in, qHStripMax);
                    tiling->aux2 = plan;
                    tiling->aux3 = plan;
                }
                context->SetBlockDim(p1EvenOnly ? (totalPlanes * 2U) : totalPlanes);
                context->SetTilingKey(GET_TPL_TILING_KEY(CT2D_VECTOR_SMALL, isFp16 ? 2ULL : 1ULL));
                return ge::GRAPH_SUCCESS;
            }
        }

        const uint32_t s1PhaseStride = (qHMax * 16U + 7U) & ~7U;
        if (!isFp16 && (uStride == 1U) && (padding == 0) && (outputPadding == 0) &&
            (W_in <= 14) && (W_out == W_in + 2) && (H_out == H_in + 2) && (H_out <= 32) &&
            (s1PhaseStride > 0U) && (8192U / s1PhaseStride >= 8U) &&
            (totalPlanes >= 1U) && (totalPlanes <= aivCount) && (totalPlanes <= 255U)) {
            currentWorkspace[0] = 0ULL;
            const uint32_t evenOnly = (totalPlanes <= (aivCount >> 1U) && totalPlanes <= 8U) ? 1U : 0U;
            const uint64_t packed = static_cast<uint64_t>(C_in) |
                (static_cast<uint64_t>(H_in) << 16U) | (static_cast<uint64_t>(W_in) << 21U) |
                (static_cast<uint64_t>(C_out) << 26U) | (static_cast<uint64_t>(totalPlanes) << 34U) |
                (static_cast<uint64_t>(evenOnly) << 42U) | (static_cast<uint64_t>(hasBias) << 43U) |
                (1ULL << 45U);
            tiling->activeCores = totalPlanes;
            tiling->evenCoreOnly = evenOnly;
            tiling->numHStrips = 1U;
            tiling->coChunk = 1U;
            tiling->numCoBlocks = static_cast<uint32_t>(C_out);
            tiling->aux0 = static_cast<uint32_t>(packed);
            tiling->aux1 = static_cast<uint32_t>(packed >> 32U);
            context->SetBlockDim(evenOnly ? (totalPlanes * 2U) : totalPlanes);
            context->SetTilingKey(GET_TPL_TILING_KEY(CT2D_VECTOR_SMALL, 0ULL));
            return ge::GRAPH_SUCCESS;
        }
    }

    const uint32_t elemBytes = isFp16 ? 2U : 4U;
    const uint32_t c0Elems = 32U / elemBytes;
    const uint32_t qH = qHMax;
    const uint32_t qW = qWMax;
    const uint32_t numPhases = uStride * uStride;

    if (dilation <= 255 && (uStride == 1U || (uStride == 2U && dilation == 1)) &&
        ((C_in % 16) == 0) && ((C_out % 16) == 0) &&
        (K2 >= 4U) && (K2 <= 25U) && (kH <= 7) && (kW <= 7) &&
        (W_in <= 512) && (qW <= 256U) &&
        (static_cast<uint64_t>(H_in) * static_cast<uint64_t>(W_in) <= 65535ULL) &&
        ((uStride == 1U) || (((2U * qW * elemBytes) & 31U) == 0U))) {
        bool geomOk = true;
        const int32_t iPad = static_cast<int32_t>(padding);
        const int32_t iDil = static_cast<int32_t>(dilation);
        const int32_t iStride = static_cast<int32_t>(uStride);
        const int32_t effDil = (uStride == 1U) ? iDil : 1;

        uint32_t splitHk[2] = {0U, 0U};
        int32_t padTGlobal[2] = {0, 0};
        for (uint32_t ph = 0U; ph < uStride; ++ph) {
            uint32_t cnt = 0U;
            int32_t khMax = -1;
            for (int32_t kh = static_cast<int32_t>(kH) - 1; kh >= 0; --kh) {
                const int32_t num = kh * iDil - iPad - static_cast<int32_t>(ph);
                if ((num % iStride) == 0) {
                    if (cnt == 0U) khMax = kh;
                    ++cnt;
                }
            }
            if (cnt == 0U || cnt > 8U) {
                geomOk = false;
                break;
            }
            const int32_t pT = (khMax * iDil - iPad - static_cast<int32_t>(ph)) / iStride;
            if (pT < 0 || pT > 255) {
                geomOk = false;
                break;
            }
            splitHk[ph] = cnt;
            padTGlobal[ph] = pT;
        }

        uint32_t splitWk[2] = {0U, 0U};
        for (uint32_t pw = 0U; pw < uStride && geomOk; ++pw) {
            uint32_t cnt = 0U;
            int32_t kwMax = -1;
            for (int32_t kw = static_cast<int32_t>(kW) - 1; kw >= 0; --kw) {
                const int32_t num = kw * iDil - iPad - static_cast<int32_t>(pw);
                if ((num % iStride) == 0) {
                    if (cnt == 0U) kwMax = kw;
                    ++cnt;
                }
            }
            if (cnt == 0U || cnt > 8U) {
                geomOk = false;
                break;
            }
            const int32_t pL = (kwMax * iDil - iPad - static_cast<int32_t>(pw)) / iStride;
            const int32_t pR = static_cast<int32_t>(qW) +
                               (static_cast<int32_t>(cnt) - 1) * effDil -
                               static_cast<int32_t>(W_in) - pL;
            if (pL < 0 || pL > 255 || pR < 0 || pR > 255) {
                geomOk = false;
                break;
            }
            splitWk[pw] = cnt;
        }

        if (geomOk) {
            int32_t maxPadT = 0;
            int32_t maxReach = 0;
            uint32_t maxPhaseFHW = 0U;
            for (uint32_t ph = 0U; ph < uStride; ++ph) {
                const int32_t pT = padTGlobal[ph];
                const int32_t reach = (static_cast<int32_t>(splitHk[ph]) - 1) * effDil - pT;
                if (ph == 0U || pT > maxPadT) maxPadT = pT;
                if (ph == 0U || reach > maxReach) maxReach = reach;
                for (uint32_t pw = 0U; pw < uStride; ++pw) {
                    const uint32_t fhw = splitHk[ph] * splitWk[pw];
                    if (fhw > maxPhaseFHW) maxPhaseFHW = fhw;
                }
            }

            const uint32_t polyBK = SelectCubeK(C_in, isFp16);
            const uint64_t wsXBytes =
                (static_cast<uint64_t>(N) * static_cast<uint64_t>(C_in) *
                 static_cast<uint64_t>(H_in) * static_cast<uint64_t>(W_in) * elemBytes + 511ULL) & ~511ULL;

            if (isFp16 && (uStride == 1U) && ((C_in & 15) == 0) && ((C_out & 15) == 0) &&
                (C_out <= 128) && (32U * static_cast<uint32_t>(C_out) * K2 <= 40960U) &&
                (static_cast<uint64_t>(H_out) * static_cast<uint64_t>(W_out) <= 0xFFFFFFFFULL) &&
                (static_cast<uint32_t>(N) <= aicCount)) {
                const uint32_t maxWPerBS1 = std::min<uint32_t>(aicCount / static_cast<uint32_t>(N), static_cast<uint32_t>(H_out));
                const uint32_t planeElemsS1 = static_cast<uint32_t>(H_out) * static_cast<uint32_t>(W_out);
                const uint32_t padRowS1 = (planeElemsS1 + 15U) & ~15U;
                const uint32_t rowAlignS1 = 16U / GcdU32(static_cast<uint32_t>(W_out), 16U);
                const bool canContigFlush8 =
                    (C_in == 16) && (C_out == 16) && (totalMac <= 32000000ULL) &&
                    ((planeElemsS1 & 15U) != 0U) && ((planeElemsS1 & 1U) == 0U) &&
                    (8U * padRowS1 <= 14336U) && ((padRowS1 >> 4U) * 8U <= 1024U) &&
                    (static_cast<uint32_t>(H_in) * static_cast<uint32_t>(W_in) <= 1024U) &&
                    (static_cast<uint32_t>(H_out) >= rowAlignS1) &&
                    (rowAlignS1 * static_cast<uint32_t>(W_out) <= 816U);
                if (canContigFlush8) {
                    const uint32_t usedAicCf = static_cast<uint32_t>(N);
                    const uint32_t kTotalCf = K2 * 16U;
                    uint32_t trCf = rowAlignS1;
                    while ((trCf + rowAlignS1) < static_cast<uint32_t>(H_out) &&
                           (trCf + rowAlignS1) * static_cast<uint32_t>(W_out) <= 816U) {
                        trCf += rowAlignS1;
                    }
                    const uint32_t bM0Cf = ((trCf * static_cast<uint32_t>(W_out)) + 15U) & ~15U;
                    const uint32_t remRowsCf = (static_cast<uint32_t>(H_out) > trCf) ? (static_cast<uint32_t>(H_out) - trCf) : 0U;
                    const uint32_t bMRemCf = ((remRowsCf * static_cast<uint32_t>(W_out)) + 15U) & ~15U;
                    const uint32_t bMCf = (bMRemCf <= 816U && bMRemCf > bM0Cf) ? bMRemCf : bM0Cf;
                    uint32_t bKCf = 16U;
                    for (uint32_t bk = 128U; bk >= 16U; bk -= 16U) {
                        if (bMCf * bk <= 16384U && bk * 16U <= 16384U && (kTotalCf % bk) == 0U) {
                            bKCf = bk;
                            break;
                        }
                    }
                    const uint32_t wElemsCf = (kTotalCf * 16U + 255U) & ~255U;
                    const uint32_t rawPPadCf = (static_cast<uint32_t>(H_in) * static_cast<uint32_t>(W_in) + 15U) & ~15U;
                    const uint32_t wSlotCf = ((wElemsCf + 256U) + 255U) & ~255U;
                    const uint64_t wsWCf = (static_cast<uint64_t>(usedAicCf) * wSlotCf * 2ULL + 511ULL) & ~511ULL;
                    const uint32_t l1ABaseCf = ((wElemsCf * 2U + 511U) & ~511U) + 512U;
                    const uint32_t xSlotBytesCf = ((16U * rawPPadCf * 2U) + 511U) & ~511U;
                    const uint32_t wsOutSlotCf = ((16U * bMCf) + 255U) & ~255U;
                    const uint64_t wsOutCf = static_cast<uint64_t>(usedAicCf) * 2ULL * wsOutSlotCf * 2ULL;
                    if (bMCf * 16U <= 16384U && rawPPadCf <= 1024U && (l1ABaseCf + 2U * xSlotBytesCf <= 524288U)) {
                        currentWorkspace[0] = static_cast<size_t>(wsWCf + wsOutCf);
                        tiling->usedAic = usedAicCf;
                        tiling->numCoGroups = 1U;
                        tiling->numHStrips = 1U | 0x2000U | 0x4000U;
                        tiling->maxCoSub = 16U;
                        tiling->ihStep = trCf;
                        tiling->bK = bKCf;
                        tiling->wsWBytes = static_cast<uint32_t>(wsWCf);
                        tiling->wsXBytes = 0U;
                        tiling->wsOutSlotFloats = wsOutSlotCf;
                        tiling->activeCores = usedAicCf * 2U;
                        tiling->coChunk = 1U;
                        tiling->aux0 = wSlotCf;
                        tiling->aux1 = 2U;
                        tiling->aux2 = 0U;
                        tiling->aux3 = 0U;
                        context->SetBlockDim(usedAicCf);
                        context->SetTilingKey(GET_TPL_TILING_KEY(CT2D_S1_DUAL, 0ULL));
                        return ge::GRAPH_SUCCESS;
                    }
                }

                const uint32_t wElemsAlignedS1 = (K2 * static_cast<uint32_t>(C_in) * static_cast<uint32_t>(C_out) + 255U) & ~255U;
                const uint32_t wRegionBytesS1 = wElemsAlignedS1 * 2U;
                const uint32_t smallTargetS1 = std::max<uint32_t>(1U, 8U / static_cast<uint32_t>(N));
                const uint32_t wPerBS1 = (totalMac <= 64000000ULL) ? std::min<uint32_t>(maxWPerBS1, smallTargetS1) : maxWPerBS1;
                const uint32_t usedAicS1 = static_cast<uint32_t>(N) * wPerBS1;
                const uint32_t maxSegRowsS1 = (static_cast<uint32_t>(H_out) + wPerBS1 - 1U) / wPerBS1;
                const uint32_t hNeedS1 = ClampSpan(maxSegRowsS1, maxPadT, maxReach, static_cast<uint32_t>(H_in));
                const uint32_t rawPPadS1 = (hNeedS1 * static_cast<uint32_t>(W_in) + 15U) & ~15U;
                const uint32_t l1ABaseS1 = ((wRegionBytesS1 + 511U) & ~511U) + 512U;
                const uint32_t xSlotBytesS1 = ((static_cast<uint32_t>(C_in) * rawPPadS1 * 2U) + 511U) & ~511U;
                const uint32_t kTotalS1 = K2 * static_cast<uint32_t>(C_in);
                uint32_t bKS1 = polyBK;
                uint32_t tileRowsS1 = 0U;
                const uint32_t fullBMS1 = ((maxSegRowsS1 * static_cast<uint32_t>(W_out)) + 15U) & ~15U;
                const uint32_t halfRowsMax = (maxSegRowsS1 + 1U) >> 1U;
                const uint32_t halfPMax = ((halfRowsMax * static_cast<uint32_t>(W_out)) + 15U) & ~15U;
                if (C_out == 16 && maxSegRowsS1 >= 12U && halfPMax <= 512U && halfPMax * 16U <= 16384U &&
                    ((((halfRowsMax + 1U) >> 1U) * static_cast<uint32_t>(W_out) + 15U) & ~15U) * 16U <= 8192U) {
                    tileRowsS1 = halfRowsMax;
                    bKS1 = 16U;
                    for (uint32_t bk = 128U; bk >= 16U; bk -= 16U) {
                        if (halfPMax * bk <= 16384U && bk * 16U <= 16384U && (kTotalS1 % bk) == 0U) {
                            bKS1 = bk;
                            break;
                        }
                    }
                    if (bKS1 == 16U) bKS1 = (halfPMax * 64U <= 16384U) ? 64U : ((halfPMax * 32U <= 16384U) ? 32U : 16U);
                } else if (C_out == 16 && fullBMS1 <= 1024U && fullBMS1 * 16U <= 16384U && halfPMax * 16U <= 8192U) {
                    tileRowsS1 = maxSegRowsS1;
                    bKS1 = 16U;
                    for (uint32_t bk = 128U; bk >= 16U; bk -= 16U) {
                        if (fullBMS1 * bk <= 16384U && bk * 16U <= 16384U && (kTotalS1 % bk) == 0U) {
                            bKS1 = bk;
                            break;
                        }
                    }
                    if (bKS1 == 16U) bKS1 = (fullBMS1 * 64U <= 16384U) ? 64U : ((fullBMS1 * 32U <= 16384U) ? 32U : 16U);
                } else {
                    const uint32_t twoTileRows = (maxSegRowsS1 + 1U) >> 1U;
                    const uint32_t twoTileBM = ((twoTileRows * static_cast<uint32_t>(W_out)) + 15U) & ~15U;
                    if (C_out > 16 && maxSegRowsS1 >= 4U && twoTileRows < maxSegRowsS1 &&
                        twoTileBM <= 512U && twoTileBM * static_cast<uint32_t>(C_out) <= 32768U &&
                        twoTileBM * polyBK <= 16384U && polyBK * static_cast<uint32_t>(C_out) <= 16384U &&
                        twoTileBM * 16U <= 8192U) {
                        tileRowsS1 = twoTileRows;
                        bKS1 = polyBK;
                        for (uint32_t bk = 128U; bk >= polyBK; bk -= 16U) {
                            if (twoTileBM * bk <= 16384U && bk * static_cast<uint32_t>(C_out) <= 16384U &&
                                ((kTotalS1 % bk) == 0U)) {
                                bKS1 = bk;
                                break;
                            }
                        }
                    }
                    for (uint32_t tr = maxSegRowsS1; tr >= 1U && tileRowsS1 == 0U; --tr) {
                        const uint32_t bMCand = ((tr * static_cast<uint32_t>(W_out)) + 15U) & ~15U;
                        const uint32_t aivPCheck = (C_out == 16)
                            ? ((((tr + 1U) >> 1U) * static_cast<uint32_t>(W_out) + 15U) & ~15U)
                            : bMCand;
                        const uint32_t minBK = (C_out == 16) ? ((kTotalS1 >= 48U && (kTotalS1 % 48U) == 0U) ? 48U : 32U) : polyBK;
                        if (bMCand <= 1024U && bMCand * static_cast<uint32_t>(C_out) <= 16384U &&
                            bMCand * minBK <= 16384U && minBK * static_cast<uint32_t>(C_out) <= 16384U &&
                            aivPCheck * 16U <= 8192U) {
                            tileRowsS1 = tr;
                            bKS1 = minBK;
                            for (uint32_t bk = 128U; bk >= minBK; bk -= 16U) {
                                if (bMCand * bk <= 16384U && bk * static_cast<uint32_t>(C_out) <= 16384U &&
                                    ((kTotalS1 % bk) == 0U)) {
                                    bKS1 = bk;
                                    break;
                                }
                            }
                            if (C_out == 16 && bKS1 == 16U) {
                                bKS1 = (bMCand * 64U <= 16384U) ? 64U : ((bMCand * 32U <= 16384U) ? 32U : 16U);
                            }
                            break;
                        }
                    }
                }
                if (usedAicS1 >= 1U && tileRowsS1 >= 1U && (rawPPadS1 <= 1024U) &&
                    (l1ABaseS1 + 2U * xSlotBytesS1 <= 524288U)) {
                    const bool localWS1 = (usedAicS1 <= 8U) && (wRegionBytesS1 <= 16384U);
                    const uint32_t n1S1 = static_cast<uint32_t>(C_out) >> 4U;
                    const uint32_t c1S1 = static_cast<uint32_t>(C_in) >> 4U;
                    const uint32_t wSlotElemsS1 = localWS1
                        ? (((wElemsAlignedS1 + 256U) + 255U) & ~255U)
                        : (((wElemsAlignedS1 + 256U * usedAicS1) + 255U) & ~255U);
                    const uint64_t wsWBytesS1 = localWS1
                        ? ((static_cast<uint64_t>(usedAicS1) * wSlotElemsS1 * 2ULL + 511ULL) & ~511ULL)
                        : ((static_cast<uint64_t>(wSlotElemsS1) * 2ULL + 511ULL) & ~511ULL);
                    const uint32_t maxTileBMS1 = ((tileRowsS1 * static_cast<uint32_t>(W_out)) + 15U) & ~15U;
                    const uint32_t wsOutSlotS1 = ((static_cast<uint32_t>(C_out) * maxTileBMS1) + 255U) & ~255U;
                    const uint64_t wsOutBytesS1 = static_cast<uint64_t>(usedAicS1) * 2ULL * wsOutSlotS1 * 2ULL;
                    uint32_t nSplitsWS1 = 1U;
                    if (!localWS1) {
                        const uint32_t candS[3] = {1U, 2U, 4U};
                        for (uint32_t idx = 0U; idx < 3U; ++idx) {
                            const uint32_t ns = candS[idx];
                            if (ns > n1S1 || (n1S1 % ns) != 0U) continue;
                            if ((((static_cast<uint32_t>(C_out) / ns) * K2) & 15U) != 0U) continue;
                            nSplitsWS1 = ns;
                            if (c1S1 * ns >= usedAicS1) break;
                        }
                    }
                    if (wsWBytesS1 + wsOutBytesS1 <= 64ULL * 1024ULL * 1024ULL) {
                        currentWorkspace[0] = static_cast<size_t>(wsWBytesS1 + wsOutBytesS1);
                        tiling->usedAic = usedAicS1;
                        tiling->numCoGroups = 1U;
                        tiling->numHStrips = wPerBS1 | (localWS1 ? 0x2000U : 0U);
                        tiling->maxCoSub = static_cast<uint32_t>(C_out);
                        tiling->ihStep = tileRowsS1;
                        tiling->bK = bKS1;
                        tiling->wsWBytes = static_cast<uint32_t>(wsWBytesS1);
                        tiling->wsXBytes = 0U;
                        tiling->wsOutSlotFloats = wsOutSlotS1;
                        tiling->activeCores = usedAicS1 * 2U;
                        tiling->coChunk = nSplitsWS1;
                        tiling->aux0 = wSlotElemsS1;
                        tiling->aux1 = 0U;
                        tiling->aux2 = 0U;
                        tiling->aux3 = 0U;
                        context->SetBlockDim(usedAicS1);
                        context->SetTilingKey(GET_TPL_TILING_KEY(CT2D_S1_DUAL, 0ULL));
                        return ge::GRAPH_SUCCESS;
                    }
                }
            }

            if (!isFp16 && (kH == 3) && (kW == 3) && (uStride == 2U) && (padding == 1) && (dilation == 1) &&
                (C_in >= 32) && ((C_in & 15) == 0) && (C_out >= 32) && ((C_out & 31) == 0) &&
                (W_in >= 32) && ((W_in & 31) == 0) &&
                (static_cast<uint64_t>(H_out) * static_cast<uint64_t>(W_out) <= 0xFFFFFFFFULL) &&
                (W_out == 2 * W_in || W_out == 2 * W_in - 1) &&
                (H_out == 2 * H_in || H_out == 2 * H_in - 1) &&
                (wsXBytes >= 262144ULL)) {
                const uint32_t coBlks32 = static_cast<uint32_t>(C_out) >> 5U;
                for (uint32_t cg = 1U; cg <= aicCount; ++cg) {
                    if ((aicCount % cg) != 0U || (coBlks32 % cg) != 0U) continue;
                    const uint32_t bNDw = static_cast<uint32_t>(C_out) / cg;
                    if (bNDw < 32U || bNDw > 128U || (bNDw & 31U) != 0U) continue;
                    const uint64_t wElemsDw = (9ULL * static_cast<uint64_t>(C_in) * bNDw + 255ULL) & ~255ULL;
                    const uint64_t wGrpBytesDw = wElemsDw * 4ULL;
                    if (wGrpBytesDw > 327680ULL) continue;

                    uint32_t workersPerCgDw = aicCount / cg;
                    if (cg == 1U && wGrpBytesDw <= 40960ULL && workersPerCgDw > 8U) {
                        workersPerCgDw = 8U;
                    }
                    if (workersPerCgDw >= static_cast<uint32_t>(N) && (workersPerCgDw % static_cast<uint32_t>(N)) != 0U &&
                        (static_cast<uint64_t>(N) * static_cast<uint64_t>(H_in) < static_cast<uint64_t>(workersPerCgDw) * 3ULL ||
                         (cg == 1U && wGrpBytesDw <= 40960ULL))) {
                        workersPerCgDw = (workersPerCgDw / static_cast<uint32_t>(N)) * static_cast<uint32_t>(N);
                    }
                    const bool perBatchDw =
                        ((workersPerCgDw % static_cast<uint32_t>(N)) == 0U) &&
                        (static_cast<uint32_t>(H_in) >= (workersPerCgDw / static_cast<uint32_t>(N)));
                    const bool flatBatchDw =
                        (!perBatchDw) &&
                        (static_cast<uint64_t>(N) * static_cast<uint64_t>(H_in) >= workersPerCgDw);
                    if (!perBatchDw && !flatBatchDw) continue;

                    const uint32_t maxRowsDw = flatBatchDw
                        ? static_cast<uint32_t>((static_cast<uint64_t>(N) * static_cast<uint64_t>(H_in) + workersPerCgDw - 1ULL) / workersPerCgDw)
                        : ((static_cast<uint32_t>(H_in) + (workersPerCgDw / static_cast<uint32_t>(N)) - 1U) / (workersPerCgDw / static_cast<uint32_t>(N)));

                    const uint32_t l1ABaseDw = static_cast<uint32_t>((wGrpBytesDw + 511ULL) & ~511ULL);
                    const uint32_t l1AFreeDw = 524288U - l1ABaseDw;
                    const uint32_t nFraDw = bNDw >> 4U;
                    const bool canK1 =
                        (static_cast<uint64_t>(W_in) * static_cast<uint64_t>(C_in) * 4ULL <= 32768ULL) &&
                        (static_cast<uint64_t>(C_in) * bNDw * 4ULL <= 32768ULL) &&
                        (((static_cast<uint32_t>(C_in) >> 3U) * nFraDw) <= 255U);
                    if (!canK1) continue;

                    uint32_t bestThDw = 0U;
                    uint32_t slotBytesDw = 0U;
                    for (uint32_t th = 2U; th <= maxRowsDw && th <= 8U; ++th) {
                        const uint32_t bMCand = th * static_cast<uint32_t>(W_in);
                        if (bMCand > 128U || (bMCand * bNDw > 8192U)) break;
                        if (static_cast<uint64_t>(bMCand) * static_cast<uint64_t>(C_in) * 4ULL > 32768ULL) break;
                        if (bMCand * 64U > 8192U || (bMCand + 1U) * 64U > 16896U) break;
                        if (16U * (2U * th) * (2U * static_cast<uint32_t>(W_in)) * 4U > 32768U) break;
                        const uint32_t sBytes = static_cast<uint32_t>(
                            ((static_cast<uint64_t>(th + 1U) * static_cast<uint64_t>(W_in) *
                              static_cast<uint64_t>(C_in) * 4ULL) + 511ULL) & ~511ULL);
                        if (2U * sBytes <= l1AFreeDw) {
                            bestThDw = th;
                            slotBytesDw = sBytes;
                        }
                    }
                    if (bestThDw < 2U) continue;

                    const uint32_t maxBMDw = bestThDw * static_cast<uint32_t>(W_in);
                    const uint32_t usedAicDw = cg * workersPerCgDw;
                    const uint32_t totalAivDw = usedAicDw * 2U;
                    const uint32_t c1InDw = static_cast<uint32_t>(C_in) >> 3U;
                    const bool pinL0BDw =
                        (9ULL * static_cast<uint64_t>(C_in) * bNDw * 4ULL <= 65536ULL) &&
                        ((9U * c1InDw * nFraDw) <= 255U);
                    const bool localWDw = (cg == 1U) && (usedAicDw <= 8U) && (wGrpBytesDw <= 40960ULL);
                    const uint32_t nSplitsWDw = localWDw
                        ? ((c1InDw < 2U && (bNDw % 32U) == 0U && (((bNDw / 2U) * 9U) & 7U) == 0U) ? 2U : 1U)
                        : (((bNDw % 64U) == 0U && cg * c1InDw * 4U <= totalAivDw && (((bNDw / 4U) * 9U) & 7U) == 0U)
                            ? 4U
                            : (((bNDw % 32U) == 0U && cg * c1InDw * 2U <= totalAivDw && (((bNDw / 2U) * 9U) & 7U) == 0U)
                                ? 2U
                                : 1U));
                    const uint64_t wsWBytesDw = localWDw
                        ? ((static_cast<uint64_t>(usedAicDw) * wGrpBytesDw + 511ULL) & ~511ULL)
                        : ((static_cast<uint64_t>(cg) * wGrpBytesDw + 511ULL) & ~511ULL);
                    uint64_t outSlotBytesDw = (24ULL * static_cast<uint64_t>(bNDw) * maxBMDw + 511ULL) & ~511ULL;
                    if ((outSlotBytesDw & 4095ULL) == 0ULL) outSlotBytesDw += 512ULL;
                    const uint64_t totalWsDw = wsWBytesDw + static_cast<uint64_t>(usedAicDw) * 2ULL * outSlotBytesDw;
                    if (totalWsDw <= 64ULL * 1024ULL * 1024ULL && (outSlotBytesDw >> 2U) <= 0xFFFFFFFFULL) {
                        currentWorkspace[0] = static_cast<size_t>(totalWsDw);
                        tiling->usedAic = usedAicDw;
                        tiling->numCoGroups = cg;
                        tiling->numHStrips = workersPerCgDw | (localWDw ? 0x2000U : 0U);
                        tiling->maxCoSub = bNDw;
                        tiling->ihStep = bestThDw;
                        tiling->bK = static_cast<uint32_t>(C_in);
                        tiling->wsWBytes = static_cast<uint32_t>(wsWBytesDw);
                        tiling->wsXBytes = 0U;
                        tiling->wsOutSlotFloats = static_cast<uint32_t>(outSlotBytesDw >> 2U);
                        tiling->activeCores = totalAivDw;
                        tiling->coChunk = nSplitsWDw;
                        tiling->aux0 = l1ABaseDw;
                        tiling->aux1 = slotBytesDw;
                        tiling->aux2 = pinL0BDw ? 2U : 0U;
                        tiling->aux3 = 0U;
                        context->SetBlockDim(usedAicDw);
                        context->SetTilingKey(GET_TPL_TILING_KEY(CT2D_DIRECT_ND, 1ULL));
                        return ge::GRAPH_SUCCESS;
                    }
                }
            }

            if ((!isFp16 || (C_in <= 64 && C_out <= 64)) &&
                (kH == 3) && (kW == 3) && (uStride == 2U) && (padding == 1) && (dilation == 1) &&
                (C_in >= 32) && ((C_in & 15) == 0) && (C_out >= 32) && ((C_out & 15) == 0) &&
                (W_in >= 32) && ((W_in & 31) == 0) &&
                (static_cast<uint64_t>(H_out) * static_cast<uint64_t>(W_out) <= 0xFFFFFFFFULL) &&
                (W_out == 2 * W_in || W_out == 2 * W_in - 1) &&
                (H_out == 2 * H_in || H_out == 2 * H_in - 1) &&
                (wsXBytes >= 262144ULL)) {
                const uint32_t coBlks16 = static_cast<uint32_t>(C_out) >> 4U;
                for (uint32_t cg = 1U; cg <= aicCount; ++cg) {
                    if ((aicCount % cg) != 0U || (coBlks16 % cg) != 0U) continue;
                    const uint32_t bN20 = static_cast<uint32_t>(C_out) / cg;
                    if (bN20 < 32U || bN20 > 128U || (bN20 & 15U) != 0U) continue;
                    const uint64_t wElems20 = (9ULL * static_cast<uint64_t>(C_in) * bN20 + 255ULL) & ~255ULL;
                    const uint64_t wGrpBytes20 = wElems20 * elemBytes;
                    if (wGrpBytes20 > 327680ULL) continue;
                    uint32_t workersPerCg20 = aicCount / cg;
                    if (cg == 1U &&
                        (totalMac <= 64000000ULL || (isFp16 && wGrpBytes20 <= 32768ULL && totalMac <= 80000000ULL)) &&
                        workersPerCg20 > 8U) {
                        workersPerCg20 = 8U;
                    }
                    if (workersPerCg20 >= static_cast<uint32_t>(N) && (workersPerCg20 % static_cast<uint32_t>(N)) != 0U &&
                        static_cast<uint64_t>(N) * static_cast<uint64_t>(H_in) < static_cast<uint64_t>(workersPerCg20) * 4ULL) {
                        workersPerCg20 = (workersPerCg20 / static_cast<uint32_t>(N)) * static_cast<uint32_t>(N);
                    }

                    const bool splitCh20 = (!isFp16) && ((bN20 & 31U) != 0U);
                    const uint32_t chGrp20 = splitCh20 ? 8U : 16U;
                    const uint32_t myGrp20 = ((bN20 / chGrp20) + 1U) >> 1U;

                    auto evalDirectNdCols = [&](uint32_t nColsCand, bool flatCand,
                                                uint32_t& outBestTh, bool& outSwap, uint32_t& outL1ABase) {
                        outBestTh = 0U;
                        outSwap = false;
                        outL1ABase = static_cast<uint32_t>((wGrpBytes20 + 511ULL) & ~511ULL);
                        const uint32_t tWCand = static_cast<uint32_t>(W_in) / nColsCand;
                        const uint32_t wPerSCand = flatCand ? 1U : (workersPerCg20 / (static_cast<uint32_t>(N) * nColsCand));
                        const uint32_t maxRowsCand = flatCand
                            ? static_cast<uint32_t>((static_cast<uint64_t>(N) * static_cast<uint64_t>(H_in) + workersPerCg20 - 1ULL) / workersPerCg20)
                            : ((static_cast<uint32_t>(H_in) + wPerSCand - 1U) / wPerSCand);
                        for (uint32_t trySwap = 0U; trySwap < 2U && outBestTh == 0U; ++trySwap) {
                            const uint64_t pinWBytes = (trySwap == 0U)
                                ? wGrpBytes20
                                : (((8ULL * static_cast<uint64_t>(C_in) * bN20 + 255ULL) & ~255ULL) * elemBytes);
                            if (pinWBytes > 327680ULL) continue;
                            const uint32_t l1BaseTry = static_cast<uint32_t>((pinWBytes + 511ULL) & ~511ULL);
                            const uint32_t l1SlotCapTry = (524288U - l1BaseTry) >> 1U;
                            for (uint32_t th = 1U; th <= maxRowsCand && th <= 8U; ++th) {
                                const uint32_t bMCand = th * tWCand;
                                if (bMCand > (isFp16 ? 256U : 128U) || (bMCand * bN20 > 8192U)) break;
                                const uint64_t slotNeedCand =
                                    static_cast<uint64_t>(th + 1U) * tWCand * static_cast<uint64_t>(C_in) * elemBytes;
                                if (slotNeedCand <= l1SlotCapTry &&
                                    (2U * chGrp20 * bMCand * elemBytes <= 16384U) &&
                                    (myGrp20 * 2U * chGrp20 * bMCand * elemBytes <= 65536U)) {
                                    outBestTh = th;
                                    outSwap = (trySwap != 0U);
                                    outL1ABase = l1BaseTry;
                                }
                            }
                        }
                    };

                    uint32_t numCols20 = 0U;
                    bool flatBatch20 = false;
                    uint32_t bestTh20 = 0U;
                    bool swapTap06_20 = false;
                    uint32_t l1ABase20 = static_cast<uint32_t>((wGrpBytes20 + 511ULL) & ~511ULL);

                    const bool canCol1PerB =
                        (workersPerCg20 % static_cast<uint32_t>(N)) == 0U &&
                        (W_in <= 128) && ((W_in & 15) == 0) &&
                        (static_cast<uint32_t>(H_in) >= (workersPerCg20 / static_cast<uint32_t>(N)));
                    const bool canCol1Flat =
                        (!canCol1PerB) && (W_in <= 128) && ((W_in & 15) == 0) &&
                        (static_cast<uint64_t>(N) * static_cast<uint64_t>(H_in) >= workersPerCg20);
                    const bool canCol2 =
                        (workersPerCg20 % (static_cast<uint32_t>(N) * 2U)) == 0U &&
                        ((W_in >> 1) >= 32) && (((W_in >> 1) & 15) == 0) &&
                        (static_cast<uint32_t>(H_in) >= (workersPerCg20 / (static_cast<uint32_t>(N) * 2U)));

                    if (canCol1PerB || canCol1Flat) {
                        uint32_t th1 = 0U, l1Base1 = 0U;
                        bool sw1 = false;
                        evalDirectNdCols(1U, canCol1Flat, th1, sw1, l1Base1);
                        if (th1 > 0U) {
                            numCols20 = 1U;
                            flatBatch20 = canCol1Flat;
                            bestTh20 = th1;
                            swapTap06_20 = sw1;
                            l1ABase20 = l1Base1;
                        }
                    }
                    if (canCol2 && bestTh20 == 0U) {
                        uint32_t th2 = 0U, l1Base2 = 0U;
                        bool sw2 = false;
                        evalDirectNdCols(2U, false, th2, sw2, l1Base2);
                        if (th2 > 0U) {
                            numCols20 = 2U;
                            flatBatch20 = false;
                            bestTh20 = th2;
                            swapTap06_20 = sw2;
                            l1ABase20 = l1Base2;
                        }
                    }
                    if (numCols20 == 0U || bestTh20 == 0U) continue;

                    const uint32_t tW20 = static_cast<uint32_t>(W_in) / numCols20;
                    const uint32_t wPerStrip20 = flatBatch20 ? 1U : (workersPerCg20 / (static_cast<uint32_t>(N) * numCols20));
                    const bool halfRowBal20 =
                        (!flatBatch20) && (numCols20 == 1U) && ((static_cast<uint32_t>(H_in) % wPerStrip20) != 0U) &&
                        ((W_in & 31) == 0) && ((W_in >> 1) >= 32);

                    const uint32_t maxBM20 = bestTh20 * tW20;
                    const uint32_t slotBytes20 =
                        static_cast<uint32_t>(((static_cast<uint64_t>(bestTh20 + 1U) * tW20 *
                                                static_cast<uint64_t>(C_in) * elemBytes) + 511ULL) & ~511ULL);
                    if (2U * slotBytes20 > (524288U - l1ABase20)) continue;

                    const uint32_t bK20 =
                        (isFp16 && ((C_in & 127) == 0) && (maxBM20 * 128U * elemBytes <= 32768U) && (128U * bN20 * elemBytes <= 32768U))
                            ? 128U
                            : ((((C_in & 63) == 0) && (maxBM20 * 64U * elemBytes <= 32768U) && (64U * bN20 * elemBytes <= 32768U))
                                ? 64U
                                : ((((C_in & 31) == 0) && (maxBM20 * 32U * elemBytes <= 32768U) && (32U * bN20 * elemBytes <= 32768U)) ? 32U : 16U));
                    const uint32_t usedAic20 = cg * workersPerCg20;
                    const uint32_t totalAiv20 = usedAic20 * 2U;
                    const uint32_t c1In20 = static_cast<uint32_t>(C_in) / c0Elems;
                    const bool localW20 = (cg == 1U) && (usedAic20 <= 8U) && (wGrpBytes20 <= 40960ULL);
                    const uint32_t nSplitsW20 = localW20
                        ? ((c1In20 < 2U && (bN20 % 32U) == 0U && (((bN20 / 2U) * 9U) & (c0Elems - 1U)) == 0U) ? 2U : 1U)
                        : (((bN20 % 64U) == 0U && cg * c1In20 * 4U <= totalAiv20 && (((bN20 / 4U) * 9U) & (c0Elems - 1U)) == 0U)
                            ? 4U
                            : (((bN20 % 32U) == 0U && cg * c1In20 * 2U <= totalAiv20 && (((bN20 / 2U) * 9U) & (c0Elems - 1U)) == 0U)
                                ? 2U
                                : 1U));
                    const uint64_t wsWBytes20 = localW20
                        ? ((static_cast<uint64_t>(usedAic20) * wGrpBytes20 + 511ULL) & ~511ULL)
                        : ((static_cast<uint64_t>(cg) * wGrpBytes20 + 511ULL) & ~511ULL);
                    uint32_t wsOutSlot20 = ((4U * bN20 * maxBM20) + 255U) & ~255U;
                    if (((wsOutSlot20 * elemBytes) & 4095U) == 0U) {
                        wsOutSlot20 += (512U / elemBytes);
                    }
                    const uint64_t totalWs20 =
                        wsWBytes20 + static_cast<uint64_t>(usedAic20) * 2ULL * static_cast<uint64_t>(wsOutSlot20) * elemBytes;
                    if (totalWs20 <= 64ULL * 1024ULL * 1024ULL) {
                        currentWorkspace[0] = static_cast<size_t>(totalWs20);
                        tiling->usedAic = usedAic20;
                        tiling->numCoGroups = cg;
                        tiling->numHStrips = workersPerCg20 | (localW20 ? 0x2000U : 0U);
                        tiling->maxCoSub = bN20;
                        tiling->ihStep = bestTh20;
                        tiling->bK = bK20;
                        tiling->wsWBytes = static_cast<uint32_t>(wsWBytes20);
                        tiling->wsXBytes = 0U;
                        tiling->wsOutSlotFloats = wsOutSlot20;
                        tiling->activeCores = totalAiv20;
                        tiling->coChunk = nSplitsW20;
                        tiling->aux0 = l1ABase20;
                        tiling->aux1 = slotBytes20;
                        tiling->aux2 = numCols20 | (swapTap06_20 ? 0x10000U : 0U) | (halfRowBal20 ? 0x20000U : 0U);
                        tiling->aux3 = 0U;
                        context->SetBlockDim(usedAic20);
                        context->SetTilingKey(GET_TPL_TILING_KEY(CT2D_DIRECT_ND, 0ULL));
                        return ge::GRAPH_SUCCESS;
                    }
                }
            }

            const uint32_t coBlocks16 = static_cast<uint32_t>(C_out) / 16U;
            uint32_t polyCoGroups = 0U;
            for (uint32_t pass = 0U; pass < 2U && polyCoGroups == 0U; ++pass) {
                for (uint32_t cg = 1U; cg <= aicCount; ++cg) {
                    if ((aicCount % cg) != 0U || (coBlocks16 % cg) != 0U) continue;
                    const uint32_t bNCand = static_cast<uint32_t>(C_out) / cg;
                    if (bNCand > 128U || 32U * bNCand * K2 > 40960U || 32U * bNCand * maxPhaseFHW > 36864U) continue;
                    if ((((static_cast<uint32_t>(C_out) - bNCand) * K2) / c0Elems) > 65535U) continue;

                    const uint64_t wElemsAligned =
                        (static_cast<uint64_t>(K2) * static_cast<uint64_t>(C_in) * bNCand + 255ULL) & ~255ULL;
                    const uint64_t wGrpBytes = wElemsAligned * elemBytes;
                    const bool pinWCand = (wGrpBytes <= 327680ULL);
                    if (pass == 0U && !pinWCand) continue;

                    const uint32_t l1ABaseCand = pinWCand ? static_cast<uint32_t>((wGrpBytes + 511ULL) & ~511ULL) : 0U;
                    const uint32_t l1ATotalBytes = pinWCand ? (524288U - l1ABaseCand) : 458752U;
                    const uint32_t minSpan = ClampSpan(1U, maxPadT, maxReach, static_cast<uint32_t>(H_in));
                    const uint64_t minL1ABytes =
                        static_cast<uint64_t>(C_in) * minSpan * static_cast<uint64_t>(W_in) * elemBytes;
                    if (((qW + 15U) & ~15U) <= 256U && minL1ABytes <= l1ATotalBytes) {
                        polyCoGroups = cg;
                        break;
                    }
                }
            }

            if (polyCoGroups == 1U) {
                const PinWCgEval ev1 = EvaluatePinWCg(
                    1U, aicCount, uStride, static_cast<uint32_t>(N), static_cast<uint32_t>(C_in),
                    static_cast<uint32_t>(H_in), static_cast<uint32_t>(W_in), static_cast<uint32_t>(C_out),
                    K2, qH, qW, elemBytes, c0Elems, polyBK, maxPadT, maxReach, maxPhaseFHW, wsXBytes);
                const PinWCgEval ev2 = EvaluatePinWCg(
                    2U, aicCount, uStride, static_cast<uint32_t>(N), static_cast<uint32_t>(C_in),
                    static_cast<uint32_t>(H_in), static_cast<uint32_t>(W_in), static_cast<uint32_t>(C_out),
                    K2, qH, qW, elemBytes, c0Elems, polyBK, maxPadT, maxReach, maxPhaseFHW, wsXBytes);
                if (ev1.valid && ev2.valid) {
                    const uint32_t passRows1 = (ev1.twoPassMode == 1U)
                        ? (static_cast<uint32_t>(N >> 1) * qH)
                        : (static_cast<uint32_t>(N) * qH);
                    const bool wAlignedOut = (static_cast<uint32_t>(W_out) == uStride * qW);
                    const bool unlockFullWin = (ev1.numWins > 1U && ev2.numWins == 1U);
                    const bool unlockBigBM = wAlignedOut && (ev1.maxTileBM < 192U && ev2.maxTileBM > ev1.maxTileBM);
                    const uint32_t chGrpCand = isFp16 ? 16U : 8U;
                    const bool unlockDblL0C = (!ev1.useDoubleL0C && ev2.useDoubleL0C && ev2.wsWBytes <= 393216ULL) &&
                                              (uStride == 2U) && (((ev2.bN / chGrpCand) & 1U) == 0U);
                    const bool betterSmallM = (ev2.bN >= 32U) && (passRows1 < 4U * ev1.activeWorkersPerCg && qW <= 32U && ev2.wsWBytes <= 65536ULL);
                    if (unlockFullWin || unlockBigBM || unlockDblL0C || betterSmallM) {
                        polyCoGroups = 2U;
                    }
                }
            }

            if (polyCoGroups > 0U) {
                const uint32_t workersPerCg = aicCount / polyCoGroups;
                const uint32_t totalRowsAllN = static_cast<uint32_t>(N) * qH;
                uint32_t maxWCapMain = workersPerCg;
                const uint64_t estWGrpMain =
                    (((static_cast<uint64_t>(K2) * static_cast<uint64_t>(C_in) * static_cast<uint64_t>(C_out) + 255ULL) & ~255ULL) * elemBytes);
                if (polyCoGroups == 1U && estWGrpMain <= 65536ULL && totalMac <= 64000000ULL) {
                    maxWCapMain = std::min<uint32_t>(workersPerCg, 8U);
                    if (maxWCapMain >= static_cast<uint32_t>(N) && (maxWCapMain % static_cast<uint32_t>(N)) != 0U) {
                        maxWCapMain = (maxWCapMain / static_cast<uint32_t>(N)) * static_cast<uint32_t>(N);
                    }
                } else if (polyCoGroups == 1U && elemBytes == 2U && uStride == 2U &&
                           static_cast<uint32_t>(N) >= 4U &&
                           (workersPerCg % static_cast<uint32_t>(N)) != 0U &&
                           (((workersPerCg / static_cast<uint32_t>(N)) * static_cast<uint32_t>(N)) * 5U >= 4U * workersPerCg)) {
                    maxWCapMain = (workersPerCg / static_cast<uint32_t>(N)) * static_cast<uint32_t>(N);
                }
                const uint32_t activeWorkersPerCg = std::min<uint32_t>(maxWCapMain, totalRowsAllN);
                const uint32_t polyUsedAic = polyCoGroups * activeWorkersPerCg;
                const uint32_t bN = static_cast<uint32_t>(C_out) / polyCoGroups;

                const uint64_t totalWElemsAligned =
                    (static_cast<uint64_t>(K2) * static_cast<uint64_t>(C_in) * bN + 255ULL) & ~255ULL;
                const uint64_t wGrpBytes = totalWElemsAligned * elemBytes;
                const bool pinW = (wGrpBytes <= 327680ULL);
                const uint32_t l1ABase0 = pinW ? static_cast<uint32_t>((wGrpBytes + 511ULL) & ~511ULL) : 0U;
                const uint32_t minSpanForL1 = ClampSpan(1U, maxPadT, maxReach, static_cast<uint32_t>(H_in));
                const uint64_t minL1ANeeded =
                    static_cast<uint64_t>(C_in) * minSpanForL1 * static_cast<uint64_t>(W_in) * elemBytes;
                const uint32_t l1ATotalBytes = pinW
                    ? (524288U - l1ABase0)
                    : ((minL1ANeeded <= 393216ULL) ? 393216U : 458752U);
                const uint32_t l1ADoubleSlotBytes = l1ATotalBytes >> 1U;
                const uint32_t C1_in = static_cast<uint32_t>(C_in) / c0Elems;
                const uint32_t c1Align = std::max<uint32_t>(1U, polyBK / c0Elems);

                uint32_t twoPassMode = 0U;
                uint32_t qhStep = 1U;
                uint32_t c1Win = C1_in;
                uint32_t halfRowField = 0U;
                uint32_t maxTileBM = 16U;
                uint32_t maxTileL1H = 1U;
                uint32_t numWinsHost = 1U;
                bool usedHalfRow = false;

                if (pinW) {
                    const PinWCgEval ev = EvaluatePinWCg(
                        polyCoGroups, aicCount, uStride, static_cast<uint32_t>(N), static_cast<uint32_t>(C_in),
                        static_cast<uint32_t>(H_in), static_cast<uint32_t>(W_in), static_cast<uint32_t>(C_out),
                        K2, qH, qW, elemBytes, c0Elems, polyBK, maxPadT, maxReach, maxPhaseFHW, wsXBytes);
                    twoPassMode = ev.twoPassMode;
                    qhStep = ev.qhStep;
                    c1Win = ev.c1Win;
                    maxTileBM = ev.maxTileBM;
                    maxTileL1H = ev.maxTileL1H;
                    numWinsHost = ev.numWins;
                    if (twoPassMode == 0U && numWinsHost == 1U && ev.doubleL1A &&
                        uStride == 2U && dilation == 1 && !isFp16 &&
                        bN >= 16U && bN <= 32U && ((bN & 15U) == 0U) &&
                        C1_in >= 8U && wsXBytes >= 786432ULL &&
                        (static_cast<uint64_t>(bN) * K2 <= 1024ULL) &&
                        (((static_cast<uint64_t>(H_out) * static_cast<uint64_t>(W_out)) >> 3U) <= 65535ULL) &&
                        (qW >= 32U) && ((qW & 31U) == 0U) && (static_cast<uint32_t>(W_out) == 2U * qW) &&
                        (activeWorkersPerCg % static_cast<uint32_t>(N)) == 0U) {
                        const uint32_t wPerB = activeWorkersPerCg / static_cast<uint32_t>(N);
                        const uint32_t maxRowsFull = (qH + wPerB - 1U) / wPerB;
                        if ((qH % wPerB) != 0U && qhStep == maxRowsFull) {
                            const uint32_t maxHr = (qH * 2U + wPerB - 1U) / wPerB;
                            const uint32_t bMHr = maxHr * (qW >> 1U);
                            const uint32_t maxSpanQh = (maxHr >> 1U) + 1U;
                            const uint32_t spanHr = ClampSpan(maxSpanQh, maxPadT, maxReach, static_cast<uint32_t>(H_in));
                            const uint64_t reqBytesHr = static_cast<uint64_t>(C_in) * spanHr * static_cast<uint64_t>(W_in) * 4ULL;
                            const uint32_t maxMidFloats = 8U * (maxHr >> 1U) * 2U * (2U * qW);
                            const uint32_t htStageFloats = 32U * qW;
                            const uint32_t planeBytesHr = static_cast<uint32_t>(H_out) * static_cast<uint32_t>(W_out) * 4U;
                            if ((maxHr < maxRowsFull * 2U) && (maxHr <= 15U) && (bMHr <= 256U) &&
                                (reqBytesHr <= l1ADoubleSlotBytes) && (bMHr * bN <= 16384U) &&
                                ((planeBytesHr & 31U) == 0U) && (maxMidFloats + htStageFloats <= 8192U)) {
                                qhStep = maxSpanQh;
                                halfRowField = maxHr | 0x8000U;
                                maxTileBM = bMHr;
                                maxTileL1H = spanHr;
                                usedHalfRow = true;
                            }
                        }
                    }
                } else {
                    const uint32_t maxWorkerRows = MaxWorkerRowsGcd(static_cast<uint32_t>(N), qH, activeWorkersPerCg);
                    const uint32_t maxStripRows = std::min<uint32_t>(qH, maxWorkerRows);
                    uint32_t bestDblL1 = 0U;
                    uint32_t bestSingle = 1U;
                    for (uint32_t qh = 1U; qh <= maxStripRows; ++qh) {
                        const uint32_t bMCand = ((qh * qW) + 15U) & ~15U;
                        if (bMCand > 256U) break;
                        const uint32_t span = ClampSpan(qh, maxPadT, maxReach, static_cast<uint32_t>(H_in));
                        const uint64_t reqL1ABytes =
                            static_cast<uint64_t>(C_in) * span * static_cast<uint64_t>(W_in) * elemBytes;
                        if (reqL1ABytes <= l1ATotalBytes) bestSingle = qh;
                        if (reqL1ABytes <= l1ADoubleSlotBytes) bestDblL1 = qh;
                    }
                    if (bestDblL1 < maxStripRows && bN == 128U && uStride == 2U && !isFp16 &&
                        (qW >= 32U) && ((qW & 31U) == 0U) && (static_cast<uint32_t>(W_out) == 2U * qW) &&
                        (activeWorkersPerCg % static_cast<uint32_t>(N)) == 0U &&
                        (polyUsedAic >= 8U) && ((static_cast<uint64_t>(polyCoGroups) * wGrpBytes) >= 524288ULL)) {
                        const uint32_t wPerB = activeWorkersPerCg / static_cast<uint32_t>(N);
                        if ((qH % wPerB) != 0U) {
                            const uint32_t maxHr = (qH * 2U + wPerB - 1U) / wPerB;
                            const uint32_t bMHr = maxHr * (qW >> 1U);
                            const uint32_t maxSpanQh = (maxHr >> 1U) + 1U;
                            const uint32_t spanHr = ClampSpan(maxSpanQh, maxPadT, maxReach, static_cast<uint32_t>(H_in));
                            const uint32_t perC1Bytes = spanHr * static_cast<uint32_t>(W_in) * 32U;
                            const uint32_t cw = ((l1ADoubleSlotBytes / perC1Bytes) / c1Align) * c1Align;
                            const uint32_t maxMidFloats = 8U * (maxHr >> 1U) * 2U * (2U * qW);
                            const uint32_t htStageFloats = 32U * qW;
                            const uint32_t planeBytesHr = static_cast<uint32_t>(H_out) * static_cast<uint32_t>(W_out) * 4U;
                            const uint32_t remHrBytes = (C1_in > cw) ? ((C1_in - cw) * perC1Bytes) : 0U;
                            const uint32_t nWinsHr = (cw >= C1_in) ? 1U : ((remHrBytes <= l1ADoubleSlotBytes) ? 2U : 3U);
                            const uint32_t minW0Hr = (C1_in > 2U * cw) ? (C1_in - 2U * cw) : c1Align;
                            const uint32_t w0Hr = (nWinsHr == 3U)
                                ? std::max<uint32_t>(2U * c1Align, ((minW0Hr + c1Align - 1U) / c1Align) * c1Align)
                                : (2U * c1Align);
                            const uint32_t remAfterW0Hr = (C1_in > w0Hr) ? (C1_in - w0Hr) : 0U;
                            const uint32_t halfAlHr = (remAfterW0Hr >> 1U) & ~(c1Align - 1U);
                            const uint32_t w1Hr = (halfAlHr >= c1Align && (remAfterW0Hr - halfAlHr) <= cw) ? halfAlHr : cw;
                            const uint32_t minWaveC1Hr = std::min<uint32_t>(w0Hr, std::min<uint32_t>(w1Hr, (remAfterW0Hr > w1Hr) ? (remAfterW0Hr - w1Hr) : 0U));
                            const bool canThreeWaveHr =
                                (C1_in >= 2U * c1Align) &&
                                ((static_cast<uint64_t>(polyCoGroups) * wGrpBytes + wsXBytes) > 4ULL * 1024ULL * 1024ULL) &&
                                (w0Hr >= 2U * c1Align) && (((w0Hr >> 1U) % c1Align) == 0U) &&
                                (polyCoGroups * minWaveC1Hr < polyUsedAic * 2U) &&
                                ((nWinsHr == 3U && (w0Hr + 2U * cw >= C1_in) && (w0Hr + cw + c1Align <= C1_in)) ||
                                 (nWinsHr == 2U && ((static_cast<uint64_t>(polyCoGroups) * wGrpBytes + wsXBytes) >= 6ULL * 1024ULL * 1024ULL) &&
                                  (w0Hr + 2U * cw >= C1_in) && (w0Hr + cw + c1Align <= C1_in)));
                            if (maxHr >= 1U && maxHr <= 15U && bMHr <= 216U &&
                                cw >= c1Align && cw * 3U >= C1_in &&
                                ((planeBytesHr & 31U) == 0U) &&
                                (maxMidFloats + htStageFloats <= 8192U) && canThreeWaveHr) {
                                qhStep = maxSpanQh;
                                halfRowField = maxHr | 0x8000U;
                                maxTileBM = bMHr;
                                c1Win = std::min<uint32_t>(C1_in, cw);
                                usedHalfRow = true;
                            }
                        }
                    }
                    if (!usedHalfRow) {
                        if (bestDblL1 == maxStripRows) {
                            qhStep = bestDblL1;
                        } else {
                            uint32_t qhTry = maxStripRows;
                            while (qhTry > 1U && (((qhTry * qW) + 15U) & ~15U) > 256U) --qhTry;
                            const uint32_t bMTry = ((qhTry * qW) + 15U) & ~15U;
                            const uint32_t spanTry = ClampSpan(qhTry, maxPadT, maxReach, static_cast<uint32_t>(H_in));
                            const uint32_t perC1Bytes = spanTry * static_cast<uint32_t>(W_in) * c0Elems * elemBytes;
                            const uint32_t cw = ((l1ADoubleSlotBytes / perC1Bytes) / c1Align) * c1Align;
                            if (qhTry == maxStripRows && maxWorkerRows == maxStripRows &&
                                cw >= c1Align && cw * 3U >= C1_in && (bMTry * bN <= 32768U)) {
                                qhStep = qhTry;
                                c1Win = std::min<uint32_t>(C1_in, cw);
                            } else if (bestDblL1 > 0U && (((bestDblL1 * qW) + 15U) & ~15U) >= 192U) {
                                qhStep = bestDblL1;
                            } else {
                                qhStep = bestSingle;
                                const uint32_t spanS = ClampSpan(qhStep, maxPadT, maxReach, static_cast<uint32_t>(H_in));
                                const uint64_t reqS = static_cast<uint64_t>(C_in) * spanS * static_cast<uint64_t>(W_in) * elemBytes;
                                if (reqS > l1ADoubleSlotBytes) {
                                    const uint32_t perC1S = spanS * static_cast<uint32_t>(W_in) * c0Elems * elemBytes;
                                    const uint32_t cwS = ((l1ADoubleSlotBytes / perC1S) / c1Align) * c1Align;
                                    if (cwS >= c1Align && cwS * 2U >= C1_in) {
                                        c1Win = cwS;
                                    } else if (bestDblL1 > 0U) {
                                        qhStep = bestDblL1;
                                    }
                                }
                            }
                        }
                        maxTileBM = ((qhStep * qW) + 15U) & ~15U;
                    }
                    maxTileL1H = ClampSpan(qhStep, maxPadT, maxReach, static_cast<uint32_t>(H_in));
                    const uint64_t remAfterWin0Bytes = (C1_in > c1Win)
                        ? (static_cast<uint64_t>(C1_in - c1Win) * maxTileL1H *
                           static_cast<uint64_t>(W_in) * c0Elems * elemBytes)
                        : 0ULL;
                    numWinsHost = (c1Win >= C1_in) ? 1U : ((remAfterWin0Bytes <= l1ADoubleSlotBytes) ? 2U : 3U);
                }

                const uint64_t wsWBytes = (static_cast<uint64_t>(polyCoGroups) * totalWElemsAligned * elemBytes + 511ULL) & ~511ULL;
                const uint32_t myCg8CntHost = bN >> 4U;
                const uint32_t myFp16GrpHost = ((bN >> 4U) + 1U) >> 1U;
                const uint32_t evenBufReq = isFp16 ? (myFp16GrpHost * 32U * maxTileBM) : (myCg8CntHost * 16U * maxTileBM);
                const uint64_t planeBytes64 = static_cast<uint64_t>(H_out) * static_cast<uint64_t>(W_out) * elemBytes;
                const uint32_t planeBytes = static_cast<uint32_t>(planeBytes64);
                const uint32_t maxWinC1Host = (numWinsHost == 2U && (C1_in - c1Win) > c1Win) ? (C1_in - c1Win) : c1Win;
                const uint64_t winL1ABytesHost =
                    static_cast<uint64_t>(maxWinC1Host) * maxTileL1H * static_cast<uint64_t>(W_in) * c0Elems * elemBytes;
                const bool doubleL1AHost = (winL1ABytesHost <= l1ADoubleSlotBytes);
                const bool canEarlyS3 =
                    doubleL1AHost && (uStride == 2U) &&
                    ((myCg8CntHost >= 4U) || (myCg8CntHost >= 2U && pinW && (wsXBytes >= 262144ULL || isFp16))) &&
                    (!usedHalfRow || ((static_cast<uint32_t>(W_out) == 2U * qW) && ((planeBytes & 31U) == 0U))) &&
                    (evenBufReq <= (isFp16 ? 40960U : 27648U));
                const bool canPackSpatialRing =
                    isFp16 && pinW && canEarlyS3 && !usedHalfRow &&
                    (numWinsHost <= 2U) &&
                    (((static_cast<uint32_t>(W_in) * elemBytes) & 31U) == 0U) &&
                    (maxTileL1H * static_cast<uint32_t>(W_in) <= 384U) &&
                    (qhStep >= 2U) &&
                    (static_cast<uint64_t>(C_in) * bN * K2 >= 8192ULL) &&
                    (wsXBytes >= 524288ULL) &&
                    ((planeBytes64 >> 5U) <= 65535ULL);

                bool usePolyStreamWeight = false;
                if (!isFp16 && !pinW && !usedHalfRow && !canPackSpatialRing &&
                    (twoPassMode == 0U) && (uStride == 2U) && (dilation == 1) &&
                    (kH == 4) && (kW == 4) && (padding == 1) && (outputPadding == 0) &&
                    (static_cast<uint32_t>(W_in) == qW) &&
                    (static_cast<uint32_t>(W_out) == 2U * qW) &&
                    ((static_cast<uint32_t>(W_out) & 7U) == 0U) &&
                    (((static_cast<uint64_t>(H_out) * static_cast<uint64_t>(W_out)) >> 3U) <= 65535ULL) &&
                    (bN >= 32U) && (bN <= 64U) && ((bN & 15U) == 0U) &&
                    (static_cast<uint32_t>(C_out) % bN == 0U) &&
                    (static_cast<uint64_t>(bN) * K2 <= 1024ULL)) {
                    const uint32_t maxRowStreamWeight = std::min<uint32_t>(
                        qH, MaxWorkerRowsGcd(static_cast<uint32_t>(N), qH, activeWorkersPerCg));
                    uint32_t bestQhStreamWeight = 0U;
                    const uint32_t maxSwBM = (bN == 32U) ? 224U : 192U;
                    for (uint32_t qh = 1U; qh <= maxRowStreamWeight; ++qh) {
                        const uint32_t bMCand = ((qh * qW) + 15U) & ~15U;
                        const uint32_t pairBMCand = (qh * (qW + 1U) + 15U) & ~15U;
                        if (bMCand > maxSwBM || (bMCand * bN > 16384U) || (32U * qh * qW > 8192U)) break;
                        if (pairBMCand * (2U * bN) > 16384U || pairBMCand * polyBK > 8192U || 2U * bN * polyBK > 8192U) break;
                        const uint32_t span = ClampSpan(qh, maxPadT, maxReach, static_cast<uint32_t>(H_in));
                        if (static_cast<uint64_t>(C_in) * span * static_cast<uint64_t>(W_in) * 4ULL <= 393216ULL) {
                            bestQhStreamWeight = qh;
                        }
                    }
                    if (bestQhStreamWeight >= 1U) {
                        usePolyStreamWeight = true;
                        qhStep = bestQhStreamWeight;
                        maxTileBM = (bestQhStreamWeight * (qW + 1U) + 15U) & ~15U;
                        maxTileL1H = ClampSpan(bestQhStreamWeight, maxPadT, maxReach, static_cast<uint32_t>(H_in));
                        c1Win = C1_in;
                        numWinsHost = 1U;
                    }
                }

                const bool useEarlyS3 = canEarlyS3 && (pinW || isFp16 || usedHalfRow || wsWBytes >= 4ULL * 1024ULL * 1024ULL);
                const bool unsupportedFp16NoEarlyS3 = isFp16 && (uStride == 2U) && !canPackSpatialRing && !useEarlyS3;
                const bool localPerAicW = canPackSpatialRing && (wGrpBytes <= 65536ULL && polyUsedAic <= 8U);
                const uint64_t effWsWBytes = localPerAicW
                    ? ((static_cast<uint64_t>(polyUsedAic) * totalWElemsAligned * elemBytes + 511ULL) & ~511ULL)
                    : wsWBytes;
                const uint64_t wsXSlotBytes =
                    (static_cast<uint64_t>(C_in) * maxTileL1H * static_cast<uint64_t>(W_in) * elemBytes + 511ULL) & ~511ULL;
                const uint32_t wsXSlotElems = static_cast<uint32_t>(wsXSlotBytes / elemBytes);
                const uint64_t effWsXBytes = canPackSpatialRing
                    ? (static_cast<uint64_t>(polyUsedAic) * 2ULL * wsXSlotBytes)
                    : wsXBytes;
                const uint32_t wsOutSlotFloats = ((numPhases * bN * maxTileBM) + 255U) & ~255U;
                const uint64_t wsOutBytes =
                    static_cast<uint64_t>(polyUsedAic) * 2ULL * static_cast<uint64_t>(wsOutSlotFloats) * elemBytes;
                const uint64_t totalWsBytes = effWsWBytes + effWsXBytes + wsOutBytes;

                if (!unsupportedFp16NoEarlyS3 &&
                    totalWsBytes <= 96ULL * 1024ULL * 1024ULL &&
                    effWsWBytes <= 0xFFFFFFFFULL &&
                    effWsXBytes <= 0xFFFFFFFFULL) {
                    currentWorkspace[0] = static_cast<size_t>(totalWsBytes);

                    const uint32_t HW = static_cast<uint32_t>(H_in * W_in);
                    const uint32_t totalAiv = polyUsedAic * 2U;

                    uint32_t c1Split = 0U;
                    bool threeWaveStage1 = false;
                    const bool wantMultiWave =
                        (!canPackSpatialRing) && (!usePolyStreamWeight) && (twoPassMode == 0U) &&
                        (((!pinW && (wsWBytes + wsXBytes > 4ULL * 1024ULL * 1024ULL)) ||
                          (pinW && (c1Win < C1_in || (wsXBytes >= 4ULL * 1024ULL * 1024ULL)))) &&
                         (C1_in >= 2U * c1Align));
                    if (wantMultiWave) {
                        if (numWinsHost == 3U) {
                            const uint32_t minW0 = (C1_in > 2U * c1Win) ? (C1_in - 2U * c1Win) : c1Align;
                            const uint32_t minFloorW0 = usedHalfRow ? (2U * c1Align) : (3U * c1Align);
                            const uint32_t w0Try =
                                std::max<uint32_t>(minFloorW0, ((minW0 + c1Align - 1U) / c1Align) * c1Align);
                            if (w0Try >= c1Align && (w0Try + 2U * c1Win) >= C1_in &&
                                (w0Try + c1Win + c1Align) <= C1_in) {
                                c1Split = w0Try;
                                threeWaveStage1 = true;
                            } else {
                                c1Split = c1Win;
                            }
                        } else if (!pinW && numWinsHost == 2U &&
                                   (wsWBytes + wsXBytes >= 6ULL * 1024ULL * 1024ULL) &&
                                   (2U * c1Align + 2U * c1Win >= C1_in) &&
                                   (2U * c1Align + c1Win + c1Align <= C1_in)) {
                            c1Split = 2U * c1Align;
                            threeWaveStage1 = true;
                        } else if (c1Win < C1_in) {
                            c1Split = c1Win;
                        } else {
                            c1Split = ((C1_in >> 1U) / c1Align) * c1Align;
                        }
                        if (c1Split == 0U || c1Split >= C1_in) {
                            c1Split = 0U;
                            threeWaveStage1 = false;
                        }
                    }
                    const bool multiWaveStage1 = (c1Split > 0U);

                    uint32_t waveC1Min = C1_in;
                    if (threeWaveStage1) {
                        const uint32_t remAfterW0 = C1_in - c1Split;
                        const uint32_t halfAligned = (remAfterW0 >> 1U) & ~(c1Align - 1U);
                        const uint32_t w1C1 =
                            (halfAligned >= c1Align && (remAfterW0 - halfAligned) <= c1Win) ? halfAligned : c1Win;
                        waveC1Min = std::min<uint32_t>(c1Split, std::min<uint32_t>(w1C1, remAfterW0 - w1C1));
                    } else if (multiWaveStage1) {
                        waveC1Min = std::min<uint32_t>(c1Split, C1_in - c1Split);
                    }

                    uint32_t nSplitsW = 1U;
                    if (usePolyStreamWeight) {
                        nSplitsW = 1U;
                    } else if (localPerAicW) {
                        nSplitsW = (C1_in == 1U && bN >= 32U) ? 2U : 1U;
                    } else if (bN >= 128U && totalAiv >= 16U && wsWBytes >= 524288ULL &&
                               (polyCoGroups * waveC1Min) < totalAiv) {
                        nSplitsW = 2U;
                    } else if (canPackSpatialRing && totalAiv >= 8U && wsWBytes >= 16384ULL) {
                        const uint32_t n1PerCg = bN / 16U;
                        const uint32_t candSplits[3] = {1U, 2U, 4U};
                        for (uint32_t idx = 0U; idx < 3U; ++idx) {
                            const uint32_t ns = candSplits[idx];
                            if (ns > n1PerCg || (n1PerCg % ns) != 0U) continue;
                            if ((bN / ns) < 16U) break;
                            nSplitsW = ns;
                            if (polyCoGroups * waveC1Min * ns >= ((totalAiv * 3U) >> 2U)) break;
                        }
                    } else if (totalAiv >= 8U && wsWBytes >= 16384ULL && polyCoGroups * waveC1Min < (totalAiv >> 1U)) {
                        const uint32_t n1PerCg = bN / 16U;
                        const uint32_t candSplits[3] = {1U, 2U, 4U};
                        for (uint32_t idx = 0U; idx < 3U; ++idx) {
                            const uint32_t ns = candSplits[idx];
                            if (ns > n1PerCg || (n1PerCg % ns) != 0U) continue;
                            if ((bN / ns) < 32U && !((bN / ns) >= 16U && K2 >= 16U && wsWBytes >= 131072ULL)) break;
                            nSplitsW = ns;
                            if (polyCoGroups * waveC1Min * ns >= ((K2 >= 16U && wsWBytes >= 131072ULL) ? ((totalAiv * 2U) / 5U) : (totalAiv >> 2U))) {
                                break;
                            }
                        }
                    }
                    while (nSplitsW > 1U && (((bN / nSplitsW) * K2) & 15U) != 0U) nSplitsW >>= 1U;

                    const uint32_t totalWUnitsWave0 = polyCoGroups * waveC1Min * nSplitsW;
                    const bool disjointSmallW = (!canPackSpatialRing) && (!multiWaveStage1) && (totalAiv >= 16U) &&
                        ((totalWUnitsWave0 <= 8U) || ((twoPassMode <= 1U) && (K2 >= 16U || twoPassMode == 1U) && totalWUnitsWave0 * 5U <= 2U * totalAiv));
                    const uint32_t xAivTarget0 = disjointSmallW ? (totalAiv - totalWUnitsWave0) : totalAiv;
                    const uint32_t wave0BatchCnt = (twoPassMode == 1U) ? static_cast<uint32_t>(N >> 1) : static_cast<uint32_t>(N);
                    const uint32_t pixStep0 = ChoosePixStepHost(HW, wave0BatchCnt, waveC1Min, xAivTarget0);
                    const uint32_t pixChunks0 = (HW + pixStep0 - 1U) / pixStep0;
                    uint32_t pixStep1 = pixStep0;
                    uint32_t pixChunks1 = pixChunks0;
                    if (twoPassMode == 1U) {
                        pixStep1 = ChoosePixStepHost(HW, wave0BatchCnt, C1_in, totalAiv);
                        pixChunks1 = (HW + pixStep1 - 1U) / pixStep1;
                    }

                    const bool equalPhaseFHW = (splitHk[0] == splitHk[1]) && (splitWk[0] == splitWk[1]);
                    const uint32_t earlyOrd = (pinW && (!multiWaveStage1 || equalPhaseFHW)) ? 1U : 2U;

                    const bool useSplitRowFast =
                        !usePolyStreamWeight && !pinW && useEarlyS3 && !isFp16 && usedHalfRow && threeWaveStage1 &&
                        (numPhases == 4U) && (bN == 128U) && (maxTileBM <= 224U) && (nSplitsW == 2U) &&
                        (c1Split >= 2U * c1Align) && (((c1Split >> 1U) % c1Align) == 0U);
                    const bool usePolyPinned =
                        !isFp16 && pinW && !canPackSpatialRing && !usePolyStreamWeight && !useSplitRowFast &&
                        (twoPassMode == 0U) && (uStride == 2U) && (dilation == 1) && (numWinsHost == 1U) &&
                        (C1_in >= 8U) && (wsXBytes >= 786432ULL) &&
                        (bN >= 16U) && (bN <= 32U) && ((bN & 15U) == 0U) &&
                        (static_cast<uint32_t>(W_out) == 2U * qW) && (qW >= 32U) && ((qW & 15U) == 0U) &&
                        (qW <= 256U) && (maxTileBM <= 256U) && (maxTileBM * bN <= 16384U) &&
                        (static_cast<uint64_t>(bN) * K2 <= 1024ULL) &&
                        (((static_cast<uint64_t>(H_out) * static_cast<uint64_t>(W_out)) >> 3U) <= 65535ULL) &&
                        (static_cast<uint64_t>(C_in) * maxTileL1H * static_cast<uint64_t>(W_in) * 4ULL <=
                         static_cast<uint64_t>(l1ATotalBytes));

                    tiling->usedAic = polyUsedAic;
                    tiling->numCoGroups = polyCoGroups;
                    tiling->numHStrips = (activeWorkersPerCg & 0xFFU) |
                                         ((twoPassMode & 0xFU) << 8U) |
                                         (localPerAicW ? 0x2000U : 0U);
                    tiling->maxCoSub = bN;
                    tiling->ihStep = (halfRowField != 0U) ? halfRowField : qhStep;
                    tiling->bK = polyBK;
                    tiling->wsWBytes = static_cast<uint32_t>(effWsWBytes);
                    tiling->wsXBytes = static_cast<uint32_t>(effWsXBytes);
                    tiling->wsOutSlotFloats = wsOutSlotFloats;
                    tiling->activeCores = totalAiv;
                    tiling->evenCoreOnly = c1Split | (threeWaveStage1 ? 0x8000U : 0U);
                    tiling->coChunk = nSplitsW;
                    tiling->numCoBlocks = c1Win;
                    tiling->aux0 = (l1ABase0 & 0x1FFFFFFFU) |
                                   (disjointSmallW ? 0x80000000U : 0U) |
                                   ((useEarlyS3 ? (earlyOrd & 3U) : 0U) << 29U);
                    tiling->aux1 = l1ATotalBytes;
                    tiling->aux2 = canPackSpatialRing
                        ? wsXSlotElems
                        : ((pixStep0 & 0xFFFFU) | ((pixStep1 & 0xFFFFU) << 16U));
                    tiling->aux3 = (pixChunks0 & 0xFFFFU) | ((pixChunks1 & 0xFFFFU) << 16U);

                    context->SetBlockDim(polyUsedAic);
                    uint64_t family = CT2D_POLYPHASE;
                    uint64_t layout = (uStride == 1U)
                        ? CT2D_SINGLE_LATTICE
                        : (useEarlyS3 ? CT2D_PHASE_PAIR_FLUSH : CT2D_FOUR_LATTICES);
                    if (usePolyPinned) {
                        family = CT2D_POLY_PINNED;
                        layout = 0ULL;
                    } else if (usePolyStreamWeight || useSplitRowFast) {
                        family = CT2D_STREAM_WEIGHTS;
                        layout = useSplitRowFast ? 1ULL : 0ULL;
                    } else if (canPackSpatialRing) {
                        family = CT2D_SPATIAL_RING;
                        layout = 0ULL;
                    }
                    context->SetTilingKey(GET_TPL_TILING_KEY(family, layout));
                    return ge::GRAPH_SUCCESS;
                }
            }
        }
    }

    currentWorkspace[0] = 0ULL;
    const uint32_t maxPhaseLen = (static_cast<uint32_t>(W_out) + uStride - 1U) / uStride;
    const uint32_t phaseStride = ((maxPhaseLen + 7U) / 8U) * 8U;
    const uint32_t totalAccSlots = phaseStride * uStride;
    uint32_t coChunk = (totalAccSlots > 0U) ? (12288U / totalAccSlots) : 1U;
    if (coChunk > static_cast<uint32_t>(C_out)) coChunk = static_cast<uint32_t>(C_out);
    if (coChunk > 32U) coChunk = 32U;
    const uint32_t maxCoByW = 4096U / K2;
    if (coChunk > maxCoByW) coChunk = maxCoByW;
    if (coChunk == 0U) coChunk = 1U;

    const uint64_t nh = static_cast<uint64_t>(N) * static_cast<uint64_t>(H_out);
    while (coChunk > 1U && nh * ((static_cast<uint64_t>(C_out) + coChunk - 1ULL) / coChunk) < static_cast<uint64_t>(aivCount)) {
        coChunk = (coChunk + 1U) / 2U;
    }
    const uint32_t numCoBlocks = static_cast<uint32_t>((static_cast<uint64_t>(C_out) + coChunk - 1ULL) / coChunk);
    const uint64_t totalUnits = nh * static_cast<uint64_t>(numCoBlocks);
    uint32_t activeCores = static_cast<uint32_t>(std::min<uint64_t>(totalUnits, aivCount));
    if (activeCores == 0U) activeCores = 1U;

    tiling->activeCores = activeCores;
    tiling->evenCoreOnly = 0U;
    tiling->coChunk = coChunk;
    tiling->numCoBlocks = numCoBlocks;

    context->SetBlockDim(activeCores);
    context->SetTilingKey(GET_TPL_TILING_KEY(CT2D_VECTOR_GENERAL, 0ULL));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForConvTranspose2D([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ConvTranspose2DCompileInfo {};

IMPL_OP_OPTILING(ConvTranspose2D).Tiling(ConvTranspose2DTilingFunc).TilingParse<ConvTranspose2DCompileInfo>(TilingParseForConvTranspose2D);

}
