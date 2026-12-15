#include <algorithm>
#include <cmath>
#include <limits>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/multi_add_rms_norm_dynamic_quant_tiling_data.h"
#include "../op_kernel/multi_add_rms_norm_dynamic_quant_tiling_key.h"
namespace optiling {
static ge::graphStatus Tiling(gert::TilingContext* context)
{
    const auto* shape = context->GetInputShape(0);
    const auto* desc = context->GetInputDesc(0);
    if (shape == nullptr || desc == nullptr || shape->GetStorageShape().GetDimNum() != 2)
        return ge::GRAPH_FAILED;
    const auto& dimensions = shape->GetStorageShape();
    const int64_t rows = dimensions.GetDim(0);
    const int64_t hidden = dimensions.GetDim(1);
    const auto dtype = desc->GetDataType();
    if (rows <= 0 || rows > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) ||
        hidden <= 0 || hidden > 16384 ||
        hidden > std::numeric_limits<int64_t>::max() / std::max<int64_t>(rows, 1) ||
        (dtype != ge::DT_FLOAT16 && dtype != ge::DT_BF16)) return ge::GRAPH_FAILED;
    uint32_t optionalMask = 0;
    // IR indices remain stable when optional inputs are absent.
    for (size_t i = 1; i < 9; ++i) {
        const auto* item = context->GetOptionalInputShape(i);
        const auto* itemDesc = context->GetOptionalInputDesc(i);
        if (item == nullptr || itemDesc == nullptr) {
            if (i <= 4) continue;
            return ge::GRAPH_FAILED;
        }
        const auto& dims = item->GetStorageShape();
        if (itemDesc->GetDataType() != dtype ||
            (i < 6 && (dims.GetDimNum() != 2 || dims.GetDim(0) != rows || dims.GetDim(1) != hidden)) ||
            (i >= 6 && (dims.GetDimNum() != 1 || dims.GetDim(0) != hidden))) return ge::GRAPH_FAILED;
        if (i <= 4) optionalMask |= 1U << (i - 1);
    }
    float epsilon = 1.0e-6f;
    if (context->GetAttrs() != nullptr) {
        const auto* value = context->GetAttrs()->GetAttrPointer<float>(0);
        if (value != nullptr) epsilon = *value;
    }
    if (!std::isfinite(epsilon) || epsilon < 0.0f || context->GetPlatformInfo() == nullptr)
        return ge::GRAPH_FAILED;
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const uint64_t cores = platform.GetCoreNumAiv();
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
#ifdef __MULTIADDRMSNORMDYNAMICQUANT_TILING_KEY_H__
    uint64_t l2Bytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, l2Bytes);
#endif
    if (cores == 0 || ubBytes < 8192) return ge::GRAPH_FAILED;
    // Raw kernel layouts reserve top 64B at offset 196544 within a 192 KiB UB window.
    ubBytes = std::min<uint64_t>(ubBytes, 196608ULL);
    const uint64_t initBlocks = std::min<uint64_t>(cores, std::max<int64_t>(rows, 1));
    uint64_t blocks = initBlocks;
    const uint64_t alignedHidden = (static_cast<uint64_t>(hidden) + 63) / 64 * 64;
    // Shared 1-copy FP32 weights (12 B/alignedHidden), 20 B/batchElem (inQ2, outQ2, sum/work/aux),
    // and 8 KiB reserve for reductions, stats, scales and scratch.
    const uint64_t shortStride = (static_cast<uint64_t>(hidden) + 15) / 16 * 16;
    uint32_t batchRows = 0;
    const uint64_t minimumRows = dtype == ge::DT_FLOAT16 && hidden <= 128 ? 8 : 4;
    const uint64_t shortReserve = alignedHidden * 12 + 8192;
    if (hidden <= 1024 && static_cast<uint64_t>(rows) >= cores * minimumRows && ubBytes > shortReserve) {
        const uint64_t elements = std::min<uint64_t>(8192, (ubBytes - shortReserve) / 20 / 64 * 64);
        const uint64_t availableRows = std::min<uint64_t>(32,
            std::min<uint64_t>(elements / shortStride, static_cast<uint64_t>(rows) / blocks));
        if (availableRows >= 4) {
            batchRows = 4;
            while (batchRows * 2 <= availableRows) batchRows *= 2;
            const uint64_t worstRows = (static_cast<uint64_t>(rows) + blocks - 1) / blocks;
            const uint64_t doubled = static_cast<uint64_t>(batchRows) * 2;
            if (worstRows > batchRows) {
                if (((hidden % 16) == 0 || hidden > 512) && worstRows <= 32 &&
                    worstRows * shortStride <= elements) {
                    batchRows = static_cast<uint32_t>(worstRows);
                } else if (worstRows <= doubled && doubled <= 32 &&
                           doubled * shortStride <= elements) {
                    batchRows = static_cast<uint32_t>(doubled);
                    blocks = (static_cast<uint64_t>(rows) + batchRows - 1) / batchRows;
                }
            }
        }
    }
    const uint64_t capacity = std::min<uint64_t>(8192, (ubBytes - 4096) / 20 / 64 * 64);
    uint64_t tileCapacity = capacity;
    bool cacheRow = false;
    const uint64_t rowBytes = alignedHidden * sizeof(float);
    if (alignedHidden > capacity && ubBytes > rowBytes + 4096) {
        const uint64_t cachedCapacity = std::min<uint64_t>(8192,
            (ubBytes - rowBytes - 4096) / 14 / 256 * 256);
        if (cachedCapacity >= 256) {
            tileCapacity = cachedCapacity;
            cacheRow = true;
        }
    }
    auto* data = context->GetTilingData<MultiAddRmsNormDynamicQuantTilingData>();
    if (data == nullptr || capacity == 0) return ge::GRAPH_FAILED;
    data->rows = static_cast<uint32_t>(rows);
    data->hidden = static_cast<uint32_t>(hidden);
    data->rowsPerCore = static_cast<uint32_t>((rows + blocks - 1) / blocks);
    data->tileLength = static_cast<uint32_t>(std::min(alignedHidden, tileCapacity));
    if (batchRows != 0) data->tileLength = static_cast<uint32_t>((batchRows * shortStride + 63) / 64 * 64);
#ifdef __MULTIADDRMSNORMDYNAMICQUANT_TILING_KEY_H__
    data->meta = 0U;
    data->usedCores = static_cast<uint32_t>(std::min<uint64_t>(blocks, 255ULL));
#endif
    data->optionalMask = optionalMask;
    data->cacheWeights = (batchRows == 0 && !cacheRow && alignedHidden <= capacity && data->rowsPerCore > 1 &&
                          alignedHidden * 26 + 4096 <= ubBytes) ? 1U : 0U;
    data->cacheRow = cacheRow ? 1U : 0U;
    data->epsilon = epsilon;
    data->invHidden = 1.0f / static_cast<float>(hidden);
    data->hiddenFloat = static_cast<float>(hidden);
    data->batchRows = batchRows;
#ifdef __MULTIADDRMSNORMDYNAMICQUANT_TILING_KEY_H__
    data->l2BytesMB = static_cast<uint32_t>(std::min<uint64_t>(l2Bytes >> 20, 255ULL));
#endif
    auto* workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) return ge::GRAPH_FAILED;
    workspace[0] = 0;
    context->GetRawTilingData()->SetDataSize(sizeof(*data));
    context->SetBlockDim(blocks);

    const uint32_t fixedInputs = 2U + static_cast<uint32_t>(__builtin_popcount(optionalMask));
    const uint64_t minLaunch8 = std::min<uint64_t>(cores, 8ULL);
    const uint64_t singleDieCores = std::min<uint64_t>(cores, 24ULL);
    const uint64_t approxBytes = static_cast<uint64_t>(rows) * static_cast<uint64_t>(hidden) *
                                 (2ULL * static_cast<uint64_t>(fixedInputs) + 6ULL);

    // Key 0: General 1L P1 single-core sniper for H==1, rows<=16 (all optionalMask 0..15, all epsilon>=0).
    if (rows > 0 && hidden == 1 && rows <= 16) {
        data->rowsPerCore = static_cast<uint32_t>(rows);
        data->tileLength = 64U;
        data->cacheWeights = 0U;
        data->cacheRow = 0U;
        data->batchRows = 0U;
#ifdef __MULTIADDRMSNORMDYNAMICQUANT_TILING_KEY_H__
        data->usedCores = static_cast<uint32_t>(minLaunch8);
#endif
        context->SetBlockDim(minLaunch8);
        context->SetTilingKey(GET_TPL_TILING_KEY(0));
        return ge::GRAPH_SUCCESS;
    }

    // Key 1: General 1L P1 single-core vector sniper for B==1, H==64 (all optionalMask 0..15, all epsilon>=0).
    if (rows == 1 && hidden == 64) {
        data->rowsPerCore = 1U;
        data->tileLength = 64U;
        data->cacheWeights = 0U;
        data->cacheRow = 0U;
        data->batchRows = 0U;
#ifdef __MULTIADDRMSNORMDYNAMICQUANT_TILING_KEY_H__
        data->usedCores = static_cast<uint32_t>(minLaunch8);
#endif
        context->SetBlockDim(minLaunch8);
        context->SetTilingKey(GET_TPL_TILING_KEY(1));
        return ge::GRAPH_SUCCESS;
    }

    // Key 4: 2L P2 2-lane pow2-512 fp16 resident kernel (8 rows/core, zero ubTiling MTE2).
    if (dtype == ge::DT_FLOAT16 && hidden == 512 && (rows & 7) == 0 && rows >= 64 &&
        static_cast<uint64_t>(rows) <= cores * 8ULL) {
        const uint64_t ioSlots = std::max<uint64_t>(fixedInputs, 3ULL);
        const uint64_t needUb = ioSlots * 4096ULL * 2ULL + 3ULL * 512ULL * 6ULL +
                                4096ULL * 4ULL + 2ULL * 8192ULL * 4ULL + 2048ULL;
        if (needUb + 1024ULL <= ubBytes) {
            const uint64_t k4Blocks = static_cast<uint64_t>(rows) >> 3;
            data->rowsPerCore = 8U;
            data->tileLength = 4096U;
            data->cacheWeights = 0U;
            data->cacheRow = 0U;
            data->batchRows = 0U;
#ifdef __MULTIADDRMSNORMDYNAMICQUANT_TILING_KEY_H__
            data->usedCores = static_cast<uint32_t>(std::min<uint64_t>(k4Blocks, 255ULL));
#endif
            context->SetBlockDim(k4Blocks);
            context->SetTilingKey(GET_TPL_TILING_KEY(4));
            return ge::GRAPH_SUCCESS;
        }
    }

    // Keys 2 & 3: Cold-tiling resident multi-short kernels for H<=512 with traffic-aware core caps
    // (<=8c for pow2 H in {64,128,256} -> Key 2; <=16c for general H<=512 -> Key 3; launchDim>=8).
    if (rows > 0 && hidden <= 512 && approxBytes <= 524288ULL) {
        const uint64_t rp = (static_cast<uint64_t>(hidden) + 63ULL) & ~63ULL;
        const bool isPow2Short = (hidden == 64 || hidden == 128 || hidden == 256);
        const uint64_t capCores = std::min<uint64_t>(cores, isPow2Short ? 8ULL : 16ULL);
        uint64_t candRpc = (static_cast<uint64_t>(rows) + capCores - 1ULL) / capCores;
        if (rows > 1 && hidden <= 128 && candRpc < 2ULL) {
            candRpc = 2ULL;
        }
        const uint64_t candBlocks = (static_cast<uint64_t>(rows) + candRpc - 1ULL) / candRpc;
        if (candRpc >= 1ULL && candRpc <= 8ULL) {
            const uint64_t ioSlots = std::max<uint64_t>(fixedInputs, 3ULL);
            const uint64_t rowElem = candRpc * rp;
            const uint64_t offW = ioSlots * rowElem * 2ULL;
            const uint64_t offFp32W = (offW + 3ULL * rp * 2ULL + 1023ULL) & ~1023ULL;
            const uint64_t offSum = ((offFp32W + 3ULL * rp * 4ULL + 1023ULL) & ~1023ULL) + 256ULL;
            const uint64_t offWork = ((offSum + rowElem * 4ULL + 1023ULL) & ~1023ULL) + 512ULL;
            const uint64_t offAux = ((offWork + 2ULL * rowElem * 4ULL + 1023ULL) & ~1023ULL) + 768ULL;
            const uint64_t rawMultiUb = offAux + 2ULL * rowElem * 4ULL + 128ULL;
            if (rawMultiUb + 1024ULL <= ubBytes) {
                const uint64_t launchBlocks = std::max(candBlocks, minLaunch8);
                data->rowsPerCore = static_cast<uint32_t>(candRpc);
                data->tileLength = static_cast<uint32_t>((candRpc * shortStride + 63ULL) / 64ULL * 64ULL);
                data->cacheWeights = 0U;
                data->cacheRow = 0U;
                data->batchRows = 0U;
#ifdef __MULTIADDRMSNORMDYNAMICQUANT_TILING_KEY_H__
                data->usedCores = static_cast<uint32_t>(std::min<uint64_t>(launchBlocks, 255ULL));
#endif
                context->SetBlockDim(launchBlocks);
                context->SetTilingKey(isPow2Short ? GET_TPL_TILING_KEY(2) : GET_TPL_TILING_KEY(3));
                return ge::GRAPH_SUCCESS;
            }
        }
    }

    // Keys 5 & 6: Single-batch 1-lane streaming (H<=1024, Single-Die <=24 AIV when approxBytes <= 2 MiB).
    auto computeFlatSingle1LaneBytes = [&](uint64_t rPerCore) -> uint64_t {
        const uint64_t qStride = (static_cast<uint64_t>(hidden) + 31) / 32 * 32;
        const uint64_t rs = rPerCore * shortStride;
        const uint64_t rsPad = (rs + 63) / 64 * 64;
        const uint64_t ioBytes = std::max<uint64_t>(rs * 2, 2 * rPerCore * qStride);
        const uint64_t vecRows = (rPerCore + 7) / 8 * 8;
        const uint64_t chunks = shortStride / 64;
        const uint64_t rowPitch = (chunks + 7) / 8 * 8;
        const uint64_t tail = shortStride - chunks * 64;
        const uint64_t perRow = std::max<uint64_t>(rowPitch, 8) + (tail != 0 ? 8 : 0);
        const uint64_t sparseFloats = (rsPad <= 1024ULL) ? 32ULL : (((rsPad + 2047ULL) / 2048ULL) * 64ULL);
        const uint64_t scratchBase = std::max<uint64_t>((rs / 64 * 2 + 7) / 8 * 8, sparseFloats);
        const uint64_t scratchNeed = rPerCore * perRow + vecRows;
        const uint64_t scratchBytes = std::max<uint64_t>(40, std::max(scratchBase, scratchNeed)) * 4;
        const uint64_t partScratchBytes = std::max<uint64_t>(rPerCore * 64, scratchBytes);
        return ioBytes + 3 * shortStride * 2 + (rs + 2 * rsPad) * 4 + 512 + 3 * vecRows * 4 + partScratchBytes;
    };
    if (rows > 0 && hidden <= 1024 && fixedInputs >= 2 && fixedInputs <= 6) {
        const uint64_t coreCap = (approxBytes <= (2ULL << 20)) ? singleDieCores : cores;
        uint64_t s1Blocks = std::min<uint64_t>(coreCap, static_cast<uint64_t>(rows));
        uint64_t s1Rpc = (static_cast<uint64_t>(rows) + s1Blocks - 1ULL) / s1Blocks;
        bool s1Fits = (s1Rpc >= 2ULL && s1Rpc <= 32ULL && computeFlatSingle1LaneBytes(s1Rpc) + 1024ULL <= ubBytes);
        if (!s1Fits && coreCap < cores) {
            s1Blocks = initBlocks;
            s1Rpc = (static_cast<uint64_t>(rows) + s1Blocks - 1ULL) / s1Blocks;
            s1Fits = (s1Rpc >= 2ULL && s1Rpc <= 32ULL && computeFlatSingle1LaneBytes(s1Rpc) + 1024ULL <= ubBytes);
        }
        if (s1Fits) {
            data->rowsPerCore = static_cast<uint32_t>(s1Rpc);
            data->batchRows = 0U;
            data->tileLength = static_cast<uint32_t>((s1Rpc * shortStride + 63ULL) / 64ULL * 64ULL);
            data->cacheWeights = 0U;
            data->cacheRow = 0U;
#ifdef __MULTIADDRMSNORMDYNAMICQUANT_TILING_KEY_H__
            data->usedCores = static_cast<uint32_t>(std::min<uint64_t>(s1Blocks, 255ULL));
#endif
            context->SetBlockDim(s1Blocks);
            const uint64_t basePow1 = (shortStride >= 1024ULL) ? 1024ULL
                                    : (shortStride >= 512ULL) ? 512ULL
                                    : (shortStride >= 256ULL) ? 256ULL : 0ULL;
            bool usePack1 = false;
            if (dtype == ge::DT_FLOAT16 && ((static_cast<uint64_t>(hidden) & 15ULL) != 0ULL) &&
                (s1Rpc > 1ULL) && (basePow1 != 0ULL) && (shortStride < basePow1 + 64ULL) &&
                ((shortStride >> 3) <= 255ULL) && (s1Rpc <= 255ULL)) {
                const uint64_t qStride = (static_cast<uint64_t>(hidden) + 31ULL) / 32ULL * 32ULL;
                const uint64_t rs = s1Rpc * shortStride;
                const uint64_t rsPad = (rs + 63ULL) & ~63ULL;
                const uint64_t ioBytes = std::max<uint64_t>(rs << 1, (s1Rpc << 1) * qStride);
                const uint64_t vecRows = (s1Rpc + 7ULL) & ~7ULL;
                const uint64_t offPartScratch = ioBytes + (3ULL * shortStride << 1) + 64ULL + (rs << 2) + 256ULL +
                                                (rsPad << 2) + 256ULL + (rsPad << 2) + (vecRows << 3) + (vecRows << 2);
                const uint64_t offMask = (offPartScratch + (s1Rpc << 6) + 31ULL) & ~31ULL;
                const uint64_t maskBytes = ((rs >> 3) + 31ULL) & ~31ULL;
                usePack1 = (rsPad <= 16320ULL) && ((rsPad >> 6) <= 255ULL) &&
                           (offMask + maskBytes <= ubBytes - 64ULL);
            }
            context->SetTilingKey(usePack1 ? GET_TPL_TILING_KEY(6) : GET_TPL_TILING_KEY(5));
            return ge::GRAPH_SUCCESS;
        }
    }

    // Keys 7, 8, 9: Medium-Batch (Key 7), Wide-Cached (Key 9), Wide-Ordinary / Fallback (Key 8).
    const bool fp32Weights = data->cacheWeights != 0 && hidden > 1024 &&
                             alignedHidden * 32 + 4096 <= ubBytes;
    if (fp32Weights && hidden < 16 * 256) {
        uint32_t mediumRows = static_cast<uint32_t>(std::min<uint64_t>(4, rows / blocks));
        while (mediumRows >= 2) {
            const uint64_t length = (mediumRows * shortStride + 63) / 64 * 64;
            if (length * 20 + alignedHidden * 12 + 4096 <= ubBytes) {
                data->batchRows = mediumRows;
                data->tileLength = static_cast<uint32_t>(length);
                context->SetTilingKey(GET_TPL_TILING_KEY(7));
                return ge::GRAPH_SUCCESS;
            }
            --mediumRows;
        }
    }
    if (fp32Weights) {
        context->SetTilingKey(GET_TPL_TILING_KEY(8));
    } else if (batchRows != 0) {
        context->SetTilingKey(GET_TPL_TILING_KEY(7));
    } else if (cacheRow) {
        context->SetTilingKey(GET_TPL_TILING_KEY(9));
    } else {
        context->SetTilingKey(GET_TPL_TILING_KEY(8));
    }
    return ge::GRAPH_SUCCESS;
}
struct MultiAddRmsNormDynamicQuantCompileInfo {};
static ge::graphStatus TilingParse(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(MultiAddRmsNormDynamicQuant)
    .Tiling(Tiling).TilingParse<MultiAddRmsNormDynamicQuantCompileInfo>(TilingParse);
} // namespace optiling
