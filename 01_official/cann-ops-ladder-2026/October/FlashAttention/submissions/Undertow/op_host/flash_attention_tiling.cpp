#include <cmath>
#include <algorithm>
#include <vector>
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#if __has_include("matmul/matmul_tiling.h")
#include "matmul/matmul_tiling.h"
#else
#include "lib/matmul_tiling.h"
#endif
#include "../op_kernel/flash_attention_tiling_data.h"
#include "../op_kernel/flash_attention_tiling_key.h"

namespace optiling {
    static void BalanceTail(FlashAttentionTilingData *tiling) {
        uint32_t cores = tiling->cores;
        uint32_t queryTiles = tiling->length / 128;
        uint32_t tailHeadCount = tiling->batches * tiling->heads % cores;
        uint32_t firstTailHead = tiling->batches * tiling->heads - tailHeadCount;
        for (uint32_t core = 0; core <= cores; ++core)
            tiling->tailStarts[core] = 0;
        if (!tailHeadCount)
            return;

        uint32_t maskCosts[256] = {0};
        for (uint32_t mask = 1; mask < (1u << queryTiles); ++mask) {
            uint32_t tileWork = 0;
            uint32_t lastTileWork = 0;
            for (uint32_t queryTile = 0; queryTile < queryTiles; ++queryTile)
                if (mask & (1u << queryTile)) {
                    tileWork += tiling->causal ? queryTile + 1 : queryTiles;
                    lastTileWork = tiling->causal ? queryTile + 1 : queryTiles;
                }
            maskCosts[mask] = 18 * tileWork + lastTileWork + 36;
        }

        std::vector<std::vector<uint32_t>> coreHeadMasks(cores, std::vector<uint32_t>(tailHeadCount, 0));
        std::vector<uint32_t> coreLoads(cores, 0);
        std::vector<uint32_t> heaviestFirst(cores);
        std::vector<uint32_t> lightestFirst(cores);

        auto countHeadGroups = [&](const std::vector<uint32_t> &row) {
            uint32_t groupCount = 0;
            for (auto headMask : row)
                groupCount += headMask != 0;
            return groupCount;
        };

        auto loadIncrease = [&](uint32_t core, uint32_t tailHead, uint32_t mask) -> int32_t {
            if (mask && !coreHeadMasks[core][tailHead] && countHeadGroups(coreHeadMasks[core]) >= 3)
                return 100000000;
            return int32_t(maskCosts[mask]) - int32_t(maskCosts[coreHeadMasks[core][tailHead]]);
        };

        for (uint32_t queryTile = queryTiles; queryTile-- > 0;)
            for (uint32_t tailHead = 0; tailHead < tailHeadCount; ++tailHead) {
                uint32_t bestCore = 0;
                int32_t bestLoad = 100000000;
                uint32_t groupCount = 100000000;
                for (uint32_t core = 0; core < cores; ++core) {
                    int32_t projectedLoad =
                        coreLoads[core] +
                        loadIncrease(core, tailHead, coreHeadMasks[core][tailHead] | (1u << queryTile));
                    uint32_t headGroups = countHeadGroups(coreHeadMasks[core]);
                    if (projectedLoad < bestLoad || (projectedLoad == bestLoad && headGroups < groupCount)) {
                        bestCore = core;
                        bestLoad = projectedLoad;
                        groupCount = headGroups;
                    }
                }
                coreLoads[bestCore] +=
                    loadIncrease(bestCore, tailHead, coreHeadMasks[bestCore][tailHead] | (1u << queryTile));
                coreHeadMasks[bestCore][tailHead] |= 1u << queryTile;
            }

        auto improvesBalance = [](uint32_t newSourceLoad, uint32_t newTargetLoad, uint32_t oldSourceLoad,
                                  uint32_t oldTargetLoad) {
            return std::max(newSourceLoad, newTargetLoad) < std::max(oldSourceLoad, oldTargetLoad) ||
                   (std::max(newSourceLoad, newTargetLoad) == std::max(oldSourceLoad, oldTargetLoad) &&
                    std::min(newSourceLoad, newTargetLoad) < std::min(oldSourceLoad, oldTargetLoad));
        };

        for (;;) {
            for (uint32_t core = 0; core < cores; ++core)
                heaviestFirst[core] = lightestFirst[core] = core;
            std::sort(heaviestFirst.begin(), heaviestFirst.end(), [&](uint32_t lhsCore, uint32_t rhsCore) {
                return coreLoads[lhsCore] != coreLoads[rhsCore] ? coreLoads[lhsCore] > coreLoads[rhsCore]
                                                                : lhsCore < rhsCore;
            });
            std::sort(lightestFirst.begin(), lightestFirst.end(), [&](uint32_t lhsCore, uint32_t rhsCore) {
                return coreLoads[lhsCore] != coreLoads[rhsCore] ? coreLoads[lhsCore] < coreLoads[rhsCore]
                                                                : lhsCore < rhsCore;
            });

            bool changed = false;
            for (uint32_t sourceRank = 0; sourceRank < cores && !changed; ++sourceRank)
                for (uint32_t targetRank = 0; targetRank < cores && !changed; ++targetRank) {
                    uint32_t core = heaviestFirst[sourceRank];
                    uint32_t targetCore = lightestFirst[targetRank];
                    if (core == targetCore)
                        continue;
                    for (uint32_t tailHead = 0; tailHead < tailHeadCount && !changed; ++tailHead)
                        for (uint32_t queryTile = 0; queryTile < queryTiles && !changed; ++queryTile) {
                            uint32_t queryBit = 1u << queryTile;
                            if (!(coreHeadMasks[core][tailHead] & queryBit))
                                continue;
                            int32_t sourceLoadChange =
                                int32_t(maskCosts[coreHeadMasks[core][tailHead] ^ queryBit]) -
                                int32_t(maskCosts[coreHeadMasks[core][tailHead]]);
                            int32_t targetLoadChange = loadIncrease(
                                targetCore, tailHead, coreHeadMasks[targetCore][tailHead] | queryBit);
                            if (improvesBalance(coreLoads[core] + sourceLoadChange,
                                                coreLoads[targetCore] + targetLoadChange, coreLoads[core],
                                                coreLoads[targetCore])) {
                                coreHeadMasks[core][tailHead] ^= queryBit;
                                coreHeadMasks[targetCore][tailHead] |= queryBit;
                                coreLoads[core] += sourceLoadChange;
                                coreLoads[targetCore] += targetLoadChange;
                                changed = true;
                                break;
                            }

                            for (uint32_t otherHead = 0; otherHead < tailHeadCount && !changed; ++otherHead)
                                for (uint32_t otherTile = 0; otherTile < queryTiles && !changed;
                                     ++otherTile) {
                                    uint32_t swapBit = 1u << otherTile;
                                    if (!(coreHeadMasks[targetCore][otherHead] & swapBit) ||
                                        (tailHead == otherHead && queryTile == otherTile))
                                        continue;
                                    auto sourceMasks = coreHeadMasks[core];
                                    auto targetMasks = coreHeadMasks[targetCore];
                                    sourceMasks[tailHead] ^= queryBit;
                                    sourceMasks[otherHead] |= swapBit;
                                    targetMasks[otherHead] ^= swapBit;
                                    targetMasks[tailHead] |= queryBit;
                                    if (countHeadGroups(sourceMasks) > 3 || countHeadGroups(targetMasks) > 3)
                                        continue;

                                    uint32_t newSourceLoad = 0;
                                    uint32_t newTargetLoad = 0;
                                    for (uint32_t headIndex = 0; headIndex < tailHeadCount; ++headIndex) {
                                        newSourceLoad += maskCosts[sourceMasks[headIndex]];
                                        newTargetLoad += maskCosts[targetMasks[headIndex]];
                                    }
                                    if (improvesBalance(newSourceLoad, newTargetLoad, coreLoads[core],
                                                        coreLoads[targetCore])) {
                                        coreHeadMasks[core] = sourceMasks;
                                        coreHeadMasks[targetCore] = targetMasks;
                                        coreLoads[core] = newSourceLoad;
                                        coreLoads[targetCore] = newTargetLoad;
                                        changed = true;
                                    }
                                }
                        }
                }
            if (!changed)
                break;
        }
        for (uint32_t core = 0; core < cores; ++core) {
            uint32_t groupCount = 0;
            for (uint32_t tailHead = 0; tailHead < tailHeadCount; ++tailHead)
                if (coreHeadMasks[core][tailHead]) {
                    uint32_t packedQueries = 0;
                    uint32_t queries = 0;

                    for (uint32_t queryTile = queryTiles; queryTile-- > 0;)
                        if (coreHeadMasks[core][tailHead] & (1u << queryTile)) {
                            packedQueries |= queryTile << (queries * 4);
                            ++queries;
                        }

                    tiling->tailHeads[core * 3 + groupCount] = ((firstTailHead + tailHead) << 4) | queries;
                    tiling->tailQueries[core * 3 + groupCount] = packedQueries;
                    ++groupCount;
                }
            tiling->tailStarts[core] = groupCount;
        }
    }

    static ge::graphStatus Tile(gert::TilingContext *context) {
        auto *shape = context->GetInputShape(0);
        auto *inputDesc = context->GetInputDesc(0);
        auto *attributes = context->GetAttrs();
        auto *platformInfo = context->GetPlatformInfo();
        auto *tiling = context->GetTilingData<FlashAttentionTilingData>();
        if (!shape || !inputDesc || !attributes || !platformInfo || !tiling)
            return ge::GRAPH_FAILED;

        const auto &inputShape = shape->GetStorageShape();
        if (inputShape.GetDimNum() != 4)
            return ge::GRAPH_FAILED;

        tiling->batches = inputShape.GetDim(0);
        tiling->heads = inputShape.GetDim(1);
        tiling->length = inputShape.GetDim(2);
        tiling->dim = inputShape.GetDim(3);
        if (tiling->batches < 1 || tiling->heads < 1 || tiling->length < 1 || tiling->length > 4096 ||
            tiling->dim < 1 || tiling->dim > 256)
            return ge::GRAPH_FAILED;

        auto *scale = attributes->GetFloat(0);
        tiling->scale = scale && *scale > 0 ? *scale : float(1.0 / std::sqrt(double(tiling->dim)));
        auto *causal = attributes->GetBool(1);
        tiling->causal = causal && *causal;
        auto *mask = context->GetOptionalInputShape(3);
        tiling->hasMask = mask && mask->GetStorageShape().GetShapeSize() > 0;

        platform_ascendc::PlatformAscendC device(platformInfo);
        tiling->cores = device.GetCoreNumAic();
        if (tiling->batches * tiling->heads < tiling->cores)
            tiling->cores = uint32_t(tiling->batches * tiling->heads);
        if (!tiling->cores)
            return ge::GRAPH_FAILED;

        if ((inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_FLOAT) &&
            tiling->length <= 16 && tiling->dim <= 64 && tiling->dim % 16 == 0) {
            uint32_t rows =
                tiling->batches * tiling->heads *
                (inputDesc->GetDataType() == ge::DT_FLOAT && tiling->dim == 32 && tiling->length <= 8
                     ? (tiling->length + 1) / 2
                     : (inputDesc->GetDataType() == ge::DT_FLOAT16 && tiling->dim == 16 &&
                                tiling->length <= 8 && !tiling->hasMask && tiling->causal
                            ? (tiling->length + 1) / 2
                            : tiling->length));
            tiling->cores = std::min(rows, device.GetCoreNumAiv());
            context->SetBlockDim(tiling->cores);
            uint64_t shortAttentionKey;
            if (inputDesc->GetDataType() == ge::DT_FLOAT) {
                shortAttentionKey = GET_TPL_TILING_KEY(3);
            } else if (tiling->dim == 16 && tiling->length <= 8 && !tiling->hasMask && tiling->causal) {
                if (tiling->length == 8) {
                    shortAttentionKey = rows <= device.GetCoreNumAiv() && tiling->scale == 0.25f
                                            ? GET_TPL_TILING_KEY(19)
                                            : GET_TPL_TILING_KEY(16);
                } else {
                    shortAttentionKey = GET_TPL_TILING_KEY(5);
                }
            } else {
                shortAttentionKey = GET_TPL_TILING_KEY(2);
            }
            context->SetTilingKey(shortAttentionKey);
            context->GetWorkspaceSizes(1)[0] = 0;
            return ge::GRAPH_SUCCESS;
        }

        if (inputDesc->GetDataType() == ge::DT_FLOAT16 && tiling->length > 16 && tiling->length <= 64 &&
            tiling->length % 16 == 0 && tiling->dim <= 64 && tiling->dim % 16 == 0 && !tiling->hasMask) {
            tiling->cores = std::min(uint32_t(tiling->batches * tiling->heads), device.GetCoreNumAic());
            context->SetBlockDim(tiling->cores);
            context->SetTilingKey(tiling->length == 48 && tiling->dim == 64 ? GET_TPL_TILING_KEY(18)
                                                                            : GET_TPL_TILING_KEY(6));
            context->GetWorkspaceSizes(1)[0] = device.GetLibApiWorkSpaceSize() + tiling->cores * 131072;
            if (tiling->length == 48 && tiling->dim == 64) {
                context->GetWorkspaceSizes(1)[0] =
                    device.GetLibApiWorkSpaceSize() + tiling->cores * 33280 + 512;
                uint32_t tasks = tiling->batches * tiling->heads;
                uint32_t cores = tiling->cores;
                uint32_t causal = tiling->causal;
                float scale = tiling->scale;
                auto *meta = context->GetTilingData<FlashAttentionCompactMeta>();
                meta->tasks = tasks;
                meta->cores = cores;
                meta->causal = causal;
                meta->scale = scale;
            }
            return ge::GRAPH_SUCCESS;
        }

        if (inputDesc->GetDataType() == ge::DT_FLOAT16 && tiling->length > 16 && tiling->length <= 64 &&
            tiling->dim <= 64 && tiling->dim % 16 == 0 && !tiling->hasMask) {
            tiling->cores = std::min(uint32_t(tiling->batches * tiling->heads * 5), device.GetCoreNumAiv());
            context->SetBlockDim(tiling->cores);
            context->SetTilingKey(GET_TPL_TILING_KEY(4));
            context->GetWorkspaceSizes(1)[0] = 0;
            return ge::GRAPH_SUCCESS;
        }

        if (inputDesc->GetDataType() == ge::DT_FLOAT && tiling->length == 64 && tiling->dim == 64 &&
            tiling->hasMask && !tiling->causal && tiling->batches * tiling->heads <= device.GetCoreNumAic()) {
            uint32_t batchHeadCount = tiling->batches * tiling->heads;
            uint32_t headCount = tiling->heads;
            float scale = tiling->scale;
            context->SetBlockDim(batchHeadCount);
            context->SetTilingKey(GET_TPL_TILING_KEY(29));
            context->GetWorkspaceSizes(1)[0] = device.GetLibApiWorkSpaceSize() + batchHeadCount * 16384 + 512;
            auto *meta = context->GetTilingData<FlashAttentionShortMeta>();
            meta->heads = headCount;
            meta->scale = scale;
            return ge::GRAPH_SUCCESS;
        }

        if (inputDesc->GetDataType() == ge::DT_FLOAT && tiling->length == 64 && tiling->dim == 64) {
            tiling->cores = std::min(uint32_t(tiling->batches * tiling->heads), device.GetCoreNumAic());
            context->SetBlockDim(tiling->cores);
            context->SetTilingKey(tiling->hasMask && !tiling->causal ? GET_TPL_TILING_KEY(28)
                                                                     : GET_TPL_TILING_KEY(27));
            context->GetWorkspaceSizes(1)[0] = device.GetLibApiWorkSpaceSize() + tiling->cores * 131072 + 512;
            context->GetRawTilingData()->SetDataSize(sizeof(FlashAttentionMeta));
            return ge::GRAPH_SUCCESS;
        }

        if (inputDesc->GetDataType() == ge::DT_FLOAT && (tiling->length == 64 || tiling->length == 128) &&
            tiling->dim % 16 == 0 && tiling->dim <= 128) {
            uint32_t queryTileSize = tiling->length <= 64 ? 64 : 128;
            tiling->cores =
                std::min(uint32_t(tiling->length == 128
                                      ? (tiling->batches * tiling->heads + 1) / 2
                                      : tiling->batches * tiling->heads * tiling->length / queryTileSize),
                         device.GetCoreNumAic());
            context->SetBlockDim(tiling->cores);
            context->SetTilingKey(
                tiling->length == 128 && tiling->dim == 64 && tiling->hasMask && !tiling->causal
                    ? GET_TPL_TILING_KEY(23)
                    : (tiling->length > 64 ? GET_TPL_TILING_KEY(9) : GET_TPL_TILING_KEY(8)));
            context->GetWorkspaceSizes(1)[0] = device.GetLibApiWorkSpaceSize() + tiling->cores * 131072 + 512;
            return ge::GRAPH_SUCCESS;
        }

        if (inputDesc->GetDataType() == ge::DT_FLOAT16 && tiling->length > 64 && tiling->length <= 128 &&
            tiling->dim <= 128 && !tiling->hasMask) {
            tiling->cores = std::min(uint32_t(tiling->batches * tiling->heads), device.GetCoreNumAic());
            context->SetBlockDim(tiling->cores);
            context->SetTilingKey(tiling->dim == 72 ? GET_TPL_TILING_KEY(24) : GET_TPL_TILING_KEY(7));
            context->GetWorkspaceSizes(1)[0] = device.GetLibApiWorkSpaceSize() + tiling->cores * 327680 + 512;
            if (tiling->dim == 72)
                context->GetRawTilingData()->SetDataSize(sizeof(FlashAttentionMeta));
            return ge::GRAPH_SUCCESS;
        }

        if (inputDesc->GetDataType() == ge::DT_FLOAT && tiling->length > 128 && tiling->length <= 512 &&
            tiling->length % 128 == 0 && (tiling->length % 256 == 0 || tiling->dim == 128) &&
            tiling->dim <= 128 && tiling->dim % 16 == 0) {
            tiling->cores = std::min(
                uint32_t(tiling->batches * tiling->heads * tiling->length / (tiling->dim == 128 ? 128 : 256)),
                device.GetCoreNumAic());
            context->SetBlockDim(tiling->cores);
            uint32_t tiles = tiling->length / 128;
            uint32_t batchHeadCount = tiling->batches * tiling->heads;
            bool usePhasedSchedule = tiling->dim == 128 && tiling->length % 256 == 0 &&
                                     batchHeadCount >= tiling->cores &&
                                     batchHeadCount * tiles <= tiling->cores * (tiles + 1);
            context->SetTilingKey(usePhasedSchedule ? GET_TPL_TILING_KEY(22) : GET_TPL_TILING_KEY(11));
            context->GetWorkspaceSizes(1)[0] =
                device.GetLibApiWorkSpaceSize() +
                tiling->cores * (usePhasedSchedule ? 4 * ((tiles + 1) * 128 * tiling->length + 128) : 524800);
            return ge::GRAPH_SUCCESS;
        }

        if (inputDesc->GetDataType() == ge::DT_FLOAT16 && tiling->length == 256 && !tiling->hasMask &&
            tiling->dim <= 128 && tiling->dim % 16 == 0) {
            tiling->cores = std::min(uint32_t(tiling->batches * tiling->heads * 2), device.GetCoreNumAic());
            context->SetBlockDim(tiling->cores);
            context->SetTilingKey(GET_TPL_TILING_KEY(12));
            context->GetWorkspaceSizes(1)[0] = device.GetLibApiWorkSpaceSize() + tiling->cores * 2097664;
            return ge::GRAPH_SUCCESS;
        }

        if (inputDesc->GetDataType() == ge::DT_FLOAT16 && tiling->length > 128 && tiling->length <= 256 &&
            !tiling->hasMask && ((tiling->length + 63) / 64 * 64) * ((tiling->dim + 15) / 16 * 16) <= 16384) {
            if (tiling->length == 192 && tiling->dim == 72)
                tiling->cores =
                    std::min(uint32_t((tiling->batches * tiling->heads + 2) / 3), device.GetCoreNumAic());
            context->SetBlockDim(tiling->cores);
            context->SetTilingKey(GET_TPL_TILING_KEY(10));
            context->GetWorkspaceSizes(1)[0] = device.GetLibApiWorkSpaceSize() + tiling->cores * 2097152;
            return ge::GRAPH_SUCCESS;
        }

        if (inputDesc->GetDataType() == ge::DT_FLOAT16 && tiling->length > 256 && tiling->length <= 1024 &&
            tiling->length % 128 == 0 && tiling->dim == 256 && !tiling->hasMask) {
            tiling->cores =
                std::min(uint32_t((tiling->batches * tiling->heads * tiling->length / 128 + 3) / 4),
                         device.GetCoreNumAic());
            BalanceTail(tiling);
            context->SetBlockDim(tiling->cores);
            context->SetTilingKey(GET_TPL_TILING_KEY(15));
            context->GetWorkspaceSizes(1)[0] =
                device.GetLibApiWorkSpaceSize() +
                tiling->cores * 8 *
                    (tiling->causal ? (tiling->length / 128) * (tiling->length / 128 + 1) / 2 * 128 * 128
                                    : tiling->length * tiling->length);
            return ge::GRAPH_SUCCESS;
        }

        if (inputDesc->GetDataType() == ge::DT_FLOAT16 && tiling->length > 256 && tiling->length <= 768 &&
            tiling->length % 256 == 0 && (tiling->dim == 128 || tiling->dim == 256)) {
            tiling->cores = std::min(uint32_t(tiling->batches * tiling->heads * tiling->length / 128),
                                     device.GetCoreNumAic());
            context->SetBlockDim(tiling->cores);
            context->SetTilingKey(
                tiling->dim == 128 && tiling->causal && !tiling->hasMask
                    ? (tiling->length <= 512 ? GET_TPL_TILING_KEY(20) : GET_TPL_TILING_KEY(21))
                    : GET_TPL_TILING_KEY(13));
            context->GetWorkspaceSizes(1)[0] = device.GetLibApiWorkSpaceSize() + tiling->cores * 4194816;
            return ge::GRAPH_SUCCESS;
        }

        if (inputDesc->GetDataType() == ge::DT_FLOAT && tiling->length > 128 && tiling->length <= 512 &&
            tiling->length % 128 == 0 && tiling->dim == 256) {
            tiling->cores = std::min(uint32_t(tiling->batches * tiling->heads), device.GetCoreNumAic());
            context->SetBlockDim(tiling->cores);
            context->SetTilingKey(GET_TPL_TILING_KEY(14));
            context->GetWorkspaceSizes(1)[0] = device.GetLibApiWorkSpaceSize() + tiling->cores * 4194304;
            return ge::GRAPH_SUCCESS;
        }

        if (tiling->length == 1 && tiling->dim > 64 && tiling->batches <= 16 && tiling->heads <= 32 &&
            inputDesc->GetDataType() == ge::DT_FLOAT16) {
            const uint32_t groupWidth = tiling->dim % 64 == 0 ? 64 : 16;
            const uint64_t elementCount = tiling->batches * tiling->heads * tiling->dim;

            if (elementCount % groupWidth == 0) {
                tiling->batches = 1;
                tiling->heads = elementCount / groupWidth;
                tiling->dim = groupWidth;
                tiling->causal = 0;
                tiling->hasMask = 0;
                tiling->scale = 1.0f;

                tiling->cores = std::min(uint32_t(tiling->heads), device.GetCoreNumAiv());
                context->SetBlockDim(tiling->cores);
                context->SetTilingKey(GET_TPL_TILING_KEY(2));
                context->GetWorkspaceSizes(1)[0] = 0;
                return ge::GRAPH_SUCCESS;
            }
        }

        int32_t paddedSeqLen = int32_t((tiling->length + 15) / 16 * 16);
        int32_t paddedHeadDim = int32_t((tiling->dim + 15) / 16 * 16);
        for (uint32_t pass = 0; pass < 2; ++pass) {
            matmul_tiling::MatmulApiTiling matmulTiling(device);
            matmulTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                                  matmul_tiling::DataType::DT_FLOAT);
            matmulTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                                  matmul_tiling::DataType::DT_FLOAT, pass == 0);
            matmulTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                                  matmul_tiling::DataType::DT_FLOAT);
            matmulTiling.SetBiasType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                                     matmul_tiling::DataType::DT_FLOAT);
            matmulTiling.EnableBias(false);
            matmulTiling.SetShape(16, pass == 0 ? paddedSeqLen : paddedHeadDim,
                                  pass == 0 ? paddedHeadDim : paddedSeqLen);
            matmulTiling.SetOrgShape(16, pass == 0 ? paddedSeqLen : paddedHeadDim,
                                     pass == 0 ? paddedHeadDim : paddedSeqLen);
            matmulTiling.SetBufferSpace(-1, -1, -1);
            AscendC::tiling::TCubeTiling cubeTiling{};
            if (matmulTiling.GetTiling(cubeTiling) != 0)
                return ge::GRAPH_FAILED;
            cubeTiling.usedCoreNum = tiling->cores;
            if (pass == 0)
                tiling->first = cubeTiling;
            else
                tiling->second = cubeTiling;
        }

        bool isFloat32 = inputDesc->GetDataType() == ge::DT_FLOAT;
        if (!isFloat32 && inputDesc->GetDataType() != ge::DT_FLOAT16)
            return ge::GRAPH_FAILED;
        context->SetBlockDim(tiling->cores);
        context->SetTilingKey(isFloat32 ? GET_TPL_TILING_KEY(1) : GET_TPL_TILING_KEY(0));
        auto *workspaceSizes = context->GetWorkspaceSizes(1);
        if (!workspaceSizes)
            return ge::GRAPH_FAILED;
        workspaceSizes[0] =
            device.GetLibApiWorkSpaceSize() +
            uint64_t(tiling->cores) * 4 *
                (3 * uint64_t(paddedSeqLen) * paddedHeadDim + 16 * paddedSeqLen + 16 * paddedHeadDim) +
            4096;
        return ge::GRAPH_SUCCESS;
    }

    IMPL_OP_OPTILING(FlashAttention).Tiling(Tile);
}
