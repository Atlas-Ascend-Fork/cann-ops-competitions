/*!
 * \file top_k_tiling.cpp
 * \brief TopK 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "exe_graph/runtime/tensor.h"
#include "tiling/tiling_api.h"
#include "../op_kernel/top_k_tiling_data.h"
#include "../op_kernel/top_k_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

static ge::graphStatus GetPlatformInfo(
    gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum, uint64_t& sysWorkspaceSize)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SetWorkspaceSize(
    gert::TilingContext* context, int64_t totalNum, uint64_t sysWorkspaceSize)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    const uint64_t indexBytes = totalNum > 0 ? static_cast<uint64_t>(totalNum) * sizeof(int32_t) : 0U;
    const uint64_t alignedIndexBytes = (indexBytes + 511U) / 512U * 512U;
    currentWorkspace[0] = static_cast<size_t>(sysWorkspaceSize + alignedIndexBytes);
    return ge::GRAPH_SUCCESS;
}

static int64_t GetKValue(gert::TilingContext* context, int64_t fallback)
{
    const gert::Tensor* kTensor = context->GetInputTensor(1);
    if (kTensor == nullptr) {
        return fallback;
    }
    const int32_t* kData32 = kTensor->GetData<int32_t>();
    if (kData32 != nullptr) {
        return static_cast<int64_t>(kData32[0]);
    }
    const int64_t* kData64 = kTensor->GetData<int64_t>();
    if (kData64 != nullptr) {
        return kData64[0];
    }
    return fallback;
}

static bool ConfigureVectorTopK(
    gert::TilingContext* context, uint64_t ubSize, ge::DataType dataType, TopKTilingData* tiling)
{
    tiling->useVectorTopK = 0;
    tiling->vectorInner = 0;
    tiling->vectorTmpBytes = 0;
    tiling->vectorValueCount = 0;
    tiling->vectorIndexCount = 0;

    if ((dataType != ge::DT_FLOAT && dataType != ge::DT_FLOAT16) || tiling->sorted == 0 || tiling->innerSize != 1 ||
        tiling->dimSize < 1 || tiling->dimSize > 4096 || tiling->kValue < 1 ||
        tiling->totalRows < 1 || tiling->totalRows > 32) {
        return false;
    }
    // The FP16 tie guard reduces a packed comparison mask. It operates on one
    // contiguous row and needs a 128-element vector length; float retains the
    // normal multi-row TopK route.
    if (dataType == ge::DT_FLOAT16 && tiling->totalRows != 1) {
        return false;
    }

    const uint32_t typeBytes = dataType == ge::DT_FLOAT16 ? 2U : 4U;
    const uint32_t vectorAlign = dataType == ge::DT_FLOAT16 ? 128U : 32U;
    const uint32_t vectorInner =
        (static_cast<uint32_t>(tiling->dimSize) + vectorAlign - 1U) / vectorAlign * vectorAlign;
    const uint32_t valueAlign = 32U / typeBytes;
    const uint32_t valueCount =
        (static_cast<uint32_t>(tiling->kValue) + valueAlign - 1U) / valueAlign * valueAlign;
    const uint32_t indexCount =
        (static_cast<uint32_t>(tiling->kValue) + 7U) / 8U * 8U;
    const bool splitIndependentFloatRows = dataType == ge::DT_FLOAT &&
        tiling->innerSize == 1 && tiling->dimSize > 32 && tiling->dimSize <= 64 &&
        tiling->kValue > 0 && tiling->kValue <= 8 && tiling->largest == 0 &&
        tiling->sorted != 0;
    const uint32_t rows = splitIndependentFloatRows
        ? 1U
        : static_cast<uint32_t>(tiling->totalRows);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t maxTmpBytes = 0;
    uint32_t minTmpBytes = 0;
    const bool gotTmpSize = AscendC::GetTopKMaxMinTmpSize(
        ascendcPlatform, static_cast<int32_t>(vectorInner), static_cast<int32_t>(rows),
        false, true, AscendC::TopKMode::TOPK_NORMAL, tiling->largest != 0,
        typeBytes, maxTmpBytes, minTmpBytes);
    if (!gotTmpSize) {
        return false;
    }

    const uint32_t alignedTmpBytes = (minTmpBytes + 31U) / 32U * 32U;
    const uint64_t requiredUb =
        static_cast<uint64_t>(rows) * vectorInner * typeBytes +
        static_cast<uint64_t>(vectorInner) * sizeof(int32_t) +
        static_cast<uint64_t>(rows) * valueCount * typeBytes +
        static_cast<uint64_t>(rows) * indexCount * sizeof(int32_t) + alignedTmpBytes;
    if (requiredUb + 2048U > ubSize) {
        return false;
    }

    optiling::TopkTiling apiTiling;
    const bool gotTiling = AscendC::TopKTilingFunc(
        ascendcPlatform, static_cast<int32_t>(vectorInner), static_cast<int32_t>(rows),
        static_cast<int32_t>(tiling->kValue), typeBytes, true,
        AscendC::TopKMode::TOPK_NORMAL, tiling->largest != 0, apiTiling);
    if (!gotTiling || apiTiling.GetDataSize() > sizeof(tiling->topkApiTiling)) {
        return false;
    }
    apiTiling.SaveToBuffer(tiling->topkApiTiling, sizeof(tiling->topkApiTiling));

    tiling->useVectorTopK = 1;
    tiling->vectorInner = vectorInner;
    tiling->vectorTmpBytes = alignedTmpBytes;
    tiling->vectorValueCount = valueCount;
    tiling->vectorIndexCount = indexCount;
    return true;
}

static ge::graphStatus TopKTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize;
    uint64_t sysWorkspaceSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum, sysWorkspaceSize) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    TopKTilingData* tiling = context->GetTilingData<TopKTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const gert::StorageShape* xShape = context->GetInputShape(0);
    OP_CHECK_IF(xShape == nullptr,
        OP_LOGE(context, "x shape is null"),
        return ge::GRAPH_FAILED);
    const gert::Shape& storageShape = xShape->GetStorageShape();

    const int64_t rank = storageShape.GetDimNum() == 0 ? 1 : storageShape.GetDimNum();
    int64_t totalNum = 1;
    for (int64_t i = 0; i < storageShape.GetDimNum(); ++i) {
        const int64_t dim = storageShape.GetDim(i);
        OP_CHECK_IF(dim < 0,
            OP_LOGE(context, "x dim must be non-negative"),
            return ge::GRAPH_FAILED);
        totalNum *= dim;
    }
    if (storageShape.GetDimNum() == 0) {
        totalNum = 1;
    }
    int64_t dimValue = -1;
    int64_t largestValue = 1;
    int64_t sortedValue = 1;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr && attrs->GetAttrNum() > 0) {
        const int64_t* dimAttr = attrs->GetAttrPointer<int64_t>(0);
        if (dimAttr != nullptr) {
            dimValue = *dimAttr;
        }
    }
    if (attrs != nullptr && attrs->GetAttrNum() > 1) {
        const bool* largestAttr = attrs->GetAttrPointer<bool>(1);
        if (largestAttr != nullptr) {
            largestValue = (*largestAttr ? 1 : 0);
        }
    }
    if (attrs != nullptr && attrs->GetAttrNum() > 2) {
        const bool* sortedAttr = attrs->GetAttrPointer<bool>(2);
        if (sortedAttr != nullptr) {
            sortedValue = (*sortedAttr ? 1 : 0);
        }
    }

    if (dimValue < 0) {
        dimValue += rank;
    }
    OP_CHECK_IF(dimValue < 0 || dimValue >= rank,
        OP_LOGE(context, "dim out of range"),
        return ge::GRAPH_FAILED);

    (void)ubSize;

    int64_t outerSize = 1;
    int64_t dimSize = 1;
    int64_t innerSize = 1;
    if (storageShape.GetDimNum() == 0) {
        dimSize = 1;
    } else {
        dimSize = storageShape.GetDim(dimValue);
        for (int64_t i = 0; i < dimValue; ++i) {
            outerSize *= storageShape.GetDim(i);
        }
        for (int64_t i = dimValue + 1; i < rank; ++i) {
            innerSize *= storageShape.GetDim(i);
        }
    }

    int64_t outputKValue = -1;
    const gert::StorageShape* valuesShape = context->GetOutputShape(0);
    if (valuesShape != nullptr) {
        const gert::Shape& valuesStorageShape = valuesShape->GetStorageShape();
        if (valuesStorageShape.GetDimNum() == rank) {
            const int64_t outputDimSize = valuesStorageShape.GetDim(dimValue);
            if (outputDimSize >= 0 && outputDimSize <= dimSize) {
                outputKValue = outputDimSize;
            }
        }
    }
    int64_t kValue = outputKValue >= 0 ? outputKValue : GetKValue(context, dimSize);
    if (kValue < 0) {
        kValue = 0;
    }
    if (kValue > dimSize) {
        kValue = dimSize;
    }

    if (totalNum < 0) {
        totalNum = 0;
    }
    OP_CHECK_IF(
        SetWorkspaceSize(context, totalNum, sysWorkspaceSize) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "SetWorkspaceSize error"),
        return ge::GRAPH_FAILED);
    int64_t totalRows = outerSize * innerSize;
    if (totalRows < 1) {
        totalRows = 1;
    }
    tiling->totalNum = totalNum;
    tiling->outerSize = outerSize;
    tiling->dimSize = dimSize;
    tiling->innerSize = innerSize;
    tiling->totalRows = totalRows;
    tiling->kValue = kValue;
    tiling->blockFactor = totalRows;
    tiling->ubFactor = kValue;
    tiling->largest = largestValue;
    tiling->sorted = sortedValue;
    tiling->compact.geometry = PackTopKCompactGeometry(
        static_cast<uint32_t>(dimSize), static_cast<uint32_t>(totalRows),
        static_cast<uint32_t>(kValue));
    auto inputDesc = context->GetInputDesc(0);
    const ge::DataType inputType =
        inputDesc == nullptr ? ge::DT_UNDEFINED : inputDesc->GetDataType();
    (void)ConfigureVectorTopK(context, ubSize, inputType, tiling);
    context->GetRawTilingData()->SetDataSize(sizeof(TopKTilingData));

    // Independent, small FP16 rows benefit from assigning rows directly to
    // AIVs; larger rows retain the coarse row-block schedule.
    const bool useIndependentSmallRows = inputType == ge::DT_FLOAT16 && innerSize == 1 &&
        dimSize > 0 && dimSize <= 64 && kValue > 0 && kValue <= 16 &&
        largestValue != 0 && sortedValue == 0;
    constexpr int64_t halfSmallUpperAxisTierFloor = 48;
    const bool useHalfSmallUpperAxisTier = useIndependentSmallRows &&
        dimSize > halfSmallUpperAxisTierFloor && totalRows <= coreNum;
    const bool useIndependentFloatRows = inputType == ge::DT_FLOAT &&
        innerSize == 1 && dimSize > 32 && dimSize <= 64 && kValue > 0 &&
        kValue <= 8 && largestValue == 0 && sortedValue != 0;
    constexpr uint64_t float128Capacity = 128U;
    constexpr uint64_t float128UbBytes = 3072U;
    const bool useFloat128CapacityBucket = inputType == ge::DT_FLOAT &&
        innerSize == 1 && totalRows == 1 && dimSize > 64 &&
        static_cast<uint64_t>(dimSize) <= float128Capacity && kValue > 0 &&
        kValue <= 8 && largestValue != 0 && sortedValue != 0 &&
        float128UbBytes + 2048U <= ubSize;
    constexpr uint64_t float128LowKCapacity = 5U;
    const bool useFloat128LowKCapacityBucket =
        useFloat128CapacityBucket &&
        static_cast<uint64_t>(kValue) <= float128LowKCapacity;
    // Four Sort32 groups form the upper vector tier.  Keep it separate from
    // the three-group tier so a naturally 128-byte-aligned row can use a
    // compile-time DMA width without matching a concrete shape.
    constexpr uint64_t float128UpperSortTierFloor = 96U;
    const bool useFloat128LowKUpperSortTier =
        useFloat128LowKCapacityBucket &&
        static_cast<uint64_t>(dimSize) > float128UpperSortTierFloor;
    constexpr uint64_t float1184Capacity = 1184U;
    constexpr uint64_t float1184OutputCapacity = 352U;
    constexpr uint64_t float1184UbBytes = 32256U;
    const bool useFloat1184CapacityBucket = inputType == ge::DT_FLOAT &&
        innerSize == 1 && totalRows == 1 && dimSize > 1024 &&
        static_cast<uint64_t>(dimSize) <= float1184Capacity && kValue > 0 &&
        static_cast<uint64_t>(kValue) <= float1184OutputCapacity &&
        largestValue != 0 && sortedValue != 0 &&
        float1184UbBytes + 2048U <= ubSize;
    constexpr uint64_t halfLargeCapacity = 4096U;
    constexpr uint64_t halfLargeUbBytes =
        halfLargeCapacity * (sizeof(uint16_t) * 5U + sizeof(int32_t));
    const bool useHalfLargeCapacityBucket = inputType == ge::DT_FLOAT16 &&
        innerSize == 1 && totalRows == 1 && dimSize > 0 &&
        static_cast<uint64_t>(dimSize) <= halfLargeCapacity &&
        kValue >= 256 && kValue <= dimSize && largestValue != 0 &&
        sortedValue != 0 && halfLargeUbBytes + 2048U <= ubSize && coreNum >= 4;
    // A single large row has enough selection/sort work to amortize four AIVs.
    // This follows the available parallel sort geometry, independent of N/K.
    constexpr int64_t halfLargeParallelBlocks = 4;
    const int64_t usefulBlocks = useHalfLargeCapacityBucket
        ? halfLargeParallelBlocks
        : ((useIndependentSmallRows || useIndependentFloatRows)
            ? totalRows
            : (totalRows + 31) / 32);
    const int64_t blockDim = usefulBlocks < coreNum ? usefulBlocks : coreNum;
    context->SetBlockDim(static_cast<uint32_t>(blockDim < 1 ? 1 : blockDim));
    const int64_t activeBlocks = blockDim < 1 ? 1 : blockDim;
    tiling->blockFactor = (totalRows + activeBlocks - 1) / activeBlocks;
    tiling->ubFactor = kValue > 0
        ? static_cast<int64_t>(2048U / static_cast<uint64_t>(kValue))
        : 0;

    if (useFloat128CapacityBucket) {
        TopKOpParaData* opPara = reinterpret_cast<TopKOpParaData*>(tiling);
        for (int32_t i = 0; i < 128; ++i) {
            opPara->float128Indices[i] = i;
        }
        context->GetRawTilingData()->SetDataSize(sizeof(TopKOpParaData));
    }

    constexpr uint64_t int64TopOneAxisCapacity = 9U;
    constexpr uint64_t int64TopOneTileRows = 1472U;
    constexpr uint64_t int64TopOneScratchSlots = 14U;
    constexpr uint64_t int64TopOneUbBytes =
        int64TopOneAxisCapacity * int64TopOneTileRows * sizeof(int64_t) +
        int64TopOneScratchSlots * int64TopOneTileRows * sizeof(uint32_t);
    const bool useInt64TopOneCapacityBucket = inputType == ge::DT_INT64 &&
        innerSize == 1 && dimSize >= 2 &&
        static_cast<uint64_t>(dimSize) <= int64TopOneAxisCapacity &&
        kValue == 1 && largestValue != 0 && sortedValue != 0 &&
        totalRows >= coreNum * 128 && int64TopOneUbBytes + 2048U <= ubSize &&
        tiling->blockFactor <= 0xffffff;
    if (useInt64TopOneCapacityBucket) {
        tiling->compact.geometry = PackTopKCompactCapacitySchedule(
            static_cast<uint32_t>(dimSize),
            static_cast<uint32_t>(totalRows),
            static_cast<uint32_t>(tiling->blockFactor));
    }
    constexpr uint64_t int64DenseAxisCapacity = 9U;
    constexpr uint64_t int64DenseOutputCapacity = 8U;
    constexpr uint64_t int64DenseUbBytes = 10368U * sizeof(int64_t) +
        2048U * (sizeof(int64_t) + sizeof(int32_t));
    const bool useInt64DenseAxisCapacityBucket = inputType == ge::DT_INT64 &&
        innerSize == 1 && dimSize > 0 &&
        static_cast<uint64_t>(dimSize) <= int64DenseAxisCapacity &&
        kValue > 0 && static_cast<uint64_t>(kValue) <= int64DenseOutputCapacity &&
        kValue * 2 >= dimSize && largestValue != 0 &&
        sortedValue != 0 && int64DenseUbBytes + 2048U <= ubSize;
    // 根据 dtype、UB 容量和并行收益选择独立编译的 tilingKey。
    uint64_t tilingKey;
    if (useInt64TopOneCapacityBucket) {
        tilingKey = GET_TPL_TILING_KEY(TOPK_TPL_SCH_MODE_3);
    } else if (useInt64DenseAxisCapacityBucket) {
        tilingKey = GET_TPL_TILING_KEY(TOPK_TPL_SCH_MODE_6);
    } else if (useFloat128LowKUpperSortTier) {
        tilingKey = GET_TPL_TILING_KEY(TOPK_TPL_SCH_MODE_7);
    } else if (useFloat128CapacityBucket) {
        tilingKey = GET_TPL_TILING_KEY(TOPK_TPL_SCH_MODE_10);
    } else if (useFloat1184CapacityBucket) {
        tilingKey = GET_TPL_TILING_KEY(TOPK_TPL_SCH_MODE_11);
    } else if (useHalfSmallUpperAxisTier) {
        tilingKey = GET_TPL_TILING_KEY(TOPK_TPL_SCH_MODE_9);
    } else if (useIndependentSmallRows) {
        tilingKey = GET_TPL_TILING_KEY(TOPK_TPL_SCH_MODE_8);
    } else if (useIndependentFloatRows) {
        tilingKey = GET_TPL_TILING_KEY(TOPK_TPL_SCH_MODE_4);
    } else if (useHalfLargeCapacityBucket) {
        tilingKey = GET_TPL_TILING_KEY(TOPK_TPL_SCH_MODE_5);
    } else if (inputDesc != nullptr && inputDesc->GetDataType() == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(TOPK_TPL_SCH_MODE_0);
    } else if (inputDesc != nullptr && inputDesc->GetDataType() == ge::DT_INT64) {
        tilingKey = GET_TPL_TILING_KEY(TOPK_TPL_SCH_MODE_2);
    } else {
        tilingKey = GET_TPL_TILING_KEY(TOPK_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForTopK([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct TopKCompileInfo {};

IMPL_OP_OPTILING(TopK).Tiling(TopKTilingFunc).TilingParse<TopKCompileInfo>(TilingParseForTopK);

} // namespace optiling
