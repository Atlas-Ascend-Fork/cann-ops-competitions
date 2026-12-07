/*!
 * \file causal_conv1d_update_tiling.cpp
 * \brief CausalConv1dUpdate 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/causal_conv1d_update_tiling_data.h"
#include "../op_kernel/causal_conv1d_update_tiling_key.h"

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t DMA_FEATURE_ALIGNMENT = 16;
constexpr int64_t DMA_BLOCK_BYTES = 32;
constexpr int64_t BF16_BYTES = 2;
constexpr int64_t VECTOR_FP32_LANES = 64;
constexpr int64_t VECTOR_DIM_BLOCK = 2 * VECTOR_FP32_LANES;
constexpr int64_t MAX_CONTIGUOUS_ROW_BLOCK = 3 * VECTOR_FP32_LANES;
constexpr int64_t MAX_VECTOR_REPEAT = 255;
constexpr uint64_t UB_GUARD_BYTES = 8U * 1024U;
// Batched rows always keep two fp32 work buffers (8 B/element).  The scalar
// buffers contain six fp32 rows and three rows in the input element type.
constexpr uint64_t TILE_BASE_BYTES_PER_ELEMENT = 8U;
constexpr uint64_t STATIC_FP32_BYTES_PER_FEATURE = 6U * sizeof(float);
constexpr uint64_t STATIC_SCALAR_ROWS_PER_FEATURE = 3U;
constexpr int64_t MAX_CONVOLUTION_WIDTH = 4;
constexpr int64_t MAX_QUEUE_DEPTH = 2;
// Token splitting is only used by the vector-layout path.  Keeping at least
// eight rows in an average shard amortizes the per-task weight/bias cache cost.
constexpr int64_t MIN_TOKEN_ROWS_PER_TASK = 8;
constexpr int64_t MAX_SUPPORTED_SEQUENCE_LENGTH = 6;
// SiLU contributes approximately six Vector passes (round-trip conversion,
// exp, add and divide) beyond the convolution FMAs.
constexpr int64_t SILU_EQUIVALENT_VECTOR_PASSES = 6;
constexpr int64_t MIN_CORE_OCCUPANCY_NUMERATOR = 7;
constexpr int64_t MIN_CORE_OCCUPANCY_DENOMINATOR = 8;

static ge::graphStatus GetPlatformInfo(
    gert::TilingContext* context, uint64_t& ubSize,
    uint64_t& l2Size, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, l2Size);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static inline int64_t GetDim(const gert::StorageShape* shape, size_t idx, int64_t fallback = 0)
{
    if (shape == nullptr) {
        return fallback;
    }
    const auto& storageShape = shape->GetStorageShape();
    if (idx >= storageShape.GetDimNum()) {
        return fallback;
    }
    return storageShape.GetDim(idx);
}

static inline bool HasTensorShape(const gert::StorageShape* shape)
{
    if (shape == nullptr || shape->GetStorageShape().GetDimNum() == 0) {
        return false;
    }
    const auto& storageShape = shape->GetStorageShape();
    for (size_t i = 0; i < storageShape.GetDimNum(); ++i) {
        if (storageShape.GetDim(i) <= 0) {
            return false;
        }
    }
    return true;
}

static inline bool IsSiluLike(const char* activation)
{
    if (activation == nullptr || activation[0] == '\0') {
        return false;
    }
    return activation[0] == 's' || activation[0] == 'S';
}

static inline int64_t CeilDiv(int64_t value, int64_t divisor)
{
    return (value + divisor - 1) / divisor;
}

static inline int64_t AlignUp(int64_t value, int64_t alignment)
{
    return CeilDiv(value, alignment) * alignment;
}

static inline int64_t AlignDown(int64_t value, int64_t alignment)
{
    return value / alignment * alignment;
}

static uint64_t SaturatingMultiply(uint64_t lhs, uint64_t rhs)
{
    constexpr uint64_t maxValue = ~static_cast<uint64_t>(0);
    if (lhs != 0U && rhs > maxValue / lhs) {
        return maxValue;
    }
    return lhs * rhs;
}

static uint64_t SaturatingAdd(uint64_t lhs, uint64_t rhs)
{
    constexpr uint64_t maxValue = ~static_cast<uint64_t>(0);
    if (rhs > maxValue - lhs) {
        return maxValue;
    }
    return lhs + rhs;
}

static int64_t GreatestCommonDivisor(int64_t lhs, int64_t rhs)
{
    while (rhs != 0) {
        const int64_t remainder = lhs % rhs;
        lhs = rhs;
        rhs = remainder;
    }
    return lhs > 0 ? lhs : 1;
}

static int64_t BalanceFeatureBlock(int64_t dim, int64_t upperBound)
{
    if (dim <= upperBound) {
        return dim;
    }
    const int64_t blockCount = CeilDiv(dim, upperBound);
    int64_t block = AlignUp(
        CeilDiv(dim, blockCount), DMA_FEATURE_ALIGNMENT);
    if (block > upperBound) {
        block = upperBound;
    }
    return block;
}

static int64_t ComputeMaxFeatureBlock(
    uint64_t ubSize, uint64_t elementBytes)
{
    const uint64_t availableUb =
        ubSize > UB_GUARD_BYTES ?
            ubSize - UB_GUARD_BYTES : 0U;
    const uint64_t staticBytesPerFeature =
        STATIC_FP32_BYTES_PER_FEATURE +
        STATIC_SCALAR_ROWS_PER_FEATURE *
            elementBytes;
    const uint64_t maximumDynamicBytesPerFeature =
        TILE_BASE_BYTES_PER_ELEMENT +
        2U * MAX_QUEUE_DEPTH * elementBytes;
    const uint64_t minimumBytesPerFeature =
        staticBytesPerFeature +
        MAX_CONVOLUTION_WIDTH *
            maximumDynamicBytesPerFeature;
    int64_t ubCapacity = static_cast<int64_t>(
        availableUb / minimumBytesPerFeature);
    ubCapacity = AlignDown(
        ubCapacity, DMA_FEATURE_ALIGNMENT);

    // Vector repeat strides are encoded in eight FP32 elements with an
    // 8-bit field.  Keep the runtime block inside both that instruction
    // capacity and the actual UB capacity.
    constexpr int64_t strideUnitElements =
        DMA_BLOCK_BYTES / sizeof(float);
    const int64_t vectorStrideCapacity = AlignDown(
        MAX_VECTOR_REPEAT * strideUnitElements,
        DMA_FEATURE_ALIGNMENT);
    int64_t maxFeatureBlock =
        ubCapacity < vectorStrideCapacity ?
            ubCapacity : vectorStrideCapacity;
    return maxFeatureBlock;
}

static int64_t ChooseDimBlock(int64_t dim, int64_t batch,
                              int64_t totalTokens, int64_t coreNum,
                              bool vectorLayout, uint64_t ubSize,
                              uint64_t elementBytes)
{
    const int64_t maxFeatureBlock =
        ComputeMaxFeatureBlock(ubSize, elementBytes);
    if (maxFeatureBlock < DMA_FEATURE_ALIGNMENT) {
        return 0;
    }
    if (!vectorLayout || batch <= 0 || coreNum <= 0) {
        return BalanceFeatureBlock(dim, maxFeatureBlock);
    }
    const int64_t contiguousLimit =
        maxFeatureBlock < MAX_CONTIGUOUS_ROW_BLOCK ?
            maxFeatureBlock : MAX_CONTIGUOUS_ROW_BLOCK;
    if (dim <= contiguousLimit) {
        return dim;
    }
    const int64_t avgSeqLen = CeilDiv(totalTokens, batch);
    // Once a task contains enough rows to amortize parameter setup, native
    // 64-lane fragments maximize Vector utilization and expose token-level
    // parallelism.  This decision is independent of a concrete shape.
    if (avgSeqLen >= MIN_TOKEN_ROWS_PER_TASK) {
        const int64_t vectorBlock =
            maxFeatureBlock < VECTOR_FP32_LANES ?
                maxFeatureBlock : VECTOR_FP32_LANES;
        return BalanceFeatureBlock(dim, vectorBlock);
    }

    // For short sequences, first try the largest UB-efficient feature block.
    // Split into at most three Vector fragments only when the wide block would
    // leave the device under-occupied.
    const int64_t wideBlock =
        BalanceFeatureBlock(dim, maxFeatureBlock);
    const int64_t wideTaskCount = batch * CeilDiv(dim, wideBlock);
    if (wideTaskCount >= coreNum) {
        return wideBlock;
    }
    return BalanceFeatureBlock(dim, contiguousLimit);
}

static int64_t ComputeTokenTileRows(
    uint64_t ubSize, int64_t dimBlock,
    int64_t inputQueueDepth, int64_t outputQueueDepth,
    uint64_t elementBytes)
{
    const uint64_t availableUb =
        ubSize > UB_GUARD_BYTES ? ubSize - UB_GUARD_BYTES : 0U;
    const uint64_t staticBytesPerFeature =
        STATIC_FP32_BYTES_PER_FEATURE +
        STATIC_SCALAR_ROWS_PER_FEATURE *
            elementBytes;
    const uint64_t staticBytes =
        static_cast<uint64_t>(dimBlock) *
            staticBytesPerFeature;
    const uint64_t dynamicBytesPerElement =
        TILE_BASE_BYTES_PER_ELEMENT +
        static_cast<uint64_t>(
            inputQueueDepth + outputQueueDepth) *
            elementBytes;
    if (availableUb <= staticBytes ||
        dimBlock <= 0 || dynamicBytesPerElement == 0U) {
        return 0;
    }
    int64_t rows = static_cast<int64_t>(
        (availableUb - staticBytes) /
        (static_cast<uint64_t>(dimBlock) *
            dynamicBytesPerElement));
    return rows;
}

static uint64_t ComputeSingleRepeatFeatureUbBytes(
    int64_t rows, int64_t width, uint64_t elementBytes)
{
    const uint64_t featureBlock =
        static_cast<uint64_t>(VECTOR_FP32_LANES);
    const uint64_t sourceRows =
        static_cast<uint64_t>(rows + width - 1);
    const uint64_t inputSlotRows =
        sourceRows >
                static_cast<uint64_t>(width + 1) ?
            sourceRows :
            static_cast<uint64_t>(width + 1);
    const uint64_t outputRows =
        static_cast<uint64_t>(rows);
    const uint64_t sourceElements =
        SaturatingMultiply(sourceRows, featureBlock);
    const uint64_t inputSlotElements =
        SaturatingMultiply(
            inputSlotRows, featureBlock);
    const uint64_t outputElements =
        SaturatingMultiply(outputRows, featureBlock);
    const uint64_t parameterElements =
        SaturatingMultiply(
            static_cast<uint64_t>(width + 1),
            featureBlock);

    // CausalConv1dUpdateSingleRepeatFeature owns two BF16 source queue
    // slots, one BF16 output slot, one FP32 source window, one FP32 result
    // window, and one FP32 [weight, bias] parameter buffer.
    uint64_t requiredBytes =
        SaturatingMultiply(
            inputSlotElements,
            2U * elementBytes);
    requiredBytes = SaturatingAdd(
        requiredBytes,
        SaturatingMultiply(
            outputElements, elementBytes));
    requiredBytes = SaturatingAdd(
        requiredBytes,
        SaturatingMultiply(
            sourceElements, sizeof(float)));
    requiredBytes = SaturatingAdd(
        requiredBytes,
        SaturatingMultiply(
            outputElements, sizeof(float)));
    requiredBytes = SaturatingAdd(
        requiredBytes,
        SaturatingMultiply(
            parameterElements, sizeof(float)));
    return requiredBytes;
}

static int64_t GetPadSlotId(gert::TilingContext* context)
{
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return -1;
    }
    const int64_t* padSlotId = attrs->GetAttrPointer<int64_t>(1);
    return padSlotId == nullptr ? -1 : *padSlotId;
}

static int64_t GetActivationFlag(gert::TilingContext* context)
{
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return 0;
    }
    const char* activation = attrs->GetAttrPointer<char>(0);
    return IsSiluLike(activation) ? 1 : 0;
}

static ge::graphStatus CausalConv1dUpdateTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0U;
    uint64_t l2Size = 0U;
    int64_t coreNum = 0;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, l2Size, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);
    (void)ubSize;

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    CausalConv1dUpdateTilingData* tiling = context->GetTilingData<CausalConv1dUpdateTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const gert::StorageShape* xStorageShape = context->GetInputShape(0);
    const gert::StorageShape* convStateStorageShape = context->GetInputShape(1);
    const gert::StorageShape* weightStorageShape = context->GetInputShape(2);
    const gert::StorageShape* biasStorageShape = context->GetInputShape(3);
    const gert::StorageShape* queryStartLocStorageShape = context->GetInputShape(4);
    const gert::StorageShape* numAcceptedTokensStorageShape = context->GetInputShape(5);
    const gert::StorageShape* convStateIndicesStorageShape = context->GetInputShape(6);
    OP_CHECK_IF(!HasTensorShape(xStorageShape), OP_LOGE(context, "x shape is invalid"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(!HasTensorShape(convStateStorageShape), OP_LOGE(context, "conv_state shape is invalid"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(!HasTensorShape(weightStorageShape), OP_LOGE(context, "weight shape is invalid"), return ge::GRAPH_FAILED);

    const gert::Shape& xShape = xStorageShape->GetStorageShape();
    const gert::Shape& convStateShape = convStateStorageShape->GetStorageShape();
    const gert::Shape& weightShape = weightStorageShape->GetStorageShape();
    OP_CHECK_IF(xShape.GetDimNum() != 2 && xShape.GetDimNum() != 3,
        OP_LOGE(context, "x must be 2D or 3D"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(convStateShape.GetDimNum() != 3,
        OP_LOGE(context, "conv_state must be 3D"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(weightShape.GetDimNum() != 2, OP_LOGE(context, "weight must be 2D"), return ge::GRAPH_FAILED);

    const bool hasBias = HasTensorShape(biasStorageShape);
    const bool hasQueryStartLoc = HasTensorShape(queryStartLocStorageShape);
    const bool rawHasNumAcceptedTokens = HasTensorShape(numAcceptedTokensStorageShape);
    const bool hasConvStateIndices = HasTensorShape(convStateIndicesStorageShape);

    const int64_t xDimNum = static_cast<int64_t>(xShape.GetDimNum());
    const int64_t dim = xDimNum == 3 ? xShape.GetDim(2) : xShape.GetDim(1);
    int64_t batch = 1;
    int64_t seqLen = 1;
    int64_t totalTokens = 0;
    if (hasQueryStartLoc) {
        const int64_t queryLen = GetDim(queryStartLocStorageShape, 0, 1);
        batch = queryLen > 0 ? queryLen - 1 : 0;
        totalTokens = xShape.GetDim(0);
    } else if (xDimNum == 3) {
        batch = xShape.GetDim(0);
        seqLen = xShape.GetDim(1);
        totalTokens = batch * seqLen;
    } else {
        batch = xShape.GetDim(0);
        seqLen = 1;
        totalTokens = batch;
    }

    OP_CHECK_IF(batch <= 0 || totalTokens <= 0 || dim <= 0,
        OP_LOGE(context, "invalid x-derived shape"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(dim % 16 != 0, OP_LOGE(context, "dim must be divisible by 16"), return ge::GRAPH_FAILED);

    int64_t weightLayout = 0;
    int64_t width = 0;
    if (weightShape.GetDim(1) == dim) {
        weightLayout = 0;
        width = weightShape.GetDim(0);
    } else if (weightShape.GetDim(0) == dim) {
        weightLayout = 1;
        width = weightShape.GetDim(1);
    } else {
        OP_LOGE(context, "weight dim mismatch");
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(width < 2 || width > 4, OP_LOGE(context, "width must be 2, 3 or 4"), return ge::GRAPH_FAILED);

    int64_t stateLayout = 0;
    int64_t stateLen = 0;
    if (convStateShape.GetDim(2) == dim) {
        stateLayout = 0;
        stateLen = convStateShape.GetDim(1);
    } else if (convStateShape.GetDim(1) == dim) {
        stateLayout = 1;
        stateLen = convStateShape.GetDim(2);
    } else {
        OP_LOGE(context, "conv_state dim mismatch");
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(stateLen < width - 1,
        OP_LOGE(context, "conv_state state_len is too short"), return ge::GRAPH_FAILED);

    auto inputDesc = context->GetInputDesc(0);
    const uint64_t elementBytes =
        inputDesc != nullptr &&
            inputDesc->GetDataType() == ge::DT_FLOAT ?
            sizeof(float) : BF16_BYTES;
    uint64_t stateBytes = SaturatingMultiply(
        static_cast<uint64_t>(
            convStateShape.GetDim(0)),
        static_cast<uint64_t>(stateLen));
    stateBytes = SaturatingMultiply(
        stateBytes, static_cast<uint64_t>(dim));
    stateBytes = SaturatingMultiply(
        stateBytes, elementBytes);
    const bool stateCacheFitsL2 =
        l2Size > 0 && stateBytes <= l2Size;

    const bool contiguousFeatureLayout =
        stateLayout == 0 && weightLayout == 0;
    const bool vectorLayout = contiguousFeatureLayout &&
        (hasQueryStartLoc || xDimNum == 3);
    const int64_t useActivation = GetActivationFlag(context);
    const int64_t avgSeqLen = CeilDiv(totalTokens, batch);
    int64_t dimBlock = ChooseDimBlock(
        dim, batch, totalTokens, coreNum,
        vectorLayout, ubSize, elementBytes);
    OP_CHECK_IF(
        dimBlock < DMA_FEATURE_ALIGNMENT,
        OP_LOGE(context,
            "UB capacity is insufficient for one aligned feature block"),
        return ge::GRAPH_FAILED);
    const bool useStateSafeFeatureSchedule =
        contiguousFeatureLayout && hasConvStateIndices &&
        avgSeqLen <= MAX_SUPPORTED_SEQUENCE_LENGTH;
    const int64_t packedRowsPerVector =
        dim < VECTOR_FP32_LANES &&
        VECTOR_FP32_LANES % dim == 0 ?
            VECTOR_FP32_LANES / dim : 1;
    const uint64_t featureRowBytes =
        static_cast<uint64_t>(dim) * elementBytes;
    // Packing remains profitable while at least two aligned feature rows fit
    // one FP32 Vector instruction.  BF16 rows of 16 and 32 elements require
    // one and two DMA blocks respectively; both are naturally aligned and
    // keep the parameter replication stride inside one Vector lane.
    const bool compactDmaFeatureRow =
        featureRowBytes <= 2U * DMA_BLOCK_BYTES;
    const int64_t packedComputePasses =
        width + (useActivation != 0 ?
            SILU_EQUIVALENT_VECTOR_PASSES : 0);
    const int64_t packedTargetVectorGroups =
        CeilDiv((MAX_VECTOR_REPEAT + 1) * width,
            packedComputePasses);
    const int64_t packedTargetRowsPerShard =
        packedTargetVectorGroups *
            packedRowsPerVector;
    const int64_t packedUsefulBlocks =
        CeilDiv(avgSeqLen,
            packedTargetRowsPerShard);
    const int64_t packedCompleteWaveBlocks =
        coreNum / batch;
    const int64_t packedCompleteWaveTasks =
        packedCompleteWaveBlocks * batch;
    const bool packedCompleteWaveOccupancySufficient =
        packedCompleteWaveBlocks > 0 &&
        packedCompleteWaveTasks *
                MIN_CORE_OCCUPANCY_DENOMINATOR >=
            coreNum *
                MIN_CORE_OCCUPANCY_NUMERATOR;
    const int64_t packedOccupancyBlocks =
        packedCompleteWaveOccupancySufficient ?
            packedCompleteWaveBlocks :
            CeilDiv(coreNum, batch);
    const int64_t packedTokenBlocks =
        packedOccupancyBlocks < packedUsefulBlocks ?
            packedOccupancyBlocks :
            packedUsefulBlocks;
    const int64_t packedTaskCount =
        batch * packedTokenBlocks;
    const int64_t packedWaveCount =
        CeilDiv(packedTaskCount, coreNum);
    const bool packedWaveOccupancySufficient =
        packedTaskCount <= coreNum ||
        packedTaskCount % coreNum == 0 ||
        packedTaskCount *
                MIN_CORE_OCCUPANCY_DENOMINATOR >=
            packedWaveCount * coreNum *
                MIN_CORE_OCCUPANCY_NUMERATOR;
    // Four-way row packing has enough lane reuse to amortize an uneven final
    // wave.  Two-way packing additionally requires both a useful reduction
    // in Vector passes and balanced AIV waves.
    const bool packedWorkEfficient =
        packedRowsPerVector >= 4 ||
        (packedComputePasses *
                (packedRowsPerVector - 1) >=
            2 * packedRowsPerVector &&
            packedWaveOccupancySufficient);
    const bool usePackedAlignedVarLen =
        vectorLayout && xDimNum == 2 && hasQueryStartLoc &&
        packedRowsPerVector >= 2 &&
        compactDmaFeatureRow &&
        packedWorkEfficient &&
        stateLen >= width - 1 &&
        rawHasNumAcceptedTokens && hasBias &&
        !useStateSafeFeatureSchedule;
    const int64_t dimBlockNum = CeilDiv(dim, dimBlock);
    const int64_t historyLen = width - 1;
    const int64_t candidateOutputQueueDepth =
        dimBlock >= VECTOR_DIM_BLOCK ? 1 : 2;
    const int64_t candidateTileRows = ComputeTokenTileRows(
        ubSize, dimBlock, 2, candidateOutputQueueDepth,
        elementBytes);
    int64_t candidateOutputRows =
        candidateTileRows - historyLen;
    if (candidateOutputRows < 1) {
        candidateOutputRows = 1;
    }
    // Double buffering is useful only when a task has another UB tile to
    // prefetch.  Both the capacity and the decision come from the actual UB
    // footprint rather than a sequence-length catalog.
    const int64_t queueDepth =
        vectorLayout &&
        dimBlock <= MAX_CONTIGUOUS_ROW_BLOCK &&
        avgSeqLen > candidateOutputRows ? 2 : 1;
    const int64_t outputQueueDepth =
        queueDepth > 1 && dimBlock >= VECTOR_DIM_BLOCK ?
            1 : queueDepth;
    const int64_t tokenTileRows = ComputeTokenTileRows(
        ubSize, dimBlock, queueDepth, outputQueueDepth,
        elementBytes);
    OP_CHECK_IF(
        tokenTileRows <= historyLen,
        OP_LOGE(context,
            "UB capacity is insufficient for convolution history and output"),
        return ge::GRAPH_FAILED);
    const bool useLargeRepeatTile =
        vectorLayout && tokenTileRows > MAX_VECTOR_REPEAT;

    // A 256-column BF16 row is consumed as four native 64-column Vector
    // planes.  Derive the tile height from the exact UB footprint:
    // two input slots, two FP32 plane workspaces, one BF16 rounding arena,
    // and the width-2 parameter cache.
    constexpr int64_t QUAD_PLANE_FEATURES =
        4 * VECTOR_FP32_LANES;
    constexpr uint64_t QUAD_PLANE_STATIC_BYTES = 4352U;
    constexpr uint64_t QUAD_PLANE_BYTES_PER_ROW = 1664U;
    constexpr uint64_t QUAD_PLANE_UB_RESERVE = 512U;
    int64_t quadPlaneTileRows = 0;
    if (ubSize >
        QUAD_PLANE_UB_RESERVE +
            QUAD_PLANE_STATIC_BYTES) {
        quadPlaneTileRows = static_cast<int64_t>(
            (ubSize - QUAD_PLANE_UB_RESERVE -
                QUAD_PLANE_STATIC_BYTES) /
            QUAD_PLANE_BYTES_PER_ROW);
    }
    // The source Cast repeats over output rows plus the width-2 history row.
    // Keep that combined repeat count representable in the 8-bit field.
    constexpr int64_t QUAD_PLANE_MAX_OUTPUT_ROWS =
        MAX_VECTOR_REPEAT - 1;
    if (quadPlaneTileRows >
        QUAD_PLANE_MAX_OUTPUT_ROWS) {
        quadPlaneTileRows =
            QUAD_PLANE_MAX_OUTPUT_ROWS;
    }
    const int64_t quadPlaneFeatureBlocks =
        dim % QUAD_PLANE_FEATURES == 0 ?
            dim / QUAD_PLANE_FEATURES : 0;
    const int64_t quadPlaneFullOccupancyGroups =
        quadPlaneFeatureBlocks > 0 ?
            CeilDiv(coreNum,
                quadPlaneFeatureBlocks) : 0;
    const bool quadPlaneStatefulFamily =
        !rawHasNumAcceptedTokens &&
        !hasConvStateIndices &&
        avgSeqLen <= MAX_SUPPORTED_SEQUENCE_LENGTH;
    const bool quadPlaneStreamingFamily =
        rawHasNumAcceptedTokens &&
        hasConvStateIndices &&
        avgSeqLen > MAX_SUPPORTED_SEQUENCE_LENGTH;
    const int64_t quadPlaneGroupCount =
        quadPlaneStatefulFamily &&
            quadPlaneFullOccupancyGroups > batch ?
            batch : quadPlaneFullOccupancyGroups;
    const int64_t quadPlaneTaskCount =
        quadPlaneFeatureBlocks *
            quadPlaneGroupCount;
    const int64_t quadPlaneWaveCount =
        quadPlaneTaskCount > 0 ?
            CeilDiv(quadPlaneTaskCount,
                coreNum) : 0;
    const bool quadPlaneOccupancySufficient =
        quadPlaneTaskCount > 0 &&
        quadPlaneTaskCount *
                MIN_CORE_OCCUPANCY_DENOMINATOR >=
            quadPlaneWaveCount * coreNum *
                MIN_CORE_OCCUPANCY_NUMERATOR;
    const int64_t quadPlaneRowsPerGroup =
        quadPlaneGroupCount > 0 ?
            CeilDiv(totalTokens,
                quadPlaneGroupCount) : 0;
    const bool useQuadPlaneSilu =
        vectorLayout && xDimNum == 2 &&
        hasQueryStartLoc &&
        useActivation != 0 && width == 2 &&
        hasBias &&
        (quadPlaneStatefulFamily ||
            quadPlaneStreamingFamily) &&
        quadPlaneFeatureBlocks > 0 &&
        quadPlaneTileRows > width - 1 &&
        quadPlaneRowsPerGroup >=
            MIN_TOKEN_ROWS_PER_TASK &&
        quadPlaneOccupancySufficient;

    // Pair two native Vector planes into one 128-column GM transfer when the
    // native fragments cover the Vector cores and the exact UB footprint
    // fits.  The long streaming family additionally requires its live working
    // set to exceed the L2 capacity; legal short sequences use sequence-owned
    // state updates and keep output cache policy capacity-driven.
    constexpr int64_t PAIRED_FEATURES =
        2 * VECTOR_FP32_LANES;
    constexpr uint64_t PAIRED_WORK_BYTES_PER_SOURCE_ROW = 512U;
    constexpr uint64_t PAIRED_QUEUE_BYTES_PER_SLOT_ROW = 512U;
    constexpr uint64_t PAIRED_PARAMETER_BYTES =
        5U * PAIRED_FEATURES * sizeof(float);
    uint64_t streamingWorkingBytes =
        SaturatingMultiply(
            static_cast<uint64_t>(totalTokens),
            static_cast<uint64_t>(dim));
    streamingWorkingBytes =
        SaturatingMultiply(
            streamingWorkingBytes,
            elementBytes);
    streamingWorkingBytes =
        SaturatingMultiply(
            streamingWorkingBytes, 2U);
    const int64_t activeCacheLines =
        convStateShape.GetDim(0) < batch ?
            convStateShape.GetDim(0) : batch;
    uint64_t activeStateBytes =
        SaturatingMultiply(
            static_cast<uint64_t>(activeCacheLines),
            static_cast<uint64_t>(stateLen));
    activeStateBytes = SaturatingMultiply(
        activeStateBytes,
        static_cast<uint64_t>(dim));
    activeStateBytes = SaturatingMultiply(
        activeStateBytes, elementBytes);
    streamingWorkingBytes =
        SaturatingAdd(
            streamingWorkingBytes,
            activeStateBytes);
    const bool streamingWorkingSetExceedsL2 =
        l2Size > 0 &&
        streamingWorkingBytes > l2Size;
    const int64_t pairedFeatureBlocks =
        dim % PAIRED_FEATURES == 0 ?
            dim / PAIRED_FEATURES : 0;
    // Pairing halves the number of independently schedulable native
    // 64-lane feature fragments.  Use it only when those native fragments
    // already cover all Vector cores; otherwise sequence grouping merely
    // recreates occupancy while adding paired-plane setup overhead.
    const bool pairedNativeFeatureCoverage =
        2 * pairedFeatureBlocks >= coreNum;
    const int64_t pairedGroupCount =
        pairedFeatureBlocks > 0 ?
            coreNum / GreatestCommonDivisor(
                coreNum,
                pairedFeatureBlocks) : 0;
    const int64_t pairedTaskCount =
        pairedFeatureBlocks *
            pairedGroupCount;
    const int64_t pairedInputSlotRows =
        tokenTileRows > MAX_CONVOLUTION_WIDTH + 1 ?
            tokenTileRows :
            MAX_CONVOLUTION_WIDTH + 1;
    uint64_t pairedUbBytes =
        SaturatingMultiply(
            static_cast<uint64_t>(
                tokenTileRows),
            PAIRED_WORK_BYTES_PER_SOURCE_ROW);
    pairedUbBytes = SaturatingAdd(
        pairedUbBytes,
        SaturatingMultiply(
            static_cast<uint64_t>(
                pairedInputSlotRows),
            PAIRED_QUEUE_BYTES_PER_SLOT_ROW));
    pairedUbBytes = SaturatingAdd(
        pairedUbBytes,
        PAIRED_PARAMETER_BYTES);
    pairedUbBytes = SaturatingAdd(
        pairedUbBytes,
        SaturatingMultiply(
            3U,
            static_cast<uint64_t>(AlignUp(
                batch *
                    static_cast<int64_t>(
                        sizeof(int32_t)),
                DMA_BLOCK_BYTES))));
    const bool pairedStatefulFamily =
        rawHasNumAcceptedTokens &&
        !hasConvStateIndices &&
        avgSeqLen <= MAX_SUPPORTED_SEQUENCE_LENGTH &&
        pairedGroupCount > 0 &&
        totalTokens >=
            pairedGroupCount *
                MIN_TOKEN_ROWS_PER_TASK;
    const bool pairedStreamingFamily =
        rawHasNumAcceptedTokens &&
        hasConvStateIndices &&
        avgSeqLen > MAX_SUPPORTED_SEQUENCE_LENGTH &&
        streamingWorkingSetExceedsL2;
    const bool usePairedFeatureNoAct =
        vectorLayout && xDimNum == 2 &&
        hasQueryStartLoc &&
        useActivation == 0 && width == 4 &&
        hasBias &&
        (pairedStatefulFamily ||
            pairedStreamingFamily) &&
        pairedFeatureBlocks > 0 &&
        pairedNativeFeatureCoverage &&
        pairedGroupCount > 0 &&
        pairedGroupCount < batch &&
        pairedTaskCount >= coreNum &&
        pairedTaskCount % coreNum == 0 &&
        pairedUbBytes <= ubSize &&
        tokenTileRows <=
            MAX_VECTOR_REPEAT - historyLen &&
        tokenTileRows > width - 1;

    const int64_t singleRepeatFeatureTasks =
        dim % VECTOR_FP32_LANES == 0 ?
            dim / VECTOR_FP32_LANES : 0;
    const uint64_t singleRepeatFeatureUbBytes =
        ComputeSingleRepeatFeatureUbBytes(
            totalTokens, width, elementBytes);
    const bool singleRepeatFeatureFitsUb =
        ubSize > UB_GUARD_BYTES &&
        singleRepeatFeatureUbBytes <=
            ubSize - UB_GUARD_BYTES;
    // This kernel maps one complete sequence onto native 64-lane feature
    // tasks.  Feature blocks own disjoint cache columns, so ordinary and
    // speculative short sequences can update conv_state without cross-core
    // ownership.  Select the family when either the row repeat or aggregate
    // feature-row work amortizes one task per native Vector fragment.
    const int64_t singleRepeatFeatureWork =
        singleRepeatFeatureTasks * totalTokens;
    const bool singleRepeatFeatureWorkSufficient =
        totalTokens >= MIN_TOKEN_ROWS_PER_TASK ||
        singleRepeatFeatureWork >= coreNum;
    const int64_t singleRepeatAcceptedWindow =
        stateLen - width + 2;
    const bool singleRepeatStatefulFamily =
        totalTokens <=
            MAX_SUPPORTED_SEQUENCE_LENGTH;
    const bool singleRepeatStreamingFamily =
        rawHasNumAcceptedTokens &&
        hasConvStateIndices &&
        totalTokens >
            singleRepeatAcceptedWindow;
    const bool useSingleRepeatFeature =
        inputDesc != nullptr &&
        inputDesc->GetDataType() == ge::DT_BF16 &&
        vectorLayout && xDimNum == 2 &&
        hasQueryStartLoc &&
        batch == 1 &&
        useActivation == 0 &&
        hasBias &&
        (singleRepeatStatefulFamily ||
            singleRepeatStreamingFamily) &&
        totalTokens <= MAX_VECTOR_REPEAT &&
        singleRepeatFeatureTasks > 0 &&
        singleRepeatFeatureWorkSufficient &&
        singleRepeatFeatureFitsUb;

    const int64_t baseTaskNum = batch * dimBlockNum;
    int64_t tokenBlockNum = 1;
    if (vectorLayout &&
        dimBlock <= MAX_CONTIGUOUS_ROW_BLOCK) {
        const int64_t completeWaveBlocks =
            baseTaskNum < coreNum ?
                coreNum / baseTaskNum : 1;
        const int64_t completeWaveTasks =
            completeWaveBlocks * baseTaskNum;
        const bool completeWaveOccupancySufficient =
            completeWaveBlocks > 0 &&
            completeWaveTasks *
                    MIN_CORE_OCCUPANCY_DENOMINATOR >=
                coreNum *
                    MIN_CORE_OCCUPANCY_NUMERATOR;
        // Prefer a single well-filled wave over launching a sparse tail
        // wave. Fall back to ceil division only when the complete wave would
        // leave too much Vector capacity idle.
        const int64_t occupancyBlocks =
            baseTaskNum < coreNum ?
                (completeWaveOccupancySufficient ?
                    completeWaveBlocks :
                    CeilDiv(coreNum, baseTaskNum)) :
                1;
        int64_t rowsPerShard =
            tokenTileRows - historyLen;
        if (rowsPerShard < MIN_TOKEN_ROWS_PER_TASK) {
            rowsPerShard = MIN_TOKEN_ROWS_PER_TASK;
        }
        const int64_t usefulBlocks =
            CeilDiv(avgSeqLen, rowsPerShard);
        tokenBlockNum = occupancyBlocks < usefulBlocks ?
            occupancyBlocks : usefulBlocks;
    }

    // Factor the available Vector cores into feature blocks and token shards.
    const int64_t tokenFeatureShardCount =
        dimBlockNum > 0 ? coreNum / dimBlockNum : 0;
    const int64_t tokenFeatureBlockDim =
        tokenFeatureShardCount * dimBlockNum;
    const bool tokenFeatureOccupancySufficient =
        tokenFeatureBlockDim *
            MIN_CORE_OCCUPANCY_DENOMINATOR >=
        coreNum * MIN_CORE_OCCUPANCY_NUMERATOR;
    const int64_t sequenceShardTaskCount =
        baseTaskNum * tokenBlockNum;
    const bool sequenceShardSingleWave =
        tokenBlockNum > 1 &&
        sequenceShardTaskCount <= coreNum;
    const bool sequenceShardOccupancySufficient =
        sequenceShardSingleWave &&
        sequenceShardTaskCount *
                MIN_CORE_OCCUPANCY_DENOMINATOR >=
            coreNum *
                MIN_CORE_OCCUPANCY_NUMERATOR;
    const int64_t sequenceShardVectorFragments =
        CeilDiv(dimBlock, VECTOR_FP32_LANES);
    const int64_t sequenceShardRowWork =
        sequenceShardVectorFragments *
            packedComputePasses;
    const int64_t sequenceLocalAmortizationWork =
        MAX_CONVOLUTION_WIDTH +
            SILU_EQUIVALENT_VECTOR_PASSES;
    // Sequence-local tasks avoid metadata search and cross-sequence control,
    // but only amortize their replicated setup when each row carries at
    // least one full convolution-plus-activation unit of Vector work.
    const bool sequenceLocalWorkSufficient =
        sequenceShardRowWork >=
            sequenceLocalAmortizationWork;
    const bool useTokenFeatureShards =
        vectorLayout && xDimNum == 2 && hasQueryStartLoc &&
        rawHasNumAcceptedTokens && hasBias &&
        !useStateSafeFeatureSchedule &&
        !usePackedAlignedVarLen &&
        !(sequenceShardOccupancySufficient &&
            sequenceLocalWorkSufficient) &&
        tokenFeatureShardCount > 0 &&
        tokenFeatureOccupancySufficient &&
        totalTokens >=
            tokenFeatureShardCount * MIN_TOKEN_ROWS_PER_TASK;
    if (useTokenFeatureShards) {
        tokenBlockNum = 1;
    }
    if (useStateSafeFeatureSchedule) {
        tokenBlockNum = 1;
    }
    if (usePackedAlignedVarLen) {
        tokenBlockNum = packedTokenBlocks;
        if (tokenBlockNum < 1) {
            tokenBlockNum = 1;
        }
    }
    const int64_t sequenceGroupCount =
        coreNum / GreatestCommonDivisor(coreNum, dimBlockNum);
    const bool useSequenceGroups = vectorLayout &&
        rawHasNumAcceptedTokens && hasBias &&
        !useStateSafeFeatureSchedule &&
        !useTokenFeatureShards &&
        !usePackedAlignedVarLen &&
        stateCacheFitsL2 &&
        2 * dimBlockNum >= coreNum &&
        sequenceGroupCount < batch &&
        totalTokens >=
            sequenceGroupCount * MIN_TOKEN_ROWS_PER_TASK;
    const int64_t genericTaskNum =
        useStateSafeFeatureSchedule ? baseTaskNum :
            (useTokenFeatureShards ? tokenFeatureBlockDim :
                (useSequenceGroups ? sequenceGroupCount * dimBlockNum :
                    baseTaskNum * tokenBlockNum));
    const int64_t plannedRowsPerTokenShard =
        useTokenFeatureShards ?
            CeilDiv(totalTokens,
                tokenFeatureShardCount) :
            (useSequenceGroups ?
                CeilDiv(totalTokens,
                    sequenceGroupCount) :
                CeilDiv(avgSeqLen,
                    tokenBlockNum));
    const int64_t singleDepthTileRows =
        ComputeTokenTileRows(
            ubSize, dimBlock, 1, 1,
            elementBytes);
    const int64_t singleDepthOutputRows =
        singleDepthTileRows - historyLen;
    // Re-evaluate buffering after the final task geometry is known. If one
    // queue slot already holds the complete shard, double buffering cannot
    // overlap a second tile and only reduces usable UB capacity.
    const bool finalShardFitsSingleDepth =
        singleDepthOutputRows > 0 &&
        plannedRowsPerTokenShard <=
            singleDepthOutputRows;
    const bool usesDedicatedSchedule =
        useSingleRepeatFeature ||
        usePackedAlignedVarLen ||
        useQuadPlaneSilu ||
        usePairedFeatureNoAct;
    const int64_t scheduledQueueDepth =
        !usesDedicatedSchedule &&
            finalShardFitsSingleDepth ?
            1 : queueDepth;
    const int64_t scheduledOutputQueueDepth =
        !usesDedicatedSchedule &&
            finalShardFitsSingleDepth ?
            1 : outputQueueDepth;
    const int64_t scheduledTokenTileRows =
        !usesDedicatedSchedule &&
            finalShardFitsSingleDepth ?
            singleDepthTileRows :
            tokenTileRows;
    const int64_t taskNum =
        useSingleRepeatFeature ?
            singleRepeatFeatureTasks :
            (useQuadPlaneSilu ?
                quadPlaneTaskCount :
                (usePairedFeatureNoAct ?
                    pairedTaskCount :
                    genericTaskNum));
    int64_t blockDim = taskNum < coreNum ? taskNum : coreNum;
    if (useSingleRepeatFeature ||
        useQuadPlaneSilu ||
        usePairedFeatureNoAct) {
        blockDim = taskNum < coreNum ?
            taskNum : coreNum;
    } else if (useTokenFeatureShards) {
        blockDim = tokenFeatureBlockDim;
    }
    // num_accepted_tokens is already an optional API input with a defined
    // contract; carry it through independently of the concrete shape.
    const bool enableSpecDecoding = rawHasNumAcceptedTokens;
    uint64_t inputOutputBytes = SaturatingMultiply(
        static_cast<uint64_t>(totalTokens),
        static_cast<uint64_t>(dim));
    inputOutputBytes = SaturatingMultiply(
        inputOutputBytes, elementBytes);
    inputOutputBytes = SaturatingMultiply(
        inputOutputBytes, 2U);
    uint64_t parameterBytes = SaturatingMultiply(
        static_cast<uint64_t>(
            width + (hasBias ? 1 : 0)),
        static_cast<uint64_t>(dim));
    parameterBytes = SaturatingMultiply(
        parameterBytes, elementBytes);
    uint64_t metadataElements = 0U;
    if (hasQueryStartLoc) {
        metadataElements = SaturatingAdd(
            static_cast<uint64_t>(batch), 1U);
    }
    if (rawHasNumAcceptedTokens) {
        metadataElements = SaturatingAdd(
            metadataElements,
            static_cast<uint64_t>(batch));
    }
    if (hasConvStateIndices) {
        metadataElements = SaturatingAdd(
            metadataElements,
            static_cast<uint64_t>(batch));
    }
    const uint64_t metadataBytes =
        SaturatingMultiply(
            metadataElements, sizeof(int32_t));
    // Output is write-once while x and conv_state are still live.  Bypass
    // output allocation only when that complete working set cannot reside in
    // the L2 capacity reported by the current platform.
    const bool bypassOutputCache =
        l2Size > 0 &&
        SaturatingAdd(
            SaturatingAdd(inputOutputBytes, stateBytes),
            SaturatingAdd(
                parameterBytes, metadataBytes)) >
            l2Size;

    tiling->totalNum = totalTokens * dim;
    tiling->blockFactor =
        useQuadPlaneSilu ?
            totalTokens / quadPlaneGroupCount :
            (taskNum + blockDim - 1) / blockDim;
    tiling->ubFactor =
        useSingleRepeatFeature ?
            VECTOR_FP32_LANES :
            (useQuadPlaneSilu ?
                QUAD_PLANE_FEATURES :
                (usePairedFeatureNoAct ?
                    PAIRED_FEATURES :
                    dimBlock));
    tiling->taskNum = taskNum;
    tiling->xDimNum = xDimNum;
    tiling->batch = batch;
    tiling->totalTokens = totalTokens;
    tiling->seqLen = seqLen;
    tiling->dim = dim;
    tiling->cacheLines = convStateShape.GetDim(0);
    tiling->stateLen = stateLen;
    tiling->width = width;
    tiling->dimBlockNum =
        useSingleRepeatFeature ?
            singleRepeatFeatureTasks :
            (useQuadPlaneSilu ?
                quadPlaneFeatureBlocks :
                (usePairedFeatureNoAct ?
                    pairedFeatureBlocks :
                    dimBlockNum));
    tiling->tokenBlockNum =
        useSingleRepeatFeature ?
            1 :
            (useQuadPlaneSilu ?
                quadPlaneGroupCount :
                (usePairedFeatureNoAct ?
                    pairedGroupCount :
                    tokenBlockNum));
    tiling->tokenTileRows =
        useSingleRepeatFeature ?
            totalTokens :
            (useQuadPlaneSilu ?
                quadPlaneTileRows :
                scheduledTokenTileRows);
    tiling->queueDepth =
        useSingleRepeatFeature ||
            useQuadPlaneSilu ||
            usePairedFeatureNoAct ?
            2 : scheduledQueueDepth;
    tiling->outputQueueDepth =
        useSingleRepeatFeature ||
            useQuadPlaneSilu ||
            usePairedFeatureNoAct ?
            1 : scheduledOutputQueueDepth;
    tiling->hasBias = hasBias ? 1 : 0;
    tiling->hasQueryStartLoc = hasQueryStartLoc ? 1 : 0;
    tiling->hasNumAcceptedTokens = enableSpecDecoding ? 1 : 0;
    tiling->hasConvStateIndices = hasConvStateIndices ? 1 : 0;
    tiling->useActivation = useActivation;
    tiling->padSlotId = GetPadSlotId(context);
    tiling->stateLayout = stateLayout;
    tiling->weightLayout = weightLayout;
    tiling->bypassOutputCache =
        bypassOutputCache ? 1 : 0;
    tiling->scheduleMode =
        useStateSafeFeatureSchedule ? 2 :
            (useTokenFeatureShards ? 1 :
                (useSequenceGroups ? 3 : 0));

    context->SetBlockDim(blockDim);

    uint64_t tilingKey;
    if (inputDesc != nullptr && (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16)) {
        tilingKey = GET_TPL_TILING_KEY(CAUSALCONV1DUPDATE_TPL_SCH_MODE_0);
        if (useLargeRepeatTile) {
            tilingKey = GET_TPL_TILING_KEY(CAUSALCONV1DUPDATE_TPL_SCH_MODE_2);
        }
        if (useSingleRepeatFeature &&
            inputDesc->GetDataType() == ge::DT_BF16) {
            tilingKey = GET_TPL_TILING_KEY(CAUSALCONV1DUPDATE_TPL_SCH_MODE_3);
        }
        if (usePackedAlignedVarLen &&
            inputDesc->GetDataType() == ge::DT_BF16) {
            tilingKey =
                packedRowsPerVector >= 4 ?
                    GET_TPL_TILING_KEY(
                        CAUSALCONV1DUPDATE_TPL_SCH_MODE_4) :
                    GET_TPL_TILING_KEY(
                        CAUSALCONV1DUPDATE_TPL_SCH_MODE_7);
        }
        if (usePairedFeatureNoAct &&
            inputDesc->GetDataType() == ge::DT_BF16) {
            tilingKey = GET_TPL_TILING_KEY(CAUSALCONV1DUPDATE_TPL_SCH_MODE_5);
        }
        if (useQuadPlaneSilu &&
            inputDesc->GetDataType() == ge::DT_BF16) {
            tilingKey = GET_TPL_TILING_KEY(CAUSALCONV1DUPDATE_TPL_SCH_MODE_6);
        }
    } else {
        tilingKey = GET_TPL_TILING_KEY(CAUSALCONV1DUPDATE_TPL_SCH_MODE_1);
    }

    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForCausalConv1dUpdate([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct CausalConv1dUpdateCompileInfo {};

IMPL_OP_OPTILING(CausalConv1dUpdate).Tiling(CausalConv1dUpdateTilingFunc).TilingParse<CausalConv1dUpdateCompileInfo>(TilingParseForCausalConv1dUpdate);

} // namespace optiling
