/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file batch_norm3_d_tiling.cpp
 * \brief BatchNorm3D tiling for NCDHW tensors.
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/batch_norm3_d_tiling_data.h"
#include "../op_kernel/batch_norm3_d_tiling_key.h"

#include <cmath>
#include <cstdint>
#include <limits>

namespace optiling {

namespace {

constexpr uint32_t WORKSPACE_SIZE = 0U;
constexpr uint64_t UB_SAFETY_BYTES = 8192U;
constexpr uint32_t SINGLE_IO_QUEUE_BUFFER_COUNT = 2U;
constexpr uint32_t DOUBLE_IO_QUEUE_BUFFER_COUNT = 4U;
constexpr uint32_t COMPUTE_BUFFER_COUNT = 2U;
constexpr uint64_t REDUCE_LOCAL_BYTES = 64U;
constexpr int64_t MAX_BATCH_OR_CHANNEL = 4096;
constexpr int64_t MAX_SPATIAL_DIM = 1024;
constexpr uint64_t TINY_STATIC_MAX_ELEMENTS = 64U;
constexpr uint64_t FP32_SCALAR_TINY_MAX_ELEMENTS = 8U;
constexpr int64_t TINY_STATIC_MAX_CHANNELS = 64;
constexpr int64_t PLATFORM_LAUNCH_GRANULARITY = 8;
constexpr uint32_t SCH_MODE_FP16_GENERIC = 0U;
constexpr uint32_t SCH_MODE_FP32_GENERIC = 1U;
constexpr uint32_t SCH_MODE_FP16_TINY = 2U;
constexpr uint32_t SCH_MODE_FP32_TINY = 3U;
constexpr uint32_t SCH_MODE_FP16_RESIDENT = 4U;
constexpr uint32_t SCH_MODE_FP32_RESIDENT = 5U;
constexpr uint32_t SCH_MODE_FP16_LARGE_RESIDENT = 6U;
constexpr uint32_t SCH_MODE_FP32_FULL_PACKED_PIPELINE = 8U;
constexpr uint32_t SCH_MODE_FP32_TINY_BATCHED_CHANNELS = 9U;
constexpr uint32_t SCH_MODE_FP16_MID_RESIDENT = 10U;
constexpr uint32_t SCH_MODE_FP16_LARGE_HALF_AFFINE = 11U;
constexpr uint32_t SCH_MODE_FP32_GENERIC_BATCHED_SIDEBANDS = 12U;
constexpr uint32_t SCH_MODE_FP16_RESIDENT_OVERLAPPED_PARAMETERS = 13U;
constexpr uint32_t SCH_MODE_FP16_RESIDENT_MASKED_PADDING = 14U;
constexpr uint32_t SCH_MODE_FP16_RESIDENT_WIDE_MASKED_PADDING = 15U;
constexpr uint32_t SCH_MODE_FP16_WIDE_PIPELINE = 16U;
constexpr uint64_t FP16_RESIDENT_MAX_ELEMENTS = 27648U;
constexpr uint64_t FP16_COLLAPSED_AFFINE_MIN_ELEMENTS = 8192U;
constexpr uint64_t FP16_LARGE_RESIDENT_MIN_ELEMENTS = 19U * 1024U;
constexpr uint64_t FP16_MID_SCRATCH_MAX_ELEMENTS = 19968U;
constexpr uint64_t FP32_RESIDENT_MAX_ELEMENTS = 8192U;
constexpr uint32_t FP32_LARGE_GENERIC_TILE_ELEMENTS = 12288U;
constexpr size_t X_INPUT_INDEX = 0U;
constexpr size_t SCALE_INPUT_INDEX = 1U;
constexpr size_t OFFSET_INPUT_INDEX = 2U;
constexpr size_t EPSILON_ATTR_INDEX = 0U;
constexpr size_t SPATIAL_DIM_BEGIN = 2U;
constexpr size_t NCDHW_DIM_COUNT = 5U;
constexpr uint32_t g_tileCandidates[] = {8192U, 4096U, 2048U};

bool SafeMultiply(uint64_t lhs, uint64_t rhs, uint64_t &result)
{
    if (rhs != 0U && lhs > std::numeric_limits<uint64_t>::max() / rhs) {
        return false;
    }
    result = lhs * rhs;
    return true;
}

bool IsPositiveShape(const gert::Shape &shape)
{
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        if (shape.GetDim(i) <= 0) {
            return false;
        }
    }
    return true;
}

ge::graphStatus GetPlatformInfo(
    gert::TilingContext *context, uint64_t &ubSize, int64_t &coreNum)
{
    fe::PlatFormInfos *platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    coreNum = platform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0,
        OP_LOGE(context, "AIV core number must be positive"),
        return ge::GRAPH_FAILED);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0U,
        OP_LOGE(context, "UB size must be positive"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SetWorkspace(gert::TilingContext *context)
{
    size_t *workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = WORKSPACE_SIZE;
    return ge::GRAPH_SUCCESS;
}

uint32_t SelectTileElements(uint64_t ubSize, uint32_t xTypeBytes)
{
    const uint32_t ioQueueBufferCount = xTypeBytes == sizeof(uint16_t) ?
        DOUBLE_IO_QUEUE_BUFFER_COUNT : SINGLE_IO_QUEUE_BUFFER_COUNT;
    for (uint32_t tile : g_tileCandidates) {
        const uint64_t required = static_cast<uint64_t>(ioQueueBufferCount * tile * xTypeBytes) +
            static_cast<uint64_t>(COMPUTE_BUFFER_COUNT * tile * sizeof(float)) +
            REDUCE_LOCAL_BYTES + UB_SAFETY_BYTES;
        if (required <= ubSize) {
            return tile;
        }
    }
    return 0U;
}

} // namespace

static ge::graphStatus BatchNorm3DTilingFunc(gert::TilingContext *context)
{
    uint64_t ubSize = 0U;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "failed to query platform information"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(SetWorkspace(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "failed to set workspace"),
        return ge::GRAPH_FAILED);

    const gert::StorageShape *xStorageShape = context->GetInputShape(X_INPUT_INDEX);
    const gert::StorageShape *scaleStorageShape = context->GetInputShape(SCALE_INPUT_INDEX);
    const gert::StorageShape *offsetStorageShape = context->GetInputShape(OFFSET_INPUT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xStorageShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, scaleStorageShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, offsetStorageShape);
    const gert::Shape &xShape = xStorageShape->GetStorageShape();
    const gert::Shape &scaleShape = scaleStorageShape->GetStorageShape();
    const gert::Shape &offsetShape = offsetStorageShape->GetStorageShape();
    OP_CHECK_IF(xShape.GetDimNum() != NCDHW_DIM_COUNT || !IsPositiveShape(xShape),
        OP_LOGE(context, "x must be a positive five-dimensional NCDHW tensor"),
        return ge::GRAPH_FAILED);

    const int64_t n = xShape.GetDim(0);
    const int64_t channels = xShape.GetDim(1);
    OP_CHECK_IF(n > MAX_BATCH_OR_CHANNEL || channels > MAX_BATCH_OR_CHANNEL,
        OP_LOGE(context, "N and C exceed the supported range"), return ge::GRAPH_FAILED);
    for (size_t i = SPATIAL_DIM_BEGIN; i < NCDHW_DIM_COUNT; ++i) {
        OP_CHECK_IF(xShape.GetDim(i) > MAX_SPATIAL_DIM,
            OP_LOGE(context, "D, H and W exceed the supported range"), return ge::GRAPH_FAILED);
    }
    OP_CHECK_IF(scaleShape.GetDimNum() != 1 || scaleShape.GetDim(0) != channels,
        OP_LOGE(context, "scale must have shape [C]"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(offsetShape.GetDimNum() != 1 || offsetShape.GetDim(0) != channels,
        OP_LOGE(context, "offset must have shape [C]"), return ge::GRAPH_FAILED);

    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float *epsilon = attrs->GetAttrPointer<float>(EPSILON_ATTR_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, epsilon);
    OP_CHECK_IF(!std::isfinite(*epsilon) || *epsilon <= 0.0F,
        OP_LOGE(context, "epsilon must be finite and positive"), return ge::GRAPH_FAILED);

    uint64_t spatial = 1U;
    for (size_t i = SPATIAL_DIM_BEGIN; i < NCDHW_DIM_COUNT; ++i) {
        uint64_t next = 0U;
        OP_CHECK_IF(!SafeMultiply(spatial, static_cast<uint64_t>(xShape.GetDim(i)), next),
            OP_LOGE(context, "spatial size overflows uint64"), return ge::GRAPH_FAILED);
        spatial = next;
    }
    uint64_t reductionElements = 0U;
    uint64_t totalElements = 0U;
    OP_CHECK_IF(!SafeMultiply(static_cast<uint64_t>(n), spatial, reductionElements),
        OP_LOGE(context, "reduction size overflows uint64"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(!SafeMultiply(reductionElements, static_cast<uint64_t>(channels), totalElements),
        OP_LOGE(context, "total element count overflows uint64"), return ge::GRAPH_FAILED);

    const auto *inputDesc = context->GetInputDesc(X_INPUT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType xDtype = inputDesc->GetDataType();
    OP_CHECK_IF(xDtype != ge::DT_FLOAT16 && xDtype != ge::DT_FLOAT,
        OP_LOGE(context, "x dtype must be float16 or float32"), return ge::GRAPH_FAILED);
    const uint32_t xTypeBytes = xDtype == ge::DT_FLOAT ? sizeof(float) : sizeof(uint16_t);
    uint32_t tileElements = SelectTileElements(ubSize, xTypeBytes);
    OP_CHECK_IF(tileElements == 0U,
        OP_LOGE(context, "UB is too small for the BatchNorm3D owner path"),
        return ge::GRAPH_FAILED);
    const bool useFp32LargeGenericTile = xDtype == ge::DT_FLOAT &&
        spatial >= 32768U &&
        ubSize >= 2U * FP32_LARGE_GENERIC_TILE_ELEMENTS * sizeof(float) +
            REDUCE_LOCAL_BYTES + UB_SAFETY_BYTES;
    if (useFp32LargeGenericTile) {
        tileElements = FP32_LARGE_GENERIC_TILE_ELEMENTS;
    }
    const bool useFp32BatchPipeline = xDtype == ge::DT_FLOAT && n >= 2 &&
        spatial > 2048U && spatial <= 4096U && tileElements >= 4096U;
    if (useFp32BatchPipeline) {
        tileElements = 4096U;
    }
    constexpr uint64_t fp32ElementsPerBlock = 32U / sizeof(float);
    const uint64_t fp32AlignedSpatial =
        (spatial + fp32ElementsPerBlock - 1U) / fp32ElementsPerBlock *
        fp32ElementsPerBlock;
    const bool useFp32Resident = xDtype == ge::DT_FLOAT && n <= 2 &&
        reductionElements >= 512U &&
        static_cast<uint64_t>(n) * fp32AlignedSpatial <=
            FP32_RESIDENT_MAX_ELEMENTS;
    constexpr uint64_t fp16ElementsPerBlock = 32U / sizeof(uint16_t);
    const uint64_t fp16AlignedSpatial =
        (spatial + fp16ElementsPerBlock - 1U) / fp16ElementsPerBlock *
        fp16ElementsPerBlock;
    const bool useFp16Resident = xDtype == ge::DT_FLOAT16 && n >= 2 &&
        reductionElements >= 1024U &&
        static_cast<uint64_t>(n) * fp16AlignedSpatial <=
            FP16_RESIDENT_MAX_ELEMENTS;
    const bool useFp16WidePipeline = xDtype == ge::DT_FLOAT16 &&
        !useFp16Resident && spatial >= 16384U;
    const bool fillAiv = xDtype == ge::DT_FLOAT16 &&
        channels < coreNum &&
        !(useFp16Resident && channels <= 8) &&
        (2 * channels >= coreNum || (n >= 2 && channels <= 8));
    const bool useFp16Balanced32 = xDtype == ge::DT_FLOAT16 &&
        channels >= 64 && channels <= 128 && channels % 32 == 0;
    const int64_t channelsPerFp32Owner =
        (channels + static_cast<int64_t>(coreNum) - 1) / static_cast<int64_t>(coreNum);
    const int64_t fp32OwnerCount = (channels + channelsPerFp32Owner - 1) / channelsPerFp32Owner;
    const bool useFp32BalancedOwners = xDtype == ge::DT_FLOAT && channels >= 64;
    const int64_t roundedFp32OwnerCount =
        (fp32OwnerCount + PLATFORM_LAUNCH_GRANULARITY - 1) /
        PLATFORM_LAUNCH_GRANULARITY * PLATFORM_LAUNCH_GRANULARITY;
    const int64_t channelsPerRoundedFp32Owner =
        (channels + roundedFp32OwnerCount - 1) / roundedFp32OwnerCount;
    const bool useFp32ResidentLaunchGrid = useFp32Resident &&
        useFp32BalancedOwners && roundedFp32OwnerCount <= coreNum &&
        channelsPerRoundedFp32Owner == channelsPerFp32Owner;
    const bool useTinyLaunchGrid = n == 1 && spatial <= TINY_STATIC_MAX_ELEMENTS &&
        channels <= TINY_STATIC_MAX_CHANNELS && channels <= coreNum && !fillAiv;
    const bool useFp32TinyBatchedChannels = xDtype == ge::DT_FLOAT &&
        n == 1 && spatial == TINY_STATIC_MAX_ELEMENTS &&
        channels > PLATFORM_LAUNCH_GRANULARITY &&
        channels <= TINY_STATIC_MAX_CHANNELS &&
        channels <= coreNum;
    const int64_t roundedLaunchBlockDim =
        (channels + PLATFORM_LAUNCH_GRANULARITY - 1) /
        PLATFORM_LAUNCH_GRANULARITY * PLATFORM_LAUNCH_GRANULARITY;
    const int64_t roundedPhysicalBlockDim =
        coreNum / PLATFORM_LAUNCH_GRANULARITY * PLATFORM_LAUNCH_GRANULARITY;
    const bool useFp16ResidentLaunchGrid = useFp16Resident &&
        channels < coreNum && roundedLaunchBlockDim <= coreNum;
    const bool useFp16ResidentPhysicalGrid = useFp16Resident &&
        channels >= coreNum && roundedPhysicalBlockDim > 0;
    const int64_t fp32ResidentPairOwnerCount =
        ((channels + 1) / 2 + PLATFORM_LAUNCH_GRANULARITY - 1) /
        PLATFORM_LAUNCH_GRANULARITY * PLATFORM_LAUNCH_GRANULARITY;
    const bool useFp32ResidentPairOwners = useFp32Resident && n >= 2 &&
        reductionElements >= 1024U &&
        channels > 2 * PLATFORM_LAUNCH_GRANULARITY &&
        channels <= 4 * PLATFORM_LAUNCH_GRANULARITY &&
        coreNum >= fp32ResidentPairOwnerCount;
    const bool useFp32SmallResidentGrid = useFp32Resident &&
        reductionElements <= 1024U &&
        channels >= 2 * PLATFORM_LAUNCH_GRANULARITY &&
        channels <= 8 * PLATFORM_LAUNCH_GRANULARITY &&
        coreNum >= PLATFORM_LAUNCH_GRANULARITY;
    const bool useFp32CompactResidentGrid = useFp32Resident && n == 1 &&
        channels >= 128 && spatial >= 4096U && fp32OwnerCount <= coreNum;
    const uint32_t blockDim = static_cast<uint32_t>(
        useFp32TinyBatchedChannels ? PLATFORM_LAUNCH_GRANULARITY :
        (useTinyLaunchGrid ? roundedLaunchBlockDim :
        (useFp16ResidentLaunchGrid ? roundedLaunchBlockDim :
        (useFp32SmallResidentGrid ? PLATFORM_LAUNCH_GRANULARITY :
        (useFp32ResidentPairOwners ? fp32ResidentPairOwnerCount :
        (useFp32CompactResidentGrid ? fp32OwnerCount :
        (useFp32ResidentLaunchGrid ? roundedFp32OwnerCount :
        (useFp16Balanced32 ? 32 :
        (useFp16ResidentPhysicalGrid ? roundedPhysicalBlockDim :
        (useFp32BalancedOwners ? fp32OwnerCount :
            (fillAiv ? coreNum : (channels < coreNum ? channels : coreNum))))))))))));
    const uint64_t fp32ChannelsPerSelectedOwner =
        (static_cast<uint64_t>(channels) + blockDim - 1U) / blockDim;
    const bool useFp32FullPackedPipeline = useFp32Resident &&
        static_cast<uint64_t>(n) * fp32AlignedSpatial == FP32_RESIDENT_MAX_ELEMENTS &&
        fp32ChannelsPerSelectedOwner > 1U;
    BatchNorm3DTilingData *tiling = context->GetTilingData<BatchNorm3DTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->totalElements = totalElements;
    tiling->batch = static_cast<uint64_t>(n);
    tiling->channels = static_cast<uint64_t>(channels);
    tiling->spatial = spatial;
    tiling->reductionElements = reductionElements;
    tiling->tileElements = tileElements;
    tiling->blockDim = blockDim;
    tiling->epsilon = *epsilon;
    tiling->invReductionElements = 1.0F / static_cast<float>(reductionElements);

    OP_CHECK_IF(context->SetBlockDim(blockDim) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "failed to set block dimension"), return ge::GRAPH_FAILED);
    const bool useTinyStatic = xDtype == ge::DT_FLOAT16 && n == 1 &&
        spatial <= TINY_STATIC_MAX_ELEMENTS && channels <= TINY_STATIC_MAX_CHANNELS &&
        useTinyLaunchGrid;
    const bool useFp32TinyStatic = xDtype == ge::DT_FLOAT && n == 1 &&
        spatial <= TINY_STATIC_MAX_ELEMENTS && channels <= TINY_STATIC_MAX_CHANNELS &&
        useTinyLaunchGrid;
    const bool useFp16LargeResident = useFp16Resident &&
        reductionElements >= FP16_LARGE_RESIDENT_MIN_ELEMENTS;
    const bool useFp16CollapsedAffine = useFp16Resident &&
        reductionElements >= FP16_COLLAPSED_AFFINE_MIN_ELEMENTS;
    const bool useFp16MidResident = useFp16LargeResident &&
        static_cast<uint64_t>(n) * fp16AlignedSpatial <=
            FP16_MID_SCRATCH_MAX_ELEMENTS;
    const uint64_t fp32GenericSidebandStride =
        (fp32ChannelsPerSelectedOwner + fp32ElementsPerBlock - 1U) /
        fp32ElementsPerBlock * fp32ElementsPerBlock;
    const uint64_t fp32GenericRequiredBytes =
        4U * static_cast<uint64_t>(tileElements) * sizeof(float) +
        4U * fp32GenericSidebandStride * sizeof(float) +
        REDUCE_LOCAL_BYTES + UB_SAFETY_BYTES;
    const bool useFp32GenericBatchedSidebands = xDtype == ge::DT_FLOAT &&
        !useFp32Resident && n >= 2 && spatial <= tileElements &&
        fp32ChannelsPerSelectedOwner > 1U &&
        fp32GenericRequiredBytes <= ubSize;
    const bool useFp16LargeHalfAffine = useFp16LargeResident &&
        !useFp16MidResident;
    tiling->scheduleMode = useFp32TinyBatchedChannels ? SCH_MODE_FP32_TINY_BATCHED_CHANNELS :
        (useFp32FullPackedPipeline ? SCH_MODE_FP32_FULL_PACKED_PIPELINE :
        (useFp32Resident ? SCH_MODE_FP32_RESIDENT :
        (useFp32GenericBatchedSidebands ? SCH_MODE_FP32_GENERIC_BATCHED_SIDEBANDS :
        (useFp16WidePipeline ? SCH_MODE_FP16_WIDE_PIPELINE :
        (useFp16LargeHalfAffine ? SCH_MODE_FP16_LARGE_HALF_AFFINE :
        (useFp16MidResident ? SCH_MODE_FP16_MID_RESIDENT :
        (useFp16LargeResident ? SCH_MODE_FP16_LARGE_RESIDENT :
        (useFp16CollapsedAffine ? SCH_MODE_FP16_LARGE_RESIDENT :
        (useFp16Resident ? SCH_MODE_FP16_RESIDENT :
        (useFp32TinyStatic ? SCH_MODE_FP32_TINY :
        (useTinyStatic ? SCH_MODE_FP16_TINY :
            (xDtype == ge::DT_FLOAT16 ? SCH_MODE_FP16_GENERIC : SCH_MODE_FP32_GENERIC))))))))))));
    if (tiling->scheduleMode == SCH_MODE_FP16_RESIDENT && n >= 5 &&
        reductionElements < FP16_COLLAPSED_AFFINE_MIN_ELEMENTS) {
        tiling->scheduleMode = SCH_MODE_FP16_RESIDENT_OVERLAPPED_PARAMETERS;
    }
    if (tiling->scheduleMode == SCH_MODE_FP16_RESIDENT &&
        fp16AlignedSpatial - spatial == 7U &&
        fp16AlignedSpatial / 8U <= 255U && n <= 255) {
        tiling->scheduleMode = SCH_MODE_FP16_RESIDENT_MASKED_PADDING;
    }
    if (tiling->scheduleMode == SCH_MODE_FP16_RESIDENT &&
        fp16AlignedSpatial - spatial >= 9U &&
        fp16AlignedSpatial - spatial <= 15U &&
        fp16AlignedSpatial / 8U <= 255U && n <= 255 &&
        channels <= 8 && blockDim == roundedLaunchBlockDim &&
        reductionElements <= 2048U) {
        tiling->scheduleMode = SCH_MODE_FP16_RESIDENT_WIDE_MASKED_PADDING;
    }
    uint64_t tilingKey = 0U;
    switch (tiling->scheduleMode) {
        case SCH_MODE_FP16_GENERIC:
        case SCH_MODE_FP16_WIDE_PIPELINE:
            tilingKey = GET_TPL_TILING_KEY(BATCHNORM3D_TPL_SCH_MODE_0);
            break;
        case SCH_MODE_FP32_GENERIC:
            tilingKey = GET_TPL_TILING_KEY(BATCHNORM3D_TPL_SCH_MODE_1);
            break;
        case SCH_MODE_FP16_TINY:
            tilingKey = (spatial <= 64U && channels <= 8) ?
                GET_TPL_TILING_KEY(BATCHNORM3D_TPL_SCH_MODE_16) :
                GET_TPL_TILING_KEY(BATCHNORM3D_TPL_SCH_MODE_2);
            break;
        case SCH_MODE_FP32_TINY:
            tilingKey = (spatial == 8U && channels >= 4 && channels <= 8) ?
                GET_TPL_TILING_KEY(BATCHNORM3D_TPL_SCH_MODE_15) :
                spatial == FP32_SCALAR_TINY_MAX_ELEMENTS ?
                GET_TPL_TILING_KEY(BATCHNORM3D_TPL_SCH_MODE_7) :
                GET_TPL_TILING_KEY(BATCHNORM3D_TPL_SCH_MODE_3);
            break;
        case SCH_MODE_FP16_RESIDENT:
            tilingKey = (channels <= 8 && blockDim == 8U &&
                reductionElements <= 2048U) ?
                GET_TPL_TILING_KEY(BATCHNORM3D_TPL_SCH_MODE_18) :
                GET_TPL_TILING_KEY(BATCHNORM3D_TPL_SCH_MODE_4);
            break;
        case SCH_MODE_FP16_RESIDENT_OVERLAPPED_PARAMETERS:
            tilingKey = GET_TPL_TILING_KEY(BATCHNORM3D_TPL_SCH_MODE_13);
            break;
        case SCH_MODE_FP16_RESIDENT_MASKED_PADDING:
            tilingKey = (channels <= 16 && blockDim == roundedLaunchBlockDim &&
                reductionElements <= 4096U) ?
                GET_TPL_TILING_KEY(BATCHNORM3D_TPL_SCH_MODE_20) :
                GET_TPL_TILING_KEY(BATCHNORM3D_TPL_SCH_MODE_14);
            break;
        case SCH_MODE_FP16_RESIDENT_WIDE_MASKED_PADDING:
            tilingKey = GET_TPL_TILING_KEY(BATCHNORM3D_TPL_SCH_MODE_21);
            break;
        case SCH_MODE_FP32_RESIDENT:
            tilingKey = useFp32CompactResidentGrid ?
                GET_TPL_TILING_KEY(BATCHNORM3D_TPL_SCH_MODE_22) :
                ((channels <= 64 && blockDim == 8U &&
                    reductionElements <= 2048U) ?
                    GET_TPL_TILING_KEY(BATCHNORM3D_TPL_SCH_MODE_19) :
                    GET_TPL_TILING_KEY(BATCHNORM3D_TPL_SCH_MODE_5));
            break;
        case SCH_MODE_FP16_LARGE_RESIDENT:
            tilingKey = GET_TPL_TILING_KEY(BATCHNORM3D_TPL_SCH_MODE_6);
            break;
        case SCH_MODE_FP32_FULL_PACKED_PIPELINE:
            tilingKey = GET_TPL_TILING_KEY(BATCHNORM3D_TPL_SCH_MODE_8);
            break;
        case SCH_MODE_FP32_TINY_BATCHED_CHANNELS:
            tilingKey = (channels >= 16 &&
                channels <= 16 + PLATFORM_LAUNCH_GRANULARITY - 2) ?
                GET_TPL_TILING_KEY(BATCHNORM3D_TPL_SCH_MODE_17) :
                GET_TPL_TILING_KEY(BATCHNORM3D_TPL_SCH_MODE_9);
            break;
        case SCH_MODE_FP16_MID_RESIDENT:
            tilingKey = GET_TPL_TILING_KEY(BATCHNORM3D_TPL_SCH_MODE_10);
            break;
        case SCH_MODE_FP16_LARGE_HALF_AFFINE:
            tilingKey = GET_TPL_TILING_KEY(BATCHNORM3D_TPL_SCH_MODE_11);
            break;
        case SCH_MODE_FP32_GENERIC_BATCHED_SIDEBANDS:
            tilingKey = GET_TPL_TILING_KEY(BATCHNORM3D_TPL_SCH_MODE_12);
            break;
        default:
            OP_LOGE(context, "unsupported BatchNorm3D schedule mode");
            return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(context->SetTilingKey(tilingKey) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "failed to set tiling key"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForBatchNorm3D(
    [[maybe_unused]] gert::TilingParseContext *context)
{
    return ge::GRAPH_SUCCESS;
}

struct BatchNorm3DCompileInfo {};

IMPL_OP_OPTILING(BatchNorm3D)
    .Tiling(BatchNorm3DTilingFunc)
    .TilingParse<BatchNorm3DCompileInfo>(TilingParseForBatchNorm3D);

} // namespace optiling
