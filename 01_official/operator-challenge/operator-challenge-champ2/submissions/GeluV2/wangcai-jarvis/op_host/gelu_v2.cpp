#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include <cstdint>

#include "../op_kernel/gelu_v2_tiling.h"
#include "gelu_v2_host_utils.h"

namespace {

uint32_t CalcTileSize(uint64_t length, ge::DataType dtype)
{
    if (length <= GELU_V2_TINY_TILE) {
        return GELU_V2_TINY_TILE;
    }
    if (length <= GELU_V2_SMALL_TILE) {
        return GELU_V2_SMALL_TILE;
    }
    if (length >= GELU_V2_FP16_MEDIUM_LENGTH && dtype == ge::DT_FLOAT16) {
        return GELU_V2_FP16_LARGE_TILE;
    }
    if (length >= GELU_V2_BF16_MEDIUM_LENGTH && dtype == ge::DT_BF16) {
        return GELU_V2_BF16_LARGE_TILE;
    }
    if (length >= GELU_V2_FP32_ULTRA_LENGTH && dtype == ge::DT_FLOAT) {
        return GELU_V2_DEFAULT_TILE;
    }
    if (length == GELU_V2_FP32_4M_LENGTH && dtype == ge::DT_FLOAT &&
        GELU_V2_FP32_4M_SINGLE_BUFFER != 0) {
        return GELU_V2_FP32_4M_TILE;
    }
    if (length >= GELU_V2_FP32_FAST_TILE_LENGTH && dtype == ge::DT_FLOAT) {
        return GELU_V2_FP32_FAST_TILE;
    }
    return GELU_V2_DEFAULT_TILE;
}

uint32_t ClampTileToUb(uint32_t requestedTile, ge::DataType dtype, uint64_t ubSize,
                       uint32_t pipelineDepth)
{
    constexpr uint64_t reserveBytes = 4096;
    if (ubSize <= reserveBytes) {
        return 0;
    }
    // FP32 reuses the output tile for x^2 and needs one work tile. FP16/BF16
    // keep three FP32 tiles for input conversion, formula work, and output.
    uint64_t bytesPerElement = 0;
    if (dtype == ge::DT_FLOAT) {
        bytesPerElement = 8ULL * pipelineDepth + 4ULL;
    } else if (dtype == ge::DT_FLOAT16) {
        bytesPerElement = 4ULL * pipelineDepth + 12ULL;
    } else {
        bytesPerElement = 4ULL * pipelineDepth + 12ULL;
    }
    const uint32_t alignElems = (dtype == ge::DT_FLOAT) ? 64 : 128;
    uint64_t legalTile = (ubSize - reserveBytes) / bytesPerElement;
    legalTile = (legalTile / alignElems) * alignElems;
    if (legalTile == 0) {
        return 0;
    }
    return legalTile < requestedTile ? static_cast<uint32_t>(legalTile) : requestedTile;
}

uint32_t CalcMinElemsPerCore(uint64_t length)
{
    if (length <= GELU_V2_SMALL_TILE) {
        return GELU_V2_SMALL_MIN_ELEMS_PER_CORE;
    }
    return GELU_V2_DENSE_MIN_ELEMS_PER_CORE;
}

uint32_t CalcFp32CoreCap(uint64_t length)
{
    if (length >= GELU_V2_FP32_ULTRA_LENGTH) {
        return GELU_V2_FP32_64M_CORE_CAP;
    }
    if (length >= GELU_V2_FP32_48M_LENGTH) {
        return GELU_V2_FP32_50M_CORE_CAP;
    }
    if (length >= GELU_V2_FP32_CORE_CAP_LENGTH) {
        return GELU_V2_FP32_32M_CORE_CAP;
    }
    return 0;
}

bool IsFp32SmallCoreSweepShape(uint64_t length, ge::DataType dtype)
{
    return dtype == ge::DT_FLOAT && length >= 4095 && length <= 4097;
}

}  // namespace

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    if (context == nullptr || context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Tensor *tensorX = context->GetInputTensor(0);
    const gert::StorageShape *inputStorageShape = context->GetInputShape(0);
    GeluV2TilingData *tiling = context->GetTilingData<GeluV2TilingData>();
    size_t *workspace = context->GetWorkspaceSizes(1);
    if (tensorX == nullptr || inputStorageShape == nullptr || tiling == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape &storageShape = inputStorageShape->GetStorageShape();
    const uint32_t rank = storageShape.GetDimNum();
    if (rank > 8) {
        return ge::GRAPH_FAILED;
    }

    uint64_t length = 0;
    if (!gelu_v2::ElementCount(
            rank, [&storageShape](uint32_t i) { return storageShape.GetDim(i); }, &length)) {
        return ge::GRAPH_FAILED;
    }

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = static_cast<uint32_t>(platform.GetCoreNumAiv());
    if (coreNum == 0) {
        coreNum = 1;
    }

    ge::DataType dtypeX = tensorX->GetDataType();
    if (dtypeX != ge::DT_FLOAT && dtypeX != ge::DT_FLOAT16 && dtypeX != ge::DT_BF16) {
        return ge::GRAPH_FAILED;
    }
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    const uint32_t pipelineDepth =
        (dtypeX == ge::DT_FLOAT && length == GELU_V2_FP32_4M_LENGTH &&
         GELU_V2_FP32_4M_SINGLE_BUFFER != 0) ? 1U : 2U;
    const uint32_t tileSize = ClampTileToUb(CalcTileSize(length, dtypeX), dtypeX, ubSize,
                                            pipelineDepth);
    if (tileSize == 0) {
        return ge::GRAPH_FAILED;
    }

    uint32_t blockNum = 1;
    if (length > 0) {
        uint64_t requestedBlockNum = 0;
        if (!gelu_v2::CeilDiv(length, CalcMinElemsPerCore(length), &requestedBlockNum)) {
            return ge::GRAPH_FAILED;
        }
        blockNum = requestedBlockNum > coreNum ? coreNum : static_cast<uint32_t>(requestedBlockNum);
        if (blockNum == 0) {
            blockNum = 1;
        }
    }
    if (dtypeX == ge::DT_FLOAT) {
        const uint32_t fp32CoreCap = CalcFp32CoreCap(length);
        if (fp32CoreCap > 0 && blockNum > fp32CoreCap) {
            blockNum = fp32CoreCap;
        }
    }
    if (GELU_V2_FP32_SMALL_CORE_NUM != 0 && IsFp32SmallCoreSweepShape(length, dtypeX)) {
        blockNum = GELU_V2_FP32_SMALL_CORE_NUM;
        if (blockNum > coreNum) {
            blockNum = coreNum;
        }
        if (blockNum > length) {
            blockNum = static_cast<uint32_t>(length);
        }
    }

    tiling->length = length;
    if (length == 0) {
        tiling->blockLength = 0;
    } else if (!gelu_v2::CeilDiv(length, blockNum, &tiling->blockLength)) {
        return ge::GRAPH_FAILED;
    }
    tiling->tileSize = tileSize;
    tiling->dtype = static_cast<uint32_t>(dtypeX);
    tiling->pipelineDepth = pipelineDepth;

    context->SetBlockDim(blockNum);

    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForGeluV2([[maybe_unused]] gert::TilingParseContext *context)
{
    return ge::GRAPH_SUCCESS;
}

struct GeluV2CompileInfo {};

IMPL_OP_OPTILING(GeluV2)
    .Tiling(TilingFunc)
    .TilingParse<GeluV2CompileInfo>(TilingParseForGeluV2);

IMPL_OP_OPTILING(WangcaiGeluV2)
    .Tiling(TilingFunc)
    .TilingParse<GeluV2CompileInfo>(TilingParseForGeluV2);

}  // namespace optiling

namespace ge {

static graphStatus InferShape(gert::InferShapeContext *context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    const gert::Shape *inputShape = context->GetInputShape(0);
    gert::Shape *outputShape = context->GetOutputShape(0);
    if (inputShape == nullptr || outputShape == nullptr) {
        return GRAPH_FAILED;
    }
    *outputShape = *inputShape;
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

class GeluV2 : public OpDef {
public:
    explicit GeluV2(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .AddConfig("ascend910b")
            .AddConfig("ascend910_93");
    }
};

OP_ADD(GeluV2);

class WangcaiGeluV2 : public OpDef {
public:
    explicit WangcaiGeluV2(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().AddConfig("ascend910b").AddConfig("ascend910_93");
    }
};

OP_ADD(WangcaiGeluV2);

}  // namespace ops
