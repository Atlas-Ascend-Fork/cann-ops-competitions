#include "gate_gate_up_act_tiling.h"
#include "register/op_def_registry.h"
#include <algorithm>
#include <cstdint>

namespace {
constexpr uint64_t MAX_ELEMENTS = 2147483647ULL;
constexpr uint32_t ALIGN_ELEMENTS = 16;
constexpr uint64_t UB_RESERVE_BYTES = 8192;
constexpr uint32_t VECTOR_ELEMENTS = 128;
// Three inputs and one output, all double-buffered in half precision.
constexpr uint32_t UB_BYTES_PER_ELEMENT = 16;

bool ValidShape(const gert::Shape &shape, uint64_t &elements)
{
    if (shape.GetDimNum() < 1 || shape.GetDimNum() > 4) {
        return false;
    }
    elements = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        const int64_t dim = shape.GetDim(i);
        if (dim < 1 || dim > 65536 || elements > MAX_ELEMENTS / static_cast<uint64_t>(dim)) {
            return false;
        }
        elements *= static_cast<uint64_t>(dim);
    }
    return true;
}

bool SameShape(const gert::Shape &lhs, const gert::Shape &rhs)
{
    if (lhs.GetDimNum() != rhs.GetDimNum()) {
        return false;
    }
    for (size_t i = 0; i < lhs.GetDimNum(); ++i) {
        if (lhs.GetDim(i) != rhs.GetDim(i)) {
            return false;
        }
    }
    return true;
}
}  // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr ||
        context->GetRawTilingData() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto &shape = context->GetInputShape(0)->GetStorageShape();
    uint64_t elements = 0;
    if (!ValidShape(shape, elements)) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < 3; ++i) {
        const auto *input = context->GetInputShape(i);
        const auto *desc = context->GetInputDesc(i);
        if (input == nullptr || desc == nullptr || desc->GetDataType() != ge::DT_FLOAT16 ||
            !SameShape(shape, input->GetStorageShape())) {
            return ge::GRAPH_FAILED;
        }
    }
    const auto *output = context->GetOutputDesc(0);
    if (output == nullptr || output->GetDataType() != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }

    // This operator is registered only for Kirin9030: one vector core, 128 KiB
    // UB. Use its published target limits without loading another platform
    // singleton into the legacy OMG process.
    constexpr uint64_t ubBytes = 128 * 1024;
    constexpr uint32_t capacity = (ubBytes - UB_RESERVE_BYTES) / UB_BYTES_PER_ELEMENT /
                                  VECTOR_ELEMENTS * VECTOR_ELEMENTS;
    const uint32_t blockLength = static_cast<uint32_t>(
        (elements + ALIGN_ELEMENTS - 1) / ALIGN_ELEMENTS * ALIGN_ELEMENTS);
    const uint32_t alignedLength = (blockLength + VECTOR_ELEMENTS - 1) / VECTOR_ELEMENTS * VECTOR_ELEMENTS;
    // Short streams benefit from earlier overlap. For long streams, larger
    // tiles amortize DMA and vector launch overhead.
    constexpr uint32_t singleTileLimit = 5376;
    constexpr uint32_t streamTile = 4608;
    constexpr uint32_t longStreamTiles = 32;
    const bool singleTile = elements <= singleTileLimit;
    constexpr uint32_t longTile = (ubBytes - UB_RESERVE_BYTES - 32) /
                                  (6 * sizeof(uint16_t)) / VECTOR_ELEMENTS * VECTOR_ELEMENTS;
    constexpr uint32_t tableBytes = (0x4500 + 0x4980 - 0x1080 - 0x0880 + 128) * sizeof(uint16_t);
    constexpr uint32_t tableTile = (ubBytes - UB_RESERVE_BYTES - tableBytes - 32) /
                                   (9 * sizeof(uint16_t)) / VECTOR_ELEMENTS * VECTOR_ELEMENTS;
    // The Vector core builds the table per call. Long streams amortize that
    // fixed cost. Smaller tensors keep the direct register calculation.
    constexpr uint32_t tableThresholdTiles = 4;
    const bool useTable = alignedLength >= tableThresholdTiles * capacity;
    const bool longStream = alignedLength >= longStreamTiles * capacity;
    const uint32_t limit = useTable ? tableTile : (longStream ? longTile : streamTile);
    const uint32_t tileLength = singleTile ? alignedLength : limit;

    GateGateUpActTilingData data;
    data.set_totalLength(static_cast<uint32_t>(elements));
    data.set_blockLength(blockLength);
    data.set_tileLength(tileLength);
    auto *raw = context->GetRawTilingData();
    if (raw->GetData() == nullptr || raw->GetCapacity() < data.GetDataSize()) {
        return ge::GRAPH_FAILED;
    }
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    context->SetBlockDim(1);
    uint32_t key = longStream ? 0 : 2;
    if (singleTile) {
        key = elements > 2560 ? 4 : 1;
    } else if (useTable) {
        key = 3;
    }
    context->SetTilingKey(key);
    size_t *workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetOutputShape(0) == nullptr) {
        return GRAPH_FAILED;
    }
    const auto &shape = *context->GetInputShape(0);
    uint64_t elements = 0;
    if (!ValidShape(shape, elements)) {
        return GRAPH_FAILED;
    }
    for (size_t i = 1; i < 3; ++i) {
        if (context->GetInputShape(i) == nullptr || !SameShape(shape, *context->GetInputShape(i))) {
            return GRAPH_FAILED;
        }
    }
    *context->GetOutputShape(0) = shape;
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    for (size_t i = 0; i < 3; ++i) {
        if (context->GetInputDataType(i) != DT_FLOAT16) {
            return GRAPH_FAILED;
        }
    }
    context->SetOutputDataType(0, DT_FLOAT16);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class GateGateUpAct : public OpDef {
public:
    explicit GateGateUpAct(const char *name) : OpDef(name)
    {
        this->Input("gate1").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("gate2").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("up").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("res").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("kirin9030");
    }
};
OP_ADD(GateGateUpAct);
}  // namespace ops
