#include "gate_gate_up_act_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
if (context == nullptr) {
return ge::GRAPH_FAILED;
}
const gert::StorageShape* x1Shape = context->GetInputShape(0);
if (x1Shape == nullptr) {
return ge::GRAPH_FAILED;
}

uint64_t totalLength64 = 1ULL;
const gert::Shape& storageShape = x1Shape->GetStorageShape();
const int32_t dimNum = storageShape.GetDimNum();
for (int32_t i = 0; i < dimNum; ++i) {
totalLength64 *= static_cast<uint64_t>(storageShape.GetDim(i));
}

uint64_t ubSize = 0ULL;
auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
// Quad-buffered UB budget (4 slots: 4 * (3*T + 1*T) * 2B = 32 * T bytes):
//   1MB verified physical UB: multiTileLen = 32768 (64KB/tensor) => 1024KB
uint32_t multiTileLen = 32768U;
if (ubSize > 0ULL && ubSize < 1024ULL * 1024ULL) {
if (ubSize >= 512ULL * 1024ULL) {
multiTileLen = 16384U;  // 512KB <= 512KB UB
} else if (ubSize >= 256ULL * 1024ULL) {
multiTileLen = 8192U;   // 256KB <= 256KB UB
} else {
multiTileLen = 4096U;   // 128KB <= 128KB UB
}
}

const uint32_t totalLength = static_cast<uint32_t>(totalLength64);
uint32_t tileLen = multiTileLen;
uint32_t numTiles = 1U;
uint32_t tailLen = totalLength;
if (totalLength == 0U) {
tileLen = 128U;
numTiles = 0U;
tailLen = 0U;
} else if (totalLength <= 4096U) {
tileLen = (totalLength + 127U) & ~127U;
numTiles = 1U;
tailLen = totalLength;
} else {
if (totalLength <= 16384U) {
tileLen = 4096U;
} else if (totalLength < 131072U) {
tileLen = 8192U;
} else if (totalLength < 2097152U) {
tileLen = 16384U;
}
if (tileLen > multiTileLen) {
tileLen = multiTileLen;
}
const uint64_t tileLen64 = static_cast<uint64_t>(tileLen);
numTiles = static_cast<uint32_t>((totalLength64 + tileLen64 - 1ULL) / tileLen64);
tailLen = static_cast<uint32_t>(totalLength64 - static_cast<uint64_t>(numTiles - 1U) * tileLen64);
}

GateGateUpActTilingData tiling;
tiling.set_totalLength(totalLength);
tiling.set_tileLen(tileLen);
tiling.set_numTiles(numTiles);
tiling.set_tailLen(tailLen);

// Kirin 9030 executes single-AICore; SetBlockDim(1) avoids serial multi-block launch overhead.
context->SetBlockDim(1U);
tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
context->GetRawTilingData()->GetCapacity());
context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

size_t* currentWorkspace = context->GetWorkspaceSizes(1);
if (currentWorkspace != nullptr) {
currentWorkspace[0] = 0;
}

return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
const gert::Shape* x1Shape = context->GetInputShape(0);
gert::Shape* yShape = context->GetOutputShape(0);
*yShape = *x1Shape;
return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
context->SetOutputDataType(0, context->GetInputDataType(0));
return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class GateGateUpAct : public OpDef {
public:
explicit GateGateUpAct(const char* name) : OpDef(name)
{
this->Input("gate1")
.ParamType(REQUIRED)
.DataType({ge::DT_FLOAT16})
.Format({ge::FORMAT_ND});
this->Input("gate2")
.ParamType(REQUIRED)
.DataType({ge::DT_FLOAT16})
.Format({ge::FORMAT_ND});
this->Input("up")
.ParamType(REQUIRED)
.DataType({ge::DT_FLOAT16})
.Format({ge::FORMAT_ND});
this->Output("res")
.ParamType(REQUIRED)
.DataType({ge::DT_FLOAT16})
.Format({ge::FORMAT_ND});

this->SetInferShape(ge::InferShape);
this->SetInferDataType(ge::InferDataType);

this->AICore()
.SetTiling(optiling::TilingFunc);
this->AICore().AddConfig("kirin9030");
}
};

OP_ADD(GateGateUpAct);
} // namespace ops