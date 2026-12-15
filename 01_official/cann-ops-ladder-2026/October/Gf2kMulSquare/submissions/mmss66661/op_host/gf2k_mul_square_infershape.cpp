#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

namespace ops {

static ge::graphStatus InferShapeGf2kMulSquare(gert::InferShapeContext* context)
{
    const auto* input = context->GetInputShape(0);
    const auto* other = context->GetInputShape(1);
    auto* output = context->GetOutputShape(0);
    if (input == nullptr || other == nullptr || output == nullptr ||
        input->GetDimNum() != 2U || other->GetDimNum() != 2U) {
        return ge::GRAPH_FAILED;
    }
    for (size_t dimension = 0; dimension < 2U; ++dimension) {
        if (input->GetDim(dimension) >= 0 && other->GetDim(dimension) >= 0 &&
            input->GetDim(dimension) != other->GetDim(dimension)) {
            return ge::GRAPH_FAILED;
        }
    }
    *output = *input;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Gf2kMulSquare).InferShape(InferShapeGf2kMulSquare);

}
