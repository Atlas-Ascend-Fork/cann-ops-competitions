#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

namespace ops {

static ge::graphStatus InferShapeQuantBatchMatMulV3(gert::InferShapeContext* context)
{
    const auto* lhs = context->GetInputShape(0);
    const auto* rhs = context->GetInputShape(1);
    auto* out = context->GetOutputShape(0);
    if (!lhs || !rhs || !out || lhs->GetDimNum() != 2 || rhs->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }

    const auto leftK = lhs->GetDim(1);
    const auto rightK = rhs->GetDim(0);
    if (leftK >= 0 && rightK >= 0 && leftK != rightK) {
        return ge::GRAPH_FAILED;
    }
    out->SetDimNum(2);
    out->SetDim(0, lhs->GetDim(0));
    out->SetDim(1, rhs->GetDim(1));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(QuantBatchMatMulV3).InferShape(InferShapeQuantBatchMatMulV3);

}
