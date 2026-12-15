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

    const auto* attrs = context->GetAttrs();
    const bool* tx1Ptr = attrs ? attrs->GetAttrPointer<bool>(0) : nullptr;
    const bool* tx2Ptr = attrs ? attrs->GetAttrPointer<bool>(1) : nullptr;
    const bool tx1 = tx1Ptr != nullptr && *tx1Ptr;
    const bool tx2 = tx2Ptr != nullptr && *tx2Ptr;

    const auto m = tx1 ? lhs->GetDim(1) : lhs->GetDim(0);
    const auto leftK = tx1 ? lhs->GetDim(0) : lhs->GetDim(1);
    const auto rightK = tx2 ? rhs->GetDim(1) : rhs->GetDim(0);
    const auto n = tx2 ? rhs->GetDim(0) : rhs->GetDim(1);

    if (leftK >= 0 && rightK >= 0 && leftK != rightK) {
        return ge::GRAPH_FAILED;
    }
    out->SetDimNum(2);
    out->SetDim(0, m);
    out->SetDim(1, n);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(QuantBatchMatMulV3).InferShape(InferShapeQuantBatchMatMulV3);

}
