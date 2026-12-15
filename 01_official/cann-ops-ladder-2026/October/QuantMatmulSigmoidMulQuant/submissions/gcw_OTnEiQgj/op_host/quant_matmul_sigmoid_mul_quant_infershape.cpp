#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeQuantMatmulSigmoidMulQuant(gert::InferShapeContext* context)
{
    const gert::Shape* x1Shape = context->GetInputShape(0);
    const gert::Shape* x2Shape = context->GetInputShape(1);
    if (x1Shape == nullptr || x2Shape == nullptr || x1Shape->GetDimNum() < 2 || x2Shape->GetDimNum() < 2) {
        return ge::GRAPH_FAILED;
    }

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    bool tx1 = false;
    bool tx2 = false;
    if (attrs != nullptr) {
        const bool* p1 = attrs->GetAttrPointer<bool>(0);
        const bool* p2 = attrs->GetAttrPointer<bool>(1);
        if (p1 != nullptr) tx1 = *p1;
        if (p2 != nullptr) tx2 = *p2;
    }

    int64_t m = tx1 ? x1Shape->GetDim(1) : x1Shape->GetDim(0);
    int64_t n = tx2 ? x2Shape->GetDim(0) : x2Shape->GetDim(1);

    gert::Shape* yShape = context->GetOutputShape(0);
    gert::Shape* yScaleShape = context->GetOutputShape(1);
    if (yShape == nullptr || yScaleShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    yShape->SetDimNum(2);
    yShape->SetDim(0, m);
    yShape->SetDim(1, n);

    yScaleShape->SetDimNum(1);
    yScaleShape->SetDim(0, 1);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(QuantMatmulSigmoidMulQuant).InferShape(InferShapeQuantMatmulSigmoidMulQuant);

}
