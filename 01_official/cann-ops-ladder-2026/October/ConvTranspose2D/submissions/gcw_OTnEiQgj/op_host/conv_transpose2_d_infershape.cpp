#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeConvTranspose2D(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);
    const gert::Shape* wShape = context->GetInputShape(1);
    if (xShape == nullptr || wShape == nullptr || xShape->GetDimNum() < 4 || wShape->GetDimNum() < 4) {
        return ge::GRAPH_FAILED;
    }

    int64_t stride = 1;
    int64_t padding = 0;
    int64_t outputPadding = 0;
    int64_t dilation = 1;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        if (const int64_t* p = attrs->GetAttrPointer<int64_t>(0)) stride = *p;
        if (const int64_t* p = attrs->GetAttrPointer<int64_t>(1)) padding = *p;
        if (const int64_t* p = attrs->GetAttrPointer<int64_t>(2)) outputPadding = *p;
        if (const int64_t* p = attrs->GetAttrPointer<int64_t>(3)) dilation = *p;
    }

    const int64_t n = xShape->GetDim(0);
    const int64_t hIn = xShape->GetDim(2);
    const int64_t wIn = xShape->GetDim(3);
    const int64_t cOut = wShape->GetDim(1);
    const int64_t kH = wShape->GetDim(2);
    const int64_t kW = wShape->GetDim(3);

    const int64_t hOut = (hIn - 1) * stride - 2 * padding + dilation * (kH - 1) + outputPadding + 1;
    const int64_t wOut = (wIn - 1) * stride - 2 * padding + dilation * (kW - 1) + outputPadding + 1;

    gert::Shape* yShape = context->GetOutputShape(0);
    if (yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    yShape->SetDimNum(4);
    yShape->SetDim(0, n);
    yShape->SetDim(1, cOut);
    yShape->SetDim(2, hOut);
    yShape->SetDim(3, wOut);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ConvTranspose2D).InferShape(InferShapeConvTranspose2D);

}
