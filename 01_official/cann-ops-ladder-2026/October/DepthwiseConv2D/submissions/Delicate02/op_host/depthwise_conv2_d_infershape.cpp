#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
namespace ops {
static ge::graphStatus InferShapeDepthwiseConv2D(gert::InferShapeContext* context)
{
    const auto* x=context->GetInputShape(0); const auto* w=context->GetInputShape(1);
    auto* y=context->GetOutputShape(0); const auto* attrs=context->GetAttrs();
    if (!x || !w || !y || !attrs || x->GetDimNum()!=4 || w->GetDimNum()!=4) return ge::GRAPH_FAILED;
    const auto* sp=attrs->GetInt(0); const auto* pp=attrs->GetInt(1); const auto* dp=attrs->GetInt(2);
    const int64_t s=sp?*sp:1,p=pp?*pp:0,d=dp?*dp:1;
    if (s<1 || p<0 || d<1) return ge::GRAPH_FAILED;
    const int64_t hn=x->GetDim(2)+2*p-d*(w->GetDim(2)-1)-1;
    const int64_t wn=x->GetDim(3)+2*p-d*(w->GetDim(3)-1)-1;
    if (hn<0 || wn<0) return ge::GRAPH_FAILED;
    *y=*x; y->SetDim(2,hn/s+1); y->SetDim(3,wn/s+1);
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(DepthwiseConv2D).InferShape(InferShapeDepthwiseConv2D);
}
