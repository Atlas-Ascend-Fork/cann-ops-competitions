#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
namespace ops {
static ge::graphStatus Infer(gert::InferShapeContext* c) {
    auto x=c->GetInputShape(0);auto w=c->GetInputShape(1);auto y=c->GetOutputShape(0);
    if(!x||!w||!y)return ge::GRAPH_FAILED;
    int64_t s=1,p=0,op=0,d=1;
    if(auto a=c->GetAttrs()) {
        if(auto v=a->GetAttrPointer<int64_t>(0))s=*v;
        if(auto v=a->GetAttrPointer<int64_t>(1))p=*v;
        if(auto v=a->GetAttrPointer<int64_t>(2))op=*v;
        if(auto v=a->GetAttrPointer<int64_t>(3))d=*v;
    }
    *y=*x;y->SetDim(1,w->GetDim(1));
    y->SetDim(2,(x->GetDim(2)-1)*s-2*p+d*(w->GetDim(2)-1)+op+1);
    y->SetDim(3,(x->GetDim(3)-1)*s-2*p+d*(w->GetDim(3)-1)+op+1);
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(ConvTranspose2D).InferShape(Infer);
}
