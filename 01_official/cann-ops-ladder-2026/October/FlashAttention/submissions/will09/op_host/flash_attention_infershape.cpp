#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
namespace ops {
static ge::graphStatus Infer(gert::InferShapeContext* c) {
    auto q=c->GetInputShape(0);auto out=c->GetOutputShape(0);
    if(!q||!out)return ge::GRAPH_FAILED;*out=*q;return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(FlashAttention).InferShape(Infer);
}
