#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

namespace ops {
    static ge::graphStatus Infer(gert::InferShapeContext *c) {
        auto *in = c->GetInputShape(0);
        auto *out = c->GetOutputShape(0);
        if (!in || !out || in->GetDimNum() != 4)
            return ge::GRAPH_FAILED;
        *out = *in;
        return ge::GRAPH_SUCCESS;
    }
    IMPL_OP_INFERSHAPE(FlashAttention).InferShape(Infer);
}
