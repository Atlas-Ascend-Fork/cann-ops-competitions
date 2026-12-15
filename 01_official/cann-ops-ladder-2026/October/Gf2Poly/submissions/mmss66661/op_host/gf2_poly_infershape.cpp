#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "../op_kernel/gf2_poly_tiling_data.h"

namespace NsGf2Poly {
bool ReadAttributes(const gert::RuntimeAttrs* attrs, uint32_t& width, uint32_t& mode);
}

namespace ops {
static ge::graphStatus InferShapeGf2Poly(gert::InferShapeContext* context)
{
    uint32_t width;
    uint32_t mode;
    if (!NsGf2Poly::ReadAttributes(context->GetAttrs(), width, mode)) {
        return ge::GRAPH_FAILED;
    }
    const auto* a = context->GetInputShape(0);
    auto* y = context->GetOutputShape(0);
    if (a == nullptr || y == nullptr || a->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    y->SetDimNum(2);
    y->SetDim(0, a->GetDim(0));
    y->SetDim(1, NsGf2Poly::OutputWidth(width, mode));
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(Gf2Poly).InferShape(InferShapeGf2Poly);
} // namespace ops
