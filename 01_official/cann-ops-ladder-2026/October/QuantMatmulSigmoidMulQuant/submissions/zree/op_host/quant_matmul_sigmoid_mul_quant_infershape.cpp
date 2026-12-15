#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/infer_shape_context.h"
namespace ops {
static ge::graphStatus InferShapeQuantMatmulSigmoidMulQuant(gert::InferShapeContext* context)
{
    if (!context) return ge::GRAPH_FAILED;
    const auto* a = context->GetInputShape(0);
    const auto* b = context->GetInputShape(1);
    const auto* s1 = context->GetInputShape(2);
    const auto* s2 = context->GetInputShape(3);
    const auto* bias = context->GetOptionalInputShape(4);
    const auto* attrs = context->GetAttrs();
    auto* y = context->GetOutputShape(0);
    auto* scale = context->GetOutputShape(1);
    if (!a || !b || !s1 || !s2 || !y || !scale || a->GetDimNum() != 2 || b->GetDimNum() != 2)
        return ge::GRAPH_FAILED;
    if (s1->GetDimNum() != 1 || (s1->GetDim(0) != 1 && s1->GetDim(0) != -1 && s1->GetDim(0) != -2))
        return ge::GRAPH_FAILED;
    if (s2->GetDimNum() != 1 || (s2->GetDim(0) != 1 && s2->GetDim(0) != -1 && s2->GetDim(0) != -2))
        return ge::GRAPH_FAILED;
    if (bias && bias->GetDimNum() > 0) {
        bool allKnown = true;
        int64_t prod = 1;
        for (size_t i = 0; i < bias->GetDimNum(); ++i) {
            const int64_t d = bias->GetDim(i);
            if (d < 0) { allKnown = false; break; }
            prod *= d;
        }
        if (allKnown && prod > 0) return ge::GRAPH_FAILED;
    }
    const bool* pTa = attrs ? attrs->GetAttrPointer<bool>(0) : nullptr;
    const bool* pTb = attrs ? attrs->GetAttrPointer<bool>(1) : nullptr;
    const bool ta = pTa ? *pTa : false;
    const bool tb = pTb ? *pTb : false;
    const int64_t m = a->GetDim(ta ? 1 : 0), n = b->GetDim(tb ? 0 : 1);
    const int64_t k = a->GetDim(ta ? 0 : 1), kb = b->GetDim(tb ? 1 : 0);
    if ((m != -1 && m <= 0) || (n != -1 && n <= 0) || (k != -1 && k <= 0) || (kb != -1 && kb <= 0))
        return ge::GRAPH_FAILED;
    if (k >= 0 && kb >= 0 && k != kb) return ge::GRAPH_FAILED;
    y->SetDimNum(2); y->SetDim(0, m); y->SetDim(1, n);
    scale->SetDimNum(1); scale->SetDim(0, 1);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeQuantMatmulSigmoidMulQuant(gert::InferDataTypeContext* context)
{
    if (!context) return ge::GRAPH_FAILED;
    if (context->GetInputDataType(0) != ge::DT_INT8 || context->GetInputDataType(1) != ge::DT_INT8)
        return ge::GRAPH_FAILED;
    if (context->GetInputDataType(2) != ge::DT_FLOAT || context->GetInputDataType(3) != ge::DT_FLOAT)
        return ge::GRAPH_FAILED;
    context->SetOutputDataType(0, ge::DT_INT8);
    context->SetOutputDataType(1, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(QuantMatmulSigmoidMulQuant)
    .InferShape(InferShapeQuantMatmulSigmoidMulQuant)
    .InferDataType(InferDataTypeQuantMatmulSigmoidMulQuant);
}
