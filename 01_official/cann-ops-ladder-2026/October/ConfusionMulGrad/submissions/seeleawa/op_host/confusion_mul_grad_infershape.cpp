#include "confusion_mul_grad_attributes.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "register/op_impl_registry.h"

namespace ops {

static ge::graphStatus InferShapeConfusionMulGrad(gert::InferShapeContext *context)
{
    const auto *input = context->GetInputShape(0);
    auto *product = context->GetOutputShape(0);
    auto *reduced = context->GetOutputShape(1);
    const auto *attrs = context->GetAttrs();
    uint32_t axes;
    if (!input || input->GetDimNum() != 2 || !product || !reduced || !cmg::ReadAxes(attrs, axes)) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 1; i < 3; ++i) {
        const auto *other = context->GetInputShape(i);
        if (!other || other->GetDimNum() != 2 || other->GetDim(0) != input->GetDim(0) ||
            other->GetDim(1) != input->GetDim(1)) return ge::GRAPH_FAILED;
    }
    const bool *keepDims = attrs->GetBool(1);
    *product = *input;
    reduced->SetDimNum(0);
    for (uint32_t axis = 0; axis < 2; ++axis) {
        if ((axes & (1U << axis)) == 0) reduced->AppendDim(input->GetDim(axis));
        else if (keepDims != nullptr && *keepDims) reduced->AppendDim(1);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferTypeConfusionMulGrad(gert::InferDataTypeContext *context)
{
    const auto dtype = context->GetInputDataType(0);
    if ((dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT) || context->GetInputDataType(1) != dtype ||
        context->GetInputDataType(2) != dtype) return ge::GRAPH_FAILED;
    context->SetOutputDataType(0, dtype);
    context->SetOutputDataType(1, dtype);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ConfusionMulGrad).InferShape(InferShapeConfusionMulGrad).InferDataType(InferTypeConfusionMulGrad);

} // namespace ops
