/*!
 * \file group_norm_silu_quant_infershape.cpp
 * \brief GroupNormSiluQuant shape and dtype inference (supports all ranks >= 2).
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/infer_shape_context.h"

namespace ops {
namespace {
bool IsChannelVector(const gert::Shape& shape, int64_t channels)
{
    return shape.GetDimNum() == 1 && (shape.GetDim(0) == -1 || channels == -1 || shape.GetDim(0) == channels);
}

ge::graphStatus InferShapeGroupNormSiluQuant(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* self = context->GetInputShape(0);
    const auto* gamma = context->GetInputShape(1);
    const auto* beta = context->GetInputShape(2);
    const auto* quantScale = context->GetInputShape(3);
    const auto* attrs = context->GetAttrs();
    auto* out = context->GetOutputShape(0);
    auto* meanOut = context->GetOutputShape(1);
    auto* rstdOut = context->GetOutputShape(2);
    if (self == nullptr || gamma == nullptr || beta == nullptr || quantScale == nullptr ||
        attrs == nullptr || attrs->GetAttrNum() == 0 || out == nullptr || meanOut == nullptr ||
        rstdOut == nullptr || self->GetDimNum() < 2) {
        return ge::GRAPH_FAILED;
    }
    const auto* group = attrs->GetInt(0);
    const int64_t channels = self->GetDim(1);
    if (group == nullptr || *group <= 0 || channels < -1 || channels == 0 ||
        (channels > 0 && channels % *group != 0) || !IsChannelVector(*gamma, channels) ||
        !IsChannelVector(*beta, channels)) {
        return ge::GRAPH_FAILED;
    }
    const bool scalarScale = quantScale->GetDimNum() == 0 ||
        (quantScale->GetDimNum() == 1 && quantScale->GetDim(0) == 1);
    if (!scalarScale && !IsChannelVector(*quantScale, channels)) {
        return ge::GRAPH_FAILED;
    }
    *out = *self;
    meanOut->SetDimNum(0);
    meanOut->AppendDim(self->GetDim(0));
    meanOut->AppendDim(*group);
    *rstdOut = *meanOut;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeGroupNormSiluQuant(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto dtype = context->GetInputDataType(0);
    if ((dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT) || context->GetInputDataType(1) != dtype ||
        context->GetInputDataType(2) != dtype || context->GetInputDataType(3) != ge::DT_FLOAT) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_INT8);
    context->SetOutputDataType(1, dtype);
    context->SetOutputDataType(2, dtype);
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_INFERSHAPE(GroupNormSiluQuant)
    .InferShape(InferShapeGroupNormSiluQuant)
    .InferDataType(InferDataTypeGroupNormSiluQuant);
} // namespace ops
