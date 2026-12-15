/*!
 * \file depthwise_conv2_d_infershape.cpp
 * \brief 按 NCHW 推导输出，偏置存在时校验通道数。
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "depthwise_conv2_d_shape.h"

namespace ops
{
static ge::graphStatus InferShapeDepthwiseConv2D(gert::InferShapeContext* context)
{
    const auto* x = context->GetInputShape(0);
    const auto* w = context->GetInputShape(1);
    const auto* attrs = context->GetAttrs();
    auto* out = context->GetOutputShape(0);
    if (!x || !w || !attrs || !out)
        return ge::GRAPH_FAILED;
    const auto* stride = attrs->GetAttrPointer<int64_t>(0);
    const auto* pad = attrs->GetAttrPointer<int64_t>(1);
    const auto* dilation = attrs->GetAttrPointer<int64_t>(2);
    depthwise::Geometry g{};
    if (!stride || !pad || !dilation || !depthwise::GeometryFor(*x, *w, *stride, *pad, *dilation, g))
        return ge::GRAPH_FAILED;
    const auto* b = context->GetOptionalInputShape(2);
    if (b && (b->GetDimNum() != 1 || b->GetDim(0) != g.c))
        return ge::GRAPH_FAILED;
    out->SetDimNum(4);
    out->SetDim(0, g.n);
    out->SetDim(1, g.c);
    out->SetDim(2, g.oh);
    out->SetDim(3, g.ow);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(DepthwiseConv2D).InferShape(InferShapeDepthwiseConv2D);
}
