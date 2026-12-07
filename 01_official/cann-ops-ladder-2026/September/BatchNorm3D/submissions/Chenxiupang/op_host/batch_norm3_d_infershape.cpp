/*!
 * \file batch_norm3_d_infershape.cpp
 * \brief BatchNorm3D 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeBatchNorm3D(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);
    const gert::Shape* scaleShape = context->GetInputShape(1);
    gert::Shape* yShape = context->GetOutputShape(0);
    gert::Shape* meanShape = context->GetOutputShape(1);
    gert::Shape* varianceShape = context->GetOutputShape(2);
    if (xShape == nullptr || scaleShape == nullptr || yShape == nullptr ||
        meanShape == nullptr || varianceShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *yShape = *xShape;
    *meanShape = *scaleShape;
    *varianceShape = *scaleShape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(BatchNorm3D).InferShape(InferShapeBatchNorm3D);

} // namespace ops
