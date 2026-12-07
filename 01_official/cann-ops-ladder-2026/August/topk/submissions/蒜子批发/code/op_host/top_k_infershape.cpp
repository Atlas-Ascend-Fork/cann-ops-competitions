/*!
 * \file top_k_infershape.cpp
 * \brief TopK 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/tensor.h"

using namespace ge;

namespace ops {

static int64_t GetKValue(gert::InferShapeContext* context, int64_t fallback)
{
    const gert::Tensor* kTensor = context->GetInputTensor(1);
    if (kTensor == nullptr) {
        return fallback;
    }
    const int32_t* kData32 = kTensor->GetData<int32_t>();
    if (kData32 != nullptr) {
        return static_cast<int64_t>(kData32[0]);
    }
    const int64_t* kData64 = kTensor->GetData<int64_t>();
    if (kData64 != nullptr) {
        return kData64[0];
    }
    return fallback;
}

static ge::graphStatus InferShapeTopK(gert::InferShapeContext* context)
{
    const gert::Shape* inputShape = context->GetInputShape(0);
    if (inputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    int64_t dim = -1;
    if (attrs != nullptr && attrs->GetAttrNum() > 0) {
        const int64_t* value = attrs->GetAttrPointer<int64_t>(0);
        if (value != nullptr) {
            dim = *value;
        }
    }

    const gert::Shape validInputShape = (inputShape->GetDimNum() == 0) ? gert::Shape{1} : *inputShape;
    const int64_t rank = validInputShape.GetDimNum();
    if (dim < 0) {
        dim += rank;
    }
    if (dim < 0 || dim >= rank) {
        return ge::GRAPH_FAILED;
    }
    const int64_t dimSize = validInputShape.GetDim(dim);
    if (dimSize < 0) {
        return ge::GRAPH_FAILED;
    }

    gert::Shape* valuesShape = context->GetOutputShape(0);
    gert::Shape* indicesShape = context->GetOutputShape(1);
    if (valuesShape == nullptr || indicesShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    int64_t outputKValue = -1;
    if (valuesShape->GetDimNum() == rank) {
        outputKValue = valuesShape->GetDim(dim);
    }
    const bool hasOutputKValue = (outputKValue >= 0 && outputKValue <= dimSize);
    const int64_t kValue = hasOutputKValue ? outputKValue : GetKValue(context, dimSize);
    if (kValue < 0 || kValue > dimSize) {
        return ge::GRAPH_FAILED;
    }

    *valuesShape = validInputShape;
    *indicesShape = validInputShape;
    valuesShape->SetDim(dim, kValue);
    indicesShape->SetDim(dim, kValue);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(TopK).InferShape(InferShapeTopK);

} // namespace ops
