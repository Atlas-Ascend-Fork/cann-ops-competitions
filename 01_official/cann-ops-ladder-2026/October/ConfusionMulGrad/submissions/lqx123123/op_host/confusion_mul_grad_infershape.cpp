/*!
 * \file confusion_mul_grad_infershape.cpp
 * \brief ConfusionMulGrad 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

namespace ops {

static ge::graphStatus InferShapeConfusionMulGrad(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* input0Shape = context->GetInputShape(0);
    gert::Shape* output0Shape = context->GetOutputShape(0);
    gert::Shape* output1Shape = context->GetOutputShape(1);
    if (input0Shape == nullptr || output0Shape == nullptr || output1Shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (input0Shape->GetDimNum() != 2U) {
        return ge::GRAPH_FAILED;
    }

    const int64_t mDim = input0Shape->GetDim(0);
    const int64_t nDim = input0Shape->GetDim(1);
    *output0Shape = *input0Shape;

    bool hasAxis0 = false;
    bool hasAxis1 = false;
    bool keepDims = false;

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const auto* axisVec = attrs->GetListInt(0);
        if (axisVec == nullptr || axisVec->GetSize() == 0U) {
            // 空 axis=() 在 2D 下等价全归约 [0, 1]
            hasAxis0 = true;
            hasAxis1 = true;
        } else {
            const int64_t* data = axisVec->GetData();
            const size_t sz = axisVec->GetSize();
            for (size_t i = 0; i < sz; ++i) {
                int64_t v = data[i];
                if (v < 0) {
                    v += 2;
                }
                if (v == 0) {
                    hasAxis0 = true;
                } else if (v == 1) {
                    hasAxis1 = true;
                } else {
                    return ge::GRAPH_FAILED;
                }
            }
        }
        const bool* kdPtr = attrs->GetBool(1);
        if (kdPtr != nullptr) {
            keepDims = *kdPtr;
        }
    } else {
        hasAxis0 = true;
        hasAxis1 = true;
    }

    if (hasAxis0 && hasAxis1) {
        if (keepDims) {
            output1Shape->SetDimNum(2U);
            output1Shape->SetDim(0U, 1);
            output1Shape->SetDim(1U, 1);
        } else {
            output1Shape->SetDimNum(0U);
        }
    } else if (hasAxis1) {
        if (keepDims) {
            output1Shape->SetDimNum(2U);
            output1Shape->SetDim(0U, mDim);
            output1Shape->SetDim(1U, 1);
        } else {
            output1Shape->SetDimNum(1U);
            output1Shape->SetDim(0U, mDim);
        }
    } else if (hasAxis0) {
        if (keepDims) {
            output1Shape->SetDimNum(2U);
            output1Shape->SetDim(0U, 1);
            output1Shape->SetDim(1U, nDim);
        } else {
            output1Shape->SetDimNum(1U);
            output1Shape->SetDim(0U, nDim);
        }
    } else {
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ConfusionMulGrad).InferShape(InferShapeConfusionMulGrad);

} // namespace ops
