/*!
 * \file depthwise_conv2_d_infershape.cpp
 * \brief DepthwiseConv2D operator InferShape implementation
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

namespace ops {

static ge::graphStatus InferShapeDepthwiseConv2D(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape* xShape = context->GetInputShape(0);
    const gert::Shape* wShape = context->GetInputShape(1);
    gert::Shape* yShape = context->GetOutputShape(0);
    if (xShape == nullptr || wShape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (xShape->GetDimNum() != 4 || wShape->GetDimNum() != 4) {
        return ge::GRAPH_FAILED;
    }

    int64_t stride = 1;
    int64_t pad = 0;
    int64_t dilation = 1;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* stridePtr = attrs->GetInt(0);
        const int64_t* padPtr = attrs->GetInt(1);
        const int64_t* dilationPtr = attrs->GetInt(2);
        if (stridePtr != nullptr) {
            stride = *stridePtr;
        }
        if (padPtr != nullptr) {
            pad = *padPtr;
        }
        if (dilationPtr != nullptr) {
            dilation = *dilationPtr;
        }
    }

    if (stride <= 0 || pad < 0 || dilation <= 0) {
        return ge::GRAPH_FAILED;
    }

    const int64_t N = xShape->GetDim(0);
    const int64_t C = xShape->GetDim(1);
    const int64_t H = xShape->GetDim(2);
    const int64_t W = xShape->GetDim(3);
    const int64_t kH = wShape->GetDim(2);
    const int64_t kW = wShape->GetDim(3);

    if (N <= 0 || C <= 0 || H <= 0 || W <= 0 || kH <= 0 || kW <= 0) {
        return ge::GRAPH_FAILED;
    }

    const int64_t hNum = H + 2 * pad - dilation * (kH - 1) - 1;
    const int64_t wNum = W + 2 * pad - dilation * (kW - 1) - 1;
    if (hNum < 0 || wNum < 0) {
        return ge::GRAPH_FAILED;
    }

    const int64_t hOut = hNum / stride + 1;
    const int64_t wOut = wNum / stride + 1;

    yShape->SetDimNum(4);
    yShape->SetDim(0, N);
    yShape->SetDim(1, C);
    yShape->SetDim(2, hOut);
    yShape->SetDim(3, wOut);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(DepthwiseConv2D).InferShape(InferShapeDepthwiseConv2D);

} // namespace ops
