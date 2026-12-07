/*!
 * \file chunk_gated_delta_rule_fwd_h_infershape.cpp
 * \brief ChunkGatedDeltaRuleFwdH shape inference
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

namespace ops {

static ge::graphStatus InferShapeChunkGatedDeltaRuleFwdH(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* kShape = context->GetInputShape(0);
    const gert::Shape* wShape = context->GetInputShape(1);
    gert::Shape* hShape = context->GetOutputShape(0);
    gert::Shape* vShape = context->GetOutputShape(1);
    gert::Shape* finalShape = context->GetOutputShape(2);
    if (kShape == nullptr || wShape == nullptr || hShape == nullptr || vShape == nullptr ||
        kShape->GetDimNum() != 4 || wShape->GetDimNum() != 4) {
        return ge::GRAPH_FAILED;
    }

    int64_t chunkSize = 64;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* value = attrs->GetAttrPointer<int64_t>(0);
        if (value != nullptr && *value > 0) {
            chunkSize = *value;
        }
    }

    const int64_t b = kShape->GetDim(0);
    const int64_t t = kShape->GetDim(1);
    const int64_t keyDim = kShape->GetDim(3);
    const int64_t heads = wShape->GetDim(1);
    const int64_t valueDim = wShape->GetDim(3);
    int64_t nt = (t + chunkSize - 1) / chunkSize;
    int64_t tokenBatch = b;

    const gert::Shape* initialShape = context->GetInputShape(4);
    const gert::Shape* cuShape = context->GetInputShape(5);
    const gert::Shape* chunkShape = context->GetInputShape(6);
    if (initialShape != nullptr && initialShape->GetDimNum() == 4) {
        tokenBatch = initialShape->GetDim(0);
    } else if (cuShape != nullptr && cuShape->GetDimNum() == 1) {
        tokenBatch = cuShape->GetDim(0) - 1;
    }
    if (chunkShape != nullptr && chunkShape->GetDimNum() >= 1) {
        nt = chunkShape->GetDim(0);
    }

    hShape->SetDimNum(5);
    hShape->SetDim(0, b);
    hShape->SetDim(1, heads);
    hShape->SetDim(2, nt);
    hShape->SetDim(3, keyDim);
    hShape->SetDim(4, valueDim);
    *vShape = *wShape;
    if (finalShape != nullptr) {
        finalShape->SetDimNum(4);
        finalShape->SetDim(0, tokenBatch);
        finalShape->SetDim(1, heads);
        finalShape->SetDim(2, keyDim);
        finalShape->SetDim(3, valueDim);
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ChunkGatedDeltaRuleFwdH).InferShape(InferShapeChunkGatedDeltaRuleFwdH);

} // namespace ops
