/*!
 * \file gf2k_mul_square_infershape.cpp
 * \brief Gf2kMulSquare operator infer shape implementation
 */

#include <cstring>
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

namespace ops {

static ge::graphStatus InferShapeGf2kMulSquare(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* aShape = context->GetInputShape(0);
    const gert::Shape* bShape = context->GetInputShape(1);
    gert::Shape* cShape = context->GetOutputShape(0);
    if (aShape == nullptr || bShape == nullptr || cShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const int64_t* kPtr = attrs->GetInt(0);
    if (kPtr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const int64_t k = *kPtr;
    if (k != 8 && k != 128) {
        return ge::GRAPH_FAILED;
    }

    const char* opStr = attrs->GetStr(1);
    if (opStr != nullptr && opStr[0] != '\0' &&
        std::strcmp(opStr, "mul") != 0 && std::strcmp(opStr, "square") != 0) {
        return ge::GRAPH_FAILED;
    }

    if (aShape->GetDimNum() != 2 || bShape->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }

    const int64_t n = aShape->GetDim(0);
    const int64_t bN = bShape->GetDim(0);
    if (n == 0 || n < -1 || bN == 0 || bN < -1) {
        return ge::GRAPH_FAILED;
    }
    if (bN >= 0 && n >= 0 && bN != n) {
        return ge::GRAPH_FAILED;
    }

    const int64_t w = k / 8;
    if ((aShape->GetDim(1) >= 0 && aShape->GetDim(1) != w) ||
        (bShape->GetDim(1) >= 0 && bShape->GetDim(1) != w)) {
        return ge::GRAPH_FAILED;
    }

    cShape->SetDimNum(2);
    cShape->SetDim(0, n);
    cShape->SetDim(1, w);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Gf2kMulSquare).InferShape(InferShapeGf2kMulSquare);

} // namespace ops
