/*!
 * \file bit_plane_transform_infershape.cpp
 * \brief BitPlaneTransform operator infer shape implementation
 */

#include <cstring>
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

namespace ops {

static inline bool IsValidC(int64_t c)
{
    return c == 1 || c == 4 || c == 8 || c == 16 || c == 32;
}

static ge::graphStatus InferShapeBitPlaneTransform(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape* xShape = context->GetInputShape(0);
    gert::Shape* yShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    const char* dirStr = (attrs != nullptr) ? attrs->GetStr(0) : nullptr;
    const int64_t* nPtr = (attrs != nullptr) ? attrs->GetInt(1) : nullptr;
    const int64_t nAttr = (nPtr != nullptr) ? *nPtr : -1;

    bool isInverse = false;
    if (dirStr == nullptr || dirStr[0] == '\0' || std::strcmp(dirStr, "transpose") == 0) {
        isInverse = false;
    } else if (std::strcmp(dirStr, "inverse") == 0) {
        isInverse = true;
    } else {
        return ge::GRAPH_FAILED;
    }

    constexpr int64_t MAX_N = (1LL << 20);
    if (!isInverse) {
        if (nAttr != -1) {
            return ge::GRAPH_FAILED;
        }
        if (xShape->GetDimNum() != 2) {
            return ge::GRAPH_FAILED;
        }
        const int64_t n = xShape->GetDim(0);
        const int64_t c = xShape->GetDim(1);
        if (n == 0 || n < -1 || n > MAX_N) {
            return ge::GRAPH_FAILED;
        }
        if (c == 0 || c < -1 || (c >= 0 && !IsValidC(c))) {
            return ge::GRAPH_FAILED;
        }
        yShape->SetDimNum(3);
        yShape->SetDim(0, (n >= 0) ? ((n + 31) / 32) : -1);
        yShape->SetDim(1, (c >= 0) ? (8 * c) : -1);
        yShape->SetDim(2, 4);
        return ge::GRAPH_SUCCESS;
    }

    if (nAttr < 1 || nAttr > MAX_N) {
        return ge::GRAPH_FAILED;
    }
    if (xShape->GetDimNum() != 3) {
        return ge::GRAPH_FAILED;
    }
    const int64_t g = xShape->GetDim(0);
    const int64_t q = xShape->GetDim(1);
    const int64_t four = xShape->GetDim(2);
    const int64_t expG = (nAttr + 31) / 32;
    if (four >= 0 && four != 4) {
        return ge::GRAPH_FAILED;
    }
    if (g >= 0 && g != expG) {
        return ge::GRAPH_FAILED;
    }
    int64_t outC = -1;
    if (q >= 0) {
        if ((q % 8) != 0 || !IsValidC(q / 8)) {
            return ge::GRAPH_FAILED;
        }
        outC = q / 8;
    }
    yShape->SetDimNum(2);
    yShape->SetDim(0, nAttr);
    yShape->SetDim(1, outC);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(BitPlaneTransform).InferShape(InferShapeBitPlaneTransform);

} // namespace ops
