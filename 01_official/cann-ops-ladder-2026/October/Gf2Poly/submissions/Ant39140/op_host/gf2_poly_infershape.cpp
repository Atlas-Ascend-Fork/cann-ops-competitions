/*!
 * \file gf2_poly_infershape.cpp
 * \brief Gf2Poly 算子形状推导实现
 */

#include <cstring>
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeGf2Poly(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* aShape = context->GetInputShape(0);
    const gert::Shape* tShape = context->GetInputShape(2);
    gert::Shape* yShape = context->GetOutputShape(0);
    if (aShape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    bool isMulOnly = false;
    int64_t mBits = 0;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* mPtr = attrs->GetInt(0);
        if (mPtr != nullptr) {
            mBits = *mPtr;
        }
        const char* modeStr = attrs->GetStr(1);
        if (modeStr != nullptr && std::strcmp(modeStr, "mul") == 0) {
            isMulOnly = true;
        }
    }

    if (isMulOnly) {
        if (tShape != nullptr && tShape->GetDimNum() == 2) {
            *yShape = *tShape;
        } else if (aShape->GetDimNum() == 2) {
            yShape->SetDimNum(2);
            yShape->SetDim(0, aShape->GetDim(0));
            int64_t w = aShape->GetDim(1);
            if (w >= 0) {
                yShape->SetDim(1, w * 2);
            } else if (mBits > 0) {
                yShape->SetDim(1, (mBits / 8) * 2);
            } else {
                yShape->SetDim(1, -1);
            }
        } else {
            *yShape = *aShape;
        }
    } else {
        if (aShape->GetDimNum() == 2) {
            *yShape = *aShape;
            if (yShape->GetDim(1) < 0 && mBits > 0) {
                yShape->SetDim(1, mBits / 8);
            }
        } else {
            *yShape = *aShape;
        }
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Gf2Poly).InferShape(InferShapeGf2Poly);

} // namespace ops
