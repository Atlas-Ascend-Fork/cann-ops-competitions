#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
namespace ops {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const auto* input = context->GetInputShape(0);
    if (input == nullptr || input->GetDimNum() != 2) return ge::GRAPH_FAILED;
    const int64_t dim0 = input->GetDim(0);
    const int64_t dim1 = input->GetDim(1);
    if (dim0 == 0 || dim0 < -1 || dim1 == 0 || dim1 < -1) return ge::GRAPH_FAILED;
    for (size_t i = 0; i < 6; ++i) {
        auto* output = context->GetOutputShape(i);
        if (output == nullptr) return ge::GRAPH_FAILED;
        if (i < 4) {
            *output = *input;
        } else {
            output->SetDimNum(1);
            output->SetDim(0, input->GetDim(0));
        }
    }
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    const auto type = context->GetInputDataType(0);
    if (type != ge::DT_FLOAT16 && type != ge::DT_BF16) return ge::GRAPH_FAILED;
    for (size_t i = 0; i < 6; ++i) {
        context->SetOutputDataType(i, i < 2 ? ge::DT_INT8 : (i < 4 ? type : ge::DT_FLOAT));
    }
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(MultiAddRmsNormDynamicQuant).InferShape(InferShape).InferDataType(InferDataType);
} // namespace ops
