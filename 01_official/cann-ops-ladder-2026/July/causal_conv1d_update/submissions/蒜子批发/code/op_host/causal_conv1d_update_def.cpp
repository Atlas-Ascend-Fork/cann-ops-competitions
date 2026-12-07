/*!
 * \file causal_conv1d_update_def.cpp
 * \brief CausalConv1dUpdate 算子定义
 */
#include "register/op_def_registry.h"

namespace ops {
class CausalConv1dUpdate : public OpDef {
public:
    explicit CausalConv1dUpdate(const char* name) : OpDef(name)
    {
    this->Input("x")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND})
        .AutoContiguous();
    this->Input("conv_state")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND})
        .AutoContiguous();
    this->Input("weight")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND})
        .AutoContiguous();
    this->Input("bias")
        .ParamType(OPTIONAL)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND})
        .AutoContiguous();
    this->Input("query_start_loc")
        .ParamType(OPTIONAL)
        .DataType({ge::DT_INT32})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND})
        .AutoContiguous();
    this->Input("num_accepted_tokens")
        .ParamType(OPTIONAL)
        .DataType({ge::DT_INT32})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND})
        .AutoContiguous();
    this->Input("conv_state_indices")
        .ParamType(OPTIONAL)
        .DataType({ge::DT_INT32})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND})
        .AutoContiguous();
    this->Output("output")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BF16})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND})
        .AutoContiguous();
    this->Attr("activation")
        .AttrType(OPTIONAL)
        .String("");
    this->Attr("pad_slot_id")
        .AttrType(OPTIONAL)
        .Int(-1);
        this->AICore().AddConfig("ascend910b");
    }
};
OP_ADD(CausalConv1dUpdate);
} // namespace ops
