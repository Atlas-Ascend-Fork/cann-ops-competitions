#include "register/register.h"

namespace domi {
REGISTER_CUSTOM_OP("GateGateUpAct")
    .FrameworkType(ONNX)
    .OriginOpType("GateGateUpAct")
    .ParseParamsByOperatorFn(AutoMappingByOpFn);
}  // namespace domi
