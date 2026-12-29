#include "gelu_v2.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(WangcaiGeluV2);

const aclTensor *WangcaiGeluV2(const aclTensor *x, aclOpExecutor *executor)
{
    if (x == nullptr || executor == nullptr) {
        return nullptr;
    }
    auto out = executor->AllocTensor(x->GetViewShape(), x->GetDataType());
    return WangcaiGeluV2(x, out, executor);
}

const aclTensor *WangcaiGeluV2(const aclTensor *x, aclTensor *y, aclOpExecutor *executor)
{
    if (x == nullptr || y == nullptr || executor == nullptr) {
        return nullptr;
    }
    L0_DFX(WangcaiGeluV2, x, y);
    const auto npuArch = GetCurrentPlatformInfo().GetCurNpuArch();
    OP_CHECK(npuArch == NpuArch::DAV_2201,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "WangcaiGeluV2 only supports DAV_2201, npuArch=%d.",
                     static_cast<int>(npuArch)),
             return nullptr);
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(WangcaiGeluV2, OP_INPUT(x), OP_OUTPUT(y));
    OP_CHECK_ADD_TO_LAUNCHER_LIST_AICORE(ret != ACLNN_SUCCESS, return nullptr,
                                         "WangcaiGeluV2 ADD_TO_LAUNCHER_LIST_AICORE failed.");
    return y;
}

}  // namespace l0op
