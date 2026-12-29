#ifndef GELU_V2_OP_API_LEVEL0_H_
#define GELU_V2_OP_API_LEVEL0_H_

#include "opdev/op_executor.h"

namespace l0op {
const aclTensor *WangcaiGeluV2(const aclTensor *x, aclOpExecutor *executor);
const aclTensor *WangcaiGeluV2(const aclTensor *x, aclTensor *y, aclOpExecutor *executor);
}

#endif
