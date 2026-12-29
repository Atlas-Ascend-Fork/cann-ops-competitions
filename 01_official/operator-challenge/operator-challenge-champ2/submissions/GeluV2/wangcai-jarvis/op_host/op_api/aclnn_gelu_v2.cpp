#include "aclnn_gelu_v2.h"
#include "gelu_v2.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_util.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/platform.h"

using namespace op;

namespace {

constexpr size_t MAX_GELU_V2_RANK = 8;

const std::initializer_list<DataType> kSupportedDtypes = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_BF16};

bool CheckNotNull(const aclTensor *x, const aclTensor *y)
{
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(y, return false);
    return true;
}

bool CheckDtype(const aclTensor *x, const aclTensor *y)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(x, kSupportedDtypes, return false);
    OP_CHECK_DTYPE_NOT_MATCH(y, x->GetDataType(), return false);
    return true;
}

bool CheckFormat(const aclTensor *x, const aclTensor *y)
{
    if (op::IsPrivateFormat(x->GetStorageFormat()) || op::IsPrivateFormat(y->GetStorageFormat())) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "GeluV2 supports public tensor formats only.");
        return false;
    }
    return true;
}

bool CheckShape(const aclTensor *x, const aclTensor *y)
{
    OP_CHECK_MAX_DIM(x, MAX_GELU_V2_RANK, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(y, x, return false);
    return true;
}

bool HasDenseViewLayout(const aclTensor *tensor)
{
    if (tensor == nullptr || tensor->GetViewOffset() != 0) {
        return false;
    }
    const auto &shape = tensor->GetViewShape();
    const auto &strides = tensor->GetViewStrides();
    if (strides.size() != shape.GetDimNum()) {
        return false;
    }
    int64_t expectedStride = 1;
    for (int64_t i = static_cast<int64_t>(shape.GetDimNum()) - 1; i >= 0; --i) {
        const int64_t dim = shape.GetDim(static_cast<size_t>(i));
        if (dim < 0 || strides[static_cast<size_t>(i)] != expectedStride) {
            return false;
        }
        if (dim != 0 && expectedStride > INT64_MAX / dim) {
            return false;
        }
        expectedStride *= dim;
    }
    return true;
}

bool HasMatchingStorageAndViewShape(const aclTensor *tensor)
{
    const auto &storageShape = tensor->GetStorageShape();
    const auto &viewShape = tensor->GetViewShape();
    return storageShape.GetDimNum() == 0 || storageShape == viewShape;
}

bool CanAccessStorageDirectly(const aclTensor *tensor)
{
    return HasDenseViewLayout(tensor) && HasMatchingStorageAndViewShape(tensor);
}

aclnnStatus CheckParams(const aclTensor *x, const aclTensor *y)
{
    CHECK_RET(CheckNotNull(x, y), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtype(x, y), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckFormat(x, y), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(x, y), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

}  // namespace

aclnnStatus aclnnGeluV2GetWorkspaceSize(const aclTensor *x, const aclTensor *y, uint64_t *workspaceSize,
                                        aclOpExecutor **executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnGeluV2, DFX_IN(x), DFX_OUT(y));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(x, y);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (x->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    const aclTensor *contiguousX = x;
    if (!CanAccessStorageDirectly(x)) {
        contiguousX = l0op::Contiguous(x, uniqueExecutor.get());
        CHECK_RET(contiguousX != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    const aclTensor *geluResult = nullptr;
    if (CanAccessStorageDirectly(y)) {
        geluResult =
            l0op::WangcaiGeluV2(contiguousX, const_cast<aclTensor *>(y), uniqueExecutor.get());
    } else {
        geluResult = l0op::WangcaiGeluV2(contiguousX, uniqueExecutor.get());
        CHECK_RET(geluResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
        geluResult = l0op::ViewCopy(geluResult, y, uniqueExecutor.get());
    }
    CHECK_RET(geluResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnGeluV2(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                        const aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnGeluV2);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
