#include <iostream>
#include <vector>
#include <cstdio>
#include <cstdint>

#include "acl/acl.h"
#include "aclnn_depthwise_conv2_d.h"

#define CHECK_RET(cond, return_expr)                                                                                   \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            return_expr;                                                                                               \
        }                                                                                                              \
    } while (0)

#define LOG_PRINT(message, ...)                                                                                        \
    do {                                                                                                               \
        printf(message, ##__VA_ARGS__);                                                                                \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

// 示例的输入、权重、偏置和输出均为连续 FP32 张量。
int CreateAclTensor(const std::vector<float>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclTensor** tensor)
{
    const auto size = hostData.size() * sizeof(float);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), aclDataType::ACL_FLOAT, strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return *tensor == nullptr ? -1 : ACL_SUCCESS;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 构造模板示例，单位步长和一圈零填充保持空间大小不变。
    constexpr int64_t stride = 1;
    constexpr int64_t pad = 1;
    constexpr int64_t dilation = 1;
    aclTensor* x = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* w = nullptr;
    void* wDeviceAddr = nullptr;
    aclTensor* b = nullptr;
    void* bDeviceAddr = nullptr;
    std::vector<int64_t> xShape = {1, 4, 8, 8};
    std::vector<float> xHostData(GetShapeSize(xShape), 1);
    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, &x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::vector<int64_t> wShape = {4, 1, 3, 3};
    std::vector<float> wHostData(GetShapeSize(wShape), 1);
    ret = CreateAclTensor(wHostData, wShape, &wDeviceAddr, &w);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::vector<int64_t> bShape = {4};
    std::vector<float> bHostData(GetShapeSize(bShape), 1);
    ret = CreateAclTensor(bHostData, bShape, &bDeviceAddr, &b);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 构造输出 tensor
    aclTensor* y = nullptr;
    void* yDeviceAddr = nullptr;
    const auto& yShape = xShape;
    std::vector<float> yHostData(GetShapeSize(yShape), 0);
    ret = CreateAclTensor(yHostData, yShape, &yDeviceAddr, &y);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 调用 aclnnDepthwiseConv2DGetWorkspaceSize 第一段接口
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnDepthwiseConv2DGetWorkspaceSize(x, w, b, stride, pad, dilation, y, &workspaceSize, &executor);
    CHECK_RET(ret == 0, LOG_PRINT("aclnnDepthwiseConv2DGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    // 申请 workspace
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // 调用 aclnnDepthwiseConv2D 第二段接口
    ret = aclnnDepthwiseConv2D(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == 0, LOG_PRINT("aclnnDepthwiseConv2D failed. ERROR: %d\n", ret); return ret);

    // 同步等待
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 释放资源
    aclDestroyTensor(x);
    aclrtFree(xDeviceAddr);
    aclDestroyTensor(w);
    aclrtFree(wDeviceAddr);
    aclDestroyTensor(b);
    aclrtFree(bDeviceAddr);

    aclDestroyTensor(y);
    aclrtFree(yDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
