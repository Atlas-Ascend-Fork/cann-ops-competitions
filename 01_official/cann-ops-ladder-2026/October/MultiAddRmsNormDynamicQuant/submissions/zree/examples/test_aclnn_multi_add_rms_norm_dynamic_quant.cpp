#include <iostream>
#include <vector>
#include <cstring>
#include <cstdint>
#include <algorithm>
#include "acl/acl.h"
#include "aclnn_multi_add_rms_norm_dynamic_quant.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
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


static uint16_t FloatToHalf(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(float));
    uint32_t sign = (bits >> 16) & 0x8000;
    int32_t exp = ((bits >> 23) & 0xff) - 127 + 15;
    uint32_t mant = (bits >> 13) & 0x3ff;
    if (exp <= 0) return sign;
    if (exp >= 31) return sign | 0x7c00;
    return sign | (exp << 10) | mant;
}

static uint16_t FloatToBFloat16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(float));
    return (uint16_t)(bits >> 16);
}

template <typename T>
int CreateAclTensor(
    const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
    aclTensor** tensor)
{
    auto elemCount = GetShapeSize(shape);
    int64_t elemSize = sizeof(T);
    switch (dataType) {
        case aclDataType::ACL_FLOAT16:
        case aclDataType::ACL_BF16:
        case aclDataType::ACL_INT16:
        case aclDataType::ACL_UINT16:
            elemSize = 2;
            break;
        case aclDataType::ACL_INT8:
        case aclDataType::ACL_UINT8:
        case aclDataType::ACL_BOOL:
            elemSize = 1;
            break;
        case aclDataType::ACL_INT64:
        case aclDataType::ACL_UINT64:
        case aclDataType::ACL_DOUBLE:
            elemSize = 8;
            break;
        default:
            break;
    }
    auto size = elemCount * elemSize;
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    std::vector<uint8_t> convBuf(size);
    if (dataType == aclDataType::ACL_FLOAT16) {
        for (int64_t i = 0; i < elemCount; i++) {
            uint16_t h = FloatToHalf(static_cast<float>(hostData[i]));
            memcpy(convBuf.data() + i * 2, &h, 2);
        }
    } else if (dataType == aclDataType::ACL_BF16) {
        for (int64_t i = 0; i < elemCount; i++) {
            uint16_t b = FloatToBFloat16(static_cast<float>(hostData[i]));
            memcpy(convBuf.data() + i * 2, &b, 2);
        }
    } else if (dataType == aclDataType::ACL_DOUBLE) {
        for (int64_t i = 0; i < elemCount; i++) {
            double d = static_cast<double>(hostData[i]);
            memcpy(convBuf.data() + i * 8, &d, 8);
        }
    } else {
        auto copySize = std::min((int64_t)(elemCount * sizeof(T)), size);
        memcpy(convBuf.data(), hostData.data(), copySize);
    }
    ret = aclrtMemcpy(*deviceAddr, size, convBuf.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
        *deviceAddr);
    return 0;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 构造输入 tensor
    aclTensor* x1a = nullptr;
    void* x1aDeviceAddr = nullptr;
    aclTensor* x1b = nullptr;
    void* x1bDeviceAddr = nullptr;
    aclTensor* x1c = nullptr;
    void* x1cDeviceAddr = nullptr;
    aclTensor* x1d = nullptr;
    void* x1dDeviceAddr = nullptr;
    aclTensor* x1e = nullptr;
    void* x1eDeviceAddr = nullptr;
    aclTensor* x2 = nullptr;
    void* x2DeviceAddr = nullptr;
    aclTensor* gamma = nullptr;
    void* gammaDeviceAddr = nullptr;
    aclTensor* smoothScale1 = nullptr;
    void* smoothScale1DeviceAddr = nullptr;
    aclTensor* smoothScale2 = nullptr;
    void* smoothScale2DeviceAddr = nullptr;
    std::vector<int64_t> x1aShape = {1, 64};
    std::vector<float> x1aHostData(64, 1);
    ret = CreateAclTensor(x1aHostData, x1aShape, &x1aDeviceAddr, aclDataType::ACL_FLOAT16, &x1a);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::vector<int64_t> x1bShape = {1, 64};
    std::vector<float> x1bHostData(64, 1);
    ret = CreateAclTensor(x1bHostData, x1bShape, &x1bDeviceAddr, aclDataType::ACL_FLOAT16, &x1b);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::vector<int64_t> x1cShape = {1, 64};
    std::vector<float> x1cHostData(64, 1);
    ret = CreateAclTensor(x1cHostData, x1cShape, &x1cDeviceAddr, aclDataType::ACL_FLOAT16, &x1c);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::vector<int64_t> x1dShape = {1, 64};
    std::vector<float> x1dHostData(64, 1);
    ret = CreateAclTensor(x1dHostData, x1dShape, &x1dDeviceAddr, aclDataType::ACL_FLOAT16, &x1d);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::vector<int64_t> x1eShape = {1, 64};
    std::vector<float> x1eHostData(64, 1);
    ret = CreateAclTensor(x1eHostData, x1eShape, &x1eDeviceAddr, aclDataType::ACL_FLOAT16, &x1e);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::vector<int64_t> x2Shape = {1, 64};
    std::vector<float> x2HostData(64, 1);
    ret = CreateAclTensor(x2HostData, x2Shape, &x2DeviceAddr, aclDataType::ACL_FLOAT16, &x2);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::vector<int64_t> gammaShape = {64};
    std::vector<float> gammaHostData(64, 1);
    ret = CreateAclTensor(gammaHostData, gammaShape, &gammaDeviceAddr, aclDataType::ACL_FLOAT16, &gamma);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::vector<int64_t> smoothScale1Shape = {64};
    std::vector<float> smoothScale1HostData(64, 1);
    ret = CreateAclTensor(smoothScale1HostData, smoothScale1Shape, &smoothScale1DeviceAddr, aclDataType::ACL_FLOAT16, &smoothScale1);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::vector<int64_t> smoothScale2Shape = {64};
    std::vector<float> smoothScale2HostData(64, 1);
    ret = CreateAclTensor(smoothScale2HostData, smoothScale2Shape, &smoothScale2DeviceAddr, aclDataType::ACL_FLOAT16, &smoothScale2);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 构造输出 tensor
    aclTensor* y1 = nullptr;
    void* y1DeviceAddr = nullptr;
    aclTensor* y2 = nullptr;
    void* y2DeviceAddr = nullptr;
    aclTensor* x = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* y = nullptr;
    void* yDeviceAddr = nullptr;
    aclTensor* scale1 = nullptr;
    void* scale1DeviceAddr = nullptr;
    aclTensor* scale2 = nullptr;
    void* scale2DeviceAddr = nullptr;
    std::vector<int64_t> y1Shape = {1, 64};
    std::vector<int8_t> y1HostData(64, 0);
    ret = CreateAclTensor(y1HostData, y1Shape, &y1DeviceAddr, aclDataType::ACL_INT8, &y1);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::vector<int64_t> y2Shape = {1, 64};
    std::vector<int8_t> y2HostData(64, 0);
    ret = CreateAclTensor(y2HostData, y2Shape, &y2DeviceAddr, aclDataType::ACL_INT8, &y2);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::vector<int64_t> xShape = {1, 64};
    std::vector<float> xHostData(64, 0);
    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::vector<int64_t> yShape = {1, 64};
    std::vector<float> yHostData(64, 0);
    ret = CreateAclTensor(yHostData, yShape, &yDeviceAddr, aclDataType::ACL_FLOAT16, &y);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::vector<int64_t> scale1Shape = {1};
    std::vector<float> scale1HostData(1, 0);
    ret = CreateAclTensor(scale1HostData, scale1Shape, &scale1DeviceAddr, aclDataType::ACL_FLOAT, &scale1);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::vector<int64_t> scale2Shape = {1};
    std::vector<float> scale2HostData(1, 0);
    ret = CreateAclTensor(scale2HostData, scale2Shape, &scale2DeviceAddr, aclDataType::ACL_FLOAT, &scale2);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    

    // 调用 aclnnMultiAddRmsNormDynamicQuantGetWorkspaceSize 第一段接口
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnMultiAddRmsNormDynamicQuantGetWorkspaceSize(x1a, x1b, x1c, x1d, x1e, x2, gamma, smoothScale1, smoothScale2, 1e-06f, y1, y2, x, y, scale1, scale2, &workspaceSize, &executor);
    CHECK_RET(ret == 0, LOG_PRINT("aclnnMultiAddRmsNormDynamicQuantGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    // 申请 workspace
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // 调用 aclnnMultiAddRmsNormDynamicQuant 第二段接口
    ret = aclnnMultiAddRmsNormDynamicQuant(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == 0, LOG_PRINT("aclnnMultiAddRmsNormDynamicQuant failed. ERROR: %d\n", ret); return ret);

    // 同步等待
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 释放资源
    aclDestroyTensor(x1a);
    aclrtFree(x1aDeviceAddr);
    aclDestroyTensor(x1b);
    aclrtFree(x1bDeviceAddr);
    aclDestroyTensor(x1c);
    aclrtFree(x1cDeviceAddr);
    aclDestroyTensor(x1d);
    aclrtFree(x1dDeviceAddr);
    aclDestroyTensor(x1e);
    aclrtFree(x1eDeviceAddr);
    aclDestroyTensor(x2);
    aclrtFree(x2DeviceAddr);
    aclDestroyTensor(gamma);
    aclrtFree(gammaDeviceAddr);
    aclDestroyTensor(smoothScale1);
    aclrtFree(smoothScale1DeviceAddr);
    aclDestroyTensor(smoothScale2);
    aclrtFree(smoothScale2DeviceAddr);
    
    aclDestroyTensor(y1);
    aclrtFree(y1DeviceAddr);
    aclDestroyTensor(y2);
    aclrtFree(y2DeviceAddr);
    aclDestroyTensor(x);
    aclrtFree(xDeviceAddr);
    aclDestroyTensor(y);
    aclrtFree(yDeviceAddr);
    aclDestroyTensor(scale1);
    aclrtFree(scale1DeviceAddr);
    aclDestroyTensor(scale2);
    aclrtFree(scale2DeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
