#include <iostream>
#include <vector>
#include <cstring>
#include <cstdint>
#include <algorithm>
#include "acl/acl.h"
#include "aclnn_causal_conv1d_update.h"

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
    aclTensor* x = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* conv_state = nullptr;
    void* conv_stateDeviceAddr = nullptr;
    aclTensor* weight = nullptr;
    void* weightDeviceAddr = nullptr;
    aclTensor* bias = nullptr;
    void* biasDeviceAddr = nullptr;
    aclTensor* query_start_loc = nullptr;
    void* query_start_locDeviceAddr = nullptr;
    aclTensor* num_accepted_tokens = nullptr;
    void* num_accepted_tokensDeviceAddr = nullptr;
    aclTensor* conv_state_indices = nullptr;
    void* conv_state_indicesDeviceAddr = nullptr;
    std::vector<int64_t> xShape = {63318, 16};
    std::vector<float> xHostData(1013088, 1);
    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::vector<int64_t> conv_stateShape = {128, 8, 16};
    std::vector<float> conv_stateHostData(16384, 1);
    ret = CreateAclTensor(conv_stateHostData, conv_stateShape, &conv_stateDeviceAddr, aclDataType::ACL_BF16, &conv_state);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::vector<int64_t> weightShape = {4, 16};
    std::vector<float> weightHostData(64, 1);
    ret = CreateAclTensor(weightHostData, weightShape, &weightDeviceAddr, aclDataType::ACL_BF16, &weight);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::vector<int64_t> biasShape = {16};
    std::vector<float> biasHostData(16, 1);
    ret = CreateAclTensor(biasHostData, biasShape, &biasDeviceAddr, aclDataType::ACL_BF16, &bias);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::vector<int64_t> query_start_locShape = {5};
    std::vector<int32_t> query_start_locHostData(5, 1);
    ret = CreateAclTensor(query_start_locHostData, query_start_locShape, &query_start_locDeviceAddr, aclDataType::ACL_INT32, &query_start_loc);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::vector<int64_t> num_accepted_tokensShape = {4};
    std::vector<int32_t> num_accepted_tokensHostData(4, 1);
    ret = CreateAclTensor(num_accepted_tokensHostData, num_accepted_tokensShape, &num_accepted_tokensDeviceAddr, aclDataType::ACL_INT32, &num_accepted_tokens);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::vector<int64_t> conv_state_indicesShape = {4};
    std::vector<int32_t> conv_state_indicesHostData(4, 1);
    ret = CreateAclTensor(conv_state_indicesHostData, conv_state_indicesShape, &conv_state_indicesDeviceAddr, aclDataType::ACL_INT32, &conv_state_indices);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 构造输出 tensor
    aclTensor* output = nullptr;
    void* outputDeviceAddr = nullptr;
    std::vector<int64_t> outputShape = {63318, 16};
    std::vector<float> outputHostData(1013088, 0);
    ret = CreateAclTensor(outputHostData, outputShape, &outputDeviceAddr, aclDataType::ACL_BF16, &output);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    

    // 调用 aclnnCausalConv1dUpdateGetWorkspaceSize 第一段接口
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnCausalConv1dUpdateGetWorkspaceSize(x, conv_state, weight, bias, query_start_loc, num_accepted_tokens, conv_state_indices, "silu", -1, output, &workspaceSize, &executor);
    CHECK_RET(ret == ACLNN_SUCCESS, LOG_PRINT("aclnnCausalConv1dUpdateGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    // 申请 workspace
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // 调用 aclnnCausalConv1dUpdate 第二段接口
    ret = aclnnCausalConv1dUpdate(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACLNN_SUCCESS, LOG_PRINT("aclnnCausalConv1dUpdate failed. ERROR: %d\n", ret); return ret);

    // 同步等待
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 释放资源
    aclDestroyTensor(x);
    aclrtFree(xDeviceAddr);
    aclDestroyTensor(conv_state);
    aclrtFree(conv_stateDeviceAddr);
    aclDestroyTensor(weight);
    aclrtFree(weightDeviceAddr);
    aclDestroyTensor(bias);
    aclrtFree(biasDeviceAddr);
    aclDestroyTensor(query_start_loc);
    aclrtFree(query_start_locDeviceAddr);
    aclDestroyTensor(num_accepted_tokens);
    aclrtFree(num_accepted_tokensDeviceAddr);
    aclDestroyTensor(conv_state_indices);
    aclrtFree(conv_state_indicesDeviceAddr);
    
    aclDestroyTensor(output);
    aclrtFree(outputDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    if (executor != nullptr) {
        aclDestroyOpExecutor(executor);
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
