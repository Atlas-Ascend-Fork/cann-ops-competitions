#include <iostream>
#include <vector>
#include <cstring>
#include <cstdint>
#include <algorithm>
#include "acl/acl.h"
#include "aclnn_mhc_sinkhorn_grad.h"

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

#include <cmath>
#include <chrono>
#include <random>

static void GenerateSinkhornForward(
    int64_t T, int64_t n, int64_t numIters,
    std::vector<float>& gradOut,
    std::vector<float>& normOut,
    std::vector<float>& sumOut,
    uint32_t seed = 42)
{
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    int64_t n2 = n * n;
    gradOut.resize(T * n2);
    normOut.resize(2 * numIters * T * n2);
    sumOut.assign(2 * numIters * T * n, 0.0f);

    for (auto& v : gradOut) {
        v = dist(rng);
    }

    // Step 0: row-wise softmax
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t r = 0; r < n; ++r) {
            float rowMax = -1e30f;
            float rowLogits[8];
            for (int64_t c = 0; c < n; ++c) {
                rowLogits[c] = dist(rng);
                if (rowLogits[c] > rowMax) rowMax = rowLogits[c];
            }
            float rowSum = 0.0f;
            for (int64_t c = 0; c < n; ++c) {
                rowLogits[c] = std::exp(rowLogits[c] - rowMax);
                rowSum += rowLogits[c];
            }
            for (int64_t c = 0; c < n; ++c) {
                normOut[(0 * T + t) * n2 + r * n + c] = rowLogits[c] / rowSum;
            }
        }
    }

    for (int64_t k = 1; k < 2 * numIters; ++k) {
        const float* prevNorm = normOut.data() + (k - 1) * T * n2;
        float* curNorm = normOut.data() + k * T * n2;
        float* curSum = sumOut.data() + k * T * n;
        if ((k & 1) == 1) {
            // Col normalization
            for (int64_t t = 0; t < T; ++t) {
                for (int64_t c = 0; c < n; ++c) {
                    float s = 0.0f;
                    for (int64_t r = 0; r < n; ++r) {
                        s += prevNorm[t * n2 + r * n + c];
                    }
                    curSum[t * n + c] = s;
                    for (int64_t r = 0; r < n; ++r) {
                        curNorm[t * n2 + r * n + c] = prevNorm[t * n2 + r * n + c] / s;
                    }
                }
            }
        } else {
            // Row normalization
            for (int64_t t = 0; t < T; ++t) {
                for (int64_t r = 0; r < n; ++r) {
                    float s = 0.0f;
                    for (int64_t c = 0; c < n; ++c) {
                        s += prevNorm[t * n2 + r * n + c];
                    }
                    curSum[t * n + r] = s;
                    for (int64_t c = 0; c < n; ++c) {
                        curNorm[t * n2 + r * n + c] = prevNorm[t * n2 + r * n + c] / s;
                    }
                }
            }
        }
    }
}

#pragma GCC optimize("fp-contract=off")

static float ReduceTree(const float* p, int64_t stride, int64_t n, bool isRow)
{
    volatile float v[8];
    for (int64_t i = 0; i < n; ++i) {
        v[i] = p[i * stride];
    }
    if (n == 8) {
        volatile float s04 = v[0] + v[4];
        volatile float s15 = v[1] + v[5];
        volatile float s26 = v[2] + v[6];
        volatile float s37 = v[3] + v[7];
        volatile float s01 = s04 + s15;
        volatile float s02 = s01 + s26;
        return s02 + s37;
    } else if (n == 6) {
        if (!isRow) {
            volatile float acc = v[0] + v[4];
            acc = acc + v[5];
            acc = acc + v[1];
            acc = acc + v[2];
            return acc + v[3];
        } else {
            volatile float s45 = v[4] + v[5];
            volatile float acc = v[0] + s45;
            acc = acc + v[1];
            acc = acc + v[2];
            return acc + v[3];
        }
    } else {
        volatile float acc = v[0] + v[1];
        for (int64_t i = 2; i < n; ++i) {
            acc = acc + v[i];
        }
        return acc;
    }
}

static void CpuReference(
    int64_t T, int64_t n, int64_t numIters,
    const std::vector<float>& gradOut,
    const std::vector<float>& normOut,
    const std::vector<float>& sumOut,
    std::vector<float>& golden)
{
    int64_t n2 = n * n;
    golden = gradOut;

    for (int64_t t = 0; t < T; ++t) {
        float* g = golden.data() + t * n2;
        float prod[64];
        for (int64_t k = 2 * numIters - 1; k >= 0; --k) {
            const float* nm = normOut.data() + (k * T + t) * n2;
            const float* sm = sumOut.data() + (k * T + t) * n;
            for (int64_t idx = 0; idx < n2; ++idx) {
                volatile float gm_v = g[idx];
                volatile float nm_v = nm[idx];
                prod[idx] = gm_v * nm_v;
            }
            if ((k & 1) == 1) {
                for (int64_t c = 0; c < n; ++c) {
                    float dot = ReduceTree(prod + c, n, n, false);
                    float invS = sm[c];
                    for (int64_t r = 0; r < n; ++r) {
                        volatile float diff = g[r * n + c] - dot;
                        g[r * n + c] = diff / invS;
                    }
                }
            } else if (k > 0) {
                for (int64_t r = 0; r < n; ++r) {
                    float dot = ReduceTree(prod + r * n, 1, n, true);
                    float invS = sm[r];
                    for (int64_t c = 0; c < n; ++c) {
                        volatile float diff = g[r * n + c] - dot;
                        g[r * n + c] = diff / invS;
                    }
                }
            } else {
                for (int64_t r = 0; r < n; ++r) {
                    float dot = ReduceTree(prod + r * n, 1, n, true);
                    for (int64_t c = 0; c < n; ++c) {
                        volatile float diff = g[r * n + c] - dot;
                        g[r * n + c] = diff * nm[r * n + c];
                    }
                }
            }
        }
    }
}

static void GenerateRandomInputs(
    int64_t T, int64_t n, int64_t numIters,
    std::vector<float>& gradOut,
    std::vector<float>& normOut,
    std::vector<float>& sumOut,
    uint32_t seed = 42)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> distG(-1.0f, 1.0f);
    std::uniform_real_distribution<float> distN(1e-5f, 1.0f);
    std::uniform_real_distribution<float> distS(1e-5f, static_cast<float>(n));

    int64_t n2 = n * n;
    gradOut.resize(T * n2);
    normOut.resize(2 * numIters * T * n2);
    sumOut.resize(2 * numIters * T * n);

    for (auto& v : gradOut) v = distG(rng);
    for (auto& v : normOut) v = distN(rng);
    for (auto& v : sumOut) v = distS(rng);
}

struct TestCase {
    std::string name;
    std::vector<int64_t> gradShape;
    int64_t numIters;
    bool randomMode;
};

static int RunCase(aclrtStream stream, const TestCase& tc, double& totalUsOut)
{
    int64_t n = tc.gradShape.back();
    int64_t T = 1;
    for (size_t i = 0; i + 2 < tc.gradShape.size(); ++i) {
        T *= tc.gradShape[i];
    }
    int64_t K = tc.numIters;

    std::vector<float> gradOutHost, normOutHost, sumOutHost, goldenHost;
    if (tc.randomMode) {
        GenerateRandomInputs(T, n, K, gradOutHost, normOutHost, sumOutHost, 42);
    } else {
        GenerateSinkhornForward(T, n, K, gradOutHost, normOutHost, sumOutHost, 42);
    }
    CpuReference(T, n, K, gradOutHost, normOutHost, sumOutHost, goldenHost);

    std::vector<int64_t> normShape = {2 * K, T, n, n};
    std::vector<int64_t> sumShape = {2 * K, T, n};
    std::vector<float> gradInHost(T * n * n, 0.0f);

    aclTensor *gradOutput = nullptr, *normOut = nullptr, *sumOut = nullptr, *gradInput = nullptr;
    void *gradOutDev = nullptr, *normOutDev = nullptr, *sumOutDev = nullptr, *gradInDev = nullptr;

    CHECK_RET(CreateAclTensor(gradOutHost, tc.gradShape, &gradOutDev, aclDataType::ACL_FLOAT, &gradOutput) == 0, return -1);
    CHECK_RET(CreateAclTensor(normOutHost, normShape, &normOutDev, aclDataType::ACL_FLOAT, &normOut) == 0, return -1);
    CHECK_RET(CreateAclTensor(sumOutHost, sumShape, &sumOutDev, aclDataType::ACL_FLOAT, &sumOut) == 0, return -1);
    CHECK_RET(CreateAclTensor(gradInHost, tc.gradShape, &gradInDev, aclDataType::ACL_FLOAT, &gradInput) == 0, return -1);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnMhcSinkhornGradGetWorkspaceSize(gradOutput, normOut, sumOut, gradInput, &workspaceSize, &executor);
    CHECK_RET(ret == 0, LOG_PRINT("GetWorkspaceSize failed: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        CHECK_RET(aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, return -1);
    }

    ret = aclnnMhcSinkhornGrad(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == 0, LOG_PRINT("aclnnMhcSinkhornGrad failed: %d\n", ret); return ret);
    CHECK_RET(aclrtSynchronizeStream(stream) == ACL_SUCCESS, return -1);

    size_t outBytes = gradInHost.size() * sizeof(float);
    CHECK_RET(aclrtMemcpy(gradInHost.data(), outBytes, gradInDev, outBytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS, return -1);

    double sumRelErr = 0.0;
    double maxRelErr = 0.0;
    double maxAbsErr = 0.0;
    size_t badCount = 0;
    size_t finiteCount = 0;
    for (size_t i = 0; i < gradInHost.size(); ++i) {
        float a = gradInHost[i], b = goldenHost[i];
        if (std::isnan(a) && std::isnan(b)) continue;
        if (std::isinf(a) && std::isinf(b) && (a > 0) == (b > 0)) continue;
        if (std::isnan(a) != std::isnan(b) || std::isinf(a) != std::isinf(b)) {
            badCount++;
            continue;
        }
        finiteCount++;
        double absErr = std::abs(static_cast<double>(a) - static_cast<double>(b));
        double gAbs = std::abs(static_cast<double>(b));
        double denom = std::max(gAbs, 1e-6);
        double relErr = absErr / denom;
        sumRelErr += relErr;
        if (relErr > maxRelErr) maxRelErr = relErr;
        if (absErr > maxAbsErr) maxAbsErr = absErr;
        if (absErr > 1e-4 + 1e-4 * gAbs) {
            badCount++;
        }
    }
    double mere = (finiteCount > 0) ? (sumRelErr / finiteCount) : 0.0;
    bool pass = (badCount == 0);

    // Warmup + measure kernel execution time with aclrtEvent over 40 iterations
    for (int it = 0; it < 5; ++it) {
        uint64_t ws = 0;
        aclOpExecutor* ex = nullptr;
        aclnnMhcSinkhornGradGetWorkspaceSize(gradOutput, normOut, sumOut, gradInput, &ws, &ex);
        aclnnMhcSinkhornGrad(workspaceAddr, ws, ex, stream);
    }
    aclrtSynchronizeStream(stream);

    const int benchIters = 40;
    aclrtEvent startEv, endEv;
    aclrtCreateEvent(&startEv);
    aclrtCreateEvent(&endEv);
    aclrtRecordEvent(startEv, stream);
    for (int it = 0; it < benchIters; ++it) {
        uint64_t ws = 0;
        aclOpExecutor* ex = nullptr;
        aclnnMhcSinkhornGradGetWorkspaceSize(gradOutput, normOut, sumOut, gradInput, &ws, &ex);
        aclnnMhcSinkhornGrad(workspaceAddr, ws, ex, stream);
    }
    aclrtRecordEvent(endEv, stream);
    aclrtSynchronizeStream(stream);
    float totalMs = 0.0f;
    aclrtEventElapsedTime(&totalMs, startEv, endEv);
    aclrtDestroyEvent(startEv);
    aclrtDestroyEvent(endEv);
    double avgUs = (totalMs * 1000.0) / benchIters;
    totalUsOut += avgUs;

    LOG_PRINT("[%s] %-24s T=%-6lld n=%lld K=%-3lld | bad=%zu/%zu MERE=%.3e MARE=%.3e | avg=%.2f us\n",
              pass ? "PASS" : "FAIL", tc.name.c_str(), (long long)T, (long long)n, (long long)K,
              badCount, gradInHost.size(), mere, maxRelErr, avgUs);

    aclDestroyTensor(gradOutput);
    aclDestroyTensor(normOut);
    aclDestroyTensor(sumOut);
    aclDestroyTensor(gradInput);
    aclrtFree(gradOutDev);
    aclrtFree(normOutDev);
    aclrtFree(sumOutDev);
    aclrtFree(gradInDev);
    if (workspaceSize > 0) aclrtFree(workspaceAddr);

    return pass ? 0 : -1;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    CHECK_RET(Init(deviceId, &stream) == 0, return -1);

    std::vector<TestCase> cases = {
        {"judge_c01_T1_n4_K1",      {1, 4, 4},       1,   false},
        {"judge_c02_T4_n4_K3",      {4, 4, 4},       3,   false},
        {"judge_c03_T2_n6_K3",      {2, 6, 6},       3,   false},
        {"judge_c04_T8_n8_K5",      {8, 8, 8},       5,   false},
        {"judge_c05_T16_n4_K20",    {16, 4, 4},      20,  false},
        {"judge_c06_T125_n6_K20",   {125, 6, 6},     20,  false},
        {"judge_c07_T256_n8_K20",   {256, 8, 8},     20,  true},
        {"judge_c08_T1024_n4_K20",  {1024, 4, 4},    20,  false},
        {"judge_c09_T4099_n6_K15",  {4099, 6, 6},    15,  true},
        {"judge_c10_T2048_n8_K20",  {2048, 8, 8},    20,  true},
        {"judge_c11_T16384_n4_K20", {16384, 4, 4},   20,  false},
        {"judge_c12_T4096_n8_K20",  {4096, 8, 8},    20,  true},
        {"judge_c13_T1024_n8_K100", {1024, 8, 8},    100, true},
        {"judge_c14_T16396_n6_K20", {16396, 6, 6},   20,  true},
        {"judge_c15_T32768_n8_K10", {32768, 8, 8},   10,  true},
    };

    int allOk = 0;
    double totalUs = 0.0;
    for (const auto& tc : cases) {
        if (RunCase(stream, tc, totalUs) != 0) {
            allOk = -1;
        }
    }
    LOG_PRINT("=== TOTAL 15 JUDGE CASES TIME: %.2f us ===\n", totalUs);

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return allOk;
}
