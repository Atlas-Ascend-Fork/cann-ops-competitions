#include "conv2_d_tiling.h"
#include "../../../op_kernel/conv2_d.cpp"
#include <array>
#include <vector>
#include <iostream>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include "gtest/gtest.h"
#include "tikicpulib.h"
using namespace std;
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
class Conv2DKernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "Conv2DKernelTest SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "Conv2DKernelTest TearDown" << endl;
    }
};
TEST_F(Conv2DKernelTest, test_kernel_run)
{
    constexpr size_t size = 401408;
    constexpr size_t tilingDataSize = sizeof(Conv2DTilingData);
    constexpr uint32_t numBlocks = 1;
    constexpr size_t inputByteSize = 401408 * 2;
    constexpr size_t weightByteSize = 73728 * 2;
    constexpr size_t biasByteSize = 128 * 2;
    constexpr size_t outputByteSize = 802816 * 2;
    std::vector<float> inputHost(401408, 1);
    std::vector<float> weightHost(73728, 1);
    std::vector<float> biasHost(128, 1);
    std::vector<float> outputHost(802816, 0);
    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* weight = (uint8_t*)AscendC::GmAlloc(weightByteSize);
    uint8_t* bias = (uint8_t*)AscendC::GmAlloc(biasByteSize);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    for (size_t _i = 0; _i < 401408; _i++) { uint16_t _h = FloatToHalf(inputHost[_i]); memcpy(input + _i * 2, &_h, 2); }
    for (size_t _i = 0; _i < 73728; _i++) { uint16_t _h = FloatToHalf(weightHost[_i]); memcpy(weight + _i * 2, &_h, 2); }
    for (size_t _i = 0; _i < 128; _i++) { uint16_t _h = FloatToHalf(biasHost[_i]); memcpy(bias + _i * 2, &_h, 2); }
    Conv2DTilingData* tilingData = reinterpret_cast<Conv2DTilingData*>(tiling);
    tilingData->N = 2;
    tilingData->CIn = 64;
    tilingData->HIn = 56;
    tilingData->WIn = 56;
    tilingData->COut = 128;
    tilingData->HOut = 56;
    tilingData->WOut = 56;
    tilingData->KH = 3;
    tilingData->KW = 3;
    tilingData->strideH = 1;
    tilingData->strideW = 1;
    tilingData->dilationH = 1;
    tilingData->dilationW = 1;
    tilingData->padTop = 1;
    tilingData->padLeft = 1;
    tilingData->hasBias = 1;
    tilingData->blockDim = 1;
    tilingData->aivWorkers = 1;
    tilingData->useCube = 0;
    tilingData->load3dRows = 0;
    tilingData->load3dM = 0;
    tilingData->load3dPatchRows = 0;
    tilingData->load3dCubeN = 0;
    (void)size;
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF((conv2_d<0>), numBlocks, input, weight, bias, output, workspace, tiling);
    memcpy(outputHost.data(), output, outputByteSize);
    { std::ofstream _ofs("float16_output_conv2_d_0.bin", std::ios::binary); _ofs.write(reinterpret_cast<const char*>(outputHost.data()), outputByteSize); }
    AscendC::GmFree(input);
    AscendC::GmFree(weight);
    AscendC::GmFree(bias);
    AscendC::GmFree(output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
