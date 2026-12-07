/*!
 * \file test_causal_conv1d_update.cpp
 * \brief CausalConv1dUpdate 算子 kernel UT 测试
 * 
 * 独立运行，直接构造 tilingData，不依赖 op_host UT
 */

#include "causal_conv1d_update_tiling.h"
#include "../../../op_kernel/causal_conv1d_update.cpp"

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

class CausalConv1dUpdateKernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "CausalConv1dUpdateKernelTest SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "CausalConv1dUpdateKernelTest TearDown" << endl;
    }
};

TEST_F(CausalConv1dUpdateKernelTest, test_kernel_run)
{
    constexpr size_t size = 1013088;
    constexpr size_t tilingDataSize = sizeof(CausalConv1dUpdateTilingData);
    constexpr uint32_t numBlocks = 1;

    constexpr size_t xByteSize = 1013088 * 2;
    constexpr size_t conv_stateByteSize = 16384 * 2;
    constexpr size_t weightByteSize = 64 * 2;
    constexpr size_t biasByteSize = 16 * 2;
    constexpr size_t query_start_locByteSize = 5 * 4;
    constexpr size_t num_accepted_tokensByteSize = 4 * 4;
    constexpr size_t conv_state_indicesByteSize = 4 * 4;
    constexpr size_t outputByteSize = 1013088 * 2;
    std::vector<float> xHost(1013088, 1);
    std::vector<float> conv_stateHost(16384, 1);
    std::vector<float> weightHost(64, 1);
    std::vector<float> biasHost(16, 1);
    std::vector<int32_t> query_start_locHost(5, 1);
    std::vector<int32_t> num_accepted_tokensHost(4, 1);
    std::vector<int32_t> conv_state_indicesHost(4, 1);
    std::vector<float> outputHost(1013088, 0);
    
    
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* conv_state = (uint8_t*)AscendC::GmAlloc(conv_stateByteSize);
    uint8_t* weight = (uint8_t*)AscendC::GmAlloc(weightByteSize);
    uint8_t* bias = (uint8_t*)AscendC::GmAlloc(biasByteSize);
    uint8_t* query_start_loc = (uint8_t*)AscendC::GmAlloc(query_start_locByteSize);
    uint8_t* num_accepted_tokens = (uint8_t*)AscendC::GmAlloc(num_accepted_tokensByteSize);
    uint8_t* conv_state_indices = (uint8_t*)AscendC::GmAlloc(conv_state_indicesByteSize);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    
    for (size_t _i = 0; _i < 1013088; _i++) { uint16_t _b = FloatToBFloat16(xHost[_i]); memcpy(x + _i * 2, &_b, 2); }
    for (size_t _i = 0; _i < 16384; _i++) { uint16_t _b = FloatToBFloat16(conv_stateHost[_i]); memcpy(conv_state + _i * 2, &_b, 2); }
    for (size_t _i = 0; _i < 64; _i++) { uint16_t _b = FloatToBFloat16(weightHost[_i]); memcpy(weight + _i * 2, &_b, 2); }
    for (size_t _i = 0; _i < 16; _i++) { uint16_t _b = FloatToBFloat16(biasHost[_i]); memcpy(bias + _i * 2, &_b, 2); }
    memcpy(query_start_loc, query_start_locHost.data(), query_start_locByteSize);
    memcpy(num_accepted_tokens, num_accepted_tokensHost.data(), num_accepted_tokensByteSize);
    memcpy(conv_state_indices, conv_state_indicesHost.data(), conv_state_indicesByteSize);
    
    // 直接构造 tilingData（固定值，生成时确定）
    CausalConv1dUpdateTilingData* tilingData = reinterpret_cast<CausalConv1dUpdateTilingData*>(tiling);
    tilingData->totalNum = size;
    tilingData->blockFactor = size;
    tilingData->ubFactor = size;
    
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    ICPU_RUN_KF((causal_conv1d_update<0>), numBlocks, x, conv_state, weight, bias, query_start_loc, num_accepted_tokens, conv_state_indices, output, workspace, tiling);
    
    // 将动态输出的 packed buffer 拆回 individual buffers
    
    
    // 将 output 数据保存到 bin 文件供 compare_data.py 比对
    memcpy(outputHost.data(), output, outputByteSize);
    { std::ofstream _ofs("bfloat16_output_causal_conv1d_update_0.bin", std::ios::binary); _ofs.write(reinterpret_cast<const char*>(outputHost.data()), outputByteSize); }
    
    AscendC::GmFree(x);
    AscendC::GmFree(conv_state);
    AscendC::GmFree(weight);
    AscendC::GmFree(bias);
    AscendC::GmFree(query_start_loc);
    AscendC::GmFree(num_accepted_tokens);
    AscendC::GmFree(conv_state_indices);
    AscendC::GmFree(output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
