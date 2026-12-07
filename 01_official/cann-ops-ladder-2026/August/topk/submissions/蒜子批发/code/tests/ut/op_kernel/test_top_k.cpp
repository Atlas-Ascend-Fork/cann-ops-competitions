/*!
 * \file test_top_k.cpp
 * \brief TopK 算子 kernel UT 测试
 * 
 * 独立运行，直接构造 tilingData，不依赖 op_host UT
 */

#include "top_k_tiling.h"
#include "../../../op_kernel/top_k.cpp"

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

class TopKKernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "TopKKernelTest SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "TopKKernelTest TearDown" << endl;
    }
};

TEST_F(TopKKernelTest, test_kernel_run)
{
    constexpr size_t size = 128;
    constexpr size_t tilingDataSize = sizeof(TopKTilingData);
    constexpr uint32_t numBlocks = 1;

    constexpr size_t xByteSize = 128 * 4;
    constexpr size_t kByteSize = 1 * 4;
    constexpr size_t valuesByteSize = 5 * 4;
    constexpr size_t indicesByteSize = 5 * 4;
    std::vector<float> xHost(128, 1);
    std::vector<int32_t> kHost(1, 1);
    std::vector<float> valuesHost(5, 0);
    std::vector<int32_t> indicesHost(5, 0);
    
    
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* k = (uint8_t*)AscendC::GmAlloc(kByteSize);
    uint8_t* values = (uint8_t*)AscendC::GmAlloc(valuesByteSize);
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(indicesByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    
    memcpy(x, xHost.data(), xByteSize);
    memcpy(k, kHost.data(), kByteSize);
    
    // TODO: 以下 tilingData 字段基于初始模板的 TilingData 结构。
    //       修改 TilingData 结构后请更新字段名和赋值：
    //         参考 op_kernel/top_k_tiling_data.h 中的字段定义
    //         参考 op_host/top_k_tiling.cpp 中的 tiling 计算逻辑
    TopKTilingData* tilingData = reinterpret_cast<TopKTilingData*>(tiling);
    tilingData->totalNum = size;
    tilingData->blockFactor = size;
    tilingData->ubFactor = size;
    
    // TODO: tilingKey 应与 op_host/top_k_tiling.cpp 中 SetTilingKey 设置的值一致
    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    ICPU_RUN_KF((top_k<1>), numBlocks, x, k, values, indices, workspace, tiling);
    
    // 将动态输出的 packed buffer 拆回 individual buffers
    
    
    // 将 output 数据保存到 bin 文件供 compare_data.py 比对
    memcpy(valuesHost.data(), values, valuesByteSize);
    { std::ofstream _ofs("float32_output_top_k_0.bin", std::ios::binary); _ofs.write(reinterpret_cast<const char*>(valuesHost.data()), valuesByteSize); }
    memcpy(indicesHost.data(), indices, indicesByteSize);
    { std::ofstream _ofs("int32_output_top_k_1.bin", std::ios::binary); _ofs.write(reinterpret_cast<const char*>(indicesHost.data()), indicesByteSize); }
    
    AscendC::GmFree(x);
    AscendC::GmFree(k);
    AscendC::GmFree(values);
    AscendC::GmFree(indices);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
