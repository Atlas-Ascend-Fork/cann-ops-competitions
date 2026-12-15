/*!
 * \file test_depthwise_conv2_d.cpp
 * \brief 用固定的紧凑 tiling 头运行模板 FP32 样例，输出交给原精度脚本比对。
 */
#include "depthwise_conv2_d_tiling.h"
#include "tikicpulib.h"
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "graph/c_types.h"
#include "ascendc/host_api/tiling/template_argument.h"
#include <cstring>
#include <fstream>
#include <memory>
#include <vector>
#include "gtest/gtest.h"

// 模拟器直接从 GM 读取实际结构体大小，不能按解包后的结构体长度复制。
#ifdef GET_TILING_DATA_WITH_STRUCT
#undef GET_TILING_DATA_WITH_STRUCT
#endif
#define GET_TILING_DATA_WITH_STRUCT(type, value, addr)                                                                 \
    type value{};                                                                                                      \
    std::memcpy(&value, addr, sizeof(value))
#include "../../../op_kernel/depthwise_conv2_d.cpp"

namespace
{
struct GmDeleter {
    void operator()(uint8_t* ptr) const { AscendC::GmFree(ptr); }
};

using GmBuffer = std::unique_ptr<uint8_t, GmDeleter>;

GmBuffer Allocate(size_t bytes) { return GmBuffer(reinterpret_cast<uint8_t*>(AscendC::GmAlloc(bytes))); }

TEST(DepthwiseConv2DKernelTest, MicroK3WithBias)
{
    const auto packet = DwTest::ExpectedPacket();
    constexpr size_t imageBytes = DwTest::kPixels * sizeof(float);
    constexpr size_t weightBytes = DwTest::kWeights * sizeof(float);
    constexpr size_t biasBytes = DwTest::kChannels * sizeof(float);
    constexpr size_t workspaceBlockBytes = 32;
    auto x = Allocate(imageBytes);
    auto w = Allocate(weightBytes);
    auto b = Allocate(biasBytes);
    auto y = Allocate(imageBytes);
    auto workspace = Allocate(workspaceBlockBytes);
    auto tiling = Allocate(sizeof(packet));
    ASSERT_TRUE(x && w && b && y && workspace && tiling);

    const std::vector<float> ones(DwTest::kPixels, 1.0f);
    std::memcpy(x.get(), ones.data(), imageBytes);
    std::memcpy(w.get(), ones.data(), weightBytes);
    std::memcpy(b.get(), ones.data(), biasBytes);
    std::memcpy(tiling.get(), &packet, sizeof(packet));
    ICPU_SET_TILING_KEY(DEPTHWISECONV2D_TPL_SMALL_MAP_FLOAT);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF((depthwise_conv2_d<DEPTHWISECONV2D_TPL_SMALL_MAP_FLOAT>), DwTest::kChannels, x.get(), w.get(), b.get(),
                y.get(), workspace.get(), tiling.get());

    std::ofstream output("float32_output_depthwise_conv2_d_0.bin", std::ios::binary);
    ASSERT_TRUE(output.write(reinterpret_cast<const char*>(y.get()), imageBytes));
    output.close();
    ASSERT_TRUE(output.good());
}
} // namespace
