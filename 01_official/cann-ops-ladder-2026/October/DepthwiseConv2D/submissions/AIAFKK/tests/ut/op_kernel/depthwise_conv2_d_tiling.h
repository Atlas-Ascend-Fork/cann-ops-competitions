/*!
 * \file depthwise_conv2_d_tiling.h
 * \brief 模板样例的独立期望布局，供 Host 检查与 CPU 模拟使用。
 */
#ifndef DW2D_TEST_TILING_H
#define DW2D_TEST_TILING_H
#include <cstdint>
#include "../../../op_kernel/depthwise_conv2_d_tiling_data.h"

namespace DwTest {
constexpr uint32_t kChannels = 4;
constexpr uint32_t kSide = 8;
constexpr uint32_t kKernel = 3;
constexpr uint32_t kPixels = kChannels * kSide * kSide;
constexpr uint32_t kWeights = kChannels * kKernel * kKernel;

// 1×4×8×8 FP32，步长、填充、膨胀率均为 1。每个平面由一个向量核处理。
// 每行按 16 个元素对齐。直接构造协议字段，避免用被测打包函数生成期望值。
inline DepthwiseConv2DCompact64 ExpectedPacket()
{
    constexpr uint32_t alignedRow = 16;
    DepthwiseConv2DCompact64 packet{};
    packet.n = 1;
    packet.c = kChannels;
    packet.h = packet.w = packet.oh = packet.ow = kSide;
    packet.kh = packet.kw = kKernel;
    packet.hasBias = 1;
    packet.stride = packet.pad = packet.dilation = 1;
    packet.layoutMode = DwLayout::kMicroK3;
    packet.layoutWidth = kSide;
    packet.layoutHeight = 1;
    packet.tileWidth = alignedRow * kSide;
    packet.tileRows = kSide;
    packet.tilesPerRow = 1;
    packet.taskCount = kChannels;
    return packet;
}
} // namespace DwTest
#endif
