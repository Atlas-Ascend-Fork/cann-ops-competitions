#ifndef DEPTHWISE_CONV2D_DATA_H
#define DEPTHWISE_CONV2D_DATA_H
#include <cstdint>
#include <cstddef>
constexpr int DwSpatialBtMode = 204;
constexpr int DwSpatialBtSlotBytes = 4736;
constexpr int DwSpatialBtMaxChannelsPerCube = 28;
struct alignas(32) DwHeader {
    int64_t n, c, h, w, kh, kw, oh, ow;
    int64_t stride, pad, dilation, hasBias;
    int64_t tileRows, heightTiles;
    int64_t fastPath, inputPitch, outputPitch, packStride, patchRows, fillerStart;
    int64_t tileWidth, widthTiles, taskCount, coreCount;
};
struct alignas(32) DepthwiseConv2DTilingData { uint64_t launchPacket[6]; DwHeader h; uint32_t masks[18624]; };
static_assert(offsetof(DepthwiseConv2DTilingData,h)==64,"aligned launch/header ABI");
static_assert(offsetof(DepthwiseConv2DTilingData,masks)==64+sizeof(DwHeader),"header-relative masks ABI");
#endif
