/*!
 * \file depthwise_conv2_d_shape.h
 * \brief Host 形状契约。用宽整数检查含填充的感受野和输出元素数。
 */

#ifndef DEPTHWISE_CONV2_D_SHAPE_H
#define DEPTHWISE_CONV2_D_SHAPE_H

#include <cstdint>
#include <limits>
#include "exe_graph/runtime/shape.h"

// 题面规定的 NCHW 维数、批次、通道与空间范围。
namespace DwShape
{
constexpr auto kRank = 4;
constexpr auto kMaxKernelSide = 15;
constexpr auto kMaxSide = 1024;
constexpr auto kMaxBatchOrChannels = 4096;
}

namespace depthwise
{
struct Geometry {
    int64_t n, c, h, w, kh, kw, oh, ow;
};

// 推导和切分共用同一几何计算，保证 ACLNN 输出与设备内核一致。
inline bool GeometryFor(const gert::Shape& x, const gert::Shape& w, int64_t stride, int64_t pad, int64_t dilation,
                        Geometry& g)
{
    if (x.GetDimNum() != DwShape::kRank || w.GetDimNum() != DwShape::kRank || stride < 1 || pad < 0 || dilation < 1)
        return false;
    g.n = x.GetDim(0);
    g.c = x.GetDim(1);
    g.h = x.GetDim(2);
    g.w = x.GetDim(3);
    g.kh = w.GetDim(2);
    g.kw = w.GetDim(3);
    if (g.n < 1 || g.n > DwShape::kMaxBatchOrChannels || g.c < 1 || g.c > DwShape::kMaxBatchOrChannels || g.h < 1 ||
        g.h > DwShape::kMaxSide || g.w < 1 || g.w > DwShape::kMaxSide || w.GetDim(0) != g.c || w.GetDim(1) != 1 ||
        g.kh < 1 || g.kh > DwShape::kMaxKernelSide || g.kw < 1 || g.kw > DwShape::kMaxKernelSide || g.kh > g.h ||
        g.kw > g.w)
        return false;
    const __int128 hn = __int128(g.h) + 2 * __int128(pad) - __int128(dilation) * (g.kh - 1) - 1;
    const __int128 wn = __int128(g.w) + 2 * __int128(pad) - __int128(dilation) * (g.kw - 1) - 1;
    if (hn < 0 || wn < 0)
        return false;
    const __int128 oh = hn / stride + 1, ow = wn / stride + 1;
    const auto limit = std::numeric_limits<int64_t>::max();
    if (oh > limit || ow > limit || __int128(g.n) * g.c * oh > limit / ow)
        return false;
    g.oh = static_cast<int64_t>(oh);
    g.ow = static_cast<int64_t>(ow);
    return true;
}
}
#endif
