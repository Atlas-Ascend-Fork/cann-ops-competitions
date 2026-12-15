/*!
 * \file dw2d_tiling_common.h
 * \brief 各条分派共享的设备容量、卷积几何和分块上下文，生命周期限于一次 tiling 调用。
 */

#ifndef DW2D_TILING_COMMON_H
#define DW2D_TILING_COMMON_H
#include <algorithm>
#include <cstdint>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "depthwise_conv2_d_shape.h"
#include "../op_kernel/depthwise_conv2_d_tiling_data.h"
#include "../op_kernel/depthwise_conv2_d_tiling_key.h"

namespace optiling
{
// 仅 Cube Toeplitz 复用 tileWidth：低 32 位存 UB 字节数，高半部依次存 L1、L0B 的 KiB 数。
static inline int64_t PackCubeMemInfo(uint64_t ub, uint64_t l1Size, uint64_t l0bSize)
{
    const uint64_t l1KiB = (l1Size >> DwTile::kKiBShift) & DwBits::kLowHalfWordMask;
    const uint64_t l0bKiB = (l0bSize >> DwTile::kKiBShift) & DwBits::kLowHalfWordMask;
    return static_cast<int64_t>((ub & DwBits::kLowWordMask) | (l1KiB << DwTile::kL1Shift) |
                                (l0bKiB << DwTile::kL0bShift));
}

// 统一 Tiling 决策上下文：解耦各路由子模块，避免隐式局部变量相互踩踏。
struct Dw2dTilingCtx {
    gert::TilingContext* context = nullptr;
    DepthwiseConv2DTilingData* data = nullptr;
    size_t* workspace = nullptr;
    using InputDescPtr = decltype(static_cast<gert::TilingContext*>(nullptr)->GetInputDesc(0));
    InputDescPtr desc = nullptr;
    const gert::StorageShape* b = nullptr;
    const int64_t* stride = nullptr;
    const int64_t* pad = nullptr;
    const int64_t* dilation = nullptr;
    depthwise::Geometry g{};
    platform_ascendc::PlatformAscendC* hardware = nullptr;
    int64_t cores = 0;
    uint64_t ub = 0;
    // 派生通用兜底缓冲尺度与小图谓词
    int64_t vectorCapacity = 0;
    int64_t outputStride = 0;
    int64_t inputStride = 0;
    bool denseTinyEligible = false;
    bool tinyWillTake = false;
    bool narrowC8 = false;
};
} // namespace optiling
#endif
