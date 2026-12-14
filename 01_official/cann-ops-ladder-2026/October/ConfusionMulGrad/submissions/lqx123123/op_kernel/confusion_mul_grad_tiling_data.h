/*!
 * \file confusion_mul_grad_tiling_data.h
 * \brief ConfusionMulGrad 超紧凑 24B Tiling 数据结构 (单 32B 缓存行: 24B + 8B tilingKey)
 */

#ifndef _CONFUSIONMULGRAD_TILING_DATA_H_
#define _CONFUSIONMULGRAD_TILING_DATA_H_

#include <cstdint>

struct ConfusionMulGradTilingData {
    uint32_t mDim = 0U;    // 行数 M in [1, 65536]
    uint32_t nDim = 0U;    // 列数 N in [1, 65536]
    uint32_t meta = 1U;    // [0..7]: usedCores, [8..15]: flags, [16..31]: param3
    uint32_t param0 = 0U;  // 模式专用参数 0
    uint32_t param1 = 0U;  // 模式专用参数 1
    uint32_t param2 = 0U;  // 模式专用参数 2
};

struct ConfusionMulGradTilingSlot {
    ConfusionMulGradTilingData data;
    uint8_t pad[512U - sizeof(ConfusionMulGradTilingData)];
};

struct ConfusionMulGradTilingBuf {
    ConfusionMulGradTilingSlot slots[16U]; // 16 disjoint 512B L2 lines for zero multi-core tiling contention
};

inline uint32_t PackCmgMeta(uint32_t usedCores, uint32_t flags, uint32_t param3)
{
    return (usedCores & 0xFFU) | ((flags & 0xFFU) << 8U) | ((param3 & 0xFFFFU) << 16U);
}

#endif
