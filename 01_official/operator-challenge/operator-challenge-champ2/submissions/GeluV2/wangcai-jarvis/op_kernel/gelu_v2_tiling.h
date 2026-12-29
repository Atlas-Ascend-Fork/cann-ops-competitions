#pragma once

#include <cstdint>

constexpr uint32_t GELU_V2_TINY_TILE = 1024;
constexpr uint32_t GELU_V2_SMALL_TILE = 4096;
constexpr uint32_t GELU_V2_DEFAULT_TILE = 6144;
constexpr uint32_t GELU_V2_FP32_FAST_TILE = 7168;
constexpr uint32_t GELU_V2_FP16_LARGE_TILE = 8192;
constexpr uint32_t GELU_V2_BF16_LARGE_TILE = 7168;
constexpr uint32_t GELU_V2_FP16_MEDIUM_LENGTH = 4U * 1024U * 1024U;
constexpr uint32_t GELU_V2_BF16_MEDIUM_LENGTH = 1U * 1024U * 1024U;
constexpr uint64_t GELU_V2_FP32_FAST_TILE_LENGTH = 4ULL * 1024ULL * 1024ULL;
constexpr uint64_t GELU_V2_FP32_4M_LENGTH = 4ULL * 1024ULL * 1024ULL;
constexpr uint32_t GELU_V2_FP32_CORE_CAP_LENGTH = 32U * 1024U * 1024U;
constexpr uint32_t GELU_V2_FP32_48M_LENGTH = 48U * 1024U * 1024U;
constexpr uint32_t GELU_V2_FP32_ULTRA_LENGTH = 64U * 1024U * 1024U;
constexpr uint32_t GELU_V2_SMALL_MIN_ELEMS_PER_CORE = 4096;
constexpr uint32_t GELU_V2_DENSE_MIN_ELEMS_PER_CORE = 2048;
constexpr uint32_t GELU_V2_FP32_32M_CORE_CAP = 32;
constexpr uint32_t GELU_V2_FP32_50M_CORE_CAP = 40;
#ifndef GELU_V2_FP32_ULTRA_CORE_CAP
#define GELU_V2_FP32_ULTRA_CORE_CAP 32
#endif
static_assert(GELU_V2_FP32_ULTRA_CORE_CAP == 32 || GELU_V2_FP32_ULTRA_CORE_CAP == 40 ||
                  GELU_V2_FP32_ULTRA_CORE_CAP == 48,
              "GELU_V2_FP32_ULTRA_CORE_CAP must be 32, 40, or 48");
constexpr uint32_t GELU_V2_FP32_64M_CORE_CAP = GELU_V2_FP32_ULTRA_CORE_CAP;
#ifndef GELU_V2_FP32_4M_SINGLE_BUFFER
#define GELU_V2_FP32_4M_SINGLE_BUFFER 0
#endif
#ifndef GELU_V2_FP32_4M_TILE
#define GELU_V2_FP32_4M_TILE GELU_V2_FP32_FAST_TILE
#endif
#ifndef GELU_V2_FP32_SMALL_CORE_NUM
#define GELU_V2_FP32_SMALL_CORE_NUM 0
#endif

struct GeluV2TilingData {
    uint64_t length;
    uint64_t blockLength;
    uint32_t tileSize;
    uint32_t dtype;
    uint32_t pipelineDepth;
};
