#pragma once
#include <cstdint>
#if __has_include("kernel_tiling/kernel_tiling.h")
#include "kernel_tiling/kernel_tiling.h"
#else
#include "kernel_tiling.h"
#endif
struct FlashAttentionTilingData {
    uint64_t batches, heads, length, dim;
    uint32_t cores, causal, hasMask;
    float scale;
    TCubeTiling first, second;
    uint32_t tailStarts[65];
    uint32_t tailHeads[192], tailQueries[192];
};

struct FlashAttentionMeta {
    uint64_t batches, heads, length, dim;
    uint32_t cores, causal, hasMask;
    float scale;
};

struct FlashAttentionShortMeta {
    uint32_t heads;
    float scale;
};

struct FlashAttentionCompactMeta {
    uint32_t tasks, cores, causal;
    float scale;
};
