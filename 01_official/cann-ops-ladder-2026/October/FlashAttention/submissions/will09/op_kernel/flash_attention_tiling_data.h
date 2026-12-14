#ifndef FLASH_ATTENTION_DATA_H
#define FLASH_ATTENTION_DATA_H
#include <cstdint>

struct FlashAttentionTilingData {
    uint32_t batches, heads, seq, dim, padded, rows;
    uint32_t hasMask, causal;
    float scale;
    uint32_t br, bc, dPad, qBlocks, cores;
};
static_assert(sizeof(FlashAttentionTilingData) <= 64);
#endif
