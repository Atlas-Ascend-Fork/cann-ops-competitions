/*!
 * \file flash_attention_tiling_data.h
 * \brief FlashAttention tiling data struct
 */

#ifndef _FLASHATTENTION_TILING_DATA_H_
#define _FLASHATTENTION_TILING_DATA_H_

#include <cstdint>

struct FlashAttentionTilingData {
    // Hot 32B cache line [0..31]: read directly by Tiny & Single64 micro-kernels (1 cache line vs 80B struct!)
    uint32_t totalTasks = 1;     // [0] B * N * numQBlocks (CV) or B * N (AIV fast) — read FIRST for idle-core early exit!
    uint32_t S = 1;              // [1]
    uint32_t D = 16;             // [2]
    uint32_t N = 1;              // [3]
    uint32_t isCausal = 0;       // [4]
    float scale = 1.0f;          // [5]
    uint32_t perCoreWsBytes = 0; // [6] bytes per AIC group in workspace
    uint32_t usedCores = 1;      // [7] numAic (CV) or numAiv (AIV fast)
    // Cold fields [32..79]: only needed by multi-step Tier-2/2A/2S engines
    uint32_t B = 1;
    uint32_t Br = 64;
    uint32_t Bc = 64;
    uint32_t dAlignC0 = 16;   // CeilAlign(D, C0): C0=16 for fp16, 8 for fp32
    uint32_t dAlign16 = 16;   // CeilAlign(D, 16)
    uint32_t numQBlocks = 1;
    uint32_t hasMask = 0;
    uint32_t sSlotBytes = 0;     // Br * Bc * 4
    uint32_t pSlotBytes = 0;     // Br * Bc * sizeof(T)
    uint32_t oSlotBytes = 0;     // Br * dAlign16 * (4 or sizeof(T))
    uint32_t headMode = 0;       // 0: multi-KV tile ring, 1: L1 head-resident, 2: L1 head-resident + pre-pad, 3: Single-Pass Full-S (splitS2=0)
    uint32_t padTensorBytes = 0; // per-head aligned tensor bytes when headMode == 2
};

#endif
