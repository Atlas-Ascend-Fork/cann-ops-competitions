/*!
 * \file depthwise_conv2_d_tiling_data.h
 * \brief Unified 64-byte (single L1 cache line!) POD tiling data shared across
 *        TINY_FAST, K1_FAST, CHANNEL_VEC (v6), and SPATIAL (v3.3) engines.
 */

#ifndef _DEPTHWISECONV2D_TILING_DATA_H_
#define _DEPTHWISECONV2D_TILING_DATA_H_

#include <cstdint>

struct DepthwiseConv2DTilingData {
    // Bytes 0..3: base tasks per core (CVEC: tasksPerCore; SPATIAL/TINY/K1: tasksPerCore & blockFactor)
    uint32_t tasksPerCore;

    // Bytes 4..35: 16 x uint16_t shape & tiling parameters
    uint16_t formerCores;    // totalTasks % usedCores
    uint16_t N;
    uint16_t C;
    uint16_t H;
    uint16_t W;
    uint16_t HOut;
    uint16_t WOut;
    uint16_t hSplits;        // CVEC: hSplits;       SPATIAL/K1: hBlocksPerPlane
    uint16_t hOutTile;       // CVEC: hOutTile;      SPATIAL: hTile; K1: chunkElems
    uint16_t wOutTile;       // CVEC: wOutTile;      SPATIAL: wTile
    uint16_t guardCols;      // CVEC: guardCols;     SPATIAL: hInTileMax
    uint16_t guardStride;    // CVEC: guardStride;   SPATIAL: wInTileMax
    uint16_t guardTail;      // CVEC: guardTail;     SPATIAL/TINY: wbBatchMax
    uint16_t stride;
    uint16_t pad;
    uint16_t dilation;

    // Bytes 36..55: 20 bytes
    // - CVEC: 10 x uint16_t host-precomputed UB 32-byte block offsets (off >> 5)
    // - SPATIAL/TINY/K1/UT: usedCores + UT compat fields + K1 32-bit planeElems (H*W)
    union {
        struct {
            uint16_t blkWTrans;
            uint16_t blkBias;
            uint16_t blkXRaw;
            uint16_t blkXSlot;
            uint16_t blkYRaw;
            uint16_t blkYSlot;
            uint16_t blkXTrans;
            uint16_t blkXPad;
            uint16_t blkAcc;
            uint16_t blkYTrans;
        };
        struct {
            uint16_t usedCores;
            uint16_t padSp0;
            uint32_t totalNum;
            uint32_t blockFactor;
            uint32_t ubFactor;
            uint32_t planeElems;
        };
    };

    // Bytes 56..63: 8 x uint8_t compact flags (total = 64 bytes = 1 cache line!)
    uint8_t cTile;           // CVEC: cTile;         SPATIAL: dilatedRowMode
    uint8_t kH;
    uint8_t kW;
    uint8_t hasBias;
    uint8_t bufNum;          // CVEC: bufNum;        SPATIAL: cacheOffsets
    uint8_t fullWidth;       // CVEC: fullWidth;     SPATIAL: use2DGather
    uint8_t useGuardPad;     // CVEC: useGuardPad;   TINY: tinyUseK3S1
    uint8_t reserved;
};

static_assert(sizeof(DepthwiseConv2DTilingData) == 64, "DepthwiseConv2DTilingData must fit in one 64B cache line");

#endif // _DEPTHWISECONV2D_TILING_DATA_H_
