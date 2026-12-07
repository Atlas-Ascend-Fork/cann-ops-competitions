/*!
 * \file chunk_gated_delta_rule_fwd_h_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _CHUNKGATEDDELTARULEFWDH_TILING_DATA_H_
#define _CHUNKGATEDDELTARULEFWDH_TILING_DATA_H_

#include "kernel_tiling/kernel_tiling.h"

constexpr int64_t CGDRF_MAX_TOKEN_BATCH = 4;

struct ChunkGatedDeltaRuleFwdHTilingData {
    int64_t totalNum = 0;
    int64_t blockFactor = 1;
    int64_t ubFactor = 0;
    int64_t taskNum = 0;
    int64_t t = 0;
    int64_t h = 0;
    int64_t hg = 0;
    int64_t k = 128;
    int64_t v = 128;
    int64_t nt = 0;
    int64_t tokenBatch = 1;
    int64_t chunkSize = 64;
    int64_t valueBlockSize = 64;
    int64_t valueBlockNum = 2;
    int64_t hasInitialState = 0;
    int64_t hasCuSeqlens = 0;
    int64_t hasChunkIndices = 0;
    int64_t storeFinalState = 0;
    int64_t aicCoreNum = 1;
    int64_t workspacePerCore = 0;
    int64_t wsOffset = 0;
    int64_t vDecayOffset = 0;
    int64_t kGatherOffset = 0;
    int64_t updateOffset = 0;
    AscendC::tiling::TCubeTiling cubeTiling;
};
#endif
