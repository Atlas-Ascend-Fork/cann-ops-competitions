/*!
 * \file causal_conv1d_update_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _CAUSALCONV1DUPDATE_TILING_DATA_H_
#define _CAUSALCONV1DUPDATE_TILING_DATA_H_

struct CausalConv1dUpdateTilingData {
    int64_t totalNum = 0;       // 输出总元素数量
    int64_t blockFactor = 1;    // 每个核处理的任务数
    int64_t ubFactor = 0;       // 每个任务处理的 dim 块大小
    int64_t taskNum = 0;        // batch/sequence 与 dim 块的组合任务数
    int64_t xDimNum = 2;        // x 的维度数，支持 2D/3D
    int64_t batch = 1;          // 序列条数
    int64_t totalTokens = 0;    // x 展平后的 token 数
    int64_t seqLen = 1;         // 非 varlen 模式下每条序列长度
    int64_t dim = 0;            // feature dim
    int64_t cacheLines = 0;     // conv_state cache line 数
    int64_t stateLen = 0;       // conv_state 中每条 cache line 的状态长度
    int64_t width = 0;          // 卷积核宽度
    int64_t dimBlockNum = 1;    // dim 分块数量
    int64_t tokenBlockNum = 1;  // 长序列沿 token 维切分的任务数
    int64_t tokenTileRows = 1;  // 通用路径一次合并处理的连续 token 数
    int64_t queueDepth = 1;     // token tile 输入/输出队列深度
    int64_t hasBias = 0;
    int64_t hasQueryStartLoc = 0;
    int64_t hasNumAcceptedTokens = 0;
    int64_t hasConvStateIndices = 0;
    int64_t useActivation = 0;
    int64_t padSlotId = -1;
    int64_t stateLayout = 0;    // 0: [cache, state_len, dim], 1: [cache, dim, state_len]
    int64_t weightLayout = 0;   // 0: [width, dim], 1: [dim, width]
    int64_t outputQueueDepth = 1; // 输出队列深度，由 UB 模型直接给出
    int64_t bypassOutputCache = 0; // 实时工作集超过平台 L2 容量时旁路输出缓存
    int64_t scheduleMode = 0;   // 0: sequence, 1: token/feature, 2: alias-safe feature, 3: sequence groups
};
#endif
