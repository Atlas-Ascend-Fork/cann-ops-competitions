/*!
 * \file dw2d_tiling_pw.h
 * \brief 为逐点卷积和单输出点积选择平面批量、行距和核间任务划分。
 */

#ifndef DW2D_TILING_PW_H
#define DW2D_TILING_PW_H
#include "dw2d_tiling_common.h"

namespace optiling
{
// 输入和输出坐标相同的平面可直接缩放，其他情况保留采样步骤。
static inline bool TryTilingPointwise(Dw2dTilingCtx& ctx)
{
    auto* context = ctx.context;
    auto* data = ctx.data;
    auto* workspace = ctx.workspace;
    const auto* desc = ctx.desc;
    const auto* b = ctx.b;
    const auto* stride = ctx.stride;
    const auto* pad = ctx.pad;
    const auto* dilation = ctx.dilation;
    const auto& g = ctx.g;
    auto& hardware = *ctx.hardware;
    const int64_t cores = ctx.cores;
    const uint64_t ub = ctx.ub;
    (void)b;
    (void)hardware;
    const int64_t vectorCapacity = ctx.vectorCapacity;
    // 步长或填充改变输出坐标时，先采样再做逐通道缩放。
    if (g.kh == 1 && g.kw == 1 && ((*stride >= 2 && *pad == 0) || (*pad >= 1 && *stride >= 1)) && g.oh >= 1 &&
        g.ow >= 1) {
        const bool halfPw = desc->GetDataType() == ge::DT_FLOAT16;
        const uint64_t eb = halfPw ? 2ULL : 4ULL;
        const uint64_t blk = 32ULL / eb;
        const uint64_t inSpan = (*pad == 0)
                                    ? (static_cast<uint64_t>((g.oh - 1) * (*stride) + 1) * static_cast<uint64_t>(g.w))
                                    : (static_cast<uint64_t>(g.h) * static_cast<uint64_t>(g.w));
        const uint64_t inAl = ((inSpan + blk - 1ULL) / blk) * blk + ((*pad > 0) ? blk : 0ULL);
        const uint64_t outE = static_cast<uint64_t>(g.oh) * static_cast<uint64_t>(g.ow);
        const uint64_t outAl = ((outE + 15ULL) / 16ULL) * 16ULL;
        const uint64_t totalPlanes = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c);
        const uint64_t totalOut = totalPlanes * outE;
        const uint64_t wantBlk = std::max<uint64_t>(4ULL, (totalOut + 2047ULL) / 2048ULL);
        const uint64_t chosenBlk = std::min<uint64_t>({static_cast<uint64_t>(cores), totalPlanes, wantBlk});
        const uint64_t perCore = (totalPlanes + chosenBlk - 1ULL) / std::max<uint64_t>(1ULL, chosenBlk);
        const uint64_t wbWorst = (g.n == 1) ? perCore : static_cast<uint64_t>(g.c);
        const uint64_t wUbAl = ((wbWorst + blk - 1ULL) / blk) * blk;
        const uint64_t bUbAl = data->hasBias ? (((wbWorst + 7ULL) / 8ULL) * 8ULL) : 8ULL;
        const uint64_t req = 2ULL * inAl * eb + (outAl + 64ULL) * 4ULL + outAl * eb + (halfPw ? outAl * 4ULL : 0ULL) +
                             2ULL * outAl * eb + wUbAl * eb + bUbAl * 4ULL + DwLimit::kUbReserveBytes;
        if (outE <= 4096ULL && req <= ub && wbWorst <= 4096ULL) {
            data->layoutMode = DwLayout::kPwSampled;
            data->layoutWidth = static_cast<int64_t>(outE);
            data->layoutHeight = static_cast<int64_t>(perCore);
            data->tileWidth = static_cast<int64_t>(ub);
            data->taskCount = totalPlanes;
            workspace[0] = 0;
            context->SetBlockDim(static_cast<uint32_t>(chosenBlk));
            context->SetTilingKey(halfPw ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_PW_FAST_HALF)
                                         : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_PW_FAST_FLOAT));
            return true;
        }
    }
    // 1x1单位步长无padding等价于每通道线性缩放，保持独立产品和最终bias。
    if (g.kh == 1 && g.kw == 1 && *stride == 1 && *pad == 0) {
        const bool singleton = g.h == 1 && g.w == 1;
        const bool halfPw = desc->GetDataType() == ge::DT_FLOAT16;
        const int64_t block = halfPw ? 16 : 8;
        const uint64_t elemBytes = halfPw ? 2ULL : 4ULL;
        const int64_t plane = g.h * g.w;
        const int64_t planeAligned = (plane + block - 1) / block * block;
        // 单像素平面与单通道短输入可以整块读入。
        if (ub >= 80ULL * 1024ULL &&
            ((singleton && g.n == 1 && g.c >= 1 && g.c <= 16384) ||
             (g.c == 1 && static_cast<uint64_t>(g.n) * static_cast<uint64_t>(plane) < 32768ULL))) {
            const bool isSingle = (singleton && g.n == 1);
            const uint64_t tot =
                isSingle ? static_cast<uint64_t>(g.c) : (static_cast<uint64_t>(g.n) * static_cast<uint64_t>(plane));
            const uint64_t nBlk = (tot + 15ULL) / 16ULL;
            const uint64_t minBlkCap = isSingle ? ((tot + 4095ULL) / 4096ULL) : 1ULL;
            const uint64_t wantBlk =
                std::max<uint64_t>(minBlkCap, (tot + (isSingle ? 511ULL : 1023ULL)) / (isSingle ? 512ULL : 1024ULL));
            const uint64_t chosenBlk = std::min<uint64_t>(
                {static_cast<uint64_t>(cores), std::max<uint64_t>(1ULL, nBlk), std::max<uint64_t>(1ULL, wantBlk)});
            const uint64_t maxPerCore = ((nBlk + chosenBlk - 1ULL) / chosenBlk) * 16ULL;
            if (!isSingle || maxPerCore <= 4096ULL) {
                data->layoutMode = DwLayout::kPwMini;
                data->layoutWidth = isSingle ? 0 : 1;
                data->layoutHeight = 0;
                data->taskCount = nBlk;
                workspace[0] = 0;
                context->SetBlockDim(static_cast<uint32_t>(chosenBlk));
                context->SetTilingKey(halfPw ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_PW_FAST_HALF)
                                             : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_PW_FAST_FLOAT));
                return true;
            }
        }
        // Fast 1D contiguous multi-plane burst + Brcb + strided Mul/Add (batch-aligned blockDim avoids C-wrap!)
        // Zero-TPipe single-burst fast path (layoutMode=11) when perCore<=255 & perCore*plane<=4096 (plane<=2040!).
        if (!singleton && g.c >= 2 && plane >= 8 && plane <= 2040 && (plane % 8) == 0) {
            const uint64_t totalPlanes = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c);
            uint64_t chosenBlocks = std::min<uint64_t>(static_cast<uint64_t>(cores), totalPlanes);
            if (totalPlanes > static_cast<uint64_t>(cores) && g.n >= 2 && g.n <= cores) {
                for (int64_t cpb = cores / g.n; cpb >= 1; --cpb) {
                    if ((g.c % cpb) == 0 && g.n * cpb * 4 >= cores * 3) {
                        chosenBlocks = static_cast<uint64_t>(g.n * cpb);
                        break;
                    }
                }
            }
            const uint64_t totalElems = totalPlanes * static_cast<uint64_t>(plane);
            const uint64_t minBlkByRep = (totalPlanes + 254ULL) / 255ULL;
            const uint64_t minBlkSmall = std::min<uint64_t>(totalPlanes, 4ULL);
            // 短输入限制并发读以减少 L2 争用。
            const uint64_t wantBlk = std::max<uint64_t>({minBlkSmall, minBlkByRep, (totalElems + 4095ULL) / 4096ULL});
            const uint64_t rawLeanBlk = std::min<uint64_t>(chosenBlocks, wantBlk);
            const uint64_t leanMaxP = (totalPlanes + rawLeanBlk - 1ULL) / rawLeanBlk;
            const uint64_t leanBlocks = (totalPlanes + leanMaxP - 1ULL) / leanMaxP;
            const int64_t leanPerCoreMax = static_cast<int64_t>(leanMaxP);
            if (leanPerCoreMax >= 1 && leanPerCoreMax <= 255 &&
                static_cast<uint64_t>(leanPerCoreMax) * static_cast<uint64_t>(plane) <= 4096ULL &&
                ub >= 72ULL * 1024ULL) {
                data->layoutMode = DwLayout::kPwSingleBurst;
                data->layoutWidth = plane;
                data->layoutHeight = leanPerCoreMax;
                data->taskCount = totalPlanes;
                workspace[0] = 0;
                context->SetBlockDim(static_cast<uint32_t>(leanBlocks));
                context->SetTilingKey(halfPw ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_PW_FAST_HALF)
                                             : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_PW_FAST_FLOAT));
                return true;
            }
            {
                const int64_t perCoreMax = static_cast<int64_t>((totalPlanes + chosenBlocks - 1ULL) / chosenBlocks);
                int64_t maxChunkP = std::min<int64_t>({int64_t(255), g.c, perCoreMax});
                while (maxChunkP >= 1) {
                    const uint64_t maxElems = static_cast<uint64_t>((maxChunkP * plane + 15) / 16 * 16);
                    const uint64_t maxC8 = static_cast<uint64_t>((maxChunkP + 7) / 8 * 8);
                    const uint64_t maxWAl = static_cast<uint64_t>((maxChunkP + block - 1) / block * block);
                    const uint64_t req =
                        (halfPw ? (8ULL * maxElems + maxC8 * 4ULL + 256ULL) : (4ULL * maxElems + 64ULL)) +
                        maxWAl * elemBytes + maxC8 * 32ULL + (data->hasBias ? (maxC8 * 36ULL + 128ULL) : 0ULL) +
                        DwLimit::kUbReserveBytes;
                    if (req <= ub)
                        break;
                    maxChunkP /= 2;
                }
                if (maxChunkP >= 1) {
                    data->layoutMode = DwLayout::kPointwise;
                    data->layoutWidth = plane;
                    data->layoutHeight = maxChunkP;
                    data->taskCount = totalPlanes;
                    workspace[0] = 0;
                    context->SetBlockDim(static_cast<uint32_t>(chosenBlocks));
                    context->SetTilingKey(halfPw ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_PW_FAST_HALF)
                                                 : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_PW_FAST_FLOAT));
                    return true;
                }
            }
        }
        // Zero-TPipe 双缓冲任意平面 1x1 流式核 (layoutMode=13)：覆盖 plane>4096 大平面或 RunPwBatchedV2 不覆盖的低通道非对齐平面
        if (!singleton && g.c >= 2 && (plane > 4096 || (plane >= 256 && (plane % 8) != 0 && g.c < 8)) &&
            ub >= 112ULL * 1024ULL) {
            const uint64_t totalPlanes = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c);
            uint64_t tileE = 4096ULL;
            if (totalPlanes < static_cast<uint64_t>(cores)) {
                const uint64_t wantTiles = (static_cast<uint64_t>(cores) + totalPlanes - 1ULL) / totalPlanes;
                uint64_t cand = ((static_cast<uint64_t>(plane) + wantTiles - 1ULL) / wantTiles + 63ULL) / 64ULL * 64ULL;
                if (cand < 256ULL)
                    cand = 256ULL;
                if (cand < tileE)
                    tileE = cand;
            }
            const uint64_t tilesPerPlane = (static_cast<uint64_t>(plane) + tileE - 1ULL) / tileE;
            const uint64_t totalTasks = totalPlanes * tilesPerPlane;
            const uint64_t chosenBlocks = std::min<uint64_t>(static_cast<uint64_t>(cores), totalTasks);
            data->layoutMode = DwLayout::kPwStream;
            data->tileWidth = static_cast<int64_t>(tileE);
            data->layoutWidth = plane;
            data->layoutHeight = static_cast<int64_t>(tilesPerPlane);
            data->taskCount = totalTasks;
            workspace[0] = 0;
            context->SetBlockDim(static_cast<uint32_t>(chosenBlocks));
            context->SetTilingKey(halfPw ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_PW_FAST_HALF)
                                         : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_PW_FAST_FLOAT));
            return true;
        }
        // 对非对齐小平面按一维连续区域搬运。
        if (!singleton && g.c >= 2 && plane >= 2 && plane <= 255 && (plane % 8) != 0 && ub >= 72ULL * 1024ULL) {
            const uint64_t totalPlanes = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c);
            const uint64_t maxPerCore = std::min<uint64_t>(256ULL, 2048ULL / static_cast<uint64_t>(plane));
            if (maxPerCore >= 1ULL) {
                const uint64_t minBlkCap = (totalPlanes + maxPerCore - 1ULL) / maxPerCore;
                const uint64_t totalElems = totalPlanes * static_cast<uint64_t>(plane);
                const uint64_t wantBlk = std::max<uint64_t>(
                    {minBlkCap, std::min<uint64_t>(totalPlanes, 4ULL), (totalElems + 2047ULL) / 2048ULL});
                uint64_t chosenBlk = std::min<uint64_t>({static_cast<uint64_t>(cores), totalPlanes, wantBlk});
                if (g.n >= 2 && g.n <= cores) {
                    uint64_t bestAligned = 0ULL;
                    const int64_t maxCpb =
                        static_cast<int64_t>(std::min<uint64_t>(
                            static_cast<uint64_t>(cores), std::max<uint64_t>(chosenBlk, static_cast<uint64_t>(g.n)))) /
                        g.n;
                    for (int64_t cpb = maxCpb; cpb >= 1; --cpb) {
                        const uint64_t cand = static_cast<uint64_t>(g.n * cpb);
                        if ((g.c % cpb) == 0 && cand >= minBlkCap && cand <= static_cast<uint64_t>(cores) &&
                            cand <= totalPlanes) {
                            bestAligned = cand;
                            break;
                        }
                    }
                    if (bestAligned >= 1ULL)
                        chosenBlk = bestAligned;
                }
                const uint64_t perCore = (totalPlanes + chosenBlk - 1ULL) / std::max<uint64_t>(1ULL, chosenBlk);
                const bool contigAll =
                    (g.n == 1) || (perCore <= static_cast<uint64_t>(g.c) &&
                                   (static_cast<uint64_t>(g.c) % perCore) == 0ULL && (totalPlanes % chosenBlk) == 0ULL);
                if (perCore <= maxPerCore && (contigAll || g.c <= 1024)) {
                    data->layoutMode = DwLayout::kPwUnaligned;
                    data->layoutWidth = plane;
                    data->layoutHeight = static_cast<int64_t>(perCore);
                    data->taskCount = totalPlanes;
                    workspace[0] = 0;
                    context->SetBlockDim(static_cast<uint32_t>(chosenBlk));
                    context->SetTilingKey(halfPw ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_PW_FAST_HALF)
                                                 : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_PW_FAST_FLOAT));
                    return true;
                }
            }
        }
        // 其余极罕见超大 1x1 交由通用兜底（SCH_MODE_0/1 lm=0），旧 TPipe lm=0/1/2 已移除。
        return false;
    }
    return false;
}

// 感受野覆盖整张输入且只输出一个元素时，按平面分配点积。
static inline bool TryTilingOrderedDot(Dw2dTilingCtx& ctx)
{
    auto* context = ctx.context;
    auto* data = ctx.data;
    auto* workspace = ctx.workspace;
    const auto* desc = ctx.desc;
    const auto* b = ctx.b;
    const auto* stride = ctx.stride;
    const auto* pad = ctx.pad;
    const auto* dilation = ctx.dilation;
    const auto& g = ctx.g;
    auto& hardware = *ctx.hardware;
    const int64_t cores = ctx.cores;
    const uint64_t ub = ctx.ub;
    (void)b;
    (void)hardware;
    // 单输出全空间核：优先零转置树归约+WholeReduceSum (layoutMode=10，支持任意 C>=1)，超大核回退有序点积 V2。
    if (data->layoutMode == DwLayout::kDefault && g.c >= 1 && g.h == g.kh && g.w == g.kw && g.kh * g.kw >= 4 &&
        *pad == 0 && *dilation == 1 && g.oh == 1 && g.ow == 1) {
        const bool halfOd = desc->GetDataType() == ge::DT_FLOAT16;
        const int64_t kernel = g.kh * g.kw;
        const uint64_t elemBytes = halfOd ? 2ULL : 4ULL;
        const uint64_t kAl = static_cast<uint64_t>(((kernel + 63) / 64) * 64);
        if (kAl <= 2040ULL) {
            int64_t bestFastBlock = 0;
            uint64_t bestFastWaves = UINT64_MAX;
            uint64_t bestFastCores = 0;
            for (const int64_t candBlock :
                 {int64_t(64), int64_t(32), int64_t(16), int64_t(8), int64_t(4), int64_t(2), int64_t(1)}) {
                if (candBlock > g.c && candBlock > 1)
                    continue;
                const uint64_t tasks =
                    static_cast<uint64_t>(g.n) * static_cast<uint64_t>((g.c + candBlock - 1) / candBlock);
                const uint64_t waves = (tasks + uint64_t(cores) - 1) / uint64_t(cores);
                const uint64_t activeCores = std::min<uint64_t>(uint64_t(cores), tasks);
                const uint64_t slotElems = static_cast<uint64_t>(candBlock) * kAl;
                const uint64_t outAl = static_cast<uint64_t>(((candBlock + 15) / 16) * 16);
                const uint64_t req = 2ULL * slotElems * elemBytes + 2ULL * slotElems * elemBytes + slotElems * 4ULL +
                                     (halfOd ? (slotElems * 4ULL + 2ULL * outAl * 2ULL + 64ULL) : 0ULL) +
                                     (data->hasBias ? (2ULL * outAl * 4ULL + 128ULL) : 0ULL) + 2ULL * outAl * 4ULL +
                                     320ULL + DwLimit::kUbReserveBytes;
                if (req <= ub) {
                    if (waves < bestFastWaves ||
                        (waves == bestFastWaves && (activeCores > bestFastCores ||
                                                    (activeCores == bestFastCores && candBlock > bestFastBlock)))) {
                        bestFastWaves = waves;
                        bestFastCores = activeCores;
                        bestFastBlock = candBlock;
                    }
                }
            }
            if (bestFastBlock > 0) {
                const uint64_t rawBlkOd = halfOd ? 16ULL : 8ULL;
                const uint64_t rawSlotAlOd =
                    (((static_cast<uint64_t>(bestFastBlock) * static_cast<uint64_t>(kernel)) + 63ULL) / 64ULL) * 64ULL;
                const uint64_t slotEOd = static_cast<uint64_t>(bestFastBlock) * kAl;
                const uint64_t outAlOd = static_cast<uint64_t>(((bestFastBlock + 15) / 16) * 16);
                const uint64_t xwSlotOd = rawSlotAlOd + rawBlkOd;
                const uint64_t burstDupB = 256ULL + 256ULL + slotEOd * 4ULL;
                const uint64_t burstUb = burstDupB + (rawSlotAlOd + 64ULL) * 4ULL + 4ULL * xwSlotOd * elemBytes +
                                         slotEOd * 4ULL +
                                         (halfOd ? (rawSlotAlOd * 4ULL + 2ULL * outAlOd * 2ULL + 64ULL) : 0ULL) +
                                         (data->hasBias ? (2ULL * outAlOd * 4ULL + 128ULL) : 0ULL) +
                                         2ULL * outAlOd * 4ULL + 512ULL + DwLimit::kUbReserveBytes;
                const bool use1DBurstOd = ((static_cast<uint64_t>(kernel) % rawBlkOd) != 0ULL) && (kernel <= 64) &&
                                          (kAl <= 64ULL) && (burstDupB <= DwLimit::kLowUbBudgetBytes) &&
                                          (burstUb <= ub);
                data->layoutMode = DwLayout::kOrderedDot;
                data->layoutWidth = bestFastBlock;
                data->layoutHeight = use1DBurstOd ? 2 : 1;
                data->taskCount =
                    static_cast<uint64_t>(g.n) * static_cast<uint64_t>((g.c + bestFastBlock - 1) / bestFastBlock);
                workspace[0] = 0;
                context->SetBlockDim(static_cast<uint32_t>(std::min<uint64_t>(uint64_t(cores), data->taskCount)));
                context->SetTilingKey(halfOd ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_ORDERED_DOT_V2_HALF)
                                             : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_ORDERED_DOT_V2_FLOAT));
                return true;
            }
        }
        // 无法容纳完整点积时保留通用分派。
    }
    return false;
}
} // namespace optiling
#endif
