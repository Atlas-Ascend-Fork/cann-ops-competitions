/*!
 * \file dw2d_tiling_vec.h
 * \brief 根据行对齐、采样间隔与 UB 工作集选择向量路径。专用布局不适用时保留通用分块。
 */

#ifndef DW2D_TILING_VEC_H
#define DW2D_TILING_VEC_H
#include "dw2d_tiling_common.h"

namespace optiling
{
static inline bool TryTilingC16StridedHalf(Dw2dTilingCtx& ctx, bool wide = false, bool orderedTaps = false);

// 输出平面与全部 tap 的映射常驻 UB。只按输入几何与实际可用核数分派，核间按平面独立写回。
static inline bool TryTilingResidentWindow(Dw2dTilingCtx& ctx, bool tryChannelGroup = false)
{
    const auto& g = ctx.g;
    const int64_t planeLimit = ctx.cores * 4;
    if (g.n > planeLimit || g.c > planeLimit || g.n * g.c > planeLimit || g.h > 2048 || g.w > 2048 ||
        g.h * g.w > 2048 || g.oh > 128 || g.ow > 128 || g.oh * g.ow > 128 || g.kh > 96 || g.kw > 96 ||
        g.kh * g.kw > 96 || *ctx.stride > UINT32_MAX || *ctx.dilation > UINT32_MAX) {
        return false;
    }
    const bool half = ctx.desc->GetDataType() == ge::DT_FLOAT16;
    const uint32_t elemBytes = half ? 2U : 4U;
    const uint32_t lanesPerBlock = 32U / elemBytes;
    const uint32_t outputs = static_cast<uint32_t>(g.oh * g.ow);
    const uint32_t span = (outputs + lanesPerBlock - 1U) / lanesPerBlock * lanesPerBlock;
    const uint32_t samples = span * static_cast<uint32_t>(g.kh * g.kw);
    if (samples <= 768U || samples > kMapMaxSamples || SmallMapSeedPitch(g.h, g.w, *ctx.pad, lanesPerBlock) == 0U) {
        return false;
    }
    // 该版 Vector 指令要求寻址范围落在前 64 KiB，同时需满足实际可用 UB 容量。
    const uint64_t workingBytes =
        SmallMapFixedBytes(elemBytes) + static_cast<uint64_t>(samples) * (sizeof(uint32_t) + elemBytes);
    if (workingBytes > std::min<uint64_t>(ctx.ub, UINT16_MAX) ||
        ctx.hardware->GetSocVersion() == platform_ascendc::SocVersion::RESERVED_VERSION) {
        return false;
    }
    // 连续方核可按 32 B 通道块复用滑窗。采用有序 C16 保留同一输出的 FP32 舍入次序。
    if (tryChannelGroup && g.c % (32 / sizeof(uint16_t)) == 0 && *ctx.stride == 1 && *ctx.dilation == 1 &&
        g.kh == g.kw && TryTilingC16StridedHalf(ctx, false, true)) {
        return true;
    }
    auto& data = *ctx.data;
    data.layoutMode = kSmallMapOffsetsMode;
    data.layoutWidth = span;
    data.layoutHeight = samples;
    data.tileRows = (g.h * g.w + lanesPerBlock - 1) / lanesPerBlock * lanesPerBlock;
    data.tilesPerRow = 0;
    data.taskCount = g.n * g.c;
    ctx.workspace[0] = 0;
    ctx.context->SetBlockDim(static_cast<uint32_t>(std::min<int64_t>(ctx.cores, data.taskCount)));
    ctx.context->SetTilingKey(half ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SMALL_MAP_HALF)
                                   : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SMALL_MAP_FLOAT));
    return true;
}

// 频繁的小平面按连续通道成组。一轮重复覆盖多个通道，宽度受 UB 和 8 位 repeat 步长约束。
static inline bool TryTilingGroupWindow(Dw2dTilingCtx& ctx)
{
    const auto& g = ctx.g;
    // 密集滑窗已有相邻输出复用；跨步或空洞采样优先评估一张表跨通道复用的收益。
    if (*ctx.stride == 1 && *ctx.dilation == 1)
        return false;
    if (g.c < 2 || g.kh * g.kw < 2 || g.kh * g.kw > 64 || g.oh * g.ow > 128 || g.h * g.w > 2048)
        return false;
    const bool half = ctx.desc->GetDataType() == ge::DT_FLOAT16;
    const uint32_t bytes = half ? 2U : 4U, block = 32U / bytes;
    const uint32_t inSlot = (static_cast<uint32_t>(g.h * g.w) + block - 1U) / block * block;
    const uint32_t span = (static_cast<uint32_t>(g.oh * g.ow) + block - 1U) / block * block;
    const uint32_t taps = g.kh * g.kw, count = span * taps;
    if (count > 1024U || count / block > 255U)
        return false;
    // 一波足够时分散不同平面；多波工作负载才合并通道以摊薄读表与权重搬运。
    const uint32_t planesPerCore = static_cast<uint32_t>((g.n * g.c + ctx.cores - 1) / ctx.cores);
    uint32_t group = std::min<uint32_t>({8U, static_cast<uint32_t>(g.c), planesPerCore});
    for (; group > 0; --group) {
        const uint32_t weights = (group * taps + block - 1U) / block * block;
        const uint64_t used = group * (2U * inSlot * bytes + count * (4U + bytes) + span * (half ? 6U : 4U)) +
                              weights * (bytes + 32U) + 320U;
        if (group * taps <= 255U && used <= std::min<uint64_t>(ctx.ub, UINT16_MAX))
            break;
    }
    if (group == 0 || ctx.context->GetTilingData<GroupWindowPacket>() == nullptr)
        return false;
    auto& d = *ctx.data;
    d.layoutMode = kGroupWindowMode;
    d.tileRows = group;
    d.tileWidth = inSlot;
    d.layoutWidth = span;
    d.layoutHeight = taps;
    d.tilesPerRow = (g.c + group - 1) / group;
    d.taskCount = g.n * d.tilesPerRow;
    ctx.workspace[0] = 0;
    ctx.context->SetBlockDim(static_cast<uint32_t>(std::min<int64_t>(ctx.cores, d.taskCount)));
    ctx.context->SetTilingKey(half ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SMALL_MAP_HALF)
                                   : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SMALL_MAP_FLOAT));
    return true;
}

static inline bool TryTilingSmallMapEarly(Dw2dTilingCtx& ctx)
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
    // 紧凑窗口可把与输入值无关的坐标表随 tiling 传入，所有核共用，消除设备端标量建表开销。
    // 行宽未对齐时，先评估能否用完整通道组做转置。
    const int64_t smallOutputs = g.oh * g.ow, smallTaps = g.kh * g.kw;
    const bool preferC16C8Tiny =
        (*stride == 1 && *dilation == 1 && g.kh == 3 && g.kw == 3 && g.n * g.c >= 64 && g.w >= 4 &&
         ((desc->GetDataType() == ge::DT_FLOAT16 && (g.c % 16) == 0 && (g.w % 16) != 0) ||
          (desc->GetDataType() == ge::DT_FLOAT && (g.c % 8) == 0 && (g.w % 8) != 0)));
    const bool halfSmall = (desc->GetDataType() == ge::DT_FLOAT16);
    const uint64_t totalPlanesSm = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c);
    // 短平面按每核有效平面数选择单组或跨平面批处理。
    {
        const int64_t blkSm = halfSmall ? 16 : 8;
        const uint64_t ebSm = halfSmall ? 2ULL : 4ULL;
        const bool keepHalfW8Even = halfSmall && (g.w == 8) && ((g.h % 2) == 0) && (g.h * 8 <= 256);
        if (g.kh == 3 && g.kw == 3 && *stride == 1 && *dilation == 1 && *pad == 1 && g.h >= 2 && g.h <= 64 &&
            g.w >= 2 && g.w <= 15 && (g.w % blkSm) != 0 && !keepHalfW8Even && ub >= 64ULL * 1024ULL) {
            const int64_t wPad = (g.w <= 7) ? 8 : 16;
            const int64_t hSlot = (wPad == 8) ? ((g.h + 1) & ~1) : g.h;
            const uint64_t planePad = static_cast<uint64_t>(hSlot * wPad);
            const bool fitsTinyPlane = (planePad <= 256ULL) && (totalPlanesSm <= 16ULL);
            if (fitsTinyPlane) {
                const uint64_t wantBlk = (totalPlanesSm <= 8ULL) ? totalPlanesSm : ((totalPlanesSm + 1ULL) / 2ULL);
                const uint64_t chosenBlk = std::min<uint64_t>({static_cast<uint64_t>(cores), totalPlanesSm, wantBlk});
                const uint64_t perCoreMax = (totalPlanesSm + chosenBlk - 1ULL) / std::max<uint64_t>(1ULL, chosenBlk);
                const bool contigCur2 =
                    (perCoreMax <= 1ULL) || (g.n == 1) ||
                    ((static_cast<uint64_t>(g.c) % perCoreMax) == 0ULL && (totalPlanesSm % chosenBlk) == 0ULL);
                if (perCoreMax <= 2ULL && contigCur2) {
                    const uint64_t chunkPad = perCoreMax * planePad;
                    const uint64_t chunkRawAl =
                        ((perCoreMax * static_cast<uint64_t>(g.h * g.w) + static_cast<uint64_t>(blkSm) - 1ULL) /
                         static_cast<uint64_t>(blkSm)) *
                        static_cast<uint64_t>(blkSm);
                    const uint64_t idxAlloc = ((chunkPad + 63ULL) / 64ULL) * 64ULL;
                    const uint64_t patU64 = (((chunkPad + 16ULL) + 63ULL) / 64ULL + 3ULL) & ~3ULL;
                    const uint64_t patOutB = (((chunkPad + 255ULL) / 256ULL) * 32ULL) + 32ULL;
                    const uint64_t dupZoneB =
                        64ULL + (halfSmall ? (chunkPad * 2ULL) : 0ULL) + (chunkPad + 32ULL) * 4ULL + patOutB + 256ULL;
                    const uint64_t wbWorst = (g.n == 1) ? perCoreMax : static_cast<uint64_t>(g.c);
                    const uint64_t wUbB =
                        ((((wbWorst * 9ULL + static_cast<uint64_t>(blkSm) - 1ULL) / static_cast<uint64_t>(blkSm)) *
                              static_cast<uint64_t>(blkSm) +
                          static_cast<uint64_t>(blkSm)) *
                         ebSm);
                    const uint64_t bUbB = data->hasBias ? ((((wbWorst + 7ULL) / 8ULL) * 8ULL + 8ULL) * 4ULL) : 32ULL;
                    const uint64_t extraSumB = (perCoreMax == 1ULL) ? (2ULL * chunkPad * 4ULL) : 0ULL;
                    const uint64_t totalUbB = dupZoneB + (chunkRawAl + static_cast<uint64_t>(blkSm)) * ebSm * 2ULL +
                                              idxAlloc * 4ULL + 3ULL * chunkPad * 4ULL + extraSumB +
                                              2ULL * patU64 * 8ULL + wUbB + bUbB + DwLimit::kUbReserveBytes;
                    if ((g.n == 1 || g.c <= 256) && dupZoneB <= DwLimit::kLowUbBudgetBytes && totalUbB <= ub) {
                        data->layoutMode = DwLayout::kUltraTiny;
                        data->layoutWidth = wPad;
                        data->layoutHeight = static_cast<int64_t>(perCoreMax);
                        data->taskCount = static_cast<int64_t>(totalPlanesSm);
                        workspace[0] = 0;
                        context->SetBlockDim(static_cast<uint32_t>(chosenBlk));
                        context->SetTilingKey(halfSmall ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SMALL_MAP_HALF)
                                                        : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SMALL_MAP_FLOAT));
                        return true;
                    }
                }
            }
            // 改用 (lm=32) 跨平面并行引擎
            if (!(preferC16C8Tiny && (g.w >= 9 || g.h >= 16))) {
                const uint64_t totalPadAll = totalPlanesSm * planePad;
                const uint64_t maxChunkPadCap = halfSmall ? 3584ULL : 2048ULL;
                if (planePad <= 1024ULL && totalPadAll <= (halfSmall ? 16384ULL : 65536ULL)) {
                    const uint64_t maxChunkP = std::min<uint64_t>(16ULL, maxChunkPadCap / planePad);
                    if (maxChunkP >= 1ULL) {
                        const uint64_t targetPadCore = halfSmall ? 1024ULL : 512ULL;
                        const uint64_t capCores32 =
                            (totalPadAll <= (halfSmall ? 32768ULL : 16384ULL)) ? 16ULL : static_cast<uint64_t>(cores);
                        uint64_t wantBlk =
                            (totalPlanesSm <= 8ULL)
                                ? totalPlanesSm
                                : std::max<uint64_t>(4ULL, (totalPadAll + targetPadCore - 1ULL) / targetPadCore);
                        uint64_t chosenBlk = std::min<uint64_t>({capCores32, totalPlanesSm, wantBlk});
                        if (g.n == 1 && totalPlanesSm > chosenBlk && (totalPlanesSm % chosenBlk) != 0ULL) {
                            const uint64_t curPc = (totalPlanesSm + chosenBlk - 1ULL) / chosenBlk;
                            if (curPc > 1ULL) {
                                const uint64_t betterBlk = (totalPlanesSm + curPc - 2ULL) / (curPc - 1ULL);
                                if (betterBlk <= capCores32 && betterBlk <= chosenBlk + 2ULL)
                                    chosenBlk = betterBlk;
                            }
                        }
                        if (g.n >= 2 && totalPlanesSm > 8ULL) {
                            const uint64_t minKeep = std::max<uint64_t>(4ULL, (chosenBlk + 1ULL) / 2ULL);
                            for (uint64_t cand = chosenBlk; cand >= minKeep; --cand) {
                                if ((totalPlanesSm % cand) != 0ULL)
                                    continue;
                                const uint64_t pc = totalPlanesSm / cand;
                                if (pc <= static_cast<uint64_t>(g.c) && (static_cast<uint64_t>(g.c) % pc) == 0ULL) {
                                    chosenBlk = cand;
                                    break;
                                }
                            }
                        }
                        const uint64_t perCoreMax =
                            (totalPlanesSm + chosenBlk - 1ULL) / std::max<uint64_t>(1ULL, chosenBlk);
                        if (perCoreMax <= maxChunkP) {
                            const uint64_t chunkPad = perCoreMax * planePad;
                            const uint64_t chunkRawAl =
                                ((perCoreMax * static_cast<uint64_t>(g.h * g.w) + static_cast<uint64_t>(blkSm) - 1ULL) /
                                 static_cast<uint64_t>(blkSm)) *
                                static_cast<uint64_t>(blkSm);
                            const uint64_t idxAlloc = ((chunkPad + 63ULL) / 64ULL) * 64ULL;
                            const uint64_t patBytes =
                                (((chunkPad + static_cast<uint64_t>(blkSm) + 255ULL) / 256ULL) * 32ULL) + 64ULL;
                            const uint64_t patOutBytes = (((chunkPad + 255ULL) / 256ULL) * 32ULL) + 32ULL;
                            const uint64_t dupZoneB = (chunkRawAl + static_cast<uint64_t>(blkSm)) * ebSm +
                                                      (chunkPad + 2ULL * static_cast<uint64_t>(blkSm)) * ebSm +
                                                      idxAlloc * 4ULL + 2ULL * patBytes + patOutBytes + 1280ULL;
                            const bool singleP = (perCoreMax == 1ULL);
                            const uint64_t wbWorst = (g.n == 1) ? perCoreMax : static_cast<uint64_t>(g.c);
                            const bool wbOk = (g.n == 1) || (g.c <= 256);
                            const uint64_t wUbB = singleP ? (16ULL * ebSm)
                                                          : ((((wbWorst * 9ULL + static_cast<uint64_t>(blkSm) - 1ULL) /
                                                               static_cast<uint64_t>(blkSm)) *
                                                                  static_cast<uint64_t>(blkSm) +
                                                              static_cast<uint64_t>(blkSm)) *
                                                             ebSm);
                            const uint64_t computeUbB = chunkPad * (halfSmall ? (2ULL * 2ULL + 6ULL * 4ULL + 2ULL)
                                                                              : (2ULL * 4ULL + 3ULL * 4ULL));
                            const uint64_t auxUbB = wUbB + (singleP ? 32ULL : 8192ULL) + DwLimit::kUbReserveBytes;
                            if (wbOk && dupZoneB <= DwLimit::kVectorAddressBytes &&
                                (dupZoneB + computeUbB + auxUbB) <= ub) {
                                data->layoutMode = DwLayout::kUnalignedK3;
                                data->layoutWidth = wPad;
                                data->layoutHeight = static_cast<int64_t>(perCoreMax);
                                data->taskCount = static_cast<int64_t>(totalPlanesSm);
                                workspace[0] = 0;
                                context->SetBlockDim(static_cast<uint32_t>(chosenBlk));
                                context->SetTilingKey(halfSmall
                                                          ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SMALL_MAP_HALF)
                                                          : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SMALL_MAP_FLOAT));
                                return true;
                            }
                        }
                    }
                }
            }
        }
    }
    bool canUseHalfBurst = false;
    const bool microK3Sm = halfSmall && *stride == 1 && *dilation == 1 && *pad == 1 && g.kh == 3 && g.kw == 3 &&
                           ((g.w == 8 && (g.h % 2) == 0) || g.w == 16) && g.h >= 2 && g.h * g.w <= 256 &&
                           totalPlanesSm >= 1ULL && totalPlanesSm <= 8ULL &&
                           totalPlanesSm <= static_cast<uint64_t>(cores) && ub >= 64ULL * 1024ULL;
    if (microK3Sm) {
        canUseHalfBurst = true;
    } else if (halfSmall && *stride == 1 && *dilation == 1 && *pad == 1 && g.kh == 3 && g.kw == 3 && g.w == 8 &&
               g.h >= 2 && (g.h % 2) == 0 && g.h * 8 <= 256 && totalPlanesSm >= 4ULL && ub >= 120ULL * 1024ULL) {
        if (totalPlanesSm <= 8ULL && totalPlanesSm <= static_cast<uint64_t>(cores)) {
            canUseHalfBurst = true;
        } else if (totalPlanesSm > 8ULL) {
            const uint64_t hwSm = static_cast<uint64_t>(g.h * 8);
            const uint64_t minBlkSm = (totalPlanesSm + 15ULL) / 16ULL;
            const uint64_t maxCrossSm = totalPlanesSm / 2ULL;
            const uint64_t wantCrossSm =
                (totalPlanesSm <= 32ULL) ? std::min<uint64_t>(8ULL, maxCrossSm) : std::max<uint64_t>(4ULL, minBlkSm);
            const uint64_t cBlkSm = std::min<uint64_t>({static_cast<uint64_t>(cores), maxCrossSm, wantCrossSm});
            const uint64_t perCSm = (totalPlanesSm + cBlkSm - 1ULL) / std::max<uint64_t>(1ULL, cBlkSm);
            const bool contigSm =
                (g.n == 1) || (perCSm <= static_cast<uint64_t>(g.c) && (static_cast<uint64_t>(g.c) % perCSm) == 0ULL &&
                               (totalPlanesSm % cBlkSm) == 0ULL);
            canUseHalfBurst = (perCSm >= 2ULL && perCSm <= 16ULL && perCSm * hwSm <= 2048ULL && contigSm);
        }
    }
    const bool skipSmallMapFast = canUseHalfBurst ||
                                  // 满足整行搬运时由 K3 连续访问路径处理，无需建立采样表。
                                  (*stride == 1 && *dilation == 1 && *pad == 1 && g.kh == 3 && g.kw == 3 && g.h >= 2 &&
                                   totalPlanesSm >= 4ULL && g.c <= 256 && ub >= 96ULL * 1024ULL &&
                                   (halfSmall ? (g.w >= 16 && (g.w % 16) == 0 && g.w <= 128 && ub >= 128ULL * 1024ULL)
                                              : (g.w >= 8 && (g.w % 8) == 0 && g.w <= 64))) ||
                                  // Zero-table full-spatial ordered dot product (ORDERED_DOT_V2)
                                  (g.c >= 8 && g.h == g.kh && g.w == g.kw && smallTaps >= 4 && *pad == 0 &&
                                   *dilation == 1 && g.oh == 1 && g.ow == 1 && ub >= 64ULL * 1024ULL) ||
                                  // Contiguous 1D row/col (Axis)
                                  (((g.w == 1 && g.kw == 1 && g.kh > 1) || (g.h == 1 && g.kh == 1 && g.kw > 1)) &&
                                   *pad == 0 && std::max(g.oh, g.ow) >= 16 && ub >= 64ULL * 1024ULL);
    // 一个 FP16 平面波直接计算。多个波先让后续 C16/C8 调度评估跨通道复用。
    if (!preferC16C8Tiny && !skipSmallMapFast && halfSmall && totalPlanesSm <= static_cast<uint64_t>(cores) &&
        TryTilingResidentWindow(ctx, true))
        return true;
    if (!preferC16C8Tiny && !skipSmallMapFast && ub >= 36 * 1024 && smallTaps >= 2 && smallOutputs <= 128 &&
        g.h * g.w <= 2048 && g.n * g.c <= cores * 4) {
        const bool halfType = desc->GetDataType() == ge::DT_FLOAT16;
        const uint32_t bytes = halfType ? 2 : 4;
        const uint32_t block = 32 / bytes;
        const uint32_t span = (smallOutputs + block - 1) / block * block;
        const int64_t count = span * smallTaps;
        if (count <= 768) {
            const uint32_t rawAligned = (g.h * g.w + block - 1) / block * block;
            data->layoutMode = DwLayout::kDefault;
            data->layoutWidth = span;
            data->layoutHeight = count;
            data->tileRows = rawAligned;
            data->taskCount = g.n * g.c;
            workspace[0] = 0;
            uint32_t chosenBlk = static_cast<uint32_t>(std::min(cores, data->taskCount));
            // 若同一核能处理多个平面，则复用偏移表并限制并发读。
            const uint32_t inSlot = rawAligned + block;
            const uint32_t ws = ((static_cast<uint32_t>(smallTaps) + block - 1U) / block) * block;
            const uint32_t maxInE = halfType ? 4096U : 2048U;
            const uint32_t maxOutE = halfType ? 4096U : 2048U;
            const uint32_t maxWE = halfType ? 2048U : 1024U;
            const uint32_t maxPByW = std::min<uint32_t>(256U, maxWE / ws);
            const uint32_t maxP = std::min({maxInE / inSlot, maxOutE / span, maxPByW});
            if (ub >= 120ULL * 1024ULL && smallTaps <= 96 && maxP >= 1U &&
                (g.n == 1 || g.c <= static_cast<int64_t>(maxPByW))) {
                const uint64_t totalP = static_cast<uint64_t>(data->taskCount);
                // 按总元素数限制小图并发，避免多核争用 L2。
                const uint64_t wantBlk =
                    (totalP * static_cast<uint64_t>(span) <= 512ULL)
                        ? std::min<uint64_t>(totalP, 4ULL)
                        : ((totalP <= 64ULL)
                               ? std::min<uint64_t>(totalP, 8ULL)
                               : std::min<uint64_t>(16ULL, std::max<uint64_t>(8ULL, (totalP + 7ULL) / 8ULL)));
                const uint64_t minBlkCap = (totalP + static_cast<uint64_t>(maxP) - 1ULL) / static_cast<uint64_t>(maxP);
                uint64_t blkCand =
                    std::min<uint64_t>({static_cast<uint64_t>(cores), totalP, std::max(wantBlk, minBlkCap)});
                // Batch-align blkCand when N>=2 so every core is localContig with tiny wAll & <=16 planes/core
                if (g.n >= 2 && g.n <= 16) {
                    const uint64_t targetBlk = std::min<uint64_t>(16ULL, std::max<uint64_t>(8ULL, blkCand));
                    uint64_t bestAligned = 0ULL;
                    for (int64_t cpb = static_cast<int64_t>(targetBlk) / g.n; cpb >= 1; --cpb) {
                        const uint64_t cand = static_cast<uint64_t>(g.n * cpb);
                        if ((g.c % cpb) == 0 && cand >= minBlkCap && cand <= static_cast<uint64_t>(cores) &&
                            cand <= totalP) {
                            bestAligned = cand;
                            break;
                        }
                    }
                    if (bestAligned >= 4ULL)
                        blkCand = bestAligned;
                }
                const uint64_t perCoreMax = (totalP + blkCand - 1ULL) / std::max<uint64_t>(1ULL, blkCand);
                if (perCoreMax <= static_cast<uint64_t>(maxP)) {
                    // 每核仅一个平面时，直接复用单平面 Gather 与按 tap 顺序累加。
                    data->layoutMode =
                        (perCoreMax == 1 && SmallMapSeedPitch(g.h, g.w, *pad, block) != 0) ? kSmallMapOffsetsMode : 1;
                    chosenBlk = static_cast<uint32_t>(blkCand);
                }
            }
            context->SetBlockDim(chosenBlk);
            context->SetTilingKey(halfType ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SMALL_MAP_HALF)
                                           : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SMALL_MAP_FLOAT));
            return true;
        }
    }
    // 单行或单列在 NCHW 平面内连续。只改变内核内部坐标，保持外部输出形状。
    const bool column = g.w == 1 && g.kw == 1 && g.kh > 1;
    const bool row = g.h == 1 && g.kh == 1 && g.kw > 1;
    if ((column || row) && *pad == 0) {
        const int64_t inputLength = column ? g.h : g.w;
        const int64_t weightLength = column ? g.kh : g.kw;
        const int64_t outputLength = column ? g.oh : g.ow;
        const bool half = desc->GetDataType() == ge::DT_FLOAT16;
        const int64_t alignment = half ? 16 : 8;
        const int64_t inputSpan = (inputLength + alignment - 1) / alignment * alignment;
        const int64_t weightSpan = (weightLength + alignment - 1) / alignment * alignment;
        const int64_t outputSpan = (outputLength + 127) / 128 * 128;
        const uint64_t required =
            (inputSpan + weightSpan) * (half ? 2 : 4) + outputSpan * (half ? 12 : 16) + 16384 + (b ? 32 : 0);
        if (outputLength >= 16 && required <= ub) {
            data->h = 1;
            data->w = inputLength;
            data->kh = 1;
            data->kw = weightLength;
            data->oh = 1;
            data->ow = outputLength;
            data->tileWidth = outputSpan;
            data->tileRows = 1;
            data->tilesPerRow = 1;
            data->layoutMode = DwLayout::kAlignedInput;
            data->layoutWidth = 0;
            data->layoutHeight = 0;
            data->taskCount = g.n * g.c;
            workspace[0] = 0;
            context->SetBlockDim(static_cast<uint32_t>(std::min(cores, data->taskCount)));
            context->SetTilingKey(half ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_AXIS_HALF)
                                       : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_AXIS_FLOAT));
            return true;
        }
    }
    return false;
}

// 同一条带高度的 UB 开销和每波工作量相同，条带数增大只会增加波数。
// 对高为 r 的条带，ceil(height / n) == r 的最后一项为 (height-1)/(r-1)。
static inline int64_t NextStripCount(int64_t height, int64_t count, int64_t rows)
{
    if (count < rows)
        return count + 1;
    return rows == 1 ? height + 1 : (height - 1) / (rows - 1) + 1;
}

// 以 16 个 FP16 通道填满一个 DMA 块，按输出行划分每个通道组的工作。
static inline bool TryTilingC16StridedHalf(Dw2dTilingCtx& ctx, bool wide, bool orderedTaps)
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
    const bool tinyWillTake = ctx.tinyWillTake;
    const bool halfT = (desc->GetDataType() == ge::DT_FLOAT16);
    const int64_t pw = g.w + 2 * (*pad);
    const int64_t taps = g.kh * g.kw;
    const int64_t effK = (g.kh - 1) * (*dilation) + 1;
    const uint64_t inPlaneBytes = static_cast<uint64_t>(g.h) * static_cast<uint64_t>(g.w) * 2ULL;
    const uint64_t outPlaneBytes = static_cast<uint64_t>(g.oh) * static_cast<uint64_t>(g.ow) * 2ULL;
    const bool stridedC16 =
        ((!tinyWillTake || g.kh >= 5 || (g.n * g.c * g.oh * g.ow >= 2048)) && (*stride >= 2 && *stride <= 4) &&
         (*dilation >= 1 && *dilation <= 4) && g.kh == g.kw && (g.kh == 3 || g.kh == 5 || g.kh == 7));
    const bool smallS1C16 =
        (*stride == 1 && *dilation >= 1 && *dilation <= 4 && g.kh == g.kw &&
         (((g.kh == 5 || g.kh == 7 || g.kh == 9) && (*dilation == 1 || g.kh <= 7) && g.oh * g.ow <= 4096 &&
           g.h * g.w <= 4096 && ((g.w % 16) != 0 || *dilation >= 2 || g.oh * g.ow <= 1024) && g.n * (g.c / 16) >= 1) ||
          (g.kh == 3 &&
           (((g.w % 16) != 0 && (g.n * (g.c / 16) >= 2 || (g.n * (g.c / 16) == 1 && g.h * g.w >= 144))) ||
            (*dilation >= 2 && g.n * (g.c / 16) >= 1)) &&
           g.oh * g.ow <= 4096 && g.h * g.w <= 4096)));
    const bool flatS1 = (*stride == 1);
    if (data->layoutMode == DwLayout::kDefault && halfT && (stridedC16 || smallS1C16) && *pad >= 0 &&
        *pad <= (g.kh - 1) * (*dilation) && (g.c % 16) == 0 && g.c >= 16 && g.h >= 2 && g.w >= 2 && g.oh >= 1 &&
        g.ow >= 1 && g.ow <= 1020 && (wide || flatS1 || ((*stride) * pw <= 255 && g.ow * 2 <= 255)) &&
        inPlaneBytes <= DwBits::kLowWordMask && outPlaneBytes <= DwBits::kLowWordMask) {
        const uint64_t cgTotal = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c / 16);
        const uint64_t wElems = 16ULL * static_cast<uint64_t>(taps);
        const uint64_t wAl = ((wElems + 15ULL) / 16ULL) * 16ULL;
        const uint64_t padW = ((wElems + 127ULL) / 128ULL) * 128ULL;
        const uint64_t nfMinBytes = (padW + 320ULL) * 2ULL;
        // Device 端采用模板清零（nfScratch/nfMaskB/nfBitsB < zero64 < xPad <= 64 KiB），sumF* 置后以支持超过 64 KiB 的缓冲区
        const uint64_t nfDupB = (padW + 256ULL) * 2ULL + (data->hasBias ? 512ULL : 0ULL);
        const uint64_t fixedUb = wAl * 2ULL + 64ULL + wAl * 4ULL + 64ULL + wAl * 2ULL + 64ULL +
                                 static_cast<uint64_t>(taps) * 128ULL + 64ULL + nfMinBytes + 256ULL +
                                 (data->hasBias ? 512ULL : 0ULL) + DwLimit::kUbReserveBytes;
        int64_t bestStripOh = 0;
        uint64_t bestScore = UINT64_MAX;
        const uint64_t totalOutElems = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c) *
                                       static_cast<uint64_t>(g.oh) * static_cast<uint64_t>(g.ow);
        // 910B4 精准控核：
        // - smallS1 K>=5: <=12288 用 capSmallS1，(12288,32768] 控 16 核避 halo 增加；>32768 放行全核（oh<=16 仅限 K<=3，较大核允许更多并发）；
        // - strided K=3: <=73728 控核避 L2 争用与条带 halo 翻倍，>73728 放行全核
        const uint64_t s1Step = (cgTotal <= 4ULL) ? 2048ULL : 4096ULL;
        const uint64_t capSmallS1 = std::max<uint64_t>(
            std::min<uint64_t>(16ULL, std::max<uint64_t>(8ULL, (totalOutElems + s1Step - 1ULL) / s1Step)),
            (cgTotal >= 16ULL ? cgTotal : 0ULL));
        const uint64_t capStrK5 = std::max<uint64_t>(
            cgTotal, (totalOutElems > 16384ULL
                          ? 16ULL
                          : std::min<uint64_t>(16ULL, std::max<uint64_t>(8ULL, (totalOutElems + 2047ULL) / 2048ULL))));
        const uint64_t capStrK3 =
            std::max<uint64_t>(std::min<uint64_t>(16ULL, std::max<uint64_t>(8ULL, (totalOutElems + 2047ULL) / 2048ULL)),
                               (cgTotal >= 24ULL ? 18ULL : 0ULL));
        const bool smallS1CapHit =
            smallS1C16 &&
            ((g.kh == 3 && (totalOutElems <= 65536ULL || (totalOutElems <= 131072ULL && cgTotal <= 4ULL))) ||
             (g.kh >= 5 && totalOutElems <= 12288ULL));
        const bool smallS1K5Mid =
            smallS1C16 && (g.kh == 5) && (g.oh >= 20) && (totalOutElems > 12288ULL) && (totalOutElems <= 32768ULL);
        const bool strK5CapHit =
            stridedC16 && (g.kh >= 5) && (totalOutElems <= 16384ULL || (g.oh <= 16 && totalOutElems <= 32768ULL));
        uint64_t effCores =
            smallS1CapHit
                ? std::min<uint64_t>(static_cast<uint64_t>(cores), capSmallS1)
                : (smallS1K5Mid ? std::min<uint64_t>(static_cast<uint64_t>(cores), std::max<uint64_t>(16ULL, cgTotal))
                                : (strK5CapHit ? std::min<uint64_t>(static_cast<uint64_t>(cores), capStrK5)
                                               : ((stridedC16 && g.kh == 3 && totalOutElems <= 73728ULL)
                                                      ? std::min<uint64_t>(static_cast<uint64_t>(cores), capStrK3)
                                                      : static_cast<uint64_t>(cores))));
        if (smallS1C16 && g.kh <= 3 && cgTotal >= 16ULL && cgTotal <= static_cast<uint64_t>(cores) && g.oh <= 16 &&
            effCores > cgTotal) {
            effCores = cgTotal;
        }
        for (int64_t numStrips = 1, next = 1; numStrips <= g.oh; numStrips = next) {
            const int64_t stripOh = 1 + (g.oh - 1) / numStrips;
            next = NextStripCount(g.oh, numStrips, stripOh);
            if (stripOh > 255)
                continue;
            const int64_t maxInRows = (stripOh - 1) * (*stride) + effK;
            const uint64_t rawChAl =
                ((static_cast<uint64_t>(maxInRows) * static_cast<uint64_t>(g.w) + 15ULL) / 16ULL) * 16ULL;
            const uint64_t outChAl =
                ((static_cast<uint64_t>(stripOh) * static_cast<uint64_t>(g.ow) + 15ULL) / 16ULL) * 16ULL;
            if (rawChAl / 16ULL > 255ULL || outChAl / 16ULL > 255ULL)
                continue;
            const uint64_t blkMaxAl = std::max(rawChAl, outChAl);
            const uint64_t ph = static_cast<uint64_t>(maxInRows);
            const uint64_t flatPix =
                flatS1 ? (static_cast<uint64_t>(stripOh - 1) * static_cast<uint64_t>(pw) + static_cast<uint64_t>(g.ow))
                       : outChAl;
            const uint64_t sumPixAl = ((flatPix + 15ULL) / 16ULL) * 16ULL;
            const uint64_t sumB = std::max<uint64_t>(sumPixAl * 64ULL, nfMinBytes);
            const uint64_t sumBAl = ((sumB + 511ULL) / 512ULL) * 512ULL;
            const uint64_t xPadBCand = (((ph * static_cast<uint64_t>(pw) * 16ULL) + 255ULL) / 256ULL) * 512ULL;
            const uint64_t req = fixedUb + 2ULL * 16ULL * rawChAl * 2ULL + 16ULL * blkMaxAl * 2ULL + xPadBCand +
                                 sumBAl + 2ULL * 16ULL * outChAl * 2ULL + 512ULL;
            if (req > ub || nfDupB + 256ULL + xPadBCand > DwLimit::kVectorAddressBytes)
                continue;
            const uint64_t tasks = cgTotal * static_cast<uint64_t>(numStrips);
            const uint64_t waves = (tasks + effCores - 1ULL) / effCores;
            const uint64_t fixedStripPen = (flatS1 && g.kh >= 5) ? 160ULL : 64ULL;
            const uint64_t score =
                waves * (static_cast<uint64_t>(maxInRows) * static_cast<uint64_t>(g.w) +
                         static_cast<uint64_t>(stripOh) * static_cast<uint64_t>(g.ow) * 2ULL + fixedStripPen);
            if (score < bestScore) {
                bestScore = score;
                bestStripOh = stripOh;
            }
        }
        if (bestStripOh > 0) {
            const int64_t numStrips = (g.oh + bestStripOh - 1) / bestStripOh;
            const int64_t maxInR = (bestStripOh - 1) * (*stride) + effK;
            const uint64_t rawAl =
                ((static_cast<uint64_t>(maxInR) * static_cast<uint64_t>(g.w) + 15ULL) / 16ULL) * 16ULL;
            const uint64_t outAl =
                ((static_cast<uint64_t>(bestStripOh) * static_cast<uint64_t>(g.ow) + 15ULL) / 16ULL) * 16ULL;
            const uint64_t blkAl = std::max(rawAl, outAl);
            const uint64_t flatP =
                flatS1
                    ? (static_cast<uint64_t>(bestStripOh - 1) * static_cast<uint64_t>(pw) + static_cast<uint64_t>(g.ow))
                    : outAl;
            const uint64_t sumPAl = ((flatP + 15ULL) / 16ULL) * 16ULL;
            const uint64_t sumB1 = ((std::max<uint64_t>(sumPAl * 64ULL, nfMinBytes) + 511ULL) / 512ULL) * 512ULL;
            const uint64_t xPadB =
                (((static_cast<uint64_t>(maxInR) * static_cast<uint64_t>(pw) * 16ULL) + 255ULL) / 256ULL) * 512ULL;
            const uint64_t req1 = fixedUb + 2ULL * 16ULL * rawAl * 2ULL + 16ULL * blkAl * 2ULL + xPadB + sumB1 +
                                  2ULL * 16ULL * outAl * 2ULL + 512ULL;
            const uint64_t tasks = cgTotal * static_cast<uint64_t>(numStrips);
            const uint64_t rawBlk = std::min<uint64_t>(effCores, tasks);
            const uint64_t maxT = (tasks + rawBlk - 1ULL) / rawBlk;
            const uint64_t optBlk = (tasks + maxT - 1ULL) / maxT;
            int64_t accWays = 1;
            if (!orderedTaps) {
                // 跨步访问时连续 tap 写入三个独立 FP32 部分和；每三次乘加才需等待一次 PIPE_V。
                const uint64_t elemC = flatP * 16ULL;
                if (!flatS1) {
                    if (elemC <= 6144ULL && (nfDupB + 256ULL + xPadB <= DwLimit::kVectorAddressBytes) &&
                        req1 + 2ULL * sumB1 <= ub)
                        accWays = 3;
                } else {
                    const int64_t want = (g.kh >= 5) ? (elemC <= 6144ULL ? 3 : 1) : 1;
                    if (want == 3 && elemC >= 1024ULL && (nfDupB + 256ULL + xPadB <= DwLimit::kVectorAddressBytes) &&
                        req1 + 2ULL * sumB1 <= ub)
                        accWays = 3;
                }
            }
            data->layoutMode = DwLayout::kStridedC16;
            data->layoutWidth = 0;
            data->layoutHeight = 0;
            data->tileRows = bestStripOh;
            data->tileWidth = static_cast<int64_t>(ub);
            data->tilesPerRow = accWays;
            data->taskCount = tasks;
            workspace[0] = 0;
            context->SetBlockDim(static_cast<uint32_t>(optBlk));
            context->SetTilingKey(GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_C16_STRIDED_HALF));
            return true;
        }
    }
    return false;
}

// 按八个 FP32 通道重排行内采样，选择能放入 UB 的行数。
static inline bool TryTilingC8StridedFloat(Dw2dTilingCtx& ctx, bool orderedS1)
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
    const bool tinyWillTake = ctx.tinyWillTake;
    const bool narrowC8 = ctx.narrowC8;
    const bool halfT = (desc->GetDataType() == ge::DT_FLOAT16);
    const int64_t pw = g.w + 2 * (*pad);
    const int64_t taps = g.kh * g.kw;
    const int64_t effK = (g.kh - 1) * (*dilation) + 1;
    const uint64_t inPlaneBytes = static_cast<uint64_t>(g.h) * static_cast<uint64_t>(g.w) * 4ULL;
    const uint64_t outPlaneBytes = static_cast<uint64_t>(g.oh) * static_cast<uint64_t>(g.ow) * 4ULL;
    // 先前未命中对齐条带时仍可按 C8 处理。
    const bool stridedC8 =
        ((!tinyWillTake || g.kh >= 5 || (g.n * g.c * g.oh * g.ow >= 256)) && (*stride >= 2 && *stride <= 4) &&
         (*dilation >= 1 && *dilation <= 4) && g.kh == g.kw && (g.kh == 3 || g.kh == 5 || g.kh == 7));
    const bool smallS1C8 =
        (*stride == 1 && *dilation >= 1 && *dilation <= 4 && g.kh == g.kw &&
         (((g.kh == 5 || g.kh == 7 || g.kh == 9) && (*dilation == 1 || g.kh <= 7) &&
           g.oh * g.ow <= ((g.kh >= 7 && *dilation == 1) ? 1024 : 4096) && g.h * g.w <= 4096 && g.n * (g.c / 8) >= 2) ||
          (g.kh == 3 && ((g.w % 8) != 0 || *dilation >= 2) && g.oh * g.ow <= 4096 && g.h * g.w <= 4096 &&
           g.n * (g.c / 8) >= 2)));
    const bool flatS1C8 = (*stride == 1);
    if (data->layoutMode == DwLayout::kDefault && !halfT && (stridedC8 || smallS1C8 || orderedS1) && *pad >= 0 &&
        *pad <= (g.kh - 1) * (*dilation) && (g.c % 8) == 0 && g.c >= 8 && g.h >= 2 && g.w >= 2 && g.oh >= 1 &&
        g.ow >= 1 && ((flatS1C8 && g.ow <= 1020) || ((*stride) * pw <= 255 && g.ow <= 255)) &&
        inPlaneBytes <= DwBits::kLowWordMask && outPlaneBytes <= DwBits::kLowWordMask) {
        const uint64_t cgTotal = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c / 8);
        const uint64_t wElems = 8ULL * static_cast<uint64_t>(taps);
        const uint64_t wAl = ((wElems + 7ULL) / 8ULL) * 8ULL;
        // +256B 为 zero64 模板清零缓冲（解封 64 KiB sumB 限制）
        const uint64_t fixedUb = wAl * 4ULL + 64ULL + wAl * 4ULL + 64ULL + wAl * 4ULL + 64ULL + wAl * 4ULL + 64ULL +
                                 256ULL + (data->hasBias ? 256ULL : 0ULL) + DwLimit::kUbReserveBytes;
        int64_t bestStripOh = 0;
        uint64_t bestScore = UINT64_MAX;
        const uint64_t totalOutC8 = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c) *
                                    static_cast<uint64_t>(g.oh) * static_cast<uint64_t>(g.ow);
        const uint64_t capS1C8 =
            std::max<uint64_t>(std::min<uint64_t>(16ULL, std::max<uint64_t>(8ULL, (totalOutC8 + 2047ULL) / 2048ULL)),
                               (cgTotal >= 16ULL ? cgTotal : 0ULL));
        const uint64_t capStrK5C8 = std::max<uint64_t>(
            cgTotal, std::min<uint64_t>(16ULL, std::max<uint64_t>(8ULL, (totalOutC8 + 2047ULL) / 2048ULL)));
        const bool smallS1K5MidC8 = smallS1C8 && (g.kh == 5) && (totalOutC8 > 8192ULL) && (totalOutC8 <= 32768ULL);
        uint64_t effCoresC8 =
            (smallS1C8 && ((g.kh == 3 && totalOutC8 <= 65536ULL) || (g.kh >= 5 && totalOutC8 <= 8192ULL)))
                ? std::min<uint64_t>(static_cast<uint64_t>(cores), capS1C8)
                : (smallS1K5MidC8 ? std::min<uint64_t>(static_cast<uint64_t>(cores), std::max<uint64_t>(16ULL, cgTotal))
                                  : ((stridedC8 && g.kh >= 5 && totalOutC8 <= 16384ULL)
                                         ? std::min<uint64_t>(static_cast<uint64_t>(cores), capStrK5C8)
                                         : static_cast<uint64_t>(cores)));
        if (smallS1C8 && g.kh <= 3 && cgTotal >= 16ULL && cgTotal <= static_cast<uint64_t>(cores) && g.oh <= 2 * g.kh &&
            effCoresC8 > cgTotal) {
            effCoresC8 = cgTotal;
        }
        for (int64_t numStrips = 1, next = 1; numStrips <= g.oh; numStrips = next) {
            const int64_t stripOh = 1 + (g.oh - 1) / numStrips;
            next = NextStripCount(g.oh, numStrips, stripOh);
            if (stripOh > 255)
                continue;
            const int64_t maxInRows = (stripOh - 1) * (*stride) + effK;
            const uint64_t rawChAl =
                ((static_cast<uint64_t>(maxInRows) * static_cast<uint64_t>(g.w) + 15ULL) / 16ULL) * 16ULL;
            const uint64_t outChAl =
                ((static_cast<uint64_t>(stripOh) * static_cast<uint64_t>(g.ow) + 15ULL) / 16ULL) * 16ULL;
            if (rawChAl / 16ULL > 255ULL || outChAl / 16ULL > 255ULL)
                continue;
            const uint64_t blkMaxAl = std::max(rawChAl, outChAl);
            const uint64_t ph = static_cast<uint64_t>(maxInRows);
            const uint64_t flatPix =
                flatS1C8
                    ? (static_cast<uint64_t>(stripOh - 1) * static_cast<uint64_t>(pw) + static_cast<uint64_t>(g.ow))
                    : outChAl;
            const uint64_t sumPixAl = ((flatPix + 15ULL) / 16ULL) * 16ULL;
            const uint64_t sumB = ((std::max<uint64_t>(sumPixAl * 32ULL, 1088ULL) + 31ULL) / 32ULL) * 32ULL;
            const uint64_t xPadBC8 = ph * static_cast<uint64_t>(pw) * 32ULL;
            const uint64_t req = fixedUb + 2ULL * 8ULL * rawChAl * 4ULL + 8ULL * blkMaxAl * 4ULL + xPadBC8 + sumB +
                                 2ULL * 8ULL * outChAl * 4ULL;
            if (req > ub || 256ULL + xPadBC8 > DwLimit::kVectorAddressBytes)
                continue;
            const uint64_t tasks = cgTotal * static_cast<uint64_t>(numStrips);
            const uint64_t waves = (tasks + effCoresC8 - 1ULL) / effCoresC8;
            const uint64_t fixedPenC8 = (flatS1C8 && g.kh >= 5) ? 160ULL : 64ULL;
            const uint64_t score =
                waves * (static_cast<uint64_t>(maxInRows) * static_cast<uint64_t>(g.w) +
                         static_cast<uint64_t>(stripOh) * static_cast<uint64_t>(g.ow) * 2ULL + fixedPenC8);
            if (score < bestScore) {
                bestScore = score;
                bestStripOh = stripOh;
            }
        }
        if (bestStripOh > 0) {
            const int64_t numStrips = (g.oh + bestStripOh - 1) / bestStripOh;
            // FP32 每个输出按 tap 顺序累加；紧凑权重由向量单元按块广播。
            data->layoutMode = DwLayout::kStridedC8;
            data->tileRows = bestStripOh;
            data->tileWidth = static_cast<int64_t>(ub);
            data->tilesPerRow = 1;
            data->taskCount = cgTotal * static_cast<uint64_t>(numStrips);
            const uint64_t rawBlk = std::min<uint64_t>(effCoresC8, data->taskCount);
            const uint64_t maxT = (data->taskCount + rawBlk - 1ULL) / rawBlk;
            const uint64_t optBlk = (data->taskCount + maxT - 1ULL) / maxT;
            workspace[0] = 0;
            context->SetBlockDim(static_cast<uint32_t>(optBlk));
            context->SetTilingKey(GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_S2_UNALIGNED_FLOAT));
            return true;
        }
    }
    return false;
}

// 按输出条带分工。相邻条带独立读取所需的重叠输入行。
static inline bool TryTilingPlanarStrips(Dw2dTilingCtx& ctx)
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
    if (g.kh == g.kw && (g.kh == 3 || g.kh == 5 || g.kh == 7) && *stride == 1 && *dilation == 1 && *pad == g.kh / 2 &&
        g.w % 16 == 0 && g.w >= 16 && g.w <= 256 && g.h >= 8 && g.n * g.c * g.h * g.w >= 4096) {
        const bool half = desc->GetDataType() == ge::DT_FLOAT16;
        const int64_t planes = g.n * g.c, groups = std::max<int64_t>(1, (cores + planes - 1) / planes);
        int64_t rows = std::min<int64_t>((g.h + groups - 1) / groups, 64);
        const int64_t bytes = half ? 2 : 4;
        while (rows > 0 &&
               static_cast<uint64_t>(g.kw * (rows + g.kh - 1) * g.w * bytes + rows * g.w * (half ? 6 : 4) + 16384) > ub)
            --rows;
        if (rows > 0) {
            data->layoutMode = DwLayout::kPlanarStrip;
            data->tileRows = rows;
            data->tileWidth = rows * g.w;
            data->tilesPerRow = 1;
            data->taskCount = planes * ((g.h + rows - 1) / rows);
            workspace[0] = 0;
            context->SetBlockDim(static_cast<uint32_t>(std::min(cores, data->taskCount)));
            context->SetTilingKey(half ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_NCHW_HALF_K3_ALT)
                                       : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_NCHW_K3_WB_FIRST));
            return true;
        }
    }
    return false;
}

static inline bool TryTilingEarlyVecFastPaths(Dw2dTilingCtx& ctx)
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
    const bool tinyWillTake = ctx.tinyWillTake;
    // 水平卷积按行转置，连续访问各卷积列。
    {
        const bool halfT = (desc->GetDataType() == ge::DT_FLOAT16);
        const int64_t R = halfT ? 16 : 8;
        const uint64_t eb = halfT ? 2ULL : 4ULL;
        if (data->layoutMode == DwLayout::kDefault && g.kh == 1 && g.kw >= 3 && g.kw <= 31 && *stride == 1 &&
            *dilation >= 1 && *dilation <= 4 && *pad >= 0 && *pad <= 15 && g.h >= 2 && g.w >= 16 && g.w <= 512 &&
            g.ow >= 16 && g.ow <= 512 && g.n * g.c * g.oh * g.ow >= 4096) {
            const uint64_t inWAl = static_cast<uint64_t>(((g.w + 2 * (*pad) + 15) / 16) * 16);
            const uint64_t owAl = static_cast<uint64_t>(((g.ow + 15) / 16) * 16);
            const uint64_t req = 2ULL * static_cast<uint64_t>(R) * inWAl * eb +
                                 static_cast<uint64_t>(R) * owAl * (4ULL + (halfT ? 4ULL : 4ULL)) + 512ULL +
                                 DwLimit::kUbReserveBytes;
            if (req <= ub) {
                const uint64_t numRb = static_cast<uint64_t>((g.oh + R - 1) / R);
                const uint64_t tasks = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c) * numRb;
                data->layoutMode = DwLayout::kAxisTranspose;
                data->layoutWidth = static_cast<int64_t>(inWAl);
                data->layoutHeight = R;
                data->tileRows = R;
                data->tileWidth = static_cast<int64_t>(owAl);
                data->tilesPerRow = 1;
                data->taskCount = tasks;
                workspace[0] = 0;
                context->SetBlockDim(static_cast<uint32_t>(std::min<uint64_t>(static_cast<uint64_t>(cores), tasks)));
                context->SetTilingKey(halfT ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_AXIS_HALF)
                                            : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_AXIS_FLOAT));
                return true;
            }
        }
    }
    // 单波即可覆盖全部平面时，每核独占一张小图。
    if (data->layoutMode == DwLayout::kDefault &&
        (desc->GetDataType() == ge::DT_FLOAT16 || desc->GetDataType() == ge::DT_FLOAT) && g.kh == 3 && g.kw == 3 &&
        *stride == 1 && *dilation == 1 && *pad == 1 &&
        ((g.w == 8 && (desc->GetDataType() == ge::DT_FLOAT || (g.h % 2) == 0)) || g.w == 16) && g.h >= 2 &&
        g.h * g.w <= 256 && ub >= 64ULL * 1024ULL) {
        const bool halfM = (desc->GetDataType() == ge::DT_FLOAT16);
        const uint64_t totalPlanes = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c);
        if (totalPlanes >= 1ULL && totalPlanes <= 8ULL && totalPlanes <= static_cast<uint64_t>(cores)) {
            data->layoutMode = DwLayout::kMicroK3;
            data->layoutWidth = g.w;
            data->layoutHeight = 1;
            data->taskCount = totalPlanes;
            workspace[0] = 0;
            context->SetBlockDim(static_cast<uint32_t>(totalPlanes));
            context->SetTilingKey(halfM ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SMALL_MAP_HALF)
                                        : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SMALL_MAP_FLOAT));
            return true;
        }
    }
    // 偶数行合成一个完整的 FP16 搬运块。
    if (data->layoutMode == DwLayout::kDefault && desc->GetDataType() == ge::DT_FLOAT16 && g.kh == 3 && g.kw == 3 &&
        *stride == 1 && *dilation == 1 && *pad == 1 && g.w == 8 && g.h >= 2 && (g.h % 2) == 0 && g.h * 8 <= 256 &&
        ub >= 120ULL * 1024ULL) {
        const uint64_t totalPlanes = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c);
        if (totalPlanes >= 4ULL && totalPlanes <= 8ULL && totalPlanes <= static_cast<uint64_t>(cores)) {
            data->layoutMode = DwLayout::kBurstK3;
            data->layoutWidth = g.w;
            data->layoutHeight = 1;
            data->taskCount = totalPlanes;
            workspace[0] = 0;
            context->SetBlockDim(static_cast<uint32_t>(totalPlanes));
            context->SetTilingKey(GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SMALL_MAP_HALF));
            return true;
        }
        const uint64_t hw = static_cast<uint64_t>(g.h * 8);
        const uint64_t minBlk = (totalPlanes + 15ULL) / 16ULL;
        const uint64_t maxCrossBlk = totalPlanes / 2ULL;
        const uint64_t wantCross =
            (totalPlanes <= 32ULL) ? std::min<uint64_t>(8ULL, maxCrossBlk) : std::max<uint64_t>(4ULL, minBlk);
        const uint64_t chosenBlk = std::min<uint64_t>({static_cast<uint64_t>(cores), maxCrossBlk, wantCross});
        const uint64_t perCore = (totalPlanes + chosenBlk - 1ULL) / std::max<uint64_t>(1ULL, chosenBlk);
        const bool contigOk =
            (g.n == 1) || (perCore <= static_cast<uint64_t>(g.c) && (static_cast<uint64_t>(g.c) % perCore) == 0ULL &&
                           (totalPlanes % chosenBlk) == 0ULL);
        if (totalPlanes > 8ULL && perCore >= 2ULL && perCore <= 16ULL && perCore * hw <= 2048ULL && contigOk) {
            data->layoutMode = DwLayout::kBurstK3;
            data->layoutWidth = g.w;
            data->layoutHeight = static_cast<int64_t>(perCore);
            data->taskCount = totalPlanes;
            workspace[0] = 0;
            context->SetBlockDim(static_cast<uint32_t>(chosenBlk));
            context->SetTilingKey(GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SMALL_MAP_HALF));
            return true;
        }
    }
    // 平面末尾对齐时可以直接将一组通道转置成向量。
    if (data->layoutMode == DwLayout::kDefault && desc->GetDataType() == ge::DT_FLOAT16 && g.kh == 3 && g.kw == 3 &&
        *stride == 1 && *dilation == 1 && *pad == 1 && g.h >= 2 && g.w >= 2 && g.h <= 16 && g.w < 16 &&
        ((g.h * g.w) % 16) == 0 && (g.c % 16) == 0 && ub >= 128ULL * 1024ULL) {
        const uint64_t tasks = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c / 16);
        if (tasks >= 4ULL && tasks <= 8ULL) {
            data->layoutMode = DwLayout::kTinyChannel;
            data->layoutWidth = g.w;
            data->layoutHeight = g.h;
            data->taskCount = tasks;
            workspace[0] = 0;
            context->SetBlockDim(static_cast<uint32_t>(tasks));
            context->SetTilingKey(GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_TINY_FAST_HALF));
            return true;
        }
    }
    // 对齐行、半块偏移行与跨批次的向量处理。
    if (data->layoutMode == DwLayout::kDefault &&
        (desc->GetDataType() == ge::DT_FLOAT16 || desc->GetDataType() == ge::DT_FLOAT) && *stride == 1 &&
        *dilation == 1 && g.kh == g.kw && (g.kh == 3 || g.kh == 5) && *pad == (g.kh / 2) && ub >= 128ULL * 1024ULL) {
        const bool halfL0 = (desc->GetDataType() == ge::DT_FLOAT16);
        const uint64_t ebL0 = halfL0 ? 2ULL : 4ULL;
        const int64_t blkL0 = halfL0 ? 16 : 8;
        const uint64_t hwL0 = static_cast<uint64_t>(g.h) * static_cast<uint64_t>(g.w);
        const uint64_t totalPL0 = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c);
        const uint64_t totalMacsL0 = totalPL0 * hwL0 * static_cast<uint64_t>(g.kh * g.kw);
        // 跨批次合并 FP32 行，使同一通道复用权重。
        if (!halfL0 && g.kh == 3 && g.n >= 4 && g.h >= 8 && g.w >= 16 && g.w <= 48 && (g.w % 8) == 0 &&
            totalPL0 >= 160ULL && totalPL0 * hwL0 * 4ULL < 2ULL * 1024ULL * 1024ULL) {
            const int64_t bStr = (g.h + 1) * g.w;
            int64_t bestBc = 0;
            for (int64_t candBc = std::min<int64_t>(g.n, 4); candBc >= 2; --candBc) {
                if ((g.n % candBc) != 0)
                    continue;
                const uint64_t bgCnt = static_cast<uint64_t>(g.n / candBc);
                const uint64_t tasks = static_cast<uint64_t>(g.c) * bgCnt;
                if (tasks < static_cast<uint64_t>(cores) && totalPL0 >= static_cast<uint64_t>(cores))
                    continue;
                const uint64_t totE = static_cast<uint64_t>(candBc * bStr);
                const uint64_t bufAl =
                    ((static_cast<uint64_t>(g.w) + totE + static_cast<uint64_t>(g.w) + 63ULL) / 64ULL) * 64ULL;
                const uint64_t totAl = ((totE + 63ULL) / 64ULL) * 64ULL;
                const uint64_t patU64 = (((totE + 16ULL) + 63ULL) / 64ULL + 3ULL) & ~3ULL;
                const uint64_t dupB = 256ULL + 2ULL * bufAl * 4ULL;
                const uint64_t blkU = std::min<uint64_t>(static_cast<uint64_t>(cores), tasks);
                const uint64_t maxT = (tasks + blkU - 1ULL) / blkU;
                const uint64_t myC = (maxT + bgCnt - 1ULL) / bgCnt + 1ULL;
                const uint64_t wbB = (((myC * 9ULL + 7ULL) / 8ULL) * 8ULL + 8ULL) * 4ULL +
                                     (data->hasBias ? ((((myC + 7ULL) / 8ULL) * 8ULL + 8ULL) * 4ULL) : 32ULL);
                const uint64_t totUb = dupB + 2ULL * patU64 * 8ULL + 2ULL * bufAl * 4ULL + 4ULL * totAl * 4ULL + wbB +
                                       DwLimit::kUbReserveBytes;
                if (dupB <= DwLimit::kDupBudgetBytes && totUb <= ub) {
                    bestBc = candBc;
                    break;
                }
            }
            if (bestBc >= 2) {
                const uint64_t bgCnt = static_cast<uint64_t>(g.n / bestBc);
                const uint64_t tasks = static_cast<uint64_t>(g.c) * bgCnt;
                const uint64_t blkU = std::min<uint64_t>(static_cast<uint64_t>(cores), tasks);
                data->layoutMode = DwLayout::kBatchAxpy;
                data->tileRows = bestBc;
                data->layoutHeight = static_cast<int64_t>(bgCnt);
                data->taskCount = static_cast<int64_t>(tasks);
                workspace[0] = 0;
                context->SetBlockDim(static_cast<uint32_t>(blkU));
                context->SetTilingKey(GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SMALL_MAP_FLOAT));
                return true;
            }
        }
        // 行宽余四个元素时，交替选择两个相差四个元素的视图。
        const bool wantL0W4 =
            (g.w >= 12 && g.w <= 32 && (g.w % 8) == 4 && (g.h % 2) == 0 && g.h >= g.kh &&
             (hwL0 % static_cast<uint64_t>(blkL0)) == 0ULL && totalPL0 >= 64ULL) &&
            ((!halfL0 && (g.kh == 3 || g.kh == 5) && totalMacsL0 <= DwPolicy::kVectorCeilingMacs) ||
             (halfL0 && g.kh == 3 && g.n == 1 && totalPL0 >= 128ULL && totalMacsL0 <= DwPolicy::kMediumFilterMacs));
        if (wantL0W4) {
            const uint64_t padBase = (g.kh == 3) ? static_cast<uint64_t>(g.w + 4) : static_cast<uint64_t>(2 * g.w);
            const uint64_t zBotLen = padBase + 16ULL;
            const uint64_t bufAl = ((padBase + hwL0 + zBotLen + 64ULL + 63ULL) / 64ULL) * 64ULL;
            const uint64_t hwAl64 = ((hwL0 + 63ULL) / 64ULL) * 64ULL;
            const uint64_t sh4Len = hwL0 + 3ULL * static_cast<uint64_t>(g.w) + 16ULL;
            const uint64_t sh4Al = ((sh4Len + 63ULL) / 64ULL) * 64ULL;
            const uint64_t patU64 = (((sh4Len + 16ULL) + 63ULL) / 64ULL + 3ULL) & ~3ULL;
            const uint64_t nSh = (g.kh == 5) ? 4ULL : 2ULL;
            const uint64_t nSh4 = (g.kh == 5) ? 5ULL : 3ULL;
            const uint64_t nPat = (g.kh == 5) ? 5ULL : 3ULL;
            const uint64_t dupB = 256ULL + nSh * bufAl * 4ULL;
            const uint64_t capBlk = (totalPL0 * hwL0 <= 65536ULL)
                                        ? std::min<uint64_t>(32ULL, static_cast<uint64_t>(cores))
                                        : static_cast<uint64_t>(cores);
            const uint64_t blkU = std::min<uint64_t>(capBlk, totalPL0);
            const uint64_t myP = (totalPL0 + blkU - 1ULL) / blkU;
            const uint64_t wbCnt = (g.n == 1) ? myP : static_cast<uint64_t>(g.c);
            const uint64_t tapsU = static_cast<uint64_t>(g.kh * g.kw);
            const uint64_t wbB =
                (((wbCnt * tapsU + static_cast<uint64_t>(blkL0) - 1ULL) / static_cast<uint64_t>(blkL0)) *
                     static_cast<uint64_t>(blkL0) +
                 static_cast<uint64_t>(blkL0)) *
                    ebL0 +
                (data->hasBias ? ((((wbCnt + 7ULL) / 8ULL) * 8ULL + 8ULL) * 4ULL) : 32ULL);
            const uint64_t xSumB = halfL0 ? (4ULL * hwAl64 * 2ULL + bufAl * 4ULL + 3ULL * hwAl64 * 4ULL)
                                          : (2ULL * bufAl * 4ULL + 4ULL * hwAl64 * 4ULL);
            const uint64_t totUb =
                dupB + nPat * patU64 * 8ULL + xSumB + nSh4 * sh4Al * 4ULL + wbB + DwLimit::kUbReserveBytes;
            if (dupB <= DwLimit::kDupBudgetBytes && totUb <= ub && (g.n == 1 || g.c <= 1024)) {
                data->layoutMode = DwLayout::kShiftedAxpy;
                data->taskCount = static_cast<int64_t>(totalPL0);
                workspace[0] = 0;
                context->SetBlockDim(static_cast<uint32_t>(blkU));
                context->SetTilingKey(halfL0 ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SMALL_MAP_HALF)
                                             : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SMALL_MAP_FLOAT));
                return true;
            }
        }
        // 整块行直接使用对齐视图。
        const bool yieldRf2L0 = halfL0 && (g.w >= 40 && (g.w % 16) == 8 && g.h >= 16 && (g.h % 2) == 0 &&
                                           g.h * g.w <= DwLimit::kMaxField16 && g.c >= 16 && totalPL0 >= 64ULL &&
                                           totalMacsL0 >= DwPolicy::kFoldTwoMacs);
        const bool yieldLm34F32 =
            (!halfL0) && (g.kh == 3) && (g.w <= 64) && (g.c <= 256) && (hwL0 <= 1024ULL) && (totalPL0 <= 160ULL);
        const bool wantL0W8 =
            (g.w >= 16 && g.w <= 128 && (g.w % 8) == 0 && g.h >= g.kh &&
             (hwL0 % static_cast<uint64_t>(blkL0)) == 0ULL && totalPL0 >= 32ULL && !yieldRf2L0 && !yieldLm34F32) &&
            ((halfL0 && g.kh == 3 && (g.w % 16) == 8 && totalPL0 >= 64ULL && totalMacsL0 < DwPolicy::kFoldTwoMacs) ||
             (!halfL0 && g.kh == 5 && totalMacsL0 < DwPolicy::kBatchFilterMacs &&
              !(g.n >= 2 && totalMacsL0 >= DwPolicy::kMediumFilterMacs)) ||
             (!halfL0 && g.kh == 3 && g.w >= 24 && (g.n == 1 || totalPL0 <= 256ULL) &&
              totalPL0 * hwL0 * 4ULL < 2ULL * 1024ULL * 1024ULL));
        if (wantL0W8) {
            const uint64_t padRowE = static_cast<uint64_t>((g.kh / 2) * g.w);
            const uint64_t bufAl = ((hwL0 + 2ULL * padRowE + 63ULL) / 64ULL) * 64ULL;
            const uint64_t hwAl64 = ((hwL0 + 63ULL) / 64ULL) * 64ULL;
            const uint64_t patU64 = (((hwL0 + 16ULL) + 63ULL) / 64ULL + 3ULL) & ~3ULL;
            const uint64_t nSh = (g.kh == 5) ? 4ULL : 2ULL;
            const uint64_t dupB = 256ULL + nSh * bufAl * 4ULL;
            const uint64_t blkU = std::min<uint64_t>(static_cast<uint64_t>(cores), totalPL0);
            const uint64_t myP = (totalPL0 + blkU - 1ULL) / blkU;
            const uint64_t wbCnt = (g.n == 1) ? myP : static_cast<uint64_t>(g.c);
            const uint64_t tapsU = static_cast<uint64_t>(g.kh * g.kw);
            const uint64_t wbB =
                (((wbCnt * tapsU + static_cast<uint64_t>(blkL0) - 1ULL) / static_cast<uint64_t>(blkL0)) *
                     static_cast<uint64_t>(blkL0) +
                 static_cast<uint64_t>(blkL0)) *
                    ebL0 +
                (data->hasBias ? ((((wbCnt + 7ULL) / 8ULL) * 8ULL + 8ULL) * 4ULL) : 32ULL);
            const uint64_t xSumB = halfL0 ? (4ULL * hwAl64 * 2ULL + bufAl * 4ULL + 3ULL * hwAl64 * 4ULL)
                                          : (2ULL * bufAl * 4ULL + 4ULL * hwAl64 * 4ULL);
            const uint64_t totUb = dupB + nSh * patU64 * 8ULL + xSumB + wbB + DwLimit::kUbReserveBytes;
            if (dupB <= DwLimit::kDupBudgetBytes && totUb <= ub && (g.n == 1 || g.c <= 1024)) {
                data->layoutMode = DwLayout::kAlignedAxpy;
                data->taskCount = static_cast<int64_t>(totalPL0);
                workspace[0] = 0;
                context->SetBlockDim(static_cast<uint32_t>(blkU));
                context->SetTilingKey(halfL0 ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SMALL_MAP_HALF)
                                             : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SMALL_MAP_FLOAT));
                return true;
            }
        }
    }
    if (data->layoutMode == DwLayout::kDefault && (desc->GetDataType() == ge::DT_FLOAT16) && *stride == 1 &&
        *dilation == 1 && g.kh == 3 && g.kw == 3 && (*pad == 0 || *pad == 1) && g.w >= 18 && (g.w % 2) == 0 &&
        (g.w % 16) != 0 && g.h >= 3 && g.oh >= 1 && g.ow >= 1 && ub >= 128ULL * 1024ULL) {
        const int64_t wAl = ((g.w + 15) / 16) * 16;
        const uint64_t totalPlanesU = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c);
        const uint64_t totalOutU = totalPlanesU * static_cast<uint64_t>(g.oh) * static_cast<uint64_t>(g.ow);
        const uint64_t totalMacsU = totalOutU * 9ULL;
        const int64_t rfHf28 = g.h / 4;
        const int64_t rfOhPad28 = ((rfHf28 + 15) / 16) * 16;
        const int64_t rfHf2 = g.h / 2;
        const int64_t rfOhPad2 = ((rfHf2 + 15) / 16) * 16;
        const int64_t rfWC1_2 = 2 * ((g.w - 8) / 16) + 1;
        const bool yieldRowFold2K3 =
            (*pad == 1) && (totalPlanesU >= 64ULL) &&
            ((g.w >= 40 && (g.w % 16) == 8 && (rfWC1_2 % 3) != 0 && g.h >= 16 && (g.h % 2) == 0 &&
              g.h * g.w <= DwLimit::kMaxField16 && g.c >= 16 && totalMacsU >= DwPolicy::kFoldTwoMacs &&
              (rfOhPad2 - rfHf2) <= 15) ||
             (g.w == 28 && g.h >= 16 && (g.h % 4) == 0 && g.h * g.w <= DwLimit::kMaxField16 && g.c >= 16 && g.n >= 4 &&
              totalMacsU >= DwPolicy::kDownsampleMacs && (rfOhPad28 - rfHf28 + 1) <= 15));
        const uint64_t inPlanePad = static_cast<uint64_t>(g.h * wAl);
        const uint64_t outPlanePad = static_cast<uint64_t>(g.oh * wAl);
        const uint64_t maxSlotE = 7168ULL;
        if (!yieldRowFold2K3 && totalPlanesU >= 64ULL && static_cast<uint64_t>(g.h * g.w) >= 512ULL &&
            totalOutU >= 131072ULL && totalOutU <= 1048576ULL && inPlanePad <= maxSlotE &&
            ((g.n == 1) || (g.c <= 1024))) {
            const uint64_t effCoresU = (totalOutU <= 65536ULL) ? std::min<uint64_t>(static_cast<uint64_t>(cores), 16ULL)
                                                               : static_cast<uint64_t>(cores);
            const uint64_t optBlkU = std::min<uint64_t>(effCoresU, totalPlanesU);
            const uint64_t perCoreMax = (totalPlanesU + optBlkU - 1ULL) / optBlkU;
            uint64_t maxChunkP = std::min<uint64_t>({8ULL, perCoreMax, maxSlotE / inPlanePad});
            const uint64_t wbChWorst = (g.n == 1) ? perCoreMax : static_cast<uint64_t>(g.c);
            const uint64_t wUbB = (((wbChWorst * 9ULL + 15ULL) / 16ULL) * 16ULL + 16ULL) * 2ULL;
            const uint64_t bUbB = data->hasBias ? ((((wbChWorst + 7ULL) / 8ULL) * 8ULL + 16ULL) * 4ULL) : 0ULL;
            const uint64_t inHWU = static_cast<uint64_t>(g.h * g.w);
            const uint64_t outHWU = static_cast<uint64_t>(g.oh * g.ow);
            while (maxChunkP >= 1ULL) {
                const uint64_t inSlotE = maxChunkP * inPlanePad;
                const uint64_t outSlotE = maxChunkP * outPlanePad;
                const uint64_t inAllocE = ((inSlotE + 32ULL + 15ULL) / 16ULL) * 16ULL;
                const uint64_t idxAlloc = (((inSlotE >> 1) + 63ULL) / 64ULL) * 64ULL;
                const uint64_t patB = (((inSlotE + 16ULL + 255ULL) / 256ULL) * 32ULL) + 64ULL;
                const uint64_t patOutB = (((outSlotE + 255ULL) / 256ULL) * 32ULL) + 64ULL;
                const uint64_t inRawAl = ((maxChunkP * inHWU + 15ULL) / 16ULL) * 16ULL + 16ULL;
                const uint64_t outRawAl = ((maxChunkP * outHWU + 15ULL) / 16ULL) * 16ULL + 16ULL;
                const uint64_t lowB =
                    maxChunkP * 256ULL + inAllocE * 2ULL + idxAlloc * 4ULL + 2ULL * patB + patOutB + 512ULL;
                const uint64_t highB = 2ULL * inRawAl * 2ULL + 2ULL * inSlotE * 2ULL + outSlotE * 4ULL +
                                       2ULL * outRawAl * 2ULL + wUbB + bUbB + 8192ULL;
                if (lowB <= DwLimit::kLowUbBudgetBytes && (lowB + highB) <= ub)
                    break;
                --maxChunkP;
            }
            if (maxChunkP >= 1ULL) {
                data->layoutMode = DwLayout::kUnalignedShift;
                data->layoutWidth = wAl;
                data->layoutHeight = static_cast<int64_t>(maxChunkP);
                data->taskCount = totalPlanesU;
                workspace[0] = 0;
                context->SetBlockDim(static_cast<uint32_t>(optBlkU));
                context->SetTilingKey(GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_NCHW_HALF_K3_ALT));
                return true;
            }
        }
    }
    // Early C16 TransDataTo5HD + MulAddDst dispatch for FP16 K=3 S=1 (unaligned-W or dilation>=2 small-mid!)
    if (data->layoutMode == DwLayout::kDefault && *stride == 1 && g.kh == 3 && g.kw == 3) {
        const bool halfT = (desc->GetDataType() == ge::DT_FLOAT16);
        const uint64_t totalOut = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c) *
                                  static_cast<uint64_t>(g.oh) * static_cast<uint64_t>(g.ow);
        const uint64_t totalPlanesE = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c);
        // 多批次可按通道合并。满足折行约束时优先保留 Cube 选项。
        const bool yieldToRowFold2Early =
            halfT && (*dilation == 1 && *pad == 1 && g.h >= 16 && g.h * g.w <= DwLimit::kMaxField16 && g.c >= 16 &&
                      totalPlanesE >= 64ULL &&
                      ((g.w >= 40 && (g.w % 16) == 8 && (g.h % 2) == 0 && totalOut * 9ULL >= DwPolicy::kFoldTwoMacs) ||
                       (g.w == 28 && (g.h % 4) == 0 && g.n >= 4 && totalOut * 9ULL >= DwPolicy::kDownsampleMacs)));
        const bool yieldToChBatch =
            (*dilation == 1 && *pad == 1 && (g.w % 2) == 0 && g.w >= 10 && g.w <= 62 && g.n >= 2 &&
             totalPlanesE >= 256ULL && g.h * ((g.w + 15) / 16) * 16 <= 4224 && ub >= 172ULL * 1024ULL);
        const bool earlyUnal = (*dilation == 1) && (g.w % 16) != 0 && g.h * g.w <= 4096 && !yieldToChBatch &&
                               !yieldToRowFold2Early && ((g.w <= 28) || (g.w <= 62 && totalOut <= 1048576ULL));
        const bool earlyDil = (*dilation >= 2 && *dilation <= 4) && g.h * g.w <= 4096 && g.oh * g.ow <= 4096 &&
                              g.n * (g.c / 16) >= 1 && (g.c % 16) == 0;
        if (halfT && (earlyUnal || earlyDil) && TryTilingC16StridedHalf(ctx, false))
            return true;
    }
    // Zero-TPipe core-scaled 1D-single-burst aligned-W small/mid K=3 S=1 P=1 (crushes E04/E06/B01/B02!)
    {
        const bool halfT = (desc->GetDataType() == ge::DT_FLOAT16);
        const int64_t blk = halfT ? 16 : 8;
        const int64_t hw = g.h * g.w;
        const uint64_t totalPlanes = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c);
        const uint64_t totalElems = totalPlanes * static_cast<uint64_t>(hw);
        const uint64_t targetPerCore = halfT ? 2048ULL : 1024ULL;
        // 从候选核数向下找整除分配，避免引入空闲核。
        const uint64_t maxElemsCap = halfT ? 8192ULL : 4096ULL;
        const uint64_t maxPlanesByCap =
            std::max<uint64_t>(1ULL, maxElemsCap / std::max<uint64_t>(1ULL, static_cast<uint64_t>(hw)));
        const uint64_t minBlkByCap = (totalPlanes + maxPlanesByCap - 1ULL) / maxPlanesByCap;
        const uint64_t minBlkTiny = (halfT ? (totalPlanes < 8ULL) : (totalPlanes <= 8ULL))
                                        ? totalPlanes
                                        : ((totalElems <= (halfT ? 4096ULL : 2048ULL)) ? 4ULL : 8ULL);
        const uint64_t minBlkPlanes = std::min<uint64_t>(16ULL, (totalPlanes + 15ULL) / 16ULL);
        const uint64_t rawWant = std::max<uint64_t>(
            {minBlkTiny, minBlkPlanes, minBlkByCap, (totalElems + targetPerCore - 1ULL) / targetPerCore});
        const uint64_t capOver16 = (totalElems <= 65536ULL) ? std::min<uint64_t>(static_cast<uint64_t>(cores),
                                                                                 std::max<uint64_t>(16ULL, minBlkByCap))
                                                            : static_cast<uint64_t>(cores);
        uint64_t chosenBlocks = std::min<uint64_t>({capOver16, totalPlanes, rawWant});
        if (g.n >= 2 && totalElems > (halfT ? 8192ULL : 4096ULL)) {
            const uint64_t minKeep = std::max<uint64_t>({8ULL, minBlkByCap, (chosenBlocks + 1ULL) / 2ULL});
            for (uint64_t cand = chosenBlocks; cand >= minKeep; --cand) {
                if ((totalPlanes % cand) != 0ULL)
                    continue;
                const uint64_t pc = totalPlanes / cand;
                if (pc <= static_cast<uint64_t>(g.c) && (static_cast<uint64_t>(g.c) % pc) == 0ULL) {
                    chosenBlocks = cand;
                    break;
                }
            }
        }
        const int64_t perCoreMax =
            static_cast<int64_t>((totalPlanes + chosenBlocks - 1ULL) / std::max<uint64_t>(1ULL, chosenBlocks));
        const bool wbBulkOk = (g.c <= 256) || (g.n == 1 && perCoreMax <= 256);
        const uint64_t extraAccB = (hw <= 1024) ? (static_cast<uint64_t>(hw) * 8ULL) : 64ULL;
        const bool padOk34 = (*pad == 1 && g.h >= 2) || (*pad == 0 && g.h >= 3 && g.oh >= 1 && g.ow >= 1);
        if (data->layoutMode == DwLayout::kDefault && g.kh == 3 && g.kw == 3 && *stride == 1 && *dilation == 1 &&
            padOk34 && g.w >= blk && (g.w % blk) == 0 && g.w <= (halfT ? 128 : 64) && totalPlanes >= 1ULL &&
            static_cast<uint64_t>(perCoreMax) * static_cast<uint64_t>(hw) <= maxElemsCap && perCoreMax * g.h <= 2040 &&
            wbBulkOk && extraAccB + (halfT ? 120ULL : 92ULL) * 1024ULL <= ub) {
            data->layoutMode = DwLayout::kBurstK3;
            data->layoutWidth = g.w;
            data->layoutHeight = perCoreMax;
            data->tileWidth = static_cast<int64_t>(ub);
            data->taskCount = totalPlanes;
            workspace[0] = 0;
            context->SetBlockDim(static_cast<uint32_t>(chosenBlocks));
            context->SetTilingKey(halfT ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SMALL_MAP_HALF)
                                        : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SMALL_MAP_FLOAT));
            return true;
        }
    }
    // 按条带搬运对齐行，交替使用两个输入槽。
    {
        const bool halfT = (desc->GetDataType() == ge::DT_FLOAT16);
        const int64_t blk = halfT ? 16 : 8;
        const int64_t maxW = halfT ? 256 : 128;
        const int64_t slotOut = halfT ? 3072 : 2048;
        const int64_t slotIn = halfT ? 3584 : 2304;
        const uint64_t totalPlanes = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c);
        const uint64_t totalMacsK3 = totalPlanes * static_cast<uint64_t>(g.oh * g.ow) * 9ULL;
        const uint64_t inBytes = totalPlanes * static_cast<uint64_t>(g.h * g.w) * (halfT ? 2ULL : 4ULL);
        // 宽行横跨多个 256 B 向量且末段不完整时，连续条带可避开 Cube 的分形重排。
        bool streamRows = false;
        if (!halfT && g.kh == 3 && g.kw == 3 && *stride == 1 && *dilation == 1 && *pad == 1 && g.w % 16 == 0 &&
            g.w <= maxW) {
            uint64_t l2Bytes = 0;
            hardware.GetCoreMemSize(platform_ascendc::CoreMemType::L2, l2Bytes);
            constexpr uint64_t vectorBytes = 64U * sizeof(float);
            const uint64_t rowBytes = static_cast<uint64_t>(g.w) * sizeof(float);
            const bool partialWideVector = rowBytes > vectorBytes && rowBytes % vectorBytes != 0;
            streamRows = l2Bytes != 0 &&
                         ((partialWideVector && inBytes > l2Bytes / 4) || (g.w % 32 != 0 && inBytes > l2Bytes / 2));
        }
        const bool yieldFp32K3Cube = (!halfT) && (*pad == 1) && (g.w >= 32) && (g.w <= 256) && ((g.w % 8) == 0) &&
                                     !(g.n == 1 && g.w >= 256) && (totalPlanes >= 64ULL) &&
                                     (inBytes >= 1ULL * 1024ULL * 1024ULL);
        const bool sizeOk =
            halfT ? ((*pad == 0 && totalMacsK3 <= DwPolicy::kMediumFilterMacs) ||
                     (*pad == 1 && g.h * g.w > 4096 && totalPlanes <= 64ULL && totalMacsK3 <= DwPolicy::kWideK3Macs))
                  : ((!yieldFp32K3Cube) &&
                     (streamRows || (*pad == 0 && inBytes < 32ULL * 1024ULL * 1024ULL) ||
                      (*pad == 1 && g.h * g.w > 4096 && totalPlanes <= 64ULL && inBytes < 32ULL * 1024ULL * 1024ULL)));
        if (data->layoutMode == DwLayout::kDefault && sizeOk && g.kh == 3 && g.kw == 3 && *stride == 1 &&
            *dilation == 1 && (*pad == 0 || *pad == 1) && g.h >= 3 && g.oh >= 1 && g.w >= blk && (g.w % blk) == 0 &&
            g.w <= maxW && totalPlanes >= 1ULL && ub >= 120ULL * 1024ULL) {
            const int64_t maxStripOh = std::min({g.oh, int64_t(255), slotOut / g.w, (slotIn / g.w) - 2});
            if (maxStripOh >= 1) {
                const int64_t minStrips = (g.oh + maxStripOh - 1) / maxStripOh;
                // 小张量限制并发，减少对共享缓存的争用。
                const uint64_t totalOutStrip = totalPlanes * static_cast<uint64_t>(g.oh * g.ow);
                const uint64_t targetStripCore = halfT ? 2048ULL : 1024ULL;
                const uint64_t effCoresStrip =
                    (totalOutStrip <= (halfT ? 65536ULL : 32768ULL))
                        ? std::min<uint64_t>(
                              static_cast<uint64_t>(cores),
                              std::max<uint64_t>(4ULL, (totalOutStrip + targetStripCore - 1ULL) / targetStripCore))
                        : static_cast<uint64_t>(cores);
                int64_t bestStripOh = 0;
                uint64_t bestScore = UINT64_MAX;
                for (int64_t ns = minStrips; ns <= std::min<int64_t>(g.oh, 32); ++ns) {
                    const int64_t stOh = (g.oh + ns - 1) / ns;
                    if (stOh > maxStripOh)
                        continue;
                    const uint64_t tasks = totalPlanes * static_cast<uint64_t>(ns);
                    const uint64_t waves = (tasks + effCoresStrip - 1ULL) / effCoresStrip;
                    const uint64_t score = waves * static_cast<uint64_t>(stOh + 4);
                    if (score < bestScore) {
                        bestScore = score;
                        bestStripOh = stOh;
                    }
                }
                if (bestStripOh >= 1) {
                    const int64_t numStrips = (g.oh + bestStripOh - 1) / bestStripOh;
                    const uint64_t tasks = totalPlanes * static_cast<uint64_t>(numStrips);
                    const uint64_t chosenBlocks = std::min<uint64_t>(effCoresStrip, tasks);
                    const uint64_t maxTasksCore = (tasks + chosenBlocks - 1ULL) / chosenBlocks;
                    const uint64_t maxPlaneSpan =
                        (maxTasksCore + static_cast<uint64_t>(numStrips) - 1ULL) / static_cast<uint64_t>(numStrips) +
                        1ULL;
                    if ((g.c <= 512) || (g.n == 1 && maxPlaneSpan <= 512ULL)) {
                        data->streamCubeInput = streamRows;
                        data->layoutMode = DwLayout::kStripK3;
                        data->tileRows = bestStripOh;
                        data->layoutWidth = g.w;
                        data->layoutHeight = numStrips;
                        data->taskCount = static_cast<int64_t>(tasks);
                        workspace[0] = 0;
                        context->SetBlockDim(static_cast<uint32_t>(chosenBlocks));
                        context->SetTilingKey(halfT ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SMALL_MAP_HALF)
                                                    : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SMALL_MAP_FLOAT));
                        return true;
                    }
                }
            }
        }
    }
    // 连续 FP32 行使用双缓冲流式读取。
    {
        const bool halfT = (desc->GetDataType() == ge::DT_FLOAT16);
        const int64_t blk = halfT ? 16 : 8;
        const int64_t hw = g.h * g.w;
        const int64_t slotCap = halfT ? 4096 : 2048;
        const uint64_t totalPlanes = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c);
        const uint64_t totalElems = totalPlanes * static_cast<uint64_t>(hw);
        const uint64_t targetPerCore = halfT ? 4096ULL : 2048ULL;
        const uint64_t wantBlocks = std::max<uint64_t>(8ULL, (totalElems + targetPerCore - 1ULL) / targetPerCore);
        const uint64_t chosenBlocks = std::min<uint64_t>({static_cast<uint64_t>(cores), totalPlanes, wantBlocks});
        const int64_t perCoreMax =
            static_cast<int64_t>((totalPlanes + chosenBlocks - 1ULL) / std::max<uint64_t>(1ULL, chosenBlocks));
        const bool wbBulkOk = (g.c <= 512) || (g.n == 1 && perCoreMax <= 512);
        const bool macBound = (!halfT) && (totalElems * 4ULL <= 2ULL * 1024ULL * 1024ULL);
        if (data->layoutMode == DwLayout::kDefault && g.kh == 3 && g.kw == 3 && *stride == 1 && *dilation == 1 &&
            *pad == 1 && g.h >= 2 && g.w >= blk && (g.w % blk) == 0 && g.w <= (halfT ? 128 : 64) && hw <= slotCap &&
            totalPlanes >= 1ULL && wbBulkOk && macBound && ub >= 120ULL * 1024ULL) {
            data->layoutMode = DwLayout::kStreamK3;
            data->layoutWidth = g.w;
            data->layoutHeight = perCoreMax;
            data->taskCount = totalPlanes;
            workspace[0] = 0;
            context->SetBlockDim(static_cast<uint32_t>(chosenBlocks));
            context->SetTilingKey(halfT ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SMALL_MAP_HALF)
                                        : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SMALL_MAP_FLOAT));
            return true;
        }
    }
    // FP16 按通道合并批次，偶数宽度可通过 Gather 重排。
    {
        const bool halfT = (desc->GetDataType() == ge::DT_FLOAT16);
        const int64_t wPad = ((g.w + 15) / 16) * 16;
        const bool alignedW = (g.w == wPad);
        const int64_t hwPad = g.h * wPad;
        const int64_t rawAl = ((g.h * g.w + 15) / 16) * 16;
        const int64_t rawSlotStep = rawAl + 16;
        const int64_t slotCap = alignedW ? 8192 : 4224;
        const uint64_t totalPlanes = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c);
        const uint64_t totalMacsK3 = totalPlanes * static_cast<uint64_t>(g.h * g.w) * 9ULL;
        // 结合折行开销和总乘加次数决定是否保留向量路径。
        const bool yieldRowFold2K3Cb =
            (!alignedW) &&
            (g.h >= 16 && g.h * g.w <= DwLimit::kMaxField16 && g.c >= 16 && totalPlanes >= 64ULL &&
             ((g.w >= 48 && (g.w % 16) == 8 && (g.h % 2) == 0 && totalMacsK3 >= DwPolicy::kFoldTwoMacs) ||
              (g.w == 28 && (g.h % 4) == 0 && g.n >= 4 && totalMacsK3 >= DwPolicy::kDownsampleMacs)));
        const bool macOk =
            (!yieldRowFold2K3Cb) && (alignedW ? ((g.w < 64) ? (totalMacsK3 <= DwPolicy::kLargePlaneMacs)
                                                            : (totalMacsK3 <= DwPolicy::kWideK3Macs))
                                              : ((g.w < 48) ? (totalMacsK3 <= DwPolicy::kLargePlaneMacs)
                                                            : (totalMacsK3 <= DwPolicy::kBatchFilterMacs)));
        if (data->layoutMode == DwLayout::kDefault && halfT && g.kh == 3 && g.kw == 3 && *stride == 1 &&
            *dilation == 1 && *pad == 1 && g.h >= 2 && g.h <= 512 && g.w >= 10 && g.w <= 128 &&
            (alignedW || ((g.w % 2) == 0 && (g.n >= 2 || g.h * g.w > 1024 || (g.c % 16) != 0))) && hwPad <= slotCap &&
            (alignedW || (rawSlotStep <= 4608 && ((g.h + 1) * wPad / 2) <= 2112 && (rawAl / 2) <= 2304)) &&
            totalPlanes >= 16ULL && macOk && ub >= (alignedW ? 160ULL : 172ULL) * 1024ULL) {
            int64_t maxB = std::min<int64_t>(g.n, std::max<int64_t>(1, (slotCap + wPad) / ((g.h + 1) * wPad)));
            if (!alignedW)
                maxB = std::min<int64_t>(maxB, std::max<int64_t>(1, 4608 / rawSlotStep));
            const uint64_t totalElems = totalPlanes * static_cast<uint64_t>(hwPad);
            const uint64_t effCores = std::min<uint64_t>(static_cast<uint64_t>(cores),
                                                         std::max<uint64_t>(8ULL, (totalElems + 2047ULL) / 2048ULL));
            const uint64_t idealP = (totalPlanes + effCores - 1ULL) / effCores;
            const uint64_t maxAllowedP = idealP + std::max<uint64_t>(1ULL, idealP / 16ULL);
            auto fitsSplitSlice = [&](int64_t bc) -> bool {
                if (!alignedW)
                    return true;
                const uint64_t bStr =
                    (bc > 1) ? static_cast<uint64_t>((g.h + 1) * wPad) : static_cast<uint64_t>(g.h * wPad);
                const uint64_t mE = (bc > 1) ? (static_cast<uint64_t>(bc) * bStr - static_cast<uint64_t>(wPad))
                                             : static_cast<uint64_t>(g.h * wPad);
                const uint64_t pB = (((mE + 16ULL + 255ULL) / 256ULL) * 32ULL) + 64ULL;
                const uint64_t pBA = ((pB + 255ULL) / 256ULL) * 256ULL;
                const uint64_t xS = ((mE + 2ULL * static_cast<uint64_t>(wPad) + 255ULL) / 256ULL) * 256ULL;
                const uint64_t sC = ((mE + 127ULL) / 128ULL) * 128ULL;
                return (sC * 4ULL + 2ULL * pBA + 8ULL * xS) <= 65536ULL;
            };
            const bool singleSplits = fitsSplitSlice(1);
            int64_t bChunk = 1;
            for (int64_t cand = maxB; cand >= 2; --cand) {
                if (singleSplits && !fitsSplitSlice(cand))
                    continue;
                if (g.n >= 2 && (g.n % cand) != 0)
                    continue;
                const uint64_t grp = static_cast<uint64_t>((g.n + cand - 1) / cand);
                const uint64_t tasks = static_cast<uint64_t>(g.c) * grp;
                if (tasks < effCores && totalPlanes >= effCores)
                    continue;
                const uint64_t blk = std::min<uint64_t>(effCores, tasks);
                const uint64_t maxP = ((tasks + blk - 1ULL) / blk) * static_cast<uint64_t>(cand);
                if (maxP <= maxAllowedP) {
                    bChunk = cand;
                    break;
                }
            }
            const uint64_t groupsPerCh = static_cast<uint64_t>((g.n + bChunk - 1) / bChunk);
            const uint64_t totalTasks = static_cast<uint64_t>(g.c) * groupsPerCh;
            const uint64_t rawBlocks = std::min<uint64_t>({static_cast<uint64_t>(cores), totalTasks, effCores});
            const uint64_t myTasksMax = (totalTasks + rawBlocks - 1ULL) / rawBlocks;
            const uint64_t chosenBlocks = (totalTasks + myTasksMax - 1ULL) / myTasksMax;
            const uint64_t myChMax = (myTasksMax + groupsPerCh - 1ULL) / groupsPerCh + 1ULL;
            if (myChMax <= 512ULL) {
                data->layoutMode = DwLayout::kChannelBatchK3;
                data->layoutWidth = wPad;
                data->layoutHeight = static_cast<int64_t>(groupsPerCh);
                data->tileRows = bChunk;
                data->taskCount = static_cast<int64_t>(totalTasks);
                workspace[0] = 0;
                context->SetBlockDim(static_cast<uint32_t>(chosenBlocks));
                context->SetTilingKey(GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SMALL_MAP_HALF));
                return true;
            }
        }
    }
    // 批内复用 5×5 权重，边界按两侧各两列填充。
    {
        const bool halfT = (desc->GetDataType() == ge::DT_FLOAT16);
        const int64_t wPad = ((g.w + 15) / 16) * 16;
        const bool alignedW = (g.w == wPad);
        const int64_t hwPad = g.h * wPad;
        const int64_t rawAl = ((g.h * g.w + 15) / 16) * 16;
        const int64_t rawSlotStep = rawAl + 16;
        const int64_t slotCap = alignedW ? 4224 : 4096;
        const int64_t rawCap = 4480;
        const uint64_t totalPlanes = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c);
        const uint64_t totalMacsK5 = totalPlanes * static_cast<uint64_t>(g.h * g.w) * 25ULL;
        // 行宽决定每批的片上容量和可合并的平面数。
        const bool yieldRowFold2K5 =
            halfT && (*stride == 1 && *dilation == 1 && *pad == 2 && g.h >= 16 && g.h * g.w <= DwLimit::kMaxField16 &&
                      g.c >= 16 && totalPlanes >= 64ULL &&
                      ((g.w >= 40 && (g.w % 16) == 8 && (g.h % 2) == 0 && totalMacsK5 >= DwPolicy::kFoldTwoMacs) ||
                       (g.w == 28 && (g.h % 4) == 0 && g.n >= 4 && totalMacsK5 >= DwPolicy::kDownsampleMacs)));
        const bool macOk =
            (!yieldRowFold2K5) && ((g.w <= 16) ? (totalMacsK5 <= DwPolicy::kNarrowBatchMacs)
                                               : ((g.w <= 32) ? (totalMacsK5 <= DwPolicy::kBatchFilterMacs)
                                                              : (totalMacsK5 <= DwPolicy::kMediumFilterMacs)));
        // 较小的平面首先尝试 C16 转置。
        if (data->layoutMode == DwLayout::kDefault && halfT && g.kh == 5 && g.kw == 5 && *stride == 1 &&
            *dilation == 1 && *pad == 2 && alignedW && (g.c % 16) == 0 && g.w <= 16 && g.h * g.w <= 512 && g.n <= 2 &&
            TryTilingC16StridedHalf(ctx, false))
            return true;
        if (data->layoutMode == DwLayout::kDefault && halfT && g.kh == 5 && g.kw == 5 && *stride == 1 &&
            *dilation == 1 && *pad == 2 && g.h >= 3 && g.h <= 512 && g.w >= 10 && g.w <= 128 &&
            (alignedW || ((g.w % 2) == 0 && (g.n >= 2 || g.h * g.w > 1024 || ((g.c % 16) != 0 && g.h * g.w >= 128)))) &&
            hwPad <= slotCap &&
            (alignedW || (rawSlotStep <= rawCap && ((g.h + 2) * wPad / 2) <= 2112 && (rawAl / 2) <= 2304)) &&
            totalPlanes >= 16ULL && macOk && ub >= (alignedW ? 160ULL : 180ULL) * 1024ULL) {
            int64_t maxB = std::min<int64_t>(g.n, std::max<int64_t>(1, (slotCap + 2 * wPad) / ((g.h + 2) * wPad)));
            if (!alignedW)
                maxB = std::min<int64_t>(maxB, std::max<int64_t>(1, rawCap / rawSlotStep));
            const uint64_t totalElems = totalPlanes * static_cast<uint64_t>(hwPad);
            const uint64_t effCores = std::min<uint64_t>(static_cast<uint64_t>(cores),
                                                         std::max<uint64_t>(8ULL, (totalElems + 2047ULL) / 2048ULL));
            const uint64_t idealP = (totalPlanes + effCores - 1ULL) / effCores;
            const uint64_t maxAllowedP = idealP + std::max<uint64_t>(1ULL, idealP / 16ULL);
            int64_t bChunk = 1;
            for (int64_t cand = maxB; cand >= 2; --cand) {
                if (g.n >= 2 && (g.n % cand) != 0)
                    continue;
                const uint64_t grp = static_cast<uint64_t>((g.n + cand - 1) / cand);
                const uint64_t tasks = static_cast<uint64_t>(g.c) * grp;
                if (tasks < effCores && totalPlanes >= effCores)
                    continue;
                const uint64_t blk = std::min<uint64_t>(effCores, tasks);
                const uint64_t maxP = ((tasks + blk - 1ULL) / blk) * static_cast<uint64_t>(cand);
                if (maxP <= maxAllowedP) {
                    bChunk = cand;
                    break;
                }
            }
            const uint64_t groupsPerCh = static_cast<uint64_t>((g.n + bChunk - 1) / bChunk);
            const uint64_t totalTasks = static_cast<uint64_t>(g.c) * groupsPerCh;
            const uint64_t rawBlocks = std::min<uint64_t>({static_cast<uint64_t>(cores), totalTasks, effCores});
            const uint64_t myTasksMax = (totalTasks + rawBlocks - 1ULL) / rawBlocks;
            const uint64_t chosenBlocks = (totalTasks + myTasksMax - 1ULL) / myTasksMax;
            const uint64_t myChMax = (myTasksMax + groupsPerCh - 1ULL) / groupsPerCh + 1ULL;
            if (myChMax <= 256ULL) {
                data->layoutMode = DwLayout::kChannelBatchK5;
                data->layoutWidth = wPad;
                data->layoutHeight = static_cast<int64_t>(groupsPerCh);
                data->tileRows = bChunk;
                data->taskCount = static_cast<int64_t>(totalTasks);
                workspace[0] = 0;
                context->SetBlockDim(static_cast<uint32_t>(chosenBlocks));
                context->SetTilingKey(GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SMALL_MAP_HALF));
                return true;
            }
        }
    }
    // 步长为二时交替加载多个平面，分相位累加。
    {
        const bool halfT = (desc->GetDataType() == ge::DT_FLOAT16);
        const int64_t blk = halfT ? 16 : 8;
        const int64_t vecE = halfT ? 128 : 64;
        const int64_t hw = g.h * g.w;
        const int64_t slotIn = halfT ? 8192 : 4096;
        const uint64_t totalPlanes = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c);
        const uint64_t targetPerCore = halfT ? 8192ULL : 4096ULL;
        const uint64_t totalElems = totalPlanes * static_cast<uint64_t>(hw);
        const uint64_t blkCap = (totalElems <= 131072ULL) ? 16ULL : 32ULL;
        const uint64_t wantBlocks =
            std::min<uint64_t>(blkCap, std::max<uint64_t>(8ULL, (totalElems + targetPerCore - 1ULL) / targetPerCore));
        const uint64_t rawBlocks = std::min<uint64_t>({static_cast<uint64_t>(cores), totalPlanes, wantBlocks});
        const uint64_t perCoreU = (totalPlanes + rawBlocks - 1ULL) / std::max<uint64_t>(1ULL, rawBlocks);
        const uint64_t chosenBlocks = (totalPlanes + perCoreU - 1ULL) / perCoreU;
        const int64_t perCoreMax = static_cast<int64_t>(perCoreU);
        const bool wbBulkOk = (g.c <= 512) || (g.n == 1 && perCoreMax <= 512);
        const uint64_t totalMacsS2 = totalPlanes * static_cast<uint64_t>(g.oh * g.ow) * 9ULL;
        const bool macBound = halfT ? ((totalPlanes <= 128ULL) || (g.w >= 64 && totalPlanes <= 512ULL &&
                                                                   totalMacsS2 <= DwPolicy::kBurstStrideTwoMacs))
                                    : (totalPlanes <= 128ULL);
        if (data->layoutMode == DwLayout::kDefault && g.kh == 3 && g.kw == 3 && *stride == 2 && *dilation == 1 &&
            *pad == 1 && g.h >= 2 && (g.h % 2) == 0 && g.h <= 256 && g.w >= 2 * blk && (g.w % (2 * blk)) == 0 &&
            g.w <= (halfT ? 128 : 64) && hw <= slotIn && (((g.h / 2) * g.w) % vecE) == 0 && totalPlanes >= 1ULL &&
            wbBulkOk && macBound && ub >= (halfT ? 160ULL : 136ULL) * 1024ULL) {
            data->layoutMode = DwLayout::kStrideTwoBurst;
            data->layoutWidth = g.w;
            data->layoutHeight = perCoreMax;
            data->taskCount = totalPlanes;
            workspace[0] = 0;
            context->SetBlockDim(static_cast<uint32_t>(chosenBlocks));
            context->SetTilingKey(halfT ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_S2_ALIGNED_HALF)
                                        : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_S2_ALIGNED_FLOAT));
            return true;
        }
    }
    // 相同通道的不同批次复用下采样权重。
    {
        const bool halfT = (desc->GetDataType() == ge::DT_FLOAT16);
        const int64_t oh = g.h / 2, ow = g.w / 2;
        const int64_t bStrideIn = (g.h + 2) * g.w;
        const int64_t bStrideOut = (oh + 1) * ow;
        const uint64_t totalPlanes = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c);
        const uint64_t totalMacsS2 = totalPlanes * static_cast<uint64_t>(oh * ow) * static_cast<uint64_t>(g.kh * g.kw);
        const bool wTarget = (g.w == 32) || (g.w == 64 && totalMacsS2 <= DwPolicy::kWideK3Macs);
        const uint64_t minPlanesW5 =
            (g.kh == 5 && g.w == 64 && totalMacsS2 <= DwPolicy::kWideK3Macs) ? 128ULL : 1024ULL;
        if (data->layoutMode == DwLayout::kDefault && halfT && (g.kh == 3 || g.kh == 5) && g.kw == g.kh &&
            *stride == 2 && *dilation == 1 && *pad == (g.kh / 2) && (g.n >= 8 || (g.n >= 4 && g.h >= 64)) && g.h >= 4 &&
            (g.h % 2) == 0 && g.h <= 256 && g.w >= 32 && (g.w % 32) == 0 && wTarget && bStrideIn <= 8704 &&
            ((oh + 1) * g.w) <= 4352 && (ow + bStrideOut + 16) <= 2304 && (oh + 1) <= 255 &&
            totalPlanes >= minPlanesW5 && ub >= 176ULL * 1024ULL) {
            int64_t maxB = std::min<int64_t>(
                {g.n, 8704 / bStrideIn, 4352 / ((oh + 1) * g.w), (2304 - ow - 16) / bStrideOut, 255 / (oh + 1)});
            if (maxB >= 2) {
                const uint64_t totalInElems = totalPlanes * static_cast<uint64_t>(g.h * g.w);
                const uint64_t effCores = std::min<uint64_t>(
                    static_cast<uint64_t>(cores), std::max<uint64_t>(8ULL, (totalInElems + 4095ULL) / 4096ULL));
                const uint64_t idealP = (totalPlanes + effCores - 1ULL) / effCores;
                const uint64_t maxAllowedP = idealP + std::max<uint64_t>(1ULL, idealP / 16ULL);
                int64_t bChunk = 1;
                for (int64_t cand = maxB; cand >= 2; --cand) {
                    if ((g.n % cand) != 0)
                        continue;
                    const uint64_t grp = static_cast<uint64_t>((g.n + cand - 1) / cand);
                    const uint64_t tasks = static_cast<uint64_t>(g.c) * grp;
                    if (tasks < effCores && totalPlanes >= effCores)
                        continue;
                    const uint64_t blk = std::min<uint64_t>(effCores, tasks);
                    const uint64_t maxP = ((tasks + blk - 1ULL) / blk) * static_cast<uint64_t>(cand);
                    if (maxP <= maxAllowedP) {
                        bChunk = cand;
                        break;
                    }
                }
                if (bChunk >= 2) {
                    const uint64_t groupsPerCh = static_cast<uint64_t>((g.n + bChunk - 1) / bChunk);
                    const uint64_t totalTasks = static_cast<uint64_t>(g.c) * groupsPerCh;
                    const uint64_t rawBlocks = std::min<uint64_t>({static_cast<uint64_t>(cores), totalTasks, effCores});
                    const uint64_t myTasksMax = (totalTasks + rawBlocks - 1ULL) / rawBlocks;
                    const uint64_t chosenBlocks = (totalTasks + myTasksMax - 1ULL) / myTasksMax;
                    const uint64_t myChMax = (myTasksMax + groupsPerCh - 1ULL) / groupsPerCh + 1ULL;
                    if (myChMax <= 256ULL) {
                        data->layoutMode = DwLayout::kStrideTwoBatch;
                        data->layoutWidth = g.w;
                        data->layoutHeight = static_cast<int64_t>(groupsPerCh);
                        data->tileRows = bChunk;
                        data->taskCount = static_cast<int64_t>(totalTasks);
                        workspace[0] = 0;
                        context->SetBlockDim(static_cast<uint32_t>(chosenBlocks));
                        context->SetTilingKey(GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_S2_ALIGNED_HALF));
                        return true;
                    }
                }
            }
        }
    }
    // Ultra-lean single-plane K=3 1D burst (aligned-W only; fallback for H>64 or W>64)
    {
        const bool halfT = (desc->GetDataType() == ge::DT_FLOAT16);
        const int64_t hw = g.h * g.w;
        const uint64_t totalPlanes = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c);
        const uint64_t req = (halfT ? 12ULL : 16ULL) * static_cast<uint64_t>(hw) + 128ULL + DwLimit::kUbReserveBytes;
        const bool alignedOk =
            (g.h >= 3 && g.h <= 256) && (halfT ? (g.w >= 16 && g.w <= 128 && (g.w % 16) == 0 && hw <= 2048)
                                               : (g.w >= 8 && g.w <= 64 && (g.w % 8) == 0 && hw <= 1024));
        if (data->layoutMode == DwLayout::kDefault && g.kh == 3 && g.kw == 3 && *stride == 1 && *dilation == 1 &&
            *pad == 1 && totalPlanes >= 1ULL && totalPlanes <= static_cast<uint64_t>(cores) && alignedOk && req <= ub) {
            data->layoutMode = DwLayout::kContiguousShift;
            data->layoutWidth = g.w;
            data->layoutHeight = 1;
            data->taskCount = totalPlanes;
            workspace[0] = 0;
            context->SetBlockDim(static_cast<uint32_t>(totalPlanes));
            context->SetTilingKey(halfT ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_NCHW_HALF_K3_ALT)
                                        : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_NCHW_K3_WB_FIRST));
            return true;
        }
    }
    // 每平面一个任务仍不足以用满 AIV 时，同时沿输出行分工；FP32 K>=5 C%8==0 小图优先采用 C8 以减少并发争用。
    if ((!tinyWillTake || g.h >= 16) && g.n * g.c < cores && (desc->GetDataType() == ge::DT_FLOAT || g.kh == 3) &&
        !(desc->GetDataType() == ge::DT_FLOAT && g.kh >= 5 && (g.c % 8) == 0 && g.h * g.w <= 4096) &&
        g.n * ((g.c + 15) / 16) * ((g.h + 7) / 8) < cores && TryTilingPlanarStrips(ctx))
        return true;
    return false;
}

// 对齐的 stride=2 输入可用两个向量相位取样。通道权重、行带和输出须同时装入 UB。
static inline bool TryTilingAlignedStrideTwo(Dw2dTilingCtx& ctx)
{
    const auto& g = ctx.g;
    auto* data = ctx.data;
    const auto* desc = ctx.desc;
    const auto* stride = ctx.stride;
    const auto* pad = ctx.pad;
    const auto* dilation = ctx.dilation;
    const bool tinyWillTake = ctx.tinyWillTake;
    const uint64_t ub = ctx.ub;
    const int64_t cores = ctx.cores;
    auto* workspace = ctx.workspace;
    auto* context = ctx.context;
    const bool halfT = (desc->GetDataType() == ge::DT_FLOAT16);
    const int64_t C0 = halfT ? 16 : 8;
    const uint64_t elemB = halfT ? 2ULL : 4ULL;
    const uint64_t vecE = halfT ? 128ULL : 64ULL;
    const int64_t taps = g.kh * g.kw;
    const uint64_t totalPlanes = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c);
    const uint64_t wAllBytes = static_cast<uint64_t>(((g.c * taps + C0 - 1) / C0) * C0) * elemB + 64ULL;
    const uint64_t bAllBytes = data->hasBias ? (static_cast<uint64_t>(((g.c + 7) / 8) * 8) * 4ULL + 64ULL) : 0ULL;
    if (data->layoutMode == DwLayout::kDefault &&
        (!tinyWillTake || (halfT && g.kh == 3 && g.ow >= 16 && totalPlanes >= cores)) && *stride == 2 &&
        *dilation == 1 && g.kh == g.kw && (g.kh == 3 || g.kh == 5 || g.kh == 7) && *pad == g.kh / 2 && g.h >= g.kh &&
        g.w >= 2 * C0 && (g.w % (2 * C0)) == 0 && g.ow == g.w / 2 && (halfT || g.ow >= 64 || totalPlanes <= 256ULL) &&
        (static_cast<uint64_t>(g.ow) * elemB) / 32ULL <= 127ULL && (g.ow / 8) <= 255 &&
        wAllBytes <= (halfT ? ub / 4 : ub / 6) && bAllBytes <= 4096ULL &&
        (totalPlanes >= 4ULL || (totalPlanes >= 1ULL && g.oh >= 16))) {
        const uint64_t nShift = (g.kh == 3) ? 1ULL : ((g.kh == 5) ? 3ULL : 5ULL);
        const uint64_t nPat = (g.kh == 3) ? 1ULL : ((g.kh == 5) ? 2ULL : 3ULL);
        const int64_t minStrips =
            std::max<int64_t>(1, (cores + static_cast<int64_t>(totalPlanes) - 1) / static_cast<int64_t>(totalPlanes));
        int64_t firstFitNs = 0;
        int64_t bestStripOh = 0;
        uint64_t bestScore = UINT64_MAX;
        for (int64_t numStrips = minStrips; numStrips <= g.oh; ++numStrips) {
            if (firstFitNs > 0 && numStrips > firstFitNs + 2)
                break;
            const int64_t stripOh = (g.oh + numStrips - 1) / numStrips;
            if (stripOh > 126)
                continue;
            const int64_t maxInRows = (stripOh - 1) * 2 + g.kh;
            if (maxInRows > 255)
                continue;
            const uint64_t rawMaxElems =
                ((static_cast<uint64_t>(maxInRows) * static_cast<uint64_t>(g.w) + vecE - 1ULL) / vecE) * vecE;
            if (rawMaxElems / vecE > DwLimit::kMaxWideField16)
                continue;
            const uint64_t halfRowsElems = static_cast<uint64_t>(maxInRows) * static_cast<uint64_t>(g.ow);
            const uint64_t eoSlotElems = halfRowsElems + 2ULL * static_cast<uint64_t>(C0) + (vecE / 2ULL);
            const uint64_t outElems = static_cast<uint64_t>(stripOh) * static_cast<uint64_t>(g.ow);
            const uint64_t patBytes = (((halfRowsElems + static_cast<uint64_t>(C0) + 255ULL) / 256ULL) * 32ULL) + 64ULL;
            // 全 K=3/5/7 统一 3-acc，统一占 16*outElems 字节
            const uint64_t accOutBytes = outElems * 16ULL;
            const uint64_t xRawBytes = 2ULL * rawMaxElems * elemB;
            const uint64_t shBufBytes = std::max<uint64_t>(nShift * halfRowsElems * elemB, 1088ULL);
            const uint64_t req = wAllBytes + bAllBytes + xRawBytes + 2ULL * eoSlotElems * elemB + shBufBytes +
                                 nPat * patBytes + accOutBytes + DwLimit::kUbReserveBytes;
            if (req <= ub) {
                if (firstFitNs == 0)
                    firstFitNs = numStrips;
                // 40 核均衡代价模型：最小化瓶颈核总有效行开销（含 halo + 每条带固定发射开销），消除 256/40 尾核不均
                const uint64_t tasksC = totalPlanes * static_cast<uint64_t>(numStrips);
                const uint64_t maxT = (tasksC + static_cast<uint64_t>(cores) - 1ULL) / static_cast<uint64_t>(cores);
                const uint64_t perStripWork = static_cast<uint64_t>(2 * g.oh + numStrips * (g.kh - 1 + 8));
                const uint64_t score = (maxT * perStripWork) / static_cast<uint64_t>(numStrips);
                if (score < bestScore) {
                    bestScore = score;
                    bestStripOh = stripOh;
                }
            }
        }
        if (bestStripOh > 0) {
            const int64_t numStrips = (g.oh + bestStripOh - 1) / bestStripOh;
            data->layoutMode = DwLayout::kStrideTwoStrip;
            data->tileRows = bestStripOh;
            data->taskCount = totalPlanes * static_cast<uint64_t>(numStrips);
            workspace[0] = 0;
            context->SetBlockDim(
                static_cast<uint32_t>(std::min<uint64_t>(static_cast<uint64_t>(cores), data->taskCount)));
            context->SetTilingKey(halfT ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_S2_ALIGNED_HALF)
                                        : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_S2_ALIGNED_FLOAT));
            return true;
        }
    }
    return false;
}

static inline bool TryTilingPostCubeVecAndFallback(Dw2dTilingCtx& ctx)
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
    const bool denseTinyEligible = ctx.denseTinyEligible;
    const bool tinyWillTake = ctx.tinyWillTake;
    const int64_t outputStride = ctx.outputStride;
    const int64_t inputStride = ctx.inputStride;
    // Pure-AIV Contiguous Multi-Plane 1D Burst Shifted Windows (gv53b, crushes B01-B06, E06, Pt 9/13)
    {
        const bool halfT = (desc->GetDataType() == ge::DT_FLOAT16);
        const uint64_t elemBytes = halfT ? 2ULL : 4ULL;
        const int64_t blk = halfT ? 16 : 8;
        const int64_t hw = g.h * g.w;
        const uint64_t totalPlanes = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c);
        const bool kOk = (g.kh == g.kw) && (halfT ? (g.kh == 3 || g.kh == 5 || g.kh == 7) : (g.kh == 3));
        const bool geomOk = (*stride == 1 && *dilation == 1 && *pad == g.kh / 2 && g.h >= g.kh &&
                             (halfT ? (g.w >= 16 && g.w <= 128 && (g.w % 16) == 0 && hw <= 16320)
                                    : (g.w >= 8 && g.w <= 64 && (g.w % 8) == 0 && hw <= 4096)));
        const uint64_t wAllElems = static_cast<uint64_t>((g.c * g.kh * g.kw + blk - 1) / blk * blk);
        const uint64_t wAllBytes = wAllElems * elemBytes;
        if (data->layoutMode == DwLayout::kDefault && kOk && geomOk && totalPlanes >= static_cast<uint64_t>(cores) &&
            wAllBytes <= 16384ULL) {
            const int64_t perCoreMax = static_cast<int64_t>((totalPlanes + static_cast<uint64_t>(cores) - 1ULL) /
                                                            static_cast<uint64_t>(cores));
            const int64_t maxByRows = 2040 / g.h;
            int64_t maxChunkP = std::min<int64_t>({perCoreMax, maxByRows, int64_t(64)});
            const uint64_t bAllBytes = data->hasBias ? (static_cast<uint64_t>((g.c + 7) / 8 * 8) * 4ULL + 64ULL) : 0ULL;
            while (maxChunkP >= 1) {
                const uint64_t strideElems = static_cast<uint64_t>(maxChunkP) * static_cast<uint64_t>(hw);
                const bool useFullSum = halfT && (maxChunkP >= 2) && (maxChunkP <= 16) && (strideElems <= 16384ULL);
                const uint64_t sumBytes =
                    halfT ? (useFullSum ? (strideElems * 4ULL) : (static_cast<uint64_t>(hw) * 4ULL)) : 0ULL;
                const uint64_t gmPatBytes =
                    (g.kh == 3 || g.kh == 5)
                        ? (static_cast<uint64_t>(g.kh - 1) *
                               ((((strideElems + static_cast<uint64_t>(blk) + 255ULL) / 256ULL) * 32ULL) + 64ULL) +
                           2ULL * static_cast<uint64_t>(blk) * elemBytes)
                        : 0ULL;
                const uint64_t req = (static_cast<uint64_t>(g.kh) + 1ULL) * strideElems * elemBytes + sumBytes +
                                     gmPatBytes + wAllBytes + bAllBytes + 384ULL + DwLimit::kUbReserveBytes;
                if (req <= ub && (strideElems * elemBytes) / 32ULL <= DwLimit::kMaxWideField16)
                    break;
                --maxChunkP;
            }
            if (maxChunkP >= 1 && perCoreMax <= maxChunkP) {
                const uint64_t finalStrideElems = static_cast<uint64_t>(maxChunkP) * static_cast<uint64_t>(hw);
                const bool finalUseFullSum =
                    halfT && (maxChunkP >= 2) && (maxChunkP <= 16) && (finalStrideElems <= 16384ULL);
                data->layoutMode = DwLayout::kContiguousShift;
                data->layoutWidth = g.w;
                data->layoutHeight = maxChunkP;
                data->tilesPerRow = finalUseFullSum ? 1 : 0;
                data->taskCount = totalPlanes;
                workspace[0] = 0;
                context->SetBlockDim(
                    static_cast<uint32_t>(std::min<uint64_t>(static_cast<uint64_t>(cores), totalPlanes)));
                if (halfT) {
                    context->SetTilingKey(g.kh == 3 ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_NCHW_HALF_K3_ALT)
                                                    : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_HALF_ROT_WB_K57));
                } else {
                    context->SetTilingKey(GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_NCHW_K3_WB_FIRST));
                }
                return true;
            }
        }
    }
    // Pure-AIV C16/C8 Packed Small K=3 + MulAddDst<float, T> (gv53b, crushes E04/E05 & small unaligned-W k3)
    {
        const bool halfT = (desc->GetDataType() == ge::DT_FLOAT16);
        const uint64_t elemBytes = halfT ? 2ULL : 4ULL;
        const int64_t cBlk = halfT ? 16 : 8;
        if (data->layoutMode == DwLayout::kDefault && g.kh == 3 && g.kw == 3 && *stride == 1 && *dilation == 1 &&
            *pad == 1 && g.h >= 2 && g.w >= 2 && g.h <= 16 && g.w <= 16 && (g.c % cBlk) == 0) {
            const uint64_t tasks = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c / cBlk);
            if (tasks >= 4ULL) {
                const uint64_t hw = static_cast<uint64_t>(g.h * g.w);
                const bool fastF16Trans = halfT && ((hw % 16ULL) == 0ULL);
                const bool use3Acc = (hw <= 256ULL);
                const uint64_t cU = static_cast<uint64_t>(cBlk);
                const uint64_t xSlot = cU * 256ULL;
                const uint64_t wSlot = cU * 9ULL + 16ULL;
                // 精确核算 RunTinyC16C8Fast 全部静态/动态 UB 分配 + 16KB 栈余量
                const uint64_t req = (cU * 324ULL + 5ULL * xSlot + (halfT ? xSlot : 0ULL) + 3ULL * wSlot) * elemBytes +
                                     (xSlot * 4ULL + (use3Acc ? 2ULL * hw * cU * 4ULL : 64ULL) + wSlot * 4ULL +
                                      (fastF16Trans ? 0ULL : xSlot * 4ULL)) +
                                     2048ULL + DwLimit::kUbReserveBytes;
                if (req <= ub && ub >= 128ULL * 1024ULL) {
                    data->layoutMode = DwLayout::kTinyChannel;
                    data->layoutWidth = g.w;
                    data->layoutHeight = g.h;
                    data->taskCount = tasks;
                    workspace[0] = 0;
                    context->SetBlockDim(
                        static_cast<uint32_t>(std::min<uint64_t>(static_cast<uint64_t>(cores), tasks)));
                    context->SetTilingKey(halfT ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_TINY_FAST_HALF)
                                                : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_TINY_FAST_FLOAT));
                    return true;
                }
            }
        }
    }
    if (TryTilingAlignedStrideTwo(ctx))
        return true;
    if (TryTilingC16StridedHalf(ctx, false))
        return true;
    if (TryTilingC8StridedFloat(ctx, false))
        return true;
    if (data->layoutMode == DwLayout::kDefault && !denseTinyEligible && g.c >= 8 && *stride == 1 && *pad == 0 &&
        *dilation == 1 && g.ow >= 1 && g.ow <= 15 && g.kh * g.kw >= 25 && g.kh * g.kw <= 255 && g.oh <= 64 &&
        g.n * g.c * g.oh * g.ow >= 1024) {
        const bool halfSlide = desc->GetDataType() == ge::DT_FLOAT16;
        const uint64_t elemBytes = halfSlide ? 2ULL : 4ULL;
        const int64_t inStride = ((g.ow <= 8 ? 8 : 16) + g.kw - 1 + 15) / 16 * 16;
        if (inStride <= 255) {
            const int64_t kernel = g.kh * g.kw;
            const int64_t wPlane = (kernel + 15) / 16 * 16;
            const int64_t channels = g.n * ((g.c + 7) / 8);
            int64_t bestTileH = 0;
            uint64_t bestScore = UINT64_MAX;
            const int64_t maxH = std::min<int64_t>(g.oh, 64);
            for (int64_t tileH = maxH; tileH >= 1; --tileH) {
                const int64_t inHeight = tileH + g.kh - 1;
                const int64_t inPlane = (inHeight * inStride + 111) / 128 * 128 + 16;
                const int64_t outPlane = tileH * 16;
                const uint64_t req =
                    16ULL * static_cast<uint64_t>(inPlane) * elemBytes +
                    (halfSlide ? 16ULL : 8ULL) * static_cast<uint64_t>(inPlane) * 4ULL +
                    8ULL * static_cast<uint64_t>(outPlane) * 4ULL +
                    16ULL * static_cast<uint64_t>(outPlane) * elemBytes + 8ULL * static_cast<uint64_t>(wPlane) * 4ULL +
                    (8ULL * static_cast<uint64_t>(wPlane) + 8ULL) * 4ULL + 2048ULL + DwLimit::kUbReserveBytes;
                if (req > ub)
                    continue;
                const uint64_t tasks = static_cast<uint64_t>(channels) * static_cast<uint64_t>((g.oh - 1) / tileH + 1);
                const uint64_t waves = (tasks + static_cast<uint64_t>(cores) - 1) / static_cast<uint64_t>(cores);
                const uint64_t score = waves * static_cast<uint64_t>(tileH + g.kh * 2);
                if (score < bestScore) {
                    bestScore = score;
                    bestTileH = tileH;
                }
            }
            if (bestTileH > 0) {
                data->layoutMode = DwLayout::kSlideC8;
                data->layoutWidth = inStride;
                data->layoutHeight = bestTileH;
                data->tileRows = bestTileH;
                data->tileWidth = bestTileH * 16;
                data->tilesPerRow = 1;
                data->taskCount = static_cast<uint64_t>(channels) * static_cast<uint64_t>((g.oh - 1) / bestTileH + 1);
                workspace[0] = 0;
                context->SetBlockDim(static_cast<uint32_t>(std::min(cores, data->taskCount)));
                context->SetTilingKey(halfSlide ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_C8_SLIDE_V2_HALF)
                                                : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_C8_SLIDE_V2_FLOAT));
                return true;
            }
        }
    }
    if (data->layoutMode == DwLayout::kDefault && TryTilingResidentWindow(ctx))
        return true;
    // 精简长尾与兜底分发（仅保留实测热路径 + 全形状通用兜底 SCH_MODE_0/1）
    const bool halfInput = (desc->GetDataType() == ge::DT_FLOAT16);
    // FP32 K=3 s=1 p=1 d=1 8对齐宽（含 W=56 等）直通零转置双缓冲 NCHW_K3_WB_FIRST
    if (data->layoutMode == DwLayout::kDefault && !halfInput && g.kh == 3 && g.kw == 3 && *stride == 1 && *pad == 1 &&
        *dilation == 1 && g.w >= 24 && g.w <= 512 && (g.w % 8) == 0 && g.oh >= 8 && g.n * g.c * (g.oh / 4) >= 16 &&
        g.n * g.c * g.oh * g.ow >= 16384) {
        const int64_t planes = g.n * g.c;
        const int64_t maxRows = std::min<int64_t>(64, 4096 / g.w);
        int64_t bestRows = 0;
        uint64_t bestScore = UINT64_MAX;
        uint64_t bestWithStore = 0;
        if (maxRows >= 4) {
            const int64_t maxGroups = g.oh / 4;
            for (int64_t groups = 1; groups <= maxGroups; ++groups) {
                const int64_t rows = (g.oh - 1) / groups + 1;
                if (rows < 4 || rows > maxRows)
                    continue;
                const int64_t actualGroups = (g.oh - 1) / rows + 1;
                const int64_t tasks = planes * actualGroups;
                if (planes * (g.oh / 4) >= 2 * cores && tasks < 2 * cores)
                    continue;
                const uint64_t withStoreOverlap = static_cast<uint64_t>(32 * rows + 48) * g.w + 256 + 16384;
                if (withStoreOverlap > ub)
                    continue;
                const uint64_t waves = static_cast<uint64_t>((tasks + cores - 1) / cores);
                const uint64_t score = waves * static_cast<uint64_t>((rows + 2) * g.w + 128);
                if (score < bestScore) {
                    bestScore = score;
                    bestRows = rows;
                    bestWithStore = withStoreOverlap;
                }
            }
        }
        if (bestRows > 0) {
            const uint64_t wbK3 =
                ((uint64_t(g.c) * 9 + 7) / 8 * 8) * 4 + (data->hasBias ? ((uint64_t(g.c) + 7) / 8 * 8) * 4 : 0) + 64;
            data->layoutMode = (bestWithStore + wbK3 <= ub) ? DwLayout::kFloatPreload : DwLayout::kFloatWindow;
            data->layoutWidth = g.w;
            data->layoutHeight = bestRows;
            data->tileRows = bestRows;
            data->tileWidth = bestRows * g.w;
            data->tilesPerRow = 1;
            data->taskCount = planes * ((g.oh - 1) / bestRows + 1);
            workspace[0] = 0;
            context->SetBlockDim(static_cast<uint32_t>(std::min(cores, data->taskCount)));
            context->SetTilingKey(GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_NCHW_K3_WB_FIRST));
            return true;
        }
    }
    // 零增量恢复 WIDE ALIGNED HALF_ROT_WB_K57 (lm=24/25) 与 NCHW_HALF_K3_ALT (lm=24/25)
    if (data->layoutMode == DwLayout::kDefault && halfInput && g.kh == 3 && g.kw == 3 && *stride == 1 && *pad == 1 &&
        *dilation == 1 && g.w >= 32 && g.w <= 1024 && g.w % 16 == 0 && g.oh >= 8 && !(g.n >= 8 && g.w <= 64) &&
        g.n * g.c * (g.oh / 4) >= 16 && g.n * g.c * g.oh * g.ow >= 16384) {
        const int64_t maxGroups = g.oh / 4;
        int64_t bestRows = 0;
        uint64_t bestScore = UINT64_MAX;
        uint64_t bestReq = 0;
        for (int64_t groups = 1; groups <= maxGroups; ++groups) {
            const int64_t rows = (g.oh - 1) / groups + 1;
            if (rows < 4 || rows > 64 || rows * g.w > 8192)
                continue;
            const int64_t actualGroups = (g.oh - 1) / rows + 1;
            const int64_t tasks = g.n * g.c * actualGroups;
            if (g.n * g.c * (g.oh / 4) >= 2 * cores && tasks < 2 * cores)
                continue;
            const uint64_t req = static_cast<uint64_t>(20 * rows + 24) * g.w + 256 + 16384;
            if (req > ub)
                continue;
            const uint64_t waves = static_cast<uint64_t>((tasks + cores - 1) / cores);
            const uint64_t score = waves * static_cast<uint64_t>((rows + 2) * g.w + 128);
            if (score < bestScore) {
                bestScore = score;
                bestRows = rows;
                bestReq = req;
            }
        }
        if (bestRows > 0) {
            const uint64_t wbHalfBytes =
                ((uint64_t(g.c) * 9 + 15) / 16 * 16) * 2 + (data->hasBias ? ((uint64_t(g.c) + 7) / 8 * 8) * 4 : 0) + 64;
            data->layoutMode = (bestReq + wbHalfBytes <= ub) ? DwLayout::kHalfPreload : DwLayout::kHalfWindow;
            data->layoutWidth = g.w;
            data->layoutHeight = bestRows;
            data->tileRows = bestRows;
            data->tileWidth = bestRows * g.w;
            data->tilesPerRow = 1;
            data->taskCount = g.n * g.c * ((g.oh - 1) / bestRows + 1);
            workspace[0] = 0;
            context->SetBlockDim(static_cast<uint32_t>(std::min(cores, data->taskCount)));
            context->SetTilingKey(GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_NCHW_HALF_K3_ALT));
            return true;
        }
    }
    if (data->layoutMode == DwLayout::kDefault && halfInput && g.kh == g.kw && (g.kh == 5 || g.kh == 7) &&
        *stride == 1 && *pad == (g.kh - 1) / 2 && *dilation == 1 && g.w >= 64 && g.w <= 512 && g.w % 16 == 0 &&
        g.oh >= 8 && g.n * g.c * (g.oh / 4) >= 16 && g.n * g.c * g.oh * g.ow >= 65536) {
        const int64_t K = g.kh;
        const int64_t maxGroups = g.oh / 4;
        int64_t bestRows = 0;
        uint64_t bestScore = UINT64_MAX;
        uint64_t bestReq = 0;
        for (int64_t groups = 1; groups <= maxGroups; ++groups) {
            const int64_t rows = (g.oh - 1) / groups + 1;
            if (rows < 4 || rows > 64 || rows * g.w > 8192)
                continue;
            const int64_t actualGroups = (g.oh - 1) / rows + 1;
            const int64_t tasks = g.n * g.c * actualGroups;
            if (tasks < 2 * cores)
                continue;
            const uint64_t req = static_cast<uint64_t>(4 * K * (rows + K - 1) + 8 * rows) * g.w + 256 + 16384;
            if (req > ub)
                continue;
            const uint64_t waves = static_cast<uint64_t>((tasks + cores - 1) / cores);
            const uint64_t score = waves * static_cast<uint64_t>((rows + K - 1) * g.w + 128);
            if (score < bestScore) {
                bestScore = score;
                bestRows = rows;
                bestReq = req;
            }
        }
        if (bestRows > 0) {
            const uint64_t wbHalfBytes = ((uint64_t(g.c) * K * K + 15) / 16 * 16) * 2 +
                                         (data->hasBias ? ((uint64_t(g.c) + 7) / 8 * 8) * 4 : 0) + 64;
            data->layoutMode = (bestReq + wbHalfBytes <= ub) ? DwLayout::kHalfPreload : DwLayout::kHalfWindow;
            data->layoutWidth = g.w;
            data->layoutHeight = bestRows;
            data->tileRows = bestRows;
            data->tileWidth = bestRows * g.w;
            data->tilesPerRow = 1;
            data->taskCount = g.n * g.c * ((g.oh - 1) / bestRows + 1);
            workspace[0] = 0;
            context->SetBlockDim(static_cast<uint32_t>(std::min(cores, data->taskCount)));
            context->SetTilingKey(GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_HALF_ROT_WB_K57));
            return true;
        }
    }
    // 对非对齐平面按行分批转置，分开累加各组乘积。
    const bool useUnalignedWideKernel =
        (*stride == 1 && *dilation >= 1 && *dilation <= 4 && *pad >= 0 && *pad <= 15 && g.kh >= 3 && g.kw >= 3 &&
         g.kh * g.kw >= 25 && g.kh * g.kw <= 64 && g.oh >= 16 && g.ow >= 16 &&
         ((halfInput && (g.c % 16) != 0) || (!halfInput && (g.c % 8) != 0)));
    if (data->layoutMode == DwLayout::kDefault && ((!denseTinyEligible && !tinyWillTake) || useUnalignedWideKernel) &&
        *stride == 1 && *dilation >= 1 && *dilation <= 4 && *pad >= 0 && *pad <= 15 && g.kh >= 2 && g.kw >= 2 &&
        g.kh * g.kw <= 64 && g.h >= 2 && g.oh >= 2 && g.w >= 4 && g.w <= 512 && g.ow >= 4 && g.ow <= 512 &&
        g.n * g.c * g.oh * g.ow >= 1024) {
        const int64_t R = halfInput ? 16 : 8;
        const uint64_t eb = halfInput ? 2ULL : 4ULL;
        if ((g.w % R) != 0 || useUnalignedWideKernel) {
            const uint64_t hTile = static_cast<uint64_t>(R + (g.kh - 1) * (*dilation));
            const uint64_t inWAl = static_cast<uint64_t>(((g.w + 2 * (*pad) + 15) / 16) * 16);
            const uint64_t owAl = static_cast<uint64_t>(((g.ow + 15) / 16) * 16);
            const uint64_t wAl = static_cast<uint64_t>(((g.kh * g.kw + R - 1) / R) * R);
            // 严格约束全部 Duplicate 目标（xRaw0/1 + sumT(/1/2) + FP32 outRaw）<= 64 KiB，根绝 910B 16-bit 地址截断别名
            const uint64_t dupZoneB =
                2ULL * hTile * inWAl * eb + static_cast<uint64_t>(R) * owAl * (halfInput ? 4ULL : 8ULL);
            const uint64_t req = 2ULL * hTile * inWAl * eb + static_cast<uint64_t>(R) * inWAl * eb +
                                 static_cast<uint64_t>(R) * owAl * 8ULL + wAl * eb + 256ULL + DwLimit::kUbReserveBytes;
            if (dupZoneB <= DwLimit::kVectorAddressBytes && req <= ub) {
                const uint64_t extra3AccB = 2ULL * static_cast<uint64_t>(R) * owAl * 4ULL;
                const bool can3Acc =
                    (g.kw >= 3) && (dupZoneB + extra3AccB <= DwLimit::kVectorAddressBytes) && (req + extra3AccB <= ub);
                const uint64_t numRb = static_cast<uint64_t>((g.oh + R - 1) / R);
                const uint64_t tasks = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c) * numRb;
                const uint64_t totalOut39 = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c) *
                                            static_cast<uint64_t>(g.oh) * static_cast<uint64_t>(g.ow);
                uint64_t cap39 = static_cast<uint64_t>(cores);
                if (totalOut39 <= 16384ULL && tasks > 16ULL)
                    cap39 = 16ULL;
                else if (totalOut39 <= 32768ULL && tasks > 24ULL)
                    cap39 = 24ULL;
                const uint64_t rawBlk39 = std::min<uint64_t>(cap39, tasks);
                const uint64_t maxW39 = (tasks + rawBlk39 - 1ULL) / rawBlk39;
                const uint64_t optBlk39 = (tasks + maxW39 - 1ULL) / maxW39;
                data->layoutMode = DwLayout::kPlaneTranspose;
                data->layoutWidth = static_cast<int64_t>(inWAl);
                data->layoutHeight = static_cast<int64_t>(hTile);
                data->tileRows = R;
                data->tileWidth = static_cast<int64_t>(owAl);
                data->tilesPerRow = can3Acc ? 3 : 1;
                data->taskCount = static_cast<int64_t>(tasks);
                workspace[0] = 0;
                context->SetBlockDim(static_cast<uint32_t>(optBlk39));
                context->SetTilingKey(halfInput ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_AXIS_HALF)
                                                : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_AXIS_FLOAT));
                return true;
            }
        }
    }
    // 紧凑小图零 TPipe Gather 快速通道（TINY_FAST, lm=27/28；旧 TPipe lm=29 已移除）
    if (data->layoutMode == DwLayout::kDefault && tinyWillTake) {
        const uint64_t bytes = halfInput ? 2ULL : 4ULL;
        const int64_t blk = halfInput ? 16 : 8;
        const uint64_t outSpan128 = static_cast<uint64_t>((g.oh * g.ow + 127) / 128 * 128);
        const uint64_t gatheredSpan = static_cast<uint64_t>((g.oh * g.ow + blk - 1) / blk * blk);
        const uint64_t horizCount = static_cast<uint64_t>(g.kw) * gatheredSpan;
        const uint64_t kernelCount = static_cast<uint64_t>(g.kh) * horizCount;
        const uint64_t maxGatherCount = 255ULL * (halfInput ? 128ULL : 64ULL);
        const uint64_t tapsU = static_cast<uint64_t>(g.kh * g.kw);
        if (g.kh >= 1 && g.kw >= 1 && !(g.kh == 1 && g.kw == 1)) {
            const bool useCompact = (*pad == 0 && g.h > 1);
            const uint64_t fastPitch = useCompact ? static_cast<uint64_t>(g.w)
                                                  : static_cast<uint64_t>((g.w + 2 * (*pad) + blk - 1) / blk * blk);
            const uint64_t fastInElems = static_cast<uint64_t>(g.h + 2 * (*pad)) * fastPitch;
            const uint64_t fastInSpan = useCompact ? ((fastInElems + static_cast<uint64_t>(blk) - 1ULL) /
                                                      static_cast<uint64_t>(blk) * static_cast<uint64_t>(blk))
                                                   : fastInElems;
            const uint64_t wSpan =
                ((tapsU + static_cast<uint64_t>(blk) - 1ULL) / static_cast<uint64_t>(blk)) * static_cast<uint64_t>(blk);
            // Device 端 offsets 尾零由标量写入不走 Duplicate，全部 Duplicate 目标仅 sum0(/1/2) + (pad!=0 时 storage 输入区)
            const uint64_t padDupB = (*pad != 0) ? (fastInSpan * bytes) : 0ULL;
            const uint64_t dupBase1 = outSpan128 * 4ULL + padDupB;
            const uint64_t dupBase3 = 3ULL * outSpan128 * 4ULL + padDupB;
            if (kernelCount <= maxGatherCount) {
                const uint64_t fastIndexed = std::max(outSpan128, kernelCount);
                const uint64_t kernelUb = (fastInSpan + wSpan) * bytes + outSpan128 * (halfInput ? 6ULL : 4ULL) +
                                          fastIndexed * 4ULL + kernelCount * bytes + 16ULL * 1024ULL + 64ULL;
                if (dupBase1 <= DwLimit::kVectorAddressBytes && kernelUb <= ub) {
                    const bool can3Acc = (tapsU >= 9ULL) && (static_cast<uint64_t>(g.oh * g.ow) * tapsU >= 512ULL) &&
                                         (dupBase3 <= DwLimit::kVectorAddressBytes) &&
                                         (kernelUb + 2ULL * outSpan128 * 4ULL <= ub);
                    data->layoutMode = useCompact ? DwLayout::kCompactInput : DwLayout::kAlignedInput;
                    data->layoutHeight = 0;
                    data->tilesPerRow = can3Acc ? 3 : 1;
                    data->taskCount = g.n * g.c;
                    workspace[0] = 0;
                    context->SetBlockDim(static_cast<uint32_t>(std::min<int64_t>(cores, data->taskCount)));
                    context->SetTilingKey(halfInput ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_TINY_FAST_HALF)
                                                    : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_TINY_FAST_FLOAT));
                    return true;
                }
            }
            // 按 kh 分批 Gather 回退（layoutHeight=1）：覆盖 K=5/7 大输出中小图，减少对通用路径的依赖
            if (horizCount <= maxGatherCount) {
                const uint64_t horizIndexed = std::max(outSpan128, horizCount);
                const uint64_t perKhUb = (fastInSpan + wSpan) * bytes + outSpan128 * (halfInput ? 6ULL : 4ULL) +
                                         horizIndexed * 4ULL + horizCount * bytes + 16ULL * 1024ULL + 64ULL;
                if (dupBase1 <= DwLimit::kVectorAddressBytes && perKhUb <= ub) {
                    const bool can3Acc = (g.kw >= 3) && (dupBase3 <= DwLimit::kVectorAddressBytes) &&
                                         (perKhUb + 2ULL * outSpan128 * 4ULL <= ub);
                    data->layoutMode = useCompact ? DwLayout::kCompactInput : DwLayout::kAlignedInput;
                    data->layoutHeight = 1;
                    data->tilesPerRow = can3Acc ? 3 : 1;
                    data->taskCount = g.n * g.c;
                    workspace[0] = 0;
                    context->SetBlockDim(static_cast<uint32_t>(std::min<int64_t>(cores, data->taskCount)));
                    context->SetTilingKey(halfInput ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_TINY_FAST_HALF)
                                                    : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_TINY_FAST_FLOAT));
                    return true;
                }
            }
        }
    }
    // 步长 3..4 相位复行核（layoutMode=63）
    if (data->layoutMode == DwLayout::kDefault && *stride >= 3 && *stride <= 4 && *dilation >= 1 && *dilation <= 4 &&
        *pad <= 3 && g.kh >= 2 && g.kh <= 7 && g.kw >= 2 && g.kw <= 7 && g.w >= 16 && g.w <= 256 && g.ow >= 4 &&
        g.oh >= 4 && g.n * g.c * g.oh * g.ow >= 4096) {
        const int64_t bytes = halfInput ? 2 : 4, block = 32 / bytes, pitch = (g.ow + block - 1) / block * block;
        int64_t period = 1;
        while (period * (*dilation) % (*stride))
            ++period;
        const int64_t phases = std::min<int64_t>(g.kh, period),
                      halo = (g.kh - 1) / period * (period * (*dilation) / (*stride));
        const int64_t quantum = (*stride) * block;
        const int64_t needed =
            std::max<int64_t>(g.w + 2 * (*pad), (pitch - 1) * (*stride) + (g.kw - 1) * (*dilation) + 1);
        const int64_t rawPitch = (needed + quantum - 1) / quantum * quantum;
        const int64_t planes = g.n * g.c, groups = std::max<int64_t>(1, (cores + planes - 1) / planes);
        int64_t rows = std::min<int64_t>(32, (g.oh + groups - 1) / groups);
        while (rows > 0 &&
               static_cast<uint64_t>((rows + halo) * (phases * (g.kw * pitch + rawPitch) * bytes + pitch * 4) +
                                     rows * pitch * (halfInput ? 6 : 4) + 16384) > ub)
            --rows;
        if (rows > 0) {
            data->layoutMode = DwLayout::kSampledStrip;
            data->layoutWidth = rawPitch;
            data->layoutHeight = period;
            data->tileRows = rows;
            data->tileWidth = rows * pitch;
            data->tilesPerRow = 1;
            data->taskCount = planes * ((g.oh + rows - 1) / rows);
            workspace[0] = 0;
            context->SetBlockDim(static_cast<uint32_t>(std::min(cores, data->taskCount)));
            context->SetTilingKey(halfInput ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_NCHW_HALF_K3_ALT)
                                            : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_NCHW_K3_WB_FIRST));
            return true;
        }
    }
    // 专用分派未命中时先尝试双缓冲窗口，再回退到通用内核。
    if ((data->layoutMode == DwLayout::kDefault || data->layoutMode == DwLayout::kDirect) && !denseTinyEligible &&
        !tinyWillTake && *stride == 1 && *dilation >= 1 && *dilation <= 8 && g.kh * g.kw >= 2 && g.kh <= 15 &&
        g.kw <= 15 && g.ow >= 16 && g.ow <= 1024 && g.oh >= 1 && g.oh <= 1024 &&
        (g.n * g.c * g.oh * g.ow >= 4096 || g.oh * g.ow >= 64 || g.n * g.c > cores * 2) &&
        !(halfInput && g.kh == 1 && g.kw >= 9 && g.kw <= 15 && *dilation <= 4 && *pad <= 15 && g.w >= 64 &&
          g.w <= 512 && g.ow >= 64 && g.ow <= 512 && (g.c < 16 || g.n * g.c < cores)) &&
        !(!halfInput && g.kh == 1 && g.kw >= 15 && g.h < 40)) {
        const int64_t bytes = halfInput ? 2 : 4;
        const int64_t block = 32 / bytes;
        const int64_t planes = g.n * g.c;
        const int64_t kernel = g.kh * g.kw;
        const auto tryMode = [&](int64_t width, int64_t colGroups, bool isTiled, int64_t& outRows,
                                 uint64_t& outScore) -> bool {
            const int64_t maxCandRows = std::min({int64_t(64), 8192 / width, g.oh});
            if (maxCandRows < 1)
                return false;
            outRows = 0;
            outScore = UINT64_MAX;
            int64_t lastRows = -1;
            const int64_t actualColW = isTiled ? std::min(g.ow, width) : g.ow;
            for (int64_t candRows = maxCandRows; candRows >= 1; --candRows) {
                const int64_t rowGroups = (g.oh - 1) / candRows + 1;
                const int64_t rows = (g.oh - 1) / rowGroups + 1;
                if (rows > maxCandRows || rows == lastRows)
                    continue;
                lastRows = rows;
                const int64_t window = (rows + (g.kh - 1) * (*dilation)) * width;
                const uint64_t inSlotBytes = ((static_cast<uint64_t>(g.kw) * window * bytes + 31) / 32 * 32) + 256;
                const uint64_t tileWidth = static_cast<uint64_t>(rows) * width;
                const uint64_t sumBytes = (tileWidth * 4 + 255) / 256 * 256;
                const uint64_t outSlotElems = (tileWidth + 63) / 64 * 64;
                const uint64_t outBufBytes = halfInput ? (2 * outSlotElems * 2) : (sumBytes + 256);
                const uint64_t req = 2 * inSlotBytes + sumBytes + outBufBytes + 5184 + 16384;
                if (req > ub)
                    continue;
                const int64_t tasks = planes * rowGroups * colGroups;
                const int64_t waves = (tasks + cores - 1) / cores;
                const int64_t inH = rows + (g.kh - 1) * (*dilation);
                const int64_t haloInW = isTiled ? (actualColW + (g.kw - 1) * (*dilation)) : actualColW;
                const uint64_t taskFixed =
                    static_cast<uint64_t>(g.kw) * 384 + static_cast<uint64_t>(kernel) * 48 + (isTiled ? 1536 : 768);
                const uint64_t work = static_cast<uint64_t>(g.kw) * inH * haloInW +
                                      static_cast<uint64_t>(kernel) * rows * actualColW / 6 + taskFixed;
                uint64_t score = static_cast<uint64_t>(waves) * work;
                if (tasks > cores)
                    score = score * 85 / 100;
                if (score < outScore) {
                    outScore = score;
                    outRows = rows;
                }
            }
            return outRows > 0;
        };
        int64_t bestWidth = 0, bestRows = 0, bestCols = 1;
        bool bestTiled = false;
        uint64_t bestScore = UINT64_MAX;
        const int64_t pitch = (g.ow + block - 1) / block * block;
        if (tryMode(pitch, 1, false, bestRows, bestScore)) {
            bestWidth = pitch;
            bestCols = 1;
            bestTiled = false;
        }
        if (g.ow >= 64) {
            for (const int64_t candW : {int64_t(128), int64_t(64), int64_t(32)}) {
                if (candW >= g.ow)
                    continue;
                const int64_t cols = (g.ow - 1) / candW + 1;
                int64_t tRows = 0;
                uint64_t tScore = UINT64_MAX;
                if (!tryMode(candW, cols, true, tRows, tScore))
                    continue;
                const uint64_t threshold = bestRows > 0 ? (bestScore * 80 / 100) : UINT64_MAX;
                if (tScore < threshold) {
                    bestWidth = candW;
                    bestRows = tRows;
                    bestCols = cols;
                    bestTiled = true;
                    bestScore = tScore;
                }
            }
        }
        if (bestRows > 0) {
            data->layoutMode = bestTiled ? DwLayout::kTiledWindow : DwLayout::kWholeWindow;
            data->layoutWidth = bestWidth;
            data->layoutHeight = bestRows;
            data->tileRows = bestRows;
            data->tileWidth = bestRows * bestWidth;
            data->tilesPerRow = bestCols;
            data->taskCount = planes * ((g.oh - 1) / bestRows + 1) * bestCols;
            workspace[0] = 0;
            context->SetBlockDim(static_cast<uint32_t>(std::min(cores, data->taskCount)));
            context->SetTilingKey(halfInput ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_PIPELINED_WINDOWS_HALF)
                                            : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_PIPELINED_WINDOWS_FLOAT));
            return true;
        }
    }
    // 通用稀疏窗口在最后分派处复用同一套 UB 布局与按 tap 有序归约。
    if (TryTilingGroupWindow(ctx))
        return true;
    // 全合法形状通用兜底（SCH_MODE_0 / SCH_MODE_1，若上面已设子模式则保留之）
    if (data->layoutMode == DwLayout::kDefault) {
        // 平面不足时沿输出行切分，限制小图的并发开销。
        const uint64_t fbOutE = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c) * static_cast<uint64_t>(g.oh) *
                                static_cast<uint64_t>(g.ow);
        const uint64_t fbMacs = fbOutE * static_cast<uint64_t>(g.kh) * static_cast<uint64_t>(g.kw);
        if (data->tilesPerRow == 1 && data->tileRows > 4 && data->taskCount < cores && fbOutE >= 16384ULL &&
            fbMacs >= DwPolicy::kCubeEntryMacs) {
            const int64_t wantGroups = (cores + g.n * g.c - 1) / (g.n * g.c);
            const int64_t balRows = std::max<int64_t>(4, (g.oh + wantGroups - 1) / wantGroups);
            if (balRows < data->tileRows) {
                data->tileRows = balRows;
                data->taskCount = g.n * g.c * ((g.oh - 1) / balRows + 1);
                const int64_t balNeed = std::max<int64_t>(g.ow, balRows * std::max(outputStride, inputStride));
                int64_t balCap = data->tileWidth;
                while (balCap > 16 && balCap / 2 >= balNeed)
                    balCap /= 2;
                data->tileWidth = balCap;
            }
        }
        data->layoutWidth = 0;
        data->layoutHeight = 0;
    }
    workspace[0] = 0;
    context->SetBlockDim(static_cast<uint32_t>(std::min(cores, data->taskCount)));
    context->SetTilingKey(halfInput ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_0)
                                    : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_1));
    return true;
}
} // namespace optiling
#endif
