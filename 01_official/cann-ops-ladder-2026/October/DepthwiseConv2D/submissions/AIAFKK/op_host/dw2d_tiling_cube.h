/*!
 * \file dw2d_tiling_cube.h
 * \brief 估算 Toeplitz 权重和输入行带在 L1、L0 和 UB 中的占用，确定合批数和矩阵分块。
 */

#ifndef DW2D_TILING_CUBE_H
#define DW2D_TILING_CUBE_H
#include "dw2d_tiling_vec.h"

namespace optiling
{
// K5 下采样按行组打包权重。完整的输出分形、足够的批次行数可摊薄启动成本。
// 掩码随核列编译，通道数足以覆盖 Cube 时可摊薄打包成本。
static inline bool PreferHalfDownsampleCube(const Dw2dTilingCtx& ctx)
{
    const auto& g = ctx.g;
    if (ctx.desc->GetDataType() != ge::DT_FLOAT16 || g.kh != 5 || g.kw != 5 || *ctx.stride != 2 || *ctx.pad != 2 ||
        *ctx.dilation != 1 || g.ow < 32 || g.ow % 16 != 0 || g.w % 16 != 0 || g.n < 2 ||
        (g.oh < 128 && g.n < (128 + g.oh - 1) / g.oh))
        return false;
    const int64_t cubeCores = ctx.hardware->GetCoreNumAic();
    return cubeCores > 0 && g.c >= cubeCores;
}

static inline bool PreferHalfAicOnlyCube(const Dw2dTilingCtx& ctx)
{
    const auto& g = ctx.g;
    if (ctx.desc->GetDataType() != ge::DT_FLOAT16 || *ctx.dilation != 1 || (*ctx.stride != 1 && *ctx.stride != 2) ||
        g.kh != g.kw || g.kh < 3 || g.kh > 7 || *ctx.pad < 0 || *ctx.pad > 3 || g.w < 32 || (g.w % 16) != 0 ||
        g.ow < 16 || g.oh < 16 || g.h > 1024 || g.w > 1024 || g.ow > 1024)
        return false;
    const int64_t aicCores = ctx.hardware->GetCoreNumAic();
    if (aicCores < 1)
        return false;
    const uint64_t totalPlanes = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c);
    const uint64_t taps = static_cast<uint64_t>(g.kh) * static_cast<uint64_t>(g.kw);
    const uint64_t totalMacs = totalPlanes * static_cast<uint64_t>(g.oh) * static_cast<uint64_t>(g.ow) * taps;
    if (*ctx.stride == 1) {
        if (g.kh == 3) {
            return (totalPlanes >= 64ULL && totalMacs >= DwPolicy::kCubeEntryMacs) ||
                   (totalPlanes >= 32ULL && totalMacs >= DwPolicy::kSparsePlaneMacs);
        }
        if (g.kh == 5)
            return (totalPlanes >= 32ULL && totalMacs >= DwPolicy::kCubeEntryMacs);
        return (totalPlanes >= 16ULL && totalMacs >= DwPolicy::kCubeEntryMacs);
    }
    return (g.w >= 64 && g.ow >= 32 && totalPlanes >= 64ULL && totalMacs >= DwPolicy::kCubeEntryMacs);
}

static inline bool PreferFloatAicOnlyCube(const Dw2dTilingCtx& ctx)
{
    const auto& g = ctx.g;
    if (ctx.desc->GetDataType() != ge::DT_FLOAT || *ctx.dilation != 1 || (*ctx.stride != 1 && *ctx.stride != 2) ||
        g.kh != g.kw || (g.kh != 3 && g.kh != 5 && g.kh != 7) || *ctx.pad != (g.kh / 2) || g.w < 48 || (g.w % 8) != 0 ||
        g.ow < 16 || g.oh < 16 || g.h > 1024 || g.w > 1024 || g.ow > 1024)
        return false;
    const int64_t aicCores = ctx.hardware->GetCoreNumAic();
    if (aicCores < 1)
        return false;
    const uint64_t totalPlanes = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c);
    const uint64_t taps = static_cast<uint64_t>(g.kh) * static_cast<uint64_t>(g.kw);
    const uint64_t totalMacs = totalPlanes * static_cast<uint64_t>(g.oh) * static_cast<uint64_t>(g.ow) * taps;
    if (*ctx.stride == 2) {
        return (g.ow >= 24 && totalPlanes >= 192ULL && totalMacs >= DwPolicy::kFloatNarrowMacs);
    }
    if (g.kh == 3) {
        const uint64_t fp32InBytes = totalPlanes * static_cast<uint64_t>(g.h * g.w) * 4ULL;
        return (fp32InBytes >= 1ULL * 1024ULL * 1024ULL) && (totalPlanes >= 64ULL);
    }
    return (totalPlanes >= 32ULL && totalMacs >= DwPolicy::kSparsePlaneMacs);
}

// 只在片上各级缓冲和工作区都能容纳候选分块时下发矩阵键。
static inline bool TryTilingCubeToeplitz(Dw2dTilingCtx& ctx, bool preferHalfDownsample = false,
                                         bool allowWideAccumulator = true, bool requireAicOnly = false)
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
    // Unified Contiguous Block-Banded Toeplitz Cube Engine (LeanHalf & CubeV2, FP16 & native FP32):
    // Direct Nd2Nz for aligned-W; AIV Gather -> L2 NZ wsX staging for unaligned-W + continuous cross-channel pipeline.
    {
        const int64_t aicCores = hardware.GetCoreNumAic();
        uint64_t l1Size = 0, l0aSize = 0, l0bSize = 0, l0cSize = 0;
        hardware.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size);
        hardware.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, l0aSize);
        hardware.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, l0bSize);
        hardware.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0cSize);
        const bool halfT = (desc->GetDataType() == ge::DT_FLOAT16);
        const uint64_t elemBytes = halfT ? 2ULL : 4ULL;
        const uint64_t ioBytes = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c) *
                                 (static_cast<uint64_t>(g.h) * static_cast<uint64_t>(g.w) +
                                  static_cast<uint64_t>(g.oh) * static_cast<uint64_t>(g.ow)) *
                                 elemBytes;
        uint64_t l2Bytes = 0;
        hardware.GetCoreMemSize(platform_ascendc::CoreMemType::L2, l2Bytes);
        // 输入输出总量超过 L2 容量时，让流式输入绕开 L2，保留输出写合并。
        data->streamCubeInput = (l2Bytes != 0 && ioBytes >= l2Bytes) ? 1U : 0U;
        const int64_t C0 = halfT ? 16 : 8;
        const int64_t fracB = 16 * C0;
        const int64_t taps = g.kh * g.kw;
        const uint64_t totalMacs = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c) *
                                   static_cast<uint64_t>(g.oh) * static_cast<uint64_t>(g.ow) *
                                   static_cast<uint64_t>(taps);
        auto floorDivC0 = [&](int64_t v) -> int64_t {
            if (C0 == 16)
                return v >= 0 ? (v / 16) : -((-v + 15) / 16);
            return v >= 0 ? (v / 8) : -((-v + 7) / 8);
        };
        const bool alignedW = (g.w % C0 == 0);
        const bool enoughMFp16 = (g.n * g.oh >= 16);
        const bool enoughMFp32 = (g.n * g.oh >= 24) || (taps >= 49 && g.n * g.oh >= 16);
        const bool enoughW = (g.w >= 24 && g.ow >= 24);
        const bool wideK3 = (g.w >= 48 && g.h * g.w >= 2048);
        const uint64_t totalPlanes = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c);
        const bool enoughNcFp16 = (totalPlanes >= 64ULL) || (totalMacs >= DwPolicy::kWidePlaneMacs && g.h >= 256);
        // FP16 根据滤波器面积和宽度判断能否摊薄矩阵打包开销。
        const bool fp16Aligned =
            preferHalfDownsample ||
            (halfT && alignedW && enoughMFp16 && enoughW && enoughNcFp16 &&
             (((*stride == 1) && ((taps >= 49 && totalMacs >= DwPolicy::kFoldTwoMacs) ||
                                  (taps >= 25 && totalMacs >= DwPolicy::kMediumFilterMacs) ||
                                  (wideK3 && g.w <= 256 && totalMacs >= DwPolicy::kWideK3Macs) ||
                                  (wideK3 && g.w <= 512 && totalMacs >= DwPolicy::kWidePlaneMacs) ||
                                  (wideK3 && *pad == 0 && totalMacs >= DwPolicy::kValidPaddingMacs))) ||
              ((*stride == 2) && g.w >= 64 && totalPlanes >= 64ULL && totalMacs >= DwPolicy::kLeanStrideTwoMacs)));
        // FP32 分开估计连续卷积和下采样的矩阵利用率。
        const bool enoughNcFp32 =
            (totalPlanes >= 64ULL) || (taps >= 25 && totalMacs >= DwPolicy::kLargePlaneMacs && g.h >= 256);
        const uint64_t fp32InBytes = totalPlanes * static_cast<uint64_t>(g.h * g.w) * 4ULL;
        const bool fp32Aligned =
            (preferHalfDownsample && !halfT) ||
            ((!halfT) && alignedW && enoughMFp32 && enoughW && enoughNcFp32 &&
             (((*stride == 1) && ((taps == 25 && (totalMacs >= DwPolicy::kBatchFilterMacs ||
                                                  (g.n >= 2 && totalMacs >= DwPolicy::kMediumFilterMacs))) ||
                                  (taps > 25 && totalMacs >= DwPolicy::kLargeFilterMacs))) ||
              ((*stride == 1) && (taps == 9) && (*pad == 1) && g.w >= 32 && g.w <= 256 && (g.w % 8 == 0) &&
               fp32InBytes >= 1ULL * 1024ULL * 1024ULL && !(g.n == 1 && g.w >= 256)) ||
              ((*stride == 2) && (taps >= 25) && g.w >= 64 && totalPlanes >= 64ULL &&
               totalMacs >= DwPolicy::kDownsampleMacs) ||
              ((*stride == 2) && (taps == 9) && g.w >= 64 && (g.ow % 8 == 0) && (g.w >= 96 || g.n * g.oh >= 256) &&
               totalPlanes >= 64ULL && totalMacs >= DwPolicy::kDownsampleMacs)));
        const bool fp16Staged = halfT && (*stride == 1) && (!alignedW) && enoughMFp16 && enoughW &&
                                (totalPlanes >= 64ULL) &&
                                (g.h * g.w >= 1024 || totalPlanes >= 512ULL || totalMacs >= DwPolicy::kWideK3Macs) &&
                                ((taps >= 9 && totalMacs >= DwPolicy::kMediumFilterMacs) ||
                                 (taps >= 25 && totalMacs >= DwPolicy::kFoldTwoMacs));
        // 行宽未对齐时，直接搬运可能产生多个短突发。
        // 非对齐宽保持 AIV stagedX (wsX 32B 对齐 L2 满带宽) 或纯 AIV 路径。
        const bool fp16UnalS2 = false;
        const bool fp32Staged = (!halfT) && (*stride == 1) && (!alignedW) && enoughMFp32 && enoughW &&
                                (totalPlanes >= 64ULL) && (taps >= 25 && totalMacs >= DwPolicy::kWideK3Macs);
        // 窄图或非 Cube 候选的 stride=2 保留在纯 AIV 高吞吐路径；宽 16-对齐/非对齐可直入 L1 的 FP16 S2 与 FP32 K5/K7 S2 直接流向 LeanHalf/CubeV2。
        const bool cubeS2Claim = (halfT && (fp16Aligned || fp16UnalS2)) || (!halfT && fp32Aligned);
        const bool halfS2 = halfT && !cubeS2Claim && *stride == 2 && *dilation == 1 && *pad == g.kh / 2 &&
                            g.kh == g.kw && (g.kh == 3 || g.kh == 5) && g.h >= 8 && g.w >= 32 && g.w <= 256;
        const bool narrowHalf = g.w <= 32 || (g.w % 16 != 0) || totalPlanes < 64ULL;
        // RowFold2-S2 (layoutMode=35 -> TOEPLITZ_LEAN_1_1_HALF): W%16==8, S=2, K=3, P=1 2行折叠为 2*W 32B对齐 Direct Nd2Nz + 1-MAD 全宽 Cube。
        if (!requireAicOnly && data->layoutMode == DwLayout::kDefault && halfT && *stride == 2 && *dilation == 1 &&
            g.kh == 3 && g.kw == 3 && *pad == 1 && g.n >= 2 && g.w >= 40 && g.w <= 72 && (g.w % 16) == 8 && g.h >= 8 &&
            (g.h % 2) == 0 && g.h * g.w <= DwLimit::kMaxField16 && g.c >= 16 && totalPlanes >= 64ULL &&
            totalMacs >= DwPolicy::kDownsampleFoldMacs && aicCores >= 1 && l1Size >= DwLimit::kMinCubeL1Bytes &&
            l0aSize >= DwLimit::kCubeBankBytes && l0bSize >= DwLimit::kCubeBankBytes &&
            l0cSize >= DwLimit::kMinCubeL0cBytes && ub >= 128ULL * 1024ULL) {
            const int64_t rfH2 = g.h / 2;
            const int64_t rfOhPad2 = ((rfH2 + 15) / 16) * 16;
            const int64_t rfW2 = g.w * 2;
            const int64_t rfWC1 = rfW2 / 16;
            const int64_t rfK = rfW2 * 2;
            const int64_t rfOwC1 = (g.ow + 15) / 16;
            const int64_t rfWFrac = (rfK / 16) * rfOwC1;
            const uint64_t rfWMatB = static_cast<uint64_t>(rfWFrac) * 512ULL;
            const uint64_t l1Lim = (l1Size > 32768ULL) ? (l1Size - 32768ULL) : DwLimit::kFallbackL1Bytes;
            if ((rfOhPad2 - rfH2) <= 15 && rfWMatB <= DwLimit::kFoldWeightBudgetBytes && 2ULL * rfWMatB <= l0bSize) {
                int64_t rfMaxB = 0;
                // 优先增加每次矩阵乘的有效行数，再评估双缓冲。
                for (int64_t candB = std::min<int64_t>(g.n, 4); candB >= 1; --candB) {
                    if ((g.n % candB) != 0)
                        continue;
                    const uint64_t l0aB = static_cast<uint64_t>(candB * rfOhPad2 * rfK) * 2ULL;
                    const uint64_t l0cHalf = static_cast<uint64_t>(candB * rfOhPad2 * rfOwC1 * 16) * 4ULL;
                    const uint64_t l1InSlot =
                        ((static_cast<uint64_t>(candB * rfWC1 * rfH2) * 32ULL + 511ULL) / 512ULL) * 512ULL;
                    if (candB * rfH2 <= 16383 && candB * rfOhPad2 <= 8192 && l0aB <= l0aSize &&
                        2ULL * l0cHalf <= l0cSize && 2ULL * l1InSlot + 2ULL * rfWMatB + 8192ULL <= l1Lim) {
                        rfMaxB = candB;
                        break;
                    }
                }
                if (rfMaxB >= 1) {
                    int64_t rfBc = g.n;
                    const int64_t origMaxP = ((g.c + aicCores - 1) / aicCores) * g.n;
                    int64_t bestMaxP = origMaxP;
                    for (int64_t candBc = g.n - 1; candBc >= rfMaxB; --candBc) {
                        if ((g.n % candBc) != 0)
                            continue;
                        const int64_t t = g.c * (g.n / candBc);
                        const int64_t mp = ((t + aicCores - 1) / aicCores) * candBc;
                        if (mp < bestMaxP) {
                            bestMaxP = mp;
                            rfBc = candBc;
                        }
                    }
                    if ((origMaxP - bestMaxP) * 20 < origMaxP)
                        rfBc = g.n;
                    int64_t rfBWave = std::min<int64_t>(rfBc, rfMaxB);
                    while (rfBWave > 1 && (rfBc % rfBWave) != 0)
                        --rfBWave;
                    const int64_t rfBg = g.n / rfBc;
                    const uint64_t rfTasks = static_cast<uint64_t>(g.c) * static_cast<uint64_t>(rfBg);
                    const uint64_t rfBlkNum = std::min<uint64_t>(static_cast<uint64_t>(aicCores), rfTasks);
                    const int64_t rfMaxT = static_cast<int64_t>((rfTasks + rfBlkNum - 1ULL) / rfBlkNum);
                    const int64_t rfMaxCh = (rfBg == 1) ? rfMaxT : (1 + (rfMaxT - 1 + rfBg - 1) / rfBg);
                    const uint64_t rfBiasZoneB =
                        (((static_cast<uint64_t>(rfMaxCh) * 64ULL) + 511ULL) / 512ULL) * 512ULL;
                    const uint64_t rfWZoneB = (((static_cast<uint64_t>(rfMaxCh) * rfWMatB) + 511ULL) / 512ULL) * 512ULL;
                    const uint64_t rfPerBlkB = rfBiasZoneB + rfWZoneB;
                    const uint64_t rfWUbB =
                        (((static_cast<uint64_t>(rfMaxCh) * 9ULL + 15ULL) / 16ULL) * 32ULL) +
                        (data->hasBias ? (((static_cast<uint64_t>(rfMaxCh) + 7ULL) / 8ULL) * 32ULL) : 0ULL);
                    const uint64_t rfAivUb = 2ULL * rfWMatB + 128ULL + rfWUbB + 4096ULL;
                    if (rfMaxCh >= 1 && rfAivUb <= ub && rfBlkNum * rfPerBlkB <= 32ULL * 1024ULL * 1024ULL) {
                        const uint64_t sysWs = static_cast<uint64_t>(hardware.GetLibApiWorkSpaceSize());
                        data->layoutMode = DwLayout::kFoldStrideTwo;
                        data->layoutWidth = rfBc;
                        data->layoutHeight = rfBWave;
                        data->tilesPerRow = 1;
                        data->tileRows = g.oh;
                        data->tileWidth = PackCubeMemInfo(ub, l1Size, l0bSize);
                        data->taskCount = rfTasks;
                        workspace[0] = static_cast<size_t>(sysWs + rfBlkNum * rfPerBlkB + 4096ULL);
                        context->SetBlockDim(static_cast<uint32_t>(rfBlkNum));
                        context->SetTilingKey(GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_TOEPLITZ_LEAN_1_1_HALF));
                        return true;
                    }
                }
            }
        }
        if (halfS2 && narrowHalf && TryTilingC16StridedHalf(ctx, true))
            return true;
        // RowFold112 3-MAD 全宽引擎 (layoutMode=36 -> TOEPLITZ_LEAN_1_1_HALF)：
        // 覆盖 W=28 K=3/5 (RowFold4 -> W4=112, K=176/240) 与 W=56 K=3 (RowFold2 -> W2=112, K=240)：
        // 仅传 16/22/38 个唯一非零分形，AIV 单条 Gather 打包，AIC 2x24KiB L0A Ping-Pong + 早释放 L0B + 零 PIPE_M 屏障。
        if (!requireAicOnly && data->layoutMode == DwLayout::kDefault && halfT && *stride == 1 && *dilation == 1 &&
            g.kh == g.kw && *pad == g.kh / 2 && g.h * g.w <= DwLimit::kMaxField16 && g.c >= 16 &&
            totalPlanes >= 64ULL &&
            ((g.w == 28 && (g.kh == 3 || g.kh == 5) && g.h >= 16 && (g.h % 4) == 0 && g.n >= 4 &&
              totalMacs >= DwPolicy::kDownsampleMacs) ||
             (g.w == 56 && g.kh == 3 && g.h >= 16 && (g.h % 2) == 0 && totalMacs >= DwPolicy::kFoldTwoMacs)) &&
            aicCores >= 1 && l1Size >= DwLimit::kMinCubeL1Bytes && l0aSize >= DwLimit::kCubeBankBytes &&
            l0bSize >= DwLimit::kCubeBankBytes && l0cSize >= DwLimit::kMinCubeL0cBytes && ub >= 160ULL * 1024ULL) {
            const int64_t rfFold = (g.w == 28) ? 4 : 2;
            const int64_t rfHf = g.h / rfFold;
            const int64_t rfOhPad = ((rfHf + 15) / 16) * 16;
            const int64_t rfMaxKGrp = (g.w == 28 && g.kh == 3) ? 64 : 96;
            const int64_t rfWsFr = (g.w == 28) ? ((g.kh == 3) ? 29 : 45) : 23;
            const uint64_t rfWMatB = static_cast<uint64_t>(rfWsFr) * 512ULL;
            const uint64_t l1Lim = (l1Size > 32768ULL) ? (l1Size - 32768ULL) : DwLimit::kFallbackL1Bytes;
            if ((rfOhPad - rfHf + 1) <= 15) {
                int64_t rfMaxB = 0;
                const int64_t bCap = (rfFold == 4) ? 8 : 4;
                for (int64_t candB = std::min<int64_t>(g.n, bCap); candB >= 1; --candB) {
                    if ((g.n % candB) != 0)
                        continue;
                    const uint64_t mCur = static_cast<uint64_t>(candB * rfOhPad);
                    const uint64_t l0a2 = 2ULL * mCur * static_cast<uint64_t>(rfMaxKGrp) * 2ULL;
                    const uint64_t l0c2 = 2ULL * mCur * 112ULL * 4ULL;
                    const uint64_t l1InSlot =
                        ((static_cast<uint64_t>(candB * 7 * rfHf) * 32ULL + 511ULL) / 512ULL) * 512ULL;
                    if (mCur <= 128ULL && candB * rfHf <= 16383 && l0a2 <= l0aSize && l0c2 <= l0cSize &&
                        2ULL * l1InSlot + 2ULL * rfWMatB + 8192ULL <= l1Lim) {
                        rfMaxB = candB;
                        break;
                    }
                }
                if (rfMaxB >= 1) {
                    int64_t rfBc = g.n;
                    const int64_t origMaxP = ((g.c + aicCores - 1) / aicCores) * g.n;
                    int64_t bestMaxP = origMaxP;
                    for (int64_t candBc = g.n - 1; candBc >= rfMaxB; --candBc) {
                        if ((g.n % candBc) != 0)
                            continue;
                        const int64_t t = g.c * (g.n / candBc);
                        const int64_t mp = ((t + aicCores - 1) / aicCores) * candBc;
                        if (mp < bestMaxP) {
                            bestMaxP = mp;
                            rfBc = candBc;
                        }
                    }
                    if ((origMaxP - bestMaxP) * 20 < origMaxP)
                        rfBc = g.n;
                    int64_t rfBWave = std::min<int64_t>(rfBc, rfMaxB);
                    while (rfBWave > 1 && (rfBc % rfBWave) != 0)
                        --rfBWave;
                    const int64_t rfBg = g.n / rfBc;
                    const uint64_t rfTasks = static_cast<uint64_t>(g.c) * static_cast<uint64_t>(rfBg);
                    const uint64_t rfBlkNum = std::min<uint64_t>(static_cast<uint64_t>(aicCores), rfTasks);
                    const int64_t rfMaxT = static_cast<int64_t>((rfTasks + rfBlkNum - 1ULL) / rfBlkNum);
                    const int64_t rfMaxCh = (rfBg == 1) ? rfMaxT : (1 + (rfMaxT - 1 + rfBg - 1) / rfBg);
                    const uint64_t rfBiasZoneB =
                        (((static_cast<uint64_t>(rfMaxCh) * 64ULL) + 511ULL) / 512ULL) * 512ULL;
                    const uint64_t rfWZoneB = (((static_cast<uint64_t>(rfMaxCh) * rfWMatB) + 511ULL) / 512ULL) * 512ULL;
                    const uint64_t rfPerBlkB = rfBiasZoneB + rfWZoneB;
                    const uint64_t rfWStr = (g.kh == 5) ? 32ULL : 16ULL;
                    const uint64_t rfAivUb = 2ULL * rfWMatB + static_cast<uint64_t>(rfWsFr - 7) * 256ULL * 7ULL +
                                             static_cast<uint64_t>(rfMaxCh) * (rfWStr * 2ULL + 4ULL) + 8192ULL;
                    if (rfMaxCh >= 1 && rfAivUb <= ub && rfBlkNum * rfPerBlkB <= 32ULL * 1024ULL * 1024ULL) {
                        const uint64_t sysWs = static_cast<uint64_t>(hardware.GetLibApiWorkSpaceSize());
                        data->layoutMode = DwLayout::kFoldTo112;
                        data->layoutWidth = rfBc;
                        data->layoutHeight = rfBWave;
                        data->tilesPerRow = 1;
                        data->tileRows = g.oh;
                        data->tileWidth = PackCubeMemInfo(ub, l1Size, l0bSize);
                        data->taskCount = rfTasks;
                        workspace[0] = static_cast<size_t>(sysWs + rfBlkNum * rfPerBlkB + 4096ULL);
                        context->SetBlockDim(static_cast<uint32_t>(rfBlkNum));
                        context->SetTilingKey(GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_TOEPLITZ_LEAN_1_1_HALF));
                        return true;
                    }
                }
            }
        }
        // RowFold2 (layoutMode=34 -> TOEPLITZ_LEAN_1_1_HALF): 2行折叠将 W%16==8 变为 2*W 32B对齐 Direct Nd2Nz + B-Stack M<=128 + 5-Slot零重载L0A + 双缓冲L0B/L0C Cube。
        if (data->layoutMode == DwLayout::kDefault && halfT && *stride == 1 && *dilation == 1 && g.kh == g.kw &&
            (g.kh == 3 || g.kh == 5) && *pad == g.kh / 2 && g.w >= 40 && (g.w % 16) == 8 && g.h >= 16 &&
            (g.h % 2) == 0 && g.h * g.w <= DwLimit::kMaxField16 && g.c >= 16 && totalPlanes >= 64ULL &&
            totalMacs >= DwPolicy::kFoldTwoMacs && aicCores >= 1 && l1Size >= DwLimit::kMinCubeL1Bytes &&
            l0aSize >= DwLimit::kCubeBankBytes && l0bSize >= DwLimit::kCubeBankBytes &&
            l0cSize >= DwLimit::kMinCubeL0cBytes && ub >= 128ULL * 1024ULL) {
            const int64_t rfM = (g.w - 8) / 16;
            const int64_t rfWC1 = 2 * rfM + 1;
            const int64_t rfH2 = g.h / 2;
            const int64_t rfOhPad2 = ((rfH2 + 15) / 16) * 16;
            if (rfM >= 2 && (rfWC1 % 3) != 0 && (rfOhPad2 - rfH2) <= 15) {
                const uint64_t l1Lim = (l1Size > 32768ULL) ? (l1Size - 32768ULL) : DwLimit::kFallbackL1Bytes;
                int64_t rfMaxB = 0;
                // W==56 (rfWC1==7) 且双套 5-Slot L0A (10槽) 能装入 64KiB L0A 时优先选 bWave=2，减少单缓冲 L0A 跨波 M_MTE1 气泡。
                const bool preferDbl5L0a = (rfWC1 == 7) && ((g.n % 2) == 0) &&
                                           (10ULL * 2ULL * static_cast<uint64_t>(rfOhPad2) * 48ULL * 2ULL <= l0aSize);
                const int64_t maxCandB = preferDbl5L0a ? 2 : std::min<int64_t>(g.n, 4);
                for (int64_t candB = maxCandB; candB >= 1; --candB) {
                    const uint64_t fullL0aB = static_cast<uint64_t>(rfWC1 * candB * rfOhPad2) * 48ULL * 2ULL;
                    const uint64_t minSlots = (rfWC1 == 7 && fullL0aB > l0aSize) ? 5ULL : static_cast<uint64_t>(rfWC1);
                    const uint64_t l0aB = minSlots * static_cast<uint64_t>(candB * rfOhPad2) * 48ULL * 2ULL;
                    const uint64_t l0bB = 60ULL * 512ULL;
                    const uint64_t l0cHalf = static_cast<uint64_t>(candB * rfWC1 * rfOhPad2) * 64ULL;
                    const uint64_t l1InSlot =
                        ((static_cast<uint64_t>(candB * rfWC1 * rfH2) * 32ULL + 511ULL) / 512ULL) * 512ULL;
                    const uint64_t l1WSlot = 16384ULL + 64ULL;
                    if (candB * rfH2 <= 16383 && candB * rfOhPad2 <= 8192 && l0aB <= l0aSize && l0bB <= l0bSize &&
                        2ULL * l0cHalf <= l0cSize && 2ULL * l1InSlot + 2ULL * l1WSlot + 8192ULL <= l1Lim) {
                        rfMaxB = candB;
                        break;
                    }
                }
                if (rfMaxB >= 1) {
                    // 尾核负载均衡：在不缩小 B-Stack 批量 (candBc >= rfMaxB) 的前提下选取瓶颈核平面数最小的整除 batchChunk
                    int64_t rfBc = g.n;
                    const int64_t origMaxP = ((g.c + aicCores - 1) / aicCores) * g.n;
                    int64_t bestMaxP = origMaxP;
                    for (int64_t candBc = g.n - 1; candBc >= rfMaxB; --candBc) {
                        if ((g.n % candBc) != 0)
                            continue;
                        const int64_t t = g.c * (g.n / candBc);
                        const int64_t mp = ((t + aicCores - 1) / aicCores) * candBc;
                        if (mp < bestMaxP) {
                            bestMaxP = mp;
                            rfBc = candBc;
                        }
                    }
                    if ((origMaxP - bestMaxP) * 20 < origMaxP)
                        rfBc = g.n;
                    int64_t rfBWave = std::min<int64_t>(rfBc, rfMaxB);
                    while (rfBWave > 1 && (rfBc % rfBWave) != 0)
                        --rfBWave;
                    const int64_t rfBg = g.n / rfBc;
                    const uint64_t rfTasks = static_cast<uint64_t>(g.c) * static_cast<uint64_t>(rfBg);
                    const uint64_t rfBlkNum = std::min<uint64_t>(static_cast<uint64_t>(aicCores), rfTasks);
                    const int64_t rfMaxT = static_cast<int64_t>((rfTasks + rfBlkNum - 1ULL) / rfBlkNum);
                    const int64_t rfMaxCh = (rfBg == 1) ? rfMaxT : (1 + (rfMaxT - 1 + rfBg - 1) / rfBg);
                    const uint64_t rfBiasZoneB =
                        (((static_cast<uint64_t>(rfMaxCh) * 64ULL) + 511ULL) / 512ULL) * 512ULL;
                    const uint64_t rfWZoneB =
                        (((static_cast<uint64_t>(rfMaxCh) * 16384ULL) + 511ULL) / 512ULL) * 512ULL;
                    const uint64_t rfPerBlkB = rfBiasZoneB + rfWZoneB;
                    const uint64_t rfFbOw = static_cast<uint64_t>(((g.ow + 63) / 64) * 64);
                    const uint64_t rfWUbB =
                        (((static_cast<uint64_t>(rfMaxCh) * static_cast<uint64_t>(taps) + 15ULL) / 16ULL) * 32ULL) +
                        (data->hasBias ? (((static_cast<uint64_t>(rfMaxCh) + 7ULL) / 8ULL) * 32ULL) : 0ULL);
                    const uint64_t rfAivUb = 36864ULL + rfWUbB + rfFbOw * 6ULL + 4096ULL;
                    if (rfMaxCh >= 1 && rfAivUb <= ub && rfBlkNum * rfPerBlkB <= 32ULL * 1024ULL * 1024ULL) {
                        const uint64_t sysWs = static_cast<uint64_t>(hardware.GetLibApiWorkSpaceSize());
                        data->layoutMode = DwLayout::kFoldTwo;
                        data->layoutWidth = rfBc;
                        data->layoutHeight = rfBWave;
                        data->tilesPerRow = 1;
                        data->tileRows = g.oh;
                        data->tileWidth = PackCubeMemInfo(ub, l1Size, l0bSize);
                        data->taskCount = rfTasks;
                        workspace[0] = static_cast<size_t>(sysWs + rfBlkNum * rfPerBlkB + 4096ULL);
                        context->SetBlockDim(static_cast<uint32_t>(rfBlkNum));
                        context->SetTilingKey(GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_TOEPLITZ_LEAN_1_1_HALF));
                        return true;
                    }
                }
            }
        }
        const bool fp16Eligible = (fp16Aligned || fp16Staged || fp16UnalS2);
        const bool fp32Eligible = (fp32Aligned || fp32Staged);
        if (data->layoutMode == DwLayout::kDefault && (fp16Eligible || fp32Eligible) && aicCores >= 1 &&
            l1Size >= DwLimit::kMinCubeL1Bytes && l0aSize >= DwLimit::kCubeBankBytes && l0bSize >= 32768ULL &&
            l0cSize >= DwLimit::kMinCubeL0cBytes && g.kh >= 2 && g.kh <= 15 && g.kw >= 2 && g.kw <= 15 &&
            *stride >= 1 && *stride <= 4 && *dilation >= 1 && *dilation <= 4 && *pad >= 0 && *pad <= 15 && *pad < g.h &&
            *pad < g.w && *pad < (g.kw - 1) * (*dilation) + 1 && *pad < (g.kh - 1) * (*dilation) + 1 && g.h >= 6 &&
            g.w >= 8 && g.oh >= 4 && g.ow >= 8 && g.h <= 1024 && g.w <= 1024 && g.ow <= 1024 &&
            (15 * (*stride) + (*pad) + (g.kh - 1) * (*dilation)) <= 250) {
            const int64_t wC1 = (g.w + C0 - 1) / C0;
            const int64_t owC1 = (g.ow + 15) / 16;
            const int64_t relMin = floorDivC0(-(*pad));
            const int64_t relMax = floorDivC0(15 * (*stride) + (g.kw - 1) * (*dilation) - (*pad));
            const int64_t numSlots = relMax - relMin + 1;
            const int64_t wMatFrac = numSlots * g.kh;
            const uint64_t wMatBytes = static_cast<uint64_t>(wMatFrac) * 512ULL;
            // UF 握手可让 FP32 Cube 与 Fixpipe 共用一个 L0C 槽。单批次没有合批机会成本。
            const bool extendWideAccumulator = allowWideAccumulator && g.n == 1 && g.kh == 5 && g.kw == 5 && *pad == 2;
            const bool fp32SingleL0cUF =
                allowWideAccumulator && (!halfT) && alignedW && (*stride == 1) && (*dilation == 1) &&
                ((g.kh == 3 && g.kw == 3 && *pad == 1) || extendWideAccumulator) && ((g.oh & 15) == 0) && (wC1 >= 4) &&
                ((wC1 & 1) == 0) && (owC1 == (wC1 >> 1)) && (owC1 >= 12);
            const uint64_t l0cBudget = fp32SingleL0cUF ? l0cSize : (l0cSize / 2ULL);
            const int64_t l0cMaxM = static_cast<int64_t>(l0cBudget / (16ULL * sizeof(float)));
            const int64_t maxRowsRaw = (owC1 > 0) ? ((l0cMaxM / owC1) / 16 * 16) : 0;
            if (numSlots >= 1 && wMatFrac <= 128 && wMatBytes <= l0bSize && maxRowsRaw >= 16) {
                const bool dblW = (2ULL * wMatBytes <= l0bSize);
                const uint64_t wL1Bytes = (dblW ? 2ULL : 1ULL) * wMatBytes + 1024ULL;
                const int64_t singleMRowsCap = ((halfT || fp32SingleL0cUF) && (*stride == 1 || *stride == 2) &&
                                                *dilation == 1 && g.kh <= 7 && g.kw <= 7)
                                                   ? ((64 / g.kh) * 16)
                                                   : maxRowsRaw;
                int64_t tileRows = std::min({g.oh, maxRowsRaw, singleMRowsCap});
                if (tileRows < g.oh) {
                    tileRows = (tileRows / 16) * 16;
                    if (tileRows < 16)
                        tileRows = 16;
                }
                while (tileRows > 16) {
                    const int64_t maxInRows = (tileRows - 1) * (*stride) + (g.kh - 1) * (*dilation) + 1;
                    const uint64_t l1SlotBytes =
                        ((static_cast<uint64_t>(wC1 * maxInRows) * 32ULL + 511ULL) / 512ULL) * 512ULL;
                    const int64_t ohPad = ((tileRows + 15) / 16) * 16;
                    const uint64_t l0cSlotBytes = static_cast<uint64_t>(owC1 * ohPad) * 16ULL * sizeof(float);
                    if (maxInRows <= DwLimit::kMaxField12 && 2ULL * l1SlotBytes + wL1Bytes + 4096ULL <= l1Size &&
                        l0cSlotBytes <= l0cBudget)
                        break;
                    tileRows = ((tileRows / 2) / 16) * 16;
                    if (tileRows < 16)
                        tileRows = 16;
                }
                if (g.c * g.n < aicCores && tileRows > 16) {
                    while (tileRows > 16 && g.c * g.n * ((g.oh + tileRows - 1) / tileRows) < aicCores) {
                        const int64_t nextRows = ((tileRows / 2) / 16) * 16;
                        if (nextRows < 16 || nextRows < 4 * g.kh)
                            break;
                        tileRows = nextRows;
                    }
                }
                // 等量分配输出分形，避免最后一波只使用很小一部分 L0C。
                if (extendWideAccumulator && fp32SingleL0cUF && tileRows < g.oh) {
                    const int64_t groups = (g.oh + tileRows - 1) / tileRows;
                    tileRows = 16 * ((g.oh / 16 + groups - 1) / groups);
                }
                const int64_t maxInRows = (tileRows - 1) * (*stride) + (g.kh - 1) * (*dilation) + 1;
                const int64_t ohPad = ((tileRows + 15) / 16) * 16;
                const uint64_t l1MinBytes =
                    ((static_cast<uint64_t>(wC1 * maxInRows) * 32ULL + 511ULL) / 512ULL) * 512ULL;
                const uint64_t l0cMinBytes = static_cast<uint64_t>(owC1 * ohPad) * 16ULL * sizeof(float);
                const int64_t maxMySlots = (numSlots + 1) / 2;
                const uint64_t aivBaseUb = static_cast<uint64_t>(maxMySlots * fracB) * 4ULL +
                                           2ULL * static_cast<uint64_t>(maxMySlots * g.kh) * 512ULL +
                                           static_cast<uint64_t>(g.kh) * 64ULL + 512ULL +
                                           static_cast<uint64_t>(((g.ow + 63) / 64) * 64) * (halfT ? 6ULL : 4ULL) +
                                           DwLimit::kUbReserveBytes;
                if (maxInRows <= DwLimit::kMaxField12 && 2ULL * l1MinBytes + wL1Bytes + 4096ULL <= l1Size &&
                    l0cMinBytes <= l0cBudget && aivBaseUb <= ub) {
                    const int64_t rowGroups = (g.oh + tileRows - 1) / tileRows;
                    int64_t maxBWave = 1;
                    for (int64_t cand = g.n; cand >= 1; --cand) {
                        const uint64_t l1B =
                            ((static_cast<uint64_t>(cand * wC1 * maxInRows) * 32ULL + 511ULL) / 512ULL) * 512ULL;
                        const uint64_t l0cB = static_cast<uint64_t>(cand * owC1 * ohPad) * 16ULL * sizeof(float);
                        const bool l0cOk = fp32SingleL0cUF ? (l0cB <= l0cSize && cand == 1) : (2ULL * l0cB <= l0cSize);
                        if (2ULL * l1B + wL1Bytes + 4096ULL <= l1Size && l0cOk && cand * ohPad <= 8192 &&
                            cand * maxInRows <= 16383) {
                            maxBWave = cand;
                            break;
                        }
                    }
                    int64_t batchChunk = g.n;
                    int64_t rgChunk = rowGroups;
                    const bool needMoreParallel =
                        (g.c < aicCores) || (g.c < 2 * aicCores && totalMacs >= DwPolicy::kDownsampleMacs) ||
                        (g.c % aicCores != 0 && g.c < 4 * aicCores && g.n >= 2 && totalMacs >= DwPolicy::kFoldTwoMacs);
                    if (needMoreParallel) {
                        const int64_t targetTasks = (g.c < aicCores) ? aicCores : (2 * aicCores);
                        if (g.n > 1) {
                            const int64_t wantBg = (targetTasks + g.c - 1) / g.c;
                            batchChunk = std::max<int64_t>(1, (g.n + wantBg - 1) / wantBg);
                        }
                    }
                    if (rowGroups > 1) {
                        const int64_t bgCnt = (g.n + batchChunk - 1) / batchChunk;
                        const int64_t origTasks = g.c * bgCnt;
                        const int64_t origMaxRg = ((origTasks + aicCores - 1) / aicCores) * rowGroups;
                        int64_t bestRgChunk = rowGroups;
                        int64_t bestMaxRg = origMaxRg;
                        for (int64_t candRg = rowGroups - 1; candRg >= 1; --candRg) {
                            if (candRg > 1 && (rowGroups % candRg) != 0)
                                continue;
                            const int64_t rgg = rowGroups / candRg;
                            const int64_t t = origTasks * rgg;
                            const int64_t mRg = ((t + aicCores - 1) / aicCores) * candRg;
                            if (mRg < bestMaxRg) {
                                bestMaxRg = mRg;
                                bestRgChunk = candRg;
                            }
                        }
                        if ((origMaxRg - bestMaxRg) * 20 >= origMaxRg) {
                            rgChunk = bestRgChunk;
                        }
                    }
                    // Priority 1: Ultra-lean FP16 Toeplitz LeanHalf
                    //   - layoutMode=31: alignedW direct Nd2Nz + low-plane K=5/7 unaligned W>=48 (<=256 planes)
                    const bool directK57Unal = halfT && (!alignedW) && (*stride == 1) && (*dilation == 1) &&
                                               (g.kh >= 5 && g.kh <= 7 && g.kw >= 5 && g.kw <= 7) && (g.w >= 48) &&
                                               (totalPlanes <= 256ULL);
                    const bool leanDirect = alignedW || directK57Unal;
                    const bool leanStrideOk =
                        (*stride == 1) ||
                        (*stride == 2 && leanDirect && (rowGroups == 1 || (g.kh == 3 && g.kw == 3 && *pad == 1)));
                    const bool leanSymW =
                        (wC1 >= 2 && owC1 == wC1 && *stride == 1 && g.kh == g.kw && *pad == g.kh / 2 && numSlots == 3);
                    const bool leanL0bOk = leanSymW ? (4ULL * wMatBytes <= l0bSize) : (2ULL * wMatBytes <= l0bSize);
                    if (halfT && dblW && leanL0bOk && leanStrideOk && (*dilation == 1) && (g.kh <= 7) && (g.kw <= 7) &&
                        (numSlots >= 1 && numSlots <= 4) &&
                        (leanDirect || (rowGroups == 1 && wC1 <= 128 && numSlots <= 3))) {
                        int64_t leanBatchChunk = batchChunk;
                        while (leanBatchChunk > 1 && (g.n % leanBatchChunk) != 0)
                            --leanBatchChunk;
                        const int64_t tileOhPad = ((tileRows + 15) / 16) * 16;
                        const int64_t singleMCap = std::max<int64_t>(1, ((64 / g.kh) * 16) / tileOhPad);
                        int64_t leanBWave = std::min({leanBatchChunk, maxBWave, singleMCap});
                        while (leanBWave > 1 && (leanBatchChunk % leanBWave) != 0)
                            --leanBWave;
                        const int64_t leanRgGroups = (rowGroups + rgChunk - 1) / rgChunk;
                        const bool isSymGather =
                            leanDirect && (wC1 >= 2) && (g.kh == 7 && g.kw == 7 && *pad == 3 && numSlots == 3);
                        const uint64_t symTapsStride = 96ULL;
                        auto evalLeanMetaRg = [&](int64_t bc, int64_t rggCnt, int64_t& outBg, int64_t& outSub,
                                                  uint64_t& outTasks, uint64_t& outBlk, int64_t& outMaxCh,
                                                  uint64_t& outFlatWB, uint64_t& outUb) {
                            outBg = g.n / bc;
                            outSub = outBg * rggCnt;
                            outTasks = static_cast<uint64_t>(g.c) * static_cast<uint64_t>(outSub);
                            outBlk = std::min<uint64_t>(static_cast<uint64_t>(aicCores), outTasks);
                            const int64_t maxT = static_cast<int64_t>((outTasks + outBlk - 1ULL) / outBlk);
                            outMaxCh = (outSub == 1) ? maxT : (1 + (maxT - 1 + outSub - 1) / outSub);
                            const uint64_t flatRaw = static_cast<uint64_t>(outMaxCh) *
                                                     (isSymGather ? symTapsStride : static_cast<uint64_t>(taps));
                            const uint64_t flatW = ((flatRaw + 15ULL) / 16ULL) * 16ULL;
                            outFlatWB = flatW * 2ULL;
                            const uint64_t maxSubSl = (numSlots >= 3) ? 2ULL : 1ULL;
                            const uint64_t matUb =
                                static_cast<uint64_t>(outMaxCh) * maxSubSl * static_cast<uint64_t>(g.kh * 256) * 2ULL;
                            const uint64_t gIdxUb =
                                isSymGather ? (2ULL * static_cast<uint64_t>(g.kh * 256) * 4ULL) : 0ULL;
                            const uint64_t bBulkB = data->hasBias
                                                        ? (static_cast<uint64_t>(((outMaxCh + 7) / 8) * 8) * 4ULL +
                                                           static_cast<uint64_t>(outMaxCh) * 128ULL)
                                                        : 256ULL;
                            outUb = matUb + gIdxUb + outFlatWB + bBulkB + DwLimit::kUbReserveBytes;
                        };
                        auto evalLeanMeta = [&](int64_t bc, int64_t& outBg, int64_t& outSub, uint64_t& outTasks,
                                                uint64_t& outBlk, int64_t& outMaxCh, uint64_t& outFlatWB,
                                                uint64_t& outUb) {
                            evalLeanMetaRg(bc, leanRgGroups, outBg, outSub, outTasks, outBlk, outMaxCh, outFlatWB,
                                           outUb);
                        };
                        // Lossless batchChunk load-balancing: split batchChunk down to multiples of leanBWave (0 bWave loss!).
                        if (leanDirect && leanBatchChunk > leanBWave) {
                            const int64_t origT = g.c * (g.n / leanBatchChunk) * leanRgGroups;
                            const int64_t origW = ((origT + aicCores - 1) / aicCores) * (leanBatchChunk / leanBWave);
                            int64_t bestBc = leanBatchChunk, bestW = origW;
                            for (int64_t candBc = leanBatchChunk - leanBWave; candBc >= leanBWave;
                                 candBc -= leanBWave) {
                                if ((g.n % candBc) != 0)
                                    continue;
                                const int64_t t = g.c * (g.n / candBc) * leanRgGroups;
                                const int64_t w = ((t + aicCores - 1) / aicCores) * (candBc / leanBWave);
                                if (w < bestW) {
                                    int64_t tBg = 0, tSub = 0, tCh = 0;
                                    uint64_t tTasks = 0ULL, tBlk = 0ULL, tFW = 0ULL, tUb = 0ULL;
                                    evalLeanMeta(candBc, tBg, tSub, tTasks, tBlk, tCh, tFW, tUb);
                                    if (tCh >= 1 && tCh <= 32 && tFW <= 16384ULL && tUb <= ub) {
                                        bestW = w;
                                        bestBc = candBc;
                                    }
                                }
                            }
                            if ((origW - bestW) * 20 >= origW)
                                leanBatchChunk = bestBc;
                        }
                        // 按最慢核的平面数衡量拆分批次是否有益。
                        if (leanDirect && rowGroups == 1 && leanBatchChunk == 2 && leanBWave == 2 && tileOhPad >= 64 &&
                            (!leanSymW || g.w > 64) && (g.n % 2) == 0) {
                            const int64_t origP = ((g.c * (g.n / 2) + aicCores - 1) / aicCores) * 2;
                            const int64_t newP = (g.c * g.n + aicCores - 1) / aicCores;
                            if ((origP - newP) * 10 >= origP) {
                                int64_t tBg = 0, tSub = 0, tCh = 0;
                                uint64_t tTasks = 0ULL, tBlk = 0ULL, tFW = 0ULL, tUb = 0ULL;
                                evalLeanMeta(1, tBg, tSub, tTasks, tBlk, tCh, tFW, tUb);
                                if (tCh >= 1 && tCh <= 32 && tFW <= 16384ULL && tUb <= ub) {
                                    leanBatchChunk = 1;
                                    leanBWave = 1;
                                }
                            }
                        }
                        // ChMerge 20 核尾核负载均衡：限定 alignedW + SymK<=5 且 maxG>=3（紧凑 AIC_ONLY W=32/64 单批通道<=32/K 保留 bWave 堆叠走紧凑核）
                        const bool skipChMergeForCompactAic =
                            alignedW && rowGroups == 1 && leanSymW && (wC1 == 2 || wC1 == 4) &&
                            (*pad >= 1 && *pad <= 3) && (g.kh <= 7) && (l0bSize >= DwLimit::kCubeBankBytes) &&
                            (l1Size >= DwLimit::kMinCubeL1Bytes) && (((g.c + aicCores - 1) / aicCores) <= (32 / g.kh));
                        if (!skipChMergeForCompactAic && leanDirect && alignedW && rowGroups == 1 && leanSymW &&
                            (g.kh == 3 || g.kh == 5) && g.n >= 2 && g.h == g.oh && g.w == g.ow && (g.h & 15) == 0 &&
                            g.h >= 16 && g.h <= 64 && g.h * g.w <= DwLimit::kMaxField16 &&
                            (wC1 == 2 || (wC1 >= 4 && (wC1 % 3) != 0)) && g.c >= 2 * aicCores) {
                            int64_t oBg = 0, oSub = 0, oCh = 0;
                            uint64_t oTasks = 0ULL, oBlk = 0ULL, oFW = 0ULL, oUb = 0ULL;
                            evalLeanMeta(leanBatchChunk, oBg, oSub, oTasks, oBlk, oCh, oFW, oUb);
                            const int64_t origMaxP =
                                ((g.c * (g.n / leanBatchChunk) + aicCores - 1) / aicCores) * leanBatchChunk;
                            const int64_t maxChCap = std::max<int64_t>(4, oCh);
                            const uint64_t chL0bB = static_cast<uint64_t>((wC1 > 2 ? 7 : 4) * g.kh) * 512ULL;
                            const uint64_t btChB = (wC1 <= 4) ? 128ULL : 192ULL;
                            auto chMergeFits = [&](int64_t chCore) -> bool {
                                if (chCore < 3)
                                    return false;
                                const int64_t maxCand = std::min<int64_t>(chCore, 4);
                                for (int64_t candG = maxCand; candG >= 3; --candG) {
                                    const uint64_t mL0a =
                                        static_cast<uint64_t>(candG * g.h) * static_cast<uint64_t>(g.kh * 16) * 2ULL;
                                    const uint64_t mL0b = static_cast<uint64_t>(candG) * chL0bB;
                                    const uint64_t mL0c = static_cast<uint64_t>(candG * wC1 * g.h) * 64ULL;
                                    const uint64_t mBt = static_cast<uint64_t>(candG) * btChB;
                                    const uint64_t mL1S =
                                        ((static_cast<uint64_t>(candG * wC1 * g.h) * 32ULL + 511ULL) / 512ULL) * 512ULL;
                                    const uint64_t mL1T =
                                        2ULL * mL1S + static_cast<uint64_t>(chCore) * (wMatBytes + 64ULL) + 8192ULL;
                                    if (mL0a <= 32768ULL && mL0b <= l0bSize && mL0c <= DwLimit::kCubeBankBytes &&
                                        mBt <= 1024ULL && mL1T <= l1Size) {
                                        return true;
                                    }
                                }
                                return false;
                            };
                            if (chMergeFits(oCh)) {
                                int64_t bestBc = leanBatchChunk, bestP = origMaxP;
                                for (int64_t candBc = leanBatchChunk - 1; candBc >= 1; --candBc) {
                                    if ((g.n % candBc) != 0)
                                        continue;
                                    const int64_t candP = ((g.c * (g.n / candBc) + aicCores - 1) / aicCores) * candBc;
                                    if (candP < bestP) {
                                        int64_t tBg = 0, tSub = 0, tCh = 0;
                                        uint64_t tTasks = 0ULL, tBlk = 0ULL, tFW = 0ULL, tUb = 0ULL;
                                        evalLeanMeta(candBc, tBg, tSub, tTasks, tBlk, tCh, tFW, tUb);
                                        if (tCh >= 2 && tCh <= maxChCap && tCh <= 32 && tFW <= 16384ULL && tUb <= ub &&
                                            chMergeFits(tCh)) {
                                            bestP = candP;
                                            bestBc = candBc;
                                        }
                                    }
                                }
                                if ((origMaxP - bestP) * 20 >= origMaxP && bestBc != leanBatchChunk) {
                                    leanBatchChunk = bestBc;
                                    leanBWave = std::min(leanBWave, leanBatchChunk);
                                    while (leanBWave > 1 && (leanBatchChunk % leanBWave) != 0)
                                        --leanBWave;
                                }
                            }
                        }
                        const bool leanUniform = ((g.n % leanBatchChunk) == 0 && (leanBatchChunk % leanBWave) == 0);
                        const bool leanSingleM = (leanBWave * tileOhPad <= (64 / g.kh) * 16);
                        int64_t leanBatchGroups = 0, leanSubPerCh = 0, leanMaxChCore = 0;
                        uint64_t leanTasks = 0ULL, leanBlockNum = 0ULL, flatWBytes = 0ULL, baseLeanUb = 0ULL;
                        evalLeanMeta(leanBatchChunk, leanBatchGroups, leanSubPerCh, leanTasks, leanBlockNum,
                                     leanMaxChCore, flatWBytes, baseLeanUb);
                        if (leanDirect) {
                            if (leanUniform && leanSingleM && leanMaxChCore >= 1 && leanMaxChCore <= 32 &&
                                flatWBytes <= 16384ULL && baseLeanUb <= ub) {
                                // N-Split 半宽 L0C 双缓冲评估 (layoutMode=33)：针对 alignedW、对称 K in {3,5}、owC1>=8 偶数且 rowGroups>1
                                // tileRows 翻倍减少波数与 L1 halo，需同时满足 3-slot L0A 上限与瓶颈核负载均衡护栏
                                bool useNSplit = false;
                                int64_t spTileRows = tileRows, spRgChunk = rgChunk, spBatchChunk = leanBatchChunk,
                                        spBWave = leanBWave;
                                int64_t spMaxChCore = leanMaxChCore;
                                uint64_t spTasks = leanTasks, spBlockNum = leanBlockNum;
                                if (alignedW && (g.ow == g.w) && leanSymW && (g.kh == 3 || g.kh == 5) && (owC1 >= 8) &&
                                    ((owC1 & 1) == 0) && (rowGroups > 1)) {
                                    const int64_t halfOwC1 = owC1 >> 1;
                                    const int64_t l0a3Cap = ((DwLimit::kL0aTripleSlotCapacity / (g.kh * 32)) / 16) * 16;
                                    const int64_t maxRowsSpRaw = (l0cMaxM / halfOwC1) / 16 * 16;
                                    int64_t candTile = std::min({g.oh, maxRowsSpRaw, singleMRowsCap, l0a3Cap});
                                    if (candTile < g.oh)
                                        candTile = std::max<int64_t>(16, (candTile / 16) * 16);
                                    while (candTile > tileRows) {
                                        const int64_t cInR = (candTile - 1) + (g.kh - 1) + 1;
                                        const uint64_t cL1B =
                                            ((static_cast<uint64_t>(wC1 * cInR) * 32ULL + 511ULL) / 512ULL) * 512ULL;
                                        const int64_t cOhPad = ((candTile + 15) / 16) * 16;
                                        const uint64_t cL0cHalf =
                                            static_cast<uint64_t>(halfOwC1 * cOhPad) * 16ULL * sizeof(float);
                                        if (cInR <= DwLimit::kMaxField12 &&
                                            2ULL * cL1B + wL1Bytes + 4096ULL <= l1Size && 2ULL * cL0cHalf <= l0cSize &&
                                            static_cast<uint64_t>(cOhPad * g.kh * 32) <= DwLimit::kL0aTripleSlotLimit) {
                                            break;
                                        }
                                        candTile = ((candTile - 16) / 16) * 16;
                                    }
                                    if (candTile > tileRows) {
                                        const int64_t cRowGroups = (g.oh + candTile - 1) / candTile;
                                        const int64_t cMaxInR = (candTile - 1) + (g.kh - 1) + 1;
                                        const int64_t cOhPad = ((candTile + 15) / 16) * 16;
                                        int64_t cMaxBw = 1;
                                        for (int64_t bw = g.n; bw >= 1; --bw) {
                                            const uint64_t cL1B =
                                                ((static_cast<uint64_t>(bw * wC1 * cMaxInR) * 32ULL + 511ULL) /
                                                 512ULL) *
                                                512ULL;
                                            const uint64_t cL0cHalf =
                                                static_cast<uint64_t>(bw * halfOwC1 * cOhPad) * 16ULL * sizeof(float);
                                            if (2ULL * cL1B + wL1Bytes + 4096ULL <= l1Size &&
                                                2ULL * cL0cHalf <= l0cSize && bw * cOhPad <= singleMRowsCap &&
                                                static_cast<uint64_t>(bw * cOhPad * g.kh * 32) <=
                                                    DwLimit::kL0aTripleSlotLimit &&
                                                bw * cMaxInR <= 16383) {
                                                cMaxBw = bw;
                                                break;
                                            }
                                        }
                                        int64_t cBc = batchChunk;
                                        while (cBc > 1 && (g.n % cBc) != 0)
                                            --cBc;
                                        int64_t cBw = std::min(cBc, cMaxBw);
                                        while (cBw > 1 && (cBc % cBw) != 0)
                                            --cBw;
                                        int64_t cRgChunk = cRowGroups;
                                        if (cRowGroups > 1) {
                                            const int64_t cOrigT = g.c * (g.n / cBc);
                                            const int64_t cOrigMaxRg =
                                                ((cOrigT + aicCores - 1) / aicCores) * cRowGroups;
                                            int64_t bestRgC = cRowGroups, bestMaxRg = cOrigMaxRg;
                                            for (int64_t cr = cRowGroups - 1; cr >= 1; --cr) {
                                                if (cr > 1 && (cRowGroups % cr) != 0)
                                                    continue;
                                                const int64_t rgg = cRowGroups / cr;
                                                const int64_t mRg = ((cOrigT * rgg + aicCores - 1) / aicCores) * cr;
                                                if (mRg < bestMaxRg) {
                                                    bestMaxRg = mRg;
                                                    bestRgC = cr;
                                                }
                                            }
                                            if ((cOrigMaxRg - bestMaxRg) * 20 >= cOrigMaxRg)
                                                cRgChunk = bestRgC;
                                        }
                                        const int64_t cRgGroups = (cRowGroups + cRgChunk - 1) / cRgChunk;
                                        if (cBc > cBw) {
                                            const int64_t oT = g.c * (g.n / cBc) * cRgGroups;
                                            const int64_t oW = ((oT + aicCores - 1) / aicCores) * (cBc / cBw);
                                            int64_t bestBc = cBc, bestW = oW;
                                            for (int64_t candBc = cBc - cBw; candBc >= cBw; candBc -= cBw) {
                                                if ((g.n % candBc) != 0)
                                                    continue;
                                                const int64_t t = g.c * (g.n / candBc) * cRgGroups;
                                                const int64_t w = ((t + aicCores - 1) / aicCores) * (candBc / cBw);
                                                if (w < bestW) {
                                                    int64_t tBg = 0, tSub = 0, tCh = 0;
                                                    uint64_t tTasks = 0ULL, tBlk = 0ULL, tFW = 0ULL, tUb = 0ULL;
                                                    evalLeanMetaRg(candBc, cRgGroups, tBg, tSub, tTasks, tBlk, tCh, tFW,
                                                                   tUb);
                                                    if (tCh >= 1 && tCh <= 32 && tFW <= 16384ULL && tUb <= ub) {
                                                        bestW = w;
                                                        bestBc = candBc;
                                                    }
                                                }
                                            }
                                            if ((oW - bestW) * 20 >= oW)
                                                cBc = bestBc;
                                        }
                                        int64_t cBg = 0, cSub = 0, cCh = 0;
                                        uint64_t cTasks = 0ULL, cBlk = 0ULL, cFW = 0ULL, cUb = 0ULL;
                                        evalLeanMetaRg(cBc, cRgGroups, cBg, cSub, cTasks, cBlk, cCh, cFW, cUb);
                                        const int64_t oldMaxWaves =
                                            static_cast<int64_t>((leanTasks + static_cast<uint64_t>(aicCores) - 1ULL) /
                                                                 static_cast<uint64_t>(aicCores)) *
                                            (leanBatchChunk / leanBWave) * rgChunk;
                                        const int64_t newMaxWaves =
                                            static_cast<int64_t>((cTasks + static_cast<uint64_t>(aicCores) - 1ULL) /
                                                                 static_cast<uint64_t>(aicCores)) *
                                            (cBc / cBw) * cRgChunk;
                                        const int64_t oldBotRows = oldMaxWaves * leanBWave * tileRows;
                                        const int64_t newBotRows = newMaxWaves * cBw * candTile;
                                        const uint64_t yBatchStepChk = static_cast<uint64_t>(g.c) *
                                                                       static_cast<uint64_t>(g.oh) *
                                                                       static_cast<uint64_t>(g.ow);
                                        const bool spWantOffloadY =
                                            (g.ow >= 64) && (cBw >= 8) && (yBatchStepChk > DwLimit::kMaxWideField16);
                                        if (!spWantOffloadY && (g.n % cBc) == 0 && (cBc % cBw) == 0 && cCh >= 1 &&
                                            cCh <= 32 && cFW <= 16384ULL && cUb <= ub && newMaxWaves < oldMaxWaves &&
                                            newBotRows * 10 <= oldBotRows * 12) {
                                            useNSplit = true;
                                            spTileRows = candTile;
                                            spRgChunk = cRgChunk;
                                            spBatchChunk = cBc;
                                            spBWave = cBw;
                                            spMaxChCore = cCh;
                                            spTasks = cTasks;
                                            spBlockNum = cBlk;
                                        }
                                    }
                                }
                                const int64_t effMaxCh = useNSplit ? spMaxChCore : leanMaxChCore;
                                const int64_t effBWave = useNSplit ? spBWave : leanBWave;
                                const int64_t effBatchChunk = useNSplit ? spBatchChunk : leanBatchChunk;
                                const int64_t effTileRows = useNSplit ? spTileRows : tileRows;
                                const int64_t effRgChunk = useNSplit ? spRgChunk : rgChunk;
                                const uint64_t effTasks = useNSplit ? spTasks : leanTasks;
                                const uint64_t effBlockNum = useNSplit ? spBlockNum : leanBlockNum;
                                const uint64_t biasZoneB =
                                    (((static_cast<uint64_t>(effMaxCh) * 64ULL) + 511ULL) / 512ULL) * 512ULL;
                                const uint64_t wZoneB =
                                    (((static_cast<uint64_t>(effMaxCh) * wMatBytes) + 511ULL) / 512ULL) * 512ULL;
                                const uint64_t maxWaveOh = static_cast<uint64_t>(rowGroups == 1 ? g.oh : effTileRows);
                                const uint64_t owAl16 = static_cast<uint64_t>(owC1 * 16);
                                const uint64_t ySlotB =
                                    (((static_cast<uint64_t>(effBWave) * maxWaveOh * owAl16 * 2ULL) + 511ULL) /
                                     512ULL) *
                                    512ULL;
                                const uint64_t myMaxB = static_cast<uint64_t>(effBWave >= 2 ? ((effBWave + 1) / 2) : 1);
                                const uint64_t myMaxOh =
                                    static_cast<uint64_t>(effBWave >= 2 ? maxWaveOh : ((maxWaveOh + 1) / 2));
                                const uint64_t yOffSlotE = ((myMaxB * myMaxOh * owAl16 + 255ULL) / 256ULL) * 256ULL;
                                const uint64_t yOffUbB = yOffSlotE * 4ULL;
                                const uint64_t yBatchStep = static_cast<uint64_t>(g.c) * static_cast<uint64_t>(g.oh) *
                                                            static_cast<uint64_t>(g.ow);
                                const bool wantOffloadY =
                                    (!useNSplit) && ((((g.ow & 15) != 0) && (g.ow >= 192)) ||
                                                     (((g.ow & 15) == 0) && (g.ow >= 64) && (effBWave >= 8) &&
                                                      (yBatchStep > DwLimit::kMaxWideField16)));
                                const bool canOffloadY = wantOffloadY && (baseLeanUb + yOffUbB <= ub) &&
                                                         (effBlockNum * 2ULL * ySlotB <= 8ULL * 1024ULL * 1024ULL);
                                const uint64_t sysWs = static_cast<uint64_t>(hardware.GetLibApiWorkSpaceSize());
                                const int64_t aicOnlyMaxCh = 32 / g.kh;
                                const bool aicOnlyEligible =
                                    alignedW && (!canOffloadY) && (*dilation == 1) && (*stride == 1 || *stride == 2) &&
                                    (g.kh == g.kw) && (g.kh >= 2 && g.kh <= 7) && (*pad >= 0 && *pad <= 3) &&
                                    (relMin == -1 || relMin == 0) &&
                                    (relMin + 1 + numSlots <= (*stride == 1 ? 3 : 4)) &&
                                    (effMaxCh >= 1 && effMaxCh <= aicOnlyMaxCh) &&
                                    (l0bSize >= DwLimit::kCubeBankBytes) && (l1Size >= DwLimit::kMinCubeL1Bytes) &&
                                    (l0aSize >= DwLimit::kCubeBankBytes) && (l0cSize >= DwLimit::kMinCubeL0cBytes);
                                if (aicOnlyEligible) {
                                    data->layoutMode = useNSplit ? DwLayout::kCubeSplit : DwLayout::kCubeDirect;
                                    data->layoutWidth = effBatchChunk;
                                    data->layoutHeight = effBWave;
                                    data->tilesPerRow = effRgChunk;
                                    data->tileRows = effTileRows;
                                    data->tileWidth = PackCubeMemInfo(ub, l1Size, l0bSize);
                                    data->taskCount = effTasks;
                                    workspace[0] = static_cast<size_t>(sysWs + effBlockNum * wZoneB + 4096ULL);
                                    context->SetBlockDim(static_cast<uint32_t>(effBlockNum));
                                    context->SetTilingKey(GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_AIC_ONLY_HALF));
                                    return true;
                                }
                                if (requireAicOnly)
                                    return false;
                                const uint64_t s11WMatE = static_cast<uint64_t>(numSlots * g.kh) * 256ULL;
                                const uint64_t leanBlkB = biasZoneB + wZoneB + (canOffloadY ? (2ULL * ySlotB) : 0ULL);
                                const uint64_t s11K7Extra = (leanSymW && g.kh == 7)
                                                                ? (3ULL * 7ULL * 256ULL * 4ULL +
                                                                   static_cast<uint64_t>(effMaxCh) * 192ULL + 1024ULL)
                                                                : 0ULL;
                                const uint64_t s11Ub =
                                    static_cast<uint64_t>(effMaxCh) * s11WMatE * 2ULL +
                                    (data->hasBias ? (static_cast<uint64_t>(effMaxCh) * 64ULL) : 0ULL) + s11K7Extra +
                                    4096ULL;
                                const bool mix11ChOk =
                                    (g.kh <= 3) || (g.kh == 5 && effMaxCh <= 20) || (g.kh == 7 && effMaxCh <= 8);
                                const bool useMix11 = (!canOffloadY) && (*dilation == 1) && mix11ChOk && (s11Ub <= ub);
                                data->layoutMode = useNSplit
                                                       ? DwLayout::kCubeSplit
                                                       : (canOffloadY ? DwLayout::kCubeOffload : DwLayout::kCubeDirect);
                                data->layoutWidth = effBatchChunk;
                                data->layoutHeight = effBWave;
                                data->tilesPerRow = effRgChunk;
                                data->tileRows = effTileRows;
                                data->tileWidth = PackCubeMemInfo(ub, l1Size, l0bSize);
                                data->taskCount = effTasks;
                                workspace[0] = static_cast<size_t>(sysWs + effBlockNum * leanBlkB + 4096ULL);
                                context->SetBlockDim(static_cast<uint32_t>(effBlockNum));
                                context->SetTilingKey(
                                    useMix11 ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_TOEPLITZ_LEAN_1_1_HALF)
                                             : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_TOEPLITZ_LEAN_HALF));
                                return true;
                            }
                            if (requireAicOnly)
                                return false;
                        } else {
                            if (leanUniform && leanMaxChCore >= 1 && leanMaxChCore <= 32 && flatWBytes <= 16384ULL) {
                                const int64_t validInRows =
                                    std::min<int64_t>(g.h, (g.oh - 1) + (g.kh - 1) + 1 - (*pad));
                                const bool useU32G = ((g.w & 1) == 0);
                                const int64_t planeInAl = ((validInRows * g.w + 15) / 16) * 16;
                                const int64_t rawSlotStep = planeInAl + 16;
                                const int64_t planeStElems = validInRows * wC1 * 16;
                                const uint64_t xIdxUb =
                                    static_cast<uint64_t>(useU32G ? (planeStElems / 2) : planeStElems) * 4ULL + 256ULL;
                                int64_t stBWave = 0;
                                int64_t maxUnalBWave = 0;
                                uint64_t stXSlotBytes = 0ULL;
                                if (validInRows >= 1) {
                                    for (int64_t cand = std::min(leanBatchChunk, maxBWave); cand >= 1; --cand) {
                                        if ((leanBatchChunk % cand) != 0)
                                            continue;
                                        if (wC1 * cand * validInRows > DwLimit::kMaxField16 ||
                                            (cand - 1) * validInRows > DwLimit::kMaxField16)
                                            continue;
                                        const int64_t bPerSub = (cand + 1) / 2;
                                        const uint64_t xRawUb =
                                            2ULL * static_cast<uint64_t>(bPerSub * rawSlotStep) * 2ULL;
                                        const uint64_t xPadUb =
                                            2ULL * static_cast<uint64_t>(bPerSub * planeStElems) * 2ULL;
                                        const uint64_t slotB =
                                            ((static_cast<uint64_t>(cand * planeStElems) * 2ULL + 511ULL) / 512ULL) *
                                            512ULL;
                                        if (aivBaseUb + xRawUb + xPadUb + xIdxUb + 2048ULL <= ub &&
                                            leanBlockNum * 2ULL * slotB <= 8ULL * 1024ULL * 1024ULL) {
                                            if (maxUnalBWave == 0)
                                                maxUnalBWave = cand;
                                        }
                                        if (stBWave == 0 && cand <= singleMCap &&
                                            cand * tileOhPad <= (64 / g.kh) * 16 &&
                                            baseLeanUb + xRawUb + xPadUb + xIdxUb + 2048ULL <= ub &&
                                            leanBlockNum * 2ULL * slotB <= 8ULL * 1024ULL * 1024ULL) {
                                            stBWave = cand;
                                            stXSlotBytes = slotB;
                                        }
                                        if (maxUnalBWave > 0 && stBWave > 0)
                                            break;
                                    }
                                }
                                // 暂存输入要占用额外空间，避免过度降低每波的行数。
                                const bool stBWaveOk =
                                    (stBWave >= 1) &&
                                    (stBWave >= maxUnalBWave ||
                                     (g.kh == 3 && g.kw == g.kh && g.h >= 56 && stBWave * 2 >= maxUnalBWave));
                                if (stBWaveOk && leanBatchChunk > stBWave) {
                                    const int64_t origT = g.c * (g.n / leanBatchChunk) * leanRgGroups;
                                    const int64_t origW =
                                        ((origT + aicCores - 1) / aicCores) * (leanBatchChunk / stBWave);
                                    int64_t bestBc = leanBatchChunk, bestW = origW;
                                    const int64_t bPerSub = (stBWave + 1) / 2;
                                    const uint64_t xRawUb = 2ULL * static_cast<uint64_t>(bPerSub * rawSlotStep) * 2ULL;
                                    const uint64_t xPadUb = 2ULL * static_cast<uint64_t>(bPerSub * planeStElems) * 2ULL;
                                    for (int64_t candBc = leanBatchChunk - stBWave; candBc >= stBWave;
                                         candBc -= stBWave) {
                                        if ((g.n % candBc) != 0)
                                            continue;
                                        const int64_t t = g.c * (g.n / candBc) * leanRgGroups;
                                        const int64_t w = ((t + aicCores - 1) / aicCores) * (candBc / stBWave);
                                        if (w < bestW) {
                                            int64_t tBg = 0, tSub = 0, tCh = 0;
                                            uint64_t tTasks = 0ULL, tBlk = 0ULL, tFW = 0ULL, tUb = 0ULL;
                                            evalLeanMeta(candBc, tBg, tSub, tTasks, tBlk, tCh, tFW, tUb);
                                            if (tCh >= 1 && tCh <= 32 && tFW <= 16384ULL &&
                                                tUb + xRawUb + xPadUb + xIdxUb + 2048ULL <= ub &&
                                                tBlk * 2ULL * stXSlotBytes <= 8ULL * 1024ULL * 1024ULL) {
                                                bestW = w;
                                                bestBc = candBc;
                                            }
                                        }
                                    }
                                    if ((origW - bestW) * 20 >= origW && bestBc != leanBatchChunk) {
                                        leanBatchChunk = bestBc;
                                        evalLeanMeta(leanBatchChunk, leanBatchGroups, leanSubPerCh, leanTasks,
                                                     leanBlockNum, leanMaxChCore, flatWBytes, baseLeanUb);
                                    }
                                }
                                if (stBWaveOk) {
                                    const uint64_t biasZoneB =
                                        (((static_cast<uint64_t>(leanMaxChCore) * 64ULL) + 511ULL) / 512ULL) * 512ULL;
                                    const uint64_t wZoneB =
                                        (((static_cast<uint64_t>(leanMaxChCore) * wMatBytes) + 511ULL) / 512ULL) *
                                        512ULL;
                                    const uint64_t leanBlkB = biasZoneB + wZoneB + 2ULL * stXSlotBytes;
                                    const uint64_t sysWs = static_cast<uint64_t>(hardware.GetLibApiWorkSpaceSize());
                                    data->layoutMode = DwLayout::kCubeStaged;
                                    data->layoutWidth = leanBatchChunk;
                                    data->layoutHeight = stBWave;
                                    data->tilesPerRow = rgChunk;
                                    data->tileRows = tileRows;
                                    data->tileWidth = PackCubeMemInfo(ub, l1Size, l0bSize);
                                    data->taskCount = leanTasks;
                                    workspace[0] = static_cast<size_t>(sysWs + leanBlockNum * leanBlkB + 4096ULL);
                                    context->SetBlockDim(static_cast<uint32_t>(leanBlockNum));
                                    context->SetTilingKey(GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_TOEPLITZ_LEAN_HALF));
                                    return true;
                                }
                            }
                        }
                    }
                    if (requireAicOnly && halfT)
                        return false;
                    int64_t bWave = std::min(batchChunk, maxBWave);
                    // 在单次矩阵行数上限内按批次整除划分，均衡尾核。
                    const bool v2SingleMBal =
                        alignedW && *dilation == 1 && g.kw == g.kh &&
                        ((!halfT && (*stride == 1 || *stride == 2) && (g.kh == 3 || g.kh == 5 || g.kh == 7)) ||
                         (halfT && *stride == 1 && g.kh >= 8));
                    if (v2SingleMBal) {
                        const int64_t singleMCapV2 = std::max<int64_t>(1, ((64 / g.kh) * 16) / ohPad);
                        if (bWave > singleMCapV2)
                            bWave = singleMCapV2;
                        if (rowGroups == 1 && (g.n % batchChunk) == 0) {
                            while (bWave > 1 && (batchChunk % bWave) != 0)
                                --bWave;
                        }
                        if ((g.n % batchChunk) == 0 && batchChunk > bWave && (batchChunk % bWave) == 0) {
                            const int64_t v2RgGroups = (rowGroups + rgChunk - 1) / rgChunk;
                            const int64_t origT = g.c * (g.n / batchChunk) * v2RgGroups;
                            const int64_t origW = ((origT + aicCores - 1) / aicCores) * (batchChunk / bWave);
                            int64_t bestBc = batchChunk, bestW = origW;
                            for (int64_t candBc = batchChunk - bWave; candBc >= bWave; candBc -= bWave) {
                                if ((g.n % candBc) != 0)
                                    continue;
                                const int64_t t = g.c * (g.n / candBc) * v2RgGroups;
                                const int64_t w = ((t + aicCores - 1) / aicCores) * (candBc / bWave);
                                if (w < bestW) {
                                    const int64_t cSub = (g.n / candBc) * v2RgGroups;
                                    const int64_t cBlk = std::min<int64_t>(aicCores, t);
                                    const int64_t cMaxT = (t + cBlk - 1) / cBlk;
                                    const int64_t cMaxCh = (cSub == 1) ? cMaxT : (1 + (cMaxT - 1 + cSub - 1) / cSub);
                                    if (cMaxCh >= 1 && cMaxCh <= 32) {
                                        bestW = w;
                                        bestBc = candBc;
                                    }
                                }
                            }
                            if ((origW - bestW) * 20 >= origW)
                                batchChunk = bestBc;
                        }
                    }
                    // FP32 ChMerge 20 核尾核负载均衡（纯 AIC_ONLY FP32 保留 bWave 堆叠，不拆碎至 ChMerge）
                    const bool skipF32ChMergeForAic =
                        (!halfT) && alignedW && dblW && rowGroups == 1 && *stride == 1 && *dilation == 1 && g.kh == 3 &&
                        g.kw == 3 && *pad == 1 && (l0bSize >= DwLimit::kCubeBankBytes) &&
                        (l1Size >= DwLimit::kMinCubeL1Bytes) && (((g.c + aicCores - 1) / aicCores) <= 10);
                    if (!skipF32ChMergeForAic && !halfT && alignedW && dblW && rowGroups == 1 && *stride == 1 &&
                        *dilation == 1 && g.kh == 3 && g.kw == 3 && *pad == 1 && g.n >= 2 && g.h == g.oh &&
                        g.w == g.ow && (g.h & 15) == 0 && g.h >= 16 && g.h <= 64 && g.h * g.w <= DwLimit::kMaxField16 &&
                        wC1 >= 4 && (wC1 & 1) == 0 && owC1 == (wC1 >> 1) && g.c >= 2 * aicCores &&
                        static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.c) *
                                static_cast<uint64_t>(g.h * g.w + g.oh * g.ow) * 4ULL <
                            96ULL * 1024ULL * 1024ULL &&
                        (g.n % batchChunk) == 0) {
                        const int64_t origMaxP = ((g.c * (g.n / batchChunk) + aicCores - 1) / aicCores) * batchChunk;
                        const uint64_t chL0bB = static_cast<uint64_t>(8 * 3) * 512ULL;
                        const int64_t capG = 4;
                        auto f32CmFits = [&](int64_t chCore, bool multiBg) -> bool {
                            const int64_t minG = multiBg ? 3 : 2;
                            if (chCore < minG)
                                return false;
                            const int64_t maxCand = std::min(chCore, capG);
                            for (int64_t candG = maxCand; candG >= minG; --candG) {
                                const uint64_t mL0a =
                                    static_cast<uint64_t>(candG * g.h) * static_cast<uint64_t>(g.kh * 8) * 4ULL;
                                const uint64_t mL0b = static_cast<uint64_t>(candG) * chL0bB;
                                const uint64_t mL0c = static_cast<uint64_t>(candG * owC1 * g.h) * 64ULL;
                                const uint64_t mBt = static_cast<uint64_t>(candG) * 128ULL;
                                const uint64_t mL1S =
                                    ((static_cast<uint64_t>(candG * wC1 * g.h) * 32ULL + 511ULL) / 512ULL) * 512ULL;
                                const uint64_t mL1T =
                                    2ULL * mL1S + static_cast<uint64_t>(chCore) * (wMatBytes + 64ULL) + 8192ULL;
                                if (mL0a <= 32768ULL && mL0b <= l0bSize && mL0c <= DwLimit::kCubeBankBytes &&
                                    mBt <= 1024ULL && mL1T <= l1Size) {
                                    return true;
                                }
                            }
                            return false;
                        };
                        const int64_t oSub = g.n / batchChunk;
                        const int64_t oTasks = g.c * oSub;
                        const int64_t oBlk = std::min<int64_t>(aicCores, oTasks);
                        const int64_t oMaxT = (oTasks + oBlk - 1) / oBlk;
                        const int64_t oCh = (oSub == 1) ? oMaxT : (1 + (oMaxT - 1 + oSub - 1) / oSub);
                        if (f32CmFits(oCh, oSub > 1)) {
                            int64_t bestBc = batchChunk, bestP = origMaxP;
                            for (int64_t candBc = batchChunk - 1; candBc >= 1; --candBc) {
                                if ((g.n % candBc) != 0)
                                    continue;
                                const int64_t cSub = g.n / candBc;
                                const int64_t cTasks = g.c * cSub;
                                const int64_t candP = ((cTasks + aicCores - 1) / aicCores) * candBc;
                                if (candP < bestP) {
                                    const int64_t cBlk = std::min<int64_t>(aicCores, cTasks);
                                    const int64_t cMaxT = (cTasks + cBlk - 1) / cBlk;
                                    const int64_t cCh = (cSub == 1) ? cMaxT : (1 + (cMaxT - 1 + cSub - 1) / cSub);
                                    if (cCh >= 2 && cCh <= 32 && f32CmFits(cCh, cSub > 1)) {
                                        bestP = candP;
                                        bestBc = candBc;
                                    }
                                }
                            }
                            if ((origMaxP - bestP) * 50 >= origMaxP && bestBc != batchChunk) {
                                batchChunk = bestBc;
                                if (bWave > batchChunk)
                                    bWave = batchChunk;
                                while (bWave > 1 && (batchChunk % bWave) != 0)
                                    --bWave;
                            }
                        }
                    }
                    bool stageOk = true;
                    uint64_t xSlotBytes = 0ULL;
                    if (!alignedW) {
                        stageOk = false;
                        if (rowGroups == 1 && wC1 <= 128) {
                            while (batchChunk > 1 && (g.n % batchChunk) != 0)
                                --batchChunk;
                            const int64_t validInRows =
                                std::min<int64_t>(g.h, (g.oh - 1) * (*stride) + (g.kh - 1) * (*dilation) + 1 - (*pad));
                            const uint64_t elemBytes = halfT ? 2ULL : 4ULL;
                            const bool useU32Gather = (!halfT) || ((g.w & 1) == 0);
                            const int64_t planeInAligned = ((validInRows * g.w + C0 - 1) / C0) * C0;
                            const int64_t rawSlotStep = planeInAligned + C0;
                            const int64_t planeStElems = validInRows * wC1 * C0;
                            const uint64_t xIdxUb =
                                static_cast<uint64_t>(useU32Gather ? (planeStElems / (halfT ? 2 : 1)) : planeStElems) *
                                    4ULL +
                                256ULL;
                            const int64_t bgTmp = (g.n + batchChunk - 1) / batchChunk;
                            const uint64_t tasksTmp = static_cast<uint64_t>(g.c) * static_cast<uint64_t>(bgTmp);
                            const uint64_t blkTmp = std::min<uint64_t>(static_cast<uint64_t>(aicCores), tasksTmp);
                            if (validInRows >= 1) {
                                for (int64_t cand = std::min(batchChunk, maxBWave); cand >= 1; --cand) {
                                    if ((batchChunk % cand) != 0)
                                        continue;
                                    if (wC1 * cand * validInRows > DwLimit::kMaxField16 ||
                                        (cand - 1) * validInRows > DwLimit::kMaxField16)
                                        continue;
                                    const int64_t bPerSub = (cand + 1) / 2;
                                    const uint64_t xRawUb =
                                        2ULL * static_cast<uint64_t>(bPerSub * rawSlotStep) * elemBytes;
                                    const uint64_t xPadUb =
                                        2ULL * static_cast<uint64_t>(bPerSub * planeStElems) * elemBytes;
                                    const uint64_t slotB =
                                        ((static_cast<uint64_t>(cand * planeStElems) * elemBytes + 511ULL) / 512ULL) *
                                        512ULL;
                                    if (aivBaseUb + xRawUb + xPadUb + xIdxUb + 2048ULL <= ub &&
                                        blkTmp * 2ULL * slotB <= 8ULL * 1024ULL * 1024ULL) {
                                        bWave = cand;
                                        xSlotBytes = slotB;
                                        stageOk = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if (stageOk) {
                        const int64_t batchGroups = (g.n + batchChunk - 1) / batchChunk;
                        const int64_t rgGroups = (rowGroups + rgChunk - 1) / rgChunk;
                        const int64_t subPerCh = batchGroups * rgGroups;
                        const uint64_t tasks = static_cast<uint64_t>(g.c) * static_cast<uint64_t>(subPerCh);
                        const uint64_t blockNum = std::min<uint64_t>(static_cast<uint64_t>(aicCores), tasks);
                        // Protect legacy CubeV2 from medium aligned FP16 stride=1 shapes unless LeanHalf applies; allow FP16 stride=2
                        const bool legacyAlignedOk =
                            (!halfT) || (!alignedW) || (*stride == 2) ||
                            (taps >= 49 && totalMacs >= DwPolicy::kFoldTwoMacs) ||
                            (taps >= 25 && totalMacs >= DwPolicy::kBatchFilterMacs) ||
                            (wideK3 && g.w <= 128 && totalMacs >= DwPolicy::kVectorCeilingMacs) ||
                            (wideK3 && *pad == 0 && totalMacs >= DwPolicy::kValidPaddingMacs);
                        if (legacyAlignedOk) {
                            const uint64_t sysWs = static_cast<uint64_t>(hardware.GetLibApiWorkSpaceSize());
                            const int64_t maxTasksV2 = static_cast<int64_t>((tasks + blockNum - 1ULL) / blockNum);
                            const int64_t maxChCoreV2 =
                                (subPerCh == 1) ? maxTasksV2 : (1 + (maxTasksV2 - 1 + subPerCh - 1) / subPerCh);
                            const uint64_t wRawUbV2 =
                                ((((static_cast<uint64_t>(maxChCoreV2) * static_cast<uint64_t>(taps) + 7ULL) / 8ULL) *
                                  8ULL) +
                                 (data->hasBias ? (((static_cast<uint64_t>(maxChCoreV2) + 7ULL) / 8ULL) * 8ULL)
                                                : 0ULL)) *
                                4ULL;
                            const uint64_t perBlk11B =
                                (((((static_cast<uint64_t>(maxChCoreV2) * 64ULL) + 511ULL) / 512ULL) * 512ULL) +
                                 ((((static_cast<uint64_t>(maxChCoreV2) * wMatBytes) + 511ULL) / 512ULL) * 512ULL));
                            // 纯矩阵路径在 AIC 侧合成权重，无需与 AIV 同步。
                            const int64_t f32AicMaxCh = 32 / g.kh;
                            const uint64_t f32AicL1SlotB =
                                ((static_cast<uint64_t>(bWave * wC1 * maxInRows) * 32ULL + 511ULL) / 512ULL) * 512ULL;
                            const bool f32AicShapeOk =
                                (*stride == 1) ? ((g.kh != 3) || (g.w >= 48 && fp32InBytes >= 1ULL * 1024ULL * 1024ULL))
                                               : (totalPlanes >= 192ULL && totalMacs >= DwPolicy::kFloatNarrowMacs);
                            const bool useFp32AicOnly =
                                (!halfT) && alignedW && dblW && rowGroups == 1 && (!fp32SingleL0cUF) && f32AicShapeOk &&
                                (*dilation == 1) && (*stride == 1 || *stride == 2) && (g.kh == g.kw) &&
                                (g.kh == 3 || g.kh == 5 || g.kh == 7) && (*pad == g.kh / 2) && (relMin == -1) &&
                                (numSlots >= 1 && numSlots <= (*stride == 1 ? 4 : 6)) && (g.w >= 32) && (wC1 <= 128) &&
                                ((g.n % batchChunk) == 0) && ((batchChunk % bWave) == 0) &&
                                (bWave * ohPad <= (64 / g.kh) * 16) &&
                                (static_cast<uint64_t>(bWave * ohPad * g.kh * 8) * 4ULL <= 32768ULL) &&
                                (static_cast<uint64_t>(bWave * owC1 * ohPad) * 16ULL * 4ULL <=
                                 DwLimit::kCubeBankBytes) &&
                                (2ULL * f32AicL1SlotB + 2ULL * wMatBytes + 45056ULL <= l1Size) &&
                                (maxChCoreV2 >= 1 && maxChCoreV2 <= f32AicMaxCh) &&
                                (l0bSize >= DwLimit::kCubeBankBytes) && (l1Size >= DwLimit::kMinCubeL1Bytes) &&
                                (l0aSize >= DwLimit::kCubeBankBytes) && (l0cSize >= DwLimit::kMinCubeL0cBytes);
                            if (useFp32AicOnly) {
                                const uint64_t wZoneF32B =
                                    (((static_cast<uint64_t>(maxChCoreV2) * wMatBytes) + 511ULL) / 512ULL) * 512ULL;
                                data->layoutMode = DwLayout::kCubeDirect;
                                data->layoutWidth = batchChunk;
                                data->layoutHeight = bWave;
                                data->tilesPerRow = rgChunk;
                                data->tileRows = tileRows;
                                data->tileWidth = PackCubeMemInfo(ub, l1Size, l0bSize);
                                data->taskCount = tasks;
                                workspace[0] = static_cast<size_t>(sysWs + blockNum * wZoneF32B + 4096ULL);
                                context->SetBlockDim(static_cast<uint32_t>(blockNum));
                                context->SetTilingKey(GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_AIC_ONLY_FLOAT));
                                return true;
                            }
                            if (requireAicOnly)
                                return false;
                            // FP32 1:1 向量 Gather+Mul 批量打包：覆盖 K=3/5/7, W>=32, 支持 rowGroups>=1
                            const bool useFp32Mix11 =
                                (!halfT) && alignedW && dblW && (l0bSize >= DwLimit::kCubeBankBytes) &&
                                (l1Size >= DwLimit::kMinCubeL1Bytes) && ((g.n % batchChunk) == 0) &&
                                ((batchChunk % bWave) == 0) && (wC1 <= 128) && (numSlots >= 1 && numSlots <= 6) &&
                                ((g.kh == 3 && g.kw == 3) || (g.kh == 5 && g.kw == 5) || (g.kh == 7 && g.kw == 7)) &&
                                (g.w >= 32) && (wMatBytes <= 24576ULL) && (maxChCoreV2 >= 1 && maxChCoreV2 <= 32) &&
                                (2ULL * wMatBytes + 49152ULL + 2048ULL + wRawUbV2 + 8192ULL <= ub);
                            // 只有 1:1 实现支持单槽 UF。若当前硬件或任务划分不满足，按原双槽容量重算。
                            if (fp32SingleL0cUF && !useFp32Mix11) {
                                return TryTilingCubeToeplitz(ctx, preferHalfDownsample, false);
                            }
                            const uint64_t perBlkBytes =
                                useFp32Mix11 ? perBlk11B
                                             : (2ULL * wMatBytes + 512ULL + (alignedW ? 0ULL : 2ULL * xSlotBytes));
                            data->layoutMode = alignedW ? (dblW ? DwLayout::kCubeDirect : DwLayout::kCubeSplit)
                                                        : (dblW ? DwLayout::kCubeStaged : DwLayout::kCubeStagedSplit);
                            if (useFp32Mix11) {
                                // 输出槽的数量取决于当前芯片容量，只传给负责消耗该槽的 Cube 入口。
                                const uint64_t slotBytes = static_cast<uint64_t>(bWave) * l0cMinBytes;
                                data->layoutMode = fp32SingleL0cUF && slotBytes > l0cSize / 2 ? kCubeOneAccumulator
                                                                                              : kCubeTwoAccumulators;
                            }
                            data->layoutWidth = batchChunk;
                            data->layoutHeight = bWave;
                            data->tilesPerRow = rgChunk;
                            data->tileRows = tileRows;
                            data->tileWidth = PackCubeMemInfo(ub, l1Size, l0bSize);
                            data->taskCount = tasks;
                            workspace[0] = static_cast<size_t>(sysWs + blockNum * perBlkBytes + 4096ULL);
                            context->SetBlockDim(static_cast<uint32_t>(blockNum));
                            // 只有每核权重已占可用 L1 的四分之一，且准备流量能与数据面相当时，增加 AIV 生产者。
                            // 权重先写工作区再读入 L1；与单通道输入输出的字节量比较可排除长空间扫描。
                            const uint64_t channelIoBytes = ioBytes / static_cast<uint64_t>(g.c);
                            const uint64_t coreWeightBytes = static_cast<uint64_t>(maxChCoreV2) * wMatBytes;
                            const bool weightHeavy = coreWeightBytes * 4 >= l1Size && wMatBytes * 4 >= channelIoBytes;
                            if (useFp32Mix11 && g.kh >= 5 && weightHeavy &&
                                ctx.cores >= static_cast<int64_t>(2 * blockNum)) {
                                context->SetTilingKey(GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_CUBE_PAIRED_WEIGHTS));
                                return true;
                            }
                            context->SetTilingKey(
                                halfT ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_TOEPLITZ_V2_HALF)
                                      : (useFp32Mix11 ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_TOEPLITZ_V2_1_1_FLOAT)
                                                      : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_TOEPLITZ_V2_FLOAT)));
                            return true;
                        }
                    }
                }
            }
        }
    }
    return false;
}
} // namespace optiling
#endif
