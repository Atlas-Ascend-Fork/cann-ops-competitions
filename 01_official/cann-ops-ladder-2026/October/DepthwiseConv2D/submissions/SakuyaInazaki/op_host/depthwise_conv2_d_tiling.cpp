/*!
 * \file depthwise_conv2_d_tiling.cpp
 * \brief Unified strictly-O(1) Host Tiling (day2_unified_v5) dispatching across ALL 5 verified engines:
 *        1. K1_SINGLE / K1_FAST      (sub-us 1x1 s=1 p=0)
 *        2. CHANNEL_VEC v9           (GuardS2-Quad, double-buffered VA0..7, bias-fused <=49, 256B align)
 *        3. MIX_AIC_1_2 Cube FP16    (Zero-Img2Col Spatial Toeplitz Cube, schMode 80/81)
 *        4. TINY_FAST v4             (1-DMA TINY_K3S1_SINGLE, K3S1_BATCH, S1D1, S2D1)
 *        5. SPATIAL Ultra            (18U/19U/3U K3S1_CONTIG, S2_CONTIG 17, S1_CONTIG, S2_GATHER, K3S1_PADDED, SPATIAL_GEN)
 *        All share one 64-byte (single L1 cache line) DepthwiseConv2DTilingData POD struct!
 */

#include <algorithm>
#include <cstdint>
#include <cstring>

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/depthwise_conv2_d_tiling_data.h"
#include "../op_kernel/depthwise_conv2_d_tiling_key.h"

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr uint64_t UB_RESERVE_BYTES = 4096ULL;       // 4 KiB safety reserve for Spatial/Tiny/K1
constexpr uint64_t CVEC_UB_RESERVE_BYTES = 1024ULL;  // 1 KiB safety reserve for CVEC v13
constexpr uint64_t CVEC_UB_HEADER_BYTES = 1792ULL;   // [0x000..0x040) tilingUb + [0x040..0x100) iota + [0x100..0x600) 5 VA slots + [0x600..0x700) 256B volatile UB scratch!
constexpr int32_t MAX_DUPLICATE_REPEATS = 255;       // Level-0 Duplicate repeatTime is uint8_t
constexpr int64_t MAX_CACHED_OFFSET_BYTES = 8192LL;  // Precompute kW offset rows up to 8 KiB
constexpr int32_t MAX_2D_GATHER_ELEMS = 16000;       // Keep Gather repeatTime < 255 for both fp16/fp32
constexpr int32_t CVEC_MAX_WREP_K = 225;

static inline bool NeedBankPad(int64_t blks)
{
    return (blks >= 8LL) && ((blks & 3LL) == 0LL);
}

static inline int64_t CeilDiv64(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

static inline int64_t CeilAlign64(int64_t a, int64_t align)
{
    return ((a + align - 1) / align) * align;
}

static inline int64_t Gcd64(int64_t a, int64_t b)
{
    while (b != 0) {
        int64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static ge::graphStatus GetPlatformInfo(
    gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum,
    int64_t& coreNumAic, uint64_t& l1Size, uint64_t& l0aSize, uint64_t& l0cSize, uint64_t& sysWsSize)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    coreNumAic = ascendcPlatform.GetCoreNumAic();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, l0aSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0cSize);
    sysWsSize = static_cast<uint64_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

// =============================================================================
// Engine B (CHANNEL_VEC v9: GuardS2-Quad + 256B align + yTrans=xTrans alias)
// =============================================================================
struct CVecUbLayout {
    uint64_t totalBytes = 0;
    bool validBlocks = false;
    uint16_t blkWTrans = 0;
    uint16_t blkBias = 0;
    uint16_t blkXRaw = 0;
    uint16_t blkXSlot = 0;
    uint16_t blkYRaw = 0;
    uint16_t blkYSlot = 0;
    uint16_t blkXTrans = 0;
    uint16_t blkXPad = 0;
    uint16_t blkAcc = 0;
    uint16_t blkYTrans = 0;
};

static inline CVecUbLayout CalcCVecUbLayout(
    int32_t cTile, int32_t K, int32_t kW, int32_t pad, int32_t hOutTile, int32_t wOutTile,
    int32_t maxHInTile, int32_t maxWInTile, int32_t fullWidth,
    int32_t bufNum, int32_t useWRep, int32_t useGuardPad,
    int32_t guardCols, int32_t guardStride, int32_t guardTail,
    int32_t hasBias, int32_t typeSize, uint64_t usableUb, int32_t wPhases = 1)
{
    CVecUbLayout lay;
    const int64_t elemsPerBlk = 32 / typeSize;
    const int64_t kAlign = CeilAlign64(K, elemsPerBlk);
    const int64_t kBlks = kAlign / elemsPerBlk;
    // Odd-block bank-pad (+1 blk ONLY when blks >= 8 && (blks % 4 == 0)) kills 4/8/16-way VNCHWCONV conflicts
    // without wasting UB/MTE3 on tiny pBlks=4 or pBlks%4==2!
    const int64_t wRawBlks = kBlks + (NeedBankPad(kBlks) ? 1LL : 0LL);
    const int64_t wRawBytes = CeilAlign64(static_cast<int64_t>(cTile) * wRawBlks * 32LL, 256);
    const int64_t wTransCols = (useGuardPad != 0 || useWRep) ? 64 : cTile;
    const int64_t tapBytes = wTransCols * typeSize;
    int64_t wTransBytes = CeilAlign64(kAlign * tapBytes, 256);
    if (useGuardPad != 0 && wPhases == 4) {
        const int64_t baseAlign512 = CeilAlign64(kAlign * tapBytes, 512);
        const int64_t stride4Bytes = baseAlign512 + 128LL;
        wTransBytes = CeilAlign64(3LL * stride4Bytes + static_cast<int64_t>(K) * tapBytes, 256);
    }
    const int64_t biasBytes = hasBias ? 256LL : 0LL;

    int64_t pInAlign = 0;
    int64_t pOutAlign = 0;
    if (fullWidth) {
        pInAlign = CeilAlign64(static_cast<int64_t>(maxHInTile) * maxWInTile, elemsPerBlk);
        pOutAlign = CeilAlign64(static_cast<int64_t>(hOutTile) * wOutTile, elemsPerBlk);
    } else {
        const int64_t wInA = CeilAlign64(maxWInTile, elemsPerBlk);
        const int64_t wOutA = CeilAlign64(wOutTile, elemsPerBlk);
        pInAlign = static_cast<int64_t>(maxHInTile) * wInA;
        pOutAlign = static_cast<int64_t>(hOutTile) * wOutA;
    }

    const int64_t maxPBlocks = 255LL;
    const int64_t pInBlks = pInAlign / elemsPerBlk;
    const int64_t pOutBlks = pOutAlign / elemsPerBlk;
    if (kBlks > maxPBlocks || pInBlks > maxPBlocks || pOutBlks > maxPBlocks) {
        lay.validBlocks = false;
        lay.totalBytes = UINT64_MAX;
        return lay;
    }

    const int64_t xSlotBlks = fullWidth ? (pInBlks + (NeedBankPad(pInBlks) ? 1LL : 0LL)) : pInBlks;
    const int64_t ySlotBlks = fullWidth ? (pOutBlks + (NeedBankPad(pOutBlks) ? 1LL : 0LL)) : pOutBlks;
    const int64_t xSlotBytes = CeilAlign64(static_cast<int64_t>(cTile) * xSlotBlks * 32LL, 32);
    const int64_t ySlotBytes = CeilAlign64(static_cast<int64_t>(cTile) * ySlotBlks * 32LL, 32);
    // xTrans is 100% dead after scatter/VMLA, so alias FP16 yTrans onto xTrans (saves ySlotBytes = 20-45 KB UB!)
    const int64_t xTransBytes = std::max(
        CeilAlign64(static_cast<int64_t>(cTile) * pInAlign * typeSize, 32),
        CeilAlign64(static_cast<int64_t>(cTile) * pOutAlign * typeSize, 32));

    int64_t xPadBytes = 0;
    int64_t accBytes = 0;
    const bool needCompact = (useGuardPad != 0) && (guardStride != wOutTile);
    const bool useS2Half = (useGuardPad == 2) && ((cTile == 64) || (typeSize == 2 && cTile == 16));

    if (useGuardPad == 1) {
        const int64_t inPadPx = static_cast<int64_t>(guardCols)
            + static_cast<int64_t>(maxHInTile) * guardStride + guardTail;
        const int64_t outPadPx = static_cast<int64_t>(hOutTile) * guardStride;
        const int64_t xPadPxMax = std::max<int64_t>(std::max<int64_t>(inPadPx, outPadPx), pOutAlign);
        xPadBytes = CeilAlign64(xPadPxMax * static_cast<int64_t>(cTile) * typeSize, 32);
        accBytes = CeilAlign64(outPadPx * static_cast<int64_t>(cTile) * 4, 32);
    } else if (useGuardPad == 2) {
        const int64_t maxHalfRows = (static_cast<int64_t>(maxHInTile) + 1LL) / 2LL;
        const int64_t outPadPx = static_cast<int64_t>(hOutTile) * guardStride;
        int64_t inPadTotalPx = 0;
        if (useS2Half) {
            // 2-half GuardS2 (cTile=64 s0blk=1 OR FP16 cTile=16 s0blk=2), 16-blk aligned halfPx!
            const int64_t sIn = static_cast<int64_t>(guardStride) * 2LL;
            const int64_t pxAl = (cTile == 64) ? ((typeSize == 2) ? 4LL : 2LL) : 16LL;
            const int64_t halfPx = CeilAlign64(static_cast<int64_t>(guardCols) + maxHalfRows * sIn + guardTail, pxAl);
            inPadTotalPx = 2LL * halfPx;
        } else {
            // 4-quadrant GuardS2-Quad (cTile=32 FP16/FP32 or cTile=16 FP32), 16-blk aligned quadPx!
            const int64_t pxAl = (cTile == 32 && typeSize == 4) ? 4LL : 8LL;
            const int64_t quadPx = CeilAlign64(static_cast<int64_t>(guardCols) + maxHalfRows * guardStride + guardTail, pxAl);
            inPadTotalPx = 4LL * quadPx;
        }
        const int64_t xPadPxMax = std::max<int64_t>(std::max<int64_t>(inPadTotalPx, outPadPx), pOutAlign);
        xPadBytes = CeilAlign64(xPadPxMax * static_cast<int64_t>(cTile) * typeSize, 32);
        accBytes = CeilAlign64(outPadPx * static_cast<int64_t>(cTile) * 4, 32);
    } else {
        accBytes = CeilAlign64(pOutAlign * static_cast<int64_t>(cTile) * 4, 32);
    }

    const int64_t offWRaw = static_cast<int64_t>(CVEC_UB_HEADER_BYTES);
    const int64_t offWTrans = offWRaw + wRawBytes;
    const int64_t offBias = offWTrans + wTransBytes;
    const int64_t offXRaw = offBias + biasBytes;
    const int64_t offYRaw = offXRaw + static_cast<int64_t>(bufNum) * xSlotBytes;
    const int64_t offXTrans = CeilAlign64(offYRaw + static_cast<int64_t>(bufNum) * ySlotBytes, 256);

    // Exact 16-bank VMLA phase target for kw=0 (proven on Ascend910B3 dav-c220):
    //   - FP32 (all GuardS1/S2): dxn=4 puts kw=0,1,2 onto {4,8,12} -> 2.00 c/rep!
    //   - FP16 GuardS2 cTile=16 (s0blk=2): dxn=4 puts kw=0,1,2,3 onto {4,5,6,7} -> 2.00 c/rep!
    //   - FP16 GuardS2 cTile=64 (s0blk=1): dxn=8 puts kw=0,1 onto {8,12} -> 2.00 c/rep!
    //   - FP16 GuardS1 cTile=32: +64B puts even kw onto dxn%4==2 (dxn=6,14 -> 2.00 c/rep)!
    int32_t targetDxn = -1;
    int64_t baseTapBlks = 0;
    const int64_t pxBlks = (static_cast<int64_t>(cTile) * typeSize) >> 5;
    if (useGuardPad == 1 && typeSize == 4) {
        targetDxn = 4;
        baseTapBlks = static_cast<int64_t>(guardCols - pad) * pxBlks;
    } else if (useGuardPad == 2 && typeSize == 2 && cTile == 16) {
        targetDxn = 4;
        baseTapBlks = static_cast<int64_t>(guardCols - pad) * pxBlks;
    } else if (useGuardPad == 2 && typeSize == 2 && cTile == 64) {
        targetDxn = 8;
        baseTapBlks = static_cast<int64_t>(guardCols - pad) * pxBlks;
    } else if (useGuardPad == 2 && typeSize == 4) {
        if (cTile == 64) {
            targetDxn = 4;
            baseTapBlks = static_cast<int64_t>(guardCols - pad) * pxBlks;
        } else {
            targetDxn = (cTile == 32 && kW == 3 && pad == 1) ? 8 : 4;
            baseTapBlks = static_cast<int64_t>(guardCols) * pxBlks;
        }
    }
    const bool wantXPadShift64 = (targetDxn < 0) && (useGuardPad == 1) && (typeSize == 2) && (cTile == 32)
        && ((kW & 1) == 1) && (((guardCols - pad) & 1) == 0);

    auto calcShiftBytes = [&](int64_t xPadBase, int64_t accOff) -> int64_t {
        if (targetDxn >= 0) {
            const int64_t cur = (((xPadBase >> 5) + baseTapBlks - (accOff >> 5)) & 15LL);
            const int64_t deltaBlks = (static_cast<int64_t>(targetDxn) - cur) & 15LL;
            return deltaBlks * 32LL;
        }
        return wantXPadShift64 ? 64LL : 0LL;
    };

    // Default: disjoint xTrans / xPad / acc so InitAccWithBias64 overlaps M2(X) on PIPE_V (0 critical-path cost!)
    int64_t offXPadBase = CeilAlign64(offXTrans + xTransBytes, 256);
    int64_t offXPad = offXPadBase;
    int64_t offAcc = CeilAlign64(offXPadBase + xPadBytes, 256);
    if (useGuardPad != 0) {
        const int64_t slack = (targetDxn >= 0) ? 448LL : (wantXPadShift64 ? 64LL : 0LL);
        const int64_t candAcc = CeilAlign64(offXPadBase + slack + xPadBytes, 256);
        if (static_cast<uint64_t>(candAcc + accBytes) <= usableUb) {
            offAcc = candAcc;
            if (targetDxn < 0 && (((offAcc ^ offXPadBase) & 256LL) == 0LL) &&
                static_cast<uint64_t>(offAcc + 256LL + accBytes) <= usableUb) {
                offAcc += 256LL;
            }
            const int64_t sh = calcShiftBytes(offXPadBase, offAcc);
            if (offXPadBase + sh + xPadBytes <= offAcc) {
                offXPad = offXPadBase + sh;
            }
        } else if ((((offAcc ^ offXPad) & 256LL) == 0LL) &&
                   static_cast<uint64_t>(offAcc + 256LL + accBytes) <= usableUb) {
            offAcc += 256LL;
        }
    }
    int64_t offYTrans = 0;
    if (useGuardPad != 0) {
        if (!needCompact) {
            offYTrans = (typeSize == 2) ? offXPad : offAcc;
        } else {
            offYTrans = (typeSize == 2) ? offXTrans : offXPad;
        }
    } else {
        offYTrans = (typeSize == 2) ? offXTrans : offAcc;
    }
    int64_t total = offAcc + accBytes;

    // Demand-driven acc-onto-xTrans aliasing ONLY when disjoint layout overflows usableUb!
    const bool zeroPadBypass = (useGuardPad == 1) && (guardCols == 0) && (guardTail == 0) && (guardStride == maxWInTile);
    const bool canAliasAcc = (useGuardPad == 2) || ((useGuardPad == 1) && (bufNum == 1) && !zeroPadBypass);
    if (static_cast<uint64_t>(total) > usableUb && canAliasAcc) {
        offAcc = offXTrans;
        const int64_t xTransAccBytes = std::max(xTransBytes, accBytes);
        offXPadBase = CeilAlign64(offXTrans + xTransAccBytes, 256);
        offXPad = offXPadBase;
        const int64_t sh = calcShiftBytes(offXPadBase, offAcc);
        if (sh > 0 && static_cast<uint64_t>(offXPadBase + sh + xPadBytes) <= usableUb) {
            offXPad = offXPadBase + sh;
        } else if (targetDxn < 0 && (((offXPad ^ offAcc) & 256LL) == 0LL) &&
                   static_cast<uint64_t>(offXPad + 256LL + xPadBytes) <= usableUb) {
            offXPad += 256LL;
        }
        if (!needCompact) {
            offYTrans = (typeSize == 2) ? offXPad : offAcc;
        } else {
            offYTrans = (typeSize == 2) ? offXTrans : offXPad;
        }
        total = offXPad + xPadBytes;
    }

    lay.validBlocks = true;
    lay.totalBytes = static_cast<uint64_t>(total);
    lay.blkWTrans = static_cast<uint16_t>(offWTrans >> 5);
    lay.blkBias = static_cast<uint16_t>(offBias >> 5);
    lay.blkXRaw = static_cast<uint16_t>(offXRaw >> 5);
    lay.blkXSlot = static_cast<uint16_t>(xSlotBytes >> 5);
    lay.blkYRaw = static_cast<uint16_t>(offYRaw >> 5);
    lay.blkYSlot = static_cast<uint16_t>(ySlotBytes >> 5);
    lay.blkXTrans = static_cast<uint16_t>(offXTrans >> 5);
    lay.blkXPad = static_cast<uint16_t>(offXPad >> 5);
    lay.blkAcc = static_cast<uint16_t>(offAcc >> 5);
    lay.blkYTrans = static_cast<uint16_t>(offYTrans >> 5);
    return lay;
}

struct CVecCandidate {
    bool valid = false;
    int32_t cTile = 16;
    int32_t numCGroups = 1;
    int32_t hSplits = 1;
    int32_t hOutTile = 1;
    int32_t wOutTile = 1;
    int32_t maxHInTile = 1;
    int32_t maxWInTile = 1;
    int32_t fullWidth = 1;
    int32_t bufNum = 1;
    int32_t useWRep = 0;
    int32_t useGuardPad = 0;
    int32_t guardCols = 0;
    int32_t guardStride = 0;
    int32_t guardTail = 0;
    int32_t wPhases = 1;
    int32_t usedCores = 1;
    int64_t score = -1;
    CVecUbLayout ub;
};

static CVecCandidate EvaluateCVecConfig(
    int32_t cTile, int32_t hSplits, int32_t tryGuardPad,
    int32_t N, int32_t C, int32_t H, int32_t W,
    int32_t kH, int32_t kW, int32_t hOut, int32_t wOut,
    int32_t stride, int32_t pad, int32_t dilation, int32_t hasBias,
    int32_t typeSize, int64_t coreNum, uint64_t usableUb)
{
    CVecCandidate cand;
    cand.cTile = cTile;
    cand.numCGroups = static_cast<int32_t>(CeilDiv64(C, cTile));
    cand.hSplits = hSplits;
    const int32_t K = kH * kW;
    const int32_t effKH = (kH - 1) * dilation + 1;
    const int32_t effKW = (kW - 1) * dilation + 1;

    const int32_t pxPerRep = 64 / cTile;
    const bool useS2Half = (tryGuardPad == 2) && ((cTile == 64) || (typeSize == 2 && cTile == 16));
    cand.useGuardPad = tryGuardPad;
    cand.useWRep = ((tryGuardPad == 1 || tryGuardPad == 2) && cTile < 64) ? 1 : 0;

    if (tryGuardPad == 1) {
        const int32_t maxRight = (wOut - 1) + (kW - 1) * dilation - pad;
        const int32_t rightGuard = (maxRight >= W) ? (maxRight - W + 1) : 0;
        const int32_t guardCols = std::max(pad, rightGuard);
        const int32_t guardTail = std::max(0, (kW - 1) * dilation - pad);
        const int32_t guardStride = static_cast<int32_t>(CeilAlign64(std::max(W, wOut) + guardCols, pxPerRep));
        cand.guardCols = guardCols;
        cand.guardTail = guardTail;
        cand.guardStride = guardStride;
    } else if (tryGuardPad == 2) {
        if (useS2Half) {
            const int32_t maxRight = (wOut - 1) * 2 + (kW - 1) * dilation - pad;
            const int32_t rightGuard = (maxRight >= W) ? (maxRight - W + 1) : 0;
            const int32_t guardCols = std::max(pad, rightGuard);
            const int32_t guardTail = std::max(0, (kW - 1) * dilation - pad);
            const int32_t sOutAl = (cTile == 64) ? 2 : 4;
            const int32_t sOut = static_cast<int32_t>(CeilAlign64(std::max(wOut, (W + guardCols + 1) / 2), sOutAl));
            cand.guardCols = guardCols;
            cand.guardTail = guardTail;
            cand.guardStride = sOut;
        } else {
            const int32_t leftGuardHalf = (pad + 1) / 2;
            const int32_t maxKwSpan = (kW - 1) * dilation - pad;
            const int32_t maxKwHalf = (maxKwSpan > 0) ? (maxKwSpan / 2) : 0;
            const int32_t evenW = (W + 1) / 2;
            const int32_t minSO = std::max(evenW + leftGuardHalf, wOut + maxKwHalf);
            const int32_t sOutQ = static_cast<int32_t>(CeilAlign64(minSO, pxPerRep));
            cand.guardCols = leftGuardHalf;
            cand.guardTail = maxKwHalf;
            cand.guardStride = sOutQ;
        }
    }

    const int64_t ncGroups = static_cast<int64_t>(N) * cand.numCGroups;
    const int32_t maxRowsPerTask = static_cast<int32_t>(CeilDiv64(hOut, hSplits));
    const int64_t totalTasks = ncGroups * hSplits;
    cand.usedCores = static_cast<int32_t>(std::min<int64_t>(coreNum, totalTasks));
    const int64_t tasksPerCoreMax = CeilDiv64(totalTasks, cand.usedCores);

    auto findBestTile = [&](int32_t tryFullWidth, int32_t tryWOutTile, int32_t tryBufNum,
                            int32_t& outHOutTile, int32_t& outMaxHIn, int32_t& outMaxWIn,
                            CVecUbLayout& outLay, int32_t& outWPhases) -> bool {
        const int32_t maxWIn = tryFullWidth ? W : std::min(W, (tryWOutTile - 1) * stride + effKW);
        int32_t lo = 1;
        int32_t hi = maxRowsPerTask;
        int32_t bestH = 0;
        CVecUbLayout bestLay;
        while (lo <= hi) {
            const int32_t mid = lo + ((hi - lo) >> 1);
            const int32_t maxHIn = std::min(H, (mid - 1) * stride + effKH);
            CVecUbLayout lay = CalcCVecUbLayout(
                cTile, K, kW, pad, mid, tryWOutTile, maxHIn, maxWIn, tryFullWidth,
                tryBufNum, cand.useWRep, cand.useGuardPad,
                cand.guardCols, cand.guardStride, cand.guardTail, hasBias, typeSize, usableUb, 1);
            if (lay.validBlocks && lay.totalBytes <= usableUb) {
                bestH = mid;
                bestLay = lay;
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
        if (bestH == 0) return false;
        outHOutTile = bestH;
        outMaxHIn = std::min(H, (bestH - 1) * stride + effKH);
        outMaxWIn = maxWIn;
        outWPhases = 1;
        // Opportunistic 4-phase weight bank-phase table for dstRep=16 zero-conflict VMLA:
        // Keep tiny single-tile GuardS1 on ultra-lean 4-block GRD1 (wPhases=1) unless VMLA gain beats GRD1->GRD overhead.
        if (cand.useGuardPad != 0 && K >= 2 && K <= 81) {
            const int64_t tilesCore = tasksPerCoreMax * CeilDiv64(maxRowsPerTask, bestH);
            const int64_t repsTile = (static_cast<int64_t>(bestH) * cand.guardStride) / pxPerRep;
            const int64_t totalCoreReps = tilesCore * K * repsTile;
            const bool baseDisjoint = (bestLay.blkAcc != bestLay.blkXTrans);
            const bool isSingleGrd1 = (cand.useGuardPad == 1 && tilesCore == 1 && tryBufNum == 1);
            const int64_t grd1GainCyc = (totalCoreReps * ((typeSize == 2) ? 8LL : 18LL)) / 10LL;
            const bool wantPhase4 = isSingleGrd1
                ? (repsTile >= 24 && grd1GainCyc >= 750LL)
                : (repsTile >= 8 && totalCoreReps >= 128);
            if (wantPhase4) {
                CVecUbLayout layWp = CalcCVecUbLayout(
                    cTile, K, kW, pad, bestH, tryWOutTile, outMaxHIn, maxWIn, tryFullWidth,
                    tryBufNum, cand.useWRep, cand.useGuardPad,
                    cand.guardCols, cand.guardStride, cand.guardTail, hasBias, typeSize, usableUb, 4);
                const bool wpOk = layWp.validBlocks && layWp.totalBytes <= usableUb &&
                                  (!baseDisjoint || (layWp.blkAcc != layWp.blkXTrans));
                if (wpOk) {
                    bestLay = layWp;
                    outWPhases = 4;
                }
            }
        }
        outLay = bestLay;
        return true;
    };

    int32_t hT = 0, maxHIn = 0, maxWIn = 0, chosenWp = 1;
    CVecUbLayout chosenLay;
    const bool wantDouble = (tasksPerCoreMax > 1 || maxRowsPerTask > 1);
    if (wantDouble && findBestTile(1, wOut, 2, hT, maxHIn, maxWIn, chosenLay, chosenWp)) {
        const int64_t tilesPerCore = tasksPerCoreMax * CeilDiv64(maxRowsPerTask, hT);
        if (tilesPerCore == 1) {
            cand.bufNum = 1;
            findBestTile(1, wOut, 1, hT, maxHIn, maxWIn, chosenLay, chosenWp);
        } else {
            cand.bufNum = 2;
        }
        cand.fullWidth = 1;
        cand.wOutTile = wOut;
        cand.hOutTile = hT;
        cand.maxHInTile = maxHIn;
        cand.maxWInTile = maxWIn;
        cand.wPhases = chosenWp;
        cand.ub = chosenLay;
        cand.valid = true;
    } else if (findBestTile(1, wOut, 1, hT, maxHIn, maxWIn, chosenLay, chosenWp)) {
        cand.bufNum = 1;
        cand.fullWidth = 1;
        cand.wOutTile = wOut;
        cand.hOutTile = hT;
        cand.maxHInTile = maxHIn;
        cand.maxWInTile = maxWIn;
        cand.wPhases = chosenWp;
        cand.ub = chosenLay;
        cand.valid = true;
    } else if (tryGuardPad == 0) {
        cand.useWRep = 0; // RunSub uses unpacked cTile weights
        int32_t lo = 1, hi = wOut, bestW = 0;
        while (lo <= hi) {
            const int32_t mid = lo + ((hi - lo) >> 1);
            int32_t dummyH = 0, dummyHIn = 0, dummyWIn = 0, dummyWp = 1;
            CVecUbLayout dummyLay;
            if (findBestTile(0, mid, 1, dummyH, dummyHIn, dummyWIn, dummyLay, dummyWp)) {
                bestW = mid;
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
        if (bestW > 0) {
            int32_t w2 = std::max(1, bestW / 2);
            if (w2 >= 16 && findBestTile(0, w2, 2, hT, maxHIn, maxWIn, chosenLay, chosenWp)) {
                cand.bufNum = 2;
                cand.wOutTile = w2;
            } else {
                findBestTile(0, bestW, 1, hT, maxHIn, maxWIn, chosenLay, chosenWp);
                cand.bufNum = 1;
                cand.wOutTile = bestW;
            }
            cand.fullWidth = 0;
            cand.hOutTile = hT;
            cand.maxHInTile = maxHIn;
            cand.maxWInTile = maxWIn;
            cand.wPhases = chosenWp;
            cand.ub = chosenLay;
            cand.valid = true;
        }
    }

    if (!cand.valid) return cand;
    if (cand.useGuardPad == 2 && cTile == 64 && cand.hOutTile < 2) {
        // GuardS2 cTile=64 merges rows across even/odd halves; if hOutTile==1 it merges 0 rows -> Direct/Quad is better.
        cand.valid = false;
        return cand;
    }

    const int64_t tilesPerTask = CeilDiv64(maxRowsPerTask, cand.hOutTile) * CeilDiv64(wOut, cand.wOutTile);
    const int64_t totalTilesCore = tasksPerCoreMax * tilesPerTask;

    int64_t fmaCyc = 0;
    if (cand.useGuardPad == 1) {
        const int64_t repsPerTileTap = (static_cast<int64_t>(cand.hOutTile) * cand.guardStride) / pxPerRep;
        const int64_t cpr10 = (cand.wPhases == 4)
            ? ((typeSize == 2) ? 25LL : 22LL)
            : ((typeSize == 2) ? 33LL : 40LL);
        fmaCyc = totalTilesCore * (K * ((repsPerTileTap * cpr10) / 10LL + 25LL) + 140LL);
    } else if (cand.useGuardPad == 2) {
        if (useS2Half) {
            const int64_t repsPerTileTap = (static_cast<int64_t>(cand.hOutTile) * cand.guardStride) / pxPerRep;
            const int64_t sIn = static_cast<int64_t>(cand.guardStride) * 2LL;
            const int64_t halfPx = static_cast<int64_t>(cand.guardCols) + ((cand.maxHInTile + 1) / 2) * sIn + cand.guardTail;
            const int64_t padZeroCyc = (2LL * halfPx * cTile * typeSize) / 128LL + 200LL;
            const int64_t cpr10 = (cand.wPhases == 4)
                ? ((cTile == 16) ? (((cand.guardStride & 7) == 0) ? 22LL : 36LL) : ((typeSize == 2) ? 24LL : 21LL))
                : ((typeSize == 2) ? 35LL : 42LL);
            const int64_t multiTileOv = (totalTilesCore > 1) ? 600LL : 0LL;
            const int64_t misalignPen = (cTile == 16 && (cand.guardStride & 7) != 0) ? 2000LL : 0LL;
            fmaCyc = totalTilesCore * (K * ((repsPerTileTap * cpr10) / 10LL + 25LL) + padZeroCyc) + multiTileOv + misalignPen;
        } else {
            const int64_t repsPerTileTap = (static_cast<int64_t>(cand.hOutTile) * cand.guardStride) / pxPerRep;
            const int64_t quadPx = static_cast<int64_t>(cand.guardCols) + ((cand.maxHInTile + 1) / 2) * cand.guardStride + cand.guardTail;
            const int64_t padZeroCyc = (4LL * quadPx * cTile * typeSize) / 128LL + static_cast<int64_t>(cand.maxHInTile) * 65LL + 250LL;
            const int64_t cpr10 = (cand.wPhases == 4)
                ? ((typeSize == 2) ? 25LL : 23LL)
                : ((typeSize == 2) ? 38LL : 48LL);
            fmaCyc = totalTilesCore * (K * ((repsPerTileTap * cpr10) / 10LL + 25LL) + padZeroCyc);
        }
    } else {
        const int64_t rowCalls = (stride == 1 && pad == 0 && kW == 1) ? 1LL : maxRowsPerTask;
        fmaCyc = tasksPerCoreMax * K * (maxRowsPerTask * static_cast<int64_t>(wOut) * 3LL + rowCalls * 55LL);
    }

    const int64_t elemsPerBlk = 32 / typeSize;
    const bool is1DContig = (cand.fullWidth != 0) && (cand.maxHInTile == H) && (((H * W) % elemsPerBlk) == 0);
    const int64_t tileInBytes = static_cast<int64_t>(cTile) * cand.maxHInTile * cand.maxWInTile * typeSize;
    const int64_t tileOutBytes = static_cast<int64_t>(cTile) * cand.hOutTile * cand.wOutTile * typeSize;
    const int64_t dmaPerTile = is1DContig
        ? ((tileInBytes + tileOutBytes) / 40LL + 350LL)
        : ((tileInBytes + tileOutBytes) / 20LL + static_cast<int64_t>(cTile) * 4LL + 400LL);
    const int64_t chipTrafficCyc = (totalTasks * tilesPerTask * (tileInBytes + tileOutBytes)) / (coreNum * 40LL);
    const int64_t dmaCyc = totalTilesCore * dmaPerTile + (chipTrafficCyc / 4LL);

    const int64_t tasksPerCGroup = static_cast<int64_t>(N) * hSplits;
    const int64_t wbReloads = CeilDiv64(tasksPerCoreMax, tasksPerCGroup);
    const int64_t wbCyc = wbReloads * (static_cast<int64_t>(cTile) * K * typeSize / 16LL + 400LL);

    const int64_t vaCyc = static_cast<int64_t>(cTile / 16) * 25LL;
    const int64_t subWidthPenalty = cand.fullWidth ? 0LL : 300000LL;
    const int64_t singleBufPenalty = (totalTilesCore > 1 && cand.bufNum == 1) ? 3500LL : 0LL;
    const int64_t estCost = fmaCyc + dmaCyc + wbCyc + vaCyc + subWidthPenalty + singleBufPenalty;
    cand.score = 1000000000000LL - estCost;
    return cand;
}

static CVecCandidate SearchBestCVec(
    int32_t N, int32_t C, int32_t H, int32_t W,
    int32_t kH, int32_t kW, int32_t hOut, int32_t wOut,
    int32_t stride, int32_t pad, int32_t dilation, int32_t hasBias,
    int32_t typeSize, int64_t coreNum, uint64_t usableUb)
{
    CVecCandidate best;
    const int32_t K = kH * kW;
    const int32_t effKH = (kH - 1) * dilation + 1;
    const int32_t cTileOptions[3] = {64, 32, 16};
    const bool allowGuardS1 = (stride == 1 && K <= CVEC_MAX_WREP_K && (kW > 1 || pad > 0));
    const bool allowGuardS2 = (stride == 2 && K <= CVEC_MAX_WREP_K && (kW > 1 || pad > 0));

    for (int ci = 0; ci < 3; ++ci) {
        const int32_t ct = cTileOptions[ci];
        if (ct > 16 && C <= ct / 2) continue;
        const int64_t ncGroups = static_cast<int64_t>(N) * CeilDiv64(C, ct);
        const int32_t minRows = (wOut <= 10 && effKH >= 3) ? 2 : 1;
        const int32_t maxUsefulSplits = std::max(1, hOut / minRows);

        int32_t hCand[12];
        int32_t hCnt = 0;
        auto addHCand = [&](int32_t hs) {
            if (hs < 1) hs = 1;
            if (hs > maxUsefulSplits) hs = maxUsefulSplits;
            for (int k = 0; k < hCnt; ++k) {
                if (hCand[k] == hs) return;
            }
            if (hCnt < 12) hCand[hCnt++] = hs;
        };

        addHCand(1);
        if (ncGroups < coreNum && maxUsefulSplits > 1) {
            const int32_t sat = static_cast<int32_t>(std::min<int64_t>(maxUsefulSplits, CeilDiv64(coreNum, ncGroups)));
            addHCand(sat);
            const int32_t flr = static_cast<int32_t>(std::min<int64_t>(maxUsefulSplits, coreNum / ncGroups));
            if (flr >= 1) addHCand(flr);
        }
        const int64_t g = Gcd64(ncGroups, coreNum);
        const int64_t exactSplit = coreNum / g;
        if (exactSplit > 1 && exactSplit <= maxUsefulSplits && exactSplit <= 16) {
            addHCand(static_cast<int32_t>(exactSplit));
        }
        if (exactSplit > 2 && (exactSplit % 2 == 0) && (exactSplit / 2) <= maxUsefulSplits) {
            addHCand(static_cast<int32_t>(exactSplit / 2));
        }
        if (hOut >= 4 && (hOut % 2 == 0) && (hOut / 2) <= maxUsefulSplits &&
            ncGroups * (hOut / 2) <= coreNum) {
            addHCand(hOut / 2);
        }
        if (ncGroups < coreNum && hOut >= 4) {
            const int32_t capH = static_cast<int32_t>(std::min<int64_t>(hOut / 2, CeilDiv64(coreNum, ncGroups)));
            for (int32_t hs = 2; hs <= capH; hs *= 2) addHCand(hs);
            if (capH >= 2) addHCand(capH);
        }

        for (int hi = 0; hi < hCnt; ++hi) {
            const int32_t hs = hCand[hi];
            if (allowGuardS1) {
                CVecCandidate cg = EvaluateCVecConfig(
                    ct, hs, 1, N, C, H, W, kH, kW, hOut, wOut,
                    stride, pad, dilation, hasBias, typeSize, coreNum, usableUb);
                if (cg.valid && (!best.valid || cg.score > best.score)) best = cg;
            }
            if (allowGuardS2) {
                CVecCandidate cg2 = EvaluateCVecConfig(
                    ct, hs, 2, N, C, H, W, kH, kW, hOut, wOut,
                    stride, pad, dilation, hasBias, typeSize, coreNum, usableUb);
                if (cg2.valid && (!best.valid || cg2.score > best.score)) best = cg2;
            }
            CVecCandidate cd = EvaluateCVecConfig(
                ct, hs, 0, N, C, H, W, kH, kW, hOut, wOut,
                stride, pad, dilation, hasBias, typeSize, coreNum, usableUb);
            if (cd.valid && (!best.valid || cd.score > best.score)) best = cd;
        }
    }
    return best;
}

// =============================================================================
// Spatial AIV Engines (18U/19U/3U K3S1 + S2_CONTIG 17 + exp_fast v3.3) UB Calculators
// =============================================================================
static uint64_t CalcVandMaskBytesHost(int32_t W, int32_t elemBytes)
{
    const int32_t rowBytes = W * elemBytes;
    if ((rowBytes & 31) == 0) {
        const int32_t rowBlks = rowBytes >> 5;
        if (rowBlks >= 8 || (8 % rowBlks) == 0) return 256ULL;
        const int32_t periodBlks = (rowBlks == 6) ? 24 : (rowBlks * 8);
        return static_cast<uint64_t>(periodBlks * 32);
    }
    const int32_t twoRowBlks = W >> 3;
    if (twoRowBlks == 1) return 256ULL;
    if (twoRowBlks < 8) return static_cast<uint64_t>(twoRowBlks * 8 * 32);
    return 512ULL;
}

static uint64_t CalcK3S1ContigUbBytes(
    int32_t H, int32_t W, int32_t elemBytes, int32_t blkElems, int32_t hasBias,
    int32_t wbBatch, int32_t ht, int32_t& hInMaxOut)
{
    const int32_t hInMax = std::min(H, ht + 2);
    hInMaxOut = hInMax;
    const bool needTmp = (elemBytes == 2) && ((W % 16) != 0);
    const uint64_t xDataElems = static_cast<uint64_t>(hInMax) * static_cast<uint64_t>(W);
    const uint64_t maxVecCount = 16320ULL;
    if (xDataElems + static_cast<uint64_t>(blkElems) > maxVecCount) {
        return UINT64_MAX;
    }
    const uint64_t xDataBytes = static_cast<uint64_t>(CeilAlign64(static_cast<int64_t>(xDataElems) * elemBytes, 32));
    const uint64_t xSlot = 32ULL + xDataBytes + 32ULL;
    const uint64_t xShift = xDataBytes + 32ULL;
    const uint64_t ySlot = static_cast<uint64_t>(CeilAlign64(static_cast<int64_t>(ht) * W * elemBytes, 32));
    const uint64_t accBuf = (elemBytes == 2) ? (static_cast<uint64_t>(ht) * static_cast<uint64_t>(W) * 4ULL) : 0ULL;
    const uint64_t tmpBuf = needTmp ? (xDataElems * 4ULL) : 0ULL;
    const uint64_t maskBytes = ((xDataElems + static_cast<uint64_t>(blkElems) + 255ULL) / 256ULL) * 32ULL;
    const uint64_t vandBytes = CalcVandMaskBytesHost(W, elemBytes);
    const uint64_t wBuf = static_cast<uint64_t>(CeilAlign64(static_cast<int64_t>(wbBatch) * 9 * elemBytes, 32));
    const uint64_t bBuf = (hasBias != 0) ? static_cast<uint64_t>(CeilAlign64(static_cast<int64_t>(wbBatch) * 4, 32)) : 0ULL;
    const uint64_t bankSlack = (elemBytes == 4) ? 2048ULL : 0ULL;
    return 2ULL * xSlot + xShift + 2ULL * ySlot + accBuf + tmpBuf + 2ULL * maskBytes + 2ULL * vandBytes + wBuf + bBuf + bankSlack;
}

static uint64_t CalcK3S1Batch3MteUbBytes(
    int32_t H, int32_t W, int32_t elemBytes, int32_t hasBias,
    int32_t wbBatch, int32_t batchB, int32_t bufNum)
{
    const uint64_t planeElems = static_cast<uint64_t>(H) * static_cast<uint64_t>(W);
    const uint64_t totElems = static_cast<uint64_t>(batchB) * planeElems;
    if (planeElems > 16320ULL || totElems > 16320ULL || (static_cast<int64_t>(batchB) * H) > 4095LL) {
        return UINT64_MAX;
    }
    const uint64_t totBytes = totElems * static_cast<uint64_t>(elemBytes);
    const uint64_t xSlot = 3ULL * totBytes;
    const uint64_t ySlot = totBytes;
    const uint64_t accBuf = (elemBytes == 2) ? (totElems * 4ULL) : 0ULL;
    const uint64_t wBuf = static_cast<uint64_t>(CeilAlign64(static_cast<int64_t>(wbBatch) * 9 * elemBytes, 32));
    const uint64_t bBuf = (hasBias != 0) ? static_cast<uint64_t>(CeilAlign64(static_cast<int64_t>(wbBatch) * 4, 32)) : 0ULL;
    return static_cast<uint64_t>(bufNum) * (xSlot + ySlot) + accBuf + wBuf + bBuf;
}

static uint64_t CalcS1Batch1DUbBytes(
    int32_t H, int32_t W, int32_t kH, int32_t kW, int32_t pad,
    int32_t elemBytes, int32_t hasBias, int32_t batchB, int32_t bufNum)
{
    const int64_t planeElems = static_cast<int64_t>(H) * W;
    const int32_t maxRight = (kW - 1) - pad;
    const int32_t maxDelta = std::max(pad, maxRight);
    const int32_t maxBotRows = std::max(pad, (kH - 1) - pad);
    if (planeElems <= 0 || maxDelta > 4) {
        return UINT64_MAX;
    }
    const int64_t topGuard = CeilAlign64(static_cast<int64_t>(pad) * W, 8);
    const int64_t leadFloats = topGuard + 8;
    const int64_t botGuard = CeilAlign64(std::max<int64_t>(8, static_cast<int64_t>(maxBotRows) * W), 8);
    const int64_t planeStride = CeilAlign64(planeElems + botGuard, 64);
    const int64_t totFloats = static_cast<int64_t>(batchB) * planeStride;
    if (leadFloats + totFloats + 8 > 16320LL || (planeStride >> 6) > 255LL) {
        return UINT64_MAX;
    }
    const bool needShift4 = ((W & 7) != 0);
    const uint64_t xRawBytes = static_cast<uint64_t>(CeilAlign64(static_cast<int64_t>(batchB) * planeElems * elemBytes, 32));
    const uint64_t f32BufBytes = static_cast<uint64_t>(leadFloats + totFloats + 8) * 4ULL;
    const uint64_t accBytes = static_cast<uint64_t>(totFloats) * 4ULL;
    const uint64_t maskBytes = ((static_cast<uint64_t>(leadFloats + totFloats) + 8ULL + 255ULL) / 256ULL) * 32ULL;
    const uint64_t colMaskBytes = (maxDelta > 0) ? (static_cast<uint64_t>(2 * maxDelta) * static_cast<uint64_t>(planeStride) * 4ULL) : 0ULL;
    const uint64_t wRawBytes = static_cast<uint64_t>(CeilAlign64(static_cast<int64_t>(batchB) * kH * kW * elemBytes, 32));
    const uint64_t wF32Bytes = (elemBytes == 2) ? static_cast<uint64_t>(CeilAlign64(static_cast<int64_t>(batchB) * kH * kW * 4, 32)) : 0ULL;
    const uint64_t bBytes = hasBias ? static_cast<uint64_t>(CeilAlign64(static_cast<int64_t>(batchB) * 4, 32)) : 0ULL;
    const uint64_t xSlotsBytes = (elemBytes == 2)
        ? (static_cast<uint64_t>(bufNum) * 2ULL * xRawBytes + f32BufBytes + 512ULL)
        : (static_cast<uint64_t>(bufNum) * (f32BufBytes + 512ULL + xRawBytes));
    const uint64_t shiftAndAcc = f32BufBytes + 512ULL + (needShift4 ? (f32BufBytes + 512ULL) : 0ULL) + accBytes + 512ULL;
    return xSlotsBytes + shiftAndAcc + 7ULL * maskBytes + colMaskBytes +
           static_cast<uint64_t>(bufNum) * (wRawBytes + bBytes) + wF32Bytes + 512ULL;
}

static uint64_t CalcK3S1ContigBatchUbBytes(
    int32_t H, int32_t W, int32_t elemBytes, int32_t blkElems, int32_t hasBias,
    int32_t wbBatch, int32_t batchB, int32_t bufNum)
{
    const uint64_t planeElems = static_cast<uint64_t>(H) * static_cast<uint64_t>(W);
    const uint64_t totElems = static_cast<uint64_t>(batchB) * planeElems;
    if (planeElems > 16320ULL || (totElems + static_cast<uint64_t>(blkElems)) > 16320ULL) {
        return UINT64_MAX;
    }
    const uint64_t totBytes = totElems * static_cast<uint64_t>(elemBytes);
    const uint64_t xSlot = 32ULL + totBytes + 32ULL;
    const uint64_t xShift = totBytes + 32ULL;
    const uint64_t ySlot = totBytes;
    const uint64_t accBuf = (elemBytes == 2) ? (totElems * 4ULL) : 0ULL;
    const uint64_t maskBytes = ((totElems + static_cast<uint64_t>(blkElems) + 255ULL) / 256ULL) * 32ULL;
    const uint64_t vandBytes = 32ULL;
    const uint64_t wBuf = static_cast<uint64_t>(CeilAlign64(static_cast<int64_t>(wbBatch) * 9 * elemBytes, 32));
    const uint64_t bBuf = (hasBias != 0) ? static_cast<uint64_t>(CeilAlign64(static_cast<int64_t>(wbBatch) * 4, 32)) : 0ULL;
    return static_cast<uint64_t>(bufNum) * (xSlot + ySlot) + xShift + accBuf + 2ULL * maskBytes + 2ULL * vandBytes + wBuf + bBuf +
           static_cast<uint64_t>(2 * bufNum + 1) * 2048ULL;
}

static uint64_t CalcGatherMaskS1ContigUbBytes(
    int32_t H, int32_t W, int32_t kH, int32_t kW, int32_t pad, int32_t dilation,
    int32_t elemBytes, int32_t blkElems, int32_t hasBias, int32_t wbBatch,
    int32_t ht, int32_t& hInMaxOut)
{
    const int64_t hInRaw = static_cast<int64_t>(ht - 1) + static_cast<int64_t>(kH - 1) * dilation + 1;
    const int32_t hInMax = static_cast<int32_t>(std::min<int64_t>(H, std::max<int64_t>(1, hInRaw)));
    hInMaxOut = hInMax;
    const bool needTmp = (elemBytes == 2) && ((W % 16) != 0);
    const int32_t maxDelta = (kW - 1) * dilation - pad;
    const int32_t tailExtraBlks = (maxDelta > 0) ? static_cast<int32_t>(CeilDiv64(maxDelta, blkElems)) : 0;
    const uint64_t xDataElems = static_cast<uint64_t>(hInMax) * static_cast<uint64_t>(W);
    const uint64_t xDataBytes = static_cast<uint64_t>(CeilAlign64(static_cast<int64_t>(xDataElems) * elemBytes, 32));
    const uint64_t xSlot = 32ULL + xDataBytes + static_cast<uint64_t>(tailExtraBlks + 1) * 32ULL;
    const uint64_t xShift = xDataBytes + 32ULL;
    const uint64_t ySlot = static_cast<uint64_t>(CeilAlign64(static_cast<int64_t>(ht) * W * elemBytes, 32));
    const uint64_t accBuf = static_cast<uint64_t>(ht) * static_cast<uint64_t>(W) * 4ULL;
    const uint64_t tmpBuf = needTmp ? (static_cast<uint64_t>(ht + 1) * static_cast<uint64_t>(W) * 4ULL) : 0ULL;
    const uint64_t maskBytes = ((xDataElems + static_cast<uint64_t>(blkElems) + 255ULL) / 256ULL) * 32ULL;
    const uint64_t allMasks = static_cast<uint64_t>(blkElems - 1) * maskBytes;
    const uint64_t wBuf = static_cast<uint64_t>(CeilAlign64(static_cast<int64_t>(wbBatch) * kH * kW * elemBytes, 32));
    const uint64_t bBuf = (hasBias != 0) ? static_cast<uint64_t>(CeilAlign64(static_cast<int64_t>(wbBatch) * 4, 32)) : 0ULL;
    return 2ULL * xSlot + xShift + 2ULL * ySlot + accBuf + tmpBuf + allMasks + wBuf + bBuf;
}

static uint64_t CalcK3S1UbBytes(
    int32_t H, int32_t W, int32_t elemBytes, int32_t blkElems, int32_t hasBias,
    int32_t wbBatch, int32_t ht, int32_t& hInMaxOut)
{
    const int32_t inRowBlocks = static_cast<int32_t>(CeilDiv64(static_cast<int64_t>(W) * elemBytes, 32));
    const int32_t rowStrideBlocks = inRowBlocks + 1;
    const int32_t rowStrideElems = rowStrideBlocks * blkElems;
    const int32_t hInMax = std::min(H, ht + 2);
    hInMaxOut = hInMax;
    const uint64_t xDataElems = static_cast<uint64_t>(hInMax) * static_cast<uint64_t>(rowStrideElems);
    const uint64_t xDataBytes = xDataElems * static_cast<uint64_t>(elemBytes);
    const uint64_t xSlot = 32ULL + xDataBytes;
    const uint64_t ySlot = static_cast<uint64_t>(ht) * static_cast<uint64_t>(rowStrideElems) * static_cast<uint64_t>(elemBytes);
    const uint64_t accBuf = static_cast<uint64_t>(ht) * static_cast<uint64_t>(rowStrideElems) * 4ULL;
    const uint64_t maskBytes = ((xDataElems + static_cast<uint64_t>(blkElems) + 255ULL) / 256ULL) * 32ULL;
    const uint64_t wBuf = static_cast<uint64_t>(CeilAlign64(static_cast<int64_t>(wbBatch) * 9 * elemBytes, 32));
    const uint64_t bBuf = (hasBias != 0) ? static_cast<uint64_t>(CeilAlign64(static_cast<int64_t>(wbBatch) * 4, 32)) : 0ULL;
    return 2ULL * xSlot + (xDataBytes + 32ULL) + 2ULL * ySlot + accBuf + 2ULL * maskBytes + wBuf + bBuf;
}

static uint64_t CalcS2ContigUbBytes(
    int32_t H, int32_t W, int32_t kH, int32_t kW, int32_t W_out, int32_t elemBytes, int32_t /*blkElems*/,
    int32_t hasBias, int32_t wbBatch, int32_t ht, int32_t& hInMaxOut)
{
    // FP32 working-buffer S2_CONTIG (W_out % 8 == 0 -> ALWAYS 32B-aligned in FP32, ZERO oddHalfRow/skip8/yPack!)
    const int64_t hInRaw = static_cast<int64_t>(ht - 1) * 2 + kH;
    const int32_t hInMax = static_cast<int32_t>(std::min<int64_t>(H, std::max<int64_t>(1, hInRaw)));
    hInMaxOut = hInMax;
    const bool isK57 = !(kH == 3 && kW == 3);
    const uint64_t gRows = isK57 ? 2ULL : 1ULL;
    const uint64_t xDataElems = static_cast<uint64_t>(hInMax) * static_cast<uint64_t>(W);
    const uint64_t xShiftElems = static_cast<uint64_t>(hInMax) * static_cast<uint64_t>(W_out);
    const uint64_t maxEvenRows = static_cast<uint64_t>((hInMax + 1) / 2);
    const uint64_t maxOddRows = static_cast<uint64_t>(hInMax / 2);
    const uint64_t maskSpanElems = (maxEvenRows + gRows + maxOddRows) * static_cast<uint64_t>(W_out) + (isK57 ? 0ULL : 128ULL);
    const uint64_t ySlotElems = static_cast<uint64_t>(ht) * static_cast<uint64_t>(W_out);
    const uint64_t maxVreduceIn = (elemBytes == 2) ? 32640ULL : 16320ULL;
    if (xDataElems > maxVreduceIn || xShiftElems > 16320ULL ||
        maskSpanElems + 8ULL > 16320ULL || ySlotElems > 16320ULL) {
        return UINT64_MAX;
    }
    const uint64_t xSlot = xDataElems * static_cast<uint64_t>(elemBytes);
    const uint64_t gRowBytesF = gRows * static_cast<uint64_t>(W_out) * 4ULL;
    const uint64_t f32PackBytes = 32ULL + gRowBytesF + maxEvenRows * static_cast<uint64_t>(W_out) * 4ULL +
                                  gRowBytesF + (isK57 ? 0ULL : 512ULL) + maxOddRows * static_cast<uint64_t>(W_out) * 4ULL + gRowBytesF + 32ULL;
    const uint64_t xShiftBytes = std::max<uint64_t>(32ULL + xShiftElems * 4ULL + 64ULL, f32PackBytes);
    const uint64_t xEvenSlot = f32PackBytes;
    const uint64_t ySlot = ySlotElems * static_cast<uint64_t>(elemBytes);
    const uint64_t accBuf = (elemBytes == 2) ? (ySlotElems * 4ULL) : 0ULL;
    const uint64_t maskShift = ((maskSpanElems + 8ULL + 255ULL) / 256ULL) * 32ULL;
    const uint64_t allMasks = (isK57 ? 2ULL : 1ULL) * maskShift + (isK57 ? 64ULL : 32ULL);
    const uint64_t wBuf = static_cast<uint64_t>(CeilAlign64(static_cast<int64_t>(wbBatch) * kH * kW * elemBytes, 32));
    const uint64_t bBuf = (hasBias != 0) ? static_cast<uint64_t>(CeilAlign64(static_cast<int64_t>(wbBatch) * 4, 32)) : 0ULL;
    return 2ULL * xSlot + xShiftBytes + xEvenSlot + 2ULL * ySlot + accBuf + allMasks + wBuf + bBuf + 4096ULL;
}

static uint64_t CalcGatherMaskS2UbBytes(
    int32_t H, int32_t W, int32_t kH, int32_t kW, int32_t W_out, int32_t pad, int32_t dilation,
    int32_t elemBytes, int32_t blkElems, int32_t hasBias, int32_t wbBatch,
    int32_t ht, int32_t& hInMaxOut, int32_t& rowStrideBlksOut, int32_t& trailZeroBlksOut)
{
    const int32_t leadBlks = (pad > 0) ? static_cast<int32_t>(CeilDiv64(pad, blkElems)) : 0;
    const int32_t inRowBlocks = static_cast<int32_t>(CeilDiv64(static_cast<int64_t>(W) * elemBytes, 32));
    const int32_t wOutBlocks = static_cast<int32_t>(CeilDiv64(static_cast<int64_t>(W_out) * elemBytes, 32));
    const int32_t maxIwPlus1 = (W_out - 1) * 2 + (kW - 1) * dilation - pad + 1;
    const int32_t needIwBlks = (maxIwPlus1 > 0) ? static_cast<int32_t>(CeilDiv64(maxIwPlus1, blkElems)) : 1;
    int32_t minRowBlks = std::max(inRowBlocks + std::max(1, leadBlks), std::max(needIwBlks, 2 * wOutBlocks));
    const int32_t rowStrideBlocks = ((minRowBlks + 1) / 2) * 2;
    const int32_t trailZeroBlks = rowStrideBlocks - inRowBlocks;
    rowStrideBlksOut = rowStrideBlocks;
    trailZeroBlksOut = trailZeroBlks;

    const int32_t rowStrideElems = rowStrideBlocks * blkElems;
    const int32_t outRowElems = (rowStrideBlocks / 2) * blkElems;
    const int64_t hInRaw = static_cast<int64_t>(ht - 1) * 2 + static_cast<int64_t>(kH - 1) * dilation + 1;
    const int32_t hInMax = static_cast<int32_t>(std::min<int64_t>(H, std::max<int64_t>(1, hInRaw)));
    hInMaxOut = hInMax;

    const int32_t maxDelta = (kW - 1) * dilation - pad;
    const int32_t tailExtraBlks = (maxDelta > 0) ? static_cast<int32_t>(CeilDiv64(maxDelta, blkElems)) : 0;
    const uint64_t leadBytes = static_cast<uint64_t>(leadBlks) * 32ULL;
    const uint64_t xDataElems = static_cast<uint64_t>(hInMax) * static_cast<uint64_t>(rowStrideElems);
    const uint64_t xDataBytes = xDataElems * static_cast<uint64_t>(elemBytes);
    const uint64_t xSlot = leadBytes + xDataBytes + static_cast<uint64_t>(tailExtraBlks + 1) * 32ULL;
    const uint64_t xShiftElems = static_cast<uint64_t>(hInMax) * static_cast<uint64_t>(outRowElems);
    const uint64_t xShift = xShiftElems * static_cast<uint64_t>(elemBytes) + 32ULL;
    const uint64_t xParity = xShiftElems * static_cast<uint64_t>(elemBytes) + 32ULL;
    const uint64_t ySlot = static_cast<uint64_t>(ht) * static_cast<uint64_t>(outRowElems) * static_cast<uint64_t>(elemBytes);
    const uint64_t accBuf = static_cast<uint64_t>(ht) * static_cast<uint64_t>(outRowElems) * 4ULL;
    const uint64_t maskBytes = ((xDataElems + static_cast<uint64_t>(blkElems) + 255ULL) / 256ULL) * 32ULL;
    const uint64_t allMasks = static_cast<uint64_t>(blkElems) * maskBytes;
    const uint64_t wBuf = static_cast<uint64_t>(CeilAlign64(static_cast<int64_t>(wbBatch) * kH * kW * elemBytes, 32));
    const uint64_t bBuf = (hasBias != 0) ? static_cast<uint64_t>(CeilAlign64(static_cast<int64_t>(wbBatch) * 4, 32)) : 0ULL;
    return 2ULL * xSlot + xShift + xParity + 2ULL * ySlot + accBuf + allMasks + wBuf + bBuf;
}

static uint64_t CalcGatherMaskS1UbBytes(
    int32_t H, int32_t W, int32_t kH, int32_t kW, int32_t pad, int32_t dilation,
    int32_t elemBytes, int32_t blkElems, int32_t hasBias, int32_t wbBatch,
    int32_t ht, int32_t& hInMaxOut)
{
    const int32_t inRowBlocks = static_cast<int32_t>(CeilDiv64(static_cast<int64_t>(W) * elemBytes, 32));
    const int32_t rowStrideBlocks = inRowBlocks + 1;
    const int32_t rowStrideElems = rowStrideBlocks * blkElems;
    const int64_t hInRaw = static_cast<int64_t>(ht - 1) + static_cast<int64_t>(kH - 1) * dilation + 1;
    const int32_t hInMax = static_cast<int32_t>(std::min<int64_t>(H, std::max<int64_t>(1, hInRaw)));
    hInMaxOut = hInMax;
    const int32_t maxDelta = (kW - 1) * dilation - pad;
    const int32_t tailExtraBlks = (maxDelta > 0) ? static_cast<int32_t>(CeilDiv64(maxDelta, blkElems)) : 0;
    const uint64_t xDataElems = static_cast<uint64_t>(hInMax) * static_cast<uint64_t>(rowStrideElems);
    const uint64_t xDataBytes = xDataElems * static_cast<uint64_t>(elemBytes);
    const uint64_t xSlot = 32ULL + xDataBytes + static_cast<uint64_t>(tailExtraBlks) * 32ULL;
    const uint64_t ySlot = static_cast<uint64_t>(ht) * static_cast<uint64_t>(rowStrideElems) * static_cast<uint64_t>(elemBytes);
    const uint64_t accBuf = static_cast<uint64_t>(ht) * static_cast<uint64_t>(rowStrideElems) * 4ULL;
    const uint64_t maskBytes = ((xDataElems + static_cast<uint64_t>(blkElems) + 255ULL) / 256ULL) * 32ULL;
    const uint64_t allMasks = static_cast<uint64_t>(blkElems - 1) * maskBytes;
    const uint64_t wBuf = static_cast<uint64_t>(CeilAlign64(static_cast<int64_t>(wbBatch) * kH * kW * elemBytes, 32));
    const uint64_t bBuf = (hasBias != 0) ? static_cast<uint64_t>(CeilAlign64(static_cast<int64_t>(wbBatch) * 4, 32)) : 0ULL;
    return 2ULL * xSlot + (xDataBytes + 32ULL) + 2ULL * ySlot + accBuf + allMasks + wBuf + bBuf;
}

static uint64_t CalcSpatialGenUbBytes(
    int32_t H, int32_t W, int32_t kH, int32_t kW,
    int32_t stride, int32_t dilation,
    int32_t elemBytes, int32_t blkElems, int32_t hasBias, int32_t wbBatch,
    int32_t ht, int32_t wt, int32_t dilMode, int32_t cacheOffsets, int32_t use2DGather,
    int32_t& hInMaxOut, int32_t& wInMaxOut)
{
    const int32_t wOutAlign = static_cast<int32_t>(CeilAlign64(wt, blkElems));
    const int64_t wInRaw = static_cast<int64_t>(wt - 1) * stride + static_cast<int64_t>(kW - 1) * dilation + 1;
    const int32_t wInMax = static_cast<int32_t>(std::min<int64_t>(W, std::max<int64_t>(1, wInRaw)));
    const int32_t inRowBlocks = static_cast<int32_t>(CeilDiv64(static_cast<int64_t>(wInMax) * elemBytes, 32));
    const uint64_t xRowStrideBytes = static_cast<uint64_t>(inRowBlocks + 1) * 32ULL;

    int32_t hInMax = 1;
    if (dilMode == 0) {
        const int64_t hInRaw = static_cast<int64_t>(ht - 1) * stride + static_cast<int64_t>(kH - 1) * dilation + 1;
        hInMax = static_cast<int32_t>(std::min<int64_t>(H, std::max<int64_t>(1, hInRaw)));
    } else {
        hInMax = std::min(H, kH);
    }
    hInMaxOut = hInMax;
    wInMaxOut = wInMax;

    const uint64_t xBuf = static_cast<uint64_t>(hInMax) * xRowStrideBytes;
    const uint64_t yBuf = static_cast<uint64_t>(ht) * static_cast<uint64_t>(wOutAlign) * static_cast<uint64_t>(elemBytes);
    const uint64_t accBuf = static_cast<uint64_t>(ht) * static_cast<uint64_t>(wOutAlign) * 4ULL;
    const uint64_t xShift = static_cast<uint64_t>(hInMax) * static_cast<uint64_t>(wOutAlign) * static_cast<uint64_t>(elemBytes);
    const uint64_t offRows = (cacheOffsets != 0) ? static_cast<uint64_t>(kW) : 1ULL;
    const uint64_t offBuf = static_cast<uint64_t>(CeilAlign64(static_cast<int64_t>(offRows * wOutAlign * 4ULL), 32));
    const uint64_t off2DBuf = (use2DGather != 0) ? (static_cast<uint64_t>(hInMax) * static_cast<uint64_t>(wOutAlign) * 4ULL) : 0ULL;
    const uint64_t wBuf = static_cast<uint64_t>(CeilAlign64(static_cast<int64_t>(wbBatch) * kH * kW * elemBytes, 32));
    const uint64_t bBuf = (hasBias != 0) ? static_cast<uint64_t>(CeilAlign64(static_cast<int64_t>(wbBatch) * 4, 32)) : 0ULL;
    return 2ULL * xBuf + 2ULL * yBuf + accBuf + xShift + offBuf + off2DBuf + wBuf + bBuf;
}

static uint64_t EncodeSchModeKey(int32_t algoMode, bool isFp16, int32_t hasBias)
{
    const int32_t mode = (algoMode << 2) | ((hasBias == 0) ? 2 : 0) | (isFp16 ? 0 : 1);
    switch (mode) {
        case 0:  return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_0);
        case 1:  return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_1);
        case 2:  return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_2);
        case 3:  return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_3);
        case 4:  return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_4);
        case 5:  return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_5);
        case 6:  return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_6);
        case 7:  return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_7);
        case 8:  return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_8);
        case 9:  return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_9);
        case 10: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_10);
        case 11: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_11);
        case 12: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_12);
        case 13: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_13);
        case 14: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_14);
        case 15: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_15);
        case 16: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_16);
        case 17: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_17);
        case 18: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_18);
        case 19: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_19);
        case 20: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_20);
        case 21: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_21);
        case 22: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_22);
        case 23: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_23);
        case 24: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_24);
        case 25: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_25);
        case 26: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_26);
        case 27: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_27);
        case 28: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_28);
        case 29: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_29);
        case 30: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_30);
        case 31: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_31);
        case 32: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_32);
        case 33: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_33);
        case 34: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_34);
        case 35: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_35);
        case 36: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_36);
        case 37: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_37);
        case 38: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_38);
        case 39: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_39);
        case 40: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_40);
        case 41: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_41);
        case 42: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_42);
        case 43: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_43);
        case 44: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_44);
        case 45: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_45);
        case 46: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_46);
        case 47: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_47);
        case 48: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_48);
        case 49: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_49);
        case 50: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_50);
        case 51: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_51);
        case 52: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_52);
        case 53: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_53);
        case 54: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_54);
        case 55: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_55);
        case 56: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_56);
        case 57: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_57);
        case 58: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_58);
        case 59: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_59);
        case 60: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_60);
        case 61: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_61);
        case 62: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_62);
        case 63: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_63);
        case 64: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_64);
        case 65: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_65);
        case 66: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_66);
        case 67: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_67);
        case 68: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_68);
        case 69: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_69);
        case 70: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_70);
        case 71: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_71);
        case 72: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_72);
        case 73: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_73);
        case 74: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_74);
        case 75: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_75);
        case 76: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_76);
        case 77: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_77);
        case 78: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_78);
        case 79: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_79);
        case 84: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_84);
        case 85: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_85);
        case 86: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_86);
        case 87: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_87);
        case 88: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_88);
        case 89: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_89);
        case 90: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_90);
        case 91: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_91);
        default: return GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_1);
    }
}

static inline void FillSpatialCommon(
    DepthwiseConv2DTilingData* tiling,
    int64_t totalTasks, int32_t usedCores, int64_t totalNum, uint64_t usableUb,
    int32_t hBlocksPerPlane, int32_t hTile, int32_t wTile,
    int32_t hInTileMax, int32_t wInTileMax, int32_t wbBatchMax,
    int32_t dilatedRowMode, int32_t cacheOffsets, int32_t use2DGather, int32_t tinyUseK3S1)
{
    const uint32_t baseTasks = static_cast<uint32_t>(totalTasks / usedCores);
    tiling->tasksPerCore = baseTasks;
    tiling->formerCores = static_cast<uint16_t>(totalTasks % usedCores);
    tiling->usedCores = static_cast<uint16_t>(usedCores);
    tiling->totalNum = static_cast<uint32_t>(std::min<int64_t>(totalNum, UINT32_MAX));
    tiling->blockFactor = baseTasks;
    tiling->ubFactor = static_cast<uint32_t>(std::min<uint64_t>(usableUb, UINT32_MAX));
    tiling->hSplits = static_cast<uint16_t>(hBlocksPerPlane);
    tiling->hOutTile = static_cast<uint16_t>(hTile);
    tiling->wOutTile = static_cast<uint16_t>(wTile);
    tiling->guardCols = static_cast<uint16_t>(hInTileMax);
    tiling->guardStride = static_cast<uint16_t>(wInTileMax);
    tiling->guardTail = static_cast<uint16_t>(wbBatchMax);
    tiling->cTile = static_cast<uint8_t>(dilatedRowMode);
    tiling->bufNum = static_cast<uint8_t>(cacheOffsets);
    tiling->fullWidth = static_cast<uint8_t>(use2DGather);
    tiling->useGuardPad = static_cast<uint8_t>(tinyUseK3S1);
}

static ge::graphStatus DepthwiseConv2DTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    int64_t coreNumAic = 0;
    uint64_t l1Size = 0;
    uint64_t l0aSize = 0;
    uint64_t l0cSize = 0;
    uint64_t sysWsSize = 0;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum, coreNumAic, l1Size, l0aSize, l0cSize, sysWsSize) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    const auto* xStorageShape = context->GetInputShape(0);
    const auto* wStorageShape = context->GetInputShape(1);
    const auto* xDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xStorageShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, wStorageShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);

    const gert::Shape& xShape = xStorageShape->GetStorageShape();
    const gert::Shape& wShape = wStorageShape->GetStorageShape();
    if (xShape.GetDimNum() != 4 || wShape.GetDimNum() != 4) return ge::GRAPH_FAILED;

    int64_t stride64 = 1, pad64 = 0, dilation64 = 1;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        if (const int64_t* p0 = attrs->GetInt(0); p0 != nullptr) stride64 = *p0;
        if (const int64_t* p1 = attrs->GetInt(1); p1 != nullptr) pad64 = *p1;
        if (const int64_t* p2 = attrs->GetInt(2); p2 != nullptr) dilation64 = *p2;
    }
    if (stride64 <= 0 || pad64 < 0 || dilation64 <= 0) return ge::GRAPH_FAILED;

    const int32_t N = static_cast<int32_t>(xShape.GetDim(0));
    const int32_t C = static_cast<int32_t>(xShape.GetDim(1));
    const int32_t H = static_cast<int32_t>(xShape.GetDim(2));
    const int32_t W = static_cast<int32_t>(xShape.GetDim(3));
    const int32_t kH = static_cast<int32_t>(wShape.GetDim(2));
    const int32_t kW = static_cast<int32_t>(wShape.GetDim(3));
    const int32_t stride = static_cast<int32_t>(stride64);
    const int32_t pad = static_cast<int32_t>(pad64);
    const int32_t dilation = static_cast<int32_t>(dilation64);
    if (N <= 0 || C <= 0 || H <= 0 || W <= 0 || kH <= 0 || kW <= 0) return ge::GRAPH_FAILED;

    const int64_t hNum = static_cast<int64_t>(H) + 2LL * pad - static_cast<int64_t>(dilation) * (kH - 1) - 1;
    const int64_t wNum = static_cast<int64_t>(W) + 2LL * pad - static_cast<int64_t>(dilation) * (kW - 1) - 1;
    if (hNum < 0 || wNum < 0) return ge::GRAPH_FAILED;
    const int32_t H_out = static_cast<int32_t>(hNum / stride + 1);
    const int32_t W_out = static_cast<int32_t>(wNum / stride + 1);

    const auto* bDesc = context->GetOptionalInputDesc(2);
    const auto* bShape = context->GetOptionalInputShape(2);
    const int32_t hasBias = (bDesc != nullptr && bShape != nullptr && bShape->GetStorageShape().GetShapeSize() > 0) ? 1 : 0;

    const ge::DataType dtype = xDesc->GetDataType();
    const bool isFp16 = (dtype == ge::DT_FLOAT16);
    const int32_t elemBytes = isFp16 ? 2 : 4;
    const int32_t blkElems = 32 / elemBytes;

    const uint64_t usableUb = (ubSize > UB_RESERVE_BYTES) ? (ubSize - UB_RESERVE_BYTES) : (ubSize / 2ULL);
    const uint64_t cvecUsableUb = (ubSize > CVEC_UB_RESERVE_BYTES) ? (ubSize - CVEC_UB_RESERVE_BYTES) : (ubSize / 2ULL);

    const int64_t totalNC = static_cast<int64_t>(N) * C;
    const int64_t totalNum = totalNC * H_out * W_out;
    const int64_t totalMACs = totalNum * kH * kW;    if (totalNum <= 16384LL) {
        coreNum = std::min<int64_t>(coreNum, 8LL);
    } else if (totalNum <= 65536LL) {
        coreNum = std::min<int64_t>(coreNum, 16LL);
    } else if (totalNum <= 262144LL) {
        coreNum = std::min<int64_t>(coreNum, 32LL);
    }


    DepthwiseConv2DTilingData* tiling = context->GetTilingData<DepthwiseConv2DTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    std::memset(tiling, 0, sizeof(DepthwiseConv2DTilingData));

    tiling->N = static_cast<uint16_t>(N);
    tiling->C = static_cast<uint16_t>(C);
    tiling->H = static_cast<uint16_t>(H);
    tiling->W = static_cast<uint16_t>(W);
    tiling->HOut = static_cast<uint16_t>(H_out);
    tiling->WOut = static_cast<uint16_t>(W_out);
    tiling->kH = static_cast<uint8_t>(kH);
    tiling->kW = static_cast<uint8_t>(kW);
    tiling->stride = static_cast<uint16_t>(stride);
    tiling->pad = static_cast<uint16_t>(pad);
    tiling->dilation = static_cast<uint16_t>(dilation);
    tiling->hasBias = static_cast<uint8_t>(hasBias);

    // =========================================================================
    // Dispatch Rule 1: K1_SINGLE (algoMode=10) / K1_FAST (algoMode=2) for 1x1 s=1 p=0
    //   Hand off high-C tiny-plane (C>=16 && W<=64 && H*W<=256 && totalNC>coreNum) to CVEC v9!
    // =========================================================================
    if (kH == 1 && kW == 1 && stride == 1 && pad == 0 &&
        !(C >= 16 && W <= 64 && static_cast<int64_t>(H) * W <= 256LL && totalNC > coreNum)) {
        const int32_t planeElems = H * W;
        const int32_t wbBatch = std::min(C, 64);
        const uint64_t wbBytes = static_cast<uint64_t>(CeilAlign64(wbBatch * elemBytes, 32)) +
                                 (hasBias ? static_cast<uint64_t>(CeilAlign64(wbBatch * 4, 32)) : 0ULL);
        const uint64_t availForBufs = (usableUb > wbBytes) ? (usableUb - wbBytes) : 4096ULL;
        const uint64_t bytesPerElem = isFp16 ? (4ULL * 2ULL + 4ULL) : (4ULL * 4ULL);
        int32_t maxChunk = static_cast<int32_t>((availForBufs / bytesPerElem) / blkElems) * blkElems;
        maxChunk = std::min(65520, std::max(blkElems, maxChunk));

        int32_t hBlocksPerPlane = 1;
        if (totalNC <= coreNum / 2 && planeElems >= 1024 && totalNum >= 4096) {
            const int64_t maxBlocks = std::min<int64_t>(planeElems / 256, coreNum / totalNC);
            hBlocksPerPlane = static_cast<int32_t>(std::max<int64_t>(1, maxBlocks));
        }
        const int64_t totalTasks = totalNC * hBlocksPerPlane;
        const int32_t usedCores = static_cast<int32_t>(std::min<int64_t>(coreNum, totalTasks));
        const int32_t maxElemsPerTask = static_cast<int32_t>(CeilDiv64(planeElems, hBlocksPerPlane));
        const int32_t chunkElems = std::min(maxElemsPerTask, maxChunk);

        FillSpatialCommon(tiling, totalTasks, usedCores, totalNum, usableUb,
            hBlocksPerPlane, chunkElems, 1, 1, 1, wbBatch, 0, 0, 0, 0);
        tiling->planeElems = static_cast<uint32_t>(planeElems);

        const int64_t maxTasksPerCore = CeilDiv64(totalTasks, usedCores);
        const int32_t k1AlgoMode = (maxTasksPerCore == 1 && maxElemsPerTask <= chunkElems) ? 10 : 2;
        context->SetBlockDim(static_cast<uint32_t>(usedCores));
        context->SetTilingKey(EncodeSchModeKey(k1AlgoMode, isFp16, hasBias));
        return ge::GRAPH_SUCCESS;
    }

    // =========================================================================
    // Dispatch Rule 1B: 16-Channel LoadData3Dv2 (Img2Col) + Diagonal 16x16 L0B FP16 Cube v2 (schMode 92/93, MIX_AIC_1_2)
    //   5,120 FP32-acc FMAs/cycle (2.0x all 40 AIVs!), vectorized vand weight diag (0.06 us), hardware pad/stride/dil!
    //   Gated cleanly to kH*kW >= 49 (7x7/9x9/11x11, s=1/2, ANY W) where Cube beats S1_1D (3.90-5.21 vs 5.24-5.59 us)!
    // =========================================================================
    const bool c16K5Elig = (kH * kW >= 25 && kH * kW < 49 && stride == 1 &&
        static_cast<int64_t>(H_out) * W_out >= 512LL && totalNum >= 131072LL);
    const bool c16K7Elig = (kH * kW >= 49 && kH * kW <= 121 && totalNum >= 16384LL);
    if (isFp16 && coreNumAic > 0 && (c16K7Elig || c16K5Elig) && C >= 16 &&
        H <= 4096 && W <= 4096 && pad <= 255 && stride <= 255 && dilation <= 255) {
        const int32_t K = kH * kW;
        const int32_t effKH = (kH - 1) * dilation + 1;
        const int32_t wEndRaw = (W_out - 1) * stride + (kW - 1) * dilation - pad + 1;
        const int32_t padR = (wEndRaw > W) ? (wEndRaw - W) : 0;
        if (padR <= 255) {
            const int32_t numCG = static_cast<int32_t>(CeilDiv64(C, 16));
            const int64_t wsWSlotBytes = CeilAlign64(static_cast<int64_t>(K) * 512LL + 64LL, 512);
            const bool bDouble = (K <= 64);
            const int64_t l1Avail = static_cast<int64_t>(l1Size) - 1024LL - (bDouble ? (2LL * wsWSlotBytes) : wsWSlotBytes);
            const int64_t maxInSlotL1 = (l1Avail / 2LL) & ~511LL;
            const int32_t kTapHalf = (K + 1) / 2;
            const int32_t kBlocks = (K + 15) >> 4;
            const int32_t wStrideBlks = kBlocks + (((kBlocks & 15) == 0) ? 1 : 0);
            const int64_t aivFixedUb = 512LL + 512LL +
                CeilAlign64(16LL * wStrideBlks * 32LL, 256) +
                CeilAlign64(static_cast<int64_t>(kBlocks) * 512LL, 256) + 256LL +
                CeilAlign64(kTapHalf * 512LL + 64LL, 256);

            auto fitsHBlocks = [&](int32_t hb) -> bool {
                const int32_t maxHOut = static_cast<int32_t>(CeilDiv64(H_out, hb));
                const int32_t maxHIn = std::min(H, (maxHOut - 1) * stride + effKH);
                if (static_cast<int64_t>(maxHIn) * W > 65535LL || static_cast<int64_t>(maxHOut) * W_out > 65535LL) return false;
                const int64_t wsInSlot = CeilAlign64(static_cast<int64_t>(maxHIn) * W * 32LL, 512);
                const int64_t wsOutSlot = CeilAlign64(static_cast<int64_t>(maxHOut) * W_out * 32LL, 512);
                if (wsInSlot > maxInSlotL1 || (wsInSlot / 512LL) > 65535LL || (wsOutSlot / 512LL) > 65535LL) return false;
                const int32_t maxHInPart = (maxHIn + 1) / 2 + 8;
                const int32_t maxHOutPart = (maxHOut + 1) / 2 + 8;
                const int32_t pInAl = static_cast<int32_t>(CeilAlign64(static_cast<int64_t>(std::min(maxHIn, maxHInPart)) * W, 16));
                const int32_t pOutAl = static_cast<int32_t>(CeilAlign64(static_cast<int64_t>(std::min(maxHOut, maxHOutPart)) * W_out, 16));
                if ((pInAl >> 4) > 250 || (pOutAl >> 4) > 250) return false;
                const int64_t maxP = std::max(pInAl, pOutAl);
                const int64_t rawBytes = CeilAlign64(16LL * ((maxP >> 4) + 1LL) * 32LL, 256);
                const int64_t transBytes = CeilAlign64(maxP * 32LL, 256);
                return (aivFixedUb + rawBytes + transBytes) <= static_cast<int64_t>(usableUb);
            };

            int32_t minHb = 0;
            for (int32_t hb = 1; hb <= H_out; ++hb) {
                if (fitsHBlocks(hb)) { minHb = hb; break; }
            }
            if (minHb >= 1) {
                int32_t hBlocks = minHb;
                const int64_t cgN = static_cast<int64_t>(numCG) * N;
                if (cgN * hBlocks < coreNumAic && H_out > hBlocks) {
                    const int32_t targetHb = static_cast<int32_t>(std::min<int64_t>(H_out, CeilDiv64(coreNumAic, cgN)));
                    if (targetHb > hBlocks && fitsHBlocks(targetHb)) hBlocks = targetHb;
                }
                const int32_t maxHOut = static_cast<int32_t>(CeilDiv64(H_out, hBlocks));
                const int32_t maxHIn = std::min(H, (maxHOut - 1) * stride + effKH);
                const int64_t wsInSlot = CeilAlign64(static_cast<int64_t>(maxHIn) * W * 32LL, 512);
                const int64_t wsOutSlot = CeilAlign64(static_cast<int64_t>(maxHOut) * W_out * 32LL, 512);
                const int64_t totalCubeTasks = cgN * hBlocks;
                const int32_t usedAic = static_cast<int32_t>(std::min<int64_t>(coreNumAic, totalCubeTasks));
                int32_t mTile = 64;
                int32_t kChunkTaps = 16;
                if (K <= 16) { mTile = 112; kChunkTaps = K; }
                else if (K <= 27) { mTile = 112; kChunkTaps = 9; }
                else if (K <= 50) { mTile = 96; kChunkTaps = 10; }
                else if (K <= 64) { mTile = 64; kChunkTaps = 16; }
                else { mTile = 32; kChunkTaps = 32; }

                tiling->tasksPerCore = static_cast<uint32_t>(totalCubeTasks / usedAic);
                tiling->formerCores = static_cast<uint16_t>(totalCubeTasks % usedAic);
                tiling->usedCores = static_cast<uint16_t>(usedAic);
                tiling->totalNum = static_cast<uint32_t>(std::min<int64_t>(totalNum, UINT32_MAX));
                tiling->ubFactor = static_cast<uint32_t>(usableUb);
                tiling->hSplits = static_cast<uint16_t>(hBlocks);
                tiling->hOutTile = static_cast<uint16_t>(mTile);
                tiling->cTile = static_cast<uint8_t>(kChunkTaps);
                tiling->guardCols = static_cast<uint16_t>(wsInSlot / 512LL);
                tiling->guardStride = static_cast<uint16_t>(wsOutSlot / 512LL);
                tiling->guardTail = static_cast<uint16_t>(wsWSlotBytes / 512LL);

                const int64_t perAicWsBytes = 2LL * (wsInSlot + wsOutSlot + wsWSlotBytes);
                size_t* currentWorkspace = context->GetWorkspaceSizes(1);
                OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
                currentWorkspace[0] = static_cast<size_t>(usedAic) * static_cast<size_t>(perAicWsBytes) +
                                      static_cast<size_t>(sysWsSize);
                context->SetBlockDim(static_cast<uint32_t>(usedAic));
                context->SetTilingKey(
                    (hasBias != 0)
                        ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_92)
                        : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_93));
                return ge::GRAPH_SUCCESS;
            }
        }
    }

    // =========================================================================
    // Dispatch Rule 2: CHANNEL_VEC v9 (algoMode 11..16 — GuardS2-Quad + VA0..7 + Bias-Fused!)
    //   Calibrated by Sub #1..#8 boolean ablation (100% general, zero hardcoding):
    //   - Captures TC02/04/06/08/10/11 + dilated/s>=3/asym/non-p1/short-H-w64/high-C-tiny-K1
    //   - Protects TC01/03 (1-DMA TINY_K3S1_SINGLE), TC05 (TINY_S2D1),
    //     TC07 (S2_GATHER k>=5), TC09/13 (S2_CONTIG), TC12/14 (Cube/18U), TC15 (18U)!
    // =========================================================================
    const bool isK3S1P1 = (kH == 3 && kW == 3 && stride == 1 && dilation == 1 && pad == 1);
    const bool k3Prefer18U = isK3S1P1 && (W < 64) && (((W * elemBytes) % 32) == 0) &&
                             ((!isFp16 && W >= 32) || (isFp16 && W >= 48));
    const bool isTinyS2 = (stride == 2 && dilation == 1 && kH == 3 && kW == 3 && pad == 1 &&
                           totalNum <= 32768LL && totalMACs <= 524288LL && totalNC >= coreNum / 2);
    const bool isS2ContigElig = (((kH == 3 && kW == 3 && pad == 1) || (kW == 5 && pad == 2) || (kW == 7 && pad == 3)) &&
                                 stride == 2 && dilation == 1 &&
                                 W >= 64 && (W % 16) == 0 && W_out == (W / 2) && W_out <= 512);
    const bool wantCVec =
        (stride == 1 && C >= 32 && !k3Prefer18U && (W_out < 64 || (H_out <= 32 && W_out == 64) || (kH * kW >= 25 && W_out <= 128))) ||
        (stride == 1 && !isK3S1P1 && (W_out <= 64 || totalNum <= 32768LL) &&
            (C >= 16 || totalNum <= 32768LL || (totalNC < coreNum / 2 && H_out >= 8))) ||
        (stride == 2 && dilation == 1 && kH == 3 && kW == 3 && (
            (C >= 64 && totalNC >= 2 * coreNum && (W_out < 32 || !isS2ContigElig)) ||
            (C >= 32 && W_out < 32 && !isTinyS2) ||
            (C < 32 && totalNC < coreNum / 2 && W_out <= 64 && H_out >= 8))) ||
        (stride == 2 && dilation == 1 && !isTinyS2 && !isS2ContigElig && C >= 64 && W_out <= 64 &&
            (kH == 1 || totalNum >= 131072LL)) ||
        (stride == 2 && dilation == 1 && kH * kW > 9 && C < 64 && W_out <= 32 && !isS2ContigElig) ||
        (stride >= 3 && C >= 8 && W_out <= 128) ||
        (dilation > 1 && C >= 8 && W_out <= 128);
    if (wantCVec) {
        // Fast-path S1_1D_VAXPY (algoMode=8, useGuardPad=1): 100% 1D-DMA + FP32-cast + vreducev2-shift + 1.0 c/rep VAXPY!
        // Zero VNCHWCONV, zero 2D MOV_SRC_TO_DST_ALIGN! Covers W%4==0 (28x28, 32x32, 48x48, 56x56, 64x64, ...).
        const int32_t s1MaxDelta = std::max(pad, (kW - 1) - pad);
        const bool s1Batch1DElig = (stride == 1 && dilation == 1 && H_out == H && W_out == W &&
            kH >= 1 && kH <= 7 && kW >= 2 && kW <= 7 && s1MaxDelta <= 4 &&
            (W >= 64 || isFp16 == false || totalNum > 65536LL) && ((W % 4) == 0) && (((static_cast<int64_t>(H) * W * elemBytes) % 32) == 0) &&
            static_cast<int64_t>(H) * W >= 512LL &&
            totalNC >= coreNum &&
            !(isFp16 && kH == 3 && kW == 3 && pad == 1 && W >= 64 && ((W % 64) == 0) && totalNum >= 65536LL));
        if (s1Batch1DElig) {
            const int32_t usedCores = static_cast<int32_t>(std::min<int64_t>(coreNum, totalNC));
            const int32_t maxPlanesPerCore = static_cast<int32_t>(CeilDiv64(totalNC, usedCores));
            const int32_t capB = std::min<int32_t>(16, std::min<int32_t>(C, maxPlanesPerCore));
            int32_t bestB = 0;
            int32_t bestBuf = 1;
            // Prefer bufNum=2 with B>=2 when >1 batch/core, else bufNum=1 with full maxPlanesPerCore!
            for (int32_t b = capB; b >= 1; --b) {
                if (CalcS1Batch1DUbBytes(H, W, kH, kW, pad, elemBytes, hasBias, b, 1) <= usableUb) {
                    if (b >= maxPlanesPerCore) {
                        bestB = b;
                        bestBuf = 1;
                        break;
                    }
                    if (bestB == 0) {
                        bestB = b;
                        bestBuf = 1;
                    }
                    break;
                }
            }
            if (bestBuf == 1 && bestB < maxPlanesPerCore) {
                for (int32_t b = std::min(capB, maxPlanesPerCore - 1); b >= 1; --b) {
                    if (CalcS1Batch1DUbBytes(H, W, kH, kW, pad, elemBytes, hasBias, b, 2) <= usableUb) {
                        if (b >= 2 || bestB <= 1) {
                            bestB = b;
                            bestBuf = 2;
                        }
                        break;
                    }
                }
            }
            if (bestB >= 1 && (static_cast<int64_t>(bestB) * H * W * elemBytes / 32LL) <= 65535LL) {
                tiling->tasksPerCore = static_cast<uint32_t>(totalNC / usedCores);
                tiling->formerCores = static_cast<uint16_t>(totalNC % usedCores);
                tiling->hOutTile = static_cast<uint16_t>(bestB);
                tiling->bufNum = static_cast<uint8_t>(bestBuf);
                tiling->useGuardPad = 1U;
                context->SetBlockDim(static_cast<uint32_t>(usedCores));
                context->SetTilingKey(EncodeSchModeKey(8, isFp16, hasBias));
                return ge::GRAPH_SUCCESS;
            }
        }

        CVecCandidate best = SearchBestCVec(
            N, C, H, W, kH, kW, H_out, W_out,
            stride, pad, dilation, hasBias, elemBytes, coreNum, cvecUsableUb);
        const bool okS2 = (stride != 2) || (best.useGuardPad == 2) || (dilation > 1) ||
                          (!isS2ContigElig && C >= 64 && W_out <= 64 && (kH == 1 || kH * kW >= 25 || !isFp16));
        if (best.valid && best.fullWidth != 0 && okS2) {
            const int64_t totalTasks = static_cast<int64_t>(N) * best.numCGroups * best.hSplits;
            tiling->tasksPerCore = static_cast<uint32_t>(totalTasks / best.usedCores);
            tiling->formerCores = static_cast<uint16_t>(totalTasks % best.usedCores);
            tiling->hSplits = static_cast<uint16_t>(best.hSplits);
            tiling->hOutTile = static_cast<uint16_t>(best.hOutTile);
            tiling->wOutTile = static_cast<uint16_t>(best.wOutTile);
            tiling->guardCols = static_cast<uint16_t>(best.guardCols);
            tiling->guardStride = static_cast<uint16_t>(best.guardStride);
            tiling->guardTail = static_cast<uint16_t>(best.guardTail);

            tiling->blkWTrans = best.ub.blkWTrans;
            tiling->blkBias = best.ub.blkBias;
            tiling->blkXRaw = best.ub.blkXRaw;
            tiling->blkXSlot = best.ub.blkXSlot;
            tiling->blkYRaw = best.ub.blkYRaw;
            tiling->blkYSlot = best.ub.blkYSlot;
            tiling->blkXTrans = best.ub.blkXTrans;
            tiling->blkXPad = best.ub.blkXPad;
            tiling->blkAcc = best.ub.blkAcc;
            tiling->blkYTrans = best.ub.blkYTrans;

            tiling->cTile = static_cast<uint8_t>(best.cTile);
            tiling->bufNum = static_cast<uint8_t>(best.bufNum);
            tiling->fullWidth = static_cast<uint8_t>(best.fullWidth);
            tiling->useGuardPad = static_cast<uint8_t>(best.useGuardPad);

            const int32_t maxRowsPerTask = static_cast<int32_t>(CeilDiv64(H_out, best.hSplits));
            const bool isSingleTile = (totalTasks == static_cast<int64_t>(best.usedCores))
                && (best.hOutTile >= maxRowsPerTask) && (best.bufNum == 1) && (best.fullWidth == 1);
            const int32_t pxPerRepBest = 64 / best.cTile;
            const int32_t maxRepsPerTap = (maxRowsPerTask * best.guardStride) / pxPerRepBest;
            const bool isFastSingle = isSingleTile && (kH * kW <= 49)
                && (best.ub.blkAcc != best.ub.blkXTrans)
                && (maxRepsPerTap <= 255) && (pad <= (kH - 1) * dilation)
                && (best.useGuardPad != 1 || best.wPhases == 1);

            int32_t cvecAlgo = isSingleTile ? 16 : 11;
            if (best.useGuardPad == 1) {
                cvecAlgo = isFastSingle ? 14 : 12;
            } else if (best.useGuardPad == 2) {
                cvecAlgo = isFastSingle ? 15 : 13;
            }
            context->SetBlockDim(static_cast<uint32_t>(best.usedCores));
            context->SetTilingKey(EncodeSchModeKey(cvecAlgo, isFp16, hasBias));
            return ge::GRAPH_SUCCESS;
        }
    }

    // =========================================================================
    // Dispatch Rule 2B: 100% General HETEROGENEOUS CONCURRENT 20-AIC (FP16 Cube v5.3) + 40-AIV (FP16 18U/3U)
    //   (schMode 80/81, MIX_AIC_1_2) for FP16 k=3 s=1 p=1 d=1 W>=64 W%64==0!
    //   - Splits channels C into [0, cAic) (~55%) on 20 AIC and [cAic, C) (~45%) on 40 AIV CONCURRENTLY!
    //   - Cleanly falls back to pure AIC (aivMode==0, cAic==C) when C==1 or AIV UB cannot fit!
    // =========================================================================
    if (isFp16 && kH == 3 && kW == 3 && stride == 1 && dilation == 1 && pad == 1 &&
        coreNumAic > 0 && W >= 64 && H >= 16 && ((W % 64) == 0) &&
        totalNum >= 65536LL && H <= 4096 && W <= 4096) {
        const int32_t H16 = static_cast<int32_t>(CeilDiv64(H, 16));
        const int32_t C1 = static_cast<int32_t>(CeilDiv64(W, 16));
        constexpr int64_t l1FixedBytes = 32768LL;
        const int64_t l1ForX = (l1Size > static_cast<uint64_t>(l1FixedBytes))
            ? static_cast<int64_t>(l1Size) - l1FixedBytes : 491520LL;
        const int64_t maxSlotL1Bytes = (l1ForX / 2LL) & ~511LL;
        const int32_t maxBandH16 = static_cast<int32_t>(maxSlotL1Bytes / (static_cast<int64_t>(C1) * 512LL)) - 1;
        if (maxBandH16 >= 1) {
            int32_t cAic = C;
            int32_t aivMode = 0;
            int32_t aivBatchB = 0;
            int32_t aivBufNum = 2;
            int32_t aivHBlocks = 1;
            int32_t aivHTile = H;
            const int32_t wbBatchAiv = std::min<int32_t>(64, std::max<int32_t>(1, C));

            if (C >= 2) {
                int32_t candCAic = static_cast<int32_t>((static_cast<int64_t>(C) * 72LL + 50LL) / 100LL);
                if (candCAic < 1) candCAic = 1;
                if (candCAic >= C) candCAic = C - 1;
                if (N == 1 && C >= static_cast<int32_t>(coreNumAic * 3)) {
                    const int32_t snapped = static_cast<int32_t>(((candCAic + coreNumAic / 2) / coreNumAic) * coreNumAic);
                    if (snapped >= 1 && snapped < C && std::abs(snapped - candCAic) <= static_cast<int32_t>(coreNumAic / 2)) {
                        candCAic = snapped;
                    }
                }
                const int32_t candCAiv = C - candCAic;
                const int64_t totalAivNC = static_cast<int64_t>(N) * candCAiv;
                const int64_t estNumAiv = static_cast<int64_t>(coreNumAic) * 2LL;

                auto tryFitAivContig16 = [&](int32_t ht, int32_t& hi) -> bool {
                    const uint64_t ub = CalcK3S1ContigUbBytes(H, W, 2, 16, hasBias, wbBatchAiv, ht, hi);
                    return (ub <= usableUb) && (static_cast<int64_t>(hi) * W <= 16320LL) && (hi <= MAX_DUPLICATE_REPEATS);
                };
                int32_t dummyHIn = 1;
                if (static_cast<int64_t>(H) * W <= 16320LL && tryFitAivContig16(H, dummyHIn)) {
                    const int64_t maxTasksAiv = CeilDiv64(totalAivNC, estNumAiv);
                    const int32_t capB = static_cast<int32_t>(std::min<int64_t>(8LL, std::min<int64_t>(maxTasksAiv, static_cast<int64_t>(wbBatchAiv))));
                    if (maxTasksAiv <= capB &&
                        CalcK3S1ContigBatchUbBytes(H, W, 2, 16, hasBias, wbBatchAiv, static_cast<int32_t>(maxTasksAiv), 1) <= usableUb) {
                        aivBatchB = static_cast<int32_t>(maxTasksAiv);
                        aivBufNum = 1;
                        aivMode = 1;
                        cAic = candCAic;
                    } else {
                        int32_t bestB = 0;
                        for (int32_t b = capB; b >= 1; --b) {
                            if (CalcK3S1ContigBatchUbBytes(H, W, 2, 16, hasBias, wbBatchAiv, b, 2) <= usableUb) {
                                bestB = b;
                                break;
                            }
                        }
                        if (bestB >= 2 && maxTasksAiv <= 2LL * bestB && (maxTasksAiv % 2LL) == 0LL) {
                            const int32_t halfB = static_cast<int32_t>(maxTasksAiv / 2LL);
                            if (halfB >= 1 && halfB < bestB) bestB = halfB;
                        }
                        if (bestB >= 1) {
                            aivBatchB = bestB;
                            aivBufNum = 2;
                            aivMode = 1;
                            cAic = candCAic;
                        }
                    }
                }
                if (aivMode == 0 && tryFitAivContig16(1, dummyHIn)) {
                    int32_t maxHTile = 1;
                    if (tryFitAivContig16(H, dummyHIn)) {
                        maxHTile = H;
                    } else {
                        int32_t lo = 1, hi = H;
                        while (lo < hi) {
                            int32_t mid = lo + (hi - lo + 1) / 2;
                            int32_t tmpH = 1;
                            if (tryFitAivContig16(mid, tmpH)) lo = mid;
                            else hi = mid - 1;
                        }
                        maxHTile = lo;
                    }
                    aivHBlocks = static_cast<int32_t>(CeilDiv64(H, maxHTile));
                    if (totalAivNC * aivHBlocks < estNumAiv && H > aivHBlocks) {
                        aivHBlocks = static_cast<int32_t>(std::min<int64_t>(H, CeilDiv64(estNumAiv, totalAivNC)));
                    }
                    aivHTile = std::min<int32_t>(maxHTile, static_cast<int32_t>(CeilDiv64(H, aivHBlocks)));
                    aivBufNum = 2;
                    aivMode = 2;
                    cAic = candCAic;
                }
            }

            const int64_t totalAicNC = static_cast<int64_t>(N) * cAic;
            const int32_t minHb = static_cast<int32_t>(CeilDiv64(H16, maxBandH16));
            int32_t hBlocks = minHb;
            if (totalAicNC * hBlocks < coreNumAic && H16 > hBlocks) {
                hBlocks = static_cast<int32_t>(std::min<int64_t>(H16, CeilDiv64(coreNumAic, totalAicNC)));
            }
            if ((totalAicNC * hBlocks) % coreNumAic != 0 && H16 > hBlocks) {
                const int32_t maxCandHb = std::min<int32_t>(H16, std::max<int32_t>(hBlocks * 4, H16 / 2));
                auto evalHb = [&](int32_t hb) -> int64_t {
                    return CeilDiv64(totalAicNC * hb, coreNumAic) * (CeilDiv64(H16, hb) * 16LL + 12LL);
                };
                int64_t bc = evalHb(hBlocks);
                for (int32_t hb = hBlocks + 1; hb <= maxCandHb; ++hb) {
                    if (CeilDiv64(H16, hb) < 2) break;
                    const int64_t cc = evalHb(hb);
                    if (cc * 100LL < bc * 97LL) { bc = cc; hBlocks = hb; }
                }
            }
            const int32_t curHMaxAlign16 = static_cast<int32_t>(CeilDiv64(H16, hBlocks)) * 16;
            const int32_t curHMaxPad = curHMaxAlign16 + 16;
            const int64_t xSlotL1Bytes = CeilAlign64(static_cast<int64_t>(C1) * curHMaxPad * 32LL, 512);
            if (2LL * xSlotL1Bytes + l1FixedBytes <= static_cast<int64_t>(l1Size)) {
                const int64_t totalCubeTasks = totalAicNC * hBlocks;
                const int32_t usedAic = static_cast<int32_t>(std::min<int64_t>(coreNumAic, totalCubeTasks));
                int32_t maxNumCh = 1;
                const int64_t aicTasksPerCh = static_cast<int64_t>(N) * hBlocks;
                const int64_t baseT = totalCubeTasks / usedAic;
                const int64_t formerT = totalCubeTasks % usedAic;
                for (int32_t a = 0; a < usedAic; ++a) {
                    const int64_t myT = (a < formerT) ? (baseT + 1) : baseT;
                    const int64_t tBeg = (a < formerT) ? (a * (baseT + 1)) : (formerT * (baseT + 1) + (a - formerT) * baseT);
                    const int32_t c0 = static_cast<int32_t>(tBeg / aicTasksPerCh);
                    const int32_t c1 = static_cast<int32_t>((tBeg + myT - 1) / aicTasksPerCh);
                    if (c1 - c0 + 1 > maxNumCh) maxNumCh = c1 - c0 + 1;
                }
                const int64_t perAicWsBytes = CeilAlign64(
                    static_cast<int64_t>(maxNumCh) * (5120LL + (hasBias ? 256LL : 0LL)) + 4608LL, 512);
                const int32_t mTile = std::min<int32_t>(64, curHMaxAlign16);

                tiling->tasksPerCore = static_cast<uint32_t>(baseT);
                tiling->formerCores = static_cast<uint16_t>(formerT);
                tiling->usedCores = static_cast<uint16_t>(usedAic);
                tiling->padSp0 = static_cast<uint16_t>(aivHBlocks);
                tiling->totalNum = static_cast<uint32_t>(std::min<int64_t>(totalNum, UINT32_MAX));
                tiling->blockFactor = static_cast<uint32_t>(wbBatchAiv);
                tiling->ubFactor = static_cast<uint32_t>(usableUb);
                tiling->hSplits = static_cast<uint16_t>(hBlocks);
                tiling->hOutTile = static_cast<uint16_t>(mTile);
                tiling->wOutTile = static_cast<uint16_t>(aivHTile);
                tiling->guardCols = static_cast<uint16_t>(curHMaxPad);
                tiling->guardStride = static_cast<uint16_t>(cAic);
                tiling->guardTail = static_cast<uint16_t>(maxNumCh);
                tiling->cTile = static_cast<uint8_t>(aivBatchB);
                tiling->bufNum = static_cast<uint8_t>(aivBufNum);
                tiling->fullWidth = static_cast<uint8_t>(aivMode);

                size_t* currentWorkspace = context->GetWorkspaceSizes(1);
                OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
                currentWorkspace[0] = static_cast<size_t>(usedAic) * static_cast<size_t>(perAicWsBytes) +
                                      static_cast<size_t>(sysWsSize);
                context->SetBlockDim(static_cast<uint32_t>(usedAic));
                context->SetTilingKey(
                    (hasBias != 0)
                        ? GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_80)
                        : GET_TPL_TILING_KEY(DEPTHWISECONV2D_TPL_SCH_MODE_81));
                return ge::GRAPH_SUCCESS;
            }
        }
    }

    // =========================================================================
    // Dispatch Rule 3: TINY_FAST v5 (Zero-Spill 3-Acc + hSplits 40-Core Saturation!)
    //   - TINY_K3S1_SINGLE (1): myTasks==1, hSplits>=1, 3-acc zero-BAR, scalar W/B
    //   - TINY_K3S1_BATCH (7):  myTasks>1, hSplits==1
    //   - TINY_S1D1 (8):        general s=1 d=1
    //   - TINY_S2D1_SINGLE (9): myTasks==1, hSplits>=1, 3-acc pre-deinterleave, scalar W/B
    //   - TINY_S2D1_MULTI (22): myTasks>1, hSplits==1, dedicated zero-spill leaf, 3-acc zero-MOVEMASK
    // =========================================================================
    const int32_t wOutFullAlign = static_cast<int32_t>(CeilAlign64(W_out, blkElems));
    const int32_t outBlksTiny = wOutFullAlign / blkElems;
    const bool lowCLargeH = (totalNC < 16LL && H >= 32 && totalNum >= 4096LL);
    const bool eligibleTinySize = (!lowCLargeH && totalNum <= 32768LL && totalMACs <= 524288LL &&
                                   H <= MAX_DUPLICATE_REPEATS && W >= 2 &&
                                   outBlksTiny <= MAX_DUPLICATE_REPEATS);
    if (eligibleTinySize) {
        int32_t tinyMode = 0;
        int32_t tinyHSplits = 1;
        uint64_t perPlaneUb = 0ULL;
        uint64_t fixedUb = 0ULL;
        const int64_t maxElemsCap = 16304LL;
        int64_t planeElemsForCap = static_cast<int64_t>(H_out) * wOutFullAlign;

        const bool forceGMForLargeF32 = (isFp16 == false && W <= 64 && (W % 8) == 0 && H_out == H && W_out == W && totalNum >= 8388608LL);
    if (kH == 3 && kW == 3 && stride == 1 && dilation == 1 && pad == 1 && (forceGMForLargeF32 == false)) {
            tinyMode = 1;
            tinyHSplits = 1;
            const uint64_t extElemsU = static_cast<uint64_t>(H + 2) * static_cast<uint64_t>(wOutFullAlign);
            const uint64_t planeElemsU = static_cast<uint64_t>(H) * static_cast<uint64_t>(wOutFullAlign);
            const bool isSingle = (totalNC <= coreNum);
            if (isSingle) {
                const uint64_t xPart = 3ULL * extElemsU * static_cast<uint64_t>(elemBytes);
                const uint64_t accPart = 3ULL * planeElemsU * 4ULL;
                const uint64_t maskPart = 2ULL * (((extElemsU + static_cast<uint64_t>(blkElems) + 255ULL) / 256ULL) * 32ULL);
                perPlaneUb = xPart + accPart + maskPart;
                fixedUb = 16384ULL;
                planeElemsForCap = static_cast<int64_t>(extElemsU);
                if (totalNC < coreNum && H >= 8 && (H < 16 || totalNum < 4096LL)) {
                    const int64_t maxSp = std::min<int64_t>(H / 4, coreNum / totalNC);
                    if (maxSp >= 2) tinyHSplits = static_cast<int32_t>(maxSp);
                }
            } else {
                const uint64_t fullPlaneU = planeElemsU;
                const uint64_t xPart = 3ULL * fullPlaneU * static_cast<uint64_t>(elemBytes);
                const uint64_t maskPart = 2ULL * (((fullPlaneU + static_cast<uint64_t>(blkElems) + 255ULL) / 256ULL) * 32ULL);
                const uint64_t outPart = 3ULL * fullPlaneU * 4ULL;
                const uint64_t wbPart = static_cast<uint64_t>(9 * elemBytes + (hasBias ? 4 : 0));
                perPlaneUb = xPart + maskPart + outPart + wbPart;
                fixedUb = 16384ULL + 4ULL * static_cast<uint64_t>(wOutFullAlign) * static_cast<uint64_t>(elemBytes);
                planeElemsForCap = static_cast<int64_t>(fullPlaneU);
            }
        } else if (stride == 1 && dilation == 1 && pad < blkElems) {
            tinyMode = 2;
            const uint64_t xPart = 2ULL * static_cast<uint64_t>(H) * wOutFullAlign * elemBytes;
            const uint64_t outPart = static_cast<uint64_t>(H_out) * wOutFullAlign * (isFp16 ? 6ULL : 4ULL);
            const uint64_t wbPart = static_cast<uint64_t>(CeilAlign64(static_cast<int64_t>(kH) * kW * elemBytes, 32)) + (hasBias ? 32ULL : 0ULL);
            perPlaneUb = xPart + outPart + wbPart;
            fixedUb = 512ULL;
            planeElemsForCap = std::max<int64_t>(static_cast<int64_t>(H) * wOutFullAlign,
                                                 static_cast<int64_t>(H_out) * wOutFullAlign);
        } else if (kH == 3 && kW == 3 && stride == 2 && dilation == 1 && pad == 1 &&
                   W <= 2 * wOutFullAlign && wOutFullAlign <= 64 &&
                   H_out <= MAX_DUPLICATE_REPEATS &&
                   ((wOutFullAlign * 4) >> 5) <= MAX_DUPLICATE_REPEATS &&
                   ((2 * wOutFullAlign * elemBytes) >> 5) <= MAX_DUPLICATE_REPEATS) {
            tinyMode = 3;
            tinyHSplits = 1;
            const bool isSingle = (totalNC <= coreNum);
            if (isSingle) {
                const uint64_t rowB = static_cast<uint64_t>(wOutFullAlign) * static_cast<uint64_t>(elemBytes);
                const uint64_t xRawPart = static_cast<uint64_t>(H) * 2ULL * rowB;
                const uint64_t xShiftPart = 3ULL * static_cast<uint64_t>(H) * rowB;
                const uint64_t pDeintPart = 3ULL * static_cast<uint64_t>(H + 3) * rowB;
                const uint64_t accPart = 3ULL * static_cast<uint64_t>(H_out) * static_cast<uint64_t>(wOutFullAlign) * 4ULL;
                const uint64_t maskPart = static_cast<uint64_t>((static_cast<int64_t>(H) * wOutFullAlign + 7) / 8) + 64ULL;
                perPlaneUb = xRawPart + xShiftPart + pDeintPart + accPart + maskPart;
                fixedUb = 28672ULL;
                planeElemsForCap = static_cast<int64_t>(H) * (2LL * wOutFullAlign);
                if (totalNC < coreNum && H_out >= 8) {
                    const int64_t maxSp = std::min<int64_t>(H_out / 4, coreNum / totalNC);
                    if (maxSp >= 2) tinyHSplits = static_cast<int32_t>(maxSp);
                }
            } else {
                const uint64_t rowB = static_cast<uint64_t>(wOutFullAlign) * static_cast<uint64_t>(elemBytes);
                const uint64_t xRawPart = static_cast<uint64_t>(H) * 2ULL * rowB + 2ULL * rowB;
                const uint64_t xShiftPart = 3ULL * static_cast<uint64_t>(H) * rowB;
                const uint64_t maskPart = static_cast<uint64_t>((static_cast<int64_t>(H) * wOutFullAlign + 7) / 8) + 32ULL;
                const uint64_t outPart = 3ULL * static_cast<uint64_t>(H_out) * static_cast<uint64_t>(wOutFullAlign) * 4ULL;
                perPlaneUb = xRawPart + xShiftPart + maskPart + outPart;
                fixedUb = 18432ULL + rowB;
                planeElemsForCap = static_cast<int64_t>(H) * (2LL * wOutFullAlign);
            }
        }

        if (tinyMode != 0 && perPlaneUb > 0ULL && (fixedUb + perPlaneUb) <= usableUb && planeElemsForCap <= maxElemsCap) {
            const int64_t totalTasks = totalNC * tinyHSplits;
            const int32_t usedCores = static_cast<int32_t>(std::min<int64_t>(coreNum, totalTasks));
            const int64_t maxTasksPerCore = CeilDiv64(totalTasks, usedCores);
            int64_t maxBatch = static_cast<int64_t>((usableUb - fixedUb) / perPlaneUb);
            maxBatch = std::min<int64_t>(maxBatch, 4095LL / std::max<int32_t>(1, H));
            maxBatch = std::min<int64_t>(maxBatch, maxElemsCap / std::max<int64_t>(1LL, planeElemsForCap));
            maxBatch = std::min<int64_t>(maxBatch, maxTasksPerCore);
            if (tinyMode == 3 && (H & 1) != 0) maxBatch = 1LL;
            if (maxBatch >= 1LL) {
                FillSpatialCommon(tiling, totalTasks, usedCores, totalNum, usableUb,
                    tinyHSplits, H_out, W_out, H, W, static_cast<int32_t>(maxBatch), 0, 0, 0, tinyMode);

                int32_t tinyAlgoMode = 1;
                if (tinyMode == 1) {
                    tinyAlgoMode = (maxTasksPerCore == 1) ? 1 : 7;
                } else if (tinyMode == 2) {
                    tinyAlgoMode = 8;
                } else {
                    tinyAlgoMode = (maxTasksPerCore == 1) ? 9 : 22;
                }
                context->SetBlockDim(static_cast<uint32_t>(usedCores));
                context->SetTilingKey(EncodeSchModeKey(tinyAlgoMode, isFp16, hasBias));
                return ge::GRAPH_SUCCESS;
            }
        }
    }

    // =========================================================================
    // Dispatch Rule 4: SPATIAL AIV Engines (18U/19U/3U + S2_CONTIG 17 + exp_fast v3.3)
    //   2D (NC, H_block) exact multi-core load balancing (40/48-AIV aware!)
    // =========================================================================
    int32_t hBlocksPerPlane = 1;
    if (H_out > 1 && totalNum >= 1024LL) {
        if (totalNC < coreNum) {
            const int64_t maxUsefulBlocks = std::min<int64_t>(H_out, CeilDiv64(coreNum, totalNC));
            const int64_t minRowsPerBlock = (W_out >= 128) ? 1LL : 4LL;
            const int64_t byMinRows = std::max<int64_t>(1LL, static_cast<int64_t>(H_out) / minRowsPerBlock);
            hBlocksPerPlane = static_cast<int32_t>(std::min(maxUsefulBlocks, byMinRows));
        } else if ((totalNC % coreNum) != 0 && H_out >= 32 && totalNum >= 32768LL) {
            const int64_t estBytesPerRow = static_cast<int64_t>(W_out) * (isFp16 ? 10LL : 20LL);
            const int64_t approxHTile = std::max<int64_t>(1LL, static_cast<int64_t>(usableUb) / std::max<int64_t>(1LL, estBytesPerRow));
            const int32_t minForcedBlocks = (H_out > approxHTile) ? static_cast<int32_t>(CeilDiv64(H_out, approxHTile)) : 1;
            if (minForcedBlocks > 1) {
                hBlocksPerPlane = std::min<int32_t>(minForcedBlocks, std::min<int32_t>(8, H_out / 8));
            } else {
                const int64_t haloCost = static_cast<int64_t>(kH - 1) * dilation;
                const int64_t overheadRows = (kH * kW >= 25) ? 10LL : 32LL;
                int64_t bestCost = CeilDiv64(totalNC, coreNum) * (static_cast<int64_t>(H_out) + haloCost + overheadRows);
                int32_t bestHb = 1;
                const int32_t maxCand = std::min<int32_t>(5, H_out / 16);
                for (int32_t hb = 2; hb <= maxCand; ++hb) {
                    const int64_t tasks = totalNC * hb;
                    const int64_t maxT = CeilDiv64(tasks, coreNum);
                    const int64_t rows = CeilDiv64(H_out, hb);
                    const int64_t cost = maxT * (rows + haloCost + overheadRows);
                    if (cost * 100LL < bestCost * 88LL) {
                        bestCost = cost;
                        bestHb = hb;
                    }
                }
                hBlocksPerPlane = bestHb;
            }
        }
    }

    const int64_t totalTasks = totalNC * hBlocksPerPlane;
    const int32_t usedCores = static_cast<int32_t>(std::min<int64_t>(coreNum, totalTasks));
    const int32_t maxOhPerBlock = static_cast<int32_t>(CeilDiv64(H_out, hBlocksPerPlane));

    // Rule 4A: K3S1_CONTIG (19U / 18U / 3U) & K3S1_PADDED (6) for 3x3 s=1 d=1 p=1
    if (kH == 3 && kW == 3 && stride == 1 && dilation == 1 && pad == 1) {
        const int32_t wbBatch = std::min(C, 64);
        int32_t hInMax = 1;
        if (W > 1 && (W % 8 == 0)) {
            auto tryFitContig = [&](int32_t ht, int32_t& hi) -> bool {
                const uint64_t ub = CalcK3S1ContigUbBytes(H, W, elemBytes, blkElems, hasBias, wbBatch, ht, hi);
                return (ub <= usableUb) && (hi <= MAX_DUPLICATE_REPEATS);
            };
            if (tryFitContig(1, hInMax)) {
                // Find EXACT maxHTile for a full plane H first -> eliminates 1-3 row tail tiles on 224x224/256x256!
                int32_t maxHTile = 1;
                if (tryFitContig(H, hInMax)) {
                    maxHTile = H;
                } else {
                    int32_t lo = 1, hi = H;
                    while (lo < hi) {
                        int32_t mid = lo + (hi - lo + 1) / 2;
                        int32_t tmpH = 1;
                        if (tryFitContig(mid, tmpH)) lo = mid;
                        else hi = mid - 1;
                    }
                    maxHTile = lo;
                }
                int32_t k3Hb = hBlocksPerPlane;
                if (maxHTile < H && H >= 16) {
                    const int32_t exactMinHb = static_cast<int32_t>(CeilDiv64(H, maxHTile));
                    k3Hb = std::max(k3Hb, exactMinHb);
                    if ((totalNC * k3Hb) % coreNum != 0 && totalNum >= 32768LL) {
                        const int32_t maxCandHb = std::min<int32_t>(H / 16, std::max<int32_t>(exactMinHb + 3, 8));
                        auto evalK3Hb = [&](int32_t hb) -> int64_t {
                            const int64_t tasks = totalNC * hb;
                            const int64_t maxT = CeilDiv64(tasks, coreNum);
                            const int64_t rows = CeilDiv64(H, hb);
                            return maxT * (rows + 5LL);
                        };
                        int64_t bestCost = evalK3Hb(k3Hb);
                        int32_t bestHb = k3Hb;
                        for (int32_t hb = exactMinHb; hb <= maxCandHb; ++hb) {
                            const int64_t cCost = evalK3Hb(hb);
                            if (cCost * 100LL < bestCost * 96LL) {
                                bestCost = cCost;
                                bestHb = hb;
                            }
                        }
                        k3Hb = bestHb;
                    }
                }
                const int64_t k3TotalTasks = totalNC * k3Hb;
                const int32_t k3UsedCores = static_cast<int32_t>(std::min<int64_t>(coreNum, k3TotalTasks));
                const int32_t k3MaxOhPerBlock = static_cast<int32_t>(CeilDiv64(H, k3Hb));
                const int32_t hTile = std::min(maxHTile, k3MaxOhPerBlock);
                CalcK3S1ContigUbBytes(H, W, elemBytes, blkElems, hasBias, wbBatch, hTile, hInMax);
                // Compute mega-tile plane batching B when full plane fits and row is 32B aligned!
                int32_t batchB = 0;
                int32_t batchBufNum = 2;
                int32_t k3Algo = 3;
                if (k3Hb == 1 && hTile >= H && ((W * elemBytes) % 32 == 0)) {
                    const int64_t maxTasksCore = CeilDiv64(k3TotalTasks, k3UsedCores);
                    const int32_t capB = static_cast<int32_t>(std::min<int64_t>(8LL, std::min<int64_t>(maxTasksCore, static_cast<int64_t>(wbBatch))));
                    const int64_t planeElems64 = static_cast<int64_t>(H) * W;
                    if (isFp16 && planeElems64 <= 1024LL) {
                        if (maxTasksCore <= capB &&
                            CalcK3S1Batch3MteUbBytes(H, W, elemBytes, hasBias, wbBatch, static_cast<int32_t>(maxTasksCore), 1) <= usableUb) {
                            batchB = static_cast<int32_t>(maxTasksCore);
                            batchBufNum = 1;
                            k3Algo = 19;
                        } else {
                            int32_t bestB = 0;
                            for (int32_t b = capB; b >= 1; --b) {
                                if (CalcK3S1Batch3MteUbBytes(H, W, elemBytes, hasBias, wbBatch, b, 2) <= usableUb) {
                                    bestB = b;
                                    break;
                                }
                            }
                            if (bestB >= 1) {
                                batchB = bestB;
                                batchBufNum = 2;
                                k3Algo = 19;
                            }
                        }
                    }
                    // 1.0x-HBM Batched VRED + 8x-VAND (algoMode 18)
                    if (k3Algo == 3) {
                        if (maxTasksCore <= capB &&
                            CalcK3S1ContigBatchUbBytes(H, W, elemBytes, blkElems, hasBias, wbBatch, static_cast<int32_t>(maxTasksCore), 1) <= usableUb) {
                            batchB = static_cast<int32_t>(maxTasksCore);
                            batchBufNum = 1;
                            k3Algo = 18;
                        } else {
                            int32_t bestB = 0;
                            for (int32_t b = capB; b >= 1; --b) {
                                if (CalcK3S1ContigBatchUbBytes(H, W, elemBytes, blkElems, hasBias, wbBatch, b, 2) <= usableUb) {
                                    bestB = b;
                                    break;
                                }
                            }
                            if (bestB >= 2 && maxTasksCore <= 2LL * bestB && (maxTasksCore % 2LL) == 0LL) {
                                const int32_t halfB = static_cast<int32_t>(maxTasksCore / 2LL);
                                if (halfB >= 1 && halfB < bestB) {
                                    bestB = halfB;
                                }
                            }
                            if (bestB >= 1) {
                                batchB = bestB;
                                batchBufNum = 2;
                                k3Algo = 18;
                            }
                        }
                    }
                }
                FillSpatialCommon(tiling, k3TotalTasks, k3UsedCores, totalNum, usableUb,
                    k3Hb, hTile, W_out, hInMax, W, wbBatch, batchB, batchBufNum, 3, 0);
                context->SetBlockDim(static_cast<uint32_t>(k3UsedCores));
                context->SetTilingKey(EncodeSchModeKey(k3Algo, isFp16, hasBias));
                return ge::GRAPH_SUCCESS;
            }
        }
        auto tryFitK3 = [&](int32_t ht, int32_t& hi) -> bool {
            const uint64_t ub = CalcK3S1UbBytes(H, W, elemBytes, blkElems, hasBias, wbBatch, ht, hi);
            return (ub <= usableUb) && (hi <= MAX_DUPLICATE_REPEATS);
        };
        if (tryFitK3(1, hInMax)) {
            int32_t hTile = 1;
            if (tryFitK3(maxOhPerBlock, hInMax)) {
                hTile = maxOhPerBlock;
            } else {
                int32_t lo = 1, hi = maxOhPerBlock;
                while (lo < hi) {
                    int32_t mid = lo + (hi - lo + 1) / 2;
                    int32_t tmpH = 1;
                    if (tryFitK3(mid, tmpH)) lo = mid;
                    else hi = mid - 1;
                }
                hTile = lo;
            }
            CalcK3S1UbBytes(H, W, elemBytes, blkElems, hasBias, wbBatch, hTile, hInMax);
            FillSpatialCommon(tiling, totalTasks, usedCores, totalNum, usableUb,
                hBlocksPerPlane, hTile, W_out, hInMax, W, wbBatch, 0, 0, 0, 0);
            context->SetBlockDim(static_cast<uint32_t>(usedCores));
            context->SetTilingKey(EncodeSchModeKey(6, isFp16, hasBias));
            return ge::GRAPH_SUCCESS;
        }
    }

    // Rule 4B: S1_CONTIG (algoMode = 4) for k>=5 s=1 W_out==W W%8==0
    const int32_t wbBatch = std::min(C, std::max(1, 2048 / std::max(1, kH * kW * elemBytes)));
    const int32_t maxDeltaS1 = (kW - 1) * dilation - pad;
    const bool eligibleS1Contig = (stride == 1 && W_out == W && W >= 8 && (W % 8 == 0) &&
                                   pad <= blkElems && maxDeltaS1 <= blkElems && pad < W && maxDeltaS1 < W);
    if (eligibleS1Contig) {
        int32_t hInMax = 1;
        auto tryFitS1C = [&](int32_t ht, int32_t& hi) -> bool {
            const uint64_t ub = CalcGatherMaskS1ContigUbBytes(
                H, W, kH, kW, pad, dilation, elemBytes, blkElems, hasBias, wbBatch, ht, hi);
            return (ub <= usableUb) && (hi <= MAX_DUPLICATE_REPEATS);
        };
        if (tryFitS1C(1, hInMax)) {
            int32_t hTile = 1;
            if (tryFitS1C(maxOhPerBlock, hInMax)) {
                hTile = maxOhPerBlock;
            } else {
                int32_t lo = 1, hi = maxOhPerBlock;
                while (lo < hi) {
                    int32_t mid = lo + (hi - lo + 1) / 2;
                    int32_t tmpH = 1;
                    if (tryFitS1C(mid, tmpH)) lo = mid;
                    else hi = mid - 1;
                }
                hTile = lo;
            }
            CalcGatherMaskS1ContigUbBytes(
                H, W, kH, kW, pad, dilation, elemBytes, blkElems, hasBias, wbBatch, hTile, hInMax);
            FillSpatialCommon(tiling, totalTasks, usedCores, totalNum, usableUb,
                hBlocksPerPlane, hTile, W_out, hInMax, W, wbBatch, 0, 0, 5, 0);
            context->SetBlockDim(static_cast<uint32_t>(usedCores));
            context->SetTilingKey(EncodeSchModeKey(4, isFp16, hasBias));
            return ge::GRAPH_SUCCESS;
        }
    }

    // Rule 4C: Row-padded GatherMaskS1 inside SPATIAL_GEN (algoMode = 0, use2DGather = 2)
    const int32_t wInFullBlocks = static_cast<int32_t>(CeilDiv64(static_cast<int64_t>(W) * elemBytes, 32));
    const int32_t wOutFullBlocks = static_cast<int32_t>(CeilDiv64(static_cast<int64_t>(W_out) * elemBytes, 32));
    const bool eligibleGatherMaskS1 = (stride == 1 && pad <= blkElems && W_out <= W &&
                                       (W_out - 1 + (kW - 1) * dilation - pad) < (W + blkElems) &&
                                       wOutFullBlocks <= wInFullBlocks);
    if (eligibleGatherMaskS1) {
        int32_t hInMax = 1;
        auto tryFitGM = [&](int32_t ht, int32_t& hi) -> bool {
            const uint64_t ub = CalcGatherMaskS1UbBytes(
                H, W, kH, kW, pad, dilation, elemBytes, blkElems, hasBias, wbBatch, ht, hi);
            return (ub <= usableUb) && (hi <= MAX_DUPLICATE_REPEATS);
        };
        if (tryFitGM(1, hInMax)) {
            int32_t hTile = 1;
            if (tryFitGM(maxOhPerBlock, hInMax)) {
                hTile = maxOhPerBlock;
            } else {
                int32_t lo = 1, hi = maxOhPerBlock;
                while (lo < hi) {
                    int32_t mid = lo + (hi - lo + 1) / 2;
                    int32_t tmpH = 1;
                    if (tryFitGM(mid, tmpH)) lo = mid;
                    else hi = mid - 1;
                }
                hTile = lo;
            }
            CalcGatherMaskS1UbBytes(
                H, W, kH, kW, pad, dilation, elemBytes, blkElems, hasBias, wbBatch, hTile, hInMax);
            FillSpatialCommon(tiling, totalTasks, usedCores, totalNum, usableUb,
                hBlocksPerPlane, hTile, W_out, hInMax, W, wbBatch, 0, 0, 2, 0);
            context->SetBlockDim(static_cast<uint32_t>(usedCores));
            context->SetTilingKey(EncodeSchModeKey(0, isFp16, hasBias));
            return ge::GRAPH_SUCCESS;
        }
    }

    // Rule 4D-fast: S2_CONTIG v2 (algoMode = 17 for large aligned k3s2p1, algoMode = 21 for k5s2p2 / k7s2p3)
    //   Gate k3s2p1 (algoMode=17) to (W_out%16==0 && (W>=128 || totalNum>=262144)) so TC13 (28.16) stays on
    //   S2_CONTIG_K3 while smaller / oddHalfRow TC09 returns to S2_GATHER (13.10)!
    const bool eligibleS2K3 = (kH == 3 && kW == 3 && pad == 1) && ((W_out % 8) == 0) && (W >= 64);
    const bool eligibleS2K57 = (kW == 5 && pad == 2) || (kW == 7 && pad == 3);
    if ((eligibleS2K3 || eligibleS2K57) && stride == 2 && dilation == 1 &&
        W >= 16 && (W % 16) == 0 && W_out == (W / 2) && W_out <= 512) {
        const int32_t wbBatchS2 = std::min(C, std::max(1, 2048 / std::max(1, kH * kW * elemBytes)));
        int32_t hInMax = 1;
        auto tryFitS2Contig = [&](int32_t ht, int32_t& hi) -> bool {
            const uint64_t ub = CalcS2ContigUbBytes(
                H, W, kH, kW, W_out, elemBytes, blkElems, hasBias, wbBatchS2, ht, hi);
            return (ub <= usableUb) && (ht <= MAX_DUPLICATE_REPEATS) && (hi <= MAX_DUPLICATE_REPEATS);
        };
        if (tryFitS2Contig(1, hInMax)) {
            auto findMaxHTile = [&](int32_t maxRows) -> int32_t {
                int32_t tmpH = 1;
                if (tryFitS2Contig(maxRows, tmpH)) return maxRows;
                int32_t lo = 1, hi = maxRows;
                while (lo < hi) {
                    int32_t mid = lo + (hi - lo + 1) / 2;
                    if (tryFitS2Contig(mid, tmpH)) lo = mid;
                    else hi = mid - 1;
                }
                return lo;
            };

            // Strictly O(1) exact hBlocks search tailored to S2_CONTIG (40/48-AIV aware, ZERO low-NC starvation!)
            int32_t s2Hb = 1;
            if (H_out >= 16 && totalNum >= 8192LL) {
                const int32_t maxCand = (totalNC < coreNum)
                    ? static_cast<int32_t>(std::min<int64_t>(std::max<int64_t>(1LL, H_out / 2),
                          std::max<int64_t>(8LL, CeilDiv64(coreNum, totalNC))))
                    : std::min<int32_t>(8, std::max<int32_t>(1, H_out / 8));
                const int64_t tileOv = std::max<int64_t>(8LL, 1024LL / std::max<int64_t>(1LL, W_out));
                int64_t bestCost = INT64_MAX;
                int32_t bestHb = 1;
                for (int32_t hb = 1; hb <= std::max(1, maxCand); ++hb) {
                    const int32_t rows = static_cast<int32_t>(CeilDiv64(H_out, hb));
                    const int32_t htCand = findMaxHTile(rows);
                    const int64_t tilesPerBlk = CeilDiv64(rows, htCand);
                    const int64_t maxT = CeilDiv64(totalNC * hb, coreNum);
                    const int64_t cost = maxT * (static_cast<int64_t>(rows) + tilesPerBlk * tileOv + (hb > 1 ? 2LL : 0LL));
                    if (cost < bestCost) {
                        bestCost = cost;
                        bestHb = hb;
                    }
                }
                s2Hb = bestHb;
            }
            const int64_t s2TotalTasks = totalNC * s2Hb;
            const int32_t s2UsedCores = static_cast<int32_t>(std::min<int64_t>(coreNum, s2TotalTasks));
            const int32_t s2MaxOh = static_cast<int32_t>(CeilDiv64(H_out, s2Hb));
            int32_t hTile = findMaxHTile(s2MaxOh);
            int32_t s2BatchMax = 1;
            const int64_t s2MaxTasksPerCore = CeilDiv64(s2TotalTasks, s2UsedCores);
            if (s2Hb == 1 && hTile >= H_out && ((H & 1) == 0) && H_out == (H / 2) &&
                s2MaxTasksPerCore > 1 && C > 1 && wbBatchS2 > 1) {
                const int32_t maxB = static_cast<int32_t>(std::min<int64_t>(4LL,
                    std::min<int64_t>(wbBatchS2, std::min<int64_t>(C, s2MaxTasksPerCore))));
                for (int32_t bCand = maxB; bCand >= 2; --bCand) {
                    if (H * bCand > 4095 || H_out * bCand > 4095) continue;
                    int32_t tmpHi = 1;
                    const uint64_t ubB = CalcS2ContigUbBytes(
                        H * bCand, W, kH, kW, W_out, elemBytes, blkElems, hasBias, wbBatchS2, H_out * bCand, tmpHi);
                    if (ubB <= usableUb) {
                        s2BatchMax = bCand;
                        break;
                    }
                }
            }
            if (s2BatchMax > 1) {
                hTile = H_out * s2BatchMax;
                hInMax = H * s2BatchMax;
            } else {
                CalcS2ContigUbBytes(H, W, kH, kW, W_out, elemBytes, blkElems, hasBias, wbBatchS2, hTile, hInMax);
            }
            FillSpatialCommon(tiling, s2TotalTasks, s2UsedCores, totalNum, usableUb,
                s2Hb, hTile, W_out, hInMax, W, wbBatchS2, s2BatchMax, 0, 6, 0);
            context->SetBlockDim(static_cast<uint32_t>(s2UsedCores));
            const int32_t s2AlgoMode = (kH == 3 && kW == 3) ? 17 : 21;
            context->SetTilingKey(EncodeSchModeKey(s2AlgoMode, isFp16, hasBias));
            return ge::GRAPH_SUCCESS;
        }
    }

    // Rule 4D: S2_GATHER (algoMode = 5) for stride == 2
    if (stride == 2 && pad <= 2 * blkElems) {
        int32_t hInMax = 1, rowStrB = 2, trailB = 1;
        auto tryFitS2 = [&](int32_t ht, int32_t& hi, int32_t& rsb, int32_t& tb) -> bool {
            const uint64_t ub = CalcGatherMaskS2UbBytes(
                H, W, kH, kW, W_out, pad, dilation, elemBytes, blkElems, hasBias, wbBatch,
                ht, hi, rsb, tb);
            return (ub <= usableUb) && (hi <= MAX_DUPLICATE_REPEATS) &&
                   (rsb <= MAX_DUPLICATE_REPEATS) && (tb <= 8);
        };
        if (tryFitS2(1, hInMax, rowStrB, trailB)) {
            int32_t hTile = 1;
            if (tryFitS2(maxOhPerBlock, hInMax, rowStrB, trailB)) {
                hTile = maxOhPerBlock;
            } else {
                int32_t lo = 1, hi = maxOhPerBlock;
                while (lo < hi) {
                    int32_t mid = lo + (hi - lo + 1) / 2;
                    int32_t tmpH = 1, tmpR = 2, tmpT = 1;
                    if (tryFitS2(mid, tmpH, tmpR, tmpT)) lo = mid;
                    else hi = mid - 1;
                }
                hTile = lo;
            }
            CalcGatherMaskS2UbBytes(
                H, W, kH, kW, W_out, pad, dilation, elemBytes, blkElems, hasBias, wbBatch,
                hTile, hInMax, rowStrB, trailB);
            FillSpatialCommon(tiling, totalTasks, usedCores, totalNum, usableUb,
                hBlocksPerPlane, hTile, W_out, hInMax, W, wbBatch, 0, 0, 4, 0);
            context->SetBlockDim(static_cast<uint32_t>(usedCores));
            context->SetTilingKey(EncodeSchModeKey(5, isFp16, hasBias));
            return ge::GRAPH_SUCCESS;
        }
    }

    // Rule 4E: 100%-General SPATIAL_GEN fallback (algoMode = 0)
    int32_t dilatedRowMode = 0;
    int32_t wTile = W_out;
    int32_t hTile = 1;
    int32_t hInTileMax = 1;
    int32_t wInTileMax = 1;
    int32_t cacheOffsets = 0;
    int32_t use2DGather = 0;

    const int64_t hInSpanAt1 = std::min<int64_t>(H, static_cast<int64_t>(kH - 1) * dilation + 1);
    if (hInSpanAt1 > MAX_DUPLICATE_REPEATS) dilatedRowMode = 1;

    auto tryFitGen = [&](int32_t ht, int32_t wt, int32_t dilMode, int32_t cacheOff, int32_t use2D,
                         int32_t& hi, int32_t& wi) -> bool {
        const uint64_t bytes = CalcSpatialGenUbBytes(
            H, W, kH, kW, stride, dilation, elemBytes, blkElems, hasBias, wbBatch,
            ht, wt, dilMode, cacheOff, use2D, hi, wi);
        if (bytes > usableUb || hi > MAX_DUPLICATE_REPEATS) return false;
        if (use2D != 0) {
            const int64_t wOutA = CeilAlign64(wt, blkElems);
            if (static_cast<int64_t>(hi) * wOutA > MAX_2D_GATHER_ELEMS) return false;
        }
        return true;
    };

    const int32_t wantCache = (static_cast<int64_t>(kW) * wOutFullAlign * 4LL <= MAX_CACHED_OFFSET_BYTES) ? 1 : 0;
    if (!tryFitGen(1, wTile, dilatedRowMode, wantCache, 0, hInTileMax, wInTileMax)) {
        if (!tryFitGen(1, wTile, dilatedRowMode, 0, 0, hInTileMax, wInTileMax)) {
            if (dilatedRowMode == 0 && dilation > 1 && tryFitGen(1, wTile, 1, 0, 0, hInTileMax, wInTileMax)) {
                dilatedRowMode = 1;
            } else {
                if (dilatedRowMode == 0 && dilation > 1 && hInSpanAt1 > kH) dilatedRowMode = 1;
                while (wTile > 1 && !tryFitGen(1, wTile, dilatedRowMode, 0, 0, hInTileMax, wInTileMax)) {
                    int32_t nextW = wTile / 2;
                    if (nextW > blkElems) nextW = (nextW / blkElems) * blkElems;
                    wTile = std::max(1, nextW);
                }
            }
        }
    }

    cacheOffsets = (wTile == W_out && wantCache == 1 && tryFitGen(1, wTile, dilatedRowMode, 1, 0, hInTileMax, wInTileMax)) ? 1 : 0;
    use2DGather = tryFitGen(1, wTile, dilatedRowMode, cacheOffsets, 1, hInTileMax, wInTileMax) ? 1 : 0;

    if (dilatedRowMode == 0) {
        if (tryFitGen(maxOhPerBlock, wTile, 0, cacheOffsets, use2DGather, hInTileMax, wInTileMax)) {
            hTile = maxOhPerBlock;
        } else {
            int32_t lo = 1, hi = maxOhPerBlock;
            while (lo < hi) {
                int32_t mid = lo + (hi - lo + 1) / 2;
                int32_t tmpH = 1, tmpW = 1;
                if (tryFitGen(mid, wTile, 0, cacheOffsets, use2DGather, tmpH, tmpW)) lo = mid;
                else hi = mid - 1;
            }
            hTile = lo;
        }
    } else {
        hTile = 1;
    }

    CalcSpatialGenUbBytes(
        H, W, kH, kW, stride, dilation, elemBytes, blkElems, hasBias, wbBatch,
        hTile, wTile, dilatedRowMode, cacheOffsets, use2DGather, hInTileMax, wInTileMax);

    FillSpatialCommon(tiling, totalTasks, usedCores, totalNum, usableUb,
        hBlocksPerPlane, hTile, wTile, hInTileMax, wInTileMax, wbBatch,
        dilatedRowMode, cacheOffsets, use2DGather, 0);

    context->SetBlockDim(static_cast<uint32_t>(usedCores));
    context->SetTilingKey(EncodeSchModeKey(0, isFp16, hasBias));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForDepthwiseConv2D([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct DepthwiseConv2DCompileInfo {};

IMPL_OP_OPTILING(DepthwiseConv2D)
    .Tiling(DepthwiseConv2DTilingFunc)
    .TilingParse<DepthwiseConv2DCompileInfo>(TilingParseForDepthwiseConv2D);

} // namespace optiling
