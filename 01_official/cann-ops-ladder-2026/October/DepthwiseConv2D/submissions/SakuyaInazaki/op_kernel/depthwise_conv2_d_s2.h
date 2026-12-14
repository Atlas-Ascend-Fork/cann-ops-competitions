/*!
 * \file depthwise_conv2_d_s2.h
 * \brief DepthwiseConv2D specialized stride==2 GatherMask (vreducev2) + Even/Odd Row Deinterleave AIV engine.
 *        v3.3:
 *        - Dedicated schMode entry (algoMode=5) + unified single loop + volatile UB_CFG_BASE reads ->
 *          CRUSHES the 7,908-cycle (56.7%!) GM stack spill bottleneck!
 *        - Early x0 DMA overlapped with x1 zeroing + 16-mask init + 32B-aligned w/b DavGmToUb!
 *        - FP16 bias folded into accBuf init when kH*kW <= 64!
 *        - Specialized zero-branch kH==3 && kW==3 && dilation==1 && pad==1 inner loop for k3s2!
 */

#ifndef DEPTHWISECONV2D_S2_H
#define DEPTHWISECONV2D_S2_H

#include "kernel_operator.h"
#include "depthwise_conv2_d_tiling_data.h"
#include "depthwise_conv2_d_dav.h"

namespace NsDepthwiseConv2D {

using namespace AscendC;

struct S2TileMeta {
    int64_t nc;
    int32_t c;
    int32_t oh0;
    int32_t curH;
    int32_t ihBeg;
    int32_t curHIn;
};

#if DW_DAV220_NPU

enum S2CfgIdx : uint32_t {
    S2_C = 0,
    S2_H = 1,
    S2_W = 2,
    S2_KH = 3,
    S2_KW = 4,
    S2_HOUT = 5,
    S2_WOUT = 6,
    S2_PAD = 7,
    S2_DIL = 8,
    S2_HBLOCKS = 9,
    S2_HTILE = 10,
    S2_WB_MAX = 11,
    S2_BASE_H = 12,
    S2_REM_H = 13,
    S2_LEAD_BLKS = 14,
    S2_LEAD_BYTES = 15,
    S2_IN_ROW_BLKS = 16,
    S2_TRAIL_ZERO_BLKS = 17,
    S2_RIGHT_PAD = 18,
    S2_ROW_STRIDE_ELEMS = 19,
    S2_OUT_ROW_BLKS = 20,
    S2_OUT_ROW_ELEMS = 21,
    S2_WOUT_BLKS = 22,
    S2_UB_OUT_STRIDE = 23,
    S2_MASK_WORDS = 24,
    S2_X0_OFF = 25,
    S2_X1_OFF = 26,
    S2_XSHIFT_OFF = 27,
    S2_XPARITY_OFF = 28,
    S2_Y0_OFF = 29,
    S2_Y1_OFF = 30,
    S2_ACC_OFF = 31
};
// Note: UB_CFG_BASE has 128B (32 uint32s); store mask/w/b offsets at UB_ARENA_BASE or compute from cfg?
// Even cleaner: pack tiny flags (H/W/kH/kW/pad/dil/rightPad) -> fits easily in <= 28 uint32s!

enum S2CfgIdxPacked : uint32_t {
    S2P_C = 0,
    S2P_H = 1,
    S2P_W = 2,
    S2P_KH_KW = 3,        // kH | (kW << 16)
    S2P_HOUT = 4,
    S2P_WOUT = 5,
    S2P_PAD_DIL = 6,      // pad | (dil << 16)
    S2P_HBLOCKS = 7,
    S2P_HTILE = 8,
    S2P_WB_MAX = 9,
    S2P_BASE_H = 10,
    S2P_REM_H = 11,
    S2P_LEAD_INROW = 12,  // leadBlks | (inRowBlocks << 16)
    S2P_TRAIL_RPAD = 13,  // trailZeroBlks | (rightPadElems << 16)
    S2P_ROW_STRIDE = 14,  // rowStrideElems
    S2P_OUT_BLKS_EL = 15, // outRowBlocks | (outRowElems << 16)
    S2P_WOUT_STRIDE = 16, // wOutBlocks | (ubOutSrcStride << 16)
    S2P_MASK_WORDS = 17,
    S2P_X0_OFF = 18,
    S2P_X1_OFF = 19,
    S2P_XSHIFT_OFF = 20,
    S2P_XPARITY_OFF = 21,
    S2P_Y0_OFF = 22,
    S2P_Y1_OFF = 23,
    S2P_ACC_OFF = 24,
    S2P_MASK_OFF = 25,
    S2P_W_OFF = 26,
    S2P_B_OFF = 27
};

template <typename T>
__aicore__ inline void IssueS2In(
    __gm__ T* xGM, const S2TileMeta& m, uint32_t slot, uint32_t xSlotOff, uint32_t leadBytes,
    int32_t H, int32_t W, int32_t inRowBlocks, int32_t trailZeroBlks, uint8_t rightPadElems)
{
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
    const event_t ev = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
    wait_flag(PIPE_V, PIPE_MTE2, ev);
    if (m.curHIn > 0) {
        const int64_t gmOff = (m.nc * H + m.ihBeg) * W;
        __ubuf__ T* const dstX = UbPtr<T>(xSlotOff + leadBytes);
        if (rightPadElems == 0 && (((gmOff * elemBytes) & 31) == 0)) {
            DavGmToUb<T>(dstX, xGM + gmOff, static_cast<uint16_t>(m.curHIn), static_cast<uint16_t>(inRowBlocks), 0U, static_cast<uint16_t>(trailZeroBlks));
        } else {
            DavGmToUbPad<T>(dstX, xGM + gmOff, static_cast<uint16_t>(m.curHIn), static_cast<uint32_t>(W * elemBytes), 0, rightPadElems, 0U, static_cast<uint16_t>(trailZeroBlks));
        }
    }
    set_flag(PIPE_MTE2, PIPE_V, ev);
}

template <typename T, bool HAS_BIAS>
__aicore__ inline void RunGatherMaskS2(
    GM_ADDR xAddr, GM_ADDR wAddr, GM_ADDR bAddr, GM_ADDR yAddr,
    TilingPtr td, int64_t taskStart, int64_t myTasks)
{
    using MaskT = typename AscendC::Std::conditional<sizeof(T) == 2, uint16_t, uint32_t>::type;
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
    constexpr int32_t blkElems = 32 / elemBytes;

    const int32_t C = td->C;
    const int32_t H = td->H;
    const int32_t W = td->W;
    const int32_t kH = td->kH;
    const int32_t kW = td->kW;
    const int32_t H_out = td->HOut;
    const int32_t W_out = td->WOut;
    const int32_t pad = td->pad;
    const int32_t dilation = td->dilation;
    const int32_t hBlocksPerPlane = td->hSplits;
    const int32_t hTile = td->hOutTile;
    const int32_t hInTileMax = td->guardCols;
    const int32_t wbBatchMax = td->guardTail;
    const int32_t kHW = kH * kW;

    const int32_t leadBlks = (pad > 0) ? ((pad + blkElems - 1) / blkElems) : 0;
    const int32_t inRowBlocks = (W * elemBytes + 31) >> 5;
    const int32_t wOutBlocks = (W_out * elemBytes + 31) >> 5;
    const int32_t maxIwPlus1 = (W_out - 1) * 2 + (kW - 1) * dilation - pad + 1;
    const int32_t needIwBlks = (maxIwPlus1 > 0) ? ((maxIwPlus1 + blkElems - 1) / blkElems) : 1;
    int32_t minRowBlks = inRowBlocks + ((leadBlks > 1) ? leadBlks : 1);
    if (needIwBlks > minRowBlks) minRowBlks = needIwBlks;
    if (2 * wOutBlocks > minRowBlks) minRowBlks = 2 * wOutBlocks;
    const int32_t rowStrideBlocks = ((minRowBlks + 1) >> 1) << 1;
    const int32_t trailZeroBlks = rowStrideBlocks - inRowBlocks;
    const int32_t rowStrideElems = rowStrideBlocks * blkElems;
    const int32_t outRowBlocks = rowStrideBlocks >> 1;
    const int32_t outRowElems = outRowBlocks * blkElems;
    const uint8_t rightPadElems = static_cast<uint8_t>(inRowBlocks * blkElems - W);

    const int32_t maxDelta = (kW - 1) * dilation - pad;
    const int32_t tailExtraBlks = (maxDelta > 0) ? ((maxDelta + blkElems - 1) / blkElems) : 0;
    const uint32_t leadBytes = static_cast<uint32_t>(leadBlks) * 32U;
    const uint32_t xDataElems = static_cast<uint32_t>(hInTileMax * rowStrideElems);
    const uint32_t xDataBytes = xDataElems * static_cast<uint32_t>(elemBytes);
    const uint32_t xSlotBytes = leadBytes + xDataBytes + static_cast<uint32_t>(tailExtraBlks + 1) * 32U;
    const uint32_t xShiftElems = static_cast<uint32_t>(hInTileMax * outRowElems);
    const uint32_t xShiftBytes = xShiftElems * static_cast<uint32_t>(elemBytes) + 32U;
    const uint32_t xParityBytes = xShiftElems * static_cast<uint32_t>(elemBytes) + 32U;
    const uint32_t ySlotElems = static_cast<uint32_t>(hTile * outRowElems);
    const uint32_t ySlotBytes = ySlotElems * static_cast<uint32_t>(elemBytes);
    const uint32_t accBytes = ySlotElems * 4U;
    const uint32_t maxSrcElems = xDataElems + static_cast<uint32_t>(blkElems);
    const uint32_t maskBytes = ((maxSrcElems + 255U) >> 8) << 5;
    const uint32_t allMasksBytes = static_cast<uint32_t>(blkElems) * maskBytes;
    const uint32_t wBytes = static_cast<uint32_t>(((wbBatchMax * kHW * elemBytes + 31) >> 5) << 5);

    const uint32_t x0Off = 0U;
    const uint32_t x1Off = xSlotBytes;
    const uint32_t xShiftOff = 2U * xSlotBytes;
    const uint32_t xParityOff = xShiftOff + xShiftBytes;
    const uint32_t y0Off = xParityOff + xParityBytes;
    const uint32_t y1Off = y0Off + ySlotBytes;
    const uint32_t accOff = y1Off + ySlotBytes;
    const uint32_t maskOff = accOff + accBytes;
    const uint32_t wOff = maskOff + allMasksBytes;
    const uint32_t bOff = wOff + wBytes;
    const int32_t maskWords = static_cast<int32_t>(maskBytes / sizeof(MaskT));

    const int32_t baseH = H_out / hBlocksPerPlane;
    const int32_t remH = H_out % hBlocksPerPlane;

    __ubuf__ uint32_t* const cfgW = UbCfgPtr();
    cfgW[S2P_C] = static_cast<uint32_t>(C);
    cfgW[S2P_H] = static_cast<uint32_t>(H);
    cfgW[S2P_W] = static_cast<uint32_t>(W);
    cfgW[S2P_KH_KW] = static_cast<uint32_t>(kH) | (static_cast<uint32_t>(kW) << 16);
    cfgW[S2P_HOUT] = static_cast<uint32_t>(H_out);
    cfgW[S2P_WOUT] = static_cast<uint32_t>(W_out);
    cfgW[S2P_PAD_DIL] = static_cast<uint32_t>(pad) | (static_cast<uint32_t>(dilation) << 16);
    cfgW[S2P_HBLOCKS] = static_cast<uint32_t>(hBlocksPerPlane);
    cfgW[S2P_HTILE] = static_cast<uint32_t>(hTile);
    cfgW[S2P_WB_MAX] = static_cast<uint32_t>(wbBatchMax);
    cfgW[S2P_BASE_H] = static_cast<uint32_t>(baseH);
    cfgW[S2P_REM_H] = static_cast<uint32_t>(remH);
    cfgW[S2P_LEAD_INROW] = static_cast<uint32_t>(leadBlks) | (static_cast<uint32_t>(inRowBlocks) << 16);
    cfgW[S2P_TRAIL_RPAD] = static_cast<uint32_t>(trailZeroBlks) | (static_cast<uint32_t>(rightPadElems) << 16);
    cfgW[S2P_ROW_STRIDE] = static_cast<uint32_t>(rowStrideElems);
    cfgW[S2P_OUT_BLKS_EL] = static_cast<uint32_t>(outRowBlocks) | (static_cast<uint32_t>(outRowElems) << 16);
    cfgW[S2P_WOUT_STRIDE] = static_cast<uint32_t>(wOutBlocks) | (static_cast<uint32_t>(outRowBlocks - wOutBlocks) << 16);
    cfgW[S2P_MASK_WORDS] = static_cast<uint32_t>(maskWords);
    cfgW[S2P_X0_OFF] = x0Off;
    cfgW[S2P_X1_OFF] = x1Off;
    cfgW[S2P_XSHIFT_OFF] = xShiftOff;
    cfgW[S2P_XPARITY_OFF] = xParityOff;
    cfgW[S2P_Y0_OFF] = y0Off;
    cfgW[S2P_Y1_OFF] = y1Off;
    cfgW[S2P_ACC_OFF] = accOff;
    cfgW[S2P_MASK_OFF] = maskOff;
    cfgW[S2P_W_OFF] = wOff;
    cfgW[S2P_B_OFF] = bOff;

    __gm__ T* const xGM = reinterpret_cast<__gm__ T*>(xAddr);
    __gm__ T* const wGM = reinterpret_cast<__gm__ T*>(wAddr);
    __gm__ float* const bGM = reinterpret_cast<__gm__ float*>(bAddr);
    __gm__ T* const yGM = reinterpret_cast<__gm__ T*>(yAddr);

    DavSetPadZero<T>();

    int64_t curT = 0;
    int64_t curNc = taskStart / hBlocksPerPlane;
    int32_t curHb = static_cast<int32_t>(taskStart % hBlocksPerPlane);
    int32_t curC = static_cast<int32_t>(curNc % C);
    int32_t curOh = (curHb < remH) ? (curHb * (baseH + 1)) : (remH * (baseH + 1) + (curHb - remH) * baseH);
    int32_t curOhEnd = curOh + ((curHb < remH) ? (baseH + 1) : baseH);

    // 1. Preload first w/b batch immediately!
    int32_t cachedCStart = -1, cachedCEnd = -1;
    {
        const int32_t remPlanes = static_cast<int32_t>((myTasks + hBlocksPerPlane - 1) / hBlocksPerPlane) + 1;
        DavIssueWBAligned<T, HAS_BIAS>(UbPtr<T>(wOff), wGM, UbPtr<float>(bOff), bGM,
            curC, C, wbBatchMax, remPlanes, kHW, cachedCStart, cachedCEnd);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    }
    bool wbWaitPending = true;

    // 2. Zero x0 sentinel blocks first, then immediately launch x0 MTE2 so it overlaps x1 zeroing + 16 masks!
    if (leadBlks > 0) {
        DavDupCount<T>(UbPtr<T>(x0Off), static_cast<T>(0), leadBlks * blkElems);
    }
    DavDupStrided<T>(UbPtr<T>(x0Off + leadBytes) + inRowBlocks * blkElems, static_cast<T>(0), trailZeroBlks * blkElems,
        static_cast<uint8_t>(hInTileMax), static_cast<uint8_t>(rowStrideBlocks));
    DavDupCount<T>(UbPtr<T>(x0Off + leadBytes) + xDataElems, static_cast<T>(0), (tailExtraBlks + 1) * blkElems);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);

    S2TileMeta prevTile;
    prevTile.nc = curNc;
    prevTile.c = curC;
    prevTile.oh0 = curOh;
    prevTile.curH = (curOh + hTile <= curOhEnd) ? hTile : (curOhEnd - curOh);
    {
        const int32_t ihRawMin = prevTile.oh0 * 2 - pad;
        const int32_t ihRawMax = (prevTile.oh0 + prevTile.curH - 1) * 2 + (kH - 1) * dilation - pad;
        prevTile.ihBeg = (ihRawMin > 0) ? ihRawMin : 0;
        const int32_t ihEnd = (ihRawMax + 1 < H) ? (ihRawMax + 1) : H;
        prevTile.curHIn = (ihEnd > prevTile.ihBeg) ? (ihEnd - prevTile.ihBeg) : 0;
    }
    IssueS2In<T>(xGM, prevTile, 0U, x0Off, leadBytes, H, W, inRowBlocks, trailZeroBlks, rightPadElems);
    uint32_t prevSlot = 0U;

    curOh += hTile;
    bool hasNext = true;
    if (curOh >= curOhEnd) {
        ++curT;
        if (curT < myTasks) {
            const int64_t tidx = taskStart + curT;
            curNc = tidx / hBlocksPerPlane;
            curHb = static_cast<int32_t>(tidx % hBlocksPerPlane);
            curC = static_cast<int32_t>(curNc % C);
            curOh = (curHb < remH) ? (curHb * (baseH + 1)) : (remH * (baseH + 1) + (curHb - remH) * baseH);
            curOhEnd = curOh + ((curHb < remH) ? (baseH + 1) : baseH);
        } else {
            hasNext = false;
        }
    }

    // 3. Overlap x1 zeroing + all blkElems GatherMask stride-2 masks WITH w/b + x0 DMA!
    if (leadBlks > 0) {
        DavDupCount<T>(UbPtr<T>(x1Off), static_cast<T>(0), leadBlks * blkElems);
    }
    DavDupStrided<T>(UbPtr<T>(x1Off + leadBytes) + inRowBlocks * blkElems, static_cast<T>(0), trailZeroBlks * blkElems,
        static_cast<uint8_t>(hInTileMax), static_cast<uint8_t>(rowStrideBlocks));
    DavDupCount<T>(UbPtr<T>(x1Off + leadBytes) + xDataElems, static_cast<T>(0), (tailExtraBlks + 1) * blkElems);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);

    __ubuf__ MaskT* const masksInit = UbPtr<MaskT>(maskOff);
    for (int32_t s = 0; s < blkElems; ++s) {
        if constexpr (sizeof(T) == 2) {
            const uint16_t pat = ((s & 1) == 0) ? static_cast<uint16_t>(0x5555U) : static_cast<uint16_t>(0xAAAAU);
            DavDupCount<uint16_t>(masksInit + s * maskWords, pat, maskWords);
        } else {
            const uint32_t pat = ((s & 1) == 0) ? 0x55555555U : 0xAAAAAAAAU;
            DavDupCount<uint32_t>(masksInit + s * maskWords, pat, maskWords);
        }
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    for (int32_t s = 1; s < blkElems; ++s) {
        if constexpr (sizeof(T) == 2) {
            const uint16_t pat = ((s & 1) == 0) ? static_cast<uint16_t>(0x5555U) : static_cast<uint16_t>(0xAAAAU);
            masksInit[s * maskWords] = static_cast<uint16_t>(pat & static_cast<uint16_t>(0xFFFFU << s));
        } else {
            const uint32_t pat = ((s & 1) == 0) ? 0x55555555U : 0xAAAAAAAAU;
            masksInit[s * maskWords] = pat & (0xFFFFFFFFU << s);
        }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);

    __ubuf__ volatile uint32_t* const cfg = UbCfgPtrV();

    // 4. Unified single-call-site pipelined loop (ZERO GM stack spills!)
    while (true) {
        S2TileMeta nextTile;
        const uint32_t nextSlot = prevSlot ^ 1U;
        const bool issuedNext = hasNext;

        if (issuedNext) {
            const int32_t vH = static_cast<int32_t>(cfg[S2P_H]);
            const int32_t vW = static_cast<int32_t>(cfg[S2P_W]);
            const uint32_t khkw = cfg[S2P_KH_KW];
            const int32_t vKH = static_cast<int32_t>(khkw & 0xFFFFU);
            const uint32_t pd = cfg[S2P_PAD_DIL];
            const int32_t vPad = static_cast<int32_t>(pd & 0xFFFFU);
            const int32_t vDil = static_cast<int32_t>(pd >> 16);
            const int32_t vHT = static_cast<int32_t>(cfg[S2P_HTILE]);
            nextTile.nc = curNc;
            nextTile.c = curC;
            nextTile.oh0 = curOh;
            nextTile.curH = (curOh + vHT <= curOhEnd) ? vHT : (curOhEnd - curOh);
            const int32_t ihRawMin = nextTile.oh0 * 2 - vPad;
            const int32_t ihRawMax = (nextTile.oh0 + nextTile.curH - 1) * 2 + (vKH - 1) * vDil - vPad;
            nextTile.ihBeg = (ihRawMin > 0) ? ihRawMin : 0;
            const int32_t ihEnd = (ihRawMax + 1 < vH) ? (ihRawMax + 1) : vH;
            nextTile.curHIn = (ihEnd > nextTile.ihBeg) ? (ihEnd - nextTile.ihBeg) : 0;

            const uint32_t li = cfg[S2P_LEAD_INROW];
            const uint32_t tr = cfg[S2P_TRAIL_RPAD];
            IssueS2In<T>(xGM, nextTile, nextSlot, (nextSlot == 0U) ? cfg[S2P_X0_OFF] : cfg[S2P_X1_OFF],
                (li & 0xFFFFU) * 32U, vH, vW,
                static_cast<int32_t>(li >> 16), static_cast<int32_t>(tr & 0xFFFFU), static_cast<uint8_t>(tr >> 16));

            curOh += vHT;
            if (curOh >= curOhEnd) {
                ++curT;
                if (curT < myTasks) {
                    const int32_t vHB = static_cast<int32_t>(cfg[S2P_HBLOCKS]);
                    const int32_t vC = static_cast<int32_t>(cfg[S2P_C]);
                    const int32_t vBaseH = static_cast<int32_t>(cfg[S2P_BASE_H]);
                    const int32_t vRemH = static_cast<int32_t>(cfg[S2P_REM_H]);
                    const int64_t tidx = taskStart + curT;
                    curNc = tidx / vHB;
                    curHb = static_cast<int32_t>(tidx % vHB);
                    curC = static_cast<int32_t>(curNc % vC);
                    curOh = (curHb < vRemH) ? (curHb * (vBaseH + 1)) : (vRemH * (vBaseH + 1) + (curHb - vRemH) * vBaseH);
                    curOhEnd = curOh + ((curHb < vRemH) ? (vBaseH + 1) : vBaseH);
                } else {
                    hasNext = false;
                }
            }
        }

        if (wbWaitPending) {
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
            wbWaitPending = false;
        }
        if (prevTile.c < cachedCStart || prevTile.c >= cachedCEnd) {
            set_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
            wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
            const int32_t vHB = static_cast<int32_t>(cfg[S2P_HBLOCKS]);
            const int32_t remPlanes = static_cast<int32_t>((myTasks - curT + vHB) / vHB) + 1;
            const uint32_t khkw = cfg[S2P_KH_KW];
            const int32_t vKHW = static_cast<int32_t>(khkw & 0xFFFFU) * static_cast<int32_t>(khkw >> 16);
            DavIssueWBAligned<T, HAS_BIAS>(UbPtr<T>(cfg[S2P_W_OFF]), wGM, UbPtr<float>(cfg[S2P_B_OFF]), bGM,
                prevTile.c, static_cast<int32_t>(cfg[S2P_C]), static_cast<int32_t>(cfg[S2P_WB_MAX]), remPlanes, vKHW,
                cachedCStart, cachedCEnd);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        }

        // Single inline compute & CopyOut site
        {
            const uint32_t outBE = cfg[S2P_OUT_BLKS_EL];
            const int32_t outRowBlks = static_cast<int32_t>(outBE & 0xFFFFU);
            const int32_t outRowEl = static_cast<int32_t>(outBE >> 16);
            const int32_t outElems = prevTile.curH * outRowEl;
            const int32_t cRel = prevTile.c - cachedCStart;
            const event_t ev = (prevSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
            __ubuf__ float* const accBuf = UbPtr<float>(cfg[S2P_ACC_OFF]);

            const uint32_t khkw = cfg[S2P_KH_KW];
            const int32_t vKH = static_cast<int32_t>(khkw & 0xFFFFU);
            const int32_t vKW = static_cast<int32_t>(khkw >> 16);
            const bool foldBias = HAS_BIAS && (sizeof(T) == 2) && (vKH * vKW <= 64);

            wait_flag(PIPE_MTE2, PIPE_V, ev);
            wait_flag(PIPE_MTE3, PIPE_V, ev);

            set_mask_count();
            set_vector_mask(0, static_cast<uint64_t>(outElems));
            int32_t lastMask = outElems;

            if (prevTile.curHIn <= 0) {
                __ubuf__ T* const yBuf = UbPtr<T>((prevSlot == 0U) ? cfg[S2P_Y0_OFF] : cfg[S2P_Y1_OFF]);
                if constexpr (HAS_BIAS) {
                    float curBias = UbPtr<float>(cfg[S2P_B_OFF])[cRel];
                    if constexpr (sizeof(T) == 2) {
                        vector_dup(accBuf, curBias, 1, 1, 1, 8, 0);
                        pipe_barrier(PIPE_V);
                        vconv_f322f16r(yBuf, accBuf, 1, 1, 1, 4, 8);
                    } else {
                        vector_dup(yBuf, curBias, 1, 1, 1, 8, 0);
                    }
                } else {
                    vector_dup(yBuf, static_cast<T>(0), 1, 1, 1, 8, 0);
                }
            } else {
                float initVal = 0.0f;
                if constexpr (HAS_BIAS) {
                    if (foldBias) initVal = UbPtr<float>(cfg[S2P_B_OFF])[cRel];
                }
                vector_dup(accBuf, initVal, 1, 1, 1, 8, 0);
                pipe_barrier(PIPE_V);

                const int32_t vH = static_cast<int32_t>(cfg[S2P_H]);
                const int32_t vW = static_cast<int32_t>(cfg[S2P_W]);
                const int32_t vWOut = static_cast<int32_t>(cfg[S2P_WOUT]);
                const uint32_t pd = cfg[S2P_PAD_DIL];
                const int32_t vPad = static_cast<int32_t>(pd & 0xFFFFU);
                const int32_t vDil = static_cast<int32_t>(pd >> 16);
                const int32_t vLeadBlks = static_cast<int32_t>(cfg[S2P_LEAD_INROW] & 0xFFFFU);
                const int32_t vRowStride = static_cast<int32_t>(cfg[S2P_ROW_STRIDE]);
                const int32_t vMaskWords = static_cast<int32_t>(cfg[S2P_MASK_WORDS]);

                __ubuf__ T* const xSlot = UbPtr<T>((prevSlot == 0U) ? cfg[S2P_X0_OFF] : cfg[S2P_X1_OFF]);
                __ubuf__ T* const xShift = UbPtr<T>(cfg[S2P_XSHIFT_OFF]);
                __ubuf__ T* const xEven = UbPtr<T>(cfg[S2P_XPARITY_OFF]);
                const int32_t nEven = (prevTile.curHIn + 1) >> 1;
                const int32_t nOdd = prevTile.curHIn >> 1;
                __ubuf__ T* const xOdd = xEven + nEven * outRowEl;
                const int32_t planeElems = prevTile.curHIn * vRowStride;
                __ubuf__ T* const wBase = UbPtr<T>(cfg[S2P_W_OFF]) + cRel * vKH * vKW;
                __ubuf__ MaskT* const masks = UbPtr<MaskT>(cfg[S2P_MASK_OFF]);

                if (vKH == 3 && vKW == 3 && vDil == 1 && vPad == 1) {
                    // Unrolled k3s2 fast path (zero inner kh/kw division or branch overhead!)
                    const int32_t beg0 = (prevTile.oh0 == 0) ? 1 : 0;
                    const int32_t cnt0 = (prevTile.curH > beg0) ? ((prevTile.curH - beg0) * outRowEl) : 0;
                    const int32_t r00 = (prevTile.oh0 + beg0) * 2 - 1 - prevTile.ihBeg;
                    const int32_t r01 = prevTile.oh0 * 2 - prevTile.ihBeg;
                    int32_t end2 = (vH - 2 < 0) ? 0 : (((vH - 2 - prevTile.oh0 * 2) >= 0) ? (((vH - 2 - prevTile.oh0 * 2) >> 1) + 1) : 0);
                    if (end2 > prevTile.curH) end2 = prevTile.curH;
                    const int32_t cnt2 = (end2 > 0) ? (end2 * outRowEl) : 0;
                    const int32_t r02 = prevTile.oh0 * 2 + 1 - prevTile.ihBeg;

                    __ubuf__ T* const s0 = (((r00 & 1) == 0) ? xEven : xOdd) + (r00 >> 1) * outRowEl;
                    __ubuf__ T* const s1 = (((r01 & 1) == 0) ? xEven : xOdd) + (r01 >> 1) * outRowEl;
                    __ubuf__ T* const s2 = (((r02 & 1) == 0) ? xEven : xOdd) + (r02 >> 1) * outRowEl;

                    #pragma clang loop unroll(disable)
                    for (int32_t kw = 0; kw < 3; ++kw) {
                        const int32_t delta = kw - 1;
                        if (delta + (vWOut - 1) * 2 < 0 || delta >= vW) continue;
                        const int32_t startElem = blkElems + delta; // leadBlks == 1 for pad == 1
                        const int32_t alignedStart = (startElem / blkElems) * blkElems;
                        const int32_t subShift = startElem - alignedStart;

                        DavGatherMask<T>(xShift, xSlot + alignedStart, masks + subShift * vMaskWords,
                            static_cast<uint32_t>(planeElems + subShift));
                        pipe_barrier(PIPE_V);
                        lastMask = -1;

                        if (nEven == 1) {
                            DavUbToUb<T>(xEven, xShift, 1U, static_cast<uint16_t>(outRowBlks), 0U, 0U);
                        } else {
                            DavUbToUb<T>(xEven, xShift, static_cast<uint16_t>(nEven), static_cast<uint16_t>(outRowBlks), static_cast<uint16_t>(outRowBlks), 0U);
                        }
                        if (nOdd == 1) {
                            DavUbToUb<T>(xOdd, xShift + outRowEl, 1U, static_cast<uint16_t>(outRowBlks), 0U, 0U);
                        } else if (nOdd > 1) {
                            DavUbToUb<T>(xOdd, xShift + outRowEl, static_cast<uint16_t>(nOdd), static_cast<uint16_t>(outRowBlks), static_cast<uint16_t>(outRowBlks), 0U);
                        }
                        pipe_barrier(PIPE_V);

                        set_vector_mask(0, static_cast<uint64_t>(outElems));
                        lastMask = outElems;
                        DavAxpyMasked<T>(accBuf, s1, wBase[3 + kw]);
                        pipe_barrier(PIPE_V);
                        if (cnt0 > 0) {
                            if (cnt0 != lastMask) { set_vector_mask(0, static_cast<uint64_t>(cnt0)); lastMask = cnt0; }
                            DavAxpyMasked<T>(accBuf + beg0 * outRowEl, s0, wBase[kw]);
                            pipe_barrier(PIPE_V);
                        }
                        if (cnt2 > 0) {
                            if (cnt2 != lastMask) { set_vector_mask(0, static_cast<uint64_t>(cnt2)); lastMask = cnt2; }
                            DavAxpyMasked<T>(accBuf, s2, wBase[6 + kw]);
                            pipe_barrier(PIPE_V);
                        }
                    }
                } else {
                    #pragma clang loop unroll(disable)
                    for (int32_t kw = 0; kw < vKW; ++kw) {
                        const int32_t delta = kw * vDil - vPad;
                        if (delta + (vWOut - 1) * 2 < 0 || delta >= vW) continue;

                        const int32_t startElem = vLeadBlks * blkElems + delta;
                        const int32_t alignedStart = (startElem / blkElems) * blkElems;
                        const int32_t subShift = startElem - alignedStart;

                        DavGatherMask<T>(xShift, xSlot + alignedStart, masks + subShift * vMaskWords,
                            static_cast<uint32_t>(planeElems + subShift));
                        pipe_barrier(PIPE_V);
                        lastMask = -1;

                        if (nEven == 1) {
                            DavUbToUb<T>(xEven, xShift, 1U, static_cast<uint16_t>(outRowBlks), 0U, 0U);
                        } else {
                            DavUbToUb<T>(xEven, xShift, static_cast<uint16_t>(nEven), static_cast<uint16_t>(outRowBlks), static_cast<uint16_t>(outRowBlks), 0U);
                        }
                        if (nOdd == 1) {
                            DavUbToUb<T>(xOdd, xShift + outRowEl, 1U, static_cast<uint16_t>(outRowBlks), 0U, 0U);
                        } else if (nOdd > 1) {
                            DavUbToUb<T>(xOdd, xShift + outRowEl, static_cast<uint16_t>(nOdd), static_cast<uint16_t>(outRowBlks), static_cast<uint16_t>(outRowBlks), 0U);
                        }
                        pipe_barrier(PIPE_V);

                        #pragma clang loop unroll(disable)
                        for (int32_t kh = 0; kh < vKH; ++kh) {
                            const int32_t base = prevTile.oh0 * 2 + kh * vDil - vPad;
                            const int32_t ohBeg = (base >= 0) ? 0 : ((-base + 1) >> 1);
                            int32_t ohEnd = (vH - 1 - base < 0) ? 0 : (((vH - 1 - base) >> 1) + 1);
                            if (ohEnd > prevTile.curH) ohEnd = prevTile.curH;
                            if (ohBeg >= ohEnd) continue;

                            const int32_t r0 = base + ohBeg * 2 - prevTile.ihBeg;
                            const int32_t cnt = (ohEnd - ohBeg) * outRowEl;
                            if (cnt != lastMask) {
                                set_vector_mask(0, static_cast<uint64_t>(cnt));
                                lastMask = cnt;
                            }
                            const T wVal = wBase[kh * vKW + kw];
                            __ubuf__ T* const srcBase = ((r0 & 1) == 0) ? xEven : xOdd;
                            DavAxpyMasked<T>(accBuf + ohBeg * outRowEl, srcBase + (r0 >> 1) * outRowEl, wVal);
                            pipe_barrier(PIPE_V);
                        }
                    }
                }

                __ubuf__ T* const yBuf = UbPtr<T>((prevSlot == 0U) ? cfg[S2P_Y0_OFF] : cfg[S2P_Y1_OFF]);
                if (outElems != lastMask) set_vector_mask(0, static_cast<uint64_t>(outElems));
                if constexpr (sizeof(T) == 2) {
                    if constexpr (HAS_BIAS) {
                        if (!foldBias) {
                            float curBias = UbPtr<float>(cfg[S2P_B_OFF])[cRel];
                            vadds(accBuf, accBuf, curBias, 1, 1, 1, 8, 8);
                            pipe_barrier(PIPE_V);
                        }
                    }
                    vconv_f322f16r(yBuf, accBuf, 1, 1, 1, 4, 8);
                } else {
                    if constexpr (HAS_BIAS) {
                        float curBias = UbPtr<float>(cfg[S2P_B_OFF])[cRel];
                        vadds(yBuf, accBuf, curBias, 1, 1, 1, 8, 8);
                    } else {
                        DavUbToUb<T>(yBuf, accBuf, 1U, static_cast<uint16_t>((outElems * 4) >> 5), 0U, 0U);
                    }
                }
            }

            set_flag(PIPE_V, PIPE_MTE2, ev);
            set_flag(PIPE_V, PIPE_MTE3, ev);

            wait_flag(PIPE_V, PIPE_MTE3, ev);
            __ubuf__ T* const yBufOut = UbPtr<T>((prevSlot == 0U) ? cfg[S2P_Y0_OFF] : cfg[S2P_Y1_OFF]);
            const int32_t vHOut = static_cast<int32_t>(cfg[S2P_HOUT]);
            const int32_t vWOut = static_cast<int32_t>(cfg[S2P_WOUT]);
            const uint32_t ws = cfg[S2P_WOUT_STRIDE];
            const uint16_t wOutBlks = static_cast<uint16_t>(ws & 0xFFFFU);
            const uint16_t ubOutSrcStr = static_cast<uint16_t>(ws >> 16);
            const int64_t gmOutOff = (prevTile.nc * vHOut + prevTile.oh0) * vWOut;
            if ((((vWOut * elemBytes) & 31) == 0) && (((gmOutOff * elemBytes) & 31) == 0)) {
                DavUbToGm<T>(yGM + gmOutOff, yBufOut, static_cast<uint16_t>(prevTile.curH), wOutBlks, ubOutSrcStr, 0U);
            } else {
                DavUbToGmPad<T>(yGM + gmOutOff, yBufOut, static_cast<uint16_t>(prevTile.curH), static_cast<uint32_t>(vWOut * elemBytes), ubOutSrcStr, 0U);
            }
            set_flag(PIPE_MTE3, PIPE_V, ev);
        }

        if (!issuedNext) break;
        prevTile = nextTile;
        prevSlot = nextSlot;
    }

    set_mask_norm();
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
}

// =============================================================================
// algoMode 17: RunS2Contig (kH==3, kW==3, stride==2, dilation==1, pad==1, W%16==0, W_out==W/2)
//   - 1D contiguous copy_gm_to_ubuf (ZERO 2D strided MTE2, ZERO trailZeroBlks!)
//   - 1D contiguous copy_ubuf_to_gm (ZERO 2D strided MTE3!)
//   - ZERO DavUbToUb even/odd deinterleave & ZERO xParity buffer (strided dstRep>=8 vaxpy!)
//   - Only 2.5x vreducev2 (kw=1 even cols, kw=2 odd cols, kw=0 half-size shift of kw=2!)
//   - ZERO accBuf on FP32 (accumulates directly in y0/y1!) + FP16 bias folded into accBuf!
// =============================================================================
template <typename T>
__aicore__ inline void IssueS2ContigIn(
    __gm__ T* xGM, const S2TileMeta& m, uint32_t slot, uint32_t xSlotOff, int32_t H, int32_t W)
{
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
    const event_t ev = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
    wait_flag(PIPE_V, PIPE_MTE2, ev);
    if (m.curHIn > 0) {
        const int64_t gmOff = (m.nc * H + m.ihBeg) * W;
        const uint32_t nBytes = static_cast<uint32_t>(m.curHIn * W * elemBytes);
        __ubuf__ T* const dstX = UbPtr<T>(xSlotOff);
        __gm__ T* const srcX = xGM + gmOff;
        if (((nBytes & 31U) == 0U) && ((reinterpret_cast<uintptr_t>(srcX) & 31U) == 0U)) {
            DavGmToUb<T>(dstX, srcX, 1U, static_cast<uint16_t>(nBytes >> 5), 0U, 0U);
        } else {
            DavGmToUbPad<T>(dstX, srcX, 1U, nBytes, 0, 0, 0U, 0U);
        }
    }
    set_flag(PIPE_MTE2, PIPE_V, ev);
}

template <typename T>
__aicore__ inline void DavReducePattern(__ubuf__ T* dst, __ubuf__ T* src0, uint32_t srcCount, uint8_t patternMode)
{
    set_mask_count();
    set_vector_mask(0, static_cast<uint64_t>(srcCount));
    if constexpr (sizeof(T) == 2) {
        __ubuf__ uint16_t* const s = reinterpret_cast<__ubuf__ uint16_t*>(src0);
        vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(dst), s, s, 1, 1, patternMode, 8, 0);
    } else {
        __ubuf__ uint32_t* const s = reinterpret_cast<__ubuf__ uint32_t*>(src0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(dst), s, s, 1, 1, patternMode, 8, 0);
    }
}

enum S2ContigCfgIdx : uint32_t {
    S2C_C = 0,
    S2C_H = 1,
    S2C_W = 2,
    S2C_HOUT = 3,
    S2C_WOUT = 4,
    S2C_WOUTPAD = 5,
    S2C_HBLOCKS = 6,
    S2C_HTILE = 7,
    S2C_WB_MAX = 8,
    S2C_BASE_H = 9,
    S2C_REM_H = 10,
    S2C_X0_OFF = 11,
    S2C_X1_OFF = 12,
    S2C_XSHIFT_OFF = 13,
    S2C_XEVEN_OFF = 14,
    S2C_XODD_OFF = 15,
    S2C_XODDTMP_OFF = 16,
    S2C_Y0_OFF = 17,
    S2C_Y1_OFF = 18,
    S2C_ACC_OFF = 19,
    S2C_MASKSHIFTR_OFF = 20,
    S2C_MASKSHIFTL_OFF = 21,
    S2C_MASKSKIP8_OFF = 22,
    S2C_ANDMASK_OFF = 23,
    S2C_ANDMASKR_OFF = 24,
    S2C_W_OFF = 25,
    S2C_B_OFF = 26,
    S2C_PACK_FLAGS = 27,  // bit0: oddHalfRow, bits[1..8]: kH, bits[9..16]: kW, bits[17..21]: pad
    S2C_MASK_WORDS = 28,
    S2C_BATCH_MAX = 29,
    S2C_MASKPACK_OFF = 30,
    S2C_MASKPACK_BYTES = 31
};

enum S2U64Slot : uint32_t {
    S2U64_X = 0,
    S2U64_W = 1,
    S2U64_B = 2,
    S2U64_Y = 3,
    S2U64_TASK_START = 4,
    S2U64_MY_TASKS = 5,
    S2U64_CUR_T = 6,
    S2U64_CUR_NC = 7,
    S2U64_PREV_NC = 8,
    S2U64_NEXT_NC = 9
};

enum S2DynSlot : uint32_t {
    S2D_CUR_HB = 0,
    S2D_CUR_C = 1,
    S2D_CUR_OH = 2,
    S2D_CUR_OHEND = 3,
    S2D_CACHED_CS = 4,
    S2D_CACHED_CE = 5,
    S2D_WB_PEND = 6,
    S2D_HAS_NEXT = 7,
    S2D_PREV_SLOT = 8,
    S2D_PREV_B = 9,
    S2D_PREV_C = 10,
    S2D_PREV_OH0 = 11,
    S2D_PREV_CURH = 12,
    S2D_PREV_IHBEG = 13,
    S2D_PREV_CURHIN = 14,
    S2D_NEXT_B = 15,
    S2D_NEXT_C = 16,
    S2D_NEXT_OH0 = 17,
    S2D_NEXT_CURH = 18,
    S2D_NEXT_IHBEG = 19,
    S2D_NEXT_CURHIN = 20,
    S2D_T_R00 = 21,
    S2D_T_R01 = 22,
    S2D_T_R02 = 23,
    S2D_T_BEG0 = 24,
    S2D_T_CNT0 = 25,
    S2D_T_CNT2 = 26,
    S2D_T_PLOUT = 27,
    S2D_T_CREL = 28,
    S2D_T_PLH = 29,
    S2D_T_FOLDBIAS = 30,
    S2D_LAST_HIN = 31
};

__aicore__ inline __ubuf__ volatile uint64_t* S2U64PtrV()
{
    return reinterpret_cast<__ubuf__ volatile uint64_t*>(static_cast<uintptr_t>(0U));
}

__aicore__ inline __ubuf__ volatile int32_t* S2DynPtrV()
{
    return reinterpret_cast<__ubuf__ volatile int32_t*>(static_cast<uintptr_t>(128U));
}

__aicore__ inline uint32_t S2AlignUbPhase512(uint32_t off, uint32_t wantMod512)
{
    const uint32_t curMod = (UB_ARENA_BASE + off) & 511U;
    const uint32_t delta = (wantMod512 - curMod) & 511U;
    return off + delta;
}

// Ultra-lean 2-branch 8-rows-per-repeat VAND border zeroing for S2_CONTIG (W_out <= 512 -> rowBlks <= 64!).
// Eliminates ~1,500 B/call-site bloat from 4-branch DavApplyVandBorder32B while keeping 1-cycle/rep speed.
// Leaves vector unit in mask-count mode.
template <typename T>
__aicore__ inline void S2ApplyVandBorder32B(
    __ubuf__ T* buf, int32_t totalRows, int32_t W,
    __ubuf__ uint16_t* mask32B, bool isRight)
{
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
    const int32_t rowBytes = W * elemBytes;
    const int32_t rowBlks = rowBytes >> 5;
    const int32_t rowU16 = rowBytes >> 1;
    __ubuf__ uint16_t* const uBuf = reinterpret_cast<__ubuf__ uint16_t*>(buf);
    __ubuf__ uint16_t* const base = isRight ? (uBuf + (rowU16 - 16)) : uBuf;

    set_mask_norm();
    if (rowBlks <= 31) {
        const uint8_t blkStr = static_cast<uint8_t>(rowBlks);
        const uint8_t repStr = static_cast<uint8_t>(rowBlks << 3);
        const int32_t n8 = totalRows >> 3;
        const int32_t rem = totalRows & 7;
        if (n8 > 0) {
            set_vector_mask(~0ULL, ~0ULL);
            int32_t q = 0;
            #pragma clang loop unroll(disable)
            while (q < n8) {
                const int32_t left = n8 - q;
                const uint8_t rep = (left > 255) ? static_cast<uint8_t>(255) : static_cast<uint8_t>(left);
                __ubuf__ uint16_t* const p = base + (q << 3) * rowU16;
                vand(p, p, mask32B, rep, blkStr, blkStr, 0, repStr, repStr, 0);
                q += static_cast<int32_t>(rep);
            }
        }
        if (rem > 0) {
            const uint64_t lo = (rem < 4) ? ((1ULL << static_cast<uint32_t>(rem << 4)) - 1ULL) : ~0ULL;
            const uint64_t hi = (rem > 4) ? ((1ULL << static_cast<uint32_t>((rem - 4) << 4)) - 1ULL) : 0ULL;
            set_vector_mask(hi, lo);
            __ubuf__ uint16_t* const p = base + (n8 << 3) * rowU16;
            vand(p, p, mask32B, 1, blkStr, blkStr, 0, repStr, repStr, 0);
        }
    } else {
        // rowBlks in [32, 64] -> >= 8 already, 1 row/rep zero stall!
        set_vector_mask(0ULL, 0xFFFFULL);
        const uint8_t repStr = static_cast<uint8_t>(rowBlks);
        int32_t r = 0;
        #pragma clang loop unroll(disable)
        while (r < totalRows) {
            const int32_t left = totalRows - r;
            const uint8_t rep = (left > 255) ? static_cast<uint8_t>(255) : static_cast<uint8_t>(left);
            __ubuf__ uint16_t* const p = base + r * rowU16;
            vand(p, p, mask32B, rep, 1, 1, 0, repStr, repStr, 0);
            r += static_cast<int32_t>(rep);
        }
    }
    set_mask_count();
}

// 1-instruction vector_dup mask init for oddHalfRow 1D yPack (0x00FF on last block of every row!)
__aicore__ inline void S2InitOddHalfPackMask(
    __ubuf__ uint16_t* maskPack, uint32_t maskPackBytes, int32_t hTile, int32_t wOutPad)
{
    const int32_t rowBlks = wOutPad >> 4;
    const uint8_t reps = static_cast<uint8_t>(maskPackBytes >> 8);
    if (rowBlks == 1) {
        DavDupCount<uint16_t>(maskPack, static_cast<uint16_t>(0x00FFU), static_cast<int32_t>(maskPackBytes >> 1));
    } else {
        DavDupCount<uint16_t>(maskPack, static_cast<uint16_t>(0xFFFFU), static_cast<int32_t>(maskPackBytes >> 1));
        if (rowBlks == 4) {
            pipe_barrier(PIPE_V);
            set_mask_norm();
            set_vector_mask(0x8888888888888888ULL, 0x8888888888888888ULL);
            vector_dup(maskPack, static_cast<uint16_t>(0x00FFU), reps, 1, 1, 8, 0);
            set_mask_count();
        } else if (rowBlks == 2) {
            pipe_barrier(PIPE_V);
            set_mask_norm();
            set_vector_mask(0xAAAAAAAAAAAAAAAAULL, 0xAAAAAAAAAAAAAAAAULL);
            vector_dup(maskPack, static_cast<uint16_t>(0x00FFU), reps, 1, 1, 8, 0);
            set_mask_count();
        } else {
            set_flag(PIPE_V, PIPE_S, EVENT_ID3);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
            #pragma clang loop unroll(disable)
            for (int32_t r = 0; r < hTile; ++r) {
                maskPack[r * rowBlks + rowBlks - 1] = static_cast<uint16_t>(0x00FFU);
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID3);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
        }
    }
    pipe_barrier(PIPE_V);
}

template <typename T>
__aicore__ inline void S2SplitEvenOddRowsPad(
    __ubuf__ T* xEven, __ubuf__ T* xOdd, __ubuf__ T* xShift,
    __ubuf__ T* xOddTmp, __ubuf__ void* m8Ptr,
    int32_t curHIn, int32_t W_out, int32_t wOutPad, bool oddHalfRow)
{
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
    const int32_t nEven = (curHIn + 1) >> 1;
    const int32_t nOdd = curHIn >> 1;
    const uint16_t rowBlks = static_cast<uint16_t>((wOutPad * elemBytes) >> 5);
    if (!oddHalfRow) {
        DavUbToUb<T>(xEven, xShift, static_cast<uint16_t>(nEven), rowBlks, (nEven > 1) ? rowBlks : 0U, 0U);
        if (nOdd > 0) {
            DavUbToUb<T>(xOdd, xShift + W_out, static_cast<uint16_t>(nOdd), rowBlks, (nOdd > 1) ? rowBlks : 0U, 0U);
        }
        pipe_barrier(PIPE_V);
    } else {
        const uint16_t srcGap = static_cast<uint16_t>(rowBlks - 1U);
        DavUbToUb<T>(xEven, xShift, static_cast<uint16_t>(nEven), rowBlks, (nEven > 1) ? srcGap : 0U, 0U);
        if (nOdd > 0) {
            DavUbToUb<T>(xOddTmp, xShift + (W_out - 8), static_cast<uint16_t>(nOdd), rowBlks, (nOdd > 1) ? srcGap : 0U, 0U);
            pipe_barrier(PIPE_V);
            DavGatherMask<T>(xOdd, xOddTmp, m8Ptr, static_cast<uint32_t>(nOdd * wOutPad + 8));
        }
        pipe_barrier(PIPE_V);
    }
}

// 1D contiguous GM->UB raw loader (avoids dav-c220 2x slower 2D strided copy_gm_to_ubuf!)
template <typename T>
__aicore__ inline void S2IssueContigEvenOddRaw(
    __gm__ T* xGM, int64_t nc, int32_t ihBeg, int32_t curHIn,
    uint32_t slot, uint32_t xOff, int32_t H, int32_t W, bool /*unused*/)
{
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
    const event_t ev = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
    wait_flag(PIPE_V, PIPE_MTE2, ev);
    if (curHIn > 0) {
        const uint32_t bytes = static_cast<uint32_t>(curHIn * W * elemBytes);
        __gm__ T* const xSrc = xGM + (nc * H + ihBeg) * W;
        __ubuf__ T* const xDst = UbPtr<T>(xOff);
        if (((reinterpret_cast<uintptr_t>(xSrc) & 31U) == 0U) && ((bytes & 31U) == 0U)) {
            DavGmToUb<T>(xDst, xSrc, 1U, static_cast<uint16_t>(bytes >> 5), 0U, 0U);
        } else {
            DavGmToUbPad<T>(xDst, xSrc, 1U, bytes, 0, 0, 0U, 0U);
        }
    }
    set_flag(PIPE_MTE2, PIPE_V, ev);
}

// =============================================================================
// S2_CONTIG_K3 v4.0 (algoMode = 17, FP32-Working-Buffer ZERO-oddHalfRow + 1.00 c/rep FP32 VAXPY!):
//   - W%16==0 && W_out==W/2 -> W_out%8==0 -> ALWAYS 32B-aligned in FP32!
//   - ZERO oddHalfRow / wOutPad / xOddSlot / xOddTmp / maskSkip8 / maskPack / yPack!
//   - On FP16: vreducev2 -> xEO (provably <= nEven*W_out*4B!) -> vconv_f162f32 -> xShift -> 1.0 c/rep FP32 VAXPY!
//   - Safe 2-Half Zero-BAR (planeOutElems >= 2048 && (planeOutElems & 15) == 0 -> hA >= 1024, 32B-aligned)!
// =============================================================================
template <typename T, bool HAS_BIAS>
__aicore__ inline void RunS2ContigK3Entry(
    GM_ADDR xAddr, GM_ADDR wAddr, GM_ADDR bAddr, GM_ADDR yAddr, GM_ADDR tilingAddr)
{
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));

    {
        const __gm__ DepthwiseConv2DTilingData* const td =
            reinterpret_cast<const __gm__ DepthwiseConv2DTilingData*>(tilingAddr);
        if (td->N == 0U || td->C == 0U || td->H == 0U || td->W == 0U) return;
        const int64_t blockIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
        if (blockIdx >= static_cast<int64_t>(td->usedCores)) return;
        const int64_t baseTasks = static_cast<int64_t>(td->tasksPerCore);
        const int64_t formerNum = static_cast<int64_t>(td->formerCores);
        const int64_t myTasks = (blockIdx < formerNum) ? (baseTasks + 1) : baseTasks;
        if (myTasks <= 0) return;
        const int64_t taskStart = (blockIdx < formerNum)
            ? (blockIdx * (baseTasks + 1))
            : (formerNum * (baseTasks + 1) + (blockIdx - formerNum) * baseTasks);

        set_atomic_none();
        set_mask_norm();
        set_mov_pad_val(0);

        const int32_t C = td->C;
        const int32_t H = td->H;
        const int32_t W = td->W;
        const int32_t H_out = td->HOut;
        const int32_t W_out = td->WOut;
        const int32_t hBlocksPerPlane = td->hSplits;
        const int32_t hTile = td->hOutTile;
        const int32_t hInTileMax = td->guardCols;
        const int32_t wbBatchMax = td->guardTail;
        const int32_t batchMax = (td->cTile > 1U) ? static_cast<int32_t>(td->cTile) : 1;

        const uint32_t xSlotBytes = static_cast<uint32_t>(hInTileMax * W * elemBytes);
        const uint32_t maxEvenRows = static_cast<uint32_t>((hInTileMax + 1) >> 1);
        const uint32_t maxOddRows = static_cast<uint32_t>(hInTileMax >> 1);
        const uint32_t gRowBytesF = static_cast<uint32_t>(W_out) * 4U;
        const uint32_t maxEvenBytesF = maxEvenRows * gRowBytesF;
        const uint32_t maxOddBytesF = maxOddRows * gRowBytesF;
        const uint32_t xShiftElems = static_cast<uint32_t>(hInTileMax * W_out);
        const uint32_t xParityPackBytes = 32U + gRowBytesF + maxEvenBytesF + gRowBytesF + 512U + maxOddBytesF + gRowBytesF + 32U;
        const uint32_t xShiftBytes = ((32U + xShiftElems * 4U + 64U) > xParityPackBytes)
            ? (32U + xShiftElems * 4U + 64U) : xParityPackBytes;
        const uint32_t ySlotElems = static_cast<uint32_t>(hTile * W_out);
        const uint32_t ySlotBytes = ySlotElems * static_cast<uint32_t>(elemBytes);
        const uint32_t accBytes = (sizeof(T) == 2) ? (ySlotElems * 4U) : 0U;
        const uint32_t maskSpanElems = (maxEvenRows + 1U + maxOddRows) * static_cast<uint32_t>(W_out) + 128U;
        const uint32_t maskShiftBytes = ((maskSpanElems + 8U + 255U) >> 8) << 5;
        const uint32_t wBytes = static_cast<uint32_t>(((wbBatchMax * 9 * elemBytes + 31) >> 5) << 5);

        const uint32_t x0Off = S2AlignUbPhase512(0U, 0U);
        const uint32_t x1Off = S2AlignUbPhase512(x0Off + xSlotBytes, 0U);
        const uint32_t xShiftOff = S2AlignUbPhase512(x1Off + xSlotBytes, (256U - ((32U + gRowBytesF) & 511U)) & 511U);
        const uint32_t xEvenSlotOff = S2AlignUbPhase512(xShiftOff + xShiftBytes, (256U - ((32U + gRowBytesF) & 511U)) & 511U);
        const uint32_t y0Off = (sizeof(T) == 4) ? S2AlignUbPhase512(xEvenSlotOff + xParityPackBytes, 0U) : (xEvenSlotOff + xParityPackBytes);
        const uint32_t y1Off = (sizeof(T) == 4) ? S2AlignUbPhase512(y0Off + ySlotBytes, 0U) : (y0Off + ySlotBytes);
        const uint32_t accOff = (sizeof(T) == 2) ? S2AlignUbPhase512(y1Off + ySlotBytes, 0U) : (y1Off + ySlotBytes);
        const uint32_t maskShiftROff = accOff + accBytes;
        const uint32_t andMaskOff = maskShiftROff + maskShiftBytes;
        const uint32_t wOff = andMaskOff + 32U;
        const uint32_t bOff = wOff + wBytes;

        __ubuf__ volatile uint64_t* const s64 = S2U64PtrV();
        s64[S2U64_X] = reinterpret_cast<uint64_t>(xAddr);
        s64[S2U64_W] = reinterpret_cast<uint64_t>(wAddr);
        s64[S2U64_B] = reinterpret_cast<uint64_t>(bAddr);
        s64[S2U64_Y] = reinterpret_cast<uint64_t>(yAddr);
        s64[S2U64_TASK_START] = static_cast<uint64_t>(taskStart);
        s64[S2U64_MY_TASKS] = static_cast<uint64_t>(myTasks);
        s64[S2U64_CUR_T] = 0ULL;

        const int64_t curNc = taskStart / hBlocksPerPlane;
        const int32_t curHb = static_cast<int32_t>(taskStart % hBlocksPerPlane);
        const int32_t curC = static_cast<int32_t>(curNc % C);
        const int32_t baseH = H_out / hBlocksPerPlane;
        const int32_t remH = H_out % hBlocksPerPlane;
        const int32_t curOh = (curHb < remH) ? (curHb * (baseH + 1)) : (remH * (baseH + 1) + (curHb - remH) * baseH);
        const int32_t curOhEnd = curOh + ((curHb < remH) ? (baseH + 1) : baseH);
        s64[S2U64_CUR_NC] = static_cast<uint64_t>(curNc);

        __ubuf__ volatile int32_t* const st = S2DynPtrV();
        st[S2D_CUR_HB] = curHb;
        st[S2D_CUR_C] = curC;
        st[S2D_CUR_OH] = curOh;
        st[S2D_CUR_OHEND] = curOhEnd;
        st[S2D_CACHED_CS] = -1;
        st[S2D_CACHED_CE] = -1;
        st[S2D_WB_PEND] = 1;
        st[S2D_HAS_NEXT] = 1;
        st[S2D_PREV_SLOT] = 0;
        st[S2D_PREV_B] = 0;
        st[S2D_LAST_HIN] = -1;

        __ubuf__ uint32_t* const cfgW = UbCfgPtr();
        cfgW[S2C_C] = static_cast<uint32_t>(C);
        cfgW[S2C_H] = static_cast<uint32_t>(H);
        cfgW[S2C_W] = static_cast<uint32_t>(W);
        cfgW[S2C_HOUT] = static_cast<uint32_t>(H_out);
        cfgW[S2C_WOUT] = static_cast<uint32_t>(W_out);
        cfgW[S2C_HBLOCKS] = static_cast<uint32_t>(hBlocksPerPlane);
        cfgW[S2C_HTILE] = static_cast<uint32_t>(hTile);
        cfgW[S2C_WB_MAX] = static_cast<uint32_t>(wbBatchMax);
        cfgW[S2C_BASE_H] = static_cast<uint32_t>(baseH);
        cfgW[S2C_REM_H] = static_cast<uint32_t>(remH);
        cfgW[S2C_X0_OFF] = x0Off;
        cfgW[S2C_X1_OFF] = x1Off;
        cfgW[S2C_XSHIFT_OFF] = xShiftOff;
        cfgW[S2C_XEVEN_OFF] = xEvenSlotOff;
        cfgW[S2C_Y0_OFF] = y0Off;
        cfgW[S2C_Y1_OFF] = y1Off;
        cfgW[S2C_ACC_OFF] = accOff;
        cfgW[S2C_MASKSHIFTR_OFF] = maskShiftROff;
        cfgW[S2C_ANDMASK_OFF] = andMaskOff;
        cfgW[S2C_W_OFF] = wOff;
        cfgW[S2C_B_OFF] = bOff;
        cfgW[S2C_MASK_WORDS] = maskShiftBytes >> 2;
        cfgW[S2C_BATCH_MAX] = static_cast<uint32_t>(batchMax);
    }

    __ubuf__ volatile uint32_t* const cfg = UbCfgPtrV();
    __ubuf__ volatile uint64_t* const s64 = S2U64PtrV();
    __ubuf__ volatile int32_t* const st = S2DynPtrV();

    {
        const int32_t vHB = static_cast<int32_t>(cfg[S2C_HBLOCKS]);
        const int32_t remPlanes = static_cast<int32_t>((static_cast<int64_t>(s64[S2U64_MY_TASKS]) + vHB - 1) / vHB) + 1;
        int32_t cs = -1, ce = -1;
        DavIssueWBAligned<T, HAS_BIAS>(UbPtr<T>(cfg[S2C_W_OFF]),
            reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(s64[S2U64_W])),
            UbPtr<float>(cfg[S2C_B_OFF]),
            reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(s64[S2U64_B])),
            st[S2D_CUR_C], static_cast<int32_t>(cfg[S2C_C]), static_cast<int32_t>(cfg[S2C_WB_MAX]), remPlanes, 9, cs, ce);
        st[S2D_CACHED_CS] = cs;
        st[S2D_CACHED_CE] = ce;
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    }

    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);

    while (true) {
        const bool havePrev = (st[S2D_PREV_B] != 0);
        const bool issuedNext = (st[S2D_HAS_NEXT] != 0);
        if (issuedNext) {
            const uint32_t nextSlot = havePrev ? (static_cast<uint32_t>(st[S2D_PREV_SLOT]) ^ 1U) : 0U;
            const int32_t vH = static_cast<int32_t>(cfg[S2C_H]);
            const int32_t vW = static_cast<int32_t>(cfg[S2C_W]);
            const int32_t vBMax = static_cast<int32_t>(cfg[S2C_BATCH_MAX]);
            const int64_t nc = static_cast<int64_t>(s64[S2U64_CUR_NC]);
            const int32_t c0 = st[S2D_CUR_C];
            const uint32_t xSlotOff = (nextSlot == 0U) ? cfg[S2C_X0_OFF] : cfg[S2C_X1_OFF];
            if (vBMax > 1) {
                const int32_t vC = static_cast<int32_t>(cfg[S2C_C]);
                const int64_t curT = static_cast<int64_t>(s64[S2U64_CUR_T]);
                const int64_t remT = static_cast<int64_t>(s64[S2U64_MY_TASKS]) - curT;
                int32_t curB = vBMax;
                if (static_cast<int64_t>(curB) > remT) curB = static_cast<int32_t>(remT);
                if (curB > vC - c0) curB = vC - c0;
                const int32_t vHOut = static_cast<int32_t>(cfg[S2C_HOUT]);
                s64[S2U64_NEXT_NC] = static_cast<uint64_t>(nc);
                st[S2D_NEXT_B] = curB;
                st[S2D_NEXT_C] = c0;
                st[S2D_NEXT_OH0] = 0;
                st[S2D_NEXT_CURH] = curB * vHOut;
                st[S2D_NEXT_IHBEG] = 0;
                st[S2D_NEXT_CURHIN] = curB * vH;
                S2IssueContigEvenOddRaw<T>(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(s64[S2U64_X])),
                    nc, 0, curB * vH, nextSlot, xSlotOff, vH, vW, true);
                const int64_t nT = curT + curB;
                s64[S2U64_CUR_T] = static_cast<uint64_t>(nT);
                if (nT < static_cast<int64_t>(s64[S2U64_MY_TASKS])) {
                    const int64_t nNc = nc + curB;
                    s64[S2U64_CUR_NC] = static_cast<uint64_t>(nNc);
                    st[S2D_CUR_C] = static_cast<int32_t>(nNc % vC);
                } else {
                    st[S2D_HAS_NEXT] = 0;
                }
            } else {
                const int32_t vHT = static_cast<int32_t>(cfg[S2C_HTILE]);
                const int32_t oh0 = st[S2D_CUR_OH];
                const int32_t ohEnd = st[S2D_CUR_OHEND];
                const int32_t curH = (oh0 + vHT <= ohEnd) ? vHT : (ohEnd - oh0);
                const int32_t ihBeg = (oh0 * 2 > 0) ? (oh0 * 2 - 1) : 0;
                const int32_t ihRawEnd = (oh0 + curH - 1) * 2 + 2;
                const int32_t ihEnd = (ihRawEnd < vH) ? ihRawEnd : vH;
                const int32_t curHIn = ihEnd - ihBeg;

                s64[S2U64_NEXT_NC] = static_cast<uint64_t>(nc);
                st[S2D_NEXT_B] = 1;
                st[S2D_NEXT_C] = c0;
                st[S2D_NEXT_OH0] = oh0;
                st[S2D_NEXT_CURH] = curH;
                st[S2D_NEXT_IHBEG] = ihBeg;
                st[S2D_NEXT_CURHIN] = curHIn;

                S2IssueContigEvenOddRaw<T>(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(s64[S2U64_X])),
                    nc, ihBeg, curHIn, nextSlot, xSlotOff, vH, vW, true);

                int32_t nOh = oh0 + vHT;
                if (nOh >= ohEnd) {
                    const int64_t nT = static_cast<int64_t>(s64[S2U64_CUR_T]) + 1;
                    s64[S2U64_CUR_T] = static_cast<uint64_t>(nT);
                    if (nT < static_cast<int64_t>(s64[S2U64_MY_TASKS])) {
                        const int32_t vHB = static_cast<int32_t>(cfg[S2C_HBLOCKS]);
                        const int32_t vBaseH = static_cast<int32_t>(cfg[S2C_BASE_H]);
                        const int32_t vRemH = static_cast<int32_t>(cfg[S2C_REM_H]);
                        const int64_t tidx = static_cast<int64_t>(s64[S2U64_TASK_START]) + nT;
                        const int64_t nNc = tidx / vHB;
                        const int32_t nHb = static_cast<int32_t>(tidx % vHB);
                        s64[S2U64_CUR_NC] = static_cast<uint64_t>(nNc);
                        st[S2D_CUR_HB] = nHb;
                        st[S2D_CUR_C] = static_cast<int32_t>(nNc % static_cast<int32_t>(cfg[S2C_C]));
                        nOh = (nHb < vRemH) ? (nHb * (vBaseH + 1)) : (vRemH * (vBaseH + 1) + (nHb - vRemH) * vBaseH);
                        st[S2D_CUR_OH] = nOh;
                        st[S2D_CUR_OHEND] = nOh + ((nHb < vRemH) ? (vBaseH + 1) : vBaseH);
                    } else {
                        st[S2D_HAS_NEXT] = 0;
                    }
                } else {
                    st[S2D_CUR_OH] = nOh;
                }
            }
        }

        if (!havePrev) {
            const int32_t maskWords = static_cast<int32_t>(cfg[S2C_MASK_WORDS]);
            const int32_t vWOut = static_cast<int32_t>(cfg[S2C_WOUT]);
            const uint32_t amOff = cfg[S2C_ANDMASK_OFF];
            const uint32_t mROff = cfg[S2C_MASKSHIFTR_OFF];

            DavDupCount<float>(UbPtr<float>(cfg[S2C_XEVEN_OFF]), 0.0f, 8 + vWOut);
            DavDupCount<float>(UbPtr<float>(cfg[S2C_XSHIFT_OFF]), 0.0f, 8 + vWOut);
            DavDupCount<uint16_t>(UbPtr<uint16_t>(amOff), static_cast<uint16_t>(0xFFFFU), 16);
            DavDupCount<uint32_t>(UbPtr<uint32_t>(mROff), 0xFFFFFFFFU, maskWords);
            set_flag(PIPE_V, PIPE_S, EVENT_ID3);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
            UbPtr<uint16_t>(amOff)[0] = 0U;
            UbPtr<uint16_t>(amOff)[1] = 0U;
            UbPtr<uint32_t>(mROff)[0] = 0xFFFFFF80U;
            set_flag(PIPE_S, PIPE_V, EVENT_ID3);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID3);

            s64[S2U64_PREV_NC] = s64[S2U64_NEXT_NC];
            st[S2D_PREV_B] = st[S2D_NEXT_B];
            st[S2D_PREV_C] = st[S2D_NEXT_C];
            st[S2D_PREV_OH0] = st[S2D_NEXT_OH0];
            st[S2D_PREV_CURH] = st[S2D_NEXT_CURH];
            st[S2D_PREV_IHBEG] = st[S2D_NEXT_IHBEG];
            st[S2D_PREV_CURHIN] = st[S2D_NEXT_CURHIN];
            st[S2D_PREV_SLOT] = 0;
            continue;
        }

        if (st[S2D_WB_PEND] != 0) {
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
            st[S2D_WB_PEND] = 0;
        }
        {
            const int32_t prevC = st[S2D_PREV_C];
            const int32_t prevB = st[S2D_PREV_B];
            if (prevC < st[S2D_CACHED_CS] || (prevC + prevB) > st[S2D_CACHED_CE]) {
                set_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
                wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
                const int32_t vHB = static_cast<int32_t>(cfg[S2C_HBLOCKS]);
                const int32_t remPlanes = static_cast<int32_t>((static_cast<int64_t>(s64[S2U64_MY_TASKS]) - static_cast<int64_t>(s64[S2U64_CUR_T]) + prevB + vHB - 1) / vHB) + 1;
                int32_t cs = -1, ce = -1;
                DavIssueWBAligned<T, HAS_BIAS>(UbPtr<T>(cfg[S2C_W_OFF]),
                    reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(s64[S2U64_W])),
                    UbPtr<float>(cfg[S2C_B_OFF]),
                    reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(s64[S2U64_B])),
                    prevC, static_cast<int32_t>(cfg[S2C_C]), static_cast<int32_t>(cfg[S2C_WB_MAX]), remPlanes, 9, cs, ce);
                st[S2D_CACHED_CS] = cs;
                st[S2D_CACHED_CE] = ce;
                set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
                wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
            }
        }

        {
            const uint32_t prevSlot = static_cast<uint32_t>(st[S2D_PREV_SLOT]);
            const event_t ev = (prevSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
            const int32_t curB = st[S2D_PREV_B];
            const int32_t curH = st[S2D_PREV_CURH];
            const int32_t vWOut = static_cast<int32_t>(cfg[S2C_WOUT]);
            const int32_t planeOutH = (curB > 1) ? static_cast<int32_t>(cfg[S2C_HOUT]) : curH;
            const int32_t planeOutElems = planeOutH * vWOut;
            const int32_t cRel = st[S2D_PREV_C] - st[S2D_CACHED_CS];

            if (curB > 1) {
                st[S2D_T_R00] = 1;
                st[S2D_T_R01] = 0;
                st[S2D_T_R02] = 1;
                st[S2D_T_BEG0] = 1;
                st[S2D_T_CNT0] = (planeOutH - 1) * vWOut;
                st[S2D_T_CNT2] = planeOutElems;
            } else {
                const int32_t oh0 = st[S2D_PREV_OH0];
                const int32_t ihBeg = st[S2D_PREV_IHBEG];
                const int32_t beg0 = (oh0 == 0) ? 1 : 0;
                const int32_t vH = static_cast<int32_t>(cfg[S2C_H]);
                int32_t end2 = (vH >= 2 && (vH - 2) >= oh0 * 2) ? (((vH - 2 - oh0 * 2) >> 1) + 1) : 0;
                if (end2 > curH) end2 = curH;
                st[S2D_T_R00] = (oh0 + beg0) * 2 - 1 - ihBeg;
                st[S2D_T_R01] = oh0 * 2 - ihBeg;
                st[S2D_T_R02] = oh0 * 2 + 1 - ihBeg;
                st[S2D_T_BEG0] = beg0;
                st[S2D_T_CNT0] = (curH - beg0) * vWOut;
                st[S2D_T_CNT2] = end2 * vWOut;
            }
            st[S2D_T_PLOUT] = planeOutElems;
            st[S2D_T_CREL] = cRel;

            wait_flag(PIPE_MTE2, PIPE_V, ev);
            wait_flag(PIPE_MTE3, PIPE_V, ev);

            const int32_t curHIn = st[S2D_PREV_CURHIN];
            if (curB == 1 && curHIn != st[S2D_LAST_HIN]) {
                const uint32_t gBytesF = static_cast<uint32_t>(vWOut) * 4U;
                const int32_t nEven = (curHIn + 1) >> 1;
                const int32_t nOdd = curHIn >> 1;
                const int32_t oddStride = (((nEven + 1) * vWOut) + 127) & ~127;
                __ubuf__ float* const xEO = UbPtr<float>(cfg[S2C_XEVEN_OFF] + 32U + gBytesF);
                __ubuf__ float* const xOdd = xEO + oddStride;
                __ubuf__ float* const shEven = UbPtr<float>(cfg[S2C_XSHIFT_OFF] + 32U + gBytesF);
                __ubuf__ float* const shOdd = shEven + oddStride;
                set_mask_count();
                set_vector_mask(0, static_cast<uint64_t>(vWOut));
                vector_dup(xEO + nEven * vWOut, 0.0f, 1, 1, 1, 8, 0);
                vector_dup(xOdd - vWOut, 0.0f, 1, 1, 1, 8, 0);
                vector_dup(xOdd + nOdd * vWOut, 0.0f, 1, 1, 1, 8, 0);
                vector_dup(shEven + nEven * vWOut, 0.0f, 1, 1, 1, 8, 0);
                vector_dup(shOdd - vWOut, 0.0f, 1, 1, 1, 8, 0);
                vector_dup(shOdd + nOdd * vWOut, 0.0f, 1, 1, 1, 8, 0);
                st[S2D_LAST_HIN] = curHIn;
                if constexpr (sizeof(T) == 4) pipe_barrier(PIPE_V);
            }

            if constexpr (sizeof(T) == 2) {
                __ubuf__ float* const accBuf = UbPtr<float>(cfg[S2C_ACC_OFF]);
                set_mask_count();
                set_vector_mask(0, static_cast<uint64_t>(planeOutElems));
                #pragma clang loop unroll(disable)
                for (int32_t ch = 0; ch < curB; ++ch) {
                    float initVal = 0.0f;
                    if constexpr (HAS_BIAS) initVal = UbPtr<float>(cfg[S2C_B_OFF])[cRel + ch];
                    vector_dup(accBuf + ch * planeOutElems, initVal, 1, 1, 1, 8, 0);
                }
                pipe_barrier(PIPE_V);
            }
        }

        #pragma clang loop unroll(disable)
        for (int32_t pass = 0; pass < 3; ++pass) {
            const uint32_t prevSlot = static_cast<uint32_t>(st[S2D_PREV_SLOT]);
            const event_t ev = (prevSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
            const int32_t curB = st[S2D_PREV_B];
            const int32_t curHIn = st[S2D_PREV_CURHIN];
            const int32_t vWOut = static_cast<int32_t>(cfg[S2C_WOUT]);
            const uint32_t gBytesF = static_cast<uint32_t>(vWOut) * 4U;
            const int32_t nEven = (curHIn + 1) >> 1;
            const int32_t nOdd = curHIn >> 1;
            const int32_t oddStride = (curB == 1) ? ((((nEven + 1) * vWOut) + 127) & ~127) : (nEven * vWOut);
            __ubuf__ float* const xShift = UbPtr<float>(cfg[S2C_XSHIFT_OFF] + 32U + gBytesF);
            __ubuf__ float* const xEO = UbPtr<float>(cfg[S2C_XEVEN_OFF] + 32U + gBytesF);
            __ubuf__ float* pEven = xEO;
            __ubuf__ float* pOdd = xEO + oddStride;
            int32_t kwCol = 1;

            if (pass < 2) {
                const uint32_t inElems = static_cast<uint32_t>(curHIn * static_cast<int32_t>(cfg[S2C_W]));
                __ubuf__ T* const xData = UbPtr<T>((prevSlot == 0U) ? cfg[S2C_X0_OFF] : cfg[S2C_X1_OFF]);
                if constexpr (sizeof(T) == 2) {
                    __ubuf__ half* const tmpF16 = reinterpret_cast<__ubuf__ half*>(xEO);
                    DavReducePattern<half>(tmpF16, xData, inElems, (pass == 0) ? 1U : 2U);
                    pipe_barrier(PIPE_V);
                    if (pass == 1) set_flag(PIPE_V, PIPE_MTE2, ev);
                    set_mask_count();
                    set_vector_mask(0, static_cast<uint64_t>(curHIn * vWOut));
                    vconv_f162f32(xShift, tmpF16, 1, 1, 1, 8, 4);
                    pipe_barrier(PIPE_V);
                } else {
                    DavReducePattern<float>(xShift, reinterpret_cast<__ubuf__ float*>(xData), inElems, (pass == 0) ? 1U : 2U);
                    pipe_barrier(PIPE_V);
                    if (pass == 1) set_flag(PIPE_V, PIPE_MTE2, ev);
                }
                const uint16_t rowBlksF = static_cast<uint16_t>(vWOut >> 3);
                DavUbToUb<float>(xEO, xShift, static_cast<uint16_t>(nEven), rowBlksF, (nEven > 1) ? rowBlksF : 0U, 0U);
                if (nOdd > 0) {
                    DavUbToUb<float>(pOdd, xShift + vWOut, static_cast<uint16_t>(nOdd), rowBlksF, (nOdd > 1) ? rowBlksF : 0U, 0U);
                }
                pipe_barrier(PIPE_V);
                kwCol = (pass == 0) ? 1 : 2;
            } else {
                __ubuf__ float* const shEven = xShift;
                __ubuf__ float* const shOdd = xShift + oddStride;
                if (curB == 1) {
                    DavGatherMask<float>(shEven, xEO - 8, UbPtr<void>(cfg[S2C_MASKSHIFTR_OFF]),
                        static_cast<uint32_t>(nEven * vWOut + 7));
                    if (nOdd > 0) {
                        DavGatherMask<float>(shOdd, pOdd - 8, UbPtr<void>(cfg[S2C_MASKSHIFTR_OFF]),
                            static_cast<uint32_t>(nOdd * vWOut + 7));
                    }
                    pipe_barrier(PIPE_V);
                    S2ApplyVandBorder32B<float>(shEven, nEven, vWOut, UbPtr<uint16_t>(cfg[S2C_ANDMASK_OFF]), false);
                    if (nOdd > 0) {
                        S2ApplyVandBorder32B<float>(shOdd, nOdd, vWOut, UbPtr<uint16_t>(cfg[S2C_ANDMASK_OFF]), false);
                    }
                    set_mask_count();
                    set_vector_mask(0, static_cast<uint64_t>(vWOut));
                    vector_dup(shEven + nEven * vWOut, 0.0f, 1, 1, 1, 8, 0);
                    vector_dup(shOdd - vWOut, 0.0f, 1, 1, 1, 8, 0);
                    vector_dup(shOdd + nOdd * vWOut, 0.0f, 1, 1, 1, 8, 0);
                    pipe_barrier(PIPE_V);
                } else {
                    DavGatherMask<float>(shEven, xEO - 8, UbPtr<void>(cfg[S2C_MASKSHIFTR_OFF]),
                        static_cast<uint32_t>(curHIn * vWOut + 7));
                    pipe_barrier(PIPE_V);
                    S2ApplyVandBorder32B<float>(shEven, curHIn, vWOut, UbPtr<uint16_t>(cfg[S2C_ANDMASK_OFF]), false);
                    pipe_barrier(PIPE_V);
                }
                pEven = shEven;
                pOdd = shOdd;
                kwCol = 0;
            }

            const int32_t planeOutElems = st[S2D_T_PLOUT];
            __ubuf__ T* const wBase = UbPtr<T>(cfg[S2C_W_OFF]) + st[S2D_T_CREL] * 9;
            __ubuf__ float* const accBuf = (sizeof(T) == 2)
                ? UbPtr<float>(cfg[S2C_ACC_OFF])
                : reinterpret_cast<__ubuf__ float*>(UbPtr<T>((prevSlot == 0U) ? cfg[S2C_Y0_OFF] : cfg[S2C_Y1_OFF]));

            set_mask_count();
            if (curB == 1) {
                const bool oh0Zero = (st[S2D_PREV_OH0] == 0);
                __ubuf__ float* const s1Base = oh0Zero ? pEven : pOdd;
                __ubuf__ float* const s2Base = oh0Zero ? pOdd : (pEven + vWOut);
                __ubuf__ float* const s0Base = oh0Zero ? (pOdd - vWOut) : pEven;
                float w1 = static_cast<float>(wBase[3 + kwCol]);
                float w2 = static_cast<float>(wBase[6 + kwCol]);
                float w0 = static_cast<float>(wBase[kwCol]);
                if (planeOutElems >= 2048 && (planeOutElems & 15) == 0) {
                    const int32_t hA = planeOutElems >> 1;
                    set_vector_mask(0, static_cast<uint64_t>(hA));
                    if (sizeof(T) == 4 && pass == 0) {
                        vmuls(accBuf,      s1Base,      w1, 1, 1, 1, 8, 8);
                        vmuls(accBuf + hA, s1Base + hA, w1, 1, 1, 1, 8, 8);
                    } else {
                        vaxpy(accBuf,      s1Base,      w1, 1, 1, 1, 8, 8);
                        vaxpy(accBuf + hA, s1Base + hA, w1, 1, 1, 1, 8, 8);
                    }
                    vaxpy(accBuf,      s2Base,      w2, 1, 1, 1, 8, 8);
                    vaxpy(accBuf + hA, s2Base + hA, w2, 1, 1, 1, 8, 8);
                    vaxpy(accBuf,      s0Base,      w0, 1, 1, 1, 8, 8);
                    vaxpy(accBuf + hA, s0Base + hA, w0, 1, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                } else {
                    set_vector_mask(0, static_cast<uint64_t>(planeOutElems));
                    if (sizeof(T) == 4 && pass == 0) vmuls(accBuf, s1Base, w1, 1, 1, 1, 8, 8);
                    else vaxpy(accBuf, s1Base, w1, 1, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    vaxpy(accBuf, s2Base, w2, 1, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                    vaxpy(accBuf, s0Base, w0, 1, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                }
            } else {
                const int32_t cnt2Elems = st[S2D_T_CNT2];
                const int32_t cnt0Elems = st[S2D_T_CNT0];
                const bool noBarMulti = ((curB - 1) * cnt0Elems >= 1024);
                set_vector_mask(0, static_cast<uint64_t>(planeOutElems));
                {
                    const int32_t r01 = st[S2D_T_R01];
                    __ubuf__ float* const s1Base = (((r01 & 1) == 0) ? pEven : pOdd) + (r01 >> 1) * vWOut;
                    #pragma clang loop unroll(disable)
                    for (int32_t ch = 0; ch < curB; ++ch) {
                        float wc = static_cast<float>(wBase[ch * 9 + 3 + kwCol]);
                        if (sizeof(T) == 4 && pass == 0) vmuls(accBuf + ch * planeOutElems, s1Base + ch * planeOutElems, wc, 1, 1, 1, 8, 8);
                        else vaxpy(accBuf + ch * planeOutElems, s1Base + ch * planeOutElems, wc, 1, 1, 1, 8, 8);
                    }
                    if (!noBarMulti) pipe_barrier(PIPE_V);
                }
                if (cnt2Elems > 0) {
                    if (cnt2Elems != planeOutElems) set_vector_mask(0, static_cast<uint64_t>(cnt2Elems));
                    const int32_t r02 = st[S2D_T_R02];
                    __ubuf__ float* const s2Base = (((r02 & 1) == 0) ? pEven : pOdd) + (r02 >> 1) * vWOut;
                    #pragma clang loop unroll(disable)
                    for (int32_t ch = 0; ch < curB; ++ch) {
                        float wb = static_cast<float>(wBase[ch * 9 + 6 + kwCol]);
                        vaxpy(accBuf + ch * planeOutElems, s2Base + ch * planeOutElems, wb, 1, 1, 1, 8, 8);
                    }
                    if (!noBarMulti) pipe_barrier(PIPE_V);
                }
                if (cnt0Elems > 0) {
                    if (cnt0Elems != cnt2Elems) set_vector_mask(0, static_cast<uint64_t>(cnt0Elems));
                    const int32_t r00 = st[S2D_T_R00];
                    const int32_t beg0Off = st[S2D_T_BEG0] * vWOut;
                    __ubuf__ float* const s0Base = (((r00 & 1) == 0) ? pEven : pOdd) + (r00 >> 1) * vWOut;
                    #pragma clang loop unroll(disable)
                    for (int32_t ch = 0; ch < curB; ++ch) {
                        float wt = static_cast<float>(wBase[ch * 9 + kwCol]);
                        vaxpy(accBuf + ch * planeOutElems + beg0Off, s0Base + ch * planeOutElems, wt, 1, 1, 1, 8, 8);
                    }
                    pipe_barrier(PIPE_V);
                } else if (noBarMulti) {
                    pipe_barrier(PIPE_V);
                }
            }
        }

        // Direct Epilogue (ZERO yPack!) -> 1D CopyOut (100% double-buffered!)
        {
            const uint32_t prevSlot = static_cast<uint32_t>(st[S2D_PREV_SLOT]);
            const event_t ev = (prevSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
            const int32_t curB = st[S2D_PREV_B];
            const int32_t curH = st[S2D_PREV_CURH];
            const int32_t vWOut = static_cast<int32_t>(cfg[S2C_WOUT]);
            const int32_t outElems = curH * vWOut;
            __ubuf__ T* const yBuf = UbPtr<T>((prevSlot == 0U) ? cfg[S2C_Y0_OFF] : cfg[S2C_Y1_OFF]);

            if constexpr (sizeof(T) == 2) {
                __ubuf__ float* const accBuf = UbPtr<float>(cfg[S2C_ACC_OFF]);
                set_mask_count();
                set_vector_mask(0, static_cast<uint64_t>(outElems));
                vconv_f322f16r(yBuf, accBuf, 1, 1, 1, 4, 8);
            } else if constexpr (HAS_BIAS) {
                const int32_t planeOutElems = st[S2D_T_PLOUT];
                const int32_t cRel = st[S2D_T_CREL];
                set_mask_count();
                set_vector_mask(0, static_cast<uint64_t>(planeOutElems));
                #pragma clang loop unroll(disable)
                for (int32_t ch = 0; ch < curB; ++ch) {
                    float curBias = UbPtr<float>(cfg[S2C_B_OFF])[cRel + ch];
                    vadds(yBuf + ch * planeOutElems, yBuf + ch * planeOutElems, curBias, 1, 1, 1, 8, 8);
                }
            }
            set_flag(PIPE_V, PIPE_MTE3, ev);

            wait_flag(PIPE_V, PIPE_MTE3, ev);
            const int64_t gmOutOff = (static_cast<int64_t>(s64[S2U64_PREV_NC]) * static_cast<int32_t>(cfg[S2C_HOUT]) + st[S2D_PREV_OH0]) * vWOut;
            __gm__ T* const yDst = reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(s64[S2U64_Y])) + gmOutOff;
            const uint32_t outBytes = static_cast<uint32_t>(outElems * elemBytes);
            if (((outBytes & 31U) == 0U) && ((reinterpret_cast<uintptr_t>(yDst) & 31U) == 0U)) {
                DavUbToGm<T>(yDst, yBuf, 1U, static_cast<uint16_t>(outBytes >> 5), 0U, 0U);
            } else {
                DavUbToGmPad<T>(yDst, yBuf, 1U, outBytes, 0U, 0U);
            }
            set_flag(PIPE_MTE3, PIPE_V, ev);
        }

        if (!issuedNext) break;
        s64[S2U64_PREV_NC] = s64[S2U64_NEXT_NC];
        st[S2D_PREV_B] = st[S2D_NEXT_B];
        st[S2D_PREV_C] = st[S2D_NEXT_C];
        st[S2D_PREV_OH0] = st[S2D_NEXT_OH0];
        st[S2D_PREV_CURH] = st[S2D_NEXT_CURH];
        st[S2D_PREV_IHBEG] = st[S2D_NEXT_IHBEG];
        st[S2D_PREV_CURHIN] = st[S2D_NEXT_CURHIN];
        st[S2D_PREV_SLOT] = st[S2D_PREV_SLOT] ^ 1;
    }

    set_mask_norm();
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
}

// =============================================================================
// S2_CONTIG_K57 v5.0 (algoMode = 21, FP32-Working-Buffer ZERO-oddHalfRow + 1.00 c/rep FP32 VAXPY!):
// =============================================================================
template <typename T, bool HAS_BIAS>
__aicore__ inline void RunS2ContigK57Entry(
    GM_ADDR xAddr, GM_ADDR wAddr, GM_ADDR bAddr, GM_ADDR yAddr, GM_ADDR tilingAddr)
{
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));

    {
        const __gm__ DepthwiseConv2DTilingData* const td =
            reinterpret_cast<const __gm__ DepthwiseConv2DTilingData*>(tilingAddr);
        if (td->N == 0U || td->C == 0U || td->H == 0U || td->W == 0U) return;
        const int64_t blockIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
        if (blockIdx >= static_cast<int64_t>(td->usedCores)) return;
        const int64_t baseTasks = static_cast<int64_t>(td->tasksPerCore);
        const int64_t formerNum = static_cast<int64_t>(td->formerCores);
        const int64_t myTasks = (blockIdx < formerNum) ? (baseTasks + 1) : baseTasks;
        if (myTasks <= 0) return;
        const int64_t taskStart = (blockIdx < formerNum)
            ? (blockIdx * (baseTasks + 1))
            : (formerNum * (baseTasks + 1) + (blockIdx - formerNum) * baseTasks);

        set_atomic_none();
        set_mask_norm();
        set_mov_pad_val(0);

        const int32_t C = td->C;
        const int32_t H = td->H;
        const int32_t W = td->W;
        const int32_t kH = td->kH;
        const int32_t kW = td->kW;
        const int32_t pad = td->pad;
        const int32_t H_out = td->HOut;
        const int32_t W_out = td->WOut;
        const int32_t hBlocksPerPlane = td->hSplits;
        const int32_t hTile = td->hOutTile;
        const int32_t hInTileMax = td->guardCols;
        const int32_t wbBatchMax = td->guardTail;
        const int32_t batchMax = (td->cTile > 1U) ? static_cast<int32_t>(td->cTile) : 1;

        const uint32_t xSlotBytes = static_cast<uint32_t>(hInTileMax * W * elemBytes);
        const uint32_t maxEvenRows = static_cast<uint32_t>((hInTileMax + 1) >> 1);
        const uint32_t maxOddRows = static_cast<uint32_t>(hInTileMax >> 1);
        const uint32_t gRowBytesF = static_cast<uint32_t>(2 * W_out) * 4U;
        const uint32_t maxEvenBytesF = maxEvenRows * static_cast<uint32_t>(W_out) * 4U;
        const uint32_t maxOddBytesF = maxOddRows * static_cast<uint32_t>(W_out) * 4U;
        const uint32_t xShiftElems = static_cast<uint32_t>(hInTileMax * W_out);
        const uint32_t xParityPackBytes = 32U + gRowBytesF + maxEvenBytesF + gRowBytesF + maxOddBytesF + gRowBytesF + 32U;
        const uint32_t xShiftBytes = ((32U + xShiftElems * 4U + 64U) > xParityPackBytes)
            ? (32U + xShiftElems * 4U + 64U) : xParityPackBytes;
        const uint32_t ySlotElems = static_cast<uint32_t>(hTile * W_out);
        const uint32_t ySlotBytes = ySlotElems * static_cast<uint32_t>(elemBytes);
        const uint32_t accBytes = (sizeof(T) == 2) ? (ySlotElems * 4U) : 0U;
        const uint32_t maskSpanElems = (maxEvenRows + 2U + maxOddRows) * static_cast<uint32_t>(W_out);
        const uint32_t maskShiftBytes = ((maskSpanElems + 8U + 255U) >> 8) << 5;
        const uint32_t wBytes = static_cast<uint32_t>(((wbBatchMax * kH * kW * elemBytes + 31) >> 5) << 5);

        const uint32_t x0Off = S2AlignUbPhase512(0U, 0U);
        const uint32_t x1Off = S2AlignUbPhase512(x0Off + xSlotBytes, 0U);
        const uint32_t xShiftOff = S2AlignUbPhase512(x1Off + xSlotBytes, (256U - ((32U + gRowBytesF) & 511U)) & 511U);
        const uint32_t xEvenSlotOff = S2AlignUbPhase512(xShiftOff + xShiftBytes, (256U - ((32U + gRowBytesF) & 511U)) & 511U);
        const uint32_t y0Off = (sizeof(T) == 4) ? S2AlignUbPhase512(xEvenSlotOff + xParityPackBytes, 0U) : (xEvenSlotOff + xParityPackBytes);
        const uint32_t y1Off = (sizeof(T) == 4) ? S2AlignUbPhase512(y0Off + ySlotBytes, 0U) : (y0Off + ySlotBytes);
        const uint32_t accOff = (sizeof(T) == 2) ? S2AlignUbPhase512(y1Off + ySlotBytes, 0U) : (y1Off + ySlotBytes);
        const uint32_t maskShiftROff = accOff + accBytes;
        const uint32_t maskShiftLOff = maskShiftROff + maskShiftBytes;
        const uint32_t andMaskOff = maskShiftLOff + maskShiftBytes;
        const uint32_t andMaskROff = andMaskOff + 32U;
        const uint32_t wOff = andMaskROff + 32U;
        const uint32_t bOff = wOff + wBytes;

        __ubuf__ volatile uint64_t* const s64 = S2U64PtrV();
        s64[S2U64_X] = reinterpret_cast<uint64_t>(xAddr);
        s64[S2U64_W] = reinterpret_cast<uint64_t>(wAddr);
        s64[S2U64_B] = reinterpret_cast<uint64_t>(bAddr);
        s64[S2U64_Y] = reinterpret_cast<uint64_t>(yAddr);
        s64[S2U64_TASK_START] = static_cast<uint64_t>(taskStart);
        s64[S2U64_MY_TASKS] = static_cast<uint64_t>(myTasks);
        s64[S2U64_CUR_T] = 0ULL;

        const int64_t curNc = taskStart / hBlocksPerPlane;
        const int32_t curHb = static_cast<int32_t>(taskStart % hBlocksPerPlane);
        const int32_t curC = static_cast<int32_t>(curNc % C);
        const int32_t baseH = H_out / hBlocksPerPlane;
        const int32_t remH = H_out % hBlocksPerPlane;
        const int32_t curOh = (curHb < remH) ? (curHb * (baseH + 1)) : (remH * (baseH + 1) + (curHb - remH) * baseH);
        const int32_t curOhEnd = curOh + ((curHb < remH) ? (baseH + 1) : baseH);
        s64[S2U64_CUR_NC] = static_cast<uint64_t>(curNc);

        __ubuf__ volatile int32_t* const st = S2DynPtrV();
        st[S2D_CUR_HB] = curHb;
        st[S2D_CUR_C] = curC;
        st[S2D_CUR_OH] = curOh;
        st[S2D_CUR_OHEND] = curOhEnd;
        st[S2D_CACHED_CS] = -1;
        st[S2D_CACHED_CE] = -1;
        st[S2D_WB_PEND] = 1;
        st[S2D_HAS_NEXT] = 1;
        st[S2D_PREV_SLOT] = 0;
        st[S2D_PREV_B] = 0;
        st[S2D_LAST_HIN] = -1;

        __ubuf__ uint32_t* const cfgW = UbCfgPtr();
        cfgW[S2C_C] = static_cast<uint32_t>(C);
        cfgW[S2C_H] = static_cast<uint32_t>(H);
        cfgW[S2C_W] = static_cast<uint32_t>(W);
        cfgW[S2C_HOUT] = static_cast<uint32_t>(H_out);
        cfgW[S2C_WOUT] = static_cast<uint32_t>(W_out);
        cfgW[S2C_HBLOCKS] = static_cast<uint32_t>(hBlocksPerPlane);
        cfgW[S2C_HTILE] = static_cast<uint32_t>(hTile);
        cfgW[S2C_WB_MAX] = static_cast<uint32_t>(wbBatchMax);
        cfgW[S2C_BASE_H] = static_cast<uint32_t>(baseH);
        cfgW[S2C_REM_H] = static_cast<uint32_t>(remH);
        cfgW[S2C_X0_OFF] = x0Off;
        cfgW[S2C_X1_OFF] = x1Off;
        cfgW[S2C_XSHIFT_OFF] = xShiftOff;
        cfgW[S2C_XEVEN_OFF] = xEvenSlotOff;
        cfgW[S2C_Y0_OFF] = y0Off;
        cfgW[S2C_Y1_OFF] = y1Off;
        cfgW[S2C_ACC_OFF] = accOff;
        cfgW[S2C_MASKSHIFTR_OFF] = maskShiftROff;
        cfgW[S2C_MASKSHIFTL_OFF] = maskShiftLOff;
        cfgW[S2C_ANDMASK_OFF] = andMaskOff;
        cfgW[S2C_ANDMASKR_OFF] = andMaskROff;
        cfgW[S2C_W_OFF] = wOff;
        cfgW[S2C_B_OFF] = bOff;
        cfgW[S2C_PACK_FLAGS] = (static_cast<uint32_t>(kH) << 1) |
                               (static_cast<uint32_t>(kW) << 9) |
                               (static_cast<uint32_t>(pad) << 17);
        cfgW[S2C_MASK_WORDS] = maskShiftBytes >> 2;
        cfgW[S2C_BATCH_MAX] = static_cast<uint32_t>(batchMax);
    }

    __ubuf__ volatile uint32_t* const cfg = UbCfgPtrV();
    __ubuf__ volatile uint64_t* const s64 = S2U64PtrV();
    __ubuf__ volatile int32_t* const st = S2DynPtrV();

    {
        const uint32_t pf = cfg[S2C_PACK_FLAGS];
        const int32_t vKHW = static_cast<int32_t>((pf >> 1) & 0xFFU) * static_cast<int32_t>((pf >> 9) & 0xFFU);
        const int32_t vHB = static_cast<int32_t>(cfg[S2C_HBLOCKS]);
        const int32_t remPlanes = static_cast<int32_t>((static_cast<int64_t>(s64[S2U64_MY_TASKS]) + vHB - 1) / vHB) + 1;
        int32_t cs = -1, ce = -1;
        DavIssueWBAligned<T, HAS_BIAS>(UbPtr<T>(cfg[S2C_W_OFF]),
            reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(s64[S2U64_W])),
            UbPtr<float>(cfg[S2C_B_OFF]),
            reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(s64[S2U64_B])),
            st[S2D_CUR_C], static_cast<int32_t>(cfg[S2C_C]), static_cast<int32_t>(cfg[S2C_WB_MAX]), remPlanes, vKHW, cs, ce);
        st[S2D_CACHED_CS] = cs;
        st[S2D_CACHED_CE] = ce;
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    }

    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);

    while (true) {
        const bool havePrev = (st[S2D_PREV_B] != 0);
        const bool issuedNext = (st[S2D_HAS_NEXT] != 0);
        if (issuedNext) {
            const uint32_t nextSlot = havePrev ? (static_cast<uint32_t>(st[S2D_PREV_SLOT]) ^ 1U) : 0U;
            const int32_t vH = static_cast<int32_t>(cfg[S2C_H]);
            const int32_t vW = static_cast<int32_t>(cfg[S2C_W]);
            const int32_t vBMax = static_cast<int32_t>(cfg[S2C_BATCH_MAX]);
            const uint32_t pf = cfg[S2C_PACK_FLAGS];
            const int64_t nc = static_cast<int64_t>(s64[S2U64_CUR_NC]);
            const int32_t c0 = st[S2D_CUR_C];
            const uint32_t xSlotOff = (nextSlot == 0U) ? cfg[S2C_X0_OFF] : cfg[S2C_X1_OFF];
            if (vBMax > 1) {
                const int32_t vC = static_cast<int32_t>(cfg[S2C_C]);
                const int64_t curT = static_cast<int64_t>(s64[S2U64_CUR_T]);
                const int64_t remT = static_cast<int64_t>(s64[S2U64_MY_TASKS]) - curT;
                int32_t curB = vBMax;
                if (static_cast<int64_t>(curB) > remT) curB = static_cast<int32_t>(remT);
                if (curB > vC - c0) curB = vC - c0;
                const int32_t vHOut = static_cast<int32_t>(cfg[S2C_HOUT]);
                s64[S2U64_NEXT_NC] = static_cast<uint64_t>(nc);
                st[S2D_NEXT_B] = curB;
                st[S2D_NEXT_C] = c0;
                st[S2D_NEXT_OH0] = 0;
                st[S2D_NEXT_CURH] = curB * vHOut;
                st[S2D_NEXT_IHBEG] = 0;
                st[S2D_NEXT_CURHIN] = curB * vH;
                S2IssueContigEvenOddRaw<T>(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(s64[S2U64_X])),
                    nc, 0, curB * vH, nextSlot, xSlotOff, vH, vW, true);
                const int64_t nT = curT + curB;
                s64[S2U64_CUR_T] = static_cast<uint64_t>(nT);
                if (nT < static_cast<int64_t>(s64[S2U64_MY_TASKS])) {
                    const int64_t nNc = nc + curB;
                    s64[S2U64_CUR_NC] = static_cast<uint64_t>(nNc);
                    st[S2D_CUR_C] = static_cast<int32_t>(nNc % vC);
                } else {
                    st[S2D_HAS_NEXT] = 0;
                }
            } else {
                const int32_t vKH = static_cast<int32_t>((pf >> 1) & 0xFFU);
                const int32_t vPad = static_cast<int32_t>((pf >> 17) & 0x1FU);
                const int32_t vHT = static_cast<int32_t>(cfg[S2C_HTILE]);
                const int32_t oh0 = st[S2D_CUR_OH];
                const int32_t ohEnd = st[S2D_CUR_OHEND];
                const int32_t curH = (oh0 + vHT <= ohEnd) ? vHT : (ohEnd - oh0);
                const int32_t ihRawMin = oh0 * 2 - vPad;
                const int32_t ihRawMax = (oh0 + curH - 1) * 2 + (vKH - 1) - vPad;
                const int32_t ihBeg = (ihRawMin > 0) ? ihRawMin : 0;
                const int32_t ihEnd = (ihRawMax + 1 < vH) ? (ihRawMax + 1) : vH;
                const int32_t curHIn = (ihEnd > ihBeg) ? (ihEnd - ihBeg) : 0;

                s64[S2U64_NEXT_NC] = static_cast<uint64_t>(nc);
                st[S2D_NEXT_B] = 1;
                st[S2D_NEXT_C] = c0;
                st[S2D_NEXT_OH0] = oh0;
                st[S2D_NEXT_CURH] = curH;
                st[S2D_NEXT_IHBEG] = ihBeg;
                st[S2D_NEXT_CURHIN] = curHIn;

                S2IssueContigEvenOddRaw<T>(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(s64[S2U64_X])),
                    nc, ihBeg, curHIn, nextSlot, xSlotOff, vH, vW, true);

                int32_t nOh = oh0 + vHT;
                if (nOh >= ohEnd) {
                    const int64_t nT = static_cast<int64_t>(s64[S2U64_CUR_T]) + 1;
                    s64[S2U64_CUR_T] = static_cast<uint64_t>(nT);
                    if (nT < static_cast<int64_t>(s64[S2U64_MY_TASKS])) {
                        const int32_t vHB = static_cast<int32_t>(cfg[S2C_HBLOCKS]);
                        const int32_t vBaseH = static_cast<int32_t>(cfg[S2C_BASE_H]);
                        const int32_t vRemH = static_cast<int32_t>(cfg[S2C_REM_H]);
                        const int64_t tidx = static_cast<int64_t>(s64[S2U64_TASK_START]) + nT;
                        const int64_t nNc = tidx / vHB;
                        const int32_t nHb = static_cast<int32_t>(tidx % vHB);
                        s64[S2U64_CUR_NC] = static_cast<uint64_t>(nNc);
                        st[S2D_CUR_HB] = nHb;
                        st[S2D_CUR_C] = static_cast<int32_t>(nNc % static_cast<int32_t>(cfg[S2C_C]));
                        nOh = (nHb < vRemH) ? (nHb * (vBaseH + 1)) : (vRemH * (vBaseH + 1) + (nHb - vRemH) * vBaseH);
                        st[S2D_CUR_OH] = nOh;
                        st[S2D_CUR_OHEND] = nOh + ((nHb < vRemH) ? (vBaseH + 1) : vBaseH);
                    } else {
                        st[S2D_HAS_NEXT] = 0;
                    }
                } else {
                    st[S2D_CUR_OH] = nOh;
                }
            }
        }

        if (!havePrev) {
            const int32_t maskWords = static_cast<int32_t>(cfg[S2C_MASK_WORDS]);
            const int32_t vWOut = static_cast<int32_t>(cfg[S2C_WOUT]);
            const uint32_t amOff = cfg[S2C_ANDMASK_OFF];
            const uint32_t amROff = cfg[S2C_ANDMASKR_OFF];
            const uint32_t mROff = cfg[S2C_MASKSHIFTR_OFF];
            const uint32_t mLOff = cfg[S2C_MASKSHIFTL_OFF];

            DavDupCount<float>(UbPtr<float>(cfg[S2C_XEVEN_OFF]), 0.0f, 8 + 2 * vWOut);
            DavDupCount<float>(UbPtr<float>(cfg[S2C_XSHIFT_OFF]), 0.0f, 8 + 2 * vWOut);
            DavDupCount<uint16_t>(UbPtr<uint16_t>(amOff), static_cast<uint16_t>(0xFFFFU), 32);
            DavDupCount<uint32_t>(UbPtr<uint32_t>(mROff), 0xFFFFFFFFU, maskWords);
            DavDupCount<uint32_t>(UbPtr<uint32_t>(mLOff), 0xFFFFFFFFU, maskWords);
            set_flag(PIPE_V, PIPE_S, EVENT_ID3);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
            UbPtr<uint16_t>(amOff)[0] = 0U;
            UbPtr<uint16_t>(amOff)[1] = 0U;
            UbPtr<uint16_t>(amROff)[14] = 0U;
            UbPtr<uint16_t>(amROff)[15] = 0U;
            UbPtr<uint32_t>(mROff)[0] = 0xFFFFFF80U;
            UbPtr<uint32_t>(mLOff)[0] = 0xFFFFFFFEU;
            set_flag(PIPE_S, PIPE_V, EVENT_ID3);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID3);

            s64[S2U64_PREV_NC] = s64[S2U64_NEXT_NC];
            st[S2D_PREV_B] = st[S2D_NEXT_B];
            st[S2D_PREV_C] = st[S2D_NEXT_C];
            st[S2D_PREV_OH0] = st[S2D_NEXT_OH0];
            st[S2D_PREV_CURH] = st[S2D_NEXT_CURH];
            st[S2D_PREV_IHBEG] = st[S2D_NEXT_IHBEG];
            st[S2D_PREV_CURHIN] = st[S2D_NEXT_CURHIN];
            st[S2D_PREV_SLOT] = 0;
            continue;
        }

        if (st[S2D_WB_PEND] != 0) {
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
            st[S2D_WB_PEND] = 0;
        }
        {
            const int32_t prevC = st[S2D_PREV_C];
            const int32_t prevB = st[S2D_PREV_B];
            if (prevC < st[S2D_CACHED_CS] || (prevC + prevB) > st[S2D_CACHED_CE]) {
                set_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
                wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
                const uint32_t pf = cfg[S2C_PACK_FLAGS];
                const int32_t vKHW = static_cast<int32_t>((pf >> 1) & 0xFFU) * static_cast<int32_t>((pf >> 9) & 0xFFU);
                const int32_t vHB = static_cast<int32_t>(cfg[S2C_HBLOCKS]);
                const int32_t remPlanes = static_cast<int32_t>((static_cast<int64_t>(s64[S2U64_MY_TASKS]) - static_cast<int64_t>(s64[S2U64_CUR_T]) + prevB + vHB - 1) / vHB) + 1;
                int32_t cs = -1, ce = -1;
                DavIssueWBAligned<T, HAS_BIAS>(UbPtr<T>(cfg[S2C_W_OFF]),
                    reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(s64[S2U64_W])),
                    UbPtr<float>(cfg[S2C_B_OFF]),
                    reinterpret_cast<__gm__ float*>(static_cast<uintptr_t>(s64[S2U64_B])),
                    prevC, static_cast<int32_t>(cfg[S2C_C]), static_cast<int32_t>(cfg[S2C_WB_MAX]), remPlanes, vKHW, cs, ce);
                st[S2D_CACHED_CS] = cs;
                st[S2D_CACHED_CE] = ce;
                set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
                wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
            }
        }

        {
            const uint32_t prevSlot = static_cast<uint32_t>(st[S2D_PREV_SLOT]);
            const event_t ev = (prevSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
            const int32_t curB = st[S2D_PREV_B];
            const int32_t curH = st[S2D_PREV_CURH];
            const int32_t curHIn = st[S2D_PREV_CURHIN];
            const int32_t vWOut = static_cast<int32_t>(cfg[S2C_WOUT]);
            const int32_t planeOutH = (curB > 1) ? static_cast<int32_t>(cfg[S2C_HOUT]) : curH;
            const int32_t planeOutElems = planeOutH * vWOut;
            const int32_t cRel = st[S2D_PREV_C] - st[S2D_CACHED_CS];
            const uint32_t pf = cfg[S2C_PACK_FLAGS];
            const int32_t vKHW = static_cast<int32_t>((pf >> 1) & 0xFFU) * static_cast<int32_t>((pf >> 9) & 0xFFU);
            const int32_t foldBias = (HAS_BIAS && (sizeof(T) == 2) && (vKHW <= 64)) ? 1 : 0;

            st[S2D_T_PLH] = planeOutH;
            st[S2D_T_PLOUT] = planeOutElems;
            st[S2D_T_CREL] = cRel;
            st[S2D_T_FOLDBIAS] = foldBias;

            wait_flag(PIPE_MTE2, PIPE_V, ev);
            wait_flag(PIPE_MTE3, PIPE_V, ev);

            __ubuf__ T* const yBuf = UbPtr<T>((prevSlot == 0U) ? cfg[S2C_Y0_OFF] : cfg[S2C_Y1_OFF]);
            __ubuf__ float* const accBuf = (sizeof(T) == 2)
                ? UbPtr<float>(cfg[S2C_ACC_OFF])
                : reinterpret_cast<__ubuf__ float*>(yBuf);

            set_mask_count();
            if (curHIn <= 0) {
                set_vector_mask(0, static_cast<uint64_t>(curH * vWOut));
                if constexpr (HAS_BIAS) {
                    float curBias = UbPtr<float>(cfg[S2C_B_OFF])[cRel];
                    if constexpr (sizeof(T) == 2) {
                        vector_dup(accBuf, curBias, 1, 1, 1, 8, 0);
                        pipe_barrier(PIPE_V);
                        vconv_f322f16r(yBuf, accBuf, 1, 1, 1, 4, 8);
                    } else {
                        vector_dup(yBuf, curBias, 1, 1, 1, 8, 0);
                    }
                } else {
                    vector_dup(yBuf, static_cast<T>(0), 1, 1, 1, 8, 0);
                }
                set_flag(PIPE_V, PIPE_MTE2, ev);
            } else {
                if (curB == 1 && curHIn != st[S2D_LAST_HIN]) {
                    const uint32_t gBytesF = static_cast<uint32_t>(2 * vWOut) * 4U;
                    const int32_t nEven = (curHIn + 1) >> 1;
                    const int32_t nOdd = curHIn >> 1;
                    __ubuf__ float* const xEO = UbPtr<float>(cfg[S2C_XEVEN_OFF] + 32U + gBytesF);
                    __ubuf__ float* const xOdd = xEO + (nEven + 2) * vWOut;
                    __ubuf__ float* const shEven = UbPtr<float>(cfg[S2C_XSHIFT_OFF] + 32U + gBytesF);
                    set_vector_mask(0, static_cast<uint64_t>(2 * vWOut));
                    vector_dup(xEO + nEven * vWOut, 0.0f, 1, 1, 1, 8, 0);
                    vector_dup(xOdd + nOdd * vWOut, 0.0f, 1, 1, 1, 8, 0);
                    vector_dup(shEven + (nEven + 2 + nOdd) * vWOut, 0.0f, 1, 1, 1, 8, 0);
                    st[S2D_LAST_HIN] = curHIn;
                }
                if (foldBias != 0) {
                    set_vector_mask(0, static_cast<uint64_t>(planeOutElems));
                    #pragma clang loop unroll(disable)
                    for (int32_t ch = 0; ch < curB; ++ch) {
                        float initVal = 0.0f;
                        if constexpr (HAS_BIAS) initVal = UbPtr<float>(cfg[S2C_B_OFF])[cRel + ch];
                        vector_dup(accBuf + ch * planeOutElems, initVal, 1, 1, 1, 8, 0);
                    }
                } else {
                    set_vector_mask(0, static_cast<uint64_t>(curH * vWOut));
                    vector_dup(accBuf, 0.0f, 1, 1, 1, 8, 0);
                }
                pipe_barrier(PIPE_V);
            }
        }

        if (st[S2D_PREV_CURHIN] > 0) {
            const int32_t nPasses = static_cast<int32_t>((cfg[S2C_PACK_FLAGS] >> 9) & 0xFFU);
            #pragma clang loop unroll(disable)
            for (int32_t pass = 0; pass < nPasses; ++pass) {
                const uint32_t prevSlot = static_cast<uint32_t>(st[S2D_PREV_SLOT]);
                const event_t ev = (prevSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
                const uint32_t pf = cfg[S2C_PACK_FLAGS];
                const int32_t vKW = static_cast<int32_t>((pf >> 9) & 0xFFU);
                const int32_t vPad = static_cast<int32_t>((pf >> 17) & 0x1FU);
                const int32_t curB = st[S2D_PREV_B];
                const int32_t curHIn = st[S2D_PREV_CURHIN];
                const int32_t vWOut = static_cast<int32_t>(cfg[S2C_WOUT]);
                const uint32_t gBytesF = static_cast<uint32_t>(2 * vWOut) * 4U;
                const int32_t midG = (curB == 1) ? 2 : 0;
                const int32_t nEven = (curHIn + 1) >> 1;
                const int32_t nOdd = curHIn >> 1;
                __ubuf__ float* const xShift = UbPtr<float>(cfg[S2C_XSHIFT_OFF] + 32U + gBytesF);
                __ubuf__ float* const shEven = xShift;
                __ubuf__ float* const shOdd = xShift + (nEven + midG) * vWOut;
                __ubuf__ float* const xEO = UbPtr<float>(cfg[S2C_XEVEN_OFF] + 32U + gBytesF);
                __ubuf__ float* const xOdd = xEO + (nEven + midG) * vWOut;
                __ubuf__ float* pEven = shEven;
                __ubuf__ float* pOdd = shOdd;
                int32_t kwCol = 0;

                if (pass == 0 || pass == 3) {
                    const uint32_t inElems = static_cast<uint32_t>(curHIn * static_cast<int32_t>(cfg[S2C_W]));
                    __ubuf__ T* const xData = UbPtr<T>((prevSlot == 0U) ? cfg[S2C_X0_OFF] : cfg[S2C_X1_OFF]);
                    if constexpr (sizeof(T) == 2) {
                        __ubuf__ half* const tmpF16 = reinterpret_cast<__ubuf__ half*>(xEO);
                        DavReducePattern<half>(tmpF16, xData, inElems, (pass == 0) ? 1U : 2U);
                        pipe_barrier(PIPE_V);
                        if (pass == 3) set_flag(PIPE_V, PIPE_MTE2, ev);
                        set_mask_count();
                        set_vector_mask(0, static_cast<uint64_t>(curHIn * vWOut));
                        vconv_f162f32(xShift, tmpF16, 1, 1, 1, 8, 4);
                        pipe_barrier(PIPE_V);
                    } else {
                        DavReducePattern<float>(xShift, reinterpret_cast<__ubuf__ float*>(xData), inElems, (pass == 0) ? 1U : 2U);
                        pipe_barrier(PIPE_V);
                        if (pass == 3) set_flag(PIPE_V, PIPE_MTE2, ev);
                    }
                    const uint16_t rowBlksF = static_cast<uint16_t>(vWOut >> 3);
                    DavUbToUb<float>(xEO, xShift, static_cast<uint16_t>(nEven), rowBlksF, (nEven > 1) ? rowBlksF : 0U, 0U);
                    if (nOdd > 0) {
                        DavUbToUb<float>(xOdd, xShift + vWOut, static_cast<uint16_t>(nOdd), rowBlksF, (nOdd > 1) ? rowBlksF : 0U, 0U);
                    }
                    pipe_barrier(PIPE_V);
                    pEven = xEO;
                    pOdd = xOdd;
                    kwCol = (pass == 0) ? vPad : (vPad + 1);
                } else {
                    const bool isLeft = (pass == 2) || (vKW == 7 && pass == 4);
                    const bool isP6 = (pass == 6);
                    __ubuf__ float* const dstE = isP6 ? xEO : shEven;
                    __ubuf__ float* const dstO = isP6 ? xOdd : shOdd;
                    __ubuf__ float* const srcE = isP6 ? (shEven - 8) : (isLeft ? xEO : (xEO - 8));
                    __ubuf__ void* const mPtr = UbPtr<void>(isLeft ? cfg[S2C_MASKSHIFTL_OFF] : cfg[S2C_MASKSHIFTR_OFF]);
                    const uint32_t extra = isLeft ? 1U : 7U;
                    DavGatherMask<float>(dstE, srcE, mPtr, static_cast<uint32_t>((curHIn + midG) * vWOut) + extra);
                    pipe_barrier(PIPE_V);
                    __ubuf__ uint16_t* const amPtr = UbPtr<uint16_t>(isLeft ? cfg[S2C_ANDMASKR_OFF] : cfg[S2C_ANDMASK_OFF]);
                    S2ApplyVandBorder32B<float>(dstE, curHIn + midG, vWOut, amPtr, isLeft);
                    pipe_barrier(PIPE_V);
                    pEven = dstE;
                    pOdd = dstO;
                    kwCol = isP6 ? 0 : (isLeft ? ((pass == 2) ? (vPad + 2) : 6) : ((pass == 1) ? (vPad - 2) : (vPad - 1)));
                }

                const int32_t vKH = static_cast<int32_t>((pf >> 1) & 0xFFU);
                const int32_t vKHW = vKH * vKW;
                const int32_t planeOutH = st[S2D_T_PLH];
                const int32_t planeOutElems = st[S2D_T_PLOUT];
                const int32_t oh0 = st[S2D_PREV_OH0];
                const int32_t ihBeg = st[S2D_PREV_IHBEG];
                const int32_t vH = static_cast<int32_t>(cfg[S2C_H]);
                __ubuf__ T* const wBase = UbPtr<T>(cfg[S2C_W_OFF]) + st[S2D_T_CREL] * vKHW;
                __ubuf__ float* const accBuf = (sizeof(T) == 2)
                    ? UbPtr<float>(cfg[S2C_ACC_OFF])
                    : reinterpret_cast<__ubuf__ float*>(UbPtr<T>((prevSlot == 0U) ? cfg[S2C_Y0_OFF] : cfg[S2C_Y1_OFF]));

                set_mask_count();
                if (curB == 1) {
                    const int32_t rBase = oh0 * 2 - vPad - ihBeg;
                    __ubuf__ float* const pA = ((rBase & 1) == 0) ? pEven : pOdd;
                    __ubuf__ float* const pB = ((rBase & 1) == 0) ? pOdd : pEven;
                    const int32_t r0Half = rBase >> 1;
                    const int32_t r1Half = (rBase + 1) >> 1;
                    if (planeOutElems >= 2048 && (planeOutElems & 15) == 0) {
                        const int32_t hA = planeOutElems >> 1;
                        set_vector_mask(0, static_cast<uint64_t>(hA));
                        #pragma clang loop unroll(disable)
                        for (int32_t kh = 0; kh < vKH; ++kh) {
                            __ubuf__ float* const sPtr = (((kh & 1) == 0) ? (pA + (r0Half + (kh >> 1)) * vWOut)
                                                                          : (pB + (r1Half + (kh >> 1)) * vWOut));
                            float wVal = static_cast<float>(wBase[kh * vKW + kwCol]);
                            vaxpy(accBuf,      sPtr,      wVal, 1, 1, 1, 8, 8);
                            vaxpy(accBuf + hA, sPtr + hA, wVal, 1, 1, 1, 8, 8);
                        }
                        pipe_barrier(PIPE_V);
                    } else {
                        set_vector_mask(0, static_cast<uint64_t>(planeOutElems));
                        #pragma clang loop unroll(disable)
                        for (int32_t kh = 0; kh < vKH; ++kh) {
                            __ubuf__ float* const sPtr = (((kh & 1) == 0) ? (pA + (r0Half + (kh >> 1)) * vWOut)
                                                                          : (pB + (r1Half + (kh >> 1)) * vWOut));
                            float wVal = static_cast<float>(wBase[kh * vKW + kwCol]);
                            vaxpy(accBuf, sPtr, wVal, 1, 1, 1, 8, 8);
                            pipe_barrier(PIPE_V);
                        }
                    }
                } else {
                    int32_t lastM = -1;
                    #pragma clang loop unroll(disable)
                    for (int32_t kh = 0; kh < vKH; ++kh) {
                        const int32_t base = oh0 * 2 + kh - vPad;
                        const int32_t ohBeg = (base >= 0) ? 0 : ((-base + 1) >> 1);
                        int32_t ohEnd = (vH - 1 - base < 0) ? 0 : (((vH - 1 - base) >> 1) + 1);
                        if (ohEnd > planeOutH) ohEnd = planeOutH;
                        if (ohBeg >= ohEnd) continue;
                        const int32_t r0 = base + ohBeg * 2 - ihBeg;
                        const int32_t cnt = (ohEnd - ohBeg) * vWOut;
                        if (cnt != lastM) {
                            set_vector_mask(0, static_cast<uint64_t>(cnt));
                            lastM = cnt;
                        }
                        __ubuf__ float* const sPtr = (((r0 & 1) == 0) ? pEven : pOdd) + (r0 >> 1) * vWOut;
                        const int32_t wTapOff = kh * vKW + kwCol;
                        const int32_t dstOff = ohBeg * vWOut;
                        #pragma clang loop unroll(disable)
                        for (int32_t ch = 0; ch < curB; ++ch) {
                            float wVal = static_cast<float>(wBase[ch * vKHW + wTapOff]);
                            vaxpy(accBuf + ch * planeOutElems + dstOff, sPtr + ch * planeOutElems, wVal, 1, 1, 1, 8, 8);
                        }
                        pipe_barrier(PIPE_V);
                    }
                }
            }

            // Direct Epilogue (ZERO yPack!)
            {
                const uint32_t prevSlot = static_cast<uint32_t>(st[S2D_PREV_SLOT]);
                const int32_t curB = st[S2D_PREV_B];
                const int32_t curH = st[S2D_PREV_CURH];
                const int32_t vWOut = static_cast<int32_t>(cfg[S2C_WOUT]);
                const int32_t planeOutElems = st[S2D_T_PLOUT];
                const int32_t cRel = st[S2D_T_CREL];
                __ubuf__ T* const yBuf = UbPtr<T>((prevSlot == 0U) ? cfg[S2C_Y0_OFF] : cfg[S2C_Y1_OFF]);

                set_mask_count();
                if constexpr (sizeof(T) == 2) {
                    __ubuf__ float* const accBuf = UbPtr<float>(cfg[S2C_ACC_OFF]);
                    if constexpr (HAS_BIAS) {
                        if (st[S2D_T_FOLDBIAS] == 0) {
                            set_vector_mask(0, static_cast<uint64_t>(planeOutElems));
                            #pragma clang loop unroll(disable)
                            for (int32_t ch = 0; ch < curB; ++ch) {
                                float curBias = UbPtr<float>(cfg[S2C_B_OFF])[cRel + ch];
                                vadds(accBuf + ch * planeOutElems, accBuf + ch * planeOutElems, curBias, 1, 1, 1, 8, 8);
                            }
                            pipe_barrier(PIPE_V);
                        }
                    }
                    set_vector_mask(0, static_cast<uint64_t>(curH * vWOut));
                    vconv_f322f16r(yBuf, accBuf, 1, 1, 1, 4, 8);
                } else if constexpr (HAS_BIAS) {
                    set_vector_mask(0, static_cast<uint64_t>(planeOutElems));
                    #pragma clang loop unroll(disable)
                    for (int32_t ch = 0; ch < curB; ++ch) {
                        float curBias = UbPtr<float>(cfg[S2C_B_OFF])[cRel + ch];
                        vadds(yBuf + ch * planeOutElems, yBuf + ch * planeOutElems, curBias, 1, 1, 1, 8, 8);
                    }
                }
            }
        }

        {
            const uint32_t prevSlot = static_cast<uint32_t>(st[S2D_PREV_SLOT]);
            const event_t ev = (prevSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
            set_flag(PIPE_V, PIPE_MTE3, ev);
            wait_flag(PIPE_V, PIPE_MTE3, ev);
            const int32_t curH = st[S2D_PREV_CURH];
            const int32_t vWOut = static_cast<int32_t>(cfg[S2C_WOUT]);
            const int64_t gmOutOff = (static_cast<int64_t>(s64[S2U64_PREV_NC]) * static_cast<int32_t>(cfg[S2C_HOUT]) + st[S2D_PREV_OH0]) * vWOut;
            __gm__ T* const yDst = reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(s64[S2U64_Y])) + gmOutOff;
            __ubuf__ T* const yBuf = UbPtr<T>((prevSlot == 0U) ? cfg[S2C_Y0_OFF] : cfg[S2C_Y1_OFF]);
            const uint32_t outBytes = static_cast<uint32_t>(curH * vWOut * elemBytes);
            if (((outBytes & 31U) == 0U) && ((reinterpret_cast<uintptr_t>(yDst) & 31U) == 0U)) {
                DavUbToGm<T>(yDst, yBuf, 1U, static_cast<uint16_t>(outBytes >> 5), 0U, 0U);
            } else {
                DavUbToGmPad<T>(yDst, yBuf, 1U, outBytes, 0U, 0U);
            }
            set_flag(PIPE_MTE3, PIPE_V, ev);
        }

        if (!issuedNext) break;
        s64[S2U64_PREV_NC] = s64[S2U64_NEXT_NC];
        st[S2D_PREV_B] = st[S2D_NEXT_B];
        st[S2D_PREV_C] = st[S2D_NEXT_C];
        st[S2D_PREV_OH0] = st[S2D_NEXT_OH0];
        st[S2D_PREV_CURH] = st[S2D_NEXT_CURH];
        st[S2D_PREV_IHBEG] = st[S2D_NEXT_IHBEG];
        st[S2D_PREV_CURHIN] = st[S2D_NEXT_CURHIN];
        st[S2D_PREV_SLOT] = st[S2D_PREV_SLOT] ^ 1;
    }

    set_mask_norm();
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
}

#else

template <typename T, bool HAS_BIAS>
__aicore__ inline void RunGatherMaskS2(
    GM_ADDR xAddr, GM_ADDR wAddr, GM_ADDR bAddr, GM_ADDR yAddr,
    TilingPtr td, int64_t taskStart, int64_t myTasks)
{
    const int32_t C = td->C, H = td->H, W = td->W, kH = td->kH, kW = td->kW;
    const int32_t H_out = td->HOut, W_out = td->WOut, pad = td->pad, dilation = td->dilation;
    const int32_t hBlocksPerPlane = td->hSplits;
    const int32_t baseH = H_out / hBlocksPerPlane, remH = H_out % hBlocksPerPlane;
    __gm__ T* const xGM = reinterpret_cast<__gm__ T*>(xAddr);
    __gm__ T* const wGM = reinterpret_cast<__gm__ T*>(wAddr);
    __gm__ float* const bGM = reinterpret_cast<__gm__ float*>(bAddr);
    __gm__ T* const yGM = reinterpret_cast<__gm__ T*>(yAddr);
    for (int64_t t = 0; t < myTasks; ++t) {
        const int64_t taskIdx = taskStart + t;
        const int64_t nc = taskIdx / hBlocksPerPlane;
        const int32_t hb = static_cast<int32_t>(taskIdx % hBlocksPerPlane);
        const int32_t c = static_cast<int32_t>(nc % C);
        const int32_t ohStart = (hb < remH) ? (hb * (baseH + 1)) : (remH * (baseH + 1) + (hb - remH) * baseH);
        const int32_t ohEnd = ohStart + ((hb < remH) ? (baseH + 1) : baseH);
        for (int32_t oh = ohStart; oh < ohEnd; ++oh) {
            for (int32_t ow = 0; ow < W_out; ++ow) {
                float acc = 0.0f;
                for (int32_t kh = 0; kh < kH; ++kh) {
                    const int32_t ih = oh * 2 + kh * dilation - pad;
                    if (ih < 0 || ih >= H) continue;
                    for (int32_t kw = 0; kw < kW; ++kw) {
                        const int32_t iw = ow * 2 + kw * dilation - pad;
                        if (iw < 0 || iw >= W) continue;
                        acc += static_cast<float>(xGM[(nc * H + ih) * W + iw]) * static_cast<float>(wGM[(c * kH + kh) * kW + kw]);
                    }
                }
                if constexpr (HAS_BIAS) acc += bGM[c];
                yGM[(nc * H_out + oh) * W_out + ow] = static_cast<T>(acc);
            }
        }
    }
}

template <typename T, bool HAS_BIAS>
__aicore__ inline void RunS2Contig(
    GM_ADDR xAddr, GM_ADDR wAddr, GM_ADDR bAddr, GM_ADDR yAddr,
    TilingPtr td, int64_t taskStart, int64_t myTasks)
{
    RunGatherMaskS2<T, HAS_BIAS>(xAddr, wAddr, bAddr, yAddr, td, taskStart, myTasks);
}

#endif

} // namespace NsDepthwiseConv2D
#endif // DEPTHWISECONV2D_S2_H
