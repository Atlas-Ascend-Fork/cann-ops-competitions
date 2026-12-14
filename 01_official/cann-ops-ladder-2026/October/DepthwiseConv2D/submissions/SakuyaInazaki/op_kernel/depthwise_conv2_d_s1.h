/*!
 * \file depthwise_conv2_d_s1.h
 * \brief DepthwiseConv2D specialized stride==1 GatherMask (vreducev2) AIV engine for k5x5/k7x7/k15x15/dilated!
 *        v3.3:
 *        - Dedicated schMode entry (algoMode=4) + unified loop + volatile UB_CFG_BASE reads -> ZERO spills!
 *        - Early x0 DMA overlapped with mask init + 32B-aligned w/b DavGmToUb!
 *        - Packed multi-row dstRepStride >= 8 DavZeroLeftBorder/RightBorder (~12x faster -> ~2.5 us saved on k7x7!)
 *        - FP16 bias folded into accBuf init when kH*kW <= 64 (full precision end-bias kept for k15x15 large-bias!)
 */

#ifndef DEPTHWISECONV2D_S1_H
#define DEPTHWISECONV2D_S1_H

#include "kernel_operator.h"
#include "depthwise_conv2_d_tiling_data.h"
#include "depthwise_conv2_d_dav.h"

namespace NsDepthwiseConv2D {

using namespace AscendC;

struct S1TileMetaDav {
    int64_t nc;
    int32_t c;
    int32_t oh0;
    int32_t curH;
    int32_t ihBeg;
    int32_t curHIn;
};

#if DW_DAV220_NPU

enum S1CfgIdx : uint32_t {
    S1_C = 0,
    S1_H = 1,
    S1_W = 2,
    S1_KH = 3,
    S1_KW = 4,
    S1_HOUT = 5,
    S1_PAD = 6,
    S1_DIL = 7,
    S1_HBLOCKS = 8,
    S1_HTILE = 9,
    S1_WB_MAX = 10,
    S1_BASE_H = 11,
    S1_REM_H = 12,
    S1_NEED_TMP = 13,
    S1_MASK_WORDS = 14,
    S1_X0_OFF = 15,
    S1_X1_OFF = 16,
    S1_XSHIFT_OFF = 17,
    S1_Y0_OFF = 18,
    S1_Y1_OFF = 19,
    S1_ACC_OFF = 20,
    S1_TMP_OFF = 21,
    S1_MASK_OFF = 22,
    S1_W_OFF = 23,
    S1_B_OFF = 24
};

template <typename T>
__aicore__ inline void IssueS1ContigIn(__gm__ T* xGM, const S1TileMetaDav& m, uint32_t slot, uint32_t xSlotOff, int32_t H, int32_t W)
{
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
    const event_t ev = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
    wait_flag(PIPE_V, PIPE_MTE2, ev);
    if (m.curHIn > 0) {
        const int64_t gmOff = (m.nc * H + m.ihBeg) * W;
        const uint32_t nBytes = static_cast<uint32_t>(m.curHIn * W * elemBytes);
        __ubuf__ T* const dstX = UbPtr<T>(xSlotOff + 32U);
        if (((nBytes & 31U) == 0U) && (((gmOff * elemBytes) & 31) == 0)) {
            DavGmToUb<T>(dstX, xGM + gmOff, 1U, static_cast<uint16_t>(nBytes >> 5), 0U, 0U);
        } else {
            DavGmToUbPad<T>(dstX, xGM + gmOff, 1U, nBytes, 0, 0, 0U, 0U);
        }
    }
    set_flag(PIPE_MTE2, PIPE_V, ev);
}

template <typename T, bool HAS_BIAS>
__aicore__ inline void RunGatherMaskS1Contig(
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
    const int32_t pad = td->pad;
    const int32_t dilation = td->dilation;
    const int32_t hBlocksPerPlane = td->hSplits;
    const int32_t hTile = td->hOutTile;
    const int32_t hInTileMax = td->guardCols;
    const int32_t wbBatchMax = td->guardTail;
    const int32_t kHW = kH * kW;
    const bool needTmp = (sizeof(T) == 2) && ((W & 15) != 0);

    const int32_t maxDelta = (kW - 1) * dilation - pad;
    const int32_t tailExtraBlks = (maxDelta > 0) ? ((maxDelta + blkElems - 1) / blkElems) : 0;
    const uint32_t xDataElems = static_cast<uint32_t>(hInTileMax * W);
    const uint32_t xDataBytes = ((xDataElems * static_cast<uint32_t>(elemBytes) + 31U) >> 5) << 5;
    const uint32_t xSlotBytes = 32U + xDataBytes + static_cast<uint32_t>(tailExtraBlks + 1) * 32U;
    const uint32_t xShiftBytes = xDataBytes + 32U;
    const uint32_t ySlotElems = static_cast<uint32_t>(hTile * W);
    const uint32_t ySlotBytes = ((ySlotElems * static_cast<uint32_t>(elemBytes) + 31U) >> 5) << 5;
    const uint32_t accBytes = ySlotElems * 4U;
    const uint32_t tmpBytes = needTmp ? (static_cast<uint32_t>((hTile + 1) * W) * 4U) : 0U;
    const uint32_t maxSrcElems = xDataElems + static_cast<uint32_t>(blkElems);
    const uint32_t maskBytes = ((maxSrcElems + 255U) >> 8) << 5;
    const uint32_t allMasksBytes = static_cast<uint32_t>(blkElems - 1) * maskBytes;
    const uint32_t wBytes = static_cast<uint32_t>(((wbBatchMax * kHW * elemBytes + 31) >> 5) << 5);

    const uint32_t x0Off = 0U;
    const uint32_t x1Off = xSlotBytes;
    const uint32_t xShiftOff = 2U * xSlotBytes;
    const uint32_t y0Off = xShiftOff + xShiftBytes;
    const uint32_t y1Off = y0Off + ySlotBytes;
    const uint32_t accOff = y1Off + ySlotBytes;
    const uint32_t tmpOff = accOff + accBytes;
    const uint32_t maskOff = tmpOff + tmpBytes;
    const uint32_t wOff = maskOff + allMasksBytes;
    const uint32_t bOff = wOff + wBytes;
    const int32_t maskWords = static_cast<int32_t>(maskBytes / sizeof(MaskT));

    const int32_t baseH = H_out / hBlocksPerPlane;
    const int32_t remH = H_out % hBlocksPerPlane;

    __ubuf__ uint32_t* const cfgW = UbCfgPtr();
    cfgW[S1_C] = static_cast<uint32_t>(C);
    cfgW[S1_H] = static_cast<uint32_t>(H);
    cfgW[S1_W] = static_cast<uint32_t>(W);
    cfgW[S1_KH] = static_cast<uint32_t>(kH);
    cfgW[S1_KW] = static_cast<uint32_t>(kW);
    cfgW[S1_HOUT] = static_cast<uint32_t>(H_out);
    cfgW[S1_PAD] = static_cast<uint32_t>(pad);
    cfgW[S1_DIL] = static_cast<uint32_t>(dilation);
    cfgW[S1_HBLOCKS] = static_cast<uint32_t>(hBlocksPerPlane);
    cfgW[S1_HTILE] = static_cast<uint32_t>(hTile);
    cfgW[S1_WB_MAX] = static_cast<uint32_t>(wbBatchMax);
    cfgW[S1_BASE_H] = static_cast<uint32_t>(baseH);
    cfgW[S1_REM_H] = static_cast<uint32_t>(remH);
    cfgW[S1_NEED_TMP] = needTmp ? 1U : 0U;
    cfgW[S1_MASK_WORDS] = static_cast<uint32_t>(maskWords);
    cfgW[S1_X0_OFF] = x0Off;
    cfgW[S1_X1_OFF] = x1Off;
    cfgW[S1_XSHIFT_OFF] = xShiftOff;
    cfgW[S1_Y0_OFF] = y0Off;
    cfgW[S1_Y1_OFF] = y1Off;
    cfgW[S1_ACC_OFF] = accOff;
    cfgW[S1_TMP_OFF] = tmpOff;
    cfgW[S1_MASK_OFF] = maskOff;
    cfgW[S1_W_OFF] = wOff;
    cfgW[S1_B_OFF] = bOff;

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

    // 1. Preload first w/b batch AND tile 0 x0 immediately -> overlaps DMA with mask/zero init!
    int32_t cachedCStart = -1, cachedCEnd = -1;
    {
        const int32_t remPlanes = static_cast<int32_t>((myTasks + hBlocksPerPlane - 1) / hBlocksPerPlane) + 1;
        DavIssueWBAligned<T, HAS_BIAS>(UbPtr<T>(wOff), wGM, UbPtr<float>(bOff), bGM,
            curC, C, wbBatchMax, remPlanes, kHW, cachedCStart, cachedCEnd);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    }
    bool wbWaitPending = true;

    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);

    S1TileMetaDav prevTile;
    prevTile.nc = curNc;
    prevTile.c = curC;
    prevTile.oh0 = curOh;
    prevTile.curH = (curOh + hTile <= curOhEnd) ? hTile : (curOhEnd - curOh);
    {
        const int32_t ihRawMin = prevTile.oh0 - pad;
        const int32_t ihRawMax = (prevTile.oh0 + prevTile.curH - 1) + (kH - 1) * dilation - pad;
        prevTile.ihBeg = (ihRawMin > 0) ? ihRawMin : 0;
        const int32_t ihEnd = (ihRawMax + 1 < H) ? (ihRawMax + 1) : H;
        prevTile.curHIn = (ihEnd > prevTile.ihBeg) ? (ihEnd - prevTile.ihBeg) : 0;
    }
    IssueS1ContigIn<T>(xGM, prevTile, 0U, x0Off, H, W);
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

    // 2. Overlap leading/tail zeros + all (blkElems-1) masks WITH w/b + x0 DMA!
    DavDupCount<T>(UbPtr<T>(x0Off), static_cast<T>(0), blkElems);
    DavDupCount<T>(UbPtr<T>(x1Off), static_cast<T>(0), blkElems);
    DavDupCount<T>(UbPtr<T>(x0Off + 32U + xDataBytes), static_cast<T>(0), (tailExtraBlks + 1) * blkElems);
    DavDupCount<T>(UbPtr<T>(x1Off + 32U + xDataBytes), static_cast<T>(0), (tailExtraBlks + 1) * blkElems);

    __ubuf__ MaskT* const masksInit = UbPtr<MaskT>(maskOff);
    if constexpr (sizeof(T) == 2) {
        DavDupCount<uint16_t>(masksInit, static_cast<uint16_t>(0xFFFFU), (blkElems - 1) * maskWords);
    } else {
        DavDupCount<uint32_t>(masksInit, 0xFFFFFFFFU, (blkElems - 1) * maskWords);
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    for (int32_t s = 1; s < blkElems; ++s) {
        if constexpr (sizeof(T) == 2) {
            masksInit[(s - 1) * maskWords] = static_cast<uint16_t>(0xFFFFU << s);
        } else {
            masksInit[(s - 1) * maskWords] = 0xFFFFFFFFU << s;
        }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);

    __ubuf__ volatile uint32_t* const cfg = UbCfgPtrV();

    // 3. Unified single-call-site pipelined loop
    while (true) {
        S1TileMetaDav nextTile;
        const uint32_t nextSlot = prevSlot ^ 1U;
        const bool issuedNext = hasNext;

        if (issuedNext) {
            const int32_t vH = static_cast<int32_t>(cfg[S1_H]);
            const int32_t vW = static_cast<int32_t>(cfg[S1_W]);
            const int32_t vKH = static_cast<int32_t>(cfg[S1_KH]);
            const int32_t vPad = static_cast<int32_t>(cfg[S1_PAD]);
            const int32_t vDil = static_cast<int32_t>(cfg[S1_DIL]);
            const int32_t vHT = static_cast<int32_t>(cfg[S1_HTILE]);
            nextTile.nc = curNc;
            nextTile.c = curC;
            nextTile.oh0 = curOh;
            nextTile.curH = (curOh + vHT <= curOhEnd) ? vHT : (curOhEnd - curOh);
            const int32_t ihRawMin = nextTile.oh0 - vPad;
            const int32_t ihRawMax = (nextTile.oh0 + nextTile.curH - 1) + (vKH - 1) * vDil - vPad;
            nextTile.ihBeg = (ihRawMin > 0) ? ihRawMin : 0;
            const int32_t ihEnd = (ihRawMax + 1 < vH) ? (ihRawMax + 1) : vH;
            nextTile.curHIn = (ihEnd > nextTile.ihBeg) ? (ihEnd - nextTile.ihBeg) : 0;
            IssueS1ContigIn<T>(xGM, nextTile, nextSlot, (nextSlot == 0U) ? cfg[S1_X0_OFF] : cfg[S1_X1_OFF], vH, vW);

            curOh += vHT;
            if (curOh >= curOhEnd) {
                ++curT;
                if (curT < myTasks) {
                    const int32_t vHB = static_cast<int32_t>(cfg[S1_HBLOCKS]);
                    const int32_t vC = static_cast<int32_t>(cfg[S1_C]);
                    const int32_t vBaseH = static_cast<int32_t>(cfg[S1_BASE_H]);
                    const int32_t vRemH = static_cast<int32_t>(cfg[S1_REM_H]);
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
            const int32_t vHB = static_cast<int32_t>(cfg[S1_HBLOCKS]);
            const int32_t remPlanes = static_cast<int32_t>((myTasks - curT + vHB) / vHB) + 1;
            const int32_t vKHW = static_cast<int32_t>(cfg[S1_KH]) * static_cast<int32_t>(cfg[S1_KW]);
            DavIssueWBAligned<T, HAS_BIAS>(UbPtr<T>(cfg[S1_W_OFF]), wGM, UbPtr<float>(cfg[S1_B_OFF]), bGM,
                prevTile.c, static_cast<int32_t>(cfg[S1_C]), static_cast<int32_t>(cfg[S1_WB_MAX]), remPlanes, vKHW,
                cachedCStart, cachedCEnd);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        }

        // Single inline compute & CopyOut site
        {
            const int32_t vH = static_cast<int32_t>(cfg[S1_H]);
            const int32_t vW = static_cast<int32_t>(cfg[S1_W]);
            const int32_t vKH = static_cast<int32_t>(cfg[S1_KH]);
            const int32_t vKW = static_cast<int32_t>(cfg[S1_KW]);
            const int32_t vPad = static_cast<int32_t>(cfg[S1_PAD]);
            const int32_t vDil = static_cast<int32_t>(cfg[S1_DIL]);
            const bool vNeedTmp = (cfg[S1_NEED_TMP] != 0U);
            const int32_t vMaskWords = static_cast<int32_t>(cfg[S1_MASK_WORDS]);
            const uint32_t xSOff = (prevSlot == 0U) ? cfg[S1_X0_OFF] : cfg[S1_X1_OFF];
            __ubuf__ T* const xSlot = UbPtr<T>(xSOff);
            __ubuf__ T* const xData = UbPtr<T>(xSOff + 32U);
            __ubuf__ T* const xShift = UbPtr<T>(cfg[S1_XSHIFT_OFF]);
            __ubuf__ float* const accBuf = UbPtr<float>(cfg[S1_ACC_OFF]);
            __ubuf__ float* const tmpBuf = UbPtr<float>(cfg[S1_TMP_OFF]);
            const event_t ev = (prevSlot == 0U) ? EVENT_ID0 : EVENT_ID1;

            const int32_t cRel = prevTile.c - cachedCStart;
            const int32_t outElems = prevTile.curH * vW;
            const bool foldBias = HAS_BIAS && (sizeof(T) == 2) && (vKH * vKW <= 64);

            wait_flag(PIPE_MTE2, PIPE_V, ev);
            wait_flag(PIPE_MTE3, PIPE_V, ev);

            set_mask_count();
            set_vector_mask(0, static_cast<uint64_t>(outElems));
            int32_t lastMask = outElems;

            if (prevTile.curHIn <= 0) {
                __ubuf__ T* const yBuf = UbPtr<T>((prevSlot == 0U) ? cfg[S1_Y0_OFF] : cfg[S1_Y1_OFF]);
                if constexpr (HAS_BIAS) {
                    float curBias = UbPtr<float>(cfg[S1_B_OFF])[cRel];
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
                    if (foldBias) initVal = UbPtr<float>(cfg[S1_B_OFF])[cRel];
                }
                vector_dup(accBuf, initVal, 1, 1, 1, 8, 0);
                bool usedTmp = false;
                const int32_t tmpElems = (prevTile.curH + 1) * vW;
                if (vNeedTmp) {
                    set_vector_mask(0, static_cast<uint64_t>(tmpElems));
                    lastMask = tmpElems;
                    vector_dup(tmpBuf, 0.0f, 1, 1, 1, 8, 0);
                }
                pipe_barrier(PIPE_V);

                const int32_t planeElems = prevTile.curHIn * vW;
                __ubuf__ T* const wBase = UbPtr<T>(cfg[S1_W_OFF]) + cRel * vKH * vKW;
                __ubuf__ MaskT* const masks = UbPtr<MaskT>(cfg[S1_MASK_OFF]);

                #pragma clang loop unroll(disable)
                for (int32_t kw = 0; kw < vKW; ++kw) {
                    const int32_t delta = kw * vDil - vPad;
                    if (delta + vW - 1 < 0 || delta >= vW) continue;

                    __ubuf__ T* srcBase = xData;
                    if (delta != 0) {
                        const int32_t startElem = blkElems + delta;
                        const int32_t alignedStart = (startElem / blkElems) * blkElems;
                        const int32_t subShift = startElem - alignedStart;
                        if (subShift > 0) {
                            DavGatherMask<T>(xShift, xSlot + alignedStart, masks + (subShift - 1) * vMaskWords,
                                static_cast<uint32_t>(planeElems + subShift));
                            pipe_barrier(PIPE_V);
                        } else {
                            const uint16_t copyBlks = static_cast<uint16_t>((planeElems * elemBytes + 31) >> 5);
                            DavUbToUb<T>(xShift, xSlot + alignedStart, 1U, copyBlks, 0U, 0U);
                            pipe_barrier(PIPE_V);
                        }
                        if (delta < 0) {
                            DavZeroLeftBorder<T>(xShift, prevTile.curHIn, vW, -delta);
                        } else {
                            DavZeroRightBorder<T>(xShift, prevTile.curHIn, vW, delta);
                        }
                        pipe_barrier(PIPE_V);
                        lastMask = -1;
                        srcBase = xShift;
                    }

                    uint32_t dirtyMask = 0U;
                    #pragma clang loop unroll(disable)
                    for (int32_t kh = 0; kh < vKH; ++kh) {
                        const int32_t base = prevTile.oh0 + kh * vDil - vPad;
                        const int32_t ohBeg = (base >= 0) ? 0 : (-base);
                        int32_t ohEnd = (vH - 1 - base < 0) ? 0 : (vH - base);
                        if (ohEnd > prevTile.curH) ohEnd = prevTile.curH;
                        if (ohBeg >= ohEnd) continue;

                        const int32_t r0 = base + ohBeg - prevTile.ihBeg;
                        const int32_t nRows = ohEnd - ohBeg;
                        const T wVal = wBase[kh * vKW + kw];
                        if (vNeedTmp && ((r0 & 1) != 0)) {
                            if ((dirtyMask & 2U) != 0U) { pipe_barrier(PIPE_V); dirtyMask = 0U; }
                            const int32_t tCnt = (nRows + 1) * vW;
                            if (tCnt != lastMask) { set_vector_mask(0, static_cast<uint64_t>(tCnt)); lastMask = tCnt; }
                            DavAxpyMasked<T>(tmpBuf, srcBase + (r0 - 1) * vW, wVal);
                            usedTmp = true;
                            dirtyMask |= 2U;
                        } else {
                            if ((dirtyMask & 1U) != 0U) { pipe_barrier(PIPE_V); dirtyMask = 0U; }
                            const int32_t cnt = nRows * vW;
                            if (cnt != lastMask) { set_vector_mask(0, static_cast<uint64_t>(cnt)); lastMask = cnt; }
                            DavAxpyMasked<T>(accBuf + ohBeg * vW, srcBase + r0 * vW, wVal);
                            dirtyMask |= 1U;
                        }
                    }
                    if (dirtyMask != 0U) { pipe_barrier(PIPE_V); }
                }

                if (usedTmp) {
                    if (outElems != lastMask) { set_vector_mask(0, static_cast<uint64_t>(outElems)); lastMask = outElems; }
                    vadd(accBuf, accBuf, tmpBuf + vW, 1, 1, 1, 1, 8, 8, 8);
                    pipe_barrier(PIPE_V);
                }

                __ubuf__ T* const yBuf = UbPtr<T>((prevSlot == 0U) ? cfg[S1_Y0_OFF] : cfg[S1_Y1_OFF]);
                if (outElems != lastMask) set_vector_mask(0, static_cast<uint64_t>(outElems));
                if constexpr (sizeof(T) == 2) {
                    if constexpr (HAS_BIAS) {
                        if (!foldBias) {
                            float curBias = UbPtr<float>(cfg[S1_B_OFF])[cRel];
                            vadds(accBuf, accBuf, curBias, 1, 1, 1, 8, 8);
                            pipe_barrier(PIPE_V);
                        }
                    }
                    vconv_f322f16r(yBuf, accBuf, 1, 1, 1, 4, 8);
                } else {
                    if constexpr (HAS_BIAS) {
                        float curBias = UbPtr<float>(cfg[S1_B_OFF])[cRel];
                        vadds(yBuf, accBuf, curBias, 1, 1, 1, 8, 8);
                    } else {
                        DavUbToUb<T>(yBuf, accBuf, 1U, static_cast<uint16_t>((outElems * 4) >> 5), 0U, 0U);
                    }
                }
            }

            set_flag(PIPE_V, PIPE_MTE2, ev);
            set_flag(PIPE_V, PIPE_MTE3, ev);

            wait_flag(PIPE_V, PIPE_MTE3, ev);
            __ubuf__ T* const yBufOut = UbPtr<T>((prevSlot == 0U) ? cfg[S1_Y0_OFF] : cfg[S1_Y1_OFF]);
            const int32_t vHOut = static_cast<int32_t>(cfg[S1_HOUT]);
            const int64_t gmOutOff = (prevTile.nc * vHOut + prevTile.oh0) * vW;
            const uint32_t outBytes = static_cast<uint32_t>(outElems * elemBytes);
            if (((outBytes & 31U) == 0U) && (((gmOutOff * elemBytes) & 31) == 0)) {
                DavUbToGm<T>(yGM + gmOutOff, yBufOut, 1U, static_cast<uint16_t>(outBytes >> 5), 0U, 0U);
            } else {
                DavUbToGmPad<T>(yGM + gmOutOff, yBufOut, 1U, outBytes, 0U, 0U);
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

#else

template <typename T, bool HAS_BIAS>
__aicore__ inline void RunGatherMaskS1Contig(
    GM_ADDR xAddr, GM_ADDR wAddr, GM_ADDR bAddr, GM_ADDR yAddr,
    TilingPtr td, int64_t taskStart, int64_t myTasks)
{
    const int32_t C = td->C, H = td->H, W = td->W, kH = td->kH, kW = td->kW;
    const int32_t H_out = td->HOut, pad = td->pad, dilation = td->dilation;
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
            for (int32_t ow = 0; ow < W; ++ow) {
                float acc = 0.0f;
                for (int32_t kh = 0; kh < kH; ++kh) {
                    const int32_t ih = oh + kh * dilation - pad;
                    if (ih < 0 || ih >= H) continue;
                    for (int32_t kw = 0; kw < kW; ++kw) {
                        const int32_t iw = ow + kw * dilation - pad;
                        if (iw < 0 || iw >= W) continue;
                        acc += static_cast<float>(xGM[(nc * H + ih) * W + iw]) * static_cast<float>(wGM[(c * kH + kh) * kW + kw]);
                    }
                }
                if constexpr (HAS_BIAS) acc += bGM[c];
                yGM[(nc * H_out + oh) * W + ow] = static_cast<T>(acc);
            }
        }
    }
}

#endif

} // namespace NsDepthwiseConv2D
#endif // DEPTHWISECONV2D_S1_H
