/*!
 * \file depthwise_conv2_d_s1_1d.h
 * \brief DepthwiseConv2D v2 100%-general 1D-DMA FP32-Cast vreducev2-Shift Multi-Plane VAXPY Engine (S1_1D_VAXPY).
 *        v2 Breakthroughs (proven from B3 msopprof):
 *        1. Zero-STI Log2-Doubling Vector colMask Init (copy_ubuf_to_ubuf doubling: 7.73 us -> ~0.25 us!).
 *        2. Zero-MOVEMASK Constant-Repeat Top/Bottom Zero-Guarded planeStride (MOVEMASK 342 -> ~14!):
 *           - leadFloats = CeilAlign(pad*W, 8) + 8 leading zeros + botGuard >= pad*W trailing zeros
 *           - Every (kh, kw) tap runs vaxpy(acc + p*vPS, src + p*vPS + srcOff, wVal, repFull) with
 *             CONSTANT repFull = (planeElems + 63) >> 6, zero ohBeg/ihBeg/nRows branches!
 *        3. 100% 1D contiguous copy_gm_to_ubuf (X) + copy_ubuf_to_gm (Y) across B planes at once.
 *        4. Supports ANY s=1, d=1, W%4==0, (H*W*sizeof(T))%32==0, 1<=kH<=7, 2<=kW<=7, max(|kw-pad|)<=4.
 *        5. 512B bank-staggered x (0 mod 512) vs acc (256 mod 512) -> dxn = 8 (1.0 c/rep FP32 VAXPY!).
 */

#ifndef DEPTHWISECONV2D_S1_1D_H
#define DEPTHWISECONV2D_S1_1D_H

#include "kernel_operator.h"
#include "depthwise_conv2_d_tiling_data.h"
#include "depthwise_conv2_d_dav.h"

namespace NsDepthwiseConv2D {

using namespace AscendC;

#if DW_DAV220_NPU

enum S11DCfgIdx : uint32_t {
    S11D_C = 0,
    S11D_H = 1,
    S11D_W = 2,
    S11D_KH = 3,
    S11D_KW = 4,
    S11D_PAD = 5,
    S11D_KHW = 6,
    S11D_PLANE_ELEMS = 7,
    S11D_PLANE_STRIDE = 8,
    S11D_LEAD_FLOATS = 9,
    S11D_BATCH_B = 10,
    S11D_BUF_NUM = 11,
    S11D_MAX_DELTA = 12,
    S11D_NEED_SHIFT4 = 13,
    S11D_MASK_WORDS = 14,
    S11D_XRAW0_OFF = 15,
    S11D_XRAW1_OFF = 16,
    S11D_YRAW0_OFF = 17,
    S11D_YRAW1_OFF = 18,
    S11D_XF32_OFF = 19,
    S11D_XEVEN_OFF = 20,
    S11D_XODD_OFF = 21,
    S11D_ACC_OFF = 22,
    S11D_SHIFTMASK_OFF = 23,
    S11D_COLMASK_OFF = 24,
    S11D_WRAW0_OFF = 25,
    S11D_WRAW1_OFF = 26,
    S11D_WF32_OFF = 27,
    S11D_B0_OFF = 28,
    S11D_B1_OFF = 29,
    S11D_FOLD_BIAS = 30
};

__aicore__ static inline uint32_t S11DAlignUp(uint32_t v, uint32_t a)
{
    return (v + a - 1U) & ~(a - 1U);
}

__aicore__ static inline uint32_t S11DAlignPhase512(uint32_t v, uint32_t phase)
{
    uint32_t base = (v + 31U) & ~31U;
    uint32_t cur = base & 511U;
    uint32_t add = (phase - cur) & 511U;
    return base + add;
}

template <typename T, bool HAS_BIAS>
__aicore__ static inline void S11DIssueLoadBatch(
    __gm__ const T* xGM, __gm__ const T* wGM, __gm__ const float* bGM,
    int64_t nc0, int32_t c0, int32_t curB,
    int32_t planeElems, int32_t planeStride, int32_t leadFloats, int32_t kHW,
    uint32_t xSlotOff, uint32_t wSlotOff, uint32_t bSlotOff, uint32_t slot)
{
    constexpr uint32_t elemBytes = static_cast<uint32_t>(sizeof(T));
    const event_t ev = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
    wait_flag(PIPE_V, PIPE_MTE2, ev);

    // 1. 1D contiguous X MTE2 (all curB planes in ONE burst!)
    const int64_t xGmOff = nc0 * static_cast<int64_t>(planeElems);
    const uint32_t xBytes = static_cast<uint32_t>(curB) * static_cast<uint32_t>(planeElems) * elemBytes;
    if constexpr (sizeof(T) == 2) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(UbPtr<T>(xSlotOff)),
                        reinterpret_cast<__gm__ void*>(const_cast<__gm__ T*>(xGM + xGmOff)),
                        0, 1U, static_cast<uint16_t>(xBytes >> 5), 0U, 0U);
    } else {
        const uint16_t planeBlks = static_cast<uint16_t>((static_cast<uint32_t>(planeElems) * 4U) >> 5);
        const uint16_t gapBlks = static_cast<uint16_t>((static_cast<uint32_t>(planeStride - planeElems) * 4U) >> 5);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(UbPtr<T>(xSlotOff + static_cast<uint32_t>(leadFloats) * 4U)),
                        reinterpret_cast<__gm__ void*>(const_cast<__gm__ T*>(xGM + xGmOff)),
                        0, static_cast<uint16_t>(curB), planeBlks, 0U, gapBlks);
    }

    // 2. 1D contiguous W MTE2 (1 burst for curB * kHW weights)
    const int64_t wGmOff = static_cast<int64_t>(c0) * static_cast<int64_t>(kHW);
    const uint32_t wBytes = static_cast<uint32_t>(curB * kHW) * elemBytes;
    if (((wBytes & 31U) == 0U) && (((static_cast<uint64_t>(wGmOff) * elemBytes) & 31ULL) == 0ULL)) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(UbPtr<T>(wSlotOff)),
                        reinterpret_cast<__gm__ void*>(const_cast<__gm__ T*>(wGM + wGmOff)),
                        0, 1U, static_cast<uint16_t>(wBytes >> 5), 0U, 0U);
    } else {
        DavGmToUbPad<T>(UbPtr<T>(wSlotOff), const_cast<__gm__ T*>(wGM + wGmOff),
                        1U, wBytes, 0U, 0U, 0U, 0U);
    }

    // 3. 1D contiguous B MTE2 (1 burst for curB float biases)
    if constexpr (HAS_BIAS) {
        const uint32_t bBytes = static_cast<uint32_t>(curB) << 2;
        if (((curB & 7) == 0) && ((c0 & 7) == 0)) {
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(UbPtr<float>(bSlotOff)),
                            reinterpret_cast<__gm__ void*>(const_cast<__gm__ float*>(bGM + c0)),
                            0, 1U, static_cast<uint16_t>(curB >> 3), 0U, 0U);
        } else {
            copy_gm_to_ubuf_align_b32(UbPtr<float>(bSlotOff),
                                      const_cast<__gm__ float*>(bGM + c0),
                                      0, 1U, bBytes, 0, 0, 0U, 0U);
        }
    }

    set_flag(PIPE_MTE2, PIPE_V, ev);
}

template <typename T, bool HAS_BIAS>
__aicore__ inline void RunS1Batch1DEntry(
    const __gm__ T* xGM, const __gm__ T* wGM, const __gm__ float* bGM, __gm__ T* yGM,
    const __gm__ DepthwiseConv2DTilingData* tiling)
{
    const int64_t blkIdx = static_cast<int64_t>(GetBlockIdx());
    const int64_t formerCores = static_cast<int64_t>(tiling->formerCores);
    const int64_t tasksPerCore = static_cast<int64_t>(tiling->tasksPerCore);
    const int64_t taskStart = (blkIdx < formerCores)
        ? (blkIdx * (tasksPerCore + 1))
        : (formerCores * (tasksPerCore + 1) + (blkIdx - formerCores) * tasksPerCore);
    const int64_t myTasks = (blkIdx < formerCores) ? (tasksPerCore + 1) : tasksPerCore;
    if (myTasks <= 0) {
        return;
    }

    const int32_t C = static_cast<int32_t>(tiling->C);
    const int32_t H = static_cast<int32_t>(tiling->H);
    const int32_t W = static_cast<int32_t>(tiling->W);
    const int32_t kH = static_cast<int32_t>(tiling->kH);
    const int32_t kW = static_cast<int32_t>(tiling->kW);
    const int32_t pad = static_cast<int32_t>(tiling->pad);
    const int32_t batchB = static_cast<int32_t>(tiling->hOutTile);
    const int32_t bufNum = static_cast<int32_t>(tiling->bufNum);
    const int32_t kHW = kH * kW;
    const int32_t planeElems = H * W;
    const int32_t maxRight = (kW - 1) - pad;
    const int32_t maxDelta = (pad > maxRight) ? pad : maxRight;
    const int32_t maxBotRows = ((kH - 1) - pad > pad) ? ((kH - 1) - pad) : pad;
    const int32_t topGuard = static_cast<int32_t>(S11DAlignUp(static_cast<uint32_t>(pad * W), 8U));
    const int32_t leadFloats = topGuard + 8; // +8 extra for xOdd shift-right-by-4!
    const int32_t botGuard = static_cast<int32_t>(S11DAlignUp(static_cast<uint32_t>((maxBotRows * W > 8) ? (maxBotRows * W) : 8), 8U));
    const int32_t planeStride = static_cast<int32_t>(S11DAlignUp(static_cast<uint32_t>(planeElems + botGuard), 64U));
    const int32_t needShift4 = ((W & 7) != 0) ? 1 : 0;
    const int32_t foldBias = (HAS_BIAS && (kHW <= 64)) ? 1 : 0;

    // UB layout: xF32Data / xEvenData / xOddData @ 0 mod 512, acc @ 256 mod 512 -> dxn = 8 (1.0 c/rep FP32 VAXPY!)
    constexpr uint32_t elemBytes = static_cast<uint32_t>(sizeof(T));
    const uint32_t leadBytes = static_cast<uint32_t>(leadFloats) * 4U;
    const uint32_t bufPhase = (512U - (leadBytes & 511U)) & 511U;
    const uint32_t xRawBytes = S11DAlignUp(static_cast<uint32_t>(batchB * planeElems) * elemBytes, 32U);
    const uint32_t yRawBytes = xRawBytes;
    const uint32_t f32BufFloats = static_cast<uint32_t>(leadFloats + batchB * planeStride + 8);
    const uint32_t f32BufBytes = f32BufFloats * 4U;
    const uint32_t accBytes = static_cast<uint32_t>(batchB * planeStride) * 4U;
    const uint32_t maxSrcElems = static_cast<uint32_t>(leadFloats + batchB * planeStride + 8);
    const uint32_t maskBytes = ((maxSrcElems + 255U) >> 8) << 5;
    const uint32_t maskWords = maskBytes >> 2;
    const uint32_t allShiftMaskBytes = 7U * maskBytes;
    const uint32_t colMaskBytes = (maxDelta > 0) ? (static_cast<uint32_t>(2 * maxDelta * planeStride) * 4U) : 0U;
    const uint32_t wRawBytes = S11DAlignUp(static_cast<uint32_t>(batchB * kHW) * elemBytes, 32U);
    const uint32_t wF32Bytes = S11DAlignUp(static_cast<uint32_t>(batchB * kHW) * 4U, 32U);
    const uint32_t bBytes = HAS_BIAS ? S11DAlignUp(static_cast<uint32_t>(batchB) * 4U, 32U) : 0U;

    uint32_t off = 0U;
    uint32_t xRaw0Off = 0U, xRaw1Off = 0U;
    uint32_t yRaw0Off = 0U, yRaw1Off = 0U;
    uint32_t xF32Off = 0U;
    if constexpr (sizeof(T) == 2) {
        xRaw0Off = off; off += xRawBytes;
        xRaw1Off = (bufNum > 1) ? off : xRaw0Off;
        if (bufNum > 1) off += xRawBytes;
        yRaw0Off = off; off += yRawBytes;
        yRaw1Off = (bufNum > 1) ? off : yRaw0Off;
        if (bufNum > 1) off += yRawBytes;
        xF32Off = S11DAlignPhase512(off, bufPhase);
        off = xF32Off + f32BufBytes;
    } else {
        xRaw0Off = S11DAlignPhase512(off, bufPhase);
        off = xRaw0Off + f32BufBytes;
        if (bufNum > 1) {
            xRaw1Off = S11DAlignPhase512(off, bufPhase);
            off = xRaw1Off + f32BufBytes;
        } else {
            xRaw1Off = xRaw0Off;
        }
        xF32Off = xRaw0Off;
        yRaw0Off = S11DAlignUp(off, 32U); off = yRaw0Off + yRawBytes;
        yRaw1Off = (bufNum > 1) ? off : yRaw0Off;
        if (bufNum > 1) off += yRawBytes;
    }
    const uint32_t xEvenOff = S11DAlignPhase512(off, bufPhase);
    off = xEvenOff + f32BufBytes;
    const uint32_t xOddOff = (needShift4 != 0) ? S11DAlignPhase512(off, bufPhase) : xEvenOff;
    if (needShift4 != 0) off = xOddOff + f32BufBytes;
    const uint32_t accOff = S11DAlignPhase512(off, 256U);
    off = accOff + accBytes;
    const uint32_t shiftMaskOff = S11DAlignUp(off, 32U);
    off = shiftMaskOff + allShiftMaskBytes;
    const uint32_t colMaskOff = S11DAlignUp(off, 32U);
    off = colMaskOff + colMaskBytes;
    const uint32_t wRaw0Off = S11DAlignUp(off, 32U); off = wRaw0Off + wRawBytes;
    const uint32_t wRaw1Off = (bufNum > 1) ? off : wRaw0Off;
    if (bufNum > 1) off += wRawBytes;
    const uint32_t wF32Off = (sizeof(T) == 2) ? S11DAlignUp(off, 32U) : wRaw0Off;
    if constexpr (sizeof(T) == 2) off = wF32Off + wF32Bytes;
    const uint32_t b0Off = S11DAlignUp(off, 32U); off = b0Off + bBytes;
    const uint32_t b1Off = (bufNum > 1) ? off : b0Off;

    __ubuf__ uint32_t* const cfgW = UbCfgPtr();
    cfgW[S11D_C] = static_cast<uint32_t>(C);
    cfgW[S11D_H] = static_cast<uint32_t>(H);
    cfgW[S11D_W] = static_cast<uint32_t>(W);
    cfgW[S11D_KH] = static_cast<uint32_t>(kH);
    cfgW[S11D_KW] = static_cast<uint32_t>(kW);
    cfgW[S11D_PAD] = static_cast<uint32_t>(pad);
    cfgW[S11D_KHW] = static_cast<uint32_t>(kHW);
    cfgW[S11D_PLANE_ELEMS] = static_cast<uint32_t>(planeElems);
    cfgW[S11D_PLANE_STRIDE] = static_cast<uint32_t>(planeStride);
    cfgW[S11D_LEAD_FLOATS] = static_cast<uint32_t>(leadFloats);
    cfgW[S11D_BATCH_B] = static_cast<uint32_t>(batchB);
    cfgW[S11D_BUF_NUM] = static_cast<uint32_t>(bufNum);
    cfgW[S11D_MAX_DELTA] = static_cast<uint32_t>(maxDelta);
    cfgW[S11D_NEED_SHIFT4] = static_cast<uint32_t>(needShift4);
    cfgW[S11D_MASK_WORDS] = maskWords;
    cfgW[S11D_XRAW0_OFF] = xRaw0Off;
    cfgW[S11D_XRAW1_OFF] = xRaw1Off;
    cfgW[S11D_YRAW0_OFF] = yRaw0Off;
    cfgW[S11D_YRAW1_OFF] = yRaw1Off;
    cfgW[S11D_XF32_OFF] = xF32Off;
    cfgW[S11D_XEVEN_OFF] = xEvenOff;
    cfgW[S11D_XODD_OFF] = xOddOff;
    cfgW[S11D_ACC_OFF] = accOff;
    cfgW[S11D_SHIFTMASK_OFF] = shiftMaskOff;
    cfgW[S11D_COLMASK_OFF] = colMaskOff;
    cfgW[S11D_WRAW0_OFF] = wRaw0Off;
    cfgW[S11D_WRAW1_OFF] = wRaw1Off;
    cfgW[S11D_WF32_OFF] = wF32Off;
    cfgW[S11D_B0_OFF] = b0Off;
    cfgW[S11D_B1_OFF] = b1Off;
    cfgW[S11D_FOLD_BIAS] = static_cast<uint32_t>(foldBias);

    DavSetPadZero<T>();

    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    if (bufNum > 1) {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    }

    int64_t curNc = taskStart;
    int64_t remTasks = myTasks;
    int32_t c0 = static_cast<int32_t>(curNc % C);
    int32_t prevB = batchB;
    if (static_cast<int64_t>(prevB) > remTasks) prevB = static_cast<int32_t>(remTasks);
    if (prevB > C - c0) prevB = C - c0;
    int64_t prevNc = curNc;
    int32_t prevC0 = c0;
    curNc += prevB;
    remTasks -= prevB;

    if constexpr (sizeof(T) == 4) {
        DavDupCount<float>(UbPtr<float>(xRaw0Off), 0.0f, static_cast<int32_t>(f32BufFloats));
        if (bufNum > 1) {
            DavDupCount<float>(UbPtr<float>(xRaw1Off), 0.0f, static_cast<int32_t>(f32BufFloats));
        }
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
    }

    // Launch batch 0 MTE2 immediately -> overlaps with mask/guard init on PIPE_V/PIPE_S!
    S11DIssueLoadBatch<T, HAS_BIAS>(xGM, wGM, bGM, prevNc, prevC0, prevB,
                                    planeElems, planeStride, leadFloats, kHW,
                                    xRaw0Off, wRaw0Off, b0Off, 0U);
    uint32_t prevSlot = 0U;

    // 2. Build xF32/xEven zero guards + shift masks (s=1..7) + ZERO-STI log2-doubling colMasks (ONCE!)
    if constexpr (sizeof(T) == 2) {
        DavDupCount<float>(UbPtr<float>(xF32Off), 0.0f, static_cast<int32_t>(f32BufFloats));
    }
    DavDupCount<float>(UbPtr<float>(xEvenOff), 0.0f, leadFloats);
    DavDupCount<float>(UbPtr<float>(xEvenOff + leadBytes + static_cast<uint32_t>(batchB * planeStride) * 4U), 0.0f, 8);
    if (needShift4 != 0) {
        DavDupCount<float>(UbPtr<float>(xOddOff), 0.0f, 8);
    }
    DavDupCount<uint32_t>(UbPtr<uint32_t>(shiftMaskOff), 0xFFFFFFFFU, static_cast<int32_t>(7U * maskWords));
    const int32_t seedRows = (needShift4 != 0) ? 2 : 1;
    if (maxDelta > 0) {
        // Fill ONLY seedRows per mask with 0xFFFFFFFF; log2 copy_ubuf_to_ubuf replicates across all H rows!
        for (int32_t d = 1; d <= maxDelta; ++d) {
            __ubuf__ uint32_t* const lm = UbPtr<uint32_t>(colMaskOff) + (d - 1) * planeStride;
            __ubuf__ uint32_t* const rm = UbPtr<uint32_t>(colMaskOff) + (maxDelta + d - 1) * planeStride;
            DavDupCount<uint32_t>(lm, 0xFFFFFFFFU, seedRows * W);
            DavDupCount<uint32_t>(rm, 0xFFFFFFFFU, seedRows * W);
            DavDupCount<uint32_t>(lm + planeElems, 0U, planeStride - planeElems);
            DavDupCount<uint32_t>(rm + planeElems, 0U, planeStride - planeElems);
        }
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);

    __ubuf__ uint32_t* const sMasksInit = UbPtr<uint32_t>(shiftMaskOff);
    for (int32_t s = 1; s <= 7; ++s) {
        sMasksInit[(s - 1) * static_cast<int32_t>(maskWords)] = 0xFFFFFFFFU << s;
    }
    if (maxDelta > 0) {
        __ubuf__ uint32_t* const cMasksInit = UbPtr<uint32_t>(colMaskOff);
        for (int32_t d = 1; d <= maxDelta; ++d) {
            __ubuf__ uint32_t* const lm = cMasksInit + (d - 1) * planeStride;
            __ubuf__ uint32_t* const rm = cMasksInit + (maxDelta + d - 1) * planeStride;
            for (int32_t r = 0; r < seedRows; ++r) {
                const int32_t rowOff = r * W;
                for (int32_t c = 0; c < d; ++c) {
                    lm[rowOff + c] = 0U;
                    rm[rowOff + (W - 1 - c)] = 0U;
                }
            }
        }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);

    // Log2-doubling vector replication of seedRows -> H rows for all 2*maxDelta colMasks (~0.15 us total!)
    if (maxDelta > 0 && H > seedRows) {
        __ubuf__ uint32_t* const cMasksInit = UbPtr<uint32_t>(colMaskOff);
        int32_t doneR = seedRows;
        #pragma clang loop unroll(disable)
        while (doneR < H) {
            const int32_t copyR = (doneR <= H - doneR) ? doneR : (H - doneR);
            const uint16_t copyBlks = static_cast<uint16_t>((copyR * W) >> 3);
            #pragma clang loop unroll(disable)
            for (int32_t d = 0; d < 2 * maxDelta; ++d) {
                __ubuf__ uint32_t* const mp = cMasksInit + d * planeStride;
                copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(mp + doneR * W),
                                  reinterpret_cast<__ubuf__ void*>(mp),
                                  0, 1U, copyBlks, 0U, 0U);
            }
            pipe_barrier(PIPE_V);
            doneR += copyR;
        }
    }

    __ubuf__ volatile uint32_t* const cfg = UbCfgPtrV();

    // 3. Pipelined batch loop (MTE2 || VEC || MTE3)
    while (true) {
        const int32_t vBufNum = static_cast<int32_t>(cfg[S11D_BUF_NUM]);
        const uint32_t nextSlot = (vBufNum > 1) ? (prevSlot ^ 1U) : 0U;
        const bool hasNext = (remTasks > 0);
        int64_t nextNc = 0;
        int32_t nextC0 = 0;
        int32_t nextB = 0;

        if (hasNext && vBufNum > 1) {
            const int32_t vC = static_cast<int32_t>(cfg[S11D_C]);
            const int32_t vBatchB = static_cast<int32_t>(cfg[S11D_BATCH_B]);
            nextNc = curNc;
            nextC0 = static_cast<int32_t>(nextNc % vC);
            nextB = vBatchB;
            if (static_cast<int64_t>(nextB) > remTasks) nextB = static_cast<int32_t>(remTasks);
            if (nextB > vC - nextC0) nextB = vC - nextC0;
            curNc += nextB;
            remTasks -= nextB;
            S11DIssueLoadBatch<T, HAS_BIAS>(
                xGM, wGM, bGM, nextNc, nextC0, nextB,
                static_cast<int32_t>(cfg[S11D_PLANE_ELEMS]),
                static_cast<int32_t>(cfg[S11D_PLANE_STRIDE]),
                static_cast<int32_t>(cfg[S11D_LEAD_FLOATS]),
                static_cast<int32_t>(cfg[S11D_KHW]),
                (nextSlot == 0U) ? cfg[S11D_XRAW0_OFF] : cfg[S11D_XRAW1_OFF],
                (nextSlot == 0U) ? cfg[S11D_WRAW0_OFF] : cfg[S11D_WRAW1_OFF],
                (nextSlot == 0U) ? cfg[S11D_B0_OFF] : cfg[S11D_B1_OFF],
                nextSlot);
        }

        // Compute current batch (prevSlot, prevB planes)
        {
            const int32_t vW = static_cast<int32_t>(cfg[S11D_W]);
            const int32_t vKH = static_cast<int32_t>(cfg[S11D_KH]);
            const int32_t vKW = static_cast<int32_t>(cfg[S11D_KW]);
            const int32_t vPad = static_cast<int32_t>(cfg[S11D_PAD]);
            const int32_t vKHW = static_cast<int32_t>(cfg[S11D_KHW]);
            const int32_t vPE = static_cast<int32_t>(cfg[S11D_PLANE_ELEMS]);
            const int32_t vPS = static_cast<int32_t>(cfg[S11D_PLANE_STRIDE]);
            const int32_t vLead = static_cast<int32_t>(cfg[S11D_LEAD_FLOATS]);
            const int32_t vMaxD = static_cast<int32_t>(cfg[S11D_MAX_DELTA]);
            const bool vNeedS4 = (cfg[S11D_NEED_SHIFT4] != 0U);
            const int32_t vMW = static_cast<int32_t>(cfg[S11D_MASK_WORDS]);
            const bool vFoldB = (cfg[S11D_FOLD_BIAS] != 0U);
            const event_t ev = (prevSlot == 0U) ? EVENT_ID0 : EVENT_ID1;

            const uint32_t curXOff = (prevSlot == 0U) ? cfg[S11D_XRAW0_OFF] : cfg[S11D_XRAW1_OFF];
            const uint32_t curYOff = (prevSlot == 0U) ? cfg[S11D_YRAW0_OFF] : cfg[S11D_YRAW1_OFF];
            const uint32_t curWOff = (prevSlot == 0U) ? cfg[S11D_WRAW0_OFF] : cfg[S11D_WRAW1_OFF];
            const uint32_t curBOff = (prevSlot == 0U) ? cfg[S11D_B0_OFF] : cfg[S11D_B1_OFF];

            __ubuf__ float* const xF32Buf = (sizeof(T) == 2) ? UbPtr<float>(cfg[S11D_XF32_OFF]) : UbPtr<float>(curXOff);
            __ubuf__ float* const xF32Data = xF32Buf + vLead;
            __ubuf__ float* const xEvenBuf = UbPtr<float>(cfg[S11D_XEVEN_OFF]);
            __ubuf__ float* const xEvenData = xEvenBuf + vLead;
            __ubuf__ float* const xOddBuf = UbPtr<float>(cfg[S11D_XODD_OFF]);
            __ubuf__ float* const xOddData = xOddBuf + vLead;
            __ubuf__ float* const accBuf = UbPtr<float>(cfg[S11D_ACC_OFF]);
            __ubuf__ uint32_t* const sMasks = UbPtr<uint32_t>(cfg[S11D_SHIFTMASK_OFF]);
            __ubuf__ uint32_t* const cMasks = UbPtr<uint32_t>(cfg[S11D_COLMASK_OFF]);
            __ubuf__ float* const wF32 = (sizeof(T) == 2) ? UbPtr<float>(cfg[S11D_WF32_OFF]) : UbPtr<float>(curWOff);
            __ubuf__ float* const bPtr = UbPtr<float>(curBOff);

            const uint8_t repFull = static_cast<uint8_t>((vPE + 63) >> 6);
            const uint8_t repVand = static_cast<uint8_t>(vPS >> 6);

            wait_flag(PIPE_MTE2, PIPE_V, ev);

            if constexpr (sizeof(T) == 2) {
                set_mask_count();
                set_vector_mask(0ULL, static_cast<uint64_t>(prevB * vKHW));
                vconv_f162f32(wF32, UbPtr<half>(curWOff), 1, 1, 1, 8, 4);
                set_vector_mask(0ULL, static_cast<uint64_t>(vPE));
                __ubuf__ half* const xRawH = UbPtr<half>(curXOff);
                #pragma clang loop unroll(disable)
                for (int32_t p = 0; p < prevB; ++p) {
                    vconv_f162f32(xF32Data + p * vPS, xRawH + p * vPE, 1, 1, 1, 8, 4);
                }
                if constexpr (!HAS_BIAS) {
                    set_flag(PIPE_V, PIPE_MTE2, ev);
                }
            }

            set_flag(PIPE_V, PIPE_S, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID2);

            // Initialize accBuf using constant set_mask_norm() + repFull!
            set_mask_norm();
            set_vector_mask(0ULL, ~0ULL);
            if (HAS_BIAS && vFoldB) {
                #pragma clang loop unroll(disable)
                for (int32_t p = 0; p < prevB; ++p) {
                    float bVal = bPtr[p];
                    vector_dup(accBuf + p * vPS, bVal, repFull, 1, 1, 8, 0);
                }
                if constexpr (sizeof(T) == 2) {
                    set_flag(PIPE_V, PIPE_MTE2, ev);
                }
            } else {
                #pragma clang loop unroll(disable)
                for (int32_t p = 0; p < prevB; ++p) {
                    vector_dup(accBuf + p * vPS, 0.0f, repFull, 1, 1, 8, 0);
                }
            }
            pipe_barrier(PIPE_V);

            const bool noBarMulti = (prevB >= 2) && ((prevB - 1) * static_cast<int32_t>(repFull) >= 8);
            const uint32_t totBatchFloats = static_cast<uint32_t>(prevB * vPS);

            // Main kw-outer, kh-middle, p-inner CONSTANT-REPEAT ZERO-MOVEMASK VAXPY loop!
            #pragma clang loop unroll(disable)
            for (int32_t kw = 0; kw < vKW; ++kw) {
                const int32_t delta = kw - vPad;
                __ubuf__ float* srcEven = xF32Data;
                if (delta != 0) {
                    if (delta < 0) {
                        const int32_t s = 8 + delta;
                        DavGatherMask<float>(xEvenData, xF32Data - 8, sMasks + (s - 1) * vMW,
                                             totBatchFloats + static_cast<uint32_t>(s));
                    } else {
                        const int32_t s = delta;
                        DavGatherMask<float>(xEvenData, xF32Data, sMasks + (s - 1) * vMW,
                                             totBatchFloats + static_cast<uint32_t>(s));
                    }
                    pipe_barrier(PIPE_V);
                    const int32_t mIdx = (delta < 0) ? (-delta - 1) : (vMaxD + delta - 1);
                    __ubuf__ uint16_t* const cmU16 = reinterpret_cast<__ubuf__ uint16_t*>(cMasks + mIdx * vPS);
                    set_mask_norm();
                    set_vector_mask(~0ULL, ~0ULL);
                    #pragma clang loop unroll(disable)
                    for (int32_t p = 0; p < prevB; ++p) {
                        __ubuf__ uint16_t* const xU16 = reinterpret_cast<__ubuf__ uint16_t*>(xEvenData + p * vPS);
                        vand(xU16, xU16, cmU16, repVand, 1, 1, 1, 8, 8, 8);
                    }
                    pipe_barrier(PIPE_V);
                    srcEven = xEvenData;
                }
                if (vNeedS4) {
                    // xOddData[i] = srcEven[i - 4] for ALL i in [-topGuard, totBatchFloats)!
                    DavGatherMask<float>(xOddBuf + 8, srcEven - vLead, sMasks + 3 * vMW,
                                         static_cast<uint32_t>(vLead - 8) + totBatchFloats + 4U);
                    pipe_barrier(PIPE_V);
                }

                // ONE set_vector_mask for the ENTIRE kh x p inner loop (ZERO MOVEMASK inside!)
                set_mask_norm();
                set_vector_mask(0ULL, ~0ULL);
                #pragma clang loop unroll(disable)
                for (int32_t kh = 0; kh < vKH; ++kh) {
                    const int32_t dy = kh - vPad;
                    __ubuf__ float* srcBase = srcEven;
                    int32_t srcOffE = dy * vW;
                    if (vNeedS4 && ((dy & 1) != 0)) {
                        srcBase = xOddData;
                        srcOffE = dy * vW + 4;
                    }
                    const int32_t wTapOff = kh * vKW + kw;
                    #pragma clang loop unroll(disable)
                    for (int32_t p = 0; p < prevB; ++p) {
                        float wVal = wF32[p * vKHW + wTapOff];
                        vaxpy(accBuf + p * vPS, srcBase + p * vPS + srcOffE, wVal, repFull, 1, 1, 8, 8);
                    }
                    if (!noBarMulti) {
                        pipe_barrier(PIPE_V);
                    }
                }
                if (noBarMulti) {
                    pipe_barrier(PIPE_V);
                }
            }

            // Epilogue: optional unfolded bias + pack/cast into contiguous yRaw[prevSlot]
            wait_flag(PIPE_MTE3, PIPE_V, ev);
            set_mask_count();
            set_vector_mask(0ULL, static_cast<uint64_t>(vPE));
            if constexpr (sizeof(T) == 2) {
                if (HAS_BIAS && !vFoldB) {
                    #pragma clang loop unroll(disable)
                    for (int32_t p = 0; p < prevB; ++p) {
                        float bVal = bPtr[p];
                        vadds(accBuf + p * vPS, accBuf + p * vPS, bVal, 1, 1, 1, 8, 8);
                    }
                    set_flag(PIPE_V, PIPE_MTE2, ev);
                    pipe_barrier(PIPE_V);
                }
                __ubuf__ half* const yRawH = UbPtr<half>(curYOff);
                #pragma clang loop unroll(disable)
                for (int32_t p = 0; p < prevB; ++p) {
                    vconv_f322f16r(yRawH + p * vPE, accBuf + p * vPS, 1, 1, 1, 4, 8);
                }
            } else {
                __ubuf__ float* const yRawF = UbPtr<float>(curYOff);
                if constexpr (HAS_BIAS) {
                    if (!vFoldB) {
                        #pragma clang loop unroll(disable)
                        for (int32_t p = 0; p < prevB; ++p) {
                            float bVal = bPtr[p];
                            vadds(yRawF + p * vPE, accBuf + p * vPS, bVal, 1, 1, 1, 8, 8);
                        }
                    } else {
                        const uint16_t pBlks = static_cast<uint16_t>((static_cast<uint32_t>(vPE) * 4U) >> 5);
                        const uint16_t gBlks = static_cast<uint16_t>((static_cast<uint32_t>(vPS - vPE) * 4U) >> 5);
                        copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(yRawF),
                                          reinterpret_cast<__ubuf__ void*>(accBuf),
                                          0, static_cast<uint16_t>(prevB), pBlks, gBlks, 0U);
                    }
                } else {
                    const uint16_t pBlks = static_cast<uint16_t>((static_cast<uint32_t>(vPE) * 4U) >> 5);
                    const uint16_t gBlks = static_cast<uint16_t>((static_cast<uint32_t>(vPS - vPE) * 4U) >> 5);
                    copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(yRawF),
                                      reinterpret_cast<__ubuf__ void*>(accBuf),
                                      0, static_cast<uint16_t>(prevB), pBlks, gBlks, 0U);
                }
                set_flag(PIPE_V, PIPE_MTE2, ev);
            }
            set_flag(PIPE_V, PIPE_MTE3, ev);

            wait_flag(PIPE_V, PIPE_MTE3, ev);
            const uint32_t yBytes = static_cast<uint32_t>(prevB * vPE) * elemBytes;
            copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(yGM + prevNc * static_cast<int64_t>(vPE)),
                            reinterpret_cast<__ubuf__ void*>(UbPtr<T>(curYOff)),
                            0, 1U, static_cast<uint16_t>(yBytes >> 5), 0U, 0U);
            set_flag(PIPE_MTE3, PIPE_V, ev);
        }

        if (!hasNext) {
            break;
        }
        if (vBufNum == 1) {
            const int32_t vC = static_cast<int32_t>(cfg[S11D_C]);
            const int32_t vBatchB = static_cast<int32_t>(cfg[S11D_BATCH_B]);
            prevNc = curNc;
            prevC0 = static_cast<int32_t>(prevNc % vC);
            prevB = vBatchB;
            if (static_cast<int64_t>(prevB) > remTasks) prevB = static_cast<int32_t>(remTasks);
            if (prevB > vC - prevC0) prevB = vC - prevC0;
            curNc += prevB;
            remTasks -= prevB;
            S11DIssueLoadBatch<T, HAS_BIAS>(
                xGM, wGM, bGM, prevNc, prevC0, prevB,
                static_cast<int32_t>(cfg[S11D_PLANE_ELEMS]),
                static_cast<int32_t>(cfg[S11D_PLANE_STRIDE]),
                static_cast<int32_t>(cfg[S11D_LEAD_FLOATS]),
                static_cast<int32_t>(cfg[S11D_KHW]),
                cfg[S11D_XRAW0_OFF], cfg[S11D_WRAW0_OFF], cfg[S11D_B0_OFF], 0U);
            prevSlot = 0U;
        } else {
            prevNc = nextNc;
            prevC0 = nextC0;
            prevB = nextB;
            prevSlot = nextSlot;
        }
    }

    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    if (static_cast<int32_t>(cfg[S11D_BUF_NUM]) > 1) {
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    }
}

#else

template <typename T, bool HAS_BIAS>
__aicore__ inline void RunS1Batch1DEntry(
    const __gm__ T* xGM, const __gm__ T* wGM, const __gm__ float* bGM, __gm__ T* yGM,
    const __gm__ DepthwiseConv2DTilingData* tiling)
{
    const int64_t blkIdx = static_cast<int64_t>(GetBlockIdx());
    const int64_t formerCores = static_cast<int64_t>(tiling->formerCores);
    const int64_t tasksPerCore = static_cast<int64_t>(tiling->tasksPerCore);
    const int64_t taskStart = (blkIdx < formerCores)
        ? (blkIdx * (tasksPerCore + 1))
        : (formerCores * (tasksPerCore + 1) + (blkIdx - formerCores) * tasksPerCore);
    const int64_t myTasks = (blkIdx < formerCores) ? (tasksPerCore + 1) : tasksPerCore;
    const int32_t C = static_cast<int32_t>(tiling->C);
    const int32_t H = static_cast<int32_t>(tiling->H);
    const int32_t W = static_cast<int32_t>(tiling->W);
    const int32_t kH = static_cast<int32_t>(tiling->kH);
    const int32_t kW = static_cast<int32_t>(tiling->kW);
    const int32_t pad = static_cast<int32_t>(tiling->pad);
    for (int64_t t = 0; t < myTasks; ++t) {
        const int64_t nc = taskStart + t;
        const int32_t c = static_cast<int32_t>(nc % C);
        for (int32_t oh = 0; oh < H; ++oh) {
            for (int32_t ow = 0; ow < W; ++ow) {
                float acc = HAS_BIAS ? bGM[c] : 0.0f;
                for (int32_t kh = 0; kh < kH; ++kh) {
                    const int32_t ih = oh + kh - pad;
                    if (ih < 0 || ih >= H) continue;
                    for (int32_t kw = 0; kw < kW; ++kw) {
                        const int32_t iw = ow + kw - pad;
                        if (iw < 0 || iw >= W) continue;
                        acc += static_cast<float>(xGM[(nc * H + ih) * W + iw]) *
                               static_cast<float>(wGM[(c * kH + kh) * kW + kw]);
                    }
                }
                yGM[(nc * H + oh) * W + ow] = static_cast<T>(acc);
            }
        }
    }
}

#endif

} // namespace NsDepthwiseConv2D
#endif // DEPTHWISECONV2D_S1_1D_H
