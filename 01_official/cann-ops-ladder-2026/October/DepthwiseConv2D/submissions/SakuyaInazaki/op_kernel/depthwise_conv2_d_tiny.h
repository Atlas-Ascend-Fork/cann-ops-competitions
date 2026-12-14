/*!
 * \file depthwise_conv2_d_tiny.h
 * \brief Ultra-low-latency, ZERO-stack-spill, dedicated-schMode TINY_FAST engines for Ascend 910B (dav-c220).
 *
 * v3 Optimizations (driven by msopprof simulator forensic trace of v2):
 *   1. Split each tiny engine into its OWN __global__ schMode (algoMode 1/4/5/6):
 *      -> ZERO noinline callee-saved X18..X31 spills, ZERO entry GM-pointer spills,
 *         eliminates 3x cold I-cache line misses (~0.60 us on 00/01, ~0.95 us on 02/06)!
 *   2. algoMode 1 (RunTinyK3S1Single): myTasks==1 ultra-compact inline kernel (~1 I-cache line!),
 *      no blockFactor/formerNum division, w/b scalar GM prefetch 100% hidden behind x MTE2!
 *   3. algoMode 4 (RunTinyK3S1Batch): multi-channel batched 3x3 s=1 p=1 with PIPELINED xC -> xL -> xR
 *      per-strip events so Vector executes xC taps WHILE xL & xR load on MTE2!
 *   4. algoMode 5 (RunTinyS1D1Entry): dedicated inline general s=1 d=1 kw ping-pong (zero stack arrays!)
 *   5. algoMode 6 (RunTinyS2D1Entry): dedicated inline s=2 d=1 with 1.0x HBM single-load + in-UB
 *      vreducev2 EVEN/ODD/SHIFT1 fast path for kW==3 && pad==1 (slashes 3x DataCopyPad -> 1x DataCopy!)
 */

#ifndef DEPTHWISECONV2D_TINY_H
#define DEPTHWISECONV2D_TINY_H

#include "kernel_operator.h"
#include "depthwise_conv2_d_tiling_data.h"

namespace NsDepthwiseConv2D {

using namespace AscendC;

#if defined(__DAV_C220_VEC__) && !defined(__CCE_KT_TEST__) && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG == 0)

constexpr uint32_t TINY_UB_DATA_BASE = 256U;  // [0x000, 0x100) holds UB copy of DepthwiseConv2DTilingData

__aicore__ static inline int32_t TinyCeilDiv(int32_t a, int32_t b)
{
    return (a + b - 1) / b;
}

__aicore__ static inline int32_t TinyCeilAlign(int32_t a, int32_t align)
{
    return ((a + align - 1) / align) * align;
}

__aicore__ static inline uint32_t TinyAlignBytes32(uint32_t b)
{
    return (b + 31U) & ~31U;
}

__aicore__ static inline uint32_t TinyAlignMod2048(uint32_t off, uint32_t wantMod2048)
{
    const uint32_t curMod = off & 2047U;
    const uint32_t delta = (wantMod2048 - curMod) & 2047U;
    return off + delta;
}

__aicore__ static inline uint32_t TinyAlign512Odd(uint32_t sz)
{
    const uint32_t s = (sz + 511U) & ~511U;
    return ((s & 2047U) == 0U) ? (s + 512U) : s;
}

__aicore__ static inline const __gm__ DepthwiseConv2DTilingData* TinyLoadTilingUb(GM_ADDR tilingAddr)
{
    return reinterpret_cast<const __gm__ DepthwiseConv2DTilingData*>(tilingAddr);
}


template <typename T>
__aicore__ static inline void TinyGmToUbAlign(
    __ubuf__ T* dst, const __gm__ T* src,
    uint16_t blockCount, uint32_t blockLenBytes,
    uint8_t leftPadElems, uint8_t rightPadElems,
    uint32_t srcGapBytes, uint32_t dstGapBlks)
{
    if constexpr (sizeof(T) == 2) {
        copy_gm_to_ubuf_align_b16(
            dst, const_cast<__gm__ T*>(src), 0,
            blockCount, blockLenBytes, leftPadElems, rightPadElems,
            srcGapBytes, dstGapBlks);
    } else {
        copy_gm_to_ubuf_align_b32(
            dst, const_cast<__gm__ T*>(src), 0,
            blockCount, blockLenBytes, leftPadElems, rightPadElems,
            srcGapBytes, dstGapBlks);
    }
}

template <typename T>
__aicore__ static inline void TinyUbToGmAlign(
    __gm__ T* dst, __ubuf__ T* src,
    uint16_t blockCount, uint32_t blockLenBytes,
    uint32_t srcGapBlks, uint32_t dstGapBytes)
{
    if constexpr (sizeof(T) == 2) {
        copy_ubuf_to_gm_align_b16(
            dst, src, 0, blockCount, blockLenBytes, 0, 0, srcGapBlks, dstGapBytes);
    } else {
        copy_ubuf_to_gm_align_b32(
            dst, src, 0, blockCount, blockLenBytes, 0, 0, srcGapBlks, dstGapBytes);
    }
}

template <typename T>
__attribute__((always_inline)) __aicore__ static inline void TinyZeroTrailingBlocks(
    __ubuf__ T* buf, int32_t firstBlk, int32_t outBlocks, int32_t totalRows)
{
    constexpr int32_t blkElems = 32 / static_cast<int32_t>(sizeof(T));
    const int32_t rowElems = outBlocks * blkElems;
    set_mask_norm();
    set_vector_mask(0ULL, (1ULL << blkElems) - 1ULL);
    for (int32_t zb = firstBlk; zb < outBlocks; ++zb) {
        int32_t r = 0;
        while (r < totalRows) {
            const int32_t left = totalRows - r;
            const uint8_t rep = (left > 255) ? static_cast<uint8_t>(255) : static_cast<uint8_t>(left);
            vector_dup(buf + r * rowElems + zb * blkElems, static_cast<T>(0),
                       rep, 1, 1, static_cast<uint8_t>(outBlocks), 0);
            r += static_cast<int32_t>(rep);
        }
    }
    pipe_barrier(PIPE_V);
}

// Ultra-fast 32B-aligned 1D copy_gm_to_ubuf loader for wUb/bUb (replaces 2x slow MOV_SRC_TO_DST_ALIGN = 1,259c!)
template <typename T, bool HAS_BIAS>
__aicore__ static inline void TinyLoadWBAligned1D(
    __ubuf__ T* wUbRaw, const __gm__ T* wPtr, int32_t c0, int32_t B, int32_t kHW,
    __ubuf__ float* bUbRaw, const __gm__ float* bPtr,
    __ubuf__ T*& wOut, __ubuf__ float*& bOut)
{
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
    const uintptr_t wBaseAddr = reinterpret_cast<uintptr_t>(wPtr);
    if ((wBaseAddr & 31U) == 0U) {
        const uintptr_t wByteOff = static_cast<uintptr_t>(static_cast<int64_t>(c0) * kHW * elemBytes);
        const uintptr_t wAlignDown = wByteOff & ~static_cast<uintptr_t>(31U);
        const uint32_t wLeadBytes = static_cast<uint32_t>(wByteOff - wAlignDown);
        const uint16_t wBlks = static_cast<uint16_t>((wLeadBytes + static_cast<uint32_t>(B * kHW * elemBytes) + 31U) >> 5);
        copy_gm_to_ubuf(wUbRaw, reinterpret_cast<__gm__ T*>(wBaseAddr + wAlignDown), 0, 1, wBlks, 0, 0);
        wOut = wUbRaw + (wLeadBytes / static_cast<uint32_t>(elemBytes));
    } else {
        TinyGmToUbAlign<T>(wUbRaw, wPtr + static_cast<int64_t>(c0) * kHW, 1,
                           static_cast<uint32_t>(B * kHW * elemBytes), 0, 0, 0U, 0U);
        wOut = wUbRaw;
    }
    if constexpr (HAS_BIAS) {
        const uintptr_t bBaseAddr = reinterpret_cast<uintptr_t>(bPtr);
        if ((bBaseAddr & 31U) == 0U) {
            const uintptr_t bByteOff = static_cast<uintptr_t>(static_cast<int64_t>(c0) * 4);
            const uintptr_t bAlignDown = bByteOff & ~static_cast<uintptr_t>(31U);
            const uint32_t bLeadBytes = static_cast<uint32_t>(bByteOff - bAlignDown);
            const uint16_t bBlks = static_cast<uint16_t>((bLeadBytes + static_cast<uint32_t>(B * 4) + 31U) >> 5);
            copy_gm_to_ubuf(bUbRaw, reinterpret_cast<__gm__ float*>(bBaseAddr + bAlignDown), 0, 1, bBlks, 0, 0);
            bOut = bUbRaw + (bLeadBytes >> 2);
        } else {
            copy_gm_to_ubuf_align_b32(bUbRaw, const_cast<__gm__ float*>(bPtr + c0), 0, 1,
                                      static_cast<uint32_t>(B * 4), 0, 0, 0U, 0U);
            bOut = bUbRaw;
        }
    } else {
        bOut = bUbRaw;
    }
}

// Zero-MOVEMASK 3-tap (mid, top, bot) helper for 1-row top/bottom zero-guarded single-plane K3S1
template <typename T, bool IS_FIRST>
__attribute__((always_inline)) __aicore__ static inline void TinySingle3Taps(
    __ubuf__ float* acc, __ubuf__ T* src,
    T wMid, T wTop, T wBot,
    int32_t H, int32_t wOutAlign, int32_t halfElems, bool use2Half, bool needTailBar)
{
    constexpr uint16_t srcRepStride = (sizeof(T) == 2) ? 4U : 8U;
    if (use2Half) {
        if constexpr (IS_FIRST && IsSameType<T, float>::value) {
            vmuls(acc, src, wMid, 1, 1, 1, 8, 8);
            vmuls(acc + halfElems, src + halfElems, wMid, 1, 1, 1, 8, 8);
        } else {
            vaxpy(acc, src, wMid, 1, 1, 1, 8, srcRepStride);
            vaxpy(acc + halfElems, src + halfElems, wMid, 1, 1, 1, 8, srcRepStride);
        }
        if (H > 1) {
            vaxpy(acc, src - wOutAlign, wTop, 1, 1, 1, 8, srcRepStride);
            vaxpy(acc + halfElems, src - wOutAlign + halfElems, wTop, 1, 1, 1, 8, srcRepStride);
            vaxpy(acc, src + wOutAlign, wBot, 1, 1, 1, 8, srcRepStride);
            vaxpy(acc + halfElems, src + wOutAlign + halfElems, wBot, 1, 1, 1, 8, srcRepStride);
        }
        if (needTailBar) pipe_barrier(PIPE_V);
    } else {
        if constexpr (IS_FIRST && IsSameType<T, float>::value) {
            vmuls(acc, src, wMid, 1, 1, 1, 8, 8);
        } else {
            vaxpy(acc, src, wMid, 1, 1, 1, 8, srcRepStride);
        }
        if (H > 1) {
            pipe_barrier(PIPE_V);
            vaxpy(acc, src - wOutAlign, wTop, 1, 1, 1, 8, srcRepStride);
            pipe_barrier(PIPE_V);
            vaxpy(acc, src + wOutAlign, wBot, 1, 1, 1, 8, srcRepStride);
        }
        if (needTailBar) pipe_barrier(PIPE_V);
    }
}

template <typename T>
__aicore__ static inline void TinyTapPassUb(
    __ubuf__ float* accBase, __ubuf__ T* srcBase, const __ubuf__ T* wUb,
    int32_t B, int32_t kSize, int32_t wOff,
    int32_t dstPlaneOff, int32_t srcPlaneOff,
    int32_t accPlaneStride, int32_t srcPlaneStride)
{
    constexpr uint16_t srcRepStride = (sizeof(T) == 2) ? 4U : 8U;
    #pragma clang loop unroll(disable)
    for (int32_t ch = 0; ch < B; ++ch) {
        T wVal = wUb[ch * kSize + wOff];
        vaxpy(accBase + ch * accPlaneStride + dstPlaneOff,
              srcBase + ch * srcPlaneStride + srcPlaneOff,
              wVal, 1, 1, 1, 8, srcRepStride);
    }
    pipe_barrier(PIPE_V);
}

__aicore__ static inline void TinyMulsPassUbF32(
    __ubuf__ float* accBase, __ubuf__ float* srcBase, const __ubuf__ float* wUb,
    int32_t B, int32_t kSize, int32_t wOff,
    int32_t srcPlaneOff, int32_t accPlaneStride, int32_t srcPlaneStride)
{
    #pragma clang loop unroll(disable)
    for (int32_t ch = 0; ch < B; ++ch) {
        float wVal = wUb[ch * kSize + wOff];
        vmuls(accBase + ch * accPlaneStride,
              srcBase + ch * srcPlaneStride + srcPlaneOff,
              wVal, 1, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
}

// Fast compact 2-branch bitwise-AND border zeroing (ZERO DIV, ZERO X30 spills, for nRows <= 255!)
template <typename T>
__aicore__ static inline void TinyZeroColAnd(
    __ubuf__ T* buf, int32_t nRows, int32_t rowElems, int32_t elemOff, __ubuf__ uint16_t* andMaskBlk)
{
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
    const int32_t rowBlks = (rowElems * elemBytes) >> 5;
    __ubuf__ uint16_t* const p16 = reinterpret_cast<__ubuf__ uint16_t*>(buf + elemOff);
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFFFULL);
    if (rowBlks >= 8) {
        vand(p16, p16, andMaskBlk, static_cast<uint8_t>(nRows), 1, 1, 1,
             static_cast<uint8_t>(rowBlks), static_cast<uint8_t>(rowBlks), 0);
    } else {
        const int32_t step = (rowBlks >= 4) ? 2 : ((rowBlks == 3) ? 3 : ((rowBlks == 2) ? 4 : 8));
        const int32_t recip = (step == 2) ? 32768 : ((step == 3) ? 21846 : ((step == 4) ? 16384 : 8192));
        const uint8_t repBlks = static_cast<uint8_t>(step * rowBlks);
        const int32_t rowU16 = rowBlks << 4;
        #pragma clang loop unroll(disable)
        for (int32_t p = 0; p < step && p < nRows; ++p) {
            const uint8_t reps = static_cast<uint8_t>((((nRows - 1 - p) * recip) >> 16) + 1);
            __ubuf__ uint16_t* const ptr = p16 + p * rowU16;
            vand(ptr, ptr, andMaskBlk, reps, 1, 1, 1, repBlks, repBlks, 0);
        }
    }
}

// Ultra-fast 8-rows-per-repeat bitwise-AND border zeroing (ZERO DIV, ZERO dstRep<8 stalls, nRows <= 4095!)
template <typename T, bool ALWAYS_LE31 = false>
__aicore__ static inline void TinyZeroColAnd8(
    __ubuf__ T* buf, int32_t nRows, int32_t rowElems, int32_t elemOff, __ubuf__ uint16_t* andMaskBlk)
{
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
    const int32_t rowBlks = (rowElems * elemBytes) >> 5;
    const int32_t rowU16 = rowBlks << 4;
    __ubuf__ uint16_t* const p16 = reinterpret_cast<__ubuf__ uint16_t*>(buf + elemOff);
    set_mask_norm();
    if (ALWAYS_LE31 || rowBlks <= 31) {
        const uint8_t blkStr = static_cast<uint8_t>(rowBlks);
        const uint8_t repStr = static_cast<uint8_t>(rowBlks << 3);
        const int32_t n8 = nRows >> 3;
        const int32_t rem = nRows & 7;
        if (n8 > 0) {
            set_vector_mask(~0ULL, ~0ULL);
            int32_t q = 0;
            #pragma clang loop unroll(disable)
            while (q < n8) {
                const int32_t left = n8 - q;
                const uint8_t rep = (left > 255) ? static_cast<uint8_t>(255) : static_cast<uint8_t>(left);
                __ubuf__ uint16_t* const p = p16 + (q << 3) * rowU16;
                vand(p, p, andMaskBlk, rep, blkStr, blkStr, 0, repStr, repStr, 0);
                q += static_cast<int32_t>(rep);
            }
        }
        if (rem > 0) {
            const uint64_t lo = (rem < 4) ? ((1ULL << static_cast<uint32_t>(rem << 4)) - 1ULL) : ~0ULL;
            const uint64_t hi = (rem > 4) ? ((1ULL << static_cast<uint32_t>((rem - 4) << 4)) - 1ULL) : 0ULL;
            set_vector_mask(hi, lo);
            __ubuf__ uint16_t* const p = p16 + (n8 << 3) * rowU16;
            vand(p, p, andMaskBlk, 1, blkStr, blkStr, 0, repStr, repStr, 0);
        }
    } else {
        set_vector_mask(0ULL, 0xFFFFULL);
        const uint8_t repStr = static_cast<uint8_t>(rowBlks);
        int32_t r = 0;
        #pragma clang loop unroll(disable)
        while (r < nRows) {
            const int32_t left = nRows - r;
            const uint8_t rep = (left > 255) ? static_cast<uint8_t>(255) : static_cast<uint8_t>(left);
            __ubuf__ uint16_t* const p = p16 + r * rowU16;
            vand(p, p, andMaskBlk, rep, 1, 1, 0, repStr, repStr, 0);
            r += static_cast<int32_t>(rep);
        }
    }
}

// Compact 1-branch 8-rows-per-repeat VAND border zeroing for TINY (rowBlks <= 31 always, ST30=0!)
template <typename T>
__aicore__ static inline void TinyZeroColAnd8Fast(
    __ubuf__ T* buf, int32_t nRows, int32_t rowElems, int32_t elemOff, __ubuf__ uint16_t* andMaskBlk)
{
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
    const int32_t rowBlks = (rowElems * elemBytes) >> 5;
    const int32_t rowU16 = rowBlks << 4;
    const uint8_t blkStr = static_cast<uint8_t>(rowBlks);
    const uint8_t repStr = static_cast<uint8_t>(rowBlks << 3);
    __ubuf__ uint16_t* const p16 = reinterpret_cast<__ubuf__ uint16_t*>(buf + elemOff);
    const int32_t n8 = nRows >> 3;
    const int32_t rem = nRows & 7;
    set_mask_norm();
    if (n8 > 0) {
        set_vector_mask(~0ULL, ~0ULL);
        vand(p16, p16, andMaskBlk, static_cast<uint8_t>(n8), blkStr, blkStr, 0, repStr, repStr, 0);
    }
    if (rem > 0) {
        const uint64_t lo = (rem < 4) ? ((1ULL << static_cast<uint32_t>(rem << 4)) - 1ULL) : ~0ULL;
        const uint64_t hi = (rem > 4) ? ((1ULL << static_cast<uint32_t>((rem - 4) << 4)) - 1ULL) : 0ULL;
        set_vector_mask(hi, lo);
        vand(p16 + (n8 << 3) * rowU16, p16 + (n8 << 3) * rowU16, andMaskBlk, 1, blkStr, blkStr, 0, repStr, repStr, 0);
    }
}

template <typename T>
__aicore__ __attribute__((noinline)) static void TinyK3S1StoreOutput(
    __gm__ T* yDst, __ubuf__ T* ySrc, __ubuf__ T* yPack,
    int32_t curH, int32_t W, int32_t planeElems, int32_t wOutAlign,
    uint8_t rPadC, uint32_t maskROff)
{
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
    const uint32_t rawOutBytes = static_cast<uint32_t>(curH * W * elemBytes);
    const bool use1DYPack = (rPadC != 0) &&
        (wOutAlign == 16 || wOutAlign == 32) &&
        ((rawOutBytes & 31U) == 0U) &&
        ((reinterpret_cast<uintptr_t>(yDst) & 31U) == 0U);
    if (use1DYPack) {
        if (wOutAlign == 16) {
            set_vector_mask(0ULL, static_cast<uint64_t>(curH));
            vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(maskROff)),
                       static_cast<uint16_t>((1U << W) - 1U), 1, 1, 1, 8, 0);
        } else {
            set_vector_mask(0ULL, static_cast<uint64_t>(curH));
            vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(maskROff)),
                       (1U << W) - 1U, 1, 1, 1, 8, 0);
        }
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, static_cast<uint64_t>(planeElems));
        if constexpr (sizeof(T) == 2) {
            vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(yPack), reinterpret_cast<__ubuf__ uint16_t*>(ySrc),
                      reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(maskROff)), 1, 1, 0, 8, 0);
        } else {
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(yPack), reinterpret_cast<__ubuf__ uint32_t*>(ySrc),
                      reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(maskROff)), 1, 1, 0, 8, 0);
        }
        ySrc = yPack;
    }
    set_mask_norm();
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    if ((rPadC == 0 || use1DYPack) && ((rawOutBytes & 31U) == 0U) &&
        ((reinterpret_cast<uintptr_t>(yDst) & 31U) == 0U)) {
        copy_ubuf_to_gm(yDst, ySrc, 0, 1, static_cast<uint16_t>(rawOutBytes >> 5), 0, 0);
    } else {
        TinyUbToGmAlign<T>(yDst, ySrc, static_cast<uint16_t>(curH), static_cast<uint32_t>(W * elemBytes), 0U, 0U);
    }
}

template <typename T>
__aicore__ __attribute__((noinline)) static void TinyK3S1ZeroBorders(
    __ubuf__ T* xL, __ubuf__ T* xR, int32_t rows, int32_t rowElems,
    int32_t tailOff, __ubuf__ uint16_t* am)
{
    pipe_barrier(PIPE_V);
    TinyZeroColAnd8Fast<T>(xL, rows, rowElems, 0, am);
    TinyZeroColAnd8Fast<T>(xR, rows, rowElems, tailOff, am + 16);
    pipe_barrier(PIPE_V);
}

// ============================================================================
// algoMode 1: TINY_K3S1_SINGLE v9 (TRUE ZERO-SPILL ST30=0: base+stride layout + TinyZeroColAnd8Fast!)
// ============================================================================
template <typename T, bool HAS_BIAS>
__aicore__ static inline void RunTinyK3S1Single(
    const __gm__ T* __restrict__ xPtr,
    const __gm__ T* __restrict__ wPtr,
    const __gm__ float* __restrict__ bPtr,
    __gm__ T* __restrict__ yPtr,
    GM_ADDR tilingAddr)
{
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
    constexpr int32_t blkElems = 32 / elemBytes;
    constexpr uint16_t srcRepStride = (sizeof(T) == 2) ? 4U : 8U;

    const __gm__ DepthwiseConv2DTilingData* const td = TinyLoadTilingUb(tilingAddr);
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    if (blockIdx >= static_cast<int64_t>(td->usedCores)) return;

    const int32_t C = td->C;
    const int32_t H = td->H;
    const int32_t W = td->W;
    const int32_t hSplits = (td->hSplits > 1U) ? static_cast<int32_t>(td->hSplits) : 1;

    const int64_t nc = (hSplits == 1) ? blockIdx : (blockIdx / hSplits);
    int32_t ohBeg = 0;
    int32_t curH = H;
    if (hSplits > 1) {
        const int32_t hb = static_cast<int32_t>(blockIdx % hSplits);
        const int32_t baseH = H / hSplits;
        const int32_t remH = H % hSplits;
        ohBeg = (hb < remH) ? (hb * (baseH + 1)) : (remH * (baseH + 1) + (hb - remH) * baseH);
        curH = (hb < remH) ? (baseH + 1) : baseH;
    }
    const bool topZero = (ohBeg == 0);
    const bool botZero = (ohBeg + curH == H);
    const int32_t wOutAlign = TinyCeilAlign(W, blkElems);
    const int32_t extElems = (curH + 2) * wOutAlign;
    const int32_t planeElems = curH * wOutAlign;
    const uint8_t rPadC = static_cast<uint8_t>(wOutAlign - W);

    // Compact base+stride UB layout (ONLY 4 address integers -> ST30=0!)
    const uint32_t rowBytes = static_cast<uint32_t>(wOutAlign * elemBytes);
    const uint32_t xBaseOff = 512U;
    const uint32_t extStride = TinyAlign512Odd(static_cast<uint32_t>(extElems * elemBytes) + 64U);
    const uint32_t accBaseOff = TinyAlignMod2048(xBaseOff + 3U * extStride, 1536U);
    const uint32_t accStride = TinyAlign512Odd(static_cast<uint32_t>(planeElems) * 4U);
    const uint32_t maskBytes = ((static_cast<uint32_t>(extElems + blkElems) + 255U) >> 8) << 5;
    const uint32_t maskROff = accBaseOff + 3U * accStride;
    const uint32_t wOff = maskROff + 2U * maskBytes + 64U;
    const uint32_t bOff = wOff + 64U;

    set_atomic_none();
    set_mask_norm();
    set_mov_pad_val(0);

    const int32_t c0 = (nc < C) ? static_cast<int32_t>(nc) : static_cast<int32_t>(nc % C);

    // 1. Fire xC MTE2 + lean 1-burst aligned w/b MTE2 (zero real-silicon cold L1D scalar miss!)
    {
        const int32_t ihBeg = topZero ? 0 : (ohBeg - 1);
        const int32_t curHIn = curH + (topZero ? 0 : 1) + (botZero ? 0 : 1);
        const __gm__ T* const xSrc = xPtr + (nc * static_cast<int64_t>(H) + ihBeg) * static_cast<int64_t>(W);
        __ubuf__ T* const xLoadDst = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(xBaseOff + (topZero ? rowBytes : 0U)));
        if (rPadC == 0 && ((reinterpret_cast<uintptr_t>(xSrc) & 31U) == 0U)) {
            copy_gm_to_ubuf(xLoadDst, const_cast<__gm__ T*>(xSrc), 0, 1,
                            static_cast<uint16_t>((static_cast<uint32_t>(curHIn) * rowBytes) >> 5), 0, 0);
        } else {
            TinyGmToUbAlign<T>(xLoadDst, xSrc, static_cast<uint16_t>(curHIn),
                               static_cast<uint32_t>(W * elemBytes), 0, rPadC, 0U, 0U);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }

    __ubuf__ T* const wUb = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(wOff));
    __ubuf__ float* const bUb = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(bOff));
    TinyGmToUbAlign<T>(wUb, wPtr + static_cast<int64_t>(c0) * 9, 1,
                       static_cast<uint32_t>(9 * elemBytes), 0, 0, 0U, 0U);
    if constexpr (HAS_BIAS) {
        copy_gm_to_ubuf_align_b32(bUb, const_cast<__gm__ float*>(bPtr + c0), 0, 1, 4U, 0, 0, 0U, 0U);
    }
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);

    // 2. Hidden behind xC + w/b MTE2: init guards + shift/and masks + FP16 acc1/acc2!
    {
        __ubuf__ T* const xCExt = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(xBaseOff));
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(blkElems));
        vector_dup(xCExt - blkElems, static_cast<T>(0), 1, 1, 1, 8, 0);
        vector_dup(xCExt + extElems, static_cast<T>(0), 1, 1, 1, 8, 0);
        if (topZero || botZero) {
            set_vector_mask(0ULL, static_cast<uint64_t>(wOutAlign));
            if (topZero) vector_dup(xCExt, static_cast<T>(0), 1, 1, 1, 8, 0);
            if (botZero) vector_dup(xCExt + wOutAlign + planeElems, static_cast<T>(0), 1, 1, 1, 8, 0);
        }
        if (rPadC == 0) {
            set_vector_mask(0ULL, 32ULL);
            vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(maskROff + 2U * maskBytes)),
                       static_cast<uint16_t>(0xFFFFU), 1, 1, 1, 8, 0);
        }
        if constexpr (sizeof(T) == 2) {
            set_vector_mask(0ULL, static_cast<uint64_t>(maskBytes));
            vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(maskROff)),
                       static_cast<uint16_t>(0xFFFFU), 1, 1, 1, 8, 0);
        } else {
            set_vector_mask(0ULL, static_cast<uint64_t>(maskBytes >> 1));
            vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(maskROff)),
                       0xFFFFFFFFU, 1, 1, 1, 8, 0);
        }
        if constexpr (IsSameType<T, half>::value) {
            set_vector_mask(0ULL, static_cast<uint64_t>(planeElems));
            if constexpr (!HAS_BIAS) {
                vector_dup(reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(accBaseOff)), 0.0f, 1, 1, 1, 8, 0);
            }
            vector_dup(reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(accBaseOff + accStride)), 0.0f, 1, 1, 1, 8, 0);
            vector_dup(reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(accBaseOff + 2U * accStride)), 0.0f, 1, 1, 1, 8, 0);
        }
        set_flag(PIPE_V, PIPE_S, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID2);

        if constexpr (sizeof(T) == 2) {
            reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(maskROff))[0] = static_cast<uint16_t>(0x8000U);
            reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(maskROff + maskBytes))[0] = static_cast<uint16_t>(0xFFFEU);
            if (rPadC == 0) {
                __ubuf__ uint16_t* const am = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(maskROff + 2U * maskBytes));
                am[0] = 0U; am[31] = 0U;
            }
        } else {
            reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(maskROff))[0] = 0xFFFFFF80U;
            reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(maskROff + maskBytes))[0] = 0xFFFFFFFEU;
            if (rPadC == 0) {
                __ubuf__ uint16_t* const am = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(maskROff + 2U * maskBytes));
                am[0] = 0U; am[1] = 0U; am[30] = 0U; am[31] = 0U;
            }
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    }

    // 3. xC arrived! Issue BOTH vreducev2 shifts immediately while w/b MTE2 finishes!
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    {
        __ubuf__ T* const xCExt = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(xBaseOff));
        __ubuf__ T* const xLExt = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(xBaseOff + extStride));
        __ubuf__ T* const xRExt = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(xBaseOff + 2U * extStride));
        set_vector_mask(0ULL, static_cast<uint64_t>(extElems + blkElems - 1));
        if constexpr (sizeof(T) == 2) {
            vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(xLExt), reinterpret_cast<__ubuf__ uint16_t*>(xCExt - blkElems),
                      reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(maskROff)), 1, 1, 0, 8, 0);
            set_vector_mask(0ULL, static_cast<uint64_t>(extElems + 1));
            vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(xRExt), reinterpret_cast<__ubuf__ uint16_t*>(xCExt),
                      reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(maskROff + maskBytes)), 1, 1, 0, 8, 0);
        } else {
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(xLExt), reinterpret_cast<__ubuf__ uint32_t*>(xCExt - blkElems),
                      reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(maskROff)), 1, 1, 0, 8, 0);
            set_vector_mask(0ULL, static_cast<uint64_t>(extElems + 1));
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(xRExt), reinterpret_cast<__ubuf__ uint32_t*>(xCExt),
                      reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(maskROff + maskBytes)), 1, 1, 0, 8, 0);
        }
    }

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);

    __ubuf__ float* const acc0 = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(accBaseOff));
    __ubuf__ float* const acc1 = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(accBaseOff + accStride));
    __ubuf__ float* const acc2 = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(accBaseOff + 2U * accStride));

    set_vector_mask(0ULL, static_cast<uint64_t>(planeElems));
    if constexpr (IsSameType<T, half>::value && HAS_BIAS) {
        float bVal = bUb[0];
        vector_dup(acc0, bVal, 1, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
    }
    {
        __ubuf__ T* const xC = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(xBaseOff)) + wOutAlign;
        T w4 = wUb[4], w1 = wUb[1], w7 = wUb[7];
        if constexpr (IsSameType<T, float>::value) {
            vmuls(acc0, xC, w4, 1, 1, 1, 8, 8);
            vmuls(acc1, xC - wOutAlign, w1, 1, 1, 1, 8, 8);
            vmuls(acc2, xC + wOutAlign, w7, 1, 1, 1, 8, 8);
        } else {
            vaxpy(acc0, xC, w4, 1, 1, 1, 8, 4);
            vaxpy(acc1, xC - wOutAlign, w1, 1, 1, 1, 8, 4);
            vaxpy(acc2, xC + wOutAlign, w7, 1, 1, 1, 8, 4);
        }
    }
    pipe_barrier(PIPE_V);

    if (rPadC == 0) {
        __ubuf__ uint16_t* const am = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(maskROff + 2U * maskBytes));
        TinyK3S1ZeroBorders<T>(reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(xBaseOff + extStride)),
                                reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(xBaseOff + 2U * extStride)),
                                curH + 2, wOutAlign, wOutAlign - blkElems, am);
        pipe_barrier(PIPE_V);
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(planeElems));
    }

    {
        __ubuf__ T* const xL = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(xBaseOff + extStride)) + wOutAlign;
        T w3 = wUb[3], w0 = wUb[0], w6 = wUb[6];
        vaxpy(acc0, xL, w3, 1, 1, 1, 8, srcRepStride);
        vaxpy(acc1, xL - wOutAlign, w0, 1, 1, 1, 8, srcRepStride);
        vaxpy(acc2, xL + wOutAlign, w6, 1, 1, 1, 8, srcRepStride);
    }
    if (planeElems < 768) pipe_barrier(PIPE_V);
    {
        __ubuf__ T* const xR = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(xBaseOff + 2U * extStride)) + wOutAlign;
        T w5 = wUb[5], w2 = wUb[2], w8 = wUb[8];
        vaxpy(acc0, xR, w5, 1, 1, 1, 8, srcRepStride);
        vaxpy(acc1, xR - wOutAlign, w2, 1, 1, 1, 8, srcRepStride);
        vaxpy(acc2, xR + wOutAlign, w8, 1, 1, 1, 8, srcRepStride);
    }
    pipe_barrier(PIPE_V);

    vadd(acc0, acc0, acc1, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(acc0, acc0, acc2, 1, 1, 1, 1, 8, 8, 8);
    if constexpr (HAS_BIAS && IsSameType<T, float>::value) {
        pipe_barrier(PIPE_V);
        float bVal = bUb[0];
        vadds(acc0, acc0, bVal, 1, 1, 1, 8, 8);
    }
    __ubuf__ T* ySrc = IsSameType<T, half>::value
        ? reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(xBaseOff))
        : reinterpret_cast<__ubuf__ T*>(acc0);
    if constexpr (IsSameType<T, half>::value) {
        pipe_barrier(PIPE_V);
        vconv_f322f16r(ySrc, acc0, 1, 1, 1, 4, 8);
    }

    __gm__ T* const yDst = yPtr + (nc * static_cast<int64_t>(H) + ohBeg) * static_cast<int64_t>(W);
    __ubuf__ T* const yPack = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(xBaseOff + extStride));
    TinyK3S1StoreOutput<T>(yDst, ySrc, yPack, curH, W, planeElems, wOutAlign, rPadC, maskROff);
}

// ============================================================================
// algoMode 7: TINY_K3S1_BATCH v3 (ZERO-SPILL UB cfg/p64 + Base+Stride + 3-Acc Zero-BAR + TinyZeroColAnd8Fast!)
// ============================================================================
template <typename T, bool HAS_BIAS>
__aicore__ static inline void RunTinyK3S1Batch(
    const __gm__ T* __restrict__ xPtr,
    const __gm__ T* __restrict__ wPtr,
    const __gm__ float* __restrict__ bPtr,
    __gm__ T* __restrict__ yPtr,
    GM_ADDR tilingAddr)
{
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
    constexpr int32_t blkElems = 32 / elemBytes;
    constexpr uint16_t srcRepStride = (sizeof(T) == 2) ? 4U : 8U;
    constexpr uint32_t xBaseOff = 512U;

    __ubuf__ volatile uint32_t* const cfg = reinterpret_cast<__ubuf__ volatile uint32_t*>(static_cast<uintptr_t>(0U));
    __ubuf__ volatile uint64_t* const p64 = reinterpret_cast<__ubuf__ volatile uint64_t*>(static_cast<uintptr_t>(64U));
    {
        const __gm__ DepthwiseConv2DTilingData* const td = TinyLoadTilingUb(tilingAddr);
        const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
        if (blockIdx >= td->usedCores) return;
        const int64_t baseTasks = td->blockFactor;
        const int64_t formerNum = td->formerCores;
        const int64_t myTasks = (blockIdx < formerNum) ? (baseTasks + 1) : baseTasks;
        if (myTasks <= 0) return;
        const int64_t taskStart = (blockIdx < formerNum)
            ? (blockIdx * (baseTasks + 1))
            : (formerNum * (baseTasks + 1) + (blockIdx - formerNum) * baseTasks);
        const int32_t W = td->W;
        cfg[0] = static_cast<uint32_t>(td->C);
        cfg[1] = static_cast<uint32_t>(td->H);
        cfg[2] = static_cast<uint32_t>(W);
        cfg[3] = static_cast<uint32_t>(td->guardTail);
        cfg[4] = static_cast<uint32_t>(TinyCeilAlign(W, blkElems));
        cfg[5] = 0U; // hasPrevBatch
        p64[0] = reinterpret_cast<uint64_t>(xPtr);
        p64[1] = reinterpret_cast<uint64_t>(wPtr);
        p64[2] = reinterpret_cast<uint64_t>(bPtr);
        p64[3] = reinterpret_cast<uint64_t>(yPtr);
        p64[4] = static_cast<uint64_t>(taskStart);
        p64[5] = static_cast<uint64_t>(taskStart + myTasks);
    }

    set_atomic_none();
    set_mask_norm();
    set_mov_pad_val(0);

    while (p64[4] < p64[5]) {
        {
            const int64_t nc0 = static_cast<int64_t>(p64[4]);
            const int32_t C = static_cast<int32_t>(cfg[0]);
            const int32_t H = static_cast<int32_t>(cfg[1]);
            const int32_t W = static_cast<int32_t>(cfg[2]);
            const int32_t maxBatch = static_cast<int32_t>(cfg[3]);
            const int32_t wOutAlign = static_cast<int32_t>(cfg[4]);
            const int32_t c0 = (nc0 < C) ? static_cast<int32_t>(nc0) : static_cast<int32_t>(nc0 % C);
            int64_t rem = static_cast<int64_t>(p64[5]) - nc0;
            if (rem > static_cast<int64_t>(C - c0)) rem = static_cast<int64_t>(C - c0);
            const int32_t B = (rem > maxBatch) ? maxBatch : static_cast<int32_t>(rem);
            const int32_t totalElems = B * H * wOutAlign;
            const uint32_t xStrideBytes = static_cast<uint32_t>(totalElems * elemBytes);
            const uint32_t xStride = TinyAlign512Odd(xStrideBytes + 64U);
            const uint32_t accBaseOff = TinyAlignMod2048(xBaseOff + 3U * xStride, 1536U);
            const uint32_t accStride = TinyAlign512Odd(static_cast<uint32_t>(totalElems) * 4U);
            const uint32_t maskBytes = TinyAlignBytes32(static_cast<uint32_t>((totalElems + blkElems + 7) >> 3));
            const uint32_t maskLOff = accBaseOff + 3U * accStride;
            const uint32_t wOff = maskLOff + 2U * maskBytes + 64U;
            const uint32_t wBytesAlign = TinyAlignBytes32(static_cast<uint32_t>(B * 9 * elemBytes)) + 32U;
            const uint32_t bOff = wOff + wBytesAlign;

            cfg[6]  = xStride;
            cfg[7]  = accBaseOff;
            cfg[8]  = accStride;
            cfg[9]  = maskLOff;
            cfg[10] = maskBytes;
            cfg[11] = static_cast<uint32_t>(B);

            if (cfg[5] != 0U) {
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
                set_flag(PIPE_S, PIPE_MTE2, EVENT_ID1);
                wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID1);
            }

            const __gm__ T* const xSrc = reinterpret_cast<const __gm__ T*>(static_cast<uintptr_t>(p64[0])) +
                                         nc0 * static_cast<int64_t>(H * W);
            __ubuf__ T* const xC = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(xBaseOff));
            const uint8_t rPadC = static_cast<uint8_t>(wOutAlign - W);
            if (rPadC == 0 && ((reinterpret_cast<uintptr_t>(xSrc) & 31U) == 0U)) {
                copy_gm_to_ubuf(xC, const_cast<__gm__ T*>(xSrc), 0, 1, static_cast<uint16_t>(xStrideBytes >> 5), 0, 0);
            } else {
                TinyGmToUbAlign<T>(xC, xSrc, static_cast<uint16_t>(B * H), static_cast<uint32_t>(W * elemBytes), 0, rPadC, 0U, 0U);
            }
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

            __ubuf__ T* wUb = nullptr;
            __ubuf__ float* bUb = nullptr;
            TinyLoadWBAligned1D<T, HAS_BIAS>(
                reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(wOff)),
                reinterpret_cast<const __gm__ T*>(static_cast<uintptr_t>(p64[1])), c0, B, 9,
                reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(bOff)),
                reinterpret_cast<const __gm__ float*>(static_cast<uintptr_t>(p64[2])),
                wUb, bUb);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
            cfg[12] = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(wUb));
            cfg[13] = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(bUb));
        }

        if (cfg[5] != 0U) {
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        }

        // Hidden behind xC + w/b MTE2: guards + masks + acc0/acc1/acc2 init + vreducev2 shifts + VAND border zero!
        {
            const int32_t H = static_cast<int32_t>(cfg[1]);
            const int32_t W = static_cast<int32_t>(cfg[2]);
            const int32_t wOutAlign = static_cast<int32_t>(cfg[4]);
            const int32_t B = static_cast<int32_t>(cfg[11]);
            const int32_t totalRows = B * H;
            const int32_t totalElems = totalRows * wOutAlign;
            const uint32_t xStride = cfg[6];
            const uint32_t accBaseOff = cfg[7];
            const uint32_t accStride = cfg[8];
            const uint32_t maskLOff = cfg[9];
            const uint32_t maskBytes = cfg[10];
            __ubuf__ T* const xC = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(xBaseOff));
            __ubuf__ uint16_t* const am = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(maskLOff + 2U * maskBytes));

            set_mask_count();
            set_vector_mask(0ULL, static_cast<uint64_t>(blkElems));
            vector_dup(xC - blkElems, static_cast<T>(0), 1, 1, 1, 8, 0);
            vector_dup(xC + totalElems, static_cast<T>(0), 1, 1, 1, 8, 0);
            set_vector_mask(0ULL, 32ULL);
            vector_dup(am, static_cast<uint16_t>(0xFFFFU), 1, 1, 1, 8, 0);
            if constexpr (sizeof(T) == 2) {
                set_vector_mask(0ULL, static_cast<uint64_t>(maskBytes));
                vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(maskLOff)),
                           static_cast<uint16_t>(0xFFFFU), 1, 1, 1, 8, 0);
            } else {
                set_vector_mask(0ULL, static_cast<uint64_t>(maskBytes >> 1));
                vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(maskLOff)),
                           0xFFFFFFFFU, 1, 1, 1, 8, 0);
            }
            set_vector_mask(0ULL, static_cast<uint64_t>(totalElems));
            if constexpr (IsSameType<T, half>::value && !HAS_BIAS) {
                vector_dup(reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(accBaseOff)), 0.0f, 1, 1, 1, 8, 0);
            }
            if (H > 1) {
                vector_dup(reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(accBaseOff + accStride)), 0.0f, 1, 1, 1, 8, 0);
                vector_dup(reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(accBaseOff + 2U * accStride)), 0.0f, 1, 1, 1, 8, 0);
            }
            set_flag(PIPE_V, PIPE_S, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
            am[0] = 0U;
            if constexpr (sizeof(T) == 2) {
                am[31] = 0U;
                reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(maskLOff))[0] = static_cast<uint16_t>(0x8000U);
                reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(maskLOff + maskBytes))[0] = static_cast<uint16_t>(0xFFFEU);
            } else {
                am[1] = 0U; am[30] = 0U; am[31] = 0U;
                reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(maskLOff))[0] = 0xFFFFFF80U;
                reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(maskLOff + maskBytes))[0] = 0xFFFFFFFEU;
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID2);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID2);

            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            __ubuf__ T* const xL = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(xBaseOff + xStride));
            __ubuf__ T* const xR = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(xBaseOff + 2U * xStride));
            set_mask_count();
            if constexpr (sizeof(T) == 2) {
                set_vector_mask(0ULL, static_cast<uint64_t>(totalElems + blkElems - 1));
                vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(xL), reinterpret_cast<__ubuf__ uint16_t*>(xC - blkElems),
                          reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(maskLOff)), 1, 1, 0, 8, 0);
                set_vector_mask(0ULL, static_cast<uint64_t>(totalElems + 1));
                vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(xR), reinterpret_cast<__ubuf__ uint16_t*>(xC),
                          reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(maskLOff + maskBytes)), 1, 1, 0, 8, 0);
            } else {
                set_vector_mask(0ULL, static_cast<uint64_t>(totalElems + blkElems - 1));
                vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(xL), reinterpret_cast<__ubuf__ uint32_t*>(xC - blkElems),
                          reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(maskLOff)), 1, 1, 0, 8, 0);
                set_vector_mask(0ULL, static_cast<uint64_t>(totalElems + 1));
                vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(xR), reinterpret_cast<__ubuf__ uint32_t*>(xC),
                          reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(maskLOff + maskBytes)), 1, 1, 0, 8, 0);
            }
            pipe_barrier(PIPE_V);
            TinyZeroColAnd8Fast<T>(xL, totalRows, wOutAlign, 0, am);
            if (wOutAlign == W) TinyZeroColAnd8Fast<T>(xR, totalRows, wOutAlign, wOutAlign - blkElems, am + 16);
            pipe_barrier(PIPE_V);
        }

        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);

        // 3-Accumulator Zero-Intra-KW-BAR Compute + Epilogue + MTE3!
        {
            const int32_t H = static_cast<int32_t>(cfg[1]);
            const int32_t W = static_cast<int32_t>(cfg[2]);
            const int32_t wOutAlign = static_cast<int32_t>(cfg[4]);
            const int32_t B = static_cast<int32_t>(cfg[11]);
            const int32_t planeElems = H * wOutAlign;
            const int32_t totalElems = B * planeElems;
            const int32_t hM1Elems = (H - 1) * wOutAlign;
            const uint32_t xStride = cfg[6];
            const uint32_t accBaseOff = cfg[7];
            const uint32_t accStride = cfg[8];
            __ubuf__ float* const acc0 = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(accBaseOff));
            __ubuf__ float* const acc1 = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(accBaseOff + accStride));
            __ubuf__ float* const acc2 = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(accBaseOff + 2U * accStride));
            const __ubuf__ T* const wUb = reinterpret_cast<const __ubuf__ T*>(static_cast<uintptr_t>(cfg[12]));

            set_mask_count();
            if constexpr (IsSameType<T, half>::value && HAS_BIAS) {
                const __ubuf__ float* const bUb = reinterpret_cast<const __ubuf__ float*>(static_cast<uintptr_t>(cfg[13]));
                set_vector_mask(0ULL, static_cast<uint64_t>(planeElems));
                #pragma clang loop unroll(disable)
                for (int32_t ch = 0; ch < B; ++ch) {
                    float bVal = bUb[ch];
                    vector_dup(acc0 + ch * planeElems, bVal, 1, 1, 1, 8, 0);
                }
                pipe_barrier(PIPE_V);
            }

            #pragma clang loop unroll(disable)
            for (int32_t pass = 0; pass < 3; ++pass) {
                const int32_t kw = (pass == 0) ? 1 : ((pass == 1) ? 0 : 2);
                __ubuf__ T* const xP = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(xBaseOff + static_cast<uint32_t>(pass) * xStride));
                set_vector_mask(0ULL, static_cast<uint64_t>(planeElems));
                #pragma clang loop unroll(disable)
                for (int32_t ch = 0; ch < B; ++ch) {
                    T wm = wUb[ch * 9 + 3 + kw];
                    if constexpr (IsSameType<T, float>::value) {
                        if (pass == 0) vmuls(acc0 + ch * planeElems, xP + ch * planeElems, wm, 1, 1, 1, 8, 8);
                        else vaxpy(acc0 + ch * planeElems, xP + ch * planeElems, wm, 1, 1, 1, 8, 8);
                    } else {
                        vaxpy(acc0 + ch * planeElems, xP + ch * planeElems, wm, 1, 1, 1, 8, 4);
                    }
                }
                if (H > 1) {
                    set_vector_mask(0ULL, static_cast<uint64_t>(hM1Elems));
                    #pragma clang loop unroll(disable)
                    for (int32_t ch = 0; ch < B; ++ch) {
                        T wt = wUb[ch * 9 + kw];
                        T wb = wUb[ch * 9 + 6 + kw];
                        vaxpy(acc1 + ch * planeElems + wOutAlign, xP + ch * planeElems, wt, 1, 1, 1, 8, srcRepStride);
                        vaxpy(acc2 + ch * planeElems, xP + ch * planeElems + wOutAlign, wb, 1, 1, 1, 8, srcRepStride);
                    }
                }
                pipe_barrier(PIPE_V);
            }

            if (H > 1) {
                set_vector_mask(0ULL, static_cast<uint64_t>(totalElems));
                vadd(acc0, acc0, acc1, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                vadd(acc0, acc0, acc2, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
            }

            if constexpr (HAS_BIAS && IsSameType<T, float>::value) {
                const __ubuf__ float* const bUb = reinterpret_cast<const __ubuf__ float*>(static_cast<uintptr_t>(cfg[13]));
                set_vector_mask(0ULL, static_cast<uint64_t>(planeElems));
                #pragma clang loop unroll(disable)
                for (int32_t ch = 0; ch < B; ++ch) {
                    float bVal = bUb[ch];
                    vadds(acc0 + ch * planeElems, acc0 + ch * planeElems, bVal, 1, 1, 1, 8, 8);
                }
            }

            __ubuf__ T* const yBuf = IsSameType<T, half>::value
                ? reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(xBaseOff))
                : reinterpret_cast<__ubuf__ T*>(acc0);
            if constexpr (IsSameType<T, half>::value) {
                set_vector_mask(0ULL, static_cast<uint64_t>(totalElems));
                vconv_f322f16r(yBuf, acc0, 1, 1, 1, 4, 8);
            }
            set_mask_norm();

            const uint64_t nextNc = p64[4] + static_cast<uint64_t>(B);
            const bool hasNext = (nextNc < p64[5]);
            if (hasNext) set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

            __gm__ T* const yDst = reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(p64[3])) +
                                   static_cast<int64_t>(p64[4]) * static_cast<int64_t>(H * W);
            if (wOutAlign == W && ((reinterpret_cast<uintptr_t>(yDst) & 31U) == 0U)) {
                copy_ubuf_to_gm(yDst, yBuf, 0, 1, static_cast<uint16_t>((static_cast<uint32_t>(totalElems * elemBytes)) >> 5), 0, 0);
            } else {
                TinyUbToGmAlign<T>(yDst, yBuf, static_cast<uint16_t>(B * H), static_cast<uint32_t>(W * elemBytes), 0U, 0U);
            }

            p64[4] = nextNc;
            if (hasNext) {
                set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                cfg[5] = 1U;
            }
        }
    }
}

// ============================================================================
// Helper: Load S1D1 kw strip for B channels into dst
// ============================================================================
template <typename T>
__aicore__ static inline bool TinyLoadS1D1Kw(
    __ubuf__ T* dst, const __gm__ T* xBase,
    int32_t W, int32_t W_out, int32_t pad, int32_t outBlocks, uint16_t totalInRows,
    int32_t kw, int32_t& writtenBlksOut, uint32_t& dstGapOut)
{
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
    constexpr int32_t blkElems = 32 / elemBytes;

    const int32_t iwFirst = kw - pad;
    const int32_t iwLast = W_out - 1 + kw - pad;
    const int32_t leftZeros = (iwFirst < 0) ? (-iwFirst) : 0;
    const int32_t validColBeg = iwFirst + leftZeros;
    const int32_t validColEnd = (iwLast + 1 < W) ? (iwLast + 1) : W;
    const int32_t validCols = validColEnd - validColBeg;
    writtenBlksOut = outBlocks;
    dstGapOut = 0U;
    if (validCols <= 0) return false;

    const int32_t totalWritten = leftZeros + validCols;
    const int32_t writtenBlks = TinyCeilDiv(totalWritten * elemBytes, 32);
    const uint8_t rightPad = static_cast<uint8_t>(writtenBlks * blkElems - totalWritten);
    const uint32_t dstGap = static_cast<uint32_t>(outBlocks - writtenBlks);
    const uint32_t srcGap = static_cast<uint32_t>((W - validCols) * elemBytes);
    writtenBlksOut = writtenBlks;
    dstGapOut = dstGap;

    const __gm__ T* const xSrc = xBase + validColBeg;
    if (leftZeros == 0 && validCols == W && W_out == W && ((W * elemBytes) & 31) == 0 &&
        ((reinterpret_cast<uintptr_t>(xSrc) & 31U) == 0U)) {
        const uint16_t burstBlks = static_cast<uint16_t>((static_cast<uint32_t>(totalInRows) * W * elemBytes) >> 5);
        copy_gm_to_ubuf(dst, const_cast<__gm__ T*>(xSrc), 0, 1, burstBlks, 0, 0);
    } else {
        TinyGmToUbAlign<T>(dst, xSrc, totalInRows, static_cast<uint32_t>(validCols * elemBytes),
                           static_cast<uint8_t>(leftZeros), rightPad, srcGap, dstGap);
    }
    return true;
}

// ============================================================================
// algoMode 5: TINY_S1D1 (dedicated __global__ entry, ZERO noinline spills, scalar flags!)
// ============================================================================
template <typename T, bool HAS_BIAS>
__aicore__ static inline void RunTinyS1D1Entry(
    const __gm__ T* __restrict__ xPtr,
    const __gm__ T* __restrict__ wPtr,
    const __gm__ float* __restrict__ bPtr,
    __gm__ T* __restrict__ yPtr,
    GM_ADDR tilingAddr)
{
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
    constexpr int32_t blkElems = 32 / elemBytes;

    const __gm__ DepthwiseConv2DTilingData* const td = TinyLoadTilingUb(tilingAddr);
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    if (blockIdx >= td->usedCores) return;
    const int64_t baseTasks = td->blockFactor;
    const int64_t formerNum = td->formerCores;
    const int64_t myTasks = (blockIdx < formerNum) ? (baseTasks + 1) : baseTasks;
    if (myTasks <= 0) return;
    const int64_t taskStart = (blockIdx < formerNum)
        ? (blockIdx * (baseTasks + 1))
        : (formerNum * (baseTasks + 1) + (blockIdx - formerNum) * baseTasks);

    const int32_t C = td->C;
    const int32_t H = td->H;
    const int32_t W = td->W;
    const int32_t kH = td->kH;
    const int32_t kW = td->kW;
    const int32_t H_out = td->HOut;
    const int32_t W_out = td->WOut;
    const int32_t pad = td->pad;
    const int32_t maxBatch = td->guardTail;
    const int32_t kSize = kH * kW;

    const int32_t wOutAlign = TinyCeilAlign(W_out, blkElems);
    const int32_t outBlocks = wOutAlign / blkElems;
    const int32_t inPlaneElems = H * wOutAlign;
    const int32_t outPlaneElems = H_out * wOutAlign;

    set_atomic_none();
    set_mask_norm();
    set_mov_pad_val(0);

    bool hasPrevBatch = false;
    int64_t done = 0;
    while (done < myTasks) {
        const int64_t nc0 = taskStart + done;
        const int32_t c0 = static_cast<int32_t>(nc0 % C);
        int64_t rem = myTasks - done;
        if (rem > static_cast<int64_t>(C - c0)) rem = static_cast<int64_t>(C - c0);
        const int32_t B = (rem > maxBatch) ? maxBatch : static_cast<int32_t>(rem);

        const int64_t baseInOff = nc0 * static_cast<int64_t>(H * W);
        const int64_t baseOutOff = nc0 * static_cast<int64_t>(H_out * W_out);
        const uint16_t totalInRows = static_cast<uint16_t>(B * H);
        const uint16_t totalOutRows = static_cast<uint16_t>(B * H_out);

        const uint32_t xKwBytes = static_cast<uint32_t>(B * inPlaneElems * elemBytes);
        const uint32_t accOff = TINY_UB_DATA_BASE + 2U * xKwBytes;
        const uint32_t accBytes = static_cast<uint32_t>(B * outPlaneElems) * 4U;
        const uint32_t yBytes = IsSameType<T, half>::value ? static_cast<uint32_t>(B * outPlaneElems * 2) : 0U;
        const uint32_t wOff = accOff + accBytes + yBytes;
        const uint32_t wBytesAlign = TinyAlignBytes32(static_cast<uint32_t>(B * kSize * elemBytes)) + 32U;
        const uint32_t bOff = wOff + wBytesAlign;

        __ubuf__ float* const acc = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(accOff));
        __ubuf__ T* const yBuf = IsSameType<T, half>::value
            ? reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(accOff + accBytes))
            : reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(accOff));
        __ubuf__ T* wUb = nullptr;
        __ubuf__ float* bUb = nullptr;

        if (hasPrevBatch) {
            set_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
            wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
        }

        const __gm__ T* const xBase = xPtr + baseInOff;
        int32_t wbCur = outBlocks;
        uint32_t dgCur = 0U;
        __ubuf__ T* const xKw0 = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(TINY_UB_DATA_BASE));
        bool okCur = TinyLoadS1D1Kw<T>(xKw0, xBase, W, W_out, pad, outBlocks, totalInRows, 0, wbCur, dgCur);
        if (okCur) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        TinyLoadWBAligned1D<T, HAS_BIAS>(
            reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(wOff)), wPtr, c0, B, kSize,
            reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(bOff)), bPtr,
            wUb, bUb);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);

        if (hasPrevBatch) {
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        }

        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(B * outPlaneElems));
        vector_dup(acc, 0.0f, 1, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        set_mask_norm();

        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);

        bool busy0 = false, busy1 = false;
        int32_t cur = 0;

        for (int32_t kw = 0; kw < kW; ++kw) {
            const int32_t nxt = cur ^ 1;
            int32_t wbNxt = outBlocks;
            uint32_t dgNxt = 0U;
            bool okNxt = false;
            if (kw + 1 < kW) {
                const event_t evNxt = (nxt == 0) ? EVENT_ID0 : EVENT_ID1;
                if (nxt == 0) {
                    if (busy0) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); busy0 = false; }
                } else {
                    if (busy1) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); busy1 = false; }
                }
                __ubuf__ T* const xNxt = reinterpret_cast<__ubuf__ T*>(
                    static_cast<uintptr_t>(TINY_UB_DATA_BASE + static_cast<uint32_t>(nxt) * xKwBytes));
                okNxt = TinyLoadS1D1Kw<T>(xNxt, xBase, W, W_out, pad, outBlocks, totalInRows, kw + 1, wbNxt, dgNxt);
                if (okNxt) set_flag(PIPE_MTE2, PIPE_V, evNxt);
            }

            if (okCur) {
                const event_t evCur = (cur == 0) ? EVENT_ID0 : EVENT_ID1;
                __ubuf__ T* const xCur = reinterpret_cast<__ubuf__ T*>(
                    static_cast<uintptr_t>(TINY_UB_DATA_BASE + static_cast<uint32_t>(cur) * xKwBytes));
                wait_flag(PIPE_MTE2, PIPE_V, evCur);
                if (dgCur > 0U) {
                    TinyZeroTrailingBlocks<T>(xCur, wbCur, outBlocks, static_cast<int32_t>(totalInRows));
                }

                set_mask_count();
                int32_t lastCnt = -1;
                for (int32_t kh = 0; kh < kH; ++kh) {
                    const int32_t base = kh - pad;
                    const int32_t ohBeg = (base >= 0) ? 0 : (-base);
                    int32_t ohEnd = H - base;
                    if (ohEnd > H_out) ohEnd = H_out;
                    if (ohBeg >= ohEnd) continue;

                    const int32_t cnt = (ohEnd - ohBeg) * wOutAlign;
                    if (cnt != lastCnt) {
                        set_vector_mask(0ULL, static_cast<uint64_t>(cnt));
                        lastCnt = cnt;
                    }
                    TinyTapPassUb<T>(acc, xCur, wUb, B, kSize, kh * kW + kw,
                                     ohBeg * wOutAlign, (base + ohBeg) * wOutAlign,
                                     outPlaneElems, inPlaneElems);
                }
                set_mask_norm();
                set_flag(PIPE_V, PIPE_MTE2, evCur);
                if (cur == 0) busy0 = true; else busy1 = true;
            }

            cur = nxt;
            okCur = okNxt;
            wbCur = wbNxt;
            dgCur = dgNxt;
        }
        if (busy0) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        if (busy1) wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);

        set_mask_count();
        if constexpr (HAS_BIAS) {
            set_vector_mask(0ULL, static_cast<uint64_t>(outPlaneElems));
            #pragma clang loop unroll(disable)
            for (int32_t ch = 0; ch < B; ++ch) {
                float bVal = bUb[ch];
                vadds(acc + ch * outPlaneElems, acc + ch * outPlaneElems, bVal, 1, 1, 1, 8, 8);
            }
            pipe_barrier(PIPE_V);
        }
        if constexpr (IsSameType<T, half>::value) {
            set_vector_mask(0ULL, static_cast<uint64_t>(B * outPlaneElems));
            vconv_f322f16r(yBuf, acc, 1, 1, 1, 4, 8);
            pipe_barrier(PIPE_V);
        }
        set_mask_norm();

        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

        __gm__ T* const yDst = yPtr + baseOutOff;
        if (((W_out * elemBytes) & 31) == 0 && ((reinterpret_cast<uintptr_t>(yDst) & 31U) == 0U)) {
            const uint16_t burstBlks = static_cast<uint16_t>((static_cast<uint32_t>(totalOutRows) * W_out * elemBytes) >> 5);
            copy_ubuf_to_gm(yDst, yBuf, 0, 1, burstBlks, 0, 0);
        } else {
            TinyUbToGmAlign<T>(yDst, yBuf, totalOutRows, static_cast<uint32_t>(W_out * elemBytes), 0U, 0U);
        }

        if (done + B < myTasks) {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            hasPrevBatch = true;
        }
        done += B;
    }
}

// ============================================================================
// algoMode 22: TINY_S2D1_MULTI (Dedicated Leaf Entry, myTasks > 1, hSplits == 1)
//   - TRUE ZERO-SPILL (kills ST30=50 / 5,756c callee-save & register spills!)
//   - Direct scalar __gm__ W/B reads (0 extra MTE2 serialization!)
//   - Per-channel 1-row zero-guarded pOdd -> ZERO inner MOVEMASK switches!
//   - 3-Accumulator (acc0, acc1, acc2) across B channels -> ZERO intra-kw BAR!
// ============================================================================
template <typename T, bool HAS_BIAS>
__aicore__ static inline void RunTinyS2D1MultiEntry(
    const __gm__ T* __restrict__ xPtr,
    const __gm__ T* __restrict__ wPtr,
    const __gm__ float* __restrict__ bPtr,
    __gm__ T* __restrict__ yPtr,
    GM_ADDR tilingAddr)
{
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
    constexpr int32_t blkElems = 32 / elemBytes;
    constexpr uint16_t srcRepStride = (sizeof(T) == 2) ? 4U : 8U;
    constexpr uint32_t xRawOff = 512U;

    __ubuf__ volatile uint32_t* const cfg = reinterpret_cast<__ubuf__ volatile uint32_t*>(static_cast<uintptr_t>(0U));
    __ubuf__ volatile uint64_t* const p64 = reinterpret_cast<__ubuf__ volatile uint64_t*>(static_cast<uintptr_t>(64U));
    {
        const __gm__ DepthwiseConv2DTilingData* const td = TinyLoadTilingUb(tilingAddr);
        const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
        if (blockIdx >= td->usedCores) return;
        const int64_t baseTasks = td->blockFactor;
        const int64_t formerNum = td->formerCores;
        const int64_t myTasks = (blockIdx < formerNum) ? (baseTasks + 1) : baseTasks;
        if (myTasks <= 0) return;
        const int64_t taskStart = (blockIdx < formerNum)
            ? (blockIdx * (baseTasks + 1))
            : (formerNum * (baseTasks + 1) + (blockIdx - formerNum) * baseTasks);
        const int32_t W_in = td->W;
        const int32_t W_out = (W_in + 1) >> 1;
        cfg[0] = static_cast<uint32_t>(td->C);
        cfg[1] = static_cast<uint32_t>(td->H);
        cfg[2] = static_cast<uint32_t>(W_in);
        cfg[3] = static_cast<uint32_t>(td->guardTail);
        cfg[4] = static_cast<uint32_t>(TinyCeilAlign(W_out, blkElems));
        cfg[5] = 0U; // hasPrevBatch
        p64[0] = reinterpret_cast<uint64_t>(xPtr);
        p64[1] = reinterpret_cast<uint64_t>(wPtr);
        p64[2] = reinterpret_cast<uint64_t>(bPtr);
        p64[3] = reinterpret_cast<uint64_t>(yPtr);
        p64[4] = static_cast<uint64_t>(taskStart);
        p64[5] = static_cast<uint64_t>(taskStart + myTasks);
    }

    set_atomic_none();
    set_mask_norm();
    set_mov_pad_val(0);

    while (p64[4] < p64[5]) {
        int32_t writtenBlks = 0;
        uint32_t dstGap = 0U;
        {
            const int64_t nc0 = static_cast<int64_t>(p64[4]);
            const int32_t C = static_cast<int32_t>(cfg[0]);
            const int32_t H = static_cast<int32_t>(cfg[1]);
            const int32_t W = static_cast<int32_t>(cfg[2]);
            const int32_t maxBatch = static_cast<int32_t>(cfg[3]);
            const int32_t wOutAlign = static_cast<int32_t>(cfg[4]);
            const int32_t c0 = (nc0 < C) ? static_cast<int32_t>(nc0) : static_cast<int32_t>(nc0 % C);
            int64_t rem = static_cast<int64_t>(p64[5]) - nc0;
            if (rem > static_cast<int64_t>(C - c0)) rem = static_cast<int64_t>(C - c0);
            const int32_t B = (rem > maxBatch) ? maxBatch : static_cast<int32_t>(rem);
            const int32_t H_out = (H + 1) >> 1;
            const int32_t nOdd = H >> 1;
            const int32_t totalOutElems = B * H_out * wOutAlign;
            const int32_t totalShiftElems = B * H * wOutAlign;
            const uint32_t rowBytes = static_cast<uint32_t>(wOutAlign * elemBytes);
            const uint32_t xRawBytes = static_cast<uint32_t>(totalShiftElems * 2 * elemBytes);
            const uint32_t pNeedBytes = static_cast<uint32_t>(B * H_out + 1 + B * (nOdd + 1)) * rowBytes + 512U;
            const uint32_t xRawSlot = (xRawBytes > pNeedBytes) ? xRawBytes : pNeedBytes;
            const uint32_t shBaseOff = TinyAlignMod2048(xRawOff + xRawSlot, 768U);
            const uint32_t shStride = TinyAlign512Odd(static_cast<uint32_t>(totalShiftElems * elemBytes) + 64U);
            const uint32_t accBaseOff = TinyAlignMod2048(shBaseOff + 3U * shStride, 1536U);
            const uint32_t accStride = TinyAlign512Odd(static_cast<uint32_t>(totalOutElems) * 4U);
            const uint32_t maskBytes = TinyAlignBytes32(static_cast<uint32_t>((totalShiftElems + blkElems + 7) >> 3));
            const uint32_t maskOff = accBaseOff + 3U * accStride;

            cfg[6]  = shBaseOff;
            cfg[7]  = shStride;
            cfg[8]  = accBaseOff;
            cfg[9]  = accStride;
            cfg[10] = static_cast<uint32_t>(c0);
            cfg[11] = static_cast<uint32_t>(B);
            cfg[14] = maskOff;
            cfg[15] = maskBytes;

            const __gm__ T* const xBase = reinterpret_cast<const __gm__ T*>(static_cast<uintptr_t>(p64[0])) +
                                          nc0 * static_cast<int64_t>(H * W);
            __ubuf__ T* const xRaw = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(xRawOff));
            const uint16_t totalInRows = static_cast<uint16_t>(B * H);
            writtenBlks = (2 * wOutAlign) / blkElems;
            if (W == 2 * wOutAlign && ((reinterpret_cast<uintptr_t>(xBase) & 31U) == 0U)) {
                copy_gm_to_ubuf(xRaw, const_cast<__gm__ T*>(xBase), 0, 1,
                                static_cast<uint16_t>((static_cast<uint32_t>(totalInRows) * W * elemBytes) >> 5), 0, 0);
            } else {
                const int32_t inOutBlocks = writtenBlks;
                writtenBlks = TinyCeilDiv(W * elemBytes, 32);
                const uint8_t rightPad = static_cast<uint8_t>(writtenBlks * blkElems - W);
                dstGap = static_cast<uint32_t>(inOutBlocks - writtenBlks);
                TinyGmToUbAlign<T>(xRaw, xBase, totalInRows, static_cast<uint32_t>(W * elemBytes),
                                   0, rightPad, 0U, dstGap);
            }
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }

        if (cfg[5] != 0U) {
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        }

        // Initialize guards/masks/acc1/acc2 overlapped behind xRaw MTE2 (direct L2-hot __gm__ w/b proven -0.51 us on TC05!)
        {
            const int32_t H = static_cast<int32_t>(cfg[1]);
            const int32_t wOutAlign = static_cast<int32_t>(cfg[4]);
            const int32_t B = static_cast<int32_t>(cfg[11]);
            const int32_t H_out = (H + 1) >> 1;
            const int32_t totalOutElems = B * H_out * wOutAlign;
            const int32_t totalShiftElems = B * H * wOutAlign;
            const uint32_t shBaseOff = cfg[6];
            const uint32_t shStride = cfg[7];
            const uint32_t accBaseOff = cfg[8];
            const uint32_t accStride = cfg[9];
            const uint32_t maskOff = cfg[14];
            const uint32_t maskBytes = cfg[15];

            __ubuf__ T* const xRaw    = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(xRawOff));
            __ubuf__ T* const xEven   = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(shBaseOff));
            __ubuf__ T* const xOdd    = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(shBaseOff + shStride));
            __ubuf__ T* const xShift0 = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(shBaseOff + 2U * shStride));
            __ubuf__ uint16_t* const am16 = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(maskOff + maskBytes));

            set_mask_count();
            if constexpr (IsSameType<T, half>::value) {
                set_vector_mask(0ULL, static_cast<uint64_t>(totalOutElems));
                if constexpr (!HAS_BIAS) {
                    vector_dup(reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(accBaseOff)), 0.0f, 1, 1, 1, 8, 0);
                }
                vector_dup(reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(accBaseOff + accStride)), 0.0f, 1, 1, 1, 8, 0);
                vector_dup(reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(accBaseOff + 2U * accStride)), 0.0f, 1, 1, 1, 8, 0);
            }
            set_vector_mask(0ULL, static_cast<uint64_t>(blkElems));
            vector_dup(xOdd - blkElems, static_cast<T>(0), 1, 1, 1, 8, 0);
            set_vector_mask(0ULL, 16ULL);
            vector_dup(am16, static_cast<uint16_t>(0xFFFFU), 1, 1, 1, 8, 0);
            if constexpr (sizeof(T) == 2) {
                set_vector_mask(0ULL, static_cast<uint64_t>(maskBytes >> 1));
                vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(maskOff)),
                           static_cast<uint16_t>(0xFFFFU), 1, 1, 1, 8, 0);
            } else {
                set_vector_mask(0ULL, static_cast<uint64_t>(maskBytes >> 2));
                vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(maskOff)),
                           0xFFFFFFFFU, 1, 1, 1, 8, 0);
            }
            set_flag(PIPE_V, PIPE_S, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
            am16[0] = 0U;
            if constexpr (sizeof(T) == 2) {
                reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(maskOff))[0] = static_cast<uint16_t>(0x8000U);
            } else {
                am16[1] = 0U;
                reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(maskOff))[0] = 0xFFFFFF80U;
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID2);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID2);

            if constexpr (IsSameType<T, half>::value && HAS_BIAS) {
                const int32_t c0 = static_cast<int32_t>(cfg[10]);
                const int32_t outPl = H_out * wOutAlign;
                const __gm__ float* const bBase = reinterpret_cast<const __gm__ float*>(static_cast<uintptr_t>(p64[2])) + c0;
                set_vector_mask(0ULL, static_cast<uint64_t>(outPl));
                #pragma clang loop unroll(disable)
                for (int32_t ch = 0; ch < B; ++ch) {
                    float bVal = bBase[ch];
                    vector_dup(reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(accBaseOff)) + ch * outPl, bVal, 1, 1, 1, 8, 0);
                }
            }

            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            if (dstGap > 0U) {
                TinyZeroTrailingBlocks<T>(xRaw, writtenBlks, (2 * wOutAlign) / blkElems, B * H);
            }

            set_mask_count();
            set_vector_mask(0ULL, static_cast<uint64_t>(2 * totalShiftElems));
            if constexpr (sizeof(T) == 2) {
                __ubuf__ uint16_t* const s = reinterpret_cast<__ubuf__ uint16_t*>(xRaw);
                vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(xEven), s, s, 1, 1, 1, 8, 0);
                vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(xOdd),  s, s, 1, 1, 2, 8, 0);
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, static_cast<uint64_t>(totalShiftElems + blkElems - 1));
                vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(xShift0),
                          reinterpret_cast<__ubuf__ uint16_t*>(xOdd - blkElems),
                          reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(maskOff)),
                          1, 1, 0, 8, 0);
            } else {
                __ubuf__ uint32_t* const s = reinterpret_cast<__ubuf__ uint32_t*>(xRaw);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(xEven), s, s, 1, 1, 1, 8, 0);
                vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(xOdd),  s, s, 1, 1, 2, 8, 0);
                pipe_barrier(PIPE_V);
                set_vector_mask(0ULL, static_cast<uint64_t>(totalShiftElems + blkElems - 1));
                vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(xShift0),
                          reinterpret_cast<__ubuf__ uint32_t*>(xOdd - blkElems),
                          reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(maskOff)),
                          1, 1, 0, 8, 0);
            }
            pipe_barrier(PIPE_V);
            TinyZeroColAnd8Fast<T>(xShift0, B * H, wOutAlign, 0, am16);
        }

        // Zero-MOVEMASK + 3-Acc Zero-BAR compute inside dead xRaw slot!
        {
            const int32_t vH = static_cast<int32_t>(cfg[1]);
            const int32_t vWAlign = static_cast<int32_t>(cfg[4]);
            const int32_t c0 = static_cast<int32_t>(cfg[10]);
            const int32_t vB = static_cast<int32_t>(cfg[11]);
            const int32_t vHOut = (vH + 1) >> 1;
            const int32_t nOdd = vH >> 1;
            const int32_t vOutPl = vHOut * vWAlign;
            const int32_t oddStride = (nOdd + 1) * vWAlign;
            const uint16_t rowBlks = static_cast<uint16_t>((vWAlign * elemBytes) >> 5);
            const uint32_t pEvenBytes = static_cast<uint32_t>(vB * vOutPl * elemBytes);
            const uint32_t pOddBaseOff = xRawOff + ((pEvenBytes + 511U) & ~511U);
            const uint32_t shBaseOff = cfg[6];
            const uint32_t shStride = cfg[7];
            const uint32_t accBaseOff = cfg[8];
            const uint32_t accStride = cfg[9];
            __ubuf__ T* const pEven = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(xRawOff));
            __ubuf__ T* const pOddBase = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(pOddBaseOff));
            __ubuf__ float* const acc0 = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(accBaseOff));
            __ubuf__ float* const acc1 = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(accBaseOff + accStride));
            __ubuf__ float* const acc2 = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(accBaseOff + 2U * accStride));
            const __gm__ T* const wBase = reinterpret_cast<const __gm__ T*>(static_cast<uintptr_t>(p64[1])) +
                                          static_cast<int64_t>(c0) * 9;

            set_mask_count();
            set_vector_mask(0ULL, static_cast<uint64_t>(vWAlign));
            #pragma clang loop unroll(disable)
            for (int32_t ch = 0; ch <= vB; ++ch) {
                vector_dup(pOddBase + ch * oddStride, static_cast<T>(0), 1, 1, 1, 8, 0);
            }
            pipe_barrier(PIPE_V);

            // ONE SINGLE mask set for ALL 9*B taps!
            set_vector_mask(0ULL, static_cast<uint64_t>(vOutPl));
            #pragma clang loop unroll(disable)
            for (int32_t kw = 0; kw < 3; ++kw) {
                const uint32_t shIdx = (kw == 0) ? 2U : ((kw == 1) ? 0U : 1U);
                __ubuf__ T* const xP = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(shBaseOff + shIdx * shStride));
                const int32_t totEven = vB * vHOut;
                copy_ubuf_to_ubuf(pEven, xP, 0, static_cast<uint16_t>(totEven), rowBlks,
                                  (totEven > 1) ? rowBlks : 0U, 0U);
                if (nOdd > 0) {
                    #pragma clang loop unroll(disable)
                    for (int32_t ch = 0; ch < vB; ++ch) {
                        copy_ubuf_to_ubuf(pOddBase + ch * oddStride + vWAlign,
                                          xP + (ch * vH + 1) * vWAlign, 0,
                                          static_cast<uint16_t>(nOdd), rowBlks,
                                          (nOdd > 1) ? rowBlks : 0U, 0U);
                    }
                }
                pipe_barrier(PIPE_V);

                #pragma clang loop unroll(disable)
                for (int32_t ch = 0; ch < vB; ++ch) {
                    const __gm__ T* const wc = wBase + ch * 9;
                    __ubuf__ T* const pOc = pOddBase + ch * oddStride + vWAlign;
                    T w1 = wc[3 + kw], w0 = wc[kw], w2 = wc[6 + kw];
                    if constexpr (IsSameType<T, float>::value) {
                        if (kw == 0) {
                            vmuls(acc0 + ch * vOutPl, pEven + ch * vOutPl, w1, 1, 1, 1, 8, 8);
                            vmuls(acc1 + ch * vOutPl, pOc - vWAlign, w0, 1, 1, 1, 8, 8);
                            vmuls(acc2 + ch * vOutPl, pOc, w2, 1, 1, 1, 8, 8);
                        } else {
                            vaxpy(acc0 + ch * vOutPl, pEven + ch * vOutPl, w1, 1, 1, 1, 8, 8);
                            vaxpy(acc1 + ch * vOutPl, pOc - vWAlign, w0, 1, 1, 1, 8, 8);
                            vaxpy(acc2 + ch * vOutPl, pOc, w2, 1, 1, 1, 8, 8);
                        }
                    } else {
                        vaxpy(acc0 + ch * vOutPl, pEven + ch * vOutPl, w1, 1, 1, 1, 8, srcRepStride);
                        vaxpy(acc1 + ch * vOutPl, pOc - vWAlign, w0, 1, 1, 1, 8, srcRepStride);
                        vaxpy(acc2 + ch * vOutPl, pOc, w2, 1, 1, 1, 8, srcRepStride);
                    }
                }
                pipe_barrier(PIPE_V);
            }
        }

        // Reduce acc0+acc1+acc2 -> bias/vconv -> MTE3
        {
            const int32_t vHOut = (static_cast<int32_t>(cfg[1]) + 1) >> 1;
            const int32_t vWOut = (static_cast<int32_t>(cfg[2]) + 1) >> 1;
            const int32_t c0 = static_cast<int32_t>(cfg[10]);
            const int32_t vB = static_cast<int32_t>(cfg[11]);
            const int32_t vOutPl = vHOut * static_cast<int32_t>(cfg[4]);
            const int32_t totOut = vB * vOutPl;
            const uint32_t accBaseOff = cfg[8];
            const uint32_t accStride = cfg[9];
            __ubuf__ float* const acc0 = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(accBaseOff));
            __ubuf__ float* const acc1 = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(accBaseOff + accStride));
            __ubuf__ float* const acc2 = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(accBaseOff + 2U * accStride));
            __ubuf__ T* const yBuf = IsSameType<T, half>::value
                ? reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(cfg[6]))
                : reinterpret_cast<__ubuf__ T*>(acc0);

            set_mask_count();
            set_vector_mask(0ULL, static_cast<uint64_t>(totOut));
            vadd(acc0, acc0, acc1, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(acc0, acc0, acc2, 1, 1, 1, 1, 8, 8, 8);
            if constexpr (HAS_BIAS && IsSameType<T, float>::value) {
                pipe_barrier(PIPE_V);
                const __gm__ float* const bBase = reinterpret_cast<const __gm__ float*>(static_cast<uintptr_t>(p64[2])) + c0;
                set_vector_mask(0ULL, static_cast<uint64_t>(vOutPl));
                #pragma clang loop unroll(disable)
                for (int32_t ch = 0; ch < vB; ++ch) {
                    float bVal = bBase[ch];
                    vadds(acc0 + ch * vOutPl, acc0 + ch * vOutPl, bVal, 1, 1, 1, 8, 8);
                }
            }
            if constexpr (IsSameType<T, half>::value) {
                pipe_barrier(PIPE_V);
                vconv_f322f16r(yBuf, acc0, 1, 1, 1, 4, 8);
            }
            set_mask_norm();

            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

            const uint16_t totalOutRows = static_cast<uint16_t>(vB * vHOut);
            __gm__ T* const yDst = reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(p64[3])) +
                                   static_cast<int64_t>(p64[4]) * static_cast<int64_t>(vHOut * vWOut);
            if (((vWOut * elemBytes) & 31) == 0 && ((reinterpret_cast<uintptr_t>(yDst) & 31U) == 0U)) {
                const uint16_t burstBlks = static_cast<uint16_t>((static_cast<uint32_t>(totalOutRows) * vWOut * elemBytes) >> 5);
                copy_ubuf_to_gm(yDst, yBuf, 0, 1, burstBlks, 0, 0);
            } else {
                TinyUbToGmAlign<T>(yDst, yBuf, totalOutRows, static_cast<uint32_t>(vWOut * elemBytes), 0U, 0U);
            }

            const uint64_t nextNc = p64[4] + static_cast<uint64_t>(vB);
            p64[4] = nextNc;
            if (nextNc < p64[5]) {
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                cfg[5] = 1U;
            }
        }
    }
}

// ============================================================================
// algoMode 9: TINY_S2D1_SINGLE v4 (TRUE ZERO-SPILL ST30=0: base+stride layout!)
// ============================================================================
template <typename T, bool HAS_BIAS>
__aicore__ static inline void RunTinyS2D1Entry(
    const __gm__ T* __restrict__ xPtr,
    const __gm__ T* __restrict__ wPtr,
    const __gm__ float* __restrict__ bPtr,
    __gm__ T* __restrict__ yPtr,
    GM_ADDR tilingAddr)
{
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
    constexpr int32_t blkElems = 32 / elemBytes;
    constexpr uint16_t srcRepStride = (sizeof(T) == 2) ? 4U : 8U;
    constexpr uint32_t xRawOff = 512U;

    const __gm__ DepthwiseConv2DTilingData* const td = TinyLoadTilingUb(tilingAddr);
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    if (blockIdx >= td->usedCores) return;

    const int32_t C = td->C;
    const int32_t H = td->H;
    const int32_t W = td->W;
    const int32_t H_out = (H + 1) >> 1;
    const int32_t W_out = (W + 1) >> 1;
    const int32_t hSplits = (td->hSplits > 1U) ? static_cast<int32_t>(td->hSplits) : 1;

    const int64_t nc = (hSplits == 1) ? blockIdx : (blockIdx / hSplits);
    int32_t ohBeg = 0;
    int32_t curHOut = H_out;
    if (hSplits > 1) {
        const int32_t hb = static_cast<int32_t>(blockIdx % hSplits);
        const int32_t baseHOut = H_out / hSplits;
        const int32_t remHOut = H_out % hSplits;
        ohBeg = (hb < remHOut) ? (hb * (baseHOut + 1)) : (remHOut * (baseHOut + 1) + (hb - remHOut) * baseHOut);
        curHOut = (hb < remHOut) ? (baseHOut + 1) : baseHOut;
    }
    const bool oh0Zero = (ohBeg == 0);
    const int32_t ihBeg = oh0Zero ? 0 : (ohBeg * 2 - 1);
    const int32_t ihRawEnd = (ohBeg + curHOut - 1) * 2 + 2;
    const int32_t curHIn = ((ihRawEnd < H) ? ihRawEnd : H) - ihBeg;

    const int32_t wOutAlign = TinyCeilAlign(W_out, blkElems);
    const int32_t outPl = curHOut * wOutAlign;
    const int32_t shiftElems = curHIn * wOutAlign;
    const int32_t nEven = (curHIn + 1) >> 1;
    const int32_t nOdd = curHIn >> 1;

    set_atomic_none();
    set_mask_norm();
    set_mov_pad_val(0);

    // 1. Fire ONLY xRaw MTE2 IMMEDIATELY!
    int32_t writtenBlks = (2 * wOutAlign) / blkElems;
    uint32_t dstGap = 0U;
    {
        __ubuf__ T* const xRaw = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(xRawOff));
        const __gm__ T* const xBase = xPtr + (nc * static_cast<int64_t>(H) + ihBeg) * static_cast<int64_t>(W);
        if (W == 2 * wOutAlign && ((reinterpret_cast<uintptr_t>(xBase) & 31U) == 0U)) {
            copy_gm_to_ubuf(xRaw, const_cast<__gm__ T*>(xBase), 0, 1,
                            static_cast<uint16_t>((static_cast<uint32_t>(curHIn * W * elemBytes)) >> 5), 0, 0);
        } else {
            const int32_t inOutBlocks = writtenBlks;
            writtenBlks = TinyCeilDiv(W * elemBytes, 32);
            const uint8_t rightPad = static_cast<uint8_t>(writtenBlks * blkElems - W);
            dstGap = static_cast<uint32_t>(inOutBlocks - writtenBlks);
            TinyGmToUbAlign<T>(xRaw, xBase, static_cast<uint16_t>(curHIn), static_cast<uint32_t>(W * elemBytes),
                               0, rightPad, 0U, dstGap);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }

    // Compact base+stride UB layout (5 integers instead of 14 -> ST30=0!)
    const uint32_t rowBytes = static_cast<uint32_t>(wOutAlign * elemBytes);
    const uint16_t rowBlks = static_cast<uint16_t>(rowBytes >> 5);
    const uint32_t shBaseOff  = TinyAlignMod2048(xRawOff + static_cast<uint32_t>(shiftElems * 2 * elemBytes), 512U);
    const uint32_t shStride   = TinyAlign512Odd(static_cast<uint32_t>(shiftElems * elemBytes) + 64U);
    const uint32_t pEOffRel   = 0U;
    const uint32_t pOOffRel   = TinyAlign512Odd(static_cast<uint32_t>(nEven + 1) * rowBytes);
    const uint32_t pBaseOff   = TinyAlignMod2048(shBaseOff + 3U * shStride, 0U);
    const uint32_t pStride    = TinyAlign512Odd(pOOffRel + static_cast<uint32_t>(nOdd + 2) * rowBytes);
    const uint32_t accBaseOff = TinyAlignMod2048(pBaseOff + 3U * pStride, 1536U);
    const uint32_t accStride  = TinyAlign512Odd(static_cast<uint32_t>(outPl) * 4U);
    const uint32_t maskBytes  = TinyAlignBytes32(static_cast<uint32_t>((shiftElems + blkElems + 7) >> 3));
    const uint32_t maskOff    = accBaseOff + 3U * accStride;
    const uint32_t wOff       = maskOff + maskBytes + 32U;
    const uint32_t bOff       = wOff + 96U;

    const int32_t c0 = (nc < C) ? static_cast<int32_t>(nc) : static_cast<int32_t>(nc % C);
    __ubuf__ T* wUb = nullptr;
    __ubuf__ float* bUb = nullptr;
    TinyLoadWBAligned1D<T, HAS_BIAS>(
        reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(wOff)), wPtr, c0, 1, 9,
        reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(bOff)), bPtr,
        wUb, bUb);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);

    // 2. Hidden behind xRaw + w/b MTE2: init guard rows + masks + FP16 acc1/acc2!
    {
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(wOutAlign));
        #pragma clang loop unroll(disable)
        for (int32_t k = 0; k < 3; ++k) {
            const uint32_t kb = pBaseOff + static_cast<uint32_t>(k) * pStride;
            __ubuf__ T* const pEk = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(kb + pEOffRel));
            __ubuf__ T* const pOk = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(kb + pOOffRel)) + wOutAlign;
            vector_dup(pEk + nEven * wOutAlign, static_cast<T>(0), 1, 1, 1, 8, 0);
            vector_dup(pOk - wOutAlign, static_cast<T>(0), 1, 1, 1, 8, 0);
            vector_dup(pOk + nOdd * wOutAlign, static_cast<T>(0), 1, 1, 1, 8, 0);
        }
        set_vector_mask(0ULL, static_cast<uint64_t>(blkElems));
        vector_dup(reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(shBaseOff + shStride)) - blkElems, static_cast<T>(0), 1, 1, 1, 8, 0);
        set_vector_mask(0ULL, 16ULL);
        vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(maskOff + maskBytes)),
                   static_cast<uint16_t>(0xFFFFU), 1, 1, 1, 8, 0);
        if constexpr (sizeof(T) == 2) {
            set_vector_mask(0ULL, static_cast<uint64_t>(maskBytes >> 1));
            vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(maskOff)),
                       static_cast<uint16_t>(0xFFFFU), 1, 1, 1, 8, 0);
        } else {
            set_vector_mask(0ULL, static_cast<uint64_t>(maskBytes >> 2));
            vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(maskOff)),
                       0xFFFFFFFFU, 1, 1, 1, 8, 0);
        }
        if constexpr (IsSameType<T, half>::value) {
            set_vector_mask(0ULL, static_cast<uint64_t>(outPl));
            if constexpr (!HAS_BIAS) vector_dup(reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(accBaseOff)), 0.0f, 1, 1, 1, 8, 0);
            vector_dup(reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(accBaseOff + accStride)), 0.0f, 1, 1, 1, 8, 0);
            vector_dup(reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(accBaseOff + 2U * accStride)), 0.0f, 1, 1, 1, 8, 0);
        }
        set_flag(PIPE_V, PIPE_S, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID2);

        __ubuf__ uint16_t* const am16 = reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(maskOff + maskBytes));
        am16[0] = 0U;
        if constexpr (sizeof(T) == 2) {
            reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(maskOff))[0] = static_cast<uint16_t>(0x8000U);
        } else {
            am16[1] = 0U;
            reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(maskOff))[0] = 0xFFFFFF80U;
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    }

    // 3. xRaw arrived! Deinterleave columns (xEven=slot0, xOdd=slot1, xShift0=slot2)!
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (dstGap > 0U) {
        TinyZeroTrailingBlocks<T>(reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(xRawOff)), writtenBlks, (2 * wOutAlign) / blkElems, curHIn);
    }
    {
        __ubuf__ T* const xRaw  = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(xRawOff));
        __ubuf__ T* const xEven = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(shBaseOff));
        __ubuf__ T* const xOdd  = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(shBaseOff + shStride));
        __ubuf__ T* const xSh0  = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(shBaseOff + 2U * shStride));
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(2 * shiftElems));
        if constexpr (sizeof(T) == 2) {
            __ubuf__ uint16_t* const s = reinterpret_cast<__ubuf__ uint16_t*>(xRaw);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(xEven), s, s, 1, 1, 1, 8, 0);
            vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(xOdd),  s, s, 1, 1, 2, 8, 0);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, static_cast<uint64_t>(shiftElems + blkElems - 1));
            vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(xSh0),
                      reinterpret_cast<__ubuf__ uint16_t*>(xOdd - blkElems),
                      reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(maskOff)), 1, 1, 0, 8, 0);
        } else {
            __ubuf__ uint32_t* const s = reinterpret_cast<__ubuf__ uint32_t*>(xRaw);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(xEven), s, s, 1, 1, 1, 8, 0);
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(xOdd),  s, s, 1, 1, 2, 8, 0);
            pipe_barrier(PIPE_V);
            set_vector_mask(0ULL, static_cast<uint64_t>(shiftElems + blkElems - 1));
            vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(xSh0),
                      reinterpret_cast<__ubuf__ uint32_t*>(xOdd - blkElems),
                      reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(maskOff)), 1, 1, 0, 8, 0);
        }
        // Overlap pE1/pO1 + pE2/pO2 row deinterleave with xShift0 vreducev2!
        __ubuf__ T* const pE1 = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(pBaseOff + pStride));
        __ubuf__ T* const pO1 = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(pBaseOff + pStride + pOOffRel)) + wOutAlign;
        __ubuf__ T* const pE2 = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(pBaseOff + 2U * pStride));
        __ubuf__ T* const pO2 = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(pBaseOff + 2U * pStride + pOOffRel)) + wOutAlign;
        copy_ubuf_to_ubuf(pE1, xEven, 0, static_cast<uint16_t>(nEven), rowBlks, (nEven > 1) ? rowBlks : 0U, 0U);
        copy_ubuf_to_ubuf(pE2, xOdd,  0, static_cast<uint16_t>(nEven), rowBlks, (nEven > 1) ? rowBlks : 0U, 0U);
        if (nOdd > 0) {
            copy_ubuf_to_ubuf(pO1, xEven + wOutAlign, 0, static_cast<uint16_t>(nOdd), rowBlks, (nOdd > 1) ? rowBlks : 0U, 0U);
            copy_ubuf_to_ubuf(pO2, xOdd  + wOutAlign, 0, static_cast<uint16_t>(nOdd), rowBlks, (nOdd > 1) ? rowBlks : 0U, 0U);
        }
        pipe_barrier(PIPE_V);

        TinyZeroColAnd8Fast<T>(xSh0, curHIn, wOutAlign, 0,
                               reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(maskOff + maskBytes)));
        pipe_barrier(PIPE_V);

        __ubuf__ T* const pE0 = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(pBaseOff));
        __ubuf__ T* const pO0 = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(pBaseOff + pOOffRel)) + wOutAlign;
        copy_ubuf_to_ubuf(pE0, xSh0, 0, static_cast<uint16_t>(nEven), rowBlks, (nEven > 1) ? rowBlks : 0U, 0U);
        if (nOdd > 0) {
            copy_ubuf_to_ubuf(pO0, xSh0 + wOutAlign, 0, static_cast<uint16_t>(nOdd), rowBlks, (nOdd > 1) ? rowBlks : 0U, 0U);
        }
    }

    // 4. All 9 taps across 3 independent accumulators (w/b MTE2 guaranteed finished!)
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    __ubuf__ float* const acc0 = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(accBaseOff));
    __ubuf__ float* const acc1 = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(accBaseOff + accStride));
    __ubuf__ float* const acc2 = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(accBaseOff + 2U * accStride));

    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(outPl));
    if constexpr (IsSameType<T, half>::value && HAS_BIAS) {
        float bVal = bUb[0];
        vector_dup(acc0, bVal, 1, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
    }
    #pragma clang loop unroll(disable)
    for (int32_t pass = 0; pass < 3; ++pass) {
        const int32_t kw = (pass == 0) ? 1 : ((pass == 1) ? 2 : 0);
        const uint32_t kb = pBaseOff + static_cast<uint32_t>(kw) * pStride;
        __ubuf__ T* const pEk = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(kb));
        __ubuf__ T* const pOk = reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(kb + pOOffRel)) + wOutAlign;
        __ubuf__ T* const s1 = oh0Zero ? pEk : pOk;
        __ubuf__ T* const s0 = oh0Zero ? (pOk - wOutAlign) : pEk;
        __ubuf__ T* const s2 = oh0Zero ? pOk : (pEk + wOutAlign);
        T wm = wUb[3 + kw], wt = wUb[kw], wb = wUb[6 + kw];
        if constexpr (IsSameType<T, float>::value) {
            if (pass == 0) {
                vmuls(acc0, s1, wm, 1, 1, 1, 8, 8);
                vmuls(acc1, s0, wt, 1, 1, 1, 8, 8);
                vmuls(acc2, s2, wb, 1, 1, 1, 8, 8);
            } else {
                vaxpy(acc0, s1, wm, 1, 1, 1, 8, 8);
                vaxpy(acc1, s0, wt, 1, 1, 1, 8, 8);
                vaxpy(acc2, s2, wb, 1, 1, 1, 8, 8);
            }
        } else {
            vaxpy(acc0, s1, wm, 1, 1, 1, 8, 4);
            vaxpy(acc1, s0, wt, 1, 1, 1, 8, 4);
            vaxpy(acc2, s2, wb, 1, 1, 1, 8, 4);
        }
        if (pass == 0 || pass == 2 || outPl < 768) pipe_barrier(PIPE_V);
    }

    vadd(acc0, acc0, acc1, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(acc0, acc0, acc2, 1, 1, 1, 1, 8, 8, 8);
    if constexpr (HAS_BIAS && IsSameType<T, float>::value) {
        pipe_barrier(PIPE_V);
        float bVal = bUb[0];
        vadds(acc0, acc0, bVal, 1, 1, 1, 8, 8);
    }
    __ubuf__ T* const yBuf = IsSameType<T, half>::value
        ? reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(shBaseOff))
        : reinterpret_cast<__ubuf__ T*>(acc0);
    if constexpr (IsSameType<T, half>::value) {
        pipe_barrier(PIPE_V);
        vconv_f322f16r(yBuf, acc0, 1, 1, 1, 4, 8);
    }
    set_mask_norm();

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    __gm__ T* const yDst = yPtr + (nc * static_cast<int64_t>(H_out) + ohBeg) * static_cast<int64_t>(W_out);
    if (((W_out * elemBytes) & 31) == 0 && ((reinterpret_cast<uintptr_t>(yDst) & 31U) == 0U)) {
        copy_ubuf_to_gm(yDst, yBuf, 0, 1, static_cast<uint16_t>((static_cast<uint32_t>(curHOut * W_out * elemBytes)) >> 5), 0, 0);
    } else {
        TinyUbToGmAlign<T>(yDst, yBuf, static_cast<uint16_t>(curHOut), static_cast<uint32_t>(W_out * elemBytes), 0U, 0U);
    }
}

#else

template <typename T, bool HAS_BIAS>
__aicore__ inline void RunTinyEntryCpu(
    GM_ADDR xAddr, GM_ADDR wAddr, GM_ADDR bAddr, GM_ADDR yAddr,
    const DepthwiseConv2DTilingData* td)
{
    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    if (blockIdx >= td->usedCores) return;
    const int64_t baseTasks = td->blockFactor;
    const int64_t formerNum = td->formerCores;
    const int64_t myTasks = (blockIdx < formerNum) ? (baseTasks + 1) : baseTasks;
    if (myTasks <= 0) return;
    const int64_t taskStart = (blockIdx < formerNum)
        ? (blockIdx * (baseTasks + 1))
        : (formerNum * (baseTasks + 1) + (blockIdx - formerNum) * baseTasks);

    const __gm__ T* xPtr = reinterpret_cast<const __gm__ T*>(xAddr);
    const __gm__ T* wPtr = reinterpret_cast<const __gm__ T*>(wAddr);
    const __gm__ float* bPtr = reinterpret_cast<const __gm__ float*>(bAddr);
    __gm__ T* yPtr = reinterpret_cast<__gm__ T*>(yAddr);

    const int32_t C = td->C, H = td->H, W = td->W, kH = td->kH, kW = td->kW;
    const int32_t H_out = td->HOut, W_out = td->WOut, stride = td->stride, pad = td->pad, dilation = td->dilation;
    const int32_t hSplits = (td->hSplits > 0U) ? static_cast<int32_t>(td->hSplits) : 1;
    const int32_t baseH = H_out / hSplits;
    const int32_t remH = H_out % hSplits;
    for (int64_t t = 0; t < myTasks; ++t) {
        const int64_t tidx = taskStart + t;
        const int64_t nc = tidx / hSplits;
        const int32_t hb = static_cast<int32_t>(tidx % hSplits);
        const int32_t c = static_cast<int32_t>(nc % C);
        const int32_t ohStart = (hb < remH) ? (hb * (baseH + 1)) : (remH * (baseH + 1) + (hb - remH) * baseH);
        const int32_t ohEnd = ohStart + ((hb < remH) ? (baseH + 1) : baseH);
        for (int32_t oh = ohStart; oh < ohEnd; ++oh) {
            for (int32_t ow = 0; ow < W_out; ++ow) {
                float acc = 0.0f;
                for (int32_t kh = 0; kh < kH; ++kh) {
                    const int32_t ih = oh * stride + kh * dilation - pad;
                    if (ih < 0 || ih >= H) continue;
                    for (int32_t kw = 0; kw < kW; ++kw) {
                        const int32_t iw = ow * stride + kw * dilation - pad;
                        if (iw < 0 || iw >= W) continue;
                        acc += static_cast<float>(xPtr[(nc * H + ih) * W + iw]) *
                               static_cast<float>(wPtr[(c * kH + kh) * kW + kw]);
                    }
                }
                if constexpr (HAS_BIAS) acc += bPtr[c];
                yPtr[(nc * H_out + oh) * W_out + ow] = static_cast<T>(acc);
            }
        }
    }
}

#endif

} // namespace NsDepthwiseConv2D
#endif // DEPTHWISECONV2D_TINY_H
