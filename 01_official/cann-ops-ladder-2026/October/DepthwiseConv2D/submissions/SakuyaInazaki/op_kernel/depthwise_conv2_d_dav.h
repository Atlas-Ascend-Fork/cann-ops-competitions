/*!
 * \file depthwise_conv2_d_dav.h
 * \brief Zero-spill direct dav-c220 (__NPU_ARCH__ == 2201) UB/GM hardware intrinsic helpers.
 *        - UB [0x000, 0x100): untouched for GET_TILING_DATA_WITH_STRUCT
 *        - UB [0x100, 0x180): UB_CFG_BASE (128B config table; volatile reads stop LLVM LICM GM-stack spills!)
 *        - UB [0x180, ...   ): UB_ARENA_BASE (data arena)
 *        - Packed multi-row dstRepStride >= 8 border zeroing (DavZeroLeftBorder / DavZeroRightBorder):
 *          eliminates dav-c220 <8-block repeat-overlap serialization (~12x faster, ZERO extra UB!).
 */

#ifndef DEPTHWISECONV2D_DAV_H
#define DEPTHWISECONV2D_DAV_H

#include "kernel_operator.h"
#include "depthwise_conv2_d_tiling_data.h"

namespace NsDepthwiseConv2D {

constexpr uint32_t UB_CFG_BASE   = 256U; // [0x100, 0x180)
constexpr uint32_t UB_ARENA_BASE = 384U; // [0x180, ...)

#if defined(__DAV_C220_VEC__) && !defined(__CCE_KT_TEST__) && !(defined(ASCENDC_CPU_DEBUG) && (ASCENDC_CPU_DEBUG == 1))
#define DW_DAV220_NPU 1
using TilingPtr = const __gm__ DepthwiseConv2DTilingData*;
#else
#define DW_DAV220_NPU 0
using TilingPtr = const DepthwiseConv2DTilingData*;
#endif

#if DW_DAV220_NPU

template <typename T>
__aicore__ inline __ubuf__ T* UbPtr(uint32_t byteOff)
{
    return reinterpret_cast<__ubuf__ T*>(static_cast<uintptr_t>(UB_ARENA_BASE + byteOff));
}

__aicore__ inline __ubuf__ uint32_t* UbCfgPtr()
{
    return reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(UB_CFG_BASE));
}

__aicore__ inline __ubuf__ volatile uint32_t* UbCfgPtrV()
{
    return reinterpret_cast<__ubuf__ volatile uint32_t*>(static_cast<uintptr_t>(UB_CFG_BASE));
}

// 64-bit scratch slots in UB [0x040, 0x0C0) (right after 64B tiling header, before UB_CFG_BASE=0x100)
__aicore__ inline __ubuf__ uint64_t* UbPtr64()
{
    return reinterpret_cast<__ubuf__ uint64_t*>(static_cast<uintptr_t>(64U));
}

__aicore__ inline __ubuf__ volatile uint64_t* UbPtr64V()
{
    return reinterpret_cast<__ubuf__ volatile uint64_t*>(static_cast<uintptr_t>(64U));
}

template <typename T>
__aicore__ inline void DavSetPadZero()
{
    set_mov_pad_val(0);
}

template <typename T>
__aicore__ inline void DavGmToUb(__ubuf__ T* dst, __gm__ T* src, uint16_t blkCnt, uint16_t blkLen, uint16_t srcStr, uint16_t dstStr)
{
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(dst), reinterpret_cast<__gm__ void*>(src), 0, blkCnt, blkLen, srcStr, dstStr);
}

template <typename T>
__aicore__ inline void DavUbToGm(__gm__ T* dst, __ubuf__ T* src, uint16_t blkCnt, uint16_t blkLen, uint16_t srcStr, uint16_t dstStr)
{
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dst), reinterpret_cast<__ubuf__ void*>(src), 0, blkCnt, blkLen, srcStr, dstStr);
}

template <typename T>
__aicore__ inline void DavUbToUb(__ubuf__ T* dst, __ubuf__ T* src, uint16_t blkCnt, uint16_t blkLen, uint16_t srcStr, uint16_t dstStr)
{
    copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(dst), reinterpret_cast<__ubuf__ void*>(src), 0, blkCnt, blkLen, srcStr, dstStr);
}

template <typename T>
__aicore__ inline void DavGmToUbPad(
    __ubuf__ T* dst, __gm__ T* src,
    uint16_t blkCnt, uint32_t blkLenBytes, uint8_t lPad, uint8_t rPad,
    uint32_t srcGapBytes, uint16_t dstGapBlks)
{
    if constexpr (sizeof(T) == 2) {
        copy_gm_to_ubuf_align_b16(dst, src, 0, blkCnt, blkLenBytes, lPad, rPad, srcGapBytes, dstGapBlks);
    } else {
        copy_gm_to_ubuf_align_b32(dst, src, 0, blkCnt, blkLenBytes, lPad, rPad, srcGapBytes, dstGapBlks);
    }
}

template <typename T>
__aicore__ inline void DavUbToGmPad(
    __gm__ T* dst, __ubuf__ T* src,
    uint16_t blkCnt, uint32_t blkLenBytes,
    uint16_t srcGapBlks, uint32_t dstGapBytes)
{
    if constexpr (sizeof(T) == 2) {
        copy_ubuf_to_gm_align_b16(dst, src, 0, blkCnt, blkLenBytes, 0, 0, srcGapBlks, dstGapBytes);
    } else {
        copy_ubuf_to_gm_align_b32(dst, src, 0, blkCnt, blkLenBytes, 0, 0, srcGapBlks, dstGapBytes);
    }
}

// 32B-aligned channel batch loader for w and b: upgrades MOV_SRC_TO_DST_ALIGN (~750c) -> MOV_OUT_TO_UB (~350c)!
template <typename T, bool HAS_BIAS>
__aicore__ inline void DavIssueWBAligned(
    __ubuf__ T* wDst, __gm__ T* wGM,
    __ubuf__ float* bDst, __gm__ float* bGM,
    int32_t cNeed, int32_t C, int32_t wbBatchMax, int32_t remPlanes, int32_t kHW,
    int32_t& cachedCStart, int32_t& cachedCEnd)
{
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
    constexpr int32_t alignC = (sizeof(T) == 2) ? 16 : 8; // alignC * elemBytes == 32B AND alignC * 4 == 64B/32B

    int32_t cStart = cNeed;
    if (wbBatchMax >= alignC) {
        cStart = (cNeed / alignC) * alignC;
        // Ensure at least min(remPlanes, wbBatchMax) channels from cNeed fit within [cStart, cStart + wbBatchMax)
        int32_t minEnd = cNeed + ((remPlanes > 1) ? ((remPlanes < wbBatchMax) ? remPlanes : wbBatchMax) : 1);
        if (minEnd > C) minEnd = C;
        if (cStart + wbBatchMax < minEnd) {
            cStart = cNeed;
        }
    }
    int32_t maxEnd = cStart + wbBatchMax;
    if (maxEnd > C) maxEnd = C;
    int32_t needEnd = cNeed + ((remPlanes > 1) ? remPlanes : 1);
    if (needEnd > maxEnd) needEnd = maxEnd;
    if (wbBatchMax >= alignC) {
        const int32_t alignedEnd = ((needEnd + alignC - 1) / alignC) * alignC;
        if (alignedEnd <= maxEnd) {
            needEnd = alignedEnd;
        }
    }
    int32_t batchCnt = needEnd - cStart;
    if (batchCnt < 1) {
        cStart = cNeed;
        batchCnt = 1;
    }

    const int64_t wOffElems = static_cast<int64_t>(cStart) * kHW;
    const uint32_t wBytes = static_cast<uint32_t>(batchCnt * kHW * elemBytes);
    if (((wOffElems * elemBytes) & 31) == 0 && (wBytes & 31U) == 0U && wBytes > 0U) {
        DavGmToUb<T>(wDst, wGM + wOffElems, 1U, static_cast<uint16_t>(wBytes >> 5), 0U, 0U);
    } else {
        DavGmToUbPad<T>(wDst, wGM + wOffElems, 1U, wBytes, 0, 0, 0U, 0U);
    }
    if constexpr (HAS_BIAS) {
        const uint32_t bBytes = static_cast<uint32_t>(batchCnt * 4);
        if (((static_cast<int64_t>(cStart) * 4) & 31) == 0 && (bBytes & 31U) == 0U && bBytes > 0U) {
            DavGmToUb<float>(bDst, bGM + static_cast<int64_t>(cStart), 1U, static_cast<uint16_t>(bBytes >> 5), 0U, 0U);
        } else {
            DavGmToUbPad<float>(bDst, bGM + static_cast<int64_t>(cStart), 1U, bBytes, 0, 0, 0U, 0U);
        }
    }
    cachedCStart = cStart;
    cachedCEnd = cStart + batchCnt;
}

template <typename T>
__aicore__ inline void DavDupCount(__ubuf__ T* dst, T val, int32_t count)
{
    set_mask_count();
    set_vector_mask(0, static_cast<uint64_t>(count));
    vector_dup(dst, val, 1, 1, 1, 8, 0);
}

template <typename T>
__aicore__ inline void DavDupStrided(__ubuf__ T* dst, T val, int32_t elemsPerRep, uint8_t repeats, uint8_t dstRepBlks)
{
    set_mask_norm();
    if constexpr (sizeof(T) == 2) {
        if (elemsPerRep >= 128) {
            set_vector_mask(~0ULL, ~0ULL);
        } else if (elemsPerRep > 64) {
            set_vector_mask((1ULL << static_cast<uint32_t>(elemsPerRep - 64)) - 1ULL, ~0ULL);
        } else if (elemsPerRep == 64) {
            set_vector_mask(0ULL, ~0ULL);
        } else {
            set_vector_mask(0ULL, (1ULL << static_cast<uint32_t>(elemsPerRep)) - 1ULL);
        }
    } else {
        if (elemsPerRep >= 64) {
            set_vector_mask(0ULL, ~0ULL);
        } else {
            set_vector_mask(0ULL, (1ULL << static_cast<uint32_t>(elemsPerRep)) - 1ULL);
        }
    }
    vector_dup(dst, val, repeats, 1, 1, dstRepBlks, 0);
}

template <typename T>
__aicore__ inline void DavGatherMask(__ubuf__ T* dst, __ubuf__ T* src0, __ubuf__ void* maskPtr, uint32_t srcCount)
{
    set_mask_count();
    set_vector_mask(0, static_cast<uint64_t>(srcCount));
    if constexpr (sizeof(T) == 2) {
        vreducev2(reinterpret_cast<__ubuf__ uint16_t*>(dst),
                  reinterpret_cast<__ubuf__ uint16_t*>(src0),
                  reinterpret_cast<__ubuf__ uint16_t*>(maskPtr),
                  1, 1, 0, 8, 0);
    } else {
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(dst),
                  reinterpret_cast<__ubuf__ uint32_t*>(src0),
                  reinterpret_cast<__ubuf__ uint32_t*>(maskPtr),
                  1, 1, 0, 8, 0);
    }
}

__aicore__ inline void AddMaskBits128(uint64_t& lo, uint64_t& hi, int32_t bitPos, int32_t count)
{
    const uint64_t m = (1ULL << static_cast<uint32_t>(count)) - 1ULL;
    if (bitPos < 64) {
        lo |= (m << static_cast<uint32_t>(bitPos));
        if (bitPos + count > 64) {
            hi |= (m >> static_cast<uint32_t>(64 - bitPos));
        }
    } else {
        hi |= (m << static_cast<uint32_t>(bitPos - 64));
    }
}

// Zero columns [0, k-1] of every row in a contiguous [curHIn, W] UB plane (W % 8 == 0, 1 <= k <= blkElems, k < W).
// GUARANTEES dstRepStride >= 8 blocks on every multi-repeat vector_dup -> ZERO dav-c220 7-cycle overlap stalls!
// Leaves vector unit in mask-count mode!
template <typename T>
__aicore__ inline void DavZeroLeftBorder(__ubuf__ T* buf, int32_t curHIn, int32_t W, int32_t k)
{
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
    const uint64_t kMask = (1ULL << static_cast<uint32_t>(k)) - 1ULL;
    set_mask_norm();
    if (((W * elemBytes) & 31) == 0) {
        const int32_t rowBlks = (W * elemBytes) >> 5;
        if (rowBlks >= 8) {
            set_vector_mask(0ULL, kMask);
            vector_dup(buf, static_cast<T>(0), static_cast<uint8_t>(curHIn), 1, 1, static_cast<uint8_t>(rowBlks), 0);
        } else {
            const int32_t step = (8 + rowBlks - 1) / rowBlks;
            const uint8_t repBlks = static_cast<uint8_t>(step * rowBlks);
            const int32_t nFull = curHIn / step;
            const int32_t rem = curHIn - nFull * step;
            if (nFull > 0) {
                uint64_t lo = 0ULL, hi = 0ULL;
                for (int32_t r = 0; r < step; ++r) AddMaskBits128(lo, hi, r * W, k);
                set_vector_mask(hi, lo);
                vector_dup(buf, static_cast<T>(0), static_cast<uint8_t>(nFull), 1, 1, repBlks, 0);
            }
            if (rem > 0) {
                uint64_t lo = 0ULL, hi = 0ULL;
                for (int32_t r = 0; r < rem; ++r) AddMaskBits128(lo, hi, r * W, k);
                set_vector_mask(hi, lo);
                vector_dup(buf + nFull * step * W, static_cast<T>(0), 1, 1, 1, 8, 0);
            }
        }
    } else {
        // sizeof(T) == 2 && W % 16 == 8 -> 2 rows = twoRowBlks blocks (exact 32B aligned!)
        const int32_t twoRowBlks = W >> 3;
        if (twoRowBlks >= 8) {
            const int32_t nEven = (curHIn + 1) >> 1;
            const int32_t nOdd = curHIn >> 1;
            set_vector_mask(0ULL, kMask);
            vector_dup(buf, static_cast<T>(0), static_cast<uint8_t>(nEven), 1, 1, static_cast<uint8_t>(twoRowBlks), 0);
            if (nOdd > 0) {
                set_vector_mask(0ULL, kMask << 8);
                vector_dup(buf + (W - 8), static_cast<T>(0), static_cast<uint8_t>(nOdd), 1, 1, static_cast<uint8_t>(twoRowBlks), 0);
            }
        } else {
            // twoRowBlks in {1, 3, 5, 7} -> W in {8, 24, 40, 56}, 2*W <= 112 <= 128!
            const int32_t stepPairs = (8 + twoRowBlks - 1) / twoRowBlks;
            const uint8_t repBlks = static_cast<uint8_t>(stepPairs * twoRowBlks);
            const int32_t nPairs = curHIn >> 1;
            if (nPairs > 0) {
                uint64_t lo = 0ULL, hi = 0ULL;
                AddMaskBits128(lo, hi, 0, k);
                AddMaskBits128(lo, hi, W, k);
                set_vector_mask(hi, lo);
                for (int32_t p = 0; p < stepPairs && p < nPairs; ++p) {
                    const int32_t reps = (nPairs - 1 - p) / stepPairs + 1;
                    vector_dup(buf + p * 2 * W, static_cast<T>(0), static_cast<uint8_t>(reps), 1, 1, repBlks, 0);
                }
            }
            if ((curHIn & 1) != 0) {
                set_vector_mask(0ULL, kMask);
                vector_dup(buf + (nPairs * 2) * W, static_cast<T>(0), 1, 1, 1, 8, 0);
            }
        }
    }
    set_mask_count();
}

// Zero columns [W-k, W-1] of every row in a contiguous [curHIn, W] UB plane (W % 8 == 0, 1 <= k <= blkElems, k < W).
// GUARANTEES dstRepStride >= 8 blocks on every multi-repeat vector_dup -> ZERO dav-c220 7-cycle overlap stalls!
// Leaves vector unit in mask-count mode!
template <typename T>
__aicore__ inline void DavZeroRightBorder(__ubuf__ T* buf, int32_t curHIn, int32_t W, int32_t k)
{
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
    constexpr int32_t blkElems = 32 / elemBytes;
    const uint64_t kMask = (1ULL << static_cast<uint32_t>(k)) - 1ULL;
    set_mask_norm();
    if (((W * elemBytes) & 31) == 0) {
        const int32_t rowBlks = (W * elemBytes) >> 5;
        if (rowBlks >= 8) {
            set_vector_mask(0ULL, kMask << static_cast<uint32_t>(blkElems - k));
            vector_dup(buf + (W - blkElems), static_cast<T>(0), static_cast<uint8_t>(curHIn), 1, 1, static_cast<uint8_t>(rowBlks), 0);
        } else {
            const int32_t step = (8 + rowBlks - 1) / rowBlks;
            const uint8_t repBlks = static_cast<uint8_t>(step * rowBlks);
            const int32_t nFull = curHIn / step;
            const int32_t rem = curHIn - nFull * step;
            const int32_t baseOff = W - blkElems;
            if (nFull > 0) {
                uint64_t lo = 0ULL, hi = 0ULL;
                for (int32_t r = 0; r < step; ++r) AddMaskBits128(lo, hi, r * W + (blkElems - k), k);
                set_vector_mask(hi, lo);
                vector_dup(buf + baseOff, static_cast<T>(0), static_cast<uint8_t>(nFull), 1, 1, repBlks, 0);
            }
            if (rem > 0) {
                uint64_t lo = 0ULL, hi = 0ULL;
                for (int32_t r = 0; r < rem; ++r) AddMaskBits128(lo, hi, r * W + (blkElems - k), k);
                set_vector_mask(hi, lo);
                vector_dup(buf + nFull * step * W + baseOff, static_cast<T>(0), 1, 1, 1, 8, 0);
            }
        }
    } else {
        // sizeof(T) == 2 && W % 16 == 8
        const int32_t twoRowBlks = W >> 3;
        if (twoRowBlks >= 8) {
            const int32_t nEven = (curHIn + 1) >> 1;
            const int32_t nOdd = curHIn >> 1;
            const int32_t evenBase = (W >= 24) ? (W - 24) : 0;
            const uint32_t evenShift = static_cast<uint32_t>(W - k - evenBase);
            set_vector_mask(0ULL, kMask << evenShift);
            vector_dup(buf + evenBase, static_cast<T>(0), static_cast<uint8_t>(nEven), 1, 1, static_cast<uint8_t>(twoRowBlks), 0);
            if (nOdd > 0) {
                const int32_t oddBase = 2 * W - 16;
                const uint32_t oddShift = static_cast<uint32_t>(16 - k);
                set_vector_mask(0ULL, kMask << oddShift);
                vector_dup(buf + oddBase, static_cast<T>(0), static_cast<uint8_t>(nOdd), 1, 1, static_cast<uint8_t>(twoRowBlks), 0);
            }
        } else {
            const int32_t stepPairs = (8 + twoRowBlks - 1) / twoRowBlks;
            const uint8_t repBlks = static_cast<uint8_t>(stepPairs * twoRowBlks);
            const int32_t nPairs = curHIn >> 1;
            if (nPairs > 0) {
                uint64_t lo = 0ULL, hi = 0ULL;
                AddMaskBits128(lo, hi, W - k, k);
                AddMaskBits128(lo, hi, 2 * W - k, k);
                set_vector_mask(hi, lo);
                for (int32_t p = 0; p < stepPairs && p < nPairs; ++p) {
                    const int32_t reps = (nPairs - 1 - p) / stepPairs + 1;
                    vector_dup(buf + p * 2 * W, static_cast<T>(0), static_cast<uint8_t>(reps), 1, 1, repBlks, 0);
                }
            }
            if ((curHIn & 1) != 0) {
                uint64_t lo = 0ULL, hi = 0ULL;
                AddMaskBits128(lo, hi, W - k, k);
                set_vector_mask(hi, lo);
                vector_dup(buf + (nPairs * 2) * W, static_cast<T>(0), 1, 1, 1, 8, 0);
            }
        }
    }
    set_mask_count();
}

template <typename T>
__aicore__ inline void DavAxpyMasked(__ubuf__ float* dst, __ubuf__ T* src, T w)
{
    constexpr uint8_t srcRep = (sizeof(T) == 2) ? 4U : 8U;
    vaxpy(dst, src, w, 1, 1, 1, 8, srcRep);
}

template <typename T>
__aicore__ inline void DavAxpyMasked(__ubuf__ half* dst, __ubuf__ T* src, T w)
{
    if constexpr (sizeof(T) == 2) {
        vaxpy(dst, src, w, 1, 1, 1, 8, 8);
    }
}

// =============================================================================
// Full-mask VAND border zeroing (1 cyc/repeat vs 7.2 cyc/repeat partial-mask MOVEV!)
// Works for every W >= 8, W % 8 == 0, sizeof(T) in {2, 4}.
// =============================================================================
__aicore__ inline uint32_t DavVandMaskBytes(int32_t W, int32_t elemBytes)
{
    const int32_t rowBytes = W * elemBytes;
    if ((rowBytes & 31) == 0) {
        const int32_t rowBlks = rowBytes >> 5;
        if (rowBlks >= 8 || (8 % rowBlks) == 0) {
            return 256U;
        }
        const int32_t periodBlks = (rowBlks == 6) ? 24 : (rowBlks * 8);
        return static_cast<uint32_t>(periodBlks * 32);
    }
    // elemBytes == 2 && W % 16 == 8
    const int32_t twoRowBlks = W >> 3;
    if (twoRowBlks == 1) {
        return 256U;
    }
    if (twoRowBlks < 8) {
        return static_cast<uint32_t>(twoRowBlks * 8 * 32);
    }
    return 512U;
}

template <typename T>
__aicore__ inline void DavSeedVandBorderMasks(__ubuf__ uint16_t* maskL, __ubuf__ uint16_t* maskR, int32_t W)
{
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
    const int32_t rowBytes = W * elemBytes;
    auto zeroElem = [](__ubuf__ uint16_t* p, int32_t elemIdx) {
        if constexpr (sizeof(T) == 2) {
            p[elemIdx] = 0U;
        } else {
            p[elemIdx * 2] = 0U;
            p[elemIdx * 2 + 1] = 0U;
        }
    };
    if ((rowBytes & 31) == 0) {
        const int32_t rowBlks = rowBytes >> 5;
        if (rowBlks >= 8) {
            zeroElem(maskL, 0);
            zeroElem(maskR, (256 / elemBytes) - 1);
        } else if ((8 % rowBlks) == 0) {
            const int32_t step = 8 / rowBlks;
            for (int32_t r = 0; r < step; ++r) {
                zeroElem(maskL, r * W);
                zeroElem(maskR, r * W + W - 1);
            }
        } else {
            const int32_t periodRows = (rowBlks == 6) ? 4 : 8;
            for (int32_t r = 0; r < periodRows; ++r) {
                zeroElem(maskL, r * W);
                zeroElem(maskR, r * W + W - 1);
            }
        }
    } else {
        // sizeof(T) == 2 && W % 16 == 8
        const int32_t twoRowBlks = W >> 3;
        if (twoRowBlks == 1) {
            for (int32_t r = 0; r < 16; ++r) {
                maskL[r * 8] = 0U;
                maskR[r * 8 + 7] = 0U;
            }
        } else if (twoRowBlks < 8) {
            for (int32_t r = 0; r < 16; ++r) {
                maskL[r * W] = 0U;
                maskR[r * W + W - 1] = 0U;
            }
        } else {
            // Two 256B masks: [0..127] for even rows, [128..255] for odd rows (within each 2-row pair)
            maskL[0] = 0U;
            const int32_t oddLeftBase = (W >= 136) ? (W - 8) : (2 * W - 128);
            maskL[128 + (W - oddLeftBase)] = 0U;
            const int32_t evenRightBase = (W >= 120) ? (W - 120) : 0;
            maskR[W - 1 - evenRightBase] = 0U;
            maskR[128 + 127] = 0U;
        }
    }
}

// Applies full-mask VAND border zeroing to `totalRows` contiguous rows of width W.
// Leaves vector unit in mask-count mode!
template <typename T>
__aicore__ inline void DavApplyVandBorder(
    __ubuf__ T* buf, int32_t totalRows, int32_t W,
    __ubuf__ uint16_t* maskPtr, bool isRight)
{
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
    const int32_t rowBytes = W * elemBytes;
    const int32_t rowU16 = rowBytes >> 1;
    __ubuf__ uint16_t* const uBuf = reinterpret_cast<__ubuf__ uint16_t*>(buf);

    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    if ((rowBytes & 31) == 0) {
        const int32_t rowBlks = rowBytes >> 5;
        if (rowBlks >= 8) {
            __ubuf__ uint16_t* const base = isRight ? (uBuf + (rowU16 - 128)) : uBuf;
            int32_t r = 0;
            while (r < totalRows) {
                const int32_t rem = totalRows - r;
                const uint8_t rep = (rem > 255) ? static_cast<uint8_t>(255) : static_cast<uint8_t>(rem);
                vand(base + r * rowU16, base + r * rowU16, maskPtr, rep, 1, 1, 1,
                     static_cast<uint8_t>(rowBlks), static_cast<uint8_t>(rowBlks), 0);
                r += static_cast<int32_t>(rep);
            }
        } else if ((8 % rowBlks) == 0) {
            const int32_t step = 8 / rowBlks;
            const int32_t nFull = totalRows / step;
            const int32_t rem = totalRows - nFull * step;
            int32_t q = 0;
            while (q < nFull) {
                const int32_t left = nFull - q;
                const uint8_t rep = (left > 255) ? static_cast<uint8_t>(255) : static_cast<uint8_t>(left);
                vand(uBuf + q * 128, uBuf + q * 128, maskPtr, rep, 1, 1, 1, 8, 8, 0);
                q += static_cast<int32_t>(rep);
            }
            if (rem > 0) {
                set_mask_count();
                set_vector_mask(0ULL, static_cast<uint64_t>(rem * rowU16));
                vand(uBuf + nFull * 128, uBuf + nFull * 128, maskPtr, 1, 1, 1, 1, 8, 8, 0);
            }
        } else {
            const int32_t periodRows = (rowBlks == 6) ? 4 : 8;
            const int32_t periodBlks = periodRows * rowBlks;
            const int32_t numChunks = periodBlks >> 3;
            const int32_t nPer = totalRows / periodRows;
            const int32_t rem = totalRows - nPer * periodRows;
            if (nPer > 0) {
                for (int32_t c = 0; c < numChunks; ++c) {
                    int32_t q = 0;
                    while (q < nPer) {
                        const int32_t left = nPer - q;
                        const uint8_t rep = (left > 255) ? static_cast<uint8_t>(255) : static_cast<uint8_t>(left);
                        __ubuf__ uint16_t* const p = uBuf + (q * periodBlks + c * 8) * 16;
                        vand(p, p, maskPtr + c * 128, rep, 1, 1, 1,
                             static_cast<uint8_t>(periodBlks), static_cast<uint8_t>(periodBlks), 0);
                        q += static_cast<int32_t>(rep);
                    }
                }
            }
            if (rem > 0) {
                set_mask_count();
                set_vector_mask(0ULL, static_cast<uint64_t>(rem * rowU16));
                __ubuf__ uint16_t* const p = uBuf + nPer * periodBlks * 16;
                vand(p, p, maskPtr, 1, 1, 1, 1, 8, 8, 8);
            }
        }
    } else {
        // sizeof(T) == 2 && W % 16 == 8
        const int32_t twoRowBlks = W >> 3;
        if (twoRowBlks == 1) {
            const int32_t nFull = totalRows >> 4;
            const int32_t rem = totalRows & 15;
            int32_t q = 0;
            while (q < nFull) {
                const int32_t left = nFull - q;
                const uint8_t rep = (left > 255) ? static_cast<uint8_t>(255) : static_cast<uint8_t>(left);
                vand(uBuf + q * 128, uBuf + q * 128, maskPtr, rep, 1, 1, 1, 8, 8, 0);
                q += static_cast<int32_t>(rep);
            }
            if (rem > 0) {
                set_mask_count();
                set_vector_mask(0ULL, static_cast<uint64_t>(rem * 8));
                vand(uBuf + nFull * 128, uBuf + nFull * 128, maskPtr, 1, 1, 1, 1, 8, 8, 0);
            }
        } else if (twoRowBlks < 8) {
            const int32_t periodBlks = twoRowBlks * 8;
            const int32_t numChunks = twoRowBlks;
            const int32_t nPer = totalRows >> 4;
            const int32_t rem = totalRows & 15;
            if (nPer > 0) {
                for (int32_t c = 0; c < numChunks; ++c) {
                    int32_t q = 0;
                    while (q < nPer) {
                        const int32_t left = nPer - q;
                        const uint8_t rep = (left > 255) ? static_cast<uint8_t>(255) : static_cast<uint8_t>(left);
                        __ubuf__ uint16_t* const p = uBuf + (q * periodBlks + c * 8) * 16;
                        vand(p, p, maskPtr + c * 128, rep, 1, 1, 1,
                             static_cast<uint8_t>(periodBlks), static_cast<uint8_t>(periodBlks), 0);
                        q += static_cast<int32_t>(rep);
                    }
                }
            }
            if (rem > 0) {
                set_mask_count();
                set_vector_mask(0ULL, static_cast<uint64_t>(rem * W));
                __ubuf__ uint16_t* const p = uBuf + nPer * periodBlks * 16;
                vand(p, p, maskPtr, 1, 1, 1, 1, 8, 8, 8);
            }
        } else {
            const int32_t nPairs = totalRows >> 1;
            const int32_t twoRowU16 = 2 * W;
            const int32_t base0 = isRight ? ((W >= 120) ? (W - 120) : 0) : 0;
            const int32_t base1 = isRight ? (2 * W - 128) : ((W >= 136) ? (W - 8) : (2 * W - 128));
            int32_t q = 0;
            while (q < nPairs) {
                const int32_t left = nPairs - q;
                const uint8_t rep = (left > 255) ? static_cast<uint8_t>(255) : static_cast<uint8_t>(left);
                vand(uBuf + q * twoRowU16 + base0, uBuf + q * twoRowU16 + base0, maskPtr,
                     rep, 1, 1, 1, static_cast<uint8_t>(twoRowBlks), static_cast<uint8_t>(twoRowBlks), 0);
                vand(uBuf + q * twoRowU16 + base1, uBuf + q * twoRowU16 + base1, maskPtr + 128,
                     rep, 1, 1, 1, static_cast<uint8_t>(twoRowBlks), static_cast<uint8_t>(twoRowBlks), 0);
                q += static_cast<int32_t>(rep);
            }
            if ((totalRows & 1) != 0) {
                __ubuf__ T* const lastRow = buf + (nPairs * 2) * W;
                if (!isRight) {
                    set_vector_mask(0ULL, 1ULL);
                    vector_dup(lastRow, static_cast<T>(0), 1, 1, 1, 8, 0);
                } else {
                    const int32_t rBase = W - 24;
                    set_vector_mask(0ULL, 1ULL << static_cast<uint32_t>(W - 1 - rBase));
                    vector_dup(lastRow + rBase, static_cast<T>(0), 1, 1, 1, 8, 0);
                }
            }
        }
    }
    set_mask_count();
}

// Ultra-fast UB-bank-conflict-free full-mask VAND border zeroing for 32B-aligned rows ((W * sizeof(T)) % 32 == 0).
// Uses ONLY a single 32B mask (mask32B: 16 uint16s, with col 0 or col blkElems-1 zeroed).
// Chooses rows-per-repeat <= 16 / gcd(rowBlks, 16) so every block within a repeat hits a DISTINCT UB bank
// (eliminates 4-way/8-way bank conflicts on W=64/128/256 FP32 and W=128/256 FP16!).
// Leaves vector unit in mask-count mode!
template <typename T>
__aicore__ inline void DavApplyVandBorder32B(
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
    if (rowBlks <= 31 && ((rowBlks & 3) != 0)) {
        // gcd(rowBlks, 16) <= 2 -> all 8 rows hit 8 distinct UB banks!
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
            uint64_t lo = ~0ULL;
            uint64_t hi = 0ULL;
            if (rem < 4) {
                lo = (1ULL << static_cast<uint32_t>(rem << 4)) - 1ULL;
            } else if (rem > 4) {
                hi = (1ULL << static_cast<uint32_t>((rem - 4) << 4)) - 1ULL;
            }
            set_vector_mask(hi, lo);
            __ubuf__ uint16_t* const p = base + (n8 << 3) * rowU16;
            vand(p, p, mask32B, 1, blkStr, blkStr, 0, repStr, repStr, 0);
        }
    } else if (rowBlks <= 63 && ((rowBlks & 7) != 0)) {
        // gcd(rowBlks, 16) == 4 (or rowBlks in 32..63 odd/2mod4) -> 4 distinct UB banks per repeat!
        const uint8_t blkStr = static_cast<uint8_t>(rowBlks);
        const uint8_t repStr = static_cast<uint8_t>(rowBlks << 2);
        const int32_t n4 = totalRows >> 2;
        const int32_t rem = totalRows & 3;
        if (n4 > 0) {
            set_vector_mask(0ULL, ~0ULL);
            int32_t q = 0;
            #pragma clang loop unroll(disable)
            while (q < n4) {
                const int32_t left = n4 - q;
                const uint8_t rep = (left > 255) ? static_cast<uint8_t>(255) : static_cast<uint8_t>(left);
                __ubuf__ uint16_t* const p = base + (q << 2) * rowU16;
                vand(p, p, mask32B, rep, blkStr, blkStr, 0, repStr, repStr, 0);
                q += static_cast<int32_t>(rep);
            }
        }
        if (rem > 0) {
            set_vector_mask(0ULL, (1ULL << static_cast<uint32_t>(rem << 4)) - 1ULL);
            __ubuf__ uint16_t* const p = base + (n4 << 2) * rowU16;
            vand(p, p, mask32B, 1, blkStr, blkStr, 0, repStr, repStr, 0);
        }
    } else if (rowBlks <= 127 && ((rowBlks & 15) != 0)) {
        // gcd(rowBlks, 16) == 8 (e.g. W=64/192 FP32, W=128/384 FP16) -> 2 distinct UB banks (0 & 8) per repeat!
        const uint8_t blkStr = static_cast<uint8_t>(rowBlks);
        const uint8_t repStr = static_cast<uint8_t>(rowBlks << 1);
        const int32_t n2 = totalRows >> 1;
        if (n2 > 0) {
            set_vector_mask(0ULL, 0xFFFFFFFFULL);
            int32_t q = 0;
            #pragma clang loop unroll(disable)
            while (q < n2) {
                const int32_t left = n2 - q;
                const uint8_t rep = (left > 255) ? static_cast<uint8_t>(255) : static_cast<uint8_t>(left);
                __ubuf__ uint16_t* const p = base + (q << 1) * rowU16;
                vand(p, p, mask32B, rep, blkStr, blkStr, 0, repStr, repStr, 0);
                q += static_cast<int32_t>(rep);
            }
        }
        if ((totalRows & 1) != 0) {
            set_vector_mask(0ULL, 0xFFFFULL);
            __ubuf__ uint16_t* const p = base + (n2 << 1) * rowU16;
            vand(p, p, mask32B, 1, 1, 1, 0, 8, 8, 0);
        }
    } else if (rowBlks <= 255) {
        // rowBlks % 16 == 0 (e.g. W=128/256 FP32, W=256 FP16) -> 1 row per repeat (0 bank conflict!)
        set_vector_mask(0ULL, 0xFFFFULL);
        const uint8_t repStr = static_cast<uint8_t>(rowBlks);
        int32_t q = 0;
        #pragma clang loop unroll(disable)
        while (q < totalRows) {
            const int32_t left = totalRows - q;
            const uint8_t rep = (left > 255) ? static_cast<uint8_t>(255) : static_cast<uint8_t>(left);
            __ubuf__ uint16_t* const p = base + q * rowU16;
            vand(p, p, mask32B, rep, 1, 1, 0, repStr, repStr, 0);
            q += static_cast<int32_t>(rep);
        }
    } else {
        set_vector_mask(0ULL, 0xFFFFULL);
        #pragma clang loop unroll(disable)
        for (int32_t r = 0; r < totalRows; ++r) {
            __ubuf__ uint16_t* const p = base + r * rowU16;
            vand(p, p, mask32B, 1, 1, 1, 0, 8, 8, 0);
        }
    }
    set_mask_count();
}

// Fast 1-cycle/repeat full-block bitwise-AND col-0 zeroing (ZERO partial-block RMW, ZERO dstRep<8 stalls, ZERO DIV!).
// andMaskPtr holds 64B (2 blocks of 16 uint16_t):
//   block 0 [0..15]:  elem 0 = 0 (and elem 1 = 0 if float), rest = 0xFFFF
//   block 1 [16..31]: elem 8 = 0, rest = 0xFFFF (used only for oddHalfRow: half && W%16==8)
// Leaves vector unit in mask-norm mode.
template <typename T>
__aicore__ inline void DavZeroCol0And(__ubuf__ T* buf, int32_t curHIn, int32_t W, __ubuf__ uint16_t* andMaskPtr)
{
    constexpr int32_t elemBytes = static_cast<int32_t>(sizeof(T));
    __ubuf__ uint16_t* const p16 = reinterpret_cast<__ubuf__ uint16_t*>(buf);
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFFFULL);
    if (((W * elemBytes) & 31) == 0) {
        const int32_t rowBlks = (W * elemBytes) >> 5;
        if (rowBlks >= 8) {
            vand(p16, p16, andMaskPtr, static_cast<uint8_t>(curHIn), 1, 1, 1,
                 static_cast<uint8_t>(rowBlks), static_cast<uint8_t>(rowBlks), 0);
        } else {
            const int32_t step = (rowBlks >= 4) ? 2 : ((rowBlks == 3) ? 3 : ((rowBlks == 2) ? 4 : 8));
            const int32_t recip = (step == 2) ? 32768 : ((step == 3) ? 21846 : ((step == 4) ? 16384 : 8192));
            const uint8_t repBlks = static_cast<uint8_t>(step * rowBlks);
            const int32_t rowU16 = rowBlks << 4;
            #pragma clang loop unroll(disable)
            for (int32_t p = 0; p < step && p < curHIn; ++p) {
                const uint8_t reps = static_cast<uint8_t>((((curHIn - 1 - p) * recip) >> 16) + 1);
                __ubuf__ uint16_t* const ptr = p16 + p * rowU16;
                vand(ptr, ptr, andMaskPtr, reps, 1, 1, 1, repBlks, repBlks, 0);
            }
        }
    } else {
        // sizeof(T) == 2 && W % 16 == 8: 2 rows = twoRowBlks (exact 32B aligned!)
        const int32_t twoRowBlks = W >> 3;
        const int32_t nEven = (curHIn + 1) >> 1;
        const int32_t nOdd = curHIn >> 1;
        __ubuf__ uint16_t* const mOdd = andMaskPtr + 16;
        __ubuf__ uint16_t* const pOdd = p16 + (W - 8);
        if (twoRowBlks >= 8) {
            if (nEven > 0) vand(p16, p16, andMaskPtr, static_cast<uint8_t>(nEven), 1, 1, 1,
                                static_cast<uint8_t>(twoRowBlks), static_cast<uint8_t>(twoRowBlks), 0);
            if (nOdd > 0) vand(pOdd, pOdd, mOdd, static_cast<uint8_t>(nOdd), 1, 1, 1,
                               static_cast<uint8_t>(twoRowBlks), static_cast<uint8_t>(twoRowBlks), 0);
        } else {
            const int32_t step = (twoRowBlks >= 4) ? 2 : ((twoRowBlks == 3) ? 3 : 8);
            const int32_t recip = (step == 2) ? 32768 : ((step == 3) ? 21846 : 8192);
            const uint8_t repBlks = static_cast<uint8_t>(step * twoRowBlks);
            const int32_t pairU16 = twoRowBlks << 4;
            #pragma clang loop unroll(disable)
            for (int32_t p = 0; p < step; ++p) {
                if (p < nEven) {
                    const uint8_t reps = static_cast<uint8_t>((((nEven - 1 - p) * recip) >> 16) + 1);
                    __ubuf__ uint16_t* const pe = p16 + p * pairU16;
                    vand(pe, pe, andMaskPtr, reps, 1, 1, 1, repBlks, repBlks, 0);
                    if (twoRowBlks == 1) pipe_barrier(PIPE_V);
                }
                if (p < nOdd) {
                    const uint8_t reps = static_cast<uint8_t>((((nOdd - 1 - p) * recip) >> 16) + 1);
                    __ubuf__ uint16_t* const po = pOdd + p * pairU16;
                    vand(po, po, mOdd, reps, 1, 1, 1, repBlks, repBlks, 0);
                }
            }
        }
    }
}

// Mirror of DavZeroCol0And for right border (col W-1) on oddHalfRow (sizeof(T)==2 && W%16==8).
// andMaskRPtr holds 64B (2 blocks of 16 uint16_t):
//   block 0 [0..15]:  elem 7 = 0, rest = 0xFFFF  (even row col W-1 at p16 + (W - 8))
//   block 1 [16..31]: elem 15 = 0, rest = 0xFFFF (odd row  col W-1 at p16 + (2*W - 16))
// Leaves vector unit in mask-norm mode.
template <typename T>
__aicore__ inline void DavZeroColLastOddHalf(__ubuf__ T* buf, int32_t curHIn, int32_t W, __ubuf__ uint16_t* andMaskRPtr)
{
    __ubuf__ uint16_t* const p16 = reinterpret_cast<__ubuf__ uint16_t*>(buf);
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFFFULL);
    const int32_t twoRowBlks = W >> 3;
    const int32_t nEven = (curHIn + 1) >> 1;
    const int32_t nOdd = curHIn >> 1;
    __ubuf__ uint16_t* const mOdd = andMaskRPtr + 16;
    __ubuf__ uint16_t* const pEven = p16 + (W - 8);
    __ubuf__ uint16_t* const pOdd = p16 + (2 * W - 16);
    if (twoRowBlks >= 8) {
        if (nEven > 0) vand(pEven, pEven, andMaskRPtr, static_cast<uint8_t>(nEven), 1, 1, 1,
                            static_cast<uint8_t>(twoRowBlks), static_cast<uint8_t>(twoRowBlks), 0);
        if (nOdd > 0) vand(pOdd, pOdd, mOdd, static_cast<uint8_t>(nOdd), 1, 1, 1,
                           static_cast<uint8_t>(twoRowBlks), static_cast<uint8_t>(twoRowBlks), 0);
    } else {
        const int32_t step = (twoRowBlks >= 4) ? 2 : ((twoRowBlks == 3) ? 3 : 8);
        const int32_t recip = (step == 2) ? 32768 : ((step == 3) ? 21846 : 8192);
        const uint8_t repBlks = static_cast<uint8_t>(step * twoRowBlks);
        const int32_t pairU16 = twoRowBlks << 4;
        #pragma clang loop unroll(disable)
        for (int32_t p = 0; p < step; ++p) {
            if (p < nEven) {
                const uint8_t reps = static_cast<uint8_t>((((nEven - 1 - p) * recip) >> 16) + 1);
                __ubuf__ uint16_t* const pe = pEven + p * pairU16;
                vand(pe, pe, andMaskRPtr, reps, 1, 1, 1, repBlks, repBlks, 0);
                if (twoRowBlks == 1) pipe_barrier(PIPE_V);
            }
            if (p < nOdd) {
                const uint8_t reps = static_cast<uint8_t>((((nOdd - 1 - p) * recip) >> 16) + 1);
                __ubuf__ uint16_t* const po = pOdd + p * pairU16;
                vand(po, po, mOdd, reps, 1, 1, 1, repBlks, repBlks, 0);
            }
        }
    }
}

#endif // __NPU_ARCH__ == 2201

} // namespace NsDepthwiseConv2D
#endif // DEPTHWISECONV2D_DAV_H
