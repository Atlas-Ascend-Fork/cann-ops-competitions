/*!
 * \file depthwise_conv2_d_cvec.h
 * \brief Engine B (CHANNEL_VEC) v7:
 *   1. Vector-Built VA Tables on PIPE_V (int16_t vmuls/vadds, ONLY 4 scalar stores ONCE per kernel!)
 *   2. 64B UB-Resident Tiling via copy_gm_to_ubuf (0x000..0x040) overlapped with iota16 init
 *   3. Dedicated Zero-Spill SINGLE_TILE Templates (RunGuardSingle, RunGuardS2Single)
 *   4. 1D Aligned Bias MTE2 (copy_gm_to_ubuf) + Early Back-to-Back W/B/X MTE2 Launch
 *   5. Unrolled 3x3 d=1 Inner Tap Fast Path (exact kh-outer golden order, 0.00e+00 bit-exact!)
 */

#ifndef DEPTHWISE_CONV2D_CVEC_H
#define DEPTHWISE_CONV2D_CVEC_H

#include "kernel_operator.h"
#include "depthwise_conv2_d_tiling_data.h"

namespace NsDepthwiseConv2D {

using namespace AscendC;

template <typename T, bool HAS_BIAS>
struct DepthwiseConv2DChannelVec {
    static constexpr int32_t ELEMS_PER_BLK = static_cast<int32_t>(32 / sizeof(T));
    static constexpr uint32_t BLK_SHIFT = (sizeof(T) == 2) ? 4U : 3U;
    static constexpr int32_t W_GUARD_COLS = 64;
    static constexpr int32_t MAX_FUSED_BIAS_K = 49;
    // UB Header [0x000, 0x700) = 1792B (256B-aligned):
    //   [0x000, 0x040): 64B DepthwiseConv2DTilingData (1x copy_gm_to_ubuf, read via volatile UB load)
    //   [0x040, 0x100): 192B Vector VA index patterns (iota16 + 5 derived FP32 patterns)
    //   [0x100, 0x200): 256B vaW
    //   [0x200, 0x400): 512B vaX[0], vaX[1]
    //   [0x400, 0x600): 512B vaY[0], vaY[1]
    //   [0x600, 0x680): 128B 16 x uint64_t volatile UB scalar scratch (GM ptrs + 64b loop state -> 0 GM X30 spills!)
    //   [0x680, 0x700): 128B 32 x int32_t  volatile UB scalar scratch (32b tile/cache state -> 0 GM X30 spills!)
    //   [0x700, ...   ): wRaw, wTrans, bLocal, xRaw[bufNum], yRaw[bufNum], xTrans, [xPad], acc, [yTrans]
    static constexpr uint32_t UB_TILING_OFF = 0x000U;
    static constexpr uint32_t UB_IOTA_OFF   = 0x040U;
    static constexpr uint32_t UB_HALF_OFF   = 0x060U;
    static constexpr uint32_t UB_LSB_OFF    = 0x080U;
    static constexpr uint32_t UB_HIBIT_OFF  = 0x0a0U;
    static constexpr uint32_t UB_MOD8_OFF   = 0x0c0U;
    static constexpr uint32_t UB_P2CDST_OFF = 0x0e0U;
    static constexpr uint32_t UB_VAW_OFF    = 0x100U;
    static constexpr uint32_t UB_VAX0_OFF   = 0x200U;
    static constexpr uint32_t UB_VAX1_OFF   = 0x300U;
    static constexpr uint32_t UB_VAY0_OFF   = 0x400U;
    static constexpr uint32_t UB_VAY1_OFF   = 0x500U;
    static constexpr uint32_t UB_SCR64_OFF  = 0x600U;
    static constexpr uint32_t UB_SCR32_OFF  = 0x680U;
    static constexpr uint32_t UB_DATA_OFF   = 0x700U;

    enum Scr64 : uint32_t {
        S64_X = 0, S64_W = 1, S64_B = 2, S64_Y = 3,
        S64_TASK_START = 4, S64_TASK_COUNT = 5, S64_TI = 6, S64_TASK_ID = 7,
        S64_NC_IDX = 8, S64_NC_BASE_IN = 9, S64_NC_BASE_OUT = 10
    };
    enum Scr32 : uint32_t {
        S32_OH_BEG = 0, S32_OH_END = 1, S32_OH0 = 2, S32_CUR_HOUT = 3,
        S32_IH_MIN = 4, S32_IH_MAX = 5, S32_CUR_HIN = 6,
        S32_CSTART = 7, S32_CREM = 8, S32_PIN_ALIGN = 9, S32_POUT_ALIGN = 10,
        S32_CACHED_CG = 11, S32_VAW_BUILT = 12,
        S32_PIN0 = 13, S32_PIN1 = 14, S32_POUT0 = 15, S32_POUT1 = 16,
        S32_SLOT = 17, S32_XPREF = 18, S32_HALF_PX = 19, S32_EVEN_ROWS = 20,
        S32_ACC_ELEMS = 21, S32_NEED_WB = 22, S32_WALT_OFF = 23
    };

    template <typename U>
    __aicore__ static inline __ubuf__ U* UbPtr(uint32_t byteOff)
    {
        return reinterpret_cast<__ubuf__ U*>(static_cast<uintptr_t>(byteOff));
    }

    template <typename U>
    __aicore__ static inline __ubuf__ U* UbBlk(uint32_t blkOff)
    {
        return reinterpret_cast<__ubuf__ U*>(static_cast<uintptr_t>(blkOff << 5));
    }

    template <typename U>
    __aicore__ static inline U UbLoadV(const __ubuf__ U* p)
    {
        return *reinterpret_cast<const __ubuf__ volatile U*>(p);
    }

    __aicore__ static inline __ubuf__ volatile uint64_t* UbS64V()
    {
        return reinterpret_cast<__ubuf__ volatile uint64_t*>(static_cast<uintptr_t>(UB_SCR64_OFF));
    }

    __aicore__ static inline __ubuf__ volatile int32_t* UbS32V()
    {
        return reinterpret_cast<__ubuf__ volatile int32_t*>(static_cast<uintptr_t>(UB_SCR32_OFF));
    }

    __aicore__ static inline int32_t AlignUp32(int32_t v)
    {
        return (v + ELEMS_PER_BLK - 1) & ~(ELEMS_PER_BLK - 1);
    }

    __aicore__ static inline int32_t CeilDivStride(int32_t num, int32_t stride)
    {
        if (num <= 0) return 0;
        if (stride == 1) return num;
        if (stride == 2) return (num + 1) >> 1;
        return (num + stride - 1) / stride;
    }

    __aicore__ static inline int32_t FloorDivStridePlus1(int32_t num, int32_t stride)
    {
        if (num < 0) return 0;
        if (stride == 1) return num + 1;
        if (stride == 2) return (num >> 1) + 1;
        return (num / stride) + 1;
    }

#if defined(__DAV_C220_VEC__) && !defined(__CCE_KT_TEST__) && !(defined(ASCENDC_CPU_DEBUG) && (ASCENDC_CPU_DEBUG == 1))
    // ==================== Direct dav-c220 Hardware Helpers ====================
    __aicore__ static inline void InitSprs()
    {
        set_atomic_none();
        set_mask_norm();
        set_mov_pad_val(0);
    }

    __aicore__ static inline void GmToUbPad(
        __ubuf__ T* dst, __gm__ T* src,
        uint16_t blockCount, uint32_t blockLenBytes, uint32_t srcGapBytes, uint16_t dstGapBlks)
    {
        if constexpr (sizeof(T) == 2) {
            copy_gm_to_ubuf_align_b16(dst, src, 0, blockCount, blockLenBytes, 0, 0, srcGapBytes, dstGapBlks);
        } else {
            copy_gm_to_ubuf_align_b32(dst, src, 0, blockCount, blockLenBytes, 0, 0, srcGapBytes, dstGapBlks);
        }
    }

    __aicore__ static inline void UbToGmPad(
        __gm__ T* dst, __ubuf__ T* src,
        uint16_t blockCount, uint32_t blockLenBytes, uint16_t srcGapBlks, uint32_t dstGapBytes)
    {
        if constexpr (sizeof(T) == 2) {
            copy_ubuf_to_gm_align_b16(dst, src, 0, blockCount, blockLenBytes, 0, 0, srcGapBlks, dstGapBytes);
        } else {
            copy_ubuf_to_gm_align_b32(dst, src, 0, blockCount, blockLenBytes, 0, 0, srcGapBlks, dstGapBytes);
        }
    }

    __aicore__ static inline void LoadBias(__ubuf__ float* bLocal, GM_ADDR b, int32_t cStart, int32_t cRem)
    {
        __gm__ float* bSrc = reinterpret_cast<__gm__ float*>(b) + cStart;
        if (((cRem & 7) == 0) && ((cStart & 7) == 0)) {
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(bLocal),
                            reinterpret_cast<__gm__ void*>(bSrc),
                            0, 1U, static_cast<uint16_t>(cRem >> 3), 0U, 0U);
        } else {
            copy_gm_to_ubuf_align_b32(bLocal, bSrc, 0, 1U,
                                      static_cast<uint32_t>(cRem) << 2, 0, 0, 0U, 0U);
        }
    }

    // ==================== Vector-Built VA Tables on PIPE_V (4 scalar stores ONCE per kernel!) ====================
    __aicore__ static inline void InitIotaScalar()
    {
        __ubuf__ uint64_t* iota = UbPtr<uint64_t>(UB_IOTA_OFF);
        iota[0] = 0x0003000200010000ULL;
        iota[1] = 0x0007000600050004ULL;
        iota[2] = 0x000b000a00090008ULL;
        iota[3] = 0x000f000e000d000cULL;
    }

    __aicore__ static inline void InitIotaVec()
    {
        if constexpr (sizeof(T) == 4) {
            __ubuf__ int16_t* iota   = UbPtr<int16_t>(UB_IOTA_OFF);
            __ubuf__ int16_t* half   = UbPtr<int16_t>(UB_HALF_OFF);
            __ubuf__ int16_t* lsb    = UbPtr<int16_t>(UB_LSB_OFF);
            __ubuf__ int16_t* hiBit  = UbPtr<int16_t>(UB_HIBIT_OFF);
            __ubuf__ int16_t* mod8   = UbPtr<int16_t>(UB_MOD8_OFF);
            __ubuf__ int16_t* p2cDst = UbPtr<int16_t>(UB_P2CDST_OFF);
            set_mask_norm();
            set_vector_mask(0ULL, 0xFFFFULL);
            vshr(half, iota, 1, 1, 1, 1, 0, 0, false);
            vshr(hiBit, iota, 3, 1, 1, 1, 0, 0, false);
            pipe_barrier(PIPE_V);
            vshl(lsb, half, 1U, 1, 1, 1, 0, 0);
            vshl(mod8, hiBit, 3U, 1, 1, 1, 0, 0);
            pipe_barrier(PIPE_V);
            vsub(lsb, iota, lsb, 1, 1, 1, 1, 0, 0, 0);
            vsub(mod8, iota, mod8, 1, 1, 1, 1, 0, 0, 0);
            pipe_barrier(PIPE_V);
            vshl(p2cDst, lsb, 3U, 1, 1, 1, 0, 0);
            pipe_barrier(PIPE_V);
            vadd(p2cDst, half, p2cDst, 1, 1, 1, 1, 0, 0, 0);
            pipe_barrier(PIPE_V);
        }
    }

    __aicore__ static inline void ExpandVaCBlocks(
        __ubuf__ int16_t* va, int32_t cBlocks, int16_t cStepDst, int16_t cStepSrc)
    {
        if (cBlocks >= 2) {
            set_vector_mask(0ULL, 0xFFFFULL);
            vadds(va + 32, va, cStepDst, 1, 1, 1, 0, 0);
            vadds(va + 48, va + 16, cStepSrc, 1, 1, 1, 0, 0);
            pipe_barrier(PIPE_V);
            if (cBlocks == 4) {
                set_vector_mask(0ULL, 0x0000FFFF0000FFFFULL);
                vadds(va + 64, va, static_cast<int16_t>(cStepDst * 2), 1, 1, 1, 0, 0);
                vadds(va + 80, va + 16, static_cast<int16_t>(cStepSrc * 2), 1, 1, 1, 0, 0);
                pipe_barrier(PIPE_V);
            }
        }
    }

    __aicore__ static inline void BuildVaChToPxVec(
        uint32_t vaByteOff, uint32_t dstBaseBlk, uint32_t srcBaseBlk,
        int32_t cTile, int32_t pAlign, int32_t dstColStride, int32_t padBlk = 0)
    {
        __ubuf__ int16_t* va = UbPtr<int16_t>(vaByteOff);
        __ubuf__ int16_t* iota = UbPtr<int16_t>(UB_IOTA_OFF);
        const int32_t cBlocks = cTile >> 4;
        const int16_t pBlocks = static_cast<int16_t>(((sizeof(T) == 2) ? (pAlign >> 4) : (pAlign >> 3)) + padBlk);
        const int16_t dstRowBlks = static_cast<int16_t>((dstColStride * static_cast<int32_t>(sizeof(T))) >> 5);
        const int16_t d0 = static_cast<int16_t>(dstBaseBlk);
        const int16_t s0 = static_cast<int16_t>(srcBaseBlk);

        set_mask_norm();
        set_vector_mask(0ULL, 0xFFFFULL);
        if constexpr (sizeof(T) == 2) {
            vmuls(va, iota, dstRowBlks, 1, 1, 1, 0, 0);
            vmuls(va + 16, iota, pBlocks, 1, 1, 1, 0, 0);
            pipe_barrier(PIPE_V);
            vadds(va, va, d0, 1, 1, 1, 0, 0);
            vadds(va + 16, va + 16, s0, 1, 1, 1, 0, 0);
            pipe_barrier(PIPE_V);
            ExpandVaCBlocks(va, cBlocks, 1, static_cast<int16_t>(pBlocks << 4));
        } else {
            vmuls(va, UbPtr<int16_t>(UB_HALF_OFF), dstRowBlks, 1, 1, 1, 0, 0);
            vmuls(va + 16, iota, pBlocks, 1, 1, 1, 0, 0);
            pipe_barrier(PIPE_V);
            vadd(va, va, UbPtr<int16_t>(UB_LSB_OFF), 1, 1, 1, 1, 0, 0, 0);
            vadds(va + 16, va + 16, s0, 1, 1, 1, 0, 0);
            pipe_barrier(PIPE_V);
            vadds(va, va, d0, 1, 1, 1, 0, 0);
            pipe_barrier(PIPE_V);
            ExpandVaCBlocks(va, cBlocks, 2, static_cast<int16_t>(pBlocks << 4));
        }
    }

    __aicore__ static inline void BuildVaPxToChVec(
        uint32_t vaByteOff, uint32_t dstBaseBlk, uint32_t srcBaseBlk,
        int32_t cTile, int32_t pAlign, int32_t padBlk = 0)
    {
        __ubuf__ int16_t* va = UbPtr<int16_t>(vaByteOff);
        __ubuf__ int16_t* iota = UbPtr<int16_t>(UB_IOTA_OFF);
        const int32_t cBlocks = cTile >> 4;
        const int16_t pBlocks = static_cast<int16_t>(((sizeof(T) == 2) ? (pAlign >> 4) : (pAlign >> 3)) + padBlk);
        const int16_t srcRowBlks = static_cast<int16_t>((cTile * static_cast<int32_t>(sizeof(T))) >> 5);
        const int16_t d0 = static_cast<int16_t>(dstBaseBlk);
        const int16_t s0 = static_cast<int16_t>(srcBaseBlk);

        set_mask_norm();
        set_vector_mask(0ULL, 0xFFFFULL);
        if constexpr (sizeof(T) == 2) {
            vmuls(va, iota, pBlocks, 1, 1, 1, 0, 0);
            vmuls(va + 16, iota, srcRowBlks, 1, 1, 1, 0, 0);
            pipe_barrier(PIPE_V);
            vadds(va, va, d0, 1, 1, 1, 0, 0);
            vadds(va + 16, va + 16, s0, 1, 1, 1, 0, 0);
            pipe_barrier(PIPE_V);
            ExpandVaCBlocks(va, cBlocks, static_cast<int16_t>(pBlocks << 4), 1);
        } else {
            vmuls(va, UbPtr<int16_t>(UB_P2CDST_OFF), pBlocks, 1, 1, 1, 0, 0);
            vmuls(va + 16, UbPtr<int16_t>(UB_MOD8_OFF), srcRowBlks, 1, 1, 1, 0, 0);
            pipe_barrier(PIPE_V);
            vadds(va, va, d0, 1, 1, 1, 0, 0);
            vadd(va + 16, va + 16, UbPtr<int16_t>(UB_HIBIT_OFF), 1, 1, 1, 1, 0, 0, 0);
            pipe_barrier(PIPE_V);
            vadds(va + 16, va + 16, s0, 1, 1, 1, 0, 0);
            pipe_barrier(PIPE_V);
            ExpandVaCBlocks(va, cBlocks, static_cast<int16_t>(pBlocks << 4), 2);
        }
    }

    __aicore__ static inline void ExecVnchwconv(
        __ubuf__ uint64_t* vaSlot, int32_t cBlocks, int32_t pBlocks, uint16_t dstRep, uint16_t srcRep)
    {
        const uint8_t pb = static_cast<uint8_t>(pBlocks);
        #pragma clang loop unroll(disable)
        for (int32_t cb = 0; cb < cBlocks; cb += 2) {
            __ubuf__ uint64_t* vp = vaSlot + (cb << 3);
            vld_va_reg(VA0, vp, L128);
            vld_va_reg(VA1, vp, H128);
            vld_va_reg(VA2, vp + 4, L128);
            vld_va_reg(VA3, vp + 4, H128);
            const bool hasPair = (cb + 1 < cBlocks);
            if (hasPair) {
                vld_va_reg(VA4, vp + 8, L128);
                vld_va_reg(VA5, vp + 8, H128);
                vld_va_reg(VA6, vp + 12, L128);
                vld_va_reg(VA7, vp + 12, H128);
            }
            if constexpr (sizeof(T) == 2) {
                scatter_vnchwconv_b16(VA0, VA2, pb, dstRep, srcRep);
                if (hasPair) {
                    scatter_vnchwconv_b16(VA4, VA6, pb, dstRep, srcRep);
                }
            } else {
                scatter_vnchwconv_b32(VA0, VA2, pb, dstRep, srcRep);
                if (hasPair) {
                    scatter_vnchwconv_b32(VA4, VA6, pb, dstRep, srcRep);
                }
            }
        }
    }

    __aicore__ static inline void RunChToPx(
        uint32_t vaByteOff, int32_t cTile, int32_t pAlign, int32_t dstColStride)
    {
        const int32_t pBlocks = (sizeof(T) == 2) ? (pAlign >> 4) : (pAlign >> 3);
        const uint16_t dstRep = (pBlocks > 1) ? static_cast<uint16_t>(dstColStride) : 0U;
        const uint16_t srcRep = (pBlocks > 1) ? 1U : 0U;
        ExecVnchwconv(UbPtr<uint64_t>(vaByteOff), cTile >> 4, pBlocks, dstRep, srcRep);
    }

    __aicore__ static inline void ExpandVaCBlocksCompact(
        __ubuf__ int16_t* va, int32_t cBlocks, int16_t cStepDst, int16_t cStepSrc)
    {
        #pragma clang loop unroll(disable)
        for (int32_t cb = 1; cb < cBlocks; ++cb) {
            vadds(va + (cb << 5), va + ((cb - 1) << 5), cStepDst, 1, 1, 1, 0, 0);
            vadds(va + (cb << 5) + 16, va + ((cb - 1) << 5) + 16, cStepSrc, 1, 1, 1, 0, 0);
            pipe_barrier(PIPE_V);
        }
    }

    // Unified 3-stage VA builder (W Ch->Px, X Ch->Px, Y Px->Ch) in ONE loop: cuts single-tile L1I by ~500-650B!
    __aicore__ static inline void BuildVa3StageCompact(
        uint32_t blkWTrans, uint32_t blkXTrans, uint32_t blkXRaw,
        uint32_t blkYRaw, uint32_t blkYTrans,
        int32_t cTile, int32_t kAlign, int32_t pInAlign, int32_t pOutAlign,
        int32_t wDstCols, int32_t wPad, int32_t inPad, int32_t outPad, bool hasX = true)
    {
        const int32_t cBlocks = cTile >> 4;
        const int16_t wRowBlks = static_cast<int16_t>((wDstCols * static_cast<int32_t>(sizeof(T))) >> 5);
        const int16_t cRowBlks = static_cast<int16_t>((cTile * static_cast<int32_t>(sizeof(T))) >> 5);
        set_mask_norm();
        set_vector_mask(0ULL, 0xFFFFULL);
        #pragma clang loop unroll(disable)
        for (int32_t st = 0; st < 3; ++st) {
            if (st == 1 && !hasX) {
                continue;
            }
            const uint32_t vaOff = (st == 0) ? UB_VAW_OFF : ((st == 1) ? UB_VAX0_OFF : UB_VAY0_OFF);
            const int16_t d0 = static_cast<int16_t>((st == 0) ? blkWTrans : ((st == 1) ? blkXTrans : blkYRaw));
            const int16_t s0 = static_cast<int16_t>((st == 0) ? (UB_DATA_OFF >> 5) : ((st == 1) ? blkXRaw : blkYTrans));
            const int32_t pA = (st == 0) ? kAlign : ((st == 1) ? pInAlign : pOutAlign);
            const int32_t pPad = (st == 0) ? wPad : ((st == 1) ? inPad : outPad);
            const int16_t pBlocks = static_cast<int16_t>((pA >> BLK_SHIFT) + pPad);
            const int16_t rBlks = (st == 0) ? wRowBlks : cRowBlks;
            const int16_t mul0 = (st == 2) ? pBlocks : rBlks;
            const int16_t mul1 = (st == 2) ? rBlks : pBlocks;
            const int16_t pStep = static_cast<int16_t>(pBlocks << 4);
            __ubuf__ int16_t* va = UbPtr<int16_t>(vaOff);
            if constexpr (sizeof(T) == 2) {
                __ubuf__ int16_t* iota = UbPtr<int16_t>(UB_IOTA_OFF);
                vmuls(va, iota, mul0, 1, 1, 1, 0, 0);
                vmuls(va + 16, iota, mul1, 1, 1, 1, 0, 0);
                pipe_barrier(PIPE_V);
                vadds(va, va, d0, 1, 1, 1, 0, 0);
                vadds(va + 16, va + 16, s0, 1, 1, 1, 0, 0);
                pipe_barrier(PIPE_V);
                ExpandVaCBlocksCompact(va, cBlocks, (st == 2) ? pStep : 1, (st == 2) ? 1 : pStep);
            } else {
                __ubuf__ int16_t* idx0 = UbPtr<int16_t>((st == 2) ? UB_P2CDST_OFF : UB_HALF_OFF);
                __ubuf__ int16_t* idx1 = UbPtr<int16_t>((st == 2) ? UB_MOD8_OFF : UB_IOTA_OFF);
                __ubuf__ int16_t* addDst = (st == 2) ? (va + 16) : va;
                __ubuf__ int16_t* addVec = UbPtr<int16_t>((st == 2) ? UB_HIBIT_OFF : UB_LSB_OFF);
                vmuls(va, idx0, mul0, 1, 1, 1, 0, 0);
                vmuls(va + 16, idx1, mul1, 1, 1, 1, 0, 0);
                pipe_barrier(PIPE_V);
                vadd(addDst, addDst, addVec, 1, 1, 1, 1, 0, 0, 0);
                pipe_barrier(PIPE_V);
                vadds(va, va, d0, 1, 1, 1, 0, 0);
                vadds(va + 16, va + 16, s0, 1, 1, 1, 0, 0);
                pipe_barrier(PIPE_V);
                ExpandVaCBlocksCompact(va, cBlocks, (st == 2) ? pStep : 2, (st == 2) ? 2 : pStep);
            }
        }
    }

    __aicore__ static inline void ExecVnchwconvCompact(
        __ubuf__ uint64_t* vaSlot, int32_t cBlocks, int32_t pBlocks, uint16_t dstRep, uint16_t srcRep)
    {
        const uint8_t pb = static_cast<uint8_t>(pBlocks);
        #pragma clang loop unroll(disable)
        for (int32_t cb = 0; cb < cBlocks; ++cb) {
            __ubuf__ uint64_t* vp = vaSlot + (cb << 3);
            vld_va_reg(VA0, vp, L128);
            vld_va_reg(VA1, vp, H128);
            vld_va_reg(VA2, vp + 4, L128);
            vld_va_reg(VA3, vp + 4, H128);
            if constexpr (sizeof(T) == 2) {
                scatter_vnchwconv_b16(VA0, VA2, pb, dstRep, srcRep);
            } else {
                scatter_vnchwconv_b32(VA0, VA2, pb, dstRep, srcRep);
            }
        }
    }

    __aicore__ static inline void RunChToPxCompact(
        uint32_t vaByteOff, int32_t cTile, int32_t pAlign, int32_t dstColStride)
    {
        const int32_t pBlocks = (sizeof(T) == 2) ? (pAlign >> 4) : (pAlign >> 3);
        const uint16_t dstRep = (pBlocks > 1) ? static_cast<uint16_t>(dstColStride) : 0U;
        const uint16_t srcRep = (pBlocks > 1) ? 1U : 0U;
        ExecVnchwconvCompact(UbPtr<uint64_t>(vaByteOff), cTile >> 4, pBlocks, dstRep, srcRep);
    }

    __aicore__ static inline void RunPxToChCompact(
        uint32_t vaByteOff, int32_t cTile, int32_t pAlign)
    {
        const int32_t pBlocks = (sizeof(T) == 2) ? (pAlign >> 4) : (pAlign >> 3);
        const uint16_t dstRep = (pBlocks > 1) ? 1U : 0U;
        const uint16_t srcRep = (pBlocks > 1) ? static_cast<uint16_t>(cTile) : 0U;
        ExecVnchwconvCompact(UbPtr<uint64_t>(vaByteOff), cTile >> 4, pBlocks, dstRep, srcRep);
    }

    __aicore__ static inline void InitAccGuard(
        __ubuf__ float* acc, __ubuf__ float* bLocal, int32_t accElems, int32_t K)
    {
        if (HAS_BIAS && K <= MAX_FUSED_BIAS_K) {
            InitAccWithBias64(acc, bLocal, accElems);
        } else {
            set_mask_count();
            set_vector_mask(0ULL, static_cast<uint64_t>(accElems));
            vector_dup(acc, 0.0f, 1, 1, 1, 8, 0);
        }
    }

    __aicore__ static inline void RunPxToCh(
        uint32_t vaByteOff, int32_t cTile, int32_t pAlign)
    {
        const int32_t pBlocks = (sizeof(T) == 2) ? (pAlign >> 4) : (pAlign >> 3);
        const uint16_t dstRep = (pBlocks > 1) ? 1U : 0U;
        const uint16_t srcRep = (pBlocks > 1) ? static_cast<uint16_t>(cTile) : 0U;
        ExecVnchwconv(UbPtr<uint64_t>(vaByteOff), cTile >> 4, pBlocks, dstRep, srcRep);
    }

    __aicore__ static inline bool IsFast1DContig(
        int64_t ncBase, int32_t H, int32_t W, int32_t cRem, int32_t h0, int32_t curH)
    {
        const int32_t sliceElems = curH * W;
        const int64_t gmStart = ncBase + static_cast<int64_t>(h0) * W;
        if (curH == H && ((sliceElems & (ELEMS_PER_BLK - 1)) == 0) && ((gmStart & (ELEMS_PER_BLK - 1)) == 0)) {
            const uint64_t totalBlks = (static_cast<uint64_t>(cRem) * static_cast<uint64_t>(sliceElems)) >> BLK_SHIFT;
            return (totalBlks <= 65535ULL);
        }
        return false;
    }

    __aicore__ static inline bool NeedBankPad(int32_t pBlks)
    {
        return (pBlks >= 8) && ((pBlks & 3) == 0);
    }

    __aicore__ static inline int32_t CalcPadBlk(
        int64_t ncBase, int32_t H, int32_t W, int32_t cRem, int32_t h0, int32_t curH)
    {
        if (curH <= 0 || IsFast1DContig(ncBase, H, W, cRem, h0, curH)) {
            return 0;
        }
        const int32_t pBlks = AlignUp32(curH * W) >> BLK_SHIFT;
        return NeedBankPad(pBlks) ? 1 : 0;
    }

    __aicore__ static inline int32_t CalcWPadBlk(int32_t K)
    {
        const int32_t kBlks = AlignUp32(K) >> BLK_SHIFT;
        return NeedBankPad(kBlks) ? 1 : 0;
    }

    __aicore__ static inline void IssueLoadWPad(GM_ADDR w, int32_t cStart, int32_t cRem, int32_t K)
    {
        const uint16_t padBlk = static_cast<uint16_t>(CalcWPadBlk(K));
        GmToUbPad(UbBlk<T>(UB_DATA_OFF >> 5),
                  reinterpret_cast<__gm__ T*>(w) + static_cast<int64_t>(cStart) * K,
                  static_cast<uint16_t>(cRem), static_cast<uint32_t>(K * sizeof(T)), 0U, padBlk);
    }

    __aicore__ static inline int32_t IssueCopyInXFullWidth(
        __ubuf__ T* xRawSlot, __gm__ T* xGmPtr,
        int64_t ncBaseIn, int32_t H, int32_t W, int32_t cRem,
        int32_t ihMin, int32_t curHIn, bool wantBankPad = true)
    {
        const int32_t sliceElems = curHIn * W;
        const int64_t planeElems = static_cast<int64_t>(H) * W;
        const int64_t gmStart = ncBaseIn + static_cast<int64_t>(ihMin) * W;
        if (curHIn == H && ((sliceElems & (ELEMS_PER_BLK - 1)) == 0) && ((gmStart & (ELEMS_PER_BLK - 1)) == 0)) {
            const uint64_t totalBlks = (static_cast<uint64_t>(cRem) * static_cast<uint64_t>(sliceElems)) >> BLK_SHIFT;
            if (totalBlks <= 65535ULL) {
                copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(xRawSlot),
                                reinterpret_cast<__gm__ void*>(xGmPtr + gmStart),
                                0, 1U, static_cast<uint16_t>(totalBlks), 0U, 0U);
                return 0;
            }
        }
        const int32_t pBlks = AlignUp32(sliceElems) >> BLK_SHIFT;
        const uint16_t dstGapBlks = (wantBankPad && NeedBankPad(pBlks)) ? 1U : 0U;
        const uint32_t gapBytes = static_cast<uint32_t>((planeElems - sliceElems) * sizeof(T));
        GmToUbPad(xRawSlot, xGmPtr + gmStart,
                  static_cast<uint16_t>(cRem),
                  static_cast<uint32_t>(sliceElems * sizeof(T)),
                  gapBytes, dstGapBlks);
        return static_cast<int32_t>(dstGapBlks);
    }

    __aicore__ static inline void IssueCopyOutYFullWidth(
        __gm__ T* yGmPtr, __ubuf__ T* yRawSlot,
        int64_t ncBaseOut, int32_t HOut, int32_t WOut, int32_t cRem,
        int32_t oh0, int32_t curHOut, bool wantBankPad = true)
    {
        const int32_t sliceElems = curHOut * WOut;
        const int64_t planeElems = static_cast<int64_t>(HOut) * WOut;
        const int64_t gmStart = ncBaseOut + static_cast<int64_t>(oh0) * WOut;
        if (curHOut == HOut && ((sliceElems & (ELEMS_PER_BLK - 1)) == 0) && ((gmStart & (ELEMS_PER_BLK - 1)) == 0)) {
            const uint64_t totalBlks = (static_cast<uint64_t>(cRem) * static_cast<uint64_t>(sliceElems)) >> BLK_SHIFT;
            if (totalBlks <= 65535ULL) {
                copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(yGmPtr + gmStart),
                                reinterpret_cast<__ubuf__ void*>(yRawSlot),
                                0, 1U, static_cast<uint16_t>(totalBlks), 0U, 0U);
                return;
            }
        }
        const int32_t pBlks = AlignUp32(sliceElems) >> BLK_SHIFT;
        const uint16_t srcGapBlks = (wantBankPad && NeedBankPad(pBlks)) ? 1U : 0U;
        const uint32_t gapBytes = static_cast<uint32_t>((planeElems - sliceElems) * sizeof(T));
        UbToGmPad(yGmPtr + gmStart, yRawSlot,
                  static_cast<uint16_t>(cRem),
                  static_cast<uint32_t>(sliceElems * sizeof(T)),
                  srcGapBlks, gapBytes);
    }

    __aicore__ static inline void ReplicateWeight64(__ubuf__ T* wTrans, int32_t cTile, int32_t K)
    {
        if (cTile < 64) {
            const int32_t copies = (cTile == 16) ? 4 : 2;
            constexpr uint16_t repBlks = static_cast<uint16_t>((W_GUARD_COLS * sizeof(T)) >> 5); // 8 blks = 256B!
            const uint8_t kRep = static_cast<uint8_t>(K);
            set_mask_norm();
            set_vector_mask(0ULL, (cTile == 16) ? 0xFFFFULL : 0xFFFFFFFFULL);
            #pragma clang loop unroll(disable)
            for (int32_t rc = 1; rc < copies; ++rc) {
                if constexpr (sizeof(T) == 2) {
                    vcopy(reinterpret_cast<__ubuf__ uint16_t*>(wTrans + rc * cTile),
                          reinterpret_cast<__ubuf__ uint16_t*>(wTrans),
                          kRep, 1, 1, repBlks, repBlks);
                } else {
                    vcopy(reinterpret_cast<__ubuf__ uint32_t*>(wTrans + rc * cTile),
                          reinterpret_cast<__ubuf__ uint32_t*>(wTrans),
                          kRep, 1, 1, repBlks, repBlks);
                }
            }
            pipe_barrier(PIPE_V);
        }
    }

    __aicore__ static inline void ReplicateBias64(__ubuf__ float* bLocal, int32_t cTile)
    {
        if (cTile < 64) {
            const int32_t copies = (cTile == 16) ? 4 : 2;
            set_mask_norm();
            set_vector_mask(0ULL, (cTile == 16) ? 0xFFFFULL : 0xFFFFFFFFULL);
            #pragma clang loop unroll(disable)
            for (int32_t rc = 1; rc < copies; ++rc) {
                vcopy(reinterpret_cast<__ubuf__ uint32_t*>(bLocal + rc * cTile),
                      reinterpret_cast<__ubuf__ uint32_t*>(bLocal), 1, 1, 1, 0, 0);
            }
            pipe_barrier(PIPE_V);
        }
    }

    __aicore__ static inline void InitAccWithBias64(__ubuf__ float* acc, __ubuf__ float* bLocal, int32_t accElems)
    {
        const int32_t totalReps64 = accElems >> 6;
        set_mask_norm();
        set_vector_mask(0ULL, ~0ULL);
        int32_t doneRep = 0;
        #pragma clang loop unroll(disable)
        while (doneRep < totalReps64) {
            const int32_t rem = totalReps64 - doneRep;
            const uint8_t rep = static_cast<uint8_t>(rem > 255 ? 255 : rem);
            vcopy(reinterpret_cast<__ubuf__ uint32_t*>(acc + (doneRep << 6)),
                  reinterpret_cast<__ubuf__ uint32_t*>(bLocal),
                  rep, 1, 1, 8, 0);
            doneRep += rep;
        }
    }

    __aicore__ static inline void AddBias64(__ubuf__ float* acc, __ubuf__ float* bLocal, int32_t accElems)
    {
        const int32_t totalReps64 = accElems >> 6;
        set_mask_norm();
        set_vector_mask(0ULL, ~0ULL);
        int32_t doneRep = 0;
        #pragma clang loop unroll(disable)
        while (doneRep < totalReps64) {
            const int32_t rem = totalReps64 - doneRep;
            const uint8_t rep = static_cast<uint8_t>(rem > 255 ? 255 : rem);
            __ubuf__ float* aPtr = acc + (doneRep << 6);
            vadd(aPtr, aPtr, bLocal, rep, 1, 1, 1, 8, 8, 0);
            doneRep += rep;
        }
        pipe_barrier(PIPE_V);
    }

    __aicore__ static inline int32_t BuildWeightPhases(
        __ubuf__ T* wTrans, int32_t K, int32_t kAlign, uint32_t wAvailBytes)
    {
        constexpr uint32_t tapBytes = static_cast<uint32_t>(W_GUARD_COLS) * static_cast<uint32_t>(sizeof(T));
        constexpr uint32_t tapBlks = tapBytes >> 5;
        const uint32_t kBytes = static_cast<uint32_t>(K) * tapBytes;
        const uint32_t stride4Bytes = ((static_cast<uint32_t>(kAlign) * tapBytes + 511U) & ~511U) + 128U;
        if (wAvailBytes >= 3U * stride4Bytes + kBytes) {
            const int32_t stride4Elems = static_cast<int32_t>(stride4Bytes / sizeof(T));
            const uint16_t copyBlks = static_cast<uint16_t>(static_cast<uint32_t>(K) * tapBlks);
            #pragma clang loop unroll(disable)
            for (int32_t p = 1; p < 4; ++p) {
                copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(wTrans + p * stride4Elems),
                                  reinterpret_cast<__ubuf__ void*>(wTrans),
                                  0, 1U, copyBlks, 0U, 0U);
            }
            pipe_barrier(PIPE_V);
            return stride4Elems;
        }
        return 0;
    }

    template <uint16_t SRC0_BLK, uint32_t SRC0_REP>
    __aicore__ static inline void SelectPhase4Pair(
        uint32_t bd, __ubuf__ T* xTap, __ubuf__ T* wTap, int32_t wPhaseStride,
        __ubuf__ T*& wA, __ubuf__ T*& wB)
    {
        const uint32_t bn = (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(xTap)) >> 5) & 15U;
        const uint32_t bm0 = (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(wTap)) >> 5) & 15U;
        const uint32_t dxn = (bn - bd) & 15U;
        uint32_t pA = 0U;
        uint32_t pB = 0U;
        if constexpr (sizeof(T) == 2) {
            if constexpr (SRC0_BLK == 2U) {
                const uint32_t wantA = ((dxn & 8U) != 0U) ? 8U : 12U;
                pA = ((bd + wantA - bm0) >> 2) & 3U;
                pB = pA ^ 2U;
            } else if constexpr (SRC0_REP == 4U) {
                const uint32_t wantA = ((dxn & 4U) != 0U) ? 8U : 12U;
                pA = ((bd + wantA - bm0) >> 2) & 3U;
                pB = (((bd ^ 8U) + (wantA ^ 4U) - bm0) >> 2) & 3U;
            } else {
                const uint32_t wantA = ((dxn & 4U) != 0U) ? 8U : 12U;
                pA = ((bd + wantA - bm0) >> 2) & 3U;
                pB = pA ^ 2U;
            }
        } else {
            const uint32_t wantA = (dxn < 8U) ? 12U : ((dxn < 12U) ? 4U : 8U);
            pA = ((bd + wantA - bm0) >> 2) & 3U;
            if constexpr (SRC0_REP == 8U) {
                pB = pA ^ 2U;
            } else {
                const uint32_t dxnB = dxn ^ 8U;
                const uint32_t wantB = (dxnB < 8U) ? 12U : ((dxnB < 12U) ? 4U : 8U);
                pB = (((bd ^ 8U) + wantB - bm0) >> 2) & 3U;
            }
        }
        wA = wTap + static_cast<int32_t>(pA) * wPhaseStride;
        wB = wTap + static_cast<int32_t>(pB) * wPhaseStride;
    }

    template <uint16_t SRC0_BLK, uint32_t SRC0_REP, bool NEED_CHUNK>
    __aicore__ static inline void AccumulateTapSplit16(
        __ubuf__ float* accDst, __ubuf__ T* xTap, __ubuf__ T* wTap,
        int32_t fullReps, int32_t wPhaseStride)
    {
        constexpr uint8_t s0Rep1 = static_cast<uint8_t>(SRC0_REP);
        constexpr uint8_t s0Rep2 = static_cast<uint8_t>(SRC0_REP << 1);
        constexpr int32_t xStepElems = static_cast<int32_t>(SRC0_REP) << BLK_SHIFT;
        if constexpr (!NEED_CHUNK) {
            if (wPhaseStride == 0 || fullReps < 8) {
                vmla(accDst, xTap, wTap, static_cast<uint8_t>(fullReps), 1, SRC0_BLK, 1, 8, s0Rep1, 0);
            } else {
                const uint32_t bd = (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(accDst)) >> 5) & 15U;
                __ubuf__ T* wA = wTap;
                __ubuf__ T* wB = wTap;
                SelectPhase4Pair<SRC0_BLK, SRC0_REP>(bd, xTap, wTap, wPhaseStride, wA, wB);
                vmla(accDst, xTap, wA, static_cast<uint8_t>((fullReps + 1) >> 1), 1, SRC0_BLK, 1, 16, s0Rep2, 0);
                vmla(accDst + 64, xTap + xStepElems, wB, static_cast<uint8_t>(fullReps >> 1), 1, SRC0_BLK, 1, 16, s0Rep2, 0);
            }
            return;
        }
        if (wPhaseStride == 0 || fullReps < 8) {
            int32_t done = 0;
            while (done < fullReps) {
                const int32_t rem = fullReps - done;
                const uint8_t rep = static_cast<uint8_t>(rem > 255 ? 255 : rem);
                vmla(accDst + done * 64, xTap + done * xStepElems, wTap, rep, 1, SRC0_BLK, 1, 8, s0Rep1, 0);
                done += rep;
            }
            return;
        }
        int32_t done = 0;
        while (done < fullReps) {
            const int32_t rem = fullReps - done;
            const int32_t chunk = (rem > 508) ? 508 : rem;
            __ubuf__ float* aCur = accDst + done * 64;
            __ubuf__ T* xCur = xTap + done * xStepElems;
            const uint32_t bd = (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(aCur)) >> 5) & 15U;
            __ubuf__ T* wA = wTap;
            __ubuf__ T* wB = wTap;
            SelectPhase4Pair<SRC0_BLK, SRC0_REP>(bd, xCur, wTap, wPhaseStride, wA, wB);
            vmla(aCur, xCur, wA, static_cast<uint8_t>((chunk + 1) >> 1), 1, SRC0_BLK, 1, 16, s0Rep2, 0);
            if (chunk > 1) {
                vmla(aCur + 64, xCur + xStepElems, wB, static_cast<uint8_t>(chunk >> 1), 1, SRC0_BLK, 1, 16, s0Rep2, 0);
            }
            done += chunk;
        }
    }

    template <uint16_t SRC0_BLK, uint32_t SRC0_REP, bool NEED_CHUNK>
    __aicore__ static inline void AccumulateRowSplit16(
        __ubuf__ float* accDst, __ubuf__ T* xRowBase, __ubuf__ T* wRowBase,
        int32_t kW, int32_t xKwStep, int32_t fullReps, int32_t wPhaseStride)
    {
        constexpr uint8_t s0Rep1 = static_cast<uint8_t>(SRC0_REP);
        constexpr uint8_t s0Rep2 = static_cast<uint8_t>(SRC0_REP << 1);
        constexpr int32_t xStepElems = static_cast<int32_t>(SRC0_REP) << BLK_SHIFT;
        if (wPhaseStride != 0 && fullReps >= 8 && (!NEED_CHUNK || fullReps <= 508)) {
            const uint32_t bd = (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(accDst)) >> 5) & 15U;
            const uint8_t repE = static_cast<uint8_t>((fullReps + 1) >> 1);
            const uint8_t repO = static_cast<uint8_t>(fullReps >> 1);
            const bool needBar = (repO < 16U);
            #pragma clang loop unroll(disable)
            for (int32_t kw = 0; kw < kW; ++kw) {
                __ubuf__ T* xTap = xRowBase + kw * xKwStep;
                __ubuf__ T* wTap = wRowBase + kw * W_GUARD_COLS;
                __ubuf__ T* wA = wTap;
                __ubuf__ T* wB = wTap;
                SelectPhase4Pair<SRC0_BLK, SRC0_REP>(bd, xTap, wTap, wPhaseStride, wA, wB);
                vmla(accDst, xTap, wA, repE, 1, SRC0_BLK, 1, 16, s0Rep2, 0);
                vmla(accDst + 64, xTap + xStepElems, wB, repO, 1, SRC0_BLK, 1, 16, s0Rep2, 0);
                if (needBar) {
                    pipe_barrier(PIPE_V);
                }
            }
            if (!needBar) {
                pipe_barrier(PIPE_V);
            }
        } else if (!NEED_CHUNK || (wPhaseStride == 0 && fullReps <= 255)) {
            const uint8_t rep = static_cast<uint8_t>(fullReps);
            const bool needBar = (rep < 16U);
            #pragma clang loop unroll(disable)
            for (int32_t kw = 0; kw < kW; ++kw) {
                vmla(accDst, xRowBase + kw * xKwStep, wRowBase + kw * W_GUARD_COLS,
                     rep, 1, SRC0_BLK, 1, 8, s0Rep1, 0);
                if (needBar) {
                    pipe_barrier(PIPE_V);
                }
            }
            if (!needBar) {
                pipe_barrier(PIPE_V);
            }
        } else {
            #pragma clang loop unroll(disable)
            for (int32_t kw = 0; kw < kW; ++kw) {
                AccumulateTapSplit16<SRC0_BLK, SRC0_REP, true>(
                    accDst, xRowBase + kw * xKwStep, wRowBase + kw * W_GUARD_COLS,
                    fullReps, wPhaseStride);
                pipe_barrier(PIPE_V);
            }
        }
    }

    __aicore__ static inline void ScatterGuardS2Quad(
        __ubuf__ T* xPad, __ubuf__ T* xTrans,
        int32_t curHIn, int32_t W, int32_t cTile, int32_t guardCols, int32_t sOut, int32_t quadPx)
    {
        const uint16_t cBlksT = static_cast<uint16_t>((cTile * sizeof(T)) >> 5);
        const int32_t evenW = (W + 1) >> 1;
        const int32_t oddW = W >> 1;
        const int32_t rowElems = W * cTile;
        const int32_t qStrideElems = quadPx * cTile;
        const int32_t sOutElems = sOut * cTile;
        const int32_t gElems = guardCols * cTile;
        #pragma clang loop unroll(disable)
        for (int32_t r = 0; r < curHIn; ++r) {
            const int32_t rp = r & 1;
            const int32_t rHalf = r >> 1;
            __ubuf__ T* srcRow = xTrans + r * rowElems;
            __ubuf__ T* dstEven = xPad + (rp * 2) * qStrideElems + gElems + rHalf * sOutElems;
            copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(dstEven),
                              reinterpret_cast<__ubuf__ void*>(srcRow),
                              0, static_cast<uint16_t>(evenW), cBlksT, cBlksT, 0U);
            if (oddW > 0) {
                __ubuf__ T* dstOdd = dstEven + qStrideElems;
                copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(dstOdd),
                                  reinterpret_cast<__ubuf__ void*>(srcRow + cTile),
                                  0, static_cast<uint16_t>(oddW), cBlksT, cBlksT, 0U);
            }
        }
    }

    __aicore__ static inline void AccumulateGuardS2Quad(
        __ubuf__ float* acc, __ubuf__ T* xPad, __ubuf__ T* wTrans,
        int32_t oh0, int32_t curHOut, int32_t ihMin, int32_t ihMax,
        int32_t kH, int32_t kW, int32_t pad, int32_t dilation,
        int32_t cTile, int32_t guardCols, int32_t sOut, int32_t quadPx, int32_t wPhaseStride = 0)
    {
        const int32_t pxShift = (cTile == 32) ? 1 : 2;
        constexpr uint32_t srcRep64 = (sizeof(T) == 2) ? 4U : 8U;
        const int32_t qElems = quadPx * cTile;
        #pragma clang loop unroll(disable)
        for (int32_t kh = 0; kh < kH; ++kh) {
            const int32_t khOff = kh * dilation - pad;
            const int32_t rBeg = CeilDivStride(ihMin - oh0 * 2 - khOff, 2);
            int32_t rEnd = FloorDivStridePlus1((ihMax - 1) - oh0 * 2 - khOff, 2);
            if (rEnd > curHOut) rEnd = curHOut;
            if (rBeg >= rEnd) {
                continue;
            }
            const int32_t ihRel0 = (oh0 + rBeg) * 2 + khOff - ihMin;
            const int32_t rp = ihRel0 & 1;
            const int32_t ihHalf0 = ihRel0 >> 1;
            const int32_t fullReps = ((rEnd - rBeg) * sOut) >> pxShift;
            const int32_t dstPx = rBeg * sOut;
            const int32_t srcBasePx = guardCols + ihHalf0 * sOut;
            __ubuf__ T* quadEven = xPad + (rp * 2) * qElems;
            __ubuf__ T* quadOdd = quadEven + qElems;
            __ubuf__ float* accDst = acc + dstPx * cTile;
            #pragma clang loop unroll(disable)
            for (int32_t kw = 0; kw < kW; ++kw) {
                const int32_t kwOff = kw * dilation - pad;
                const int32_t cp = kwOff & 1;
                const int32_t kwHalf = (kwOff >= 0) ? (kwOff >> 1) : -((-kwOff + 1) >> 1);
                __ubuf__ T* qPtr = (cp == 0) ? quadEven : quadOdd;
                AccumulateTapSplit16<1U, srcRep64, true>(
                    accDst, qPtr + (srcBasePx + kwHalf) * cTile,
                    wTrans + (kh * kW + kw) * W_GUARD_COLS, fullReps, wPhaseStride);
                pipe_barrier(PIPE_V);
            }
        }
    }

    __aicore__ static inline void AccumulateSpanDirect(
        __ubuf__ float* acc, __ubuf__ T* xTrans, __ubuf__ T* wVec,
        int32_t dstPx, int32_t srcPx, int32_t countPx,
        int32_t cTile, int32_t stride, uint8_t cBlksF32, uint32_t src0StepBlks)
    {
        if (src0StepBlks <= 255U) {
            const uint8_t s0Rep = static_cast<uint8_t>(src0StepBlks);
            int32_t done = 0;
            while (done < countPx) {
                const int32_t rem = countPx - done;
                const uint8_t rep = static_cast<uint8_t>(rem > 255 ? 255 : rem);
                vmla(acc + (dstPx + done) * cTile,
                     xTrans + (srcPx + done * stride) * cTile,
                     wVec, rep, 1, 1, 1, cBlksF32, s0Rep, 0);
                done += rep;
            }
        } else {
            #pragma clang loop unroll(disable)
            for (int32_t i = 0; i < countPx; ++i) {
                vmla(acc + (dstPx + i) * cTile,
                     xTrans + (srcPx + i * stride) * cTile,
                     wVec, 1, 1, 1, 1, 0, 0, 0);
            }
        }
    }

    // ==================== 0A. GuardS1 SINGLE-TILE Ultra-Lean Engine (GRD1 34..37: 0-InitSocState, 4-block L1I!) ====================
    // Host guarantees: K<=49, !aliasedAcc, maxRepsPerTap<=255, pad<=(kH-1)*dilation (curHIn>=1 for all splits).
    __aicore__ static inline void RunGuardSingle(
        GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
        const __gm__ DepthwiseConv2DTilingData* t, [[maybe_unused]] TPipe* pipeIn = nullptr)
    {
        InitSprs();
        __ubuf__ DepthwiseConv2DTilingData* tu = UbPtr<DepthwiseConv2DTilingData>(UB_TILING_OFF);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(tu),
                        reinterpret_cast<__gm__ void*>(const_cast<__gm__ DepthwiseConv2DTilingData*>(t)),
                        0, 1U, 2U, 0U, 0U);
        InitIotaScalar();
        set_flag(PIPE_S, PIPE_V, EVENT_ID3);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

        const uint32_t tid = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t hSplits = static_cast<uint32_t>(tu->hSplits);
        const uint32_t N = static_cast<uint32_t>(tu->N);
        uint32_t hSplitIdx = 0U;
        uint32_t ncg = tid;
        if (hSplits > 1U) {
            ncg = tid / hSplits;
            hSplitIdx = tid - ncg * hSplits;
        }
        uint32_t n = 0U;
        uint32_t cg = ncg;
        if (N > 1U) {
            cg = ncg / N;
            n = ncg - cg * N;
        }
        const int32_t C = static_cast<int32_t>(tu->C);
        const int32_t cTile = static_cast<int32_t>(tu->cTile);
        const int32_t cStart = static_cast<int32_t>(cg) * cTile;
        const int32_t cRem = (cStart + cTile <= C) ? cTile : (C - cStart);

        const int32_t HOut = static_cast<int32_t>(tu->HOut);
        int32_t oh0 = 0;
        int32_t curHOut = HOut;
        if (hSplits > 1U) {
            const uint32_t hOutU = static_cast<uint32_t>(HOut);
            const uint32_t baseR = hOutU / hSplits;
            const uint32_t remR = hOutU - baseR * hSplits;
            oh0 = static_cast<int32_t>((hSplitIdx < remR)
                ? (hSplitIdx * (baseR + 1U))
                : (remR * (baseR + 1U) + (hSplitIdx - remR) * baseR));
            curHOut = static_cast<int32_t>((hSplitIdx < remR) ? (baseR + 1U) : baseR);
        }

        const int32_t H = static_cast<int32_t>(tu->H);
        const int32_t W = static_cast<int32_t>(tu->W);
        const int32_t WOut = static_cast<int32_t>(tu->WOut);
        const int32_t pad = static_cast<int32_t>(tu->pad);
        const int32_t dilation = static_cast<int32_t>(tu->dilation);
        const int32_t kH = static_cast<int32_t>(tu->kH);
        const int32_t kW = static_cast<int32_t>(tu->kW);
        const int32_t K = kH * kW;

        int32_t ihMin = oh0 - pad;
        int32_t ihMax = (oh0 + curHOut - 1) + (kH - 1) * dilation - pad + 1;
        if (ihMin < 0) ihMin = 0;
        if (ihMax > H) ihMax = H;
        const int32_t curHIn = ihMax - ihMin;
        const int64_t ncIdx = static_cast<int64_t>(n) * C + cStart;
        const int64_t planeIn = static_cast<int64_t>(H) * W;
        const int32_t sliceIn = curHIn * W;
        const int32_t pInAlign = AlignUp32(sliceIn);

        // Back-to-back single-intrinsic MTE2 launches (1D LoadBias + 1D Fast X when aligned!)
        GmToUbPad(UbBlk<T>(UB_DATA_OFF >> 5),
                  reinterpret_cast<__gm__ T*>(w) + static_cast<int64_t>(cStart) * K,
                  static_cast<uint16_t>(cRem),
                  static_cast<uint32_t>(K * sizeof(T)), 0U, 0U);
        if constexpr (HAS_BIAS) {
            LoadBias(UbBlk<float>(tu->blkBias), b, cStart, cRem);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        const int32_t inPad = IssueCopyInXFullWidth(
            UbBlk<T>(tu->blkXRaw), reinterpret_cast<__gm__ T*>(x),
            ncIdx * planeIn, H, W, cRem, ihMin, curHIn, true);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        const int32_t kAlign = AlignUp32(K);
        const int32_t sliceOut = curHOut * WOut;
        const int32_t pOutAlign = AlignUp32(sliceOut);
        const int64_t planeOut = static_cast<int64_t>(HOut) * WOut;
        const int32_t outPad = CalcPadBlk(ncIdx * planeOut, HOut, WOut, cRem, oh0, curHOut);
        const int32_t S = static_cast<int32_t>(tu->guardStride);
        const int32_t guardCols = static_cast<int32_t>(tu->guardCols);
        const int32_t accGuardElems = curHOut * S * cTile;

        // Overlap InitIotaVec + unified 3-stage VA build + xPad zeroing behind in-flight M2(W/B/X)
        wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
        InitIotaVec();
        BuildVa3StageCompact(tu->blkWTrans, tu->blkXTrans, tu->blkXRaw, tu->blkYRaw, tu->blkYTrans,
                             cTile, kAlign, pInAlign, pOutAlign, W_GUARD_COLS, 0, inPad, outPad, true);

        set_mask_count();
        if constexpr (!HAS_BIAS) {
            set_vector_mask(0ULL, static_cast<uint64_t>(accGuardElems));
            vector_dup(UbBlk<float>(tu->blkAcc), 0.0f, 1, 1, 1, 8, 0);
        }
        const uint32_t xPadElems = static_cast<uint32_t>(
            (guardCols + curHIn * S + static_cast<int32_t>(tu->guardTail)) * cTile);
        set_vector_mask(0ULL, static_cast<uint64_t>(xPadElems));
        vector_dup(UbBlk<T>(tu->blkXPad), static_cast<T>(0), 1, 1, 1, 8, 0);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        RunChToPxCompact(UB_VAW_OFF, cTile, kAlign, W_GUARD_COLS);
        pipe_barrier(PIPE_V);

        __ubuf__ T* wTrans = UbBlk<T>(tu->blkWTrans);
        __ubuf__ float* bLocal = UbBlk<float>(tu->blkBias);
        __ubuf__ float* acc = UbBlk<float>(tu->blkAcc);
        if (cTile < 64) {
            const int32_t copies = (cTile == 16) ? 4 : 2;
            constexpr uint16_t repBlks = static_cast<uint16_t>((W_GUARD_COLS * sizeof(T)) >> 5);
            const uint8_t kRep = static_cast<uint8_t>(K);
            set_mask_norm();
            set_vector_mask(0ULL, (cTile == 16) ? 0xFFFFULL : 0xFFFFFFFFULL);
            #pragma clang loop unroll(disable)
            for (int32_t rc = 1; rc < copies; ++rc) {
                if constexpr (sizeof(T) == 2) {
                    vcopy(reinterpret_cast<__ubuf__ uint16_t*>(wTrans + rc * cTile),
                          reinterpret_cast<__ubuf__ uint16_t*>(wTrans),
                          kRep, 1, 1, repBlks, repBlks);
                } else {
                    vcopy(reinterpret_cast<__ubuf__ uint32_t*>(wTrans + rc * cTile),
                          reinterpret_cast<__ubuf__ uint32_t*>(wTrans),
                          kRep, 1, 1, repBlks, repBlks);
                }
                if constexpr (HAS_BIAS) {
                    vcopy(reinterpret_cast<__ubuf__ uint32_t*>(bLocal + rc * cTile),
                          reinterpret_cast<__ubuf__ uint32_t*>(bLocal), 1, 1, 1, 0, 0);
                }
            }
            pipe_barrier(PIPE_V);
        }
        if constexpr (HAS_BIAS) {
            set_mask_norm();
            set_vector_mask(0ULL, ~0ULL);
            vcopy(reinterpret_cast<__ubuf__ uint32_t*>(acc),
                  reinterpret_cast<__ubuf__ uint32_t*>(bLocal),
                  static_cast<uint8_t>(accGuardElems >> 6), 1, 1, 8, 0);
        }

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        RunChToPxCompact(UB_VAX0_OFF, cTile, pInAlign, cTile);
        pipe_barrier(PIPE_V);

        const uint16_t cBlksT = static_cast<uint16_t>((cTile * sizeof(T)) >> 5);
        __ubuf__ T* xPad = UbBlk<T>(tu->blkXPad);
        copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(xPad + guardCols * cTile),
                          reinterpret_cast<__ubuf__ void*>(UbBlk<T>(tu->blkXTrans)),
                          0, static_cast<uint16_t>(curHIn),
                          static_cast<uint16_t>(W * cBlksT),
                          0U, static_cast<uint16_t>((S - W) * cBlksT));
        pipe_barrier(PIPE_V);

        set_mask_norm();
        set_vector_mask(0ULL, ~0ULL);
        const int32_t pxShift = (cTile == 64) ? 0 : ((cTile == 32) ? 1 : 2);
        constexpr uint8_t srcRep64 = (sizeof(T) == 2) ? 4U : 8U;
        #pragma clang loop unroll(disable)
        for (int32_t kh = 0; kh < kH; ++kh) {
            const int32_t khOff = kh * dilation - pad;
            const int32_t rBeg = (ihMin > oh0 + khOff) ? (ihMin - oh0 - khOff) : 0;
            int32_t rEnd = ihMax - oh0 - khOff;
            if (rEnd > curHOut) rEnd = curHOut;
            if (rBeg >= rEnd) {
                continue;
            }
            const uint8_t rep = static_cast<uint8_t>(((rEnd - rBeg) * S) >> pxShift);
            __ubuf__ float* accDst = acc + rBeg * S * cTile;
            const int32_t srcRowBase = guardCols + ((oh0 + rBeg) + khOff - ihMin) * S - pad;
            const bool needBar = (rep < 16U);
            #pragma clang loop unroll(disable)
            for (int32_t kw = 0; kw < kW; ++kw) {
                vmla(accDst, xPad + (srcRowBase + kw * dilation) * cTile,
                     wTrans + (kh * kW + kw) * W_GUARD_COLS, rep, 1, 1, 1, 8, srcRep64, 0);
                if (needBar) {
                    pipe_barrier(PIPE_V);
                }
            }
            if (!needBar) {
                pipe_barrier(PIPE_V);
            }
        }

        if constexpr (sizeof(T) == 2) {
            set_mask_count();
            set_vector_mask(0ULL, static_cast<uint64_t>(accGuardElems));
            vconv_f322f16r(xPad, acc, 1, 1, 1, 4, 8);
            pipe_barrier(PIPE_V);
            if (S != WOut) {
                copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(UbBlk<T>(tu->blkYTrans)),
                                  reinterpret_cast<__ubuf__ void*>(xPad),
                                  0, static_cast<uint16_t>(curHOut),
                                  static_cast<uint16_t>(WOut * cBlksT),
                                  static_cast<uint16_t>((S - WOut) * cBlksT), 0U);
                pipe_barrier(PIPE_V);
            }
        } else {
            if (S != WOut) {
                copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(UbBlk<T>(tu->blkYTrans)),
                                  reinterpret_cast<__ubuf__ void*>(acc),
                                  0, static_cast<uint16_t>(curHOut),
                                  static_cast<uint16_t>(WOut * cBlksT),
                                  static_cast<uint16_t>((S - WOut) * cBlksT), 0U);
                pipe_barrier(PIPE_V);
            }
        }
        RunPxToChCompact(UB_VAY0_OFF, cTile, pOutAlign);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        IssueCopyOutYFullWidth(reinterpret_cast<__gm__ T*>(y), UbBlk<T>(tu->blkYRaw),
                               ncIdx * planeOut, HOut, WOut, cRem, oh0, curHOut, true);
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
    }

    // ==================== 0B. GuardS2 SINGLE-TILE Ultra-Lean Engine (GS21 38..41, 0-InitSocState + compact L1I!) ====================
    // Host guarantees: K<=49, !aliasedAcc, maxRepsPerTap<=255, pad<=(kH-1)*dilation (curHIn>=1 for all splits).
    __aicore__ static inline void RunGuardS2Single(
        GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
        const __gm__ DepthwiseConv2DTilingData* t, [[maybe_unused]] TPipe* pipeIn = nullptr)
    {
        InitSprs();
        __ubuf__ DepthwiseConv2DTilingData* tu = UbPtr<DepthwiseConv2DTilingData>(UB_TILING_OFF);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(tu),
                        reinterpret_cast<__gm__ void*>(const_cast<__gm__ DepthwiseConv2DTilingData*>(t)),
                        0, 1U, 2U, 0U, 0U);
        InitIotaScalar();
        set_flag(PIPE_S, PIPE_V, EVENT_ID3);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

        const uint32_t tid = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t hSplits = static_cast<uint32_t>(tu->hSplits);
        const uint32_t N = static_cast<uint32_t>(tu->N);
        uint32_t hSplitIdx = 0U;
        uint32_t ncg = tid;
        if (hSplits > 1U) {
            ncg = tid / hSplits;
            hSplitIdx = tid - ncg * hSplits;
        }
        uint32_t n = 0U;
        uint32_t cg = ncg;
        if (N > 1U) {
            cg = ncg / N;
            n = ncg - cg * N;
        }
        const int32_t C = static_cast<int32_t>(tu->C);
        const int32_t cTile = static_cast<int32_t>(tu->cTile);
        const int32_t cStart = static_cast<int32_t>(cg) * cTile;
        const int32_t cRem = (cStart + cTile <= C) ? cTile : (C - cStart);

        const int32_t HOut = static_cast<int32_t>(tu->HOut);
        int32_t oh0 = 0;
        int32_t curHOut = HOut;
        if (hSplits > 1U) {
            const uint32_t hOutU = static_cast<uint32_t>(HOut);
            const uint32_t baseR = hOutU / hSplits;
            const uint32_t remR = hOutU - baseR * hSplits;
            oh0 = static_cast<int32_t>((hSplitIdx < remR)
                ? (hSplitIdx * (baseR + 1U))
                : (remR * (baseR + 1U) + (hSplitIdx - remR) * baseR));
            curHOut = static_cast<int32_t>((hSplitIdx < remR) ? (baseR + 1U) : baseR);
        }

        const int32_t H = static_cast<int32_t>(tu->H);
        const int32_t W = static_cast<int32_t>(tu->W);
        const int32_t WOut = static_cast<int32_t>(tu->WOut);
        const int32_t pad = static_cast<int32_t>(tu->pad);
        const int32_t dilation = static_cast<int32_t>(tu->dilation);
        const int32_t kH = static_cast<int32_t>(tu->kH);
        const int32_t kW = static_cast<int32_t>(tu->kW);
        const int32_t K = kH * kW;

        int32_t ihMin = oh0 * 2 - pad;
        int32_t ihMax = (oh0 + curHOut - 1) * 2 + (kH - 1) * dilation - pad + 1;
        if (ihMin < 0) ihMin = 0;
        if (ihMax > H) ihMax = H;
        const int32_t curHIn = ihMax - ihMin;
        const int64_t ncIdx = static_cast<int64_t>(n) * C + cStart;
        const int64_t planeIn = static_cast<int64_t>(H) * W;
        const int32_t sliceIn = curHIn * W;
        const int32_t pInAlign = AlignUp32(sliceIn);

        GmToUbPad(UbBlk<T>(UB_DATA_OFF >> 5),
                  reinterpret_cast<__gm__ T*>(w) + static_cast<int64_t>(cStart) * K,
                  static_cast<uint16_t>(cRem),
                  static_cast<uint32_t>(K * sizeof(T)), 0U, 0U);
        if constexpr (HAS_BIAS) {
            LoadBias(UbBlk<float>(tu->blkBias), b, cStart, cRem);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        const int32_t inPad = IssueCopyInXFullWidth(
            UbBlk<T>(tu->blkXRaw), reinterpret_cast<__gm__ T*>(x),
            ncIdx * planeIn, H, W, cRem, ihMin, curHIn, true);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        const int32_t kAlign = AlignUp32(K);
        const int32_t sliceOut = curHOut * WOut;
        const int32_t pOutAlign = AlignUp32(sliceOut);
        const int64_t planeOut = static_cast<int64_t>(HOut) * WOut;
        const int32_t outPad = CalcPadBlk(ncIdx * planeOut, HOut, WOut, cRem, oh0, curHOut);
        const int32_t sOut = static_cast<int32_t>(UbLoadV(&tu->guardStride));
        const int32_t guardCols = static_cast<int32_t>(UbLoadV(&tu->guardCols));
        const int32_t guardTail = static_cast<int32_t>(UbLoadV(&tu->guardTail));
        const int32_t evenRows = (curHIn + 1) >> 1;
        const int32_t accGuardElems = curHOut * sOut * cTile;
        const bool useS2Half = (cTile == 64) || ((sizeof(T) == 2) && (cTile == 16));
        const int32_t pxAl = useS2Half
            ? ((cTile == 64) ? ((sizeof(T) == 2) ? 4 : 2) : 16)
            : ((cTile == 32 && sizeof(T) == 4) ? 4 : 8);
        const int32_t curHalfOrQuadPx = ((useS2Half
            ? (guardCols + evenRows * (sOut * 2) + guardTail)
            : (guardCols + evenRows * sOut + guardTail)) + (pxAl - 1)) & ~(pxAl - 1);

        wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
        InitIotaVec();
        BuildVa3StageCompact(UbLoadV(&tu->blkWTrans), UbLoadV(&tu->blkXTrans), UbLoadV(&tu->blkXRaw),
                             UbLoadV(&tu->blkYRaw), UbLoadV(&tu->blkYTrans),
                             cTile, kAlign, pInAlign, pOutAlign, W_GUARD_COLS, 0, inPad, outPad, true);

        set_mask_count();
        if constexpr (!HAS_BIAS) {
            set_vector_mask(0ULL, static_cast<uint64_t>(accGuardElems));
            vector_dup(UbBlk<float>(UbLoadV(&tu->blkAcc)), 0.0f, 1, 1, 1, 8, 0);
        }
        const uint32_t xPadElems = static_cast<uint32_t>((useS2Half ? 2 : 4) * curHalfOrQuadPx * cTile);
        set_vector_mask(0ULL, static_cast<uint64_t>(xPadElems));
        vector_dup(UbBlk<T>(UbLoadV(&tu->blkXPad)), static_cast<T>(0), 1, 1, 1, 8, 0);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        RunChToPxCompact(UB_VAW_OFF, cTile, kAlign, W_GUARD_COLS);
        pipe_barrier(PIPE_V);

        __ubuf__ T* wTrans = UbBlk<T>(UbLoadV(&tu->blkWTrans));
        __ubuf__ float* bLocal = UbBlk<float>(UbLoadV(&tu->blkBias));
        __ubuf__ float* acc = UbBlk<float>(UbLoadV(&tu->blkAcc));
        if (cTile < 64) {
            const int32_t copies = (cTile == 16) ? 4 : 2;
            constexpr uint16_t repBlks = static_cast<uint16_t>((W_GUARD_COLS * sizeof(T)) >> 5);
            const uint8_t kRep = static_cast<uint8_t>(K);
            set_mask_norm();
            set_vector_mask(0ULL, (cTile == 16) ? 0xFFFFULL : 0xFFFFFFFFULL);
            #pragma clang loop unroll(disable)
            for (int32_t rc = 1; rc < copies; ++rc) {
                if constexpr (sizeof(T) == 2) {
                    vcopy(reinterpret_cast<__ubuf__ uint16_t*>(wTrans + rc * cTile),
                          reinterpret_cast<__ubuf__ uint16_t*>(wTrans),
                          kRep, 1, 1, repBlks, repBlks);
                } else {
                    vcopy(reinterpret_cast<__ubuf__ uint32_t*>(wTrans + rc * cTile),
                          reinterpret_cast<__ubuf__ uint32_t*>(wTrans),
                          kRep, 1, 1, repBlks, repBlks);
                }
                if constexpr (HAS_BIAS) {
                    vcopy(reinterpret_cast<__ubuf__ uint32_t*>(bLocal + rc * cTile),
                          reinterpret_cast<__ubuf__ uint32_t*>(bLocal), 1, 1, 1, 0, 0);
                }
            }
            pipe_barrier(PIPE_V);
        }
        const uint32_t wEndBlk = HAS_BIAS
            ? static_cast<uint32_t>(UbLoadV(&tu->blkBias))
            : static_cast<uint32_t>(UbLoadV(&tu->blkXRaw));
        const int32_t wPhaseStride = BuildWeightPhases(
            wTrans, K, kAlign, (wEndBlk - static_cast<uint32_t>(UbLoadV(&tu->blkWTrans))) << 5);
        if constexpr (HAS_BIAS) {
            set_mask_norm();
            set_vector_mask(0ULL, ~0ULL);
            vcopy(reinterpret_cast<__ubuf__ uint32_t*>(acc),
                  reinterpret_cast<__ubuf__ uint32_t*>(bLocal),
                  static_cast<uint8_t>(accGuardElems >> 6), 1, 1, 8, 0);
        }

        const uint16_t cBlksT = static_cast<uint16_t>((cTile * sizeof(T)) >> 5);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        RunChToPxCompact(UB_VAX0_OFF, cTile, pInAlign, cTile);
        pipe_barrier(PIPE_V);

        __ubuf__ T* xPad = UbBlk<T>(UbLoadV(&tu->blkXPad));
        __ubuf__ T* xTrans = UbBlk<T>(UbLoadV(&tu->blkXTrans));
        if (useS2Half) {
            const int32_t sIn = sOut * 2;
            const int32_t oddRows = curHIn >> 1;
            const uint16_t rowBlks = static_cast<uint16_t>(W * cBlksT);
            const uint16_t dstGap = static_cast<uint16_t>((sIn - W) * cBlksT);
            copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(xPad + guardCols * cTile),
                              reinterpret_cast<__ubuf__ void*>(xTrans),
                              0, static_cast<uint16_t>(evenRows), rowBlks, rowBlks, dstGap);
            if (oddRows > 0) {
                copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(xPad + (curHalfOrQuadPx + guardCols) * cTile),
                                  reinterpret_cast<__ubuf__ void*>(xTrans + W * cTile),
                                  0, static_cast<uint16_t>(oddRows), rowBlks, rowBlks, dstGap);
            }
            pipe_barrier(PIPE_V);
            set_mask_norm();
            set_vector_mask(0ULL, ~0ULL);
            const int32_t pxShift = (cTile == 64) ? 0 : 2;
            constexpr uint32_t srcRepS2 = (sizeof(T) == 2) ? 8U : 16U;
            #pragma clang loop unroll(disable)
            for (int32_t kh = 0; kh < kH; ++kh) {
                const int32_t khOff = kh * dilation - pad;
                const int32_t rBeg = CeilDivStride(ihMin - oh0 * 2 - khOff, 2);
                int32_t rEnd = FloorDivStridePlus1((ihMax - 1) - oh0 * 2 - khOff, 2);
                if (rEnd > curHOut) rEnd = curHOut;
                if (rBeg >= rEnd) continue;
                const int32_t ihRel0 = (oh0 + rBeg) * 2 + khOff - ihMin;
                __ubuf__ T* basePad = ((ihRel0 & 1) == 0) ? xPad : (xPad + curHalfOrQuadPx * cTile);
                const int32_t fullReps = ((rEnd - rBeg) * sOut) >> pxShift;
                __ubuf__ float* accDst = acc + rBeg * sOut * cTile;
                const int32_t srcRowBase = guardCols + (ihRel0 >> 1) * sIn - pad;
                if (cTile == 64) {
                    AccumulateRowSplit16<1U, srcRepS2, false>(
                        accDst, basePad + srcRowBase * 64, wTrans + kh * kW * W_GUARD_COLS,
                        kW, dilation * 64, fullReps, wPhaseStride);
                } else {
                    if constexpr (sizeof(T) == 2) {
                        AccumulateRowSplit16<2U, 8U, false>(
                            accDst, basePad + srcRowBase * 16, wTrans + kh * kW * W_GUARD_COLS,
                            kW, dilation * 16, fullReps, wPhaseStride);
                    }
                }
            }
        } else {
            ScatterGuardS2Quad(xPad, xTrans, curHIn, W, cTile, guardCols, sOut, curHalfOrQuadPx);
            pipe_barrier(PIPE_V);
            set_mask_norm();
            set_vector_mask(0ULL, ~0ULL);
            AccumulateGuardS2Quad(acc, xPad, wTrans, oh0, curHOut, ihMin, ihMax,
                                  kH, kW, pad, dilation, cTile, guardCols, sOut, curHalfOrQuadPx, wPhaseStride);
        }

        if constexpr (sizeof(T) == 2) {
            set_mask_count();
            set_vector_mask(0ULL, static_cast<uint64_t>(accGuardElems));
            vconv_f322f16r(xPad, acc, 1, 1, 1, 4, 8);
            pipe_barrier(PIPE_V);
            if (sOut != WOut) {
                copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(UbBlk<T>(tu->blkYTrans)),
                                  reinterpret_cast<__ubuf__ void*>(xPad),
                                  0, static_cast<uint16_t>(curHOut),
                                  static_cast<uint16_t>(WOut * cBlksT),
                                  static_cast<uint16_t>((sOut - WOut) * cBlksT), 0U);
                pipe_barrier(PIPE_V);
            }
        } else {
            if (sOut != WOut) {
                copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(UbBlk<T>(tu->blkYTrans)),
                                  reinterpret_cast<__ubuf__ void*>(acc),
                                  0, static_cast<uint16_t>(curHOut),
                                  static_cast<uint16_t>(WOut * cBlksT),
                                  static_cast<uint16_t>((sOut - WOut) * cBlksT), 0U);
                pipe_barrier(PIPE_V);
            }
        }
        RunPxToChCompact(UB_VAY0_OFF, cTile, pOutAlign);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        IssueCopyOutYFullWidth(reinterpret_cast<__gm__ T*>(y), UbBlk<T>(tu->blkYRaw),
                               ncIdx * planeOut, HOut, WOut, cRem, oh0, curHOut, true);
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
    }

    __aicore__ static inline void PrefetchNextTaskX(
        __ubuf__ DepthwiseConv2DTilingData* tu,
        int64_t nextTid, int32_t stride, uint32_t nextSlot)
    {
        const int32_t hSplits = static_cast<int32_t>(UbLoadV(&tu->hSplits));
        const int32_t N = static_cast<int32_t>(UbLoadV(&tu->N));
        const int32_t C = static_cast<int32_t>(UbLoadV(&tu->C));
        const int32_t cTile = static_cast<int32_t>(UbLoadV(&tu->cTile));
        const int32_t hSplitIdx = (hSplits == 1) ? 0 : static_cast<int32_t>(nextTid % hSplits);
        const int64_t ncg = (hSplits == 1) ? nextTid : (nextTid / hSplits);
        const int32_t n = (N == 1) ? 0 : static_cast<int32_t>(ncg % N);
        const int32_t cg = (N == 1) ? static_cast<int32_t>(ncg) : static_cast<int32_t>(ncg / N);
        const int32_t cStart = cg * cTile;
        const int32_t cRem = (cStart + cTile <= C) ? cTile : (C - cStart);

        int32_t ohStart = 0;
        int32_t ohEnd = static_cast<int32_t>(UbLoadV(&tu->HOut));
        if (hSplits > 1) {
            const int32_t baseR = ohEnd / hSplits;
            const int32_t remR = ohEnd % hSplits;
            ohStart = (hSplitIdx < remR)
                ? (hSplitIdx * (baseR + 1))
                : (remR * (baseR + 1) + (hSplitIdx - remR) * baseR);
            ohEnd = ohStart + ((hSplitIdx < remR) ? (baseR + 1) : baseR);
        }
        const int32_t hOutTile = static_cast<int32_t>(UbLoadV(&tu->hOutTile));
        const int32_t curHOut = (ohStart + hOutTile <= ohEnd) ? hOutTile : (ohEnd - ohStart);
        const int32_t pad = static_cast<int32_t>(UbLoadV(&tu->pad));
        const int32_t dilation = static_cast<int32_t>(UbLoadV(&tu->dilation));
        const int32_t H = static_cast<int32_t>(UbLoadV(&tu->H));
        const int32_t W = static_cast<int32_t>(UbLoadV(&tu->W));
        int32_t ihMin = ohStart * stride - pad;
        int32_t ihMax = (ohStart + curHOut - 1) * stride + (static_cast<int32_t>(UbLoadV(&tu->kH)) - 1) * dilation - pad + 1;
        if (ihMin < 0) ihMin = 0;
        if (ihMax > H) ihMax = H;
        if (ihMin < ihMax) {
            const event_t nextEv = (nextSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
            const uint32_t nextXBlk = static_cast<uint32_t>(UbLoadV(&tu->blkXRaw))
                + nextSlot * static_cast<uint32_t>(UbLoadV(&tu->blkXSlot));
            const int64_t ncBaseIn = (static_cast<int64_t>(n) * C + cStart) * (static_cast<int64_t>(H) * W);
            wait_flag(PIPE_V, PIPE_MTE2, nextEv);
            IssueCopyInXFullWidth(UbBlk<T>(nextXBlk),
                                  reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(UbS64V()[S64_X])),
                                  ncBaseIn, H, W, cRem, ihMin, ihMax - ihMin, true);
            set_flag(PIPE_MTE2, PIPE_V, nextEv);
        }
    }

    // ==================== 0C. Direct SINGLE-TILE Ultra-Lean Engine (DIR1 42..45: 0-InitSocState + compact L1I!) ====================
    __aicore__ static inline void RunDirectSingle(
        GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
        const __gm__ DepthwiseConv2DTilingData* t, [[maybe_unused]] TPipe* pipeIn = nullptr)
    {
        InitSprs();
        __ubuf__ DepthwiseConv2DTilingData* tu = UbPtr<DepthwiseConv2DTilingData>(UB_TILING_OFF);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(tu),
                        reinterpret_cast<__gm__ void*>(const_cast<__gm__ DepthwiseConv2DTilingData*>(t)),
                        0, 1U, 2U, 0U, 0U);
        InitIotaScalar();
        set_flag(PIPE_S, PIPE_V, EVENT_ID3);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

        const uint32_t tid = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t hSplits = static_cast<uint32_t>(tu->hSplits);
        const uint32_t N = static_cast<uint32_t>(tu->N);
        uint32_t hSplitIdx = 0U;
        uint32_t ncg = tid;
        if (hSplits > 1U) {
            ncg = tid / hSplits;
            hSplitIdx = tid - ncg * hSplits;
        }
        uint32_t n = 0U;
        uint32_t cg = ncg;
        if (N > 1U) {
            cg = ncg / N;
            n = ncg - cg * N;
        }
        const int32_t C = static_cast<int32_t>(tu->C);
        const int32_t cTile = static_cast<int32_t>(tu->cTile);
        const int32_t cStart = static_cast<int32_t>(cg) * cTile;
        const int32_t cRem = (cStart + cTile <= C) ? cTile : (C - cStart);

        const int32_t HOut = static_cast<int32_t>(tu->HOut);
        int32_t oh0 = 0;
        int32_t curHOut = HOut;
        if (hSplits > 1U) {
            const uint32_t hOutU = static_cast<uint32_t>(HOut);
            const uint32_t baseR = hOutU / hSplits;
            const uint32_t remR = hOutU - baseR * hSplits;
            oh0 = static_cast<int32_t>((hSplitIdx < remR)
                ? (hSplitIdx * (baseR + 1U))
                : (remR * (baseR + 1U) + (hSplitIdx - remR) * baseR));
            curHOut = static_cast<int32_t>((hSplitIdx < remR) ? (baseR + 1U) : baseR);
        }

        const int32_t H = static_cast<int32_t>(tu->H);
        const int32_t W = static_cast<int32_t>(tu->W);
        const int32_t WOut = static_cast<int32_t>(tu->WOut);
        const int32_t stride = static_cast<int32_t>(tu->stride);
        const int32_t pad = static_cast<int32_t>(tu->pad);
        const int32_t dilation = static_cast<int32_t>(tu->dilation);
        const int32_t kH = static_cast<int32_t>(tu->kH);
        const int32_t kW = static_cast<int32_t>(tu->kW);
        const int32_t K = kH * kW;

        int32_t ihMin = oh0 * stride - pad;
        int32_t ihMax = (oh0 + curHOut - 1) * stride + (kH - 1) * dilation - pad + 1;
        if (ihMin < 0) ihMin = 0;
        if (ihMax > H) ihMax = H;
        const int32_t curHIn = (ihMin < ihMax) ? (ihMax - ihMin) : 0;
        const int64_t ncIdx = static_cast<int64_t>(n) * C + cStart;

        GmToUbPad(UbBlk<T>(UB_DATA_OFF >> 5),
                  reinterpret_cast<__gm__ T*>(w) + static_cast<int64_t>(cStart) * K,
                  static_cast<uint16_t>(cRem),
                  static_cast<uint32_t>(K * sizeof(T)), 0U, 0U);
        if constexpr (HAS_BIAS) {
            LoadBias(UbBlk<float>(tu->blkBias), b, cStart, cRem);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        if (curHIn > 0) {
            (void)IssueCopyInXFullWidth(UbBlk<T>(tu->blkXRaw), reinterpret_cast<__gm__ T*>(x),
                                        ncIdx * (static_cast<int64_t>(H) * W), H, W, cRem, ihMin, curHIn, false);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }

        const int32_t kAlign = AlignUp32(K);
        const int32_t pInAlign = (curHIn > 0) ? AlignUp32(curHIn * W) : 0;
        const int32_t pOutAlign = AlignUp32(curHOut * WOut);
        const int32_t accElems = pOutAlign * cTile;

        wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
        InitIotaVec();
        BuildVa3StageCompact(tu->blkWTrans, tu->blkXTrans, tu->blkXRaw, tu->blkYRaw, tu->blkYTrans,
                             cTile, kAlign, pInAlign, pOutAlign, cTile, 0, 0, 0, curHIn > 0);

        if (!(HAS_BIAS && K <= MAX_FUSED_BIAS_K)) {
            set_mask_count();
            set_vector_mask(0ULL, static_cast<uint64_t>(accElems));
            vector_dup(UbBlk<float>(tu->blkAcc), 0.0f, 1, 1, 1, 8, 0);
        }

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        RunChToPxCompact(UB_VAW_OFF, cTile, kAlign, cTile);
        pipe_barrier(PIPE_V);
        if constexpr (HAS_BIAS) {
            ReplicateBias64(UbBlk<float>(tu->blkBias), cTile);
            if (K <= MAX_FUSED_BIAS_K) {
                InitAccWithBias64(UbBlk<float>(tu->blkAcc), UbBlk<float>(tu->blkBias), accElems);
            }
        }

        if (curHIn > 0) {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            RunChToPxCompact(UB_VAX0_OFF, cTile, pInAlign, cTile);
            pipe_barrier(PIPE_V);

            const uint64_t mainMaskLo = (cTile == 64) ? ~0ULL : ((1ULL << static_cast<uint32_t>(cTile)) - 1ULL);
            set_mask_norm();
            set_vector_mask(0ULL, mainMaskLo);

            __ubuf__ float* acc = UbBlk<float>(tu->blkAcc);
            __ubuf__ T* xTrans = UbBlk<T>(tu->blkXTrans);
            __ubuf__ T* wTrans = UbBlk<T>(tu->blkWTrans);
            const uint8_t cBlksF32 = static_cast<uint8_t>((cTile * 4U) >> 5);
            const uint32_t src0StepBlks = static_cast<uint32_t>(stride) * static_cast<uint32_t>((cTile * sizeof(T)) >> 5);

            #pragma clang loop unroll(disable)
            for (int32_t kh = 0; kh < kH; ++kh) {
                const int32_t khOff = kh * dilation - pad;
                const int32_t rBeg = CeilDivStride(ihMin - oh0 * stride - khOff, stride);
                int32_t rEnd = FloorDivStridePlus1((ihMax - 1) - oh0 * stride - khOff, stride);
                if (rEnd > curHOut) rEnd = curHOut;
                if (rBeg >= rEnd) continue;
                #pragma clang loop unroll(disable)
                for (int32_t kw = 0; kw < kW; ++kw) {
                    const int32_t kwOff = kw * dilation - pad;
                    const int32_t cBeg = CeilDivStride(-kwOff, stride);
                    int32_t cEnd = FloorDivStridePlus1((W - 1) - kwOff, stride);
                    if (cEnd > WOut) cEnd = WOut;
                    const int32_t validW = cEnd - cBeg;
                    if (validW <= 0) continue;
                    __ubuf__ T* wVec = wTrans + (kh * kW + kw) * cTile;
                    const int32_t iwRelBase = cBeg * stride + kwOff;
                    #pragma clang loop unroll(disable)
                    for (int32_t r = rBeg; r < rEnd; ++r) {
                        const int32_t ihRel = (oh0 + r) * stride + khOff - ihMin;
                        AccumulateSpanDirect(acc, xTrans, wVec,
                                             r * WOut + cBeg, ihRel * W + iwRelBase,
                                             validW, cTile, stride, cBlksF32, src0StepBlks);
                    }
                    pipe_barrier(PIPE_V);
                }
            }
        } else {
            pipe_barrier(PIPE_V);
        }

        if constexpr (HAS_BIAS) {
            if (K > MAX_FUSED_BIAS_K) {
                AddBias64(UbBlk<float>(tu->blkAcc), UbBlk<float>(tu->blkBias), accElems);
            }
        }

        if constexpr (sizeof(T) == 2) {
            set_mask_count();
            set_vector_mask(0ULL, static_cast<uint64_t>(accElems));
            vconv_f322f16r(UbBlk<T>(tu->blkYTrans), UbBlk<float>(tu->blkAcc), 1, 1, 1, 4, 8);
            pipe_barrier(PIPE_V);
        }
        RunPxToChCompact(UB_VAY0_OFF, cTile, pOutAlign);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        IssueCopyOutYFullWidth(reinterpret_cast<__gm__ T*>(y), UbBlk<T>(tu->blkYRaw),
                               ncIdx * (static_cast<int64_t>(HOut) * WOut), HOut, WOut, cRem, oh0, curHOut, false);
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
    }

    // ==================== 0D. Dedicated Zero-Transpose 1x1 s=1 p=0 Batch Leaf (K1 46..49) ====================
    __aicore__ static inline void RunK1Batch(
        GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
        const __gm__ DepthwiseConv2DTilingData* t, [[maybe_unused]] TPipe* pipeIn = nullptr)
    {
        InitSprs();
        __ubuf__ DepthwiseConv2DTilingData* tu = UbPtr<DepthwiseConv2DTilingData>(UB_TILING_OFF);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(tu),
                        reinterpret_cast<__gm__ void*>(const_cast<__gm__ DepthwiseConv2DTilingData*>(t)),
                        0, 1U, 2U, 0U, 0U);
        __ubuf__ volatile uint64_t* sv64 = UbS64V();
        __ubuf__ volatile int32_t* sv32 = UbS32V();
        sv64[S64_X] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(x));
        sv64[S64_W] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(w));
        sv64[S64_B] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(b));
        sv64[S64_Y] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(y));
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

        const int64_t blkIdx = static_cast<int64_t>(GetBlockIdx());
        const int64_t formerCores = static_cast<int64_t>(UbLoadV(&tu->formerCores));
        const int64_t tasksPerCore = static_cast<int64_t>(UbLoadV(&tu->tasksPerCore));
        const int64_t taskStart = (blkIdx < formerCores)
            ? (blkIdx * (tasksPerCore + 1))
            : (formerCores * (tasksPerCore + 1) + (blkIdx - formerCores) * tasksPerCore);
        const int64_t taskCount = (blkIdx < formerCores) ? (tasksPerCore + 1) : tasksPerCore;
        if (taskCount <= 0) {
            return;
        }
        sv64[S64_TASK_START] = static_cast<uint64_t>(taskStart);
        sv64[S64_TASK_COUNT] = static_cast<uint64_t>(taskCount);

        const uint32_t bufNum = static_cast<uint32_t>(UbLoadV(&tu->bufNum));
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        if (bufNum > 1U) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        }

        sv32[S32_CACHED_CG] = -1;
        sv32[S32_SLOT] = 0;

        for (int64_t ti = 0; ti < static_cast<int64_t>(sv64[S64_TASK_COUNT]); ++ti) {
            sv64[S64_TI] = static_cast<uint64_t>(ti);
            const int64_t taskId = static_cast<int64_t>(sv64[S64_TASK_START]) + ti;
            const int32_t hSplits = static_cast<int32_t>(UbLoadV(&tu->hSplits));
            const int32_t N = static_cast<int32_t>(UbLoadV(&tu->N));
            const int32_t hSplitIdx = (hSplits == 1) ? 0 : static_cast<int32_t>(taskId % hSplits);
            const int64_t ncg = (hSplits == 1) ? taskId : (taskId / hSplits);
            const int32_t n = (N == 1) ? 0 : static_cast<int32_t>(ncg % N);
            const int32_t cg = (N == 1) ? static_cast<int32_t>(ncg) : static_cast<int32_t>(ncg / N);

            const int32_t C = static_cast<int32_t>(UbLoadV(&tu->C));
            const int32_t cTile = static_cast<int32_t>(UbLoadV(&tu->cTile));
            const int32_t cStart = cg * cTile;
            const int32_t cRem = (cStart + cTile <= C) ? cTile : (C - cStart);
            sv32[S32_CREM] = cRem;

            int32_t ohStart = 0;
            int32_t ohEnd = static_cast<int32_t>(UbLoadV(&tu->H));
            if (hSplits > 1) {
                const int32_t baseR = ohEnd / hSplits;
                const int32_t remR = ohEnd % hSplits;
                ohStart = (hSplitIdx < remR)
                    ? (hSplitIdx * (baseR + 1))
                    : (remR * (baseR + 1) + (hSplitIdx - remR) * baseR);
                ohEnd = ohStart + ((hSplitIdx < remR) ? (baseR + 1) : baseR);
            }
            sv32[S32_OH_END] = ohEnd;
            const int64_t planeElems = static_cast<int64_t>(UbLoadV(&tu->H)) * static_cast<int64_t>(UbLoadV(&tu->W));
            sv64[S64_NC_BASE_IN] = static_cast<uint64_t>((static_cast<int64_t>(n) * C + cStart) * planeElems);

            const bool needWB = (cg != sv32[S32_CACHED_CG]);
            sv32[S32_NEED_WB] = needWB ? 1 : 0;
            if (needWB) {
                if (sv32[S32_CACHED_CG] >= 0) {
                    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
                    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID2);
                }
                __gm__ T* wPtr = reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(sv64[S64_W])) + cStart;
                if (((cStart & (ELEMS_PER_BLK - 1)) == 0) && ((cRem & (ELEMS_PER_BLK - 1)) == 0)) {
                    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(UbBlk<T>(UB_DATA_OFF >> 5)),
                                    reinterpret_cast<__gm__ void*>(wPtr),
                                    0, 1U, static_cast<uint16_t>(cRem >> BLK_SHIFT), 0U, 0U);
                } else {
                    GmToUbPad(UbBlk<T>(UB_DATA_OFF >> 5), wPtr, 1U, static_cast<uint32_t>(cRem * sizeof(T)), 0U, 0U);
                }
                if constexpr (HAS_BIAS) {
                    LoadBias(UbBlk<float>(UbLoadV(&tu->blkBias)),
                             reinterpret_cast<GM_ADDR>(static_cast<uintptr_t>(sv64[S64_B])), cStart, cRem);
                }
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
                sv32[S32_CACHED_CG] = cg;
            }

            for (int32_t oh0 = ohStart; oh0 < sv32[S32_OH_END]; oh0 += static_cast<int32_t>(UbLoadV(&tu->hOutTile))) {
                sv32[S32_OH0] = oh0;
                const int32_t hOutTile = static_cast<int32_t>(UbLoadV(&tu->hOutTile));
                const int32_t curHOut = (oh0 + hOutTile <= sv32[S32_OH_END]) ? hOutTile : (sv32[S32_OH_END] - oh0);
                sv32[S32_CUR_HOUT] = curHOut;
                const uint32_t slot = static_cast<uint32_t>(sv32[S32_SLOT]);
                const event_t ev = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
                const uint32_t xRawBlk = static_cast<uint32_t>(UbLoadV(&tu->blkXRaw)) + slot * static_cast<uint32_t>(UbLoadV(&tu->blkXSlot));
                const uint32_t yRawBlk = static_cast<uint32_t>(UbLoadV(&tu->blkYRaw)) + slot * static_cast<uint32_t>(UbLoadV(&tu->blkYSlot));
                const int32_t H = static_cast<int32_t>(UbLoadV(&tu->H));
                const int32_t W = static_cast<int32_t>(UbLoadV(&tu->W));
                const int32_t curCRem = sv32[S32_CREM];
                const int64_t ncBase = static_cast<int64_t>(sv64[S64_NC_BASE_IN]);

                wait_flag(PIPE_V, PIPE_MTE2, ev);
                IssueCopyInXFullWidth(UbBlk<T>(xRawBlk),
                                      reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(sv64[S64_X])),
                                      ncBase, H, W, curCRem, oh0, curHOut, false);
                set_flag(PIPE_MTE2, PIPE_V, ev);

                __ubuf__ float* wF32 = (sizeof(T) == 2)
                    ? UbBlk<float>(UbLoadV(&tu->blkWTrans))
                    : UbBlk<float>(UB_DATA_OFF >> 5);
                if (sv32[S32_NEED_WB] != 0) {
                    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
                    if constexpr (sizeof(T) == 2) {
                        set_mask_count();
                        set_vector_mask(0ULL, static_cast<uint64_t>(curCRem));
                        vconv_f162f32(wF32, UbBlk<half>(UB_DATA_OFF >> 5), 1, 1, 1, 8, 4);
                    }
                    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
                    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
                    sv32[S32_NEED_WB] = 0;
                }

                const int32_t sliceElems = curHOut * W;
                const int32_t pAlign = AlignUp32(sliceElems);
                __ubuf__ float* bLocal = UbBlk<float>(UbLoadV(&tu->blkBias));

                wait_flag(PIPE_MTE2, PIPE_V, ev);
                wait_flag(PIPE_MTE3, PIPE_V, ev);
                if constexpr (sizeof(T) == 2) {
                    __ubuf__ float* acc = UbBlk<float>(UbLoadV(&tu->blkAcc));
                    set_mask_count();
                    set_vector_mask(0ULL, static_cast<uint64_t>(curCRem * pAlign));
                    vconv_f162f32(acc, UbBlk<half>(xRawBlk), 1, 1, 1, 8, 4);
                    set_flag(PIPE_V, PIPE_MTE2, ev);
                    pipe_barrier(PIPE_V);
                    set_vector_mask(0ULL, static_cast<uint64_t>(sliceElems));
                    #pragma clang loop unroll(disable)
                    for (int32_t c = 0; c < curCRem; ++c) {
                        __ubuf__ float* row = acc + c * pAlign;
                        vmuls(row, row, static_cast<float>(wF32[c]), 1, 1, 1, 8, 8);
                    }
                    if constexpr (HAS_BIAS) {
                        pipe_barrier(PIPE_V);
                        #pragma clang loop unroll(disable)
                        for (int32_t c = 0; c < curCRem; ++c) {
                            __ubuf__ float* row = acc + c * pAlign;
                            vadds(row, row, static_cast<float>(bLocal[c]), 1, 1, 1, 8, 8);
                        }
                    }
                    pipe_barrier(PIPE_V);
                    set_vector_mask(0ULL, static_cast<uint64_t>(curCRem * pAlign));
                    vconv_f322f16r(UbBlk<half>(yRawBlk), acc, 1, 1, 1, 4, 8);
                } else {
                    __ubuf__ float* xRaw = UbBlk<float>(xRawBlk);
                    __ubuf__ float* yRaw = UbBlk<float>(yRawBlk);
                    set_mask_count();
                    set_vector_mask(0ULL, static_cast<uint64_t>(sliceElems));
                    #pragma clang loop unroll(disable)
                    for (int32_t c = 0; c < curCRem; ++c) {
                        vmuls(yRaw + c * pAlign, xRaw + c * pAlign, static_cast<float>(wF32[c]), 1, 1, 1, 8, 8);
                    }
                    set_flag(PIPE_V, PIPE_MTE2, ev);
                    if constexpr (HAS_BIAS) {
                        pipe_barrier(PIPE_V);
                        #pragma clang loop unroll(disable)
                        for (int32_t c = 0; c < curCRem; ++c) {
                            __ubuf__ float* row = yRaw + c * pAlign;
                            vadds(row, row, static_cast<float>(bLocal[c]), 1, 1, 1, 8, 8);
                        }
                    }
                }
                set_flag(PIPE_V, PIPE_MTE3, ev);
                wait_flag(PIPE_V, PIPE_MTE3, ev);
                IssueCopyOutYFullWidth(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(sv64[S64_Y])),
                                       UbBlk<T>(yRawBlk),
                                       static_cast<int64_t>(sv64[S64_NC_BASE_IN]),
                                       static_cast<int32_t>(UbLoadV(&tu->H)), static_cast<int32_t>(UbLoadV(&tu->W)),
                                       sv32[S32_CREM], sv32[S32_OH0], sv32[S32_CUR_HOUT], false);
                set_flag(PIPE_MTE3, PIPE_V, ev);
                if (UbLoadV(&tu->bufNum) > 1U) {
                    sv32[S32_SLOT] = static_cast<int32_t>(slot ^ 1U);
                }
                oh0 = sv32[S32_OH0];
            }
            ti = static_cast<int64_t>(sv64[S64_TI]);
        }

        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        if (UbLoadV(&tu->bufNum) > 1U) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        }
    }

    // ==================== 1. GuardS1 Multi-Tile Zero-Spill Engine (GRD 24..27) ====================
    __aicore__ static inline void RunGuard(
        GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
        const __gm__ DepthwiseConv2DTilingData* t, [[maybe_unused]] TPipe* pipeIn = nullptr)
    {
        InitSprs();
        __ubuf__ DepthwiseConv2DTilingData* tu = UbPtr<DepthwiseConv2DTilingData>(UB_TILING_OFF);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(tu),
                        reinterpret_cast<__gm__ void*>(const_cast<__gm__ DepthwiseConv2DTilingData*>(t)),
                        0, 1U, 2U, 0U, 0U);
        __ubuf__ volatile uint64_t* sv64 = UbS64V();
        __ubuf__ volatile int32_t* sv32 = UbS32V();
        sv64[S64_X] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(x));
        sv64[S64_W] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(w));
        sv64[S64_B] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(b));
        sv64[S64_Y] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(y));
        InitIotaScalar();
        set_flag(PIPE_S, PIPE_V, EVENT_ID3);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

        const int64_t blkIdx = static_cast<int64_t>(GetBlockIdx());
        const int64_t formerCores = static_cast<int64_t>(UbLoadV(&tu->formerCores));
        const int64_t tasksPerCore = static_cast<int64_t>(UbLoadV(&tu->tasksPerCore));
        const int64_t taskStart = (blkIdx < formerCores)
            ? (blkIdx * (tasksPerCore + 1))
            : (formerCores * (tasksPerCore + 1) + (blkIdx - formerCores) * tasksPerCore);
        const int64_t taskCount = (blkIdx < formerCores) ? (tasksPerCore + 1) : tasksPerCore;
        if (taskCount <= 0) {
            wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
            return;
        }
        sv64[S64_TASK_START] = static_cast<uint64_t>(taskStart);
        sv64[S64_TASK_COUNT] = static_cast<uint64_t>(taskCount);

        wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
        InitIotaVec();

        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        if (UbLoadV(&tu->bufNum) > 1U) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        }

        sv32[S32_CACHED_CG] = -1;
        sv32[S32_VAW_BUILT] = 0;
        sv32[S32_PIN0] = -1;
        sv32[S32_PIN1] = -1;
        sv32[S32_POUT0] = -1;
        sv32[S32_POUT1] = -1;
        sv32[S32_SLOT] = 0;
        sv32[S32_XPREF] = 0;
        sv32[S32_WALT_OFF] = 0;

        for (int64_t ti = 0; ti < static_cast<int64_t>(sv64[S64_TASK_COUNT]); ++ti) {
            sv64[S64_TI] = static_cast<uint64_t>(ti);
            const int64_t taskId = static_cast<int64_t>(sv64[S64_TASK_START]) + ti;
            sv64[S64_TASK_ID] = static_cast<uint64_t>(taskId);

            const int32_t hSplits = static_cast<int32_t>(UbLoadV(&tu->hSplits));
            const int32_t N = static_cast<int32_t>(UbLoadV(&tu->N));
            const int32_t hSplitIdx = (hSplits == 1) ? 0 : static_cast<int32_t>(taskId % hSplits);
            const int64_t ncg = (hSplits == 1) ? taskId : (taskId / hSplits);
            const int32_t n = (N == 1) ? 0 : static_cast<int32_t>(ncg % N);
            const int32_t cg = (N == 1) ? static_cast<int32_t>(ncg) : static_cast<int32_t>(ncg / N);

            const int32_t C = static_cast<int32_t>(UbLoadV(&tu->C));
            const int32_t cTile = static_cast<int32_t>(UbLoadV(&tu->cTile));
            const int32_t cStart = cg * cTile;
            const int32_t cRem = (cStart + cTile <= C) ? cTile : (C - cStart);
            sv32[S32_CREM] = cRem;

            int32_t ohRangeStart = 0;
            int32_t ohRangeEnd = static_cast<int32_t>(UbLoadV(&tu->HOut));
            if (hSplits > 1) {
                const int32_t baseRows = ohRangeEnd / hSplits;
                const int32_t remRows = ohRangeEnd % hSplits;
                ohRangeStart = (hSplitIdx < remRows)
                    ? (hSplitIdx * (baseRows + 1))
                    : (remRows * (baseRows + 1) + (hSplitIdx - remRows) * baseRows);
                ohRangeEnd = ohRangeStart + ((hSplitIdx < remRows) ? (baseRows + 1) : baseRows);
            }
            sv32[S32_OH_END] = ohRangeEnd;

            const int64_t ncIdx = static_cast<int64_t>(n) * C + cStart;
            sv64[S64_NC_BASE_IN] = static_cast<uint64_t>(ncIdx * (static_cast<int64_t>(UbLoadV(&tu->H)) * static_cast<int64_t>(UbLoadV(&tu->W))));
            sv64[S64_NC_BASE_OUT] = static_cast<uint64_t>(ncIdx * (static_cast<int64_t>(UbLoadV(&tu->HOut)) * static_cast<int64_t>(UbLoadV(&tu->WOut))));

            const bool needWB = (cg != sv32[S32_CACHED_CG]);
            sv32[S32_NEED_WB] = needWB ? 1 : 0;
            if (needWB) {
                if (sv32[S32_CACHED_CG] >= 0) {
                    pipe_barrier(PIPE_V);
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
                    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
                }
                const int32_t K = static_cast<int32_t>(UbLoadV(&tu->kH)) * static_cast<int32_t>(UbLoadV(&tu->kW));
                IssueLoadWPad(reinterpret_cast<GM_ADDR>(static_cast<uintptr_t>(sv64[S64_W])), cStart, cRem, K);
                if constexpr (HAS_BIAS) {
                    LoadBias(UbBlk<float>(UbLoadV(&tu->blkBias)),
                             reinterpret_cast<GM_ADDR>(static_cast<uintptr_t>(sv64[S64_B])), cStart, cRem);
                }
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
                sv32[S32_CACHED_CG] = cg;
            }

            for (int32_t oh0 = ohRangeStart; oh0 < sv32[S32_OH_END]; oh0 += static_cast<int32_t>(UbLoadV(&tu->hOutTile))) {
                sv32[S32_OH0] = oh0;
                const int32_t hOutTile = static_cast<int32_t>(UbLoadV(&tu->hOutTile));
                const int32_t curHOut = (oh0 + hOutTile <= sv32[S32_OH_END]) ? hOutTile : (sv32[S32_OH_END] - oh0);
                sv32[S32_CUR_HOUT] = curHOut;

                const int32_t pad = static_cast<int32_t>(UbLoadV(&tu->pad));
                const int32_t dilation = static_cast<int32_t>(UbLoadV(&tu->dilation));
                const int32_t H = static_cast<int32_t>(UbLoadV(&tu->H));
                int32_t ihMin = oh0 - pad;
                int32_t ihMax = (oh0 + curHOut - 1) + (static_cast<int32_t>(UbLoadV(&tu->kH)) - 1) * dilation - pad + 1;
                if (ihMin < 0) ihMin = 0;
                if (ihMax > H) ihMax = H;
                const int32_t curHIn = (ihMin < ihMax) ? (ihMax - ihMin) : 0;
                sv32[S32_IH_MIN] = ihMin;
                sv32[S32_IH_MAX] = ihMax;
                sv32[S32_CUR_HIN] = curHIn;

                const uint32_t slot = static_cast<uint32_t>(sv32[S32_SLOT]);
                const event_t ev = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
                const uint32_t xRawBlk = static_cast<uint32_t>(UbLoadV(&tu->blkXRaw)) + slot * static_cast<uint32_t>(UbLoadV(&tu->blkXSlot));
                if (sv32[S32_XPREF] == 0 && curHIn > 0) {
                    wait_flag(PIPE_V, PIPE_MTE2, ev);
                    IssueCopyInXFullWidth(UbBlk<T>(xRawBlk),
                                          reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(sv64[S64_X])),
                                          static_cast<int64_t>(sv64[S64_NC_BASE_IN]),
                                          H, static_cast<int32_t>(UbLoadV(&tu->W)),
                                          sv32[S32_CREM], ihMin, curHIn, true);
                    set_flag(PIPE_MTE2, PIPE_V, ev);
                }
                sv32[S32_XPREF] = 0;

                const int32_t W = static_cast<int32_t>(UbLoadV(&tu->W));
                const int32_t WOut = static_cast<int32_t>(UbLoadV(&tu->WOut));
                const int32_t pInAlign = (curHIn > 0) ? AlignUp32(curHIn * W) : 0;
                const int32_t pOutAlign = AlignUp32(curHOut * WOut);
                sv32[S32_PIN_ALIGN] = pInAlign;
                sv32[S32_POUT_ALIGN] = pOutAlign;

                if (sv32[S32_NEED_WB] != 0) {
                    const int32_t ct = static_cast<int32_t>(UbLoadV(&tu->cTile));
                    const int32_t K = static_cast<int32_t>(UbLoadV(&tu->kH)) * static_cast<int32_t>(UbLoadV(&tu->kW));
                    const int32_t kAlign = AlignUp32(K);
                    if (sv32[S32_VAW_BUILT] == 0) {
                        BuildVaChToPxVec(UB_VAW_OFF, UbLoadV(&tu->blkWTrans), UB_DATA_OFF >> 5, ct, kAlign, W_GUARD_COLS, CalcWPadBlk(K));
                        sv32[S32_VAW_BUILT] = 1;
                    }
                    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
                    RunChToPx(UB_VAW_OFF, ct, kAlign, W_GUARD_COLS);
                    pipe_barrier(PIPE_V);
                    ReplicateWeight64(UbBlk<T>(UbLoadV(&tu->blkWTrans)), ct, K);
                    {
                        const uint32_t wEndBlk = HAS_BIAS
                            ? static_cast<uint32_t>(UbLoadV(&tu->blkBias))
                            : static_cast<uint32_t>(UbLoadV(&tu->blkXRaw));
                        const uint32_t wAvailBytes = (wEndBlk - static_cast<uint32_t>(UbLoadV(&tu->blkWTrans))) << 5;
                        sv32[S32_WALT_OFF] = BuildWeightPhases(UbBlk<T>(UbLoadV(&tu->blkWTrans)), K, kAlign, wAvailBytes);
                    }
                    if constexpr (HAS_BIAS) {
                        ReplicateBias64(UbBlk<float>(UbLoadV(&tu->blkBias)), ct);
                    }
                    sv32[S32_NEED_WB] = 0;
                }

                {
                    const int32_t ct = static_cast<int32_t>(UbLoadV(&tu->cTile));
                    const uint32_t vaXOff = (slot == 0U) ? UB_VAX0_OFF : UB_VAX1_OFF;
                    const uint32_t vaYOff = (slot == 0U) ? UB_VAY0_OFF : UB_VAY1_OFF;
                    const int32_t curPIn = (slot == 0U) ? sv32[S32_PIN0] : sv32[S32_PIN1];
                    const int32_t curPOut = (slot == 0U) ? sv32[S32_POUT0] : sv32[S32_POUT1];
                    if (curHIn > 0) {
                        const int32_t inPad = CalcPadBlk(static_cast<int64_t>(sv64[S64_NC_BASE_IN]), H, W, sv32[S32_CREM], ihMin, curHIn);
                        const int32_t keyIn = (pInAlign << 1) | inPad;
                        if (keyIn != curPIn) {
                            BuildVaChToPxVec(vaXOff, UbLoadV(&tu->blkXTrans), xRawBlk, ct, pInAlign, ct, inPad);
                            if (slot == 0U) sv32[S32_PIN0] = keyIn; else sv32[S32_PIN1] = keyIn;
                        }
                    }
                    const int32_t outPad = CalcPadBlk(static_cast<int64_t>(sv64[S64_NC_BASE_OUT]), static_cast<int32_t>(UbLoadV(&tu->HOut)), WOut, sv32[S32_CREM], oh0, curHOut);
                    const int32_t keyOut = (pOutAlign << 1) | outPad;
                    if (keyOut != curPOut) {
                        const uint32_t yRawBlk = static_cast<uint32_t>(UbLoadV(&tu->blkYRaw))
                            + slot * static_cast<uint32_t>(UbLoadV(&tu->blkYSlot));
                        BuildVaPxToChVec(vaYOff, yRawBlk, UbLoadV(&tu->blkYTrans), ct, pOutAlign, outPad);
                        if (slot == 0U) sv32[S32_POUT0] = keyOut; else sv32[S32_POUT1] = keyOut;
                    }
                }

                {
                    const int32_t ct = static_cast<int32_t>(UbLoadV(&tu->cTile));
                    const int32_t S = static_cast<int32_t>(UbLoadV(&tu->guardStride));
                    const int32_t gCols = static_cast<int32_t>(UbLoadV(&tu->guardCols));
                    const int32_t gTail = static_cast<int32_t>(UbLoadV(&tu->guardTail));
                    const int32_t padV = static_cast<int32_t>(UbLoadV(&tu->pad));
                    const int32_t K = static_cast<int32_t>(UbLoadV(&tu->kH)) * static_cast<int32_t>(UbLoadV(&tu->kW));
                    const int32_t accElems = sv32[S32_CUR_HOUT] * S * ct;
                    sv32[S32_ACC_ELEMS] = accElems;
                    const bool zeroPadBypass = (padV == 0) && (gCols == 0) && (gTail == 0) && (S == W);
                    const bool aliasedAcc = (UbLoadV(&tu->blkAcc) == UbLoadV(&tu->blkXTrans));

                    if (!aliasedAcc) {
                        if constexpr (sizeof(T) == 4) {
                            pipe_barrier(PIPE_V);
                        }
                        if (HAS_BIAS && K <= MAX_FUSED_BIAS_K) {
                            InitAccWithBias64(UbBlk<float>(UbLoadV(&tu->blkAcc)), UbBlk<float>(UbLoadV(&tu->blkBias)), accElems);
                        } else {
                            set_mask_count();
                            set_vector_mask(0ULL, static_cast<uint64_t>(accElems));
                            vector_dup(UbBlk<float>(UbLoadV(&tu->blkAcc)), 0.0f, 1, 1, 1, 8, 0);
                        }
                    }
                    if (sv32[S32_CUR_HIN] > 0 && !zeroPadBypass) {
                        set_mask_count();
                        const uint32_t xPadElems = static_cast<uint32_t>((gCols + sv32[S32_CUR_HIN] * S + gTail) * ct);
                        set_vector_mask(0ULL, static_cast<uint64_t>(xPadElems));
                        vector_dup(UbBlk<T>(UbLoadV(&tu->blkXPad)), static_cast<T>(0), 1, 1, 1, 8, 0);
                    }
                }

                if (sv32[S32_CUR_HIN] > 0) {
                    const uint32_t curSlot = static_cast<uint32_t>(sv32[S32_SLOT]);
                    const event_t curEv = (curSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
                    const uint32_t vaXOff = (curSlot == 0U) ? UB_VAX0_OFF : UB_VAX1_OFF;
                    const int32_t ct = static_cast<int32_t>(UbLoadV(&tu->cTile));

                    wait_flag(PIPE_MTE2, PIPE_V, curEv);
                    RunChToPx(vaXOff, ct, sv32[S32_PIN_ALIGN], ct);
                    set_flag(PIPE_V, PIPE_MTE2, curEv);
                    pipe_barrier(PIPE_V);

                    if (UbLoadV(&tu->bufNum) > 1U) {
                        const int32_t nOh0 = sv32[S32_OH0] + static_cast<int32_t>(UbLoadV(&tu->hOutTile));
                        if (nOh0 < sv32[S32_OH_END]) {
                            const int32_t hT = static_cast<int32_t>(UbLoadV(&tu->hOutTile));
                            const int32_t nHOut = (nOh0 + hT <= sv32[S32_OH_END]) ? hT : (sv32[S32_OH_END] - nOh0);
                            const int32_t padV = static_cast<int32_t>(UbLoadV(&tu->pad));
                            const int32_t dilV = static_cast<int32_t>(UbLoadV(&tu->dilation));
                            const int32_t hV = static_cast<int32_t>(UbLoadV(&tu->H));
                            int32_t nIhMin = nOh0 - padV;
                            int32_t nIhMax = (nOh0 + nHOut - 1) + (static_cast<int32_t>(UbLoadV(&tu->kH)) - 1) * dilV - padV + 1;
                            if (nIhMin < 0) nIhMin = 0;
                            if (nIhMax > hV) nIhMax = hV;
                            if (nIhMin < nIhMax) {
                                const event_t nextEv = (curSlot == 0U) ? EVENT_ID1 : EVENT_ID0;
                                const uint32_t nextXBlk = static_cast<uint32_t>(UbLoadV(&tu->blkXRaw))
                                    + (curSlot ^ 1U) * static_cast<uint32_t>(UbLoadV(&tu->blkXSlot));
                                wait_flag(PIPE_V, PIPE_MTE2, nextEv);
                                IssueCopyInXFullWidth(UbBlk<T>(nextXBlk),
                                                      reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(sv64[S64_X])),
                                                      static_cast<int64_t>(sv64[S64_NC_BASE_IN]),
                                                      hV, static_cast<int32_t>(UbLoadV(&tu->W)),
                                                      sv32[S32_CREM], nIhMin, nIhMax - nIhMin, true);
                                set_flag(PIPE_MTE2, PIPE_V, nextEv);
                            }
                            sv32[S32_XPREF] = 1;
                        } else if (static_cast<int64_t>(sv64[S64_TI]) + 1 < static_cast<int64_t>(sv64[S64_TASK_COUNT])) {
                            PrefetchNextTaskX(tu, static_cast<int64_t>(sv64[S64_TASK_ID]) + 1, 1, curSlot ^ 1U);
                            sv32[S32_XPREF] = 1;
                        }
                    }

                    const int32_t S = static_cast<int32_t>(UbLoadV(&tu->guardStride));
                    const int32_t gCols = static_cast<int32_t>(UbLoadV(&tu->guardCols));
                    const int32_t gTail = static_cast<int32_t>(UbLoadV(&tu->guardTail));
                    const int32_t padV = static_cast<int32_t>(UbLoadV(&tu->pad));
                    const int32_t wV = static_cast<int32_t>(UbLoadV(&tu->W));
                    const bool zeroPadBypass = (padV == 0) && (gCols == 0) && (gTail == 0) && (S == wV);

                    __ubuf__ T* xSrc = UbBlk<T>(UbLoadV(&tu->blkXTrans));
                    if (!zeroPadBypass) {
                        const uint16_t cBlksT = static_cast<uint16_t>((ct * sizeof(T)) >> 5);
                        xSrc = UbBlk<T>(UbLoadV(&tu->blkXPad));
                        copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(xSrc + gCols * ct),
                                          reinterpret_cast<__ubuf__ void*>(UbBlk<T>(UbLoadV(&tu->blkXTrans))),
                                          0, static_cast<uint16_t>(sv32[S32_CUR_HIN]),
                                          static_cast<uint16_t>(wV * cBlksT),
                                          0U, static_cast<uint16_t>((S - wV) * cBlksT));
                        pipe_barrier(PIPE_V);
                    }

                    __ubuf__ float* acc = UbBlk<float>(UbLoadV(&tu->blkAcc));
                    const int32_t kHV = static_cast<int32_t>(UbLoadV(&tu->kH));
                    const int32_t kWV = static_cast<int32_t>(UbLoadV(&tu->kW));
                    if (UbLoadV(&tu->blkAcc) == UbLoadV(&tu->blkXTrans)) {
                        InitAccGuard(acc, UbBlk<float>(UbLoadV(&tu->blkBias)), sv32[S32_ACC_ELEMS], kHV * kWV);
                        pipe_barrier(PIPE_V);
                    }

                    set_mask_norm();
                    set_vector_mask(0ULL, ~0ULL);
                    constexpr uint32_t srcRep64 = (sizeof(T) == 2) ? 4U : 8U;
                    {
                        const int32_t kHV2 = static_cast<int32_t>(UbLoadV(&tu->kH));
                        #pragma clang loop unroll(disable)
                        for (int32_t kh = 0; kh < kHV2; ++kh) {
                            const int32_t dilV = static_cast<int32_t>(UbLoadV(&tu->dilation));
                            const int32_t padV2 = static_cast<int32_t>(UbLoadV(&tu->pad));
                            const int32_t oh0V = sv32[S32_OH0];
                            const int32_t ihMinV = sv32[S32_IH_MIN];
                            const int32_t khOff = kh * dilV - padV2;
                            const int32_t rBeg = (ihMinV > oh0V + khOff) ? (ihMinV - oh0V - khOff) : 0;
                            int32_t rEnd = sv32[S32_IH_MAX] - oh0V - khOff;
                            const int32_t curHO = sv32[S32_CUR_HOUT];
                            if (rEnd > curHO) rEnd = curHO;
                            if (rBeg >= rEnd) {
                                continue;
                            }
                            const int32_t ctL = static_cast<int32_t>(UbLoadV(&tu->cTile));
                            const int32_t sL = static_cast<int32_t>(UbLoadV(&tu->guardStride));
                            const int32_t pxShift = (ctL == 64) ? 0 : ((ctL == 32) ? 1 : 2);
                            const int32_t fullReps = ((rEnd - rBeg) * sL) >> pxShift;
                            const int32_t srcRowBase = static_cast<int32_t>(UbLoadV(&tu->guardCols))
                                + ((oh0V + rBeg) + khOff - ihMinV) * sL - padV2;
                            const int32_t kWV2 = static_cast<int32_t>(UbLoadV(&tu->kW));
                            AccumulateRowSplit16<1U, srcRep64, true>(
                                UbBlk<float>(UbLoadV(&tu->blkAcc)) + rBeg * sL * ctL,
                                xSrc + srcRowBase * ctL,
                                UbBlk<T>(UbLoadV(&tu->blkWTrans)) + kh * kWV2 * W_GUARD_COLS,
                                kWV2, dilV * ctL, fullReps, sv32[S32_WALT_OFF]);
                        }
                    }
                } else {
                    if (UbLoadV(&tu->blkAcc) == UbLoadV(&tu->blkXTrans)) {
                        const int32_t K = static_cast<int32_t>(UbLoadV(&tu->kH)) * static_cast<int32_t>(UbLoadV(&tu->kW));
                        InitAccGuard(UbBlk<float>(UbLoadV(&tu->blkAcc)), UbBlk<float>(UbLoadV(&tu->blkBias)), sv32[S32_ACC_ELEMS], K);
                    }
                    pipe_barrier(PIPE_V);
                }

                if constexpr (HAS_BIAS) {
                    const int32_t K = static_cast<int32_t>(UbLoadV(&tu->kH)) * static_cast<int32_t>(UbLoadV(&tu->kW));
                    if (K > MAX_FUSED_BIAS_K) {
                        AddBias64(UbBlk<float>(UbLoadV(&tu->blkAcc)), UbBlk<float>(UbLoadV(&tu->blkBias)), sv32[S32_ACC_ELEMS]);
                    }
                }

                {
                    const uint32_t curSlot = static_cast<uint32_t>(sv32[S32_SLOT]);
                    const event_t curEv = (curSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
                    const uint32_t vaYOff = (curSlot == 0U) ? UB_VAY0_OFF : UB_VAY1_OFF;
                    const uint32_t yRawBlk = static_cast<uint32_t>(UbLoadV(&tu->blkYRaw))
                        + curSlot * static_cast<uint32_t>(UbLoadV(&tu->blkYSlot));
                    const int32_t ct = static_cast<int32_t>(UbLoadV(&tu->cTile));
                    const int32_t S = static_cast<int32_t>(UbLoadV(&tu->guardStride));
                    const int32_t WOutL = static_cast<int32_t>(UbLoadV(&tu->WOut));
                    const uint16_t cBlksT = static_cast<uint16_t>((ct * sizeof(T)) >> 5);
                    const int32_t curHO = sv32[S32_CUR_HOUT];

                    wait_flag(PIPE_MTE3, PIPE_V, curEv);
                    if constexpr (sizeof(T) == 2) {
                        set_mask_count();
                        set_vector_mask(0ULL, static_cast<uint64_t>(sv32[S32_ACC_ELEMS]));
                        vconv_f322f16r(UbBlk<T>(UbLoadV(&tu->blkXPad)), UbBlk<float>(UbLoadV(&tu->blkAcc)), 1, 1, 1, 4, 8);
                        pipe_barrier(PIPE_V);
                        if (S != WOutL) {
                            copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(UbBlk<T>(UbLoadV(&tu->blkYTrans))),
                                              reinterpret_cast<__ubuf__ void*>(UbBlk<T>(UbLoadV(&tu->blkXPad))),
                                              0, static_cast<uint16_t>(curHO),
                                              static_cast<uint16_t>(WOutL * cBlksT),
                                              static_cast<uint16_t>((S - WOutL) * cBlksT), 0U);
                            pipe_barrier(PIPE_V);
                        }
                    } else {
                        if (S != WOutL) {
                            copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(UbBlk<T>(UbLoadV(&tu->blkYTrans))),
                                              reinterpret_cast<__ubuf__ void*>(UbBlk<float>(UbLoadV(&tu->blkAcc))),
                                              0, static_cast<uint16_t>(curHO),
                                              static_cast<uint16_t>(WOutL * cBlksT),
                                              static_cast<uint16_t>((S - WOutL) * cBlksT), 0U);
                            pipe_barrier(PIPE_V);
                        }
                    }
                    RunPxToCh(vaYOff, ct, sv32[S32_POUT_ALIGN]);
                    set_flag(PIPE_V, PIPE_MTE3, curEv);

                    wait_flag(PIPE_V, PIPE_MTE3, curEv);
                    IssueCopyOutYFullWidth(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(sv64[S64_Y])),
                                           UbBlk<T>(yRawBlk), static_cast<int64_t>(sv64[S64_NC_BASE_OUT]),
                                           static_cast<int32_t>(UbLoadV(&tu->HOut)), WOutL,
                                           sv32[S32_CREM], sv32[S32_OH0], curHO, true);
                    set_flag(PIPE_MTE3, PIPE_V, curEv);

                    if (UbLoadV(&tu->bufNum) > 1U) {
                        sv32[S32_SLOT] = static_cast<int32_t>(curSlot ^ 1U);
                    }
                }
                oh0 = sv32[S32_OH0];
            }
            ti = static_cast<int64_t>(sv64[S64_TI]);
        }

        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        if (UbLoadV(&tu->bufNum) > 1U) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        }
    }

    // ==================== 2. GuardS2 Multi-Tile Zero-Spill Engine (GS2 30..33) ====================
    __aicore__ static inline void RunGuardS2(
        GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
        const __gm__ DepthwiseConv2DTilingData* t, [[maybe_unused]] TPipe* pipeIn = nullptr)
    {
        InitSprs();
        __ubuf__ DepthwiseConv2DTilingData* tu = UbPtr<DepthwiseConv2DTilingData>(UB_TILING_OFF);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(tu),
                        reinterpret_cast<__gm__ void*>(const_cast<__gm__ DepthwiseConv2DTilingData*>(t)),
                        0, 1U, 2U, 0U, 0U);
        __ubuf__ volatile uint64_t* sv64 = UbS64V();
        __ubuf__ volatile int32_t* sv32 = UbS32V();
        sv64[S64_X] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(x));
        sv64[S64_W] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(w));
        sv64[S64_B] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(b));
        sv64[S64_Y] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(y));
        InitIotaScalar();
        set_flag(PIPE_S, PIPE_V, EVENT_ID3);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

        const int64_t blkIdx = static_cast<int64_t>(GetBlockIdx());
        const int64_t formerCores = static_cast<int64_t>(UbLoadV(&tu->formerCores));
        const int64_t tasksPerCore = static_cast<int64_t>(UbLoadV(&tu->tasksPerCore));
        const int64_t taskStart = (blkIdx < formerCores)
            ? (blkIdx * (tasksPerCore + 1))
            : (formerCores * (tasksPerCore + 1) + (blkIdx - formerCores) * tasksPerCore);
        const int64_t taskCount = (blkIdx < formerCores) ? (tasksPerCore + 1) : tasksPerCore;
        if (taskCount <= 0) {
            wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
            return;
        }
        sv64[S64_TASK_START] = static_cast<uint64_t>(taskStart);
        sv64[S64_TASK_COUNT] = static_cast<uint64_t>(taskCount);

        wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
        InitIotaVec();

        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        if (UbLoadV(&tu->bufNum) > 1U) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        }

        sv32[S32_CACHED_CG] = -1;
        sv32[S32_VAW_BUILT] = 0;
        sv32[S32_PIN0] = -1;
        sv32[S32_PIN1] = -1;
        sv32[S32_POUT0] = -1;
        sv32[S32_POUT1] = -1;
        sv32[S32_SLOT] = 0;
        sv32[S32_XPREF] = 0;
        sv32[S32_WALT_OFF] = 0;

        for (int64_t ti = 0; ti < static_cast<int64_t>(sv64[S64_TASK_COUNT]); ++ti) {
            sv64[S64_TI] = static_cast<uint64_t>(ti);
            const int64_t taskId = static_cast<int64_t>(sv64[S64_TASK_START]) + ti;
            sv64[S64_TASK_ID] = static_cast<uint64_t>(taskId);

            const int32_t hSplits = static_cast<int32_t>(UbLoadV(&tu->hSplits));
            const int32_t N = static_cast<int32_t>(UbLoadV(&tu->N));
            const int32_t hSplitIdx = (hSplits == 1) ? 0 : static_cast<int32_t>(taskId % hSplits);
            const int64_t ncg = (hSplits == 1) ? taskId : (taskId / hSplits);
            const int32_t n = (N == 1) ? 0 : static_cast<int32_t>(ncg % N);
            const int32_t cg = (N == 1) ? static_cast<int32_t>(ncg) : static_cast<int32_t>(ncg / N);

            const int32_t C = static_cast<int32_t>(UbLoadV(&tu->C));
            const int32_t cTile = static_cast<int32_t>(UbLoadV(&tu->cTile));
            const int32_t cStart = cg * cTile;
            const int32_t cRem = (cStart + cTile <= C) ? cTile : (C - cStart);
            sv32[S32_CREM] = cRem;

            int32_t ohRangeStart = 0;
            int32_t ohRangeEnd = static_cast<int32_t>(UbLoadV(&tu->HOut));
            if (hSplits > 1) {
                const int32_t baseRows = ohRangeEnd / hSplits;
                const int32_t remRows = ohRangeEnd % hSplits;
                ohRangeStart = (hSplitIdx < remRows)
                    ? (hSplitIdx * (baseRows + 1))
                    : (remRows * (baseRows + 1) + (hSplitIdx - remRows) * baseRows);
                ohRangeEnd = ohRangeStart + ((hSplitIdx < remRows) ? (baseRows + 1) : baseRows);
            }
            sv32[S32_OH_END] = ohRangeEnd;

            const int64_t ncIdx = static_cast<int64_t>(n) * C + cStart;
            sv64[S64_NC_BASE_IN] = static_cast<uint64_t>(ncIdx * (static_cast<int64_t>(UbLoadV(&tu->H)) * static_cast<int64_t>(UbLoadV(&tu->W))));
            sv64[S64_NC_BASE_OUT] = static_cast<uint64_t>(ncIdx * (static_cast<int64_t>(UbLoadV(&tu->HOut)) * static_cast<int64_t>(UbLoadV(&tu->WOut))));

            const bool needWB = (cg != sv32[S32_CACHED_CG]);
            sv32[S32_NEED_WB] = needWB ? 1 : 0;
            if (needWB) {
                if (sv32[S32_CACHED_CG] >= 0) {
                    pipe_barrier(PIPE_V);
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
                    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
                }
                const int32_t K = static_cast<int32_t>(UbLoadV(&tu->kH)) * static_cast<int32_t>(UbLoadV(&tu->kW));
                IssueLoadWPad(reinterpret_cast<GM_ADDR>(static_cast<uintptr_t>(sv64[S64_W])), cStart, cRem, K);
                if constexpr (HAS_BIAS) {
                    LoadBias(UbBlk<float>(UbLoadV(&tu->blkBias)),
                             reinterpret_cast<GM_ADDR>(static_cast<uintptr_t>(sv64[S64_B])), cStart, cRem);
                }
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
                sv32[S32_CACHED_CG] = cg;
            }

            for (int32_t oh0 = ohRangeStart; oh0 < sv32[S32_OH_END]; oh0 += static_cast<int32_t>(UbLoadV(&tu->hOutTile))) {
                sv32[S32_OH0] = oh0;
                const int32_t hOutTile = static_cast<int32_t>(UbLoadV(&tu->hOutTile));
                const int32_t curHOut = (oh0 + hOutTile <= sv32[S32_OH_END]) ? hOutTile : (sv32[S32_OH_END] - oh0);
                sv32[S32_CUR_HOUT] = curHOut;

                const int32_t pad = static_cast<int32_t>(UbLoadV(&tu->pad));
                const int32_t dilation = static_cast<int32_t>(UbLoadV(&tu->dilation));
                const int32_t H = static_cast<int32_t>(UbLoadV(&tu->H));
                int32_t ihMin = oh0 * 2 - pad;
                int32_t ihMax = (oh0 + curHOut - 1) * 2 + (static_cast<int32_t>(UbLoadV(&tu->kH)) - 1) * dilation - pad + 1;
                if (ihMin < 0) ihMin = 0;
                if (ihMax > H) ihMax = H;
                const int32_t curHIn = (ihMin < ihMax) ? (ihMax - ihMin) : 0;
                sv32[S32_IH_MIN] = ihMin;
                sv32[S32_IH_MAX] = ihMax;
                sv32[S32_CUR_HIN] = curHIn;

                const uint32_t slot = static_cast<uint32_t>(sv32[S32_SLOT]);
                const event_t ev = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
                const uint32_t xRawBlk = static_cast<uint32_t>(UbLoadV(&tu->blkXRaw)) + slot * static_cast<uint32_t>(UbLoadV(&tu->blkXSlot));
                if (sv32[S32_XPREF] == 0 && curHIn > 0) {
                    wait_flag(PIPE_V, PIPE_MTE2, ev);
                    IssueCopyInXFullWidth(UbBlk<T>(xRawBlk),
                                          reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(sv64[S64_X])),
                                          static_cast<int64_t>(sv64[S64_NC_BASE_IN]),
                                          H, static_cast<int32_t>(UbLoadV(&tu->W)),
                                          sv32[S32_CREM], ihMin, curHIn, true);
                    set_flag(PIPE_MTE2, PIPE_V, ev);
                }
                sv32[S32_XPREF] = 0;

                const int32_t W = static_cast<int32_t>(UbLoadV(&tu->W));
                const int32_t WOut = static_cast<int32_t>(UbLoadV(&tu->WOut));
                const int32_t pInAlign = (curHIn > 0) ? AlignUp32(curHIn * W) : 0;
                const int32_t pOutAlign = AlignUp32(curHOut * WOut);
                sv32[S32_PIN_ALIGN] = pInAlign;
                sv32[S32_POUT_ALIGN] = pOutAlign;

                if (sv32[S32_NEED_WB] != 0) {
                    const int32_t ct = static_cast<int32_t>(UbLoadV(&tu->cTile));
                    const int32_t K = static_cast<int32_t>(UbLoadV(&tu->kH)) * static_cast<int32_t>(UbLoadV(&tu->kW));
                    const int32_t kAlign = AlignUp32(K);
                    if (sv32[S32_VAW_BUILT] == 0) {
                        BuildVaChToPxVec(UB_VAW_OFF, UbLoadV(&tu->blkWTrans), UB_DATA_OFF >> 5, ct, kAlign, W_GUARD_COLS, CalcWPadBlk(K));
                        sv32[S32_VAW_BUILT] = 1;
                    }
                    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
                    RunChToPx(UB_VAW_OFF, ct, kAlign, W_GUARD_COLS);
                    pipe_barrier(PIPE_V);
                    if (ct < 64) {
                        ReplicateWeight64(UbBlk<T>(UbLoadV(&tu->blkWTrans)), ct, K);
                        if constexpr (HAS_BIAS) {
                            ReplicateBias64(UbBlk<float>(UbLoadV(&tu->blkBias)), ct);
                        }
                    }
                    {
                        const uint32_t wEndBlk = HAS_BIAS
                            ? static_cast<uint32_t>(UbLoadV(&tu->blkBias))
                            : static_cast<uint32_t>(UbLoadV(&tu->blkXRaw));
                        const uint32_t wAvailBytes = (wEndBlk - static_cast<uint32_t>(UbLoadV(&tu->blkWTrans))) << 5;
                        sv32[S32_WALT_OFF] = BuildWeightPhases(UbBlk<T>(UbLoadV(&tu->blkWTrans)), K, kAlign, wAvailBytes);
                    }
                    sv32[S32_NEED_WB] = 0;
                }

                {
                    const int32_t ct = static_cast<int32_t>(UbLoadV(&tu->cTile));
                    const uint32_t vaXOff = (slot == 0U) ? UB_VAX0_OFF : UB_VAX1_OFF;
                    const uint32_t vaYOff = (slot == 0U) ? UB_VAY0_OFF : UB_VAY1_OFF;
                    const int32_t curPIn = (slot == 0U) ? sv32[S32_PIN0] : sv32[S32_PIN1];
                    const int32_t curPOut = (slot == 0U) ? sv32[S32_POUT0] : sv32[S32_POUT1];
                    if (curHIn > 0) {
                        const int32_t inPad = CalcPadBlk(static_cast<int64_t>(sv64[S64_NC_BASE_IN]), H, W, sv32[S32_CREM], ihMin, curHIn);
                        const int32_t keyIn = (pInAlign << 1) | inPad;
                        if (keyIn != curPIn) {
                            BuildVaChToPxVec(vaXOff, UbLoadV(&tu->blkXTrans), xRawBlk, ct, pInAlign, ct, inPad);
                            if (slot == 0U) sv32[S32_PIN0] = keyIn; else sv32[S32_PIN1] = keyIn;
                        }
                    }
                    const int32_t outPad = CalcPadBlk(static_cast<int64_t>(sv64[S64_NC_BASE_OUT]), static_cast<int32_t>(UbLoadV(&tu->HOut)), WOut, sv32[S32_CREM], oh0, curHOut);
                    const int32_t keyOut = (pOutAlign << 1) | outPad;
                    if (keyOut != curPOut) {
                        const uint32_t yRawBlk = static_cast<uint32_t>(UbLoadV(&tu->blkYRaw))
                            + slot * static_cast<uint32_t>(UbLoadV(&tu->blkYSlot));
                        BuildVaPxToChVec(vaYOff, yRawBlk, UbLoadV(&tu->blkYTrans), ct, pOutAlign, outPad);
                        if (slot == 0U) sv32[S32_POUT0] = keyOut; else sv32[S32_POUT1] = keyOut;
                    }
                }

                {
                    const int32_t ct = static_cast<int32_t>(UbLoadV(&tu->cTile));
                    const int32_t sOut = static_cast<int32_t>(UbLoadV(&tu->guardStride));
                    const int32_t gCols = static_cast<int32_t>(UbLoadV(&tu->guardCols));
                    const int32_t gTail = static_cast<int32_t>(UbLoadV(&tu->guardTail));
                    const int32_t K = static_cast<int32_t>(UbLoadV(&tu->kH)) * static_cast<int32_t>(UbLoadV(&tu->kW));
                    const int32_t curHI = sv32[S32_CUR_HIN];
                    const int32_t evenRows = (curHI + 1) >> 1;
                    const bool useS2Half = (ct == 64) || ((sizeof(T) == 2) && (ct == 16));
                    const int32_t pxAl = useS2Half
                        ? ((ct == 64) ? ((sizeof(T) == 2) ? 4 : 2) : 16)
                        : ((ct == 32 && sizeof(T) == 4) ? 4 : 8);
                    const int32_t curHalfOrQuadPx = ((useS2Half
                        ? (gCols + evenRows * (sOut * 2) + gTail)
                        : (gCols + evenRows * sOut + gTail)) + (pxAl - 1)) & ~(pxAl - 1);
                    const int32_t accElems = sv32[S32_CUR_HOUT] * sOut * ct;
                    sv32[S32_EVEN_ROWS] = evenRows;
                    sv32[S32_HALF_PX] = curHalfOrQuadPx;
                    sv32[S32_ACC_ELEMS] = accElems;
                    const bool aliasedAcc = (UbLoadV(&tu->blkAcc) == UbLoadV(&tu->blkXTrans));

                    if (!aliasedAcc) {
                        if constexpr (sizeof(T) == 4) {
                            pipe_barrier(PIPE_V);
                        }
                        if (HAS_BIAS && K <= MAX_FUSED_BIAS_K) {
                            InitAccWithBias64(UbBlk<float>(UbLoadV(&tu->blkAcc)), UbBlk<float>(UbLoadV(&tu->blkBias)), accElems);
                        } else {
                            set_mask_count();
                            set_vector_mask(0ULL, static_cast<uint64_t>(accElems));
                            vector_dup(UbBlk<float>(UbLoadV(&tu->blkAcc)), 0.0f, 1, 1, 1, 8, 0);
                        }
                    }
                    if (curHI > 0) {
                        set_mask_count();
                        const uint32_t xPadElems = static_cast<uint32_t>((useS2Half ? 2 : 4) * curHalfOrQuadPx * ct);
                        set_vector_mask(0ULL, static_cast<uint64_t>(xPadElems));
                        vector_dup(UbBlk<T>(UbLoadV(&tu->blkXPad)), static_cast<T>(0), 1, 1, 1, 8, 0);
                    }
                }

                if (sv32[S32_CUR_HIN] > 0) {
                    const uint32_t curSlot = static_cast<uint32_t>(sv32[S32_SLOT]);
                    const event_t curEv = (curSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
                    const uint32_t vaXOff = (curSlot == 0U) ? UB_VAX0_OFF : UB_VAX1_OFF;
                    const int32_t ct = static_cast<int32_t>(UbLoadV(&tu->cTile));

                    wait_flag(PIPE_MTE2, PIPE_V, curEv);
                    RunChToPx(vaXOff, ct, sv32[S32_PIN_ALIGN], ct);
                    set_flag(PIPE_V, PIPE_MTE2, curEv);
                    pipe_barrier(PIPE_V);

                    if (UbLoadV(&tu->bufNum) > 1U) {
                        const int32_t nOh0 = sv32[S32_OH0] + static_cast<int32_t>(UbLoadV(&tu->hOutTile));
                        if (nOh0 < sv32[S32_OH_END]) {
                            const int32_t hT = static_cast<int32_t>(UbLoadV(&tu->hOutTile));
                            const int32_t nHOut = (nOh0 + hT <= sv32[S32_OH_END]) ? hT : (sv32[S32_OH_END] - nOh0);
                            const int32_t padV = static_cast<int32_t>(UbLoadV(&tu->pad));
                            const int32_t dilV = static_cast<int32_t>(UbLoadV(&tu->dilation));
                            const int32_t hV = static_cast<int32_t>(UbLoadV(&tu->H));
                            int32_t nIhMin = nOh0 * 2 - padV;
                            int32_t nIhMax = (nOh0 + nHOut - 1) * 2 + (static_cast<int32_t>(UbLoadV(&tu->kH)) - 1) * dilV - padV + 1;
                            if (nIhMin < 0) nIhMin = 0;
                            if (nIhMax > hV) nIhMax = hV;
                            if (nIhMin < nIhMax) {
                                const event_t nextEv = (curSlot == 0U) ? EVENT_ID1 : EVENT_ID0;
                                const uint32_t nextXBlk = static_cast<uint32_t>(UbLoadV(&tu->blkXRaw))
                                    + (curSlot ^ 1U) * static_cast<uint32_t>(UbLoadV(&tu->blkXSlot));
                                wait_flag(PIPE_V, PIPE_MTE2, nextEv);
                                IssueCopyInXFullWidth(UbBlk<T>(nextXBlk),
                                                      reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(sv64[S64_X])),
                                                      static_cast<int64_t>(sv64[S64_NC_BASE_IN]),
                                                      hV, static_cast<int32_t>(UbLoadV(&tu->W)),
                                                      sv32[S32_CREM], nIhMin, nIhMax - nIhMin, true);
                                set_flag(PIPE_MTE2, PIPE_V, nextEv);
                            }
                            sv32[S32_XPREF] = 1;
                        } else if (static_cast<int64_t>(sv64[S64_TI]) + 1 < static_cast<int64_t>(sv64[S64_TASK_COUNT])) {
                            PrefetchNextTaskX(tu, static_cast<int64_t>(sv64[S64_TASK_ID]) + 1, 2, curSlot ^ 1U);
                            sv32[S32_XPREF] = 1;
                        }
                    }

                    const int32_t sOut = static_cast<int32_t>(UbLoadV(&tu->guardStride));
                    const int32_t gCols = static_cast<int32_t>(UbLoadV(&tu->guardCols));
                    const int32_t wV = static_cast<int32_t>(UbLoadV(&tu->W));
                    const int32_t curHI = sv32[S32_CUR_HIN];
                    const int32_t curHalfOrQuadPx = sv32[S32_HALF_PX];
                    __ubuf__ T* xPad = UbBlk<T>(UbLoadV(&tu->blkXPad));
                    __ubuf__ T* xTrans = UbBlk<T>(UbLoadV(&tu->blkXTrans));
                    __ubuf__ float* acc = UbBlk<float>(UbLoadV(&tu->blkAcc));
                    __ubuf__ T* wTrans = UbBlk<T>(UbLoadV(&tu->blkWTrans));
                    const int32_t kHV = static_cast<int32_t>(UbLoadV(&tu->kH));
                    const int32_t kWV = static_cast<int32_t>(UbLoadV(&tu->kW));
                    const bool aliasedAcc = (UbLoadV(&tu->blkAcc) == UbLoadV(&tu->blkXTrans));
                    const bool useS2Half = (ct == 64) || ((sizeof(T) == 2) && (ct == 16));
                    const int32_t wPhaseStride = sv32[S32_WALT_OFF];
                    if (useS2Half) {
                        const uint16_t cBlksT = static_cast<uint16_t>((ct * sizeof(T)) >> 5);
                        const int32_t sIn = sOut * 2;
                        const int32_t oddRows = curHI >> 1;
                        const uint16_t rowBlks = static_cast<uint16_t>(wV * cBlksT);
                        const uint16_t dstGap = static_cast<uint16_t>((sIn - wV) * cBlksT);
                        copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(xPad + gCols * ct),
                                          reinterpret_cast<__ubuf__ void*>(xTrans),
                                          0, static_cast<uint16_t>(sv32[S32_EVEN_ROWS]), rowBlks, rowBlks, dstGap);
                        if (oddRows > 0) {
                            copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(xPad + (curHalfOrQuadPx + gCols) * ct),
                                              reinterpret_cast<__ubuf__ void*>(xTrans + wV * ct),
                                              0, static_cast<uint16_t>(oddRows), rowBlks, rowBlks, dstGap);
                        }
                        pipe_barrier(PIPE_V);

                        if (aliasedAcc) {
                            InitAccGuard(acc, UbBlk<float>(UbLoadV(&tu->blkBias)), sv32[S32_ACC_ELEMS], kHV * kWV);
                            pipe_barrier(PIPE_V);
                        }

                        set_mask_norm();
                        set_vector_mask(0ULL, ~0ULL);
                        constexpr uint32_t srcRepS2 = (sizeof(T) == 2) ? 8U : 16U;
                        {
                            const int32_t kHV2 = static_cast<int32_t>(UbLoadV(&tu->kH));
                            #pragma clang loop unroll(disable)
                            for (int32_t kh = 0; kh < kHV2; ++kh) {
                                const int32_t dilV = static_cast<int32_t>(UbLoadV(&tu->dilation));
                                const int32_t padV = static_cast<int32_t>(UbLoadV(&tu->pad));
                                const int32_t oh0V = sv32[S32_OH0];
                                const int32_t ihMinV = sv32[S32_IH_MIN];
                                const int32_t khOff = kh * dilV - padV;
                                const int32_t rBeg = CeilDivStride(ihMinV - oh0V * 2 - khOff, 2);
                                int32_t rEnd = FloorDivStridePlus1((sv32[S32_IH_MAX] - 1) - oh0V * 2 - khOff, 2);
                                const int32_t curHO = sv32[S32_CUR_HOUT];
                                if (rEnd > curHO) rEnd = curHO;
                                if (rBeg >= rEnd) {
                                    continue;
                                }
                                const int32_t ctL = static_cast<int32_t>(UbLoadV(&tu->cTile));
                                const int32_t sOutL = static_cast<int32_t>(UbLoadV(&tu->guardStride));
                                const int32_t ihRel0 = (oh0V + rBeg) * 2 + khOff - ihMinV;
                                __ubuf__ T* xPadL = UbBlk<T>(UbLoadV(&tu->blkXPad));
                                __ubuf__ T* basePad = ((ihRel0 & 1) == 0) ? xPadL : (xPadL + sv32[S32_HALF_PX] * ctL);
                                const int32_t srcRowBase = static_cast<int32_t>(UbLoadV(&tu->guardCols))
                                    + (ihRel0 >> 1) * (sOutL * 2) - padV;
                                const int32_t kWV2 = static_cast<int32_t>(UbLoadV(&tu->kW));
                                __ubuf__ float* accDst = UbBlk<float>(UbLoadV(&tu->blkAcc)) + rBeg * sOutL * ctL;
                                __ubuf__ T* wRow = UbBlk<T>(UbLoadV(&tu->blkWTrans)) + kh * kWV2 * W_GUARD_COLS;
                                if (ctL == 64) {
                                    AccumulateRowSplit16<1U, srcRepS2, true>(
                                        accDst, basePad + srcRowBase * 64, wRow,
                                        kWV2, dilV * 64, (rEnd - rBeg) * sOutL, sv32[S32_WALT_OFF]);
                                } else {
                                    if constexpr (sizeof(T) == 2) {
                                        AccumulateRowSplit16<2U, 8U, true>(
                                            accDst, basePad + srcRowBase * 16, wRow,
                                            kWV2, dilV * 16, ((rEnd - rBeg) * sOutL) >> 2, sv32[S32_WALT_OFF]);
                                    }
                                }
                            }
                        }
                    } else {
                        ScatterGuardS2Quad(xPad, xTrans, curHI, wV, ct, gCols, sOut, curHalfOrQuadPx);
                        pipe_barrier(PIPE_V);
                        if (aliasedAcc) {
                            InitAccGuard(acc, UbBlk<float>(UbLoadV(&tu->blkBias)), sv32[S32_ACC_ELEMS], kHV * kWV);
                            pipe_barrier(PIPE_V);
                        }
                        set_mask_norm();
                        set_vector_mask(0ULL, ~0ULL);
                        AccumulateGuardS2Quad(acc, xPad, wTrans,
                                              sv32[S32_OH0], sv32[S32_CUR_HOUT], sv32[S32_IH_MIN], sv32[S32_IH_MAX],
                                              kHV, kWV,
                                              static_cast<int32_t>(UbLoadV(&tu->pad)), static_cast<int32_t>(UbLoadV(&tu->dilation)),
                                              ct, gCols, sOut, curHalfOrQuadPx, wPhaseStride);
                    }
                } else {
                    if (UbLoadV(&tu->blkAcc) == UbLoadV(&tu->blkXTrans)) {
                        const int32_t K = static_cast<int32_t>(UbLoadV(&tu->kH)) * static_cast<int32_t>(UbLoadV(&tu->kW));
                        InitAccGuard(UbBlk<float>(UbLoadV(&tu->blkAcc)), UbBlk<float>(UbLoadV(&tu->blkBias)), sv32[S32_ACC_ELEMS], K);
                    }
                    pipe_barrier(PIPE_V);
                }

                if constexpr (HAS_BIAS) {
                    const int32_t K = static_cast<int32_t>(UbLoadV(&tu->kH)) * static_cast<int32_t>(UbLoadV(&tu->kW));
                    if (K > MAX_FUSED_BIAS_K) {
                        AddBias64(UbBlk<float>(UbLoadV(&tu->blkAcc)), UbBlk<float>(UbLoadV(&tu->blkBias)), sv32[S32_ACC_ELEMS]);
                    }
                }

                {
                    const uint32_t curSlot = static_cast<uint32_t>(sv32[S32_SLOT]);
                    const event_t curEv = (curSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
                    const uint32_t vaYOff = (curSlot == 0U) ? UB_VAY0_OFF : UB_VAY1_OFF;
                    const uint32_t yRawBlk = static_cast<uint32_t>(UbLoadV(&tu->blkYRaw))
                        + curSlot * static_cast<uint32_t>(UbLoadV(&tu->blkYSlot));
                    const int32_t ct = static_cast<int32_t>(UbLoadV(&tu->cTile));
                    const int32_t sOut = static_cast<int32_t>(UbLoadV(&tu->guardStride));
                    const int32_t WOut = static_cast<int32_t>(UbLoadV(&tu->WOut));
                    const uint16_t cBlksT = static_cast<uint16_t>((ct * sizeof(T)) >> 5);
                    const int32_t curHO = sv32[S32_CUR_HOUT];

                    wait_flag(PIPE_MTE3, PIPE_V, curEv);
                    if constexpr (sizeof(T) == 2) {
                        set_mask_count();
                        set_vector_mask(0ULL, static_cast<uint64_t>(sv32[S32_ACC_ELEMS]));
                        vconv_f322f16r(UbBlk<T>(UbLoadV(&tu->blkXPad)), UbBlk<float>(UbLoadV(&tu->blkAcc)), 1, 1, 1, 4, 8);
                        pipe_barrier(PIPE_V);
                        if (sOut != WOut) {
                            copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(UbBlk<T>(UbLoadV(&tu->blkYTrans))),
                                              reinterpret_cast<__ubuf__ void*>(UbBlk<T>(UbLoadV(&tu->blkXPad))),
                                              0, static_cast<uint16_t>(curHO),
                                              static_cast<uint16_t>(WOut * cBlksT),
                                              static_cast<uint16_t>((sOut - WOut) * cBlksT), 0U);
                            pipe_barrier(PIPE_V);
                        }
                    } else {
                        if (sOut != WOut) {
                            copy_ubuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(UbBlk<T>(UbLoadV(&tu->blkYTrans))),
                                              reinterpret_cast<__ubuf__ void*>(UbBlk<float>(UbLoadV(&tu->blkAcc))),
                                              0, static_cast<uint16_t>(curHO),
                                              static_cast<uint16_t>(WOut * cBlksT),
                                              static_cast<uint16_t>((sOut - WOut) * cBlksT), 0U);
                            pipe_barrier(PIPE_V);
                        }
                    }
                    RunPxToCh(vaYOff, ct, sv32[S32_POUT_ALIGN]);
                    set_flag(PIPE_V, PIPE_MTE3, curEv);

                    wait_flag(PIPE_V, PIPE_MTE3, curEv);
                    IssueCopyOutYFullWidth(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(sv64[S64_Y])),
                                           UbBlk<T>(yRawBlk),
                                           static_cast<int64_t>(sv64[S64_NC_BASE_OUT]),
                                           static_cast<int32_t>(UbLoadV(&tu->HOut)), WOut,
                                           sv32[S32_CREM], sv32[S32_OH0], curHO);
                    set_flag(PIPE_MTE3, PIPE_V, curEv);

                    if (UbLoadV(&tu->bufNum) > 1U) {
                        sv32[S32_SLOT] = static_cast<int32_t>(curSlot ^ 1U);
                    }
                }
                oh0 = sv32[S32_OH0];
            }
            ti = static_cast<int64_t>(sv64[S64_TI]);
        }

        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        if (UbLoadV(&tu->bufNum) > 1U) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        }
    }

    // ==================== 3. Direct Full-Width Multi-Tile Zero-Spill Engine (DIR 20..23) ====================
    __aicore__ static inline void RunDirect(
        GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
        const __gm__ DepthwiseConv2DTilingData* t, [[maybe_unused]] TPipe* pipeIn = nullptr)
    {
        InitSprs();
        __ubuf__ DepthwiseConv2DTilingData* tu = UbPtr<DepthwiseConv2DTilingData>(UB_TILING_OFF);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(tu),
                        reinterpret_cast<__gm__ void*>(const_cast<__gm__ DepthwiseConv2DTilingData*>(t)),
                        0, 1U, 2U, 0U, 0U);
        __ubuf__ volatile uint64_t* sv64 = UbS64V();
        __ubuf__ volatile int32_t* sv32 = UbS32V();
        sv64[S64_X] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(x));
        sv64[S64_W] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(w));
        sv64[S64_B] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(b));
        sv64[S64_Y] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(y));
        InitIotaScalar();
        set_flag(PIPE_S, PIPE_V, EVENT_ID3);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

        const int64_t blkIdx = static_cast<int64_t>(GetBlockIdx());
        const int64_t formerCores = static_cast<int64_t>(UbLoadV(&tu->formerCores));
        const int64_t tasksPerCore = static_cast<int64_t>(UbLoadV(&tu->tasksPerCore));
        const int64_t taskStart = (blkIdx < formerCores)
            ? (blkIdx * (tasksPerCore + 1))
            : (formerCores * (tasksPerCore + 1) + (blkIdx - formerCores) * tasksPerCore);
        const int64_t taskCount = (blkIdx < formerCores) ? (tasksPerCore + 1) : tasksPerCore;
        if (taskCount <= 0) {
            wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
            return;
        }
        sv64[S64_TASK_START] = static_cast<uint64_t>(taskStart);
        sv64[S64_TASK_COUNT] = static_cast<uint64_t>(taskCount);

        wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
        InitIotaVec();

        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        if (UbLoadV(&tu->bufNum) > 1U) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        }

        sv32[S32_CACHED_CG] = -1;
        sv32[S32_VAW_BUILT] = 0;
        sv32[S32_PIN0] = -1;
        sv32[S32_PIN1] = -1;
        sv32[S32_POUT0] = -1;
        sv32[S32_POUT1] = -1;
        sv32[S32_SLOT] = 0;
        sv32[S32_XPREF] = 0;
        sv32[S32_WALT_OFF] = 0;

        for (int64_t ti = 0; ti < static_cast<int64_t>(sv64[S64_TASK_COUNT]); ++ti) {
            sv64[S64_TI] = static_cast<uint64_t>(ti);
            const int64_t taskId = static_cast<int64_t>(sv64[S64_TASK_START]) + ti;
            sv64[S64_TASK_ID] = static_cast<uint64_t>(taskId);

            const int32_t hSplits = static_cast<int32_t>(UbLoadV(&tu->hSplits));
            const int32_t N = static_cast<int32_t>(UbLoadV(&tu->N));
            const int32_t hSplitIdx = (hSplits == 1) ? 0 : static_cast<int32_t>(taskId % hSplits);
            const int64_t ncg = (hSplits == 1) ? taskId : (taskId / hSplits);
            const int32_t n = (N == 1) ? 0 : static_cast<int32_t>(ncg % N);
            const int32_t cg = (N == 1) ? static_cast<int32_t>(ncg) : static_cast<int32_t>(ncg / N);

            const int32_t C = static_cast<int32_t>(UbLoadV(&tu->C));
            const int32_t cTile = static_cast<int32_t>(UbLoadV(&tu->cTile));
            const int32_t cStart = cg * cTile;
            const int32_t cRem = (cStart + cTile <= C) ? cTile : (C - cStart);
            sv32[S32_CREM] = cRem;

            int32_t ohRangeStart = 0;
            int32_t ohRangeEnd = static_cast<int32_t>(UbLoadV(&tu->HOut));
            if (hSplits > 1) {
                const int32_t baseRows = ohRangeEnd / hSplits;
                const int32_t remRows = ohRangeEnd % hSplits;
                ohRangeStart = (hSplitIdx < remRows)
                    ? (hSplitIdx * (baseRows + 1))
                    : (remRows * (baseRows + 1) + (hSplitIdx - remRows) * baseRows);
                ohRangeEnd = ohRangeStart + ((hSplitIdx < remRows) ? (baseRows + 1) : baseRows);
            }
            sv32[S32_OH_END] = ohRangeEnd;

            const int64_t ncIdx = static_cast<int64_t>(n) * C + cStart;
            sv64[S64_NC_BASE_IN] = static_cast<uint64_t>(ncIdx * (static_cast<int64_t>(UbLoadV(&tu->H)) * static_cast<int64_t>(UbLoadV(&tu->W))));
            sv64[S64_NC_BASE_OUT] = static_cast<uint64_t>(ncIdx * (static_cast<int64_t>(UbLoadV(&tu->HOut)) * static_cast<int64_t>(UbLoadV(&tu->WOut))));

            const bool needWB = (cg != sv32[S32_CACHED_CG]);
            sv32[S32_NEED_WB] = needWB ? 1 : 0;
            if (needWB) {
                if (sv32[S32_CACHED_CG] >= 0) {
                    //BAR_REMOVED
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
                    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
                }
                const int32_t K = static_cast<int32_t>(UbLoadV(&tu->kH)) * static_cast<int32_t>(UbLoadV(&tu->kW));
                IssueLoadWPad(reinterpret_cast<GM_ADDR>(static_cast<uintptr_t>(sv64[S64_W])), cStart, cRem, K);
                if constexpr (HAS_BIAS) {
                    LoadBias(UbBlk<float>(UbLoadV(&tu->blkBias)),
                             reinterpret_cast<GM_ADDR>(static_cast<uintptr_t>(sv64[S64_B])), cStart, cRem);
                }
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
                sv32[S32_CACHED_CG] = cg;
            }

            for (int32_t oh0 = ohRangeStart; oh0 < sv32[S32_OH_END]; oh0 += static_cast<int32_t>(UbLoadV(&tu->hOutTile))) {
                sv32[S32_OH0] = oh0;
                const int32_t hOutTile = static_cast<int32_t>(UbLoadV(&tu->hOutTile));
                const int32_t curHOut = (oh0 + hOutTile <= sv32[S32_OH_END]) ? hOutTile : (sv32[S32_OH_END] - oh0);
                sv32[S32_CUR_HOUT] = curHOut;

                const int32_t stride = static_cast<int32_t>(UbLoadV(&tu->stride));
                const int32_t pad = static_cast<int32_t>(UbLoadV(&tu->pad));
                const int32_t dilation = static_cast<int32_t>(UbLoadV(&tu->dilation));
                const int32_t H = static_cast<int32_t>(UbLoadV(&tu->H));
                int32_t ihMin = oh0 * stride - pad;
                int32_t ihMax = (oh0 + curHOut - 1) * stride + (static_cast<int32_t>(UbLoadV(&tu->kH)) - 1) * dilation - pad + 1;
                if (ihMin < 0) ihMin = 0;
                if (ihMax > H) ihMax = H;
                const int32_t curHIn = (ihMin < ihMax) ? (ihMax - ihMin) : 0;
                sv32[S32_IH_MIN] = ihMin;
                sv32[S32_IH_MAX] = ihMax;
                sv32[S32_CUR_HIN] = curHIn;

                const uint32_t slot = static_cast<uint32_t>(sv32[S32_SLOT]);
                const event_t ev = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
                const uint32_t xRawBlk = static_cast<uint32_t>(UbLoadV(&tu->blkXRaw)) + slot * static_cast<uint32_t>(UbLoadV(&tu->blkXSlot));
                const int32_t W = static_cast<int32_t>(UbLoadV(&tu->W));
                const int32_t WOut = static_cast<int32_t>(UbLoadV(&tu->WOut));
                if (sv32[S32_XPREF] == 0 && curHIn > 0) {
                    wait_flag(PIPE_V, PIPE_MTE2, ev);
                    IssueCopyInXFullWidth(UbBlk<T>(xRawBlk),
                                          reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(sv64[S64_X])),
                                          static_cast<int64_t>(sv64[S64_NC_BASE_IN]),
                                          H, W,
                                          sv32[S32_CREM], ihMin, curHIn, true);
                    set_flag(PIPE_MTE2, PIPE_V, ev);
                }
                sv32[S32_XPREF] = 0;

                const int32_t pInAlign = (curHIn > 0) ? AlignUp32(curHIn * W) : 0;
                const int32_t pOutAlign = AlignUp32(curHOut * WOut);
                sv32[S32_PIN_ALIGN] = pInAlign;
                sv32[S32_POUT_ALIGN] = pOutAlign;

                if (sv32[S32_NEED_WB] != 0) {
                    const int32_t ct = static_cast<int32_t>(UbLoadV(&tu->cTile));
                    const int32_t K = static_cast<int32_t>(UbLoadV(&tu->kH)) * static_cast<int32_t>(UbLoadV(&tu->kW));
                    const int32_t kAlign = AlignUp32(K);
                    if (sv32[S32_VAW_BUILT] == 0) {
                        BuildVaChToPxVec(UB_VAW_OFF, UbLoadV(&tu->blkWTrans), UB_DATA_OFF >> 5, ct, kAlign, ct, CalcWPadBlk(K));
                        sv32[S32_VAW_BUILT] = 1;
                    }
                    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
                    RunChToPx(UB_VAW_OFF, ct, kAlign, ct);
                    //BAR_REMOVED
                    if constexpr (HAS_BIAS) {
                        ReplicateBias64(UbBlk<float>(UbLoadV(&tu->blkBias)), ct);
                    }
                    sv32[S32_NEED_WB] = 0;
                }

                {
                    const int32_t ct = static_cast<int32_t>(UbLoadV(&tu->cTile));
                    const uint32_t vaXOff = (slot == 0U) ? UB_VAX0_OFF : UB_VAX1_OFF;
                    const uint32_t vaYOff = (slot == 0U) ? UB_VAY0_OFF : UB_VAY1_OFF;
                    const int32_t curPIn = (slot == 0U) ? sv32[S32_PIN0] : sv32[S32_PIN1];
                    const int32_t curPOut = (slot == 0U) ? sv32[S32_POUT0] : sv32[S32_POUT1];
                    if (curHIn > 0) {
                        const int32_t inPad = CalcPadBlk(static_cast<int64_t>(sv64[S64_NC_BASE_IN]), H, W, sv32[S32_CREM], ihMin, curHIn);
                        const int32_t keyIn = (pInAlign << 1) | inPad;
                        if (keyIn != curPIn) {
                            BuildVaChToPxVec(vaXOff, UbLoadV(&tu->blkXTrans), xRawBlk, ct, pInAlign, ct, inPad);
                            if (slot == 0U) sv32[S32_PIN0] = keyIn; else sv32[S32_PIN1] = keyIn;
                        }
                    }
                    const int32_t outPad = CalcPadBlk(static_cast<int64_t>(sv64[S64_NC_BASE_OUT]), static_cast<int32_t>(UbLoadV(&tu->HOut)), WOut, sv32[S32_CREM], oh0, curHOut);
                    const int32_t keyOut = (pOutAlign << 1) | outPad;
                    if (keyOut != curPOut) {
                        const uint32_t yRawBlk = static_cast<uint32_t>(UbLoadV(&tu->blkYRaw))
                            + slot * static_cast<uint32_t>(UbLoadV(&tu->blkYSlot));
                        BuildVaPxToChVec(vaYOff, yRawBlk, UbLoadV(&tu->blkYTrans), ct, pOutAlign, outPad);
                        if (slot == 0U) sv32[S32_POUT0] = keyOut; else sv32[S32_POUT1] = keyOut;
                    }
                }

                {
                    const int32_t ct = static_cast<int32_t>(UbLoadV(&tu->cTile));
                    const int32_t K = static_cast<int32_t>(UbLoadV(&tu->kH)) * static_cast<int32_t>(UbLoadV(&tu->kW));
                    const int32_t accElems = sv32[S32_POUT_ALIGN] * ct;
                    sv32[S32_ACC_ELEMS] = accElems;
                    if constexpr (sizeof(T) == 4) {
                        //BAR_REMOVED
                    }
                    if (HAS_BIAS && K <= MAX_FUSED_BIAS_K) {
                        InitAccWithBias64(UbBlk<float>(UbLoadV(&tu->blkAcc)), UbBlk<float>(UbLoadV(&tu->blkBias)), accElems);
                    } else {
                        set_mask_count();
                        set_vector_mask(0ULL, static_cast<uint64_t>(accElems));
                        vector_dup(UbBlk<float>(UbLoadV(&tu->blkAcc)), 0.0f, 1, 1, 1, 8, 0);
                    }
                }

                if (sv32[S32_CUR_HIN] > 0) {
                    const uint32_t curSlot = static_cast<uint32_t>(sv32[S32_SLOT]);
                    const event_t curEv = (curSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
                    const uint32_t vaXOff = (curSlot == 0U) ? UB_VAX0_OFF : UB_VAX1_OFF;
                    const int32_t ct = static_cast<int32_t>(UbLoadV(&tu->cTile));

                    wait_flag(PIPE_MTE2, PIPE_V, curEv);
                    RunChToPx(vaXOff, ct, sv32[S32_PIN_ALIGN], ct);
                    set_flag(PIPE_V, PIPE_MTE2, curEv);
                    //BAR_REMOVED

                    if (UbLoadV(&tu->bufNum) > 1U) {
                        const int32_t nOh0 = sv32[S32_OH0] + static_cast<int32_t>(UbLoadV(&tu->hOutTile));
                        const int32_t stV = static_cast<int32_t>(UbLoadV(&tu->stride));
                        if (nOh0 < sv32[S32_OH_END]) {
                            const int32_t hT = static_cast<int32_t>(UbLoadV(&tu->hOutTile));
                            const int32_t nHOut = (nOh0 + hT <= sv32[S32_OH_END]) ? hT : (sv32[S32_OH_END] - nOh0);
                            const int32_t padV = static_cast<int32_t>(UbLoadV(&tu->pad));
                            const int32_t dilV = static_cast<int32_t>(UbLoadV(&tu->dilation));
                            const int32_t hV = static_cast<int32_t>(UbLoadV(&tu->H));
                            int32_t nIhMin = nOh0 * stV - padV;
                            int32_t nIhMax = (nOh0 + nHOut - 1) * stV + (static_cast<int32_t>(UbLoadV(&tu->kH)) - 1) * dilV - padV + 1;
                            if (nIhMin < 0) nIhMin = 0;
                            if (nIhMax > hV) nIhMax = hV;
                            if (nIhMin < nIhMax) {
                                const event_t nextEv = (curSlot == 0U) ? EVENT_ID1 : EVENT_ID0;
                                const uint32_t nextXBlk = static_cast<uint32_t>(UbLoadV(&tu->blkXRaw))
                                    + (curSlot ^ 1U) * static_cast<uint32_t>(UbLoadV(&tu->blkXSlot));
                                wait_flag(PIPE_V, PIPE_MTE2, nextEv);
                                IssueCopyInXFullWidth(UbBlk<T>(nextXBlk),
                                                      reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(sv64[S64_X])),
                                                      static_cast<int64_t>(sv64[S64_NC_BASE_IN]),
                                                      hV, static_cast<int32_t>(UbLoadV(&tu->W)),
                                                      sv32[S32_CREM], nIhMin, nIhMax - nIhMin);
                                set_flag(PIPE_MTE2, PIPE_V, nextEv);
                            }
                            sv32[S32_XPREF] = 1;
                        } else if (static_cast<int64_t>(sv64[S64_TI]) + 1 < static_cast<int64_t>(sv64[S64_TASK_COUNT])) {
                            PrefetchNextTaskX(tu, static_cast<int64_t>(sv64[S64_TASK_ID]) + 1, stV, curSlot ^ 1U);
                            sv32[S32_XPREF] = 1;
                        }
                    }

                    const uint64_t mainMaskLo = (ct == 64) ? ~0ULL : ((1ULL << static_cast<uint32_t>(ct)) - 1ULL);
                    set_mask_norm();
                    set_vector_mask(0ULL, mainMaskLo);

                    __ubuf__ float* acc = UbBlk<float>(UbLoadV(&tu->blkAcc));
                    __ubuf__ T* xTrans = UbBlk<T>(UbLoadV(&tu->blkXTrans));
                    __ubuf__ T* wTrans = UbBlk<T>(UbLoadV(&tu->blkWTrans));
                    const int32_t stV = static_cast<int32_t>(UbLoadV(&tu->stride));
                    const int32_t padV = static_cast<int32_t>(UbLoadV(&tu->pad));
                    const int32_t dilV = static_cast<int32_t>(UbLoadV(&tu->dilation));
                    const int32_t wV = static_cast<int32_t>(UbLoadV(&tu->W));
                    const int32_t wOutV = static_cast<int32_t>(UbLoadV(&tu->WOut));
                    const int32_t kHV = static_cast<int32_t>(UbLoadV(&tu->kH));
                    const int32_t kWV = static_cast<int32_t>(UbLoadV(&tu->kW));
                    const int32_t oh0V = sv32[S32_OH0];
                    const int32_t curHO = sv32[S32_CUR_HOUT];
                    const int32_t ihMinV = sv32[S32_IH_MIN];
                    const int32_t ihMaxV = sv32[S32_IH_MAX];
                    const uint8_t cBlksF32 = static_cast<uint8_t>((ct * 4U) >> 5);
                    const uint32_t src0StepBlks = static_cast<uint32_t>(stV) * static_cast<uint32_t>((ct * sizeof(T)) >> 5);
                    const int32_t rowOutElems = wOutV * ct;
                    const int32_t rowInElems = wV * ct;

                    if (src0StepBlks <= 255U && wOutV <= 255) {
                        const uint8_t s0Rep = static_cast<uint8_t>(src0StepBlks);
                        #pragma clang loop unroll(disable)
                        for (int32_t kh = 0; kh < kHV; ++kh) {
                            const int32_t khOff = kh * dilV - padV;
                            const int32_t rBeg = CeilDivStride(ihMinV - oh0V * stV - khOff, stV);
                            int32_t rEnd = FloorDivStridePlus1((ihMaxV - 1) - oh0V * stV - khOff, stV);
                            if (rEnd > curHO) rEnd = curHO;
                            if (rBeg >= rEnd) {
                                continue;
                            }
                            const int32_t ihRel0 = (oh0V + rBeg) * stV + khOff - ihMinV;
                            const int32_t rowInStep = stV * rowInElems;
                            #pragma clang loop unroll(disable)
                            for (int32_t kw = 0; kw < kWV; ++kw) {
                                const int32_t kwOff = kw * dilV - padV;
                                const int32_t cBeg = CeilDivStride(-kwOff, stV);
                                int32_t cEnd = FloorDivStridePlus1((wV - 1) - kwOff, stV);
                                if (cEnd > wOutV) cEnd = wOutV;
                                const int32_t validW = cEnd - cBeg;
                                if (validW <= 0) {
                                    continue;
                                }
                                __ubuf__ T* wVec = wTrans + (kh * kWV + kw) * ct;
                                __ubuf__ float* aRow = acc + rBeg * rowOutElems + cBeg * ct;
                                __ubuf__ T* xRow = xTrans + ihRel0 * rowInElems + (cBeg * stV + kwOff) * ct;
                                if (stV == 1 && validW == wOutV && wOutV == wV && cBeg == 0 && kwOff == 0 && (rEnd - rBeg) * wOutV <= 255) {
                                    vmla(aRow, xRow, wVec, static_cast<uint8_t>((rEnd - rBeg) * wOutV), 1, 1, 1, cBlksF32, s0Rep, 0);
                                } else {
                                    const uint8_t rep = static_cast<uint8_t>(validW);
                                    #pragma clang loop unroll(disable)
                                    for (int32_t r = rBeg; r < rEnd; ++r) {
                                        vmla(aRow, xRow, wVec, rep, 1, 1, 1, cBlksF32, s0Rep, 0);
                                        aRow += rowOutElems;
                                        xRow += rowInStep;
                                    }
                                }
                                //BAR_REMOVED
                            }
                        }
                    } else {
                        #pragma clang loop unroll(disable)
                        for (int32_t kh = 0; kh < kHV; ++kh) {
                            const int32_t khOff = kh * dilV - padV;
                            const int32_t rBeg = CeilDivStride(ihMinV - oh0V * stV - khOff, stV);
                            int32_t rEnd = FloorDivStridePlus1((ihMaxV - 1) - oh0V * stV - khOff, stV);
                            if (rEnd > curHO) rEnd = curHO;
                            if (rBeg >= rEnd) {
                                continue;
                            }
                            #pragma clang loop unroll(disable)
                            for (int32_t kw = 0; kw < kWV; ++kw) {
                                const int32_t kwOff = kw * dilV - padV;
                                const int32_t cBeg = CeilDivStride(-kwOff, stV);
                                int32_t cEnd = FloorDivStridePlus1((wV - 1) - kwOff, stV);
                                if (cEnd > wOutV) cEnd = wOutV;
                                const int32_t validW = cEnd - cBeg;
                                if (validW <= 0) {
                                    continue;
                                }
                                __ubuf__ T* wVec = wTrans + (kh * kWV + kw) * ct;
                                const int32_t iwRelBase = cBeg * stV + kwOff;
                                #pragma clang loop unroll(disable)
                                for (int32_t r = rBeg; r < rEnd; ++r) {
                                    const int32_t ihRel = (oh0V + r) * stV + khOff - ihMinV;
                                    AccumulateSpanDirect(acc, xTrans, wVec,
                                                         r * wOutV + cBeg, ihRel * wV + iwRelBase,
                                                         validW, ct, stV, cBlksF32, src0StepBlks);
                                }
                                //BAR_REMOVED
                            }
                        }
                    }
                } else {
                    //BAR_REMOVED
                }

                if constexpr (HAS_BIAS) {
                    const int32_t K = static_cast<int32_t>(UbLoadV(&tu->kH)) * static_cast<int32_t>(UbLoadV(&tu->kW));
                    if (K > MAX_FUSED_BIAS_K) {
                        AddBias64(UbBlk<float>(UbLoadV(&tu->blkAcc)), UbBlk<float>(UbLoadV(&tu->blkBias)), sv32[S32_ACC_ELEMS]);
                    }
                }

                {
                    const uint32_t curSlot = static_cast<uint32_t>(sv32[S32_SLOT]);
                    const event_t curEv = (curSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
                    const uint32_t vaYOff = (curSlot == 0U) ? UB_VAY0_OFF : UB_VAY1_OFF;
                    const uint32_t yRawBlk = static_cast<uint32_t>(UbLoadV(&tu->blkYRaw))
                        + curSlot * static_cast<uint32_t>(UbLoadV(&tu->blkYSlot));
                    const int32_t ct = static_cast<int32_t>(UbLoadV(&tu->cTile));

                    wait_flag(PIPE_MTE3, PIPE_V, curEv);
                    if constexpr (sizeof(T) == 2) {
                        set_mask_count();
                        set_vector_mask(0ULL, static_cast<uint64_t>(sv32[S32_ACC_ELEMS]));
                        vconv_f322f16r(UbBlk<T>(UbLoadV(&tu->blkYTrans)), UbBlk<float>(UbLoadV(&tu->blkAcc)), 1, 1, 1, 4, 8);
                        //BAR_REMOVED
                    }
                    RunPxToCh(vaYOff, ct, sv32[S32_POUT_ALIGN]);
                    set_flag(PIPE_V, PIPE_MTE3, curEv);

                    wait_flag(PIPE_V, PIPE_MTE3, curEv);
                    IssueCopyOutYFullWidth(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(sv64[S64_Y])),
                                           UbBlk<T>(yRawBlk),
                                           static_cast<int64_t>(sv64[S64_NC_BASE_OUT]),
                                           static_cast<int32_t>(UbLoadV(&tu->HOut)), static_cast<int32_t>(UbLoadV(&tu->WOut)),
                                           sv32[S32_CREM], sv32[S32_OH0], sv32[S32_CUR_HOUT]);
                    set_flag(PIPE_MTE3, PIPE_V, curEv);

                    if (UbLoadV(&tu->bufNum) > 1U) {
                        sv32[S32_SLOT] = static_cast<int32_t>(curSlot ^ 1U);
                    }
                }
                oh0 = sv32[S32_OH0];
            }
            ti = static_cast<int64_t>(sv64[S64_TI]);
        }

        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        if (UbLoadV(&tu->bufNum) > 1U) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        }
    }

    // ==================== 4. Sub-Width Fallback Engine (SUB 28..29) ====================
    __aicore__ static inline void RunSub(
        GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y,
        const __gm__ DepthwiseConv2DTilingData* t, [[maybe_unused]] TPipe* pipeIn = nullptr)
    {
        InitSprs();
        __ubuf__ DepthwiseConv2DTilingData* tu = UbPtr<DepthwiseConv2DTilingData>(UB_TILING_OFF);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(tu),
                        reinterpret_cast<__gm__ void*>(const_cast<__gm__ DepthwiseConv2DTilingData*>(t)),
                        0, 1U, 2U, 0U, 0U);
        InitIotaScalar();
        set_flag(PIPE_S, PIPE_V, EVENT_ID3);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

        const int64_t blkIdx = static_cast<int64_t>(GetBlockIdx());
        const int64_t formerCores = static_cast<int64_t>(tu->formerCores);
        const int64_t tasksPerCore = static_cast<int64_t>(tu->tasksPerCore);
        const int64_t taskStart = (blkIdx < formerCores)
            ? (blkIdx * (tasksPerCore + 1))
            : (formerCores * (tasksPerCore + 1) + (blkIdx - formerCores) * tasksPerCore);
        const int64_t taskCount = (blkIdx < formerCores) ? (tasksPerCore + 1) : tasksPerCore;
        if (taskCount <= 0) {
            wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
            return;
        }

        wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
        InitIotaVec();

        const uint32_t bufNum = static_cast<uint32_t>(tu->bufNum);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        if (bufNum > 1U) {
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        }

        int32_t cachedCGroup = -1;
        bool vaWBuilt = false;
        int32_t cachedPIn0 = -1;
        int32_t cachedPIn1 = -1;
        int32_t cachedPOut0 = -1;
        int32_t cachedPOut1 = -1;
        uint32_t slot = 0U;
        bool xPrefetched = false;

        for (int64_t ti = 0; ti < taskCount; ++ti) {
            const int64_t taskId = taskStart + ti;
            const int32_t hSplits = static_cast<int32_t>(tu->hSplits);
            const int32_t N = static_cast<int32_t>(tu->N);
            const int32_t hSplitIdx = (hSplits == 1) ? 0 : static_cast<int32_t>(taskId % hSplits);
            const int64_t ncg = (hSplits == 1) ? taskId : (taskId / hSplits);
            const int32_t n = (N == 1) ? 0 : static_cast<int32_t>(ncg % N);
            const int32_t cg = (N == 1) ? static_cast<int32_t>(ncg) : static_cast<int32_t>(ncg / N);

            const int32_t C = static_cast<int32_t>(tu->C);
            const int32_t cTile = static_cast<int32_t>(tu->cTile);
            const int32_t cStart = cg * cTile;
            const int32_t cRem = (cStart + cTile <= C) ? cTile : (C - cStart);

            int32_t ohRangeStart = 0;
            int32_t ohRangeEnd = static_cast<int32_t>(tu->HOut);
            if (hSplits > 1) {
                const int32_t baseRows = ohRangeEnd / hSplits;
                const int32_t remRows = ohRangeEnd % hSplits;
                ohRangeStart = (hSplitIdx < remRows)
                    ? (hSplitIdx * (baseRows + 1))
                    : (remRows * (baseRows + 1) + (hSplitIdx - remRows) * baseRows);
                ohRangeEnd = ohRangeStart + ((hSplitIdx < remRows) ? (baseRows + 1) : baseRows);
            }

            const int64_t ncIdx = static_cast<int64_t>(n) * C + cStart;
            const int64_t planeIn = static_cast<int64_t>(tu->H) * static_cast<int64_t>(tu->W);
            const int64_t planeOut = static_cast<int64_t>(tu->HOut) * static_cast<int64_t>(tu->WOut);
            const int64_t ncBaseIn = ncIdx * planeIn;
            const int64_t ncBaseOut = ncIdx * planeOut;

            bool needLoadWB = (cg != cachedCGroup);
            if (needLoadWB) {
                if (cachedCGroup >= 0) {
                    pipe_barrier(PIPE_V);
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
                    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
                }
                const int32_t K = static_cast<int32_t>(tu->kH) * static_cast<int32_t>(tu->kW);
                GmToUbPad(UbBlk<T>(UB_DATA_OFF >> 5),
                          reinterpret_cast<__gm__ T*>(w) + static_cast<int64_t>(cStart) * K,
                          static_cast<uint16_t>(cRem),
                          static_cast<uint32_t>(K * sizeof(T)), 0U, 0U);
                if constexpr (HAS_BIAS) {
                    LoadBias(UbBlk<float>(tu->blkBias), b, cStart, cRem);
                }
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
                cachedCGroup = cg;
            }

            const int32_t hOutTile = static_cast<int32_t>(tu->hOutTile);
            const int32_t wOutTile = static_cast<int32_t>(tu->wOutTile);
            const int32_t WOut = static_cast<int32_t>(tu->WOut);
            for (int32_t oh0 = ohRangeStart; oh0 < ohRangeEnd; oh0 += hOutTile) {
                const int32_t curHOut = (oh0 + hOutTile <= ohRangeEnd) ? hOutTile : (ohRangeEnd - oh0);
                for (int32_t ow0 = 0; ow0 < WOut; ow0 += wOutTile) {
                    const int32_t curWOut = (ow0 + wOutTile <= WOut) ? wOutTile : (WOut - ow0);
                    const event_t ev = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
                    const uint32_t xRawBlk = static_cast<uint32_t>(tu->blkXRaw) + slot * static_cast<uint32_t>(tu->blkXSlot);
                    const uint32_t yRawBlk = static_cast<uint32_t>(tu->blkYRaw) + slot * static_cast<uint32_t>(tu->blkYSlot);

                    const int32_t stride = static_cast<int32_t>(tu->stride);
                    const int32_t pad = static_cast<int32_t>(tu->pad);
                    const int32_t dilation = static_cast<int32_t>(tu->dilation);
                    const int32_t H = static_cast<int32_t>(tu->H);
                    const int32_t W = static_cast<int32_t>(tu->W);
                    const int32_t kH = static_cast<int32_t>(tu->kH);
                    const int32_t kW = static_cast<int32_t>(tu->kW);

                    int32_t ihMin = oh0 * stride - pad;
                    int32_t ihMax = (oh0 + curHOut - 1) * stride + (kH - 1) * dilation - pad + 1;
                    if (ihMin < 0) ihMin = 0;
                    if (ihMax > H) ihMax = H;

                    int32_t iwMin = ow0 * stride - pad;
                    int32_t iwMax = (ow0 + curWOut - 1) * stride + (kW - 1) * dilation - pad + 1;
                    if (iwMin < 0) iwMin = 0;
                    if (iwMax > W) iwMax = W;

                    const bool hasValidIn = (ihMin < ihMax) && (iwMin < iwMax);
                    const int32_t curHIn = hasValidIn ? (ihMax - ihMin) : 0;
                    const int32_t curWIn = hasValidIn ? (iwMax - iwMin) : 0;
                    const int32_t inRowStride = AlignUp32(curWIn);
                    const int32_t pInAlign = hasValidIn ? (curHIn * inRowStride) : 0;
                    const int32_t outRowStride = AlignUp32(curWOut);
                    const int32_t pOutAlign = curHOut * outRowStride;

                    if (hasValidIn) {
                        wait_flag(PIPE_V, PIPE_MTE2, ev);
                        const uint32_t rowGapBytes = static_cast<uint32_t>((W - curWIn) * sizeof(T));
                        __ubuf__ T* xRawSlot = UbBlk<T>(xRawBlk);
                        for (int32_t c = 0; c < cRem; ++c) {
                            const int64_t gmOff = ncBaseIn + static_cast<int64_t>(c) * planeIn
                                                + static_cast<int64_t>(ihMin) * W + iwMin;
                            GmToUbPad(xRawSlot + c * pInAlign, reinterpret_cast<__gm__ T*>(x) + gmOff,
                                      static_cast<uint16_t>(curHIn),
                                      static_cast<uint32_t>(curWIn * sizeof(T)), rowGapBytes, 0U);
                        }
                        set_flag(PIPE_MTE2, PIPE_V, ev);
                    }

                    if (needLoadWB) {
                        const int32_t K = kH * kW;
                        const int32_t kAlign = AlignUp32(K);
                        if (!vaWBuilt) {
                            BuildVaChToPxVec(UB_VAW_OFF, tu->blkWTrans, UB_DATA_OFF >> 5, cTile, kAlign, cTile);
                            vaWBuilt = true;
                        }
                        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
                        RunChToPx(UB_VAW_OFF, cTile, kAlign, cTile);
                        pipe_barrier(PIPE_V);
                        if constexpr (HAS_BIAS) {
                            ReplicateBias64(UbBlk<float>(tu->blkBias), cTile);
                        }
                        needLoadWB = false;
                    }

                    const uint32_t vaXOff = (slot == 0U) ? UB_VAX0_OFF : UB_VAX1_OFF;
                    const uint32_t vaYOff = (slot == 0U) ? UB_VAY0_OFF : UB_VAY1_OFF;
                    const int32_t curPIn = (slot == 0U) ? cachedPIn0 : cachedPIn1;
                    const int32_t curPOut = (slot == 0U) ? cachedPOut0 : cachedPOut1;
                    if (hasValidIn && pInAlign != curPIn) {
                        BuildVaChToPxVec(vaXOff, tu->blkXTrans, xRawBlk, cTile, pInAlign, cTile);
                        if (slot == 0U) cachedPIn0 = pInAlign; else cachedPIn1 = pInAlign;
                    }
                    if (pOutAlign != curPOut) {
                        BuildVaPxToChVec(vaYOff, yRawBlk, tu->blkYTrans, cTile, pOutAlign);
                        if (slot == 0U) cachedPOut0 = pOutAlign; else cachedPOut1 = pOutAlign;
                    }

                    const uint32_t accElems = static_cast<uint32_t>(pOutAlign * cTile);
                    set_mask_count();
                    set_vector_mask(0ULL, static_cast<uint64_t>(accElems));
                    vector_dup(UbBlk<float>(tu->blkAcc), 0.0f, 1, 1, 1, 8, 0);

                    if (hasValidIn) {
                        wait_flag(PIPE_MTE2, PIPE_V, ev);
                        RunChToPx(vaXOff, cTile, pInAlign, cTile);
                        set_flag(PIPE_V, PIPE_MTE2, ev);
                        pipe_barrier(PIPE_V);

                        const uint64_t mainMaskLo = (cTile == 64) ? ~0ULL : ((1ULL << static_cast<uint32_t>(cTile)) - 1ULL);
                        set_mask_norm();
                        set_vector_mask(0ULL, mainMaskLo);

                        __ubuf__ float* acc = UbBlk<float>(tu->blkAcc);
                        __ubuf__ T* xTrans = UbBlk<T>(tu->blkXTrans);
                        __ubuf__ T* wTrans = UbBlk<T>(tu->blkWTrans);
                        const uint8_t cBlksF32 = static_cast<uint8_t>((cTile * 4U) >> 5);
                        const uint32_t src0StepBlks = static_cast<uint32_t>(stride) * static_cast<uint32_t>((cTile * sizeof(T)) >> 5);

                        #pragma clang loop unroll(disable)
                        for (int32_t kh = 0; kh < kH; ++kh) {
                            const int32_t khOff = kh * dilation - pad;
                            const int32_t rBeg = CeilDivStride(ihMin - oh0 * stride - khOff, stride);
                            int32_t rEnd = FloorDivStridePlus1((ihMax - 1) - oh0 * stride - khOff, stride);
                            if (rEnd > curHOut) rEnd = curHOut;
                            if (rBeg >= rEnd) {
                                continue;
                            }
                            #pragma clang loop unroll(disable)
                            for (int32_t kw = 0; kw < kW; ++kw) {
                                const int32_t kwOff = kw * dilation - pad;
                                const int32_t cBeg = CeilDivStride(iwMin - ow0 * stride - kwOff, stride);
                                int32_t cEnd = FloorDivStridePlus1((iwMax - 1) - ow0 * stride - kwOff, stride);
                                if (cEnd > curWOut) cEnd = curWOut;
                                const int32_t validW = cEnd - cBeg;
                                if (validW <= 0) {
                                    continue;
                                }
                                __ubuf__ T* wVec = wTrans + (kh * kW + kw) * cTile;
                                const int32_t iwRelBase = (ow0 + cBeg) * stride + kwOff - iwMin;
                                #pragma clang loop unroll(disable)
                                for (int32_t r = rBeg; r < rEnd; ++r) {
                                    const int32_t ihRel = (oh0 + r) * stride + khOff - ihMin;
                                    AccumulateSpanDirect(acc, xTrans, wVec,
                                                         r * outRowStride + cBeg, ihRel * inRowStride + iwRelBase,
                                                         validW, cTile, stride, cBlksF32, src0StepBlks);
                                }
                                pipe_barrier(PIPE_V);
                            }
                        }
                    } else {
                        pipe_barrier(PIPE_V);
                    }

                    if constexpr (HAS_BIAS) {
                        AddBias64(UbBlk<float>(tu->blkAcc), UbBlk<float>(tu->blkBias), static_cast<int32_t>(accElems));
                    }

                    wait_flag(PIPE_MTE3, PIPE_V, ev);
                    if constexpr (sizeof(T) == 2) {
                        set_mask_count();
                        set_vector_mask(0ULL, static_cast<uint64_t>(accElems));
                        vconv_f322f16r(UbBlk<T>(tu->blkYTrans), UbBlk<float>(tu->blkAcc), 1, 1, 1, 4, 8);
                        pipe_barrier(PIPE_V);
                    }
                    RunPxToCh(vaYOff, cTile, pOutAlign);
                    set_flag(PIPE_V, PIPE_MTE3, ev);

                    wait_flag(PIPE_V, PIPE_MTE3, ev);
                    {
                        const uint32_t rowGapBytes = static_cast<uint32_t>((WOut - curWOut) * sizeof(T));
                        __ubuf__ T* yRawSlot = UbBlk<T>(yRawBlk);
                        for (int32_t c = 0; c < cRem; ++c) {
                            const int64_t gmOff = ncBaseOut + static_cast<int64_t>(c) * planeOut
                                                + static_cast<int64_t>(oh0) * WOut + ow0;
                            UbToGmPad(reinterpret_cast<__gm__ T*>(y) + gmOff, yRawSlot + c * pOutAlign,
                                      static_cast<uint16_t>(curHOut),
                                      static_cast<uint32_t>(curWOut * sizeof(T)), 0U, rowGapBytes);
                        }
                    }
                    set_flag(PIPE_MTE3, PIPE_V, ev);

                    if (bufNum > 1U) {
                        slot ^= 1U;
                    }
                }
            }
        }

        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        if (bufNum > 1U) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        }
    }
#else
    // ==================== Portable Fallback (CPU Debug UT / CUBE Pass) ====================
    __aicore__ static inline void RunCpu(
        GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, const DepthwiseConv2DTilingData* t)
    {
#if defined(__DAV_C220_CUBE__)
        (void)x; (void)w; (void)b; (void)y; (void)t;
#else
        const int64_t blkIdx = static_cast<int64_t>(GetBlockIdx());
        const int64_t former = static_cast<int64_t>(t->formerCores);
        const int64_t tpc = static_cast<int64_t>(t->tasksPerCore);
        int64_t taskStart = (blkIdx < former)
            ? blkIdx * (tpc + 1)
            : former * (tpc + 1) + (blkIdx - former) * tpc;
        int64_t taskCount = (blkIdx < former) ? (tpc + 1) : tpc;
        if (taskCount <= 0) return;

        const T* xPtr = reinterpret_cast<const T*>(x);
        const T* wPtr = reinterpret_cast<const T*>(w);
        const float* bPtr = reinterpret_cast<const float*>(b);
        T* yPtr = reinterpret_cast<T*>(y);
        const int32_t N = static_cast<int32_t>(t->N);
        const int32_t C = static_cast<int32_t>(t->C);
        const int32_t H = static_cast<int32_t>(t->H);
        const int32_t W = static_cast<int32_t>(t->W);
        const int32_t kH = static_cast<int32_t>(t->kH);
        const int32_t kW = static_cast<int32_t>(t->kW);
        const int32_t HOut = static_cast<int32_t>(t->HOut);
        const int32_t WOut = static_cast<int32_t>(t->WOut);
        const int32_t stride = static_cast<int32_t>(t->stride);
        const int32_t pad = static_cast<int32_t>(t->pad);
        const int32_t dilation = static_cast<int32_t>(t->dilation);
        const int32_t cTile = static_cast<int32_t>(t->cTile);
        const int32_t hSplits = static_cast<int32_t>(t->hSplits);
        const int32_t K = kH * kW;
        for (int64_t ti = 0; ti < taskCount; ++ti) {
            const int64_t taskId = taskStart + ti;
            const int32_t hSplitIdx = static_cast<int32_t>(taskId % hSplits);
            const int64_t ncg = taskId / hSplits;
            const int32_t n = static_cast<int32_t>(ncg % N);
            const int32_t cg = static_cast<int32_t>(ncg / N);
            const int32_t cStart = cg * cTile;
            const int32_t cEnd = (cStart + cTile < C) ? (cStart + cTile) : C;
            const int32_t baseR = HOut / hSplits;
            const int32_t remR = HOut % hSplits;
            const int32_t ohBeg = (hSplitIdx < remR) ? hSplitIdx * (baseR + 1) : remR * (baseR + 1) + (hSplitIdx - remR) * baseR;
            const int32_t ohEnd = ohBeg + ((hSplitIdx < remR) ? (baseR + 1) : baseR);
            for (int32_t c = cStart; c < cEnd; ++c) {
                const float bv = HAS_BIAS ? bPtr[c] : 0.0f;
                for (int32_t oh = ohBeg; oh < ohEnd; ++oh) {
                    for (int32_t ow = 0; ow < WOut; ++ow) {
                        float acc = 0.0f;
                        for (int32_t kh = 0; kh < kH; ++kh) {
                            const int32_t ih = oh * stride + kh * dilation - pad;
                            if (ih < 0 || ih >= H) continue;
                            for (int32_t kw = 0; kw < kW; ++kw) {
                                const int32_t iw = ow * stride + kw * dilation - pad;
                                if (iw < 0 || iw >= W) continue;
                                const int64_t xIdx = ((static_cast<int64_t>(n) * C + c) * H + ih) * W + iw;
                                const int64_t wIdx = static_cast<int64_t>(c) * K + kh * kW + kw;
                                acc += static_cast<float>(xPtr[xIdx]) * static_cast<float>(wPtr[wIdx]);
                            }
                        }
                        const int64_t yIdx = ((static_cast<int64_t>(n) * C + c) * HOut + oh) * WOut + ow;
                        yPtr[yIdx] = static_cast<T>(acc + bv);
                    }
                }
            }
        }
#endif
    }

    __aicore__ static inline void RunGuardSingle(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, const DepthwiseConv2DTilingData* t, TPipe*)
    {
        RunCpu(x, w, b, y, t);
    }
    __aicore__ static inline void RunGuardS2Single(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, const DepthwiseConv2DTilingData* t, TPipe*)
    {
        RunCpu(x, w, b, y, t);
    }
    __aicore__ static inline void RunDirectSingle(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, const DepthwiseConv2DTilingData* t, TPipe*)
    {
        RunCpu(x, w, b, y, t);
    }
    __aicore__ static inline void RunK1Batch(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, const DepthwiseConv2DTilingData* t, TPipe*)
    {
        RunCpu(x, w, b, y, t);
    }
    __aicore__ static inline void RunGuard(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, const DepthwiseConv2DTilingData* t, TPipe*)
    {
        RunCpu(x, w, b, y, t);
    }
    __aicore__ static inline void RunGuardS2(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, const DepthwiseConv2DTilingData* t, TPipe*)
    {
        RunCpu(x, w, b, y, t);
    }
    __aicore__ static inline void RunDirect(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, const DepthwiseConv2DTilingData* t, TPipe*)
    {
        RunCpu(x, w, b, y, t);
    }
    __aicore__ static inline void RunSub(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, const DepthwiseConv2DTilingData* t, TPipe*)
    {
        RunCpu(x, w, b, y, t);
    }
#endif
};

} // namespace NsDepthwiseConv2D

#endif // DEPTHWISE_CONV2D_CVEC_H
