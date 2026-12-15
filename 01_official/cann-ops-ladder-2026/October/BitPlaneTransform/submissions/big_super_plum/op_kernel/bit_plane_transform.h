/*!
 * \file bit_plane_transform.h
 * \brief High-performance BitPlaneTransform Ascend C kernel implementation (V104)
 */

#ifndef BITPLANETRANSFORM_H
#define BITPLANETRANSFORM_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "bit_plane_transform_tiling_data.h"
#include "bit_plane_transform_tiling_key.h"

namespace NsBitPlaneTransform {

using namespace AscendC;

constexpr uint32_t UB_SAFE_LIMIT = 190U * 1024U;

__aicore__ constexpr uint32_t CeilAlignU32(uint32_t x, uint32_t a)
{
    return ((x + a - 1U) / a) * a;
}

__aicore__ constexpr uint32_t Ceil512(uint32_t x)
{
    return CeilAlignU32(x, 512U);
}

#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
#define BPT_UB_ADDR(ubBase, off) ((ubBase) + (off))
#else
#define BPT_UB_ADDR(ubBase, off) (reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(off)))
#endif

template <uint32_t TOTAL_UB>
struct UbArena {
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    __aicore__ inline __ubuf__ uint8_t* GetPtr()
    {
        static_assert(TOTAL_UB <= UB_SAFE_LIMIT, "UB budget exceeded");
        pipe.InitBuffer(buf, TOTAL_UB);
        ResetMask();
        LocalTensor<uint8_t> mem = buf.Get<uint8_t>();
        return reinterpret_cast<__ubuf__ uint8_t*>(mem.GetPhyAddr());
    }
    __aicore__ inline __ubuf__ uint8_t* GetPtrOneShot()
    {
        return GetPtr();
    }
    __aicore__ inline __ubuf__ uint8_t* GetPtrScalar()
    {
        return GetPtr();
    }
#else
    __aicore__ inline __ubuf__ uint8_t* GetPtr()
    {
        static_assert(TOTAL_UB <= UB_SAFE_LIMIT, "UB budget exceeded");
        AscendCUtils::InitSocStateImpl();
        if ASCEND_IS_AIV {
            set_mask_norm();
            set_vector_mask(~0ULL, ~0ULL);
        }
        return reinterpret_cast<__ubuf__ uint8_t*>(0);
    }
    __aicore__ inline __ubuf__ uint8_t* GetPtrOneShot()
    {
        static_assert(TOTAL_UB <= UB_SAFE_LIMIT, "UB budget exceeded");
        if ASCEND_IS_AIV {
            set_atomic_none();
            set_mask_norm();
            set_vector_mask(~0ULL, ~0ULL);
        }
        return reinterpret_cast<__ubuf__ uint8_t*>(0);
    }
    __aicore__ inline __ubuf__ uint8_t* GetPtrScalar()
    {
        static_assert(TOTAL_UB <= UB_SAFE_LIMIT, "UB budget exceeded");
        if ASCEND_IS_AIV {
            set_atomic_none();
        }
        return reinterpret_cast<__ubuf__ uint8_t*>(0);
    }
#endif
};

// ============================================================================
// Shared DMA & Raw CCE Vector Intrinsics (dav-c220 AIV-Guarded)
// ============================================================================
template <bool PAD_BLOCK = false>
__aicore__ inline void LoadBytesRaw(__ubuf__ uint8_t* dst, __gm__ uint8_t* src, uint32_t bytes)
{
    if ASCEND_IS_AIV {
        uint8_t right = 0U;
        if constexpr (PAD_BLOCK) {
            right = static_cast<uint8_t>((0U - bytes) & 31U);
            set_mov_pad_val(0U);
        }
        copy_gm_to_ubuf_align_b8(dst, src, 0, static_cast<uint16_t>(1), bytes,
            static_cast<uint8_t>(0), right, static_cast<uint32_t>(0), static_cast<uint32_t>(0));
    }
}

__aicore__ inline void StoreBytesRaw(__gm__ uint8_t* dst, __ubuf__ uint8_t* src, uint32_t bytes)
{
    if ASCEND_IS_AIV {
        copy_ubuf_to_gm_align_b8(dst, src, 0, static_cast<uint16_t>(1), bytes,
            static_cast<uint8_t>(0), static_cast<uint8_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0));
    }
}

__aicore__ inline __ubuf__ int16_t* UbI16(__ubuf__ uint8_t* ub, uint32_t byteOff)
{
    return reinterpret_cast<__ubuf__ int16_t*>(ub + byteOff);
}

__aicore__ inline __ubuf__ uint16_t* UbU16(__ubuf__ uint8_t* ub, uint32_t byteOff)
{
    return reinterpret_cast<__ubuf__ uint16_t*>(ub + byteOff);
}

__aicore__ inline __ubuf__ uint32_t* UbU32(__ubuf__ uint8_t* ub, uint32_t byteOff)
{
    return reinterpret_cast<__ubuf__ uint32_t*>(ub + byteOff);
}

__aicore__ inline __ubuf__ uint64_t* UbU64(__ubuf__ uint8_t* ub, uint32_t byteOff)
{
    return reinterpret_cast<__ubuf__ uint64_t*>(ub + byteOff);
}

__aicore__ inline void SetFullMask16()
{
    if ASCEND_IS_AIV {
        set_mask_norm();
        set_vector_mask(~0ULL, ~0ULL);
    }
}

__aicore__ inline void RawDup16(__ubuf__ int16_t* dst, int16_t val, uint8_t reps,
    uint16_t dstBlk = 1U, uint8_t dstRep = 8U)
{
    if ASCEND_IS_AIV {
        vector_dup(dst, val, reps, dstBlk, 1U, dstRep, 0U);
    }
}

__aicore__ inline void RawInitDualMask16(__ubuf__ int16_t* mask512, int16_t val)
{
    RawDup16(mask512, val, 2U, 1U, 8U);
}

__aicore__ inline void ZeroUbTail(__ubuf__ uint8_t* buf, uint32_t validBytes, uint32_t totalBytes)
{
    if ASCEND_IS_AIV {
        uint32_t pos = validBytes;
        while (pos < totalBytes && ((pos & 7U) != 0U)) {
            buf[pos] = 0U;
            ++pos;
        }
        while (pos + 8U <= totalBytes) {
            *reinterpret_cast<__ubuf__ uint64_t*>(buf + pos) = 0ULL;
            pos += 8U;
        }
        while (pos < totalBytes) {
            buf[pos] = 0U;
            ++pos;
        }
    }
}

template <uint32_t C_VAL = 1U>
__aicore__ inline void ZeroUbTailVec(__ubuf__ uint8_t* buf, uint32_t validBytes, uint32_t fullBytes, event_t ev)
{
    if constexpr (C_VAL == 1U) {
        if ((validBytes & 1U) != 0U) {
            const uint32_t vecStart = CeilAlignU32(validBytes, 32U);
            const uint32_t scalarEnd = (vecStart < fullBytes) ? vecStart : fullBytes;
            SetFlag<HardEvent::V_S>(ev);
            WaitFlag<HardEvent::V_S>(ev);
            ZeroUbTail(buf, validBytes, scalarEnd);
            SetFlag<HardEvent::S_V>(ev);
            WaitFlag<HardEvent::S_V>(ev);
            validBytes = scalarEnd;
            if (validBytes >= fullBytes) {
                return;
            }
        }
    }
    if ASCEND_IS_AIV {
        uint32_t vecPos = validBytes;
        const uint32_t base32 = validBytes & ~31U;
        const uint32_t headOff = validBytes - base32;
        if (headOff != 0U) {
            const uint32_t startElem = headOff >> 1U;
            const uint32_t remElems = (fullBytes - base32) >> 1U;
            const uint32_t endElem = (remElems < 128U) ? remElems : 128U;
            const uint64_t loEnd = (endElem >= 64U) ? ~0ULL : ((1ULL << endElem) - 1ULL);
            const uint64_t maskLo = loEnd & (~((1ULL << startElem) - 1ULL));
            const uint64_t maskHi = (endElem >= 128U) ? ~0ULL
                : ((endElem > 64U) ? ((1ULL << (endElem - 64U)) - 1ULL) : 0ULL);
            set_vector_mask(maskHi, maskLo);
            vector_dup(UbI16(buf, base32), static_cast<int16_t>(0), 1U, 1U, 1U, 8U, 0U);
            SetFullMask16();
            vecPos = base32 + 256U;
        }
        if (vecPos < fullBytes) {
            const uint32_t remBytes = fullBytes - vecPos;
            const uint32_t fullReps = remBytes >> 8U;
            if (fullReps > 0U) {
                vector_dup(UbI16(buf, vecPos), static_cast<int16_t>(0),
                    static_cast<uint8_t>(fullReps), 1U, 1U, 8U, 0U);
            }
            const uint32_t tailBytes = remBytes & 255U;
            if (tailBytes > 0U) {
                const uint32_t tailElems = tailBytes >> 1U;
                const uint64_t maskLo = (tailElems >= 64U) ? ~0ULL : ((1ULL << tailElems) - 1ULL);
                const uint64_t maskHi = (tailElems > 64U) ? ((1ULL << (tailElems - 64U)) - 1ULL) : 0ULL;
                set_vector_mask(maskHi, maskLo);
                vector_dup(UbI16(buf, vecPos + (fullReps << 8U)), static_cast<int16_t>(0),
                    1U, 1U, 1U, 8U, 0U);
                SetFullMask16();
            }
        }
        pipe_barrier(PIPE_V);
    }
}

// ============================================================================
// VA Table Helpers & Raw Vector Permutations
// ============================================================================
__aicore__ constexpr uint64_t Pack4Const(uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3)
{
    return static_cast<uint64_t>(b0 & 0xFFFFU)
        | (static_cast<uint64_t>(b1 & 0xFFFFU) << 16U)
        | (static_cast<uint64_t>(b2 & 0xFFFFU) << 32U)
        | (static_cast<uint64_t>(b3 & 0xFFFFU) << 48U);
}

constexpr uint64_t VA_ONES = 0x0001000100010001ULL;

__aicore__ inline void WriteVaProg(__ubuf__ uint64_t* dstU64, __ubuf__ uint8_t* base,
    uint64_t p0, uint32_t s1, uint32_t s2, uint32_t s3)
{
    if ASCEND_IS_AIV {
        const uint64_t rep = (reinterpret_cast<uint64_t>(base) >> 5U) * VA_ONES + p0;
        dstU64[0] = rep;
        dstU64[1] = rep + static_cast<uint64_t>(s1) * VA_ONES;
        dstU64[2] = rep + static_cast<uint64_t>(s2) * VA_ONES;
        dstU64[3] = rep + static_cast<uint64_t>(s3) * VA_ONES;
    }
}

__aicore__ inline void WriteVa4(__ubuf__ uint64_t* dstU64,
    uint64_t r0, uint64_t r1, uint64_t r2, uint64_t r3)
{
    if ASCEND_IS_AIV {
        dstU64[0] = r0;
        dstU64[1] = r1;
        dstU64[2] = r2;
        dstU64[3] = r3;
    }
}

__aicore__ inline void VaddsVa16(__ubuf__ uint8_t* vaArea, uint32_t dstOff, uint32_t srcOff, int16_t deltaBlk)
{
    if ASCEND_IS_AIV {
        vadds(UbI16(vaArea, dstOff), UbI16(vaArea, srcOff), deltaBlk, 1U, 1U, 1U, 8U, 8U);
    }
}

template <ub_addr8_t VA_LO, ub_addr8_t VA_HI>
__aicore__ inline void SetVa16Raw(__ubuf__ uint8_t* base,
    uint32_t o0, uint32_t o1, uint32_t o2, uint32_t o3,
    uint32_t o4, uint32_t o5, uint32_t o6, uint32_t o7,
    uint32_t o8, uint32_t o9, uint32_t o10, uint32_t o11,
    uint32_t o12, uint32_t o13, uint32_t o14, uint32_t o15)
{
    if ASCEND_IS_AIV {
        const uint64_t b = reinterpret_cast<uint64_t>(base);
        uint64_t lo[8] = {
            b + o0 * 32ULL, b + o1 * 32ULL, b + o2 * 32ULL, b + o3 * 32ULL,
            b + o4 * 32ULL, b + o5 * 32ULL, b + o6 * 32ULL, b + o7 * 32ULL
        };
        uint64_t hi[8] = {
            b + o8 * 32ULL, b + o9 * 32ULL, b + o10 * 32ULL, b + o11 * 32ULL,
            b + o12 * 32ULL, b + o13 * 32ULL, b + o14 * 32ULL, b + o15 * 32ULL
        };
        set_va_reg_sb(VA_LO, lo);
        set_va_reg_sb(VA_HI, hi);
    }
}

template <ub_addr8_t VA_LO, ub_addr8_t VA_HI>
__aicore__ inline void SetVa16Stride(__ubuf__ uint8_t* base, uint32_t stepBytes)
{
    if ASCEND_IS_AIV {
        const uint64_t b = reinterpret_cast<uint64_t>(base);
        const uint64_t s = static_cast<uint64_t>(stepBytes);
        uint64_t lo[8] = {
            b + 0ULL * s, b + 1ULL * s, b + 2ULL * s, b + 3ULL * s,
            b + 4ULL * s, b + 5ULL * s, b + 6ULL * s, b + 7ULL * s
        };
        uint64_t hi[8] = {
            b + 8ULL * s,  b + 9ULL * s,  b + 10ULL * s, b + 11ULL * s,
            b + 12ULL * s, b + 13ULL * s, b + 14ULL * s, b + 15ULL * s
        };
        set_va_reg_sb(VA_LO, lo);
        set_va_reg_sb(VA_HI, hi);
    }
}

template <ub_addr8_t VA_LO, ub_addr8_t VA_HI>
__aicore__ inline void SetVa16W3(__ubuf__ uint8_t* base, uint32_t hBytes)
{
    if ASCEND_IS_AIV {
        const uint64_t b = reinterpret_cast<uint64_t>(base);
        const uint64_t h = static_cast<uint64_t>(hBytes);
        uint64_t lo[8] = {
            b + 0ULL * h, b + 0ULL * h + 32ULL, b + 1ULL * h, b + 1ULL * h + 32ULL,
            b + 2ULL * h, b + 2ULL * h + 32ULL, b + 3ULL * h, b + 3ULL * h + 32ULL
        };
        uint64_t hi[8] = {
            b + 4ULL * h, b + 4ULL * h + 32ULL, b + 5ULL * h, b + 5ULL * h + 32ULL,
            b + 6ULL * h, b + 6ULL * h + 32ULL, b + 7ULL * h, b + 7ULL * h + 32ULL
        };
        set_va_reg_sb(VA_LO, lo);
        set_va_reg_sb(VA_HI, hi);
    }
}

template <bool IS_INVERSE>
__aicore__ inline void SetVaOneShotB16(__ubuf__ uint8_t* ioBuf, __ubuf__ uint8_t* work, uint32_t pv)
{
    const uint32_t hBytes = 128U * pv;
    const uint32_t d1Off = 1024U * pv;
    if constexpr (!IS_INVERSE) {
        SetVa16Stride<VA0, VA1>(ioBuf, 64U);
        SetVa16Stride<VA4, VA5>(ioBuf + 32U, 64U);
        SetVa16W3<VA2, VA3>(work, hBytes);
        SetVa16W3<VA6, VA7>(work + d1Off, hBytes);
    } else {
        SetVa16W3<VA0, VA1>(work, hBytes);
        SetVa16W3<VA4, VA5>(work + d1Off, hBytes);
        SetVa16Stride<VA2, VA3>(ioBuf, 64U);
        SetVa16Stride<VA6, VA7>(ioBuf + 32U, 64U);
    }
}

template <uint32_t C_VAL, bool IS_INVERSE>
__aicore__ inline void PreloadVaOneShot(__ubuf__ uint8_t* ioBuf, __ubuf__ uint8_t* work, __ubuf__ uint8_t* tmp, uint32_t pv)
{
    if constexpr (IS_INVERSE) {
        SetVaOneShotB16<true>(ioBuf, work, pv);
    } else if constexpr (C_VAL == 32U) {
        SetVaOneShotB16<false>(ioBuf, work, pv);
    } else if constexpr (C_VAL == 1U) {
        const uint32_t d1Off = 1024U * pv;
        SetVa16Stride<VA0, VA1>(tmp, 64U);
        SetVa16Stride<VA4, VA5>(tmp + 32U, 64U);
        SetVa16Stride<VA2, VA3>(work, 32U);
        SetVa16Stride<VA6, VA7>(work + d1Off, 32U);
    } else if constexpr (C_VAL == 4U) {
        SetVa16Raw<VA0, VA1>(work,        0U, 8U, 1U, 9U, 2U, 10U, 3U, 11U, 4U, 12U, 5U, 13U, 6U, 14U, 7U, 15U);
        SetVa16Raw<VA4, VA5>(work + 512U, 0U, 8U, 1U, 9U, 2U, 10U, 3U, 11U, 4U, 12U, 5U, 13U, 6U, 14U, 7U, 15U);
        SetVa16Raw<VA2, VA3>(ioBuf,       0U, 4U, 8U, 12U, 16U, 20U, 24U, 28U, 1U, 5U, 9U, 13U, 17U, 21U, 25U, 29U);
        SetVa16Raw<VA6, VA7>(ioBuf + 64U, 0U, 4U, 8U, 12U, 16U, 20U, 24U, 28U, 1U, 5U, 9U, 13U, 17U, 21U, 25U, 29U);
    } else if constexpr (C_VAL == 16U || C_VAL == 8U) {
        SetVa16Stride<VA0, VA1>(tmp, 32U);
        SetVa16Stride<VA2, VA3>(ioBuf, 32U);
    }
}

__aicore__ inline void RunVnchwconvB32Even(__ubuf__ uint64_t* vaDst, __ubuf__ uint64_t* vaSrc,
    uint8_t reps, uint16_t dstRep, uint16_t srcRep)
{
    if ASCEND_IS_AIV {
        const uint16_t dr = (reps == 1U) ? 0U : dstRep;
        const uint16_t sr = (reps == 1U) ? 0U : srcRep;
        vld_va_reg(VA0, vaDst, L128);
        vld_va_reg(VA1, vaDst, H128);
        vld_va_reg(VA2, vaSrc, L128);
        vld_va_reg(VA3, vaSrc, H128);
        scatter_vnchwconv_b32(VA0, VA2, reps, dr, sr);
    }
}

__aicore__ inline void RunVnchwconvB32Pair(
    __ubuf__ uint64_t* vaDstA, __ubuf__ uint64_t* vaSrcA,
    __ubuf__ uint64_t* vaDstB, __ubuf__ uint64_t* vaSrcB,
    uint8_t reps, uint16_t dstRep, uint16_t srcRep)
{
    if ASCEND_IS_AIV {
        const uint16_t dr = (reps == 1U) ? 0U : dstRep;
        const uint16_t sr = (reps == 1U) ? 0U : srcRep;
        vld_va_reg(VA0, vaDstA, L128);
        vld_va_reg(VA1, vaDstA, H128);
        vld_va_reg(VA2, vaSrcA, L128);
        vld_va_reg(VA3, vaSrcA, H128);
        vld_va_reg(VA4, vaDstB, L128);
        vld_va_reg(VA5, vaDstB, H128);
        vld_va_reg(VA6, vaSrcB, L128);
        vld_va_reg(VA7, vaSrcB, H128);
        scatter_vnchwconv_b32(VA0, VA2, reps, dr, sr);
        scatter_vnchwconv_b32(VA4, VA6, reps, dr, sr);
    }
}

// ============================================================================
// Tiny Scalar Engine (schMode = 0 transpose, 1 inverse)
// ============================================================================
__aicore__ inline uint64_t Transpose8x8U64(uint64_t x)
{
    uint64_t t = (x ^ (x >> 7U)) & 0x00AA00AA00AA00AAULL;
    x = x ^ t ^ (t << 7U);
    t = (x ^ (x >> 14U)) & 0x0000CCCC0000CCCCULL;
    x = x ^ t ^ (t << 14U);
    t = (x ^ (x >> 28U)) & 0x00000000F0F0F0F0ULL;
    x = x ^ t ^ (t << 28U);
    return x;
}

__aicore__ inline void LoadTinyRaw(__ubuf__ uint8_t* dst, __gm__ uint8_t* src, uint32_t bytes)
{
    if ASCEND_IS_AIV {
        const uint64_t gmAddr = reinterpret_cast<uint64_t>(src);
        if (((gmAddr | static_cast<uint64_t>(bytes)) & 31ULL) == 0ULL) {
            copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(dst), reinterpret_cast<__gm__ void*>(src),
                0, static_cast<uint16_t>(1U), static_cast<uint16_t>(bytes >> 5U),
                static_cast<uint16_t>(0U), static_cast<uint16_t>(0U));
        } else {
            copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ void*>(dst), reinterpret_cast<__gm__ void*>(src),
                0, static_cast<uint16_t>(1U), bytes, static_cast<uint8_t>(0U), static_cast<uint8_t>(0U),
                static_cast<uint32_t>(0U), static_cast<uint32_t>(0U));
        }
    }
}

__aicore__ inline void StoreTinyRaw(__gm__ uint8_t* dst, __ubuf__ uint8_t* src, uint32_t bytes)
{
    if ASCEND_IS_AIV {
        const uint64_t gmAddr = reinterpret_cast<uint64_t>(dst);
        if (((gmAddr | static_cast<uint64_t>(bytes)) & 31ULL) == 0ULL) {
            copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dst), reinterpret_cast<__ubuf__ void*>(src),
                0, static_cast<uint16_t>(1U), static_cast<uint16_t>(bytes >> 5U),
                static_cast<uint16_t>(0U), static_cast<uint16_t>(0U));
        } else {
            copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ void*>(dst), reinterpret_cast<__ubuf__ void*>(src),
                0, static_cast<uint16_t>(1U), bytes, static_cast<uint8_t>(0U), static_cast<uint8_t>(0U),
                static_cast<uint32_t>(0U), static_cast<uint32_t>(0U));
        }
    }
}

__aicore__ inline uint64_t LoadMaskedU64(__ubuf__ const uint64_t* p, uint32_t validBytesRem)
{
    if (validBytesRem >= 8U) {
        return *p;
    }
    if (validBytesRem == 0U) {
        return 0ULL;
    }
    return (*p) & ((1ULL << (validBytesRem * 8U)) - 1ULL);
}

// Packed compare emits the lane predicates straight into the required byte array.
// The low eight bits of half(1024 + x) are exactly x for every uint8_t x.
// All other selected exponent/mantissa bits are constant; no rounding is involved.
template <uint32_t C, bool INV>
__aicore__ inline void RunCompareMicro(GM_ADDR x, GM_ADDR y, uint32_t groups, uint32_t rows)
{
    UbArena<131072U> arena;
    auto ub = arena.GetPtrOneShot();
    auto in = BPT_UB_ADDR(ub, 0U);
    auto out = BPT_UB_ADDR(ub, 4096U);
    auto mask = BPT_UB_ADDR(ub, 8192U);
    auto wide = BPT_UB_ADDR(ub, 16384U);
    auto expand = BPT_UB_ADDR(ub, 65536U);
    const uint32_t planes = groups*C;
    LoadBytesRaw<!INV>(in, x, INV ? planes*32U : rows*C);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if ASCEND_IS_AIV {
        if constexpr (!INV) {
            set_vector_mask(0ULL, 0xffffULL);
            #pragma unroll
            for (uint32_t b=0; b<8U; ++b) {
                vector_dup(UbI16(mask, b*32U), static_cast<int16_t>(0x6400U | (1U<<b)), 1U, 1U, 1U, 8U, 0U);
            }
        } else {
            set_vector_mask(0ULL, 0xffULL);
            #pragma unroll
            for (uint32_t r=0; r<8U; ++r) {
                vector_dup(reinterpret_cast<__ubuf__ int32_t*>(mask+r*32U), static_cast<int32_t>(1U<<r), 1U, 1U, 1U, 8U, 0U);
            }
            set_vector_mask(~0ULL, ~0ULL); pipe_barrier(PIPE_V);
            vshl(UbU32(mask,256),UbU32(mask,0),8U,1U,1U,1U,8U,8U);
            vshl(UbU32(mask,512),UbU32(mask,0),16U,1U,1U,1U,8U,8U);
            vshl(UbU32(mask,768),UbU32(mask,0),24U,1U,1U,1U,8U,8U);
        }
        set_vector_mask(~0ULL, ~0ULL);
        pipe_barrier(PIPE_V);
    }
    auto offsets = BPT_UB_ADDR(ub, 10240U);
    if constexpr (!INV && C != 1U) {
        if ASCEND_IS_AIV {
            // Four input channels, 32 lanes each: halfword byte offsets.
            auto pairs = UbU64(offsets, 0U);
            #pragma unroll
            for (uint32_t k=0; k<4U; ++k) {
                uint64_t lo = 4U*k*C, hi=lo+2U*C;
                pairs[k] = lo | (hi<<32U);
            }
            SetFlag<HardEvent::S_V>(EVENT_ID1); WaitFlag<HardEvent::S_V>(EVENT_ID1);
            auto ix=reinterpret_cast<__ubuf__ int32_t*>(offsets);
            set_vector_mask(0ULL,0xffULL); vadds(ix+8,ix,int32_t(16U*C),1U,1U,1U,8U,8U); pipe_barrier(PIPE_V);
            set_vector_mask(0ULL,0xffffULL); vadds(ix+16,ix,int32_t(32U*C),1U,1U,1U,8U,8U); pipe_barrier(PIPE_V);
            set_vector_mask(0ULL,0xffffffffULL); vadds(ix+32,ix,int32_t(2),1U,1U,1U,8U,8U); pipe_barrier(PIPE_V);
            set_vector_mask(~0ULL,~0ULL); vadds(ix+64,ix,int32_t(4),1U,1U,1U,8U,8U); pipe_barrier(PIPE_V);
        }
    }
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if ASCEND_IS_AIV {
        if constexpr (!INV) {
            if constexpr (C != 1U) {
                const uint32_t padded = (rows*C+31U)&~31U;
                if (padded < planes*32U) { ZeroUbTailVec<C>(in, padded, planes*32U, EVENT_ID1); }
            }
            auto fp = reinterpret_cast<__ubuf__ half*>(wide);
            const uint8_t cv = static_cast<uint8_t>((planes+3U)/4U);
            vconv_u82f16(fp, in, cv, 1U, 1U, 8U, 4U);
            pipe_barrier(PIPE_V);
            vadds(fp, fp, static_cast<half>(1024.0f), cv, 1U, 1U, 8U, 8U);
            pipe_barrier(PIPE_V);
            auto ordered=wide;
            if constexpr (C != 1U) {
                ordered=BPT_UB_ADDR(ub,32768U);
                for (uint32_t g=0; g<groups; ++g) {
                    #pragma unroll
                    for (uint32_t j=0; j<C; j+=4U) {
                        const uint32_t base=static_cast<uint32_t>(reinterpret_cast<uint64_t>(wide+g*64U*C+2U*j));
                        vgather(UbU16(ordered,(g*C+j)*64U),UbU32(offsets,0),base,8U,1U);
                    }
                }
                pipe_barrier(PIPE_V);
            }
            vand(UbI16(expand,0), UbI16(ordered,0), UbI16(mask,0), planes, 2U,0U,1U,16U,2U,0U);
            vand(UbI16(expand,32),UbI16(ordered,32),UbI16(mask,0), planes, 2U,0U,1U,16U,2U,0U);
            pipe_barrier(PIPE_V);
            vcmpvs_gt(out, reinterpret_cast<__ubuf__ half*>(expand), static_cast<half>(1024.0f),
                static_cast<uint8_t>(2U*planes), 1U,1U,8U,8U);
        } else {
            if constexpr (C == 1U) {
                #pragma unroll
                for (uint32_t q=0; q<4U; ++q) {
                    vand(UbI16(expand,q*256U), UbI16(in,0), UbI16(mask,q*256U), groups, 1U,0U,1U,32U,1U,0U);
                }
            } else {
                if constexpr (C == 4U) { set_vector_mask(0ULL,~0ULL); }
                for (uint32_t g=0; g<groups; ++g) {
                    #pragma unroll
                    for (uint32_t j=0; j<C; j+=8U) {
                        vand(UbI16(expand,(g*32U*C+j)*32U), UbI16(in,(g*C+j)*32U), UbI16(mask,0),
                            32U, 1U,1U,0U, C,0U,1U);
                    }
                }
                if constexpr (C == 4U) { set_vector_mask(~0ULL,~0ULL); }
            }
            pipe_barrier(PIPE_V);
            uint32_t reps=4U*planes;
            if (reps>128U) {
                vcmpvs_eq(out, reinterpret_cast<__ubuf__ int32_t*>(expand), int32_t(0),128U,1U,1U,8U,8U);
                vcmpvs_eq(out+1024U, reinterpret_cast<__ubuf__ int32_t*>(expand+32768U), int32_t(0),
                    static_cast<uint8_t>(reps-128U),1U,1U,8U,8U);
            } else {
                vcmpvs_eq(out,reinterpret_cast<__ubuf__ int32_t*>(expand), int32_t(0),static_cast<uint8_t>(reps),1U,1U,8U,8U);
            }
            pipe_barrier(PIPE_V);
            auto bits = UbI16(out,0);
            vnot(bits, bits, static_cast<uint8_t>((planes+7U)/8U), 1U,1U,8U,8U);
        }
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    StoreBytesRaw(y, out, INV ? rows*C : planes*32U);
}

// A row consists of one predicate per input plane. No column permutation is
// needed when restoring just a few rows of a single group.
template <uint32_t C>
__aicore__ inline void RunFewRowsInverse(GM_ADDR x, GM_ADDR y, uint32_t rows)
{
    UbArena<8192U> arena;
    auto ub=arena.GetPtrOneShot(); auto in=BPT_UB_ADDR(ub,0U); auto mask=BPT_UB_ADDR(ub,2048U);
    auto masked=BPT_UB_ADDR(ub,3072U); auto out=BPT_UB_ADDR(ub,5120U);
    LoadBytesRaw(in,x,32U*C);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if ASCEND_IS_AIV {
        constexpr uint8_t reps=(C+7U)/8U;
        for (uint32_t r=0; r<rows; ++r) {
            const int32_t bit=static_cast<int32_t>(1U<<r);
            vector_dup(reinterpret_cast<__ubuf__ int32_t*>(mask), bit, 1U, 1U,1U,8U,0U);
            pipe_barrier(PIPE_V);
            vand(UbI16(masked,0),UbI16(in,0),UbI16(mask,0),reps,1U,1U,1U,8U,8U,0U);
            pipe_barrier(PIPE_V);
            vcmpvs_eq(out+r*32U,reinterpret_cast<__ubuf__ int32_t*>(masked),bit,reps,1U,1U,8U,8U);
            pipe_barrier(PIPE_V);
        }
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    if ASCEND_IS_AIV {
        copy_ubuf_to_gm_align_b8(y,out,0,static_cast<uint16_t>(rows),static_cast<uint32_t>(C),
            static_cast<uint8_t>(0), static_cast<uint8_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0));
    }
}

// For 1..4 source rows the packed input itself is a vector-select mask.
// Accumulate their exact 1,2,4,8 contributions; every plane is written,
// including the zeros for the remaining lanes of the only group.
template <uint32_t C, uint32_t ROWS=0U>
__aicore__ inline void ExpandShortRows(GM_ADDR x, GM_ADDR y, uint32_t dynamicRows)
{
    const uint32_t rows=ROWS ? ROWS : dynamicRows;
    constexpr uint8_t reps=(C+7U)/8U;
    UbArena<8192U> arena;auto ub=arena.GetPtrOneShot();
    auto in=BPT_UB_ADDR(ub,0U); auto acc=reinterpret_cast<__ubuf__ float*>(BPT_UB_ADDR(ub,1024U));
    auto plane=reinterpret_cast<__ubuf__ float*>(BPT_UB_ADDR(ub,2304U));
    auto packed=BPT_UB_ADDR(ub,4096U);auto ones=reinterpret_cast<__ubuf__ float*>(BPT_UB_ADDR(ub,6144U));
    auto zero=reinterpret_cast<__ubuf__ float*>(BPT_UB_ADDR(ub,6400U));
    if ASCEND_IS_AIV {
        copy_gm_to_ubuf_align_b8(in,x,0,static_cast<uint16_t>(rows),static_cast<uint32_t>(C),
            static_cast<uint8_t>(0),static_cast<uint8_t>(0),static_cast<uint32_t>(0),static_cast<uint32_t>(0));
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if ASCEND_IS_AIV {
        vector_dup(ones,1.0f,1U,1U,1U,8U,0U);vector_dup(zero,0.0f,1U,1U,1U,8U,0U);
        pipe_barrier(PIPE_V);set_cmpmask(zero);pipe_barrier(PIPE_V);
    }
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if ASCEND_IS_AIV {
        vsel(acc,ones,in,reps,1U,1U,1U,8U,0U,8U,static_cast<uint8_t>(1));
        pipe_barrier(PIPE_V);
        for(uint32_t row=1;row<rows;++row) {
            vsel(plane,ones,in+row*32U,reps,1U,1U,1U,8U,0U,8U,static_cast<uint8_t>(1));
            pipe_barrier(PIPE_V);
            vaxpy(acc,plane,row==1U ? 2.0f : (row==2U ? 4.0f : 8.0f),reps,1U,1U,8U,8U);
            pipe_barrier(PIPE_V);
        }
        vconv_f322s32z(reinterpret_cast<__ubuf__ int32_t*>(packed),acc,reps,1U,1U,8U,8U);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    StoreBytesRaw(y,packed,32U*C);
}

template <uint32_t C, bool INV, uint32_t R>
__aicore__ inline void RunShortExact(GM_ADDR x, GM_ADDR y)
{
    if constexpr (INV && R<=8U) {RunFewRowsInverse<C>(x,y,R);}
    else if constexpr (!INV && R<=4U) {ExpandShortRows<C,R>(x,y,R);}
    else {static_assert(C==1U && R<=64U,"compact two-group transform"); RunCompareMicro<1U,INV>(x,y,(R+31U)/32U,R);}
}

template <bool IS_INVERSE>
__aicore__ inline void RunTinyScalar(GM_ADDR x, GM_ADDR y, const BitPlaneTransformTilingData& td)
{
    if constexpr (!IS_INVERSE) {if(td.n<=4U){ExpandShortRows<1U>(x,y,td.n);return;}}
    if constexpr (IS_INVERSE) {
        if (td.n <= 8U) { RunFewRowsInverse<1U>(x, y, td.n); return; }
    }
    if (td.totalGroups <= 64U) { RunCompareMicro<1U,IS_INVERSE>(x, y, td.totalGroups, td.n); return; }
    const uint32_t gCnt = td.totalGroups;
    const uint32_t validR = td.n;
    const uint32_t fullBytes = gCnt * 32U;

    UbArena<8192U> arena;
    __ubuf__ uint8_t* const ub = arena.GetPtrScalar();
    __ubuf__ uint8_t* const ubIn = BPT_UB_ADDR(ub, 0U);
    __ubuf__ uint8_t* const ubOut = BPT_UB_ADDR(ub, 4096U);

    __gm__ uint8_t* const gmX = reinterpret_cast<__gm__ uint8_t*>(x);
    __gm__ uint8_t* const gmY = reinterpret_cast<__gm__ uint8_t*>(y);

    if constexpr (!IS_INVERSE) {
        LoadTinyRaw(ubIn, gmX, validR);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        if ASCEND_IS_AIV {
            __ubuf__ const uint64_t* const in64 = reinterpret_cast<__ubuf__ const uint64_t*>(ubIn);
            __ubuf__ uint32_t* const out32 = reinterpret_cast<__ubuf__ uint32_t*>(ubOut);
            for (uint32_t g = 0U; g < gCnt; ++g) {
                const uint32_t gRow = g * 32U;
                const uint32_t rem = (validR > gRow) ? (validR - gRow) : 0U;
                const uint64_t tr0 = Transpose8x8U64(LoadMaskedU64(in64 + g * 4U + 0U, rem));
                const uint64_t tr1 = (rem > 8U)  ? Transpose8x8U64(LoadMaskedU64(in64 + g * 4U + 1U, rem - 8U))  : 0ULL;
                const uint64_t tr2 = (rem > 16U) ? Transpose8x8U64(LoadMaskedU64(in64 + g * 4U + 2U, rem - 16U)) : 0ULL;
                const uint64_t tr3 = (rem > 24U) ? Transpose8x8U64(LoadMaskedU64(in64 + g * 4U + 3U, rem - 24U)) : 0ULL;
                const uint32_t outBase = g * 8U;
                for (uint32_t r = 0U; r < 8U; ++r) {
                    const uint32_t sh = r * 8U;
                    out32[outBase + r] = static_cast<uint32_t>((tr0 >> sh) & 0xFFULL)
                        | (static_cast<uint32_t>((tr1 >> sh) & 0xFFULL) << 8U)
                        | (static_cast<uint32_t>((tr2 >> sh) & 0xFFULL) << 16U)
                        | (static_cast<uint32_t>((tr3 >> sh) & 0xFFULL) << 24U);
                }
            }
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        StoreTinyRaw(gmY, ubOut, fullBytes);
    } else {
        LoadTinyRaw(ubIn, gmX, fullBytes);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        if ASCEND_IS_AIV {
            __ubuf__ const uint32_t* const in32 = reinterpret_cast<__ubuf__ const uint32_t*>(ubIn);
            __ubuf__ uint64_t* const out64 = reinterpret_cast<__ubuf__ uint64_t*>(ubOut);
            for (uint32_t g = 0U; g < gCnt; ++g) {
                const uint32_t inBase = g * 8U;
                uint64_t v0 = 0ULL, v1 = 0ULL, v2 = 0ULL, v3 = 0ULL;
                for (uint32_t r = 0U; r < 8U; ++r) {
                    const uint32_t w = in32[inBase + r];
                    const uint32_t sh = r * 8U;
                    v0 |= static_cast<uint64_t>(w & 0xFFU) << sh;
                    v1 |= static_cast<uint64_t>((w >> 8U) & 0xFFU) << sh;
                    v2 |= static_cast<uint64_t>((w >> 16U) & 0xFFU) << sh;
                    v3 |= static_cast<uint64_t>((w >> 24U) & 0xFFU) << sh;
                }
                out64[g * 4U + 0U] = Transpose8x8U64(v0);
                out64[g * 4U + 1U] = Transpose8x8U64(v1);
                out64[g * 4U + 2U] = Transpose8x8U64(v2);
                out64[g * 4U + 3U] = Transpose8x8U64(v3);
            }
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        StoreTinyRaw(gmY, ubOut, validR);
    }
}

// ============================================================================
// Masks & Zero-Bank-Conflict Stockham Primitives (V12)
// ============================================================================
constexpr uint32_t OFF_M55   = 0U * 512U;
constexpr uint32_t OFF_MAA   = 1U * 512U;
constexpr uint32_t OFF_M33   = 2U * 512U;
constexpr uint32_t OFF_MCC   = 3U * 512U;
constexpr uint32_t OFF_M0F   = 4U * 512U;
constexpr uint32_t OFF_MF0   = 5U * 512U;
constexpr uint32_t OFF_M00FF = 6U * 512U;
constexpr uint32_t OFF_MFF00 = 7U * 512U;

constexpr uint32_t VA_OFF    = 4096U; // 1024 B VA table region [4096..5120)
constexpr uint32_t BUF_START = 5120U; // 5120 % 512 == 0

__aicore__ inline void InitVecMasks(__ubuf__ uint8_t* masks)
{
    if ASCEND_IS_AIV {
        RawInitDualMask16(UbI16(masks, OFF_M55), static_cast<int16_t>(0x5555));
        RawInitDualMask16(UbI16(masks, OFF_MAA), static_cast<int16_t>(0xAAAA));
        RawInitDualMask16(UbI16(masks, OFF_M33), static_cast<int16_t>(0x3333));
        RawInitDualMask16(UbI16(masks, OFF_MCC), static_cast<int16_t>(0xCCCC));
        RawInitDualMask16(UbI16(masks, OFF_M0F), static_cast<int16_t>(0x0F0F));
        RawInitDualMask16(UbI16(masks, OFF_MF0), static_cast<int16_t>(0xF0F0));
        RawInitDualMask16(UbI16(masks, OFF_M00FF), static_cast<int16_t>(0x00FF));
        RawInitDualMask16(UbI16(masks, OFF_MFF00), static_cast<int16_t>(0xFF00));
    }
}

// Forward Stockham stage: pairs 2*i and 2*i+1 blocks -> [0..h-1] and [h..2h-1]
template <bool SPLIT = false>
__aicore__ inline void StockhamStageFwd(__ubuf__ uint8_t* dst, __ubuf__ uint8_t* src,
    __ubuf__ uint8_t* tmp, uint32_t tmpStride,
    __ubuf__ int16_t* mEven, __ubuf__ int16_t* mOdd, uint32_t shift, uint32_t pv)
{
    if ASCEND_IS_AIV {
        const uint32_t h = 1024U * pv;
        const uint8_t r4 = static_cast<uint8_t>(4U * pv);
        __ubuf__ int16_t* const s16 = reinterpret_cast<__ubuf__ int16_t*>(src);
        __ubuf__ int16_t* const d16 = reinterpret_cast<__ubuf__ int16_t*>(dst);
        __ubuf__ int16_t* const t0 = reinterpret_cast<__ubuf__ int16_t*>(tmp + (SPLIT ? 0U : 0U * tmpStride));
        __ubuf__ int16_t* const t1 = reinterpret_cast<__ubuf__ int16_t*>(tmp + (SPLIT ? 65536U : 1U * tmpStride));
        __ubuf__ int16_t* const t2 = reinterpret_cast<__ubuf__ int16_t*>(tmp + (SPLIT ? tmpStride : 2U * tmpStride));
        __ubuf__ int16_t* const t3 = reinterpret_cast<__ubuf__ int16_t*>(tmp + (SPLIT ? (65536U+tmpStride) : 3U * tmpStride));

        vand(t0, s16 + 0U,  mEven + 16U, r4, 1U, 2U, 2U, 8U, 16U, 0U);
        vand(t1, s16 + 16U, mEven + 0U,  r4, 1U, 2U, 2U, 8U, 16U, 0U);
        vand(t2, s16 + 0U,  mOdd  + 16U, r4, 1U, 2U, 2U, 8U, 16U, 0U);
        vand(t3, s16 + 16U, mOdd  + 0U,  r4, 1U, 2U, 2U, 8U, 16U, 0U);
        pipe_barrier(PIPE_V);

        vshl(reinterpret_cast<__ubuf__ uint16_t*>(t1), reinterpret_cast<__ubuf__ uint16_t*>(t1),
            shift, r4, 1U, 1U, 8U, 8U);
        vshr(reinterpret_cast<__ubuf__ uint16_t*>(t2), reinterpret_cast<__ubuf__ uint16_t*>(t2),
            shift, r4, 1U, 1U, 8U, 8U, false);
        pipe_barrier(PIPE_V);

        vor(d16 + 0U,        t0, t1, r4, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(d16 + (h >> 1U), t2, t3, r4, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
    }
}

// Stage 4 Forward (s=8, 0x00FF/0xFF00): zero-vand shift/mask + 2 BAR (always-odd pv, unpadded)
template <bool SPLIT = false>
__aicore__ inline void StockhamStage4FwdB16(__ubuf__ uint8_t* dstD0, __ubuf__ uint8_t* dstD1,
    __ubuf__ uint8_t* src, __ubuf__ uint8_t* tmp,
    uint32_t tmpStride, __ubuf__ uint8_t* masks, uint32_t pv)
{
    if ASCEND_IS_AIV {
        const uint8_t r4 = static_cast<uint8_t>(4U * pv);
        __ubuf__ int16_t* const s16 = reinterpret_cast<__ubuf__ int16_t*>(src);
        __ubuf__ uint16_t* const su16 = reinterpret_cast<__ubuf__ uint16_t*>(src);
        __ubuf__ int16_t* const mEven = UbI16(masks, OFF_M00FF);
        __ubuf__ int16_t* const mOdd  = UbI16(masks, OFF_MFF00);
        __ubuf__ int16_t* const d0 = reinterpret_cast<__ubuf__ int16_t*>(dstD0);
        __ubuf__ int16_t* const d1 = reinterpret_cast<__ubuf__ int16_t*>(dstD1);
        __ubuf__ int16_t* const t0 = reinterpret_cast<__ubuf__ int16_t*>(tmp + (SPLIT ? 0U : 0U * tmpStride));
        __ubuf__ int16_t* const t1 = reinterpret_cast<__ubuf__ int16_t*>(tmp + (SPLIT ? 65536U : 1U * tmpStride));
        __ubuf__ int16_t* const t2 = reinterpret_cast<__ubuf__ int16_t*>(tmp + (SPLIT ? tmpStride : 2U * tmpStride));
        __ubuf__ int16_t* const t3 = reinterpret_cast<__ubuf__ int16_t*>(tmp + (SPLIT ? (65536U+tmpStride) : 3U * tmpStride));

        vand(t0, s16 + 0U,  mEven + 16U, r4, 1U, 2U, 2U, 8U, 16U, 0U);
        vshl(reinterpret_cast<__ubuf__ uint16_t*>(t1), su16 + 16U, 8U, r4, 1U, 2U, 8U, 16U);
        vshr(reinterpret_cast<__ubuf__ uint16_t*>(t2), su16 + 0U,  8U, r4, 1U, 2U, 8U, 16U, false);
        vand(t3, s16 + 16U, mOdd  + 0U,  r4, 1U, 2U, 2U, 8U, 16U, 0U);
        pipe_barrier(PIPE_V);

        vor(d0, t0, t1, r4, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(d1, t2, t3, r4, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
    }
}

// Stage 4 Inverse (s=8, 0x00FF/0xFF00): contiguous 2-VAND + 2-shift + 2 BAR (always-odd pv)
template <bool EMIT_END_BAR = true, bool SPLIT = false>
__aicore__ inline void StockhamStage4InvB16(__ubuf__ uint8_t* dst, __ubuf__ uint8_t* srcD0, __ubuf__ uint8_t* srcD1,
    __ubuf__ uint8_t* tmp, uint32_t tmpStride, __ubuf__ uint8_t* masks, uint32_t pv)
{
    if ASCEND_IS_AIV {
        const uint8_t r4 = static_cast<uint8_t>(4U * pv);
        __ubuf__ int16_t* const s0 = reinterpret_cast<__ubuf__ int16_t*>(srcD0);
        __ubuf__ int16_t* const s1 = reinterpret_cast<__ubuf__ int16_t*>(srcD1);
        __ubuf__ uint16_t* const su0 = reinterpret_cast<__ubuf__ uint16_t*>(srcD0);
        __ubuf__ uint16_t* const su1 = reinterpret_cast<__ubuf__ uint16_t*>(srcD1);
        __ubuf__ int16_t* const d16 = reinterpret_cast<__ubuf__ int16_t*>(dst);
        __ubuf__ int16_t* const mEven = UbI16(masks, OFF_M00FF);
        __ubuf__ int16_t* const mOdd  = UbI16(masks, OFF_MFF00);
        __ubuf__ int16_t* const t0 = reinterpret_cast<__ubuf__ int16_t*>(tmp + (SPLIT ? 0U : 0U * tmpStride));
        __ubuf__ int16_t* const t1 = reinterpret_cast<__ubuf__ int16_t*>(tmp + (SPLIT ? 65536U : 1U * tmpStride));
        __ubuf__ int16_t* const t2 = reinterpret_cast<__ubuf__ int16_t*>(tmp + (SPLIT ? tmpStride : 2U * tmpStride));
        __ubuf__ int16_t* const t3 = reinterpret_cast<__ubuf__ int16_t*>(tmp + (SPLIT ? (65536U+tmpStride) : 3U * tmpStride));

        vand(t0,  s0,  mEven + 16U, r4, 1U, 1U, 1U, 8U, 8U, 0U);
        vshl(reinterpret_cast<__ubuf__ uint16_t*>(t1), su1, 8U, r4, 1U, 1U, 8U, 8U);
        vshr(reinterpret_cast<__ubuf__ uint16_t*>(t2), su0, 8U, r4, 1U, 1U, 8U, 8U, false);
        vand(t3,  s1,  mOdd + 16U, r4, 1U, 1U, 1U, 8U, 8U, 0U);
        pipe_barrier(PIPE_V);

        vor(d16 + 0U,  t0, t1, r4, 2U, 1U, 1U, 16U, 8U, 8U);
        vor(d16 + 16U, t2, t3, r4, 2U, 1U, 1U, 16U, 8U, 8U);
        if constexpr (EMIT_END_BAR) {
            pipe_barrier(PIPE_V);
        }
    }
}

// Contiguous 4-VAND inverse Stockham stage (src in Bank1, masks in Bank0, tmp in Bank2)
template <bool EMIT_END_BAR = true, bool SPLIT = false>
__aicore__ inline void StockhamStageInv(__ubuf__ uint8_t* dst, __ubuf__ uint8_t* src,
    __ubuf__ uint8_t* tmp, uint32_t tmpStride,
    __ubuf__ int16_t* mEven, __ubuf__ int16_t* mOdd, uint32_t shift, uint32_t pv)
{
    if ASCEND_IS_AIV {
        const uint32_t hElems = (1024U * pv) >> 1U;
        const uint8_t r4 = static_cast<uint8_t>(4U * pv);
        __ubuf__ int16_t* const s16 = reinterpret_cast<__ubuf__ int16_t*>(src);
        __ubuf__ int16_t* const d16 = reinterpret_cast<__ubuf__ int16_t*>(dst);
        __ubuf__ int16_t* const t0 = reinterpret_cast<__ubuf__ int16_t*>(tmp + (SPLIT ? 0U : 0U * tmpStride));
        __ubuf__ int16_t* const t1 = reinterpret_cast<__ubuf__ int16_t*>(tmp + (SPLIT ? 65536U : 1U * tmpStride));
        __ubuf__ int16_t* const t2 = reinterpret_cast<__ubuf__ int16_t*>(tmp + (SPLIT ? tmpStride : 2U * tmpStride));
        __ubuf__ int16_t* const t3 = reinterpret_cast<__ubuf__ int16_t*>(tmp + (SPLIT ? (65536U+tmpStride) : 3U * tmpStride));

        vand(t0,  s16,          mEven + 16U, r4, 1U, 1U, 1U, 8U, 8U, 0U);
        vand(t1,  s16 + hElems, mEven + 16U, r4, 1U, 1U, 1U, 8U, 8U, 0U);
        vand(t2,  s16,          mOdd + 16U, r4, 1U, 1U, 1U, 8U, 8U, 0U);
        vand(t3,  s16 + hElems, mOdd + 16U, r4, 1U, 1U, 1U, 8U, 8U, 0U);
        pipe_barrier(PIPE_V);

        vshl(reinterpret_cast<__ubuf__ uint16_t*>(t1), reinterpret_cast<__ubuf__ uint16_t*>(t1),
            shift, r4, 1U, 1U, 8U, 8U);
        vshr(reinterpret_cast<__ubuf__ uint16_t*>(t2), reinterpret_cast<__ubuf__ uint16_t*>(t2),
            shift, r4, 1U, 1U, 8U, 8U, false);
        pipe_barrier(PIPE_V);

        vor(d16 + 0U,  t0, t1, r4, 2U, 1U, 1U, 16U, 8U, 8U);
        vor(d16 + 16U, t2, t3, r4, 2U, 1U, 1U, 16U, 8U, 8U);
        if constexpr (EMIT_END_BAR) {
            pipe_barrier(PIPE_V);
        }
    }
}

// Swap the upper field of a with the lower field of b. In the 16-bit
// residue ring, delta=(b & m)-((a>>k) & m) gives the two exact results
// a+(delta<<k), b-delta. The three buffers must be disjoint at this stage.
template <bool INV, uint32_t K>
__aicore__ inline void DeltaStage(__ubuf__ uint8_t* dst, __ubuf__ uint8_t* src,
    __ubuf__ uint8_t* tmp, __ubuf__ int16_t* mask, uint32_t pv)
{
    if ASCEND_IS_AIV {
        const uint32_t h=1024U*pv;
        auto a=UbI16(src,0U), b=UbI16(src,INV ? h : 32U);
        auto dl=UbI16(dst,0U), dh=UbI16(dst,INV ? 32U : h);
        auto u=UbI16(tmp,0U), v=UbI16(tmp,h+256U);
        constexpr uint8_t sb=INV ? 1U : 2U, sr=8U*sb;
        constexpr uint8_t db=INV ? 2U : 1U, dr=8U*db;
        const uint8_t r=4U*pv;
        vshr(reinterpret_cast<__ubuf__ uint16_t*>(u),reinterpret_cast<__ubuf__ uint16_t*>(a),K,r,1U,sb,8U,sr,false);
        vand(v,b,mask,r,1U,sb,1U,8U,sr,0U);
        pipe_barrier(PIPE_V);
        vand(u,u,mask+16U,r,1U,1U,1U,8U,8U,0U);
        pipe_barrier(PIPE_V);
        vsub(v,v,u,r,1U,1U,1U,8U,8U,8U);
        pipe_barrier(PIPE_V);
        vshl(reinterpret_cast<__ubuf__ uint16_t*>(u),reinterpret_cast<__ubuf__ uint16_t*>(v),K,r,1U,1U,8U,8U);
        vsub(dh,b,v,r,db,sb,1U,dr,sr,8U);
        pipe_barrier(PIPE_V);
        vadd(dl,a,u,r,db,sb,1U,dr,sr,8U);
        pipe_barrier(PIPE_V);
    }
}

// ============================================================================
// B32 Step Helpers (for C=4 Fwd/Inv)
// ============================================================================
template <uint32_t C_VAL, bool IS_INVERSE, bool EMIT_BAR = true, bool IS_FULL_TILE = false>
__aicore__ inline void StepB32Channel(__ubuf__ uint64_t* vaBuf, __ubuf__ uint64_t* vaW1,
    uint32_t pv, uint32_t curGroups)
{
    uint8_t reps;
    if constexpr (IS_FULL_TILE) {
        reps = static_cast<uint8_t>(2U * pv);
    } else {
        const uint32_t S = 2U * pv;
        const uint32_t activeRaw = (curGroups + 7U) >> 3U;
        const uint32_t activeS = (activeRaw < S) ? activeRaw : S;
        reps = static_cast<uint8_t>(activeS);
    }
    if constexpr (!IS_INVERSE) {
        RunVnchwconvB32Pair(vaW1, vaBuf, vaW1 + 4U, vaBuf + 4U, reps, 32U, 32U);
    } else {
        RunVnchwconvB32Pair(vaBuf, vaW1, vaBuf + 4U, vaW1 + 4U, reps, 32U, 32U);
    }
    if constexpr (EMIT_BAR) {
        if ASCEND_IS_AIV {
            pipe_barrier(PIPE_V);
        }
    }
}

// ============================================================================
// Core Tile Compute Engines (V12: 2-Pass b32 C=8/16, Bank-Free Inv, 2-Buf IO)
// ============================================================================
struct V12VaLayout {
    static constexpr uint32_t W3_D0    = 0U;   // 32B
    static constexpr uint32_t W3_D1    = 32U;  // 32B
    static constexpr uint32_t IO0      = 64U;  // 64B (slot 0 at +0, slot 1 at +32)
    static constexpr uint32_t IO1      = 128U; // 64B (slot 0 at +0, slot 1 at +32)

    // C=1 extra (32B each)
    static constexpr uint32_t C1_TMP0  = 192U;
    static constexpr uint32_t C1_TMP1  = 224U;
    static constexpr uint32_t C1_W1_0  = 256U;
    static constexpr uint32_t C1_W1_1  = 288U;

    // C=4 extra (64B each = 2 tables for q=0,1)
    static constexpr uint32_t C4_B32_0 = 384U; // slot 0
    static constexpr uint32_t C4_B32_1 = 448U; // slot 1
    static constexpr uint32_t C4_W1    = 512U; // shared work

    // C=16 & C=8 Forward extra
    static constexpr uint32_t P1_DST   = 192U; // 32B
    static constexpr uint32_t P2A_SRC  = 224U; // 32B
    static constexpr uint32_t P2A_DST  = 256U; // 32B
    static constexpr uint32_t P2B_SRC  = 288U; // 32B
    static constexpr uint32_t P2B_DST  = 320U; // 32B
    static constexpr uint32_t P1_SRC   = 384U; // 64B (slot 0 at +0, slot 1 at +32)

    // C=8 Inverse extra (2-pass b32)
    static constexpr uint32_t I1A_SRC  = 192U; // 32B
    static constexpr uint32_t I1A_DST  = 224U; // 32B
    static constexpr uint32_t I1B_SRC  = 256U; // 32B
    static constexpr uint32_t I1B_DST  = 288U; // 32B
    static constexpr uint32_t I2A_SRC  = 320U; // 32B
    static constexpr uint32_t I2B_SRC  = 352U; // 32B
    static constexpr uint32_t I2A_DST  = 384U; // 64B (slot 0 at +0, slot 1 at +32)
    static constexpr uint32_t I2B_DST  = 448U; // 64B (slot 0 at +0, slot 1 at +32)
};

template <uint32_t C_VAL, bool IS_INVERSE, bool IS_DB, uint32_t PV_FIXED = 0U, uint32_t VA_OFF_VAL = VA_OFF, bool IS_3BUF = false>
__aicore__ inline void SetupVaAndMasks(__ubuf__ uint8_t* ub, __ubuf__ uint8_t* inBuf0,
    __ubuf__ uint8_t* outBuf0, __ubuf__ uint8_t* work, __ubuf__ uint8_t* tmp,
    uint32_t dynPv, uint32_t tBytes, uint32_t outStrideBytes)
{
    const uint32_t pv = (PV_FIXED != 0U) ? PV_FIXED : dynPv;
    __ubuf__ uint8_t* const masks = BPT_UB_ADDR(ub, 0U);
    __ubuf__ uint8_t* const vaArea = BPT_UB_ADDR(ub, VA_OFF_VAL);
    const int16_t inBlk = static_cast<int16_t>(tBytes >> 5U);
    const int16_t outBlk = static_cast<int16_t>(outStrideBytes >> 5U);
    const int16_t d1Blk = static_cast<int16_t>((1024U * pv) >> 5U);
    __ubuf__ uint8_t* const b16Buf0 = IS_INVERSE ? inBuf0 : outBuf0;

    InitVecMasks(masks);

    if ASCEND_IS_AIV {
        const uint32_t hOutBlk = (128U * pv) >> 5U;
        const uint64_t wStep = 2ULL * static_cast<uint64_t>(hOutBlk) * VA_ONES;
        const uint64_t w0 = (reinterpret_cast<uint64_t>(work) >> 5U) * VA_ONES
            + Pack4Const(0U, 1U, 0U, 1U) + static_cast<uint64_t>(hOutBlk) * Pack4Const(0U, 0U, 1U, 1U);
        WriteVa4(UbU64(vaArea, V12VaLayout::W3_D0), w0, w0 + wStep, w0 + 2ULL * wStep, w0 + 3ULL * wStep);

        const uint64_t ioRep = (reinterpret_cast<uint64_t>(b16Buf0) >> 5U) * VA_ONES;
        WriteVa4(UbU64(vaArea, V12VaLayout::IO0),
            ioRep + Pack4Const(0U, 2U, 4U, 6U),
            ioRep + Pack4Const(8U, 10U, 12U, 14U),
            ioRep + Pack4Const(16U, 18U, 20U, 22U),
            ioRep + Pack4Const(24U, 26U, 28U, 30U));

        if constexpr (C_VAL == 1U) {
            WriteVaProg(UbU64(vaArea, V12VaLayout::C1_W1_0), work, Pack4Const(0U, 1U, 2U, 3U), 4U, 8U, 12U);
        } else if constexpr (C_VAL == 4U) {
            __ubuf__ uint8_t* const c4Buf0 = IS_INVERSE ? outBuf0 : inBuf0;
            uint64_t b0, b1, b2, b3;
            if constexpr (!IS_INVERSE) {
                const uint64_t rep0 = (reinterpret_cast<uint64_t>(c4Buf0) >> 5U) * VA_ONES;
                const uint64_t rep1 = (reinterpret_cast<uint64_t>(c4Buf0 + 32U) >> 5U) * VA_ONES;
                b0 = rep0 + 4ULL * Pack4Const(0U, 1U, 2U, 3U);
                b1 = rep0 + 4ULL * Pack4Const(4U, 5U, 6U, 7U);
                b2 = rep1 + 4ULL * Pack4Const(0U, 1U, 2U, 3U);
                b3 = rep1 + 4ULL * Pack4Const(4U, 5U, 6U, 7U);
            } else {
                const uint64_t blk0 = reinterpret_cast<uint64_t>(c4Buf0) >> 5U;
                const uint64_t blk1 = reinterpret_cast<uint64_t>(c4Buf0 + 32U) >> 5U;
                const uint64_t pairStep = (blk0 & 0xFFFFULL)
                    | ((blk1 & 0xFFFFULL) << 16U)
                    | (((blk0 + 4ULL) & 0xFFFFULL) << 32U)
                    | (((blk1 + 4ULL) & 0xFFFFULL) << 48U);
                const uint64_t step = 8ULL * VA_ONES;
                b0 = pairStep;
                b1 = pairStep + step;
                b2 = pairStep + 2ULL * step;
                b3 = pairStep + 3ULL * step;
            }
            WriteVa4(UbU64(vaArea, V12VaLayout::C4_B32_0), b0, b1, b2, b3);
            const uint64_t cwRep = (reinterpret_cast<uint64_t>(work) >> 5U) * VA_ONES;
            if constexpr (!IS_INVERSE) {
                WriteVa4(UbU64(vaArea, V12VaLayout::C4_W1),
                    cwRep + Pack4Const(0U, 8U, 1U, 9U),
                    cwRep + Pack4Const(2U, 10U, 3U, 11U),
                    cwRep + Pack4Const(4U, 12U, 5U, 13U),
                    cwRep + Pack4Const(6U, 14U, 7U, 15U));
            } else {
                WriteVa4(UbU64(vaArea, V12VaLayout::C4_W1),
                    cwRep + Pack4Const(0U, 1U, 2U, 3U),
                    cwRep + Pack4Const(4U, 5U, 6U, 7U),
                    cwRep + Pack4Const(8U, 9U, 10U, 11U),
                    cwRep + Pack4Const(12U, 13U, 14U, 15U));
            }
        } else if constexpr (C_VAL == 16U) {
            if constexpr (!IS_INVERSE) {
                WriteVaProg(UbU64(vaArea, V12VaLayout::P1_SRC), inBuf0, Pack4Const(0U, 1U, 2U, 3U), 4U, 8U, 12U);
                const uint64_t sRep = (reinterpret_cast<uint64_t>(tmp) >> 5U) * VA_ONES + Pack4Const(0U, 2U, 4U, 6U);
                WriteVa4(UbU64(vaArea, V12VaLayout::P2A_SRC),
                    sRep, sRep + 17ULL * VA_ONES, sRep + 8ULL * VA_ONES, sRep + 25ULL * VA_ONES);
            } else {
                WriteVaProg(UbU64(vaArea, V12VaLayout::I1A_SRC), work, Pack4Const(0U, 2U, 4U, 6U), 8U, 1U, 9U);
                WriteVaProg(UbU64(vaArea, V12VaLayout::I1A_DST), tmp, Pack4Const(0U, 4U, 1U, 5U), 2U, 8U, 10U);
                const uint64_t sRep = (reinterpret_cast<uint64_t>(tmp) >> 5U) * VA_ONES + Pack4Const(0U, 1U, 2U, 3U);
                WriteVa4(UbU64(vaArea, V12VaLayout::I2A_SRC),
                    sRep, sRep + 4ULL * VA_ONES, sRep + 24ULL * VA_ONES, sRep + 28ULL * VA_ONES);
                const uint64_t r16 = (reinterpret_cast<uint64_t>(tmp) >> 5U) * VA_ONES + Pack4Const(16U, 20U, 17U, 21U);
                WriteVa4(UbU64(vaArea, V12VaLayout::I1B_DST),
                    r16 + 8ULL * VA_ONES, r16 + 10ULL * VA_ONES, r16, r16 + 2ULL * VA_ONES);
                WriteVaProg(UbU64(vaArea, V12VaLayout::I2B_SRC), tmp, Pack4Const(8U, 9U, 10U, 11U), 4U, 8U, 12U);
                const uint64_t dRep = (reinterpret_cast<uint64_t>(outBuf0) >> 5U) * VA_ONES + Pack4Const(0U, 8U, 1U, 9U);
                WriteVa4(UbU64(vaArea, V12VaLayout::I2A_DST),
                    dRep, dRep + 2ULL * VA_ONES, dRep + 4ULL * VA_ONES, dRep + 6ULL * VA_ONES);
            }
        } else if constexpr (C_VAL == 8U) {
            if constexpr (!IS_INVERSE) {
                WriteVaProg(UbU64(vaArea, V12VaLayout::P1_SRC), inBuf0, Pack4Const(0U, 1U, 2U, 3U), 4U, 8U, 12U);
                const uint64_t sRep = (reinterpret_cast<uint64_t>(tmp) >> 5U) * VA_ONES + Pack4Const(0U, 2U, 1U, 3U);
                WriteVa4(UbU64(vaArea, V12VaLayout::P2A_SRC),
                    sRep, sRep + 24ULL * VA_ONES, sRep + 4ULL * VA_ONES, sRep + 28ULL * VA_ONES);
                WriteVaProg(UbU64(vaArea, V12VaLayout::P2A_DST), work, Pack4Const(0U, 1U, 4U, 5U), 8U, 16U, 24U);
            } else {
                const uint64_t aRep = (reinterpret_cast<uint64_t>(work) >> 5U) * VA_ONES + Pack4Const(0U, 4U, 8U, 12U);
                WriteVa4(UbU64(vaArea, V12VaLayout::I1A_SRC),
                    aRep, aRep + 16ULL * VA_ONES, aRep + 1ULL * VA_ONES, aRep + 17ULL * VA_ONES);
                WriteVaProg(UbU64(vaArea, V12VaLayout::I1A_DST), tmp, Pack4Const(0U, 2U, 1U, 3U), 8U, 20U, 28U);
                WriteVaProg(UbU64(vaArea, V12VaLayout::I1B_DST), tmp, Pack4Const(4U, 6U, 5U, 7U), 8U, 12U, 20U);
                WriteVaProg(UbU64(vaArea, V12VaLayout::I2A_SRC), tmp, Pack4Const(0U, 1U, 2U, 3U), 4U, 8U, 12U);
                const uint64_t r16 = (reinterpret_cast<uint64_t>(tmp) >> 5U) * VA_ONES + Pack4Const(16U, 17U, 18U, 19U);
                WriteVa4(UbU64(vaArea, V12VaLayout::I2B_SRC),
                    r16 + 4ULL * VA_ONES, r16, r16 + 12ULL * VA_ONES, r16 + 8ULL * VA_ONES);
                const uint64_t dRep = (reinterpret_cast<uint64_t>(outBuf0) >> 5U) * VA_ONES + Pack4Const(0U, 8U, 1U, 9U);
                WriteVa4(UbU64(vaArea, V12VaLayout::I2A_DST),
                    dRep, dRep + 2ULL * VA_ONES, dRep + 4ULL * VA_ONES, dRep + 6ULL * VA_ONES);
            }
        }
    }

    SetFlag<HardEvent::S_V>(EVENT_ID3);
    WaitFlag<HardEvent::S_V>(EVENT_ID3);

    if ASCEND_IS_AIV {
        set_vector_mask(0ULL, 0xFFFFULL);
        VaddsVa16(vaArea, V12VaLayout::W3_D1, V12VaLayout::W3_D0, d1Blk);
        VaddsVa16(vaArea, V12VaLayout::IO1,   V12VaLayout::IO0,   static_cast<int16_t>(1));
        if constexpr (IS_DB && (!IS_3BUF || IS_INVERSE)) {
            const int16_t ioDeltaBlk = IS_INVERSE ? inBlk : outBlk;
            VaddsVa16(vaArea, V12VaLayout::IO0 + 32U, V12VaLayout::IO0, ioDeltaBlk);
            VaddsVa16(vaArea, V12VaLayout::IO1 + 32U, V12VaLayout::IO0, static_cast<int16_t>(ioDeltaBlk + 1));
        }

        if constexpr (C_VAL == 1U) {
            const int16_t tmpMinusB16 = static_cast<int16_t>(
                (reinterpret_cast<intptr_t>(tmp) - reinterpret_cast<intptr_t>(b16Buf0)) >> 5);
            VaddsVa16(vaArea, V12VaLayout::C1_TMP0, V12VaLayout::IO0, tmpMinusB16);
            VaddsVa16(vaArea, V12VaLayout::C1_TMP1, V12VaLayout::IO0, static_cast<int16_t>(tmpMinusB16 + 1));
            VaddsVa16(vaArea, V12VaLayout::C1_W1_1, V12VaLayout::C1_W1_0, d1Blk);
        } else if constexpr (C_VAL == 4U) {
            VaddsVa16(vaArea, V12VaLayout::C4_B32_0 + 32U, V12VaLayout::C4_B32_0, static_cast<int16_t>(2));
            VaddsVa16(vaArea, V12VaLayout::C4_W1 + 32U,    V12VaLayout::C4_W1,    static_cast<int16_t>(16));
            if constexpr (IS_DB && (!IS_3BUF || !IS_INVERSE)) {
                const int16_t c4DeltaBlk = IS_INVERSE ? outBlk : inBlk;
                VaddsVa16(vaArea, V12VaLayout::C4_B32_1,       V12VaLayout::C4_B32_0, c4DeltaBlk);
                VaddsVa16(vaArea, V12VaLayout::C4_B32_1 + 32U, V12VaLayout::C4_B32_0, static_cast<int16_t>(c4DeltaBlk + 2));
            }
        } else if constexpr (C_VAL == 16U) {
            if constexpr (!IS_INVERSE) {
                const int16_t tmpMinusIn  = static_cast<int16_t>((reinterpret_cast<intptr_t>(tmp)  - reinterpret_cast<intptr_t>(inBuf0)) >> 5);
                const int16_t workMinusIn = static_cast<int16_t>((reinterpret_cast<intptr_t>(work) - reinterpret_cast<intptr_t>(inBuf0)) >> 5);
                if constexpr (IS_DB) {
                    VaddsVa16(vaArea, V12VaLayout::P1_SRC + 32U, V12VaLayout::P1_SRC, inBlk);
                }
                VaddsVa16(vaArea, V12VaLayout::P1_DST,  V12VaLayout::P1_SRC, tmpMinusIn);
                VaddsVa16(vaArea, V12VaLayout::P2A_DST, V12VaLayout::P1_SRC, workMinusIn);
                VaddsVa16(vaArea, V12VaLayout::P2B_DST, V12VaLayout::P1_SRC, static_cast<int16_t>(workMinusIn + 16));
                VaddsVa16(vaArea, V12VaLayout::P2B_SRC, V12VaLayout::P2A_SRC, static_cast<int16_t>(1));
            } else {
                VaddsVa16(vaArea, V12VaLayout::I1B_SRC, V12VaLayout::I1A_SRC, static_cast<int16_t>(16));
                VaddsVa16(vaArea, V12VaLayout::I2B_DST, V12VaLayout::I2A_DST, static_cast<int16_t>(16));
                if constexpr (IS_DB && !IS_3BUF) {
                    VaddsVa16(vaArea, V12VaLayout::I2A_DST + 32U, V12VaLayout::I2A_DST, outBlk);
                    VaddsVa16(vaArea, V12VaLayout::I2B_DST + 32U, V12VaLayout::I2A_DST, static_cast<int16_t>(outBlk + 16));
                }
            }
        } else if constexpr (C_VAL == 8U) {
            if constexpr (!IS_INVERSE) {
                const int16_t tmpMinusIn = static_cast<int16_t>((reinterpret_cast<intptr_t>(tmp) - reinterpret_cast<intptr_t>(inBuf0)) >> 5);
                if constexpr (IS_DB) {
                    VaddsVa16(vaArea, V12VaLayout::P1_SRC + 32U, V12VaLayout::P1_SRC, inBlk);
                }
                VaddsVa16(vaArea, V12VaLayout::P1_DST,  V12VaLayout::P1_SRC,  tmpMinusIn);
                VaddsVa16(vaArea, V12VaLayout::P2B_SRC, V12VaLayout::P2A_SRC, static_cast<int16_t>(8));
                VaddsVa16(vaArea, V12VaLayout::P2B_DST, V12VaLayout::P2A_DST, static_cast<int16_t>(2));
            } else {
                VaddsVa16(vaArea, V12VaLayout::I1B_SRC, V12VaLayout::I1A_SRC, static_cast<int16_t>(2));
                VaddsVa16(vaArea, V12VaLayout::I2B_DST, V12VaLayout::I2A_DST, static_cast<int16_t>(16));
                if constexpr (IS_DB && !IS_3BUF) {
                    VaddsVa16(vaArea, V12VaLayout::I2A_DST + 32U, V12VaLayout::I2A_DST, outBlk);
                    VaddsVa16(vaArea, V12VaLayout::I2B_DST + 32U, V12VaLayout::I2A_DST, static_cast<int16_t>(outBlk + 16));
                }
            }
        }

        set_vector_mask(~0ULL, ~0ULL);
        pipe_barrier(PIPE_V);
        if constexpr (C_VAL == 32U) {
            if constexpr (!IS_INVERSE) {
                vld_va_reg(VA2, UbU64(vaArea, V12VaLayout::W3_D0), L128);
                vld_va_reg(VA3, UbU64(vaArea, V12VaLayout::W3_D0), H128);
                vld_va_reg(VA6, UbU64(vaArea, V12VaLayout::W3_D1), L128);
                vld_va_reg(VA7, UbU64(vaArea, V12VaLayout::W3_D1), H128);
            } else {
                vld_va_reg(VA0, UbU64(vaArea, V12VaLayout::W3_D0), L128);
                vld_va_reg(VA1, UbU64(vaArea, V12VaLayout::W3_D0), H128);
                vld_va_reg(VA4, UbU64(vaArea, V12VaLayout::W3_D1), L128);
                vld_va_reg(VA5, UbU64(vaArea, V12VaLayout::W3_D1), H128);
            }
        }
    }
}

// The channel permutation has finished reading the input tile at this point.
// Refill it while the vector pipe works on a separate tile and scratch banks.
template <bool INV>
__aicore__ inline void RefillPlaneInput(__ubuf__ uint8_t* in, GM_ADDR next, uint32_t bytes)
{
    if (bytes==0U) { return; }
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    if constexpr (INV) { LoadTinyRaw(in,next,bytes); }
    else { LoadBytesRaw<true>(in,next,bytes); }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
}

template <uint32_t C_VAL, bool IS_INVERSE, bool IS_ONESHOT = false, uint32_t PV_FIXED = 0U, uint32_t VA_OFF_VAL = VA_OFF, bool IS_FULL_TILE = false, bool DUPLEX = false>
__aicore__ inline void ComputeTile(__ubuf__ uint8_t* ub, __ubuf__ uint8_t* curIn,
    __ubuf__ uint8_t* curOut, __ubuf__ uint8_t* work, __ubuf__ uint8_t* tmp,
    uint32_t slot, uint32_t dynPv, uint32_t curGroups, GM_ADDR next=nullptr,
    uint32_t nextBytes=0U, bool outputBusy=false)
{
    const uint32_t pv = (PV_FIXED != 0U) ? PV_FIXED : dynPv;
    __ubuf__ uint8_t* const masks = BPT_UB_ADDR(ub, 0U);
    __ubuf__ uint8_t* const vaArea = BPT_UB_ADDR(ub, VA_OFF_VAL);
    const uint32_t tmpStride = Ceil512(1024U * pv) + 256U;
    const uint32_t d1Off = 1024U * pv;
    const uint8_t b16Reps = static_cast<uint8_t>(2U * pv);

    if constexpr (C_VAL != 1U) {
        uint32_t activePv = pv;
        if constexpr (!IS_FULL_TILE) {
            const uint32_t rawActivePv = (C_VAL == 16U) ? ((curGroups + 3U) >> 2U)
                : ((C_VAL == 8U) ? ((curGroups + 7U) >> 3U) : pv);
            activePv = (rawActivePv < pv) ? rawActivePv : pv;
        }
        const uint8_t b32Reps4 = static_cast<uint8_t>(4U * activePv);
        const uint8_t b32Reps2 = static_cast<uint8_t>(2U * activePv);
        if constexpr (!IS_INVERSE) {
            if constexpr (C_VAL == 4U) {
                __ubuf__ uint64_t* const vaB32 = UbU64(vaArea,
                    (slot == 0U) ? V12VaLayout::C4_B32_0 : V12VaLayout::C4_B32_1);
                __ubuf__ uint64_t* const vaW1  = UbU64(vaArea, V12VaLayout::C4_W1);
                StepB32Channel<4U, false, true, IS_FULL_TILE>(vaB32, vaW1, pv, curGroups);
            } else if constexpr (C_VAL == 16U || C_VAL == 8U) {
                constexpr uint16_t p1DstRep = (C_VAL == 16U) ? 17U : 24U;
                constexpr uint16_t p2SrcRep = (C_VAL == 16U) ? 34U : 48U;
                RunVnchwconvB32Even(UbU64(vaArea, V12VaLayout::P1_DST),
                    UbU64(vaArea, V12VaLayout::P1_SRC) + (slot * 4U),
                    b32Reps4, p1DstRep, 16U);
                if ASCEND_IS_AIV {
                    pipe_barrier(PIPE_V);
                }
                RunVnchwconvB32Pair(
                    UbU64(vaArea, V12VaLayout::P2A_DST), UbU64(vaArea, V12VaLayout::P2A_SRC),
                    UbU64(vaArea, V12VaLayout::P2B_DST), UbU64(vaArea, V12VaLayout::P2B_SRC),
                    b32Reps2, 32U, p2SrcRep);
                if ASCEND_IS_AIV {
                    pipe_barrier(PIPE_V);
                }
            }
            if constexpr (DUPLEX) { RefillPlaneInput<false>(curIn,next,nextBytes); }
            __ubuf__ uint8_t* const stg1Src = (C_VAL == 32U) ? curIn : work;
            StockhamStageFwd(work, stg1Src, tmp, tmpStride, UbI16(masks, OFF_M55), UbI16(masks, OFF_MAA), 1U, pv);
            StockhamStageFwd(work, work,    tmp, tmpStride, UbI16(masks, OFF_M33), UbI16(masks, OFF_MCC), 2U, pv);
            StockhamStageFwd(work, work,    tmp, tmpStride, UbI16(masks, OFF_M0F), UbI16(masks, OFF_MF0), 4U, pv);
            StockhamStage4FwdB16(work, work + d1Off, work, tmp, tmpStride, masks, pv);
            if constexpr (DUPLEX) { if (outputBusy) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID2); } }
            if ASCEND_IS_AIV {
                __ubuf__ uint64_t* const vo0 = UbU64(vaArea, V12VaLayout::IO0) + (slot * 4U);
                __ubuf__ uint64_t* const vo1 = UbU64(vaArea, V12VaLayout::IO1) + (slot * 4U);
                vld_va_reg(VA0, vo0, L128);
                vld_va_reg(VA1, vo0, H128);
                vld_va_reg(VA4, vo1, L128);
                vld_va_reg(VA5, vo1, H128);
                if constexpr (C_VAL != 32U) {
                    vld_va_reg(VA2, UbU64(vaArea, V12VaLayout::W3_D0), L128);
                    vld_va_reg(VA3, UbU64(vaArea, V12VaLayout::W3_D0), H128);
                    vld_va_reg(VA6, UbU64(vaArea, V12VaLayout::W3_D1), L128);
                    vld_va_reg(VA7, UbU64(vaArea, V12VaLayout::W3_D1), H128);
                }
                scatter_vnchwconv_b16(VA0, VA2, b16Reps, 32U, 2U);
                scatter_vnchwconv_b16(VA4, VA6, b16Reps, 32U, 2U);
                if constexpr (C_VAL == 4U) {
                    pipe_barrier(PIPE_V);
                }
            }
        } else {
            if ASCEND_IS_AIV {
                if constexpr (C_VAL != 32U) {
                    vld_va_reg(VA0, UbU64(vaArea, V12VaLayout::W3_D0), L128);
                    vld_va_reg(VA1, UbU64(vaArea, V12VaLayout::W3_D0), H128);
                    vld_va_reg(VA4, UbU64(vaArea, V12VaLayout::W3_D1), L128);
                    vld_va_reg(VA5, UbU64(vaArea, V12VaLayout::W3_D1), H128);
                }
                __ubuf__ uint64_t* const vi0 = UbU64(vaArea, V12VaLayout::IO0) + (slot * 4U);
                __ubuf__ uint64_t* const vi1 = UbU64(vaArea, V12VaLayout::IO1) + (slot * 4U);
                vld_va_reg(VA2, vi0, L128);
                vld_va_reg(VA3, vi0, H128);
                vld_va_reg(VA6, vi1, L128);
                vld_va_reg(VA7, vi1, H128);
                scatter_vnchwconv_b16(VA0, VA2, b16Reps, 2U, 32U);
                scatter_vnchwconv_b16(VA4, VA6, b16Reps, 2U, 32U);
                pipe_barrier(PIPE_V);
            }
            if constexpr (DUPLEX) { RefillPlaneInput<true>(curIn,next,nextBytes); }
            StockhamStage4InvB16(work, work, work + d1Off, tmp, tmpStride, masks, pv);
            if constexpr (C_VAL==4U || C_VAL==8U || C_VAL==16U) {
                auto mid=tmp+2U*tmpStride;
                // Input planes are dead once b16 unpacking is complete. Reuse
                // their tile and the upper half of scratch as distinct outputs.
                auto saved=DUPLEX ? BPT_UB_ADDR(ub,98304U) : curIn;
                DeltaStage<true,4U>(saved,work,tmp,UbI16(masks,OFF_M0F),pv);
                DeltaStage<true,2U>(mid,saved,tmp,UbI16(masks,OFF_M33),pv);
                DeltaStage<true,1U>(work,mid,tmp,UbI16(masks,OFF_M55),pv);
            } else {
                StockhamStageInv(work, work, tmp, tmpStride, UbI16(masks, OFF_M0F), UbI16(masks, OFF_MF0), 4U, pv);
                StockhamStageInv(work, work, tmp, tmpStride, UbI16(masks, OFF_M33), UbI16(masks, OFF_MCC), 2U, pv);
                __ubuf__ uint8_t* const stg1Dst = (C_VAL == 32U) ? curOut : work;
                StockhamStageInv<(C_VAL != 32U)>(stg1Dst, work, tmp, tmpStride, UbI16(masks, OFF_M55), UbI16(masks, OFF_MAA), 1U, pv);
            }
            if constexpr (DUPLEX) { if (outputBusy) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID2); } }
            if constexpr (C_VAL == 4U) {
                __ubuf__ uint64_t* const vaB32 = UbU64(vaArea,
                    (slot == 0U) ? V12VaLayout::C4_B32_0 : V12VaLayout::C4_B32_1);
                __ubuf__ uint64_t* const vaW1  = UbU64(vaArea, V12VaLayout::C4_W1);
                StepB32Channel<4U, true, true, IS_FULL_TILE>(vaB32, vaW1, pv, curGroups);
            } else if constexpr (C_VAL == 16U || C_VAL == 8U) {
                RunVnchwconvB32Pair(
                    UbU64(vaArea, V12VaLayout::I1A_DST), UbU64(vaArea, V12VaLayout::I1A_SRC),
                    UbU64(vaArea, V12VaLayout::I1B_DST), UbU64(vaArea, V12VaLayout::I1B_SRC),
                    b32Reps2, 32U, 32U);
                if ASCEND_IS_AIV {
                    pipe_barrier(PIPE_V);
                }
                const uint32_t slotOff = slot * 4U;
                RunVnchwconvB32Pair(
                    UbU64(vaArea, V12VaLayout::I2A_DST) + slotOff, UbU64(vaArea, V12VaLayout::I2A_SRC),
                    UbU64(vaArea, V12VaLayout::I2B_DST) + slotOff, UbU64(vaArea, V12VaLayout::I2B_SRC),
                    b32Reps2, 32U, 32U);
            }
        }
        return;
    }

    // C_VAL == 1U
    __ubuf__ uint8_t* const s1Tmp = work + 2048U * pv;
    if constexpr (!IS_INVERSE) {
        StockhamStage4FwdB16(work, work + d1Off, curIn, tmp, tmpStride, masks, pv);
        if ASCEND_IS_AIV {
            vld_va_reg(VA0, UbU64(vaArea, V12VaLayout::C1_TMP0), L128);
            vld_va_reg(VA1, UbU64(vaArea, V12VaLayout::C1_TMP0), H128);
            vld_va_reg(VA4, UbU64(vaArea, V12VaLayout::C1_TMP1), L128);
            vld_va_reg(VA5, UbU64(vaArea, V12VaLayout::C1_TMP1), H128);
            vld_va_reg(VA2, UbU64(vaArea, V12VaLayout::C1_W1_0), L128);
            vld_va_reg(VA3, UbU64(vaArea, V12VaLayout::C1_W1_0), H128);
            vld_va_reg(VA6, UbU64(vaArea, V12VaLayout::C1_W1_1), L128);
            vld_va_reg(VA7, UbU64(vaArea, V12VaLayout::C1_W1_1), H128);
            scatter_vnchwconv_b16(VA0, VA2, b16Reps, 32U, 16U);
            scatter_vnchwconv_b16(VA4, VA6, b16Reps, 32U, 16U);
            pipe_barrier(PIPE_V);
        }
        StockhamStageFwd(work, tmp,  s1Tmp, tmpStride, UbI16(masks, OFF_M55), UbI16(masks, OFF_MAA), 1U, pv);
        StockhamStageFwd(work, work, tmp,   tmpStride, UbI16(masks, OFF_M33), UbI16(masks, OFF_MCC), 2U, pv);
        StockhamStageFwd(work, work, tmp,   tmpStride, UbI16(masks, OFF_M0F), UbI16(masks, OFF_MF0), 4U, pv);
        StockhamStage4FwdB16(work, work + d1Off, work, tmp, tmpStride, masks, pv);
        if ASCEND_IS_AIV {
            __ubuf__ uint64_t* const vo0 = UbU64(vaArea, V12VaLayout::IO0) + (slot * 4U);
            __ubuf__ uint64_t* const vo1 = UbU64(vaArea, V12VaLayout::IO1) + (slot * 4U);
            vld_va_reg(VA0, vo0, L128);
            vld_va_reg(VA1, vo0, H128);
            vld_va_reg(VA4, vo1, L128);
            vld_va_reg(VA5, vo1, H128);
            vld_va_reg(VA2, UbU64(vaArea, V12VaLayout::W3_D0), L128);
            vld_va_reg(VA3, UbU64(vaArea, V12VaLayout::W3_D0), H128);
            vld_va_reg(VA6, UbU64(vaArea, V12VaLayout::W3_D1), L128);
            vld_va_reg(VA7, UbU64(vaArea, V12VaLayout::W3_D1), H128);
            scatter_vnchwconv_b16(VA0, VA2, b16Reps, 32U, 2U);
            scatter_vnchwconv_b16(VA4, VA6, b16Reps, 32U, 2U);
        }
    } else {
        if ASCEND_IS_AIV {
            __ubuf__ uint64_t* const vi0 = UbU64(vaArea, V12VaLayout::IO0) + (slot * 4U);
            __ubuf__ uint64_t* const vi1 = UbU64(vaArea, V12VaLayout::IO1) + (slot * 4U);
            vld_va_reg(VA0, UbU64(vaArea, V12VaLayout::W3_D0), L128);
            vld_va_reg(VA1, UbU64(vaArea, V12VaLayout::W3_D0), H128);
            vld_va_reg(VA4, UbU64(vaArea, V12VaLayout::W3_D1), L128);
            vld_va_reg(VA5, UbU64(vaArea, V12VaLayout::W3_D1), H128);
            vld_va_reg(VA2, vi0, L128);
            vld_va_reg(VA3, vi0, H128);
            vld_va_reg(VA6, vi1, L128);
            vld_va_reg(VA7, vi1, H128);
            scatter_vnchwconv_b16(VA0, VA2, b16Reps, 2U, 32U);
            scatter_vnchwconv_b16(VA4, VA6, b16Reps, 2U, 32U);
            pipe_barrier(PIPE_V);
        }
        StockhamStage4InvB16(work, work, work + d1Off, tmp, tmpStride, masks, pv);
        StockhamStageInv(work, work, tmp,   tmpStride, UbI16(masks, OFF_M0F), UbI16(masks, OFF_MF0), 4U, pv);
        StockhamStageInv(work, work, tmp,   tmpStride, UbI16(masks, OFF_M33), UbI16(masks, OFF_MCC), 2U, pv);
        StockhamStageInv(tmp,  work, s1Tmp, tmpStride, UbI16(masks, OFF_M55), UbI16(masks, OFF_MAA), 1U, pv);
        if ASCEND_IS_AIV {
            vld_va_reg(VA0, UbU64(vaArea, V12VaLayout::C1_W1_0), L128);
            vld_va_reg(VA1, UbU64(vaArea, V12VaLayout::C1_W1_0), H128);
            vld_va_reg(VA4, UbU64(vaArea, V12VaLayout::C1_W1_1), L128);
            vld_va_reg(VA5, UbU64(vaArea, V12VaLayout::C1_W1_1), H128);
            vld_va_reg(VA2, UbU64(vaArea, V12VaLayout::C1_TMP0), L128);
            vld_va_reg(VA3, UbU64(vaArea, V12VaLayout::C1_TMP0), H128);
            vld_va_reg(VA6, UbU64(vaArea, V12VaLayout::C1_TMP1), L128);
            vld_va_reg(VA7, UbU64(vaArea, V12VaLayout::C1_TMP1), H128);
            scatter_vnchwconv_b16(VA0, VA2, b16Reps, 16U, 32U);
            scatter_vnchwconv_b16(VA4, VA6, b16Reps, 16U, 32U);
            pipe_barrier(PIPE_V);
        }
        StockhamStage4InvB16<false>(curOut, work, work + d1Off, tmp, tmpStride, masks, pv);
    }
}

template <uint32_t C_VAL, bool IS_INVERSE, bool SPLIT = false>
__aicore__ inline void ComputeOneShot(__ubuf__ uint8_t* masks, __ubuf__ uint8_t* ioBuf,
    __ubuf__ uint8_t* work, __ubuf__ uint8_t* tmp, uint32_t pv, uint32_t curGroups)
{
    const uint32_t tmpStride = Ceil512(1024U * pv) + 256U;
    const uint32_t d1Off = 1024U * pv;
    const uint8_t b16Reps = static_cast<uint8_t>(2U * pv);

    if constexpr (C_VAL != 1U) {
        const uint32_t rawActivePv = (C_VAL == 16U) ? ((curGroups + 3U) >> 2U)
            : ((C_VAL == 8U) ? ((curGroups + 7U) >> 3U) : pv);
        const uint32_t activePv = (rawActivePv < pv) ? rawActivePv : pv;
        const uint8_t b32Reps4 = static_cast<uint8_t>(4U * activePv);
        const uint8_t b32Reps2 = static_cast<uint8_t>(2U * activePv);

        if constexpr (!IS_INVERSE) {
            if constexpr (C_VAL == 4U) {
                if ASCEND_IS_AIV {
                    const uint32_t S = 2U * pv;
                    const uint32_t activeRaw = (curGroups + 7U) >> 3U;
                    const uint32_t activeS = (activeRaw < S) ? activeRaw : S;
                    const uint8_t reps = static_cast<uint8_t>(activeS);
                    const uint16_t st = (reps == 1U) ? 0U : 32U;
                    scatter_vnchwconv_b32(VA0, VA2, reps, st, st);
                    scatter_vnchwconv_b32(VA4, VA6, reps, st, st);
                    pipe_barrier(PIPE_V);
                }
            } else if constexpr (C_VAL == 16U || C_VAL == 8U) {
                constexpr uint16_t p1DstRep = (C_VAL == 16U) ? 17U : 24U;
                constexpr uint16_t p2SrcRep = (C_VAL == 16U) ? 34U : 48U;
                if ASCEND_IS_AIV {
                    const uint16_t dr = (b32Reps4 == 1U) ? 0U : p1DstRep;
                    const uint16_t sr = (b32Reps4 == 1U) ? 0U : 16U;
                    scatter_vnchwconv_b32(VA0, VA2, b32Reps4, dr, sr);
                    pipe_barrier(PIPE_V);
                }
                if constexpr (C_VAL == 16U) {
                    SetVa16Stride<VA0, VA1>(work, 32U);
                    SetVa16Stride<VA4, VA5>(work + 512U, 32U);
                    SetVa16Raw<VA2, VA3>(tmp,       0U, 2U, 4U, 6U, 17U, 19U, 21U, 23U, 8U, 10U, 12U, 14U, 25U, 27U, 29U, 31U);
                    SetVa16Raw<VA6, VA7>(tmp + 32U, 0U, 2U, 4U, 6U, 17U, 19U, 21U, 23U, 8U, 10U, 12U, 14U, 25U, 27U, 29U, 31U);
                } else {
                    SetVa16Raw<VA0, VA1>(work,       0U, 1U, 4U, 5U, 8U, 9U, 12U, 13U, 16U, 17U, 20U, 21U, 24U, 25U, 28U, 29U);
                    SetVa16Raw<VA4, VA5>(work + 64U, 0U, 1U, 4U, 5U, 8U, 9U, 12U, 13U, 16U, 17U, 20U, 21U, 24U, 25U, 28U, 29U);
                    SetVa16Raw<VA2, VA3>(tmp,        0U, 2U, 1U, 3U, 24U, 26U, 25U, 27U, 4U, 6U, 5U, 7U, 28U, 30U, 29U, 31U);
                    SetVa16Raw<VA6, VA7>(tmp + 256U, 0U, 2U, 1U, 3U, 24U, 26U, 25U, 27U, 4U, 6U, 5U, 7U, 28U, 30U, 29U, 31U);
                }
                if ASCEND_IS_AIV {
                    const uint16_t dr2 = (b32Reps2 == 1U) ? 0U : 32U;
                    const uint16_t sr2 = (b32Reps2 == 1U) ? 0U : p2SrcRep;
                    scatter_vnchwconv_b32(VA0, VA2, b32Reps2, dr2, sr2);
                    scatter_vnchwconv_b32(VA4, VA6, b32Reps2, dr2, sr2);
                    pipe_barrier(PIPE_V);
                }
            }
            __ubuf__ uint8_t* const stg1Src = (C_VAL == 32U) ? ioBuf : work;
            StockhamStageFwd<SPLIT>(work, stg1Src, tmp, tmpStride, UbI16(masks, OFF_M55), UbI16(masks, OFF_MAA), 1U, pv);
            StockhamStageFwd<SPLIT>(work, work,    tmp, tmpStride, UbI16(masks, OFF_M33), UbI16(masks, OFF_MCC), 2U, pv);
            StockhamStageFwd<SPLIT>(work, work,    tmp, tmpStride, UbI16(masks, OFF_M0F), UbI16(masks, OFF_MF0), 4U, pv);
            StockhamStage4FwdB16<SPLIT>(work, work + d1Off, work, tmp, tmpStride, masks, pv);
            if constexpr (C_VAL != 32U) {
                SetVaOneShotB16<false>(SPLIT ? tmp : ioBuf, work, pv);
            }
            if ASCEND_IS_AIV {
                scatter_vnchwconv_b16(VA0, VA2, b16Reps, 32U, 2U);
                scatter_vnchwconv_b16(VA4, VA6, b16Reps, 32U, 2U);
            }
        } else {
            if ASCEND_IS_AIV {
                scatter_vnchwconv_b16(VA0, VA2, b16Reps, 2U, 32U);
                scatter_vnchwconv_b16(VA4, VA6, b16Reps, 2U, 32U);
                pipe_barrier(PIPE_V);
            }
            StockhamStage4InvB16<true,SPLIT>(work, work, work + d1Off, tmp, tmpStride, masks, pv);
            if constexpr (SPLIT) {
                StockhamStageInv<true,true>(work,work,tmp,tmpStride,UbI16(masks,OFF_M0F),UbI16(masks,OFF_MF0),4U,pv);
                StockhamStageInv<true,true>(work,work,tmp,tmpStride,UbI16(masks,OFF_M33),UbI16(masks,OFF_MCC),2U,pv);
                StockhamStageInv<(C_VAL!=32U),true>(work,work,tmp,tmpStride,UbI16(masks,OFF_M55),UbI16(masks,OFF_MAA),1U,pv);
            } else if constexpr (C_VAL==4U || C_VAL==8U || C_VAL==16U) {
                auto mid=tmp+2U*tmpStride;
                // Input planes are dead once b16 unpacking is complete. Reuse
                // their tile and the upper half of scratch as distinct outputs.
                DeltaStage<true,4U>(ioBuf,work,tmp,UbI16(masks,OFF_M0F),pv);
                DeltaStage<true,2U>(mid,ioBuf,tmp,UbI16(masks,OFF_M33),pv);
                DeltaStage<true,1U>(work,mid,tmp,UbI16(masks,OFF_M55),pv);
            } else {
                StockhamStageInv(work, work, tmp, tmpStride, UbI16(masks, OFF_M0F), UbI16(masks, OFF_MF0), 4U, pv);
                StockhamStageInv(work, work, tmp, tmpStride, UbI16(masks, OFF_M33), UbI16(masks, OFF_MCC), 2U, pv);
                __ubuf__ uint8_t* const stg1Dst = (C_VAL == 32U) ? ioBuf : work;
                StockhamStageInv<(C_VAL != 32U)>(stg1Dst, work, tmp, tmpStride, UbI16(masks, OFF_M55), UbI16(masks, OFF_MAA), 1U, pv);
            }
            if constexpr (C_VAL == 4U) {
                SetVa16Raw<VA0, VA1>(ioBuf,       0U, 1U, 4U, 5U, 8U, 9U, 12U, 13U, 16U, 17U, 20U, 21U, 24U, 25U, 28U, 29U);
                SetVa16Raw<VA4, VA5>(ioBuf + 64U, 0U, 1U, 4U, 5U, 8U, 9U, 12U, 13U, 16U, 17U, 20U, 21U, 24U, 25U, 28U, 29U);
                SetVa16Stride<VA2, VA3>(work,        32U);
                SetVa16Stride<VA6, VA7>(work + 512U, 32U);
                if ASCEND_IS_AIV {
                    const uint32_t S = 2U * pv;
                    const uint32_t activeRaw = (curGroups + 7U) >> 3U;
                    const uint32_t activeS = (activeRaw < S) ? activeRaw : S;
                    const uint8_t reps = static_cast<uint8_t>(activeS);
                    const uint16_t st = (reps == 1U) ? 0U : 32U;
                    scatter_vnchwconv_b32(VA0, VA2, reps, st, st);
                    scatter_vnchwconv_b32(VA4, VA6, reps, st, st);
                }
            } else if constexpr (C_VAL == 16U) {
                SetVa16Raw<VA0, VA1>(tmp,  0U, 4U, 1U, 5U, 2U, 6U, 3U, 7U, 8U, 12U, 9U, 13U, 10U, 14U, 11U, 15U);
                SetVa16Raw<VA2, VA3>(work, 0U, 2U, 4U, 6U, 8U, 10U, 12U, 14U, 1U, 3U, 5U, 7U, 9U, 11U, 13U, 15U);
                if ASCEND_IS_AIV {
                    const uint16_t dr1 = (b32Reps4 == 1U) ? 0U : 24U;
                    const uint16_t sr1 = (b32Reps4 == 1U) ? 0U : 16U;
                    scatter_vnchwconv_b32(VA0, VA2, b32Reps4, dr1, sr1);
                    pipe_barrier(PIPE_V);
                }
                SetVa16Raw<VA0, VA1>(ioBuf,        0U, 8U, 1U, 9U, 2U, 10U, 3U, 11U, 4U, 12U, 5U, 13U, 6U, 14U, 7U, 15U);
                SetVa16Raw<VA4, VA5>(ioBuf + 512U, 0U, 8U, 1U, 9U, 2U, 10U, 3U, 11U, 4U, 12U, 5U, 13U, 6U, 14U, 7U, 15U);
                SetVa16Raw<VA2, VA3>(tmp,          0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U, 24U, 25U, 26U, 27U, 28U, 29U, 30U, 31U);
                SetVa16Raw<VA6, VA7>(tmp + 256U,   0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U, 24U, 25U, 26U, 27U, 28U, 29U, 30U, 31U);
                if ASCEND_IS_AIV {
                    const uint16_t dr2 = (b32Reps2 == 1U) ? 0U : 32U;
                    const uint16_t sr2 = (b32Reps2 == 1U) ? 0U : 48U;
                    scatter_vnchwconv_b32(VA0, VA2, b32Reps2, dr2, sr2);
                    scatter_vnchwconv_b32(VA4, VA6, b32Reps2, dr2, sr2);
                }
            } else if constexpr (C_VAL == 8U) {
                SetVa16Raw<VA0, VA1>(tmp,        0U, 2U, 1U, 3U, 8U, 10U, 9U, 11U, 20U, 22U, 21U, 23U, 28U, 30U, 29U, 31U);
                SetVa16Raw<VA4, VA5>(tmp,        4U, 6U, 5U, 7U, 12U, 14U, 13U, 15U, 16U, 18U, 17U, 19U, 24U, 26U, 25U, 27U);
                SetVa16Raw<VA2, VA3>(work,       0U, 4U, 8U, 12U, 16U, 20U, 24U, 28U, 1U, 5U, 9U, 13U, 17U, 21U, 25U, 29U);
                SetVa16Raw<VA6, VA7>(work + 64U, 0U, 4U, 8U, 12U, 16U, 20U, 24U, 28U, 1U, 5U, 9U, 13U, 17U, 21U, 25U, 29U);
                if ASCEND_IS_AIV {
                    const uint16_t st = (b32Reps2 == 1U) ? 0U : 32U;
                    scatter_vnchwconv_b32(VA0, VA2, b32Reps2, st, st);
                    scatter_vnchwconv_b32(VA4, VA6, b32Reps2, st, st);
                    pipe_barrier(PIPE_V);
                }
                SetVa16Raw<VA0, VA1>(ioBuf,        0U, 8U, 1U, 9U, 2U, 10U, 3U, 11U, 4U, 12U, 5U, 13U, 6U, 14U, 7U, 15U);
                SetVa16Raw<VA4, VA5>(ioBuf + 512U, 0U, 8U, 1U, 9U, 2U, 10U, 3U, 11U, 4U, 12U, 5U, 13U, 6U, 14U, 7U, 15U);
                SetVa16Stride<VA2, VA3>(tmp, 32U);
                SetVa16Raw<VA6, VA7>(tmp, 20U, 21U, 22U, 23U, 16U, 17U, 18U, 19U, 28U, 29U, 30U, 31U, 24U, 25U, 26U, 27U);
                if ASCEND_IS_AIV {
                    const uint16_t st = (b32Reps2 == 1U) ? 0U : 32U;
                    scatter_vnchwconv_b32(VA0, VA2, b32Reps2, st, st);
                    scatter_vnchwconv_b32(VA4, VA6, b32Reps2, st, st);
                }
            }
        }
        return;
    }

    // C_VAL == 1U
    if constexpr (!IS_INVERSE) {
        StockhamStage4FwdB16(work, work + d1Off, ioBuf, tmp, tmpStride, masks, pv);
        if ASCEND_IS_AIV {
            scatter_vnchwconv_b16(VA0, VA2, b16Reps, 32U, 16U);
            scatter_vnchwconv_b16(VA4, VA6, b16Reps, 32U, 16U);
            pipe_barrier(PIPE_V);
        }
        StockhamStageFwd(work, tmp,  ioBuf, tmpStride, UbI16(masks, OFF_M55), UbI16(masks, OFF_MAA), 1U, pv);
        StockhamStageFwd(work, work, tmp,   tmpStride, UbI16(masks, OFF_M33), UbI16(masks, OFF_MCC), 2U, pv);
        StockhamStageFwd(work, work, tmp,   tmpStride, UbI16(masks, OFF_M0F), UbI16(masks, OFF_MF0), 4U, pv);
        StockhamStage4FwdB16(work, work + d1Off, work, tmp, tmpStride, masks, pv);
        SetVaOneShotB16<false>(ioBuf, work, pv);
        if ASCEND_IS_AIV {
            scatter_vnchwconv_b16(VA0, VA2, b16Reps, 32U, 2U);
            scatter_vnchwconv_b16(VA4, VA6, b16Reps, 32U, 2U);
        }
    } else {
        if ASCEND_IS_AIV {
            scatter_vnchwconv_b16(VA0, VA2, b16Reps, 2U, 32U);
            scatter_vnchwconv_b16(VA4, VA6, b16Reps, 2U, 32U);
            pipe_barrier(PIPE_V);
        }
        StockhamStage4InvB16(work, work, work + d1Off, tmp, tmpStride, masks, pv);
        StockhamStageInv(work, work, tmp,   tmpStride, UbI16(masks, OFF_M0F), UbI16(masks, OFF_MF0), 4U, pv);
        StockhamStageInv(work, work, tmp,   tmpStride, UbI16(masks, OFF_M33), UbI16(masks, OFF_MCC), 2U, pv);
        StockhamStageInv(tmp,  work, ioBuf, tmpStride, UbI16(masks, OFF_M55), UbI16(masks, OFF_MAA), 1U, pv);
        SetVa16Stride<VA0, VA1>(work,         32U);
        SetVa16Stride<VA4, VA5>(work + d1Off, 32U);
        SetVa16Stride<VA2, VA3>(tmp,          64U);
        SetVa16Stride<VA6, VA7>(tmp + 32U,    64U);
        if ASCEND_IS_AIV {
            scatter_vnchwconv_b16(VA0, VA2, b16Reps, 16U, 32U);
            scatter_vnchwconv_b16(VA4, VA6, b16Reps, 16U, 32U);
            pipe_barrier(PIPE_V);
        }
        StockhamStage4InvB16<false>(ioBuf, work, work + d1Off, tmp, tmpStride, masks, pv);
    }
}

// ============================================================================
// Split Vector Entry Points (MOVEVA OneShot, 2-Buf Bank-0 IO, & 3-Buf Bank-0)
// ============================================================================
// A wide OneShot reuses memory across three non-overlapping phases. The
// packed row matrix stays in A. Each pair of half-tile temporaries lives in a
// different 64-KiB UB bank; B may span into the last bank during the preceding
// or following channel permutation, but never during the bit exchanges.
template <uint32_t C, bool INV, uint32_t FIXED_PV>
__aicore__ inline void WideOneShotSlice(GM_ADDR x, GM_ADDR y, uint32_t groups, uint32_t rows, uint32_t dynPv)
{
    static_assert(C==4U || C==8U || C==16U || C==32U,"multi-channel wide tile");
    static_assert(FIXED_PV==0U || FIXED_PV<=29U,"wide tile size");
    static_assert(4096U+29U*2048U<=65536U && 131072U+29U*2048U+256U<=UB_SAFE_LIMIT,"wide bank layout");
    const uint32_t pv=FIXED_PV ? FIXED_PV : dynPv;
    UbArena<UB_SAFE_LIMIT> arena; auto ub=arena.GetPtrOneShot();
    auto masks=BPT_UB_ADDR(ub,0U), work=BPT_UB_ADDR(ub,4096U), tmp=BPT_UB_ADDR(ub,65536U);
    auto logicalIO=C==4U ? tmp : work;
    auto in=INV ? tmp : logicalIO; auto out=INV ? logicalIO : tmp;
    const uint32_t full=groups*(32U*C), valid=rows*C;
    LoadBytesRaw<!INV>(in,x,INV?full:valid); SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    constexpr bool permInverse=INV && C!=4U;
    InitVecMasks(masks); PreloadVaOneShot<C,permInverse>((permInverse || C==32U)?tmp:logicalIO,work,tmp,pv);
    if constexpr (!INV && C==32U) { if ASCEND_IS_AIV {pipe_barrier(PIPE_V);} }
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if constexpr (!INV) { const uint32_t padded=(valid+31U)&~31U; if(padded<full) {ZeroUbTailVec<C>(in,padded,full,EVENT_ID0);} }
    ComputeOneShot<C,permInverse,true>(masks,logicalIO,work,tmp,pv,groups);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    StoreTinyRaw(y,out,INV?valid:full);
}

template <uint32_t C, uint32_t P>
__aicore__ inline void SetupQuartetTables(__ubuf__ uint8_t* va, __ubuf__ uint8_t* in,
    __ubuf__ uint8_t* work, __ubuf__ uint8_t* out, uint32_t runtimePv=0U)
{
    const uint32_t pitch=P ? P : runtimePv;
    constexpr uint32_t K=C/4U,L=8U/K,F=4U*K, inPad=C==16U ? 2U : 0U, outPad=C==16U ? 1U : 0U;
    if ASCEND_IS_AIV {
        const uint32_t wb=static_cast<uint32_t>(reinterpret_cast<uint64_t>(work)>>5U);
        const uint32_t ib=static_cast<uint32_t>(reinterpret_cast<uint64_t>(in)>>5U);
        const uint32_t ob=static_cast<uint32_t>(reinterpret_cast<uint64_t>(out)>>5U);
        #pragma unroll
        for (uint32_t j=0;j<4U;++j) {
            uint64_t wd=0,rd=0,wo=0,ro=0;
            #pragma unroll
            for (uint32_t z=0;z<4U;++z) {
                const uint32_t i=4U*j+z,shift=16U*z;
                wd|=static_cast<uint64_t>(wb+(i>>1)+8U*(i&1U))<<shift;
                rd|=static_cast<uint64_t>(ib+(C+inPad)*(i&7U)+(i>>3))<<shift;
                wo|=static_cast<uint64_t>(ob+(i>>1)*(C+outPad)+(i&1U)*(C/2U))<<shift;
                ro|=static_cast<uint64_t>(wb+(i/(2U*K))*(4U*pitch)+(i&1U)+2U*((i>>1)&(K-1U)))<<shift;
            }
            UbU64(va,0U)[j]=wd;UbU64(va,32U)[j]=rd;
            UbU64(va,F*32U)[j]=wo;UbU64(va,(F+1U)*32U)[j]=ro;
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID3); WaitFlag<HardEvent::S_V>(EVENT_ID3);
    if ASCEND_IS_AIV {
        set_vector_mask(0ULL,0xffffULL);
        #pragma unroll
        for(uint32_t k=0;k<K;++k) {
            const uint32_t o=k*128U;
            if(k!=0U) {VaddsVa16(va,o,0U,32U*k);VaddsVa16(va,o+32U,32U,4U*k);}
            VaddsVa16(va,o+64U,0U,32U*k+16U); VaddsVa16(va,o+96U,32U,4U*k+2U);
        }
        #pragma unroll
        for(uint32_t phase=1;phase<2U*K;++phase) {
            VaddsVa16(va,(F+2U*phase)*32U,F*32U,phase);
            VaddsVa16(va,(F+2U*phase+1U)*32U,(F+1U)*32U,phase*L*4U*pitch);
        }
        set_vector_mask(~0ULL,~0ULL);pipe_barrier(PIPE_V);
    }
}

// Pair adjacent b16 phases so both sets of VA registers are ready before
// either scatter issues. No data/address table or GM transfer is changed.
__aicore__ inline void ScatterQuartetPair(__ubuf__ uint64_t* d0,__ubuf__ uint64_t* s0,
    __ubuf__ uint64_t* d1,__ubuf__ uint64_t* s1,uint8_t reps,uint16_t ds,uint16_t ss)
{
    if ASCEND_IS_AIV {
        vld_va_reg(VA0,d0,L128);vld_va_reg(VA1,d0,H128);vld_va_reg(VA2,s0,L128);vld_va_reg(VA3,s0,H128);
        vld_va_reg(VA4,d1,L128);vld_va_reg(VA5,d1,H128);vld_va_reg(VA6,s1,L128);vld_va_reg(VA7,s1,H128);
        scatter_vnchwconv_b16(VA0,VA2,reps,ds,ss);scatter_vnchwconv_b16(VA4,VA6,reps,ds,ss);
    }
}

template <uint32_t C>
__aicore__ inline void LoadQuartetInput(__ubuf__ uint8_t* dst, GM_ADDR src, uint32_t bytes);
template <uint32_t C>
__aicore__ inline void StoreQuartetOutput(GM_ADDR dst, __ubuf__ uint8_t* src, uint32_t bytes);

// Rectangular inverse for an entire resident shard. Input, temporary channel
// packing, and output have disjoint live ranges, so the first temporary bank
// can be reused without an extra GM transfer. The address table is above both
// temporary banks even at the widest supported 29-PV geometry.
template <uint32_t C, uint32_t PC>
__aicore__ inline void QuartetResidentImpl(GM_ADDR x, GM_ADDR y, uint32_t groups, uint32_t rows, uint32_t dynPv)
{
    static_assert(C==8U || C==16U,"resident rectangular inverse");
    constexpr uint32_t K=C/4U, F=4U*K, inPad=C==16U ? 2U : 0U, outPad=C==16U ? 1U : 0U;
    const uint32_t pv=PC?PC:dynPv,batches=(groups+7U)/8U;
    const uint32_t h=1024U*pv,ts=h+256U;
    static_assert(4096U+30U*2048U<=65536U && 131072U+30U*2048U+256U<=193536U && 193536U+1024U<=UB_SAFE_LIMIT,"quartet wide layout");
    UbArena<UB_SAFE_LIMIT> arena; auto ub=arena.GetPtrOneShot();
    auto masks=BPT_UB_ADDR(ub,0U), work=BPT_UB_ADDR(ub,4096U), io=BPT_UB_ADDR(ub,65536U), va=BPT_UB_ADDR(ub,193536U);
    LoadQuartetInput<C>(io,x,groups*(32U*C));SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    InitVecMasks(masks); SetupQuartetTables<C,PC>(va,io,work,io,pv);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    #pragma unroll
    for(uint32_t k=0;k<K;++k) {
        const uint32_t off=128U*k;
        RunVnchwconvB32Pair(UbU64(va,off),UbU64(va,off+32U),UbU64(va,off+64U),UbU64(va,off+96U),
            static_cast<uint8_t>(batches),32U*K,8U*(C+inPad));
    }
    if ASCEND_IS_AIV {pipe_barrier(PIPE_V);}
    StockhamStageFwd<true>(work,work,io,ts,UbI16(masks,OFF_M55),UbI16(masks,OFF_MAA),1U,pv);
    StockhamStageFwd<true>(work,work,io,ts,UbI16(masks,OFF_M33),UbI16(masks,OFF_MCC),2U,pv);
    StockhamStageFwd<true>(work,work,io,ts,UbI16(masks,OFF_M0F),UbI16(masks,OFF_MF0),4U,pv);
    StockhamStage4FwdB16<true>(work,work+h,work,io,ts,masks,pv);
    if ASCEND_IS_AIV {
        const uint16_t ds=batches==1U ? 0U : 8U*(C+outPad), ss=batches==1U ? 0U : 2U*K;
        #pragma unroll
        for(uint32_t phase=0;phase<2U*K;phase+=2U){
            auto d=UbU64(va,(F+2U*phase)*32U),src=UbU64(va,(F+1U+2U*phase)*32U);
            ScatterQuartetPair(d,src,d+8U,src+8U,static_cast<uint8_t>(batches),ds,ss);
        }
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    StoreQuartetOutput<C>(y,io,rows*C);
}

// The host's odd-pitch wide layout is useful for ordinary b16 permutation.
// A 16-channel quartet instead spans 4 KiB per batch. Derive its true even
// 2-KiB pitch from the batches, not by rounding an already rounded pitch.
template <uint32_t C,uint32_t FIX>
__aicore__ inline void QuartetOneShot(GM_ADDR x,GM_ADDR y,uint32_t groups,uint32_t rows,uint32_t dynPv)
{
    if constexpr(C==16U){
        const uint32_t need=2U*((groups+7U)/8U);
        if constexpr(FIX!=0U){
            constexpr uint32_t high=(FIX+1U)&~1U;
            if(need==high){QuartetResidentImpl<C,high>(x,y,groups,rows,high);return;}
            if constexpr(high>2U){if(need==high-2U){QuartetResidentImpl<C,high-2U>(x,y,groups,rows,high-2U);return;}}
        }
        QuartetResidentImpl<C,0U>(x,y,groups,rows,need);
    }else{
        constexpr uint32_t p=FIX?FIX|1U:0U;
        QuartetResidentImpl<C,p>(x,y,groups,rows,dynPv|1U);
    }
}

// Two C4 groups have exactly 64 plane words and fill a whole predicate
// repeat. On small compile-time grids the final parity gathers are static.
template <uint32_t BYTES,uint32_t C=4U>
__aicore__ inline void SquarePairsExact(GM_ADDR x,GM_ADDR y)
{
    static_assert((BYTES==512U || BYTES==1024U || BYTES==2048U) && (C==4U || C==8U || C==16U),"fixed pairs of 32-bit row groups");
    constexpr uint32_t pairs=BYTES/256U;
    UbArena<131072U> arena;auto ub=arena.GetPtrOneShot();auto in=BPT_UB_ADDR(ub,0U),out=BPT_UB_ADDR(ub,4096U);
    auto mask=BPT_UB_ADDR(ub,8192U),seed=BPT_UB_ADDR(ub,9216U),pred=BPT_UB_ADDR(ub,14336U),expand=BPT_UB_ADDR(ub,65536U);
    auto words=C==4U?in:BPT_UB_ADDR(ub,32768U);
    LoadBytesRaw(in,x,BYTES);SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if ASCEND_IS_AIV {
        #pragma unroll
        for(uint32_t j=0;j<4U;++j){UbU64(seed,0U)[j]=(1ULL<<(2U*j))|(1ULL<<(33U+2U*j));}
        SetFlag<HardEvent::S_V>(EVENT_ID1);WaitFlag<HardEvent::S_V>(EVENT_ID1);
        vbrcb(UbU32(mask,0U),UbU32(seed,0U),1U,8U,1U);pipe_barrier(PIPE_V);
        vshl(UbU32(mask,256U),UbU32(mask,0U),8U,1U,1U,1U,8U,8U);
        vshl(UbU32(mask,512U),UbU32(mask,0U),16U,1U,1U,1U,8U,8U);
        vshl(UbU32(mask,768U),UbU32(mask,0U),24U,1U,1U,1U,8U,8U);pipe_barrier(PIPE_V);
    }
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if ASCEND_IS_AIV {
        if constexpr(C!=4U){
            // Gather fixed word parities (C8) or residues modulo four (C16).
            // Each contiguous 128-byte destination is then a square bit
            // matrix for four real channels; no data-dependent address LUT.
            #pragma unroll
            for(uint32_t g=0;g<BYTES/(32U*C);++g){
                #pragma unroll
                for(uint32_t k=0;k<C/4U;++k){auto src=UbU32(in,g*32U*C);
                    vreducev2(UbU32(words,g*32U*C+128U*k),src,UbU32(mask,0U),C/8U,1U,(C==8U?1U:3U)+k,8U,0U);}
            }pipe_barrier(PIPE_V);
        }
        #pragma unroll
        for(uint32_t p=0;p<pairs;++p){vand(UbI16(expand,p*8192U),UbI16(words,p*256U),UbI16(mask,0U),32U,1U,1U,0U,8U,0U,1U);}
        pipe_barrier(PIPE_V);
        constexpr uint32_t reps=32U*pairs;
        vcmpvs_eq(pred,reinterpret_cast<__ubuf__ int32_t*>(expand),int32_t(0),reps>128U?128U:reps,1U,1U,8U,8U);
        if constexpr(reps>128U){vcmpvs_eq(pred+1024U,reinterpret_cast<__ubuf__ int32_t*>(expand+32768U),int32_t(0),reps-128U,1U,1U,8U,8U);}
        pipe_barrier(PIPE_V);vnot(UbI16(pred,0U),UbI16(pred,0U),pairs,1U,1U,8U,8U);pipe_barrier(PIPE_V);
        #pragma unroll
        for(uint32_t p=0;p<pairs;++p){auto src=UbU32(pred,p*256U);
            vreducev2(UbU32(out,p*256U),src,UbU32(mask,0U),1U,1U,1U,8U,0U);
            vreducev2(UbU32(out,p*256U+128U),src,UbU32(mask,0U),1U,1U,2U,8U,0U);}
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);StoreBytesRaw(y,out,BYTES);
}

// Four square channel-quartets fill all 128 lanes of a halfword repeat.
// Split each input word into its low/high sixteen rows. Integer addition
// of 0x4000 maps zero exactly to half(2), and each of the 16 one-hot
// alternatives to a different, finite value. Compares pack final bits.
template <uint32_t C,bool INV,uint32_t BYTES>
__aicore__ inline void QuadHalfExact(GM_ADDR x,GM_ADDR y)
{
    static_assert((C==4U || C==8U || C==16U) && (!INV || C!=8U) && BYTES<=4096U && BYTES%512U==0U,"quad half geometry");
    constexpr uint32_t quads=BYTES/512U,reps=32U*quads;constexpr bool direct=INV && C==16U;
    UbArena<131072U> arena;auto ub=arena.GetPtrOneShot();auto in=BPT_UB_ADDR(ub,0U),out=BPT_UB_ADDR(ub,4096U);
    auto mask=BPT_UB_ADDR(ub,8192U),seed=BPT_UB_ADDR(ub,9216U),pred=direct?out:BPT_UB_ADDR(ub,14336U);
    auto words=(!INV && C!=4U)?BPT_UB_ADDR(ub,32768U):in;
    auto lo=BPT_UB_ADDR(ub,38912U),hi=BPT_UB_ADDR(ub,43008U),ex=BPT_UB_ADDR(ub,65536U);
    LoadBytesRaw(in,x,BYTES);SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if ASCEND_IS_AIV {
        auto a=UbU64(seed,0U);a[0]=Pack4Const(1,2,4,8);a[1]=Pack4Const(16,32,64,128);
        a[2]=Pack4Const(256,512,1024,2048);a[3]=Pack4Const(4096,8192,16384,32768);
        SetFlag<HardEvent::S_V>(EVENT_ID1);WaitFlag<HardEvent::S_V>(EVENT_ID1);
        vbrcb(UbU16(mask,0U),UbU16(seed,0U),1U,8U,2U);
    }
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if ASCEND_IS_AIV {
        if constexpr(!INV && C!=4U){
            #pragma unroll
            for(uint32_t g=0;g<BYTES/(32*C);++g){
                #pragma unroll
                for(uint32_t k=0;k<C/4U;++k){vreducev2(UbU32(words,g*32U*C+k*128U),UbU32(in,g*32U*C),
                    UbU32(seed,0U),C/8U,1U,(C==8U?1U:3U)+k,8U,0U);}}
            pipe_barrier(PIPE_V);
        }
        vreducev2(UbU16(lo,0U),UbU16(words,0U),UbU16(seed,0U),BYTES/256U,1U,1U,8U,0U);
        vreducev2(UbU16(hi,0U),UbU16(words,0U),UbU16(seed,0U),BYTES/256U,1U,2U,8U,0U);pipe_barrier(PIPE_V);
        #pragma unroll
        for(uint32_t q=0;q<quads;++q){
            vand(UbI16(ex,q*8192U),UbI16(lo,q*256U),UbI16(mask,0U),16U,1U,1U,0U,8U,0U,1U);
            vand(UbI16(ex,q*8192U+4096U),UbI16(hi,q*256U),UbI16(mask,0U),16U,1U,1U,0U,8U,0U,1U);}
        pipe_barrier(PIPE_V);
        #pragma unroll
        for(uint32_t p=0;p<reps;p+=128U){const uint8_t n=reps-p>128U?128U:reps-p;
            vadds(UbI16(ex,p*256U),UbI16(ex,p*256U),static_cast<int16_t>(0x4000),n,1U,1U,8U,8U);}
        pipe_barrier(PIPE_V);
        #pragma unroll
        for(uint32_t p=0;p<reps;p+=128U){const uint8_t n=reps-p>128U?128U:reps-p;
            vcmpvs_ne(pred+p*16U,reinterpret_cast<__ubuf__ half*>(ex+p*256U),static_cast<half>(2.0f),n,1U,1U,8U,8U);}
        if constexpr(!direct){pipe_barrier(PIPE_V);
            #pragma unroll
            for(uint32_t q=0;q<quads;++q){
                #pragma unroll
                for(uint32_t j=0;j<4U;++j){vreducev2(UbU32(out,q*512U+j*128U),UbU32(pred,q*512U),UbU32(seed,0U),2U,1U,3U+j,8U,0U);}}
        }
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);StoreBytesRaw(y,out,BYTES);
}

template <uint32_t C_VAL, bool IS_INVERSE, uint32_t FIXED_PV,bool NATIVE_MICRO=false>
__aicore__ inline void ProcessSlice(GM_ADDR x, GM_ADDR y, uint32_t curGroups, uint32_t rows, uint32_t dynamicPv)
{
    const uint32_t pv = FIXED_PV != 0U ? FIXED_PV : dynamicPv;
    if constexpr(IS_INVERSE && C_VAL==8U){
        if(curGroups>=96U){QuartetOneShot<8U,FIXED_PV>(x,y,curGroups,rows,pv);return;}
    }else if constexpr(IS_INVERSE && C_VAL==16U){
        if(curGroups>=80U){QuartetOneShot<16U,FIXED_PV>(x,y,curGroups,rows,pv);return;}
    }
    if constexpr (C_VAL!=1U && (FIXED_PV==0U || FIXED_PV>15U)) {
        if (pv>15U) { WideOneShotSlice<C_VAL,IS_INVERSE,FIXED_PV>(x,y,curGroups,rows,pv); return; }
    }
    const uint32_t fullBytes = curGroups*(32U*C_VAL);
    if constexpr (!IS_INVERSE) {if(rows<=4U){ExpandShortRows<C_VAL>(x,y,rows);return;}}
    if constexpr (IS_INVERSE) {
        if (rows <= 8U) { RunFewRowsInverse<C_VAL>(x, y, rows); return; }
    }
    if constexpr(!NATIVE_MICRO){
        if(FIXED_PV==1U || fullBytes<=2048U){RunCompareMicro<C_VAL,IS_INVERSE>(x,y,curGroups,rows);return;}
    }
    UbArena<UB_SAFE_LIMIT> arena;
    __ubuf__ uint8_t* const ub = arena.GetPtrOneShot();
    __ubuf__ uint8_t* const masks = BPT_UB_ADDR(ub, 0U);
    __ubuf__ uint8_t* const ioBuf = BPT_UB_ADDR(ub, VA_OFF);
    __ubuf__ uint8_t* const work  = BPT_UB_ADDR(ub, 65536U);
    __ubuf__ uint8_t* const tmp   = BPT_UB_ADDR(ub, 131072U);

    const uint32_t loadBytes = IS_INVERSE ? fullBytes : rows*C_VAL;
    LoadBytesRaw<!IS_INVERSE>(ioBuf, x, loadBytes);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    // C=4 forms a square 32x32 bit matrix. Read the input and trim the
    // output in the requested direction, but use the same fast permutation.
    constexpr bool permInverse=IS_INVERSE && C_VAL!=4U;
    InitVecMasks(masks);
    PreloadVaOneShot<C_VAL,permInverse>(ioBuf, work, tmp, pv);
    if constexpr (!IS_INVERSE && (C_VAL == 32U || C_VAL == 1U)) {
        if ASCEND_IS_AIV {
            pipe_barrier(PIPE_V);
        }
    }
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    if constexpr (!IS_INVERSE && C_VAL != 1U) {
        const uint32_t paddedBytes = (loadBytes + 31U) & ~31U;
        if (paddedBytes < fullBytes) {
            ZeroUbTailVec<C_VAL>(ioBuf, paddedBytes, fullBytes, EVENT_ID0);
        }
    }

    ComputeOneShot<C_VAL,permInverse>(masks, ioBuf, work, tmp, pv, curGroups);

    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    const uint32_t storeBytes = IS_INVERSE ? rows*C_VAL : fullBytes;
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    StoreBytesRaw(y, ioBuf, storeBytes);
}

// Fixed vector extents need not dictate the GM ownership interval. For
// non-uniform grids, balance whole groups as the host requested and keep the
// compile-time vector schedule. No core has to do a complete extra tile.
template <uint32_t C, bool INV, uint32_t FIXED_PV>
__aicore__ inline void RunBalancedArgs(GM_ADDR x, GM_ADDR y, uint32_t n, uint32_t gpc, uint32_t pv)
{
    const uint32_t gStart=static_cast<uint32_t>(GetBlockIdx())*gpc;
    const uint32_t rowStart=gStart*32U;
    if (rowStart>=n) {return;}
    const uint32_t rem=n-rowStart, limit=gpc*32U;
    const uint32_t rows=rem<limit?rem:limit;
    const uint32_t offset=rowStart*C;
    ProcessSlice<C,INV,FIXED_PV>(x+offset,y+offset,(rows+31U)/32U,rows,pv);
}

template <uint32_t C, bool INV, uint32_t PV>
__aicore__ inline void RunBalancedFixed(GM_ADDR x, GM_ADDR y, GM_ADDR header)
{
    const uint64_t w=*reinterpret_cast<__gm__ const uint64_t*>(header);
    const uint32_t n=(static_cast<uint32_t>(w)&0xfffffU)+1U;
    const uint32_t gpc=static_cast<uint32_t>((w>>20U)&0x7fffU)+1U;
    RunBalancedArgs<C,INV,PV>(x,y,n,gpc,PV);
}

template <uint32_t C_VAL, bool IS_INVERSE, uint32_t FIXED_PV=0U>
__aicore__ inline void RunOneShot(GM_ADDR x, GM_ADDR y, const BitPlaneTransformTilingData& td)
{
    RunBalancedArgs<C_VAL,IS_INVERSE,FIXED_PV>(x,y,td.n,td.groupsPerCore,td.packed&255U);
}

// A regular grid gives each block exactly BYTES bytes of complete groups. All
// addresses, repeat counts and bounds except for the block index are constants.
template <uint32_t CODE>
__aicore__ inline void RunUniform(GM_ADDR x, GM_ADDR y)
{
    constexpr uint32_t tag=CODE-32U, idx=tag%5U;
    constexpr uint32_t c=idx==0U ? 1U : (2U<<idx), bytes=512U<<(tag/10U);
    constexpr bool inv=(tag%10U)>=5U;
    if constexpr (bytes>=32U*c) {
        constexpr uint32_t pv=BptOneShotPV(c,inv,(bytes+2047U)/2048U);
        const uint32_t offset=static_cast<uint32_t>(GetBlockIdx())*bytes;
        // Four halfword groups pay back at exactly one full 2-KiB unit for
        // these channel layouts; shorter shards stay on the word-pair path.
        if constexpr(bytes==2048U && (c==16U || (c==8U && !inv))){QuadHalfExact<c,inv,bytes>(x+offset,y+offset);}
        else if constexpr(c==4U && (bytes==512U || bytes==1024U)){SquarePairsExact<bytes>(x+offset,y+offset);}
        else if constexpr(!inv && (c==8U || c==16U) && bytes<=2048U){SquarePairsExact<bytes,c>(x+offset,y+offset);}
        else {
            constexpr bool native=(bytes==2048U && (c==4U || !inv || c==32U) && c>=4U) || (bytes==1024U && c==32U && !inv);
            ProcessSlice<c,inv,pv,native>(x+offset,y+offset,bytes/(32U*c),bytes/c,pv);
        }
    }
}

// Give neighboring cores neighboring whole tiles. Only the final tile of the
// tensor needs trimming. Input and output bounds are independent for inverse.
template <uint32_t TILE>
__aicore__ inline uint32_t SpanBytes(uint32_t end, uint32_t start)
{
    const uint32_t rem=end-start;
    return rem<TILE ? rem : TILE;
}

// C=32 already has 32-byte rows. Keep the b16 transpose operand at a fixed
// UB address for the whole launch. Two other buffers alternate on the opposite
// side: the next transfer no longer waits for an in-place output to be stored.
template <bool INV, uint32_t PV>
__aicore__ inline void RunWideDuplex(GM_ADDR x, GM_ADDR y, const BitPlaneTransformTilingData& td)
{
    constexpr uint32_t T=2048U*PV, H=T/2U, TS=H+256U;
    constexpr uint32_t A0=4096U, FIX=34816U, W=65536U, A1=98304U, TMP=131072U;
    static_assert(A0+T<=FIX && FIX+T<=W && W+T<=A1 && A1+T<=TMP && TMP+4U*TS<=UB_SAFE_LIMIT,
        "duplex UB layout");
    const uint32_t start=static_cast<uint32_t>(GetBlockIdx())*T;
    const uint32_t end=td.totalGroups*1024U;
    if (start>=end) { return; }
    const uint32_t stride=static_cast<uint32_t>(GetBlockNum())*T;
    const uint32_t valid=td.n*32U;
    UbArena<UB_SAFE_LIMIT> arena; auto ub=arena.GetPtrOneShot();
    auto fixed=BPT_UB_ADDR(ub,FIX), a0=BPT_UB_ADDR(ub,A0), a1=BPT_UB_ADDR(ub,A1);
    auto work=BPT_UB_ADDR(ub,W), tmp=BPT_UB_ADDR(ub,TMP), masks=BPT_UB_ADDR(ub,0U);
    auto mid=tmp+2U*TS;
    __gm__ uint8_t* gx=x; __gm__ uint8_t* gy=y;
    LoadTinyRaw(INV?fixed:a0,gx+start,SpanBytes<T>(INV?end:valid,start));
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if constexpr (!INV) {
        if (start+stride<end) {
            LoadTinyRaw(a1,gx+start+stride,SpanBytes<T>(valid,start+stride));
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }
    }
    SetVaOneShotB16<INV>(fixed,work,PV); InitVecMasks(masks);
    if ASCEND_IS_AIV { pipe_barrier(PIPE_V); }
    for (uint32_t pos=start, iter=0; pos<end; pos+=stride, ++iter) {
        const event_t ev=(iter&1U)?EVENT_ID1:EVENT_ID0;
        auto alt=(iter&1U)?a1:a0;
        if constexpr (!INV) {
            WaitFlag<HardEvent::MTE2_V>(ev);
            if (pos+T>valid && valid<end) {
                const uint32_t v=SpanBytes<T>(valid,pos), f=SpanBytes<T>(end,pos);
                if (v<f) { ZeroUbTailVec<32U>(alt,v,f,EVENT_ID3); }
            }
            StockhamStageFwd(work,alt,tmp,TS,UbI16(masks,OFF_M55),UbI16(masks,OFF_MAA),1U,PV);
            if (pos+2U*stride<end) {
                SetFlag<HardEvent::V_MTE2>(ev); WaitFlag<HardEvent::V_MTE2>(ev);
                LoadTinyRaw(alt,gx+pos+2U*stride,SpanBytes<T>(valid,pos+2U*stride));
                SetFlag<HardEvent::MTE2_V>(ev);
            }
            StockhamStageFwd(work,work,tmp,TS,UbI16(masks,OFF_M33),UbI16(masks,OFF_MCC),2U,PV);
            StockhamStageFwd(work,work,tmp,TS,UbI16(masks,OFF_M0F),UbI16(masks,OFF_MF0),4U,PV);
            StockhamStage4FwdB16(work,work+H,work,tmp,TS,masks,PV);
            if (iter!=0U) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID2); }
            if ASCEND_IS_AIV {
                scatter_vnchwconv_b16(VA0,VA2,2U*PV,32U,2U);
                scatter_vnchwconv_b16(VA4,VA6,2U*PV,32U,2U);
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2); WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            StoreTinyRaw(gy+pos,fixed,SpanBytes<T>(end,pos));
            if (pos+stride<end) { SetFlag<HardEvent::MTE3_V>(EVENT_ID2); }
        } else {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if ASCEND_IS_AIV {
                scatter_vnchwconv_b16(VA0,VA2,2U*PV,2U,32U);
                scatter_vnchwconv_b16(VA4,VA6,2U*PV,2U,32U);
                pipe_barrier(PIPE_V);
            }
            if (pos+stride<end) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                LoadTinyRaw(fixed,gx+pos+stride,SpanBytes<T>(end,pos+stride));
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            }
            StockhamStage4InvB16(work,work,work+H,tmp,TS,masks,PV);
            DeltaStage<true,4U>(mid,work,tmp,UbI16(masks,OFF_M0F),PV);
            DeltaStage<true,2U>(work,mid,tmp,UbI16(masks,OFF_M33),PV);
            if (iter>=2U) { WaitFlag<HardEvent::MTE3_V>(ev); }
            DeltaStage<true,1U>(alt,work,tmp,UbI16(masks,OFF_M55),PV);
            SetFlag<HardEvent::V_MTE3>(ev); WaitFlag<HardEvent::V_MTE3>(ev);
            StoreTinyRaw(gy+pos,alt,SpanBytes<T>(valid,pos));
            if (pos+2U*stride<end) { SetFlag<HardEvent::MTE3_V>(ev); }
        }
    }
}

// Two fixed, disjoint IO buffers suffice for full duplex: the vector stage
// releases input after unpacking, and claims output only just before packing.
template <uint32_t C, bool INV, uint32_t PV>
__aicore__ inline void RunChannelDuplex(GM_ADDR x, GM_ADDR y, const BitPlaneTransformTilingData& td)
{
    static_assert(C==4U || C==8U || C==16U, "channel-stream width");
    constexpr uint32_t T=2048U*PV;
    constexpr uint32_t IN=4096U, OUT=34816U, W=65536U, VA=W+T, AUX=98304U, TMP=131072U;
    static_assert(IN+T<=OUT && OUT+T<=W && VA+1024U<=AUX && AUX+T<=TMP && TMP+4U*(1024U*PV+256U)<=UB_SAFE_LIMIT,"channel duplex arena");
    const uint32_t pos0=static_cast<uint32_t>(GetBlockIdx())*T;
    const uint32_t end=td.totalGroups*(32U*C), valid=td.n*C;
    if (pos0>=end) { return; }
    const uint32_t step=static_cast<uint32_t>(GetBlockNum())*T;
    const uint32_t inEnd=INV?end:valid, outEnd=INV?valid:end;
    UbArena<UB_SAFE_LIMIT> arena; auto ub=arena.GetPtrOneShot();
    auto in=BPT_UB_ADDR(ub,IN), out=BPT_UB_ADDR(ub,OUT);
    auto work=BPT_UB_ADDR(ub,W), tmp=BPT_UB_ADDR(ub,TMP);
    if constexpr (INV) { LoadTinyRaw(in,x+pos0,SpanBytes<T>(inEnd,pos0)); }
    else { LoadBytesRaw<true>(in,x+pos0,SpanBytes<T>(inEnd,pos0)); }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    constexpr bool permInverse=INV && C!=4U;
    SetupVaAndMasks<C,permInverse,false,PV,VA>(ub,in,out,work,tmp,PV,T,T);
    for (uint32_t pos=pos0;pos<end;pos+=step) {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if constexpr (!INV) {
            if (pos+T>valid) {
                const uint32_t padded=(valid-pos+31U)&~31U, full=SpanBytes<T>(end,pos);
                if (padded<full) { ZeroUbTailVec<C>(in,padded,full,EVENT_ID3); }
            }
        }
        const uint32_t ahead=pos+step;
        const uint32_t load=ahead<end ? SpanBytes<T>(inEnd,ahead) : 0U;
        ComputeTile<C,permInverse,false,PV,VA,true,true>(ub,in,out,work,tmp,0U,PV,0U,
            load ? x+ahead : x,load,pos!=pos0);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2); WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        StoreTinyRaw(y+pos,out,SpanBytes<T>(outEnd,pos));
        if (load) { SetFlag<HardEvent::MTE3_V>(EVENT_ID2); }
    }
}

// Large contiguous DMA paths, ported from our bit-exact V20/V25 kernels.
// Bounds are still derived from the actual tensor and device core count.
__aicore__ inline void PairedStage4Inv(__ubuf__ uint8_t* dst, __ubuf__ uint8_t* srcD0, __ubuf__ uint8_t* srcD1,
    __ubuf__ uint8_t* tmp, __ubuf__ uint8_t* tmpHi, uint32_t tmpStride, __ubuf__ uint8_t* masks, uint32_t pv)
{
    if ASCEND_IS_AIV {
        const uint8_t r4 = static_cast<uint8_t>(4U * pv);
        const uint8_t r2 = static_cast<uint8_t>(2U * pv);
        __ubuf__ int16_t* const s0 = reinterpret_cast<__ubuf__ int16_t*>(srcD0);
        __ubuf__ int16_t* const s1 = reinterpret_cast<__ubuf__ int16_t*>(srcD1);
        __ubuf__ uint16_t* const su0 = reinterpret_cast<__ubuf__ uint16_t*>(srcD0);
        __ubuf__ uint16_t* const su1 = reinterpret_cast<__ubuf__ uint16_t*>(srcD1);
        __ubuf__ int16_t* const d16 = reinterpret_cast<__ubuf__ int16_t*>(dst);
        __ubuf__ int16_t* const mEven = UbI16(masks, OFF_M00FF);
        __ubuf__ int16_t* const mOdd  = UbI16(masks, OFF_MFF00);
        __ubuf__ int16_t* const t0 = reinterpret_cast<__ubuf__ int16_t*>(tmp + 0U * tmpStride);
        __ubuf__ int16_t* const t1 = reinterpret_cast<__ubuf__ int16_t*>(tmp + 1U * tmpStride);
        __ubuf__ int16_t* const t2 = reinterpret_cast<__ubuf__ int16_t*>(tmpHi + 0U * tmpStride);
        __ubuf__ int16_t* const t3 = reinterpret_cast<__ubuf__ int16_t*>(tmpHi + 1U * tmpStride);

        vand(t0 + 0U,  s0 + 0U,  mEven + 16U, r2, 2U, 2U, 2U, 16U, 16U, 0U);
        vand(t0 + 16U, s0 + 16U, mEven + 0U,  r2, 2U, 2U, 2U, 16U, 16U, 0U);
        vshl(reinterpret_cast<__ubuf__ uint16_t*>(t1), su1, 8U, r4, 1U, 1U, 8U, 8U);
        vshr(reinterpret_cast<__ubuf__ uint16_t*>(t2), su0, 8U, r4, 1U, 1U, 8U, 8U, false);
        vand(t3 + 0U,  s1 + 0U,  mOdd  + 16U, r2, 2U, 2U, 2U, 16U, 16U, 0U);
        vand(t3 + 16U, s1 + 16U, mOdd  + 0U,  r2, 2U, 2U, 2U, 16U, 16U, 0U);
        pipe_barrier(PIPE_V);

        vor(d16 + 0U,  t0, t1, r4, 2U, 1U, 1U, 16U, 8U, 8U);
        vor(d16 + 16U, t2, t3, r4, 2U, 1U, 1U, 16U, 8U, 8U);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ inline void PairedStageInv(__ubuf__ uint8_t* dst, __ubuf__ uint8_t* src,
    __ubuf__ uint8_t* tmp, __ubuf__ uint8_t* tmpHi, uint32_t tmpStride,
    __ubuf__ int16_t* mEven, __ubuf__ int16_t* mOdd, uint32_t shift, uint32_t pv)
{
    if ASCEND_IS_AIV {
        const uint32_t hElems = (1024U * pv) >> 1U;
        const uint8_t r4 = static_cast<uint8_t>(4U * pv);
        const uint8_t r2 = static_cast<uint8_t>(2U * pv);
        __ubuf__ int16_t* const s16 = reinterpret_cast<__ubuf__ int16_t*>(src);
        __ubuf__ int16_t* const d16 = reinterpret_cast<__ubuf__ int16_t*>(dst);
        __ubuf__ int16_t* const t0 = reinterpret_cast<__ubuf__ int16_t*>(tmp + 0U * tmpStride);
        __ubuf__ int16_t* const t1 = reinterpret_cast<__ubuf__ int16_t*>(tmp + 1U * tmpStride);
        __ubuf__ int16_t* const t2 = reinterpret_cast<__ubuf__ int16_t*>(tmpHi + 0U * tmpStride);
        __ubuf__ int16_t* const t3 = reinterpret_cast<__ubuf__ int16_t*>(tmpHi + 1U * tmpStride);

        vand(t0 + 0U,  s16 + 0U,          mEven + 16U, r2, 2U, 2U, 2U, 16U, 16U, 0U);
        vand(t0 + 16U, s16 + 16U,         mEven + 0U,  r2, 2U, 2U, 2U, 16U, 16U, 0U);
        vand(t1 + 0U,  s16 + hElems + 0U, mEven + 16U, r2, 2U, 2U, 2U, 16U, 16U, 0U);
        vand(t1 + 16U, s16 + hElems + 16U,mEven + 0U,  r2, 2U, 2U, 2U, 16U, 16U, 0U);
        vand(t2 + 0U,  s16 + 0U,          mOdd  + 16U, r2, 2U, 2U, 2U, 16U, 16U, 0U);
        vand(t2 + 16U, s16 + 16U,         mOdd  + 0U,  r2, 2U, 2U, 2U, 16U, 16U, 0U);
        vand(t3 + 0U,  s16 + hElems + 0U, mOdd  + 16U, r2, 2U, 2U, 2U, 16U, 16U, 0U);
        vand(t3 + 16U, s16 + hElems + 16U,mOdd  + 0U,  r2, 2U, 2U, 2U, 16U, 16U, 0U);
        pipe_barrier(PIPE_V);

        vshl(reinterpret_cast<__ubuf__ uint16_t*>(t1), reinterpret_cast<__ubuf__ uint16_t*>(t1),
            shift, r4, 1U, 1U, 8U, 8U);
        vshr(reinterpret_cast<__ubuf__ uint16_t*>(t2), reinterpret_cast<__ubuf__ uint16_t*>(t2),
            shift, r4, 1U, 1U, 8U, 8U, false);
        pipe_barrier(PIPE_V);

        vor(d16 + 0U,  t0, t1, r4, 2U, 1U, 1U, 16U, 8U, 8U);
        vor(d16 + 16U, t2, t3, r4, 2U, 1U, 1U, 16U, 8U, 8U);
        pipe_barrier(PIPE_V);
    }
}

template <bool INV, uint32_t PV, uint32_t VA_BYTE>
__aicore__ inline void WideContiguousTile(__ubuf__ uint8_t* ub, __ubuf__ uint8_t* io,
    __ubuf__ uint8_t* work, __ubuf__ uint8_t* tmp, uint32_t slot)
{
    constexpr uint32_t H=1024U*PV, S=H+256U;
    auto masks=BPT_UB_ADDR(ub,0U), table=BPT_UB_ADDR(ub,VA_BYTE);
    auto va0=UbU64(table,V12VaLayout::IO0)+4U*slot;
    auto va1=UbU64(table,V12VaLayout::IO1)+4U*slot;
    if constexpr (INV) {
        if ASCEND_IS_AIV {
            vld_va_reg(VA2,va0,L128);vld_va_reg(VA3,va0,H128);
            vld_va_reg(VA6,va1,L128);vld_va_reg(VA7,va1,H128);
            scatter_vnchwconv_b16(VA0,VA2,2U*PV,2U,32U);
            scatter_vnchwconv_b16(VA4,VA6,2U*PV,2U,32U);pipe_barrier(PIPE_V);
        }
        PairedStage4Inv(work,work,work+H,tmp,tmp+2U*S,S,masks,PV);
        PairedStageInv(work,work,tmp,tmp+2U*S,S,UbI16(masks,OFF_M0F),UbI16(masks,OFF_MF0),4U,PV);
        PairedStageInv(work,work,tmp,tmp+2U*S,S,UbI16(masks,OFF_M33),UbI16(masks,OFF_MCC),2U,PV);
        PairedStageInv(io,work,tmp,tmp+2U*S,S,UbI16(masks,OFF_M55),UbI16(masks,OFF_MAA),1U,PV);
    } else {
        StockhamStageFwd(work,io,tmp,S,UbI16(masks,OFF_M55),UbI16(masks,OFF_MAA),1U,PV);
        StockhamStageFwd(work,work,tmp,S,UbI16(masks,OFF_M33),UbI16(masks,OFF_MCC),2U,PV);
        StockhamStageFwd(work,work,tmp,S,UbI16(masks,OFF_M0F),UbI16(masks,OFF_MF0),4U,PV);
        StockhamStage4FwdB16(work,work+H,work,tmp,S,masks,PV);
        if ASCEND_IS_AIV {
            vld_va_reg(VA0,va0,L128);vld_va_reg(VA1,va0,H128);
            vld_va_reg(VA4,va1,L128);vld_va_reg(VA5,va1,H128);
            scatter_vnchwconv_b16(VA0,VA2,2U*PV,32U,2U);
            scatter_vnchwconv_b16(VA4,VA6,2U*PV,32U,2U);pipe_barrier(PIPE_V);
        }
    }
}

template <uint32_t C_VAL, bool IS_INVERSE, uint32_t PV_FIXED>
__aicore__ inline void RunLongWide(GM_ADDR x, GM_ADDR y, const BitPlaneTransformTilingData& td)
{
    static_assert(C_VAL==32U,"wide contiguous duplex");
    constexpr uint32_t PV=PV_FIXED,T=2048U*PV,H=T/2U,S=H+256U;
    static_assert(4096U+T<=34816U && 34816U+T<=65536U && 131072U+4U*S<=UB_SAFE_LIMIT,"duplex UB bounds");
    const uint32_t g0=static_cast<uint32_t>(GetBlockIdx())*td.groupsPerCore;
    if(g0>=td.totalGroups){return;}
    const uint32_t nr=td.totalGroups-g0,g=nr<td.groupsPerCore?nr:td.groupsPerCore;
    const uint32_t start=g0*1024U,end=start+g*1024U,validEnd=td.n*32U<end?td.n*32U:end;
    const uint32_t inEnd=IS_INVERSE?end:validEnd,outEnd=IS_INVERSE?validEnd:end;
    UbArena<UB_SAFE_LIMIT> arena;auto ub=arena.GetPtrOneShot();
    auto in=BPT_UB_ADDR(ub,4096U),out=BPT_UB_ADDR(ub,34816U),work=BPT_UB_ADDR(ub,65536U);
    auto masks=BPT_UB_ADDR(ub,0U),tmp=BPT_UB_ADDR(ub,131072U);
    LoadTinyRaw(in,x+start,SpanBytes<T>(inEnd,start));SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    InitVecMasks(masks);SetVaOneShotB16<IS_INVERSE>(IS_INVERSE?in:out,work,PV);
    if ASCEND_IS_AIV {pipe_barrier(PIPE_V);}
    // Input is dead immediately after the first permutation; output does not
    // become live until the last. Their disjoint, fixed UB addresses allow
    // simultaneous GM reads/writes without changing contiguous GM ownership.
    for(uint32_t pos=start;pos<end;pos+=T) {
        const uint32_t next=pos+T;
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if constexpr(IS_INVERSE){
            if ASCEND_IS_AIV {
                scatter_vnchwconv_b16(VA0,VA2,2U*PV,2U,32U);
                scatter_vnchwconv_b16(VA4,VA6,2U*PV,2U,32U);pipe_barrier(PIPE_V);
            }
        } else {
            if(next>validEnd){const uint32_t used=validEnd-pos,full=SpanBytes<T>(end,pos);
                if(used<full){ZeroUbTailVec<32U>(in,used,full,EVENT_ID1);}}
            StockhamStageFwd(work,in,tmp,S,UbI16(masks,OFF_M55),UbI16(masks,OFF_MAA),1U,PV);
        }
        if(next<end){
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            LoadTinyRaw(in,x+next,SpanBytes<T>(inEnd,next));SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        if constexpr(IS_INVERSE){
            PairedStage4Inv(work,work,work+H,tmp,tmp+2U*S,S,masks,PV);
            PairedStageInv(work,work,tmp,tmp+2U*S,S,UbI16(masks,OFF_M0F),UbI16(masks,OFF_MF0),4U,PV);
            PairedStageInv(work,work,tmp,tmp+2U*S,S,UbI16(masks,OFF_M33),UbI16(masks,OFF_MCC),2U,PV);
            if(pos!=start){WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);}
            PairedStageInv(out,work,tmp,tmp+2U*S,S,UbI16(masks,OFF_M55),UbI16(masks,OFF_MAA),1U,PV);
        } else {
            StockhamStageFwd(work,work,tmp,S,UbI16(masks,OFF_M33),UbI16(masks,OFF_MCC),2U,PV);
            StockhamStageFwd(work,work,tmp,S,UbI16(masks,OFF_M0F),UbI16(masks,OFF_MF0),4U,PV);
            StockhamStage4FwdB16(work,work+H,work,tmp,S,masks,PV);
            if(pos!=start){WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);}
            if ASCEND_IS_AIV {
                scatter_vnchwconv_b16(VA0,VA2,2U*PV,32U,2U);
                scatter_vnchwconv_b16(VA4,VA6,2U*PV,32U,2U);pipe_barrier(PIPE_V);
            }
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        StoreTinyRaw(y+pos,out,SpanBytes<T>(outEnd,pos));
        if(next<end){SetFlag<HardEvent::MTE3_V>(EVENT_ID2);}
    }
}

template <uint32_t C_VAL, uint32_t PV_FIXED>
__aicore__ inline void RunLongFwd(GM_ADDR x, GM_ADDR y, const BitPlaneTransformTilingData& td)
{
    const uint32_t coreIdx = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t gStart = coreIdx * td.groupsPerCore;
    if (gStart >= td.totalGroups) {
        return;
    }
    const uint32_t remCoreG = td.totalGroups - gStart;
    const uint32_t coreGroups = (remCoreG < td.groupsPerCore) ? remCoreG : td.groupsPerCore;

    constexpr uint32_t tBytes     = 2048U * PV_FIXED;
    // For wide tiles only the second input moves to the upper half of
    // the work bank. Both inputs remain disjoint from the live output,
    // the VA table, and all vector scratch throughout the prefetched loop.
    constexpr bool wide=PV_FIXED>9U;
    constexpr uint32_t IN0_OFF=wide?4096U:BUF_START;
    constexpr uint32_t IN1_OFF=wide?98304U:BUF_START+tBytes;
    constexpr uint32_t OUT_OFF=wide?34816U:BUF_START+2U*tBytes;
    constexpr uint32_t VA_LONG=wide?65536U+tBytes:VA_OFF;
    constexpr uint32_t WORK_OFF   = 65536U;
    constexpr uint32_t TMP_OFF    = 131072U;
    constexpr uint32_t TMP_STRIDE = Ceil512(1024U * PV_FIXED) + 256U;
    constexpr uint32_t d1Off      = 1024U * PV_FIXED;
    constexpr uint8_t  b16Reps    = static_cast<uint8_t>(2U * PV_FIXED);
    static_assert(IN0_OFF+tBytes<=(wide?OUT_OFF:IN1_OFF) && OUT_OFF+tBytes<=65536U,"bank zero bounds");
    static_assert(!wide || (VA_LONG+1024U<=IN1_OFF && IN1_OFF+tBytes<=131072U),"second input bounds");
    static_assert(WORK_OFF + tBytes <= 131072U, "WORK must fit inside Bank 1");
    static_assert(TMP_OFF + 4U * TMP_STRIDE <= UB_SAFE_LIMIT, "TMP must fit inside Bank 2");

    UbArena<UB_SAFE_LIMIT> arena;
    __ubuf__ uint8_t* const ub = arena.GetPtr();
    __ubuf__ uint8_t* const masks = BPT_UB_ADDR(ub, 0U);
    __ubuf__ uint8_t* const vaArea = BPT_UB_ADDR(ub, VA_LONG);
    __ubuf__ uint8_t* const work = BPT_UB_ADDR(ub, WORK_OFF);
    __ubuf__ uint8_t* const tmp = BPT_UB_ADDR(ub, TMP_OFF);
    __ubuf__ uint8_t* const outBuf = BPT_UB_ADDR(ub, OUT_OFF);

    const uint32_t coreStartByte = gStart * (32U * C_VAL);
    const uint32_t totalValidBytes = td.n * C_VAL;
    const uint32_t coreGroupBytes = coreGroups * (32U * C_VAL);
    const uint32_t coreValidBytes = (totalValidBytes - coreStartByte < coreGroupBytes)
        ? (totalValidBytes - coreStartByte) : coreGroupBytes;
    const uint32_t numTiles = (coreGroupBytes + tBytes - 1U) / tBytes;

    __gm__ uint8_t* curGmX = reinterpret_cast<__gm__ uint8_t*>(x) + coreStartByte;
    __gm__ uint8_t* curGmY = reinterpret_cast<__gm__ uint8_t*>(y) + coreStartByte;

    {
        const uint32_t b0 = (coreValidBytes < tBytes) ? coreValidBytes : tBytes;
        LoadTinyRaw(BPT_UB_ADDR(ub, IN0_OFF), curGmX, b0);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    if (numTiles > 1U) {
        const uint32_t rem1 = (coreValidBytes > tBytes) ? (coreValidBytes - tBytes) : 0U;
        const uint32_t b1 = (rem1 < tBytes) ? rem1 : tBytes;
        LoadTinyRaw(BPT_UB_ADDR(ub, IN1_OFF), curGmX + tBytes, b1);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    }

    SetupVaAndMasks<C_VAL, false, true, PV_FIXED, VA_LONG, true>(ub, BPT_UB_ADDR(ub, IN0_OFF),
        outBuf, work, tmp, PV_FIXED, IN1_OFF-IN0_OFF, 0U);

    uint32_t remGroupBytes = coreGroupBytes;
    uint32_t remValidBytes = coreValidBytes;
    for (uint32_t t = 0U; t < numTiles; ++t) {
        const uint32_t slot = t & 1U;
        const event_t ev = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
        __ubuf__ uint8_t* const curIn = BPT_UB_ADDR(ub, (slot == 0U) ? IN0_OFF : IN1_OFF);

        const uint32_t fullBytes = (remGroupBytes < tBytes) ? remGroupBytes : tBytes;
        const uint32_t validBytes = (remValidBytes < fullBytes) ? remValidBytes : fullBytes;
        const uint32_t curGroups = fullBytes / (32U * C_VAL);

        const uint32_t rawActivePv = (C_VAL == 16U) ? ((curGroups + 3U) >> 2U)
            : ((C_VAL == 8U) ? ((curGroups + 7U) >> 3U) : PV_FIXED);
        const uint32_t activePv = (rawActivePv < PV_FIXED) ? rawActivePv : PV_FIXED;
        const uint8_t b32Reps4 = static_cast<uint8_t>(4U * activePv);
        const uint8_t b32Reps2 = static_cast<uint8_t>(2U * activePv);

        WaitFlag<HardEvent::MTE2_V>(ev);
        if (validBytes < fullBytes) {
            ZeroUbTailVec<C_VAL>(curIn, validBytes, fullBytes, ev);
        }

        if constexpr (C_VAL == 4U) {
            __ubuf__ uint64_t* const vaB32 = UbU64(vaArea,
                (slot == 0U) ? V12VaLayout::C4_B32_0 : V12VaLayout::C4_B32_1);
            StepB32Channel<4U, false>(vaB32, UbU64(vaArea, V12VaLayout::C4_W1), PV_FIXED, curGroups);
        } else {
            constexpr uint16_t p1DstRep = (C_VAL == 16U) ? 17U : 24U;
            RunVnchwconvB32Even(UbU64(vaArea, V12VaLayout::P1_DST),
                UbU64(vaArea, V12VaLayout::P1_SRC) + slot * 4U, b32Reps4, p1DstRep, 16U);
            if ASCEND_IS_AIV {
                pipe_barrier(PIPE_V);
            }
        }

        if (t + 2U < numTiles) {
            SetFlag<HardEvent::V_MTE2>(ev);
            WaitFlag<HardEvent::V_MTE2>(ev);
            const uint32_t remAfter2 = (remValidBytes > 2U * tBytes) ? (remValidBytes - 2U * tBytes) : 0U;
            const uint32_t nextLoadBytes = (remAfter2 < tBytes) ? remAfter2 : tBytes;
            LoadTinyRaw(curIn, curGmX + 2U * tBytes, nextLoadBytes);
            SetFlag<HardEvent::MTE2_V>(ev);
        }

        if constexpr (C_VAL == 16U || C_VAL == 8U) {
            constexpr uint16_t p2SrcRep = (C_VAL == 16U) ? 34U : 48U;
            RunVnchwconvB32Pair(
                UbU64(vaArea, V12VaLayout::P2A_DST), UbU64(vaArea, V12VaLayout::P2A_SRC),
                UbU64(vaArea, V12VaLayout::P2B_DST), UbU64(vaArea, V12VaLayout::P2B_SRC),
                b32Reps2, 32U, p2SrcRep);
            if ASCEND_IS_AIV {
                pipe_barrier(PIPE_V);
            }
        }

        StockhamStageFwd(work, work, tmp, TMP_STRIDE, UbI16(masks, OFF_M55), UbI16(masks, OFF_MAA), 1U, PV_FIXED);
        StockhamStageFwd(work, work, tmp, TMP_STRIDE, UbI16(masks, OFF_M33), UbI16(masks, OFF_MCC), 2U, PV_FIXED);
        StockhamStageFwd(work, work, tmp, TMP_STRIDE, UbI16(masks, OFF_M0F), UbI16(masks, OFF_MF0), 4U, PV_FIXED);
        StockhamStage4FwdB16(work, work + d1Off, work, tmp, TMP_STRIDE, masks, PV_FIXED);

        if ASCEND_IS_AIV {
            vld_va_reg(VA0, UbU64(vaArea, V12VaLayout::IO0),   L128);
            vld_va_reg(VA1, UbU64(vaArea, V12VaLayout::IO0),   H128);
            vld_va_reg(VA4, UbU64(vaArea, V12VaLayout::IO1),   L128);
            vld_va_reg(VA5, UbU64(vaArea, V12VaLayout::IO1),   H128);
            vld_va_reg(VA2, UbU64(vaArea, V12VaLayout::W3_D0), L128);
            vld_va_reg(VA3, UbU64(vaArea, V12VaLayout::W3_D0), H128);
            vld_va_reg(VA6, UbU64(vaArea, V12VaLayout::W3_D1), L128);
            vld_va_reg(VA7, UbU64(vaArea, V12VaLayout::W3_D1), H128);
        }
        if (t > 0U) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
        }
        if ASCEND_IS_AIV {
            scatter_vnchwconv_b16(VA0, VA2, b16Reps, 32U, 2U);
            scatter_vnchwconv_b16(VA4, VA6, b16Reps, 32U, 2U);
            pipe_barrier(PIPE_V);
        }

        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        StoreTinyRaw(curGmY, outBuf, fullBytes);
        if (t + 1U < numTiles) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        }

        curGmX += tBytes;
        curGmY += tBytes;
        remGroupBytes -= fullBytes;
        remValidBytes -= validBytes;
    }
}





// Rectangular inverse as K interleaved square transposes, K=C/4. Pack the
// same quartet of channels from eight consecutive groups into a virtual
// 32-channel tile. The final b16 address lists restore real row/channel order
// directly, rather than doing another transpose of the channel axis in UB.
// The sixteen-channel gather otherwise starts every group in the same bank
// group. Insert two 32-byte UB blocks after input groups, and one after output
// groups. GM remains densely packed; the final partial output is never rounded.
template <uint32_t C>
__aicore__ inline void LoadQuartetInput(__ubuf__ uint8_t* dst, GM_ADDR src, uint32_t bytes)
{
    if constexpr (C!=16U) { LoadTinyRaw(dst,src,bytes); }
    else if ASCEND_IS_AIV {
        const uint16_t groups=static_cast<uint16_t>(bytes/(32U*C));
        if ((reinterpret_cast<uint64_t>(src)&31ULL)==0ULL) {
            copy_gm_to_ubuf(dst,src,0,groups,static_cast<uint16_t>(C),static_cast<uint16_t>(0),static_cast<uint16_t>(2));
        } else {
            copy_gm_to_ubuf_align_b8(dst,src,0,groups,static_cast<uint32_t>(32U*C),static_cast<uint8_t>(0),static_cast<uint8_t>(0),static_cast<uint32_t>(0),static_cast<uint32_t>(2));
        }
    }
}
template <uint32_t C>
__aicore__ inline void StoreQuartetOutput(GM_ADDR dst, __ubuf__ uint8_t* src, uint32_t bytes)
{
    if constexpr (C!=16U) { StoreTinyRaw(dst,src,bytes); }
    else if ASCEND_IS_AIV {
        const uint16_t groups=static_cast<uint16_t>(bytes/(32U*C));
        const uint32_t done=static_cast<uint32_t>(groups)*32U*C;
        if (groups) {
            if ((reinterpret_cast<uint64_t>(dst)&31ULL)==0ULL) {
                copy_ubuf_to_gm(dst,src,0,groups,static_cast<uint16_t>(C),static_cast<uint16_t>(1),static_cast<uint16_t>(0));
            } else {
                copy_ubuf_to_gm_align_b8(dst,src,0,groups,static_cast<uint32_t>(32U*C),static_cast<uint8_t>(0),static_cast<uint8_t>(0),static_cast<uint32_t>(1),static_cast<uint32_t>(0));
            }
        }
        if (done<bytes) {StoreBytesRaw(dst+done,src+static_cast<uint32_t>(groups)*32U*(C+1U),bytes-done);}
    }
}

// Only the source list of the last b16 scatter depends on the short
// sixteen-channel pitch. Reuse the original input and destination lists.
__aicore__ inline void FillShortScatter16(__ubuf__ uint8_t* area,__ubuf__ uint8_t* work,uint32_t p)
{
    if ASCEND_IS_AIV {
        constexpr uint64_t ramp=Pack4Const(0U,1U,2U,3U);
        const uint64_t wb=(reinterpret_cast<uint64_t>(work)>>5U)*VA_ONES+ramp;
        auto seeds=UbU64(area,256U),base=UbU64(area,288U);
        seeds[0]=ramp*(8U*p);seeds[1]=(ramp+4U*VA_ONES)*(8U*p);
        base[0]=wb;base[1]=wb+4U*VA_ONES;base[2]=wb+(4U*p)*VA_ONES;base[3]=wb+(4U*p+4U)*VA_ONES;
        SetFlag<HardEvent::S_V>(EVENT_ID3);WaitFlag<HardEvent::S_V>(EVENT_ID3);
        vbrcb(UbU16(area,0U),UbU16(area,256U),1U,8U,1U);pipe_barrier(PIPE_V);
        vadd(UbI16(area,0U),UbI16(area,0U),UbI16(area,288U),1U,1U,1U,0U,8U,8U,0U);pipe_barrier(PIPE_V);
    }
}

template <uint32_t FIXED>
__aicore__ inline void QuartetStages(__ubuf__ uint8_t* work,__ubuf__ uint8_t* tmp,__ubuf__ uint8_t* masks,uint32_t dyn)
{
    const uint32_t p=FIXED?FIXED:dyn,h=1024U*p,cs=h+256U;
    StockhamStageFwd(work,work,tmp,cs,UbI16(masks,OFF_M55),UbI16(masks,OFF_MAA),1U,p);
    StockhamStageFwd(work,work,tmp,cs,UbI16(masks,OFF_M33),UbI16(masks,OFF_MCC),2U,p);
    StockhamStageFwd(work,work,tmp,cs,UbI16(masks,OFF_M0F),UbI16(masks,OFF_MF0),4U,p);
    StockhamStage4FwdB16(work,work+h,work,tmp,cs,masks,p);
}

template <uint32_t C, uint32_t PV>
__aicore__ inline void RunQuartetInverse(GM_ADDR x, GM_ADDR y, const BitPlaneTransformTilingData& td)
{
    static_assert(C==8U || C==16U,"rectangular inverse");
    constexpr uint32_t K=C/4U,P=C==16U ? (PV+1U) : PV,B=(2U*P)/K;
    constexpr uint32_t inPad=C==16U?2U:0U,outPad=C==16U?1U:0U;
    constexpr uint32_t OUT=C==16U?(P==16U?43008U:45056U):34816U, WORK=C==16U?(P==16U?90112U:98304U):65536U;
    constexpr uint32_t VA=C==16U?(P==16U?79872U:81920U):98304U,TMP=C==16U&&P==16U?126976U:131072U;
    constexpr uint32_t T=2048U*P,H=1024U*P,S=H+256U,F=4U*K;
    static_assert(B*8U*32U*C==T && VA+(C==16U?16U:8U)*K*32U<=(C==16U?WORK:TMP) && TMP+4U*S<=UB_SAFE_LIMIT,"quartet layout");
    static_assert(4096U+B*8U*(C+inPad)*32U<=OUT && OUT+B*8U*(C+outPad)*32U<=(C==16U?VA:WORK) && WORK+T<=TMP,"padded IO sizes");
    const uint32_t bid=static_cast<uint32_t>(GetBlockIdx()),nc=static_cast<uint32_t>(GetBlockNum());
    const uint32_t total=td.totalGroups*(32U*C),allValid=td.n*C;
    uint32_t start=bid*T,end=total,step=nc*T,tailP=P;
    if constexpr(C==16U && P==16U) {
        // Balance eight-group batches rather than whole tiles when every
        // core has multiple tiles. Only the last tile uses a shorter pitch.
        const uint32_t units=(td.totalGroups+7U)/8U,peak=(units+nc-1U)/nc;
        const uint32_t waste=(B-peak%B)%B;
        if(total>=2U*nc*T && waste>=3U){
            const uint32_t u0=units*bid/nc,u1=units*(bid+1U)/nc;
            start=u0*(8U*32U*C);const uint32_t upper=u1*(8U*32U*C);end=upper<total?upper:total;step=T;
            const uint32_t rem=(u1-u0)%B;if(rem){tailP=rem*(K/2U);}
        }
    }
    if(start>=end){return;}
    const uint32_t valid=allValid<end?allValid:end;
    UbArena<UB_SAFE_LIMIT> arena; auto ub=arena.GetPtrOneShot();
    auto masks=BPT_UB_ADDR(ub,0U), in=BPT_UB_ADDR(ub,4096U), out=BPT_UB_ADDR(ub,OUT);
    auto work=BPT_UB_ADDR(ub,WORK), va=BPT_UB_ADDR(ub,VA), tmp=BPT_UB_ADDR(ub,TMP);
    LoadQuartetInput<C>(in,x+start,SpanBytes<T>(end,start));SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    InitVecMasks(masks);SetupQuartetTables<C,P>(va,in,work,out);
    auto tailVA=va+8U*K*32U;
    if constexpr(C==16U && P==16U){if(tailP<P){FillShortScatter16(tailVA,work,tailP);}}
    for(uint32_t pos=start;pos<end;pos+=step) {
        const uint32_t full=SpanBytes<T>(end,pos);
        const uint32_t batches=(full+8U*32U*C-1U)/(8U*32U*C);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        #pragma unroll
        for(uint32_t k=0;k<K;++k) {
            const uint32_t off=k*128U;
            RunVnchwconvB32Pair(UbU64(va,off),UbU64(va,off+32U),UbU64(va,off+64U),UbU64(va,off+96U),
                static_cast<uint8_t>(batches),32U*K,8U*(C+inPad));
        }
        if ASCEND_IS_AIV {pipe_barrier(PIPE_V);}
        if(pos+step<end) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            LoadQuartetInput<C>(in,x+pos+step,SpanBytes<T>(end,pos+step));SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        const bool small=(tailP<P && pos+T>=end);
        if constexpr(C==16U && P==16U){
            if(small){QuartetStages<0U>(work,tmp,masks,tailP);}
            else {QuartetStages<P>(work,tmp,masks,P);}
        }else{QuartetStages<P>(work,tmp,masks,P);}
        if(pos!=start) {WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);}
        if ASCEND_IS_AIV {
            const uint16_t ds=batches==1U?0U:8U*(C+outPad), ss=batches==1U?0U:2U*K;
            #pragma unroll
            for(uint32_t phase=0;phase<2U*K;phase+=2U) {
                auto dst=UbU64(va,(F+2U*phase)*32U);
                auto src=small?UbU64(tailVA,phase*32U):UbU64(va,(F+2U*phase+1U)*32U);
                ScatterQuartetPair(dst,src,dst+8U,src+(small?4U:8U),static_cast<uint8_t>(batches),ds,ss);
            }
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        StoreQuartetOutput<C>(y+pos,out,SpanBytes<T>(valid,pos));
        if(pos+step<end) {SetFlag<HardEvent::MTE3_V>(EVENT_ID2);}
    }
}

template <uint32_t C_VAL, bool IS_INVERSE, uint32_t PV_FIXED>
__aicore__ inline void RunDoubleBuffer(GM_ADDR x, GM_ADDR y, const BitPlaneTransformTilingData& td)
{
    // The small/medium schedules and all other permutations stay on the V54
    // incumbent. Only the measured rectangular eight/sixteen-channel inverse uses
    // the independently measured bank-padded quartet pipeline.
    if constexpr(IS_INVERSE && (C_VAL==8U || (C_VAL==16U && PV_FIXED>=9U))){
        RunQuartetInverse<C_VAL,PV_FIXED>(x,y,td);return;
    }

    const uint32_t logicalBytes=td.totalGroups*(32U*C_VAL);
    if constexpr (C_VAL==32U) {
        if (logicalBytes>=8U*1024U*1024U) {RunLongWide<32U,IS_INVERSE,15U>(x,y,td);return;}
    } else if constexpr (!IS_INVERSE && (C_VAL==4U || C_VAL==8U || C_VAL==16U)) {
        if (logicalBytes>=8U*1024U*1024U) {RunLongFwd<C_VAL,PV_FIXED>(x,y,td);return;}
    }
    // Use normal cache policy for both DMA endpoints. Large real-device
    // streams regressed with a write-bypass hint despite correct results.
    if constexpr (C_VAL==32U) { RunWideDuplex<IS_INVERSE,PV_FIXED>(x,y,td); return; }
    if constexpr (C_VAL==4U || C_VAL==8U || C_VAL==16U) { RunChannelDuplex<C_VAL,IS_INVERSE,PV_FIXED>(x,y,td); return; }
    constexpr uint32_t tBytes     = 2048U * PV_FIXED;
    constexpr bool VA_IN_B0       = (BUF_START + 2U * tBytes <= 65536U);
    constexpr uint32_t IO0_OFF    = VA_IN_B0 ? BUF_START : 4096U;
    constexpr uint32_t IO1_OFF    = IO0_OFF + tBytes;
    constexpr uint32_t WORK_OFF   = 65536U;
    constexpr uint32_t VA_OFF_DB  = VA_IN_B0 ? VA_OFF : Ceil512(WORK_OFF + tBytes);
    constexpr uint32_t TMP_OFF    = 131072U;
    constexpr uint32_t TMP_STRIDE = Ceil512(1024U * PV_FIXED) + 256U;
    static_assert(IO1_OFF + tBytes <= 65536U, "IO0/IO1 must fit inside Bank 0");
    static_assert((C_VAL == 1U) ? (WORK_OFF + 3U * tBytes <= 131072U)
        : (VA_IN_B0 ? (WORK_OFF + tBytes <= 131072U) : (VA_OFF_DB + 1024U <= 131072U)),
        "Bank 1 budget exceeded");
    static_assert(TMP_OFF + 4U * TMP_STRIDE <= UB_SAFE_LIMIT, "TMP must fit inside Bank 2");

    const uint32_t start = static_cast<uint32_t>(GetBlockIdx()) * tBytes;
    const uint32_t fullEnd = td.totalGroups * (32U*C_VAL);
    if (start >= fullEnd) { return; }
    const uint32_t stride = static_cast<uint32_t>(GetBlockNum()) * tBytes;
    const uint32_t validEnd = td.n * C_VAL;
    const uint32_t inEnd = IS_INVERSE ? fullEnd : validEnd;
    const uint32_t outEnd = IS_INVERSE ? validEnd : fullEnd;
    UbArena<UB_SAFE_LIMIT> arena;
    auto ub = arena.GetPtrOneShot();
    auto io0 = BPT_UB_ADDR(ub,IO0_OFF); auto io1=BPT_UB_ADDR(ub,IO1_OFF);
    auto work=BPT_UB_ADDR(ub,WORK_OFF); auto tmp=BPT_UB_ADDR(ub,TMP_OFF);
    LoadBytesRaw<!IS_INVERSE>(io0,x+start,SpanBytes<tBytes>(inEnd,start));
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if (start+stride < fullEnd) {
        LoadBytesRaw<!IS_INVERSE>(io1,x+start+stride,SpanBytes<tBytes>(inEnd,start+stride));
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    }
    SetupVaAndMasks<C_VAL,IS_INVERSE,true,PV_FIXED,VA_OFF_DB>(ub,io0,io0,work,tmp,PV_FIXED,tBytes,tBytes);
    for (uint32_t pos=start, slot=0U; pos<fullEnd; pos+=stride, slot^=1U) {
        const event_t ev=slot ? EVENT_ID1 : EVENT_ID0;
        auto io=slot ? io1 : io0;
        WaitFlag<HardEvent::MTE2_V>(ev);
        if constexpr (!IS_INVERSE && C_VAL!=1U) {
            if (pos+tBytes>validEnd) {
                const uint32_t full=SpanBytes<tBytes>(fullEnd,pos);
                const uint32_t padded=(validEnd-pos+31U)&~31U;
                if (padded<full) { ZeroUbTailVec<C_VAL>(io,padded,full,ev); }
            }
        }
        ComputeTile<C_VAL,IS_INVERSE,false,PV_FIXED,VA_OFF_DB,true>(ub,io,io,work,tmp,slot,PV_FIXED,0U);
        SetFlag<HardEvent::V_MTE3>(ev); WaitFlag<HardEvent::V_MTE3>(ev);
        StoreBytesRaw(y+pos,io,SpanBytes<tBytes>(outEnd,pos));
        const uint32_t ahead=pos+2U*stride;
        if (ahead<fullEnd) {
            SetFlag<HardEvent::MTE3_MTE2>(ev); WaitFlag<HardEvent::MTE3_MTE2>(ev);
            LoadBytesRaw<!IS_INVERSE>(io,x+ahead,SpanBytes<tBytes>(inEnd,ahead));
            SetFlag<HardEvent::MTE2_V>(ev);
        }
    }
}

// Also supports callers that supply a runtime tile choice.
template <uint32_t C, bool INV>
__aicore__ inline void RunStreamSized(GM_ADDR x, GM_ADDR y, const BitPlaneTransformTilingData& td)
{
    const uint32_t pv=td.packed&255U;
    if (pv<=7U) { RunDoubleBuffer<C,INV,7U>(x,y,td); }
    else if (pv<=9U || C==1U) { RunDoubleBuffer<C,INV,9U>(x,y,td); }
    else if constexpr (C!=1U) {
        if (pv<=11U) { RunDoubleBuffer<C,INV,11U>(x,y,td); }
        else if (pv<=13U) { RunDoubleBuffer<C,INV,13U>(x,y,td); }
        else { RunDoubleBuffer<C,INV,15U>(x,y,td); }
    }
}

template <uint32_t schMode>
__aicore__ inline void Run(GM_ADDR x, GM_ADDR y, const BitPlaneTransformTilingData& td)
{
    if constexpr (schMode == 0U)       { RunTinyScalar<false>(x, y, td); }
    else if constexpr (schMode == 1U)  { RunTinyScalar<true>(x, y, td); }
    else if constexpr (schMode == 2U)  { RunOneShot<1U,  false>(x, y, td); }
    else if constexpr (schMode == 3U)  { RunOneShot<4U,  false>(x, y, td); }
    else if constexpr (schMode == 4U)  { RunOneShot<8U,  false>(x, y, td); }
    else if constexpr (schMode == 5U)  { RunOneShot<16U, false>(x, y, td); }
    else if constexpr (schMode == 6U)  { RunOneShot<32U, false>(x, y, td); }
    else if constexpr (schMode == 7U)  { RunOneShot<1U,  true>(x, y, td); }
    else if constexpr (schMode == 8U)  { RunOneShot<4U,  true>(x, y, td); }
    else if constexpr (schMode == 9U)  { RunOneShot<8U,  true>(x, y, td); }
    else if constexpr (schMode == 10U) { RunOneShot<16U, true>(x, y, td); }
    else if constexpr (schMode == 11U) { RunOneShot<32U, true>(x, y, td); }
    else if constexpr (schMode >= 12U && schMode <= 21U) {
        constexpr uint32_t ix=(schMode-12U)%5U;
        RunStreamSized<ix==0U?1U:(2U<<ix),schMode>=17U>(x,y,td);
    }
    else if constexpr (schMode >= 22U && schMode <= 31U) {
        // One 2-KiB microtile: all transpose addresses and repeat counts are constants.
        constexpr uint32_t idx = (schMode - 22U) % 5U;
        constexpr uint32_t channels = idx == 0U ? 1U : (2U << idx);
        RunOneShot<channels, (schMode >= 27U), 1U>(x, y, td);
    }
    else if constexpr (schMode >= 92U) {
        constexpr uint32_t tag=schMode-92U, ix=tag%5U;
        constexpr uint32_t c=ix==0U ? 1U : (2U<<ix), pv=7U+2U*(tag/10U);
        if constexpr (c!=1U || pv<=9U) { RunDoubleBuffer<c,(tag%10U)>=5U,pv>(x,y,td); }
    }
}

} // namespace NsBitPlaneTransform

#endif // BITPLANETRANSFORM_H
