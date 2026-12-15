/*!
 * \file gf2k_mul_square.h
 * \brief High-performance Gf2kMulSquare Ascend C kernel implementation (V4)
 */

#ifndef GF2KMULSQUARE_H
#define GF2KMULSQUARE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "gf2k_mul_square_tiling_data.h"
#include "gf2k_mul_square_tiling_key.h"

namespace NsGf2kMulSquare {

using namespace AscendC;

// Reserve top 8 KB of 192 KB UB so AscendC CMPMASK/TMP_UB_OFFSET (184 KB) never collides.
constexpr uint32_t UB_SAFE_LIMIT = 184U * 1024U;

__aicore__ constexpr uint32_t CeilAlignU32(uint32_t x, uint32_t a)
{
    return ((x + a - 1U) / a) * a;
}

__aicore__ constexpr uint32_t Ceil512(uint32_t x)
{
    return CeilAlignU32(x, 512U);
}

template <uint32_t TOTAL_UB>
struct UbArena {
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    __aicore__ inline LocalTensor<uint8_t> Get()
    {
        static_assert(TOTAL_UB <= UB_SAFE_LIMIT, "UB budget exceeded");
        pipe.InitBuffer(buf, TOTAL_UB);
        ResetMask();
        return buf.Get<uint8_t>();
    }
    __aicore__ inline __ubuf__ uint8_t* GetPtr()
    {
        LocalTensor<uint8_t> mem = Get();
        return reinterpret_cast<__ubuf__ uint8_t*>(mem.GetPhyAddr());
    }
    __aicore__ inline __ubuf__ uint8_t* GetPtrScalar()
    {
        return GetPtr();
    }
#else
    __aicore__ inline LocalTensor<uint8_t> Get()
    {
        static_assert(TOTAL_UB <= UB_SAFE_LIMIT, "UB budget exceeded");
        AscendCUtils::InitSocStateImpl();
        ResetMask();
        return LocalTensor<uint8_t>(TPosition::VECCALC, 0, TOTAL_UB);
    }
    __aicore__ inline __ubuf__ uint8_t* GetPtr()
    {
        static_assert(TOTAL_UB <= UB_SAFE_LIMIT, "UB budget exceeded");
        AscendCUtils::InitSocStateImpl();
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
__aicore__ inline void LoadBytesRaw(__ubuf__ uint8_t* dst, __gm__ uint8_t* src, uint32_t bytes)
{
    if ASCEND_IS_AIV {
        if (bytes == 0U) {
            return;
        }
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

__aicore__ inline void StoreBytesRaw(__gm__ uint8_t* dst, __ubuf__ uint8_t* src, uint32_t bytes)
{
    if ASCEND_IS_AIV {
        if (bytes == 0U) {
            return;
        }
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

__aicore__ inline __ubuf__ int16_t* UbI16(__ubuf__ uint8_t* ub, uint32_t byteOff)
{
    return reinterpret_cast<__ubuf__ int16_t*>(ub + byteOff);
}

__aicore__ inline __ubuf__ uint16_t* UbU16(__ubuf__ uint8_t* ub, uint32_t byteOff)
{
    return reinterpret_cast<__ubuf__ uint16_t*>(ub + byteOff);
}

__aicore__ inline __ubuf__ int32_t* UbI32(__ubuf__ uint8_t* ub, uint32_t byteOff)
{
    return reinterpret_cast<__ubuf__ int32_t*>(ub + byteOff);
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

__aicore__ inline void RestoreFullMask16()
{
    if ASCEND_IS_AIV {
        set_vector_mask(~0ULL, ~0ULL);
    }
}

__aicore__ inline void SetElemMask16(uint32_t elems)
{
    if ASCEND_IS_AIV {
        const uint64_t lo = (elems >= 64U) ? ~0ULL : ((1ULL << elems) - 1ULL);
        const uint64_t hi = (elems <= 64U) ? 0ULL : ((elems >= 128U) ? ~0ULL : ((1ULL << (elems - 64U)) - 1ULL));
        set_vector_mask(hi, lo);
    }
}

__aicore__ inline void RawBarV()
{
    if ASCEND_IS_AIV {
        pipe_barrier(PIPE_V);
    }
}

__aicore__ inline void RawDup16(__ubuf__ int16_t* dst, int16_t val, uint8_t reps,
    uint16_t dstBlk = 1U, uint8_t dstRep = 8U)
{
    if ASCEND_IS_AIV {
        vector_dup(dst, val, reps, dstBlk, 1U, dstRep, 0U);
    }
}

__aicore__ inline void RawDup32(__ubuf__ int32_t* dst, int32_t val, uint8_t reps,
    uint16_t dstBlk = 1U, uint8_t dstRep = 8U)
{
    if ASCEND_IS_AIV {
        vector_dup(dst, val, reps, dstBlk, 1U, dstRep, 0U);
    }
}

__aicore__ inline void RawAnd16(__ubuf__ int16_t* dst, __ubuf__ int16_t* s0, __ubuf__ int16_t* s1, uint8_t reps,
    uint16_t dstBlk = 1U, uint16_t s0Blk = 1U, uint16_t s1Blk = 1U,
    uint8_t dstRep = 8U, uint8_t s0Rep = 8U, uint8_t s1Rep = 8U)
{
    if ASCEND_IS_AIV {
        vand(dst, s0, s1, reps, dstBlk, s0Blk, s1Blk, dstRep, s0Rep, s1Rep);
    }
}

__aicore__ inline void RawOr16(__ubuf__ int16_t* dst, __ubuf__ int16_t* s0, __ubuf__ int16_t* s1, uint8_t reps,
    uint16_t dstBlk = 1U, uint16_t s0Blk = 1U, uint16_t s1Blk = 1U,
    uint8_t dstRep = 8U, uint8_t s0Rep = 8U, uint8_t s1Rep = 8U)
{
    if ASCEND_IS_AIV {
        vor(dst, s0, s1, reps, dstBlk, s0Blk, s1Blk, dstRep, s0Rep, s1Rep);
    }
}

__aicore__ inline void RawSub16(__ubuf__ int16_t* dst, __ubuf__ int16_t* s0, __ubuf__ int16_t* s1, uint8_t reps,
    uint16_t dstBlk = 1U, uint16_t s0Blk = 1U, uint16_t s1Blk = 1U,
    uint8_t dstRep = 8U, uint8_t s0Rep = 8U, uint8_t s1Rep = 8U)
{
    if ASCEND_IS_AIV {
        vsub(dst, s0, s1, reps, dstBlk, s0Blk, s1Blk, dstRep, s0Rep, s1Rep);
    }
}

__aicore__ inline void RawAdd16(__ubuf__ int16_t* dst, __ubuf__ int16_t* s0, __ubuf__ int16_t* s1, uint8_t reps,
    uint8_t dstRep = 8U, uint8_t s0Rep = 8U, uint8_t s1Rep = 8U)
{
    if ASCEND_IS_AIV {
        vadd(dst, s0, s1, reps, 1U, 1U, 1U, dstRep, s0Rep, s1Rep);
    }
}

__aicore__ inline void RawAdd32(__ubuf__ int32_t* dst, __ubuf__ int32_t* s0, __ubuf__ int32_t* s1, uint8_t reps,
    uint8_t dstRep = 8U, uint8_t s0Rep = 8U, uint8_t s1Rep = 8U)
{
    if ASCEND_IS_AIV {
        vadd(dst, s0, s1, reps, 1U, 1U, 1U, dstRep, s0Rep, s1Rep);
    }
}

__aicore__ inline void RawMul32(__ubuf__ int32_t* dst, __ubuf__ int32_t* s0, __ubuf__ int32_t* s1, uint8_t reps,
    uint8_t dstRep = 8U, uint8_t s0Rep = 8U, uint8_t s1Rep = 8U)
{
    if ASCEND_IS_AIV {
        vmul(dst, s0, s1, reps, 1U, 1U, 1U, dstRep, s0Rep, s1Rep);
    }
}

__aicore__ inline void RawMuls16(__ubuf__ int16_t* dst, __ubuf__ int16_t* src, int16_t val, uint8_t reps,
    uint16_t dstRep = 8U, uint16_t srcRep = 8U)
{
    if ASCEND_IS_AIV {
        vmuls(dst, src, val, reps, 1U, 1U, dstRep, srcRep);
    }
}

__aicore__ inline void RawMul16(__ubuf__ int16_t* dst, __ubuf__ int16_t* s0, __ubuf__ int16_t* s1, uint8_t reps,
    uint8_t dstRep = 8U, uint8_t s0Rep = 8U, uint8_t s1Rep = 8U)
{
    if ASCEND_IS_AIV {
        vmul(dst, s0, s1, reps, 1U, 1U, 1U, dstRep, s0Rep, s1Rep);
    }
}

__aicore__ inline void RawAdds16(__ubuf__ int16_t* dst, __ubuf__ int16_t* src, int16_t val, uint8_t reps,
    uint16_t dstRep = 8U, uint16_t srcRep = 8U)
{
    if ASCEND_IS_AIV {
        vadds(dst, src, val, reps, 1U, 1U, dstRep, srcRep);
    }
}

__aicore__ inline void RawMaxs16(__ubuf__ int16_t* dst, __ubuf__ int16_t* src, int16_t val, uint8_t reps,
    uint16_t dstRep = 8U, uint16_t srcRep = 8U)
{
    if ASCEND_IS_AIV {
        vmaxs(dst, src, val, reps, 1U, 1U, dstRep, srcRep, false, false);
    }
}

__aicore__ inline void RawShl16(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* src, uint16_t shift, uint8_t reps,
    uint16_t dstBlk = 1U, uint16_t srcBlk = 1U, uint16_t dstRep = 8U, uint16_t srcRep = 8U)
{
    if ASCEND_IS_AIV {
        vshl(dst, src, static_cast<uint32_t>(shift), reps, dstBlk, srcBlk, dstRep, srcRep);
    }
}

__aicore__ inline void RawShr16(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* src, uint16_t shift, uint8_t reps,
    uint16_t dstBlk = 1U, uint16_t srcBlk = 1U, uint16_t dstRep = 8U, uint16_t srcRep = 8U)
{
    if ASCEND_IS_AIV {
        vshr(dst, src, static_cast<uint32_t>(shift), reps, dstBlk, srcBlk, dstRep, srcRep, false);
    }
}

__aicore__ inline void RawShl32(__ubuf__ uint32_t* dst, __ubuf__ uint32_t* src, uint32_t shift, uint8_t reps,
    uint16_t dstBlk = 1U, uint16_t srcBlk = 1U, uint16_t dstRep = 8U, uint16_t srcRep = 8U)
{
    if ASCEND_IS_AIV {
        vshl(dst, src, shift, reps, dstBlk, srcBlk, dstRep, srcRep);
    }
}

__aicore__ inline void RawShr32(__ubuf__ uint32_t* dst, __ubuf__ uint32_t* src, uint32_t shift, uint8_t reps,
    uint16_t dstBlk = 1U, uint16_t srcBlk = 1U, uint16_t dstRep = 8U, uint16_t srcRep = 8U)
{
    if ASCEND_IS_AIV {
        vshr(dst, src, shift, reps, dstBlk, srcBlk, dstRep, srcRep, false);
    }
}

__aicore__ inline void RawCopyVecs(__ubuf__ int16_t* dst, __ubuf__ int16_t* src, uint32_t numVecs)
{
    for (uint32_t off = 0U; off < numVecs; off += 255U) {
        const uint8_t reps = static_cast<uint8_t>((numVecs - off > 255U) ? 255U : (numVecs - off));
        const uint32_t eOff = off * 128U;
        RawOr16(dst + eOff, src + eOff, src + eOff, reps);
    }
}

__aicore__ inline void RawAndVecs(__ubuf__ int16_t* dst, __ubuf__ int16_t* s0, __ubuf__ int16_t* s1, uint32_t numVecs)
{
    for (uint32_t off = 0U; off < numVecs; off += 255U) {
        const uint8_t reps = static_cast<uint8_t>((numVecs - off > 255U) ? 255U : (numVecs - off));
        const uint32_t eOff = off * 128U;
        RawAnd16(dst + eOff, s0 + eOff, s1 + eOff, reps);
    }
}

__aicore__ inline void RawOrVecs(__ubuf__ int16_t* dst, __ubuf__ int16_t* s0, __ubuf__ int16_t* s1, uint32_t numVecs)
{
    for (uint32_t off = 0U; off < numVecs; off += 255U) {
        const uint8_t reps = static_cast<uint8_t>((numVecs - off > 255U) ? 255U : (numVecs - off));
        const uint32_t eOff = off * 128U;
        RawOr16(dst + eOff, s0 + eOff, s1 + eOff, reps);
    }
}

__aicore__ inline void RawSubVecs(__ubuf__ int16_t* dst, __ubuf__ int16_t* s0, __ubuf__ int16_t* s1, uint32_t numVecs)
{
    for (uint32_t off = 0U; off < numVecs; off += 255U) {
        const uint8_t reps = static_cast<uint8_t>((numVecs - off > 255U) ? 255U : (numVecs - off));
        const uint32_t eOff = off * 128U;
        RawSub16(dst + eOff, s0 + eOff, s1 + eOff, reps);
    }
}

__aicore__ inline void RawShlVecs(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* src, uint16_t shift, uint32_t numVecs)
{
    for (uint32_t off = 0U; off < numVecs; off += 255U) {
        const uint8_t reps = static_cast<uint8_t>((numVecs - off > 255U) ? 255U : (numVecs - off));
        const uint32_t eOff = off * 128U;
        RawShl16(dst + eOff, src + eOff, shift, reps);
    }
}

__aicore__ inline void RawShrVecs(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* src, uint16_t shift, uint32_t numVecs)
{
    for (uint32_t off = 0U; off < numVecs; off += 255U) {
        const uint8_t reps = static_cast<uint8_t>((numVecs - off > 255U) ? 255U : (numVecs - off));
        const uint32_t eOff = off * 128U;
        RawShr16(dst + eOff, src + eOff, shift, reps);
    }
}

__aicore__ inline void RawXorVecs(__ubuf__ int16_t* dst, __ubuf__ int16_t* s0, __ubuf__ int16_t* s1,
    __ubuf__ int16_t* t0, __ubuf__ int16_t* t1, uint32_t numVecs)
{
    if (numVecs == 0U) {
        return;
    }
    RawOrVecs(t0, s0, s1, numVecs);
    RawAndVecs(t1, s0, s1, numVecs);
    RawBarV();
    RawSubVecs(dst, t0, t1, numVecs);
    RawBarV();
}

__aicore__ inline void RawXorPairVecs(__ubuf__ int16_t* dstA, __ubuf__ int16_t* a0, __ubuf__ int16_t* a1,
    __ubuf__ int16_t* dstB, __ubuf__ int16_t* b0, __ubuf__ int16_t* b1,
    __ubuf__ int16_t* t0A, __ubuf__ int16_t* t1A, __ubuf__ int16_t* t0B, __ubuf__ int16_t* t1B,
    uint32_t numVecs)
{
    if (numVecs == 0U) {
        return;
    }
    RawOrVecs(t0A, a0, a1, numVecs);
    RawAndVecs(t1A, a0, a1, numVecs);
    RawOrVecs(t0B, b0, b1, numVecs);
    RawAndVecs(t1B, b0, b1, numVecs);
    RawBarV();
    RawSubVecs(dstA, t0A, t1A, numVecs);
    RawSubVecs(dstB, t0B, t1B, numVecs);
    RawBarV();
}

__aicore__ inline void RawOrAndCount(__ubuf__ int16_t* tOr, __ubuf__ int16_t* tAnd,
    __ubuf__ int16_t* s0, __ubuf__ int16_t* s1, uint32_t countU16)
{
    const uint32_t fullVecs = countU16 / 128U;
    const uint32_t rem = countU16 - fullVecs * 128U;
    if (fullVecs > 0U) {
        RawOrVecs(tOr, s0, s1, fullVecs);
        RawAndVecs(tAnd, s0, s1, fullVecs);
    }
    if (rem > 0U) {
        const uint32_t off = fullVecs * 128U;
        SetElemMask16(rem);
        RawOr16(tOr + off, s0 + off, s1 + off, 1U);
        RawAnd16(tAnd + off, s0 + off, s1 + off, 1U);
        RestoreFullMask16();
    }
}

__aicore__ inline void RawSubCount(__ubuf__ int16_t* dst, __ubuf__ int16_t* s0, __ubuf__ int16_t* s1,
    uint32_t countU16)
{
    const uint32_t fullVecs = countU16 / 128U;
    const uint32_t rem = countU16 - fullVecs * 128U;
    if (fullVecs > 0U) {
        RawSubVecs(dst, s0, s1, fullVecs);
    }
    if (rem > 0U) {
        const uint32_t off = fullVecs * 128U;
        SetElemMask16(rem);
        RawSub16(dst + off, s0 + off, s1 + off, 1U);
        RestoreFullMask16();
    }
}

__aicore__ inline void RawXorCount(__ubuf__ int16_t* dst, __ubuf__ int16_t* s0, __ubuf__ int16_t* s1,
    __ubuf__ int16_t* t0, __ubuf__ int16_t* t1, uint32_t countU16)
{
    if (countU16 == 0U) {
        return;
    }
    RawOrAndCount(t0, t1, s0, s1, countU16);
    RawBarV();
    RawSubCount(dst, t0, t1, countU16);
    RawBarV();
}

__aicore__ inline void RawInitDualMask16(__ubuf__ int16_t* mask512, uint16_t val)
{
    RawDup16(mask512, static_cast<int16_t>(val), 2U, 1U, 8U);
}

__aicore__ inline void RawInitDualMask32(__ubuf__ int32_t* mask512, int32_t val)
{
    RawDup32(mask512, val, 2U, 1U, 8U);
}

// 0%-RR broadcast AND for contiguous `src` of `numVecs` 256B vectors (0 barriers, 0 MOVEMASK).
template <bool SRC_AT_256 = false>
__aicore__ inline void RawAndMask0RR(__ubuf__ int16_t* dst, __ubuf__ int16_t* src,
    __ubuf__ int16_t* mask512, uint32_t numVecs)
{
    __ubuf__ int16_t* const mEven = SRC_AT_256 ? mask512 : (mask512 + 128U);
    __ubuf__ int16_t* const mOdd = SRC_AT_256 ? (mask512 + 128U) : mask512;
    const uint32_t evenCnt = (numVecs + 1U) / 2U;
    const uint32_t oddCnt = numVecs / 2U;

    for (uint32_t v = 0U; v < evenCnt; v += 255U) {
        const uint8_t reps = static_cast<uint8_t>((evenCnt - v > 255U) ? 255U : (evenCnt - v));
        const uint32_t off = v * 256U;
        RawAnd16(dst + off, src + off, mEven, reps, 1U, 1U, 1U, 16U, 16U, 0U);
    }
    for (uint32_t v = 0U; v < oddCnt; v += 255U) {
        const uint8_t reps = static_cast<uint8_t>((oddCnt - v > 255U) ? 255U : (oddCnt - v));
        const uint32_t off = v * 256U + 128U;
        RawAnd16(dst + off, src + off, mOdd, reps, 1U, 1U, 1U, 16U, 16U, 0U);
    }
}

// Branchless 0%-RR broadcast AND for guaranteed-even numVecs = 2 * halfReps (1 <= halfReps <= 255).
template <bool SRC_AT_256 = false>
__aicore__ inline void RawAndMask0RREven(__ubuf__ int16_t* dst, __ubuf__ int16_t* src,
    __ubuf__ int16_t* mask512, uint8_t halfReps)
{
    if ASCEND_IS_AIV {
        __ubuf__ int16_t* const mEven = SRC_AT_256 ? mask512 : (mask512 + 128U);
        __ubuf__ int16_t* const mOdd = SRC_AT_256 ? (mask512 + 128U) : mask512;
        vand(dst, src, mEven, halfReps, 1U, 1U, 1U, 16U, 16U, 0U);
        vand(dst + 128U, src + 128U, mOdd, halfReps, 1U, 1U, 1U, 16U, 16U, 0U);
    }
}

template <bool SRC_AT_256 = false>
__aicore__ inline void RawAndMask32_0RR(__ubuf__ int32_t* dst, __ubuf__ int32_t* src,
    __ubuf__ int32_t* mask512, uint32_t numVecs)
{
    RawAndMask0RR<SRC_AT_256>(reinterpret_cast<__ubuf__ int16_t*>(dst),
        reinterpret_cast<__ubuf__ int16_t*>(src),
        reinterpret_cast<__ubuf__ int16_t*>(mask512), numVecs);
}

template <bool SRC_AT_256 = false>
__aicore__ inline void RawMulMask32_0RR(__ubuf__ int32_t* dst, __ubuf__ int32_t* src,
    __ubuf__ int32_t* mask512, uint32_t numVecs)
{
    if ASCEND_IS_AIV {
        __ubuf__ int32_t* const mEven = SRC_AT_256 ? mask512 : (mask512 + 64U);
        __ubuf__ int32_t* const mOdd = SRC_AT_256 ? (mask512 + 64U) : mask512;
        const uint32_t evenCnt = (numVecs + 1U) / 2U;
        const uint32_t oddCnt = numVecs / 2U;

        for (uint32_t v = 0U; v < evenCnt; v += 255U) {
            const uint8_t reps = static_cast<uint8_t>((evenCnt - v > 255U) ? 255U : (evenCnt - v));
            const uint32_t off = v * 128U;
            vmul(dst + off, src + off, mEven, reps, 1U, 1U, 1U, 16U, 16U, 0U);
        }
        for (uint32_t v = 0U; v < oddCnt; v += 255U) {
            const uint8_t reps = static_cast<uint8_t>((oddCnt - v > 255U) ? 255U : (oddCnt - v));
            const uint32_t off = v * 128U + 64U;
            vmul(dst + off, src + off, mOdd, reps, 1U, 1U, 1U, 16U, 16U, 0U);
        }
    }
}

// Zero-stack register-packed VA table builders (32B aligned UB addresses).
__aicore__ inline void BuildRawVaTable(__ubuf__ uint64_t* dstU64, __ubuf__ uint16_t* rawBase)
{
    if ASCEND_IS_AIV {
        const uint64_t baseBlk = reinterpret_cast<uint64_t>(rawBase) >> 5U;
        for (uint32_t g = 0U; g < 4U; ++g) {
            const uint64_t b = baseBlk + static_cast<uint64_t>(g * 4U);
            dstU64[g] = (b & 0xFFFFULL)
                | (((b + 1ULL) & 0xFFFFULL) << 16U)
                | (((b + 2ULL) & 0xFFFFULL) << 32U)
                | (((b + 3ULL) & 0xFFFFULL) << 48U);
        }
    }
}

__aicore__ inline void BuildColVaTable(__ubuf__ uint64_t* dstU64, __ubuf__ uint16_t* colBase,
    uint32_t colU16, uint32_t qU16)
{
    if ASCEND_IS_AIV {
        const uint64_t baseBlk = reinterpret_cast<uint64_t>(colBase) >> 5U;
        const uint64_t colBlk = static_cast<uint64_t>(colU16 >> 4U);
        const uint64_t qBlk = static_cast<uint64_t>(qU16 >> 4U);
        for (uint32_t q = 0U; q < 2U; ++q) {
            const uint64_t qb = baseBlk + static_cast<uint64_t>(q) * qBlk;
            dstU64[q * 2U + 0U] = (qb & 0xFFFFULL)
                | (((qb + colBlk) & 0xFFFFULL) << 16U)
                | (((qb + 2ULL * colBlk) & 0xFFFFULL) << 32U)
                | (((qb + 3ULL * colBlk) & 0xFFFFULL) << 48U);
            const uint64_t qb4 = qb + 4ULL * colBlk;
            dstU64[q * 2U + 1U] = (qb4 & 0xFFFFULL)
                | (((qb4 + colBlk) & 0xFFFFULL) << 16U)
                | (((qb4 + 2ULL * colBlk) & 0xFFFFULL) << 32U)
                | (((qb4 + 3ULL * colBlk) & 0xFFFFULL) << 48U);
        }
    }
}

__aicore__ inline void RawVnchwconvB16Va(__ubuf__ uint64_t* vaDst, __ubuf__ uint64_t* vaSrc,
    uint8_t reps, uint16_t dstRep, uint16_t srcRep)
{
    if ASCEND_IS_AIV {
        vld_va_reg(VA0, vaDst, L128);
        vld_va_reg(VA1, vaDst, H128);
        vld_va_reg(VA2, vaSrc, L128);
        vld_va_reg(VA3, vaSrc, H128);
        scatter_vnchwconv_b16(VA0, VA2, reps, dstRep, srcRep);
        pipe_barrier(PIPE_V);
    }
}

// Offset-based 0%-RR 7-scratch Sb4 (cExp @ 0 mod 512, aExp @ 0 mod 512, bExp @ 256 mod 512, scr7 @ 256 mod 512).
__aicore__ inline void Sb4Fast7Scr0RR(__ubuf__ uint8_t* base, uint32_t cOff, uint32_t aOff,
    uint32_t bOff, uint32_t scrOff, uint32_t rVecs, uint32_t aVecs)
{
    if ASCEND_IS_AIV {
        const uint32_t R = rVecs * 256U; // byte stride of cExp / scr7 (odd vecs -> 256B parity flip per slot)
        const uint32_t A = aVecs * 256U; // byte stride of aExp / bExp (even vecs -> uniform parity)
        const uint8_t NV = static_cast<uint8_t>(rVecs);
        // Wave 0a: 7 ANDs using a0 or b0
        vand(UbI16(base, cOff + 0U * R), UbI16(base, aOff + 0U * A), UbI16(base, bOff + 0U * A), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(base, cOff + 1U * R), UbI16(base, aOff + 0U * A), UbI16(base, bOff + 1U * A), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(base, cOff + 2U * R), UbI16(base, aOff + 0U * A), UbI16(base, bOff + 2U * A), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(base, cOff + 3U * R), UbI16(base, aOff + 0U * A), UbI16(base, bOff + 3U * A), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(base, scrOff + 1U * R), UbI16(base, aOff + 1U * A), UbI16(base, bOff + 0U * A), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(base, scrOff + 2U * R), UbI16(base, aOff + 2U * A), UbI16(base, bOff + 0U * A), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(base, scrOff + 5U * R), UbI16(base, aOff + 3U * A), UbI16(base, bOff + 0U * A), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        // Wave 0b: remaining 9 ANDs (dead a0 @ 0 receives a3&b2, dead b0 @ 256 receives a3&b1)
        vand(UbI16(base, scrOff + 0U * R), UbI16(base, aOff + 1U * A), UbI16(base, bOff + 1U * A), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(base, scrOff + 3U * R), UbI16(base, aOff + 1U * A), UbI16(base, bOff + 2U * A), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(base, scrOff + 4U * R), UbI16(base, aOff + 2U * A), UbI16(base, bOff + 1U * A), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(base, cOff + 4U * R), UbI16(base, aOff + 1U * A), UbI16(base, bOff + 3U * A), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(base, scrOff + 6U * R), UbI16(base, aOff + 2U * A), UbI16(base, bOff + 2U * A), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(base, bOff + 0U * A), UbI16(base, aOff + 3U * A), UbI16(base, bOff + 1U * A), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(base, cOff + 5U * R), UbI16(base, aOff + 2U * A), UbI16(base, bOff + 3U * A), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(base, aOff + 0U * A), UbI16(base, aOff + 3U * A), UbI16(base, bOff + 2U * A), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(base, cOff + 6U * R), UbI16(base, aOff + 3U * A), UbI16(base, bOff + 3U * A), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        // Wave 1: d2^s0, d3^s3, s4^s5 using dead a1..a3, b1..b3
        vor(UbI16(base, aOff + 1U * A), UbI16(base, cOff + 2U * R), UbI16(base, scrOff + 0U * R), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(base, bOff + 1U * A), UbI16(base, cOff + 2U * R), UbI16(base, scrOff + 0U * R), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(base, aOff + 2U * A), UbI16(base, cOff + 3U * R), UbI16(base, scrOff + 3U * R), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(base, bOff + 2U * A), UbI16(base, cOff + 3U * R), UbI16(base, scrOff + 3U * R), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(base, aOff + 3U * A), UbI16(base, scrOff + 4U * R), UbI16(base, scrOff + 5U * R), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(base, bOff + 3U * A), UbI16(base, scrOff + 4U * R), UbI16(base, scrOff + 5U * R), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        // Wave 2: Sub d2, d3, s5 + Or/And d4^s6 into dead s3, s4
        vsub(UbI16(base, cOff + 2U * R), UbI16(base, aOff + 1U * A), UbI16(base, bOff + 1U * A), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(UbI16(base, cOff + 3U * R), UbI16(base, aOff + 2U * A), UbI16(base, bOff + 2U * A), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(UbI16(base, scrOff + 5U * R), UbI16(base, aOff + 3U * A), UbI16(base, bOff + 3U * A), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(base, scrOff + 3U * R), UbI16(base, cOff + 4U * R), UbI16(base, scrOff + 6U * R), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(base, scrOff + 4U * R), UbI16(base, cOff + 4U * R), UbI16(base, scrOff + 6U * R), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        // Wave 3: Sub d4 + Or/And d1^s1, d2^s2, d3^s5, d5^a0
        vsub(UbI16(base, cOff + 4U * R), UbI16(base, scrOff + 3U * R), UbI16(base, scrOff + 4U * R), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(base, aOff + 1U * A), UbI16(base, cOff + 1U * R), UbI16(base, scrOff + 1U * R), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(base, bOff + 1U * A), UbI16(base, cOff + 1U * R), UbI16(base, scrOff + 1U * R), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(base, aOff + 2U * A), UbI16(base, cOff + 2U * R), UbI16(base, scrOff + 2U * R), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(base, bOff + 2U * A), UbI16(base, cOff + 2U * R), UbI16(base, scrOff + 2U * R), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(base, aOff + 3U * A), UbI16(base, cOff + 3U * R), UbI16(base, scrOff + 5U * R), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(base, bOff + 3U * A), UbI16(base, cOff + 3U * R), UbI16(base, scrOff + 5U * R), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(base, scrOff + 0U * R), UbI16(base, cOff + 5U * R), UbI16(base, aOff + 0U * A), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(base, scrOff + 6U * R), UbI16(base, cOff + 5U * R), UbI16(base, aOff + 0U * A), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        // Wave 4: Sub d1, d2, d3, d5 + Or/And d4^b0
        vsub(UbI16(base, cOff + 1U * R), UbI16(base, aOff + 1U * A), UbI16(base, bOff + 1U * A), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(UbI16(base, cOff + 2U * R), UbI16(base, aOff + 2U * A), UbI16(base, bOff + 2U * A), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(UbI16(base, cOff + 3U * R), UbI16(base, aOff + 3U * A), UbI16(base, bOff + 3U * A), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(UbI16(base, cOff + 5U * R), UbI16(base, scrOff + 0U * R), UbI16(base, scrOff + 6U * R), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(base, scrOff + 3U * R), UbI16(base, cOff + 4U * R), UbI16(base, bOff + 0U * A), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(base, scrOff + 4U * R), UbI16(base, cOff + 4U * R), UbI16(base, bOff + 0U * A), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        // Wave 5: Sub d4
        vsub(UbI16(base, cOff + 4U * R), UbI16(base, scrOff + 3U * R), UbI16(base, scrOff + 4U * R), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
    }
}

// ============================================================================
// Engine 0: Fast Multi-Core Scalar & SWAR64 Paths (schMode 0, 9, 10, 11, 12)
// ============================================================================
__aicore__ inline uint64_t Sq8Swar64(uint64_t a)
{
    const uint64_t lo = a & 0x0F0F0F0F0F0F0F0FULL;
    const uint64_t e05 = ((lo & 0x0505050505050505ULL) * 5ULL) & 0x1111111111111111ULL;
    const uint64_t e0A = ((lo & 0x0A0A0A0A0A0A0A0AULL) * 10ULL) & 0x4444444444444444ULL;
    uint64_t r = e05 | e0A;
    r ^= ((a >> 4U) & 0x0101010101010101ULL) * 0x1BULL;
    r ^= ((a >> 5U) & 0x0101010101010101ULL) * 0x6CULL;
    r ^= ((a >> 6U) & 0x0101010101010101ULL) * 0xABULL;
    r ^= ((a >> 7U) & 0x0101010101010101ULL) * 0x9AULL;
    return r;
}

__aicore__ inline uint64_t Mul8Swar64(uint64_t a, uint64_t b)
{
    constexpr uint64_t M01 = 0x0101010101010101ULL;
    constexpr uint64_t MFE = 0xFEFEFEFEFEFEFEFEULL;
    uint64_t res = a & ((b & M01) * 0xFFULL);
    for (uint32_t bit = 1U; bit < 8U; ++bit) {
        const uint64_t hi = (a >> 7U) & M01;
        a = ((a << 1U) & MFE) ^ (hi * 0x1BULL);
        res ^= a & (((b >> bit) & M01) * 0xFFULL);
    }
    return res;
}

__aicore__ inline uint64_t Dilate32(uint32_t x)
{
    uint64_t r = static_cast<uint64_t>(x);
    r = (r | (r << 16U)) & 0x0000FFFF0000FFFFULL;
    r = (r | (r << 8U)) & 0x00FF00FF00FF00FFULL;
    r = (r | (r << 4U)) & 0x0F0F0F0F0F0F0F0FULL;
    r = (r | (r << 2U)) & 0x3333333333333333ULL;
    r = (r | (r << 1U)) & 0x5555555555555555ULL;
    return r;
}

__aicore__ inline void Dilate64(uint64_t x, uint64_t& lo, uint64_t& hi)
{
    lo = Dilate32(static_cast<uint32_t>(x & 0xFFFFFFFFULL));
    hi = Dilate32(static_cast<uint32_t>(x >> 32U));
}

__aicore__ inline void Reduce128Scalar(uint64_t z0, uint64_t z1, uint64_t z2, uint64_t z3,
    uint64_t& r0, uint64_t& r1)
{
    const uint64_t t2 = z2 ^ (z3 >> 63U) ^ (z3 >> 62U) ^ (z3 >> 57U);
    const uint64_t t1 = z1 ^ z3 ^ (z3 << 1U) ^ (z3 << 2U) ^ (z3 << 7U);
    r1 = t1 ^ (t2 >> 63U) ^ (t2 >> 62U) ^ (t2 >> 57U);
    r0 = z0 ^ t2 ^ (t2 << 1U) ^ (t2 << 2U) ^ (t2 << 7U);
}

struct U128Pair {
    uint64_t lo;
    uint64_t hi;
};

__aicore__ inline uint64_t Clmul32ScalarM4(uint64_t a, uint64_t b,
    uint64_t m0, uint64_t m1, uint64_t m2, uint64_t m3)
{
    const uint64_t b0 = b & m0;
    const uint64_t b1 = b & m1;
    const uint64_t b2 = b & m2;
    const uint64_t b3 = b & m3;
    uint64_t t = a & m0;
    uint64_t p0 = t * b0;
    uint64_t p1 = t * b1;
    uint64_t p2 = t * b2;
    uint64_t p3 = t * b3;
    t = a & m1;
    p0 ^= t * b3;
    p1 ^= t * b0;
    p2 ^= t * b1;
    p3 ^= t * b2;
    t = a & m2;
    p0 ^= t * b2;
    p1 ^= t * b3;
    p2 ^= t * b0;
    p3 ^= t * b1;
    t = a & m3;
    p0 ^= t * b1;
    p1 ^= t * b2;
    p2 ^= t * b3;
    p3 ^= t * b0;
    return (p0 & m0) | (p1 & m1) | (p2 & m2) | (p3 & m3);
}

__aicore__ inline void Clmul64ScalarM4(uint64_t a, uint64_t b,
    uint64_t m0, uint64_t m1, uint64_t m2, uint64_t m3, uint64_t& lo, uint64_t& hi)
{
    const uint64_t aLo = static_cast<uint64_t>(static_cast<uint32_t>(a));
    const uint64_t bLo = static_cast<uint64_t>(static_cast<uint32_t>(b));
    const uint64_t aHi = a >> 32U;
    const uint64_t bHi = b >> 32U;
    const uint64_t z0 = Clmul32ScalarM4(aLo, bLo, m0, m1, m2, m3);
    const uint64_t z2 = Clmul32ScalarM4(aHi, bHi, m0, m1, m2, m3);
    const uint64_t z1 = Clmul32ScalarM4(aLo ^ aHi, bLo ^ bHi, m0, m1, m2, m3) ^ z0 ^ z2;
    lo = z0 ^ (z1 << 32U);
    hi = z2 ^ (z1 >> 32U);
}

__aicore__ inline void Mul128RowMidFirstM4(
    __ubuf__ const uint64_t* aRow, __ubuf__ const uint64_t* bRow, __ubuf__ uint64_t* cRow,
    uint64_t m0, uint64_t m1, uint64_t m2, uint64_t m3)
{
    uint64_t Z0 = 0ULL, Z1 = 0ULL, Z2 = 0ULL, Z3 = 0ULL;
    uint64_t lo = 0ULL, hi = 0ULL;
    Clmul64ScalarM4(aRow[0], bRow[0], m0, m1, m2, m3, lo, hi);
    Z0 = lo;
    Z1 = lo ^ hi;
    Z2 = hi;
    Clmul64ScalarM4(aRow[1], bRow[1], m0, m1, m2, m3, lo, hi);
    Z1 ^= lo;
    Z2 ^= lo ^ hi;
    Z3 = hi;
    Clmul64ScalarM4(aRow[0] ^ aRow[1], bRow[0] ^ bRow[1], m0, m1, m2, m3, lo, hi);
    Z1 ^= lo;
    Z2 ^= hi;
    uint64_t r0 = 0ULL, r1 = 0ULL;
    Reduce128Scalar(Z0, Z1, Z2, Z3, r0, r1);
    cRow[0] = r0;
    cRow[1] = r1;
}

__aicore__ inline void Mul128RowM4Compact(
    __ubuf__ const uint64_t* aRow, __ubuf__ const uint64_t* bRow, __ubuf__ uint64_t* cRow)
{
    const uint64_t m0 = 0x1111111111111111ULL;
    const uint64_t m1 = m0 << 1U;
    const uint64_t m2 = m0 << 2U;
    const uint64_t m3 = m0 << 3U;
    uint64_t Z0 = 0ULL, Z1 = 0ULL, Z2 = 0ULL, Z3 = 0ULL;
#pragma nounroll
    for (uint32_t leg = 0U; leg < 3U; ++leg) {
        const uint64_t A = (leg == 0U) ? aRow[0] : ((leg == 1U) ? aRow[1] : (aRow[0] ^ aRow[1]));
        const uint64_t B = (leg == 0U) ? bRow[0] : ((leg == 1U) ? bRow[1] : (bRow[0] ^ bRow[1]));
        uint64_t lo = 0ULL, hi = 0ULL;
        Clmul64ScalarM4(A, B, m0, m1, m2, m3, lo, hi);
        if (leg == 0U) {
            Z0 = lo;
            Z1 = lo ^ hi;
            Z2 = hi;
        } else if (leg == 1U) {
            Z1 ^= lo;
            Z2 ^= lo ^ hi;
            Z3 = hi;
        } else {
            Z1 ^= lo;
            Z2 ^= hi;
        }
    }
    uint64_t r0 = 0ULL, r1 = 0ULL;
    Reduce128Scalar(Z0, Z1, Z2, Z3, r0, r1);
    cRow[0] = r0;
    cRow[1] = r1;
}

__aicore__ inline void LoadBytesDirectB8(__ubuf__ uint8_t* dst, __gm__ uint8_t* src, uint32_t bytes)
{
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
    LoadBytesRaw(dst, src, bytes);
#else
    if ASCEND_IS_AIV {
        copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ void*>(dst), reinterpret_cast<__gm__ void*>(src),
            0, static_cast<uint16_t>(1U), bytes, static_cast<uint8_t>(0U), static_cast<uint8_t>(0U),
            static_cast<uint32_t>(0U), static_cast<uint32_t>(0U));
    }
#endif
}

__aicore__ inline void StoreBytesDirectB8(__gm__ uint8_t* dst, __ubuf__ uint8_t* src, uint32_t bytes)
{
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
    StoreBytesRaw(dst, src, bytes);
#else
    if ASCEND_IS_AIV {
        copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ void*>(dst), reinterpret_cast<__ubuf__ void*>(src),
            0, static_cast<uint16_t>(1U), bytes, static_cast<uint8_t>(0U), static_cast<uint8_t>(0U),
            static_cast<uint32_t>(0U), static_cast<uint32_t>(0U));
    }
#endif
}

// In radix 16 a coefficient of an 8-by-8 polynomial product is at most 8.
// Integer multiplication therefore cannot carry between polynomial coefficients.
__aicore__ inline uint32_t SpreadByteRadix16(uint32_t x)
{
    x = (x | (x << 12U)) & 0x000F000FU;
    x = (x | (x << 6U)) & 0x03030303U;
    return (x | (x << 3U)) & 0x11111111U;
}

__aicore__ inline uint8_t Mul8OneByte(uint8_t a, uint8_t b)
{
    const uint64_t z = static_cast<uint64_t>(SpreadByteRadix16(a)) * SpreadByteRadix16(b);
    // x^8 = 1 + x + x^3 + x^4. Fold twice; the second overflow has degree <= 2.
    const uint64_t fold = ((z >> 32U) & 0x11111111U) * 0x11011ULL;
    uint32_t r = static_cast<uint32_t>(z ^ fold ^ (((fold >> 32U) & 0x111U) * 0x11011U));
    r &= 0x11111111U;
    r = (r | (r >> 3U)) & 0x03030303U;
    r = (r | (r >> 6U)) & 0x000F000FU;
    return static_cast<uint8_t>(r | (r >> 12U));
}

__aicore__ inline void RunK8MulOneByte(GM_ADDR a, GM_ADDR b, GM_ADDR c)
{
    UbArena<96U> arena;
    __ubuf__ uint8_t* const ub = arena.GetPtrScalar();
    GlobalTensor<uint8_t> ga, gb;
    ga.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(a), 1U);
    gb.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(b), 1U);
    ub[64] = Mul8OneByte(ga.GetValue(0U), gb.GetValue(0U));
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    StoreBytesDirectB8(reinterpret_cast<__gm__ uint8_t*>(c), ub + 64U, 1U);
}

__aicore__ inline void RunTinyK8Mul(GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR cAddr,
    const Gf2kMulSquareTilingData& td)
{
    if (td.n == 1) { // One active block, no tail or cross-block writes.
        RunK8MulOneByte(aAddr, bAddr, cAddr);
        return;
    }
    const int64_t rowStart = GetBlockIdx() * td.rowsPerCore;
    if (rowStart >= td.n) {
        return;
    }
    const int64_t remain = td.n - rowStart;
    const uint32_t cur = static_cast<uint32_t>((remain < td.rowsPerCore) ? remain : td.rowsPerCore);

    __gm__ uint8_t* const gmA = reinterpret_cast<__gm__ uint8_t*>(aAddr) + rowStart;
    __gm__ uint8_t* const gmB = reinterpret_cast<__gm__ uint8_t*>(bAddr) + rowStart;
    __gm__ uint8_t* const gmC = reinterpret_cast<__gm__ uint8_t*>(cAddr) + rowStart;

    UbArena<2048U> arena;
    __ubuf__ uint8_t* const ub = arena.GetPtrScalar();

    LoadBytesRaw(ub + 0U, gmA, cur);
    LoadBytesRaw(ub + 512U, gmB, cur);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

    __ubuf__ uint64_t* const aU64 = reinterpret_cast<__ubuf__ uint64_t*>(ub + 0U);
    __ubuf__ uint64_t* const bU64 = reinterpret_cast<__ubuf__ uint64_t*>(ub + 512U);
    __ubuf__ uint64_t* const cU64 = reinterpret_cast<__ubuf__ uint64_t*>(ub + 1024U);
    const uint32_t qCnt = (cur + 7U) >> 3U;
    for (uint32_t q = 0U; q < qCnt; ++q) {
        cU64[q] = Mul8Swar64(aU64[q], bU64[q]);
    }

    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    StoreBytesRaw(gmC, ub + 1024U, cur);
}

__aicore__ inline void RunTinyK8Sq(GM_ADDR aAddr, GM_ADDR cAddr,
    const Gf2kMulSquareTilingData& td)
{
    const int64_t rowStart = GetBlockIdx() * td.rowsPerCore;
    if (rowStart >= td.n) {
        return;
    }
    const int64_t remain = td.n - rowStart;
    const uint32_t cur = static_cast<uint32_t>((remain < td.rowsPerCore) ? remain : td.rowsPerCore);

    __gm__ uint8_t* const gmA = reinterpret_cast<__gm__ uint8_t*>(aAddr) + rowStart;
    __gm__ uint8_t* const gmC = reinterpret_cast<__gm__ uint8_t*>(cAddr) + rowStart;

    UbArena<2048U> arena;
    __ubuf__ uint8_t* const ub = arena.GetPtrScalar();

    LoadBytesRaw(ub + 0U, gmA, cur);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

    __ubuf__ uint64_t* const aU64 = reinterpret_cast<__ubuf__ uint64_t*>(ub + 0U);
    __ubuf__ uint64_t* const cU64 = reinterpret_cast<__ubuf__ uint64_t*>(ub + 1024U);
    const uint32_t qCnt = (cur + 7U) >> 3U;
    for (uint32_t q = 0U; q < qCnt; ++q) {
        cU64[q] = Sq8Swar64(aU64[q]);
    }

    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    StoreBytesRaw(gmC, ub + 1024U, cur);
}

__aicore__ inline void RunTinyK128Mul1(GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR cAddr,
    const Gf2kMulSquareTilingData& td)
{
    const int64_t row = GetBlockIdx();
    if (row >= td.n) {
        return;
    }
    __gm__ uint8_t* const gmA = reinterpret_cast<__gm__ uint8_t*>(aAddr) + row * 16;
    __gm__ uint8_t* const gmB = reinterpret_cast<__gm__ uint8_t*>(bAddr) + row * 16;
    __gm__ uint8_t* const gmC = reinterpret_cast<__gm__ uint8_t*>(cAddr) + row * 16;

    UbArena<8192U> arena;
    __ubuf__ uint8_t* ub = arena.GetPtrScalar();
#if !(defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
    ub = reinterpret_cast<__ubuf__ uint8_t*>(0U);
#endif
    if ASCEND_IS_AIV {
        copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ void*>(ub), reinterpret_cast<__gm__ void*>(gmA),
            0, static_cast<uint16_t>(1U), 16U, static_cast<uint8_t>(0U), static_cast<uint8_t>(0U),
            static_cast<uint32_t>(0U), static_cast<uint32_t>(0U));
        copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ void*>(ub + 256U), reinterpret_cast<__gm__ void*>(gmB),
            0, static_cast<uint16_t>(1U), 16U, static_cast<uint8_t>(0U), static_cast<uint8_t>(0U),
            static_cast<uint32_t>(0U), static_cast<uint32_t>(0U));
    }
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

    __ubuf__ uint64_t* const aU64 = reinterpret_cast<__ubuf__ uint64_t*>(ub);
    __ubuf__ uint64_t* const bU64 = reinterpret_cast<__ubuf__ uint64_t*>(ub + 256U);
    __ubuf__ uint64_t* const cU64 = reinterpret_cast<__ubuf__ uint64_t*>(ub + 512U);
    Mul128RowM4Compact(aU64, bU64, cU64);

    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    if ASCEND_IS_AIV {
        copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ void*>(gmC), reinterpret_cast<__ubuf__ void*>(ub + 512U),
            0, static_cast<uint16_t>(1U), 16U, static_cast<uint8_t>(0U), static_cast<uint8_t>(0U),
            static_cast<uint32_t>(0U), static_cast<uint32_t>(0U));
    }
}

template <bool ODD_TAIL>
__aicore__ inline void RunK128Pair(GM_ADDR a, GM_ADDR b, GM_ADDR c)
{
    const uint32_t block = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t count = !ODD_TAIL || block + 1U < static_cast<uint32_t>(GetBlockNum()) ? 2U : 1U;
    const uint32_t offset = block * 32U;
    UbArena<256U> arena;
    __ubuf__ uint8_t* const ub = arena.GetPtrScalar();
    LoadBytesDirectB8(ub, reinterpret_cast<__gm__ uint8_t*>(a) + offset, count * 16U);
    LoadBytesDirectB8(ub + 64U, reinterpret_cast<__gm__ uint8_t*>(b) + offset, count * 16U);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    for (uint32_t r = 0U; r < count; ++r) {
        Mul128RowM4Compact(UbU64(ub, 16U * r), UbU64(ub, 64U + 16U * r), UbU64(ub, 128U + 16U * r));
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    StoreBytesDirectB8(reinterpret_cast<__gm__ uint8_t*>(c) + offset, ub + 128U, count * 16U);
}

__aicore__ inline void RunTinyK128Mul(GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR cAddr,
    const Gf2kMulSquareTilingData& td)
{
    const int64_t rowStart = GetBlockIdx() * td.rowsPerCore;
    if (rowStart >= td.n) {
        return;
    }
    const int64_t remain = td.n - rowStart;
    const uint32_t cur = static_cast<uint32_t>((remain < td.rowsPerCore) ? remain : td.rowsPerCore);
    const uint32_t bytes = cur * 16U;

    __gm__ uint8_t* const gmA = reinterpret_cast<__gm__ uint8_t*>(aAddr) + rowStart * 16;
    __gm__ uint8_t* const gmB = reinterpret_cast<__gm__ uint8_t*>(bAddr) + rowStart * 16;
    __gm__ uint8_t* const gmC = reinterpret_cast<__gm__ uint8_t*>(cAddr) + rowStart * 16;

    UbArena<16384U> arena;
    __ubuf__ uint8_t* ub = arena.GetPtrScalar();
#if !(defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
    ub = reinterpret_cast<__ubuf__ uint8_t*>(0U);
#endif
    LoadBytesRaw(ub + 0U, gmA, bytes);
    LoadBytesRaw(ub + 4096U, gmB, bytes);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

    const uint64_t m0 = 0x1111111111111111ULL;
    const uint64_t m1 = m0 << 1U;
    const uint64_t m2 = m0 << 2U;
    const uint64_t m3 = m0 << 3U;
    for (uint32_t off = 0U; off < bytes; off += 16U) {
        Mul128RowMidFirstM4(
            reinterpret_cast<__ubuf__ const uint64_t*>(ub + off),
            reinterpret_cast<__ubuf__ const uint64_t*>(ub + 4096U + off),
            reinterpret_cast<__ubuf__ uint64_t*>(ub + 8192U + off),
            m0, m1, m2, m3);
    }

    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    StoreBytesRaw(gmC, ub + 8192U, bytes);
}

__aicore__ inline void RunTinyK128Sq(GM_ADDR aAddr, GM_ADDR cAddr,
    const Gf2kMulSquareTilingData& td)
{
    const int64_t rowStart = GetBlockIdx() * td.rowsPerCore;
    if (rowStart >= td.n) {
        return;
    }
    const int64_t remain = td.n - rowStart;
    const uint32_t cur = static_cast<uint32_t>((remain < td.rowsPerCore) ? remain : td.rowsPerCore);
    const uint32_t bytes = cur * 16U;

    __gm__ uint8_t* const gmA = reinterpret_cast<__gm__ uint8_t*>(aAddr) + rowStart * 16;
    __gm__ uint8_t* const gmC = reinterpret_cast<__gm__ uint8_t*>(cAddr) + rowStart * 16;

    UbArena<4096U> arena;
    __ubuf__ uint8_t* ub = arena.GetPtrScalar();
#if !(defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
    ub = reinterpret_cast<__ubuf__ uint8_t*>(0U);
#endif
    __ubuf__ uint64_t* const aU64 = reinterpret_cast<__ubuf__ uint64_t*>(ub + 0U);
    __ubuf__ uint64_t* const cU64 = reinterpret_cast<__ubuf__ uint64_t*>(ub + 2048U);

    LoadBytesRaw(ub + 0U, gmA, bytes);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

    for (uint32_t row = 0U; row < cur; ++row) {
        uint64_t z0 = 0ULL, z1 = 0ULL, z2 = 0ULL, z3 = 0ULL;
        Dilate64(aU64[row * 2U + 0U], z0, z1);
        Dilate64(aU64[row * 2U + 1U], z2, z3);
        uint64_t r0 = 0ULL, r1 = 0ULL;
        Reduce128Scalar(z0, z1, z2, z3, r0, r1);
        cU64[row * 2U + 0U] = r0;
        cU64[row * 2U + 1U] = r1;
    }

    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    StoreBytesRaw(gmC, ub + 2048U, bytes);
}

// ============================================================================
// Engine 1: k = 8, square (Raw-Intrinsic 9-BAR Parallel-XOR 5-Mask uint16, Double Buffered)
// ============================================================================
__aicore__ inline void IssueK8SqCopyIn(uint32_t tileIdx, uint32_t slot, bool waitReuse, int64_t coreRows,
    uint32_t tileBytes, __ubuf__ uint8_t* ub, uint32_t io0Off, uint32_t io1Off, __gm__ uint8_t* gmA)
{
    const int64_t off = static_cast<int64_t>(tileIdx) * tileBytes;
    const uint32_t cur = static_cast<uint32_t>((coreRows - off < tileBytes) ? (coreRows - off) : tileBytes);
    const event_t ev = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
    if (waitReuse) {
        WaitFlag<HardEvent::MTE3_MTE2>(ev);
    }
    LoadBytesRaw(ub + ((slot == 0U) ? io0Off : io1Off), gmA + off, cur);
    SetFlag<HardEvent::MTE2_V>(ev);
}

__aicore__ inline void K8SquareComputeTile(__ubuf__ uint8_t* ub, uint32_t ioOff, uint8_t numVecs)
{
    constexpr uint32_t M_0505 = 0U, M_0A0A = 512U, M_1010 = 1024U, M_2020 = 1536U;
    constexpr uint32_t M_4040 = 2048U, M_8080 = 2560U, M_1111 = 3072U, M_4444 = 3584U, M_5555 = 4096U, M_AAAA = 4608U;
    constexpr uint32_t C0 = 38144U;
    constexpr uint32_t A0 = 65536U, A1 = 81920U, A2 = 98304U, A3 = 114688U;
    constexpr uint32_t B0 = 131328U, B1 = 147968U, B2 = 164608U;
    const uint8_t halfVecs = static_cast<uint8_t>(numVecs >> 1U);

    // Wave 1: 6 VANDs (io@256 P0 -> P1/P2, 0% conflict)
    RawAndMask0RREven<true>(UbI16(ub, A0), UbI16(ub, ioOff), UbI16(ub, M_0505), halfVecs);
    RawAndMask0RREven<true>(UbI16(ub, A1), UbI16(ub, ioOff), UbI16(ub, M_0A0A), halfVecs);
    RawAndMask0RREven<true>(UbI16(ub, A2), UbI16(ub, ioOff), UbI16(ub, M_1010), halfVecs);
    RawAndMask0RREven<true>(UbI16(ub, B0), UbI16(ub, ioOff), UbI16(ub, M_2020), halfVecs);
    RawAndMask0RREven<true>(UbI16(ub, B2), UbI16(ub, ioOff), UbI16(ub, M_4040), halfVecs);
    RawAndMask0RREven<true>(UbI16(ub, B1), UbI16(ub, ioOff), UbI16(ub, M_8080), halfVecs);
    RawBarV();

    // Wave 2
    RawMuls16(UbI16(ub, A0), UbI16(ub, A0), static_cast<int16_t>(5), numVecs);
    RawMuls16(UbI16(ub, A1), UbI16(ub, A1), static_cast<int16_t>(10), numVecs);
    RawShr16(UbU16(ub, A2), UbU16(ub, A2), 4U, numVecs);
    RawShr16(UbU16(ub, B0), UbU16(ub, B0), 3U, numVecs);
    RawShr16(UbU16(ub, B2), UbU16(ub, B2), 6U, numVecs);
    RawShr16(UbU16(ub, C0), UbU16(ub, B1), 3U, numVecs);
    RawShr16(UbU16(ub, ioOff), UbU16(ub, B1), 7U, numVecs);
    RawBarV();

    RawAdd16(UbI16(ub, A0), UbI16(ub, A0), UbI16(ub, C0), numVecs);
    RawMuls16(UbI16(ub, B1), UbI16(ub, B2), static_cast<int16_t>(170), numVecs);
    RawMuls16(UbI16(ub, ioOff), UbI16(ub, ioOff), static_cast<int16_t>(138), numVecs);
    RawOr16(UbI16(ub, A3), UbI16(ub, A2), UbI16(ub, B0), numVecs);
    RawAndMask0RREven<false>(UbI16(ub, A1), UbI16(ub, A1), UbI16(ub, M_4444), halfVecs);
    RawBarV();

    RawAdd16(UbI16(ub, A0), UbI16(ub, A0), UbI16(ub, B2), numVecs);
    RawMuls16(UbI16(ub, B0), UbI16(ub, A3), static_cast<int16_t>(10), numVecs);
    RawMuls16(UbI16(ub, C0), UbI16(ub, A3), static_cast<int16_t>(17), numVecs);
    RawAdd16(UbI16(ub, ioOff), UbI16(ub, ioOff), UbI16(ub, B1), numVecs);
    RawBarV();

    RawAndMask0RREven<false>(UbI16(ub, B2), UbI16(ub, A0), UbI16(ub, M_1111), halfVecs);
    RawAndMask0RREven<true>(UbI16(ub, B1), UbI16(ub, B0), UbI16(ub, M_AAAA), halfVecs);
    RawAdd16(UbI16(ub, A2), UbI16(ub, C0), UbI16(ub, A1), numVecs);
    RawBarV();

    RawAdd16(UbI16(ub, A0), UbI16(ub, B2), UbI16(ub, A2), numVecs);
    RawAdd16(UbI16(ub, A1), UbI16(ub, ioOff), UbI16(ub, B1), numVecs);
    RawBarV();

    RawAndMask0RREven<false>(UbI16(ub, B2), UbI16(ub, A0), UbI16(ub, M_5555), halfVecs);
    RawAndMask0RREven<false>(UbI16(ub, B1), UbI16(ub, A1), UbI16(ub, M_AAAA), halfVecs);
    RawBarV();

    RawOr16(UbI16(ub, ioOff), UbI16(ub, B2), UbI16(ub, B1), numVecs);
}

// FULL_ROWS is nonzero only when the host proved every block has that many valid rows.
// The dynamic path retains the exact tail bounds for all other partitions.
struct BlockRows {
    int64_t start;
    int64_t count;
};

template <uint32_t FULL_ROWS>
__aicore__ inline BlockRows GetBlockRows(const Gf2kMulSquareTilingData& td)
{
    const int64_t block = GetBlockIdx();
    if constexpr (FULL_ROWS != 0U) {
        return {block * FULL_ROWS, FULL_ROWS};
    } else {
        const int64_t start = block * td.rowsPerCore;
        const int64_t left = td.n - start;
        return {start, left < td.rowsPerCore ? left : td.rowsPerCore};
    }
}

template <uint32_t FULL_ROWS = 0U>
__aicore__ inline void RunK8Square(GM_ADDR aAddr, GM_ADDR cAddr, const Gf2kMulSquareTilingData& td)
{
    const BlockRows span = GetBlockRows<FULL_ROWS>(td);
    const int64_t rowStart = span.start;
    const int64_t coreRows = span.count;
    if (coreRows <= 0) {
        return;
    }

    constexpr uint32_t TILE_BYTES = 16384U; // 64 vecs; 3-partition zero-conflict 10-slot layout
    // P0 [0, 65536): 9 dual masks + IO0/IO1 + C0
    constexpr uint32_t M_0505 = 0U, M_0A0A = 512U, M_1010 = 1024U, M_2020 = 1536U;
    constexpr uint32_t M_4040 = 2048U, M_8080 = 2560U, M_1111 = 3072U, M_4444 = 3584U, M_5555 = 4096U, M_AAAA = 4608U;
    constexpr uint32_t IO0_OFF = 5376U;                    // 256 mod 512 (P0)
    constexpr uint32_t IO1_OFF = IO0_OFF + TILE_BYTES;     // 21,248 (256 mod 512, P0)
    // P2 [131072, 188416): B0..B2 (@256, @0, @256)
    constexpr uint32_t B2 = 164608U;                       // 256 mod 512 (P2, ends 180,992)
    constexpr uint32_t TOTAL_UB = B2 + TILE_BYTES;         // 180,992 B <= 188,416 B
    static_assert(TOTAL_UB <= UB_SAFE_LIMIT, "RunK8Square UB overflow");

    UbArena<TOTAL_UB> arena;
    __ubuf__ uint8_t* const ub = arena.GetPtrScalar();

    __gm__ uint8_t* const gmA = reinterpret_cast<__gm__ uint8_t*>(aAddr) + rowStart;
    __gm__ uint8_t* const gmC = reinterpret_cast<__gm__ uint8_t*>(cAddr) + rowStart;

    const uint32_t numTiles = static_cast<uint32_t>((coreRows + TILE_BYTES - 1) / TILE_BYTES);
    IssueK8SqCopyIn(0U, 0U, false, coreRows, TILE_BYTES, ub, IO0_OFF, IO1_OFF, gmA);
    SetFullMask16();

    RawInitDualMask16(UbI16(ub, M_0505), 0x0505U);
    RawInitDualMask16(UbI16(ub, M_0A0A), 0x0A0AU);
    RawInitDualMask16(UbI16(ub, M_1010), 0x1010U);
    RawInitDualMask16(UbI16(ub, M_2020), 0x2020U);
    RawInitDualMask16(UbI16(ub, M_4040), 0x4040U);
    RawInitDualMask16(UbI16(ub, M_8080), 0x8080U);
    RawInitDualMask16(UbI16(ub, M_1111), 0x1111U);
    RawInitDualMask16(UbI16(ub, M_4444), 0x4444U);
    RawInitDualMask16(UbI16(ub, M_5555), 0x5555U);
    RawInitDualMask16(UbI16(ub, M_AAAA), 0xAAAAU);
    RawBarV();

    for (uint32_t t = 0U; t < numTiles; ++t) {
        const uint32_t slot = t & 1U;
        const uint32_t nextSlot = slot ^ 1U;
        const event_t ev = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
        const int64_t off = static_cast<int64_t>(t) * TILE_BYTES;
        const uint32_t cur = static_cast<uint32_t>((coreRows - off < TILE_BYTES) ? (coreRows - off) : TILE_BYTES);
        const uint8_t numVecs = static_cast<uint8_t>(CeilAlignU32(cur, 512U) / 256U);
        const uint32_t ioOff = (slot == 0U) ? IO0_OFF : IO1_OFF;

        WaitFlag<HardEvent::MTE2_V>(ev);
        if (t + 1U < numTiles) {
            IssueK8SqCopyIn(t + 1U, nextSlot, t >= 1U, coreRows, TILE_BYTES, ub, IO0_OFF, IO1_OFF, gmA);
        }

        K8SquareComputeTile(ub, ioOff, numVecs);

        SetFlag<HardEvent::V_MTE3>(ev);
        WaitFlag<HardEvent::V_MTE3>(ev);
        StoreBytesRaw(gmC + off, ub + ioOff, cur);
        if (t + 2U < numTiles) {
            SetFlag<HardEvent::MTE3_MTE2>(ev);
        }
    }
}

// ============================================================================
// Shared k = 8, mul DMA helper + Engine 2 (Bit-Sliced Double Buffered) + Engine 8 (Dilated int16)
// ============================================================================
__aicore__ inline void IssueK8MulCopyIn(uint32_t tileIdx, uint32_t slot, bool waitReuse, int64_t coreRows,
    uint32_t tileBytes, __ubuf__ uint8_t* ub, uint32_t inA0Off, uint32_t inA1Off,
    uint32_t inB0Off, uint32_t inB1Off, __gm__ uint8_t* gmA, __gm__ uint8_t* gmB)
{
    const int64_t off = static_cast<int64_t>(tileIdx) * tileBytes;
    const uint32_t cur = static_cast<uint32_t>((coreRows - off < tileBytes) ? (coreRows - off) : tileBytes);
    const event_t ev = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
    if (waitReuse) {
        WaitFlag<HardEvent::MTE3_MTE2>(ev);
    }
    LoadBytesRaw(ub + ((slot == 0U) ? inA0Off : inA1Off), gmA + off, cur);
    LoadBytesRaw(ub + ((slot == 0U) ? inB0Off : inB1Off), gmB + off, cur);
    SetFlag<HardEvent::MTE2_V>(ev);
}

template <uint32_t CONST_PV, uint32_t CONST_INA = 0U, uint32_t CONST_INB = 0U>
__aicore__ inline void Mul8SB8Tile(__ubuf__ uint8_t* ub, uint32_t inAArg, uint32_t inBArg, uint32_t pvArg)
{
#if !(defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
    ub = reinterpret_cast<__ubuf__ uint8_t*>(0U);
#endif
    const uint32_t inA = (CONST_INA != 0U) ? CONST_INA : inAArg;
    const uint32_t inB = (CONST_INB != 0U) ? CONST_INB : inBArg;
    constexpr uint32_t MASKS_OFF = 0U;
    constexpr uint32_t WK_OFF = 86016U; // 3072 + 4 * (16384 + 256)
    constexpr uint32_t PS = 2816U;      // 9 vecs -> even S(2k) @ 0 mod 512, odd S(2k+1) @ 256 mod 512
    const uint32_t pv = (CONST_PV != 0U) ? CONST_PV : pvArg;
    const uint32_t PB = (CONST_PV != 0U) ? (CONST_PV * 256U) : (pv * 256U);
    const uint32_t H = (CONST_PV != 0U) ? (4U * CONST_PV * 256U) : (4U * PB);
    const uint8_t pv1 = static_cast<uint8_t>(pv);
    const uint8_t pv2 = static_cast<uint8_t>(2U * pv);
    const uint8_t pv4 = static_cast<uint8_t>(4U * pv);
    const uint8_t hpv = static_cast<uint8_t>(pv >> 1U);
    constexpr uint32_t m0F = MASKS_OFF + 0U * 512U;
    constexpr uint32_t mF0 = MASKS_OFF + 1U * 512U;
    constexpr uint32_t m33 = MASKS_OFF + 2U * 512U;
    constexpr uint32_t mCC = MASKS_OFF + 3U * 512U;
    constexpr uint32_t m55 = MASKS_OFF + 4U * 512U;
    constexpr uint32_t mAA = MASKS_OFF + 5U * 512U;
    constexpr uint32_t tA0 = WK_OFF + 0U * PS;
    constexpr uint32_t tA1 = WK_OFF + 4U * PS + 256U;
    constexpr uint32_t tA2 = WK_OFF + 8U * PS;
    constexpr uint32_t tA3 = WK_OFF + 12U * PS + 256U;
    constexpr uint32_t tB0 = WK_OFF + 16U * PS;
    constexpr uint32_t tB1 = WK_OFF + 20U * PS + 256U;
    constexpr uint32_t tB2 = WK_OFF + 24U * PS;
    constexpr uint32_t tB3 = WK_OFF + 28U * PS + 256U;

    if ASCEND_IS_AIV {
        // Forward SWAR (inA @ 0 mod 512, inB @ 256 mod 512)
        RawAndMask0RREven<false>(UbI16(ub, tA0), UbI16(ub, inA), UbI16(ub, m0F), pv2);
        RawAndMask0RREven<false>(UbI16(ub, tA1), UbI16(ub, inA + H), UbI16(ub, m0F), pv2);
        RawAndMask0RREven<false>(UbI16(ub, tA2), UbI16(ub, inA), UbI16(ub, mF0), pv2);
        RawAndMask0RREven<false>(UbI16(ub, tA3), UbI16(ub, inA + H), UbI16(ub, mF0), pv2);
        RawAndMask0RREven<true>(UbI16(ub, tB0), UbI16(ub, inB), UbI16(ub, m0F), pv2);
        RawAndMask0RREven<true>(UbI16(ub, tB1), UbI16(ub, inB + H), UbI16(ub, m0F), pv2);
        RawAndMask0RREven<true>(UbI16(ub, tB2), UbI16(ub, inB), UbI16(ub, mF0), pv2);
        RawAndMask0RREven<true>(UbI16(ub, tB3), UbI16(ub, inB + H), UbI16(ub, mF0), pv2);
        pipe_barrier(PIPE_V);
        vshl(UbU16(ub, tA1), UbU16(ub, tA1), 4U, pv4, 1U, 1U, 8U, 8U);
        vshr(UbU16(ub, tA2), UbU16(ub, tA2), 4U, pv4, 1U, 1U, 8U, 8U, false);
        vshl(UbU16(ub, tB1), UbU16(ub, tB1), 4U, pv4, 1U, 1U, 8U, 8U);
        vshr(UbU16(ub, tB2), UbU16(ub, tB2), 4U, pv4, 1U, 1U, 8U, 8U, false);
        pipe_barrier(PIPE_V);
        vor(UbI16(ub, inA), UbI16(ub, tA0), UbI16(ub, tA1), pv4, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, inA + H), UbI16(ub, tA2), UbI16(ub, tA3), pv4, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, inB), UbI16(ub, tB0), UbI16(ub, tB1), pv4, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, inB + H), UbI16(ub, tB2), UbI16(ub, tB3), pv4, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        for (uint32_t g = 0U; g < 2U; ++g) {
            const uint32_t o = g * 4U * PB, to = g * 2U * PB;
            RawAndMask0RREven<false>(UbI16(ub, tA0 + to), UbI16(ub, inA + o), UbI16(ub, m33), pv1);
            RawAndMask0RREven<false>(UbI16(ub, tA1 + to), UbI16(ub, inA + o + 2U * PB), UbI16(ub, m33), pv1);
            RawAndMask0RREven<false>(UbI16(ub, tA2 + to), UbI16(ub, inA + o), UbI16(ub, mCC), pv1);
            RawAndMask0RREven<false>(UbI16(ub, tA3 + to), UbI16(ub, inA + o + 2U * PB), UbI16(ub, mCC), pv1);
            RawAndMask0RREven<true>(UbI16(ub, tB0 + to), UbI16(ub, inB + o), UbI16(ub, m33), pv1);
            RawAndMask0RREven<true>(UbI16(ub, tB1 + to), UbI16(ub, inB + o + 2U * PB), UbI16(ub, m33), pv1);
            RawAndMask0RREven<true>(UbI16(ub, tB2 + to), UbI16(ub, inB + o), UbI16(ub, mCC), pv1);
            RawAndMask0RREven<true>(UbI16(ub, tB3 + to), UbI16(ub, inB + o + 2U * PB), UbI16(ub, mCC), pv1);
        }
        pipe_barrier(PIPE_V);
        vshl(UbU16(ub, tA1), UbU16(ub, tA1), 2U, pv4, 1U, 1U, 8U, 8U);
        vshr(UbU16(ub, tA2), UbU16(ub, tA2), 2U, pv4, 1U, 1U, 8U, 8U, false);
        vshl(UbU16(ub, tB1), UbU16(ub, tB1), 2U, pv4, 1U, 1U, 8U, 8U);
        vshr(UbU16(ub, tB2), UbU16(ub, tB2), 2U, pv4, 1U, 1U, 8U, 8U, false);
        pipe_barrier(PIPE_V);
        for (uint32_t g = 0U; g < 2U; ++g) {
            const uint32_t o = g * 4U * PB, to = g * 2U * PB;
            vor(UbI16(ub, inA + o), UbI16(ub, tA0 + to), UbI16(ub, tA1 + to), pv2, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, inA + o + 2U * PB), UbI16(ub, tA2 + to), UbI16(ub, tA3 + to), pv2, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, inB + o), UbI16(ub, tB0 + to), UbI16(ub, tB1 + to), pv2, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, inB + o + 2U * PB), UbI16(ub, tB2 + to), UbI16(ub, tB3 + to), pv2, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        pipe_barrier(PIPE_V);

        for (uint32_t g = 0U; g < 4U; ++g) {
            const uint32_t o = g * 2U * PB, to = g * PB;
            RawAndMask0RREven<false>(UbI16(ub, tA0 + to), UbI16(ub, inA + o), UbI16(ub, m55), hpv);
            RawAndMask0RREven<false>(UbI16(ub, tA1 + to), UbI16(ub, inA + o + PB), UbI16(ub, m55), hpv);
            RawAndMask0RREven<false>(UbI16(ub, tA2 + to), UbI16(ub, inA + o), UbI16(ub, mAA), hpv);
            RawAndMask0RREven<false>(UbI16(ub, tA3 + to), UbI16(ub, inA + o + PB), UbI16(ub, mAA), hpv);
            RawAndMask0RREven<true>(UbI16(ub, tB0 + to), UbI16(ub, inB + o), UbI16(ub, m55), hpv);
            RawAndMask0RREven<true>(UbI16(ub, tB1 + to), UbI16(ub, inB + o + PB), UbI16(ub, m55), hpv);
            RawAndMask0RREven<true>(UbI16(ub, tB2 + to), UbI16(ub, inB + o), UbI16(ub, mAA), hpv);
            RawAndMask0RREven<true>(UbI16(ub, tB3 + to), UbI16(ub, inB + o + PB), UbI16(ub, mAA), hpv);
        }
        pipe_barrier(PIPE_V);
        vshl(UbU16(ub, tA1), UbU16(ub, tA1), 1U, pv4, 1U, 1U, 8U, 8U);
        vshr(UbU16(ub, tA2), UbU16(ub, tA2), 1U, pv4, 1U, 1U, 8U, 8U, false);
        vshl(UbU16(ub, tB1), UbU16(ub, tB1), 1U, pv4, 1U, 1U, 8U, 8U);
        vshr(UbU16(ub, tB2), UbU16(ub, tB2), 1U, pv4, 1U, 1U, 8U, 8U, false);
        pipe_barrier(PIPE_V);
        for (uint32_t g = 0U; g < 4U; ++g) {
            const uint32_t o = g * 2U * PB, to = g * PB;
            vor(UbI16(ub, inA + o), UbI16(ub, tA0 + to), UbI16(ub, tA1 + to), pv1, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, inA + o + PB), UbI16(ub, tA2 + to), UbI16(ub, tA3 + to), pv1, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, inB + o), UbI16(ub, tB0 + to), UbI16(ub, tB1 + to), pv1, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, inB + o + PB), UbI16(ub, tB2 + to), UbI16(ub, tB3 + to), pv1, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        pipe_barrier(PIPE_V);

#define S(i) UbI16(ub, WK_OFF + (i) * PS)
#define A(i) UbI16(ub, inA + (i) * PB)
#define B(i) UbI16(ub, inB + (i) * PB)
        // Scheduled, bitsliced GF(2^8) product and reduction modulo x^8+x^4+x^3+x+1.
        vor(S(19),B(2),B(6),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(30),B(2),B(6),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(28),A(3),A(7),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(5),A(3),A(7),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(9),B(1),B(5),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(6),B(1),B(5),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(12),A(2),A(6),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(15),A(2),A(6),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(25),B(0),B(4),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(26),B(0),B(4),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(10),A(0),A(4),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(33),A(0),A(4),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(22),A(1),A(5),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(7),A(1),A(5),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(27),B(3),B(7),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(8),B(3),B(7),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(18),A(3),B(1),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(31),A(2),B(2),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(1),A(4),B(7),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(23),A(5),B(4),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(21),A(7),B(6),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(29),A(0),B(3),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(20),A(5),B(5),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(24),A(6),B(5),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(0),A(6),B(7),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(13),A(1),B(3),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(34),A(7),B(4),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(11),A(5),B(6),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(16),A(1),B(2),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(3),A(4),B(6),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(17),A(3),B(2),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(4),A(7),B(5),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(32),A(2),B(3),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(2),A(2),B(1),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(14),A(4),B(5),pv1,1U,1U,1U,8U,8U,8U);
        pipe_barrier(PIPE_V);
        vsub(S(19),S(19),S(30),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(28),S(28),S(5),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(9),S(9),S(6),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(12),S(12),S(15),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(25),S(25),S(26),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(10),S(10),S(33),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(22),S(22),S(7),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(27),S(27),S(8),pv1,1U,1U,1U,8U,8U,8U);
        pipe_barrier(PIPE_V);
        vor(S(6),S(31),S(18),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(15),S(31),S(18),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(7),S(32),S(17),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(8),S(32),S(17),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(26),S(29),S(2),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(5),S(29),S(2),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(30),S(1),S(34),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(33),S(1),S(34),pv1,1U,1U,1U,8U,8U,8U);
        vand(B(5),A(5),B(7),pv1,1U,1U,1U,8U,8U,8U);
        pipe_barrier(PIPE_V);
        vsub(S(6),S(6),S(15),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(7),S(7),S(8),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(26),S(26),S(5),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(30),S(30),S(33),pv1,1U,1U,1U,8U,8U,8U);
        pipe_barrier(PIPE_V);
        vor(S(1),S(11),S(24),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(2),S(11),S(24),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(32),S(14),S(23),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(17),S(14),S(23),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(15),S(13),S(6),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(18),S(13),S(6),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(33),S(0),S(21),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(8),S(0),S(21),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(5),B(5),S(4),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(34),B(5),S(4),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(31),S(3),S(20),pv1,1U,1U,1U,8U,8U,8U);
        vand(A(5),S(3),S(20),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(29),A(7),B(7),pv1,1U,1U,1U,8U,8U,8U);
        pipe_barrier(PIPE_V);
        vsub(S(1),S(1),S(2),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(32),S(32),S(17),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(15),S(15),S(18),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(33),S(33),S(8),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(5),S(5),S(34),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(31),S(31),A(5),pv1,1U,1U,1U,8U,8U,8U);
        pipe_barrier(PIPE_V);
        vor(S(18),S(7),S(32),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(11),S(7),S(32),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(20),S(1),S(30),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(3),S(1),S(30),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(24),A(6),B(6),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(17),A(2),B(0),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(8),A(0),B(2),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(6),A(3),B(3),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(4),A(4),B(4),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(23),S(29),S(33),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(34),S(29),S(33),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(2),S(12),S(19),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(13),S(28),S(9),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(21),A(3),B(0),pv1,1U,1U,1U,8U,8U,8U);
        vand(B(7),S(12),S(25),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(0),S(12),S(9),pv1,1U,1U,1U,8U,8U,8U);
        vand(B(5),S(12),S(27),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(14),S(28),S(25),pv1,1U,1U,1U,8U,8U,8U);
        vand(A(7),S(22),S(19),pv1,1U,1U,1U,8U,8U,8U);
        vand(A(5),S(22),S(9),pv1,1U,1U,1U,8U,8U,8U);
        pipe_barrier(PIPE_V);
        vsub(S(18),S(18),S(11),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(20),S(20),S(3),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(23),S(23),S(34),pv1,1U,1U,1U,8U,8U,8U);
        pipe_barrier(PIPE_V);
        vor(S(12),S(2),S(13),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(11),S(2),S(13),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(3),S(16),S(21),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(32),S(16),S(21),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(30),A(5),B(7),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(7),A(5),B(7),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(34),S(24),S(5),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(1),S(24),S(5),pv1,1U,1U,1U,8U,8U,8U);
        vor(B(3),A(7),S(0),pv1,1U,1U,1U,8U,8U,8U);
        vand(A(3),A(7),S(0),pv1,1U,1U,1U,8U,8U,8U);
        vor(A(4),S(8),S(17),pv1,1U,1U,1U,8U,8U,8U);
        vand(B(6),S(8),S(17),pv1,1U,1U,1U,8U,8U,8U);
        vor(B(2),S(4),S(15),pv1,1U,1U,1U,8U,8U,8U);
        vand(A(2),S(4),S(15),pv1,1U,1U,1U,8U,8U,8U);
        pipe_barrier(PIPE_V);
        vsub(S(12),S(12),S(11),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(3),S(3),S(32),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(30),S(30),S(7),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(34),S(34),S(1),pv1,1U,1U,1U,8U,8U,8U);
        vsub(B(3),B(3),A(3),pv1,1U,1U,1U,8U,8U,8U);
        vsub(A(4),A(4),B(6),pv1,1U,1U,1U,8U,8U,8U);
        vsub(B(2),B(2),A(2),pv1,1U,1U,1U,8U,8U,8U);
        pipe_barrier(PIPE_V);
        vor(S(1),S(26),S(3),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(4),S(26),S(3),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(0),A(6),B(4),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(32),S(10),S(9),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(24),S(20),S(23),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(5),S(20),S(23),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(21),S(29),S(34),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(2),S(29),S(34),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(8),A(0),B(0),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(13),A(0),B(1),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(16),S(10),S(27),pv1,1U,1U,1U,8U,8U,8U);
        vand(A(5),S(28),S(19),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(7),S(28),S(27),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(11),S(10),S(25),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(17),S(22),S(27),pv1,1U,1U,1U,8U,8U,8U);
        vand(A(2),A(1),B(0),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(15),S(22),S(25),pv1,1U,1U,1U,8U,8U,8U);
        vand(B(7),S(10),S(19),pv1,1U,1U,1U,8U,8U,8U);
        vand(B(6),A(1),B(1),pv1,1U,1U,1U,8U,8U,8U);
        pipe_barrier(PIPE_V);
        vsub(S(1),S(1),S(4),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(24),S(24),S(5),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(21),S(21),S(2),pv1,1U,1U,1U,8U,8U,8U);
        pipe_barrier(PIPE_V);
        vor(S(4),S(16),S(14),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(9),S(16),S(14),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(22),S(17),S(12),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(19),S(17),S(12),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(28),S(13),A(2),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(3),S(13),A(2),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(10),S(0),S(31),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(27),S(0),S(31),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(25),B(5),A(5),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(2),B(5),A(5),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(5),B(7),S(30),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(26),B(7),S(30),pv1,1U,1U,1U,8U,8U,8U);
        vor(A(3),B(6),A(4),pv1,1U,1U,1U,8U,8U,8U);
        vand(B(1),B(6),A(4),pv1,1U,1U,1U,8U,8U,8U);
        vor(B(4),S(32),S(15),pv1,1U,1U,1U,8U,8U,8U);
        vand(A(0),S(32),S(15),pv1,1U,1U,1U,8U,8U,8U);
        vor(B(0),S(8),S(11),pv1,1U,1U,1U,8U,8U,8U);
        vand(A(7),S(8),S(11),pv1,1U,1U,1U,8U,8U,8U);
        vor(A(6),S(6),S(7),pv1,1U,1U,1U,8U,8U,8U);
        vand(A(1),S(6),S(7),pv1,1U,1U,1U,8U,8U,8U);
        pipe_barrier(PIPE_V);
        vsub(S(4),S(4),S(9),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(22),S(22),S(19),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(28),S(28),S(3),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(10),S(10),S(27),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(25),S(25),S(2),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(5),S(5),S(26),pv1,1U,1U,1U,8U,8U,8U);
        vsub(A(3),A(3),B(1),pv1,1U,1U,1U,8U,8U,8U);
        vsub(B(4),B(4),A(0),pv1,1U,1U,1U,8U,8U,8U);
        vsub(B(0),B(0),A(7),pv1,1U,1U,1U,8U,8U,8U);
        vsub(A(6),A(6),A(1),pv1,1U,1U,1U,8U,8U,8U);
        pipe_barrier(PIPE_V);
        vor(S(6),S(28),S(23),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(31),S(28),S(23),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(12),S(4),B(3),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(27),S(4),B(3),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(16),S(10),A(6),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(17),S(10),A(6),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(14),S(22),B(2),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(3),S(22),B(2),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(13),S(34),B(0),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(32),S(34),B(0),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(15),S(1),S(20),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(2),S(1),S(20),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(19),S(25),S(18),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(26),S(25),S(18),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(11),S(5),S(24),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(0),S(5),S(24),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(9),S(29),A(3),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(30),S(29),A(3),pv1,1U,1U,1U,8U,8U,8U);
        vor(A(4),S(7),A(3),pv1,1U,1U,1U,8U,8U,8U);
        vand(B(5),S(7),A(3),pv1,1U,1U,1U,8U,8U,8U);
        vor(B(1),S(34),S(25),pv1,1U,1U,1U,8U,8U,8U);
        vand(A(5),S(34),S(25),pv1,1U,1U,1U,8U,8U,8U);
        pipe_barrier(PIPE_V);
        vsub(S(6),S(6),S(31),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(12),S(12),S(27),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(16),S(16),S(17),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(14),S(14),S(3),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(13),S(13),S(32),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(15),S(15),S(2),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(19),S(19),S(26),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(11),S(11),S(0),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(9),S(9),S(30),pv1,1U,1U,1U,8U,8U,8U);
        vsub(A(4),A(4),B(5),pv1,1U,1U,1U,8U,8U,8U);
        vsub(B(1),B(1),A(5),pv1,1U,1U,1U,8U,8U,8U);
        pipe_barrier(PIPE_V);
        vor(S(3),S(24),S(13),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(18),S(24),S(13),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(0),S(1),S(12),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(31),S(1),S(12),pv1,1U,1U,1U,8U,8U,8U);
        vor(A(6),A(4),S(11),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(29),A(4),S(11),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(7),S(16),B(1),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(30),S(16),B(1),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(26),B(4),S(6),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(27),B(4),S(6),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(23),S(33),S(14),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(4),S(33),S(14),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(20),S(16),S(15),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(5),S(16),S(15),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(32),S(22),S(19),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(25),S(22),S(19),pv1,1U,1U,1U,8U,8U,8U);
        vor(S(2),S(16),S(19),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(17),S(16),S(19),pv1,1U,1U,1U,8U,8U,8U);
        vor(B(2),S(19),S(6),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(10),S(19),S(6),pv1,1U,1U,1U,8U,8U,8U);
        pipe_barrier(PIPE_V);
        vsub(S(3),S(3),S(18),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(0),S(0),S(31),pv1,1U,1U,1U,8U,8U,8U);
        vsub(A(6),A(6),S(29),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(7),S(7),S(30),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(26),S(26),S(27),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(23),S(23),S(4),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(20),S(20),S(5),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(32),S(32),S(25),pv1,1U,1U,1U,8U,8U,8U);
        vsub(S(2),S(2),S(17),pv1,1U,1U,1U,8U,8U,8U);
        vsub(B(2),B(2),S(10),pv1,1U,1U,1U,8U,8U,8U);
        pipe_barrier(PIPE_V);
        vor(A(7),S(21),S(0),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(27),S(21),S(0),pv1,1U,1U,1U,8U,8U,8U);
        vor(A(2),S(9),S(2),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(31),S(9),S(2),pv1,1U,1U,1U,8U,8U,8U);
        vor(A(4),S(32),S(3),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(19),S(32),S(3),pv1,1U,1U,1U,8U,8U,8U);
        vor(A(1),S(14),B(2),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(17),S(14),B(2),pv1,1U,1U,1U,8U,8U,8U);
        vor(A(5),S(26),S(7),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(29),S(26),S(7),pv1,1U,1U,1U,8U,8U,8U);
        vor(A(0),S(8),S(23),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(33),S(8),S(23),pv1,1U,1U,1U,8U,8U,8U);
        vor(A(3),S(23),S(20),pv1,1U,1U,1U,8U,8U,8U);
        vand(S(25),S(23),S(20),pv1,1U,1U,1U,8U,8U,8U);
        pipe_barrier(PIPE_V);
        vsub(A(7),A(7),S(27),pv1,1U,1U,1U,8U,8U,8U);
        vsub(A(2),A(2),S(31),pv1,1U,1U,1U,8U,8U,8U);
        vsub(A(4),A(4),S(19),pv1,1U,1U,1U,8U,8U,8U);
        vsub(A(1),A(1),S(17),pv1,1U,1U,1U,8U,8U,8U);
        vsub(A(5),A(5),S(29),pv1,1U,1U,1U,8U,8U,8U);
        vsub(A(0),A(0),S(33),pv1,1U,1U,1U,8U,8U,8U);
        vsub(A(3),A(3),S(25),pv1,1U,1U,1U,8U,8U,8U);
        pipe_barrier(PIPE_V);
        pipe_barrier(PIPE_V);
#undef S
#undef A
#undef B

        // Inverse SWAR on inA (0 mod 512)
        RawAndMask0RREven<false>(UbI16(ub, tA0), UbI16(ub, inA), UbI16(ub, m0F), pv2);
        RawAndMask0RREven<false>(UbI16(ub, tA1), UbI16(ub, inA + H), UbI16(ub, m0F), pv2);
        RawAndMask0RREven<false>(UbI16(ub, tA2), UbI16(ub, inA), UbI16(ub, mF0), pv2);
        RawAndMask0RREven<false>(UbI16(ub, tA3), UbI16(ub, inA + H), UbI16(ub, mF0), pv2);
        pipe_barrier(PIPE_V);
        vshl(UbU16(ub, tA1), UbU16(ub, tA1), 4U, pv4, 1U, 1U, 8U, 8U);
        vshr(UbU16(ub, tA2), UbU16(ub, tA2), 4U, pv4, 1U, 1U, 8U, 8U, false);
        pipe_barrier(PIPE_V);
        vor(UbI16(ub, inA), UbI16(ub, tA0), UbI16(ub, tA1), pv4, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, inA + H), UbI16(ub, tA2), UbI16(ub, tA3), pv4, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        for (uint32_t g = 0U; g < 2U; ++g) {
            const uint32_t o = g * 4U * PB, to = g * 2U * PB;
            RawAndMask0RREven<false>(UbI16(ub, tA0 + to), UbI16(ub, inA + o), UbI16(ub, m33), pv1);
            RawAndMask0RREven<false>(UbI16(ub, tA1 + to), UbI16(ub, inA + o + 2U * PB), UbI16(ub, m33), pv1);
            RawAndMask0RREven<false>(UbI16(ub, tA2 + to), UbI16(ub, inA + o), UbI16(ub, mCC), pv1);
            RawAndMask0RREven<false>(UbI16(ub, tA3 + to), UbI16(ub, inA + o + 2U * PB), UbI16(ub, mCC), pv1);
        }
        pipe_barrier(PIPE_V);
        vshl(UbU16(ub, tA1), UbU16(ub, tA1), 2U, pv4, 1U, 1U, 8U, 8U);
        vshr(UbU16(ub, tA2), UbU16(ub, tA2), 2U, pv4, 1U, 1U, 8U, 8U, false);
        pipe_barrier(PIPE_V);
        for (uint32_t g = 0U; g < 2U; ++g) {
            const uint32_t o = g * 4U * PB, to = g * 2U * PB;
            vor(UbI16(ub, inA + o), UbI16(ub, tA0 + to), UbI16(ub, tA1 + to), pv2, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, inA + o + 2U * PB), UbI16(ub, tA2 + to), UbI16(ub, tA3 + to), pv2, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        pipe_barrier(PIPE_V);

        for (uint32_t g = 0U; g < 4U; ++g) {
            const uint32_t o = g * 2U * PB, to = g * PB;
            RawAndMask0RREven<false>(UbI16(ub, tA0 + to), UbI16(ub, inA + o), UbI16(ub, m55), hpv);
            RawAndMask0RREven<false>(UbI16(ub, tA1 + to), UbI16(ub, inA + o + PB), UbI16(ub, m55), hpv);
            RawAndMask0RREven<false>(UbI16(ub, tA2 + to), UbI16(ub, inA + o), UbI16(ub, mAA), hpv);
            RawAndMask0RREven<false>(UbI16(ub, tA3 + to), UbI16(ub, inA + o + PB), UbI16(ub, mAA), hpv);
        }
        pipe_barrier(PIPE_V);
        vshl(UbU16(ub, tA1), UbU16(ub, tA1), 1U, pv4, 1U, 1U, 8U, 8U);
        vshr(UbU16(ub, tA2), UbU16(ub, tA2), 1U, pv4, 1U, 1U, 8U, 8U, false);
        pipe_barrier(PIPE_V);
        for (uint32_t g = 0U; g < 4U; ++g) {
            const uint32_t o = g * 2U * PB, to = g * PB;
            vor(UbI16(ub, inA + o), UbI16(ub, tA0 + to), UbI16(ub, tA1 + to), pv1, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, inA + o + PB), UbI16(ub, tA2 + to), UbI16(ub, tA3 + to), pv1, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        pipe_barrier(PIPE_V);
    }
}

template <uint32_t FULL_ROWS = 0U>
__aicore__ inline void RunK8Mul(GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR cAddr, const Gf2kMulSquareTilingData& td)
{
    const BlockRows span = GetBlockRows<FULL_ROWS>(td);
    const int64_t rowStart = span.start;
    const int64_t coreRows = span.count;
    if (coreRows <= 0) return;

    constexpr uint32_t TILE_BYTES = 20480U; // pv=8 full tile; even pv=2,4,6,8
    constexpr uint32_t MASKS_OFF = 0U;
    constexpr uint32_t INA0_OFF = 3072U;                   // 0 mod 512
    constexpr uint32_t INB0_OFF = INA0_OFF + TILE_BYTES + 256U; // 19,712 (256 mod 512)
    constexpr uint32_t INA1_OFF = INB0_OFF + TILE_BYTES + 256U; // 36,352 (0 mod 512)
    constexpr uint32_t INB1_OFF = INA1_OFF + TILE_BYTES + 256U; // 52,992 (256 mod 512)
    constexpr uint32_t WK_OFF = INB1_OFF + TILE_BYTES + 256U;   // 69,632 (0 mod 512)
    constexpr uint32_t PS = 2816U;
    constexpr uint32_t TOTAL_UB = WK_OFF + 35U * PS;            // 182,528 B <= 188,416 B
    static_assert(TOTAL_UB <= UB_SAFE_LIMIT, "RunK8Mul UB overflow");

    UbArena<TOTAL_UB> arena;
    __ubuf__ uint8_t* const ub = arena.GetPtrScalar();

    __gm__ uint8_t* const gmA = reinterpret_cast<__gm__ uint8_t*>(aAddr) + rowStart;
    __gm__ uint8_t* const gmB = reinterpret_cast<__gm__ uint8_t*>(bAddr) + rowStart;
    __gm__ uint8_t* const gmC = reinterpret_cast<__gm__ uint8_t*>(cAddr) + rowStart;

    const uint32_t numTiles = static_cast<uint32_t>((coreRows + TILE_BYTES - 1) / TILE_BYTES);
    IssueK8MulCopyIn(0U, 0U, false, coreRows, TILE_BYTES, ub, INA0_OFF, INA1_OFF, INB0_OFF, INB1_OFF, gmA, gmB);
    SetFullMask16();

    RawInitDualMask16(UbI16(ub, MASKS_OFF + 0U * 512U), 0x0F0FU);
    RawInitDualMask16(UbI16(ub, MASKS_OFF + 1U * 512U), 0xF0F0U);
    RawInitDualMask16(UbI16(ub, MASKS_OFF + 2U * 512U), 0x3333U);
    RawInitDualMask16(UbI16(ub, MASKS_OFF + 3U * 512U), 0xCCCCU);
    RawInitDualMask16(UbI16(ub, MASKS_OFF + 4U * 512U), 0x5555U);
    RawInitDualMask16(UbI16(ub, MASKS_OFF + 5U * 512U), 0xAAAAU);
    RawBarV();

    for (uint32_t t = 0U; t < numTiles; ++t) {
        const uint32_t slot = t & 1U;
        const uint32_t nextSlot = slot ^ 1U;
        const event_t ev = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
        const int64_t off = static_cast<int64_t>(t) * TILE_BYTES;
        const uint32_t cur = static_cast<uint32_t>((coreRows - off < TILE_BYTES) ? (coreRows - off) : TILE_BYTES);
        const uint32_t pv = (((cur + 2047U) / 2048U) + 1U) & ~1U; // even: 2, 4, 6, 8
        const uint32_t inAOff = (slot == 0U) ? INA0_OFF : INA1_OFF;
        const uint32_t inBOff = (slot == 0U) ? INB0_OFF : INB1_OFF;

        WaitFlag<HardEvent::MTE2_V>(ev);
        if (t + 1U < numTiles) {
            IssueK8MulCopyIn(t + 1U, nextSlot, t >= 1U, coreRows, TILE_BYTES,
                ub, INA0_OFF, INA1_OFF, INB0_OFF, INB1_OFF, gmA, gmB);
        }

        Mul8SB8Tile<0U, 0U, 0U>(ub, inAOff, inBOff, pv);

        SetFlag<HardEvent::V_MTE3>(ev);
        WaitFlag<HardEvent::V_MTE3>(ev);
        StoreBytesRaw(gmC + off, ub + inAOff, cur);
        if (t + 2U < numTiles) {
            SetFlag<HardEvent::MTE3_MTE2>(ev);
        }
    }
}

// ============================================================================
// Engine 8: k = 8, mul Small/Med (14-BAR 0%-RR512 3-Slice int16, 4KB Single Tile)
// ============================================================================
__aicore__ inline void K8MulDilatedCompute(__ubuf__ uint8_t* ub, uint32_t curAligned)
{
    constexpr uint32_t VS = 8192U;
    constexpr uint32_t M_0049 = 0U, M_0092 = 512U, M_0024 = 1024U, M_0490 = 1536U;
    constexpr uint32_t M_1249 = 2048U, M_2492 = 2560U, M_4924 = 3072U;
    constexpr uint32_t INA0_OFF = 4096U, INB0_OFF = 8192U, OUT0_OFF = 12288U;
    constexpr uint32_t P0_0 = 16384U, P0_1 = 24576U, P0_2 = 32768U, P0_3 = 40960U;
    constexpr uint32_t O7 = 57600U;
    constexpr uint32_t O0 = 65792U + 0U * VS, O1 = 65792U + 1U * VS, O2 = 65792U + 2U * VS;
    constexpr uint32_t O3 = 65792U + 3U * VS, O4 = 65792U + 4U * VS, O5 = 65792U + 5U * VS, O6 = 65792U + 6U * VS;
    constexpr uint32_t E0 = 131072U + 0U * VS, E1 = 131072U + 1U * VS, E2 = 131072U + 2U * VS;
    constexpr uint32_t E3 = 131072U + 3U * VS, E4 = 131072U + 4U * VS, E5 = 131072U + 5U * VS, E6 = 131072U + 6U * VS;

    const uint8_t halfR = static_cast<uint8_t>(curAligned / 256U); // even: 2..16
    const uint8_t qtrR = static_cast<uint8_t>(halfR >> 1U);        // 1..8
    const uint8_t R = static_cast<uint8_t>(2U * halfR);            // even: 4..32
    const uint32_t halfU16 = static_cast<uint32_t>(halfR) * 128U;  // multiple of 512 B

    // Wave 1 (halfR / qtrR): unpack even bytes of A -> E0..E2[lo] and B -> O0..O2[lo], extract odd bytes
    RawAndMask0RREven<false>(UbI16(ub, E0), UbI16(ub, INA0_OFF), UbI16(ub, M_0049), qtrR);
    RawAndMask0RREven<false>(UbI16(ub, E1), UbI16(ub, INA0_OFF), UbI16(ub, M_0092), qtrR);
    RawAndMask0RREven<false>(UbI16(ub, E2), UbI16(ub, INA0_OFF), UbI16(ub, M_0024), qtrR);
    RawShr16(UbU16(ub, E3), UbU16(ub, INA0_OFF), 8U, halfR);
    RawAndMask0RREven<false>(UbI16(ub, O0), UbI16(ub, INB0_OFF), UbI16(ub, M_0049), qtrR);
    RawAndMask0RREven<false>(UbI16(ub, O1), UbI16(ub, INB0_OFF), UbI16(ub, M_0092), qtrR);
    RawAndMask0RREven<false>(UbI16(ub, O2), UbI16(ub, INB0_OFF), UbI16(ub, M_0024), qtrR);
    RawShr16(UbU16(ub, O3), UbU16(ub, INB0_OFF), 8U, halfR);
    RawBarV();

    // Wave 2 (qtrR): unpack odd bytes into E0..E2[hi] and O0..O2[hi]
    RawAndMask0RREven<false>(UbI16(ub, E0) + halfU16, UbI16(ub, E3), UbI16(ub, M_0049), qtrR);
    RawAndMask0RREven<false>(UbI16(ub, E1) + halfU16, UbI16(ub, E3), UbI16(ub, M_0092), qtrR);
    RawAndMask0RREven<false>(UbI16(ub, E2) + halfU16, UbI16(ub, E3), UbI16(ub, M_0024), qtrR);
    RawAndMask0RREven<true>(UbI16(ub, O0) + halfU16, UbI16(ub, O3), UbI16(ub, M_0049), qtrR);
    RawAndMask0RREven<true>(UbI16(ub, O1) + halfU16, UbI16(ub, O3), UbI16(ub, M_0092), qtrR);
    RawAndMask0RREven<true>(UbI16(ub, O2) + halfU16, UbI16(ub, O3), UbI16(ub, M_0024), qtrR);
    RawBarV();

    // Wave 3 (R): 9 parallel 3-slice products (0% RR512, E_i@0 * O_j@256)
    RawMul16(UbI16(ub, E3), UbI16(ub, E0), UbI16(ub, O0), R);
    RawMul16(UbI16(ub, O3), UbI16(ub, E1), UbI16(ub, O2), R);
    RawMul16(UbI16(ub, O4), UbI16(ub, E2), UbI16(ub, O1), R);
    RawMul16(UbI16(ub, E4), UbI16(ub, E0), UbI16(ub, O1), R);
    RawMul16(UbI16(ub, O5), UbI16(ub, E1), UbI16(ub, O0), R);
    RawMul16(UbI16(ub, E5), UbI16(ub, E2), UbI16(ub, O2), R);
    RawMul16(UbI16(ub, E6), UbI16(ub, E0), UbI16(ub, O2), R);
    RawMul16(UbI16(ub, O7), UbI16(ub, E2), UbI16(ub, O0), R);
    RawMul16(UbI16(ub, P0_0), UbI16(ub, E1), UbI16(ub, O1), R);
    RawBarV();

    // Wave 4 (R / halfR): partial sums + m22 & 0x0490
    RawAdd16(UbI16(ub, E0), UbI16(ub, E3), UbI16(ub, O3), R);
    RawAdd16(UbI16(ub, E1), UbI16(ub, E4), UbI16(ub, O5), R);
    RawAndMask0RREven<false>(UbI16(ub, O6), UbI16(ub, E5), UbI16(ub, M_0490), halfR);
    RawAdd16(UbI16(ub, O0), UbI16(ub, E6), UbI16(ub, O7), R);
    RawBarV();

    // Wave 5 (R): p0 -> E2, p1 -> E3, p2 -> E4
    RawAdd16(UbI16(ub, E2), UbI16(ub, E0), UbI16(ub, O4), R);
    RawAdd16(UbI16(ub, E3), UbI16(ub, E1), UbI16(ub, O6), R);
    RawAdd16(UbI16(ub, E4), UbI16(ub, O0), UbI16(ub, P0_0), R);
    RawBarV();

    // Wave 6 (R / halfR): mask p0_m -> E0, p1_m -> E1, p2_m -> E5, s6 = p2 >> 14 -> O0
    RawAndMask0RREven<false>(UbI16(ub, E0), UbI16(ub, E2), UbI16(ub, M_1249), halfR);
    RawAndMask0RREven<false>(UbI16(ub, E1), UbI16(ub, E3), UbI16(ub, M_2492), halfR);
    RawAndMask0RREven<false>(UbI16(ub, E5), UbI16(ub, E4), UbI16(ub, M_4924), halfR);
    RawShr16(UbU16(ub, O0), UbU16(ub, E4), 14U, R);
    RawBarV();

    // Wave 7 (R): extract h0 -> E2, h1 -> E3, h2 -> E4, s4 -> O1, s5 -> E6, s6<<3 -> O2
    RawShr16(UbU16(ub, E2), UbU16(ub, E0), 8U, R);
    RawShr16(UbU16(ub, E3), UbU16(ub, E1), 8U, R);
    RawShr16(UbU16(ub, E4), UbU16(ub, E5), 8U, R);
    RawShr16(UbU16(ub, O1), UbU16(ub, E0), 12U, R);
    RawShr16(UbU16(ub, E6), UbU16(ub, E1), 13U, R);
    RawShl16(UbU16(ub, O2), UbU16(ub, O0), 3U, R);
    RawBarV();

    // Wave 8 (R): partial reduction terms
    RawAdd16(UbI16(ub, O3), UbI16(ub, E4), UbI16(ub, O2), R);
    RawAdd16(UbI16(ub, P0_0), UbI16(ub, O1), UbI16(ub, E6), R);
    RawAdd16(UbI16(ub, P0_1), UbI16(ub, E4), UbI16(ub, O0), R);
    RawMuls16(UbI16(ub, O4), UbI16(ub, E3), static_cast<int16_t>(0x12), R);
    RawMuls16(UbI16(ub, O5), UbI16(ub, E2), static_cast<int16_t>(0x09), R);
    RawMuls16(UbI16(ub, O6), UbI16(ub, E2), static_cast<int16_t>(0x12), R);
    RawMuls16(UbI16(ub, P0_2), UbI16(ub, E3), static_cast<int16_t>(0x09), R);
    RawMuls16(UbI16(ub, O7), UbI16(ub, E6), static_cast<int16_t>(0x24), R);
    RawBarV();

    // Wave 9 (R): X -> E2, Y -> E3, partial c0 -> E4, c1 -> E6, c2 parts -> P0_3, O0
    RawAdd16(UbI16(ub, E2), UbI16(ub, O3), UbI16(ub, P0_0), R);
    RawAdd16(UbI16(ub, E3), UbI16(ub, P0_1), UbI16(ub, O1), R);
    RawAdd16(UbI16(ub, E4), UbI16(ub, E0), UbI16(ub, O4), R);
    RawAdd16(UbI16(ub, E6), UbI16(ub, E1), UbI16(ub, O5), R);
    RawAdd16(UbI16(ub, P0_3), UbI16(ub, E5), UbI16(ub, O6), R);
    RawAdd16(UbI16(ub, O0), UbI16(ub, P0_2), UbI16(ub, O7), R);
    RawBarV();

    // Wave 10 (R): X*0x09 -> O1, Y*0x12 -> O2, c2 -> E0
    RawMuls16(UbI16(ub, O1), UbI16(ub, E2), static_cast<int16_t>(0x09), R);
    RawMuls16(UbI16(ub, O2), UbI16(ub, E3), static_cast<int16_t>(0x12), R);
    RawAdd16(UbI16(ub, E0), UbI16(ub, P0_3), UbI16(ub, O0), R);
    RawBarV();

    // Wave 11 (R / halfR): c0 -> E1, c1 -> E2, r2 = c2 & 0x0024 -> E3
    RawAdd16(UbI16(ub, E1), UbI16(ub, E4), UbI16(ub, O1), R);
    RawAdd16(UbI16(ub, E2), UbI16(ub, E6), UbI16(ub, O2), R);
    RawAndMask0RREven<false>(UbI16(ub, E3), UbI16(ub, E0), UbI16(ub, M_0024), halfR);
    RawBarV();

    // Wave 12 (halfR): r0 -> E0, r1 -> O0, r2[hi]<<8 -> O1
    RawAndMask0RREven<false>(UbI16(ub, E0), UbI16(ub, E1), UbI16(ub, M_0049), halfR);
    RawAndMask0RREven<false>(UbI16(ub, O0), UbI16(ub, E2), UbI16(ub, M_0092), halfR);
    RawShl16(UbU16(ub, O1), UbU16(ub, E3) + halfU16, 8U, halfR);
    RawBarV();

    // Wave 13 (R / halfR): r01 = r0 | r1 -> E1, r2_pk = r2[lo] | O1 -> O2
    RawOr16(UbI16(ub, E1), UbI16(ub, E0), UbI16(ub, O0), R);
    RawOr16(UbI16(ub, O2), UbI16(ub, E3), UbI16(ub, O1), halfR);
    RawBarV();

    // Wave 14 (halfR): r01[hi]<<8 -> O0, r01[lo] | r2_pk -> E2
    RawShl16(UbU16(ub, O0), UbU16(ub, E1) + halfU16, 8U, halfR);
    RawOr16(UbI16(ub, E2), UbI16(ub, E1), UbI16(ub, O2), halfR);
    RawBarV();

    // Wave 15 (halfR): OUT0 = E2 | O0
    RawOr16(UbI16(ub, OUT0_OFF), UbI16(ub, E2), UbI16(ub, O0), halfR);
}

template <uint32_t FULL_ROWS = 0U>
__aicore__ inline void RunK8MulDilated(GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR cAddr, const Gf2kMulSquareTilingData& td)
{
    const BlockRows span = GetBlockRows<FULL_ROWS>(td);
    const int64_t rowStart = span.start;
    const int64_t coreRows = span.count;
    if (coreRows <= 0) {
        return;
    }

    constexpr uint32_t TILE_BYTES = 4096U;
    constexpr uint32_t VS = 8192U;
    constexpr uint32_t M_0049 = 0U, M_0092 = 512U, M_0024 = 1024U, M_0490 = 1536U;
    constexpr uint32_t M_1249 = 2048U, M_2492 = 2560U, M_4924 = 3072U;
    constexpr uint32_t INA0_OFF = 4096U, INB0_OFF = 8192U, OUT0_OFF = 12288U;
    constexpr uint32_t E6 = 131072U + 6U * VS;
    constexpr uint32_t TOTAL_UB = E6 + VS; // 188,416 B == UB_SAFE_LIMIT
    static_assert(TOTAL_UB <= UB_SAFE_LIMIT, "RunK8MulDilated UB overflow");

    UbArena<TOTAL_UB> arena;
    __ubuf__ uint8_t* const ub = arena.GetPtrScalar();

    __gm__ uint8_t* const gmA = reinterpret_cast<__gm__ uint8_t*>(aAddr) + rowStart;
    __gm__ uint8_t* const gmB = reinterpret_cast<__gm__ uint8_t*>(bAddr) + rowStart;
    __gm__ uint8_t* const gmC = reinterpret_cast<__gm__ uint8_t*>(cAddr) + rowStart;

    const uint32_t cur = static_cast<uint32_t>((coreRows < TILE_BYTES) ? coreRows : TILE_BYTES);
    const uint32_t curAligned = CeilAlignU32(cur, 512U);

    LoadBytesRaw(ub + INA0_OFF, gmA, cur);
    LoadBytesRaw(ub + INB0_OFF, gmB, cur);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    SetFullMask16();

    RawInitDualMask16(UbI16(ub, M_0049), 0x0049U);
    RawInitDualMask16(UbI16(ub, M_0092), 0x0092U);
    RawInitDualMask16(UbI16(ub, M_0024), 0x0024U);
    RawInitDualMask16(UbI16(ub, M_0490), 0x0490U);
    RawInitDualMask16(UbI16(ub, M_1249), 0x1249U);
    RawInitDualMask16(UbI16(ub, M_2492), 0x2492U);
    RawInitDualMask16(UbI16(ub, M_4924), 0x4924U);
    RawBarV();

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    K8MulDilatedCompute(ub, curAligned);

    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    StoreBytesRaw(gmC, ub + OUT0_OFF, cur);
}

// ============================================================================
// Engine 3: k = 128, square (vld_va_reg + 15-Wave OOP + Wave-0 Wrap, 1280-row IO reuse)
// ============================================================================
__aicore__ inline void IssueK128SqCopyIn(uint32_t tileIdx, uint32_t slot, bool waitReuse, int64_t coreRows,
    uint32_t tileRows, __ubuf__ uint8_t* ub, uint32_t io0Off, uint32_t io1Off, __gm__ uint8_t* gmA, uint32_t gmTileStep = 1U)
{
    const int64_t off = static_cast<int64_t>(tileIdx) * tileRows;
    const uint32_t cur = static_cast<uint32_t>((coreRows - off < tileRows) ? (coreRows - off) : tileRows);
    const event_t ev = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
    if (waitReuse) {
        WaitFlag<HardEvent::MTE3_MTE2>(ev);
    }
    LoadBytesRaw(ub + ((slot == 0U) ? io0Off : io1Off), gmA + off * gmTileStep * 16U, cur * 16U);
    SetFlag<HardEvent::MTE2_V>(ev);
}

__aicore__ inline void BuildColOutVaTable(__ubuf__ uint64_t* dstU64, __ubuf__ uint16_t* s0Base, uint32_t colU16)
{
    if ASCEND_IS_AIV {
        const uint64_t baseBlk = reinterpret_cast<uint64_t>(s0Base) >> 5U;
        const uint64_t colBlk = static_cast<uint64_t>(colU16 >> 4U);
        const uint64_t halfBlk = colBlk >> 1U;
        for (uint32_t q = 0U; q < 2U; ++q) {
            const uint64_t qb = baseBlk + static_cast<uint64_t>(q) * halfBlk;
            dstU64[q * 2U + 0U] = (qb & 0xFFFFULL)
                | (((qb + 4ULL * colBlk) & 0xFFFFULL) << 16U)
                | (((qb + 1ULL * colBlk) & 0xFFFFULL) << 32U)
                | (((qb + 5ULL * colBlk) & 0xFFFFULL) << 48U);
            dstU64[q * 2U + 1U] = (((qb + 2ULL * colBlk) & 0xFFFFULL))
                | (((qb + 6ULL * colBlk) & 0xFFFFULL) << 16U)
                | (((qb + 3ULL * colBlk) & 0xFFFFULL) << 32U)
                | (((qb + 7ULL * colBlk) & 0xFFFFULL) << 48U);
        }
    }
}

__aicore__ inline void K128SquareInitMasks(__ubuf__ uint8_t* ub)
{
    SetFullMask16();
    RawInitDualMask16(UbI16(ub, 119808U), 0x0005U);
    RawInitDualMask16(UbI16(ub, 119296U), 0xCECEU);
    RawInitDualMask16(UbI16(ub, 0U), 0x00FFU);
    RawInitDualMask16(UbI16(ub, 512U), 0x0F0FU);
    RawInitDualMask16(UbI16(ub, 1536U), 0x5555U);
    RawInitDualMask16(UbI16(ub, 2048U), 0xAAAAU);
}

template <uint32_t CONST_ALIGNED = 0U, bool FIXED_VA = false>
__aicore__ inline void K128SquareComputeTile(__ubuf__ uint8_t* ub, uint32_t curAlignedArg,
    uint32_t ioOff, uint32_t vaIo, uint32_t vaIn, uint32_t vaOut)
{
#if !(defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
    ub = reinterpret_cast<__ubuf__ uint8_t*>(0U);
#endif
    constexpr uint32_t W_STRIDE = 3328U;
    constexpr uint32_t WRAP_EV = 56320U, WRAP_OD = 59904U;
    constexpr uint32_t P1A = 65536U, P2A = 131328U;
    __ubuf__ uint8_t* const ubIo = ub + ioOff;
    const uint32_t curAligned = (CONST_ALIGNED != 0U) ? CONST_ALIGNED : curAlignedArg;
    const uint32_t colB = curAligned * 2U;     // bytes per column (256..3328)
    const uint32_t P1B = P1A + 8U * colB, P2B = P2A + 8U * colB;
    const uint32_t colV = curAligned / 128U;   // vecs per column (1..13)
    const uint8_t colV8 = static_cast<uint8_t>(colV);
    const uint8_t twoColV = static_cast<uint8_t>(2U * colV);
    const uint8_t halfV = static_cast<uint8_t>(4U * colV);
    const uint8_t threeV = static_cast<uint8_t>(3U * colV);
    const uint8_t sevenV = static_cast<uint8_t>(7U * colV);
    const uint8_t totV = static_cast<uint8_t>(8U * colV);
    const uint8_t allV = static_cast<uint8_t>(16U * colV);
    const uint8_t reps = static_cast<uint8_t>(curAligned / 32U);

    if constexpr (FIXED_VA) {
        if ASCEND_IS_AIV {
            if (ioOff == 3072U) { scatter_vnchwconv_b16(VA0, VA4, reps, 1U, 16U); }
            else { scatter_vnchwconv_b16(VA0, VA6, reps, 1U, 16U); }
            pipe_barrier(PIPE_V);
        }
    } else { RawVnchwconvB16Va(reinterpret_cast<__ubuf__ uint64_t*>(ub + vaIn),
                      reinterpret_cast<__ubuf__ uint64_t*>(ub + vaIo), reps, 1U, 16U); }

    // Wave 1: Split P1A(@0) -> P2A(L,@256), P2B(H,@0) + wrap top bits from P1A[7]
    RawAndMask0RREven<false>(UbI16(ub, P2A), UbI16(ub, P1A), UbI16(ub, 0U), twoColV);
    RawShr16(UbU16(ub, P2A + 4U * colB), UbU16(ub, P1A), 8U, halfV);
    RawAndMask0RREven<false>(UbI16(ub, P2B), UbI16(ub, P1A + 4U * colB), UbI16(ub, 0U), twoColV);
    RawShr16(UbU16(ub, P2B + 4U * colB), UbU16(ub, P1A + 4U * colB), 8U, halfV);



    RawShr16(UbU16(ub, WRAP_EV), UbU16(ub, P1A + 7U * colB), 13U, colV8);
    RawShr16(UbU16(ub, WRAP_OD), UbU16(ub, P1A + 7U * colB), 15U, colV8);
    RawBarV();

    // Wave 2: Morton << 4 (P2A->P1A, P2B->P1B) + wrap b125, b126, e127(wb6@0), o127(wb5@256)
    RawShl16(UbU16(ub, P1A), UbU16(ub, P2A), 4U, allV);




    RawAdds16(UbI16(ub, WRAP_EV), UbI16(ub, WRAP_EV), 2, colV8);
    RawMuls16(UbI16(ub, 123648U), UbI16(ub, WRAP_OD), static_cast<int16_t>(0x1455), colV8);
    RawBarV();

    // Wave 3: Morton |= (L->P1A, H->P2B) + wrap e125, e126, o125, o126->WRAP_OD(@256)
    RawOr16(UbI16(ub, P1A), UbI16(ub, P1A), UbI16(ub, P2A), allV);




    RawAndMask0RR<false>(UbI16(ub, WRAP_EV), UbI16(ub, WRAP_EV), UbI16(ub, 119808U), colV);
    RawBarV();

    // Wave 4: Morton &0F0F cross-partition (P1A->P2A, P2B->P1B) + wrap partial sum 1
    RawAndMask0RREven<false>(UbI16(ub, P2A), UbI16(ub, P1A), UbI16(ub, 512U), totV);


    RawAdd16(UbI16(ub, WRAP_OD), UbI16(ub, WRAP_EV), UbI16(ub, WRAP_OD), colV8);
    RawMuls16(UbI16(ub, WRAP_EV), UbI16(ub, WRAP_EV), static_cast<int16_t>(0x104), colV8);
    RawBarV();

    // Wave 5: Morton << 2 + wrap sum 2
    RawAdds16(UbI16(ub, P1A), UbI16(ub, P2A), static_cast<int16_t>(0xB8B8U), allV);


    RawAdd16(UbI16(ub, WRAP_EV), UbI16(ub, WRAP_EV), UbI16(ub, 123648U), colV8);
    RawMuls16(UbI16(ub, WRAP_OD), UbI16(ub, WRAP_OD), static_cast<int16_t>(0xa), colV8);
    RawBarV();

    // Wave 6: Morton |= + wrap final mask -> WRAP_EV(@0), WRAP_OD(@256)
    RawAndMask0RREven<false>(UbI16(ub, P1A), UbI16(ub, P1A), UbI16(ub, 119296U), totV);


    RawAndMask0RR<false>(UbI16(ub, WRAP_EV), UbI16(ub, WRAP_EV), UbI16(ub, 1536U), colV);
    
    RawBarV();

    RawAdd16(UbI16(ub, P1A), UbI16(ub, P1A), UbI16(ub, P2A), allV);
    RawBarV();
    RawAndMask0RREven<false>(UbI16(ub, P2A), UbI16(ub, P1A), UbI16(ub, 1536U), totV);
    RawBarV();

    // Wave 11: H*5 -> P1B(@0), carries >>14 -> ubIo(@0), >>9 -> P1A(@0), WRAP_OD -> P1A[0]
    RawMuls16(UbI16(ub, P1B), UbI16(ub, P2B), static_cast<int16_t>(5), totV);
    RawShr16(UbU16(ubIo, 4U * colB), UbU16(ub, P2B), 14U, halfV);
    RawShr16(UbU16(ubIo, colB), UbU16(ub, P2B + 4U * colB), 14U, threeV);
    RawShr16(UbU16(ub, P1A + 4U * colB), UbU16(ub, P2B), 9U, halfV);
    RawShr16(UbU16(ub, P1A + colB), UbU16(ub, P2B + 4U * colB), 9U, threeV);
    RawAndMask0RR<true>(UbI16(ub, P1A), UbI16(ub, WRAP_OD), UbI16(ub, 2048U), colV);
    RawBarV();

    // Wave 12: H*130 -> P2B(@256), P2A += (WRAP_EV | carries>>14), P1B[0] &= 0x5555
    RawMuls16(UbI16(ub, P2B), UbI16(ub, P2B), static_cast<int16_t>(130), totV);
    RawAdd16(UbI16(ub, P2A), UbI16(ub, P2A), UbI16(ub, WRAP_EV), colV8);
    RawAdd16(UbI16(ub, P2A + colB), UbI16(ub, P2A + colB), UbI16(ubIo, colB), sevenV);
    RawAndMask0RR<false>(UbI16(ub, P1B), UbI16(ub, P1B), UbI16(ub, 1536U), colV);
    RawBarV();

    // Wave 13: 0%-conflict sums -> P2A(@256), P1B(@0)
    RawAdd16(UbI16(ub, P2A), UbI16(ub, P2A), UbI16(ub, P1B), totV);
    RawAdd16(UbI16(ub, P1B), UbI16(ub, P2B), UbI16(ub, P1A), totV);
    RawBarV();

    // Wave 14: 0%-conflict final masks -> P1A(@0), P2B(@256)
    RawAndMask0RREven<true>(UbI16(ub, P1A), UbI16(ub, P2A), UbI16(ub, 1536U), halfV);
    RawAndMask0RREven<false>(UbI16(ub, P2B), UbI16(ub, P1B), UbI16(ub, 2048U), halfV);
    RawBarV();

    // Wave 15: 0%-conflict final C -> P2A(@256)
    RawOr16(UbI16(ub, P2A), UbI16(ub, P1A), UbI16(ub, P2B), totV);
    RawBarV();

    if constexpr (FIXED_VA) {
        if ASCEND_IS_AIV {
            if (ioOff == 3072U) { scatter_vnchwconv_b16(VA4, VA2, reps, 16U, 1U); }
            else { scatter_vnchwconv_b16(VA6, VA2, reps, 16U, 1U); }
            pipe_barrier(PIPE_V);
        }
    } else { RawVnchwconvB16Va(reinterpret_cast<__ubuf__ uint64_t*>(ub + vaIo),
                      reinterpret_cast<__ubuf__ uint64_t*>(ub + vaOut), reps, 16U, 1U); }
}

template <uint32_t FULL_ROWS = 0U>
__aicore__ inline void RunK128Square(GM_ADDR aAddr, GM_ADDR cAddr, const Gf2kMulSquareTilingData& td)
{
    constexpr uint32_t TILE_ROWS = 1664U;
    const BlockRows span = GetBlockRows<FULL_ROWS>(td);
    int64_t rowStart = span.start;
    int64_t coreRows = span.count;
    uint32_t gmTileStep = 1U;
    if constexpr (FULL_ROWS == 0U) {
        if (td.n >= (1LL << 17)) {
            // At round t, neighbouring AIVs read neighbouring full tiles. Only
            // the final global tile needs a ragged transpose or short GM store.
            gmTileStep = static_cast<uint32_t>(GetBlockNum());
            rowStart = static_cast<int64_t>(GetBlockIdx()) * TILE_ROWS;
            const int64_t remaining = td.n - rowStart;
            if (remaining <= 0) return;
            const int64_t pitch = static_cast<int64_t>(gmTileStep) * TILE_ROWS;
            const int64_t last = (remaining - 1) / pitch;
            const int64_t suffix = remaining - last * pitch;
            coreRows = last * TILE_ROWS + (suffix < TILE_ROWS ? suffix : TILE_ROWS);
        }
    }
    if (coreRows <= 0) return;

    constexpr uint32_t MAX_COL_B = TILE_ROWS * 2U;         // 3,328 B (256 mod 512)
    constexpr uint32_t W_STRIDE = MAX_COL_B;               // 3,328 B
    constexpr uint32_t TILE_BYTES = TILE_ROWS * 16U;       // 26,624 B (0 mod 512)
    // P0 [0, 65536): masks(0..2559), VA(2560..3071), IO0, IO1, WRAP_EV, WRAP_OD
    constexpr uint32_t IO0_OFF = 3072U;                    // 0 mod 512 (P0)
    constexpr uint32_t IO1_OFF = IO0_OFF + TILE_BYTES;     // 29,696 (0 mod 512, P0, ends 56,320)
    constexpr uint32_t WRAP_EV = 56320U;                   // 0 mod 512 (P0, ends 59,648)
    constexpr uint32_t WRAP_OD = 59904U;                   // 256 mod 512 (P0, ends 63,232 <= 65,536)
    // P1 [65536, 131072): P1A(@0), P1B(@256)
    constexpr uint32_t P1A = 65536U;                       // 0 mod 512 (P1, ends 92,160)
    constexpr uint32_t P1B = 92416U;                       // 256 mod 512 (P1, ends 119,040 <= 131,072)
    // P2 [131072, 188416): P2A(@256), P2B(@0)
    constexpr uint32_t P2A = 131328U;                      // 256 mod 512 (P2, ends 157,952)
    constexpr uint32_t P2B = 158208U;                      // 0 mod 512 (P2, ends 184,832)
    constexpr uint32_t TOTAL_UB = P2B + TILE_BYTES;        // 184,832 B <= 188,416 B
    constexpr uint32_t VA_IO0 = 2560U, VA_IO1 = 2592U, VA_COL_IN = 2624U, VA_COL_OUT = 2656U;
    constexpr uint32_t VA_COL_IN_TAIL = 2688U, VA_COL_OUT_TAIL = 2720U;
    static_assert(TOTAL_UB <= UB_SAFE_LIMIT, "RunK128Square UB overflow");
    static_assert(6U * W_STRIDE + MAX_COL_B <= TILE_BYTES, "RunK128Square wrap scratch overflow");
    (void)WRAP_EV;
    (void)WRAP_OD;
    (void)P1B;

    UbArena<TOTAL_UB> arena;
    __ubuf__ uint8_t* const ub = arena.GetPtrScalar();

    __gm__ uint8_t* const gmA = reinterpret_cast<__gm__ uint8_t*>(aAddr) + rowStart * 16U;
    __gm__ uint8_t* gmC = reinterpret_cast<__gm__ uint8_t*>(cAddr);
    if (td.n >= (1LL << 17)) {
        GlobalTensor<uint8_t> output;
        output.SetGlobalBuffer(gmC, static_cast<uint32_t>(td.n) * 16U);
        output.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        gmC = const_cast<__gm__ uint8_t*>(output.GetPhyAddr());
    }
    gmC += rowStart * 16U;

    const uint32_t numTiles = static_cast<uint32_t>((coreRows + TILE_ROWS - 1) / TILE_ROWS);
    IssueK128SqCopyIn(0U, 0U, false, coreRows, TILE_ROWS, ub, IO0_OFF, IO1_OFF, gmA, gmTileStep);

    K128SquareInitMasks(ub);

    BuildRawVaTable(reinterpret_cast<__ubuf__ uint64_t*>(ub + VA_IO0), UbU16(ub, IO0_OFF));
    BuildRawVaTable(reinterpret_cast<__ubuf__ uint64_t*>(ub + VA_IO1), UbU16(ub, IO1_OFF));
    BuildColVaTable(reinterpret_cast<__ubuf__ uint64_t*>(ub + VA_COL_IN), UbU16(ub, P1A), TILE_ROWS, TILE_ROWS / 2U);
    BuildColOutVaTable(reinterpret_cast<__ubuf__ uint64_t*>(ub + VA_COL_OUT), UbU16(ub, P2A), TILE_ROWS);
    SetFlag<HardEvent::S_V>(EVENT_ID3);
    WaitFlag<HardEvent::S_V>(EVENT_ID3);
    RawBarV();

    if ASCEND_IS_AIV {
        vld_va_reg(VA0, reinterpret_cast<__ubuf__ uint64_t*>(ub + VA_COL_IN), L128);
        vld_va_reg(VA1, reinterpret_cast<__ubuf__ uint64_t*>(ub + VA_COL_IN), H128);
        vld_va_reg(VA2, reinterpret_cast<__ubuf__ uint64_t*>(ub + VA_COL_OUT), L128);
        vld_va_reg(VA3, reinterpret_cast<__ubuf__ uint64_t*>(ub + VA_COL_OUT), H128);
        vld_va_reg(VA4, reinterpret_cast<__ubuf__ uint64_t*>(ub + VA_IO0), L128);
        vld_va_reg(VA5, reinterpret_cast<__ubuf__ uint64_t*>(ub + VA_IO0), H128);
        vld_va_reg(VA6, reinterpret_cast<__ubuf__ uint64_t*>(ub + VA_IO1), L128);
        vld_va_reg(VA7, reinterpret_cast<__ubuf__ uint64_t*>(ub + VA_IO1), H128);
    }
    for (uint32_t t = 0U; t < numTiles; ++t) {
        const uint32_t slot = t & 1U;
        const uint32_t nextSlot = slot ^ 1U;
        const event_t ev = (slot == 0U) ? EVENT_ID0 : EVENT_ID1;
        const int64_t off = static_cast<int64_t>(t) * TILE_ROWS;
        const uint32_t cur = static_cast<uint32_t>((coreRows - off < TILE_ROWS) ? (coreRows - off) : TILE_ROWS);
        const uint32_t curAligned = CeilAlignU32(cur, 128U);
        const uint32_t ioOff = (slot == 0U) ? IO0_OFF : IO1_OFF;
        const uint32_t vaIo = (slot == 0U) ? VA_IO0 : VA_IO1;

        if (curAligned == TILE_ROWS) {
            WaitFlag<HardEvent::MTE2_V>(ev);
            if (t + 1U < numTiles) {
                IssueK128SqCopyIn(t + 1U, nextSlot, t >= 1U, coreRows, TILE_ROWS, ub, IO0_OFF, IO1_OFF, gmA, gmTileStep);
            }
            K128SquareComputeTile<TILE_ROWS, true>(ub, TILE_ROWS, ioOff, vaIo, VA_COL_IN, VA_COL_OUT);
        } else {
            BuildColVaTable(reinterpret_cast<__ubuf__ uint64_t*>(ub + VA_COL_IN_TAIL), UbU16(ub, P1A), curAligned, curAligned / 2U);
            BuildColOutVaTable(reinterpret_cast<__ubuf__ uint64_t*>(ub + VA_COL_OUT_TAIL), UbU16(ub, P2A), curAligned);
            SetFlag<HardEvent::S_V>(EVENT_ID3);
            WaitFlag<HardEvent::S_V>(EVENT_ID3);
            WaitFlag<HardEvent::MTE2_V>(ev);
            if (t + 1U < numTiles) {
                IssueK128SqCopyIn(t + 1U, nextSlot, t >= 1U, coreRows, TILE_ROWS, ub, IO0_OFF, IO1_OFF, gmA, gmTileStep);
            }
            K128SquareComputeTile<0U>(ub, curAligned, ioOff, vaIo, VA_COL_IN_TAIL, VA_COL_OUT_TAIL);
        }
        SetFlag<HardEvent::V_MTE3>(ev);
        WaitFlag<HardEvent::V_MTE3>(ev);
        StoreBytesRaw(gmC + off * gmTileStep * 16U, ub + ioOff, cur * 16U);
        if (t + 2U < numTiles) {
            SetFlag<HardEvent::MTE3_MTE2>(ev);
        }
    }
}

enum class TileAddressOrder { Raw, Columns, OutputColumns, ZeroExtended };

template <TileAddressOrder ORDER>
__aicore__ constexpr uint32_t TileAddressOffset(uint32_t row, uint32_t base, uint32_t zeroBase)
{
    if constexpr (ORDER == TileAddressOrder::Columns) {
        return base + (row % 8U) * 64U + (row / 8U) * 32U;
    } else if constexpr (ORDER == TileAddressOrder::OutputColumns) {
        const uint32_t column = (row % 8U) / 2U + 4U * (row % 2U);
        return base + column * 64U + (row / 8U) * 32U;
    } else if constexpr (ORDER == TileAddressOrder::ZeroExtended) {
        return ((row % 2U) ? zeroBase : base) + (row / 2U) * 32U;
    } else {
        return base + row * 32U;
    }
}

// For a single repeat all sixteen addresses are fixed at compile time.
template <TileAddressOrder DST, TileAddressOrder SRC, uint32_t D, uint32_t S, uint32_t Z = 0U>
__aicore__ inline void TransposeSmallTile(__ubuf__ uint8_t* ub)
{
    if ASCEND_IS_AIV {
        uint64_t d0[8], d1[8], s0[8], s1[8];
#pragma unroll
        for (uint32_t j = 0; j < 8U; ++j) {
            d0[j] = reinterpret_cast<uint64_t>(ub + TileAddressOffset<DST>(j, D, Z));
            d1[j] = reinterpret_cast<uint64_t>(ub + TileAddressOffset<DST>(j + 8U, D, Z));
            s0[j] = reinterpret_cast<uint64_t>(ub + TileAddressOffset<SRC>(j, S, Z));
            s1[j] = reinterpret_cast<uint64_t>(ub + TileAddressOffset<SRC>(j + 8U, S, Z));
        }
        set_va_reg_sb(VA0, d0);
        set_va_reg_sb(VA1, d1);
        set_va_reg_sb(VA2, s0);
        set_va_reg_sb(VA3, s1);
        scatter_vnchwconv_b16(VA0, VA2, 1U, 0U, 0U);
    }
}

__aicore__ inline void RunK128SquareB32Tile(
    __gm__ uint8_t* gmA, __gm__ uint8_t* gmC, uint32_t cur, __ubuf__ uint8_t* ub)
{
#if !(defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
    ub = reinterpret_cast<__ubuf__ uint8_t*>(0U);
#endif
    constexpr uint32_t IO0 = 0U;
    constexpr uint32_t M_0005 = 1024U, M_000A = 1280U, M_0050 = 1536U, M_00A0 = 1792U;
    constexpr uint32_t M_1111 = 2048U, M_4444 = 2304U, M_5555 = 2560U, M_AAAA = 2816U;
    constexpr uint32_t P1A = 4096U, Z_START = 4608U, C14_EV = 4864U, C9_EV = 5376U;
    constexpr uint32_t P1HI = 6144U;
    constexpr uint32_t E0L = 6656U, E1L = 7168U, E2L = 7680U, E3L = 8192U;
    constexpr uint32_t E0H = 8704U, E1H = 9216U, E2H = 9728U, E3H = 10240U;
    constexpr uint32_t M0L = 10752U, M1L = 11264U, M0H = 11776U, M1H = 12288U;
    constexpr uint32_t L_BUF = 12800U, H_BUF = 13312U;
    constexpr uint32_t W_S2 = 13824U, W_S1 = 14080U, W_B7 = 14336U, W_B5 = 14592U, W_B6 = 14848U;
    constexpr uint32_t W_E7 = 15104U, W_O7 = 15360U, W_E5 = 15616U, W_E6 = 15872U, W_O5 = 16128U, W_O6 = 16384U;
    constexpr uint32_t W_E56 = 16640U, W_O56 = 16896U, W_EVR = 17152U, W_ODR = 17408U;
    constexpr uint32_t WRAP_EV = 17664U, WRAP_OD = 17920U;
    constexpr uint32_t H5 = 18432U, H130 = 18944U, C14_OD = 19456U, C9_OD = 19712U;
    constexpr uint32_t L_EV_W = 19968U, EV_EV = 20224U, EV_OD = 20480U, OD_EV = 20736U, OD_OD = 20992U;
    constexpr uint32_t OUT_BUF = 21504U;
    static_assert(OUT_BUF + 512U <= 184832U, "RunK128SquareB32Tile UB overflow");

    LoadBytesRaw(ub + IO0, gmA, cur * 16U);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    SetFullMask16();
    RawDup16(UbI16(ub, M_0005), static_cast<int16_t>(0x0005), 1U);
    RawDup16(UbI16(ub, M_000A), static_cast<int16_t>(0x000A), 1U);
    RawDup16(UbI16(ub, M_0050), static_cast<int16_t>(0x0050), 1U);
    RawDup16(UbI16(ub, M_00A0), static_cast<int16_t>(0x00A0), 1U);
    RawDup16(UbI16(ub, M_1111), static_cast<int16_t>(0x1111), 1U);
    RawDup16(UbI16(ub, M_4444), static_cast<int16_t>(0x4444), 1U);
    RawDup16(UbI16(ub, M_5555), static_cast<int16_t>(0x5555), 1U);
    RawDup16(UbI16(ub, M_AAAA), static_cast<int16_t>(0xAAAA), 1U);
    RawDup16(UbI16(ub, Z_START), 0, 5U);
    RawBarV();

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    TransposeSmallTile<TileAddressOrder::Columns, TileAddressOrder::Raw, P1A, IO0>(ub);

    if ASCEND_IS_AIV {
        // Wave 1: split P1HI + mask low byte nibbles + top wrap shift
        vshr(UbU16(ub, P1HI), UbU16(ub, P1A), 8U, 2U, 1U, 1U, 8U, 8U, false);
        vand(UbI16(ub, E0L), UbI16(ub, P1A), UbI16(ub, M_0005), 2U, 1U, 1U, 1U, 8U, 8U, 0U);
        vand(UbI16(ub, E1L), UbI16(ub, P1A), UbI16(ub, M_000A), 2U, 1U, 1U, 1U, 8U, 8U, 0U);
        vand(UbI16(ub, E2L), UbI16(ub, P1A), UbI16(ub, M_0050), 2U, 1U, 1U, 1U, 8U, 8U, 0U);
        vand(UbI16(ub, E3L), UbI16(ub, P1A), UbI16(ub, M_00A0), 2U, 1U, 1U, 1U, 8U, 8U, 0U);
        vshl(UbU16(ub, W_S2), UbU16(ub, P1A + 448U), 2U, 1U, 1U, 1U, 8U, 8U);
        vshl(UbU16(ub, W_S1), UbU16(ub, P1A + 448U), 1U, 1U, 1U, 1U, 8U, 8U);
        vshr(UbU16(ub, W_B7), UbU16(ub, P1A + 448U), 15U, 1U, 1U, 1U, 8U, 8U, false);
        pipe_barrier(PIPE_V);

        // Wave 2: low byte vmuls + high byte mask + wrap b5/b6/b7
        vmuls(UbI16(ub, E0L), UbI16(ub, E0L), static_cast<int16_t>(5), 2U, 1U, 1U, 8U, 8U);
        vmuls(UbI16(ub, E1L), UbI16(ub, E1L), static_cast<int16_t>(10), 2U, 1U, 1U, 8U, 8U);
        vmuls(UbI16(ub, E2L), UbI16(ub, E2L), static_cast<int16_t>(80), 2U, 1U, 1U, 8U, 8U);
        vmuls(UbI16(ub, E3L), UbI16(ub, E3L), static_cast<int16_t>(160), 2U, 1U, 1U, 8U, 8U);
        vand(UbI16(ub, E0H), UbI16(ub, P1HI), UbI16(ub, M_0005), 2U, 1U, 1U, 1U, 8U, 8U, 0U);
        vand(UbI16(ub, E1H), UbI16(ub, P1HI), UbI16(ub, M_000A), 2U, 1U, 1U, 1U, 8U, 8U, 0U);
        vand(UbI16(ub, E2H), UbI16(ub, P1HI), UbI16(ub, M_0050), 2U, 1U, 1U, 1U, 8U, 8U, 0U);
        vand(UbI16(ub, E3H), UbI16(ub, P1HI), UbI16(ub, M_00A0), 2U, 1U, 1U, 1U, 8U, 8U, 0U);
        vshr(UbU16(ub, W_B5), UbU16(ub, W_S2), 15U, 1U, 1U, 1U, 8U, 8U, false);
        vshr(UbU16(ub, W_B6), UbU16(ub, W_S1), 15U, 1U, 1U, 1U, 8U, 8U, false);
        vmuls(UbI16(ub, W_E7), UbI16(ub, W_B7), static_cast<int16_t>(0x1045), 1U, 1U, 1U, 8U, 8U);
        vmuls(UbI16(ub, W_O7), UbI16(ub, W_B7), static_cast<int16_t>(0x0022), 1U, 1U, 1U, 8U, 8U);
        pipe_barrier(PIPE_V);

        // Wave 3: low byte merge + high byte vmuls + wrap b5/b6 terms
        vor(UbI16(ub, M0L), UbI16(ub, E0L), UbI16(ub, E2L), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, M1L), UbI16(ub, E1L), UbI16(ub, E3L), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vmuls(UbI16(ub, E0H), UbI16(ub, E0H), static_cast<int16_t>(5), 2U, 1U, 1U, 8U, 8U);
        vmuls(UbI16(ub, E1H), UbI16(ub, E1H), static_cast<int16_t>(10), 2U, 1U, 1U, 8U, 8U);
        vmuls(UbI16(ub, E2H), UbI16(ub, E2H), static_cast<int16_t>(80), 2U, 1U, 1U, 8U, 8U);
        vmuls(UbI16(ub, E3H), UbI16(ub, E3H), static_cast<int16_t>(160), 2U, 1U, 1U, 8U, 8U);
        vmuls(UbI16(ub, W_E5), UbI16(ub, W_B5), static_cast<int16_t>(0x0104), 1U, 1U, 1U, 8U, 8U);
        vmuls(UbI16(ub, W_E6), UbI16(ub, W_B6), static_cast<int16_t>(0x0410), 1U, 1U, 1U, 8U, 8U);
        vmuls(UbI16(ub, W_O5), UbI16(ub, W_B5), static_cast<int16_t>(0x000A), 1U, 1U, 1U, 8U, 8U);
        vmuls(UbI16(ub, W_O6), UbI16(ub, W_B6), static_cast<int16_t>(0x0028), 1U, 1U, 1U, 8U, 8U);
        pipe_barrier(PIPE_V);

        // Wave 4
        vand(UbI16(ub, M0L), UbI16(ub, M0L), UbI16(ub, M_1111), 2U, 1U, 1U, 1U, 8U, 8U, 0U);
        vand(UbI16(ub, M1L), UbI16(ub, M1L), UbI16(ub, M_4444), 2U, 1U, 1U, 1U, 8U, 8U, 0U);
        vor(UbI16(ub, M0H), UbI16(ub, E0H), UbI16(ub, E2H), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, M1H), UbI16(ub, E1H), UbI16(ub, E3H), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(UbI16(ub, W_E56), UbI16(ub, W_E5), UbI16(ub, W_E6), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(UbI16(ub, W_O56), UbI16(ub, W_O5), UbI16(ub, W_O6), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        // Wave 5
        vor(UbI16(ub, L_BUF), UbI16(ub, M0L), UbI16(ub, M1L), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, H_BUF), UbI16(ub, M0L + 256U), UbI16(ub, M1L + 256U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, M0H), UbI16(ub, M0H), UbI16(ub, M_1111), 2U, 1U, 1U, 1U, 8U, 8U, 0U);
        vand(UbI16(ub, M1H), UbI16(ub, M1H), UbI16(ub, M_4444), 2U, 1U, 1U, 1U, 8U, 8U, 0U);
        vadd(UbI16(ub, W_EVR), UbI16(ub, W_E56), UbI16(ub, W_E7), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(UbI16(ub, W_ODR), UbI16(ub, W_O56), UbI16(ub, W_O7), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        // Wave 6
        vor(UbI16(ub, L_BUF + 256U), UbI16(ub, M0H), UbI16(ub, M1H), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, H_BUF + 256U), UbI16(ub, M0H + 256U), UbI16(ub, M1H + 256U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, WRAP_EV), UbI16(ub, W_EVR), UbI16(ub, M_5555), 1U, 1U, 1U, 1U, 8U, 8U, 0U);
        vand(UbI16(ub, WRAP_OD), UbI16(ub, W_ODR), UbI16(ub, M_AAAA), 1U, 1U, 1U, 1U, 8U, 8U, 0U);
        pipe_barrier(PIPE_V);

        // Wave 7: Reduce128 multiply + carries
        vmuls(UbI16(ub, H5), UbI16(ub, H_BUF), static_cast<int16_t>(5), 2U, 1U, 1U, 8U, 8U);
        vmuls(UbI16(ub, H130), UbI16(ub, H_BUF), static_cast<int16_t>(130), 2U, 1U, 1U, 8U, 8U);
        vshr(UbU16(ub, C14_OD), UbU16(ub, H_BUF), 14U, 1U, 1U, 1U, 8U, 8U, false);
        vshr(UbU16(ub, C14_EV + 64U), UbU16(ub, H_BUF + 256U), 14U, 1U, 1U, 1U, 8U, 8U, false);
        vshr(UbU16(ub, C9_OD), UbU16(ub, H_BUF), 9U, 1U, 1U, 1U, 8U, 8U, false);
        vshr(UbU16(ub, C9_EV + 64U), UbU16(ub, H_BUF + 256U), 9U, 1U, 1U, 1U, 8U, 8U, false);
        vadd(UbI16(ub, L_EV_W), UbI16(ub, L_BUF), UbI16(ub, WRAP_EV), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        // Wave 8
        vand(UbI16(ub, H5), UbI16(ub, H5), UbI16(ub, M_5555), 2U, 1U, 1U, 1U, 8U, 8U, 0U);
        vadd(UbI16(ub, EV_EV), UbI16(ub, L_EV_W), UbI16(ub, C14_EV), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(UbI16(ub, EV_OD), UbI16(ub, L_BUF + 256U), UbI16(ub, C14_OD), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, C9_EV), UbI16(ub, C9_EV), UbI16(ub, WRAP_OD), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(UbI16(ub, OD_OD), UbI16(ub, H130 + 256U), UbI16(ub, C9_OD), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        // Wave 9
        vadd(UbI16(ub, EV_EV), UbI16(ub, EV_EV), UbI16(ub, H5), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(UbI16(ub, EV_OD), UbI16(ub, EV_OD), UbI16(ub, H5 + 256U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(UbI16(ub, OD_EV), UbI16(ub, H130), UbI16(ub, C9_EV), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, OD_OD), UbI16(ub, OD_OD), UbI16(ub, M_AAAA), 1U, 1U, 1U, 1U, 8U, 8U, 0U);
        pipe_barrier(PIPE_V);

        // Wave 10
        vand(UbI16(ub, EV_EV), UbI16(ub, EV_EV), UbI16(ub, M_5555), 1U, 1U, 1U, 1U, 8U, 8U, 0U);
        vand(UbI16(ub, EV_OD), UbI16(ub, EV_OD), UbI16(ub, M_5555), 1U, 1U, 1U, 1U, 8U, 8U, 0U);
        vand(UbI16(ub, OD_EV), UbI16(ub, OD_EV), UbI16(ub, M_AAAA), 1U, 1U, 1U, 1U, 8U, 8U, 0U);
        pipe_barrier(PIPE_V);

        // Wave 11
        vor(UbI16(ub, OUT_BUF), UbI16(ub, EV_EV), UbI16(ub, OD_EV), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, OUT_BUF + 256U), UbI16(ub, EV_OD), UbI16(ub, OD_OD), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
    }

    TransposeSmallTile<TileAddressOrder::Raw, TileAddressOrder::OutputColumns, IO0, OUT_BUF>(ub);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    StoreBytesRaw(gmC, ub + IO0, cur * 16U);
}

// These small launches encode the last valid row count, not the input data, in the key.
// Share one implementation across tail sizes so specializing the DMA bounds costs little I-cache.
__aicore__ static __attribute__((noinline)) void RunK128SquareShard32(GM_ADDR a, GM_ADDR c, uint32_t lastRows)
{
    const uint32_t block = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t cur = block + 1U == static_cast<uint32_t>(GetBlockNum()) ? lastRows : 32U;
    const uint32_t off = block * 32U * 16U;
    UbArena<UB_SAFE_LIMIT> arena;
    RunK128SquareB32Tile(reinterpret_cast<__gm__ uint8_t*>(a) + off,
        reinterpret_cast<__gm__ uint8_t*>(c) + off, cur, arena.GetPtrScalar());
}

template <uint32_t FULL_ROWS = 0U>
__aicore__ inline void RunK128SquareSingleTile(GM_ADDR aAddr, GM_ADDR cAddr, const Gf2kMulSquareTilingData& td)
{
    if constexpr (FULL_ROWS == 0U) {
        if (td.rowsPerCore == 32 && td.coreNum == GetBlockNum()) {
            const uint32_t last = static_cast<uint32_t>(td.n - (td.coreNum - 1) * 32);
            RunK128SquareShard32(aAddr, cAddr, last);
            return;
        }
    }
    const BlockRows span = GetBlockRows<FULL_ROWS>(td);
    const int64_t rowStart = span.start;
    const int64_t coreRows = span.count;
    if (coreRows <= 0) {
        return;
    }

    constexpr uint32_t TILE_ROWS = 1664U;                  // 13 * 128
    constexpr uint32_t MAX_COL_B = TILE_ROWS * 2U;         // 3,328 B (256 mod 512)
    constexpr uint32_t W_STRIDE = MAX_COL_B;               // 3,328 B
    constexpr uint32_t TILE_BYTES = TILE_ROWS * 16U;       // 26,624 B (0 mod 512)
    constexpr uint32_t IO0_OFF = 3072U;                    // 0 mod 512 (P0)
    constexpr uint32_t WRAP_EV = 56320U;                   // 0 mod 512 (P0)
    constexpr uint32_t WRAP_OD = 59904U;                   // 256 mod 512 (P0)
    constexpr uint32_t P1A = 65536U;                       // 0 mod 512 (P1)
    constexpr uint32_t P1B = 92416U;                       // 256 mod 512 (P1)
    constexpr uint32_t P2A = 131328U;                      // 256 mod 512 (P2)
    constexpr uint32_t P2B = 158208U;                      // 0 mod 512 (P2)
    constexpr uint32_t TOTAL_UB = P2B + TILE_BYTES;        // 184,832 B <= 188,416 B
    constexpr uint32_t VA_IO0 = 2560U, VA_COL_IN = 2592U, VA_COL_OUT = 2624U;
    static_assert(TOTAL_UB <= UB_SAFE_LIMIT, "RunK128SquareSingleTile UB overflow");
    static_assert(6U * W_STRIDE + MAX_COL_B <= TILE_BYTES, "RunK128SquareSingleTile wrap scratch overflow");
    (void)WRAP_EV;
    (void)WRAP_OD;
    (void)P1B;

    UbArena<TOTAL_UB> arena;
    __ubuf__ uint8_t* const ub = arena.GetPtrScalar();

    __gm__ uint8_t* const gmA = reinterpret_cast<__gm__ uint8_t*>(aAddr) + rowStart * 16U;
    __gm__ uint8_t* const gmC = reinterpret_cast<__gm__ uint8_t*>(cAddr) + rowStart * 16U;

    const uint32_t cur = static_cast<uint32_t>((coreRows < TILE_ROWS) ? coreRows : TILE_ROWS);
    if (cur <= 32U) {
        RunK128SquareB32Tile(gmA, gmC, cur, ub);
        return;
    }
    const uint32_t curAligned = CeilAlignU32(cur, 128U);
    LoadBytesRaw(ub + IO0_OFF, gmA, cur * 16U);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    K128SquareInitMasks(ub);

    BuildRawVaTable(reinterpret_cast<__ubuf__ uint64_t*>(ub + VA_IO0), UbU16(ub, IO0_OFF));
    if (curAligned == 128U) {
        BuildColVaTable(reinterpret_cast<__ubuf__ uint64_t*>(ub + VA_COL_IN), UbU16(ub, P1A), 128U, 64U);
        BuildColOutVaTable(reinterpret_cast<__ubuf__ uint64_t*>(ub + VA_COL_OUT), UbU16(ub, P2A), 128U);
        SetFlag<HardEvent::S_V>(EVENT_ID3);
        WaitFlag<HardEvent::S_V>(EVENT_ID3);
        RawBarV();
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        K128SquareComputeTile<128U>(ub, 128U, IO0_OFF, VA_IO0, VA_COL_IN, VA_COL_OUT);
    } else if (curAligned == 512U) {
        BuildColVaTable(reinterpret_cast<__ubuf__ uint64_t*>(ub + VA_COL_IN), UbU16(ub, P1A), 512U, 256U);
        BuildColOutVaTable(reinterpret_cast<__ubuf__ uint64_t*>(ub + VA_COL_OUT), UbU16(ub, P2A), 512U);
        SetFlag<HardEvent::S_V>(EVENT_ID3);
        WaitFlag<HardEvent::S_V>(EVENT_ID3);
        RawBarV();
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        K128SquareComputeTile<512U>(ub, 512U, IO0_OFF, VA_IO0, VA_COL_IN, VA_COL_OUT);
    } else if (curAligned == 896U) {
        BuildColVaTable(reinterpret_cast<__ubuf__ uint64_t*>(ub + VA_COL_IN), UbU16(ub, P1A), 896U, 448U);
        BuildColOutVaTable(reinterpret_cast<__ubuf__ uint64_t*>(ub + VA_COL_OUT), UbU16(ub, P2A), 896U);
        SetFlag<HardEvent::S_V>(EVENT_ID3);
        WaitFlag<HardEvent::S_V>(EVENT_ID3);
        RawBarV();
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        K128SquareComputeTile<896U>(ub, 896U, IO0_OFF, VA_IO0, VA_COL_IN, VA_COL_OUT);
    } else {
        BuildColVaTable(reinterpret_cast<__ubuf__ uint64_t*>(ub + VA_COL_IN), UbU16(ub, P1A), curAligned, curAligned / 2U);
        BuildColOutVaTable(reinterpret_cast<__ubuf__ uint64_t*>(ub + VA_COL_OUT), UbU16(ub, P2A), curAligned);
        SetFlag<HardEvent::S_V>(EVENT_ID3);
        WaitFlag<HardEvent::S_V>(EVENT_ID3);
        RawBarV();
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        K128SquareComputeTile<0U>(ub, curAligned, IO0_OFF, VA_IO0, VA_COL_IN, VA_COL_OUT);
    }

    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    StoreBytesRaw(gmC, ub + IO0_OFF, cur * 16U);
}

// ============================================================================
// Engine 7: k = 128, mul 3-Spaced K27 int32 vmul (B=64 1-Pass)
// ============================================================================
__aicore__ inline void BuildZextRawVaTable(__ubuf__ uint64_t* dstU64, __ubuf__ uint16_t* rawBase,
    __ubuf__ uint16_t* zeroBase)
{
    if ASCEND_IS_AIV {
        const uint64_t rb = reinterpret_cast<uint64_t>(rawBase) >> 5U;
        const uint64_t zb = reinterpret_cast<uint64_t>(zeroBase) >> 5U;
#pragma unroll
        for (uint32_t g = 0U; g < 4U; ++g) {
            const uint64_t r0 = rb + static_cast<uint64_t>(2U * g);
            const uint64_t z0 = zb + static_cast<uint64_t>(2U * g);
            dstU64[g] = (r0 & 0xFFFFULL)
                | ((z0 & 0xFFFFULL) << 16U)
                | (((r0 + 1ULL) & 0xFFFFULL) << 32U)
                | (((z0 + 1ULL) & 0xFFFFULL) << 48U);
        }
    }
}

__aicore__ static __attribute__((noinline)) void RunK128MulK27B64Tile(
    __gm__ uint8_t* gmA, __gm__ uint8_t* gmB, __gm__ uint8_t* gmC,
    int64_t off, uint32_t cur, __ubuf__ uint8_t* ub, bool initOnce)
{
    constexpr uint32_t RC = 0U, RA = 0U, RB = 1024U, ZBUF = 2048U, VA = 3072U;
    constexpr uint32_t M_M3 = 4096U, M_M3_32 = 4608U, M_FFFF = 5120U, DUMP = 6144U;
    constexpr uint32_t CA = 8192U, CB = 15616U;
    __ubuf__ uint64_t* const vaRA = UbU64(ub, VA);
    __ubuf__ uint64_t* const vaRB = vaRA + 4U;
    __ubuf__ uint64_t* const vaCA = vaRA + 8U;
    __ubuf__ uint64_t* const vaCB = vaRA + 12U;
    __ubuf__ uint64_t* const vaRC = vaRA + 16U;

    LoadBytesRaw(ub + RA, gmA + off * 16, cur * 16U);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    LoadBytesRaw(ub + RB, gmB + off * 16, cur * 16U);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

    SetFullMask16();
    if (initOnce) {
        RawDup16(UbI16(ub, ZBUF), 0, 4U);
        RawInitDualMask32(UbI32(ub, M_M3), 0x00009249);
        RawInitDualMask32(UbI32(ub, M_M3_32), 0x49249249);
        RawInitDualMask32(UbI32(ub, M_FFFF), 0x0000FFFF);
        BuildZextRawVaTable(vaRA, UbU16(ub, RA), UbU16(ub, ZBUF));
        BuildZextRawVaTable(vaRB, UbU16(ub, RB), UbU16(ub, ZBUF));
        BuildZextRawVaTable(vaRC, UbU16(ub, RC), UbU16(ub, DUMP));
        BuildColVaTable(vaCA, UbU16(ub, CA), 128U, 64U);
        BuildColVaTable(vaCB, UbU16(ub, CB), 128U, 64U);
        SetFlag<HardEvent::S_V>(EVENT_ID2);
        WaitFlag<HardEvent::S_V>(EVENT_ID2);
        RawBarV();
    }

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    RawVnchwconvB16Va(vaCA, vaRA, 4U, 1U, 8U);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    RawVnchwconvB16Va(vaCB, vaRB, 4U, 1U, 8U);

    if ASCEND_IS_AIV {
        // Expand 8 -> 12 -> 18 -> 27
        constexpr uint32_t XT0 = 24576U, XT1 = 27136U, XT2 = 29696U, XT3 = 32256U;
        vor(UbI16(ub, XT0), UbI16(ub, CA), UbI16(ub, CA + 1024U), 4U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, XT1), UbI16(ub, CA), UbI16(ub, CA + 1024U), 4U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, XT2), UbI16(ub, CB), UbI16(ub, CB + 1024U), 4U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, XT3), UbI16(ub, CB), UbI16(ub, CB + 1024U), 4U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vsub(UbI16(ub, CA + 2048U), UbI16(ub, XT0), UbI16(ub, XT1), 4U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(UbI16(ub, CB + 2048U), UbI16(ub, XT2), UbI16(ub, XT3), 4U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

#pragma unroll
        for (uint32_t v = 0U; v < 2U; ++v) {
            vor(UbI16(ub, XT0 + v * 256U), UbI16(ub, CA + v * 256U), UbI16(ub, CA + 512U + v * 256U), 3U, 1U, 1U, 1U, 16U, 32U, 32U);
            vand(UbI16(ub, XT1 + v * 256U), UbI16(ub, CA + v * 256U), UbI16(ub, CA + 512U + v * 256U), 3U, 1U, 1U, 1U, 16U, 32U, 32U);
            vor(UbI16(ub, XT2 + v * 256U), UbI16(ub, CB + v * 256U), UbI16(ub, CB + 512U + v * 256U), 3U, 1U, 1U, 1U, 16U, 32U, 32U);
            vand(UbI16(ub, XT3 + v * 256U), UbI16(ub, CB + v * 256U), UbI16(ub, CB + 512U + v * 256U), 3U, 1U, 1U, 1U, 16U, 32U, 32U);
        }
        pipe_barrier(PIPE_V);
        vsub(UbI16(ub, CA + 3072U), UbI16(ub, XT0), UbI16(ub, XT1), 6U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(UbI16(ub, CB + 3072U), UbI16(ub, XT2), UbI16(ub, XT3), 6U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        vor(UbI16(ub, XT0), UbI16(ub, CA), UbI16(ub, CA + 256U), 9U, 1U, 1U, 1U, 8U, 16U, 16U);
        vand(UbI16(ub, XT1), UbI16(ub, CA), UbI16(ub, CA + 256U), 9U, 1U, 1U, 1U, 8U, 16U, 16U);
        vor(UbI16(ub, XT2), UbI16(ub, CB), UbI16(ub, CB + 256U), 9U, 1U, 1U, 1U, 8U, 16U, 16U);
        vand(UbI16(ub, XT3), UbI16(ub, CB), UbI16(ub, CB + 256U), 9U, 1U, 1U, 1U, 8U, 16U, 16U);
        pipe_barrier(PIPE_V);
        vsub(UbI16(ub, CA + 4608U), UbI16(ub, XT0), UbI16(ub, XT1), 9U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(UbI16(ub, CB + 4608U), UbI16(ub, XT2), UbI16(ub, XT3), 9U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        // Batch Clmul16: 9-mul vadd-only 3-phase (27 vecs)
        constexpr uint32_t A0 = 24576U, A1 = 31744U, A2 = 38912U;
        constexpr uint32_t B0 = 46336U, B1 = 53504U, B2 = 60672U;
        constexpr uint32_t P00 = 68096U, P01 = 75264U, P10 = 82688U, P02 = 89856U, P11 = 96768U;
        constexpr uint32_t P20 = 104192U, P12 = 111104U, P21 = 118528U, P22 = 125440U;
        constexpr uint8_t NV = 27U;

        vshr(UbU32(ub, A1), UbU32(ub, CA), 1U, NV, 1U, 1U, 8U, 8U, false);
        vshr(UbU32(ub, A2), UbU32(ub, CA), 2U, NV, 1U, 1U, 8U, 8U, false);
        vshr(UbU32(ub, B1), UbU32(ub, CB), 1U, NV, 1U, 1U, 8U, 8U, false);
        vshr(UbU32(ub, B2), UbU32(ub, CB), 2U, NV, 1U, 1U, 8U, 8U, false);
        RawAndMask32_0RR<false>(UbI32(ub, A0), UbI32(ub, CA), UbI32(ub, M_M3), NV);
        RawAndMask32_0RR<true>(UbI32(ub, B0), UbI32(ub, CB), UbI32(ub, M_M3), NV);
        pipe_barrier(PIPE_V);

        RawAndMask32_0RR<false>(UbI32(ub, A1), UbI32(ub, A1), UbI32(ub, M_M3), NV);
        RawAndMask32_0RR<false>(UbI32(ub, A2), UbI32(ub, A2), UbI32(ub, M_M3), NV);
        RawAndMask32_0RR<true>(UbI32(ub, B1), UbI32(ub, B1), UbI32(ub, M_M3), NV);
        RawAndMask32_0RR<true>(UbI32(ub, B2), UbI32(ub, B2), UbI32(ub, M_M3), NV);
        vmul(UbI32(ub, P00), UbI32(ub, A0), UbI32(ub, B0), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        vmul(UbI32(ub, P01), UbI32(ub, A0), UbI32(ub, B1), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vmul(UbI32(ub, P10), UbI32(ub, A1), UbI32(ub, B0), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vmul(UbI32(ub, P02), UbI32(ub, A0), UbI32(ub, B2), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vmul(UbI32(ub, P11), UbI32(ub, A1), UbI32(ub, B1), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vmul(UbI32(ub, P20), UbI32(ub, A2), UbI32(ub, B0), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vmul(UbI32(ub, P12), UbI32(ub, A1), UbI32(ub, B2), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vmul(UbI32(ub, P21), UbI32(ub, A2), UbI32(ub, B1), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vmul(UbI32(ub, P22), UbI32(ub, A2), UbI32(ub, B2), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        RawAndMask32_0RR<false>(UbI32(ub, P00), UbI32(ub, P00), UbI32(ub, M_M3_32), NV);
        pipe_barrier(PIPE_V);

        RawAndMask32_0RR<false>(UbI32(ub, P01), UbI32(ub, P01), UbI32(ub, M_M3_32), NV);
        RawAndMask32_0RR<true>(UbI32(ub, P10), UbI32(ub, P10), UbI32(ub, M_M3_32), NV);
        RawAndMask32_0RR<true>(UbI32(ub, P02), UbI32(ub, P02), UbI32(ub, M_M3_32), NV);
        RawAndMask32_0RR<false>(UbI32(ub, P11), UbI32(ub, P11), UbI32(ub, M_M3_32), NV);
        RawAndMask32_0RR<true>(UbI32(ub, P20), UbI32(ub, P20), UbI32(ub, M_M3_32), NV);
        RawAndMask32_0RR<false>(UbI32(ub, P12), UbI32(ub, P12), UbI32(ub, M_M3_32), NV);
        RawAndMask32_0RR<true>(UbI32(ub, P21), UbI32(ub, P21), UbI32(ub, M_M3_32), NV);
        RawAndMask32_0RR<false>(UbI32(ub, P22), UbI32(ub, P22), UbI32(ub, M_M3_32), NV);
        pipe_barrier(PIPE_V);

        vadd(UbI32(ub, P01), UbI32(ub, P01), UbI32(ub, P10), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(UbI32(ub, P11), UbI32(ub, P02), UbI32(ub, P11), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(UbI32(ub, P12), UbI32(ub, P12), UbI32(ub, P21), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vshl(UbU32(ub, A1 + 256U), UbU32(ub, P22), 3U, NV, 1U, 1U, 8U, 8U);
        pipe_barrier(PIPE_V);

        vadd(UbI32(ub, P11), UbI32(ub, P11), UbI32(ub, P20), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        vshl(UbU32(ub, A2 + 256U), UbU32(ub, P12), 3U, NV, 1U, 1U, 8U, 8U);
        vadd(UbI32(ub, P01), UbI32(ub, P01), UbI32(ub, A1 + 256U), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        vadd(UbI32(ub, P00), UbI32(ub, P00), UbI32(ub, A2 + 256U), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        RawAndMask32_0RR<false>(UbI32(ub, P01), UbI32(ub, P01), UbI32(ub, M_M3_32), NV);
        RawAndMask32_0RR<false>(UbI32(ub, P11), UbI32(ub, P11), UbI32(ub, M_M3_32), NV);
        pipe_barrier(PIPE_V);

        RawAndMask32_0RR<false>(UbI32(ub, P00), UbI32(ub, P00), UbI32(ub, M_M3_32), NV);
        vshl(UbU32(ub, A1 + 256U), UbU32(ub, P01), 1U, NV, 1U, 1U, 8U, 8U);
        vshl(UbU32(ub, A2 + 256U), UbU32(ub, P11), 2U, NV, 1U, 1U, 8U, 8U);
        pipe_barrier(PIPE_V);

        constexpr uint32_t P27 = 24576U;
        vor(UbI16(ub, P27), UbI16(ub, P00), UbI16(ub, A1 + 256U), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vor(UbI16(ub, P27), UbI16(ub, P27), UbI16(ub, A2 + 256U), NV, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        // Combine L3: 27 -> Z0, Z1, Z2 (9 vecs each)
        constexpr uint32_t Z0 = 40960U, Z1 = 43520U, Z2 = 46080U, S0 = 49152U, S1 = 51712U;
        vor(UbI16(ub, Z0), UbI16(ub, P27), UbI16(ub, P27), 9U, 1U, 1U, 1U, 8U, 16U, 16U);
        vor(UbI16(ub, Z2), UbI16(ub, P27 + 256U), UbI16(ub, P27 + 256U), 9U, 1U, 1U, 1U, 8U, 16U, 16U);
        vor(UbI16(ub, S0), UbI16(ub, P27), UbI16(ub, P27 + 256U), 9U, 1U, 1U, 1U, 8U, 16U, 16U);
        vand(UbI16(ub, S1), UbI16(ub, P27), UbI16(ub, P27 + 256U), 9U, 1U, 1U, 1U, 8U, 16U, 16U);
        pipe_barrier(PIPE_V);
        vsub(UbI16(ub, Z1), UbI16(ub, S0), UbI16(ub, S1), 9U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vor(UbI16(ub, S0), UbI16(ub, Z1), UbI16(ub, P27 + 18U * 256U), 9U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, S1), UbI16(ub, Z1), UbI16(ub, P27 + 18U * 256U), 9U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vsub(UbI16(ub, Z1), UbI16(ub, S0), UbI16(ub, S1), 9U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        // Combine L2: 3 groups x 7 vecs at C2 (stride 2048U)
        constexpr uint32_t C2 = 57344U, LH0 = 65536U, D0 = 68608U, SX_OR = 73728U, SX_AN = 76800U;
#pragma unroll
        for (uint32_t k = 0U; k < 3U; ++k) {
            const uint32_t zk = Z0 + k * 2560U;
            vor(UbI16(ub, SX_OR + k * 1024U), UbI16(ub, zk), UbI16(ub, zk + 256U), 3U, 1U, 1U, 1U, 8U, 16U, 16U);
            vand(UbI16(ub, SX_AN + k * 1024U), UbI16(ub, zk), UbI16(ub, zk + 256U), 3U, 1U, 1U, 1U, 8U, 16U, 16U);
        }
        vor(UbI16(ub, C2), UbI16(ub, Z0), UbI16(ub, Z0), 3U, 1U, 1U, 1U, 64U, 16U, 16U);
        vor(UbI16(ub, C2 + 256U), UbI16(ub, Z1), UbI16(ub, Z1), 3U, 1U, 1U, 1U, 64U, 16U, 16U);
        vor(UbI16(ub, C2 + 1280U), UbI16(ub, Z1 + 256U), UbI16(ub, Z1 + 256U), 3U, 1U, 1U, 1U, 64U, 16U, 16U);
        vor(UbI16(ub, C2 + 1536U), UbI16(ub, Z2 + 256U), UbI16(ub, Z2 + 256U), 3U, 1U, 1U, 1U, 64U, 16U, 16U);
        pipe_barrier(PIPE_V);
#pragma unroll
        for (uint32_t k = 0U; k < 3U; ++k) {
            vsub(UbI16(ub, LH0 + k * 1024U), UbI16(ub, SX_OR + k * 1024U), UbI16(ub, SX_AN + k * 1024U), 3U, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        pipe_barrier(PIPE_V);
#pragma unroll
        for (uint32_t k = 0U; k < 3U; ++k) {
            const uint32_t zk = Z0 + k * 2560U;
            vor(UbI16(ub, SX_OR + k * 1024U), UbI16(ub, zk + 1536U), UbI16(ub, LH0 + k * 1024U), 3U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, SX_AN + k * 1024U), UbI16(ub, zk + 1536U), UbI16(ub, LH0 + k * 1024U), 3U, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        pipe_barrier(PIPE_V);
#pragma unroll
        for (uint32_t k = 0U; k < 3U; ++k) {
            vsub(UbI16(ub, D0 + k * 1024U), UbI16(ub, SX_OR + k * 1024U), UbI16(ub, SX_AN + k * 1024U), 3U, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        pipe_barrier(PIPE_V);
        vor(UbI16(ub, SX_OR), UbI16(ub, Z2), UbI16(ub, D0), 3U, 1U, 1U, 1U, 8U, 16U, 8U);
        vand(UbI16(ub, SX_AN), UbI16(ub, Z2), UbI16(ub, D0), 3U, 1U, 1U, 1U, 8U, 16U, 8U);
        vor(UbI16(ub, SX_OR + 1024U), UbI16(ub, Z0 + 256U), UbI16(ub, D0 + 2048U), 3U, 1U, 1U, 1U, 8U, 16U, 8U);
        vand(UbI16(ub, SX_AN + 1024U), UbI16(ub, Z0 + 256U), UbI16(ub, D0 + 2048U), 3U, 1U, 1U, 1U, 8U, 16U, 8U);
        vor(UbI16(ub, C2 + 768U), UbI16(ub, D0 + 1024U), UbI16(ub, D0 + 1024U), 3U, 1U, 1U, 1U, 64U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vsub(UbI16(ub, C2 + 512U), UbI16(ub, SX_OR), UbI16(ub, SX_AN), 3U, 1U, 1U, 1U, 64U, 8U, 8U);
        vsub(UbI16(ub, C2 + 1024U), UbI16(ub, SX_OR + 1024U), UbI16(ub, SX_AN + 1024U), 3U, 1U, 1U, 1U, 64U, 8U, 8U);
        pipe_barrier(PIPE_V);

        // Combine L1: C2 -> P15 (15 vecs)
        constexpr uint32_t P15 = 73728U, LH = 81920U, DD = 86016U, T0 = 131072U, T1 = 135168U;
        vor(UbI16(ub, T0), UbI16(ub, C2), UbI16(ub, C2 + 2048U), 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, T1), UbI16(ub, C2), UbI16(ub, C2 + 2048U), 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, P15), UbI16(ub, C2), UbI16(ub, C2), 4U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, P15 + 11U * 256U), UbI16(ub, C2 + 2048U + 768U), UbI16(ub, C2 + 2048U + 768U), 4U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vsub(UbI16(ub, LH), UbI16(ub, T0), UbI16(ub, T1), 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vor(UbI16(ub, T0), UbI16(ub, C2 + 4096U), UbI16(ub, LH), 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, T1), UbI16(ub, C2 + 4096U), UbI16(ub, LH), 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vsub(UbI16(ub, DD), UbI16(ub, T0), UbI16(ub, T1), 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vor(UbI16(ub, T0), UbI16(ub, C2 + 1024U), UbI16(ub, DD), 3U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, T1), UbI16(ub, C2 + 1024U), UbI16(ub, DD), 3U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, T0 + 1024U), UbI16(ub, C2 + 2048U), UbI16(ub, DD + 1024U), 3U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, T1 + 1024U), UbI16(ub, C2 + 2048U), UbI16(ub, DD + 1024U), 3U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, P15 + 7U * 256U), UbI16(ub, DD + 768U), UbI16(ub, DD + 768U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vsub(UbI16(ub, P15 + 4U * 256U), UbI16(ub, T0), UbI16(ub, T1), 3U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(UbI16(ub, P15 + 8U * 256U), UbI16(ub, T0 + 1024U), UbI16(ub, T1 + 1024U), 3U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        // Collapse P15 -> W[0..15]
        constexpr uint32_t W = 90112U, HI = 98304U;
        RawAndMask32_0RR<false>(UbI32(ub, W), UbI32(ub, P15), UbI32(ub, M_FFFF), 15U);
        vshr(UbU32(ub, HI), UbU32(ub, P15), 16U, 15U, 1U, 1U, 8U, 8U, false);
        pipe_barrier(PIPE_V);
        vor(UbI16(ub, T0), UbI16(ub, W + 256U), UbI16(ub, HI), 14U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, T1), UbI16(ub, W + 256U), UbI16(ub, HI), 14U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, W + 15U * 256U), UbI16(ub, HI + 14U * 256U), UbI16(ub, HI + 14U * 256U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vsub(UbI16(ub, W + 256U), UbI16(ub, T0), UbI16(ub, T1), 14U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        // Reduce128: W[0..7] & H = W + 2048U -> CA[0..7]
        constexpr uint32_t H = W + 2048U;
        constexpr uint32_t H1 = 106496U, H2 = 110592U, H7 = 114688U, TT = 118784U, TLO = 122880U, THI = 126976U;
        constexpr uint32_t OV = THI + 7U * 256U, OV1 = 140288U, OV2 = 140800U, OV7 = 141312U, OS0 = 141824U, OS1 = 142336U;
        vshl(UbU32(ub, H1), UbU32(ub, H), 1U, 8U, 1U, 1U, 8U, 8U);
        vshl(UbU32(ub, H2), UbU32(ub, H), 2U, 8U, 1U, 1U, 8U, 8U);
        vshl(UbU32(ub, H7), UbU32(ub, H), 7U, 8U, 1U, 1U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vor(UbI16(ub, T0), UbI16(ub, H), UbI16(ub, H1), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, T1), UbI16(ub, H), UbI16(ub, H1), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, T0 + 2048U), UbI16(ub, H2), UbI16(ub, H7), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, T1 + 2048U), UbI16(ub, H2), UbI16(ub, H7), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vsub(UbI16(ub, TT), UbI16(ub, T0), UbI16(ub, T1), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(UbI16(ub, H2), UbI16(ub, T0 + 2048U), UbI16(ub, T1 + 2048U), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vor(UbI16(ub, T0), UbI16(ub, TT), UbI16(ub, H2), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, T1), UbI16(ub, TT), UbI16(ub, H2), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vsub(UbI16(ub, TT), UbI16(ub, T0), UbI16(ub, T1), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        RawAndMask32_0RR<false>(UbI32(ub, TLO), UbI32(ub, TT), UbI32(ub, M_FFFF), 8U);
        vshr(UbU32(ub, THI), UbU32(ub, TT), 16U, 8U, 1U, 1U, 8U, 8U, false);
        pipe_barrier(PIPE_V);
        vor(UbI16(ub, T0), UbI16(ub, W), UbI16(ub, TLO), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, T1), UbI16(ub, W), UbI16(ub, TLO), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vshl(UbU32(ub, OV1), UbU32(ub, OV), 1U, 1U, 1U, 1U, 8U, 8U);
        vshl(UbU32(ub, OV2), UbU32(ub, OV), 2U, 1U, 1U, 1U, 8U, 8U);
        vshl(UbU32(ub, OV7), UbU32(ub, OV), 7U, 1U, 1U, 1U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vsub(UbI16(ub, CA), UbI16(ub, T0), UbI16(ub, T1), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, OS0), UbI16(ub, OV), UbI16(ub, OV1), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, OS1), UbI16(ub, OV), UbI16(ub, OV1), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, OS0 + 256U), UbI16(ub, OV2), UbI16(ub, OV7), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, OS1 + 256U), UbI16(ub, OV2), UbI16(ub, OV7), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vor(UbI16(ub, T0), UbI16(ub, CA + 256U), UbI16(ub, THI), 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, T1), UbI16(ub, CA + 256U), UbI16(ub, THI), 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(UbI16(ub, OV1), UbI16(ub, OS0), UbI16(ub, OS1), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(UbI16(ub, OV2), UbI16(ub, OS0 + 256U), UbI16(ub, OS1 + 256U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vsub(UbI16(ub, CA + 256U), UbI16(ub, T0), UbI16(ub, T1), 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, OS0), UbI16(ub, OV1), UbI16(ub, OV2), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, OS1), UbI16(ub, OV1), UbI16(ub, OV2), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vsub(UbI16(ub, OV1), UbI16(ub, OS0), UbI16(ub, OS1), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vor(UbI16(ub, T0), UbI16(ub, CA), UbI16(ub, OV1), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, T1), UbI16(ub, CA), UbI16(ub, OV1), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vsub(UbI16(ub, CA), UbI16(ub, T0), UbI16(ub, T1), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
    }

    RawVnchwconvB16Va(vaRC, vaCA, 4U, 8U, 1U);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    StoreBytesRaw(gmC + off * 16, ub + RC, cur * 16U);
}

__aicore__ inline void LoadRows16To32(__ubuf__ uint8_t* dst, __gm__ uint8_t* src, uint32_t rows)
{
#if defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1
    for (uint32_t r = 0U; r < rows; ++r) {
        LoadBytesRaw(dst + r * 32U, src + r * 16U, 16U);
    }
#else
    if ASCEND_IS_AIV {
        copy_gm_to_ubuf_align_b8(reinterpret_cast<__ubuf__ void*>(dst), reinterpret_cast<__gm__ void*>(src),
            0, static_cast<uint16_t>(rows), 16U, static_cast<uint8_t>(0U), static_cast<uint8_t>(0U),
            static_cast<uint32_t>(0U), static_cast<uint32_t>(0U));
    }
#endif
}

__aicore__ inline void RunK128MulHybridB8Tile(
    __gm__ uint8_t* gmA, __gm__ uint8_t* gmB, __gm__ uint8_t* gmC,
    uint32_t cur, __ubuf__ uint8_t* ub)
{
#if !(defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
    ub = reinterpret_cast<__ubuf__ uint8_t*>(0U);
#endif
    constexpr uint32_t RC = 0U, RA = 0U, RB = 512U, ZBUF = 1024U;
    constexpr uint32_t M_M3 = 4096U, M_M3_NO30 = 4608U;
    constexpr uint32_t CA = 8192U, CB = 8704U;
    constexpr uint32_t A0 = 9216U, A1 = 9728U, A2 = 10240U, A1S3 = 10752U, A2S3 = 11264U;
    constexpr uint32_t BB = 12288U, BB0 = 14336U, BB1 = 16384U, BB2 = 18432U;
    constexpr uint32_t P00 = 20480U, P10 = 22528U, P20 = 24576U, P01 = 26624U, P11 = 28672U;
    constexpr uint32_t P21S = 30720U, P02 = 32768U, P12S = 34816U, P22S = 36864U, P00M = 38912U;
    constexpr uint32_t TP0 = 40960U, TP1 = 43008U, TP2 = 45056U;
    constexpr uint32_t ZSTART = 49152U;
    constexpr uint32_t S0 = 49152U, S1 = 53248U, S2 = 57344U, S30 = 61440U;
    constexpr uint32_t S1S = 65536U, S2S = 66048U, P = 66560U, OUT = 67072U;
    static_assert(S30 + 4096U == ZSTART + 64U * 256U, "ZSTART size mismatch");
    static_assert(OUT + 512U <= UB_SAFE_LIMIT, "RunK128MulHybridB8Tile UB overflow");

    LoadRows16To32(ub + RA, gmA, cur);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    LoadRows16To32(ub + RB, gmB, cur);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

    SetFullMask16();
    RawDup16(UbI16(ub, ZBUF), 0, 1U);
    RawInitDualMask32(UbI32(ub, M_M3), 0x00009249);
    RawInitDualMask32(UbI32(ub, M_M3_NO30), 0x09249249);
    RawDup16(UbI16(ub, ZSTART), 0, 64U);
    RawBarV();

    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    TransposeSmallTile<TileAddressOrder::Raw, TileAddressOrder::ZeroExtended, CA, RA, ZBUF>(ub);
    if ASCEND_IS_AIV {
        vshr(UbU32(ub, A1), UbU32(ub, CA), 1U, 1U, 1U, 1U, 8U, 8U, false);
        vshr(UbU32(ub, A2), UbU32(ub, CA), 2U, 1U, 1U, 1U, 8U, 8U, false);
        vand(UbI16(ub, A0), UbI16(ub, CA), UbI16(ub, M_M3 + 256U), 1U, 1U, 1U, 1U, 8U, 8U, 0U);
    }
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    TransposeSmallTile<TileAddressOrder::Raw, TileAddressOrder::ZeroExtended, CB, RB, ZBUF>(ub);

    if ASCEND_IS_AIV {
        // Wave 1: finish A1/A2 mask + broadcast CB (8 limbs x 32B) -> BB (8 rows x 256B)
        vand(UbI16(ub, A1), UbI16(ub, A1), UbI16(ub, M_M3 + 256U), 1U, 1U, 1U, 1U, 8U, 8U, 0U);
        vand(UbI16(ub, A2), UbI16(ub, A2), UbI16(ub, M_M3 + 256U), 1U, 1U, 1U, 1U, 8U, 8U, 0U);
        vor(UbI16(ub, BB), UbI16(ub, CB), UbI16(ub, CB), 8U, 1U, 0U, 0U, 8U, 1U, 1U);
        pipe_barrier(PIPE_V);

        // Wave 2: BB slices + A1S3/A2S3
        vshr(UbU32(ub, BB1), UbU32(ub, BB), 1U, 8U, 1U, 1U, 8U, 8U, false);
        vshr(UbU32(ub, BB2), UbU32(ub, BB), 2U, 8U, 1U, 1U, 8U, 8U, false);
        RawAndMask0RREven<false>(UbI16(ub, BB0), UbI16(ub, BB), UbI16(ub, M_M3), 4U);
        vshl(UbU32(ub, A1S3), UbU32(ub, A1), 3U, 1U, 1U, 1U, 8U, 8U);
        vshl(UbU32(ub, A2S3), UbU32(ub, A2), 3U, 1U, 1U, 1U, 8U, 8U);
        pipe_barrier(PIPE_V);

        // Wave 3: mask BB1/BB2 + 3 vmuls (P00, P10, P20)
        RawAndMask0RREven<false>(UbI16(ub, BB1), UbI16(ub, BB1), UbI16(ub, M_M3), 4U);
        RawAndMask0RREven<false>(UbI16(ub, BB2), UbI16(ub, BB2), UbI16(ub, M_M3), 4U);
        vmul(UbI32(ub, P00), UbI32(ub, A0), UbI32(ub, BB0), 8U, 1U, 1U, 1U, 8U, 0U, 8U);
        vmul(UbI32(ub, P10), UbI32(ub, A1), UbI32(ub, BB0), 8U, 1U, 1U, 1U, 8U, 0U, 8U);
        vmul(UbI32(ub, P20), UbI32(ub, A2), UbI32(ub, BB0), 8U, 1U, 1U, 1U, 8U, 0U, 8U);
        pipe_barrier(PIPE_V);

        // Wave 4: remaining 6 vmuls + extract P00 bit 30 & mask P00/P10/P20
        vmul(UbI32(ub, P01), UbI32(ub, A0), UbI32(ub, BB1), 8U, 1U, 1U, 1U, 8U, 0U, 8U);
        vmul(UbI32(ub, P11), UbI32(ub, A1), UbI32(ub, BB1), 8U, 1U, 1U, 1U, 8U, 0U, 8U);
        vmul(UbI32(ub, P21S), UbI32(ub, A2S3), UbI32(ub, BB1), 8U, 1U, 1U, 1U, 8U, 0U, 8U);
        vmul(UbI32(ub, P02), UbI32(ub, A0), UbI32(ub, BB2), 8U, 1U, 1U, 1U, 8U, 0U, 8U);
        vmul(UbI32(ub, P12S), UbI32(ub, A1S3), UbI32(ub, BB2), 8U, 1U, 1U, 1U, 8U, 0U, 8U);
        vmul(UbI32(ub, P22S), UbI32(ub, A2S3), UbI32(ub, BB2), 8U, 1U, 1U, 1U, 8U, 0U, 8U);
        RawAndMask0RREven<false>(UbI16(ub, P00M), UbI16(ub, P00), UbI16(ub, M_M3_NO30), 4U);
        vshr(UbU32(ub, S30), UbU32(ub, P00), 30U, 8U, 1U, 1U, 17U, 8U, false);
        RawAndMask0RREven<false>(UbI16(ub, P10), UbI16(ub, P10), UbI16(ub, M_M3_NO30), 4U);
        RawAndMask0RREven<false>(UbI16(ub, P20), UbI16(ub, P20), UbI16(ub, M_M3_NO30), 4U);
        pipe_barrier(PIPE_V);

        // Wave 5: mask remaining 6 products + S30 8->4
        RawAndMask0RREven<false>(UbI16(ub, P01), UbI16(ub, P01), UbI16(ub, M_M3_NO30), 4U);
        RawAndMask0RREven<false>(UbI16(ub, P11), UbI16(ub, P11), UbI16(ub, M_M3_NO30), 4U);
        RawAndMask0RREven<false>(UbI16(ub, P21S), UbI16(ub, P21S), UbI16(ub, M_M3_NO30), 4U);
        RawAndMask0RREven<false>(UbI16(ub, P02), UbI16(ub, P02), UbI16(ub, M_M3_NO30), 4U);
        RawAndMask0RREven<false>(UbI16(ub, P12S), UbI16(ub, P12S), UbI16(ub, M_M3_NO30), 4U);
        RawAndMask0RREven<false>(UbI16(ub, P22S), UbI16(ub, P22S), UbI16(ub, M_M3_NO30), 4U);
        vadd(UbI32(ub, S30), UbI32(ub, S30), UbI32(ub, S30 + 2048U), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        // Wave 6: phase partial sums + S30 4->2
        vadd(UbI32(ub, TP0), UbI32(ub, P00M), UbI32(ub, P12S), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(UbI32(ub, TP1), UbI32(ub, P01), UbI32(ub, P10), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(UbI32(ub, TP2), UbI32(ub, P02), UbI32(ub, P11), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(UbI32(ub, S30), UbI32(ub, S30), UbI32(ub, S30 + 1024U), 4U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        // Wave 7: skew-write S0/S1/S2 + S30 2->1
        vadd(UbI32(ub, S0), UbI32(ub, TP0), UbI32(ub, P21S), 8U, 1U, 1U, 1U, 17U, 8U, 8U);
        vadd(UbI32(ub, S1), UbI32(ub, TP1), UbI32(ub, P22S), 8U, 1U, 1U, 1U, 17U, 8U, 8U);
        vadd(UbI32(ub, S2), UbI32(ub, TP2), UbI32(ub, P20), 8U, 1U, 1U, 1U, 17U, 8U, 8U);
        vadd(UbI32(ub, S30), UbI32(ub, S30), UbI32(ub, S30 + 512U), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        // Wave 8: vertical 8->4 + S30 << 31
        vadd(UbI32(ub, S0), UbI32(ub, S0), UbI32(ub, S0 + 2048U), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(UbI32(ub, S1), UbI32(ub, S1), UbI32(ub, S1 + 2048U), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(UbI32(ub, S2), UbI32(ub, S2), UbI32(ub, S2 + 2048U), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vshl(UbU32(ub, S30), UbU32(ub, S30), 31U, 2U, 1U, 1U, 8U, 8U);
        pipe_barrier(PIPE_V);

        // Wave 9: mask 4-row S0/S1/S2 + S30 >> 1
        RawAndMask0RREven<false>(UbI16(ub, S0), UbI16(ub, S0), UbI16(ub, M_M3_NO30), 4U);
        RawAndMask0RREven<false>(UbI16(ub, S1), UbI16(ub, S1), UbI16(ub, M_M3_NO30), 4U);
        RawAndMask0RREven<false>(UbI16(ub, S2), UbI16(ub, S2), UbI16(ub, M_M3_NO30), 4U);
        vshr(UbU32(ub, S30), UbU32(ub, S30), 1U, 2U, 1U, 1U, 8U, 8U, false);
        pipe_barrier(PIPE_V);

        // Wave 10: vertical 4->2
        vadd(UbI32(ub, S0), UbI32(ub, S0), UbI32(ub, S0 + 1024U), 4U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(UbI32(ub, S1), UbI32(ub, S1), UbI32(ub, S1 + 1024U), 4U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(UbI32(ub, S2), UbI32(ub, S2), UbI32(ub, S2 + 1024U), 4U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        // Wave 11: vertical 2->1
        vadd(UbI32(ub, S0), UbI32(ub, S0), UbI32(ub, S0 + 512U), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(UbI32(ub, S1), UbI32(ub, S1), UbI32(ub, S1 + 512U), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vadd(UbI32(ub, S2), UbI32(ub, S2), UbI32(ub, S2 + 512U), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        // Wave 12: final mask S0/S1/S2
        RawAndMask0RREven<false>(UbI16(ub, S0), UbI16(ub, S0), UbI16(ub, M_M3_NO30), 1U);
        RawAndMask0RREven<false>(UbI16(ub, S1), UbI16(ub, S1), UbI16(ub, M_M3_NO30), 1U);
        RawAndMask0RREven<false>(UbI16(ub, S2), UbI16(ub, S2), UbI16(ub, M_M3_NO30), 1U);
        pipe_barrier(PIPE_V);

        // Wave 13: S0 |= S30, S1S = S1 << 1, S2S = S2 << 2
        vor(UbI16(ub, S0), UbI16(ub, S0), UbI16(ub, S30), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vshl(UbU32(ub, S1S), UbU32(ub, S1), 1U, 2U, 1U, 1U, 8U, 8U);
        vshl(UbU32(ub, S2S), UbU32(ub, S2), 2U, 2U, 1U, 1U, 8U, 8U);
        pipe_barrier(PIPE_V);

        // Wave 14: P = S0 | S1S
        vor(UbI16(ub, P), UbI16(ub, S0), UbI16(ub, S1S), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        // Wave 15: P |= S2S
        vor(UbI16(ub, P), UbI16(ub, P), UbI16(ub, S2S), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
    }

    TransposeSmallTile<TileAddressOrder::Raw, TileAddressOrder::Raw, OUT, P>(ub);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);

    for (uint32_t r = 0U; r < cur; ++r) {
        const __ubuf__ uint64_t* const outR = UbU64(ub, OUT) + r * 8U;
        const uint64_t lo0 = outR[0];
        const uint64_t lo1 = outR[1];
        const uint64_t lo2 = outR[2];
        const uint64_t lo3 = outR[3];
        const uint64_t hi0 = outR[4];
        const uint64_t hi1 = outR[5];
        const uint64_t hi2 = outR[6];
        const uint64_t hi3 = outR[7];
        const uint64_t z0 = lo0 ^ (hi0 << 16U);
        const uint64_t z1 = lo1 ^ (hi1 << 16U) ^ (hi0 >> 48U);
        const uint64_t z2 = lo2 ^ (hi2 << 16U) ^ (hi1 >> 48U);
        const uint64_t z3 = lo3 ^ (hi3 << 16U) ^ (hi2 >> 48U);
        uint64_t r0 = 0ULL, r1 = 0ULL;
        Reduce128Scalar(z0, z1, z2, z3, r0, r1);
        __ubuf__ uint64_t* const rcR = UbU64(ub, RC) + r * 2U;
        rcR[0] = r0;
        rcR[1] = r1;
    }

    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    StoreBytesRaw(gmC, ub + RC, cur * 16U);
}

__aicore__ static __attribute__((noinline)) void RunK128MulShard8(GM_ADDR a, GM_ADDR b, GM_ADDR c, uint32_t lastRows)
{
    const uint32_t block = static_cast<uint32_t>(GetBlockIdx());
    const uint32_t cur = block + 1U == static_cast<uint32_t>(GetBlockNum()) ? lastRows : 8U;
    const uint32_t off = block * 8U * 16U;
    UbArena<UB_SAFE_LIMIT> arena;
    RunK128MulHybridB8Tile(reinterpret_cast<__gm__ uint8_t*>(a) + off,
        reinterpret_cast<__gm__ uint8_t*>(b) + off, reinterpret_cast<__gm__ uint8_t*>(c) + off,
        cur, arena.GetPtrScalar());
}

__aicore__ inline void RunK128MulNib64(GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR cAddr,
    const Gf2kMulSquareTilingData& td)
{
    if (td.rowsPerCore == 8 && td.coreNum == GetBlockNum()) {
        const uint32_t last = static_cast<uint32_t>(td.n - (td.coreNum - 1) * 8);
        RunK128MulShard8(aAddr, bAddr, cAddr, last);
        return;
    }
    const int64_t rowStart = GetBlockIdx() * td.rowsPerCore;
    if (rowStart >= td.n) {
        return;
    }
    const int64_t remain = td.n - rowStart;
    const int64_t coreRows = (remain < td.rowsPerCore) ? remain : td.rowsPerCore;

    __gm__ uint8_t* const gmA = reinterpret_cast<__gm__ uint8_t*>(aAddr) + rowStart * 16U;
    __gm__ uint8_t* const gmB = reinterpret_cast<__gm__ uint8_t*>(bAddr) + rowStart * 16U;
    __gm__ uint8_t* const gmC = reinterpret_cast<__gm__ uint8_t*>(cAddr) + rowStart * 16U;

    UbArena<UB_SAFE_LIMIT> arena;
    __ubuf__ uint8_t* ub = arena.GetPtr();
#if !(defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
    ub = reinterpret_cast<__ubuf__ uint8_t*>(0U);
#endif
    SetFullMask16();

    if (coreRows <= 8) {
        RunK128MulHybridB8Tile(gmA, gmB, gmC, static_cast<uint32_t>(coreRows), ub);
        return;
    }

    for (int64_t off = 0; off < coreRows; off += 64) {
        const uint32_t cur = static_cast<uint32_t>((coreRows - off < 64) ? (coreRows - off) : 64);
        RunK128MulK27B64Tile(gmA, gmB, gmC, off, cur, ub, off == 0);
        if (off + 64 < coreRows) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
            SetFlag<HardEvent::V_S>(EVENT_ID3);
            WaitFlag<HardEvent::V_S>(EVENT_ID3);
        }
    }
}

// ============================================================================
// Engine 4 & Shared Small-Tile Helpers: Leaf-Outer B=256 (schMode == 4 & 6 tail)
// ============================================================================
__aicore__ inline void InitSwarMasks256Dual(__ubuf__ int16_t* m)
{
    RawInitDualMask16(m + 0U * 256U, 0x00FFU);
    RawInitDualMask16(m + 1U * 256U, 0xFF00U);
    RawInitDualMask16(m + 2U * 256U, 0x0F0FU);
    RawInitDualMask16(m + 3U * 256U, 0xF0F0U);
    RawInitDualMask16(m + 4U * 256U, 0x3333U);
    RawInitDualMask16(m + 5U * 256U, 0xCCCCU);
    RawInitDualMask16(m + 6U * 256U, 0x5555U);
    RawInitDualMask16(m + 7U * 256U, 0xAAAAU);
}

template <bool IS_DUAL>
__aicore__ inline void Swar256Core(__ubuf__ uint16_t* dA, __ubuf__ uint16_t* sA,
    __ubuf__ uint16_t* dB, __ubuf__ uint16_t* sB, __ubuf__ int16_t* mDual,
    __ubuf__ uint16_t* pgA, __ubuf__ uint16_t* pgB,
    __ubuf__ uint16_t* t0, __ubuf__ uint16_t* t1, __ubuf__ uint16_t* t2, __ubuf__ uint16_t* t3)
{
    if ASCEND_IS_AIV {
        __ubuf__ int16_t* const sAI = reinterpret_cast<__ubuf__ int16_t*>(sA);
        __ubuf__ int16_t* const dAI = reinterpret_cast<__ubuf__ int16_t*>(dA);
        __ubuf__ int16_t* const pgAI = reinterpret_cast<__ubuf__ int16_t*>(pgA);
        __ubuf__ int16_t* const sBI = reinterpret_cast<__ubuf__ int16_t*>(sB);
        __ubuf__ int16_t* const dBI = reinterpret_cast<__ubuf__ int16_t*>(dB);
        __ubuf__ int16_t* const pgBI = reinterpret_cast<__ubuf__ int16_t*>(pgB);
        __ubuf__ int16_t* const t0I = reinterpret_cast<__ubuf__ int16_t*>(t0);
        __ubuf__ int16_t* const t1I = reinterpret_cast<__ubuf__ int16_t*>(t1);
        __ubuf__ int16_t* const t2I = reinterpret_cast<__ubuf__ int16_t*>(t2);
        __ubuf__ int16_t* const t3I = reinterpret_cast<__ubuf__ int16_t*>(t3);
        constexpr uint32_t BO = 1024U;
        constexpr uint8_t TV = IS_DUAL ? 16U : 8U;

        // Stage 1 (sh=8, yd=128, bs=1, rs=16, rp=8): 0% conflict
        __ubuf__ int16_t* ml = mDual + 0U * 256U;
        __ubuf__ int16_t* mh = mDual + 1U * 256U;
        vand(t0I, sAI, ml + 128U, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
        vshl(t1, sA + 128U, 8U, 8U, 1U, 1U, 8U, 16U);
        vshr(t2, sA, 8U, 8U, 1U, 1U, 8U, 16U, false);
        vand(t3I, sAI + 128U, mh, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
        if constexpr (IS_DUAL) {
            vand(t0I + BO, sBI, ml + 128U, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
            vshl(t1 + BO, sB + 128U, 8U, 8U, 1U, 1U, 8U, 16U);
            vshr(t2 + BO, sB, 8U, 8U, 1U, 1U, 8U, 16U, false);
            vand(t3I + BO, sBI + 128U, mh, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
        }
        pipe_barrier(PIPE_V);
        vor(pgAI, t0I, t1I, 8U, 1U, 1U, 1U, 16U, 8U, 8U);
        vor(pgAI + 128U, t2I, t3I, 8U, 1U, 1U, 1U, 16U, 8U, 8U);
        if constexpr (IS_DUAL) {
            vor(pgBI, t0I + BO, t1I + BO, 8U, 1U, 1U, 1U, 16U, 8U, 8U);
            vor(pgBI + 128U, t2I + BO, t3I + BO, 8U, 1U, 1U, 1U, 16U, 8U, 8U);
        }
        pipe_barrier(PIPE_V);

        // Stage 2 (sh=4, yd=64, bs=1, lo-64 mask): packed full-mask shifts, 0% conflict
        ml = mDual + 2U * 256U;
        mh = mDual + 3U * 256U;
        set_vector_mask(0ULL, ~0ULL);
        vand(t0I, pgAI, ml + 128U, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
        vand(t0I + 64U, pgAI + 128U, ml, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
        vand(t1I, pgAI + 64U, ml + 128U, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
        vand(t1I + 64U, pgAI + 192U, ml, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
        vand(t2I, pgAI, mh + 128U, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
        vand(t2I + 64U, pgAI + 128U, mh, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
        vand(t3I, pgAI + 64U, mh + 128U, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
        vand(t3I + 64U, pgAI + 192U, mh, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
        if constexpr (IS_DUAL) {
            vand(t0I + BO, pgBI, ml + 128U, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
            vand(t0I + BO + 64U, pgBI + 128U, ml, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
            vand(t1I + BO, pgBI + 64U, ml + 128U, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
            vand(t1I + BO + 64U, pgBI + 192U, ml, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
            vand(t2I + BO, pgBI, mh + 128U, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
            vand(t2I + BO + 64U, pgBI + 128U, mh, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
            vand(t3I + BO, pgBI + 64U, mh + 128U, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
            vand(t3I + BO + 64U, pgBI + 192U, mh, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
        }
        pipe_barrier(PIPE_V);
        RestoreFullMask16();
        vshl(t1, t1, 4U, TV, 1U, 1U, 8U, 8U);
        vshr(t2, t2, 4U, TV, 1U, 1U, 8U, 8U, false);
        pipe_barrier(PIPE_V);
        set_vector_mask(0ULL, ~0ULL);
        vor(dAI, t0I, t1I, 8U, 1U, 1U, 1U, 16U, 8U, 8U);
        vor(dAI + 128U, t0I + 64U, t1I + 64U, 8U, 1U, 1U, 1U, 16U, 8U, 8U);
        vor(dAI + 64U, t2I, t3I, 8U, 1U, 1U, 1U, 16U, 8U, 8U);
        vor(dAI + 192U, t2I + 64U, t3I + 64U, 8U, 1U, 1U, 1U, 16U, 8U, 8U);
        if constexpr (IS_DUAL) {
            vor(dBI, t0I + BO, t1I + BO, 8U, 1U, 1U, 1U, 16U, 8U, 8U);
            vor(dBI + 128U, t0I + BO + 64U, t1I + BO + 64U, 8U, 1U, 1U, 1U, 16U, 8U, 8U);
            vor(dBI + 64U, t2I + BO, t3I + BO, 8U, 1U, 1U, 1U, 16U, 8U, 8U);
            vor(dBI + 192U, t2I + BO + 64U, t3I + BO + 64U, 8U, 1U, 1U, 1U, 16U, 8U, 8U);
        }
        pipe_barrier(PIPE_V);

        // Stage 3 (sh=2, yd=32, bs=1, blk {0,1,4,5} mask): packed full-mask shifts, 0% conflict
        ml = mDual + 4U * 256U;
        mh = mDual + 5U * 256U;
        set_vector_mask(0x00000000FFFFFFFFULL, 0x00000000FFFFFFFFULL);
        vand(t0I, dAI, ml + 128U, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
        vand(t0I + 32U, dAI + 128U, ml, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
        vand(t1I, dAI + 32U, ml + 128U, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
        vand(t1I + 32U, dAI + 160U, ml, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
        vand(t2I, dAI, mh + 128U, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
        vand(t2I + 32U, dAI + 128U, mh, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
        vand(t3I, dAI + 32U, mh + 128U, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
        vand(t3I + 32U, dAI + 160U, mh, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
        if constexpr (IS_DUAL) {
            vand(t0I + BO, dBI, ml + 128U, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
            vand(t0I + BO + 32U, dBI + 128U, ml, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
            vand(t1I + BO, dBI + 32U, ml + 128U, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
            vand(t1I + BO + 32U, dBI + 160U, ml, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
            vand(t2I + BO, dBI, mh + 128U, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
            vand(t2I + BO + 32U, dBI + 128U, mh, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
            vand(t3I + BO, dBI + 32U, mh + 128U, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
            vand(t3I + BO + 32U, dBI + 160U, mh, 8U, 1U, 1U, 1U, 8U, 16U, 0U);
        }
        pipe_barrier(PIPE_V);
        RestoreFullMask16();
        vshl(t1, t1, 2U, TV, 1U, 1U, 8U, 8U);
        vshr(t2, t2, 2U, TV, 1U, 1U, 8U, 8U, false);
        pipe_barrier(PIPE_V);
        set_vector_mask(0x00000000FFFFFFFFULL, 0x00000000FFFFFFFFULL);
        vor(pgAI, t0I, t1I, 8U, 1U, 1U, 1U, 16U, 8U, 8U);
        vor(pgAI + 128U, t0I + 32U, t1I + 32U, 8U, 1U, 1U, 1U, 16U, 8U, 8U);
        vor(pgAI + 32U, t2I, t3I, 8U, 1U, 1U, 1U, 16U, 8U, 8U);
        vor(pgAI + 160U, t2I + 32U, t3I + 32U, 8U, 1U, 1U, 1U, 16U, 8U, 8U);
        if constexpr (IS_DUAL) {
            vor(pgBI, t0I + BO, t1I + BO, 8U, 1U, 1U, 1U, 16U, 8U, 8U);
            vor(pgBI + 128U, t0I + BO + 32U, t1I + BO + 32U, 8U, 1U, 1U, 1U, 16U, 8U, 8U);
            vor(pgBI + 32U, t2I + BO, t3I + BO, 8U, 1U, 1U, 1U, 16U, 8U, 8U);
            vor(pgBI + 160U, t2I + BO + 32U, t3I + BO + 32U, 8U, 1U, 1U, 1U, 16U, 8U, 8U);
        }
        pipe_barrier(PIPE_V);
        RestoreFullMask16();

        // Stage 4 (sh=1, yd=16, FULL MASK, bs=2 shifted): 0% intra-vec, 0% RR, 100% util
        ml = mDual + 6U * 256U;
        mh = mDual + 7U * 256U;
        vand(t0I, pgAI, ml + 16U, 8U, 1U, 2U, 2U, 8U, 16U, 0U);
        vand(t1I, pgAI + 16U, ml, 8U, 1U, 2U, 2U, 8U, 16U, 0U);
        vand(t2I, pgAI, mh + 16U, 8U, 1U, 2U, 2U, 8U, 16U, 0U);
        vand(t3I, pgAI + 16U, mh, 8U, 1U, 2U, 2U, 8U, 16U, 0U);
        if constexpr (IS_DUAL) {
            vand(t0I + BO, pgBI, ml + 16U, 8U, 1U, 2U, 2U, 8U, 16U, 0U);
            vand(t1I + BO, pgBI + 16U, ml, 8U, 1U, 2U, 2U, 8U, 16U, 0U);
            vand(t2I + BO, pgBI, mh + 16U, 8U, 1U, 2U, 2U, 8U, 16U, 0U);
            vand(t3I + BO, pgBI + 16U, mh, 8U, 1U, 2U, 2U, 8U, 16U, 0U);
        }
        pipe_barrier(PIPE_V);
        vshl(t1, t1, 1U, TV, 1U, 1U, 8U, 8U);
        vshr(t2, t2, 1U, TV, 1U, 1U, 8U, 8U, false);
        pipe_barrier(PIPE_V);
        vor(dAI, t0I, t1I, 8U, 2U, 1U, 1U, 16U, 8U, 8U);
        vor(dAI + 16U, t2I, t3I, 8U, 2U, 1U, 1U, 16U, 8U, 8U);
        if constexpr (IS_DUAL) {
            vor(dBI, t0I + BO, t1I + BO, 8U, 2U, 1U, 1U, 16U, 8U, 8U);
            vor(dBI + 16U, t2I + BO, t3I + BO, 8U, 2U, 1U, 1U, 16U, 8U, 8U);
        }
        pipe_barrier(PIPE_V);
    }
}

__aicore__ inline void SwarBitTranspose256P3(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* src,
    __ubuf__ int16_t* mDual, __ubuf__ uint16_t* pg,
    __ubuf__ uint16_t* t0, __ubuf__ uint16_t* t1, __ubuf__ uint16_t* t2, __ubuf__ uint16_t* t3)
{
    Swar256Core<false>(dst, src, dst, src, mDual, pg, pg, t0, t1, t2, t3);
}

__aicore__ inline void Swar256_AB(__ubuf__ uint16_t* dA, __ubuf__ uint16_t* sA,
    __ubuf__ uint16_t* dB, __ubuf__ uint16_t* sB, __ubuf__ int16_t* mDual,
    __ubuf__ uint16_t* pgA, __ubuf__ uint16_t* pgB,
    __ubuf__ uint16_t* t0, __ubuf__ uint16_t* t1, __ubuf__ uint16_t* t2, __ubuf__ uint16_t* t3)
{
    Swar256Core<true>(dA, sA, dB, sB, mDual, pgA, pgB, t0, t1, t2, t3);
}

template <uint32_t RAW, uint32_t COL, bool INVERSE>
__aicore__ inline void TransposeFixedB256(__ubuf__ uint8_t* ub)
{
    if ASCEND_IS_AIV {
        uint64_t raw0[8], raw1[8], col0[8], col1[8];
#pragma unroll
        for (uint32_t j=0; j<8U; ++j) {
            raw0[j]=reinterpret_cast<uint64_t>(ub+RAW+j*32U); raw1[j]=raw0[j]+256U;
            col0[j]=reinterpret_cast<uint64_t>(ub+COL+j*512U); col1[j]=col0[j]+256U;
        }
        if constexpr (INVERSE) {
            set_va_reg_sb(VA0, raw0); set_va_reg_sb(VA1, raw1);
            set_va_reg_sb(VA2, col0); set_va_reg_sb(VA3, col1);
            scatter_vnchwconv_b16(VA0,VA2,8U,16U,1U);
        } else {
            set_va_reg_sb(VA0, col0); set_va_reg_sb(VA1, col1);
            set_va_reg_sb(VA2, raw0); set_va_reg_sb(VA3, raw1);
            scatter_vnchwconv_b16(VA0,VA2,8U,1U,16U);
        }
    }
}

template <bool SINGLE_ZERO_OFF>
__aicore__ inline void RunK128MulB256OneShotTileBody(
    __gm__ uint8_t* gmA, __gm__ uint8_t* gmB, __gm__ uint8_t* gmC,
    int64_t offArg, uint32_t cur, __ubuf__ uint8_t* ub, bool waitPrevMte3 = false)
{
#if !(defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
    ub = reinterpret_cast<__ubuf__ uint8_t*>(0);
#endif
    const int64_t byteOff = SINGLE_ZERO_OFF ? 0 : (offArg * 16);
    constexpr uint32_t RC = 0U, RA = 32768U, RB = 36864U;
    constexpr uint32_t CA = 65536U, CB = 69632U, PGA = 73728U, PGB = 77824U, PA = 81920U, PB = 86016U;
    constexpr uint32_t T0 = 131072U, T1 = 135424U, T2 = 139776U, T3 = 144128U, MK = 180224U, VA = 129024U;
    __ubuf__ uint64_t* const vaRA = UbU64(ub, VA);
    __ubuf__ uint64_t* const vaRB = vaRA + 4U;
    __ubuf__ uint64_t* const vaCA = vaRA + 8U;
    __ubuf__ uint64_t* const vaCB = vaRA + 12U;
    __ubuf__ uint64_t* const vaRC = vaRA + 16U;

    LoadBytesRaw(ub + RA, gmA + byteOff, cur * 16U);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    LoadBytesRaw(ub + RB, gmB + byteOff, cur * 16U);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

    if constexpr (SINGLE_ZERO_OFF) {
        SetFullMask16();
        InitSwarMasks256Dual(UbI16(ub, MK));
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        TransposeFixedB256<RA,CA,false>(ub);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        TransposeFixedB256<RB,CB,false>(ub);
        RawBarV();
    } else {
        BuildRawVaTable(vaRA, UbU16(ub, RA));
        BuildColVaTable(vaCA, UbU16(ub, CA), 256U, 128U);
        BuildRawVaTable(vaRB, UbU16(ub, RB));
        BuildColVaTable(vaCB, UbU16(ub, CB), 256U, 128U);
        SetFlag<HardEvent::S_V>(EVENT_ID2);
        SetFullMask16();
        InitSwarMasks256Dual(UbI16(ub, MK));
        WaitFlag<HardEvent::S_V>(EVENT_ID2);
    
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if ASCEND_IS_AIV {
            vld_va_reg(VA0, vaCA, L128);
            vld_va_reg(VA1, vaCA, H128);
            vld_va_reg(VA2, vaRA, L128);
            vld_va_reg(VA3, vaRA, H128);
            scatter_vnchwconv_b16(VA0, VA2, 8U, 1U, 16U);
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        RawVnchwconvB16Va(vaCB, vaRB, 8U, 1U, 16U);
    }
    Swar256_AB(UbU16(ub, PA), UbU16(ub, CA), UbU16(ub, PB), UbU16(ub, CB), UbI16(ub, MK),
        UbU16(ub, PGA), UbU16(ub, PGB), UbU16(ub, T0), UbU16(ub, T1), UbU16(ub, T2), UbU16(ub, T3));

    constexpr uint32_t T0A = 131072U, T1A = 140544U, T0B = 150016U, T1B = 159488U, SA1 = 90112U, SB1 = 92160U;
    if ASCEND_IS_AIV {
        // L1: 128 -> 3x64
        vor(UbI16(ub, T0A), UbI16(ub, PA), UbI16(ub, PA + 2048U), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, T1A), UbI16(ub, PA), UbI16(ub, PA + 2048U), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, T0B), UbI16(ub, PB), UbI16(ub, PB + 2048U), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, T1B), UbI16(ub, PB), UbI16(ub, PB + 2048U), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vsub(UbI16(ub, SA1), UbI16(ub, T0A), UbI16(ub, T1A), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(UbI16(ub, SB1), UbI16(ub, T0B), UbI16(ub, T1B), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
    }
    if (waitPrevMte3) {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    }
    if ASCEND_IS_AIV {
        // L2: 3x64 -> 9x32 (staggered 1280B leaf stride: lo@+0, pad 256, hi@+768 -> 0% RR in L3 Expand)
        constexpr uint32_t A2 = 0U, B2 = 11776U, S5 = 1280U;
        constexpr uint32_t gA[3] = {PA, PA + 2048U, SA1};
        constexpr uint32_t gB[3] = {PB, PB + 2048U, SB1};
#pragma unroll
        for (uint32_t g = 0U; g < 3U; ++g) {
            vor(UbI16(ub, A2 + g * S5), UbI16(ub, gA[g]), UbI16(ub, gA[g]), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, A2 + g * S5 + 768U), UbI16(ub, gA[g] + 512U), UbI16(ub, gA[g] + 512U), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, A2 + (3U + g) * S5), UbI16(ub, gA[g] + 1024U), UbI16(ub, gA[g] + 1024U), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, A2 + (3U + g) * S5 + 768U), UbI16(ub, gA[g] + 1536U), UbI16(ub, gA[g] + 1536U), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, T0A + g * 1024U), UbI16(ub, gA[g]), UbI16(ub, gA[g] + 1024U), 4U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, T1A + g * 1024U), UbI16(ub, gA[g]), UbI16(ub, gA[g] + 1024U), 4U, 1U, 1U, 1U, 8U, 8U, 8U);

            vor(UbI16(ub, B2 + g * S5), UbI16(ub, gB[g]), UbI16(ub, gB[g]), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, B2 + g * S5 + 768U), UbI16(ub, gB[g] + 512U), UbI16(ub, gB[g] + 512U), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, B2 + (3U + g) * S5), UbI16(ub, gB[g] + 1024U), UbI16(ub, gB[g] + 1024U), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, B2 + (3U + g) * S5 + 768U), UbI16(ub, gB[g] + 1536U), UbI16(ub, gB[g] + 1536U), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, T0B + g * 1024U), UbI16(ub, gB[g]), UbI16(ub, gB[g] + 1024U), 4U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, T1B + g * 1024U), UbI16(ub, gB[g]), UbI16(ub, gB[g] + 1024U), 4U, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        pipe_barrier(PIPE_V);
#pragma unroll
        for (uint32_t g = 0U; g < 3U; ++g) {
            vsub(UbI16(ub, A2 + (6U + g) * S5), UbI16(ub, T0A + g * 1024U), UbI16(ub, T1A + g * 1024U), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, A2 + (6U + g) * S5 + 768U), UbI16(ub, T0A + g * 1024U + 512U), UbI16(ub, T1A + g * 1024U + 512U), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, B2 + (6U + g) * S5), UbI16(ub, T0B + g * 1024U), UbI16(ub, T1B + g * 1024U), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, B2 + (6U + g) * S5 + 768U), UbI16(ub, T0B + g * 1024U + 512U), UbI16(ub, T1B + g * 1024U + 512U), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        pipe_barrier(PIPE_V);

        // L3: 9x32 -> 27x16 (0%-RR reads from staggered A2/B2)
        constexpr uint32_t A3 = 65536U, B3 = 79872U;
#pragma unroll
        for (uint32_t v = 0U; v < 2U; ++v) {
            vor(UbI16(ub, A3 + v * 256U), UbI16(ub, A2 + v * 256U), UbI16(ub, A2 + v * 256U), 9U, 1U, 1U, 1U, 16U, 40U, 40U);
            vor(UbI16(ub, A3 + 4608U + v * 256U), UbI16(ub, A2 + 768U + v * 256U), UbI16(ub, A2 + 768U + v * 256U), 9U, 1U, 1U, 1U, 16U, 40U, 40U);
            vor(UbI16(ub, T0A + v * 256U), UbI16(ub, A2 + v * 256U), UbI16(ub, A2 + 768U + v * 256U), 9U, 1U, 1U, 1U, 16U, 40U, 40U);
            vand(UbI16(ub, T1A + v * 256U), UbI16(ub, A2 + v * 256U), UbI16(ub, A2 + 768U + v * 256U), 9U, 1U, 1U, 1U, 16U, 40U, 40U);
            vor(UbI16(ub, B3 + v * 256U), UbI16(ub, B2 + v * 256U), UbI16(ub, B2 + v * 256U), 9U, 1U, 1U, 1U, 16U, 40U, 40U);
            vor(UbI16(ub, B3 + 4608U + v * 256U), UbI16(ub, B2 + 768U + v * 256U), UbI16(ub, B2 + 768U + v * 256U), 9U, 1U, 1U, 1U, 16U, 40U, 40U);
            vor(UbI16(ub, T0B + v * 256U), UbI16(ub, B2 + v * 256U), UbI16(ub, B2 + 768U + v * 256U), 9U, 1U, 1U, 1U, 16U, 40U, 40U);
            vand(UbI16(ub, T1B + v * 256U), UbI16(ub, B2 + v * 256U), UbI16(ub, B2 + 768U + v * 256U), 9U, 1U, 1U, 1U, 16U, 40U, 40U);
        }
        pipe_barrier(PIPE_V);
        vsub(UbI16(ub, A3 + 9216U), UbI16(ub, T0A), UbI16(ub, T1A), 18U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(UbI16(ub, B3 + 9216U), UbI16(ub, T0B), UbI16(ub, T1B), 18U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        // L4: 27x16 -> 81x8 (coprime S9=288B stride -> 0% bank conflicts)
        constexpr uint32_t A4 = 0U, B4 = 23552U, S9 = 288U;
        vor(UbI16(ub, A4), UbI16(ub, A3), UbI16(ub, A3), 27U, 1U, 1U, 1U, 9U, 16U, 16U);
        vor(UbI16(ub, A4 + 27U * S9), UbI16(ub, A3 + 256U), UbI16(ub, A3 + 256U), 27U, 1U, 1U, 1U, 9U, 16U, 16U);
        vor(UbI16(ub, T0A), UbI16(ub, A3), UbI16(ub, A3 + 256U), 27U, 1U, 1U, 1U, 8U, 16U, 16U);
        vand(UbI16(ub, T1A), UbI16(ub, A3), UbI16(ub, A3 + 256U), 27U, 1U, 1U, 1U, 8U, 16U, 16U);
        vor(UbI16(ub, B4), UbI16(ub, B3), UbI16(ub, B3), 27U, 1U, 1U, 1U, 9U, 16U, 16U);
        vor(UbI16(ub, B4 + 27U * S9), UbI16(ub, B3 + 256U), UbI16(ub, B3 + 256U), 27U, 1U, 1U, 1U, 9U, 16U, 16U);
        vor(UbI16(ub, T0B), UbI16(ub, B3), UbI16(ub, B3 + 256U), 27U, 1U, 1U, 1U, 8U, 16U, 16U);
        vand(UbI16(ub, T1B), UbI16(ub, B3), UbI16(ub, B3 + 256U), 27U, 1U, 1U, 1U, 8U, 16U, 16U);
        pipe_barrier(PIPE_V);
        vsub(UbI16(ub, A4 + 54U * S9), UbI16(ub, T0A), UbI16(ub, T1A), 27U, 1U, 1U, 1U, 9U, 8U, 8U);
        vsub(UbI16(ub, B4 + 54U * S9), UbI16(ub, T0B), UbI16(ub, T1B), 27U, 1U, 1U, 1U, 9U, 8U, 8U);
        pipe_barrier(PIPE_V);

        // L5 Expand: 3-BAR zero-copy 0%-RR (rVecs=33, aVecs=34 -> 3x11v groups @ +0, +2816, +5632; ends 129024U)
        constexpr uint32_t BSB = 59136U, ASB = 94208U, PS = 34U * 256U, GSTR = 11U * 256U;
#pragma unroll
        for (uint32_t p = 0U; p < 4U; ++p) {
            vor(UbI16(ub, ASB + p * PS), UbI16(ub, A4 + p * 32U), UbI16(ub, A4 + p * 32U), 11U, 1U, 9U, 9U, 8U, 72U, 72U);
            vor(UbI16(ub, ASB + p * PS + GSTR), UbI16(ub, A4 + (p + 4U) * 32U), UbI16(ub, A4 + (p + 4U) * 32U), 11U, 1U, 9U, 9U, 8U, 72U, 72U);
            vor(UbI16(ub, BSB + p * PS), UbI16(ub, B4 + p * 32U), UbI16(ub, B4 + p * 32U), 11U, 1U, 9U, 9U, 8U, 72U, 72U);
            vor(UbI16(ub, BSB + p * PS + GSTR), UbI16(ub, B4 + (p + 4U) * 32U), UbI16(ub, B4 + (p + 4U) * 32U), 11U, 1U, 9U, 9U, 8U, 72U, 72U);
        }
        pipe_barrier(PIPE_V);
#pragma unroll
        for (uint32_t p = 0U; p < 4U; ++p) {
            vor(UbI16(ub, 0U + p * GSTR), UbI16(ub, ASB + p * PS), UbI16(ub, ASB + p * PS + GSTR), 11U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, 11520U + p * GSTR), UbI16(ub, ASB + p * PS), UbI16(ub, ASB + p * PS + GSTR), 11U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, 23040U + p * GSTR), UbI16(ub, BSB + p * PS), UbI16(ub, BSB + p * PS + GSTR), 11U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, 34560U + p * GSTR), UbI16(ub, BSB + p * PS), UbI16(ub, BSB + p * PS + GSTR), 11U, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        pipe_barrier(PIPE_V);
#pragma unroll
        for (uint32_t p = 0U; p < 4U; ++p) {
            vsub(UbI16(ub, ASB + p * PS + 2U * GSTR), UbI16(ub, 0U + p * GSTR), UbI16(ub, 11520U + p * GSTR), 11U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, BSB + p * PS + 2U * GSTR), UbI16(ub, 23040U + p * GSTR), UbI16(ub, 34560U + p * GSTR), 11U, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        pipe_barrier(PIPE_V);

        // Sb4: 7-scratch 0%-RR across 33 vecs (ends at 129280 + 7*8448 = 188416; VA=129024 untouched)
        Sb4Fast7Scr0RR(ub, 0U, ASB, BSB, 129280U, 33U, 34U);

        // L5 Combine: 0%-RR aligned groups (VA=129024 untouched; CTOR/CTAN in P2 >= 131072U)
        constexpr uint32_t CSB = 0U, CR = 33U * 256U, CL4 = 65536U, C4S = 11U * 256U;
        constexpr uint32_t CTT0 = 107776U, CTOR = 131072U, CTAN = 159488U;
#pragma unroll
        for (uint32_t p = 0U; p < 4U; ++p) {
            vor(UbI16(ub, CL4 + p * C4S), UbI16(ub, CSB + p * CR), UbI16(ub, CSB + p * CR), 11U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, CL4 + (11U + p) * C4S), UbI16(ub, CSB + (3U + p) * CR + GSTR), UbI16(ub, CSB + (3U + p) * CR + GSTR), 11U, 1U, 1U, 1U, 8U, 8U, 8U);
        }
#pragma unroll
        for (uint32_t p = 0U; p < 3U; ++p) {
            vor(UbI16(ub, CTOR + p * C4S), UbI16(ub, CSB + (4U + p) * CR), UbI16(ub, CSB + p * CR + GSTR), 11U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, CTAN + p * C4S), UbI16(ub, CSB + (4U + p) * CR), UbI16(ub, CSB + p * CR + GSTR), 11U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, CTOR + (3U + p) * C4S), UbI16(ub, CSB + p * CR), UbI16(ub, CSB + p * CR + 2U * GSTR), 11U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, CTAN + (3U + p) * C4S), UbI16(ub, CSB + p * CR), UbI16(ub, CSB + p * CR + 2U * GSTR), 11U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, CTOR + (6U + p) * C4S), UbI16(ub, CSB + (4U + p) * CR + GSTR), UbI16(ub, CSB + (4U + p) * CR + 2U * GSTR), 11U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, CTAN + (6U + p) * C4S), UbI16(ub, CSB + (4U + p) * CR + GSTR), UbI16(ub, CSB + (4U + p) * CR + 2U * GSTR), 11U, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        vor(UbI16(ub, CTOR + 9U * C4S), UbI16(ub, CSB + 3U * CR), UbI16(ub, CSB + 3U * CR + GSTR), 11U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, CTAN + 9U * C4S), UbI16(ub, CSB + 3U * CR), UbI16(ub, CSB + 3U * CR + GSTR), 11U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vsub(UbI16(ub, CTT0), UbI16(ub, CTOR), UbI16(ub, CTAN), 33U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(UbI16(ub, CL4 + 4U * C4S), UbI16(ub, CTOR + 3U * C4S), UbI16(ub, CTAN + 3U * C4S), 33U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(UbI16(ub, CL4 + 8U * C4S), UbI16(ub, CTOR + 6U * C4S), UbI16(ub, CTAN + 6U * C4S), 33U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(UbI16(ub, CL4 + 7U * C4S), UbI16(ub, CTOR + 9U * C4S), UbI16(ub, CTAN + 9U * C4S), 11U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vor(UbI16(ub, CTOR), UbI16(ub, CTT0), UbI16(ub, CL4 + 4U * C4S), 33U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, CTAN), UbI16(ub, CTT0), UbI16(ub, CL4 + 4U * C4S), 33U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, CTOR + 3U * C4S), UbI16(ub, CTT0), UbI16(ub, CL4 + 8U * C4S), 33U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, CTAN + 3U * C4S), UbI16(ub, CTT0), UbI16(ub, CL4 + 8U * C4S), 33U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, CTOR + 6U * C4S), UbI16(ub, CL4 + 7U * C4S), UbI16(ub, CSB + 3U * CR + 2U * GSTR), 11U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, CTAN + 6U * C4S), UbI16(ub, CL4 + 7U * C4S), UbI16(ub, CSB + 3U * CR + 2U * GSTR), 11U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vsub(UbI16(ub, CL4 + 4U * C4S), UbI16(ub, CTOR), UbI16(ub, CTAN), 33U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(UbI16(ub, CL4 + 8U * C4S), UbI16(ub, CTOR + 3U * C4S), UbI16(ub, CTAN + 3U * C4S), 33U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(UbI16(ub, CL4 + 7U * C4S), UbI16(ub, CTOR + 6U * C4S), UbI16(ub, CTAN + 6U * C4S), 11U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        // Scatter CL4 -> 3 bank-orthogonal 27-leaf L4 groups in P0 (coprime S17=544B stride)
        constexpr uint32_t S17 = 544U;
        constexpr uint32_t M04 = 0U, M24 = 17920U, M14 = 35584U; // 0, 0, 256 mod 512 -> 0%-RR in L4->L3
        static_assert(M14 + 32U * S17 <= 65536U, "L4 M14 overflow");
        vector_dup(UbI16(ub, M04 + 15U * 32U), static_cast<int16_t>(0), 4U, 17U, 1U, 136U, 0U);
        vector_dup(UbI16(ub, M24 + 15U * 32U), static_cast<int16_t>(0), 4U, 17U, 1U, 136U, 0U);
        vector_dup(UbI16(ub, M14 + 15U * 32U), static_cast<int16_t>(0), 4U, 17U, 1U, 136U, 0U);
#pragma unroll
        for (uint32_t p = 0U; p < 15U; ++p) {
            vor(UbI16(ub, M04 + p * 32U), UbI16(ub, CL4 + p * C4S), UbI16(ub, CL4 + p * C4S), 4U, 17U, 1U, 1U, 136U, 8U, 8U);
            vor(UbI16(ub, M24 + p * 32U), UbI16(ub, CL4 + p * C4S + 27U * 32U), UbI16(ub, CL4 + p * C4S + 27U * 32U), 4U, 17U, 1U, 1U, 136U, 8U, 8U);
            vor(UbI16(ub, M14 + p * 32U), UbI16(ub, CL4 + p * C4S + 54U * 32U), UbI16(ub, CL4 + p * C4S + 54U * 32U), 4U, 17U, 1U, 1U, 136U, 8U, 8U);
        }
        pipe_barrier(PIPE_V);

        // L4 -> L3 (L4 @ P0, staggered L3S=1280U @ P1, WOR/WAN @ P2 >= 131072U -> 0%-RR & VA=129024 untouched)
        constexpr uint32_t L3 = 65536U, L3S = 1280U, L4T = 0U;
        constexpr uint32_t WOR = 131072U, WAN = 158976U;
        vor(UbI16(ub, L3), UbI16(ub, M04), UbI16(ub, M04), 27U, 1U, 1U, 1U, 40U, 17U, 17U);
        vor(UbI16(ub, L3 + 1024U), UbI16(ub, M24 + 256U), UbI16(ub, M24 + 256U), 27U, 1U, 1U, 1U, 40U, 17U, 17U);
        vor(UbI16(ub, WOR), UbI16(ub, M04 + 256U), UbI16(ub, M24), 27U, 1U, 1U, 1U, 8U, 17U, 17U);
        vand(UbI16(ub, WAN), UbI16(ub, M04 + 256U), UbI16(ub, M24), 27U, 1U, 1U, 1U, 8U, 17U, 17U);
        vor(UbI16(ub, WOR + 27U * 256U), UbI16(ub, M04), UbI16(ub, M14), 27U, 1U, 1U, 1U, 8U, 17U, 17U);
        vand(UbI16(ub, WAN + 27U * 256U), UbI16(ub, M04), UbI16(ub, M14), 27U, 1U, 1U, 1U, 8U, 17U, 17U);
        vor(UbI16(ub, WOR + 54U * 256U), UbI16(ub, M24 + 256U), UbI16(ub, M14 + 256U), 27U, 1U, 1U, 1U, 8U, 17U, 17U);
        vand(UbI16(ub, WAN + 54U * 256U), UbI16(ub, M24 + 256U), UbI16(ub, M14 + 256U), 27U, 1U, 1U, 1U, 8U, 17U, 17U);
        pipe_barrier(PIPE_V);
        vsub(UbI16(ub, L4T), UbI16(ub, WOR), UbI16(ub, WAN), 27U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(UbI16(ub, L3 + 256U), UbI16(ub, WOR + 27U * 256U), UbI16(ub, WAN + 27U * 256U), 27U, 1U, 1U, 1U, 40U, 8U, 8U);
        vsub(UbI16(ub, L3 + 768U), UbI16(ub, WOR + 54U * 256U), UbI16(ub, WAN + 54U * 256U), 27U, 1U, 1U, 1U, 40U, 8U, 8U);
        pipe_barrier(PIPE_V);
        vor(UbI16(ub, WOR), UbI16(ub, L4T), UbI16(ub, L3 + 256U), 27U, 1U, 1U, 1U, 8U, 8U, 40U);
        vand(UbI16(ub, WAN), UbI16(ub, L4T), UbI16(ub, L3 + 256U), 27U, 1U, 1U, 1U, 8U, 8U, 40U);
        vor(UbI16(ub, WOR + 27U * 256U), UbI16(ub, L4T), UbI16(ub, L3 + 768U), 27U, 1U, 1U, 1U, 8U, 8U, 40U);
        vand(UbI16(ub, WAN + 27U * 256U), UbI16(ub, L4T), UbI16(ub, L3 + 768U), 27U, 1U, 1U, 1U, 8U, 8U, 40U);
        pipe_barrier(PIPE_V);
        vsub(UbI16(ub, L3 + 256U), UbI16(ub, WOR), UbI16(ub, WAN), 27U, 1U, 1U, 1U, 40U, 8U, 8U);
        vsub(UbI16(ub, L3 + 768U), UbI16(ub, WOR + 27U * 256U), UbI16(ub, WAN + 27U * 256U), 27U, 1U, 1U, 1U, 40U, 8U, 8U);
        pipe_barrier(PIPE_V);

        // L3 -> L2 (0%-RR temp L3T = 100608U)
        constexpr uint32_t L2 = 0U, L3T = 100608U;
        constexpr uint32_t M03 = L3, M23 = L3 + 9U * L3S, M13 = L3 + 18U * L3S;
        constexpr uint32_t lo3[2] = {0U, 256U};
        constexpr uint32_t hi3[2] = {768U, 1024U};
        static_assert(L3 + 27U * L3S <= L3T && L3T + 18U * 256U <= VA, "L3/L3T overflow");
#pragma unroll
        for (uint32_t v = 0U; v < 2U; ++v) {
            vor(UbI16(ub, L2 + v * 256U), UbI16(ub, M03 + lo3[v]), UbI16(ub, M03 + lo3[v]), 9U, 1U, 1U, 1U, 64U, 40U, 40U);
            vor(UbI16(ub, L2 + (6U + v) * 256U), UbI16(ub, M23 + hi3[v]), UbI16(ub, M23 + hi3[v]), 9U, 1U, 1U, 1U, 64U, 40U, 40U);
            vor(UbI16(ub, WOR + v * 256U), UbI16(ub, M03 + hi3[v]), UbI16(ub, M23 + lo3[v]), 9U, 1U, 1U, 1U, 16U, 40U, 40U);
            vand(UbI16(ub, WAN + v * 256U), UbI16(ub, M03 + hi3[v]), UbI16(ub, M23 + lo3[v]), 9U, 1U, 1U, 1U, 16U, 40U, 40U);
            vor(UbI16(ub, WOR + 18U * 256U + v * 256U), UbI16(ub, M03 + lo3[v]), UbI16(ub, M13 + lo3[v]), 9U, 1U, 1U, 1U, 16U, 40U, 40U);
            vand(UbI16(ub, WAN + 18U * 256U + v * 256U), UbI16(ub, M03 + lo3[v]), UbI16(ub, M13 + lo3[v]), 9U, 1U, 1U, 1U, 16U, 40U, 40U);
            vor(UbI16(ub, WOR + 36U * 256U + v * 256U), UbI16(ub, M23 + hi3[v]), UbI16(ub, M13 + hi3[v]), 9U, 1U, 1U, 1U, 16U, 40U, 40U);
            vand(UbI16(ub, WAN + 36U * 256U + v * 256U), UbI16(ub, M23 + hi3[v]), UbI16(ub, M13 + hi3[v]), 9U, 1U, 1U, 1U, 16U, 40U, 40U);
        }
        pipe_barrier(PIPE_V);
        vsub(UbI16(ub, L3T), UbI16(ub, WOR), UbI16(ub, WAN), 18U, 1U, 1U, 1U, 8U, 8U, 8U);
#pragma unroll
        for (uint32_t v = 0U; v < 2U; ++v) {
            vsub(UbI16(ub, L2 + (2U + v) * 256U), UbI16(ub, WOR + 18U * 256U + v * 256U), UbI16(ub, WAN + 18U * 256U + v * 256U), 9U, 1U, 1U, 1U, 64U, 16U, 16U);
            vsub(UbI16(ub, L2 + (4U + v) * 256U), UbI16(ub, WOR + 36U * 256U + v * 256U), UbI16(ub, WAN + 36U * 256U + v * 256U), 9U, 1U, 1U, 1U, 64U, 16U, 16U);
        }
        pipe_barrier(PIPE_V);
#pragma unroll
        for (uint32_t v = 0U; v < 2U; ++v) {
            vor(UbI16(ub, WOR + v * 256U), UbI16(ub, L3T + v * 256U), UbI16(ub, L2 + (2U + v) * 256U), 9U, 1U, 1U, 1U, 16U, 16U, 64U);
            vand(UbI16(ub, WAN + v * 256U), UbI16(ub, L3T + v * 256U), UbI16(ub, L2 + (2U + v) * 256U), 9U, 1U, 1U, 1U, 16U, 16U, 64U);
            vor(UbI16(ub, WOR + 18U * 256U + v * 256U), UbI16(ub, L3T + v * 256U), UbI16(ub, L2 + (4U + v) * 256U), 9U, 1U, 1U, 1U, 16U, 16U, 64U);
            vand(UbI16(ub, WAN + 18U * 256U + v * 256U), UbI16(ub, L3T + v * 256U), UbI16(ub, L2 + (4U + v) * 256U), 9U, 1U, 1U, 1U, 16U, 16U, 64U);
        }
        pipe_barrier(PIPE_V);
#pragma unroll
        for (uint32_t v = 0U; v < 2U; ++v) {
            vsub(UbI16(ub, L2 + (2U + v) * 256U), UbI16(ub, WOR + v * 256U), UbI16(ub, WAN + v * 256U), 9U, 1U, 1U, 1U, 64U, 16U, 16U);
            vsub(UbI16(ub, L2 + (4U + v) * 256U), UbI16(ub, WOR + 18U * 256U + v * 256U), UbI16(ub, WAN + 18U * 256U + v * 256U), 9U, 1U, 1U, 1U, 64U, 16U, 16U);
        }
        pipe_barrier(PIPE_V);

        // L2 -> L1 (staggered 4352B stride in P1 -> 0% RR in L1->PC) + pre-zero ZAREA at 32768U (P0)
        constexpr uint32_t L1 = 65536U, L2T = L2 + 256U, M02 = L2, M22 = L2 + 3U * 2048U, M12 = L2 + 6U * 2048U;
#pragma unroll
        for (uint32_t g = 0U; g < 3U; ++g) {
            vor(UbI16(ub, L1 + g * 4352U), UbI16(ub, M02 + g * 2048U), UbI16(ub, M02 + g * 2048U), 4U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, L1 + g * 4352U + 3072U), UbI16(ub, M22 + g * 2048U + 1024U), UbI16(ub, M22 + g * 2048U + 1024U), 4U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, WOR + g * 1024U), UbI16(ub, M02 + g * 2048U + 1024U), UbI16(ub, M22 + g * 2048U), 4U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, WAN + g * 1024U), UbI16(ub, M02 + g * 2048U + 1024U), UbI16(ub, M22 + g * 2048U), 4U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, WOR + 3072U + g * 1024U), UbI16(ub, M02 + g * 2048U), UbI16(ub, M12 + g * 2048U), 4U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, WAN + 3072U + g * 1024U), UbI16(ub, M02 + g * 2048U), UbI16(ub, M12 + g * 2048U), 4U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, WOR + 6144U + g * 1024U), UbI16(ub, M22 + g * 2048U + 1024U), UbI16(ub, M12 + g * 2048U + 1024U), 4U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, WAN + 6144U + g * 1024U), UbI16(ub, M22 + g * 2048U + 1024U), UbI16(ub, M12 + g * 2048U + 1024U), 4U, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        pipe_barrier(PIPE_V);
        vsub(UbI16(ub, L2T), UbI16(ub, WOR), UbI16(ub, WAN), 12U, 1U, 1U, 1U, 8U, 8U, 8U);
#pragma unroll
        for (uint32_t g = 0U; g < 3U; ++g) {
            vsub(UbI16(ub, L1 + g * 4352U + 1024U), UbI16(ub, WOR + 3072U + g * 1024U), UbI16(ub, WAN + 3072U + g * 1024U), 4U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, L1 + g * 4352U + 2048U), UbI16(ub, WOR + 6144U + g * 1024U), UbI16(ub, WAN + 6144U + g * 1024U), 4U, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        pipe_barrier(PIPE_V);
#pragma unroll
        for (uint32_t g = 0U; g < 3U; ++g) {
            vor(UbI16(ub, WOR + g * 1024U), UbI16(ub, L2T + g * 1024U), UbI16(ub, L1 + g * 4352U + 1024U), 4U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, WAN + g * 1024U), UbI16(ub, L2T + g * 1024U), UbI16(ub, L1 + g * 4352U + 1024U), 4U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, WOR + 3072U + g * 1024U), UbI16(ub, L2T + g * 1024U), UbI16(ub, L1 + g * 4352U + 2048U), 4U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, WAN + 3072U + g * 1024U), UbI16(ub, L2T + g * 1024U), UbI16(ub, L1 + g * 4352U + 2048U), 4U, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        pipe_barrier(PIPE_V);
#pragma unroll
        for (uint32_t g = 0U; g < 3U; ++g) {
            vsub(UbI16(ub, L1 + g * 4352U + 1024U), UbI16(ub, WOR + g * 1024U), UbI16(ub, WAN + g * 1024U), 4U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, L1 + g * 4352U + 2048U), UbI16(ub, WOR + 3072U + g * 1024U), UbI16(ub, WAN + 3072U + g * 1024U), 4U, 1U, 1U, 1U, 8U, 8U, 8U);
        }
        vector_dup(UbI16(ub, 32768U), static_cast<int16_t>(0), 10U, 1U, 1U, 8U, 0U);
        pipe_barrier(PIPE_V);

        // L1 -> PC fused with Z[249..254] precomputation (L1 @ P1, scratch @ P0 [0, 40960))
        constexpr uint32_t PC = 131072U, M01 = L1, M21 = L1 + 4352U, M11 = L1 + 8704U;
        constexpr uint32_t ROR = 0U, RAN = 8448U, RTT = 17152U, T01 = 20480U, T27 = 25344U;
        constexpr uint32_t ZBUF = 32768U, ZEFF = 33792U, Z01 = 34816U;
        constexpr uint32_t E01 = 35328U, E27 = 35840U, ZHI = 36352U, ZLO = 37120U;
        constexpr uint32_t ZO0 = 37888U, ZA0 = 38656U, ZO1 = 39424U, ZA1 = 40192U;
        constexpr uint32_t M21_Z = M21 + 2048U + 57U * 32U;

        vor(UbI16(ub, PC), UbI16(ub, M01), UbI16(ub, M01), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, PC + 6144U), UbI16(ub, M21 + 2048U), UbI16(ub, M21 + 2048U), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, ROR), UbI16(ub, M01 + 2048U), UbI16(ub, M21), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, RAN), UbI16(ub, M01 + 2048U), UbI16(ub, M21), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, ROR + 2048U), UbI16(ub, M01), UbI16(ub, M11), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, RAN + 2048U), UbI16(ub, M01), UbI16(ub, M11), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, ROR + 4096U), UbI16(ub, M21 + 2048U), UbI16(ub, M11 + 2048U), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, RAN + 4096U), UbI16(ub, M21 + 2048U), UbI16(ub, M11 + 2048U), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        SetElemMask16(96U);
        vor(UbI16(ub, ZBUF + 256U), UbI16(ub, M21_Z), UbI16(ub, M21_Z), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, ZEFF + 256U), UbI16(ub, M21_Z), UbI16(ub, M21_Z), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        SetElemMask16(16U);
        vor(UbI16(ub, ZO0), UbI16(ub, M21_Z), UbI16(ub, M21_Z + 5U * 32U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, ZA0), UbI16(ub, M21_Z), UbI16(ub, M21_Z + 5U * 32U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        RestoreFullMask16();
        pipe_barrier(PIPE_V);

        vsub(UbI16(ub, RTT), UbI16(ub, ROR), UbI16(ub, RAN), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(UbI16(ub, PC + 2048U), UbI16(ub, ROR + 2048U), UbI16(ub, RAN + 2048U), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(UbI16(ub, PC + 4096U), UbI16(ub, ROR + 4096U), UbI16(ub, RAN + 4096U), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, ZO1), UbI16(ub, ZBUF + 256U), UbI16(ub, ZBUF + 224U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, ZA1), UbI16(ub, ZBUF + 256U), UbI16(ub, ZBUF + 224U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        SetElemMask16(16U);
        vsub(UbI16(ub, ZEFF + 256U), UbI16(ub, ZO0), UbI16(ub, ZA0), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        RestoreFullMask16();
        pipe_barrier(PIPE_V);

        vor(UbI16(ub, ROR), UbI16(ub, RTT), UbI16(ub, PC + 2048U), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, RAN), UbI16(ub, RTT), UbI16(ub, PC + 2048U), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, ROR + 2048U), UbI16(ub, RTT), UbI16(ub, PC + 4096U), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, RAN + 2048U), UbI16(ub, RTT), UbI16(ub, PC + 4096U), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(UbI16(ub, Z01 + 32U), UbI16(ub, ZO1), UbI16(ub, ZA1), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, ZO0), UbI16(ub, ZEFF + 256U), UbI16(ub, ZEFF + 224U), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, ZA0), UbI16(ub, ZEFF + 256U), UbI16(ub, ZEFF + 224U), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, ZO1), UbI16(ub, ZEFF + 192U), UbI16(ub, ZEFF + 32U), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, ZA1), UbI16(ub, ZEFF + 192U), UbI16(ub, ZEFF + 32U), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        vsub(UbI16(ub, PC + 2048U), UbI16(ub, ROR), UbI16(ub, RAN), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(UbI16(ub, PC + 4096U), UbI16(ub, ROR + 2048U), UbI16(ub, RAN + 2048U), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(UbI16(ub, E01), UbI16(ub, ZO0), UbI16(ub, ZA0), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(UbI16(ub, E27), UbI16(ub, ZO1), UbI16(ub, ZA1), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, ZO0), UbI16(ub, Z01), UbI16(ub, ZBUF + 160U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, ZA0), UbI16(ub, Z01), UbI16(ub, ZBUF + 160U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vector_dup(UbI16(ub, PC + 249U * 32U), static_cast<int16_t>(0), 1U, 1U, 1U, 8U, 0U);
        vector_dup(UbI16(ub, T27), static_cast<int16_t>(0), 1U, 1U, 1U, 8U, 0U);
        pipe_barrier(PIPE_V);

        // 6-BAR Zero-Mask Fused Reduce128_256 + Folded InitSwarMasks256Dual
        __ubuf__ int16_t* const pC = UbI16(ub, PC);
        __ubuf__ int16_t* const rO = UbI16(ub, 0U);
        __ubuf__ int16_t* const rA = UbI16(ub, 4352U);
        __ubuf__ int16_t* const rO2 = UbI16(ub, 8704U);
        __ubuf__ int16_t* const rA2 = UbI16(ub, 13056U);
        __ubuf__ int16_t* const t01 = UbI16(ub, T01);
        __ubuf__ int16_t* const t27 = UbI16(ub, T27);
        __ubuf__ int16_t* const H = pC + 128U * 16U;

        vsub(UbI16(ub, ZHI), UbI16(ub, ZO0), UbI16(ub, ZA0), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, ZO1), UbI16(ub, E01), UbI16(ub, E27), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, ZA1), UbI16(ub, E01), UbI16(ub, E27), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(t01, H, H, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(t27 + 2U * 16U, H, H, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(rO, H + 16U, H, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(rA, H + 16U, H, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(rO2, H + 5U * 16U, H, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(rA2, H + 5U * 16U, H, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        vsub(UbI16(ub, ZLO), UbI16(ub, ZO1), UbI16(ub, ZA1), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, ZO0), pC + 120U * 16U, UbI16(ub, ZHI), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, ZA0), pC + 120U * 16U, UbI16(ub, ZHI), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(t01 + 16U, rO, rA, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(t27 + 7U * 16U, rO2, rA2, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        vsub(pC + 120U * 16U, UbI16(ub, ZO0), UbI16(ub, ZA0), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(ub, ZO1), pC, UbI16(ub, ZLO), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(ub, ZA1), pC, UbI16(ub, ZLO), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(rO, t01, t27, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(rA, t01, t27, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        vsub(pC, UbI16(ub, ZO1), UbI16(ub, ZA1), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(t27, rO, rA, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
        InitSwarMasks256Dual(UbI16(ub, MK));
        pipe_barrier(PIPE_V);

        vor(rO, pC, t27, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(rA, pC, t27, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        vsub(pC, rO, rA, 16U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
    }
    if constexpr (!SINGLE_ZERO_OFF) {
        BuildRawVaTable(vaRC, UbU16(ub, RC));
        SetFlag<HardEvent::S_V>(EVENT_ID2);
    }
    SwarBitTranspose256P3(UbU16(ub, CA), UbU16(ub, 131072U), UbI16(ub, MK), UbU16(ub, PGA),
        UbU16(ub, 139264U), UbU16(ub, 143616U), UbU16(ub, 147968U), UbU16(ub, 152320U));
    if constexpr (SINGLE_ZERO_OFF) {
        TransposeFixedB256<RC,CA,true>(ub);
    } else {
        WaitFlag<HardEvent::S_V>(EVENT_ID2);
        RawVnchwconvB16Va(vaRC, vaCA, 8U, 16U, 1U);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    StoreBytesRaw(gmC + byteOff, ub + RC, cur * 16U);
}

__aicore__ static __attribute__((noinline)) void RunK128MulB256OneShotTile(
    __gm__ uint8_t* gmA, __gm__ uint8_t* gmB, __gm__ uint8_t* gmC,
    int64_t off, uint32_t cur, __ubuf__ uint8_t* ub, bool waitPrevMte3 = false)
{
    const int64_t byteOff = off * 16;
    RunK128MulB256OneShotTileBody<true>(gmA + byteOff, gmB + byteOff, gmC + byteOff, 0, cur, ub, waitPrevMte3);
}

// Uniform blocks can issue their first DMA without fetching a tiling record.
__aicore__ inline void RunK128MulFullB256(GM_ADDR a, GM_ADDR b, GM_ADDR c)
{
    const uint32_t off = static_cast<uint32_t>(GetBlockIdx()) * (256U * 16U);
    UbArena<UB_SAFE_LIMIT> arena;
    RunK128MulB256OneShotTileBody<true>(reinterpret_cast<__gm__ uint8_t*>(a) + off,
        reinterpret_cast<__gm__ uint8_t*>(b) + off, reinterpret_cast<__gm__ uint8_t*>(c) + off,
        0, 256U, arena.GetPtrScalar(), false);
}

__aicore__ inline void RunK128MulB256OneShot(GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR cAddr,
    const Gf2kMulSquareTilingData& td)
{
    const int64_t rowStart = GetBlockIdx() * td.rowsPerCore;
    if (rowStart >= td.n) {
        return;
    }
    const int64_t remain = td.n - rowStart;
    const int64_t coreRows = (remain < td.rowsPerCore) ? remain : td.rowsPerCore;

    if (td.rowsPerCore == 256 && coreRows == 256) {
        RunK128MulFullB256(aAddr, bAddr, cAddr);
        return;
    }

    __gm__ uint8_t* const gmA = reinterpret_cast<__gm__ uint8_t*>(aAddr) + rowStart * 16U;
    __gm__ uint8_t* const gmB = reinterpret_cast<__gm__ uint8_t*>(bAddr) + rowStart * 16U;
    __gm__ uint8_t* const gmC = reinterpret_cast<__gm__ uint8_t*>(cAddr) + rowStart * 16U;

    UbArena<UB_SAFE_LIMIT> arena;
    __ubuf__ uint8_t* const ub = arena.GetPtrScalar();
    if (coreRows <= 256) {
        RunK128MulB256OneShotTileBody<true>(gmA, gmB, gmC, 0, static_cast<uint32_t>(coreRows), ub, false);
        return;
    }
    SetFullMask16();

    for (int64_t off = 0; off < coreRows; off += 256) {
        const uint32_t cur = static_cast<uint32_t>((coreRows - off < 256) ? (coreRows - off) : 256);
        RunK128MulB256OneShotTile(gmA, gmB, gmC, off, cur, ub, (off > 0));
        if (off + 256 < coreRows) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
            SetFlag<HardEvent::V_S>(EVENT_ID3);
            WaitFlag<HardEvent::V_S>(EVENT_ID3);
        }
    }
}

__aicore__ inline void RunK128MulSmallTailRange(
    __gm__ uint8_t* gmA,
    __gm__ uint8_t* gmB,
    __gm__ uint8_t* gmC,
    int64_t off, uint32_t rem,
    __ubuf__ uint8_t* ub,
    bool waitPrevMte3 = false)
{
    while (rem > 64U) {
        const uint32_t cur = (rem > 256U) ? 256U : rem;
        RunK128MulB256OneShotTile(gmA, gmB, gmC, off, cur, ub, waitPrevMte3);
        off += static_cast<int64_t>(cur);
        rem -= cur;
        if (rem > 64U) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
            SetFlag<HardEvent::V_S>(EVENT_ID3);
            WaitFlag<HardEvent::V_S>(EVENT_ID3);
            waitPrevMte3 = true;
        } else if (rem > 0U) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
            SetFlag<HardEvent::V_S>(EVENT_ID3);
            WaitFlag<HardEvent::V_S>(EVENT_ID3);
            waitPrevMte3 = false;
        }
    }
    if (rem > 0U) {
        RunK128MulK27B64Tile(gmA, gmB, gmC, off, rem, ub, true);
    }
}

template <uint32_t B, typename TilingT>
__aicore__ inline void RunK128MulSmall(GM_ADDR a, GM_ADDR b, GM_ADDR c, const TilingT& td)
{
    const int64_t rowStart = GetBlockIdx() * td.rowsPerCore;
    if (rowStart >= td.n) {
        return;
    }
    const int64_t remain = td.n - rowStart;
    const uint32_t myRows = static_cast<uint32_t>((remain < td.rowsPerCore) ? remain : td.rowsPerCore);

    __gm__ uint8_t* const gmA = reinterpret_cast<__gm__ uint8_t*>(a) + rowStart * 16U;
    __gm__ uint8_t* const gmB = reinterpret_cast<__gm__ uint8_t*>(b) + rowStart * 16U;
    __gm__ uint8_t* const gmC = reinterpret_cast<__gm__ uint8_t*>(c) + rowStart * 16U;

    UbArena<UB_SAFE_LIMIT> arena;
    __ubuf__ uint8_t* const ub = arena.GetPtrScalar();
    SetFullMask16();

    (void)B;
    RunK128MulSmallTailRange(gmA, gmB, gmC, 0, myRows, ub, false);
}

// ============================================================================
// Engine 5: High-Throughput 2048-Row M2-First Bit-Sliced k=128 GF Mul (schMode == 5)
// ============================================================================
template <bool IS_S8>
__aicore__ inline void SwarStage16Full128(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* src,
    __ubuf__ int16_t* mLo512, __ubuf__ int16_t* mHi512,
    __ubuf__ uint16_t* t0, __ubuf__ uint16_t* t1, __ubuf__ uint16_t* t2, __ubuf__ uint16_t* t3,
    uint16_t shiftAmt, uint32_t passes, uint32_t halfVecs)
{
    if ASCEND_IS_AIV {
        const uint16_t halfBlks = static_cast<uint16_t>(halfVecs * 8U);
        const uint8_t tBlks = static_cast<uint8_t>(halfBlks);
        const uint8_t sBlks = static_cast<uint8_t>(2U * halfBlks);
        const uint32_t halfU16 = halfVecs * 128U;
        __ubuf__ int16_t* const sI = reinterpret_cast<__ubuf__ int16_t*>(src);
        __ubuf__ int16_t* const dI = reinterpret_cast<__ubuf__ int16_t*>(dst);
        __ubuf__ int16_t* const t0I = reinterpret_cast<__ubuf__ int16_t*>(t0);
        __ubuf__ int16_t* const t1I = reinterpret_cast<__ubuf__ int16_t*>(t1);
        __ubuf__ int16_t* const t2I = reinterpret_cast<__ubuf__ int16_t*>(t2);
        __ubuf__ int16_t* const t3I = reinterpret_cast<__ubuf__ int16_t*>(t3);
        const uint8_t repsU8 = static_cast<uint8_t>(passes);
        if constexpr (IS_S8) {
#pragma unroll
            for (uint32_t p = 0U; p < 8U; ++p) {
                const uint32_t sO = p * 2048U, tO = p * 1024U;
                RawAndMask0RREven<false>(t0I + tO, sI + sO, mLo512, 4U);
                vshl(t1 + tO, src + sO + 1024U, 8U, 8U, 1U, 1U, 8U, 8U);
                vshr(t2 + tO, src + sO, 8U, 8U, 1U, 1U, 8U, 8U, false);
                RawAndMask0RREven<false>(t3I + tO, sI + sO + 1024U, mHi512, 4U);
            }
            pipe_barrier(PIPE_V);
#pragma unroll
            for (uint32_t p = 0U; p < 8U; ++p) {
                const uint32_t dO = p * 2048U, tO = p * 1024U;
                vor(dI + dO, t0I + tO, t1I + tO, 8U, 1U, 1U, 1U, 8U, 8U, 8U);
                vor(dI + dO + 1024U, t2I + tO, t3I + tO, 8U, 1U, 1U, 1U, 8U, 8U, 8U);
            }
            pipe_barrier(PIPE_V);
        } else {
            for (uint32_t v = 0U; v < halfVecs; ++v) {
                const uint32_t vU16 = v * 128U;
                const uint32_t mOff = ((v & 1U) == 0U) ? 128U : 0U;
                const uint32_t mHiOff = ((halfVecs & 1U) == 0U) ? mOff : (128U - mOff);
                vand(t0I + vU16, sI + vU16, mLo512 + mOff, repsU8, 1U, 1U, 1U, tBlks, sBlks, 0U);
                vand(t1I + vU16, sI + halfU16 + vU16, mLo512 + mHiOff, repsU8, 1U, 1U, 1U, tBlks, sBlks, 0U);
                vand(t2I + vU16, sI + vU16, mHi512 + mOff, repsU8, 1U, 1U, 1U, tBlks, sBlks, 0U);
                vand(t3I + vU16, sI + halfU16 + vU16, mHi512 + mHiOff, repsU8, 1U, 1U, 1U, tBlks, sBlks, 0U);
            }
            pipe_barrier(PIPE_V);
            vshl(t1, t1, static_cast<uint32_t>(shiftAmt), 64U, 1U, 1U, 8U, 8U);
            vshr(t2, t2, static_cast<uint32_t>(shiftAmt), 64U, 1U, 1U, 8U, 8U, false);
            pipe_barrier(PIPE_V);
            for (uint32_t v = 0U; v < halfVecs; ++v) {
                const uint32_t vU16 = v * 128U;
                vor(dI + vU16, t0I + vU16, t1I + vU16, repsU8, 1U, 1U, 1U, sBlks, tBlks, tBlks);
                vor(dI + halfU16 + vU16, t2I + vU16, t3I + vU16, repsU8, 1U, 1U, 1U, sBlks, tBlks, tBlks);
            }
            pipe_barrier(PIPE_V);
        }
    }
}

__aicore__ inline void SwarBitTranspose16Full128(__ubuf__ uint16_t* dstLo64, __ubuf__ uint16_t* dstHi64,
    __ubuf__ uint16_t* buf128, __ubuf__ int16_t* masks8,
    __ubuf__ uint16_t* t0, __ubuf__ uint16_t* t1, __ubuf__ uint16_t* t2, __ubuf__ uint16_t* t3)
{
    SwarStage16Full128<true>(buf128, buf128, masks8 + 0U * 256U, masks8 + 1U * 256U, t0, t1, t2, t3, 8U, 8U, 8U);
    SwarStage16Full128<false>(buf128, buf128, masks8 + 2U * 256U, masks8 + 3U * 256U, t0, t1, t2, t3, 4U, 16U, 4U);
    SwarStage16Full128<false>(buf128, buf128, masks8 + 4U * 256U, masks8 + 5U * 256U, t0, t1, t2, t3, 2U, 32U, 2U);
    if ASCEND_IS_AIV {
        __ubuf__ int16_t* const sI = reinterpret_cast<__ubuf__ int16_t*>(buf128);
        __ubuf__ int16_t* const dLo = reinterpret_cast<__ubuf__ int16_t*>(dstLo64);
        __ubuf__ int16_t* const dHi = reinterpret_cast<__ubuf__ int16_t*>(dstHi64);
        __ubuf__ int16_t* const t0I = reinterpret_cast<__ubuf__ int16_t*>(t0);
        __ubuf__ int16_t* const t1I = reinterpret_cast<__ubuf__ int16_t*>(t1);
        __ubuf__ int16_t* const t2I = reinterpret_cast<__ubuf__ int16_t*>(t2);
        __ubuf__ int16_t* const t3I = reinterpret_cast<__ubuf__ int16_t*>(t3);
        __ubuf__ int16_t* const mLo = masks8 + 6U * 256U;
        __ubuf__ int16_t* const mHi = masks8 + 7U * 256U;
        vand(t0I, sI, mLo + 128U, 64U, 1U, 1U, 1U, 8U, 16U, 0U);
        vand(t1I, sI + 128U, mLo, 64U, 1U, 1U, 1U, 8U, 16U, 0U);
        vand(t2I, sI, mHi + 128U, 64U, 1U, 1U, 1U, 8U, 16U, 0U);
        vand(t3I, sI + 128U, mHi, 64U, 1U, 1U, 1U, 8U, 16U, 0U);
        pipe_barrier(PIPE_V);
        vshl(t1, t1, 1U, 64U, 1U, 1U, 8U, 8U);
        vshr(t2, t2, 1U, 64U, 1U, 1U, 8U, 8U, false);
        pipe_barrier(PIPE_V);
        vor(dLo, t0I, t1I, 32U, 1U, 1U, 1U, 16U, 8U, 8U);
        vor(dLo + 128U, t2I, t3I, 32U, 1U, 1U, 1U, 16U, 8U, 8U);
        vor(dHi, t0I + 32U * 128U, t1I + 32U * 128U, 32U, 1U, 1U, 1U, 16U, 8U, 8U);
        vor(dHi + 128U, t2I + 32U * 128U, t3I + 32U * 128U, 32U, 1U, 1U, 1U, 16U, 8U, 8U);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ inline void Sb4Fast9Leaves256B(__ubuf__ uint8_t* work56)
{
    if ASCEND_IS_AIV {
        constexpr uint32_t P = 256U;
        constexpr uint32_t AB = 0U, CEXP = 34816U, SCR9 = 51456U;
        // Wave 0: all 16 ANDs across 9 leaves (0% RR)
        vand(UbI16(work56, CEXP + 0U * P), UbI16(work56, AB + 0U * P), UbI16(work56, AB + 1U * P), 9U, 1U, 1U, 1U, 56U, 64U, 64U);
        vand(UbI16(work56, CEXP + 6U * P), UbI16(work56, AB + 6U * P), UbI16(work56, AB + 7U * P), 9U, 1U, 1U, 1U, 56U, 64U, 64U);
        vand(UbI16(work56, CEXP + 1U * P), UbI16(work56, AB + 0U * P), UbI16(work56, AB + 3U * P), 9U, 1U, 1U, 1U, 56U, 64U, 64U);
        vand(UbI16(work56, SCR9 + 5U * P), UbI16(work56, AB + 2U * P), UbI16(work56, AB + 1U * P), 9U, 1U, 1U, 1U, 72U, 64U, 64U);
        vand(UbI16(work56, CEXP + 2U * P), UbI16(work56, AB + 0U * P), UbI16(work56, AB + 5U * P), 9U, 1U, 1U, 1U, 56U, 64U, 64U);
        vand(UbI16(work56, SCR9 + 0U * P), UbI16(work56, AB + 2U * P), UbI16(work56, AB + 3U * P), 9U, 1U, 1U, 1U, 72U, 64U, 64U);
        vand(UbI16(work56, SCR9 + 6U * P), UbI16(work56, AB + 4U * P), UbI16(work56, AB + 1U * P), 9U, 1U, 1U, 1U, 72U, 64U, 64U);
        vand(UbI16(work56, CEXP + 3U * P), UbI16(work56, AB + 0U * P), UbI16(work56, AB + 7U * P), 9U, 1U, 1U, 1U, 56U, 64U, 64U);
        vand(UbI16(work56, SCR9 + 1U * P), UbI16(work56, AB + 2U * P), UbI16(work56, AB + 5U * P), 9U, 1U, 1U, 1U, 72U, 64U, 64U);
        vand(UbI16(work56, SCR9 + 2U * P), UbI16(work56, AB + 4U * P), UbI16(work56, AB + 3U * P), 9U, 1U, 1U, 1U, 72U, 64U, 64U);
        vand(UbI16(work56, SCR9 + 3U * P), UbI16(work56, AB + 6U * P), UbI16(work56, AB + 1U * P), 9U, 1U, 1U, 1U, 72U, 64U, 64U);
        vand(UbI16(work56, CEXP + 4U * P), UbI16(work56, AB + 2U * P), UbI16(work56, AB + 7U * P), 9U, 1U, 1U, 1U, 56U, 64U, 64U);
        vand(UbI16(work56, SCR9 + 4U * P), UbI16(work56, AB + 4U * P), UbI16(work56, AB + 5U * P), 9U, 1U, 1U, 1U, 72U, 64U, 64U);
        vand(UbI16(work56, SCR9 + 8U * P), UbI16(work56, AB + 6U * P), UbI16(work56, AB + 3U * P), 9U, 1U, 1U, 1U, 72U, 64U, 64U);
        vand(UbI16(work56, CEXP + 5U * P), UbI16(work56, AB + 4U * P), UbI16(work56, AB + 7U * P), 9U, 1U, 1U, 1U, 56U, 64U, 64U);
        vand(UbI16(work56, SCR9 + 7U * P), UbI16(work56, AB + 6U * P), UbI16(work56, AB + 5U * P), 9U, 1U, 1U, 1U, 72U, 64U, 64U);
        pipe_barrier(PIPE_V);

        // Wave 1: 4 XOR Or+And
        vor(UbI16(work56, AB + 0U * P), UbI16(work56, CEXP + 2U * P), UbI16(work56, SCR9 + 0U * P), 9U, 1U, 1U, 1U, 64U, 56U, 72U);
        vand(UbI16(work56, AB + 1U * P), UbI16(work56, CEXP + 2U * P), UbI16(work56, SCR9 + 0U * P), 9U, 1U, 1U, 1U, 64U, 56U, 72U);
        vor(UbI16(work56, AB + 2U * P), UbI16(work56, CEXP + 3U * P), UbI16(work56, SCR9 + 1U * P), 9U, 1U, 1U, 1U, 64U, 56U, 72U);
        vand(UbI16(work56, AB + 3U * P), UbI16(work56, CEXP + 3U * P), UbI16(work56, SCR9 + 1U * P), 9U, 1U, 1U, 1U, 64U, 56U, 72U);
        vor(UbI16(work56, AB + 4U * P), UbI16(work56, SCR9 + 2U * P), UbI16(work56, SCR9 + 3U * P), 9U, 1U, 1U, 1U, 64U, 72U, 72U);
        vand(UbI16(work56, AB + 5U * P), UbI16(work56, SCR9 + 2U * P), UbI16(work56, SCR9 + 3U * P), 9U, 1U, 1U, 1U, 64U, 72U, 72U);
        vor(UbI16(work56, AB + 6U * P), UbI16(work56, CEXP + 4U * P), UbI16(work56, SCR9 + 4U * P), 9U, 1U, 1U, 1U, 64U, 56U, 72U);
        vand(UbI16(work56, AB + 7U * P), UbI16(work56, CEXP + 4U * P), UbI16(work56, SCR9 + 4U * P), 9U, 1U, 1U, 1U, 64U, 56U, 72U);
        pipe_barrier(PIPE_V);

        // Wave 2: 4 Sub
        vsub(UbI16(work56, CEXP + 2U * P), UbI16(work56, AB + 0U * P), UbI16(work56, AB + 1U * P), 9U, 1U, 1U, 1U, 56U, 64U, 64U);
        vsub(UbI16(work56, CEXP + 3U * P), UbI16(work56, AB + 2U * P), UbI16(work56, AB + 3U * P), 9U, 1U, 1U, 1U, 56U, 64U, 64U);
        vsub(UbI16(work56, SCR9 + 3U * P), UbI16(work56, AB + 4U * P), UbI16(work56, AB + 5U * P), 9U, 1U, 1U, 1U, 72U, 64U, 64U);
        vsub(UbI16(work56, CEXP + 4U * P), UbI16(work56, AB + 6U * P), UbI16(work56, AB + 7U * P), 9U, 1U, 1U, 1U, 56U, 64U, 64U);
        pipe_barrier(PIPE_V);

        // Wave 3: 5 final XOR Or+And
        vor(UbI16(work56, AB + 0U * P), UbI16(work56, CEXP + 1U * P), UbI16(work56, SCR9 + 5U * P), 9U, 1U, 1U, 1U, 64U, 56U, 72U);
        vand(UbI16(work56, AB + 1U * P), UbI16(work56, CEXP + 1U * P), UbI16(work56, SCR9 + 5U * P), 9U, 1U, 1U, 1U, 64U, 56U, 72U);
        vor(UbI16(work56, AB + 2U * P), UbI16(work56, CEXP + 2U * P), UbI16(work56, SCR9 + 6U * P), 9U, 1U, 1U, 1U, 64U, 56U, 72U);
        vand(UbI16(work56, AB + 3U * P), UbI16(work56, CEXP + 2U * P), UbI16(work56, SCR9 + 6U * P), 9U, 1U, 1U, 1U, 64U, 56U, 72U);
        vor(UbI16(work56, AB + 4U * P), UbI16(work56, CEXP + 3U * P), UbI16(work56, SCR9 + 3U * P), 9U, 1U, 1U, 1U, 64U, 56U, 72U);
        vand(UbI16(work56, AB + 5U * P), UbI16(work56, CEXP + 3U * P), UbI16(work56, SCR9 + 3U * P), 9U, 1U, 1U, 1U, 64U, 56U, 72U);
        vor(UbI16(work56, AB + 6U * P), UbI16(work56, CEXP + 4U * P), UbI16(work56, SCR9 + 8U * P), 9U, 1U, 1U, 1U, 64U, 56U, 72U);
        vand(UbI16(work56, AB + 7U * P), UbI16(work56, CEXP + 4U * P), UbI16(work56, SCR9 + 8U * P), 9U, 1U, 1U, 1U, 64U, 56U, 72U);
        vor(UbI16(work56, SCR9 + 0U * P), UbI16(work56, CEXP + 5U * P), UbI16(work56, SCR9 + 7U * P), 9U, 1U, 1U, 1U, 72U, 56U, 72U);
        vand(UbI16(work56, SCR9 + 1U * P), UbI16(work56, CEXP + 5U * P), UbI16(work56, SCR9 + 7U * P), 9U, 1U, 1U, 1U, 72U, 56U, 72U);
        pipe_barrier(PIPE_V);

        // Wave 4: 5 final Sub
        vsub(UbI16(work56, CEXP + 1U * P), UbI16(work56, AB + 0U * P), UbI16(work56, AB + 1U * P), 9U, 1U, 1U, 1U, 56U, 64U, 64U);
        vsub(UbI16(work56, CEXP + 2U * P), UbI16(work56, AB + 2U * P), UbI16(work56, AB + 3U * P), 9U, 1U, 1U, 1U, 56U, 64U, 64U);
        vsub(UbI16(work56, CEXP + 3U * P), UbI16(work56, AB + 4U * P), UbI16(work56, AB + 5U * P), 9U, 1U, 1U, 1U, 56U, 64U, 64U);
        vsub(UbI16(work56, CEXP + 4U * P), UbI16(work56, AB + 6U * P), UbI16(work56, AB + 7U * P), 9U, 1U, 1U, 1U, 56U, 64U, 64U);
        vsub(UbI16(work56, CEXP + 5U * P), UbI16(work56, SCR9 + 0U * P), UbI16(work56, SCR9 + 1U * P), 9U, 1U, 1U, 1U, 56U, 72U, 72U);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ inline void PackCopy4Planes256B(__ubuf__ int16_t* abLeaf, uint32_t leaf, uint32_t abOff,
    __ubuf__ int16_t* src)
{
    RawOr16(abLeaf + (leaf * 8U + abOff) * 128U, src, src, 4U, 1U, 1U, 1U, 16U, 8U, 8U);
}

__aicore__ inline void XorOrAnd4Leaf256B(__ubuf__ uint8_t* work56, uint32_t k,
    __ubuf__ int16_t* p, __ubuf__ int16_t* q)
{
    RawOr16(UbI16(work56, 39424U + k * 2560U), p, q, 4U, 1U, 1U, 1U, 8U, 16U, 16U);
    RawAnd16(UbI16(work56, 39424U + k * 2560U + 1280U), p, q, 4U, 1U, 1U, 1U, 8U, 16U, 16U);
}

__aicore__ inline void XorSub4Leaf256B(__ubuf__ uint8_t* work56, uint32_t k, uint32_t leaf, uint32_t abOff)
{
    RawSub16(UbI16(work56, (leaf * 8U + abOff) * 256U),
        UbI16(work56, 39424U + k * 2560U), UbI16(work56, 39424U + k * 2560U + 1280U),
        4U, 1U, 1U, 1U, 16U, 8U, 8U);
}

__aicore__ inline void Mul16ExpandWithAsum(__ubuf__ int16_t* a16, __ubuf__ int16_t* b16,
    __ubuf__ int16_t* aHi, __ubuf__ int16_t* bHi,
    __ubuf__ int16_t* aSumLo, __ubuf__ int16_t* aSumHi,
    __ubuf__ int16_t* bSumLo, __ubuf__ int16_t* bSumHi, __ubuf__ uint8_t* work56)
{
    constexpr uint32_t P = 128U, PB = 256U;
    __ubuf__ int16_t* const abLeaf = UbI16(work56, 0U);
    constexpr uint32_t TORA = 39424U, TANDA = 41728U, TORB = 44032U, TANDB = 46336U;
    constexpr uint32_t X_ORA = 48640U, X_ANA = 52992U, X_ORB = 57344U, X_ANB = 61696U;

    RawOr16(UbI16(work56, TORA), a16, a16 + 8U * P, 8U);
    RawAnd16(UbI16(work56, TANDA), a16, a16 + 8U * P, 8U);
    RawOr16(UbI16(work56, TORB), b16, b16 + 8U * P, 8U);
    RawAnd16(UbI16(work56, TANDB), b16, b16 + 8U * P, 8U);
    PackCopy4Planes256B(abLeaf, 0U, 0U, a16 + 0U * P);
    PackCopy4Planes256B(abLeaf, 0U, 1U, b16 + 0U * P);
    PackCopy4Planes256B(abLeaf, 1U, 1U, a16 + 4U * P);
    PackCopy4Planes256B(abLeaf, 1U, 0U, b16 + 4U * P);
    PackCopy4Planes256B(abLeaf, 3U, 0U, a16 + 8U * P);
    PackCopy4Planes256B(abLeaf, 3U, 1U, b16 + 8U * P);
    PackCopy4Planes256B(abLeaf, 4U, 1U, a16 + 12U * P);
    PackCopy4Planes256B(abLeaf, 4U, 0U, b16 + 12U * P);
    RawOr16(UbI16(work56, X_ORA), a16, aHi, 16U);
    RawAnd16(UbI16(work56, X_ANA), a16, aHi, 16U);
    RawOr16(UbI16(work56, X_ORB), b16, bHi, 16U);
    RawAnd16(UbI16(work56, X_ANB), b16, bHi, 16U);
    RawBarV();

    RawSub16(abLeaf + 48U * P, UbI16(work56, TORA), UbI16(work56, TANDA), 4U, 1U, 1U, 1U, 16U, 8U, 8U);
    RawSub16(abLeaf + 57U * P, UbI16(work56, TORA + 4U * PB), UbI16(work56, TANDA + 4U * PB), 4U, 1U, 1U, 1U, 16U, 8U, 8U);
    RawSub16(abLeaf + 49U * P, UbI16(work56, TORB), UbI16(work56, TANDB), 4U, 1U, 1U, 1U, 16U, 8U, 8U);
    RawSub16(abLeaf + 56U * P, UbI16(work56, TORB + 4U * PB), UbI16(work56, TANDB + 4U * PB), 4U, 1U, 1U, 1U, 16U, 8U, 8U);
    RawSub16(aSumLo, UbI16(work56, X_ORA), UbI16(work56, X_ANA), 8U);
    RawSub16(aSumHi, UbI16(work56, X_ORA + 8U * PB), UbI16(work56, X_ANA + 8U * PB), 8U);
    RawSub16(bSumLo, UbI16(work56, X_ORB), UbI16(work56, X_ANB), 8U);
    RawSub16(bSumHi, UbI16(work56, X_ORB + 8U * PB), UbI16(work56, X_ANB + 8U * PB), 8U);
    RawBarV();

    XorOrAnd4Leaf256B(work56, 0U, abLeaf + 0U * P, abLeaf + 9U * P);
    XorOrAnd4Leaf256B(work56, 1U, abLeaf + 1U * P, abLeaf + 8U * P);
    XorOrAnd4Leaf256B(work56, 2U, abLeaf + 24U * P, abLeaf + 33U * P);
    XorOrAnd4Leaf256B(work56, 3U, abLeaf + 25U * P, abLeaf + 32U * P);
    XorOrAnd4Leaf256B(work56, 4U, abLeaf + 48U * P, abLeaf + 57U * P);
    XorOrAnd4Leaf256B(work56, 5U, abLeaf + 49U * P, abLeaf + 56U * P);
    RawBarV();

    XorSub4Leaf256B(work56, 0U, 2U, 0U);
    XorSub4Leaf256B(work56, 1U, 2U, 1U);
    XorSub4Leaf256B(work56, 2U, 5U, 0U);
    XorSub4Leaf256B(work56, 3U, 5U, 1U);
    XorSub4Leaf256B(work56, 4U, 8U, 0U);
    XorSub4Leaf256B(work56, 5U, 8U, 1U);
    RawBarV();
}

__aicore__ inline void Mul16CombineC(__ubuf__ uint8_t* work56)
{
    constexpr uint32_t PB = 256U;
    constexpr uint32_t CEXP = 34816U, CL1 = 51456U;

    // Phase C: Depth-2 batched 3-group L2 Combine (0%-RR TT stride 24U)
    if ASCEND_IS_AIV {
        constexpr uint32_t TT = 62976U, TOR = 0U, TAND = 8448U;
        for (uint32_t k = 0U; k < 4U; ++k) {
            vor(UbI16(work56, CL1 + k * PB), UbI16(work56, CEXP + k * PB), UbI16(work56, CEXP + k * PB), 3U, 1U, 1U, 1U, 120U, 168U, 168U);
            vor(UbI16(work56, CL1 + (11U + k) * PB), UbI16(work56, CEXP + (10U + k) * PB), UbI16(work56, CEXP + (10U + k) * PB), 3U,
                1U, 1U, 1U, 120U, 168U, 168U);
        }
        for (uint32_t k = 0U; k < 3U; ++k) {
            vor(UbI16(work56, TOR + (0U + k) * PB), UbI16(work56, CEXP + (4U + k) * PB), UbI16(work56, CEXP + (7U + k) * PB), 3U, 1U, 1U, 1U, 80U, 168U, 168U);
            vand(UbI16(work56, TAND + (0U + k) * PB), UbI16(work56, CEXP + (4U + k) * PB), UbI16(work56, CEXP + (7U + k) * PB), 3U, 1U, 1U, 1U, 80U, 168U, 168U);
            vor(UbI16(work56, TOR + (3U + k) * PB), UbI16(work56, CEXP + k * PB), UbI16(work56, CEXP + (14U + k) * PB), 3U, 1U, 1U, 1U, 80U, 168U, 168U);
            vand(UbI16(work56, TAND + (3U + k) * PB), UbI16(work56, CEXP + k * PB), UbI16(work56, CEXP + (14U + k) * PB), 3U, 1U, 1U, 1U, 80U, 168U, 168U);
            vor(UbI16(work56, TOR + (6U + k) * PB), UbI16(work56, CEXP + (11U + k) * PB), UbI16(work56, CEXP + (18U + k) * PB), 3U, 1U, 1U, 1U, 80U, 168U, 168U);
            vand(UbI16(work56, TAND + (6U + k) * PB), UbI16(work56, CEXP + (11U + k) * PB), UbI16(work56, CEXP + (18U + k) * PB), 3U, 1U, 1U, 1U, 80U, 168U, 168U);
        }
        vor(UbI16(work56, TOR + 9U * PB), UbI16(work56, CEXP + 3U * PB), UbI16(work56, CEXP + 10U * PB), 3U, 1U, 1U, 1U, 80U, 168U, 168U);
        vand(UbI16(work56, TAND + 9U * PB), UbI16(work56, CEXP + 3U * PB), UbI16(work56, CEXP + 10U * PB), 3U, 1U, 1U, 1U, 80U, 168U, 168U);
        pipe_barrier(PIPE_V);

        for (uint32_t k = 0U; k < 3U; ++k) {
            vsub(UbI16(work56, TT + k * PB), UbI16(work56, TOR + (0U + k) * PB), UbI16(work56, TAND + (0U + k) * PB), 3U, 1U, 1U, 1U, 24U, 80U, 80U);
            vsub(UbI16(work56, CL1 + (4U + k) * PB), UbI16(work56, TOR + (3U + k) * PB), UbI16(work56, TAND + (3U + k) * PB), 3U, 1U, 1U, 1U, 120U, 80U, 80U);
            vsub(UbI16(work56, CL1 + (8U + k) * PB), UbI16(work56, TOR + (6U + k) * PB), UbI16(work56, TAND + (6U + k) * PB), 3U, 1U, 1U, 1U, 120U, 80U, 80U);
        }
        vsub(UbI16(work56, CL1 + 7U * PB), UbI16(work56, TOR + 9U * PB), UbI16(work56, TAND + 9U * PB), 3U, 1U, 1U, 1U, 120U, 80U, 80U);
        pipe_barrier(PIPE_V);

        for (uint32_t k = 0U; k < 3U; ++k) {
            vor(UbI16(work56, TOR + (0U + k) * PB), UbI16(work56, TT + k * PB), UbI16(work56, CL1 + (4U + k) * PB), 3U, 1U, 1U, 1U, 80U, 24U, 120U);
            vand(UbI16(work56, TAND + (0U + k) * PB), UbI16(work56, TT + k * PB), UbI16(work56, CL1 + (4U + k) * PB), 3U, 1U, 1U, 1U, 80U, 24U, 120U);
            vor(UbI16(work56, TOR + (3U + k) * PB), UbI16(work56, TT + k * PB), UbI16(work56, CL1 + (8U + k) * PB), 3U, 1U, 1U, 1U, 80U, 24U, 120U);
            vand(UbI16(work56, TAND + (3U + k) * PB), UbI16(work56, TT + k * PB), UbI16(work56, CL1 + (8U + k) * PB), 3U, 1U, 1U, 1U, 80U, 24U, 120U);
        }
        vor(UbI16(work56, TOR + 6U * PB), UbI16(work56, CL1 + 7U * PB), UbI16(work56, CEXP + 17U * PB), 3U, 1U, 1U, 1U, 80U, 120U, 168U);
        vand(UbI16(work56, TAND + 6U * PB), UbI16(work56, CL1 + 7U * PB), UbI16(work56, CEXP + 17U * PB), 3U, 1U, 1U, 1U, 80U, 120U, 168U);
        pipe_barrier(PIPE_V);

        for (uint32_t k = 0U; k < 3U; ++k) {
            vsub(UbI16(work56, CL1 + (4U + k) * PB), UbI16(work56, TOR + (0U + k) * PB), UbI16(work56, TAND + (0U + k) * PB), 3U, 1U, 1U, 1U, 120U, 80U, 80U);
            vsub(UbI16(work56, CL1 + (8U + k) * PB), UbI16(work56, TOR + (3U + k) * PB), UbI16(work56, TAND + (3U + k) * PB), 3U, 1U, 1U, 1U, 120U, 80U, 80U);
        }
        vsub(UbI16(work56, CL1 + 7U * PB), UbI16(work56, TOR + 6U * PB), UbI16(work56, TAND + 6U * PB), 3U, 1U, 1U, 1U, 120U, 80U, 80U);
        pipe_barrier(PIPE_V);
    }
}

template <bool DST_256, bool SPLIT_HI = false>
__aicore__ inline void Mul16CombineD(__ubuf__ int16_t* dst16, __ubuf__ uint8_t* work56)
{
    constexpr uint32_t P = 128U, PB = 256U;
    constexpr uint32_t CL1 = 51456U;

    // Phase D: Depth-2 L1 Combine -> dst16[31] (with SPLIT_HI: M2[16..30] @ dst16+17..31*P)
    if ASCEND_IS_AIV {
        constexpr uint32_t TT = DST_256 ? 16384U : 16640U, TOR = 0U, TAND = 8448U;
        constexpr uint32_t M0 = CL1 + 0U, M2 = CL1 + 15U * PB, M1 = CL1 + 30U * PB;
        constexpr uint32_t W1_TAIL = SPLIT_HI ? 24U : 23U;
        constexpr uint32_t W4_MID = SPLIT_HI ? 17U : 16U;

        vor(dst16 + 0U, UbI16(work56, M0), UbI16(work56, M0), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(dst16 + W1_TAIL * P, UbI16(work56, M2 + 7U * PB), UbI16(work56, M2 + 7U * PB), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(work56, TOR + 0U), UbI16(work56, M0 + 8U * PB), UbI16(work56, M2), 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(work56, TAND + 0U), UbI16(work56, M0 + 8U * PB), UbI16(work56, M2), 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(work56, TOR + 7U * PB), UbI16(work56, M0), UbI16(work56, M1), 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(work56, TAND + 7U * PB), UbI16(work56, M0), UbI16(work56, M1), 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(work56, TOR + 14U * PB), UbI16(work56, M2 + 8U * PB), UbI16(work56, M1 + 8U * PB), 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(work56, TAND + 14U * PB), UbI16(work56, M2 + 8U * PB), UbI16(work56, M1 + 8U * PB), 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(work56, TOR + 21U * PB), UbI16(work56, M0 + 7U * PB), UbI16(work56, M2 + 7U * PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(work56, TAND + 21U * PB), UbI16(work56, M0 + 7U * PB), UbI16(work56, M2 + 7U * PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        vsub(UbI16(work56, TT), UbI16(work56, TOR + 0U), UbI16(work56, TAND + 0U), 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(dst16 + 8U * P, UbI16(work56, TOR + 7U * PB), UbI16(work56, TAND + 7U * PB), 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(dst16 + 16U * P, UbI16(work56, TOR + 14U * PB), UbI16(work56, TAND + 14U * PB), 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(dst16 + 15U * P, UbI16(work56, TOR + 21U * PB), UbI16(work56, TAND + 21U * PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        vor(UbI16(work56, TOR + 0U), UbI16(work56, TT), dst16 + 8U * P, 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(work56, TAND + 0U), UbI16(work56, TT), dst16 + 8U * P, 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(work56, TOR + 7U * PB), UbI16(work56, TT), dst16 + 16U * P, 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(work56, TAND + 7U * PB), UbI16(work56, TT), dst16 + 16U * P, 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(work56, TOR + 14U * PB), dst16 + 15U * P, UbI16(work56, M1 + 7U * PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(work56, TAND + 14U * PB), dst16 + 15U * P, UbI16(work56, M1 + 7U * PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        vsub(dst16 + 8U * P, UbI16(work56, TOR + 0U), UbI16(work56, TAND + 0U), 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(dst16 + W4_MID * P, UbI16(work56, TOR + 7U * PB), UbI16(work56, TAND + 7U * PB), 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(dst16 + 15U * P, UbI16(work56, TOR + 14U * PB), UbI16(work56, TAND + 14U * PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
    }
}

template <bool DST_256>
__aicore__ inline void Mul16CombineDAndNextExpand(__ubuf__ int16_t* dst16,
    __ubuf__ int16_t* nextALo, __ubuf__ int16_t* nextAHi,
    __ubuf__ int16_t* nextBLo, __ubuf__ int16_t* nextBHi, __ubuf__ uint8_t* work56)
{
    if ASCEND_IS_AIV {
        constexpr uint32_t P = 128U, PB = 256U;
        constexpr uint32_t CL1 = 51456U, M0 = CL1, M2 = CL1 + 15U * PB, M1 = CL1 + 30U * PB;
        __ubuf__ int16_t* const abLeaf = UbI16(work56, 0U);
        constexpr uint32_t D_TOR = 34816U, D_TAND = 40704U;
        constexpr uint32_t E_TORA = 46336U, E_TANDA = 48640U, E_TORB = 62976U, E_TANDB = 65280U;
        constexpr uint32_t D_TT = DST_256 ? 67584U : 67840U;
        constexpr uint32_t D_TOR2 = 34816U, D_TAND2 = 39168U, E_OR = 43008U, E_AN = 61184U;

        // Wave 1: Phase D W1 + Next Expand W1 (swapped parity on leaves 1 & 4)
        vor(dst16 + 0U, UbI16(work56, M0), UbI16(work56, M0), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(dst16 + 23U * P, UbI16(work56, M2 + 7U * PB), UbI16(work56, M2 + 7U * PB), 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(work56, D_TOR + 0U), UbI16(work56, M0 + 8U * PB), UbI16(work56, M2), 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(work56, D_TAND + 0U), UbI16(work56, M0 + 8U * PB), UbI16(work56, M2), 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(work56, D_TOR + 7U * PB), UbI16(work56, M0), UbI16(work56, M1), 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(work56, D_TAND + 7U * PB), UbI16(work56, M0), UbI16(work56, M1), 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(work56, D_TOR + 14U * PB), UbI16(work56, M2 + 8U * PB), UbI16(work56, M1 + 8U * PB), 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(work56, D_TAND + 14U * PB), UbI16(work56, M2 + 8U * PB), UbI16(work56, M1 + 8U * PB), 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(work56, D_TOR + 21U * PB), UbI16(work56, M0 + 7U * PB), UbI16(work56, M2 + 7U * PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(work56, D_TAND + 21U * PB), UbI16(work56, M0 + 7U * PB), UbI16(work56, M2 + 7U * PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);

        vor(UbI16(work56, E_TORA), nextALo, nextAHi, 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(work56, E_TANDA), nextALo, nextAHi, 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(work56, E_TORB), nextBLo, nextBHi, 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(work56, E_TANDB), nextBLo, nextBHi, 8U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(abLeaf + 0U * P, nextALo + 0U * P, nextALo + 0U * P, 4U, 1U, 1U, 1U, 16U, 8U, 8U);
        vor(abLeaf + 1U * P, nextBLo + 0U * P, nextBLo + 0U * P, 4U, 1U, 1U, 1U, 16U, 8U, 8U);
        vor(abLeaf + 9U * P, nextALo + 4U * P, nextALo + 4U * P, 4U, 1U, 1U, 1U, 16U, 8U, 8U);
        vor(abLeaf + 8U * P, nextBLo + 4U * P, nextBLo + 4U * P, 4U, 1U, 1U, 1U, 16U, 8U, 8U);
        vor(abLeaf + 24U * P, nextAHi + 0U * P, nextAHi + 0U * P, 4U, 1U, 1U, 1U, 16U, 8U, 8U);
        vor(abLeaf + 25U * P, nextBHi + 0U * P, nextBHi + 0U * P, 4U, 1U, 1U, 1U, 16U, 8U, 8U);
        vor(abLeaf + 33U * P, nextAHi + 4U * P, nextAHi + 4U * P, 4U, 1U, 1U, 1U, 16U, 8U, 8U);
        vor(abLeaf + 32U * P, nextBHi + 4U * P, nextBHi + 4U * P, 4U, 1U, 1U, 1U, 16U, 8U, 8U);
        pipe_barrier(PIPE_V);

        // Wave 2: Phase D W2 + Next Expand W2 (direct swapped-parity leaf 6 & 7 writes, 0%-RR512)
        vsub(UbI16(work56, D_TT), UbI16(work56, D_TOR + 0U), UbI16(work56, D_TAND + 0U), 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(dst16 + 8U * P, UbI16(work56, D_TOR + 7U * PB), UbI16(work56, D_TAND + 7U * PB), 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(dst16 + 16U * P, UbI16(work56, D_TOR + 14U * PB), UbI16(work56, D_TAND + 14U * PB), 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(dst16 + 15U * P, UbI16(work56, D_TOR + 21U * PB), UbI16(work56, D_TAND + 21U * PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);

        vsub(abLeaf + 48U * P, UbI16(work56, E_TORA), UbI16(work56, E_TANDA), 4U, 1U, 1U, 1U, 16U, 8U, 8U);
        vsub(abLeaf + 57U * P, UbI16(work56, E_TORA + 4U * PB), UbI16(work56, E_TANDA + 4U * PB), 4U, 1U, 1U, 1U, 16U, 8U, 8U);
        vsub(abLeaf + 49U * P, UbI16(work56, E_TORB), UbI16(work56, E_TANDB), 4U, 1U, 1U, 1U, 16U, 8U, 8U);
        vsub(abLeaf + 56U * P, UbI16(work56, E_TORB + 4U * PB), UbI16(work56, E_TANDB + 4U * PB), 4U, 1U, 1U, 1U, 16U, 8U, 8U);
        pipe_barrier(PIPE_V);

        // Wave 3: Phase D W3 + Next Expand W3 (100% 0%-RR512)
        vor(UbI16(work56, D_TOR2 + 0U), UbI16(work56, D_TT), dst16 + 8U * P, 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(work56, D_TAND2 + 0U), UbI16(work56, D_TT), dst16 + 8U * P, 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(work56, D_TOR2 + 7U * PB), UbI16(work56, D_TT), dst16 + 16U * P, 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(work56, D_TAND2 + 7U * PB), UbI16(work56, D_TT), dst16 + 16U * P, 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(work56, D_TOR2 + 14U * PB), dst16 + 15U * P, UbI16(work56, M1 + 7U * PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(work56, D_TAND2 + 14U * PB), dst16 + 15U * P, UbI16(work56, M1 + 7U * PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);

        vor(UbI16(work56, E_OR + 0U), abLeaf + 0U * P, abLeaf + 9U * P, 4U, 1U, 1U, 1U, 8U, 16U, 16U);
        vand(UbI16(work56, E_AN + 0U), abLeaf + 0U * P, abLeaf + 9U * P, 4U, 1U, 1U, 1U, 8U, 16U, 16U);
        vor(UbI16(work56, E_OR + 1024U), abLeaf + 1U * P, abLeaf + 8U * P, 4U, 1U, 1U, 1U, 8U, 16U, 16U);
        vand(UbI16(work56, E_AN + 1024U), abLeaf + 1U * P, abLeaf + 8U * P, 4U, 1U, 1U, 1U, 8U, 16U, 16U);
        vor(UbI16(work56, E_OR + 2048U), abLeaf + 24U * P, abLeaf + 33U * P, 4U, 1U, 1U, 1U, 8U, 16U, 16U);
        vand(UbI16(work56, E_AN + 2048U), abLeaf + 24U * P, abLeaf + 33U * P, 4U, 1U, 1U, 1U, 8U, 16U, 16U);
        vor(UbI16(work56, E_OR + 3072U), abLeaf + 25U * P, abLeaf + 32U * P, 4U, 1U, 1U, 1U, 8U, 16U, 16U);
        vand(UbI16(work56, E_AN + 3072U), abLeaf + 25U * P, abLeaf + 32U * P, 4U, 1U, 1U, 1U, 8U, 16U, 16U);
        vor(UbI16(work56, E_OR + 4096U), abLeaf + 48U * P, abLeaf + 57U * P, 4U, 1U, 1U, 1U, 8U, 16U, 16U);
        vand(UbI16(work56, E_AN + 4096U), abLeaf + 48U * P, abLeaf + 57U * P, 4U, 1U, 1U, 1U, 8U, 16U, 16U);
        vor(UbI16(work56, E_OR + 5120U), abLeaf + 49U * P, abLeaf + 56U * P, 4U, 1U, 1U, 1U, 8U, 16U, 16U);
        vand(UbI16(work56, E_AN + 5120U), abLeaf + 49U * P, abLeaf + 56U * P, 4U, 1U, 1U, 1U, 8U, 16U, 16U);
        pipe_barrier(PIPE_V);

        // Wave 4: Phase D W4 + Next Expand W4 (0%-RR512)
        vsub(dst16 + 8U * P, UbI16(work56, D_TOR2 + 0U), UbI16(work56, D_TAND2 + 0U), 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(dst16 + 16U * P, UbI16(work56, D_TOR2 + 7U * PB), UbI16(work56, D_TAND2 + 7U * PB), 7U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(dst16 + 15U * P, UbI16(work56, D_TOR2 + 14U * PB), UbI16(work56, D_TAND2 + 14U * PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);

        vsub(abLeaf + 16U * P, UbI16(work56, E_OR + 0U), UbI16(work56, E_AN + 0U), 4U, 1U, 1U, 1U, 16U, 8U, 8U);
        vsub(abLeaf + 17U * P, UbI16(work56, E_OR + 1024U), UbI16(work56, E_AN + 1024U), 4U, 1U, 1U, 1U, 16U, 8U, 8U);
        vsub(abLeaf + 40U * P, UbI16(work56, E_OR + 2048U), UbI16(work56, E_AN + 2048U), 4U, 1U, 1U, 1U, 16U, 8U, 8U);
        vsub(abLeaf + 41U * P, UbI16(work56, E_OR + 3072U), UbI16(work56, E_AN + 3072U), 4U, 1U, 1U, 1U, 16U, 8U, 8U);
        vsub(abLeaf + 64U * P, UbI16(work56, E_OR + 4096U), UbI16(work56, E_AN + 4096U), 4U, 1U, 1U, 1U, 16U, 8U, 8U);
        vsub(abLeaf + 65U * P, UbI16(work56, E_OR + 5120U), UbI16(work56, E_AN + 5120U), 4U, 1U, 1U, 1U, 16U, 8U, 8U);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ static __attribute__((noinline)) void Mul32ToWork24(__ubuf__ int16_t* a32, __ubuf__ int16_t* b32,
    __ubuf__ uint8_t* workArena, __ubuf__ int16_t* dst32Out = nullptr, bool waitMte3 = false)
{
#if !(defined(ASCENDC_CPU_DEBUG) && ASCENDC_CPU_DEBUG == 1)
    workArena = reinterpret_cast<__ubuf__ uint8_t*>(98816U);
#endif
    constexpr uint32_t P = 128U, PB = 256U;
    constexpr uint32_t ASUM_LO = 18432U, ASUM_HI = 20736U, BSUM_LO = 23040U, BSUM_HI = 29440U;

    Mul16ExpandWithAsum(a32, b32, a32 + 16U * P, b32 + 16U * P,
        UbI16(workArena, ASUM_LO), UbI16(workArena, ASUM_HI),
        UbI16(workArena, BSUM_LO), UbI16(workArena, BSUM_HI), workArena);
    Sb4Fast9Leaves256B(workArena);
    Mul16CombineC(workArena);
    Mul16CombineDAndNextExpand<true>(UbI16(workArena, 26880U),
        UbI16(workArena, ASUM_LO), UbI16(workArena, ASUM_HI),
        UbI16(workArena, BSUM_LO), UbI16(workArena, BSUM_HI), workArena);

    Sb4Fast9Leaves256B(workArena);
    Mul16CombineC(workArena);
    Mul16CombineDAndNextExpand<false>(UbI16(workArena, 18432U),
        a32 + 16U * P, a32 + 24U * P, b32 + 16U * P, b32 + 24U * P, workArena);

    Sb4Fast9Leaves256B(workArena);
    Mul16CombineC(workArena);
    Mul16CombineD<false, true>(UbI16(workArena, 34816U), workArena);

    if (waitMte3) {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    }
    if ASCEND_IS_AIV {
        constexpr uint32_t M1 = 18432U, M0 = 26880U, M2 = 34816U, M2_HI = M2 + 17U * PB;
        constexpr uint32_t TOR = 4096U, TAND = 60160U;
        const uint32_t ttOff = (dst32Out != nullptr) ? 256U : 0U;
        __ubuf__ int16_t* const d32 = (dst32Out != nullptr) ? dst32Out : UbI16(workArena, 43264U);

        vor(d32 + 0U, UbI16(workArena, M0), UbI16(workArena, M0), 16U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(d32 + 47U * P, UbI16(workArena, M2 + 15U * PB), UbI16(workArena, M2 + 15U * PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(d32 + 48U * P, UbI16(workArena, M2_HI), UbI16(workArena, M2_HI), 15U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(workArena, TOR + 0U), UbI16(workArena, M0 + 16U * PB), UbI16(workArena, M2), 15U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(workArena, TAND + 0U), UbI16(workArena, M0 + 16U * PB), UbI16(workArena, M2), 15U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(workArena, TOR + 15U * PB), UbI16(workArena, M0), UbI16(workArena, M1), 15U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(workArena, TAND + 15U * PB), UbI16(workArena, M0), UbI16(workArena, M1), 15U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(workArena, TOR + 30U * PB), UbI16(workArena, M2_HI), UbI16(workArena, M1 + 16U * PB), 15U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(workArena, TAND + 30U * PB), UbI16(workArena, M2_HI), UbI16(workArena, M1 + 16U * PB), 15U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(workArena, TOR + 45U * PB), UbI16(workArena, M0 + 15U * PB), UbI16(workArena, M2 + 15U * PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(workArena, TAND + 45U * PB), UbI16(workArena, M0 + 15U * PB), UbI16(workArena, M2 + 15U * PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        vsub(UbI16(workArena, ttOff), UbI16(workArena, TOR + 0U), UbI16(workArena, TAND + 0U), 15U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(d32 + 16U * P, UbI16(workArena, TOR + 15U * PB), UbI16(workArena, TAND + 15U * PB), 15U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(d32 + 32U * P, UbI16(workArena, TOR + 30U * PB), UbI16(workArena, TAND + 30U * PB), 15U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(d32 + 31U * P, UbI16(workArena, TOR + 45U * PB), UbI16(workArena, TAND + 45U * PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        vor(UbI16(workArena, TOR + 0U), UbI16(workArena, ttOff), d32 + 16U * P, 15U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(workArena, TAND + 0U), UbI16(workArena, ttOff), d32 + 16U * P, 15U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(workArena, TOR + 15U * PB), UbI16(workArena, ttOff), d32 + 32U * P, 15U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(workArena, TAND + 15U * PB), UbI16(workArena, ttOff), d32 + 32U * P, 15U, 1U, 1U, 1U, 8U, 8U, 8U);
        vor(UbI16(workArena, TOR + 30U * PB), d32 + 31U * P, UbI16(workArena, M1 + 15U * PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        vand(UbI16(workArena, TAND + 30U * PB), d32 + 31U * P, UbI16(workArena, M1 + 15U * PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);

        vsub(d32 + 16U * P, UbI16(workArena, TOR + 0U), UbI16(workArena, TAND + 0U), 15U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(d32 + 32U * P, UbI16(workArena, TOR + 15U * PB), UbI16(workArena, TAND + 15U * PB), 15U, 1U, 1U, 1U, 8U, 8U, 8U);
        vsub(d32 + 31U * P, UbI16(workArena, TOR + 30U * PB), UbI16(workArena, TAND + 30U * PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ inline void InitSwarMasks2048(__ubuf__ int16_t* swarMasks)
{
    RawInitDualMask16(swarMasks + 0U * 256U, 0x00FFU);
    RawInitDualMask16(swarMasks + 1U * 256U, 0xFF00U);
    RawInitDualMask16(swarMasks + 2U * 256U, 0x0F0FU);
    RawInitDualMask16(swarMasks + 3U * 256U, 0xF0F0U);
    RawInitDualMask16(swarMasks + 4U * 256U, 0x3333U);
    RawInitDualMask16(swarMasks + 5U * 256U, 0xCCCCU);
    RawInitDualMask16(swarMasks + 6U * 256U, 0x5555U);
    RawInitDualMask16(swarMasks + 7U * 256U, 0xAAAAU);
}

// Full 2048-row tiles advance round-robin through GM. The remaining rows
// are split in 32-byte transactions, so all cores get nearly the same tail.
struct MulTilePlacement {
    uint32_t origin, pitch, bulkRows, tailBase;
    __aicore__ inline uint32_t GmRow(uint32_t logical) const {
        return logical < bulkRows ? origin + (logical / 2048U) * pitch + (logical % 2048U)
                                  : tailBase + (logical - bulkRows);
    }
};

template <typename TilingT>
__aicore__ inline void RunK128Mul2048(GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR cAddr, const TilingT& td)
{
    constexpr uint32_t TILE_ROWS = 2048U;
    const uint32_t block = static_cast<uint32_t>(GetBlockIdx());
    MulTilePlacement place{};
    uint32_t coreRows = 0U;
    if (td.n >= 8192) {
        const uint32_t n = static_cast<uint32_t>(td.n);
        const uint32_t cores = static_cast<uint32_t>(GetBlockNum());
        const uint32_t pitch = cores * TILE_ROWS;
        const uint32_t common = n / pitch;
        const uint32_t residual = n - common * pitch;
        const uint32_t pairs = residual >> 1U, q = pairs / cores, extra = pairs - q * cores;
        const uint32_t prefix = 2U * (q * block + (block < extra ? block : extra));
        const uint32_t tailRows = 2U * (q + (block < extra ? 1U : 0U)) +
                                 (block + 1U == cores ? residual % 2U : 0U);
        place.origin = block * TILE_ROWS; place.pitch = pitch; place.bulkRows = common * TILE_ROWS;
        place.tailBase = common * pitch + prefix;
        coreRows = place.bulkRows + tailRows;
    } else {
        const int64_t start = static_cast<int64_t>(block) * td.rowsPerCore;
        if (start >= td.n) return;
        place.tailBase = static_cast<uint32_t>(start);
        const int64_t left = td.n - start;
        coreRows = static_cast<uint32_t>(left < td.rowsPerCore ? left : td.rowsPerCore);
    }
    if (coreRows == 0U) return;
    constexpr uint32_t PB = 256U;
    constexpr uint32_t TOTAL_UB = UB_SAFE_LIMIT; // 188,416 B
    UbArena<TOTAL_UB> arena;
    __ubuf__ uint8_t* const ub = arena.GetPtrScalar();

    // Persistent 0%-RR 3-partition UB layout (all arithmetic offset-based from `ub` -> 0 register spills)
    constexpr uint32_t CLO = 0U, ALO = 32768U, BLO = 49152U, AHI = 65792U, BHI = 82176U;
    constexpr uint32_t W_BASE = 98816U, HLO = 172032U;
    constexpr uint32_t COL_BUF = W_BASE + 0U;
    constexpr uint32_t SWAR_MASKS = W_BASE + 66560U;

    constexpr uint32_t TOR0 = W_BASE + 0U, TAND0 = W_BASE + 8448U, TOR1 = W_BASE + 16896U, TAND1 = W_BASE + 25344U;
    constexpr uint32_t TMID = W_BASE + 34048U, DST32 = W_BASE + 43264U, TOR2 = W_BASE + 59392U, TAND2 = W_BASE + 60160U;

    constexpr uint32_t VA_RAWA = W_BASE + 72704U;
    constexpr uint32_t VA_RAWB = VA_RAWA + 32U;
    constexpr uint32_t VA_COL  = VA_RAWA + 64U;
    constexpr uint32_t VA_RAWC = VA_RAWA + 96U;
    static_assert(VA_RAWC + 32U <= HLO, "RunK128Mul2048 VA overflow");
    static_assert(HLO + 16384U <= UB_SAFE_LIMIT, "RunK128Mul2048 HLO overflow");

    __gm__ uint8_t* const gmA = reinterpret_cast<__gm__ uint8_t*>(aAddr);
    __gm__ uint8_t* const gmB = reinterpret_cast<__gm__ uint8_t*>(bAddr);
    __gm__ uint8_t* gmC = reinterpret_cast<__gm__ uint8_t*>(cAddr);
    if (td.n >= (1LL << 17)) {
        GlobalTensor<uint8_t> output;
        output.SetGlobalBuffer(gmC, static_cast<uint32_t>(td.n) * 16U);
        output.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        gmC = const_cast<__gm__ uint8_t*>(output.GetPhyAddr());
    }

    const uint32_t tail = static_cast<uint32_t>(coreRows % TILE_ROWS);
    const uint32_t numFullTiles = (tail > 1024U || tail == 0U)
        ? static_cast<uint32_t>((coreRows + TILE_ROWS - 1U) / TILE_ROWS)
        : static_cast<uint32_t>(coreRows / TILE_ROWS);

    if (numFullTiles > 0U) {
        const uint32_t cur0 = static_cast<uint32_t>((coreRows < TILE_ROWS) ? coreRows : TILE_ROWS);
        LoadBytesRaw(ub + AHI, gmA + place.GmRow(0U) * 16U, cur0 * 16U);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        LoadBytesRaw(ub + ALO, gmB + place.GmRow(0U) * 16U, cur0 * 16U);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        SetFullMask16();

        InitSwarMasks2048(UbI16(ub, SWAR_MASKS));
        BuildRawVaTable(UbU64(ub, VA_RAWA), UbU16(ub, AHI));
        BuildRawVaTable(UbU64(ub, VA_RAWB), UbU16(ub, ALO));
        BuildColVaTable(UbU64(ub, VA_COL), UbU16(ub, COL_BUF), TILE_ROWS, TILE_ROWS / 2U);
        BuildRawVaTable(UbU64(ub, VA_RAWC), UbU16(ub, CLO));
        SetFlag<HardEvent::S_V>(EVENT_ID3);
        WaitFlag<HardEvent::S_V>(EVENT_ID3);
        RawBarV();
    } else {
        SetFullMask16();
    }

    for (uint32_t t = 0U; t < numFullTiles; ++t) {
        const int64_t off = static_cast<int64_t>(t) * TILE_ROWS;
        const uint32_t cur = static_cast<uint32_t>((coreRows - off < TILE_ROWS) ? (coreRows - off) : TILE_ROWS);
        const uint32_t nextCur = (t + 1U < numFullTiles)
            ? static_cast<uint32_t>((coreRows - (off + TILE_ROWS) < TILE_ROWS) ? (coreRows - (off + TILE_ROWS)) : TILE_ROWS)
            : 0U;

        // 1. Transpose A -> (HLO, AHI) and B -> (BLO, BHI), copy HLO -> ALO (128v full SWAR)
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        RawVnchwconvB16Va(UbU64(ub, VA_COL), UbU64(ub, VA_RAWA), 64U, 1U, 16U);
        SwarBitTranspose16Full128(UbU16(ub, HLO), UbU16(ub, COL_BUF + 16384U), UbU16(ub, COL_BUF), UbI16(ub, SWAR_MASKS),
            UbU16(ub, 65536U), UbU16(ub, 82176U), UbU16(ub, W_BASE + 32768U), UbU16(ub, W_BASE + 49408U));
        RawCopyVecs(UbI16(ub, AHI), UbI16(ub, COL_BUF + 16384U), 64U);
        RawBarV();

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        RawVnchwconvB16Va(UbU64(ub, VA_COL), UbU64(ub, VA_RAWB), 64U, 1U, 16U);
        SwarBitTranspose16Full128(UbU16(ub, BLO), UbU16(ub, COL_BUF + 16384U), UbU16(ub, COL_BUF), UbI16(ub, SWAR_MASKS),
            UbU16(ub, ALO), UbU16(ub, BHI), UbU16(ub, W_BASE + 32768U), UbU16(ub, W_BASE + 49408U));
        RawCopyVecs(UbI16(ub, BHI), UbI16(ub, COL_BUF + 16384U), 64U);
        RawCopyVecs(UbI16(ub, ALO), UbI16(ub, HLO), 64U);
        RawBarV();

        // 2. M2 = Mul64(AHI, BHI) -> CLO[0..62] and CLO[64..126] (overlap MTE3_V wait with first Mul32)
        Mul32ToWork24(UbI16(ub, AHI), UbI16(ub, BHI), ub + W_BASE, UbI16(ub, CLO), (t > 0U));
        Mul32ToWork24(UbI16(ub, AHI + 32U * PB), UbI16(ub, BHI + 32U * PB), ub + W_BASE, UbI16(ub, CLO + 64U * PB), false);

        RawXorPairVecs(UbI16(ub, HLO), UbI16(ub, AHI), UbI16(ub, AHI + 32U * PB),
            UbI16(ub, HLO + 32U * PB), UbI16(ub, BHI), UbI16(ub, BHI + 32U * PB),
            UbI16(ub, TOR0), UbI16(ub, TAND0), UbI16(ub, TOR1), UbI16(ub, TAND1), 32U);
        Mul32ToWork24(UbI16(ub, HLO), UbI16(ub, HLO + 32U * PB), ub + W_BASE);

        if ASCEND_IS_AIV {
            constexpr uint32_t CT = W_BASE + 0U, CU = W_BASE + 8448U, CV = W_BASE + 16640U;
            constexpr uint32_t KOR = W_BASE + 24576U, KAND = W_BASE + 33024U, KOR2 = W_BASE + 59648U;

            vor(UbI16(ub, KOR), UbI16(ub, CLO + 32U * PB), UbI16(ub, CLO + 64U * PB), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, KAND), UbI16(ub, CLO + 32U * PB), UbI16(ub, CLO + 64U * PB), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, KOR2), UbI16(ub, CLO), UbI16(ub, DST32), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, HLO), UbI16(ub, CLO), UbI16(ub, DST32), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, CV), UbI16(ub, CLO + 96U * PB), UbI16(ub, DST32 + 32U * PB), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, HLO + 8448U), UbI16(ub, CLO + 96U * PB), UbI16(ub, DST32 + 32U * PB), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, W_BASE + 67840U), UbI16(ub, CLO + 31U * PB), UbI16(ub, CLO + 95U * PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, W_BASE + 68096U), UbI16(ub, CLO + 31U * PB), UbI16(ub, CLO + 95U * PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);

            vsub(UbI16(ub, CT), UbI16(ub, KOR), UbI16(ub, KAND), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, CU), UbI16(ub, KOR2), UbI16(ub, HLO), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, DST32), UbI16(ub, CV), UbI16(ub, HLO + 8448U), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, CLO + 63U * PB), UbI16(ub, W_BASE + 67840U), UbI16(ub, W_BASE + 68096U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);

            vor(UbI16(ub, KOR), UbI16(ub, CT), UbI16(ub, CU), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, KAND), UbI16(ub, CT), UbI16(ub, CU), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, KOR2), UbI16(ub, CT), UbI16(ub, DST32), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, HLO), UbI16(ub, CT), UbI16(ub, DST32), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, W_BASE + 67584U), UbI16(ub, CLO + 63U * PB), UbI16(ub, DST32 + 31U * PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, W_BASE + 67840U), UbI16(ub, CLO + 63U * PB), UbI16(ub, DST32 + 31U * PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);

            vsub(UbI16(ub, CLO + 32U * PB), UbI16(ub, KOR), UbI16(ub, KAND), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, CLO + 64U * PB), UbI16(ub, KOR2), UbI16(ub, HLO), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, CLO + 63U * PB), UbI16(ub, W_BASE + 67584U), UbI16(ub, W_BASE + 67840U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);

            // Fold M2 into CLO[64..127] + HLO[0..63] and 4-tap reduce H[0..62] in 6 BARs, 0 copies, 0%-RR
            constexpr uint32_t H = CLO + 64U * PB;
            constexpr uint32_t S2_OR0 = W_BASE + 0U, S2_AN0 = W_BASE + 16640U;
            constexpr uint32_t S2_OR1 = W_BASE + 32768U, S2_AN1 = W_BASE + 49408U;
            constexpr uint32_t S2_HW = W_BASE + 65792U, S2_WO = W_BASE + 67584U, S2_WA = W_BASE + 67840U;

            vor(UbI16(ub, HLO + 63U * PB), UbI16(ub, CLO + 63U * PB), UbI16(ub, CLO + 63U * PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, S2_OR0), UbI16(ub, CLO), UbI16(ub, H), 63U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, S2_AN0), UbI16(ub, CLO), UbI16(ub, H), 63U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, S2_OR1), UbI16(ub, H), UbI16(ub, H + 1U * PB), 62U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, S2_AN1), UbI16(ub, H), UbI16(ub, H + 1U * PB), 62U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, S2_WO), UbI16(ub, H + 57U * PB), UbI16(ub, H + 62U * PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, S2_WA), UbI16(ub, H + 57U * PB), UbI16(ub, H + 62U * PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, S2_HW + 1U * PB), UbI16(ub, H + 58U * PB), UbI16(ub, H + 58U * PB), 5U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);

            vsub(UbI16(ub, HLO), UbI16(ub, S2_OR0), UbI16(ub, S2_AN0), 63U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, CLO + 2U * PB), UbI16(ub, S2_OR1), UbI16(ub, S2_AN1), 62U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, CLO + 1U * PB), UbI16(ub, H), UbI16(ub, H), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, S2_HW), UbI16(ub, S2_WO), UbI16(ub, S2_WA), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);

            vor(UbI16(ub, S2_OR0), UbI16(ub, CLO + 7U * PB), UbI16(ub, H), 57U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, S2_AN0), UbI16(ub, CLO + 7U * PB), UbI16(ub, H), 57U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, S2_OR1), UbI16(ub, HLO + 1U * PB), UbI16(ub, CLO + 1U * PB), 6U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, S2_AN1), UbI16(ub, HLO + 1U * PB), UbI16(ub, CLO + 1U * PB), 6U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);

            vsub(UbI16(ub, CLO + 6U * PB), UbI16(ub, S2_OR0), UbI16(ub, S2_AN0), 57U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, CLO + 64U * PB), UbI16(ub, HLO), UbI16(ub, HLO), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, CLO + 65U * PB), UbI16(ub, S2_OR1), UbI16(ub, S2_AN1), 6U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);

            vor(UbI16(ub, S2_OR0), UbI16(ub, HLO + 7U * PB), UbI16(ub, CLO + 6U * PB), 57U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, S2_AN0), UbI16(ub, HLO + 7U * PB), UbI16(ub, CLO + 6U * PB), 57U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, S2_OR1), UbI16(ub, HLO), UbI16(ub, S2_HW), 6U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, S2_AN1), UbI16(ub, HLO), UbI16(ub, S2_HW), 6U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);

            vsub(UbI16(ub, CLO + 71U * PB), UbI16(ub, S2_OR0), UbI16(ub, S2_AN0), 57U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, HLO), UbI16(ub, S2_OR1), UbI16(ub, S2_AN1), 6U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
        }

        // 3. Compute aSum = ALO ^ AHI -> AHI, bSum = BLO ^ BHI -> BHI (single 64-vec batch)
        RawXorPairVecs(UbI16(ub, AHI), UbI16(ub, ALO), UbI16(ub, AHI), UbI16(ub, BHI), UbI16(ub, BLO), UbI16(ub, BHI),
            UbI16(ub, W_BASE + 0U), UbI16(ub, W_BASE + 16640U),
            UbI16(ub, W_BASE + 33280U), UbI16(ub, W_BASE + 49920U), 64U);

        // 4. M0 = Mul64(ALO, BLO) -> direct acc into CLO[0..127] + HLO[0..63] (with M0 fold + aMid/bMid overlapped)
        Mul32ToWork24(UbI16(ub, ALO), UbI16(ub, BLO), ub + W_BASE);
        if ASCEND_IS_AIV {
            RawCopyVecs(UbI16(ub, CLO), UbI16(ub, DST32), 32U);
            RawCopyVecs(UbI16(ub, CLO + 63U * PB), UbI16(ub, DST32 + 31U * PB), 1U);
            vor(UbI16(ub, TOR0), UbI16(ub, DST32), UbI16(ub, DST32 + 32U * PB), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, TAND0), UbI16(ub, DST32), UbI16(ub, DST32 + 32U * PB), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, TOR1), UbI16(ub, HLO), UbI16(ub, DST32 + 32U * PB), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, TAND1), UbI16(ub, HLO), UbI16(ub, DST32 + 32U * PB), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, TOR2), UbI16(ub, CLO + 95U * PB), UbI16(ub, DST32 + 31U * PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, TAND2), UbI16(ub, CLO + 95U * PB), UbI16(ub, DST32 + 31U * PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
            vsub(UbI16(ub, CLO + 32U * PB), UbI16(ub, TOR0), UbI16(ub, TAND0), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, HLO), UbI16(ub, TOR1), UbI16(ub, TAND1), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, CLO + 95U * PB), UbI16(ub, TOR2), UbI16(ub, TAND2), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
            vor(UbI16(ub, TOR0), UbI16(ub, CLO + 64U * PB), UbI16(ub, CLO + 32U * PB), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, TAND0), UbI16(ub, CLO + 64U * PB), UbI16(ub, CLO + 32U * PB), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, TOR1), UbI16(ub, ALO), UbI16(ub, ALO + 32U * PB), 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, TAND1), UbI16(ub, ALO), UbI16(ub, ALO + 32U * PB), 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, DST32), UbI16(ub, BLO), UbI16(ub, BLO + 32U * PB), 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, W_BASE + 51712U), UbI16(ub, BLO), UbI16(ub, BLO + 32U * PB), 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
            vsub(UbI16(ub, CLO + 64U * PB), UbI16(ub, TOR0), UbI16(ub, TAND0), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, ALO), UbI16(ub, TOR1), UbI16(ub, TAND1), 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, BLO), UbI16(ub, DST32), UbI16(ub, W_BASE + 51712U), 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
        }

        Mul32ToWork24(UbI16(ub, ALO), UbI16(ub, BLO), ub + W_BASE);
        if ASCEND_IS_AIV {
            vor(UbI16(ub, TOR0), UbI16(ub, CLO + 32U * PB), UbI16(ub, DST32), 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, TAND0), UbI16(ub, CLO + 32U * PB), UbI16(ub, DST32), 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, TOR1), UbI16(ub, CLO + 64U * PB), UbI16(ub, DST32 + 32U * PB), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, TAND1), UbI16(ub, CLO + 64U * PB), UbI16(ub, DST32 + 32U * PB), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, ALO), UbI16(ub, HLO), UbI16(ub, DST32 + 32U * PB), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, BLO + 256U), UbI16(ub, HLO), UbI16(ub, DST32 + 32U * PB), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
            vsub(UbI16(ub, CLO + 32U * PB), UbI16(ub, TOR0), UbI16(ub, TAND0), 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, CLO + 64U * PB), UbI16(ub, TOR1), UbI16(ub, TAND1), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, HLO), UbI16(ub, ALO), UbI16(ub, BLO + 256U), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
        }

        Mul32ToWork24(UbI16(ub, ALO + 32U * PB), UbI16(ub, BLO + 32U * PB), ub + W_BASE);
        if (t + 1U < numFullTiles) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            LoadBytesRaw(ub + ALO, gmB + place.GmRow(static_cast<uint32_t>(off) + TILE_ROWS) * 16U, nextCur * 16U);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }
        if ASCEND_IS_AIV {
            constexpr uint32_t FOLD_OR = W_BASE + 43264U, FOLD_AN = W_BASE + 51712U;
            vor(UbI16(ub, TOR0), UbI16(ub, DST32), UbI16(ub, DST32 + 32U * PB), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, TAND0), UbI16(ub, DST32), UbI16(ub, DST32 + 32U * PB), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, TOR1), UbI16(ub, CLO + 32U * PB), UbI16(ub, DST32), 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, TAND1), UbI16(ub, CLO + 32U * PB), UbI16(ub, DST32), 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, TOR2), UbI16(ub, CLO + 95U * PB), UbI16(ub, DST32 + 31U * PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, TAND2), UbI16(ub, CLO + 95U * PB), UbI16(ub, DST32 + 31U * PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, TOR2 + PB), UbI16(ub, HLO + 31U * PB), UbI16(ub, DST32 + 31U * PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, TAND2 + PB), UbI16(ub, HLO + 31U * PB), UbI16(ub, DST32 + 31U * PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
            vsub(UbI16(ub, TMID), UbI16(ub, TOR0), UbI16(ub, TAND0), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, CLO + 32U * PB), UbI16(ub, TOR1), UbI16(ub, TAND1), 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, CLO + 95U * PB), UbI16(ub, TOR2), UbI16(ub, TAND2), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, HLO + 31U * PB), UbI16(ub, TOR2 + PB), UbI16(ub, TAND2 + PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, TOR0), UbI16(ub, CLO + 96U * PB), UbI16(ub, DST32 + 32U * PB), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, TAND0), UbI16(ub, CLO + 96U * PB), UbI16(ub, DST32 + 32U * PB), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, TOR1), UbI16(ub, HLO + 32U * PB), UbI16(ub, DST32 + 32U * PB), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, TAND1), UbI16(ub, HLO + 32U * PB), UbI16(ub, DST32 + 32U * PB), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
            vsub(UbI16(ub, CLO + 96U * PB), UbI16(ub, TOR0), UbI16(ub, TAND0), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, HLO + 32U * PB), UbI16(ub, TOR1), UbI16(ub, TAND1), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, TOR0), UbI16(ub, CLO + 64U * PB), UbI16(ub, TMID), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, TAND0), UbI16(ub, CLO + 64U * PB), UbI16(ub, TMID), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, TOR1), UbI16(ub, HLO), UbI16(ub, TMID), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, TAND1), UbI16(ub, HLO), UbI16(ub, TMID), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, FOLD_OR), UbI16(ub, CLO + 96U * PB), UbI16(ub, CLO + 32U * PB), 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, FOLD_AN), UbI16(ub, CLO + 96U * PB), UbI16(ub, CLO + 32U * PB), 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
            vsub(UbI16(ub, CLO + 64U * PB), UbI16(ub, TOR0), UbI16(ub, TAND0), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, HLO), UbI16(ub, TOR1), UbI16(ub, TAND1), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, CLO + 96U * PB), UbI16(ub, FOLD_OR), UbI16(ub, FOLD_AN), 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
        }

        // 5. M1 = Mul64(aSum, bSum) (in AHI, BHI) -> direct acc into CLO[64..127] + HLO[0..62]
        Mul32ToWork24(UbI16(ub, AHI), UbI16(ub, BHI), ub + W_BASE);
        if ASCEND_IS_AIV {
            vor(UbI16(ub, TOR0), UbI16(ub, DST32), UbI16(ub, DST32 + 32U * PB), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, TAND0), UbI16(ub, DST32), UbI16(ub, DST32 + 32U * PB), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, TOR1), UbI16(ub, CLO + 64U * PB), UbI16(ub, DST32), 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, TAND1), UbI16(ub, CLO + 64U * PB), UbI16(ub, DST32), 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, W_BASE + 67584U), UbI16(ub, CLO + 127U * PB), UbI16(ub, DST32 + 31U * PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, W_BASE + 67840U), UbI16(ub, CLO + 127U * PB), UbI16(ub, DST32 + 31U * PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, W_BASE + 34048U), UbI16(ub, HLO), UbI16(ub, DST32 + 32U * PB), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, W_BASE + 59392U), UbI16(ub, HLO), UbI16(ub, DST32 + 32U * PB), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
            vsub(UbI16(ub, HLO), UbI16(ub, W_BASE + 34048U), UbI16(ub, W_BASE + 59392U), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, DST32), UbI16(ub, TOR0), UbI16(ub, TAND0), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, CLO + 64U * PB), UbI16(ub, TOR1), UbI16(ub, TAND1), 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, CLO + 127U * PB), UbI16(ub, W_BASE + 67584U), UbI16(ub, W_BASE + 67840U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
            vor(UbI16(ub, TOR0), UbI16(ub, CLO + 96U * PB), UbI16(ub, DST32), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, TAND0), UbI16(ub, CLO + 96U * PB), UbI16(ub, DST32), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, TOR1), UbI16(ub, AHI), UbI16(ub, AHI + 32U * PB), 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, TAND1), UbI16(ub, AHI), UbI16(ub, AHI + 32U * PB), 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, W_BASE + 51456U), UbI16(ub, BHI), UbI16(ub, BHI + 32U * PB), 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, W_BASE + 59648U), UbI16(ub, BHI), UbI16(ub, BHI + 32U * PB), 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
            vsub(UbI16(ub, CLO + 96U * PB), UbI16(ub, TOR0), UbI16(ub, TAND0), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, AHI), UbI16(ub, TOR1), UbI16(ub, TAND1), 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, BHI), UbI16(ub, W_BASE + 51456U), UbI16(ub, W_BASE + 59648U), 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
        }

        Mul32ToWork24(UbI16(ub, AHI), UbI16(ub, BHI), ub + W_BASE);
        if ASCEND_IS_AIV {
            vor(UbI16(ub, TOR0), UbI16(ub, CLO + 96U * PB), UbI16(ub, DST32), 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, TAND0), UbI16(ub, CLO + 96U * PB), UbI16(ub, DST32), 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, TOR1), UbI16(ub, HLO), UbI16(ub, DST32 + 32U * PB), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, TAND1), UbI16(ub, HLO), UbI16(ub, DST32 + 32U * PB), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
            vsub(UbI16(ub, CLO + 96U * PB), UbI16(ub, TOR0), UbI16(ub, TAND0), 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, HLO), UbI16(ub, TOR1), UbI16(ub, TAND1), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
        }

        Mul32ToWork24(UbI16(ub, AHI + 32U * PB), UbI16(ub, BHI + 32U * PB), ub + W_BASE);
        if ASCEND_IS_AIV {
            vor(UbI16(ub, TOR0), UbI16(ub, DST32), UbI16(ub, DST32 + 32U * PB), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, TAND0), UbI16(ub, DST32), UbI16(ub, DST32 + 32U * PB), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, TOR1), UbI16(ub, CLO + 96U * PB), UbI16(ub, DST32), 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, TAND1), UbI16(ub, CLO + 96U * PB), UbI16(ub, DST32), 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, AHI), UbI16(ub, HLO + 31U * PB), UbI16(ub, DST32 + 31U * PB), 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, BHI + 256U), UbI16(ub, HLO + 31U * PB), UbI16(ub, DST32 + 31U * PB), 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
            vsub(UbI16(ub, TMID), UbI16(ub, TOR0), UbI16(ub, TAND0), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, CLO + 96U * PB), UbI16(ub, TOR1), UbI16(ub, TAND1), 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, HLO + 31U * PB), UbI16(ub, AHI), UbI16(ub, BHI + 256U), 32U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
            vor(UbI16(ub, TOR0), UbI16(ub, HLO), UbI16(ub, TMID), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, TAND0), UbI16(ub, HLO), UbI16(ub, TMID), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
            vsub(UbI16(ub, HLO), UbI16(ub, TOR0), UbI16(ub, TAND0), 31U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);

            // 6. Final 6-BAR 0%-RR 4-tap reduce HLO[0..63] into CLO taps {0, 1, 2, 7}
            constexpr uint32_t T01 = W_BASE + 0U, R_OR = W_BASE + 16896U, R_AN = W_BASE + 35584U, T27 = W_BASE + 54016U;
            vor(UbI16(ub, T01), UbI16(ub, HLO), UbI16(ub, HLO), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, T01 + 64U * PB), UbI16(ub, HLO + 63U * PB), UbI16(ub, HLO + 63U * PB), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, T27), UbI16(ub, HLO), UbI16(ub, HLO), 5U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, T27 + 64U * PB), UbI16(ub, HLO + 59U * PB), UbI16(ub, HLO + 59U * PB), 5U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, R_OR), UbI16(ub, HLO + 1U * PB), UbI16(ub, HLO), 63U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, R_AN), UbI16(ub, HLO + 1U * PB), UbI16(ub, HLO), 63U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, 65536U), UbI16(ub, HLO + 5U * PB), UbI16(ub, HLO), 59U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, BHI), UbI16(ub, HLO + 5U * PB), UbI16(ub, HLO), 59U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);

            vsub(UbI16(ub, T01 + 1U * PB), UbI16(ub, R_OR), UbI16(ub, R_AN), 63U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, T27 + 5U * PB), UbI16(ub, 65536U), UbI16(ub, BHI), 59U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);

            vor(UbI16(ub, R_OR), UbI16(ub, T01 + 2U * PB), UbI16(ub, T27), 63U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, R_AN), UbI16(ub, T01 + 2U * PB), UbI16(ub, T27), 63U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, R_OR + 63U * PB), UbI16(ub, CLO), UbI16(ub, T01), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, R_AN + 63U * PB), UbI16(ub, CLO), UbI16(ub, T01), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            vor(UbI16(ub, R_OR + 65U * PB), UbI16(ub, CLO + 65U * PB), UbI16(ub, T27 + 63U * PB), 6U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, R_AN + 65U * PB), UbI16(ub, CLO + 65U * PB), UbI16(ub, T27 + 63U * PB), 6U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);

            vsub(UbI16(ub, T27), UbI16(ub, R_OR), UbI16(ub, R_AN), 63U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, CLO), UbI16(ub, R_OR + 63U * PB), UbI16(ub, R_AN + 63U * PB), 2U, 1U, 1U, 1U, 8U, 8U, 8U);
            vsub(UbI16(ub, CLO + 65U * PB), UbI16(ub, R_OR + 65U * PB), UbI16(ub, R_AN + 65U * PB), 6U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);

            vor(UbI16(ub, R_OR), UbI16(ub, CLO + 2U * PB), UbI16(ub, T27), 63U, 1U, 1U, 1U, 8U, 8U, 8U);
            vand(UbI16(ub, R_AN), UbI16(ub, CLO + 2U * PB), UbI16(ub, T27), 63U, 1U, 1U, 1U, 8U, 8U, 8U);
            pipe_barrier(PIPE_V);
            vsub(UbI16(ub, CLO + 2U * PB), UbI16(ub, R_OR), UbI16(ub, R_AN), 63U, 1U, 1U, 1U, 8U, 8U, 8U);
            InitSwarMasks2048(UbI16(ub, SWAR_MASKS));
            pipe_barrier(PIPE_V);
        }

        // 7. Inverse transpose CLO -> COL_BUF -> CLO (128v full SWAR) + overlapped gmA prefetch & StoreBytes
        SwarBitTranspose16Full128(UbU16(ub, COL_BUF), UbU16(ub, COL_BUF + 16384U), UbU16(ub, CLO), UbI16(ub, SWAR_MASKS),
            UbU16(ub, 65536U), UbU16(ub, 82176U), UbU16(ub, W_BASE + 32768U), UbU16(ub, W_BASE + 49408U));
        if (t + 1U < numFullTiles) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            LoadBytesRaw(ub + AHI, gmA + place.GmRow(static_cast<uint32_t>(off) + TILE_ROWS) * 16U, nextCur * 16U);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        RawVnchwconvB16Va(UbU64(ub, VA_RAWC), UbU64(ub, VA_COL), 64U, 16U, 1U);

        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        StoreBytesRaw(gmC + place.GmRow(static_cast<uint32_t>(off)) * 16U, ub, cur * 16U);
        if ((t + 1U < numFullTiles) || (tail > 64U && tail <= 1024U)) {
            SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
        }
    }

    if (tail > 64U && tail <= 1024U) {
        if (numFullTiles > 0U) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
            SetFlag<HardEvent::V_S>(EVENT_ID3);
            WaitFlag<HardEvent::V_S>(EVENT_ID3);
        }
        const int64_t tOff = static_cast<int64_t>(numFullTiles) * static_cast<int64_t>(TILE_ROWS);
        RunK128MulSmallTailRange(gmA, gmB, gmC, place.GmRow(static_cast<uint32_t>(tOff)), static_cast<uint32_t>(coreRows - tOff), ub, numFullTiles > 0U);
    } else if (tail > 0U && tail <= 64U) {
        if (numFullTiles > 0U) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
            SetFlag<HardEvent::V_S>(EVENT_ID3);
            WaitFlag<HardEvent::V_S>(EVENT_ID3);
        }
        const int64_t tOff = static_cast<int64_t>(numFullTiles) * static_cast<int64_t>(TILE_ROWS);
        RunK128MulSmallTailRange(gmA, gmB, gmC, place.GmRow(static_cast<uint32_t>(tOff)), static_cast<uint32_t>(coreRows - tOff), ub, false);
    }
}

} // namespace NsGf2kMulSquare

#endif


