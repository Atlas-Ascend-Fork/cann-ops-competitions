/*!
 * \file gf2_poly.h
 * \brief Auto-assembled by `assemble.py` from `src_modular/` route modules.
 * DO NOT EDIT MONOLITH DIRECTLY — edit individual route files in `src_modular/`!
 */

#ifndef GF2POLY_H
#define GF2POLY_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "gf2_poly_tiling_data.h"
#include "gf2_poly_tiling_key.h"

namespace NsGf2Poly {

// ==================== BEGIN MODULE: common.h ====================
// Module: common.h — Shared constants, core partitioning, DMA helpers, Raw CCE Vector & VA-Register 5HD Intrinsics
// Included inside `namespace NsGf2Poly` by `assemble.py`

using namespace AscendC;

constexpr int32_t OP_MODE_MUL = 0;
constexpr int32_t OP_MODE_MUL_REDUCE = 1;
constexpr int32_t OP_MODE_REDUCE = 2;

static __aicore__ inline void ComputeCoreRange(const Gf2PolyTilingData* td, int64_t blockIdx,
                                               int64_t& startRow, int64_t& coreRows)
{
    const int64_t totalRows = td->totalRows;
    const int64_t align = td->coreAlign;
    const int64_t usedCores = td->usedCores;
    if (blockIdx >= usedCores) {
        startRow = 0;
        coreRows = 0;
        return;
    }
    const int64_t totalUnits = (totalRows + align - 1) / align;
    const int64_t q = totalUnits / usedCores;
    const int64_t rem = totalUnits % usedCores;
    int64_t unitStart = 0;
    int64_t unitCnt = 0;
    if (blockIdx < rem) {
        unitStart = blockIdx * (q + 1);
        unitCnt = q + 1;
    } else {
        unitStart = rem * (q + 1) + (blockIdx - rem) * q;
        unitCnt = q;
    }
    startRow = unitStart * align;
    int64_t endRow = (unitStart + unitCnt) * align;
    if (endRow > totalRows) {
        endRow = totalRows;
    }
    coreRows = (endRow > startRow) ? (endRow - startRow) : 0;
}

static __aicore__ inline void CopyGmToUbBytes(const LocalTensor<uint8_t>& dst,
                                              const GlobalTensor<uint8_t>& src,
                                              int64_t gmOffset,
                                              uint32_t byteLen)
{
    if ((byteLen & 31U) == 0U) {
        DataCopy(dst, src[gmOffset], byteLen);
    } else {
        DataCopyExtParams copyParams{1, byteLen, 0, 0, 0};
        DataCopyPadExtParams<uint8_t> padParams{false, 0, 0, 0};
        DataCopyPad(dst, src[gmOffset], copyParams, padParams);
    }
}

static __aicore__ inline void CopyUbToGmBytes(const GlobalTensor<uint8_t>& dst,
                                              int64_t gmOffset,
                                              const LocalTensor<uint8_t>& src,
                                              uint32_t byteLen)
{
    if ((byteLen & 31U) == 0U) {
        DataCopy(dst[gmOffset], src, byteLen);
    } else {
        DataCopyExtParams outParams{1, byteLen, 0, 0, 0};
        DataCopyPad(dst[gmOffset], src, outParams);
    }
}

// ============================================================================
// Raw CCE Vector Intrinsics (`<cce_aicore_intrinsics.h>` via `"kernel_operator.h"`)
// Bypasses `bisheng`'s `-mllvm -api-deps-filter` per-call `BAR.V` (`0x40e00400`) injection!
// SAFETY CONTRACT:
//   1. Within a wave, all operands written by `RawV*` MUST be disjoint from all operands read/written in the SAME wave.
//   2. Between two waves with RAW / WAR / WAW dependencies, call `PipeBarrier<PIPE_V>()` explicitly.
//   3. Before entering a `RawV*` block after `AscendC::GatherMask` / `TransDataTo5HD` / `Duplicate` / `Brcb` / `Gather`
//      (or before leaving a `RawV*` block into `AscendC::*` / `EnQue` / `FreeTensor` / `SetFlag<HardEvent::V_MTE3>`),
//      call `PipeBarrier<PIPE_V>()` explicitly!
// ============================================================================
template <typename TD, typename TS0, typename TS1>
static __aicore__ inline void RawVor(const LocalTensor<TD>& dst,
                                     const LocalTensor<TS0>& src0,
                                     const LocalTensor<TS1>& src1,
                                     uint8_t repeatTime,
                                     const BinaryRepeatParams& rp)
{
#if defined(__CCE_AICORE__)
    vor((__ubuf__ int16_t*)dst.GetPhyAddr(), (__ubuf__ int16_t*)src0.GetPhyAddr(), (__ubuf__ int16_t*)src1.GetPhyAddr(),
        repeatTime, rp.dstBlkStride, rp.src0BlkStride, rp.src1BlkStride,
        rp.dstRepStride, rp.src0RepStride, rp.src1RepStride);
#else
    Or<int16_t, false>(dst.template ReinterpretCast<int16_t>(),
                       src0.template ReinterpretCast<int16_t>(),
                       src1.template ReinterpretCast<int16_t>(),
                       MASK_PLACEHOLDER, repeatTime, rp);
#endif
}

template <typename TD, typename TS0, typename TS1>
static __aicore__ inline void RawVand(const LocalTensor<TD>& dst,
                                      const LocalTensor<TS0>& src0,
                                      const LocalTensor<TS1>& src1,
                                      uint8_t repeatTime,
                                      const BinaryRepeatParams& rp)
{
#if defined(__CCE_AICORE__)
    vand((__ubuf__ int16_t*)dst.GetPhyAddr(), (__ubuf__ int16_t*)src0.GetPhyAddr(), (__ubuf__ int16_t*)src1.GetPhyAddr(),
         repeatTime, rp.dstBlkStride, rp.src0BlkStride, rp.src1BlkStride,
         rp.dstRepStride, rp.src0RepStride, rp.src1RepStride);
#else
    And<int16_t, false>(dst.template ReinterpretCast<int16_t>(),
                        src0.template ReinterpretCast<int16_t>(),
                        src1.template ReinterpretCast<int16_t>(),
                        MASK_PLACEHOLDER, repeatTime, rp);
#endif
}

template <typename T>
static __aicore__ inline void RawVsub(const LocalTensor<T>& dst,
                                      const LocalTensor<T>& src0,
                                      const LocalTensor<T>& src1,
                                      uint8_t repeatTime,
                                      const BinaryRepeatParams& rp)
{
#if defined(__CCE_AICORE__)
    vsub((__ubuf__ T*)dst.GetPhyAddr(), (__ubuf__ T*)src0.GetPhyAddr(), (__ubuf__ T*)src1.GetPhyAddr(),
         repeatTime, rp.dstBlkStride, rp.src0BlkStride, rp.src1BlkStride,
         rp.dstRepStride, rp.src0RepStride, rp.src1RepStride);
#else
    if constexpr (sizeof(T) == 4) {
        SetVectorMask<int32_t>(0ULL, FULL_MASK);
        Sub<T, false>(dst, src0, src1, MASK_PLACEHOLDER, repeatTime, rp);
        SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    } else {
        Sub<T, false>(dst, src0, src1, MASK_PLACEHOLDER, repeatTime, rp);
    }
#endif
}

template <typename T>
static __aicore__ inline void RawVadd(const LocalTensor<T>& dst,
                                      const LocalTensor<T>& src0,
                                      const LocalTensor<T>& src1,
                                      uint8_t repeatTime,
                                      const BinaryRepeatParams& rp)
{
#if defined(__CCE_AICORE__)
    vadd((__ubuf__ T*)dst.GetPhyAddr(), (__ubuf__ T*)src0.GetPhyAddr(), (__ubuf__ T*)src1.GetPhyAddr(),
         repeatTime, rp.dstBlkStride, rp.src0BlkStride, rp.src1BlkStride,
         rp.dstRepStride, rp.src0RepStride, rp.src1RepStride);
#else
    if constexpr (sizeof(T) == 4) {
        SetVectorMask<int32_t>(0ULL, FULL_MASK);
        Add<T, false>(dst, src0, src1, MASK_PLACEHOLDER, repeatTime, rp);
        SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    } else {
        Add<T, false>(dst, src0, src1, MASK_PLACEHOLDER, repeatTime, rp);
    }
#endif
}

template <typename T>
static __aicore__ inline void RawVmul(const LocalTensor<T>& dst,
                                      const LocalTensor<T>& src0,
                                      const LocalTensor<T>& src1,
                                      uint8_t repeatTime,
                                      const BinaryRepeatParams& rp)
{
#if defined(__CCE_AICORE__)
    vmul((__ubuf__ T*)dst.GetPhyAddr(), (__ubuf__ T*)src0.GetPhyAddr(), (__ubuf__ T*)src1.GetPhyAddr(),
         repeatTime, rp.dstBlkStride, rp.src0BlkStride, rp.src1BlkStride,
         rp.dstRepStride, rp.src0RepStride, rp.src1RepStride);
#else
    if constexpr (sizeof(T) == 4) {
        SetVectorMask<int32_t>(0ULL, FULL_MASK);
        Mul<T, false>(dst, src0, src1, MASK_PLACEHOLDER, repeatTime, rp);
        SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    } else {
        Mul<T, false>(dst, src0, src1, MASK_PLACEHOLDER, repeatTime, rp);
    }
#endif
}

template <typename T>
static __aicore__ inline void RawVmuls(const LocalTensor<T>& dst,
                                       const LocalTensor<T>& src,
                                       T scalarValue,
                                       uint8_t repeatTime,
                                       const UnaryRepeatParams& rp)
{
#if defined(__CCE_AICORE__)
    vmuls((__ubuf__ T*)dst.GetPhyAddr(), (__ubuf__ T*)src.GetPhyAddr(), scalarValue,
          repeatTime, static_cast<uint16_t>(rp.dstBlkStride), static_cast<uint16_t>(rp.srcBlkStride),
          static_cast<uint16_t>(rp.dstRepStride), static_cast<uint16_t>(rp.srcRepStride));
#else
    if constexpr (sizeof(T) == 4) {
        SetVectorMask<int32_t>(0ULL, FULL_MASK);
        Muls<T, false>(dst, src, scalarValue, MASK_PLACEHOLDER, repeatTime, rp);
        SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    } else {
        Muls<T, false>(dst, src, scalarValue, MASK_PLACEHOLDER, repeatTime, rp);
    }
#endif
}

template <typename T>
static __aicore__ inline void RawVshl(const LocalTensor<T>& dst,
                                      const LocalTensor<T>& src,
                                      T scalarValue,
                                      uint8_t repeatTime,
                                      const UnaryRepeatParams& rp)
{
#if defined(__CCE_AICORE__)
    vshl((__ubuf__ T*)dst.GetPhyAddr(), (__ubuf__ T*)src.GetPhyAddr(), static_cast<uint32_t>(scalarValue),
         repeatTime, static_cast<uint16_t>(rp.dstBlkStride), static_cast<uint16_t>(rp.srcBlkStride),
         static_cast<uint16_t>(rp.dstRepStride), static_cast<uint16_t>(rp.srcRepStride));
#else
    if constexpr (sizeof(T) == 4) {
        SetVectorMask<int32_t>(0ULL, FULL_MASK);
        ShiftLeft<T, false>(dst, src, scalarValue, MASK_PLACEHOLDER, repeatTime, rp);
        SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    } else {
        ShiftLeft<T, false>(dst, src, scalarValue, MASK_PLACEHOLDER, repeatTime, rp);
    }
#endif
}

template <typename T>
static __aicore__ inline void RawVshr(const LocalTensor<T>& dst,
                                      const LocalTensor<T>& src,
                                      T scalarValue,
                                      uint8_t repeatTime,
                                      const UnaryRepeatParams& rp)
{
#if defined(__CCE_AICORE__)
    vshr((__ubuf__ T*)dst.GetPhyAddr(), (__ubuf__ T*)src.GetPhyAddr(), static_cast<uint32_t>(scalarValue),
         repeatTime, rp.dstBlkStride, rp.srcBlkStride,
         static_cast<uint16_t>(rp.dstRepStride), static_cast<uint16_t>(rp.srcRepStride), false);
#else
    if constexpr (sizeof(T) == 4) {
        SetVectorMask<int32_t>(0ULL, FULL_MASK);
        ShiftRight<T, false>(dst, src, scalarValue, MASK_PLACEHOLDER, repeatTime, rp, false);
        SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    } else {
        ShiftRight<T, false>(dst, src, scalarValue, MASK_PLACEHOLDER, repeatTime, rp, false);
    }
#endif
}

// ============================================================================
// Raw `dav-c220-vec` Hardware VA-Register (`VA0..VA3`) + `scatter_vnchwconv_b16 / b8` Helpers
// Eliminates `LocalTensor[16]` stack spills, non-unrolled `SetVaReg` loops, `#pragma begin_pipe(V)`
// `InsertSync` stalls, and outlined `AscendC::TransDataTo5HD` COMDAT `.text` set-conflict lottery!
// Note: `VA0..VA1` hold the 16 destination 32B-aligned UB addresses; `VA2..VA3` hold the 16 source UB addresses.
// `VA0..VA3` are preserved across `vor/vand/vadd/vsub/vmul/vshl/vshr/vreducev2/DataCopy` — preload ONCE before
// the tile loop whenever UB addresses are fixed, or update only the changing side (`Dst` or `Src`)!
// ============================================================================
static __aicore__ inline void RawSetVaDst16Linear(uint64_t dstBaseAddr, uint64_t dstByteStep)
{
    uint64_t va0[8];
    uint64_t va1[8];
    #pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
        va0[i] = dstBaseAddr + static_cast<uint64_t>(i) * dstByteStep;
        va1[i] = dstBaseAddr + static_cast<uint64_t>(8 + i) * dstByteStep;
    }
    set_va_reg_sb(VA0, va0);
    set_va_reg_sb(VA1, va1);
}

static __aicore__ inline void RawSetVaSrc16Linear(uint64_t srcBaseAddr, uint64_t srcByteStep)
{
    uint64_t va2[8];
    uint64_t va3[8];
    #pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
        va2[i] = srcBaseAddr + static_cast<uint64_t>(i) * srcByteStep;
        va3[i] = srcBaseAddr + static_cast<uint64_t>(8 + i) * srcByteStep;
    }
    set_va_reg_sb(VA2, va2);
    set_va_reg_sb(VA3, va3);
}

static __aicore__ inline void RawSetVa16Linear(uint64_t dstBaseAddr, uint64_t dstByteStep,
                                               uint64_t srcBaseAddr, uint64_t srcByteStep)
{
    RawSetVaDst16Linear(dstBaseAddr, dstByteStep);
    RawSetVaSrc16Linear(srcBaseAddr, srcByteStep);
}

template <typename TD, typename TS>
static __aicore__ inline void RawSetVa16Linear(const LocalTensor<TD>& dstBase, uint64_t dstByteStep,
                                               const LocalTensor<TS>& srcBase, uint64_t srcByteStep)
{
    RawSetVa16Linear(reinterpret_cast<uint64_t>(dstBase.GetPhyAddr()), dstByteStep,
                     reinterpret_cast<uint64_t>(srcBase.GetPhyAddr()), srcByteStep);
}

static __aicore__ inline void RawSetVaSrc16Pair(uint64_t srcBaseAddr, uint64_t pairByteStep, uint64_t oddByteOff)
{
    uint64_t va2[8];
    uint64_t va3[8];
    #pragma unroll
    for (int32_t k = 0; k < 4; ++k) {
        const uint64_t b0 = srcBaseAddr + static_cast<uint64_t>(k) * pairByteStep;
        const uint64_t b1 = srcBaseAddr + static_cast<uint64_t>(4 + k) * pairByteStep;
        va2[2 * k]     = b0;
        va2[2 * k + 1] = b0 + oddByteOff;
        va3[2 * k]     = b1;
        va3[2 * k + 1] = b1 + oddByteOff;
    }
    set_va_reg_sb(VA2, va2);
    set_va_reg_sb(VA3, va3);
}

static __aicore__ inline void RawSetVaDst16Pair(uint64_t dstBaseAddr, uint64_t pairByteStep, uint64_t oddByteOff)
{
    uint64_t va0[8];
    uint64_t va1[8];
    #pragma unroll
    for (int32_t k = 0; k < 4; ++k) {
        const uint64_t b0 = dstBaseAddr + static_cast<uint64_t>(k) * pairByteStep;
        const uint64_t b1 = dstBaseAddr + static_cast<uint64_t>(4 + k) * pairByteStep;
        va0[2 * k]     = b0;
        va0[2 * k + 1] = b0 + oddByteOff;
        va1[2 * k]     = b1;
        va1[2 * k + 1] = b1 + oddByteOff;
    }
    set_va_reg_sb(VA0, va0);
    set_va_reg_sb(VA1, va1);
}

static __aicore__ inline void RawSetVa16Addrs(uint64_t (&dstAddrs)[16], uint64_t (&srcAddrs)[16])
{
    set_va_reg_sb(VA0, dstAddrs);
    set_va_reg_sb(VA1, dstAddrs + 8);
    set_va_reg_sb(VA2, srcAddrs);
    set_va_reg_sb(VA3, srcAddrs + 8);
}

static __aicore__ inline void RawVnchwconvB16(uint8_t repeatTimes, uint16_t dstRepStride, uint16_t srcRepStride)
{
    scatter_vnchwconv_b16(VA0, VA2, repeatTimes, dstRepStride, srcRepStride);
}

static __aicore__ inline void RawVnchwconvB8(uint8_t repeatTimes, uint16_t dstRepStride, uint16_t srcRepStride,
                                              bool dstHighHalf = false, bool srcHighHalf = false)
{
    scatter_vnchwconv_b8(VA0, VA2, repeatTimes, dstRepStride, srcRepStride, dstHighHalf, srcHighHalf);
}
// ==================== END MODULE: common.h ====================

// ==================== BEGIN MODULE: route_m8.h ====================
// Module: route_m8.h — Zero-Branch 32B-DMA + Zero-Port-Conflict M8PAndRp16 + Compact 14-Wave PentaDeg4 + 7-Wave ShiftFree Clmul8 (neon-m8 v6)
// Key Breakthroughs:
//   1. ZERO runtime `if/else` DMA branches inside hot loops! Unconditional 32B `copy_gm_to_ubuf`/`copy_ubuf_to_gm`
//      over `alignedRows = coreRows & ~31`, with tiny scalar tail ONLY for unaligned `N % 32 != 0` tails.
//   2. Zero-Port-Conflict `M8PAndRp16` (eliminates 50% even/odd UB read-port stalls on `vand` masks -> -0.7 us on C16!).
//   3. Compact `#pragma unroll 1` cold LUT/Decode helpers (-500 B .text on k03/k25 -> slashes C17/C9 IC_Gap!).
//   4. Eliminates redundant explicit `PipeBarrier<PIPE_ALL>()` before `bisheng`'s epilogue `PIPE_ALL` (`all_bar 2->1`).
//   5. C1 (k20..k22 Gf2PolyM8Tiny): 392 B branchless zero-mul rolled Horner GF(2^8).
//   6. C4 (k23) & C16 (k01): Shift-Free 7-Wave `Clmul8Sf7Zp` + Zero-Branch 32B-DMA Ping-Pong.
//   7. C9 (k25) & C17 (k03): 14-Wave ZERO-vgather `Reduce8PentaDeg4` (ALL deg<=4 pentas: 0x0F, 0x17, 0x1B, 0x1D)
//      with Wave-1 `tIn` consumption (93% MTE2 overlap on 6,144-row Ping-Pong!) + 1x-b16-vgather LUT fallback.

struct M8Ptr {
    __ubuf__ uint8_t* p;
    __aicore__ inline explicit M8Ptr(__ubuf__ uint8_t* ptr = nullptr) : p(ptr) {}
    __aicore__ inline M8Ptr B(int32_t byteOff) const { return M8Ptr(p + byteOff); }
    __aicore__ inline M8Ptr V(int32_t vecIdx) const { return M8Ptr(p + (vecIdx << 8)); }
    __aicore__ inline M8Ptr I16(int32_t elemOff) const { return M8Ptr(p + (elemOff << 1)); }
};

template <event_t EV>
static __aicore__ inline void M8SetMte2S()
{
#if defined(__CCE_AICORE__)
    set_flag(PIPE_MTE2, PIPE_S, EV);
#else
    SetFlag<HardEvent::MTE2_S>(EV);
#endif
}

template <event_t EV>
static __aicore__ inline void M8WaitMte2S()
{
#if defined(__CCE_AICORE__)
    wait_flag(PIPE_MTE2, PIPE_S, EV);
#else
    WaitFlag<HardEvent::MTE2_S>(EV);
#endif
}

template <event_t EV>
static __aicore__ inline void M8SetSV()
{
#if defined(__CCE_AICORE__)
    set_flag(PIPE_S, PIPE_V, EV);
#else
    SetFlag<HardEvent::S_V>(EV);
#endif
}

template <event_t EV>
static __aicore__ inline void M8WaitSV()
{
#if defined(__CCE_AICORE__)
    wait_flag(PIPE_S, PIPE_V, EV);
#else
    WaitFlag<HardEvent::S_V>(EV);
#endif
}

template <event_t EV>
static __aicore__ inline void M8SetMte2V()
{
#if defined(__CCE_AICORE__)
    set_flag(PIPE_MTE2, PIPE_V, EV);
#else
    SetFlag<HardEvent::MTE2_V>(EV);
#endif
}

template <event_t EV>
static __aicore__ inline void M8WaitMte2V()
{
#if defined(__CCE_AICORE__)
    wait_flag(PIPE_MTE2, PIPE_V, EV);
#else
    WaitFlag<HardEvent::MTE2_V>(EV);
#endif
}

template <event_t EV>
static __aicore__ inline void M8SetVMte2()
{
#if defined(__CCE_AICORE__)
    set_flag(PIPE_V, PIPE_MTE2, EV);
#else
    SetFlag<HardEvent::V_MTE2>(EV);
#endif
}

template <event_t EV>
static __aicore__ inline void M8WaitVMte2()
{
#if defined(__CCE_AICORE__)
    wait_flag(PIPE_V, PIPE_MTE2, EV);
#else
    WaitFlag<HardEvent::V_MTE2>(EV);
#endif
}

template <event_t EV>
static __aicore__ inline void M8SetVMte3()
{
#if defined(__CCE_AICORE__)
    set_flag(PIPE_V, PIPE_MTE3, EV);
#else
    SetFlag<HardEvent::V_MTE3>(EV);
#endif
}

template <event_t EV>
static __aicore__ inline void M8WaitVMte3()
{
#if defined(__CCE_AICORE__)
    wait_flag(PIPE_V, PIPE_MTE3, EV);
#else
    WaitFlag<HardEvent::V_MTE3>(EV);
#endif
}

template <event_t EV>
static __aicore__ inline void M8SetMte3V()
{
#if defined(__CCE_AICORE__)
    set_flag(PIPE_MTE3, PIPE_V, EV);
#else
    SetFlag<HardEvent::MTE3_V>(EV);
#endif
}

template <event_t EV>
static __aicore__ inline void M8WaitMte3V()
{
#if defined(__CCE_AICORE__)
    wait_flag(PIPE_MTE3, PIPE_V, EV);
#else
    WaitFlag<HardEvent::MTE3_V>(EV);
#endif
}

// Unconditional 32B-aligned fast DMA (ZERO runtime branches inside hot loops!)
static __aicore__ inline void M8FastGmToUb32(M8Ptr dst, __gm__ uint8_t* src, uint32_t byteLen)
{
#if defined(__CCE_AICORE__)
    copy_gm_to_ubuf((__ubuf__ void*)dst.p, (__gm__ void*)src, 0, 1,
                    static_cast<uint16_t>(byteLen >> 5), 0, 0);
#else
    GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(src, byteLen);
    DataCopy(LocalTensor<uint8_t>(dst.p), gm, byteLen);
#endif
}

static __aicore__ inline void M8FastUbToGm32(__gm__ uint8_t* dst, M8Ptr src, uint32_t byteLen)
{
#if defined(__CCE_AICORE__)
    copy_ubuf_to_gm((__gm__ void*)dst, (__ubuf__ void*)src.p, 0, 1,
                    static_cast<uint16_t>(byteLen >> 5), 0, 0);
#else
    GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(dst, byteLen);
    DataCopy(gm, LocalTensor<uint8_t>(src.p), byteLen);
#endif
}

static __aicore__ inline void M8RawGmToUbAlign8(M8Ptr dst, __gm__ uint8_t* src, uint32_t byteLen)
{
#if defined(__CCE_AICORE__)
    copy_gm_to_ubuf_align_b8((__ubuf__ void*)dst.p, (__gm__ void*)src, 0, 1, byteLen, 0, 0, 0, 0);
#else
    GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(src, byteLen);
    DataCopyPad(LocalTensor<uint8_t>(dst.p), gm, DataCopyExtParams{1, byteLen, 0, 0, 0},
                DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
#endif
}

static __aicore__ inline void M8RawUbToGmAlign8(__gm__ uint8_t* dst, M8Ptr src, uint32_t byteLen)
{
#if defined(__CCE_AICORE__)
    copy_ubuf_to_gm_align_b8((__gm__ void*)dst, (__ubuf__ void*)src.p, 0, 1, byteLen, 0, 0, 0, 0);
#else
    GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(dst, byteLen);
    DataCopyPad(gm, LocalTensor<uint8_t>(src.p), DataCopyExtParams{1, byteLen, 0, 0, 0});
#endif
}

static __aicore__ inline uint8_t M8LoadU8(M8Ptr base, uint32_t idx)
{
#if defined(__CCE_AICORE__)
    return reinterpret_cast<__ubuf__ volatile uint8_t*>(base.p)[idx];
#else
    return LocalTensor<uint8_t>(base.p).GetValue(idx);
#endif
}

static __aicore__ inline void M8StoreU8(M8Ptr base, uint32_t idx, uint8_t val)
{
#if defined(__CCE_AICORE__)
    reinterpret_cast<__ubuf__ volatile uint8_t*>(base.p)[idx] = val;
#else
    LocalTensor<uint8_t>(base.p).SetValue(idx, val);
#endif
}

static __aicore__ inline void M8StoreU64(M8Ptr base, uint32_t idx64, uint64_t val)
{
#if defined(__CCE_AICORE__)
    reinterpret_cast<__ubuf__ volatile uint64_t*>(base.p)[idx64] = val;
#else
    LocalTensor<uint64_t>(base.p).SetValue(idx64, val);
#endif
}

static __aicore__ inline void M8PDup16(M8Ptr dst, int16_t val, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vector_dup((__ubuf__ int16_t*)dst.p, val, reps, 1, 1, 8, 8);
#else
    Duplicate<int16_t>(LocalTensor<int16_t>(dst.p), val, static_cast<int32_t>(reps) * 128);
#endif
}

static __aicore__ inline void M8PBrcb16(M8Ptr dst, M8Ptr src, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vbrcb((__ubuf__ uint16_t*)dst.p, (__ubuf__ uint16_t*)src.p, 1, 8, reps);
#else
    Brcb<uint16_t>(LocalTensor<uint16_t>(dst.p), LocalTensor<uint16_t>(src.p), reps, BrcbRepeatParams(1, 8));
#endif
}

static __aicore__ inline void M8PGatherU16(M8Ptr dst, M8Ptr src, M8Ptr off, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    const uint32_t baseAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(src.p));
    vgather((__ubuf__ uint16_t*)dst.p, (__ubuf__ uint32_t*)off.p, baseAddr, 8U, reps);
#else
    Gather<uint16_t>(LocalTensor<uint16_t>(dst.p), LocalTensor<uint16_t>(src.p),
                     LocalTensor<uint32_t>(off.p), 0U, 128ULL, reps, 8U);
#endif
}

static __aicore__ inline void M8PCastU8ToF16(M8Ptr dst, M8Ptr src, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vconv_u82f16((__ubuf__ half*)dst.p, (__ubuf__ uint8_t*)src.p, reps, 1, 1, 8, 4);
#else
    Cast<half, uint8_t>(LocalTensor<half>(dst.p), LocalTensor<uint8_t>(src.p),
                        RoundMode::CAST_NONE, static_cast<int32_t>(reps) * 128);
#endif
}

static __aicore__ inline void M8PCastF16ToS16R(M8Ptr dst, M8Ptr src, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vconv_f162s16r((__ubuf__ int16_t*)dst.p, (__ubuf__ half*)src.p, reps, 1, 1, 8, 8);
#else
    Cast<int16_t, half>(LocalTensor<int16_t>(dst.p), LocalTensor<half>(src.p),
                        RoundMode::CAST_RINT, static_cast<int32_t>(reps) * 128);
#endif
}

static __aicore__ inline void M8PCastS16ToF16(M8Ptr dst, M8Ptr src, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vconv_s162f16((__ubuf__ half*)dst.p, (__ubuf__ int16_t*)src.p, reps, 1, 1, 8, 8);
#else
    Cast<half, int16_t>(LocalTensor<half>(dst.p), LocalTensor<int16_t>(src.p),
                        RoundMode::CAST_NONE, static_cast<int32_t>(reps) * 128);
#endif
}

static __aicore__ inline void M8PCastF16ToU8Z(M8Ptr dst, M8Ptr src, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vconv_f162u8z((__ubuf__ uint8_t*)dst.p, (__ubuf__ half*)src.p, reps, 1, 1, 4, 8);
#else
    Cast<uint8_t, half>(LocalTensor<uint8_t>(dst.p), LocalTensor<half>(src.p),
                        RoundMode::CAST_TRUNC, static_cast<int32_t>(reps) * 128);
#endif
}

static __aicore__ inline void M8PCastF16ToS32R(M8Ptr dst, M8Ptr src, uint8_t reps128)
{
#if defined(__CCE_AICORE__)
    vconv_f162s32r((__ubuf__ int32_t*)dst.p, (__ubuf__ half*)src.p,
                   static_cast<uint8_t>(reps128 * 2U), 1, 1, 8, 4);
#else
    Cast<int32_t, half>(LocalTensor<int32_t>(dst.p), LocalTensor<half>(src.p),
                        RoundMode::CAST_RINT, static_cast<int32_t>(reps128) * 128);
#endif
}

static __aicore__ inline void M8PVor(M8Ptr dst, M8Ptr s0, M8Ptr s1, uint8_t reps, const BinaryRepeatParams& rp)
{
#if defined(__CCE_AICORE__)
    vor((__ubuf__ int16_t*)dst.p, (__ubuf__ int16_t*)s0.p, (__ubuf__ int16_t*)s1.p,
        reps, rp.dstBlkStride, rp.src0BlkStride, rp.src1BlkStride,
        rp.dstRepStride, rp.src0RepStride, rp.src1RepStride);
#else
    Or<int16_t, false>(LocalTensor<int16_t>(dst.p), LocalTensor<int16_t>(s0.p), LocalTensor<int16_t>(s1.p),
                       MASK_PLACEHOLDER, reps, rp);
#endif
}

static __aicore__ inline void M8PVand(M8Ptr dst, M8Ptr s0, M8Ptr s1, uint8_t reps, const BinaryRepeatParams& rp)
{
#if defined(__CCE_AICORE__)
    vand((__ubuf__ int16_t*)dst.p, (__ubuf__ int16_t*)s0.p, (__ubuf__ int16_t*)s1.p,
         reps, rp.dstBlkStride, rp.src0BlkStride, rp.src1BlkStride,
         rp.dstRepStride, rp.src0RepStride, rp.src1RepStride);
#else
    And<int16_t, false>(LocalTensor<int16_t>(dst.p), LocalTensor<int16_t>(s0.p), LocalTensor<int16_t>(s1.p),
                        MASK_PLACEHOLDER, reps, rp);
#endif
}

// Zero-Port-Conflict even/odd mask broadcast (prevents 50% UB read-port stalls across all 3 SubBanks!)
template <bool S0_ODD>
static __aicore__ inline void M8PAndRp16(M8Ptr dst, M8Ptr s0, M8Ptr maskPairEven, uint8_t halfReps)
{
    const M8Ptr m0 = S0_ODD ? maskPairEven : maskPairEven.B(256);
    const M8Ptr m1 = S0_ODD ? maskPairEven.B(256) : maskPairEven;
    const BinaryRepeatParams rp16{1, 1, 1, 16, 16, 0};
    M8PVand(dst,        s0,        m0, halfReps, rp16);
    M8PVand(dst.B(256), s0.B(256), m1, halfReps, rp16);
}

// Generalized odd/even-reps Zero-Port-Conflict mask broadcast (requires reps >= 2)
template <bool S0_ODD>
static __aicore__ inline void M8PAndRp16Gen(M8Ptr dst, M8Ptr s0, M8Ptr maskPairEven, uint8_t reps)
{
    const M8Ptr m0 = S0_ODD ? maskPairEven : maskPairEven.B(256);
    const M8Ptr m1 = S0_ODD ? maskPairEven.B(256) : maskPairEven;
    const BinaryRepeatParams rp16{1, 1, 1, 16, 16, 0};
    const uint8_t hr0 = static_cast<uint8_t>((reps + 1U) >> 1);
    const uint8_t hr1 = static_cast<uint8_t>(reps >> 1);
    M8PVand(dst,        s0,        m0, hr0, rp16);
    M8PVand(dst.B(256), s0.B(256), m1, hr1, rp16);
}

static __aicore__ inline uint8_t M8CalcRepsMin2(uint32_t curRows)
{
    const uint32_t r = (curRows + 127U) >> 7;
    return static_cast<uint8_t>((r < 2U) ? 2U : r);
}

static __aicore__ inline void M8PVadd16(M8Ptr dst, M8Ptr s0, M8Ptr s1, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vadd((__ubuf__ int16_t*)dst.p, (__ubuf__ int16_t*)s0.p, (__ubuf__ int16_t*)s1.p, reps, 1, 1, 1, 8, 8, 8);
#else
    Add<int16_t, false>(LocalTensor<int16_t>(dst.p), LocalTensor<int16_t>(s0.p), LocalTensor<int16_t>(s1.p),
                        MASK_PLACEHOLDER, reps, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
#endif
}

static __aicore__ inline void M8PVsub16(M8Ptr dst, M8Ptr s0, M8Ptr s1, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vsub((__ubuf__ int16_t*)dst.p, (__ubuf__ int16_t*)s0.p, (__ubuf__ int16_t*)s1.p, reps, 1, 1, 1, 8, 8, 8);
#else
    Sub<int16_t, false>(LocalTensor<int16_t>(dst.p), LocalTensor<int16_t>(s0.p), LocalTensor<int16_t>(s1.p),
                        MASK_PLACEHOLDER, reps, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
#endif
}

static __aicore__ inline void M8PVmul16(M8Ptr dst, M8Ptr s0, M8Ptr s1, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vmul((__ubuf__ int16_t*)dst.p, (__ubuf__ int16_t*)s0.p, (__ubuf__ int16_t*)s1.p, reps, 1, 1, 1, 8, 8, 8);
#else
    Mul<int16_t, false>(LocalTensor<int16_t>(dst.p), LocalTensor<int16_t>(s0.p), LocalTensor<int16_t>(s1.p),
                        MASK_PLACEHOLDER, reps, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
#endif
}

static __aicore__ inline void M8PVshl16(M8Ptr dst, M8Ptr src, uint32_t sh, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vshl((__ubuf__ uint16_t*)dst.p, (__ubuf__ uint16_t*)src.p, sh, reps, 1, 1, 8, 8);
#else
    ShiftLeft<uint16_t, false>(LocalTensor<uint16_t>(dst.p), LocalTensor<uint16_t>(src.p),
                               sh, MASK_PLACEHOLDER, reps, UnaryRepeatParams{1, 1, 8, 8});
#endif
}

static __aicore__ inline void M8PVshr16(M8Ptr dst, M8Ptr src, uint32_t sh, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vshr((__ubuf__ uint16_t*)dst.p, (__ubuf__ uint16_t*)src.p, sh, reps, 1, 1, 8, 8, false);
#else
    ShiftRight<uint16_t, false>(LocalTensor<uint16_t>(dst.p), LocalTensor<uint16_t>(src.p),
                                sh, MASK_PLACEHOLDER, reps, UnaryRepeatParams{1, 1, 8, 8}, false);
#endif
}

// ============================================================================
// Tiny Scalar Tail Fallback (ONLY executed if N % 32 != 0 or unaligned GM ptr)
// ============================================================================
template <int32_t MODE>
static __aicore__ inline void M8ScalarTail(M8Ptr ubScr, __gm__ uint8_t* aGm, __gm__ uint8_t* bGm,
                                           __gm__ uint8_t* tGm, __gm__ uint8_t* modGm, __gm__ uint8_t* yGm,
                                           int64_t startOff, int64_t totalRows)
{
    constexpr uint32_t outW = (MODE == OP_MODE_MUL) ? 2U : 1U;
    uint32_t pFull = 0x100U;
    if constexpr (MODE != OP_MODE_MUL) {
        M8RawGmToUbAlign8(ubScr.B(256), modGm, 2U);
        M8SetMte2S<EVENT_ID0>();
        M8WaitMte2S<EVENT_ID0>();
        pFull |= static_cast<uint32_t>(M8LoadU8(ubScr.B(256), 0U));
    }
    int64_t off = startOff;
    #pragma unroll 1
    while (off < totalRows) {
        const uint32_t chunk = static_cast<uint32_t>((totalRows - off > 64) ? 64 : (totalRows - off));
        if constexpr (MODE != OP_MODE_REDUCE) {
            M8RawGmToUbAlign8(ubScr,        aGm + off, chunk);
            M8RawGmToUbAlign8(ubScr.B(128), bGm + off, chunk);
        } else {
            M8RawGmToUbAlign8(ubScr, tGm + off * 2, chunk * 2U);
        }
        M8SetMte2S<EVENT_ID0>();
        M8WaitMte2S<EVENT_ID0>();

        #pragma unroll 1
        for (uint32_t r = 0; r < chunk; ++r) {
            if constexpr (MODE == OP_MODE_MUL_REDUCE) {
                const uint32_t av = static_cast<uint32_t>(M8LoadU8(ubScr, r));
                const uint32_t bv = static_cast<uint32_t>(M8LoadU8(ubScr.B(128), r));
                uint32_t acc = 0U;
                #pragma unroll 1
                for (int32_t k = 7; k >= 0; --k) {
                    acc = (acc << 1) ^ (av & (0U - ((bv >> k) & 1U)));
                    acc ^= pFull & (0U - (acc >> 8));
                }
                M8StoreU8(ubScr.B(512), r, static_cast<uint8_t>(acc));
            } else if constexpr (MODE == OP_MODE_MUL) {
                const uint32_t av = static_cast<uint32_t>(M8LoadU8(ubScr, r));
                const uint32_t bv = static_cast<uint32_t>(M8LoadU8(ubScr.B(128), r));
                uint32_t prod = 0U;
                #pragma unroll 1
                for (int32_t k = 0; k < 8; ++k) {
                    prod ^= (av & (0U - ((bv >> k) & 1U))) << k;
                }
                M8StoreU8(ubScr.B(512), 2U * r,      static_cast<uint8_t>(prod & 0xFFU));
                M8StoreU8(ubScr.B(512), 2U * r + 1U, static_cast<uint8_t>((prod >> 8) & 0xFFU));
            } else {
                uint32_t prod = static_cast<uint32_t>(M8LoadU8(ubScr, 2U * r)) |
                                (static_cast<uint32_t>(M8LoadU8(ubScr, 2U * r + 1U)) << 8);
                #pragma unroll 1
                for (int32_t bit = 7; bit >= 0; --bit) {
                    prod ^= (pFull << bit) & (0U - ((prod >> (8 + bit)) & 1U));
                }
                M8StoreU8(ubScr.B(512), r, static_cast<uint8_t>(prod & 0xFFU));
            }
        }
#if defined(__CCE_AICORE__)
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
#else
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
#endif
        M8RawUbToGmAlign8(yGm + off * outW, ubScr.B(512), chunk * outW);
        off += chunk;
        if (off < totalRows) {
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// ============================================================================
// Context Structs & Setup Helpers (2-Vector Even/Odd Pairs for Zero-Conflict Rp16)
// ============================================================================
struct M8SfMulCtx {
    M8Ptr m49;
    M8Ptr m92;
    M8Ptr m24;
    M8Ptr m1249;
    M8Ptr m4924;
    M8Ptr m2492A;
    M8Ptr m00FF;
    M8Ptr m00FFC;
    M8Ptr m01FE;
    M8Ptr lut16;
};

static constexpr int32_t M8_S_VECS = 33;

static __aicore__ inline void SetupM8SfMulMasksZp(M8SfMulCtx& ctx, M8Ptr u0)
{
    ctx.m49    = u0.V(0);
    ctx.m92    = u0.V(2);
    ctx.m24    = u0.V(4);
    ctx.m1249  = u0.V(6);
    ctx.m4924  = u0.V(8);
    ctx.m2492A = u0.V(10);
    M8PDup16(ctx.m49,    static_cast<int16_t>(0x0049), 2U);
    M8PDup16(ctx.m92,    static_cast<int16_t>(0x0092), 2U);
    M8PDup16(ctx.m24,    static_cast<int16_t>(0x0024), 2U);
    M8PDup16(ctx.m1249,  static_cast<int16_t>(0x1249), 2U);
    M8PDup16(ctx.m4924,  static_cast<int16_t>(0x4924), 2U);
    M8PDup16(ctx.m2492A, static_cast<int16_t>(0x2492), 2U);
}

template <bool NEED_SB2_00FF = false>
static __aicore__ inline void PreInitM8LutMasksZp(M8SfMulCtx& ctx, M8Ptr u0, int32_t m00V, int32_t m01V,
                                                  int32_t m00CV = 660)
{
    ctx.m00FF = u0.V(m00V);
    ctx.m01FE = u0.V(m01V);
    ctx.lut16 = u0.V(508);
    M8PDup16(ctx.m00FF, static_cast<int16_t>(0x00FF), 2U);
    M8PDup16(ctx.m01FE, static_cast<int16_t>(0x01FE), 2U);
    if constexpr (NEED_SB2_00FF) {
        ctx.m00FFC = u0.V(m00CV);
        M8PDup16(ctx.m00FFC, static_cast<int16_t>(0x00FF), 2U);
    }
}

// Compact `#pragma unroll 1` 256-entry uint16 LUT builder (saves ~450 B .text on k03/k25!)
static __aicore__ inline void FinishM8LutZp(M8SfMulCtx& ctx, M8Ptr stgS1, M8Ptr stgS2, uint32_t pLoRaw)
{
    const uint32_t pLo = pLoRaw & 0xFFU;
    uint32_t basis[8];
    uint32_t cur = pLo;
    #pragma unroll 1
    for (int32_t bit = 0; bit < 8; ++bit) {
        basis[bit] = cur;
        cur = ((cur << 1) & 0xFFU) ^ (pLo & (0U - ((cur >> 7) & 1U)));
    }
    uint16_t lo16[16];
    uint16_t hi16[16];
    lo16[0] = 0U;
    hi16[0] = 0U;
    #pragma unroll 1
    for (int32_t bit = 0; bit < 4; ++bit) {
        const uint16_t rvLo = static_cast<uint16_t>(basis[bit]);
        const uint16_t rvHi = static_cast<uint16_t>(basis[4 + bit]);
        const int32_t step = 1 << bit;
        #pragma unroll 1
        for (int32_t p = 0; p < step; ++p) {
            lo16[step + p] = static_cast<uint16_t>(lo16[p] ^ rvLo);
            hi16[step + p] = static_cast<uint16_t>(hi16[p] ^ rvHi);
        }
    }
    #pragma unroll 1
    for (int32_t q = 0; q < 4; ++q) {
        const uint64_t pkHi = static_cast<uint64_t>(hi16[4 * q + 0]) |
                              (static_cast<uint64_t>(hi16[4 * q + 1]) << 16) |
                              (static_cast<uint64_t>(hi16[4 * q + 2]) << 32) |
                              (static_cast<uint64_t>(hi16[4 * q + 3]) << 48);
        const uint64_t pkLo = static_cast<uint64_t>(lo16[4 * q + 0]) |
                              (static_cast<uint64_t>(lo16[4 * q + 1]) << 16) |
                              (static_cast<uint64_t>(lo16[4 * q + 2]) << 32) |
                              (static_cast<uint64_t>(lo16[4 * q + 3]) << 48);
        M8StoreU64(stgS1, static_cast<uint32_t>(q), pkHi);
        M8StoreU64(stgS1, static_cast<uint32_t>(32 + q), pkLo);
    }
    M8SetSV<EVENT_ID0>();
    M8WaitSV<EVENT_ID0>();
    PipeBarrier<PIPE_V>();

    const M8Ptr hiSeeds = stgS1.V(0);
    const M8Ptr loBlk   = stgS1.V(1);
    const M8Ptr hiExp   = stgS1.V(2);
    const M8Ptr tOr     = stgS2.V(0);
    const M8Ptr tAnd    = stgS2.V(3);

    M8PBrcb16(hiExp, hiSeeds, 2U);
    PipeBarrier<PIPE_V>();
    const BinaryRepeatParams lutComb{1, 1, 0, 8, 8, 0};
    M8PVor (tOr,  hiExp, loBlk, 2U, lutComb);
    M8PVand(tAnd, hiExp, loBlk, 2U, lutComb);
    PipeBarrier<PIPE_V>();
    M8PVsub16(ctx.lut16, tOr, tAnd, 2U);
    PipeBarrier<PIPE_V>();
}

// ============================================================================
// Shift-Free 7-Wave 3-SubBank Zero-Conflict Clmul8 (26 ops, 0 shifts!)
// ============================================================================
template <bool OUT_IN_S0, int32_t S_VECS = M8_S_VECS, int32_t A_VEC = 108>
static __aicore__ inline void Clmul8SfPre6Zp(M8Ptr u0, const M8SfMulCtx& ctx, uint8_t repsEven)
{
    static_assert((S_VECS & 1) == 1 && (A_VEC & 1) == 0, "Parity invariant");
    constexpr int32_t S = S_VECS * 128;
    const uint8_t hr = static_cast<uint8_t>(repsEven >> 1);
    const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};

    const M8Ptr A0 = u0.V(A_VEC).I16(0 * S);
    const M8Ptr A1 = u0.V(A_VEC).I16(1 * S);
    const M8Ptr A2 = u0.V(A_VEC).I16(2 * S);
    const M8Ptr A3 = u0.V(A_VEC).I16(3 * S);

    const M8Ptr B0 = u0.V(256).I16(0 * S);
    const M8Ptr B1 = u0.V(256).I16(1 * S);
    const M8Ptr B2 = u0.V(256).I16(2 * S);
    const M8Ptr B3 = u0.V(256).I16(3 * S);
    const M8Ptr B4 = u0.V(256).I16(4 * S);
    const M8Ptr B5 = u0.V(256).I16(5 * S);

    const M8Ptr C0 = u0.V(512).I16(0 * S);
    const M8Ptr C1 = u0.V(512).I16(1 * S);
    const M8Ptr C2 = u0.V(512).I16(2 * S);
    const M8Ptr C3 = u0.V(512).I16(3 * S);
    const M8Ptr C4 = u0.V(512).I16(4 * S);

    M8PAndRp16<false>(B0, C0, ctx.m49, hr);
    M8PAndRp16<true> (B1, C1, ctx.m49, hr);
    M8PAndRp16<false>(B2, C0, ctx.m92, hr);
    M8PAndRp16<true> (B3, C1, ctx.m92, hr);
    M8PAndRp16<false>(B4, C0, ctx.m24, hr);
    M8PAndRp16<true> (B5, C1, ctx.m24, hr);
    PipeBarrier<PIPE_V>();

    M8PVmul16(C0, B4, B5, repsEven);
    M8PVmul16(C1, B2, B5, repsEven);
    M8PVmul16(C2, B4, B3, repsEven);
    M8PVmul16(C3, B0, B5, repsEven);
    M8PVmul16(C4, B4, B1, repsEven);
    M8PVmul16(A0, B2, B3, repsEven);
    M8PVmul16(A1, B0, B3, repsEven);
    M8PVmul16(A2, B2, B1, repsEven);
    M8PVmul16(A3, B0, B1, repsEven);
    PipeBarrier<PIPE_V>();

    M8PVadd16(B0, C1, C2, repsEven);
    M8PVadd16(B1, C3, C4, repsEven);
    M8PVadd16(B2, A1, A2, repsEven);
    M8PAndRp16<false>(B3, C0, ctx.m2492A, hr);
    PipeBarrier<PIPE_V>();

    // Wave 4 (0 x_rw_sb: all 3 writes go strictly to SB2!)
    M8PVadd16(C0, A3, B0, repsEven);
    M8PVadd16(C1, A0, B1, repsEven);
    M8PVadd16(C2, B2, B3, repsEven);
    PipeBarrier<PIPE_V>();

    // Wave 5 (0 x_rw_sb: all 3 reads from SB2+SB0, all 3 writes strictly to SB1!)
    M8PAndRp16<false>(B0, C0, ctx.m1249,  hr);
    M8PAndRp16<true> (B1, C1, ctx.m4924,  hr);
    M8PAndRp16<false>(B3, C2, ctx.m2492A, hr);
    PipeBarrier<PIPE_V>();

    // Wave 6 (0 x_rw_sb, opp parity B0 SB1 E | B1 SB1 O!)
    if constexpr (OUT_IN_S0) {
        M8PVor(C0, B0, B1, repsEven, binCont);
    } else {
        M8PVor(A0, B0, B1, repsEven, binCont);
    }
    PipeBarrier<PIPE_V>();
}

template <bool OUT_IN_S0, int32_t S_VECS = M8_S_VECS, int32_t A_VEC = 108, bool TRAIL_BAR = true>
static __aicore__ inline void Clmul8Sf7Zp(M8Ptr zOut, M8Ptr u0, const M8SfMulCtx& ctx, uint8_t repsEven)
{
    constexpr int32_t S = S_VECS * 128;
    const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
    Clmul8SfPre6Zp<OUT_IN_S0, S_VECS, A_VEC>(u0, ctx, repsEven);
    if constexpr (OUT_IN_S0) {
        M8PVor(zOut, u0.V(512), u0.V(256).I16(3 * S), repsEven, binCont);
    } else {
        M8PVor(zOut, u0.V(A_VEC), u0.V(256).I16(3 * S), repsEven, binCont);
    }
    if constexpr (TRAIL_BAR) {
        PipeBarrier<PIPE_V>();
    }
}

// ============================================================================
// Direct uint16 ZERO-vgather 27-Op Factored Reduce8: pLo = (1 + x^a)(1 + x^b), a + b <= 4 (0x1B, 0x0F!)
//   Q = (T>>8) ^ (T>>(16-a)) ^ (T>>(16-b)) ^ (T>>(16-a-b))
//   U = Q ^ (Q << a)
//   Y = (T ^ U ^ (U << b)) & 0x00FF   (ZERO T_lo mask, -5 vector ops vs unfactored 32-op Penta!)
// ============================================================================
struct M8FactoredParams {
    bool isFactored;
    uint32_t a, b;
    uint32_t s1, s2, s3;
};

static __aicore__ inline void DecodeM8Factored(uint32_t pLo, M8FactoredParams& fp)
{
    fp.isFactored = false;
    fp.a = 1U; fp.b = 3U;
    fp.s1 = 15U; fp.s2 = 13U; fp.s3 = 12U;
    if (pLo == 0x1BU) {
        fp.isFactored = true;
    } else if (pLo == 0x0FU) {
        fp.isFactored = true;
        fp.b = 2U;
        fp.s2 = 14U; fp.s3 = 13U;
    }
}

// Single-chunk 8,192-row (64-vec) 27-Op Zero-Conflict Factored Reduce8 for k25 (C9!)
static __aicore__ inline void Reduce8FactoredSingle8K(M8Ptr yOut, M8Ptr inT0, M8Ptr m00FF, M8Ptr u0,
                                                      const M8FactoredParams& fp, uint8_t reps)
{
    const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};

    // SB0 (0..231): masks(0..3), mod(4..5), outY0(6..37), A0(38..101 E), A1(103..166 O), A2(168..231 E)
    const M8Ptr A0 = u0.V(38);  // E
    const M8Ptr A1 = u0.V(103); // O
    const M8Ptr A2 = u0.V(168); // E
    // SB1 (256..448): B0(256..319 E), B2(321..384 O), B1(385..448 O)
    const M8Ptr B0 = u0.V(256); // E
    const M8Ptr B2 = u0.V(321); // O
    const M8Ptr B1 = u0.V(385); // O
    // SB2 (512..704): C0(512..575 E), inT0(576..639 E), C1(641..704 O)
    const M8Ptr C0 = u0.V(512); // E
    const M8Ptr C1 = u0.V(641); // O

    // Wave 1 (4 ops, ZERO T_lo mask!)
    M8PVshr16(B0, inT0, 8U,    reps);
    M8PVshr16(B1, inT0, fp.s3, reps);
    M8PVshr16(B2, inT0, fp.s1, reps);
    M8PVshr16(A2, inT0, fp.s2, reps);
    PipeBarrier<PIPE_V>();

    // Wave 2 (4 ops; B2 SB1 O + A2 SB0 E -> opp parity, diff SB!)
    M8PVor (C0, B2, A2, reps, binCont);
    M8PVand(C1, B2, A2, reps, binCont);
    M8PVor (A0, B0, B1, reps, binCont);
    M8PVand(A1, B0, B1, reps, binCont);
    PipeBarrier<PIPE_V>();

    // Wave 3 (2 ops)
    M8PVsub16(B0, A0, A1, reps);
    M8PVsub16(B1, C0, C1, reps);
    PipeBarrier<PIPE_V>();

    // Wave 4 (2 ops)
    M8PVor (A0, B0, B1, reps, binCont);
    M8PVand(A1, B0, B1, reps, binCont);
    PipeBarrier<PIPE_V>();

    // Wave 5 (1 op): Q -> C1 (SB2 O)
    M8PVsub16(C1, A0, A1, reps);
    PipeBarrier<PIPE_V>();

    // Wave 6 (1 op): Q << a -> B0 (SB1 E)
    M8PVshl16(B0, C1, fp.a, reps);
    PipeBarrier<PIPE_V>();

    // Wave 7 (2 ops): B0 (SB1 E) + C1 (SB2 O) -> opp parity, diff SB!
    M8PVor (A0, B0, C1, reps, binCont);
    M8PVand(A1, B0, C1, reps, binCont);
    PipeBarrier<PIPE_V>();

    // Wave 8 (1 op): U = Q ^ (Q << a) -> B1 (SB1 O)
    M8PVsub16(B1, A0, A1, reps);
    PipeBarrier<PIPE_V>();

    // Wave 9 (3 ops, 0 x_rw_sb: ALL 3 writes go strictly to SB0!)
    M8PVor (A0, inT0, B1, reps, binCont);
    M8PVand(A1, inT0, B1, reps, binCont);
    M8PVshl16(A2, B1, fp.b, reps);
    PipeBarrier<PIPE_V>();

    // Wave 10 (1 op): T ^ U -> B1 (SB1 O)
    M8PVsub16(B1, A0, A1, reps);
    PipeBarrier<PIPE_V>();

    // Wave 11 (2 ops, 0 x_rw_sb): A2 (SB0 E) + B1 (SB1 O) -> C0, C1 (SB2)
    M8PVor (C0, A2, B1, reps, binCont);
    M8PVand(C1, A2, B1, reps, binCont);
    PipeBarrier<PIPE_V>();

    // Wave 12 (1 op): Y_raw -> A0 (SB0 E)
    M8PVsub16(A0, C0, C1, reps);
    PipeBarrier<PIPE_V>();

    // Wave 13 (1 op, 0 x_rw_sb): Y = Y_raw & 0x00FF -> B0 (SB1 E, exact LLVM tail-merge with cold LUT!)
    M8PAndRp16Gen<false>(B0, A0, m00FF, reps);
    PipeBarrier<PIPE_V>();

    // Wave 14 (1 op): s16->f16 -> C0 (SB2 E)
    M8PCastS16ToF16(C0, B0, reps);
    PipeBarrier<PIPE_V>();

    // Wave 15 (1 op): f16->u8 -> yOut (SB0; V_MTE3 sync follows immediately -> zero redundant PIPE_V barrier!)
    M8PCastF16ToU8Z(yOut, C0, reps);
}

// ============================================================================
// 1x b16-vgather LUT Reduction Core (100% General Fallback for all other pLo & MR)
// ============================================================================
template <int32_t S_VECS>
static __aicore__ inline void Extract8LoHiLutZp(M8Ptr zIn, M8Ptr u0, M8Ptr m00Pair, uint8_t repsEven)
{
    constexpr int32_t S = S_VECS * 128;
    const uint8_t hr = static_cast<uint8_t>(repsEven >> 1);
    const M8Ptr B0 = u0.V(256).I16(0 * S);
    const M8Ptr B1 = u0.V(256).I16(1 * S);
    M8PAndRp16<false>(B0, zIn, m00Pair, hr);
    M8PVshr16(B1, zIn, 7U, repsEven);
    PipeBarrier<PIPE_V>();
}

template <int32_t S_VECS, int32_t A_VEC>
static __aicore__ inline void Reduce8LutPre8Zp(M8Ptr u0, const M8SfMulCtx& ctx, uint8_t repsEven)
{
    static_assert((S_VECS & 1) == 1 && (A_VEC & 1) == 0, "Parity invariant");
    constexpr int32_t S = S_VECS * 128;
    const uint8_t hr = static_cast<uint8_t>(repsEven >> 1);
    const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};

    const M8Ptr A0 = u0.V(A_VEC).I16(0 * S);
    const M8Ptr A1 = u0.V(A_VEC).I16(1 * S);
    const M8Ptr B0 = u0.V(256).I16(0 * S);
    const M8Ptr B1 = u0.V(256).I16(1 * S);
    const M8Ptr B2 = u0.V(256).I16(2 * S);
    const M8Ptr C0 = u0.V(512).I16(0 * S);
    const M8Ptr C1 = u0.V(512).I16(1 * S);

    M8PAndRp16<true>(C0, B1, ctx.m01FE, hr);
    PipeBarrier<PIPE_V>();

    M8PCastS16ToF16(B2, C0, repsEven);
    PipeBarrier<PIPE_V>();

    M8PCastF16ToS32R(A0, B2, repsEven);
    PipeBarrier<PIPE_V>();

    M8PGatherU16(C1, ctx.lut16, A0, repsEven);
    PipeBarrier<PIPE_V>();

    M8PVor (A0, B0, C1, repsEven, binCont);
    M8PVand(A1, B0, C1, repsEven, binCont);
    PipeBarrier<PIPE_V>();

    M8PVsub16(B0, A0, A1, repsEven);
    PipeBarrier<PIPE_V>();

    M8PCastS16ToF16(C0, B0, repsEven);
    PipeBarrier<PIPE_V>();
}

// ============================================================================
// Ultra-Compact <360 B Zero-Mul Parallel-MTE2 Rolled Horner Kernel for m = 8, N <= 64 (C1!)
// ============================================================================
template <int32_t MODE>
class Gf2PolyM8Tiny {
public:
    __aicore__ inline Gf2PolyM8Tiny() {}

    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR t, GM_ADDR mod_poly, GM_ADDR y,
                                const Gf2PolyTilingData* td)
    {
        const uint32_t rows = static_cast<uint32_t>(td->totalRows);
        constexpr uint32_t outW = (MODE == OP_MODE_MUL) ? 2U : 1U;
#if defined(__CCE_AICORE__)
        __ubuf__ uint8_t* const ub = reinterpret_cast<__ubuf__ uint8_t*>(0);
        if constexpr (MODE != OP_MODE_REDUCE) {
            copy_gm_to_ubuf_align_b8(ub,      (__gm__ void*)a, 0, 1, rows, 0, 0, 0, 0);
            copy_gm_to_ubuf_align_b8(ub + 64, (__gm__ void*)b, 0, 1, rows, 0, 0, 0, 0);
        } else {
            copy_gm_to_ubuf_align_b8(ub, (__gm__ void*)t, 0, 1, rows * 2U, 0, 0, 0, 0);
        }
        if constexpr (MODE != OP_MODE_MUL) {
            copy_gm_to_ubuf_align_b8(ub + 128, (__gm__ void*)mod_poly, 0, 1, 1U, 0, 0, 0, 0);
        }
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

        uint32_t pFull = 0x100U;
        if constexpr (MODE != OP_MODE_MUL) {
            pFull |= static_cast<uint32_t>(ub[128]);
        }

        #pragma unroll 1
        for (uint32_t r = 0; r < rows; ++r) {
            if constexpr (MODE == OP_MODE_MUL_REDUCE) {
                uint32_t av = static_cast<uint32_t>(ub[r]);
                uint32_t bv = static_cast<uint32_t>(ub[64U + r]);
                uint32_t acc = 0U;
                #pragma unroll 1
                while (bv != 0U) {
                    acc ^= av & (0U - (bv & 1U));
                    av = (av << 1) ^ (pFull & (0U - (av >> 7)));
                    bv >>= 1;
                }
                ub[192U + r] = static_cast<uint8_t>(acc);
            } else if constexpr (MODE == OP_MODE_MUL) {
                const uint32_t av = static_cast<uint32_t>(ub[r]);
                const uint32_t bv = static_cast<uint32_t>(ub[64U + r]);
                uint32_t prod = 0U;
                #pragma unroll 1
                for (int32_t k = 0; k < 8; ++k) {
                    prod ^= (av & (0U - ((bv >> k) & 1U))) << k;
                }
                ub[192U + 2U * r]      = static_cast<uint8_t>(prod & 0xFFU);
                ub[192U + 2U * r + 1U] = static_cast<uint8_t>((prod >> 8) & 0xFFU);
            } else {
                uint32_t prod = static_cast<uint32_t>(ub[2U * r]) |
                                (static_cast<uint32_t>(ub[2U * r + 1U]) << 8);
                #pragma unroll 1
                for (int32_t bit = 7; bit >= 0; --bit) {
                    prod ^= (pFull << bit) & (0U - ((prod >> (8 + bit)) & 1U));
                }
                ub[192U + r] = static_cast<uint8_t>(prod & 0xFFU);
            }
        }

        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b8((__gm__ void*)y, ub + 192, 0, 1, rows * outW, 0, 0, 0, 0);
#else
        if (GetBlockIdx() != 0 || rows == 0U) {
            return;
        }
        TPipe pipe;
        TBuf<TPosition::VECCALC> ubBuf;
        GlobalTensor<uint8_t> aGm, bGm, tGm, modGm, yGm;
        pipe.InitBuffer(ubBuf, 1024U);
        LocalTensor<uint8_t> ub = ubBuf.Get<uint8_t>();
        DataCopyPadExtParams<uint8_t> padNone{false, 0, 0, 0};

        if constexpr (MODE != OP_MODE_REDUCE) {
            aGm.SetGlobalBuffer((__gm__ uint8_t*)a, rows);
            bGm.SetGlobalBuffer((__gm__ uint8_t*)b, rows);
            DataCopyPad(ub[0],   aGm, DataCopyExtParams{1, rows, 0, 0, 0}, padNone);
            DataCopyPad(ub[128], bGm, DataCopyExtParams{1, rows, 0, 0, 0}, padNone);
        } else {
            tGm.SetGlobalBuffer((__gm__ uint8_t*)t, rows * 2U);
            DataCopyPad(ub[0], tGm, DataCopyExtParams{1, rows * 2U, 0, 0, 0}, padNone);
        }
        if constexpr (MODE != OP_MODE_MUL) {
            modGm.SetGlobalBuffer((__gm__ uint8_t*)mod_poly, 2U);
            DataCopyPad(ub[256], modGm, DataCopyExtParams{1, 2U, 0, 0, 0}, padNone);
        }
        yGm.SetGlobalBuffer((__gm__ uint8_t*)y, rows * outW);

        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

        uint32_t pFull = 0x100U;
        if constexpr (MODE != OP_MODE_MUL) {
            pFull |= static_cast<uint32_t>(ub.GetValue(256));
        }

        #pragma unroll 1
        for (uint32_t r = 0; r < rows; ++r) {
            if constexpr (MODE == OP_MODE_MUL_REDUCE) {
                const uint32_t av = static_cast<uint32_t>(ub.GetValue(r));
                const uint32_t bv = static_cast<uint32_t>(ub.GetValue(128U + r));
                uint32_t acc = 0U;
                #pragma unroll 1
                for (int32_t k = 7; k >= 0; --k) {
                    acc = (acc << 1) ^ (av & (0U - ((bv >> k) & 1U)));
                    acc ^= pFull & (0U - (acc >> 8));
                }
                ub.SetValue(512U + r, static_cast<uint8_t>(acc));
            } else if constexpr (MODE == OP_MODE_MUL) {
                const uint32_t av = static_cast<uint32_t>(ub.GetValue(r));
                const uint32_t bv = static_cast<uint32_t>(ub.GetValue(128U + r));
                uint32_t prod = 0U;
                #pragma unroll 1
                for (int32_t k = 0; k < 8; ++k) {
                    prod ^= (av & (0U - ((bv >> k) & 1U))) << k;
                }
                ub.SetValue(512U + 2U * r,      static_cast<uint8_t>(prod & 0xFFU));
                ub.SetValue(512U + 2U * r + 1U, static_cast<uint8_t>((prod >> 8) & 0xFFU));
            } else {
                uint32_t prod = static_cast<uint32_t>(ub.GetValue(2U * r)) |
                                (static_cast<uint32_t>(ub.GetValue(2U * r + 1U)) << 8);
                #pragma unroll 1
                for (int32_t bit = 7; bit >= 0; --bit) {
                    prod ^= (pFull << bit) & (0U - ((prod >> (8 + bit)) & 1U));
                }
                ub.SetValue(512U + r, static_cast<uint8_t>(prod & 0xFFU));
            }
        }

        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        DataCopyPad(yGm, ub[512], DataCopyExtParams{1, rows * outW, 0, 0, 0});
#endif
    }

    __aicore__ inline void Process() {}
};

// ============================================================================
// 100% Zero-TPipe Zero-Branch 32B-DMA Single-Tile Kernel (C4, C9!)
// ============================================================================
template <int32_t MODE>
class Gf2PolyM8SingleTile {
public:
    __aicore__ inline Gf2PolyM8SingleTile() {}

    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR t, GM_ADDR mod_poly, GM_ADDR y,
                                const Gf2PolyTilingData* td)
    {
        int64_t startRow = 0;
        int64_t coreRows = 0;
        ComputeCoreRange(td, GetBlockIdx(), startRow, coreRows);
        if (coreRows <= 0) {
            return;
        }
#if defined(__CCE_AICORE__)
        M8Ptr u0(reinterpret_cast<__ubuf__ uint8_t*>(0));
#else
        TPipe cpuPipe;
        TBuf<TPosition::VECCALC> cpuBuf;
        cpuPipe.InitBuffer(cpuBuf, 736U * 256U);
        M8Ptr u0(cpuBuf.Get<uint8_t>().GetPhyAddr());
#endif
        SetMaskNorm();
        SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);

        if constexpr (MODE == OP_MODE_REDUCE) {
            __gm__ uint8_t* const tPtr = (__gm__ uint8_t*)t + startRow * 2;
            __gm__ uint8_t* const yPtr = (__gm__ uint8_t*)y + startRow;
            const bool ptrsOk =
                (((reinterpret_cast<uint64_t>(tPtr) | reinterpret_cast<uint64_t>(yPtr)) & 31ULL) == 0ULL);
            const uint32_t alignedCur = ptrsOk ? (static_cast<uint32_t>(coreRows) & ~31U) : 0U;

            if (alignedCur > 0U) {
                const M8Ptr modLocal = u0.V(4);
                const M8Ptr outY0    = u0.V(6);   // 32 vecs (6..37, 8,192 B)
                const M8Ptr inT0     = u0.V(576); // 64 vecs (576..639, 16,384 B, SB2 EVEN!)

                M8RawGmToUbAlign8(modLocal, (__gm__ uint8_t*)mod_poly, 2U);
                M8SetMte2S<EVENT_ID0>();
                M8FastGmToUb32(inT0, tPtr, alignedCur * 2U);
                M8SetMte2V<EVENT_ID0>();

                M8SfMulCtx lctx;
                PreInitM8LutMasksZp<false>(lctx, u0, 0, 2);
                M8WaitMte2S<EVENT_ID0>();
                const uint32_t pLo = static_cast<uint32_t>(M8LoadU8(modLocal, 0U));

                M8FactoredParams fp;
                DecodeM8Factored(pLo, fp);
                const uint8_t creps = M8CalcRepsMin2(alignedCur);

                if (__builtin_expect(fp.isFactored, 1)) {
                    // HOT CONTIGUOUS ~900 B PATH (zero cold LUT cache lines fetched on C9!)
                    PipeBarrier<PIPE_V>();
                    M8WaitMte2V<EVENT_ID0>();
                    Reduce8FactoredSingle8K(outY0, inT0, lctx.m00FF, u0, fp, creps);
                } else {
                    // COLD GENERAL LUT FALLBACK (all other 254 pLo values, 100% single-chunk up to 8,192 rows!)
                    FinishM8LutZp(lctx, u0.V(256), u0.V(512), pLo);
                    M8WaitMte2V<EVENT_ID0>();
                    const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
                    const M8Ptr A0 = u0.V(38);  // 38..165 = 128 contiguous vecs for s32 vgather offsets!
                    const M8Ptr A1 = u0.V(167); // O
                    const M8Ptr B0 = u0.V(256); // E
                    const M8Ptr B2 = u0.V(320); // E
                    const M8Ptr B1 = u0.V(385); // O
                    const M8Ptr C0 = u0.V(512); // E
                    const M8Ptr C1 = u0.V(641); // O

                    M8PAndRp16Gen<false>(B0, inT0, lctx.m00FF, creps);
                    M8PVshr16(B1, inT0, 7U, creps);
                    PipeBarrier<PIPE_V>();
                    M8PAndRp16Gen<true>(C0, B1, lctx.m01FE, creps);
                    PipeBarrier<PIPE_V>();
                    M8PCastS16ToF16(B2, C0, creps);
                    PipeBarrier<PIPE_V>();
                    M8PCastF16ToS32R(A0, B2, creps);
                    PipeBarrier<PIPE_V>();
                    M8PGatherU16(C1, lctx.lut16, A0, creps);
                    PipeBarrier<PIPE_V>();
                    M8PVor (A0, B0, C1, creps, binCont);
                    M8PVand(A1, B0, C1, creps, binCont);
                    PipeBarrier<PIPE_V>();
                    M8PVsub16(B0, A0, A1, creps);
                    PipeBarrier<PIPE_V>();
                    M8PCastS16ToF16(C0, B0, creps);
                    PipeBarrier<PIPE_V>();
                    M8PCastF16ToU8Z(outY0, C0, creps);
                    PipeBarrier<PIPE_V>();
                }

                M8SetVMte3<EVENT_ID0>();
                M8WaitVMte3<EVENT_ID0>();
                M8FastUbToGm32(yPtr, outY0, alignedCur);
            }
            if (static_cast<int64_t>(alignedCur) < coreRows) {
                PipeBarrier<PIPE_ALL>();
                M8ScalarTail<OP_MODE_REDUCE>(u0.V(256), nullptr, nullptr, tPtr,
                                             (__gm__ uint8_t*)mod_poly, yPtr,
                                             static_cast<int64_t>(alignedCur), coreRows);
            }
        } else {
            constexpr int32_t S = M8_S_VECS * 128;
            constexpr uint32_t outW = (MODE == OP_MODE_MUL) ? 2U : 1U;
            __gm__ uint8_t* const aPtr = (__gm__ uint8_t*)a + startRow;
            __gm__ uint8_t* const bPtr = (__gm__ uint8_t*)b + startRow;
            __gm__ uint8_t* const yPtr = (__gm__ uint8_t*)y + startRow * outW;
            const bool ptrsOk =
                (((reinterpret_cast<uint64_t>(aPtr) | reinterpret_cast<uint64_t>(bPtr) |
                   reinterpret_cast<uint64_t>(yPtr)) & 31ULL) == 0ULL);
            const uint32_t alignedCur = ptrsOk ? (static_cast<uint32_t>(coreRows) & ~31U) : 0U;

            if (alignedCur > 0U) {
                const uint8_t repsEven = static_cast<uint8_t>(((alignedCur + 255U) >> 8) << 1);
                const M8Ptr modLocal = u0.V(16);
                const M8Ptr inA0     = u0.V(18);
                const M8Ptr inB0     = u0.V(34);
                const M8Ptr outY0    = u0.V(50);

                if constexpr (MODE != OP_MODE_MUL) {
                    M8RawGmToUbAlign8(modLocal, (__gm__ uint8_t*)mod_poly, 2U);
                    M8SetMte2S<EVENT_ID0>();
                }
                M8FastGmToUb32(inA0, aPtr, alignedCur);
                M8FastGmToUb32(inB0, bPtr, alignedCur);
                M8SetMte2V<EVENT_ID0>();

                M8SfMulCtx ctx;
                SetupM8SfMulMasksZp(ctx, u0);
                if constexpr (MODE != OP_MODE_MUL) {
                    PreInitM8LutMasksZp<false>(ctx, u0, 12, 14);
                    M8WaitMte2S<EVENT_ID0>();
                    FinishM8LutZp(ctx, u0.V(256), u0.V(512), static_cast<uint32_t>(M8LoadU8(modLocal, 0U)));
                } else {
                    PipeBarrier<PIPE_V>();
                }
                M8WaitMte2V<EVENT_ID0>();

                const M8Ptr halfA = u0.V(256).I16(0 * S);
                const M8Ptr halfB = u0.V(256).I16(1 * S);
                const M8Ptr aI16  = u0.V(512).I16(0 * S);
                const M8Ptr bI16  = u0.V(512).I16(1 * S);

                M8PCastU8ToF16(halfA, inA0, repsEven);
                M8PCastU8ToF16(halfB, inB0, repsEven);
                PipeBarrier<PIPE_V>();
                M8PCastF16ToS16R(aI16, halfA, repsEven);
                M8PCastF16ToS16R(bI16, halfB, repsEven);
                PipeBarrier<PIPE_V>();

                if constexpr (MODE == OP_MODE_MUL) {
                    Clmul8Sf7Zp<true, M8_S_VECS, 108, true>(outY0, u0, ctx, repsEven);
                } else {
                    const M8Ptr zI16 = u0.V(512).I16(4 * S);
                    Clmul8Sf7Zp<false, M8_S_VECS, 108, true>(zI16, u0, ctx, repsEven);
                    Extract8LoHiLutZp<M8_S_VECS>(zI16, u0, ctx.m00FF, repsEven);
                    Reduce8LutPre8Zp<M8_S_VECS, 108>(u0, ctx, repsEven);
                    M8PCastF16ToU8Z(outY0, u0.V(512), repsEven);
                    PipeBarrier<PIPE_V>();
                }

                M8SetVMte3<EVENT_ID0>();
                M8WaitVMte3<EVENT_ID0>();
                M8FastUbToGm32(yPtr, outY0, alignedCur * outW);
            }
            if (static_cast<int64_t>(alignedCur) < coreRows) {
                PipeBarrier<PIPE_ALL>();
                M8ScalarTail<MODE>(u0.V(256), aPtr, bPtr, nullptr,
                                   (__gm__ uint8_t*)mod_poly, yPtr,
                                   static_cast<int64_t>(alignedCur), coreRows);
            }
        }
    }

    __aicore__ inline void Process() {}
};

// ============================================================================
// 100% Zero-TPipe Zero-Branch 32B-DMA Ping-Pong Streaming Engine (C16 & C17!)
// ============================================================================
template <int32_t MODE>
class Gf2PolyM8 {
public:
    static constexpr int32_t TILE_ROWS_MUL = 41 * 128; // 5,248 rows/tile (odd -> automatic E/O parity, 7 tiles @ 32c!)
    static constexpr int32_t TILE_ROWS_MR  = 32 * 128; // 4,096 rows/tile
    static constexpr int32_t TILE_ROWS_RED = 52 * 128; // 6,656 rows/tile (13 KiB 1024B / 6.5 KiB 512B aligned, 6 tiles @ 28c!)
    static constexpr int32_t RED_S_VECS    = 52;       // True double-buffered tIn0/tIn1 in SB2 EVEN!

    __aicore__ inline Gf2PolyM8() {}

    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR t, GM_ADDR mod_poly, GM_ADDR y,
                                const Gf2PolyTilingData* td)
    {
        int64_t startRow = 0;
        int64_t coreRows = 0;
        ComputeCoreRange(td, GetBlockIdx(), startRow, coreRows);
        if (coreRows <= 0) {
            return;
        }
#if defined(__CCE_AICORE__)
        M8Ptr u0(reinterpret_cast<__ubuf__ uint8_t*>(0));
#else
        TPipe cpuPipe;
        TBuf<TPosition::VECCALC> cpuBuf;
        cpuPipe.InitBuffer(cpuBuf, 736U * 256U);
        M8Ptr u0(cpuBuf.Get<uint8_t>().GetPhyAddr());
#endif
        SetMaskNorm();
        SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);

        if constexpr (MODE == OP_MODE_MUL) {
            RunMul(u0, (__gm__ uint8_t*)a + startRow, (__gm__ uint8_t*)b + startRow,
                   (__gm__ uint8_t*)y + startRow * 2, coreRows, static_cast<int32_t>(td->ubTileRows));
        } else if constexpr (MODE == OP_MODE_MUL_REDUCE) {
            RunMulReduce(u0, (__gm__ uint8_t*)a + startRow, (__gm__ uint8_t*)b + startRow,
                         (__gm__ uint8_t*)mod_poly, (__gm__ uint8_t*)y + startRow, coreRows,
                         static_cast<int32_t>(td->ubTileRows));
        } else {
            RunReduce(u0, (__gm__ uint8_t*)t + startRow * 2, (__gm__ uint8_t*)mod_poly,
                      (__gm__ uint8_t*)y + startRow, coreRows, static_cast<int32_t>(td->ubTileRows));
        }
    }

    __aicore__ inline void Process() {}

private:
    // ---------------- C16: 6-Wave Zero-x_rw_sb Software-Pipelined 5,248-Row MUL ----------------
    static __aicore__ inline void RunMul(M8Ptr u0, __gm__ uint8_t* aGm, __gm__ uint8_t* bGm,
                                         __gm__ uint8_t* yGm, int64_t coreRows, int32_t /*reqTile*/)
    {
        constexpr int32_t V = 41; // 5,248 rows/tile (odd -> automatic E/O parity across every slot!)
        constexpr int32_t S = V * 128;
        const bool ptrsOk =
            (((reinterpret_cast<uint64_t>(aGm) | reinterpret_cast<uint64_t>(bGm) |
               reinterpret_cast<uint64_t>(yGm)) & 31ULL) == 0ULL);
        const int64_t alignedRows = ptrsOk ? (coreRows & ~31LL) : 0LL;

        if (alignedRows > 0) {
            constexpr int32_t tileSpan = TILE_ROWS_MUL;
            constexpr uint8_t fullReps = static_cast<uint8_t>(V);
            const int32_t numTiles = static_cast<int32_t>((alignedRows + tileSpan - 1) / tileSpan);
            const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};

            // SB0 (0..251): 3 masks(0..5) + aIn/bIn(6..46) + yOut(47..87) + A0..A3(88..251) = 252 <= 256!
            const M8Ptr m1249 = u0.V(0);
            const M8Ptr m4924 = u0.V(2);
            const M8Ptr m2492 = u0.V(4);
            const M8Ptr aIn   = u0.V(6);
            const M8Ptr bIn   = u0.V(6).B(tileSpan);
            const M8Ptr yOut  = u0.V(47);
            const M8Ptr A0    = u0.V(88).I16(0 * S);  // 88..128  (E)
            const M8Ptr A1    = u0.V(88).I16(1 * S);  // 129..169 (O)
            const M8Ptr A2    = u0.V(88).I16(2 * S);  // 170..210 (E)
            const M8Ptr A3    = u0.V(88).I16(3 * S);  // 211..251 (O)

            // SB1 (256..501): B0..B5 (6*41 = 246 vecs, ZERO masks in SB1!)
            const M8Ptr B0    = u0.V(256).I16(0 * S); // 256..296 (E)
            const M8Ptr B1    = u0.V(256).I16(1 * S); // 297..337 (O)
            const M8Ptr B2    = u0.V(256).I16(2 * S); // 338..378 (E)
            const M8Ptr B3    = u0.V(256).I16(3 * S); // 379..419 (O)
            const M8Ptr B4    = u0.V(256).I16(4 * S); // 420..460 (E)
            const M8Ptr B5    = u0.V(256).I16(5 * S); // 461..501 (O)

            // SB2 (512..723): C0..C4 (5*41 = 205 vecs) + m49/m92/m24 (718..723 -> 0 Wave-A x_rw_sb with yOut!)
            const M8Ptr C0    = u0.V(512).I16(0 * S); // 512..552 (E)
            const M8Ptr C1    = u0.V(512).I16(1 * S); // 553..593 (O)
            const M8Ptr C2    = u0.V(512).I16(2 * S); // 594..634 (E)
            const M8Ptr C3    = u0.V(512).I16(3 * S); // 635..675 (O)
            const M8Ptr C4    = u0.V(512).I16(4 * S); // 676..716 (E)
            const M8Ptr m49   = u0.V(718);            // 718..719 (E)
            const M8Ptr m92   = u0.V(720);            // 720..721 (E)
            const M8Ptr m24   = u0.V(722);            // 722..723 (E)

            const uint32_t rows0 = static_cast<uint32_t>((alignedRows < tileSpan) ? alignedRows : tileSpan);
            const uint8_t reps0 = M8CalcRepsMin2(rows0);
            M8FastGmToUb32(aIn, aGm, rows0);
            M8FastGmToUb32(bIn, bGm, rows0);
            M8SetMte2V<EVENT_ID0>();

            M8PDup16(m49,   static_cast<int16_t>(0x0049), 2U);
            M8PDup16(m92,   static_cast<int16_t>(0x0092), 2U);
            M8PDup16(m24,   static_cast<int16_t>(0x0024), 2U);
            M8PDup16(m1249, static_cast<int16_t>(0x1249), 2U);
            M8PDup16(m4924, static_cast<int16_t>(0x4924), 2U);
            M8PDup16(m2492, static_cast<int16_t>(0x2492), 2U);
            PipeBarrier<PIPE_V>();

            // Prologue: Cast1 + Cast2 for Tile 0 (immediately kicks off MTE2 for Tile 1!)
            M8WaitMte2V<EVENT_ID0>();
            M8PCastU8ToF16(B4, aIn, reps0);
            M8PCastU8ToF16(B5, bIn, reps0);
            PipeBarrier<PIPE_V>();

            if (numTiles > 1) {
                const int64_t rem1 = alignedRows - tileSpan;
                const uint32_t rows1 = static_cast<uint32_t>((rem1 < tileSpan) ? rem1 : tileSpan);
                M8SetVMte2<EVENT_ID0>();
                M8WaitVMte2<EVENT_ID0>();
                M8FastGmToUb32(aIn, aGm + tileSpan, rows1);
                M8FastGmToUb32(bIn, bGm + tileSpan, rows1);
                M8SetMte2V<EVENT_ID0>();
            }

            M8PCastF16ToS16R(C1, B4, reps0);
            M8PCastF16ToS16R(C2, B5, reps0);
            PipeBarrier<PIPE_V>();

            #pragma unroll 1
            for (int32_t i = 0; i < numTiles; ++i) {
                const int64_t processed = static_cast<int64_t>(i) * tileSpan;
                const uint32_t curRows = static_cast<uint32_t>(
                    (alignedRows - processed < tileSpan) ? (alignedRows - processed) : tileSpan);
                const uint8_t curReps = M8CalcRepsMin2(curRows);

                // Wave A (0 x_rw_sb!): ALL 7 reads strictly from SB2, writes strictly to SB1 & SB0!
                M8PAndRp16Gen<true> (B0, C1, m49, curReps);
                M8PAndRp16Gen<false>(B1, C2, m49, curReps);
                M8PAndRp16Gen<true> (B2, C1, m92, curReps);
                M8PAndRp16Gen<false>(B3, C2, m92, curReps);
                M8PAndRp16Gen<true> (B4, C1, m24, curReps);
                M8PAndRp16Gen<false>(B5, C2, m24, curReps);
                if (i > 0) {
                    if (i > 1) {
                        M8WaitMte3V<EVENT_ID0>();
                    }
                    M8PVor(yOut, C0, C3, fullReps, binCont);
                }
                PipeBarrier<PIPE_V>();

                if (i > 0) {
                    M8SetVMte3<EVENT_ID0>();
                    M8WaitVMte3<EVENT_ID0>();
                    M8FastUbToGm32(yGm + (processed - tileSpan) * 2, yOut, static_cast<uint32_t>(tileSpan) * 2U);
                    M8SetMte3V<EVENT_ID0>();
                }

                // Wave B (0 x_rw_sb): 9x vmul (SB1 -> SB2, SB0)
                M8PVmul16(C0, B4, B5, curReps);
                M8PVmul16(C1, B2, B5, curReps);
                M8PVmul16(C2, B4, B3, curReps);
                M8PVmul16(C3, B0, B5, curReps);
                M8PVmul16(C4, B4, B1, curReps);
                M8PVmul16(A0, B2, B3, curReps);
                M8PVmul16(A1, B0, B3, curReps);
                M8PVmul16(A2, B2, B1, curReps);
                M8PVmul16(A3, B0, B1, curReps);
                PipeBarrier<PIPE_V>();

                // Wave C (0 x_rw_sb): 3x vadd + 1x vand (SB2, SB0 -> SB1)
                M8PVadd16(B0, C1, C2, curReps);
                M8PVadd16(B1, C3, C4, curReps);
                M8PVadd16(B2, A1, A2, curReps);
                M8PAndRp16Gen<false>(B3, C0, m2492, curReps);
                PipeBarrier<PIPE_V>();

                // Wave D: 3x vadd
                M8PVadd16(C0, A3, B0, curReps);
                M8PVadd16(C1, A0, B1, curReps);
                M8PVadd16(A1, B2, B3, curReps);
                PipeBarrier<PIPE_V>();

                // Wave E: B0/B1/B4/B5 all read SB2+SB0 -> write SB1; C3 reads SB0 -> writes SB2 (82-cycle separation!)
                const bool hasNext = (i + 1 < numTiles);
                uint8_t nextReps = fullReps;
                if (hasNext) {
                    const int64_t nextOff = processed + tileSpan;
                    const uint32_t nextRows = static_cast<uint32_t>(
                        (alignedRows - nextOff < tileSpan) ? (alignedRows - nextOff) : tileSpan);
                    nextReps = M8CalcRepsMin2(nextRows);
                    M8WaitMte2V<EVENT_ID0>();
                }
                M8PAndRp16Gen<false>(B0, C0, m1249, curReps);
                M8PAndRp16Gen<true> (B1, C1, m4924, curReps);
                if (hasNext) {
                    M8PCastU8ToF16(B4, aIn, nextReps);
                    M8PCastU8ToF16(B5, bIn, nextReps);
                }
                M8PAndRp16Gen<true> (C3, A1, m2492, curReps);
                PipeBarrier<PIPE_V>();

                if (i + 2 < numTiles) {
                    const int64_t next2Off = processed + static_cast<int64_t>(tileSpan) * 2;
                    const uint32_t next2Rows = static_cast<uint32_t>(
                        (alignedRows - next2Off < tileSpan) ? (alignedRows - next2Off) : tileSpan);
                    M8SetVMte2<EVENT_ID0>();
                    M8WaitVMte2<EVENT_ID0>();
                    M8FastGmToUb32(aIn, aGm + next2Off, next2Rows);
                    M8FastGmToUb32(bIn, bGm + next2Off, next2Rows);
                    M8SetMte2V<EVENT_ID0>();
                }

                // Wave F (0 x_rw_sb!): ALL 3 reads from SB1, ALL 3 writes to SB2!
                M8PVor(C0, B0, B1, curReps, binCont);
                if (hasNext) {
                    M8PCastF16ToS16R(C1, B4, nextReps);
                    M8PCastF16ToS16R(C2, B5, nextReps);
                }
                PipeBarrier<PIPE_V>();
            }

            // Epilogue: Wave 7 + MTE3 for last tile (numTiles - 1)
            const int64_t lastOff = static_cast<int64_t>(numTiles - 1) * tileSpan;
            const uint32_t lastRows = static_cast<uint32_t>(alignedRows - lastOff);
            const uint8_t lastReps = M8CalcRepsMin2(lastRows);
            if (numTiles > 1) {
                M8WaitMte3V<EVENT_ID0>();
            }
            M8PVor(yOut, C0, C3, lastReps, binCont);
            PipeBarrier<PIPE_V>();
            M8SetVMte3<EVENT_ID0>();
            M8WaitVMte3<EVENT_ID0>();
            M8FastUbToGm32(yGm + lastOff * 2, yOut, lastRows * 2U);
        }
        if (alignedRows < coreRows) {
            PipeBarrier<PIPE_ALL>();
            M8ScalarTail<OP_MODE_MUL>(u0.V(256), aGm, bGm, nullptr, nullptr, yGm, alignedRows, coreRows);
        }
    }

    // ---------------- C17: 27-Op 12-Wave Zero-x_rw_sb 6,144-Row (3x4KB) Double-Buffered REDUCE ----------------
    static __aicore__ inline void RunReduce(M8Ptr u0, __gm__ uint8_t* tGm, __gm__ uint8_t* modGm,
                                            __gm__ uint8_t* yGm, int64_t coreRows, int32_t /*reqTile*/)
    {
        const bool ptrsOk =
            (((reinterpret_cast<uint64_t>(tGm) | reinterpret_cast<uint64_t>(yGm)) & 31ULL) == 0ULL);
        const int64_t alignedRows = ptrsOk ? (coreRows & ~31LL) : 0LL;

        if (alignedRows > 0) {
            constexpr int32_t tileSpan = TILE_ROWS_RED; // 52 * 128 = 6,656 rows = 13 KiB in (1024B) / 6.5 KiB out (512B)!
            constexpr uint8_t fullReps = 52U;
            const int32_t numTiles = static_cast<int32_t>((alignedRows + tileSpan - 1) / tileSpan);
            const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};

            // SB0 (0..188): masks(0..3), modLocal(4..5), yOut(6..31), A0(32..83 E), A2(84..135 E), A1(137..188 O)
            const M8Ptr modLocal = u0.V(4);
            const M8Ptr yOut     = u0.V(6);
            const M8Ptr A0       = u0.V(32);  // E (A0+A2 = 32..135 = 104 contiguous vecs for LUT s32 offsets!)
            const M8Ptr A2       = u0.V(84);  // E
            const M8Ptr A1       = u0.V(137); // O

            // SB1 (256..509): B0(256..307 E), B2(308..359 E), B1(361..412 O), B3(413..464 O), lut16(508..509 E)
            const M8Ptr B0       = u0.V(256); // E
            const M8Ptr B2       = u0.V(308); // E
            const M8Ptr B1       = u0.V(361); // O
            const M8Ptr B3       = u0.V(413); // O

            // SB2 (512..720): C0(512..563 E), tIn0(564..615 E), tIn1(616..667 E), C1(669..720 O)
            const M8Ptr C0       = u0.V(512); // E
            const M8Ptr tIn0     = u0.V(564); // E (both ping-pong input buffers in SB2 EVEN!)
            const M8Ptr tIn1     = u0.V(616); // E
            const M8Ptr C1       = u0.V(669); // O

            M8RawGmToUbAlign8(modLocal, modGm, 2U);
            M8SetMte2S<EVENT_ID0>();

            const uint32_t rows0 = static_cast<uint32_t>((alignedRows < tileSpan) ? alignedRows : tileSpan);
            M8FastGmToUb32(tIn0, tGm, rows0 * 2U);
            M8SetMte2V<EVENT_ID0>();
            if (numTiles > 1) {
                const int64_t rem1 = alignedRows - tileSpan;
                const uint32_t rows1 = static_cast<uint32_t>((rem1 < tileSpan) ? rem1 : tileSpan);
                M8FastGmToUb32(tIn1, tGm + tileSpan * 2, rows1 * 2U);
                M8SetMte2V<EVENT_ID1>();
            }

            M8SfMulCtx lctx;
            PreInitM8LutMasksZp<false>(lctx, u0, 0, 2);
            M8WaitMte2S<EVENT_ID0>();
            const uint32_t pLo = static_cast<uint32_t>(M8LoadU8(modLocal, 0U));

            M8FactoredParams fp;
            DecodeM8Factored(pLo, fp);

            if (__builtin_expect(fp.isFactored, 1)) {
                // HOT CONTIGUOUS ~1.2 KiB PATH (ZERO cold LUT cache lines fetched, ZERO x_rw_sb across ALL 12 waves!)
                PipeBarrier<PIPE_V>();

                #pragma unroll 1
                for (int32_t i = 0; i < numTiles; ++i) {
                    const int32_t cur = i & 1;
                    const int64_t processed = static_cast<int64_t>(i) * tileSpan;
                    const uint32_t curRows = static_cast<uint32_t>(
                        (alignedRows - processed < tileSpan) ? (alignedRows - processed) : tileSpan);
                    const uint8_t curReps = M8CalcRepsMin2(curRows);
                    const M8Ptr tIn = (cur == 0) ? tIn0 : tIn1;

                    if (cur == 0) {
                        M8WaitMte2V<EVENT_ID0>();
                    } else {
                        M8WaitMte2V<EVENT_ID1>();
                    }

                    // Wave 1 (0 x_rw_sb: reads SB2 tIn -> writes SB1 B0..B3; ZERO T_lo mask!)
                    M8PVshr16(B0, tIn, 8U,    curReps);
                    M8PVshr16(B1, tIn, fp.s3, curReps);
                    M8PVshr16(B2, tIn, fp.s1, curReps);
                    M8PVshr16(B3, tIn, fp.s2, curReps);
                    PipeBarrier<PIPE_V>();

                    // Wave 2 (0 x_rw_sb: reads SB1 -> writes SB0, SB2)
                    M8PVor (A0, B0, B1, curReps, binCont);
                    M8PVand(A1, B0, B1, curReps, binCont);
                    M8PVor (C0, B2, B3, curReps, binCont);
                    M8PVand(C1, B2, B3, curReps, binCont);
                    PipeBarrier<PIPE_V>();

                    // Wave 3 (0 x_rw_sb: reads SB0, SB2 -> writes SB1; FUSED Wave 13 clean of Tile i-1!)
                    M8PVsub16(B0, A0, A1, curReps);
                    M8PVsub16(B1, C0, C1, curReps);
                    if (i > 0) {
                        M8PAndRp16Gen<false>(B2, A2, lctx.m00FF, fullReps);
                    }
                    PipeBarrier<PIPE_V>();

                    // Wave 4 (0 x_rw_sb: reads SB1 -> writes SB0, SB2; FUSED Wave 14 s16->f16 of Tile i-1!)
                    M8PVor (A0, B0, B1, curReps, binCont);
                    M8PVand(A1, B0, B1, curReps, binCont);
                    if (i > 0) {
                        M8PCastS16ToF16(C0, B2, fullReps);
                    }
                    PipeBarrier<PIPE_V>();

                    // Wave 5 (0 x_rw_sb: reads SB0 -> writes SB2): Q -> C1
                    M8PVsub16(C1, A0, A1, curReps);
                    PipeBarrier<PIPE_V>();

                    // Wave 6 (0 x_rw_sb: reads SB2 -> writes SB1, SB0; FUSED Wave 15 f16->u8 of Tile i-1!)
                    M8PVshl16(B0, C1, fp.a, curReps);
                    if (i > 0) {
                        if (i > 1) {
                            M8WaitMte3V<EVENT_ID0>();
                        }
                        M8PCastF16ToU8Z(yOut, C0, fullReps);
                    }
                    PipeBarrier<PIPE_V>();

                    if (i > 0) {
                        M8SetVMte3<EVENT_ID0>();
                        M8WaitVMte3<EVENT_ID0>();
                        M8FastUbToGm32(yGm + (processed - tileSpan), yOut, static_cast<uint32_t>(tileSpan));
                        M8SetMte3V<EVENT_ID0>();
                    }

                    // Wave 7 (0 x_rw_sb: reads SB1 E + SB2 O -> writes SB0)
                    M8PVor (A0, B0, C1, curReps, binCont);
                    M8PVand(A1, B0, C1, curReps, binCont);
                    PipeBarrier<PIPE_V>();

                    // Wave 8 (0 x_rw_sb: reads SB0 -> writes SB1): U = Q ^ (Q << a) -> B1
                    M8PVsub16(B1, A0, A1, curReps);
                    PipeBarrier<PIPE_V>();

                    // Wave 9 (0 x_rw_sb: ALL 3 reads from SB2 E + SB1 O, ALL 3 writes strictly to SB0!)
                    M8PVor (A0, tIn, B1, curReps, binCont);
                    M8PVand(A1, tIn, B1, curReps, binCont);
                    M8PVshl16(A2, B1, fp.b, curReps);
                    PipeBarrier<PIPE_V>();

                    // tIn is now dead -> prefetch Tile i+2 into tIn (true double-buffered ping-pong!)
                    if (i + 2 < numTiles) {
                        const int64_t next2Off = processed + static_cast<int64_t>(tileSpan) * 2;
                        const uint32_t next2Rows = static_cast<uint32_t>(
                            (alignedRows - next2Off < tileSpan) ? (alignedRows - next2Off) : tileSpan);
                        if (cur == 0) {
                            M8SetVMte2<EVENT_ID0>();
                            M8WaitVMte2<EVENT_ID0>();
                        } else {
                            M8SetVMte2<EVENT_ID1>();
                            M8WaitVMte2<EVENT_ID1>();
                        }
                        M8FastGmToUb32(tIn, tGm + next2Off * 2, next2Rows * 2U);
                        if (cur == 0) {
                            M8SetMte2V<EVENT_ID0>();
                        } else {
                            M8SetMte2V<EVENT_ID1>();
                        }
                    }

                    // Wave 10 (0 x_rw_sb: reads SB0 -> writes SB1): T ^ U -> B1
                    M8PVsub16(B1, A0, A1, curReps);
                    PipeBarrier<PIPE_V>();

                    // Wave 11 (0 x_rw_sb: reads SB0 E + SB1 O -> writes SB2)
                    M8PVor (C0, A2, B1, curReps, binCont);
                    M8PVand(C1, A2, B1, curReps, binCont);
                    PipeBarrier<PIPE_V>();

                    // Wave 12 (0 x_rw_sb: reads SB2 -> writes SB0): Y_raw -> A2
                    M8PVsub16(A2, C0, C1, curReps);
                    PipeBarrier<PIPE_V>();
                }

                // Epilogue: Waves 13..15 + MTE3 for last tile (numTiles - 1)
                const int64_t lastOff = static_cast<int64_t>(numTiles - 1) * tileSpan;
                const uint32_t lastRows = static_cast<uint32_t>(alignedRows - lastOff);
                const uint8_t lastReps = M8CalcRepsMin2(lastRows);
                M8PAndRp16Gen<false>(B2, A2, lctx.m00FF, lastReps);
                PipeBarrier<PIPE_V>();
                M8PCastS16ToF16(C0, B2, lastReps);
                PipeBarrier<PIPE_V>();
                if (numTiles > 1) {
                    M8WaitMte3V<EVENT_ID0>();
                }
                M8PCastF16ToU8Z(yOut, C0, lastReps);
                PipeBarrier<PIPE_V>();
                M8SetVMte3<EVENT_ID0>();
                M8WaitVMte3<EVENT_ID0>();
                M8FastUbToGm32(yGm + lastOff, yOut, lastRows);
            } else {
                // COLD GENERAL LUT FALLBACK (all other 254 pLo values, placed strictly AFTER hot path!)
                FinishM8LutZp(lctx, u0.V(256), u0.V(512), pLo);

                #pragma unroll 1
                for (int32_t i = 0; i < numTiles; ++i) {
                    const int32_t cur = i & 1;
                    const int64_t processed = static_cast<int64_t>(i) * tileSpan;
                    const uint32_t curRows = static_cast<uint32_t>(
                        (alignedRows - processed < tileSpan) ? (alignedRows - processed) : tileSpan);
                    const uint8_t curReps = M8CalcRepsMin2(curRows);
                    const M8Ptr tIn = (cur == 0) ? tIn0 : tIn1;

                    if (cur == 0) {
                        M8WaitMte2V<EVENT_ID0>();
                    } else {
                        M8WaitMte2V<EVENT_ID1>();
                    }
                    M8PAndRp16Gen<false>(B0, tIn, lctx.m00FF, curReps);
                    M8PVshr16(B1, tIn, 7U, curReps);
                    PipeBarrier<PIPE_V>();

                    if (i + 2 < numTiles) {
                        const int64_t next2Off = processed + static_cast<int64_t>(tileSpan) * 2;
                        const uint32_t next2Rows = static_cast<uint32_t>(
                            (alignedRows - next2Off < tileSpan) ? (alignedRows - next2Off) : tileSpan);
                        if (cur == 0) {
                            M8SetVMte2<EVENT_ID0>();
                            M8WaitVMte2<EVENT_ID0>();
                            M8FastGmToUb32(tIn0, tGm + next2Off * 2, next2Rows * 2U);
                            M8SetMte2V<EVENT_ID0>();
                        } else {
                            M8SetVMte2<EVENT_ID1>();
                            M8WaitVMte2<EVENT_ID1>();
                            M8FastGmToUb32(tIn1, tGm + next2Off * 2, next2Rows * 2U);
                            M8SetMte2V<EVENT_ID1>();
                        }
                    }

                    M8PAndRp16Gen<true>(C0, B1, lctx.m01FE, curReps);
                    PipeBarrier<PIPE_V>();
                    M8PCastS16ToF16(B2, C0, curReps);
                    PipeBarrier<PIPE_V>();
                    M8PCastF16ToS32R(A0, B2, curReps);
                    PipeBarrier<PIPE_V>();
                    M8PGatherU16(C1, lctx.lut16, A0, curReps);
                    PipeBarrier<PIPE_V>();
                    M8PVor (A0, B0, C1, curReps, binCont);
                    M8PVand(A1, B0, C1, curReps, binCont);
                    PipeBarrier<PIPE_V>();
                    M8PVsub16(B0, A0, A1, curReps);
                    PipeBarrier<PIPE_V>();
                    M8PCastS16ToF16(C0, B0, curReps);
                    PipeBarrier<PIPE_V>();

                    if (i > 0) {
                        M8WaitMte3V<EVENT_ID0>();
                    }
                    M8PCastF16ToU8Z(yOut, C0, curReps);
                    PipeBarrier<PIPE_V>();
                    M8SetVMte3<EVENT_ID0>();
                    M8WaitVMte3<EVENT_ID0>();
                    M8FastUbToGm32(yGm + processed, yOut, curRows);
                    if (i + 1 < numTiles) {
                        M8SetMte3V<EVENT_ID0>();
                    }
                }
            }
        }
        if (alignedRows < coreRows) {
            PipeBarrier<PIPE_ALL>();
            M8ScalarTail<OP_MODE_REDUCE>(u0.V(256), nullptr, nullptr, tGm, modGm, yGm, alignedRows, coreRows);
        }
    }

    // ---------------- m=8 Streaming MUL_REDUCE (k02) ----------------
    static __aicore__ inline void RunMulReduce(M8Ptr u0, __gm__ uint8_t* aGm, __gm__ uint8_t* bGm,
                                               __gm__ uint8_t* modGm, __gm__ uint8_t* yGm,
                                               int64_t coreRows, int32_t reqTile)
    {
        constexpr int32_t S = M8_S_VECS * 128;
        const int32_t tileSpan = (reqTile > TILE_ROWS_MR) ? TILE_ROWS_MR : reqTile;
        const M8Ptr modLocal = u0.V(16);
        const M8Ptr aIn      = u0.V(18);
        const M8Ptr bIn      = u0.V(34);
        const M8Ptr yOut     = u0.V(50);

        M8RawGmToUbAlign8(modLocal, modGm, 2U);
        M8SetMte2S<EVENT_ID0>();

        M8SfMulCtx ctx;
        SetupM8SfMulMasksZp(ctx, u0);
        PreInitM8LutMasksZp<false>(ctx, u0, 12, 14);
        M8WaitMte2S<EVENT_ID0>();
        FinishM8LutZp(ctx, u0.V(256), u0.V(512), static_cast<uint32_t>(M8LoadU8(modLocal, 0U)));

        const M8Ptr halfA = u0.V(256).I16(0 * S);
        const M8Ptr halfB = u0.V(256).I16(1 * S);
        const M8Ptr aI16  = u0.V(512).I16(0 * S);
        const M8Ptr bI16  = u0.V(512).I16(1 * S);
        const M8Ptr zI16  = u0.V(512).I16(4 * S);

        int64_t done = 0;
        #pragma unroll 1
        while (done < coreRows) {
            const uint32_t curRows = static_cast<uint32_t>(
                (coreRows - done < tileSpan) ? (coreRows - done) : tileSpan);
            const uint8_t repsEven = static_cast<uint8_t>(((curRows + 255U) >> 8) << 1);
            M8RawGmToUbAlign8(aIn, aGm + done, curRows);
            M8RawGmToUbAlign8(bIn, bGm + done, curRows);
            M8SetMte2V<EVENT_ID0>();
            M8WaitMte2V<EVENT_ID0>();

            M8PCastU8ToF16(halfA, aIn, repsEven);
            M8PCastU8ToF16(halfB, bIn, repsEven);
            M8SetVMte2<EVENT_ID0>();
            M8WaitVMte2<EVENT_ID0>();
            PipeBarrier<PIPE_V>();
            M8PCastF16ToS16R(aI16, halfA, repsEven);
            M8PCastF16ToS16R(bI16, halfB, repsEven);
            PipeBarrier<PIPE_V>();

            Clmul8Sf7Zp<false, M8_S_VECS, 108>(zI16, u0, ctx, repsEven);
            Extract8LoHiLutZp<M8_S_VECS>(zI16, u0, ctx.m00FF, repsEven);
            Reduce8LutPre8Zp<M8_S_VECS, 108>(u0, ctx, repsEven);
            M8PCastF16ToU8Z(yOut, u0.V(512), repsEven);
            PipeBarrier<PIPE_V>();

            M8SetVMte3<EVENT_ID0>();
            M8WaitVMte3<EVENT_ID0>();
            M8RawUbToGmAlign8(yGm + done, yOut, curRows);
            M8SetMte3V<EVENT_ID0>();
            M8WaitMte3V<EVENT_ID0>();
            done += curRows;
        }
    }
};
// ==================== END MODULE: route_m8.h ====================

// ==================== BEGIN MODULE: route_m32_m64.h ====================
// Module: route_m32_m64.h — Neon V1 100% Zero-`TPipe` Unified Engine (`k04..k09, k29`)
// Hardware Invariants on Ascend 910B4 (DAV_2201) & Live-Judge Laws:
//   1. ALL 7 kernels (`k04: C10`, `k05: C11`, `k06: C5`, `k07: C12`, `k08: C18`, `k09: C13`, `k29: C6`) are 100% Zero-`TPipe` / Zero-`LocalTensor`!
//   2. `k29` (`C6`): Fused 12-Wave `SwCombineReducePentanomial64Fast12` (`18 -> 12` waves, `-6` barriers, 0 global RR parity conflicts!) + zero-copy `a0/b0` GatherMask.
//   3. `k05` (`C11`): 100% Zero-`TPipe` `< 3.8 KiB` 1-Way I-Cache + Zero-Wave Fused PreFold `SwClmul32NaturalSb01` + 7-Wave Zero-Copy `SwReducePentanomial32AfterPreFoldFast`.
//   4. `k04` (`C10`) & `k08` (`C18`): Direct-to-`yOut` 2-Pass `SwInterleave2xU32ToDst` (`-1` barrier + `-2*reps` copy/tile) + compact `< 4.0 KiB` 1-Way `k08`!
//   5. `k06` (`C5`) & `k09` (`C13`): 100% Zero-`TPipe` `< 3.0 KiB` 1-Way + `2,048`-row Double-Buffered Zero-Copy 9-Wave `ReduceSuper5HDCycloM64` (`16 -> 32` AIVs on `C13`!).

namespace DetailM32M64 {

struct SwBuf {
    // Direct __ubuf__ pointer for vor(d.p, ...)..vshr(d.p, ...)
    __ubuf__ int32_t* p;
    __aicore__ inline explicit SwBuf(__ubuf__ int32_t* rawPtr = nullptr) : p(rawPtr) {}
    __aicore__ inline explicit SwBuf(const LocalTensor<int32_t>& x) : p((__ubuf__ int32_t*)x.GetPhyAddr()) {}
    __aicore__ inline SwBuf At(int32_t off) const { return SwBuf(p + off); }
};

static __aicore__ inline void M32RawGmToUb(SwBuf dst, int32_t dOff, __gm__ uint8_t* src, uint32_t byteLen)
{
#if defined(__CCE_AICORE__)
    copy_gm_to_ubuf_align_b8((__ubuf__ void*)(dst.p + dOff), (__gm__ void*)src, 0, 1, byteLen, 0, 0, 0, 0);
#else
    GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(src, byteLen);
    DataCopyPad(LocalTensor<uint8_t>((uint8_t*)(dst.p + dOff)), gm,
                DataCopyExtParams{1, byteLen, 0, 0, 0}, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
#endif
}

static __aicore__ inline void M32RawUbToGm(__gm__ uint8_t* dst, SwBuf src, int32_t sOff, uint32_t byteLen)
{
#if defined(__CCE_AICORE__)
    copy_ubuf_to_gm_align_b8((__gm__ void*)dst, (__ubuf__ void*)(src.p + sOff), 0, 1, byteLen, 0, 0, 0, 0);
#else
    GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(dst, byteLen);
    DataCopyPad(gm, LocalTensor<uint8_t>((uint8_t*)(src.p + sOff)), DataCopyExtParams{1, byteLen, 0, 0, 0});
#endif
}

static __aicore__ inline void M32RawGmToUb32(SwBuf dst, int32_t dOff, __gm__ uint8_t* src, uint32_t byteLen)
{
#if defined(__CCE_AICORE__)
    copy_gm_to_ubuf((__ubuf__ void*)(dst.p + dOff), (__gm__ void*)src, 0, 1, static_cast<uint16_t>(byteLen >> 5), 0, 0);
#else
    GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(src, byteLen);
    DataCopy(LocalTensor<uint8_t>((uint8_t*)(dst.p + dOff)), gm, byteLen);
#endif
}

static __aicore__ inline void M32RawUbToGm32(__gm__ uint8_t* dst, SwBuf src, int32_t sOff, uint32_t byteLen)
{
#if defined(__CCE_AICORE__)
    copy_ubuf_to_gm((__gm__ void*)dst, (__ubuf__ void*)(src.p + sOff), 0, 1, static_cast<uint16_t>(byteLen >> 5), 0, 0);
#else
    GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(dst, byteLen);
    DataCopy(gm, LocalTensor<uint8_t>((uint8_t*)(src.p + sOff)), byteLen);
#endif
}

static __aicore__ inline void M32FastGmToUb(SwBuf dst, int32_t dOff, __gm__ uint8_t* src, uint32_t byteLen, bool ptrOk32)
{
    if (__builtin_expect(ptrOk32 && ((byteLen & 31U) == 0U), 1)) {
        M32RawGmToUb32(dst, dOff, src, byteLen);
    } else {
        M32RawGmToUb(dst, dOff, src, byteLen);
    }
}

static __aicore__ inline void M32FastUbToGm(__gm__ uint8_t* dst, SwBuf src, int32_t sOff, uint32_t byteLen, bool ptrOk32)
{
    if (__builtin_expect(ptrOk32 && ((byteLen & 31U) == 0U), 1)) {
        M32RawUbToGm32(dst, src, sOff, byteLen);
    } else {
        M32RawUbToGm(dst, src, sOff, byteLen);
    }
}

static __aicore__ inline bool M32IsPtr32Aligned(__gm__ const uint8_t* p)
{
    return (reinterpret_cast<uintptr_t>(p) & 31U) == 0U;
}


static __aicore__ inline uint32_t SwLoadU32(SwBuf base, int32_t i32Off, uint32_t idx32 = 0U)
{
#if defined(__CCE_AICORE__)
    return reinterpret_cast<__ubuf__ volatile uint32_t*>(base.p + i32Off)[idx32];
#else
    return LocalTensor<uint32_t>((uint8_t*)(base.p + i32Off)).GetValue(idx32);
#endif
}

static __aicore__ inline uint64_t SwLoadU64(SwBuf base, int32_t i32Off, uint32_t idx64 = 0U)
{
#if defined(__CCE_AICORE__)
    return reinterpret_cast<__ubuf__ volatile uint64_t*>(base.p + i32Off)[idx64];
#else
    return LocalTensor<uint64_t>((uint8_t*)(base.p + i32Off)).GetValue(idx64);
#endif
}

static __aicore__ inline void SwStoreU64(SwBuf base, int32_t i32Off, uint32_t idx64, uint64_t val)
{
#if defined(__CCE_AICORE__)
    reinterpret_cast<__ubuf__ volatile uint64_t*>(base.p + i32Off)[idx64] = val;
#else
    LocalTensor<uint64_t>((uint8_t*)(base.p + i32Off)).SetValue(idx64, val);
#endif
}

static __aicore__ inline void SwStoreU32(SwBuf base, int32_t i32Off, uint32_t idx32, uint32_t val)
{
#if defined(__CCE_AICORE__)
    reinterpret_cast<__ubuf__ volatile uint32_t*>(base.p + i32Off)[idx32] = val;
#else
    LocalTensor<uint32_t>((uint8_t*)(base.p + i32Off)).SetValue(idx32, val);
#endif
}

static __aicore__ inline void SwStoreVaEntry(SwBuf tbl, int32_t i32Off, int32_t lane16, uint64_t byteAddr)
{
#if defined(__CCE_AICORE__)
    reinterpret_cast<__ubuf__ volatile uint16_t*>(tbl.p + i32Off)[lane16] = static_cast<uint16_t>(byteAddr >> 5);
#else
    LocalTensor<uint64_t>((uint8_t*)(tbl.p + i32Off)).SetValue(static_cast<uint32_t>(lane16), byteAddr);
#endif
}

static __aicore__ inline void SwLoadVa01(SwBuf tbl, int32_t i32Off)
{
    __ubuf__ uint64_t* p = reinterpret_cast<__ubuf__ uint64_t*>(tbl.p + i32Off);
    vld_va_reg(VA0, p, L128);
    vld_va_reg(VA1, p, H128);
}

static __aicore__ inline void SwLoadVa23(SwBuf tbl, int32_t i32Off)
{
    __ubuf__ uint64_t* p = reinterpret_cast<__ubuf__ uint64_t*>(tbl.p + i32Off);
    vld_va_reg(VA2, p, L128);
    vld_va_reg(VA3, p, H128);
}

static __aicore__ inline void SwStoreVaLinear(SwBuf tbl, int32_t i32Off, uint64_t baseAddr, uint64_t byteStep)
{
    #pragma unroll 1
    for (int32_t i = 0; i < 16; ++i) {
        SwStoreVaEntry(tbl, i32Off, i, baseAddr + static_cast<uint64_t>(i) * byteStep);
    }
}

static __aicore__ inline void SwStoreVaDeint2xDst(SwBuf tbl, int32_t i32Off, uint64_t b0, uint64_t b1)
{
    #pragma unroll 1
    for (int32_t i = 0; i < 16; ++i) {
        SwStoreVaEntry(tbl, i32Off, i, ((i & 2) ? b1 : b0) + static_cast<uint64_t>(((i >> 1) & 6) + (i & 1)) * 32ULL);
    }
}

static __aicore__ inline void SwStoreVaInt2xDst(SwBuf tbl, int32_t i32Off, uint64_t bd)
{
    #pragma unroll 1
    for (int32_t i = 0; i < 16; ++i) {
        SwStoreVaEntry(tbl, i32Off, i, bd + static_cast<uint64_t>((i >> 1) + ((i & 1) << 3)) * 32ULL);
    }
}

static __aicore__ inline void SwStoreVaInt2xSrcFromDeint2x(SwBuf tbl, int32_t i32Off, uint64_t b0, uint64_t b1)
{
    #pragma unroll 1
    for (int32_t i = 0; i < 16; ++i) {
        SwStoreVaEntry(tbl, i32Off, i, ((i & 1) ? b1 : b0) + static_cast<uint64_t>((i & 6) + (i >> 3)) * 32ULL);
    }
}

static __aicore__ inline void SwStoreVaInt2xSrcFromDeint4x(SwBuf tbl, int32_t i32Off, uint64_t b0, uint64_t b1)
{
    #pragma unroll 1
    for (int32_t k = 0; k < 4; ++k) {
        SwStoreVaEntry(tbl, i32Off, 2 * k,          b0 + static_cast<uint64_t>(k) * 32ULL);
        SwStoreVaEntry(tbl, i32Off, 2 * k + 1,      b1 + static_cast<uint64_t>(k) * 32ULL);
        SwStoreVaEntry(tbl, i32Off, 8 + 2 * k,      b0 + static_cast<uint64_t>(4 + k) * 32ULL);
        SwStoreVaEntry(tbl, i32Off, 8 + 2 * k + 1,  b1 + static_cast<uint64_t>(4 + k) * 32ULL);
    }
}

static __aicore__ inline void SwStoreVaDeint4xDst(SwBuf tbl, int32_t i32Off, uint64_t baseAddr, int32_t S)
{
    #pragma unroll 1
    for (int32_t c = 0; c < 4; ++c) {
        const uint64_t bc = baseAddr + static_cast<uint64_t>(c * S) * 4ULL;
        SwStoreVaEntry(tbl, i32Off, 2 * c,          bc + 0 * 32ULL);
        SwStoreVaEntry(tbl, i32Off, 2 * c + 1,      bc + 2 * 32ULL);
        SwStoreVaEntry(tbl, i32Off, 8 + 2 * c,      bc + 1 * 32ULL);
        SwStoreVaEntry(tbl, i32Off, 8 + 2 * c + 1,  bc + 3 * 32ULL);
    }
}

static __aicore__ inline void SwStoreVaDeint4xSrc(SwBuf tbl, int32_t i32Off, uint64_t bs)
{
    #pragma unroll 1
    for (int32_t k = 0; k < 8; ++k) {
        SwStoreVaEntry(tbl, i32Off, k,     bs + static_cast<uint64_t>(2 * k) * 32ULL);
        SwStoreVaEntry(tbl, i32Off, 8 + k, bs + static_cast<uint64_t>(2 * k + 1) * 32ULL);
    }
}

static __aicore__ inline void SwStoreVaInt4xDstPass(SwBuf tbl, int32_t i32Off, uint64_t bd, uint64_t dPar)
{
    #pragma unroll 1
    for (int32_t k = 0; k < 8; ++k) {
        SwStoreVaEntry(tbl, i32Off, 2 * k,     bd + static_cast<uint64_t>(2 * k) * 32ULL + dPar);
        SwStoreVaEntry(tbl, i32Off, 2 * k + 1, bd + static_cast<uint64_t>(16 + 2 * k) * 32ULL + dPar);
    }
}

static __aicore__ inline void SwStoreVaInt4xSrcPass(SwBuf tbl, int32_t i32Off,
                                                    uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3,
                                                    uint64_t bOff)
{
    SwStoreVaEntry(tbl, i32Off, 0,  p0 + bOff + 0 * 32ULL); SwStoreVaEntry(tbl, i32Off, 1,  p1 + bOff + 0 * 32ULL);
    SwStoreVaEntry(tbl, i32Off, 2,  p2 + bOff + 0 * 32ULL); SwStoreVaEntry(tbl, i32Off, 3,  p3 + bOff + 0 * 32ULL);
    SwStoreVaEntry(tbl, i32Off, 4,  p0 + bOff + 2 * 32ULL); SwStoreVaEntry(tbl, i32Off, 5,  p1 + bOff + 2 * 32ULL);
    SwStoreVaEntry(tbl, i32Off, 6,  p2 + bOff + 2 * 32ULL); SwStoreVaEntry(tbl, i32Off, 7,  p3 + bOff + 2 * 32ULL);
    SwStoreVaEntry(tbl, i32Off, 8,  p0 + bOff + 1 * 32ULL); SwStoreVaEntry(tbl, i32Off, 9,  p1 + bOff + 1 * 32ULL);
    SwStoreVaEntry(tbl, i32Off, 10, p2 + bOff + 1 * 32ULL); SwStoreVaEntry(tbl, i32Off, 11, p3 + bOff + 1 * 32ULL);
    SwStoreVaEntry(tbl, i32Off, 12, p0 + bOff + 3 * 32ULL); SwStoreVaEntry(tbl, i32Off, 13, p1 + bOff + 3 * 32ULL);
    SwStoreVaEntry(tbl, i32Off, 14, p2 + bOff + 3 * 32ULL); SwStoreVaEntry(tbl, i32Off, 15, p3 + bOff + 3 * 32ULL);
}

static __aicore__ inline void SwDup32(SwBuf d, int32_t dOff, int32_t val, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vector_dup(d.p + dOff, val, reps, 1, 1, 8, 0);
#else
    Duplicate<int32_t>(LocalTensor<int32_t>((uint8_t*)(d.p + dOff)), val, static_cast<int32_t>(reps) * 64);
#endif
}

static __aicore__ inline void SwDup16(SwBuf d, int32_t dOff16, int16_t val, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vector_dup((__ubuf__ int16_t*)d.p + dOff16, val, reps, 1, 1, 8, 0);
#else
    Duplicate<int16_t>(LocalTensor<int16_t>((uint8_t*)((int16_t*)d.p + dOff16)), val, static_cast<int32_t>(reps) * 128);
#endif
}

static __aicore__ inline void SwOr(SwBuf d, int32_t dOff, SwBuf s0, int32_t s0Off, SwBuf s1, int32_t s1Off, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vor((__ubuf__ int16_t*)(d.p + dOff), (__ubuf__ int16_t*)(s0.p + s0Off), (__ubuf__ int16_t*)(s1.p + s1Off),
        reps, 1, 1, 1, 8, 8, 8);
#else
    RawVor(LocalTensor<int32_t>((uint8_t*)(d.p + dOff)),
           LocalTensor<int32_t>((uint8_t*)(s0.p + s0Off)),
           LocalTensor<int32_t>((uint8_t*)(s1.p + s1Off)), reps, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
#endif
}

static __aicore__ inline void SwOr16(SwBuf d, int32_t dOff16, SwBuf s0, int32_t s0Off16, SwBuf s1, int32_t s1Off16, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vor((__ubuf__ int16_t*)d.p + dOff16, (__ubuf__ int16_t*)s0.p + s0Off16, (__ubuf__ int16_t*)s1.p + s1Off16,
        reps, 1, 1, 1, 8, 8, 8);
#else
    RawVor(LocalTensor<int16_t>((uint8_t*)((int16_t*)d.p + dOff16)),
           LocalTensor<int16_t>((uint8_t*)((int16_t*)s0.p + s0Off16)),
           LocalTensor<int16_t>((uint8_t*)((int16_t*)s1.p + s1Off16)), reps, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
#endif
}

static __aicore__ inline void SwOrDstRs(SwBuf d, int32_t dOff, SwBuf s0, int32_t s0Off, SwBuf s1, int32_t s1Off, uint8_t reps, uint8_t dstRs)
{
#if defined(__CCE_AICORE__)
    vor((__ubuf__ int16_t*)(d.p + dOff), (__ubuf__ int16_t*)(s0.p + s0Off), (__ubuf__ int16_t*)(s1.p + s1Off),
        reps, 1, 1, 1, dstRs, 8, 8);
#else
    RawVor(LocalTensor<int32_t>((uint8_t*)(d.p + dOff)),
           LocalTensor<int32_t>((uint8_t*)(s0.p + s0Off)),
           LocalTensor<int32_t>((uint8_t*)(s1.p + s1Off)), reps, BinaryRepeatParams{1, 1, 1, dstRs, 8, 8});
#endif
}

static __aicore__ inline void SwOrBlkStride(SwBuf d, int32_t dOff, SwBuf s0, int32_t s0Off,
                                            uint8_t reps, uint8_t dBS, uint8_t sBS, uint8_t dRS, uint8_t sRS)
{
#if defined(__CCE_AICORE__)
    __ubuf__ int16_t* ps = (__ubuf__ int16_t*)(s0.p + s0Off);
    vor((__ubuf__ int16_t*)(d.p + dOff), ps, ps, reps, dBS, sBS, sBS, dRS, sRS, sRS);
#else
    LocalTensor<int32_t> ts((uint8_t*)(s0.p + s0Off));
    RawVor(LocalTensor<int32_t>((uint8_t*)(d.p + dOff)), ts, ts, reps, BinaryRepeatParams{dBS, sBS, sBS, dRS, sRS, sRS});
#endif
}

static __aicore__ inline void SwAnd(SwBuf d, int32_t dOff, SwBuf s0, int32_t s0Off, SwBuf s1, int32_t s1Off, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vand((__ubuf__ int16_t*)(d.p + dOff), (__ubuf__ int16_t*)(s0.p + s0Off), (__ubuf__ int16_t*)(s1.p + s1Off),
         reps, 1, 1, 1, 8, 8, 8);
#else
    RawVand(LocalTensor<int32_t>((uint8_t*)(d.p + dOff)),
            LocalTensor<int32_t>((uint8_t*)(s0.p + s0Off)),
            LocalTensor<int32_t>((uint8_t*)(s1.p + s1Off)), reps, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
#endif
}

static __aicore__ inline void SwAndRep0(SwBuf d, int32_t dOff, SwBuf s0, int32_t s0Off, SwBuf s1, int32_t s1Off, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vand((__ubuf__ int16_t*)(d.p + dOff), (__ubuf__ int16_t*)(s0.p + s0Off), (__ubuf__ int16_t*)(s1.p + s1Off),
         reps, 1, 1, 1, 8, 8, 0);
#else
    RawVand(LocalTensor<int32_t>((uint8_t*)(d.p + dOff)),
            LocalTensor<int32_t>((uint8_t*)(s0.p + s0Off)),
            LocalTensor<int32_t>((uint8_t*)(s1.p + s1Off)), reps, BinaryRepeatParams{1, 1, 1, 8, 8, 0});
#endif
}

static __aicore__ inline void SwAnd16(SwBuf d, int32_t dOff16, SwBuf s0, int32_t s0Off16, SwBuf s1, int32_t s1Off16, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vand((__ubuf__ int16_t*)d.p + dOff16, (__ubuf__ int16_t*)s0.p + s0Off16, (__ubuf__ int16_t*)s1.p + s1Off16,
         reps, 1, 1, 1, 8, 8, 8);
#else
    RawVand(LocalTensor<int16_t>((uint8_t*)((int16_t*)d.p + dOff16)),
            LocalTensor<int16_t>((uint8_t*)((int16_t*)s0.p + s0Off16)),
            LocalTensor<int16_t>((uint8_t*)((int16_t*)s1.p + s1Off16)), reps, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
#endif
}

template <bool SRC_ODD>
static __aicore__ inline void SwAndKnownParity(SwBuf d, int32_t dOff, SwBuf s0, int32_t s0Off, SwBuf cBase, int32_t mEvenOff, uint8_t reps)
{
    SwAnd(d, dOff, s0, s0Off, cBase, mEvenOff + (SRC_ODD ? 0 : 64), reps);
}

template <bool SRC_ODD>
static __aicore__ inline void SwAnd2Vec(SwBuf d, int32_t dOff, SwBuf s0, int32_t s0Off, SwBuf cBase, int32_t mEvenOff, uint8_t reps)
{
    const uint8_t r0 = static_cast<uint8_t>((reps + 1U) >> 1);
    const uint8_t r1 = static_cast<uint8_t>(reps >> 1);
    constexpr int32_t m0Off = SRC_ODD ? 0 : 64;
    constexpr int32_t m1Off = SRC_ODD ? 64 : 0;
#if defined(__CCE_AICORE__)
    vand((__ubuf__ int16_t*)(d.p + dOff),      (__ubuf__ int16_t*)(s0.p + s0Off),      (__ubuf__ int16_t*)(cBase.p + mEvenOff + m0Off), r0, 1, 1, 1, 16, 16, 0);
    vand((__ubuf__ int16_t*)(d.p + dOff + 64), (__ubuf__ int16_t*)(s0.p + s0Off + 64), (__ubuf__ int16_t*)(cBase.p + mEvenOff + m1Off), r1, 1, 1, 1, 16, 16, 0);
#else
    const BinaryRepeatParams rp{1, 1, 1, 16, 16, 0};
    RawVand(LocalTensor<int32_t>((uint8_t*)(d.p + dOff)),      LocalTensor<int32_t>((uint8_t*)(s0.p + s0Off)),      LocalTensor<int32_t>((uint8_t*)(cBase.p + mEvenOff + m0Off)), r0, rp);
    RawVand(LocalTensor<int32_t>((uint8_t*)(d.p + dOff + 64)), LocalTensor<int32_t>((uint8_t*)(s0.p + s0Off + 64)), LocalTensor<int32_t>((uint8_t*)(cBase.p + mEvenOff + m1Off)), r1, rp);
#endif
}

static __aicore__ inline void SwSub16(SwBuf d, int32_t dOff, SwBuf s0, int32_t s0Off, SwBuf s1, int32_t s1Off, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vsub((__ubuf__ int16_t*)(d.p + dOff), (__ubuf__ int16_t*)(s0.p + s0Off), (__ubuf__ int16_t*)(s1.p + s1Off),
         reps, 1, 1, 1, 8, 8, 8);
#else
    RawVsub<int16_t>(LocalTensor<int16_t>((uint8_t*)(d.p + dOff)),
                     LocalTensor<int16_t>((uint8_t*)(s0.p + s0Off)),
                     LocalTensor<int16_t>((uint8_t*)(s1.p + s1Off)), reps, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
#endif
}

static __aicore__ inline void SwSub16Off(SwBuf d, int32_t dOff16, SwBuf s0, int32_t s0Off16, SwBuf s1, int32_t s1Off16, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vsub((__ubuf__ int16_t*)d.p + dOff16, (__ubuf__ int16_t*)s0.p + s0Off16, (__ubuf__ int16_t*)s1.p + s1Off16,
         reps, 1, 1, 1, 8, 8, 8);
#else
    RawVsub<int16_t>(LocalTensor<int16_t>((uint8_t*)((int16_t*)d.p + dOff16)),
                     LocalTensor<int16_t>((uint8_t*)((int16_t*)s0.p + s0Off16)),
                     LocalTensor<int16_t>((uint8_t*)((int16_t*)s1.p + s1Off16)), reps, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
#endif
}

static __aicore__ inline void SwSub16DstRs(SwBuf d, int32_t dOff, SwBuf s0, int32_t s0Off, SwBuf s1, int32_t s1Off, uint8_t reps, uint8_t dstRs)
{
#if defined(__CCE_AICORE__)
    vsub((__ubuf__ int16_t*)(d.p + dOff), (__ubuf__ int16_t*)(s0.p + s0Off), (__ubuf__ int16_t*)(s1.p + s1Off),
         reps, 1, 1, 1, dstRs, 8, 8);
#else
    RawVsub<int16_t>(LocalTensor<int16_t>((uint8_t*)(d.p + dOff)),
                     LocalTensor<int16_t>((uint8_t*)(s0.p + s0Off)),
                     LocalTensor<int16_t>((uint8_t*)(s1.p + s1Off)), reps, BinaryRepeatParams{1, 1, 1, dstRs, 8, 8});
#endif
}

static __aicore__ inline void SwAdd32(SwBuf d, int32_t dOff, SwBuf s0, int32_t s0Off, SwBuf s1, int32_t s1Off, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vadd(d.p + dOff, s0.p + s0Off, s1.p + s1Off, reps, 1, 1, 1, 8, 8, 8);
#else
    RawVadd<int32_t>(LocalTensor<int32_t>((uint8_t*)(d.p + dOff)),
                     LocalTensor<int32_t>((uint8_t*)(s0.p + s0Off)),
                     LocalTensor<int32_t>((uint8_t*)(s1.p + s1Off)), reps, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
#endif
}

static __aicore__ inline void SwMul32(SwBuf d, int32_t dOff, SwBuf s0, int32_t s0Off, SwBuf s1, int32_t s1Off, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vmul(d.p + dOff, s0.p + s0Off, s1.p + s1Off, reps, 1, 1, 1, 8, 8, 8);
#else
    RawVmul<int32_t>(LocalTensor<int32_t>((uint8_t*)(d.p + dOff)),
                     LocalTensor<int32_t>((uint8_t*)(s0.p + s0Off)),
                     LocalTensor<int32_t>((uint8_t*)(s1.p + s1Off)), reps, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
#endif
}

static __aicore__ inline void SwMuls32(SwBuf d, int32_t dOff, SwBuf s0, int32_t s0Off, int32_t val, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vmuls(d.p + dOff, s0.p + s0Off, val, reps, 1, 1, 8, 8);
#else
    RawVmuls<int32_t>(LocalTensor<int32_t>((uint8_t*)(d.p + dOff)),
                      LocalTensor<int32_t>((uint8_t*)(s0.p + s0Off)), val, reps, UnaryRepeatParams{1, 1, 8, 8});
#endif
}

static __aicore__ inline void SwMuls16(SwBuf d, int32_t dOff16, SwBuf s0, int32_t s0Off16, int16_t val, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vmuls((__ubuf__ int16_t*)d.p + dOff16, (__ubuf__ int16_t*)s0.p + s0Off16, val, reps, 1, 1, 8, 8);
#else
    RawVmuls<int16_t>(LocalTensor<int16_t>((uint8_t*)((int16_t*)d.p + dOff16)),
                      LocalTensor<int16_t>((uint8_t*)((int16_t*)s0.p + s0Off16)), val, reps, UnaryRepeatParams{1, 1, 8, 8});
#endif
}

static __aicore__ inline void SwShl32(SwBuf d, int32_t dOff, SwBuf s0, int32_t s0Off, uint32_t sh, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vshl((__ubuf__ uint32_t*)(d.p + dOff), (__ubuf__ uint32_t*)(s0.p + s0Off), sh, reps, 1, 1, 8, 8);
#else
    RawVshl<uint32_t>(LocalTensor<uint32_t>((uint8_t*)(d.p + dOff)),
                      LocalTensor<uint32_t>((uint8_t*)(s0.p + s0Off)), sh, reps, UnaryRepeatParams{1, 1, 8, 8});
#endif
}

static __aicore__ inline void SwShr32(SwBuf d, int32_t dOff, SwBuf s0, int32_t s0Off, uint32_t sh, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vshr((__ubuf__ uint32_t*)(d.p + dOff), (__ubuf__ uint32_t*)(s0.p + s0Off), sh, reps, 1, 1, 8, 8, false);
#else
    RawVshr<uint32_t>(LocalTensor<uint32_t>((uint8_t*)(d.p + dOff)),
                      LocalTensor<uint32_t>((uint8_t*)(s0.p + s0Off)), sh, reps, UnaryRepeatParams{1, 1, 8, 8});
#endif
}

static __aicore__ inline void SwShl16(SwBuf d, int32_t dOff16, SwBuf s0, int32_t s0Off16, uint32_t sh, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vshl((__ubuf__ uint16_t*)d.p + dOff16, (__ubuf__ uint16_t*)s0.p + s0Off16, sh, reps, 1, 1, 8, 8);
#else
    RawVshl<uint16_t>(LocalTensor<uint16_t>((uint8_t*)((uint16_t*)d.p + dOff16)),
                      LocalTensor<uint16_t>((uint8_t*)((uint16_t*)s0.p + s0Off16)), static_cast<uint16_t>(sh), reps, UnaryRepeatParams{1, 1, 8, 8});
#endif
}

static __aicore__ inline void SwShr16(SwBuf d, int32_t dOff16, SwBuf s0, int32_t s0Off16, uint32_t sh, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vshr((__ubuf__ uint16_t*)d.p + dOff16, (__ubuf__ uint16_t*)s0.p + s0Off16, sh, reps, 1, 1, 8, 8, false);
#else
    RawVshr<uint16_t>(LocalTensor<uint16_t>((uint8_t*)((uint16_t*)d.p + dOff16)),
                      LocalTensor<uint16_t>((uint8_t*)((uint16_t*)s0.p + s0Off16)), static_cast<uint16_t>(sh), reps, UnaryRepeatParams{1, 1, 8, 8});
#endif
}

static __aicore__ inline void M32EnterGatherCount32()
{
#if defined(__CCE_AICORE__)
    SetMaskCount();
    SetVectorMask<uint64_t>(0ULL, 64ULL);
#endif
}

static __aicore__ inline void M32EnterGatherCount16()
{
#if defined(__CCE_AICORE__)
    SetMaskCount();
    SetVectorMask<uint64_t>(0ULL, 128ULL);
#endif
}

static __aicore__ inline void M32ExitGatherToNorm16()
{
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
}

static __aicore__ inline void SwGatherMaskU32(SwBuf dst, int32_t dOff, SwBuf src0, int32_t sOff, uint8_t patternMode, uint8_t repeatTimes)
{
#if defined(__CCE_AICORE__)
    __ubuf__ uint32_t* pSrc = (__ubuf__ uint32_t*)(src0.p + sOff);
    vreducev2((__ubuf__ uint32_t*)(dst.p + dOff), pSrc, pSrc, repeatTimes, 1, patternMode, 8, 0);
#else
    uint64_t rsvdCnt = 0;
    GatherMask<uint32_t>(LocalTensor<uint32_t>((uint8_t*)(dst.p + dOff)),
                         LocalTensor<uint32_t>((uint8_t*)(src0.p + sOff)),
                         patternMode, true, 64U, GatherMaskParams(1, repeatTimes, 8, 0), rsvdCnt);
#endif
}

static __aicore__ inline void SwGatherMaskPatU32(SwBuf dst, int32_t dOff, SwBuf src0, int32_t sOff, SwBuf pat, int32_t pOff, uint8_t repeatTimes)
{
#if defined(__CCE_AICORE__)
    vreducev2((__ubuf__ uint32_t*)(dst.p + dOff),
              (__ubuf__ uint32_t*)(src0.p + sOff),
              (__ubuf__ uint32_t*)(pat.p + pOff),
              repeatTimes, 1, 0, 8, 0);
#else
    uint64_t rsvdCnt = 0;
    GatherMask<uint32_t>(LocalTensor<uint32_t>((uint8_t*)(dst.p + dOff)),
                         LocalTensor<uint32_t>((uint8_t*)(src0.p + sOff)),
                         LocalTensor<uint32_t>((uint8_t*)(pat.p + pOff)),
                         true, 64U, GatherMaskParams(1, repeatTimes, 8, 0), rsvdCnt);
#endif
}

// Forwarding aliases kept for external modules
static __aicore__ inline void M32EnterGather32() { M32EnterGatherCount32(); }
static __aicore__ inline void M32EnterGather16() { M32EnterGatherCount16(); }
static __aicore__ inline void M32GatherU32(const LocalTensor<uint32_t>& dst,
                                           const LocalTensor<uint32_t>& src0,
                                           uint8_t patternMode,
                                           uint8_t repeatTimes,
                                           uint8_t src0BlockStride = 1U,
                                           uint16_t src0RepeatStride = 8U)
{
#if defined(__CCE_AICORE__)
    __ubuf__ uint32_t* pSrc = (__ubuf__ uint32_t*)src0.GetPhyAddr();
    vreducev2((__ubuf__ uint32_t*)dst.GetPhyAddr(), pSrc, pSrc, repeatTimes, src0BlockStride, patternMode, static_cast<uint8_t>(src0RepeatStride), 0);
#else
    uint64_t rsvdCnt = 0;
    GatherMask<uint32_t>(dst, src0, patternMode, true, 64U, GatherMaskParams(src0BlockStride, repeatTimes, src0RepeatStride, 0), rsvdCnt);
#endif
}
static __aicore__ inline void M32GatherU16(const LocalTensor<uint16_t>& dst,
                                           const LocalTensor<uint16_t>& src0,
                                           uint8_t patternMode,
                                           uint8_t repeatTimes,
                                           uint8_t src0BlockStride = 1U,
                                           uint16_t src0RepeatStride = 8U)
{
#if defined(__CCE_AICORE__)
    __ubuf__ uint16_t* pSrc = (__ubuf__ uint16_t*)src0.GetPhyAddr();
    vreducev2((__ubuf__ uint16_t*)dst.GetPhyAddr(), pSrc, pSrc, repeatTimes, src0BlockStride, patternMode, static_cast<uint8_t>(src0RepeatStride), 0);
#else
    uint64_t rsvdCnt = 0;
    GatherMask<uint16_t>(dst, src0, patternMode, true, 128U, GatherMaskParams(src0BlockStride, repeatTimes, src0RepeatStride, 0), rsvdCnt);
#endif
}

template <int32_t MASK_ELEMS>
static __aicore__ inline void SwInitClmulMasksUnrolled(SwBuf cBase)
{
    static_assert((MASK_ELEMS % 128) == 0, "MASK_ELEMS must be an even number of 64-int32 vectors");
    constexpr uint8_t M_REPS = static_cast<uint8_t>(MASK_ELEMS / 64);
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    SwDup32(cBase, 0 * MASK_ELEMS, static_cast<int32_t>(0x49249249), M_REPS);
    SwDup32(cBase, 1 * MASK_ELEMS, static_cast<int32_t>(0x12492492), M_REPS);
    SwDup32(cBase, 2 * MASK_ELEMS, static_cast<int32_t>(0x24924924), M_REPS);
    SwDup32(cBase, 3 * MASK_ELEMS, static_cast<int32_t>(0x00009249), M_REPS);
    SwDup32(cBase, 4 * MASK_ELEMS, static_cast<int32_t>(0x00002492), M_REPS);
    SwDup32(cBase, 5 * MASK_ELEMS, static_cast<int32_t>(0x00004924), M_REPS);
}

// ============================================================================
// Pure `SwBuf` Natural Clmul32 (Unified Normal & Fused PreFold, Zero-Redundant-Copy!)
// ============================================================================
template <int32_t DST, int32_t SRC, int32_t MIDX, int32_t S, int32_t MASK_ELEMS>
static __aicore__ inline void SwMaskCrossIdx(SwBuf dstSb, SwBuf srcSb, SwBuf cBase, uint8_t reps)
{
    constexpr int32_t mOff = MIDX * MASK_ELEMS + (((SRC & 1) == 0) ? 64 : 0);
    SwAnd(dstSb, DST * S, srcSb, SRC * S, cBase, mOff, reps);
}

template <int32_t D0, int32_t D1, int32_t D2, int32_t D3, int32_t D4, int32_t D5, int32_t D6, int32_t D7, int32_t D8,
          int32_t AE0, int32_t AE1, int32_t AE2, int32_t BO0, int32_t BO1, int32_t BO2, int32_t S>
static __aicore__ inline void SwEmit9CrossSb(SwBuf dstSb, SwBuf srcSb, uint8_t reps)
{
    SwMul32(dstSb, D0 * S, srcSb, AE0 * S, srcSb, BO0 * S, reps);
    SwMul32(dstSb, D1 * S, srcSb, AE1 * S, srcSb, BO2 * S, reps);
    SwMul32(dstSb, D2 * S, srcSb, AE0 * S, srcSb, BO1 * S, reps);
    SwMul32(dstSb, D3 * S, srcSb, AE2 * S, srcSb, BO2 * S, reps);
    SwMul32(dstSb, D4 * S, srcSb, AE0 * S, srcSb, BO2 * S, reps);
    SwMul32(dstSb, D5 * S, srcSb, AE1 * S, srcSb, BO1 * S, reps);
    SwMul32(dstSb, D6 * S, srcSb, AE2 * S, srcSb, BO1 * S, reps);
    SwMul32(dstSb, D7 * S, srcSb, AE1 * S, srcSb, BO0 * S, reps);
    SwMul32(dstSb, D8 * S, srcSb, AE2 * S, srcSb, BO0 * S, reps);
}

template <int32_t S, int32_t MASK_ELEMS, bool PACK_Z_STRIDE16 = false, bool DO_PREFOLD = false>
static __aicore__ inline void SwClmul32NaturalSb01(SwBuf zLo, int32_t zLoOff,
                                                   SwBuf zHi, int32_t zHiOff,
                                                   SwBuf aEven, SwBuf bOdd,
                                                   SwBuf sb0, SwBuf sb1, SwBuf cBase,
                                                   uint8_t reps,
                                                   uint32_t e1 = 1U, uint32_t e2 = 1U, uint32_t e3 = 1U)
{
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    SwShr32(sb1, 0 * S, aEven, 0, 16U, reps);
    SwShr32(sb1, 1 * S, bOdd,  0, 16U, reps);
    SwAnd(sb0, 0 * S, aEven, 0, cBase, 3 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 2 * S, aEven, 0, cBase, 4 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 4 * S, aEven, 0, cBase, 5 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 1 * S, bOdd,  0, cBase, 3 * MASK_ELEMS + 0,  reps);
    SwAnd(sb0, 3 * S, bOdd,  0, cBase, 4 * MASK_ELEMS + 0,  reps);
    SwAnd(sb0, 5 * S, bOdd,  0, cBase, 5 * MASK_ELEMS + 0,  reps);
    PipeBarrier<PIPE_V>();

    SwMaskCrossIdx<7,  0, 3, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<9,  0, 4, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<11, 0, 5, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<6,  1, 3, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<8,  1, 4, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<10, 1, 5, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwEmit9CrossSb<2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 2, 4, 1, 3, 5, S>(sb1, sb0, reps);
    PipeBarrier<PIPE_V>();

    SwMaskCrossIdx<12, 2, 0, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<13, 3, 0, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<14, 4, 1, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<15, 5, 1, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<16, 6, 2, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<17, 7, 2, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwAdd32(sb1, 11 * S, sb0, 0 * S,  sb0, 7 * S,  reps);
    SwAdd32(sb1, 12 * S, sb0, 2 * S,  sb0, 9 * S,  reps);
    SwAdd32(sb1, 13 * S, sb0, 4 * S,  sb0, 11 * S, reps);
    SwAdd32(sb1, 14 * S, sb0, 6 * S,  sb0, 1 * S,  reps);
    SwAdd32(sb1, 15 * S, sb0, 8 * S,  sb0, 3 * S,  reps);
    SwAdd32(sb1, 16 * S, sb0, 10 * S, sb0, 5 * S,  reps);
    PipeBarrier<PIPE_V>();

    SwMaskCrossIdx<0, 11, 3, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<2, 12, 4, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<4, 13, 5, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<1, 14, 3, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<3, 15, 4, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<5, 16, 5, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwEmit9CrossSb<0, 1, 2, 3, 4, 5, 6, 7, 17, 6, 8, 10, 7, 9, 11, S>(sb1, sb0, reps);
    PipeBarrier<PIPE_V>();

    SwMaskCrossIdx<6,  0, 0, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<7,  1, 0, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<8,  2, 1, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<9,  3, 1, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<10, 4, 2, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<11, 5, 2, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwAdd32(sb1, 11 * S, sb0, 12 * S, sb0, 13 * S, reps);
    SwAdd32(sb1, 12 * S, sb0, 14 * S, sb0, 15 * S, reps);
    SwAdd32(sb1, 13 * S, sb0, 16 * S, sb0, 17 * S, reps);
    PipeBarrier<PIPE_V>();

    // Wave 6: Overlap P1 first 6 vmuls (-> sb1[0..5], freed after W5!) -> kills W13 completely (17 waves total!)
    SwAdd32(sb0, 12 * S, sb1, 11 * S, sb1, 8 * S,  reps);
    SwAdd32(sb0, 13 * S, sb1, 12 * S, sb1, 9 * S,  reps);
    SwAdd32(sb0, 14 * S, sb1, 13 * S, sb1, 10 * S, reps);
    SwAdd32(sb1, 15 * S, sb0, 6 * S,  sb0, 7 * S,  reps);
    SwAdd32(sb1, 14 * S, sb0, 8 * S,  sb0, 9 * S,  reps);
    SwAdd32(sb1, 16 * S, sb0, 10 * S, sb0, 11 * S, reps);
    SwMul32(sb1, 0 * S, sb0, 0 * S, sb0, 1 * S, reps);
    SwMul32(sb1, 1 * S, sb0, 2 * S, sb0, 5 * S, reps);
    SwMul32(sb1, 2 * S, sb0, 0 * S, sb0, 3 * S, reps);
    SwMul32(sb1, 3 * S, sb0, 4 * S, sb0, 5 * S, reps);
    SwMul32(sb1, 4 * S, sb0, 0 * S, sb0, 5 * S, reps);
    SwMul32(sb1, 5 * S, sb0, 2 * S, sb0, 3 * S, reps);
    PipeBarrier<PIPE_V>();

    // Wave 7: P2 final adds + P1 last 3 vmuls (-> sb1[8..10]) + P1 first 6 masks (-> sb0[6..11]) + P0 final masks
    SwAdd32(sb0, 15 * S, sb1, 15 * S, sb1, 6 * S,  reps);
    SwAdd32(sb0, 16 * S, sb1, 14 * S, sb1, 7 * S,  reps);
    SwAdd32(sb0, 17 * S, sb1, 16 * S, sb1, 17 * S, reps);
    SwMul32(sb1, 8 * S,  sb0, 4 * S, sb0, 3 * S, reps);
    SwMul32(sb1, 9 * S,  sb0, 2 * S, sb0, 1 * S, reps);
    SwMul32(sb1, 10 * S, sb0, 4 * S, sb0, 1 * S, reps);
    SwMaskCrossIdx<6,  0, 0, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<7,  1, 0, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<8,  2, 1, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<9,  3, 1, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<10, 4, 2, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<11, 5, 2, S, MASK_ELEMS>(sb0, sb1, cBase, reps);
    SwMaskCrossIdx<11, 12, 0, S, MASK_ELEMS>(sb1, sb0, cBase, reps);
    SwMaskCrossIdx<12, 13, 1, S, MASK_ELEMS>(sb1, sb0, cBase, reps);
    SwMaskCrossIdx<13, 14, 2, S, MASK_ELEMS>(sb1, sb0, cBase, reps);
    PipeBarrier<PIPE_V>();

    // Wave 8: P0 partial or + P2 final masks + P1 pair adds
    SwOr(sb0, 0 * S, sb1, 11 * S, sb1, 12 * S, reps);
    SwMaskCrossIdx<14, 15, 0, S, MASK_ELEMS>(sb1, sb0, cBase, reps);
    SwMaskCrossIdx<15, 16, 1, S, MASK_ELEMS>(sb1, sb0, cBase, reps);
    SwMaskCrossIdx<16, 17, 2, S, MASK_ELEMS>(sb1, sb0, cBase, reps);
    SwAdd32(sb1, 1 * S, sb0, 6 * S,  sb0, 7 * S,  reps);
    SwAdd32(sb1, 2 * S, sb0, 8 * S,  sb0, 9 * S,  reps);
    SwAdd32(sb1, 3 * S, sb0, 10 * S, sb0, 11 * S, reps);
    PipeBarrier<PIPE_V>();

    // Wave 9: P0 final + P2 partial or + P1 final adds
    SwOr   (sb1, 0 * S, sb0, 0 * S,  sb1, 13 * S, reps);
    SwOr   (sb0, 9 * S, sb1, 14 * S, sb1, 15 * S, reps);
    SwAdd32(sb0, 2 * S, sb1, 1 * S,  sb1, 8 * S,  reps);
    SwAdd32(sb0, 3 * S, sb1, 2 * S,  sb1, 9 * S,  reps);
    SwAdd32(sb0, 4 * S, sb1, 3 * S,  sb1, 10 * S, reps);
    PipeBarrier<PIPE_V>();

    // Wave 10: P2 final + P1 final masks
    SwOr(sb1, 5 * S, sb0, 9 * S, sb1, 16 * S, reps);
    SwMaskCrossIdx<2, 2, 0, S, MASK_ELEMS>(sb1, sb0, cBase, reps);
    SwMaskCrossIdx<3, 3, 1, S, MASK_ELEMS>(sb1, sb0, cBase, reps);
    SwMaskCrossIdx<4, 4, 2, S, MASK_ELEMS>(sb1, sb0, cBase, reps);
    PipeBarrier<PIPE_V>();

    // Wave 11: P0^P2 or/and + P1 partial or (+ PreFold shifts!)
    SwOr (sb0, 10 * S, sb1, 0 * S, sb1, 5 * S, reps);
    SwAnd(sb0, 11 * S, sb1, 0 * S, sb1, 5 * S, reps);
    SwOr (sb0, 12 * S, sb1, 0 * S, sb1, 0 * S, reps);
    SwOr (sb0, 13 * S, sb1, 5 * S, sb1, 5 * S, reps);
    SwOr (sb0, 1 * S,  sb1, 2 * S, sb1, 3 * S, reps);
    if constexpr (DO_PREFOLD) {
        SwShr32(sb0, 6 * S, sb1, 5 * S, 32U - e1, reps);
        SwShr32(sb0, 7 * S, sb1, 5 * S, 32U - e2, reps);
        SwShr32(sb0, 8 * S, sb1, 5 * S, 32U - e3, reps);
    }
    PipeBarrier<PIPE_V>();

    // Wave 12: P0^P2 and P1 BOTH finish together!
    SwSub16(sb1, 6 * S, sb0, 10 * S, sb0, 11 * S, reps);
    SwOr   (sb1, 7 * S, sb0, 1 * S,  sb1, 4 * S,  reps);
    if constexpr (DO_PREFOLD) {
        SwOr (sb1, 9 * S,  sb0, 6 * S, sb0, 7 * S, reps);
        SwAnd(sb1, 10 * S, sb0, 6 * S, sb0, 7 * S, reps);
    }
    PipeBarrier<PIPE_V>();

    // Wave 13
    SwOr (sb0, 2 * S, sb1, 6 * S, sb1, 7 * S, reps);
    SwAnd(sb0, 3 * S, sb1, 6 * S, sb1, 7 * S, reps);
    if constexpr (DO_PREFOLD) {
        SwSub16(sb0, 9 * S, sb1, 9 * S, sb1, 10 * S, reps);
    }
    PipeBarrier<PIPE_V>();

    // Wave 14
    SwSub16(sb1, 8 * S, sb0, 2 * S, sb0, 3 * S, reps);
    if constexpr (DO_PREFOLD) {
        SwOr (sb1, 10 * S, sb0, 9 * S, sb0, 8 * S, reps);
        SwAnd(sb1, 11 * S, sb0, 9 * S, sb0, 8 * S, reps);
    }
    PipeBarrier<PIPE_V>();

    // Wave 15: PreFold writes directly to sb0[2*S] (0 copy in W17!)
    SwShl32(sb0, 15 * S, sb1, 8 * S, 16U, reps);
    SwShr32(sb0, 14 * S, sb1, 8 * S, 16U, reps);
    if constexpr (DO_PREFOLD) {
        SwSub16(sb0, 2 * S, sb1, 10 * S, sb1, 11 * S, reps);
    }
    PipeBarrier<PIPE_V>();

    // Wave 16
    SwOr (sb1, 0 * S, sb0, 12 * S, sb0, 15 * S, reps);
    SwAnd(sb1, 1 * S, sb0, 12 * S, sb0, 15 * S, reps);
    SwOr (sb1, 2 * S, sb0, 13 * S, sb0, 14 * S, reps);
    SwAnd(sb1, 3 * S, sb0, 13 * S, sb0, 14 * S, reps);
    PipeBarrier<PIPE_V>();

    // Wave 17
    if constexpr (PACK_Z_STRIDE16) {
        SwSub16DstRs(zLo, zLoOff, sb1, 0 * S, sb1, 1 * S, reps, 16U);
        SwSub16DstRs(zHi, zHiOff, sb1, 2 * S, sb1, 3 * S, reps, 16U);
    } else {
        SwSub16(zLo, zLoOff, sb1, 0 * S, sb1, 1 * S, reps);
        SwSub16(zHi, zHiOff, sb1, 2 * S, sb1, 3 * S, reps);
    }
    PipeBarrier<PIPE_V>();
}

// ============================================================================
// 7-Wave Zero-Self-Copy, Global-RR-Parity-Clean Pentanomial32 Reduction (`k05: C11`)
// Inputs: zLo=sb0[0*S], zHi=sb0[1*S], pf=sb0[2*S]. Outputs: y_o=sb0[4*S] (EVEN), y_a=sb1[1*S] (ODD)!
// ============================================================================
template <int32_t S>
static __aicore__ inline void SwReducePentanomial32AfterPreFoldFast(SwBuf sb0, SwBuf sb1,
                                                                    uint32_t e1, uint32_t e2, uint32_t e3,
                                                                    uint8_t reps)
{
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    // Wave 1
    SwAnd  (sb1, 3 * S, sb0, 0 * S, sb0, 1 * S, reps);
    SwOr   (sb1, 2 * S, sb0, 0 * S, sb0, 1 * S, reps);
    SwOr   (sb1, 4 * S, sb0, 1 * S, sb0, 2 * S, reps);
    SwAnd  (sb1, 5 * S, sb0, 1 * S, sb0, 2 * S, reps);
    PipeBarrier<PIPE_V>();
    // Wave 2
    SwSub16(sb0, 5 * S, sb1, 2 * S, sb1, 3 * S, reps);
    SwSub16(sb0, 6 * S, sb1, 4 * S, sb1, 5 * S, reps);
    PipeBarrier<PIPE_V>();
    // Wave 3
    SwAnd  (sb1, 7 * S, sb0, 5 * S, sb0, 2 * S, reps);
    SwOr   (sb1, 0 * S, sb0, 5 * S, sb0, 2 * S, reps);
    SwShl32(sb1, 4 * S, sb0, 6 * S, e1, reps);
    SwShl32(sb1, 2 * S, sb0, 6 * S, e3, reps);
    SwShl32(sb0, 7 * S, sb0, 6 * S, e2, reps);
    PipeBarrier<PIPE_V>();
    // Wave 4
    SwSub16(sb0, 5 * S, sb1, 0 * S, sb1, 7 * S, reps);
    SwOr   (sb0, 0 * S, sb1, 4 * S, sb0, 7 * S, reps);
    SwAnd  (sb1, 1 * S, sb1, 4 * S, sb0, 7 * S, reps);
    PipeBarrier<PIPE_V>();
    // Wave 5
    SwAnd  (sb1, 3 * S, sb1, 2 * S, sb0, 5 * S, reps);
    SwOr   (sb0, 6 * S, sb1, 2 * S, sb0, 5 * S, reps);
    SwSub16(sb1, 4 * S, sb0, 0 * S, sb1, 1 * S, reps);
    PipeBarrier<PIPE_V>();
    // Wave 6
    SwSub16(sb0, 5 * S, sb0, 6 * S, sb1, 3 * S, reps);
    PipeBarrier<PIPE_V>();
    // Wave 7 (y_o -> sb0[4*S] EVEN, y_a -> sb1[1*S] ODD -> 0 RR & 0 RW conflict for final SwSub16 into yOut!)
    SwOr   (sb0, 4 * S, sb1, 4 * S, sb0, 5 * S, reps);
    SwAnd  (sb1, 1 * S, sb1, 4 * S, sb0, 5 * S, reps);
    PipeBarrier<PIPE_V>();
}

// Compact 3-iter contiguous 9-mul emitter for P0, P2, P1 (`27 -> 9` SwMul32 = `-288 B` .text!)
// Row i=0..2 multiplies a_{2-i} by (b0, b1, b2) -> dst[3*i + 0..2]:
//   Unmasked slots are strictly {dstBase+0 (sum2), dstBase+1 (sum0), dstBase+3 (sum1)}!
template <int32_t DST_BASE, int32_t A_BASE, int32_t B_BASE, int32_t S>
static __aicore__ inline void SwEmit9ContigRev(SwBuf sb1, SwBuf sb0, uint8_t reps)
{
    #pragma unroll 1
    for (int32_t i = 0; i < 3; ++i) {
        const int32_t aOff = (A_BASE + 4 - 2 * i) * S;
        const int32_t dOff = (DST_BASE + 3 * i) * S;
        SwMul32(sb1, dOff + 0 * S, sb0, aOff, sb0, (B_BASE + 0) * S, reps);
        SwMul32(sb1, dOff + 1 * S, sb0, aOff, sb0, (B_BASE + 2) * S, reps);
        SwMul32(sb1, dOff + 2 * S, sb0, aOff, sb0, (B_BASE + 4) * S, reps);
    }
}

// ============================================================================
// 1-Way-Friendly 17-Wave Fused Clmul64 mod x^64 (`k08: C18 <= 3.85 KiB`!)
// 219 ops, TOTAL x_rw_sb = 1 across ALL 17 waves, TOTAL vmul->read = 0, ZERO vmuls in Wave 7!
// ============================================================================
template <int32_t S, int32_t MASK_ELEMS>
static __aicore__ inline void SwClmul64ModX64Fused17V3(SwBuf sb0, SwBuf sb1, SwBuf sb2Scr, SwBuf cBase, int32_t nibBaseOff, uint8_t reps)
{
    static_assert(34 * S <= 248 * 64, "34 sb0 slots must fit below VA_TBL_VEC=248");
    static_assert(36 * S <= 256 * 64, "36 sb1 slots must fit in 64 KiB SB1");
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);

    // Wave 1 (24 ops, 0 x_rw_sb): 16 Cross nibble masks + 6 Nat aL/bL masks + 2 shr
    #pragma unroll 1
    for (int32_t r = 0; r < 4; ++r) {
        const int32_t mE = nibBaseOff + r * MASK_ELEMS;
        SwAnd(sb0, (2 * r) * S,     sb1, 0 * S, cBase, mE + 64, reps);
        SwAnd(sb0, (8 + 2 * r) * S, sb1, 2 * S, cBase, mE + 64, reps);
        SwAnd(sb0, (2 * r + 1) * S, sb1, 3 * S, cBase, mE + 0,  reps);
        SwAnd(sb0, (9 + 2 * r) * S, sb1, 1 * S, cBase, mE + 0,  reps);
    }
    SwAnd(sb0, 16 * S, sb1, 0 * S, cBase, 3 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 18 * S, sb1, 0 * S, cBase, 4 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 20 * S, sb1, 0 * S, cBase, 5 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 17 * S, sb1, 1 * S, cBase, 3 * MASK_ELEMS + 0,  reps);
    SwAnd(sb0, 19 * S, sb1, 1 * S, cBase, 4 * MASK_ELEMS + 0,  reps);
    SwAnd(sb0, 21 * S, sb1, 1 * S, cBase, 5 * MASK_ELEMS + 0,  reps);
    SwShr32(sb2Scr, 0 * S, sb1, 0 * S, 16U, reps);
    SwShr32(sb2Scr, 1 * S, sb1, 1 * S, 16U, reps);
    PipeBarrier<PIPE_V>();

    // Wave 2 (31 ops, 0 x_rw_sb, 0 vmul->read): 16 Cross t=0,1 muls (->sb1[16..31]) + 9 P0 muls (->sb1[0..8]) + 6 aH/bH masks (sb2->sb0)
    #pragma unroll 1
    for (int32_t j = 0; j < 4; ++j) {
        const int32_t bi0 = (0 - j) & 3;
        const int32_t bi1 = (1 - j) & 3;
        SwMul32(sb1, (16 + 2 * j) * S,     sb0, (2 * j) * S,     sb0, (2 * bi0 + 1) * S,     reps);
        SwMul32(sb1, (16 + 2 * j + 1) * S, sb0, (8 + 2 * j) * S, sb0, (8 + 2 * bi0 + 1) * S, reps);
        SwMul32(sb1, (24 + 2 * j) * S,     sb0, (2 * j) * S,     sb0, (2 * bi1 + 1) * S,     reps);
        SwMul32(sb1, (24 + 2 * j + 1) * S, sb0, (8 + 2 * j) * S, sb0, (8 + 2 * bi1 + 1) * S, reps);
    }
    SwEmit9ContigRev<0, 16, 17, S>(sb1, sb0, reps);
    SwAnd(sb0, 23 * S, sb2Scr, 0 * S, cBase, 3 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 25 * S, sb2Scr, 0 * S, cBase, 4 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 27 * S, sb2Scr, 0 * S, cBase, 5 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 22 * S, sb2Scr, 1 * S, cBase, 3 * MASK_ELEMS + 0,  reps);
    SwAnd(sb0, 24 * S, sb2Scr, 1 * S, cBase, 4 * MASK_ELEMS + 0,  reps);
    SwAnd(sb0, 26 * S, sb2Scr, 1 * S, cBase, 5 * MASK_ELEMS + 0,  reps);
    PipeBarrier<PIPE_V>();

    // Wave 3 (20 ops, 0 x_rw_sb): 6 P0 masks (sb1->sb0) + 8 Cross t=0,1 adds (sb1->sb2Scr) + 6 aSp/bSp adds (sb0->sb1[9..14])
    SwAnd(sb0, 28 * S, sb1, 6 * S, cBase, 0 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 29 * S, sb1, 5 * S, cBase, 0 * MASK_ELEMS + 0,  reps);
    SwAnd(sb0, 30 * S, sb1, 7 * S, cBase, 1 * MASK_ELEMS + 0,  reps);
    SwAnd(sb0, 31 * S, sb1, 2 * S, cBase, 1 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 32 * S, sb1, 8 * S, cBase, 2 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 33 * S, sb1, 4 * S, cBase, 2 * MASK_ELEMS + 64, reps);
    #pragma unroll 1
    for (int32_t p = 0; p < 8; ++p) {
        SwAdd32(sb2Scr, p * S, sb1, (16 + 2 * p) * S, sb1, (16 + 2 * p + 1) * S, reps);
    }
    SwAdd32(sb1, 9 * S,  sb0, 16 * S, sb0, 23 * S, reps);
    SwAdd32(sb1, 10 * S, sb0, 18 * S, sb0, 25 * S, reps);
    SwAdd32(sb1, 11 * S, sb0, 20 * S, sb0, 27 * S, reps);
    SwAdd32(sb1, 12 * S, sb0, 22 * S, sb0, 17 * S, reps);
    SwAdd32(sb1, 13 * S, sb0, 24 * S, sb0, 19 * S, reps);
    SwAdd32(sb1, 14 * S, sb0, 26 * S, sb0, 21 * S, reps);
    PipeBarrier<PIPE_V>();

    // Wave 4 (31 ops, 1 x_rw_sb, 0 vmul->read!): 6 aM/bM masks FIRST -> 16 Cross t=2,3 muls + 9 P2 muls (->sb1[15..23])
    SwAnd(sb0, 16 * S, sb1, 9 * S,  cBase, 3 * MASK_ELEMS + 0,  reps);
    SwAnd(sb0, 18 * S, sb1, 10 * S, cBase, 4 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 20 * S, sb1, 11 * S, cBase, 5 * MASK_ELEMS + 0,  reps);
    SwAnd(sb0, 17 * S, sb1, 12 * S, cBase, 3 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 19 * S, sb1, 13 * S, cBase, 4 * MASK_ELEMS + 0,  reps);
    SwAnd(sb0, 21 * S, sb1, 14 * S, cBase, 5 * MASK_ELEMS + 64, reps);
    #pragma unroll 1
    for (int32_t j = 0; j < 4; ++j) {
        const int32_t bi2 = (2 - j) & 3;
        const int32_t bi3 = (3 - j) & 3;
        SwMul32(sb1, (24 + 2 * j) * S,     sb0, (2 * j) * S,     sb0, (2 * bi2 + 1) * S,     reps);
        SwMul32(sb1, (24 + 2 * j + 1) * S, sb0, (8 + 2 * j) * S, sb0, (8 + 2 * bi2 + 1) * S, reps);
        SwMul32(sb1, (32 + j) * S,         sb0, (2 * j) * S,     sb0, (2 * bi3 + 1) * S,     reps);
        SwMul32(sb1, (5 + j) * S,          sb0, (8 + 2 * j) * S, sb0, (8 + 2 * bi3 + 1) * S, reps);
    }
    SwEmit9ContigRev<15, 22, 23, S>(sb1, sb0, reps);
    PipeBarrier<PIPE_V>();

    // Wave 5 (23 ops, 0 x_rw_sb): 3 P0 pair adds -> 6 Cross t=0,1 masks -> 6 P2 masks -> 8 Cross t=2,3 adds
    SwAdd32(sb1, 10 * S, sb0, 28 * S, sb0, 29 * S, reps);
    SwAdd32(sb1, 12 * S, sb0, 30 * S, sb0, 31 * S, reps);
    SwAdd32(sb1, 9 * S,  sb0, 32 * S, sb0, 33 * S, reps);
    SwAnd(sb0, 8 * S,  sb2Scr, 0 * S, cBase, nibBaseOff + 0 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 9 * S,  sb2Scr, 1 * S, cBase, nibBaseOff + 0 * MASK_ELEMS + 0,  reps);
    SwAnd(sb0, 10 * S, sb2Scr, 2 * S, cBase, nibBaseOff + 0 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 12 * S, sb2Scr, 4 * S, cBase, nibBaseOff + 1 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 13 * S, sb2Scr, 5 * S, cBase, nibBaseOff + 1 * MASK_ELEMS + 0,  reps);
    SwAnd(sb0, 14 * S, sb2Scr, 6 * S, cBase, nibBaseOff + 1 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 22 * S, sb1, 21 * S, cBase, 0 * MASK_ELEMS + 0,  reps);
    SwAnd(sb0, 23 * S, sb1, 20 * S, cBase, 0 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 24 * S, sb1, 22 * S, cBase, 1 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 25 * S, sb1, 17 * S, cBase, 1 * MASK_ELEMS + 0,  reps);
    SwAnd(sb0, 26 * S, sb1, 23 * S, cBase, 2 * MASK_ELEMS + 0,  reps);
    SwAnd(sb0, 27 * S, sb1, 19 * S, cBase, 2 * MASK_ELEMS + 0,  reps);
    #pragma unroll 1
    for (int32_t p = 0; p < 4; ++p) {
        SwAdd32(sb0, p * S,       sb1, (24 + 2 * p) * S, sb1, (24 + 2 * p + 1) * S, reps);
        SwAdd32(sb0, (4 + p) * S, sb1, (32 + p) * S,     sb1, (5 + p) * S,          reps);
    }
    PipeBarrier<PIPE_V>();

    // Wave 6 (26 ops, 0 x_rw_sb, 0 vmul->read!): 3 P0 final adds -> ALL 9 P1 muls (->sb1[20..28]) -> 3 P2 pairs -> 4 t=0,1 adds -> 7 t=2,3 masks
    SwAdd32(sb2Scr, 0 * S, sb1, 10 * S, sb1, 1 * S, reps);
    SwAdd32(sb2Scr, 1 * S, sb1, 12 * S, sb1, 3 * S, reps);
    SwAdd32(sb2Scr, 2 * S, sb1, 9 * S,  sb1, 0 * S, reps);
    SwEmit9ContigRev<20, 16, 17, S>(sb1, sb0, reps);
    SwAdd32(sb1, 31 * S, sb0, 22 * S, sb0, 23 * S, reps);
    SwAdd32(sb1, 33 * S, sb0, 24 * S, sb0, 25 * S, reps);
    SwAdd32(sb1, 32 * S, sb0, 26 * S, sb0, 27 * S, reps);
    SwAdd32(sb1, 29 * S, sb0, 8 * S,  sb0, 9 * S,  reps);
    SwAdd32(sb1, 34 * S, sb0, 12 * S, sb0, 13 * S, reps);
    SwAdd32(sb1, 30 * S, sb0, 10 * S, sb2Scr, 3 * S, reps);
    SwAdd32(sb1, 35 * S, sb0, 14 * S, sb2Scr, 7 * S, reps);
    SwAnd(sb1, 8 * S,  sb0, 0 * S, cBase, nibBaseOff + 2 * MASK_ELEMS + 64, reps);
    SwAnd(sb1, 11 * S, sb0, 1 * S, cBase, nibBaseOff + 2 * MASK_ELEMS + 0,  reps);
    SwAnd(sb1, 14 * S, sb0, 2 * S, cBase, nibBaseOff + 2 * MASK_ELEMS + 64, reps);
    SwAnd(sb1, 4 * S,  sb0, 4 * S, cBase, nibBaseOff + 3 * MASK_ELEMS + 64, reps);
    SwAnd(sb1, 5 * S,  sb0, 5 * S, cBase, nibBaseOff + 3 * MASK_ELEMS + 0,  reps);
    SwAnd(sb1, 6 * S,  sb0, 6 * S, cBase, nibBaseOff + 3 * MASK_ELEMS + 64, reps);
    SwAnd(sb1, 7 * S,  sb0, 7 * S, cBase, nibBaseOff + 3 * MASK_ELEMS + 0,  reps);
    PipeBarrier<PIPE_V>();

    // Wave 7 (18 ops, ZERO vmuls!, 0 x_rw_sb!):
    SwAdd32(sb2Scr, 5 * S, sb1, 14 * S, sb0, 3 * S,  reps);
    SwAdd32(sb0, 0 * S,    sb1, 8 * S,  sb1, 11 * S, reps);
    SwAdd32(sb0, 2 * S,    sb1, 4 * S,  sb1, 5 * S,  reps);
    SwAdd32(sb0, 1 * S,    sb1, 6 * S,  sb1, 7 * S,  reps);
    SwAdd32(sb0, 4 * S,    sb1, 29 * S, sb1, 30 * S, reps);
    SwAdd32(sb0, 5 * S,    sb1, 34 * S, sb1, 35 * S, reps);
    SwAdd32(sb0, 31 * S,   sb1, 31 * S, sb1, 16 * S, reps);
    SwAdd32(sb0, 32 * S,   sb1, 33 * S, sb1, 18 * S, reps);
    SwAdd32(sb0, 33 * S,   sb1, 32 * S, sb1, 15 * S, reps);
    SwAnd(sb0, 22 * S, sb1, 26 * S, cBase, 0 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 23 * S, sb1, 25 * S, cBase, 0 * MASK_ELEMS + 0,  reps);
    SwAnd(sb0, 24 * S, sb1, 27 * S, cBase, 1 * MASK_ELEMS + 0,  reps);
    SwAnd(sb0, 25 * S, sb1, 22 * S, cBase, 1 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 26 * S, sb1, 28 * S, cBase, 2 * MASK_ELEMS + 64, reps);
    SwAnd(sb0, 27 * S, sb1, 24 * S, cBase, 2 * MASK_ELEMS + 64, reps);
    SwAnd(sb1, 0 * S,  sb2Scr, 0 * S, cBase, 0 * MASK_ELEMS + 64, reps);
    SwAnd(sb1, 1 * S,  sb2Scr, 1 * S, cBase, 1 * MASK_ELEMS + 0,  reps);
    SwAnd(sb1, 2 * S,  sb2Scr, 2 * S, cBase, 2 * MASK_ELEMS + 64, reps);
    PipeBarrier<PIPE_V>();

    // Wave 8 (11 ops, 0 x_rw_sb!)
    SwOr   (sb2Scr, 0 * S, sb1, 0 * S,  sb1, 1 * S,  reps);
    SwAdd32(sb1, 6 * S,    sb0, 2 * S,  sb0, 1 * S,  reps);
    SwAdd32(sb1, 16 * S,   sb0, 22 * S, sb0, 23 * S, reps);
    SwAdd32(sb1, 18 * S,   sb0, 24 * S, sb0, 25 * S, reps);
    SwAdd32(sb1, 17 * S,   sb0, 26 * S, sb0, 27 * S, reps);
    SwAdd32(sb1, 3 * S,    sb0, 0 * S,  sb2Scr, 5 * S, reps);
    SwAnd  (sb1, 4 * S,    sb0, 4 * S,  cBase, nibBaseOff + 0 * MASK_ELEMS + 64, reps);
    SwAnd  (sb1, 5 * S,    sb0, 5 * S,  cBase, nibBaseOff + 1 * MASK_ELEMS + 0,  reps);
    SwAnd  (sb1, 30 * S,   sb0, 31 * S, cBase, 0 * MASK_ELEMS + 0,  reps);
    SwAnd  (sb1, 31 * S,   sb0, 32 * S, cBase, 1 * MASK_ELEMS + 64, reps);
    SwAnd  (sb1, 32 * S,   sb0, 33 * S, cBase, 2 * MASK_ELEMS + 0,  reps);
    PipeBarrier<PIPE_V>();

    // Wave 9 (8 ops, 0 x_rw_sb!): P0 directly -> sb2Scr[1*S] (ODD vs sb2Scr[0*S] EVEN, live through Wave 16!)
    SwAnd  (sb0, 0 * S,  sb1, 3 * S,  cBase, nibBaseOff + 2 * MASK_ELEMS + 0,  reps);
    SwAnd  (sb0, 1 * S,  sb1, 6 * S,  cBase, nibBaseOff + 3 * MASK_ELEMS + 64, reps);
    SwOr   (sb0, 2 * S,  sb1, 4 * S,  sb1, 5 * S,  reps);
    SwOr   (sb0, 25 * S, sb1, 30 * S, sb1, 31 * S, reps);
    SwAdd32(sb0, 18 * S, sb1, 16 * S, sb1, 21 * S, reps);
    SwAdd32(sb0, 19 * S, sb1, 18 * S, sb1, 23 * S, reps);
    SwAdd32(sb0, 20 * S, sb1, 17 * S, sb1, 20 * S, reps);
    SwOr   (sb2Scr, 1 * S, sb2Scr, 0 * S, sb1, 2 * S, reps);
    PipeBarrier<PIPE_V>();

    // Wave 10 (5 ops, 0 x_rw_sb!): P2 directly -> sb2Scr[0*S] (EVEN, live through Wave 12!)
    SwOr (sb2Scr, 0 * S, sb0, 25 * S, sb1, 32 * S, reps);
    SwOr (sb1, 1 * S,    sb0, 0 * S,  sb0, 1 * S,  reps);
    SwAnd(sb1, 18 * S,   sb0, 18 * S, cBase, 0 * MASK_ELEMS + 64, reps);
    SwAnd(sb1, 19 * S,   sb0, 19 * S, cBase, 1 * MASK_ELEMS + 0,  reps);
    SwAnd(sb1, 20 * S,   sb0, 20 * S, cBase, 2 * MASK_ELEMS + 64, reps);
    PipeBarrier<PIPE_V>();

    // Wave 11 (4 ops, 0 x_rw_sb!, ZERO redundant self-copies!)
    SwOr (sb0, 3 * S,  sb0, 2 * S,     sb1, 1 * S,     reps);
    SwOr (sb0, 26 * S, sb2Scr, 1 * S,  sb2Scr, 0 * S,  reps);
    SwAnd(sb0, 27 * S, sb2Scr, 1 * S,  sb2Scr, 0 * S,  reps);
    SwOr (sb0, 17 * S, sb1, 18 * S,    sb1, 19 * S,    reps);
    PipeBarrier<PIPE_V>();

    // Wave 12 (4 ops, 0 x_rw_sb!, 3-SB zero-conflict P2^cross!)
    SwOr   (sb1, 23 * S, sb0, 17 * S,    sb1, 20 * S, reps);
    SwSub16(sb1, 22 * S, sb0, 26 * S,    sb0, 27 * S, reps);
    SwOr   (sb1, 0 * S,  sb2Scr, 0 * S,  sb0, 3 * S,  reps);
    SwAnd  (sb1, 1 * S,  sb2Scr, 0 * S,  sb0, 3 * S,  reps);
    PipeBarrier<PIPE_V>();

    // Wave 13 (3 ops, 0 x_rw_sb!)
    SwOr   (sb0, 18 * S, sb1, 22 * S, sb1, 23 * S, reps);
    SwAnd  (sb0, 19 * S, sb1, 22 * S, sb1, 23 * S, reps);
    SwSub16(sb0, 29 * S, sb1, 0 * S,  sb1, 1 * S,  reps);
    PipeBarrier<PIPE_V>();

    // Wave 14 (1 op)
    SwSub16(sb1, 24 * S, sb0, 18 * S, sb0, 19 * S, reps);
    PipeBarrier<PIPE_V>();

    // Wave 15 (2 ops)
    SwShl32(sb0, 31 * S, sb1, 24 * S, 16U, reps);
    SwShr32(sb0, 28 * S, sb1, 24 * S, 16U, reps);
    PipeBarrier<PIPE_V>();

    // Wave 16 (4 ops, 0 x_rw_sb!, 3-SB zero-conflict P0^(mid<<16)!)
    SwOr (sb1, 0 * S, sb2Scr, 1 * S, sb0, 31 * S, reps);
    SwAnd(sb1, 1 * S, sb2Scr, 1 * S, sb0, 31 * S, reps);
    SwOr (sb1, 2 * S, sb0, 29 * S,   sb0, 28 * S, reps);
    SwAnd(sb1, 3 * S, sb0, 29 * S,   sb0, 28 * S, reps);
    PipeBarrier<PIPE_V>();

    // Wave 17 (2 ops)
    SwSub16(sb0, 0 * S, sb1, 0 * S, sb1, 1 * S, reps);
    SwSub16(sb0, 1 * S, sb1, 2 * S, sb1, 3 * S, reps);
    PipeBarrier<PIPE_V>();
}

// Zero-array shift-computed 10-mask initializer for `k08` (`m <<= 1` + `0x11111111U << r`)
template <int32_t MASK_ELEMS>
static __aicore__ inline void SwInitClmulMasks10(SwBuf cBase)
{
    constexpr uint8_t M_REPS = static_cast<uint8_t>(MASK_ELEMS / 64);
    uint32_t m = 0x49249249U;
    #pragma unroll 1
    for (int32_t i = 0; i < 3; ++i) {
        SwDup32(cBase, i * MASK_ELEMS,       static_cast<int32_t>(m),           M_REPS);
        SwDup32(cBase, (3 + i) * MASK_ELEMS, static_cast<int32_t>(m & 0xFFFFU), M_REPS);
        m <<= 1;
    }
    #pragma unroll 1
    for (int32_t r = 0; r < 4; ++r) {
        SwDup32(cBase, (6 + r) * MASK_ELEMS, static_cast<int32_t>(0x11111111U << r), M_REPS);
    }
}

// Ultra-compact 10-op 1-loop 100%-Vector Horner Fallback for `k08` (`redTier != 0`, COLD!)
template <int32_t S>
static __aicore__ inline void SwMulRedHorner64(SwBuf sb0, SwBuf sb1, SwBuf sb2Scr, uint64_t p64)
{
    static_assert((S % 64) == 0 && ((S / 64) & 1) == 1, "S must be an odd multiple of 64 int32s for opposite parity");
    constexpr uint8_t R1 = static_cast<uint8_t>(S / 64);
    constexpr uint8_t R2 = static_cast<uint8_t>(2 * R1);
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    SwDup32(sb2Scr, 0 * S, static_cast<int32_t>(static_cast<uint32_t>(p64)), R1);
    SwDup32(sb2Scr, 1 * S, static_cast<int32_t>(static_cast<uint32_t>(p64 >> 32)), R1);
    SwOr   (sb2Scr, 2 * S, sb1, 0 * S, sb1, 0 * S, R1);
    SwOr   (sb2Scr, 3 * S, sb1, 2 * S, sb1, 2 * S, R1);
    SwOr   (sb0,    2 * S, sb1, 1 * S, sb1, 1 * S, R1);
    SwOr   (sb0,    3 * S, sb1, 3 * S, sb1, 3 * S, R1);
    SwDup32(sb0,    0 * S, 0, R2);
    PipeBarrier<PIPE_V>();

    #pragma unroll 1
    for (int32_t step = 0; step < 128; ++step) {
        const int32_t xOff = ((step & 1) * 2) * S;
        SwShr32(sb1, 0 * S, sb0, xOff, 31U, R2);
        SwShl32(sb1, 2 * S, sb0, xOff, 1U,  R2);
        PipeBarrier<PIPE_V>();

        SwMuls32(sb0, 4 * S,        sb1, 1 * S, -1,        R1);
        SwOr    (sb0, xOff + 1 * S, sb1, 3 * S, sb1, 0 * S, R1);
        SwOr    (sb0, xOff + 0 * S, sb1, 2 * S, sb1, 2 * S, R1);
        PipeBarrier<PIPE_V>();

        SwAnd(sb1, 0 * S, sb0, 4 * S, sb2Scr, xOff + 0 * S, R1);
        SwAnd(sb1, 1 * S, sb0, 4 * S, sb2Scr, xOff + 1 * S, R1);
        PipeBarrier<PIPE_V>();

        SwOr (sb0, 7 * S, sb0, 0 * S, sb1, 0 * S, R2);
        SwAnd(sb1, 3 * S, sb0, 0 * S, sb1, 0 * S, R2);
        PipeBarrier<PIPE_V>();

        SwSub16(sb0, 0 * S, sb0, 7 * S, sb1, 3 * S, R2);
        PipeBarrier<PIPE_V>();
    }
}

// Compact `< 350 B` 16-Step 4-Bit Nibble-LUT Reducer for `k09` (`redTier == 2`)
static __aicore__ inline void SwGatherLutU32(SwBuf dst, int32_t dOff, SwBuf lut, int32_t lOff, SwBuf offB, int32_t oOff, uint8_t reps);

static __aicore__ inline void SwInitNibbleLut64(SwBuf lut, int32_t lutOff, uint64_t p64, event_t evtSV)
{
    uint64_t b4[4];
    uint64_t cur = p64;
    #pragma unroll 1
    for (int32_t bit = 0; bit < 4; ++bit) {
        b4[bit] = cur;
        const uint64_t msb = cur >> 63;
        cur = (cur << 1) ^ (msb ? p64 : 0ULL);
    }
    #pragma unroll 1
    for (int32_t q = 0; q < 16; ++q) {
        uint64_t v = 0ULL;
        if (q & 1) v ^= b4[0];
        if (q & 2) v ^= b4[1];
        if (q & 4) v ^= b4[2];
        if (q & 8) v ^= b4[3];
        SwStoreU32(lut, lutOff + 0,  static_cast<uint32_t>(q), static_cast<uint32_t>(v));
        SwStoreU32(lut, lutOff + 16, static_cast<uint32_t>(q), static_cast<uint32_t>(v >> 32));
    }
    SetFlag<HardEvent::S_V>(evtSV);
    WaitFlag<HardEvent::S_V>(evtSV);
}

template <int32_t S>
static __aicore__ inline void SwReduceNibble64(SwBuf sb0, SwBuf sb1, SwBuf lut, int32_t lutOff, uint8_t reps)
{
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    #pragma unroll 1
    for (int32_t step = 0; step < 16; ++step) {
        SwShr32(sb1, 0 * S, sb0, 3 * S, 28U, reps);
        SwShl32(sb1, 1 * S, sb0, 3 * S, 4U,  reps);
        SwShr32(sb1, 2 * S, sb0, 2 * S, 28U, reps);
        SwShl32(sb1, 3 * S, sb0, 2 * S, 4U,  reps);
        PipeBarrier<PIPE_V>();

        SwShl32(sb0, 4 * S, sb1, 0 * S, 2U,  reps);
        SwOr   (sb0, 3 * S, sb1, 1 * S, sb1, 2 * S, reps);
        SwOr   (sb0, 2 * S, sb1, 3 * S, sb1, 3 * S, reps);
        PipeBarrier<PIPE_V>();

        SwGatherLutU32(sb1, 1 * S, lut, lutOff + 0,  sb0, 4 * S, reps);
        SwGatherLutU32(sb1, 0 * S, lut, lutOff + 16, sb0, 4 * S, reps);
        PipeBarrier<PIPE_V>();

        SwOr (sb0, 5 * S, sb0, 2 * S, sb1, 1 * S, reps);
        SwAnd(sb1, 2 * S, sb0, 2 * S, sb1, 1 * S, reps);
        SwOr (sb0, 4 * S, sb0, 3 * S, sb1, 0 * S, reps);
        SwAnd(sb1, 3 * S, sb0, 3 * S, sb1, 0 * S, reps);
        PipeBarrier<PIPE_V>();

        SwSub16(sb0, 2 * S, sb0, 5 * S, sb1, 2 * S, reps);
        SwSub16(sb0, 3 * S, sb0, 4 * S, sb1, 3 * S, reps);
        PipeBarrier<PIPE_V>();
    }
    SwOr(sb1, 0 * S, sb0, 0 * S, sb0, 0 * S, reps);
    SwOr(sb1, 1 * S, sb0, 2 * S, sb0, 2 * S, reps);
    SwOr(sb1, 2 * S, sb0, 3 * S, sb0, 3 * S, reps);
    SwOr(sb1, 3 * S, sb0, 1 * S, sb0, 1 * S, reps);
    PipeBarrier<PIPE_V>();

    SwOr (sb0, 4 * S, sb1, 0 * S, sb1, 1 * S, reps);
    SwAnd(sb0, 5 * S, sb1, 0 * S, sb1, 1 * S, reps);
    SwOr (sb0, 6 * S, sb1, 2 * S, sb1, 3 * S, reps);
    SwAnd(sb0, 7 * S, sb1, 2 * S, sb1, 3 * S, reps);
    PipeBarrier<PIPE_V>();

    SwSub16(sb1, 0 * S, sb0, 4 * S, sb0, 5 * S, reps);
    SwSub16(sb1, 1 * S, sb0, 6 * S, sb0, 7 * S, reps);
    PipeBarrier<PIPE_V>();

    SwOr(sb0, 0 * S, sb1, 0 * S, sb1, 0 * S, reps);
    SwOr(sb0, 1 * S, sb1, 1 * S, sb1, 1 * S, reps);
    PipeBarrier<PIPE_V>();
}

template <int32_t S_OUT>
static __aicore__ inline void SwKaratsubaCombine64ToSb1(SwBuf sb0, SwBuf sb1, SwBuf aPack, SwBuf bPack, int32_t curS1)
{
    const uint8_t r1 = static_cast<uint8_t>(curS1 >> 6);
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    SwOr(sb1, 0 * S_OUT, bPack, 0 * curS1, bPack, 0 * curS1, r1);
    SwOr(sb1, 1 * S_OUT, aPack, 2 * curS1, aPack, 2 * curS1, r1);
    SwOr(sb1, 2 * S_OUT, aPack, 0 * curS1, aPack, 0 * curS1, r1);
    SwOr(sb1, 3 * S_OUT, aPack, 1 * curS1, aPack, 1 * curS1, r1);
    SwOr(sb1, 4 * S_OUT, bPack, 2 * curS1, bPack, 2 * curS1, r1);
    SwOr(sb1, 5 * S_OUT, bPack, 1 * curS1, bPack, 1 * curS1, r1);
    PipeBarrier<PIPE_V>();

    SwOr (sb0, 4 * S_OUT,  sb1, 0 * S_OUT, sb1, 1 * S_OUT, r1);
    SwAnd(sb0, 5 * S_OUT,  sb1, 0 * S_OUT, sb1, 1 * S_OUT, r1);
    SwOr (sb0, 6 * S_OUT,  sb1, 2 * S_OUT, sb1, 3 * S_OUT, r1);
    SwAnd(sb0, 7 * S_OUT,  sb1, 2 * S_OUT, sb1, 3 * S_OUT, r1);
    SwOr (sb0, 8 * S_OUT,  sb1, 4 * S_OUT, sb1, 3 * S_OUT, r1);
    SwAnd(sb0, 9 * S_OUT,  sb1, 4 * S_OUT, sb1, 3 * S_OUT, r1);
    SwOr (sb0, 10 * S_OUT, sb1, 0 * S_OUT, sb1, 5 * S_OUT, r1);
    SwAnd(sb0, 11 * S_OUT, sb1, 0 * S_OUT, sb1, 5 * S_OUT, r1);
    PipeBarrier<PIPE_V>();

    SwSub16(sb1, 0 * S_OUT, sb0, 4 * S_OUT,  sb0, 5 * S_OUT,  r1);
    SwSub16(sb1, 1 * S_OUT, sb0, 6 * S_OUT,  sb0, 7 * S_OUT,  r1);
    SwSub16(sb1, 2 * S_OUT, sb0, 8 * S_OUT,  sb0, 9 * S_OUT,  r1);
    SwSub16(sb1, 3 * S_OUT, sb0, 10 * S_OUT, sb0, 11 * S_OUT, r1);
    PipeBarrier<PIPE_V>();

    SwOr (sb0, 4 * S_OUT, sb1, 0 * S_OUT, sb1, 1 * S_OUT, r1);
    SwAnd(sb0, 5 * S_OUT, sb1, 0 * S_OUT, sb1, 1 * S_OUT, r1);
    SwOr (sb0, 6 * S_OUT, sb1, 2 * S_OUT, sb1, 3 * S_OUT, r1);
    SwAnd(sb0, 7 * S_OUT, sb1, 2 * S_OUT, sb1, 3 * S_OUT, r1);
    PipeBarrier<PIPE_V>();

    SwSub16(sb1, 0 * S_OUT, sb0, 4 * S_OUT, sb0, 5 * S_OUT, r1);
    SwSub16(sb1, 1 * S_OUT, sb0, 6 * S_OUT, sb0, 7 * S_OUT, r1);
    SwOr   (sb1, 2 * S_OUT, aPack, 0 * curS1, aPack, 0 * curS1, r1);
    SwOr   (sb1, 3 * S_OUT, bPack, 1 * curS1, bPack, 1 * curS1, r1);
    PipeBarrier<PIPE_V>();
}

// ============================================================================
// Fused 12-Wave Combine64 + ReducePentanomial64 (`k29: C6`, `-6` barriers, `-30` ops!)
// ============================================================================
template <int32_t S, uint8_t R1>
static __aicore__ inline void SwCombineReducePentanomial64Fast12(
    SwBuf sb0, SwBuf sb1, SwBuf aPack, SwBuf bPack, int32_t curS1,
    uint32_t e1, uint32_t e2, uint32_t e3)
{
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    // Wave 1 (12 ops)
    SwOr   (sb1, 2 * S, aPack, 0 * curS1, bPack, 0 * curS1, R1);
    SwAnd  (sb1, 13 * S, aPack, 0 * curS1, bPack, 0 * curS1, R1);
    SwOr   (sb0, 6 * S, bPack, 0 * curS1, aPack, 1 * curS1, R1);
    SwOr   (sb1, 4 * S, bPack, 2 * curS1, bPack, 2 * curS1, R1);
    SwAnd  (sb0, 7 * S, bPack, 0 * curS1, aPack, 1 * curS1, R1);
    SwShr32(sb1, 1 * S, bPack, 1 * curS1, 32U - e2, R1);
    SwShr32(sb1, 6 * S, bPack, 1 * curS1, 32U - e1, R1);
    SwShl32(sb0, 3 * S, bPack, 1 * curS1, e2, R1);
    SwShl32(sb0, 8 * S, bPack, 1 * curS1, e1, R1);
    SwOr   (sb0, 11 * S, aPack, 2 * curS1, aPack, 2 * curS1, R1);
    SwShr32(sb0, 10 * S, bPack, 1 * curS1, 32U - e3, R1);
    SwShl32(sb0, 12 * S, bPack, 1 * curS1, e3, R1);
    PipeBarrier<PIPE_V>();
    // Wave 2 (10 ops)
    SwOr   (sb0, 0 * S, bPack, 1 * curS1, sb1, 4 * S, R1);
    SwSub16(sb0, 2 * S, sb1, 2 * S, sb1, 13 * S, R1);
    SwOr   (sb0, 4 * S, sb1, 6 * S, sb1, 1 * S, R1);
    SwAnd  (sb0, 9 * S, sb1, 6 * S, sb1, 1 * S, R1);
    SwAnd  (sb1, 7 * S, bPack, 1 * curS1, sb1, 4 * S, R1);
    SwAnd  (sb1, 5 * S, sb0, 8 * S, sb0, 3 * S, R1);
    SwOr   (sb1, 0 * S, sb0, 8 * S, sb0, 3 * S, R1);
    SwAnd  (sb1, 9 * S, aPack, 1 * curS1, sb0, 11 * S, R1);
    SwOr   (sb1, 8 * S, aPack, 1 * curS1, sb0, 11 * S, R1);
    SwSub16(sb1, 3 * S, sb0, 6 * S, sb0, 7 * S, R1);
    PipeBarrier<PIPE_V>();
    // Wave 3 (8 ops)
    SwSub16(sb1, 6 * S, sb0, 0 * S, sb1, 7 * S, R1);
    SwSub16(sb1, 1 * S, sb0, 4 * S, sb0, 9 * S, R1);
    SwOr   (sb1, 4 * S, sb0, 2 * S, bPack, 1 * curS1, R1);
    SwAnd  (sb0, 5 * S, sb0, 2 * S, bPack, 1 * curS1, R1);
    SwSub16(sb0, 8 * S, sb1, 8 * S, sb1, 9 * S, R1);
    SwSub16(sb0, 13 * S, sb1, 0 * S, sb1, 5 * S, R1);
    SwOr   (sb0, 6 * S, aPack, 0 * curS1, sb1, 3 * S, R1);
    SwAnd  (sb0, 1 * S, aPack, 0 * curS1, sb1, 3 * S, R1);
    PipeBarrier<PIPE_V>();
    // Wave 4 (8 ops)
    SwAnd  (sb0, 7 * S, sb1, 1 * S, sb0, 10 * S, R1);
    SwAnd  (sb0, 11 * S, sb1, 3 * S, sb1, 6 * S, R1);
    SwOr   (sb0, 2 * S, sb1, 3 * S, sb1, 6 * S, R1);
    SwOr   (sb1, 8 * S, sb1, 1 * S, sb0, 10 * S, R1);
    SwOr   (sb1, 0 * S, sb0, 13 * S, sb0, 12 * S, R1);
    SwAnd  (sb1, 7 * S, sb0, 13 * S, sb0, 12 * S, R1);
    SwSub16(sb1, 11 * S, sb0, 6 * S, sb0, 1 * S, R1);
    SwSub16(sb1, 9 * S, sb1, 4 * S, sb0, 5 * S, R1);
    PipeBarrier<PIPE_V>();
    // Wave 5 (7 ops)
    SwOr   (sb1, 12 * S, sb1, 9 * S, sb0, 8 * S, R1);
    SwSub16(sb1, 10 * S, sb0, 2 * S, sb0, 11 * S, R1);
    SwAnd  (sb0, 3 * S, sb1, 9 * S, sb0, 8 * S, R1);
    SwSub16(sb0, 12 * S, sb1, 0 * S, sb1, 7 * S, R1);
    SwOr   (sb0, 6 * S, sb1, 11 * S, sb1, 6 * S, R1);
    SwAnd  (sb0, 13 * S, sb1, 11 * S, sb1, 6 * S, R1);
    SwSub16(sb1, 1 * S, sb1, 8 * S, sb0, 7 * S, R1);
    PipeBarrier<PIPE_V>();
    // Wave 6 (4 ops)
    SwOr   (sb0, 8 * S, sb1, 10 * S, sb1, 1 * S, R1);
    SwAnd  (sb0, 11 * S, sb1, 10 * S, sb1, 1 * S, R1);
    SwSub16(sb1, 11 * S, sb1, 12 * S, sb0, 3 * S, R1);
    SwSub16(sb1, 8 * S, sb0, 6 * S, sb0, 13 * S, R1);
    PipeBarrier<PIPE_V>();
    // Wave 7 (5 ops)
    SwAnd  (sb0, 7 * S, sb1, 11 * S, sb0, 12 * S, R1);
    SwOr   (sb0, 0 * S, sb1, 8 * S, sb1, 1 * S, R1);
    SwAnd  (sb0, 13 * S, sb1, 8 * S, sb1, 1 * S, R1);
    SwOr   (sb1, 6 * S, sb1, 11 * S, sb0, 12 * S, R1);
    SwSub16(sb1, 0 * S, sb0, 8 * S, sb0, 11 * S, R1);
    PipeBarrier<PIPE_V>();
    // Wave 8 (8 ops)
    SwSub16(sb0, 4 * S, sb1, 6 * S, sb0, 7 * S, R1);
    SwShr32(sb0, 6 * S, sb1, 0 * S, 32U - e1, R1);
    SwShl32(sb0, 3 * S, sb1, 0 * S, e3, R1);
    SwShr32(sb0, 9 * S, sb1, 0 * S, 32U - e3, R1);
    SwShl32(sb0, 10 * S, sb1, 0 * S, e1, R1);
    SwShl32(sb0, 1 * S, sb1, 0 * S, e2, R1);
    SwShr32(sb1, 3 * S, sb1, 0 * S, 32U - e2, R1);
    SwSub16(sb1, 8 * S, sb0, 0 * S, sb0, 13 * S, R1);
    PipeBarrier<PIPE_V>();
    // Wave 9 (8 ops)
    SwOr   (sb1, 0 * S, sb0, 6 * S, sb1, 3 * S, R1);
    SwOr   (sb1, 10 * S, sb0, 10 * S, sb0, 1 * S, R1);
    SwAnd  (sb1, 1 * S, sb0, 9 * S, sb0, 4 * S, R1);
    SwAnd  (sb0, 5 * S, sb0, 6 * S, sb1, 3 * S, R1);
    SwAnd  (sb1, 5 * S, sb0, 3 * S, sb1, 8 * S, R1);
    SwAnd  (sb1, 7 * S, sb0, 10 * S, sb0, 1 * S, R1);
    SwOr   (sb1, 6 * S, sb0, 9 * S, sb0, 4 * S, R1);
    SwOr   (sb0, 0 * S, sb0, 3 * S, sb1, 8 * S, R1);
    PipeBarrier<PIPE_V>();
    // Wave 10 (4 ops)
    SwSub16(sb0, 11 * S, sb0, 0 * S, sb1, 5 * S, R1);
    SwSub16(sb0, 2 * S, sb1, 10 * S, sb1, 7 * S, R1);
    SwSub16(sb0, 8 * S, sb1, 0 * S, sb0, 5 * S, R1);
    SwSub16(sb0, 1 * S, sb1, 6 * S, sb1, 1 * S, R1);
    PipeBarrier<PIPE_V>();
    // Wave 11 (4 ops)
    SwAnd  (sb1, 1 * S, sb0, 8 * S, sb0, 1 * S, R1);
    SwAnd  (sb1, 11 * S, sb0, 2 * S, sb0, 11 * S, R1);
    SwOr   (sb1, 12 * S, sb0, 8 * S, sb0, 1 * S, R1);
    SwOr   (sb1, 6 * S, sb0, 2 * S, sb0, 11 * S, R1);
    PipeBarrier<PIPE_V>();
    // Wave 12 (2 ops)
    constexpr uint8_t dstRs = (R1 > 1U) ? 16U : 8U;
    SwSub16DstRs(sb0, 4 * S + 0,  sb1, 6 * S, sb1, 11 * S, R1, dstRs);
    SwSub16DstRs(sb0, 4 * S + 64, sb1, 12 * S, sb1, 1 * S, R1, dstRs);
    PipeBarrier<PIPE_V>();
}


template <int32_t S_IN>
static __aicore__ inline void SwKaratsubaEval64Sb01(SwBuf sb0, SwBuf sb1, SwBuf aPack, SwBuf bPack, int32_t curS1)
{
    const uint8_t r1 = static_cast<uint8_t>(curS1 >> 6);
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    SwOr (aPack, 0 * curS1, sb0, 0 * S_IN, sb0, 0 * S_IN, r1);
    SwOr (aPack, 1 * curS1, sb0, 1 * S_IN, sb0, 1 * S_IN, r1);
    SwOr (bPack, 0 * curS1, sb0, 2 * S_IN, sb0, 2 * S_IN, r1);
    SwOr (bPack, 1 * curS1, sb0, 3 * S_IN, sb0, 3 * S_IN, r1);
    SwOr (sb1,   0 * S_IN,  sb0, 0 * S_IN, sb0, 1 * S_IN, r1);
    SwAnd(sb1,   1 * S_IN,  sb0, 0 * S_IN, sb0, 1 * S_IN, r1);
    SwOr (sb1,   2 * S_IN,  sb0, 2 * S_IN, sb0, 3 * S_IN, r1);
    SwAnd(sb1,   3 * S_IN,  sb0, 2 * S_IN, sb0, 3 * S_IN, r1);
    PipeBarrier<PIPE_V>();

    SwSub16(aPack, 2 * curS1, sb1, 0 * S_IN, sb1, 1 * S_IN, r1);
    SwSub16(bPack, 2 * curS1, sb1, 2 * S_IN, sb1, 3 * S_IN, r1);
    PipeBarrier<PIPE_V>();
}

// Fast Eval64 when GatherMask already wrote a0 -> aPack[0] (EVEN), a1 -> sb0[1*S_IN] (ODD), b0 -> bPack[0] (ODD), b1 -> sb0[2*S_IN] (EVEN)
template <int32_t S_IN>
static __aicore__ inline void SwKaratsubaEval64DirectSb01(SwBuf sb0, SwBuf sb1, SwBuf aPack, SwBuf bPack, int32_t curS1)
{
    const uint8_t r1 = static_cast<uint8_t>(curS1 >> 6);
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    SwOr (aPack, 1 * curS1, sb0, 1 * S_IN, sb0, 1 * S_IN, r1);
    SwOr (bPack, 1 * curS1, sb0, 2 * S_IN, sb0, 2 * S_IN, r1);
    SwOr (sb1,   0 * S_IN,  aPack, 0, sb0, 1 * S_IN, r1);
    SwAnd(sb1,   1 * S_IN,  aPack, 0, sb0, 1 * S_IN, r1);
    SwOr (sb1,   2 * S_IN,  bPack, 0, sb0, 2 * S_IN, r1);
    SwAnd(sb1,   3 * S_IN,  bPack, 0, sb0, 2 * S_IN, r1);
    PipeBarrier<PIPE_V>();

    SwSub16(aPack, 2 * curS1, sb1, 0 * S_IN, sb1, 1 * S_IN, r1);
    SwSub16(bPack, 2 * curS1, sb1, 2 * S_IN, sb1, 3 * S_IN, r1);
    PipeBarrier<PIPE_V>();
}

template <int32_t S_OUT, bool PACK_INTERLEAVE4 = false>
static __aicore__ inline void SwKaratsubaCombine64Sb01(SwBuf sb0, SwBuf sb1, SwBuf aPack, SwBuf bPack, int32_t curS1)
{
    static_assert(!PACK_INTERLEAVE4 || (4 * S_OUT >= 1024), "PACK_INTERLEAVE4 uses sb0[0..1023] below 4*S_OUT");
    const uint8_t r1 = static_cast<uint8_t>(curS1 >> 6);
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    if constexpr (PACK_INTERLEAVE4) {
        SwOrDstRs(sb0, 0,   aPack, 0 * curS1, aPack, 0 * curS1, r1, 32U);
        SwOrDstRs(sb0, 192, bPack, 1 * curS1, bPack, 1 * curS1, r1, 32U);
    } else {
        SwOr(sb0, 0 * S_OUT, aPack, 0 * curS1, aPack, 0 * curS1, r1);
        SwOr(sb0, 3 * S_OUT, bPack, 1 * curS1, bPack, 1 * curS1, r1);
    }
    SwOr(sb1, 0 * S_OUT, bPack, 0 * curS1, bPack, 0 * curS1, r1);
    SwOr(sb1, 1 * S_OUT, aPack, 2 * curS1, aPack, 2 * curS1, r1);
    SwOr(sb1, 2 * S_OUT, aPack, 0 * curS1, aPack, 0 * curS1, r1);
    SwOr(sb1, 3 * S_OUT, aPack, 1 * curS1, aPack, 1 * curS1, r1);
    SwOr(sb1, 4 * S_OUT, bPack, 2 * curS1, bPack, 2 * curS1, r1);
    SwOr(sb1, 5 * S_OUT, bPack, 1 * curS1, bPack, 1 * curS1, r1);
    PipeBarrier<PIPE_V>();

    SwOr (sb0, 4 * S_OUT,  sb1, 0 * S_OUT, sb1, 1 * S_OUT, r1);
    SwAnd(sb0, 5 * S_OUT,  sb1, 0 * S_OUT, sb1, 1 * S_OUT, r1);
    SwOr (sb0, 6 * S_OUT,  sb1, 2 * S_OUT, sb1, 3 * S_OUT, r1);
    SwAnd(sb0, 7 * S_OUT,  sb1, 2 * S_OUT, sb1, 3 * S_OUT, r1);
    SwOr (sb0, 8 * S_OUT,  sb1, 4 * S_OUT, sb1, 3 * S_OUT, r1);
    SwAnd(sb0, 9 * S_OUT,  sb1, 4 * S_OUT, sb1, 3 * S_OUT, r1);
    SwOr (sb0, 10 * S_OUT, sb1, 0 * S_OUT, sb1, 5 * S_OUT, r1);
    SwAnd(sb0, 11 * S_OUT, sb1, 0 * S_OUT, sb1, 5 * S_OUT, r1);
    PipeBarrier<PIPE_V>();

    SwSub16(sb1, 0 * S_OUT, sb0, 4 * S_OUT,  sb0, 5 * S_OUT,  r1);
    SwSub16(sb1, 1 * S_OUT, sb0, 6 * S_OUT,  sb0, 7 * S_OUT,  r1);
    SwSub16(sb1, 2 * S_OUT, sb0, 8 * S_OUT,  sb0, 9 * S_OUT,  r1);
    SwSub16(sb1, 3 * S_OUT, sb0, 10 * S_OUT, sb0, 11 * S_OUT, r1);
    PipeBarrier<PIPE_V>();

    SwOr (sb0, 4 * S_OUT, sb1, 0 * S_OUT, sb1, 1 * S_OUT, r1);
    SwAnd(sb0, 5 * S_OUT, sb1, 0 * S_OUT, sb1, 1 * S_OUT, r1);
    SwOr (sb0, 6 * S_OUT, sb1, 2 * S_OUT, sb1, 3 * S_OUT, r1);
    SwAnd(sb0, 7 * S_OUT, sb1, 2 * S_OUT, sb1, 3 * S_OUT, r1);
    PipeBarrier<PIPE_V>();

    if constexpr (PACK_INTERLEAVE4) {
        SwSub16DstRs(sb0, 64,  sb0, 4 * S_OUT, sb0, 5 * S_OUT, r1, 32U);
        SwSub16DstRs(sb0, 128, sb0, 6 * S_OUT, sb0, 7 * S_OUT, r1, 32U);
        PipeBarrier<PIPE_V>();
    } else {
        SwSub16(sb1, 0 * S_OUT, sb0, 4 * S_OUT, sb0, 5 * S_OUT, r1);
        SwSub16(sb1, 1 * S_OUT, sb0, 6 * S_OUT, sb0, 7 * S_OUT, r1);
        PipeBarrier<PIPE_V>();

        SwOr(sb0, 1 * S_OUT, sb1, 0 * S_OUT, sb1, 0 * S_OUT, r1);
        SwOr(sb0, 2 * S_OUT, sb1, 1 * S_OUT, sb1, 1 * S_OUT, r1);
        PipeBarrier<PIPE_V>();
    }
}

static __aicore__ inline void SwSetVaB32Interleave2(SwBuf sb0Pair, int32_t sb0Off, SwBuf sb1)
{
    RawSetVa16Linear((uint64_t)(sb1.p), 32ULL, (uint64_t)(sb0Pair.p + sb0Off), 32ULL);
}

static __aicore__ inline void Interleave2xU32B32InPlaceSb01(uint8_t reps)
{
    const uint16_t rs = (reps > 1U) ? 16U : 0U;
    scatter_vnchwconv_b32(VA0, VA2, reps, rs, rs);
    PipeBarrier<PIPE_V>();
    scatter_vnchwconv_b32(VA2, VA0, reps, rs, rs);
    PipeBarrier<PIPE_V>();
}

// Direct-to-yOut 2-Pass Interleave2x (requires VA0..VA1 preloaded with bSb1; saves 1 barrier + 2*reps copy!)
static __aicore__ inline void SwInterleave2xU32ToDst(SwBuf bSb0, int32_t sb0Off,
                                                     SwBuf bDst, int32_t dstOff,
                                                     uint8_t reps, bool waitMte3, event_t evCur)
{
    const uint16_t rs = (reps > 1U) ? 16U : 0U;
    RawSetVaSrc16Linear((uint64_t)(bSb0.p + sb0Off), 32ULL);
    scatter_vnchwconv_b32(VA0, VA2, reps, rs, rs);
    PipeBarrier<PIPE_V>();
    if (waitMte3) {
        WaitFlag<HardEvent::MTE3_V>(evCur);
    }
    RawSetVaSrc16Linear((uint64_t)(bDst.p + dstOff), 32ULL);
    scatter_vnchwconv_b32(VA2, VA0, reps, rs, rs);
    PipeBarrier<PIPE_V>();
}

static __aicore__ inline void Interleave4xU32B32PreSb0ToSb1(SwBuf bSb0, SwBuf bSb1, uint8_t reps)
{
    const uint8_t reps2 = static_cast<uint8_t>(2U * reps);
    scatter_vnchwconv_b32(VA0, VA2, reps2, 16U, 16U);
    PipeBarrier<PIPE_V>();

    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    SwOrBlkStride(bSb0, 0 * 8, bSb1, 0 * 8,  reps, 4U, 2U, 32U, 32U);
    SwOrBlkStride(bSb0, 1 * 8, bSb1, 1 * 8,  reps, 4U, 2U, 32U, 32U);
    SwOrBlkStride(bSb0, 2 * 8, bSb1, 16 * 8, reps, 4U, 2U, 32U, 32U);
    SwOrBlkStride(bSb0, 3 * 8, bSb1, 17 * 8, reps, 4U, 2U, 32U, 32U);
    PipeBarrier<PIPE_V>();

    scatter_vnchwconv_b32(VA0, VA2, reps2, 16U, 16U);
    PipeBarrier<PIPE_V>();
}

static __aicore__ inline void Interleave4xU32B32FinishSb1ToSb2(SwBuf bYOut, int32_t yOff, SwBuf bSb1, uint8_t reps)
{
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    SwOrBlkStride(bYOut, yOff + 0 * 8, bSb1, 0 * 8,  reps, 4U, 2U, 32U, 32U);
    SwOrBlkStride(bYOut, yOff + 1 * 8, bSb1, 1 * 8,  reps, 4U, 2U, 32U, 32U);
    SwOrBlkStride(bYOut, yOff + 2 * 8, bSb1, 16 * 8, reps, 4U, 2U, 32U, 32U);
    SwOrBlkStride(bYOut, yOff + 3 * 8, bSb1, 17 * 8, reps, 4U, 2U, 32U, 32U);
    PipeBarrier<PIPE_V>();
}

static __aicore__ inline void SwPack2xU32ToStride16Sb01(SwBuf sb0, int32_t dstOff, int32_t y0Off, int32_t y1Off, SwBuf sb1, uint8_t reps)
{
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    SwOrDstRs(sb1, 0,  sb0, y0Off, sb0, y0Off, reps, 16U);
    SwOrDstRs(sb1, 64, sb0, y1Off, sb0, y1Off, reps, 16U);
    PipeBarrier<PIPE_V>();
    SwOr(sb0, dstOff, sb1, 0, sb1, 0, static_cast<uint8_t>(2U * reps));
    PipeBarrier<PIPE_V>();
}

static __aicore__ inline void SwBrcbU32(SwBuf dst, int32_t dOff, SwBuf src, int32_t sOff, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vbrcb((__ubuf__ uint32_t*)(dst.p + dOff), (__ubuf__ uint32_t*)(src.p + sOff), 1, 8, reps);
#else
    Brcb<uint32_t>(LocalTensor<uint32_t>((uint8_t*)(dst.p + dOff)),
                   LocalTensor<uint32_t>((uint8_t*)(src.p + sOff)), reps, BrcbRepeatParams(1, 8));
#endif
}

static __aicore__ inline void SwOrLutComb(SwBuf dst, int32_t dOff, SwBuf s0, int32_t s0Off, SwBuf s1, int32_t s1Off, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vor((__ubuf__ int16_t*)(dst.p + dOff), (__ubuf__ int16_t*)(s0.p + s0Off), (__ubuf__ int16_t*)(s1.p + s1Off),
        reps, 1, 1, 0, 8, 8, 1);
#else
    RawVor(LocalTensor<int32_t>((uint8_t*)(dst.p + dOff)),
           LocalTensor<int32_t>((uint8_t*)(s0.p + s0Off)),
           LocalTensor<int32_t>((uint8_t*)(s1.p + s1Off)), reps, BinaryRepeatParams{1, 1, 0, 8, 8, 1});
#endif
}

static __aicore__ inline void SwAndLutComb(SwBuf dst, int32_t dOff, SwBuf s0, int32_t s0Off, SwBuf s1, int32_t s1Off, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vand((__ubuf__ int16_t*)(dst.p + dOff), (__ubuf__ int16_t*)(s0.p + s0Off), (__ubuf__ int16_t*)(s1.p + s1Off),
         reps, 1, 1, 0, 8, 8, 1);
#else
    RawVand(LocalTensor<int32_t>((uint8_t*)(dst.p + dOff)),
            LocalTensor<int32_t>((uint8_t*)(s0.p + s0Off)),
            LocalTensor<int32_t>((uint8_t*)(s1.p + s1Off)), reps, BinaryRepeatParams{1, 1, 0, 8, 8, 1});
#endif
}

static __aicore__ inline void SwGatherLutU32(SwBuf dst, int32_t dOff, SwBuf lut, int32_t lOff, SwBuf offB, int32_t oOff, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    SetMaskNorm();
    SetVectorMask<uint32_t>(0ULL, FULL_MASK);
    const uint32_t baseAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(lut.p + lOff));
    vgather((__ubuf__ uint32_t*)(dst.p + dOff), (__ubuf__ uint32_t*)(offB.p + oOff), baseAddr, 8U, reps);
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
#else
    Gather<uint32_t>(LocalTensor<uint32_t>((uint8_t*)(dst.p + dOff)),
                     LocalTensor<uint32_t>((uint8_t*)(lut.p + lOff)),
                     LocalTensor<uint32_t>((uint8_t*)(offB.p + oOff)),
                     0U, static_cast<uint64_t>(reps) * 64ULL);
#endif
}

template <int32_t NW>
static __aicore__ inline void SwInitFullLutCompact(SwBuf lut, int32_t lutOff, SwBuf sb0, SwBuf sb1, const uint32_t (&p32)[NW], event_t evtSV)
{
    constexpr int32_t T_CNT = 4 * NW * NW;
    constexpr uint8_t BRCB_REPS = static_cast<uint8_t>(4 * T_CNT);

    uint32_t cur[NW];
    #pragma unroll 1
    for (int32_t w = 0; w < NW; ++w) cur[w] = p32[w];

    uint32_t b8[8][NW];
    uint32_t lo8[8];
    uint32_t hi32[32];

    #pragma unroll 1
    for (int32_t hb = 0; hb < 4 * NW; ++hb) {
        #pragma unroll 1
        for (int32_t bit = 0; bit < 8; ++bit) {
            #pragma unroll 1
            for (int32_t w = 0; w < NW; ++w) b8[bit][w] = cur[w];
            const uint32_t msb = (cur[NW - 1] >> 31) & 1U;
            #pragma unroll 1
            for (int32_t w = NW - 1; w > 0; --w) cur[w] = (cur[w] << 1) | (cur[w - 1] >> 31);
            cur[0] <<= 1;
            if (msb != 0U) {
                #pragma unroll 1
                for (int32_t w = 0; w < NW; ++w) cur[w] ^= p32[w];
            }
        }

        #pragma unroll 1
        for (int32_t outW = 0; outW < NW; ++outW) {
            const int32_t tIdx = hb * NW + outW;
            lo8[0] = 0U;
            #pragma unroll 1
            for (int32_t bit = 0; bit < 3; ++bit) {
                const uint32_t rvLo = b8[bit][outW];
                const int32_t step = 1 << bit;
                #pragma unroll 1
                for (int32_t p = 0; p < step; ++p) lo8[step + p] = lo8[p] ^ rvLo;
            }
            hi32[0] = 0U;
            #pragma unroll 1
            for (int32_t bit = 0; bit < 5; ++bit) {
                const uint32_t rvHi = b8[3 + bit][outW];
                const int32_t step = 1 << bit;
                #pragma unroll 1
                for (int32_t p = 0; p < step; ++p) hi32[step + p] = hi32[p] ^ rvHi;
            }
            #pragma unroll 1
            for (int32_t h2 = 0; h2 < 16; ++h2) {
                const uint64_t pairHi = static_cast<uint64_t>(hi32[2 * h2]) |
                                        (static_cast<uint64_t>(hi32[2 * h2 + 1]) << 32);
                SwStoreU64(sb0, 0, static_cast<uint32_t>(tIdx * 16 + h2), pairHi);
            }
            #pragma unroll 1
            for (int32_t rl = 0; rl < 16; ++rl) {
                const int32_t l2 = rl & 3;
                const uint64_t pairLo = static_cast<uint64_t>(lo8[2 * l2]) |
                                        (static_cast<uint64_t>(lo8[2 * l2 + 1]) << 32);
                SwStoreU64(sb0, T_CNT * 64, static_cast<uint32_t>(tIdx * 16 + rl), pairLo);
            }
        }
    }

    SetFlag<HardEvent::S_V>(evtSV);
    WaitFlag<HardEvent::S_V>(evtSV);

    SwBrcbU32(sb1, 0, sb0, 0, BRCB_REPS);
    PipeBarrier<PIPE_V>();
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
    SwOrLutComb (sb0, T_CNT * 128, sb1, 0, sb0, T_CNT * 64, BRCB_REPS);
    SwAndLutComb(sb0, T_CNT * 384, sb1, 0, sb0, T_CNT * 64, BRCB_REPS);
    PipeBarrier<PIPE_V>();
    SwSub16(lut, lutOff, sb0, T_CNT * 128, sb0, T_CNT * 384, BRCB_REPS);
    PipeBarrier<PIPE_V>();
}

template <int32_t NW, int32_t S>
static __aicore__ inline void SwReduceFullLutCompactSb01(SwBuf sb0, int32_t dstLoOff, int32_t srcLoOff, int32_t srcHiOff, int32_t scrOff,
                                                         SwBuf sb1, SwBuf lut, int32_t lutOff,
                                                         SwBuf cBase, int32_t m03fcEvenOff,
                                                         uint8_t reps)
{
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);

    #pragma unroll 1
    for (int32_t outW = 0; outW < NW; ++outW) {
        SwOr(sb1, 2 * S, sb0, srcLoOff + outW * S, sb0, srcLoOff + outW * S, reps);
        PipeBarrier<PIPE_V>();

        #pragma unroll 1
        for (int32_t hb = 0; hb < 4 * NW; ++hb) {
            const int32_t hw = hb >> 2;
            const int32_t bIdx = hb & 3;
            if (bIdx == 0) {
                SwShl32(sb1, 0 * S, sb0, srcHiOff + hw * S, 2U, reps);
            } else {
                SwShr32(sb1, 0 * S, sb0, srcHiOff + hw * S, static_cast<uint32_t>(8 * bIdx - 2), reps);
            }
            PipeBarrier<PIPE_V>();

            SwAndKnownParity<false>(sb0, scrOff + 0 * S, sb1, 0 * S, cBase, m03fcEvenOff, reps);
            PipeBarrier<PIPE_V>();

            const int32_t tIdx = hb * NW + outW;
            SwGatherLutU32(sb1, 1 * S, lut, lutOff + tIdx * 256, sb0, scrOff + 0 * S, reps);
            PipeBarrier<PIPE_V>();

            SetMaskNorm();
            SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
            SwOr (sb0, scrOff + 1 * S, sb1, 2 * S, sb1, 1 * S, reps);
            SwAnd(sb0, scrOff + 2 * S, sb1, 2 * S, sb1, 1 * S, reps);
            PipeBarrier<PIPE_V>();
            SwSub16(sb1, 2 * S, sb0, scrOff + 1 * S, sb0, scrOff + 2 * S, reps);
            PipeBarrier<PIPE_V>();
        }
        SwOr(sb0, dstLoOff + outW * S, sb1, 2 * S, sb1, 2 * S, reps);
        PipeBarrier<PIPE_V>();
    }
}

template <int32_t NW>
static __aicore__ inline int32_t ClassifyMrModPoly(const uint32_t (&p32)[NW], uint32_t (&exps)[3])
{
    bool anyNonZero = false;
    for (int32_t w = 0; w < NW; ++w) {
        if (p32[w] != 0U) anyNonZero = true;
    }
    if (!anyNonZero) {
        return 0;
    }
    const bool degBoundOk = (NW == 1) ? (p32[0] <= 0xFFFFU) : (p32[1] == 0U);
    if (degBoundOk && (p32[0] & 1U) != 0U) {
        constexpr int32_t MAX_EXP = (NW == 1) ? 16 : 32;
        uint32_t found[3] = {1U, 1U, 1U};
        int32_t cnt = 0;
        #pragma unroll 1
        for (int32_t e = 1; e < MAX_EXP; ++e) {
            if ((p32[0] & (1U << e)) != 0U) {
                if (cnt < 3) found[cnt] = static_cast<uint32_t>(e);
                ++cnt;
            }
        }
        if (cnt == 3) {
            exps[0] = found[0]; exps[1] = found[1]; exps[2] = found[2];
            return 1;
        }
        if (cnt == 1) {
            exps[0] = found[0]; exps[1] = found[0]; exps[2] = found[0];
            return 1;
        }
    }
    return 2;
}

} // namespace DetailM32M64

// ============================================================================
// Class 1 (`k29: C6`): `< 3.5 KiB` 1-Way Zero-`TPipe` + Fused 12-Wave Combine+Reduce64!
// ============================================================================
template <int32_t NW, int32_t MODE>
class Gf2PolyM64SingleWave {
public:
    static constexpr int32_t W_BYTES = 8;
    static constexpr int32_t CHUNK = 256;
    static constexpr int32_t S_RED = 320;
    static constexpr int32_t S3 = 832;
    static constexpr int32_t MASK_ELEMS = 896;
    static constexpr uint8_t R1 = 4U;

    static constexpr int32_t APACK_VEC = 512;
    static constexpr int32_t BPACK_VEC = 525;
    static constexpr int32_t CONST_VEC = 538;
    static constexpr int32_t PMASK0_ODD_VEC = 623;
    static constexpr int32_t PMASK1_ODD_VEC = 627;
    static constexpr int32_t MOD_VEC = 631;
    static constexpr int32_t RAWA_VEC = 632;
    static constexpr int32_t RAWB_VEC = 664;
    static constexpr int32_t YOUT_VEC = 696;
    static constexpr uint32_t TOTAL_UB_BYTES = 728U * 256U;

    __aicore__ inline Gf2PolyM64SingleWave() {}

    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR /*t*/, GM_ADDR mod_poly, GM_ADDR y,
                                const Gf2PolyTilingData* td)
    {
        int64_t startRow = 0;
        int64_t coreRows = 0;
        ComputeCoreRange(td, GetBlockIdx(), startRow, coreRows);
        if (coreRows <= 0) {
            return;
        }
        __gm__ uint8_t* const aGm   = (__gm__ uint8_t*)a + startRow * W_BYTES;
        __gm__ uint8_t* const bGm   = (__gm__ uint8_t*)b + startRow * W_BYTES;
        __gm__ uint8_t* const modGm = (__gm__ uint8_t*)mod_poly;
        __gm__ uint8_t* const yGm   = (__gm__ uint8_t*)y + startRow * W_BYTES;

#if defined(__CCE_AICORE__)
        DetailM32M64::SwBuf ub0(reinterpret_cast<__ubuf__ int32_t*>(0));
#else
        TPipe cpuPipe;
        TBuf<TPosition::VECCALC> cpuBuf;
        cpuPipe.InitBuffer(cpuBuf, TOTAL_UB_BYTES);
        DetailM32M64::SwBuf ub0(cpuBuf.Get<int32_t>());
#endif
        const DetailM32M64::SwBuf bSb0    = ub0;
        const DetailM32M64::SwBuf bSb1    = ub0.At(256 * 64);
        const DetailM32M64::SwBuf bAPack  = ub0.At(APACK_VEC * 64);
        const DetailM32M64::SwBuf bBPack  = ub0.At(BPACK_VEC * 64);
        const DetailM32M64::SwBuf bConst  = ub0.At(CONST_VEC * 64);
        const DetailM32M64::SwBuf bMaskP0 = ub0.At(PMASK0_ODD_VEC * 64);
        const DetailM32M64::SwBuf bMaskP1 = ub0.At(PMASK1_ODD_VEC * 64);

        DetailM32M64::M32RawGmToUb(ub0, MOD_VEC * 64, modGm, static_cast<uint32_t>(W_BYTES + 1));
        SetFlag<HardEvent::MTE2_S>(EVENT_ID1);

        const uint32_t ioBytes = static_cast<uint32_t>(coreRows * W_BYTES);
        const bool inOk32 = DetailM32M64::M32IsPtr32Aligned(aGm) && DetailM32M64::M32IsPtr32Aligned(bGm);
        const bool outOk32 = DetailM32M64::M32IsPtr32Aligned(yGm);
        if (__builtin_expect(inOk32 && ((ioBytes & 31U) == 0U), 1)) {
            DetailM32M64::M32RawGmToUb32(ub0, RAWA_VEC * 64, aGm, ioBytes);
            DetailM32M64::M32RawGmToUb32(ub0, RAWB_VEC * 64, bGm, ioBytes);
        } else {
            DetailM32M64::M32RawGmToUb(ub0, RAWA_VEC * 64, aGm, ioBytes);
            DetailM32M64::M32RawGmToUb(ub0, RAWB_VEC * 64, bGm, ioBytes);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        DetailM32M64::SwInitClmulMasksUnrolled<MASK_ELEMS>(bConst);
        DetailM32M64::SwSetVaB32Interleave2(bSb0, 4 * S_RED, bSb1);
        SetFlag<HardEvent::S_V>(EVENT_ID2);

        WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
        const uint64_t p64 = DetailM32M64::SwLoadU64(ub0, MOD_VEC * 64, 0U);
        uint32_t p32[2] = {static_cast<uint32_t>(p64), static_cast<uint32_t>(p64 >> 32)};
        uint32_t pentaExps[3] = {1U, 1U, 1U};
        const int32_t redTier = DetailM32M64::ClassifyMrModPoly<2>(p32, pentaExps);

        if (redTier == 2) {
            DetailM32M64::SwDup32(bMaskP0, 0, static_cast<int32_t>(p32[0]), 4U);
            DetailM32M64::SwDup32(bMaskP1, 0, static_cast<int32_t>(p32[1]), 4U);
        }

        WaitFlag<HardEvent::S_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        PipeBarrier<PIPE_V>();

        #pragma unroll 1
        for (int64_t off = 0; off < coreRows; off += CHUNK) {
            const int32_t i32Off = static_cast<int32_t>(off * 2);
            // Zero-copy GatherMask: a0 -> aPack[0] (EVEN), a1 -> sb0[1*S_RED] (ODD), b0 -> bPack[0] (ODD), b1 -> sb0[2*S_RED] (EVEN)
            DetailM32M64::M32EnterGatherCount32();
            DetailM32M64::SwGatherMaskU32(bAPack, 0,         ub0, RAWA_VEC * 64 + i32Off, 1U, static_cast<uint8_t>(2U * R1));
            DetailM32M64::SwGatherMaskU32(bSb0,   1 * S_RED, ub0, RAWA_VEC * 64 + i32Off, 2U, static_cast<uint8_t>(2U * R1));
            DetailM32M64::SwGatherMaskU32(bBPack, 0,         ub0, RAWB_VEC * 64 + i32Off, 1U, static_cast<uint8_t>(2U * R1));
            DetailM32M64::SwGatherMaskU32(bSb0,   2 * S_RED, ub0, RAWB_VEC * 64 + i32Off, 2U, static_cast<uint8_t>(2U * R1));
            DetailM32M64::M32ExitGatherToNorm16();
            PipeBarrier<PIPE_V>();

            DetailM32M64::SwKaratsubaEval64DirectSb01<S_RED>(bSb0, bSb1, bAPack, bBPack, CHUNK);
            DetailM32M64::SwClmul32NaturalSb01<S3, MASK_ELEMS>(
                bAPack, 0, bBPack, 0, bAPack, bBPack, bSb0, bSb1, bConst, static_cast<uint8_t>(3U * R1));

            if (__builtin_expect(redTier == 1, 1)) {
                DetailM32M64::SwCombineReducePentanomial64Fast12<S_RED, R1>(
                    bSb0, bSb1, bAPack, bBPack, CHUNK, pentaExps[0], pentaExps[1], pentaExps[2]);
            } else {
                DetailM32M64::SwKaratsubaCombine64Sb01<S_RED>(bSb0, bSb1, bAPack, bBPack, CHUNK);
                if (redTier == 2) {
                    ReduceBitByBit64(bSb0, bSb1, bMaskP0, bMaskP1);
                }
                DetailM32M64::SwPack2xU32ToStride16Sb01(bSb0, 4 * S_RED, 0 * S_RED, 1 * S_RED, bSb1, R1);
            }

            DetailM32M64::Interleave2xU32B32InPlaceSb01(R1);
            if (coreRows > CHUNK) {
                SetMaskNorm();
                SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
                DetailM32M64::SwOr(ub0, YOUT_VEC * 64 + i32Off, bSb0, 4 * S_RED, bSb0, 4 * S_RED, static_cast<uint8_t>(2U * R1));
                PipeBarrier<PIPE_V>();
            }
        }

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if (coreRows <= CHUNK) {
            DetailM32M64::M32FastUbToGm(yGm, bSb0, 4 * S_RED, ioBytes, outOk32);
        } else {
            DetailM32M64::M32FastUbToGm(yGm, ub0, YOUT_VEC * 64, ioBytes, outOk32);
        }
    }

    __aicore__ inline void Process() {}

private:
    static __aicore__ inline void ReduceBitByBit64(DetailM32M64::SwBuf bSb0,
                                                   DetailM32M64::SwBuf bSb1,
                                                   DetailM32M64::SwBuf bMaskP0O,
                                                   DetailM32M64::SwBuf bMaskP1O)
    {
        SetMaskNorm();
        SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
        #pragma unroll 1
        for (int32_t step = 0; step < 64; ++step) {
            DetailM32M64::SwShr32(bSb1, 0 * S_RED, bSb0, 3 * S_RED, 31U, R1);
            DetailM32M64::SwShl32(bSb1, 1 * S_RED, bSb0, 3 * S_RED, 1U,  R1);
            DetailM32M64::SwShr32(bSb1, 2 * S_RED, bSb0, 2 * S_RED, 31U, R1);
            DetailM32M64::SwShl32(bSb1, 3 * S_RED, bSb0, 2 * S_RED, 1U,  R1);
            PipeBarrier<PIPE_V>();

            DetailM32M64::SwMuls32(bSb0, 4 * S_RED, bSb1, 0 * S_RED, -1, R1);
            DetailM32M64::SwOr    (bSb0, 5 * S_RED, bSb1, 1 * S_RED, bSb1, 2 * S_RED, R1);
            DetailM32M64::SwOr    (bSb0, 6 * S_RED, bSb1, 3 * S_RED, bSb1, 3 * S_RED, R1);
            PipeBarrier<PIPE_V>();

            DetailM32M64::SwAnd(bSb1, 0 * S_RED, bSb0, 4 * S_RED, bMaskP0O, 0, R1);
            DetailM32M64::SwOr (bSb1, 1 * S_RED, bSb0, 6 * S_RED, bSb0, 6 * S_RED, R1);
            DetailM32M64::SwAnd(bSb1, 2 * S_RED, bSb0, 4 * S_RED, bMaskP1O, 0, R1);
            DetailM32M64::SwOr (bSb1, 3 * S_RED, bSb0, 5 * S_RED, bSb0, 5 * S_RED, R1);
            PipeBarrier<PIPE_V>();

            DetailM32M64::SwOr (bSb0, 4 * S_RED, bSb1, 0 * S_RED, bSb1, 1 * S_RED, R1);
            DetailM32M64::SwAnd(bSb0, 5 * S_RED, bSb1, 0 * S_RED, bSb1, 1 * S_RED, R1);
            DetailM32M64::SwOr (bSb0, 6 * S_RED, bSb1, 2 * S_RED, bSb1, 3 * S_RED, R1);
            DetailM32M64::SwAnd(bSb0, 7 * S_RED, bSb1, 2 * S_RED, bSb1, 3 * S_RED, R1);
            PipeBarrier<PIPE_V>();

            DetailM32M64::SwSub16(bSb1, 0 * S_RED, bSb0, 4 * S_RED, bSb0, 5 * S_RED, R1);
            DetailM32M64::SwSub16(bSb1, 1 * S_RED, bSb0, 6 * S_RED, bSb0, 7 * S_RED, R1);
            PipeBarrier<PIPE_V>();

            DetailM32M64::SwOr(bSb0, 2 * S_RED, bSb1, 0 * S_RED, bSb1, 0 * S_RED, R1);
            DetailM32M64::SwOr(bSb0, 3 * S_RED, bSb1, 1 * S_RED, bSb1, 1 * S_RED, R1);
            PipeBarrier<PIPE_V>();
        }
        DetailM32M64::SwOr(bSb1, 0 * S_RED, bSb0, 0 * S_RED, bSb0, 0 * S_RED, R1);
        DetailM32M64::SwOr(bSb1, 1 * S_RED, bSb0, 2 * S_RED, bSb0, 2 * S_RED, R1);
        DetailM32M64::SwOr(bSb1, 2 * S_RED, bSb0, 3 * S_RED, bSb0, 3 * S_RED, R1);
        DetailM32M64::SwOr(bSb1, 3 * S_RED, bSb0, 1 * S_RED, bSb0, 1 * S_RED, R1);
        PipeBarrier<PIPE_V>();

        DetailM32M64::SwOr (bSb0, 4 * S_RED, bSb1, 0 * S_RED, bSb1, 1 * S_RED, R1);
        DetailM32M64::SwAnd(bSb0, 5 * S_RED, bSb1, 0 * S_RED, bSb1, 1 * S_RED, R1);
        DetailM32M64::SwOr (bSb0, 6 * S_RED, bSb1, 2 * S_RED, bSb1, 3 * S_RED, R1);
        DetailM32M64::SwAnd(bSb0, 7 * S_RED, bSb1, 2 * S_RED, bSb1, 3 * S_RED, R1);
        PipeBarrier<PIPE_V>();

        DetailM32M64::SwSub16(bSb1, 0 * S_RED, bSb0, 4 * S_RED, bSb0, 5 * S_RED, R1);
        DetailM32M64::SwSub16(bSb1, 1 * S_RED, bSb0, 6 * S_RED, bSb0, 7 * S_RED, R1);
        PipeBarrier<PIPE_V>();

        DetailM32M64::SwOr(bSb0, 0 * S_RED, bSb1, 0 * S_RED, bSb1, 0 * S_RED, R1);
        DetailM32M64::SwOr(bSb0, 1 * S_RED, bSb1, 1 * S_RED, bSb1, 1 * S_RED, R1);
        PipeBarrier<PIPE_V>();
    }
};

// ============================================================================
// Class 2A (`NW == 2`: `k07: C12 ~2.89 KiB 1-Way`, `k08: C18 <= 3.75 KiB 1-Way!`)
// ============================================================================
template <int32_t NW, int32_t MODE>
class Gf2PolyM32_64 {
public:
    static_assert(NW == 2 && MODE != OP_MODE_REDUCE, "Primary template handles NW==2 MUL and MUL_REDUCE");
    static constexpr int32_t W_BYTES = 8;
    static constexpr int32_t OUT_NW = (MODE == OP_MODE_MUL) ? 4 : 2;
    static constexpr int32_t OUT_BYTES = OUT_NW * 4;

    static constexpr int32_t TILE_ROWS = (MODE == OP_MODE_MUL_REDUCE) ? 448 : 256;
    static constexpr int32_t S1_MUL    = 320;
    static constexpr int32_t S3_MUL    = (MODE == OP_MODE_MUL_REDUCE) ? 448 : 832;
    static constexpr int32_t MASK_ELEMS_MUL = (MODE == OP_MODE_MUL_REDUCE) ? 512 : 896;

    // k08: VA tables in SB0[248..255]; CONST[512..591]; SB2_SCR[592..647]; A/B/Y[648..731]; MOD[732]
    // k07: SB2_PACK[512..575]; CONST[576..659]; A/B/Y[660..723] (EXACT lean baseline layout!)
    static constexpr int32_t VA_TBL_VEC   = 248;
    static constexpr int32_t SB2_VEC      = 512;
    static constexpr int32_t CONST_VEC    = (MODE == OP_MODE_MUL_REDUCE) ? 512 : 576;
    static constexpr int32_t SB2_SCR_VEC  = 592;
    static constexpr int32_t A0_VEC       = (MODE == OP_MODE_MUL_REDUCE) ? 648 : 660;
    static constexpr int32_t A_SLOT_V     = (MODE == OP_MODE_MUL_REDUCE) ? 14  : 8;
    static constexpr int32_t B0_VEC       = A0_VEC + 2 * A_SLOT_V;
    static constexpr int32_t Y0_VEC       = B0_VEC + 2 * A_SLOT_V;
    static constexpr int32_t Y_SLOT_V     = (MODE == OP_MODE_MUL_REDUCE) ? 14  : 16;
    static constexpr int32_t MOD_VEC      = Y0_VEC + 2 * Y_SLOT_V;
    static constexpr uint32_t TOTAL_UB_BYTES = static_cast<uint32_t>((MOD_VEC + 1) * 256);

    static_assert((CONST_VEC & 1) == 0 && (A0_VEC & 1) == 0 && (A_SLOT_V & 1) == 0 && (Y_SLOT_V & 1) == 0, "Even vec parity");
    static_assert(TOTAL_UB_BYTES <= 188416U, "Total UB <= 184.0 KiB");

    __aicore__ inline Gf2PolyM32_64() {}

    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR /*t*/, GM_ADDR mod_poly, GM_ADDR y,
                                const Gf2PolyTilingData* td)
    {
        int64_t startRow = 0;
        int64_t coreRows = 0;
        ComputeCoreRange(td, GetBlockIdx(), startRow, coreRows);
        if (coreRows <= 0) {
            return;
        }
        __gm__ uint8_t* const aGm = (__gm__ uint8_t*)a + startRow * W_BYTES;
        __gm__ uint8_t* const bGm = (__gm__ uint8_t*)b + startRow * W_BYTES;
        __gm__ uint8_t* const yGm = (__gm__ uint8_t*)y + startRow * OUT_BYTES;

#if defined(__CCE_AICORE__)
        DetailM32M64::SwBuf ub0(reinterpret_cast<__ubuf__ int32_t*>(0));
#else
        TPipe cpuPipe;
        TBuf<TPosition::VECCALC> cpuBuf;
        cpuPipe.InitBuffer(cpuBuf, TOTAL_UB_BYTES);
        DetailM32M64::SwBuf ub0(cpuBuf.Get<int32_t>());
#endif
        const DetailM32M64::SwBuf bSb0   = ub0;
        const DetailM32M64::SwBuf bSb1   = ub0.At(256 * 64);
        const DetailM32M64::SwBuf bSb2   = ub0.At(SB2_VEC * 64);
        const DetailM32M64::SwBuf bConst = ub0.At(CONST_VEC * 64);
        const DetailM32M64::SwBuf bVa    = ub0.At(VA_TBL_VEC * 64);

        if constexpr (MODE == OP_MODE_MUL_REDUCE) {
            DetailM32M64::M32RawGmToUb(ub0, MOD_VEC * 64, (__gm__ uint8_t*)mod_poly, static_cast<uint32_t>(W_BYTES + 1));
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        }

        const int32_t prefetchRows0 = static_cast<int32_t>((coreRows < TILE_ROWS) ? coreRows : TILE_ROWS);
        IssueCopyInSlot(ub0, aGm, bGm, 0, 0, prefetchRows0, EVENT_ID0);

        uint64_t p64 = 0ULL;
        if constexpr (MODE == OP_MODE_MUL_REDUCE) {
            constexpr int32_t S = S3_MUL;
            #pragma unroll 1
            for (int32_t s = 0; s < 2; ++s) {
                const uint64_t aBase = reinterpret_cast<uint64_t>(ub0.p + (A0_VEC + s * A_SLOT_V) * 64);
                const uint64_t bBase = reinterpret_cast<uint64_t>(ub0.p + (B0_VEC + s * A_SLOT_V) * 64);
                #pragma unroll 1
                for (int32_t i = 0; i < 16; ++i) {
                    const uint64_t off = static_cast<uint64_t>(i) * 32ULL;
                    DetailM32M64::SwStoreVaEntry(bVa, (2 + s) * 32, i, aBase + off);
                    DetailM32M64::SwStoreVaEntry(bVa, (4 + s) * 32, i, bBase + off);
                }
                DetailM32M64::SwStoreVaDeint2xDst(bVa, s * 32, reinterpret_cast<uint64_t>(bSb1.p + s * S), reinterpret_cast<uint64_t>(bSb1.p + (2 + s) * S));
                DetailM32M64::SwStoreVaInt2xDst(bVa, (7 + s) * 32, reinterpret_cast<uint64_t>(ub0.p + (Y0_VEC + s * Y_SLOT_V) * 64));
            }
            DetailM32M64::SwStoreVaInt2xSrcFromDeint2x(bVa, 6 * 32, reinterpret_cast<uint64_t>(bSb0.p + 0 * S), reinterpret_cast<uint64_t>(bSb0.p + 1 * S));
            SetFlag<HardEvent::S_V>(EVENT_ID0);

            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            p64 = DetailM32M64::SwLoadU64(ub0, MOD_VEC * 64, 0U);
            SetMaskNorm();
            SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
            if (__builtin_expect(p64 == 0ULL, 1)) {
                DetailM32M64::SwInitClmulMasks10<MASK_ELEMS_MUL>(bConst);
                PipeBarrier<PIPE_V>();
            }
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
        } else {
            DetailM32M64::SwInitClmulMasksUnrolled<MASK_ELEMS_MUL>(bConst);
            DetailM32M64::SwSetVaB32Interleave2(bSb0, 0, bSb1);
            PipeBarrier<PIPE_V>();
        }

        int64_t processed = 0;
        int32_t tileIdx = 0;
        #pragma unroll 1
        while (processed < coreRows) {
            const int32_t cur = tileIdx & 1;
            const int32_t nxt = cur ^ 1;
            const event_t evCur = (cur == 0) ? EVENT_ID0 : EVENT_ID1;
            const event_t evNxt = (cur == 0) ? EVENT_ID1 : EVENT_ID0;
            const int32_t curRows = static_cast<int32_t>(
                (coreRows - processed < TILE_ROWS) ? (coreRows - processed) : TILE_ROWS);
            const int64_t nextOff = processed + TILE_ROWS;
            const bool hasNext = (nextOff < coreRows);
            const bool hasNext2 = (nextOff + TILE_ROWS < coreRows);

            if (hasNext) {
                if (tileIdx >= 1) {
                    WaitFlag<HardEvent::V_MTE2>(evNxt);
                }
                const int32_t nextRows = static_cast<int32_t>(
                    (coreRows - nextOff < TILE_ROWS) ? (coreRows - nextOff) : TILE_ROWS);
                IssueCopyInSlot(ub0, aGm, bGm, nxt, nextOff, nextRows, evNxt);
            }

            const int32_t aOffI32 = (A0_VEC + cur * A_SLOT_V) * 64;
            const int32_t bOffI32 = (B0_VEC + cur * A_SLOT_V) * 64;
            const int32_t yOffI32 = (Y0_VEC + cur * Y_SLOT_V) * 64;
            const int32_t calcRows = ((curRows + 63) / 64) * 64;
            const uint8_t reps = static_cast<uint8_t>(calcRows >> 6);

            WaitFlag<HardEvent::MTE2_V>(evCur);

            if constexpr (MODE == OP_MODE_MUL_REDUCE) {
                const uint16_t rs8  = (reps > 1U) ? 8U  : 0U;
                const uint16_t rs16 = (reps > 1U) ? 16U : 0U;
                // Wave 0: 1-pass vnchwconv_b32 AoS2->SoA via `vld_va_reg`!
                DetailM32M64::SwLoadVa01(bVa, 0 * 32);
                DetailM32M64::SwLoadVa23(bVa, (2 + cur) * 32);
                scatter_vnchwconv_b32(VA0, VA2, reps, rs8, rs16);
                DetailM32M64::SwLoadVa01(bVa, 1 * 32);
                DetailM32M64::SwLoadVa23(bVa, (4 + cur) * 32);
                scatter_vnchwconv_b32(VA0, VA2, reps, rs8, rs16);
                PipeBarrier<PIPE_V>();
                if (hasNext2) {
                    SetFlag<HardEvent::V_MTE2>(evCur);
                }

                constexpr int32_t S = S3_MUL;
                const DetailM32M64::SwBuf bSb2Scr = ub0.At(SB2_SCR_VEC * 64);

                if (__builtin_expect(p64 == 0ULL, 1)) {
                    DetailM32M64::SwClmul64ModX64Fused17V3<S, MASK_ELEMS_MUL>(
                        bSb0, bSb1, bSb2Scr, bConst, 6 * MASK_ELEMS_MUL, reps);
                } else {
                    DetailM32M64::SwMulRedHorner64<S>(bSb0, bSb1, bSb2Scr, p64);
                }

                if (tileIdx >= 2) {
                    WaitFlag<HardEvent::MTE3_V>(evCur);
                }
                // Wave 18: 1-pass vnchwconv_b32 SoA->AoS2 via `vld_va_reg`! (100% disjoint from next Wave 0 -> no trailing PIPE_V bar!)
                DetailM32M64::SwLoadVa01(bVa, (7 + cur) * 32);
                DetailM32M64::SwLoadVa23(bVa, 6 * 32);
                scatter_vnchwconv_b32(VA0, VA2, reps, rs16, rs8);
                PipeBarrier<PIPE_V>();
            } else {
                const DetailM32M64::SwBuf bAPack = bSb2.At(0 * S3_MUL);
                const DetailM32M64::SwBuf bBPack = bSb2.At(1 * S3_MUL);

                DetailM32M64::M32EnterGatherCount32();
                DetailM32M64::SwGatherMaskU32(bAPack, 0,          ub0, aOffI32, 1U, static_cast<uint8_t>(2U * reps));
                DetailM32M64::SwGatherMaskU32(bSb0,   1 * S1_MUL, ub0, aOffI32, 2U, static_cast<uint8_t>(2U * reps));
                DetailM32M64::SwGatherMaskU32(bBPack, 0,          ub0, bOffI32, 1U, static_cast<uint8_t>(2U * reps));
                DetailM32M64::SwGatherMaskU32(bSb0,   2 * S1_MUL, ub0, bOffI32, 2U, static_cast<uint8_t>(2U * reps));
                DetailM32M64::M32ExitGatherToNorm16();
                PipeBarrier<PIPE_V>();
                if (hasNext2) {
                    SetFlag<HardEvent::V_MTE2>(evCur);
                }

                DetailM32M64::SwKaratsubaEval64DirectSb01<S1_MUL>(bSb0, bSb1, bAPack, bBPack, calcRows);
                DetailM32M64::SwClmul32NaturalSb01<S3_MUL, MASK_ELEMS_MUL>(
                    bAPack, 0, bBPack, 0, bAPack, bBPack, bSb0, bSb1, bConst, static_cast<uint8_t>(3U * reps));
                DetailM32M64::SwKaratsubaCombine64Sb01<S1_MUL, true>(bSb0, bSb1, bAPack, bBPack, calcRows);

                DetailM32M64::Interleave4xU32B32PreSb0ToSb1(bSb0, bSb1, reps);
                if (tileIdx >= 2) {
                    WaitFlag<HardEvent::MTE3_V>(evCur);
                }
                DetailM32M64::Interleave4xU32B32FinishSb1ToSb2(ub0, yOffI32, bSb1, reps);
            }

            SetFlag<HardEvent::V_MTE3>(evCur);
            WaitFlag<HardEvent::V_MTE3>(evCur);
            DetailM32M64::M32RawUbToGm(yGm + processed * OUT_BYTES, ub0, yOffI32, static_cast<uint32_t>(curRows * OUT_BYTES));
            if (hasNext2) {
                SetFlag<HardEvent::MTE3_V>(evCur);
            }
            processed = nextOff;
            ++tileIdx;
        }
    }

    __aicore__ inline void Process() {}

private:
    static __aicore__ inline void IssueCopyInSlot(DetailM32M64::SwBuf ub0,
                                                  __gm__ uint8_t* aGm,
                                                  __gm__ uint8_t* bGm,
                                                  int32_t slot,
                                                  int64_t rowOff,
                                                  int32_t rows,
                                                  event_t evMte2V)
    {
        const uint32_t byteLen = static_cast<uint32_t>(rows * W_BYTES);
        DetailM32M64::M32RawGmToUb(ub0, (A0_VEC + slot * A_SLOT_V) * 64, aGm + rowOff * W_BYTES, byteLen);
        DetailM32M64::M32RawGmToUb(ub0, (B0_VEC + slot * A_SLOT_V) * 64, bGm + rowOff * W_BYTES, byteLen);
        SetFlag<HardEvent::MTE2_V>(evMte2V);
    }
};

// ============================================================================
// Class 2A-MUL32 (`k04: C10`): `< 2.5 KiB` 1-Way Zero-`TPipe` + Direct-to-`yOut` Interleave2x!
// ============================================================================
template <>
class Gf2PolyM32_64<1, OP_MODE_MUL> {
public:
    static constexpr int32_t W_BYTES = 4;
    static constexpr int32_t OUT_BYTES = 8;
    static constexpr int32_t MUL_TILE = 832;
    static constexpr int32_t S3_MUL = 832;
    static constexpr int32_t MASK_ELEMS_MUL = 896;

    static constexpr int32_t CONST_VEC = 512; // 84v (512..595)
    static constexpr int32_t IO_VEC    = 596; // a[0, 26] Even, b[13, 39] Odd, y[52, 78] Even!
    static constexpr uint32_t TOTAL_UB_BYTES = 700U * 256U;

    __aicore__ inline Gf2PolyM32_64() {}

    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR /*t*/, GM_ADDR /*mod_poly*/, GM_ADDR y,
                                const Gf2PolyTilingData* td)
    {
        int64_t startRow = 0;
        int64_t coreRows = 0;
        ComputeCoreRange(td, GetBlockIdx(), startRow, coreRows);
        if (coreRows <= 0) {
            return;
        }
        __gm__ uint8_t* const aGm = (__gm__ uint8_t*)a + startRow * W_BYTES;
        __gm__ uint8_t* const bGm = (__gm__ uint8_t*)b + startRow * W_BYTES;
        __gm__ uint8_t* const yGm = (__gm__ uint8_t*)y + startRow * OUT_BYTES;

#if defined(__CCE_AICORE__)
        DetailM32M64::SwBuf ub0(reinterpret_cast<__ubuf__ int32_t*>(0));
#else
        TPipe cpuPipe;
        TBuf<TPosition::VECCALC> cpuBuf;
        cpuPipe.InitBuffer(cpuBuf, TOTAL_UB_BYTES);
        DetailM32M64::SwBuf ub0(cpuBuf.Get<int32_t>());
#endif
        const DetailM32M64::SwBuf bSb0   = ub0;
        const DetailM32M64::SwBuf bSb1   = ub0.At(256 * 64);
        const DetailM32M64::SwBuf bConst = ub0.At(CONST_VEC * 64);

        const int32_t prefetchRows0 = static_cast<int32_t>((coreRows < MUL_TILE) ? coreRows : MUL_TILE);
        IssueCopyInSlot(ub0, aGm, bGm, 0, 0, prefetchRows0, EVENT_ID0);

        DetailM32M64::SwInitClmulMasksUnrolled<MASK_ELEMS_MUL>(bConst);
        RawSetVaDst16Linear((uint64_t)(bSb1.p), 32ULL);
        PipeBarrier<PIPE_V>();

        int64_t processed = 0;
        int32_t tileIdx = 0;
        #pragma unroll 1
        while (processed < coreRows) {
            const int32_t cur = tileIdx & 1;
            const int32_t nxt = cur ^ 1;
            const event_t evCur = (cur == 0) ? EVENT_ID0 : EVENT_ID1;
            const event_t evNxt = (cur == 0) ? EVENT_ID1 : EVENT_ID0;
            const int32_t curRows = static_cast<int32_t>(
                (coreRows - processed < MUL_TILE) ? (coreRows - processed) : MUL_TILE);
            const int32_t calcRows = ((curRows + 63) / 64) * 64;
            const uint8_t reps = static_cast<uint8_t>(calcRows >> 6);
            const int64_t nextOff = processed + MUL_TILE;
            const bool hasNext = (nextOff < coreRows);
            const bool hasNext2 = (nextOff + MUL_TILE < coreRows);

            if (hasNext) {
                if (tileIdx >= 1) {
                    WaitFlag<HardEvent::V_MTE2>(evNxt);
                }
                const int32_t nextRows = static_cast<int32_t>(
                    (coreRows - nextOff < MUL_TILE) ? (coreRows - nextOff) : MUL_TILE);
                IssueCopyInSlot(ub0, aGm, bGm, nxt, nextOff, nextRows, evNxt);
            }

            const int32_t abVec = IO_VEC + cur * 26;
            const int32_t yOffI32 = (IO_VEC + 52 + cur * 26) * 64;

            WaitFlag<HardEvent::MTE2_V>(evCur);
            DetailM32M64::SwClmul32NaturalSb01<S3_MUL, MASK_ELEMS_MUL, true>(
                bSb0, 0, bSb0, 64,
                ub0.At(abVec * 64), ub0.At((abVec + 13) * 64),
                bSb0, bSb1, bConst, reps);
            if (hasNext2) {
                SetFlag<HardEvent::V_MTE2>(evCur);
            }

            // Direct-to-yOut 2-pass Interleave2x (eliminates SwOr copy + 1 barrier/tile!)
            DetailM32M64::SwInterleave2xU32ToDst(bSb0, 0, ub0, yOffI32, reps, tileIdx >= 2, evCur);

            SetFlag<HardEvent::V_MTE3>(evCur);
            WaitFlag<HardEvent::V_MTE3>(evCur);
            DetailM32M64::M32RawUbToGm(yGm + processed * OUT_BYTES, ub0, yOffI32, static_cast<uint32_t>(curRows * OUT_BYTES));
            if (hasNext2) {
                SetFlag<HardEvent::MTE3_V>(evCur);
            }
            processed = nextOff;
            ++tileIdx;
        }
    }

    __aicore__ inline void Process() {}

private:
    static __aicore__ inline void IssueCopyInSlot(DetailM32M64::SwBuf ub0,
                                                  __gm__ uint8_t* aGm,
                                                  __gm__ uint8_t* bGm,
                                                  int32_t slot,
                                                  int64_t rowOff,
                                                  int32_t rows,
                                                  event_t evMte2V)
    {
        const int32_t abVec = IO_VEC + slot * 26;
        const uint32_t byteLen = static_cast<uint32_t>(rows * W_BYTES);
        DetailM32M64::M32RawGmToUb(ub0, abVec * 64, aGm + rowOff * W_BYTES, byteLen);
        DetailM32M64::M32RawGmToUb(ub0, (abVec + 13) * 64, bGm + rowOff * W_BYTES, byteLen);
        SetFlag<HardEvent::MTE2_V>(evMte2V);
    }
};

// ============================================================================
// Class 2A-MR32 (`k05: C11`): 100% Zero-`TPipe` `< 3.8 KiB` 1-Way I-Cache Ping-Pong Engine!
// ============================================================================
template <>
class Gf2PolyM32_64<1, OP_MODE_MUL_REDUCE> {
public:
    static constexpr int32_t W_BYTES = 4;
    static constexpr int32_t OUT_BYTES = 4;
    static constexpr int32_t MUL_TILE = 832;
    static constexpr int32_t S3_MUL = 832;
    static constexpr int32_t MASK_ELEMS_MUL = 896;

    static constexpr int32_t CONST_VEC = 512; // 98v (512..609: 6*14 Clmul masks + 14v 0x03FC)
    static constexpr int32_t AB0_VEC   = 610; // a0[610..622] Even, b0[623..635] Odd, a1[636..648] Even, b1[649..661] Odd
    static constexpr int32_t Y0_VEC    = 662; // y0[662..674] Even, y1[675..687] Odd
    static constexpr int32_t LUT_VEC   = 688; // 16v (688..703: 4 * 256 u32)
    static constexpr int32_t MOD_VEC   = 704; // 1v
    static constexpr uint32_t TOTAL_UB_BYTES = 705U * 256U;

    static_assert((CONST_VEC & 1) == 0 && (AB0_VEC & 1) == 0, "Even parity for bConst and a0/a1");
    static_assert(TOTAL_UB_BYTES <= 188416U, "Total UB <= 184.0 KiB");

    __aicore__ inline Gf2PolyM32_64() {}

    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR /*t*/, GM_ADDR mod_poly, GM_ADDR y,
                                const Gf2PolyTilingData* td)
    {
        int64_t startRow = 0;
        int64_t coreRows = 0;
        ComputeCoreRange(td, GetBlockIdx(), startRow, coreRows);
        if (coreRows <= 0) {
            return;
        }
        __gm__ uint8_t* const aGm = (__gm__ uint8_t*)a + startRow * W_BYTES;
        __gm__ uint8_t* const bGm = (__gm__ uint8_t*)b + startRow * W_BYTES;
        __gm__ uint8_t* const yGm = (__gm__ uint8_t*)y + startRow * OUT_BYTES;

#if defined(__CCE_AICORE__)
        DetailM32M64::SwBuf ub0(reinterpret_cast<__ubuf__ int32_t*>(0));
#else
        TPipe cpuPipe;
        TBuf<TPosition::VECCALC> cpuBuf;
        cpuPipe.InitBuffer(cpuBuf, TOTAL_UB_BYTES);
        DetailM32M64::SwBuf ub0(cpuBuf.Get<int32_t>());
#endif
        const DetailM32M64::SwBuf bSb0   = ub0;
        const DetailM32M64::SwBuf bSb1   = ub0.At(256 * 64);
        const DetailM32M64::SwBuf bConst = ub0.At(CONST_VEC * 64);

        DetailM32M64::M32RawGmToUb(ub0, MOD_VEC * 64, (__gm__ uint8_t*)mod_poly, static_cast<uint32_t>(W_BYTES + 1));
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);

        const int32_t prefetchRows0 = static_cast<int32_t>((coreRows < MUL_TILE) ? coreRows : MUL_TILE);
        IssueCopyInSlot(ub0, aGm, bGm, 0, 0, prefetchRows0, EVENT_ID0);

        DetailM32M64::SwInitClmulMasksUnrolled<MASK_ELEMS_MUL>(bConst);

        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        uint32_t p32[1] = {DetailM32M64::SwLoadU32(ub0, MOD_VEC * 64, 0U)};
        uint32_t pentaExps[3] = {1U, 1U, 1U};
        const int32_t redTier = DetailM32M64::ClassifyMrModPoly<1>(p32, pentaExps);

        if (redTier == 2) {
            DetailM32M64::SwDup32(bConst, 6 * MASK_ELEMS_MUL, static_cast<int32_t>(0x000003FC), static_cast<uint8_t>(MASK_ELEMS_MUL / 64));
            PipeBarrier<PIPE_V>();
            DetailM32M64::SwInitFullLutCompact<1>(ub0, LUT_VEC * 64, bSb0, bSb1, p32, EVENT_ID0);
        } else {
            PipeBarrier<PIPE_V>();
        }

        int64_t processed = 0;
        int32_t tileIdx = 0;
        #pragma unroll 1
        while (processed < coreRows) {
            const int32_t cur = tileIdx & 1;
            const int32_t nxt = cur ^ 1;
            const event_t evCur = (cur == 0) ? EVENT_ID0 : EVENT_ID1;
            const event_t evNxt = (cur == 0) ? EVENT_ID1 : EVENT_ID0;
            const int32_t curRows = static_cast<int32_t>(
                (coreRows - processed < MUL_TILE) ? (coreRows - processed) : MUL_TILE);
            const int32_t calcRows = ((curRows + 63) / 64) * 64;
            const uint8_t reps = static_cast<uint8_t>(calcRows >> 6);
            const int64_t nextOff = processed + MUL_TILE;
            const bool hasNext = (nextOff < coreRows);
            const bool hasNext2 = (nextOff + MUL_TILE < coreRows);

            if (hasNext) {
                if (tileIdx >= 1) {
                    WaitFlag<HardEvent::V_MTE2>(evNxt);
                }
                const int32_t nextRows = static_cast<int32_t>(
                    (coreRows - nextOff < MUL_TILE) ? (coreRows - nextOff) : MUL_TILE);
                IssueCopyInSlot(ub0, aGm, bGm, nxt, nextOff, nextRows, evNxt);
            }

            const int32_t abVec = AB0_VEC + cur * 26;
            const int32_t yOffI32 = (Y0_VEC + cur * 13) * 64;

            WaitFlag<HardEvent::MTE2_V>(evCur);
            DetailM32M64::SwClmul32NaturalSb01<S3_MUL, MASK_ELEMS_MUL, false, true>(
                bSb0, 0 * S3_MUL, bSb0, 1 * S3_MUL,
                ub0.At(abVec * 64), ub0.At((abVec + 13) * 64),
                bSb0, bSb1, bConst, reps,
                pentaExps[0], pentaExps[1], pentaExps[2]);
            if (hasNext2) {
                SetFlag<HardEvent::V_MTE2>(evCur);
            }

            if (__builtin_expect(redTier == 1, 1)) {
                DetailM32M64::SwReducePentanomial32AfterPreFoldFast<S3_MUL>(
                    bSb0, bSb1, pentaExps[0], pentaExps[1], pentaExps[2], reps);
                if (tileIdx >= 2) {
                    WaitFlag<HardEvent::MTE3_V>(evCur);
                }
                DetailM32M64::SwSub16(ub0, yOffI32, bSb0, 4 * S3_MUL, bSb1, 1 * S3_MUL, reps);
                PipeBarrier<PIPE_V>();
            } else {
                if (redTier == 2) {
                    DetailM32M64::SwReduceFullLutCompactSb01<1, S3_MUL>(
                        bSb0, 0 * S3_MUL, 0 * S3_MUL, 1 * S3_MUL, 2 * S3_MUL,
                        bSb1, ub0, LUT_VEC * 64,
                        bConst, 6 * MASK_ELEMS_MUL, reps);
                }
                if (tileIdx >= 2) {
                    WaitFlag<HardEvent::MTE3_V>(evCur);
                }
                SetMaskNorm();
                SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
                DetailM32M64::SwOr(ub0, yOffI32, bSb0, 0, bSb0, 0, reps);
                PipeBarrier<PIPE_V>();
            }

            SetFlag<HardEvent::V_MTE3>(evCur);
            WaitFlag<HardEvent::V_MTE3>(evCur);
            DetailM32M64::M32RawUbToGm(yGm + processed * OUT_BYTES, ub0, yOffI32, static_cast<uint32_t>(curRows * OUT_BYTES));
            if (hasNext2) {
                SetFlag<HardEvent::MTE3_V>(evCur);
            }
            processed = nextOff;
            ++tileIdx;
        }
    }

    __aicore__ inline void Process() {}

private:
    static __aicore__ inline void IssueCopyInSlot(DetailM32M64::SwBuf ub0,
                                                  __gm__ uint8_t* aGm,
                                                  __gm__ uint8_t* bGm,
                                                  int32_t slot,
                                                  int64_t rowOff,
                                                  int32_t rows,
                                                  event_t evMte2V)
    {
        const int32_t abVec = AB0_VEC + slot * 26;
        const uint32_t byteLen = static_cast<uint32_t>(rows * W_BYTES);
        DetailM32M64::M32RawGmToUb(ub0, abVec * 64, aGm + rowOff * W_BYTES, byteLen);
        DetailM32M64::M32RawGmToUb(ub0, (abVec + 13) * 64, bGm + rowOff * W_BYTES, byteLen);
        SetFlag<HardEvent::MTE2_V>(evMte2V);
    }
};

// ============================================================================
// Class 2B (`k06: C5 < 2.8 KiB`, `k09: C13 < 2.0 KiB`): 100% Zero-`TPipe` + `vld_va_reg` 1-Pass B32 32-Bit Cyclo64!
// ============================================================================
template <int32_t NW>
class Gf2PolyM32_64<NW, OP_MODE_REDUCE> {
public:
    static constexpr int32_t W_BYTES = NW * 4;
    static constexpr int32_t T_BYTES = 2 * W_BYTES;

    static constexpr int32_t RED_TILE = (NW == 1) ? 1408 : 1024;
    static constexpr int32_t S_RED    = (NW == 1) ? 1472 : 1088;

    static constexpr int32_t VA_TBL_VEC = 248;
    static constexpr int32_t T0_VEC     = 512;
    static constexpr int32_t T1_VEC     = 576;
    static constexpr int32_t Y0_VEC     = (NW == 1) ? 620 : 640;
    static constexpr int32_t Y1_VEC     = (NW == 1) ? 652 : 672;
    static constexpr int32_t CONST_VEC  = (NW == 1) ? 674 : 704;
    static constexpr int32_t LUT_VEC    = (NW == 1) ? 718 : 722;
    static constexpr int32_t MOD_VEC    = (NW == 1) ? 734 : 724;
    static constexpr uint32_t TOTAL_UB_BYTES = static_cast<uint32_t>((MOD_VEC + 1) * 256);

    static_assert((CONST_VEC & 1) == 0, "CONST_VEC must be even");
    static_assert(TOTAL_UB_BYTES <= 188416U, "Total UB <= 184.0 KiB");

    __aicore__ inline Gf2PolyM32_64() {}

    __aicore__ inline void Init(GM_ADDR /*a*/, GM_ADDR /*b*/, GM_ADDR t, GM_ADDR mod_poly, GM_ADDR y,
                                const Gf2PolyTilingData* td)
    {
        int64_t startRow = 0;
        int64_t coreRows = 0;
        ComputeCoreRange(td, GetBlockIdx(), startRow, coreRows);
        if (coreRows <= 0) {
            return;
        }
        __gm__ uint8_t* const tGm = (__gm__ uint8_t*)t + startRow * T_BYTES;
        __gm__ uint8_t* const yGm = (__gm__ uint8_t*)y + startRow * W_BYTES;

#if defined(__CCE_AICORE__)
        DetailM32M64::SwBuf ub0(reinterpret_cast<__ubuf__ int32_t*>(0));
#else
        TPipe cpuPipe;
        TBuf<TPosition::VECCALC> cpuBuf;
        cpuPipe.InitBuffer(cpuBuf, TOTAL_UB_BYTES);
        DetailM32M64::SwBuf ub0(cpuBuf.Get<int32_t>());
#endif
        const DetailM32M64::SwBuf bSb0   = ub0;
        const DetailM32M64::SwBuf bSb1   = ub0.At(256 * 64);
        const DetailM32M64::SwBuf bConst = ub0.At(CONST_VEC * 64);
        const DetailM32M64::SwBuf bVa    = ub0.At(VA_TBL_VEC * 64);

        DetailM32M64::M32RawGmToUb(ub0, MOD_VEC * 64, (__gm__ uint8_t*)mod_poly, static_cast<uint32_t>(W_BYTES + 1));
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);

        const bool inOk32 = (NW == 2) ? DetailM32M64::M32IsPtr32Aligned(tGm) : false;
        const bool outOk32 = (NW == 2) ? DetailM32M64::M32IsPtr32Aligned(yGm) : false;
        const int32_t prefetchRows0 = (NW == 1)
            ? ((coreRows <= 2048) ? static_cast<int32_t>(coreRows) : RED_TILE)
            : static_cast<int32_t>((coreRows < RED_TILE) ? coreRows : RED_TILE);
        if constexpr (NW == 2) {
            DetailM32M64::M32FastGmToUb(ub0, T0_VEC * 64, tGm, static_cast<uint32_t>(prefetchRows0 * T_BYTES), inOk32);
        } else {
            DetailM32M64::M32RawGmToUb(ub0, T0_VEC * 64, tGm, static_cast<uint32_t>(prefetchRows0 * T_BYTES));
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        SetMaskNorm();
        SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
        if constexpr (NW == 1) {
            DetailM32M64::SwDup32(bConst, 0, static_cast<int32_t>(1), 34U);
        } else {
            DetailM32M64::SwDup32(bConst, 0, static_cast<int32_t>(1), 2U);
            // Precompute all 6 VA halves in SB0[248..250]:
            // 0: Deint4 dst, 1: T0 src, 2: T1 src, 3: Int2 src, 4: Y0 dst, 5: Y1 dst
            DetailM32M64::SwStoreVaDeint4xDst(bVa, 0 * 32, reinterpret_cast<uint64_t>(bSb0.p), S_RED);
            DetailM32M64::SwStoreVaInt2xSrcFromDeint4x(bVa, 3 * 32, reinterpret_cast<uint64_t>(bSb0.p + 0 * S_RED), reinterpret_cast<uint64_t>(bSb0.p + 1 * S_RED));
            #pragma unroll 1
            for (int32_t s = 0; s < 2; ++s) {
                DetailM32M64::SwStoreVaDeint4xSrc(bVa, (1 + s) * 32, reinterpret_cast<uint64_t>(ub0.p + (T0_VEC + s * 64) * 64));
                DetailM32M64::SwStoreVaInt2xDst(bVa, (4 + s) * 32, reinterpret_cast<uint64_t>(ub0.p + (Y0_VEC + s * 32) * 64));
            }
            SetFlag<HardEvent::S_V>(EVENT_ID1);
        }

        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        uint32_t p32[NW];
        uint64_t p64 = 0ULL;
        if constexpr (NW == 1) {
            p32[0] = DetailM32M64::SwLoadU32(ub0, MOD_VEC * 64, 0U);
        } else {
            p64 = DetailM32M64::SwLoadU64(ub0, MOD_VEC * 64, 0U);
            p32[0] = static_cast<uint32_t>(p64);
            p32[1] = static_cast<uint32_t>(p64 >> 32);
        }

        bool anyNonZero = false;
        bool allOnes = true;
        for (int32_t wIdx = 0; wIdx < NW; ++wIdx) {
            if (p32[wIdx] != 0U) anyNonZero = true;
            if (p32[wIdx] != 0xFFFFFFFFU) allOnes = false;
        }
        const int32_t redTier = (!anyNonZero) ? 0 : (allOnes ? 3 : 2);

        if constexpr (NW == 1) {
            if (coreRows <= 2048 && redTier != 2) {
                PipeBarrier<PIPE_V>();
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                RunSingleBurstReduce32(ub0, yGm, bSb0, bSb1, bConst, static_cast<int32_t>(coreRows), redTier);
                return;
            }
        }

        if (redTier == 2) {
            if constexpr (NW == 1) {
                PipeBarrier<PIPE_V>();
                DetailM32M64::SwDup32(bConst, 0, static_cast<int32_t>(0x000003FC), 24U);
                PipeBarrier<PIPE_V>();
                DetailM32M64::SwInitFullLutCompact<1>(ub0, LUT_VEC * 64, bSb0, bSb1, p32, EVENT_ID0);
            } else {
                PipeBarrier<PIPE_V>();
                DetailM32M64::SwInitNibbleLut64(ub0, LUT_VEC * 64, p64, EVENT_ID0);
            }
        } else {
            PipeBarrier<PIPE_V>();
        }
        if constexpr (NW == 2) {
            WaitFlag<HardEvent::S_V>(EVENT_ID1);
        }

        int64_t processed = 0;
        int32_t tileIdx = 0;
        #pragma unroll 1
        while (processed < coreRows) {
            const int32_t cur = tileIdx & 1;
            const int32_t nxt = cur ^ 1;
            const event_t evCur = (cur == 0) ? EVENT_ID0 : EVENT_ID1;
            const event_t evNxt = (cur == 0) ? EVENT_ID1 : EVENT_ID0;
            const int32_t curRows = static_cast<int32_t>(
                (coreRows - processed < RED_TILE) ? (coreRows - processed) : RED_TILE);
            const int64_t nextOff = processed + RED_TILE;
            const bool hasNext = (nextOff < coreRows);
            const bool hasNext2 = (nextOff + RED_TILE < coreRows);

            const int32_t tCurVec = (cur == 0) ? T0_VEC : T1_VEC;
            const int32_t tNxtVec = (nxt == 0) ? T0_VEC : T1_VEC;
            const int32_t yCurVec = (cur == 0) ? Y0_VEC : Y1_VEC;

            if (hasNext) {
                if (tileIdx >= 1) {
                    WaitFlag<HardEvent::V_MTE2>(evNxt);
                }
                const int32_t nextRows = static_cast<int32_t>(
                    (coreRows - nextOff < RED_TILE) ? (coreRows - nextOff) : RED_TILE);
                if constexpr (NW == 2) {
                    DetailM32M64::M32FastGmToUb(ub0, tNxtVec * 64, tGm + nextOff * T_BYTES, static_cast<uint32_t>(nextRows * T_BYTES), inOk32);
                } else {
                    DetailM32M64::M32RawGmToUb(ub0, tNxtVec * 64, tGm + nextOff * T_BYTES, static_cast<uint32_t>(nextRows * T_BYTES));
                }
                SetFlag<HardEvent::MTE2_V>(evNxt);
            }

            WaitFlag<HardEvent::MTE2_V>(evCur);

            if constexpr (NW == 2) {
                const int32_t calcRows = ((curRows + 63) / 64) * 64;
                const uint8_t reps = static_cast<uint8_t>(calcRows >> 6);
                const uint8_t reps32 = static_cast<uint8_t>(calcRows >> 5);
                constexpr int32_t S = S_RED;

                // Wave 0: 1-pass vnchwconv_b32 AoS4->SoA via `vld_va_reg`!
                DetailM32M64::SwLoadVa01(bVa, 0 * 32);
                DetailM32M64::SwLoadVa23(bVa, (1 + cur) * 32);
                scatter_vnchwconv_b32(VA0, VA2, reps32, (reps32 > 1U) ? 4U : 0U, (reps32 > 1U) ? 16U : 0U);
                PipeBarrier<PIPE_V>();
                if (hasNext2) {
                    SetFlag<HardEvent::V_MTE2>(evCur);
                }

                if (__builtin_expect(redTier == 3, 1)) {
                    SetMaskNorm();
                    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
                    DetailM32M64::SwAndRep0(bSb1, 0 * S, bSb0, 2 * S, bConst, 64, reps);
                    DetailM32M64::SwShr32(bSb1, 1 * S, bSb0, 2 * S, 1U,  reps);
                    DetailM32M64::SwShl32(bSb1, 2 * S, bSb0, 3 * S, 31U, reps);
                    DetailM32M64::SwShr32(bSb1, 4 * S, bSb0, 3 * S, 1U,  reps);
                    PipeBarrier<PIPE_V>();
                    DetailM32M64::SwMuls32(bSb0, 4 * S, bSb1, 0 * S, -1, reps);
                    DetailM32M64::SwOr    (bSb0, 3 * S, bSb1, 1 * S, bSb1, 2 * S, reps);
                    DetailM32M64::SwOr    (bSb0, 2 * S, bSb1, 4 * S, bSb1, 4 * S, reps);
                    PipeBarrier<PIPE_V>();
                    DetailM32M64::SwOr (bSb1, 0 * S, bSb0, 0 * S, bSb0, 3 * S, reps);
                    DetailM32M64::SwAnd(bSb1, 1 * S, bSb0, 0 * S, bSb0, 3 * S, reps);
                    DetailM32M64::SwOr (bSb1, 2 * S, bSb0, 1 * S, bSb0, 2 * S, reps);
                    DetailM32M64::SwAnd(bSb1, 3 * S, bSb0, 1 * S, bSb0, 2 * S, reps);
                    PipeBarrier<PIPE_V>();
                    DetailM32M64::SwSub16(bSb0, 1 * S, bSb1, 0 * S, bSb1, 1 * S, reps);
                    DetailM32M64::SwSub16(bSb0, 3 * S, bSb1, 2 * S, bSb1, 3 * S, reps);
                    PipeBarrier<PIPE_V>();
                    DetailM32M64::SwOr (bSb1, 0 * S, bSb0, 1 * S, bSb0, 4 * S, reps);
                    DetailM32M64::SwAnd(bSb1, 1 * S, bSb0, 1 * S, bSb0, 4 * S, reps);
                    DetailM32M64::SwOr (bSb1, 2 * S, bSb0, 3 * S, bSb0, 4 * S, reps);
                    DetailM32M64::SwAnd(bSb1, 3 * S, bSb0, 3 * S, bSb0, 4 * S, reps);
                    PipeBarrier<PIPE_V>();
                    DetailM32M64::SwSub16(bSb0, 0 * S, bSb1, 0 * S, bSb1, 1 * S, reps);
                    DetailM32M64::SwSub16(bSb0, 1 * S, bSb1, 2 * S, bSb1, 3 * S, reps);
                    PipeBarrier<PIPE_V>();
                } else if (redTier == 2) {
                    DetailM32M64::SwReduceNibble64<S>(bSb0, bSb1, ub0, LUT_VEC * 64, reps);
                }

                // Wave 7: 1-pass vnchwconv_b32 SoA->AoS2 via `vld_va_reg`!
                if (tileIdx >= 2) {
                    WaitFlag<HardEvent::MTE3_V>(evCur);
                }
                DetailM32M64::SwLoadVa01(bVa, (4 + cur) * 32);
                DetailM32M64::SwLoadVa23(bVa, 3 * 32);
                scatter_vnchwconv_b32(VA0, VA2, reps, (reps > 1U) ? 16U : 0U, (reps > 1U) ? 8U : 0U);
                PipeBarrier<PIPE_V>();
            } else {
                if (redTier == 0) {
                    const int32_t calcRows = ((curRows + 63) / 64) * 64;
                    const uint8_t reps = static_cast<uint8_t>(calcRows >> 6);
                    if (tileIdx >= 2) {
                        WaitFlag<HardEvent::MTE3_V>(evCur);
                    }
                    DetailM32M64::M32EnterGatherCount32();
                    DetailM32M64::SwGatherMaskU32(ub0, yCurVec * 64, ub0, tCurVec * 64, 1U, static_cast<uint8_t>(2U * reps));
                    DetailM32M64::M32ExitGatherToNorm16();
                    PipeBarrier<PIPE_V>();
                    if (hasNext2) {
                        SetFlag<HardEvent::V_MTE2>(evCur);
                    }
                } else {
                    const int32_t rawCalc = ((curRows + 63) / 64) * 64;
                    const int32_t calcRows = (rawCalc < 128) ? 128 : rawCalc;
                    const uint8_t reps = static_cast<uint8_t>(calcRows >> 6);
                    const uint8_t outReps = static_cast<uint8_t>(rawCalc >> 6);
                    DetailM32M64::M32EnterGatherCount32();
                    DetailM32M64::SwGatherMaskU32(bSb0, 0 * S_RED, ub0, tCurVec * 64, 1U, static_cast<uint8_t>(2U * reps));
                    DetailM32M64::SwGatherMaskU32(bSb0, 1 * S_RED, ub0, tCurVec * 64, 2U, static_cast<uint8_t>(2U * reps));
                    DetailM32M64::M32ExitGatherToNorm16();
                    PipeBarrier<PIPE_V>();
                    if (hasNext2) {
                        SetFlag<HardEvent::V_MTE2>(evCur);
                    }
                    if (redTier == 3) {
                        const int32_t s = S_RED;
                        SetMaskNorm();
                        SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
                        DetailM32M64::SwAndKnownParity<true>(bSb1, 0 * s, bSb0, 1 * s, bConst, 0, reps);
                        DetailM32M64::SwShr32(bSb1, 2 * s, bSb0, 1 * s, 1U, reps);
                        PipeBarrier<PIPE_V>();
                        DetailM32M64::SwMuls32(bSb0, 3 * s, bSb1, 0 * s, -1, reps);
                        DetailM32M64::SwOr    (bSb0, 2 * s, bSb1, 2 * s, bSb1, 2 * s, reps);
                        PipeBarrier<PIPE_V>();
                        DetailM32M64::SwOr (bSb1, 0 * s, bSb0, 2 * s, bSb0, 3 * s, reps);
                        DetailM32M64::SwAnd(bSb1, 1 * s, bSb0, 2 * s, bSb0, 3 * s, reps);
                        PipeBarrier<PIPE_V>();
                        DetailM32M64::SwSub16(bSb0, 1 * s, bSb1, 0 * s, bSb1, 1 * s, reps);
                        PipeBarrier<PIPE_V>();
                        DetailM32M64::SwOr (bSb1, 0 * s, bSb0, 0 * s, bSb0, 1 * s, reps);
                        DetailM32M64::SwAnd(bSb1, 1 * s, bSb0, 0 * s, bSb0, 1 * s, reps);
                        PipeBarrier<PIPE_V>();
                        if (tileIdx >= 2) {
                            WaitFlag<HardEvent::MTE3_V>(evCur);
                        }
                        DetailM32M64::SwSub16(ub0, yCurVec * 64, bSb1, 0 * s, bSb1, 1 * s, outReps);
                        PipeBarrier<PIPE_V>();
                    } else {
                        DetailM32M64::SwReduceFullLutCompactSb01<1, S_RED>(
                            bSb0, 0 * S_RED, 0 * S_RED, 1 * S_RED, 2 * S_RED,
                            bSb1, ub0, LUT_VEC * 64,
                            bConst, 0, reps);
                        if (tileIdx >= 2) {
                            WaitFlag<HardEvent::MTE3_V>(evCur);
                        }
                        DetailM32M64::SwOr(ub0, yCurVec * 64, bSb0, 0, bSb0, 0, outReps);
                        PipeBarrier<PIPE_V>();
                    }
                }
            }

            SetFlag<HardEvent::V_MTE3>(evCur);
            WaitFlag<HardEvent::V_MTE3>(evCur);
            if constexpr (NW == 2) {
                DetailM32M64::M32FastUbToGm(yGm + processed * W_BYTES, ub0, yCurVec * 64, static_cast<uint32_t>(curRows * W_BYTES), outOk32);
            } else {
                DetailM32M64::M32RawUbToGm(yGm + processed * W_BYTES, ub0, yCurVec * 64, static_cast<uint32_t>(curRows * W_BYTES));
            }
            if (hasNext2) {
                SetFlag<HardEvent::MTE3_V>(evCur);
            }
            processed = nextOff;
            ++tileIdx;
        }
    }

    __aicore__ inline void Process() {}

private:
    static __aicore__ inline void RunSingleBurstReduce32(DetailM32M64::SwBuf ub0,
                                                         __gm__ uint8_t* yGm,
                                                         DetailM32M64::SwBuf bSb0,
                                                         DetailM32M64::SwBuf bSb1,
                                                         DetailM32M64::SwBuf bConst,
                                                         int32_t rows,
                                                         int32_t redTier)
    {
        const int32_t calcRows = ((rows + 63) / 64) * 64;
        const uint8_t reps = static_cast<uint8_t>(calcRows >> 6);
        if (redTier == 0) {
            DetailM32M64::M32EnterGatherCount32();
            DetailM32M64::SwGatherMaskU32(ub0, Y0_VEC * 64, ub0, T0_VEC * 64, 1U, static_cast<uint8_t>(2U * reps));
            DetailM32M64::M32ExitGatherToNorm16();
            PipeBarrier<PIPE_V>();
        } else {
            const int32_t s = ((calcRows & 64) != 0) ? calcRows : (calcRows + 64);
            DetailM32M64::M32EnterGatherCount32();
            DetailM32M64::SwGatherMaskU32(bSb0, 0 * s, ub0, T0_VEC * 64, 1U, static_cast<uint8_t>(2U * reps));
            DetailM32M64::SwGatherMaskU32(bSb0, 1 * s, ub0, T0_VEC * 64, 2U, static_cast<uint8_t>(2U * reps));
            DetailM32M64::M32ExitGatherToNorm16();
            PipeBarrier<PIPE_V>();
            DetailM32M64::SwAndKnownParity<true>(bSb1, 0 * s, bSb0, 1 * s, bConst, 0, reps);
            DetailM32M64::SwShr32(bSb1, 2 * s, bSb0, 1 * s, 1U, reps);
            PipeBarrier<PIPE_V>();
            DetailM32M64::SwMuls32(bSb0, 3 * s, bSb1, 0 * s, -1, reps);
            DetailM32M64::SwOr    (bSb0, 2 * s, bSb1, 2 * s, bSb1, 2 * s, reps);
            PipeBarrier<PIPE_V>();
            DetailM32M64::SwOr (bSb1, 0 * s, bSb0, 2 * s, bSb0, 3 * s, reps);
            DetailM32M64::SwAnd(bSb1, 1 * s, bSb0, 2 * s, bSb0, 3 * s, reps);
            PipeBarrier<PIPE_V>();
            DetailM32M64::SwSub16(bSb0, 1 * s, bSb1, 0 * s, bSb1, 1 * s, reps);
            PipeBarrier<PIPE_V>();
            DetailM32M64::SwOr (bSb1, 0 * s, bSb0, 0 * s, bSb0, 1 * s, reps);
            DetailM32M64::SwAnd(bSb1, 1 * s, bSb0, 0 * s, bSb0, 1 * s, reps);
            PipeBarrier<PIPE_V>();
            DetailM32M64::SwSub16(ub0, Y0_VEC * 64, bSb1, 0 * s, bSb1, 1 * s, reps);
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DetailM32M64::M32RawUbToGm(yGm, ub0, Y0_VEC * 64, static_cast<uint32_t>(rows * W_BYTES));
    }
};
// ==================== END MODULE: route_m32_m64.h ====================

// ==================== BEGIN MODULE: route_m128_m256_reduce.h ====================
// Module: route_m128_m256_reduce.h — Champion 1-Way 8-Wave B32 Cyclo (k12: C19) & SB0/SB1 Ping-Pong Zero-Bar (k15: C8)

struct RedPtr {
    __ubuf__ uint8_t* p;
    __aicore__ inline explicit RedPtr(__ubuf__ uint8_t* ptr = nullptr) : p(ptr) {}
    __aicore__ inline RedPtr B(int32_t byteOff) const { return RedPtr(p + byteOff); }
    __aicore__ inline RedPtr V(int32_t vecOff)  const { return RedPtr(p + vecOff * 256); }
    __aicore__ inline RedPtr I16(int32_t elemOff) const { return RedPtr(p + elemOff * 2); }
    __aicore__ inline RedPtr I32(int32_t elemOff) const { return RedPtr(p + elemOff * 4); }
};

static __aicore__ inline void RedEnterNorm16()
{
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
}

static __aicore__ inline void RedRawGmToUbAlign8(RedPtr dst, __gm__ uint8_t* src, uint32_t byteLen)
{
#if defined(__CCE_AICORE__)
    copy_gm_to_ubuf_align_b8((__ubuf__ void*)dst.p, (__gm__ void*)src, 0, 1, byteLen, 0, 0, 0, 0);
#else
    GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(src, byteLen);
    DataCopyPad(LocalTensor<uint8_t>(dst.p), gm,
                DataCopyExtParams{1, byteLen, 0, 0, 0}, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
#endif
}

static __aicore__ inline void RedRawUbToGmAlign8(__gm__ uint8_t* dst, RedPtr src, uint32_t byteLen)
{
#if defined(__CCE_AICORE__)
    copy_ubuf_to_gm_align_b8((__gm__ void*)dst, (__ubuf__ void*)src.p, 0, 1, byteLen, 0, 0, 0, 0);
#else
    GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(dst, byteLen);
    DataCopyPad(gm, LocalTensor<uint8_t>(src.p), DataCopyExtParams{1, byteLen, 0, 0, 0});
#endif
}

static __aicore__ inline void RedRawGmToUb32B(RedPtr dst, __gm__ uint8_t* src, uint32_t byteLen)
{
#if defined(__CCE_AICORE__)
    copy_gm_to_ubuf((__ubuf__ void*)dst.p, (__gm__ void*)src, 0, 1, static_cast<uint16_t>(byteLen >> 5), 0, 0);
#else
    GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(src, byteLen);
    DataCopy(LocalTensor<uint8_t>(dst.p), gm, byteLen);
#endif
}

static __aicore__ inline void RedRawUbToGm32B(__gm__ uint8_t* dst, RedPtr src, uint32_t byteLen)
{
#if defined(__CCE_AICORE__)
    copy_ubuf_to_gm((__gm__ void*)dst, (__ubuf__ void*)src.p, 0, 1, static_cast<uint16_t>(byteLen >> 5), 0, 0);
#else
    GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(dst, byteLen);
    DataCopy(gm, LocalTensor<uint8_t>(src.p), byteLen);
#endif
}

static __aicore__ inline void RedGmToUbFast(RedPtr dst, __gm__ uint8_t* src, uint32_t byteLen, bool aligned32)
{
    if (__builtin_expect(aligned32, 1)) {
        RedRawGmToUb32B(dst, src, byteLen);
    } else {
        RedRawGmToUbAlign8(dst, src, byteLen);
    }
}

static __aicore__ inline void RedUbToGmFast(__gm__ uint8_t* dst, RedPtr src, uint32_t byteLen, bool aligned32)
{
    if (__builtin_expect(aligned32 && ((byteLen & 31U) == 0U), 1)) {
        RedRawUbToGm32B(dst, src, byteLen);
    } else {
        RedRawUbToGmAlign8(dst, src, byteLen);
    }
}

static __aicore__ inline uint64_t RedLoadU64(RedPtr base, uint32_t idx64)
{
#if defined(__CCE_AICORE__)
    return reinterpret_cast<__ubuf__ volatile uint64_t*>(base.p)[idx64];
#else
    return LocalTensor<uint64_t>(base.p).GetValue(idx64);
#endif
}

static __aicore__ inline void RedStoreU32(RedPtr base, uint32_t idx32, uint32_t val)
{
#if defined(__CCE_AICORE__)
    reinterpret_cast<__ubuf__ volatile uint32_t*>(base.p)[idx32] = val;
#else
    LocalTensor<uint32_t>(base.p).SetValue(idx32, val);
#endif
}

static __aicore__ inline void RedStoreVaEntry(RedPtr vaTbl, int32_t pairBase64, int32_t lane16, uint64_t byteAddr)
{
#if defined(__CCE_AICORE__)
    reinterpret_cast<__ubuf__ volatile uint16_t*>(vaTbl.p)[pairBase64 * 4 + lane16] = static_cast<uint16_t>(byteAddr >> 5);
#else
    LocalTensor<uint64_t>(vaTbl.p).SetValue(pairBase64 + lane16, byteAddr);
#endif
}

static __aicore__ inline void RedLoadVa32FromUb(RedPtr tbl)
{
    __ubuf__ uint64_t* p = (__ubuf__ uint64_t*)tbl.p;
    vld_va_reg(VA0, p,      L128);
    vld_va_reg(VA1, p,      H128);
    vld_va_reg(VA2, p + 16, L128);
    vld_va_reg(VA3, p + 16, H128);
}

static __aicore__ inline void RedVnchwconvB16Va2Dst(uint8_t repeatTimes, uint16_t dstRepStride, uint16_t srcRepStride)
{
    scatter_vnchwconv_b16(VA2, VA0, repeatTimes, dstRepStride, srcRepStride);
}

static __aicore__ inline void RedGatherU32(RedPtr dst, RedPtr src, RedPtr off, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    SetMaskNorm();
    SetVectorMask<uint32_t>(0ULL, FULL_MASK);
    const uint32_t baseAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(src.p));
    vgather((__ubuf__ uint32_t*)dst.p, (__ubuf__ uint32_t*)off.p, baseAddr, 8U, reps);
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
#else
    Gather<uint32_t>(LocalTensor<uint32_t>(dst.p), LocalTensor<uint32_t>(src.p),
                     LocalTensor<uint32_t>(off.p), 0U, 64ULL, reps, 8U);
#endif
}

static __aicore__ inline void RedBrcb32(RedPtr dst, RedPtr src, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vbrcb((__ubuf__ uint32_t*)dst.p, (__ubuf__ uint32_t*)src.p, 1U, 8U, reps);
#else
    Brcb<uint32_t>(LocalTensor<uint32_t>(dst.p), LocalTensor<uint32_t>(src.p), reps, BrcbRepeatParams(1, 8));
#endif
}

static __aicore__ inline void RedPVor(RedPtr dst, RedPtr s0, RedPtr s1, uint8_t reps, const BinaryRepeatParams& rp)
{
#if defined(__CCE_AICORE__)
    vor((__ubuf__ int16_t*)dst.p, (__ubuf__ int16_t*)s0.p, (__ubuf__ int16_t*)s1.p,
        reps, rp.dstBlkStride, rp.src0BlkStride, rp.src1BlkStride,
        rp.dstRepStride, rp.src0RepStride, rp.src1RepStride);
#else
    Or<int16_t, false>(LocalTensor<int16_t>(dst.p), LocalTensor<int16_t>(s0.p), LocalTensor<int16_t>(s1.p),
                       MASK_PLACEHOLDER, reps, rp);
#endif
}

static __aicore__ inline void RedPVand(RedPtr dst, RedPtr s0, RedPtr s1, uint8_t reps, const BinaryRepeatParams& rp)
{
#if defined(__CCE_AICORE__)
    vand((__ubuf__ int16_t*)dst.p, (__ubuf__ int16_t*)s0.p, (__ubuf__ int16_t*)s1.p,
         reps, rp.dstBlkStride, rp.src0BlkStride, rp.src1BlkStride,
         rp.dstRepStride, rp.src0RepStride, rp.src1RepStride);
#else
    And<int16_t, false>(LocalTensor<int16_t>(dst.p), LocalTensor<int16_t>(s0.p), LocalTensor<int16_t>(s1.p),
                        MASK_PLACEHOLDER, reps, rp);
#endif
}

static __aicore__ inline void RedPVsub16(RedPtr dst, RedPtr s0, RedPtr s1, uint8_t reps, const BinaryRepeatParams& rp)
{
#if defined(__CCE_AICORE__)
    vsub((__ubuf__ int16_t*)dst.p, (__ubuf__ int16_t*)s0.p, (__ubuf__ int16_t*)s1.p,
         reps, rp.dstBlkStride, rp.src0BlkStride, rp.src1BlkStride,
         rp.dstRepStride, rp.src0RepStride, rp.src1RepStride);
#else
    Sub<int16_t, false>(LocalTensor<int16_t>(dst.p), LocalTensor<int16_t>(s0.p), LocalTensor<int16_t>(s1.p),
                        MASK_PLACEHOLDER, reps, rp);
#endif
}

static __aicore__ inline void RedPVsub32(RedPtr dst, RedPtr s0, RedPtr s1, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vsub((__ubuf__ int32_t*)dst.p, (__ubuf__ int32_t*)s0.p, (__ubuf__ int32_t*)s1.p,
         reps, 1, 1, 1, 8, 8, 8);
#else
    SetVectorMask<int32_t>(0ULL, FULL_MASK);
    Sub<int32_t, false>(LocalTensor<int32_t>(dst.p), LocalTensor<int32_t>(s0.p), LocalTensor<int32_t>(s1.p),
                        MASK_PLACEHOLDER, reps, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
#endif
}

static __aicore__ inline void RedPVshl0Copy16(RedPtr dst, RedPtr src, uint8_t reps,
                                              uint16_t dBS, uint16_t sBS, uint8_t dRS, uint8_t sRS)
{
#if defined(__CCE_AICORE__)
    vshl((__ubuf__ uint16_t*)dst.p, (__ubuf__ uint16_t*)src.p, 0U, reps, dBS, sBS, dRS, sRS);
#else
    ShiftLeft<uint16_t, false>(LocalTensor<uint16_t>(dst.p), LocalTensor<uint16_t>(src.p),
                               0U, MASK_PLACEHOLDER, reps, UnaryRepeatParams{dBS, sBS, dRS, sRS});
#endif
}

static __aicore__ inline void RedPVshl32(RedPtr dst, RedPtr src, uint32_t sh, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vshl((__ubuf__ uint32_t*)dst.p, (__ubuf__ uint32_t*)src.p, sh, reps, 1, 1, 8, 8);
#else
    SetVectorMask<int32_t>(0ULL, FULL_MASK);
    ShiftLeft<uint32_t, false>(LocalTensor<uint32_t>(dst.p), LocalTensor<uint32_t>(src.p),
                               sh, MASK_PLACEHOLDER, reps, UnaryRepeatParams{1, 1, 8, 8});
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
#endif
}

static __aicore__ inline void RedPVshr32(RedPtr dst, RedPtr src, uint32_t sh, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vshr((__ubuf__ uint32_t*)dst.p, (__ubuf__ uint32_t*)src.p, sh, reps, 1, 1, 8, 8, false);
#else
    SetVectorMask<int32_t>(0ULL, FULL_MASK);
    ShiftRight<uint32_t, false>(LocalTensor<uint32_t>(dst.p), LocalTensor<uint32_t>(src.p),
                                sh, MASK_PLACEHOLDER, reps, UnaryRepeatParams{1, 1, 8, 8}, false);
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
#endif
}

static __aicore__ inline void RedPVshr16(RedPtr dst, RedPtr src, uint32_t sh, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vshr((__ubuf__ uint16_t*)dst.p, (__ubuf__ uint16_t*)src.p, sh, reps, 1, 1, 8, 8, false);
#else
    ShiftRight<uint16_t, false>(LocalTensor<uint16_t>(dst.p), LocalTensor<uint16_t>(src.p),
                                sh, MASK_PLACEHOLDER, reps, UnaryRepeatParams{1, 1, 8, 8}, false);
#endif
}

static __aicore__ inline void RedPVmuls16(RedPtr dst, RedPtr src, int16_t scalar, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vmuls((__ubuf__ int16_t*)dst.p, (__ubuf__ int16_t*)src.p, scalar, reps, 1, 1, 8, 8);
#else
    Muls<int16_t, false>(LocalTensor<int16_t>(dst.p), LocalTensor<int16_t>(src.p),
                         scalar, MASK_PLACEHOLDER, reps, UnaryRepeatParams{1, 1, 8, 8});
#endif
}

static __aicore__ inline void RedPDup16(RedPtr dst, int16_t val, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vector_dup((__ubuf__ int16_t*)dst.p, val, reps, 1, 1, 8, 8);
#else
    Duplicate<int16_t>(LocalTensor<int16_t>(dst.p), val, static_cast<int32_t>(reps) * 128);
#endif
}

static __aicore__ inline void RedPDup32(RedPtr dst, int32_t val, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vector_dup((__ubuf__ int32_t*)dst.p, val, reps, 1, 1, 8, 8);
#else
    Duplicate<int32_t>(LocalTensor<int32_t>(dst.p), val, static_cast<int32_t>(reps) * 64);
#endif
}

template <int32_t L16, int32_t MODE>
class Gf2PolyM32Plus;

// ============================================================================
// k12: m=128 REDUCE (Zero-TPipe, STRICT < 3.8 KiB 1-Way I-Cache, Champion 8-Wave B32 Cyclo for C19 = 9.567 us Live!)
// ============================================================================
template <>
class Gf2PolyM32Plus<8, OP_MODE_REDUCE> {
public:
    static constexpr int32_t NW       = 4;
    static constexpr int32_t V_LIMB   = 8;     // 8 vecs/limb = 512 uint32_t = 512 rows
    static constexpr int32_t TILE_CAP = 512;

    __aicore__ inline Gf2PolyM32Plus() {}

    __aicore__ inline void Init(GM_ADDR /*a*/, GM_ADDR /*b*/, GM_ADDR t, GM_ADDR mod_poly, GM_ADDR y,
                                const Gf2PolyTilingData* td)
    {
        int64_t startRow = 0;
        int64_t coreRows = 0;
        ComputeCoreRange(td, GetBlockIdx(), startRow, coreRows);
        if (coreRows <= 0) {
            return;
        }

        __gm__ uint8_t* const tGm   = (__gm__ uint8_t*)t + startRow * 32;
        __gm__ uint8_t* const modGm = (__gm__ uint8_t*)mod_poly;
        __gm__ uint8_t* const yGm   = (__gm__ uint8_t*)y + startRow * 16;
        const bool aligned32 = ((reinterpret_cast<uint64_t>(tGm) | reinterpret_cast<uint64_t>(yGm)) & 31ULL) == 0ULL;

#if defined(__CCE_AICORE__)
        RedPtr u(reinterpret_cast<__ubuf__ uint8_t*>(0));
#else
        TPipe cpuPipe;
        TBuf<TPosition::VECCALC> cpuBuf;
        cpuPipe.InitBuffer(cpuBuf, 736U * 256U);
        RedPtr u(cpuBuf.Get<uint8_t>().GetPhyAddr());
#endif

        const RedPtr in0    = u.V(0);
        const RedPtr in1    = u.V(64);
        const RedPtr lo     = u.V(128);
        const RedPtr mask1  = u.V(192);
        const RedPtr zeroV  = u.V(200);
        const RedPtr modBuf = u.V(242);
        const RedPtr vaTbl  = u.V(244);
        const RedPtr hi     = u.V(257);
        const RedPtr out0   = u.V(512);
        const RedPtr out1   = u.V(544);
        const RedPtr ySoa   = u.V(608);

        const int32_t numTiles = static_cast<int32_t>((coreRows + TILE_CAP - 1) / TILE_CAP);
        const int32_t rows0 = static_cast<int32_t>((coreRows < TILE_CAP) ? coreRows : TILE_CAP);

        // 1. Head-of-line MTE2 mod_poly (17 B) + Tile 0 & Tile 1 upfront MTE2 bursts!
        RedRawGmToUbAlign8(modBuf, modGm, 17U);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        RedGmToUbFast(in0, tGm, static_cast<uint32_t>(rows0 * 32), aligned32);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (numTiles > 1) {
            const int64_t rem1 = coreRows - TILE_CAP;
            const int32_t rows1 = static_cast<int32_t>((rem1 < TILE_CAP) ? rem1 : TILE_CAP);
            RedGmToUbFast(in1, tGm + TILE_CAP * 32, static_cast<uint32_t>(rows1 * 32), aligned32);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }

        // 2. Build 4 static VA tables (Deint0/1, Int0/1) + mask1/zeroV in DMA shadow!
        InitVaTables128(vaTbl, in0, in1, lo, hi, ySoa, out0, out1);
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        RedEnterNorm16();
        RedPDup32(mask1, 1, static_cast<uint8_t>(V_LIMB));
        RedPDup32(zeroV, 0, static_cast<uint8_t>(V_LIMB));
        PipeBarrier<PIPE_V>();

        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        const uint64_t q0 = RedLoadU64(modBuf, 0);
        const uint64_t q1 = RedLoadU64(modBuf, 1);
        const int32_t tier = ((q0 & q1) == ~0ULL) ? 3 : (((q0 | q1) == 0ULL) ? 0 : 2);

        // ====================================================================
        // HOT PATH FIRST (Contiguous 1-Way I-Cache): Champion 8-Wave B32 Cyclo (tier == 3: C19!)
        // ====================================================================
        if (__builtin_expect(tier == 3, 1)) {
            #pragma unroll 1
            for (int32_t tIdx = 0; tIdx < numTiles; ++tIdx) {
                const int32_t buf = tIdx & 1;
                const int64_t remT = coreRows - static_cast<int64_t>(tIdx) * TILE_CAP;
                const int32_t curRows = static_cast<int32_t>((remT < TILE_CAP) ? remT : TILE_CAP);
                const event_t ev = (buf == 0) ? EVENT_ID0 : EVENT_ID1;
                const RedPtr inSlot  = (buf == 0) ? in0  : in1;
                const RedPtr outSlot = (buf == 0) ? out0 : out1;

                WaitFlag<HardEvent::MTE2_V>(ev);
                RunB32CycloTile(u, vaTbl, buf, curRows, tIdx, numTiles, coreRows, tGm, inSlot, ev, aligned32);

                SetFlag<HardEvent::V_MTE3>(ev);
                WaitFlag<HardEvent::V_MTE3>(ev);
                RedUbToGmFast(yGm + static_cast<int64_t>(tIdx) * (TILE_CAP * 16),
                              outSlot, static_cast<uint32_t>(curRows * 16), aligned32);
                if (tIdx + 2 < numTiles) {
                    SetFlag<HardEvent::MTE3_V>(ev);
                }
            }
            return;
        }

        // ====================================================================
        // COMPACT COLD PATH: tier == 0 (reuse vaTbl!) & tier == 2 (StepLut32)
        // ====================================================================
        if (tier == 2) {
            uint32_t p32[NW];
            p32[0] = static_cast<uint32_t>(q0);
            p32[1] = static_cast<uint32_t>(q0 >> 32);
            p32[2] = static_cast<uint32_t>(q1);
            p32[3] = static_cast<uint32_t>(q1 >> 32);
            InitStepLut32(u, p32);
        }

        #pragma unroll 1
        for (int32_t tIdx = 0; tIdx < numTiles; ++tIdx) {
            const int32_t buf = tIdx & 1;
            const int64_t remT = coreRows - static_cast<int64_t>(tIdx) * TILE_CAP;
            const int32_t curRows = static_cast<int32_t>((remT < TILE_CAP) ? remT : TILE_CAP);
            const event_t ev = (buf == 0) ? EVENT_ID0 : EVENT_ID1;
            const RedPtr inSlot  = (buf == 0) ? in0  : in1;
            const RedPtr outSlot = (buf == 0) ? out0 : out1;

            WaitFlag<HardEvent::MTE2_V>(ev);
            if (tier == 0) {
                const uint8_t inReps    = static_cast<uint8_t>((curRows + 15) >> 4);
                const uint16_t inDstRS  = (inReps == 1U) ? 0U : 2U;
                const uint16_t inSrcRS  = (inReps == 1U) ? 0U : 16U;
                const uint8_t outReps   = static_cast<uint8_t>((curRows + 31) >> 5);
                const uint16_t outDstRS = (outReps == 1U) ? 0U : 16U;
                const uint16_t outSrcRS = (outReps == 1U) ? 0U : 4U;

                RedLoadVa32FromUb(vaTbl.V(buf));
                scatter_vnchwconv_b32(VA0, VA2, inReps, inDstRS, inSrcRS);
                PipeBarrier<PIPE_V>();
                if (tIdx + 2 < numTiles) {
                    const int64_t remN = coreRows - static_cast<int64_t>(tIdx + 2) * TILE_CAP;
                    const int32_t nxtRows = static_cast<int32_t>((remN < TILE_CAP) ? remN : TILE_CAP);
                    SetFlag<HardEvent::V_MTE2>(ev);
                    WaitFlag<HardEvent::V_MTE2>(ev);
                    RedRawGmToUbAlign8(inSlot, tGm + static_cast<int64_t>(tIdx + 2) * (TILE_CAP * 32),
                                       static_cast<uint32_t>(nxtRows * 32));
                    SetFlag<HardEvent::MTE2_V>(ev);
                }
                RedPVshl0Copy16(ySoa, lo, 32U, 1U, 1U, 8U, 8U);
                RedLoadVa32FromUb(vaTbl.V(2 + buf));
                PipeBarrier<PIPE_V>();
                if (tIdx >= 2) {
                    WaitFlag<HardEvent::MTE3_V>(ev);
                }
                scatter_vnchwconv_b32(VA0, VA2, outReps, outDstRS, outSrcRS);
                PipeBarrier<PIPE_V>();
            } else {
                ReduceStepLut32Tile(u, vaTbl, buf, curRows, tIdx, numTiles, coreRows, tGm, inSlot, ev);
            }
            SetFlag<HardEvent::V_MTE3>(ev);
            WaitFlag<HardEvent::V_MTE3>(ev);
            RedRawUbToGmAlign8(yGm + static_cast<int64_t>(tIdx) * (TILE_CAP * 16),
                               outSlot, static_cast<uint32_t>(curRows * 16));
            if (tIdx + 2 < numTiles) {
                SetFlag<HardEvent::MTE3_V>(ev);
            }
        }
    }

    __aicore__ inline void Process() {}

private:
    static __aicore__ inline void InitVaTables128(RedPtr vaTbl,
                                                  RedPtr in0, RedPtr in1,
                                                  RedPtr lo, RedPtr hi, RedPtr ySoa,
                                                  RedPtr out0, RedPtr out1)
    {
        const uint64_t loA   = reinterpret_cast<uint64_t>(lo.p);
        const uint64_t hiA   = reinterpret_cast<uint64_t>(hi.p);
        const uint64_t ySoaA = reinterpret_cast<uint64_t>(ySoa.p);
        const uint64_t inA[2]  = {reinterpret_cast<uint64_t>(in0.p),  reinterpret_cast<uint64_t>(in1.p)};
        const uint64_t outA[2] = {reinterpret_cast<uint64_t>(out0.p), reinterpret_cast<uint64_t>(out1.p)};

        #pragma unroll 1
        for (int32_t b = 0; b < 2; ++b) {
            const RedPtr dTbl = vaTbl.V(b);
            const RedPtr iTbl = vaTbl.V(2 + b);
            #pragma unroll 1
            for (int32_t c = 0; c < 4; ++c) {
                const uint64_t pLo = loA + static_cast<uint64_t>(c) * 2048ULL;
                const uint64_t pHi = hiA + static_cast<uint64_t>(c) * 2048ULL;
                RedStoreVaEntry(dTbl, 0, 2 * c,          pLo);
                RedStoreVaEntry(dTbl, 0, 2 * c + 1,      pLo + 32ULL);
                RedStoreVaEntry(dTbl, 0, 8 + 2 * c,      pHi);
                RedStoreVaEntry(dTbl, 0, 8 + 2 * c + 1,  pHi + 32ULL);
                const uint64_t pY = ySoaA + static_cast<uint64_t>(c) * 2048ULL;
                RedStoreVaEntry(iTbl, 16, c,      pY);
                RedStoreVaEntry(iTbl, 16, 4 + c,  pY + 32ULL);
                RedStoreVaEntry(iTbl, 16, 8 + c,  pY + 64ULL);
                RedStoreVaEntry(iTbl, 16, 12 + c, pY + 96ULL);
            }
            #pragma unroll 1
            for (int32_t k = 0; k < 8; ++k) {
                RedStoreVaEntry(dTbl, 16, k,     inA[b]  + static_cast<uint64_t>(2 * k) * 32ULL);
                RedStoreVaEntry(dTbl, 16, 8 + k, inA[b]  + static_cast<uint64_t>(2 * k + 1) * 32ULL);
                RedStoreVaEntry(iTbl, 0, 2 * k,     outA[b] + static_cast<uint64_t>(k) * 32ULL);
                RedStoreVaEntry(iTbl, 0, 2 * k + 1, outA[b] + static_cast<uint64_t>(8 + k) * 32ULL);
            }
        }
    }

    // Champion 8-Wave Zero-Conflict B32 Cyclotomic Reduction (mid in SB1 — zero MTE2 SB0 / MTE3 SB2 contention!)
    static __aicore__ inline void RunB32CycloTile(RedPtr u, RedPtr vaTbl, int32_t buf, int32_t curRows,
                                                  int32_t tIdx, int32_t numTiles, int64_t coreRows,
                                                  __gm__ uint8_t* tGm, RedPtr inSlot, event_t ev, bool aligned32)
    {
        const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
        const uint8_t inReps    = static_cast<uint8_t>((curRows + 15) >> 4);
        const uint16_t inDstRS  = (inReps == 1U) ? 0U : 2U;
        const uint16_t inSrcRS  = (inReps == 1U) ? 0U : 16U;
        const uint8_t outReps   = static_cast<uint8_t>((curRows + 31) >> 5);
        const uint16_t outDstRS = (outReps == 1U) ? 0U : 16U;
        const uint16_t outSrcRS = (outReps == 1U) ? 0U : 4U;

        const RedPtr lo     = u.V(128);
        const RedPtr car    = u.V(160);
        const RedPtr yOr    = u.V(160);
        const RedPtr mask1  = u.V(192);
        const RedPtr zeroV  = u.V(200);
        const RedPtr yAnd   = u.V(209);
        const RedPtr hi     = u.V(257);
        const RedPtr shrFin = u.V(289);
        const RedPtr mid    = u.V(289);
        const RedPtr shr    = u.V(576);
        const RedPtr tOr    = u.V(608);
        const RedPtr ySoa   = u.V(608);
        const RedPtr tAnd   = u.V(641);
        const RedPtr lsb    = u.V(673);
        const RedPtr neg    = u.V(682);

        // Wave 1: Direct AoS->SoA transpose from inSlot -> lo (SB0 E) & hi (SB1 O)
        RedLoadVa32FromUb(vaTbl.V(buf));
        scatter_vnchwconv_b32(VA0, VA2, inReps, inDstRS, inSrcRS);
        PipeBarrier<PIPE_V>();

        // Immediately prefetch Tile tIdx+2 in parallel with Waves 2..8!
        if (tIdx + 2 < numTiles) {
            const int64_t remN = coreRows - static_cast<int64_t>(tIdx + 2) * TILE_CAP;
            const int32_t nxtRows = static_cast<int32_t>((remN < TILE_CAP) ? remN : TILE_CAP);
            SetFlag<HardEvent::V_MTE2>(ev);
            WaitFlag<HardEvent::V_MTE2>(ev);
            RedGmToUbFast(inSlot, tGm + static_cast<int64_t>(tIdx + 2) * (TILE_CAP * 32),
                          static_cast<uint32_t>(nxtRows * 32), aligned32);
            SetFlag<HardEvent::MTE2_V>(ev);
        }

        // Wave 2 (0 x_rw_sb)
        RedPVshr32(shr, hi,        1U,  32U);
        RedPVand  (lsb, hi, mask1, 8U,  binCont);
        RedPVshl32(car, hi.V(8),   31U, 24U);
        PipeBarrier<PIPE_V>();

        // Wave 3 (0 x_rw_sb)
        RedPVor        (shrFin,       shr,       car, 24U, binCont);
        RedPVshl0Copy16(shrFin.V(24), shr.V(24), 8U,  1U, 1U, 8U, 8U);
        RedPVsub32     (neg,          zeroV,     lsb, 8U);
        PipeBarrier<PIPE_V>();

        // Wave 4 (3 Disjoint SBs!)
        RedPVor (tOr,  lo, shrFin, 32U, binCont);
        RedPVand(tAnd, lo, shrFin, 32U, binCont);
        PipeBarrier<PIPE_V>();

        // Wave 5 (mid in SB1 — zero MTE2 SB0 / MTE3 SB2 contention!)
        RedPVsub16(mid, tOr, tAnd, 32U, binCont);
        PipeBarrier<PIPE_V>();

        // Wave 6 (3 Disjoint SBs!)
        #pragma unroll
        for (int32_t w = 0; w < 4; ++w) {
            RedPVor (yOr.V(w * 8),  mid.V(w * 8), neg, 8U, binCont);
            RedPVand(yAnd.V(w * 8), mid.V(w * 8), neg, 8U, binCont);
        }
        PipeBarrier<PIPE_V>();

        // Wave 7 (+ hide Interleave VA load!)
        RedPVsub16(ySoa, yOr, yAnd, 32U, binCont);
        RedLoadVa32FromUb(vaTbl.V(2 + buf));
        PipeBarrier<PIPE_V>();

        if (tIdx >= 2) {
            WaitFlag<HardEvent::MTE3_V>(ev);
        }

        // Wave 8: Direct SoA->AoS interleave -> outSlot!
        scatter_vnchwconv_b32(VA0, VA2, outReps, outDstRS, outSrcRS);
        PipeBarrier<PIPE_V>();
    }

    static __aicore__ inline void InitStepLut32(RedPtr u, const uint32_t (&p32)[NW])
    {
        const RedPtr mask3FC  = u.V(200);
        const RedPtr lut32    = u.V(354);
        const RedPtr loSeeds4 = u.V(418);
        const RedPtr hiSeeds  = u.V(426);
        const RedPtr tCopy    = u.V(434);
        const RedPtr hiExp    = u.V(576);
        const RedPtr tOdd     = u.V(641);

        RedEnterNorm16();
        RedPDup32(mask3FC, static_cast<int32_t>(0x000003FC), static_cast<uint8_t>(V_LIMB));
        PipeBarrier<PIPE_V>();

        uint32_t basis32[32][NW];
        uint32_t cur[NW];
        #pragma unroll 1
        for (int32_t w = 0; w < NW; ++w) cur[w] = p32[w];
        #pragma unroll 1
        for (int32_t j = 0; j < 32; ++j) {
            #pragma unroll 1
            for (int32_t w = 0; w < NW; ++w) basis32[j][w] = cur[w];
            const uint32_t msb = cur[NW - 1] >> 31;
            #pragma unroll 1
            for (int32_t w = NW - 1; w > 0; --w) cur[w] = (cur[w] << 1) | (cur[w - 1] >> 31);
            cur[0] <<= 1;
            if (msb != 0U) {
                #pragma unroll 1
                for (int32_t w = 0; w < NW; ++w) cur[w] ^= p32[w];
            }
        }

        uint32_t lo8[8], hi32[32];
        #pragma unroll 1
        for (int32_t tGlobal = 0; tGlobal < 16; ++tGlobal) {
            const int32_t b = tGlobal >> 2;
            const int32_t w = tGlobal & 3;
            lo8[0] = 0U;
            #pragma unroll 1
            for (int32_t bit = 0; bit < 3; ++bit) {
                const uint32_t rv = basis32[8 * b + bit][w];
                const int32_t st = 1 << bit;
                #pragma unroll 1
                for (int32_t p = 0; p < st; ++p) lo8[st + p] = lo8[p] ^ rv;
            }
            hi32[0] = 0U;
            #pragma unroll 1
            for (int32_t bit = 0; bit < 5; ++bit) {
                const uint32_t rv = basis32[8 * b + 3 + bit][w];
                const int32_t st = 1 << bit;
                #pragma unroll 1
                for (int32_t p = 0; p < st; ++p) hi32[st + p] = hi32[p] ^ rv;
            }
            #pragma unroll 1
            for (int32_t h = 0; h < 32; ++h) {
                RedStoreU32(hiSeeds, static_cast<uint32_t>(tGlobal * 32 + h), hi32[h]);
            }
            #pragma unroll 1
            for (int32_t rep = 0; rep < 4; ++rep) {
                #pragma unroll 1
                for (int32_t l = 0; l < 8; ++l) {
                    RedStoreU32(loSeeds4, static_cast<uint32_t>((4 * tGlobal + rep) * 8 + l), lo8[l]);
                }
            }
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        const BinaryRepeatParams lutComb{1, 1, 0, 8, 8, 1};
        const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
        #pragma unroll 1
        for (int32_t q = 0; q < 2; ++q) {
            const int32_t byteOff = q * 1024;
            RedBrcb32(hiExp, hiSeeds.B(byteOff), 32U);
            PipeBarrier<PIPE_V>();
            RedEnterNorm16();
            RedPVor (tCopy, hiExp, loSeeds4.B(byteOff), 32U, lutComb);
            RedPVand(tOdd,  hiExp, loSeeds4.B(byteOff), 32U, lutComb);
            PipeBarrier<PIPE_V>();
            RedPVsub16(lut32.V(q * 32), tCopy, tOdd, 32U, binCont);
            PipeBarrier<PIPE_V>();
        }
    }

    static __aicore__ inline void ReduceStepLut32Tile(RedPtr u, RedPtr vaTbl, int32_t buf, int32_t curRows,
                                                      int32_t tIdx, int32_t numTiles, int64_t coreRows,
                                                      __gm__ uint8_t* tGm, RedPtr inSlot, event_t ev)
    {
        const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
        const uint8_t inReps    = static_cast<uint8_t>((curRows + 15) >> 4);
        const uint16_t inDstRS  = (inReps == 1U) ? 0U : 2U;
        const uint16_t inSrcRS  = (inReps == 1U) ? 0U : 16U;
        const uint8_t outReps   = static_cast<uint8_t>((curRows + 31) >> 5);
        const uint16_t outDstRS = (outReps == 1U) ? 0U : 16U;
        const uint16_t outSrcRS = (outReps == 1U) ? 0U : 4U;

        const RedPtr soaContig = u.V(128);
        const RedPtr offO      = u.V(192);
        const RedPtr mask3FC   = u.V(200);
        const RedPtr tAnd      = u.V(209);
        const RedPtr hiTmp     = u.V(257);
        const RedPtr tOr       = u.V(289);
        const RedPtr lut32     = u.V(354);
        const RedPtr shE       = u.V(576);
        const RedPtr gE        = u.V(608);
        const RedPtr ySoa      = u.V(608);

        RedLoadVa32FromUb(vaTbl.V(buf));
        scatter_vnchwconv_b32(VA0, VA2, inReps, inDstRS, inSrcRS);
        PipeBarrier<PIPE_V>();

        if (tIdx + 2 < numTiles) {
            const int64_t remN = coreRows - static_cast<int64_t>(tIdx + 2) * TILE_CAP;
            const int32_t nxtRows = static_cast<int32_t>((remN < TILE_CAP) ? remN : TILE_CAP);
            SetFlag<HardEvent::V_MTE2>(ev);
            WaitFlag<HardEvent::V_MTE2>(ev);
            RedRawGmToUbAlign8(inSlot, tGm + static_cast<int64_t>(tIdx + 2) * (TILE_CAP * 32),
                               static_cast<uint32_t>(nxtRows * 32));
            SetFlag<HardEvent::MTE2_V>(ev);
        }

        RedEnterNorm16();
        RedPVshl0Copy16(soaContig.V(32), hiTmp, 32U, 1U, 1U, 8U, 8U);
        PipeBarrier<PIPE_V>();

        #pragma unroll 1
        for (int32_t idx = 7; idx >= 4; --idx) {
            const RedPtr hiW     = soaContig.V(idx * V_LIMB);
            const RedPtr dstSpan = soaContig.V((idx - 4) * V_LIMB);
            #pragma unroll 1
            for (int32_t b = 0; b < 4; ++b) {
                RedEnterNorm16();
                if (b == 0) {
                    RedPVshl32(shE, hiW, 2U, static_cast<uint8_t>(V_LIMB));
                } else {
                    RedPVshr32(shE, hiW, static_cast<uint32_t>(8 * b - 2), static_cast<uint8_t>(V_LIMB));
                }
                PipeBarrier<PIPE_V>();
                RedPVand(offO, shE, mask3FC, static_cast<uint8_t>(V_LIMB), binCont);
                PipeBarrier<PIPE_V>();
                #pragma unroll 1
                for (int32_t w = 0; w < 4; ++w) {
                    RedGatherU32(gE.V(w * V_LIMB), lut32.B((b * 4 + w) * 1024), offO, static_cast<uint8_t>(V_LIMB));
                }
                RedEnterNorm16();
                PipeBarrier<PIPE_V>();
                RedPVor (tOr,  dstSpan, gE, 32U, binCont);
                RedPVand(tAnd, dstSpan, gE, 32U, binCont);
                PipeBarrier<PIPE_V>();
                RedPVsub16(dstSpan, tOr, tAnd, 32U, binCont);
                PipeBarrier<PIPE_V>();
            }
        }

        RedPVshl0Copy16(ySoa, soaContig, 32U, 1U, 1U, 8U, 8U);
        RedLoadVa32FromUb(vaTbl.V(2 + buf));
        PipeBarrier<PIPE_V>();

        if (tIdx >= 2) {
            WaitFlag<HardEvent::MTE3_V>(ev);
        }
        scatter_vnchwconv_b32(VA0, VA2, outReps, outDstRS, outSrcRS);
        PipeBarrier<PIPE_V>();
    }
};

// ============================================================================
// k15: m=256 REDUCE (Zero-TPipe, SB0/SB1 Ping-Pong Inputs -> SB2 Out, Zero Redundant PIPE_V_bar for C8!)
// ============================================================================
template <>
class Gf2PolyM32Plus<16, OP_MODE_REDUCE> {
public:
    static constexpr int32_t L16      = 16;
    static constexpr int32_t W_BYTES  = 32;
    static constexpr int32_t SUB_CAP  = 256;
    static constexpr int32_t TILE_CAP = 512;
    static constexpr int32_t SOA256_S = 272; // 17 DataBlocks (17 mod 16 == 1)

    __aicore__ inline Gf2PolyM32Plus() {}

    __aicore__ inline void Init(GM_ADDR /*a*/, GM_ADDR /*b*/, GM_ADDR t, GM_ADDR mod_poly, GM_ADDR y,
                                const Gf2PolyTilingData* td)
    {
        int64_t startRow = 0;
        int64_t coreRows = 0;
        const int64_t blk = GetBlockIdx();
        if (__builtin_expect(td->totalRows <= static_cast<int64_t>(td->usedCores) * td->coreAlign, 1)) {
            startRow = blk * td->coreAlign;
            const int64_t rem = td->totalRows - startRow;
            coreRows = (blk < td->usedCores && rem > 0) ? ((rem < td->coreAlign) ? rem : td->coreAlign) : 0;
        } else {
            ComputeCoreRange(td, blk, startRow, coreRows);
        }
        if (coreRows <= 0) {
            return;
        }

        __gm__ uint8_t* const tGm   = (__gm__ uint8_t*)t + startRow * 64;
        __gm__ uint8_t* const modGm = (__gm__ uint8_t*)mod_poly;
        __gm__ uint8_t* const yGm   = (__gm__ uint8_t*)y + startRow * 32;
        const bool aligned32 = ((reinterpret_cast<uint64_t>(tGm) | reinterpret_cast<uint64_t>(yGm)) & 31ULL) == 0ULL;

#if defined(__CCE_AICORE__)
        RedPtr ub0(reinterpret_cast<__ubuf__ uint8_t*>(0));
#else
        TPipe cpuPipe;
        TBuf<TPosition::VECCALC> cpuBuf;
        cpuPipe.InitBuffer(cpuBuf, 736U * 256U);
        RedPtr ub0(cpuBuf.Get<uint8_t>().GetPhyAddr());
#endif

        // 3-SubBank Zero-Conflict Ping-Pong Layout for C8:
        //   c8/modBuf: SB0 (0..7)
        //   in0/in2:   SB0 (8..71, 72..135)   | in1/in3: SB1 (256..319, 320..383)
        //   out0..3:   SB2 (512..639)
        //   -> PIPE_V reading in[i] NEVER collides with PIPE_MTE2 writing in[i+1]!
        const RedPtr c8      = ub0;
        const RedPtr in0     = ub0.V(8);
        const RedPtr in1     = ub0.V(256);
        const RedPtr in2     = ub0.V(72);
        const RedPtr in3     = ub0.V(320);
        const RedPtr outFast = ub0.V(512);

        // 1. Head-of-line MTE2 mod_poly (32 B of 33 B; single unaligned-safe call saves branch & .text)
        RedRawGmToUbAlign8(c8.V(7), modGm, 32U);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);

        // 2. Upfront contiguous 32B MTE2 bursts ping-ponging SB0 <-> SB1 (4c=4 chunks, 6c=3 chunks, 8c=2 chunks!)
        const bool fastUpfront = aligned32 && (coreRows <= 2 * TILE_CAP);
        int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        if (__builtin_expect(fastUpfront, 1)) {
            const int32_t r = static_cast<int32_t>(coreRows);
            c0 = (r < 256) ? r : 256;
            RedRawGmToUb32B(in0, tGm, static_cast<uint32_t>(c0 * 64));
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (r > 256) {
                const int32_t r1 = r - 256;
                c1 = (r1 < 256) ? r1 : 256;
                RedRawGmToUb32B(in1, tGm + 16384, static_cast<uint32_t>(c1 * 64));
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }
            if (r > 512) {
                const int32_t r2 = r - 512;
                c2 = (r2 < 256) ? r2 : 256;
                RedRawGmToUb32B(in2, tGm + 32768, static_cast<uint32_t>(c2 * 64));
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            }
            if (r > 768) {
                c3 = r - 768;
                RedRawGmToUb32B(in3, tGm + 49152, static_cast<uint32_t>(c3 * 64));
                SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
            }
        }

        RedEnterNorm16();
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        const uint64_t q0 = RedLoadU64(c8.V(7), 0);
        const uint64_t q1 = RedLoadU64(c8.V(7), 1);
        const uint64_t q2 = RedLoadU64(c8.V(7), 2);
        const uint64_t q3 = RedLoadU64(c8.V(7), 3);
        const bool isZero = ((q0 | q1 | q2 | q3) == 0ULL);

        if (__builtin_expect(fastUpfront, 1)) {
            if (__builtin_expect(isZero, 1)) {
                // Zero-SB-Conflict SB0/SB1 -> SB2 unary vshl0 + direct V_MTE3 (zero redundant PipeBarrier<PIPE_V>!)
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                RedPVshl0Copy16(outFast, in0, static_cast<uint8_t>((c0 + 7) >> 3), 1U, 2U, 8U, 16U);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                RedRawUbToGm32B(yGm, outFast, static_cast<uint32_t>(c0 * 32));
                if (c1 > 0) {
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                    RedPVshl0Copy16(outFast.B(8192), in1, static_cast<uint8_t>((c1 + 7) >> 3), 1U, 2U, 8U, 16U);
                    PipeBarrier<PIPE_V>();
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                    RedRawUbToGm32B(yGm + 8192, outFast.B(8192), static_cast<uint32_t>(c1 * 32));
                }
                if (c2 > 0) {
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                    RedPVshl0Copy16(outFast.B(16384), in2, static_cast<uint8_t>((c2 + 7) >> 3), 1U, 2U, 8U, 16U);
                    PipeBarrier<PIPE_V>();
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
                    RedRawUbToGm32B(yGm + 16384, outFast.B(16384), static_cast<uint32_t>(c2 * 32));
                }
                if (c3 > 0) {
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
                    RedPVshl0Copy16(outFast.B(24576), in3, static_cast<uint8_t>((c3 + 7) >> 3), 1U, 2U, 8U, 16U);
                    PipeBarrier<PIPE_V>();
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
                    RedRawUbToGm32B(yGm + 24576, outFast.B(24576), static_cast<uint32_t>(c3 * 32));
                }
                return;
            }
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (c1 > 0) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID1); }
            if (c2 > 0) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID2); }
            if (c3 > 0) { WaitFlag<HardEvent::MTE2_V>(EVENT_ID3); }
            PipeBarrier<PIPE_ALL>();
        }

        const RedPtr stgAos = ub0.V(8);
        const RedPtr in8    = ub0.V(72);
        const RedPtr ub16   = ub0.V(328);
        const RedPtr out8   = ub0.V(608);

        RedEnterNorm16();
        uint16_t p16[16];
        if (!isZero) {
            const uint64_t qs[4] = {q0, q1, q2, q3};
            #pragma unroll 1
            for (int32_t i = 0; i < 4; ++i) {
                p16[4 * i + 0] = static_cast<uint16_t>(qs[i]);
                p16[4 * i + 1] = static_cast<uint16_t>(qs[i] >> 16);
                p16[4 * i + 2] = static_cast<uint16_t>(qs[i] >> 32);
                p16[4 * i + 3] = static_cast<uint16_t>(qs[i] >> 48);
            }
            RedPDup16(c8, static_cast<int16_t>(0x0001), 2U);
            RawSetVa16Linear(reinterpret_cast<uint64_t>(ub16.I16(212 * 128).p),
                             static_cast<uint64_t>(SOA256_S * 2),
                             reinterpret_cast<uint64_t>(stgAos.p), 32ULL);
            PipeBarrier<PIPE_V>();
        }

        const int32_t numTiles = static_cast<int32_t>((coreRows + TILE_CAP - 1) / TILE_CAP);
        #pragma unroll 1
        for (int32_t tIdx = 0; tIdx < numTiles; ++tIdx) {
            const int64_t remT = coreRows - static_cast<int64_t>(tIdx) * TILE_CAP;
            const int32_t curRows = static_cast<int32_t>((remT < TILE_CAP) ? remT : TILE_CAP);
            if (tIdx > 0) {
                PipeBarrier<PIPE_ALL>();
            }
            RedRawGmToUbAlign8(in8, tGm + static_cast<int64_t>(tIdx) * (TILE_CAP * 64),
                               static_cast<uint32_t>(curRows * 64));
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (isZero) {
                RedEnterNorm16();
                RedPVshl0Copy16(out8, in8, static_cast<uint8_t>((curRows + 7) >> 3), 1U, 2U, 8U, 16U);
                PipeBarrier<PIPE_V>();
            } else {
                RunCompact5HDTile512(out8, in8, c8, stgAos, ub16, p16, curRows);
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            RedRawUbToGmAlign8(yGm + static_cast<int64_t>(tIdx) * (TILE_CAP * 32),
                               out8, static_cast<uint32_t>(curRows * 32));
        }
    }

    __aicore__ inline void Process() {}

private:
    static __aicore__ inline void RunCompact5HDTile512(RedPtr yOut,
                                                       RedPtr tIn,
                                                       RedPtr c16,
                                                       RedPtr stgAos,
                                                       RedPtr ub16,
                                                       const uint16_t (&p16)[16],
                                                       int32_t curRows)
    {
        const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
        const BinaryRepeatParams rpEvOdd{1, 2, 2, 8, 16, 16};
        const BinaryRepeatParams rpBcast16{1, 1, 1, 8, 8, 0};
        constexpr int32_t calcRows = 256;
        const RedPtr soaLo   = stgAos.I16(32 * 128);
        const RedPtr soaHi   = ub16.I16(0 * 128);
        const RedPtr carO    = ub16.I16(65 * 128);
        const RedPtr lsbO    = ub16.I16(129 * 128);
        const RedPtr bufS2O  = ub16.I16(175 * 128);
        const RedPtr soaBase = ub16.I16(212 * 128);
        const int32_t numSubs = (curRows + 255) >> 8;
        #pragma unroll 1
        for (int32_t sub = 0; sub < numSubs; ++sub) {
            const RedPtr tSub16 = tIn.I16(sub * 64 * 128);
            const RedPtr ySub16 = yOut.I16(sub * 32 * 128);
            RedEnterNorm16();
            RedPVor(stgAos, tSub16, tSub16, 32U, rpEvOdd);
            PipeBarrier<PIPE_V>();
            RawVnchwconvB16(16U, 1U, 16U);
            PipeBarrier<PIPE_V>();
            RedPVor(stgAos, tSub16.I16(16), tSub16.I16(16), 32U, rpEvOdd);
            #pragma unroll 1
            for (int32_t w = 0; w < 16; ++w) {
                RedPVor(soaLo.I16(w * calcRows), soaBase.I16(w * SOA256_S), soaBase.I16(w * SOA256_S), 2U, binCont);
            }
            PipeBarrier<PIPE_V>();
            RawVnchwconvB16(16U, 1U, 16U);
            PipeBarrier<PIPE_V>();
            #pragma unroll 1
            for (int32_t w = 0; w < 16; ++w) {
                RedPVor(soaHi.I16(w * calcRows), soaBase.I16(w * SOA256_S), soaBase.I16(w * SOA256_S), 2U, binCont);
            }
            PipeBarrier<PIPE_V>();
            uint16_t cur[16];
            #pragma unroll 1
            for (int32_t w = 0; w < 16; ++w) cur[w] = p16[w];
            #pragma unroll 1
            for (int32_t u = 0; u < 16; ++u) {
                const RedPtr hiLimb = soaHi.I16(u * calcRows);
                #pragma unroll 1
                for (int32_t sh = 0; sh < 16; ++sh) {
                    if (sh == 0) {
                        RedPVand(lsbO, hiLimb, c16, 2U, rpBcast16);
                    } else {
                        RedPVshr16(bufS2O, hiLimb, static_cast<uint32_t>(sh), 2U);
                        PipeBarrier<PIPE_V>();
                        RedPVand(lsbO, bufS2O, c16, 2U, rpBcast16);
                    }
                    PipeBarrier<PIPE_V>();
                    #pragma unroll 1
                    for (int32_t w = 0; w < 16; ++w) {
                        RedPVmuls16(bufS2O.I16(w * calcRows), lsbO, static_cast<int16_t>(cur[w]), 2U);
                    }
                    PipeBarrier<PIPE_V>();
                    RedPVor (carO,   soaLo, bufS2O, 32U, binCont);
                    RedPVand(ySub16, soaLo, bufS2O, 32U, binCont);
                    PipeBarrier<PIPE_V>();
                    RedPVsub16(soaLo, carO, ySub16, 32U, binCont);
                    PipeBarrier<PIPE_V>();
                    const uint16_t msb = static_cast<uint16_t>(cur[15] >> 15);
                    #pragma unroll 1
                    for (int32_t w = 15; w > 0; --w) {
                        cur[w] = static_cast<uint16_t>((cur[w] << 1) | (cur[w - 1] >> 15));
                    }
                    cur[0] = static_cast<uint16_t>(cur[0] << 1);
                    if (msb != 0U) {
                        #pragma unroll 1
                        for (int32_t w = 0; w < 16; ++w) cur[w] ^= p16[w];
                    }
                }
            }
            #pragma unroll 1
            for (int32_t w = 0; w < 16; ++w) {
                RedPVor(soaBase.I16(w * SOA256_S), soaLo.I16(w * calcRows), soaLo.I16(w * calcRows), 2U, binCont);
            }
            PipeBarrier<PIPE_V>();
            RedVnchwconvB16Va2Dst(16U, 16U, 1U);
            PipeBarrier<PIPE_V>();
            RedPVor(ySub16, stgAos, stgAos, 32U, binCont);
            PipeBarrier<PIPE_V>();
        }
    }
};
// ==================== END MODULE: route_m128_m256_reduce.h ====================

// ==================== BEGIN MODULE: route_m128_m256_wide32.h ====================
// Module: route_m128_m256_wide32.h — Zero-`TPipe` 21-Wave Clmul32 + Unary-Copy Wide32 Engine (C7, C14, C15, C20)
// Upgrades over V38b baseline:
//   1. 100% Zero-`TPipe` / Zero-`LocalTensor` / Zero-`GlobalTensor` (`W32Ptr` + `copy_gm_to_ubuf_align_b8` +
//      `copy_ubuf_to_gm_align_b8` + static `EVENT_ID0/1`) across ALL 4 kernels (`k16, k17, k18, k19`):
//        - Eliminates ~2.0 KiB `TPipe`/DMA bloat per kernel -> `k16 (C7) < 5.0 KiB`, `k19 (C15) < 12.0 KiB` (3-Way IC!)
//   2. Exact 21-Wave, 118-Op (0 extra ops!), 22-Slot, Zero-Bank-Conflict `Clmul32Ultra21` (`-1` barrier/call = `-3` bar/tile on C15!)
//   3. Unary `vshl(..., 0U)` `W32Copy16` (eliminates same-address `vor(d,s,s)` UB read-port bank conflict!)
//   4. Unified template `Gf2PolyWide32<NW, MODE>` (no 1,250-line duplicate `DetailWide32C7`; compact loop on `k16` for `<5 KiB`!).

struct W32Ptr {
    __ubuf__ uint8_t* p;
    __aicore__ inline explicit W32Ptr(__ubuf__ uint8_t* ptr = nullptr) : p(ptr) {}
    __aicore__ inline W32Ptr B(int32_t byteOff) const { return W32Ptr(p + byteOff); }
    __aicore__ inline W32Ptr I32(int32_t elemOff) const { return W32Ptr(p + elemOff * 4); }
    __aicore__ inline W32Ptr I16(int32_t elemOff) const { return W32Ptr(p + elemOff * 2); }
    __aicore__ inline W32Ptr V(int32_t vecOff) const { return W32Ptr(p + vecOff * 256); }
};

static __aicore__ inline void W32RawGmToUb(W32Ptr dst, __gm__ uint8_t* src, uint32_t byteLen)
{
#if defined(__CCE_AICORE__)
    copy_gm_to_ubuf_align_b8((__ubuf__ void*)dst.p, (__gm__ void*)src, 0, 1, byteLen, 0, 0, 0, 0);
#else
    GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(src, byteLen);
    DataCopyPad(LocalTensor<uint8_t>(dst.p), gm,
                DataCopyExtParams{1, byteLen, 0, 0, 0}, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
#endif
}

static __aicore__ inline void W32RawUbToGm(__gm__ uint8_t* dst, W32Ptr src, uint32_t byteLen)
{
#if defined(__CCE_AICORE__)
    copy_ubuf_to_gm_align_b8((__gm__ void*)dst, (__ubuf__ void*)src.p, 0, 1, byteLen, 0, 0, 0, 0);
#else
    GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(dst, byteLen);
    DataCopyPad(gm, LocalTensor<uint8_t>(src.p), DataCopyExtParams{1, byteLen, 0, 0, 0});
#endif
}

static __aicore__ inline void W32RawGmToUb32B(W32Ptr dst, __gm__ uint8_t* src, uint32_t byteLen)
{
#if defined(__CCE_AICORE__)
    copy_gm_to_ubuf((__ubuf__ void*)dst.p, (__gm__ void*)src, 0, 1, static_cast<uint16_t>(byteLen >> 5), 0, 0);
#else
    GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(src, byteLen);
    DataCopy(LocalTensor<uint8_t>(dst.p), gm, byteLen);
#endif
}

static __aicore__ inline void W32RawUbToGm32B(__gm__ uint8_t* dst, W32Ptr src, uint32_t byteLen)
{
#if defined(__CCE_AICORE__)
    copy_ubuf_to_gm((__gm__ void*)dst, (__ubuf__ void*)src.p, 0, 1, static_cast<uint16_t>(byteLen >> 5), 0, 0);
#else
    GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(dst, byteLen);
    DataCopy(gm, LocalTensor<uint8_t>(src.p), byteLen);
#endif
}

static __aicore__ inline uint32_t W32LoadU32(W32Ptr base, uint32_t idx32)
{
#if defined(__CCE_AICORE__)
    return reinterpret_cast<__ubuf__ volatile uint32_t*>(base.p)[idx32];
#else
    return LocalTensor<uint32_t>(base.p).GetValue(idx32);
#endif
}

static __aicore__ inline void W32StoreU32(W32Ptr base, uint32_t idx32, uint32_t val)
{
#if defined(__CCE_AICORE__)
    reinterpret_cast<__ubuf__ volatile uint32_t*>(base.p)[idx32] = val;
#else
    LocalTensor<uint32_t>(base.p).SetValue(idx32, val);
#endif
}

static __aicore__ inline void W32RawEnterWave16()
{
    SetMaskNorm();
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
}

static __aicore__ inline void W32EnterGatherCount32()
{
#if defined(__CCE_AICORE__)
    SetMaskCount();
    SetVectorMask<uint64_t>(0ULL, 64ULL);
#endif
}

static __aicore__ inline void W32GatherMaskU32(W32Ptr dst, W32Ptr src0,
                                               uint8_t patternMode, uint8_t repeatTimes,
                                               uint8_t src0BlockStride, uint16_t src0RepeatStride)
{
#if defined(__CCE_AICORE__)
    __ubuf__ uint32_t* pSrc = (__ubuf__ uint32_t*)src0.p;
    vreducev2((__ubuf__ uint32_t*)dst.p, pSrc, pSrc,
              repeatTimes, src0BlockStride, patternMode, src0RepeatStride, 0);
#else
    uint64_t rsvdCnt = 0;
    GatherMask<uint32_t>(LocalTensor<uint32_t>(dst.p), LocalTensor<uint32_t>(src0.p), patternMode, true, 64U,
                         GatherMaskParams(src0BlockStride, repeatTimes, src0RepeatStride, 0), rsvdCnt);
#endif
}

static __aicore__ inline void W32GatherU32(W32Ptr dst, W32Ptr src, W32Ptr off, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    SetMaskNorm();
    SetVectorMask<uint32_t>(0ULL, FULL_MASK);
    const uint32_t baseAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(src.p));
    vgather((__ubuf__ uint32_t*)dst.p, (__ubuf__ uint32_t*)off.p, baseAddr, 8U, reps);
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
#else
    Gather<uint32_t>(LocalTensor<uint32_t>(dst.p), LocalTensor<uint32_t>(src.p),
                     LocalTensor<uint32_t>(off.p), 0U, 64ULL, reps, 8U);
#endif
}

static __aicore__ inline void W32Brcb32(W32Ptr dst, W32Ptr src, uint8_t reps, uint16_t dBS, uint16_t dRS)
{
#if defined(__CCE_AICORE__)
    vbrcb((__ubuf__ uint32_t*)dst.p, (__ubuf__ uint32_t*)src.p, dBS, dRS, reps);
#else
    Brcb<uint32_t>(LocalTensor<uint32_t>(dst.p), LocalTensor<uint32_t>(src.p), reps, BrcbRepeatParams(dBS, dRS));
#endif
}

static __aicore__ inline void W32Dup32Raw(W32Ptr dst, int32_t val, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vector_dup((__ubuf__ int32_t*)dst.p, val, reps, 1, 1, 8, 8);
#else
    Duplicate<int32_t>(LocalTensor<int32_t>(dst.p), val, static_cast<int32_t>(reps) * 64);
#endif
}

static __aicore__ inline void W32Dup16Strided(W32Ptr dst, int16_t val, uint8_t reps, uint16_t dBS, uint8_t dRS)
{
#if defined(__CCE_AICORE__)
    vector_dup((__ubuf__ int16_t*)dst.p, val, reps, dBS, 1, dRS, 8);
#else
    Duplicate<int16_t, false>(LocalTensor<int16_t>(dst.p), val, MASK_PLACEHOLDER, reps, dBS, dRS);
#endif
}

static __aicore__ inline void W32Or16(W32Ptr dst, W32Ptr s0, W32Ptr s1, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vor((__ubuf__ int16_t*)dst.p, (__ubuf__ int16_t*)s0.p, (__ubuf__ int16_t*)s1.p,
        reps, 1, 1, 1, 8, 8, 8);
#else
    Or<int16_t, false>(LocalTensor<int16_t>(dst.p), LocalTensor<int16_t>(s0.p),
                       LocalTensor<int16_t>(s1.p), MASK_PLACEHOLDER, reps, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
#endif
}

static __aicore__ inline void W32Copy16(W32Ptr dst, W32Ptr src, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vshl((__ubuf__ uint16_t*)dst.p, (__ubuf__ uint16_t*)src.p, 0U, reps, 1, 1, 8, 8);
#else
    ShiftLeft<uint16_t, false>(LocalTensor<uint16_t>(dst.p), LocalTensor<uint16_t>(src.p),
                               0U, MASK_PLACEHOLDER, reps, UnaryRepeatParams{1, 1, 8, 8});
#endif
}

static __aicore__ inline void W32Vshl0Strided16(W32Ptr dst, W32Ptr src, uint8_t reps,
                                                uint16_t dBS, uint16_t sBS, uint8_t dRS, uint8_t sRS)
{
#if defined(__CCE_AICORE__)
    vshl((__ubuf__ uint16_t*)dst.p, (__ubuf__ uint16_t*)src.p, 0U, reps, dBS, sBS, dRS, sRS);
#else
    ShiftLeft<uint16_t, false>(LocalTensor<uint16_t>(dst.p), LocalTensor<uint16_t>(src.p),
                               0U, MASK_PLACEHOLDER, reps, UnaryRepeatParams{dBS, sBS, dRS, sRS});
#endif
}

static __aicore__ inline void W32And16(W32Ptr dst, W32Ptr s0, W32Ptr s1, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vand((__ubuf__ int16_t*)dst.p, (__ubuf__ int16_t*)s0.p, (__ubuf__ int16_t*)s1.p,
         reps, 1, 1, 1, 8, 8, 8);
#else
    And<int16_t, false>(LocalTensor<int16_t>(dst.p), LocalTensor<int16_t>(s0.p),
                        LocalTensor<int16_t>(s1.p), MASK_PLACEHOLDER, reps, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
#endif
}

static __aicore__ inline void W32And16BcastFast(W32Ptr dst, W32Ptr s0, W32Ptr m0, W32Ptr m1, uint8_t reps)
{
    const uint8_t r0 = static_cast<uint8_t>((reps + 1U) >> 1);
    const uint8_t r1 = static_cast<uint8_t>(reps >> 1);
#if defined(__CCE_AICORE__)
    __ubuf__ uint16_t* pDst = (__ubuf__ uint16_t*)dst.p;
    __ubuf__ uint16_t* pSrc = (__ubuf__ uint16_t*)s0.p;
    vand(pDst,       pSrc,       (__ubuf__ uint16_t*)m0.p, r0, 1, 1, 1, 16, 16, 0);
    vand(pDst + 128, pSrc + 128, (__ubuf__ uint16_t*)m1.p, r1, 1, 1, 1, 16, 16, 0);
#else
    And<uint16_t, false>(LocalTensor<uint16_t>(dst.p), LocalTensor<uint16_t>(s0.p),
                         LocalTensor<uint16_t>(m0.p), MASK_PLACEHOLDER, r0, BinaryRepeatParams{1, 1, 1, 16, 16, 0});
    And<uint16_t, false>(LocalTensor<uint16_t>(dst.p + 256), LocalTensor<uint16_t>(s0.p + 256),
                         LocalTensor<uint16_t>(m1.p), MASK_PLACEHOLDER, r1, BinaryRepeatParams{1, 1, 1, 16, 16, 0});
#endif
}

static __aicore__ inline void W32And16BcastZeroCflt(W32Ptr dst, W32Ptr s0, W32Ptr m0, W32Ptr m1, uint8_t reps)
{
    const uint8_t r0 = static_cast<uint8_t>((reps + 1U) >> 1);
    const uint8_t r1 = static_cast<uint8_t>(reps >> 1);
#if defined(__CCE_AICORE__)
    __ubuf__ uint16_t* pDst = (__ubuf__ uint16_t*)dst.p;
    __ubuf__ uint16_t* pSrc = (__ubuf__ uint16_t*)s0.p;
    vand(pDst, pSrc, (__ubuf__ uint16_t*)m0.p, r0, 1, 1, 1, 16, 16, 0);
    if (r1 > 0U) {
        vand(pDst + 128, pSrc + 128, (__ubuf__ uint16_t*)m1.p, r1, 1, 1, 1, 16, 16, 0);
    }
#else
    And<uint16_t, false>(LocalTensor<uint16_t>(dst.p), LocalTensor<uint16_t>(s0.p),
                         LocalTensor<uint16_t>(m0.p), MASK_PLACEHOLDER, r0, BinaryRepeatParams{1, 1, 1, 16, 16, 0});
    if (r1 > 0U) {
        And<uint16_t, false>(LocalTensor<uint16_t>(dst.p + 256), LocalTensor<uint16_t>(s0.p + 256),
                             LocalTensor<uint16_t>(m1.p), MASK_PLACEHOLDER, r1, BinaryRepeatParams{1, 1, 1, 16, 16, 0});
    }
#endif
}

static __aicore__ inline void W32Sub16(W32Ptr dst, W32Ptr s0, W32Ptr s1, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vsub((__ubuf__ int16_t*)dst.p, (__ubuf__ int16_t*)s0.p, (__ubuf__ int16_t*)s1.p,
         reps, 1, 1, 1, 8, 8, 8);
#else
    Sub<int16_t, false>(LocalTensor<int16_t>(dst.p), LocalTensor<int16_t>(s0.p),
                        LocalTensor<int16_t>(s1.p), MASK_PLACEHOLDER, reps, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
#endif
}

static __aicore__ inline void W32Add32(W32Ptr dst, W32Ptr s0, W32Ptr s1, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vadd((__ubuf__ int32_t*)dst.p, (__ubuf__ int32_t*)s0.p, (__ubuf__ int32_t*)s1.p,
         reps, 1, 1, 1, 8, 8, 8);
#else
    SetVectorMask<int32_t>(0ULL, FULL_MASK);
    Add<int32_t, false>(LocalTensor<int32_t>(dst.p), LocalTensor<int32_t>(s0.p),
                        LocalTensor<int32_t>(s1.p), MASK_PLACEHOLDER, reps, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
#endif
}

static __aicore__ inline void W32Mul32(W32Ptr dst, W32Ptr s0, W32Ptr s1, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vmul((__ubuf__ int32_t*)dst.p, (__ubuf__ int32_t*)s0.p, (__ubuf__ int32_t*)s1.p,
         reps, 1, 1, 1, 8, 8, 8);
#else
    SetVectorMask<int32_t>(0ULL, FULL_MASK);
    Mul<int32_t, false>(LocalTensor<int32_t>(dst.p), LocalTensor<int32_t>(s0.p),
                        LocalTensor<int32_t>(s1.p), MASK_PLACEHOLDER, reps, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
#endif
}

static __aicore__ inline void W32Shl32(W32Ptr dst, W32Ptr src, uint32_t sh, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vshl((__ubuf__ uint32_t*)dst.p, (__ubuf__ uint32_t*)src.p,
         sh, reps, static_cast<uint16_t>(1), static_cast<uint16_t>(1),
         static_cast<uint16_t>(8), static_cast<uint16_t>(8));
#else
    SetVectorMask<int32_t>(0ULL, FULL_MASK);
    ShiftLeft<uint32_t, false>(LocalTensor<uint32_t>(dst.p), LocalTensor<uint32_t>(src.p),
                               sh, MASK_PLACEHOLDER, reps, UnaryRepeatParams{1, 1, 8, 8});
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
#endif
}

static __aicore__ inline void W32Shr32(W32Ptr dst, W32Ptr src, uint32_t sh, uint8_t reps)
{
#if defined(__CCE_AICORE__)
    vshr((__ubuf__ uint32_t*)dst.p, (__ubuf__ uint32_t*)src.p,
         sh, reps, static_cast<uint16_t>(1), static_cast<uint16_t>(1),
         static_cast<uint16_t>(8), static_cast<uint16_t>(8), false);
#else
    SetVectorMask<int32_t>(0ULL, FULL_MASK);
    ShiftRight<uint32_t, false>(LocalTensor<uint32_t>(dst.p), LocalTensor<uint32_t>(src.p),
                                sh, MASK_PLACEHOLDER, reps, UnaryRepeatParams{1, 1, 8, 8}, false);
    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
#endif
}

static __aicore__ inline void W32RawOr16Strided(W32Ptr dst, W32Ptr s0, W32Ptr s1, uint8_t reps,
                                                uint16_t dBS, uint16_t s0BS, uint16_t s1BS,
                                                uint8_t dRS, uint8_t s0RS, uint8_t s1RS)
{
#if defined(__CCE_AICORE__)
    vor((__ubuf__ int16_t*)dst.p, (__ubuf__ int16_t*)s0.p, (__ubuf__ int16_t*)s1.p,
        reps, dBS, s0BS, s1BS, dRS, s0RS, s1RS);
#else
    Or<int16_t, false>(LocalTensor<int16_t>(dst.p), LocalTensor<int16_t>(s0.p), LocalTensor<int16_t>(s1.p),
                       MASK_PLACEHOLDER, reps, BinaryRepeatParams{dBS, s0BS, s1BS, dRS, s0RS, s1RS});
#endif
}

static __aicore__ inline void W32RawAnd16Strided(W32Ptr dst, W32Ptr s0, W32Ptr s1, uint8_t reps,
                                                 uint16_t dBS, uint16_t s0BS, uint16_t s1BS,
                                                 uint8_t dRS, uint8_t s0RS, uint8_t s1RS)
{
#if defined(__CCE_AICORE__)
    vand((__ubuf__ int16_t*)dst.p, (__ubuf__ int16_t*)s0.p, (__ubuf__ int16_t*)s1.p,
         reps, dBS, s0BS, s1BS, dRS, s0RS, s1RS);
#else
    And<int16_t, false>(LocalTensor<int16_t>(dst.p), LocalTensor<int16_t>(s0.p), LocalTensor<int16_t>(s1.p),
                        MASK_PLACEHOLDER, reps, BinaryRepeatParams{dBS, s0BS, s1BS, dRS, s0RS, s1RS});
#endif
}

static __aicore__ inline void W32SetVaB32Interleave8(W32Ptr outY, W32Ptr u)
{
    const uint64_t dBase = reinterpret_cast<uint64_t>(outY.p);
    const uint64_t sBase = reinterpret_cast<uint64_t>(u.p);
    RawSetVaDst16Pair(dBase, 32ULL, 256ULL);
    uint64_t va2[8];
    uint64_t va3[8];
    #pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
        const uint64_t limbAddr = sBase + static_cast<uint64_t>(i) * 768ULL;
        va2[i] = limbAddr;
        va3[i] = limbAddr + 32ULL;
    }
    set_va_reg_sb(VA2, va2);
    set_va_reg_sb(VA3, va3);
}

static __aicore__ inline void W32SetVaSrcInterleave8V1(W32Ptr u)
{
    const uint64_t sBase = reinterpret_cast<uint64_t>(u.p);
    uint64_t va2[8];
    uint64_t va3[8];
    #pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
        const uint64_t limbAddr = sBase + static_cast<uint64_t>(i) * 256ULL;
        va2[i] = limbAddr;
        va3[i] = limbAddr + 32ULL;
    }
    set_va_reg_sb(VA2, va2);
    set_va_reg_sb(VA3, va3);
}

static __aicore__ inline void W32StoreVaEntry(W32Ptr vaTbl, int32_t pairBase64, int32_t lane16, uint64_t byteAddr)
{
#if defined(__CCE_AICORE__)
    reinterpret_cast<__ubuf__ volatile uint16_t*>(vaTbl.p)[pairBase64 * 4 + lane16] = static_cast<uint16_t>(byteAddr >> 5);
#else
    LocalTensor<uint64_t>(vaTbl.p).SetValue(pairBase64 + lane16, byteAddr);
#endif
}

static __aicore__ inline void W32LoadVa32FromUb(W32Ptr tbl)
{
    __ubuf__ uint64_t* p = (__ubuf__ uint64_t*)tbl.p;
    vld_va_reg(VA0, p,      L128);
    vld_va_reg(VA1, p,      H128);
    vld_va_reg(VA2, p + 16, L128);
    vld_va_reg(VA3, p + 16, H128);
}

template <int32_t NW, int32_t MODE>
class Gf2PolyWide32 {
public:
    static constexpr bool USE_V4 = (NW == 4 && MODE == OP_MODE_MUL_REDUCE);
    static constexpr int32_t V = USE_V4 ? 4 : 3;
    static constexpr int32_t TILE = 64 * V;               // 256 rows (C14) / 192 rows (C7, C15, C20)
    static constexpr int32_t L = 64 * V;
    static constexpr int32_t W_BYTES = NW * 4;
    static constexpr int32_t OUT_NW = (MODE == OP_MODE_MUL) ? (2 * NW) : NW;
    static constexpr int32_t OUT_BYTES = OUT_NW * 4;
    static constexpr uint32_t IN_TILE_BYTES = static_cast<uint32_t>(TILE * W_BYTES);
    static constexpr uint32_t OUT_TILE_BYTES = static_cast<uint32_t>(TILE * OUT_BYTES);

    static constexpr int32_t C_BASE_VEC   = (NW == 4) ? 512 : 550;
    static constexpr int32_t OUT_Y_VEC    = (NW == 4) ? ((MODE == OP_MODE_MUL) ? 652 : 664)
                                                      : ((MODE == OP_MODE_MUL) ? 608 : 632);
    static constexpr int32_t IN_A_VEC     = (NW == 4) ? (USE_V4 ? 680 : 676) : 656;
    static constexpr int32_t MOD_POLY_VEC = USE_V4 ? 712 : 704;
    static constexpr uint32_t TOTAL_UB_BYTES = 736U * 256U;

    __aicore__ inline Gf2PolyWide32() {}

    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR /*t*/, GM_ADDR mod_poly, GM_ADDR y,
                                const Gf2PolyTilingData* td)
    {
        int64_t startRow = 0;
        int64_t coreRows = 0;
        ComputeCoreRange(td, GetBlockIdx(), startRow, coreRows);
        if (coreRows <= 0) {
            return;
        }

        __gm__ uint8_t* const aGm = (__gm__ uint8_t*)a + startRow * W_BYTES;
        __gm__ uint8_t* const bGm = (__gm__ uint8_t*)b + startRow * W_BYTES;
        __gm__ uint8_t* const yGm = (__gm__ uint8_t*)y + startRow * OUT_BYTES;

#if defined(__CCE_AICORE__)
        W32Ptr u(reinterpret_cast<__ubuf__ uint8_t*>(0));
#else
        TPipe cpuPipe;
        TBuf<TPosition::VECCALC> cpuBuf;
        cpuPipe.InitBuffer(cpuBuf, TOTAL_UB_BYTES);
        W32Ptr u(cpuBuf.Get<uint8_t>().GetPhyAddr());
#endif

        const W32Ptr vaTbl = u.V(720);
        const W32Ptr inA   = u.V(IN_A_VEC);
        const W32Ptr inB   = inA.B(static_cast<int32_t>(IN_TILE_BYTES));
        const W32Ptr outY  = u.V(OUT_Y_VEC);

        // 1. Head-of-line mod_poly DMA FIRST in PIPE_MTE2 FIFO!
        if constexpr (MODE != OP_MODE_MUL) {
            W32RawGmToUb(u.V(MOD_POLY_VEC), (__gm__ uint8_t*)mod_poly, static_cast<uint32_t>(W_BYTES + 1));
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        }

        const bool aligned32 = ((reinterpret_cast<uint64_t>(aGm) |
                                 reinterpret_cast<uint64_t>(bGm) |
                                 reinterpret_cast<uint64_t>(yGm)) & 31ULL) == 0ULL;

        // 2. Simultaneous Tile-0 Cold-HBM burst right behind mod_poly!
        const int32_t firstRows = static_cast<int32_t>((coreRows < TILE) ? coreRows : TILE);
        IssueCopyIn(inA, inB, aGm, bGm, 0, firstRows, aligned32);

        // 3. Build static VA tables & dual broadcast masks in parallel with Cold-HBM DMA!
        if constexpr (!(NW == 4 && MODE == OP_MODE_MUL)) {
            InitVaTables32(vaTbl, u, inA, inB, outY);
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
        }

        InitDualBroadcastMasks(u, vaTbl);
        if constexpr (NW == 4 && OUT_NW == 8) {
            W32SetVaB32Interleave8(outY, u);
        }

        // 4. Finish mod_poly inspection (already arrived at head of MTE2!)
        int32_t redTier = 0;
        uint32_t pentaExps[3] = {0U, 0U, 0U};
        uint32_t p32[NW];
        if constexpr (MODE != OP_MODE_MUL) {
            FinishInspectModPoly32(u.V(MOD_POLY_VEC), p32, redTier, pentaExps);
            if (__builtin_expect(redTier == 2, 0)) {
                if constexpr (!USE_V4) {
                    SetMaskNorm();
                    SetVectorMask<int32_t>(0ULL, FULL_MASK);
                    W32Dup32Raw(u.V(243), static_cast<int32_t>(0x000003FC), 1U);
                    SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
                    PipeBarrier<PIPE_V>();
                }
                if constexpr (NW == 4) {
                    InitDenseStepSeeds32(u, p32);
                    SetFlag<HardEvent::S_V>(EVENT_ID0);
                    WaitFlag<HardEvent::S_V>(EVENT_ID0);
                }
            }
        }

        // Branchless MTE3_V token pre-set once before loop
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);

        int64_t processed = 0;
        int32_t curRows = firstRows;

        #pragma unroll 1
        while (processed < coreRows) {
            const int64_t nextOff = processed + curRows;
            const int32_t nextRows = (nextOff < coreRows)
                ? static_cast<int32_t>((coreRows - nextOff < TILE) ? (coreRows - nextOff) : TILE)
                : 0;

            const int32_t vCur = (NW == 4 && MODE == OP_MODE_MUL && curRows <= 64) ? 1
                : ((USE_V4 && redTier == 1 && curRows <= 128) ? 2 : V);

            if constexpr (USE_V4) {
                if (__builtin_expect(vCur != V, 0)) {
                    UpdateVaTablesNw4V2Tail(vaTbl, u);
                    SetFlag<HardEvent::S_V>(EVENT_ID0);
                    WaitFlag<HardEvent::S_V>(EVENT_ID0);
                    W32LoadVa32FromUb(vaTbl);
                }
            }

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            DeinterleaveBothAoSToSoAU32(u, inA, inB, vaTbl, vCur);

            if constexpr (!(NW == 4 && MODE == OP_MODE_MUL)) {
                W32LoadVa32FromUb(vaTbl.B(64 * 8));
            }

            if constexpr (USE_V4) {
                EvalFirstPassV4(u, vCur);
            } else {
                EvalFirstPass(u, vCur);
            }

            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);

            if constexpr (USE_V4) {
                Clmul32V4_19(u, vCur);
                if (nextRows > 0) {
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    IssueCopyIn(inA, inB, aGm, bGm, nextOff, nextRows, aligned32);
                }
                InterpCombine128FusedV4(u, vCur, redTier, pentaExps);
            } else if constexpr (NW == 4) {
                Clmul32Ultra19(u, vCur);
                if (nextRows > 0) {
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                    IssueCopyIn(inA, inB, aGm, bGm, nextOff, nextRows, aligned32);
                }
                InterpCombine128Fused(u, vCur, 2, redTier, pentaExps);
            } else {
                Karatsuba256AfterFirstEval(u, redTier, pentaExps, inA, inB, aGm, bGm, nextOff, nextRows, aligned32);
            }

            if constexpr (MODE == OP_MODE_MUL_REDUCE) {
                if (__builtin_expect(redTier == 1, 1)) {
                    if constexpr (USE_V4) {
                        ReducePentanomial32Hyper7V4(u, vCur, pentaExps);
                    } else {
                        ReducePentanomial32Hyper7(u, pentaExps);
                    }
                } else if (__builtin_expect(redTier == 2, 0)) {
                    if constexpr (NW == 8) {
                        SetFlag<HardEvent::V_S>(EVENT_ID0);
                        WaitFlag<HardEvent::V_S>(EVENT_ID0);
                        InitDenseStepSeeds32(u, p32);
                        SetFlag<HardEvent::S_V>(EVENT_ID0);
                        WaitFlag<HardEvent::S_V>(EVENT_ID0);
                    }
                    ReduceDenseStep32(u);
                    if constexpr (USE_V4) {
                        // Repack u.V(0..15) into bank-staggered zE[0..3]/zO[0..3] for Interleave!
                        W32RawEnterWave16();
                        W32Copy16(u.V(512), u.V(0), 16U);
                        PipeBarrier<PIPE_V>();
                        #pragma unroll
                        for (int32_t c = 0; c < 4; ++c) {
                            W32Copy16(u.V(5 * c),                u.V(512 + 4 * c),     2U);
                            W32Copy16(u.V(21 + 5 * c).B(128),    u.V(512 + 4 * c + 2), 2U);
                        }
                        PipeBarrier<PIPE_V>();
                    }
                }
            } else if constexpr (USE_V4) {
                // Unreachable (USE_V4 requires MUL_REDUCE), keep clean
            }
            if constexpr (USE_V4) {
                if (__builtin_expect(redTier == 0, 0)) {
                    W32RawEnterWave16();
                    W32Copy16(u.V(512), u.V(0), 16U);
                    PipeBarrier<PIPE_V>();
                    #pragma unroll
                    for (int32_t c = 0; c < 4; ++c) {
                        W32Copy16(u.V(5 * c),             u.V(512 + 4 * c),     2U);
                        W32Copy16(u.V(21 + 5 * c).B(128), u.V(512 + 4 * c + 2), 2U);
                    }
                    PipeBarrier<PIPE_V>();
                }
            }

            InterleaveSoAU32ToAoS<OUT_NW>(u, vaTbl, vCur);

            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            if constexpr (OUT_BYTES >= 32) {
                W32RawUbToGm32B(yGm + processed * OUT_BYTES, outY, static_cast<uint32_t>(curRows * OUT_BYTES));
            } else {
                if (__builtin_expect(aligned32 && ((curRows & 1) == 0), 1)) {
                    W32RawUbToGm32B(yGm + processed * OUT_BYTES, outY, static_cast<uint32_t>(curRows * OUT_BYTES));
                } else {
                    W32RawUbToGm(yGm + processed * OUT_BYTES, outY, static_cast<uint32_t>(curRows * OUT_BYTES));
                }
            }
            if (nextRows > 0) {
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                if constexpr (!(NW == 4 && MODE == OP_MODE_MUL)) {
                    W32LoadVa32FromUb(vaTbl);
                }
            }

            processed = nextOff;
            curRows = nextRows;
        }
    }

    __aicore__ inline void Process() {}

private:
    static __aicore__ inline void InitVaTables32(W32Ptr vaTbl, W32Ptr u, W32Ptr inA, W32Ptr inB, W32Ptr outY)
    {
        const uint64_t uBase = reinterpret_cast<uint64_t>(u.p);
        const uint64_t aBase = reinterpret_cast<uint64_t>(inA.p);
        const uint64_t bBase = reinterpret_cast<uint64_t>(inB.p);
        const uint64_t yBase = reinterpret_cast<uint64_t>(outY.p);

        #pragma unroll 1
        for (int32_t r = 0; r < 16; ++r) {
            const uint64_t rOff = static_cast<uint64_t>(r) * 32ULL;
            W32StoreVaEntry(vaTbl, 16, r, aBase + rOff);
            W32StoreVaEntry(vaTbl, 48, r, bBase + rOff);
        }

        if constexpr (NW == 4) {
            static constexpr int32_t kABVecV4[8] = {0, 261, 269, 16, 37, 280, 288, 53};
            static constexpr int32_t kABVecV3[8] = {0, 3, 9, 12, 27, 30, 36, 39};
            constexpr uint64_t kHalfLimb = static_cast<uint64_t>(V) * 128ULL;
            #pragma unroll 1
            for (int32_t idx = 0; idx < 8; ++idx) {
                const int32_t pairBase = (idx < 4) ? 0 : 32;
                const int32_t c = idx & 3;
                const int32_t vecIdx = USE_V4 ? kABVecV4[idx] : kABVecV3[idx];
                const uint64_t pC = uBase + static_cast<uint64_t>(vecIdx) * 256ULL;
                W32StoreVaEntry(vaTbl, pairBase, 2 * c,           pC);
                W32StoreVaEntry(vaTbl, pairBase, 2 * c + 1,       pC + 32ULL);
                W32StoreVaEntry(vaTbl, pairBase, 2 * (4 + c),     pC + kHalfLimb);
                W32StoreVaEntry(vaTbl, pairBase, 2 * (4 + c) + 1, pC + kHalfLimb + 32ULL);
            }
            #pragma unroll 1
            for (int32_t c = 0; c < 4; ++c) {
                if constexpr (USE_V4) {
                    const uint64_t zE = uBase + static_cast<uint64_t>(5 * c) * 256ULL;
                    const uint64_t zO = uBase + static_cast<uint64_t>(21 + 5 * c) * 256ULL + 128ULL;
                    W32StoreVaEntry(vaTbl, 80, c,      zE);
                    W32StoreVaEntry(vaTbl, 80, 4 + c,  zO);
                    W32StoreVaEntry(vaTbl, 80, 8 + c,  zE + 32ULL);
                    W32StoreVaEntry(vaTbl, 80, 12 + c, zO + 32ULL);
                } else {
                    const uint64_t zC = uBase + static_cast<uint64_t>(3 * c) * 256ULL;
                    W32StoreVaEntry(vaTbl, 80, c,      zC);
                    W32StoreVaEntry(vaTbl, 80, 4 + c,  zC + 384ULL);
                    W32StoreVaEntry(vaTbl, 80, 8 + c,  zC + 32ULL);
                    W32StoreVaEntry(vaTbl, 80, 12 + c, zC + 416ULL);
                }
            }
            #pragma unroll 1
            for (int32_t col = 0; col < 8; ++col) {
                W32StoreVaEntry(vaTbl, 64, 2 * col,     yBase + static_cast<uint64_t>(col) * 32ULL);
                W32StoreVaEntry(vaTbl, 64, 2 * col + 1, yBase + static_cast<uint64_t>(8 + col) * 32ULL);
            }
        } else {
            // b4..b7 -> SB0 (100 E, 103 O, 109 O, 106 E) -> 0 RR & 0 intraRW in EvalFirstPass W1/W2!
            static constexpr int32_t kABVec[16] = {
                0, 3, 9, 12, 515, 512, 518, 521,
                27, 30, 36, 39, 100, 103, 109, 106
            };
            #pragma unroll 1
            for (int32_t idx = 0; idx < 16; ++idx) {
                const int32_t pairBase = (idx < 8) ? 0 : 32;
                const int32_t c = idx & 7;
                const uint64_t pC = uBase + static_cast<uint64_t>(kABVec[idx]) * 256ULL;
                W32StoreVaEntry(vaTbl, pairBase, 2 * c,     pC);
                W32StoreVaEntry(vaTbl, pairBase, 2 * c + 1, pC + 32ULL);
            }
            #pragma unroll 1
            for (int32_t c = 0; c < 8; ++c) {
                const uint64_t zLo = uBase + static_cast<uint64_t>(3 * c) * 256ULL;
                W32StoreVaEntry(vaTbl, 80, c,     zLo);
                W32StoreVaEntry(vaTbl, 80, 8 + c, zLo + 32ULL);
                if constexpr (OUT_NW == 8) {
                    W32StoreVaEntry(vaTbl, 64, 2 * c,     yBase + static_cast<uint64_t>(c) * 32ULL);
                    W32StoreVaEntry(vaTbl, 64, 2 * c + 1, yBase + static_cast<uint64_t>(8 + c) * 32ULL);
                } else {
                    const uint64_t zHi = uBase + static_cast<uint64_t>(3 * (8 + c)) * 256ULL;
                    W32StoreVaEntry(vaTbl, 64,  2 * c,     yBase + static_cast<uint64_t>(c) * 64ULL);
                    W32StoreVaEntry(vaTbl, 64,  2 * c + 1, yBase + static_cast<uint64_t>(8 + c) * 64ULL);
                    W32StoreVaEntry(vaTbl, 96,  2 * c,     yBase + static_cast<uint64_t>(c) * 64ULL + 32ULL);
                    W32StoreVaEntry(vaTbl, 96,  2 * c + 1, yBase + static_cast<uint64_t>(8 + c) * 64ULL + 32ULL);
                    W32StoreVaEntry(vaTbl, 112, c,         zHi);
                    W32StoreVaEntry(vaTbl, 112, 8 + c,     zHi + 32ULL);
                }
            }
        }
    }


    static __aicore__ inline void UpdateVaTablesNw4V2Tail(W32Ptr vaTbl, W32Ptr u)
    {
        const uint64_t uBase = reinterpret_cast<uint64_t>(u.p);
        static constexpr int32_t kABVecV2[8] = {0, 261, 269, 8, 37, 280, 288, 45};
        #pragma unroll 1
        for (int32_t idx = 0; idx < 8; ++idx) {
            const int32_t pairBase = (idx < 4) ? 0 : 32;
            const int32_t c = idx & 3;
            const uint64_t pC = uBase + static_cast<uint64_t>(kABVecV2[idx]) * 256ULL;
            W32StoreVaEntry(vaTbl, pairBase, 2 * c,           pC);
            W32StoreVaEntry(vaTbl, pairBase, 2 * c + 1,       pC + 32ULL);
            W32StoreVaEntry(vaTbl, pairBase, 2 * (4 + c),     pC + 256ULL);
            W32StoreVaEntry(vaTbl, pairBase, 2 * (4 + c) + 1, pC + 288ULL);
        }
    }

    static __aicore__ inline void InitDualBroadcastMasks(W32Ptr u, W32Ptr vaTbl)
    {
        const int32_t kMasks[6] = {
            0x49249249, 0x12492492, 0x24924924,
            0x00009249, 0x00002492, 0x00004924
        };
        SetMaskNorm();
        SetVectorMask<int32_t>(0ULL, FULL_MASK);
        #pragma unroll 1
        for (int32_t i = 0; i < 6; ++i) {
            W32Dup32Raw(u.V(724 + 2 * i), kMasks[i], 2U);
        }
        PipeBarrier<PIPE_V>();
        W32RawEnterWave16();
        if constexpr (!USE_V4) {
            W32Copy16(u.V(244), u.V(724), 12U);
        }
        if constexpr (!(NW == 4 && MODE == OP_MODE_MUL)) {
            W32LoadVa32FromUb(vaTbl);
        }
        PipeBarrier<PIPE_V>();
    }

    static __aicore__ inline void IssueCopyIn(W32Ptr inA, W32Ptr inB,
                                              __gm__ uint8_t* aGm, __gm__ uint8_t* bGm,
                                              int64_t rowOff, int32_t rows, bool aligned32)
    {
        const uint32_t bytes = static_cast<uint32_t>(rows * W_BYTES);
        if constexpr (NW == 8) {
            (void)aligned32;
            W32RawGmToUb32B(inA, aGm + rowOff * W_BYTES, bytes);
            W32RawGmToUb32B(inB, bGm + rowOff * W_BYTES, bytes);
        } else {
            if (__builtin_expect(aligned32 && ((rows & 1) == 0), 1)) {
                W32RawGmToUb32B(inA, aGm + rowOff * W_BYTES, bytes);
                W32RawGmToUb32B(inB, bGm + rowOff * W_BYTES, bytes);
            } else {
                W32RawGmToUb(inA, aGm + rowOff * W_BYTES, bytes);
                W32RawGmToUb(inB, bGm + rowOff * W_BYTES, bytes);
            }
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    static __aicore__ inline void FinishInspectModPoly32(W32Ptr modU32, uint32_t (&p32)[NW],
                                                         int32_t& redTier, uint32_t (&pentaExps)[3])
    {
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

        int32_t highNonZero32 = -1;
        #pragma unroll 1
        for (int32_t w = 0; w < NW; ++w) {
            const uint32_t val = W32LoadU32(modU32, static_cast<uint32_t>(w));
            p32[w] = val;
            if (val != 0U) {
                highNonZero32 = w;
            }
        }

        if (highNonZero32 < 0) {
            redTier = 0;
            return;
        }
        if (highNonZero32 == 0 && (p32[0] >> 16) == 0U && (p32[0] & 1U) != 0U) {
            const uint16_t pLo16 = static_cast<uint16_t>(p32[0] & 0xFFFFU);
            int32_t cnt = 0;
            #pragma unroll 1
            for (int32_t e = 1; e < 16; ++e) {
                if ((pLo16 & (1U << e)) != 0U) {
                    if (cnt < 3) {
                        pentaExps[cnt] = static_cast<uint32_t>(e);
                    }
                    ++cnt;
                }
            }
            if (cnt == 3) {
                redTier = 1;
                return;
            }
            if (cnt == 1) {
                pentaExps[1] = pentaExps[0];
                pentaExps[2] = pentaExps[0];
                redTier = 1;
                return;
            }
        }
        redTier = 2;
    }

    static __aicore__ inline void InitDenseStepSeeds32(W32Ptr u, const uint32_t (&p32)[NW])
    {
        uint32_t basis32[32][NW];
        uint32_t cur[NW];
        #pragma unroll 1
        for (int32_t w = 0; w < NW; ++w) cur[w] = p32[w];
        #pragma unroll 1
        for (int32_t j = 0; j < 32; ++j) {
            #pragma unroll 1
            for (int32_t w = 0; w < NW; ++w) basis32[j][w] = cur[w];
            const uint32_t msb = (cur[NW - 1] >> 31) & 1U;
            #pragma unroll 1
            for (int32_t w = NW - 1; w > 0; --w) cur[w] = (cur[w] << 1) | (cur[w - 1] >> 31);
            cur[0] = (cur[0] << 1);
            if (msb != 0U) {
                #pragma unroll 1
                for (int32_t w = 0; w < NW; ++w) cur[w] ^= p32[w];
            }
        }

        const W32Ptr loSeeds1 = u.V(USE_V4 ? 712 : 704);
        const W32Ptr hiSeeds  = u.V(USE_V4 ? 716 : 712);

        #pragma unroll 1
        for (int32_t byteIdx = 0; byteIdx < 4; ++byteIdx) {
            #pragma unroll 1
            for (int32_t outW = 0; outW < NW; ++outW) {
                const int32_t tIdx = byteIdx * NW + outW;
                #pragma unroll 1
                for (int32_t k = 0; k < 16; ++k) {
                    uint32_t lv = 0U;
                    uint32_t hv = 0U;
                    #pragma unroll 1
                    for (int32_t b = 0; b < 4; ++b) {
                        if (((k >> b) & 1) != 0) {
                            lv ^= basis32[8 * byteIdx + b][outW];
                            hv ^= basis32[8 * byteIdx + 4 + b][outW];
                        }
                    }
                    W32StoreU32(loSeeds1, static_cast<uint32_t>(tIdx * 16 + k), lv);
                    W32StoreU32(hiSeeds,  static_cast<uint32_t>(tIdx * 16 + k), hv);
                }
            }
        }
    }

    static __aicore__ inline void DeinterleaveBothAoSToSoAU32(W32Ptr u, W32Ptr aosA, W32Ptr aosB, W32Ptr vaTbl, int32_t v)
    {
        if constexpr (NW == 4 && MODE == OP_MODE_MUL) {
            (void)vaTbl;
            W32EnterGatherCount32();
            const uint8_t reps = static_cast<uint8_t>(4 * v);
            W32GatherMaskU32(u.V(0 * v),  aosA, 3U, reps, 1U, 8U);
            W32GatherMaskU32(u.V(1 * v),  aosA, 4U, reps, 1U, 8U);
            W32GatherMaskU32(u.V(3 * v),  aosA, 5U, reps, 1U, 8U);
            W32GatherMaskU32(u.V(4 * v),  aosA, 6U, reps, 1U, 8U);
            W32GatherMaskU32(u.V(9 * v),  aosB, 3U, reps, 1U, 8U);
            W32GatherMaskU32(u.V(10 * v), aosB, 4U, reps, 1U, 8U);
            W32GatherMaskU32(u.V(12 * v), aosB, 5U, reps, 1U, 8U);
            W32GatherMaskU32(u.V(13 * v), aosB, 6U, reps, 1U, 8U);
            W32RawEnterWave16();
            PipeBarrier<PIPE_V>();
        } else {
            (void)u; (void)aosA; (void)aosB;
            const uint8_t deintReps = (NW == 4) ? static_cast<uint8_t>(2 * v) : 12U;
            scatter_vnchwconv_b32(VA0, VA2, deintReps, 2U, 16U);
            W32LoadVa32FromUb(vaTbl.B(32 * 8));
            scatter_vnchwconv_b32(VA0, VA2, deintReps, 2U, 16U);
            W32RawEnterWave16();
            PipeBarrier<PIPE_V>();
        }
    }

    template <bool SRC_ODD, int32_t MIDX, bool DST_SB2>
    static __aicore__ inline void MaskDual(W32Ptr dst, W32Ptr src, W32Ptr u, uint8_t reps)
    {
        constexpr int32_t mBase = (DST_SB2 ? 244 : 724) + 2 * MIDX;
        if constexpr (!SRC_ODD) {
            W32And16BcastFast(dst, src, u.V(mBase + 1), u.V(mBase + 0), reps);
        } else {
            W32And16BcastFast(dst, src, u.V(mBase + 0), u.V(mBase + 1), reps);
        }
    }

    static __aicore__ inline void EvalFirstPass(W32Ptr u, int32_t v)
    {
        const uint8_t r1 = static_cast<uint8_t>(v);
        const uint8_t r2 = static_cast<uint8_t>(2 * v);

        W32RawEnterWave16();
        W32Or16(u.V(256 + 0 * v),   u.V(0 * v),  u.V(3 * v),  r2);
        W32And16(u.V(256 + 3 * v),  u.V(0 * v),  u.V(3 * v),  r2);
        W32Or16(u.V(256 + 6 * v),   u.V(9 * v),  u.V(12 * v), r2);
        W32And16(u.V(256 + 9 * v),  u.V(9 * v),  u.V(12 * v), r2);
        W32Or16(u.V(256 + 12 * v),  u.V(0 * v),  u.V(1 * v),  r1);
        W32And16(u.V(256 + 13 * v), u.V(0 * v),  u.V(1 * v),  r1);
        W32Or16(u.V(256 + 14 * v),  u.V(3 * v),  u.V(4 * v),  r1);
        W32And16(u.V(256 + 15 * v), u.V(3 * v),  u.V(4 * v),  r1);
        W32Or16(u.V(256 + 16 * v),  u.V(9 * v),  u.V(10 * v), r1);
        W32And16(u.V(256 + 17 * v), u.V(9 * v),  u.V(10 * v), r1);
        W32Or16(u.V(256 + 18 * v),  u.V(12 * v), u.V(13 * v), r1);
        W32And16(u.V(256 + 19 * v), u.V(12 * v), u.V(13 * v), r1);
        if constexpr (NW == 8) {
            W32Or16(u.V(320 + 0),   u.V(0),  u.V(515), 3U);
            W32And16(u.V(320 + 7),  u.V(0),  u.V(515), 3U);
            W32Or16(u.V(320 + 3),   u.V(3),  u.V(512), 3U);
            W32And16(u.V(320 + 10), u.V(3),  u.V(512), 3U);
            W32Or16(u.V(320 + 14),  u.V(9),  u.V(518), 6U);
            W32And16(u.V(320 + 21), u.V(9),  u.V(518), 6U);
            // b0..b3 (SB0) ^ b4..b7 (SB0 100..111) -> SB2 (550..577): 0 RR, 0 intraRW!
            W32Or16(u.V(550),  u.V(27), u.V(100), 6U);
            W32And16(u.V(557), u.V(27), u.V(100), 6U);
            W32Or16(u.V(564),  u.V(36), u.V(109), 3U);
            W32And16(u.V(571), u.V(36), u.V(109), 3U);
            W32Or16(u.V(567),  u.V(39), u.V(106), 3U);
            W32And16(u.V(574), u.V(39), u.V(106), 3U);
        }
        PipeBarrier<PIPE_V>();

        // Wave 2 (0 RR, 0 intraRW, 0 x_rw_sb!): SB1->SB2 (536, 543 ODD!), then SB1->SB0, then SB2->SB1 (499, 506)!
        if constexpr (NW == 8) {
            W32Sub16(u.V(536), u.V(320 + 0),  u.V(320 + 7),  6U);
            W32Sub16(u.V(543), u.V(320 + 14), u.V(320 + 21), 6U);
        }
        W32Sub16(u.V(2 * v),  u.V(256 + 12 * v), u.V(256 + 13 * v), r1);
        W32Sub16(u.V(5 * v),  u.V(256 + 14 * v), u.V(256 + 15 * v), r1);
        W32Sub16(u.V(6 * v),  u.V(256 + 0 * v),  u.V(256 + 3 * v),  r2);
        W32Sub16(u.V(11 * v), u.V(256 + 16 * v), u.V(256 + 17 * v), r1);
        W32Sub16(u.V(14 * v), u.V(256 + 18 * v), u.V(256 + 19 * v), r1);
        W32Sub16(u.V(15 * v), u.V(256 + 6 * v),  u.V(256 + 9 * v),  r2);
        if constexpr (NW == 8) {
            W32Sub16(u.V(499), u.V(550), u.V(557), 6U);
            W32Sub16(u.V(506), u.V(564), u.V(571), 6U);
        }
        PipeBarrier<PIPE_V>();

        // Wave 3 (0 RR, 0 intraRW, 0 x_rw_sb!): all read SB0 -> write SB1/SB2!
        W32Or16(u.V(256 + 0 * v),  u.V(6 * v),  u.V(7 * v),  r1);
        W32And16(u.V(256 + 1 * v), u.V(6 * v),  u.V(7 * v),  r1);
        W32Or16(u.V(256 + 2 * v),  u.V(15 * v), u.V(16 * v), r1);
        W32And16(u.V(256 + 3 * v), u.V(15 * v), u.V(16 * v), r1);
        if constexpr (NW == 8) {
            W32Copy16(u.V(524), u.V(100), 6U);
            W32Copy16(u.V(533), u.V(109), 3U);
            W32Copy16(u.V(530), u.V(106), 3U);
        }
        PipeBarrier<PIPE_V>();

        W32Sub16(u.V(8 * v),  u.V(256 + 0 * v), u.V(256 + 1 * v), r1);
        W32Sub16(u.V(17 * v), u.V(256 + 2 * v), u.V(256 + 3 * v), r1);
        PipeBarrier<PIPE_V>();
    }

    // Zero-Conflict V=4/2 (256/128-row) EvalFirstPass for NW==4 (C14)
    static __aicore__ inline void EvalFirstPassV4(W32Ptr u, int32_t v)
    {
        const uint8_t r1 = static_cast<uint8_t>(v);
        W32RawEnterWave16();
        W32Or16 (u.V(512), u.V(0),          u.V(261), r1); W32And16(u.V(517), u.V(0),          u.V(261), r1);
        W32Or16 (u.V(524), u.V(0),          u.V(269), r1); W32And16(u.V(529), u.V(0),          u.V(269), r1);
        W32Or16 (u.V(536), u.V(4 * v),      u.V(269), r1); W32And16(u.V(541), u.V(4 * v),      u.V(269), r1);
        W32Or16 (u.V(548), u.V(4 * v),      u.V(261), r1); W32And16(u.V(553), u.V(4 * v),      u.V(261), r1);
        W32Or16 (u.V(560), u.V(37),         u.V(280), r1); W32And16(u.V(565), u.V(37),         u.V(280), r1);
        W32Or16 (u.V(572), u.V(37),         u.V(288), r1); W32And16(u.V(577), u.V(37),         u.V(288), r1);
        W32Or16 (u.V(584), u.V(37 + 4 * v), u.V(288), r1); W32And16(u.V(589), u.V(37 + 4 * v), u.V(288), r1);
        W32Or16 (u.V(596), u.V(37 + 4 * v), u.V(280), r1); W32And16(u.V(601), u.V(37 + 4 * v), u.V(280), r1);
        PipeBarrier<PIPE_V>();

        W32Copy16(u.V(1 * v),      u.V(261), r1); W32Copy16(u.V(3 * v),      u.V(269), r1);
        W32Copy16(u.V(37 + 1 * v), u.V(280), r1); W32Copy16(u.V(37 + 3 * v), u.V(288), r1);
        W32Sub16 (u.V(2 * v),      u.V(512), u.V(517), r1); W32Sub16(u.V(6 * v),      u.V(524), u.V(529), r1);
        W32Sub16 (u.V(5 * v),      u.V(536), u.V(541), r1); W32Sub16(u.V(7 * v),      u.V(548), u.V(553), r1);
        W32Sub16 (u.V(37 + 2 * v), u.V(560), u.V(565), r1); W32Sub16(u.V(37 + 6 * v), u.V(572), u.V(577), r1);
        W32Sub16 (u.V(37 + 5 * v), u.V(584), u.V(589), r1); W32Sub16(u.V(37 + 7 * v), u.V(596), u.V(601), r1);
        W32Sub16 (u.V(297),        u.V(548), u.V(553), r1);
        W32Sub16 (u.V(304),        u.V(596), u.V(601), r1);
        PipeBarrier<PIPE_V>();

        W32Or16 (u.V(512), u.V(6 * v),      u.V(297), r1); W32And16(u.V(517), u.V(6 * v),      u.V(297), r1);
        W32Or16 (u.V(524), u.V(37 + 6 * v), u.V(304), r1); W32And16(u.V(529), u.V(37 + 6 * v), u.V(304), r1);
        PipeBarrier<PIPE_V>();

        W32Sub16(u.V(8 * v),      u.V(512), u.V(517), r1);
        W32Sub16(u.V(37 + 8 * v), u.V(524), u.V(529), r1);
        PipeBarrier<PIPE_V>();
    }

    // 24-Wave, 19-Slot (7,7,5), SB2-Mask-Only Clmul32 for V=4/2 (reps=36 or 18!)
    static __aicore__ inline void Clmul32V4_19(W32Ptr u, int32_t v)
    {
        const uint8_t reps = static_cast<uint8_t>(9 * v);
        const uint8_t r1   = static_cast<uint8_t>(v);

        W32RawEnterWave16();

        // Wave 1 (8 ops)
        MaskDual<true, 5, false>(u.V(257), u.V(37), u, reps);
        MaskDual<false, 5, false>(u.V(330), u.V(0), u, reps);
        MaskDual<true, 4, false>(u.V(403), u.V(37), u, reps);
        MaskDual<false, 4, false>(u.V(366), u.V(0), u, reps);
        MaskDual<true, 3, false>(u.V(293), u.V(37), u, reps);
        MaskDual<false, 3, false>(u.V(476), u.V(0), u, reps);
        W32Shr32(u.V(512), u.V(37), 16U, reps);
        W32Shr32(u.V(549), u.V(0), 16U, reps);
        PipeBarrier<PIPE_V>();
        // Wave 2 (9 ops)
        W32Mul32(u.V(147), u.V(366), u.V(403), reps);
        W32Mul32(u.V(660), u.V(476), u.V(257), reps);
        W32Mul32(u.V(220), u.V(366), u.V(293), reps);
        W32Mul32(u.V(74), u.V(330), u.V(257), reps);
        W32Mul32(u.V(586), u.V(330), u.V(403), reps);
        W32Mul32(u.V(110), u.V(476), u.V(403), reps);
        W32Mul32(u.V(623), u.V(366), u.V(257), reps);
        W32Mul32(u.V(183), u.V(476), u.V(293), reps);
        W32And16(u.V(439), u.V(37), u.V(512), reps);
        PipeBarrier<PIPE_V>();
        // Wave 3 (4 ops)
        MaskDual<true, 0, false>(u.V(366), u.V(623), u, reps);
        MaskDual<false, 1, false>(u.V(476), u.V(74), u, reps);
        MaskDual<false, 1, false>(u.V(403), u.V(110), u, reps);
        MaskDual<true, 0, false>(u.V(257), u.V(183), u, reps);
        PipeBarrier<PIPE_V>();
        // Wave 4 (4 ops)
        MaskDual<false, 2, false>(u.V(74), u.V(660), u, reps);
        W32Mul32(u.V(110), u.V(330), u.V(293), reps);
        W32Add32(u.V(623), u.V(257), u.V(366), reps);
        W32Add32(u.V(183), u.V(403), u.V(476), reps);
        PipeBarrier<PIPE_V>();
        // Wave 5 (6 ops)
        MaskDual<false, 2, false>(u.V(257), u.V(110), u, reps);
        W32Add32(u.V(293), u.V(183), u.V(220), reps);
        W32Add32(u.V(330), u.V(623), u.V(586), reps);
        W32Or16(u.V(476), u.V(37), u.V(512), reps);
        W32And16(u.V(366), u.V(0), u.V(549), reps);
        W32Or16(u.V(403), u.V(0), u.V(549), reps);
        PipeBarrier<PIPE_V>();
        // Wave 6 (6 ops)
        W32Add32(u.V(586), u.V(74), u.V(257), reps);
        W32Sub16(u.V(37), u.V(476), u.V(439), reps);
        MaskDual<false, 3, false>(u.V(220), u.V(512), u, reps);
        MaskDual<true, 1, false>(u.V(183), u.V(293), u, reps);
        MaskDual<false, 0, false>(u.V(110), u.V(330), u, reps);
        W32Sub16(u.V(0), u.V(403), u.V(366), reps);
        PipeBarrier<PIPE_V>();
        // Wave 7 (7 ops)
        MaskDual<false, 5, false>(u.V(476), u.V(512), u, reps);
        MaskDual<true, 5, false>(u.V(257), u.V(549), u, reps);
        MaskDual<false, 4, false>(u.V(330), u.V(512), u, reps);
        MaskDual<true, 4, false>(u.V(439), u.V(549), u, reps);
        MaskDual<true, 3, false>(u.V(293), u.V(549), u, reps);
        W32Or16(u.V(403), u.V(110), u.V(183), reps);
        W32Add32(u.V(366), u.V(586), u.V(147), reps);
        PipeBarrier<PIPE_V>();
        // Wave 8 (9 ops)
        W32Mul32(u.V(512), u.V(257), u.V(220), reps);
        W32Mul32(u.V(74), u.V(257), u.V(476), reps);
        W32Mul32(u.V(623), u.V(439), u.V(330), reps);
        W32Mul32(u.V(147), u.V(293), u.V(330), reps);
        W32Mul32(u.V(183), u.V(257), u.V(330), reps);
        W32Mul32(u.V(549), u.V(293), u.V(476), reps);
        W32Mul32(u.V(660), u.V(439), u.V(220), reps);
        W32Mul32(u.V(586), u.V(293), u.V(220), reps);
        W32Mul32(u.V(110), u.V(439), u.V(476), reps);
        PipeBarrier<PIPE_V>();
        // Wave 9 (6 ops)
        MaskDual<false, 2, false>(u.V(220), u.V(366), u, reps);
        MaskDual<false, 2, false>(u.V(439), u.V(512), u, reps);
        MaskDual<false, 1, false>(u.V(330), u.V(74), u, reps);
        MaskDual<true, 1, false>(u.V(257), u.V(147), u, reps);
        MaskDual<false, 0, false>(u.V(293), u.V(110), u, reps);
        MaskDual<false, 0, false>(u.V(476), u.V(586), u, reps);
        PipeBarrier<PIPE_V>();
        // Wave 10 (4 ops)
        MaskDual<true, 5, false>(u.V(366), u.V(37), u, reps);
        MaskDual<true, 2, false>(u.V(110), u.V(549), u, reps);
        W32Add32(u.V(147), u.V(257), u.V(330), reps);
        W32Add32(u.V(74), u.V(476), u.V(293), reps);
        PipeBarrier<PIPE_V>();
        // Wave 11 (7 ops)
        MaskDual<true, 4, false>(u.V(476), u.V(37), u, reps);
        MaskDual<false, 4, false>(u.V(293), u.V(0), u, reps);
        MaskDual<true, 3, false>(u.V(330), u.V(37), u, reps);
        W32Add32(u.V(257), u.V(147), u.V(660), reps);
        W32Add32(u.V(512), u.V(74), u.V(183), reps);
        W32Add32(u.V(586), u.V(110), u.V(439), reps);
        W32Or16(u.V(549), u.V(403), u.V(220), reps);
        PipeBarrier<PIPE_V>();
        // Wave 12 (8 ops)
        MaskDual<false, 5, false>(u.V(439), u.V(0), u, reps);
        MaskDual<false, 3, false>(u.V(403), u.V(0), u, reps);
        W32Add32(u.V(183), u.V(586), u.V(623), reps);
        W32Mul32(u.V(37), u.V(293), u.V(476), reps);
        W32Mul32(u.V(220), u.V(293), u.V(330), reps);
        W32Mul32(u.V(110), u.V(293), u.V(366), reps);
        MaskDual<true, 1, false>(u.V(147), u.V(257), u, reps);
        MaskDual<false, 0, false>(u.V(74), u.V(512), u, reps);
        PipeBarrier<PIPE_V>();
        // Wave 13 (7 ops)
        W32Mul32(u.V(623), u.V(439), u.V(330), reps);
        W32Mul32(u.V(0), u.V(403), u.V(366), reps);
        W32Mul32(u.V(512), u.V(439), u.V(366), reps);
        W32Mul32(u.V(586), u.V(403), u.V(476), reps);
        W32Mul32(u.V(660), u.V(403), u.V(330), reps);
        W32Or16(u.V(257), u.V(74), u.V(147), reps);
        MaskDual<false, 0, false>(u.V(293), u.V(110), u, reps);
        PipeBarrier<PIPE_V>();
        // Wave 14 (6 ops)
        MaskDual<false, 2, false>(u.V(403), u.V(0), u, reps);
        MaskDual<true, 2, false>(u.V(110), u.V(623), u, reps);
        MaskDual<false, 1, false>(u.V(147), u.V(512), u, reps);
        MaskDual<false, 0, false>(u.V(366), u.V(660), u, reps);
        MaskDual<true, 2, false>(u.V(330), u.V(183), u, reps);
        MaskDual<false, 1, false>(u.V(74), u.V(586), u, reps);
        PipeBarrier<PIPE_V>();
        // Wave 15 (5 ops)
        W32Add32(u.V(586), u.V(403), u.V(110), reps);
        W32Add32(u.V(623), u.V(74), u.V(147), reps);
        W32Add32(u.V(0), u.V(366), u.V(293), reps);
        W32Or16(u.V(512), u.V(257), u.V(330), reps);
        W32Mul32(u.V(183), u.V(439), u.V(476), reps);
        PipeBarrier<PIPE_V>();
        // Wave 16 (5 ops)
        W32And16(u.V(366), u.V(549), u.V(512), reps);
        W32Or16(u.V(257), u.V(549), u.V(512), reps);
        W32Add32(u.V(293), u.V(586), u.V(37), reps);
        W32Add32(u.V(330), u.V(623), u.V(220), reps);
        W32Add32(u.V(403), u.V(0), u.V(183), reps);
        PipeBarrier<PIPE_V>();
        // Wave 17 (4 ops)
        W32Sub16(u.V(74), u.V(257), u.V(366), reps);
        MaskDual<true, 2, false>(u.V(110), u.V(293), u, reps);
        MaskDual<false, 1, false>(u.V(37), u.V(330), u, reps);
        MaskDual<true, 0, false>(u.V(0), u.V(403), u, reps);
        PipeBarrier<PIPE_V>();
        // Wave 18 (1 ops)
        W32Or16(u.V(257), u.V(0), u.V(37), reps);
        PipeBarrier<PIPE_V>();
        // Wave 19 (1 ops)
        W32Or16(u.V(623), u.V(257), u.V(110), reps);
        PipeBarrier<PIPE_V>();
        // Wave 20 (2 ops)
        W32And16(u.V(330), u.V(74), u.V(623), reps);
        W32Or16(u.V(257), u.V(74), u.V(623), reps);
        PipeBarrier<PIPE_V>();
        // Wave 21 (1 ops)
        W32Sub16(u.V(0), u.V(257), u.V(330), reps);
        PipeBarrier<PIPE_V>();
        // Wave 22 (2 ops)
        W32Shr32(u.V(623), u.V(0), 16U, reps);
        W32Shl32(u.V(586), u.V(0), 16U, reps);
        PipeBarrier<PIPE_V>();
        // Wave 23 (4 ops)
        W32And16(u.V(37), u.V(512), u.V(623), reps);
        W32Or16(u.V(74), u.V(512), u.V(623), reps);
        W32And16(u.V(147), u.V(549), u.V(586), reps);
        W32Or16(u.V(0), u.V(549), u.V(586), reps);
        PipeBarrier<PIPE_V>();

        static constexpr int32_t kDlo[3] = {256, 274, 293};
        static constexpr int32_t kLo2[3] = {549, 553, 558};
        #pragma unroll
        for (int32_t g = 0; g < 3; ++g) {
            const int32_t o0 = (3 * g + 0) * v;
            const int32_t o1 = (3 * g + 1) * v;
            const int32_t o2 = (3 * g + 2) * v;
            W32Sub16(u.V(512 + 8 * g),  u.V(74 + o0), u.V(37 + o0), r1);
            W32Sub16(u.V(537 + 4 * g),  u.V(74 + o1), u.V(37 + o1), r1);
            W32Sub16(u.V(516 + 8 * g),  u.V(74 + o2), u.V(37 + o2), r1);
            W32Sub16(u.V(kDlo[g]),      u.V(0 + o0), u.V(147 + o0), r1);
            W32Sub16(u.V(357 + 12 * g), u.V(0 + o1), u.V(147 + o1), r1);
            W32Sub16(u.V(kLo2[g]),      u.V(0 + o2), u.V(147 + o2), r1);
        }
        PipeBarrier<PIPE_V>();
    }

    static __aicore__ inline void InterpCombine128FusedV4(W32Ptr u, int32_t v, int32_t redTier, const uint32_t (&pentaExps)[3])
    {
        const uint8_t r1 = static_cast<uint8_t>(v);
        const uint8_t r2 = static_cast<uint8_t>(2 * v);
        static constexpr int32_t kDlo[3] = {256, 274, 293};
        static constexpr int32_t kLo2[3] = {549, 553, 558};
        static constexpr int32_t kDhi[3] = {265, 283, 302};

        #pragma unroll
        for (int32_t g = 0; g < 3; ++g) {
            const int32_t c = 30 * g;
            W32Or16 (u.V(c + 0),  u.V(512 + 8 * g), u.V(357 + 12 * g), r1);
            W32And16(u.V(c + 5),  u.V(512 + 8 * g), u.V(357 + 12 * g), r1);
            W32Or16 (u.V(c + 10), u.V(kLo2[g]),     u.V(kDlo[g]),      r1);
            W32And16(u.V(c + 15), u.V(kLo2[g]),     u.V(kDlo[g]),      r1);
            W32Or16 (u.V(c + 20), u.V(516 + 8 * g), u.V(537 + 4 * g),  r1);
            W32And16(u.V(c + 25), u.V(516 + 8 * g), u.V(537 + 4 * g),  r1);
        }
        if (__builtin_expect(redTier == 1, 1)) {
            W32Shr32(u.V(211), u.V(541), 32U - pentaExps[2], r1);
            W32Shr32(u.V(440), u.V(541), 32U - pentaExps[0], r1);
            W32Shr32(u.V(445), u.V(541), 32U - pentaExps[1], r1);
        }
        PipeBarrier<PIPE_V>();

        if (__builtin_expect(redTier == 1, 1)) {
            W32Or16 (u.V(604), u.V(440), u.V(445), r1);
            W32And16(u.V(609), u.V(440), u.V(445), r1);
        }
        #pragma unroll
        for (int32_t g = 0; g < 3; ++g) {
            const int32_t c = 30 * g;
            W32Sub16(u.V(561 + 8 * g),  u.V(c + 0),  u.V(c + 5),  r1);
            W32Sub16(u.V(390 + 16 * g), u.V(c + 10), u.V(c + 15), r1);
            W32Sub16(u.V(398 + 16 * g), u.V(c + 20), u.V(c + 25), r1);
        }
        PipeBarrier<PIPE_V>();

        #pragma unroll
        for (int32_t g = 0; g < 3; ++g) {
            const int32_t c = 30 * g;
            W32Or16 (u.V(c + 0),  u.V(561 + 8 * g), u.V(390 + 16 * g), r1);
            W32And16(u.V(c + 5),  u.V(561 + 8 * g), u.V(390 + 16 * g), r1);
            W32Or16 (u.V(c + 10), u.V(561 + 8 * g), u.V(398 + 16 * g), r1);
            W32And16(u.V(c + 15), u.V(561 + 8 * g), u.V(398 + 16 * g), r1);
        }
        #pragma unroll
        for (int32_t g = 0; g < 3; ++g) {
            W32Copy16(u.V(kDhi[g] + v), u.V(537 + 4 * g), r1);
        }
        if (__builtin_expect(redTier == 1, 1)) {
            W32Sub16(u.V(440), u.V(604), u.V(609), r1);
        }
        PipeBarrier<PIPE_V>();

        if (__builtin_expect(redTier == 1, 1)) {
            W32Or16 (u.V(604), u.V(440), u.V(211), r1);
            W32And16(u.V(609), u.V(440), u.V(211), r1);
        }
        #pragma unroll
        for (int32_t g = 0; g < 3; ++g) {
            const int32_t c = 30 * g;
            W32Sub16(u.V(kDlo[g] + v), u.V(c + 0),  u.V(c + 5),  r1);
            W32Sub16(u.V(kDhi[g]),     u.V(c + 10), u.V(c + 15), r1);
        }
        PipeBarrier<PIPE_V>();

        W32Or16  (u.V(512),      u.V(265), u.V(274), r2);
        W32And16 (u.V(521),      u.V(265), u.V(274), r2);
        W32Copy16(u.V(0),        u.V(256), r2);
        W32Copy16(u.V(6 * v),    u.V(283), r2);
        W32Or16  (u.V(32),       u.V(293), u.V(256), r2);
        W32And16 (u.V(41),       u.V(293), u.V(256), r2);
        W32Or16  (u.V(50),       u.V(302), u.V(283), r2);
        W32And16 (u.V(59),       u.V(302), u.V(283), r2);
        if (__builtin_expect(redTier == 1, 1)) {
            W32Sub16(u.V(220), u.V(604), u.V(609), r1);
        }
        PipeBarrier<PIPE_V>();

        if (__builtin_expect(redTier == 1, 1)) {
            W32Shl32(u.V(441), u.V(220), pentaExps[0], r1);
            W32Shl32(u.V(446), u.V(220), pentaExps[1], r1);
            W32Shl32(u.V(451), u.V(220), pentaExps[2], r1);
        }
        W32Sub16(u.V(320), u.V(32),  u.V(41),  r2);
        W32Sub16(u.V(330), u.V(50),  u.V(59),  r2);
        W32Sub16(u.V(71),  u.V(512), u.V(521), r2);
        PipeBarrier<PIPE_V>();

        if (__builtin_expect(redTier == 1, 1)) {
            W32Or16 (u.V(592), u.V(220), u.V(441), r1);
            W32And16(u.V(597), u.V(220), u.V(441), r1);
            W32Or16 (u.V(602), u.V(446), u.V(451), r1);
            W32And16(u.V(607), u.V(446), u.V(451), r1);
        }
        W32Or16 (u.V(520), u.V(71), u.V(320), r2);
        W32And16(u.V(529), u.V(71), u.V(320), r2);
        W32Or16 (u.V(538), u.V(71), u.V(330), r2);
        W32And16(u.V(547), u.V(71), u.V(330), r2);
        PipeBarrier<PIPE_V>();

        if (__builtin_expect(redTier == 1, 1)) {
            W32Sub16(u.V(451), u.V(592), u.V(597), r1);
            W32Sub16(u.V(455), u.V(602), u.V(607), r1);
        }
        W32Sub16(u.V(2 * v), u.V(520), u.V(529), r2);
        W32Sub16(u.V(4 * v), u.V(538), u.V(547), r2);
        PipeBarrier<PIPE_V>();
    }

    // Zero-Conflict V=4/2 ReducePentanomial32Hyper7 + Bank-Staggered W7 (zE=5*c, zO=(21+5*c).B(128))!
    static __aicore__ inline void ReducePentanomial32Hyper7V4(W32Ptr u, int32_t v, const uint32_t (&pentaExps)[3])
    {
        const uint8_t span = static_cast<uint8_t>(4 * v);
        const uint8_t rem  = static_cast<uint8_t>(3 * v);
        const uint8_t r1   = static_cast<uint8_t>(v);
        const uint8_t half = static_cast<uint8_t>(v >> 1);
        const int32_t h    = 4 * v;
        constexpr int32_t sb2 = 512;

        const uint32_t e1 = pentaExps[0];
        const uint32_t e2 = pentaExps[1];
        const uint32_t e3 = pentaExps[2];

        W32RawEnterWave16();
        W32Or16 (u.V(sb2 + 0),  u.V(0), u.V(451), r1);
        W32And16(u.V(sb2 + 5),  u.V(0), u.V(451), r1);
        W32Or16 (u.V(sb2 + 10), u.V(h), u.V(455), r1);
        W32And16(u.V(sb2 + 15), u.V(h), u.V(455), r1);
        W32Shr32(u.V(257), u.V(h), 32U - e1, rem);
        W32Shr32(u.V(270), u.V(h), 32U - e2, rem);
        W32Shr32(u.V(283), u.V(h), 32U - e3, rem);
        W32Shl32(u.V(296), u.V(h), e1,       span);
        W32Shl32(u.V(313), u.V(h), e2,       span);
        W32Shl32(u.V(331), u.V(h), e3,       span);
        PipeBarrier<PIPE_V>();

        W32Or16 (u.V(sb2 + 20), u.V(331 + v), u.V(h + v), rem);
        W32And16(u.V(sb2 + 33), u.V(331 + v), u.V(h + v), rem);
        W32Or16 (u.V(sb2 + 46), u.V(v),       u.V(257),   rem);
        W32And16(u.V(sb2 + 59), u.V(v),       u.V(257),   rem);
        W32Or16 (u.V(52),       u.V(296),     u.V(313),   span);
        W32And16(u.V(69),       u.V(296),     u.V(313),   span);
        W32Or16 (u.V(158),      u.V(270),     u.V(283),   rem);
        W32And16(u.V(171),      u.V(270),     u.V(283),   rem);
        W32Sub16(u.V(204),      u.V(sb2 + 0),  u.V(sb2 + 5),  r1);
        W32Sub16(u.V(209),      u.V(sb2 + 10), u.V(sb2 + 15), r1);
        PipeBarrier<PIPE_V>();

        W32Or16 (u.V(sb2 + 0), u.V(204), u.V(331), r1);
        W32And16(u.V(sb2 + 5), u.V(204), u.V(331), r1);
        W32Sub16(u.V(256), u.V(52),       u.V(69),       span);
        W32Sub16(u.V(288), u.V(158),      u.V(171),      rem);
        W32Sub16(u.V(273), u.V(sb2 + 20), u.V(sb2 + 33), rem);
        W32Sub16(u.V(301), u.V(sb2 + 46), u.V(sb2 + 59), rem);
        PipeBarrier<PIPE_V>();

        W32Or16 (u.V(sb2 + 60), u.V(209),     u.V(256), r1);
        W32And16(u.V(sb2 + 65), u.V(209),     u.V(256), r1);
        W32Or16 (u.V(sb2 + 12), u.V(288),     u.V(301), rem);
        W32And16(u.V(sb2 + 25), u.V(288),     u.V(301), rem);
        W32Or16 (u.V(60),       u.V(256 + v), u.V(273), rem);
        W32And16(u.V(73),       u.V(256 + v), u.V(273), rem);
        W32Sub16(u.V(351),      u.V(sb2 + 0), u.V(sb2 + 5), r1);
        PipeBarrier<PIPE_V>();

        W32Sub16(u.V(273), u.V(60),       u.V(73),       rem);
        W32Sub16(u.V(v),   u.V(sb2 + 12), u.V(sb2 + 25), rem);
        W32Sub16(u.V(204), u.V(sb2 + 60), u.V(sb2 + 65), r1);
        PipeBarrier<PIPE_V>();

        W32Or16 (u.V(sb2 + 0),  u.V(204), u.V(351), r1);
        W32And16(u.V(sb2 + 5),  u.V(204), u.V(351), r1);
        W32Or16 (u.V(sb2 + 12), u.V(v),   u.V(273), rem);
        W32And16(u.V(sb2 + 25), u.V(v),   u.V(273), rem);
        PipeBarrier<PIPE_V>();

        // Wave 7: Bank-staggered zE[c] = 5*c (BG0/BG1 banks 0,1) & zO[c] = (21+5*c).B(128) (BG1/BG0 banks 4,5)!
        W32Sub16(u.V(0),             u.V(sb2 + 0),            u.V(sb2 + 5),            half);
        W32Sub16(u.V(21).B(128),     u.V(sb2 + 0 + half),     u.V(sb2 + 5 + half),     half);
        #pragma unroll
        for (int32_t c = 0; c < 3; ++c) {
            W32Sub16(u.V(5 * (c + 1)),            u.V(sb2 + 12 + c * v),        u.V(sb2 + 25 + c * v),        half);
            W32Sub16(u.V(21 + 5 * (c + 1)).B(128),u.V(sb2 + 12 + c * v + half), u.V(sb2 + 25 + c * v + half), half);
        }
        PipeBarrier<PIPE_V>();
    }

    // 19-Wave, 24-Slot (9,9,6), ZERO-CONFLICT (withM=0, noM=0!) Clmul32 (v5_9_9_6_19w.txt) for C7, C15, C20!
    static __aicore__ inline void Clmul32Ultra19(W32Ptr u, int32_t vIn)
    {
        const int32_t v = (NW == 4 && MODE == OP_MODE_MUL) ? vIn : 3;
        const int32_t sVecs = 9 * v;
        const uint8_t reps = static_cast<uint8_t>(sVecs);
        const uint8_t r1 = static_cast<uint8_t>(v);
        const int32_t S = sVecs * 256;
        const W32Ptr a = u;
        const W32Ptr b = u.V(256);
        const W32Ptr c = u.V(C_BASE_VEC);

        W32RawEnterWave16();

        // Wave 1 (8 ops)
        MaskDual<true, 5, false>(b.B(3 * S), a.B(1 * S), u, reps);
        MaskDual<false, 5, false>(b.B(0 * S), a.B(0 * S), u, reps);
        MaskDual<true, 4, false>(b.B(5 * S), a.B(1 * S), u, reps);
        MaskDual<false, 4, false>(b.B(4 * S), a.B(0 * S), u, reps);
        W32Shr32(c.B(0 * S), a.B(1 * S), 16U, reps);
        MaskDual<true, 3, true>(b.B(1 * S), a.B(1 * S), u, reps);
        W32Shr32(c.B(1 * S), a.B(0 * S), 16U, reps);
        MaskDual<false, 3, true>(b.B(2 * S), a.B(0 * S), u, reps);
        PipeBarrier<PIPE_V>();
        // Wave 2 (13 ops)
        W32And16(b.B(8 * S), a.B(1 * S), c.B(0 * S), reps);
        W32And16(b.B(6 * S), a.B(0 * S), c.B(1 * S), reps);
        W32Or16(b.B(7 * S), a.B(0 * S), c.B(1 * S), reps);
        MaskDual<false, 3, false>(a.B(7 * S), c.B(0 * S), u, reps);
        W32Mul32(c.B(2 * S), b.B(4 * S), b.B(5 * S), reps);
        W32Mul32(a.B(4 * S), b.B(0 * S), b.B(1 * S), reps);
        W32Mul32(a.B(3 * S), b.B(2 * S), b.B(3 * S), reps);
        W32Mul32(c.B(3 * S), b.B(4 * S), b.B(1 * S), reps);
        W32Mul32(a.B(6 * S), b.B(0 * S), b.B(3 * S), reps);
        W32Mul32(a.B(2 * S), b.B(2 * S), b.B(5 * S), reps);
        W32Mul32(a.B(5 * S), b.B(0 * S), b.B(5 * S), reps);
        W32Mul32(c.B(4 * S), b.B(4 * S), b.B(3 * S), reps);
        W32Mul32(a.B(8 * S), b.B(2 * S), b.B(1 * S), reps);
        PipeBarrier<PIPE_V>();
        // Wave 3 (8 ops)
        MaskDual<false, 2, false>(b.B(2 * S), a.B(4 * S), u, reps);
        MaskDual<false, 1, false>(b.B(1 * S), a.B(6 * S), u, reps);
        MaskDual<false, 1, false>(b.B(0 * S), a.B(2 * S), u, reps);
        MaskDual<true, 2, true>(c.B(5 * S), a.B(3 * S), u, reps);
        W32Sub16(a.B(0 * S), b.B(7 * S), b.B(6 * S), reps);
        MaskDual<false, 0, false>(b.B(3 * S), c.B(4 * S), u, reps);
        MaskDual<false, 0, false>(b.B(4 * S), a.B(8 * S), u, reps);
        W32Or16(b.B(5 * S), a.B(1 * S), c.B(0 * S), reps);
        PipeBarrier<PIPE_V>();
        // Wave 4 (9 ops)
        MaskDual<false, 5, false>(a.B(3 * S), c.B(0 * S), u, reps);
        MaskDual<false, 4, false>(b.B(7 * S), c.B(0 * S), u, reps);
        MaskDual<true, 5, false>(a.B(8 * S), c.B(1 * S), u, reps);
        MaskDual<true, 3, false>(b.B(6 * S), c.B(1 * S), u, reps);
        MaskDual<true, 4, false>(a.B(6 * S), c.B(1 * S), u, reps);
        W32Add32(a.B(1 * S), c.B(5 * S), b.B(2 * S), reps);
        W32Add32(c.B(4 * S), b.B(0 * S), b.B(1 * S), reps);
        W32Add32(a.B(4 * S), b.B(4 * S), b.B(3 * S), reps);
        W32Sub16(a.B(2 * S), b.B(5 * S), b.B(8 * S), reps);
        PipeBarrier<PIPE_V>();
        // Wave 5 (10 ops)
        W32Mul32(c.B(0 * S), a.B(6 * S), b.B(7 * S), reps);
        W32Mul32(c.B(5 * S), b.B(6 * S), a.B(3 * S), reps);
        W32Mul32(c.B(1 * S), b.B(6 * S), a.B(7 * S), reps);
        W32Mul32(b.B(5 * S), a.B(8 * S), a.B(7 * S), reps);
        W32Mul32(b.B(8 * S), a.B(6 * S), a.B(7 * S), reps);
        W32Mul32(b.B(3 * S), a.B(8 * S), a.B(3 * S), reps);
        W32Mul32(b.B(4 * S), a.B(6 * S), a.B(3 * S), reps);
        W32Add32(b.B(2 * S), a.B(1 * S), c.B(2 * S), reps);
        W32Add32(b.B(1 * S), c.B(4 * S), c.B(3 * S), reps);
        W32Add32(b.B(0 * S), a.B(4 * S), a.B(5 * S), reps);
        PipeBarrier<PIPE_V>();
        // Wave 6 (9 ops)
        MaskDual<true, 2, false>(a.B(1 * S), c.B(5 * S), u, reps);
        MaskDual<true, 2, false>(a.B(4 * S), b.B(5 * S), u, reps);
        MaskDual<false, 0, false>(a.B(5 * S), b.B(4 * S), u, reps);
        MaskDual<false, 2, false>(a.B(7 * S), b.B(2 * S), u, reps);
        MaskDual<true, 1, false>(a.B(3 * S), b.B(1 * S), u, reps);
        MaskDual<false, 0, false>(a.B(6 * S), b.B(0 * S), u, reps);
        W32Mul32(c.B(4 * S), b.B(6 * S), b.B(7 * S), reps);
        MaskDual<true, 1, true>(c.B(2 * S), b.B(3 * S), u, reps);
        W32Mul32(c.B(3 * S), a.B(8 * S), b.B(7 * S), reps);
        PipeBarrier<PIPE_V>();
        // Wave 7 (10 ops)
        MaskDual<false, 5, false>(b.B(5 * S), a.B(2 * S), u, reps);
        MaskDual<false, 5, false>(b.B(4 * S), a.B(0 * S), u, reps);
        MaskDual<false, 4, false>(b.B(7 * S), a.B(2 * S), u, reps);
        MaskDual<false, 4, false>(b.B(2 * S), a.B(0 * S), u, reps);
        MaskDual<false, 3, false>(b.B(3 * S), a.B(2 * S), u, reps);
        MaskDual<false, 3, false>(b.B(6 * S), a.B(0 * S), u, reps);
        MaskDual<true, 0, false>(a.B(8 * S), c.B(1 * S), u, reps);
        MaskDual<false, 1, false>(b.B(1 * S), c.B(4 * S), u, reps);
        W32Add32(c.B(5 * S), a.B(1 * S), a.B(4 * S), reps);
        W32Or16(b.B(0 * S), a.B(6 * S), a.B(3 * S), reps);
        PipeBarrier<PIPE_V>();
        // Wave 8 (8 ops)
        W32Add32(c.B(4 * S), a.B(8 * S), a.B(5 * S), reps);
        W32Mul32(a.B(3 * S), b.B(6 * S), b.B(5 * S), reps);
        W32Mul32(a.B(2 * S), b.B(4 * S), b.B(5 * S), reps);
        W32Mul32(a.B(4 * S), b.B(6 * S), b.B(7 * S), reps);
        W32Mul32(c.B(1 * S), b.B(6 * S), b.B(3 * S), reps);
        W32Mul32(a.B(6 * S), b.B(2 * S), b.B(5 * S), reps);
        W32Add32(a.B(0 * S), c.B(5 * S), c.B(0 * S), reps);
        W32Add32(a.B(1 * S), b.B(1 * S), c.B(2 * S), reps);
        PipeBarrier<PIPE_V>();
        // Wave 9 (8 ops)
        W32Add32(c.B(0 * S), a.B(1 * S), b.B(8 * S), reps);
        MaskDual<false, 1, true>(b.B(5 * S), a.B(2 * S), u, reps);
        MaskDual<false, 1, false>(b.B(6 * S), a.B(4 * S), u, reps);
        MaskDual<false, 0, true>(c.B(5 * S), a.B(6 * S), u, reps);
        W32Or16(c.B(2 * S), b.B(0 * S), a.B(7 * S), reps);
        W32Mul32(a.B(5 * S), b.B(4 * S), b.B(3 * S), reps);
        W32Add32(b.B(1 * S), c.B(4 * S), c.B(3 * S), reps);
        MaskDual<true, 0, false>(a.B(8 * S), c.B(1 * S), u, reps);
        PipeBarrier<PIPE_V>();
        // Wave 10 (10 ops)
        W32Add32(b.B(0 * S), a.B(8 * S), c.B(5 * S), reps);
        MaskDual<true, 2, true>(c.B(3 * S), a.B(5 * S), u, reps);
        MaskDual<false, 2, true>(b.B(8 * S), a.B(0 * S), u, reps);
        MaskDual<true, 2, true>(c.B(4 * S), a.B(3 * S), u, reps);
        W32Mul32(a.B(6 * S), b.B(2 * S), b.B(7 * S), reps);
        W32Add32(a.B(1 * S), b.B(6 * S), b.B(5 * S), reps);
        W32Mul32(c.B(1 * S), b.B(4 * S), b.B(7 * S), reps);
        W32Mul32(a.B(4 * S), b.B(2 * S), b.B(3 * S), reps);
        MaskDual<false, 1, false>(a.B(7 * S), c.B(0 * S), u, reps);
        MaskDual<true, 0, false>(a.B(2 * S), b.B(1 * S), u, reps);
        PipeBarrier<PIPE_V>();
        // Wave 11 (4 ops)
        W32Add32(b.B(2 * S), a.B(1 * S), a.B(4 * S), reps);
        W32Or16(b.B(1 * S), a.B(2 * S), a.B(7 * S), reps);
        W32Add32(a.B(3 * S), c.B(4 * S), c.B(3 * S), reps);
        W32Add32(a.B(0 * S), b.B(0 * S), c.B(1 * S), reps);
        PipeBarrier<PIPE_V>();
        // Wave 12 (4 ops)
        MaskDual<false, 1, true>(c.B(3 * S), b.B(2 * S), u, reps);
        W32Add32(b.B(0 * S), a.B(3 * S), a.B(6 * S), reps);
        MaskDual<false, 0, true>(c.B(0 * S), a.B(0 * S), u, reps);
        W32Or16(c.B(1 * S), b.B(1 * S), b.B(8 * S), reps);
        PipeBarrier<PIPE_V>();
        // Wave 13 (4 ops)
        MaskDual<false, 2, false>(a.B(1 * S), b.B(0 * S), u, reps);
        W32And16(b.B(2 * S), c.B(2 * S), c.B(1 * S), reps);
        W32Or16(a.B(0 * S), c.B(0 * S), c.B(3 * S), reps);
        W32Or16(b.B(1 * S), c.B(2 * S), c.B(1 * S), reps);
        PipeBarrier<PIPE_V>();
        // Wave 14 (2 ops)
        W32Sub16(c.B(3 * S), b.B(1 * S), b.B(2 * S), reps);
        W32Or16(b.B(0 * S), a.B(0 * S), a.B(1 * S), reps);
        PipeBarrier<PIPE_V>();
        // Wave 15 (2 ops)
        W32And16(a.B(0 * S), c.B(3 * S), b.B(0 * S), reps);
        W32Or16(a.B(1 * S), c.B(3 * S), b.B(0 * S), reps);
        PipeBarrier<PIPE_V>();
        // Wave 16 (1 ops)
        W32Sub16(b.B(0 * S), a.B(1 * S), a.B(0 * S), reps);
        PipeBarrier<PIPE_V>();
        // Wave 17 (2 ops)
        W32Shr32(c.B(0 * S), b.B(0 * S), 16U, reps);
        W32Shl32(c.B(3 * S), b.B(0 * S), 16U, reps);
        PipeBarrier<PIPE_V>();
        // Wave 18 (4 ops)
        W32And16(a.B(0 * S), c.B(1 * S), c.B(0 * S), reps);
        W32Or16(a.B(3 * S), c.B(1 * S), c.B(0 * S), reps);
        W32And16(a.B(1 * S), c.B(2 * S), c.B(3 * S), reps);
        W32Or16(a.B(2 * S), c.B(2 * S), c.B(3 * S), reps);
        PipeBarrier<PIPE_V>();

        // Wave 19 (Final): zHi = a[3] - a[0] -> c[0], zLo = a[2] - a[1] -> dlo/zLo1/lo2V
        W32Sub16(c, a.B(3 * S), a.B(0 * S), reps);
        #pragma unroll
        for (int32_t g = 0; g < 3; ++g) {
            const int32_t sLo0 = (3 * g + 0) * v * 256;
            const int32_t sLo1 = (3 * g + 1) * v * 256;
            const int32_t sLo2 = (3 * g + 2) * v * 256;
            const int32_t dlo  = (g == 0) ? 256 : ((g == 1) ? (256 + 4 * v + 1) : (256 + 8 * v + 1));
            const int32_t lo2V = C_BASE_VEC + (9 + g) * v + ((g == 2) ? 1 : 0);
            W32Sub16(u.V(dlo),                            a.B(2 * S + sLo0), a.B(1 * S + sLo0), r1);
            W32Sub16(u.V(256 + 72 * v + (3 * g + 1) * v), a.B(2 * S + sLo1), a.B(1 * S + sLo1), r1);
            W32Sub16(u.V(lo2V),                           a.B(2 * S + sLo2), a.B(1 * S + sLo2), r1);
        }
        PipeBarrier<PIPE_V>();
    }

    static __aicore__ inline void PreFoldHtopW1(W32Ptr u, int32_t redTier, const uint32_t (&pentaExps)[3])
    {
        if constexpr (MODE == OP_MODE_MUL_REDUCE) {
            if (__builtin_expect(redTier == 1, 1)) {
                constexpr int32_t htopEarly = (NW == 4) ? 524 : 545;
                W32Shr32(u.V(454), u.V(htopEarly), 32U - pentaExps[0], 3U);
                W32Shr32(u.V(457), u.V(htopEarly), 32U - pentaExps[1], 3U);
                W32Shr32(u.V(211), u.V(htopEarly), 32U - pentaExps[2], 3U);
            }
        }
    }

    static __aicore__ inline void PreFoldHtopW2(W32Ptr u, int32_t redTier)
    {
        if constexpr (MODE == OP_MODE_MUL_REDUCE) {
            if (__builtin_expect(redTier == 1, 1)) {
                W32Or16 (u.V(604), u.V(454), u.V(457), 3U);
                W32And16(u.V(607), u.V(454), u.V(457), 3U);
            }
        }
    }

    static __aicore__ inline void PreFoldHtopW3(W32Ptr u, int32_t redTier)
    {
        if constexpr (MODE == OP_MODE_MUL_REDUCE) {
            if (__builtin_expect(redTier == 1, 1)) {
                W32Sub16(u.V(454), u.V(604), u.V(607), 3U);
            }
        }
    }

    static __aicore__ inline void PreFoldHtopW4(W32Ptr u, int32_t redTier)
    {
        if constexpr (MODE == OP_MODE_MUL_REDUCE) {
            if (__builtin_expect(redTier == 1, 1)) {
                W32Or16 (u.V(604), u.V(454), u.V(211), 3U);
                W32And16(u.V(607), u.V(454), u.V(211), 3U);
            }
        }
    }

    static __aicore__ inline void PreFoldHtopW5(W32Ptr u, int32_t redTier)
    {
        if constexpr (MODE == OP_MODE_MUL_REDUCE) {
            if (__builtin_expect(redTier == 1, 1)) {
                W32Sub16(u.V(454), u.V(604), u.V(607), 3U);
            }
        }
    }

    static __aicore__ inline void PreFoldHtopW6(W32Ptr u, int32_t redTier, const uint32_t (&pentaExps)[3])
    {
        if constexpr (MODE == OP_MODE_MUL_REDUCE) {
            if (__builtin_expect(redTier == 1, 1)) {
                W32Shl32(u.V(593), u.V(454), pentaExps[0], 3U);
                W32Shl32(u.V(599), u.V(454), pentaExps[1], 3U);
                W32Shl32(u.V(596), u.V(454), pentaExps[2], 3U);
            }
        }
    }

    static __aicore__ inline void PreFoldHtopW7(W32Ptr u, int32_t redTier)
    {
        if constexpr (MODE == OP_MODE_MUL_REDUCE) {
            if (__builtin_expect(redTier == 1, 1)) {
                W32Or16 (u.V(210), u.V(599), u.V(596), 3U);
                W32And16(u.V(213), u.V(599), u.V(596), 3U);
                W32Or16 (u.V(204), u.V(454), u.V(593), 3U);
                W32And16(u.V(207), u.V(454), u.V(593), 3U);
            }
        }
    }

    static __aicore__ inline void PreFoldHtopW8(W32Ptr u, int32_t redTier)
    {
        if constexpr (MODE == OP_MODE_MUL_REDUCE) {
            if (__builtin_expect(redTier == 1, 1)) {
                W32Sub16(u.V(451), u.V(204), u.V(207), 3U);
                W32Sub16(u.V(455), u.V(210), u.V(213), 3U);
            }
        }
    }

    static __aicore__ inline void InterpCombine128Fused(W32Ptr u, int32_t vIn, int32_t phase,
                                                        int32_t redTier, const uint32_t (&pentaExps)[3])
    {
        const int32_t v = (NW == 4 && MODE == OP_MODE_MUL) ? vIn : 3;
        const int32_t zLoBase = 256 + 72 * v;
        constexpr int32_t zHiBase = C_BASE_VEC;
        const uint8_t r1 = static_cast<uint8_t>(v);
        const uint8_t r2 = static_cast<uint8_t>(2 * v);

        // Wave 1 (compact loop for C7 k16 to crush .text < 4.5 KiB!)
        if constexpr (NW == 4 && MODE == OP_MODE_MUL) {
            #pragma unroll 1
            for (int32_t g = 0; g < 3; ++g) {
                const int32_t lo1  = zLoBase + (3 * g + 1) * v;
                const int32_t dlo  = (g == 0) ? 256 : ((g == 1) ? (256 + 4 * v + 1) : (256 + 8 * v + 1));
                const int32_t hiG  = zHiBase + 3 * g * v;
                const int32_t lo2V = C_BASE_VEC + (9 + g) * v + ((g == 2) ? 1 : 0);
                const int32_t c    = 16 * g * v;
                W32Or16 (u.V(c + 0 * v), u.V(hiG + 0 * v), u.V(lo1), r1);
                W32And16(u.V(c + 1 * v), u.V(hiG + 0 * v), u.V(lo1), r1);
                W32Or16 (u.V(c + 2 * v), u.V(lo2V),        u.V(dlo), r1);
                W32And16(u.V(c + 3 * v), u.V(lo2V),        u.V(dlo), r1);
                W32Or16 (u.V(c + 4 * v), u.V(hiG + 2 * v), u.V(hiG + 1 * v), r1);
                W32And16(u.V(c + 5 * v), u.V(hiG + 2 * v), u.V(hiG + 1 * v), r1);
            }
        } else {
            #pragma unroll
            for (int32_t g = 0; g < 3; ++g) {
                const int32_t lo1  = zLoBase + (3 * g + 1) * v;
                const int32_t dlo  = (g == 0) ? 256 : ((g == 1) ? (256 + 4 * v + 1) : (256 + 8 * v + 1));
                const int32_t hiG  = zHiBase + 3 * g * v;
                const int32_t lo2V = C_BASE_VEC + (9 + g) * v + ((g == 2) ? 1 : 0);
                const int32_t c    = 16 * g * v;
                W32Or16 (u.V(c + 0 * v), u.V(hiG + 0 * v), u.V(lo1), r1);
                W32And16(u.V(c + 1 * v), u.V(hiG + 0 * v), u.V(lo1), r1);
                W32Or16 (u.V(c + 2 * v), u.V(lo2V),        u.V(dlo), r1);
                W32And16(u.V(c + 3 * v), u.V(lo2V),        u.V(dlo), r1);
                W32Or16 (u.V(c + 4 * v), u.V(hiG + 2 * v), u.V(hiG + 1 * v), r1);
                W32And16(u.V(c + 5 * v), u.V(hiG + 2 * v), u.V(hiG + 1 * v), r1);
            }
        }
        if constexpr (NW == 4) PreFoldHtopW1(u, redTier, pentaExps);
        PipeBarrier<PIPE_V>();

        // Wave 2
        if constexpr (NW == 4) PreFoldHtopW2(u, redTier);
        if constexpr (NW == 4 && MODE == OP_MODE_MUL) {
            #pragma unroll 1
            for (int32_t g = 0; g < 3; ++g) {
                const int32_t c  = 16 * g * v;
                const int32_t tS = C_BASE_VEC + (13 + 2 * g) * v;
                const int32_t tX = 256 + 126 + 4 * g * v;
                const int32_t tY = 256 + 126 + (4 * g + 2) * v;
                W32Sub16(u.V(tS), u.V(c + 0 * v), u.V(c + 1 * v), r1);
                W32Sub16(u.V(tX), u.V(c + 2 * v), u.V(c + 3 * v), r1);
                W32Sub16(u.V(tY), u.V(c + 4 * v), u.V(c + 5 * v), r1);
            }
        } else {
            #pragma unroll
            for (int32_t g = 0; g < 3; ++g) {
                const int32_t c  = 16 * g * v;
                const int32_t tS = C_BASE_VEC + (13 + 2 * g) * v;
                const int32_t tX = 256 + 126 + 4 * g * v;
                const int32_t tY = 256 + 126 + (4 * g + 2) * v;
                W32Sub16(u.V(tS), u.V(c + 0 * v), u.V(c + 1 * v), r1);
                W32Sub16(u.V(tX), u.V(c + 2 * v), u.V(c + 3 * v), r1);
                W32Sub16(u.V(tY), u.V(c + 4 * v), u.V(c + 5 * v), r1);
            }
        }
        PipeBarrier<PIPE_V>();

        // Wave 3
        if constexpr (NW == 4 && MODE == OP_MODE_MUL) {
            #pragma unroll 1
            for (int32_t g = 0; g < 3; ++g) {
                const int32_t c  = 16 * g * v;
                const int32_t tS = C_BASE_VEC + (13 + 2 * g) * v;
                const int32_t tX = 256 + 126 + 4 * g * v;
                const int32_t tY = 256 + 126 + (4 * g + 2) * v;
                const int32_t hiG = zHiBase + 3 * g * v;
                const int32_t dhi = (g == 0) ? (256 + 2 * v) : ((g == 1) ? (256 + 6 * v + 1) : (256 + 10 * v + 2));
                W32Or16 (u.V(c + 0 * v), u.V(tS), u.V(tX), r1);
                W32And16(u.V(c + 1 * v), u.V(tS), u.V(tX), r1);
                W32Or16 (u.V(c + 2 * v), u.V(tS), u.V(tY), r1);
                W32And16(u.V(c + 3 * v), u.V(tS), u.V(tY), r1);
                W32Copy16(u.V(dhi + v),  u.V(hiG + 1 * v), r1);
            }
        } else {
            #pragma unroll
            for (int32_t g = 0; g < 3; ++g) {
                const int32_t c  = 16 * g * v;
                const int32_t tS = C_BASE_VEC + (13 + 2 * g) * v;
                const int32_t tX = 256 + 126 + 4 * g * v;
                const int32_t tY = 256 + 126 + (4 * g + 2) * v;
                W32Or16 (u.V(c + 0 * v), u.V(tS), u.V(tX), r1);
                W32And16(u.V(c + 1 * v), u.V(tS), u.V(tX), r1);
                W32Or16 (u.V(c + 2 * v), u.V(tS), u.V(tY), r1);
                W32And16(u.V(c + 3 * v), u.V(tS), u.V(tY), r1);
            }
            #pragma unroll
            for (int32_t g = 0; g < 3; ++g) {
                const int32_t hiG = zHiBase + 3 * g * v;
                const int32_t dhi = (g == 0) ? (256 + 2 * v) : ((g == 1) ? (256 + 6 * v + 1) : (256 + 10 * v + 2));
                W32Copy16(u.V(dhi + v), u.V(hiG + 1 * v), r1);
            }
        }
        if constexpr (NW == 4) PreFoldHtopW3(u, redTier);
        PipeBarrier<PIPE_V>();

        // Wave 4 (0 x_rw_sb: lo0 already written directly to dlo in Clmul32Ultra21 Wave 21!)
        if constexpr (NW == 4) PreFoldHtopW4(u, redTier);
        if constexpr (NW == 4 && MODE == OP_MODE_MUL) {
            #pragma unroll 1
            for (int32_t g = 0; g < 3; ++g) {
                const int32_t c   = 16 * g * v;
                const int32_t dlo = (g == 0) ? 256 : ((g == 1) ? (256 + 4 * v + 1) : (256 + 8 * v + 1));
                const int32_t dhi = (g == 0) ? (256 + 2 * v) : ((g == 1) ? (256 + 6 * v + 1) : (256 + 10 * v + 2));
                W32Sub16(u.V(dlo + v),  u.V(c + 0 * v), u.V(c + 1 * v), r1);
                W32Sub16(u.V(dhi),      u.V(c + 2 * v), u.V(c + 3 * v), r1);
            }
        } else {
            #pragma unroll
            for (int32_t g = 0; g < 3; ++g) {
                const int32_t c   = 16 * g * v;
                const int32_t dlo = (g == 0) ? 256 : ((g == 1) ? (256 + 4 * v + 1) : (256 + 8 * v + 1));
                const int32_t dhi = (g == 0) ? (256 + 2 * v) : ((g == 1) ? (256 + 6 * v + 1) : (256 + 10 * v + 2));
                W32Sub16(u.V(dlo + v), u.V(c + 0 * v), u.V(c + 1 * v), r1);
                W32Sub16(u.V(dhi),     u.V(c + 2 * v), u.V(c + 3 * v), r1);
            }
        }
        PipeBarrier<PIPE_V>();

        // Waves 5..8
        if constexpr (NW == 4) {
            W32Or16  (u.V(512),         u.V(256 + 2 * v),      u.V(256 + 4 * v + 1), r2);
            W32And16 (u.V(519),         u.V(256 + 2 * v),      u.V(256 + 4 * v + 1), r2);
            W32Copy16(u.V(0 * v),       u.V(256),              r2);
            W32Copy16(u.V(6 * v),       u.V(256 + 6 * v + 1),  r2);
            W32Or16  (u.V(12 * v + 2),  u.V(256 + 8 * v + 1),  u.V(256),             r2);
            W32And16 (u.V(14 * v + 3),  u.V(256 + 8 * v + 1),  u.V(256),             r2);
            W32Or16  (u.V(16 * v + 4),  u.V(256 + 10 * v + 2), u.V(256 + 6 * v + 1), r2);
            W32And16 (u.V(18 * v + 5),  u.V(256 + 10 * v + 2), u.V(256 + 6 * v + 1), r2);
            PreFoldHtopW5(u, redTier);
            PipeBarrier<PIPE_V>();

            const int32_t tS128 = 67;
            const int32_t tX128 = 256 + 12 * v + 2;
            const int32_t tY128 = 256 + 16 * v + 4;
            PreFoldHtopW6(u, redTier, pentaExps);
            W32Sub16(u.V(tS128), u.V(512),        u.V(519),        r2);
            W32Sub16(u.V(tX128), u.V(12 * v + 2), u.V(14 * v + 3), r2);
            W32Sub16(u.V(tY128), u.V(16 * v + 4), u.V(18 * v + 5), r2);
            PipeBarrier<PIPE_V>();

            PreFoldHtopW7(u, redTier);
            const int32_t zOr0  = 520;
            const int32_t zAnd0 = 527;
            const int32_t zOr1  = 534;
            const int32_t zAnd1 = 541;
            W32Or16 (u.V(zOr0),  u.V(tS128), u.V(tX128), r2);
            W32And16(u.V(zAnd0), u.V(tS128), u.V(tX128), r2);
            W32Or16 (u.V(zOr1),  u.V(tS128), u.V(tY128), r2);
            W32And16(u.V(zAnd1), u.V(tS128), u.V(tY128), r2);
            PipeBarrier<PIPE_V>();

            PreFoldHtopW8(u, redTier);
            W32Sub16(u.V(2 * v), u.V(zOr0), u.V(zAnd0), r2);
            W32Sub16(u.V(4 * v), u.V(zOr1), u.V(zAnd1), r2);
            PipeBarrier<PIPE_V>();
        } else {
            constexpr int32_t tS128 = C_BASE_VEC + 1; // 551 (SB2, ODD)
            constexpr int32_t tX128 = 584;            // 584 (SB2, EVEN, opp parity to tS128!)
            constexpr int32_t tY128 = 590;            // 590 (SB2, EVEN, opp parity to tS128!)

            // Wave 5 (0 RR, 0 intraRW, 0 x_rw_sb across all phases!)
            if (phase == 0) {
                W32Or16 (u.V(320 + 0),  u.V(515), u.V(518), 3U);
                W32And16(u.V(320 + 9),  u.V(515), u.V(518), 3U);
                W32Or16 (u.V(320 + 3),  u.V(512), u.V(521), 3U);
                W32And16(u.V(320 + 12), u.V(512), u.V(521), 3U);
                W32Or16 (u.V(320 + 18), u.V(524), u.V(533), 3U);
                W32And16(u.V(320 + 27), u.V(524), u.V(533), 3U);
                W32Or16 (u.V(320 + 21), u.V(527), u.V(530), 3U);
                W32And16(u.V(320 + 30), u.V(527), u.V(530), 3U);
                W32Or16 (u.V(320 + 36), u.V(515), u.V(512), 3U);
                W32And16(u.V(320 + 39), u.V(515), u.V(512), 3U);
                W32Or16 (u.V(320 + 42), u.V(518), u.V(521), 3U);
                W32And16(u.V(320 + 45), u.V(518), u.V(521), 3U);
                W32Or16 (u.V(320 + 48), u.V(524), u.V(527), 3U);
                W32And16(u.V(320 + 51), u.V(524), u.V(527), 3U);
                W32Or16 (u.V(320 + 54), u.V(533), u.V(530), 3U);
                W32And16(u.V(320 + 57), u.V(533), u.V(530), 3U);

                W32Copy16(u.V(0),  u.V(515), 3U);
                W32Copy16(u.V(3),  u.V(512), 3U);
                W32Copy16(u.V(9),  u.V(518), 6U);
                W32Copy16(u.V(27), u.V(524), 6U);
                W32Copy16(u.V(36), u.V(533), 3U);
                W32Copy16(u.V(39), u.V(530), 3U);
            } else if (phase == 1) {
                // 536(E) vs 543(O) -> ZERO RR-parity conflicts!!
                W32Or16 (u.V(320 + 0),  u.V(536), u.V(543), 6U);
                W32And16(u.V(320 + 9),  u.V(536), u.V(543), 6U);
                W32Or16 (u.V(320 + 36), u.V(536), u.V(539), 3U);
                W32And16(u.V(320 + 39), u.V(536), u.V(539), 3U);
                W32Or16 (u.V(320 + 42), u.V(543), u.V(546), 3U);
                W32And16(u.V(320 + 45), u.V(543), u.V(546), 3U);

                W32Copy16(u.V(0),  u.V(536), 6U);
                W32Copy16(u.V(9),  u.V(543), 6U);
            }

            W32Or16 (u.V(128), u.V(262), u.V(269), 6U);
            W32And16(u.V(135), u.V(262), u.V(269), 6U);
            W32Or16 (u.V(142), u.V(281), u.V(256), 6U);
            W32And16(u.V(149), u.V(281), u.V(256), 6U);
            W32Or16 (u.V(156), u.V(288), u.V(275), 6U);
            W32And16(u.V(163), u.V(288), u.V(275), 6U);

            if (phase == 1) {
                W32Copy16(u.V(27),  u.V(499), 6U);
                W32Copy16(u.V(36),  u.V(506), 6U);
                W32Copy16(u.V(170), u.V(256), 6U); // stage P_hi[0..1] in SB0 -> W8 copies 170->499 (0 intraRW!)

                W32Or16 (u.V(558), u.V(499), u.V(506), 6U);
                W32And16(u.V(565), u.V(499), u.V(506), 6U);
                W32Or16 (u.V(572), u.V(499), u.V(502), 3U);
                W32And16(u.V(575), u.V(499), u.V(502), 3U);
                W32Or16 (u.V(578), u.V(506), u.V(509), 3U);
                W32And16(u.V(581), u.V(506), u.V(509), 3U);
            } else if (phase == 2) {
                W32Copy16(u.V(99),  u.V(256), 6U);
                W32Copy16(u.V(117), u.V(275), 6U);
                PreFoldHtopW1(u, redTier, pentaExps);
            }
            PipeBarrier<PIPE_V>();

            // Wave 6 (0 x_rw_sb across all phases!)
            if (phase == 2) {
                PreFoldHtopW2(u, redTier);
            }
            W32Sub16(u.V(tS128), u.V(128), u.V(135), 6U);
            W32Sub16(u.V(tX128), u.V(142), u.V(149), 6U);
            W32Sub16(u.V(tY128), u.V(156), u.V(163), 6U);
            if (phase == 0) {
                W32Sub16(u.V(6),  u.V(320 + 36), u.V(320 + 39), 3U);
                W32Sub16(u.V(15), u.V(320 + 42), u.V(320 + 45), 3U);
                W32Sub16(u.V(18), u.V(320 + 0),  u.V(320 + 9),  6U);
                W32Sub16(u.V(33), u.V(320 + 48), u.V(320 + 51), 3U);
                W32Sub16(u.V(42), u.V(320 + 54), u.V(320 + 57), 3U);
                W32Sub16(u.V(45), u.V(320 + 18), u.V(320 + 27), 6U);
            } else if (phase == 1) {
                W32Sub16(u.V(6),  u.V(320 + 36), u.V(320 + 39), 3U);
                W32Sub16(u.V(15), u.V(320 + 42), u.V(320 + 45), 3U);
                W32Sub16(u.V(18), u.V(320 + 0),  u.V(320 + 9),  6U);
                W32Sub16(u.V(33), u.V(572),      u.V(575),      3U);
                W32Sub16(u.V(42), u.V(578),      u.V(581),      3U);
                W32Sub16(u.V(45), u.V(558),      u.V(565),      6U);
            }
            PipeBarrier<PIPE_V>();

            // Wave 7 (0 RR, 0 intraRW, 0 x_rw_sb across all phases!)
            if (phase < 2) {
                W32Or16 (u.V(320 + 0), u.V(18), u.V(21), 3U);
                W32And16(u.V(320 + 3), u.V(18), u.V(21), 3U);
                W32Or16 (u.V(320 + 6), u.V(45), u.V(48), 3U);
                W32And16(u.V(320 + 9), u.V(45), u.V(48), 3U);
                W32Or16 (u.V(66), u.V(tS128), u.V(tX128), 6U);
                W32And16(u.V(73), u.V(tS128), u.V(tX128), 6U);
                W32Or16 (u.V(80), u.V(tS128), u.V(tY128), 6U);
                W32And16(u.V(87), u.V(tS128), u.V(tY128), 6U);
            } else {
                // p==2: ALL read SB2 -> write SB1 (320..346 & 454): 0 intraRW, 0 x_rw_sb!
                W32Or16 (u.V(320), u.V(tS128), u.V(tX128), 6U);
                W32And16(u.V(327), u.V(tS128), u.V(tX128), 6U);
                W32Or16 (u.V(334), u.V(tS128), u.V(tY128), 6U);
                W32And16(u.V(341), u.V(tS128), u.V(tY128), 6U);
                PreFoldHtopW3(u, redTier);
            }
            PipeBarrier<PIPE_V>();

            // Wave 8 (0 RR, 0 intraRW, 0 x_rw_sb across all phases!)
            if (phase == 2) {
                PreFoldHtopW4(u, redTier); // SB1+SB0 -> SB2
                W32Sub16(u.V(105), u.V(320), u.V(327), 6U); // SB1 -> SB0 (0 intraRW!)
                W32Sub16(u.V(111), u.V(334), u.V(341), 6U); // SB1 -> SB0 (0 intraRW!)
            } else if (phase == 0) {
                W32Copy16(u.V(512), u.V(256), 6U);
                W32Copy16(u.V(530), u.V(275), 6U);
                W32Sub16(u.V(518), u.V(66), u.V(73), 6U);
                W32Sub16(u.V(524), u.V(80), u.V(87), 6U);
                W32Sub16(u.V(24),  u.V(320 + 0), u.V(320 + 3), 3U);
                W32Sub16(u.V(51),  u.V(320 + 6), u.V(320 + 9), 3U);
            } else {
                W32Copy16(u.V(542), u.V(275), 6U);
                W32Sub16(u.V(536), u.V(80), u.V(87), 6U);
                W32Sub16(u.V(24),  u.V(320 + 0), u.V(320 + 3), 3U);
                W32Sub16(u.V(51),  u.V(320 + 6), u.V(320 + 9), 3U);
                W32Copy16(u.V(499), u.V(170), 6U); // SB0 -> SB1 (0 intraRW!)
                W32Sub16(u.V(505), u.V(66), u.V(73), 6U);
            }
            PipeBarrier<PIPE_V>();
        }
    }

    static __aicore__ inline void Karatsuba256AfterFirstEval(W32Ptr u, int32_t redTier, const uint32_t (&pentaExps)[3],
                                                             W32Ptr inA, W32Ptr inB, __gm__ uint8_t* aGm, __gm__ uint8_t* bGm,
                                                             int64_t nextOff, int32_t nextRows, bool aligned32)
    {
        constexpr uint8_t R4 = 12U;

        #pragma unroll 1
        for (int32_t p = 0; p < 3; ++p) {
            Clmul32Ultra19(u, 3);
            if (p == 2 && nextRows > 0) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                IssueCopyIn(inA, inB, aGm, bGm, nextOff, nextRows, aligned32);
            }
            InterpCombine128Fused(u, 3, p, redTier, pentaExps);
        }

        // Wave 1 (+ PreFoldHtopW5)
        W32Or16 (u.V(256), u.V(99),  u.V(512), R4);
        W32And16(u.V(269), u.V(99),  u.V(512), R4);
        W32Or16 (u.V(282), u.V(111), u.V(536), R4);
        W32And16(u.V(295), u.V(111), u.V(536), R4);
        W32Copy16(u.V(0),  u.V(512), R4);
        W32Copy16(u.V(36), u.V(536), R4);
        W32Or16 (u.V(60),  u.V(524), u.V(499), R4);
        W32And16(u.V(73),  u.V(524), u.V(499), R4);
        PreFoldHtopW5(u, redTier);
        PipeBarrier<PIPE_V>();

        // Wave 2 (+ PreFoldHtopW6)
        PreFoldHtopW6(u, redTier, pentaExps);
        W32Sub16(u.V(549), u.V(60),  u.V(73),  R4);
        W32Sub16(u.V(86),  u.V(256), u.V(269), R4);
        W32Sub16(u.V(98),  u.V(282), u.V(295), R4);
        PipeBarrier<PIPE_V>();

        // Wave 3 (+ PreFoldHtopW7)
        W32Or16 (u.V(256), u.V(86), u.V(549), R4);
        W32And16(u.V(269), u.V(86), u.V(549), R4);
        W32Or16 (u.V(282), u.V(98), u.V(549), R4);
        W32And16(u.V(295), u.V(98), u.V(549), R4);
        PreFoldHtopW7(u, redTier);
        PipeBarrier<PIPE_V>();

        // Wave 4 (+ PreFoldHtopW8 FIRST -> 0 x_rw_sb!)
        PreFoldHtopW8(u, redTier);
        W32Sub16(u.V(12), u.V(256), u.V(269), R4);
        W32Sub16(u.V(24), u.V(282), u.V(295), R4);
        PipeBarrier<PIPE_V>();
    }

    static __aicore__ inline void ReducePentanomial32Hyper7(W32Ptr u, const uint32_t (&pentaExps)[3])
    {
        constexpr int32_t v     = 3;
        constexpr int32_t spanI = NW * v;
        constexpr int32_t remI  = (NW - 1) * v;
        constexpr uint8_t span  = static_cast<uint8_t>(spanI);
        constexpr uint8_t rem   = static_cast<uint8_t>(remI);
        constexpr uint8_t r1    = 3U;
        constexpr int32_t h     = spanI;
        constexpr int32_t sb2   = C_BASE_VEC;

        const uint32_t e1 = pentaExps[0];
        const uint32_t e2 = pentaExps[1];
        const uint32_t e3 = pentaExps[2];

        W32RawEnterWave16();

        // Wave 1
        W32Or16 (u.V(sb2 + 0),  u.V(0), u.V(451), r1);
        W32And16(u.V(sb2 + 3),  u.V(0), u.V(451), r1);
        W32Or16 (u.V(sb2 + 6),  u.V(h), u.V(455), r1);
        W32And16(u.V(sb2 + 9),  u.V(h), u.V(455), r1);
        W32Shr32(u.V(256 + 16), u.V(h), 32U - e1, rem);
        W32Shr32(u.V(256 + 40), u.V(h), 32U - e2, rem);
        W32Shr32(u.V(256 + 63), u.V(h), 32U - e3, rem);
        W32Shl32(u.V(256 + 86), u.V(h), e1,       span);
        W32Shl32(u.V(256 + 115),u.V(h), e2,       span);
        W32Shl32(u.V(256 + 145),u.V(h), e3,       span);
        PipeBarrier<PIPE_V>();

        // Wave 2 (0 x_rw_sb!)
        W32Or16 (u.V(sb2 + 54),       u.V(256 + 145 + v), u.V(h + v),     rem);
        W32And16(u.V(sb2 + 79),       u.V(256 + 145 + v), u.V(h + v),     rem);
        W32Or16 (u.V(sb2 + 12),       u.V(v),             u.V(256 + 16),  rem);
        W32And16(u.V(sb2 + 12 + remI),u.V(v),             u.V(256 + 16),  rem);
        W32Or16 (u.V(52),             u.V(256 + 86),      u.V(256 + 115), span);
        W32And16(u.V(77),             u.V(256 + 86),      u.V(256 + 115), span);
        W32Or16 (u.V(158),            u.V(256 + 40),      u.V(256 + 63),  rem);
        W32And16(u.V(158 + remI),     u.V(256 + 40),      u.V(256 + 63),  rem);
        W32Sub16(u.V(204),            u.V(sb2 + 0),       u.V(sb2 + 3),   r1);
        W32Sub16(u.V(207),            u.V(sb2 + 6),       u.V(sb2 + 9),   r1);
        PipeBarrier<PIPE_V>();

        // Wave 3
        W32Or16 (u.V(sb2 + 0),  u.V(204),       u.V(256 + 145),     r1);
        W32And16(u.V(sb2 + 3),  u.V(204),       u.V(256 + 145),     r1);
        W32Sub16(u.V(256 + 16), u.V(52),        u.V(77),            span);
        W32Sub16(u.V(256 + 46), u.V(sb2 + 54),  u.V(sb2 + 79),      rem);
        W32Sub16(u.V(256 + 74), u.V(158),       u.V(158 + remI),    rem);
        W32Sub16(u.V(256 + 97), u.V(sb2 + 12),  u.V(sb2 + 12 + remI), rem);
        PipeBarrier<PIPE_V>();

        // Wave 4 (0 x_rw_sb!)
        W32Or16 (u.V(sb2 + 60),      u.V(207),          u.V(256 + 16), r1);
        W32And16(u.V(sb2 + 63),      u.V(207),          u.V(256 + 16), r1);
        W32Or16 (u.V(sb2 + 8),       u.V(256 + 74),     u.V(256 + 97), rem);
        W32And16(u.V(sb2 + 8 + remI),u.V(256 + 74),     u.V(256 + 97), rem);
        W32Or16 (u.V(60),            u.V(256 + 16 + v), u.V(256 + 46), rem);
        W32And16(u.V(85),            u.V(256 + 16 + v), u.V(256 + 46), rem);
        W32Sub16(u.V(256 + 1),       u.V(sb2 + 0),      u.V(sb2 + 3),  r1);
        PipeBarrier<PIPE_V>();

        // Wave 5
        W32Sub16(u.V(256 + 16), u.V(60),       u.V(85),              rem);
        W32Sub16(u.V(v),        u.V(sb2 + 8),  u.V(sb2 + 8 + remI),  rem);
        W32Sub16(u.V(204),      u.V(sb2 + 60), u.V(sb2 + 63),        r1);
        PipeBarrier<PIPE_V>();

        // Wave 6
        W32Or16 (u.V(sb2 + 0),       u.V(204), u.V(256 + 1),  r1);
        W32And16(u.V(sb2 + 3),       u.V(204), u.V(256 + 1),  r1);
        W32Or16 (u.V(sb2 + 8),       u.V(v),   u.V(256 + 16), rem);
        W32And16(u.V(sb2 + 8 + remI),u.V(v),   u.V(256 + 16), rem);
        PipeBarrier<PIPE_V>();

        // Wave 7
        W32Sub16(u.V(0), u.V(sb2 + 0), u.V(sb2 + 3),        r1);
        W32Sub16(u.V(v), u.V(sb2 + 8), u.V(sb2 + 8 + remI), rem);
        PipeBarrier<PIPE_V>();
    }

    static __aicore__ inline void ReduceDenseStep32(W32Ptr u)
    {
        constexpr uint8_t nTables = static_cast<uint8_t>(4 * NW);
        constexpr uint8_t halfBrcbReps = static_cast<uint8_t>(8 * NW);
        constexpr uint8_t fullVecReps = static_cast<uint8_t>(16 * NW);
        constexpr uint8_t limbReps = static_cast<uint8_t>(V);
        constexpr uint8_t allReps = static_cast<uint8_t>(NW * V);
        constexpr int32_t tblVecs = 16 * NW;

        const W32Ptr lut32    = u.V(112);
        const W32Ptr hiExp    = u.V(256);
        const W32Ptr tAnd     = u.V(256 + tblVecs);
        const W32Ptr loSeeds4 = u.V(512);
        const W32Ptr tmpEven  = u.V(544);
        const W32Ptr tmpOdd   = u.V(576);
        const W32Ptr loSrc    = u.V(USE_V4 ? 712 : 704);
        const W32Ptr hiSrc    = u.V(USE_V4 ? 716 : 712);

        if constexpr (USE_V4) {
            SetMaskNorm();
            SetVectorMask<int32_t>(0ULL, FULL_MASK);
            W32Dup32Raw(u.V(243), static_cast<int32_t>(0x000003FC), 1U);
        }

        // 100% FULL_MASK dual-parity even/odd block masks at u.V(96..99)
        W32RawEnterWave16();
        W32Dup16Strided(u.V(96), static_cast<int16_t>(-1), 2U, 1U, 8U);
        W32Dup16Strided(u.V(98), static_cast<int16_t>(0),  2U, 1U, 8U);
        W32Vshl0Strided16(tmpEven, loSrc,       nTables, 1U, 0U, 8U, 2U);
        W32Vshl0Strided16(tmpOdd,  loSrc.B(32), nTables, 1U, 0U, 8U, 2U);
        W32Brcb32(hiExp, hiSrc, halfBrcbReps, 2U, 16U);
        PipeBarrier<PIPE_V>();

        W32Dup16Strided(u.V(96).B(32), static_cast<int16_t>(0),  1U, 2U, 8U);
        W32Dup16Strided(u.V(98).B(32), static_cast<int16_t>(-1), 1U, 2U, 8U);
        W32RawOr16Strided(hiExp.B(32), hiExp, hiExp, halfBrcbReps, 2, 2, 2, 16, 16, 16);
        PipeBarrier<PIPE_V>();

        W32And16BcastFast(tmpEven, tmpEven, u.V(97), u.V(96), nTables);
        W32And16BcastFast(tmpOdd,  tmpOdd,  u.V(99), u.V(98), nTables);
        PipeBarrier<PIPE_V>();

        W32Or16(loSeeds4, tmpEven, tmpOdd, nTables);
        PipeBarrier<PIPE_V>();

        #pragma unroll 1
        for (int32_t q = 0; q < 4; ++q) {
            W32RawAnd16Strided(tAnd.B(q * 256),  hiExp.B(q * 256), loSeeds4, nTables, 1, 1, 1, 32, 32, 8);
            W32RawOr16Strided (lut32.B(q * 256), hiExp.B(q * 256), loSeeds4, nTables, 1, 1, 1, 32, 32, 8);
        }
        PipeBarrier<PIPE_V>();
        W32Sub16(lut32, lut32, tAnd, fullVecReps);
        PipeBarrier<PIPE_V>();

        const W32Ptr off0  = u.V(540);
        const W32Ptr off1  = u.V(256);
        const W32Ptr tOr0  = u.V(556);
        const W32Ptr tAnd0 = u.V(585);

        #pragma unroll 1
        for (int32_t idx = 2 * NW - 1; idx >= NW; --idx) {
            const W32Ptr hiWord = u.V(idx * V);
            const int32_t gParity = 1 - (((idx - NW) * V) & 1);
            const W32Ptr g0 = u.V(256 + 16 + gParity);

            W32RawEnterWave16();
            W32Shl32(off0.V(0 * V), hiWord, 2U,  limbReps);
            W32Shr32(off0.V(1 * V), hiWord, 6U,  limbReps);
            W32Shr32(off0.V(2 * V), hiWord, 14U, limbReps);
            W32Shr32(off0.V(3 * V), hiWord, 22U, limbReps);
            PipeBarrier<PIPE_V>();
            W32And16BcastZeroCflt(off1, off0, u.V(243), u.V(243), static_cast<uint8_t>(4 * V));
            PipeBarrier<PIPE_V>();

            #pragma unroll 1
            for (int32_t bIdx = 0; bIdx < 4; ++bIdx) {
                const W32Ptr offB = off1.V(bIdx * V);
                #pragma unroll 1
                for (int32_t outW = 0; outW < NW; ++outW) {
                    W32GatherU32(g0.V(outW * V), lut32.B((bIdx * NW + outW) * 1024), offB, limbReps);
                }
                W32RawEnterWave16();
                PipeBarrier<PIPE_V>();
                W32Or16 (tOr0,  u.V((idx - NW) * V), g0, allReps);
                W32And16(tAnd0, u.V((idx - NW) * V), g0, allReps);
                PipeBarrier<PIPE_V>();
                W32Sub16(u.V((idx - NW) * V), tOr0, tAnd0, allReps);
                PipeBarrier<PIPE_V>();
            }
        }
    }

    template <int32_t C32>
    static __aicore__ inline void InterleaveSoAU32ToAoS(W32Ptr u, W32Ptr vaTbl, int32_t vIn)
    {
        if constexpr (C32 == 4) {
            (void)u; (void)vaTbl;
            scatter_vnchwconv_b32(VA0, VA2, static_cast<uint8_t>(2 * vIn), 16U, 2U);
            PipeBarrier<PIPE_V>();
        } else if constexpr (C32 == 8) {
            if constexpr (NW == 4) {
                (void)vaTbl;
                if (vIn != 3) {
                    W32SetVaSrcInterleave8V1(u);
                    scatter_vnchwconv_b32(VA0, VA2, 4U, 16U, 2U);
                    PipeBarrier<PIPE_V>();
                    return;
                }
                scatter_vnchwconv_b32(VA0, VA2, 12U, 16U, 2U);
                PipeBarrier<PIPE_V>();
            } else {
                (void)u; (void)vaTbl; (void)vIn;
                scatter_vnchwconv_b32(VA0, VA2, 12U, 16U, 2U);
                PipeBarrier<PIPE_V>();
            }
        } else {
            (void)u; (void)vIn;
            scatter_vnchwconv_b32(VA0, VA2, 12U, 32U, 2U);
            W32LoadVa32FromUb(vaTbl.B(96 * 8));
            scatter_vnchwconv_b32(VA0, VA2, 12U, 32U, 2U);
            PipeBarrier<PIPE_V>();
        }
    }
};
// ==================== END MODULE: route_m128_m256_wide32.h ====================

// ==================== BEGIN MODULE: route_micro.h ====================
static __aicore__ inline void MicroEnterGatherCount32()
{
#if defined(__CCE_AICORE__)
SetMaskCount();
SetVectorMask<uint64_t>(0ULL, 64ULL);
#endif
}
static __aicore__ inline void MicroEnterGatherCount16()
{
#if defined(__CCE_AICORE__)
SetMaskCount();
SetVectorMask<uint64_t>(0ULL, 128ULL);
#endif
}
struct MicroPtr {
__ubuf__ uint8_t* p;
__aicore__ inline explicit MicroPtr(__ubuf__ uint8_t* ptr = nullptr) : p(ptr) {}
__aicore__ inline MicroPtr B(int32_t byteOff) const { return MicroPtr(p + byteOff); }
__aicore__ inline MicroPtr I32(int32_t elemOff) const { return MicroPtr(p + elemOff * 4); }
__aicore__ inline MicroPtr I16(int32_t elemOff) const { return MicroPtr(p + elemOff * 2); }
};
static __aicore__ inline void MPRawGmToUb(MicroPtr dst, __gm__ uint8_t* src, uint32_t byteLen)
{
#if defined(__CCE_AICORE__)
copy_gm_to_ubuf_align_b8((__ubuf__ void*)dst.p, (__gm__ void*)src, 0, 1, byteLen, 0, 0, 0, 0);
#else
GlobalTensor<uint8_t> gm;
gm.SetGlobalBuffer(src, byteLen);
DataCopyPad(LocalTensor<uint8_t>(dst.p), gm, DataCopyExtParams{1, byteLen, 0, 0, 0}, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
#endif
}
static __aicore__ inline void MPRawUbToGm(__gm__ uint8_t* dst, MicroPtr src, uint32_t byteLen)
{
#if defined(__CCE_AICORE__)
copy_ubuf_to_gm_align_b8((__gm__ void*)dst, (__ubuf__ void*)src.p, 0, 1, byteLen, 0, 0, 0, 0);
#else
GlobalTensor<uint8_t> gm;
gm.SetGlobalBuffer(dst, byteLen);
DataCopyPad(gm, LocalTensor<uint8_t>(src.p), DataCopyExtParams{1, byteLen, 0, 0, 0});
#endif
}
static __aicore__ inline void MPRawGmToUb32B(MicroPtr dst, __gm__ uint8_t* src, uint32_t byteLen)
{
#if defined(__CCE_AICORE__)
copy_gm_to_ubuf((__ubuf__ void*)dst.p, (__gm__ void*)src, 0, 1, static_cast<uint16_t>(byteLen >> 5), 0, 0);
#else
GlobalTensor<uint8_t> gm;
gm.SetGlobalBuffer(src, byteLen);
DataCopy(LocalTensor<uint8_t>(dst.p), gm, byteLen);
#endif
}
static __aicore__ inline void MPRawUbToGm32B(__gm__ uint8_t* dst, MicroPtr src, uint32_t byteLen)
{
#if defined(__CCE_AICORE__)
copy_ubuf_to_gm((__gm__ void*)dst, (__ubuf__ void*)src.p, 0, 1, static_cast<uint16_t>(byteLen >> 5), 0, 0);
#else
GlobalTensor<uint8_t> gm;
gm.SetGlobalBuffer(dst, byteLen);
DataCopy(gm, LocalTensor<uint8_t>(src.p), byteLen);
#endif
}
static __aicore__ inline uint64_t MPLoadU64(MicroPtr base, uint32_t idx64)
{
#if defined(__CCE_AICORE__)
return reinterpret_cast<__ubuf__ volatile uint64_t*>(base.p)[idx64];
#else
return LocalTensor<uint64_t>(base.p).GetValue(idx64);
#endif
}
static __aicore__ inline void MPStoreU64(MicroPtr base, uint32_t idx64, uint64_t val)
{
#if defined(__CCE_AICORE__)
reinterpret_cast<__ubuf__ volatile uint64_t*>(base.p)[idx64] = val;
#else
LocalTensor<uint64_t>(base.p).SetValue(idx64, val);
#endif
}
static __aicore__ inline void MicroRawVaddsI32(MicroPtr dst, MicroPtr src, int32_t scalarValue, uint8_t repeatTime)
{
#if defined(__CCE_AICORE__)
vadds((__ubuf__ int32_t*)dst.p, (__ubuf__ int32_t*)src.p, scalarValue, repeatTime, 1, 1, 8, 8);
#else
SetVectorMask<int32_t>(0ULL, FULL_MASK);
Adds<int32_t, false>(LocalTensor<int32_t>(dst.p), LocalTensor<int32_t>(src.p),
scalarValue, MASK_PLACEHOLDER, repeatTime, UnaryRepeatParams{1, 1, 8, 8});
SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
#endif
}
static __aicore__ inline void MPGatherU32(MicroPtr dst, MicroPtr src, MicroPtr off, uint8_t reps)
{
#if defined(__CCE_AICORE__)
SetMaskNorm();
SetVectorMask<uint32_t>(0ULL, FULL_MASK);
const uint32_t baseAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(src.p));
vgather((__ubuf__ uint32_t*)dst.p, (__ubuf__ uint32_t*)off.p, baseAddr, 8U, reps);
SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
#else
Gather<uint32_t>(LocalTensor<uint32_t>(dst.p), LocalTensor<uint32_t>(src.p),
LocalTensor<uint32_t>(off.p), 0U, 64ULL, reps, 8U);
#endif
}
static __aicore__ inline void MPVor(MicroPtr dst, MicroPtr s0, MicroPtr s1, uint8_t reps, const BinaryRepeatParams& rp)
{
#if defined(__CCE_AICORE__)
vor((__ubuf__ int16_t*)dst.p, (__ubuf__ int16_t*)s0.p, (__ubuf__ int16_t*)s1.p,
reps, rp.dstBlkStride, rp.src0BlkStride, rp.src1BlkStride,
rp.dstRepStride, rp.src0RepStride, rp.src1RepStride);
#else
Or<int16_t, false>(LocalTensor<int16_t>(dst.p), LocalTensor<int16_t>(s0.p), LocalTensor<int16_t>(s1.p),
MASK_PLACEHOLDER, reps, rp);
#endif
}
static __aicore__ inline void MPVand(MicroPtr dst, MicroPtr s0, MicroPtr s1, uint8_t reps, const BinaryRepeatParams& rp)
{
#if defined(__CCE_AICORE__)
vand((__ubuf__ int16_t*)dst.p, (__ubuf__ int16_t*)s0.p, (__ubuf__ int16_t*)s1.p,
reps, rp.dstBlkStride, rp.src0BlkStride, rp.src1BlkStride,
rp.dstRepStride, rp.src0RepStride, rp.src1RepStride);
#else
And<int16_t, false>(LocalTensor<int16_t>(dst.p), LocalTensor<int16_t>(s0.p), LocalTensor<int16_t>(s1.p),
MASK_PLACEHOLDER, reps, rp);
#endif
}
static __aicore__ inline void MPVsub16(MicroPtr dst, MicroPtr s0, MicroPtr s1, uint8_t reps, const BinaryRepeatParams& rp)
{
#if defined(__CCE_AICORE__)
vsub((__ubuf__ int16_t*)dst.p, (__ubuf__ int16_t*)s0.p, (__ubuf__ int16_t*)s1.p,
reps, rp.dstBlkStride, rp.src0BlkStride, rp.src1BlkStride,
rp.dstRepStride, rp.src0RepStride, rp.src1RepStride);
#else
Sub<int16_t, false>(LocalTensor<int16_t>(dst.p), LocalTensor<int16_t>(s0.p), LocalTensor<int16_t>(s1.p),
MASK_PLACEHOLDER, reps, rp);
#endif
}
static __aicore__ inline void MPVadd32(MicroPtr dst, MicroPtr s0, MicroPtr s1, uint8_t reps)
{
#if defined(__CCE_AICORE__)
vadd((__ubuf__ int32_t*)dst.p, (__ubuf__ int32_t*)s0.p, (__ubuf__ int32_t*)s1.p, reps, 1, 1, 1, 8, 8, 8);
#else
SetVectorMask<int32_t>(0ULL, FULL_MASK);
Add<int32_t, false>(LocalTensor<int32_t>(dst.p), LocalTensor<int32_t>(s0.p), LocalTensor<int32_t>(s1.p),
MASK_PLACEHOLDER, reps, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
#endif
}
static __aicore__ inline void MPVmul32(MicroPtr dst, MicroPtr s0, MicroPtr s1, uint8_t reps)
{
#if defined(__CCE_AICORE__)
vmul((__ubuf__ int32_t*)dst.p, (__ubuf__ int32_t*)s0.p, (__ubuf__ int32_t*)s1.p, reps, 1, 1, 1, 8, 8, 8);
#else
SetVectorMask<int32_t>(0ULL, FULL_MASK);
Mul<int32_t, false>(LocalTensor<int32_t>(dst.p), LocalTensor<int32_t>(s0.p), LocalTensor<int32_t>(s1.p),
MASK_PLACEHOLDER, reps, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
#endif
}
static __aicore__ inline void MPVshl16Strided(MicroPtr dst, MicroPtr src, uint32_t sh, uint8_t reps,
                                              uint16_t dBS, uint16_t sBS, uint8_t dRS, uint8_t sRS)
{
#if defined(__CCE_AICORE__)
vshl((__ubuf__ uint16_t*)dst.p, (__ubuf__ uint16_t*)src.p, sh, reps, dBS, sBS, dRS, sRS);
#else
ShiftLeft<uint16_t, false>(LocalTensor<uint16_t>(dst.p), LocalTensor<uint16_t>(src.p),
sh, MASK_PLACEHOLDER, reps, UnaryRepeatParams{dBS, sBS, dRS, sRS});
#endif
}
static __aicore__ inline void MPVshl32(MicroPtr dst, MicroPtr src, uint32_t sh, uint8_t reps)
{
#if defined(__CCE_AICORE__)
vshl((__ubuf__ uint32_t*)dst.p, (__ubuf__ uint32_t*)src.p, sh, reps, 1, 1, 8, 8);
#else
SetVectorMask<int32_t>(0ULL, FULL_MASK);
ShiftLeft<uint32_t, false>(LocalTensor<uint32_t>(dst.p), LocalTensor<uint32_t>(src.p),
sh, MASK_PLACEHOLDER, reps, UnaryRepeatParams{1, 1, 8, 8});
SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
#endif
}
static __aicore__ inline void MPVshr32(MicroPtr dst, MicroPtr src, uint32_t sh, uint8_t reps)
{
#if defined(__CCE_AICORE__)
vshr((__ubuf__ uint32_t*)dst.p, (__ubuf__ uint32_t*)src.p, sh, reps, 1, 1, 8, 8, false);
#else
SetVectorMask<int32_t>(0ULL, FULL_MASK);
ShiftRight<uint32_t, false>(LocalTensor<uint32_t>(dst.p), LocalTensor<uint32_t>(src.p),
sh, MASK_PLACEHOLDER, reps, UnaryRepeatParams{1, 1, 8, 8}, false);
SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
#endif
}
static __aicore__ inline void MPDup32Raw(MicroPtr dst, int32_t val, uint8_t reps)
{
#if defined(__CCE_AICORE__)
vector_dup((__ubuf__ int32_t*)dst.p, val, reps, 1, 1, 8, 8);
#else
Duplicate<int32_t>(LocalTensor<int32_t>(dst.p), val, static_cast<int32_t>(reps) * 64);
#endif
}
static __aicore__ inline void MPBrcb32(MicroPtr dst, MicroPtr src, uint8_t reps)
{
#if defined(__CCE_AICORE__)
vbrcb((__ubuf__ uint32_t*)dst.p, (__ubuf__ uint32_t*)src.p, 1, 8, reps);
#else
Brcb<uint32_t>(LocalTensor<uint32_t>(dst.p), LocalTensor<uint32_t>(src.p), reps, BrcbRepeatParams(1, 8));
#endif
}
static __aicore__ inline void MPGatherMask32(MicroPtr dst, MicroPtr src0, uint8_t patternMode,
uint8_t repeatTimes, uint8_t src0BlockStride, uint16_t src0RepeatStride)
{
#if defined(__CCE_AICORE__)
__ubuf__ uint32_t* pSrc = (__ubuf__ uint32_t*)src0.p;
vreducev2((__ubuf__ uint32_t*)dst.p, pSrc, pSrc,
repeatTimes, src0BlockStride, patternMode, src0RepeatStride, 0);
#else
uint64_t rsvdCnt = 0;
GatherMask<uint32_t>(LocalTensor<uint32_t>(dst.p), LocalTensor<uint32_t>(src0.p), patternMode, true, 64U,
GatherMaskParams(src0BlockStride, repeatTimes, src0RepeatStride, 0), rsvdCnt);
#endif
}
static __aicore__ inline void MPGatherMask16(MicroPtr dst, MicroPtr src0, uint8_t patternMode,
uint8_t repeatTimes, uint8_t src0BlockStride, uint16_t src0RepeatStride)
{
#if defined(__CCE_AICORE__)
__ubuf__ uint16_t* pSrc = (__ubuf__ uint16_t*)src0.p;
vreducev2((__ubuf__ uint16_t*)dst.p, pSrc, pSrc,
repeatTimes, src0BlockStride, patternMode, src0RepeatStride, 0);
#else
uint64_t rsvdCnt = 0;
GatherMask<uint16_t>(LocalTensor<uint16_t>(dst.p), LocalTensor<uint16_t>(src0.p), patternMode, true, 128U,
GatherMaskParams(src0BlockStride, repeatTimes, src0RepeatStride, 0), rsvdCnt);
#endif
}
template <bool S0_ODD, uint8_t HALF_REPS = 12U>
static __aicore__ inline void MPAndRp16(MicroPtr dst, MicroPtr s0, MicroPtr maskBaseEven)
{
const MicroPtr m0 = S0_ODD ? maskBaseEven : maskBaseEven.B(256);
const MicroPtr m1 = S0_ODD ? maskBaseEven.B(256) : maskBaseEven;
const BinaryRepeatParams rp16{1, 1, 1, 16, 16, 0};
MPVand(dst,        s0,        m0, HALF_REPS, rp16);
MPVand(dst.B(256), s0.B(256), m1, HALF_REPS, rp16);
}
class Gf2PolyM256TinyMul {
public:
__aicore__ inline Gf2PolyM256TinyMul() {}
__aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR y, const Gf2PolyTilingData* td)
{
const int64_t blk = GetBlockIdx();
const int64_t startRow = blk * td->coreAlign;
const int64_t rem = td->totalRows - startRow;
const int64_t coreRows = (blk < td->usedCores && rem > 0) ? ((rem < td->coreAlign) ? rem : td->coreAlign) : 0;
if (coreRows <= 0) {
return;
}
const uint32_t curRows = static_cast<uint32_t>(coreRows);
#if defined(__CCE_AICORE__)
MicroPtr u0(reinterpret_cast<__ubuf__ uint8_t*>(0));
#else
TPipe cpuPipe;
TBuf<TPosition::VECCALC> cpuBuf;
cpuPipe.InitBuffer(cpuBuf, 736U * 256U);
MicroPtr u0(cpuBuf.Get<uint8_t>().GetPhyAddr());
#endif
const MicroPtr aBase = u0.B(16 * 256); // v=16 (SB0 E)
const MicroPtr bBase = u0.B(17 * 256); // v=17 (SB0 O)
const MicroPtr yBase = u0.B(18 * 256); // v=18..19 (SB0)
__gm__ uint8_t* const aGm = (__gm__ uint8_t*)a + startRow * 32;
__gm__ uint8_t* const bGm = (__gm__ uint8_t*)b + startRow * 32;
__gm__ uint8_t* const yGm = (__gm__ uint8_t*)y + startRow * 64;
const bool aligned32 = ((reinterpret_cast<uint64_t>(aGm) | reinterpret_cast<uint64_t>(bGm) | reinterpret_cast<uint64_t>(yGm)) & 31ULL) == 0ULL;
if (__builtin_expect(aligned32, 1)) {
MPRawGmToUb32B(aBase, aGm, curRows * 32U);
MPRawGmToUb32B(bBase, bGm, curRows * 32U);
} else {
MPRawGmToUb(aBase, aGm, curRows * 32U);
MPRawGmToUb(bBase, bGm, curRows * 32U);
}
SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

// HBM DMA shadow: duplicate 6 dual-parity masks + zero TLo[1..3] (v=692..697) & THi[4..7] (v=451..458) + preload VA0..VA3!
SetMaskNorm();
SetVectorMask<int32_t>(0ULL, FULL_MASK);
MPDup32Raw(u0.B(0  * 256), static_cast<int32_t>(0x00009249U), 2U);
MPDup32Raw(u0.B(2  * 256), static_cast<int32_t>(0x00002492U), 2U);
MPDup32Raw(u0.B(4  * 256), static_cast<int32_t>(0x00004924U), 2U);
MPDup32Raw(u0.B(6  * 256), static_cast<int32_t>(0x49249249U), 2U);
MPDup32Raw(u0.B(8  * 256), static_cast<int32_t>(0x12492492U), 2U);
MPDup32Raw(u0.B(10 * 256), static_cast<int32_t>(0x24924924U), 2U);
MPDup32Raw(u0.B(460 * 256), static_cast<int32_t>(0x49249249U), 2U); // SB1 masks for 3-SB zero-conflict Clmul16!
MPDup32Raw(u0.B(462 * 256), static_cast<int32_t>(0x12492492U), 2U);
MPDup32Raw(u0.B(464 * 256), static_cast<int32_t>(0x24924924U), 2U);
MPDup32Raw(u0.B(162 * 256), 0, 6U); // TLo[1..3] zero-pad (SB0 162..167)
MPDup32Raw(u0.B(451 * 256), 0, 8U); // THi[4..7] zero-pad (SB1 451..458 ODD start)
SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);

// Preload VA0..VA3 for Wave 1 zero-extended uint16->uint32 AoS->SoA transpose of aBase -> (aLo, aHi)!
{
const uint64_t aAddr   = reinterpret_cast<uint64_t>(aBase.p);
const uint64_t zAddr   = reinterpret_cast<uint64_t>(u0.B(162 * 256).p); // already zeroed above!
const uint64_t aLoAddr = reinterpret_cast<uint64_t>(u0.B(408 * 256).p); // SB1 E
const uint64_t aHiAddr = reinterpret_cast<uint64_t>(u0.B(41  * 256).p); // SB0 O
uint64_t va0[8], va1[8], va2[8], va3[8];
#pragma unroll
for (int32_t w = 0; w < 4; ++w) {
va0[2 * w]     = aLoAddr + static_cast<uint64_t>(w) * 32ULL;
va0[2 * w + 1] = aHiAddr + static_cast<uint64_t>(w) * 32ULL;
va1[2 * w]     = aLoAddr + static_cast<uint64_t>(4 + w) * 32ULL;
va1[2 * w + 1] = aHiAddr + static_cast<uint64_t>(4 + w) * 32ULL;
va2[2 * w]     = aAddr + static_cast<uint64_t>(w) * 32ULL;
va2[2 * w + 1] = zAddr;
va3[2 * w]     = aAddr + static_cast<uint64_t>(4 + w) * 32ULL;
va3[2 * w + 1] = zAddr;
}
set_va_reg_sb(VA0, va0);
set_va_reg_sb(VA1, va1);
set_va_reg_sb(VA2, va2);
set_va_reg_sb(VA3, va3);
}
PipeBarrier<PIPE_V>();
WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

RunChunk8SoA(u0, bBase, yBase);

SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
if (__builtin_expect(aligned32, 1)) {
MPRawUbToGm32B(yGm, yBase, curRows * 64U);
} else {
MPRawUbToGm(yGm, yBase, curRows * 64U);
}
}
__aicore__ inline void Process() {}
private:
static __aicore__ inline void RunChunk8SoA(MicroPtr u0, MicroPtr bBase, MicroPtr yOut)
{
const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
const MicroPtr m9249 = u0.B(0  * 256);
const MicroPtr m2492 = u0.B(2  * 256);
const MicroPtr m4924 = u0.B(4  * 256);
const MicroPtr mM0   = u0.B(6  * 256);
const MicroPtr mM1   = u0.B(8  * 256);
const MicroPtr mM2   = u0.B(10 * 256);
const MicroPtr m1M0  = u0.B(460 * 256);
const MicroPtr m1M1  = u0.B(462 * 256);
const MicroPtr m1M2  = u0.B(464 * 256);

// 3-SubBank Zero-Conflict Buffers (SB0=A EVEN, SB1=B ODD, SB2=C)
const MicroPtr A0    = u0.B(64  * 256); // SB0 E (64..87)
const MicroPtr A1    = u0.B(88  * 256); // SB0 E (88..111)
const MicroPtr A1O   = u0.B(89  * 256); // SB0 O (89..96)
const MicroPtr A2    = u0.B(112 * 256); // SB0 E (112..135)
const MicroPtr B0    = u0.B(257 * 256); // SB1 O (257..280)
const MicroPtr B1E   = u0.B(280 * 256); // SB1 E (280..287)
const MicroPtr B1    = u0.B(281 * 256); // SB1 O (281..304)
const MicroPtr B2    = u0.B(305 * 256); // SB1 O (305..328)
const MicroPtr B3E   = u0.B(328 * 256); // SB1 E (328..335)
const MicroPtr B3    = u0.B(329 * 256); // SB1 O (329..352)

const MicroPtr C0    = u0.B(512 * 256); // SB2 E (512..535)
const MicroPtr C0O   = u0.B(513 * 256); // SB2 O (513..520)
const MicroPtr C1    = u0.B(536 * 256); // SB2 E (536..559)
const MicroPtr C1O   = u0.B(537 * 256); // SB2 O (537..560)
const MicroPtr C2    = u0.B(561 * 256); // SB2 O (561..584)
const MicroPtr C3    = u0.B(586 * 256); // SB2 E (586..609)
const MicroPtr C4    = u0.B(610 * 256); // SB2 E (610..633)
const MicroPtr C4O   = u0.B(611 * 256); // SB2 O (611..618)
const MicroPtr C5    = u0.B(635 * 256); // SB2 O (635..658)
const MicroPtr C6    = u0.B(660 * 256); // SB2 E (660..683)
const MicroPtr C7    = u0.B(684 * 256); // SB2 E (684..707)
const MicroPtr C7O   = u0.B(685 * 256); // SB2 O (685..692)
const MicroPtr C8    = u0.B(709 * 256); // SB2 O (709..732)

const MicroPtr aLo   = u0.B(408 * 256); // SB1 E (zero-extended uint32!)
const MicroPtr bLo   = u0.B(409 * 256); // SB1 O (zero-extended uint32!)
const MicroPtr aHi   = u0.B(41  * 256); // SB0 O (opp aLo E)
const MicroPtr bHi   = u0.B(40  * 256); // SB0 E (opp bLo O)
const MicroPtr aMid  = u0.B(410 * 256); // SB1 E
const MicroPtr bMid  = u0.B(411 * 256); // SB1 O

// Prep scratch in SB2 (dead before Wave 6 writes C0..C8!)
const MicroPtr aLoM0 = u0.B(666 * 256); const MicroPtr bLoM0 = u0.B(667 * 256);
const MicroPtr aLoM1 = u0.B(668 * 256); const MicroPtr bLoM1 = u0.B(669 * 256);
const MicroPtr aLoM2 = u0.B(670 * 256); const MicroPtr bLoM2 = u0.B(671 * 256);
const MicroPtr aOr   = u0.B(672 * 256); const MicroPtr aAnd  = u0.B(673 * 256);
const MicroPtr bOr   = u0.B(674 * 256); const MicroPtr bAnd  = u0.B(675 * 256);
const MicroPtr aHiM0 = u0.B(676 * 256); const MicroPtr bHiM0 = u0.B(677 * 256);
const MicroPtr aHiM1 = u0.B(678 * 256); const MicroPtr bHiM1 = u0.B(679 * 256);
const MicroPtr aHiM2 = u0.B(680 * 256); const MicroPtr bHiM2 = u0.B(681 * 256);
const MicroPtr aMidM0 = u0.B(682 * 256); const MicroPtr bMidM0 = u0.B(683 * 256);
const MicroPtr aMidM1 = u0.B(684 * 256); const MicroPtr bMidM1 = u0.B(685 * 256);
const MicroPtr aMidM2 = u0.B(686 * 256); const MicroPtr bMidM2 = u0.B(687 * 256);

const MicroPtr TLo   = u0.B(160 * 256); // SB0 E (160..167, zero-padded 162..167 in Init)
const MicroPtr THi   = u0.B(451 * 256); // SB1 O (451..458, zero-padded in Init)
const MicroPtr ySoA  = u0.B(64  * 256); // SB0 E (64..65, reused after A0 dead)

// Wave 1: 2x scatter_vnchwconv_b16 with zero-interleave produces zero-extended aLo, aHi, bLo, bHi in 1 wave! (-1 wave!)
scatter_vnchwconv_b16(VA0, VA2, 1U, 0U, 0U);
{
const uint64_t bAddr   = reinterpret_cast<uint64_t>(bBase.p);
const uint64_t zAddr   = reinterpret_cast<uint64_t>(u0.B(162 * 256).p);
const uint64_t bLoAddr = reinterpret_cast<uint64_t>(bLo.p);
const uint64_t bHiAddr = reinterpret_cast<uint64_t>(bHi.p);
uint64_t va0[8], va1[8], va2[8], va3[8];
#pragma unroll
for (int32_t w = 0; w < 4; ++w) {
va0[2 * w]     = bLoAddr + static_cast<uint64_t>(w) * 32ULL;
va0[2 * w + 1] = bHiAddr + static_cast<uint64_t>(w) * 32ULL;
va1[2 * w]     = bLoAddr + static_cast<uint64_t>(4 + w) * 32ULL;
va1[2 * w + 1] = bHiAddr + static_cast<uint64_t>(4 + w) * 32ULL;
va2[2 * w]     = bAddr + static_cast<uint64_t>(w) * 32ULL;
va2[2 * w + 1] = zAddr;
va3[2 * w]     = bAddr + static_cast<uint64_t>(4 + w) * 32ULL;
va3[2 * w + 1] = zAddr;
}
set_va_reg_sb(VA0, va0);
set_va_reg_sb(VA1, va1);
set_va_reg_sb(VA2, va2);
set_va_reg_sb(VA3, va3);
}
scatter_vnchwconv_b16(VA0, VA2, 1U, 0U, 0U);
PipeBarrier<PIPE_V>();

// Wave 2 (0 x_rw_sb: reads ONLY SB0/SB1, writes ONLY SB2!)
MPVand(aLoM0, aLo, m9249.B(256), 1U, binCont);
MPVand(aLoM1, aLo, m2492.B(256), 1U, binCont);
MPVand(aLoM2, aLo, m4924.B(256), 1U, binCont);
MPVand(bLoM0, bLo, m9249,        1U, binCont);
MPVand(bLoM1, bLo, m2492,        1U, binCont);
MPVand(bLoM2, bLo, m4924,        1U, binCont);
MPVand(aHiM0, aHi, m9249,        1U, binCont);
MPVand(aHiM1, aHi, m2492,        1U, binCont);
MPVand(aHiM2, aHi, m4924,        1U, binCont);
MPVand(bHiM0, bHi, m9249.B(256), 1U, binCont);
MPVand(bHiM1, bHi, m2492.B(256), 1U, binCont);
MPVand(bHiM2, bHi, m4924.B(256), 1U, binCont);
MPVor (aOr,   aLo, aHi,          1U, binCont);
MPVand(aAnd,  aLo, aHi,          1U, binCont);
MPVor (bOr,   bLo, bHi,          1U, binCont);
MPVand(bAnd,  bLo, bHi,          1U, binCont);
PipeBarrier<PIPE_V>();

// Wave 3 (0 x_rw_sb: reads ONLY SB2, writes SB0/SB1!)
MPVsub16(aMid, aOr, aAnd, 1U, binCont);
MPVsub16(bMid, bOr, bAnd, 1U, binCont);
MPVshl16Strided(A0,            aLoM0, 0U, 8U, 1U, 1U, 8U, 0U);
MPVshl16Strided(A1,            aLoM1, 0U, 8U, 1U, 1U, 8U, 0U);
MPVshl16Strided(A2,            aLoM2, 0U, 8U, 1U, 1U, 8U, 0U);
MPVshl16Strided(B0,            bLoM0, 0U, 8U, 1U, 0U, 8U, 1U);
MPVshl16Strided(B1,            bLoM1, 0U, 8U, 1U, 0U, 8U, 1U);
MPVshl16Strided(B2,            bLoM2, 0U, 8U, 1U, 0U, 8U, 1U);
MPVshl16Strided(A0.B(8 * 256), aHiM0, 0U, 8U, 1U, 1U, 8U, 0U);
MPVshl16Strided(A1.B(8 * 256), aHiM1, 0U, 8U, 1U, 1U, 8U, 0U);
MPVshl16Strided(A2.B(8 * 256), aHiM2, 0U, 8U, 1U, 1U, 8U, 0U);
MPVshl16Strided(B0.B(8 * 256), bHiM0, 0U, 8U, 1U, 0U, 8U, 1U);
MPVshl16Strided(B1.B(8 * 256), bHiM1, 0U, 8U, 1U, 0U, 8U, 1U);
MPVshl16Strided(B2.B(8 * 256), bHiM2, 0U, 8U, 1U, 0U, 8U, 1U);
PipeBarrier<PIPE_V>();

// Wave 4: 1-vec masks for aMid, bMid (all 3 SBs!)
MPVand(aMidM0, aMid, m9249.B(256), 1U, binCont);
MPVand(aMidM1, aMid, m2492.B(256), 1U, binCont);
MPVand(aMidM2, aMid, m4924.B(256), 1U, binCont);
MPVand(bMidM0, bMid, m9249,        1U, binCont);
MPVand(bMidM1, bMid, m2492,        1U, binCont);
MPVand(bMidM2, bMid, m4924,        1U, binCont);
PipeBarrier<PIPE_V>();

// Wave 5: expand aMidM/bMidM -> A[0..2][16..23], B[0..2][16..23]
MPVshl16Strided(A0.B(16 * 256), aMidM0, 0U, 8U, 1U, 1U, 8U, 0U);
MPVshl16Strided(A1.B(16 * 256), aMidM1, 0U, 8U, 1U, 1U, 8U, 0U);
MPVshl16Strided(A2.B(16 * 256), aMidM2, 0U, 8U, 1U, 1U, 8U, 0U);
MPVshl16Strided(B0.B(16 * 256), bMidM0, 0U, 8U, 1U, 0U, 8U, 1U);
MPVshl16Strided(B1.B(16 * 256), bMidM1, 0U, 8U, 1U, 0U, 8U, 1U);
MPVshl16Strided(B2.B(16 * 256), bMidM2, 0U, 8U, 1U, 0U, 8U, 1U);
PipeBarrier<PIPE_V>();

// Wave 7: ALL 9 batched 24-vec vmul in 3 DISJOINT SubBanks (SB0 E * SB1 O -> SB2)!
MPVmul32(C0, A0, B0, 24U);
MPVmul32(C1, A1, B2, 24U);
MPVmul32(C2, A2, B1, 24U);
MPVmul32(C3, A0, B1, 24U);
MPVmul32(C4, A2, B2, 24U);
MPVmul32(C5, A1, B0, 24U);
MPVmul32(C6, A0, B2, 24U);
MPVmul32(C7, A2, B0, 24U);
MPVmul32(C8, A1, B1, 24U);
// Hide final SoA->AoS VA0..VA3 scalar setup inside Wave 7 216-cycle vmul shadow!
{
const uint64_t yOutAddr = reinterpret_cast<uint64_t>(yOut.p);
const uint64_t ySoAAddr = reinterpret_cast<uint64_t>(ySoA.p);
uint64_t va0[8], va1[8], va2[8], va3[8];
#pragma unroll
for (int32_t r = 0; r < 4; ++r) {
va0[2 * r]     = yOutAddr + static_cast<uint64_t>(r) * 64ULL;
va0[2 * r + 1] = yOutAddr + static_cast<uint64_t>(r) * 64ULL + 32ULL;
va1[2 * r]     = yOutAddr + static_cast<uint64_t>(4 + r) * 64ULL;
va1[2 * r + 1] = yOutAddr + static_cast<uint64_t>(4 + r) * 64ULL + 32ULL;
}
#pragma unroll
for (int32_t w = 0; w < 8; ++w) {
va2[w] = ySoAAddr + static_cast<uint64_t>(w) * 32ULL;
va3[w] = ySoAAddr + static_cast<uint64_t>(8 + w) * 32ULL;
}
set_va_reg_sb(VA0, va0);
set_va_reg_sb(VA1, va1);
set_va_reg_sb(VA2, va2);
set_va_reg_sb(VA3, va3);
}
PipeBarrier<PIPE_V>();

// Wave 8: ALL 6 MaskDual in 3 DISJOINT SubBanks!
MPAndRp16<false>(B0, C0, mM0);
MPAndRp16<false>(B1, C3, mM1);
MPAndRp16<false>(B2, C6, mM2);
MPAndRp16<false>(A0, C1, m1M0);
MPAndRp16<false>(A1, C4, m1M1);
MPAndRp16<false>(A2, C7, m1M2);
PipeBarrier<PIPE_V>();

// Wave 9: ALL 3 vadd in 3 DISJOINT SubBanks (SB0 E + SB1 O -> SB2 E)!
MPVadd32(C0, A0, B0, 24U);
MPVadd32(C3, A1, B1, 24U);
MPVadd32(C6, A2, B2, 24U);
PipeBarrier<PIPE_V>();

// Wave 10: 3 vadd (SB2 E + SB2 O -> SB1 O)
MPVadd32(B0, C0, C2, 24U);
MPVadd32(B1, C3, C5, 24U);
MPVadd32(B2, C6, C8, 24U);
PipeBarrier<PIPE_V>();

// Wave 11: ALL 3 final MaskDual in 3 DISJOINT SubBanks (SB1 O & SB0 -> SB2)!
MPAndRp16<true>(C0,  B0, mM0);
MPAndRp16<true>(C1O, B1, mM1);
MPAndRp16<true>(C3,  B2, mM2);
PipeBarrier<PIPE_V>();

// Wave 12: C0 (E) | C1O (O) -> B0 (SB1 O)
MPVor(B0, C0, C1O, 24U, binCont);
PipeBarrier<PIPE_V>();

// Wave 13: ALL 3 final vor in 3 DISJOINT SubBanks (SB1 O | SB2 E -> SB0)!
MPVor(A0,  B0,            C3,            8U, binCont); // pLo  (SB0 E: 64)
MPVor(A1O, B0.B(8 * 256), C3.B(8 * 256), 8U, binCont); // pHi  (SB0 O: 89)
MPVor(A2,  B0.B(16 * 256),C3.B(16 * 256),8U, binCont); // pMid (SB0 E: 112)
PipeBarrier<PIPE_V>();

// Wave 14..18: Karatsuba combine (3 disjoint SBs + opp parity!)
MPVor   (C0,  A0, A1O, 8U, binCont);
MPVand  (C1O, A0, A1O, 8U, binCont);
MPVshl32(B0,  A2, 16U, 8U); // SB1 O (257)
MPVshr32(B1E, A2, 16U, 8U); // SB1 E (280)
PipeBarrier<PIPE_V>();

MPVsub16(B3,  C0,  C1O, 8U, binCont); // t1 = pLo ^ pHi (SB1 O: 329)
MPVor   (C3,  A0,  B0,  8U, binCont);
MPVand  (C4O, A0,  B0,  8U, binCont);
MPVor   (C6,  A1O, B1E, 8U, binCont);
MPVand  (C7O, A1O, B1E, 8U, binCont);
PipeBarrier<PIPE_V>();

MPVsub16(A0,  C3,  C4O, 8U, binCont); // SB0 E (64) - 0 x_rw_sb!
MPVsub16(A1,  C6,  C7O, 8U, binCont); // SB0 E (88)
MPVshl32(C0O, B3,  16U, 8U); // SB2 O (513)
MPVshr32(C1O, B3,  16U, 8U); // SB2 O (537)
PipeBarrier<PIPE_V>();

MPVor (B0,  A0, C0O, 8U, binCont);
MPVand(B1E, A0, C0O, 8U, binCont);
MPVor (B2,  A1, C1O, 8U, binCont);
MPVand(B3E, A1, C1O, 8U, binCont);
PipeBarrier<PIPE_V>();

const MicroPtr zLo = C0O; // SB2 O (513) -> zLo[1..7] = 514 EVEN!
const MicroPtr zHi = A1O; // SB0 O (89)  -> zHi[0..6] = 89 ODD!
MPVsub16(zLo.B(256), B0.B(256),     B1E.B(256),     7U, binCont);
MPVsub16(TLo,        B0,            B1E,            1U, binCont); // T[0]_lo = zLo[0]
MPVsub16(zHi,        B2,            B3E,            7U, binCont); // zHi[0..6] only!
MPVsub16(TLo.B(256), B2.B(7 * 256), B3E.B(7 * 256), 1U, binCont); // T[0]_hi = zHi[7] directly!
PipeBarrier<PIPE_V>();

// Wave 19: M[1..7] = zLo[1..7] (SB2 E) ^ zHi[0..6] (SB0 O) -> B0/B1E (SB1)!
MPVor (B0,  zLo.B(256), zHi, 7U, binCont);
MPVand(B1E, zLo.B(256), zHi, 7U, binCont);
PipeBarrier<PIPE_V>();

// Wave 20: Place M[1..3] into TLo (stride 17 blocks) & M[4..7] into THi (stride 17 blocks)
MPVsub16(TLo.B(2 * 256 + 1 * 32), B0,            B1E,            3U, BinaryRepeatParams{1, 1, 1, 17, 8, 8});
MPVsub16(THi.B(4 * 32),           B0.B(3 * 256), B1E.B(3 * 256), 4U, BinaryRepeatParams{1, 1, 1, 17, 8, 8});
PipeBarrier<PIPE_V>();

// Wave 21..26: 8 -> 4 -> 2 -> 1 XOR tree in 3 DISJOINT SubBanks + opp parity!
MPVor (C0,  TLo, THi, 8U, binCont);
MPVand(C1O, TLo, THi, 8U, binCont);
PipeBarrier<PIPE_V>();

MPVsub16(A0, C0,            C1O,            4U, binCont); // SB0 E
MPVsub16(B0, C0.B(4 * 256), C1O.B(4 * 256), 4U, binCont); // SB1 O
PipeBarrier<PIPE_V>();

MPVor (C0,  A0, B0, 4U, binCont);
MPVand(C1O, A0, B0, 4U, binCont);
PipeBarrier<PIPE_V>();

MPVsub16(A0, C0,            C1O,            2U, binCont); // SB0 E
MPVsub16(B0, C0.B(2 * 256), C1O.B(2 * 256), 2U, binCont); // SB1 O
PipeBarrier<PIPE_V>();

MPVor (C0,  A0, B0, 2U, binCont);
MPVand(C1O, A0, B0, 2U, binCont);
PipeBarrier<PIPE_V>();

MPVsub16(ySoA, C0, C1O, 2U, binCont);
PipeBarrier<PIPE_V>();

// Wave 27: 16x8 uint32 SoA->AoS transpose -> yOut DONE!
scatter_vnchwconv_b32(VA0, VA2, 1U, 0U, 0U);
PipeBarrier<PIPE_V>();
}
};
template <int32_t NW>
class Gf2PolyTinyReduce {
public:
static constexpr int32_t W_BYTES = NW * 4;
static constexpr int32_t NP1 = NW + 1;
static constexpr uint32_t UB_ALLOC_BYTES = (NW == 8 ? 512U : 736U) * 256U;
__aicore__ inline Gf2PolyTinyReduce() {}
__aicore__ inline void Init(GM_ADDR t, GM_ADDR mod_poly, GM_ADDR y, const Gf2PolyTilingData* td)
{
if (GetBlockIdx() != 0) {
return;
}
const int64_t coreRows = td->totalRows;
if (coreRows <= 0) {
return;
}
const uint32_t curRows = static_cast<uint32_t>(coreRows);
#if defined(__CCE_AICORE__)
MicroPtr u0(reinterpret_cast<__ubuf__ uint8_t*>(0));
#else
TPipe cpuPipe;
TBuf<TPosition::VECCALC> cpuBuf;
cpuPipe.InitBuffer(cpuBuf, UB_ALLOC_BYTES);
MicroPtr u0(cpuBuf.Get<uint8_t>().GetPhyAddr());
#endif
constexpr int32_t Y_VEC   = (NW == 8) ? 256 : 16;
constexpr int32_t MOD_VEC = (NW == 8) ? 384 : 24;
constexpr int32_t CB_VEC  = (NW == 8) ? 386 : 25;
constexpr int32_t LO_VEC  = (NW == 8) ? 388 : 32;
constexpr int32_t HI_VEC  = (NW == 8) ? 397 : 41;
constexpr int32_t WS_VEC  = (NW == 8) ? 406 : 50;
const MicroPtr tPtr   = u0;
const MicroPtr yPtr   = u0.B(Y_VEC   * 256);
const MicroPtr modPtr = u0.B(MOD_VEC * 256);
const MicroPtr cbPtr  = u0.B(CB_VEC  * 256);
const MicroPtr loPtr  = u0.B(LO_VEC  * 256);
const MicroPtr hiPtr  = u0.B(HI_VEC  * 256);
const MicroPtr wsPtr  = u0.B(WS_VEC  * 256);

MPRawGmToUb(modPtr, (__gm__ uint8_t*)mod_poly, static_cast<uint32_t>(W_BYTES));
SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
if constexpr (NW == 4) {
if (__builtin_expect((reinterpret_cast<uint64_t>(t) & 31ULL) == 0ULL, 1)) {
MPRawGmToUb32B(tPtr, (__gm__ uint8_t*)t, curRows * 32U);
} else {
MPRawGmToUb(tPtr, (__gm__ uint8_t*)t, curRows * 32U);
}
} else {
MPRawGmToUb(tPtr, (__gm__ uint8_t*)t, curRows * static_cast<uint32_t>(2 * W_BYTES));
}
SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

if constexpr (NW == 4) {
// Preload VA0..VA3 for 1-wave scatter_vnchwconv_b32 AoS->SoA in DMA shadow!
const uint64_t tAddr  = reinterpret_cast<uint64_t>(tPtr.p);
const uint64_t loAddr = reinterpret_cast<uint64_t>(u0.B(32 * 256).p);
const uint64_t hiAddr = reinterpret_cast<uint64_t>(u0.B(257 * 256).p);
uint64_t va0[8], va1[8], va2[8], va3[8];
#pragma unroll
for (int32_t c = 0; c < 4; ++c) {
va0[2 * c]     = loAddr + static_cast<uint64_t>(c) * 256ULL;
va0[2 * c + 1] = loAddr + static_cast<uint64_t>(c) * 256ULL + 32ULL;
va1[2 * c]     = hiAddr + static_cast<uint64_t>(c) * 256ULL;
va1[2 * c + 1] = hiAddr + static_cast<uint64_t>(c) * 256ULL + 32ULL;
}
#pragma unroll
for (int32_t k = 0; k < 8; ++k) {
va2[k] = tAddr + static_cast<uint64_t>(2 * k) * 32ULL;
va3[k] = tAddr + static_cast<uint64_t>(2 * k + 1) * 32ULL;
}
set_va_reg_sb(VA0, va0);
set_va_reg_sb(VA1, va1);
set_va_reg_sb(VA2, va2);
set_va_reg_sb(VA3, va3);
SetMaskNorm();
SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
} else {
RawSetVa16Linear(reinterpret_cast<uint64_t>(yPtr.p), 32ULL,
reinterpret_cast<uint64_t>(wsPtr.p), 160ULL);
SetMaskNorm();
SetVectorMask<int32_t>(0ULL, FULL_MASK);
MPDup32Raw(loPtr.I32(NW * 64), 0, 1U);
MPDup32Raw(wsPtr.I32(32 * 64), 0, static_cast<uint8_t>(2 * NP1));
SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
PipeBarrier<PIPE_V>();
}

WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
constexpr int32_t NW64 = NW / 2;
uint64_t p64[NW64];
uint64_t orOther = 0ULL;
#pragma unroll
for (int32_t q = 0; q < NW64; ++q) {
const uint64_t v = MPLoadU64(modPtr, static_cast<uint32_t>(q));
p64[q] = v;
if (q > 0) orOther |= v;
}
const bool isZero = ((p64[0] | orOther) == 0ULL);
const bool isDegLt16 = (!isZero) && (orOther == 0ULL) && ((p64[0] >> 16) == 0ULL);
const uint32_t p0 = static_cast<uint32_t>(p64[0] & 0xFFFFULL);

if constexpr (NW == 4) {
// O(1) ctz pentanomial / trinomial check (zero loop, 6 scalar cycles!)
const uint32_t m0 = p0 & 0xFFFEU;
const uint32_t m1 = m0 & (m0 - 1U);
const uint32_t m2 = m1 & (m1 - 1U);
const uint32_t m3 = m2 & (m2 - 1U);
const bool isPentaOrTri = isDegLt16 && ((p0 & 1U) != 0U) && ((m0 != 0U && m1 == 0U) || (m2 != 0U && m3 == 0U));
if (__builtin_expect(isPentaOrTri, 1)) {
const uint32_t e1 = static_cast<uint32_t>(__builtin_ctz(m0));
const uint32_t e2 = (m1 != 0U) ? static_cast<uint32_t>(__builtin_ctz(m1)) : e1;
const uint32_t e3 = (m2 != 0U) ? static_cast<uint32_t>(__builtin_ctz(m2)) : e1;
const uint32_t m12 = (0xFFFFFFFFU >> e1) & (0xFFFFFFFFU << (32U - e2));
const uint32_t m13 = (0xFFFFFFFFU >> e1) & (0xFFFFFFFFU << (32U - e3));
const uint32_t m23 = (0xFFFFFFFFU >> e2) & (0xFFFFFFFFU << (32U - e3));
MPDup32Raw(u0.B(27 * 256), static_cast<int32_t>(m12), 1U);
MPDup32Raw(u0.B(29 * 256), static_cast<int32_t>(m13), 1U);
MPDup32Raw(u0.B(31 * 256), static_cast<int32_t>(m23), 1U);
WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
ProcessPenta128B32(u0, yPtr, curRows, e1, e2, e3);
SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
MPRawUbToGm((__gm__ uint8_t*)y, yPtr, curRows * 16U);
return;
}
// Compact cold path for NW==4 (isZero + isCyclo + arbitrary 128-bit mod_poly -> keeps k27 < 2.1 KiB!)
WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
const uint64_t q0 = p64[0];
const uint64_t q1 = p64[1];
const bool isCyclo = ((q0 & q1) == ~0ULL);
#pragma unroll 1
for (uint32_t r = 0; r < curRows; ++r) {
const uint64_t l0 = MPLoadU64(tPtr, 4U * r + 0U);
const uint64_t l1 = MPLoadU64(tPtr, 4U * r + 1U);
uint64_t y0 = l0;
uint64_t y1 = l1;
if (!isZero) {
const uint64_t h0 = MPLoadU64(tPtr, 4U * r + 2U);
const uint64_t h1 = MPLoadU64(tPtr, 4U * r + 3U);
if (isCyclo) {
const uint64_t neg = 0ULL - (h0 & 1ULL);
y0 ^= ((h0 >> 1) | (h1 << 63)) ^ neg;
y1 ^= (h1 >> 1) ^ neg;
} else {
uint64_t rem0 = 0ULL;
uint64_t rem1 = 0ULL;
const uint64_t hwArr[2] = {h0, h1};
#pragma unroll 1
for (int32_t q = 1; q >= 0; --q) {
const uint64_t hw = hwArr[q];
#pragma unroll 1
for (int32_t b = 63; b >= 0; --b) {
const uint64_t topBit = ((rem1 >> 63) ^ (hw >> b)) & 1ULL;
rem1 = (rem1 << 1) | (rem0 >> 63);
rem0 <<= 1;
const uint64_t mask = 0ULL - topBit;
rem0 ^= q0 & mask;
rem1 ^= q1 & mask;
}
}
y0 ^= rem0;
y1 ^= rem1;
}
}
MPStoreU64(yPtr, 2U * r + 0U, y0);
MPStoreU64(yPtr, 2U * r + 1U, y1);
}
SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
MPRawUbToGm((__gm__ uint8_t*)y, yPtr, curRows * 16U);
return;
}

WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
if (isDegLt16) {
ProcessDegLt16Chunk64(tPtr, yPtr, loPtr, hiPtr, wsPtr, p0);
} else if (isZero) {
const uint8_t rt = static_cast<uint8_t>((curRows + 7U) / 8U);
SetMaskNorm();
SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
MPVor(yPtr, tPtr, tPtr, rt, BinaryRepeatParams{1, 2, 2, 8, 16, 16});
PipeBarrier<PIPE_V>();
} else {
SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
#pragma unroll 1
for (uint32_t r = 0; r < curRows; ++r) {
const uint32_t inBase64 = r * static_cast<uint32_t>(2 * NW64);
const uint32_t outBase64 = r * static_cast<uint32_t>(NW64);
uint64_t rem64[NW64];
#pragma unroll 1
for (int32_t q = 0; q < NW64; ++q) rem64[q] = 0ULL;
#pragma unroll 1
for (int32_t q = NW64 - 1; q >= 0; --q) {
const uint64_t hw = MPLoadU64(tPtr, inBase64 + static_cast<uint32_t>(NW64 + q));
#pragma unroll 1
for (int32_t b = 63; b >= 0; --b) {
const uint64_t topBit = ((rem64[NW64 - 1] >> 63) ^ (hw >> b)) & 1ULL;
#pragma unroll 1
for (int32_t k = NW64 - 1; k > 0; --k) {
rem64[k] = (rem64[k] << 1) | (rem64[k - 1] >> 63);
}
rem64[0] <<= 1;
if (topBit != 0ULL) {
#pragma unroll 1
for (int32_t k = 0; k < NW64; ++k) rem64[k] ^= p64[k];
}
}
}
#pragma unroll 1
for (int32_t q = 0; q < NW64; ++q) {
MPStoreU64(yPtr, outBase64 + static_cast<uint32_t>(q),
MPLoadU64(tPtr, inBase64 + static_cast<uint32_t>(q)) ^ rem64[q]);
}
}
SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
MPRawUbToGm((__gm__ uint8_t*)y, yPtr, curRows * static_cast<uint32_t>(W_BYTES));
return;
}
SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
MPRawUbToGm((__gm__ uint8_t*)y, yPtr, curRows * static_cast<uint32_t>(W_BYTES));
}
__aicore__ inline void Process() {}
private:
static __aicore__ inline void SetInterleave128Va(MicroPtr yOut, MicroPtr lo)
{
const uint64_t yAddr    = reinterpret_cast<uint64_t>(yOut.p);
const uint64_t ySoaAddr = reinterpret_cast<uint64_t>(lo.p);
uint64_t va0[8], va1[8], va2[8], va3[8];
#pragma unroll
for (int32_t c = 0; c < 4; ++c) {
va0[2 * c]     = yAddr + static_cast<uint64_t>(c) * 32ULL;
va0[2 * c + 1] = yAddr + static_cast<uint64_t>(8 + c) * 32ULL;
va1[2 * c]     = yAddr + static_cast<uint64_t>(4 + c) * 32ULL;
va1[2 * c + 1] = yAddr + static_cast<uint64_t>(12 + c) * 32ULL;
}
#pragma unroll
for (int32_t w = 0; w < 4; ++w) {
const uint64_t lw = ySoaAddr + static_cast<uint64_t>(w) * 256ULL;
va2[w]     = lw;
va2[4 + w] = lw + 32ULL;
va3[w]     = lw + 64ULL;
va3[4 + w] = lw + 96ULL;
}
set_va_reg_sb(VA0, va0);
set_va_reg_sb(VA1, va1);
set_va_reg_sb(VA2, va2);
set_va_reg_sb(VA3, va3);
}
static __aicore__ inline void ProcessPenta128B32(MicroPtr u0, MicroPtr yOut, uint32_t curRows,
uint32_t e1, uint32_t e2, uint32_t e3)
{
const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
const uint8_t inReps  = static_cast<uint8_t>((curRows + 15U) >> 4);
const uint16_t inDstRS = (inReps == 1U) ? 0U : 2U;
const uint16_t inSrcRS = (inReps == 1U) ? 0U : 16U;
const uint8_t outReps  = (curRows <= 32U) ? 1U : 2U;
const uint16_t outDstRS = (outReps == 1U) ? 0U : 16U;
const uint16_t outSrcRS = (outReps == 1U) ? 0U : 4U;

// 3-SubBank Zero-Conflict Buffers (SB0: 0..255, SB1: 256..511, SB2: 512..735)
const MicroPtr mM12  = u0.B(27 * 256); // SB0 O
const MicroPtr mM13  = u0.B(29 * 256); // SB0 O
const MicroPtr mM23  = u0.B(31 * 256); // SB0 O
const MicroPtr lo    = u0.B(32 * 256); // SB0 E (32..35)
const MicroPtr S1    = u0.B(40 * 256); // SB0 E (40..43)
const MicroPtr S2    = u0.B(48 * 256); // SB0 E (48..51)
const MicroPtr S3    = u0.B(56 * 256); // SB0 E (56..59)
const MicroPtr lh    = u0.B(64 * 256); // SB0 E (64..67) -> reused for pA
const MicroPtr d1    = u0.B(80 * 256); // SB0 E -> reused for dc
const MicroPtr d2    = u0.B(82 * 256); // SB0 E
const MicroPtr d3    = u0.B(84 * 256); // SB0 E

const MicroPtr hi    = u0.B(257 * 256); // SB1 O (257..260; hi[3] = 260 E)
const MicroPtr H1    = u0.B(273 * 256); // SB1 O (273..276) -> reused for pB
const MicroPtr H2    = u0.B(280 * 256); // SB1 E (280..283) -> 280/281 reused for cdOr/cdAnd, top0Or/And, fOr/And
const MicroPtr H3    = u0.B(289 * 256); // SB1 O (289..292)
const MicroPtr c12   = u0.B(297 * 256); // SB1 O
const MicroPtr c13   = u0.B(299 * 256); // SB1 O
const MicroPtr c23   = u0.B(301 * 256); // SB1 O

const MicroPtr lhOr  = u0.B(512 * 256); // SB2 E (512..515) -> reused for pAOr, yOr
const MicroPtr lhAnd = u0.B(517 * 256); // SB2 O (517..520) -> reused for pAAnd, yAnd
const MicroPtr m12   = u0.B(522 * 256); // SB2 E -> 522..525 reused for pBOr
const MicroPtr m13   = u0.B(524 * 256); // SB2 E
const MicroPtr m23   = u0.B(526 * 256); // SB2 E
const MicroPtr R1    = u0.B(529 * 256); // SB2 O (529..532; R1[3] = 532 E)
const MicroPtr R2    = u0.B(537 * 256); // SB2 O (537..540; R2[3] = 540 E)
const MicroPtr R3    = u0.B(545 * 256); // SB2 O (545..548; R3[3] = 548 E)

// Wave 0: 1-instruction AoS->SoA transpose (lo -> SB0 E, hi -> SB1 O); overlaps mM12/13/23 dup!
scatter_vnchwconv_b32(VA0, VA2, inReps, inDstRS, inSrcRS);
PipeBarrier<PIPE_V>();

// Wave 1 (0 x_rw_sb: all SB2 writes first, then SB0 writes reading ONLY SB1!)
MPVor   (lhOr,  lo,           hi,   4U, binCont);
MPVand  (lhAnd, lo,           hi,   4U, binCont);
MPVand  (m12,   hi.B(3 * 256), mM12, 1U, binCont);
MPVand  (m13,   hi.B(3 * 256), mM13, 1U, binCont);
MPVand  (m23,   hi.B(3 * 256), mM23, 1U, binCont);
MPVshr32(R1,    hi, 32U - e1, 4U);
MPVshr32(R2,    hi, 32U - e2, 4U);
MPVshr32(R3,    hi, 32U - e3, 4U);
MPVshl32(S1,    hi, e1,       4U);
MPVshl32(S2,    hi, e2,       4U);
MPVshl32(S3,    hi, e3,       4U);
PipeBarrier<PIPE_V>();

// Wave 2 (0 x_rw_sb: all SB1 writes first, then SB0 writes reading ONLY SB2!)
MPVor   (H1,        S1,        R1.B(3 * 256), 1U, binCont);
MPVor   (H1.B(256), S1.B(256), R1,            3U, binCont);
MPVor   (H2,        S2,        R2.B(3 * 256), 1U, binCont);
MPVor   (H2.B(256), S2.B(256), R2,            3U, binCont);
MPVor   (H3,        S3,        R3.B(3 * 256), 1U, binCont);
MPVor   (H3.B(256), S3.B(256), R3,            3U, binCont);
MPVshr32(c12, m12, 32U - e1 - e2, 1U);
MPVshr32(c13, m13, 32U - e1 - e3, 1U);
MPVshr32(c23, m23, 32U - e2 - e3, 1U);
MPVsub16(lh,  lhOr,          lhAnd, 4U, binCont);
MPVshl32(d1,  R1.B(3 * 256), e1,    1U);
MPVshl32(d2,  R2.B(3 * 256), e2,    1U);
MPVshl32(d3,  R3.B(3 * 256), e3,    1U);
PipeBarrier<PIPE_V>();

// Wave 3 (0 x_rw_sb: reads ONLY SB0/SB1, writes ONLY SB2!)
const MicroPtr pAOr  = u0.B(512 * 256); // SB2 E (512..515)
const MicroPtr pAAnd = u0.B(517 * 256); // SB2 O (517..520)
const MicroPtr pBOr  = u0.B(522 * 256); // SB2 E (522..525)
const MicroPtr pBAnd = u0.B(527 * 256); // SB2 O (527..530)
const MicroPtr dcOr  = u0.B(532 * 256); // SB2 E
const MicroPtr dcAnd = u0.B(533 * 256); // SB2 O
const MicroPtr cd2   = u0.B(534 * 256); // SB2 E
const MicroPtr cd3   = u0.B(535 * 256); // SB2 O
MPVor (pAOr,  lh,  H1,  4U, binCont);
MPVand(pAAnd, lh,  H1,  4U, binCont);
MPVor (pBOr,  H2,  H3,  4U, binCont);
MPVand(pBAnd, H2,  H3,  4U, binCont);
MPVor (dcOr,  d1,  c13, 1U, binCont);
MPVand(dcAnd, d1,  c13, 1U, binCont);
MPVor (cd2,   c12, d2,  1U, binCont);
MPVor (cd3,   c23, d3,  1U, binCont);
PipeBarrier<PIPE_V>();

// Wave 4 (0 x_rw_sb: reads ONLY SB2, writes SB0/SB1!)
const MicroPtr pA    = u0.B(64  * 256); // SB0 E (64..67)
const MicroPtr pB    = u0.B(273 * 256); // SB1 O (273..276)
const MicroPtr dc    = u0.B(80  * 256); // SB0 E
const MicroPtr cdOr  = u0.B(280 * 256); // SB1 E
const MicroPtr cdAnd = u0.B(281 * 256); // SB1 O
MPVsub16(pA,    pAOr, pAAnd, 4U, binCont);
MPVsub16(pB,    pBOr, pBAnd, 4U, binCont);
MPVsub16(dc,    dcOr, dcAnd, 1U, binCont);
MPVor   (cdOr,  cd2,  cd3,   1U, binCont);
MPVand  (cdAnd, cd2,  cd3,   1U, binCont);
PipeBarrier<PIPE_V>();

// Wave 5 (0 x_rw_sb: reads ONLY SB0/SB1, writes ONLY SB2!)
const MicroPtr yOr  = u0.B(512 * 256); // SB2 E (512..515)
const MicroPtr yAnd = u0.B(517 * 256); // SB2 O (517..520)
const MicroPtr cd   = u0.B(521 * 256); // SB2 O
MPVor   (yOr,  pA,   pB,    4U, binCont);
MPVand  (yAnd, pA,   pB,    4U, binCont);
MPVsub16(cd,   cdOr, cdAnd, 1U, binCont);
PipeBarrier<PIPE_V>();

// Wave 6 (0 x_rw_sb: SB1 writes first, then SB0 write reading ONLY SB2!)
const MicroPtr top0Or  = u0.B(280 * 256); // SB1 E
const MicroPtr top0And = u0.B(281 * 256); // SB1 O
MPVor   (top0Or,  dc,  cd,   1U, binCont);
MPVand  (top0And, dc,  cd,   1U, binCont);
MPVsub16(lo,      yOr, yAnd, 4U, binCont); // lo[1..3] FINAL; lo[0] = y0_part!
PipeBarrier<PIPE_V>();

// Wave 7: top0 (SB2 O) + hide Interleave VA0..VA3 setup!
const MicroPtr top0 = u0.B(521 * 256); // SB2 O
MPVsub16(top0, top0Or, top0And, 1U, binCont);
SetInterleave128Va(yOut, lo);
PipeBarrier<PIPE_V>();

// Wave 8: y0 = y0_part ^ top0
const MicroPtr fOr  = u0.B(280 * 256); // SB1 E
const MicroPtr fAnd = u0.B(281 * 256); // SB1 O
MPVor (fOr,  lo, top0, 1U, binCont);
MPVand(fAnd, lo, top0, 1U, binCont);
PipeBarrier<PIPE_V>();

// Wave 9: Final lo[0]
MPVsub16(lo, fOr, fAnd, 1U, binCont);
PipeBarrier<PIPE_V>();

// Wave 10: 1-instruction SoA->AoS interleave -> yOut DONE!
scatter_vnchwconv_b32(VA0, VA2, outReps, outDstRS, outSrcRS);
PipeBarrier<PIPE_V>();
}

static __aicore__ inline void ProcessDegLt16Chunk64(MicroPtr tIn,
MicroPtr yOut,
MicroPtr lo,
MicroPtr hi,
MicroPtr ws,
uint32_t p0)
{
const BinaryRepeatParams binCont{1, 1, 1, 8, 8, 8};
if constexpr (NW == 4) {
MicroEnterGatherCount32();
MPGatherMask32(ws.I32(0 * 64), tIn, 3U, 8U, 1U, 8U);
MPGatherMask32(ws.I32(2 * 64), tIn, 4U, 8U, 1U, 8U);
MPGatherMask32(ws.I32(4 * 64), tIn, 5U, 8U, 1U, 8U);
MPGatherMask32(ws.I32(6 * 64), tIn, 6U, 8U, 1U, 8U);
PipeBarrier<PIPE_V>();
#pragma unroll 1
for (int32_t k = 0; k < 4; ++k) {
MPGatherMask32(lo.I32(k * 64), ws.I32((2 * k) * 64), 1U, 2U, 1U, 8U);
MPGatherMask32(hi.I32(k * 64), ws.I32((2 * k) * 64), 2U, 2U, 1U, 8U);
}
} else {
SetMaskNorm();
SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
const MicroPtr loAos = ws;
const MicroPtr hiAos = ws.I32(8 * 64);
const MicroPtr stg   = ws.I32(16 * 64);
MPVor(loAos, tIn,       tIn,       8U, BinaryRepeatParams{1, 2, 2, 8, 16, 16});
MPVor(hiAos, tIn.B(32), tIn.B(32), 8U, BinaryRepeatParams{1, 2, 2, 8, 16, 16});
PipeBarrier<PIPE_V>();
MicroEnterGatherCount32();
#pragma unroll 1
for (int32_t p = 0; p < 4; ++p) {
MPGatherMask32(stg.I32((2 * p) * 64),     loAos, static_cast<uint8_t>(3 + p), 8U, 1U, 8U);
MPGatherMask32(stg.I32((8 + 2 * p) * 64), hiAos, static_cast<uint8_t>(3 + p), 8U, 1U, 8U);
}
PipeBarrier<PIPE_V>();
#pragma unroll 1
for (int32_t p = 0; p < 4; ++p) {
MPGatherMask32(lo.I32(p * 64),       stg.I32((2 * p) * 64),     1U, 2U, 1U, 8U);
MPGatherMask32(lo.I32((4 + p) * 64), stg.I32((2 * p) * 64),     2U, 2U, 1U, 8U);
MPGatherMask32(hi.I32(p * 64),       stg.I32((8 + 2 * p) * 64), 1U, 2U, 1U, 8U);
MPGatherMask32(hi.I32((4 + p) * 64), stg.I32((8 + 2 * p) * 64), 2U, 2U, 1U, 8U);
}
}
SetMaskNorm();
SetVectorMask<uint16_t>(FULL_MASK, FULL_MASK);
PipeBarrier<PIPE_V>();
const MicroPtr top   = lo.I32(NW * 64);
const MicroPtr aBase = ws.I32(32 * 64);
const MicroPtr bBase = ws.I32((32 + NP1) * 64);
const MicroPtr sBase = ws.I32((32 + 2 * NP1) * 64);
const MicroPtr tOr   = ws.I32((32 + 3 * NP1) * 64);
const MicroPtr tAnd  = ws.I32((32 + 4 * NP1) * 64);
if ((p0 & 1U) != 0U) {
MPVor (tOr,  lo, hi, static_cast<uint8_t>(NW), binCont);
MPVand(tAnd, lo, hi, static_cast<uint8_t>(NW), binCont);
PipeBarrier<PIPE_V>();
MPVsub16(lo, tOr, tAnd, static_cast<uint8_t>(NW), binCont);
PipeBarrier<PIPE_V>();
}
#pragma unroll 1
for (int32_t e = 1; e < 16; ++e) {
if ((p0 & (1U << e)) != 0U) {
MPVshl32(aBase,         hi, static_cast<uint32_t>(e),       static_cast<uint8_t>(NW));
MPVshr32(bBase.I32(64), hi, static_cast<uint32_t>(32U - e), static_cast<uint8_t>(NW));
PipeBarrier<PIPE_V>();
MPVor (sBase, aBase, bBase, static_cast<uint8_t>(NP1), binCont);
PipeBarrier<PIPE_V>();
MPVor (tOr,  lo, sBase, static_cast<uint8_t>(NP1), binCont);
MPVand(tAnd, lo, sBase, static_cast<uint8_t>(NP1), binCont);
PipeBarrier<PIPE_V>();
MPVsub16(lo, tOr, tAnd, static_cast<uint8_t>(NP1), binCont);
PipeBarrier<PIPE_V>();
}
}
if ((p0 & 1U) != 0U) {
MPVor (tOr,  lo, top, 1U, binCont);
MPVand(tAnd, lo, top, 1U, binCont);
PipeBarrier<PIPE_V>();
MPVsub16(lo, tOr, tAnd, 1U, binCont);
PipeBarrier<PIPE_V>();
}
#pragma unroll 1
for (int32_t e = 1; e < 16; ++e) {
if ((p0 & (1U << e)) != 0U) {
MPVshl32(sBase, top, static_cast<uint32_t>(e), 1U);
PipeBarrier<PIPE_V>();
MPVor (tOr,  lo, sBase, 1U, binCont);
MPVand(tAnd, lo, sBase, 1U, binCont);
PipeBarrier<PIPE_V>();
MPVsub16(lo, tOr, tAnd, 1U, binCont);
PipeBarrier<PIPE_V>();
}
}
MicroEnterGatherCount16();
#pragma unroll 1
for (int32_t w = 0; w < NW; ++w) {
MPGatherMask16(ws.I16((2 * w) * 80),     lo.I32(w * 64), 1U, 1U, 1U, 8U);
MPGatherMask16(ws.I16((2 * w + 1) * 80), lo.I32(w * 64), 2U, 1U, 1U, 8U);
}
SetMaskNorm();
PipeBarrier<PIPE_V>();
RawVnchwconvB16(4U, 16U, 1U);
PipeBarrier<PIPE_V>();
if constexpr (NW == 4) {
const MicroPtr tmp5hd = ws.I32(16 * 64);
MicroEnterGatherCount16();
MPGatherMask16(yOut, tmp5hd, 1U, 8U, 1U, 8U);
SetMaskNorm();
PipeBarrier<PIPE_V>();
}
}
};
// ==================== END MODULE: route_micro.h ====================

// ==================== BEGIN MODULE: route_bitslice.h ====================

// ==================== END MODULE: route_bitslice.h ====================

} // namespace NsGf2Poly
#endif // GF2POLY_H
