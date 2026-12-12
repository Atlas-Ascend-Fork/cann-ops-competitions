/*!
 * \file group_norm_silu_quant.h
 * \brief GroupNormSiluQuant v5: 64B Single-Cache-Line + Zero-V_S On-Vector Stats + Full-Range BatchModeA/B + 8K Pass-2 + Overlapped Stats Engine (intercoreSync=0)
 *
 *  Key 0 (MicroResidentKernel):    M <= 4096, Cpg <= 4096, ALL S -> Zero-V_S BatchModeA (M=64..1024) + BatchModeB (FP16 M<64) + On-Vector Single-Group + k-Colored !sAligned8
 *  Key 1 (Resident32KKernel):      4096 < M <= 32768, ALL S -> Split-Burst MTE2||VEC + 8K Pass-2 (M<=16K) + FP32 128-Leaf(16K)/64-Leaf(8K) + Overlapped Stats
 *  Key 2 (Resident64KF16Kernel):   FP16, 32768 < M <= 65536, ALL S -> Split-Burst MTE2 + VcgaddReduceBlock + Overlapped Stats
 *  Key 3 (Streaming2PassKernel):   M > ResidentMax, ALL S -> 2-HBM-Read FP16 16K / FP32 Zero-V_S Strided17+Vbrcb + 3-Stage Pass 2 + Overlapped Stats
 *  Key 4 (Pad2DResidentKernel):    Tiny FP16 1 < S < 64 non-8-aligned, Cpg*S_al <= 4096 -> Double-Buffered 2D Pad + Zero-V_S On-Vector Stats + Universal Vbrcb + 1-Op Strided S8
 *  Key 5 (UniversalStreamKernel):  Small UB (< 160KB down to 16KB) universal exact NumPy 8K pairwise fallback
 */
#ifndef GROUPNORMSILUQUANT_H
#define GROUPNORMSILUQUANT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "group_norm_silu_quant_tiling_data.h"
#include "group_norm_silu_quant_tiling_key.h"

namespace NsGroupNormSiluQuant {
using namespace AscendC;

#if defined(__CCE_AICORE__) && (!defined(ASCENDC_CPU_DEBUG) || ASCENDC_CPU_DEBUG == 0)
#define GNSQ_NPU 1
#define GNSQ_NOALIAS __sync_noalias__
using TilingPtr = __gm__ const GroupNormSiluQuantTilingData*;
#else
#define GNSQ_NPU 0
#define GNSQ_NOALIAS
using TilingPtr = const GroupNormSiluQuantTilingData*;
#endif

__aicore__ __attribute__((always_inline)) inline uint32_t AlignUpU32(uint32_t x, uint32_t a)
{
    return (x + a - 1U) / a * a;
}

__aicore__ __attribute__((always_inline)) inline uint32_t ModG(uint64_t g, uint32_t G, bool pow2G)
{
    return pow2G ? static_cast<uint32_t>(g & static_cast<uint64_t>(G - 1U))
                 : static_cast<uint32_t>(g % static_cast<uint64_t>(G));
}

__aicore__ __attribute__((always_inline)) inline float Pow2InvF32(uint64_t M)
{
    const uint32_t shift = 63U - static_cast<uint32_t>(__builtin_clzll(M));
    union { float f; uint32_t u; } c;
    c.u = (127U - shift) << 23;
    return c.f;
}

__aicore__ __attribute__((always_inline)) inline uint32_t F2U(float v)
{
    union { float f; uint32_t u; } c;
    c.f = v;
    return c.u;
}

__aicore__ __attribute__((always_inline)) inline float U2F(uint32_t u)
{
    union { float f; uint32_t u; } c;
    c.u = u;
    return c.f;
}

__aicore__ __attribute__((always_inline)) inline void SplitHiLoF32(float v, float& hi, float& lo)
{
    hi = U2F(F2U(v) & 0xFFFFF000U);
    lo = v - hi;
}

// Pure-FP32 Dekker Double-Float (48-bit precision for exact per-8K-tile Chan recentering!)
struct TwoFloat {
    float hi;
    float lo;
};

__aicore__ __attribute__((always_inline)) inline TwoFloat QuickTwoSum(float a, float b)
{
    const float s = a + b;
    const float e = b - (s - a);
    return {s, e};
}

__aicore__ __attribute__((always_inline)) inline TwoFloat TwoSum(float a, float b)
{
    const float s = a + b;
    const float v = s - a;
    const float e = (a - (s - v)) + (b - v);
    return {s, e};
}

__aicore__ __attribute__((always_inline)) inline TwoFloat TwoProd(float a, float b)
{
    const float p = a * b;
    float aHi = 0.0f;
    float aLo = 0.0f;
    float bHi = 0.0f;
    float bLo = 0.0f;
    SplitHiLoF32(a, aHi, aLo);
    SplitHiLoF32(b, bHi, bLo);
    const float err = ((aHi * bHi - p) + aHi * bLo + aLo * bHi) + aLo * bLo;
    return {p, err};
}

__aicore__ __attribute__((always_inline)) inline TwoFloat DfAdd(TwoFloat a, TwoFloat b)
{
    TwoFloat s = TwoSum(a.hi, b.hi);
    s.lo += a.lo + b.lo;
    return QuickTwoSum(s.hi, s.lo);
}

__aicore__ __attribute__((always_inline)) inline TwoFloat DfSub(TwoFloat a, TwoFloat b)
{
    return DfAdd(a, {-b.hi, -b.lo});
}

__aicore__ __attribute__((always_inline)) inline TwoFloat DfMul(TwoFloat a, TwoFloat b)
{
    TwoFloat p = TwoProd(a.hi, b.hi);
    p.lo += a.hi * b.lo + a.lo * b.hi;
    return QuickTwoSum(p.hi, p.lo);
}

__aicore__ __attribute__((always_inline)) inline TwoFloat DfFromInt64(int64_t n)
{
    const float hi = static_cast<float>(n);
    const int64_t rem = n - static_cast<int64_t>(hi);
    const float lo = static_cast<float>(rem);
    return QuickTwoSum(hi, lo);
}

// Exact NumPy recursive binary-tree combine for up to 64 block sums (0 ULP exact for powers of 2!)
__aicore__ __attribute__((always_inline)) inline float PairwiseTreeSumInPlace(float* vals, uint32_t n)
{
    if (n == 0U) {
        return 0.0f;
    }
    uint32_t cur = n;
    while (cur > 1U) {
        const uint32_t h = cur >> 1;
        for (uint32_t i = 0U; i < h; ++i) {
            vals[i] = vals[i * 2U] + vals[i * 2U + 1U];
        }
        if ((cur & 1U) != 0U) {
            vals[h] = vals[cur - 1U];
            cur = h + 1U;
        } else {
            cur = h;
        }
    }
    return vals[0];
}

__aicore__ __attribute__((always_inline)) inline void ComputeCoreWork(
    uint64_t totalItems, uint32_t usedCores, uint32_t gran, uint64_t baseUnits, uint64_t remUnits,
    uint64_t& startItem, uint64_t& myItems)
{
    startItem = 0ULL;
    myItems = 0ULL;
    const uint32_t bid = GetBlockIdx();
    if (bid >= usedCores || totalItems == 0ULL) {
        return;
    }
    const uint64_t b = static_cast<uint64_t>(bid);
    uint64_t startUnit = 0ULL;
    uint64_t myUnits = 0ULL;
    if (b < remUnits) {
        myUnits = baseUnits + 1ULL;
        startUnit = b * myUnits;
    } else {
        myUnits = baseUnits;
        startUnit = remUnits * (baseUnits + 1ULL) + (b - remUnits) * baseUnits;
    }
    startItem = startUnit * static_cast<uint64_t>(gran);
    if (startItem >= totalItems) {
        myItems = 0ULL;
        return;
    }
    const uint64_t endItem = startItem + myUnits * static_cast<uint64_t>(gran);
    myItems = (endItem < totalItems ? endItem : totalItems) - startItem;
}

// ============================================================================
// Raw UB Engine (Zero-TPipe on NPU, 100% tikicpulib-compatible on CPU Debug)
// ============================================================================
struct RawEngine {
#if !GNSQ_NPU
    TPipe cpuPipe_;
    TBuf<TPosition::VECCALC> cpuUb_;

    __aicore__ inline void InitUb(uint32_t ubBytes)
    {
        const uint32_t sz = (ubBytes > 0U) ? ubBytes : 196608U;
        cpuPipe_.InitBuffer(cpuUb_, sz);
    }

    template <typename U>
    __aicore__ inline LocalTensor<U> CpuLocal(uint32_t byteOff)
    {
        return cpuUb_.Get<uint8_t>()[byteOff].ReinterpretCast<U>();
    }
#else
    __aicore__ inline void InitUb(uint32_t) {}

    template <typename U>
    __aicore__ __attribute__((always_inline)) static inline __ubuf__ U* UbPtr(uint32_t byteOff)
    {
        return reinterpret_cast<__ubuf__ U*>(static_cast<uintptr_t>(byteOff));
    }
#endif

    template <HardEvent ev>
    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) static inline void SetSlotFlag(uint32_t slot)
    {
        if (slot == 0U) {
            SetFlag<ev>(EVENT_ID1);
        } else {
            SetFlag<ev>(EVENT_ID2);
        }
    }

    template <HardEvent ev>
    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) static inline void WaitSlotFlag(uint32_t slot)
    {
        if (slot == 0U) {
            WaitFlag<ev>(EVENT_ID1);
        } else {
            WaitFlag<ev>(EVENT_ID2);
        }
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void InitVecState()
    {
#if GNSQ_NPU
        SetMaskNorm();
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
#else
        SetMaskNorm();
        SetVectorMask<float, MaskMode::NORMAL>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
#endif
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void RestoreFullMask()
    {
#if GNSQ_NPU
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
#else
        SetMaskNorm();
        SetVectorMask<float, MaskMode::NORMAL>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
#endif
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void SetNormMaskF32(uint32_t lanes)
    {
        const uint64_t lo = (lanes >= 64U) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << lanes) - 1ULL);
#if GNSQ_NPU
        set_vector_mask(0ULL, lo);
#else
        SetMaskNorm();
        SetVectorMask<float, MaskMode::NORMAL>(0ULL, lo);
#endif
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void SetMaskRangeF32(uint32_t loLane, uint32_t hiLaneExcl)
    {
        const uint64_t hiMask = (hiLaneExcl >= 64U) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << hiLaneExcl) - 1ULL);
        const uint64_t loMask = (loLane >= 64U) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << loLane) - 1ULL);
        const uint64_t mask = hiMask & (~loMask);
#if GNSQ_NPU
        set_vector_mask(0ULL, mask);
#else
        SetMaskNorm();
        SetVectorMask<float, MaskMode::NORMAL>(0ULL, mask);
#endif
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void BarrierV()
    {
#if GNSQ_NPU
        pipe_barrier(PIPE_V);
#else
        PipeBarrier<PIPE_V>();
#endif
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline float UbLoadF32(uint32_t byteOff, uint32_t idx)
    {
#if GNSQ_NPU
        return reinterpret_cast<volatile __ubuf__ float*>(static_cast<uintptr_t>(byteOff))[idx];
#else
        return CpuLocal<float>(byteOff).GetValue(idx);
#endif
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline float UbLoadF32Fast(uint32_t byteOff, uint32_t idx)
    {
#if GNSQ_NPU
        return UbPtr<float>(byteOff)[idx];
#else
        return CpuLocal<float>(byteOff).GetValue(idx);
#endif
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void UbStoreF32(uint32_t byteOff, uint32_t idx, float val)
    {
#if GNSQ_NPU
        reinterpret_cast<volatile __ubuf__ float*>(static_cast<uintptr_t>(byteOff))[idx] = val;
#else
        CpuLocal<float>(byteOff).SetValue(idx, val);
#endif
    }

    template <typename T>
    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void UbStoreStat(uint32_t byteOff, uint32_t idx, float val)
    {
#if GNSQ_NPU
        if constexpr (sizeof(T) == 2) {
            reinterpret_cast<volatile __ubuf__ half*>(static_cast<uintptr_t>(byteOff))[idx] = static_cast<half>(val);
        } else {
            reinterpret_cast<volatile __ubuf__ float*>(static_cast<uintptr_t>(byteOff))[idx] = val;
        }
#else
        CpuLocal<T>(byteOff).SetValue(idx, static_cast<T>(val));
#endif
    }

    // ---- DMA Load / Store ----
    template <typename T>
    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void Load1D(
        uint32_t dstOff, const __gm__ T* srcGm, uint64_t elemOff, uint32_t count)
    {
        const uint32_t bytes = count * static_cast<uint32_t>(sizeof(T));
        constexpr uint32_t alignElems = 32U / static_cast<uint32_t>(sizeof(T));
#if GNSQ_NPU
        if (((elemOff & static_cast<uint64_t>(alignElems - 1U)) == 0ULL) && ((bytes & 31U) == 0U)) {
            copy_gm_to_ubuf(UbPtr<T>(dstOff), const_cast<__gm__ T*>(srcGm + elemOff),
                0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
        } else if constexpr (sizeof(T) == 2) {
            copy_gm_to_ubuf_align_b16(UbPtr<half>(dstOff), const_cast<__gm__ half*>(srcGm + elemOff),
                0, 1, bytes, 0, 0, 0, 0);
        } else {
            copy_gm_to_ubuf_align_b32(UbPtr<float>(dstOff), const_cast<__gm__ float*>(srcGm + elemOff),
                0, 1, bytes, 0, 0, 0, 0);
        }
#else
        GlobalTensor<T> g;
        g.SetGlobalBuffer(const_cast<__gm__ T*>(srcGm + elemOff), count);
        if ((bytes & 31U) == 0U) {
            DataCopy(CpuLocal<T>(dstOff), g, count);
        } else {
            const DataCopyExtParams cp{1U, bytes, 0U, 0U, 0U};
            const DataCopyPadExtParams<T> pp{false, 0U, 0U, static_cast<T>(0)};
            DataCopyPad(CpuLocal<T>(dstOff), g, cp, pp);
        }
#endif
    }

    template <typename T>
    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void Load1DAligned(
        uint32_t dstOff, const __gm__ T* srcGm, uint64_t elemOff, uint32_t count)
    {
        const uint32_t bytes = count * static_cast<uint32_t>(sizeof(T));
#if GNSQ_NPU
        copy_gm_to_ubuf(UbPtr<T>(dstOff), const_cast<__gm__ T*>(srcGm + elemOff),
            0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
#else
        GlobalTensor<T> g;
        g.SetGlobalBuffer(const_cast<__gm__ T*>(srcGm + elemOff), count);
        DataCopy(CpuLocal<T>(dstOff), g, count);
#endif
    }

    template <typename T>
    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void Load2DPadZero(
        uint32_t dstOff, const __gm__ T* srcGm, uint64_t elemOff, uint32_t rows, uint32_t cols, uint32_t rowStrideElems)
    {
        const uint32_t rowBytes = cols * static_cast<uint32_t>(sizeof(T));
        constexpr uint32_t alignElems = 32U / static_cast<uint32_t>(sizeof(T));
        const uint32_t colsAl = AlignUpU32(cols, alignElems);
        const uint8_t rPad = static_cast<uint8_t>(colsAl - cols);
        const uint32_t dstGapBlks = (rowStrideElems - colsAl) / alignElems;
#if GNSQ_NPU
        set_mov_pad_val(0);
        if constexpr (sizeof(T) == 2) {
            copy_gm_to_ubuf_align_b16(UbPtr<half>(dstOff), const_cast<__gm__ half*>(srcGm + elemOff),
                0, static_cast<uint16_t>(rows), rowBytes, 0, rPad, 0U, dstGapBlks);
        } else {
            copy_gm_to_ubuf_align_b32(UbPtr<float>(dstOff), const_cast<__gm__ float*>(srcGm + elemOff),
                0, static_cast<uint16_t>(rows), rowBytes, 0, rPad, 0U, dstGapBlks);
        }
#else
        GlobalTensor<T> g;
        g.SetGlobalBuffer(const_cast<__gm__ T*>(srcGm + elemOff), rows * cols);
        const DataCopyExtParams cp{static_cast<uint16_t>(rows), rowBytes, 0U, dstGapBlks, 0U};
        const DataCopyPadExtParams<T> pp{true, 0U, rPad, static_cast<T>(0)};
        DataCopyPad(CpuLocal<T>(dstOff), g, cp, pp);
#endif
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void Store1DS8(
        __gm__ int8_t* dstGm, uint64_t elemOff, uint32_t srcOff, uint32_t count)
    {
#if GNSQ_NPU
        if (((elemOff & 31ULL) == 0ULL) && ((count & 31U) == 0U)) {
            copy_ubuf_to_gm(dstGm + elemOff, UbPtr<int8_t>(srcOff),
                0, 1, static_cast<uint16_t>(count >> 5), 0, 0);
        } else {
            copy_ubuf_to_gm_align_b8(dstGm + elemOff, UbPtr<int8_t>(srcOff),
                0, 1, count, 0, 0, 0U, 0U);
        }
#else
        GlobalTensor<int8_t> g;
        g.SetGlobalBuffer(dstGm + elemOff, count);
        if ((count & 31U) == 0U) {
            DataCopy(g, CpuLocal<int8_t>(srcOff), count);
        } else {
            const DataCopyExtParams cp{1U, count, 0U, 0U, 0U};
            DataCopyPad(g, CpuLocal<int8_t>(srcOff), cp);
        }
#endif
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void Store1DS8Aligned(
        __gm__ int8_t* dstGm, uint64_t elemOff, uint32_t srcOff, uint32_t count)
    {
#if GNSQ_NPU
        copy_ubuf_to_gm(dstGm + elemOff, UbPtr<int8_t>(srcOff),
            0, 1, static_cast<uint16_t>(count >> 5), 0, 0);
#else
        GlobalTensor<int8_t> g;
        g.SetGlobalBuffer(dstGm + elemOff, count);
        DataCopy(g, CpuLocal<int8_t>(srcOff), count);
#endif
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void Store2DS8Packed(
        __gm__ int8_t* dstGm, uint64_t elemOff, uint32_t srcOff, uint32_t rows, uint32_t cols, uint32_t srcRowBytes)
    {
        const uint32_t colsAl32 = AlignUpU32(cols, 32U);
        const uint32_t srcGapBlks = (srcRowBytes - colsAl32) >> 5;
#if GNSQ_NPU
        copy_ubuf_to_gm_align_b8(dstGm + elemOff, UbPtr<int8_t>(srcOff),
            0, static_cast<uint16_t>(rows), cols, 0, 0, srcGapBlks, 0U);
#else
        GlobalTensor<int8_t> g;
        g.SetGlobalBuffer(dstGm + elemOff, rows * cols);
        const DataCopyExtParams cp{static_cast<uint16_t>(rows), cols, srcGapBlks, 0U, 0U};
        DataCopyPad(g, CpuLocal<int8_t>(srcOff), cp);
#endif
    }

    template <typename T>
    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void Store1DStats(
        __gm__ T* dstGm, uint64_t elemOff, uint32_t srcOff, uint32_t count)
    {
        const uint32_t bytes = count * static_cast<uint32_t>(sizeof(T));
        constexpr uint32_t alignElems = 32U / static_cast<uint32_t>(sizeof(T));
#if GNSQ_NPU
        if (((elemOff & static_cast<uint64_t>(alignElems - 1U)) == 0ULL) && ((bytes & 31U) == 0U)) {
            copy_ubuf_to_gm(dstGm + elemOff, UbPtr<T>(srcOff),
                0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
        } else if constexpr (sizeof(T) == 2) {
            copy_ubuf_to_gm_align_b16(dstGm + elemOff, UbPtr<half>(srcOff),
                0, 1, bytes, 0, 0, 0U, 0U);
        } else {
            copy_ubuf_to_gm_align_b32(dstGm + elemOff, UbPtr<float>(srcOff),
                0, 1, bytes, 0, 0, 0U, 0U);
        }
#else
        GlobalTensor<T> g;
        g.SetGlobalBuffer(dstGm + elemOff, count);
        if ((bytes & 31U) == 0U) {
            DataCopy(g, CpuLocal<T>(srcOff), count);
        } else {
            const DataCopyExtParams cp{1U, bytes, 0U, 0U, 0U};
            DataCopyPad(g, CpuLocal<T>(srcOff), cp);
        }
#endif
    }

    // ---- Vector Primitives ----
    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void Vadd(
        uint32_t d, uint32_t s0, uint32_t s1, uint8_t rep)
    {
#if GNSQ_NPU
        vadd(UbPtr<float>(d), UbPtr<float>(s0), UbPtr<float>(s1), rep, 1, 1, 1, 8, 8, 8);
#else
        Add<float, false>(CpuLocal<float>(d), CpuLocal<float>(s0), CpuLocal<float>(s1),
            MASK_PLACEHOLDER, rep, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
#endif
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void VaddBlk0(
        uint32_t d, uint32_t s0, uint32_t s1Blk32, uint8_t rep)
    {
#if GNSQ_NPU
        vadd(UbPtr<float>(d), UbPtr<float>(s0), UbPtr<float>(s1Blk32), rep, 1, 1, 0, 8, 8, 0);
#else
        Add<float, false>(CpuLocal<float>(d), CpuLocal<float>(s0), CpuLocal<float>(s1Blk32),
            MASK_PLACEHOLDER, rep, BinaryRepeatParams(1, 1, 0, 8, 8, 0));
#endif
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void Vadd1Scalar(
        uint32_t d, uint32_t s0, uint32_t s1)
    {
        SetNormMaskF32(1U);
        Vadd(d, s0, s1, 1U);
        RestoreFullMask();
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void Vmul(
        uint32_t d, uint32_t s0, uint32_t s1, uint8_t rep)
    {
#if GNSQ_NPU
        vmul(UbPtr<float>(d), UbPtr<float>(s0), UbPtr<float>(s1), rep, 1, 1, 1, 8, 8, 8);
#else
        Mul<float, false>(CpuLocal<float>(d), CpuLocal<float>(s0), CpuLocal<float>(s1),
            MASK_PLACEHOLDER, rep, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
#endif
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void VmulBlk0(
        uint32_t d, uint32_t s0, uint32_t s1Blk32, uint8_t rep)
    {
#if GNSQ_NPU
        vmul(UbPtr<float>(d), UbPtr<float>(s0), UbPtr<float>(s1Blk32), rep, 1, 1, 0, 8, 8, 0);
#else
        Mul<float, false>(CpuLocal<float>(d), CpuLocal<float>(s0), CpuLocal<float>(s1Blk32),
            MASK_PLACEHOLDER, rep, BinaryRepeatParams(1, 1, 0, 8, 8, 0));
#endif
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void Vdiv(
        uint32_t d, uint32_t s0, uint32_t s1, uint8_t rep)
    {
#if GNSQ_NPU
        vdiv(UbPtr<float>(d), UbPtr<float>(s0), UbPtr<float>(s1), rep, 1, 1, 1, 8, 8, 8);
#else
        Div<float, false>(CpuLocal<float>(d), CpuLocal<float>(s0), CpuLocal<float>(s1),
            MASK_PLACEHOLDER, rep, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
#endif
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void VdivBlk0(
        uint32_t d, uint32_t s0, uint32_t s1Blk32, uint8_t rep)
    {
#if GNSQ_NPU
        vdiv(UbPtr<float>(d), UbPtr<float>(s0), UbPtr<float>(s1Blk32), rep, 1, 1, 0, 8, 8, 0);
#else
        Div<float, false>(CpuLocal<float>(d), CpuLocal<float>(s0), CpuLocal<float>(s1Blk32),
            MASK_PLACEHOLDER, rep, BinaryRepeatParams(1, 1, 0, 8, 8, 0));
#endif
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void VdivNumBlk0(
        uint32_t d, uint32_t numBlk32, uint32_t s1, uint8_t rep)
    {
#if GNSQ_NPU
        vdiv(UbPtr<float>(d), UbPtr<float>(numBlk32), UbPtr<float>(s1), rep, 1, 0, 1, 8, 0, 8);
#else
        Div<float, false>(CpuLocal<float>(d), CpuLocal<float>(numBlk32), CpuLocal<float>(s1),
            MASK_PLACEHOLDER, rep, BinaryRepeatParams(1, 0, 1, 8, 0, 8));
#endif
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void VbrcbF32(
        uint32_t d, uint32_t s, uint16_t dstBlkStride, uint16_t dstRepStride, uint8_t rep)
    {
#if GNSQ_NPU
        vbrcb(UbPtr<uint32_t>(d), UbPtr<uint32_t>(s), dstBlkStride, dstRepStride, rep);
#else
        Brcb<float>(CpuLocal<float>(d), CpuLocal<float>(s), rep, BrcbRepeatParams(dstBlkStride, dstRepStride));
        RestoreFullMask();
#endif
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void Vadds(
        uint32_t d, uint32_t s, float val, uint8_t rep)
    {
#if GNSQ_NPU
        vadds(UbPtr<float>(d), UbPtr<float>(s), val, rep, 1, 1, 8, 8);
#else
        Adds<float, false>(CpuLocal<float>(d), CpuLocal<float>(s), val,
            MASK_PLACEHOLDER, rep, UnaryRepeatParams(1, 1, 8, 8));
#endif
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void Vmuls(
        uint32_t d, uint32_t s, float val, uint8_t rep)
    {
#if GNSQ_NPU
        vmuls(UbPtr<float>(d), UbPtr<float>(s), val, rep, 1, 1, 8, 8);
#else
        Muls<float, false>(CpuLocal<float>(d), CpuLocal<float>(s), val,
            MASK_PLACEHOLDER, rep, UnaryRepeatParams(1, 1, 8, 8));
#endif
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void Vdup(
        uint32_t d, float val, uint8_t rep)
    {
#if GNSQ_NPU
        vector_dup(UbPtr<float>(d), val, rep, 1, 1, 8, 8);
#else
        Duplicate<float, false>(CpuLocal<float>(d), val, MASK_PLACEHOLDER, rep, 1U, 8U);
#endif
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void Vexp(
        uint32_t d, uint32_t s, uint8_t rep)
    {
#if GNSQ_NPU
        vexp(UbPtr<float>(d), UbPtr<float>(s), rep, 1, 1, 8, 8);
#else
        Exp<float, false>(CpuLocal<float>(d), CpuLocal<float>(s),
            MASK_PLACEHOLDER, rep, UnaryRepeatParams(1, 1, 8, 8));
#endif
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void Vsqrt1(uint32_t d, uint32_t s)
    {
        SetNormMaskF32(1U);
#if GNSQ_NPU
        vsqrt(UbPtr<float>(d), UbPtr<float>(s), 1, 1, 1, 8, 8);
#else
        Sqrt<float, false>(CpuLocal<float>(d), CpuLocal<float>(s),
            MASK_PLACEHOLDER, 1U, UnaryRepeatParams(1, 1, 8, 8));
#endif
        RestoreFullMask();
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void VsqrtBatch(uint32_t d, uint32_t s, uint32_t lanes)
    {
        if (lanes < 64U) {
            SetNormMaskF32(lanes);
        }
#if GNSQ_NPU
        vsqrt(UbPtr<float>(d), UbPtr<float>(s), 1, 1, 1, 8, 8);
#else
        Sqrt<float, false>(CpuLocal<float>(d), CpuLocal<float>(s),
            MASK_PLACEHOLDER, 1U, UnaryRepeatParams(1, 1, 8, 8));
#endif
        if (lanes < 64U) {
            RestoreFullMask();
        }
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void VcaddBatch(uint32_t d, uint32_t s, uint8_t rep)
    {
#if GNSQ_NPU
        vcadd(UbPtr<float>(d), UbPtr<float>(s), rep, 1, 1, 8, 0);
#else
        WholeReduceSum<float, false>(CpuLocal<float>(d), CpuLocal<float>(s), MASK_PLACEHOLDER, rep, 1U, 1U, 8U);
#endif
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void VcaddStrided(
        uint32_t d, uint32_t s, uint8_t rep, uint16_t srcRepStride, uint32_t maskLanes)
    {
        if (maskLanes < 64U) {
            SetNormMaskF32(maskLanes);
        }
#if GNSQ_NPU
        vcadd(UbPtr<float>(d), UbPtr<float>(s), rep, 1, 1, srcRepStride, 0);
#else
        WholeReduceSum<float, false>(CpuLocal<float>(d), CpuLocal<float>(s), MASK_PLACEHOLDER, rep, 1U, 1U, srcRepStride);
#endif
        if (maskLanes < 64U) {
            RestoreFullMask();
        }
    }

    // Pure on-vector exact-precision rstd = 1.0f / sqrt(var + eps) for lanes in [1..64] (ZERO V_S, ZERO S_V, ZERO 64-bit div!)
    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void ComputeOnVecRstdBatch(
        uint32_t rstdOff, uint32_t sumSqOff, uint32_t oneBlkOff, uint32_t mFltBlkOff,
        uint32_t lanes, bool pow2M, float invM, float eps)
    {
        if (lanes < 64U) {
            SetNormMaskF32(lanes);
        }
        if (pow2M) {
            Vmuls(rstdOff, sumSqOff, invM, 1U);
        } else {
            VdivBlk0(rstdOff, sumSqOff, mFltBlkOff, 1U);
        }
        BarrierV();
        Vadds(rstdOff, rstdOff, eps, 1U);
        BarrierV();
#if GNSQ_NPU
        vsqrt(UbPtr<float>(rstdOff), UbPtr<float>(rstdOff), 1, 1, 1, 8, 8);
#else
        Sqrt<float, false>(CpuLocal<float>(rstdOff), CpuLocal<float>(rstdOff),
            MASK_PLACEHOLDER, 1U, UnaryRepeatParams(1, 1, 8, 8));
#endif
        BarrierV();
        VdivNumBlk0(rstdOff, oneBlkOff, rstdOff, 1U);
        if (lanes < 64U) {
            RestoreFullMask();
        }
    }

    // Fast scalar-sync-free single-element rstd on PIPE_V (for Key 1 FP16 / Key 2 FP16 when scalar var is already computed!)
    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline float ComputeFastHwRstd(
        uint32_t redOff, float varVal, float eps)
    {
        UbStoreF32(redOff, 0U, varVal + eps);
        UbStoreF32(redOff + 32U, 0U, 1.0f);
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        SetNormMaskF32(1U);
#if GNSQ_NPU
        vsqrt(UbPtr<float>(redOff), UbPtr<float>(redOff), 1, 1, 1, 8, 8);
        BarrierV();
        vdiv(UbPtr<float>(redOff), UbPtr<float>(redOff + 32U), UbPtr<float>(redOff), 1, 1, 1, 1, 8, 8, 8);
#else
        Sqrt<float, false>(CpuLocal<float>(redOff), CpuLocal<float>(redOff),
            MASK_PLACEHOLDER, 1U, UnaryRepeatParams(1, 1, 8, 8));
        BarrierV();
        Div<float, false>(CpuLocal<float>(redOff), CpuLocal<float>(redOff + 32U), CpuLocal<float>(redOff),
            MASK_PLACEHOLDER, 1U, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
#endif
        RestoreFullMask();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        return UbLoadF32(redOff, 0U);
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void Vmins(
        uint32_t d, uint32_t s, float val, uint8_t rep)
    {
#if GNSQ_NPU
        vmins(UbPtr<float>(d), UbPtr<float>(s), val, rep, 1, 1, 8, 8);
#else
        Mins<float, false>(CpuLocal<float>(d), CpuLocal<float>(s), val,
            MASK_PLACEHOLDER, rep, UnaryRepeatParams(1, 1, 8, 8));
#endif
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void Vmaxs(
        uint32_t d, uint32_t s, float val, uint8_t rep)
    {
#if GNSQ_NPU
        vmaxs(UbPtr<float>(d), UbPtr<float>(s), val, rep, 1, 1, 8, 8);
#else
        Maxs<float, false>(CpuLocal<float>(d), CpuLocal<float>(s), val,
            MASK_PLACEHOLDER, rep, UnaryRepeatParams(1, 1, 8, 8));
#endif
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void Vcadd1(uint32_t d, uint32_t s)
    {
#if GNSQ_NPU
        vcadd(UbPtr<float>(d), UbPtr<float>(s), 1, 1, 1, 8, 0);
#else
        WholeReduceSum<float, false>(CpuLocal<float>(d), CpuLocal<float>(s), MASK_PLACEHOLDER, 1U, 1U, 1U, 8U);
#endif
    }

    // Universal vcgadd step: reduces count floats (1..8192) -> ceil(count/8) floats via exact hardware binary tree!
    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void VcgaddCount(
        uint32_t d, uint32_t s, uint32_t count)
    {
#if GNSQ_NPU
        const uint32_t full = count >> 6;
        const uint32_t rem = count & 63U;
        if (full > 0U) {
            vcgadd(UbPtr<float>(d), UbPtr<float>(s), static_cast<uint8_t>(full), 1, 1, 8);
        }
        if (rem > 0U) {
            SetNormMaskF32(rem);
            vcgadd(UbPtr<float>(d + (full << 5)), UbPtr<float>(s + (full << 8)), 1, 1, 1, 8);
            RestoreFullMask();
        }
#else
        LocalTensor<float> dt = CpuLocal<float>(d);
        LocalTensor<float> st = CpuLocal<float>(s);
        const uint32_t nBlk = (count + 7U) >> 3;
        for (uint32_t b = 0U; b < nBlk; ++b) {
            const uint32_t base = b << 3;
            const uint32_t valid = (count - base < 8U) ? (count - base) : 8U;
            float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t i = 0U; i < valid; ++i) {
                v[i] = st.GetValue(base + i);
            }
            const float s0 = v[0] + v[1];
            const float s1 = v[2] + v[3];
            const float s2 = v[4] + v[5];
            const float s3 = v[6] + v[7];
            dt.SetValue(b, (s0 + s1) + (s2 + s3));
        }
#endif
    }

    // Ultra-fast 1-to-4 op pure binary-tree pairwise block reducer for ANY count in [1..8192]!
    // scratchOff needs 4608 B (bufA = 4096 B, bufB = 512 B). ZERO bank conflicts, ZERO strided copy!
    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void VcgaddReduceBlock(
        uint32_t redOff, uint32_t srcOff, uint32_t scratchOff, uint32_t count)
    {
        if (count <= 64U) {
            if (count < 64U) {
                SetNormMaskF32(count);
            }
            Vcadd1(redOff, srcOff);
            if (count < 64U) {
                RestoreFullMask();
            }
            return;
        }
        const uint32_t bufA = scratchOff;         // 4096 B (1024 floats)
        const uint32_t bufB = scratchOff + 4096U; // 512 B  (128 floats)
        VcgaddCount(bufA, srcOff, count);
        BarrierV();
        uint32_t n = (count + 7U) >> 3;           // <= 1024
        uint32_t cur = bufA;
        if (n > 64U) {
            VcgaddCount(bufB, bufA, n);
            BarrierV();
            n = (n + 7U) >> 3;                    // <= 128
            cur = bufB;
            if (n > 64U) {
                VcgaddCount(bufA, bufB, n);
                BarrierV();
                n = (n + 7U) >> 3;                // <= 16
                cur = bufA;
            }
        }
        if (n < 64U) {
            SetNormMaskF32(n);
        }
        Vcadd1(redOff, cur);
        if (n < 64U) {
            RestoreFullMask();
        }
    }

    // Ultra-fast 4-barrier dual-8K reducer for 16,384 FP32 elements -> writes blk0 at redOff, blk1 at redOff+32!
    // scratchOff needs 8704 B (bufA = 8192 B, bufB = 512 B? Wait: 256 floats = 1024 B -> 9216 B!).
    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void VcgaddReduce16K(
        uint32_t redOff, uint32_t srcOff, uint32_t scratchOff)
    {
        const uint32_t bufA = scratchOff;         // 8192 B (2048 floats)
        const uint32_t bufB = scratchOff + 8192U; // 1024 B (256 floats)
#if GNSQ_NPU
        vcgadd(UbPtr<float>(bufA),         UbPtr<float>(srcOff),         128, 1, 1, 8);
        vcgadd(UbPtr<float>(bufA + 4096U), UbPtr<float>(srcOff + 32768U), 128, 1, 1, 8);
        BarrierV();
        vcgadd(UbPtr<float>(bufB),         UbPtr<float>(bufA),           32, 1, 1, 8);
        BarrierV();
        vcgadd(UbPtr<float>(bufA),         UbPtr<float>(bufB),           4, 1, 1, 8);
        BarrierV();
        SetNormMaskF32(16U);
        vcadd(UbPtr<float>(redOff),        UbPtr<float>(bufA),           1, 1, 1, 8, 0);
        vcadd(UbPtr<float>(redOff + 32U),  UbPtr<float>(bufA + 64U),     1, 1, 1, 8, 0);
        RestoreFullMask();
#else
        VcgaddReduceBlock(redOff, srcOff, scratchOff, 8192U);
        VcgaddReduceBlock(redOff + 32U, srcOff + 32768U, scratchOff, 8192U);
#endif
    }

    // Block reduce: reduces each 8-float block into 1 float (nFloats in {8..1024} -> nLeaves floats!)
    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void VcgaddLeaves(
        uint32_t d, uint32_t s, uint32_t nLeaves)
    {
        const uint32_t nFloats = nLeaves << 3;
        const uint8_t rep = (nFloats >= 64U) ? static_cast<uint8_t>(nFloats >> 6) : 1U;
#if GNSQ_NPU
        if (nFloats < 64U) {
            SetNormMaskF32(nFloats);
        }
        vcgadd(UbPtr<float>(d), UbPtr<float>(s), rep, 1, 1, 8);
        if (nFloats < 64U) {
            RestoreFullMask();
        }
#else
        VcgaddCount(d, s, nFloats);
#endif
    }

    // Whole binary-tree reduce of nLeaves floats (nLeaves in {1,2,4,8,16,32,64}) -> redOff[0]
    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void VcaddLeaves(
        uint32_t d, uint32_t s, uint32_t nLeaves)
    {
#if GNSQ_NPU
        if (nLeaves == 1U) {
            SetNormMaskF32(1U);
            vadds(UbPtr<float>(d), UbPtr<float>(s), 0.0f, 1, 1, 1, 8, 8);
            RestoreFullMask();
            return;
        }
        if (nLeaves < 64U) {
            SetNormMaskF32(nLeaves);
        }
        vcadd(UbPtr<float>(d), UbPtr<float>(s), 1, 1, 1, 8, 0);
        if (nLeaves < 64U) {
            RestoreFullMask();
        }
#else
        LocalTensor<float> dt = CpuLocal<float>(d);
        LocalTensor<float> st = CpuLocal<float>(s);
        float tmp[64];
        for (uint32_t i = 0U; i < nLeaves; ++i) {
            tmp[i] = st.GetValue(i);
        }
        uint32_t cur = nLeaves;
        while (cur > 1U) {
            const uint32_t h = cur >> 1;
            for (uint32_t i = 0U; i < h; ++i) {
                tmp[i] = tmp[i * 2U] + tmp[i * 2U + 1U];
            }
            cur = h;
        }
        dt.SetValue(0U, tmp[0]);
#endif
    }

    // ---- 17-Block Zero-Bank-Conflict Strided Leaf Primitives (used for FP32 0-ULP NumPy exact!) ----
    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void VaddsContigToStrided17(
        uint32_t stridedOff, uint32_t contigF32Off, float val, uint8_t nLeaves)
    {
#if GNSQ_NPU
        vadds(UbPtr<float>(stridedOff),        UbPtr<float>(contigF32Off),        val, nLeaves, 1, 1, 17, 16);
        vadds(UbPtr<float>(stridedOff + 256U), UbPtr<float>(contigF32Off + 256U), val, nLeaves, 1, 1, 17, 16);
#else
        LocalTensor<float> dt = CpuLocal<float>(stridedOff);
        LocalTensor<float> st = CpuLocal<float>(contigF32Off);
        for (uint32_t L = 0U; L < static_cast<uint32_t>(nLeaves); ++L) {
            const uint32_t dBase = L * 136U;
            const uint32_t sBase = L * 128U;
            for (uint32_t i = 0U; i < 128U; ++i) {
                dt.SetValue(dBase + i, st.GetValue(sBase + i) + val);
            }
        }
#endif
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void VaddsStrided17InPlace(
        uint32_t stridedOff, float val, uint8_t nLeaves)
    {
#if GNSQ_NPU
        vadds(UbPtr<float>(stridedOff),        UbPtr<float>(stridedOff),        val, nLeaves, 1, 1, 17, 17);
        vadds(UbPtr<float>(stridedOff + 256U), UbPtr<float>(stridedOff + 256U), val, nLeaves, 1, 1, 17, 17);
#else
        LocalTensor<float> dt = CpuLocal<float>(stridedOff);
        for (uint32_t L = 0U; L < static_cast<uint32_t>(nLeaves); ++L) {
            const uint32_t dBase = L * 136U;
            for (uint32_t i = 0U; i < 128U; ++i) {
                dt.SetValue(dBase + i, dt.GetValue(dBase + i) + val);
            }
        }
#endif
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void VmulStrided17Square(
        uint32_t stridedOff, uint8_t nLeaves)
    {
#if GNSQ_NPU
        vmul(UbPtr<float>(stridedOff),        UbPtr<float>(stridedOff),        UbPtr<float>(stridedOff),        nLeaves, 1, 1, 1, 17, 17, 17);
        vmul(UbPtr<float>(stridedOff + 256U), UbPtr<float>(stridedOff + 256U), UbPtr<float>(stridedOff + 256U), nLeaves, 1, 1, 1, 17, 17, 17);
#else
        LocalTensor<float> dt = CpuLocal<float>(stridedOff);
        for (uint32_t L = 0U; L < static_cast<uint32_t>(nLeaves); ++L) {
            const uint32_t dBase = L * 136U;
            for (uint32_t i = 0U; i < 128U; ++i) {
                const float v = dt.GetValue(dBase + i);
                dt.SetValue(dBase + i, v * v);
            }
        }
#endif
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void VmulContigToStrided17Square(
        uint32_t stridedOff, uint32_t contigF32Off, uint8_t nLeaves)
    {
#if GNSQ_NPU
        vmul(UbPtr<float>(stridedOff),        UbPtr<float>(contigF32Off),        UbPtr<float>(contigF32Off),        nLeaves, 1, 1, 1, 17, 16, 16);
        vmul(UbPtr<float>(stridedOff + 256U), UbPtr<float>(contigF32Off + 256U), UbPtr<float>(contigF32Off + 256U), nLeaves, 1, 1, 1, 17, 16, 16);
#else
        LocalTensor<float> dt = CpuLocal<float>(stridedOff);
        LocalTensor<float> st = CpuLocal<float>(contigF32Off);
        for (uint32_t L = 0U; L < static_cast<uint32_t>(nLeaves); ++L) {
            const uint32_t dBase = L * 136U;
            const uint32_t sBase = L * 128U;
            for (uint32_t i = 0U; i < 128U; ++i) {
                const float v = st.GetValue(sBase + i);
                dt.SetValue(dBase + i, v * v);
            }
        }
#endif
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void VaddsLeafStrided(
        uint32_t d, uint32_t s, uint8_t rep, uint32_t maskLanes, uint8_t srcBlkStride, uint8_t srcRepStride)
    {
#if GNSQ_NPU
        if (maskLanes < 64U) {
            SetNormMaskF32(maskLanes);
        }
        vadds(UbPtr<float>(d), UbPtr<float>(s), 0.0f, rep, 1, srcBlkStride, 8, srcRepStride);
        if (maskLanes < 64U) {
            RestoreFullMask();
        }
#else
        LocalTensor<float> dt = CpuLocal<float>(d);
        LocalTensor<float> st = CpuLocal<float>(s);
        const uint32_t nBlk = (maskLanes < 64U) ? (maskLanes >> 3) : 8U;
        for (uint32_t r = 0U; r < static_cast<uint32_t>(rep); ++r) {
            for (uint32_t b = 0U; b < nBlk; ++b) {
                const uint32_t dBase = (r * 8U + b) * 8U;
                const uint32_t sBase = (r * static_cast<uint32_t>(srcRepStride) + b * static_cast<uint32_t>(srcBlkStride)) * 8U;
                for (uint32_t lane = 0U; lane < 8U; ++lane) {
                    dt.SetValue(dBase + lane, st.GetValue(sBase + lane));
                }
            }
        }
#endif
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void VaddLeafStrided(
        uint32_t d, uint32_t s0, uint32_t s1, uint8_t rep, uint32_t maskLanes, uint8_t src1BlkStride, uint8_t src1RepStride)
    {
#if GNSQ_NPU
        if (maskLanes < 64U) {
            SetNormMaskF32(maskLanes);
        }
        vadd(UbPtr<float>(d), UbPtr<float>(s0), UbPtr<float>(s1), rep, 1, 1, src1BlkStride, 8, 8, src1RepStride);
        if (maskLanes < 64U) {
            RestoreFullMask();
        }
#else
        LocalTensor<float> dt = CpuLocal<float>(d);
        LocalTensor<float> a = CpuLocal<float>(s0);
        LocalTensor<float> b = CpuLocal<float>(s1);
        const uint32_t nBlk = (maskLanes < 64U) ? (maskLanes >> 3) : 8U;
        for (uint32_t r = 0U; r < static_cast<uint32_t>(rep); ++r) {
            for (uint32_t bk = 0U; bk < nBlk; ++bk) {
                const uint32_t dBase = (r * 8U + bk) * 8U;
                const uint32_t s1Base = (r * static_cast<uint32_t>(src1RepStride) + bk * static_cast<uint32_t>(src1BlkStride)) * 8U;
                for (uint32_t lane = 0U; lane < 8U; ++lane) {
                    dt.SetValue(dBase + lane, a.GetValue(dBase + lane) + b.GetValue(s1Base + lane));
                }
            }
        }
#endif
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void VconvF16ToF32(
        uint32_t d, uint32_t s, uint8_t rep)
    {
#if GNSQ_NPU
        vconv_f162f32(UbPtr<float>(d), UbPtr<half>(s), rep, 1, 1, 8, 4);
#else
        Cast<float, half, false>(CpuLocal<float>(d), CpuLocal<half>(s), RoundMode::CAST_NONE,
            MASK_PLACEHOLDER, rep, UnaryRepeatParams(1, 1, 8, 4));
#endif
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void VconvF32Rint(
        uint32_t d, uint32_t s, uint8_t rep)
    {
#if GNSQ_NPU
        vconv_f322f32r(UbPtr<float>(d), UbPtr<float>(s), rep, 1, 1, 8, 8);
#else
        Cast<float, float, false>(CpuLocal<float>(d), CpuLocal<float>(s), RoundMode::CAST_RINT,
            MASK_PLACEHOLDER, rep, UnaryRepeatParams(1, 1, 8, 8));
#endif
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void VconvF32ToF16(
        uint32_t d, uint32_t s, uint8_t rep)
    {
#if GNSQ_NPU
        vconv_f322f16(UbPtr<half>(d), UbPtr<float>(s), rep, 1, 1, 4, 8);
#else
        Cast<half, float, false>(CpuLocal<half>(d), CpuLocal<float>(s), RoundMode::CAST_NONE,
            MASK_PLACEHOLDER, rep, UnaryRepeatParams(1, 1, 4, 8));
#endif
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void VconvF16ToS8(
        uint32_t d, uint32_t s, uint8_t rep128)
    {
#if GNSQ_NPU
        vconv_f162s8z(UbPtr<int8_t>(d), UbPtr<half>(s), rep128, 1, 1, 4, 8);
#else
        SetMaskNorm();
        SetVectorMask<half, MaskMode::NORMAL>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        Cast<int8_t, half, false>(CpuLocal<int8_t>(d), CpuLocal<half>(s), RoundMode::CAST_TRUNC,
            MASK_PLACEHOLDER, rep128, UnaryRepeatParams(1, 1, 4, 8));
        SetVectorMask<float, MaskMode::NORMAL>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
#endif
    }

    // 1-instruction strided FP16->S8 row converter for Key 4 (sAl in {16, 48}, rows <= 256!)
    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void VconvF16ToS8Rows(
        uint32_t d, uint32_t s, uint32_t rows, uint32_t rowLanes, uint16_t dstRepStride, uint16_t srcRepStride)
    {
#if GNSQ_NPU
        const uint64_t lo = (rowLanes >= 64U) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << rowLanes) - 1ULL);
        set_vector_mask(0ULL, lo);
        uint32_t rem = rows;
        uint32_t curD = d;
        uint32_t curS = s;
        while (rem > 0U) {
            const uint32_t take = (rem > 255U) ? 255U : rem;
            vconv_f162s8z(UbPtr<int8_t>(curD), UbPtr<half>(curS), static_cast<uint8_t>(take),
                1, 1, dstRepStride, srcRepStride);
            curD += take * static_cast<uint32_t>(dstRepStride) * 32U;
            curS += take * static_cast<uint32_t>(srcRepStride) * 32U;
            rem -= take;
        }
        RestoreFullMask();
#else
        const uint32_t dBytes = static_cast<uint32_t>(dstRepStride) * 32U;
        const uint32_t sBytes = static_cast<uint32_t>(srcRepStride) * 32U;
        for (uint32_t r = 0U; r < rows; ++r) {
            VconvF16ToS8(d + r * dBytes, s + r * sBytes, 1U);
        }
#endif
    }

    // ---- Aligned Masked Length Helpers (S == 1 || S % 8 == 0 fast path) ----
    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void VmulsLen(
        uint32_t d, uint32_t s, float val, uint32_t len)
    {
        const uint32_t full = len >> 6;
        const uint32_t rem = len & 63U;
        if (full > 0U) {
            Vmuls(d, s, val, static_cast<uint8_t>(full));
        }
        if (rem > 0U) {
            const uint32_t off = full << 8;
            SetNormMaskF32(rem);
            Vmuls(d + off, s + off, val, 1U);
            RestoreFullMask();
        }
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void VaddsLen(
        uint32_t d, uint32_t s, float val, uint32_t len)
    {
        const uint32_t full = len >> 6;
        const uint32_t rem = len & 63U;
        if (full > 0U) {
            Vadds(d, s, val, static_cast<uint8_t>(full));
        }
        if (rem > 0U) {
            const uint32_t off = full << 8;
            SetNormMaskF32(rem);
            Vadds(d + off, s + off, val, 1U);
            RestoreFullMask();
        }
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void VdupLen(
        uint32_t d, float val, uint32_t len)
    {
        const uint32_t full = len >> 6;
        const uint32_t rem = len & 63U;
        if (full > 0U) {
            Vdup(d, val, static_cast<uint8_t>(full));
        }
        if (rem > 0U) {
            const uint32_t off = full << 8;
            SetNormMaskF32(rem);
            Vdup(d + off, val, 1U);
            RestoreFullMask();
        }
    }

    // ---- Universal Arbitrary-Offset Range Helpers (handles ANY S: 3, 7, 13, 49, 100, 196, 319, ...) ----
    // Inserts BarrierV() ONLY when sharing a 64-float block with a previous channel ((pos & 63) != 0)!
    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void VmulsRange(
        uint32_t baseOff, uint32_t pos, uint32_t len, float val)
    {
        uint32_t cur = pos;
        uint32_t rem = len;
        if ((cur & 63U) != 0U) {
            BarrierV();
            const uint32_t lo = cur & 63U;
            const uint32_t take = (64U - lo < rem) ? (64U - lo) : rem;
            const uint32_t blkOff = baseOff + ((cur >> 6) << 8);
            SetMaskRangeF32(lo, lo + take);
            Vmuls(blkOff, blkOff, val, 1U);
            RestoreFullMask();
            cur += take;
            rem -= take;
        }
        const uint32_t full = rem >> 6;
        if (full > 0U) {
            const uint32_t blkOff = baseOff + (cur << 2);
            Vmuls(blkOff, blkOff, val, static_cast<uint8_t>(full));
            cur += (full << 6);
            rem &= 63U;
        }
        if (rem > 0U) {
            const uint32_t blkOff = baseOff + (cur << 2);
            SetNormMaskF32(rem);
            Vmuls(blkOff, blkOff, val, 1U);
            RestoreFullMask();
        }
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void VaddsRange(
        uint32_t baseOff, uint32_t pos, uint32_t len, float val)
    {
        uint32_t cur = pos;
        uint32_t rem = len;
        if ((cur & 63U) != 0U) {
            BarrierV();
            const uint32_t lo = cur & 63U;
            const uint32_t take = (64U - lo < rem) ? (64U - lo) : rem;
            const uint32_t blkOff = baseOff + ((cur >> 6) << 8);
            SetMaskRangeF32(lo, lo + take);
            Vadds(blkOff, blkOff, val, 1U);
            RestoreFullMask();
            cur += take;
            rem -= take;
        }
        const uint32_t full = rem >> 6;
        if (full > 0U) {
            const uint32_t blkOff = baseOff + (cur << 2);
            Vadds(blkOff, blkOff, val, static_cast<uint8_t>(full));
            cur += (full << 6);
            rem &= 63U;
        }
        if (rem > 0U) {
            const uint32_t blkOff = baseOff + (cur << 2);
            SetNormMaskF32(rem);
            Vadds(blkOff, blkOff, val, 1U);
            RestoreFullMask();
        }
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void VdupRange(
        uint32_t baseOff, uint32_t pos, uint32_t len, float val)
    {
        uint32_t cur = pos;
        uint32_t rem = len;
        if ((cur & 63U) != 0U) {
            BarrierV();
            const uint32_t lo = cur & 63U;
            const uint32_t take = (64U - lo < rem) ? (64U - lo) : rem;
            const uint32_t blkOff = baseOff + ((cur >> 6) << 8);
            SetMaskRangeF32(lo, lo + take);
            Vdup(blkOff, val, 1U);
            RestoreFullMask();
            cur += take;
            rem -= take;
        }
        const uint32_t full = rem >> 6;
        if (full > 0U) {
            const uint32_t blkOff = baseOff + (cur << 2);
            Vdup(blkOff, val, static_cast<uint8_t>(full));
            cur += (full << 6);
            rem &= 63U;
        }
        if (rem > 0U) {
            const uint32_t blkOff = baseOff + (cur << 2);
            SetNormMaskF32(rem);
            Vdup(blkOff, val, 1U);
            RestoreFullMask();
        }
    }

    // Barrier-free variants for k-colored disjoint-block non-8-aligned S < 64 channels!
    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void VmulsRangeNoBar(
        uint32_t baseOff, uint32_t pos, uint32_t len, float val)
    {
        uint32_t cur = pos;
        uint32_t rem = len;
        if ((cur & 63U) != 0U) {
            const uint32_t lo = cur & 63U;
            const uint32_t take = (64U - lo < rem) ? (64U - lo) : rem;
            const uint32_t blkOff = baseOff + ((cur >> 6) << 8);
            SetMaskRangeF32(lo, lo + take);
            Vmuls(blkOff, blkOff, val, 1U);
            RestoreFullMask();
            cur += take;
            rem -= take;
        }
        if (rem > 0U) {
            const uint32_t blkOff = baseOff + (cur << 2);
            SetNormMaskF32(rem);
            Vmuls(blkOff, blkOff, val, 1U);
            RestoreFullMask();
        }
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void VaddsRangeNoBar(
        uint32_t baseOff, uint32_t pos, uint32_t len, float val)
    {
        uint32_t cur = pos;
        uint32_t rem = len;
        if ((cur & 63U) != 0U) {
            const uint32_t lo = cur & 63U;
            const uint32_t take = (64U - lo < rem) ? (64U - lo) : rem;
            const uint32_t blkOff = baseOff + ((cur >> 6) << 8);
            SetMaskRangeF32(lo, lo + take);
            Vadds(blkOff, blkOff, val, 1U);
            RestoreFullMask();
            cur += take;
            rem -= take;
        }
        if (rem > 0U) {
            const uint32_t blkOff = baseOff + (cur << 2);
            SetNormMaskF32(rem);
            Vadds(blkOff, blkOff, val, 1U);
            RestoreFullMask();
        }
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void VdupRangeNoBar(
        uint32_t baseOff, uint32_t pos, uint32_t len, float val)
    {
        uint32_t cur = pos;
        uint32_t rem = len;
        if ((cur & 63U) != 0U) {
            const uint32_t lo = cur & 63U;
            const uint32_t take = (64U - lo < rem) ? (64U - lo) : rem;
            const uint32_t blkOff = baseOff + ((cur >> 6) << 8);
            SetMaskRangeF32(lo, lo + take);
            Vdup(blkOff, val, 1U);
            RestoreFullMask();
            cur += take;
            rem -= take;
        }
        if (rem > 0U) {
            const uint32_t blkOff = baseOff + (cur << 2);
            SetNormMaskF32(rem);
            Vdup(blkOff, val, 1U);
            RestoreFullMask();
        }
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void VaddsContigToStrided9(
        uint32_t stridedOff, uint32_t contigF32Off, float val, uint8_t nGroups)
    {
#if GNSQ_NPU
        vadds(UbPtr<float>(stridedOff), UbPtr<float>(contigF32Off), val, nGroups, 1, 1, 9, 8);
#else
        LocalTensor<float> dt = CpuLocal<float>(stridedOff);
        LocalTensor<float> st = CpuLocal<float>(contigF32Off);
        for (uint32_t g = 0U; g < static_cast<uint32_t>(nGroups); ++g) {
            const uint32_t dBase = g * 72U;
            const uint32_t sBase = g * 64U;
            for (uint32_t i = 0U; i < 64U; ++i) {
                dt.SetValue(dBase + i, st.GetValue(sBase + i) + val);
            }
        }
#endif
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void VmulContigToStrided9Square(
        uint32_t stridedOff, uint32_t contigF32Off, uint8_t nGroups)
    {
#if GNSQ_NPU
        vmul(UbPtr<float>(stridedOff), UbPtr<float>(contigF32Off), UbPtr<float>(contigF32Off), nGroups, 1, 1, 1, 9, 8, 8);
#else
        LocalTensor<float> dt = CpuLocal<float>(stridedOff);
        LocalTensor<float> st = CpuLocal<float>(contigF32Off);
        for (uint32_t g = 0U; g < static_cast<uint32_t>(nGroups); ++g) {
            const uint32_t dBase = g * 72U;
            const uint32_t sBase = g * 64U;
            for (uint32_t i = 0U; i < 64U; ++i) {
                const float v = st.GetValue(sBase + i);
                dt.SetValue(dBase + i, v * v);
            }
        }
#endif
    }

    // Batched 0-ULP Exact NumPy M=64 FP32 reducer for B groups (1..64) in ONLY 7 barriers, 0 bank conflicts!
    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void NumpyPairwiseStrided9BatchToRed(
        uint32_t redOff, uint32_t strided9Off, uint32_t scratchOff, uint32_t nGroups)
    {
        const uint32_t nFloats = nGroups << 3;
        const uint32_t lanesOff = scratchOff;
        const uint32_t full = nFloats >> 6;
        const uint32_t rem = nFloats & 63U;
        const uint32_t tailLaneOff = lanesOff + (full << 8);
        const uint32_t tailStrOff = strided9Off + full * 2304U; // 8 groups * 288 B

        if (full > 0U) {
            VaddsLeafStrided(lanesOff, strided9Off, static_cast<uint8_t>(full), 64U, 9U, 72U);
        }
        if (rem > 0U) {
            VaddsLeafStrided(tailLaneOff, tailStrOff, 1U, rem, 9U, 72U);
        }
        BarrierV();
        for (uint32_t s = 1U; s < 8U; ++s) {
            const uint32_t sb = s << 5;
            if (full > 0U) {
                VaddLeafStrided(lanesOff, lanesOff, strided9Off + sb, static_cast<uint8_t>(full), 64U, 9U, 72U);
            }
            if (rem > 0U) {
                VaddLeafStrided(tailLaneOff, tailLaneOff, tailStrOff + sb, 1U, rem, 9U, 72U);
            }
            BarrierV();
        }
        VcgaddCount(redOff, lanesOff, nFloats);
    }

    // Batched 0-ULP Exact NumPy Strided-17 8-lane sums (nLeaves in 1..128) -> writes nLeaves*8 floats to lanesOff!
    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void NumpyPairwiseStrided17LanesOnly(
        uint32_t lanesOff, uint32_t stridedOff, uint32_t nLeaves)
    {
        const uint32_t nFloats = nLeaves << 3;
        const uint32_t full = nFloats >> 6;
        const uint32_t rem = nFloats & 63U;
        const uint32_t tailLaneOff = lanesOff + (full << 8);
        const uint32_t tailStrOff = stridedOff + full * 4352U;

        if (full > 0U) {
            VaddsLeafStrided(lanesOff, stridedOff, static_cast<uint8_t>(full), 64U, 17U, 136U);
        }
        if (rem > 0U) {
            VaddsLeafStrided(tailLaneOff, tailStrOff, 1U, rem, 17U, 136U);
        }
        BarrierV();
        for (uint32_t s = 1U; s < 16U; ++s) {
            const uint32_t sb = s << 5;
            if (full > 0U) {
                VaddLeafStrided(lanesOff, lanesOff, stridedOff + sb, static_cast<uint8_t>(full), 64U, 17U, 136U);
            }
            if (rem > 0U) {
                VaddLeafStrided(tailLaneOff, tailLaneOff, tailStrOff + sb, 1U, rem, 17U, 136U);
            }
            BarrierV();
        }
    }

    // Batched 0-ULP Exact NumPy Strided-17 leaf sums (nLeaves in 1..128) -> writes nLeaves floats to tmpOff!
    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void NumpyPairwiseStrided17LeavesOnly(
        uint32_t tmpOff, uint32_t stridedOff, uint32_t lanesOff, uint32_t nLeaves)
    {
        NumpyPairwiseStrided17LanesOnly(lanesOff, stridedOff, nLeaves);
        VcgaddCount(tmpOff, lanesOff, nLeaves << 3);
    }

    // Interleaved Dual-Pipe 0-ULP Exact NumPy Strided-17 reducer (computes BOTH strA & strB in ONLY 16 barriers!!)
    // nLeaves in {2, 4, 8, 16, 32, 64}. scratchOff needs 5120 B (lanesA 2KB + lanesB 2KB + tmp 1KB).
    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void NumpyPairwiseStrided17DualToRed(
        uint32_t redAOff, uint32_t strAOff, uint32_t redBOff, uint32_t strBOff, uint32_t scratchOff, uint32_t nLeaves)
    {
        const uint32_t nFloats = nLeaves << 3;
        const uint32_t lanesBytes = nFloats << 2;
        const uint32_t lanesA = scratchOff;
        const uint32_t lanesB = scratchOff + lanesBytes;
        const uint32_t tmpOff = scratchOff + (lanesBytes << 1);
        const uint8_t rep = (nFloats >= 64U) ? static_cast<uint8_t>(nFloats >> 6) : 1U;
        const uint32_t maskLanes = (nFloats >= 64U) ? 64U : nFloats;

        VaddsLeafStrided(lanesA, strAOff, rep, maskLanes, 17U, 136U);
        VaddsLeafStrided(lanesB, strBOff, rep, maskLanes, 17U, 136U);
        BarrierV();
        for (uint32_t s = 1U; s < 16U; ++s) {
            const uint32_t sb = s << 5;
            VaddLeafStrided(lanesA, lanesA, strAOff + sb, rep, maskLanes, 17U, 136U);
            VaddLeafStrided(lanesB, lanesB, strBOff + sb, rep, maskLanes, 17U, 136U);
            BarrierV();
        }
        // Contiguous lanesA + lanesB -> ONE combined VcgaddLeaves for BOTH!
        VcgaddLeaves(tmpOff, lanesA, nLeaves << 1);
        BarrierV();
        VcaddLeaves(redAOff, tmpOff, nLeaves);
        VcaddLeaves(redBOff, tmpOff + (nLeaves << 2), nLeaves);
    }

    // ========================================================================
    // 0-ULP Exact NumPy float32 Pairwise Reducers (for FP32 & Key 5 exactness!)
    // ========================================================================
    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void NumpyPairwiseStrided17ToRed(
        uint32_t redOff, uint32_t stridedOff, uint32_t scratchOff, uint32_t nLeaves)
    {
        const uint32_t nFloats = nLeaves << 3;
        const uint32_t lanesOff = scratchOff;
        const uint32_t tmpOff = scratchOff + (nFloats << 2);
        const uint8_t rep = (nFloats >= 64U) ? static_cast<uint8_t>(nFloats >> 6) : 1U;
        const uint32_t maskLanes = (nFloats >= 64U) ? 64U : nFloats;

        VaddsLeafStrided(lanesOff, stridedOff, rep, maskLanes, 17U, 136U);
        BarrierV();
        for (uint32_t s = 1U; s < 16U; ++s) {
            VaddLeafStrided(lanesOff, lanesOff, stridedOff + (s << 5), rep, maskLanes, 17U, 136U);
            BarrierV();
        }
        VcgaddLeaves(tmpOff, lanesOff, nLeaves);
        BarrierV();
        VcaddLeaves(redOff, tmpOff, nLeaves);
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void NumpyPairwiseUniformToRed(
        uint32_t redOff, uint32_t srcOff, uint32_t scratchOff, uint32_t leaf, uint32_t nLeaves)
    {
        const uint32_t lanesOff = scratchOff;
        const uint32_t tmpOff = scratchOff + 2048U;
        const uint32_t steps = leaf >> 3;
        const uint32_t nFloats = nLeaves << 3;
        const uint8_t rep = (nFloats >= 64U) ? static_cast<uint8_t>(nFloats >> 6) : 1U;
        const uint32_t maskLanes = (nFloats >= 64U) ? 64U : nFloats;
        const uint8_t blkStride = static_cast<uint8_t>(steps);
        const uint8_t repStride = static_cast<uint8_t>(steps << 3);

        VaddsLeafStrided(lanesOff, srcOff, rep, maskLanes, blkStride, repStride);
        BarrierV();
        for (uint32_t s = 1U; s < steps; ++s) {
            VaddLeafStrided(lanesOff, lanesOff, srcOff + (s << 5), rep, maskLanes, blkStride, repStride);
            BarrierV();
        }
        VcgaddLeaves(tmpOff, lanesOff, nLeaves);
        BarrierV();
        VcaddLeaves(redOff, tmpOff, nLeaves);
    }

    // Zero-Stack Pack-to-Strided17 Non-Uniform NumPy Pairwise Reducer (max 65 leaves for any count in [1..8192]!)
    // Marked noinline on NPU to prevent 8x code duplication in Key 1 FP32 (keeps ELF < 12 KB inside 32KB L1I!)
    template <bool squareSrc = false>
#if GNSQ_NPU
    __aicore__ GNSQ_NOALIAS __attribute__((noinline)) void NumpyPairwiseNonUniformVecToRed(
#else
    __aicore__ GNSQ_NOALIAS inline void NumpyPairwiseNonUniformVecToRed(
#endif
        uint32_t redOff, uint32_t srcOff, uint32_t strided17Off, uint32_t scratchOff, uint32_t blockCount)
    {
        if (blockCount < 8U) {
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            float s = 0.0f;
            for (uint32_t i = 0U; i < blockCount; ++i) {
                const float v = UbLoadF32Fast(srcOff, i);
                s += squareSrc ? (v * v) : v;
            }
            UbStoreF32(redOff, 0U, s);
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            return;
        }

        // Step 1: Zero strided-17 slots once, then DFS-pack each leaf's 8-aligned body on the fly (ZERO stack arrays!)
        const uint32_t maxL = (blockCount <= 4096U) ? 33U : 65U;
        const uint8_t zeroRep = static_cast<uint8_t>(((maxL * 136U) + 63U) >> 6);
        Vdup(strided17Off, 0.0f, zeroRep);
        BarrierV();

        uint32_t nL = 0U;
        {
            uint32_t pending[8];
            uint32_t leftDoneMask = 0U;
            uint32_t depth = 0U;
            uint32_t cnt = blockCount;
            uint32_t off = 0U;
            while (true) {
                while (cnt > 128U) {
                    const uint32_t left = (cnt >> 1) & ~7U;
                    pending[depth] = cnt - left;
                    leftDoneMask &= ~(1U << depth);
                    ++depth;
                    cnt = left;
                }
                const uint32_t whole = cnt & ~7U;
                const uint32_t dstL = strided17Off + nL * 544U;
                const uint32_t srcL = srcOff + (off << 2);
                if (whole >= 64U) {
                    if constexpr (squareSrc) {
                        Vmul(dstL, srcL, srcL, 1U);
                    } else {
                        Vadds(dstL, srcL, 0.0f, 1U);
                    }
                    const uint32_t rem2 = whole - 64U;
                    if (rem2 == 64U) {
                        if constexpr (squareSrc) {
                            Vmul(dstL + 256U, srcL + 256U, srcL + 256U, 1U);
                        } else {
                            Vadds(dstL + 256U, srcL + 256U, 0.0f, 1U);
                        }
                    } else if (rem2 > 0U) {
                        SetNormMaskF32(rem2);
                        if constexpr (squareSrc) {
                            Vmul(dstL + 256U, srcL + 256U, srcL + 256U, 1U);
                        } else {
                            Vadds(dstL + 256U, srcL + 256U, 0.0f, 1U);
                        }
                        RestoreFullMask();
                    }
                } else if (whole >= 8U) {
                    SetNormMaskF32(whole);
                    if constexpr (squareSrc) {
                        Vmul(dstL, srcL, srcL, 1U);
                    } else {
                        Vadds(dstL, srcL, 0.0f, 1U);
                    }
                    RestoreFullMask();
                }
                ++nL;
                off += cnt;
                while (depth > 0U && ((leftDoneMask & (1U << (depth - 1U))) != 0U)) {
                    --depth;
                }
                if (depth == 0U) {
                    break;
                }
                leftDoneMask |= (1U << (depth - 1U));
                cnt = pending[depth - 1U];
            }
        }
        BarrierV();

        // Step 2: 16-op zero-bank-conflict strided-17 reduction across ALL nL leaves + ONE vcgadd!
        const uint32_t nFloats = nL << 3;
        const uint32_t lanesOff = scratchOff;        // <= 65*32 = 2080 B
        const uint32_t tmpOff = scratchOff + 2304U;  // <= 65*4  = 260 B
        const uint32_t full = nFloats >> 6;
        const uint32_t rem = nFloats & 63U;
        const uint32_t tailLaneOff = lanesOff + (full << 8);
        const uint32_t tailStrOff = strided17Off + full * 4352U;

        if (full > 0U) {
            VaddsLeafStrided(lanesOff, strided17Off, static_cast<uint8_t>(full), 64U, 17U, 136U);
        }
        if (rem > 0U) {
            VaddsLeafStrided(tailLaneOff, tailStrOff, 1U, rem, 17U, 136U);
        }
        BarrierV();
        for (uint32_t s = 1U; s < 16U; ++s) {
            const uint32_t sb = s << 5;
            if (full > 0U) {
                VaddLeafStrided(lanesOff, lanesOff, strided17Off + sb, static_cast<uint8_t>(full), 64U, 17U, 136U);
            }
            if (rem > 0U) {
                VaddLeafStrided(tailLaneOff, tailLaneOff, tailStrOff + sb, 1U, rem, 17U, 136U);
            }
            BarrierV();
        }
        VcgaddCount(tmpOff, lanesOff, nFloats);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        // Step 3: Replay exact depth-8 binary-tree combine over <= 65 leaf sums (+ tiny tail if count % 8 != 0)
        uint32_t pending[8];
        float leftSums[8];
        uint32_t leftDoneMask = 0U;
        uint32_t depth = 0U;
        uint32_t cnt = blockCount;
        uint32_t off = 0U;
        uint32_t idx = 0U;
        float sum = 0.0f;
        while (true) {
            while (cnt > 128U) {
                const uint32_t left = (cnt >> 1) & ~7U;
                pending[depth] = cnt - left;
                leftDoneMask &= ~(1U << depth);
                ++depth;
                cnt = left;
            }
            if (cnt < 8U) {
                sum = 0.0f;
                for (uint32_t i = 0U; i < cnt; ++i) {
                    const float v = UbLoadF32Fast(srcOff, off + i);
                    sum += squareSrc ? (v * v) : v;
                }
            } else {
                sum = UbLoadF32Fast(tmpOff, idx);
                const uint32_t whole = cnt & ~7U;
                for (uint32_t i = whole; i < cnt; ++i) {
                    const float v = UbLoadF32Fast(srcOff, off + i);
                    sum += squareSrc ? (v * v) : v;
                }
            }
            ++idx;
            off += cnt;
            while (depth > 0U && ((leftDoneMask & (1U << (depth - 1U))) != 0U)) {
                --depth;
                sum = leftSums[depth] + sum;
            }
            if (depth == 0U) {
                break;
            }
            leftSums[depth - 1U] = sum;
            leftDoneMask |= (1U << (depth - 1U));
            cnt = pending[depth - 1U];
        }
        UbStoreF32(redOff, 0U, sum);
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
    }

    template <bool squareSrc = false>
    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void NumpyPairwiseBlockToRed(
        uint32_t redOff, uint32_t srcOff, uint32_t strided17Off, uint32_t scratchOff, uint32_t count)
    {
        uint32_t leaf = count;
        uint32_t nLeaves = 1U;
        bool uniform = (count >= 8U && ((count & 7U) == 0U));
        while (uniform && leaf > 128U) {
            if ((leaf & 15U) != 0U) {
                uniform = false;
            } else {
                leaf >>= 1;
                nLeaves <<= 1;
            }
        }
        if (__builtin_expect(uniform, 1)) {
            if constexpr (squareSrc) {
                Vmul(strided17Off, srcOff, srcOff, static_cast<uint8_t>((count + 63U) >> 6));
                BarrierV();
                NumpyPairwiseUniformToRed(redOff, strided17Off, scratchOff, leaf, nLeaves);
            } else {
                NumpyPairwiseUniformToRed(redOff, srcOff, scratchOff, leaf, nLeaves);
            }
            return;
        }
        NumpyPairwiseNonUniformVecToRed<squareSrc>(redOff, srcOff, strided17Off, scratchOff, count);
    }

    // ---- Scalar leaf helper (used ONLY in Key 5 tiny UB < 12KB fallback) ----
    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline float NumpyPairwiseScalarUb(
        uint32_t srcOff, uint32_t count)
    {
        if (count < 8U) {
            float s = 0.0f;
            for (uint32_t i = 0U; i < count; ++i) {
                s += UbLoadF32Fast(srcOff, i);
            }
            return s;
        }
        const uint32_t whole = count & ~7U;
        float r0 = UbLoadF32Fast(srcOff, 0U);
        float r1 = UbLoadF32Fast(srcOff, 1U);
        float r2 = UbLoadF32Fast(srcOff, 2U);
        float r3 = UbLoadF32Fast(srcOff, 3U);
        float r4 = UbLoadF32Fast(srcOff, 4U);
        float r5 = UbLoadF32Fast(srcOff, 5U);
        float r6 = UbLoadF32Fast(srcOff, 6U);
        float r7 = UbLoadF32Fast(srcOff, 7U);
        for (uint32_t i = 8U; i < whole; i += 8U) {
            r0 += UbLoadF32Fast(srcOff, i + 0U);
            r1 += UbLoadF32Fast(srcOff, i + 1U);
            r2 += UbLoadF32Fast(srcOff, i + 2U);
            r3 += UbLoadF32Fast(srcOff, i + 3U);
            r4 += UbLoadF32Fast(srcOff, i + 4U);
            r5 += UbLoadF32Fast(srcOff, i + 5U);
            r6 += UbLoadF32Fast(srcOff, i + 6U);
            r7 += UbLoadF32Fast(srcOff, i + 7U);
        }
        float sum = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7));
        for (uint32_t i = whole; i < count; ++i) {
            sum += UbLoadF32Fast(srcOff, i);
        }
        return sum;
    }

    // ---- Exact 0-ULP Integer-Corrected ReciprocalSqrt (matches 1.0f / sqrtf(var + eps) to 0 ULP!) ----
    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) static inline float ExactRstdFromSqrtGuess(float x, float sqrtGuess)
    {
        union FloatBits { float value; uint32_t bits; } input, rootValue;
        input.value = x;
        rootValue.value = sqrtGuess;
        if (__builtin_expect(!(x > 0.0f) || (input.bits & 0x7f800000U) == 0x7f800000U, 0)) {
            return 1.0f / rootValue.value;
        }
        int32_t exponent = static_cast<int32_t>((input.bits >> 23) & 255U) - 127;
        uint32_t mantissa = input.bits & 0x7fffffU;
        if (__builtin_expect(exponent == -127, 0)) {
            exponent = -126;
            while (mantissa < 0x800000U) {
                mantissa <<= 1;
                --exponent;
            }
        } else {
            mantissa |= 0x800000U;
        }
        const int32_t rootExponent = exponent >= 0 ? (exponent / 2) : ((exponent - 1) / 2);
        const uint64_t radicand = static_cast<uint64_t>(mantissa) << (23 + exponent - 2 * rootExponent);
        uint64_t root = static_cast<uint64_t>((rootValue.bits & 0x7fffffU) | 0x800000U);
        const int32_t guessedExponent = static_cast<int32_t>((rootValue.bits >> 23) & 255U) - 127;
        if (__builtin_expect((rootValue.bits & 0x7fffffffU) == 0U, 0)) {
            uint64_t remainder = radicand;
            root = 0ULL;
            for (uint64_t bit = static_cast<uint64_t>(1) << 46; bit != 0ULL; bit >>= 2) {
                if (remainder >= root + bit) {
                    remainder -= root + bit;
                    root = (root >> 1) + bit;
                } else {
                    root >>= 1;
                }
            }
        } else {
            if (guessedExponent > rootExponent) {
                root <<= (guessedExponent - rootExponent);
            }
            if (guessedExponent < rootExponent) {
                root >>= (rootExponent - guessedExponent);
            }
        }
        while (root * root > radicand) {
            --root;
        }
        while ((root + 1ULL) * (root + 1ULL) <= radicand) {
            ++root;
        }
        if (radicand - root * root > root) {
            ++root;
        }
        int32_t roundedRootExponent = rootExponent;
        if (root == 0x1000000ULL) {
            root >>= 1;
            ++roundedRootExponent;
        }
        const uint64_t numerator = static_cast<uint64_t>(1) << 47;
        uint64_t reciprocal = numerator / root;
        const uint64_t remainder = numerator - reciprocal * root;
        if (remainder * 2ULL > root || (remainder * 2ULL == root && (reciprocal & 1ULL) != 0ULL)) {
            ++reciprocal;
        }
        int32_t reciprocalExponent = -roundedRootExponent - 1;
        if (reciprocal == 0x1000000ULL) {
            reciprocal >>= 1;
            ++reciprocalExponent;
        }
        rootValue.bits = (static_cast<uint32_t>(reciprocalExponent + 127) << 23) |
            (static_cast<uint32_t>(reciprocal) & 0x7fffffU);
        return rootValue.value;
    }

    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline float ComputeExactRstd(
        uint32_t redOff, float varVal, float eps)
    {
        const float x = varVal + eps;
        UbStoreF32(redOff, 0U, x);
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        Vsqrt1(redOff, redOff);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        return ExactRstdFromSqrtGuess(x, UbLoadF32(redOff, 0U));
    }

    // Batched 0-ULP Exact ReciprocalSqrt for B groups (1..64) using ONLY ONE S_V -> Vsqrt -> V_S round-trip!
    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void ComputeExactRstdBatch(
        uint32_t redOff, const float* vars, float* rstds, uint32_t count, float eps)
    {
        for (uint32_t k = 0U; k < count; ++k) {
            UbStoreF32(redOff, k, vars[k] + eps);
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        VsqrtBatch(redOff, redOff, count);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (uint32_t k = 0U; k < count; ++k) {
            rstds[k] = ExactRstdFromSqrtGuess(vars[k] + eps, UbLoadF32Fast(redOff, k));
        }
    }

    // ---- 3-Op Hardware-Exact Quant Tail (FP32 -> INT16 RNE sat -> FP16 -> INT8 sat: 296 cyc vs 666 cyc!) ----
    // 100% bit-exact to np.clip(np.rint(x), -128, 127).astype(np.int8) for ALL float32 in [-inf, +inf]!
    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void QuantF32ToS8(
        uint32_t outS8Off, uint32_t xOff, uint32_t h16TmpOff, uint32_t count)
    {
        const uint8_t rep = static_cast<uint8_t>((count + 63U) >> 6);
        const uint8_t rep128 = static_cast<uint8_t>((count + 127U) >> 7);
#if GNSQ_NPU
        vconv_f322s16r(UbPtr<int16_t>(h16TmpOff), UbPtr<float>(xOff), rep, 1, 1, 4, 8);
        BarrierV();
        vconv_s162f16r(UbPtr<half>(xOff), UbPtr<int16_t>(h16TmpOff), rep128, 1, 1, 8, 8);
        BarrierV();
        vconv_f162s8z(UbPtr<int8_t>(outS8Off), UbPtr<half>(xOff), rep128, 1, 1, 4, 8);
#else
        Cast<int16_t, float, false>(CpuLocal<int16_t>(h16TmpOff), CpuLocal<float>(xOff), RoundMode::CAST_RINT,
            MASK_PLACEHOLDER, rep, UnaryRepeatParams(1, 1, 4, 8));
        BarrierV();
        SetMaskNorm();
        SetVectorMask<half, MaskMode::NORMAL>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
        Cast<half, int16_t, false>(CpuLocal<half>(xOff), CpuLocal<int16_t>(h16TmpOff), RoundMode::CAST_RINT,
            MASK_PLACEHOLDER, rep128, UnaryRepeatParams(1, 1, 8, 8));
        BarrierV();
        Cast<int8_t, half, false>(CpuLocal<int8_t>(outS8Off), CpuLocal<half>(xOff), RoundMode::CAST_TRUNC,
            MASK_PLACEHOLDER, rep128, UnaryRepeatParams(1, 1, 4, 8));
        SetVectorMask<float, MaskMode::NORMAL>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
#endif
    }

    // ---- Split Async Param DMA (overlaps 100% of gamma/beta/scale GM latency with Pass 1!) ----
    template <typename T, bool needScalarSync = true>
    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void IssueLoadParamsDma(
        uint32_t gF32Off, uint32_t bF32Off, uint32_t scF32Off, uint32_t rawTmpOff,
        const __gm__ T* gammaGm, const __gm__ T* betaGm, const __gm__ float* scaleGm,
        uint32_t cStart, uint32_t cCount, bool perChScale, bool negForSilu)
    {
        if constexpr (sizeof(T) == 2) {
            const uint32_t halfStride = AlignUpU32(cCount * 2U, 256U);
            Load1D<half>(rawTmpOff, gammaGm, cStart, cCount);
            Load1D<half>(rawTmpOff + halfStride, betaGm, cStart, cCount);
            Load1D<float>(scF32Off, scaleGm, perChScale ? cStart : 0U, perChScale ? cCount : 1U);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        } else {
            Load1D<float>(gF32Off, gammaGm, cStart, cCount);
            Load1D<float>(bF32Off, betaGm, cStart, cCount);
            Load1D<float>(scF32Off, scaleGm, perChScale ? cStart : 0U, perChScale ? cCount : 1U);
            if (negForSilu || !needScalarSync) {
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            } else {
                SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            }
        }
    }

    template <typename T, bool needScalarSync = true>
    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void FinishLoadParams(
        uint32_t gF32Off, uint32_t bF32Off, uint32_t scF32Off, uint32_t rawTmpOff,
        uint32_t cCount, bool perChScale, bool negForSilu)
    {
        const uint8_t rep = static_cast<uint8_t>((cCount + 63U) >> 6);
        const uint8_t repSc = perChScale ? rep : 1U;
        if constexpr (sizeof(T) == 2) {
            const uint32_t halfStride = AlignUpU32(cCount * 2U, 256U);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            VconvF16ToF32(gF32Off, rawTmpOff, rep);
            VconvF16ToF32(bF32Off, rawTmpOff + halfStride, rep);
            BarrierV();
            if (negForSilu) {
                Vmuls(gF32Off, gF32Off, -1.0f, rep);
                Vmuls(bF32Off, bF32Off, -1.0f, rep);
                Vmuls(scF32Off, scF32Off, -1.0f, repSc);
                BarrierV();
            }
            if constexpr (needScalarSync) {
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
            }
        } else {
            if (negForSilu) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Vmuls(gF32Off, gF32Off, -1.0f, rep);
                Vmuls(bF32Off, bF32Off, -1.0f, rep);
                Vmuls(scF32Off, scF32Off, -1.0f, repSc);
                BarrierV();
                if constexpr (needScalarSync) {
                    SetFlag<HardEvent::V_S>(EVENT_ID0);
                    WaitFlag<HardEvent::V_S>(EVENT_ID0);
                }
            } else {
                if constexpr (needScalarSync) {
                    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
                } else {
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                }
            }
        }
    }

    // ---- Load gamma, beta, scale slice [cStart, cStart + cCount) into FP32 UB buffers ----
    template <typename T>
    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void LoadParamsSlice(
        uint32_t gF32Off, uint32_t bF32Off, uint32_t scF32Off, uint32_t rawTmpOff,
        const __gm__ T* gammaGm, const __gm__ T* betaGm, const __gm__ float* scaleGm,
        uint32_t cStart, uint32_t cCount, bool perChScale, bool negForSilu)
    {
        IssueLoadParamsDma<T, true>(gF32Off, bF32Off, scF32Off, rawTmpOff, gammaGm, betaGm, scaleGm,
            cStart, cCount, perChScale, negForSilu);
        FinishLoadParams<T, true>(gF32Off, bF32Off, scF32Off, rawTmpOff, cCount, perChScale, negForSilu);
    }

    // ---- 100% Bit-Exact gen_data.py Math Order + Bit-Exact negSilu + Universal Vbrcb + k-Colored !sAligned8! ----
    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void ApplyExactNormSiluQuantChunk(
        uint32_t xOff, uint32_t auxOff, uint32_t outS8Off,
        uint32_t gF32Off, uint32_t bF32Off, uint32_t scF32Off, uint32_t paramBaseC,
        uint32_t chunkLen, uint32_t& curC, uint64_t& curOffInC, uint64_t S, uint32_t Cpg,
        float rstd, float scalarSc, bool silu, bool perChScale, bool sEq1,
        uint32_t rstdBlkOff = 0U, uint32_t auxCapFloats = 4096U, uint32_t pStartIdx = 0U)
    {
        const uint8_t rep = static_cast<uint8_t>((chunkLen + 63U) >> 6);

        if (rstdBlkOff != 0U) {
            VmulBlk0(xOff, xOff, rstdBlkOff, rep);
        } else {
            Vmuls(xOff, xOff, rstd, rep);
        }
        BarrierV();

        if (sEq1) {
            const uint32_t pByteOff = ((curC - paramBaseC) + pStartIdx) * 4U;
            Vmul(xOff, xOff, gF32Off + pByteOff, rep);
            BarrierV();
            Vadd(xOff, xOff, bF32Off + pByteOff, rep);
            BarrierV();
            if (silu) {
                Vexp(auxOff, xOff, rep);
                BarrierV();
                Vadds(auxOff, auxOff, 1.0f, rep);
                BarrierV();
                Vdiv(xOff, xOff, auxOff, rep);
                BarrierV();
            }
            if (!perChScale) {
                VbrcbF32(auxOff, scF32Off, 1U, 8U, 1U);
                BarrierV();
                VdivBlk0(xOff, xOff, auxOff, rep);
            } else {
                Vdiv(xOff, xOff, scF32Off + pByteOff, rep);
            }
            BarrierV();
            QuantF32ToS8(outS8Off, xOff, auxOff, chunkLen);
            curC += chunkLen;
            curOffInC = 0ULL;
            return;
        }

        const uint32_t startC = curC;
        const uint64_t startOff = curOffInC;
        const bool sAligned8 = ((S & 7ULL) == 0ULL);

        // Universal Zero-V_S Vbrcb hardware broadcast path: S in {8,16,...,128}, ANY nCh >= 1, 32B-aligned param!
        if (sAligned8 && S >= 8ULL && S <= 128ULL && startOff == 0ULL &&
            (static_cast<uint64_t>(Cpg - startC) * S >= static_cast<uint64_t>(chunkLen))) {
            const uint32_t s32 = static_cast<uint32_t>(S);
            if ((chunkLen % s32) == 0U) {
                const uint32_t nCh = chunkLen / s32;
                const uint32_t pIdx = (startC - paramBaseC) + pStartIdx;
                const uint32_t nChPad8 = (nCh + 7U) & ~7U;
                if (nCh >= 1U && ((pIdx & 7U) == 0U) && (nChPad8 * s32 <= auxCapFloats)) {
                    const uint32_t k = s32 >> 3;
                    const uint8_t repB = static_cast<uint8_t>(nChPad8 >> 3);
                    const uint16_t bStr = static_cast<uint16_t>(k);
                    const uint16_t rStr = static_cast<uint16_t>(k << 3);
                    const uint32_t pByteOff = pIdx << 2;
                    for (uint32_t sub = 0U; sub < k; ++sub) {
                        VbrcbF32(auxOff + (sub << 5), gF32Off + pByteOff, bStr, rStr, repB);
                    }
                    BarrierV();
                    Vmul(xOff, xOff, auxOff, rep);
                    BarrierV();
                    for (uint32_t sub = 0U; sub < k; ++sub) {
                        VbrcbF32(auxOff + (sub << 5), bF32Off + pByteOff, bStr, rStr, repB);
                    }
                    BarrierV();
                    Vadd(xOff, xOff, auxOff, rep);
                    BarrierV();
                    curC = startC + nCh;
                    curOffInC = 0ULL;
                    if (silu) {
                        Vexp(auxOff, xOff, rep);
                        BarrierV();
                        Vadds(auxOff, auxOff, 1.0f, rep);
                        BarrierV();
                        Vdiv(xOff, xOff, auxOff, rep);
                        BarrierV();
                    }
                    if (!perChScale) {
                        VbrcbF32(auxOff, scF32Off, 1U, 8U, 1U);
                        BarrierV();
                        VdivBlk0(xOff, xOff, auxOff, rep);
                    } else {
                        for (uint32_t sub = 0U; sub < k; ++sub) {
                            VbrcbF32(auxOff + (sub << 5), scF32Off + pByteOff, bStr, rStr, repB);
                        }
                        BarrierV();
                        Vdiv(xOff, xOff, auxOff, rep);
                    }
                    BarrierV();
                    QuantF32ToS8(outS8Off, xOff, auxOff, chunkLen);
                    return;
                }
            }
        }

        // Fast single-channel-covers-entire-chunk path (e.g. C08-C15 where S >= chunkLen!): ZERO loops, VdivBlk0!
        if ((S - startOff) >= static_cast<uint64_t>(chunkLen)) {
            const uint32_t pIdx = (startC - paramBaseC) + pStartIdx;
            if ((pIdx & 7U) == 0U && rstdBlkOff != 0U) {
                const uint32_t pByteOff = pIdx << 2;
                VbrcbF32(auxOff, gF32Off + pByteOff, 1U, 8U, 1U);
                BarrierV();
                VmulBlk0(xOff, xOff, auxOff, rep);
                BarrierV();
                VbrcbF32(auxOff, bF32Off + pByteOff, 1U, 8U, 1U);
                BarrierV();
                VaddBlk0(xOff, xOff, auxOff, rep);
                BarrierV();
            } else {
                const float gv = UbLoadF32Fast(gF32Off, pIdx);
                const float bv = UbLoadF32Fast(bF32Off, pIdx);
                Vmuls(xOff, xOff, gv, rep);
                BarrierV();
                Vadds(xOff, xOff, bv, rep);
                BarrierV();
            }
            const uint64_t nextOff = startOff + static_cast<uint64_t>(chunkLen);
            if (nextOff == S) {
                curC = startC + 1U;
                curOffInC = 0ULL;
            } else {
                curC = startC;
                curOffInC = nextOff;
            }
            if (silu) {
                Vexp(auxOff, xOff, rep);
                BarrierV();
                Vadds(auxOff, auxOff, 1.0f, rep);
                BarrierV();
                Vdiv(xOff, xOff, auxOff, rep);
                BarrierV();
            }
            if ((pIdx & 7U) == 0U && rstdBlkOff != 0U) {
                VbrcbF32(auxOff, perChScale ? (scF32Off + (pIdx << 2)) : scF32Off, 1U, 8U, 1U);
                BarrierV();
                VdivBlk0(xOff, xOff, auxOff, rep);
            } else {
                const float sv = perChScale ? UbLoadF32Fast(scF32Off, pIdx) : scalarSc;
                Vdup(auxOff, sv, 1U);
                BarrierV();
                VdivBlk0(xOff, xOff, auxOff, rep);
            }
            BarrierV();
            QuantF32ToS8(outS8Off, xOff, auxOff, chunkLen);
            return;
        }

        // Fast small-S (< 64, 8-aligned, aligned startOff == 0 && S divides chunkLen) hoisted-mask path!
        if (sAligned8 && S < 64ULL && startOff == 0ULL && (static_cast<uint64_t>(Cpg - startC) * S >= chunkLen) &&
            ((chunkLen % static_cast<uint32_t>(S)) == 0U)) {
            const uint32_t s32 = static_cast<uint32_t>(S);
            const uint32_t nCh = chunkLen / s32;
            const uint32_t pBase = (startC - paramBaseC) + pStartIdx;
            SetNormMaskF32(s32);
            for (uint32_t k = 0U; k < nCh; ++k) {
                const float gv = UbLoadF32Fast(gF32Off, pBase + k);
                Vmuls(xOff + k * s32 * 4U, xOff + k * s32 * 4U, gv, 1U);
            }
            BarrierV();
            for (uint32_t k = 0U; k < nCh; ++k) {
                const float bv = UbLoadF32Fast(bF32Off, pBase + k);
                Vadds(xOff + k * s32 * 4U, xOff + k * s32 * 4U, bv, 1U);
            }
            RestoreFullMask();
            BarrierV();
            curC = startC + nCh;
            curOffInC = 0ULL;

            if (silu) {
                Vexp(auxOff, xOff, rep);
                BarrierV();
                Vadds(auxOff, auxOff, 1.0f, rep);
                BarrierV();
                Vdiv(xOff, xOff, auxOff, rep);
                BarrierV();
            }
            if (!perChScale) {
                Vdup(auxOff, scalarSc, 1U);
                BarrierV();
                VdivBlk0(xOff, xOff, auxOff, rep);
            } else {
                SetNormMaskF32(s32);
                for (uint32_t k = 0U; k < nCh; ++k) {
                    const float sv = UbLoadF32Fast(scF32Off, pBase + k);
                    Vdup(auxOff + k * s32 * 4U, sv, 1U);
                }
                RestoreFullMask();
                BarrierV();
                Vdiv(xOff, xOff, auxOff, rep);
            }
            BarrierV();
            QuantF32ToS8(outS8Off, xOff, auxOff, chunkLen);
            return;
        }

        // Fast 64-aligned S (S = 64, 128, 256, 512, 1024, 2048, ...) with aligned startOff == 0!
        // ZERO VmulsLen branches, ZERO 64-bit arithmetic, ZERO volatile!
        if (((S & 63ULL) == 0ULL) && S >= 64ULL && startOff == 0ULL &&
            (static_cast<uint64_t>(Cpg - startC) * S >= static_cast<uint64_t>(chunkLen)) &&
            ((chunkLen % static_cast<uint32_t>(S)) == 0U)) {
            const uint32_t s32 = static_cast<uint32_t>(S);
            const uint32_t nCh = chunkLen / s32;
            const uint8_t sRep = static_cast<uint8_t>(s32 >> 6);
            const uint32_t sBytes = s32 << 2;
            const uint32_t pBase = (startC - paramBaseC) + pStartIdx;
            for (uint32_t k = 0U; k < nCh; ++k) {
                const float gv = UbLoadF32Fast(gF32Off, pBase + k);
                const uint32_t off = xOff + k * sBytes;
                Vmuls(off, off, gv, sRep);
            }
            BarrierV();
            for (uint32_t k = 0U; k < nCh; ++k) {
                const float bv = UbLoadF32Fast(bF32Off, pBase + k);
                const uint32_t off = xOff + k * sBytes;
                Vadds(off, off, bv, sRep);
            }
            BarrierV();
            curC = startC + nCh;
            curOffInC = 0ULL;
            if (silu) {
                Vexp(auxOff, xOff, rep);
                BarrierV();
                Vadds(auxOff, auxOff, 1.0f, rep);
                BarrierV();
                Vdiv(xOff, xOff, auxOff, rep);
                BarrierV();
            }
            if (!perChScale) {
                Vdup(auxOff, scalarSc, 1U);
                BarrierV();
                VdivBlk0(xOff, xOff, auxOff, rep);
            } else {
                for (uint32_t k = 0U; k < nCh; ++k) {
                    const float sv = UbLoadF32Fast(scF32Off, pBase + k);
                    Vdup(auxOff + k * sBytes, sv, sRep);
                }
                BarrierV();
                Vdiv(xOff, xOff, auxOff, rep);
            }
            BarrierV();
            QuantF32ToS8(outS8Off, xOff, auxOff, chunkLen);
            return;
        }

        if (sAligned8) {
            // Fast 32B-aligned per-channel path (ZERO intra-loop barriers, ZERO volatile!)
            {
                uint32_t pos = 0U;
                uint32_t c = startC;
                uint64_t remInC = S - startOff;
                while (pos < chunkLen && c < Cpg) {
                    const uint32_t take = (remInC < static_cast<uint64_t>(chunkLen - pos))
                        ? static_cast<uint32_t>(remInC) : (chunkLen - pos);
                    const float gv = UbLoadF32Fast(gF32Off, (c - paramBaseC) + pStartIdx);
                    VmulsLen(xOff + pos * 4U, xOff + pos * 4U, gv, take);
                    pos += take;
                    if (static_cast<uint64_t>(take) == remInC) {
                        ++c;
                        remInC = S;
                    } else {
                        remInC -= take;
                    }
                }
                curC = c;
                curOffInC = (remInC == S) ? 0ULL : (S - remInC);
            }
            BarrierV();
            {
                uint32_t pos = 0U;
                uint32_t c = startC;
                uint64_t remInC = S - startOff;
                while (pos < chunkLen && c < Cpg) {
                    const uint32_t take = (remInC < static_cast<uint64_t>(chunkLen - pos))
                        ? static_cast<uint32_t>(remInC) : (chunkLen - pos);
                    const float bv = UbLoadF32Fast(bF32Off, (c - paramBaseC) + pStartIdx);
                    VaddsLen(xOff + pos * 4U, xOff + pos * 4U, bv, take);
                    pos += take;
                    ++c;
                    remInC = S;
                }
            }
        } else if (S < 64ULL && startOff == 0ULL &&
                   (static_cast<uint64_t>(Cpg - startC) * S >= static_cast<uint64_t>(chunkLen)) &&
                   ((chunkLen % static_cast<uint32_t>(S)) == 0U)) {
            // k-colored disjoint-block universal !sAligned8 S < 64 path (e.g. S=49, S=9, S=4 -> 5x-20x fewer barriers!)
            const uint32_t s32 = static_cast<uint32_t>(S);
            const uint32_t nCh = chunkLen / s32;
            const uint32_t pBase = (startC - paramBaseC) + pStartIdx;
            const uint32_t stride = ((64U + s32 - 1U) / s32) + 1U;
            const uint32_t phases = (stride < nCh) ? stride : nCh;
            for (uint32_t ph = 0U; ph < phases; ++ph) {
                for (uint32_t k = ph; k < nCh; k += stride) {
                    VmulsRangeNoBar(xOff, k * s32, s32, UbLoadF32Fast(gF32Off, pBase + k));
                }
                BarrierV();
            }
            for (uint32_t ph = 0U; ph < phases; ++ph) {
                for (uint32_t k = ph; k < nCh; k += stride) {
                    VaddsRangeNoBar(xOff, k * s32, s32, UbLoadF32Fast(bF32Off, pBase + k));
                }
                BarrierV();
            }
            curC = startC + nCh;
            curOffInC = 0ULL;

            if (silu) {
                Vexp(auxOff, xOff, rep);
                BarrierV();
                Vadds(auxOff, auxOff, 1.0f, rep);
                BarrierV();
                Vdiv(xOff, xOff, auxOff, rep);
                BarrierV();
            }
            if (!perChScale) {
                Vdup(auxOff, scalarSc, 1U);
                BarrierV();
                VdivBlk0(xOff, xOff, auxOff, rep);
            } else {
                for (uint32_t ph = 0U; ph < phases; ++ph) {
                    for (uint32_t k = ph; k < nCh; k += stride) {
                        VdupRangeNoBar(auxOff, k * s32, s32, UbLoadF32Fast(scF32Off, pBase + k));
                    }
                    BarrierV();
                }
                Vdiv(xOff, xOff, auxOff, rep);
            }
            BarrierV();
            QuantF32ToS8(outS8Off, xOff, auxOff, chunkLen);
            return;
        } else {
            // Universal arbitrary-S path (handles S = 196, 49, 100, 13, 3, ... directly in Key 0/1/2/3!)
            {
                uint32_t pos = 0U;
                uint32_t c = startC;
                uint64_t remInC = S - startOff;
                while (pos < chunkLen && c < Cpg) {
                    const uint32_t take = (remInC < static_cast<uint64_t>(chunkLen - pos))
                        ? static_cast<uint32_t>(remInC) : (chunkLen - pos);
                    const float gv = UbLoadF32Fast(gF32Off, (c - paramBaseC) + pStartIdx);
                    VmulsRange(xOff, pos, take, gv);
                    pos += take;
                    if (static_cast<uint64_t>(take) == remInC) {
                        ++c;
                        remInC = S;
                    } else {
                        remInC -= take;
                    }
                }
                curC = c;
                curOffInC = (remInC == S) ? 0ULL : (S - remInC);
            }
            BarrierV();
            {
                uint32_t pos = 0U;
                uint32_t c = startC;
                uint64_t remInC = S - startOff;
                while (pos < chunkLen && c < Cpg) {
                    const uint32_t take = (remInC < static_cast<uint64_t>(chunkLen - pos))
                        ? static_cast<uint32_t>(remInC) : (chunkLen - pos);
                    const float bv = UbLoadF32Fast(bF32Off, (c - paramBaseC) + pStartIdx);
                    VaddsRange(xOff, pos, take, bv);
                    pos += take;
                    ++c;
                    remInC = S;
                }
            }
        }
        BarrierV();

        if (silu) {
            Vexp(auxOff, xOff, rep);
            BarrierV();
            Vadds(auxOff, auxOff, 1.0f, rep);
            BarrierV();
            Vdiv(xOff, xOff, auxOff, rep);
            BarrierV();
        }

        if (!perChScale) {
            Vdup(auxOff, scalarSc, 1U);
            BarrierV();
            VdivBlk0(xOff, xOff, auxOff, rep);
        } else if (sAligned8) {
            uint32_t pos = 0U;
            uint32_t c = startC;
            uint64_t remInC = S - startOff;
            while (pos < chunkLen && c < Cpg) {
                const uint32_t take = (remInC < static_cast<uint64_t>(chunkLen - pos))
                    ? static_cast<uint32_t>(remInC) : (chunkLen - pos);
                const float sv = UbLoadF32Fast(scF32Off, (c - paramBaseC) + pStartIdx);
                VdupLen(auxOff + pos * 4U, sv, take);
                pos += take;
                ++c;
                remInC = S;
            }
            BarrierV();
            Vdiv(xOff, xOff, auxOff, rep);
        } else {
            uint32_t pos = 0U;
            uint32_t c = startC;
            uint64_t remInC = S - startOff;
            while (pos < chunkLen && c < Cpg) {
                const uint32_t take = (remInC < static_cast<uint64_t>(chunkLen - pos))
                    ? static_cast<uint32_t>(remInC) : (chunkLen - pos);
                const float sv = UbLoadF32Fast(scF32Off, (c - paramBaseC) + pStartIdx);
                VdupRange(auxOff, pos, take, sv);
                pos += take;
                ++c;
                remInC = S;
            }
            BarrierV();
            Vdiv(xOff, xOff, auxOff, rep);
        }
        BarrierV();
        QuantF32ToS8(outS8Off, xOff, auxOff, chunkLen);
    }
};

// ============================================================================
// KEY 0: MicroResidentKernel (M <= 4096, ALL S, Cpg <= 4096)
//   Batch Mode A (noinline): pow2 M in [64..1024] (FP16) / [64..512] (FP32), myG >= 2 -> ZERO V_S, On-Vector Stats + Vbrcb + Overlapped Stats!
//   Batch Mode B (noinline): FP16 M < 64, sAligned8, myG >= 2 -> 2D Pad + ZERO V_S On-Vector Stats + Overlapped Stats!
//   Single-Group Hot Path:   Zero-V_S On-Vector Stats + cacheMySlice + Universal Vbrcb + Overlapped Stats!
// ============================================================================
template <typename T>
class MicroResidentKernel {
public:
    static constexpr uint32_t X_OFF          = 0U;      // 16,384 B (4096 FP32)
    static constexpr uint32_t AUX_OFF        = 16640U;  // 20,480 B (5120 FP32 -> supports Vbrcb padding up to +7*128!)
    static constexpr uint32_t IN0_OFF        = 37376U;  // 16,384 B
    static constexpr uint32_t IN1_OFF        = 53760U;  // 16,384 B
    static constexpr uint32_t OUT0_OFF       = 70144U;  //  4,096 B
    static constexpr uint32_t OUT1_OFF       = 74240U;  //  4,096 B
    static constexpr uint32_t MOUT_OFF       = 78592U;  //  4,096 B
    static constexpr uint32_t ROUT_OFF       = 82688U;  //  4,096 B
    static constexpr uint32_t G_OFF          = 86784U;  // 16,384 B
    static constexpr uint32_t B_OFF          = 103168U; // 16,384 B
    static constexpr uint32_t SC_OFF         = 119552U; // 16,384 B
    static constexpr uint32_t RAW_P_OFF      = 135936U; // 16,640 B
    static constexpr uint32_t P1_STRIDED_OFF = 152576U; // 18,432 B (33*544 OR 64*288 strided-9 OR 32*544 strided-17)
    static constexpr uint32_t PAIR_SCR_OFF   = 171008U; //  5,120 B
    static constexpr uint32_t RED_OFF        = 176128U; //  2,048 B (+0: sum, +512: mean, +768: negMean, +1024: rstd)
    static constexpr uint32_t VEC_CONST_OFF  = 178176U; //  2,048 B (+0: 1.0f blk, +256: mFlt blk, +512: brcb blks[64*32? wait 16*32=512B], +1024: scBlk -> End = 180,224 < 186,368!)
    static constexpr uint32_t ONE_BLK_OFF    = VEC_CONST_OFF + 0U;
    static constexpr uint32_t MFLT_BLK_OFF   = VEC_CONST_OFF + 256U;
    static constexpr uint32_t BRCB_BLK_OFF   = VEC_CONST_OFF + 512U;  // 1024 B (up to 32 broadcast blocks for B<=32!)
    static constexpr uint32_t SC_BLK_OFF     = VEC_CONST_OFF + 1536U; //  256 B
    static constexpr uint32_t RED_MEAN_OFF   = RED_OFF + 512U;
    static constexpr uint32_t RED_NMEAN_OFF  = RED_OFF + 768U;
    static constexpr uint32_t RED_RSTD_OFF   = RED_OFF + 1024U;
    static constexpr uint32_t MAX_STATS_BATCH = (sizeof(T) == 2) ? 2048U : 1024U;

    // Helper: Pure on-vector batch reduction for pow2 M in {64, 128, 256, 512, 1024} -> RED_OFF[0..B-1]
    __aicore__ GNSQ_NOALIAS __attribute__((always_inline)) inline void BatchReducePow2ToRed(
        uint32_t srcOff, uint32_t B, uint32_t M)
    {
        const uint32_t BM = B * M;
        if (M == 64U) {
            eng_.VcaddBatch(RED_OFF, srcOff, static_cast<uint8_t>(B));
        } else if (M == 128U) {
            eng_.VcgaddCount(PAIR_SCR_OFF, srcOff, BM);
            eng_.BarrierV();
            eng_.VcaddStrided(RED_OFF, PAIR_SCR_OFF, static_cast<uint8_t>(B), 2U, 16U);
        } else if (M == 256U) {
            eng_.VcgaddCount(PAIR_SCR_OFF, srcOff, BM);
            eng_.BarrierV();
            eng_.VcaddStrided(RED_OFF, PAIR_SCR_OFF, static_cast<uint8_t>(B), 4U, 32U);
        } else if (M == 512U) {
            eng_.VcgaddCount(PAIR_SCR_OFF, srcOff, BM);
            eng_.BarrierV();
            eng_.VcaddStrided(RED_OFF, PAIR_SCR_OFF, static_cast<uint8_t>(B), 8U, 64U);
        } else {
            // M == 1024
            eng_.VcgaddCount(PAIR_SCR_OFF, srcOff, BM);
            eng_.BarrierV();
            eng_.VcgaddCount(AUX_OFF, PAIR_SCR_OFF, BM >> 3);
            eng_.BarrierV();
            eng_.VcaddStrided(RED_OFF, AUX_OFF, static_cast<uint8_t>(B), 2U, 16U);
        }
    }

    // Multi-Group Zero-V_S Vectorized Batch Mode A: pow2 M in {64, 128, 256, 512, 1024}, myG >= 2!
#if GNSQ_NPU
    __aicore__ GNSQ_NOALIAS __attribute__((noinline)) void RunBatchModeA(
#else
    __aicore__ GNSQ_NOALIAS inline void RunBatchModeA(
#endif
        const __gm__ T* selfGm, const __gm__ T* gammaGm, const __gm__ T* betaGm, const __gm__ float* scaleGm,
        __gm__ int8_t* outGm, GM_ADDR meanAddr, GM_ADDR rstdAddr, TilingPtr t,
        uint64_t gStart, uint64_t myG, uint32_t M, uint32_t S, uint32_t G, uint32_t Cpg, uint32_t C,
        bool silu, bool perCh, bool sEq1, bool sAligned8, bool pow2G)
    {
        const uint32_t maxB = ((4096U / M) < 64U) ? (4096U / M) : 64U;
        const uint32_t repM = M >> 6;
        const uint32_t leavesPerG = M >> 7;
        const uint64_t totalBatches = (myG + static_cast<uint64_t>(maxB) - 1ULL) / static_cast<uint64_t>(maxB);
        const uint32_t g0Mod = ModG(gStart, G, pow2G);
        const bool allContig = (G == 1U) || (static_cast<uint64_t>(g0Mod) + myG <= static_cast<uint64_t>(G));
        const uint32_t paramStartC = (G == 1U) ? 0U : (allContig ? (g0Mod * Cpg) : 0U);
        const uint32_t paramCnt = (G == 1U) ? Cpg : (allContig ? static_cast<uint32_t>(myG) * Cpg : C);

        // Determine if Pass 2 is 100% pure-vector (needs ZERO V_S in FinishLoadParams!)
        const bool pureVecPass2 = (totalBatches == 1ULL) && allContig &&
            (sEq1 || (Cpg == 1U) || (sAligned8 && S >= 8U && S <= 128U));

        const uint32_t b0 = (myG < static_cast<uint64_t>(maxB)) ? static_cast<uint32_t>(myG) : maxB;
        eng_.Load1DAligned<T>(IN0_OFF, selfGm, gStart * static_cast<uint64_t>(M), b0 * M);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        if (pureVecPass2) {
            eng_.IssueLoadParamsDma<T, false>(G_OFF, B_OFF, SC_OFF, RAW_P_OFF, gammaGm, betaGm, scaleGm,
                paramStartC, paramCnt, perCh, silu);
        } else {
            eng_.IssueLoadParamsDma<T, true>(G_OFF, B_OFF, SC_OFF, RAW_P_OFF, gammaGm, betaGm, scaleGm,
                paramStartC, paramCnt, perCh, silu);
        }
        bool paramsPending = true;
        float scalarSc = 1.0f;

        eng_.Vdup(ONE_BLK_OFF, 1.0f, 1U);
        const float invM = Pow2InvF32(M);
        const float eps = t->epsilon;

        uint64_t gi = 0ULL;
        uint32_t curGMod = g0Mod;
        for (uint64_t batchIdx = 0ULL; batchIdx < totalBatches; ++batchIdx) {
            const uint32_t B = ((myG - gi) < static_cast<uint64_t>(maxB)) ? static_cast<uint32_t>(myG - gi) : maxB;
            const uint32_t BM = B * M;
            const uint8_t repBM = static_cast<uint8_t>(BM >> 6);
            const uint32_t slot = static_cast<uint32_t>(batchIdx & 1ULL);
            const uint32_t inOff = (slot == 0U) ? IN0_OFF : IN1_OFF;
            const uint32_t outOff = (slot == 0U) ? OUT0_OFF : OUT1_OFF;
            const uint32_t moutSlot = MOUT_OFF + slot * 256U;
            const uint32_t routSlot = ROUT_OFF + slot * 256U;
            const uint64_t gBase = gStart + gi;
            const uint64_t gOff = gBase * static_cast<uint64_t>(M);

            RawEngine::WaitSlotFlag<HardEvent::MTE2_V>(slot);
            if (batchIdx + 1ULL < totalBatches) {
                const uint32_t nextSlot = slot ^ 1U;
                const uint32_t nextInOff = (nextSlot == 0U) ? IN0_OFF : IN1_OFF;
                if (batchIdx >= 1ULL) {
                    RawEngine::WaitSlotFlag<HardEvent::V_MTE2>(nextSlot);
                }
                const uint64_t nextGi = gi + static_cast<uint64_t>(B);
                const uint32_t nextB = ((myG - nextGi) < static_cast<uint64_t>(maxB))
                    ? static_cast<uint32_t>(myG - nextGi) : maxB;
                eng_.Load1DAligned<T>(nextInOff, selfGm, (gStart + nextGi) * static_cast<uint64_t>(M), nextB * M);
                RawEngine::SetSlotFlag<HardEvent::MTE2_V>(nextSlot);
            }

            if constexpr (sizeof(T) == 2) {
                eng_.VconvF16ToF32(X_OFF, inOff, repBM);
            } else {
                eng_.Vadds(X_OFF, inOff, 0.0f, repBM);
                if (M == 64U) {
                    eng_.VaddsContigToStrided9(P1_STRIDED_OFF, inOff, 0.0f, static_cast<uint8_t>(B));
                } else {
                    eng_.VaddsContigToStrided17(P1_STRIDED_OFF, inOff, 0.0f, static_cast<uint8_t>(B * leavesPerG));
                }
            }
            eng_.BarrierV();
            if (batchIdx + 2ULL < totalBatches) {
                RawEngine::SetSlotFlag<HardEvent::V_MTE2>(slot);
            }

            // Pass 1A: Pure On-Vector Batched SumX -> RED_OFF[0..B-1] (ZERO V_S!!)
            if constexpr (sizeof(T) == 2) {
                BatchReducePow2ToRed(X_OFF, B, M);
            } else {
                if (M == 64U) {
                    eng_.NumpyPairwiseStrided9BatchToRed(RED_OFF, P1_STRIDED_OFF, PAIR_SCR_OFF, B);
                } else if (M == 128U) {
                    eng_.NumpyPairwiseStrided17LeavesOnly(RED_OFF, P1_STRIDED_OFF, PAIR_SCR_OFF, B);
                } else {
                    // M == 256 (16 lanes/g), M == 512 (32 lanes/g): strict binary-tree vcadd == 0-ULP NumPy!
                    eng_.NumpyPairwiseStrided17LanesOnly(PAIR_SCR_OFF, P1_STRIDED_OFF, B * leavesPerG);
                    eng_.BarrierV();
                    const uint32_t gLanes = leavesPerG << 3;
                    eng_.VcaddStrided(RED_OFF, PAIR_SCR_OFF, static_cast<uint8_t>(B),
                        static_cast<uint16_t>(gLanes >> 3), gLanes);
                }
            }
            eng_.BarrierV();

            // Pure On-Vector mean = sumX * invM & -mean -> broadcast to X_OFF (ZERO V_S!!)
            if (B < 64U) {
                eng_.SetNormMaskF32(B);
            }
            eng_.Vmuls(RED_MEAN_OFF, RED_OFF, invM, 1U);
            eng_.BarrierV();
            eng_.Vmuls(RED_NMEAN_OFF, RED_MEAN_OFF, -1.0f, 1U);
            if (B < 64U) {
                eng_.RestoreFullMask();
            }
            eng_.BarrierV();

            const uint8_t repB8 = static_cast<uint8_t>((B + 7U) >> 3);
            if (M == 64U && B >= 4U) {
                for (uint32_t sub = 0U; sub < 8U; ++sub) {
                    eng_.VbrcbF32(AUX_OFF + (sub << 5), RED_NMEAN_OFF, 8U, 64U, repB8);
                }
                eng_.BarrierV();
                eng_.Vadd(X_OFF, X_OFF, AUX_OFF, repBM);
            } else {
                eng_.VbrcbF32(BRCB_BLK_OFF, RED_NMEAN_OFF, 1U, 8U, repB8);
                eng_.BarrierV();
                for (uint32_t k = 0U; k < B; ++k) {
                    const uint32_t gXOff = X_OFF + k * M * 4U;
                    eng_.VaddBlk0(gXOff, gXOff, BRCB_BLK_OFF + (k << 5), static_cast<uint8_t>(repM));
                }
            }
            eng_.BarrierV();

            // Pass 1B: Pure On-Vector SumSq + Var + Vsqrt + Vdiv(1, sqrt) -> RED_RSTD_OFF[0..B-1] (ZERO V_S, ZERO ExactRstd!!)
            eng_.Vmul(AUX_OFF, X_OFF, X_OFF, repBM);
            eng_.BarrierV();
            BatchReducePow2ToRed(AUX_OFF, B, M);
            eng_.BarrierV();
            eng_.ComputeOnVecRstdBatch(RED_RSTD_OFF, RED_OFF, ONE_BLK_OFF, MFLT_BLK_OFF, B, true, invM, eps);
            eng_.BarrierV();

            // Wait for slot MTE3 before overwriting moutSlot/routSlot/outOff, then OVERLAP Store1DStats BEFORE Pass 2!!
            if (batchIdx >= 2ULL) {
                RawEngine::WaitSlotFlag<HardEvent::MTE3_V>(slot);
            }
            if constexpr (sizeof(T) == 2) {
                if (B < 64U) {
                    eng_.SetNormMaskF32(B);
                }
                eng_.VconvF32ToF16(moutSlot, RED_MEAN_OFF, 1U);
                eng_.VconvF32ToF16(routSlot, RED_RSTD_OFF, 1U);
                if (B < 64U) {
                    eng_.RestoreFullMask();
                }
            } else {
                if (B < 64U) {
                    eng_.SetNormMaskF32(B);
                }
                eng_.Vadds(moutSlot, RED_MEAN_OFF, 0.0f, 1U);
                eng_.Vadds(routSlot, RED_RSTD_OFF, 0.0f, 1U);
                if (B < 64U) {
                    eng_.RestoreFullMask();
                }
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
            eng_.Store1DStats<T>(reinterpret_cast<__gm__ T*>(meanAddr), gBase, moutSlot, B);
            eng_.Store1DStats<T>(reinterpret_cast<__gm__ T*>(rstdAddr), gBase, routSlot, B);

            // Finish async param load (0 V_S on pureVecPass2!)
            if (paramsPending) {
                if (pureVecPass2) {
                    eng_.FinishLoadParams<T, false>(G_OFF, B_OFF, SC_OFF, RAW_P_OFF, paramCnt, perCh, silu);
                    if (!perCh) {
                        eng_.VbrcbF32(SC_BLK_OFF, SC_OFF, 1U, 8U, 1U);
                    }
                } else {
                    eng_.FinishLoadParams<T, true>(G_OFF, B_OFF, SC_OFF, RAW_P_OFF, paramCnt, perCh, silu);
                    scalarSc = eng_.UbLoadF32Fast(SC_OFF, 0U);
                    if (!perCh) {
                        eng_.Vdup(SC_BLK_OFF, scalarSc, 1U);
                    }
                }
                paramsPending = false;
            }

            // Broadcast rstd[0..B-1] on PIPE_V -> normalize X_OFF!
            if (M == 64U && B >= 4U) {
                for (uint32_t sub = 0U; sub < 8U; ++sub) {
                    eng_.VbrcbF32(AUX_OFF + (sub << 5), RED_RSTD_OFF, 8U, 64U, repB8);
                }
                eng_.BarrierV();
                eng_.Vmul(X_OFF, X_OFF, AUX_OFF, repBM);
            } else {
                eng_.VbrcbF32(BRCB_BLK_OFF, RED_RSTD_OFF, 1U, 8U, repB8);
                eng_.BarrierV();
                for (uint32_t k = 0U; k < B; ++k) {
                    const uint32_t gXOff = X_OFF + k * M * 4U;
                    eng_.VmulBlk0(gXOff, gXOff, BRCB_BLK_OFF + (k << 5), static_cast<uint8_t>(repM));
                }
            }
            eng_.BarrierV();

            // Contiguous-batch fast path (ZERO per-group scalar loops for sEq1, Cpg==1, or Vbrcb S<=128!)
            const bool batchContig = (curGMod + B <= G);
            const uint32_t pIdx0 = batchContig ? (curGMod * Cpg - paramStartC) : 0U;
            const uint32_t totCh = B * Cpg;
            const uint32_t totChPad8 = (totCh + 7U) & ~7U;

            if (G == 1U && Cpg == 1U) {
                eng_.VbrcbF32(AUX_OFF, G_OFF, 1U, 8U, 1U);
                eng_.BarrierV();
                eng_.VmulBlk0(X_OFF, X_OFF, AUX_OFF, repBM);
                eng_.BarrierV();
                eng_.VbrcbF32(AUX_OFF, B_OFF, 1U, 8U, 1U);
                eng_.BarrierV();
                eng_.VaddBlk0(X_OFF, X_OFF, AUX_OFF, repBM);
                eng_.BarrierV();
                if (silu) {
                    eng_.Vexp(AUX_OFF, X_OFF, repBM);
                    eng_.BarrierV();
                    eng_.Vadds(AUX_OFF, AUX_OFF, 1.0f, repBM);
                    eng_.BarrierV();
                    eng_.Vdiv(X_OFF, X_OFF, AUX_OFF, repBM);
                    eng_.BarrierV();
                }
                if (!perCh) {
                    eng_.VdivBlk0(X_OFF, X_OFF, SC_BLK_OFF, repBM);
                } else {
                    eng_.VbrcbF32(AUX_OFF, SC_OFF, 1U, 8U, 1U);
                    eng_.BarrierV();
                    eng_.VdivBlk0(X_OFF, X_OFF, AUX_OFF, repBM);
                }
            } else if (batchContig && sEq1 && ((pIdx0 & 7U) == 0U)) {
                const uint32_t pByte = pIdx0 << 2;
                eng_.Vmul(X_OFF, X_OFF, G_OFF + pByte, repBM);
                eng_.BarrierV();
                eng_.Vadd(X_OFF, X_OFF, B_OFF + pByte, repBM);
                eng_.BarrierV();
                if (silu) {
                    eng_.Vexp(AUX_OFF, X_OFF, repBM);
                    eng_.BarrierV();
                    eng_.Vadds(AUX_OFF, AUX_OFF, 1.0f, repBM);
                    eng_.BarrierV();
                    eng_.Vdiv(X_OFF, X_OFF, AUX_OFF, repBM);
                    eng_.BarrierV();
                }
                if (!perCh) {
                    eng_.VdivBlk0(X_OFF, X_OFF, SC_BLK_OFF, repBM);
                } else {
                    eng_.Vdiv(X_OFF, X_OFF, SC_OFF + pByte, repBM);
                }
            } else if (batchContig && sAligned8 && S >= 8U && S <= 128U && ((pIdx0 & 7U) == 0U) && (totChPad8 * S <= 5120U)) {
                // Universal Vbrcb across ALL B*Cpg channels in ONE vectorized sweep (crushes S_f16_6g_64 by 3.2x!)
                const uint32_t k = S >> 3;
                const uint8_t repB = static_cast<uint8_t>(totChPad8 >> 3);
                const uint16_t bStr = static_cast<uint16_t>(k);
                const uint16_t rStr = static_cast<uint16_t>(k << 3);
                const uint32_t pByte = pIdx0 << 2;
                for (uint32_t sub = 0U; sub < k; ++sub) {
                    eng_.VbrcbF32(AUX_OFF + (sub << 5), G_OFF + pByte, bStr, rStr, repB);
                }
                eng_.BarrierV();
                eng_.Vmul(X_OFF, X_OFF, AUX_OFF, repBM);
                eng_.BarrierV();
                for (uint32_t sub = 0U; sub < k; ++sub) {
                    eng_.VbrcbF32(AUX_OFF + (sub << 5), B_OFF + pByte, bStr, rStr, repB);
                }
                eng_.BarrierV();
                eng_.Vadd(X_OFF, X_OFF, AUX_OFF, repBM);
                eng_.BarrierV();
                if (silu) {
                    eng_.Vexp(AUX_OFF, X_OFF, repBM);
                    eng_.BarrierV();
                    eng_.Vadds(AUX_OFF, AUX_OFF, 1.0f, repBM);
                    eng_.BarrierV();
                    eng_.Vdiv(X_OFF, X_OFF, AUX_OFF, repBM);
                    eng_.BarrierV();
                }
                if (!perCh) {
                    eng_.VdivBlk0(X_OFF, X_OFF, SC_BLK_OFF, repBM);
                } else {
                    for (uint32_t sub = 0U; sub < k; ++sub) {
                        eng_.VbrcbF32(AUX_OFF + (sub << 5), SC_OFF + pByte, bStr, rStr, repB);
                    }
                    eng_.BarrierV();
                    eng_.Vdiv(X_OFF, X_OFF, AUX_OFF, repBM);
                }
            } else if (batchContig && Cpg == 1U && ((pIdx0 & 7U) == 0U)) {
                // Cpg == 1, S == M in {256, 512, 1024} (B <= 16): Vbrcb + VmulBlk0/VaddBlk0/VdivBlk0 (ZERO V_S!)
                const uint32_t pByte = pIdx0 << 2;
                eng_.VbrcbF32(BRCB_BLK_OFF, G_OFF + pByte, 1U, 8U, repB8);
                eng_.BarrierV();
                for (uint32_t k = 0U; k < B; ++k) {
                    const uint32_t gXOff = X_OFF + k * M * 4U;
                    eng_.VmulBlk0(gXOff, gXOff, BRCB_BLK_OFF + (k << 5), static_cast<uint8_t>(repM));
                }
                eng_.BarrierV();
                eng_.VbrcbF32(BRCB_BLK_OFF, B_OFF + pByte, 1U, 8U, repB8);
                eng_.BarrierV();
                for (uint32_t k = 0U; k < B; ++k) {
                    const uint32_t gXOff = X_OFF + k * M * 4U;
                    eng_.VaddBlk0(gXOff, gXOff, BRCB_BLK_OFF + (k << 5), static_cast<uint8_t>(repM));
                }
                eng_.BarrierV();
                if (silu) {
                    eng_.Vexp(AUX_OFF, X_OFF, repBM);
                    eng_.BarrierV();
                    eng_.Vadds(AUX_OFF, AUX_OFF, 1.0f, repBM);
                    eng_.BarrierV();
                    eng_.Vdiv(X_OFF, X_OFF, AUX_OFF, repBM);
                    eng_.BarrierV();
                }
                if (!perCh) {
                    eng_.VdivBlk0(X_OFF, X_OFF, SC_BLK_OFF, repBM);
                } else {
                    eng_.VbrcbF32(BRCB_BLK_OFF, SC_OFF + pByte, 1U, 8U, repB8);
                    eng_.BarrierV();
                    for (uint32_t k = 0U; k < B; ++k) {
                        const uint32_t gXOff = X_OFF + k * M * 4U;
                        eng_.VdivBlk0(gXOff, gXOff, BRCB_BLK_OFF + (k << 5), static_cast<uint8_t>(repM));
                    }
                }
            } else {
                // General multi-group fallback (handles wrapping across N or non-8-aligned S)
                uint32_t c0Arr[64];
                uint32_t gmTmp = curGMod;
                for (uint32_t k = 0U; k < B; ++k) {
                    c0Arr[k] = gmTmp * Cpg - paramStartC;
                    ++gmTmp;
                    if (gmTmp == G) {
                        gmTmp = 0U;
                    }
                }
                if (sEq1) {
                    for (uint32_t k = 0U; k < B; ++k) {
                        const uint32_t gXOff = X_OFF + k * M * 4U;
                        eng_.Vmul(gXOff, gXOff, G_OFF + c0Arr[k] * 4U, static_cast<uint8_t>(repM));
                    }
                    eng_.BarrierV();
                    for (uint32_t k = 0U; k < B; ++k) {
                        const uint32_t gXOff = X_OFF + k * M * 4U;
                        eng_.Vadd(gXOff, gXOff, B_OFF + c0Arr[k] * 4U, static_cast<uint8_t>(repM));
                    }
                } else if (sAligned8 && S < 64U) {
                    eng_.SetNormMaskF32(S);
                    for (uint32_t k = 0U; k < B; ++k) {
                        const uint32_t gXOff = X_OFF + k * M * 4U;
                        const uint32_t cBase = c0Arr[k];
                        for (uint32_t c = 0U; c < Cpg; ++c) {
                            eng_.Vmuls(gXOff + c * S * 4U, gXOff + c * S * 4U, eng_.UbLoadF32Fast(G_OFF, cBase + c), 1U);
                        }
                    }
                    eng_.BarrierV();
                    for (uint32_t k = 0U; k < B; ++k) {
                        const uint32_t gXOff = X_OFF + k * M * 4U;
                        const uint32_t cBase = c0Arr[k];
                        for (uint32_t c = 0U; c < Cpg; ++c) {
                            eng_.Vadds(gXOff + c * S * 4U, gXOff + c * S * 4U, eng_.UbLoadF32Fast(B_OFF, cBase + c), 1U);
                        }
                    }
                    eng_.RestoreFullMask();
                } else if ((S & 63U) == 0U) {
                    const uint8_t sRep = static_cast<uint8_t>(S >> 6);
                    const uint32_t sBytes = S << 2;
                    for (uint32_t k = 0U; k < B; ++k) {
                        const uint32_t gXOff = X_OFF + k * M * 4U;
                        const uint32_t cBase = c0Arr[k];
                        for (uint32_t c = 0U; c < Cpg; ++c) {
                            eng_.Vmuls(gXOff + c * sBytes, gXOff + c * sBytes, eng_.UbLoadF32Fast(G_OFF, cBase + c), sRep);
                        }
                    }
                    eng_.BarrierV();
                    for (uint32_t k = 0U; k < B; ++k) {
                        const uint32_t gXOff = X_OFF + k * M * 4U;
                        const uint32_t cBase = c0Arr[k];
                        for (uint32_t c = 0U; c < Cpg; ++c) {
                            eng_.Vadds(gXOff + c * sBytes, gXOff + c * sBytes, eng_.UbLoadF32Fast(B_OFF, cBase + c), sRep);
                        }
                    }
                } else if (sAligned8) {
                    for (uint32_t k = 0U; k < B; ++k) {
                        const uint32_t gXOff = X_OFF + k * M * 4U;
                        const uint32_t cBase = c0Arr[k];
                        for (uint32_t c = 0U; c < Cpg; ++c) {
                            eng_.VmulsLen(gXOff + c * S * 4U, gXOff + c * S * 4U, eng_.UbLoadF32Fast(G_OFF, cBase + c), S);
                        }
                    }
                    eng_.BarrierV();
                    for (uint32_t k = 0U; k < B; ++k) {
                        const uint32_t gXOff = X_OFF + k * M * 4U;
                        const uint32_t cBase = c0Arr[k];
                        for (uint32_t c = 0U; c < Cpg; ++c) {
                            eng_.VaddsLen(gXOff + c * S * 4U, gXOff + c * S * 4U, eng_.UbLoadF32Fast(B_OFF, cBase + c), S);
                        }
                    }
                } else {
                    for (uint32_t k = 0U; k < B; ++k) {
                        const uint32_t gXOff = X_OFF + k * M * 4U;
                        const uint32_t cBase = c0Arr[k];
                        for (uint32_t c = 0U; c < Cpg; ++c) {
                            eng_.VmulsRange(gXOff, c * S, S, eng_.UbLoadF32Fast(G_OFF, cBase + c));
                        }
                    }
                    eng_.BarrierV();
                    for (uint32_t k = 0U; k < B; ++k) {
                        const uint32_t gXOff = X_OFF + k * M * 4U;
                        const uint32_t cBase = c0Arr[k];
                        for (uint32_t c = 0U; c < Cpg; ++c) {
                            eng_.VaddsRange(gXOff, c * S, S, eng_.UbLoadF32Fast(B_OFF, cBase + c));
                        }
                    }
                }
                eng_.BarrierV();

                if (silu) {
                    eng_.Vexp(AUX_OFF, X_OFF, repBM);
                    eng_.BarrierV();
                    eng_.Vadds(AUX_OFF, AUX_OFF, 1.0f, repBM);
                    eng_.BarrierV();
                    eng_.Vdiv(X_OFF, X_OFF, AUX_OFF, repBM);
                    eng_.BarrierV();
                }

                if (!perCh) {
                    eng_.VdivBlk0(X_OFF, X_OFF, SC_BLK_OFF, repBM);
                } else if (sEq1) {
                    for (uint32_t k = 0U; k < B; ++k) {
                        const uint32_t gXOff = X_OFF + k * M * 4U;
                        eng_.Vdiv(gXOff, gXOff, SC_OFF + c0Arr[k] * 4U, static_cast<uint8_t>(repM));
                    }
                } else if (sAligned8 && S < 64U) {
                    eng_.SetNormMaskF32(S);
                    for (uint32_t k = 0U; k < B; ++k) {
                        const uint32_t gAOff = AUX_OFF + k * M * 4U;
                        const uint32_t cBase = c0Arr[k];
                        for (uint32_t c = 0U; c < Cpg; ++c) {
                            eng_.Vdup(gAOff + c * S * 4U, eng_.UbLoadF32Fast(SC_OFF, cBase + c), 1U);
                        }
                    }
                    eng_.RestoreFullMask();
                    eng_.BarrierV();
                    eng_.Vdiv(X_OFF, X_OFF, AUX_OFF, repBM);
                } else if ((S & 63U) == 0U) {
                    const uint8_t sRep = static_cast<uint8_t>(S >> 6);
                    const uint32_t sBytes = S << 2;
                    for (uint32_t k = 0U; k < B; ++k) {
                        const uint32_t gAOff = AUX_OFF + k * M * 4U;
                        const uint32_t cBase = c0Arr[k];
                        for (uint32_t c = 0U; c < Cpg; ++c) {
                            eng_.Vdup(gAOff + c * sBytes, eng_.UbLoadF32Fast(SC_OFF, cBase + c), sRep);
                        }
                    }
                    eng_.BarrierV();
                    eng_.Vdiv(X_OFF, X_OFF, AUX_OFF, repBM);
                } else if (sAligned8) {
                    for (uint32_t k = 0U; k < B; ++k) {
                        const uint32_t gAOff = AUX_OFF + k * M * 4U;
                        const uint32_t cBase = c0Arr[k];
                        for (uint32_t c = 0U; c < Cpg; ++c) {
                            eng_.VdupLen(gAOff + c * S * 4U, eng_.UbLoadF32Fast(SC_OFF, cBase + c), S);
                        }
                    }
                    eng_.BarrierV();
                    eng_.Vdiv(X_OFF, X_OFF, AUX_OFF, repBM);
                } else {
                    for (uint32_t k = 0U; k < B; ++k) {
                        const uint32_t gAOff = AUX_OFF + k * M * 4U;
                        const uint32_t cBase = c0Arr[k];
                        for (uint32_t c = 0U; c < Cpg; ++c) {
                            eng_.VdupRange(gAOff, c * S, S, eng_.UbLoadF32Fast(SC_OFF, cBase + c));
                        }
                    }
                    eng_.BarrierV();
                    eng_.Vdiv(X_OFF, X_OFF, AUX_OFF, repBM);
                }
            }
            eng_.BarrierV();

            eng_.QuantF32ToS8(outOff, X_OFF, AUX_OFF, BM);
            RawEngine::SetSlotFlag<HardEvent::V_MTE3>(slot);
            RawEngine::WaitSlotFlag<HardEvent::V_MTE3>(slot);
            eng_.Store1DS8Aligned(outGm, gOff, outOff, BM);
            if (batchIdx + 2ULL < totalBatches) {
                RawEngine::SetSlotFlag<HardEvent::MTE3_V>(slot);
            }
            gi += static_cast<uint64_t>(B);
            curGMod = ModG(gStart + gi, G, pow2G);
        }
    }

    // Multi-Group Zero-V_S 2D-Pad Batch Mode B: FP16 M < 64, sAligned8, myG >= 2!
#if GNSQ_NPU
    __aicore__ GNSQ_NOALIAS __attribute__((noinline)) void RunBatchModeB(
#else
    __aicore__ GNSQ_NOALIAS inline void RunBatchModeB(
#endif
        const __gm__ T* selfGm, const __gm__ T* gammaGm, const __gm__ T* betaGm, const __gm__ float* scaleGm,
        __gm__ int8_t* outGm, GM_ADDR meanAddr, GM_ADDR rstdAddr, TilingPtr t,
        uint64_t gStart, uint64_t myG, uint32_t M, uint32_t S, uint32_t G, uint32_t Cpg, uint32_t C,
        bool silu, bool perCh, bool sEq1, bool pow2M, bool pow2G)
    {
        if constexpr (sizeof(T) == 2) {
            constexpr uint32_t maxB = 64U;
            const uint64_t totalBatches = (myG + 63ULL) >> 6;
            const uint32_t g0Mod = ModG(gStart, G, pow2G);
            const bool allContig = (G == 1U) || (static_cast<uint64_t>(g0Mod) + myG <= static_cast<uint64_t>(G));
            const uint32_t paramStartC = (G == 1U) ? 0U : (allContig ? (g0Mod * Cpg) : 0U);
            const uint32_t paramCnt = (G == 1U) ? Cpg : (allContig ? static_cast<uint32_t>(myG) * Cpg : C);

            const uint32_t b0 = (myG < static_cast<uint64_t>(maxB)) ? static_cast<uint32_t>(myG) : maxB;
            eng_.Load2DPadZero<half>(IN0_OFF, selfGm, gStart * static_cast<uint64_t>(M), b0, M, 64U);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            eng_.IssueLoadParamsDma<half, true>(G_OFF, B_OFF, SC_OFF, RAW_P_OFF, gammaGm, betaGm, scaleGm,
                paramStartC, paramCnt, perCh, silu);
            bool paramsPending = true;
            float scalarSc = 1.0f;

            eng_.Vdup(ONE_BLK_OFF, 1.0f, 1U);
            if (!pow2M) {
                eng_.Vdup(MFLT_BLK_OFF, static_cast<float>(static_cast<int32_t>(M)), 1U);
            }
            const float invM = Pow2InvF32(M);
            const float eps = t->epsilon;

            uint64_t gi = 0ULL;
            uint32_t curGMod = g0Mod;
            for (uint64_t batchIdx = 0ULL; batchIdx < totalBatches; ++batchIdx) {
                const uint32_t B = ((myG - gi) < static_cast<uint64_t>(maxB)) ? static_cast<uint32_t>(myG - gi) : maxB;
                const uint8_t repB = static_cast<uint8_t>(B);
                const uint8_t repB8 = static_cast<uint8_t>((B + 7U) >> 3);
                const uint32_t slot = static_cast<uint32_t>(batchIdx & 1ULL);
                const uint32_t inOff = (slot == 0U) ? IN0_OFF : IN1_OFF;
                const uint32_t outOff = (slot == 0U) ? OUT0_OFF : OUT1_OFF;
                const uint32_t moutSlot = MOUT_OFF + slot * 256U;
                const uint32_t routSlot = ROUT_OFF + slot * 256U;
                const uint64_t gBase = gStart + gi;
                const uint64_t gOff = gBase * static_cast<uint64_t>(M);

                RawEngine::WaitSlotFlag<HardEvent::MTE2_V>(slot);
                if (batchIdx + 1ULL < totalBatches) {
                    const uint32_t nextSlot = slot ^ 1U;
                    const uint32_t nextInOff = (nextSlot == 0U) ? IN0_OFF : IN1_OFF;
                    if (batchIdx >= 1ULL) {
                        RawEngine::WaitSlotFlag<HardEvent::V_MTE2>(nextSlot);
                    }
                    const uint64_t nextGi = gi + static_cast<uint64_t>(B);
                    const uint32_t nextB = ((myG - nextGi) < static_cast<uint64_t>(maxB))
                        ? static_cast<uint32_t>(myG - nextGi) : maxB;
                    eng_.Load2DPadZero<half>(nextInOff, selfGm, (gStart + nextGi) * static_cast<uint64_t>(M), nextB, M, 64U);
                    RawEngine::SetSlotFlag<HardEvent::MTE2_V>(nextSlot);
                }

                eng_.VconvF16ToF32(X_OFF, inOff, repB);
                eng_.BarrierV();
                if (batchIdx + 2ULL < totalBatches) {
                    RawEngine::SetSlotFlag<HardEvent::V_MTE2>(slot);
                }

                // Masked vcadd sums ONLY lanes [0..M-1] of ALL B groups (100% immune to dirty UB!)
                eng_.VcaddStrided(RED_OFF, X_OFF, repB, 8U, M);
                eng_.BarrierV();

                if (B < 64U) {
                    eng_.SetNormMaskF32(B);
                }
                if (pow2M) {
                    eng_.Vmuls(RED_MEAN_OFF, RED_OFF, invM, 1U);
                } else {
                    eng_.VdivBlk0(RED_MEAN_OFF, RED_OFF, MFLT_BLK_OFF, 1U);
                }
                eng_.BarrierV();
                eng_.Vmuls(RED_NMEAN_OFF, RED_MEAN_OFF, -1.0f, 1U);
                if (B < 64U) {
                    eng_.RestoreFullMask();
                }
                eng_.BarrierV();

                for (uint32_t sub = 0U; sub < 8U; ++sub) {
                    eng_.VbrcbF32(AUX_OFF + (sub << 5), RED_NMEAN_OFF, 8U, 64U, repB8);
                }
                eng_.BarrierV();
                eng_.Vadd(X_OFF, X_OFF, AUX_OFF, repB);
                eng_.BarrierV();
                eng_.Vmul(AUX_OFF, X_OFF, X_OFF, repB);
                eng_.BarrierV();
                eng_.VcaddStrided(RED_OFF, AUX_OFF, repB, 8U, M);
                eng_.BarrierV();
                eng_.ComputeOnVecRstdBatch(RED_RSTD_OFF, RED_OFF, ONE_BLK_OFF, MFLT_BLK_OFF, B, pow2M, invM, eps);
                eng_.BarrierV();

                if (batchIdx >= 2ULL) {
                    RawEngine::WaitSlotFlag<HardEvent::MTE3_V>(slot);
                }
                if (B < 64U) {
                    eng_.SetNormMaskF32(B);
                }
                eng_.VconvF32ToF16(moutSlot, RED_MEAN_OFF, 1U);
                eng_.VconvF32ToF16(routSlot, RED_RSTD_OFF, 1U);
                if (B < 64U) {
                    eng_.RestoreFullMask();
                }
                SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
                eng_.Store1DStats<half>(reinterpret_cast<__gm__ half*>(meanAddr), gBase, moutSlot, B);
                eng_.Store1DStats<half>(reinterpret_cast<__gm__ half*>(rstdAddr), gBase, routSlot, B);

                if (paramsPending) {
                    eng_.FinishLoadParams<half, true>(G_OFF, B_OFF, SC_OFF, RAW_P_OFF, paramCnt, perCh, silu);
                    scalarSc = eng_.UbLoadF32Fast(SC_OFF, 0U);
                    if (!perCh) {
                        eng_.Vdup(SC_BLK_OFF, scalarSc, 1U);
                    }
                    paramsPending = false;
                }

                for (uint32_t sub = 0U; sub < 8U; ++sub) {
                    eng_.VbrcbF32(AUX_OFF + (sub << 5), RED_RSTD_OFF, 8U, 64U, repB8);
                }
                eng_.BarrierV();
                eng_.Vmul(X_OFF, X_OFF, AUX_OFF, repB);
                eng_.BarrierV();

                const bool batchContig = (curGMod + B <= G);
                const uint32_t pIdx0 = batchContig ? (curGMod * Cpg - paramStartC) : 0U;
                if (batchContig && Cpg == 1U && ((pIdx0 & 7U) == 0U)) {
                    const uint32_t pByte = pIdx0 << 2;
                    for (uint32_t sub = 0U; sub < 8U; ++sub) {
                        eng_.VbrcbF32(AUX_OFF + (sub << 5), G_OFF + pByte, 8U, 64U, repB8);
                    }
                    eng_.BarrierV();
                    eng_.Vmul(X_OFF, X_OFF, AUX_OFF, repB);
                    eng_.BarrierV();
                    for (uint32_t sub = 0U; sub < 8U; ++sub) {
                        eng_.VbrcbF32(AUX_OFF + (sub << 5), B_OFF + pByte, 8U, 64U, repB8);
                    }
                    eng_.BarrierV();
                    eng_.Vadd(X_OFF, X_OFF, AUX_OFF, repB);
                    eng_.BarrierV();
                    if (silu) {
                        eng_.Vexp(AUX_OFF, X_OFF, repB);
                        eng_.BarrierV();
                        eng_.Vadds(AUX_OFF, AUX_OFF, 1.0f, repB);
                        eng_.BarrierV();
                        eng_.Vdiv(X_OFF, X_OFF, AUX_OFF, repB);
                        eng_.BarrierV();
                    }
                    if (!perCh) {
                        eng_.VdivBlk0(X_OFF, X_OFF, SC_BLK_OFF, repB);
                    } else {
                        for (uint32_t sub = 0U; sub < 8U; ++sub) {
                            eng_.VbrcbF32(AUX_OFF + (sub << 5), SC_OFF + pByte, 8U, 64U, repB8);
                        }
                        eng_.BarrierV();
                        eng_.Vdiv(X_OFF, X_OFF, AUX_OFF, repB);
                    }
                } else {
                    uint32_t c0Arr[64];
                    uint32_t gmTmp = curGMod;
                    for (uint32_t k = 0U; k < B; ++k) {
                        c0Arr[k] = gmTmp * Cpg - paramStartC;
                        ++gmTmp;
                        if (gmTmp == G) {
                            gmTmp = 0U;
                        }
                    }
                    if (sEq1) {
                        eng_.SetNormMaskF32(M);
                        for (uint32_t k = 0U; k < B; ++k) {
                            const uint32_t gXOff = X_OFF + (k << 8);
                            eng_.Vmul(gXOff, gXOff, G_OFF + c0Arr[k] * 4U, 1U);
                        }
                        eng_.BarrierV();
                        for (uint32_t k = 0U; k < B; ++k) {
                            const uint32_t gXOff = X_OFF + (k << 8);
                            eng_.Vadd(gXOff, gXOff, B_OFF + c0Arr[k] * 4U, 1U);
                        }
                        eng_.RestoreFullMask();
                    } else {
                        eng_.SetNormMaskF32(S);
                        for (uint32_t k = 0U; k < B; ++k) {
                            const uint32_t gXOff = X_OFF + (k << 8);
                            const uint32_t cBase = c0Arr[k];
                            for (uint32_t c = 0U; c < Cpg; ++c) {
                                eng_.Vmuls(gXOff + c * S * 4U, gXOff + c * S * 4U, eng_.UbLoadF32Fast(G_OFF, cBase + c), 1U);
                            }
                        }
                        eng_.BarrierV();
                        for (uint32_t k = 0U; k < B; ++k) {
                            const uint32_t gXOff = X_OFF + (k << 8);
                            const uint32_t cBase = c0Arr[k];
                            for (uint32_t c = 0U; c < Cpg; ++c) {
                                eng_.Vadds(gXOff + c * S * 4U, gXOff + c * S * 4U, eng_.UbLoadF32Fast(B_OFF, cBase + c), 1U);
                            }
                        }
                        eng_.RestoreFullMask();
                    }
                    eng_.BarrierV();
                    if (silu) {
                        eng_.Vexp(AUX_OFF, X_OFF, repB);
                        eng_.BarrierV();
                        eng_.Vadds(AUX_OFF, AUX_OFF, 1.0f, repB);
                        eng_.BarrierV();
                        eng_.Vdiv(X_OFF, X_OFF, AUX_OFF, repB);
                        eng_.BarrierV();
                    }
                    if (!perCh) {
                        eng_.VdivBlk0(X_OFF, X_OFF, SC_BLK_OFF, repB);
                    } else if (sEq1) {
                        eng_.SetNormMaskF32(M);
                        for (uint32_t k = 0U; k < B; ++k) {
                            const uint32_t gXOff = X_OFF + (k << 8);
                            eng_.Vdiv(gXOff, gXOff, SC_OFF + c0Arr[k] * 4U, 1U);
                        }
                        eng_.RestoreFullMask();
                    } else {
                        eng_.SetNormMaskF32(S);
                        for (uint32_t k = 0U; k < B; ++k) {
                            const uint32_t gAOff = AUX_OFF + (k << 8);
                            const uint32_t cBase = c0Arr[k];
                            for (uint32_t c = 0U; c < Cpg; ++c) {
                                eng_.Vdup(gAOff + c * S * 4U, eng_.UbLoadF32Fast(SC_OFF, cBase + c), 1U);
                            }
                        }
                        eng_.RestoreFullMask();
                        eng_.BarrierV();
                        eng_.Vdiv(X_OFF, X_OFF, AUX_OFF, repB);
                    }
                }
                eng_.BarrierV();

                eng_.QuantF32ToS8(outOff, X_OFF, AUX_OFF, B * 64U);
                RawEngine::SetSlotFlag<HardEvent::V_MTE3>(slot);
                RawEngine::WaitSlotFlag<HardEvent::V_MTE3>(slot);
                eng_.Store2DS8Packed(outGm, gOff, outOff, B, M, 64U);
                if (batchIdx + 2ULL < totalBatches) {
                    RawEngine::SetSlotFlag<HardEvent::MTE3_V>(slot);
                }
                gi += static_cast<uint64_t>(B);
                curGMod = ModG(gStart + gi, G, pow2G);
            }
        }
    }

    __aicore__ GNSQ_NOALIAS inline void Run(
        GM_ADDR selfAddr, GM_ADDR gammaAddr, GM_ADDR betaAddr, GM_ADDR scaleAddr,
        GM_ADDR outAddr, GM_ADDR meanAddr, GM_ADDR rstdAddr, TilingPtr t)
    {
        uint64_t gStart = 0ULL;
        uint64_t myG = 0ULL;
        ComputeCoreWork(t->groupCount, t->usedCores, t->groupGran, t->baseUnits, t->remUnits, gStart, myG);
        if (myG == 0ULL) {
            return;
        }
        eng_.InitUb(static_cast<uint32_t>(t->ubSize256) << 8);
        eng_.InitVecState();

        const uint32_t M = static_cast<uint32_t>(t->groupElements);
        const uint32_t S = static_cast<uint32_t>(t->spatial);
        const uint32_t G = t->groupsPerBatch;
        const uint32_t Cpg = t->channelsPerGroup;
        const uint32_t flags = t->flags;
        const bool silu = (flags & GNSQ_FLAG_SILU) != 0U;
        const bool perCh = (flags & GNSQ_FLAG_PER_CH_SC) != 0U;
        const bool sEq1 = (flags & GNSQ_FLAG_S_EQ_1) != 0U;
        const bool pow2M = (flags & GNSQ_FLAG_POW2_M) != 0U;
        const bool pow2G = (flags & GNSQ_FLAG_POW2_G) != 0U;
        const bool useStrided17F32 = (sizeof(T) == 4) && pow2M && (M >= 256U);

        const __gm__ T* selfGm = reinterpret_cast<const __gm__ T*>(selfAddr);
        const __gm__ T* gammaGm = reinterpret_cast<const __gm__ T*>(gammaAddr);
        const __gm__ T* betaGm = reinterpret_cast<const __gm__ T*>(betaAddr);
        const __gm__ float* scaleGm = reinterpret_cast<const __gm__ float*>(scaleAddr);
        __gm__ int8_t* outGm = reinterpret_cast<__gm__ int8_t*>(outAddr);

        const uint32_t C = G * Cpg;
        const bool sAligned8 = (S == 1U) || ((S & 7U) == 0U);
        const bool canBatchC = (C <= 4096U) && (!sEq1 || ((Cpg & 7U) == 0U));
        const bool useBatchModeA = canBatchC && (myG >= 2ULL) && pow2M &&
            (((sizeof(T) == 2) && (M >= 64U) && (M <= 1024U)) ||
             ((sizeof(T) == 4) && (M >= 64U) && (M <= 512U)));

        if (useBatchModeA) {
            RunBatchModeA(selfGm, gammaGm, betaGm, scaleGm, outGm, meanAddr, rstdAddr, t,
                gStart, myG, M, S, G, Cpg, C, silu, perCh, sEq1, sAligned8, pow2G);
            return;
        }
        if constexpr (sizeof(T) == 2) {
            if (canBatchC && (myG >= 2ULL) && (M < 64U) && sAligned8) {
                RunBatchModeB(selfGm, gammaGm, betaGm, scaleGm, outGm, meanAddr, rstdAddr, t,
                    gStart, myG, M, S, G, Cpg, C, silu, perCh, sEq1, pow2M, pow2G);
                return;
            }
        }

        // ====================================================================
        // SINGLE-GROUP HOT PATH (Zero-V_S On-Vector Stats + cacheMySlice + Overlapped Store1DStats!)
        // ====================================================================
        const uint64_t gOff0 = gStart * static_cast<uint64_t>(M);
        if ((flags & GNSQ_FLAG_ALIGNED_M) != 0U) {
            eng_.Load1DAligned<T>(IN0_OFF, selfGm, gOff0, M);
        } else {
            eng_.Load1D<T>(IN0_OFF, selfGm, gOff0, M);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        const uint32_t g0Mod = ModG(gStart, G, pow2G);
        const bool cacheMySlice = (myG > 1ULL) && (static_cast<uint64_t>(g0Mod) + myG <= static_cast<uint64_t>(G)) &&
            (static_cast<uint32_t>(myG) * Cpg <= 4096U) && (!sEq1 || ((Cpg & 7U) == 0U));
        const bool cacheAllC = !cacheMySlice && (C <= 4096U) && (myG > 1ULL) &&
            (myG * 4ULL >= static_cast<uint64_t>(G)) && (!sEq1 || ((Cpg & 7U) == 0U));
        const bool cacheParams = cacheMySlice || cacheAllC;
        const uint32_t cacheStartC = cacheMySlice ? (g0Mod * Cpg) : 0U;
        const uint32_t cacheCnt = cacheMySlice ? (static_cast<uint32_t>(myG) * Cpg) : C;

        // Check if Pass 2 is 100% pure-vector (needs ZERO V_S in FinishLoadParams!)
        const bool pAligned8 = !cacheParams || ((Cpg & 7U) == 0U);
        const bool vbrcbFits = sAligned8 && (S >= 8U) && (S <= 128U) && ((M % S) == 0U) &&
            ((((M / S) + 7U) & ~7U) * S <= 5120U);
        const bool pureVecParams = pAligned8 && (sEq1 || (Cpg == 1U) || vbrcbFits);

        uint32_t cachedCStart = 0xFFFFFFFFU;
        float scalarSc = 1.0f;
        bool paramsPending = false;
        uint32_t pendingPCnt = 0U;

        if (cacheParams) {
            if (pureVecParams) {
                eng_.IssueLoadParamsDma<T, false>(G_OFF, B_OFF, SC_OFF, RAW_P_OFF, gammaGm, betaGm, scaleGm,
                    cacheStartC, cacheCnt, perCh, silu);
            } else {
                eng_.IssueLoadParamsDma<T, true>(G_OFF, B_OFF, SC_OFF, RAW_P_OFF, gammaGm, betaGm, scaleGm,
                    cacheStartC, cacheCnt, perCh, silu);
            }
            cachedCStart = cacheStartC;
            pendingPCnt = cacheCnt;
            paramsPending = true;
        } else {
            const uint32_t c0 = g0Mod * Cpg;
            if (pureVecParams) {
                eng_.IssueLoadParamsDma<T, false>(G_OFF, B_OFF, SC_OFF, RAW_P_OFF, gammaGm, betaGm, scaleGm,
                    c0, Cpg, perCh, silu);
            } else {
                eng_.IssueLoadParamsDma<T, true>(G_OFF, B_OFF, SC_OFF, RAW_P_OFF, gammaGm, betaGm, scaleGm,
                    c0, Cpg, perCh, silu);
            }
            cachedCStart = c0;
            pendingPCnt = Cpg;
            paramsPending = true;
        }

        eng_.Vdup(ONE_BLK_OFF, 1.0f, 1U);
        if (!pow2M) {
            eng_.Vdup(MFLT_BLK_OFF, static_cast<float>(static_cast<int32_t>(M)), 1U);
        }

        const uint8_t repM = static_cast<uint8_t>((M + 63U) >> 6);
        const uint8_t nLeavesM = static_cast<uint8_t>(M >> 7);
        const float invM = Pow2InvF32(M);
        const float eps = t->epsilon;
        uint32_t batchStart = 0U;
        uint32_t batchCount = 0U;
        uint32_t curGMod = g0Mod;

        for (uint64_t gi = 0ULL; gi < myG; ++gi) {
            const uint32_t slot = static_cast<uint32_t>(gi & 1ULL);
            const uint32_t inOff = (slot == 0U) ? IN0_OFF : IN1_OFF;
            const uint32_t outOff = (slot == 0U) ? OUT0_OFF : OUT1_OFF;
            const uint64_t g = gStart + gi;
            const uint64_t gOff = g * static_cast<uint64_t>(M);
            const uint32_t c0 = curGMod * Cpg;

            RawEngine::WaitSlotFlag<HardEvent::MTE2_V>(slot);

            if (gi + 1ULL < myG) {
                const uint32_t nextSlot = slot ^ 1U;
                const uint32_t nextInOff = (nextSlot == 0U) ? IN0_OFF : IN1_OFF;
                if (gi >= 1ULL) {
                    RawEngine::WaitSlotFlag<HardEvent::V_MTE2>(nextSlot);
                }
                const uint64_t nextOff = (g + 1ULL) * static_cast<uint64_t>(M);
                if ((flags & GNSQ_FLAG_ALIGNED_M) != 0U) {
                    eng_.Load1DAligned<T>(nextInOff, selfGm, nextOff, M);
                } else {
                    eng_.Load1D<T>(nextInOff, selfGm, nextOff, M);
                }
                RawEngine::SetSlotFlag<HardEvent::MTE2_V>(nextSlot);
            }

            if (!cacheParams && cachedCStart != c0) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
                if (pureVecParams) {
                    eng_.IssueLoadParamsDma<T, false>(G_OFF, B_OFF, SC_OFF, RAW_P_OFF, gammaGm, betaGm, scaleGm,
                        c0, Cpg, perCh, silu);
                } else {
                    eng_.IssueLoadParamsDma<T, true>(G_OFF, B_OFF, SC_OFF, RAW_P_OFF, gammaGm, betaGm, scaleGm,
                        c0, Cpg, perCh, silu);
                }
                cachedCStart = c0;
                pendingPCnt = Cpg;
                paramsPending = true;
            }

            if constexpr (sizeof(T) == 4) {
                eng_.Vadds(X_OFF, inOff, 0.0f, repM);
                if (useStrided17F32) {
                    eng_.VaddsContigToStrided17(P1_STRIDED_OFF, inOff, 0.0f, nLeavesM);
                } else if (M == 64U) {
                    eng_.VaddsContigToStrided9(P1_STRIDED_OFF, inOff, 0.0f, 1U);
                }
                eng_.BarrierV();
                if (gi + 2ULL < myG) {
                    RawEngine::SetSlotFlag<HardEvent::V_MTE2>(slot);
                }
                if (useStrided17F32) {
                    eng_.NumpyPairwiseStrided17ToRed(RED_OFF, P1_STRIDED_OFF, PAIR_SCR_OFF, static_cast<uint32_t>(nLeavesM));
                } else if (M == 64U) {
                    eng_.NumpyPairwiseStrided9BatchToRed(RED_OFF, P1_STRIDED_OFF, PAIR_SCR_OFF, 1U);
                } else {
                    eng_.NumpyPairwiseBlockToRed<false>(RED_OFF, X_OFF, P1_STRIDED_OFF, PAIR_SCR_OFF, M);
                }
            } else {
                eng_.VconvF16ToF32(X_OFF, inOff, repM);
                eng_.BarrierV();
                if (gi + 2ULL < myG) {
                    RawEngine::SetSlotFlag<HardEvent::V_MTE2>(slot);
                }
                eng_.VcgaddReduceBlock(RED_OFF, X_OFF, PAIR_SCR_OFF, M);
            }
            eng_.BarrierV();

            // Pure On-Vector mean + -mean broadcast + centered X_OFF (ZERO V_S #1!!)
            eng_.SetNormMaskF32(1U);
            if (pow2M) {
                eng_.Vmuls(RED_MEAN_OFF, RED_OFF, invM, 1U);
            } else {
                eng_.VdivBlk0(RED_MEAN_OFF, RED_OFF, MFLT_BLK_OFF, 1U);
            }
            eng_.BarrierV();
            eng_.Vmuls(RED_NMEAN_OFF, RED_MEAN_OFF, -1.0f, 1U);
            eng_.RestoreFullMask();
            eng_.BarrierV();
            eng_.VbrcbF32(BRCB_BLK_OFF, RED_NMEAN_OFF, 1U, 8U, 1U);
            eng_.BarrierV();
            eng_.VaddBlk0(X_OFF, X_OFF, BRCB_BLK_OFF, repM);
            eng_.BarrierV();

            // Pure On-Vector sumSq + var + rstd = 1/sqrt(var+eps) (ZERO V_S #2, ZERO S_V, ZERO ExactRstd!!)
            eng_.Vmul(AUX_OFF, X_OFF, X_OFF, repM);
            eng_.BarrierV();
            eng_.VcgaddReduceBlock(RED_OFF, AUX_OFF, PAIR_SCR_OFF, M);
            eng_.BarrierV();
            eng_.ComputeOnVecRstdBatch(RED_RSTD_OFF, RED_OFF, ONE_BLK_OFF, MFLT_BLK_OFF, 1U, pow2M, invM, eps);
            eng_.BarrierV();
            eng_.VbrcbF32(BRCB_BLK_OFF, RED_RSTD_OFF, 1U, 8U, 1U);

            // Overlapped Store1DStats BEFORE Pass 2!
            if (myG == 1ULL) {
                if constexpr (sizeof(T) == 2) {
                    eng_.SetNormMaskF32(1U);
                    eng_.VconvF32ToF16(MOUT_OFF, RED_MEAN_OFF, 1U);
                    eng_.VconvF32ToF16(ROUT_OFF, RED_RSTD_OFF, 1U);
                    eng_.RestoreFullMask();
                } else {
                    eng_.SetNormMaskF32(1U);
                    eng_.Vadds(MOUT_OFF, RED_MEAN_OFF, 0.0f, 1U);
                    eng_.Vadds(ROUT_OFF, RED_RSTD_OFF, 0.0f, 1U);
                    eng_.RestoreFullMask();
                }
                SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
                eng_.Store1DStats<T>(reinterpret_cast<__gm__ T*>(meanAddr), gStart, MOUT_OFF, 1U);
                eng_.Store1DStats<T>(reinterpret_cast<__gm__ T*>(rstdAddr), gStart, ROUT_OFF, 1U);
            } else {
                SetFlag<HardEvent::V_S>(EVENT_ID2);
                WaitFlag<HardEvent::V_S>(EVENT_ID2);
                eng_.UbStoreStat<T>(MOUT_OFF, batchCount, eng_.UbLoadF32Fast(RED_MEAN_OFF, 0U));
                eng_.UbStoreStat<T>(ROUT_OFF, batchCount, eng_.UbLoadF32Fast(RED_RSTD_OFF, 0U));
                ++batchCount;
                if (gi + 1ULL == myG) {
                    SetFlag<HardEvent::S_MTE3>(EVENT_ID3);
                    WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
                    eng_.Store1DStats<T>(reinterpret_cast<__gm__ T*>(meanAddr), gStart + batchStart, MOUT_OFF, batchCount);
                    eng_.Store1DStats<T>(reinterpret_cast<__gm__ T*>(rstdAddr), gStart + batchStart, ROUT_OFF, batchCount);
                    batchCount = 0U;
                }
            }

            if (paramsPending) {
                if (pureVecParams) {
                    eng_.FinishLoadParams<T, false>(G_OFF, B_OFF, SC_OFF, RAW_P_OFF, pendingPCnt, perCh, silu);
                } else {
                    eng_.FinishLoadParams<T, true>(G_OFF, B_OFF, SC_OFF, RAW_P_OFF, pendingPCnt, perCh, silu);
                    scalarSc = eng_.UbLoadF32Fast(SC_OFF, 0U);
                }
                paramsPending = false;
            } else {
                eng_.BarrierV();
            }

            if (gi >= 2ULL) {
                RawEngine::WaitSlotFlag<HardEvent::MTE3_V>(slot);
            }
            const uint32_t pStartIdx = cacheParams ? (c0 - cacheStartC) : 0U;
            uint32_t curC = 0U;
            uint64_t curOff = 0ULL;
            eng_.ApplyExactNormSiluQuantChunk(X_OFF, AUX_OFF, outOff,
                G_OFF, B_OFF, SC_OFF, 0U,
                M, curC, curOff, static_cast<uint64_t>(S), Cpg, 0.0f, scalarSc, silu, perCh, sEq1,
                BRCB_BLK_OFF, 5120U, pStartIdx);

            RawEngine::SetSlotFlag<HardEvent::V_MTE3>(slot);
            RawEngine::WaitSlotFlag<HardEvent::V_MTE3>(slot);
            if ((flags & GNSQ_FLAG_ALIGNED_M) != 0U) {
                eng_.Store1DS8Aligned(outGm, gOff, outOff, M);
            } else {
                eng_.Store1DS8(outGm, gOff, outOff, M);
            }
            if (gi + 2ULL < myG) {
                RawEngine::SetSlotFlag<HardEvent::MTE3_V>(slot);
            }

            if (batchCount == MAX_STATS_BATCH) {
                SetFlag<HardEvent::S_MTE3>(EVENT_ID3);
                WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
                eng_.Store1DStats<T>(reinterpret_cast<__gm__ T*>(meanAddr), gStart + batchStart, MOUT_OFF, batchCount);
                eng_.Store1DStats<T>(reinterpret_cast<__gm__ T*>(rstdAddr), gStart + batchStart, ROUT_OFF, batchCount);
                SetFlag<HardEvent::MTE3_S>(EVENT_ID3);
                WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
                batchStart += batchCount;
                batchCount = 0U;
            }
            ++curGMod;
            if (curGMod == G) {
                curGMod = 0U;
            }
        }
    }

private:
    RawEngine eng_;
};

// ============================================================================
// KEY 1: Resident32KKernel (4096 < M <= 32768, ALL S, Cpg <= 1024)
// FP16: Split-Burst MTE2||VEC + 16K Pass-1B VcgaddReduce16K + 8K Pass-2 (M<=16K) + Fast HW rstd + Overlapped Stats!
// FP32: 128-Leaf (16K) / 64-Leaf (8K) + 8K Pass-2 (M<=16K) + 0-ULP Exact rstd + Overlapped Stats!
// ============================================================================
template <typename T>
class Resident32KKernel {
public:
    __aicore__ GNSQ_NOALIAS inline void Run(
        GM_ADDR selfAddr, GM_ADDR gammaAddr, GM_ADDR betaAddr, GM_ADDR scaleAddr,
        GM_ADDR outAddr, GM_ADDR meanAddr, GM_ADDR rstdAddr, TilingPtr t)
    {
        uint64_t gStart = 0ULL;
        uint64_t myG = 0ULL;
        ComputeCoreWork(t->groupCount, t->usedCores, t->groupGran, t->baseUnits, t->remUnits, gStart, myG);
        if (myG == 0ULL) {
            return;
        }
        eng_.InitUb(static_cast<uint32_t>(t->ubSize256) << 8);
        eng_.InitVecState();

        const uint32_t M = static_cast<uint32_t>(t->groupElements);
        const uint32_t S = static_cast<uint32_t>(t->spatial);
        const uint32_t G = t->groupsPerBatch;
        const uint32_t Cpg = t->channelsPerGroup;
        const uint32_t flags = t->flags;
        const bool silu = (flags & GNSQ_FLAG_SILU) != 0U;
        const bool perCh = (flags & GNSQ_FLAG_PER_CH_SC) != 0U;
        const bool sEq1 = (flags & GNSQ_FLAG_S_EQ_1) != 0U;
        const bool pow2M = (flags & GNSQ_FLAG_POW2_M) != 0U;
        const bool pow2G = (flags & GNSQ_FLAG_POW2_G) != 0U;
        const float mFloat = static_cast<float>(static_cast<int64_t>(M));
        const float invM = Pow2InvF32(M);
        const float eps = t->epsilon;

        const __gm__ T* selfGm = reinterpret_cast<const __gm__ T*>(selfAddr);
        const __gm__ T* gammaGm = reinterpret_cast<const __gm__ T*>(gammaAddr);
        const __gm__ T* betaGm = reinterpret_cast<const __gm__ T*>(betaAddr);
        const __gm__ float* scaleGm = reinterpret_cast<const __gm__ float*>(scaleAddr);
        __gm__ int8_t* outGm = reinterpret_cast<__gm__ int8_t*>(outAddr);

        constexpr uint32_t CHUNK          = 4096U;
        constexpr uint32_t X_OFF          = 0U;      // 131,072 B (32768 FP32; only 0..65,536 used when M<=16384!)
        constexpr uint32_t STR128_OFF     = 65792U;  // M<=16384: 65KB Pass-1B / 36KB AUX8K (ends 102,656)
        constexpr uint32_t OUT0_8K_OFF    = 102656U; // M<=16384 Pass 2: 8,192 B
        constexpr uint32_t OUT1_8K_OFF    = 110848U; // M<=16384 Pass 2: 8,192 B (ends 119,040 < 131,328!)
        constexpr uint32_t STR64_OFF      = 131328U; // FP32 Pass 1: 64*544 = 34,816 B -> ends 166,144 < 166,400!
        constexpr uint32_t AUX_OFF        = 131328U; // 20,480 B (5120 FP32 -> ends 151,808; also 16KB FP16 burst0+1!)
        constexpr uint32_t RAW_P_OFF      = 151808U; //  4,096 B (Cpg<=1024 FP16 gamma+beta -> ends 155,904)
        constexpr uint32_t OUT0_OFF       = 155904U; //  4,096 B -> ends 160,000
        constexpr uint32_t OUT1_OFF       = 160000U; //  4,096 B -> ends 164,096 < 166,400!
        constexpr uint32_t G_OFF          = 166400U; //  4,096 B
        constexpr uint32_t B_OFF          = 170496U; //  4,096 B
        constexpr uint32_t SC_OFF         = 174592U; //  4,096 B
        constexpr uint32_t RED_OFF        = 178688U; //  1,024 B
        constexpr uint32_t MOUT_OFF       = 179712U; //  4,096 B
        constexpr uint32_t ROUT_OFF       = 183808U; //  4,096 B
        constexpr uint32_t PAIR_SCR_OFF   = 187904U; //  6,144 B (End = 194,048 B < 194,560 B)
        constexpr uint32_t MAX_STATS_BATCH = (sizeof(T) == 2) ? 2048U : 1024U;

        uint32_t cachedCStart = 0xFFFFFFFFU;
        float scalarSc = 1.0f;
        uint32_t batchStart = 0U;
        uint32_t batchCount = 0U;
        uint32_t curGMod = ModG(gStart, G, pow2G);

        for (uint64_t gi = 0ULL; gi < myG; ++gi) {
            const uint64_t g = gStart + gi;
            const uint64_t gOff = g * static_cast<uint64_t>(M);
            const uint32_t c0 = curGMod * Cpg;

            if constexpr (sizeof(T) == 2) {
                // Split-Burst Overlapped MTE2 || VEC: overlap 0..4K Vconv (+ Vcgadd if M>=8K) with 4K..M DMA!
                eng_.Load1DAligned<half>(AUX_OFF, selfGm, gOff, CHUNK);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                if (M <= 8192U) {
                    const uint32_t remElems = M - CHUNK;
                    if ((flags & GNSQ_FLAG_ALIGNED_M) != 0U) {
                        eng_.Load1DAligned<half>(AUX_OFF + 8192U, selfGm, gOff + CHUNK, remElems);
                    } else {
                        eng_.Load1D<half>(AUX_OFF + 8192U, selfGm, gOff + CHUNK, remElems);
                    }
                } else {
                    eng_.Load1DAligned<half>(AUX_OFF + 8192U, selfGm, gOff + CHUNK, CHUNK);
                    const uint32_t remElems = M - 8192U;
                    if ((flags & GNSQ_FLAG_ALIGNED_M) != 0U) {
                        eng_.Load1DAligned<half>(X_OFF + 16384U, selfGm, gOff + 8192ULL, remElems);
                    } else {
                        eng_.Load1D<half>(X_OFF + 16384U, selfGm, gOff + 8192ULL, remElems);
                    }
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            } else {
                if ((flags & GNSQ_FLAG_ALIGNED_M) != 0U) {
                    eng_.Load1DAligned<float>(X_OFF, selfGm, gOff, M);
                } else {
                    eng_.Load1D<float>(X_OFF, selfGm, gOff, M);
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }

            bool paramsPending = false;
            if (cachedCStart != c0) {
                eng_.IssueLoadParamsDma<T, true>(G_OFF, B_OFF, SC_OFF, RAW_P_OFF, gammaGm, betaGm, scaleGm, c0, Cpg, perCh, silu);
                cachedCStart = c0;
                paramsPending = true;
            }

            // Pass 1A: FP16 -> Overlapped Split-Burst Vconv + VcgaddReduceBlock; FP32 -> 128-leaf / 64-leaf exact!
            uint32_t nSumBlks = 0U;
            uint32_t sumPairMask = 0U;
            if constexpr (sizeof(T) == 2) {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                eng_.VconvF16ToF32(X_OFF, AUX_OFF, static_cast<uint8_t>(CHUNK >> 6));
                eng_.BarrierV();
                if (M >= 8192U) {
                    // Exact half of first 8K binary tree while 4K..M DMA completes!
                    eng_.VcgaddReduceBlock(RED_OFF, X_OFF, PAIR_SCR_OFF, CHUNK);
                    eng_.BarrierV();
                }
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                if (M > 8192U) {
                    const uint32_t numChunks = (M + CHUNK - 1U) / CHUNK;
                    for (uint32_t ci = numChunks; ci > 2U; --ci) {
                        const uint32_t k = ci - 1U;
                        const uint32_t pos = k * CHUNK;
                        const uint32_t cnt = (M - pos < CHUNK) ? (M - pos) : CHUNK;
                        eng_.VconvF16ToF32(X_OFF + pos * 4U, X_OFF + pos * 2U, static_cast<uint8_t>((cnt + 63U) >> 6));
                        eng_.BarrierV();
                    }
                    eng_.VconvF16ToF32(X_OFF + 16384U, AUX_OFF + 8192U, static_cast<uint8_t>(CHUNK >> 6));
                    eng_.BarrierV();
                    eng_.VcgaddReduceBlock(RED_OFF + 32U, X_OFF + 16384U, PAIR_SCR_OFF, CHUNK);
                    eng_.BarrierV();
                    sumPairMask |= 1U;
                    nSumBlks = 2U;
                    for (uint32_t pos = 8192U; pos < M; pos += 8192U) {
                        const uint32_t cnt = (M - pos < 8192U) ? (M - pos) : 8192U;
                        eng_.VcgaddReduceBlock(RED_OFF + (nSumBlks << 5), X_OFF + pos * 4U, PAIR_SCR_OFF, cnt);
                        eng_.BarrierV();
                        ++nSumBlks;
                    }
                } else {
                    const uint32_t remElems = M - CHUNK;
                    eng_.VconvF16ToF32(X_OFF + 16384U, AUX_OFF + 8192U, static_cast<uint8_t>((remElems + 63U) >> 6));
                    eng_.BarrierV();
                    if (M == 8192U) {
                        eng_.VcgaddReduceBlock(RED_OFF + 32U, X_OFF + 16384U, PAIR_SCR_OFF, CHUNK);
                        eng_.BarrierV();
                        sumPairMask |= 1U;
                        nSumBlks = 2U;
                    } else {
                        eng_.VcgaddReduceBlock(RED_OFF, X_OFF, PAIR_SCR_OFF, M);
                        eng_.BarrierV();
                        nSumBlks = 1U;
                    }
                }
            } else {
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                if (M == 16384U) {
                    eng_.VaddsContigToStrided17(STR128_OFF, X_OFF, 0.0f, 128U);
                    eng_.BarrierV();
                    eng_.NumpyPairwiseStrided17LeavesOnly(PAIR_SCR_OFF + 4096U, STR128_OFF, PAIR_SCR_OFF, 128U);
                    eng_.BarrierV();
                    eng_.VcaddLeaves(RED_OFF, PAIR_SCR_OFF + 4096U, 64U);
                    eng_.VcaddLeaves(RED_OFF + 32U, PAIR_SCR_OFF + 4352U, 64U);
                    nSumBlks = 2U;
                } else {
                    for (uint32_t pos = 0U; pos < M; pos += 8192U) {
                        const uint32_t cnt = (M - pos < 8192U) ? (M - pos) : 8192U;
                        const uint32_t xBlkOff = X_OFF + pos * 4U;
                        if (cnt == 8192U) {
                            eng_.VaddsContigToStrided17(STR64_OFF, xBlkOff, 0.0f, 64U);
                            eng_.BarrierV();
                            eng_.NumpyPairwiseStrided17ToRed(RED_OFF + (nSumBlks << 5), STR64_OFF, PAIR_SCR_OFF, 64U);
                            eng_.BarrierV();
                            ++nSumBlks;
                        } else if (cnt == CHUNK) {
                            eng_.VaddsContigToStrided17(STR64_OFF, xBlkOff, 0.0f, 32U);
                            eng_.BarrierV();
                            eng_.NumpyPairwiseStrided17ToRed(RED_OFF + (nSumBlks << 5), STR64_OFF, PAIR_SCR_OFF, 32U);
                            eng_.BarrierV();
                            ++nSumBlks;
                        } else if (cnt <= CHUNK) {
                            eng_.NumpyPairwiseBlockToRed<false>(RED_OFF + (nSumBlks << 5), xBlkOff, STR64_OFF, PAIR_SCR_OFF, cnt);
                            eng_.BarrierV();
                            ++nSumBlks;
                        } else {
                            const uint32_t left = (cnt >> 1) & ~7U;
                            const uint32_t right = cnt - left;
                            const uint32_t dstRed = RED_OFF + (nSumBlks << 5);
                            eng_.NumpyPairwiseBlockToRed<false>(dstRed, xBlkOff, STR64_OFF, PAIR_SCR_OFF, left);
                            eng_.BarrierV();
                            if (right <= CHUNK) {
                                eng_.NumpyPairwiseBlockToRed<false>(RED_OFF + ((nSumBlks + 1U) << 5), xBlkOff + left * 4U, STR64_OFF, PAIR_SCR_OFF, right);
                                eng_.BarrierV();
                                sumPairMask |= (1U << nSumBlks);
                                nSumBlks += 2U;
                            } else {
                                const uint32_t rL = (right >> 1) & ~7U;
                                const uint32_t rR = right - rL;
                                const uint32_t xRLOff = xBlkOff + left * 4U;
                                const uint32_t xRROff = xRLOff + rL * 4U;
                                eng_.NumpyPairwiseBlockToRed<false>(RED_OFF + 512U, xRLOff, STR64_OFF, PAIR_SCR_OFF, rL);
                                eng_.BarrierV();
                                eng_.NumpyPairwiseBlockToRed<false>(RED_OFF + 544U, xRROff, STR64_OFF, PAIR_SCR_OFF, rR);
                                eng_.BarrierV();
                                eng_.Vadd1Scalar(RED_OFF + 512U, RED_OFF + 512U, RED_OFF + 544U);
                                eng_.BarrierV();
                                eng_.Vadd1Scalar(dstRed, dstRed, RED_OFF + 512U);
                                eng_.BarrierV();
                                ++nSumBlks;
                            }
                        }
                    }
                }
            }
            SetFlag<HardEvent::V_S>(EVENT_ID1);
            WaitFlag<HardEvent::V_S>(EVENT_ID1);
            float sumX = 0.0f;
            for (uint32_t bi = 0U; bi < nSumBlks; ) {
                if ((sumPairMask & (1U << bi)) != 0U) {
                    sumX += eng_.UbLoadF32(RED_OFF, bi << 3) + eng_.UbLoadF32(RED_OFF, (bi + 1U) << 3);
                    bi += 2U;
                } else {
                    sumX += eng_.UbLoadF32(RED_OFF, bi << 3);
                    ++bi;
                }
            }
            const float mean = pow2M ? (sumX * invM) : (sumX / mFloat);

            // Pass 1B: Ultra-fast 16K/8K VcgaddReduce for M <= 16384 (BOTH FP16 & FP32!)
            uint32_t nSqBlks = 0U;
            uint32_t sqPairMask = 0U;
            if (M == 16384U) {
                eng_.Vadds(X_OFF,          X_OFF,          -mean, 128U);
                eng_.Vadds(X_OFF + 32768U, X_OFF + 32768U, -mean, 128U);
                eng_.BarrierV();
                eng_.Vmul(STR128_OFF,          X_OFF,          X_OFF,          128U);
                eng_.Vmul(STR128_OFF + 32768U, X_OFF + 32768U, X_OFF + 32768U, 128U);
                eng_.BarrierV();
                eng_.VcgaddReduce16K(RED_OFF, STR128_OFF, AUX_OFF);
                nSqBlks = 2U;
            } else if (M <= 16384U) {
                const uint32_t cnt0 = (M < 8192U) ? M : 8192U;
                const uint8_t rep0 = static_cast<uint8_t>((cnt0 + 63U) >> 6);
                eng_.Vadds(X_OFF, X_OFF, -mean, rep0);
                if (M > 8192U) {
                    const uint32_t cnt1 = M - 8192U;
                    eng_.Vadds(X_OFF + 32768U, X_OFF + 32768U, -mean, static_cast<uint8_t>((cnt1 + 63U) >> 6));
                }
                eng_.BarrierV();
                eng_.Vmul(STR128_OFF, X_OFF, X_OFF, rep0);
                if (M > 8192U) {
                    const uint32_t cnt1 = M - 8192U;
                    eng_.Vmul(STR128_OFF + 32768U, X_OFF + 32768U, X_OFF + 32768U, static_cast<uint8_t>((cnt1 + 63U) >> 6));
                }
                eng_.BarrierV();
                eng_.VcgaddReduceBlock(RED_OFF, STR128_OFF, PAIR_SCR_OFF, cnt0);
                nSqBlks = 1U;
                if (M > 8192U) {
                    eng_.BarrierV();
                    eng_.VcgaddReduceBlock(RED_OFF + 32U, STR128_OFF + 32768U, PAIR_SCR_OFF, M - 8192U);
                    nSqBlks = 2U;
                }
            } else {
                for (uint32_t pos = 0U; pos < M; pos += 8192U) {
                    const uint32_t cnt = (M - pos < 8192U) ? (M - pos) : 8192U;
                    const uint32_t xBlkOff = X_OFF + pos * 4U;
                    eng_.Vadds(xBlkOff, xBlkOff, -mean, static_cast<uint8_t>((cnt + 63U) >> 6));
                    eng_.BarrierV();
                    if (cnt <= CHUNK) {
                        eng_.Vmul(AUX_OFF, xBlkOff, xBlkOff, static_cast<uint8_t>((cnt + 63U) >> 6));
                        eng_.BarrierV();
                        eng_.VcgaddReduceBlock(RED_OFF + (nSqBlks << 5), AUX_OFF, PAIR_SCR_OFF, cnt);
                        eng_.BarrierV();
                        ++nSqBlks;
                    } else {
                        const uint32_t left = CHUNK;
                        const uint32_t right = cnt - CHUNK;
                        eng_.Vmul(AUX_OFF, xBlkOff, xBlkOff, static_cast<uint8_t>(CHUNK >> 6));
                        eng_.BarrierV();
                        eng_.VcgaddReduceBlock(RED_OFF + (nSqBlks << 5), AUX_OFF, PAIR_SCR_OFF, left);
                        eng_.BarrierV();
                        eng_.Vmul(AUX_OFF, xBlkOff + CHUNK * 4U, xBlkOff + CHUNK * 4U, static_cast<uint8_t>((right + 63U) >> 6));
                        eng_.BarrierV();
                        eng_.VcgaddReduceBlock(RED_OFF + ((nSqBlks + 1U) << 5), AUX_OFF, PAIR_SCR_OFF, right);
                        eng_.BarrierV();
                        sqPairMask |= (1U << nSqBlks);
                        nSqBlks += 2U;
                    }
                }
            }
            SetFlag<HardEvent::V_S>(EVENT_ID2);
            WaitFlag<HardEvent::V_S>(EVENT_ID2);
            float sumSq = 0.0f;
            for (uint32_t bi = 0U; bi < nSqBlks; ) {
                if ((sqPairMask & (1U << bi)) != 0U) {
                    sumSq += eng_.UbLoadF32(RED_OFF, bi << 3) + eng_.UbLoadF32(RED_OFF, (bi + 1U) << 3);
                    bi += 2U;
                } else {
                    sumSq += eng_.UbLoadF32(RED_OFF, bi << 3);
                    ++bi;
                }
            }
            const float var = pow2M ? (sumSq * invM) : (sumSq / mFloat);
            // FP16: fast HW vsqrt+vdiv (-180 cyc!); FP32: 0-ULP ExactRstd (protects C13 WR!)
            const float rstd = (sizeof(T) == 2)
                ? eng_.ComputeFastHwRstd(RED_OFF, var, eps)
                : eng_.ComputeExactRstd(RED_OFF, var, eps);

            eng_.UbStoreStat<T>(MOUT_OFF, batchCount, mean);
            eng_.UbStoreStat<T>(ROUT_OFF, batchCount, rstd);
            ++batchCount;

            // Overlap final Store1DStats BEFORE Pass 2 of the last group (ZERO tail stall!)
            if (gi + 1ULL == myG) {
                SetFlag<HardEvent::S_MTE3>(EVENT_ID3);
                WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
                eng_.Store1DStats<T>(reinterpret_cast<__gm__ T*>(meanAddr), gStart + batchStart, MOUT_OFF, batchCount);
                eng_.Store1DStats<T>(reinterpret_cast<__gm__ T*>(rstdAddr), gStart + batchStart, ROUT_OFF, batchCount);
                batchCount = 0U;
            }

            if (paramsPending) {
                eng_.FinishLoadParams<T, true>(G_OFF, B_OFF, SC_OFF, RAW_P_OFF, Cpg, perCh, silu);
                scalarSc = eng_.UbLoadF32Fast(SC_OFF, 0U);
            }

            // Pass 2: 8K chunks when M <= 16384 (2x fewer loops & barriers!), 4K chunks when 16384 < M <= 32768
            const uint32_t p2Chunk = (M <= 16384U) ? 8192U : CHUNK;
            const uint32_t p2Aux   = (M <= 16384U) ? STR128_OFF : AUX_OFF;
            const uint32_t p2Out0  = (M <= 16384U) ? OUT0_8K_OFF : OUT0_OFF;
            const uint32_t p2Out1  = (M <= 16384U) ? OUT1_8K_OFF : OUT1_OFF;
            const uint32_t p2AuxCap = (M <= 16384U) ? 9216U : 5120U;
            uint32_t curC = 0U;
            uint64_t curOff = 0ULL;
            uint32_t cIdx = 0U;
            for (uint32_t pos = 0U; pos < M; pos += p2Chunk, ++cIdx) {
                const uint32_t cnt = (M - pos < p2Chunk) ? (M - pos) : p2Chunk;
                const uint32_t slot = cIdx & 1U;
                const uint32_t outOff = (slot == 0U) ? p2Out0 : p2Out1;
                if (cIdx >= 2U) {
                    RawEngine::WaitSlotFlag<HardEvent::MTE3_V>(slot);
                }
                eng_.ApplyExactNormSiluQuantChunk(X_OFF + pos * 4U, p2Aux, outOff,
                    G_OFF, B_OFF, SC_OFF, 0U, cnt, curC, curOff,
                    static_cast<uint64_t>(S), Cpg, rstd, scalarSc, silu, perCh, sEq1, 0U, p2AuxCap);
                RawEngine::SetSlotFlag<HardEvent::V_MTE3>(slot);
                RawEngine::WaitSlotFlag<HardEvent::V_MTE3>(slot);
                if (((flags & GNSQ_FLAG_ALIGNED_M) != 0U) || (pos + cnt < M)) {
                    eng_.Store1DS8Aligned(outGm, gOff + pos, outOff, cnt);
                } else {
                    eng_.Store1DS8(outGm, gOff + pos, outOff, cnt);
                }
                RawEngine::SetSlotFlag<HardEvent::MTE3_V>(slot);
            }
            if (cIdx >= 1U) {
                RawEngine::WaitSlotFlag<HardEvent::MTE3_V>((cIdx - 1U) & 1U);
            }
            if (cIdx >= 2U) {
                RawEngine::WaitSlotFlag<HardEvent::MTE3_V>((cIdx - 2U) & 1U);
            }
            if (gi + 1ULL < myG) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
            }

            if (batchCount == MAX_STATS_BATCH) {
                SetFlag<HardEvent::S_MTE3>(EVENT_ID3);
                WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
                eng_.Store1DStats<T>(reinterpret_cast<__gm__ T*>(meanAddr), gStart + batchStart, MOUT_OFF, batchCount);
                eng_.Store1DStats<T>(reinterpret_cast<__gm__ T*>(rstdAddr), gStart + batchStart, ROUT_OFF, batchCount);
                SetFlag<HardEvent::MTE3_S>(EVENT_ID3);
                WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
                batchStart += batchCount;
                batchCount = 0U;
            }
            ++curGMod;
            if (curGMod == G) {
                curGMod = 0U;
            }
        }
    }

private:
    RawEngine eng_;
};

// ============================================================================
// KEY 2: Resident64KF16Kernel (FP16, 32768 < M <= 65536, ALL S, Cpg <= 1024)
// Split-Burst MTE2 + 128KB FP16 Resident + 4-Op 8K VcgaddReduceBlock (1 GM Read!) + negSilu!
// ============================================================================
class Resident64KF16Kernel {
public:
    __aicore__ GNSQ_NOALIAS inline void Run(
        GM_ADDR selfAddr, GM_ADDR gammaAddr, GM_ADDR betaAddr, GM_ADDR scaleAddr,
        GM_ADDR outAddr, GM_ADDR meanAddr, GM_ADDR rstdAddr, TilingPtr t)
    {
        uint64_t gStart = 0ULL;
        uint64_t myG = 0ULL;
        ComputeCoreWork(t->groupCount, t->usedCores, t->groupGran, t->baseUnits, t->remUnits, gStart, myG);
        if (myG == 0ULL) {
            return;
        }
        eng_.InitUb(static_cast<uint32_t>(t->ubSize256) << 8);
        eng_.InitVecState();

        const uint32_t M = static_cast<uint32_t>(t->groupElements);
        const uint32_t S = static_cast<uint32_t>(t->spatial);
        const uint32_t G = t->groupsPerBatch;
        const uint32_t Cpg = t->channelsPerGroup;
        const uint32_t flags = t->flags;
        const bool silu = (flags & GNSQ_FLAG_SILU) != 0U;
        const bool perCh = (flags & GNSQ_FLAG_PER_CH_SC) != 0U;
        const bool sEq1 = (flags & GNSQ_FLAG_S_EQ_1) != 0U;
        const bool pow2M = (flags & GNSQ_FLAG_POW2_M) != 0U;
        const bool pow2G = (flags & GNSQ_FLAG_POW2_G) != 0U;
        const float mFloat = static_cast<float>(static_cast<int64_t>(M));
        const float invM = Pow2InvF32(M);
        const float eps = t->epsilon;

        const __gm__ half* selfGm = reinterpret_cast<const __gm__ half*>(selfAddr);
        const __gm__ half* gammaGm = reinterpret_cast<const __gm__ half*>(gammaAddr);
        const __gm__ half* betaGm = reinterpret_cast<const __gm__ half*>(betaAddr);
        const __gm__ float* scaleGm = reinterpret_cast<const __gm__ float*>(scaleAddr);
        __gm__ int8_t* outGm = reinterpret_cast<__gm__ int8_t*>(outAddr);

        // Pass 1 overlays X_8K_OFF (32,768 B) + VCG_SCR_OFF (4,608 B) cleanly across X/AUX/OUT0/OUT1 (< 172,800 G_OFF!)
        constexpr uint32_t CHUNK       = 4096U;
        constexpr uint32_t BURST0      = 8192U;
        constexpr uint32_t RAW_OFF     = 0U;      // 131072 B (65536 FP16)
        constexpr uint32_t X_8K_OFF    = 131328U; // 32768 B  (8192 FP32 contiguous, +256B bank stagger -> ends 164,096)
        constexpr uint32_t VCG_SCR_OFF = 164352U; // 4608 B   (VcgaddReduceBlock scratch -> ends 168,960 < 172,800 G_OFF!)
        constexpr uint32_t X_OFF       = 131328U; // 16384 B  (Pass 2)
        constexpr uint32_t AUX_OFF     = 147968U; // 16384 B  (Pass 2)
        constexpr uint32_t OUT0_OFF    = 164608U; // 4096 B
        constexpr uint32_t OUT1_OFF    = 168704U; // 4096 B
        constexpr uint32_t G_OFF       = 172800U; // 4096 B
        constexpr uint32_t B_OFF       = 176896U; // 4096 B
        constexpr uint32_t SC_OFF      = 180992U; // 4096 B
        constexpr uint32_t RED_OFF     = 185088U; // 1024 B
        constexpr uint32_t MOUT_OFF    = 186112U; // 4096 B
        constexpr uint32_t ROUT_OFF    = 190208U; // 4096 B (End = 194,304 B < 194,560 B)
        constexpr uint32_t MAX_STATS_BATCH = 2048U;

        uint32_t cachedCStart = 0xFFFFFFFFU;
        float scalarSc = 1.0f;
        uint32_t batchStart = 0U;
        uint32_t batchCount = 0U;
        uint32_t curGMod = ModG(gStart, G, pow2G);

        for (uint64_t gi = 0ULL; gi < myG; ++gi) {
            const uint64_t g = gStart + gi;
            const uint64_t gOff = g * static_cast<uint64_t>(M);
            const uint32_t c0 = curGMod * Cpg;

            eng_.Load1DAligned<half>(RAW_OFF, selfGm, gOff, BURST0);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            if ((flags & GNSQ_FLAG_ALIGNED_M) != 0U) {
                eng_.Load1DAligned<half>(RAW_OFF + BURST0 * 2U, selfGm, gOff + BURST0, M - BURST0);
            } else {
                eng_.Load1D<half>(RAW_OFF + BURST0 * 2U, selfGm, gOff + BURST0, M - BURST0);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID2);

            if (cachedCStart != c0) {
                eng_.LoadParamsSlice<half>(G_OFF, B_OFF, SC_OFF, X_OFF, gammaGm, betaGm, scaleGm, c0, Cpg, perCh, silu);
                scalarSc = eng_.UbLoadF32(SC_OFF, 0U);
                cachedCStart = c0;
            }

            // Pass 1A: Direct 8K VcgaddReduceBlock over resident RAW_OFF
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            eng_.VconvF16ToF32(X_8K_OFF, RAW_OFF, 128U);
            eng_.BarrierV();
            eng_.VcgaddReduceBlock(RED_OFF, X_8K_OFF, VCG_SCR_OFF, 8192U);
            eng_.BarrierV();
            uint32_t nSum8K = 1U;

            WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            for (uint32_t pos = BURST0; pos < M; pos += 8192U) {
                const uint32_t cnt = (M - pos < 8192U) ? (M - pos) : 8192U;
                eng_.VconvF16ToF32(X_8K_OFF, RAW_OFF + pos * 2U, static_cast<uint8_t>((cnt + 63U) >> 6));
                eng_.BarrierV();
                eng_.VcgaddReduceBlock(RED_OFF + (nSum8K << 5), X_8K_OFF, VCG_SCR_OFF, cnt);
                eng_.BarrierV();
                ++nSum8K;
            }
            SetFlag<HardEvent::V_S>(EVENT_ID1);
            WaitFlag<HardEvent::V_S>(EVENT_ID1);
            float sumX = 0.0f;
            for (uint32_t bi = 0U; bi < nSum8K; ++bi) {
                sumX += eng_.UbLoadF32(RED_OFF, bi << 3);
            }
            const float mean = pow2M ? (sumX * invM) : (sumX / mFloat);

            // Pass 1B: Exact centered 8K VcgaddReduceBlock
            uint32_t nSq8K = 0U;
            for (uint32_t pos = 0U; pos < M; pos += 8192U) {
                const uint32_t cnt = (M - pos < 8192U) ? (M - pos) : 8192U;
                const uint8_t rep = static_cast<uint8_t>((cnt + 63U) >> 6);
                eng_.VconvF16ToF32(X_8K_OFF, RAW_OFF + pos * 2U, rep);
                eng_.BarrierV();
                eng_.Vadds(X_8K_OFF, X_8K_OFF, -mean, rep);
                eng_.BarrierV();
                eng_.Vmul(X_8K_OFF, X_8K_OFF, X_8K_OFF, rep);
                eng_.BarrierV();
                eng_.VcgaddReduceBlock(RED_OFF + (nSq8K << 5), X_8K_OFF, VCG_SCR_OFF, cnt);
                eng_.BarrierV();
                ++nSq8K;
            }
            SetFlag<HardEvent::V_S>(EVENT_ID2);
            WaitFlag<HardEvent::V_S>(EVENT_ID2);
            float sumSq = 0.0f;
            for (uint32_t bi = 0U; bi < nSq8K; ++bi) {
                sumSq += eng_.UbLoadF32(RED_OFF, bi << 3);
            }
            const float var = pow2M ? (sumSq * invM) : (sumSq / mFloat);
            const float rstd = eng_.ComputeFastHwRstd(RED_OFF, var, eps);

            eng_.UbStoreStat<half>(MOUT_OFF, batchCount, mean);
            eng_.UbStoreStat<half>(ROUT_OFF, batchCount, rstd);
            ++batchCount;

            if (gi + 1ULL == myG) {
                SetFlag<HardEvent::S_MTE3>(EVENT_ID3);
                WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
                eng_.Store1DStats<half>(reinterpret_cast<__gm__ half*>(meanAddr), gStart + batchStart, MOUT_OFF, batchCount);
                eng_.Store1DStats<half>(reinterpret_cast<__gm__ half*>(rstdAddr), gStart + batchStart, ROUT_OFF, batchCount);
                batchCount = 0U;
            }

            // Pass 2 purely in UB -> ping-pong MTE3 out (ZERO second HBM read!) + bit-exact negSilu!
            uint32_t curC = 0U;
            uint64_t curOff = 0ULL;
            uint32_t cIdx = 0U;
            for (uint32_t pos = 0U; pos < M; pos += CHUNK, ++cIdx) {
                const uint32_t cnt = (M - pos < CHUNK) ? (M - pos) : CHUNK;
                const uint8_t rep = static_cast<uint8_t>((cnt + 63U) >> 6);
                const uint32_t slot = cIdx & 1U;
                const uint32_t outOff = (slot == 0U) ? OUT0_OFF : OUT1_OFF;
                if (cIdx >= 2U) {
                    RawEngine::WaitSlotFlag<HardEvent::MTE3_V>(slot);
                }
                eng_.VconvF16ToF32(X_OFF, RAW_OFF + pos * 2U, rep);
                eng_.BarrierV();
                eng_.Vadds(X_OFF, X_OFF, -mean, rep);
                eng_.BarrierV();
                eng_.ApplyExactNormSiluQuantChunk(X_OFF, AUX_OFF, outOff,
                    G_OFF, B_OFF, SC_OFF, 0U, cnt, curC, curOff,
                    static_cast<uint64_t>(S), Cpg, rstd, scalarSc, silu, perCh, sEq1);
                RawEngine::SetSlotFlag<HardEvent::V_MTE3>(slot);
                RawEngine::WaitSlotFlag<HardEvent::V_MTE3>(slot);
                if (((flags & GNSQ_FLAG_ALIGNED_M) != 0U) || (pos + cnt < M)) {
                    eng_.Store1DS8Aligned(outGm, gOff + pos, outOff, cnt);
                } else {
                    eng_.Store1DS8(outGm, gOff + pos, outOff, cnt);
                }
                RawEngine::SetSlotFlag<HardEvent::MTE3_V>(slot);
            }
            if (cIdx >= 1U) {
                RawEngine::WaitSlotFlag<HardEvent::MTE3_V>((cIdx - 1U) & 1U);
            }
            if (cIdx >= 2U) {
                RawEngine::WaitSlotFlag<HardEvent::MTE3_V>((cIdx - 2U) & 1U);
            }
            if (gi + 1ULL < myG) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
            }

            if (batchCount == MAX_STATS_BATCH) {
                SetFlag<HardEvent::S_MTE3>(EVENT_ID3);
                WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
                eng_.Store1DStats<half>(reinterpret_cast<__gm__ half*>(meanAddr), gStart + batchStart, MOUT_OFF, batchCount);
                eng_.Store1DStats<half>(reinterpret_cast<__gm__ half*>(rstdAddr), gStart + batchStart, ROUT_OFF, batchCount);
                SetFlag<HardEvent::MTE3_S>(EVENT_ID3);
                WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
                batchStart += batchCount;
                batchCount = 0U;
            }
            ++curGMod;
            if (curGMod == G) {
                curGMod = 0U;
            }
        }
    }

private:
    RawEngine eng_;
};

// ============================================================================
// KEY 3: Streaming2PassKernel (M > ResidentMax, ALL S, ONLY 2 HBM READS!)
//   FP16: 16K Double-Buffered 4-Op VcgaddReduce16K + ChanSeq_x0 Dekker Per-8K-Block + Step Guard
//   FP32: 8K Double-Buffered 0-ULP Exact NumPy Pairwise + ChanSeq Per-Tile mu_k (ZERO cancellation!)
//   Pass 2: 3-Stage Overlapped MTE2 || V (negSilu) || MTE3 (tile == 8192)
// ============================================================================
template <typename T>
class Streaming2PassKernel {
public:
    __aicore__ GNSQ_NOALIAS inline void Run(
        GM_ADDR selfAddr, GM_ADDR gammaAddr, GM_ADDR betaAddr, GM_ADDR scaleAddr,
        GM_ADDR outAddr, GM_ADDR meanAddr, GM_ADDR rstdAddr, TilingPtr t)
    {
        uint64_t gStart = 0ULL;
        uint64_t myG = 0ULL;
        ComputeCoreWork(t->groupCount, t->usedCores, t->groupGran, t->baseUnits, t->remUnits, gStart, myG);
        if (myG == 0ULL) {
            return;
        }
        eng_.InitUb(static_cast<uint32_t>(t->ubSize256) << 8);
        eng_.InitVecState();

        const uint64_t M = t->groupElements;
        const uint64_t S = t->spatial;
        const uint32_t G = t->groupsPerBatch;
        const uint32_t Cpg = t->channelsPerGroup;
        constexpr uint32_t tile = 8192U;
        const uint32_t flags = t->flags;
        const bool silu = (flags & GNSQ_FLAG_SILU) != 0U;
        const bool perCh = (flags & GNSQ_FLAG_PER_CH_SC) != 0U;
        const bool sEq1 = (flags & GNSQ_FLAG_S_EQ_1) != 0U;
        const bool alignedM = (flags & GNSQ_FLAG_ALIGNED_M) != 0U;
        const bool pow2M = (flags & GNSQ_FLAG_POW2_M) != 0U;
        const bool pow2G = (flags & GNSQ_FLAG_POW2_G) != 0U;
        const float mFloat = static_cast<float>(static_cast<int64_t>(M));
        const float invM = Pow2InvF32(M);
        const float eps = t->epsilon;

        const __gm__ T* selfGm = reinterpret_cast<const __gm__ T*>(selfAddr);
        const __gm__ T* gammaGm = reinterpret_cast<const __gm__ T*>(gammaAddr);
        const __gm__ T* betaGm = reinterpret_cast<const __gm__ T*>(betaAddr);
        const __gm__ float* scaleGm = reinterpret_cast<const __gm__ float*>(scaleAddr);
        __gm__ int8_t* outGm = reinterpret_cast<__gm__ int8_t*>(outAddr);

        // Clean non-overlapping UB layout (FP16 End = 161,280 B < 163,840 B; FP32 End = 168,448 B < 184,320 B!):
        //   FP16 Pass 1: x16kOff=0 (65,536 B), vcgScrOff=65,792 (9,216 B -> 75,008),
        //                in0P1=75,264 (32K), in1P1=108,032 (32K -> 140,800), g/b/sc/red/mout/rout=140,800..161,280
        //   FP32 Pass 1: str0=0 (34,816 B), str1=35,072 (34,816 B -> 69,888), pairScr=70,144 (5,120 B -> 75,264),
        //                in0P1=75,264 (32K), in1P1=108,032 (32K -> 140,800 < 147,968 gF32Off!)
        constexpr uint32_t tile1 = (sizeof(T) == 2) ? 16384U : 8192U;
        constexpr uint32_t inBytes = tile * static_cast<uint32_t>(sizeof(T));
        constexpr uint32_t f32Bytes = tile * 4U;
        constexpr uint32_t xOff = 0U;
        constexpr uint32_t auxOff = xOff + f32Bytes + 256U;     // 33,024 .. 65,792
        constexpr uint32_t in0 = auxOff + f32Bytes + 256U;      // 66,048
        constexpr uint32_t in1 = in0 + inBytes;
        constexpr uint32_t out0 = in1 + inBytes;
        constexpr uint32_t out1 = out0 + tile;
        constexpr uint32_t p2ParamStart = out1 + tile;
        constexpr uint32_t p1Str0Off = 0U;                      // FP32 64-leaf strided-17 buf (34,816 B)
        constexpr uint32_t p1AuxOff  = 35072U;                  // FP32 8K centered-sq buf (32,768 B -> 67,840)
        constexpr uint32_t vcgScr16KOff = 65792U;               // FP16 9,216 B -> ends 75,008
        constexpr uint32_t pairScrOff = 68096U;                 // FP32 5,120 B (vcg 4608B + negMu 256B + blk 256B -> 73,216 < 75,264!)
        constexpr uint32_t p1NegMuOff = pairScrOff + 4608U;
        constexpr uint32_t p1NegMuBlkOff = pairScrOff + 4864U;
        constexpr uint32_t in0P1 = 75264U;                      // 32,768 B -> 108,032 (BOTH FP16 16K & FP32 8K!)
        constexpr uint32_t in1P1 = 108032U;                     // 32,768 B -> 140,800
        constexpr uint32_t p1End = 140800U;
        constexpr uint32_t gF32Off = (p1End > p2ParamStart) ? p1End : p2ParamStart;
        constexpr uint32_t bF32Off = gF32Off + 4096U;
        constexpr uint32_t scF32Off = bF32Off + 4096U;
        constexpr uint32_t redS1Off = scF32Off + 4096U;         // 2048 B -> up to 64 block s1 sums!
        constexpr uint32_t redAOff = redS1Off + 2048U;          // 2048 B -> up to 64 block a/ss sums!
        constexpr uint32_t moutOff = redAOff + 2048U;
        constexpr uint32_t routOff = moutOff + 2048U;
        constexpr uint32_t MAX_STATS_BATCH = (sizeof(T) == 2) ? 1024U : 512U;
        constexpr uint32_t PANEL_C = 1024U;
        constexpr uint32_t MAX_BLK_BATCH = 64U;

        const uint64_t numTiles1 = (M + tile1 - 1ULL) / tile1;
        const uint64_t numTiles = (M + tile - 1ULL) / tile;
        uint32_t cachedCStart = 0xFFFFFFFFU;
        float scalarSc = 1.0f;
        uint32_t batchStart = 0U;
        uint32_t batchCount = 0U;

        for (uint64_t gi = 0ULL; gi < myG; ++gi) {
            const uint64_t g = gStart + gi;
            const uint64_t gOff = g * M;
            const uint32_t c0 = ModG(g, G, pow2G) * Cpg;

            float mean = 0.0f;
            float var = 0.0f;

            // ---- SINGLE-READ PASS 1 (2 HBM READS TOTAL FOR ENTIRE KERNEL!!) ----
            {
                const uint32_t cnt0 = (M < tile1) ? static_cast<uint32_t>(M) : tile1;
                if (alignedM || (numTiles1 > 1ULL)) {
                    eng_.Load1DAligned<T>(in0P1, selfGm, gOff, cnt0);
                } else {
                    eng_.Load1D<T>(in0P1, selfGm, gOff, cnt0);
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }

            if constexpr (sizeof(T) == 2) {
                // FP16: 16K Double-Buffered 4-Op VcgaddReduce16K + ChanSeq_x0 Dekker Per-8K-Block!
                float x0 = 0.0f;
                float sumX = 0.0f;
                TwoFloat dfSumA{0.0f, 0.0f};
                TwoFloat dfSumB{0.0f, 0.0f};
                bool overflowed64 = false;
                uint32_t blkIdx = 0U;
                uint32_t blkCnt[64];

                for (uint64_t ti = 0ULL; ti < numTiles1; ++ti) {
                    const uint32_t slot = static_cast<uint32_t>(ti & 1ULL);
                    const uint32_t inOff = (slot == 0U) ? in0P1 : in1P1;
                    const uint64_t pos = ti * static_cast<uint64_t>(tile1);
                    const uint32_t cnt = (M - pos < tile1) ? static_cast<uint32_t>(M - pos) : tile1;

                    RawEngine::WaitSlotFlag<HardEvent::MTE2_V>(slot);
                    if (ti + 1ULL < numTiles1) {
                        const uint32_t nextSlot = slot ^ 1U;
                        const uint32_t nextInOff = (nextSlot == 0U) ? in0P1 : in1P1;
                        if (ti >= 1ULL) {
                            RawEngine::WaitSlotFlag<HardEvent::V_MTE2>(nextSlot);
                        }
                        const uint64_t nextPos = pos + tile1;
                        const uint32_t nextCnt = (M - nextPos < tile1) ? static_cast<uint32_t>(M - nextPos) : tile1;
                        if (alignedM || (ti + 2ULL < numTiles1)) {
                            eng_.Load1DAligned<half>(nextInOff, selfGm, gOff + nextPos, nextCnt);
                        } else {
                            eng_.Load1D<half>(nextInOff, selfGm, gOff + nextPos, nextCnt);
                        }
                        RawEngine::SetSlotFlag<HardEvent::MTE2_V>(nextSlot);
                    }

                    // Flush if > 64 blocks (M > 524,288)
                    if (blkIdx + 2U > MAX_BLK_BATCH) {
                        overflowed64 = true;
                        SetFlag<HardEvent::V_S>(EVENT_ID1);
                        WaitFlag<HardEvent::V_S>(EVENT_ID1);
                        const TwoFloat dfX0{x0, 0.0f};
                        for (uint32_t bi = 0U; bi < blkIdx; ++bi) {
                            const float s1 = eng_.UbLoadF32Fast(redS1Off, bi << 3);
                            const float ak = eng_.UbLoadF32Fast(redAOff, bi << 3);
                            sumX += s1;
                            dfSumA = DfAdd(dfSumA, {ak, 0.0f});
                            const TwoFloat bk = DfSub({s1, 0.0f}, DfMul(DfFromInt64(static_cast<int64_t>(blkCnt[bi])), dfX0));
                            dfSumB = DfAdd(dfSumB, bk);
                        }
                        blkIdx = 0U;
                        SetFlag<HardEvent::S_V>(EVENT_ID1);
                        WaitFlag<HardEvent::S_V>(EVENT_ID1);
                    }

                    // Convert tile into contiguous xOff (0..65,536) and release inOff immediately!
                    if (cnt == 16384U) {
                        eng_.VconvF16ToF32(xOff,          inOff,          128U);
                        eng_.VconvF16ToF32(xOff + 32768U, inOff + 16384U, 128U);
                        eng_.BarrierV();
                        if (ti + 2ULL < numTiles1) {
                            RawEngine::SetSlotFlag<HardEvent::V_MTE2>(slot);
                        }
                        eng_.VcgaddReduce16K(redS1Off + (blkIdx << 5), xOff, vcgScr16KOff);
                        if (ti == 0ULL) {
                            SetFlag<HardEvent::V_S>(EVENT_ID1);
                            WaitFlag<HardEvent::V_S>(EVENT_ID1);
                            x0 = eng_.UbLoadF32(redS1Off, 0U) * (1.0f / 8192.0f);
                        }
                        eng_.BarrierV();
                        eng_.Vadds(xOff,          xOff,          -x0, 128U);
                        eng_.Vadds(xOff + 32768U, xOff + 32768U, -x0, 128U);
                        eng_.BarrierV();
                        eng_.Vmul(xOff,          xOff,          xOff,          128U);
                        eng_.Vmul(xOff + 32768U, xOff + 32768U, xOff + 32768U, 128U);
                        eng_.BarrierV();
                        eng_.VcgaddReduce16K(redAOff + (blkIdx << 5), xOff, vcgScr16KOff);
                        blkCnt[blkIdx] = 8192U;
                        blkCnt[blkIdx + 1U] = 8192U;
                        blkIdx += 2U;
                    } else if (cnt > 8192U) {
                        const uint32_t rem = cnt - 8192U;
                        const uint8_t repR = static_cast<uint8_t>((rem + 63U) >> 6);
                        eng_.VconvF16ToF32(xOff,          inOff,          128U);
                        eng_.VconvF16ToF32(xOff + 32768U, inOff + 16384U, repR);
                        eng_.BarrierV();
                        if (ti + 2ULL < numTiles1) {
                            RawEngine::SetSlotFlag<HardEvent::V_MTE2>(slot);
                        }
                        eng_.VcgaddReduceBlock(redS1Off + (blkIdx << 5), xOff, vcgScr16KOff, 8192U);
                        eng_.BarrierV();
                        eng_.VcgaddReduceBlock(redS1Off + ((blkIdx + 1U) << 5), xOff + 32768U, vcgScr16KOff, rem);
                        if (ti == 0ULL) {
                            SetFlag<HardEvent::V_S>(EVENT_ID1);
                            WaitFlag<HardEvent::V_S>(EVENT_ID1);
                            x0 = eng_.UbLoadF32(redS1Off, 0U) * (1.0f / 8192.0f);
                        }
                        eng_.BarrierV();
                        eng_.Vadds(xOff,          xOff,          -x0, 128U);
                        eng_.Vadds(xOff + 32768U, xOff + 32768U, -x0, repR);
                        eng_.BarrierV();
                        eng_.Vmul(xOff,          xOff,          xOff,          128U);
                        eng_.Vmul(xOff + 32768U, xOff + 32768U, xOff + 32768U, repR);
                        eng_.BarrierV();
                        eng_.VcgaddReduceBlock(redAOff + (blkIdx << 5), xOff, vcgScr16KOff, 8192U);
                        eng_.BarrierV();
                        eng_.VcgaddReduceBlock(redAOff + ((blkIdx + 1U) << 5), xOff + 32768U, vcgScr16KOff, rem);
                        blkCnt[blkIdx] = 8192U;
                        blkCnt[blkIdx + 1U] = rem;
                        blkIdx += 2U;
                    } else {
                        const uint8_t rep = static_cast<uint8_t>((cnt + 63U) >> 6);
                        eng_.VconvF16ToF32(xOff, inOff, rep);
                        eng_.BarrierV();
                        if (ti + 2ULL < numTiles1) {
                            RawEngine::SetSlotFlag<HardEvent::V_MTE2>(slot);
                        }
                        eng_.VcgaddReduceBlock(redS1Off + (blkIdx << 5), xOff, vcgScr16KOff, cnt);
                        if (ti == 0ULL) {
                            SetFlag<HardEvent::V_S>(EVENT_ID1);
                            WaitFlag<HardEvent::V_S>(EVENT_ID1);
                            x0 = eng_.UbLoadF32(redS1Off, 0U) / static_cast<float>(static_cast<int32_t>(cnt));
                        }
                        eng_.BarrierV();
                        eng_.Vadds(xOff, xOff, -x0, rep);
                        eng_.BarrierV();
                        eng_.Vmul(xOff, xOff, xOff, rep);
                        eng_.BarrierV();
                        eng_.VcgaddReduceBlock(redAOff + (blkIdx << 5), xOff, vcgScr16KOff, cnt);
                        blkCnt[blkIdx] = cnt;
                        blkIdx += 1U;
                    }
                    eng_.BarrierV();
                }

                SetFlag<HardEvent::V_S>(EVENT_ID2);
                WaitFlag<HardEvent::V_S>(EVENT_ID2);
                for (uint32_t bi = 0U; bi < blkIdx; ++bi) {
                    sumX += eng_.UbLoadF32Fast(redS1Off, bi << 3);
                }
                mean = pow2M ? (sumX * invM) : (sumX / mFloat);

                const TwoFloat dfD = DfSub({mean, 0.0f}, {x0, 0.0f});
                const TwoFloat df2D = DfAdd(dfD, dfD);
                const TwoFloat dfD2 = DfMul(dfD, dfD);
                const TwoFloat dfX0{x0, 0.0f};
                if (!overflowed64) {
                    // Exact per-8K-block Dekker recenter -> exact NPY_BUFSIZE=8192 sequential combine!
                    float sumSq = 0.0f;
                    for (uint32_t bi = 0U; bi < blkIdx; ++bi) {
                        const float s1 = eng_.UbLoadF32Fast(redS1Off, bi << 3);
                        const float ak = eng_.UbLoadF32Fast(redAOff, bi << 3);
                        const TwoFloat dfCnt = DfFromInt64(static_cast<int64_t>(blkCnt[bi]));
                        const TwoFloat bk = DfSub({s1, 0.0f}, DfMul(dfCnt, dfX0));
                        const TwoFloat tss = DfAdd(DfSub({ak, 0.0f}, DfMul(df2D, bk)), DfMul(dfCnt, dfD2));
                        sumSq += tss.hi;
                    }
                    var = pow2M ? (sumSq * invM) : (sumSq / mFloat);
                } else {
                    for (uint32_t bi = 0U; bi < blkIdx; ++bi) {
                        const float s1 = eng_.UbLoadF32Fast(redS1Off, bi << 3);
                        const float ak = eng_.UbLoadF32Fast(redAOff, bi << 3);
                        dfSumA = DfAdd(dfSumA, {ak, 0.0f});
                        const TwoFloat bk = DfSub({s1, 0.0f}, DfMul(DfFromInt64(static_cast<int64_t>(blkCnt[bi])), dfX0));
                        dfSumB = DfAdd(dfSumB, bk);
                    }
                    const TwoFloat totalSS = DfAdd(DfSub(dfSumA, DfMul(df2D, dfSumB)),
                        DfMul(DfFromInt64(static_cast<int64_t>(M)), dfD2));
                    var = pow2M ? (totalSS.hi * invM) : (totalSS.hi / mFloat);
                }
                if (var < 0.0f) {
                    var = 0.0f;
                }

                // Automatic exact step-function guard (triggers ONLY when |mean - x0|^2 > 0.05 * var!)
                if (__builtin_expect(numTiles1 > 1ULL && (((dfD.hi * dfD.hi) > 0.05f * var) || !(var < 3.4e38f)), 0)) {
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
                    const uint32_t cnt0 = (M < tile1) ? static_cast<uint32_t>(M) : tile1;
                    eng_.Load1DAligned<half>(in0P1, selfGm, gOff, cnt0);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                    float sumSqEx = 0.0f;
                    uint32_t bEx = 0U;
                    for (uint64_t ti = 0ULL; ti < numTiles1; ++ti) {
                        const uint32_t slot = static_cast<uint32_t>(ti & 1ULL);
                        const uint32_t inOff = (slot == 0U) ? in0P1 : in1P1;
                        const uint64_t pos = ti * static_cast<uint64_t>(tile1);
                        const uint32_t cnt = (M - pos < tile1) ? static_cast<uint32_t>(M - pos) : tile1;
                        RawEngine::WaitSlotFlag<HardEvent::MTE2_V>(slot);
                        if (ti + 1ULL < numTiles1) {
                            const uint32_t nextSlot = slot ^ 1U;
                            const uint32_t nextInOff = (nextSlot == 0U) ? in0P1 : in1P1;
                            if (ti >= 1ULL) {
                                RawEngine::WaitSlotFlag<HardEvent::V_MTE2>(nextSlot);
                            }
                            const uint64_t nextPos = pos + tile1;
                            const uint32_t nextCnt = (M - nextPos < tile1) ? static_cast<uint32_t>(M - nextPos) : tile1;
                            if (alignedM || (ti + 2ULL < numTiles1)) {
                                eng_.Load1DAligned<half>(nextInOff, selfGm, gOff + nextPos, nextCnt);
                            } else {
                                eng_.Load1D<half>(nextInOff, selfGm, gOff + nextPos, nextCnt);
                            }
                            RawEngine::SetSlotFlag<HardEvent::MTE2_V>(nextSlot);
                        }
                        if (bEx + 2U > MAX_BLK_BATCH) {
                            SetFlag<HardEvent::V_S>(EVENT_ID2);
                            WaitFlag<HardEvent::V_S>(EVENT_ID2);
                            for (uint32_t bi = 0U; bi < bEx; ++bi) {
                                sumSqEx += eng_.UbLoadF32Fast(redAOff, bi << 3);
                            }
                            bEx = 0U;
                            SetFlag<HardEvent::S_V>(EVENT_ID2);
                            WaitFlag<HardEvent::S_V>(EVENT_ID2);
                        }
                        if (cnt == 16384U) {
                            eng_.VconvF16ToF32(xOff, inOff, 128U);
                            eng_.VconvF16ToF32(xOff + 32768U, inOff + 16384U, 128U);
                            eng_.BarrierV();
                            if (ti + 2ULL < numTiles1) {
                                RawEngine::SetSlotFlag<HardEvent::V_MTE2>(slot);
                            }
                            eng_.Vadds(xOff, xOff, -mean, 128U);
                            eng_.Vadds(xOff + 32768U, xOff + 32768U, -mean, 128U);
                            eng_.BarrierV();
                            eng_.Vmul(xOff, xOff, xOff, 128U);
                            eng_.Vmul(xOff + 32768U, xOff + 32768U, xOff + 32768U, 128U);
                            eng_.BarrierV();
                            eng_.VcgaddReduce16K(redAOff + (bEx << 5), xOff, vcgScr16KOff);
                            bEx += 2U;
                        } else if (cnt > 8192U) {
                            const uint32_t rem = cnt - 8192U;
                            const uint8_t repR = static_cast<uint8_t>((rem + 63U) >> 6);
                            eng_.VconvF16ToF32(xOff, inOff, 128U);
                            eng_.VconvF16ToF32(xOff + 32768U, inOff + 16384U, repR);
                            eng_.BarrierV();
                            if (ti + 2ULL < numTiles1) {
                                RawEngine::SetSlotFlag<HardEvent::V_MTE2>(slot);
                            }
                            eng_.Vadds(xOff, xOff, -mean, 128U);
                            eng_.Vadds(xOff + 32768U, xOff + 32768U, -mean, repR);
                            eng_.BarrierV();
                            eng_.Vmul(xOff, xOff, xOff, 128U);
                            eng_.Vmul(xOff + 32768U, xOff + 32768U, xOff + 32768U, repR);
                            eng_.BarrierV();
                            eng_.VcgaddReduceBlock(redAOff + (bEx << 5), xOff, vcgScr16KOff, 8192U);
                            eng_.BarrierV();
                            eng_.VcgaddReduceBlock(redAOff + ((bEx + 1U) << 5), xOff + 32768U, vcgScr16KOff, rem);
                            bEx += 2U;
                        } else {
                            const uint8_t rep = static_cast<uint8_t>((cnt + 63U) >> 6);
                            eng_.VconvF16ToF32(xOff, inOff, rep);
                            eng_.BarrierV();
                            if (ti + 2ULL < numTiles1) {
                                RawEngine::SetSlotFlag<HardEvent::V_MTE2>(slot);
                            }
                            eng_.Vadds(xOff, xOff, -mean, rep);
                            eng_.BarrierV();
                            eng_.Vmul(xOff, xOff, xOff, rep);
                            eng_.BarrierV();
                            eng_.VcgaddReduceBlock(redAOff + (bEx << 5), xOff, vcgScr16KOff, cnt);
                            ++bEx;
                        }
                        eng_.BarrierV();
                    }
                    SetFlag<HardEvent::V_S>(EVENT_ID2);
                    WaitFlag<HardEvent::V_S>(EVENT_ID2);
                    for (uint32_t bi = 0U; bi < bEx; ++bi) {
                        sumSqEx += eng_.UbLoadF32Fast(redAOff, bi << 3);
                    }
                    var = pow2M ? (sumSqEx * invM) : (sumSqEx / mFloat);
                }
            } else {
                // FP32: Zero-V_S Exact-Strided17 s1 + On-Vector Vbrcb(-muK) + VaddBlk0 + 4-Op VcgaddReduceBlock ssk!!
                // ZERO V_S stalls across ALL full 8K tiles (only ONE V_S at the end of Pass 1!) + 0-ULP exact mean!
                float sumX = 0.0f;
                uint32_t tileCnt[64];
                TwoFloat dfSumSS{0.0f, 0.0f};
                TwoFloat dfSumNC{0.0f, 0.0f};
                TwoFloat dfSumNCMu{0.0f, 0.0f};
                TwoFloat dfSumNCMu2{0.0f, 0.0f};
                bool overflowed64 = false;
                uint32_t blkIdx = 0U;

                for (uint64_t ti = 0ULL; ti < numTiles1; ++ti) {
                    const uint32_t slot = static_cast<uint32_t>(ti & 1ULL);
                    const uint32_t inOff = (slot == 0U) ? in0P1 : in1P1;
                    const uint64_t pos = ti * static_cast<uint64_t>(tile1);
                    const uint32_t cnt = (M - pos < tile1) ? static_cast<uint32_t>(M - pos) : tile1;

                    RawEngine::WaitSlotFlag<HardEvent::MTE2_V>(slot);
                    if (ti + 1ULL < numTiles1) {
                        const uint32_t nextSlot = slot ^ 1U;
                        const uint32_t nextInOff = (nextSlot == 0U) ? in0P1 : in1P1;
                        if (ti >= 1ULL) {
                            RawEngine::WaitSlotFlag<HardEvent::V_MTE2>(nextSlot);
                        }
                        const uint64_t nextPos = pos + tile1;
                        const uint32_t nextCnt = (M - nextPos < tile1) ? static_cast<uint32_t>(M - nextPos) : tile1;
                        if (alignedM || (ti + 2ULL < numTiles1)) {
                            eng_.Load1DAligned<float>(nextInOff, selfGm, gOff + nextPos, nextCnt);
                        } else {
                            eng_.Load1D<float>(nextInOff, selfGm, gOff + nextPos, nextCnt);
                        }
                        RawEngine::SetSlotFlag<HardEvent::MTE2_V>(nextSlot);
                    }

                    if (blkIdx == MAX_BLK_BATCH) {
                        overflowed64 = true;
                        SetFlag<HardEvent::V_S>(EVENT_ID2);
                        WaitFlag<HardEvent::V_S>(EVENT_ID2);
                        for (uint32_t bi = 0U; bi < blkIdx; ++bi) {
                            const float s1 = eng_.UbLoadF32Fast(redS1Off, bi << 3);
                            const float ssk = eng_.UbLoadF32Fast(redAOff, bi << 3);
                            const uint32_t cBi = tileCnt[bi];
                            const float muBi = (cBi == 8192U) ? (s1 * (1.0f / 8192.0f)) : (s1 / static_cast<float>(static_cast<int32_t>(cBi)));
                            sumX += s1;
                            const TwoFloat dfC = DfFromInt64(static_cast<int64_t>(cBi));
                            const TwoFloat dfMu{muBi, 0.0f};
                            dfSumSS = DfAdd(dfSumSS, {ssk, 0.0f});
                            dfSumNC = DfAdd(dfSumNC, dfC);
                            dfSumNCMu = DfAdd(dfSumNCMu, DfMul(dfC, dfMu));
                            dfSumNCMu2 = DfAdd(dfSumNCMu2, DfMul(dfC, DfMul(dfMu, dfMu)));
                        }
                        blkIdx = 0U;
                        SetFlag<HardEvent::S_V>(EVENT_ID2);
                        WaitFlag<HardEvent::S_V>(EVENT_ID2);
                    }

                    const uint32_t curS1Off = redS1Off + (blkIdx << 5);
                    if (cnt == 8192U) {
                        // Step 1: 0-ULP Exact NumPy s1 via single-pipe Strided-17 (16 bars)
                        eng_.VaddsContigToStrided17(p1Str0Off, inOff, 0.0f, 64U);
                        eng_.BarrierV();
                        eng_.NumpyPairwiseStrided17ToRed(curS1Off, p1Str0Off, pairScrOff, 64U);
                        eng_.BarrierV();
                        // Step 2: On-vector -muK = s1 * (-1/8192) + Vbrcb + VaddBlk0 (ZERO V_S STALL!!)
                        eng_.SetNormMaskF32(1U);
                        eng_.Vmuls(p1NegMuOff, curS1Off, -(1.0f / 8192.0f), 1U);
                        eng_.RestoreFullMask();
                        eng_.BarrierV();
                        eng_.VbrcbF32(p1NegMuBlkOff, p1NegMuOff, 1U, 8U, 1U);
                        eng_.BarrierV();
                        eng_.VaddBlk0(p1AuxOff, inOff, p1NegMuBlkOff, 128U);
                        eng_.BarrierV();
                        if (ti + 2ULL < numTiles1) {
                            RawEngine::SetSlotFlag<HardEvent::V_MTE2>(slot);
                        }
                        // Step 3: Square + ultra-fast 4-op VcgaddReduceBlock (ZERO 16-barrier Strided17 for ssk!)
                        eng_.Vmul(p1AuxOff, p1AuxOff, p1AuxOff, 128U);
                        eng_.BarrierV();
                        eng_.VcgaddReduceBlock(redAOff + (blkIdx << 5), p1AuxOff, pairScrOff, 8192U);
                        eng_.BarrierV();
                        tileCnt[blkIdx] = 8192U;
                        ++blkIdx;
                    } else {
                        const uint8_t rep = static_cast<uint8_t>((cnt + 63U) >> 6);
                        eng_.NumpyPairwiseBlockToRed<false>(curS1Off, inOff, p1Str0Off, pairScrOff, cnt);
                        SetFlag<HardEvent::V_S>(EVENT_ID1);
                        WaitFlag<HardEvent::V_S>(EVENT_ID1);
                        const float s1 = eng_.UbLoadF32(curS1Off, 0U);
                        const float muK = s1 / static_cast<float>(static_cast<int32_t>(cnt));
                        eng_.Vadds(p1AuxOff, inOff, -muK, rep);
                        eng_.BarrierV();
                        eng_.Vmul(p1AuxOff, p1AuxOff, p1AuxOff, rep);
                        eng_.BarrierV();
                        eng_.VcgaddReduceBlock(redAOff + (blkIdx << 5), p1AuxOff, pairScrOff, cnt);
                        eng_.BarrierV();
                        tileCnt[blkIdx] = cnt;
                        ++blkIdx;
                    }
                }

                SetFlag<HardEvent::V_S>(EVENT_ID2);
                WaitFlag<HardEvent::V_S>(EVENT_ID2);
                for (uint32_t bi = 0U; bi < blkIdx; ++bi) {
                    sumX += eng_.UbLoadF32Fast(redS1Off, bi << 3);
                }
                mean = pow2M ? (sumX * invM) : (sumX / mFloat);
                const TwoFloat dfMean{mean, 0.0f};
                if (!overflowed64) {
                    float sumSq = 0.0f;
                    for (uint32_t bi = 0U; bi < blkIdx; ++bi) {
                        const float s1 = eng_.UbLoadF32Fast(redS1Off, bi << 3);
                        const float ssk = eng_.UbLoadF32Fast(redAOff, bi << 3);
                        const uint32_t cBi = tileCnt[bi];
                        const float muBi = (cBi == 8192U) ? (s1 * (1.0f / 8192.0f)) : (s1 / static_cast<float>(static_cast<int32_t>(cBi)));
                        const TwoFloat dk = DfSub({muBi, 0.0f}, dfMean);
                        const TwoFloat tss = DfAdd({ssk, 0.0f},
                            DfMul(DfFromInt64(static_cast<int64_t>(cBi)), DfMul(dk, dk)));
                        sumSq += tss.hi;
                    }
                    var = pow2M ? (sumSq * invM) : (sumSq / mFloat);
                } else {
                    for (uint32_t bi = 0U; bi < blkIdx; ++bi) {
                        const float s1 = eng_.UbLoadF32Fast(redS1Off, bi << 3);
                        const float ssk = eng_.UbLoadF32Fast(redAOff, bi << 3);
                        const uint32_t cBi = tileCnt[bi];
                        const float muBi = (cBi == 8192U) ? (s1 * (1.0f / 8192.0f)) : (s1 / static_cast<float>(static_cast<int32_t>(cBi)));
                        const TwoFloat dfC = DfFromInt64(static_cast<int64_t>(cBi));
                        const TwoFloat dfMu{muBi, 0.0f};
                        dfSumSS = DfAdd(dfSumSS, {ssk, 0.0f});
                        dfSumNC = DfAdd(dfSumNC, dfC);
                        dfSumNCMu = DfAdd(dfSumNCMu, DfMul(dfC, dfMu));
                        dfSumNCMu2 = DfAdd(dfSumNCMu2, DfMul(dfC, DfMul(dfMu, dfMu)));
                    }
                    const TwoFloat df2M = DfAdd(dfMean, dfMean);
                    const TwoFloat corr = DfAdd(DfSub(dfSumNCMu2, DfMul(df2M, dfSumNCMu)),
                        DfMul(dfSumNC, DfMul(dfMean, dfMean)));
                    const TwoFloat totSS = DfAdd(dfSumSS, corr);
                    var = pow2M ? (totSS.hi * invM) : (totSS.hi / mFloat);
                }
                if (var < 0.0f) {
                    var = 0.0f;
                }
            }

            const float rstd = eng_.ComputeExactRstd(redS1Off, var, eps);
            eng_.UbStoreStat<T>(moutOff, batchCount, mean);
            eng_.UbStoreStat<T>(routOff, batchCount, rstd);
            ++batchCount;

            if (gi + 1ULL == myG) {
                SetFlag<HardEvent::S_MTE3>(EVENT_ID3);
                WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
                eng_.Store1DStats<T>(reinterpret_cast<__gm__ T*>(meanAddr), gStart + batchStart, moutOff, batchCount);
                eng_.Store1DStats<T>(reinterpret_cast<__gm__ T*>(rstdAddr), gStart + batchStart, routOff, batchCount);
                batchCount = 0U;
            }

            // ---- PASS 2: 3-Stage Overlapped MTE2 || V (negSilu) || MTE3 ----
            SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);

            {
                const uint32_t cnt0 = (M < tile) ? static_cast<uint32_t>(M) : tile;
                if (alignedM || (numTiles > 1ULL)) {
                    eng_.Load1DAligned<T>(in0, selfGm, gOff, cnt0);
                } else {
                    eng_.Load1D<T>(in0, selfGm, gOff, cnt0);
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }

            uint32_t panelBase = 0U;
            if (Cpg > PANEL_C || cachedCStart != c0) {
                const uint32_t pCnt0 = (Cpg < PANEL_C) ? Cpg : PANEL_C;
                eng_.LoadParamsSlice<T>(gF32Off, bF32Off, scF32Off, auxOff, gammaGm, betaGm, scaleGm, c0, pCnt0, perCh, silu);
                scalarSc = eng_.UbLoadF32(scF32Off, 0U);
                cachedCStart = (Cpg <= PANEL_C) ? c0 : 0xFFFFFFFFU;
            }

            uint32_t curC = 0U;
            uint64_t curOff = 0ULL;
            for (uint64_t ti = 0ULL; ti < numTiles; ++ti) {
                const uint32_t slot = static_cast<uint32_t>(ti & 1ULL);
                const uint32_t inOff = (slot == 0U) ? in0 : in1;
                const uint32_t outOff = (slot == 0U) ? out0 : out1;
                const uint64_t pos = ti * static_cast<uint64_t>(tile);
                const uint32_t cnt = (M - pos < tile) ? static_cast<uint32_t>(M - pos) : tile;
                const uint8_t rep = static_cast<uint8_t>((cnt + 63U) >> 6);

                RawEngine::WaitSlotFlag<HardEvent::MTE2_V>(slot);

                const uint64_t remElemsInPanel = static_cast<uint64_t>(panelBase + PANEL_C - curC) * S - curOff;
                const bool crossesPanel = (Cpg > PANEL_C) && (static_cast<uint64_t>(cnt) > remElemsInPanel);

                if (ti + 1ULL < numTiles && !crossesPanel) {
                    const uint32_t nextSlot = slot ^ 1U;
                    const uint32_t nextInOff = (nextSlot == 0U) ? in0 : in1;
                    if (ti >= 1ULL) {
                        RawEngine::WaitSlotFlag<HardEvent::V_MTE2>(nextSlot);
                    }
                    const uint64_t nextPos = pos + tile;
                    const uint32_t nextCnt = (M - nextPos < tile) ? static_cast<uint32_t>(M - nextPos) : tile;
                    if (alignedM || (ti + 2ULL < numTiles)) {
                        eng_.Load1DAligned<T>(nextInOff, selfGm, gOff + nextPos, nextCnt);
                    } else {
                        eng_.Load1D<T>(nextInOff, selfGm, gOff + nextPos, nextCnt);
                    }
                    RawEngine::SetSlotFlag<HardEvent::MTE2_V>(nextSlot);
                }

                if constexpr (sizeof(T) == 2) {
                    eng_.VconvF16ToF32(xOff, inOff, rep);
                    eng_.BarrierV();
                    if (!crossesPanel && (ti + 2ULL < numTiles)) {
                        RawEngine::SetSlotFlag<HardEvent::V_MTE2>(slot);
                    }
                    eng_.Vadds(xOff, xOff, -mean, rep);
                } else {
                    eng_.Vadds(xOff, inOff, -mean, rep);
                    if (!crossesPanel && (ti + 2ULL < numTiles)) {
                        RawEngine::SetSlotFlag<HardEvent::V_MTE2>(slot);
                    }
                }
                eng_.BarrierV();

                if (ti >= 2ULL) {
                    RawEngine::WaitSlotFlag<HardEvent::MTE3_V>(slot);
                }

                if (!crossesPanel) {
                    const bool okSEq1 = sEq1 && (((curC - panelBase) & 7U) == 0U);
                    eng_.ApplyExactNormSiluQuantChunk(xOff, auxOff, outOff,
                        gF32Off, bF32Off, scF32Off, panelBase, cnt, curC, curOff,
                        S, Cpg, rstd, scalarSc, silu, perCh, okSEq1);
                } else {
                    uint32_t subPos = 0U;
                    while (subPos < cnt) {
                        if (curC < panelBase || curC >= panelBase + PANEL_C) {
                            SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
                            WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
                            panelBase = curC;
                            const uint32_t pCnt = (Cpg - panelBase < PANEL_C) ? (Cpg - panelBase) : PANEL_C;
                            eng_.LoadParamsSlice<T>(gF32Off, bF32Off, scF32Off, auxOff, gammaGm, betaGm, scaleGm,
                                c0 + panelBase, pCnt, perCh, silu);
                            scalarSc = eng_.UbLoadF32(scF32Off, 0U);
                        }
                        const uint64_t avail = static_cast<uint64_t>(panelBase + PANEL_C - curC) * S - curOff;
                        const uint32_t subLen = (avail < static_cast<uint64_t>(cnt - subPos))
                            ? static_cast<uint32_t>(avail) : (cnt - subPos);
                        const bool okSEq1 = sEq1 && ((subPos & 7U) == 0U);
                        eng_.ApplyExactNormSiluQuantChunk(xOff + subPos * 4U, auxOff, outOff + subPos,
                            gF32Off, bF32Off, scF32Off, panelBase, subLen, curC, curOff,
                            S, Cpg, rstd, scalarSc, silu, perCh, okSEq1);
                        subPos += subLen;
                    }
                    if (ti + 1ULL < numTiles) {
                        const uint32_t nextSlot = slot ^ 1U;
                        const uint32_t nextInOff = (nextSlot == 0U) ? in0 : in1;
                        if (ti >= 1ULL) {
                            RawEngine::WaitSlotFlag<HardEvent::V_MTE2>(nextSlot);
                        }
                        const uint64_t nextPos = pos + tile;
                        const uint32_t nextCnt = (M - nextPos < tile) ? static_cast<uint32_t>(M - nextPos) : tile;
                        if (alignedM || (ti + 2ULL < numTiles)) {
                            eng_.Load1DAligned<T>(nextInOff, selfGm, gOff + nextPos, nextCnt);
                        } else {
                            eng_.Load1D<T>(nextInOff, selfGm, gOff + nextPos, nextCnt);
                        }
                        RawEngine::SetSlotFlag<HardEvent::MTE2_V>(nextSlot);
                    }
                    if (ti + 2ULL < numTiles) {
                        RawEngine::SetSlotFlag<HardEvent::V_MTE2>(slot);
                    }
                }

                RawEngine::SetSlotFlag<HardEvent::V_MTE3>(slot);
                RawEngine::WaitSlotFlag<HardEvent::V_MTE3>(slot);
                if (alignedM || (ti + 1ULL < numTiles)) {
                    eng_.Store1DS8Aligned(outGm, gOff + pos, outOff, cnt);
                } else {
                    eng_.Store1DS8(outGm, gOff + pos, outOff, cnt);
                }
                RawEngine::SetSlotFlag<HardEvent::MTE3_V>(slot);
            }

            if (numTiles >= 1ULL) {
                RawEngine::WaitSlotFlag<HardEvent::MTE3_V>(static_cast<uint32_t>((numTiles - 1ULL) & 1ULL));
            }
            if (numTiles >= 2ULL) {
                RawEngine::WaitSlotFlag<HardEvent::MTE3_V>(static_cast<uint32_t>((numTiles - 2ULL) & 1ULL));
            }
            if (gi + 1ULL < myG) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
            }

            if (batchCount == MAX_STATS_BATCH) {
                SetFlag<HardEvent::S_MTE3>(EVENT_ID3);
                WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
                eng_.Store1DStats<T>(reinterpret_cast<__gm__ T*>(meanAddr), gStart + batchStart, moutOff, batchCount);
                eng_.Store1DStats<T>(reinterpret_cast<__gm__ T*>(rstdAddr), gStart + batchStart, routOff, batchCount);
                SetFlag<HardEvent::MTE3_S>(EVENT_ID3);
                WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
                batchStart += batchCount;
                batchCount = 0U;
            }
        }

        if (batchCount > 0U) {
            SetFlag<HardEvent::S_MTE3>(EVENT_ID3);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
            eng_.Store1DStats<T>(reinterpret_cast<__gm__ T*>(meanAddr), gStart + batchStart, moutOff, batchCount);
            eng_.Store1DStats<T>(reinterpret_cast<__gm__ T*>(rstdAddr), gStart + batchStart, routOff, batchCount);
        }
    }

private:
    RawEngine eng_;
};

// ============================================================================
// KEY 4: Pad2DResidentKernel (Tiny FP16 1 < S < 64 non-8-aligned, Cpg*S_al <= 4096)
// Double-Buffered 2D Pad + Zero-V_S On-Vector Stats + Universal Vbrcb + 1-Op Strided S8 + Overlapped Stats!
// ============================================================================
template <typename T>
class Pad2DResidentKernel {
public:
    __aicore__ GNSQ_NOALIAS inline void Run(
        GM_ADDR selfAddr, GM_ADDR gammaAddr, GM_ADDR betaAddr, GM_ADDR scaleAddr,
        GM_ADDR outAddr, GM_ADDR meanAddr, GM_ADDR rstdAddr, TilingPtr t)
    {
        uint64_t gStart = 0ULL;
        uint64_t myG = 0ULL;
        ComputeCoreWork(t->groupCount, t->usedCores, t->groupGran, t->baseUnits, t->remUnits, gStart, myG);
        if (myG == 0ULL) {
            return;
        }
        eng_.InitUb(static_cast<uint32_t>(t->ubSize256) << 8);
        eng_.InitVecState();

        const uint32_t M = static_cast<uint32_t>(t->groupElements);
        const uint32_t S = static_cast<uint32_t>(t->spatial);
        const uint32_t sAl = t->tileElems;
        const uint32_t G = t->groupsPerBatch;
        const uint32_t Cpg = t->channelsPerGroup;
        const uint32_t flags = t->flags;
        const bool silu = (flags & GNSQ_FLAG_SILU) != 0U;
        const bool perCh = (flags & GNSQ_FLAG_PER_CH_SC) != 0U;
        const bool pow2M = (flags & GNSQ_FLAG_POW2_M) != 0U;
        const bool pow2G = (flags & GNSQ_FLAG_POW2_G) != 0U;
        const float invM = Pow2InvF32(M);
        const float eps = t->epsilon;

        const __gm__ T* selfGm = reinterpret_cast<const __gm__ T*>(selfAddr);
        const __gm__ T* gammaGm = reinterpret_cast<const __gm__ T*>(gammaAddr);
        const __gm__ T* betaGm = reinterpret_cast<const __gm__ T*>(betaAddr);
        const __gm__ float* scaleGm = reinterpret_cast<const __gm__ float*>(scaleAddr);
        __gm__ int8_t* outGm = reinterpret_cast<__gm__ int8_t*>(outAddr);

        const uint32_t paddedM = Cpg * sAl;
        const uint8_t repPad = static_cast<uint8_t>((paddedM + 63U) >> 6);
        const uint32_t s8RowBytes = AlignUpU32(S, 32U);
        const uint32_t rowBlkStride = sAl >> 3; // in {2, 4, 6, 8}

        constexpr uint32_t X_OFF        = 0U;      // 16,384 B
        constexpr uint32_t AUX_OFF      = 16640U;  // 20,480 B (supports Vbrcb padding +7*64*4 = 1792B!)
        constexpr uint32_t IN0_OFF      = 37376U;  //  8,192 B (FP16 paddedM <= 4096)
        constexpr uint32_t IN1_OFF      = 45568U;  //  8,192 B
        constexpr uint32_t OUT0_OFF     = 53760U;  // 16,384 B
        constexpr uint32_t OUT1_OFF     = 70144U;  // 16,384 B
        constexpr uint32_t G_OFF        = 86528U;  // 16,384 B
        constexpr uint32_t B_OFF        = 102912U; // 16,384 B
        constexpr uint32_t SC_OFF       = 119296U; // 16,384 B
        constexpr uint32_t RAW_P_OFF    = 135680U; // 16,640 B
        constexpr uint32_t RED_OFF      = 152320U; //  1,024 B (+0: sum, +256: mean, +512: nmean, +768: rstd)
        constexpr uint32_t VEC_CONST    = 153344U; //  1,024 B (+0: 1.0f, +256: mFlt, +512: brcbBlk)
        constexpr uint32_t MOUT_OFF     = 154368U; //  4,096 B
        constexpr uint32_t ROUT_OFF     = 158464U; //  4,096 B
        constexpr uint32_t VCG_SCR_OFF  = 162560U; //  4,608 B (End = 167,168 B << 186,368 B!)
        constexpr uint32_t RED_MEAN_OFF = RED_OFF + 256U;
        constexpr uint32_t RED_NMEAN_OFF= RED_OFF + 512U;
        constexpr uint32_t RED_RSTD_OFF = RED_OFF + 768U;
        constexpr uint32_t ONE_BLK_OFF  = VEC_CONST + 0U;
        constexpr uint32_t MFLT_BLK_OFF = VEC_CONST + 256U;
        constexpr uint32_t BRCB_BLK_OFF = VEC_CONST + 512U;
        constexpr uint32_t MAX_STATS_BATCH = (sizeof(T) == 2) ? 2048U : 1024U;

        const uint32_t C = G * Cpg;
        const uint32_t g0Mod = ModG(gStart, G, pow2G);
        const bool cacheMySlice = (myG > 1ULL) && (static_cast<uint64_t>(g0Mod) + myG <= static_cast<uint64_t>(G)) &&
            (static_cast<uint32_t>(myG) * Cpg <= 4096U);
        const bool cacheAllC = !cacheMySlice && (C <= 4096U) && (myG > 1ULL) && (myG * 4ULL >= static_cast<uint64_t>(G));
        const bool cacheParams = cacheMySlice || cacheAllC;
        const uint32_t cacheStartC = cacheMySlice ? (g0Mod * Cpg) : 0U;
        const uint32_t cacheCnt = cacheMySlice ? (static_cast<uint32_t>(myG) * Cpg) : C;
        const bool canVbrcb = (!cacheParams || ((Cpg & 7U) == 0U)) && ((((Cpg + 7U) & ~7U) * sAl) <= 5120U);

        // Kick off first 2D-pad load immediately!
        eng_.Load2DPadZero<T>(IN0_OFF, selfGm, gStart * static_cast<uint64_t>(M), Cpg, S, sAl);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        uint32_t cachedCStart = 0xFFFFFFFFU;
        float scalarSc = 1.0f;
        bool paramsPending = false;
        uint32_t pendingPCnt = 0U;
        if (cacheParams) {
            if (canVbrcb) {
                eng_.IssueLoadParamsDma<T, false>(G_OFF, B_OFF, SC_OFF, RAW_P_OFF, gammaGm, betaGm, scaleGm, cacheStartC, cacheCnt, perCh, silu);
            } else {
                eng_.IssueLoadParamsDma<T, true>(G_OFF, B_OFF, SC_OFF, RAW_P_OFF, gammaGm, betaGm, scaleGm, cacheStartC, cacheCnt, perCh, silu);
            }
            cachedCStart = cacheStartC;
            pendingPCnt = cacheCnt;
            paramsPending = true;
        } else {
            const uint32_t c0 = g0Mod * Cpg;
            if (canVbrcb) {
                eng_.IssueLoadParamsDma<T, false>(G_OFF, B_OFF, SC_OFF, RAW_P_OFF, gammaGm, betaGm, scaleGm, c0, Cpg, perCh, silu);
            } else {
                eng_.IssueLoadParamsDma<T, true>(G_OFF, B_OFF, SC_OFF, RAW_P_OFF, gammaGm, betaGm, scaleGm, c0, Cpg, perCh, silu);
            }
            cachedCStart = c0;
            pendingPCnt = Cpg;
            paramsPending = true;
        }

        eng_.Vdup(ONE_BLK_OFF, 1.0f, 1U);
        if (!pow2M) {
            eng_.Vdup(MFLT_BLK_OFF, static_cast<float>(static_cast<int32_t>(M)), 1U);
        }

        uint32_t batchStart = 0U;
        uint32_t batchCount = 0U;
        uint32_t curGMod = g0Mod;

        for (uint64_t gi = 0ULL; gi < myG; ++gi) {
            const uint32_t slot = static_cast<uint32_t>(gi & 1ULL);
            const uint32_t inOff = (slot == 0U) ? IN0_OFF : IN1_OFF;
            const uint32_t outOff = (slot == 0U) ? OUT0_OFF : OUT1_OFF;
            const uint64_t g = gStart + gi;
            const uint64_t gOff = g * static_cast<uint64_t>(M);
            const uint32_t c0 = curGMod * Cpg;

            RawEngine::WaitSlotFlag<HardEvent::MTE2_V>(slot);
            if (gi + 1ULL < myG) {
                const uint32_t nextSlot = slot ^ 1U;
                const uint32_t nextInOff = (nextSlot == 0U) ? IN0_OFF : IN1_OFF;
                if (gi >= 1ULL) {
                    RawEngine::WaitSlotFlag<HardEvent::V_MTE2>(nextSlot);
                }
                eng_.Load2DPadZero<T>(nextInOff, selfGm, (g + 1ULL) * static_cast<uint64_t>(M), Cpg, S, sAl);
                RawEngine::SetSlotFlag<HardEvent::MTE2_V>(nextSlot);
            }

            if (!cacheParams && cachedCStart != c0) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
                if (canVbrcb) {
                    eng_.IssueLoadParamsDma<T, false>(G_OFF, B_OFF, SC_OFF, RAW_P_OFF, gammaGm, betaGm, scaleGm, c0, Cpg, perCh, silu);
                } else {
                    eng_.IssueLoadParamsDma<T, true>(G_OFF, B_OFF, SC_OFF, RAW_P_OFF, gammaGm, betaGm, scaleGm, c0, Cpg, perCh, silu);
                }
                cachedCStart = c0;
                pendingPCnt = Cpg;
                paramsPending = true;
            }

            if constexpr (sizeof(T) == 2) {
                eng_.VconvF16ToF32(X_OFF, inOff, repPad);
            } else {
                eng_.Vadds(X_OFF, inOff, 0.0f, repPad);
            }
            eng_.BarrierV();
            if (gi + 2ULL < myG) {
                RawEngine::SetSlotFlag<HardEvent::V_MTE2>(slot);
            }

            // Pure On-Vector Pass 1A -> mean & -mean (ZERO V_S!)
            eng_.VcgaddReduceBlock(RED_OFF, X_OFF, VCG_SCR_OFF, paddedM);
            eng_.BarrierV();
            eng_.SetNormMaskF32(1U);
            if (pow2M) {
                eng_.Vmuls(RED_MEAN_OFF, RED_OFF, invM, 1U);
            } else {
                eng_.VdivBlk0(RED_MEAN_OFF, RED_OFF, MFLT_BLK_OFF, 1U);
            }
            eng_.BarrierV();
            eng_.Vmuls(RED_NMEAN_OFF, RED_MEAN_OFF, -1.0f, 1U);
            eng_.RestoreFullMask();
            eng_.BarrierV();
            eng_.VbrcbF32(BRCB_BLK_OFF, RED_NMEAN_OFF, 1U, 8U, 1U);
            eng_.BarrierV();

            // Center ONLY valid lanes [0..S-1] per row -> padded tail [S..sAl-1] stays 0.0f (ZERO tail re-zero loop!!)
            eng_.SetNormMaskF32(S);
            {
                uint32_t remRows = Cpg;
                uint32_t curOff = X_OFF;
                while (remRows > 0U) {
                    const uint32_t take = (remRows > 255U) ? 255U : remRows;
#if GNSQ_NPU
                    vadd(RawEngine::UbPtr<float>(curOff), RawEngine::UbPtr<float>(curOff),
                        RawEngine::UbPtr<float>(BRCB_BLK_OFF), static_cast<uint8_t>(take),
                        1, 1, 0, static_cast<uint16_t>(rowBlkStride), static_cast<uint16_t>(rowBlkStride), 0);
#else
                    Add<float, false>(eng_.CpuLocal<float>(curOff), eng_.CpuLocal<float>(curOff),
                        eng_.CpuLocal<float>(BRCB_BLK_OFF), MASK_PLACEHOLDER, static_cast<uint8_t>(take),
                        BinaryRepeatParams(1, 1, 0, static_cast<uint8_t>(rowBlkStride), static_cast<uint8_t>(rowBlkStride), 0));
#endif
                    curOff += take * sAl * 4U;
                    remRows -= take;
                }
            }
            eng_.RestoreFullMask();
            eng_.BarrierV();

            // Pure On-Vector Pass 1B -> sumSq, var, rstd (ZERO V_S, ZERO S_V, ZERO ExactRstd!)
            eng_.Vmul(AUX_OFF, X_OFF, X_OFF, repPad);
            eng_.BarrierV();
            eng_.VcgaddReduceBlock(RED_OFF, AUX_OFF, VCG_SCR_OFF, paddedM);
            eng_.BarrierV();
            eng_.ComputeOnVecRstdBatch(RED_RSTD_OFF, RED_OFF, ONE_BLK_OFF, MFLT_BLK_OFF, 1U, pow2M, invM, eps);
            eng_.BarrierV();
            eng_.VbrcbF32(BRCB_BLK_OFF, RED_RSTD_OFF, 1U, 8U, 1U);

            // Overlapped Store1DStats BEFORE Pass 2!
            if (myG == 1ULL) {
                eng_.SetNormMaskF32(1U);
                if constexpr (sizeof(T) == 2) {
                    eng_.VconvF32ToF16(MOUT_OFF, RED_MEAN_OFF, 1U);
                    eng_.VconvF32ToF16(ROUT_OFF, RED_RSTD_OFF, 1U);
                } else {
                    eng_.Vadds(MOUT_OFF, RED_MEAN_OFF, 0.0f, 1U);
                    eng_.Vadds(ROUT_OFF, RED_RSTD_OFF, 0.0f, 1U);
                }
                eng_.RestoreFullMask();
                SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
                eng_.Store1DStats<T>(reinterpret_cast<__gm__ T*>(meanAddr), gStart, MOUT_OFF, 1U);
                eng_.Store1DStats<T>(reinterpret_cast<__gm__ T*>(rstdAddr), gStart, ROUT_OFF, 1U);
            } else {
                SetFlag<HardEvent::V_S>(EVENT_ID2);
                WaitFlag<HardEvent::V_S>(EVENT_ID2);
                eng_.UbStoreStat<T>(MOUT_OFF, batchCount, eng_.UbLoadF32Fast(RED_MEAN_OFF, 0U));
                eng_.UbStoreStat<T>(ROUT_OFF, batchCount, eng_.UbLoadF32Fast(RED_RSTD_OFF, 0U));
                ++batchCount;
                if (gi + 1ULL == myG) {
                    SetFlag<HardEvent::S_MTE3>(EVENT_ID3);
                    WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
                    eng_.Store1DStats<T>(reinterpret_cast<__gm__ T*>(meanAddr), gStart + batchStart, MOUT_OFF, batchCount);
                    eng_.Store1DStats<T>(reinterpret_cast<__gm__ T*>(rstdAddr), gStart + batchStart, ROUT_OFF, batchCount);
                    batchCount = 0U;
                }
            }

            if (paramsPending) {
                if (canVbrcb) {
                    eng_.FinishLoadParams<T, false>(G_OFF, B_OFF, SC_OFF, RAW_P_OFF, pendingPCnt, perCh, silu);
                } else {
                    eng_.FinishLoadParams<T, true>(G_OFF, B_OFF, SC_OFF, RAW_P_OFF, pendingPCnt, perCh, silu);
                    scalarSc = eng_.UbLoadF32Fast(SC_OFF, 0U);
                }
                paramsPending = false;
            } else {
                eng_.BarrierV();
            }

            eng_.VmulBlk0(X_OFF, X_OFF, BRCB_BLK_OFF, repPad);
            eng_.BarrierV();

            const uint32_t cBase = cacheParams ? (c0 - cacheStartC) : 0U;
            if (canVbrcb) {
                const uint32_t k = sAl >> 3;
                const uint8_t repB = static_cast<uint8_t>((Cpg + 7U) >> 3);
                const uint16_t bStr = static_cast<uint16_t>(k);
                const uint16_t rStr = static_cast<uint16_t>(k << 3);
                const uint32_t pByte = cBase << 2;
                for (uint32_t sub = 0U; sub < k; ++sub) {
                    eng_.VbrcbF32(AUX_OFF + (sub << 5), G_OFF + pByte, bStr, rStr, repB);
                }
                eng_.BarrierV();
                eng_.Vmul(X_OFF, X_OFF, AUX_OFF, repPad);
                eng_.BarrierV();
                for (uint32_t sub = 0U; sub < k; ++sub) {
                    eng_.VbrcbF32(AUX_OFF + (sub << 5), B_OFF + pByte, bStr, rStr, repB);
                }
                eng_.BarrierV();
                eng_.Vadd(X_OFF, X_OFF, AUX_OFF, repPad);
                eng_.BarrierV();
                if (silu) {
                    eng_.Vexp(AUX_OFF, X_OFF, repPad);
                    eng_.BarrierV();
                    eng_.Vadds(AUX_OFF, AUX_OFF, 1.0f, repPad);
                    eng_.BarrierV();
                    eng_.Vdiv(X_OFF, X_OFF, AUX_OFF, repPad);
                    eng_.BarrierV();
                }
                if (!perCh) {
                    eng_.VbrcbF32(AUX_OFF, SC_OFF, 1U, 8U, 1U);
                    eng_.BarrierV();
                    eng_.VdivBlk0(X_OFF, X_OFF, AUX_OFF, repPad);
                } else {
                    for (uint32_t sub = 0U; sub < k; ++sub) {
                        eng_.VbrcbF32(AUX_OFF + (sub << 5), SC_OFF + pByte, bStr, rStr, repB);
                    }
                    eng_.BarrierV();
                    eng_.Vdiv(X_OFF, X_OFF, AUX_OFF, repPad);
                }
            } else {
                eng_.SetNormMaskF32(S);
                for (uint32_t c = 0U; c < Cpg; ++c) {
                    eng_.Vmuls(X_OFF + c * sAl * 4U, X_OFF + c * sAl * 4U, eng_.UbLoadF32Fast(G_OFF, cBase + c), 1U);
                }
                eng_.BarrierV();
                for (uint32_t c = 0U; c < Cpg; ++c) {
                    eng_.Vadds(X_OFF + c * sAl * 4U, X_OFF + c * sAl * 4U, eng_.UbLoadF32Fast(B_OFF, cBase + c), 1U);
                }
                eng_.RestoreFullMask();
                eng_.BarrierV();
                if (silu) {
                    eng_.Vexp(AUX_OFF, X_OFF, repPad);
                    eng_.BarrierV();
                    eng_.Vadds(AUX_OFF, AUX_OFF, 1.0f, repPad);
                    eng_.BarrierV();
                    eng_.Vdiv(X_OFF, X_OFF, AUX_OFF, repPad);
                    eng_.BarrierV();
                }
                if (!perCh) {
                    eng_.Vdup(AUX_OFF, scalarSc, 1U);
                    eng_.BarrierV();
                    eng_.VdivBlk0(X_OFF, X_OFF, AUX_OFF, repPad);
                } else {
                    eng_.SetNormMaskF32(S);
                    for (uint32_t c = 0U; c < Cpg; ++c) {
                        eng_.Vdup(AUX_OFF + c * sAl * 4U, eng_.UbLoadF32Fast(SC_OFF, cBase + c), 1U);
                    }
                    eng_.RestoreFullMask();
                    eng_.BarrierV();
                    eng_.Vdiv(X_OFF, X_OFF, AUX_OFF, repPad);
                }
            }
            eng_.BarrierV();

            if (gi >= 2ULL) {
                RawEngine::WaitSlotFlag<HardEvent::MTE3_V>(slot);
            }
            if (sAl == s8RowBytes) {
                eng_.QuantF32ToS8(outOff, X_OFF, AUX_OFF, paddedM);
            } else {
                const uint8_t rep128Pad = static_cast<uint8_t>((paddedM + 127U) >> 7);
#if GNSQ_NPU
                vconv_f322s16r(RawEngine::UbPtr<int16_t>(AUX_OFF), RawEngine::UbPtr<float>(X_OFF), repPad, 1, 1, 4, 8);
                eng_.BarrierV();
                vconv_s162f16r(RawEngine::UbPtr<half>(X_OFF), RawEngine::UbPtr<int16_t>(AUX_OFF), rep128Pad, 1, 1, 8, 8);
                eng_.BarrierV();
#else
                Cast<int16_t, float, false>(eng_.CpuLocal<int16_t>(AUX_OFF), eng_.CpuLocal<float>(X_OFF), RoundMode::CAST_RINT,
                    MASK_PLACEHOLDER, repPad, UnaryRepeatParams(1, 1, 4, 8));
                eng_.BarrierV();
                SetMaskNorm();
                SetVectorMask<half, MaskMode::NORMAL>(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
                Cast<half, int16_t, false>(eng_.CpuLocal<half>(X_OFF), eng_.CpuLocal<int16_t>(AUX_OFF), RoundMode::CAST_RINT,
                    MASK_PLACEHOLDER, rep128Pad, UnaryRepeatParams(1, 1, 8, 8));
                SetVectorMask<float, MaskMode::NORMAL>(0ULL, 0xFFFFFFFFFFFFFFFFULL);
                eng_.BarrierV();
#endif
                // 1-instruction strided FP16->S8 conversion across ALL Cpg rows (sAl=16 -> 1:1, sAl=48 -> 2:3)!
                eng_.VconvF16ToS8Rows(outOff, X_OFF, Cpg, sAl,
                    static_cast<uint16_t>(s8RowBytes >> 5), static_cast<uint16_t>((sAl * 2U) >> 5));
            }
            RawEngine::SetSlotFlag<HardEvent::V_MTE3>(slot);
            RawEngine::WaitSlotFlag<HardEvent::V_MTE3>(slot);
            eng_.Store2DS8Packed(outGm, gOff, outOff, Cpg, S, s8RowBytes);
            if (gi + 2ULL < myG) {
                RawEngine::SetSlotFlag<HardEvent::MTE3_V>(slot);
            }

            if (batchCount == MAX_STATS_BATCH) {
                SetFlag<HardEvent::S_MTE3>(EVENT_ID3);
                WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
                eng_.Store1DStats<T>(reinterpret_cast<__gm__ T*>(meanAddr), gStart + batchStart, MOUT_OFF, batchCount);
                eng_.Store1DStats<T>(reinterpret_cast<__gm__ T*>(rstdAddr), gStart + batchStart, ROUT_OFF, batchCount);
                SetFlag<HardEvent::MTE3_S>(EVENT_ID3);
                WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
                batchStart += batchCount;
                batchCount = 0U;
            }
            ++curGMod;
            if (curGMod == G) {
                curGMod = 0U;
            }
        }
    }

private:
    RawEngine eng_;
};

// ============================================================================
// KEY 5: UniversalStreamKernel (Small UB < 160KB fallback down to 16KB!)
// 100% Exact NumPy 8192-block pairwise sumX & centered sumSq + bit-exact negSilu!
// ============================================================================
template <typename T>
class UniversalStreamKernel {
public:
    template <bool centered>
    __aicore__ GNSQ_NOALIAS inline float PairwiseBlockStream(
        const __gm__ T* selfGm, uint64_t startOff, uint32_t blockCount, float mean,
        uint32_t xOff, uint32_t auxOff, uint32_t inOff, uint32_t redOff, uint32_t tile)
    {
        int32_t pending[8];
        float leftSums[8];
        bool leftDone[8];
        int32_t depth = 0;
        uint32_t count = blockCount;
        uint64_t offset = startOff;
        float sum = 0.0f;
        const bool canVecPairwise = (tile >= 768U);
        while (true) {
            while (count > tile || (!canVecPairwise && count > 128U)) {
                const uint32_t leftCount = (count >> 1) & ~7U;
                pending[depth] = static_cast<int32_t>(count - leftCount);
                leftDone[depth] = false;
                ++depth;
                count = leftCount;
            }
            const uint8_t rep = static_cast<uint8_t>((count + 63U) >> 6);
            eng_.Load1D<T>(inOff, selfGm, offset, count);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            if constexpr (sizeof(T) == 2) {
                eng_.VconvF16ToF32(xOff, inOff, rep);
            } else {
                eng_.Vadds(xOff, inOff, 0.0f, rep);
            }
            eng_.BarrierV();
            if constexpr (centered) {
                eng_.Vadds(xOff, xOff, -mean, rep);
                eng_.BarrierV();
                eng_.Vmul(xOff, xOff, xOff, rep);
                eng_.BarrierV();
            }
            bool isUniform = canVecPairwise && (count >= 8U && ((count & 7U) == 0U));
            uint32_t leaf = count;
            uint32_t nLeaves = 1U;
            while (isUniform && leaf > 128U) {
                if ((leaf & 15U) != 0U) {
                    isUniform = false;
                } else {
                    leaf >>= 1;
                    nLeaves <<= 1;
                }
            }
            if (isUniform) {
                eng_.NumpyPairwiseUniformToRed(redOff, xOff, auxOff, leaf, nLeaves);
                SetFlag<HardEvent::V_S>(EVENT_ID1);
                WaitFlag<HardEvent::V_S>(EVENT_ID1);
                sum = eng_.UbLoadF32(redOff, 0U);
            } else {
                SetFlag<HardEvent::V_S>(EVENT_ID1);
                WaitFlag<HardEvent::V_S>(EVENT_ID1);
                sum = eng_.NumpyPairwiseScalarUb(xOff, count);
            }
            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);

            offset += count;
            while (depth > 0 && leftDone[depth - 1]) {
                --depth;
                sum = leftSums[depth] + sum;
            }
            if (depth == 0) {
                return sum;
            }
            leftSums[depth - 1] = sum;
            leftDone[depth - 1] = true;
            count = static_cast<uint32_t>(pending[depth - 1]);
        }
    }

    __aicore__ GNSQ_NOALIAS inline void Run(
        GM_ADDR selfAddr, GM_ADDR gammaAddr, GM_ADDR betaAddr, GM_ADDR scaleAddr,
        GM_ADDR outAddr, GM_ADDR meanAddr, GM_ADDR rstdAddr, TilingPtr t)
    {
        uint64_t gStart = 0ULL;
        uint64_t myG = 0ULL;
        ComputeCoreWork(t->groupCount, t->usedCores, t->groupGran, t->baseUnits, t->remUnits, gStart, myG);
        if (myG == 0ULL) {
            return;
        }
        eng_.InitUb(static_cast<uint32_t>(t->ubSize256) << 8);
        eng_.InitVecState();

        const uint64_t M = t->groupElements;
        const uint64_t S = t->spatial;
        const uint32_t G = t->groupsPerBatch;
        const uint32_t Cpg = t->channelsPerGroup;
        const uint32_t tile = t->tileElems;
        const uint32_t flags = t->flags;
        const bool silu = (flags & GNSQ_FLAG_SILU) != 0U;
        const bool perCh = (flags & GNSQ_FLAG_PER_CH_SC) != 0U;
        const bool pow2M = (flags & GNSQ_FLAG_POW2_M) != 0U;
        const bool pow2G = (flags & GNSQ_FLAG_POW2_G) != 0U;
        const float mFloat = static_cast<float>(static_cast<int64_t>(M));
        const float invM = Pow2InvF32(M);
        const float eps = t->epsilon;

        const __gm__ T* selfGm = reinterpret_cast<const __gm__ T*>(selfAddr);
        const __gm__ T* gammaGm = reinterpret_cast<const __gm__ T*>(gammaAddr);
        const __gm__ T* betaGm = reinterpret_cast<const __gm__ T*>(betaAddr);
        const __gm__ float* scaleGm = reinterpret_cast<const __gm__ float*>(scaleAddr);
        __gm__ int8_t* outGm = reinterpret_cast<__gm__ int8_t*>(outAddr);

        const uint32_t f32Bytes = tile * 4U;
        const uint32_t inBytes = AlignUpU32(tile * static_cast<uint32_t>(sizeof(T)), 256U);
        const uint32_t xOff = 0U;
        const uint32_t auxOff = xOff + f32Bytes + 256U;
        const uint32_t inOff = auxOff + f32Bytes + 256U;
        const uint32_t outOff = inOff + inBytes;
        const uint32_t redOff = outOff + AlignUpU32(tile, 256U);
        const uint32_t paramG = redOff + 512U;
        const uint32_t paramB = paramG + 1024U;
        const uint32_t paramSc = paramB + 1024U;
        const uint32_t paramRaw = paramSc + 1024U;
        const uint32_t statM = paramRaw + 1024U;
        const uint32_t statR = statM + 256U;
        constexpr uint32_t PANEL = 256U;

        for (uint64_t gi = 0ULL; gi < myG; ++gi) {
            const uint64_t g = gStart + gi;
            const uint64_t gOff = g * M;
            const uint32_t c0 = ModG(g, G, pow2G) * Cpg;

            float sumX = 0.0f;
            for (uint64_t pos = 0ULL; pos < M; pos += 8192ULL) {
                const uint32_t cnt = (M - pos < 8192ULL) ? static_cast<uint32_t>(M - pos) : 8192U;
                sumX += PairwiseBlockStream<false>(selfGm, gOff + pos, cnt, 0.0f, xOff, auxOff, inOff, redOff, tile);
            }
            const float mean = pow2M ? (sumX * invM) : (sumX / mFloat);

            float sumSq = 0.0f;
            for (uint64_t pos = 0ULL; pos < M; pos += 8192ULL) {
                const uint32_t cnt = (M - pos < 8192ULL) ? static_cast<uint32_t>(M - pos) : 8192U;
                sumSq += PairwiseBlockStream<true>(selfGm, gOff + pos, cnt, mean, xOff, auxOff, inOff, redOff, tile);
            }
            const float var = pow2M ? (sumSq * invM) : (sumSq / mFloat);
            const float rstd = eng_.ComputeExactRstd(redOff, var, eps);

            eng_.UbStoreStat<T>(statM, 0U, mean);
            eng_.UbStoreStat<T>(statR, 0U, rstd);
            SetFlag<HardEvent::S_MTE3>(EVENT_ID3);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID3);
            eng_.Store1DStats<T>(reinterpret_cast<__gm__ T*>(meanAddr), g, statM, 1U);
            eng_.Store1DStats<T>(reinterpret_cast<__gm__ T*>(rstdAddr), g, statR, 1U);
            SetFlag<HardEvent::MTE3_S>(EVENT_ID3);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);

            uint32_t panelBase = 0xFFFFFFFFU;
            float scalarSc = 1.0f;
            for (uint32_t c = 0U; c < Cpg; ++c) {
                if (c < panelBase || c >= panelBase + PANEL) {
                    panelBase = (c / PANEL) * PANEL;
                    const uint32_t pCnt = (Cpg - panelBase < PANEL) ? (Cpg - panelBase) : PANEL;
                    eng_.LoadParamsSlice<T>(paramG, paramB, paramSc, paramRaw, gammaGm, betaGm, scaleGm,
                        c0 + panelBase, pCnt, perCh, silu);
                    scalarSc = eng_.UbLoadF32(paramSc, 0U);
                }
                const float gv = eng_.UbLoadF32(paramG, c - panelBase);
                const float bv = eng_.UbLoadF32(paramB, c - panelBase);
                const float sv = perCh ? eng_.UbLoadF32(paramSc, c - panelBase) : scalarSc;
                const uint64_t chOff = gOff + static_cast<uint64_t>(c) * S;

                for (uint64_t pos = 0ULL; pos < S; pos += tile) {
                    const uint32_t cnt = (S - pos < tile) ? static_cast<uint32_t>(S - pos) : tile;
                    const uint8_t rep = static_cast<uint8_t>((cnt + 63U) >> 6);
                    eng_.Load1D<T>(inOff, selfGm, chOff + pos, cnt);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                    if constexpr (sizeof(T) == 2) {
                        eng_.VconvF16ToF32(xOff, inOff, rep);
                    } else {
                        eng_.Vadds(xOff, inOff, 0.0f, rep);
                    }
                    eng_.BarrierV();
                    eng_.Vadds(xOff, xOff, -mean, rep);
                    eng_.BarrierV();
                    eng_.Vmuls(xOff, xOff, rstd, rep);
                    eng_.BarrierV();
                    eng_.Vmuls(xOff, xOff, gv, rep);
                    eng_.BarrierV();
                    eng_.Vadds(xOff, xOff, bv, rep);
                    eng_.BarrierV();
                    if (silu) {
                        eng_.Vexp(auxOff, xOff, rep);
                        eng_.BarrierV();
                        eng_.Vadds(auxOff, auxOff, 1.0f, rep);
                        eng_.BarrierV();
                        eng_.Vdiv(xOff, xOff, auxOff, rep);
                        eng_.BarrierV();
                    }
                    eng_.Vdup(auxOff, sv, rep);
                    eng_.BarrierV();
                    eng_.Vdiv(xOff, xOff, auxOff, rep);
                    eng_.BarrierV();
                    eng_.QuantF32ToS8(outOff, xOff, auxOff, cnt);
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                    eng_.Store1DS8(outGm, chOff + pos, outOff, cnt);
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                }
            }
        }
    }

private:
    RawEngine eng_;
};

// ============================================================================
// KEY 6: Tiny1GKernel (Ultra-Lean <2.5KB ELF, ZERO GM Stack Spill, ZERO V_S!)
//   1 Group/Core (NG <= vectorCores), M <= 4096, Cpg <= 64, (sAligned8 || (Cpg <= 2 && M <= 1024))
//   UB footprint: 60.4 KB <= 96 KB. Pure On-Vector Pass 1 + Overlapped Stats + Pure-Vector Pass 2!
// ============================================================================
template <typename T>
class Tiny1GKernel {
public:
    static constexpr uint32_t X_RAW_OFF   = 0U;      //  8,192 B (FP16 raw input)
    static constexpr uint32_t X_F32_OFF   = 8192U;   // 16,384 B (4096 FP32)
    static constexpr uint32_t AUX_OFF     = 24576U;  // 20,480 B (5120 FP32 -> universal Vbrcb up to CpgPad8*S<=4992!)
    static constexpr uint32_t SCR_OFF     = 45056U;  //  5,120 B (VcgaddReduceBlock scratch)
    static constexpr uint32_t OUT_OFF     = 50176U;  //  4,096 B (4096 int8)
    static constexpr uint32_t GAMMA_OFF   = 54272U;  //    256 B (up to 64 FP32)
    static constexpr uint32_t BETA_OFF    = 54528U;  //    256 B (up to 64 FP32)
    static constexpr uint32_t SCALE_OFF   = 54784U;  //    256 B (up to 64 FP32)
    static constexpr uint32_t RAW_P_OFF   = 55040U;  //    512 B (FP16 gamma @ +0, beta @ +256)
    static constexpr uint32_t RED_M_OFF   = 55552U;  //    256 B (mean)
    static constexpr uint32_t RED_V_OFF   = 55808U;  //    256 B (var / rstd)
    static constexpr uint32_t ONE_BLK_OFF = 56064U;  //    256 B (Vdup writes 256B!)
    static constexpr uint32_t MFLT_OFF    = 56320U;  //    256 B (Vdup writes 256B!)
    static constexpr uint32_t SC_BLK_OFF  = 56576U;  //    256 B (VbrcbF32 writes 256B!)
    static constexpr uint32_t STAT_M_OFF  = 56832U;  //    256 B (100% isolated for overlapped MTE3!)
    static constexpr uint32_t STAT_R_OFF  = 57088U;  //    256 B (100% isolated for overlapped MTE3!)
    static constexpr uint32_t VEC_TMP_OFF = 57344U;  //  4,096 B (Cpg<=2 odd-S beta vec OR Cpg<=64 Vbrcb blks -> end 61,440)

    __aicore__ GNSQ_NOALIAS inline void Run(
        GM_ADDR selfAddr, GM_ADDR gammaAddr, GM_ADDR betaAddr, GM_ADDR scaleAddr,
        GM_ADDR outAddr, GM_ADDR meanAddr, GM_ADDR rstdAddr, TilingPtr t)
    {
        const uint32_t blk = GetBlockIdx();
        if (blk >= static_cast<uint32_t>(t->usedCores)) {
            return;
        }
        eng_.InitUb(static_cast<uint32_t>(t->ubSize256) << 8);

        const uint32_t M = static_cast<uint32_t>(t->groupElements);
        const uint32_t S = static_cast<uint32_t>(t->spatial);
        const uint32_t G = t->groupsPerBatch;
        const uint32_t Cpg = t->channelsPerGroup;
        const uint16_t flg = t->flags;
        const float eps = t->epsilon;

        const bool silu = (flg & GNSQ_FLAG_SILU) != 0U;
        const bool perCh = (flg & GNSQ_FLAG_PER_CH_SC) != 0U;
        const bool pow2M = (flg & GNSQ_FLAG_POW2_M) != 0U;
        const bool pow2G = (flg & GNSQ_FLAG_POW2_G) != 0U;
        const bool alignedM = (flg & GNSQ_FLAG_ALIGNED_M) != 0U;

        const uint32_t gMod = ModG(static_cast<uint64_t>(blk), G, pow2G);
        const uint32_t cStart = gMod * Cpg;
        const uint64_t gOff = static_cast<uint64_t>(blk) * static_cast<uint64_t>(M);

        const __gm__ T* selfGm = reinterpret_cast<const __gm__ T*>(selfAddr);
        const __gm__ T* gammaGm = reinterpret_cast<const __gm__ T*>(gammaAddr);
        const __gm__ T* betaGm = reinterpret_cast<const __gm__ T*>(betaAddr);
        const __gm__ float* scaleGm = reinterpret_cast<const __gm__ float*>(scaleAddr);
        __gm__ int8_t* outGm = reinterpret_cast<__gm__ int8_t*>(outAddr);

        // Immediately launch X DMA first, then params DMA so Pass 1 overlaps with params transfer!
        const uint32_t xLoadOff = (sizeof(T) == 2) ? X_RAW_OFF : X_F32_OFF;
        if (alignedM) {
            eng_.Load1DAligned<T>(xLoadOff, selfGm, gOff, M);
        } else {
            eng_.Load1D<T>(xLoadOff, selfGm, gOff, M);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        if constexpr (sizeof(T) == 2) {
            eng_.Load1D<half>(RAW_P_OFF, gammaGm, cStart, Cpg);
            eng_.Load1D<half>(RAW_P_OFF + 256U, betaGm, cStart, Cpg);
            eng_.Load1D<float>(SCALE_OFF, scaleGm, perCh ? cStart : 0U, perCh ? Cpg : 1U);
        } else {
            eng_.Load1D<float>(GAMMA_OFF, gammaGm, cStart, Cpg);
            eng_.Load1D<float>(BETA_OFF, betaGm, cStart, Cpg);
            eng_.Load1D<float>(SCALE_OFF, scaleGm, perCh ? cStart : 0U, perCh ? Cpg : 1U);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        const bool needScalarParams =
            (Cpg > 1U && S > 1U && (((S & 7U) != 0U) || (S > 128U && ((S & 63U) != 0U))));
        if constexpr (sizeof(T) == 4) {
            if (!silu && needScalarParams) {
                SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            }
        }

        // Overlap vector state + constants setup with MTE2 latency
        eng_.InitVecState();
        eng_.Vdup(ONE_BLK_OFF, 1.0f, 1U);
        const float invM = Pow2InvF32(static_cast<uint64_t>(M));
        if (!pow2M) {
            eng_.Vdup(MFLT_OFF, static_cast<float>(static_cast<int32_t>(M)), 1U);
        }

        const uint8_t rep = static_cast<uint8_t>((M + 63U) >> 6);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        if constexpr (sizeof(T) == 2) {
            eng_.VconvF16ToF32(X_F32_OFF, X_RAW_OFF, rep);
            eng_.BarrierV();
        }

        // Pass 1A: Pure On-Vector Mean (ZERO V_S!)
        eng_.VcgaddReduceBlock(RED_M_OFF, X_F32_OFF, SCR_OFF, M);
        eng_.BarrierV();
        eng_.SetNormMaskF32(1U);
        if (pow2M) {
            eng_.Vmuls(RED_M_OFF, RED_M_OFF, invM, 1U);
        } else {
            eng_.VdivBlk0(RED_M_OFF, RED_M_OFF, MFLT_OFF, 1U);
        }
        eng_.BarrierV();
        eng_.Vmuls(RED_V_OFF, RED_M_OFF, -1.0f, 1U);
        eng_.RestoreFullMask();
        eng_.BarrierV();
        eng_.VbrcbF32(AUX_OFF, RED_V_OFF, 1U, 8U, 1U);
        eng_.BarrierV();
        eng_.VaddBlk0(X_F32_OFF, X_F32_OFF, AUX_OFF, rep);
        eng_.BarrierV();

        // Pass 1B: Pure On-Vector Var + Rstd (ZERO V_S!)
        eng_.Vmul(AUX_OFF, X_F32_OFF, X_F32_OFF, rep);
        eng_.BarrierV();
        eng_.VcgaddReduceBlock(RED_V_OFF, AUX_OFF, SCR_OFF, M);
        eng_.BarrierV();
        eng_.ComputeOnVecRstdBatch(RED_V_OFF, RED_V_OFF, ONE_BLK_OFF, MFLT_OFF, 1U, pow2M, invM, eps);
        eng_.BarrierV();

        // Overlapped Store1DStats BEFORE Pass 2 (ZERO S_MTE3, ZERO V_S!)
        if constexpr (sizeof(T) == 2) {
            eng_.SetNormMaskF32(1U);
            eng_.VconvF32ToF16(STAT_M_OFF, RED_M_OFF, 1U);
            eng_.VconvF32ToF16(STAT_R_OFF, RED_V_OFF, 1U);
            eng_.RestoreFullMask();
            SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
            eng_.Store1DStats<half>(reinterpret_cast<__gm__ half*>(meanAddr), blk, STAT_M_OFF, 1U);
            eng_.Store1DStats<half>(reinterpret_cast<__gm__ half*>(rstdAddr), blk, STAT_R_OFF, 1U);
        } else {
            SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
            eng_.Store1DStats<float>(reinterpret_cast<__gm__ float*>(meanAddr), blk, RED_M_OFF, 1U);
            eng_.Store1DStats<float>(reinterpret_cast<__gm__ float*>(rstdAddr), blk, RED_V_OFF, 1U);
        }

        // Pass 2: Finish params conversion + Normalize by rstd!
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if constexpr (sizeof(T) == 2) {
            eng_.VconvF16ToF32(GAMMA_OFF, RAW_P_OFF, 1U);
            eng_.VconvF16ToF32(BETA_OFF, RAW_P_OFF + 256U, 1U);
            eng_.BarrierV();
        }
        if (silu) {
            eng_.Vmuls(GAMMA_OFF, GAMMA_OFF, -1.0f, 1U);
            eng_.Vmuls(BETA_OFF, BETA_OFF, -1.0f, 1U);
            eng_.Vmuls(SCALE_OFF, SCALE_OFF, -1.0f, 1U);
        }
        eng_.VbrcbF32(AUX_OFF, RED_V_OFF, 1U, 8U, 1U);
        eng_.BarrierV();
        eng_.VmulBlk0(X_F32_OFF, X_F32_OFF, AUX_OFF, rep);
        eng_.BarrierV();

        if (needScalarParams) {
            if constexpr (sizeof(T) == 4) {
                if (!silu) {
                    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
                } else {
                    SetFlag<HardEvent::V_S>(EVENT_ID0);
                    WaitFlag<HardEvent::V_S>(EVENT_ID0);
                }
            } else {
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
            }
        }

        // Affine (gamma, beta) — 100% Zero-V_S for S==1, Cpg==1, S<=128 (8-aligned), and S%64==0!
        if (S == 1U) {
            eng_.Vmul(X_F32_OFF, X_F32_OFF, GAMMA_OFF, rep);
            eng_.BarrierV();
            eng_.Vadd(X_F32_OFF, X_F32_OFF, BETA_OFF, rep);
        } else if (Cpg == 1U) {
            eng_.VbrcbF32(AUX_OFF, GAMMA_OFF, 1U, 8U, 1U);
            eng_.BarrierV();
            eng_.VmulBlk0(X_F32_OFF, X_F32_OFF, AUX_OFF, rep);
            eng_.BarrierV();
            eng_.VbrcbF32(AUX_OFF, BETA_OFF, 1U, 8U, 1U);
            eng_.BarrierV();
            eng_.VaddBlk0(X_F32_OFF, X_F32_OFF, AUX_OFF, rep);
        } else if (((S & 7U) == 0U) && S <= 128U) {
            const uint32_t k = S >> 3;
            const uint8_t repB = static_cast<uint8_t>((Cpg + 7U) >> 3);
            const uint16_t bStr = static_cast<uint16_t>(k);
            const uint16_t rStr = static_cast<uint16_t>(k << 3);
            for (uint32_t sub = 0U; sub < k; ++sub) {
                eng_.VbrcbF32(AUX_OFF + (sub << 5), GAMMA_OFF, bStr, rStr, repB);
            }
            eng_.BarrierV();
            eng_.Vmul(X_F32_OFF, X_F32_OFF, AUX_OFF, rep);
            eng_.BarrierV();
            for (uint32_t sub = 0U; sub < k; ++sub) {
                eng_.VbrcbF32(AUX_OFF + (sub << 5), BETA_OFF, bStr, rStr, repB);
            }
            eng_.BarrierV();
            eng_.Vadd(X_F32_OFF, X_F32_OFF, AUX_OFF, rep);
        } else if ((S & 7U) != 0U) {
            // Cpg == 2, M <= 1024, odd spatial: 2-op vector prefix overwrite!
            const float g0 = eng_.UbLoadF32Fast(GAMMA_OFF, 0U);
            const float g1 = eng_.UbLoadF32Fast(GAMMA_OFF, 1U);
            const float b0 = eng_.UbLoadF32Fast(BETA_OFF, 0U);
            const float b1 = eng_.UbLoadF32Fast(BETA_OFF, 1U);
            eng_.VdupLen(AUX_OFF, g1, M);
            eng_.VdupLen(VEC_TMP_OFF, b1, M);
            eng_.BarrierV();
            eng_.VdupLen(AUX_OFF, g0, S);
            eng_.VdupLen(VEC_TMP_OFF, b0, S);
            eng_.BarrierV();
            eng_.Vmul(X_F32_OFF, X_F32_OFF, AUX_OFF, rep);
            eng_.BarrierV();
            eng_.Vadd(X_F32_OFF, X_F32_OFF, VEC_TMP_OFF, rep);
        } else if ((S & 63U) == 0U) {
            const uint8_t sRep = static_cast<uint8_t>(S >> 6);
            const uint32_t sBytes = S << 2;
            const uint8_t repC8 = static_cast<uint8_t>((Cpg + 7U) >> 3);
            eng_.VbrcbF32(VEC_TMP_OFF, GAMMA_OFF, 1U, 8U, repC8);
            eng_.BarrierV();
            for (uint32_t c = 0U; c < Cpg; ++c) {
                const uint32_t off = X_F32_OFF + c * sBytes;
                eng_.VmulBlk0(off, off, VEC_TMP_OFF + (c << 5), sRep);
            }
            eng_.BarrierV();
            eng_.VbrcbF32(VEC_TMP_OFF, BETA_OFF, 1U, 8U, repC8);
            eng_.BarrierV();
            for (uint32_t c = 0U; c < Cpg; ++c) {
                const uint32_t off = X_F32_OFF + c * sBytes;
                eng_.VaddBlk0(off, off, VEC_TMP_OFF + (c << 5), sRep);
            }
        } else {
            const uint32_t sBytes = S << 2;
            for (uint32_t c = 0U; c < Cpg; ++c) {
                const uint32_t off = X_F32_OFF + c * sBytes;
                eng_.VmulsLen(off, off, eng_.UbLoadF32Fast(GAMMA_OFF, c), S);
            }
            eng_.BarrierV();
            for (uint32_t c = 0U; c < Cpg; ++c) {
                const uint32_t off = X_F32_OFF + c * sBytes;
                eng_.VaddsLen(off, off, eng_.UbLoadF32Fast(BETA_OFF, c), S);
            }
        }
        eng_.BarrierV();

        // SiLU (zero Vmuls(-1) because gamma/beta/scale were negated!)
        if (silu) {
            eng_.Vexp(AUX_OFF, X_F32_OFF, rep);
            eng_.BarrierV();
            eng_.Vadds(AUX_OFF, AUX_OFF, 1.0f, rep);
            eng_.BarrierV();
            eng_.Vdiv(X_F32_OFF, X_F32_OFF, AUX_OFF, rep);
            eng_.BarrierV();
        }

        // Exact FP32 Scale Divide (ZERO CompareScalar, ZERO boundary guard!)
        if (!perCh) {
            eng_.VbrcbF32(SC_BLK_OFF, SCALE_OFF, 1U, 8U, 1U);
            eng_.BarrierV();
            eng_.VdivBlk0(X_F32_OFF, X_F32_OFF, SC_BLK_OFF, rep);
        } else if (S == 1U) {
            eng_.Vdiv(X_F32_OFF, X_F32_OFF, SCALE_OFF, rep);
        } else if (Cpg == 1U) {
            eng_.VbrcbF32(SC_BLK_OFF, SCALE_OFF, 1U, 8U, 1U);
            eng_.BarrierV();
            eng_.VdivBlk0(X_F32_OFF, X_F32_OFF, SC_BLK_OFF, rep);
        } else if (((S & 7U) == 0U) && S <= 128U) {
            const uint32_t k = S >> 3;
            const uint8_t repB = static_cast<uint8_t>((Cpg + 7U) >> 3);
            const uint16_t bStr = static_cast<uint16_t>(k);
            const uint16_t rStr = static_cast<uint16_t>(k << 3);
            for (uint32_t sub = 0U; sub < k; ++sub) {
                eng_.VbrcbF32(AUX_OFF + (sub << 5), SCALE_OFF, bStr, rStr, repB);
            }
            eng_.BarrierV();
            eng_.Vdiv(X_F32_OFF, X_F32_OFF, AUX_OFF, rep);
        } else if ((S & 7U) != 0U) {
            const float sc0 = eng_.UbLoadF32Fast(SCALE_OFF, 0U);
            const float sc1 = eng_.UbLoadF32Fast(SCALE_OFF, 1U);
            eng_.VdupLen(AUX_OFF, sc1, M);
            eng_.BarrierV();
            eng_.VdupLen(AUX_OFF, sc0, S);
            eng_.BarrierV();
            eng_.Vdiv(X_F32_OFF, X_F32_OFF, AUX_OFF, rep);
        } else if ((S & 63U) == 0U) {
            const uint8_t sRep = static_cast<uint8_t>(S >> 6);
            const uint32_t sBytes = S << 2;
            const uint8_t repC8 = static_cast<uint8_t>((Cpg + 7U) >> 3);
            eng_.VbrcbF32(VEC_TMP_OFF, SCALE_OFF, 1U, 8U, repC8);
            eng_.BarrierV();
            for (uint32_t c = 0U; c < Cpg; ++c) {
                const uint32_t off = X_F32_OFF + c * sBytes;
                eng_.VdivBlk0(off, off, VEC_TMP_OFF + (c << 5), sRep);
            }
        } else {
            const uint32_t sBytes = S << 2;
            for (uint32_t c = 0U; c < Cpg; ++c) {
                eng_.VdupLen(AUX_OFF + c * sBytes, eng_.UbLoadF32Fast(SCALE_OFF, c), S);
            }
            eng_.BarrierV();
            eng_.Vdiv(X_F32_OFF, X_F32_OFF, AUX_OFF, rep);
        }
        eng_.BarrierV();

        // 3-Op Exact QuantF32ToS8 + MTE3 Store
        eng_.QuantF32ToS8(OUT_OFF, X_F32_OFF, AUX_OFF, M);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if (alignedM) {
            eng_.Store1DS8Aligned(outGm, gOff, OUT_OFF, M);
        } else {
            eng_.Store1DS8(outGm, gOff, OUT_OFF, M);
        }
    }

private:
    RawEngine eng_;
};

} // namespace NsGroupNormSiluQuant
#endif // GROUPNORMSILUQUANT_H
